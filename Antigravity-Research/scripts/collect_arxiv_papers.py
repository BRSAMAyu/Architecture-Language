#!/usr/bin/env python3
"""Download missing paradigm primary arXiv PDFs + quarantined 2025-2026 blind holdout.

Checks existing arXiv IDs in Empirical-Atlas/data/sources.csv and
Structure-Test/data/manifest.csv to avoid redundant downloads.
Does NOT read Codex's theoretical/analytical files.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

import fitz  # PyMuPDF

ROOT = Path("/Users/a/research/CGI asset/Architecture-Language")
PAPERS_DIR = ROOT / "Shared-Data/raw/antigravity/papers"
HOLDOUT_DIR = ROOT / "Antigravity-Research/experiments/blind_holdout"
SEALED_DIR = HOLDOUT_DIR / "sealed_pdfs"
MANIFEST = ROOT / "Shared-Data/manifests/antigravity/manifest.csv"
TODAY = datetime.now(timezone.utc).strftime("%Y-%m-%d")
UA = "AntigravityICEResearch/1.0 (academic research)"

TARGET_PAPERS = [
    # Diffusion & Flow Matching
    ("2212.09748", "DiT", "Diffusion"),
    ("2209.12152", "U-ViT", "Diffusion"),
    ("2401.08740", "SiT", "Diffusion"),
    ("2006.11239", "DDPM", "Diffusion"),
    ("2210.02747", "FlowMatching", "Diffusion"),
    # Multimodal & SSL
    ("2212.07143", "OpenCLIP_Scaling", "Multimodal"),
    ("2303.15343", "SigLIP", "Multimodal"),
    ("2111.06377", "MAE", "SSL_Vision"),
    ("2103.00020", "CLIP", "Multimodal"),
    # Tabular DL & Classical Benchmarks
    ("2106.11959", "FT_Transformer", "TabularDL"),
    ("2305.02997", "TabZilla", "TabularDL"),
    ("2207.01848", "TabPFN", "TabularDL"),
    ("2207.08815", "Grinsztajn_TreeVsDL", "TabularDL"),
    # GNNs
    ("2011.08843", "GraphGym", "GNN"),
    ("2205.12454", "GPS_GraphTransformer", "GNN"),
    ("1609.02907", "GCN", "GNN"),
    ("1710.10903", "GAT", "GNN"),
    # MoE & Modern Sequence/Hybrid
    ("2203.15556", "Chinchilla", "LLM_Scaling"),
    ("2402.07871", "FineGrained_MoE_Scaling", "MoE"),
    ("2401.04088", "Mixtral", "MoE"),
    ("2405.04434", "DeepSeek_V2", "MoE"),
    ("2412.19437", "DeepSeek_V3", "MoE"),
    ("2307.08621", "RetNet", "Sequence"),
    ("2312.06635", "GLA", "Sequence"),
    ("2403.19887", "Jamba", "Hybrid_Sequence"),
    ("2501.00663", "Titans", "TestTimeMemory"),
    # Speech / Audio / RL
    ("2005.08100", "Conformer", "Audio"),
    ("2212.04356", "Whisper", "Audio"),
    ("1911.08265", "MuZero", "RL"),
    ("2104.03113", "RL_Scaling_BoardGames", "RL"),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_existing_arxiv_ids() -> set[str]:
    existing = set()
    for mf in [
        ROOT / "Empirical-Atlas/data/sources.csv",
        ROOT / "Structure-Test/data/manifest.csv",
    ]:
        if not mf.exists():
            continue
        with open(mf, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                for val in row.values():
                    if not val:
                        continue
                    m = re.search(r"(\d{4}\.\d{4,5})", val)
                    if m:
                        existing.add(m.group(1))
    return existing


def download_pdf(arxiv_id: str, dest: Path, timeout: int = 45) -> bool:
    if dest.exists() and dest.stat().st_size > 10_000:
        return True
    url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
                if len(data) < 10_000 or not data.startswith(b"%PDF"):
                    return False
                dest.write_bytes(data)
                return True
        except Exception as e:
            if attempt == 2:
                print(f"  [ERR] {arxiv_id}: {e}")
                return False
            time.sleep(2.0 * (attempt + 1))
    return False


def extract_text(pdf_path: Path, txt_path: Path) -> int:
    if txt_path.exists() and txt_path.stat().st_size > 500:
        return txt_path.stat().st_size
    doc = fitz.open(str(pdf_path))
    parts = []
    for i, page in enumerate(doc):
        parts.append(f"\n\n=== PAGE {i+1} ===\n")
        parts.append(page.get_text("text"))
    doc.close()
    txt = "".join(parts)
    txt_path.write_text(txt, encoding="utf-8")
    return len(txt)


def append_manifest_batch(entries: list[dict]) -> None:
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    header = ["file_path", "kind", "source_url", "sha256", "size_bytes", "retrieval_date", "license_or_terms", "notes"]
    existing = {}
    if MANIFEST.exists():
        with open(MANIFEST, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                existing[row["file_path"]] = row
    for e in entries:
        existing[e["file_path"]] = e
    with open(MANIFEST, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        for row in existing.values():
            w.writerow(row)


def collect_blind_holdout(existing_ids: set[str], already_target: set[str], manifest_entries: list[dict]) -> list[dict]:
    """Quarantine 14 recent 2025-2026 architecture/efficiency papers WITHOUT extracting results text."""
    SEALED_DIR.mkdir(parents=True, exist_ok=True)
    q = (
        '(cat:cs.LG OR cat:cs.CL OR cat:cs.CV) AND '
        '(ti:"architecture" OR ti:"state space" OR ti:"attention" OR ti:"MoE" OR ti:"diffusion" OR ti:"tabular" OR ti:"scaling law") AND '
        '(abs:"FLOPs" OR abs:"compute-optimal" OR abs:"iso-FLOP" OR abs:"parameter count" OR abs:"efficiency")'
    )
    url = (
        f"https://export.arxiv.org/api/query?search_query={urllib.parse.quote(q)}"
        "&sortBy=submittedDate&sortOrder=descending&max_results=80"
    )
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            xml_bytes = resp.read()
    except Exception as e:
        print(f"[ERR] Blind holdout arXiv query failed: {e}")
        return []

    ns = {"a": "http://www.w3.org/2005/Atom"}
    root = ET.fromstring(xml_bytes)
    selected = []
    for entry in root.findall("a:entry", ns):
        if len(selected) >= 14:
            break
        raw_id = (entry.findtext("a:id", "", ns) or "").split("/")[-1]
        base_id = re.sub(r"v\d+$", "", raw_id)
        if not re.match(r"^\d{4}\.\d{4,5}$", base_id):
            continue
        if base_id in existing_ids or base_id in already_target:
            continue
        yr = 2000 + int(base_id[:2])
        if yr < 2025:
            continue
        title = re.sub(r"\s+", " ", (entry.findtext("a:title", "", ns) or "").strip())
        summary = re.sub(r"\s+", " ", (entry.findtext("a:summary", "", ns) or "").strip())
        published = entry.findtext("a:published", "", ns)
        cats = [c.attrib.get("term", "") for c in entry.findall("a:category", ns)]
        # Keep only title + abstract stub in holdout manifest; DO NOT read PDF contents in Cycle 1!
        pdf_path = SEALED_DIR / f"{base_id}.pdf"
        ok = download_pdf(base_id, pdf_path, timeout=40)
        if not ok:
            continue
        h = sha256_file(pdf_path)
        selected.append({
            "arxiv_id": base_id,
            "published": published,
            "categories": cats,
            "title": title,
            "abstract_quarantined_note": "Sealed for Cycle 2 Prospective Blind Test — PDF NOT parsed in Cycle 1",
            "pdf_rel_path": f"Antigravity-Research/experiments/blind_holdout/sealed_pdfs/{base_id}.pdf",
            "pdf_sha256": h,
            "size_bytes": pdf_path.stat().st_size,
            "quarantined_date": TODAY,
            "status": "SEALED_UNREAD",
        })
        manifest_entries.append({
            "file_path": f"Antigravity-Research/experiments/blind_holdout/sealed_pdfs/{base_id}.pdf",
            "kind": "quarantined_blind_holdout_pdf",
            "source_url": f"https://arxiv.org/pdf/{base_id}.pdf",
            "sha256": h,
            "size_bytes": str(pdf_path.stat().st_size),
            "retrieval_date": TODAY,
            "license_or_terms": "arXiv",
            "notes": "SEALED prospective blind holdout — unread in Cycle 1",
        })
        print(f"  [SEALED] {base_id} ({published[:10]}): {title[:70]}")
        time.sleep(0.7)

    holdout_manifest = HOLDOUT_DIR / "holdout_manifest.json"
    holdout_manifest.write_text(json.dumps({
        "created_at": TODAY,
        "protocol": "Cycle 2 Prospective Blind Test — PDFs downloaded and hashed only; zero result/table extraction in Cycle 1.",
        "count": len(selected),
        "papers": selected,
    }, indent=2, ensure_ascii=False))
    return selected


def main() -> None:
    PAPERS_DIR.mkdir(parents=True, exist_ok=True)
    existing_ids = load_existing_arxiv_ids()
    print(f"[INFO] Found {len(existing_ids)} arXiv IDs already in Codex manifests (will skip duplicates).")

    manifest_entries = []
    paper_index = []
    target_set = set()

    for aid, slug, paradigm in TARGET_PAPERS:
        target_set.add(aid)
        if aid in existing_ids:
            print(f"[SKIP-DUP] {aid} ({slug}) already in existing manifest")
            paper_index.append({"arxiv_id": aid, "slug": slug, "paradigm": paradigm, "status": "already_in_codex_raw"})
            continue
        pdf_path = PAPERS_DIR / f"{aid}.pdf"
        txt_path = PAPERS_DIR / f"{aid}.txt"
        print(f"[PDF] {aid} ({slug}, {paradigm})")
        ok = download_pdf(aid, pdf_path)
        if not ok:
            paper_index.append({"arxiv_id": aid, "slug": slug, "paradigm": paradigm, "status": "download_failed"})
            continue
        txt_len = 0
        try:
            txt_len = extract_text(pdf_path, txt_path)
        except Exception as e:
            print(f"  [WARN] text extract failed for {aid}: {e}")
        h = sha256_file(pdf_path)
        manifest_entries.append({
            "file_path": f"Shared-Data/raw/antigravity/papers/{aid}.pdf",
            "kind": "raw_paper_pdf",
            "source_url": f"https://arxiv.org/pdf/{aid}.pdf",
            "sha256": h,
            "size_bytes": str(pdf_path.stat().st_size),
            "retrieval_date": TODAY,
            "license_or_terms": "arXiv",
            "notes": f"{slug} ({paradigm}); extracted text chars={txt_len}",
        })
        paper_index.append({
            "arxiv_id": aid,
            "slug": slug,
            "paradigm": paradigm,
            "status": "downloaded",
            "pdf_sha256": h,
            "size_bytes": pdf_path.stat().st_size,
            "text_chars": txt_len,
        })
        print(f"  -> OK ({pdf_path.stat().st_size:,} B, text={txt_len:,} chars)")
        time.sleep(0.6)

    (PAPERS_DIR / "paper_index.json").write_text(json.dumps(paper_index, indent=2))
    print("\n[BLIND HOLDOUT] Collecting quarantined 2025-2026 papers...")
    holdout = collect_blind_holdout(existing_ids, target_set, manifest_entries)
    append_manifest_batch(manifest_entries)
    print(f"[DONE] Downloaded {sum(1 for p in paper_index if p['status']=='downloaded')} new PDFs; quarantined {len(holdout)} blind-holdout PDFs.")


if __name__ == "__main__":
    main()
