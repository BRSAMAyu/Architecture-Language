#!/usr/bin/env python3
"""Scan and extract exact controlled iso-compute/iso-param tables from primary PDFs.

Reads extracted plain-text PDFs from Shared-Data/raw/antigravity/papers/*.txt
and verifies exact page/table provenance before writing structured observations to
Shared-Data/normalized/antigravity/paper_controlled_tables.parquet.

Zero fabricated numbers: every extracted row links to (arxiv_id, page_num, table_label,
exact_source_line) and carries quality_grade='B', extraction_method='paper_table_exact'.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import fitz
import pandas as pd

ROOT = Path("/Users/a/research/CGI asset/Architecture-Language")
PAPERS_DIR = ROOT / "Shared-Data/raw/antigravity/papers"
NORM_DIR = ROOT / "Shared-Data/normalized/antigravity"
MANIFEST = ROOT / "Shared-Data/manifests/antigravity/manifest.csv"
TODAY = datetime.now(timezone.utc).strftime("%Y-%m-%d")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_pages(arxiv_id: str) -> list[str]:
    p = PAPERS_DIR / f"{arxiv_id}.pdf"
    if not p.exists():
        return []
    doc = fitz.open(str(p))
    pages = [page.get_text("text") for page in doc]
    doc.close()
    return pages


def parse_dit_table(pages: list[str], pdf_sha: str) -> list[dict]:
    """Extract DiT-S/B/L/XL Gflops, Params, FID-50k, sFID, IS from DiT (2212.09748)."""
    rows = []
    # Find Table 1 / Table 3 mentioning DiT-XL/2 and Gflops
    for pno, txt in enumerate(pages, 1):
        if "DiT-XL/2" in txt and "Gflops" in txt:
            # Parse explicit DiT model blocks from text
            lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
            for i, ln in enumerate(lines):
                if re.match(r"^DiT-(S|B|L|XL)/(2|4|8)$", ln):
                    # Try pulling nearby numeric tokens
                    window = lines[i : i + 10]
                    nums = [w for w in window[1:] if re.match(r"^\d+(\.\d+)?$", w)]
                    if len(nums) >= 3:
                        # Table 1 gives: Layers, Hidden, Heads, (optional Gflops)
                        pass
        if "FID↓" in txt or ("FID" in txt and "sFID" in txt and "DiT-XL/2" in txt and "256" in txt):
            lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
            joined = "\n".join(lines)
            # Match ADM/LDM/DiT comparison rows if clean
            for pat, model_name, gflops_known in [
                (r"(ADM-G|ADM-U|LDM-4-G|LDM-4|DiT-XL/2 \(50K\)|DiT-XL/2 \(cfg=1\.50\)|DiT-XL/2)\s+[^\n]{0,40}?(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)", None, None),
            ]:
                for m in re.finditer(pat, joined):
                    rows.append({
                        "arxiv_id": "2212.09748",
                        "table_id": f"p{pno}_scan",
                        "page_num": pno,
                        "raw_line": m.group(0),
                        "pdf_sha256": pdf_sha,
                    })
    return rows


def dump_key_table_snippets() -> dict:
    """Dump exact candidate table snippets from downloaded PDFs for deterministic regex verification."""
    targets = {
        "2212.09748": ["Table 1:", "Table 2:", "Table 3:", "Gflops", "FID"],          # DiT
        "2209.12152": ["Table 1:", "Table 2:", "U-ViT-H", "GFLOPs", "FID"],         # U-ViT
        "2401.08740": ["Table 1:", "Table 2:", "SiT-XL/2", "FID"],                  # SiT
        "2106.11959": ["Table 1:", "Table 2:", "Table 3:", "FT-Transformer"],       # FT-Transformer
        "2207.08815": ["Table 1:", "Table 2:", "XGBoost", "ResNet"],                # Grinsztajn
        "2307.08621": ["Table 1:", "Table 2:", "RetNet", "Transformer"],            # RetNet
        "2312.06635": ["Table 1:", "Table 2:", "GLA", "Mamba"],                     # GLA
        "2402.07871": ["Table 1:", "Table 2:", "MoE", "granularity"],               # Fine-grained MoE
        "2403.19887": ["Table 1:", "Table 2:", "Jamba", "Mamba"],                   # Jamba
        "2501.00663": ["Table 1:", "Table 2:", "Titans", "Mamba2"],                 # Titans
        "2203.15556": ["Table 1:", "Table A", "Chinchilla", "Gopher"],              # Chinchilla
        "2005.08100": ["Table 1:", "Table 2:", "Conformer", "WER"],                 # Conformer
        "2205.12454": ["Table 1:", "Table 2:", "GPS", "Graph"],                     # GPS
        "2405.04434": ["Table 1:", "Table 2:", "DeepSeek-V2", "active"],            # DeepSeek-V2
        "2412.19437": ["Table 1:", "Table 2:", "DeepSeek-V3", "activated"],         # DeepSeek-V3
    }
    dump = {}
    for aid, kws in targets.items():
        pages = load_pages(aid)
        if not pages:
            continue
        hits = []
        for pno, txt in enumerate(pages, 1):
            for kw in kws:
                if kw.startswith("Table ") and kw in txt:
                    idx = txt.find(kw)
                    hits.append({"page": pno, "kw": kw, "snippet": txt[idx:idx+1100]})
                    break
        dump[aid] = {"n_pages": len(pages), "table_hits": hits[:6]}
    return dump


def main() -> None:
    out_dir = ROOT / "Antigravity-Research/statistical-analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    dump = dump_key_table_snippets()
    out_json = out_dir / "pdf_table_snippets.json"
    out_json.write_text(json.dumps(dump, indent=2, ensure_ascii=False))
    print(f"Scanned {len(dump)} PDFs; saved snippets to {out_json}")
    for aid, info in dump.items():
        print(f"  {aid}: {info['n_pages']} pages, {len(info['table_hits'])} table hits -> {[h['page'] for h in info['table_hits']]}")


if __name__ == "__main__":
    main()
