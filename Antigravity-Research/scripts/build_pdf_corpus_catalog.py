#!/usr/bin/env python3
"""Build master SHA-256 deduplicated catalog of all non-blind PDFs on disk.

Scans read-only Codex source dirs + Antigravity Shared-Data papers dir.
NEVER modifies any source PDF or touches quarantined blind_holdout/sealed_pdfs/.

Outputs:
  Shared-Data/normalized/antigravity/pdf_corpus_catalog.parquet
  Antigravity-Research/literature/pdf_corpus_catalog.csv
"""
from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

import fitz
import pandas as pd

ROOT = Path("/Users/a/research/CGI asset/Architecture-Language")
OUT_PARQUET = ROOT / "Shared-Data/normalized/antigravity/pdf_corpus_catalog.parquet"
OUT_CSV = ROOT / "Antigravity-Research/literature/pdf_corpus_catalog.csv"

SCAN_DIRS = [
    ("Shared-Data/raw/antigravity/papers", 0),
    ("Empirical-Atlas/sources", 1),
    ("Structure-Test/sources", 2),
    ("Training-History/raw", 3),
    ("Transfer-Scale/raw", 4),
]

ARXIV_RE = re.compile(r"\b(\d{4}\.\d{4,5})(?:v\d+)?\b")
DATE_RE = re.compile(
    r"\b(20\d{2}|19\d{2})[-/](0[1-9]|1[0-2])(?:[-/](0[1-9]|[12]\d|3[01]))?\b"
)
MONTH_MAP = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}
TEXT_DATE_RE = re.compile(
    r"\b(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t|tember)?|Oct(?:ober)?|Nov(?:ember)?|"
    r"Dec(?:ember)?)\s+(?:\d{1,2},?\s+)?(19\d{2}|20\d{2})\b",
    re.I,
)
TEXT_DATE_RE2 = re.compile(
    r"\b\d{1,2}\s+(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t|tember)?|Oct(?:ober)?|Nov(?:ember)?|"
    r"Dec(?:ember)?)\s+(19\d{2}|20\d{2})\b",
    re.I,
)

# Known publication dates for non-arXiv slug PDFs
KNOWN_SLUGS = {
    "lecun": ("1998-11", "Gradient-Based Learning Applied to Document Recognition"),
    "zip89": ("1989-12", "Backpropagation Applied to Handwritten Zip Code Recognition"),
    "adaline": ("1960-08", "Adaptive Switching Circuits (ADALINE)"),
    "efficiency": ("2020-05", "Measuring the Algorithmic Efficiency of Neural Networks"),
    "moe": ("2017-01", "Outrageously Large Neural Networks: Sparsely-Gated MoE"),
    "gshard": ("2020-06", "GShard: Scaling Giant Models with Conditional Computation"),
    "switch": ("2021-01", "Switch Transformers: Scaling to Trillion Parameter Models"),
    "heads": ("2019-05", "Are Sixteen Heads Really Better than One?"),
    "ptb14": ("2014-09", "Recurrent Neural Network Regularization"),
    "attres": ("2026-03", "Attention Residuals (Kimi Technical Report)"),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_title_from_page0(doc: fitz.Document, fallback: str) -> str:
    if len(doc) == 0:
        return fallback
    pg = doc[0]
    blocks = pg.get_text("dict").get("blocks", [])
    best_lines: list[tuple[float, float, str]] = []
    for b in blocks:
        if b.get("type") != 0:
            continue
        for ln in b.get("lines", []):
            spans = ln.get("spans", [])
            if not spans:
                continue
            txt = re.sub(r"\s+", " ", "".join(s.get("text", "") for s in spans)).strip()
            if not txt or len(txt) < 4:
                continue
            if re.match(r"^(arXiv:|Published as|Under review|Preprint|Journal of|IEEE|Proceedings|202\d-\d{2})", txt, re.I):
                continue
            max_sz = max(float(s.get("size", 0.0)) for s in spans)
            y0 = float(ln.get("bbox", [0, 999])[1])
            if y0 < pg.rect.height * 0.45:
                best_lines.append((max_sz, y0, txt))
    if not best_lines:
        return fallback
    top_sz = max(x[0] for x in best_lines)
    title_parts = [t for sz, y, t in sorted(best_lines, key=lambda x: x[1]) if sz >= top_sz * 0.88]
    title = re.sub(r"\s+", " ", " ".join(title_parts[:3])).strip()
    return title[:180] if len(title) >= 5 else fallback


def infer_arxiv_and_date(stem: str, p0_text: str) -> tuple[str | None, int | None, int | None]:
    arxiv_id = None
    m_fn = ARXIV_RE.search(stem)
    if m_fn:
        arxiv_id = m_fn.group(1)
    else:
        m_p0 = ARXIV_RE.search(p0_text[:1500])
        if m_p0:
            arxiv_id = m_p0.group(1)

    if stem in KNOWN_SLUGS:
        ym = KNOWN_SLUGS[stem][0]
        y, mo = ym.split("-")
        return arxiv_id, int(y), int(mo)

    if arxiv_id:
        yy = int(arxiv_id[:2])
        mm = int(arxiv_id[2:4])
        if 1 <= mm <= 12 and 7 <= yy <= 26:
            return arxiv_id, 2000 + yy, mm

    m_d = DATE_RE.search(p0_text[:1200])
    if m_d:
        return arxiv_id, int(m_d.group(1)), int(m_d.group(2))
    m_t2 = TEXT_DATE_RE2.search(p0_text[:1500])
    if m_t2:
        return arxiv_id, int(m_t2.group(2)), MONTH_MAP[m_t2.group(1).lower()]
    m_t1 = TEXT_DATE_RE.search(p0_text[:1500])
    if m_t1:
        return arxiv_id, int(m_t1.group(2)), MONTH_MAP[m_t1.group(1).lower()]
    return arxiv_id, None, None


def load_extracted_sets() -> tuple[set[str], set[str], set[str], set[str]]:
    norm = ROOT / "Shared-Data/normalized/antigravity"
    ext_v2: set[str] = set()
    ext_classic: set[str] = set()
    ext_frontier_v4: set[str] = set()
    ext_rel_all: set[str] = set()

    p2 = norm / "paper_controlled_tables_v2.parquet"
    if p2.exists():
        df2 = pd.read_parquet(p2)
        if "arxiv_id" in df2.columns:
            ext_v2.update(str(x).strip() for x in df2["arxiv_id"].dropna().unique())
        if "pdf_sha256" in df2.columns:
            ext_rel_all.update(str(x).strip() for x in df2["pdf_sha256"].dropna().unique())

    pc = norm / "classic_mechanism_tables.parquet"
    if pc.exists():
        dfc = pd.read_parquet(pc)
        if "pdf_rel" in dfc.columns:
            for r in dfc["pdf_rel"].dropna().unique():
                ext_classic.add(Path(str(r)).stem)
        if "pdf_sha256" in dfc.columns:
            ext_classic.update(str(x).strip() for x in dfc["pdf_sha256"].dropna().unique())

    pf = norm / "frontier_2017_2026_pdf_tables.parquet"
    if pf.exists():
        dff = pd.read_parquet(pf)
        if "pdf_rel" in dff.columns:
            for r in dff["pdf_rel"].dropna().unique():
                ext_frontier_v4.add(Path(str(r)).stem)
        if "arxiv_id" in dff.columns:
            ext_frontier_v4.update(str(x).strip() for x in dff["arxiv_id"].dropna().unique())
        if "pdf_sha256" in dff.columns:
            ext_frontier_v4.update(str(x).strip() for x in dff["pdf_sha256"].dropna().unique())

    return ext_v2, ext_classic, ext_frontier_v4, ext_rel_all


def main() -> None:
    ext_v2, ext_classic, ext_frontier_v4, ext_v2_sha = load_extracted_sets()

    # Gather all files with directory priority
    found: list[tuple[int, str, Path]] = []
    for drel, prio in SCAN_DIRS:
        dp = ROOT / drel
        if not dp.exists():
            continue
        for fp in sorted(dp.rglob("*.pdf")):
            if "blind_holdout" in str(fp):
                continue
            found.append((prio, str(fp.relative_to(ROOT)), fp))

    # Deduplicate by exact SHA-256
    by_sha: dict[str, dict] = {}
    for prio, rel, fp in sorted(found, key=lambda x: (x[0], x[1])):
        sha = sha256_file(fp)
        if sha in by_sha:
            by_sha[sha]["duplicate_paths"].append(rel)
            continue
        by_sha[sha] = {
            "canonical_rel_path": rel,
            "fp": fp,
            "sha256": sha,
            "size_bytes": fp.stat().st_size,
            "duplicate_paths": [],
        }

    records = []
    for sha, info in sorted(by_sha.items(), key=lambda kv: kv[1]["canonical_rel_path"]):
        fp: Path = info["fp"]
        rel: str = info["canonical_rel_path"]
        stem = fp.stem
        try:
            doc = fitz.open(fp)
            n_pages = len(doc)
            p0_text = doc[0].get_text("text") if n_pages > 0 else ""
            meta_title = (doc.metadata or {}).get("title") or ""
            title = KNOWN_SLUGS[stem][1] if stem in KNOWN_SLUGS else extract_title_from_page0(doc, meta_title or stem)
            title = re.sub(r"\s+", " ", title).strip()
            total_chars = 0
            tbl_caps = 0
            flop_pages = 0
            for pg in doc:
                t = pg.get_text("text")
                total_chars += len(t)
                tbl_caps += len(re.findall(r"\bTable\s+\d+\s*[:\.]", t))
                if re.search(r"\b(FLOPs?|PFLOPs?|TFLOPs?|GFLOPs?|6ND)\b", t, re.I):
                    flop_pages += 1
            doc.close()
        except Exception as e:
            n_pages, p0_text, title, total_chars, tbl_caps, flop_pages = -1, "", f"ERR:{e}", 0, 0, 0

        arxiv_id, pub_year, pub_month = infer_arxiv_and_date(stem, p0_text)
        pdf_id = f"arxiv:{arxiv_id}" if arxiv_id else f"slug:{stem}"

        keys = {stem, sha}
        if arxiv_id:
            keys.add(arxiv_id)

        statuses = []
        if keys & ext_frontier_v4:
            statuses.append("extracted_frontier_v4")
        if (keys & ext_v2) or (sha in ext_v2_sha):
            statuses.append("extracted_v2")
        if keys & ext_classic:
            statuses.append("extracted_classic")
        extraction_status = "+".join(statuses) if statuses else "catalog_only"

        is_scanned = (total_chars < 500 and n_pages > 0)
        if is_scanned:
            grade_pot = "D_scanned_or_no_text"
        elif flop_pages >= 2 and tbl_caps >= 2:
            grade_pot = "A_or_B_compute_and_tables"
        elif tbl_caps >= 2:
            grade_pot = "B_tables_analytical_C"
        elif flop_pages >= 1:
            grade_pot = "C_plots_or_text_flops"
        else:
            grade_pot = "C_or_D_context_only"

        records.append({
            "pdf_id": pdf_id,
            "arxiv_id": arxiv_id or "",
            "stem": stem,
            "canonical_rel_path": rel,
            "duplicate_count": len(info["duplicate_paths"]),
            "duplicate_paths": ";".join(info["duplicate_paths"]),
            "sha256": sha,
            "size_bytes": int(info["size_bytes"]),
            "n_pages": int(n_pages),
            "title": title,
            "pub_year": pub_year if pub_year is not None else float("nan"),
            "pub_month": pub_month if pub_month is not None else float("nan"),
            "table_caption_count": int(tbl_caps),
            "flop_mention_pages": int(flop_pages),
            "total_text_chars": int(total_chars),
            "is_scanned_low_text": bool(is_scanned),
            "extraction_status": extraction_status,
            "evidence_grade_potential": grade_pot,
            "source_namespace": "antigravity" if rel.startswith("Shared-Data/raw/antigravity") else "codex_readonly_ref",
        })

    df = pd.DataFrame(records)
    OUT_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT_PARQUET, index=False)
    df.to_csv(OUT_CSV, index=False)

    print(f"[CATALOG] Total scanned={len(found)}, unique SHA-256={len(df)}, duplicates={len(found)-len(df)}")
    print("  By extraction_status:")
    for k, v in df["extraction_status"].value_counts().items():
        print(f"    {k:38s}: {v}")
    print("  By evidence_grade_potential:")
    for k, v in df["evidence_grade_potential"].value_counts().items():
        print(f"    {k:38s}: {v}")
    print(f"  Scanned/low-text PDFs: {int(df['is_scanned_low_text'].sum())}")
    if int(df["is_scanned_low_text"].sum()) > 0:
        print("   ", df[df["is_scanned_low_text"]]["canonical_rel_path"].tolist())
    print(f"  Saved: {OUT_PARQUET}")
    print(f"  Saved: {OUT_CSV}")


if __name__ == "__main__":
    main()
