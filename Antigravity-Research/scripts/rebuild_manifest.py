#!/usr/bin/env python3
"""Deterministically hash all Antigravity Shared-Data and blind-holdout artifacts."""
from __future__ import annotations

import csv
import hashlib
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("/Users/a/research/CGI asset/Architecture-Language")
MANIFEST = ROOT / "Shared-Data/manifests/antigravity/manifest.csv"
TODAY = datetime.now(timezone.utc).strftime("%Y-%m-%d")

SCAN_DIRS = [
    (ROOT / "Shared-Data/raw/antigravity", "raw"),
    (ROOT / "Shared-Data/normalized/antigravity", "normalized"),
    (ROOT / "Shared-Data/metadata/antigravity", "metadata"),
    (ROOT / "Antigravity-Research/experiments/blind_holdout/sealed_pdfs", "quarantined_blind_holdout_pdf"),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for base, kind in SCAN_DIRS:
        if not base.exists():
            continue
        for fp in sorted(base.rglob("*")):
            if not fp.is_file() or fp.name.startswith("."):
                continue
            rel = str(fp.relative_to(ROOT))
            # Compact note for openml json shards
            sub_kind = kind
            if fp.suffix == ".pdf":
                sub_kind = "quarantined_blind_holdout_pdf" if "blind_holdout" in rel else "raw_paper_pdf"
            elif fp.suffix == ".parquet":
                sub_kind = "normalized_parquet"
            elif fp.suffix == ".zip":
                sub_kind = "raw_archive"
            elif fp.suffix == ".txt":
                sub_kind = "extracted_text"
            elif fp.suffix == ".json":
                sub_kind = "raw_metadata_json"
            elif fp.suffix == ".jsonl":
                sub_kind = "raw_api_jsonl"
            rows.append({
                "file_path": rel,
                "kind": sub_kind,
                "source_url": "see_parent_index_or_download_log",
                "sha256": sha256_file(fp),
                "size_bytes": str(fp.stat().st_size),
                "retrieval_date": TODAY,
                "license_or_terms": "public_open_research",
                "notes": "Antigravity Cycle 1 immutable provenance manifest",
            })

    header = ["file_path", "kind", "source_url", "sha256", "size_bytes", "retrieval_date", "license_or_terms", "notes"]
    with open(MANIFEST, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        w.writerows(rows)
    total_mb = sum(int(r["size_bytes"]) for r in rows) / 1e6
    print(f"[MANIFEST] Wrote {len(rows)} entries ({total_mb:.1f} MB) -> {MANIFEST}")


if __name__ == "__main__":
    main()
