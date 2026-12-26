#!/usr/bin/env python3
"""Non-destructively sync Cycle 4 / v0.2 normalized tables into universal_ice.sqlite."""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

ROOT = Path("/Users/a/research/CGI asset/Architecture-Language")
NORM = ROOT / "Shared-Data/normalized/antigravity"
RES = ROOT / "Antigravity-Research/results"
DB = ROOT / "Antigravity-Research/data/universal_ice.sqlite"


def main() -> None:
    tables = {
        "unified_1950_2026_obs": pd.read_parquet(NORM / "unified_1950_2026_obs.parquet"),
        "pdf_corpus_catalog": pd.read_parquet(NORM / "pdf_corpus_catalog.parquet"),
        "frontier_2017_2026_pdf_tables": pd.read_parquet(NORM / "frontier_2017_2026_pdf_tables.parquet"),
        "v02_mechanism_audit": pd.read_csv(RES / "v02_mechanism_audit.csv"),
        "v02_cross_domain_interactions": pd.read_csv(RES / "v02_cross_domain_interactions.csv"),
        "graph_primitives_verified": pd.read_csv(RES / "graph_primitives_verified.csv"),
        "v02_paradigm_stats": pd.read_csv(RES / "v02_paradigm_stats.csv"),
    }
    con = sqlite3.connect(DB)
    try:
        for name, df in tables.items():
            df.to_sql(name, con, if_exists="replace", index=False)
            print(f"  [SQLITE] {name:32s}: {len(df):5d} rows")
        cur = con.cursor()
        all_tbls = [r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name").fetchall()]
        print(f"[SQLITE] Total tables in {DB.name}: {len(all_tbls)}")
    finally:
        con.close()


if __name__ == "__main__":
    main()
