#!/usr/bin/env python3
"""Download complementary controlled benchmark repos & OpenML-CC18 metadata.

Avoids api.github.com (rate limited). Uses direct GitHub archive zips,
raw.githubusercontent.com, OpenML REST API, and Zenodo API.
Saves immutable archives to Shared-Data/raw/antigravity/benchmarks/
and logs SHA-256 hashes in Shared-Data/manifests/antigravity/manifest.csv.
"""
from __future__ import annotations

import csv
import hashlib
import json
import time
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path("/Users/a/research/CGI asset/Architecture-Language")
RAW_BM = ROOT / "Shared-Data/raw/antigravity/benchmarks"
RAW_OML = ROOT / "Shared-Data/raw/antigravity/openml_cc18"
NORM_DIR = ROOT / "Shared-Data/normalized/antigravity"
MANIFEST = ROOT / "Shared-Data/manifests/antigravity/manifest.csv"
TODAY = datetime.now(timezone.utc).strftime("%Y-%m-%d")
UA = "Mozilla/5.0 (compatible; AntigravityICEResearch/1.0)"

ARCHIVES = [
    ("tabzilla_main.zip", "https://github.com/naszilla/tabzilla/archive/refs/heads/main.zip", "MIT/Apache (repo)", "TabZilla tabular DL vs GBDT benchmark repo"),
    ("pythia_main.zip", "https://github.com/EleutherAI/pythia/archive/refs/heads/main.zip", "Apache-2.0", "EleutherAI Pythia checkpoint eval trajectories (14M-12B)"),
    ("lcbench_master.zip", "https://github.com/automl/LCBench/archive/refs/heads/master.zip", "Apache-2.0", "LCBench learning-curve benchmark repo & metadata"),
    ("graphgym_master.zip", "https://github.com/snap-stanford/GraphGym/archive/refs/heads/master.zip", "MIT", "GraphGym GNN design-space repo"),
    ("tabrepo_main.zip", "https://github.com/autogluon/tabrepo/archive/refs/heads/main.zip", "Apache-2.0", "TabRepo tabular benchmark metadata & configs"),
    ("mlperf_training_v4.0_main.zip", "https://github.com/mlcommons/training_results_v4.0/archive/refs/heads/main.zip", "Apache-2.0", "MLPerf Training v4.0 submissions (hardware vs compute audit)"),
    ("scaling_laws_openclip_main.zip", "https://github.com/LAION-AI/scaling-laws-openclip/archive/refs/heads/master.zip", "MIT", "Check OpenCLIP scaling laws repo (master branch)"),
    ("scaling_laws_for_transfer_main.zip", "https://github.com/google-research/google-research/raw/master/scaling_laws_for_transfer/README.md", "Apache-2.0", "Check Google transfer scaling laws readme"),
    ("nasbench_readme.md", "https://raw.githubusercontent.com/google-research/nasbench/master/README.md", "Apache-2.0", "NAS-Bench-101 GCS download info"),
    ("openclip_readme.md", "https://raw.githubusercontent.com/mlfoundations/open_clip/main/README.md", "MIT", "OpenCLIP pretrained model index"),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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


def download_file(url: str, dest: Path, max_bytes: int = 180 * 1024 * 1024, timeout: int = 90) -> tuple[bool, str]:
    if dest.exists() and dest.stat().st_size > 0:
        return True, f"cached ({dest.stat().st_size:,} bytes)"
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            total = 0
            tmp = dest.with_suffix(dest.suffix + ".part")
            with open(tmp, "wb") as f:
                while True:
                    chunk = resp.read(1 << 17)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > max_bytes:
                        tmp.unlink(missing_ok=True)
                        return False, f"exceeded max_bytes ({max_bytes})"
                    f.write(chunk)
            tmp.rename(dest)
            return True, f"downloaded ({total:,} bytes)"
    except Exception as e:
        return False, str(e)


def collect_openml_cc18(manifest_entries: list[dict]) -> dict:
    RAW_OML.mkdir(parents=True, exist_ok=True)
    study_file = RAW_OML / "study_99_openml_cc18.json"
    ok, msg = download_file("https://www.openml.org/api/v1/json/study/99", study_file, timeout=30)
    if not ok:
        print(f"[ERR] OpenML-CC18 study 99: {msg}")
        return {"status": "failed", "error": msg}

    study = json.loads(study_file.read_text())
    data_ids = study.get("study", {}).get("data", {}).get("data_id", [])
    task_ids = study.get("study", {}).get("tasks", {}).get("task_id", [])
    print(f"[OPENML-CC18] {len(data_ids)} datasets, {len(task_ids)} tasks")

    rows = []
    for i, did in enumerate(data_ids):
        qf = RAW_OML / f"qualities_{did}.json"
        if not qf.exists():
            u = f"https://www.openml.org/api/v1/json/data/qualities/{did}"
            ok_q, _ = download_file(u, qf, timeout=20)
            if not ok_q:
                continue
            time.sleep(0.08)
        try:
            qdata = json.loads(qf.read_text()).get("data_qualities", {}).get("quality", [])
            row = {"openml_dataset_id": int(did)}
            for q in qdata:
                name = q.get("name")
                val = q.get("value")
                try:
                    row[name] = float(val)
                except (TypeError, ValueError):
                    row[name] = val
            # Also fetch dataset name/description compactly
            df_file = RAW_OML / f"dataset_{did}.json"
            if not df_file.exists():
                download_file(f"https://www.openml.org/api/v1/json/data/{did}", df_file, timeout=20)
                time.sleep(0.05)
            if df_file.exists():
                dmeta = json.loads(df_file.read_text()).get("data_set_description", {})
                row["dataset_name"] = dmeta.get("name")
                row["format"] = dmeta.get("format")
            rows.append(row)
        except Exception:
            continue

    df = pd.DataFrame(rows)
    out_pq = NORM_DIR / "openml_cc18_tasks.parquet"
    df.to_parquet(out_pq, index=False)
    manifest_entries.append({
        "file_path": "Shared-Data/normalized/antigravity/openml_cc18_tasks.parquet",
        "kind": "normalized_parquet",
        "source_url": "https://www.openml.org/api/v1/json/study/99",
        "sha256": sha256_file(out_pq),
        "size_bytes": str(out_pq.stat().st_size),
        "retrieval_date": TODAY,
        "license_or_terms": "CC-BY 4.0 / OpenML",
        "notes": f"OpenML-CC18 meta-features for {len(df)} datasets ({df.shape[1]} columns)",
    })
    print(f"[OPENML-CC18] Saved {len(df)} datasets x {df.shape[1]} qualities")
    return {"status": "ok", "n_datasets": len(df), "n_cols": df.shape[1]}


def main() -> None:
    RAW_BM.mkdir(parents=True, exist_ok=True)
    NORM_DIR.mkdir(parents=True, exist_ok=True)
    log = {"archives": {}, "openml_cc18": {}}
    manifest_entries = []

    for fname, url, lic, note in ARCHIVES:
        dest = RAW_BM / fname
        print(f"[FETCH] {fname} <- {url}")
        ok, msg = download_file(url, dest)
        entry_info = {"ok": ok, "msg": msg, "url": url}
        if ok and dest.suffix == ".zip":
            try:
                with zipfile.ZipFile(dest) as z:
                    names = z.namelist()
                    entry_info["zip_entries"] = len(names)
                    entry_info["sample_data_files"] = [n for n in names if any(n.endswith(ext) for ext in (".csv", ".tsv", ".json", ".parquet", ".jsonl"))][:15]
            except zipfile.BadZipFile:
                entry_info["ok"] = False
                entry_info["msg"] = "bad zip file"
                dest.unlink(missing_ok=True)
                ok = False
        if ok:
            manifest_entries.append({
                "file_path": f"Shared-Data/raw/antigravity/benchmarks/{fname}",
                "kind": "raw_archive" if dest.suffix == ".zip" else "raw_doc",
                "source_url": url,
                "sha256": sha256_file(dest),
                "size_bytes": str(dest.stat().st_size),
                "retrieval_date": TODAY,
                "license_or_terms": lic,
                "notes": note,
            })
        log["archives"][fname] = entry_info
        print(f"  -> {ok}: {msg} | zip_entries={entry_info.get('zip_entries')}")

    # Check Zenodo for LCBench / TabRepo / GraphGym open mirrors
    for qname, query in [("lcbench_zenodo", "LCBench"), ("tabzilla_zenodo", "TabZilla"), ("graphgym_zenodo", "GraphGym")]:
        try:
            u = f"https://zenodo.org/api/records?q={query}&size=3"
            req = urllib.request.Request(u, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=15) as r:
                zres = json.loads(r.read().decode())
                hits = []
                for h in zres.get("hits", {}).get("hits", []):
                    files = [{"key": f.get("key"), "size": f.get("size"), "link": (f.get("links") or {}).get("self")} for f in h.get("files", [])]
                    hits.append({"id": h.get("id"), "title": (h.get("metadata") or {}).get("title"), "files": files[:5]})
                log[qname] = hits
                print(f"[ZENODO] {qname}: {len(hits)} hits")
        except Exception as e:
            log[qname] = {"error": str(e)}

    # Also test OpenML-CC18 directly
    log["openml_cc18"] = collect_openml_cc18(manifest_entries)

    # Probe direct Pythia evals & MLPerf results & NAS-Bench-101 info
    meta_out = RAW_BM / "download_log.json"
    meta_out.write_text(json.dumps(log, indent=2))
    append_manifest_batch(manifest_entries)
    print(f"[DONE] Saved download log to {meta_out}, logged {len(manifest_entries)} manifest entries.")


if __name__ == "__main__":
    main()
