#!/usr/bin/env python3
"""Read-only Chinchilla manifest LR & seed-overlap audit across Primary, Wave 3, and Wave 4."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

RBASE = Path("/root/autodl-tmp/ice-research")
OUT = RBASE / "run_wave4" / "chinchilla_lr_manifest_audit.json"


def scan_dir(rdir: Path, keep_tasks: set[str]) -> list[dict]:
    blob_root = rdir / "blobs"
    rows = []
    for db_p in sorted(rdir.glob("archive_*.sqlite")):
        con = sqlite3.connect(f"file:{db_p}?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        try:
            for r in con.execute(
                """
                SELECT sl.protocol, sl.job, r.run_id, bm.path AS man_path
                FROM slot sl JOIN run r ON r.run_id = sl.run_id
                JOIN blob bm ON bm.sha256 = r.manifest
                WHERE r.status = 'sealed'
                """
            ).fetchall():
                man = json.loads((blob_root / r["man_path"]).read_text(encoding="utf-8"))
                task = str(man.get("task", ""))
                if task not in keep_tasks:
                    continue
                rows.append({
                    "dir": rdir.name,
                    "protocol": r["protocol"],
                    "job": r["job"],
                    "run_id": r["run_id"],
                    "task": task,
                    "model_id": int(man["model_id"]),
                    "model": str(man.get("model_name", "")),
                    "scale": str(man.get("scale", "base")),
                    "seed": int(man.get("seed", 0)),
                    "lr_exact": float(man.get("lr", 0.0)),
                    "cap_f": int(man.get("cap_f", 0)),
                    "exposure_cap": int(man.get("exposure_cap", 0)),
                })
        finally:
            con.close()
    return rows


def main() -> None:
    p1 = scan_dir(RBASE / "run_live", {"W_Med"})
    w3 = [x for x in scan_dir(RBASE / "run_wave3", {"W512", "W_Med"}) if x["job"].startswith("W3C-")]
    w4 = [x for x in scan_dir(RBASE / "run_wave4", {"W512", "W_Med"}) if x["job"].startswith("W4B-")]

    # Flag ALL exact 5-tuple overlaps across Primary + W3C + W4B (not just Primary vs wave!)
    all_recs = p1 + w3 + w4
    seen_all: dict[tuple, dict] = {}
    overlaps = []
    for x in all_recs:
        k = (x["model_id"], x["scale"], x["seed"], round(x["lr_exact"], 10), x["cap_f"])
        if k in seen_all:
            first = seen_all[k]
            overlaps.append({
                "kept_job": first["job"], "kept_dir": first["dir"],
                "dup_job": x["job"], "dup_dir": x["dir"],
                "key": list(k),
            })
        else:
            seen_all[k] = x

    # Check W3C vs W4B med LRs per model
    med_lrs: dict[str, dict[str, list[dict]]] = {}
    for x in w3 + w4:
        if x["scale"] == "med" and x["task"] == "W512":
            mk = f"{x['model_id']:02d}_{x['model']}"
            med_lrs.setdefault(mk, {}).setdefault(x["dir"], []).append({
                "job": x["job"], "seed": x["seed"], "lr_exact": x["lr_exact"]
            })

    out = {
        "primary_wmed_count": len(p1),
        "w3c_count": len(w3),
        "w4b_count": len(w4),
        "total_records": len(all_recs),
        "unique_5tuple_count": len(seen_all),
        "all_overlaps": overlaps,
        "overlaps_with_primary_wmed": [ov for ov in overlaps if ov["kept_dir"] == "run_live"],
        "w512_med_lrs_by_model": med_lrs,
        "records": all_recs,
    }
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {OUT} | p1={len(p1)} w3c={len(w3)} w4b={len(w4)} total={len(all_recs)} unique={len(seen_all)} overlaps={len(overlaps)}")
    for ov in overlaps:
        print("  OVERLAP:", ov)
    for mk, dmap in sorted(med_lrs.items()):
        lrs = sorted({(d, item["seed"], item["lr_exact"]) for d, lst in dmap.items() for item in lst})
        print(f"  {mk}: {lrs}")


if __name__ == "__main__":
    main()
