#!/usr/bin/env python3
"""Atomic WAL-safe SQLite snapshot exporter for Wave 6 (eliminates Primary WAL omission bug!).

Uses Python `sqlite3.Connection.backup()` on every shard inside `--run-dir`, writes a flat
`wave6_curves.csv`, dumps all `val_probe_v03` JSON summaries into `wave6_rich_probes.json`,
and emits SHA-256 verification checksums for every exported file.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    blob_root = args.run_dir / "blobs"
    curve_rows: list[dict[str, Any]] = []
    probes_out: dict[str, list[dict[str, Any]]] = {}
    manifests_out: dict[str, dict[str, Any]] = {}
    sealed_count = 0
    seen_runs: set[str] = set()

    for dbp in sorted(args.run_dir.glob("archive*.sqlite")):
        dst_db = args.out_dir / dbp.name
        if dst_db.exists():
            dst_db.unlink()
        src = sqlite3.connect(str(dbp), timeout=30.0)
        dst = sqlite3.connect(str(dst_db))
        src.backup(dst)  # Atomic WAL-merged consistent snapshot!
        src.close()
        dst.row_factory = sqlite3.Row

        rows = dst.execute(
            """
            SELECT r.run_id, s.protocol, s.job, bm.path AS man_path
            FROM run r
            JOIN slot s ON s.run_id = r.run_id
            JOIN blob bm ON bm.sha256 = r.manifest
            WHERE r.status = 'sealed'
            """
        ).fetchall()
        for r in rows:
            rid = r["run_id"]
            if rid in seen_runs:
                continue
            seen_runs.add(rid)
            sealed_count += 1
            man = json.loads((blob_root / r["man_path"]).read_text(encoding="utf-8"))
            manifests_out[r["job"]] = {"run_id": rid, "protocol": r["protocol"], **man}

            evs = dst.execute(
                """
                SELECT e.step, sn.actual_f, bm.path AS ep
                FROM evaluation e
                JOIN snapshot sn ON sn.run_id=e.run_id AND sn.step=e.step
                JOIN blob bm ON bm.sha256=e.metrics
                WHERE e.run_id=? AND e.split='test' AND e.target_world='self'
                ORDER BY e.step ASC
                """,
                (rid,),
            ).fetchall()
            for ev in evs:
                m = json.loads((blob_root / ev["ep"]).read_text(encoding="utf-8"))
                curve_rows.append({
                    "job": r["job"],
                    "task": man.get("task"),
                    "model_id": man.get("model_id"),
                    "model": man.get("model_name"),
                    "scale": man.get("scale", "base"),
                    "seed": man.get("seed"),
                    "world": man.get("world"),
                    "lr": man.get("lr"),
                    "cap_f": man.get("cap_f"),
                    "step": int(ev["step"]),
                    "actual_f": int(ev["actual_f"]),
                    "exposure": m.get("exposure"),
                    "distinct_seen": m.get("distinct_seen"),
                    "seq_len": m.get("seq_len"),
                    "error_rate": m.get("error_rate"),
                    "nll_bits": m.get("nll_bits"),
                })

            prs = dst.execute(
                """
                SELECT p.step, p.probe_id, bp.path AS pp
                FROM probe p
                JOIN blob bp ON bp.sha256=p.content
                WHERE p.run_id=?
                ORDER BY p.step ASC
                """,
                (rid,),
            ).fetchall()
            plist = []
            for pr in prs:
                pp = blob_root / pr["pp"]
                if pp.exists():
                    plist.append({
                        "step": int(pr["step"]),
                        "probe_id": pr["probe_id"],
                        "data": json.loads(pp.read_text(encoding="utf-8")),
                    })
            if plist:
                probes_out[r["job"]] = plist
        dst.close()

    csv_p = args.out_dir / "wave6_curves.csv"
    if curve_rows:
        keys = list(curve_rows[0].keys())
        with csv_p.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(curve_rows)

    (args.out_dir / "wave6_manifests.json").write_text(json.dumps(manifests_out, indent=2), encoding="utf-8")
    (args.out_dir / "wave6_rich_probes.json").write_text(json.dumps(probes_out), encoding="utf-8")
    for fn in ("queue_state.json",):
        fp = args.run_dir / fn
        if fp.exists():
            (args.out_dir / fn).write_bytes(fp.read_bytes())

    sums = {p.name: {"sha256": _sha256(p), "nbytes": p.stat().st_size} for p in sorted(args.out_dir.iterdir()) if p.is_file() and p.name != "export_manifest.json"}
    summary = {"sealed_runs": sealed_count, "n_curve_rows": len(curve_rows), "n_runs_with_probes": len(probes_out), "files": sums}
    (args.out_dir / "export_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[ATOMIC EXPORT DONE] sealed={sealed_count} curve_rows={len(curve_rows)} probe_runs={len(probes_out)} -> {args.out_dir}")


if __name__ == "__main__":
    main()
