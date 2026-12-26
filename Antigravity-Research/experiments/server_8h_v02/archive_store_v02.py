#!/usr/bin/env python3
"""Content-addressed SQLite + chunked Parquet ArchiveStore for Server-8h v0.2.

Features:
  - Atomic blob write: temp file -> fsync -> os.replace -> dir_fsync.
  - Deterministic SHA-256 run_id (hardware-free) & checkpoint_id.
  - Single-writer SQLite WAL coordinator transactions with lease claiming.
  - Chunked Parquet event segments (avoids 600k+ tiny files & fsync storms).
  - Rolling FP32 resume bundle pruning (retains init + latest 2 + final).
  - Strictly read-only post-seal re-scoring (`mode=ro` SQLite URI).
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import sqlite3
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

SCHEMA_SQL = Path(__file__).resolve().with_name("archive_v02.sql")


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def _dir_fsync(directory: Path) -> None:
    try:
        fd = os.open(str(directory), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def compute_run_id(manifest: dict[str, Any]) -> str:
    """Compute hardware-independent SHA-256 run identity from canonical manifest."""
    forbidden = {"gpu_id", "gpu_uuid", "hostname", "output_dir", "timestamp", "display_name"}
    clean = {k: v for k, v in manifest.items() if k not in forbidden}
    return hashlib.sha256(canonical_json_bytes(clean)).hexdigest()


def compute_checkpoint_id(state_dict: dict[str, Any]) -> str:
    import torch

    h = hashlib.sha256()
    for k in sorted(state_dict.keys()):
        v = state_dict[k]
        h.update(k.encode("utf-8"))
        if torch.is_tensor(v):
            t = v.detach().cpu().contiguous()
            h.update(str(t.dtype).encode("utf-8"))
            h.update(str(tuple(t.shape)).encode("utf-8"))
            h.update(t.view(torch.uint8).numpy().tobytes())
        else:
            h.update(repr(v).encode("utf-8"))
    return h.hexdigest()


class ArchiveStore:
    def __init__(self, root_dir: Path, db_path: Path | None = None) -> None:
        self.root_dir = Path(root_dir)
        self.blob_root = self.root_dir / "blobs"
        self.blob_root.mkdir(parents=True, exist_ok=True)
        self.db_path = Path(db_path) if db_path else (self.root_dir / "archive_v02.sqlite")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.con = sqlite3.connect(str(self.db_path), timeout=30.0)
        self.con.row_factory = sqlite3.Row
        self.con.executescript(SCHEMA_SQL.read_text(encoding="utf-8"))

    def close(self) -> None:
        self.con.close()

    def put_blob(self, data: bytes, kind: str) -> str:
        """Atomically persist bytes under content-addressed path and register in `blob`."""
        sha = hashlib.sha256(data).hexdigest()
        rel = Path(sha[:2]) / sha
        dest = self.blob_root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            fd, tmp_name = tempfile.mkstemp(dir=str(dest.parent), prefix=".tmp_")
            try:
                with os.fdopen(fd, "wb") as f:
                    f.write(data)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp_name, dest)
                _dir_fsync(dest.parent)
            except Exception:
                if os.path.exists(tmp_name):
                    os.unlink(tmp_name)
                raise
        self.con.execute(
            "INSERT OR IGNORE INTO blob(sha256, path, kind, nbytes, verified_at) VALUES(?,?,?,?,?)",
            (sha, str(rel), kind, len(data), _utcnow()),
        )
        return sha

    def put_json(self, obj: Any, kind: str = "json") -> str:
        return self.put_blob(canonical_json_bytes(obj), kind)

    def put_parquet_rows(self, rows: list[dict[str, Any]], kind: str = "event_parquet") -> str:
        tbl = pa.Table.from_pylist(rows)
        buf = io.BytesIO()
        pq.write_table(tbl, buf, compression="zstd")
        return self.put_blob(buf.getvalue(), kind)

    def get_blob_bytes(self, sha: str) -> bytes:
        row = self.con.execute("SELECT path FROM blob WHERE sha256=?", (sha,)).fetchone()
        if row is None:
            raise KeyError(f"Unknown blob sha256={sha}")
        return (self.blob_root / row["path"]).read_bytes()

    def register_run(self, protocol: str, job: str, manifest: dict[str, Any], graph_primitives: dict[str, Any] | None = None) -> str:
        run_id = compute_run_id(manifest)
        with self.con:
            m_sha = self.put_json(manifest, "manifest")
            gp_sha = self.put_json(graph_primitives, "graph_primitives") if graph_primitives is not None else None
            self.con.execute(
                "INSERT OR IGNORE INTO run(run_id, manifest, graph_primitives, status, created_at) VALUES(?,?,?,'ready',?)",
                (run_id, m_sha, gp_sha, _utcnow()),
            )
            self.con.execute(
                "INSERT OR REPLACE INTO slot(protocol, job, run_id) VALUES(?,?,?)",
                (protocol, job, run_id),
            )
            self.con.execute(
                "INSERT INTO audit(run_id, ts, kind, detail) VALUES(?,?,?,?)",
                (run_id, _utcnow(), "register", f"protocol={protocol},job={job}"),
            )
        return run_id

    def claim_run(self, run_id: str, owner: str, lease_until: str) -> bool:
        with self.con:
            cur = self.con.execute(
                """UPDATE run
                   SET status='leased', lease_owner=?, lease_until=?, attempt=attempt+1
                   WHERE run_id=? AND status IN ('ready','paused')""",
                (owner, lease_until, run_id),
            )
            return cur.rowcount == 1

    def heartbeat_lease(self, run_id: str, owner: str, lease_until: str) -> bool:
        with self.con:
            cur = self.con.execute(
                "UPDATE run SET lease_until=? WHERE run_id=? AND status='leased' AND lease_owner=?",
                (lease_until, run_id, owner),
            )
            return cur.rowcount == 1

    def append_event_segment(
        self,
        run_id: str,
        seg_idx: int,
        rows: list[dict[str, Any]],
    ) -> str:
        if not rows:
            raise ValueError("Empty event segment")
        step_start = int(rows[0]["step"])
        step_end = int(rows[-1]["step"])
        actual_f_end = int(rows[-1]["actual_f"])
        exposure_end = int(rows[-1]["exposure"])
        distinct_seen_end = int(rows[-1]["distinct_seen"])
        with self.con:
            p_sha = self.put_parquet_rows(rows, "event_parquet")
            self.con.execute(
                """INSERT INTO event_segment(
                     run_id, seg_idx, step_start, step_end,
                     actual_f_end, exposure_end, distinct_seen_end, parquet_blob
                   ) VALUES(?,?,?,?,?,?,?,?)""",
                (run_id, seg_idx, step_start, step_end, actual_f_end, exposure_end, distinct_seen_end, p_sha),
            )
        return p_sha

    def save_snapshot(
        self,
        run_id: str,
        step: int,
        actual_f: int,
        weights_bytes: bytes,
        weights_dtype: str,
        reason: str,
        resume_bytes: bytes | None = None,
        keep_rolling_resume: int = 2,
    ) -> tuple[str, str | None]:
        with self.con:
            w_sha = self.put_blob(weights_bytes, f"weights_{weights_dtype}")
            r_sha = self.put_blob(resume_bytes, "resume_bundle") if resume_bytes is not None else None
            self.con.execute(
                """INSERT OR REPLACE INTO snapshot(run_id, step, actual_f, weights_dtype, weights, resume_bundle, reason)
                   VALUES(?,?,?,?,?,?,?)""",
                (run_id, step, actual_f, weights_dtype, w_sha, r_sha, reason),
            )
            # Prune intermediate rolling resume bundle references (keep init step=0, final, and latest K)
            if r_sha is not None and keep_rolling_resume >= 1:
                rows = self.con.execute(
                    "SELECT step FROM snapshot WHERE run_id=? AND resume_bundle IS NOT NULL ORDER BY step ASC",
                    (run_id,),
                ).fetchall()
                steps_with_res = [int(r["step"]) for r in rows]
                protected = set(steps_with_res[:1] + steps_with_res[-keep_rolling_resume:])
                for st in steps_with_res:
                    if st not in protected:
                        old_row = self.con.execute(
                            "SELECT resume_bundle FROM snapshot WHERE run_id=? AND step=?",
                            (run_id, st),
                        ).fetchone()
                        self.con.execute(
                            "UPDATE snapshot SET resume_bundle=NULL WHERE run_id=? AND step=?",
                            (run_id, st),
                        )
                        if old_row and old_row["resume_bundle"]:
                            old_sha = old_row["resume_bundle"]
                            still_ref = self.con.execute(
                                "SELECT 1 FROM snapshot WHERE resume_bundle=? LIMIT 1", (old_sha,)
                            ).fetchone()
                            if still_ref is None:
                                b_row = self.con.execute("SELECT path FROM blob WHERE sha256=?", (old_sha,)).fetchone()
                                if b_row:
                                    fp = self.blob_root / b_row["path"]
                                    if fp.exists():
                                        try:
                                            fp.unlink()
                                        except OSError:
                                            pass
                                    self.con.execute("DELETE FROM blob WHERE sha256=?", (old_sha,))
        return w_sha, r_sha

    def record_evaluation(
        self,
        run_id: str,
        step: int,
        evaluator_spec: dict[str, Any],
        split: str,
        target_world: str,
        sample_outputs_bytes: bytes,
        metrics: dict[str, Any],
        eval_f: int = 0,
    ) -> None:
        with self.con:
            ev_sha = self.put_json(evaluator_spec, "evaluator")
            out_sha = self.put_blob(sample_outputs_bytes, "sample_outputs")
            m_sha = self.put_json(metrics, "eval_metrics")
            self.con.execute(
                """INSERT OR IGNORE INTO evaluation(
                     run_id, step, evaluator, split, target_world, sample_outputs, metrics, eval_f
                   ) VALUES(?,?,?,?,?,?,?,?)""",
                (run_id, step, ev_sha, split, target_world, out_sha, m_sha, eval_f),
            )

    def record_probe(self, run_id: str, step: int, probe_id: str, payload: dict[str, Any]) -> str:
        with self.con:
            c_sha = self.put_json(payload, "probe")
            self.con.execute(
                "INSERT OR REPLACE INTO probe(run_id, step, probe_id, content) VALUES(?,?,?,?)",
                (run_id, step, probe_id, c_sha),
            )
            return c_sha

    def pause_run(self, run_id: str, reason: str = "manual_pause") -> None:
        with self.con:
            self.con.execute(
                "UPDATE run SET status='paused', lease_owner=NULL, lease_until=NULL, reason=? WHERE run_id=?",
                (reason, run_id),
            )
            self.con.execute("INSERT INTO audit(run_id, ts, kind, detail) VALUES(?,?,?,?)", (run_id, _utcnow(), "pause", reason))

    def seal_run(self, run_id: str, reason: str = "completed") -> None:
        with self.con:
            self.con.execute(
                "UPDATE run SET status='sealed', lease_owner=NULL, lease_until=NULL, reason=? WHERE run_id=?",
                (reason, run_id),
            )
            self.con.execute("INSERT INTO audit(run_id, ts, kind, detail) VALUES(?,?,?,?)", (run_id, _utcnow(), "seal", reason))

    def drop_run_resume_bundles(self, run_id: str) -> int:
        """Delete heavy FP32 resume_bundle blobs after a run is sealed (keeps weights_bf16 intact)."""
        freed = 0
        with self.con:
            shas = [
                r["resume_bundle"]
                for r in self.con.execute(
                    "SELECT DISTINCT resume_bundle FROM snapshot WHERE run_id=? AND resume_bundle IS NOT NULL",
                    (run_id,),
                ).fetchall()
            ]
            self.con.execute("UPDATE snapshot SET resume_bundle=NULL WHERE run_id=?", (run_id,))
            for old_sha in shas:
                still_ref = self.con.execute(
                    "SELECT 1 FROM snapshot WHERE resume_bundle=? LIMIT 1", (old_sha,)
                ).fetchone()
                if still_ref is not None:
                    continue
                b_row = self.con.execute("SELECT path, nbytes FROM blob WHERE sha256=?", (old_sha,)).fetchone()
                if b_row:
                    fp = self.blob_root / b_row["path"]
                    if fp.exists() or fp.is_symlink():
                        try:
                            fp.unlink()
                        except OSError:
                            pass
                    freed += int(b_row["nbytes"])
                    self.con.execute("DELETE FROM blob WHERE sha256=?", (old_sha,))
            self.con.execute(
                "INSERT INTO audit(run_id, ts, kind, detail) VALUES(?,?,?,?)",
                (run_id, _utcnow(), "drop_resume_on_seal", f"freed_bytes={freed}"),
            )
        return freed

    def get_latest_resume(self, run_id: str) -> tuple[int, bytes] | None:
        row = self.con.execute(
            "SELECT step, resume_bundle FROM snapshot WHERE run_id=? AND resume_bundle IS NOT NULL ORDER BY step DESC LIMIT 1",
            (run_id,),
        ).fetchone()
        if row is None:
            return None
        return int(row["step"]), self.get_blob_bytes(row["resume_bundle"])

    def verify_integrity(self) -> dict[str, Any]:
        fk_errs = list(self.con.execute("PRAGMA foreign_key_check"))
        checked = 0
        bad = []
        for row in self.con.execute("SELECT sha256, path, nbytes FROM blob").fetchall():
            fp = self.blob_root / row["path"]
            checked += 1
            if not fp.exists():
                bad.append((row["sha256"], "missing"))
                continue
            raw = fp.read_bytes()
            if len(raw) != int(row["nbytes"]) or hashlib.sha256(raw).hexdigest() != row["sha256"]:
                bad.append((row["sha256"], "corrupt"))
        return {"fk_errors": len(fk_errs), "blobs_checked": checked, "corrupt_or_missing": bad, "ok": len(fk_errs) == 0 and len(bad) == 0}


def rescore_readonly(
    db_path: Path,
    blob_root: Path,
    run_id: str,
    new_thresholds: list[float],
    split: str = "test",
    target_world: str = "self",
    metric_key: str = "error_rate",
) -> dict[str, Any]:
    """Strictly read-only re-scoring on sealed predictions (zero writes, zero retraining)."""
    uri = f"file:{Path(db_path).resolve()}?mode=ro"
    con = sqlite3.connect(uri, uri=True)
    con.row_factory = sqlite3.Row
    try:
        rows = con.execute(
            """SELECT e.step, s.actual_f, b_out.path AS out_path, b_m.path AS m_path
               FROM evaluation e
               JOIN snapshot s ON s.run_id=e.run_id AND s.step=e.step
               JOIN blob b_out ON b_out.sha256=e.sample_outputs
               JOIN blob b_m ON b_m.sha256=e.metrics
               WHERE e.run_id=? AND e.split=? AND e.target_world=?
               ORDER BY s.actual_f ASC, e.step ASC""",
            (run_id, split, target_world),
        ).fetchall()
        curve = []
        for r in rows:
            m = json.loads((Path(blob_root) / r["m_path"]).read_text(encoding="utf-8"))
            raw_npz = np.load(io.BytesIO((Path(blob_root) / r["out_path"]).read_bytes()))
            # Recompute risk directly from saved per-sample or compact per-block outputs!
            if metric_key == "error_rate" and "preds" in raw_npz and "targets" in raw_npz:
                val = float(np.mean(raw_npz["preds"] != raw_npz["targets"]))
            elif metric_key == "error_rate" and "block_error_rate" in raw_npz and "block_n_bytes" in raw_npz:
                w = raw_npz["block_n_bytes"].astype(np.float64)
                val = float(np.sum(raw_npz["block_error_rate"].astype(np.float64) * w) / max(float(np.sum(w)), 1.0))
            elif metric_key == "nll_bits" and "nll_bits_per_sample" in raw_npz:
                val = float(np.mean(raw_npz["nll_bits_per_sample"]))
            elif metric_key == "nll_bits" and "block_nll_bits" in raw_npz and "block_n_bytes" in raw_npz:
                w = raw_npz["block_n_bytes"].astype(np.float64)
                val = float(np.sum(raw_npz["block_nll_bits"].astype(np.float64) * w) / max(float(np.sum(w)), 1.0))
            else:
                val = float(m[metric_key])
            curve.append({"step": int(r["step"]), "actual_f": int(r["actual_f"]), "risk": val})

        # Compute exact discrete crossing brackets [l, u] for each requested threshold
        crossings: dict[str, dict[str, Any]] = {}
        for th in new_thresholds:
            hit = None
            prev_f = None
            for pt in curve:
                if pt["risk"] <= th:
                    hit = {"reached": True, "l_f": prev_f if prev_f is not None else pt["actual_f"], "u_f": pt["actual_f"], "risk_at_u": pt["risk"]}
                    break
                prev_f = pt["actual_f"]
            if hit is None:
                hit = {"reached": False, "l_f": None, "u_f": None, "min_risk": min((c["risk"] for c in curve), default=None)}
            crossings[str(th)] = hit

        # Reachable coverage & continuous log-budget AUC (normalized on [0, 1] using first point as baseline L0)
        n_reach = sum(1 for v in crossings.values() if v["reached"])
        r_reach = n_reach / max(len(new_thresholds), 1)
        pos = [c for c in curve if c["actual_f"] > 0]
        auc = None
        if len(pos) >= 2:
            l0 = max(curve[0]["risk"], 1e-9)
            xs = np.log2(np.array([c["actual_f"] for c in pos], dtype=np.float64))
            ys = np.clip(1.0 - np.array([c["risk"] for c in pos], dtype=np.float64) / l0, 0.0, 1.0)
            span = max(float(xs[-1] - xs[0]), 1e-9)
            auc = float(np.trapezoid(ys, xs) / span)

        return {
            "run_id": run_id,
            "n_points": len(curve),
            "metric_key": metric_key,
            "r_reach": r_reach,
            "auc_log_budget": auc,
            "crossings": crossings,
            "curve": curve,
        }
    finally:
        con.close()
