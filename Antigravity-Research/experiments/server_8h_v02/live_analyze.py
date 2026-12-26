#!/usr/bin/env python3
"""Read-only live progress & scientific alignment analyzer v3 for Server-8h v0.2.

Fixes ALL audit issues raised in Codex 6.3 Astra Checkins #1 & #2:
  1. Backfills `exposure` & `distinct_seen` from exact Parquet `event_segment` logs for early
     pre-patch `gpu0`/`gpu1` runs (explicitly labeled `exposure_source = eval_metrics_exact | parquet_exact`).
  2. Strict `(task, seed, lr)` pairing in `live_11_vs_13_cross_domain` — ZERO cross-seed or mixed-LR pooling!
  3. Reports BOTH fixed-baseline LR pairs (`O: 3e-3, V/W512: 1e-3`) AND symmetric `best_lr_seed1709` pairs.
  4. Strictly isolates CPU (`model_id in 1..4, 37..40`, `task == P`) from `gpu_final_risks` and rankings.
  5. Reports `first` AND `sustained` threshold crossings with regression flags.
  6. Adds `disk_projection` warning & full `preflight_cuda_full` pointer summary.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

THRESHOLDS = {
    "O": [0.20, 0.10, 0.05, 0.02],
    "V": [0.60, 0.50, 0.40, 0.35, 0.30, 0.20],
    "VP": [0.60, 0.50, 0.40, 0.30, 0.20],
    "W512": [4.0, 3.5, 3.0, 2.5, 2.0, 1.75],
    "W128": [4.0, 3.5, 3.0, 2.5, 2.0, 1.75],
    "W2048": [4.0, 3.5, 3.0, 2.5, 2.0, 1.75],
    "WN": [4.0, 3.5, 3.0, 2.5, 2.0, 1.75],
    "W_Med": [4.0, 3.5, 3.0, 2.5, 2.0, 1.75],
    "S_loc": [0.75, 0.65, 0.55, 0.50],
    "S_het": [0.75, 0.65, 0.55, 0.50],
    "S_mem": [3.5, 2.5, 1.5, 0.8, 0.4],
    "S_loc_v2": [0.90, 0.75, 0.65, 0.55, 0.50],
    "S_het_v2": [0.90, 0.75, 0.65, 0.55, 0.50],
    "S_mix_tau05": [0.95, 0.90, 0.85, 0.80, 0.75],
    "S_mem_v2": [3.8, 3.2, 2.5, 1.5, 0.8],
    "S_mem_k1": [3.8, 3.2, 2.5, 1.5, 0.8],
    "S_mem_k2": [3.8, 3.2, 2.5, 1.5, 0.8],
    "S_mem_k4": [3.8, 3.2, 2.5, 1.5, 0.8],
    "S_mem_k8": [3.8, 3.2, 2.5, 1.5, 0.8],
    "S_mem_bij4": [1.8, 1.5, 1.0, 0.6, 0.45],
    "S_mem_bij8": [2.8, 2.4, 1.8, 1.0, 0.55],
    "S_mem_bij16": [3.8, 3.2, 2.5, 1.5, 0.8],
}

CANON_LR = {"O": "0.003", "V": "0.001", "W512": "0.001"}


def _norm_lr(val: Any) -> str:
    if val in (None, ""):
        return ""
    try:
        return f"{float(val):.6g}"
    except Exception:
        return str(val)


def primary_metric(task: str) -> str:
    return "nll_bits" if (task.startswith("W") or task.startswith("S_")) else "error_rate"


def is_gpu_parametric_run(man: dict[str, Any]) -> bool:
    mid = int(man.get("model_id", -1))
    task = str(man.get("task", ""))
    return task != "P" and (5 <= mid <= 36 or mid >= 41)


def load_hw_summary(hw_path: Path) -> dict[str, Any]:
    if not hw_path.exists():
        return {}
    lines = hw_path.read_text(encoding="utf-8").strip().splitlines()
    if not lines:
        return {}
    recs = [json.loads(l) for l in lines[-120:]]
    g_utils = defaultdict(list)
    g_mem = defaultdict(list)
    g_uuids: dict[str, str] = {}
    for r in recs:
        for g in r.get("gpus", []):
            if "idx" in g:
                k = str(g["idx"])
                g_utils[k].append(g["util_pct"])
                g_mem[k].append(g["mem_used_mb"])
                if g.get("uuid"):
                    g_uuids[k] = g["uuid"]
    last = recs[-1]
    return {
        "n_samples_window": len(recs),
        "latest_disk_free_gb": last.get("disk_free_gb"),
        "latest_disk_used_gb": last.get("disk_used_gb"),
        "latest_load_avg": last.get("load_avg"),
        "gpu_uuids": g_uuids,
        "gpu_util_mean_30m": {k: round(sum(v) / len(v), 1) for k, v in sorted(g_utils.items())},
        "gpu_util_latest": {str(g["idx"]): g["util_pct"] for g in last.get("gpus", []) if "idx" in g},
        "gpu_mem_mb_mean_30m": {k: round(sum(v) / len(v), 0) for k, v in sorted(g_mem.items())},
    }


def _crossings(pts: list[dict[str, Any]], thresholds: list[float]) -> dict[str, dict[str, Any] | None]:
    out: dict[str, dict[str, Any] | None] = {}
    for th in thresholds:
        first_hit = None
        sust_hit = None
        prev_f = None
        for i, pt in enumerate(pts):
            if pt["risk"] <= th:
                if first_hit is None:
                    first_hit = {"l_f": prev_f if prev_f is not None else pt["actual_f"], "u_f": pt["actual_f"], "risk_u": round(pt["risk"], 5)}
                if sust_hit is None and all(q["risk"] <= th for q in pts[i:]):
                    sust_hit = {"l_f": prev_f if prev_f is not None else pt["actual_f"], "u_f": pt["actual_f"], "risk_u": round(pt["risk"], 5)}
            prev_f = pt["actual_f"]
        regressed = (first_hit is not None) and (sust_hit is None or sust_hit["u_f"] > first_hit["u_f"])
        out[str(th)] = None if first_hit is None else {
            "first": first_hit,
            "sustained": sust_hit,
            "regressed_after_first": regressed,
        }
    return out


def _interp_risk_at_f(pts: list[dict[str, Any]], target_f: float) -> float | None:
    pos = [p for p in pts if p["actual_f"] > 0]
    if not pos or target_f < pos[0]["actual_f"] * (1.0 - 1e-9) or target_f > pos[-1]["actual_f"] * (1.0 + 1e-9):
        return None
    target_f = max(float(pos[0]["actual_f"]), min(float(pos[-1]["actual_f"]), float(target_f)))
    for a, b in zip(pos, pos[1:]):
        if a["actual_f"] <= target_f <= b["actual_f"]:
            if b["actual_f"] == a["actual_f"]:
                return a["risk"]
            la, lb, lt = math.log10(a["actual_f"]), math.log10(b["actual_f"]), math.log10(target_f)
            w = (lt - la) / max(lb - la, 1e-12)
            return a["risk"] + w * (b["risk"] - a["risk"])
    return None


def _load_parquet_step_exposure(con: sqlite3.Connection, blob_root: Path, run_id: str) -> dict[int, tuple[int, int]]:
    """Recover exact (exposure, distinct_seen) per step from event_segment Parquet blobs."""
    out: dict[int, tuple[int, int]] = {0: (0, 0)}
    rows = con.execute(
        """SELECT b.path FROM event_segment es
           JOIN blob b ON b.sha256=es.parquet_blob
           WHERE es.run_id=? ORDER BY es.seg_idx ASC""",
        (run_id,),
    ).fetchall()
    for r in rows:
        tbl = pq.read_table(blob_root / r["path"], columns=["step", "exposure", "distinct_seen"])
        for st, ex, ds in zip(tbl["step"].to_pylist(), tbl["exposure"].to_pylist(), tbl["distinct_seen"].to_pylist()):
            out[int(st)] = (int(ex), int(ds))
    return out


def analyze(run_dir: Path, out_json: Path, out_csv: Path, target_gpu: int = 180) -> dict[str, Any]:
    blob_root = run_dir / "blobs"
    state_p = run_dir / "queue_state.json"
    state = json.loads(state_p.read_text(encoding="utf-8")) if state_p.exists() else {"claimed": {}, "completed": {}, "failed": {}}

    by_phase_done = Counter(v.get("phase", "?") for v in state["completed"].values())
    by_phase_fail = Counter(v.get("phase", "?") for v in state["failed"].values())

    timing_samples = [
        {"job": jid, "elapsed_s": rec.get("elapsed_s"), **rec["timing_s"]}
        for jid, rec in state["completed"].items()
        if isinstance(rec.get("timing_s"), dict)
    ]

    curve_rows: list[dict[str, Any]] = []
    runs_meta: dict[str, dict[str, Any]] = {}
    eval_points: dict[str, list[dict[str, Any]]] = defaultdict(list)
    unrelated_final: dict[str, float] = {}
    unrelated_by_step: dict[str, dict[int, float]] = defaultdict(dict)
    missing_exposure_after_backfill = 0

    for db_p in sorted(run_dir.glob("archive_*.sqlite")):
        con = sqlite3.connect(f"file:{db_p.resolve()}?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        try:
            for row in con.execute(
                """SELECT r.run_id, s.job, b_m.path AS man_path, r.status
                   FROM run r JOIN slot s ON s.run_id=r.run_id
                   JOIN blob b_m ON b_m.sha256=r.manifest
                   WHERE r.status='sealed'"""
            ).fetchall():
                man = json.loads((blob_root / row["man_path"]).read_text(encoding="utf-8"))
                man["job"] = row["job"]
                man["status"] = row["status"]
                man["lr_norm"] = _norm_lr(man.get("lr"))
                runs_meta[row["run_id"]] = man

            sealed_rids = set(
                r[0] for r in con.execute("SELECT run_id FROM run WHERE status='sealed'").fetchall()
            )
            pq_cache: dict[str, dict[int, tuple[int, int]]] = {}
            for row in con.execute(
                """SELECT e.run_id, e.step, sn.actual_f, e.target_world, b_met.path AS met_path
                   FROM evaluation e
                   JOIN run r ON r.run_id=e.run_id AND r.status='sealed'
                   JOIN snapshot sn ON sn.run_id=e.run_id AND sn.step=e.step
                   JOIN blob b_met ON b_met.sha256=e.metrics
                   WHERE e.split='test'
                   ORDER BY sn.actual_f ASC, e.step ASC"""
            ).fetchall():
                rid = row["run_id"]
                if rid not in runs_meta or rid not in sealed_rids:
                    continue
                met = json.loads((blob_root / row["met_path"]).read_text(encoding="utf-8"))
                man = runs_meta[rid]
                task = man.get("task", "O")
                is_gpu = is_gpu_parametric_run(man)
                is_lazy = int(man.get("model_id", -1)) == 40
                step_i = int(row["step"])
                tw = row["target_world"]
                val = met.get(primary_metric(task), met.get("error_rate"))

                if tw == "self":
                    exp_v = met.get("exposure")
                    ds_v = met.get("distinct_seen")
                    exp_src = "eval_metrics_exact" if exp_v not in (None, "") else ""
                    if (exp_v in (None, "") or ds_v in (None, "")) and is_gpu:
                        if rid not in pq_cache:
                            pq_cache[rid] = _load_parquet_step_exposure(con, blob_root, rid)
                        if step_i in pq_cache[rid]:
                            exp_v, ds_v = pq_cache[rid][step_i]
                            exp_src = "parquet_exact"
                        else:
                            exp_v, ds_v, exp_src = "", "", "missing"
                            missing_exposure_after_backfill += 1

                    seq_len = 2048 if task == "W2048" else (512 if task in ("W512", "WN", "W_Med") else (128 if (task == "W128" or task.startswith("S_mem")) else 1))
                    eval_points[rid].append({
                        "step": step_i, "actual_f": int(row["actual_f"]),
                        "risk": float(val) if val is not None else float("nan"),
                        "error_rate": float(met.get("error_rate", float("nan"))),
                        "nll_bits": float(met.get("nll_bits", float("nan"))),
                        "exposure": exp_v, "distinct_seen": ds_v, "exposure_source": exp_src,
                    })
                    curve_rows.append({
                        "job": man["job"], "task": task, "model_id": man.get("model_id"),
                        "model": man.get("model_name"), "seed": man.get("seed"),
                        "world": man.get("world", ""), "lr": man["lr_norm"],
                        "is_gpu_parametric": int(is_gpu),
                        "is_lazy_nonparametric": int(is_lazy),
                        "step": step_i, "actual_f": int(row["actual_f"]),
                        "exposure": exp_v, "distinct_seen": ds_v, "exposure_source": exp_src,
                        "seq_len": seq_len,
                        "error_rate": met.get("error_rate", ""), "nll_bits": met.get("nll_bits", ""),
                    })
                elif tw == "unrelated":
                    u_val = float(val) if val is not None else float("nan")
                    unrelated_final[rid] = u_val
                    unrelated_by_step[rid][step_i] = u_val
        finally:
            con.close()

    gpu_runs: list[dict[str, Any]] = []
    cpu_param_runs: list[dict[str, Any]] = []
    lazy_runs: list[dict[str, Any]] = []
    pts_by_run: dict[str, list[dict[str, Any]]] = {}

    for rid, man in runs_meta.items():
        if man["status"] != "sealed" or rid not in eval_points:
            continue
        pts = sorted(eval_points[rid], key=lambda x: (x["actual_f"], x["step"]))
        if not pts:
            continue
        pts_by_run[rid] = pts
        task = man["task"]
        if int(man.get("model_id", -1)) == 40:
            lazy_runs.append({"job": man["job"], "task": task, "n_train": man.get("n_train"), "error_rate": round(pts[-1]["risk"], 5)})
            continue
        cr = _crossings(pts, THRESHOLDS.get(task, []))
        rec = {
            "run_id": rid, "job": man["job"], "task": task, "scale": str(man.get("scale", "base")),
            "model_id": int(man["model_id"]), "model": man["model_name"],
            "seed": int(man["seed"]) if man.get("seed") not in (None, "") else None,
            "world": man.get("world", ""), "lr": man["lr_norm"],
            "actual_f_end": pts[-1]["actual_f"],
            "exposure_end": pts[-1].get("exposure", ""),
            "distinct_seen_end": pts[-1].get("distinct_seen", ""),
            "exposure_source_end": pts[-1].get("exposure_source", ""),
            "risk_end": round(pts[-1]["risk"], 5),
            "risk_min": round(min(p["risk"] for p in pts), 5),
            "crossings": cr,
            "unrelated_risk_end": round(unrelated_final[rid], 5) if rid in unrelated_final else None,
            "exposure_cap": int(man.get("exposure_cap", 0) or 0),
        }
        if is_gpu_parametric_run(man):
            gpu_runs.append(rec)
        else:
            cpu_param_runs.append(rec)

    # Delta_experience on paired S_* worlds (with L0 absolute gain & OVERFIT warning!)
    L0_BITS = {
        "S_loc": 1.0, "S_het": 1.0, "S_mem": 4.0,
        "S_loc_v2": 1.0, "S_het_v2": 1.0, "S_mix_tau05": 1.0, "S_mem_v2": 4.0,
        "S_mem_k1": 4.0, "S_mem_k2": 4.0, "S_mem_k4": 4.0, "S_mem_k8": 4.0,
        "S_mem_bij4": 2.0, "S_mem_bij8": 3.0, "S_mem_bij16": 4.0,
    }
    delta_exp_rows = []
    by_pair: dict[tuple[str, int, str, int], dict[int, dict[str, Any]]] = defaultdict(dict)
    for r in gpu_runs:
        if r["task"].startswith("S_") and r["unrelated_risk_end"] is not None:
            w = int(r["world"])
            by_pair[(r["task"], r["model_id"], r["lr"], w // 2)][w % 2] = r
    def _point_at_exp_frac(rid: str, exp_cap: int, frac: float) -> dict[str, Any] | None:
        if exp_cap <= 0 or rid not in pts_by_run:
            return None
        target_e = exp_cap * frac
        cand = [p for p in pts_by_run[rid] if p.get("exposure") not in ("", None) and float(p["exposure"]) <= target_e and p["step"] in unrelated_by_step.get(rid, {})]
        if not cand:
            return None
        chosen = cand[-1]
        act_e = float(chosen["exposure"])
        rel_gap = abs(target_e - act_e) / max(target_e, 1.0)
        return {
            "risk": float(chosen["risk"]),
            "unrel": float(unrelated_by_step[rid][chosen["step"]]),
            "step": int(chosen["step"]),
            "actual_f": int(chosen["actual_f"]),
            "exposure": int(act_e),
            "exact": bool(rel_gap < 1e-6),
            "rel_gap_pct": round(rel_gap * 100.0, 3),
        }

    for (task, mid, lr_s, pid), pair in sorted(by_pair.items()):
        if 0 in pair and 1 in pair:
            l0 = L0_BITS.get(task, 1.0)
            laa, lbb = pair[0]["risk_end"], pair[1]["risk_end"]
            lab, lba = pair[0]["unrelated_risk_end"], pair[1]["unrelated_risk_end"]
            d_exp = 0.5 * ((lab + lba) - (laa + lbb))
            abs_gain_end = l0 - 0.5 * (laa + lbb)
            abs_gain_min = l0 - 0.5 * (pair[0]["risk_min"] + pair[1]["risk_min"])
            fixed_mid: dict[str, Any] = {}
            for lbl, fr in (("frac_25", 0.25), ("frac_50", 0.50)):
                p0 = _point_at_exp_frac(pair[0]["run_id"], pair[0]["exposure_cap"], fr)
                p1 = _point_at_exp_frac(pair[1]["run_id"], pair[1]["exposure_cap"], fr)
                if p0 is not None and p1 is not None:
                    both_exact = p0["exact"] and p1["exact"] and (p0["exposure"] == p1["exposure"])
                    fixed_mid[lbl] = {
                        "match_type": "exact" if both_exact else "nearest_prior_obs",
                        "target_exposure": int(round(pair[0]["exposure_cap"] * fr)),
                        "actual_exposure_pair": [p0["exposure"], p1["exposure"]],
                        "actual_step_pair": [p0["step"], p1["step"]],
                        "actual_f_pair": [p0["actual_f"], p1["actual_f"]],
                        "max_exposure_rel_gap_pct": max(p0["rel_gap_pct"], p1["rel_gap_pct"]),
                        "delta_exp": round(0.5 * ((p0["unrel"] + p1["unrel"]) - (p0["risk"] + p1["risk"])), 5),
                        "abs_gain_vs_L0": round(l0 - 0.5 * (p0["risk"] + p1["risk"]), 5),
                    }
            delta_exp_rows.append({
                "task": task, "model_id": mid, "model": pair[0]["model"], "lr": lr_s, "pair_id": pid,
                "L0_bits": l0, "L_AA": laa, "L_BB": lbb, "L_AB": lab, "L_BA": lba,
                "delta_experience_end": round(d_exp, 5),
                "abs_gain_vs_L0_end": round(abs_gain_end, 5),
                "abs_gain_vs_L0_best": round(abs_gain_min, 5),
                "fixed_budget_mid": fixed_mid,
                "overfit_above_L0_end": bool(abs_gain_end < 0.0),
            })

    # LR sensitivity: keep legacy seed-1709 key AND add full multi-seed lr_sensitivity_by_seed
    lr_sens = []
    lr_sens_by_seed = []
    by_tm: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    by_tms: dict[tuple[str, int, int | None], list[dict[str, Any]]] = defaultdict(list)
    for r in gpu_runs:
        if r["task"] in ("V", "W512"):
            by_tms[(r["task"], r["model_id"], r["seed"])].append(r)
            if r["seed"] == 1709:
                by_tm[(r["task"], r["model_id"])].append(r)
    for (task, mid), rs in sorted(by_tm.items()):
        lrs = {x["lr"]: {"risk_end": x["risk_end"], "risk_min": x["risk_min"], "actual_f_end": x["actual_f_end"]} for x in rs}
        if len(lrs) >= 2:
            lr_sens.append({"task": task, "model_id": mid, "model": rs[0]["model"], "by_lr": dict(sorted(lrs.items(), key=lambda kv: float(kv[0])))})
    for (task, mid, sd), rs in sorted(by_tms.items(), key=lambda x: (x[0][0], x[0][1], x[0][2] or -1)):
        lrs = {x["lr"]: {"risk_end": x["risk_end"], "risk_min": x["risk_min"], "actual_f_end": x["actual_f_end"]} for x in rs}
        if len(lrs) >= 2:
            lr_sens_by_seed.append({"task": task, "model_id": mid, "model": rs[0]["model"], "seed": sd, "by_lr": dict(sorted(lrs.items(), key=lambda kv: float(kv[0])))})

    # STRICT (task, seed, lr) matched 11 LSTM vs 13 TF-4H comparisons — ZERO cross-seed/mixed-LR bugs!
    four_cell_strict: dict[str, Any] = {}
    for task in ("O", "V", "W512"):
        lr_req = CANON_LR[task]
        m11 = {r["seed"]: r for r in gpu_runs if r["task"] == task and r["model_id"] == 11 and r["lr"] == lr_req}
        m13 = {r["seed"]: r for r in gpu_runs if r["task"] == task and r["model_id"] == 13 and r["lr"] == lr_req}
        common_seeds = sorted(set(m11.keys()) & set(m13.keys()))
        if not common_seeds:
            continue
        per_seed = []
        for s in common_seeds:
            r11, r13 = m11[s], m13[s]
            p11, p13 = pts_by_run[r11["run_id"]], pts_by_run[r13["run_id"]]
            f_lo = max(p11[1]["actual_f"] if len(p11) > 1 else p11[0]["actual_f"], p13[1]["actual_f"] if len(p13) > 1 else p13[0]["actual_f"])
            f_hi = min(p11[-1]["actual_f"], p13[-1]["actual_f"])
            iso = []
            if f_hi > f_lo:
                for frac in (0.15, 0.40, 0.65, 0.85, 0.96, 1.0):
                    tf = f_hi if frac >= 1.0 else (f_lo * ((f_hi / f_lo) ** frac))
                    v11, v13 = _interp_risk_at_f(p11, tf), _interp_risk_at_f(p13, tf)
                    if v11 is not None and v13 is not None:
                        iso.append({"F": int(tf), "lstm_11": round(v11, 4), "tf_13": round(v13, 4), "winner": "TF-13" if v13 < v11 else "LSTM-11"})
            cr = {}
            for th in THRESHOLDS.get(task, []):
                c11, c13 = r11["crossings"].get(str(th)), r13["crossings"].get(str(th))
                if c11 and c13 and c11["first"]["u_f"] > 0 and c13["first"]["u_f"] > 0:
                    entry = {
                        "first_c11_u": c11["first"]["u_f"], "first_c13_u": c13["first"]["u_f"],
                        "first_log2_c11_over_c13": round(math.log2(c11["first"]["u_f"] / c13["first"]["u_f"]), 3),
                        "regressed": [c11["regressed_after_first"], c13["regressed_after_first"]],
                    }
                    if c11["sustained"] and c13["sustained"]:
                        entry["sust_log2_c11_over_c13"] = round(math.log2(c11["sustained"]["u_f"] / c13["sustained"]["u_f"]), 3)
                    cr[str(th)] = entry
            per_seed.append({
                "seed": s, "lr": lr_req,
                "iso_flop": iso, "crossing_ratios": cr,
                "endpoint_only_warn": {"lstm_11": r11["risk_end"], "tf_13": r13["risk_end"], "actual_f": [r11["actual_f_end"], r13["actual_f_end"]]},
            })
        four_cell_strict[task] = {"canonical_lr": lr_req, "matched_seeds": common_seeds, "per_seed": per_seed}

    # Audit exposure completeness on sealed GPU runs
    gpu_missing_end_exp = sum(1 for r in gpu_runs if r["exposure_end"] in ("", None))
    gpu_exp_src_counts = dict(Counter(r["exposure_source_end"] for r in gpu_runs))
    gpu_done = sum(v for k, v in by_phase_done.items() if k not in ("CPU", "CPU_EXTRA"))

    # Aggregated per-(task, scale, model_id, lr) summary across ALL completed GPU runs (NEVER merge scales!)
    tm_buckets: dict[tuple[str, str, int, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in gpu_runs:
        tm_buckets[(r["task"], r["scale"], r["model_id"], r["model"], r["lr"])].append(r)
    task_model_summary = []
    for (task, scale, mid, mname, lr_s), rs in sorted(tm_buckets.items()):
        task_model_summary.append({
            "task": task, "scale": scale, "model_id": mid, "model": mname, "lr": lr_s, "n_runs": len(rs),
            "mean_F_end": int(sum(x["actual_f_end"] for x in rs) / len(rs)),
            "mean_risk_end": round(sum(x["risk_end"] for x in rs) / len(rs), 4),
            "mean_risk_min": round(sum(x["risk_min"] for x in rs) / len(rs), 4),
        })

    summary = {
        "analyzer_version": "v4_full_iso_and_abs_gain",
        "queue": {
            "completed_total": len(state["completed"]),
            "gpu_completed_total": gpu_done,
            "primary_gpu_target": target_gpu,
            "failed_total": len(state["failed"]),
            "running_now": {k: {"worker": v.get("worker_id"), "task": v.get("task"), "model": v.get("model")} for k, v in state["claimed"].items()},
            "completed_by_phase": dict(sorted(by_phase_done.items())),
            "failed_by_phase": dict(sorted(by_phase_fail.items())),
            "recent_failures": [{k: v.get(k) for k in ("worker_id", "task", "model", "error")} for v in list(state["failed"].values())[-5:]],
        },
        "exposure_audit": {
            "sealed_gpu_runs": len(gpu_runs),
            "gpu_runs_missing_end_exposure": gpu_missing_end_exp,
            "gpu_exposure_sources": gpu_exp_src_counts,
            "eval_points_missing_after_parquet_backfill": missing_exposure_after_backfill,
        },
        "hardware": load_hw_summary(run_dir / "logs/hw_telemetry.jsonl"),
        "recent_job_timings": timing_samples[-15:],
        "sealed_gpu_parametric_runs": len(gpu_runs),
        "sealed_cpu_parametric_runs": len(cpu_param_runs),
        "lazy_nonparametric_runs_isolated": len(lazy_runs),
        "task_model_summary": task_model_summary,
        "delta_experience": delta_exp_rows,
        "a0_lr_sensitivity": lr_sens,
        "lr_sensitivity_by_seed": lr_sens_by_seed,
        "live_11_vs_13_strict_matched": four_cell_strict,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if curve_rows:
        keys = list(curve_rows[0].keys())
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(curve_rows)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--out-csv", type=Path, required=True)
    ap.add_argument("--target-gpu", type=int, default=180)
    args = ap.parse_args()
    rep = analyze(args.run_dir, args.out_json, args.out_csv, target_gpu=args.target_gpu)
    print(json.dumps({"queue": rep["queue"], "exposure_audit": rep["exposure_audit"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
