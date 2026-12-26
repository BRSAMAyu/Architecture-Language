#!/usr/bin/env python3
"""Cycle 6 Comprehensive Analysis:
  1. 7-Axis Input-Agnostic Universality Matrix (Cycle 5 + Wave 6 + Classical CPU ML).
  2. V -> VP Permutation Drop (inductive-bias reliance vs input-agnostic learning).
  3. True Multi-Epoch Repetition Tax (WN_rep4 [8x] vs WN_rep16 [2x] vs W512 [<=1x]).
  4. Frontier Chinchilla (med & large at 2.00e15 F).
  5. Causal Internal Dynamics (W6_CPU_DYNAMICS ret125 trajectories, emergence curves,
     weight stable rank & spectral alpha + Wave 6 rich _probe_summary_v03 correlations!).
"""
from __future__ import annotations

import json
import math
import sqlite3
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

ARCH_DIR = HERE / "archives"
UNI_C5_JSON = HERE / "results/unified_isoflop_report.json"
W5_CF_JSON = HERE / "results/w5a_bijective_counterfactual_audit.json"
OUT_JSON = HERE / "results/wave6_universality_and_dynamics.json"
OUT_MD = HERE / "results/wave6_universality_and_dynamics.md"


def _load_wave_runs(snap_dir: Path, include_probes: bool = False) -> list[dict[str, Any]]:
    """Read sealed runs + test curve points (+ optional val_probe_v03) from local synced archive."""
    if not snap_dir.exists():
        return []
    import gzip
    curves_csv = snap_dir / "wave6_curves.csv"
    rows: list[dict[str, Any]] = []
    # Prefer direct SQLite shards ONLY when blobs/ directory is also present
    dbs = sorted(snap_dir.glob("archive*.sqlite"))
    if dbs and (snap_dir / "blobs").exists():
        blob_root = snap_dir / "blobs"
        seen = set()
        for dbp in dbs:
            con = sqlite3.connect(f"file:{dbp}?mode=ro", uri=True)
            con.row_factory = sqlite3.Row
            q = con.execute(
                """
                SELECT r.run_id, s.protocol, s.job, bm.path AS man_path
                FROM run r
                JOIN slot s ON s.run_id = r.run_id
                JOIN blob bm ON bm.sha256 = r.manifest
                WHERE r.status = 'sealed'
                """
            ).fetchall()
            for r in q:
                rid = r["run_id"]
                if rid in seen:
                    continue
                mp = blob_root / r["man_path"]
                if not mp.exists():
                    continue
                man = json.loads(mp.read_text(encoding="utf-8"))
                seen.add(rid)
                ev_rows = con.execute(
                    """
                    SELECT e.step, sn.actual_f, bm.path AS met_path
                    FROM evaluation e
                    JOIN snapshot sn ON sn.run_id=e.run_id AND sn.step=e.step
                    JOIN blob bm ON bm.sha256=e.metrics
                    WHERE e.run_id=? AND e.split='test' AND e.target_world='self'
                    ORDER BY e.step ASC
                    """,
                    (rid,),
                ).fetchall()
                pts = []
                for er in ev_rows:
                    emp = blob_root / er["met_path"]
                    if not emp.exists():
                        continue
                    m = json.loads(emp.read_text(encoding="utf-8"))
                    pts.append({
                        "step": int(er["step"]),
                        "actual_f": int(er["actual_f"]),
                        "nll_bits": m.get("nll_bits"),
                        "error_rate": m.get("error_rate"),
                        "exposure": m.get("exposure"),
                    })
                probes = []
                if include_probes:
                    pr_rows = con.execute(
                        """
                        SELECT p.step, p.probe_id, bp.path AS p_path
                        FROM probe p
                        JOIN blob bp ON bp.sha256 = p.content
                        WHERE p.run_id=?
                        ORDER BY p.step ASC
                        """,
                        (rid,),
                    ).fetchall()
                    for pr in pr_rows:
                        pp = blob_root / pr["p_path"]
                        if pp.exists():
                            probes.append({
                                "step": int(pr["step"]),
                                "probe_id": pr["probe_id"],
                                "data": json.loads(pp.read_text(encoding="utf-8")),
                            })
                rows.append({
                    "run_id": rid,
                    "job": r["job"],
                    "protocol": r["protocol"],
                    "task": man.get("task"),
                    "model_id": int(man.get("model_id", 0)),
                    "model": man.get("model_name"),
                    "scale": man.get("scale", "base"),
                    "lr": str(man.get("lr")),
                    "seed": man.get("seed"),
                    "world": man.get("world"),
                    "cap_f": man.get("cap_f"),
                    "pts": pts,
                    "probes": probes,
                })
            con.close()
        return rows
    if curves_csv.exists():
        import csv
        manifests: dict[str, dict[str, Any]] = {}
        man_p = snap_dir / "wave6_manifests.json"
        if man_p.exists():
            manifests = json.loads(man_p.read_text(encoding="utf-8"))
        probes_map: dict[str, list[dict[str, Any]]] = {}
        if include_probes:
            pr_p = snap_dir / "wave6_rich_probes.json"
            pr_gz = snap_dir / "wave6_rich_probes.json.gz"
            if pr_p.exists():
                probes_map = json.loads(pr_p.read_text(encoding="utf-8"))
            elif pr_gz.exists():
                with gzip.open(pr_gz, "rt", encoding="utf-8") as gf:
                    probes_map = json.load(gf)
        by_job: dict[str, dict[str, Any]] = {}
        with curves_csv.open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                jid = r["job"]
                if jid not in by_job:
                    man = manifests.get(jid, {})
                    by_job[jid] = {
                        "run_id": man.get("run_id", jid),
                        "protocol": man.get("protocol", "wave6_v02"),
                        "job": jid, "task": r["task"], "model_id": int(r["model_id"]),
                        "model": r["model"], "scale": r.get("scale") or man.get("scale", "base"),
                        "lr": str(r.get("lr") if r.get("lr") != "" else man.get("lr", "")),
                        "seed": r.get("seed"), "world": r.get("world"),
                        "cap_f": int(float(r["cap_f"])) if r.get("cap_f") else man.get("cap_f"),
                        "pts": [], "probes": probes_map.get(jid, []) if include_probes else [],
                    }
                by_job[jid]["pts"].append({
                    "step": int(r["step"]), "actual_f": int(float(r["actual_f"])),
                    "nll_bits": float(r["nll_bits"]) if r.get("nll_bits") not in (None, "") else None,
                    "error_rate": float(r["error_rate"]) if r.get("error_rate") not in (None, "") else None,
                    "exposure": int(float(r["exposure"])) if r.get("exposure") not in (None, "") else None,
                    "distinct_seen": int(float(r["distinct_seen"])) if r.get("distinct_seen") not in (None, "") else None,
                })
        for ent in by_job.values():
            ent["pts"].sort(key=lambda p: p["step"])
        return list(by_job.values())
    return []


def _interp_at_f(pts: list[dict[str, Any]], target_f: float, key: str) -> float | None:
    good = sorted([(p["actual_f"], p[key]) for p in pts if p.get("actual_f") is not None and p.get(key) is not None])
    if not good:
        return None
    if good[-1][0] < 0.90 * target_f:
        return None
    if good[-1][0] <= target_f:
        return float(good[-1][1])
    for (f0, v0), (f1, v1) in zip(good, good[1:]):
        if f0 <= target_f <= f1 and f1 > f0:
            t = (math.log10(max(target_f, 1.0)) - math.log10(max(f0, 1.0))) / max(
                math.log10(max(f1, 1.0)) - math.log10(max(f0, 1.0)), 1e-12
            )
            return float(v0 + t * (v1 - v0))
    return float(good[-1][1])


def _best_curve_metric(runs: list[dict[str, Any]], key: str) -> tuple[float | None, float | None]:
    vals = []
    for r in runs:
        c = [float(p[key]) for p in r["pts"] if p.get(key) is not None]
        if c:
            vals.append(min(c))
    if not vals:
        return None, None
    return float(np.mean(vals)), (float(np.std(vals, ddof=1)) if len(vals) >= 2 else 0.0)


def _window_score_step(pts: list[dict[str, Any]], c0: float, c1: float, d_lo: float, d_hi: float, key: str) -> float | None:
    good = sorted([(float(p["actual_f"]), float(p[key])) for p in pts if p.get("actual_f") is not None and p.get(key) is not None and float(p["actual_f"]) > 0])
    if not good or good[-1][0] < c0:
        return None
    grid = np.geomspace(c0, c1, 200)
    vals = []
    for c in grid:
        elig = [v for f, v in good if f <= c]
        lv = elig[-1] if elig else good[0][1]
        vals.append(float(np.clip((d_hi - lv) / max(d_hi - d_lo, 1e-9), 0.0, 1.0)))
    return float(np.mean(vals))


def _mean_endpoint(runs: list[dict[str, Any]], key: str) -> tuple[float | None, float | None, int]:
    vals = []
    for r in runs:
        if r["pts"]:
            v = r["pts"][-1].get(key)
            if v is not None:
                vals.append(float(v))
    if not vals:
        return None, None, 0
    return float(np.mean(vals)), (float(np.std(vals, ddof=1)) if len(vals) >= 2 else 0.0), len(vals)


def _load_c5_w512_lr1e3_curves() -> dict[int, list[dict[str, Any]]]:
    """Load exact deduplicated Cycle 5 W512 base lr=0.001 curves for strictly matched W6C comparisons."""
    import csv
    csv_files = [
        ARCH_DIR / "primary_180_metadata/live_curves.csv",
        ARCH_DIR / "wave2_complete_snapshot/wave2_curves.csv",
        ARCH_DIR / "wave3_complete_snapshot/wave3_curves.csv",
        ARCH_DIR / "wave4_complete_snapshot/wave4_curves.csv",
        ARCH_DIR / "wave5_complete_snapshot/wave5_curves.csv",
    ]
    by_job: dict[str, dict[str, Any]] = {}
    for fp in csv_files:
        if not fp.exists():
            continue
        with fp.open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r.get("task") != "W512" or r.get("is_gpu_parametric") != "1":
                    continue
                jid = r["job"]
                if any(tag in jid for tag in ("-tiny-", "-med-", "-large-", "chinch")):
                    continue
                try:
                    if abs(float(r["lr"]) - 0.001) > 1e-6 or not r.get("nll_bits"):
                        continue
                except Exception:
                    continue
                af = int(float(r["actual_f"]))
                if af <= 0:
                    continue
                if jid not in by_job:
                    by_job[jid] = {"job": jid, "model_id": int(r["model_id"]), "model": r["model"], "seed": str(r["seed"]), "pts": []}
                by_job[jid]["pts"].append({"step": int(r["step"]), "actual_f": af, "nll_bits": float(r["nll_bits"]), "error_rate": float(r["error_rate"]) if r.get("error_rate") else None})
    best_ms: dict[tuple[int, str], dict[str, Any]] = {}
    for ent in by_job.values():
        ent["pts"].sort(key=lambda p: p["actual_f"])
        k = (ent["model_id"], ent["seed"])
        if k not in best_ms or ent["pts"][-1]["actual_f"] > best_ms[k]["pts"][-1]["actual_f"]:
            best_ms[k] = ent
    out: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for ent in best_ms.values():
        out[ent["model_id"]].append(ent)
    return out


def main() -> None:
    w6_snap = ARCH_DIR / "wave6_complete_snapshot"
    w6_runs = _load_wave_runs(w6_snap, include_probes=True)
    uni_c5 = json.loads(UNI_C5_JSON.read_text(encoding="utf-8"))
    w5_cf = json.loads(W5_CF_JSON.read_text(encoding="utf-8")) if W5_CF_JSON.exists() else {}
    w6_cf_p = w6_snap / "w6_counterfactual_audit.json"
    w6_cf = json.loads(w6_cf_p.read_text(encoding="utf-8")) if w6_cf_p.exists() else {}
    cpu_uni_p = w6_snap / "w6_cpu_universal_results.json"
    cpu_uni = json.loads(cpu_uni_p.read_text(encoding="utf-8")) if cpu_uni_p.exists() else {}
    cpu_dyn_p = w6_snap / "w6_cpu_dynamics_forensics.json"
    cpu_dyn = json.loads(cpu_dyn_p.read_text(encoding="utf-8")) if cpu_dyn_p.exists() else {}

    print(f"[W6 ANALYZE] Loaded w6_runs={len(w6_runs)}, cpu_uni={len(cpu_uni.get('rows', []))}, cpu_dyn={len(cpu_dyn.get('rows', []))}", flush=True)

    # 1. W6A_LM (W512 @4.00e14 F) combining Cycle 5 + Wave 6
    w512_map: dict[int, dict[str, Any]] = {}
    for r in uni_c5.get("w512_base_lr1e3", []):
        if r.get("at_4.00e+14_F") is not None:
            w512_map[int(r["model_id"])] = {"model": r["model"], "bits": float(r["at_4.00e+14_F"]), "sd": r.get("sd_4.00e+14_F"), "lr": "0.001", "n": r["n_seeds"]}
    # Add W5B 47,48,49 (lr=1e-3 & 3e-3 best)
    for r in uni_c5.get("w5b_slow_decay_lm_pairs", []):
        mid = int(r["sd_model_id"])
        if r.get("task") == "W512" and r.get("sd_endpoint_bits") is not None:
            cur = w512_map.get(mid)
            if cur is None or float(r["sd_endpoint_bits"]) < cur["bits"]:
                w512_map[mid] = {"model": r["sd_model"], "bits": float(r["sd_endpoint_bits"]), "sd": r.get("sd_sd"), "lr": r["lr"], "n": r["sd_n"]}
    # Add W6A 51..54 (+ record full lr=1e-3 vs 3e-3 table)
    w6a_w512_lr_table = []
    for mid in (51, 52, 53, 54):
        best = None
        for lr_s in ("0.001", "0.003"):
            sub = [x for x in w6_runs if x["task"] == "W512" and x["scale"] == "base" and x["model_id"] == mid and abs(float(x["lr"]) - float(lr_s)) < 1e-6]
            if sub:
                mu, sd, n = _mean_endpoint(sub, "nll_bits")
                ef = float(np.mean([x["pts"][-1]["actual_f"] for x in sub if x["pts"]]))
                if mu is not None:
                    w6a_w512_lr_table.append({"model_id": mid, "model": sub[0]["model"], "lr": lr_s, "endpoint_bits": round(mu, 4), "sd": round(sd, 4), "endpoint_F": ef, "n": n})
                    if best is None or mu < best["bits"]:
                        best = {"model": sub[0]["model"], "bits": round(mu, 4), "sd": round(sd, 4), "lr": lr_s, "n": n}
        if best:
            w512_map[mid] = best

    # Strictly lr=0.001 matched W512 map for W6C repetition tax (zero lr confounding!)
    c5_w512_lr1e3 = _load_c5_w512_lr1e3_curves()
    w512_lr1e3_runs: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for mid, rlist in c5_w512_lr1e3.items():
        w512_lr1e3_runs[mid].extend(rlist)
    for x in w6_runs:
        if x["task"] == "W512" and x["scale"] == "base" and abs(float(x["lr"]) - 0.001) < 1e-6:
            w512_lr1e3_runs[x["model_id"]].append(x)

    # 2. W6A_W2K (W2048 @4.00e14 F)
    w2k_map: dict[int, dict[str, Any]] = {}
    for r in uni_c5.get("w2048_context_scaling", []):
        if r.get("lr") == "0.003" and r.get("endpoint_bits") is not None:
            mid = int(r["model_id"])
            w2k_map[mid] = {"model": r["model"], "bits": float(r["endpoint_bits"]), "sd": r.get("endpoint_sd"), "exposure": r.get("endpoint_exp_mean"), "source": "C5"}
    for mid in (46, 48, 51, 52, 53, 54):
        sub = [x for x in w6_runs if x["task"] == "W2048" and x["scale"] == "base" and x["model_id"] == mid]
        if sub:
            mu, sd, n = _mean_endpoint(sub, "nll_bits")
            exps = [x["pts"][-1]["exposure"] for x in sub if x["pts"] and x["pts"][-1].get("exposure")]
            if mu is not None:
                w2k_map[mid] = {"model": sub[0]["model"], "bits": round(mu, 4), "sd": round(sd, 4), "exposure": int(np.mean(exps)) if exps else None, "n": n, "source": "W6"}

    # 3. Vision V & VP matched @2.00e14 F (including V -> VP permutation drop!)
    v_map: dict[int, dict[str, Any]] = {}
    vp_map: dict[int, dict[str, Any]] = {}
    for r in uni_c5.get("vision_paradigm_ladder_lr1e3", []):
        mid = int(r["model_id"])
        if r.get("endpoint_err") is not None:
            v_map[mid] = {"model": r["model"], "err": float(r["endpoint_err"]), "sd": r.get("endpoint_sd"), "source": "C5"}
    for task_t, target in (("V", v_map), ("VP", vp_map)):
        by_m: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for x in w6_runs:
            if x["task"] == task_t and x["scale"] == "base":
                by_m[x["model_id"]].append(x)
        for mid, sub in by_m.items():
            mu, sd, n = _mean_endpoint(sub, "error_rate")
            if mu is not None:
                target[mid] = {"model": sub[0]["model"], "err": round(mu, 4), "sd": round(sd, 4), "n": n, "source": "W6"}

    v_vs_vp = []
    for mid in sorted(set(v_map) & set(vp_map)):
        ve, vpe = v_map[mid]["err"], vp_map[mid]["err"]
        v_vs_vp.append({
            "model_id": mid, "model": v_map[mid]["model"],
            "V_err": round(ve, 4), "VP_err": round(vpe, 4),
            "VP_minus_V_drop": round(vpe - ve, 4),
        })
    v_vs_vp.sort(key=lambda d: d["VP_minus_V_drop"])

    # 4. S_mem_bij{4,8,16} combined Cycle 5 + Wave 6 strict joint gate
    bij_summary: dict[int, dict[str, Any]] = defaultdict(lambda: {"model": "", "passes": 0, "total": 0, "by_k": {}})
    for rec in list(w5_cf.get("records", [])) + list(w6_cf.get("bij_records", [])):
        if str(rec.get("lr")) not in ("0.003", "3e-3"):
            continue
        mid = int(rec["model_id"])
        k = rec["task"].replace("S_mem_bij", "")
        bij_summary[mid]["model"] = rec["model"]
        bij_summary[mid]["total"] += 1
        bij_summary[mid]["passes"] += int(bool(rec.get("passed_joint_gate")))
        bk = bij_summary[mid]["by_k"].setdefault(k, {"pass": 0, "tot": 0, "best_gain": -9.0})
        bk["tot"] += 1
        bk["pass"] += int(bool(rec.get("passed_joint_gate")))
        bk["best_gain"] = max(bk["best_gain"], float(rec.get("abs_gain_vs_l0", -9.0)))

    # 5. Grid worlds: S_hier_d3 + S_loc_v2 + S_het_v2 + S_mix_tau05 (BOTH best-curve & final!)
    grid_summary: dict[str, list[dict[str, Any]]] = {}
    for gtask in ("S_hier_d3", "S_loc_v2", "S_het_v2", "S_mix_tau05"):
        by_m: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for x in w6_runs:
            if x["task"] == gtask:
                by_m[x["model_id"]].append(x)
        tab = []
        for mid, sub in sorted(by_m.items()):
            mu, sd, n = _mean_endpoint(sub, "nll_bits")
            emu, _, _ = _mean_endpoint(sub, "error_rate")
            b_nll, b_nll_sd = _best_curve_metric(sub, "nll_bits")
            b_err, b_err_sd = _best_curve_metric(sub, "error_rate")
            if mu is not None:
                tab.append({
                    "model_id": mid, "model": sub[0]["model"],
                    "nll_bits": round(mu, 4), "sd": round(sd, 4),
                    "err": round(emu, 4) if emu is not None else None,
                    "best_nll": round(b_nll, 4) if b_nll is not None else None,
                    "best_err": round(b_err, 4) if b_err is not None else None,
                    "best_err_sd": round(b_err_sd, 4) if b_err_sd is not None else None,
                    "n": n,
                })
        tab.sort(key=lambda d: d["best_err"] if d["best_err"] is not None else d["nll_bits"])
        grid_summary[gtask] = tab

    # 6. 7-Axis Input-Agnostic Universality Score (min-max normalized regret vs best on each axis!)
    # Use best_err on multi-epoch synthetic grid worlds so 32-epoch logit sharpening never hides accuracy!
    axes_data: dict[str, dict[int, float]] = {
        "W512": {m: v["bits"] for m, v in w512_map.items()},
        "W2048": {m: v["bits"] for m, v in w2k_map.items()},
        "V": {m: v["err"] for m, v in v_map.items()},
        "VP": {m: v["err"] for m, v in vp_map.items()},
        "S_mem_bij": {m: 1.0 - (v["passes"] / max(v["total"], 1)) for m, v in bij_summary.items()},
        "S_hier_d3": {r["model_id"]: (r["best_err"] if r.get("best_err") is not None else r["err"]) for r in grid_summary.get("S_hier_d3", [])},
        "S_mix_tau05": {r["model_id"]: (r["best_err"] if r.get("best_err") is not None else r["err"]) for r in grid_summary.get("S_mix_tau05", [])},
    }
    axis_best = {a: min(d.values()) for a, d in axes_data.items() if d}
    axis_span = {a: max(max(d.values()) - min(d.values()), 1e-6) for a, d in axes_data.items() if d}
    all_mids = sorted(set().union(*[set(d) for d in axes_data.values()]))
    universality_table = []
    for mid in all_mids:
        regrets = {}
        for a, d in axes_data.items():
            if mid in d:
                regrets[a] = round((d[mid] - axis_best[a]) / axis_span[a], 4)
        if len(regrets) >= 4:
            mname = (
                w512_map.get(mid, {}).get("model")
                or v_map.get(mid, {}).get("model")
                or bij_summary.get(mid, {}).get("model")
                or str(mid)
            )
            rvals = list(regrets.values())
            universality_table.append({
                "model_id": mid, "model": mname, "n_axes": len(regrets),
                "mean_norm_regret": round(float(np.mean(rvals)), 4),
                "worst_case_regret": round(float(np.max(rvals)), 4),
                "axes_regret": regrets,
            })
    universality_table.sort(key=lambda d: (-(d["n_axes"] >= 6), d["mean_norm_regret"]))

    # 7. Multi-Epoch Repetition Tax (STRICTLY lr=0.001 matched: WN_rep4 [8x] vs WN_rep16 [2x] vs W512 [<=1x])
    rep_rows = []
    for mid in (11, 13, 45, 46, 16, 48, 51, 52, 54):
        r1 = w512_lr1e3_runs.get(mid, [])
        r4 = [x for x in w6_runs if x["task"] == "WN_rep4" and x["model_id"] == mid and abs(float(x["lr"]) - 0.001) < 1e-6]
        r16 = [x for x in w6_runs if x["task"] == "WN_rep16" and x["model_id"] == mid and abs(float(x["lr"]) - 0.001) < 1e-6]
        def _stats(rlist):
            mu, sd, n = _mean_endpoint(rlist, "nll_bits")
            bmu, bsd = _best_curve_metric(rlist, "nll_bits")
            f_end = float(np.mean([x["pts"][-1]["actual_f"] for x in rlist if x["pts"]])) if rlist else None
            rebound = (mu - bmu) if (mu is not None and bmu is not None) else None
            return mu, sd, n, bmu, rebound, f_end
        mu1, sd1, n1, b1, reb1, f1 = _stats(r1)
        mu16, sd16, n16, b16, reb16, f16 = _stats(r16)
        mu4, sd4, n4, b4, reb4, f4 = _stats(r4)
        # Also evaluate W512 at matched endpoint_F of WN_rep4 when exposure cap terminated early
        if mu4 is not None or mu16 is not None:
            mname = (r4[0]["model"] if r4 else (r16[0]["model"] if r16 else r1[0]["model"]))
            rep_rows.append({
                "model_id": mid, "model": mname, "lr": "0.001",
                "n_1x": n1, "n_2x": n16, "n_8x": n4,
                "W512_1x_bits": round(mu1, 4) if mu1 is not None else None,
                "W512_1x_best": round(b1, 4) if b1 is not None else None,
                "W512_1x_rebound": round(reb1, 4) if reb1 is not None else None,
                "W512_1x_F": f1,
                "WN_rep16_2x_bits": round(mu16, 4) if mu16 is not None else None,
                "WN_rep16_2x_best": round(b16, 4) if b16 is not None else None,
                "WN_rep16_2x_rebound": round(reb16, 4) if reb16 is not None else None,
                "WN_rep16_2x_F": f16,
                "WN_rep4_8x_bits": round(mu4, 4) if mu4 is not None else None,
                "WN_rep4_8x_best": round(b4, 4) if b4 is not None else None,
                "WN_rep4_8x_rebound": round(reb4, 4) if reb4 is not None else None,
                "WN_rep4_8x_F": f4,
                "tax_2x_bits": round(mu16 - mu1, 4) if (mu16 is not None and mu1 is not None) else None,
                "tax_8x_bits": round(mu4 - mu1, 4) if (mu4 is not None and mu1 is not None) else None,
                "tax_2x_best_bits": round(b16 - b1, 4) if (b16 is not None and b1 is not None) else None,
                "tax_8x_best_bits": round(b4 - b1, 4) if (b4 is not None and b1 is not None) else None,
            })

    # 8. Frontier Chinchilla (W6B med & large @2.00e15 F + Cycle 5 chinchilla_512mib_dedup!)
    chin_rows = []
    for r in uni_c5.get("chinchilla_512mib_dedup", []):
        if r.get("endpoint_bits") is not None and r.get("mean_F_end", 0) >= 1.8e15:
            chin_rows.append({
                "source": "C5", "scale": r["scale"], "model_id": int(r["model_id"]), "model": r["model"],
                "lr": str(r.get("lr")), "bits_2e15": round(float(r["endpoint_bits"]), 4),
                "sd": round(float(r.get("endpoint_sd") or 0.0), 4), "best_nll": None,
                "endpoint_F": float(r["mean_F_end"]), "at_4e14": r.get("at_4.00e14_F"), "n": int(r["n_unique_seeds"]),
            })
    w6b_curves_summary = []
    for sc in ("med", "large"):
        by_m: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for x in w6_runs:
            if x["task"] == "W512" and x["scale"] == sc:
                by_m[x["model_id"]].append(x)
        for mid, sub in sorted(by_m.items()):
            mu, sd, n = _mean_endpoint(sub, "nll_bits")
            bmu, _ = _best_curve_metric(sub, "nll_bits")
            f_end = float(np.mean([x["pts"][-1]["actual_f"] for x in sub if x["pts"]]))
            if mu is not None:
                ms = {}
                for tag, tf in (("4e14", 4e14), ("1e15", 1e15), ("2e15", 2e15)):
                    vs = [_interp_at_f(x["pts"], tf, "nll_bits") for x in sub]
                    vs = [v for v in vs if v is not None]
                    ms[tag] = round(float(np.mean(vs)), 4) if vs else None
                chin_rows.append({
                    "source": "W6", "scale": sc, "model_id": mid, "model": sub[0]["model"],
                    "lr": str(sub[0]["lr"]), "bits_2e15": round(mu, 4), "sd": round(sd, 4),
                    "best_nll": round(bmu, 4) if bmu is not None else None,
                    "endpoint_F": f_end, "at_4e14": ms["4e14"], "n": n,
                })
                w6b_curves_summary.append({"scale": sc, "model_id": mid, "model": sub[0]["model"], "lr": str(sub[0]["lr"]), "n": n, **ms, "endpoint_F": f_end, "endpoint_bits": round(mu, 4)})

    # 9. Causal Dynamics Summary (ret125(init) -> ret125(final) + spectral alpha + rich probes corr!)
    saddle_summary = defaultdict(list)
    for r in cpu_dyn.get("rows", []):
        cks = r.get("checkpoints", [])
        if len(cks) < 2:
            continue
        c0, cf = cks[0], cks[-1]
        for key in ("ssm_ret125_live", "gdn_ret125_live"):
            if key in c0 and key in cf:
                saddle_summary[(r["task"], r["model_id"], r["model"], key)].append((c0[key], cf[key]))
    saddle_out = []
    for (task, mid, mname, key), pairs in sorted(saddle_summary.items()):
        i_med = float(np.median([a for a, _ in pairs]))
        f_med = float(np.median([b for _, b in pairs]))
        saddle_out.append({
            "task": task, "model_id": mid, "model": mname, "metric": key,
            "n_runs": len(pairs), "init_median": round(i_med, 6), "final_median": round(f_med, 6),
        })

    # Rich probe early-step correlation with final W512 / S_hier_d3 loss
    probe_corr_rows = []
    for target_task in ("W512", "S_hier_d3", "V", "VP"):
        sub = [x for x in w6_runs if x["task"] == target_task and x["scale"] == "base" and x["probes"]]
        metric_k = "error_rate" if target_task in ("V", "VP") else "nll_bits"
        ys, g_snrs, g_coss, eranks, cdrifts, sharps = [], [], [], [], [], []
        for x in sub:
            yv = x["pts"][-1].get(metric_k) if x["pts"] else None
            p_fin = x["probes"][-1]["data"]
            p_ini = x["probes"][0]["data"]
            if yv is None:
                continue
            ys.append(float(yv))
            gd = p_fin.get("grad_dynamics") or {}
            g_snrs.append(gd.get("grad_snr"))
            g_coss.append(gd.get("grad_cos_ab"))
            sharps.append(gd.get("sharpness_rayleigh"))
            eranks.append(p_fin.get("output_effective_rank"))
            cd = p_fin.get("layer_cos_drift") or []
            cdrifts.append(float(np.mean(cd)) if cd else None)
        for name, arr in [
            ("final_output_eff_rank", eranks),
            ("final_mean_layer_cos_drift", cdrifts),
            ("final_grad_snr", g_snrs),
            ("final_grad_cos_ab", g_coss),
            ("final_sharpness_rayleigh", sharps),
        ]:
            pairs = [(a, y) for a, y in zip(arr, ys) if a is not None and math.isfinite(float(a))]
            if len(pairs) >= 6:
                rho, pv = spearmanr([a for a, _ in pairs], [y for _, y in pairs])
                if math.isfinite(rho):
                    probe_corr_rows.append({"task": target_task, "probe": name, "n": len(pairs), "rho": round(float(rho), 4), "p": round(float(pv), 5)})

    # 10. Classical CPU summary across grid worlds + V/VP
    classic_grid = []
    if cpu_uni.get("rows"):
        grp = defaultdict(list)
        for r in cpu_uni["rows"]:
            if r["task"].startswith("S_") and r["n_train"] == 4096:
                grp[(r["task"], r["model"])].append(r["error_rate"])
            elif r["task"] in ("V", "VP") and r["variant"] == "pca64" and r["n_train"] == 8192:
                grp[(r["task"], r["model"])].append(r["error_rate"])
        for (t, m), vals in sorted(grp.items()):
            classic_grid.append({"task": t, "model": m, "mean_err": round(float(np.mean(vals)), 4), "n": len(vals)})

    out = {
        "n_wave6_runs": len(w6_runs),
        "w512_combined": w512_map,
        "w6a_w512_lr_table": w6a_w512_lr_table,
        "w2048_combined": w2k_map,
        "v_vs_vp_permutation_drop": v_vs_vp,
        "bijective_memory_combined": {str(k): v for k, v in sorted(bij_summary.items())},
        "grid_worlds_summary": grid_summary,
        "universality_7axis_table": universality_table,
        "repetition_tax_table": rep_rows,
        "frontier_chinchilla_w6b": chin_rows,
        "w6b_curves_summary": w6b_curves_summary,
        "saddle_ret125_trajectories": saddle_out,
        "rich_probe_correlations": probe_corr_rows,
        "classical_cpu_best_slice": classic_grid,
        "w6_counterfactual_summary": {
            "bij_passed": w6_cf.get("n_bij_passed"), "bij_audited": w6_cf.get("n_bij_audited"),
            "hier_passed": w6_cf.get("n_hier_passed"), "hier_audited": w6_cf.get("n_hier_audited"),
        },
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")

    # Render concise Markdown summary
    lines = [
        "# Wave 6 Universality, Repetition Tax & Causal Dynamics Summary",
        "",
        f"- Wave 6 sealed runs loaded: **`{len(w6_runs)}`**",
        f"- Wave 6 counterfactual gates: `S_mem_bij` **`{w6_cf.get('n_bij_passed')}/{w6_cf.get('n_bij_audited')}`**, `S_hier_d3` **`{w6_cf.get('n_hier_passed')}/{w6_cf.get('n_hier_audited')}`**",
        "",
        "## 1. 7-Axis Input-Agnostic Universality Table (Normalized Regret: 0 = Best, 1 = Worst)",
        "",
        "| ID | Model | Axes | Mean Regret | Worst Regret | W512 | W2048 | V | VP | S_mem_bij | S_hier_d3 | S_mix |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for u in universality_table[:20]:
        ar = u["axes_regret"]
        def _f(k):
            return f"{ar[k]:.2f}" if k in ar else "—"
        lines.append(
            f"| {u['model_id']} | `{u['model']}` | {u['n_axes']} | {u['mean_norm_regret']:.3f} | {u['worst_case_regret']:.3f} | "
            f"{_f('W512')} | {_f('W2048')} | {_f('V')} | {_f('VP')} | {_f('S_mem_bij')} | {_f('S_hier_d3')} | {_f('S_mix_tau05')} |"
        )
    lines += [
        "",
        "## 2. Vision V → VP Spatial-Permutation Drop",
        "",
        "| Model | V err | VP err | Δ(VP−V) |",
        "|---|---:|---:|---:|",
    ]
    for x in v_vs_vp:
        lines.append(f"| `{x['model']}` | {x['V_err']:.4f} | {x['VP_err']:.4f} | {x['VP_minus_V_drop']:+.4f} |")
    lines += [
        "",
        "## 3. True Multi-Epoch Repetition Tax (Strictly lr=0.001 Matched: W512 ≤1× vs WN_rep16 2× vs WN_rep4 8×)",
        "",
        "| Model | W512 (≤1×) | WN_rep16 (2×) | WN_rep4 (8×) | Tax 2× | Tax 8× | Reb 1× | Reb 2× | Reb 8× |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for x in rep_rows:
        def _b(v):
            return f"{v:.4f}" if v is not None else "—"
        def _d(v):
            return f"{v:+.4f}" if v is not None else "—"
        lines.append(
            f"| `{x['model']}` | {_b(x['W512_1x_bits'])} | {_b(x['WN_rep16_2x_bits'])} | {_b(x['WN_rep4_8x_bits'])} | "
            f"{_d(x['tax_2x_bits'])} | {_d(x['tax_8x_bits'])} | {_d(x['W512_1x_rebound'])} | {_d(x['WN_rep16_2x_rebound'])} | {_d(x['WN_rep4_8x_rebound'])} |"
        )
    lines += [
        "",
        "## 4. Frontier Chinchilla (C5 + W6B @ 2.00e15 F)",
        "",
        "| Src | Scale | Model | lr | bits/B | sd | at 4e14 | n |",
        "|---|---|---|---|---:|---:|---:|---:|",
    ]
    for x in sorted(chin_rows, key=lambda r: (r["scale"], r["bits_2e15"])):
        a4 = f"{x['at_4e14']:.4f}" if x.get("at_4e14") is not None else "—"
        lines.append(f"| `{x['source']}` | `{x['scale']}` | `{x['model']}` | {x['lr']} | {x['bits_2e15']:.4f} | {x['sd']:.4f} | {a4} | {x['n']} |")
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[W6 ANALYZE DONE] -> {OUT_JSON} & {OUT_MD}")


if __name__ == "__main__":
    main()
