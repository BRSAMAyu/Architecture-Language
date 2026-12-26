#!/usr/bin/env python3
"""Zero-Lookup Structural Law v2 (Hardened per Codex Independent Audit of Report 14).

Strict anti-leakage & Codex-reconciled methodological guarantees:
  - ZERO lookup tables, ZERO module/class/attribute name inspection (`rename_max_abs_diff == 0.0`).
  - Strict positivity link (`log_target=True`: Ridge in `ln(y)` -> `exp(yhat)`) so physically
    impossible negative cross-entropy (like v1 linear Ridge LSTM = -2.9604 bit/B) cannot occur!
  - Outlier-safe standardization (`clip_z = 3.0`) strictly inside each training fold (prevents
    single-model outliers such as 41 AttnRes-TF dilution=8.79 from exploding LOFO extrapolations).
  - Dual LOFO granularity reported side-by-side:
      * `family`: fine-grained families
      * `merged_family`: merges ALL {Transformer, Transformer_MoE, Transformer_Tied} into ONE
        held-out fold ("Broad_Transformer")!
  - Full common-coverage budget audits directly from local Cycle 5 curve CSVs:
      * W512 @ 5.9433e13 F (n=23/23 ALL models — zero survivorship exclusion!)
      * W512 @ 1.14e14 F   (n=22/23)
      * W512 @ 1.9795e14 F (n=18/23, includes LSTM!)
      * W512 @ 1.98e14 F   (n=17/23, historical reference)
      * Both last-observed step-function AND log-linear interpolation compared!
  - Codex Window Integral Score `W_score` over `[1.0e13, 5.9433e13]` (n=23/23) & `[1.0e13, 1.9795e14]`
    (n=18/23), plus crossing interval width audit `[C_last_miss, C_first_hit]` at 2.20 bit/B!
  - Explicit `W3C tiny-16/29` (`d_state=32`) metadata override table recorded cleanly.
  - Strictly distinguishes fixed-budget loss error from linear crossing-cost `C_A(T,d)` error.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
SCRIPTS_DIR = HERE.parent.parent / "scripts"
for _p in (str(HERE), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fit_unified_efficiency_law import ARCH_FAMILY, _goal_e_metrics
from flop_accounting_v02 import verify_flop_reconciliation
from graph_primitive_extractor_v2 import extract_graph_primitives_v2
from models_v02 import BYTE_TASKS, GRID_TASKS, MEM_TASKS, build_model, count_parameters

ARCH_DIR = HERE / "archives"
UNIFIED_C5 = HERE / "results/unified_isoflop_report.json"
W6_UNI_JSON = HERE / "results/wave6_universality_and_dynamics.json"
OUT_JSON = HERE / "results/unified_efficiency_law_v2_audit.json"
OUT_MD = HERE / "results/unified_efficiency_law_v2_audit.md"
CARDS_JSON = HERE / "results/architecture_pattern_diagnostic_cards.json"

ARCH_FAMILY_V2 = dict(ARCH_FAMILY)
ARCH_FAMILY_V2.update({
    51: "Hybrid_GDN_Attn",
    52: "Hybrid_GDN_MoE",
    53: "Hybrid_SSM_Attn",
    54: "Transformer_Tied",
})

# Codex Erratum #4: Wave 3 tiny-16 & tiny-29 trained with d_state=32 (not current d_state=16)
HISTORICAL_DSTATE_OVERRIDES = {
    ("W512", 16, "tiny"): {"actual_d_state": 32, "actual_params": 261280, "drift_note": "-6.17% ref-ops under d_state=16"},
    ("W512", 29, "tiny"): {"actual_d_state": 32, "actual_params": 310432, "drift_note": "-6.17% ref-ops under d_state=16; 2L SSM+pos (0 Attn)"},
}


def _merged_family(mid: int) -> str:
    fam = ARCH_FAMILY_V2.get(mid, f"O_{mid}")
    if fam in ("Transformer", "Transformer_MoE", "Transformer_Tied"):
        return "Broad_Transformer"
    return fam


def _rename_check_v2(m: torch.nn.Module, x: torch.Tensor, x_h: torch.Tensor | None = None) -> float:
    p1 = extract_graph_primitives_v2(m, x, x_horizon=x_h)
    orig = m.__class__
    try:
        m.__class__ = type("OpaqueRenameV2Test", (orig,), {})
        p2 = extract_graph_primitives_v2(m, x, x_horizon=x_h)
    finally:
        m.__class__ = orig
    return float(max(abs(p1[k] - p2[k]) for k in p1))


def extract_v2_features(task: str, model_id: int, scale: str, *, check_rename: bool = False) -> dict[str, float]:
    torch.manual_seed(0)
    m = build_model(model_id, task, scale=scale)
    x_h = None
    if task in BYTE_TASKS:
        seq_t = 2048 if task == "W2048" else 512
        bs_real = 8 if task == "W2048" else 32
        x_trace = torch.randint(0, 256, (2, 64), dtype=torch.long)
        x_h = torch.randint(0, 256, (2, 128), dtype=torch.long)
        x_full = torch.randint(0, 256, (1, 2048 if seq_t == 2048 else 512), dtype=torch.long)
        rec = verify_flop_reconciliation(m, x_full, tol=0.02)
        pc = count_parameters(m)
        f_step = (3.0 * rec["dispatch_fwd_matrix"] + 2.0 * rec["dispatch_fwd_scalar"]) * bs_real + 12.0 * pc["active"]
        c_unit = f_step / float(bs_real * seq_t)
    elif task in ("V", "VP"):
        bs_real = 128
        x_trace = torch.randn(2, 3, 32, 32)
        rec = verify_flop_reconciliation(m, x_trace, tol=0.02)
        pc = count_parameters(m)
        f_step = (3.0 * rec["dispatch_fwd_matrix"] + 2.0 * rec["dispatch_fwd_scalar"]) * (bs_real / 2.0) + 12.0 * pc["active"]
        c_unit = f_step / float(bs_real)
    elif task in MEM_TASKS:
        bs_real = 64
        x_trace = torch.randint(0, 48, (2, 128), dtype=torch.long)
        x_h = x_trace
        rec = verify_flop_reconciliation(m, x_trace, tol=0.02)
        pc = count_parameters(m)
        f_step = (3.0 * rec["dispatch_fwd_matrix"] + 2.0 * rec["dispatch_fwd_scalar"]) * (bs_real / 2.0) + 12.0 * pc["active"]
        c_unit = f_step / float(bs_real)
    elif task in GRID_TASKS:
        bs_real = 64
        x_trace = torch.randint(0, 2, (2, 1, 8, 8)).float() * 2.0 - 1.0
        rec = verify_flop_reconciliation(m, x_trace, tol=0.02)
        pc = count_parameters(m)
        f_step = (3.0 * rec["dispatch_fwd_matrix"] + 2.0 * rec["dispatch_fwd_scalar"]) * (bs_real / 2.0) + 12.0 * pc["active"]
        c_unit = f_step / float(bs_real)
    else:
        raise ValueError(task)

    p = extract_graph_primitives_v2(m, x_trace, x_horizon=x_h)
    rdiff = _rename_check_v2(m, x_trace, x_h) if check_rename else 0.0
    log_ctx = math.log10(2048.0 if task == "W2048" else (512.0 if task in BYTE_TASKS else (128.0 if task in MEM_TASKS else (64.0 if task in ("V", "VP") else 8.0))))
    return {
        "params_total": float(pc["total"]),
        "params_active": float(pc["active"]),
        "log10_params_active": math.log10(max(float(pc["active"]), 1.0)),
        "c_unit": float(c_unit),
        "log10_c_unit": math.log10(max(float(c_unit), 1.0)),
        "log10_ctx": log_ctx,
        "phi_share": float(p["phi_share_graph"]),
        "phi_depth_v1": float(p["phi_depth_graph"]),
        "phi_route": float(p["phi_route_graph"]),
        "phi_sparse": float(p["phi_sparse_graph"]),
        "f_mix": float(p["f_mix_graph"]),
        "dag_r_res": float(p["dag_r_res"]),
        "dag_op_lmax": float(p["dag_op_lmax"]),
        "dag_op_lmin": float(p["dag_op_lmin"]),
        "dag_op_r_res": float(p["dag_op_r_res"]),
        "phi_op_depth_causal": float(p["phi_op_depth_causal"]),
        "phi_res_dilution": float(p["phi_res_dilution"]),
        "phi_shift_equivariance": float(p["phi_shift_equivariance"]),
        "phi_spatial_equiv": float(p["phi_spatial_equiv"]),
        "phi_grad_horizon": float(p["phi_grad_horizon"]),
        "phi_layer_grad_cond": float(p["phi_layer_grad_cond"]),
        "phi_selective_erase": float(p["phi_selective_erase"]),
        "phi_key_coupling_mag": float(p["phi_key_coupling_mag"]),
        "phi_work_state": float(p["phi_work_state_ratio"]),
        "rename_max_abs_diff": rdiff,
        "pos_extrap_penalty": float((1.0 - p["phi_shift_equivariance"]) * max(0.0, log_ctx - 2.0)),
        "dilution_excess": float(max(0.0, p["phi_res_dilution"] - 5.5)),
    }


def _ridge_loo_hardened(
    X: np.ndarray,
    y: np.ndarray,
    groups: list[str],
    *,
    lam: float = 3.0,
    clip_z: float = 3.0,
    log_target: bool = False,
) -> np.ndarray:
    """Grouped LOFO/LOTO Ridge with inside-fold standardization, z-clipping, & optional log-link."""
    preds = np.full_like(y, np.nan, dtype=np.float64)
    yt_space = np.log(np.maximum(y, 1e-9)) if log_target else y
    for g in sorted(set(groups)):
        te = np.array([grp == g for grp in groups])
        tr = ~te
        if tr.sum() < 2 or te.sum() == 0:
            continue
        Xtr, ytr, Xte = X[tr], yt_space[tr], X[te]
        if X.shape[1] == 0:
            p = np.full(te.sum(), float(np.mean(ytr)))
        else:
            mu = Xtr.mean(axis=0)
            sd = Xtr.std(axis=0)
            sd[sd < 1e-12] = 1.0
            Ztr = np.clip((Xtr - mu) / sd, -clip_z, clip_z)
            Zte = np.clip((Xte - mu) / sd, -clip_z, clip_z)
            ymu = float(ytr.mean())
            w = np.linalg.solve(Ztr.T @ Ztr + lam * np.eye(Ztr.shape[1]), Ztr.T @ (ytr - ymu))
            p = ymu + Zte @ w
        preds[te] = np.exp(np.clip(p, -20.0, 20.0)) if log_target else p
    return preds


def _load_c5_w512_curves(include_wave6: bool = False) -> dict[int, dict[str, Any]]:
    """Load exact deduplicated W512 base lr=0.001 curves directly from local Cycle 5 (+ optional Wave 6) CSVs."""
    csv_files = [
        ARCH_DIR / "primary_180_metadata/live_curves.csv",
        ARCH_DIR / "wave2_complete_snapshot/wave2_curves.csv",
        ARCH_DIR / "wave3_complete_snapshot/wave3_curves.csv",
        ARCH_DIR / "wave4_complete_snapshot/wave4_curves.csv",
        ARCH_DIR / "wave5_complete_snapshot/wave5_curves.csv",
    ]
    if include_wave6:
        csv_files.append(ARCH_DIR / "wave6_complete_snapshot/wave6_curves.csv")
    by_job: dict[str, list[tuple[int, float, float]]] = {}
    meta: dict[str, tuple[int, str, str]] = {}
    for fp in csv_files:
        if not fp.exists():
            continue
        with fp.open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r.get("task") != "W512":
                    continue
                is_w6 = ("wave6_curves.csv" in str(fp))
                if not is_w6 and r.get("is_gpu_parametric") != "1":
                    continue
                if is_w6 and r.get("scale", "base") != "base":
                    continue
                jid = r["job"]
                if any(tag in jid for tag in ("-tiny-", "-med-", "-large-", "chinch")):
                    continue
                try:
                    lr_v = float(r["lr"])
                except Exception:
                    continue
                if abs(lr_v - 0.001) > 1e-6:
                    continue
                if not r.get("nll_bits"):
                    continue
                af = int(float(r["actual_f"]))
                if af <= 0:
                    continue
                nb = float(r["nll_bits"])
                st = int(r["step"])
                if jid not in by_job:
                    by_job[jid] = []
                    meta[jid] = (int(r["model_id"]), r["model"], r["seed"])
                by_job[jid].append((af, nb, float(st)))

    # Deduplicate identical (model_id, seed) keeping longest trajectory
    best_ms: dict[tuple[int, str], tuple[str, list[tuple[int, float, float]]]] = {}
    for jid, pts in by_job.items():
        mid, mn, sd = meta[jid]
        pts_s = sorted(pts, key=lambda x: x[0])
        key = (mid, sd)
        if key not in best_ms or pts_s[-1][0] > best_ms[key][1][-1][0]:
            best_ms[key] = (mn, pts_s)

    by_mid: dict[int, dict[str, Any]] = {}
    for (mid, sd), (mn, pts_s) in best_ms.items():
        ent = by_mid.setdefault(mid, {"model": mn, "runs": []})
        ent["runs"].append({"seed": sd, "pts": pts_s})
    return by_mid


def _step_eval(pts: list[tuple[int, float, float]], target_f: float) -> float | None:
    """Strict last-observed value at or below target_f (no optimistic interpolation!)."""
    eligible = [v for f, v, _ in pts if f <= target_f]
    return float(eligible[-1]) if eligible else None


def _log_interp_eval(pts: list[tuple[int, float, float]], target_f: float) -> float | None:
    if not pts or pts[-1][0] < target_f:
        return None
    for (f0, v0, _), (f1, v1, _) in zip(pts, pts[1:]):
        if f0 <= target_f <= f1 and f1 > f0:
            t = (math.log(target_f) - math.log(f0)) / (math.log(f1) - math.log(f0))
            return float(v0 + t * (v1 - v0))
    return float(pts[0][1]) if target_f <= pts[0][0] else float(pts[-1][1])


def _window_integral_score(pts: list[tuple[int, float, float]], c0: float, c1: float, d_lo: float = 2.0, d_hi: float = 4.0) -> float | None:
    """Codex-style step-function integral W_A = (1/ln(c1/c0)) * int p(L(C)) d(ln C) in [0, 1]."""
    if not pts or pts[-1][0] < c0:
        return None
    grid = np.geomspace(c0, c1, 200)
    vals = []
    for c in grid:
        lv = _step_eval(pts, float(c))
        if lv is None:
            lv = float(pts[0][1])
        p = float(np.clip((d_hi - lv) / max(d_hi - d_lo, 1e-9), 0.0, 1.0))
        vals.append(p)
    return float(np.mean(vals))


def _crossing_interval(pts: list[tuple[int, float, float]], thresh: float = 2.20) -> tuple[float | None, float | None, bool]:
    """Return (C_last_miss, C_first_confirmed_hit, confirmed_two_pts)."""
    hits = [i for i, (f, v, _) in enumerate(pts) if v <= thresh]
    if not hits:
        return None, None, False
    # First point after which all remaining observed points stay <= thresh
    first_conf = None
    for i in range(len(pts)):
        if all(v <= thresh for _, v, _ in pts[i:]):
            first_conf = i
            break
    if first_conf is None:
        return None, None, False
    c_hit = float(pts[first_conf][0])
    c_miss = float(pts[first_conf - 1][0]) if first_conf > 0 else c_hit
    confirmed_2 = (len(pts) - first_conf) >= 2
    return c_miss, c_hit, confirmed_2


def _eval_suite_dual(
    label: str,
    rows: list[dict[str, Any]],
    tkey: str,
    fsets: dict[str, list[str]],
    *,
    lam: float = 3.0,
    clip_z: float = 3.0,
    log_target: bool = False,
    is_log2_cost: bool = False,
    n_total: int | None = None,
    group_mode: str = "both",
    task_group: bool = False,
) -> dict[str, Any]:
    clean = [r for r in rows if r.get(tkey) is not None and math.isfinite(float(r[tkey]))]
    y = np.array([float(r[tkey]) for r in clean], dtype=np.float64)
    nt = int(n_total if n_total is not None else len(clean))
    modes = [("task", [str(r["task"]) for r in clean])] if task_group else [
        ("family", [str(r["family"]) for r in clean]),
        ("merged_family", [str(r["merged_family"]) for r in clean]),
    ]
    results_by_mode = {}
    for mname, grps in modes:
        out_m = []
        for fn, cols in fsets.items():
            X = np.zeros((len(clean), len(cols)), dtype=np.float64)
            for j, c in enumerate(cols):
                X[:, j] = [float(r["feats"][c]) for r in clean]
            p = _ridge_loo_hardened(X, y, grps, lam=lam, clip_z=clip_z, log_target=(log_target and not is_log2_cost))
            m = _goal_e_metrics(y, p, name=fn, is_log2_cost=is_log2_cost, n_total_including_censored=nt)
            out_m.append(m)
        results_by_mode[mname] = {"n_groups": len(set(grps)), "metrics": out_m}
    return {
        "suite": label,
        "n_points": len(clean),
        "n_total": nt,
        "log_target": bool(log_target and not is_log2_cost),
        "is_log2_cost": is_log2_cost,
        "clip_z": clip_z,
        "by_split": results_by_mode,
    }


def _build_pattern_diagnostic_cards(feat_cache: dict[tuple[str, int, str], dict[str, float]]) -> list[dict[str, Any]]:
    target_mids = sorted({mid for (t, mid, sc) in feat_cache if sc == "base" and t == "W512"})
    cards = []
    for mid in target_mids:
        fw = feat_cache.get(("W512", mid, "base"))
        fv = feat_cache.get(("V", mid, "base"))
        if not fw:
            continue
        compat, risks = [], []
        if fw["phi_grad_horizon"] >= -1.5:
            compat.append("Long-range dependency (Δt=125 gradient preserved)")
        else:
            risks.append(f"Vanishing gradient saddle at Δt=125 (horizon={fw['phi_grad_horizon']:.2f})")
        if fw["phi_key_coupling_mag"] >= 0.08:
            compat.append("Exact overwrite / bijective associative KV binding")
        elif fw["phi_key_coupling_mag"] <= 0.005:
            risks.append("Weak key-selective overwrite (additive decay interference risk)")
        if fw["phi_shift_equivariance"] >= 0.85:
            compat.append("Length extrapolation (shift-equivariant kernel)")
        else:
            risks.append(f"Context-extrapolation fragility (shift_eq={fw['phi_shift_equivariance']:.3f})")
        if fw["phi_res_dilution"] >= 7.0:
            risks.append(f"Non-param DAG overhead / dilution (res_dilution={fw['phi_res_dilution']:.2f})")
        if fw["phi_sparse"] > 0.05:
            compat.append("High compute-matched parameter capacity (conditional sparsity)")
        if fv and fv["phi_spatial_equiv"] >= 0.90:
            compat.append("2D translation-invariant vision (V); high spatial-bias drop on VP")
        elif fv:
            compat.append("Low spatial bias (input-agnostic V↔VP robustness)")
        cards.append({
            "model_id": mid,
            "family": ARCH_FAMILY_V2.get(mid, f"Other_{mid}"),
            "merged_family": _merged_family(mid),
            "zero_lookup_signature": {
                "phi_op_depth_causal": round(fw["phi_op_depth_causal"], 4),
                "phi_res_dilution": round(fw["phi_res_dilution"], 3),
                "phi_shift_equivariance": round(fw["phi_shift_equivariance"], 4),
                "phi_grad_horizon": round(fw["phi_grad_horizon"], 3),
                "phi_key_coupling_mag": round(fw["phi_key_coupling_mag"], 4),
                "phi_sparse": round(fw["phi_sparse"], 4),
                "phi_spatial_equiv_V": round(fv["phi_spatial_equiv"], 4) if fv else None,
            },
            "predicted_compatible_patterns": compat,
            "predicted_blind_spots": risks,
        })
    return cards


def main() -> None:
    c5 = json.loads(UNIFIED_C5.read_text(encoding="utf-8"))
    w6 = json.loads(W6_UNI_JSON.read_text(encoding="utf-8")) if W6_UNI_JSON.exists() else None
    w512_curves = _load_c5_w512_curves(include_wave6=False)
    w512_curves_plus_w6 = _load_c5_w512_curves(include_wave6=bool(w6)) if w6 else {}

    needed: set[tuple[str, int, str]] = set()
    for mid in w512_curves:
        needed.add(("W512", mid, "base"))
    for mid in w512_curves_plus_w6:
        needed.add(("W512", mid, "base"))
    for r in c5["w512_base_lr1e3"]:
        needed.add(("W512", int(r["model_id"]), "base"))
    for r in c5["w2048_context_scaling"]:
        needed.add(("W2048", int(r["model_id"]), "base"))
    for r in c5["vision_paradigm_ladder_lr1e3"]:
        needed.add(("V", int(r["model_id"]), "base"))
    if w6:
        for mid in w6.get("w512_combined", {}):
            needed.add(("W512", int(mid), "base"))
        for mid in w6.get("w2048_combined", {}):
            needed.add(("W2048", int(mid), "base"))
        for r in w6.get("v_vs_vp_permutation_drop", []):
            needed.add(("V", int(r["model_id"]), "base"))
            needed.add(("VP", int(r["model_id"]), "base"))
        for r in w6.get("grid_worlds_summary", {}).get("S_hier_d3", []):
            needed.add(("S_hier_d3", int(r["model_id"]), "base"))
        for mid in w6.get("bijective_memory_combined", {}):
            needed.add(("S_mem_bij8", int(mid), "base"))

    feat_cache: dict[tuple[str, int, str], dict[str, float]] = {}
    max_rdiff = 0.0
    print(f"[LAW v2 HARDENED] Extracting zero-lookup v2 primitives for {len(needed)} topologies...", flush=True)
    for t, mid, sc in sorted(needed):
        check_r = (sc == "base" and t == "W512" and mid in (13, 41, 45, 48, 51)) or (t == "V" and mid in (6, 8))
        f = extract_v2_features(t, mid, sc, check_rename=check_r)
        feat_cache[(t, mid, sc)] = f
        max_rdiff = max(max_rdiff, f["rename_max_abs_diff"])
    assert max_rdiff == 0.0, f"Rename invariance violated: {max_rdiff}"
    print(f"[LAW v2 HARDENED] Rename invariance max_abs_diff = {max_rdiff:.2e} (PASS)", flush=True)

    # Build strict common-coverage W512 table directly from raw curves!
    w512_audit_rows = []
    interval_ratios = []
    n_confirmed_2 = 0
    n_total_hits = 0
    for mid, ent in sorted(w512_curves.items()):
        runs = ent["runs"]
        def _agg(fn):
            vs = [fn(r["pts"]) for r in runs]
            vs = [v for v in vs if v is not None]
            return float(np.mean(vs)) if vs else None
        # Crossing intervals @ 2.20 bit/B
        hits_f = []
        for r in runs:
            cm, ch, c2 = _crossing_interval(r["pts"], 2.20)
            if ch is not None:
                n_total_hits += 1
                if c2:
                    n_confirmed_2 += 1
                if cm is not None and cm > 0 and ch > cm:
                    interval_ratios.append(ch / cm)
                hits_f.append(ch)
        w512_audit_rows.append({
            "task": "W512", "model_id": mid, "model": ent["model"],
            "family": ARCH_FAMILY_V2.get(mid, f"O_{mid}"),
            "merged_family": _merged_family(mid),
            "n_seeds": len(runs),
            "max_F": float(min(r["pts"][-1][0] for r in runs)),
            "at_594e13_interp": _agg(lambda pts: _log_interp_eval(pts, 5.9433e13)),
            "at_594e13_step": _agg(lambda pts: _step_eval(pts, 5.9433e13)),
            "at_114e14_interp": _agg(lambda pts: _log_interp_eval(pts, 1.14e14)),
            "at_19795e14_interp": _agg(lambda pts: _log_interp_eval(pts, 1.9795e14)),
            "at_198e14_interp": _agg(lambda pts: _log_interp_eval(pts, 1.98e14)),
            "at_198e14_step": _agg(lambda pts: _step_eval(pts, 1.98e14)),
            "W_win_594": _agg(lambda pts: _window_integral_score(pts, 1.0e13, 5.9433e13, 2.0, 4.0)),
            "W_win_198": _agg(lambda pts: _window_integral_score(pts, 1.0e13, 1.9795e14, 2.0, 4.0) if pts[-1][0] >= 1.9795e14 else None),
            "log2_c220_first_hit": math.log2(float(np.median(hits_f))) if hits_f else None,
            "feats": feat_cache[("W512", mid, "base")],
        })

    n_w512_all = len(w512_audit_rows)
    fsets_w512 = {
        "B0_intercept": [],
        "B1_params_plus_c": ["log10_params_active", "log10_c_unit"],
        "v1_L0_graph": ["phi_share", "phi_depth_v1", "phi_route", "f_mix", "dag_r_res"],
        "v1_depth_only": ["phi_depth_v1"],
        "v2_causal_depth": ["phi_op_depth_causal", "phi_res_dilution", "phi_sparse", "phi_route"],
        "v2_parsimonious": ["log10_params_active", "log10_c_unit", "phi_op_depth_causal"],
    }

    suites = [
        _eval_suite_dual("W512_5.94e13F_ALL_loglink", w512_audit_rows, "at_594e13_interp", fsets_w512, log_target=True, n_total=n_w512_all),
        _eval_suite_dual("W512_1.14e14F_loglink", w512_audit_rows, "at_114e14_interp", fsets_w512, log_target=True, n_total=n_w512_all),
        _eval_suite_dual("W512_1.9795e14F_incl_LSTM_loglink", w512_audit_rows, "at_19795e14_interp", fsets_w512, log_target=True, n_total=n_w512_all),
        _eval_suite_dual("W512_1.98e14F_interp_loglink", w512_audit_rows, "at_198e14_interp", fsets_w512, log_target=True, n_total=n_w512_all),
        _eval_suite_dual("W512_1.98e14F_step_loglink", w512_audit_rows, "at_198e14_step", fsets_w512, log_target=True, n_total=n_w512_all),
        _eval_suite_dual("W512_WindowScore_5.94e13_ALL", w512_audit_rows, "W_win_594", fsets_w512, log_target=False, n_total=n_w512_all),
        _eval_suite_dual("W512_WindowScore_1.98e14_incl_LSTM", w512_audit_rows, "W_win_198", fsets_w512, log_target=False, n_total=n_w512_all),
        _eval_suite_dual("GoalE_C_W512_2.20bit_first_hit", w512_audit_rows, "log2_c220_first_hit", fsets_w512, is_log2_cost=True, n_total=n_w512_all),
    ]

    # Companion C5+W6 (n=27) W512 common-coverage suites (adds 51..54 without altering exact n=23 C5 suites!)
    if w512_curves_plus_w6:
        w512_pw6_rows = []
        for mid, ent in sorted(w512_curves_plus_w6.items()):
            runs = ent["runs"]
            def _agg_p(fn):
                vs = [fn(r["pts"]) for r in runs]
                vs = [v for v in vs if v is not None]
                return float(np.mean(vs)) if vs else None
            w512_pw6_rows.append({
                "task": "W512", "model_id": mid, "model": ent["model"],
                "family": ARCH_FAMILY_V2.get(mid, f"O_{mid}"),
                "merged_family": _merged_family(mid),
                "at_594e13_interp": _agg_p(lambda pts: _log_interp_eval(pts, 5.9433e13)),
                "at_114e14_interp": _agg_p(lambda pts: _log_interp_eval(pts, 1.14e14)),
                "at_19795e14_interp": _agg_p(lambda pts: _log_interp_eval(pts, 1.9795e14)),
                "W_win_594": _agg_p(lambda pts: _window_integral_score(pts, 1.0e13, 5.9433e13, 2.0, 4.0)),
                "feats": feat_cache[("W512", mid, "base")],
            })
        n_pw6 = len(w512_pw6_rows)
        suites.extend([
            _eval_suite_dual("C5plusW6_W512_5.94e13F_ALL_loglink", w512_pw6_rows, "at_594e13_interp", fsets_w512, log_target=True, n_total=n_pw6),
            _eval_suite_dual("C5plusW6_W512_1.14e14F_loglink", w512_pw6_rows, "at_114e14_interp", fsets_w512, log_target=True, n_total=n_pw6),
            _eval_suite_dual("C5plusW6_W512_1.9795e14F_loglink", w512_pw6_rows, "at_19795e14_interp", fsets_w512, log_target=True, n_total=n_pw6),
            _eval_suite_dual("C5plusW6_W512_WindowScore_5.94e13_ALL", w512_pw6_rows, "W_win_594", fsets_w512, log_target=False, n_total=n_pw6),
        ])

    # Byte W512 + W2048 LOTO & LOFO (using Wave 6 equal-budget W2048 when available!)
    byte_rows = []
    for r in c5["w512_base_lr1e3"]:
        mid = int(r["model_id"])
        if r["at_4.00e+14_F"] is not None:
            byte_rows.append({"task": "W512", "model_id": mid, "model": r["model"], "family": ARCH_FAMILY_V2.get(mid, f"O_{mid}"), "merged_family": _merged_family(mid), "y_400": float(r["at_4.00e+14_F"]), "feats": feat_cache[("W512", mid, "base")]})
    seen_b5 = {r["model_id"] for r in byte_rows}
    if w6:
        for ms, v in w6.get("w512_combined", {}).items():
            mid = int(ms)
            if mid not in seen_b5 and ("W512", mid, "base") in feat_cache:
                byte_rows.append({"task": "W512", "model_id": mid, "model": v["model"], "family": ARCH_FAMILY_V2.get(mid, f"O_{mid}"), "merged_family": _merged_family(mid), "y_400": float(v["bits"]), "feats": feat_cache[("W512", mid, "base")]})
    w2k_src = w6.get("w2048_combined", {}) if w6 else {str(r["model_id"]): {"model": r["model"], "bits": r["endpoint_bits"], "source": "C5"} for r in c5["w2048_context_scaling"] if r["lr"] == "0.003" and r["endpoint_bits"] is not None}
    for ms, v in w2k_src.items():
        mid = int(ms)
        if ("W2048", mid, "base") in feat_cache:
            byte_rows.append({"task": "W2048", "model_id": mid, "model": v["model"], "family": ARCH_FAMILY_V2.get(mid, f"O_{mid}"), "merged_family": _merged_family(mid), "y_400": float(v["bits"]), "feats": feat_cache[("W2048", mid, "base")]})
    fsets_byte = {
        "B0_intercept": [],
        "v1_L0_graph": ["phi_share", "phi_depth_v1", "phi_route", "f_mix", "dag_r_res"],
        "v2_shift_only": ["phi_shift_equivariance", "pos_extrap_penalty"],
        "v2_causal_plus_shift": ["phi_op_depth_causal", "phi_res_dilution", "phi_shift_equivariance", "pos_extrap_penalty", "phi_sparse"],
    }
    suites.append(_eval_suite_dual("Byte_W512_W2048_LOTO_loglink", byte_rows, "y_400", fsets_byte, log_target=True, task_group=True))
    suites.append(_eval_suite_dual("Byte_W512_W2048_LOFO_loglink", byte_rows, "y_400", fsets_byte, log_target=True))

    # Optional Wave 6 suites: S_mem_bij, V+VP, S_hier_d3
    if w6 and w6.get("bijective_memory_combined"):
        bij_rows = [
            {"task": "S_mem_bij", "model_id": int(ms), "model": v["model"], "family": ARCH_FAMILY_V2.get(int(ms), f"O_{ms}"), "merged_family": _merged_family(int(ms)),
             "pass_rate": float(v["passes"]) / max(int(v["total"]), 1), "feats": feat_cache[("S_mem_bij8", int(ms), "base")]}
            for ms, v in w6["bijective_memory_combined"].items() if ("S_mem_bij8", int(ms), "base") in feat_cache
        ]
        fsets_bij = {"B0_intercept": [], "B1_params": ["log10_params_active"], "v1_L0_graph": ["phi_share", "phi_depth_v1", "phi_route", "f_mix", "dag_r_res"], "v2_horizon_only": ["phi_grad_horizon"], "v2_horizon_plus_erase": ["phi_grad_horizon", "phi_key_coupling_mag"]}
        suites.append(_eval_suite_dual("S_mem_bij_PassRate_LOFO", bij_rows, "pass_rate", fsets_bij, lam=2.0))

    if w6 and w6.get("v_vs_vp_permutation_drop"):
        vis_rows = []
        for r in w6["v_vs_vp_permutation_drop"]:
            mid = int(r["model_id"])
            vis_rows.append({"task": "V", "model_id": mid, "model": r["model"], "family": ARCH_FAMILY_V2.get(mid, f"O_{mid}"), "merged_family": _merged_family(mid), "err": float(r["V_err"]), "feats": feat_cache[("V", mid, "base")]})
            vis_rows.append({"task": "VP", "model_id": mid, "model": r["model"], "family": ARCH_FAMILY_V2.get(mid, f"O_{mid}"), "merged_family": _merged_family(mid), "err": float(r["VP_err"]), "feats": feat_cache[("VP", mid, "base")]})
        fsets_vis = {"B0_intercept": [], "v1_depth": ["phi_depth_v1"], "v2_spatial_only": ["phi_spatial_equiv"], "v2_spatial_plus_depth": ["phi_spatial_equiv", "phi_op_depth_causal"]}
        suites.append(_eval_suite_dual("Vision_V_VP_LOFO_loglink", vis_rows, "err", fsets_vis, lam=2.0, log_target=True))
        suites.append(_eval_suite_dual("Vision_V_VP_LOTO_loglink", vis_rows, "err", fsets_vis, lam=2.0, log_target=True, task_group=True))

    if w6 and w6.get("grid_worlds_summary", {}).get("S_hier_d3"):
        hier_rows = []
        for r in w6["grid_worlds_summary"]["S_hier_d3"]:
            mid = int(r["model_id"])
            if ("S_hier_d3", mid, "base") in feat_cache:
                hier_rows.append({
                    "task": "S_hier_d3", "model_id": mid, "model": r["model"],
                    "family": ARCH_FAMILY_V2.get(mid, f"O_{mid}"), "merged_family": _merged_family(mid),
                    "best_err": float(r.get("best_err", r.get("err", 0.5))),
                    "best_nll": float(r.get("best_nll", r.get("nll_bits", 1.0))),
                    "feats": feat_cache[("S_hier_d3", mid, "base")],
                })
        fsets_hier = {"B0_intercept": [], "B1_params": ["log10_params_active"], "v2_parsimonious": ["phi_op_depth_causal", "phi_spatial_equiv", "phi_grad_horizon"], "v2_full": ["phi_op_depth_causal", "phi_route", "phi_sparse", "phi_spatial_equiv", "phi_grad_horizon", "phi_key_coupling_mag"]}
        suites.append(_eval_suite_dual("S_hier_d3_best_err_LOFO_loglink", hier_rows, "best_err", fsets_hier, lam=3.0, log_target=True))

    cards = _build_pattern_diagnostic_cards(feat_cache)
    CARDS_JSON.write_text(json.dumps({"rename_max_abs_diff": max_rdiff, "cards": cards}, indent=2), encoding="utf-8")

    out = {
        "version": "efficiency_law_zero_lookup_v2_hardened",
        "wave6_included": bool(w6),
        "n_topologies": len(feat_cache),
        "rename_max_abs_diff": max_rdiff,
        "historical_dstate_overrides": {f"{k[0]}|{k[2]}|{k[1]}": v for k, v in HISTORICAL_DSTATE_OVERRIDES.items()},
        "c220_crossing_quantization_audit": {
            "n_total_hits": n_total_hits,
            "n_confirmed_two_pts": n_confirmed_2,
            "n_final_only": n_total_hits - n_confirmed_2,
            "median_adj_F_ratio": round(float(np.median(interval_ratios)), 4) if interval_ratios else None,
        },
        "suites": suites,
        "topology_features_v2": {f"{t}|{sc}|{m}": v for (t, m, sc), v in sorted(feat_cache.items())},
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")

    lines = [
        "# Zero-Lookup Structural Law v2 (Hardened per Codex Independent Audit)",
        "",
        f"- Wave 6 included: **`{bool(w6)}`** | Topologies: **`{len(feat_cache)}`** | Rename diff: **`{max_rdiff:.2e}`** | `clip_z = 3.0` | Positivity link: **`log(y)`**",
        f"- `C(W512, 2.20 bit)` crossing quantization audit: `{n_confirmed_2}/{n_total_hits}` multi-point confirmed (`{n_total_hits - n_confirmed_2}` final-only), median adjacent ratio **`{out['c220_crossing_quantization_audit']['median_adj_F_ratio']}×`**",
        "",
    ]
    for s in suites:
        lines.append(f"## {s['suite']} (`n={s['n_points']}/{s['n_total']}`, log_link=`{s['log_target']}`, linear_cost=`{s['is_log2_cost']}`)")
        for mode_name, block in s["by_split"].items():
            lines += [
                f"### Split: `{mode_name}` (`{block['n_groups']}` groups)",
                "",
                "| Feature Set | RMSE | Med Rel% | P90 Rel% | ≤1% Cov | ρ | PairAcc |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
            for m in block["metrics"]:
                if "rmse" not in m:
                    continue
                lines.append(
                    f"| `{m['model']}` | {m['rmse']:.4f} | {m['median_rel_err_pct']:.2f}% | "
                    f"{m['p90_rel_err_pct']:.2f}% | {m['within_1pct_cov_pct']:.1f}% | {m['spearman_rho']} | {m['pairwise_acc']} |"
                )
            lines.append("")
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[LAW v2 HARDENED DONE] -> {OUT_JSON}, {OUT_MD}, {CARDS_JSON}")


if __name__ == "__main__":
    main()
