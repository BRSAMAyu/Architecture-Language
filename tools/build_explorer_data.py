#!/usr/bin/env python3
"""Compile compact, browser-ready explorer data + searchable GitHub CSV catalogs.

Outputs:
  docs/data/explorer_data.json                  (< 2.5 MB, powers GitHub Pages explorer)
  docs/catalog/arch_families_1950_2026.csv      (59 families, natively searchable on GitHub)
  docs/catalog/controlled_4090_benchmarks.csv   (Wave 1-6 models + primitives + scaling + rep tax)
  docs/catalog/frontier_mechanisms_2017_2026.csv (31 cleanly quoted frontier mechanisms)
"""
from __future__ import annotations

import csv
import json
import math
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
DATA_OUT = REPO / "docs" / "data"
CAT_OUT = REPO / "docs" / "catalog"
DATA_OUT.mkdir(parents=True, exist_ok=True)
CAT_OUT.mkdir(parents=True, exist_ok=True)


def _clean(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        if math.isnan(float(v)) or math.isinf(float(v)):
            return None
        return round(float(v), 6)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, str):
        return v
    return v


def main() -> None:
    # 1. Load unified 1950-2026 historical parquet
    obs_p = REPO / "Shared-Data/normalized/antigravity/unified_1950_2026_obs.parquet"
    df = pd.read_parquet(obs_p)

    # 1a. 59 Architecture families summary
    fam_rows = []
    for fam, g in df.groupby("arch_family", sort=True):
        c_vals = g["c_train_flops"].dropna()
        p_vals = g["params_total"].dropna()
        yrs = g["year"].dropna()
        grades = g["evidence_grade"].value_counts().to_dict()
        doms = sorted(str(x) for x in g["domain"].dropna().unique())
        top_bms = [str(x) for x in g["benchmark"].value_counts().head(4).index]
        fam_rows.append({
            "family": str(fam),
            "paradigm": str(g["paradigm"].mode().iloc[0]) if not g["paradigm"].dropna().empty else "",
            "n_obs": int(len(g)),
            "n_models": int(g["model_name"].nunique()),
            "year_min": int(yrs.min()) if not yrs.empty else None,
            "year_max": int(yrs.max()) if not yrs.empty else None,
            "domains": ", ".join(doms),
            "n_domains": len(doms),
            "c_min_flops": _clean(float(c_vals.min())) if not c_vals.empty else None,
            "c_median_flops": _clean(float(c_vals.median())) if not c_vals.empty else None,
            "c_max_flops": _clean(float(c_vals.max())) if not c_vals.empty else None,
            "params_median": _clean(float(p_vals.median())) if not p_vals.empty else None,
            "grade_A": int(grades.get("A", 0)),
            "grade_B": int(grades.get("B", 0)),
            "grade_C": int(grades.get("C", 0)),
            "grade_D": int(grades.get("D", 0)),
            "top_benchmarks": "; ".join(top_bms),
            "phi_share_prior": _clean(g["expert_prior_phi_share"].median()),
            "phi_depth_prior": _clean(g["expert_prior_phi_depth"].median()),
            "phi_route_prior": _clean(g["expert_prior_phi_route"].median()),
            "phi_mem_prior": _clean(g["expert_prior_phi_mem"].median()),
            "phi_sparse_prior": _clean(g["expert_prior_phi_sparse"].median()),
        })
    fam_rows.sort(key=lambda r: -r["n_obs"])
    pd.DataFrame(fam_rows).to_csv(CAT_OUT / "arch_families_1950_2026.csv", index=False)

    # 1b. Historical models summary (compact top-level row per unique model_name + arch_family + domain)
    mod_rows = []
    # Keep Grade A/B/C milestones & top models; compact keys to stay < 2.0 MB!
    g_mod = df.groupby(["model_name", "arch_family", "domain"], sort=False)
    for (mn, fam, dom), g in g_mod:
        yrs = g["year"].dropna()
        cv = g["c_train_flops"].dropna()
        pv = g["params_total"].dropna()
        best_grade = sorted(g["evidence_grade"].dropna().unique())[0] if not g["evidence_grade"].dropna().empty else "D"
        bms = sorted(str(x) for x in g["benchmark"].dropna().unique())
        mod_rows.append({
            "m": str(mn),
            "f": str(fam),
            "d": str(dom),
            "y": int(yrs.min()) if not yrs.empty else None,
            "n": int(len(g)),
            "g": str(best_grade),
            "p": round(float(pv.median()), 0) if not pv.empty else None,
            "c": float(f"{float(cv.median()):.3e}") if not cv.empty else None,
            "b": "; ".join(bms[:2]),
            "t": str(g["track"].iloc[0]),
        })
    mod_rows.sort(key=lambda r: (-(r["y"] or 0), -r["n"], r["m"]))

    # 2. Controlled 4090 benchmark models (Wave 1-6 + zero-lookup diagnostic cards + counterfactuals)
    w6 = json.loads((REPO / "Antigravity-Research/experiments/server_8h_v02/results/wave6_universality_and_dynamics.json").read_text(encoding="utf-8"))
    cards_raw = json.loads((REPO / "Antigravity-Research/experiments/server_8h_v02/results/architecture_pattern_diagnostic_cards.json").read_text(encoding="utf-8"))
    cards_by_id = {int(c["model_id"]): c for c in cards_raw["cards"]}
    w6_cf = json.loads((REPO / "Antigravity-Research/experiments/server_8h_v02/archives/wave6_complete_snapshot/w6_counterfactual_audit.json").read_text(encoding="utf-8"))
    w5_cf_p = REPO / "Antigravity-Research/experiments/server_8h_v02/results/w5a_bijective_counterfactual_audit.json"
    w5_cf = json.loads(w5_cf_p.read_text(encoding="utf-8")) if w5_cf_p.exists() else {"records": []}

    uni_by_id = {int(r["model_id"]): r for r in w6["universality_7axis_table"]}
    rep_by_id = {int(r["model_id"]): r for r in w6["repetition_tax_table"]}
    vp_by_id = {int(r["model_id"]): r for r in w6["v_vs_vp_permutation_drop"]}
    hier_by_id = {int(r["model_id"]): r for r in w6["grid_worlds_summary"]["S_hier_d3"]}
    hier_cf = defaultdict(list)
    for r in w6_cf["hier_records"]:
        hier_cf[int(r["model_id"])].append(r)

    chin_med = {}
    chin_large = {}
    for r in w6["frontier_chinchilla_w6b"]:
        mid = int(r["model_id"])
        if r["scale"] == "med":
            if mid not in chin_med or r["bits_2e15"] < chin_med[mid]:
                chin_med[mid] = float(r["bits_2e15"])
        elif r["scale"] == "large":
            if mid not in chin_large or r["bits_2e15"] < chin_large[mid]:
                chin_large[mid] = float(r["bits_2e15"])

    bij_by_id = {int(k): dict(v) for k, v in w6["bijective_memory_combined"].items()}
    # Also merge Cycle 5 W5A bijective counterfactual summary (gives GDN-SD 13/16, Mamba-2-SD 8/16, etc.!)
    w5_agg: dict[int, dict[str, Any]] = {}
    for row in w5_cf.get("summary", []):
        if str(row.get("lr")) not in ("0.003", "3e-3"):
            continue
        mid = int(row["model_id"])
        ent = w5_agg.setdefault(mid, {"model": row["model"], "passes": 0, "total": 0})
        ent["passes"] += int(row.get("n_genuine_pass", 0))
        ent["total"] += int(row.get("n", 0))
    for mid, ent in w5_agg.items():
        if mid not in bij_by_id:
            bij_by_id[mid] = ent
    w512_by_id = {int(k): v for k, v in w6["w512_combined"].items()}
    w2k_by_id = {int(k): v for k, v in w6["w2048_combined"].items()}

    # Collect every controlled model_id present in any summary
    name_map: dict[int, str] = {}
    for src in (w512_by_id, w2k_by_id, vp_by_id, hier_by_id, rep_by_id, uni_by_id, bij_by_id):
        for mid, obj in src.items():
            if obj.get("model"):
                name_map[mid] = obj["model"]
    for mid, c in cards_by_id.items():
        if mid not in name_map:
            name_map[mid] = c["family"]

    ctrl_rows = []
    for mid in sorted(name_map):
        card = cards_by_id.get(mid, {})
        sig = card.get("zero_lookup_signature", {})
        u = uni_by_id.get(mid, {})
        rp = rep_by_id.get(mid, {})
        vp = vp_by_id.get(mid, {})
        hr = hier_by_id.get(mid, {})
        hcf = hier_cf.get(mid, [])
        bj = bij_by_id.get(mid, {})
        ctrl_rows.append({
            "model_id": mid,
            "model": name_map[mid],
            "family": card.get("family", ""),
            "merged_family": card.get("merged_family", ""),
            "n_axes": u.get("n_axes"),
            "mean_norm_regret": u.get("mean_norm_regret"),
            "worst_case_regret": u.get("worst_case_regret"),
            "w512_bits": (w512_by_id.get(mid, {}).get("bits") or rp.get("W512_1x_bits")),
            "w2048_bits": w2k_by_id.get(mid, {}).get("bits"),
            "med_2e15_bits": chin_med.get(mid),
            "large_2e15_bits": chin_large.get(mid),
            "v_err": vp.get("V_err"),
            "vp_err": vp.get("VP_err"),
            "vp_minus_v": vp.get("VP_minus_V_drop"),
            "hier_d3_best_err": hr.get("best_err"),
            "hier_d3_min_act_bits": round(float(np.mean([x["min_active_delta_bits"] for x in hcf])), 3) if hcf else None,
            "hier_d3_cf_sens": f"{sum(1 for x in hcf if x['min_active_delta_bits'] >= 0.50 and x['max_irrel_abs_delta_bits'] <= 0.05)}/{len(hcf)}" if hcf else None,
            "bij_pass": f"{bj['passes']}/{bj['total']}" if bj else None,
            "rep_tax_2x_bits": rp.get("tax_2x_bits"),
            "rep_tax_8x_bits": rp.get("tax_8x_bits"),
            "phi_op_depth_causal": sig.get("phi_op_depth_causal"),
            "phi_res_dilution": sig.get("phi_res_dilution"),
            "phi_shift_equivariance": sig.get("phi_shift_equivariance"),
            "phi_grad_horizon": sig.get("phi_grad_horizon"),
            "phi_key_coupling_mag": sig.get("phi_key_coupling_mag"),
            "phi_sparse": sig.get("phi_sparse"),
            "phi_spatial_equiv_V": sig.get("phi_spatial_equiv_V"),
            "compatible_patterns": card.get("predicted_compatible_patterns", []),
            "blind_spots": card.get("predicted_blind_spots", []),
        })
    # Write flat CSV (join list columns)
    flat_ctrl = []
    for r in ctrl_rows:
        fc = dict(r)
        fc["compatible_patterns"] = "; ".join(fc["compatible_patterns"])
        fc["blind_spots"] = "; ".join(fc["blind_spots"])
        flat_ctrl.append(fc)
    pd.DataFrame(flat_ctrl).to_csv(CAT_OUT / "controlled_4090_benchmarks.csv", index=False)

    # 3. Clean 31 frontier mechanisms
    front_src = REPO / "Antigravity-Research/literature/post_transformer_frontier_anatomy_2017_2026.csv"
    front_df = pd.read_csv(front_src)
    assert front_df.shape == (31, 12), front_df.shape
    front_df.to_csv(CAT_OUT / "frontier_mechanisms_2017_2026.csv", index=False)
    front_rows = [{k: _clean(v) for k, v in rec.items()} for rec in front_df.to_dict(orient="records")]

    # 4. Pipeline stats
    pipeline_stats = {
        "updated": "2026-12-26",
        "historical_obs": int(len(df)),
        "historical_models": int(df["model_name"].nunique()),
        "historical_model_domain_rows": len(mod_rows),
        "historical_families": len(fam_rows),
        "historical_benchmarks": int(df["benchmark"].nunique()),
        "year_span": "1950–2026",
        "grade_counts": {str(k): int(v) for k, v in df["evidence_grade"].value_counts().items()},
        "gpu_runs_dedup": 1070,
        "wave6_gpu_runs": 260,
        "cpu_mechanism_runs": 1352,
        "nb101_archs": 423624,
        "nb101_records": 5083488,
        "codex_scaling_comparisons": 76,
        "zero_lookup_topologies": 86,
        "frontier_mechanisms": len(front_rows),
        "gpt_c4_curves": 51,
        "counterfactual_cuda_audits": 104,
    }

    payload = {
        "pipeline_stats": pipeline_stats,
        "controlled_4090_models": ctrl_rows,
        "historical_families": fam_rows,
        "historical_models": mod_rows,
        "frontier_mechanisms": front_rows,
    }
    out_json = DATA_OUT / "explorer_data.json"
    out_json.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    sz_kb = out_json.stat().st_size / 1024
    print(f"WROTE {out_json.relative_to(REPO)} ({sz_kb:.1f} KiB) | ctrl={len(ctrl_rows)} fams={len(fam_rows)} hist_models={len(mod_rows)} frontier={len(front_rows)}")
    for fn in sorted(CAT_OUT.glob("*.csv")):
        print(f"WROTE {fn.relative_to(REPO)} ({fn.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
