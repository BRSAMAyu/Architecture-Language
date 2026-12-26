#!/usr/bin/env python3
"""Universal Intelligence Compute Efficiency (ICE) Prediction Calculator v0.1.

Pipeline (Section 14-07):
  Parse Architecture Spec (JSON)
    -> Extract Pre-Training Mathematical Structure Phi(A)
    -> Determine Information Level (L0..L4)
    -> Check Applicability Domain (Mahalanobis distance vs training distribution)
    -> Predict Raw Error Rate + Implied Compute-Multiplier M_eff
    -> Compute 90% Conformal Uncertainty Interval
    -> Attribute Efficiency Contributions by Structural Factor
    -> Emit Explicit OOD & Methodological Risk Warnings

STRICT LEAKAGE GUARD:
  Model name / paper title / author / year fields in the input JSON are strictly
  for display and NEVER enter any numerical feature vector.

Usage:
  python3 ice_calculator.py examples/transformer_760m.json
  python3 ice_calculator.py --batch examples/
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path("/Users/a/research/CGI asset/Architecture-Language")
DEFAULT_MODEL_PATH = ROOT / "Antigravity-Research/results/calculator_model_v0.1.json"

FORBIDDEN_FEATURE_TOKENS = ("err", "acc", "loss", "ppl", "fid", "wer", "score", "target", "year", "author", "model_name")


def spec_to_features(spec: dict[str, Any]) -> dict[str, float]:
    """Deterministically compute pre-training Phi(A) + optional L2-L4 descriptors from JSON spec."""
    d_mix = float(spec.get("d_mix", 1.0))
    kappa = float(np.clip(spec.get("kappa_adapt", 0.0), 0.0, 1.0))
    rho_share = float(spec.get("rho_share", 0.0))
    depth_nom = max(float(spec.get("depth_nominal", 1.0)), 1.0)
    l_eff = max(float(spec.get("l_eff", depth_nom)), 0.1)
    width = max(float(spec.get("width_nominal", 64.0)), 1.0)
    params_total = max(float(spec.get("params_total", 1e6)), 1.0)
    params_active = max(float(spec.get("params_active", params_total)), 1.0)
    state_cap = max(float(spec.get("state_capacity", 0.0)), 0.0)
    ctx_len = max(float(spec.get("context_length", 1.0)), 1.0)
    r_res = float(np.clip(spec.get("r_res", 0.0), 0.0, 1.0))
    chi_op = float(spec.get("chi_op", 2.0))
    f_mix = float(np.clip(spec.get("f_mix", 0.4), 0.0, 1.0))
    fwd_flops = float(spec.get("compute_fwd_flops", 2.0 * params_active))
    train_flops = spec.get("compute_train_flops")
    train_size = spec.get("train_samples")

    prim = spec.get("primitives", {})
    upd = spec.get("update_rule", "first_order_sgd")
    mod = str(spec.get("modality", "Language")).lower()
    task = spec.get("task_stats", {})

    f: dict[str, float] = {
        # Level 0 (scale-free structural ratios)
        "log_d_mix": math.log2(1.0 + max(d_mix, 0.0)),
        "kappa_adapt": kappa,
        "rho_share": rho_share,
        "gamma_mem": float(np.clip(math.log1p(state_cap) / max(math.log1p(ctx_len * width), 1.0), 0.0, 1.5)),
        "l_eff_ratio": float(np.clip(l_eff / depth_nom, 0.0, 2.0)),
        "r_res": r_res,
        "chi_op": chi_op,
        "alpha_aspect": math.log(width / max(l_eff, 1.0)),
        "log_s_act": math.log10(float(np.clip(params_active / params_total, 1e-4, 1.0))),
        "rho_comp": math.log10(max(fwd_flops, 1.0) / (2.0 * params_active)),
        "f_mix": f_mix,
        "is_additive_partition": float(prim.get("additive_partition", 0.0)),
        "is_kernel_nonparam": float(prim.get("kernel_nonparam", 0.0)),
        "is_multiplicative_gate": float(prim.get("multiplicative_gate", 0.0)),
        "is_pairwise_attention": float(prim.get("pairwise_attention", 0.0)),
        "is_recurrent_state": float(prim.get("recurrent_state", 0.0)),
        # Level 1 (scale coordinates)
        "log_params_total": math.log10(params_total),
        "log_params_active": math.log10(params_active),
        "log_l_eff": math.log1p(l_eff),
        "log_width": math.log10(1.0 + width),
        "log_state_cap": math.log10(1.0 + state_cap),
        # Level 2 (learning rule & mechanism)
        "upd_closed_form": 1.0 if upd == "closed_form" else 0.0,
        "upd_greedy_split": 1.0 if upd == "greedy_split" else 0.0,
        "upd_first_order_sgd": 1.0 if upd == "first_order_sgd" else 0.0,
        "upd_nonparam_instance": 1.0 if upd == "nonparam_instance" else 0.0,
        "is_ensemble": float(spec.get("is_ensemble", 0.0)),
        "has_normalization": float(spec.get("has_normalization", 1.0)),
        "has_reg": float(spec.get("has_reg", 1.0)),
        # Level 3 (prescribed compute/input budget)
        "log_compute_train_flops": math.log10(float(train_flops)) if (train_flops and float(train_flops) > 0) else float("nan"),
        "log_compute_fwd_flops": math.log10(max(fwd_flops, 1.0)),
        "log_train_size": math.log10(float(train_size)) if (train_size and float(train_size) > 0) else float("nan"),
        "log_context_len": math.log10(1.0 + ctx_len),
        # Level 4 (task structural descriptors)
        "mod_vision": 1.0 if mod == "vision" else 0.0,
        "mod_tabular": 1.0 if mod == "tabular" else 0.0,
        "mod_graph": 1.0 if mod == "graph" else 0.0,
        "mod_language": 1.0 if mod == "language" else 0.0,
        "mod_multimodal": 1.0 if mod == "multimodal" else 0.0,
        "mod_diffusion": 1.0 if mod == "diffusion" else 0.0,
        "mod_audio": 1.0 if mod == "audio" else 0.0,
        "task_log_n_features": math.log10(max(float(task.get("n_features", ctx_len)), 1.0)),
        "task_log_dimensionality": float(task.get("log_dimensionality", 0.0)),
        "task_class_entropy": float(task.get("class_entropy", math.log2(max(float(task.get("n_classes", 10.0)), 2.0)))),
        "task_log_n_classes": math.log10(max(float(task.get("n_classes", 10.0)), 2.0)),
        "task_minority_ratio": float(task.get("minority_ratio", 0.0)),
        "task_attr_entropy": float(task.get("attr_entropy", 0.0)),
        "task_autocorrelation": float(task.get("autocorrelation", 0.0)),
        "task_max_mutual_info": float(task.get("max_mutual_info", 0.0)),
        "task_mean_skewness": float(task.get("mean_skewness", 0.0)),
        "task_mean_kurtosis": float(task.get("mean_kurtosis", 0.0)),
    }
    f["align_share_spatial"] = f["rho_share"] * (f["mod_vision"] + f["mod_diffusion"] + f["mod_graph"] + f["mod_multimodal"])
    f["align_partition_tabular"] = f["is_additive_partition"] * f["mod_tabular"]
    f["align_attn_seq_or_mm"] = f["is_pairwise_attention"] * (f["mod_language"] + f["mod_multimodal"] + f["mod_diffusion"] + f["mod_audio"])
    f["align_res_depth"] = f["r_res"] * f["log_l_eff"]
    return f


class ICECalculator:
    def __init__(self, model_path: Path = DEFAULT_MODEL_PATH):
        self.artifact = json.loads(Path(model_path).read_text())

    def predict(self, spec: dict[str, Any], level: str = "L4") -> dict[str, Any]:
        if level not in self.artifact["levels"]:
            raise ValueError(f"Unknown level {level}; expected one of {list(self.artifact['levels'])}")
        lvl = self.artifact["levels"][level]
        feats = spec_to_features(spec)
        cols = lvl["features"]
        for c in cols:
            for bad in FORBIDDEN_FEATURE_TOKENS:
                assert bad not in c.lower(), f"Leakage violation: {c}"

        x_raw = np.array([feats.get(c, np.nan) for c in cols], dtype=float)
        medians = np.array(lvl["imputer_medians"], dtype=float)
        imputed_cols = [cols[i] for i in range(len(cols)) if not np.isfinite(x_raw[i])]
        x_imp = np.where(np.isfinite(x_raw), x_raw, medians)
        mu = np.array(lvl["scaler_mean"], dtype=float)
        sc = np.array(lvl["scaler_scale"], dtype=float)
        coef = np.array(lvl["ridge_coef"], dtype=float)
        intercept = float(lvl["ridge_intercept"])
        x_s = (x_imp - mu) / sc

        contrib = x_s * coef
        y_log = float(intercept + np.sum(contrib))
        y_log_clipped = float(np.clip(y_log, math.log(0.002), math.log(0.995)))
        pred_err = float(math.exp(y_log_clipped))
        q90 = float(lvl["resid_q90_log"])
        err_lo = float(max(0.001, math.exp(y_log_clipped - q90)))
        err_hi = float(min(0.999, math.exp(y_log_clipped + q90)))

        # Compute dimensionless M_eff relative to global cross-paradigm reference curve if C_train supplied
        ref = self.artifact.get("global_ref_curve_log_err_vs_log10_Ctrain")
        c_train = spec.get("compute_train_flops")
        meff_est = None
        if ref and c_train and float(c_train) > 0:
            ic, sl = float(ref[0]), float(ref[1])
            log10_c_ref = (math.log(pred_err) - ic) / sl
            meff_est = float(10.0 ** np.clip(log10_c_ref - math.log10(float(c_train)), -6.0, 6.0))

        # Mahalanobis applicability domain check
        cov_inv = np.array(lvl["cov_inv"], dtype=float)
        maha = float(math.sqrt(max(0.0, float(x_s @ cov_inv @ x_s))))
        p95, p99 = float(lvl["mahalanobis_p95"]), float(lvl["mahalanobis_p99"])
        if maha <= p95:
            domain_status = "IN_DOMAIN"
        elif maha <= p99:
            domain_status = "EXTRAPOLATION_MODERATE"
        else:
            domain_status = "OUT_OF_DOMAIN_HIGH_RISK"

        # Attribution breakdown (top 5 drivers reducing or increasing log-error)
        idx_sorted = np.argsort(np.abs(contrib))[::-1][:6]
        attributions = [
            {
                "feature": cols[i],
                "delta_log_err": float(contrib[i]),
                "effect": "improves_efficiency" if contrib[i] < 0 else "increases_error",
            }
            for i in idx_sorted
        ]

        risks = []
        if domain_status != "IN_DOMAIN":
            risks.append(f"Mahalanobis distance {maha:.2f} exceeds p95={p95:.2f} (p99={p99:.2f}); prediction is extrapolating.")
        if imputed_cols:
            risks.append(f"Missing inputs imputed to training median: {', '.join(imputed_cols[:5])}.")
        if level in ("L0", "L1"):
            risks.append("Low information level (no compute budget or task stats): expect wide cross-paradigm uncertainty.")
        if float(spec.get("params_total", 1.0)) > 1e11:
            risks.append("Frontier scale (>100B params) lies outside Cycle 1 controlled-benchmark bulk.")
        if str(spec.get("modality", "")).lower() in ("diffusion", "audio", "rl"):
            risks.append(f"Modality '{spec.get('modality')}' has small Cycle 1 training support; treat as directional only.")
        risks.append("Cycle 1 v0.1 accuracy is far above the 1% Goal E aspirational target; never interpret as ±1% point precision.")

        return {
            "calculator_version": self.artifact["version"],
            "display_label_ignored_by_model": spec.get("label", "unnamed"),
            "level": level,
            "predicted_error_rate": pred_err,
            "predicted_accuracy_or_1_minus_err": 1.0 - pred_err,
            "pi90_error_rate": [err_lo, err_hi],
            "implied_global_meff_vs_ref": meff_est,
            "applicability_domain": {
                "status": domain_status,
                "mahalanobis_distance": maha,
                "p95_threshold": p95,
                "p99_threshold": p99,
            },
            "top_structural_attributions": attributions,
            "risk_warnings": risks,
            "extracted_phi": {k: (None if not np.isfinite(v) else round(float(v), 5)) for k, v in feats.items() if k in cols},
        }


def main() -> None:
    ap = argparse.ArgumentParser(description="ICE Prediction Calculator v0.1")
    ap.add_argument("path", help="JSON spec file or directory of JSON specs (--batch)")
    ap.add_argument("--batch", action="store_true")
    ap.add_argument("--level", default="L4", choices=["L0", "L1", "L2", "L3", "L4"])
    ap.add_argument("--model", default=str(DEFAULT_MODEL_PATH))
    args = ap.parse_args()

    calc = ICECalculator(Path(args.model))
    p = Path(args.path)
    if args.batch:
        for fp in sorted(p.glob("*.json")):
            res = calc.predict(json.loads(fp.read_text()), level=args.level)
            print(f"{fp.stem:20s} | lvl={res['level']} | err={res['predicted_error_rate']:.3f} [{res['pi90_error_rate'][0]:.3f},{res['pi90_error_rate'][1]:.3f}] | domain={res['applicability_domain']['status']}")
    else:
        res = calc.predict(json.loads(p.read_text()), level=args.level)
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
