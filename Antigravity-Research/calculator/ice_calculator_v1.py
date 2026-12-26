#!/usr/bin/env python3
"""Universal Intelligence Compute Efficiency (ICE) Prediction Calculator v1.0.

Implements Theory v1.0: the 5-Term Reference-Anchored Physical Architecture Law
  ln(Q(A,T) / Q(A_ref,T)) = w1 * Δln EBW + w2 * Δκ_adapt + w3 * Δln(γ_mem + 0.05)
                          + w4 * Δlog10(1/s_act) + w5 * Δlog10(C) + w6 * ΔA_align

Exact physical identity guarantee: predict_anchored(A, A) == 1.000000.

Supports:
  - Mode A (Recommended): predict_anchored(spec_target, spec_ref, ref_metric=None)
  - Mode B (Standalone):  predict_standalone(spec_target) using modality-conditioned baseline
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path("/Users/a/research/CGI asset/Architecture-Language")
DEFAULT_MODEL_V1 = ROOT / "Antigravity-Research/results/calculator_model_v1.0.json"

FORBIDDEN_TOKENS = ("err", "acc", "loss", "ppl", "fid", "wer", "score", "target", "year", "author", "model_name")


def extract_physical_phi(spec: dict[str, Any]) -> dict[str, float]:
    """Extract clean pre-training physical coordinates from an architecture spec JSON."""
    depth_nom = max(float(spec.get("depth_nominal", 1.0)), 1.0)
    l_eff = max(float(spec.get("l_eff", depth_nom)), 0.1)
    width = max(float(spec.get("width_nominal", 64.0)), 1.0)
    p_tot = max(float(spec.get("params_total", 1e6)), 1.0)
    p_act = max(float(spec.get("params_active", p_tot)), 1.0)
    state = max(float(spec.get("state_capacity", 0.0)), 0.0)
    ctx = max(float(spec.get("context_length", 1.0)), 1.0)
    r_res = float(np.clip(spec.get("r_res", 0.0), 0.0, 1.0))
    f_mix = float(np.clip(spec.get("f_mix", 0.4), 0.0, 1.0))
    kappa = float(np.clip(spec.get("kappa_adapt", 0.0), 0.0, 1.0))
    rho_share = float(spec.get("rho_share", 0.0))
    prim = spec.get("primitives", {})
    mod = str(spec.get("modality", "Language")).lower()
    c_tr = spec.get("compute_train_flops")
    log_c = math.log10(max(float(c_tr), 1.0)) if (c_tr is not None and float(c_tr) > 0) else math.log10(p_act)

    is_spatial = 1.0 if mod in ("vision", "diffusion", "graph", "multimodal") else 0.0
    is_tab = 1.0 if mod == "tabular" else 0.0
    is_seq_mm = 1.0 if mod in ("language", "multimodal", "diffusion", "audio") else 0.0

    gamma_mem = float(np.clip(math.log1p(state) / max(math.log1p(ctx * width), 1.0), 0.0, 1.5))
    s_act = float(np.clip(p_act / p_tot, 1e-4, 1.0))
    return {
        "l_eff": l_eff,
        "r_res": r_res,
        "f_mix": f_mix,
        "alpha_aspect": math.log(width / max(l_eff, 1.0)),
        "kappa_adapt": kappa,
        "gamma_mem": gamma_mem,
        "log_s_act": math.log10(s_act),
        "log_compute": log_c,
        "align_share_spatial": rho_share * is_spatial,
        "align_partition_tabular": float(prim.get("additive_partition", 0.0)) * is_tab,
        "align_attn_seq_or_mm": float(prim.get("pairwise_attention", 0.0)) * is_seq_mm,
        "params_total": p_tot,
        "params_active": p_act,
    }


def ln_ebw(phi: dict[str, float], ebw_params: list[float]) -> float:
    lam_g, beta_L, lam_a, alpha_star = ebw_params
    f_comp = float(np.clip(phi["f_mix"], 0.05, 1.0))
    r = float(np.clip(phi["r_res"], 0.0, 1.0))
    L = max(phi["l_eff"], 0.0)
    cap = math.log(0.05 + f_comp * (1.0 - r * r))
    grad = -lam_g * L * (1.0 - r)
    depth = beta_L * math.log1p(L)
    aspect = -lam_a * (float(np.clip(phi["alpha_aspect"] - alpha_star, -6.0, 6.0)) ** 2)
    return cap + grad + depth + aspect


class ICECalculatorV1:
    def __init__(self, model_path: Path = DEFAULT_MODEL_V1):
        self.artifact = json.loads(Path(model_path).read_text())

    def _select_head(self, modality: str, regime_hint: str | None = None) -> tuple[str, dict[str, Any]]:
        heads = self.artifact.get("regime_heads", {})
        if regime_hint and regime_hint in heads and heads[regime_hint]:
            return regime_hint, heads[regime_hint]
        # Case-insensitive match
        for k, v in heads.items():
            if k.lower() == modality.lower() and v:
                return k, v
        return "global_anchored_head", self.artifact["global_anchored_head"]

    def predict_anchored(
        self,
        spec_target: dict[str, Any],
        spec_ref: dict[str, Any],
        ref_error_rate: float | None = None,
        use_regime_head: bool = True,
        regime_hint: str | None = None,
    ) -> dict[str, Any]:
        phi_t = extract_physical_phi(spec_target)
        phi_r = extract_physical_phi(spec_ref)
        mod = str(spec_target.get("modality", "Language"))
        head_name, head = self._select_head(mod, regime_hint) if use_regime_head else ("global_anchored_head", self.artifact["global_anchored_head"])
        ebw_p = head["ebw_params"]
        w = head["weights"]
        names = self.artifact["feature_names"]
        for n in names:
            for bad in FORBIDDEN_TOKENS:
                assert bad not in n.lower(), f"Leakage violation: {n}"

        dx = {
            "d_ln_EBW": ln_ebw(phi_t, ebw_p) - ln_ebw(phi_r, ebw_p),
            "d_kappa_adapt": phi_t["kappa_adapt"] - phi_r["kappa_adapt"],
            "d_ln_gamma_mem": math.log(phi_t["gamma_mem"] + 0.05) - math.log(phi_r["gamma_mem"] + 0.05),
            "d_log10_sparsity": (-phi_t["log_s_act"]) - (-phi_r["log_s_act"]),
            "d_log10_compute": float(np.clip(phi_t["log_compute"] - phi_r["log_compute"], -6.0, 6.0)),
            "d_inductive_align": (
                (phi_t["align_share_spatial"] - phi_r["align_share_spatial"])
                + (phi_t["align_partition_tabular"] - phi_r["align_partition_tabular"])
                + (phi_t["align_attn_seq_or_mm"] - phi_r["align_attn_seq_or_mm"])
            ),
        }
        contribs = {k: float(dx[k] * w[k]) for k in names}
        d_ln_q = float(np.clip(sum(contribs.values()), -4.0, 4.0))
        rel_err = float(math.exp(d_ln_q))
        q90 = float(head["q90_log"])
        rel_lo, rel_hi = float(math.exp(d_ln_q - q90)), float(math.exp(d_ln_q + q90))

        # Local compute multiplier estimate M_eff = (err/err_ref)^(1/gamma_mod)
        gamma_mod = float(self.artifact["modality_scaling_slopes"].get(mod, -0.10))
        implied_meff = float(np.clip(rel_err ** (1.0 / gamma_mod), 1e-4, 1e4))

        # Mahalanobis applicability domain check on global covariance
        gh = self.artifact["global_anchored_head"]
        x_vec = np.array([dx[k] for k in names], dtype=float)
        cov_inv = np.array(gh["cov_inv"], dtype=float)
        maha = float(math.sqrt(max(0.0, float(x_vec @ cov_inv @ x_vec))))
        status = "IN_DOMAIN" if maha <= gh["mahalanobis_p95"] else ("EXTRAPOLATION_MODERATE" if maha <= gh["mahalanobis_p99"] else "OUT_OF_DOMAIN_HIGH_RISK")

        if abs(d_ln_q) < 1e-4:
            direction = "EQUIVALENT"
        elif d_ln_q < 0:
            direction = "TARGET_BETTER_THAN_REF"
        else:
            direction = "TARGET_WORSE_THAN_REF"

        risks = []
        if status != "IN_DOMAIN":
            risks.append(f"Delta-Phi Mahalanobis distance {maha:.2f} exceeds p95={gh['mahalanobis_p95']:.2f}.")
        if str(spec_target.get("modality", "")).lower() != str(spec_ref.get("modality", "")).lower():
            risks.append("Cross-modality reference pair: inductive-bias differences carry higher uncertainty.")
        if abs(dx["d_log10_compute"]) > 1.5:
            risks.append(f"Large compute gap ({dx['d_log10_compute']:+.2f} decades): linear slope extrapolation risk.")
        if mod in ("Diffusion", "Audio", "RL"):
            risks.append(f"Limited Cycle 2 training support for modality '{mod}'; treat as directional.")

        pred_abs = float(np.clip(ref_error_rate * rel_err, 1e-4, 0.999)) if ref_error_rate is not None else None
        return {
            "calculator_version": self.artifact["version"],
            "mode": "reference_anchored",
            "head_used": head_name,
            "target_label_ignored": spec_target.get("label", "target"),
            "ref_label_ignored": spec_ref.get("label", "reference"),
            "predicted_rel_err_ratio": rel_err,
            "pi90_rel_err_ratio": [rel_lo, rel_hi],
            "predicted_direction": direction,
            "predicted_abs_error_if_ref_given": pred_abs,
            "implied_local_meff_vs_ref": implied_meff,
            "applicability_domain": {"status": status, "mahalanobis": maha, "p95": gh["mahalanobis_p95"], "p99": gh["mahalanobis_p99"]},
            "five_term_deltas": dx,
            "five_term_log_err_contributions": contribs,
            "risk_warnings": risks,
        }

    def predict_standalone(self, spec_target: dict[str, Any]) -> dict[str, Any]:
        """Modality-conditioned standalone estimate (fixes Cycle 1 pooled 0.995 bug)."""
        mod = str(spec_target.get("modality", "Vision"))
        mb = self.artifact["modality_baselines"].get(mod, {"median_raw_err": 0.30, "p10_raw_err": 0.10, "p90_raw_err": 0.60})
        # Use a canonical mid-scale spec for the same modality as internal anchor
        canonical_refs = {
            "Language": {"modality": "Language", "depth_nominal": 24, "l_eff": 14.4, "width_nominal": 1536, "params_total": 760e6, "params_active": 760e6, "state_capacity": 3e8, "context_length": 4096, "r_res": 0.92, "f_mix": 0.35, "kappa_adapt": 0.95, "rho_share": 3.6, "primitives": {"pairwise_attention": 1}, "compute_train_flops": 1.37e20},
            "Vision": {"modality": "Vision", "depth_nominal": 50, "l_eff": 25, "width_nominal": 256, "params_total": 2.55e7, "params_active": 2.55e7, "state_capacity": 0, "context_length": 50176, "r_res": 0.85, "f_mix": 0.65, "kappa_adapt": 0.0, "rho_share": 2.9, "primitives": {}, "compute_train_flops": 3.15e18},
            "Tabular": {"modality": "Tabular", "depth_nominal": 1, "l_eff": 1, "width_nominal": 32, "params_total": 64, "params_active": 64, "state_capacity": 0, "context_length": 32, "r_res": 0.0, "f_mix": 0.2, "kappa_adapt": 0.0, "rho_share": 0.0, "primitives": {}, "compute_train_flops": 3.8e6},
            "Graph": {"modality": "Graph", "depth_nominal": 4, "l_eff": 4, "width_nominal": 128, "params_total": 1e5, "params_active": 1e5, "state_capacity": 0, "context_length": 1000, "r_res": 0.0, "f_mix": 0.5, "kappa_adapt": 0.0, "rho_share": 2.5, "primitives": {}, "compute_train_flops": 2e10},
        }
        ref_spec = canonical_refs.get(mod, canonical_refs["Vision"])
        res = self.predict_anchored(spec_target, ref_spec, ref_error_rate=mb["median_raw_err"])
        res["mode"] = "modality_conditioned_standalone"
        res["risk_warnings"].append("Standalone mode substitutes modality-median baseline error; supply a concrete baseline ref_error_rate for sharper prediction.")
        return res


def main() -> None:
    ap = argparse.ArgumentParser(description="ICE Prediction Calculator v1.0")
    ap.add_argument("--target", required=True)
    ap.add_argument("--ref", default=None)
    ap.add_argument("--ref-err", type=float, default=None)
    ap.add_argument("--model", default=str(DEFAULT_MODEL_V1))
    args = ap.parse_args()

    calc = ICECalculatorV1(Path(args.model))
    t_spec = json.loads(Path(args.target).read_text())
    if args.ref:
        r_spec = json.loads(Path(args.ref).read_text())
        out = calc.predict_anchored(t_spec, r_spec, ref_error_rate=args.ref_err)
    else:
        out = calc.predict_standalone(t_spec)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
