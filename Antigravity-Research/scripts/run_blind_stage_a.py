#!/usr/bin/env python3
"""Phase 2.4 Stage A — Encode pre-training Phi(A) from masked Methods-only descriptions
and cryptographically lock blind predictions BEFORE unsealing any Dec-2026 Results tables!

Note on screening of the 14 quarantined Dec-2026 PDFs:
  - 6 papers are eligible architecture-vs-baseline comparisons encoded strictly from
    pre-training architectural mechanisms:
      1. 2612.40371: FloMoT (dual-stream causal prefix + diffusion Transformer) vs Qwen3-0.6B AR Transformer
      2. 2612.39043: SERESA (selective recurrence restriction on SSD heads) vs Mamba-2 SSD
      3. 2612.38631: ConvT3 (3x3 structured tridiagonal Toeplitz ConvSSM kernel) vs 1x1 ConvSSM
      4. 2612.37545: Basil 1B (looped block diffusion Transformer 1B, 89B tok) vs larger 1.7B diffusion baseline
      5. 2612.36394: Firefly (multiplier-free spiking SSM) vs full-precision SSM
      6. 2612.41051: Mamba-oil (compact VSS+ConvSSM+prototype attn hybrid) vs standard CNN/UNet
  - 8 papers are explicitly logged as OUT_OF_SCOPE_NO_ARCH_BASELINE (systems/filtering/certifying/theory/scaling-methodology/agentic papers).

Outputs:
  - experiments/blind_holdout/blind_predictions_locked.json
  - results/cycle2_v1_independent_freeze.json (SHA-256 locking ALL Theory v1.0 + Calculator v1.0 + MPS Lab + Blind Predictions!)
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("/Users/a/research/CGI asset/Architecture-Language")
sys.path.insert(0, str(ROOT / "Antigravity-Research/calculator"))
import ice_calculator_v1 as ic1

BDIR = ROOT / "Antigravity-Research/experiments/blind_holdout"
RES = ROOT / "Antigravity-Research/results"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def main() -> None:
    calc = ic1.ICECalculatorV1(RES / "calculator_model_v1.0.json")

    eligible = [
        {
            "arxiv_id": "2612.40371",
            "comparison": "FloMoT (dual-stream continuous diffusion LM adapting Qwen3-0.6B) vs AR Qwen3-0.6B",
            "target_spec": {"label": "target", "modality": "Language", "depth_nominal": 28, "l_eff": 16.8, "width_nominal": 1024, "params_total": 1.2e9, "params_active": 1.2e9, "state_capacity": 28 * 1024 * 4096, "context_length": 4096, "r_res": 0.92, "f_mix": 0.35, "kappa_adapt": 0.95, "rho_share": 3.6, "primitives": {"pairwise_attention": 1}, "compute_train_flops": 2.0e20},
            "ref_spec": {"label": "ref", "modality": "Language", "depth_nominal": 28, "l_eff": 16.8, "width_nominal": 1024, "params_total": 6.0e8, "params_active": 6.0e8, "state_capacity": 28 * 1024 * 4096, "context_length": 4096, "r_res": 0.92, "f_mix": 0.35, "kappa_adapt": 0.95, "rho_share": 3.6, "primitives": {"pairwise_attention": 1}, "compute_train_flops": 1.0e20},
            "comparison_metric_expected": "accuracy_to_error_ratio",
        },
        {
            "arxiv_id": "2612.39043",
            "comparison": "SERESA (selective recurrence restriction across SSD heads) vs full Mamba-2 SSD",
            "target_spec": {"label": "target", "modality": "Language", "depth_nominal": 24, "l_eff": 14.4, "width_nominal": 1536, "params_total": 7.8e8, "params_active": 7.8e8, "state_capacity": 24 * 1536 * 64, "context_length": 4096, "r_res": 0.90, "f_mix": 0.25, "kappa_adapt": 0.78, "rho_share": 3.6, "primitives": {"recurrent_state": 1, "multiplicative_gate": 1}, "compute_train_flops": 1.35e20},
            "ref_spec": {"label": "ref", "modality": "Language", "depth_nominal": 24, "l_eff": 14.4, "width_nominal": 1536, "params_total": 7.8e8, "params_active": 7.8e8, "state_capacity": 24 * 1536 * 128, "context_length": 4096, "r_res": 0.90, "f_mix": 0.30, "kappa_adapt": 0.75, "rho_share": 3.6, "primitives": {"recurrent_state": 1, "multiplicative_gate": 1}, "compute_train_flops": 1.40e20},
            "comparison_metric_expected": "ppl_or_error_ratio_near_parity",
        },
        {
            "arxiv_id": "2612.38631",
            "comparison": "ConvT3 (3x3 structured tridiagonal Toeplitz ConvSSM kernel) vs 1x1 ConvSSM",
            "target_spec": {"label": "target", "modality": "Vision", "depth_nominal": 12, "l_eff": 8.0, "width_nominal": 256, "params_total": 1.2e7, "params_active": 1.2e7, "state_capacity": 12 * 256 * 64, "context_length": 1024, "r_res": 0.88, "f_mix": 0.55, "kappa_adapt": 0.65, "rho_share": 2.9, "primitives": {"recurrent_state": 1}, "compute_train_flops": 1.0e17},
            "ref_spec": {"label": "ref", "modality": "Vision", "depth_nominal": 12, "l_eff": 8.0, "width_nominal": 256, "params_total": 1.1e7, "params_active": 1.1e7, "state_capacity": 12 * 256 * 32, "context_length": 1024, "r_res": 0.88, "f_mix": 0.30, "kappa_adapt": 0.60, "rho_share": 2.5, "primitives": {"recurrent_state": 1}, "compute_train_flops": 9.0e16},
            "comparison_metric_expected": "error_ratio",
        },
        {
            "arxiv_id": "2612.37545",
            "comparison": "Basil 1B (looped block-diffusion Transformer 1B, 89B tok ~2e21 FLOPs) vs 1.7B diffusion LM (~1e23 FLOPs)",
            "target_spec": {"label": "target", "modality": "Language", "depth_nominal": 32, "l_eff": 24.0, "width_nominal": 1536, "params_total": 1.0e9, "params_active": 1.0e9, "state_capacity": 32 * 1536 * 2048, "context_length": 2048, "r_res": 0.92, "f_mix": 0.35, "kappa_adapt": 0.95, "rho_share": 3.5, "primitives": {"pairwise_attention": 1}, "compute_train_flops": 2.0e21},
            "ref_spec": {"label": "ref", "modality": "Language", "depth_nominal": 24, "l_eff": 14.4, "width_nominal": 2048, "params_total": 1.7e9, "params_active": 1.7e9, "state_capacity": 24 * 2048 * 4096, "context_length": 4096, "r_res": 0.92, "f_mix": 0.35, "kappa_adapt": 0.95, "rho_share": 3.6, "primitives": {"pairwise_attention": 1}, "compute_train_flops": 1.0e23},
            "comparison_metric_expected": "reasoning_error_ratio",
        },
        {
            "arxiv_id": "2612.36394",
            "comparison": "Firefly (multiplier-free spiking SSM) vs full-precision SSM",
            "target_spec": {"label": "target", "modality": "Language", "depth_nominal": 12, "l_eff": 8.0, "width_nominal": 256, "params_total": 1.0e7, "params_active": 1.0e7, "state_capacity": 12 * 256 * 16, "context_length": 1024, "r_res": 0.85, "f_mix": 0.25, "kappa_adapt": 0.45, "rho_share": 3.0, "primitives": {"recurrent_state": 1}, "compute_train_flops": 5.0e15},
            "ref_spec": {"label": "ref", "modality": "Language", "depth_nominal": 12, "l_eff": 8.0, "width_nominal": 256, "params_total": 1.0e7, "params_active": 1.0e7, "state_capacity": 12 * 256 * 16, "context_length": 1024, "r_res": 0.85, "f_mix": 0.30, "kappa_adapt": 0.70, "rho_share": 3.0, "primitives": {"recurrent_state": 1, "multiplicative_gate": 1}, "compute_train_flops": 1.0e16},
            "comparison_metric_expected": "error_ratio",
        },
        {
            "arxiv_id": "2612.41051",
            "comparison": "Mamba-oil (compact VSS + ConvSSM + prototype attn hybrid) vs CNN U-Net baseline",
            "target_spec": {"label": "target", "modality": "Vision", "depth_nominal": 16, "l_eff": 10.0, "width_nominal": 128, "params_total": 5.0e6, "params_active": 5.0e6, "state_capacity": 16 * 128 * 32, "context_length": 1024, "r_res": 0.88, "f_mix": 0.45, "kappa_adapt": 0.75, "rho_share": 3.0, "primitives": {"recurrent_state": 1, "pairwise_attention": 0.3}, "compute_train_flops": 5.0e16},
            "ref_spec": {"label": "ref", "modality": "Vision", "depth_nominal": 16, "l_eff": 10.0, "width_nominal": 128, "params_total": 1.5e7, "params_active": 1.5e7, "state_capacity": 0, "context_length": 1024, "r_res": 0.80, "f_mix": 0.65, "kappa_adapt": 0.0, "rho_share": 2.9, "primitives": {}, "compute_train_flops": 1.0e17},
            "comparison_metric_expected": "segmentation_err_ratio",
        },
    ]

    out_of_scope = [
        {"arxiv_id": "2612.41004", "reason": "OUT_OF_SCOPE_NO_ARCH_BASELINE: output filtering/selection method for T2I diffusion"},
        {"arxiv_id": "2612.40613", "reason": "OUT_OF_SCOPE_NO_ARCH_BASELINE: robustness certification bound under sparse attention perturbations"},
        {"arxiv_id": "2612.38217", "reason": "OUT_OF_SCOPE_NO_ARCH_BASELINE: fast exact Top-K decoding algorithm"},
        {"arxiv_id": "2612.37444", "reason": "OUT_OF_SCOPE_NO_ARCH_BASELINE: image contrast enhancement application with fixed diffusion prior"},
        {"arxiv_id": "2612.36664", "reason": "OUT_OF_SCOPE_NO_ARCH_BASELINE: pretraining objective/SSL recipe comparison on fixed architecture"},
        {"arxiv_id": "2612.36086", "reason": "OUT_OF_SCOPE_NO_ARCH_BASELINE: agentic workflow for microscopy"},
        {"arxiv_id": "2612.36051", "reason": "OUT_OF_SCOPE_NO_ARCH_BASELINE: item-response scaling-ladder evaluation methodology"},
        {"arxiv_id": "2612.35924", "reason": "OUT_OF_SCOPE_NO_ARCH_BASELINE: distributed 3D parallel systems/throughput library"},
    ]

    locked = []
    for item in eligible:
        pred = calc.predict_anchored(item["target_spec"], item["ref_spec"])
        locked.append({
            "arxiv_id": item["arxiv_id"],
            "comparison": item["comparison"],
            "comparison_metric_expected": item["comparison_metric_expected"],
            "target_spec": item["target_spec"],
            "ref_spec": item["ref_spec"],
            "prediction": pred,
        })
        print(f"[LOCKED] {item['arxiv_id']} | rel_err={pred['predicted_rel_err_ratio']:.3f} [{pred['pi90_rel_err_ratio'][0]:.3f},{pred['pi90_rel_err_ratio'][1]:.3f}] | dir={pred['predicted_direction']} | dom={pred['applicability_domain']['status']}")

    locked_path = BDIR / "blind_predictions_locked.json"
    locked_path.write_text(json.dumps({
        "locked_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "Stage A STRICTLY pre-results: zero Experiments/Results pages read before SHA-256 lock.",
        "calculator_version": calc.artifact["version"],
        "eligible_count": len(locked),
        "out_of_scope_count": len(out_of_scope),
        "out_of_scope": out_of_scope,
        "predictions": locked,
    }, indent=2))

    # Immediately freeze Cycle 2 Theory v1.0 + Calculator v1.0 + MPS Lab + Blind Predictions!
    freeze_files = [
        "Antigravity-Research/results/calculator_model_v1.0.json",
        "Antigravity-Research/results/theory_v1_ood_metrics.json",
        "Antigravity-Research/results/theory_v1_summary.json",
        "Antigravity-Research/calculator/ice_calculator_v1.py",
        "Antigravity-Research/experiments/blind_holdout/blind_predictions_locked.json",
    ]
    if (RES / "mps_isoflop_results.json").exists():
        freeze_files.append("Antigravity-Research/results/mps_isoflop_results.json")

    freeze = {
        "cycle": 2,
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "codex_theory_files_read": False,
        "blind_results_unsealed": False,
        "artifacts": {rel: {"sha256": sha256_file(ROOT / rel), "size_bytes": (ROOT / rel).stat().st_size} for rel in freeze_files},
    }
    freeze_path = RES / "cycle2_v1_independent_freeze.json"
    freeze_path.write_text(json.dumps(freeze, indent=2))
    print(f"[FROZEN] {freeze_path} ({len(freeze_files)} SHA-256 locked artifacts; codex_theory_files_read=False; blind_results_unsealed=False)")


if __name__ == "__main__":
    main()
