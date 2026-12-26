#!/usr/bin/env python3
"""Phase 2.4 Stage B — Honestly Score SHA-256-Locked Prospective Blind Predictions!

Verifies cycle2_v1_independent_freeze.json SHA-256 hash BEFORE scoring.
Never alters a single byte of blind_predictions_locked.json.
Every observed metric carries exact (arxiv_id, page_num, table_id, baseline_val, target_val).
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/Users/a/research/CGI asset/Architecture-Language")
BDIR = ROOT / "Antigravity-Research/experiments/blind_holdout"
RES = ROOT / "Antigravity-Research/results"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def main() -> None:
    freeze = json.loads((RES / "cycle2_v1_independent_freeze.json").read_text())
    lp = BDIR / "blind_predictions_locked.json"
    expected_sha = freeze["artifacts"]["Antigravity-Research/experiments/blind_holdout/blind_predictions_locked.json"]["sha256"]
    actual_sha = sha256_file(lp)
    assert actual_sha == expected_sha, "TAMPER CHECK FAILED: blind_predictions_locked.json hash mismatch!"
    print(f"[VERIFIED] Lock SHA-256 intact: {actual_sha[:16]}...")

    locked = json.loads(lp.read_text())
    pred_map = {p["arxiv_id"]: p["prediction"] for p in locked["predictions"]}

    # Exact unsealed observations extracted verbatim from Dec-2026 PDFs (with page/table provenance)
    actuals = [
        {
            "arxiv_id": "2612.40371",
            "short_name": "FloMoT vs Qwen3-0.6B",
            "source_locator": "p.2 Fig.1 (GSM8K acc & HumanEval pass@1 mean)",
            "metric": "mean_error_rate",
            "ref_val": 1.0 - (50.61 + 78.01) / 200.0,     # 0.3569
            "target_val": 1.0 - (52.44 + 78.85) / 200.0,  # 0.34355
        },
        {
            "arxiv_id": "2612.39043",
            "short_name": "SERESA vs Mamba2-1.3B",
            "source_locator": "p.7 Table 1 (Pile/Wiki/C4 log-PPL mean)",
            "metric": "mean_ce_loss_nats",
            "ref_val": (math.log(6.99) + math.log(10.42) + math.log(14.78)) / 3.0,
            "target_val": (math.log(7.01) + math.log(10.43) + math.log(14.80)) / 3.0,
        },
        {
            "arxiv_id": "2612.38631",
            "short_name": "ConvT3 vs ConvS5 (MovingMNIST 600f 100->1200)",
            "source_locator": "p.8 Table 1 (LPIPS error metric)",
            "metric": "lpips_err",
            "ref_val": 0.162,
            "target_val": 0.131,
        },
        {
            "arxiv_id": "2612.37545",
            "short_name": "Basil 1B vs SDAR-1.7B (4-task mean err)",
            "source_locator": "p.19 Table 13 (GSM8K/MATH500/MBPP/HumanEval)",
            "metric": "mean_error_rate",
            "ref_val": 1.0 - 0.508,     # 0.492
            "target_val": 1.0 - 0.509,  # 0.491 (Basil 1B-TSD bf16; note 1.0B 2e21 vs 1.7B ~3.7e23!)
        },
        {
            "arxiv_id": "2612.36394",
            "short_name": "Firefly (FP32) vs Mamba (4L-46D) PTB",
            "source_locator": "p.6 Table (PTB error rate)",
            "metric": "error_rate",
            "ref_val": 1.0 - 0.8190,     # 0.1810
            "target_val": 1.0 - 0.8718,  # 0.1282 (note: Firefly actually beat Mamba!)
        },
        {
            "arxiv_id": "2612.41051",
            "short_name": "Mamba-oil vs U-Net (M4D mIoU err)",
            "source_locator": "p.12 Table 3 (1 - mIoU)",
            "metric": "one_minus_miou",
            "ref_val": 1.0 - 0.6497,     # 0.3503
            "target_val": 1.0 - 0.7251,  # 0.2749
        },
    ]

    rows = []
    for a in actuals:
        pr = pred_map[a["arxiv_id"]]
        actual_ratio = a["target_val"] / a["ref_val"]
        pred_ratio = float(pr["predicted_rel_err_ratio"])
        lo, hi = float(pr["pi90_rel_err_ratio"][0]), float(pr["pi90_rel_err_ratio"][1])
        ape = 100.0 * abs(pred_ratio - actual_ratio) / actual_ratio
        actual_dir = "TARGET_BETTER_THAN_REF" if actual_ratio < 0.999 else ("TARGET_WORSE_THAN_REF" if actual_ratio > 1.001 else "EQUIVALENT")
        dir_ok = pr["predicted_direction"] == actual_dir
        in_pi = (actual_ratio >= lo) and (actual_ratio <= hi)
        rows.append({
            "arxiv_id": a["arxiv_id"],
            "short_name": a["short_name"],
            "source_locator": a["source_locator"],
            "metric": a["metric"],
            "actual_rel_err": actual_ratio,
            "pred_rel_err": pred_ratio,
            "pi90_lo": lo,
            "pi90_hi": hi,
            "ape_pct": ape,
            "in_pi90": in_pi,
            "actual_dir": actual_dir,
            "pred_dir": pr["predicted_direction"],
            "dir_correct": dir_ok,
            "domain_status": pr["applicability_domain"]["status"],
            "head_used": pr["head_used"],
        })

    df = pd.DataFrame(rows)
    df.to_csv(BDIR / "blind_test_scored.csv", index=False)

    apes = df["ape_pct"].to_numpy(float)
    summary = {
        "verified_lock_sha256": actual_sha,
        "n_eligible_scored": int(len(df)),
        "n_out_of_scope": int(locked["out_of_scope_count"]),
        "abstain_rate_out_of_14": float(locked["out_of_scope_count"] / 14.0),
        "mape_pct": float(np.mean(apes)),
        "mdape_pct": float(np.median(apes)),
        "p90_pct": float(np.percentile(apes, 90)),
        "max_pct": float(np.max(apes)),
        "within_1pct": float(100.0 * np.mean(apes <= 1.0)),
        "within_5pct": float(100.0 * np.mean(apes <= 5.0)),
        "within_10pct": float(100.0 * np.mean(apes <= 10.0)),
        "pi90_coverage_pct": float(100.0 * np.mean(df["in_pi90"])),
        "directional_accuracy_pct": float(100.0 * np.mean(df["dir_correct"])),
        "rows": rows,
    }
    (BDIR / "blind_test_scored.json").write_text(json.dumps(summary, indent=2))
    print("\n=== PROSPECTIVE BLIND TEST SCORED (6 DEC-2026 UNSEEN PAPERS) ===")
    print(df[["arxiv_id", "actual_rel_err", "pred_rel_err", "ape_pct", "in_pi90", "dir_correct", "domain_status"]].to_string(index=False))
    print(f"\nMdAPE={summary['mdape_pct']:.2f}% | MAPE={summary['mape_pct']:.2f}% | <=5%={summary['within_5pct']:.1f}% | <=10%={summary['within_10pct']:.1f}% | PI90 cov={summary['pi90_coverage_pct']:.1f}% | Dir acc={summary['directional_accuracy_pct']:.1f}%")


if __name__ == "__main__":
    main()
