#!/usr/bin/env python3
"""Wave 2 Experiment Matrix Generator (separate protocol: wave2_v02).

Strictly separates post-audit follow-up runs from the frozen Primary 180 matrix (`server_8h_v02`).
Sub-phases:
  W2A    : Multi-seed LR fairness closure (22 runs: V/W512 11,13 x {2713,3911} x {3e-4,3e-3}
           + W512 {27,29,41} x 1709 x {3e-4,3e-3}).
  W2A_X  : Extra frontier LR fairness (4 runs: W512 {17,14} x 1709 x {3e-4,3e-3}).
  W2B    : Non-overfitting synthetic worlds v2 (72 micro-runs: S_loc_v2, S_het_v2, S_mix_tau05
           [n_train=4096, 4 ep max, lr=1e-3] + S_mem_v2 [n_train=16384, 2 ep streaming, lr=1e-3]).
           MUST pass CPU/GPU L < L_0 smoke test before launch!
  W2C_1  : Single-variable Transformer mechanism ablations on W512 (18 runs: 20..25 x 3 seeds).
  W2C_2  : Vision paradigm expansion on V (12 runs: 31..34 x 3 seeds).
  W2C_3  : Repetition-tax control WN (12 runs: 11,13,17,18 x 3 seeds, 1/4 unique bytes).
  W2C_4  : Extended seeds C7 on V/W512 anchors (16 runs: 6..9 on V, 10..13 on W512 x {5101,6211}).
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path
from typing import Any

import sys
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from plan_v02 import CAPS, EXTRA_SEEDS, MODELS, SEEDS

WAVE2_CAPS: dict[str, tuple[int, int]] = {
    **CAPS,
    "S_loc_v2":    (5_000_000_000_000,  16_384),  # 4 ep * 4096 (non-overfitting regime)
    "S_het_v2":    (5_000_000_000_000,  16_384),  # 4 ep * 4096
    "S_mix_tau05": (5_000_000_000_000,  16_384),  # 4 ep * 4096 (50/50 loc+het exact Bayes)
    "S_mem_v2":    (40_000_000_000_000, 65_536),  # 2 ep * 32768 (online streaming, full separation)
}

MICRO_V2 = {"O", "S_loc", "S_het", "S_mem", "S_loc_v2", "S_het_v2", "S_mix_tau05", "S_mem_v2"}


def build_wave2_jobs() -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []

    def add_gpu(phase: str, task: str, model_id: int, seed: int, world: int | str = "", lr: float = 1e-3, tag: str = "") -> None:
        cap_f, exp_cap = WAVE2_CAPS[task]
        scale = "med" if task == "W_Med" else "base"
        lane_class = "micro" if task in MICRO_V2 else "macro"
        lr_tag = f"-lr{lr:.0e}".replace("e-0", "em") if lr != 1e-3 else ""
        w_tag = f"-w{world}" if world != "" else ""
        jid = f"{phase}-{task}-{model_id:02d}{w_tag}-{seed}{lr_tag}{tag}"
        jobs.append({
            "job": jid,
            "phase": phase,
            "device": "GPU",
            "lane_class": lane_class,
            "task": task,
            "scale": scale,
            "model_id": model_id,
            "model": MODELS[model_id - 1],
            "seed": seed,
            "world": world,
            "lr": f"{lr:.6g}",
            "cap_F": cap_f,
            "exposure_cap": exp_cap,
            "timing_key": f"{task}-{model_id:02d}",
            "unique_train": "",
        })

    # W2A: Complete 3-seed x 3-LR grid for 11 LSTM vs 13 TF-4H on V & W512 (16 runs)
    #      + Frontier LR sensitivity on W512 for 27/29/41 (6 runs) -> 22 runs
    for task in ("V", "W512"):
        for m in (11, 13):
            for s in (2713, 3911):
                for lr in (3e-4, 3e-3):
                    add_gpu("W2A", task, m, s, lr=lr)
    for m in (27, 29, 41):
        for lr in (3e-4, 3e-3):
            add_gpu("W2A", "W512", m, 1709, lr=lr)

    # W2A_X: Extra LR sensitivity on W512 for MoE (17) & TCN (14) (4 runs)
    for m in (14, 17):
        for lr in (3e-4, 3e-3):
            add_gpu("W2A_X", "W512", m, 1709, lr=lr)

    # W2A_HI: Upper-bound LR closure (1e-2, symmetric log step) on W512 (6 runs)
    for m in (11, 13, 16, 27, 29, 41):
        add_gpu("W2A_HI", "W512", m, 1709, lr=1e-2)

    # W2B: Non-overfitting synthetic worlds v2 (48 + 24 = 72 micro-runs)
    for task in ("S_loc_v2", "S_het_v2", "S_mix_tau05"):
        base_seed = {"S_loc_v2": 19101, "S_het_v2": 19201, "S_mix_tau05": 19301}[task]
        for m in (5, 6, 8, 13):
            for w in range(4):
                add_gpu("W2B", task, m, base_seed + w // 2, world=w, lr=1e-3)
    for m in (14, 11, 16, 27, 29, 13):
        for w in range(4):
            add_gpu("W2B", "S_mem_v2", m, 19401 + w // 2, world=w, lr=1e-3)

    # W2C_1: Single-variable Transformer ablations on W512 (18 runs)
    for m in (20, 21, 22, 23, 24, 25):
        for s in SEEDS:
            add_gpu("W2C_1", "W512", m, s, lr=1e-3)

    # W2C_2: Vision paradigm expansion on V (12 runs)
    for m in (31, 32, 33, 34):
        for s in SEEDS:
            add_gpu("W2C_2", "V", m, s, lr=1e-3)

    # W2C_3: 1/4-data repetition control WN (12 runs)
    for m in (11, 13, 17, 18):
        for s in SEEDS:
            add_gpu("W2C_3", "WN", m, s, lr=1e-3)

    # W2C_4: Extra anchor seeds on V & W512 (16 runs)
    for m in (6, 7, 8, 9):
        for s in EXTRA_SEEDS:
            add_gpu("W2C_4", "V", m, s, lr=1e-3)
    for m in (10, 11, 12, 13):
        for s in EXTRA_SEEDS:
            add_gpu("W2C_4", "W512", m, s, lr=1e-3)

    assert len({r["job"] for r in jobs}) == len(jobs)
    return jobs


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--out", type=Path, default=HERE / "matrix_wave2.csv")
    args = ap.parse_args()
    jobs = build_wave2_jobs()
    cnt = Counter(r["phase"] for r in jobs)
    print(f"[WAVE 2 PLAN] Total jobs={len(jobs)}")
    for p, n in sorted(cnt.items()):
        cap_sum = sum(int(r["cap_F"]) for r in jobs if r["phase"] == p)
        print(f"  {p:6s}: {n:3d} jobs  cap_F_sum={cap_sum:.3e}")
    if args.write:
        write_csv(args.out, jobs)
        print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
