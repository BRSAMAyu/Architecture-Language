#!/usr/bin/env python3
"""Wave 4 Experiment Matrix Generator (protocol: wave4_v02, lean sparse + drop-resume-on-seal).

Modules:
  W4A (128 micro-runs, <0.3 GB): Working-memory capacity phase-transition curve R_query in {4,8,16,32,64} bits
      - 112 runs: S_mem_k{1,2,4,8} x {11,14,16,27,29,42,43} x worlds 0..3 (n_pairs=2, lr=1e-3, exp_cap=65536)
      -  16 runs: S_mem_v2 (wide_mem: d=192, d_state=64) x {11,16,27,29} x worlds 0..3 (lr=1e-3, exp_cap=65536)
  W4B (27 runs, ~1.2 GB sparse): 3-seed Chinchilla Pareto confirmation (2.00e15 F, 512 MiB unique bytes)
      -  20 runs: {2713,3911} x {11 (base@3e-3, med@1.5e-3), 13 (base@3e-3, med@7e-4), 16 (base@3e-3, med@1.5e-3), 29 (base@3e-3, med@1.5e-3), 45 (base@3e-3, med@1.5e-3)}
      -   1 run : W512-med-13-1709 @ 7e-4 (streaming 512 MiB exact match to complete 3 seeds!)
      -   6 runs: W_Med {45 Modern-TF, 46 Modern-MoE} x 1709 x {3e-4, 1.5e-3, 3e-3}
  W4C (12 runs, ~0.5 GB sparse): Repetition-tax control WN (1/4 unique bytes, 4.00e14 F, 3 seeds, lr=1e-3)
      - {11 LSTM, 13 TF-4H, 16 Mamba-2, 46 Modern-MoE} x 3 seeds
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from plan_v02 import MODELS, SEEDS
from plan_wave3 import WAVE3_MODELS


def _mname(mid: int) -> str:
    return MODELS[mid - 1] if 1 <= mid <= len(MODELS) else WAVE3_MODELS[mid]


def build_wave4_jobs() -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []

    def add(phase: str, task: str, scale: str, model_id: int, seed: int, lr: float, cap_f: int, exp_cap: int, world: int | str = "", tag: str = "") -> None:
        # Unambiguous LR tag (fixes 1.5e-3 -> lr1p5em3 instead of lr2em3!)
        lr_s = f"{lr:.4g}".replace(".", "p").replace("e-0", "em").replace("e-", "em")
        w_tag = f"-w{world}" if world != "" else ""
        sc_tag = f"-{scale}" if scale != "base" else ""
        jid = f"{phase}-{task}{sc_tag}-{model_id:02d}{w_tag}-{seed}-lr{lr_s}{tag}"
        jobs.append({
            "job": jid,
            "phase": phase,
            "device": "GPU",
            "lane_class": "micro" if task.startswith("S_") else "macro",
            "task": task,
            "scale": scale,
            "model_id": model_id,
            "model": _mname(model_id),
            "seed": seed,
            "world": world,
            "lr": f"{lr:.6g}",
            "cap_F": cap_f,
            "exposure_cap": exp_cap,
            "batch_size": "",
            "timing_key": f"{task}-{scale}-{model_id:02d}",
            "unique_train": "",
        })

    # W4A (128 micro-runs)
    for k in (1, 2, 4, 8):
        task = f"S_mem_k{k}"
        for m in (11, 14, 16, 27, 29, 42, 43):
            for w in range(4):
                add("W4A", task, "base", m, 29000 + k * 100 + w // 2, 1e-3, 40_000_000_000_000, 65_536, world=w)
    for m in (11, 16, 27, 29):
        for w in range(4):
            add("W4A", "S_mem_v2", "wide_mem", m, 19401 + w // 2, 1e-3, 120_000_000_000_000, 65_536, world=w, tag="-wm")

    # W4B (27 runs): 3-seed Chinchilla Pareto confirmation + W_Med 45/46 LR sweep
    chinch_pairs = [
        (11, "base", 3e-3), (11, "med", 1.5e-3),
        (13, "base", 3e-3), (13, "med", 7e-4),
        (16, "base", 3e-3), (16, "med", 1.5e-3),
        (29, "base", 3e-3), (29, "med", 1.5e-3),
        (45, "base", 3e-3), (45, "med", 1.5e-3),
    ]
    for s in (2713, 3911):
        for m, sc, lr in chinch_pairs:
            add("W4B", "W512", sc, m, s, lr, 2_000_000_000_000_000, 536_870_912, tag="-chinch")
    add("W4B", "W512", "med", 13, 1709, 7e-4, 2_000_000_000_000_000, 536_870_912, tag="-chinch")
    for m in (45, 46):
        for lr in (3e-4, 1.5e-3, 3e-3):
            add("W4B", "W_Med", "med", m, 1709, lr, 2_000_000_000_000_000, 536_870_912)

    # W4C (12 runs): WN 1/4-data repetition tax
    for m in (11, 13, 16, 46):
        for s in SEEDS:
            add("W4C", "WN", "base", m, s, 1e-3, 400_000_000_000_000, 33_554_432)

    assert len({r["job"] for r in jobs}) == len(jobs)
    cnt = Counter(r["phase"] for r in jobs)
    assert dict(cnt) == {"W4A": 128, "W4B": 27, "W4C": 12}, f"Unexpected counts: {dict(cnt)}"
    return jobs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--out", type=Path, default=HERE / "matrix_wave4.csv")
    args = ap.parse_args()
    jobs = build_wave4_jobs()
    cnt = Counter(r["phase"] for r in jobs)
    print(f"[WAVE 4 PLAN] Total jobs={len(jobs)}")
    for p in ("W4A", "W4B", "W4C"):
        cap_sum = sum(int(r["cap_F"]) for r in jobs if r["phase"] == p)
        print(f"  {p}: {cnt[p]:3d} jobs  cap_F_sum={cap_sum:.3e}")
    if args.write:
        keys = list(dict.fromkeys(k for r in jobs for k in r))
        with args.out.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(jobs)
        print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
