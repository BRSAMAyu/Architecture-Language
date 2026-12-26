#!/usr/bin/env python3
"""Wave 5 Experiment Matrix Generator (protocol: wave5_v02, lean sparse + drop-resume-on-seal).

Modules:
  W5A (164 micro-runs, <0.3 GB): True zero-shortcut bijective KV binding (BoV* == log2(K) exact!)
      + SlowDecay init ablation (16/27/29/42 vs 47/48/49/50 vs 1L TF 43 control).
      - 144 runs: S_mem_bij{4,8,16} x {11,13,44,43,16,47,27,48,29,49,42,50} x worlds 0..3
                  (n_pairs=2, lr=3e-3, cap_F=1.5e14, exposure_cap=262_144, bs=64)
      -  20 runs: lr=1e-3 sensitivity on S_mem_bij{4,8} x {13,44,47,48,49} x worlds 0..1
                  (cap_F=1.5e14, exposure_cap=262_144, bs=64)
  W5B (15 runs, <0.4 GB): SlowDecay real-language control
      -   9 runs: W512 (4.00e14 F, lr=3e-3, 3 seeds 1709/2713/3911, exp=33_554_432) x {47,48,49}
      -   3 runs: W512 (4.00e14 F, lr=1e-3, seed 1709, exp=33_554_432) x {47,48,49}
      -   3 runs: W2048 (4.00e14 F, lr=3e-3, seed 1709, exp=67_108_864, bs=8) x {47,48,49}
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

EXTRA_MODELS = {
    42: "Attn-SSM-Rev",
    43: "TF-1L-4H",
    44: "TF-2L-RoPE",
    45: "Modern-TF",
    46: "Modern-MoE",
    47: "Mamba-2-SD",
    48: "GDN-SD",
    49: "SSM-Attn-SD",
    50: "Attn-SSM-Rev-SD",
}


def _mname(mid: int) -> str:
    return MODELS[mid - 1] if 1 <= mid <= len(MODELS) else EXTRA_MODELS[mid]


def build_wave5_jobs() -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []

    def add(phase: str, task: str, scale: str, model_id: int, seed: int, lr: float, cap_f: int, exp_cap: int, world: int | str = "", bs: int | str = "", tag: str = "") -> None:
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
            "batch_size": bs,
            "timing_key": f"{task}-{scale}-{model_id:02d}",
            "unique_train": "",
        })

    # W5A (164 micro-runs)
    w5a_models = (11, 13, 44, 43, 16, 47, 27, 48, 29, 49, 42, 50)
    for k in (4, 8, 16):
        task = f"S_mem_bij{k}"
        for m in w5a_models:
            for w in range(4):
                add("W5A", task, "base", m, 31000 + k * 100 + w // 2, 3e-3, 150_000_000_000_000, 262_144, world=w, bs=64)
    for k in (4, 8):
        task = f"S_mem_bij{k}"
        for m in (13, 44, 47, 48, 49):
            for w in range(2):
                add("W5A", task, "base", m, 32000 + k * 100 + w // 2, 1e-3, 150_000_000_000_000, 262_144, world=w, bs=64)

    # W5B (15 real-language SlowDecay control runs)
    for m in (47, 48, 49):
        for s in SEEDS:
            add("W5B", "W512", "base", m, s, 3e-3, 400_000_000_000_000, 33_554_432)
        add("W5B", "W512", "base", m, 1709, 1e-3, 400_000_000_000_000, 33_554_432)
        add("W5B", "W2048", "base", m, 1709, 3e-3, 400_000_000_000_000, 67_108_864, bs=8)

    assert len({r["job"] for r in jobs}) == len(jobs), "Duplicate job IDs in Wave 5!"
    cnt = Counter(r["phase"] for r in jobs)
    assert dict(cnt) == {"W5A": 164, "W5B": 15}, f"Unexpected counts: {dict(cnt)}"
    return jobs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--out", type=Path, default=HERE / "matrix_wave5.csv")
    args = ap.parse_args()
    jobs = build_wave5_jobs()
    cnt = Counter(r["phase"] for r in jobs)
    print(f"[WAVE 5 PLAN] Total jobs={len(jobs)}")
    for p in ("W5A", "W5B"):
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
