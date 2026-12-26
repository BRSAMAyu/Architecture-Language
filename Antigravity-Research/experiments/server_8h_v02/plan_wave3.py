#!/usr/bin/env python3
"""Wave 3 Experiment Matrix Generator (separate protocol: wave3_v02).

Modules:
  W3A (96 micro-runs, <0.35 GB): S_mem_v2 causal mechanism dissection
      - 48 runs: pair_2..5 (worlds 4..11) for {11,13,14,16,27,29} -> completes n_pairs=6!
      - 36 runs: pair_0..5 (worlds 0..11) for {42 Attn-SSM-Rev, 43 TF-1L-4H, 44 TF-2L-RoPE}
      - 12 runs: pair_0..1 (worlds 0..3) @ lr=3e-3, exp_cap=131072 for {11,16,27}
  W3B (26 runs, ~2.0 GB sparse): W_Med LR closure + Modern-TF / Modern-MoE synergy
      - 12 runs: W_Med {13,16,17,29} x 1709 x {3e-4, 1.5e-3, 3e-3}
      -  8 runs: W512 {45 Modern-TF, 46 Modern-MoE} x ({1709,2713,3911}@1e-3 + 1709@3e-3)
      -  6 runs: W_Med {45 Modern-TF, 46 Modern-MoE} x {1709,2713,3911} @ 7e-4
  W3C (20 runs, ~2.5 GB sparse): Chinchilla Iso-FLOP envelopes (512 MiB unique WT103 bytes)
      - W512 x {tiny, base, med, large} x {11 LSTM, 13 TF-4H, 16 Mamba-2, 29 SSM-Attn, 45 Modern-TF}
  W3D (15 runs, ~1.0 GB sparse): True O(T) vs O(T^2) context scaling on W2048 (T=2048, bs=8)
      - {11 LSTM, 14 TCN, 27 Gated-DeltaNet, 13 TF-4H, 45 Modern-TF} x ({1709,2713}@3e-3 + 1709@1e-3)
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

WAVE3_MODELS: dict[int, str] = {
    42: "Attn-SSM-Rev",
    43: "TF-1L-4H",
    44: "TF-2L-RoPE",
    45: "Modern-TF",
    46: "Modern-MoE",
}


def _mname(mid: int) -> str:
    return MODELS[mid - 1] if 1 <= mid <= len(MODELS) else WAVE3_MODELS[mid]


def build_wave3_jobs() -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []

    def add(phase: str, task: str, scale: str, model_id: int, seed: int, lr: float, cap_f: int, exp_cap: int, world: int | str = "", bs: int | str = "", tag: str = "") -> None:
        lr_tag = f"-lr{lr:.0e}".replace("e-0", "em").replace("1e-0", "1em")
        w_tag = f"-w{world}" if world != "" else ""
        sc_tag = f"-{scale}" if scale != "base" else ""
        jid = f"{phase}-{task}{sc_tag}-{model_id:02d}{w_tag}-{seed}{lr_tag}{tag}"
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

    # W3A (96 micro-runs): S_mem_v2 causal dissection
    for m in (11, 13, 14, 16, 27, 29):
        for w in range(4, 12):
            add("W3A", "S_mem_v2", "base", m, 19401 + w // 2, 1e-3, 40_000_000_000_000, 65_536, world=w)
    for m in (42, 43, 44):
        for w in range(0, 12):
            add("W3A", "S_mem_v2", "base", m, 19401 + w // 2, 1e-3, 40_000_000_000_000, 65_536, world=w)
    for m in (11, 16, 27):
        for w in range(0, 4):
            add("W3A", "S_mem_v2", "base", m, 19401 + w // 2, 3e-3, 80_000_000_000_000, 131_072, world=w, tag="-c131k")

    # W3B (26 runs): W_Med LR closure + Modern-TF/MoE synergy
    for m in (13, 16, 17, 29):
        for lr in (3e-4, 1.5e-3, 3e-3):
            add("W3B", "W_Med", "med", m, 1709, lr, 2_000_000_000_000_000, 536_870_912)
    for m in (45, 46):
        for s in SEEDS:
            add("W3B", "W512", "base", m, s, 1e-3, 400_000_000_000_000, 33_554_432)
        add("W3B", "W512", "base", m, 1709, 3e-3, 400_000_000_000_000, 33_554_432)
    for m in (45, 46):
        for s in SEEDS:
            add("W3B", "W_Med", "med", m, s, 7e-4, 2_000_000_000_000_000, 33_554_432)

    # W3C (20 runs): Chinchilla Iso-FLOP envelopes (streaming 512 MiB unique bytes)
    scale_cfgs = [
        ("tiny",  3e-3,   400_000_000_000_000),
        ("base",  3e-3, 2_000_000_000_000_000),
        ("med",   1.5e-3, 2_000_000_000_000_000),
        ("large", 7e-4, 2_000_000_000_000_000),
    ]
    for sc, lr, cap_f in scale_cfgs:
        for m in (11, 13, 16, 29, 45):
            add("W3C", "W512", sc, m, 1709, lr, cap_f, 536_870_912, tag="-chinch")

    # W3D (15 runs): Long-context W2048 (T=2048, bs=8)
    for m in (11, 14, 27, 13, 45):
        for s in (1709, 2713):
            add("W3D", "W2048", "base", m, s, 3e-3, 400_000_000_000_000, 536_870_912, bs=8)
        add("W3D", "W2048", "base", m, 1709, 1e-3, 400_000_000_000_000, 536_870_912, bs=8)

    assert len({r["job"] for r in jobs}) == len(jobs)
    cnt = Counter(r["phase"] for r in jobs)
    assert dict(cnt) == {"W3A": 96, "W3B": 26, "W3C": 20, "W3D": 15}, f"Unexpected counts: {dict(cnt)}"
    return jobs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--out", type=Path, default=HERE / "matrix_wave3.csv")
    args = ap.parse_args()
    jobs = build_wave3_jobs()
    cnt = Counter(r["phase"] for r in jobs)
    print(f"[WAVE 3 PLAN] Total jobs={len(jobs)}")
    for p in ("W3A", "W3B", "W3C", "W3D"):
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
