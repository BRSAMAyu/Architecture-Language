#!/usr/bin/env python3
"""Wave 6 Experiment Matrix Generator (protocol: wave6_v02, lean sparse + drop-resume-on-seal + rich-probes).

Modules:
  W6A (212 GPU runs): Input-Agnostic Universality Matrix across 7 orthogonal data patterns
      - W6A_LM   (24): W512 (4.00e14 F, exp=33.5M, 3s) x {51,52,53,54} x lr={1e-3,3e-3}
      - W6A_W2K  (12): W2048 (4.00e14 F, exp=134.2M, bs=8, lr=3e-3, 2s) x {46,48,51,52,53,54}
      - W6A_VIS  (36): V & VP (2.00e14 F, exp=1.5M, bs=128, lr=1e-3, 2s) x {45,46,47,48,51,52,54} (28)
                       + VP (2.00e14 F, 2s) x {06,08,31,32} (8)
      - W6A_BIJ  (48): S_mem_bij{4,8,16} (1.50e14 F, exp=262k, bs=64, lr=3e-3, 4w) x {51,52,53,54}
      - W6A_GRID (92): S_hier_d3 (1.20e14 F, exp=262k, bs=64, lr=3e-3, 4w) x {06,08,11,13,31,32,41,45,46,47,48,51,52,54} (56)
                       + S_loc_v2,S_het_v2,S_mix_tau05 (4.00e13 F, exp=131k, bs=64, lr=3e-3, 2w) x {45,46,48,51,52,54} (36)
  W6B (12 macro runs): Frontier Multi-Scale Chinchilla (W512, 2.00e15 F, exp=268.4M)
      - med   (8): lr=1.5e-3, bs=32, 2s x {48,51,52,54}
      - large (4): lr=1.0e-3, bs=16, 1s x {46,48,51,52}
  W6C (36 runs): True Multi-Epoch Repetition Tax (WN_rep4 [8x] & WN_rep16 [2x], 4.00e14 F, exp=33.5M, lr=1e-3, 2s)
      - {11,13,45,46,16,48,51,52,54}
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
    51: "GDN-Attn-Hybrid",
    52: "GDN-MoE-Hybrid",
    53: "SSM-Attn-2L-Fix-SD",
    54: "Looped-Modern-TF",
}


def _mname(mid: int) -> str:
    return MODELS[mid - 1] if 1 <= mid <= len(MODELS) else EXTRA_MODELS[mid]


def build_wave6_jobs() -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []

    def add(
        phase: str,
        task: str,
        scale: str,
        model_id: int,
        seed: int,
        lr: float,
        cap_f: int,
        exp_cap: int,
        world: int | str = "",
        bs: int | str = "",
        tag: str = "",
    ) -> None:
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

    # W6A_LM (24)
    for m in (51, 52, 53, 54):
        for lr in (1e-3, 3e-3):
            for s in SEEDS:
                add("W6A", "W512", "base", m, s, lr, 400_000_000_000_000, 33_554_432)

    # W6A_W2K (12) — raised exp_cap=134_217_728 so GDN-SD/Hybrids hit full 4.00e14 F without premature cap
    for m in (46, 48, 51, 52, 53, 54):
        for s in (1709, 2713):
            add("W6A", "W2048", "base", m, s, 3e-3, 400_000_000_000_000, 134_217_728, bs=8)

    # W6A_VIS (36)
    for task in ("V", "VP"):
        for m in (45, 46, 47, 48, 51, 52, 54):
            for s in (1709, 2713):
                add("W6A", task, "base", m, s, 1e-3, 200_000_000_000_000, 1_500_000, bs=128)
    for m in (6, 8, 31, 32):
        for s in (1709, 2713):
            add("W6A", "VP", "base", m, s, 1e-3, 200_000_000_000_000, 1_500_000, bs=128)

    # W6A_BIJ (48)
    for k in (4, 8, 16):
        task = f"S_mem_bij{k}"
        for m in (51, 52, 53, 54):
            for w in range(4):
                add("W6A", task, "base", m, 41000 + k * 100 + w // 2, 3e-3, 150_000_000_000_000, 262_144, world=w, bs=64)

    # W6A_GRID (92 = 56 S_hier_d3 + 36 loc/het/mix)
    for m in (6, 8, 11, 13, 31, 32, 41, 45, 46, 47, 48, 51, 52, 54):
        for w in range(4):
            add("W6A", "S_hier_d3", "base", m, 42000 + w // 2, 3e-3, 120_000_000_000_000, 262_144, world=w, bs=64)
    for task in ("S_loc_v2", "S_het_v2", "S_mix_tau05"):
        for m in (45, 46, 48, 51, 52, 54):
            for w in range(2):
                add("W6A", task, "base", m, 43000 + w // 2, 3e-3, 40_000_000_000_000, 131_072, world=w, bs=64)

    # W6B (12 macro runs — Frontier Chinchilla)
    for m in (48, 51, 52, 54):
        for s in (1709, 2713):
            add("W6B", "W512", "med", m, s, 1.5e-3, 2_000_000_000_000_000, 268_435_456, bs=32)
    for m in (46, 48, 51, 52):
        add("W6B", "W512", "large", m, 1709, 1e-3, 2_000_000_000_000_000, 268_435_456, bs=16)

    # W6C (36 runs — True Multi-Epoch Repetition Tax: WN_rep4 ~8x, WN_rep16 ~2x)
    for task in ("WN_rep4", "WN_rep16"):
        for m in (11, 13, 45, 46, 16, 48, 51, 52, 54):
            for s in (1709, 2713):
                add("W6C", task, "base", m, s, 1e-3, 400_000_000_000_000, 33_554_432, bs=32)

    assert len({r["job"] for r in jobs}) == len(jobs), "Duplicate job IDs in Wave 6!"
    cnt = Counter(r["phase"] for r in jobs)
    assert dict(cnt) == {"W6A": 212, "W6B": 12, "W6C": 36}, f"Unexpected counts: {dict(cnt)}"
    return jobs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--out", type=Path, default=HERE / "matrix_wave6.csv")
    args = ap.parse_args()
    jobs = build_wave6_jobs()
    cnt = Counter(r["phase"] for r in jobs)
    print(f"[WAVE 6 PLAN] Total jobs={len(jobs)}")
    for p in ("W6A", "W6B", "W6C"):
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
