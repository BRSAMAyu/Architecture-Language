#!/usr/bin/env python3
"""Offline bimodal capacity planner & matrix generator for Server-8h v0.2.

Implements all 6 revisions over Codex's Server-8h/schedule.py without modifying
any Codex file. Zero network, training, or GPU calls. Python 3.10+.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from itertools import product
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent

# 41 models: 01-40 preserve Codex's exact IDs; 41 adds Kimi-style AttnRes (2026-03).
MODELS: list[str] = [
    "Perceptron",         # 01
    "Linear-SVM",         # 02
    "CART",               # 03
    "Histogram-GBDT",     # 04
    "Softmax",            # 05
    "MLP",                # 06
    "Plain20",            # 07
    "ResNet20",           # 08
    "ViT-small",          # 09
    "Elman-RNN",          # 10
    "LSTM",               # 11
    "GRU",                # 12
    "Transformer-4H",     # 13
    "TCN",                # 14
    "Transformer-1H",     # 15
    "Mamba-2",            # 16
    "MoE-2of8",           # 17
    "Tied-Transformer",   # 18
    "Adaptive-depth",     # 19 (demoted to C1: high risk of masked non-sparse fallback)
    "MQA",                # 20
    "GQA",                # 21
    "Latent-KV",          # 22
    "SwiGLU",             # 23
    "RoPE",               # 24
    "Post-LN",            # 25
    "TTT-Linear",         # 26
    "Gated-DeltaNet",     # 27 (promoted to B1!)
    "RWKV",               # 28
    "SSM-Attention",      # 29 (promoted to B1!)
    "Diffusion-LM",       # 30 (separate专项)
    "ConvNeXt",           # 31
    "MLP-Mixer",          # 32
    "LeNet",              # 33
    "AlexNet",            # 34
    "I-JEPA",             # 35 (separate专项)
    "World-model",        # 36 (separate专项)
    "Random-Forest",      # 37
    "RBF-SVM",            # 38
    "Gaussian-NB",        # 39
    "k-NN",               # 40
    "AttnRes-TF",         # 41 (NEW: 2026 Kimi depth-wise attention residual, promoted to B1!)
]
assert len(MODELS) == len(set(MODELS)) == 41

SEEDS = (1709, 2713, 3911)
EXTRA_SEEDS = (5101, 6211)

# Revised caps: (cap_F in reference training FLOPs, exposure_cap including repeats)
# V/VP raised 3e14 -> 1.2e15 so ViT/TF-4H reach ~37 epochs instead of truncating at 9.3!
# W512 uses T=512 on WikiText-103 (>=200 MB unique bytes).
CAPS: dict[str, tuple[int, int]] = {
    "O":     (10**12,          61_440),       # 20 epochs * 3072
    "V":     (1_200_000_000_000_000, 2_160_000),  # 48 epochs * 45000
    "VP":    (1_200_000_000_000_000, 2_160_000),
    "W512":  (400_000_000_000_000,   33_554_432), # 32 MiB unique bytes @ T=512
    "W128":  (200_000_000_000_000,   33_554_432), # short-context crossover check
    "WN":    (400_000_000_000_000,   33_554_432), # 1/4-data repetition check
    "W_Med": (2_000_000_000_000_000, 33_554_432), # medium-scale ~11-18M params
    "S_loc": (500_000_000_000, 16_384),           # 64 ep * 256 (informative Bayes zone)
    "S_het": (500_000_000_000, 16_384),           # 128 ep * 128 (CNN-handicap double dissoc.)
    "S_mem": (2_000_000_000_000, 32_768),         # 128 ep * 256 (64-bit KV working state)
}

MICRO_TASKS = {"O", "S_loc", "S_het", "S_mem"}
BASE_O = list(range(5, 14))
BASE_V = [6, 7, 8, 9, 11, 13]
BASE_W = [10, 11, 12, 13]
B1_W = [14, 15, 16, 17, 18, 27, 29, 41]
LR_SWEEP_V = [7, 8, 9, 11, 13]
LR_SWEEP_W = [10, 11, 13, 16, 18]
EXTRA_LRS = (3e-4, 3e-3)  # 1e-3 is reused directly from A1/B1!

# Default realistic dual-4090 offline capacity assumptions (seconds per run, end-to-end incl. overhead)
DEFAULT_DEMO_TIMES: dict[str, float] = {
    "O-05": 4.0, "O-06": 5.0, "O-07": 9.0, "O-08": 10.0, "O-09": 9.0,
    "O-10": 6.0, "O-11": 7.0, "O-12": 7.0, "O-13": 8.0,
    "S_loc-05": 4.0, "S_loc-06": 5.0, "S_loc-08": 10.0, "S_loc-13": 10.0,
    "S_het-06": 5.0, "S_het-08": 10.0, "S_het-13": 10.0,
    "S_mem-11": 16.0, "S_mem-13": 18.0, "S_mem-14": 12.0, "S_mem-16": 22.0, "S_mem-27": 24.0,
    "V-06": 45.0, "V-07": 260.0, "V-08": 270.0, "V-09": 320.0, "V-11": 210.0, "V-13": 330.0,
    "VP-06": 45.0, "VP-08": 270.0, "VP-09": 320.0,
    "W512-10": 75.0, "W512-11": 115.0, "W512-12": 105.0, "W512-13": 145.0,
    "W512-14": 95.0, "W512-15": 135.0, "W512-16": 195.0, "W512-17": 185.0,
    "W512-18": 145.0, "W512-27": 210.0, "W512-29": 180.0, "W512-41": 160.0,
    "W128-11": 80.0, "W128-13": 95.0, "W128-14": 65.0, "W128-16": 125.0,
    "W_Med-13": 420.0, "W_Med-16": 520.0, "W_Med-17": 490.0, "W_Med-29": 470.0,
    # C-tier overflow
    "W512-19": 220.0, "W512-20": 140.0, "W512-21": 142.0, "W512-22": 150.0,
    "W512-23": 150.0, "W512-24": 150.0, "W512-25": 145.0, "W512-26": 230.0, "W512-28": 190.0,
    "V-31": 290.0, "V-32": 220.0, "V-33": 90.0, "V-34": 150.0,
    "WN-11": 115.0, "WN-13": 145.0, "WN-17": 185.0, "WN-18": 145.0,
}


def build_jobs() -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []

    def add_gpu(phase: str, task: str, model_id: int, seed: int, world: int | str = "", lr: float | str = 1e-3, tag: str = "") -> None:
        cap_f, exp_cap = CAPS[task]
        scale = "med" if task == "W_Med" else "base"
        lane_class = "micro" if task in MICRO_TASKS else "macro"
        lr_tag = f"-lr{lr:.0e}".replace("e-0", "em") if isinstance(lr, float) and lr != 1e-3 else ""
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
            "lr": f"{lr:.6g}" if isinstance(lr, float) else str(lr),
            "cap_F": cap_f,
            "exposure_cap": exp_cap,
            "timing_key": f"{task}-{model_id:02d}",
            "unique_train": "",
        })

    # A1: Core anchor single-seed panorama (19 GPU runs)
    for m in BASE_O:
        add_gpu("A1", "O", m, SEEDS[0], lr=3e-3)
    for m in BASE_V:
        add_gpu("A1", "V", m, SEEDS[0], lr=1e-3)
    for m in BASE_W:
        add_gpu("A1", "W512", m, SEEDS[0], lr=1e-3)

    # A0_LR: Front-loaded 3-LR calibration (16 GPU runs; 1e-3 reused from A1/B1!)
    for m in LR_SWEEP_V:
        for lr in EXTRA_LRS:
            add_gpu("A0_LR", "V", m, SEEDS[0], lr=lr)
    for m in LR_SWEEP_W:
        for lr in EXTRA_LRS:
            add_gpu("A0_LR", "W512", m, SEEDS[0], lr=lr)

    # A2: Core anchor seeds 2 & 3 (38 GPU runs)
    for m in BASE_O:
        for s in SEEDS[1:]:
            add_gpu("A2", "O", m, s, lr=3e-3)
    for m in BASE_V:
        for s in SEEDS[1:]:
            add_gpu("A2", "V", m, s, lr=1e-3)
    for m in BASE_W:
        for s in SEEDS[1:]:
            add_gpu("A2", "W512", m, s, lr=1e-3)

    # A3: 3 orthogonal synthetic worlds with exact Bayes oracle & cross-world Delta_exp (46 micro-GPU runs)
    for m in [6, 8, 13]:
        for w in range(4):
            add_gpu("A3", "S_loc", m, 9901 + w // 2, world=w, lr=3e-3)
    for w in range(2):  # Softmax sanity check only (1 pair instead of 6!)
        add_gpu("A3", "S_loc", 5, 9901 + w // 2, world=w, lr=3e-3)
    for m in [6, 8, 13]:
        for w in range(4):
            add_gpu("A3", "S_het", m, 9921 + w // 2, world=w, lr=3e-3)
    for m in [14, 11, 16, 27, 13]:
        for w in range(4):
            add_gpu("A3", "S_mem", m, 9941 + w // 2, world=w, lr=3e-3)

    # B1: Promoted frontier mechanisms on W512 (24 GPU runs: 8 models x 3 seeds)
    for m in B1_W:
        for s in SEEDS:
            add_gpu("B1", "W512", m, s, lr=1e-3)

    # B2: Double-dissociation controls (21 GPU runs: 9 VP + 12 W128 context crossover)
    for m in [6, 8, 9]:
        for s in SEEDS:
            add_gpu("B2", "VP", m, s, lr=1e-3)
    for m in [14, 11, 16, 13]:
        for s in SEEDS:
            add_gpu("B2", "W128", m, s, lr=1e-3)

    # B3: Medium-scale invariance check (~11-18M params on W_Med T=512, 12 GPU runs)
    for m in [13, 16, 17, 29]:
        for s in SEEDS:
            add_gpu("B3", "W_Med", m, s, lr=7e-4)

    # C1-C7 Overflow Reserve (if time remains after 176 primary GPU runs)
    for m in [19, 20, 21, 22, 23, 24, 25]:
        for s in SEEDS:
            add_gpu("C1", "W512", m, s, lr=1e-3)
    for m in [31, 32, 33, 34]:
        for s in SEEDS:
            add_gpu("C2", "V", m, s, lr=1e-3)
    for m in [26, 28]:
        for s in SEEDS:
            add_gpu("C3", "W512", m, s, lr=1e-3)
    for task, mods, base_seed in [("S_loc", [6, 8, 13], 9903), ("S_het", [6, 8, 13], 9923), ("S_mem", [14, 11, 16, 27, 13], 9943)]:
        for m in mods:
            for w in range(4, 12):
                add_gpu("C4", task, m, base_seed + (w - 4) // 2, world=w, lr=3e-3)
    for m in [11, 13, 17, 18]:
        for s in SEEDS:
            add_gpu("C5", "WN", m, s, lr=1e-3)
    for m in [6, 7, 8, 9]:
        for s in EXTRA_SEEDS:
            add_gpu("C7", "V", m, s, lr=1e-3)
    for m in BASE_W:
        for s in EXTRA_SEEDS:
            add_gpu("C7", "W512", m, s, lr=1e-3)

    # Primary CPU classical baselines (12 fits on O)
    for i, n in product([1, 2, 3, 4], [512, 1536, 3072]):
        jobs.append({
            "job": f"CPU-O-{i:02d}-{n}",
            "phase": "CPU",
            "device": "CPU",
            "lane_class": "cpu",
            "task": "O",
            "scale": "base",
            "model_id": i,
            "model": MODELS[i - 1],
            "seed": 1709,
            "world": "",
            "lr": "",
            "cap_F": "",
            "exposure_cap": "",
            "timing_key": f"O-{i:02d}-{n}",
            "unique_train": n,
        })

    # Verify exact uniqueness & counts
    assert len({r["job"] for r in jobs}) == len(jobs)
    cnt = Counter(r["phase"] for r in jobs)
    expected = {
        "A1": 19, "A0_LR": 20, "A2": 38, "A3": 46,
        "B1": 24, "B2": 21, "B3": 12,
        "C1": 21, "C2": 12, "C3": 6, "C4": 88, "C5": 12, "C7": 16,
        "CPU": 12,
    }
    assert dict(cnt) == expected, f"Phase count mismatch: {dict(cnt)} vs {expected}"
    return jobs


def build_cpu_extra() -> list[dict[str, Any]]:
    rows = []
    for seed, task, n, i in product(
        (8011, 8017, 8021, 8039, 8053),
        ("O", "P"),
        (512, 1536, 2560),
        (1, 2, 3, 4, 37, 38, 39, 40),
    ):
        rows.append({
            "job": f"CPUplus-{task}-{i:02d}-{seed}-{n}",
            "task": task,
            "model_id": i,
            "model": MODELS[i - 1],
            "seed": seed,
            "unique_train": n,
            "device": "CPU",
        })
    assert len({r["job"] for r in rows}) == 240
    return rows


def simulate_bimodal_schedule(
    jobs: list[dict[str, Any]],
    times: dict[str, float],
    minutes: float = 450.0,
    margin: float = 1.25,
    micro_concurrency: int = 4,
    finished: set[str] | frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """Simulate dual-4090 barrier-free dispatch with concurrent micro-slots for O/S_* tasks.

    Macro tasks (V/VP/W512/W128/WN/W_Med) claim a whole GPU (all micro_concurrency slots),
    while micro tasks (O/S_loc/S_het/S_mem) claim 1/micro_concurrency of a GPU concurrently
    with a small co-run slowdown factor of 1.15x (conservative).
    """
    horizon_s = minutes * 60.0
    phase_order = {p: k for k, p in enumerate(["A1", "A0_LR", "A2", "A3", "B1", "B2", "B3", "C1", "C2", "C3", "C4", "C5", "C7"])}
    pending = [r for r in jobs if r["device"] == "GPU" and r["job"] not in finished and r["timing_key"] in times]

    def sort_key(r: dict[str, Any]) -> tuple[int, int, float, str]:
        p = phase_order.get(r["phase"], 99)
        tier = 0
        if r["phase"] == "A1":
            if r["task"] in ("V", "W512") and r["model_id"] in (11, 13):
                tier = 0
            elif r["task"] == "V" and r["model_id"] in (7, 8):
                tier = 1
            elif r["task"] == "O" and r["model_id"] in (5, 6, 8, 11, 13):
                tier = 2
            else:
                tier = 3
        return (p, tier, -times[r["timing_key"]], r["job"])

    ready = sorted(pending, key=sort_key)
    # Each GPU has `micro_concurrency` sub-slots represented by their earliest free time.
    slots: list[list[float]] = [[0.0] * micro_concurrency, [0.0] * micro_concurrency]
    plan: list[dict[str, Any]] = []
    skipped: list[str] = []

    for r in ready:
        dur = margin * times[r["timing_key"]]
        if r["lane_class"] == "macro":
            # Wait for all slots on the earlier-available GPU
            t0 = max(slots[0])
            t1 = max(slots[1])
            gpu = 0 if t0 <= t1 else 1
            start = t0 if gpu == 0 else t1
            end = start + dur
            if end > horizon_s:
                skipped.append(r["job"])
                continue
            slots[gpu] = [end] * micro_concurrency
            plan.append({"job": r["job"], "phase": r["phase"], "gpu": gpu, "lane": "macro", "start_s": round(start, 2), "end_s": round(end, 2)})
        else:
            # Assign to earliest free single micro-slot across both GPUs (1.15x co-run factor)
            co_dur = dur * 1.15
            best_g, best_s, best_t = 0, 0, float("inf")
            for g in (0, 1):
                for s_idx, t in enumerate(slots[g]):
                    if t < best_t:
                        best_g, best_s, best_t = g, s_idx, t
            end = best_t + co_dur
            if end > horizon_s:
                skipped.append(r["job"])
                continue
            slots[best_g][best_s] = end
            plan.append({"job": r["job"], "phase": r["phase"], "gpu": best_g, "lane": f"micro-{best_s}", "start_s": round(best_t, 2), "end_s": round(end, 2)})

    done_ids = {x["job"] for x in plan}
    by_phase = {}
    for p in phase_order:
        tot = sum(1 for r in jobs if r["phase"] == p and r["device"] == "GPU")
        hit = sum(1 for r in jobs if r["phase"] == p and r["job"] in done_ids)
        if tot:
            by_phase[p] = {"scheduled": hit, "total": tot}

    primary_phases = {"A1", "A0_LR", "A2", "A3", "B1", "B2", "B3"}
    primary_tot = sum(1 for r in jobs if r["phase"] in primary_phases)
    primary_hit = sum(1 for r in jobs if r["phase"] in primary_phases and r["job"] in done_ids)

    return {
        "minutes_budget": minutes,
        "margin": margin,
        "micro_concurrency": micro_concurrency,
        "scheduled_total": len(plan),
        "skipped_total": len(skipped),
        "primary_scheduled": primary_hit,
        "primary_total": primary_tot,
        "gpu0_end_min": round(max(slots[0]) / 60.0, 2),
        "gpu1_end_min": round(max(slots[1]) / 60.0, 2),
        "by_phase": by_phase,
        "plan": plan,
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="Write models_v02/matrix_v02/cpu_extra_v02/timing_template_v02 CSVs")
    ap.add_argument("--demo-bimodal", action="store_true", help="Run realistic bimodal 2x4090 capacity simulation")
    ap.add_argument("--times", type=Path, help="Measured timing CSV to schedule with")
    ap.add_argument("--minutes", type=float, default=450.0)
    ap.add_argument("--margin", type=float, default=1.25)
    ap.add_argument("--micro-concurrency", type=int, default=4)
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()

    jobs = build_jobs()
    if args.write or (not args.demo_bimodal and not args.times):
        _write_csv(HERE / "matrix_v02.csv", jobs)
        _write_csv(HERE / "cpu_extra_v02.csv", build_cpu_extra())
        _write_csv(
            HERE / "timing_template_v02.csv",
            [{"timing_key": k, "seconds": ""} for k in sorted({r["timing_key"] for r in jobs if r["device"] == "GPU"})],
        )
        _write_csv(
            HERE / "models_v02.csv",
            [
                {
                    "model_id": i,
                    "model": name,
                    "first_phase": next((r["phase"] for r in jobs if r["model_id"] == i), "later"),
                }
                for i, name in enumerate(MODELS, 1)
            ],
        )
        prim = [r for r in jobs if r["phase"] in {"A1", "A0_LR", "A2", "A3", "B1", "B2", "B3"}]
        print(f"[PLAN v0.2] Total rows={len(jobs)} (primary GPU={len(prim)}, CPU=12, C-reserve={len(jobs)-len(prim)-12})")
        for p in ["A1", "A0_LR", "A2", "A3", "B1", "B2", "B3", "C1", "C2", "C3", "C4", "C5", "C7", "CPU"]:
            g = [r for r in jobs if r["phase"] == p]
            print(f"  {p:6s}: {len(g):3d} jobs  cap_F_sum={sum(int(r['cap_F'] or 0) for r in g):.3e}")

    if args.demo_bimodal:
        sim = simulate_bimodal_schedule(jobs, DEFAULT_DEMO_TIMES, minutes=args.minutes, margin=args.margin, micro_concurrency=args.micro_concurrency)
        out_json = HERE / "bimodal_demo_simulation.json"
        out_json.write_text(json.dumps({k: v for k, v in sim.items() if k != "plan"}, indent=2), encoding="utf-8")
        print(f"[BIMODAL DEMO] Primary: {sim['primary_scheduled']}/{sim['primary_total']} | Total scheduled: {sim['scheduled_total']}/{len(jobs)-12}")
        print(f"  GPU0={sim['gpu0_end_min']} min, GPU1={sim['gpu1_end_min']} min (budget={sim['minutes_budget']} min, margin={sim['margin']}x)")
        for p, d in sim["by_phase"].items():
            print(f"  {p:6s}: {d['scheduled']:3d}/{d['total']:3d}")

    if args.times:
        times: dict[str, float] = {}
        with args.times.open(encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                s = r["seconds"].strip()
                if not s:
                    continue
                val = float(s)
                if not math.isfinite(val) or val <= 0:
                    raise ValueError(r)
                times[r["timing_key"]] = val
        sim = simulate_bimodal_schedule(jobs, times, minutes=args.minutes, margin=args.margin, micro_concurrency=args.micro_concurrency)
        print(f"[SCHEDULE] Scheduled {sim['scheduled_total']} jobs | GPU0={sim['gpu0_end_min']}m GPU1={sim['gpu1_end_min']}m")
        if args.output:
            _write_csv(args.output, sim["plan"])


if __name__ == "__main__":
    main()
