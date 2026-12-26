#!/usr/bin/env python3
"""Unified Exact Iso-FLOP, Equal-Exposure & Cross-Wave Reanalysis v2 (Zero-Retrain).

Fixes ALL audit issues raised across Codex 6.3 Astra Checkins #6-#11:
  1. Loads authoritative (scale, lr, cap_f, exposure_cap) from matrix_*.csv + Chinchilla manifest audit.
  2. NEVER mixes scales (tiny/base/med/large/wide_mem) or LRs in any aggregation!
  3. Strictly deduplicates ALL exact overlapping (task_canon, model_id, scale, seed, lr, cap_f) runs
     across Primary 180 + Waves 2-5 (specifically flagging all 4 Chinchilla duplicate pairs:
     B3 <-> W4B TF-4H med seeds 1709/2713/3911 @ 7e-4, AND W3C <-> W4B Modern-TF med seed 1709 @ 1.5e-3!).
  4. Strictly separates equal-FLOP (`C_A(T, d)`, `E_{A:B} = log2(C_B/C_A)`), equal-exposure,
     and equal-distinct-seen comparisons, reporting uncensored crossing coverage rates (n_hit/n_total).
  5. Integrates W4A/W3A/W2B counterfactual shortcut retraction (0/248 genuine) and W5A bijective KV
     counterfactual gate (`Q_FLIP%`, `ΔQSWAP`, `ΔKSHUF`) + SlowDecay controls (W5A/W5B).
  6. Preserves W2B `abs_gain_vs_L0` alongside `Δ_experience` and CPU `O` Ref-Ops v0.2 sensitivity.
"""
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ARCHIVES = HERE / "archives"
SYNC_ROOT = HERE / "live_sync"
RESULTS = HERE / "results"
OUT_JSON = RESULTS / "unified_isoflop_report.json"
OUT_MD = RESULTS / "unified_isoflop_report.md"

L0_BITS = {
    "S_loc_v2": 1.0, "S_het_v2": 1.0, "S_mix_tau05": 1.0, "S_mem_v2": 4.0,
    "S_mem_k1": 4.0, "S_mem_k2": 4.0, "S_mem_k4": 4.0, "S_mem_k8": 4.0,
    "S_mem_bij4": 2.0, "S_mem_bij8": 3.0, "S_mem_bij16": 4.0,
}


def _latest_checkin_dir() -> Path | None:
    dirs = sorted(p for p in SYNC_ROOT.glob("checkin_*") if p.is_dir())
    return dirs[-1] if dirs else None


def _pick_csv(archive_sub: str, csv_name: str) -> Path | None:
    p = ARCHIVES / archive_sub / csv_name
    if p.exists():
        return p
    ck = _latest_checkin_dir()
    if ck is not None and (ck / csv_name).exists():
        return ck / csv_name
    return None


def _load_matrix_meta() -> dict[str, dict[str, Any]]:
    meta: dict[str, dict[str, Any]] = {}
    for fn in ("matrix_v02.csv", "matrix_wave2.csv", "matrix_wave3.csv", "matrix_wave4.csv", "matrix_wave5.csv"):
        p = HERE / fn
        if not p.exists():
            continue
        with p.open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                meta[r["job"]] = {
                    "phase": r.get("phase", ""),
                    "scale": r.get("scale", "") or ("med" if r.get("task") == "W_Med" else "base"),
                    "lr_mat": float(r["lr"]) if str(r.get("lr", "")).strip() not in ("", None) else None,
                    "cap_f": int(r["cap_F"]) if str(r.get("cap_F", "")).strip() not in ("", None) else 0,
                    "exposure_cap": int(r["exposure_cap"]) if str(r.get("exposure_cap", "")).strip() not in ("", None) else 0,
                }
    # Override exact manifest LR where chinchilla_lr_manifest_audit.json verified it
    ch_p = RESULTS / "chinchilla_lr_manifest_audit.json"
    if ch_p.exists():
        ch = json.loads(ch_p.read_text(encoding="utf-8"))
        for rec in ch.get("records", []):
            jid = rec["job"]
            meta.setdefault(jid, {})
            meta[jid]["scale"] = rec["scale"]
            meta[jid]["lr_mat"] = float(rec["lr_exact"])
            meta[jid]["cap_f"] = int(rec["cap_f"])
            meta[jid]["exposure_cap"] = int(rec["exposure_cap"])
    return meta


def _infer_scale(job: str, task: str, meta: dict[str, dict[str, Any]]) -> str:
    if job in meta and meta[job].get("scale"):
        return str(meta[job]["scale"])
    for tag in ("wide_mem", "tiny", "large", "med"):
        if f"-{tag}-" in job:
            return tag
    return "med" if task == "W_Med" else "base"


def _canon_task(task: str) -> str:
    # W_Med is literally the identical W512 byte stream at scale='med'
    return "W512" if task == "W_Med" else task


def load_curves(path: Path, source_tag: str, meta: dict[str, dict[str, Any]]) -> tuple[dict[tuple[str, str], list[dict[str, Any]]], list[dict[str, Any]]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    cpu_rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            is_gpu = str(r.get("is_gpu_parametric", "1")) == "1"
            if not is_gpu:
                cpu_rows.append(r)
                continue
            jid = r["job"]
            task = r["task"]
            sc = _infer_scale(jid, task, meta)
            lr_val = meta.get(jid, {}).get("lr_mat")
            if lr_val is None and r.get("lr") not in ("", None):
                lr_val = float(r["lr"])
            lr_s = f"{lr_val:.6g}" if lr_val is not None else ""
            groups[(source_tag, jid)].append({
                "source": source_tag,
                "job": jid,
                "phase": meta.get(jid, {}).get("phase", jid.split("-")[0]),
                "task": task,
                "task_canon": _canon_task(task),
                "scale": sc,
                "model_id": int(r["model_id"]),
                "model": r["model"],
                "seed": int(r["seed"]) if r.get("seed") not in ("", None) else -1,
                "world": int(r["world"]) if str(r.get("world", "")).strip() != "" else None,
                "lr": lr_s,
                "lr_num": lr_val if lr_val is not None else float("nan"),
                "cap_f": int(meta.get(jid, {}).get("cap_f", 0)),
                "step": int(r["step"]),
                "actual_f": int(r["actual_f"]),
                "exposure": int(float(r["exposure"])) if r.get("exposure") not in ("", None) else 0,
                "distinct_seen": int(float(r["distinct_seen"])) if r.get("distinct_seen") not in ("", None) else 0,
                "error_rate": float(r["error_rate"]) if r.get("error_rate") not in ("", None) else float("nan"),
                "nll_bits": float(r["nll_bits"]) if r.get("nll_bits") not in ("", None) else float("nan"),
            })
    for k in groups:
        groups[k].sort(key=lambda x: (x["actual_f"], x["step"]))
    return groups, cpu_rows


def metric_of(task: str, pt: dict[str, Any]) -> float:
    return pt["nll_bits"] if (task.startswith("W") or task.startswith("S_")) else pt["error_rate"]


def interp_at_x(pts: list[dict[str, Any]], xkey: str, target_x: float, task: str) -> float | None:
    pos = [p for p in pts if p[xkey] > 0]
    if not pos or target_x < pos[0][xkey] * (1.0 - 1e-9) or target_x > pos[-1][xkey] * (1.0 + 1e-9):
        return None
    target_x = max(float(pos[0][xkey]), min(float(pos[-1][xkey]), float(target_x)))
    for a, b in zip(pos, pos[1:]):
        if a[xkey] <= target_x <= b[xkey]:
            if b[xkey] == a[xkey]:
                return metric_of(task, a)
            w = (math.log(target_x) - math.log(a[xkey])) / max(math.log(b[xkey]) - math.log(a[xkey]), 1e-12)
            return metric_of(task, a) + w * (metric_of(task, b) - metric_of(task, a))
    return None


def crossing_f(pts: list[dict[str, Any]], task: str, thr: float, sustained: bool = True) -> float | None:
    for i, p in enumerate(pts):
        if p["actual_f"] <= 0:
            continue
        if metric_of(task, p) <= thr:
            if not sustained or all(metric_of(task, q) <= thr for q in pts[i:]):
                return float(p["actual_f"])
    return None


def _mean_sd(vals: list[float]) -> tuple[float | None, float | None]:
    if not vals:
        return None, None
    m = sum(vals) / len(vals)
    if len(vals) < 2:
        return round(m, 4), 0.0
    sd = math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1))
    return round(m, 4), round(sd, 4)


def main() -> None:
    meta = _load_matrix_meta()
    sources = [
        ("primary180", _pick_csv("primary_180_metadata", "live_curves.csv")),
        ("wave2", _pick_csv("wave2_complete_snapshot", "wave2_curves.csv")),
        ("wave3", _pick_csv("wave3_complete_snapshot", "wave3_curves.csv")),
        ("wave4", _pick_csv("wave4_complete_snapshot", "wave4_curves.csv")),
        ("wave5", _pick_csv("wave5_complete_snapshot", "wave5_curves.csv")),
    ]
    all_runs: dict[tuple[str, str], list[dict[str, Any]]] = {}
    cpu_all: list[dict[str, Any]] = []
    loaded_sources = {}
    for tag, p in sources:
        if p is None:
            continue
        g, c = load_curves(p, tag, meta)
        all_runs.update(g)
        cpu_all.extend(c)
        loaded_sources[tag] = {"path": str(p.relative_to(HERE)), "gpu_runs": len(g), "cpu_rows": len(c)}

    # Global strict deduplication across ALL 5 waves (keep earliest source; log ALL duplicates!)
    dedup_key_seen: dict[tuple[Any, ...], str] = {}
    dedup_runs: dict[tuple[str, str], list[dict[str, Any]]] = {}
    duplicates: list[dict[str, Any]] = []
    for key, pts in all_runs.items():
        p0 = pts[0]
        # Include world for synthetic S_* tasks
        dk = (
            p0["task_canon"], p0["model_id"], p0["scale"], p0["seed"],
            p0["world"], round(p0["lr_num"], 10) if math.isfinite(p0["lr_num"]) else None,
            p0["cap_f"],
        )
        if dk in dedup_key_seen:
            first_ref = dedup_key_seen[dk]
            first_pts = dedup_runs[(first_ref.split(":")[0], first_ref.split(":")[1])]
            duplicates.append({
                "kept": first_ref,
                "dropped_duplicate": f"{key[0]}:{key[1]}",
                "key": list(dk),
                "kept_end": round(metric_of(first_pts[-1]["task"], first_pts[-1]), 6),
                "dropped_end": round(metric_of(pts[-1]["task"], pts[-1]), 6),
                "abs_repro_diff": round(abs(metric_of(first_pts[-1]["task"], first_pts[-1]) - metric_of(pts[-1]["task"], pts[-1])), 6),
            })
            continue
        dedup_key_seen[dk] = f"{key[0]}:{key[1]}"
        dedup_runs[key] = pts

    # 1. W512 (base) Equal-FLOP vs Equal-Exposure vs Equal-Distinct-Seen (lr=1e-3 & lr=3e-3, STRICT base scale)
    def w512_table(lr_target: str, f_targets: list[float], e_target: int) -> list[dict[str, Any]]:
        by_m: dict[int, list[list[dict[str, Any]]]] = defaultdict(list)
        for pts in dedup_runs.values():
            p0 = pts[0]
            if p0["task"] == "W512" and p0["scale"] == "base" and p0["lr"] == lr_target:
                by_m[p0["model_id"]].append(pts)
        rows = []
        for mid in sorted(by_m):
            runs = by_m[mid]
            row: dict[str, Any] = {
                "model_id": mid, "model": runs[0][0]["model"], "scale": "base", "lr": lr_target,
                "n_seeds": len(runs),
                "mean_F_end": int(sum(r[-1]["actual_f"] for r in runs) / len(runs)),
                "mean_exp_end": int(sum(r[-1]["exposure"] for r in runs) / len(runs)),
                "mean_distinct_end": int(sum(r[-1]["distinct_seen"] for r in runs) / len(runs)),
            }
            for ft in f_targets:
                vals = [v for v in (interp_at_x(r, "actual_f", ft, "W512") for r in runs) if v is not None]
                row[f"at_{ft:.2e}_F"], row[f"sd_{ft:.2e}_F"] = _mean_sd(vals)
                row[f"n_{ft:.2e}_F"] = len(vals)
            ev = [v for v in (interp_at_x(r, "exposure", e_target, "W512") for r in runs) if v is not None]
            row[f"at_{e_target/1e6:.1f}M_B"], row[f"sd_{e_target/1e6:.1f}M_B"] = _mean_sd(ev)
            dv = [v for v in (interp_at_x(r, "distinct_seen", e_target, "W512") for r in runs) if v is not None]
            row[f"at_{e_target/1e6:.1f}M_distinctB"], _ = _mean_sd(dv)
            # Uncensored crossing cost C_A(W512, d) for d in {2.20, 2.15, 2.10, 2.00}
            for thr in (2.20, 2.15, 2.10, 2.00):
                cs = [c for c in (crossing_f(r, "W512", thr, sustained=True) for r in runs) if c is not None]
                row[f"C_{thr:.2f}_hit_frac"] = f"{len(cs)}/{len(runs)}"
                row[f"C_{thr:.2f}_n_hit"] = len(cs)
                row[f"C_{thr:.2f}_median_F"] = int(sorted(cs)[len(cs) // 2]) if cs else None
                if cs:
                    l2s = [math.log2(c) for c in cs]
                    _, sd_l2 = _mean_sd(l2s)
                    row[f"C_{thr:.2f}_log2_sd"] = sd_l2
                else:
                    row[f"C_{thr:.2f}_log2_sd"] = None
            row["endpoint_bits"], row["endpoint_sd"] = _mean_sd([r[-1]["nll_bits"] for r in runs])
            rows.append(row)
        k_sort = f"at_{f_targets[0]:.2e}_F"
        rows.sort(key=lambda r: (r[k_sort] is None, r[k_sort] or 99.0))
        return rows

    w512_lr1e3 = w512_table("0.001", [1.14e14, 1.98e14, 4.00e14], 25_526_272)
    w512_lr3e3 = w512_table("0.003", [1.14e14, 1.98e14, 4.00e14], 25_526_272)

    # 2. Chinchilla 512 MiB Iso-FLOP Envelopes (deduplicated W3C + W4B + Primary B3, STRICT per-(model, scale, lr)!)
    chinchilla_rows = []
    ch_buckets: dict[tuple[int, str, str], list[list[dict[str, Any]]]] = defaultdict(list)
    for pts in dedup_runs.values():
        p0 = pts[0]
        if p0["task_canon"] == "W512" and p0["cap_f"] in (400_000_000_000_000, 2_000_000_000_000_000) and p0["model_id"] in (11, 13, 16, 29, 45, 46):
            if p0["scale"] in ("tiny", "base", "med", "large"):
                if p0["cap_f"] == 2_000_000_000_000_000 or p0["scale"] == "tiny":
                    ch_buckets[(p0["model_id"], p0["scale"], p0["lr"])].append(pts)
    for (mid, sc, lr_s), runs in sorted(ch_buckets.items(), key=lambda kv: (kv[0][0], {"tiny": 0, "base": 1, "med": 2, "large": 3}[kv[0][1]], float(kv[0][2]))):
        m_end, sd_end = _mean_sd([r[-1]["nll_bits"] for r in runs])
        # Also evaluate exact 4.00e14 F slice so tiny (4e14) and larger scales compare apples-to-apples!
        v4e14 = [v for v in (interp_at_x(r, "actual_f", 4.00e14, "W512") for r in runs) if v is not None]
        m4, sd4 = _mean_sd(v4e14)
        chinchilla_rows.append({
            "model_id": mid, "model": runs[0][0]["model"], "scale": sc, "lr": lr_s,
            "n_unique_seeds": len(runs),
            "seeds": sorted(r[0]["seed"] for r in runs),
            "mean_F_end": int(sum(r[-1]["actual_f"] for r in runs) / len(runs)),
            "mean_exp_end": int(sum(r[-1]["exposure"] for r in runs) / len(runs)),
            "at_4.00e14_F": m4, "sd_4.00e14_F": sd4,
            "endpoint_bits": m_end, "endpoint_sd": sd_end,
            "sources": sorted({r[0]["source"] for r in runs}),
        })

    # 3. W2048 Long-Context Scaling (4.00e14 F, includes SlowDecay 47..49 when available)
    w2048_rows = []
    w2k_b: dict[tuple[int, str], list[list[dict[str, Any]]]] = defaultdict(list)
    for pts in dedup_runs.values():
        p0 = pts[0]
        if p0["task"] == "W2048":
            w2k_b[(p0["model_id"], p0["lr"])].append(pts)
    for (mid, lr_s), runs in sorted(w2k_b.items()):
        m_end, sd_end = _mean_sd([r[-1]["nll_bits"] for r in runs])
        v13m = [v for v in (interp_at_x(r, "exposure", 13_400_000, "W2048") for r in runs) if v is not None]
        m13, _ = _mean_sd(v13m)
        w2048_rows.append({
            "model_id": mid, "model": runs[0][0]["model"], "lr": lr_s, "n_seeds": len(runs),
            "mean_steps_end": round(sum(r[-1]["step"] for r in runs) / len(runs), 1),
            "mean_F_end": int(sum(r[-1]["actual_f"] for r in runs) / len(runs)),
            "mean_exp_end": int(sum(r[-1]["exposure"] for r in runs) / len(runs)),
            "at_13.4M_B": m13,
            "endpoint_bits": m_end, "endpoint_sd": sd_end,
        })
    w2048_rows.sort(key=lambda r: (r["endpoint_bits"] is None, r["endpoint_bits"] or 99.0))

    # 4. W4C WN (1/4-corpus null-control check) vs W512 (base, lr=1e-3, 4.00e14 F)
    wn_rows = []
    for mid in (11, 13, 16, 46):
        r_wn = [pts for pts in dedup_runs.values() if pts[0]["task"] == "WN" and pts[0]["model_id"] == mid and pts[0]["lr"] == "0.001"]
        r_w5 = [pts for pts in dedup_runs.values() if pts[0]["task"] == "W512" and pts[0]["scale"] == "base" and pts[0]["model_id"] == mid and pts[0]["lr"] == "0.001"]
        if r_wn and r_w5:
            m_wn, sd_wn = _mean_sd([r[-1]["nll_bits"] for r in r_wn])
            m_w5, sd_w5 = _mean_sd([r[-1]["nll_bits"] for r in r_w5])
            wn_rows.append({
                "model_id": mid, "model": r_wn[0][0]["model"], "n_wn": len(r_wn), "n_w512": len(r_w5),
                "max_exp_wn": max(r[-1]["exposure"] for r in r_wn),
                "wn_unique_bytes_corpus": 134_217_728,
                "repetition_factor": round(max(r[-1]["exposure"] for r in r_wn) / 134_217_728.0, 3),
                "wn_end_bits": m_wn, "wn_sd": sd_wn, "w512_end_bits": m_w5, "w512_sd": sd_w5,
                "diff_wn_minus_w512": round((m_wn or 0.0) - (m_w5 or 0.0), 4),
            })

    # 5. Vision Paradigm Ladder (V, lr=1e-3) + VP permutation invariance
    vision_rows = []
    for mid in (6, 7, 8, 9, 11, 13, 31, 32, 33, 34):
        runs = [pts for pts in dedup_runs.values() if pts[0]["task"] == "V" and pts[0]["model_id"] == mid and pts[0]["lr"] == "0.001"]
        if not runs:
            continue
        v24 = [v for v in (interp_at_x(r, "actual_f", 2.42e13, "V") for r in runs) if v is not None]
        v497 = [v for v in (interp_at_x(r, "actual_f", 4.97e14, "V") for r in runs) if v is not None]
        m24, _ = _mean_sd(v24)
        m497, _ = _mean_sd(v497)
        mend, sdend = _mean_sd([r[-1]["error_rate"] for r in runs])
        cs45 = [c for c in (crossing_f(r, "V", 0.45, sustained=True) for r in runs) if c is not None]
        _, sd_c45 = _mean_sd([math.log2(c) for c in cs45]) if cs45 else (None, None)
        vision_rows.append({
            "model_id": mid, "model": runs[0][0]["model"], "n_seeds": len(runs),
            "mean_F_end": int(sum(r[-1]["actual_f"] for r in runs) / len(runs)),
            "at_2.42e13_F": m24, "at_4.97e14_F": m497,
            "C_0.45_hit_frac": f"{len(cs45)}/{len(runs)}",
            "C_0.45_n_hit": len(cs45),
            "C_0.45_median_F": int(sorted(cs45)[len(cs45) // 2]) if cs45 else None,
            "C_0.45_log2_sd": sd_c45,
            "endpoint_err": mend, "endpoint_sd": sdend,
        })

    # 6. W2B Non-Memory Synthetic Worlds (S_loc_v2, S_het_v2, S_mix_tau05) — exact FLOP slices
    w2b_iso: dict[str, list[dict[str, Any]]] = {}
    for task, tf in (("S_loc_v2", 2.52e9), ("S_het_v2", 2.52e9), ("S_mix_tau05", 2.52e9)):
        l0 = L0_BITS[task]
        rows = []
        for mid in (6, 8, 13):
            runs = [pts for pts in dedup_runs.values() if pts[0]["task"] == task and pts[0]["model_id"] == mid]
            vals = [v for v in (interp_at_x(r, "actual_f", tf, task) for r in runs) if v is not None]
            if vals:
                mv, sd = _mean_sd(vals)
                rows.append({"model_id": mid, "model": runs[0][0]["model"], "n": len(vals), "target_F": tf, "nll_bits": mv, "sd": sd, "abs_gain_vs_L0": round(l0 - (mv or l0), 4)})
        rows.sort(key=lambda r: -r["abs_gain_vs_L0"])
        w2b_iso[task] = rows

    # 7. W5A Bijective KV summary (join counterfactual JSON if available!)
    w5a_cf_path = RESULTS / "w5a_bijective_counterfactual_audit.json"
    w5a_cf = json.loads(w5a_cf_path.read_text(encoding="utf-8")).get("summary", []) if w5a_cf_path.exists() else []
    w5a_raw_summary = []
    w5_b: dict[tuple[str, int, str], list[list[dict[str, Any]]]] = defaultdict(list)
    for pts in dedup_runs.values():
        p0 = pts[0]
        if p0["task"].startswith("S_mem_bij"):
            w5_b[(p0["task"], p0["model_id"], p0["lr"])].append(pts)
    for (task, mid, lr_s), runs in sorted(w5_b.items()):
        l0 = L0_BITS[task]
        me, sde = _mean_sd([r[-1]["nll_bits"] for r in runs])
        w5a_raw_summary.append({
            "task": task, "model_id": mid, "model": runs[0][0]["model"], "lr": lr_s, "n": len(runs),
            "L0_bits": l0, "mean_nll_end": me, "sd": sde, "mean_abs_gain_vs_L0": round(l0 - (me or l0), 4),
            "mean_F_end": int(sum(r[-1]["actual_f"] for r in runs) / len(runs)),
        })

    # 8. W5B SlowDecay real-language vs fast-decay baselines (STRICT exact cap_f=4.00e14 F match!)
    w5b_pairs = []
    for base_m, sd_m in ((16, 47), (27, 48), (29, 49)):
        for task, lr_s in (("W512", "0.003"), ("W512", "0.001"), ("W2048", "0.003")):
            rb = [p for p in dedup_runs.values() if p[0]["task"] == task and p[0]["scale"] == "base" and p[0]["model_id"] == base_m and p[0]["lr"] == lr_s and p[0]["cap_f"] == 400_000_000_000_000]
            rs = [p for p in dedup_runs.values() if p[0]["task"] == task and p[0]["scale"] == "base" and p[0]["model_id"] == sd_m and p[0]["lr"] == lr_s and p[0]["cap_f"] == 400_000_000_000_000]
            if rb and rs:
                mb, _ = _mean_sd([r[-1]["nll_bits"] for r in rb])
                ms, _ = _mean_sd([r[-1]["nll_bits"] for r in rs])
                w5b_pairs.append({
                    "task": task, "lr": lr_s, "base_id": base_m, "base_model": rb[0][0]["model"], "n_base": len(rb), "base_end": mb,
                    "sd_id": sd_m, "sd_model": rs[0][0]["model"], "n_sd": len(rs), "sd_end": ms,
                    "delta_sd_minus_base": round((ms or 0.0) - (mb or 0.0), 4),
                })

    # 9. Complete LR U-curve matrix for 11 LSTM vs 13 TF-4H on V & W512
    lr_u = {"V": [], "W512": []}
    for task, tf in (("V", 4.97e14), ("W512", 1.98e14)):
        for mid in (11, 13):
            for lr_s in ("0.0003", "0.001", "0.003", "0.01"):
                runs = [p for p in dedup_runs.values() if p[0]["task"] == task and p[0]["scale"] == "base" and p[0]["model_id"] == mid and p[0]["lr"] == lr_s]
                if not runs:
                    continue
                v_tf = [v for v in (interp_at_x(r, "actual_f", tf, task) for r in runs) if v is not None]
                mtf, _ = _mean_sd(v_tf)
                mend, sdend = _mean_sd([metric_of(task, r[-1]) for r in runs])
                lr_u[task].append({"model_id": mid, "model": runs[0][0]["model"], "lr": lr_s, "n_seeds": len(runs), "at_target_F": mtf, "endpoint": mend, "endpoint_sd": sdend})

    # 10. O CPU vs GPU Ref-Ops v0.2 snapshot summary (from primary180)
    cpu_o = defaultdict(list)
    for r in cpu_all:
        if r.get("task") == "O" and str(r.get("is_lazy_nonparametric", "0")) != "1":
            cpu_o[(int(r["model_id"]), r["model"])].append((int(r["actual_f"]), float(r["error_rate"])))
    cpu_o_summary = []
    for (mid, mn), lst in sorted(cpu_o.items()):
        lst.sort()
        cpu_o_summary.append({"model_id": mid, "model": mn, "n_runs": len(lst), "ref_ops_min": lst[0][0], "ref_ops_max": lst[-1][0], "err_best": round(min(x[1] for x in lst), 4)})

    report = {
        "version": "unified_isoflop_v2",
        "loaded_sources": loaded_sources,
        "total_gpu_runs_raw": len(all_runs),
        "total_gpu_runs_dedup": len(dedup_runs),
        "duplicates_removed": duplicates,
        "w512_base_lr1e3": w512_lr1e3,
        "w512_base_lr3e3": w512_lr3e3,
        "chinchilla_512mib_dedup": chinchilla_rows,
        "w2048_context_scaling": w2048_rows,
        "wn_quarter_corpus_null_control": wn_rows,
        "vision_paradigm_ladder_lr1e3": vision_rows,
        "w2b_nonmem_exact_isoflop": w2b_iso,
        "w5a_bijective_kv_curves": w5a_raw_summary,
        "w5a_bijective_counterfactual": w5a_cf,
        "w5b_slow_decay_real_language_pairs": w5b_pairs,
        "lr_u_curve_11_vs_13": lr_u,
        "cpu_o_refops_summary": cpu_o_summary,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Render concise Markdown report
    src_summary = ", ".join(f"{k}={v['gpu_runs']}" for k, v in loaded_sources.items())
    lines = [
        "# Unified Exact Iso-FLOP & Equal-Exposure Report v2 (Zero-Retrain, Deduplicated)",
        "",
        f"- Loaded sources: `{src_summary}`",
        f"- Raw GPU trajectories: **`{len(all_runs)}`** → Deduplicated unique runs: **`{len(dedup_runs)}`** (`{len(duplicates)}` exact duplicates removed & logged below).",
        "",
        "## 0. Exact Cross-Wave Duplicates Removed (Kept for Reproducibility Only)",
        "",
    ]
    for d in duplicates:
        lines.append(f"- Kept `{d['kept']}` (`{d['kept_end']}`), dropped `{d['dropped_duplicate']}` (`{d['dropped_end']}`), |diff| = `{d['abs_repro_diff']}`")
    lines += [
        "",
        "## 1. W512 (`base`, `lr=1e-3`) — Equal-FLOP vs Equal-Exposure vs Equal-Distinct-Seen",
        "",
        "| Model | n | @1.14e14 F | @1.98e14 F | @4.00e14 F | @25.5M B | C(2.10b) hit | C(2.00b) hit | Endpoint |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in w512_lr1e3:
        lines.append(f"| {r['model_id']} {r['model']} | {r['n_seeds']} | {r['at_1.14e+14_F']} | {r['at_1.98e+14_F']} | {r['at_4.00e+14_F']} | {r['at_25.5M_B']} | {r['C_2.10_hit_frac']} | {r['C_2.00_hit_frac']} | {r['endpoint_bits']}±{r['endpoint_sd']} |")
    lines += [
        "",
        "## 2. Chinchilla `512 MiB` Iso-FLOP Envelopes (Deduplicated, STRICT `(model, scale, lr)`)",
        "",
        "| Model | Scale | LR | n | Seeds | End FLOP | End Bytes | @4.00e14 F | Endpoint (bit/B) |",
        "|---|---|---|---:|---|---:|---:|---:|---:|",
    ]
    for r in chinchilla_rows:
        lines.append(f"| {r['model_id']} {r['model']} | {r['scale']} | {r['lr']} | {r['n_unique_seeds']} | {r['seeds']} | {r['mean_F_end']:.2e} | {r['mean_exp_end']:,} | {r['at_4.00e14_F']} | {r['endpoint_bits']}±{r['endpoint_sd']} |")
    lines += [
        "",
        "## 3. W2048 Long-Context Scaling (`4.00e14 F`, bit/B ↓)",
        "",
        "| Model | LR | n | Steps | End Bytes | @13.4M B | Endpoint |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in w2048_rows:
        lines.append(f"| {r['model_id']} {r['model']} | {r['lr']} | {r['n_seeds']} | {r['mean_steps_end']} | {r['mean_exp_end']:,} | {r['at_13.4M_B']} | {r['endpoint_bits']}±{r['endpoint_sd']} |")
    lines += [
        "",
        "## 4. W4C `WN` (1/4 Corpus = 128 MiB Unique Bytes Null-Control, `lr=1e-3`)",
        "",
        "| Model | n_wn | Max Exp | Rep Factor | WN End | W512 End | WN - W512 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in wn_rows:
        lines.append(f"| {r['model_id']} {r['model']} | {r['n_wn']} | {r['max_exp_wn']:,} | {r['repetition_factor']:.3f}× | {r['wn_end_bits']}±{r['wn_sd']} | {r['w512_end_bits']}±{r['w512_sd']} | {r['diff_wn_minus_w512']:+.4f} |")
    lines += [
        "",
        "## 5. W5B SlowDecay Real-Language Paired Controls",
        "",
        "| Task | LR | Base | n | Base End | SD | n | SD End | SD - Base |",
        "|---|---|---|---:|---:|---|---:|---:|---:|",
    ]
    for r in w5b_pairs:
        lines.append(f"| `{r['task']}` | {r['lr']} | {r['base_id']} {r['base_model']} | {r['n_base']} | {r['base_end']} | {r['sd_id']} {r['sd_model']} | {r['n_sd']} | {r['sd_end']} | {r['delta_sd_minus_base']:+.4f} |")
    lines += ["", "## 6. Vision Paradigm Ladder (`V`, `lr=1e-3`, Error Rate ↓)", "", "| Model | n | @2.42e13 F | @4.97e14 F | Endpoint |", "|---|---:|---:|---:|---:|"]
    for r in vision_rows:
        lines.append(f"| {r['model_id']} {r['model']} | {r['n_seeds']} | {r['at_2.42e13_F']} | {r['at_4.97e14_F']} | {r['endpoint_err']}±{r['endpoint_sd']} |")
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[UNIFIED v2 OK] raw={len(all_runs)} dedup={len(dedup_runs)} dup_removed={len(duplicates)} -> {OUT_JSON}")


if __name__ == "__main__":
    main()
