#!/usr/bin/env python3
"""Read-only counterfactual shortcut auditor for working-memory checkpoints (S_mem_* / S_mem_bij*).

Loads final bf16 weights of every sealed run in --run-dir matching --tasks and evaluates on
the exact held-out test split under four causal interventions:
  - ORIG  : unmodified x_te
  - QSWAP : replace query_key (pos 126 for S_mem_v2/S_mem_k*, pos 127 for S_mem_bij*) with (q + 1) % K
            (keeps value multiset {v_j} identical!)
  - KSHUF : randomly permute keys at 2*j while keeping values at 2*j+1 and query_key fixed
            (breaks key-value binding while keeping value multiset {v_j} identical!)
  - DSHUF : randomly permute distractor tokens only (control for distractor invariance)

Also computes the exact shift-aware Bag-of-Values oracle entropy `bov_oracle_bits`:
  - For S_mem_v2 / S_mem_k* (sampling with replacement): exact empirical posterior predictive
    entropy given (multiset of values {v_j}, exact world shift_w, symmetric noise=0.05).
  - For S_mem_bij* (bijection without replacement): mathematically log2(K) exact!

Pass gate for GENUINE query-key binding:
  abs_gain_vs_L0 >= 0.30 AND q_flip_rate >= 0.50 AND delta_qswap_bits >= 0.30 AND delta_kshuf_bits >= 0.30
"""
from __future__ import annotations

import argparse
import io
import json
import math
import sqlite3
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from models_v02 import build_model
from runner_v02 import get_model_name


def _task_meta(task: str) -> tuple[int, int, int, int, int]:
    """Return (K, n_classes, q_pos, d_start, d_end)."""
    if task == "S_mem_v2" or task == "S_mem":
        return 16, 16, 126, 32, 126
    if task.startswith("S_mem_k"):
        k = int(task[len("S_mem_k") :])
        return k, 16, 126, 2 * k, 126
    if task.startswith("S_mem_bij"):
        k = int(task[len("S_mem_bij") :])
        return k, k, 127, 2 * k, 127
    raise ValueError(f"Unsupported memory task: {task}")


def exact_bov_oracle_nll_bits(
    x_te: np.ndarray,
    y_te: np.ndarray,
    rule_id: int,
    task: str,
    noise: float = 0.05,
) -> dict[str, float]:
    """Exact shift-aware Bag-of-Values oracle NLL (ignores query_key and keys completely).

    Under rule (offset_w, shift_w):
      y = (v_{(q + offset_w) % K} + shift_w) % n_classes   (with symmetric channel noise).
    A BoV oracle that knows the exact world shift_w and the multiset of values {v_0..v_{K-1}}
    (but NOT query_key or which key maps to which value) predicts:
      P(y = c) = noise/(C-1) + (1 - noise - noise/(C-1)) * count_j[(v_j + shift_w) % C == c] / K.
    """
    k, n_cls, _, _, _ = _task_meta(task)
    shift_w = int(rule_id) % n_cls
    vals = x_te[:, 1 : 2 * k : 2] - 16  # [N, K]
    shifted = (vals + shift_w) % n_cls
    n = x_te.shape[0]
    p = np.full((n, n_cls), noise / float(n_cls - 1), dtype=np.float64)
    coef = (1.0 - noise) - (noise / float(n_cls - 1))
    # Accumulate uniform mass 1/K per pair position
    inv_k = 1.0 / float(k)
    for j in range(k):
        p[np.arange(n), shifted[:, j]] += coef * inv_k
    p = np.clip(p, 1e-12, 1.0)
    ent = float(np.mean(-np.sum(p * np.log2(p), axis=-1)))
    nll_y = float(np.mean(-np.log2(p[np.arange(n), y_te])))
    return {"bov_oracle_entropy_bits": ent, "bov_oracle_nll_bits": nll_y, "shift_w": shift_w}


def build_interventions(
    x_te_np: np.ndarray,
    task: str,
    seed: int = 20261226,
) -> dict[str, np.ndarray]:
    k, _, q_pos, d_start, d_end = _task_meta(task)
    rng = np.random.default_rng(seed)
    n = x_te_np.shape[0]

    # QSWAP: shift query_key by +1 mod K (exact same value multiset!)
    x_qswap = x_te_np.copy()
    x_qswap[:, q_pos] = (x_qswap[:, q_pos] + 1) % k

    # KSHUF: permute key positions 2*j (values at 2*j+1 untouched, query_key untouched!)
    x_kshuf = x_te_np.copy()
    if k > 1:
        k_cols = np.array([2 * j for j in range(k)], dtype=np.int64)
        for i in range(n):
            perm = rng.permutation(k)
            while np.array_equal(perm, np.arange(k)):
                perm = rng.permutation(k)
            x_kshuf[i, k_cols] = x_te_np[i, k_cols[perm]]

    # DSHUF: permute distractor tokens only
    x_dshuf = x_te_np.copy()
    d_len = d_end - d_start
    if d_len > 1:
        for i in range(n):
            perm = rng.permutation(d_len)
            x_dshuf[i, d_start:d_end] = x_te_np[i, d_start + perm]

    return {"ORIG": x_te_np, "QSWAP": x_qswap, "KSHUF": x_kshuf, "DSHUF": x_dshuf}


def _eval_logits(
    model: torch.nn.Module,
    x_np: np.ndarray,
    y_np: np.ndarray,
    device: torch.device,
    bs: int = 256,
) -> tuple[float, np.ndarray]:
    xt = torch.from_numpy(x_np.astype(np.int64))
    yt = torch.from_numpy(y_np.astype(np.int64))
    nlls = []
    preds = []
    use_bf16 = device.type == "cuda"
    with torch.no_grad():
        for i in range(0, len(xt), bs):
            xb = xt[i : i + bs].to(device)
            yb = yt[i : i + bs].to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(xb)
            lf = logits.float()
            lp = F.log_softmax(lf, dim=-1)
            nll = -lp.gather(-1, yb.unsqueeze(-1)).squeeze(-1) / math.log(2.0)
            nlls.append(nll.cpu().numpy())
            preds.append(lf.argmax(dim=-1).cpu().numpy())
    return float(np.mean(np.concatenate(nlls))), np.concatenate(preds)


def _find_sealed_runs(run_dir: Path, task_filter: set[str]) -> list[dict[str, Any]]:
    blob_root = run_dir / "blobs"
    found: list[dict[str, Any]] = []
    seen_jobs: set[tuple[str, str]] = set()
    for db_p in sorted(run_dir.glob("archive_*.sqlite")):
        con = sqlite3.connect(f"file:{db_p}?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        try:
            rows = con.execute(
                """
                SELECT sl.protocol, sl.job, r.run_id, bm.path AS man_path
                FROM slot sl
                JOIN run r ON r.run_id = sl.run_id
                JOIN blob bm ON bm.sha256 = r.manifest
                WHERE r.status = 'sealed'
                ORDER BY sl.job
                """
            ).fetchall()
            for row in rows:
                man = json.loads((blob_root / row["man_path"]).read_text(encoding="utf-8"))
                task = str(man.get("task", ""))
                if task not in task_filter:
                    continue
                key = (row["protocol"], row["job"])
                if key in seen_jobs:
                    continue
                seen_jobs.add(key)
                snap = con.execute(
                    """
                    SELECT s.step, s.actual_f, s.weights_dtype, bw.path AS w_path
                    FROM snapshot s
                    JOIN blob bw ON bw.sha256 = s.weights
                    WHERE s.run_id = ? AND s.weights_dtype != 'sparse_ref'
                    ORDER BY s.step DESC LIMIT 1
                    """,
                    (row["run_id"],),
                ).fetchone()
                if snap is None:
                    continue
                found.append({
                    "db": db_p.name,
                    "protocol": row["protocol"],
                    "job": row["job"],
                    "run_id": row["run_id"],
                    "task": task,
                    "model_id": int(man["model_id"]),
                    "model": get_model_name(int(man["model_id"])),
                    "scale": str(man.get("scale", "base")),
                    "seed": int(man.get("seed", 0)),
                    "world": int(man.get("world", 0)),
                    "lr": float(man.get("lr", 0.0)),
                    "final_step": int(snap["step"]),
                    "final_actual_f": int(snap["actual_f"]),
                    "weights_dtype": str(snap["weights_dtype"]),
                    "weights_path": str(blob_root / snap["w_path"]),
                })
        finally:
            con.close()
    return found


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--tasks", type=str, required=True, help="Comma-separated memory tasks")
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    if args.device == "auto":
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(args.device)

    task_filter = {t.strip() for t in args.tasks.split(",") if t.strip()}
    runs = _find_sealed_runs(args.run_dir, task_filter)
    if args.limit > 0:
        runs = runs[: args.limit]
    print(f"[CF-AUDIT] Found {len(runs)} sealed runs in {args.run_dir} for tasks={sorted(task_filter)} on dev={dev}", flush=True)

    data_cache: dict[tuple[str, int], dict[str, Any]] = {}
    results: list[dict[str, Any]] = []
    for idx, r in enumerate(runs):
        task = r["task"]
        world = r["world"]
        ckey = (task, world)
        if ckey not in data_cache:
            pid = world // 2
            w_idx = world % 2
            d = np.load(args.data_dir / "worlds" / task / f"pair_{pid}.npz")
            n_tr, n_va = int(d["n_train"]), int(d["n_val"])
            x_te = d["x"][n_tr + n_va :].astype(np.int64)
            y_te = d["ys"][w_idx, n_tr + n_va :].astype(np.int64)
            rid = int(d["rule_ids"][w_idx])
            data_cache[ckey] = {
                "x_te": x_te,
                "y_te": y_te,
                "rule_id": rid,
                "interventions": build_interventions(x_te, task, seed=20261226 + pid * 10 + w_idx),
                "bov": exact_bov_oracle_nll_bits(x_te, y_te, rid, task, noise=0.05),
            }
        dc = data_cache[ckey]
        k, n_cls, _, _, _ = _task_meta(task)
        l0_bits = math.log2(float(n_cls))

        model = build_model(r["model_id"], task, scale=r["scale"]).to(dev)
        raw = Path(r["weights_path"]).read_bytes()
        sd = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False)
        model.load_state_dict(sd)
        model.eval()

        nll_o, p_o = _eval_logits(model, dc["interventions"]["ORIG"], dc["y_te"], dev)
        nll_q, p_q = _eval_logits(model, dc["interventions"]["QSWAP"], dc["y_te"], dev)
        nll_k, p_k = _eval_logits(model, dc["interventions"]["KSHUF"], dc["y_te"], dev)
        nll_d, p_d = _eval_logits(model, dc["interventions"]["DSHUF"], dc["y_te"], dev)
        del model

        acc_o = float(np.mean(p_o == dc["y_te"]))
        q_flip = float(np.mean(p_o != p_q))
        k_flip = float(np.mean(p_o != p_k))
        d_flip = float(np.mean(p_o != p_d))
        dq = nll_q - nll_o
        dk = nll_k - nll_o
        dd = nll_d - nll_o
        abs_gain = l0_bits - nll_o
        genuine = bool(abs_gain >= 0.30 and q_flip >= 0.50 and dq >= 0.30 and (k == 1 or dk >= 0.30))

        rec = {
            **{kk: r[kk] for kk in ("protocol", "job", "run_id", "task", "model_id", "model", "scale", "seed", "world", "lr", "final_step", "final_actual_f")},
            "K": k,
            "n_classes": n_cls,
            "L0_bits": round(l0_bits, 4),
            "rule_id": dc["rule_id"],
            "bov_oracle_entropy_bits": round(dc["bov"]["bov_oracle_entropy_bits"], 4),
            "bov_oracle_nll_bits": round(dc["bov"]["bov_oracle_nll_bits"], 4),
            "nll_orig": round(nll_o, 4),
            "nll_qswap": round(nll_q, 4),
            "nll_kshuf": round(nll_k, 4),
            "nll_dshuf": round(nll_d, 4),
            "delta_qswap_bits": round(dq, 4),
            "delta_kshuf_bits": round(dk, 4),
            "delta_dshuf_bits": round(dd, 4),
            "abs_gain_vs_L0": round(abs_gain, 4),
            "acc_orig": round(acc_o, 4),
            "q_flip_rate": round(q_flip, 4),
            "k_flip_rate": round(k_flip, 4),
            "d_flip_rate": round(d_flip, 4),
            "genuine_kv_binding": genuine,
        }
        results.append(rec)
        if (idx + 1) % 16 == 0 or idx + 1 == len(runs):
            print(f"  [{idx+1}/{len(runs)}] {r['job']} orig={nll_o:.3f} bov={rec['bov_oracle_nll_bits']:.3f} dq={dq:+.3f} dk={dk:+.3f} qflip={q_flip:.3f} genuine={genuine}", flush=True)

    # Aggregate summary by (task, model_id, scale, lr)
    grouped: dict[tuple[str, int, str, str], list[dict[str, Any]]] = {}
    for rec in results:
        gk = (rec["task"], rec["model_id"], rec["scale"], f"{rec['lr']:.6g}")
        grouped.setdefault(gk, []).append(rec)
    summary = []
    for (task, mid, scale, lr_s), rows in sorted(grouped.items()):
        n = len(rows)
        summary.append({
            "task": task, "model_id": mid, "model": rows[0]["model"], "scale": scale, "lr": lr_s, "n": n,
            "L0_bits": rows[0]["L0_bits"],
            "mean_bov_nll": round(sum(x["bov_oracle_nll_bits"] for x in rows) / n, 4),
            "mean_nll_orig": round(sum(x["nll_orig"] for x in rows) / n, 4),
            "mean_abs_gain_vs_L0": round(sum(x["abs_gain_vs_L0"] for x in rows) / n, 4),
            "mean_delta_qswap": round(sum(x["delta_qswap_bits"] for x in rows) / n, 4),
            "mean_delta_kshuf": round(sum(x["delta_kshuf_bits"] for x in rows) / n, 4),
            "mean_delta_dshuf": round(sum(x["delta_dshuf_bits"] for x in rows) / n, 4),
            "mean_q_flip": round(sum(x["q_flip_rate"] for x in rows) / n, 4),
            "mean_k_flip": round(sum(x["k_flip_rate"] for x in rows) / n, 4),
            "mean_acc_orig": round(sum(x["acc_orig"] for x in rows) / n, 4),
            "n_genuine_pass": sum(1 for x in rows if x["genuine_kv_binding"]),
        })

    out = {
        "run_dir": str(args.run_dir),
        "tasks": sorted(task_filter),
        "n_checkpoints_audited": len(results),
        "n_genuine_pass_total": sum(1 for x in results if x["genuine_kv_binding"]),
        "gate": "abs_gain_vs_L0 >= 0.30 AND q_flip_rate >= 0.50 AND delta_qswap_bits >= 0.30 AND (K==1 OR delta_kshuf_bits >= 0.30)",
        "summary": summary,
        "checkpoints": results,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[CF-AUDIT DONE] {len(results)} ckpts, genuine_pass={out['n_genuine_pass_total']} -> {args.out_json}")


if __name__ == "__main__":
    main()
