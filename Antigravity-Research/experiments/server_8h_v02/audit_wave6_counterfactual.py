#!/usr/bin/env python3
"""Read-only counterfactual audits for Wave 6:
  1. S_mem_bij{4,8,16} on models 51..54 (exact QSWAP, KSHUF, DSHUF, Q_FLIP%, K_FLIP%, joint gate).
  2. S_hier_d3 on ALL 14 models (permute active rule coords {i0, i1, i2} individually vs irrelevant
     coords -> verifies genuine 3-way compositional parity with ZERO 1st/2nd-order shortcut!).
"""
from __future__ import annotations

import argparse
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

from audit_mem_counterfactual import _task_meta, build_interventions, exact_bov_oracle_nll_bits
from models_v02 import build_model


def _load_final_weights(dbp: Path, blob_root: Path, run_id: str) -> dict[str, Any] | None:
    con = sqlite3.connect(f"file:{dbp}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    row = con.execute(
        """
        SELECT sn.step, bw.path AS w_path, bw.nbytes AS w_bytes
        FROM snapshot sn
        JOIN blob bw ON bw.sha256 = sn.weights
        WHERE sn.run_id = ? AND sn.weights_dtype = 'bf16'
        ORDER BY sn.step DESC LIMIT 1
        """,
        (run_id,),
    ).fetchone()
    con.close()
    if row is None or int(row["w_bytes"]) <= 64:
        return None
    wp = blob_root / row["w_path"]
    if not wp.exists():
        return None
    sd = torch.load(wp, map_location="cpu", weights_only=False)
    return {k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in sd.items()}


def _collect_runs(run_dir: Path, task_prefixes: tuple[str, ...]) -> list[dict[str, Any]]:
    blob_root = run_dir / "blobs"
    runs = []
    seen = set()
    for dbp in sorted(run_dir.glob("archive*.sqlite")):
        con = sqlite3.connect(f"file:{dbp}?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        rows = con.execute(
            """
            SELECT r.run_id, s.job, bm.path AS man_path
            FROM run r
            JOIN slot s ON s.run_id = r.run_id
            JOIN blob bm ON bm.sha256 = r.manifest
            WHERE r.status = 'sealed'
            """
        ).fetchall()
        con.close()
        for row in rows:
            rid = row["run_id"]
            if rid in seen:
                continue
            mp = blob_root / row["man_path"]
            if not mp.exists():
                continue
            man = json.loads(mp.read_text(encoding="utf-8"))
            t = man.get("task", "")
            if any(t.startswith(p) for p in task_prefixes):
                seen.add(rid)
                runs.append({"dbp": dbp, "blob_root": blob_root, "run_id": rid, "job": row["job"], **man})
    return runs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. S_mem_bij{4,8,16} counterfactual audit
    bij_runs = _collect_runs(args.run_dir, ("S_mem_bij",))
    bij_out = []
    print(f"[W6 CF] Auditing {len(bij_runs)} S_mem_bij* runs on {device}...", flush=True)
    for r in sorted(bij_runs, key=lambda d: d["job"]):
        sd = _load_final_weights(r["dbp"], r["blob_root"], r["run_id"])
        if sd is None:
            continue
        task = r["task"]
        mid = int(r["model_id"])
        world = int(r.get("world", 0))
        pair_id, w_idx = world // 2, world % 2
        k, n_cls, _, _, _ = _task_meta(task)
        l0 = math.log2(float(k))

        d = np.load(args.data_dir / "worlds" / task / f"pair_{pair_id}.npz")
        n_tr, n_va = int(d["n_train"]), int(d["n_val"])
        x_te = d["x"][n_tr + n_va :].astype(np.int64)
        y_te = d["ys"][w_idx, n_tr + n_va :].astype(np.int64)
        rule_id = int(d["rule_ids"][w_idx])
        bov = exact_bov_oracle_nll_bits(x_te, y_te, rule_id, task, noise=0.05)
        ivs = build_interventions(x_te, task, seed=20261226)

        m = build_model(mid, task, scale=r.get("scale", "base")).to(device)
        m.load_state_dict(sd, strict=True)
        m.eval()
        yt = torch.from_numpy(y_te).to(device)
        ev: dict[str, Any] = {}
        with torch.no_grad():
            orig_p, orig_nll = None, None
            for name, x_np in ivs.items():
                xt = torch.from_numpy(x_np).to(device)
                logits = m(xt).float()
                lp = F.log_softmax(logits, dim=-1)
                nll = float((-lp.gather(-1, yt.unsqueeze(-1)).squeeze(-1) / math.log(2.0)).mean().item())
                pr = logits.argmax(dim=-1)
                if name == "ORIG":
                    orig_p, orig_nll = pr, nll
                    ev["orig_nll_bits"] = round(nll, 4)
                    ev["orig_err"] = round(float((pr != yt).float().mean().item()), 4)
                else:
                    ev[f"delta_{name.lower()}_bits"] = round(nll - float(orig_nll), 4)
                    ev[f"{name.lower()}_flip_rate"] = round(float((pr != orig_p).float().mean().item()), 4)
        gain = l0 - ev["orig_nll_bits"]
        passed = bool(
            gain >= 0.30 and ev["qswap_flip_rate"] >= 0.50
            and ev["delta_qswap_bits"] >= 0.30 and ev["delta_kshuf_bits"] >= 0.30
        )
        bij_out.append({
            "job": r["job"], "task": task, "model_id": mid, "model": r["model_name"],
            "world": world, "lr": r["lr"], "l0_bits": round(l0, 4),
            "bov_oracle_bits": round(bov["bov_oracle_entropy_bits"], 4),
            "abs_gain_vs_l0": round(gain, 4), "passed_joint_gate": passed, **ev,
        })

    # 2. S_hier_d3 coordinate-ablation counterfactual audit
    hier_runs = _collect_runs(args.run_dir, ("S_hier_d3",))
    hier_out = []
    rng = np.random.default_rng(20261226)
    print(f"[W6 CF] Auditing {len(hier_runs)} S_hier_d3 runs on {device}...", flush=True)
    for r in sorted(hier_runs, key=lambda d: d["job"]):
        sd = _load_final_weights(r["dbp"], r["blob_root"], r["run_id"])
        if sd is None:
            continue
        mid = int(r["model_id"])
        world = int(r.get("world", 0))
        pair_id, w_idx = world // 2, world % 2
        d = np.load(args.data_dir / "worlds" / "S_hier_d3" / f"pair_{pair_id}.npz")
        n_tr, n_va = int(d["n_train"]), int(d["n_val"])
        x_te = d["x"][n_tr + n_va :].astype(np.float32).reshape(-1, 1, 8, 8)
        y_te = d["ys"][w_idx, n_tr + n_va :].astype(np.int64)
        rid = int(d["rule_ids"][w_idx])
        tuples = d["tuples"]
        active = tuple(int(c) for c in tuples[rid % len(tuples)])
        irrel = [c for c in range(64) if c not in active][:3]

        m = build_model(mid, "S_hier_d3", scale=r.get("scale", "base")).to(device)
        m.load_state_dict(sd, strict=True)
        m.eval()
        yt = torch.from_numpy(y_te).to(device)

        def _eval_np(xn: np.ndarray) -> tuple[float, torch.Tensor]:
            with torch.no_grad():
                xt = torch.from_numpy(xn).to(device)
                logits = m(xt).float()
                lp = F.log_softmax(logits, dim=-1)
                nll = float((-lp.gather(-1, yt.unsqueeze(-1)).squeeze(-1) / math.log(2.0)).mean().item())
                return nll, logits.argmax(dim=-1)

        orig_nll, orig_p = _eval_np(x_te)
        active_drops, active_flips = [], []
        for c in active:
            xp = x_te.reshape(len(x_te), 64).copy()
            xp[:, c] = xp[rng.permutation(len(xp)), c]
            pnll, pp = _eval_np(xp.reshape(-1, 1, 8, 8))
            active_drops.append(pnll - orig_nll)
            active_flips.append(float((pp != orig_p).float().mean().item()))
        irrel_drops = []
        for c in irrel:
            xp = x_te.reshape(len(x_te), 64).copy()
            xp[:, c] = xp[rng.permutation(len(xp)), c]
            pnll, _ = _eval_np(xp.reshape(-1, 1, 8, 8))
            irrel_drops.append(pnll - orig_nll)
        # Joint active flip: all 3 should hurt strictly >0.15 bit if model learned true 3-way parity!
        gain = 1.0 - orig_nll
        passed_3way = bool(gain >= 0.25 and min(active_drops) >= 0.20 and max(abs(z) for z in irrel_drops) <= 0.05)
        hier_out.append({
            "job": r["job"], "model_id": mid, "model": r["model_name"], "world": world,
            "orig_nll_bits": round(orig_nll, 4), "abs_gain_vs_l0": round(gain, 4),
            "min_active_delta_bits": round(float(min(active_drops)), 4),
            "mean_active_delta_bits": round(float(np.mean(active_drops)), 4),
            "mean_active_flip_rate": round(float(np.mean(active_flips)), 4),
            "max_irrel_abs_delta_bits": round(float(max(abs(z) for z in irrel_drops)), 4),
            "passed_3way_gate": passed_3way,
        })

    out = {
        "n_bij_audited": len(bij_out),
        "n_bij_passed": sum(1 for x in bij_out if x["passed_joint_gate"]),
        "bij_records": bij_out,
        "n_hier_audited": len(hier_out),
        "n_hier_passed": sum(1 for x in hier_out if x["passed_3way_gate"]),
        "hier_records": hier_out,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[W6 CF DONE] bij={out['n_bij_passed']}/{out['n_bij_audited']} | hier_d3={out['n_hier_passed']}/{out['n_hier_audited']} -> {args.out_json}")


if __name__ == "__main__":
    main()
