#!/usr/bin/env python3
"""Wave 6 Extra 40-Core CPU Suite (zero GPU contention):
  1. High-resolution S_mem_bij{4,8,16} emergence curves on ALL real bf16 checkpoints of 47/48/49/44.
  2. Raw-3072 V vs VP classical ML check (H-GBDT, RF, Linear-SVM, NB at n=2048, 8192).
  3. S_hier_d3 classical capacity & sample-size scaling (H-GBDT leaves 7/15/31/63, n=128..8192).
"""
from __future__ import annotations

import os
for _ev in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_ev] = "1"

import argparse
import json
import math
import sqlite3
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from audit_mem_counterfactual import build_interventions
from flop_accounting_v02 import cpu_classic_ops_audit
from models_v02 import GatedDeltaNetBlock, SelectiveSSMBlock, build_model


def _fit_extra(args: tuple[Any, ...]) -> dict[str, Any]:
    kind, task, model_name, n_train, cfg, seed, data_dir_s = args
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import log_loss
    from sklearn.naive_bayes import GaussianNB
    from sklearn.svm import LinearSVC

    data_dir = Path(data_dir_s)
    rng = np.random.default_rng(seed)
    t0 = time.time()
    if kind == "raw_vis":
        d = np.load(data_dir / "cifar10_v.npz")
        xa, ya = d["x_tr"].astype(np.float32), d["y_tr"].astype(np.int64)
        xt, yt = d["x_te"].astype(np.float32)[:2048], d["y_te"].astype(np.int64)[:2048]
        if task == "VP":
            perm = np.load(data_dir / "vp_perm_708.npy")
            xa = xa.reshape(len(xa), 3, 1024)[:, :, perm].reshape(-1, 3072)
            xt = xt.reshape(len(xt), 3, 1024)[:, :, perm].reshape(-1, 3072)
        else:
            xa = xa.reshape(len(xa), 3072)
            xt = xt.reshape(len(xt), 3072)
        idx = rng.permutation(len(xa))[:n_train]
        x_tr, y_tr = xa[idx], ya[idx]
        n_cls = 10
        if model_name == "RF":
            est = RandomForestClassifier(n_estimators=100, max_features="sqrt", random_state=seed, n_jobs=1)
            mid = 37
        elif model_name == "H-GBDT":
            est = HistGradientBoostingClassifier(max_iter=80, max_leaf_nodes=15, learning_rate=0.1, early_stopping=False, random_state=seed)
            mid = 4
        elif model_name == "Linear-SVM":
            est = LinearSVC(C=1.0, max_iter=1500, random_state=seed)
            mid = 2
        else:
            est = GaussianNB(var_smoothing=1e-9)
            mid = 39
        est.fit(x_tr, y_tr)
        err = float(np.mean(est.predict(xt) != yt))
        nll = None
        if hasattr(est, "predict_proba"):
            nll = float(log_loss(yt, est.predict_proba(xt), labels=list(range(n_cls))) / math.log(2.0))
        ops = cpu_classic_ops_audit(mid, len(x_tr), x_tr.shape[1], n_cls, est=est)
        return {"kind": kind, "task": task, "model": model_name, "n_train": n_train, "seed": seed, "err": round(err, 5), "nll_bits": round(nll, 5) if nll is not None else None, "ref_ops_v02": ops["ref_ops_v02"], "wall_s": round(time.time() - t0, 2)}

    # S_hier_d3 scaling
    world = cfg["world"]
    d = np.load(data_dir / "worlds" / "S_hier_d3" / f"pair_{world // 2}.npz")
    n_tr_tot, n_va = int(d["n_train"]), int(d["n_val"])
    xa = d["x"].astype(np.float32).reshape(len(d["x"]), -1)
    ya = d["ys"][world % 2].astype(np.int64)
    idx = rng.permutation(n_tr_tot)[: min(n_train, n_tr_tot)]
    x_tr, y_tr = xa[idx], ya[idx]
    xt, yt = xa[n_tr_tot + n_va :], ya[n_tr_tot + n_va :]
    if model_name == "H-GBDT":
        est = HistGradientBoostingClassifier(max_iter=cfg["max_iter"], max_leaf_nodes=cfg["leaves"], learning_rate=0.1, early_stopping=False, random_state=seed)
        mid = 4
    elif model_name == "RF":
        est = RandomForestClassifier(n_estimators=200, max_features="sqrt", random_state=seed, n_jobs=1)
        mid = 37
    else:
        est = LogisticRegression(max_iter=500, random_state=seed)
        mid = 2
    est.fit(x_tr, y_tr)
    err = float(np.mean(est.predict(xt) != yt))
    nll = float(log_loss(yt, est.predict_proba(xt), labels=[0, 1]) / math.log(2.0))
    return {"kind": kind, "task": task, "model": model_name, "cfg": cfg, "n_train": n_train, "seed": seed, "err": round(err, 5), "nll_bits": round(nll, 5), "wall_s": round(time.time() - t0, 2)}


def _full_emergence(args: tuple[dict[str, Any], str]) -> dict[str, Any]:
    rec, data_dir_s = args
    torch.set_num_threads(1)
    d = np.load(Path(data_dir_s) / "worlds" / rec["task"] / f"pair_{rec['world']//2}.npz")
    n_tr, n_va = int(d["n_train"]), int(d["n_val"])
    x_te = d["x"][n_tr + n_va :].astype(np.int64)[:512]
    y_te = torch.from_numpy(d["ys"][rec["world"] % 2, n_tr + n_va :].astype(np.int64)[:512])
    ivs = build_interventions(x_te, rec["task"], seed=20261226)
    m = build_model(rec["model_id"], rec["task"], scale="base")
    m.eval()
    pts = []
    for sn in rec["snaps"]:
        sd = torch.load(sn["w_path"], map_location="cpu", weights_only=False)
        m.load_state_dict({k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in sd.items()}, strict=True)
        m.eval()
        with torch.no_grad():
            res: dict[str, Any] = {"step": sn["step"], "actual_f": sn["actual_f"]}
            op, on = None, None
            for nm, xn in ivs.items():
                lg = m(torch.from_numpy(xn)).float()
                lp = F.log_softmax(lg, dim=-1)
                nll = float((-lp.gather(-1, y_te.unsqueeze(-1)).squeeze(-1) / math.log(2.0)).mean().item())
                pr = lg.argmax(dim=-1)
                if nm == "ORIG":
                    op, on = pr, nll
                    res["orig_nll_bits"] = round(nll, 4)
                else:
                    res[f"delta_{nm.lower()}_bits"] = round(nll - float(on), 4)
                    res[f"{nm.lower()}_flip_rate"] = round(float((pr != op).float().mean().item()), 4)
            # live ret125 + beta
            gr, gb, sr = [], [], []
            hks = []
            for sub in m.modules():
                if isinstance(sub, GatedDeltaNetBlock):
                    def _hg(mod, inp, outp):
                        al = torch.sigmoid(mod.a_proj(mod.ln(inp[0]))).float().mean().item()
                        bt = torch.sigmoid(mod.b_proj(mod.ln(inp[0]))).float().mean().item()
                        gr.append(al ** 125.0); gb.append(bt)
                    hks.append(sub.register_forward_hook(_hg))
                elif isinstance(sub, SelectiveSSMBlock):
                    def _hs(mod, inp, outp):
                        u, _ = mod.in_proj(mod.ln(inp[0])).chunk(2, dim=-1)
                        u = F.silu(mod.dw_conv(u.transpose(1, 2))[..., : inp[0].shape[1]].transpose(1, 2))
                        gm = (torch.sigmoid(mod.dt_proj(u)) * (-0.5)).mean(dim=-1).float().mean().item()
                        sr.append(math.exp(gm * 125.0))
                    hks.append(sub.register_forward_hook(_hs))
            _ = m(torch.from_numpy(x_te[:8]))
            for h in hks:
                h.remove()
            if gr:
                res["gdn_ret125_live"] = round(float(np.mean(gr)), 6)
                res["gdn_beta_mean"] = round(float(np.mean(gb)), 5)
            if sr:
                res["ssm_ret125_live"] = round(float(np.mean(sr)), 6)
            pts.append(res)
    return {"job": rec["job"], "task": rec["task"], "model_id": rec["model_id"], "model": rec["model"], "world": rec["world"], "lr": rec["lr"], "points": pts}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("/root/autodl-tmp/ice-research/run_live/data"))
    ap.add_argument("--w5-dir", type=Path, default=Path("/root/autodl-tmp/ice-research/run_wave5"))
    ap.add_argument("--out-dir", type=Path, default=Path("/root/autodl-tmp/ice-research/run_wave6_cpu"))
    ap.add_argument("--workers", type=int, default=40)
    args = ap.parse_args()
    t0 = time.time()

    jobs: list[tuple[Any, ...]] = []
    # Raw 3072 V vs VP (no PCA!) — keep LinearSVC at n=2048 only (n=8192 d=3072 CPU-bound!)
    for task in ("V", "VP"):
        for mn in ("H-GBDT", "RF", "NB"):
            for n in (2048, 8192):
                for s in (1709, 2713):
                    jobs.append(("raw_vis", task, mn, n, {}, s, str(args.data_dir)))
        for s in (1709, 2713):
            jobs.append(("raw_vis", task, "Linear-SVM", 2048, {}, s, str(args.data_dir)))
    # S_hier_d3 depth/leaf & sample scaling
    for n in (128, 512, 2048, 4096, 8192):
        for w in (0, 1):
            for leaves in (7, 15, 31, 63):
                for mi in (100, 300):
                    jobs.append(("hier_scale", "S_hier_d3", "H-GBDT", n, {"world": w, "leaves": leaves, "max_iter": mi}, 1709, str(args.data_dir)))
            jobs.append(("hier_scale", "S_hier_d3", "RF", n, {"world": w}, 1709, str(args.data_dir)))
            jobs.append(("hier_scale", "S_hier_d3", "LogReg", n, {"world": w}, 1709, str(args.data_dir)))

    # Part B FIRST (fast high-res Wave 5A emergence curves across ALL bf16 checkpoints for 44, 47, 48, 49)
    em_targets = []
    blob_root = args.w5_dir / "blobs"
    for dbp in sorted(args.w5_dir.glob("archive*.sqlite")):
        con = sqlite3.connect(f"file:{dbp}?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        rows = con.execute("SELECT r.run_id, s.job, bm.path AS mp FROM run r JOIN slot s ON s.run_id=r.run_id JOIN blob bm ON bm.sha256=r.manifest WHERE r.status='sealed'").fetchall()
        for row in rows:
            man = json.loads((blob_root / row["mp"]).read_text())
            if man.get("task", "").startswith("S_mem_bij") and int(man.get("model_id", 0)) in (44, 47, 48, 49):
                snaps = con.execute(
                    "SELECT sn.step, sn.actual_f, bw.path AS wp, bw.nbytes FROM snapshot sn JOIN blob bw ON bw.sha256=sn.weights WHERE sn.run_id=? AND sn.weights_dtype='bf16' ORDER BY sn.step ASC",
                    (row["run_id"],),
                ).fetchall()
                em_targets.append({
                    "job": row["job"], "task": man["task"], "model_id": int(man["model_id"]),
                    "model": man["model_name"], "world": int(man.get("world", 0)), "lr": man.get("lr"),
                    "snaps": [{"step": int(s["step"]), "actual_f": int(s["actual_f"]), "w_path": str(blob_root / s["wp"])} for s in snaps if int(s["nbytes"]) > 64],
                })
        con.close()
    print(f"[CPU EXTRA] Part B (FIRST): {len(em_targets)} high-res Wave 5A emergence runs across {args.workers} workers...", flush=True)
    res_b = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for fut in as_completed([ex.submit(_full_emergence, (t, str(args.data_dir))) for t in em_targets]):
            res_b.append(fut.result())
    (args.out_dir / "w6_cpu_highres_emergence.json").write_text(json.dumps({"n_runs": len(res_b), "rows": res_b}, indent=2), encoding="utf-8")
    print(f"[CPU EXTRA] Part B DONE ({len(res_b)} runs, {time.time()-t0:.1f}s)", flush=True)

    print(f"[CPU EXTRA] Part A: {len(jobs)} classical fits across {args.workers} workers...", flush=True)
    res_a = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for fut in as_completed([ex.submit(_fit_extra, j) for j in jobs]):
            res_a.append(fut.result())
    (args.out_dir / "w6_cpu_extra_scaling.json").write_text(json.dumps({"n_fits": len(res_a), "rows": res_a}, indent=2), encoding="utf-8")
    print(f"[CPU EXTRA ALL DONE] Part A={len(res_a)} Part B={len(res_b)} total_s={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
