#!/usr/bin/env python3
"""40-Core Parallel CPU Suite for Wave 6 (zero GPU contention: OMP/MKL/OPENBLAS=1 per worker).

Executes two strictly read-only / non-destructive CPU scientific suites:
  1. W6_CPU_UNIVERSAL: 8 classical ML learners (01..04, 37..40) across S_loc_v2, S_het_v2,
     S_mix_tau05, S_hier_d3 (n in {64,256,1024,4096}, 2 worlds x 2 seeds) + flattened V/VP
     (PCA-64 fit strictly on train, n in {512,2048,8192}, 2 seeds; plus raw 3072 controls).
  2. W6_CPU_DYNAMICS: Zero-retrain forensic telemetry across sealed Cycle 5 SQLite shards:
     - (A) Live ret125(step) & gate dynamics for SSM/GDN/Hybrid on S_mem_bij* & W512.
     - (B) Counterfactual QSWAP/KSHUF/DSHUF emergence curves across S_mem_bij* checkpoints.
     - (C) Weight stable rank, power-law spectral tail alpha (Hill MLE), & Frobenius norm growth.
"""
from __future__ import annotations

import os
for _ev in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_ev] = "1"

import argparse
import io
import json
import math
import sqlite3
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from audit_mem_counterfactual import _task_meta, build_interventions
from flop_accounting_v02 import cpu_classic_ops_audit
from models_v02 import BYTE_TASKS, GatedDeltaNetBlock, SelectiveSSMBlock, build_model
from runner_v02 import _build_byte_chunks, get_model_name

CLASSIC_IDS = (1, 2, 3, 4, 37, 38, 39, 40)


def _hill_alpha(svals: np.ndarray) -> float | None:
    """Stable Hill/MLE power-law tail index on squared singular values (WeightWatcher-style)."""
    ev = np.sort(svals.astype(np.float64) ** 2)[::-1]
    ev = ev[ev > 1e-12]
    if len(ev) < 12:
        return None
    # Use top 50% (bounded [10, 128]) eigenvalues above lambda_min
    k = min(max(10, len(ev) // 2), 128)
    tail = ev[:k]
    lmin = float(tail[-1])
    if lmin <= 1e-15:
        return None
    logs = np.log(tail / lmin)
    denom = float(np.sum(logs))
    if denom <= 1e-12:
        return None
    alpha = 1.0 + float(k) / denom
    return round(float(alpha), 4) if math.isfinite(alpha) else None


def _fit_one_classic(args: tuple[Any, ...]) -> dict[str, Any]:
    task, model_id, n_train, world, seed, use_pca, data_dir_str = args
    from sklearn.decomposition import PCA
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import Perceptron
    from sklearn.metrics import log_loss
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.svm import LinearSVC, SVC
    from sklearn.tree import DecisionTreeClassifier

    data_dir = Path(data_dir_str)
    t0 = time.time()
    rng = np.random.default_rng(seed)
    n_classes = 10 if task in ("V", "VP") else 2

    if task in ("V", "VP"):
        d = np.load(data_dir / "cifar10_v.npz")
        x_tr_all = d["x_tr"].astype(np.float32)
        y_tr_all = d["y_tr"].astype(np.int64)
        x_te = d["x_te"].astype(np.float32)
        y_te = d["y_te"].astype(np.int64)
        if task == "VP":
            perm = np.load(data_dir / "vp_perm_708.npy")
            x_tr_all = x_tr_all.reshape(len(x_tr_all), 3, 1024)[:, :, perm].reshape(-1, 3072)
            x_te = x_te.reshape(len(x_te), 3, 1024)[:, :, perm].reshape(-1, 3072)
        else:
            x_tr_all = x_tr_all.reshape(len(x_tr_all), 3072)
            x_te = x_te.reshape(len(x_te), 3072)
        idx = rng.permutation(len(x_tr_all))[:n_train]
        x_tr = x_tr_all[idx]
        y_tr = y_tr_all[idx]
        x_te = x_te[:2048]
        y_te = y_te[:2048]
        if use_pca:
            pca = PCA(n_components=min(64, n_train - 1), random_state=seed)
            x_tr = pca.fit_transform(x_tr).astype(np.float32)
            x_te = pca.transform(x_te).astype(np.float32)
    else:
        pair_id = world // 2
        w_idx = world % 2
        d = np.load(data_dir / "worlds" / task / f"pair_{pair_id}.npz")
        n_tr_tot = int(d["n_train"])
        n_va = int(d["n_val"])
        x_all = d["x"].astype(np.float32).reshape(len(d["x"]), -1)
        y_all = d["ys"][w_idx].astype(np.int64)
        idx = rng.permutation(n_tr_tot)[: min(n_train, n_tr_tot)]
        x_tr = x_all[idx]
        y_tr = y_all[idx]
        x_te = x_all[n_tr_tot + n_va :]
        y_te = y_all[n_tr_tot + n_va :]

    if model_id == 1:
        est = Perceptron(max_iter=20, eta0=0.1, random_state=seed)
    elif model_id == 2:
        est = LinearSVC(loss="squared_hinge", C=1.0, tol=1e-4, max_iter=3000, random_state=seed)
    elif model_id == 3:
        est = DecisionTreeClassifier(criterion="gini", max_depth=12, min_samples_leaf=2, random_state=seed)
    elif model_id == 4:
        est = HistGradientBoostingClassifier(max_iter=100, learning_rate=0.1, max_leaf_nodes=15, early_stopping=False, random_state=seed)
    elif model_id == 37:
        est = RandomForestClassifier(n_estimators=200, max_features="sqrt", random_state=seed, n_jobs=1)
    elif model_id == 38:
        est = SVC(C=1.0, kernel="rbf", gamma="scale", probability=False, random_state=seed)
    elif model_id == 39:
        est = GaussianNB(var_smoothing=1e-9)
    elif model_id == 40:
        est = KNeighborsClassifier(n_neighbors=5, metric="euclidean", n_jobs=1)
    else:
        raise ValueError(model_id)

    est.fit(x_tr, y_tr)
    preds = est.predict(x_te)
    err = float(np.mean(preds != y_te))
    nll_bits = None
    if hasattr(est, "predict_proba"):
        try:
            probs = est.predict_proba(x_te)
            nll_bits = float(log_loss(y_te, probs, labels=list(range(n_classes))) / math.log(2.0))
        except Exception:
            nll_bits = None

    ops = cpu_classic_ops_audit(model_id, len(x_tr), x_tr.shape[1], n_classes, est=est)
    return {
        "task": task,
        "variant": "pca64" if (task in ("V", "VP") and use_pca) else "raw",
        "model_id": model_id,
        "model": get_model_name(model_id),
        "n_train": int(len(x_tr)),
        "d_in": int(x_tr.shape[1]),
        "world": world,
        "seed": seed,
        "error_rate": round(err, 6),
        "nll_bits": round(nll_bits, 6) if nll_bits is not None else None,
        "ref_ops_cmp025": ops["ref_ops_cmp025"],
        "ref_ops_v02": ops["ref_ops_v02"],
        "ref_ops_cmp400": ops["ref_ops_cmp400"],
        "wall_s": round(time.time() - t0, 3),
    }


def _collect_sealed_runs(base_dir: Path, run_dirs: list[str]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    seen_runs: set[str] = set()
    for rdn in run_dirs:
        rd = base_dir / rdn
        if not rd.exists():
            continue
        blob_root = rd / "blobs"
        for dbp in sorted(rd.glob("archive*.sqlite")):
            try:
                con = sqlite3.connect(f"file:{dbp}?mode=ro", uri=True)
                con.row_factory = sqlite3.Row
                rows = con.execute(
                    """
                    SELECT r.run_id, s.protocol, s.job, bm.path AS man_path
                    FROM run r
                    JOIN slot s ON s.run_id = r.run_id
                    JOIN blob bm ON bm.sha256 = r.manifest
                    WHERE r.status = 'sealed'
                    """
                ).fetchall()
                for row in rows:
                    rid = row["run_id"]
                    if rid in seen_runs:
                        continue
                    mp = blob_root / row["man_path"]
                    if not mp.exists():
                        continue
                    man = json.loads(mp.read_text(encoding="utf-8"))
                    snaps = con.execute(
                        """
                        SELECT sn.step, sn.actual_f, sn.weights_dtype, bw.path AS w_path, bw.nbytes AS w_bytes
                        FROM snapshot sn
                        JOIN blob bw ON bw.sha256 = sn.weights
                        WHERE sn.run_id = ? AND sn.weights_dtype = 'bf16'
                        ORDER BY sn.step ASC
                        """,
                        (rid,),
                    ).fetchall()
                    real_snaps = []
                    for sn in snaps:
                        wp = blob_root / sn["w_path"]
                        if wp.exists() and int(sn["w_bytes"]) > 64:
                            real_snaps.append({
                                "step": int(sn["step"]),
                                "actual_f": int(sn["actual_f"]),
                                "w_path": str(wp),
                            })
                    if not real_snaps:
                        continue
                    seen_runs.add(rid)
                    records.append({
                        "run_dir": rdn,
                        "run_id": rid,
                        "protocol": row["protocol"],
                        "job": row["job"],
                        "task": man.get("task", ""),
                        "model_id": int(man.get("model_id", 0)),
                        "model": man.get("model_name", ""),
                        "scale": man.get("scale", "base"),
                        "world": int(man.get("world", 0)) if man.get("world") not in (None, "") else 0,
                        "lr": man.get("lr"),
                        "seed": man.get("seed"),
                        "cap_f": man.get("cap_f"),
                        "snaps": real_snaps,
                    })
                con.close()
            except Exception as exc:
                print(f"[WARN] Failed reading {dbp}: {exc}", flush=True)
    return records


def _subsample_snaps(snaps: list[dict[str, Any]], max_n: int = 5) -> list[dict[str, Any]]:
    if len(snaps) <= max_n:
        return snaps
    idxs = sorted({int(round(i * (len(snaps) - 1) / (max_n - 1))) for i in range(max_n)})
    return [snaps[i] for i in idxs]


def _analyze_one_run_dynamics(args: tuple[dict[str, Any], str]) -> dict[str, Any]:
    rec, data_dir_str = args
    torch.set_num_threads(1)
    data_dir = Path(data_dir_str)
    task = rec["task"]
    mid = rec["model_id"]
    scale = rec["scale"]
    world = rec["world"]

    out: dict[str, Any] = {
        "run_dir": rec["run_dir"],
        "run_id": rec["run_id"],
        "job": rec["job"],
        "task": task,
        "model_id": mid,
        "model": rec["model"],
        "scale": scale,
        "world": world,
        "lr": rec["lr"],
        "seed": rec["seed"],
        "cap_f": rec["cap_f"],
        "checkpoints": [],
    }
    try:
        m = build_model(mid, task, scale=scale)
        m.eval()

        # Load tiny validation / test tensors strictly for read-only forensic eval
        x_probe = None
        cf_data = None
        if task.startswith("S_mem_bij"):
            pair_id, w_idx = world // 2, world % 2
            d = np.load(data_dir / "worlds" / task / f"pair_{pair_id}.npz")
            n_tr, n_va = int(d["n_train"]), int(d["n_val"])
            x_te = d["x"][n_tr + n_va :].astype(np.int64)
            y_te = d["ys"][w_idx, n_tr + n_va :].astype(np.int64)
            x_probe = torch.from_numpy(x_te[:8])
            if mid in (11, 13, 16, 27, 29, 44, 47, 48, 49, 50, 42, 43):
                cf_data = (build_interventions(x_te[:256], task, seed=20261226), torch.from_numpy(y_te[:256]))
        elif task in ("W512", "W2048") and mid in (16, 27, 29, 42, 47, 48, 49, 50):
            d = np.load(data_dir / "wt103_bytes.npz")
            tlen = 2048 if task == "W2048" else 512
            xv, _ = _build_byte_chunks(d["val"][: tlen * 8], tlen)
            x_probe = xv[:4]

        snaps = _subsample_snaps(rec["snaps"], max_n=5)
        for sn in snaps:
            sd = torch.load(sn["w_path"], map_location="cpu", weights_only=False)
            sd_f32 = {k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in sd.items()}
            m.load_state_dict(sd_f32, strict=True)
            m.eval()

            # 1. Weight spectral & stable rank summary
            sranks: list[float] = []
            alphas: list[float] = []
            frob_sq = 0.0
            for pname, p in m.named_parameters():
                if p.ndim == 2 and min(p.shape) >= 8 and ("emb" not in pname.lower()):
                    w = p.detach().float().numpy()
                    fn2 = float(np.sum(w * w))
                    frob_sq += fn2
                    sv = np.linalg.svd(w, compute_uv=False)
                    if sv.size > 0 and sv[0] > 1e-12:
                        sranks.append(float(fn2 / (float(sv[0]) ** 2)))
                        al = _hill_alpha(sv)
                        if al is not None:
                            alphas.append(al)

            ck: dict[str, Any] = {
                "step": sn["step"],
                "actual_f": sn["actual_f"],
                "weight_frob_norm": round(math.sqrt(max(frob_sq, 0.0)), 4),
                "mean_stable_rank": round(float(np.mean(sranks)), 4) if sranks else None,
                "median_alpha": round(float(np.median(alphas)), 4) if alphas else None,
                "n_matrices": len(sranks),
            }

            # 2. Live ret125 & gate dynamics for SSM/GDN/Hybrid
            if x_probe is not None and mid in (16, 27, 29, 42, 47, 48, 49, 50):
                ssm_r, gdn_r, gdn_a, gdn_b, ssm_db, gdn_ab = [], [], [], [], [], []
                hooks = []

                def _hk_ssm(mod: SelectiveSSMBlock, inp: Any, outp: Any) -> None:
                    with torch.no_grad():
                        u, _ = mod.in_proj(mod.ln(inp[0])).chunk(2, dim=-1)
                        u = F.silu(mod.dw_conv(u.transpose(1, 2))[..., : inp[0].shape[1]].transpose(1, 2))
                        gm = (torch.sigmoid(mod.dt_proj(u)) * (-0.5)).mean(dim=-1).float()
                        ssm_r.append(float(torch.exp(gm.mean() * 125.0).item()))
                        if mod.dt_proj.bias is not None:
                            ssm_db.append(float(mod.dt_proj.bias.float().mean().item()))

                def _hk_gdn(mod: GatedDeltaNetBlock, inp: Any, outp: Any) -> None:
                    with torch.no_grad():
                        al = torch.sigmoid(mod.a_proj(mod.ln(inp[0]))).float()
                        bt = torch.sigmoid(mod.b_proj(mod.ln(inp[0]))).float()
                        am = float(al.mean().item())
                        gdn_r.append(float(am ** 125.0))
                        gdn_a.append(am)
                        gdn_b.append(float(bt.mean().item()))
                        if mod.a_proj.bias is not None:
                            gdn_ab.append(float(mod.a_proj.bias.float().mean().item()))

                for sub in m.modules():
                    if isinstance(sub, SelectiveSSMBlock):
                        hooks.append(sub.register_forward_hook(_hk_ssm))
                    elif isinstance(sub, GatedDeltaNetBlock):
                        hooks.append(sub.register_forward_hook(_hk_gdn))
                try:
                    with torch.no_grad():
                        _ = m(x_probe)
                finally:
                    for h in hooks:
                        h.remove()
                if ssm_r:
                    ck["ssm_ret125_live"] = round(float(np.mean(ssm_r)), 6)
                    ck["ssm_dt_bias_mean"] = round(float(np.mean(ssm_db)), 5) if ssm_db else None
                if gdn_r:
                    ck["gdn_ret125_live"] = round(float(np.mean(gdn_r)), 6)
                    ck["gdn_alpha_mean"] = round(float(np.mean(gdn_a)), 6)
                    ck["gdn_beta_mean"] = round(float(np.mean(gdn_b)), 6)
                    ck["gdn_a_bias_mean"] = round(float(np.mean(gdn_ab)), 5) if gdn_ab else None

            # 3. Counterfactual emergence curve on S_mem_bij*
            if cf_data is not None:
                ivs, yt = cf_data
                with torch.no_grad():
                    res_cf: dict[str, Any] = {}
                    orig_p = None
                    orig_nll = None
                    for name, x_np in ivs.items():
                        xt = torch.from_numpy(x_np)
                        logits = m(xt).float()
                        lp = F.log_softmax(logits, dim=-1)
                        nll = float((-lp.gather(-1, yt.unsqueeze(-1)).squeeze(-1) / math.log(2.0)).mean().item())
                        pr = logits.argmax(dim=-1)
                        if name == "ORIG":
                            orig_p = pr
                            orig_nll = nll
                            res_cf["orig_nll_bits"] = round(nll, 4)
                        else:
                            res_cf[f"delta_{name.lower()}_bits"] = round(nll - float(orig_nll), 4)
                            res_cf[f"{name.lower()}_flip_rate"] = round(float((pr != orig_p).float().mean().item()), 4)
                    ck["counterfactual"] = res_cf

            out["checkpoints"].append(ck)
    except Exception as exc:
        out["error"] = str(exc)[:200]
        out["tb_tail"] = traceback.format_exc()[-400:]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir", type=Path, default=Path("/root/autodl-tmp/ice-research"))
    ap.add_argument("--data-dir", type=Path, default=Path("/root/autodl-tmp/ice-research/run_live/data"))
    ap.add_argument("--out-dir", type=Path, default=Path("/root/autodl-tmp/ice-research/run_wave6_cpu"))
    ap.add_argument("--workers", type=int, default=40)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.time()

    # ----- Part 1: W6_CPU_UNIVERSAL -----
    tasks_classic: list[tuple[Any, ...]] = []
    for task in ("S_loc_v2", "S_het_v2", "S_mix_tau05", "S_hier_d3"):
        for mid in CLASSIC_IDS:
            for n_tr in (64, 256, 1024, 4096):
                for w in (0, 1):
                    for s in (1709, 2713):
                        tasks_classic.append((task, mid, n_tr, w, s, False, str(args.data_dir)))
    for task in ("V", "VP"):
        for mid in CLASSIC_IDS:
            for n_tr in (512, 2048, 8192):
                for s in (1709, 2713):
                    tasks_classic.append((task, mid, n_tr, 0, s, True, str(args.data_dir)))
        for mid in (1, 2, 3, 39, 40):
            for s in (1709, 2713):
                tasks_classic.append((task, mid, 2048, 0, s, False, str(args.data_dir)))

    print(f"[CPU SUITE] Part 1 W6_CPU_UNIVERSAL: {len(tasks_classic)} fits across {args.workers} workers...", flush=True)
    uni_rows: list[dict[str, Any]] = []
    uni_errs = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_fit_one_classic, t) for t in tasks_classic]
        done = 0
        for fut in as_completed(futs):
            done += 1
            try:
                uni_rows.append(fut.result())
            except Exception as exc:
                uni_errs += 1
                print(f"[CPU UNI FAIL] {exc}", flush=True)
            if done % 100 == 0 or done == len(futs):
                print(f"  [UNI] {done}/{len(futs)} ({time.time()-t_all:.1f}s, errs={uni_errs})", flush=True)

    uni_p = args.out_dir / "w6_cpu_universal_results.json"
    uni_p.write_text(json.dumps({"n_fits": len(uni_rows), "n_errors": uni_errs, "rows": uni_rows}, indent=2), encoding="utf-8")
    print(f"[CPU SUITE] Part 1 DONE -> {uni_p} ({len(uni_rows)} rows)", flush=True)

    # ----- Part 2: W6_CPU_DYNAMICS (Zero-Retrain Forensics on Sealed Cycle 5!) -----
    all_sealed = _collect_sealed_runs(args.base_dir, ["run_live", "run_wave2", "run_wave3", "run_wave4", "run_wave5"])
    selected: list[dict[str, Any]] = []
    seen_macro_key: set[tuple[str, int, str, Any]] = set()
    for r in all_sealed:
        t, mid = r["task"], r["model_id"]
        if t.startswith("S_mem_bij") and mid in (11, 13, 16, 27, 29, 42, 43, 44, 47, 48, 49, 50):
            selected.append(r)
        elif t in ("W512", "W2048", "W_Med", "V", "VP") and r["run_dir"] in ("run_live", "run_wave3", "run_wave5"):
            mk = (t, mid, r["scale"], r["seed"])
            if mk not in seen_macro_key or mid in (16, 27, 29, 42, 47, 48, 49, 50):
                seen_macro_key.add(mk)
                selected.append(r)

    # Cap at 280 representative runs so Part 2 finishes cleanly in minutes
    if len(selected) > 280:
        # Prioritize ALL S_mem_bij + ALL SlowDecay W512/W2048 first
        prio = [r for r in selected if r["task"].startswith("S_mem_bij") or r["model_id"] in (16, 27, 29, 42, 47, 48, 49, 50)]
        rest = [r for r in selected if r not in prio]
        selected = prio + rest[: max(0, 280 - len(prio))]

    print(f"[CPU SUITE] Part 2 W6_CPU_DYNAMICS: {len(selected)} sealed runs across {args.workers} workers...", flush=True)
    dyn_rows: list[dict[str, Any]] = []
    dyn_errs = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_analyze_one_run_dynamics, (r, str(args.data_dir))) for r in selected]
        done = 0
        for fut in as_completed(futs):
            done += 1
            try:
                res = fut.result()
                if "error" in res:
                    dyn_errs += 1
                dyn_rows.append(res)
            except Exception as exc:
                dyn_errs += 1
                print(f"[CPU DYN FAIL] {exc}", flush=True)
            if done % 50 == 0 or done == len(futs):
                print(f"  [DYN] {done}/{len(futs)} ({time.time()-t_all:.1f}s, errs={dyn_errs})", flush=True)

    dyn_p = args.out_dir / "w6_cpu_dynamics_forensics.json"
    dyn_p.write_text(json.dumps({"n_runs": len(dyn_rows), "n_errors": dyn_errs, "rows": dyn_rows}, indent=2), encoding="utf-8")

    summary = {
        "universal_fits": len(uni_rows),
        "universal_errors": uni_errs,
        "dynamics_runs": len(dyn_rows),
        "dynamics_errors": dyn_errs,
        "total_wall_s": round(time.time() - t_all, 2),
        "finished_at": time.time(),
    }
    (args.out_dir / "w6_cpu_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[CPU SUITE ALL DONE] {summary}", flush=True)


if __name__ == "__main__":
    main()
