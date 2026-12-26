#!/usr/bin/env python3
"""First-Principles Computational Primitives Law & Strict Temporal Generalization Test.

Connects directly to the workspace's primitive specifications (`架构元语-v0.2` &
`神经网络架构元语规范-v0.1`). Uses ONLY 5 pure, name-blind, year-blind, hyperparameter-blind
computational primitives — ZERO model names, ZERO publication years, ZERO per-modality biases:
  1. phi_share  : Parameter-reuse / symmetry compression log10(effective shared positions)
  2. phi_depth  : Effective compositional credit-reach ln EBW_reach(L_eff, r_res, f_mix)
  3. phi_route  : Deferred-merge dynamic routing freedom [q, [x_j]] vs [q, x_j]
  4. phi_mem    : Non-destructive working-state bandwidth ln(gamma_mem + 0.05)
  5. phi_sparse : Conditional capacity-compute decoupling log10(P_total / P_active)

Tests:
  A. Global 5-Primitive Law (OLS + Standardized beta + Bootstrap 95% CIs + VIF)
  B. Strict Pre-2016 -> 2017-2026 Temporal Generalization (ZERO hindsight!)
     Fits strictly on families/observations with median year <= 2016 (no Transformer, ViT,
     ConvNeXt, MoE-Transformer, Mamba, Titans!) and predicts unseen 2017-2026 families!
  C. Hierarchical Variance Decomposition (5 Primitives vs Architecture Residual vs Within-Family Recipe/Scale Scatter)
  D. 2026 Frontier Headroom Analysis vs Theoretical Physical Ceilings.

Outputs:
  Antigravity-Research/results/cycle3_primitives_law.json
  Antigravity-Research/results/cycle3_temporal_forecast.csv
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path("/Users/a/research/CGI asset/Architecture-Language")
RES = ROOT / "Antigravity-Research/results"
PRIM_COLS = ["phi_share", "phi_depth", "phi_route", "phi_mem", "phi_sparse"]


def compute_vif(X: np.ndarray, names: list[str]) -> dict[str, float]:
    vifs = {}
    for j, nm in enumerate(names):
        y = X[:, j]
        Xo = np.delete(X, j, axis=1)
        Xo = np.column_stack([np.ones(len(Xo)), Xo])
        beta, *_ = np.linalg.lstsq(Xo, y, rcond=None)
        yhat = Xo @ beta
        ss_res = float(np.sum((y - yhat) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
        vifs[nm] = float(1.0 / max(1.0 - r2, 1e-6))
    return vifs


def fit_ols_with_bootstrap(X: np.ndarray, y: np.ndarray, names: list[str], n_boot: int = 2000, seed: int = 42, weights: np.ndarray | None = None) -> dict[str, Any]:
    n, p = X.shape
    w = np.ones(n) if weights is None else np.asarray(weights, float)
    w = w / np.mean(w)
    sqw = np.sqrt(w)

    Xd = np.column_stack([np.ones(n), X])
    beta, *_ = np.linalg.lstsq(Xd * sqw[:, None], y * sqw, rcond=None)
    yhat = Xd @ beta
    ybar = float(np.average(y, weights=w))
    r2 = float(1.0 - np.sum(w * (y - yhat) ** 2) / max(np.sum(w * (y - ybar) ** 2), 1e-12))
    adj_r2 = float(1.0 - (1.0 - r2) * (n - 1) / max(n - p - 1, 1))
    rho, p_rho = stats.spearmanr(y, yhat)
    tau, p_tau = stats.kendalltau(y, yhat)

    # Standardized betas (in SD units of y per 1 SD of phi_k)
    sy = float(np.std(y))
    sX = np.std(X, axis=0)
    std_beta = {nm: float(beta[i + 1] * sX[i] / max(sy, 1e-9)) for i, nm in enumerate(names)}

    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        bx, *_ = np.linalg.lstsq(Xd[idx] * sqw[idx, None], y[idx] * sqw[idx], rcond=None)
        boots.append(bx)
    boots = np.array(boots)
    ci_raw = {nm: [float(np.percentile(boots[:, i + 1], 2.5)), float(np.percentile(boots[:, i + 1], 97.5))] for i, nm in enumerate(names)}
    ci_std = {nm: [float(ci_raw[nm][0] * sX[i] / max(sy, 1e-9)), float(ci_raw[nm][1] * sX[i] / max(sy, 1e-9))] for i, nm in enumerate(names)}

    # Leave-one-family-out CV
    loo_errs = []
    for i in range(n):
        tr = [j for j in range(n) if j != i]
        bi, *_ = np.linalg.lstsq(Xd[tr] * sqw[tr, None], y[tr] * sqw[tr], rcond=None)
        loo_errs.append(float(y[i] - Xd[i] @ bi))
    loo_rmse = float(np.sqrt(np.mean(np.square(loo_errs))))
    loo_mae = float(np.mean(np.abs(loo_errs)))
    loo_r2 = float(1.0 - np.sum(np.square(loo_errs)) / max(np.sum((y - np.mean(y)) ** 2), 1e-12))

    # Leave-one-primitive-out delta R2 (unique variance explained by each primitive!)
    uniq_r2 = {}
    for j, nm in enumerate(names):
        Xo = np.column_stack([np.ones(n), np.delete(X, j, axis=1)])
        bo, *_ = np.linalg.lstsq(Xo * sqw[:, None], y * sqw, rcond=None)
        r2_o = float(1.0 - np.sum(w * (y - Xo @ bo) ** 2) / max(np.sum(w * (y - ybar) ** 2), 1e-12))
        uniq_r2[nm] = float(r2 - r2_o)

    return {
        "n": int(n),
        "intercept": float(beta[0]),
        "coef_raw": {nm: float(beta[i + 1]) for i, nm in enumerate(names)},
        "coef_raw_ci95": ci_raw,
        "coef_std": std_beta,
        "coef_std_ci95": ci_std,
        "r2": r2,
        "adj_r2": adj_r2,
        "rmse_log10": float(np.sqrt(np.mean((y - yhat) ** 2))),
        "mae_log10": float(np.mean(np.abs(y - yhat))),
        "spearman_rho": float(rho),
        "spearman_p": float(p_rho),
        "kendall_tau": float(tau),
        "kendall_p": float(p_tau),
        "lofo_r2": loo_r2,
        "lofo_rmse_log10": loo_rmse,
        "lofo_mae_log10": loo_mae,
        "unique_delta_r2": uniq_r2,
        "vif": compute_vif(X, names),
        "yhat": yhat.tolist(),
    }


def main() -> None:
    pstats = pd.read_csv(RES / "cycle3_paradigm_stats.csv")
    # Exclude only Reasoning_MoE_LLM? No — test BOTH with all 44 families AND sensitivity excluding Reasoning/MNIST/SVM!
    df_all = pstats.dropna(subset=["nma_log10_eta"] + PRIM_COLS).copy()
    # Inverse-variance NMA weights (capped so Linear's 0 SE doesn't dominate!)
    w_all = 1.0 / (df_all["nma_se"].clip(lower=0.20) ** 2)

    X_all = df_all[PRIM_COLS].to_numpy(float)
    y_all = df_all["nma_log10_eta"].to_numpy(float)
    global_fit = fit_ols_with_bootstrap(X_all, y_all, PRIM_COLS, weights=w_all.to_numpy(float))

    # Sensitivity: exclude Reasoning_MoE_LLM (RL/test-time compute confounder) & SVM_Kernel (QP FLOP approx)
    df_clean = df_all[~df_all["arch_family"].isin(["Reasoning_MoE_LLM", "SVM_Kernel"])].copy()
    clean_fit = fit_ols_with_bootstrap(
        df_clean[PRIM_COLS].to_numpy(float),
        df_clean["nma_log10_eta"].to_numpy(float),
        PRIM_COLS,
        weights=(1.0 / (df_clean["nma_se"].clip(lower=0.20) ** 2)).to_numpy(float),
    )

    # =========================================================================
    # B. STRICT TEMPORAL GENERALIZATION: Train ONLY on year_median <= 2016!
    # Zero hindsight: NEVER sees Transformer, ViT, ConvNeXt, Mamba, GLA, Titans, MoE-Trans!
    # =========================================================================
    train_pre = df_all[df_all["year_median"] <= 2016].copy()
    test_post = df_all[df_all["year_median"] >= 2017].copy()

    # Check if phi_sparse / phi_route vary pre-2016: YES! (CART, RF, GBDT, MoE-RNN, LSTM, Linear, MLP, CNN, ResNet!)
    X_tr = train_pre[PRIM_COLS].to_numpy(float)
    y_tr = train_pre["nma_log10_eta"].to_numpy(float)
    w_tr = (1.0 / (train_pre["nma_se"].clip(lower=0.20) ** 2)).to_numpy(float)
    # Mild ridge 0.1 on standardized features only for stability with small n_pre (~16-20)
    mu_tr = X_tr.mean(axis=0)
    sd_tr = np.where(X_tr.std(axis=0) > 1e-6, X_tr.std(axis=0), 1.0)
    Z_tr = (X_tr - mu_tr) / sd_tr
    Xd_tr = np.column_stack([np.ones(len(Z_tr)), Z_tr])
    reg = np.diag([0.0] + [0.5] * len(PRIM_COLS))
    W_tr = np.diag(w_tr / np.mean(w_tr))
    beta_pre = np.linalg.solve(Xd_tr.T @ W_tr @ Xd_tr + reg, Xd_tr.T @ W_tr @ y_tr)

    Z_te = (test_post[PRIM_COLS].to_numpy(float) - mu_tr) / sd_tr
    y_te = test_post["nma_log10_eta"].to_numpy(float)
    pred_te = np.column_stack([np.ones(len(Z_te)), Z_te]) @ beta_pre

    fc = test_post[["arch_family", "year_median", "domain_mode", "nma_log10_eta", "nma_se"] + PRIM_COLS].copy()
    fc["pred_log10_from_pre2016"] = pred_te
    fc["err_log10"] = fc["pred_log10_from_pre2016"] - fc["nma_log10_eta"]
    fc = fc.sort_values("nma_log10_eta", ascending=False)
    fc.to_csv(RES / "cycle3_temporal_forecast.csv", index=False)

    rho_te, p_rho_te = stats.spearmanr(y_te, pred_te)
    # Canonical directional tests predicted STRICTLY from pre-2016 weights (NO hindsight!):
    pred_map = dict(zip(fc["arch_family"], fc["pred_log10_from_pre2016"]))
    actual_map = dict(zip(fc["arch_family"], fc["nma_log10_eta"]))
    # Include pre-2016 baselines for landmark transitions
    for _, r in train_pre.iterrows():
        z_r = (r[PRIM_COLS].to_numpy(float) - mu_tr) / sd_tr
        pred_map[r["arch_family"]] = float(np.concatenate([[1.0], z_r]) @ beta_pre)
        actual_map[r["arch_family"]] = float(r["nma_log10_eta"])

    key_checks = [
        ("Transformer > LSTM_Seq2Seq", "Transformer", "LSTM_Seq2Seq"),
        ("Transformer > RNN_Vanilla", "Transformer", "RNN_Vanilla"),
        ("MoE_FineGrained > Transformer", "MoE_FineGrained", "Transformer"),
        ("MoE_Switch > Transformer", "MoE_Switch", "Transformer"),
        ("Frontier_MoE_LLM > Frontier_Dense_LLM", "Frontier_MoE_LLM", "Frontier_Dense_LLM"),
        ("Titans_Hybrid > Static_RetNet", "Titans_Hybrid", "Static_RetNet"),
        ("Mamba_SSM > RNN_Vanilla", "Mamba_SSM", "RNN_Vanilla"),
        ("Mamba2_SSD > Mamba_SSM", "Mamba2_SSD", "Mamba_SSM"),
        ("ConvNeXt > PlainCNN", "ConvNeXt", "PlainCNN"),
        ("ViT > PlainCNN", "ViT", "PlainCNN"),
    ]
    dir_results = []
    for label, a, b in key_checks:
        if a in pred_map and b in pred_map:
            p_ok = pred_map[a] > pred_map[b]
            a_ok = actual_map[a] > actual_map[b]
            dir_results.append({
                "test": label,
                "pred_diff_log10": float(pred_map[a] - pred_map[b]),
                "actual_diff_log10": float(actual_map[a] - actual_map[b]),
                "pred_correct_direction": bool(p_ok == a_ok),
                "both_positive": bool(p_ok and a_ok),
            })

    # All-pairs directional accuracy on 2017-2026 unseen architectures
    n_pairs, n_ok = 0, 0
    for i in range(len(fc)):
        for j in range(i + 1, len(fc)):
            if abs(y_te[i] - y_te[j]) < 0.05:
                continue
            n_pairs += 1
            if (pred_te[i] - pred_te[j]) * (y_te[i] - y_te[j]) > 0:
                n_ok += 1

    # =========================================================================
    # C. Hierarchical Variance Decomposition (Observation-Level, 1950-2026)
    # =========================================================================
    aligned = pd.read_parquet(RES / "cycle3_aligned_1950_2026_points.parquet")
    # Balanced sample across tracks so LCDB doesn't represent 85% of total variance
    bal_parts = []
    for trk, tg in aligned.groupby("track"):
        if trk == "T2_Classical_LCDB":
            bal_parts.append(tg.sample(n=min(500, len(tg)), random_state=42))
        elif trk in ("T5_Vision_NAS_NB201", "T5_Vision_NAS_NDS"):
            bal_parts.append(tg.sample(n=min(400, len(tg)), random_state=42))
        else:
            bal_parts.append(tg)
    bal = pd.concat(bal_parts, ignore_index=True).dropna(subset=["aligned_log10_eta"] + PRIM_COLS)
    yb = bal["aligned_log10_eta"].to_numpy(float)
    tot_var = float(np.var(yb))
    # 1. Variance explained by the 5 pure computational primitives alone
    Xb = np.column_stack([np.ones(len(bal)), bal[PRIM_COLS].to_numpy(float)])
    bp, *_ = np.linalg.lstsq(Xb, yb, rcond=None)
    var_5prim = float(np.var(Xb @ bp))
    # 2. Variance explained by full arch_family identity (5 primitives + family-specific residual)
    fam_means = bal.groupby("arch_family")["aligned_log10_eta"].transform("mean").to_numpy(float)
    var_fam_total = float(np.var(fam_means))
    var_fam_resid = max(0.0, var_fam_total - var_5prim)
    # 3. Within-family variance (scale, recipe, HPO, dataset, seed, micro-tricks!)
    var_within = max(0.0, tot_var - var_fam_total)

    var_decomp = {
        "n_balanced_obs": int(len(bal)),
        "total_var_log10": tot_var,
        "pct_5_primitives": float(var_5prim / tot_var * 100.0),
        "pct_arch_residual_beyond_5prim": float(var_fam_resid / tot_var * 100.0),
        "pct_within_family_recipe_scale_data_tricks": float(var_within / tot_var * 100.0),
    }

    # =========================================================================
    # D. 2026 Frontier Headroom Analysis (vs Theoretical Ceilings)
    # =========================================================================
    # Current frontier typical coordinates (Frontier_MoE_LLM / Titans_Hybrid) vs theoretical bounds
    frontier = df_all[df_all["arch_family"].isin(["Frontier_MoE_LLM", "Titans_Hybrid", "Mamba2_SSD"])][PRIM_COLS].mean()
    # Physical / architectural ceilings (conservative reachable targets)
    ceilings = {
        "phi_share": 5.0,    # 10^5 reused contexts/positions (universal rule reuse)
        "phi_depth": 4.0,    # deep stable credit reach (ebw_reach at L_eff~100, r_res~0.95)
        "phi_route": 1.00,   # fully deferred query-conditioned routing
        "phi_mem": math.log(1.05),   # non-destructive full-history working memory
        "phi_sparse": 3.0,   # 1000:1 active parameter decoupling (e.g. retrieval/memory-augmented/ultra-fine MoE)
    }
    headroom = {}
    b_raw = clean_fit["coef_raw"]
    for nm in PRIM_COLS:
        cur = float(frontier[nm])
        ceil = float(ceilings[nm])
        gap = max(0.0, ceil - cur)
        headroom[nm] = {
            "frontier_2026_mean": cur,
            "theoretical_ceiling": ceil,
            "remaining_gap": gap,
            "beta_clean": float(b_raw[nm]),
            "implied_potential_log10_gain": float(gap * b_raw[nm]),
            "implied_potential_factor_x": float(10.0 ** max(-2.0, min(4.0, gap * b_raw[nm]))),
        }

    out = {
        "primitives": PRIM_COLS,
        "global_44fam_fit": {k: v for k, v in global_fit.items() if k != "yhat"},
        "clean_42fam_fit_excl_reasoning_svm": {k: v for k, v in clean_fit.items() if k != "yhat"},
        "temporal_pre2016_to_post2017": {
            "n_train_pre2016": int(len(train_pre)),
            "train_families": sorted(train_pre["arch_family"].tolist()),
            "n_test_post2017": int(len(test_post)),
            "pre2016_beta_std": {nm: float(beta_pre[i + 1]) for i, nm in enumerate(PRIM_COLS)},
            "post2017_spearman_rho": float(rho_te),
            "post2017_spearman_p": float(p_rho_te),
            "post2017_mae_log10": float(np.mean(np.abs(fc["err_log10"]))),
            "post2017_rmse_log10": float(np.sqrt(np.mean(fc["err_log10"] ** 2))),
            "all_pairs_directional_acc_pct": float(n_ok / max(n_pairs, 1) * 100.0),
            "all_pairs_evaluated": int(n_pairs),
            "canonical_transition_checks": dir_results,
            "canonical_correct_pct": float(np.mean([d["pred_correct_direction"] for d in dir_results]) * 100.0) if dir_results else None,
        },
        "variance_decomposition": var_decomp,
        "frontier_2026_headroom": headroom,
    }
    (RES / "cycle3_primitives_law.json").write_text(json.dumps(out, indent=2))

    # Print crisp executive summary
    print(f"[GLOBAL 5-PRIMITIVE LAW (n={global_fit['n']})] R2={global_fit['r2']:.3f}, Adj-R2={global_fit['adj_r2']:.3f}, LOFO-R2={global_fit['lofo_r2']:.3f}, Spearman={global_fit['spearman_rho']:.3f} (p={global_fit['spearman_p']:.2e})")
    for nm in PRIM_COLS:
        print(f"  {nm:12s}: std_beta={global_fit['coef_std'][nm]:+.3f} CI95={global_fit['coef_std_ci95'][nm][0]:+.3f}..{global_fit['coef_std_ci95'][nm][1]:+.3f}  uniq_dR2={global_fit['unique_delta_r2'][nm]:+.3f}  VIF={global_fit['vif'][nm]:.2f}")
    print(f"\n[CLEAN 42-FAM (excl Reasoning & SVM)] R2={clean_fit['r2']:.3f}, LOFO-R2={clean_fit['lofo_r2']:.3f}, Spearman={clean_fit['spearman_rho']:.3f}")
    print(f"\n[STRICT TEMPORAL FORECAST: Pre-2016 (n={len(train_pre)}) -> Unseen 2017-2026 (n={len(test_post)})]")
    print(f"  Spearman rho={rho_te:.3f} (p={p_rho_te:.2e}), All-pairs dir acc={out['temporal_pre2016_to_post2017']['all_pairs_directional_acc_pct']:.1f}% ({n_ok}/{n_pairs}), MAE={out['temporal_pre2016_to_post2017']['post2017_mae_log10']:.2f} dec")
    for d in dir_results:
        mark = "✓" if d["pred_correct_direction"] else "✗"
        print(f"  {mark} {d['test']:42s}: pred={d['pred_diff_log10']:+.2f}  actual={d['actual_diff_log10']:+.2f}")
    print(f"\n[VARIANCE DECOMPOSITION (n={var_decomp['n_balanced_obs']})] 5-Primitives={var_decomp['pct_5_primitives']:.1f}%, Arch-Residual={var_decomp['pct_arch_residual_beyond_5prim']:.1f}%, Within-Family(Recipe/Scale/Tricks)={var_decomp['pct_within_family_recipe_scale_data_tricks']:.1f}%")
    print("\n[2026 FRONTIER HEADROOM]")
    for nm, h in headroom.items():
        print(f"  {nm:12s}: now={h['frontier_2026_mean']:+.2f} -> ceil={h['theoretical_ceiling']:+.2f}  implied_gain={h['implied_potential_log10_gain']:+.2f} dec ({h['implied_potential_factor_x']:.1f}x)")


if __name__ == "__main__":
    main()
