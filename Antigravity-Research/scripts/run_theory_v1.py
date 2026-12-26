#!/usr/bin/env python3
"""Cycle 2 Mathematical Theory v1.0 — 5-Term Reference-Anchored Physical Architecture Law.

Addresses every flaw discovered in Cycle 1:
  1. Task Bayes-floor unidentifiability -> Reference-Anchored log-ratio ln(Q(A,T)/Q(A_ref,T)).
  2. NB201 r_res inverted-U & NDS Vanilla depth collapse -> Expressive-Credit Bandwidth EBW:
       ln EBW(L_eff, R_res, f_comp, alpha)
         = ln(eps_b + f_comp * (1 - R_res^2))
           - lam_g * L_eff * (1 - R_res)
           + beta_L * ln(1 + L_eff)
           - lam_a * (alpha - alpha_star)^2
     Fitted strictly inside each CV training fold!
  3. kappa_adapt Simpson's paradox -> Reference-differenced Delta kappa_adapt within task.
  4. Missing MoE/SSM/Switch evidence -> Incorporates paper_controlled_tables_v2.parquet
     (Titans + Mamba-2 + GLA + Switch Transformer MoE + DeepSeek-V3 + DiT/SiT + FT-Trans + Conformer).
  5. Cross-modality transfer -> Tests Unified Reference-Anchored LOMO across ALL 6 anchored modalities!

Exports:
  - results/theory_v1_ood_metrics.csv & .json
  - results/theory_v1_summary.json
  - results/calculator_model_v1.0.json
"""
from __future__ import annotations

import json
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import extract_arch_features as eaf
import run_modeling_and_validation as rmv

warnings.filterwarnings("ignore")

ROOT = Path("/Users/a/research/CGI asset/Architecture-Language")
NORM = ROOT / "Shared-Data/normalized/antigravity"
PANEL_PATH = ROOT / "Antigravity-Research/data/modeling_panel.parquet"
RES = ROOT / "Antigravity-Research/results"
RES.mkdir(parents=True, exist_ok=True)


def compute_ln_ebw(l_eff: np.ndarray, r_res: np.ndarray, f_mix: np.ndarray, alpha: np.ndarray, params: tuple[float, float, float, float]) -> np.ndarray:
    """Closed-form Expressive-Credit Bandwidth (EBW) capturing both skip-collapse & depth decay."""
    lam_g, beta_L, lam_a, alpha_star = params
    eps_b = 0.05
    f_comp = np.clip(f_mix, 0.05, 1.0)
    r = np.clip(r_res, 0.0, 1.0)
    L = np.maximum(l_eff, 0.0)
    # Term 1: non-bypassed computational capacity (penalizes pure-skip R_res -> 1)
    cap_term = np.log(eps_b + f_comp * (1.0 - r * r))
    # Term 2: vanishing-gradient credit decay for deep plain nets (R_res -> 0, L large)
    grad_term = -lam_g * L * (1.0 - r)
    # Term 3: compositional depth expressivity gain
    depth_term = beta_L * np.log1p(L)
    # Term 4: aspect ratio optimum
    aspect_term = -lam_a * np.clip(alpha - alpha_star, -6.0, 6.0) ** 2
    return cap_term + grad_term + depth_term + aspect_term


def build_five_term_matrix(df: pd.DataFrame, ebw_params: tuple[float, float, float, float]) -> np.ndarray:
    """Exact 5-term (6-col) reference-differenced physical feature matrix."""
    d_ebw = (
        compute_ln_ebw(df["l_eff"].to_numpy(float), df["r_res"].to_numpy(float), df["f_mix"].to_numpy(float), df["alpha_aspect"].to_numpy(float), ebw_params)
        - compute_ln_ebw(df["ref_l_eff"].to_numpy(float), df["ref_r_res"].to_numpy(float), df["ref_f_mix"].to_numpy(float), df["ref_alpha_aspect"].to_numpy(float), ebw_params)
    )
    d_kappa = df["kappa_adapt"].to_numpy(float) - df["ref_kappa_adapt"].to_numpy(float)
    d_gamma = np.log(df["gamma_mem"].to_numpy(float) + 0.05) - np.log(df["ref_gamma_mem"].to_numpy(float) + 0.05)
    d_sact = (-df["log_s_act"].to_numpy(float)) - (-df["ref_log_s_act"].to_numpy(float))  # log10(N_tot/N_act) gain!
    # Compute scale delta (prefer C_train; fallback to active params/fwd flops)
    lc = np.where(np.isfinite(df["log_compute_train_flops"].to_numpy(float)), df["log_compute_train_flops"].to_numpy(float), df["log_params_active"].to_numpy(float))
    rc = np.where(np.isfinite(df["ref_log_compute_train_flops"].to_numpy(float)), df["ref_log_compute_train_flops"].to_numpy(float), df["ref_log_params_active"].to_numpy(float))
    d_logC = np.clip(lc - rc, -6.0, 6.0)
    # Term 5b: inductive-bias alignment delta (sharing/partition match to modality)
    d_align = (df["align_share_spatial"].to_numpy(float) - df["ref_align_share_spatial"].to_numpy(float)) + (
        df["align_partition_tabular"].to_numpy(float) - df["ref_align_partition_tabular"].to_numpy(float)
    ) + (df["align_attn_seq_or_mm"].to_numpy(float) - df["ref_align_attn_seq_or_mm"].to_numpy(float))
    return np.column_stack([d_ebw, d_kappa, d_gamma, d_sact, d_logC, d_align])


FIVE_TERM_NAMES = ["d_ln_EBW", "d_kappa_adapt", "d_ln_gamma_mem", "d_log10_sparsity", "d_log10_compute", "d_inductive_align"]


def fit_predict_5term(df_tr: pd.DataFrame, y_tr: np.ndarray, df_te: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, dict]:
    """Fit EBW physical hyperparams (lam_g, beta_L, lam_a, alpha*) + linear weights STRICTLY in fold."""
    # Fast subsample for EBW tuning
    if len(df_tr) > 3000:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(df_tr), 3000, replace=False)
        d_tune = df_tr.iloc[idx]
        y_tune = y_tr[idx]
    else:
        d_tune, y_tune = df_tr, y_tr

    def loss_fn(theta):
        lam_g, beta_L, lam_a, a_star = float(np.clip(theta[0], 0.0, 0.5)), float(np.clip(theta[1], -0.5, 1.5)), float(np.clip(theta[2], 0.0, 0.5)), float(np.clip(theta[3], -2.0, 6.0))
        X = build_five_term_matrix(d_tune, (lam_g, beta_L, lam_a, a_star))
        # Ridge fit with zero intercept (exact identity law: Phi(A)=Phi(A_ref) -> ln(Q/Q_ref)=0!)
        A = X.T @ X + 1.0 * np.eye(X.shape[1])
        w = np.linalg.solve(A, X.T @ y_tune)
        pred = X @ w
        return float(np.mean((y_tune - pred) ** 2))

    # Multi-start bounded Nelder-Mead
    best_res = None
    for init in [(0.05, 0.2, 0.02, 1.5), (0.15, 0.5, 0.05, 2.5), (0.01, 0.0, 0.01, 0.5)]:
        res = minimize(loss_fn, init, method="Nelder-Mead", options={"maxiter": 60, "xatol": 1e-2})
        if best_res is None or res.fun < best_res.fun:
            best_res = res
    ebw_opt = (
        float(np.clip(best_res.x[0], 0.0, 0.5)),
        float(np.clip(best_res.x[1], -0.5, 1.5)),
        float(np.clip(best_res.x[2], 0.0, 0.5)),
        float(np.clip(best_res.x[3], -2.0, 6.0)),
    )
    X_tr = build_five_term_matrix(df_tr, ebw_opt)
    X_te = build_five_term_matrix(df_te, ebw_opt)
    # Zero-intercept ridge enforces physical identity: A == A_ref => rel_err == 1.000!
    A = X_tr.T @ X_tr + 1.0 * np.eye(X_tr.shape[1])
    w = np.linalg.solve(A, X_tr.T @ y_tr)
    tr_pred = X_tr @ w
    te_pred = np.clip(X_te @ w, float(np.percentile(y_tr, 0.5)) - 1.5, float(np.percentile(y_tr, 99.5)) + 1.5)
    q90 = float(np.percentile(np.abs(y_tr - tr_pred), 90)) * 1.25
    info = {"ebw_params": list(ebw_opt), "weights": dict(zip(FIVE_TERM_NAMES, w.tolist()))}
    return te_pred, np.full(len(te_pred), q90), info


def build_seq_moe_v2_anchored() -> pd.DataFrame:
    """Build expanded Cycle 2 Sequence + MoE controlled panel anchored to paper baselines."""
    v2 = pd.read_parquet(NORM / "paper_controlled_tables_v2.parquet")
    seq = v2[v2["arxiv_id"].isin(["2501.00663", "2405.21060", "2312.06635", "2101.03961", "2412.19437"])].copy()

    def seq_phi(row):
        nm = str(row["model_name"]).lower()
        pt = float(row["params_total"]) if pd.notna(row["params_total"]) else 340e6
        pa = float(row["params_active"]) if pd.notna(row["params_active"]) else pt
        T = float(row["context_length"]) if pd.notna(row["context_length"]) else 2048.0
        L = 24.0 if pa >= 250e6 else 12.0
        d = math.sqrt(max(pa / (12.0 * L), 64.0))
        sp = eaf._seq_arch_spec(nm, pa, T)
        if "t5" in nm or "switch" in nm or "moe" in nm or "dsv3" in nm:
            sp.update(family="MoE_Transformer" if pa < pt else "Transformer", d_mix=1.0, kappa=0.95, r_res=0.92, f_mix=0.35, state=2 * L * d * T, attn=1.0, rec=0.0, era=2021)
        if "rwkv" in nm:
            sp.update(family="LinearAttn_StaticDecay", d_mix=10.0, kappa=0.45, r_res=0.88, f_mix=0.28, state=L * d * 16, attn=0.0, rec=1.0, era=2023)
        c_tr = float(row["compute_train_flops"]) if pd.notna(row["compute_train_flops"]) else 6.0 * pa * 15e9
        s_act = float(np.clip(pa / max(pt, 1.0), 1e-4, 1.0))
        return {
            "family_group": sp["family"],
            "l_eff": sp["L"] * 0.6,
            "r_res": sp["r_res"],
            "f_mix": sp["f_mix"],
            "alpha_aspect": math.log(max(sp["d"], 1.0) / max(sp["L"] * 0.6, 1.0)),
            "kappa_adapt": sp["kappa"],
            "gamma_mem": float(np.clip(math.log1p(sp["state"]) / max(math.log1p(T * sp["d"]), 1.0), 0.0, 1.5)),
            "log_s_act": math.log10(s_act),
            "log_compute_train_flops": math.log10(max(c_tr, 1.0)),
            "log_params_active": math.log10(max(pa, 1.0)),
            "align_share_spatial": 0.0,
            "align_partition_tabular": 0.0,
            "align_attn_seq_or_mm": sp["attn"],
        }

    # Anchor per dataset to the Transformer / Pythia / T5-Base / SmallMoE baseline inside that EXACT dataset!
    rows = []
    for ds, grp in seq.groupby("dataset"):
        # Select baseline row
        ref_cand = grp[grp["model_name"].str.contains(r"Transformer\+\+|Pythia-|T5-Base|SmallMoE", case=False, regex=True)]
        if len(ref_cand) == 0:
            continue
        ref_row = ref_cand.iloc[0]
        ref_phi = seq_phi(ref_row)
        # Convert metric to positive loss/error (lower=better)
        def to_err(r):
            mn = str(r["metric_name"])
            v = float(r["metric_value"])
            if mn == "avg_commonsense_acc":
                return max(1.0 - v / 100.0, 1e-3)
            if mn in ("wikitext_ppl", "lambada_ppl", "pile_ppl"):
                return max(math.log(max(v, 1.01)), 0.01)
            return max(v, 0.01)

        ref_e = to_err(ref_row)
        for _, r in grp.iterrows():
            if r["model_name"] == ref_row["model_name"]:
                continue
            phi = seq_phi(r)
            rec = {
                "regime": "SeqMoE_v2",
                "modality": "Language",
                "paper_group": str(r["source_id"]),
                "dataset_group": str(ds),
                "family_group": phi["family_group"],
                "model_name": str(r["model_name"]),
                "metric_name": str(r["metric_name"]),
                "rel_err": to_err(r) / ref_e,
                "raw_err": to_err(r),
                "ref_err": ref_e,
            }
            for k, v in phi.items():
                if k != "family_group":
                    rec[k] = v
            for k, v in ref_phi.items():
                if k != "family_group":
                    rec[f"ref_{k}"] = v
            rows.append(rec)
    return pd.DataFrame(rows)


def attach_reference_cols(df: pd.DataFrame, ref_df_map: dict[str, dict], group_col: str, err_col: str = "raw_err_01") -> pd.DataFrame:
    phi_cols = ["l_eff", "r_res", "f_mix", "alpha_aspect", "kappa_adapt", "gamma_mem", "log_s_act",
                "log_compute_train_flops", "log_params_active", "align_share_spatial", "align_partition_tabular", "align_attn_seq_or_mm"]
    d = df[df[group_col].isin(ref_df_map.keys())].copy()
    d["ref_err"] = d[group_col].map(lambda k: ref_df_map[k]["err"])
    for c in phi_cols:
        d[f"ref_{c}"] = d[group_col].map(lambda k, col=c: ref_df_map[k][col])
    d["rel_err"] = d[err_col] / np.maximum(d["ref_err"], 1e-4)
    return d[(d["rel_err"] > 0.02) & (d["rel_err"] < 30.0) & np.isfinite(d["rel_err"])].copy()


def build_all_anchored_regimes(panel: pd.DataFrame) -> pd.DataFrame:
    """Build unified anchored panel across 6 modalities for Theory v1.0 & Anchored LOMO!"""
    phi_cols = ["l_eff", "r_res", "f_mix", "alpha_aspect", "kappa_adapt", "gamma_mem", "log_s_act",
                "log_compute_train_flops", "log_params_active", "align_share_spatial", "align_partition_tabular", "align_attn_seq_or_mm"]

    def make_ref_dict(sub: pd.DataFrame, mask: pd.Series, gcol: str) -> dict:
        out = {}
        for g, grp in sub.groupby(gcol):
            cand = grp[mask.reindex(grp.index, fill_value=False)]
            if len(cand) == 0:
                cand = grp
            row = cand.median(numeric_only=True)
            d = {"err": float(row["raw_err_01"])}
            for c in phi_cols:
                d[c] = float(row[c]) if c in row and np.isfinite(row[c]) else 0.0
            out[g] = d
        return out

    parts = []

    # 1. Vision — NB201 (non-deg sample 6k)
    nb = panel[(panel["regime"] == "NB201") & (panel["nb201_n_active_edges"] >= 4) & (panel["raw_err_01"] > 0.005)].copy()
    nb_refs = make_ref_dict(nb, nb["nb201_n_conv3"].between(2, 4) & (nb["nb201_n_skip"] == 0), "dataset_group")
    nb_a = attach_reference_cols(nb, nb_refs, "dataset_group").sample(n=6000, random_state=42)
    nb_a["regime"] = "NB201_Anchored"
    parts.append(nb_a)

    # 2. Vision — NDS CIFAR-10 (ResNet anchored)
    nds = panel[(panel["regime"] == "NDS") & (panel["dataset_group"] == "nds_CIFAR10") & (panel["raw_err_01"] > 0.005)].copy()
    nds_refs = make_ref_dict(nds, nds["family_group"] == "ResNet", "dataset_group")
    nds_a = attach_reference_cols(nds, nds_refs, "dataset_group").sample(n=min(6000, len(nds)), random_state=42)
    nds_a["regime"] = "NDS_Anchored"
    parts.append(nds_a)

    # 3. Tabular — LCDB (Linear anchored at matched dataset + size bucket)
    lc = panel[(panel["regime"] == "LCDB") & (panel["raw_err_01"] > 0.005) & (panel["raw_err_01"] < 0.90)].copy()
    lc["ds_sz"] = lc["dataset_group"].astype(str) + "@" + lc["train_samples"].astype(int).astype(str)
    lin_only = lc[lc["family_group"] == "Linear"].groupby("ds_sz").median(numeric_only=True)
    lc_refs = {}
    for k, r in lin_only.iterrows():
        if r["raw_err_01"] > 0.01:
            d = {"err": float(r["raw_err_01"])}
            for c in phi_cols:
                d[c] = float(r[c]) if c in r and np.isfinite(r[c]) else 0.0
            lc_refs[k] = d
    lc_a = attach_reference_cols(lc[lc["family_group"] != "Linear"], lc_refs, "ds_sz").sample(n=6000, random_state=42)
    lc_a["regime"] = "LCDB_Anchored"
    parts.append(lc_a)

    # 4. Graph — GraphGym (stack+add anchored)
    gg = panel[(panel["regime"] == "GraphGym") & (panel["raw_err_01"] > 0.005) & (panel["raw_err_01"] < 0.90)].copy()
    gg_refs = make_ref_dict(gg, gg["family_group"].str.contains("stack_add"), "dataset_group")
    gg_a = attach_reference_cols(gg, gg_refs, "dataset_group")
    gg_a["regime"] = "GraphGym_Anchored"
    parts.append(gg_a)

    # 5. Multimodal — OpenCLIP (ViT-B anchored)
    oc = panel[(panel["regime"] == "OpenCLIP") & (panel["raw_err_01"] > 0.01)].copy()
    oc_refs = make_ref_dict(oc, oc["family_group"] == "OpenCLIP_ViT_B", "dataset_group")
    oc_a = attach_reference_cols(oc[oc["family_group"] != "OpenCLIP_ViT_B"], oc_refs, "dataset_group")
    oc_a["regime"] = "OpenCLIP_Anchored"
    parts.append(oc_a)

    # 6. Language + MoE (expanded v2 controlled tables: Titans + Mamba-2 + GLA + Switch + DeepSeek-V3)
    sm = build_seq_moe_v2_anchored()
    parts.append(sm)

    # 7. Diffusion — DiT/SiT (DiT-B/L matched steps anchored)
    dif = panel[(panel["regime"] == "Paper_Diffusion") & (panel["target_type"] == "fid50k")].copy()
    dif_refs = {}
    for g, grp in dif.groupby("dataset_group"):
        cand = grp[grp["family_group"] == "Diffusion_Transformer"]
        if len(cand) >= 2:
            r = cand.sort_values("params_total").iloc[len(cand) // 2]
            d = {"err": float(r["raw_target"])}
            for c in phi_cols:
                d[c] = float(r[c]) if c in r and np.isfinite(r[c]) else 0.0
            dif_refs[g] = d
    if dif_refs:
        dif_a = attach_reference_cols(dif, dif_refs, "dataset_group", err_col="raw_target")
        dif_a["regime"] = "Diffusion_Anchored"
        parts.append(dif_a)

    keep = ["regime", "modality", "paper_group", "dataset_group", "family_group", "rel_err"] + phi_cols + [f"ref_{c}" for c in phi_cols]
    comb = pd.concat([[p[c] for c in keep if c in p] and p.reindex(columns=keep) for p in parts], ignore_index=True)
    # Fill any missing ref/phi safely with 0
    for c in phi_cols + [f"ref_{c}" for c in phi_cols]:
        comb[c] = pd.to_numeric(comb[c], errors="coerce").fillna(0.0)
    return comb[comb["rel_err"].notna() & np.isfinite(comb["rel_err"]) & (comb["rel_err"] > 0.02) & (comb["rel_err"] < 25.0)].reset_index(drop=True)


def eval_suite(df: pd.DataFrame, suite_name: str, group_col: str, max_folds: int = 8) -> tuple[list[dict], dict]:
    grps = sorted(df[group_col].dropna().unique().tolist())
    if len(grps) < 2:
        return [], {}
    folds = [grps[k::max_folds] for k in range(max_folds)] if len(grps) > max_folds else [[g] for g in grps]
    # Compare 3 models: FiveTerm_EBW_Law (zero-intercept!), Diff_Ridge_6feat, Diff_HGB_Diagnostic
    results = []
    last_info = {}
    for mname in ["FiveTerm_EBW_Law", "Diff_Ridge_6feat", "Diff_HGB_Diagnostic"]:
        yts, yps, hws = [], [], []
        for vg in folds:
            tr = ~df[group_col].isin(vg)
            te = df[group_col].isin(vg)
            if tr.sum() < 12 or te.sum() < 1:
                continue
            d_tr, d_te = df.loc[tr], df.loc[te]
            y_tr = np.log(d_tr["rel_err"].to_numpy(float))
            y_te = d_te["rel_err"].to_numpy(float)
            if mname == "FiveTerm_EBW_Law":
                yp_l, hw_l, info = fit_predict_5term(d_tr, y_tr, d_te)
                last_info = info
            else:
                X_tr = build_five_term_matrix(d_tr, (0.08, 0.25, 0.02, 1.5))
                X_te = build_five_term_matrix(d_te, (0.08, 0.25, 0.02, 1.5))
                if mname == "Diff_Ridge_6feat":
                    sc = StandardScaler().fit(X_tr)
                    m = Ridge(alpha=5.0).fit(sc.transform(X_tr), y_tr)
                    tr_p = m.predict(sc.transform(X_tr))
                    yp_l = np.clip(m.predict(sc.transform(X_te)), float(np.percentile(y_tr, 0.5)) - 1.5, float(np.percentile(y_tr, 99.5)) + 1.5)
                else:
                    m = HistGradientBoostingRegressor(max_depth=5, max_iter=80, learning_rate=0.08, min_samples_leaf=15, random_state=42).fit(X_tr, y_tr)
                    tr_p = m.predict(X_tr)
                    yp_l = np.clip(m.predict(X_te), float(np.percentile(y_tr, 0.5)) - 1.5, float(np.percentile(y_tr, 99.5)) + 1.5)
                q90 = float(np.percentile(np.abs(y_tr - tr_p), 90)) * 1.25
                hw_l = np.full(len(yp_l), q90)
            yp = np.exp(yp_l)
            yts.append(y_te)
            yps.append(yp)
            hws.append(yp * (np.exp(hw_l) - 1.0))
        if not yts:
            continue
        metrics = rmv.compute_goal_e_metrics(np.concatenate(yts), np.concatenate(yps), np.concatenate(hws))
        metrics.update({"suite": suite_name, "group_col": group_col, "model": mname, "n_groups": len(grps), "n_folds": len(folds)})
        results.append(metrics)
    return results, last_info


def main() -> None:
    panel = pd.read_parquet(PANEL_PATH)
    anc = build_all_anchored_regimes(panel)
    print(f"[ANCHORED v1.0] Total rows={len(anc):,} across {anc['regime'].nunique()} regimes, {anc['modality'].nunique()} modalities")
    print(anc.groupby(["regime", "modality"]).agg(rows=("rel_err", "size"), papers=("paper_group", "nunique"), fams=("family_group", "nunique")).to_string())

    # Balanced cross-modality subset for Unified Anchored LOMO/LOFO/LOPO
    bal = anc.groupby("modality", group_keys=False).apply(lambda g: g.sample(n=min(len(g), 1500), random_state=42), include_groups=False)
    bal = anc.loc[bal.index].copy()

    all_res = []
    fitted_heads = {}
    suites = [
        ("V1_NB201_LODO", anc[anc["regime"] == "NB201_Anchored"], "dataset_group", 3),
        ("V1_NDS_LOFO", anc[anc["regime"] == "NDS_Anchored"], "family_group", 8),
        ("V1_SeqMoE_v2_LOPO", anc[anc["regime"] == "SeqMoE_v2"], "paper_group", 5),
        ("V1_SeqMoE_v2_LOFO", anc[anc["regime"] == "SeqMoE_v2"], "family_group", 8),
        ("V1_LCDB_LODO", anc[anc["regime"] == "LCDB_Anchored"], "dataset_group", 8),
        ("V1_GraphGym_LODO", anc[anc["regime"] == "GraphGym_Anchored"], "dataset_group", 8),
        ("V1_OpenCLIP_LOFO", anc[anc["regime"] == "OpenCLIP_Anchored"], "family_group", 2),
        ("V1_Unified_Anchored_LOMO", bal, "modality", 6),
        ("V1_Unified_Anchored_LOFO", bal, "family_group", 8),
        ("V1_Unified_Anchored_LOPO", bal, "paper_group", 8),
    ]
    for sname, sdf, gcol, mf in suites:
        res, info = eval_suite(sdf, sname, gcol, max_folds=mf)
        all_res.extend(res)
        # Fit final head on full regime slice for Calculator v1.0
        _, hw_full, head_info = fit_predict_5term(sdf, np.log(sdf["rel_err"].to_numpy(float)), sdf.iloc[:1])
        fitted_heads[sname] = {"n": int(len(sdf)), "q90_log": float(hw_full[0]), **head_info}
        hit = [r for r in res if r["model"] == "FiveTerm_EBW_Law"]
        hgb = [r for r in res if r["model"] == "Diff_HGB_Diagnostic"]
        if hit:
            h = hit[0]
            hb = f"{hgb[0]['mdape_pct']:.2f}%" if hgb else "—"
            print(f"  {sname:26s} | 5Term MdAPE={h['mdape_pct']:6.2f}% (P90={h['p90_pct']:6.2f}%, <=1%={h['within_1pct']:4.1f}%, <=10%={h['within_10pct']:5.1f}%, R2={h['r2_log']:+.3f}) | HGB={hb}")

    # Direct physical diagnostic: MoE s_act effect in Switch/DeepSeek & kappa_adapt in SeqMoE_v2
    sm = anc[anc["regime"] == "SeqMoE_v2"].copy()
    r_kappa_seq = float(np.corrcoef(sm["kappa_adapt"] - sm["ref_kappa_adapt"], np.log(sm["rel_err"]))[0, 1]) if len(sm) > 5 else np.nan
    r_sact_seq = float(np.corrcoef((-sm["log_s_act"]) - (-sm["ref_log_s_act"]), np.log(sm["rel_err"]))[0, 1]) if (sm["log_s_act"] != sm["ref_log_s_act"]).sum() >= 3 else np.nan
    r_gamma_seq = float(np.corrcoef(np.log(sm["gamma_mem"] + 0.05) - np.log(sm["ref_gamma_mem"] + 0.05), np.log(sm["rel_err"]))[0, 1]) if len(sm) > 5 else np.nan

    # Direct global 5-Term fit for Calculator v1.0 Mode A + Modality-specific intercepts for Mode B
    _, hw_glob, glob_info = fit_predict_5term(bal, np.log(bal["rel_err"].to_numpy(float)), bal.iloc[:1])
    X_glob = build_five_term_matrix(bal, tuple(glob_info["ebw_params"]))
    cov = np.cov(X_glob, rowvar=False) + 0.1 * np.eye(X_glob.shape[1])
    cov_inv = np.linalg.inv(cov)
    d2 = np.einsum("ij,jk,ik->i", X_glob, cov_inv, X_glob)

    # Modality-specific baseline raw error medians (fixing Cycle 1 pooled 0.995 clipping bug!)
    mod_baselines = {}
    for mod, grp in panel[panel["raw_err_01"].notna()].groupby("modality"):
        mod_baselines[mod] = {
            "median_raw_err": float(grp["raw_err_01"].median()),
            "p10_raw_err": float(grp["raw_err_01"].quantile(0.10)),
            "p90_raw_err": float(grp["raw_err_01"].quantile(0.90)),
            "n": int(len(grp)),
        }
    # Typical scaling slopes gamma_mod (d ln err / d ln C) for converting rel_err -> local M_eff
    gamma_mod_map = {"Language": -0.06, "Vision": -0.14, "Tabular": -0.12, "Graph": -0.10, "Multimodal": -0.15, "Diffusion": -0.22, "Audio": -0.15}

    calc_v1 = {
        "version": "1.0.0-cycle2-theory-v1",
        "feature_names": FIVE_TERM_NAMES,
        "global_anchored_head": {
            "n": int(len(bal)),
            "q90_log": float(hw_glob[0]),
            "cov_inv": cov_inv.tolist(),
            "mahalanobis_p95": float(np.sqrt(np.percentile(d2, 95))),
            "mahalanobis_p99": float(np.sqrt(np.percentile(d2, 99))),
            **glob_info,
        },
        "regime_heads": {
            "Language": fitted_heads.get("V1_SeqMoE_v2_LOPO", {}),
            "Vision": fitted_heads.get("V1_NDS_LOFO", {}),
            "Vision_DAG": fitted_heads.get("V1_NB201_LODO", {}),
            "Tabular": fitted_heads.get("V1_LCDB_LODO", {}),
            "Graph": fitted_heads.get("V1_GraphGym_LODO", {}),
            "Multimodal": fitted_heads.get("V1_OpenCLIP_LOFO", {}),
        },
        "modality_baselines": mod_baselines,
        "modality_scaling_slopes": gamma_mod_map,
    }
    (RES / "calculator_model_v1.0.json").write_text(json.dumps(calc_v1, indent=2))

    df_out = pd.DataFrame(all_res)
    df_out.to_csv(RES / "theory_v1_ood_metrics.csv", index=False)
    (RES / "theory_v1_ood_metrics.json").write_text(json.dumps(all_res, indent=2))

    def gm(sq, m="FiveTerm_EBW_Law"):
        h = df_out[(df_out["suite"] == sq) & (df_out["model"] == m)]
        return float(h["mdape_pct"].iloc[0]) if len(h) else np.nan

    summary = {
        "seq_moe_v2_diagnostics": {
            "n_rows": int(len(sm)),
            "n_papers": int(sm["paper_group"].nunique()),
            "r_delta_kappa_vs_ln_rel_err": r_kappa_seq,
            "r_delta_sparsity_vs_ln_rel_err": r_sact_seq,
            "r_delta_gamma_mem_vs_ln_rel_err": r_gamma_seq,
        },
        "cycle1_vs_cycle2_comparison": {
            "Unified_LOMO_raw_v01_vs_Anchored_LOMO_v1": {"v01_mdape_pct": 99.52, "v1_mdape_pct": gm("V1_Unified_Anchored_LOMO")},
            "Unified_LOFO_raw_v01_vs_Anchored_LOFO_v1": {"v01_mdape_pct": 40.68, "v1_mdape_pct": gm("V1_Unified_Anchored_LOFO")},
            "Unified_LOPO_raw_v01_vs_Anchored_LOPO_v1": {"v01_mdape_pct": 72.11, "v1_mdape_pct": gm("V1_Unified_Anchored_LOPO")},
            "NB201_LODO_raw_v01_vs_EBW_Anchored_v1": {"v01_mdape_pct": 57.68, "v1_mdape_pct": gm("V1_NB201_LODO")},
            "LCDB_LODO_raw_v01_vs_Anchored_v1": {"v01_mdape_pct": 42.47, "v1_mdape_pct": gm("V1_LCDB_LODO")},
            "SeqMoE_v2_LOPO_5Term_mdape_pct": gm("V1_SeqMoE_v2_LOPO"),
            "SeqMoE_v2_LOFO_5Term_mdape_pct": gm("V1_SeqMoE_v2_LOFO"),
        },
        "global_5term_params": glob_info,
    }
    (RES / "theory_v1_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== SEQ+MOE v2 MECHANISTIC CORRELATIONS ===")
    print(json.dumps(summary["seq_moe_v2_diagnostics"], indent=2))
    print("[DONE] Saved theory_v1_ood_metrics.*, theory_v1_summary.json, and calculator_model_v1.0.json")


if __name__ == "__main__":
    main()
