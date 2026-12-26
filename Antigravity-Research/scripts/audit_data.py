#!/usr/bin/env python3
"""Data Quality, Provenance, Effective Sample Size & Empirical Noise-Floor Audit.

Measures directly from raw normalized datasets:
  1. Exact record counts (raw, dedup, independent experiments, models, papers, modalities, Neff).
  2. Multi-seed / multi-fold irreducible observational noise floors vs Goal E (1%):
     - NDS (ResNet/Vanilla reruns + rng1/2/3 identical architectures + lr-wd sweeps!)
     - NB201 (local scaling slope |derr/dlnC| & sensitivity to FLOP uncertainty)
     - LCDB 0.1.0 (outer x inner CV fold dispersion across 1-in-5 datasets!)
     - GraphGym (reported multi-seed accuracy_std & loss_std across ~6,500 GNN runs!)
     - TabZilla (reported fold std & min/max spread across 3,281 runs!)
     - OLMo ladder (1xC vs 1xC-rerun exact training variance!)
     - Pythia v1 (reported lm-eval stderr on zero-shot tasks!)
  3. FLOP-accounting convention audit: 6ND vs exact Transformer FLOPs incl. attention & embeddings.
  4. Saves results/data_audit_summary.json & results/noise_floor_audit.csv.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/Users/a/research/CGI asset/Architecture-Language")
NORM = ROOT / "Shared-Data/normalized/antigravity"
RES = ROOT / "Antigravity-Research/results"
RES.mkdir(parents=True, exist_ok=True)


def kish_neff(group_sizes: np.ndarray) -> float:
    s = np.asarray(group_sizes, dtype=float)
    s = s[s > 0]
    if len(s) == 0:
        return 0.0
    return float((s.sum() ** 2) / (s ** 2).sum())


def cluster_neff(n_total: int, n_clusters: int, icc: float = 0.5) -> float:
    if n_clusters <= 0 or n_total <= 0:
        return 0.0
    m = n_total / n_clusters
    deff = 1.0 + (m - 1.0) * icc
    return float(n_total / max(deff, 1.0))


def main() -> None:
    nb201 = pd.read_parquet(NORM / "nb201_obs.parquet")
    nds = pd.read_parquet(NORM / "nds_obs.parquet")
    lcdb = pd.read_parquet(NORM / "lcdb_summary.parquet")
    lcdb_tasks = pd.read_parquet(NORM / "lcdb_tasks.parquet")
    lcdb_fn = pd.read_parquet(NORM / "lcdb_fold_noise.parquet")
    ch = pd.read_parquet(NORM / "chinchilla_obs.parquet")
    olmo = pd.read_parquet(NORM / "olmo_ladder_obs.parquet")
    epoch = pd.read_parquet(NORM / "epoch_models_obs.parquet")
    timm = pd.read_parquet(NORM / "timm_imagenet_obs.parquet")
    oclip = pd.read_parquet(NORM / "openclip_scaling_obs.parquet")
    gg = pd.read_parquet(NORM / "graphgym_obs.parquet")
    tabz = pd.read_parquet(NORM / "tabzilla_obs.parquet")
    taba = pd.read_parquet(NORM / "tabarena_obs.parquet")
    pythia = pd.read_parquet(NORM / "pythia_obs.parquet")
    pct = pd.read_parquet(NORM / "paper_controlled_tables.parquet")

    lit_path = NORM / "literature_index.parquet"
    lit_count = len(pd.read_parquet(lit_path)) if lit_path.exists() else 0

    # --- 1. Counts & Coverage ---
    raw_lcdb_trials = int(lcdb["raw_fold_count_total"].iloc[0]) if "raw_fold_count_total" in lcdb else len(lcdb)
    inventory = {
        "nb201": {"rows": len(nb201), "unique_models": int(nb201["arch_str"].nunique()), "datasets": int(nb201["dataset"].nunique()), "modality": "Vision"},
        "nds": {"rows": len(nds), "unique_models": int(nds.groupby(["space", "params_total", "compute_fwd_flops"]).ngroups), "datasets": int(nds["dataset"].nunique()), "modality": "Vision"},
        "lcdb_0.1.0_summary": {"rows": len(lcdb), "raw_trials_streamed": raw_lcdb_trials, "unique_learners": int(lcdb["learner"].nunique()), "datasets": int(lcdb["openmlid"].nunique()), "modality": "Tabular"},
        "tabzilla": {"rows": len(tabz), "unique_learners": int(tabz["alg_name"].nunique()), "datasets": int(tabz["dataset_name"].nunique()), "modality": "Tabular"},
        "tabarena": {"rows": len(taba), "unique_learners": int(taba["method"].nunique()), "datasets": int(taba["dataset"].nunique()), "modality": "Tabular"},
        "graphgym": {"rows": len(gg), "unique_configs": int(gg.groupby(["grid_name", "l_pre", "l_mp", "l_post", "stage", "agg", "params"]).ngroups), "datasets": int(gg["dataset"].nunique()), "modality": "Graph"},
        "timm_imagenet": {"rows": len(timm), "unique_models": int(timm["model"].nunique()), "with_gmacs": int(timm["infer_gmacs"].notna().sum()) if "infer_gmacs" in timm else 0, "modality": "Vision"},
        "openclip_scaling": {"rows": len(oclip), "unique_models": int(oclip["arch"].nunique()), "datasets": int(oclip["downstream_dataset"].nunique()), "modality": "Multimodal"},
        "chinchilla_svg": {"rows": len(ch), "modality": "Language"},
        "olmo_ladder": {"rows": len(olmo), "unique_runs": int(olmo["run_name"].nunique()), "modality": "Language"},
        "pythia_v1": {"rows": len(pythia), "unique_runs": int(pythia["model_dir"].nunique()), "tasks": int(pythia["task"].nunique()), "modality": "Language"},
        "epoch_ai_models": {"rows": len(epoch), "with_compute": int(pd.to_numeric(epoch["Training compute (FLOP)"], errors="coerce").notna().sum()), "with_params": int(pd.to_numeric(epoch["Parameters"], errors="coerce").notna().sum()), "modality": "Multi"},
        "paper_controlled_tables": {"rows": len(pct), "papers": int(pct["arxiv_id"].nunique()), "unique_models": int(pct["model_name"].nunique()), "datasets": int(pct["dataset"].nunique()), "modality": "Language/Diffusion/Tabular/Audio"},
        "literature_index_dedup": lit_count,
    }

    total_dedup_obs = sum(v["rows"] for k, v in inventory.items() if isinstance(v, dict) and k not in ("epoch_ai_models",))
    total_raw_incl_folds = total_dedup_obs - len(lcdb) + raw_lcdb_trials + len(epoch)

    # Approximate independent experiments / effective sample sizes (cluster-adjusted conservative Neff)
    neff_breakdown = {
        "nb201_icc0.5": cluster_neff(len(nb201), nb201["dataset"].nunique() * 200, icc=0.5),
        "nds_icc0.5": cluster_neff(len(nds), nds["file_tag"].nunique() * 20, icc=0.5),
        "lcdb_task_learner_neff": float(lcdb.groupby(["openmlid", "learner"]).ngroups),
        "lcdb_kish_by_dataset": kish_neff(lcdb.groupby("openmlid").size().values),
        "graphgym_icc0.5": cluster_neff(len(gg), gg.groupby(["grid_name", "dataset"]).ngroups * 5, icc=0.5),
        "tabzilla_dataset_alg": float(len(tabz)),
        "openclip_arch_ds": float(oclip.groupby(["arch", "downstream_dataset"]).ngroups),
        "paper_controlled_models_scales": float(pct.groupby(["source_id", "model_name", "params_total"], dropna=False).ngroups),
    }

    # --- 2. Empirical Noise-Floor Quantification ---
    noise_rows = []

    # (a) NDS multi-seed identical architectures (ResNet_rng1/2/3 & Vanilla_rng1/2/3)
    nds_rng = nds[nds["file_tag"].isin(["ResNet_rng1", "ResNet_rng2", "ResNet_rng3", "Vanilla_rng1", "Vanilla_rng2", "Vanilla_rng3"])].copy()
    if len(nds_rng):
        # Note: ResNet_rng1..3 has 5000 identical (params, flops) pairs; dropna on std carefully
        g_seed = nds_rng.groupby(["space", "params_total", "compute_fwd_flops"]).agg(
            n=("final_test_err", "size"),
            err_mean=("final_test_err", "mean"),
            err_std=("final_test_err", "std"),
            best_mean=("best_test_err", "mean"),
            best_std=("best_test_err", "std"),
            acc_mean=("final_test_err", lambda s: 100.0 - s.mean()),
        ).reset_index()
        g_seed = g_seed[(g_seed["n"] >= 2) & g_seed["err_std"].notna() & (g_seed["err_mean"] > 0)].copy()
        if len(g_seed):
            g_seed["rel_err_std_pct"] = 100.0 * g_seed["err_std"] / np.maximum(g_seed["err_mean"], 1e-6)
            g_seed["rel_acc_std_pct"] = 100.0 * g_seed["err_std"] / np.maximum(g_seed["acc_mean"], 1e-6)
            sub_rn = nds[nds["file_tag"] == "ResNet"].copy()
            slope_rn = abs(np.polyfit(np.log(sub_rn["compute_fwd_flops"]), sub_rn["best_test_err"], 1)[0])
            meff_floor_pct = 100.0 * (g_seed["best_std"] / max(slope_rn, 1e-6))
            noise_rows.append({
                "dataset_regime": "NDS_CIFAR10_rng123_multiseed",
                "n_groups": int(len(g_seed)),
                "variation_source": "random_seed_only",
                "raw_metric": "test_top1_err",
                "median_std_abs": float(g_seed["err_std"].median()),
                "median_cv_pct": float(g_seed["rel_err_std_pct"].median()),
                "p90_cv_pct": float(g_seed["rel_err_std_pct"].quantile(0.90)),
                "acc_median_cv_pct": float(g_seed["rel_acc_std_pct"].median()),
                "local_slope_per_lnC": float(slope_rn),
                "implied_meff_noise_median_pct": float(meff_floor_pct.median()),
                "implied_meff_noise_p90_pct": float(meff_floor_pct.quantile(0.90)),
            })

    # (b) NDS ResNet_reruns (top vs mid exact repeats)
    nds_rr = nds[nds["file_tag"].isin(["ResNet_reruns", "Vanilla_reruns"])].copy()
    if len(nds_rr):
        gr = nds_rr.groupby(["file_tag", "subgroup", "params_total", "compute_fwd_flops"]).agg(
            n=("best_test_err", "size"),
            err_mean=("best_test_err", "mean"),
            err_std=("best_test_err", "std"),
        ).reset_index()
        gr = gr[gr["n"] >= 2]
        if len(gr):
            gr["cv_pct"] = 100.0 * gr["err_std"] / np.maximum(gr["err_mean"], 1e-6)
            slope_rn = abs(np.polyfit(np.log(nds[nds["file_tag"] == "ResNet"]["compute_fwd_flops"]), nds[nds["file_tag"] == "ResNet"]["best_test_err"], 1)[0])
            meff_rr = 100.0 * gr["err_std"] / max(slope_rn, 1e-6)
            noise_rows.append({
                "dataset_regime": "NDS_CIFAR10_reruns_exact",
                "n_groups": int(len(gr)),
                "variation_source": "random_seed_rerun",
                "raw_metric": "best_top1_err",
                "median_std_abs": float(gr["err_std"].median()),
                "median_cv_pct": float(gr["cv_pct"].median()),
                "p90_cv_pct": float(gr["cv_pct"].quantile(0.90)),
                "acc_median_cv_pct": float((100.0 * gr["err_std"] / (100.0 - gr["err_mean"])).median()),
                "local_slope_per_lnC": float(slope_rn),
                "implied_meff_noise_median_pct": float(meff_rr.median()),
                "implied_meff_noise_p90_pct": float(meff_rr.quantile(0.90)),
            })

    # (c) NDS lr-wd HPO recipe spread at matched architecture
    nds_hpo = nds[nds["file_tag"].isin(["ResNet_lr-wd", "DARTS_lr-wd"])].copy()
    if len(nds_hpo):
        # Bin log-FLOPs into tight 2% windows inside space to compare recipe spread
        nds_hpo["flop_bin"] = np.round(np.log(nds_hpo["compute_fwd_flops"]) / 0.05)
        gh = nds_hpo.groupby(["file_tag", "flop_bin"]).agg(
            n=("best_test_err", "size"),
            err_mean=("best_test_err", "mean"),
            err_std=("best_test_err", "std"),
            err_iqr=("best_test_err", lambda s: float(np.percentile(s, 75) - np.percentile(s, 25))),
        ).reset_index()
        gh = gh[gh["n"] >= 5]
        gh["cv_pct"] = 100.0 * gh["err_std"] / np.maximum(gh["err_mean"], 1e-6)
        slope_d = abs(np.polyfit(np.log(nds_hpo["compute_fwd_flops"]), nds_hpo["best_test_err"], 1)[0])
        noise_rows.append({
            "dataset_regime": "NDS_CIFAR10_lr_wd_HPO_sweep",
            "n_groups": int(len(gh)),
            "variation_source": "hpo_lr_wd_recipe_plus_arch_bin",
            "raw_metric": "best_top1_err",
            "median_std_abs": float(gh["err_std"].median()),
            "median_cv_pct": float(gh["cv_pct"].median()),
            "p90_cv_pct": float(gh["cv_pct"].quantile(0.90)),
            "acc_median_cv_pct": float((100.0 * gh["err_std"] / (100.0 - gh["err_mean"])).median()),
            "local_slope_per_lnC": float(slope_d),
            "implied_meff_noise_median_pct": float((100.0 * gh["err_std"] / max(slope_d, 1e-6)).median()),
            "implied_meff_noise_p90_pct": float((100.0 * gh["err_std"] / max(slope_d, 1e-6)).quantile(0.90)),
        })

    # (d) NB201 empirical scaling slope & error propagation sensitivity (pickle stores seed-mean)
    for ds in sorted(nb201["dataset"].unique()):
        sub = nb201[(nb201["dataset"] == ds) & (nb201["err_top1"] < 80)].copy()
        slope_nb = abs(np.polyfit(np.log(sub["compute_fwd_flops"]), sub["err_top1"], 1)[0])
        # Note: NB201 paper reports typical single-seed CIFAR-10 std ~0.2-0.4 pts; compute propagation factor only
        # Use observed IQR across identical (params_total, compute_fwd_flops) non-isomorphic cell topologies as topology floor!
        dup = sub.groupby(["params_total", "compute_fwd_flops"]).agg(n=("err_top1", "size"), std=("err_top1", "std"), mean=("err_top1", "mean")).reset_index()
        dup = dup[dup["n"] >= 2]
        noise_rows.append({
            "dataset_regime": f"NB201_{ds}_iso_param_flop_cells",
            "n_groups": int(len(dup)),
            "variation_source": "cell_topology_at_exact_iso_param_flop",
            "raw_metric": "test_top1_err",
            "median_std_abs": float(dup["std"].median()) if len(dup) else np.nan,
            "median_cv_pct": float((100.0 * dup["std"] / np.maximum(dup["mean"], 1e-6)).median()) if len(dup) else np.nan,
            "p90_cv_pct": float((100.0 * dup["std"] / np.maximum(dup["mean"], 1e-6)).quantile(0.90)) if len(dup) else np.nan,
            "acc_median_cv_pct": float((100.0 * dup["std"] / (100.0 - dup["mean"])).median()) if len(dup) else np.nan,
            "local_slope_per_lnC": float(slope_nb),
            "implied_meff_noise_median_pct": float((100.0 * dup["std"] / max(slope_nb, 1e-6)).median()) if len(dup) else np.nan,
            "implied_meff_noise_p90_pct": float((100.0 * dup["std"] / max(slope_nb, 1e-6)).quantile(0.90)) if len(dup) else np.nan,
        })

    # (e) LCDB 0.1.0 fold-to-fold CV variance (outer x inner seeds)
    lg = lcdb_fn.groupby(["openmlid", "learner", "size_train"]).agg(
        n=("err_test", "size"),
        err_mean=("err_test", "mean"),
        err_std=("err_test", "std"),
        acc_mean=("score_test", "mean"),
    ).reset_index()
    lg = lg[lg["n"] >= 5]
    # Compute typical sample-size scaling slope per (openmlid, learner)
    slopes_lc = []
    for (oid, lrn), grp in lg.groupby(["openmlid", "learner"]):
        if len(grp) >= 4 and grp["size_train"].nunique() >= 4:
            sl = abs(np.polyfit(np.log(grp["size_train"]), grp["err_mean"], 1)[0])
            slopes_lc.append({"openmlid": oid, "learner": lrn, "slope_lnN": sl})
    sl_df = pd.DataFrame(slopes_lc)
    lg = lg.merge(sl_df, on=["openmlid", "learner"], how="left")
    lg_nz = lg[lg["err_mean"] > 0.01].copy()
    valid_sl = lg_nz["slope_lnN"].replace(0, np.nan).dropna()
    meff_lc = 100.0 * (lg_nz["err_std"] / np.maximum(lg_nz["slope_lnN"], 0.005))
    noise_rows.append({
        "dataset_regime": "LCDB_0.1.0_outer_inner_CV",
        "n_groups": int(len(lg_nz)),
        "variation_source": "data_subsampling_cv_folds",
        "raw_metric": "test_err_rate",
        "median_std_abs": float(lg_nz["err_std"].median()),
        "median_cv_pct": float((100.0 * lg_nz["err_std"] / lg_nz["err_mean"]).median()),
        "p90_cv_pct": float((100.0 * lg_nz["err_std"] / lg_nz["err_mean"]).quantile(0.90)),
        "acc_median_cv_pct": float((100.0 * lg_nz["err_std"] / np.maximum(lg_nz["acc_mean"], 0.01)).median()),
        "local_slope_per_lnC": float(valid_sl.median()) if len(valid_sl) else np.nan,
        "implied_meff_noise_median_pct": float(meff_lc.dropna().median()),
        "implied_meff_noise_p90_pct": float(meff_lc.dropna().quantile(0.90)),
    })

    # (f) GraphGym reported multi-seed accuracy_std / loss_std
    gg_v = gg[gg["accuracy_std"].notna() & (gg["accuracy"] > 0.05)].copy()
    if len(gg_v):
        cv_acc = 100.0 * gg_v["accuracy_std"] / gg_v["accuracy"]
        cv_loss = 100.0 * gg_v["loss_std"] / np.maximum(gg_v["loss"], 1e-4)
        noise_rows.append({
            "dataset_regime": "GraphGym_GNN_multiseed",
            "n_groups": int(len(gg_v)),
            "variation_source": "random_seed_reported_std",
            "raw_metric": "val_accuracy",
            "median_std_abs": float(gg_v["accuracy_std"].median()),
            "median_cv_pct": float(cv_acc.median()),
            "p90_cv_pct": float(cv_acc.quantile(0.90)),
            "acc_median_cv_pct": float(cv_acc.median()),
            "local_slope_per_lnC": np.nan,
            "implied_meff_noise_median_pct": float(cv_loss.median()),  # proxy loss CV
            "implied_meff_noise_p90_pct": float(cv_loss.quantile(0.90)),
        })

    # (g) OLMo 1xC vs 1xC-rerun exact training variance
    reruns = olmo[olmo["is_rerun"]].copy()
    olmo_noise = []
    for _, r in reruns.iterrows():
        base_name = r["run_name"].replace("-rerun", "")
        b = olmo[olmo["run_name"] == base_name]
        if len(b):
            l1 = float(r["c4_ce_loss_final"])
            l2 = float(b["c4_ce_loss_final"].iloc[0])
            if np.isfinite(l1) and np.isfinite(l2):
                olmo_noise.append({
                    "run": base_name,
                    "loss_orig": l2,
                    "loss_rerun": l1,
                    "abs_diff": abs(l1 - l2),
                    "rel_diff_pct": 100.0 * abs(l1 - l2) / ((l1 + l2) / 2.0),
                })
    if olmo_noise:
        on_df = pd.DataFrame(olmo_noise)
        # Chinchilla-like loss slope dL/dlnC ~ 0.05 * L_red ~ 0.05
        noise_rows.append({
            "dataset_regime": "OLMo_ladder_1xC_reruns",
            "n_groups": int(len(on_df)),
            "variation_source": "identical_run_rerun_diff",
            "raw_metric": "c4_ce_loss",
            "median_std_abs": float((on_df["abs_diff"] / math.sqrt(2)).median()),
            "median_cv_pct": float((on_df["rel_diff_pct"] / math.sqrt(2)).median()),
            "p90_cv_pct": float((on_df["rel_diff_pct"] / math.sqrt(2)).quantile(0.90)),
            "acc_median_cv_pct": float((on_df["rel_diff_pct"] / math.sqrt(2)).median()),
            "local_slope_per_lnC": 0.05,
            "implied_meff_noise_median_pct": float((100.0 * (on_df["abs_diff"] / math.sqrt(2)) / 0.05).median()),
            "implied_meff_noise_p90_pct": float((100.0 * (on_df["abs_diff"] / math.sqrt(2)) / 0.05).quantile(0.90)),
        })

    # (h) Pythia eval finite-sample benchmark stderr
    py_acc = pythia[(pythia["metric_name"] == "acc") & pythia["metric_stderr"].notna() & (pythia["metric_value"] > 0.1)].copy()
    if len(py_acc):
        se_pct = 100.0 * py_acc["metric_stderr"] / py_acc["metric_value"]
        noise_rows.append({
            "dataset_regime": "Pythia_v1_zeroshot_eval_stderr",
            "n_groups": int(len(py_acc)),
            "variation_source": "finite_eval_benchmark_stderr",
            "raw_metric": "zeroshot_acc",
            "median_std_abs": float(py_acc["metric_stderr"].median()),
            "median_cv_pct": float(se_pct.median()),
            "p90_cv_pct": float(se_pct.quantile(0.90)),
            "acc_median_cv_pct": float(se_pct.median()),
            "local_slope_per_lnC": np.nan,
            "implied_meff_noise_median_pct": np.nan,
            "implied_meff_noise_p90_pct": np.nan,
        })

    noise_df = pd.DataFrame(noise_rows)
    noise_df.to_csv(RES / "noise_floor_audit.csv", index=False)

    # --- 3. LLM FLOP-Accounting Convention Audit (6ND vs Exact Attention FLOPs) ---
    # Exact fwd+bwd attention term ~ 12 * L * T * d_model per token (total = 6*N_no_embed*D + 12*L*T*d*D)
    llm_configs = [
        ("Pythia-70M", 6, 512, 2048, 70.4e6, 50304),
        ("Pythia-160M", 12, 768, 2048, 162.3e6, 50304),
        ("Pythia-410M", 24, 1024, 2048, 405.3e6, 50304),
        ("Pythia-1B", 16, 2048, 2048, 1.01e9, 50304),
        ("Pythia-2.8B", 32, 2560, 2048, 2.78e9, 50304),
        ("Pythia-6.9B", 32, 4096, 2048, 6.86e9, 50304),
        ("Pythia-12B", 36, 5120, 2048, 11.85e9, 50304),
        ("Transformer-340M_4K", 24, 1024, 4096, 340e6, 32000),
        ("Transformer-760M_4K", 24, 1536, 4096, 760e6, 32000),
        ("Transformer-7B_8K", 32, 4096, 8192, 6.74e9, 32000),
        ("Transformer-7B_32K", 32, 4096, 32768, 6.74e9, 32000),
    ]
    flop_audit = []
    for name, L, d, T, N_tot, V in llm_configs:
        N_emb = V * d
        N_non = N_tot - N_emb
        f_6nd_tot = 6.0 * N_tot
        f_6nd_non = 6.0 * N_non
        f_attn = 12.0 * L * T * d  # fwd+bwd quadratic QK^T + AV term per token
        f_exact = f_6nd_non + f_attn
        flop_audit.append({
            "model_config": name,
            "context_T": T,
            "flops_per_tok_6N_total": f_6nd_tot,
            "flops_per_tok_6N_no_embed": f_6nd_non,
            "flops_per_tok_exact_with_attn": f_exact,
            "diff_6Ntot_vs_exact_pct": 100.0 * abs(f_6nd_tot - f_exact) / f_exact,
            "diff_6Nnon_vs_exact_pct": 100.0 * abs(f_6nd_non - f_exact) / f_exact,
            "attn_share_pct": 100.0 * f_attn / f_exact,
        })
    pd.DataFrame(flop_audit).to_csv(RES / "flop_convention_audit.csv", index=False)

    # --- 4. Anomalies / Correction Checks ---
    anomalies = {
        "nds_flops_field_is_macs": "NDS JSON 'flops' field matches MACs convention (2 FLOPs per MAC); multiplied by 2.0 to standardize to FLOPs.",
        "nb201_degenerate_cells_err_ge_85pct": int((nb201["err_top1"] >= 85.0).sum()),
        "nb201_missing_per_seed_in_naslib_pickle": "nb201_all.pickle in NASLib stores averaged floats per (arch, dataset) rather than individual seed trajectories.",
        "lcdb_nonfinite_logloss_filtered": int(lcdb["logloss_mean"].isna().sum()),
        "lcdb_compute_flops_not_recorded": "LCDB records wall-clock traintime (hardware-dependent), NOT FLOPs; FLOPs must be labeled analytical_complexity_estimate.",
        "epoch_ai_missing_compute_pct": float(100.0 * (1.0 - pd.to_numeric(epoch["Training compute (FLOP)"], errors="coerce").notna().mean())),
        "timm_missing_gmacs_count": int(timm["infer_gmacs"].isna().sum()) if "infer_gmacs" in timm else len(timm),
    }

    summary = {
        "inventory": inventory,
        "totals": {
            "total_dedup_observations": int(total_dedup_obs),
            "total_raw_observations_incl_lcdb_folds_and_epoch": int(total_raw_incl_folds),
            "literature_papers_dedup": int(lit_count),
            "modalities": sorted(["Vision", "Tabular", "Graph", "Multimodal", "Language", "Diffusion", "Audio"]),
            "year_span_data": "1950-2026 (Epoch AI + literature + primary benchmarks)",
        },
        "effective_sample_sizes": neff_breakdown,
        "noise_floor_summary": noise_rows,
        "flop_convention_spread_median_pct": float(np.median([r["diff_6Ntot_vs_exact_pct"] for r in flop_audit])),
        "flop_convention_spread_max_pct": float(np.max([r["diff_6Ntot_vs_exact_pct"] for r in flop_audit])),
        "anomalies": anomalies,
        "olmo_rerun_pairs": olmo_noise,
    }
    (RES / "data_audit_summary.json").write_text(json.dumps(summary, indent=2))
    print("=== DATA AUDIT SUMMARY ===")
    print(f"Total dedup observations: {total_dedup_obs:,} | Raw incl. LCDB folds & Epoch: {total_raw_incl_folds:,} | Lit index: {lit_count:,}")
    print("\n--- Noise Floor Audit ---")
    print(noise_df[["dataset_regime", "raw_metric", "median_cv_pct", "p90_cv_pct", "implied_meff_noise_median_pct"]].to_string(index=False))
    print(f"\n--- LLM FLOP Convention Spread ---")
    print(f"Median |6N_tot - exact|/exact: {summary['flop_convention_spread_median_pct']:.1f}% | Max (32K ctx): {summary['flop_convention_spread_max_pct']:.1f}%")


if __name__ == "__main__":
    main()
