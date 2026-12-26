#!/usr/bin/env python3
"""Pre-Training 5-Axis Mathematical Architecture Feature Extractor Phi(A).

STRICT LEAKAGE GUARD:
  - Outputs ONLY pre-training mathematical/graph/equation descriptors (Levels 0-3)
    and pre-training task meta-features Psi(D) (Level 4).
  - Model names, authors, organizations, publication years, and target metrics are
    NEVER included in feature columns (only preserved separately in metadata/group IDs).

Covers 7 Regimes / 6 Modalities:
  1. NB201 (Vision Cell DAGs — exact graph parser for all 15,625 DAGs)
  2. NDS (Vision Macro & NAS Cells)
  3. timm ImageNet (ResNet, ConvNeXt, ViT, Swin, EfficientNet, MobileNet, MLP-Mixer, EVA, RegNet, DenseNet)
  4. LCDB 0.1.0 (20 classical ML learners + OpenML task meta-features Psi(D))
  5. TabZilla (22 classical + Tabular DL learners + PyMFE meta-features)
  6. GraphGym (GNN design space — exact pre/mp/post layers, skip stage, agg, params)
  7. OpenCLIP Scaling Laws (Multimodal ViT vs ConvNeXt vs ResNet)
  8. Paper Controlled Tables (Titans 15 sequence/hybrid models, DiT/SiT/ADM/LDM, FT-Transformer, Conformer)
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/Users/a/research/CGI asset/Architecture-Language")
NORM = ROOT / "Shared-Data/normalized/antigravity"
OUT_PANEL = ROOT / "Antigravity-Research/data/modeling_panel.parquet"

# Canonical feature sets strictly enforcing the Level 0-4 hierarchy
LEVEL0_COLS = [
    "log_d_mix",
    "kappa_adapt",
    "rho_share",
    "gamma_mem",
    "l_eff_ratio",
    "r_res",
    "chi_op",
    "alpha_aspect",
    "log_s_act",
    "rho_comp",
    "f_mix",
    "is_additive_partition",
    "is_kernel_nonparam",
    "is_multiplicative_gate",
    "is_pairwise_attention",
    "is_recurrent_state",
]

LEVEL1_COLS = LEVEL0_COLS + [
    "log_params_total",
    "log_params_active",
    "log_l_eff",
    "log_width",
    "log_state_cap",
]

LEVEL2_COLS = LEVEL1_COLS + [
    "upd_closed_form",
    "upd_greedy_split",
    "upd_first_order_sgd",
    "upd_nonparam_instance",
    "is_ensemble",
    "has_normalization",
    "has_reg",
]

LEVEL3_COLS = LEVEL2_COLS + [
    "log_compute_train_flops",
    "log_compute_fwd_flops",
    "log_train_size",
    "log_context_len",
]

LEVEL4_COLS = LEVEL3_COLS + [
    "mod_vision",
    "mod_tabular",
    "mod_graph",
    "mod_language",
    "mod_multimodal",
    "mod_diffusion",
    "mod_audio",
    "task_log_n_features",
    "task_log_dimensionality",
    "task_class_entropy",
    "task_log_n_classes",
    "task_minority_ratio",
    "task_attr_entropy",
    "task_autocorrelation",
    "task_max_mutual_info",
    "task_mean_skewness",
    "task_mean_kurtosis",
    # Explicit inductive-bias alignment inner products
    "align_share_spatial",
    "align_partition_tabular",
    "align_attn_seq_or_mm",
    "align_res_depth",
]

FORBIDDEN_SUBSTRINGS = (
    "err", "acc", "loss", "ppl", "fid", "wer", "f1", "auc", "target", "score",
    "year", "author", "org", "model_name", "learner_name", "dataset_name", "paper",
)


def parse_nb201_cell(arch_str: str) -> dict[str, float]:
    """Exact graph-theoretic structural parser for a 4-node NB201 cell DAG."""
    # Format: |op~0|+|op~0|op~1|+|op~0|op~1|op~2|
    stages = [s for s in arch_str.split("|+|")]
    edges = []
    dst_node = 1
    for st in stages:
        parts = [p for p in st.split("|") if p]
        for p in parts:
            op, src = p.split("~")
            edges.append((int(src), dst_node, op))
        dst_node += 1

    counts = {"nor_conv_3x3": 0, "nor_conv_1x1": 0, "avg_pool_3x3": 0, "skip_connect": 0, "none": 0}
    adj = {i: [] for i in range(4)}
    for u, v, op in edges:
        counts[op] = counts.get(op, 0) + 1
        if op != "none":
            adj[u].append((v, op))

    # Enumerate all directed paths from node 0 -> node 3
    paths = []

    def dfs(u: int, ops: list[str]):
        if u == 3:
            paths.append(list(ops))
            return
        for v, op in adj[u]:
            ops.append(op)
            dfs(v, ops)
            ops.pop()

    dfs(0, [])
    if not paths:
        return {
            "n_active_edges": 0.0, "n_paths": 0.0, "r_res": 0.0, "l_eff_cell": 0.0,
            "f_mix_cell": 0.0, "n_conv3": 0.0, "n_conv1": 0.0, "n_pool": 0.0, "n_skip": 0.0, "n_zero": float(counts["none"]),
            "d_mix_cell": 32.0,
        }

    # Highway/skip transmission: fraction of paths containing NO conv OR having at least one skip
    pure_skip_or_pool = sum(1 for p in paths if all(o in ("skip_connect", "avg_pool_3x3") for o in p))
    conv_depths = [sum(1 for o in p if o.startswith("nor_conv")) for p in paths]
    spatial_hops = [sum(1 for o in p if o in ("nor_conv_3x3", "avg_pool_3x3")) for p in paths]
    weighted_ops = 9.0 * counts["nor_conv_3x3"] + 1.0 * counts["nor_conv_1x1"] + 0.25 * counts["avg_pool_3x3"]
    mix_ops = 9.0 * counts["nor_conv_3x3"] + 0.25 * counts["avg_pool_3x3"]
    f_mix_cell = mix_ops / max(weighted_ops, 1e-6)
    l_eff_cell = float(np.mean(conv_depths))
    n_active = sum(counts[k] for k in ("nor_conv_3x3", "nor_conv_1x1", "avg_pool_3x3", "skip_connect"))
    # Direct skip or high fraction of zero-conv paths boosts highway signal flow
    r_res = float(pure_skip_or_pool) / len(paths)
    # Effective spatial mixing path length across 32x32 image with 3 stages (15 cells)
    max_sp = max(spatial_hops)
    d_mix_cell = 32.0 / max(1.0 + 2.0 * max_sp * 5.0, 1.0)
    return {
        "n_active_edges": float(n_active),
        "n_paths": float(len(paths)),
        "r_res": r_res,
        "l_eff_cell": l_eff_cell,
        "f_mix_cell": f_mix_cell,
        "n_conv3": float(counts["nor_conv_3x3"]),
        "n_conv1": float(counts["nor_conv_1x1"]),
        "n_pool": float(counts["avg_pool_3x3"]),
        "n_skip": float(counts["skip_connect"]),
        "n_zero": float(counts["none"]),
        "d_mix_cell": d_mix_cell,
    }


def _zero_task_cols(df: pd.DataFrame) -> pd.DataFrame:
    for c in [
        "mod_vision", "mod_tabular", "mod_graph", "mod_language", "mod_multimodal", "mod_diffusion", "mod_audio",
        "task_log_n_features", "task_log_dimensionality", "task_class_entropy", "task_log_n_classes",
        "task_minority_ratio", "task_attr_entropy", "task_autocorrelation", "task_max_mutual_info",
        "task_mean_skewness", "task_mean_kurtosis",
    ]:
        df[c] = 0.0
    return df


def _finalize_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    # Fill structural defaults safely
    df["l_eff_ratio"] = np.clip(df["l_eff"] / np.maximum(df["depth_nominal"], 1.0), 0.0, 2.0)
    df["log_d_mix"] = np.log2(1.0 + np.maximum(df["d_mix"], 0.0))
    df["log_l_eff"] = np.log1p(np.maximum(df["l_eff"], 0.0))
    df["log_width"] = np.log10(1.0 + np.maximum(df["width_nominal"], 1.0))
    df["alpha_aspect"] = np.log(np.maximum(df["width_nominal"], 1.0) / np.maximum(df["l_eff"], 1.0))
    df["log_s_act"] = np.log10(np.clip(df["params_active"] / np.maximum(df["params_total"], 1.0), 1e-4, 1.0))
    df["log_params_total"] = np.log10(np.maximum(df["params_total"], 1.0))
    df["log_params_active"] = np.log10(np.maximum(df["params_active"], 1.0))
    df["log_state_cap"] = np.log10(1.0 + np.maximum(df["state_capacity"], 0.0))
    df["gamma_mem"] = np.clip(
        np.log1p(np.maximum(df["state_capacity"], 0.0)) / np.maximum(np.log1p(np.maximum(df["context_length"] * df["width_nominal"], 1.0)), 1.0),
        0.0, 1.5,
    )
    df["rho_comp"] = np.where(
        df["compute_fwd_flops"].notna() & (df["compute_fwd_flops"] > 0),
        np.log10(np.maximum(df["compute_fwd_flops"], 1.0) / (2.0 * np.maximum(df["params_active"], 1.0))),
        0.0,
    )
    df["log_compute_train_flops"] = np.where(
        df["compute_train_flops"].notna() & (df["compute_train_flops"] > 0),
        np.log10(np.maximum(df["compute_train_flops"], 1.0)),
        np.nan,
    )
    df["log_compute_fwd_flops"] = np.where(
        df["compute_fwd_flops"].notna() & (df["compute_fwd_flops"] > 0),
        np.log10(np.maximum(df["compute_fwd_flops"], 1.0)),
        np.nan,
    )
    df["log_train_size"] = np.where(
        df["train_samples"].notna() & (df["train_samples"] > 0),
        np.log10(np.maximum(df["train_samples"], 1.0)),
        np.nan,
    )
    df["log_context_len"] = np.log10(1.0 + np.maximum(df["context_length"], 1.0))
    # Explicit inductive-bias alignment terms (Level 4)
    df["align_share_spatial"] = df["rho_share"] * (df["mod_vision"] + df["mod_diffusion"] + df["mod_graph"] + df["mod_multimodal"])
    df["align_partition_tabular"] = df["is_additive_partition"] * df["mod_tabular"]
    df["align_attn_seq_or_mm"] = df["is_pairwise_attention"] * (df["mod_language"] + df["mod_multimodal"] + df["mod_diffusion"] + df["mod_audio"])
    df["align_res_depth"] = df["r_res"] * df["log_l_eff"]
    return df


def extract_nb201() -> pd.DataFrame:
    df = pd.read_parquet(NORM / "nb201_obs.parquet")
    # Parse unique 15,625 DAGs once and map!
    uniq = df["arch_str"].unique()
    parsed = {s: parse_nb201_cell(s) for s in uniq}
    pf = pd.DataFrame.from_dict(parsed, orient="index").reset_index().rename(columns={"index": "arch_str"})
    df = df.merge(pf, on="arch_str", how="left")

    n_img = np.where(df["dataset"] == "ImageNet16-120", 16.0, 32.0)
    out = pd.DataFrame({
        "record_id": "nb201:" + df["dataset"] + ":" + df.index.astype(str),
        "regime": "NB201",
        "source_id": "nasbench201",
        "paper_group": "arxiv:2001.00326",
        "family_group": np.where(df["n_skip"] > 0, "NB201_skip", np.where(df["n_conv3"] > 0, "NB201_conv3_noskip", "NB201_degenerate")),
        "dataset_group": "nb201_" + df["dataset"],
        "modality": "Vision",
        "era_year": 2020,
        "paradigm_group": "Deep_Vision",
        "target_type": "err_rate_01",
        "raw_target": df["err_top1"] / 100.0,
        "raw_err_01": df["err_top1"] / 100.0,
        "n_classes": np.where(df["dataset"] == "ImageNet16-120", 120.0, np.where(df["dataset"] == "cifar100", 100.0, 10.0)),
        "has_exact_flops": True,
        "depth_nominal": 15.0 * 2.0,
        "l_eff": 15.0 * df["l_eff_cell"],
        "width_nominal": 32.0,
        "params_total": np.maximum(df["params_total"], 1000.0),
        "params_active": np.maximum(df["params_total"], 1000.0),
        "state_capacity": 0.0,
        "context_length": n_img * n_img,
        "d_mix": df["d_mix_cell"],
        "kappa_adapt": 0.0,
        "rho_share": 2.4,  # 2D spatial weight sharing over 32x32..8x8 grids
        "r_res": df["r_res"],
        "chi_op": 2.0,
        "f_mix": df["f_mix_cell"],
        "is_additive_partition": 0.0,
        "is_kernel_nonparam": 0.0,
        "is_multiplicative_gate": 0.0,
        "is_pairwise_attention": 0.0,
        "is_recurrent_state": 0.0,
        "upd_closed_form": 0.0,
        "upd_greedy_split": 0.0,
        "upd_first_order_sgd": 1.0,
        "upd_nonparam_instance": 0.0,
        "is_ensemble": 0.0,
        "has_normalization": 1.0,
        "has_reg": 1.0,
        "compute_fwd_flops": df["compute_fwd_flops"],
        "compute_train_flops": df["compute_train_flops"],
        "train_samples": df["train_samples"],
    })
    out = _zero_task_cols(out)
    out["mod_vision"] = 1.0
    out["task_log_n_features"] = np.log10(n_img * n_img * 3.0)
    out["task_log_n_classes"] = np.log10(out["n_classes"])
    out["task_class_entropy"] = np.log2(out["n_classes"])
    out["task_log_dimensionality"] = np.log10((n_img * n_img * 3.0) / out["train_samples"])
    out["nb201_n_conv3"] = df["n_conv3"].values
    out["nb201_n_skip"] = df["n_skip"].values
    out["nb201_n_zero"] = df["n_zero"].values
    out["nb201_n_active_edges"] = df["n_active_edges"].values
    return _finalize_derived_features(out)


def extract_nds() -> pd.DataFrame:
    df = pd.read_parquet(NORM / "nds_obs.parquet")
    # Use core clean evaluation slices (exclude noisy lr-wd sweeps for baseline arch modeling; keep them flagged)
    is_hpo = df["file_tag"].str.contains("lr-wd")
    # Parse residual vs plain
    space = df["space"].astype(str)
    is_plain = space.str.startswith("Vanilla")
    is_cell = ~space.str.startswith(("ResNet", "ResNeXt", "Vanilla"))
    n_img = np.where(df["dataset"] == "ImageNet", 224.0, 32.0)

    # Extract depth cleanly (if missing in ResNeXt/ResNet, parse sum of depths_str digits)
    def parse_depth(row_d, ds):
        if np.isfinite(row_d) and row_d > 0:
            return float(row_d)
        nums = [int(x) for x in re.findall(r"\d+", str(ds))]
        return float(sum(nums) * 3 + 2) if nums else 50.0

    def parse_width(row_w, ws):
        if np.isfinite(row_w) and row_w > 0:
            return float(row_w)
        nums = [int(x) for x in re.findall(r"\d+", str(ws))]
        return float(np.mean(nums)) if nums else 64.0

    depths = np.array([parse_depth(d, ds) for d, ds in zip(df["depth"], df["depths_str"])])
    widths = np.array([parse_width(w, ws) for w, ws in zip(df["width"], df["widths_str"])])
    # Residual ratio: 0.0 for Vanilla plain CNN, 0.85 for ResNet/ResNeXt, 0.55 for NAS cells
    r_res = np.where(is_plain, 0.0, np.where(is_cell, 0.55, 0.85))
    # Approximate mixing fraction (3x3 convs vs 1x1 pointwise)
    f_mix = np.where(is_plain, 0.90, np.where(space.str.contains("ResNeXt"), 0.45, np.where(is_cell, 0.65, 0.70)))
    # Grouping/sparsity approximation for ResNeXt
    g_ratio = np.where(space.str.contains("ResNeXt"), 0.5, 1.0)

    out = pd.DataFrame({
        "record_id": "nds:" + df["file_tag"] + ":" + df.index.astype(str),
        "regime": "NDS",
        "source_id": "nds",
        "paper_group": "arxiv:1905.13214",
        "family_group": df["base_family"].astype(str),
        "dataset_group": "nds_" + df["dataset"].astype(str),
        "modality": "Vision",
        "era_year": 2019,
        "paradigm_group": "Deep_Vision",
        "target_type": "err_rate_01",
        "raw_target": df["best_test_err"] / 100.0,
        "raw_err_01": df["best_test_err"] / 100.0,
        "n_classes": np.where(df["dataset"] == "ImageNet", 1000.0, 10.0),
        "has_exact_flops": True,
        "is_hpo_sweep": is_hpo.values,
        "depth_nominal": depths,
        "l_eff": depths * np.where(is_plain, 1.0, np.where(is_cell, 0.65, 0.50)),
        "width_nominal": widths,
        "params_total": np.maximum(df["params_total"], 1000.0),
        "params_active": np.maximum(df["params_total"], 1000.0),
        "state_capacity": 0.0,
        "context_length": n_img * n_img,
        "d_mix": np.where(df["dataset"] == "ImageNet", 14.0, 6.0),
        "kappa_adapt": 0.0,
        "rho_share": np.where(df["dataset"] == "ImageNet", 3.0, 2.3),
        "r_res": r_res,
        "chi_op": 2.0,
        "f_mix": f_mix,
        "is_additive_partition": 0.0,
        "is_kernel_nonparam": 0.0,
        "is_multiplicative_gate": 0.0,
        "is_pairwise_attention": 0.0,
        "is_recurrent_state": 0.0,
        "upd_closed_form": 0.0,
        "upd_greedy_split": 0.0,
        "upd_first_order_sgd": 1.0,
        "upd_nonparam_instance": 0.0,
        "is_ensemble": 0.0,
        "has_normalization": 1.0,
        "has_reg": (df["wd"].fillna(0) > 0).astype(float),
        "compute_fwd_flops": df["compute_fwd_flops"],
        "compute_train_flops": df["compute_train_flops"],
        "train_samples": df["train_samples"],
    })
    out = _zero_task_cols(out)
    out["mod_vision"] = 1.0
    out["task_log_n_features"] = np.log10(n_img * n_img * 3.0)
    out["task_log_n_classes"] = np.log10(out["n_classes"])
    out["task_class_entropy"] = np.log2(out["n_classes"])
    out["task_log_dimensionality"] = np.log10((n_img * n_img * 3.0) / out["train_samples"])
    # Subsample deterministically to max 25,000 rows (stratified across spaces + ImageNet kept 100%)
    imnet = out[out["dataset_group"] == "nds_ImageNet"]
    c10 = out[(out["dataset_group"] == "nds_CIFAR10") & (~out["is_hpo_sweep"])]
    c10_s = c10.groupby("family_group", group_keys=False).apply(lambda g: g.sample(n=min(len(g), 2500), random_state=42), include_groups=False)
    # Restore family_group lost by include_groups=False
    c10_s = c10.loc[c10_s.index]
    res = pd.concat([imnet, c10_s], ignore_index=True)
    return _finalize_derived_features(res)


def _classical_arch_profile(name: str, n: float, d: float, K: float) -> dict[str, float]:
    """First-principles mechanistic & analytical FLOP profile for classical/tabular ML learners."""
    nl = name.lower()
    n = max(float(n), 4.0)
    d = max(float(d), 1.0)
    K = max(float(K), 2.0)

    # Defaults
    p = {
        "family": "other", "depth": 1.0, "l_eff": 1.0, "width": d, "p_tot": d * K, "p_act": d * K,
        "state": 0.0, "d_mix": 1.0, "kappa": 0.0, "rho_share": 0.0, "r_res": 0.0, "chi": 1.0, "f_mix": 0.2,
        "add_part": 0.0, "kern_np": 0.0, "mult_gate": 0.0, "pair_attn": 0.0, "rec_state": 0.0,
        "u_cf": 0.0, "u_gs": 0.0, "u_sgd": 0.0, "u_np": 0.0, "ens": 0.0, "norm": 0.0, "reg": 0.0,
        "fwd_flops": 2.0 * d * K, "train_flops": 20.0 * n * d * K, "era": 1985,
    }
    if any(k in nl for k in ("dummy", "majority")):
        p.update(family="Dummy", p_tot=K, p_act=K, d_mix=0.0, f_mix=0.0, u_cf=1.0, fwd_flops=K, train_flops=n, era=1950)
    elif any(k in nl for k in ("naivebayes", "nb", "bernoulli", "gaussiannb", "multinomial")):
        p.update(family="NaiveBayes", p_tot=2 * d * K, p_act=2 * d * K, u_cf=1.0, fwd_flops=4 * d * K, train_flops=4 * n * d, era=1966)
    elif any(k in nl for k in ("lda", "discriminant")) and "qda" not in nl:
        p.update(family="Linear", p_tot=d * d + d * K, p_act=d * K, chi=1.0, u_cf=1.0, reg=0.5, fwd_flops=2 * d * K, train_flops=2 * n * d * d + d**3, era=1936)
    elif "qda" in nl:
        p.update(family="Quadratic", p_tot=K * d * d, p_act=K * d * d, chi=2.0, u_cf=1.0, reg=0.5, fwd_flops=2 * K * d * d, train_flops=2 * n * d * d + K * d**3, era=1960)
    elif any(k in nl for k in ("perceptron",)):
        p.update(family="Linear", chi=1.0, u_sgd=1.0, fwd_flops=2 * d * K, train_flops=40 * n * d * K, era=1958)
    elif any(k in nl for k in ("logistic", "ridge", "linear", "svc_linear", "pa", "sgd")):
        p.update(family="Linear", chi=1.0, u_cf=1.0 if "ridge" in nl else 0.0, u_sgd=0.0 if "ridge" in nl else 1.0, reg=1.0, fwd_flops=2 * d * K, train_flops=60 * n * d * K, era=1965)
    elif "knn" in nl:
        k_nn = 5.0
        p.update(family="KNN", p_tot=n * d, p_act=k_nn * d, d_mix=1.0, kappa=1.0, kern_np=1.0, chi=2.0, f_mix=0.9, u_np=1.0, fwd_flops=3 * n * d, train_flops=n * d, era=1967)
    elif any(k in nl for k in ("svc_rbf", "rbf", "svm")):
        nsv = min(n * 0.35, 5000.0)
        p.update(family="SVM_Kernel", p_tot=nsv * d, p_act=nsv * d, kappa=0.8, kern_np=1.0, chi=2.0, f_mix=0.8, u_cf=1.0, reg=1.0, fwd_flops=4 * nsv * d, train_flops=4 * n * n * d, era=1995)
    elif "svc_poly" in nl or "poly" in nl:
        nsv = min(n * 0.35, 5000.0)
        p.update(family="SVM_Kernel", p_tot=nsv * d, p_act=nsv * d, kappa=0.8, kern_np=1.0, chi=3.0, f_mix=0.8, u_cf=1.0, reg=1.0, fwd_flops=4 * nsv * d, train_flops=4 * n * n * d, era=1995)
    elif "svc_sigmoid" in nl:
        nsv = min(n * 0.35, 5000.0)
        p.update(family="SVM_Kernel", p_tot=nsv * d, p_act=nsv * d, kappa=0.8, kern_np=1.0, chi=2.0, f_mix=0.8, u_cf=1.0, reg=1.0, fwd_flops=4 * nsv * d, train_flops=4 * n * n * d, era=1995)
    elif any(k in nl for k in ("extratree", "extra_tree", "extra")):
        nt = 100.0; td = max(2.0, math.log2(n))
        leaves = min(n * 0.25, 2.0 ** min(td, 10))
        p.update(family="ExtraTrees", depth=td, l_eff=td, width=leaves, p_tot=nt * leaves * 3, p_act=nt * td * 2, d_mix=td, kappa=0.5, r_res=0.0, chi=1.5, f_mix=0.5, add_part=1.0, u_gs=1.0, ens=1.0, fwd_flops=nt * td * 4, train_flops=nt * n * math.sqrt(d) * td * 3, era=2006)
    elif any(k in nl for k in ("randomforest", "rf", "forest")):
        nt = 100.0; td = max(2.0, math.log2(n))
        leaves = min(n * 0.25, 2.0 ** min(td, 10))
        p.update(family="RandomForest", depth=td, l_eff=td, width=leaves, p_tot=nt * leaves * 3, p_act=nt * td * 2, d_mix=td, kappa=0.5, r_res=0.0, chi=1.5, f_mix=0.5, add_part=1.0, u_gs=1.0, ens=1.0, fwd_flops=nt * td * 4, train_flops=nt * n * math.sqrt(d) * math.log2(n) * td * 2, era=2001)
    elif any(k in nl for k in ("tree", "dt")):
        td = max(2.0, math.log2(n))
        leaves = min(n * 0.25, 2.0 ** min(td, 10))
        p.update(family="DecisionTree", depth=td, l_eff=td, width=leaves, p_tot=leaves * 3, p_act=td * 2, d_mix=td, kappa=0.5, r_res=0.0, chi=1.5, f_mix=0.5, add_part=1.0, u_gs=1.0, fwd_flops=td * 4, train_flops=n * d * math.log2(n) * td * 2, era=1984)
    elif any(k in nl for k in ("xgboost", "lightgbm", "catboost", "gbdt", "gradientboosting", "xgb", "lgb", "cat", "histgb")):
        nt = 100.0; td = 6.0; leaves = 2.0 ** td
        p.update(family="GBDT", depth=nt, l_eff=td + math.log1p(nt), width=leaves, p_tot=nt * leaves * 3, p_act=nt * td * 2, d_mix=td, kappa=0.5, r_res=0.85, chi=1.5, f_mix=0.5, add_part=1.0, u_gs=1.0, ens=1.0, reg=1.0, fwd_flops=nt * td * 4, train_flops=nt * n * d * td * 8, era=2001 if "gb" in nl and "xg" not in nl and "lgb" not in nl and "cat" not in nl else 2016)
    elif "adaboost" in nl or "ada" in nl:
        nt = 50.0; td = 2.0
        p.update(family="AdaBoost", depth=nt, l_eff=td + math.log1p(nt), width=4.0, p_tot=nt * 6, p_act=nt * 4, d_mix=td, kappa=0.4, r_res=0.7, chi=1.5, f_mix=0.4, add_part=1.0, u_gs=1.0, ens=1.0, fwd_flops=nt * 6, train_flops=nt * n * d * 10, era=1997)
    elif "ft-t" in nl or "ft-transformer" in nl or "ftt" in nl:
        L, w = 3.0, 192.0
        pt = L * (12 * w * w) + d * w * 2
        p.update(family="FT_Transformer", depth=L, l_eff=L, width=w, p_tot=pt, p_act=pt, state=2 * L * w * d, d_mix=1.0, kappa=0.9, r_res=0.9, chi=3.0, f_mix=0.4, pair_attn=1.0, u_sgd=1.0, norm=1.0, reg=1.0, fwd_flops=2 * pt * d * 0.25, train_flops=6 * pt * n * 40, era=2021)
    elif "resnet" in nl:
        L, w = 4.0, 128.0
        pt = L * 2 * w * w + d * w + w * K
        p.update(family="Tabular_ResNet", depth=L, l_eff=L * 0.6, width=w, p_tot=pt, p_act=pt, d_mix=1.0, kappa=0.0, r_res=0.85, chi=2.0, f_mix=0.3, u_sgd=1.0, norm=1.0, reg=1.0, fwd_flops=2 * pt, train_flops=6 * pt * n * 50, era=2021)
    elif any(k in nl for k in ("mlp", "snn", "neural", "tabnet", "node", "autoint", "dcn", "grownet", "danet", "deepfm", "nam")):
        L, w = 3.0, 128.0
        pt = d * w + (L - 1) * w * w + w * K
        is_g = 1.0 if any(x in nl for x in ("tabnet", "node", "autoint")) else 0.0
        p.update(family="MLP_TabDL", depth=L, l_eff=L, width=w, p_tot=pt, p_act=pt, d_mix=1.0, kappa=0.4 * is_g, r_res=0.3 * is_g, chi=2.5 if is_g else 2.0, f_mix=0.3, mult_gate=is_g, u_sgd=1.0, norm=0.5, reg=1.0, fwd_flops=2 * pt, train_flops=6 * pt * n * 50, era=1986 if "mlp" in nl else 2020)
    return p


def extract_lcdb() -> pd.DataFrame:
    df = pd.read_parquet(NORM / "lcdb_summary.parquet")
    tasks = pd.read_parquet(NORM / "lcdb_tasks.parquet")
    t_cols = ["openmlid", "NumberOfFeatures", "Dimensionality", "ClassEntropy", "NumberOfClasses",
              "MajorityClassSize", "MinorityClassSize", "MeanAttributeEntropy", "AutoCorrelation",
              "MaxMutualInformation", "MeanSkewnessOfNumericAtts", "MeanKurtosisOfNumericAtts", "NumberOfInstances"]
    t_keep = [c for c in t_cols if c in tasks.columns]
    df = df.merge(tasks[t_keep], on="openmlid", how="left")
    df["d_feat"] = df["NumberOfFeatures"].fillna(20.0).clip(lower=1.0)
    df["n_cls"] = df["NumberOfClasses"].fillna(2.0).clip(lower=2.0)

    # Filter out degenerate Dummy baselines only when comparing? Keep all, flag family_group="Dummy"
    profs = [_classical_arch_profile(lrn, n, d, k) for lrn, n, d, k in zip(df["learner"], df["size_train"], df["d_feat"], df["n_cls"])]
    pf = pd.DataFrame(profs)

    min_ratio = df["MinorityClassSize"].fillna(1.0) / np.maximum(df["NumberOfInstances"].fillna(2.0), 1.0)
    out = pd.DataFrame({
        "record_id": "lcdb:" + df["openmlid"].astype(str) + ":" + df["learner"].astype(str) + ":" + df["size_train"].astype(str),
        "regime": "LCDB",
        "source_id": "lcdb_0.1.0",
        "paper_group": "lcdb_2022",
        "family_group": pf["family"].values,
        "dataset_group": "lcdb_" + df["openmlid"].astype(str),
        "modality": "Tabular",
        "era_year": pf["era"].values,
        "paradigm_group": np.where(pf["family"].isin(["MLP_TabDL", "Tabular_ResNet", "FT_Transformer"]), "Deep_Tabular", "Classical_ML"),
        "target_type": "err_rate_01",
        "raw_target": df["err_mean"].values,
        "raw_err_01": df["err_mean"].values,
        "n_classes": df["n_cls"].values,
        "has_exact_flops": False,
        "depth_nominal": pf["depth"].values,
        "l_eff": pf["l_eff"].values,
        "width_nominal": pf["width"].values,
        "params_total": np.maximum(pf["p_tot"].values, 1.0),
        "params_active": np.maximum(pf["p_act"].values, 1.0),
        "state_capacity": pf["state"].values,
        "context_length": df["d_feat"].values,
        "d_mix": pf["d_mix"].values,
        "kappa_adapt": pf["kappa"].values,
        "rho_share": pf["rho_share"].values,
        "r_res": pf["r_res"].values,
        "chi_op": pf["chi"].values,
        "f_mix": pf["f_mix"].values,
        "is_additive_partition": pf["add_part"].values,
        "is_kernel_nonparam": pf["kern_np"].values,
        "is_multiplicative_gate": pf["mult_gate"].values,
        "is_pairwise_attention": pf["pair_attn"].values,
        "is_recurrent_state": pf["rec_state"].values,
        "upd_closed_form": pf["u_cf"].values,
        "upd_greedy_split": pf["u_gs"].values,
        "upd_first_order_sgd": pf["u_sgd"].values,
        "upd_nonparam_instance": pf["u_np"].values,
        "is_ensemble": pf["ens"].values,
        "has_normalization": pf["norm"].values,
        "has_reg": pf["reg"].values,
        "compute_fwd_flops": pf["fwd_flops"].values,
        "compute_train_flops": pf["train_flops"].values,
        "train_samples": df["size_train"].astype(float).values,
    })
    out = _zero_task_cols(out)
    out["mod_tabular"] = 1.0
    out["task_log_n_features"] = np.log10(df["d_feat"].values)
    out["task_log_dimensionality"] = np.log10(np.maximum(df["Dimensionality"].fillna(df["d_feat"] / np.maximum(df["size_train"], 1.0)).values, 1e-6))
    out["task_class_entropy"] = df["ClassEntropy"].fillna(np.log2(df["n_cls"])).values
    out["task_log_n_classes"] = np.log10(df["n_cls"].values)
    out["task_minority_ratio"] = np.clip(min_ratio.values, 0.0, 0.5)
    out["task_attr_entropy"] = df["MeanAttributeEntropy"].fillna(0.0).values
    out["task_autocorrelation"] = df["AutoCorrelation"].fillna(0.0).values
    out["task_max_mutual_info"] = df["MaxMutualInformation"].fillna(0.0).values
    out["task_mean_skewness"] = np.clip(df["MeanSkewnessOfNumericAtts"].fillna(0.0).values, -10, 10)
    out["task_mean_kurtosis"] = np.log1p(np.clip(df["MeanKurtosisOfNumericAtts"].fillna(0.0).values, 0, 1000))
    return _finalize_derived_features(out)


def extract_tabzilla() -> pd.DataFrame:
    df = pd.read_parquet(NORM / "tabzilla_obs.parquet")
    mf = pd.read_parquet(NORM / "tabzilla_metafeatures.parquet")
    if "dataset_key" in mf.columns:
        mf_ded = mf.drop_duplicates("dataset_key")
        df = df.merge(mf_ded, left_on="dataset_name", right_on="dataset_key", how="left", suffixes=("", "_mf"))
    acc_col = "Accuracy__test_median" if "Accuracy__test_median" in df.columns else "Accuracy"
    df = df[df[acc_col].notna()].copy()
    err = np.clip(1.0 - df[acc_col].astype(float), 0.0, 1.0)
    n_inst = df.get("f__pymfe.general.nr_inst", pd.Series(5000.0, index=df.index)).fillna(5000.0).clip(lower=10.0)
    n_attr = df.get("f__pymfe.general.nr_attr", pd.Series(20.0, index=df.index)).fillna(20.0).clip(lower=1.0)
    n_cls = df.get("f__pymfe.general.nr_class", pd.Series(2.0, index=df.index)).fillna(2.0).clip(lower=2.0)

    profs = [_classical_arch_profile(a, n, d, k) for a, n, d, k in zip(df["alg_name"], n_inst, n_attr, n_cls)]
    pf = pd.DataFrame(profs)
    out = pd.DataFrame({
        "record_id": "tabz:" + df["dataset_name"].astype(str) + ":" + df["alg_name"].astype(str),
        "regime": "TabZilla",
        "source_id": "tabzilla",
        "paper_group": "arxiv:2305.02997",
        "family_group": pf["family"].values,
        "dataset_group": "tabz_" + df["dataset_name"].astype(str),
        "modality": "Tabular",
        "era_year": pf["era"].values,
        "paradigm_group": np.where(pf["family"].isin(["MLP_TabDL", "Tabular_ResNet", "FT_Transformer"]), "Deep_Tabular", "Classical_ML"),
        "target_type": "err_rate_01",
        "raw_target": err.values,
        "raw_err_01": err.values,
        "n_classes": n_cls.values,
        "has_exact_flops": False,
        "depth_nominal": pf["depth"].values,
        "l_eff": pf["l_eff"].values,
        "width_nominal": pf["width"].values,
        "params_total": np.maximum(pf["p_tot"].values, 1.0),
        "params_active": np.maximum(pf["p_act"].values, 1.0),
        "state_capacity": pf["state"].values,
        "context_length": n_attr.values,
        "d_mix": pf["d_mix"].values,
        "kappa_adapt": pf["kappa"].values,
        "rho_share": pf["rho_share"].values,
        "r_res": pf["r_res"].values,
        "chi_op": pf["chi"].values,
        "f_mix": pf["f_mix"].values,
        "is_additive_partition": pf["add_part"].values,
        "is_kernel_nonparam": pf["kern_np"].values,
        "is_multiplicative_gate": pf["mult_gate"].values,
        "is_pairwise_attention": pf["pair_attn"].values,
        "is_recurrent_state": pf["rec_state"].values,
        "upd_closed_form": pf["u_cf"].values,
        "upd_greedy_split": pf["u_gs"].values,
        "upd_first_order_sgd": pf["u_sgd"].values,
        "upd_nonparam_instance": pf["u_np"].values,
        "is_ensemble": pf["ens"].values,
        "has_normalization": pf["norm"].values,
        "has_reg": pf["reg"].values,
        "compute_fwd_flops": pf["fwd_flops"].values,
        "compute_train_flops": pf["train_flops"].values,
        "train_samples": n_inst.values * 0.8,
    })
    out = _zero_task_cols(out)
    out["mod_tabular"] = 1.0
    out["task_log_n_features"] = np.log10(n_attr.values)
    out["task_log_dimensionality"] = np.log10(n_attr.values / np.maximum(n_inst.values, 1.0))
    out["task_log_n_classes"] = np.log10(n_cls.values)
    out["task_class_entropy"] = np.log2(n_cls.values)
    return _finalize_derived_features(out)


def extract_graphgym() -> pd.DataFrame:
    df = pd.read_parquet(NORM / "graphgym_obs.parquet")
    df = df[df["accuracy"].notna() & df["params"].notna() & (df["params"] > 0)].copy()
    l_pre = df["l_pre"].fillna(1.0).astype(float)
    l_mp = df["l_mp"].fillna(2.0).astype(float)
    l_post = df["l_post"].fillna(1.0).astype(float)
    tot_l = l_pre + l_mp + l_post
    stage = df["stage"].astype(str).str.lower()
    r_res = np.where(stage.str.contains("skipconcat"), 0.85, np.where(stage.str.contains("skipsum"), 0.80, 0.0))
    has_bn = df["bn"].fillna(False).astype(float) if "bn" in df else 0.5
    agg = df["agg"].astype(str).str.lower()
    is_att = agg.str.contains("att|max").astype(float)  # max/att are content-adaptive selection over neighbors

    out = pd.DataFrame({
        "record_id": "gg:" + df["grid_name"].astype(str) + ":" + df.index.astype(str),
        "regime": "GraphGym",
        "source_id": "graphgym",
        "paper_group": "arxiv:2011.08843",
        "family_group": "GNN_" + df["stage"].astype(str) + "_" + df["agg"].astype(str),
        "dataset_group": "gg_" + df["dataset"].astype(str),
        "modality": "Graph",
        "era_year": 2020,
        "paradigm_group": "Graph_NN",
        "target_type": "err_rate_01",
        "raw_target": np.clip(1.0 - df["accuracy"].astype(float), 0.0, 1.0),
        "raw_err_01": np.clip(1.0 - df["accuracy"].astype(float), 0.0, 1.0),
        "n_classes": 10.0,
        "has_exact_flops": False,
        "depth_nominal": tot_l.values,
        "l_eff": (l_pre + l_mp * np.where(r_res > 0, 0.65, 1.0) + l_post).values,
        "width_nominal": np.sqrt(np.maximum(df["params"].values / np.maximum(tot_l.values, 1.0), 1.0)),
        "params_total": df["params"].astype(float).values,
        "params_active": df["params"].astype(float).values,
        "state_capacity": 0.0,
        "context_length": 1000.0,
        "d_mix": np.maximum(6.0 - l_mp.values, 1.0),
        "kappa_adapt": 0.4 * is_att.values,
        "rho_share": 2.5,  # shared message-passing weights across graph nodes
        "r_res": r_res,
        "chi_op": np.where(agg == "max", 2.5, 2.0),
        "f_mix": (l_mp / np.maximum(tot_l, 1.0)).values,
        "is_additive_partition": 0.0,
        "is_kernel_nonparam": 0.0,
        "is_multiplicative_gate": 0.0,
        "is_pairwise_attention": 0.0,
        "is_recurrent_state": 0.0,
        "upd_closed_form": 0.0,
        "upd_greedy_split": 0.0,
        "upd_first_order_sgd": 1.0,
        "upd_nonparam_instance": 0.0,
        "is_ensemble": 0.0,
        "has_normalization": has_bn,
        "has_reg": (df["drop"].fillna(0) > 0).astype(float) if "drop" in df else 0.0,
        "compute_fwd_flops": df["params"].astype(float).values * 2.0 * 100.0,
        "compute_train_flops": df["params"].astype(float).values * 6.0 * 100.0 * df["epoch"].fillna(100.0).values,
        "train_samples": 1000.0,
    })
    out = _zero_task_cols(out)
    out["mod_graph"] = 1.0
    out["task_log_n_features"] = 2.0
    out["task_log_n_classes"] = 1.0
    return _finalize_derived_features(out)


def extract_openclip() -> pd.DataFrame:
    df = pd.read_parquet(NORM / "openclip_scaling_obs.parquet")
    df = df[df["acc1"].notna() & df["gmacs_total"].notna() & (df["gmacs_total"] > 0)].copy()
    arch = df["arch"].astype(str)
    is_vit = arch.str.contains("ViT", case=False)
    is_cnx = arch.str.contains("ConvNeXt", case=False)
    params = df["mparams"].fillna(100.0).astype(float) * 1e6
    width = df["image_width"].fillna(768.0).astype(float)
    depth = np.where(arch.str.contains("-H-|giant|g-14", case=False), 32.0, np.where(arch.str.contains("-L-"), 24.0, 12.0))
    out = pd.DataFrame({
        "record_id": "oclip:" + df["arch"].astype(str) + ":" + df["downstream_dataset"].astype(str) + ":" + df.index.astype(str),
        "regime": "OpenCLIP",
        "source_id": "openclip_scaling_laws",
        "paper_group": "arxiv:2212.07143",
        "family_group": np.where(arch.str.contains("-g-|-H-", case=False), "OpenCLIP_ViT_LargeH", np.where(arch.str.contains("-L-", case=False), "OpenCLIP_ViT_L", "OpenCLIP_ViT_B")),
        "dataset_group": "oclip_" + df["downstream_dataset"].astype(str),
        "modality": "Multimodal",
        "era_year": 2022,
        "paradigm_group": "Multimodal_SSL",
        "target_type": "err_rate_01",
        "raw_target": np.clip(1.0 - df["acc1"].astype(float), 0.0, 1.0),
        "raw_err_01": np.clip(1.0 - df["acc1"].astype(float), 0.0, 1.0),
        "n_classes": 100.0,
        "has_exact_flops": True,
        "depth_nominal": depth,
        "l_eff": depth * 0.6,
        "width_nominal": width,
        "params_total": params,
        "params_active": params,
        "state_capacity": np.where(is_vit, depth * width * 196.0, 0.0),
        "context_length": 196.0 + 77.0,
        "d_mix": np.where(is_vit, 1.0, 6.0),
        "kappa_adapt": np.where(is_vit, 0.85, 0.35),  # dual-tower text encoder is Transformer for all
        "rho_share": np.where(is_vit, 2.2, 2.8),
        "r_res": 0.90,
        "chi_op": np.where(is_vit, 3.0, 2.5),
        "f_mix": np.where(is_vit, 0.35, 0.55),
        "is_additive_partition": 0.0,
        "is_kernel_nonparam": 0.0,
        "is_multiplicative_gate": np.where(is_cnx, 0.5, 0.0),
        "is_pairwise_attention": np.where(is_vit, 1.0, 0.3),
        "is_recurrent_state": 0.0,
        "upd_closed_form": 0.0,
        "upd_greedy_split": 0.0,
        "upd_first_order_sgd": 1.0,
        "upd_nonparam_instance": 0.0,
        "is_ensemble": 0.0,
        "has_normalization": 1.0,
        "has_reg": 1.0,
        "compute_fwd_flops": df["compute_fwd_flops"].values,
        "compute_train_flops": df["compute_train_flops"].values,
        "train_samples": df["samples_seen"].astype(float).values,
    })
    out = _zero_task_cols(out)
    out["mod_multimodal"] = 1.0
    out["task_log_n_features"] = np.log10(224 * 224 * 3.0)
    out["task_log_n_classes"] = 2.0
    return _finalize_derived_features(out)


def _seq_arch_spec(name: str, params: float, T: float = 4096.0) -> dict[str, float]:
    """Exact pre-training mechanistic Phi(A) for Sequence / Hybrid / SSM / TTT / Diffusion models."""
    nl = name.lower()
    # Map approximate depth/width from params (12*L*d^2 = params)
    L = 24.0 if params >= 250e6 else 12.0
    d = math.sqrt(max(params / (12.0 * L), 64.0))
    if "transformer" in nl or "llama" in nl:
        return dict(family="Transformer", L=L, d=d, state=2 * L * d * T, d_mix=1.0, kappa=0.95, rho_share=math.log10(T), r_res=0.92, chi=3.0, f_mix=0.35, mult=0.5, attn=1.0, rec=0.0, era=2017)
    if "titans (mac)" in nl or "titans (mag)" in nl or "titans (mal)" in nl:
        return dict(family="Titans_Hybrid", L=L, d=d, state=L * d * 128 + 0.5 * L * d * T, d_mix=1.5, kappa=0.92, rho_share=math.log10(T), r_res=0.92, chi=3.0, f_mix=0.35, mult=1.0, attn=0.5, rec=1.0, era=2025)
    if "titans (lmm)" in nl:
        return dict(family="Titans_LMM", L=L, d=d, state=L * d * 128, d_mix=4.0, kappa=0.88, rho_share=math.log10(T), r_res=0.90, chi=2.5, f_mix=0.30, mult=1.0, attn=0.0, rec=1.0, era=2025)
    if "gated deltanet-h2" in nl or "samba" in nl:
        return dict(family="Hybrid_SSM_Attn", L=L, d=d, state=L * d * 64 + 0.5 * L * d * T, d_mix=1.5, kappa=0.90, rho_share=math.log10(T), r_res=0.92, chi=3.0, f_mix=0.35, mult=1.0, attn=0.5, rec=1.0, era=2024)
    if "gated deltanet" in nl or "ttt" in nl:
        return dict(family="FastWeight_Delta", L=L, d=d, state=L * d * 64, d_mix=6.0, kappa=0.85, rho_share=math.log10(T), r_res=0.90, chi=2.5, f_mix=0.30, mult=1.0, attn=0.0, rec=1.0, era=2024)
    if "deltanet" in nl:
        return dict(family="FastWeight_Delta", L=L, d=d, state=L * d * 64, d_mix=8.0, kappa=0.72, rho_share=math.log10(T), r_res=0.88, chi=2.5, f_mix=0.30, mult=0.5, attn=0.0, rec=1.0, era=2024)
    if "mamba2" in nl:
        return dict(family="SSM_Selective", L=L, d=d, state=L * d * 128, d_mix=8.0, kappa=0.75, rho_share=math.log10(T), r_res=0.90, chi=2.5, f_mix=0.30, mult=1.0, attn=0.0, rec=1.0, era=2024)
    if "mamba" in nl:
        return dict(family="SSM_Selective", L=L, d=d, state=L * d * 16, d_mix=10.0, kappa=0.70, rho_share=math.log10(T), r_res=0.90, chi=2.5, f_mix=0.28, mult=1.0, attn=0.0, rec=1.0, era=2023)
    if "gla" in nl:
        return dict(family="LinearAttn_Gated", L=L, d=d, state=L * d * 64, d_mix=8.0, kappa=0.68, rho_share=math.log10(T), r_res=0.90, chi=2.5, f_mix=0.30, mult=1.0, attn=0.0, rec=1.0, era=2024)
    if "retnet" in nl or "hgrn" in nl:
        return dict(family="LinearAttn_StaticDecay", L=L, d=d, state=L * d * 64, d_mix=12.0, kappa=0.40, rho_share=math.log10(T), r_res=0.88, chi=2.2, f_mix=0.28, mult=0.5, attn=0.0, rec=1.0, era=2023)
    if "sit" in nl or "dit" in nl:
        return dict(family="Diffusion_Transformer", L=L, d=d, state=L * d * T, d_mix=1.0, kappa=0.90, rho_share=math.log10(T), r_res=0.92, chi=3.0, f_mix=0.35, mult=0.5, attn=1.0, rec=0.0, era=2024 if "sit" in nl else 2022)
    if "adm" in nl or "ldm" in nl:
        return dict(family="Diffusion_UNet", L=28.0, d=256.0, state=0.0, d_mix=8.0, kappa=0.25, rho_share=2.8, r_res=0.85, chi=2.0, f_mix=0.60, mult=0.0, attn=0.2, rec=0.0, era=2021)
    if "conformer" in nl:
        return dict(family="Audio_Conformer", L=17.0, d=512.0, state=17 * 512 * T, d_mix=1.0, kappa=0.85, rho_share=math.log10(T), r_res=0.92, chi=3.0, f_mix=0.45, mult=0.5, attn=0.8, rec=0.0, era=2020)
    return dict(family="Other_Seq", L=L, d=d, state=L * d * 64, d_mix=4.0, kappa=0.5, rho_share=2.5, r_res=0.85, chi=2.0, f_mix=0.30, mult=0.0, attn=0.0, rec=0.0, era=2020)


def extract_paper_tables() -> pd.DataFrame:
    df = pd.read_parquet(NORM / "paper_controlled_tables.parquet")
    rows = []
    for i, r in df.iterrows():
        mod = str(r["modality"])
        if mod == "Tabular":
            n_tr = float(r["train_samples"]) if pd.notna(r["train_samples"]) else 50000.0
            d_f = float(r["tab_n_features"]) if pd.notna(r.get("tab_n_features")) else 30.0
            k_c = float(r["tab_n_classes"]) if pd.notna(r.get("tab_n_classes")) and r["tab_n_classes"] > 0 else 2.0
            prof = _classical_arch_profile(str(r["model_name"]), n_tr, d_f, k_c)
            is_err = r["metric_name"] == "acc"
            raw_err = (1.0 - float(r["metric_value"])) if is_err else float(r["metric_value"])
            ttype = "err_rate_01" if is_err else "rmse"
            rows.append({
                "record_id": f"pct:{r['arxiv_id']}:{i}",
                "regime": "Paper_FT_Transformer",
                "source_id": str(r["source_id"]),
                "paper_group": str(r["source_id"]),
                "family_group": prof["family"],
                "dataset_group": str(r["dataset"]),
                "modality": "Tabular",
                "era_year": int(r["year"]),
                "paradigm_group": "Deep_Tabular" if prof["family"] in ("MLP_TabDL", "Tabular_ResNet", "FT_Transformer") else "Classical_ML",
                "target_type": ttype,
                "raw_target": raw_err,
                "raw_err_01": raw_err if is_err else np.nan,
                "n_classes": k_c,
                "has_exact_flops": False,
                "depth_nominal": prof["depth"],
                "l_eff": prof["l_eff"],
                "width_nominal": prof["width"],
                "params_total": max(prof["p_tot"], 1.0),
                "params_active": max(prof["p_act"], 1.0),
                "state_capacity": prof["state"],
                "context_length": d_f,
                "d_mix": prof["d_mix"],
                "kappa_adapt": prof["kappa"],
                "rho_share": prof["rho_share"],
                "r_res": prof["r_res"],
                "chi_op": prof["chi"],
                "f_mix": prof["f_mix"],
                "is_additive_partition": prof["add_part"],
                "is_kernel_nonparam": prof["kern_np"],
                "is_multiplicative_gate": prof["mult_gate"],
                "is_pairwise_attention": prof["pair_attn"],
                "is_recurrent_state": prof["rec_state"],
                "upd_closed_form": prof["u_cf"],
                "upd_greedy_split": prof["u_gs"],
                "upd_first_order_sgd": prof["u_sgd"],
                "upd_nonparam_instance": prof["u_np"],
                "is_ensemble": 1.0 if "ens" in str(r["model_name"]) else prof["ens"],
                "has_normalization": prof["norm"],
                "has_reg": prof["reg"],
                "compute_fwd_flops": prof["fwd_flops"],
                "compute_train_flops": prof["train_flops"],
                "train_samples": n_tr,
                "mod_tabular": 1.0,
                "task_log_n_features": math.log10(max(d_f, 1.0)),
                "task_log_n_classes": math.log10(max(k_c, 2.0)),
                "task_class_entropy": math.log2(max(k_c, 2.0)),
            })
        else:
            params = float(r["params_total"]) if pd.notna(r["params_total"]) else 340e6
            T = float(r["context_length"]) if pd.notna(r["context_length"]) else 4096.0
            sp = _seq_arch_spec(str(r["model_name"]), params, T)
            mname = str(r["metric_name"])
            val = float(r["metric_value"])
            if mname == "avg_commonsense_acc":
                raw_err = 1.0 - val / 100.0
                ttype = "err_rate_01"
            elif mname in ("wikitext_ppl", "lambada_ppl"):
                raw_err = math.log(max(val, 1.0))  # exact CE loss in nats!
                ttype = "ce_loss"
            elif mname == "fid50k":
                raw_err = val
                ttype = "fid50k"
            else:
                raw_err = val / 100.0
                ttype = "wer_01"
            rows.append({
                "record_id": f"pct:{r['arxiv_id']}:{i}",
                "regime": f"Paper_{mod}",
                "source_id": str(r["source_id"]),
                "paper_group": str(r["source_id"]),
                "family_group": sp["family"],
                "dataset_group": str(r["dataset"]),
                "modality": mod,
                "era_year": sp["era"],
                "paradigm_group": mod,
                "target_type": ttype,
                "raw_target": raw_err,
                "raw_err_01": raw_err if ttype in ("err_rate_01", "wer_01") else np.nan,
                "n_classes": 32000.0 if mod == "Language" else 1000.0,
                "has_exact_flops": pd.notna(r["compute_train_flops"]) or pd.notna(r["compute_fwd_flops"]),
                "depth_nominal": sp["L"],
                "l_eff": sp["L"] * 0.6,
                "width_nominal": sp["d"],
                "params_total": params,
                "params_active": params,
                "state_capacity": sp["state"],
                "context_length": T,
                "d_mix": sp["d_mix"],
                "kappa_adapt": sp["kappa"],
                "rho_share": sp["rho_share"],
                "r_res": sp["r_res"],
                "chi_op": sp["chi"],
                "f_mix": sp["f_mix"],
                "is_additive_partition": 0.0,
                "is_kernel_nonparam": 0.0,
                "is_multiplicative_gate": sp["mult"],
                "is_pairwise_attention": sp["attn"],
                "is_recurrent_state": sp["rec"],
                "upd_closed_form": 0.0,
                "upd_greedy_split": 0.0,
                "upd_first_order_sgd": 1.0,
                "upd_nonparam_instance": 0.0,
                "is_ensemble": 0.0,
                "has_normalization": 1.0,
                "has_reg": 1.0,
                "compute_fwd_flops": float(r["compute_fwd_flops"]) if pd.notna(r["compute_fwd_flops"]) else 2.0 * params,
                "compute_train_flops": float(r["compute_train_flops"]) if pd.notna(r["compute_train_flops"]) else np.nan,
                "train_samples": float(r["train_samples"]) if pd.notna(r["train_samples"]) else np.nan,
                "mod_language": 1.0 if mod == "Language" else 0.0,
                "mod_diffusion": 1.0 if mod == "Diffusion" else 0.0,
                "mod_audio": 1.0 if mod == "Audio" else 0.0,
                "task_log_n_features": math.log10(max(T, 1.0)),
                "task_log_n_classes": math.log10(32000.0 if mod == "Language" else 1000.0),
            })
    out = pd.DataFrame(rows)
    for c in [
        "mod_vision", "mod_tabular", "mod_graph", "mod_language", "mod_multimodal", "mod_diffusion", "mod_audio",
        "task_log_n_features", "task_log_dimensionality", "task_class_entropy", "task_log_n_classes",
        "task_minority_ratio", "task_attr_entropy", "task_autocorrelation", "task_max_mutual_info",
        "task_mean_skewness", "task_mean_kurtosis",
    ]:
        if c not in out.columns:
            out[c] = 0.0
        else:
            out[c] = out[c].fillna(0.0)
    return _finalize_derived_features(out)


def extract_chinchilla_and_pythia() -> pd.DataFrame:
    # Chinchilla (Language CE loss vs FLOPs)
    ch = pd.read_parquet(NORM / "chinchilla_obs.parquet")
    ch_rows = []
    for i, r in ch.iterrows():
        params = float(r["params_total"])
        c_tr = float(r["compute_train_flops"])
        toks = float(r["train_tokens_est"])
        L = max(4.0, round(12.0 * (params / 1e8) ** 0.35))
        d = math.sqrt(max(params / (12.0 * L), 64.0))
        ch_rows.append({
            "record_id": f"chin:{i}",
            "regime": "Chinchilla",
            "source_id": "chinchilla_epoch_svg",
            "paper_group": "arxiv:2203.15556",
            "family_group": "Transformer",
            "dataset_group": "chinchilla_massive_text",
            "modality": "Language",
            "era_year": 2022,
            "paradigm_group": "Language_LLM",
            "target_type": "ce_loss",
            "raw_target": float(r["loss"]),
            "raw_err_01": np.nan,
            "n_classes": 32000.0,
            "has_exact_flops": True,
            "depth_nominal": L,
            "l_eff": L * 0.6,
            "width_nominal": d,
            "params_total": params,
            "params_active": params,
            "state_capacity": 2 * L * d * 2048.0,
            "context_length": 2048.0,
            "d_mix": 1.0,
            "kappa_adapt": 0.95,
            "rho_share": math.log10(2048.0),
            "r_res": 0.92,
            "chi_op": 3.0,
            "f_mix": 0.35,
            "is_additive_partition": 0.0,
            "is_kernel_nonparam": 0.0,
            "is_multiplicative_gate": 0.0,
            "is_pairwise_attention": 1.0,
            "is_recurrent_state": 0.0,
            "upd_closed_form": 0.0,
            "upd_greedy_split": 0.0,
            "upd_first_order_sgd": 1.0,
            "upd_nonparam_instance": 0.0,
            "is_ensemble": 0.0,
            "has_normalization": 1.0,
            "has_reg": 1.0,
            "compute_fwd_flops": 2.0 * params,
            "compute_train_flops": c_tr,
            "train_samples": toks,
        })
    ch_df = _zero_task_cols(pd.DataFrame(ch_rows))
    ch_df["mod_language"] = 1.0
    ch_df["task_log_n_features"] = math.log10(2048.0)
    ch_df["task_log_n_classes"] = math.log10(32000.0)
    ch_df = _finalize_derived_features(ch_df)

    # Pythia (zero-shot accuracy trajectories on 7 tasks)
    py = pd.read_parquet(NORM / "pythia_obs.parquet")
    py = py[(py["metric_name"] == "acc") & (py["step"] >= 10000)].copy()
    py_specs = {
        "14m": (6, 128), "31m": (6, 256), "70m": (6, 512), "160m": (12, 768),
        "410m": (24, 1024), "1b": (16, 2048), "1.3b": (24, 2048), "1.4b": (24, 2048),
        "2.8b": (32, 2560), "6.9b": (32, 4096), "12b": (36, 5120),
    }
    Ls = py["size_tag"].map(lambda k: py_specs.get(k, (24, 1024))[0]).astype(float)
    ds = py["size_tag"].map(lambda k: py_specs.get(k, (24, 1024))[1]).astype(float)
    py_out = pd.DataFrame({
        "record_id": "pythia:" + py["model_dir"].astype(str) + ":" + py["task"].astype(str) + ":" + py["step"].astype(str),
        "regime": "Pythia",
        "source_id": "pythia_v1",
        "paper_group": "arxiv:2304.01373",
        "family_group": "Transformer",
        "dataset_group": "pythia_" + py["task"].astype(str),
        "modality": "Language",
        "era_year": 2023,
        "paradigm_group": "Language_LLM",
        "target_type": "err_rate_01",
        "raw_target": np.clip(1.0 - py["metric_value"].astype(float), 0.0, 1.0),
        "raw_err_01": np.clip(1.0 - py["metric_value"].astype(float), 0.0, 1.0),
        "n_classes": 4.0,
        "has_exact_flops": True,
        "depth_nominal": Ls.values,
        "l_eff": (Ls * 0.6).values,
        "width_nominal": ds.values,
        "params_total": py["params_total"].values,
        "params_active": py["params_total"].values,
        "state_capacity": (2.0 * Ls * ds * 2048.0).values,
        "context_length": 2048.0,
        "d_mix": 1.0,
        "kappa_adapt": 0.95,
        "rho_share": math.log10(2048.0),
        "r_res": 0.92,
        "chi_op": 3.0,
        "f_mix": 0.35,
        "is_additive_partition": 0.0,
        "is_kernel_nonparam": 0.0,
        "is_multiplicative_gate": 0.0,
        "is_pairwise_attention": 1.0,
        "is_recurrent_state": 0.0,
        "upd_closed_form": 0.0,
        "upd_greedy_split": 0.0,
        "upd_first_order_sgd": 1.0,
        "upd_nonparam_instance": 0.0,
        "is_ensemble": 0.0,
        "has_normalization": 1.0,
        "has_reg": 1.0,
        "compute_fwd_flops": 2.0 * py["params_total"].values,
        "compute_train_flops": py["compute_train_flops"].values,
        "train_samples": py["tokens_seen"].values,
    })
    py_out = _zero_task_cols(py_out)
    py_out["mod_language"] = 1.0
    py_out["task_log_n_features"] = math.log10(2048.0)
    py_out["task_log_n_classes"] = math.log10(4.0)
    py_out = _finalize_derived_features(py_out)
    return pd.concat([ch_df, py_out], ignore_index=True)


def extract_timm() -> pd.DataFrame:
    df = pd.read_parquet(NORM / "timm_imagenet_obs.parquet")
    df = df[df["top1_err"].notna() & df["compute_fwd_flops"].notna() & (df["compute_fwd_flops"] > 0)].copy()
    nm = df["model"].astype(str).str.lower()

    def classify_timm(s: str) -> tuple[str, float, float, float, float, float, float, float, int]:
        # (family, d_mix, kappa, rho_share, r_res, chi, f_mix, is_attn, era)
        if any(k in s for k in ("vit", "eva", "deit", "beit", "caformer")):
            return ("ViT", 1.0, 0.90, 2.3, 0.92, 3.0, 0.35, 1.0, 2020)
        if "swin" in s:
            return ("Swin", 2.0, 0.85, 2.5, 0.90, 3.0, 0.40, 1.0, 2021)
        if any(k in s for k in ("mixer", "resmlp", "gmlp")):
            return ("MLP_Mixer", 1.5, 0.0, 2.2, 0.90, 2.0, 0.45, 0.0, 2021)
        if "convnext" in s:
            return ("ConvNeXt", 4.0, 0.0, 2.8, 0.90, 2.0, 0.15, 0.0, 2022)
        if any(k in s for k in ("efficientnet", "mobilenet", "mnasnet", "ghostnet")):
            return ("MobileEffNet", 6.0, 0.25, 2.8, 0.85, 2.2, 0.20, 0.0, 2019)
        if any(k in s for k in ("densenet",)):
            return ("DenseNet", 6.0, 0.0, 2.9, 0.95, 2.0, 0.55, 0.0, 2017)
        if any(k in s for k in ("vgg", "alexnet")):
            return ("PlainCNN", 10.0, 0.0, 2.9, 0.0, 2.0, 0.85, 0.0, 2014)
        if any(k in s for k in ("resnext", "regnet", "seresnet", "eca")):
            return ("ResNeXt_RegNet", 6.0, 0.15 if ("se" in s or "eca" in s) else 0.0, 2.9, 0.88, 2.1, 0.45, 0.0, 2019)
        return ("ResNet_CNN", 6.0, 0.0, 2.9, 0.85, 2.0, 0.65, 0.0, 2016)

    specs = [classify_timm(s) for s in nm]
    sp_df = pd.DataFrame(specs, columns=["fam", "d_mix", "kappa", "rho_share", "r_res", "chi", "f_mix", "is_attn", "era"])
    params = (
        df["param_count"].astype(str).str.replace(",", "", regex=False).pipe(pd.to_numeric, errors="coerce").fillna(25.0).clip(lower=0.01) * 1e6
    ).values
    img = df["img_size"].fillna(224.0).astype(float).values
    out = pd.DataFrame({
        "record_id": "timm:" + df["model"].astype(str),
        "regime": "timm_ImageNet",
        "source_id": "timm_imagenet",
        "paper_group": "timm_" + sp_df["fam"].astype(str),
        "family_group": sp_df["fam"].values,
        "dataset_group": "timm_ImageNet1k",
        "modality": "Vision",
        "era_year": sp_df["era"].values,
        "paradigm_group": "Deep_Vision",
        "target_type": "err_rate_01",
        "raw_target": (df["top1_err"].astype(float) / 100.0).values,
        "raw_err_01": (df["top1_err"].astype(float) / 100.0).values,
        "n_classes": 1000.0,
        "has_exact_flops": True,
        "depth_nominal": 24.0,
        "l_eff": 18.0 * np.where(sp_df["r_res"].values > 0, 0.7, 1.0),
        "width_nominal": np.sqrt(params / 200.0),
        "params_total": params,
        "params_active": params,
        "state_capacity": np.where(sp_df["is_attn"].values > 0, 24.0 * 768.0 * (img / 16.0) ** 2, 0.0),
        "context_length": (img / 16.0) ** 2,
        "d_mix": sp_df["d_mix"].values,
        "kappa_adapt": sp_df["kappa"].values,
        "rho_share": sp_df["rho_share"].values,
        "r_res": sp_df["r_res"].values,
        "chi_op": sp_df["chi"].values,
        "f_mix": sp_df["f_mix"].values,
        "is_additive_partition": 0.0,
        "is_kernel_nonparam": 0.0,
        "is_multiplicative_gate": (sp_df["kappa"].values > 0).astype(float) * (1.0 - sp_df["is_attn"].values),
        "is_pairwise_attention": sp_df["is_attn"].values,
        "is_recurrent_state": 0.0,
        "upd_closed_form": 0.0,
        "upd_greedy_split": 0.0,
        "upd_first_order_sgd": 1.0,
        "upd_nonparam_instance": 0.0,
        "is_ensemble": 0.0,
        "has_normalization": 1.0,
        "has_reg": 1.0,
        "compute_fwd_flops": df["compute_fwd_flops"].values,
        "compute_train_flops": 3.0 * df["compute_fwd_flops"].values * 1.28e6 * 100.0,
        "train_samples": 1.28e6,
    })
    out = _zero_task_cols(out)
    out["mod_vision"] = 1.0
    out["task_log_n_features"] = np.log10(img * img * 3.0)
    out["task_log_n_classes"] = 3.0
    out["task_class_entropy"] = math.log2(1000.0)
    return _finalize_derived_features(out)


def main() -> None:
    parts = [
        extract_nb201(),
        extract_nds(),
        extract_lcdb(),
        extract_tabzilla(),
        extract_graphgym(),
        extract_openclip(),
        extract_paper_tables(),
        extract_chinchilla_and_pythia(),
        extract_timm(),
    ]
    panel = pd.concat(parts, ignore_index=True)

    # Strictly enforce zero forbidden substrings in predictor feature columns!
    all_feat_cols = sorted(set(LEVEL4_COLS))
    for c in all_feat_cols:
        assert c in panel.columns, f"Missing feature col: {c}"
        for bad in FORBIDDEN_SUBSTRINGS:
            assert bad not in c.lower(), f"Leakage guard triggered: '{bad}' in feature '{c}'"

    # Drop exact duplicate record_ids if any
    panel = panel.drop_duplicates(subset=["record_id"]).reset_index(drop=True)
    OUT_PANEL.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(OUT_PANEL, index=False)
    print(f"[DONE] Built modeling_panel.parquet: {len(panel):,} rows x {panel.shape[1]} cols")
    print(panel.groupby(["regime", "modality"]).agg(rows=("record_id", "size"), families=("family_group", "nunique"), datasets=("dataset_group", "nunique")).to_string())


if __name__ == "__main__":
    main()
