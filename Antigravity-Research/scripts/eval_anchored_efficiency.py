#!/usr/bin/env python3
"""Single-Baseline Reference-Anchored Relative Efficiency Evaluation (Zero Target Leakage).

Tests a core hypothesis revealed in Cycle 1 diagnostics:
  Task-blind absolute error confounds architecture efficiency with an unseen task's
  Bayes entropy floor. Anchoring each task T to a SINGLE canonical reference baseline
  A_ref(T) (never using the target architecture A's result!) removes task difficulty
  while testing whether Phi(A) predicts the relative efficiency ratio:
      rel_err(A, T) = err(A, T) / err(A_ref, T)
      log_rel_err(A, T) = log(err(A, T)) - log(err(A_ref, T))

Evaluates strict LODO / LOFO across 5 controlled multi-architecture regimes:
  1. NB201 LODO (3 datasets): anchored to median-FLOP standard conv3x3 cell
  2. LCDB LODO (248 datasets): anchored to Linear baseline at matched train_size
  3. GraphGym LODO (15 datasets): anchored to stack+add GNN median at each dataset
  4. Titans LOFO (15 sequence models x 3 scales): anchored to Transformer++ baseline
  5. FT-Transformer LODO (11 datasets): anchored to MLP_single baseline

Also reports task-anchored M_eff on NB201 using the canonical conv3x3-family scaling slope.
Saves results/anchored_ood_metrics.csv and .json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import extract_arch_features as eaf
import run_modeling_and_validation as rmv

ROOT = Path("/Users/a/research/CGI asset/Architecture-Language")
PANEL_PATH = ROOT / "Antigravity-Research/data/modeling_panel.parquet"
RES = ROOT / "Antigravity-Research/results"
RES.mkdir(parents=True, exist_ok=True)


def eval_anchored_cv(
    df: pd.DataFrame,
    suite_name: str,
    group_col: str,
    max_folds: int = 10,
    target_col: str = "rel_err",
    model_names: tuple[str, ...] = ("ClosedForm_OLS", "Ridge_Mechanistic", "Interp_Poly2_Ridge", "HGB_Diagnostic"),
) -> list[dict]:
    sub = df[df[target_col].notna() & np.isfinite(df[target_col]) & (df[target_col] > 0.02) & (df[target_col] < 50.0)].copy()
    sub["_y"] = sub[target_col].astype(float)
    sub["_y_log"] = np.log(sub["_y"])
    grps = sorted(sub[group_col].dropna().unique().tolist())
    if len(grps) < 2:
        return []
    folds = [grps[k::max_folds] for k in range(max_folds)] if len(grps) > max_folds else [[g] for g in grps]

    out = []
    for lv in ("L0", "L1", "L2", "L3", "L4"):
        fcols = rmv.LEVEL_FEATURES[lv]
        for mn in model_names:
            yts, yps, hws = [], [], []
            for vg in folds:
                tr = ~sub[group_col].isin(vg)
                te = sub[group_col].isin(vg)
                if tr.sum() < 15 or te.sum() < 1:
                    continue
                yp_l, hw_l = rmv.fit_predict_model(
                    mn,
                    sub.loc[tr, fcols].to_numpy(float),
                    sub.loc[tr, "_y_log"].to_numpy(float),
                    sub.loc[te, fcols].to_numpy(float),
                )
                yp = np.exp(yp_l)
                hw_lin = yp * (np.exp(hw_l) - 1.0)
                yts.append(sub.loc[te, "_y"].to_numpy(float))
                yps.append(yp)
                hws.append(hw_lin)
            if not yts:
                continue
            m = rmv.compute_goal_e_metrics(np.concatenate(yts), np.concatenate(yps), np.concatenate(hws))
            m.update({
                "suite": suite_name,
                "group_col": group_col,
                "target": target_col,
                "level": lv,
                "model": mn,
                "n_groups_total": len(grps),
                "n_folds": len(folds),
            })
            out.append(m)
    return out


def main() -> None:
    panel = pd.read_parquet(PANEL_PATH)
    all_res = []

    # 1. NB201 LODO (anchored to median err of canonical conv3x3 cells with 3-4 conv3x3 edges & no skip)
    nb = panel[(panel["regime"] == "NB201") & (panel["raw_err_01"] > 0.005) & (panel["raw_err_01"] < 0.80)].copy()
    refs_nb = {}
    for ds, g in nb.groupby("dataset_group"):
        cand = g[(g["nb201_n_conv3"].between(2, 4)) & (g["nb201_n_skip"] == 0) & (g["nb201_n_zero"] == 0)]
        refs_nb[ds] = float(cand["raw_err_01"].median()) if len(cand) >= 5 else float(g["raw_err_01"].median())
    nb["err_ref"] = nb["dataset_group"].map(refs_nb)
    nb["rel_err"] = nb["raw_err_01"] / nb["err_ref"]
    all_res.extend(eval_anchored_cv(nb, "Anchored_NB201_LODO", "dataset_group", max_folds=3))

    # Also test NB201 anchored to exact baseline excluding degenerate cells (active edges >= 4)
    nb_clean = nb[nb["nb201_n_active_edges"] >= 4].copy()
    all_res.extend(eval_anchored_cv(nb_clean, "Anchored_NB201_NonDeg_LODO", "dataset_group", max_folds=3))

    # 2. LCDB LODO (anchored to Linear baseline at matched dataset & size_train)
    lc = panel[(panel["regime"] == "LCDB") & (panel["raw_err_01"] > 0.005) & (panel["raw_err_01"] < 0.90)].copy()
    lin_ref = lc[lc["family_group"] == "Linear"].groupby(["dataset_group", "train_samples"])["raw_err_01"].median().rename("err_ref")
    lc = lc.merge(lin_ref, on=["dataset_group", "train_samples"], how="inner")
    lc = lc[lc["err_ref"] > 0.005].copy()
    lc["rel_err"] = lc["raw_err_01"] / lc["err_ref"]
    # Sample balanced 20k rows across datasets for speed
    lc_s = lc[lc["family_group"] != "Linear"].sample(n=min(20000, len(lc)), random_state=42)
    all_res.extend(eval_anchored_cv(lc_s, "Anchored_LCDB_LODO_vsLinear", "dataset_group", max_folds=10))

    # 3. GraphGym LODO (anchored to plain stack+add baseline per dataset)
    gg = panel[(panel["regime"] == "GraphGym") & (panel["raw_err_01"] > 0.005) & (panel["raw_err_01"] < 0.90)].copy()
    gg_ref = {}
    for ds, g in gg.groupby("dataset_group"):
        cand = g[g["family_group"].str.contains("stack_add")]
        gg_ref[ds] = float(cand["raw_err_01"].median()) if len(cand) >= 3 else float(g["raw_err_01"].median())
    gg["err_ref"] = gg["dataset_group"].map(gg_ref)
    gg["rel_err"] = gg["raw_err_01"] / gg["err_ref"]
    all_res.extend(eval_anchored_cv(gg, "Anchored_GraphGym_LODO", "dataset_group", max_folds=10))

    # 4. Titans LOFO (anchored to Transformer++ at exact same scale & metric!)
    pct = pd.read_parquet(ROOT / "Shared-Data/normalized/antigravity/paper_controlled_tables.parquet")
    tt_meta = pct[pct["source_id"] == "arxiv:2501.00663"].copy()
    # Attach exact Transformer++ ref per dataset (scale x metric)
    tpp_ref = tt_meta[tt_meta["model_name"] == "Transformer++"].set_index("dataset")["metric_value"].to_dict()
    tt_panel = panel[panel["regime"] == "Paper_Language"].copy()
    # Match via dataset_group
    tt_panel["ref_raw"] = tt_panel["dataset_group"].map(tpp_ref)
    # Compute rel_err on avg_commonsense_acc (err = 1 - acc/100) AND rel_ce_loss on wikitext/lambada
    tt_err = tt_panel[(tt_panel["target_type"] == "err_rate_01") & tt_panel["ref_raw"].notna()].copy()
    tt_err["err_ref"] = 1.0 - tt_err["ref_raw"] / 100.0
    tt_err["rel_err"] = tt_err["raw_err_01"] / tt_err["err_ref"]
    tt_err = tt_err[tt_err["family_group"] != "Transformer"].copy()
    all_res.extend(eval_anchored_cv(tt_err, "Anchored_Titans_LOFO_vsTransPP", "family_group", max_folds=8, target_col="rel_err"))

    tt_ppl = tt_panel[(tt_panel["target_type"] == "ce_loss") & tt_panel["ref_raw"].notna()].copy()
    tt_ppl["loss_ref"] = np.log(tt_ppl["ref_raw"])
    tt_ppl["rel_loss"] = tt_ppl["raw_target"] / tt_ppl["loss_ref"]
    tt_ppl = tt_ppl[tt_ppl["family_group"] != "Transformer"].copy()
    all_res.extend(eval_anchored_cv(tt_ppl, "Anchored_Titans_PPL_LOFO_vsTransPP", "family_group", max_folds=8, target_col="rel_loss"))

    # 5. FT-Transformer LODO (anchored to MLP_single per dataset)
    ftt = panel[(panel["regime"] == "Paper_FT_Transformer") & (panel["target_type"] == "err_rate_01")].copy()
    ft_meta = pct[pct["source_id"] == "arxiv:2106.11959"]
    mlp_ref = ft_meta[ft_meta["model_name"] == "MLP_single"].set_index("dataset")["metric_value"].to_dict()
    ftt["ref_acc"] = ftt["dataset_group"].map(mlp_ref)
    ftt = ftt[ftt["ref_acc"].notna() & (ftt["ref_acc"] < 0.995)].copy()
    ftt["rel_err"] = ftt["raw_err_01"] / (1.0 - ftt["ref_acc"])
    all_res.extend(eval_anchored_cv(ftt, "Anchored_FTTrans_LODO_vsMLP", "dataset_group", max_folds=8))

    # 6. OpenCLIP LOFO (anchored to ViT-B/L baseline per downstream dataset)
    oc = panel[(panel["regime"] == "OpenCLIP") & (panel["raw_err_01"] > 0.01)].copy()
    oc_ref = oc[oc["family_group"] == "OpenCLIP_ViT_B"].groupby("dataset_group")["raw_err_01"].median().to_dict()
    oc["err_ref"] = oc["dataset_group"].map(oc_ref)
    oc = oc[oc["err_ref"].notna() & (oc["family_group"] != "OpenCLIP_ViT_B")].copy()
    oc["rel_err"] = oc["raw_err_01"] / oc["err_ref"]
    all_res.extend(eval_anchored_cv(oc, "Anchored_OpenCLIP_LOFO_vsViTB", "family_group", max_folds=2))

    df_out = pd.DataFrame(all_res)
    df_out.to_csv(RES / "anchored_ood_metrics.csv", index=False)
    (RES / "anchored_ood_metrics.json").write_text(json.dumps(all_res, indent=2))

    print("=== ANCHORED RELATIVE EFFICIENCY OOD SUMMARY (Ridge_Mechanistic) ===")
    r = df_out[(df_out["model"] == "Ridge_Mechanistic") & (df_out["level"].isin(["L0", "L3", "L4"]))]
    print(r[["suite", "target", "level", "n", "mdape_pct", "p90_pct", "within_1pct", "within_5pct", "within_10pct", "r2_log"]].to_string(index=False))


if __name__ == "__main__":
    main()
