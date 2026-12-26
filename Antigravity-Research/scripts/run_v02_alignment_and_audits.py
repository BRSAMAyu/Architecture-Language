#!/usr/bin/env python3
"""v0.2 Grade-Stratified Alignment, 4-Cell Cross-Domain Interaction Audit, & Leak-Free Temporal Forecast.

Directly implements Codex v0.1 §7.1 and resolves §7.2 #2 & #4:
  - Audit A: Grade-stratified alignment (separate A+B controlled within-domain vs full A+B+C bridge).
  - Audit B: 4-cell cross-domain interaction audit for every family pair (A, B) co-occurring across
             distinct domains (t, u): delta = (z_At - z_Bt) - (z_Au - z_Bu), equivalence at 2x (0.301 dec),
             and sign-reversal counts.
  - Audit C: STRICT LEAK-FREE Temporal Split (year <= 2016 -> year >= 2017):
             `run_bridge_on_subset(df_sub)` estimates slopes, normalizations, edges, and WLS theta
             SOLELY from df_sub — ZERO post-2017 records touch the pre-2016 training fold!
             Evaluates against BOTH post-2017-only internal bridge AND full-corpus reference,
             reporting honestly alongside Cycle 3's leaky estimate.

Outputs:
  Antigravity-Research/results/v02_alignment_audit.json
  Antigravity-Research/results/v02_aligned_points.parquet
  Antigravity-Research/results/v02_cross_domain_interactions.csv
  Antigravity-Research/results/v02_leakfree_temporal_forecast.csv
  Antigravity-Research/results/v02_paradigm_stats.csv
"""
from __future__ import annotations

import json
import math
import sys
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path("/Users/a/research/CGI asset/Architecture-Language")
IN_CORPUS = ROOT / "Shared-Data/normalized/antigravity/unified_1950_2026_obs.parquet"
RES = ROOT / "Antigravity-Research/results"
RES.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "Antigravity-Research/scripts"))
from run_unified_bridge_alignment import metric_to_cap, estimate_benchmark_slope, solve_wls_network, cycle_closure_audit

PRIM_COLS = ["phi_share", "phi_depth", "phi_route", "phi_mem", "phi_sparse"]


def extract_edges_and_points(df_sub: pd.DataFrame, use_ref_ops: bool = False) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """Pure subset-isolated slope estimation + pairwise contrast extraction."""
    c_col = "ref_ops_v02" if (use_ref_ops and "ref_ops_v02" in df_sub.columns) else "c_train_flops"
    work = df_sub[
        df_sub[c_col].notna()
        & (df_sub[c_col] > 0)
        & df_sub["metric_value"].notna()
        & (df_sub["metric_name"] != "milestone_indicator")
        & (df_sub["c_train_method"] != "lazy_nonparametric_test_compute")
        & (~df_sub["c_train_method"].isin(["normalized_relative_to_1x_baseline", "compute_normalized_data_ratio"]))
    ].copy()
    work["log10_c"] = np.log10(work[c_col].astype(float))
    work["year"] = work["year"].astype(int)

    edges: list[dict[str, Any]] = []
    point_dfs: list[pd.DataFrame] = []

    for bm, grp in work.groupby("benchmark"):
        if len(grp) < 2 or grp["arch_family"].nunique() < 2:
            continue
        cap, prior_sl, cap_kind = metric_to_cap(grp)
        slope, sl_meth = estimate_benchmark_slope(
            cap, grp["log10_c"].to_numpy(), grp["arch_family"].to_numpy(), prior_sl, cap_kind
        )
        g = grp.copy()
        g["cap"] = cap
        g["alpha_b"] = slope
        if cap_kind == "direct_log10_eff":
            g["y_eff_b"] = cap
        else:
            raw_y = cap / slope - g["log10_c"]
            g["y_eff_b"] = raw_y - float(np.median(raw_y))

        point_dfs.append(g)

        fstats = g.groupby("arch_family").agg(
            y_med=("y_eff_b", "median"),
            y_iqr=("y_eff_b", lambda s: float(np.percentile(s, 75) - np.percentile(s, 25)) if len(s) >= 2 else 0.0),
            n=("y_eff_b", "count"),
        ).reset_index()

        # Assign base variance honestly by evidence grade
        grade_mode = str(g["evidence_grade"].mode().iloc[0]) if "evidence_grade" in g.columns else "C"
        trk = str(g["track"].iloc[0])
        if trk == "T10_MPS_CausalLab":
            base_var = 0.008
        elif grade_mode == "A":
            base_var = 0.030
        elif grade_mode == "B":
            base_var = 0.080
        else:
            base_var = 0.160
        w_scale = 0.25 if trk == "T2_Classical_LCDB" else 1.0

        f_list = fstats.to_dict("records")
        for a, b in combinations(f_list, 2):
            delta = float(a["y_med"] - b["y_med"])
            if not np.isfinite(delta) or abs(delta) > 4.5:
                continue
            v_a = ((a["y_iqr"] / 1.349) ** 2 / max(a["n"], 1)) if a["n"] >= 3 else 0.0
            v_b = ((b["y_iqr"] / 1.349) ** 2 / max(b["n"], 1)) if b["n"] >= 3 else 0.0
            var_e = float(max((base_var + v_a + v_b) / w_scale, 0.015))
            edges.append({
                "benchmark": str(bm),
                "track": trk,
                "domain": str(g["domain"].iloc[0]),
                "grade": grade_mode,
                "f1": a["arch_family"],
                "f2": b["arch_family"],
                "delta_log10": delta,
                "var": var_e,
            })

    pts = pd.concat(point_dfs, ignore_index=True) if point_dfs else pd.DataFrame()
    return edges, pts


def _largest_component(edges: list[dict[str, Any]], preferred_anchor: str) -> tuple[list[dict[str, Any]], str]:
    adj: dict[str, set[str]] = {}
    for e in edges:
        adj.setdefault(e["f1"], set()).add(e["f2"])
        adj.setdefault(e["f2"], set()).add(e["f1"])
    seen: set[str] = set()
    best_comp: set[str] = set()
    for n in adj:
        if n in seen:
            continue
        comp = set()
        stack = [n]
        while stack:
            u = stack.pop()
            if u in comp:
                continue
            comp.add(u)
            for v in adj[u]:
                if v not in comp:
                    stack.append(v)
        seen |= comp
        if len(comp) > len(best_comp):
            best_comp = comp
    kept = [e for e in edges if e["f1"] in best_comp and e["f2"] in best_comp]
    if preferred_anchor in best_comp:
        anchor = preferred_anchor
    else:
        anchor = sorted(best_comp, key=lambda x: -len(adj[x]))[0]
    return kept, anchor


def estimate_dl_tau2(edges: list[dict[str, Any]], nodes: list[str], theta: np.ndarray) -> tuple[float, float]:
    pos = {n: i for i, n in enumerate(nodes)}
    qs, ws = [], []
    for e in edges:
        pred = theta[pos[e["f1"]]] - theta[pos[e["f2"]]]
        w = 1.0 / max(e["var"], 1e-4)
        qs.append(w * ((e["delta_log10"] - pred) ** 2))
        ws.append(w)
    Q = float(sum(qs))
    df = max(len(edges) - (len(nodes) - 1), 1)
    sw = float(sum(ws))
    sw2 = float(sum(x * x for x in ws))
    denom = max(sw - sw2 / max(sw, 1e-9), 1e-9)
    tau2 = max(0.0, (Q - df) / denom)
    i2 = max(0.0, (Q - df) / max(Q, 1e-9)) * 100.0
    return float(tau2), float(i2)


def run_bridge_on_subset(df_sub: pd.DataFrame, preferred_anchor: str = "Linear", use_ref_ops: bool = False) -> dict[str, Any]:
    """PURE, LEAK-FREE bridge solver operating strictly on `df_sub`."""
    edges, pts = extract_edges_and_points(df_sub, use_ref_ops=use_ref_ops)
    if not edges:
        return {"n_nodes": 0, "n_edges": 0, "anchor": None, "estimates": {}, "se": {}, "pts": pts, "edges": []}
    kept, anchor = _largest_component(edges, preferred_anchor)
    nodes, theta0, _, _ = solve_wls_network(kept, anchor=anchor, tau2=0.0)
    tau2, i2 = estimate_dl_tau2(kept, nodes, theta0)
    nodes, theta, se, _ = solve_wls_network(kept, anchor=anchor, tau2=tau2)
    cc = cycle_closure_audit(kept)
    return {
        "n_nodes": len(nodes),
        "n_edges": len(kept),
        "n_edges_total": len(edges),
        "anchor": anchor,
        "tau2": tau2,
        "tau_mult": float(10.0 ** math.sqrt(tau2)),
        "i2_pct": i2,
        "cycle_closure": cc,
        "estimates": {n: float(t) for n, t in zip(nodes, theta)},
        "se": {n: float(s) for n, s in zip(nodes, se)},
        "pts": pts,
        "edges": kept,
    }


def four_cell_interaction_audit(edges: list[dict[str, Any]]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Audit Codex v0.1 §7.1: delta = (z_At - z_Bt) - (z_Au - z_Bu) across distinct domains."""
    # Aggregate directed pair (A < B) median delta per domain
    by_pair_dom: dict[tuple[str, str], dict[str, list[float]]] = {}
    for e in edges:
        a, b, d = e["f1"], e["f2"], e["domain"]
        val = e["delta_log10"]
        if a > b:
            a, b, val = b, a, -val
        by_pair_dom.setdefault((a, b), {}).setdefault(d, []).append(val)

    rows = []
    for (a, b), dmap in sorted(by_pair_dom.items()):
        doms = sorted(dmap.keys())
        if len(doms) < 2:
            continue
        for d1, d2 in combinations(doms, 2):
            v1 = float(np.median(dmap[d1]))
            v2 = float(np.median(dmap[d2]))
            n1, n2 = len(dmap[d1]), len(dmap[d2])
            delta = v1 - v2
            mult = float(10.0 ** abs(delta))
            sign_rev = bool((v1 > 0.05 and v2 < -0.05) or (v1 < -0.05 and v2 > 0.05))
            rows.append({
                "family_a": a,
                "family_b": b,
                "domain_t": d1,
                "domain_u": d2,
                "n_edges_t": n1,
                "n_edges_u": n2,
                "delta_t_log10": v1,
                "delta_u_log10": v2,
                "interaction_delta_log10": delta,
                "abs_interaction_log10": abs(delta),
                "interaction_mult": mult,
                "sign_reversal": sign_rev,
                "passes_2x_equiv": bool(abs(delta) <= math.log10(2.0)),
            })

    df_int = pd.DataFrame(rows)
    if len(df_int) == 0:
        return df_int, {"n_4cell_tests": 0}
    summary = {
        "n_4cell_tests": int(len(df_int)),
        "unique_family_pairs": int(df_int[["family_a", "family_b"]].drop_duplicates().shape[0]),
        "median_abs_delta_log10": float(df_int["abs_interaction_log10"].median()),
        "p90_abs_delta_log10": float(df_int["abs_interaction_log10"].quantile(0.90)),
        "median_interaction_mult": float(df_int["interaction_mult"].median()),
        "p90_interaction_mult": float(df_int["interaction_mult"].quantile(0.90)),
        "sign_reversal_count": int(df_int["sign_reversal"].sum()),
        "sign_reversal_rate_pct": float(df_int["sign_reversal"].mean() * 100.0),
        "passes_2x_equiv_count": int(df_int["passes_2x_equiv"].sum()),
        "passes_2x_equiv_pct": float(df_int["passes_2x_equiv"].mean() * 100.0),
    }
    return df_int, summary


def build_family_features(df_sub: pd.DataFrame, est_map: dict[str, float], se_map: dict[str, float]) -> pd.DataFrame:
    rows = []
    for fam, g in df_sub[df_sub["arch_family"].isin(est_map.keys())].groupby("arch_family"):
        # Weighted modal year / median year strictly within df_sub
        rows.append({
            "arch_family": fam,
            "n_obs": int(len(g)),
            "year_median": float(g["year"].median()),
            "year_min": int(g["year"].min()),
            "year_max": int(g["year"].max()),
            "domain_mode": str(g["domain"].mode().iloc[0]),
            "grade_best": str(sorted(g["evidence_grade"].unique())[0]),
            "nma_log10_eta": float(est_map[fam]),
            "nma_se": float(se_map[fam]),
            "mult_vs_anchor": float(10.0 ** est_map[fam]),
            **{c: float(g[c].median()) for c in PRIM_COLS},
        })
    return pd.DataFrame(rows).sort_values("nma_log10_eta", ascending=False)


def fit_ridge_primitives(df_tr: pd.DataFrame, lam: float = 0.5):
    X = df_tr[PRIM_COLS].to_numpy(float)
    y = df_tr["nma_log10_eta"].to_numpy(float)
    w = 1.0 / (df_tr["nma_se"].clip(lower=0.20).to_numpy(float) ** 2)
    mu = X.mean(axis=0)
    sd = np.where(X.std(axis=0) > 1e-6, X.std(axis=0), 1.0)
    Z = (X - mu) / sd
    Xd = np.column_stack([np.ones(len(Z)), Z])
    reg = np.diag([0.0] + [lam] * len(PRIM_COLS))
    W = np.diag(w / np.mean(w))
    beta = np.linalg.solve(Xd.T @ W @ Xd + reg, Xd.T @ W @ y)
    return mu, sd, beta


def eval_forecast(df_te: pd.DataFrame, mu, sd, beta, target_col: str = "nma_log10_eta") -> tuple[pd.DataFrame, dict[str, Any]]:
    Z = (df_te[PRIM_COLS].to_numpy(float) - mu) / sd
    pred = np.column_stack([np.ones(len(Z)), Z]) @ beta
    y = df_te[target_col].to_numpy(float)
    rho, pval = stats.spearmanr(pred, y)
    r_pearson = float(np.corrcoef(pred, y)[0, 1]) if len(y) >= 3 else float("nan")
    # Pairwise directional accuracy
    wins, tot = 0, 0
    for i, j in combinations(range(len(y)), 2):
        if abs(y[i] - y[j]) < 1e-9:
            continue
        tot += 1
        if (pred[i] - pred[j]) * (y[i] - y[j]) > 0:
            wins += 1
    out = df_te[["arch_family", "year_median", "domain_mode", "grade_best", "nma_se"] + PRIM_COLS].copy()
    out["actual_log10_eta"] = y
    out["pred_log10_from_leakfree_pre2016"] = pred
    out["err_log10"] = pred - y
    # Demeaned RMSE (shift-invariant across independent anchor origins!)
    rmse_raw = float(np.sqrt(np.mean((pred - y) ** 2)))
    rmse_centered = float(np.sqrt(np.mean(((pred - pred.mean()) - (y - y.mean())) ** 2)))
    return out.sort_values("actual_log10_eta", ascending=False), {
        "n_test_families": int(len(y)),
        "spearman_rho": float(rho),
        "spearman_pval": float(pval),
        "pearson_r": r_pearson,
        "pairwise_dir_acc_pct": float(100.0 * wins / max(tot, 1)),
        "n_pairs": int(tot),
        "rmse_log10_raw": rmse_raw,
        "rmse_log10_centered": rmse_centered,
    }


def main() -> None:
    df = pd.read_parquet(IN_CORPUS)
    print(f"[CORPUS] Loaded {len(df)} rows | grades={df['evidence_grade'].value_counts().sort_index().to_dict()}")

    # -------------------------------------------------------------------------
    # AUDIT A: Grade-Stratified Alignment (A+B Controlled vs Full A+B+C Bridge)
    # -------------------------------------------------------------------------
    full_res = run_bridge_on_subset(df[df["evidence_grade"].isin(["A", "B", "C"])], preferred_anchor="Linear", use_ref_ops=True)
    ab_res = run_bridge_on_subset(df[df["evidence_grade"].isin(["A", "B"])], preferred_anchor="Linear", use_ref_ops=True)
    # Pure within-domain controlled cohorts (Grade A+B only)
    dom_res = {}
    for dom_name, dom_filter in [
        ("Vision_AB", ["Vision"]),
        ("Language_AB", ["Language"]),
        ("Tabular_AB", ["Tabular"]),
        ("Seq_Synthetic_AB", ["Synthetic_Seq"]),
    ]:
        sub = df[df["evidence_grade"].isin(["A", "B"]) & df["domain"].isin(dom_filter)]
        r = run_bridge_on_subset(sub, preferred_anchor="Linear", use_ref_ops=True)
        dom_res[dom_name] = {
            "n_nodes": r["n_nodes"], "n_edges": r["n_edges"], "anchor": r["anchor"],
            "i2_pct": r.get("i2_pct"), "tau_mult": r.get("tau_mult"),
            "cycle_closure_med_dec": r.get("cycle_closure", {}).get("median_abs_err_log10"),
        }
        print(f"  [DOMAIN {dom_name:18s}] nodes={r['n_nodes']:2d}, edges={r['n_edges']:3d}, anchor={r['anchor']}, "
              f"I2={r.get('i2_pct', float('nan')):.1f}%, tau={r.get('tau_mult', float('nan')):.2f}x")

    # Build aligned point cloud mapped onto full bridge origin (clearly tagged with evidence_grade!)
    pts = full_res["pts"].copy()
    pts["fam_theta"] = pts["arch_family"].map(full_res["estimates"])
    pts = pts[pts["fam_theta"].notna()].copy()
    # Center within benchmark using connected family means so point scatter mirrors NMA solution faithfully
    bm_shift = {}
    for bm, g in pts.groupby("benchmark"):
        fmed = g.groupby("arch_family")["y_eff_b"].median()
        ft = g.groupby("arch_family")["fam_theta"].first()
        bm_shift[bm] = float(np.median(ft - fmed))
    pts["aligned_log10_eta"] = pts["y_eff_b"] + pts["benchmark"].map(bm_shift)
    pts["aligned_mult"] = 10.0 ** pts["aligned_log10_eta"]
    pts.to_parquet(RES / "v02_aligned_points.parquet", index=False)

    pstats = build_family_features(df, full_res["estimates"], full_res["se"])
    pstats.to_csv(RES / "v02_paradigm_stats.csv", index=False)

    # -------------------------------------------------------------------------
    # AUDIT B: 4-Cell Cross-Domain Interaction Audit (Codex v0.1 §7.1)
    # -------------------------------------------------------------------------
    df_int, int_summary = four_cell_interaction_audit(full_res["edges"])
    df_int.to_csv(RES / "v02_cross_domain_interactions.csv", index=False)
    print(f"  [4-CELL] tests={int_summary.get('n_4cell_tests')}, pairs={int_summary.get('unique_family_pairs')}, "
          f"med_mult={int_summary.get('median_interaction_mult', float('nan')):.2f}x, "
          f"p90_mult={int_summary.get('p90_interaction_mult', float('nan')):.2f}x, "
          f"sign_rev={int_summary.get('sign_reversal_rate_pct', float('nan')):.1f}%, "
          f"pass_2x={int_summary.get('passes_2x_equiv_pct', float('nan')):.1f}%")

    # -------------------------------------------------------------------------
    # AUDIT C: STRICT LEAK-FREE Temporal Split (year <= 2016 -> year >= 2017)
    # ZERO post-2017 records touch slope estimation, normalization, or WLS!
    # -------------------------------------------------------------------------
    df_pre = df[(df["year"] <= 2016) & df["evidence_grade"].isin(["A", "B", "C"])].copy()
    df_post = df[(df["year"] >= 2017) & df["evidence_grade"].isin(["A", "B", "C"])].copy()

    pre_bridge = run_bridge_on_subset(df_pre, preferred_anchor="Linear", use_ref_ops=True)
    post_bridge = run_bridge_on_subset(df_post, preferred_anchor="Transformer", use_ref_ops=True)
    print(f"  [PRE-2016 PURE BRIDGE] nodes={pre_bridge['n_nodes']}, edges={pre_bridge['n_edges']}, anchor={pre_bridge['anchor']}")
    print(f"  [POST-2017 PURE BRIDGE] nodes={post_bridge['n_nodes']}, edges={post_bridge['n_edges']}, anchor={post_bridge['anchor']}")

    tr_df = build_family_features(df_pre, pre_bridge["estimates"], pre_bridge["se"])
    te_fams_disjoint = set(post_bridge["estimates"].keys()) - set(tr_df["arch_family"])
    te_post_df = build_family_features(
        df_post,
        {k: v for k, v in post_bridge["estimates"].items() if k in te_fams_disjoint},
        {k: v for k, v in post_bridge["se"].items() if k in te_fams_disjoint},
    )
    te_full_df = build_family_features(
        df_post,
        {k: v for k, v in full_res["estimates"].items() if k in te_fams_disjoint},
        {k: v for k, v in full_res["se"].items() if k in te_fams_disjoint},
    )

    mu, sd, beta = fit_ridge_primitives(tr_df, lam=0.5)
    fc_post, metrics_post = eval_forecast(te_post_df, mu, sd, beta)
    fc_full, metrics_full = eval_forecast(te_full_df, mu, sd, beta)
    fc_post.to_csv(RES / "v02_leakfree_temporal_forecast.csv", index=False)

    # Compare vs old leaky Cycle 3 number honestly
    c3_prim = json.loads((RES / "cycle3_primitives_law.json").read_text())
    leaky_rho = c3_prim["temporal_pre2016_to_post2017"]["post2017_spearman_rho"]
    leaky_acc = c3_prim["temporal_pre2016_to_post2017"]["all_pairs_directional_acc_pct"]

    print(f"  [LEAK-FREE <=2016 -> >=2017] (vs post-only bridge, n={metrics_post['n_test_families']}): "
          f"rho={metrics_post['spearman_rho']:.3f}, dir_acc={metrics_post['pairwise_dir_acc_pct']:.1f}%, "
          f"rmse_centered={metrics_post['rmse_log10_centered']:.3f} dec")
    print(f"  [LEAK-FREE <=2016 -> >=2017] (vs full-corpus ref, n={metrics_full['n_test_families']}): "
          f"rho={metrics_full['spearman_rho']:.3f}, dir_acc={metrics_full['pairwise_dir_acc_pct']:.1f}% "
          f"(vs old leaky Cycle 3: rho={leaky_rho:.3f}, dir_acc={leaky_acc:.1f}%)")

    # Save summary JSON
    out = {
        "full_abc_bridge": {
            "n_nodes": full_res["n_nodes"],
            "n_edges": full_res["n_edges"],
            "anchor": full_res["anchor"],
            "tau2": full_res["tau2"],
            "tau_mult": full_res["tau_mult"],
            "i2_pct": full_res["i2_pct"],
            "cycle_closure": full_res["cycle_closure"],
        },
        "ab_controlled_bridge": {
            "n_nodes": ab_res["n_nodes"],
            "n_edges": ab_res["n_edges"],
            "anchor": ab_res["anchor"],
            "tau_mult": ab_res.get("tau_mult"),
            "i2_pct": ab_res.get("i2_pct"),
            "cycle_closure": ab_res.get("cycle_closure"),
        },
        "domain_stratified_ab": dom_res,
        "cross_domain_4cell_audit": int_summary,
        "leakfree_temporal_forecast": {
            "train_cut": "year <= 2016 (pure subset bridge, ZERO post-2017 rows)",
            "train_families": sorted(tr_df["arch_family"].tolist()),
            "n_train_families": int(len(tr_df)),
            "pre_bridge_edges": pre_bridge["n_edges"],
            "post_bridge_edges": post_bridge["n_edges"],
            "beta_standardized_ridge05": dict(zip(["intercept"] + PRIM_COLS, [float(b) for b in beta])),
            "eval_vs_post_only_bridge": metrics_post,
            "eval_vs_full_corpus_ref": metrics_full,
            "comparison_old_leaky_cycle3": {
                "spearman_rho": float(leaky_rho),
                "pairwise_dir_acc_pct": float(leaky_acc),
                "reason_leaky": "Cycle 3 fit WLS bridge on full 1950-2026 graph before splitting by year_median <= 2016.",
            },
        },
    }
    (RES / "v02_alignment_audit.json").write_text(json.dumps(out, indent=2))
    print(f"[OK] Saved {RES / 'v02_alignment_audit.json'} and companion tables.")


if __name__ == "__main__":
    main()
