#!/usr/bin/env python3
"""Verbatim-verified extraction of 29 landmark & 2017-2026 frontier PDFs on disk.

HARD INTEGRITY GATE:
  For EVERY single row, this script opens the source PDF via PyMuPDF (fitz),
  extracts text from `page_num` (allowing +-1 page tolerance for page breaks),
  normalizes whitespace & Unicode minus signs ONLY for matching, and asserts
  that `metric_verbatim` literally appears in that page's text.
  Exits non-zero if ANY row fails verbatim verification.

Outputs:
  Shared-Data/normalized/antigravity/frontier_2017_2026_pdf_tables.parquet
  Antigravity-Research/results/frontier_pdf_extraction_audit.json
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import fitz
import pandas as pd

ROOT = Path("/Users/a/research/CGI asset/Architecture-Language")
OUT_PARQUET = ROOT / "Shared-Data/normalized/antigravity/frontier_2017_2026_pdf_tables.parquet"
OUT_AUDIT = ROOT / "Antigravity-Research/results/frontier_pdf_extraction_audit.json"
TODAY = datetime.now(timezone.utc).strftime("%Y-%m-%d")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def norm_for_match(s: str) -> str:
    s = s.replace("\u2212", "-").replace("\u2013", "-").replace("\u2014", "-")
    s = s.replace("\u00a0", " ").replace("\ufb01", "fi").replace("\ufb02", "fl")
    s = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def main() -> None:
    rows: list[dict[str, Any]] = []
    sha_cache: dict[str, str] = {}
    doc_cache: dict[str, list[str]] = {}

    def add(
        source_paper: str,
        arxiv_id: str,
        pdf_rel: str,
        page_num: int,
        page_table: str,
        year: int,
        pub_date: str,
        domain: str,
        benchmark: str,
        model_name: str,
        arch_family: str,
        paradigm: str,
        mechanism_tags: str,
        params_total: float | None,
        params_active: float | None,
        train_tokens: float | None,
        c_train_flops: float | None,
        c_train_method: str,
        metric_name: str,
        metric_value: float,
        metric_verbatim: str,
        metric_better: str,
        evidence_grade: str,
        control_group: str,
        notes: str = "",
    ) -> None:
        if pdf_rel not in sha_cache:
            sha_cache[pdf_rel] = sha256_file(ROOT / pdf_rel)
        rows.append({
            "source_paper": source_paper,
            "arxiv_id": arxiv_id,
            "pdf_rel": pdf_rel,
            "pdf_sha256": sha_cache[pdf_rel],
            "page_num": int(page_num),
            "page_table": page_table,
            "year": int(year),
            "pub_date": pub_date,
            "domain": domain,
            "benchmark": benchmark,
            "model_name": model_name,
            "arch_family": arch_family,
            "paradigm": paradigm,
            "mechanism_tags": mechanism_tags,
            "params_total": float(params_total) if params_total is not None else float("nan"),
            "params_active": float(params_active) if params_active is not None else float("nan"),
            "train_tokens": float(train_tokens) if train_tokens is not None else float("nan"),
            "c_train_flops": float(c_train_flops) if c_train_flops is not None else float("nan"),
            "c_train_method": c_train_method,
            "metric_name": metric_name,
            "metric_value": float(metric_value),
            "metric_verbatim": metric_verbatim,
            "metric_better": metric_better,
            "evidence_grade": evidence_grade,
            "control_group": control_group,
            "notes": notes,
            "retrieval_date": TODAY,
        })

    # =========================================================================
    # 2026 FRONTIER WAVE (9 papers)
    # =========================================================================

    # 1. Kimi Attention Residuals (arXiv:2603.15031, attres.pdf) — Table 2 (p9) & Table 4 (p11)
    p = "Training-History/raw/attres.pdf"
    for act_p, toks, b_loss, blk_loss, full_loss, mhc_loss in [
        (194e6, 38.7e9, "1.931", "1.909", "1.899", "1.906"),
        (241e6, 45.4e9, "1.895", "1.875", "1.874", "1.869"),
        (296e6, 62.1e9, "1.829", "1.809", "1.804", "1.807"),
        (436e6, 87.9e9, "1.766", "1.746", "1.737", "1.747"),
        (528e6, 119.0e9, "1.719", "1.693", "1.692", "1.694"),
    ]:
        fl = 6.0 * act_p * toks
        for mlabel, fam, mtag, lv in [
            ("Baseline PreNorm", "Frontier_MoE_LLM", "prenorm_res", b_loss),
            ("Block AttnRes (N=8)", "AttnRes_TF", "block_attn_res", blk_loss),
            ("Full AttnRes", "AttnRes_TF", "full_attn_res", full_loss),
            ("mHC(-lite)", "AttnRes_TF", "mhc_multistream_res", mhc_loss),
        ]:
            add("Kimi_AttnRes_2026", "2603.15031", p, 9, "p.9 Table 2", 2026, "2026-03-16",
                "Language", "Kimi_AttnRes_Scaling_ValLoss", f"{mlabel} ({int(act_p/1e6)}M)",
                fam, "MoE_AttnRes", mtag, None, act_p, toks, fl, "chinchilla_6n_act_d_reported",
                "val_loss", float(lv), lv, "lower", "A", f"AttnRes_T2_{int(act_p/1e6)}M",
                "MoE active params excl emb; identical recipe & tokens")
    # Table 4 (p11) 16-layer ablation at 436M-act / 87.9B tokens
    fl_ar = 6.0 * 436e6 * 87.9e9
    for nm, fam, mtag, lv in [
        ("DenseFormer (static depth)", "Frontier_MoE_LLM", "static_cross_layer", "1.767"),
        ("SWA Residual (W=1+8)", "AttnRes_TF", "swa_cross_layer", "1.764"),
        ("Full AttnRes w/ input-dep Q", "AttnRes_TF", "full_attn_res+dynQ", "1.731"),
        ("Full AttnRes w/ input-indep mix", "AttnRes_TF", "full_attn_res_static", "1.749"),
        ("Full AttnRes w/ sigmoid", "AttnRes_TF", "full_attn_res_sigmoid", "1.741"),
        ("Block AttnRes (S=4) multihead H=16", "AttnRes_TF", "block_attn_res_mh", "1.752"),
    ]:
        add("Kimi_AttnRes_2026", "2603.15031", p, 11, "p.11 Table 4", 2026, "2026-03-16",
            "Language", "Kimi_AttnRes_16L_Ablation", nm, fam, "MoE_AttnRes", mtag,
            None, 436e6, 87.9e9, fl_ar, "chinchilla_6n_act_d_reported",
            "val_loss", float(lv), lv, "lower", "A", "AttnRes_T4_16L", "identical compute budget")
    # Table 3 (p10) 48B/3B-act 1.4T tokens
    for nm, fam, acc_s in [("Kimi Linear 48B-A3B Baseline", "Hybrid_Mamba_TF", "73.5"), ("Kimi Linear 48B-A3B + AttnRes", "AttnRes_TF", "74.6")]:
        add("Kimi_AttnRes_2026", "2603.15031", p, 10, "p.10 Table 3", 2026, "2026-03-16",
            "Language", "Kimi_48B_1.4T_MMLU", nm, fam, "MoE_AttnRes", "block_attn_res_48B",
            48e9, 3e9, 1.4e12, 6.0 * 3e9 * 1.4e12, "chinchilla_6n_act_d_reported",
            "mmlu_pct", float(acc_s), acc_s, "higher", "A", "AttnRes_T3_48B", "same 1.4T pretraining recipe")

    # 2. Token-Level Adaptive Latent CoT (arXiv:2602.08220) — Table 1 (p9, exact FLOPs x1e20)
    p = "Structure-Test/sources/2602.08220.pdf"
    t2602 = [
        ("Looped LLaMA-410M (4 loops)", "Looped_TF", "loop_4", 410e6, 2.56e20, "46.1", "46.4"),
        ("Pause LLaMA-410M (3 pauses)", "Transformer_PP", "pause_3", 410e6, 2.56e20, "45.7", "45.6"),
        ("PonderLM-410M (3 steps)", "Looped_TF", "ponder_3", 410e6, 2.56e20, "46.9", "47.4"),
        ("PonderLM2-410M (1 step)", "Looped_TF", "ponder2_1", 410e6, 5.12e20, "46.4", "47.1"),
        ("MoR-410M (4 Recursions)", "Looped_TF", "mixture_of_recursions", 410e6, 2.27e20, "44.9", "46.3"),
        ("LLaMA-1.4B (baseline)", "Transformer_PP", "dense_baseline", 1.4e9, 2.18e20, "47.7", "47.5"),
        ("Adaptive Latent CoT 410M (lmax=3)", "Looped_TF", "adaptive_latent_cot", 410e6, 2.27e20, "48.1", "47.9"),
        ("Looped LLaMA-1.4B (4 loops)", "Looped_TF", "loop_4", 1.4e9, 8.74e20, "50.9", "50.5"),
        ("Pause LLaMA-1.4B (3 pauses)", "Transformer_PP", "pause_3", 1.4e9, 8.74e20, "51.0", "50.4"),
        ("PonderLM-1.4B (3 steps)", "Looped_TF", "ponder_3", 1.4e9, 8.74e20, "51.5", "51.5"),
        ("Adaptive Latent CoT 1.4B (lmax=3)", "Looped_TF", "adaptive_latent_cot", 1.4e9, 7.47e20, "53.1", "52.5"),
        ("PonderLM-1.4B (4 steps)", "Looped_TF", "ponder_4", 1.4e9, 10.92e20, "51.4", "52.1"),
        ("PonderLM2-1.4B (1 step)", "Looped_TF", "ponder2_1", 1.4e9, 17.47e20, "52.3", "51.9"),
        ("Adaptive Latent CoT 1.4B (lmax=5)", "Looped_TF", "adaptive_latent_cot", 1.4e9, 10.84e20, "54.5", "54.7"),
    ]
    for nm, fam, mtag, par, fl, z0, s5 in t2602:
        add("Zeng2026_AdaptiveLatentCoT", "2602.08220", p, 9, "p.9 Table 1 (0-shot)", 2026, "2026-02-07",
            "Language", "Pile_26B_9Task_0shot", nm, fam, "Looped_Adaptive", mtag,
            par, par, 26e9, fl, "reported_exact_table1_kaplan",
            "avg_acc_pct", float(z0), z0, "higher", "A", "ALCoT_T1_0shot", "identical Pile 26B protocol")

    # 3. Sparse Growing Transformer (arXiv:2603.23998) — Table 1 (p6) & Table 2 (p7)
    p = "Structure-Test/sources/2603.23998.pdf"
    sgt_t1 = [
        ("Vanilla (275M)", "Transformer_PP", "dense", 275e6, 42.83e18, "33.81", "SGT_275M"),
        ("Block Loop (275M)", "Looped_TF", "static_block_loop", 275e6, 51.50e18, "34.04", "SGT_275M"),
        ("SGT K=1 (275M)", "Looped_TF", "sparse_head_loop", 275e6, 43.46e18, "34.48", "SGT_275M"),
        ("SGT K=2 (275M)", "Looped_TF", "sparse_head_loop", 275e6, 43.88e18, "34.64", "SGT_275M"),
        ("SGT K=3 (275M)", "Looped_TF", "sparse_head_loop", 275e6, 44.21e18, "34.40", "SGT_275M"),
        ("Vanilla (573M)", "Transformer_PP", "dense", 573e6, 87.41e18, "35.39", "SGT_573M"),
        ("Block Loop (573M)", "Looped_TF", "static_block_loop", 573e6, 101.76e18, "35.82", "SGT_573M"),
        ("SGT K=1 (573M)", "Looped_TF", "sparse_head_loop", 573e6, 88.15e18, "35.68", "SGT_573M"),
        ("SGT K=2 (573M)", "Looped_TF", "sparse_head_loop", 573e6, 88.60e18, "35.59", "SGT_573M"),
        ("SGT K=3 (573M)", "Looped_TF", "sparse_head_loop", 573e6, 88.96e18, "36.41", "SGT_573M"),
        ("Vanilla (1.2B)", "Transformer_PP", "dense", 1.2e9, 175.76e18, "37.58", "SGT_1.2B"),
        ("Block Loop (1.2B)", "Looped_TF", "static_block_loop", 1.2e9, 205.65e18, "37.51", "SGT_1.2B"),
        ("SGT K=1 (1.2B)", "Looped_TF", "sparse_head_loop", 1.2e9, 177.06e18, "37.61", "SGT_1.2B"),
        ("SGT K=2 (1.2B)", "Looped_TF", "sparse_head_loop", 1.2e9, 177.85e18, "37.91", "SGT_1.2B"),
        ("SGT K=3 (1.2B)", "Looped_TF", "sparse_head_loop", 1.2e9, 178.48e18, "37.60", "SGT_1.2B"),
    ]
    for nm, fam, mtag, par, fl, avg, grp in sgt_t1:
        add("Chen2026_SGT", "2603.23998", p, 6, "p.6 Table 1", 2026, "2026-03-25",
            "Language", "SGT_8Task_Reasoning_Avg", nm, fam, "Looped_Adaptive", mtag,
            par, par, None, fl, "reported_exact_table1",
            "avg_acc_pct", float(avg), avg, "higher", "A", grp, "exact total train FLOPs reported")
    sgt_t2 = [
        ("Vanilla (573M)", "Transformer_PP", "dense", 87.41e18, "23.973"),
        ("L2 Block Loop", "Looped_TF", "block_loop", 92.20e18, "23.560"),
        ("L2 Attention Loop", "Looped_TF", "attn_loop", 89.01e18, "23.503"),
        ("L2 High-Ent Head Loop", "Looped_TF", "high_ent_head_loop", 87.74e18, "23.452"),
        ("L2 Low-Ent Head Loop", "Looped_TF", "low_ent_head_loop", 87.74e18, "23.502"),
        ("L8 Block Loop", "Looped_TF", "block_loop", 92.20e18, "23.836"),
        ("L8 Attention Loop", "Looped_TF", "attn_loop", 89.01e18, "23.537"),
        ("L8 High-Ent Head Loop", "Looped_TF", "high_ent_head_loop", 87.74e18, "23.487"),
        ("L8 Low-Ent Head Loop", "Looped_TF", "low_ent_head_loop", 87.74e18, "23.505"),
        ("L16 Block Loop", "Looped_TF", "block_loop", 92.20e18, "23.711"),
        ("L16 High-Ent Head Loop", "Looped_TF", "high_ent_head_loop", 87.74e18, "23.503"),
        ("L16 Low-Ent Head Loop", "Looped_TF", "low_ent_head_loop", 87.74e18, "23.797"),
    ]
    for nm, fam, mtag, fl, ppl in sgt_t2:
        add("Chen2026_SGT", "2603.23998", p, 7, "p.7 Table 2", 2026, "2026-03-25",
            "Language", "SGT_573M_Loop_Ablation_PPL", nm, fam, "Looped_Adaptive", mtag,
            573e6, 573e6, None, fl, "reported_exact_table2",
            "val_ppl", float(ppl), ppl, "lower", "A", "SGT_T2_573M", "exact FLOPs & PPL")

    # 4. Latent Recurrent Transformer (arXiv:2605.26797) — Table 1 (p7)
    p = "Structure-Test/sources/2605.26797.pdf"
    for nm, fam, mtag, bpb in [
        ("Transformer baseline (20L, 1fwd)", "Transformer_PP", "dense_baseline", "0.767"),
        ("Loop Transformer (2 loops)", "Looped_TF", "depth_loop_2", "0.753"),
        ("Loop Transformer (3 loops)", "Looped_TF", "depth_loop_3", "0.749"),
        ("PonderLM-2 (1 thought)", "Looped_TF", "latent_thought_1", "0.753"),
        ("LRT interleaved (S=2, 1fwd)", "Looped_TF", "latent_recurrent_tf", "0.752"),
        ("LRT full-seq (K=3, 1fwd)", "Looped_TF", "latent_recurrent_tf_k3", "0.749"),
    ]:
        add("Huang2026_LRT", "2605.26797", p, 7, "p.7 Table 1", 2026, "2026-05-26",
            "Language", "LRT_20L_FineWebEdu_BPB", nm, fam, "Recurrent_TF", mtag,
            None, None, None, None, "missing_exact_flops_iso_setup",
            "bpb", float(bpb), bpb, "lower", "D", "LRT_T1_20L", "same 20L setup; exact FLOPs not in T1")

    # 5. Qwen3.8-Next (arXiv:2608.30320) — Table 1 (p5), Table 2 (p8), Table 5 (p11), Table 6 (p12)
    p = "Empirical-Atlas/sources/2608.30320.pdf"
    fl_qwen1 = 6.0 * 3e9 * 480e9  # 25B-A3B MoE, 400B + 80B tokens
    for nm, fam, mtag, avg in [
        ("Qwen3.5-25B-A3B Full Attn", "Frontier_MoE_LLM", "full_attn_moe", "49.87"),
        ("Qwen3.5-25B-A3B SWA Hybrid (1:3)", "Hybrid_Mamba_TF", "swa_hybrid_moe", "51.15"),
        ("Qwen3.5-25B-A3B GDN Hybrid (1:3)", "Gated_DeltaNet", "gdn_hybrid_moe", "53.81"),
    ]:
        add("QwenTeam2026_Qwen38Next", "2608.30320", p, 5, "p.5 Table 1", 2026, "2026-08-31",
            "Language", "Qwen38_25BA3B_9Task_Avg", nm, fam, "Hybrid_Linear_MoE", mtag,
            25e9, 3e9, 480e9, fl_qwen1, "chinchilla_6n_act_d_480B",
            "avg_acc_pct", float(avg), avg, "higher", "A", "Qwen38_T1_Mixer", "identical 28L 25B-A3B MoE, 480B tok")
    # Table 2 (p8) QSA vs Full Attn on Qwen3.8-Flash-Next 125B-A6B
    for nm, mtag, avg in [("Qwen3.8-Flash-Next Full Attn", "full_attn_qwen38", "75.9"), ("Qwen3.8-Flash-Next w/ QSA", "qsa_microblock_sparse", "76.8")]:
        add("QwenTeam2026_Qwen38Next", "2608.30320", p, 8, "p.8 Table 2", 2026, "2026-08-31",
            "Language", "Qwen38_125BA6B_QSA_Avg", nm, "Gated_DeltaNet", "Hybrid_Linear_MoE", mtag,
            125e9, 6e9, None, None, "missing_cpt_flops",
            "avg_acc_pct", float(avg), avg, "higher", "D", "Qwen38_T2_QSA", "same 125B-A6B CPT; total tok omitted")
    # Table 5 (p11) Residual read/write ablation on 25B-A3B trained on 560B tokens
    fl_qwen5 = 6.0 * 3e9 * 560e9
    for nm, fam, mtag, loss_s, avg_s in [
        ("Pre-norm Residual (25B-A3B)", "Gated_DeltaNet", "prenorm_res", "1.617", "50.91"),
        ("mHC Static nr=4 (25B-A3B)", "AttnRes_TF", "mhc_static_4", "1.596", "52.49"),
        ("mHC Dynamic nr=4 (25B-A3B)", "AttnRes_TF", "mhc_dynamic_4", "1.594", "54.47"),
        ("Gated Residual GR nr=4 (25B-A3B)", "AttnRes_TF", "gated_residual_4", "1.590", "54.66"),
    ]:
        add("QwenTeam2026_Qwen38Next", "2608.30320", p, 11, "p.11 Table 5", 2026, "2026-08-31",
            "Language", "Qwen38_25BA3B_560B_Residual_Loss", nm, fam, "Hybrid_Linear_MoE", mtag,
            25e9, 3e9, 560e9, fl_qwen5, "chinchilla_6n_act_d_560B",
            "val_loss", float(loss_s), loss_s, "lower", "A", "Qwen38_T5_Res", f"9-task avg={avg_s}%")
    # Table 6 (p12) Residual designs at 28 layers w/ GN
    for nm, mtag, loss_s in [
        ("Pre-norm residual + GN (28L)", "prenorm+gn", "1.787"),
        ("Block AttnRes S=4 + GN (28L)", "block_attn_res_s4+gn", "1.768"),
        ("Block AttnRes S=2 + GN (28L)", "block_attn_res_s2+gn", "1.766"),
        ("Full AttnRes + GN (28L)", "full_attn_res+gn", "1.758"),
        ("GR nr=4 (28L)", "gated_residual_4", "1.762"),
    ]:
        add("QwenTeam2026_Qwen38Next", "2608.30320", p, 12, "p.12 Table 6", 2026, "2026-08-31",
            "Language", "Qwen38_28L_AttnRes_vs_GR_Loss", nm, "AttnRes_TF", "MoE_AttnRes", mtag,
            None, None, None, None, "missing_exact_flops_iso_setup",
            "train_loss", float(loss_s), loss_s, "lower", "B", "Qwen38_T6_AttnRes_GR", "iso-28L controlled loss")

    # 6. Trading Depth for Time in Recurrent Transformers (arXiv:2609.21605) — Table 1 (p7) & Table 4 (p12)
    p = "Structure-Test/sources/2609.21605.pdf"
    t2609 = [
        ("Transformer 1x", "Transformer_PP", "dense_1x", 1.0, 1.0, "0.818", "0.788"),
        ("Transformer 2x depth", "Transformer_PP", "dense_2x", 2.0, 1.0, "0.798", "0.767"),
        ("Transformer 3x depth", "Transformer_PP", "dense_3x", 3.0, 1.0, "0.789", "0.756"),
        ("Loop Transformer 2 loops", "Looped_TF", "loop_2", 1.0, 2.0, "0.804", "0.774"),
        ("Loop Transformer 3 loops", "Looped_TF", "loop_3", 1.0, 3.0, "0.799", "0.768"),
        ("Loop Transformer 4 loops", "Looped_TF", "loop_4", 1.0, 3.9, "0.795", "0.764"),
        ("PonderLM-2 (1 thought)", "Looped_TF", "ponder2_1", 1.0, 2.1, "0.797", "0.752"),
        ("PonderLM-2 (2 thoughts)", "Looped_TF", "ponder2_2", 1.0, 3.1, "0.789", "0.745"),
        ("LRT 1x", "Looped_TF", "lrt_1x", 1.04, 1.1, "0.798", "0.762"),
        ("LRT 2x depth", "Looped_TF", "lrt_2x", 2.00, 2.2, "0.780", "0.741"),
        ("LRT 3x depth", "Looped_TF", "lrt_3x", 2.96, 3.3, "0.771", "0.731"),
        ("LRT + 1 thought token", "Looped_TF", "lrt_tt1", 1.04, 2.3, "0.783", "0.742"),
        ("LRT + 2 thought tokens", "Looped_TF", "lrt_tt2", 1.04, 3.4, "0.776", "0.736"),
    ]
    for nm, fam, mtag, pm, cm, b16, b20 in t2609:
        add("Huang2026_DepthForTime", "2609.21605", p, 7, "p.7 Table 1 (16L)", 2026, "2026-09-20",
            "Language", "DepthForTime_16L_D10_BPB", f"{nm} (16L)", fam, "Recurrent_TF", mtag,
            pm, pm, 10.0, cm, "normalized_relative_to_1x_baseline",
            "bpb", float(b16), b16, "lower", "B", "DFT_T1_16L", "3-seed mean BPB; params & lat rel to 1x")
        add("Huang2026_DepthForTime", "2609.21605", p, 7, "p.7 Table 1 (20L)", 2026, "2026-09-20",
            "Language", "DepthForTime_20L_D10_BPB", f"{nm} (20L)", fam, "Recurrent_TF", mtag,
            pm, pm, 10.0, cm, "normalized_relative_to_1x_baseline",
            "bpb", float(b20), b20, "lower", "B", "DFT_T1_20L", "3-seed mean BPB; params & lat rel to 1x")
    # Table 4 (p12) matched-FLOP endpoints (Vanilla 2x & Loop2 at D=20/160 vs LRT-2x/Ponder2/LRT-TT1 at D=10/80)
    for nm, fam, d_tok, fl_rel, bpb_s in [
        ("Vanilla 2x (D=20)", "Transformer_PP", 20.0, 20.0, "0.769"),
        ("Loop2 (D=20)", "Looped_TF", 20.0, 20.0, "0.777"),
        ("LRT 2x (D=10)", "Looped_TF", 10.0, 20.0, "0.780"),
        ("PonderLM-2 TT1 (D=10)", "Looped_TF", 10.0, 20.0, "0.797"),
        ("LRT TT1 (D=10)", "Looped_TF", 10.0, 20.0, "0.783"),
        ("Vanilla 2x (D=160)", "Transformer_PP", 160.0, 160.0, "0.717"),
        ("Loop2 (D=160)", "Looped_TF", 160.0, 160.0, "0.729"),
        ("LRT 2x (D=80)", "Looped_TF", 80.0, 160.0, "0.712"),
        ("PonderLM-2 TT1 (D=80)", "Looped_TF", 80.0, 160.0, "0.733"),
        ("LRT TT1 (D=80)", "Looped_TF", 80.0, 160.0, "0.718"),
    ]:
        add("Huang2026_DepthForTime", "2609.21605", p, 12, "p.12 Table 4", 2026, "2026-09-20",
            "Language", "DepthForTime_ComputeMatched_BPB", nm, fam, "Recurrent_TF", "compute_matched_curve",
            None, None, d_tok, fl_rel, "compute_normalized_data_ratio",
            "bpb", float(bpb_s), bpb_s, "lower", "B", f"DFT_T4_C{int(fl_rel)}", "matched compute-norm ratio")

    # 7. Looped Transformers as Optimizers (arXiv:2609.37379) — Table 3 (p7)
    p = "Structure-Test/sources/2609.37379.pdf"
    for nm, fam, par, toks, ppl_w, em_avg, grp in [
        ("Base 5B MoE [18L]", "Frontier_MoE_LLM", 5e9, 300e9, "13.08", "23.89", "OperLoop_5B_300B"),
        ("Parcae 5B MoE [4-4x3-2]", "Looped_TF", 2.8e9, 300e9, "13.98", "24.08", "OperLoop_5B_300B"),
        ("HyperLoop 5B MoE [4-4x3-2]", "Looped_TF", 2.8e9, 300e9, "13.96", "22.67", "OperLoop_5B_300B"),
        ("OperLoop 5B MoE [4-4x3-2]", "Looped_TF", 2.8e9, 300e9, "13.90", "25.58", "OperLoop_5B_300B"),
        ("Base 10B MoE [32L]", "Frontier_MoE_LLM", 10e9, 500e9, "11.06", "36.42", "OperLoop_10B_500B"),
        ("Parcae 10B MoE [4-8x3-4]", "Looped_TF", 4.8e9, 500e9, "11.76", "36.28", "OperLoop_10B_500B"),
        ("HyperLoop 10B MoE [4-8x3-4]", "Looped_TF", 4.8e9, 500e9, "11.87", "36.57", "OperLoop_10B_500B"),
        ("OperLoop 10B MoE [4-8x3-4]", "Looped_TF", 4.8e9, 500e9, "11.74", "37.46", "OperLoop_10B_500B"),
    ]:
        # Note: table reports exact 1x FLOPs relative to corresponding non-looped baseline
        add("Huang2026_OperLoop", "2609.37379", p, 7, "p.7 Table 3", 2026, "2026-09-29",
            "Language", "OperLoop_WikiText_PPL_IsoFLOP", nm, fam, "Looped_MoE", "optimizer_loop_transition",
            par, None, toks, None, "iso_flop_1x_baseline_active_unreported",
            "wikitext_ppl", float(ppl_w), ppl_w, "lower", "B", grp, f"EM_Avg={em_avg}% (exact 1x FLOPs)")

    # 8. LIFT: Loop Flow Transformers (arXiv:2610.05538) — Table 15 (p36 exact C_train) + Table 3 (p19-21 FID)
    p = "Structure-Test/sources/2610.05538.pdf"
    lift_rows = [
        ("DiT-B/2 (Dense, T=50)", "Diffusion_DiT", 130.30e6, 17.666e18, 19, "30.10", "LiFT_B2"),
        ("LiFT-B/2-R1 (Ktrain=8, Kinf=8)", "Looped_TF", 56.69e6, 17.697e18, 19, "45.70", "LiFT_B2"),
        ("LiFT-B/2-R2 (Ktrain=4, Kinf=4)", "Looped_TF", 67.32e6, 17.681e18, 19, "41.16", "LiFT_B2"),
        ("LiFT-B/2-R4 (Ktrain=2, Kinf=2)", "Looped_TF", 88.58e6, 17.673e18, 20, "37.95", "LiFT_B2"),
        ("LiFT-B/2-R4 (Kinf=16 ext)", "Looped_TF", 88.58e6, 17.673e18, 20, "33.87", "LiFT_B2"),
        ("DiT-L/2 (Dense, T=50)", "Diffusion_DiT", 457.83e6, 61.973e18, 19, "16.94", "LiFT_L2"),
        ("LiFT-L/2-R1 (Ktrain=20, Kinf=20)", "Looped_TF", 100.23e6, 62.089e18, 20, "33.50", "LiFT_L2"),
        ("LiFT-L/2-R5 (Ktrain=4, Kinf=4)", "Looped_TF", 175.79e6, 61.996e18, 20, "21.42", "LiFT_L2"),
        ("LiFT-L/2-R10 (Ktrain=2, Kinf=2)", "Looped_TF", 270.24e6, 61.984e18, 20, "20.30", "LiFT_L2"),
        ("LiFT-L/2-R10 (Kinf=8 ext)", "Looped_TF", 270.24e6, 61.984e18, 20, "10.95", "LiFT_L2"),
        ("DiT-XL/2 (Dense, T=50)", "Diffusion_DiT", 674.82e6, 91.098e18, 19, "15.54", "LiFT_XL2"),
        ("LiFT-XL/2-R4 (Ktrain=6, Kinf=6)", "Looped_TF", 198.34e6, 91.139e18, 21, "26.11", "LiFT_XL2"),
        ("LiFT-XL/2-R8 (Ktrain=3, Kinf=3)", "Looped_TF", 293.96e6, 91.118e18, 21, "16.95", "LiFT_XL2"),
        ("LiFT-XL/2-R8 (Kinf=32 ext)", "Looped_TF", 293.96e6, 91.118e18, 21, "9.50", "LiFT_XL2"),
        ("LiFT-XL/2-R12 (Ktrain=2, Kinf=2)", "Looped_TF", 389.58e6, 91.111e18, 21, "17.07", "LiFT_XL2"),
        ("LiFT-XL/2-R12 (Kinf=16 ext)", "Looped_TF", 389.58e6, 91.111e18, 21, "9.31", "LiFT_XL2"),
    ]
    for nm, fam, par, fl, pg, fid_s, grp in lift_rows:
        add("Derakhshani2026_LiFT", "2610.05538", p, pg, f"p.{pg} T3 + p.36 T15", 2026, "2026-10-05",
            "Diffusion", "ImageNet256_LiFT_FID50k", nm, fam, "Diffusion_Looped", "loop_flow_transformer",
            par, par, 3.2768e10, fl, "reported_exact_table15_eflops",
            "fid50k", float(fid_s), fid_s, "lower", "A", grp, "exact EFLOPs from Table 15; T=50 steps")

    # 9. ArchSpace (arXiv:2611.17332) — Table 4 (p8) & Table 7 (p12)
    p = "Structure-Test/sources/2611.17332.pdf"
    for nm, fam, par, fl, tpp, loss_s, pred_s, pg, tbl in [
        ("Qwen3.5-1.79B (extrap)", "Gated_DeltaNet", 1.79e9, 2.00e20, 9.1, "2.6290", "2.6337", 8, "p.8 Table 4"),
        ("Qwen3.5-2.64B (extrap)", "Gated_DeltaNet", 2.64e9, 4.43e20, 9.4, "2.5418", "2.5498", 8, "p.8 Table 4"),
        ("OLMo3-1.91B (extrap)", "Transformer_PP", 1.91e9, 2.98e20, 11.8, "2.6131", "2.6053", 8, "p.8 Table 4"),
        ("OLMo3-3.36B (extrap)", "Transformer_PP", 3.36e9, 9.80e20, 12.9, "2.4888", "2.4766", 8, "p.8 Table 4"),
        ("Qwen3.5-1.21B (Phase II 150B)", "Gated_DeltaNet", 1.21e9, 6.0 * 1.21e9 * 150e9, 129.8, "2.4878", "2.5256", 12, "p.12 Table 7"),
        ("OLMo3-1.00B (Phase II 150B)", "Transformer_PP", 1.00e9, 6.0 * 1.00e9 * 150e9, 156.9, "2.5374", "2.5516", 12, "p.12 Table 7"),
    ]:
        add("Wang2026_ArchSpace", "2611.17332", p, pg, tbl, 2026, "2026-11-16",
            "Language", "ArchSpace_ValLoss_Ladder", nm, fam, "Frontier_LLM", "scaling_reference_baseline",
            par, par, None, fl, "reported_exact_table4" if pg == 8 else "chinchilla_6nd_150B",
            "val_loss", float(loss_s), loss_s, "lower", "A", "ArchSpace_Qwen35_vs_OLMo3",
            f"TPP={tpp}, frozen_law_pred={pred_s}")

    # =========================================================================
    # 2024-2025 SSM / HYBRID / MOE / LINEAR-RNN WAVE (12 papers)
    # =========================================================================

    # 10. Mixtral 8x7B (arXiv:2401.04088) — Table 2 (p4)
    p = "Shared-Data/raw/antigravity/papers/2401.04088.pdf"
    for nm, fam, p_tot, p_act, toks, mmlu_s in [
        ("Llama 2 7B", "Transformer_PP", 7e9, 7e9, 2e12, "44.4%"),
        ("Llama 2 13B", "Transformer_PP", 13e9, 13e9, 2e12, "55.6%"),
        ("Llama 1 33B", "Transformer_PP", 33e9, 33e9, 1.4e12, "56.8%"),
        ("Llama 2 70B", "Transformer_PP", 70e9, 70e9, 2e12, "69.9%"),
        ("Mistral 7B", "Transformer_PP", 7e9, 7e9, None, "62.5%"),
        ("Mixtral 8x7B", "MoE_FineGrained", 47e9, 13e9, None, "70.6%"),
    ]:
        fl = (6.0 * p_act * toks) if toks else None
        add("Jiang2024_Mixtral", "2401.04088", p, 4, "p.4 Table 2", 2024, "2024-01-08",
            "Language", "Mixtral_T2_MMLU", nm, fam, "MoE_LLM" if "Mixtral" in nm else "LLM",
            "topk_2of8_moe" if "Mixtral" in nm else "dense_gqa",
            p_tot, p_act, toks, fl, "chinchilla_6nd_public_tok" if toks else "missing_mixtral_tokens",
            "mmlu_pct", float(mmlu_s.rstrip("%")), mmlu_s, "higher", "C" if toks else "D",
            "Mixtral_T2", "active params reported; Mixtral token count not disclosed")

    # 11. BlackMamba (arXiv:2402.01771) — Table II (p6, exact reported Training FLOPs!)
    p = "Structure-Test/sources/2402.01771.pdf"
    bm_rows = [
        ("Cerebras-GPT 111M", "Transformer", 111e6, 111e6, 2.6e18, "0.315"),
        ("OPT 125M", "Transformer", 125e6, 125e6, 4.1e20, "0.371"),
        ("Pythia 160M", "Transformer", 160e6, 160e6, 4.1e20, "0.375"),
        ("Cerebras-GPT 256M", "Transformer", 256e6, 256e6, 1.3e19, "0.347"),
        ("BlackMamba 342M/1.5B", "MoE_SSM", 1.5e9, 342e6, 6.4e20, "0.439"),
        ("OPT 350M", "Transformer", 350e6, 350e6, 1.1e21, "0.395"),
        ("Mamba 343M (controlled)", "Mamba_SSM", 343e6, 343e6, 8.0e20, "0.417"),
        ("Pythia 410M", "Transformer", 410e6, 410e6, 1.1e21, "0.419"),
        ("BlackMamba 631M/2.8B", "MoE_SSM", 2.8e9, 631e6, 1.2e21, "0.466"),
        ("Pythia 1B", "Transformer", 1e9, 1e9, 2.2e21, "0.456"),
        ("OPT 1.3B", "Transformer", 1.3e9, 1.3e9, 3.2e21, "0.478"),
        ("Pythia 1.4B", "Transformer", 1.4e9, 1.4e9, 3.2e21, "0.474"),
        ("OPT 2.8B", "Transformer", 2.8e9, 2.8e9, 6.1e21, "0.510"),
        ("Pythia 2.8B", "Transformer", 2.8e9, 2.8e9, 6.1e21, "0.513"),
    ]
    for nm, fam, pt, pa, fl, avg_s in bm_rows:
        grade = "A" if ("BlackMamba" in nm or "Mamba 343M" in nm) else "C"
        add("Anthony2024_BlackMamba", "2402.01771", p, 6, "p.6 Table II", 2024, "2024-02-01",
            "Language", "BlackMamba_7Task_Avg", nm, fam, "SSM_MoE" if "Black" in nm else "LLM",
            "mamba_sinkhorn_moe" if "Black" in nm else "baseline",
            pt, pa, None, fl, "reported_exact_table_ii",
            "avg_acc", float(avg_s), avg_s, "higher", grade, "BlackMamba_T2", "re-evaluated lm-eval v0.3.0")

    # 12. Jamba (arXiv:2403.19887) — Tables 4, 5, 7 (pp.9-12, identical data & params!)
    p = "Shared-Data/raw/antigravity/papers/2403.19887.pdf"
    for nm, fam, mtag, ollm_s, c4_s in [
        ("Attention 1.3B (250B)", "Transformer_PP", "pure_attn", "36.4", "-0.543"),
        ("Mamba 1.3B (250B)", "Mamba_SSM", "pure_mamba", "36.1", "-0.543"),
        ("Jamba 1.3B 1:3 no-MoE", "Hybrid_Mamba_TF", "hybrid_1to3", "37.2", "-0.533"),
        ("Jamba 1.3B 1:7 no-MoE", "Hybrid_Mamba_TF", "hybrid_1to7", "37.2", "-0.533"),
    ]:
        add("Lieber2024_Jamba", "2403.19887", p, 9, "p.9 Table 4", 2024, "2024-03-28",
            "Language", "Jamba_1.3B_250B_C4_BPB", nm, fam, "Hybrid_SSM_TF", mtag,
            1.3e9, 1.3e9, 250e9, 6.0 * 1.3e9 * 250e9, "chinchilla_6nd_250B_exact",
            "c4_nll_bpb", float(c4_s.lstrip("-")), c4_s, "lower", "A", "Jamba_T4_1.3B", f"OLLM={ollm_s}")
    for nm, fam, mtag, ollm_s, c4_s, grp in [
        ("Attention 7B (50B)", "Transformer_PP", "pure_attn", "36.1", "-0.555", "Jamba_T5_7B"),
        ("Mamba 7B (50B)", "Mamba_SSM", "pure_mamba", "35.3", "-0.554", "Jamba_T5_7B"),
        ("Jamba 7B 1:7 no-MoE (50B)", "Hybrid_Mamba_TF", "hybrid_1to7", "36.6", "-0.547", "Jamba_T5_7B"),
    ]:
        add("Lieber2024_Jamba", "2403.19887", p, 10, "p.10 Table 5", 2024, "2024-03-28",
            "Language", "Jamba_7B_50B_C4_BPB", nm, fam, "Hybrid_SSM_TF", mtag,
            7e9, 7e9, 50e9, 6.0 * 7e9 * 50e9, "chinchilla_6nd_50B_exact",
            "c4_nll_bpb", float(c4_s.lstrip("-")), c4_s, "lower", "A", grp, f"OLLM={ollm_s}")
    for nm, fam, mtag, pt, pa, ollm_s, c4_s in [
        ("Jamba 7B no-MoE (50B)", "Hybrid_Mamba_TF", "hybrid_1to7", 7e9, 7e9, "36.6", "-0.547"),
        ("Jamba 7B + MoE (16E/2act)", "Hybrid_Mamba_TF", "hybrid_1to7_moe", 52e9, 12e9, "38.1", "-0.534"),
    ]:
        add("Lieber2024_Jamba", "2403.19887", p, 12, "p.12 Table 7", 2024, "2024-03-28",
            "Language", "Jamba_7B_MoE_Ablation_C4", nm, fam, "Hybrid_SSM_MoE", mtag,
            pt, pa, 50e9, 6.0 * pa * 50e9, "chinchilla_6n_act_d_50B",
            "c4_nll_bpb", float(c4_s.lstrip("-")), c4_s, "lower", "A", "Jamba_T7_MoE", f"OLLM={ollm_s}")

    # 13. DeepSeek-V2 (arXiv:2405.04434) — Table 2 (p15), Table 8 & Table 9 (p32)
    p = "Shared-Data/raw/antigravity/papers/2405.04434.pdf"
    for nm, fam, pa, pt, mmlu_s in [
        ("Dense 7B w/ MQA (1.33T)", "Transformer_PP", 7.1e9, 7.1e9, "37.9"),
        ("Dense 7B w/ GQA-8 (1.33T)", "Transformer_PP", 6.9e9, 6.9e9, "41.2"),
        ("Dense 7B w/ MHA (1.33T)", "Transformer_PP", 6.9e9, 6.9e9, "45.2"),
    ]:
        add("DeepSeekAI2024_V2", "2405.04434", p, 32, "p.32 Table 8", 2024, "2024-05-07",
            "Language", "DeepSeekV2_Attn_Ablation_MMLU", nm, fam, "Transformer", "attn_kv_ablation",
            pt, pa, 1.33e12, 6.0 * pa * 1.33e12, "chinchilla_6nd_1.33T_exact",
            "mmlu_pct", float(mmlu_s), mmlu_s, "higher", "A", "DSV2_T8_7B_Attn", "identical 1.33T tokens")
    for nm, fam, mtag, pa, pt, toks, mmlu_s, grp in [
        ("Small MoE w/ MHA (1.33T)", "MoE_FineGrained", "moe_mha", 2.5e9, 15.8e9, 1.33e12, "48.7", "DSV2_T9_SmallMoE"),
        ("Small MoE w/ MLA (1.33T)", "MLA_MoE", "moe_mla", 2.4e9, 15.7e9, 1.33e12, "50.0", "DSV2_T9_SmallMoE"),
        ("Large MoE w/ MHA (420B)", "MoE_FineGrained", "moe_mha", 25.0e9, 250.8e9, 0.42e12, "57.5", "DSV2_T9_LargeMoE"),
        ("Large MoE w/ MLA (420B)", "MLA_MoE", "moe_mla", 21.5e9, 247.4e9, 0.42e12, "59.0", "DSV2_T9_LargeMoE"),
    ]:
        add("DeepSeekAI2024_V2", "2405.04434", p, 32, "p.32 Table 9", 2024, "2024-05-07",
            "Language", "DeepSeekV2_MLA_vs_MHA_MMLU", nm, fam, "MoE_MLA", mtag,
            pt, pa, toks, 6.0 * pa * toks, "chinchilla_6n_act_d_exact",
            "mmlu_pct", float(mmlu_s), mmlu_s, "higher", "A", grp, "identical tokens; KV cache -86%/-96%")
    for nm, fam, pa, pt, bpb_s in [
        ("DeepSeek 67B Dense", "Transformer_PP", 67e9, 67e9, "0.642"),
        ("DeepSeek-V2 236B-A21B", "MLA_MoE", 21e9, 236e9, "0.606"),
    ]:
        toks = 2e12 if "67B" in nm else 8.1e12
        add("DeepSeekAI2024_V2", "2405.04434", p, 15, "p.15 Table 2", 2024, "2024-05-07",
            "Language", "DeepSeekV2_PileTest_BPB", nm, fam, "MoE_MLA" if "V2" in nm else "LLM",
            "mla_deepseek_moe" if "V2" in nm else "dense",
            pt, pa, toks, 6.0 * pa * toks, "chinchilla_6n_act_d_reported",
            "pile_bpb", float(bpb_s), bpb_s, "lower", "B", "DSV2_T2_Main", "same internal eval; 42.5% train cost save/T")

    # 14. xLSTM (arXiv:2405.04517) — Table 1 (p9, 15B), Table 2 (p10), Table 3 (p12, 300B!)
    p = "Empirical-Atlas/sources/2405.04517.pdf"
    for nm, fam, par_m, ppl_s in [
        ("GPT-3 (356M, 15B)", "Transformer", 356e6, "14.26"),
        ("Llama (407M, 15B)", "Transformer_PP", 407e6, "14.25"),
        ("H3 (420M, 15B)", "Mamba_SSM", 420e6, "18.23"),
        ("Mamba (423M, 15B)", "Mamba_SSM", 423e6, "13.70"),
        ("Hyena (435M, 15B)", "CNN_Seq", 435e6, "17.59"),
        ("RWKV-4 (430M, 15B)", "RWKV", 430e6, "15.62"),
        ("RWKV-5 (456M, 15B)", "RWKV", 456e6, "14.25"),
        ("RWKV-6 (442M, 15B)", "RWKV", 442e6, "15.03"),
        ("RetNet (431M, 15B)", "RetNet", 431e6, "16.23"),
        ("GLA (412M, 15B)", "GLA", 412e6, "16.15"),
        ("HGRN2 (411M, 15B)", "GLA", 411e6, "14.32"),
        ("xLSTM[1:0] (409M, 15B)", "xLSTM", 409e6, "13.43"),
        ("xLSTM[7:1] (408M, 15B)", "xLSTM", 408e6, "13.48"),
    ]:
        add("Beck2024_xLSTM", "2405.04517", p, 9, "p.9 Table 1", 2024, "2024-05-07",
            "Language", "SlimPajama_15B_xLSTM_PPL", nm, fam, "Linear_RNN_Compare", "controlled_15B_sp",
            par_m, par_m, 15e9, 6.0 * par_m * 15e9, "chinchilla_6nd_15B_exact",
            "val_ppl", float(ppl_s), ppl_s, "lower", "A", "xLSTM_T1_15B", "identical SlimPajama 15B setup")
    for nm, fam, par_m, ppl_s in [
        ("Vanilla Multi-Layer LSTM", "LSTM_Seq2Seq", 607.8e6, "2417.86"),
        ("LSTM + ResNet Backbone", "LSTM_Seq2Seq", 506.1e6, "35.46"),
        ("LSTM + Up-Proj Backbone", "LSTM_Seq2Seq", 505.9e6, "26.01"),
        ("xLSTM[0:1] + Exp Gating", "xLSTM", 427.3e6, "17.70"),
        ("xLSTM[7:1] + Matrix Memory", "xLSTM", 408.4e6, "13.48"),
    ]:
        add("Beck2024_xLSTM", "2405.04517", p, 10, "p.10 Table 2", 2024, "2024-05-07",
            "Language", "SlimPajama_15B_LSTM_to_xLSTM", nm, fam, "RNN_Evolution", "step_ablation",
            par_m, par_m, 15e9, 6.0 * par_m * 15e9, "chinchilla_6nd_15B_exact",
            "val_ppl", float(ppl_s), ppl_s, "lower", "A", "xLSTM_T2_Ablation", "step-by-step LSTM->xLSTM")
    xlstm_t3 = [
        ("RWKV-4", "RWKV", 169.4e6, "16.66"), ("Llama", "Transformer_PP", 162.2e6, "15.89"),
        ("Mamba", "Mamba_SSM", 167.8e6, "15.08"), ("xLSTM[1:0]", "xLSTM", 163.8e6, "14.63"), ("xLSTM[7:1]", "xLSTM", 163.7e6, "14.60"),
        ("RWKV-4", "RWKV", 430.5e6, "12.62"), ("Llama", "Transformer_PP", 406.6e6, "12.19"),
        ("Mamba", "Mamba_SSM", 423.1e6, "11.64"), ("xLSTM[1:0]", "xLSTM", 409.3e6, "11.31"), ("xLSTM[7:1]", "xLSTM", 408.4e6, "11.37"),
        ("RWKV-4", "RWKV", 891.0e6, "10.55"), ("Llama", "Transformer_PP", 834.1e6, "10.60"),
        ("Mamba", "Mamba_SSM", 870.5e6, "10.24"), ("xLSTM[1:0]", "xLSTM", 840.4e6, "9.86"), ("xLSTM[7:1]", "xLSTM", 839.7e6, "9.91"),
        ("RWKV-4", "RWKV", 1515.2e6, "9.83"), ("Llama", "Transformer_PP", 1420.4e6, "9.44"),
        ("Mamba", "Mamba_SSM", 1475.3e6, "9.14"), ("xLSTM[1:0]", "xLSTM", 1422.6e6, "8.89"), ("xLSTM[7:1]", "xLSTM", 1420.1e6, "9.00"),
    ]
    for nm, fam, par_m, ppl_s in xlstm_t3:
        add("Beck2024_xLSTM", "2405.04517", p, 12, "p.12 Table 3", 2024, "2024-05-07",
            "Language", "SlimPajama_300B_xLSTM_PPL", f"{nm} ({int(par_m/1e6)}M)", fam, "Linear_RNN_Compare",
            "controlled_300B_sp", par_m, par_m, 300e9, 6.0 * par_m * 300e9, "chinchilla_6nd_300B_exact",
            "val_ppl", float(ppl_s), ppl_s, "lower", "A", "xLSTM_T3_300B", "identical SlimPajama 300B protocol")

    # 15. Zamba 7B (arXiv:2405.16712) — Table III (p6)
    p = "Structure-Test/sources/2405.16712.pdf"
    for nm, fam, par, toks, mmlu_s in [
        ("Pythia 6.9B", "Transformer", 6.9e9, 0.3e12, "26.51"),
        ("Llama 1 7B", "Transformer_PP", 7e9, 1.0e12, "34.88"),
        ("Llama 2 7B", "Transformer_PP", 7e9, 2.0e12, "45.88"),
        ("Zamba 7B (Phase 1)", "Hybrid_Mamba_TF", 7e9, 0.95e12, "50.82"),
        ("Zamba 7B (Annealed)", "Hybrid_Mamba_TF", 7e9, 1.0e12, "57.72"),
    ]:
        add("Glorioso2024_Zamba", "2405.16712", p, 6, "p.6 Table III", 2024, "2024-05-26",
            "Language", "Zamba_T3_MMLU_5shot", nm, fam, "Hybrid_SSM_TF", "shared_gsa_mamba",
            par, par, toks, 6.0 * par * toks, "chinchilla_6nd_reported_tok",
            "mmlu_pct", float(mmlu_s), mmlu_s, "higher", "C" if "Llama" in nm or "Pythia" in nm else "B",
            "Zamba_T3", "different corpora across baselines; Grade B/C")

    # 16. NVIDIA Mamba-2-Hybrid 8B (arXiv:2406.07887) — Tables 2, 3 (p6) & Table 7 (p11)
    p = "Structure-Test/sources/2406.07887.pdf"
    for nm, fam, mtag, par, avg_s, mmlu5_s in [
        ("Transformer 8B (1.1T)", "Transformer_PP", "dense_rope", 8.53e9, "60.56", "46.28"),
        ("Mamba 8B (1.1T)", "Mamba_SSM", "pure_mamba", 8.15e9, "56.71", "28.00"),
        ("Mamba-2 8B (1.1T)", "Mamba2_SSD", "pure_mamba2", 8.24e9, "57.28", "29.19"),
    ]:
        add("Waleffe2024_Mamba2Hybrid", "2406.07887", p, 6, "p.6 Table 2", 2024, "2024-06-12",
            "Language", "NVIDIA_8B_1.1T_6Task_Avg", nm, fam, "SSM_vs_TF", mtag,
            par, par, 1.1e12, 6.0 * par * 1.1e12, "chinchilla_6nd_1.1T_exact",
            "avg_acc_pct", float(avg_s), avg_s, "higher", "A", "NV8B_T2_1.1T", f"MMLU5={mmlu5_s}%")
    for nm, fam, mtag, par, avg_s, mmlu5_s in [
        ("Transformer 8B (3.5T)", "Transformer_PP", "dense_rope", 8.53e9, "62.35", "50.07"),
        ("Mamba-2 8B (3.5T)", "Mamba2_SSD", "pure_mamba2", 8.24e9, "64.16", "48.7"),
    ]:
        add("Waleffe2024_Mamba2Hybrid", "2406.07887", p, 6, "p.6 Table 3", 2024, "2024-06-12",
            "Language", "NVIDIA_8B_3.5T_6Task_Avg", nm, fam, "SSM_vs_TF", mtag,
            par, par, 3.5e12, 6.0 * par * 3.5e12, "chinchilla_6nd_3.5T_exact",
            "avg_acc_pct", float(avg_s), avg_s, "higher", "A", "NV8B_T3_3.5T", f"MMLU5={mmlu5_s}%")
    for nm, fam, mtag, par, avg_s, mmlu5_s in [
        ("Transformer 8B (3.5T, 12-task)", "Transformer_PP", "dense_rope", 8.53e9, "53.17", "50.07"),
        ("Mamba-2 8B (3.5T, 12-task)", "Mamba2_SSD", "pure_mamba2", 8.24e9, "54.69", "48.7"),
        ("Mamba-2-Hybrid 8B (3.5T, 12-task)", "Hybrid_Mamba_TF", "mamba2_7pct_attn", 8.66e9, "55.82", "53.60"),
    ]:
        add("Waleffe2024_Mamba2Hybrid", "2406.07887", p, 11, "p.11 Table 7", 2024, "2024-06-12",
            "Language", "NVIDIA_8B_3.5T_12Task_Avg", nm, fam, "Hybrid_SSM_TF", mtag,
            par, par, 3.5e12, 6.0 * par * 3.5e12, "chinchilla_6nd_3.5T_exact",
            "avg_acc_pct", float(avg_s), avg_s, "higher", "A", "NV8B_T7_12Task", f"MMLU5={mmlu5_s}% (4 attn / 24 M2 / 28 MLP)")

    # 17. TTT (arXiv:2407.04620) — Table 1 (p11, 125M 2.5B tok step-by-step ablation)
    p = "Empirical-Atlas/sources/2407.04620.pdf"
    fl_ttt = 6.0 * 125e6 * 2.5e9
    for nm, fam, mtag, ppl_s in [
        ("Linear attention", "GLA", "lin_attn", "15.91"),
        ("Linear attn improved", "GLA", "lin_attn_imp", "15.23"),
        ("+ learnable W0", "DeltaNet_TTT", "ttt_w0", "15.27"),
        ("+ LN and residual in f", "DeltaNet_TTT", "ttt_ln_res", "14.05"),
        ("+ mini-batch TTT (b=16)", "DeltaNet_TTT", "ttt_minibatch16", "12.35"),
        ("+ learnable eta", "DeltaNet_TTT", "ttt_learn_lr", "11.99"),
        ("+ Mamba backbone (TTT-Linear)", "DeltaNet_TTT", "ttt_mamba_bb", "11.09"),
    ]:
        add("Sun2024_TTT", "2407.04620", p, 11, "p.11 Table 1", 2024, "2024-07-05",
            "Language", "TTT_125M_Pile_Ablation_PPL", nm, fam, "FastWeight_TTT", mtag,
            125e6, 125e6, 2.5e9, fl_ttt, "chinchilla_6nd_table3_2.5B",
            "val_ppl", float(ppl_s), ppl_s, "lower", "A", "TTT_T1_125M", "125M, 2.5B tokens per Table 3")

    # 18. minGRU / minLSTM (arXiv:2410.01201) — Table 4 (p24) & Table 6 (p25)
    p = "Structure-Test/sources/2410.01201.pdf"
    for nm, fam, avg_s in [
        ("Llama (Chomsky+LRA)", "Transformer_PP", "0.48"),
        ("RWKV-4 (Chomsky+LRA)", "RWKV", "0.51"),
        ("Mamba (Chomsky+LRA)", "Mamba_SSM", "0.64"),
        ("xLSTM (Chomsky+LRA)", "xLSTM", "0.71"),
        ("minLSTM (Chomsky+LRA)", "Linear_RNN_Min", "0.73"),
    ]:
        add("Feng2024_MinRNN", "2410.01201", p, 24, "p.24 Table 4", 2024, "2024-10-02",
            "Synthetic_Seq", "MinRNN_LRA_Chomsky_Avg", nm, fam, "Minimal_RNN", "parallel_scan_rnn",
            None, None, None, None, "missing_exact_flops_iso_setup",
            "avg_acc", float(avg_s), avg_s, "higher", "D", "MinRNN_T4", "baselines cited from xLSTM paper")
    for nm, acc_s in [
        ("minLSTM (ListOps)", "0.46"), ("minLSTM + Conv", "0.45"),
        ("minLSTM + MLP", "0.52"), ("minLSTM + Conv + MLP", "0.59"),
    ]:
        add("Feng2024_MinRNN", "2410.01201", p, 25, "p.25 Table 6", 2024, "2024-10-02",
            "Synthetic_Seq", "ListOps_minLSTM_Ablation", nm, "Linear_RNN_Min", "Minimal_RNN", "arch_ablation",
            None, None, None, None, "missing_exact_flops",
            "acc", float(acc_s), acc_s, "higher", "D", "MinRNN_T6", "3-seed mean ListOps accuracy")

    # 19. Gated DeltaNet (arXiv:2412.06464) — Table 3 (p7, identical 1.3B 100B FineWeb-Edu!)
    p = "Empirical-Atlas/sources/2412.06464.pdf"
    fl_gdn = 6.0 * 1.3e9 * 100e9
    for nm, fam, mtag, wt_s, avg_s in [
        ("Mamba2 1.3B", "Mamba2_SSD", "mamba2", "16.56", "54.89"),
        ("DeltaNet 1.3B", "DeltaNet_TTT", "deltanet", "17.71", "52.14"),
        ("Gated DeltaNet 1.3B", "Gated_DeltaNet", "gated_deltanet", "16.42", "55.32"),
        ("Transformer++ 1.3B", "Transformer_PP", "transformer_pp", "18.53", "52.25"),
        ("Samba 1.3B (Mamba+SWA)", "Hybrid_Mamba_TF", "mamba_swa_hybrid", "16.13", "54.00"),
        ("Gated DeltaNet-H1 1.3B", "Gated_DeltaNet", "gdn_swa_hybrid", "16.07", "56.40"),
        ("Gated DeltaNet-H2 1.3B", "Gated_DeltaNet", "gdn_m2_swa_hybrid", "15.91", "56.18"),
    ]:
        add("Yang2024_GatedDeltaNet", "2412.06464", p, 7, "p.7 Table 3", 2024, "2024-12-09",
            "Language", "FineWebEdu_100B_1.3B_WikiText_PPL", nm, fam, "Gated_DeltaNet", mtag,
            1.3e9, 1.3e9, 100e9, fl_gdn, "chinchilla_6nd_100B_exact",
            "wikitext_ppl", float(wt_s), wt_s, "lower", "A", "GDN_T3_1.3B", f"8-task avg={avg_s}% (identical FineWeb-Edu 100B)")

    # 20. Nemotron-H (arXiv:2504.03624) — Table 4 (p12) & Table 9 (p21)
    p = "Empirical-Atlas/sources/2504.03624.pdf"
    for nm, fam, par, mmlu_s in [
        ("Nemotron-T-8B-Exp-Base", "Transformer_PP", 8e9, "70.3"),
        ("Nemotron-H-8B-Exp-Base", "Hybrid_Mamba_TF", 8e9, "69.9"),
    ]:
        add("NVIDIA2025_NemotronH", "2504.03624", p, 21, "p.21 Table 9", 2025, "2025-04-04",
            "Language", "NemotronH_8B_Controlled_MMLU", nm, fam, "Hybrid_SSM_TF", "iso_data_8B",
            par, par, None, None, "missing_exp_token_count",
            "mmlu_pct", float(mmlu_s), mmlu_s, "higher", "B", "NemotronH_T9_8B", "identical pretraining data")
    for nm, fam, par, mmlu_s in [
        ("Nemotron-H 56B-Base", "Hybrid_Mamba_TF", 56e9, "84.2"),
        ("Nemotron-H 47B-Base (pruned)", "Hybrid_Mamba_TF", 47e9, "83.6"),
        ("Qwen-2.5 72B-Base", "Transformer_PP", 72e9, "86.1"),
        ("Llama-3.1 70B-Base", "Transformer_PP", 70e9, "78.8"),
        ("DeepSeek-V3 671B-Base", "MLA_MoE", 671e9, "87.1"),
        ("Llama-3.1 405B-Base", "Transformer_PP", 405e9, "84.4"),
    ]:
        add("NVIDIA2025_NemotronH", "2504.03624", p, 12, "p.12 Table 4", 2025, "2025-04-04",
            "Language", "NemotronH_56B_MMLU_Compare", nm, fam, "Frontier_LLM", "external_compare",
            par, 37e9 if "V3" in nm else par, None, None, "missing_uniform_flops",
            "mmlu_pct", float(mmlu_s), mmlu_s, "higher", "C", "NemotronH_T4", "cross-corpus comparison")

    # 21. Small LM Architectural Trade-offs (arXiv:2512.20877) — Tables 1, 2, 3 (exact FLOPs!)
    p = "Structure-Test/sources/2512.20877.pdf"
    for nm, fam, par, fl, nll_s, pg, tbl, bm, grp in [
        ("Linear (TinyShake)", "Linear", 1_073_345, 4.1e13, "3.05", 4, "p.4 Table 1", "TinyShake_Char_NLL", "SLM25_T1"),
        ("MLP (TinyShake)", "MLP", 4_285_377, 1.6e14, "2.32", 4, "p.4 Table 1", "TinyShake_Char_NLL", "SLM25_T1"),
        ("Self-Attn (TinyShake)", "Transformer", 231_617, 1.2e13, "2.13", 4, "p.4 Table 1", "TinyShake_Char_NLL", "SLM25_T1"),
        ("Transformer (TinyShake)", "Transformer", 430_785, 2.2e13, "2.01", 4, "p.4 Table 1", "TinyShake_Char_NLL", "SLM25_T1"),
        ("Transformer PTB word", "Transformer", 2_975_631, 2.44e14, "6.19", 7, "p.7 Table 2", "PTB_Word_NLL_SLM", "SLM25_T2"),
        ("Transformer WT2 word", "Transformer", 8_958_077, 7.33e14, "6.89", 7, "p.7 Table 2", "WT2_Word_NLL_SLM", "SLM25_T2"),
        ("TF Learned Pos-Emb", "Transformer", 430_785, 2.21e13, "1.9738", 10, "p.10 Table 3", "TinyShake_RoPE_vs_Learned", "SLM25_T3"),
        ("TF RoPE Pos-Emb", "Transformer", 414_401, 2.12e13, "2.0096", 10, "p.10 Table 3", "TinyShake_RoPE_vs_Learned", "SLM25_T3"),
    ]:
        add("Bhatti2025_SmallLM", "2512.20877", p, pg, tbl, 2025, "2025-12-24",
            "Language", bm, nm, fam, "Small_LM", "controlled_small_lm",
            par, par, None, fl, "reported_approx_2NDe_paper",
            "test_nll", float(nll_s), nll_s, "lower", "B", grp, "paper uses 2*N*tokens*epochs")

    # =========================================================================
    # 2014-2023 LANDMARK & CONTROLLED ABLATIONS (8 papers)
    # =========================================================================

    # 22. EfficientNet (arXiv:1905.11946) — Table 2 (p6, ImageNet 1.28M * 350ep approx)
    p = "Empirical-Atlas/sources/1905.11946.pdf"
    n_in = 1_281_167
    for nm, fam, par, fwd_b, top1_s in [
        ("EfficientNet-B0", "CNN_EfficientNet", 5.3e6, 0.39e9, "77.1%"),
        ("ResNet-50 (EffNet T2)", "ResNet", 26e6, 4.1e9, "76.0%"),
        ("DenseNet-169 (EffNet T2)", "ResNet", 14e6, 3.5e9, "76.2%"),
        ("EfficientNet-B1", "CNN_EfficientNet", 7.8e6, 0.70e9, "79.1%"),
        ("ResNet-152 (EffNet T2)", "ResNet", 60e6, 11e9, "77.8%"),
        ("Inception-v3 (EffNet T2)", "CNN_Inception", 24e6, 5.7e9, "78.8%"),
        ("EfficientNet-B2", "CNN_EfficientNet", 9.2e6, 1.0e9, "80.1%"),
        ("EfficientNet-B3", "CNN_EfficientNet", 12e6, 1.8e9, "81.6%"),
        ("EfficientNet-B4", "CNN_EfficientNet", 19e6, 4.2e9, "82.9%"),
        ("NASNet-A (EffNet T2)", "CNN_NAS", 89e6, 24e9, "82.7%"),
        ("AmoebaNet-A (EffNet T2)", "CNN_NAS", 87e6, 23e9, "82.8%"),
        ("EfficientNet-B5", "CNN_EfficientNet", 30e6, 9.9e9, "83.6%"),
        ("EfficientNet-B6", "CNN_EfficientNet", 43e6, 19e9, "84.0%"),
        ("EfficientNet-B7", "CNN_EfficientNet", 66e6, 37e9, "84.3%"),
    ]:
        # Forward MACs * 6 * N_in * epochs (EffNet 350ep, classics 90-100ep; keep B grade!)
        ep = 350 if "EfficientNet" in nm else 100
        add("TanLe2019_EfficientNet", "1905.11946", p, 6, "p.6 Table 2", 2019, "2019-05-28",
            "Vision", "ImageNet1K_EffNet_T2", nm, fam, "CNN_Scaling", "compound_scaling",
            par, par, n_in * ep, 6.0 * fwd_b * n_in * ep, "table2_mac_x6_est_epochs",
            "top1_pct", float(top1_s.rstrip("%")), top1_s, "higher", "B", "EffNet_T2", f"assumed {ep} ep")

    # 23. GLU Variants / SwiGLU (arXiv:2002.05202) — Table 1 (p2, EXACT iso-FLOP T5-Base!)
    p = "Empirical-Atlas/sources/2002.05202.pdf"
    fl_t5 = 6.0 * 220e6 * 524_288 * 128 * 626  # ~5.5e19 FLOPs (512 in + 114 out)
    for nm, mtag, l65_s, l524_s in [
        ("T5-Base FFN-ReLU", "relu", "1.997", "1.677"),
        ("T5-Base FFN-GELU", "gelu", "1.983", "1.679"),
        ("T5-Base FFN-Swish", "swish", "1.994", "1.683"),
        ("T5-Base FFN-GLU", "glu", "1.982", "1.663"),
        ("T5-Base FFN-Bilinear", "bilinear", "1.960", "1.648"),
        ("T5-Base FFN-GEGLU", "geglu", "1.942", "1.633"),
        ("T5-Base FFN-SwiGLU", "swiglu", "1.944", "1.636"),
        ("T5-Base FFN-ReGLU", "reglu", "1.953", "1.645"),
    ]:
        add("Shazeer2020_GLU", "2002.05202", p, 2, "p.2 Table 1 (524k)", 2020, "2020-02-12",
            "Language", "C4_T5Base_GLU_LogPPL", nm, "Transformer_PP" if "GLU" in nm else "Transformer",
            "Transformer_FFN", mtag, 220e6, 220e6, 524_288 * 128 * 626, fl_t5, "iso_params_flops_t5base_524k",
            "log_ppl", float(l524_s), l524_s, "lower", "A", "GLU_T1_524k", f"65k={l65_s}; dff scaled 2/3 for iso-FLOP")

    # 24. FNet (arXiv:2105.03824) — Tables 2 & 3 (p6, exact GFLOPs/example!)
    p = "Empirical-Atlas/sources/2105.03824.pdf"
    for nm, fam, mtag, par, gf_ex, glue_s in [
        ("BERT-Base", "Transformer", "full_attn", 112e6, 98.0, "83.3"),
        ("Linear-Base", "Vision_MLP_Mixer", "dense_linear_mix", 94e6, 71.0, "77.0"),
        ("FNet-Base (FFT)", "Fourier_FNet", "fft_token_mix", 83e6, 62.0, "76.7"),
        ("Random-Base", "Fourier_FNet", "random_static_mix", 83e6, 71.0, "56.6"),
        ("FF-only-Base", "MLP", "no_token_mix", 83e6, 59.0, "49.3"),
        ("FNet-Hybrid-Base (+2 Attn)", "Fourier_FNet", "fft_plus_2attn", 88e6, 68.0, "80.6"),
        ("BERT-Large", "Transformer", "full_attn", 339e6, 337.0, "84.7"),
        ("FNet-Large (FFT)", "Fourier_FNet", "fft_token_mix", 238e6, 217.0, "81.9"),
        ("FNet-Hybrid-Large (+2 Attn)", "Fourier_FNet", "fft_plus_2attn", 256e6, 227.0, "83.6"),
    ]:
        # Pretrain: 1M steps * 256 batch * 3 * fwd GFLOPs (relative exact ratio from Table 3)
        fl = 3.0 * gf_ex * 1e9 * 256.0
        add("LeeThorp2021_FNet", "2105.03824", p, 6, "p.6 Tables 2 & 3", 2021, "2021-05-08",
            "Language", "GLUE_FNet_vs_BERT", nm, fam, "Token_Mixer_Ablation", mtag,
            par, par, None, fl, "table3_gflops_per_ex_x3_x256_rel",
            "glue_avg", float(glue_s), glue_s, "higher", "B",
            "FNet_Base" if "Base" in nm else "FNet_Large", f"fwd={gf_ex} GFLOPs/example")

    # 25. gMLP (arXiv:2105.08050) — Table 2 (p4 ImageNet) & Table 3/4 (p6 BERT MLM)
    p = "Empirical-Atlas/sources/2105.08050.pdf"
    for nm, fam, par, madd_b, top1_s in [
        ("DeiT-Ti (ViT+reg)", "ViT", 5e6, 1.3, "72.2"),
        ("DeiT-S (ViT+reg)", "ViT", 22e6, 4.6, "79.8"),
        ("DeiT-B (ViT+reg)", "ViT", 86e6, 17.5, "81.8"),
        ("Mixer-B/16", "Vision_MLP_Mixer", 59e6, 12.7, "77.3"),
        ("ResMLP-36", "Vision_MLP_Mixer", 45e6, 8.9, "79.7"),
        ("gMLP-Ti", "gMLP", 6e6, 1.4, "72.3"),
        ("gMLP-S", "gMLP", 20e6, 4.5, "79.6"),
        ("gMLP-B", "gMLP", 73e6, 15.8, "81.6"),
    ]:
        add("Liu2021_gMLP", "2105.08050", p, 4, "p.4 Table 2", 2021, "2021-05-17",
            "Vision", "ImageNet1K_gMLP_vs_DeiT", nm, fam, "Static_Spatial_Gating", "imagenet_300ep",
            par, par, n_in * 300, 6.0 * madd_b * 1e9 * n_in * 300, "table2_madds_x6_300ep",
            "top1_pct", float(top1_s), top1_s, "higher", "B", "gMLP_IN1K", "no extra data")
    for nm, fam, par, ppl_s in [
        ("BERT-base (MLM)", "Transformer", 110e6, "4.37"),
        ("BERT-base + rel pos", "Transformer", 110e6, "4.26"),
        ("BERT-base + rel pos - attn", "gMLP", 96e6, "5.64"),
        ("MLP-Mixer (MLM)", "Vision_MLP_Mixer", 112e6, "5.34"),
        ("Linear gMLP (MLM)", "gMLP", 92e6, "5.14"),
        ("Additive gMLP (MLM)", "gMLP", 92e6, "4.97"),
        ("Mult gMLP (MLM)", "gMLP", 92e6, "4.53"),
        ("Mult Split gMLP SGU (MLM)", "gMLP", 102e6, "4.35"),
    ]:
        # 125k steps * 2048 batch * 128 len = 3.2768e10 tokens
        toks = 125_000 * 2048 * 128
        add("Liu2021_gMLP", "2105.08050", p, 6, "p.6 Table 3", 2021, "2021-05-17",
            "Language", "C4_MLM_gMLP_Ablation_PPL", nm, fam, "Static_Spatial_Gating", "sgu_ablation",
            par, par, toks, 6.0 * par * toks, "chinchilla_6nd_125kx2048x128",
            "mlm_ppl", float(ppl_s), ppl_s, "lower", "A", "gMLP_MLM_T3", "identical C4 MLM setup")

    # 26. MetaFormer Baselines (arXiv:2210.13452) — Table 3 (p6) & Table 5 (p7)
    p = "Structure-Test/sources/2210.13452.pdf"
    mf_t3 = [
        ("RSB-ResNet-18", "ResNet", 11.7e6, 1.8, "70.6"),
        ("IdentityFormer-S12", "MetaFormer_Conv", 11.9e6, 1.8, "74.6"),
        ("RandFormer-S12", "MetaFormer_Conv", 12.1e6, 1.9, "76.6"),
        ("PoolFormerV2-S12", "MetaFormer_Conv", 11.9e6, 1.8, "78.0"),
        ("RSB-ResNet-50", "ResNet", 25.6e6, 4.1, "79.8"),
        ("IdentityFormer-S36", "MetaFormer_Conv", 30.8e6, 5.0, "79.3"),
        ("RandFormer-S36", "MetaFormer_Conv", 31.5e6, 5.2, "79.5"),
        ("PoolFormerV2-S36", "MetaFormer_Conv", 30.8e6, 5.0, "81.6"),
        ("RSB-ResNet-152", "ResNet", 60.2e6, 11.6, "81.8"),
        ("IdentityFormer-M48", "MetaFormer_Conv", 73.3e6, 11.5, "80.4"),
        ("RandFormer-M48", "MetaFormer_Conv", 74.2e6, 11.9, "81.4"),
        ("PoolFormerV2-M48", "MetaFormer_Conv", 73.3e6, 11.5, "82.6"),
    ]
    for nm, fam, par, mac_g, top1_s in mf_t3:
        add("Yu2022_MetaFormer", "2210.13452", p, 6, "p.6 Table 3", 2022, "2022-10-24",
            "Vision", "ImageNet1K_MetaFormer_T3", nm, fam, "MetaFormer", "basic_token_mixer",
            par, par, n_in * 300, 6.0 * mac_g * 1e9 * n_in * 300, "table3_mac_x6_300ep",
            "top1_pct", float(top1_s), top1_s, "higher", "A", "MetaFormer_T3", "identical 300ep RSB/MetaFormer recipe")
    mf_t5 = [
        ("ConvNeXt-L (MF T5)", "ConvNeXt", 198e6, 34.4, "84.3"),
        ("ConvFormer-B36", "MetaFormer_Conv", 100e6, 22.6, "84.8"),
        ("MViTv2-L", "Vision_Transformer", 218e6, 42.1, "85.3"),
        ("CoAtNet-3", "Vision_Transformer", 168e6, 34.7, "84.5"),
        ("MaxViT-B", "Vision_Transformer", 120e6, 23.4, "85.0"),
        ("CAFormer-B36", "Vision_Transformer", 99e6, 23.2, "85.5"),
    ]
    for nm, fam, par, mac_g, top1_s in mf_t5:
        add("Yu2022_MetaFormer", "2210.13452", p, 7, "p.7 Table 5", 2022, "2022-10-24",
            "Vision", "ImageNet1K_MetaFormer_T5", nm, fam, "MetaFormer", "conv_attn_metaformer",
            par, par, n_in * 300, 6.0 * mac_g * 1e9 * n_in * 300, "table5_mac_x6_300ep",
            "top1_pct", float(top1_s), top1_s, "higher", "A", "MetaFormer_T5", "224x224, no ext data")

    # 27. RetNet (arXiv:2307.08621) — Table 3 (p8, 6.7B 100B tok) & Table 5/6 (p10)
    p = "Shared-Data/raw/antigravity/papers/2307.08621.pdf"
    for nm, fam, z0_s, s4_s in [
        ("Transformer 6.7B (100B)", "Transformer", "66.07", "66.44"),
        ("RetNet 6.7B (100B)", "RetNet", "69.51", "69.76"),
    ]:
        add("Sun2023_RetNet", "2307.08621", p, 8, "p.8 Table 3", 2023, "2023-07-17",
            "Language", "RetNet_6.7B_100B_7Task_Avg", nm, fam, "Linear_Retention", "retention_vs_attn",
            6.7e9, 6.7e9, 100e9, 6.0 * 6.7e9 * 100e9, "chinchilla_6nd_100B_exact",
            "avg_acc_pct", float(z0_s), z0_s, "higher", "A", "RetNet_T3_6.7B", f"4-shot={s4_s}%")
    for nm, fam, ppl_s in [
        ("RWKV (RetNet T5)", "RWKV", "30.92"),
        ("H3 (RetNet T5)", "Mamba_SSM", "29.97"),
        ("Hyena (RetNet T5)", "CNN_Seq", "32.08"),
        ("Linear Transformer (RetNet T5)", "GLA", "40.24"),
        ("RetNet (RetNet T5)", "RetNet", "26.05"),
    ]:
        add("Sun2023_RetNet", "2307.08621", p, 10, "p.10 Table 5", 2023, "2023-07-17",
            "Language", "RetNet_T5_InDomain_PPL", nm, fam, "Linear_Retention", "seq_mixer_compare",
            None, None, None, None, "missing_exact_flops_iso_setup",
            "ppl", float(ppl_s), ppl_s, "lower", "B", "RetNet_T5", "same in-domain corpus")
    for nm, ppl_s in [
        ("RetNet full (T6)", "26.05"), ("RetNet - swish gate", "27.84"),
        ("RetNet - GroupNorm", "27.54"), ("RetNet - gamma decay", "27.86"),
        ("RetNet - multi-scale decay", "27.02"), ("RetNet - reduce head dim", "27.68"),
    ]:
        add("Sun2023_RetNet", "2307.08621", p, 10, "p.10 Table 6", 2023, "2023-07-17",
            "Language", "RetNet_T6_Ablation_PPL", nm, "RetNet", "Linear_Retention", "ablation",
            None, None, None, None, "missing_exact_flops_iso_setup",
            "ppl", float(ppl_s), ppl_s, "lower", "B", "RetNet_T6", "iso-param ablation")

    # 28. Shazeer et al. (2017) Sparsely-Gated MoE (arXiv:1701.06538, moe.pdf) — Tables 1-3 (pp.7-8)
    p = "Training-History/raw/moe.pdf"
    n_lm1b = 768e6
    for nm, fam, pt, pa_ops, ppl10_s in [
        ("Jozefowicz2016 LSTM (LM1B)", "LSTM_Seq2Seq", 151e6, 151e6, "34.7"),
        ("Low-Budget MoE (LM1B)", "MoE_RNN", 4303e6, 8.9e6, "34.1"),
        ("Medium-Budget MoE (LM1B)", "MoE_RNN", 4313e6, 33.8e6, "31.3"),
        ("High-Budget MoE (LM1B)", "MoE_RNN", 4371e6, 142.7e6, "28.0"),
    ]:
        # ops/timestep * 2 (bwd+fwd ~3x? paper counts mul+add in forward as ops/timestep => 3 * ops * N_tok * 10ep)
        add("Shazeer2017_MoE", "1701.06538", p, 7, "p.7 Table 1", 2017, "2017-01-23",
            "Language", "LM1B_10ep_MoE_PPL", nm, fam, "MoE_RNN" if "MoE" in nm else "RNN_Gated",
            "sparsely_gated_moe", pt, pa_ops, n_lm1b * 10, 6.0 * pa_ops * n_lm1b * 10,
            "reported_ops_per_step_x6_10ep", "test_ppl", float(ppl10_s), ppl10_s, "lower", "A",
            "Shazeer2017_LM1B", "excluding emb & softmax per Table 1")
    for nm, fam, pt, ops_s, bleu_s, bm, pg in [
        ("MoE 2048E (WMT14 EN-DE)", "MoE_RNN", 8.7e9, 85e6, "26.03", "Shazeer2017_WMT14_ENDE", 8),
        ("GNMT (WMT14 EN-DE)", "LSTM_Seq2Seq", 278e6, 214e6, "24.91", "Shazeer2017_WMT14_ENDE", 8),
        ("MoE 2048E long (WMT14 EN-FR)", "MoE_RNN", 8.7e9, 85e6, "40.56", "Shazeer2017_WMT14_ENFR", 8),
        ("GNMT (WMT14 EN-FR)", "LSTM_Seq2Seq", 278e6, 214e6, "39.22", "Shazeer2017_WMT14_ENFR", 8),
    ]:
        add("Shazeer2017_MoE", "1701.06538", p, pg, "p.8 Tables 2-3", 2017, "2017-01-23",
            "Language", bm, nm, fam, "MoE_RNN" if "MoE" in nm else "RNN_Gated",
            "sparsely_gated_moe", pt, ops_s, None, None, "ops_per_step_reported_tok_unreported",
            "bleu", float(bleu_s), bleu_s, "higher", "B", bm, f"ops/timestep={ops_s/1e6:.0f}M")

    # 29. Zaremba et al. (2014) LSTM Regularization PTB (arXiv:1409.2329, ptb14.pdf) — Table 1 (p5)
    p = "Training-History/raw/ptb14.pdf"
    n_ptb = 929_000
    for nm, par, ep, ppl_s in [
        ("Non-reg LSTM 200 (PTB)", 2 * (4 * 200 * 400) + 200 * 10000, 13, "114.5"),
        ("Medium Reg LSTM 650 (PTB)", 2 * (4 * 650 * 1300) + 650 * 10000, 39, "82.7"),
        ("Large Reg LSTM 1500 (PTB)", 2 * (4 * 1500 * 3000) + 1500 * 10000, 55, "78.4"),
    ]:
        add("Zaremba2014_PTB_LSTM", "1409.2329", p, 5, "p.5 Table 1", 2014, "2014-09-08",
            "Language", "PTB_Word_PPL_Zaremba2014", nm, "LSTM_Seq2Seq", "RNN_Gated",
            "lstm_dropout_reg", par, par, n_ptb * ep, 6.0 * par * n_ptb * ep, "analytical_6nd_ptb_epochs",
            "test_ppl", float(ppl_s), ppl_s, "lower", "B", "PTB_Zaremba2014", f"epochs={ep}")

    # =========================================================================
    # MANDATORY VERBATIM PDF VERIFICATION GATE
    # =========================================================================
    failed = []
    verified_pages_adjusted = 0
    for idx, r in enumerate(rows):
        rel = r["pdf_rel"]
        if rel not in doc_cache:
            doc = fitz.open(ROOT / rel)
            doc_cache[rel] = [norm_for_match(pg.get_text("text")) for pg in doc]
            doc.close()
        pages_txt = doc_cache[rel]
        target = norm_for_match(r["metric_verbatim"])
        p0 = r["page_num"] - 1
        found_p = None
        for cand in [p0, p0 - 1, p0 + 1]:
            if 0 <= cand < len(pages_txt) and target in pages_txt[cand]:
                found_p = cand + 1
                break
        if found_p is None:
            failed.append((idx, r["source_paper"], rel, r["page_num"], r["model_name"], r["metric_verbatim"]))
        else:
            if found_p != r["page_num"]:
                verified_pages_adjusted += 1
                r["page_num"] = found_p

    if failed:
        print(f"[FATAL] {len(failed)} / {len(rows)} rows FAILED verbatim PDF verification!", file=sys.stderr)
        for item in failed[:25]:
            print("  FAIL:", item, file=sys.stderr)
        sys.exit(1)

    df = pd.DataFrame(rows)
    OUT_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    OUT_AUDIT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT_PARQUET, index=False)

    audit = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_rows": int(len(df)),
        "verbatim_passed": int(len(df)),
        "verbatim_pass_rate": 1.0,
        "pages_adjusted_plusminus1": int(verified_pages_adjusted),
        "unique_papers": int(df["source_paper"].nunique()),
        "unique_arxiv_ids": int(df["arxiv_id"].nunique()),
        "year_min": int(df["year"].min()),
        "year_max": int(df["year"].max()),
        "by_evidence_grade": df["evidence_grade"].value_counts().sort_index().to_dict(),
        "by_year": df["year"].value_counts().sort_index().to_dict(),
        "by_domain": df["domain"].value_counts().to_dict(),
        "by_paper": df.groupby("source_paper").size().sort_values(ascending=False).to_dict(),
        "output_parquet": str(OUT_PARQUET.relative_to(ROOT)),
    }
    OUT_AUDIT.write_text(json.dumps(audit, indent=2))
    print(f"[OK] VERBATIM GATE PASSED: {len(df)}/{len(df)} (100.0%) across {audit['unique_papers']} papers ({audit['year_min']}-{audit['year_max']})")
    print(f"     Evidence grades: {audit['by_evidence_grade']}")
    print(f"     Pages auto-aligned (+-1): {verified_pages_adjusted}")
    print(f"     Saved: {OUT_PARQUET}")
    print(f"     Saved: {OUT_AUDIT}")


if __name__ == "__main__":
    main()
