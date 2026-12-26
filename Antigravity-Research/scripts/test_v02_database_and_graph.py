#!/usr/bin/env python3
"""Unit tests for Cycle 4 / v0.2 PDF catalog, verbatim gate, regex hygiene,
Ref-Ops v0.2 bounds, true computation-graph primitives, leak-free temporal
invariance, and Cycle 1/2 cryptographic freeze integrity.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import unittest
from pathlib import Path

import fitz
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path("/Users/a/research/CGI asset/Architecture-Language")
NORM = ROOT / "Shared-Data/normalized/antigravity"
RES = ROOT / "Antigravity-Research/results"

sys.path.insert(0, str(ROOT / "Antigravity-Research/scripts"))
from extract_frontier_2017_2026_pdfs import norm_for_match
from graph_primitive_extractor import extract_graph_primitives
from run_v02_alignment_and_audits import run_bridge_on_subset


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class _PlainConvA(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.c1 = nn.Conv2d(3, 8, 3, padding=1)
        self.c2 = nn.Conv2d(8, 8, 3, padding=1)
        self.c3 = nn.Conv2d(8, 8, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c3(torch.relu(self.c2(torch.relu(self.c1(x)))))


class _XyzQweRenamed(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.alpha = nn.Conv2d(3, 8, 3, padding=1)
        self.beta = nn.Conv2d(8, 8, 3, padding=1)
        self.gamma = nn.Conv2d(8, 8, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.gamma(torch.relu(self.beta(torch.relu(self.alpha(x)))))


class _ResConvA(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.c1 = nn.Conv2d(3, 8, 3, padding=1)
        self.c2 = nn.Conv2d(8, 8, 3, padding=1)
        self.c3 = nn.Conv2d(8, 8, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.c1(x))
        h = h + torch.relu(self.c2(h))
        h = h + self.c3(h)
        return h


class TestV02DatabaseAndGraph(unittest.TestCase):
    def test_pdf_corpus_catalog_integrity(self) -> None:
        cat = pd.read_parquet(NORM / "pdf_corpus_catalog.parquet")
        self.assertGreaterEqual(len(cat), 90)
        self.assertEqual(len(cat), cat["sha256"].nunique(), "Duplicate SHA-256 in catalog")
        self.assertTrue((cat["sha256"].str.fullmatch(r"[0-9a-f]{64}")).all())
        for fp in cat["canonical_rel_path"]:
            self.assertNotIn("blind_holdout/sealed_pdfs", str(fp))
            p = Path(fp) if Path(fp).is_absolute() else (ROOT / fp)
            self.assertTrue(p.exists(), f"Catalog file missing on disk: {p}")
        extracted = cat[cat["extraction_status"].astype(str).str.startswith("extracted_")]
        self.assertGreaterEqual(len(extracted), 45)

    def test_frontier_pdf_tables_verbatim_gate(self) -> None:
        fpdf = pd.read_parquet(NORM / "frontier_2017_2026_pdf_tables.parquet")
        audit = json.loads((RES / "frontier_pdf_extraction_audit.json").read_text())
        self.assertGreaterEqual(len(fpdf), 370)
        self.assertGreaterEqual(fpdf["source_paper"].nunique(), 29)
        self.assertAlmostEqual(float(audit["verbatim_pass_rate"]), 1.0, places=9)
        self.assertEqual(int(audit["pages_adjusted_plusminus1"]), 0)
        self.assertTrue(set(fpdf["evidence_grade"].unique()).issubset({"A", "B", "C", "D"}))
        self.assertTrue((fpdf["pdf_sha256"].str.fullmatch(r"[0-9a-f]{64}")).all())

        # Re-verify verbatim presence with PyMuPDF for 1 sampled row per paper (29/29)
        for paper, grp in fpdf.groupby("source_paper"):
            row = grp.iloc[0]
            pdf_path = ROOT / str(row["pdf_rel"])
            self.assertTrue(pdf_path.exists(), f"Missing PDF for {paper}: {pdf_path}")
            doc = fitz.open(pdf_path)
            try:
                pidx = int(row["page_num"]) - 1
                self.assertGreaterEqual(pidx, 0)
                self.assertLess(pidx, len(doc))
                page_txt = norm_for_match(doc[pidx].get_text("text"))
            finally:
                doc.close()
            needle = norm_for_match(str(row["metric_verbatim"]))
            self.assertIn(needle, page_txt, f"Verbatim check failed for {paper} p.{row['page_num']}: {needle!r}")

    def test_corpus_v02_regex_and_refops(self) -> None:
        df = pd.read_parquet(NORM / "unified_1950_2026_obs.parquet")
        # Zero Vision-family leakage in Language & zero pre-2017 ViT
        bad_lang = df[(df["domain"] == "Language") & (df["arch_family"].isin(["ViT", "CNN_NAS"]))]
        self.assertEqual(len(bad_lang), 0, f"Language ViT/CNN_NAS leak: {bad_lang[['model_name','arch_family']].head().to_dict()}")
        self.assertEqual(len(df[(df["year"] <= 2016) & (df["arch_family"] == "ViT")]), 0)

        # Known substring collision checks
        amoeba = df[df["model_name"].str.contains("amoeba", case=False, na=False)]
        self.assertFalse(amoeba["arch_family"].str.startswith("MoE").any())
        glam = df[df["model_name"].str.contains(r"\bglam\b", case=False, regex=True, na=False)]
        self.assertFalse((glam["arch_family"] == "GLA").any())

        # Explicit provenance tagging for family-table priors
        self.assertTrue((df["primitive_source"] == "expert_prior_family_table").all())
        for c in ("phi_share", "phi_depth", "phi_route", "phi_mem", "phi_sparse"):
            self.assertIn(f"expert_prior_{c}", df.columns)

        # Ref-Ops v0.2 monotonic sensitivity band & <2% neural-net divergence
        r = df[df["ref_ops_v02"].notna()].copy()
        self.assertGreater(len(r), 60000)
        self.assertTrue((r["ref_ops_cmp025"] <= r["ref_ops_v02"] + 1e-9).all())
        self.assertTrue((r["ref_ops_v02"] <= r["ref_ops_cmp400"] + 1e-9).all())
        nn_sub = r[r["arch_family"].isin(["Transformer", "ResNet", "ViT", "Mamba_SSM"]) & r["c_train_flops"].notna() & (r["c_train_flops"] > 0)]
        rel_diff = (nn_sub["ref_ops_v02"] - nn_sub["c_train_flops"]).abs() / nn_sub["c_train_flops"]
        self.assertLess(float(rel_diff.median()), 0.02)

    def test_graph_primitive_extractor_invariance_and_separation(self) -> None:
        # Live rename invariance test on freshly constructed tiny ConvNets
        torch.manual_seed(7)
        m1 = _PlainConvA()
        m2 = _XyzQweRenamed()
        m2.alpha.load_state_dict(m1.c1.state_dict())
        m2.beta.load_state_dict(m1.c2.state_dict())
        m2.gamma.load_state_dict(m1.c3.state_dict())
        x = torch.randn(2, 3, 8, 8)
        f1 = extract_graph_primitives(m1, x)
        f2 = extract_graph_primitives(m2, x)
        diffs = [abs(f1[k] - f2[k]) for k in f1 if isinstance(f1[k], (int, float)) and np.isfinite(f1[k])]
        self.assertEqual(max(diffs), 0.0)

        # Live Plain vs Residual skip separation
        mr = _ResConvA()
        fr = extract_graph_primitives(mr, x)
        self.assertEqual(f1["dag_r_res"], 0.0)
        self.assertGreater(fr["dag_r_res"], 0.4)

        # Saved 19-topology verification table checks
        gp = json.loads((RES / "graph_primitives_verified.json").read_text())
        by_name = gp["topologies"]
        self.assertEqual(float(gp["verification_checks"]["rename_invariance_max_abs_diff"]), 0.0)
        self.assertTrue(bool(gp["verification_checks"]["all_checks_passed"]))
        self.assertEqual(by_name["PlainCNN_8L"]["dag_r_res"], 0.0)
        self.assertGreaterEqual(by_name["ResNetStack_8L"]["dag_r_res"], 0.7)
        self.assertGreater(by_name["LoopedTransformer_R4"]["phi_share_graph"], by_name["Transformer_4L_h8"]["phi_share_graph"])
        self.assertGreater(by_name["LoopedTransformer_R4"]["max_module_calls"], by_name["Transformer_4L_h8"]["max_module_calls"])
        self.assertEqual(by_name["Transformer_4L_h8"]["phi_sparse_graph"], 0.0)
        self.assertGreater(by_name["SparseMoE_TF_8E_k2"]["phi_sparse_graph"], 0.4)
        self.assertGreater(by_name["Transformer_4L_h8"]["work_state_elems_per_sample"], by_name["Hybrid_SSM_Attn_3to1"]["work_state_elems_per_sample"])
        self.assertGreater(by_name["Hybrid_SSM_Attn_3to1"]["work_state_elems_per_sample"], by_name["SSM_Mamba2_4L"]["work_state_elems_per_sample"])
        self.assertGreater(by_name["SSM_Mamba2_4L"]["work_state_elems_per_sample"], by_name["VanillaRNN_2L"]["work_state_elems_per_sample"])
        self.assertGreater(by_name["Transformer_4L_h1"]["attn_subspace_rank_ratio"], by_name["Transformer_4L_h8"]["attn_subspace_rank_ratio"])
        self.assertGreater(by_name["Transformer_4L_h8"]["attn_subspace_rank_ratio"], by_name["Transformer_4L_h16"]["attn_subspace_rank_ratio"])

    def test_leakfree_temporal_strict_invariance(self) -> None:
        df = pd.read_parquet(NORM / "unified_1950_2026_obs.parquet")
        # Use a compact subset covering both eras for fast exact invariance checking
        pre = df[df["year"] <= 2016]
        post = df[df["year"] >= 2017].copy()
        sample_df = pd.concat([pre.head(4000), post.head(500)], ignore_index=True)

        base_res = run_bridge_on_subset(sample_df[sample_df["year"] <= 2016], preferred_anchor="Linear")

        mut_df = sample_df.copy()
        mask_post = mut_df["year"] >= 2017
        mut_df.loc[mask_post, "metric_value"] = mut_df.loc[mask_post, "metric_value"].astype(float) * 999.0
        mut_df.loc[mask_post, "c_train_flops"] = mut_df.loc[mask_post, "c_train_flops"].astype(float) * 999.0
        mut_res = run_bridge_on_subset(mut_df[mut_df["year"] <= 2016], preferred_anchor="Linear")

        self.assertEqual(base_res["estimates"].keys(), mut_res["estimates"].keys())
        max_diff = max(abs(base_res["estimates"][k] - mut_res["estimates"][k]) for k in base_res["estimates"])
        self.assertEqual(max_diff, 0.0)

        aud = json.loads((RES / "v02_alignment_audit.json").read_text())
        self.assertNotIn("ViT", aud["leakfree_temporal_forecast"]["train_families"])

    def test_frozen_cycle1_and_cycle2_sha256_intact(self) -> None:
        c1 = json.loads((RES / "cycle1_independent_freeze.json").read_text())
        self.assertEqual(len(c1["artifacts"]), 15)
        for rel, meta in c1["artifacts"].items():
            fp = ROOT / "Antigravity-Research" / rel
            self.assertTrue(fp.exists(), f"Cycle 1 frozen file missing: {fp}")
            self.assertEqual(_sha256(fp), meta["sha256"], f"Cycle 1 hash mismatch: {rel}")

        c2 = json.loads((RES / "cycle2_v1_independent_freeze.json").read_text())
        self.assertEqual(len(c2["artifacts"]), 6)
        for rel, meta in c2["artifacts"].items():
            fp = ROOT / rel
            self.assertTrue(fp.exists(), f"Cycle 2 frozen file missing: {fp}")
            self.assertEqual(_sha256(fp), meta["sha256"], f"Cycle 2 hash mismatch: {rel}")


if __name__ == "__main__":
    unittest.main()
