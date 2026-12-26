#!/usr/bin/env python3
"""Unit tests for Cycle 3 unified training-FLOP alignment, bridge solver & temporal isolation."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/Users/a/research/CGI asset/Architecture-Language")
sys.path.insert(0, str(ROOT / "Antigravity-Research/scripts"))

from build_aligned_historical_corpus import lcdb_analytical_train_flops
from run_unified_bridge_alignment import solve_wls_network, cycle_closure_audit
from analyze_computational_primitives import PRIM_COLS


class TestCycle3Alignment(unittest.TestCase):
    def test_analytical_train_flops_monotone_and_knn_excluded(self):
        # Lazy k-NN must return None (never distorted as 0 parametric FLOPs)
        val, meth = lcdb_analytical_train_flops("sklearn.neighbors.KNeighborsClassifier", 1000, 20, 2)
        self.assertIsNone(val)
        self.assertEqual(meth, "lazy_nonparametric_test_compute")

        # Parametric learners must be strictly positive & monotone in N and d
        learners = [
            "sklearn.linear_model.LogisticRegression",
            "sklearn.tree.DecisionTreeClassifier",
            "sklearn.ensemble.RandomForestClassifier",
            "sklearn.ensemble.GradientBoostingClassifier",
            "sklearn.neural_network.MLPClassifier",
        ]
        for lrn in learners:
            c_small, _ = lcdb_analytical_train_flops(lrn, 100, 10, 3)
            c_big_n, _ = lcdb_analytical_train_flops(lrn, 1000, 10, 3)
            c_big_d, _ = lcdb_analytical_train_flops(lrn, 100, 50, 3)
            self.assertGreater(c_small, 0.0)
            self.assertGreater(c_big_n, c_small, f"{lrn} not monotone in N")
            self.assertGreater(c_big_d, c_small, f"{lrn} not monotone in d")

    def test_bridge_solver_identity_antisymmetry_and_exact_recovery(self):
        # True values: A=0, B=1.2, C=2.7, D=-0.5
        truth = {"A": 0.0, "B": 1.2, "C": 2.7, "D": -0.5}
        edges = [
            {"f1": "B", "f2": "A", "delta_log10": truth["B"] - truth["A"], "var": 0.1},
            {"f1": "C", "f2": "B", "delta_log10": truth["C"] - truth["B"], "var": 0.1},
            {"f1": "C", "f2": "A", "delta_log10": truth["C"] - truth["A"], "var": 0.1},
            {"f1": "D", "f2": "B", "delta_log10": truth["D"] - truth["B"], "var": 0.1},
            {"f1": "A", "f2": "D", "delta_log10": truth["A"] - truth["D"], "var": 0.1},
        ]
        nodes, theta, se, _ = solve_wls_network(edges, anchor="A", tau2=0.0)
        est = dict(zip(nodes, theta))
        self.assertAlmostEqual(est["A"], 0.0, places=7)
        for k, v in truth.items():
            self.assertAlmostEqual(est[k], v, places=5)

        # Antisymmetry: reversing all edges flips sign identically
        rev_edges = [{"f1": e["f2"], "f2": e["f1"], "delta_log10": -e["delta_log10"], "var": e["var"]} for e in edges]
        rnodes, rtheta, _, _ = solve_wls_network(rev_edges, anchor="A", tau2=0.0)
        rest = dict(zip(rnodes, rtheta))
        for k, v in truth.items():
            self.assertAlmostEqual(rest[k], v, places=5)

        # Cycle closure on noiseless triangles must be identically 0.0
        cc = cycle_closure_audit(edges)
        self.assertGreaterEqual(cc["n_triangles"], 1)
        self.assertAlmostEqual(cc["median_abs_err_log10"], 0.0, places=7)

    def test_five_primitives_no_leakage_and_temporal_split_disjoint(self):
        forbidden = ("year", "name", "author", "model", "venue", "err", "loss", "acc", "ppl")
        self.assertEqual(len(PRIM_COLS), 5)
        for c in PRIM_COLS:
            for bad in forbidden:
                self.assertNotIn(bad, c.lower(), f"Leakage token '{bad}' in {c}")

        prim = json.loads((ROOT / "Antigravity-Research/results/cycle3_primitives_law.json").read_text())
        fc = pd.read_csv(ROOT / "Antigravity-Research/results/cycle3_temporal_forecast.csv")
        tr_fams = set(prim["temporal_pre2016_to_post2017"]["train_families"])
        te_fams = set(fc["arch_family"])
        self.assertEqual(len(tr_fams & te_fams), 0, "Train/test family leakage in temporal forecast!")
        self.assertTrue((fc["year_median"] >= 2017).all(), "Pre-2017 family leaked into post-2017 test set!")
        self.assertNotIn("Transformer", tr_fams)
        self.assertNotIn("Mamba_SSM", tr_fams)


if __name__ == "__main__":
    unittest.main()
