#!/usr/bin/env python3
"""Unit tests verifying zero leakage, determinism, bounds, and invariance of Phi(A)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import extract_arch_features as eaf


class TestArchFeatures(unittest.TestCase):
    def test_no_forbidden_feature_names(self):
        for level_name, cols in [
            ("L0", eaf.LEVEL0_COLS),
            ("L1", eaf.LEVEL1_COLS),
            ("L2", eaf.LEVEL2_COLS),
            ("L3", eaf.LEVEL3_COLS),
            ("L4", eaf.LEVEL4_COLS),
        ]:
            for c in cols:
                for bad in eaf.FORBIDDEN_SUBSTRINGS:
                    self.assertNotIn(bad, c.lower(), f"{level_name} feature {c} contains forbidden token {bad}")

    def test_level_monotonic_nesting(self):
        self.assertTrue(set(eaf.LEVEL0_COLS).issubset(eaf.LEVEL1_COLS))
        self.assertTrue(set(eaf.LEVEL1_COLS).issubset(eaf.LEVEL2_COLS))
        self.assertTrue(set(eaf.LEVEL2_COLS).issubset(eaf.LEVEL3_COLS))
        self.assertTrue(set(eaf.LEVEL3_COLS).issubset(eaf.LEVEL4_COLS))

    def test_nb201_cell_parser_invariants(self):
        all_skip = "|skip_connect~0|+|skip_connect~0|skip_connect~1|+|skip_connect~0|skip_connect~1|skip_connect~2|"
        all_conv = "|nor_conv_3x3~0|+|nor_conv_3x3~0|nor_conv_3x3~1|+|nor_conv_3x3~0|nor_conv_3x3~1|nor_conv_3x3~2|"
        all_zero = "|none~0|+|none~0|none~1|+|none~0|none~1|none~2|"
        ps = eaf.parse_nb201_cell(all_skip)
        pc = eaf.parse_nb201_cell(all_conv)
        pz = eaf.parse_nb201_cell(all_zero)
        self.assertEqual(ps["r_res"], 1.0)
        self.assertEqual(ps["l_eff_cell"], 0.0)
        self.assertEqual(pc["r_res"], 0.0)
        self.assertGreater(pc["l_eff_cell"], 1.5)
        self.assertGreater(pc["f_mix_cell"], 0.99)
        self.assertEqual(pz["n_active_edges"], 0.0)
        self.assertEqual(pz["n_paths"], 0.0)

    def test_determinism_and_label_invariance(self):
        p1 = eaf._classical_arch_profile("RandomForest_aliasA", 1000, 20, 4)
        p2 = eaf._classical_arch_profile("RandomForest_aliasB", 1000, 20, 4)
        self.assertEqual(p1, p2)
        s1 = eaf._seq_arch_spec("Mamba2-custom-label-1", 400e6, 4096)
        s2 = eaf._seq_arch_spec("Mamba2-custom-label-2", 400e6, 4096)
        self.assertEqual(s1, s2)

    def test_panel_schema_and_ranges(self):
        panel_path = eaf.OUT_PANEL
        if not panel_path.exists():
            self.skipTest("modeling_panel.parquet not yet generated")
        df = pd.read_parquet(panel_path)
        self.assertGreater(len(df), 100_000)
        for c in eaf.LEVEL2_COLS:
            vals = df[c].to_numpy(dtype=float)
            self.assertTrue(np.all(np.isfinite(vals)), f"Non-finite values found in {c}")
        self.assertTrue((df["kappa_adapt"].between(0.0, 1.0)).all())
        self.assertTrue((df["r_res"].between(0.0, 1.0)).all())
        self.assertTrue((df["f_mix"].between(0.0, 1.0)).all())


if __name__ == "__main__":
    unittest.main()
