#!/usr/bin/env python3
"""Unit tests for ICE Prediction Calculator v1.0."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ice_calculator_v1 as ic1

EXAMPLES = Path(__file__).resolve().parent / "examples"


class TestICECalculatorV1(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not ic1.DEFAULT_MODEL_V1.exists():
            raise unittest.SkipTest("calculator_model_v1.0.json not built yet")
        cls.calc = ic1.ICECalculatorV1()

    def test_exact_physical_identity(self):
        for fn in ["transformer_760m.json", "resnet50.json", "gbdt.json", "gnn_graphgym.json"]:
            spec = json.loads((EXAMPLES / fn).read_text())
            r = self.calc.predict_anchored(spec, spec, ref_error_rate=0.40)
            self.assertAlmostEqual(r["predicted_rel_err_ratio"], 1.0, places=9)
            self.assertAlmostEqual(r["implied_local_meff_vs_ref"], 1.0, places=9)
            self.assertEqual(r["predicted_direction"], "EQUIVALENT")

    def test_label_invariance(self):
        t = json.loads((EXAMPLES / "mamba2_760m.json").read_text())
        r = json.loads((EXAMPLES / "transformer_760m.json").read_text())
        o1 = self.calc.predict_anchored(t, r)
        o2 = self.calc.predict_anchored(dict(t, label="XYZ_mystery"), dict(r, label="ABC_baseline"))
        self.assertEqual(o1["predicted_rel_err_ratio"], o2["predicted_rel_err_ratio"])
        self.assertEqual(o1["pi90_rel_err_ratio"], o2["pi90_rel_err_ratio"])

    def test_standalone_no_pooling_collapse(self):
        t = json.loads((EXAMPLES / "transformer_760m.json").read_text())
        r = self.calc.predict_standalone(t)
        # Should be near Language median (~0.5), NOT clipped to 0.995!
        self.assertLess(r["predicted_abs_error_if_ref_given"], 0.85)
        self.assertGreater(r["predicted_abs_error_if_ref_given"], 0.15)


if __name__ == "__main__":
    unittest.main()
