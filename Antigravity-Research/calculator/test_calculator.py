#!/usr/bin/env python3
"""Unit tests for ICE Prediction Calculator v0.1."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ice_calculator as ic

EXAMPLES = Path(__file__).resolve().parent / "examples"


class TestICECalculator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not ic.DEFAULT_MODEL_PATH.exists():
            raise unittest.SkipTest("calculator_model_v0.1.json not built yet")
        cls.calc = ic.ICECalculator()

    def test_label_invariance(self):
        spec1 = json.loads((EXAMPLES / "transformer_760m.json").read_text())
        spec2 = dict(spec1, label="completely_renamed_mystery_arch_XYZ_2099")
        r1 = self.calc.predict(spec1, level="L4")
        r2 = self.calc.predict(spec2, level="L4")
        self.assertEqual(r1["predicted_error_rate"], r2["predicted_error_rate"])
        self.assertEqual(r1["pi90_error_rate"], r2["pi90_error_rate"])

    def test_all_examples_valid_and_bounded(self):
        files = sorted(EXAMPLES.glob("*.json"))
        self.assertGreaterEqual(len(files), 8)
        for fp in files:
            spec = json.loads(fp.read_text())
            for lvl in ("L0", "L2", "L4"):
                res = self.calc.predict(spec, level=lvl)
                self.assertGreater(res["predicted_error_rate"], 0.0)
                self.assertLess(res["predicted_error_rate"], 1.0)
                lo, hi = res["pi90_error_rate"]
                self.assertLessEqual(lo, res["predicted_error_rate"])
                self.assertLessEqual(res["predicted_error_rate"], hi)

    def test_ood_trigger_on_extreme_spec(self):
        extreme = {
            "label": "extreme_synthetic_arch",
            "modality": "Language",
            "d_mix": 1e6,
            "kappa_adapt": 1.0,
            "rho_share": 15.0,
            "depth_nominal": 5000,
            "l_eff": 5000,
            "width_nominal": 1e6,
            "params_total": 1e16,
            "params_active": 1e10,
            "state_capacity": 1e18,
            "context_length": 1e8,
            "r_res": 1.0,
            "chi_op": 6.0,
            "f_mix": 0.99,
            "compute_fwd_flops": 1e22,
            "compute_train_flops": 1e30,
            "train_samples": 1e16,
        }
        res = self.calc.predict(extreme, level="L4")
        self.assertEqual(res["applicability_domain"]["status"], "OUT_OF_DOMAIN_HIGH_RISK")
        self.assertGreater(len(res["risk_warnings"]), 1)


if __name__ == "__main__":
    unittest.main()
