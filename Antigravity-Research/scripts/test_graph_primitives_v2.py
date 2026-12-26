#!/usr/bin/env python3
"""Unit tests for zero-lookup Structural Primitives v2 (`graph_primitive_extractor_v2.py`)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
EXP_DIR = HERE.parent / "experiments" / "server_8h_v02"
for _p in (str(HERE), str(EXP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from graph_primitive_extractor_v2 import extract_graph_primitives_v2
from models_v02 import build_model


class TestGraphPrimitivesV2(unittest.TestCase):
    def _rename_diff(self, m: torch.nn.Module, x: torch.Tensor, x_h: torch.Tensor | None = None) -> float:
        p1 = extract_graph_primitives_v2(m, x, x_horizon=x_h)
        orig_cls = m.__class__
        try:
            m.__class__ = type("OpaqueRenamedArchZZZ42", (orig_cls,), {})
            p2 = extract_graph_primitives_v2(m, x, x_horizon=x_h)
        finally:
            m.__class__ = orig_cls
        return max(abs(p1[k] - p2[k]) for k in p1)

    def test_01_rename_invariance_exact_zero(self) -> None:
        torch.manual_seed(0)
        x_seq = torch.randint(0, 256, (2, 64), dtype=torch.long)
        x_hor = torch.randint(0, 256, (2, 128), dtype=torch.long)
        x_img = torch.randn(2, 3, 32, 32)
        for task, mid, x, xh in [
            ("W512", 13, x_seq, x_hor),
            ("W512", 45, x_seq, x_hor),
            ("W512", 41, x_seq, x_hor),
            ("W512", 48, x_seq, x_hor),
            ("W512", 51, x_seq, x_hor),
            ("V", 8, x_img, None),
            ("V", 6, x_img, None),
        ]:
            m = build_model(mid, task, scale="base")
            diff = self._rename_diff(m, x, xh)
            self.assertEqual(diff, 0.0, f"Rename invariance broken for {task}-{mid}: {diff}")

    def test_02_attnres_dilution_and_op_depth(self) -> None:
        torch.manual_seed(0)
        x_seq = torch.randint(0, 256, (2, 64), dtype=torch.long)
        p_tf = extract_graph_primitives_v2(build_model(13, "W512", "base"), x_seq)
        p_ar = extract_graph_primitives_v2(build_model(41, "W512", "base"), x_seq)
        print(f"\n[CHECK AttnRes] TF13 op_lmax={p_tf['dag_op_lmax']} raw_lmax={p_tf['dag_longest_path']} dil={p_tf['phi_res_dilution']:.2f}")
        print(f"[CHECK AttnRes] AR41 op_lmax={p_ar['dag_op_lmax']} raw_lmax={p_ar['dag_longest_path']} dil={p_ar['phi_res_dilution']:.2f}")
        # AttnRes inflates raw DAG edges much more than 2D operator depth!
        self.assertGreater(p_ar["phi_res_dilution"], p_tf["phi_res_dilution"])

    def test_03_shift_equivariance_rope_vs_abspos(self) -> None:
        torch.manual_seed(0)
        x_seq = torch.randint(0, 256, (2, 64), dtype=torch.long)
        p_abs = extract_graph_primitives_v2(build_model(13, "W512", "base"), x_seq)
        p_rope = extract_graph_primitives_v2(build_model(45, "W512", "base"), x_seq)
        p_gdn = extract_graph_primitives_v2(build_model(48, "W512", "base"), x_seq)
        p_ssm = extract_graph_primitives_v2(build_model(47, "W512", "base"), x_seq)
        print(f"[CHECK ShiftEq] abs13={p_abs['phi_shift_equivariance']:.4f} (out={p_abs['phi_shift_cos_out']:.4f}, jac={p_abs['phi_shift_cos_jac']:.4f})")
        print(f"[CHECK ShiftEq] rope45={p_rope['phi_shift_equivariance']:.4f} gdn48={p_gdn['phi_shift_equivariance']:.4f} ssm47={p_ssm['phi_shift_equivariance']:.4f}")
        self.assertGreater(p_rope["phi_shift_equivariance"], p_abs["phi_shift_equivariance"])
        self.assertGreater(p_gdn["phi_shift_equivariance"], p_abs["phi_shift_equivariance"])

    def test_04_grad_horizon_sd_vs_fast_and_spatial(self) -> None:
        torch.manual_seed(0)
        x_seq = torch.randint(0, 256, (2, 64), dtype=torch.long)
        x_hor = torch.randint(0, 256, (2, 128), dtype=torch.long)
        p_g_fast = extract_graph_primitives_v2(build_model(27, "W512", "base"), x_seq, x_horizon=x_hor)
        p_g_sd = extract_graph_primitives_v2(build_model(48, "W512", "base"), x_seq, x_horizon=x_hor)
        p_s_fast = extract_graph_primitives_v2(build_model(16, "W512", "base"), x_seq, x_horizon=x_hor)
        p_s_sd = extract_graph_primitives_v2(build_model(47, "W512", "base"), x_seq, x_horizon=x_hor)
        print(f"[CHECK Horizon] GDN27={p_g_fast['phi_grad_horizon']:.3f} vs GDN48-SD={p_g_sd['phi_grad_horizon']:.3f}")
        print(f"[CHECK Horizon] SSM16={p_s_fast['phi_grad_horizon']:.3f} vs SSM47-SD={p_s_sd['phi_grad_horizon']:.3f}")
        self.assertGreater(p_g_sd["phi_grad_horizon"], p_g_fast["phi_grad_horizon"])
        self.assertGreater(p_s_sd["phi_grad_horizon"], p_s_fast["phi_grad_horizon"])

        x_img = torch.randn(2, 3, 32, 32)
        p_res = extract_graph_primitives_v2(build_model(8, "V", "base"), x_img)
        p_mlp = extract_graph_primitives_v2(build_model(6, "V", "base"), x_img)
        print(f"[CHECK Spatial] ResNet08={p_res['phi_spatial_equiv']:.4f} vs MLP06={p_mlp['phi_spatial_equiv']:.4f}")
        self.assertGreater(p_res["phi_spatial_equiv"], p_mlp["phi_spatial_equiv"])

    def test_05_selective_erase_probe_runs(self) -> None:
        torch.manual_seed(0)
        x_seq = torch.randint(0, 256, (2, 64), dtype=torch.long)
        res = {}
        for mid in (48, 47, 13, 45, 51):
            p = extract_graph_primitives_v2(build_model(mid, "W512", "base"), x_seq)
            res[mid] = p
            print(f"[CHECK Erase] m={mid:2d} erase={p['phi_selective_erase']:+.5f} log_r={p['phi_erase_log_ratio']:+.4f} key_cpl={p['phi_key_coupling_mag']:.4f} s_same={p['erase_s_same']:.4f} s_orth={p['erase_s_orth']:.4f}")
        # Delta-rule GDN-SD (48) has strictly stronger key-key state coupling than additive Mamba-2-SD (47)!
        self.assertGreater(res[48]["phi_key_coupling_mag"], res[47]["phi_key_coupling_mag"])


if __name__ == "__main__":
    unittest.main()
