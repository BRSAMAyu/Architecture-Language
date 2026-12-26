#!/usr/bin/env python3
"""10-Gate Pre-Launch Unit Test Suite for Server-8h v0.2 (CPU offline, zero GPU billing)."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = Path("/Users/a/research/CGI asset/Architecture-Language")
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import archive_store_v02 as A
import flop_accounting_v02 as F_ACC
import models_v02 as M
import plan_v02 as P
import prepare_datasets as PD
import runner_v02 as R
import worlds_v02 as W


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class TestServer8hV02(unittest.TestCase):
    def test_01_plan_and_bimodal_schedule(self) -> None:
        jobs = P.build_jobs()
        self.assertEqual(len(P.MODELS), 41)
        self.assertEqual(P.MODELS[40], "AttnRes-TF")
        self.assertEqual(len(P.build_cpu_extra()), 240)
        sim = P.simulate_bimodal_schedule(jobs, P.DEFAULT_DEMO_TIMES, minutes=450.0, margin=1.25, micro_concurrency=4)
        self.assertEqual(sim["primary_total"], 180)
        self.assertEqual(sim["primary_scheduled"], 180, "Primary 180 GPU runs should fit in 450m bimodal demo")
        self.assertLessEqual(sim["gpu0_end_min"], 450.0)
        self.assertLessEqual(sim["gpu1_end_min"], 450.0)
        # Verify no overlapping macro jobs on the same GPU
        for gpu in (0, 1):
            macros = sorted([x for x in sim["plan"] if x["gpu"] == gpu and x["lane"] == "macro"], key=lambda r: r["start_s"])
            for a, b in zip(macros, macros[1:]):
                self.assertLessEqual(a["end_s"], b["start_s"] + 1e-6)

    def test_02_three_synthetic_worlds_exact_bayes(self) -> None:
        xl, yl, _ = W.pair_loc(0, root=W.DEV_ROOT)
        self.assertEqual(xl.shape[1], 64)
        self.assertAlmostEqual(float(W.oracle_loc(xl[:0], yl[0, :0], xl[768:]).mean()), 0.5, places=6)
        l_loc_16 = float(W.entropy_bits(W.oracle_loc(xl[:16], yl[0, :16], xl[768:])).mean())
        l_loc_256 = float(W.entropy_bits(W.oracle_loc(xl[:256], yl[0, :256], xl[768:])).mean())
        self.assertGreater(l_loc_16, l_loc_256)

        xh, yh, _ = W.pair_het(0, root=W.DEV_ROOT)
        self.assertAlmostEqual(float(W.oracle_het(xh[:0], yh[0, :0], xh[640:]).mean()), 0.5, places=6)
        l_het_8 = float(W.entropy_bits(W.oracle_het(xh[:8], yh[0, :8], xh[640:])).mean())
        l_het_128 = float(W.entropy_bits(W.oracle_het(xh[:128], yh[0, :128], xh[640:])).mean())
        self.assertGreater(l_het_8, l_het_128)

        xm, ym, _ = W.pair_mem(0, root=W.DEV_ROOT)
        p0 = W.oracle_mem(xm[:0], ym[0, :0], xm[768:])
        self.assertTrue(np.allclose(p0.sum(axis=-1), 1.0))
        l_mem_2 = float(W.entropy_bits(W.oracle_mem(xm[:2], ym[0, :2], xm[768:])).mean())
        l_mem_256 = float(W.entropy_bits(W.oracle_mem(xm[:256], ym[0, :256], xm[768:])).mean())
        self.assertGreater(l_mem_2, l_mem_256)

        # Delta experience identity
        self.assertAlmostEqual(W.compute_delta_experience(0.5, 0.9, 0.9, 0.5), 0.4, places=9)
        c = W.commit_formal_root(123456)
        self.assertEqual(len(c["commitment_sha256"]), 64)

    def test_03_all_primary_models_forward_backward_causal_and_3way_flop_gate(self) -> None:
        torch.manual_seed(0)
        # 3-way FLOP gate + backward finite grad across all primary GPU models
        checks = [
            ("O", 5, "base"), ("O", 6, "base"), ("O", 7, "base"), ("O", 8, "base"), ("O", 9, "base"),
            ("V", 8, "base"), ("V", 9, "base"),
            ("W128", 10, "base"), ("W128", 11, "base"), ("W128", 12, "base"), ("W128", 13, "base"),
            ("W128", 14, "base"), ("W128", 15, "base"), ("W128", 16, "base"), ("W128", 17, "base"),
            ("W128", 18, "base"), ("W128", 27, "base"), ("W128", 29, "base"), ("W128", 41, "base"),
        ]
        for task, mid, scale in checks:
            m = M.build_model(mid, task, scale=scale)
            x = M.make_dummy_input(task, batch_size=2)
            rec = F_ACC.verify_flop_reconciliation(m, x, tol=0.02)
            self.assertTrue(rec["passed_2pct_gate"], f"{task}-{mid} err={rec['rel_err']}")
            y = m(x)
            y.float().sum().backward()
            grads = [p.grad for p in m.parameters() if p.grad is not None]
            self.assertGreater(len(grads), 0)
            self.assertTrue(all(torch.isfinite(g).all().item() for g in grads), f"Non-finite grad in {task}-{mid}")

        # Strict causal invariance check on ALL byte-sequence models!
        for mid in (10, 11, 12, 13, 14, 15, 16, 17, 18, 27, 29, 41):
            m = M.build_model(mid, "W128", scale="base")
            m.eval()
            x1 = torch.randint(0, 256, (1, 32), dtype=torch.long)
            x2 = x1.clone()
            x2[0, 16:] = (x2[0, 16:] + 37) % 256
            with torch.no_grad():
                d = float((m(x1)[:, :16] - m(x2)[:, :16]).abs().max().item())
            self.assertLess(d, 1e-4, f"CAUSALITY LEAK in model {mid}: max_diff={d}")

    def test_04_vp_permutation_mlp_invariance(self) -> None:
        perm, inv = PD.make_spatial_permutation(1024, seed=708)
        self.assertTrue(np.array_equal(perm[inv], np.arange(1024)))
        diff = PD.verify_mlp_permutation_invariance(perm)
        self.assertLess(diff, 1e-5)

    def test_04b_gdn_chunkwise_matches_sequential(self) -> None:
        torch.manual_seed(11)
        blk = M.GatedDeltaNetBlock(d_model=64, d_head=16, n_heads=4, chunk_size=16)
        blk.eval()
        x = torch.randn(2, 45, 64)  # non-multiple of chunk_size tests tail handling!
        with torch.no_grad():
            y_seq = blk.forward_sequential(x)
            y_chk = blk.forward(x)
            max_diff = float((y_seq - y_chk).abs().max().item())
        self.assertLess(max_diff, 1e-4, f"Chunkwise GDN diverged from sequential: {max_diff}")

    def test_05_moe_true_sparse_dispatch(self) -> None:
        torch.manual_seed(3)
        m = M.build_model(17, "W128", scale="base")
        x = torch.randint(0, 256, (2, 32), dtype=torch.long)
        _ = m(x)
        st = m.get_moe_stats()
        self.assertEqual(len(st["layers"]), 2)
        for lyr in st["layers"]:
            self.assertEqual(sum(lyr["loads"]), 2 * 32 * 2)  # B*T*top_k exact!
            self.assertTrue(any(c < 64 for c in lyr["loads"]), "MoE experts received dense full batches!")
        pc = M.count_parameters(m)
        self.assertGreater(pc["total"], pc["active"])

    def test_06_archive_v02_transactions_and_chunked_events(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            st = A.ArchiveStore(Path(td) / "arch")
            try:
                rid = st.register_run("p", "j1", {"a": 1, "gpu_id": 0}, graph_primitives={"r_res": 0.8})
                rid2 = st.register_run("p", "j1", {"a": 1, "gpu_id": 1})
                self.assertEqual(rid, rid2, "run_id must be hardware-independent!")
                self.assertTrue(st.claim_run(rid, "g0", "2099-01-01"))
                self.assertFalse(st.claim_run(rid, "g1", "2099-01-01"))
                st.append_event_segment(rid, 0, [{"step": 1, "actual_f": 100, "exposure": 8, "distinct_seen": 8}])
                with self.assertRaises(sqlite3.IntegrityError):
                    st.append_event_segment(rid, 1, [{"step": 1, "actual_f": 200, "exposure": 16, "distinct_seen": 16}])
                with self.assertRaises(sqlite3.IntegrityError):
                    st.pause_run(rid)
                st.save_snapshot(rid, 1, 100, b"w", "bf16", "chk", resume_bytes=b"rb")
                st.pause_run(rid)
                self.assertTrue(st.claim_run(rid, "g1", "2099-01-01"))
                st.seal_run(rid)
                with self.assertRaises(sqlite3.IntegrityError):
                    st.pause_run(rid)
                self.assertTrue(st.verify_integrity()["ok"])
            finally:
                st.close()

    def test_07_pause_resume_exact_equivalence(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            data_dir = tdir / "data"
            PD.create_offline_smoke_fixtures(data_dir)
            st1 = A.ArchiveStore(tdir / "a1")
            st2 = A.ArchiveStore(tdir / "a2")
            try:
                dev = torch.device("cpu")
                # Continuous 6 steps
                r_full = R.run_gpu_job(st1, "pr", "O-08", "O", 8, 1709, 3e-3, 6, 32, data_dir, dev, weights_dtype="fp32", seg_size=2)
                # Pause at step 3, then resume to step 6
                r_p = R.run_gpu_job(st2, "pr", "O-08", "O", 8, 1709, 3e-3, 6, 32, data_dir, dev, pause_after_step=3, weights_dtype="fp32", seg_size=2)
                self.assertEqual(r_p["status"], "paused")
                r_res = R.run_gpu_job(st2, "pr", "O-08", "O", 8, 1709, 3e-3, 6, 32, data_dir, dev, weights_dtype="fp32", seg_size=2)
                self.assertEqual(r_res["status"], "sealed")
                self.assertEqual(r_full["actual_f"], r_res["actual_f"])

                # Compare final test metrics bit-for-bit (small float tolerance for BLAS ordering)
                m1 = st1.con.execute("SELECT b.path FROM evaluation e JOIN blob b ON b.sha256=e.metrics WHERE e.run_id=? AND e.step=6", (r_full["run_id"],)).fetchone()
                m2 = st2.con.execute("SELECT b.path FROM evaluation e JOIN blob b ON b.sha256=e.metrics WHERE e.run_id=? AND e.step=6", (r_res["run_id"],)).fetchone()
                j1 = json.loads((st1.blob_root / m1["path"]).read_text())
                j2 = json.loads((st2.blob_root / m2["path"]).read_text())
                self.assertAlmostEqual(j1["nll_bits"], j2["nll_bits"], places=5)
                self.assertAlmostEqual(j1["error_rate"], j2["error_rate"], places=6)
            finally:
                st1.close()
                st2.close()

    def test_08_readonly_rescore_after_seal(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            data_dir = tdir / "data"
            PD.create_offline_smoke_fixtures(data_dir)
            st = A.ArchiveStore(tdir / "arch")
            res = R.run_gpu_job(st, "rs", "O-06", "O", 6, 1709, 3e-3, 6, 32, data_dir, torch.device("cpu"), seg_size=2)
            db_p, blob_p = st.db_path, st.blob_root
            st.close()
            before_sha = _sha256(db_p)
            rs = A.rescore_readonly(db_p, blob_p, res["run_id"], [0.95, 0.70, 0.10], metric_key="error_rate")
            after_sha = _sha256(db_p)
            self.assertEqual(before_sha, after_sha, "Read-only rescore modified DB!")
            self.assertGreaterEqual(rs["n_points"], 3)
            self.assertIn("0.95", rs["crossings"])
            self.assertIsNotNone(rs["auc_log_budget"])

    def test_09_cpu_classic_runner_and_refops_v02(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            st = A.ArchiveStore(Path(td) / "arch")
            try:
                for mid in (1, 2, 3, 4):
                    out = R.run_cpu_classic_job(st, "cpu", f"CPU-{mid}", mid, 512, 1709)
                    self.assertGreater(out["ref_ops_v02"], 0)
                    self.assertLess(out["error_rate"], 0.35)
                knn = F_ACC.cpu_classic_ops_audit(40, 512, 64, 10)
                self.assertIsNone(knn["ref_ops_v02"])
            finally:
                st.close()

    def test_10_storage_projection_and_freezes_intact(self) -> None:
        rep = R.run_preflight(out_json=None)
        self.assertTrue(rep["all_flop_gates_passed"])
        tot_gb = rep["storage_projection_gb"]["total_with_25pct_headroom_gb"]
        self.assertLess(tot_gb, 45.0, f"Storage projection too large for 50 GB volume: {tot_gb} GB")

        c1 = json.loads((ROOT / "Antigravity-Research/results/cycle1_independent_freeze.json").read_text())
        for rel, meta in c1["artifacts"].items():
            self.assertEqual(_sha256(ROOT / "Antigravity-Research" / rel), meta["sha256"])
        c2 = json.loads((ROOT / "Antigravity-Research/results/cycle2_v1_independent_freeze.json").read_text())
        for rel, meta in c2["artifacts"].items():
            self.assertEqual(_sha256(ROOT / rel), meta["sha256"])

    def test_11_compact_bytes_rescore_and_allowed_phases(self) -> None:
        torch.manual_seed(7)
        m = M.build_model(13, "W128", scale="base")
        x = torch.randint(0, 256, (16, 128), dtype=torch.long)
        y = torch.randint(0, 256, (16, 128), dtype=torch.long)
        full_b, full_m = R._eval_split(m, x, y, "W128", torch.device("cpu"), compact_bytes=False)
        cmp_b, cmp_m = R._eval_split(m, x, y, "W128", torch.device("cpu"), compact_bytes=True)
        nob_b, nob_m = R._eval_split(m, x, y, "W128", torch.device("cpu"), compact_bytes=True, save_bytes=False)
        self.assertEqual(nob_b, b"")
        self.assertAlmostEqual(full_m["nll_bits"], cmp_m["nll_bits"], places=5)
        self.assertAlmostEqual(full_m["error_rate"], cmp_m["error_rate"], places=6)
        self.assertAlmostEqual(full_m["nll_bits"], nob_m["nll_bits"], places=5)
        self.assertEqual(full_m["n_samples"], cmp_m["n_samples"])
        self.assertLess(len(cmp_b), len(full_b) / 5.0)

        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            data_dir = tdir / "data"
            PD.create_offline_smoke_fixtures(data_dir)
            st = A.ArchiveStore(tdir / "arch")
            res = R.run_gpu_job(
                st, "cmp_test", "W128-13", "W128", 13, 1709, 1e-3, 2, 4, data_dir,
                torch.device("cpu"), seg_size=1, keep_rolling_resume=1,
            )
            # Verify keep_rolling_resume=1 retains at most 2 resume bundles (init + final)
            n_res = st.con.execute("SELECT COUNT(*) FROM snapshot WHERE run_id=? AND resume_bundle IS NOT NULL", (res["run_id"],)).fetchone()[0]
            self.assertLessEqual(n_res, 2)
            # Verify step 0 uses compact block format and rescore_readonly reads both formats
            db_p, blob_p = st.db_path, st.blob_root
            st.close()
            rs_nll = A.rescore_readonly(db_p, blob_p, res["run_id"], [10.0, 5.0], metric_key="nll_bits")
            rs_err = A.rescore_readonly(db_p, blob_p, res["run_id"], [1.0, 0.5], metric_key="error_rate")
            self.assertGreaterEqual(rs_nll["n_points"], 2)
            self.assertGreaterEqual(rs_err["n_points"], 2)

            # Verify allowed_phases filter skips excluded phases
            jobs = [
                {"job": "C4-x", "phase": "C4", "device": "GPU", "task": "S_loc", "model": "MLP"},
                {"job": "B3-x", "phase": "B3", "device": "GPU", "task": "W_Med", "model": "TF"},
            ]
            c1 = R._claim_next_job_locked(tdir / "q", jobs, "w0", "gpu", allowed_phases={"B3"})
            self.assertEqual(c1["job"], "B3-x")
            c2 = R._claim_next_job_locked(tdir / "q", jobs, "w0", "gpu", allowed_phases={"B3"})
            self.assertIsNone(c2)

    def test_12_wave3_models_scales_w2048_and_sparse_weights(self) -> None:
        # Check Wave 3 models 42..46 forward/backward/causal/FLOP gate + tiny/large scales + W2048
        checks = [
            ("S_mem_v2", 42, "base"), ("S_mem_v2", 43, "base"), ("S_mem_v2", 44, "base"),
            ("W128", 42, "base"), ("W128", 43, "base"), ("W128", 44, "base"),
            ("W128", 45, "base"), ("W128", 46, "base"),
            ("W128", 11, "tiny"), ("W128", 13, "tiny"), ("W128", 45, "tiny"),
            ("W128", 11, "med"), ("W128", 45, "med"), ("W128", 46, "med"),
            ("W128", 13, "large"), ("W128", 16, "large"),
            ("W2048", 45, "base"),
            ("S_mem_k1", 11, "base"), ("S_mem_k4", 42, "base"),
            ("S_mem_v2", 11, "wide_mem"), ("S_mem_v2", 16, "wide_mem"), ("S_mem_v2", 27, "wide_mem"), ("S_mem_v2", 29, "wide_mem"),
        ]
        for task, mid, scale in checks:
            m = M.build_model(mid, task, scale=scale)
            x = torch.randint(0, 48 if task in M.MEM_TASKS else 256, (1 if task == "W2048" else 2, 64 if task == "W2048" else (128 if task in M.MEM_TASKS else 32)), dtype=torch.long)
            rec = F_ACC.verify_flop_reconciliation(m, x, tol=0.02)
            self.assertTrue(rec["passed_2pct_gate"], f"{task}-{mid}-{scale} err={rec['rel_err']}")
            y = m(x)
            y.float().sum().backward()
            self.assertTrue(all(torch.isfinite(p.grad).all().item() for p in m.parameters() if p.grad is not None))
            # Check strict causality for byte models 42..46
            if task == "W128" and mid in (42, 43, 44, 45, 46):
                m.eval()
                x1 = torch.randint(0, 256, (1, 32), dtype=torch.long)
                x2 = x1.clone(); x2[0, 16:] = (x2[0, 16:] + 19) % 256
                with torch.no_grad():
                    self.assertLess(float((m(x1)[:, :16] - m(x2)[:, :16]).abs().max().item()), 1e-4)

        # Verify weights_cadence='sparse' preserves full eval curve & FK integrity with sparse_ref sentinel
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            data_dir = tdir / "data"
            PD.create_offline_smoke_fixtures(data_dir)
            st = A.ArchiveStore(tdir / "arch")
            res = R.run_gpu_job(
                st, "w3_sp", "W128-45", "W128", 45, 1709, 1e-3, 4, 4, data_dir,
                torch.device("cpu"), cap_f=10**13, seg_size=1, weights_cadence="sparse",
                drop_resume_on_seal=True,
            )
            self.assertEqual(res["status"], "sealed")
            dtypes = [r[0] for r in st.con.execute("SELECT weights_dtype FROM snapshot WHERE run_id=? ORDER BY step ASC", (res["run_id"],)).fetchall()]
            self.assertEqual(dtypes[0], "bf16")
            self.assertEqual(dtypes[-1], "bf16")
            self.assertIn("sparse_ref", dtypes)
            n_res_left = st.con.execute("SELECT COUNT(*) FROM blob WHERE kind='resume_bundle'").fetchone()[0]
            self.assertEqual(n_res_left, 0, "drop_resume_on_seal must remove sealed resume_bundle blobs")
            self.assertTrue(st.verify_integrity()["ok"])
            st.close()

    def test_13_wave5_bijective_and_slow_decay(self) -> None:
        import math
        # 1. Exact bijection + query at pos 127 + BoV* == log2(K)
        for k in (4, 8, 16):
            x, ys, rids = W.pair_mem_bijective(0, k, root=W.DEV_ROOT, n_train=64, n_val=32, n_test=32, noise=0.05)
            self.assertEqual(x.shape, (128, 128))
            self.assertEqual(ys.shape, (2, 128))
            target_set = set(range(k))
            for i in range(len(x)):
                ks = x[i, 0 : 2 * k : 2].tolist()
                vs = (x[i, 1 : 2 * k : 2] - 16).tolist()
                self.assertEqual(set(ks), target_set)
                self.assertEqual(set(vs), target_set)
                self.assertIn(int(x[i, 127]), target_set)
            bov_bits = W.bov_oracle_bits_bijective(k, noise=0.05)
            self.assertAlmostEqual(bov_bits, math.log2(float(k)), places=10)

        # 2. SlowDecay init retention AFTER _init_module + <2% FLOP + causality + finite grads
        for mid in (47, 48, 49, 50):
            m = M.build_model(mid, "S_mem_bij4", scale="base")
            for sub in m.modules():
                if isinstance(sub, M.SelectiveSSMBlock):
                    self.assertTrue(sub.slow_decay)
                    self.assertAlmostEqual(float(sub.dt_proj.bias.mean().item()), -4.0, places=5)
                if isinstance(sub, M.GatedDeltaNetBlock):
                    self.assertTrue(sub.slow_decay)
                    self.assertAlmostEqual(float(sub.a_proj.bias.mean().item()), 4.5, places=5)
            x = torch.randint(0, 48, (2, 128), dtype=torch.long)
            rec = F_ACC.verify_flop_reconciliation(m, x, tol=0.02)
            self.assertTrue(rec["passed_2pct_gate"], f"bij4-{mid} err={rec['rel_err']}")
            y = m(x)
            self.assertEqual(tuple(y.shape), (2, 4))
            y.float().sum().backward()
            self.assertTrue(all(torch.isfinite(p.grad).all().item() for p in m.parameters() if p.grad is not None))

            mb = M.build_model(mid, "W128", scale="base")
            mb.eval()
            x1 = torch.randint(0, 256, (1, 32), dtype=torch.long)
            x2 = x1.clone(); x2[0, 16:] = (x2[0, 16:] + 13) % 256
            with torch.no_grad():
                self.assertLess(float((mb(x1)[:, :16] - mb(x2)[:, :16]).abs().max().item()), 1e-4)

        # 3. End-to-end sparse seal smoke on S_mem_bij4 with 49 SSM-Attn-SD
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            data_dir = tdir / "data"
            PD.create_offline_smoke_fixtures(data_dir)
            xb, ysb, ridsb = W.pair_mem_bijective(0, 4, root=W.DEV_ROOT, n_train=32, n_val=16, n_test=16, noise=0.05)
            wp = data_dir / "worlds" / "S_mem_bij4" / "pair_0.npz"
            wp.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(wp, x=xb, ys=ysb, rule_ids=ridsb, n_train=32, n_val=16, n_test=16, n_kv_pairs=4)
            st = A.ArchiveStore(tdir / "arch")
            res = R.run_gpu_job(
                st, "w5_smk", "W5A-bij4-49", "S_mem_bij4", 49, 1709, 3e-3, 3, 8, data_dir,
                torch.device("cpu"), world=0, cap_f=10**13, seg_size=1,
                weights_cadence="sparse", drop_resume_on_seal=True,
            )
            self.assertEqual(res["status"], "sealed")
            self.assertTrue(st.verify_integrity()["ok"])
            n_res_left = st.con.execute("SELECT COUNT(*) FROM blob WHERE kind='resume_bundle'").fetchone()[0]
            self.assertEqual(n_res_left, 0)
            st.close()

    def test_14_wave6_models_worlds_probes(self) -> None:
        # 1. S_hier_d3 zero 1st/2nd-order shortcut + exact Bayes oracle monotonicity
        xh, ysh, _ = W.pair_hier_d3(0, root=W.DEV_ROOT, n_train=2048, n_val=128, n_test=256, noise=0.05)
        self.assertEqual(xh.shape, (2432, 64))
        self.assertEqual(ysh.shape, (2, 2432))
        yv = ysh[0, :2048].astype(np.float64) * 2.0 - 1.0
        xf = xh[:2048].astype(np.float64)
        max_c1 = float(np.abs(xf.T @ yv).max() / 2048.0)
        self.assertLess(max_c1, 0.08)
        p0 = float(W.entropy_bits(W.oracle_hier_d3(xh[:0], ysh[0, :0], xh[2176:], noise=0.05, root=W.DEV_ROOT)).mean())
        p16 = float(W.entropy_bits(W.oracle_hier_d3(xh[:16], ysh[0, :16], xh[2176:], noise=0.05, root=W.DEV_ROOT)).mean())
        p256 = float(W.entropy_bits(W.oracle_hier_d3(xh[:256], ysh[0, :256], xh[2176:], noise=0.05, root=W.DEV_ROOT)).mean())
        self.assertAlmostEqual(p0, 1.0, places=6)
        self.assertGreater(p16, p256)

        # 2. Models 51..54 FLOP gate (<2%), SlowDecay init, 2L fix on 53, causality, finite grads
        for task, mid, scale in [
            ("W128", 51, "base"), ("W128", 52, "base"), ("W128", 53, "base"), ("W128", 54, "base"),
            ("V", 51, "base"), ("VP", 52, "base"), ("S_mem_bij4", 51, "base"),
            ("S_mem_bij4", 52, "base"), ("S_mem_bij4", 53, "base"), ("S_mem_bij4", 54, "base"),
            ("S_hier_d3", 51, "base"), ("S_hier_d3", 52, "base"), ("S_hier_d3", 54, "base"),
        ]:
            m = M.build_model(mid, task, scale=scale)
            x = M.make_dummy_input(task, batch_size=2)
            rec = F_ACC.verify_flop_reconciliation(m, x, tol=0.02)
            self.assertTrue(rec["passed_2pct_gate"], f"{task}-{mid} err={rec['rel_err']}")
            if task == "S_mem_bij4" and mid in (51, 52, 53):
                # Must actually contain 1 TransformerBlock (fixes Cycle 5 29/49 2L bug!)
                n_tf = sum(1 for blk in m.blocks if isinstance(blk, M.TransformerBlock))
                self.assertEqual(n_tf, 1, f"Model {mid} on 2L MEM must have 1 Attn block!")
            y = m(x)
            y.float().sum().backward()
            self.assertTrue(all(torch.isfinite(p.grad).all().item() for p in m.parameters() if p.grad is not None))
            m.zero_grad(set_to_none=True)
            if task == "W128":
                m.eval()
                x1 = torch.randint(0, 256, (1, 32), dtype=torch.long)
                x2 = x1.clone(); x2[0, 16:] = (x2[0, 16:] + 17) % 256
                with torch.no_grad():
                    self.assertLess(float((m(x1)[:, :16] - m(x2)[:, :16]).abs().max().item()), 1e-4)

        # 3. _probe_summary_v03 preserves weights exact & clears grads
        m51 = M.build_model(51, "S_hier_d3", scale="base")
        w_before = {k: v.detach().clone() for k, v in m51.state_dict().items()}
        px = M.make_dummy_input("S_hier_d3", batch_size=8)
        py = torch.randint(0, 2, (8,), dtype=torch.long)
        pr = R._probe_summary_v03(m51, px, py, "S_hier_d3", torch.device("cpu"))
        self.assertIn("block_eff_ranks", pr)
        self.assertIn("grad_dynamics", pr)
        self.assertIn("mech_states", pr)
        for k, v in m51.state_dict().items():
            self.assertTrue(torch.equal(w_before[k], v), f"Probe mutated param {k}!")
        self.assertTrue(all(p.grad is None for p in m51.parameters()))

        # 4. End-to-end Wave 6 sparse + rich_probes smoke on S_hier_d3
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            data_dir = tdir / "data"
            PD.create_offline_smoke_fixtures(data_dir)
            wp = data_dir / "worlds" / "S_hier_d3" / "pair_0.npz"
            wp.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(wp, x=xh[:128], ys=ysh[:, :128], rule_ids=np.array([0, 1]), n_train=64, n_val=32, n_test=32, noise=0.05)
            st = A.ArchiveStore(tdir / "arch")
            res = R.run_gpu_job(
                st, "w6_smk", "W6A-hier-51", "S_hier_d3", 51, 1709, 3e-3, 3, 8, data_dir,
                torch.device("cpu"), world=0, cap_f=10**13, seg_size=1,
                weights_cadence="sparse", drop_resume_on_seal=True, rich_probes=True,
            )
            self.assertEqual(res["status"], "sealed")
            n_v3 = st.con.execute("SELECT COUNT(*) FROM probe WHERE probe_id='val_probe_v03'").fetchone()[0]
            self.assertGreaterEqual(n_v3, 2)
            self.assertTrue(st.verify_integrity()["ok"])
            st.close()


if __name__ == "__main__":
    unittest.main()
