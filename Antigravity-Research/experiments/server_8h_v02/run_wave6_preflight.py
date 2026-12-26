#!/usr/bin/env python3
"""Preflight gate for Wave 6 (models 51..54, S_hier_d3, WN_rep4/16, rich probes, BF16 CUDA, disk >= 10 GiB)."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from flop_accounting_v02 import verify_flop_reconciliation
from models_v02 import GatedDeltaNetBlock, SelectiveSSMBlock, build_model, count_parameters
from runner_v02 import _probe_summary_v03


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=HERE)
    ap.add_argument("--min-free-gb", type=float, default=10.0)
    args = ap.parse_args()

    free_gb = shutil.disk_usage(args.out_dir).free / (1024 ** 3)
    print(f"[PREFLIGHT W6] Disk free at {args.out_dir}: {free_gb:.2f} GiB (min {args.min_free_gb:.2f})")
    assert free_gb >= args.min_free_gb, f"Disk too low: {free_gb:.2f} GiB"

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = dev.type == "cuda"
    checks = [
        ("W128", 51, "base"), ("W128", 52, "base"), ("W128", 53, "base"), ("W128", 54, "base"),
        ("W128", 51, "med"), ("W128", 52, "med"), ("W128", 54, "med"),
        ("W128", 51, "large"), ("W128", 52, "large"),
        ("W2048", 51, "base"), ("W2048", 52, "base"), ("W2048", 53, "base"), ("W2048", 54, "base"),
        ("V", 51, "base"), ("V", 52, "base"), ("V", 54, "base"),
        ("VP", 51, "base"), ("VP", 52, "base"), ("VP", 54, "base"),
        ("S_mem_bij4", 51, "base"), ("S_mem_bij4", 52, "base"), ("S_mem_bij4", 53, "base"), ("S_mem_bij4", 54, "base"),
        ("S_hier_d3", 51, "base"), ("S_hier_d3", 52, "base"), ("S_hier_d3", 54, "base"),
    ]
    rows = []
    for task, mid, scale in checks:
        torch.manual_seed(0)
        m_cpu = build_model(mid, task, scale=scale)
        if task == "W2048":
            x = torch.randint(0, 256, (1, 128), dtype=torch.long)
            y = torch.randint(0, 256, (1, 128), dtype=torch.long)
        elif task.startswith("W"):
            x = torch.randint(0, 256, (2, 64), dtype=torch.long)
            y = torch.randint(0, 256, (2, 64), dtype=torch.long)
        elif task in ("V", "VP"):
            x = torch.randn(2, 3, 32, 32)
            y = torch.randint(0, 10, (2,), dtype=torch.long)
        elif task.startswith("S_mem"):
            x = torch.randint(0, 48, (2, 128), dtype=torch.long)
            y = torch.randint(0, 4, (2,), dtype=torch.long)
        else:
            x = torch.randint(0, 2, (2, 1, 8, 8)).float() * 2.0 - 1.0
            y = torch.randint(0, 2, (2,), dtype=torch.long)

        rec = verify_flop_reconciliation(m_cpu, x, tol=0.02)
        pc = count_parameters(m_cpu)

        # Verify SlowDecay init biases for 51, 52, 53
        for sub in m_cpu.modules():
            if isinstance(sub, GatedDeltaNetBlock) and mid in (51, 52):
                assert sub.slow_decay and abs(float(sub.a_proj.bias.mean().item()) - 4.5) < 1e-4
            if isinstance(sub, SelectiveSSMBlock) and mid == 53:
                assert sub.slow_decay and abs(float(sub.dt_proj.bias.mean().item()) - (-4.0)) < 1e-4

        # Verify causality on byte tasks
        if task.startswith("W") and x.shape[0] >= 1 and x.shape[1] >= 32:
            m_cpu.eval()
            x1 = x[:1].clone()
            x2 = x1.clone()
            x2[0, 16:] = (x2[0, 16:] + 23) % 256
            with torch.no_grad():
                cdiff = float((m_cpu(x1)[:, :16] - m_cpu(x2)[:, :16]).abs().max().item())
            assert cdiff < 1e-4, f"Causality leak {task}-{mid}-{scale}: {cdiff}"

        # Forward + backward + rich probe on target device (BF16 autocast on CUDA)
        m = m_cpu.to(dev)
        xd, yd = x.to(dev), y.to(dev)
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16):
            out = m(xd)
            loss = torch.nn.functional.cross_entropy(out.reshape(-1, out.shape[-1]), yd.reshape(-1))
        loss.backward()
        assert all(torch.isfinite(p.grad).all().item() for p in m.parameters() if p.grad is not None), f"Non-finite grad {task}-{mid}-{scale}"
        m.zero_grad(set_to_none=True)

        p_info = _probe_summary_v03(m, x, y, task, dev)
        assert "grad_dynamics" in p_info and "block_eff_ranks" in p_info and "mech_states" in p_info
        assert all(p.grad is None for p in m.parameters()), "Rich probe leaked gradients!"
        rows.append({
            "task": task, "model_id": mid, "scale": scale,
            "params_total": pc["total"], "params_active": pc["active"],
            "flop_rel_err_pct": round(rec["rel_err"] * 100.0, 4),
            "grad_cos_ab": p_info["grad_dynamics"].get("grad_cos_ab"),
            "sharpness": p_info["grad_dynamics"].get("sharpness_rayleigh"),
            "n_block_ranks": len(p_info["block_eff_ranks"]),
        })
        print(f"  OK {task:10s} m={mid:2d} {scale:5s} P={pc['total']:9d}/{pc['active']:9d} ferr={rec['rel_err']*100:.3f}% gcos={rows[-1]['grad_cos_ab']}")

    out_p = args.out_dir / "preflight_wave6.json"
    out_p.write_text(json.dumps({"device": str(dev), "disk_free_gb": round(free_gb, 2), "checks": rows}, indent=2), encoding="utf-8")
    print(f"[PREFLIGHT W6 PASS] {len(rows)}/{len(rows)} passed -> {out_p}")


if __name__ == "__main__":
    main()
