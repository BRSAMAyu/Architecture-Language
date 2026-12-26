#!/usr/bin/env python3
"""Full-batch B=32, T=512 CUDA training-step FLOP reconciliation audit (Codex #4 P0 #3)."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from flop_accounting_v02 import extract_model_graph_primitives, verify_flop_reconciliation
from models_v02 import build_model, count_parameters, make_dummy_input
from plan_v02 import MODELS


def _measure_fwd_bwd_dispatch_flops(model: torch.nn.Module, x: torch.Tensor, y: torch.Tensor, dev: torch.device) -> dict[str, float]:
    """Empirical TorchDispatchMode forward & backward matrix-FLOP ratio (small B=2, T=64)."""
    class MatCounter(TorchDispatchMode):
        def __init__(self) -> None:
            self.mat_flops = 0
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            out = func(*args, **kwargs)
            op = str(func)
            if "aten.addmm" in op:
                m1, m2 = args[1], args[2]
                self.mat_flops += 2 * int(m1.shape[0]) * int(m1.shape[1]) * int(m2.shape[1])
            elif op in ("aten.mm.default", "aten.mm.out"):
                m1, m2 = args[0], args[1]
                self.mat_flops += 2 * int(m1.shape[0]) * int(m1.shape[1]) * int(m2.shape[1])
            elif op in ("aten.bmm.default", "aten.matmul.default"):
                a, b = args[0], args[1]
                if torch.is_tensor(a) and torch.is_tensor(b) and a.ndim >= 2 and b.ndim >= 2:
                    bp = math.prod(a.shape[:-2]) if a.ndim > 2 else 1
                    self.mat_flops += 2 * bp * int(a.shape[-2]) * int(a.shape[-1]) * int(b.shape[-1])
            elif "convolution" in op and torch.is_tensor(out) and len(args) >= 2 and torch.is_tensor(args[1]):
                wt = args[1]
                if wt.ndim >= 3:
                    k_prod = math.prod(int(s) for s in wt.shape[2:])
                    if "backward" in op:
                        # grad_input + grad_weight ≈ 2x forward conv matrix FLOPs when both needed
                        self.mat_flops += 2 * int(out[0].numel() if isinstance(out, tuple) else out.numel()) * int(wt.shape[1]) * k_prod
                    else:
                        self.mat_flops += 2 * int(out.numel()) * int(wt.shape[1]) * k_prod
            elif any(k in op for k in ("scaled_dot_product", "flash_attention", "efficient_attention")):
                if len(args) >= 2 and torch.is_tensor(args[0]) and args[0].ndim == 4:
                    b, h, lq, dh = args[0].shape
                    lk = args[1].shape[2]
                    self.mat_flops += (10 if "backward" in op else 4) * int(b) * int(h) * int(lq) * int(lk) * int(dh)
            return out

    model.zero_grad(set_to_none=True)
    model.train()
    cf = MatCounter()
    with cf:
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1))
    fwd_m = cf.mat_flops
    cb = MatCounter()
    with cb:
        loss.backward()
    bwd_m = cb.mat_flops
    model.zero_grad(set_to_none=True)
    ratio = float(bwd_m) / max(float(fwd_m), 1.0)
    return {
        "b_small": int(x.shape[0]), "t_small": int(x.shape[1]),
        "fwd_matrix_small": int(fwd_m), "bwd_matrix_small": int(bwd_m),
        "bwd_over_fwd_ratio": round(ratio, 4),
        "total_over_fwd_ratio": round(1.0 + ratio, 4),
    }


def main() -> None:
    out_p = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "preflight_cuda_full_step.json"
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    specs = [
        ("W_Med", 13, "med", 32, 512),
        ("W_Med", 16, "med", 32, 512),
        ("W_Med", 17, "med", 32, 512),
        ("W_Med", 29, "med", 32, 512),
        ("W512", 11, "base", 32, 512),
        ("W512", 13, "base", 32, 512),
        ("W512", 16, "base", 32, 512),
        ("W512", 17, "base", 32, 512),
        ("W512", 29, "base", 32, 512),
        ("W512", 41, "base", 32, 512),
    ]
    rows = []
    for task, mid, scale, bs, seq_len in specs:
        torch.manual_seed(0)
        m = build_model(mid, task, scale=scale).to(dev)
        x = torch.randint(0, 256, (bs, seq_len), device=dev, dtype=torch.long)
        y = torch.randint(0, 256, (bs, seq_len), device=dev, dtype=torch.long)
        # 1. Exact analytical vs dispatch forward check at REAL (B=32, T=512)
        rec = verify_flop_reconciliation(m, x, tol=0.02)
        # 2. Live BF16 full training step (fwd + bwd + AdamW) sanity check
        opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            logits = m(x)
            loss = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1))
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0).item())
        opt.step()
        # 3. Empirical forward+backward TorchDispatchMode ratio check (B=2, T=64) on CPU FP32
        #    (avoids BF16 flash backward kernel opacity while checking exact autograd matmul ratio!)
        m_cpu = build_model(mid, task, scale=scale).cpu()
        x_ratio = torch.randint(0, 256, (2, 64), dtype=torch.long)
        y_ratio = torch.randint(0, 256, (2, 64), dtype=torch.long)
        bwd_ratio = _measure_fwd_bwd_dispatch_flops(m_cpu, x_ratio, y_ratio, torch.device("cpu"))
        # 4. Third-lens graph FLOP/primitive extraction (CPU, B=2, T=32)
        x_small = torch.randint(0, 256, (2, 32), dtype=torch.long)
        gp = extract_model_graph_primitives(m_cpu, x_small)
        pc = count_parameters(m)
        step_f_runner = int(round(3.0 * rec["dispatch_fwd_matrix"] + 2.0 * rec["dispatch_fwd_scalar"] + 12.0 * pc["active"]))
        rows.append({
            "task": task, "model_id": mid, "model": MODELS[mid - 1], "scale": scale,
            "batch_size": bs, "seq_len": seq_len, "device": str(dev),
            "params_total": pc["total"], "params_active": pc["active"],
            "analytical_fwd_matrix": rec["analytical_fwd_matrix"],
            "dispatch_fwd_matrix": rec["dispatch_fwd_matrix"],
            "dispatch_fwd_scalar": rec["dispatch_fwd_scalar"],
            "fwd_rel_err_pct": round(rec["rel_err"] * 100.0, 4),
            "passed_2pct": bool(rec["passed_2pct_gate"]),
            "empirical_bwd_ratio_cpu_fp32": bwd_ratio,
            "runner_step_f_breakdown": {
                "fwd_matrix": rec["dispatch_fwd_matrix"],
                "bwd_matrix_2x": 2 * rec["dispatch_fwd_matrix"],
                "fwd_bwd_scalar_2x": 2 * rec["dispatch_fwd_scalar"],
                "adamw_12P_active": 12 * pc["active"],
                "total_step_f": step_f_runner,
            },
            "bf16_train_step_ok": bool(torch.isfinite(loss).item() and torch.isfinite(torch.tensor(gn)).item()),
            "graph_primitives_summary": {k: gp[k] for k in list(gp.keys())[:6]},
        })
        print(f"OK {task}-{mid:2d} B={bs} T={seq_len} err={rec['rel_err']*100:.4f}% bwd/fwd={bwd_ratio['bwd_over_fwd_ratio']:.3f}x step_F={step_f_runner:.3e} bf16_ok={rows[-1]['bf16_train_step_ok']}", flush=True)
        del m, opt, x, y, logits, loss, m_cpu
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    bwd_ratios_ok = all(1.5 <= r["empirical_bwd_ratio_cpu_fp32"]["bwd_over_fwd_ratio"] <= 2.5 for r in rows)
    rep = {
        "audit": "full_batch_B32_T512_cuda_step_reconciliation",
        "device": str(dev),
        "all_passed_2pct": all(r["passed_2pct"] for r in rows),
        "all_bf16_step_ok": all(r["bf16_train_step_ok"] for r in rows),
        "all_bwd_ratio_within_1p5_2p5": bwd_ratios_ok,
        "note": "Exact B=32, T=512 forward matrix reconciliation on CUDA + live BF16 fwd/bwd/AdamW step check + CPU FP32 TorchDispatchMode empirical bwd/fwd ratio (B=2, T=64) + 3rd-lens graph primitives + explicit step_F breakdown (3*fwd_mat + 2*fwd_scal + 12*P_active). Note: adamw_12P_active is analytical standard term.",
        "results": rows,
    }
    out_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"Saved {out_p} | all_passed={rep['all_passed_2pct']} all_bf16_ok={rep['all_bf16_step_ok']} bwd_ok={bwd_ratios_ok}")


if __name__ == "__main__":
    main()
