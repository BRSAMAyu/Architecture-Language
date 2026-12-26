#!/usr/bin/env python3
"""CUDA BF16 + <2% FLOP + causality + VRAM (<18 GiB) + SlowDecay 125-step retention preflight for Wave 5."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from flop_accounting_v02 import verify_flop_reconciliation
from models_v02 import GatedDeltaNetBlock, MEM_TASKS, SelectiveSSMBlock, build_model, count_parameters
from runner_v02 import get_model_name


def _measure_retention_125(m: torch.nn.Module, task: str, dev: torch.device) -> float | None:
    vocab = 48 if task in MEM_TASKS else 256
    x = torch.randint(0, vocab, (4, 128), device=dev, dtype=torch.long)
    vals = []
    hooks = []

    def hk_ssm(mod: SelectiveSSMBlock, inp, outp) -> None:
        with torch.no_grad():
            h = mod.ln(inp[0])
            u, _ = mod.in_proj(h).chunk(2, dim=-1)
            u = F.silu(mod.dw_conv(u.transpose(1, 2))[..., : inp[0].shape[1]].transpose(1, 2))
            g_mean = (torch.sigmoid(mod.dt_proj(u)) * (-0.5)).mean(dim=-1)
            r = torch.exp(g_mean.float().mean() * 125.0).item()
            vals.append(r)

    def hk_gdn(mod: GatedDeltaNetBlock, inp, outp) -> None:
        with torch.no_grad():
            h = mod.ln(inp[0])
            alpha = torch.sigmoid(mod.a_proj(h)).float().mean().item()
            vals.append(alpha ** 125.0)

    for sub in m.modules():
        if isinstance(sub, SelectiveSSMBlock):
            hooks.append(sub.register_forward_hook(hk_ssm))
        elif isinstance(sub, GatedDeltaNetBlock):
            hooks.append(sub.register_forward_hook(hk_gdn))
    if not hooks:
        return None
    was = m.training
    m.eval()
    try:
        with torch.no_grad():
            _ = m(x)
    finally:
        for h in hooks:
            h.remove()
        m.train(was)
    return float(sum(vals) / len(vals)) if vals else None


def main() -> None:
    out_p = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "preflight_cuda_wave5.json"
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    specs = [
        # W5A: S_mem_bij* SlowDecay vs fast-decay baselines
        ("S_mem_bij4", 47, "base", 64, 128),
        ("S_mem_bij4", 48, "base", 64, 128),
        ("S_mem_bij4", 49, "base", 64, 128),
        ("S_mem_bij4", 50, "base", 64, 128),
        ("S_mem_bij8", 49, "base", 64, 128),
        ("S_mem_bij16", 48, "base", 64, 128),
        ("S_mem_bij4", 16, "base", 64, 128),
        ("S_mem_bij4", 27, "base", 64, 128),
        # W5B: Byte-task causality + VRAM + FLOPs
        ("W512", 47, "base", 32, 512),
        ("W512", 48, "base", 32, 512),
        ("W512", 49, "base", 32, 512),
        ("W2048", 47, "base", 8, 2048),
        ("W2048", 48, "base", 8, 2048),
        ("W2048", 49, "base", 8, 2048),
    ]
    if dev.type == "cuda":
        torch.cuda.init()
        _ = torch.empty(1, device=dev)
    rows = []
    for task, mid, scale, bs, seq_len in specs:
        if dev.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(0)
        torch.manual_seed(0)
        m = build_model(mid, task, scale=scale).to(dev)
        is_mem = task in MEM_TASKS
        vocab = 48 if is_mem else 256
        n_out = 4 if task == "S_mem_bij4" else (8 if task == "S_mem_bij8" else (16 if is_mem else 256))
        ret125 = _measure_retention_125(m, task, dev)

        x = torch.randint(0, vocab, (bs, seq_len), device=dev, dtype=torch.long)
        y = torch.randint(0, n_out, (bs,) if is_mem else (bs, seq_len), device=dev, dtype=torch.long)
        x_rec = x[:2] if task == "W2048" else x
        rec = verify_flop_reconciliation(m, x_rec, tol=0.02)

        opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            logits = m(x)
            loss = F.cross_entropy(logits, y) if is_mem else F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1))
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0).item())
        opt.step()
        peak_gb = (torch.cuda.max_memory_allocated(dev) / (1024**3)) if dev.type == "cuda" else 0.0

        m.eval()
        causal_diff = None
        causal_ok = True
        if not is_mem:
            t_c = 64
            x1 = torch.randint(0, vocab, (1, t_c), device=dev, dtype=torch.long)
            x2 = x1.clone()
            x2[0, t_c // 2 :] = (x2[0, t_c // 2 :] + 17) % vocab
            with torch.no_grad():
                causal_diff = float((m(x1)[:, : t_c // 2] - m(x2)[:, : t_c // 2]).abs().max().item())
                causal_ok = causal_diff < 1e-4

        ret_ok = True
        if mid in (47, 48, 49, 50) and ret125 is not None:
            ret_ok = 0.15 <= ret125 <= 0.50
        elif mid in (16, 27) and ret125 is not None:
            ret_ok = ret125 < 1e-6

        pc = count_parameters(m)
        bf16_ok = bool(torch.isfinite(loss).item() and torch.isfinite(torch.tensor(gn)).item())
        vram_ok = peak_gb < 18.0
        row = {
            "task": task, "model_id": mid, "model": get_model_name(mid), "scale": scale,
            "batch_size": bs, "seq_len": seq_len,
            "params_total": pc["total"], "params_active": pc["active"],
            "rel_err_pct": round(rec["rel_err"] * 100.0, 4),
            "passed_2pct": bool(rec["passed_2pct_gate"]),
            "bf16_step_ok": bf16_ok,
            "causal_ok": causal_ok,
            "causal_max_diff": causal_diff,
            "peak_vram_gb": round(peak_gb, 3),
            "vram_under_18gb": vram_ok,
            "retention_125": round(ret125, 6) if ret125 is not None else None,
            "retention_gate_ok": ret_ok,
        }
        rows.append(row)
        r_str = f"{ret125:.4f}" if ret125 is not None else "n/a"
        print(f"  OK {task:11s} {mid:2d} {row['model']:15s} P={pc['total']/1e6:4.2f}M err={row['rel_err_pct']:.4f}% vram={row['peak_vram_gb']:.2f}G ret125={r_str}({ret_ok}) bf16={bf16_ok} causal={causal_ok}", flush=True)
        del m, opt, x, y, logits, loss, x_rec

    rep = {
        "device": str(dev),
        "all_passed_2pct": all(r["passed_2pct"] for r in rows),
        "all_bf16_ok": all(r["bf16_step_ok"] for r in rows),
        "all_causal_ok": all(r["causal_ok"] for r in rows),
        "all_vram_ok": all(r["vram_under_18gb"] for r in rows),
        "all_retention_ok": all(r["retention_gate_ok"] for r in rows),
        "results": rows,
    }
    out_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"Saved {out_p} | gates: 2%={rep['all_passed_2pct']} bf16={rep['all_bf16_ok']} causal={rep['all_causal_ok']} vram={rep['all_vram_ok']} ret={rep['all_retention_ok']}")
    if not all(rep[k] for k in ("all_passed_2pct", "all_bf16_ok", "all_causal_ok", "all_vram_ok", "all_retention_ok")):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
