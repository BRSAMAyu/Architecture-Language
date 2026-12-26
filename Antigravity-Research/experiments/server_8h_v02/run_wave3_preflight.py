#!/usr/bin/env python3
"""CUDA BF16 + <2% FLOP + causality + peak VRAM (<18 GiB) preflight for Wave 3."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from flop_accounting_v02 import verify_flop_reconciliation
from models_v02 import build_model, count_parameters
from runner_v02 import get_model_name


def main() -> None:
    out_p = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "preflight_cuda_wave3.json"
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    specs = [
        # W3A: S_mem_v2 new models
        ("S_mem_v2", 42, "base", 64, 128),
        ("S_mem_v2", 43, "base", 64, 128),
        ("S_mem_v2", 44, "base", 64, 128),
        # W3B: Modern-TF & Modern-MoE on W512 & W_Med
        ("W512", 45, "base", 32, 512),
        ("W512", 46, "base", 32, 512),
        ("W_Med", 45, "med", 32, 512),
        ("W_Med", 46, "med", 32, 512),
        # W3C: Chinchilla scales (tiny, med RNN, large)
        ("W512", 11, "tiny", 32, 512),
        ("W512", 13, "tiny", 32, 512),
        ("W512", 16, "tiny", 32, 512),
        ("W512", 29, "tiny", 32, 512),
        ("W512", 45, "tiny", 32, 512),
        ("W512", 11, "med", 32, 512),
        ("W512", 11, "large", 32, 512),
        ("W512", 13, "large", 32, 512),
        ("W512", 16, "large", 32, 512),
        ("W512", 29, "large", 32, 512),
        ("W512", 45, "large", 32, 512),
        # W3D: W2048 context scaling (bs=8)
        ("W2048", 11, "base", 8, 2048),
        ("W2048", 13, "base", 8, 2048),
        ("W2048", 14, "base", 8, 2048),
        ("W2048", 27, "base", 8, 2048),
        ("W2048", 45, "base", 8, 2048),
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
        vocab = 48 if task == "S_mem_v2" else 256
        n_out = 16 if task == "S_mem_v2" else 256
        x = torch.randint(0, vocab, (bs, seq_len), device=dev, dtype=torch.long)
        y = torch.randint(0, n_out, (bs,) if task == "S_mem_v2" else (bs, seq_len), device=dev, dtype=torch.long)
        # Keep reconciliation fast for W2048 by checking with exact bs=2, full T=2048 if needed
        x_rec = x[:2] if task == "W2048" else (x[:2] if scale == "large" else x)
        rec = verify_flop_reconciliation(m, x_rec, tol=0.02)

        opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            logits = m(x)
            loss = F.cross_entropy(logits, y) if task == "S_mem_v2" else F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1))
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0).item())
        opt.step()
        peak_gb = (torch.cuda.max_memory_allocated(dev) / (1024**3)) if dev.type == "cuda" else 0.0

        m.eval()
        t_c = 64 if seq_len >= 64 else seq_len
        x1 = torch.randint(0, vocab, (1, t_c), device=dev, dtype=torch.long)
        x2 = x1.clone()
        x2[0, t_c // 2 :] = (x2[0, t_c // 2 :] + 17) % vocab
        with torch.no_grad():
            if task == "S_mem_v2":
                # S_mem_v2 readout is final pos t=127; causality check is on byte tasks
                causal_diff = None
                causal_ok = True
            else:
                causal_diff = float((m(x1)[:, : t_c // 2] - m(x2)[:, : t_c // 2]).abs().max().item())
                causal_ok = causal_diff < 1e-4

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
        }
        rows.append(row)
        print(f"  OK {task:8s} {scale:5s} {mid:2d} {row['model']:12s} P={pc['total']/1e6:5.2f}M err={row['rel_err_pct']:.4f}% vram={row['peak_vram_gb']:.2f}G bf16={bf16_ok} causal={causal_ok}", flush=True)
        del m, opt, x, y, logits, loss, x_rec

    rep = {
        "device": str(dev),
        "all_passed_2pct": all(r["passed_2pct"] for r in rows),
        "all_bf16_ok": all(r["bf16_step_ok"] for r in rows),
        "all_causal_ok": all(r["causal_ok"] for r in rows),
        "all_vram_ok": all(r["vram_under_18gb"] for r in rows),
        "results": rows,
    }
    out_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"Saved {out_p} | gates: 2%={rep['all_passed_2pct']} bf16={rep['all_bf16_ok']} causal={rep['all_causal_ok']} vram={rep['all_vram_ok']}")
    if not (rep["all_passed_2pct"] and rep["all_bf16_ok"] and rep["all_causal_ok"] and rep["all_vram_ok"]):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
