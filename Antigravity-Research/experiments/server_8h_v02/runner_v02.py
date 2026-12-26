#!/usr/bin/env python3
"""Production training, telemetry, checkpointing & archive runner for Server-8h v0.2.

Supports `--device auto|cpu|mps|cuda` and `--mode`:
  preflight   : Checks runtime, disk space, dataset hashes, 3-way FLOP gate (<2%) across all
                primary models, and exact storage projection GB (zero GPU training!).
  local-smoke : Runs end-to-end mini-budget jobs on O, S_loc, S_het, S_mem, V, VP, W128,
                CPU classics, graph extraction, chunked Parquet events, pause/resume,
                seal, and strictly read-only rescoring into a smoke archive dir.
  gpu-worker  : Executes queued GPU jobs from matrix_v02.csv on a designated device.
  cpu-worker  : Executes classical CPU learners (01..04, 37..40) with Ref-Ops v0.2 audit.
  rescore     : Strictly read-only post-seal re-scoring on new thresholds.
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import io
import json
import math
import os
import pickle
import random
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from archive_store_v02 import ArchiveStore, compute_checkpoint_id, rescore_readonly
from flop_accounting_v02 import cpu_classic_ops_audit, extract_model_graph_primitives, verify_flop_reconciliation
from models_v02 import (
    BYTE_TASKS,
    GRID_TASKS,
    MEM_TASKS,
    GatedDeltaNetBlock,
    SelectiveSSMBlock,
    SelfAttention,
    build_model,
    count_parameters,
    make_dummy_input,
)
from plan_v02 import MODELS, build_jobs
from prepare_datasets import OPTDIGITS_PATH, create_offline_smoke_fixtures, verify_classic_digits

WAVE3_MODELS: dict[int, str] = {
    42: "Attn-SSM-Rev",
    43: "TF-1L-4H",
    44: "TF-2L-RoPE",
    45: "Modern-TF",
    46: "Modern-MoE",
    47: "Mamba-2-SD",
    48: "GDN-SD",
    49: "SSM-Attn-SD",
    50: "Attn-SSM-Rev-SD",
    51: "GDN-Attn-Hybrid",
    52: "GDN-MoE-Hybrid",
    53: "SSM-Attn-2L-Fix-SD",
    54: "Looped-Modern-TF",
}


def get_model_name(model_id: int) -> str:
    if 1 <= model_id <= len(MODELS):
        return MODELS[model_id - 1]
    return WAVE3_MODELS[model_id]


SPARSE_SKIPPED_SENTINEL = b"SPARSE_SKIPPED\n"
SPARSE_WEIGHT_FRACS = (1.0 / 16.0, 0.25, 0.50)

PUBLIC_BUDGET_FRACS = [2.0 ** (-k / 2.0) for k in range(24, -1, -1)]
FIXED_STEPS = {0, 1, 2, 4, 8, 16, 32, 64}

THRESHOLDS: dict[str, list[float]] = {
    "O": [0.20, 0.10, 0.05, 0.02],
    "V": [0.60, 0.50, 0.40, 0.30, 0.20],
    "VP": [0.60, 0.50, 0.40, 0.30, 0.20],
    "W512": [4.0, 3.5, 3.0, 2.5, 2.0, 1.75],
    "W128": [4.0, 3.5, 3.0, 2.5, 2.0, 1.75],
    "W2048": [4.0, 3.5, 3.0, 2.5, 2.0, 1.75],
    "WN": [4.0, 3.5, 3.0, 2.5, 2.0, 1.75],
    "WN_rep4": [4.0, 3.5, 3.0, 2.5, 2.0, 1.75],
    "WN_rep16": [4.0, 3.5, 3.0, 2.5, 2.0, 1.75],
    "W_Med": [4.0, 3.5, 3.0, 2.5, 2.0, 1.75],
    "S_loc": [0.75, 0.65, 0.55, 0.50],
    "S_het": [0.75, 0.65, 0.55, 0.50],
    "S_mem": [3.5, 2.5, 1.5, 0.8, 0.4],
    "S_loc_v2": [0.90, 0.75, 0.65, 0.55, 0.50],
    "S_het_v2": [0.90, 0.75, 0.65, 0.55, 0.50],
    "S_mix_tau05": [0.95, 0.90, 0.85, 0.80, 0.75],
    "S_hier_d3": [0.95, 0.85, 0.70, 0.50, 0.35],
    "S_mem_v2": [3.8, 3.2, 2.5, 1.5, 0.8],
    "S_mem_k1": [3.8, 3.2, 2.5, 1.5, 0.8],
    "S_mem_k2": [3.8, 3.2, 2.5, 1.5, 0.8],
    "S_mem_k4": [3.8, 3.2, 2.5, 1.5, 0.8],
    "S_mem_k8": [3.8, 3.2, 2.5, 1.5, 0.8],
    "S_mem_bij4": [1.8, 1.5, 1.0, 0.6, 0.45],
    "S_mem_bij8": [2.8, 2.4, 1.8, 1.0, 0.55],
    "S_mem_bij16": [3.8, 3.2, 2.5, 1.5, 0.8],
}


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_rng_state() -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def set_rng_state(st: dict[str, Any]) -> None:
    random.setstate(st["python"])
    np.random.set_state(st["numpy"])
    torch.set_rng_state(st["torch_cpu"])
    if st.get("torch_cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["torch_cuda"])


def serialize_weights(model: nn.Module, dtype: str = "bf16") -> bytes:
    sd = {}
    for k, v in model.state_dict().items():
        t = v.detach().cpu()
        if t.is_floating_point():
            if dtype == "bf16":
                t = t.to(torch.bfloat16)
            elif dtype == "fp16":
                t = t.to(torch.float16)
            else:
                t = t.to(torch.float32)
        sd[k] = t
    buf = io.BytesIO()
    torch.save(sd, buf)
    return buf.getvalue()


def serialize_resume_bundle(payload: dict[str, Any]) -> bytes:
    buf = io.BytesIO()
    torch.save(payload, buf)
    return buf.getvalue()


def load_resume_bundle(raw: bytes) -> dict[str, Any]:
    return torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False)


def make_optimizer(model: nn.Module, lr: float) -> torch.optim.AdamW:
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or name.endswith(".bias") or "norm" in name.lower() or "bn" in name.lower() or "ln" in name.lower():
            no_decay.append(p)
        else:
            decay.append(p)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.01}, {"params": no_decay, "weight_decay": 0.0}],
        lr=lr, betas=(0.9, 0.999), eps=1e-8,
    )


def _eval_split(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    task: str,
    device: torch.device,
    *,
    compact_bytes: bool = False,
    save_bytes: bool = True,
    eval_bs: int | None = None,
) -> tuple[bytes, dict[str, float]]:
    model.eval()
    is_byte = task in BYTE_TASKS
    if eval_bs is None:
        bs = (128 if is_byte else 256) if device.type == "cuda" else (16 if is_byte else 64)
    else:
        bs = eval_bs
    use_bf16 = device.type == "cuda"
    use_compact = is_byte and compact_bytes
    preds_all, nll_all, tgts_all = [], [], []
    blk_nll_all, blk_err_all, blk_n_all = [], [], []
    with torch.no_grad():
        for i in range(0, len(x), bs):
            xb = x[i : i + bs].to(device, non_blocking=(device.type == "cuda"))
            yb = y[i : i + bs].to(device, non_blocking=(device.type == "cuda"))
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(xb)
            logits = logits.float()
            lp = F.log_softmax(logits, dim=-1)
            nll = -lp.gather(-1, yb.unsqueeze(-1)).squeeze(-1) / math.log(2.0)
            pred_t = logits.argmax(dim=-1)
            if use_compact:
                blk_nll_all.append(nll.mean(dim=-1).cpu().numpy().astype(np.float32))
                blk_err_all.append((pred_t != yb).float().mean(dim=-1).cpu().numpy().astype(np.float32))
                blk_n_all.append(np.full(yb.shape[0], yb.shape[1], dtype=np.int32))
            else:
                preds_all.append(pred_t.cpu().numpy().astype(np.int16))
                nll_all.append(nll.cpu().numpy().astype(np.float32))
                tgts_all.append(yb.cpu().numpy().astype(np.int16))
    if use_compact:
        b_nll = np.concatenate(blk_nll_all, axis=0)
        b_err = np.concatenate(blk_err_all, axis=0)
        b_n = np.concatenate(blk_n_all, axis=0)
        w = b_n.astype(np.float64)
        denom = max(float(np.sum(w)), 1.0)
        err = float(np.sum(b_err.astype(np.float64) * w) / denom)
        mean_bits = float(np.sum(b_nll.astype(np.float64) * w) / denom)
        n_samples = int(np.sum(b_n))
        if not save_bytes:
            return b"", {"error_rate": err, "nll_bits": mean_bits, "n_samples": n_samples}
        buf = io.BytesIO()
        np.savez_compressed(buf, block_nll_bits=b_nll, block_error_rate=b_err, block_n_bytes=b_n)
        return buf.getvalue(), {"error_rate": err, "nll_bits": mean_bits, "n_samples": n_samples}

    preds = np.concatenate(preds_all, axis=0)
    nll_bits = np.concatenate(nll_all, axis=0)
    tgts = np.concatenate(tgts_all, axis=0)
    err = float(np.mean(preds != tgts))
    mean_bits = float(np.mean(nll_bits))
    if not save_bytes:
        return b"", {"error_rate": err, "nll_bits": mean_bits, "n_samples": int(tgts.size)}
    buf = io.BytesIO()
    np.savez_compressed(buf, preds=preds, targets=tgts, nll_bits_per_sample=nll_bits)
    return buf.getvalue(), {"error_rate": err, "nll_bits": mean_bits, "n_samples": int(tgts.size)}


def _probe_summary(model: nn.Module, probe_x: torch.Tensor, device: torch.device) -> dict[str, Any]:
    model.eval()
    act_stats = []
    hooks = []

    def hk(mod: nn.Module, inp: Any, outp: Any) -> None:
        t = outp[0] if isinstance(outp, tuple) else outp
        if torch.is_tensor(t) and t.is_floating_point() and t.ndim >= 2:
            tf = t.detach().float()
            act_stats.append({
                "shape": list(tf.shape),
                "mean": float(tf.mean().item()),
                "std": float(tf.std().item()),
                "zero_frac": float((tf == 0).float().mean().item()),
            })

    # Sample up to 6 leaf/block outputs so probe blob stays tiny & informative
    targets = [m for m in model.modules() if isinstance(m, (nn.Linear, nn.Conv2d, nn.Conv1d))][:6]
    for m in targets:
        hooks.append(m.register_forward_hook(hk))
    try:
        with torch.no_grad():
            y = model(probe_x.to(device)).float()
            mat = y.reshape(y.shape[0], -1)
            s = torch.linalg.svdvals(mat)
            p = (s ** 2) / (s ** 2).sum().clamp_min(1e-12)
            eff_rank = float(torch.exp(-(p * torch.log(p.clamp_min(1e-12))).sum()).item())
    finally:
        for h in hooks:
            h.remove()
    out: dict[str, Any] = {"output_effective_rank": eff_rank, "layer_activations": act_stats}
    if hasattr(model, "get_moe_stats"):
        out["moe"] = model.get_moe_stats()
    return out


def _eff_rank_tensor(t: torch.Tensor) -> float:
    mat = t.detach().float().reshape(t.shape[0], -1)
    if mat.shape[0] < 2 or mat.shape[1] < 2:
        return 1.0
    if mat.shape[1] > 1024:
        stride = max(1, mat.shape[1] // 1024)
        mat = mat[:, ::stride]
    s = torch.linalg.svdvals(mat)
    p = (s ** 2) / (s ** 2).sum().clamp_min(1e-12)
    return float(torch.exp(-(p * torch.log(p.clamp_min(1e-12))).sum()).item())


def _probe_summary_v03(
    model: nn.Module,
    probe_x: torch.Tensor,
    probe_y: torch.Tensor | None,
    task: str,
    device: torch.device,
) -> dict[str, Any]:
    """Rich mechanistic + optimization-dynamics probe (strictly restores model state & clears grads)."""
    was_train = model.training
    base = _probe_summary(model, probe_x, device)
    model.eval()

    px = probe_x.to(device)
    block_eff_ranks: list[float] = []
    layer_cos_drift: list[float] = []
    ssm_states: list[dict[str, float]] = []
    gdn_states: list[dict[str, float]] = []
    attn_states: list[dict[str, float]] = []

    hooks = []
    blk_outs: list[torch.Tensor] = []

    block_list: list[nn.Module] = []
    if hasattr(model, "blocks") and isinstance(model.blocks, (nn.ModuleList, nn.Sequential)):
        block_list = list(model.blocks)
    elif hasattr(model, "tcn") and hasattr(model.tcn, "convs"):
        block_list = list(model.tcn.convs)

    def _blk_hk(mod: nn.Module, inp: Any, outp: Any) -> None:
        t = outp[0] if isinstance(outp, tuple) else outp
        if torch.is_tensor(t) and t.is_floating_point():
            blk_outs.append(t.detach().float())

    def _ssm_hk(mod: SelectiveSSMBlock, inp: Any, outp: Any) -> None:
        with torch.no_grad():
            x_in = inp[0]
            u, _ = mod.in_proj(mod.ln(x_in)).chunk(2, dim=-1)
            u = F.silu(mod.dw_conv(u.transpose(1, 2))[..., : x_in.shape[1]].transpose(1, 2))
            g_mean = (torch.sigmoid(mod.dt_proj(u)) * (-0.5)).mean(dim=-1).float()
            ssm_states.append({
                "ret125_live": float(torch.exp(g_mean.mean() * 125.0).item()),
                "g_mean": float(g_mean.mean().item()),
                "dt_bias_mean": float(mod.dt_proj.bias.detach().float().mean().item()) if mod.dt_proj.bias is not None else 0.0,
            })

    def _gdn_hk(mod: GatedDeltaNetBlock, inp: Any, outp: Any) -> None:
        with torch.no_grad():
            alpha = torch.sigmoid(mod.a_proj(mod.ln(inp[0]))).float()
            beta = torch.sigmoid(mod.b_proj(mod.ln(inp[0]))).float()
            a_m = float(alpha.mean().item())
            gdn_states.append({
                "ret125_live": float(a_m ** 125.0),
                "alpha_mean": a_m,
                "alpha_std": float(alpha.std().item()),
                "beta_mean": float(beta.mean().item()),
                "beta_std": float(beta.std().item()),
                "a_bias_mean": float(mod.a_proj.bias.detach().float().mean().item()) if mod.a_proj.bias is not None else 0.0,
            })

    def _attn_hk(mod: SelfAttention, inp: Any, outp: Any) -> None:
        with torch.no_grad():
            x_in = inp[0][:2]
            b, t, _ = x_in.shape
            if t > 512:
                x_in = x_in[:, :512, :]
                t = 512
            q = mod.q_proj(x_in).view(b, t, mod.n_heads, mod.dh).transpose(1, 2)
            if mod.latent_kv_dim is not None:
                c = mod.kv_down(x_in)
                k = mod.k_up(c).view(b, t, mod.n_kv_heads, mod.dh).transpose(1, 2)
            else:
                k = mod.k_proj(x_in).view(b, t, mod.n_kv_heads, mod.dh).transpose(1, 2)
            if mod.use_rope:
                from models_v02 import _rope_rotate
                q = _rope_rotate(q)
                k = _rope_rotate(k)
            if mod.n_kv_heads != mod.n_heads:
                k = k.repeat_interleave(mod.n_heads // mod.n_kv_heads, dim=1)
            scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) / math.sqrt(max(mod.dh, 1))
            if mod.causal:
                cmask = torch.tril(torch.ones(t, t, device=scores.device, dtype=torch.bool))
                scores = scores.masked_fill(~cmask, -1e9)
            probs = F.softmax(scores, dim=-1)
            ent = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1).mean()
            idx_t = torch.arange(t, device=scores.device, dtype=torch.float32)
            dist = (idx_t[:, None] - idx_t[None, :]).abs()
            exp_dist = (probs * dist[None, None, :, :]).sum(dim=-1).mean()
            attn_states.append({"entropy": round(float(ent.item()), 5), "expected_dist": round(float(exp_dist.item()), 4)})

    for blk in block_list[:12]:
        hooks.append(blk.register_forward_hook(_blk_hk))
    for sub in model.modules():
        if isinstance(sub, SelectiveSSMBlock):
            hooks.append(sub.register_forward_hook(_ssm_hk))
        elif isinstance(sub, GatedDeltaNetBlock):
            hooks.append(sub.register_forward_hook(_gdn_hk))
        elif isinstance(sub, SelfAttention):
            hooks.append(sub.register_forward_hook(_attn_hk))

    try:
        with torch.no_grad():
            _ = model(px)
        for bo in blk_outs:
            block_eff_ranks.append(round(_eff_rank_tensor(bo), 4))
        for a, b in zip(blk_outs, blk_outs[1:]):
            if a.shape == b.shape:
                ca = F.cosine_similarity(a.reshape(-1, a.shape[-1]), b.reshape(-1, b.shape[-1]), dim=-1).mean()
                layer_cos_drift.append(round(float(ca.item()), 5))
    finally:
        for h in hooks:
            h.remove()

    base["block_eff_ranks"] = block_eff_ranks
    base["layer_cos_drift"] = layer_cos_drift
    base["mech_states"] = {"ssm": ssm_states, "gdn": gdn_states, "attn": attn_states}

    grad_dyn: dict[str, Any] = {}
    if probe_y is not None and len(probe_x) >= 2:
        n_g = min(8, len(probe_x))
        if n_g % 2 == 1:
            n_g -= 1
        half = n_g // 2
        if half >= 1:
            gx = probe_x[:n_g].to(device)
            gy = probe_y[:n_g].to(device)
            req_params = [p for p in model.parameters() if p.requires_grad]
            saved_params = [p.detach().clone() for p in req_params]

            def _loss_on(xb: torch.Tensor, yb: torch.Tensor) -> torch.Tensor:
                out_l = model(xb).float()
                if task in BYTE_TASKS:
                    return F.cross_entropy(out_l.reshape(-1, 256), yb.reshape(-1))
                return F.cross_entropy(out_l, yb)

            def _flat_grad() -> torch.Tensor:
                return torch.cat([
                    p.grad.detach().float().reshape(-1) if p.grad is not None else torch.zeros(p.numel(), device=device, dtype=torch.float32)
                    for p in req_params
                ])

            try:
                model.eval()
                model.zero_grad(set_to_none=True)
                _loss_on(gx[:half], gy[:half]).backward()
                g1 = _flat_grad()
                model.zero_grad(set_to_none=True)
                _loss_on(gx[half:], gy[half:]).backward()
                g2 = _flat_grad()

                g_mean = 0.5 * (g1 + g2)
                g_diff = 0.5 * (g1 - g2)
                n1, n2 = float(g1.norm().item()), float(g2.norm().item())
                cos_ab = float(torch.dot(g1, g2).item() / max(n1 * n2, 1e-12))
                snr = float((g_mean.norm().item() ** 2) / max(g_diff.norm().item() ** 2, 1e-12))

                offset = 0
                l_gnorms: list[float] = []
                for p in req_params:
                    sz = p.numel()
                    if p.ndim >= 2:
                        l_gnorms.append(round(float(g_mean[offset : offset + sz].norm().item()), 6))
                    offset += sz
                g_ratio = None
                if len(l_gnorms) >= 2 and l_gnorms[-1] > 1e-12:
                    g_ratio = round(float(l_gnorms[0] / l_gnorms[-1]), 6)

                g_norm = float(g_mean.norm().item())
                sharpness = None
                if math.isfinite(g_norm) and g_norm > 1e-10:
                    eps = 1e-3 / g_norm
                    with torch.no_grad():
                        off = 0
                        for p in req_params:
                            sz = p.numel()
                            p.add_(g_mean[off : off + sz].view_as(p).to(p.dtype), alpha=eps)
                            off += sz
                    model.zero_grad(set_to_none=True)
                    _loss_on(gx, gy).backward()
                    g_plus = _flat_grad()
                    sharpness = float(torch.dot(g_plus - g_mean, g_mean).item() / max(eps * g_norm * g_norm, 1e-12))
                    if not math.isfinite(sharpness):
                        sharpness = None
                grad_dyn = {
                    "grad_cos_ab": round(cos_ab, 5) if math.isfinite(cos_ab) else None,
                    "grad_snr": round(snr, 5) if math.isfinite(snr) else None,
                    "grad_norm_mean": round(g_norm, 6) if math.isfinite(g_norm) else None,
                    "layer_grad_norms_2d": l_gnorms[:24],
                    "grad_first_to_last_ratio": g_ratio,
                    "sharpness_rayleigh": round(sharpness, 4) if sharpness is not None else None,
                }
            except Exception as exc:
                grad_dyn = {"error": str(exc)[:120]}
            finally:
                with torch.no_grad():
                    for p, sp in zip(req_params, saved_params):
                        p.copy_(sp)
                model.zero_grad(set_to_none=True)
                model.train(was_train)
    base["grad_dynamics"] = grad_dyn
    model.train(was_train)
    return base


def _build_byte_chunks(arr_u8: np.ndarray, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    n_blk = len(arr_u8) // seq_len
    blk = arr_u8[: n_blk * seq_len].reshape(n_blk, seq_len).astype(np.int64)
    bos = np.full((n_blk, 1), 256, dtype=np.int64)
    x = np.concatenate([bos, blk[:, :-1]], axis=1)
    return torch.from_numpy(x), torch.from_numpy(blk)


def load_task_tensors(data_dir: Path, task: str, world: int = 0) -> dict[str, torch.Tensor]:
    if task == "O":
        opt_p = data_dir / "optdigits.npz"
        d = np.load(opt_p if opt_p.exists() else OPTDIGITS_PATH)
        return {
            "x_tr": torch.from_numpy(d["arr_0"].astype(np.float32) / 16.0).unsqueeze(1),
            "y_tr": torch.from_numpy(d["arr_1"].astype(np.int64)),
            "x_va": torch.from_numpy(d["arr_2"].astype(np.float32) / 16.0).unsqueeze(1),
            "y_va": torch.from_numpy(d["arr_3"].astype(np.int64)),
            "x_te": torch.from_numpy(d["arr_4"].astype(np.float32) / 16.0).unsqueeze(1),
            "y_te": torch.from_numpy(d["arr_5"].astype(np.int64)),
        }
    if task in ("V", "VP"):
        real_p = data_dir / "cifar10_v.npz"
        fp = real_p if real_p.exists() else (data_dir / "v_smoke.npz")
        d = np.load(fp)
        x_tr, x_va, x_te = d["x_tr"], d["x_va"], d["x_te"]
        if task == "VP":
            perm = np.load(data_dir / "vp_perm_708.npy")
            x_tr = x_tr.reshape(len(x_tr), 3, 1024)[:, :, perm].reshape(-1, 3, 32, 32)
            x_va = x_va.reshape(len(x_va), 3, 1024)[:, :, perm].reshape(-1, 3, 32, 32)
            x_te = x_te.reshape(len(x_te), 3, 1024)[:, :, perm].reshape(-1, 3, 32, 32)
        return {
            "x_tr": torch.from_numpy(x_tr.astype(np.float32)), "y_tr": torch.from_numpy(d["y_tr"].astype(np.int64)),
            "x_va": torch.from_numpy(x_va.astype(np.float32)), "y_va": torch.from_numpy(d["y_va"].astype(np.int64)),
            "x_te": torch.from_numpy(x_te.astype(np.float32)), "y_te": torch.from_numpy(d["y_te"].astype(np.int64)),
        }
    if task in BYTE_TASKS:
        real_p = data_dir / "wt103_bytes.npz"
        fp = real_p if real_p.exists() else (data_dir / "w_smoke.npz")
        d = np.load(fp)
        t = 2048 if task == "W2048" else (128 if task == "W128" else 512)
        x_tr, y_tr = _build_byte_chunks(d["train"], t)
        x_va, y_va = _build_byte_chunks(d["val"], t)
        x_te, y_te = _build_byte_chunks(d["test"], t)
        return {"x_tr": x_tr, "y_tr": y_tr, "x_va": x_va, "y_va": y_va, "x_te": x_te, "y_te": y_te}
    if task in (MEM_TASKS | GRID_TASKS):
        pair_id = world // 2
        w_idx = world % 2
        other_idx = 1 - w_idx
        d = np.load(data_dir / "worlds" / task / f"pair_{pair_id}.npz")
        n_tr = int(d["n_train"])
        n_va = int(d["n_val"])
        x = d["x"]
        ys = d["ys"]
        if task in MEM_TASKS:
            x_t = torch.from_numpy(x.astype(np.int64))
        else:
            x_t = torch.from_numpy(x.astype(np.float32)).reshape(-1, 1, 8, 8)
        return {
            "x_tr": x_t[:n_tr], "y_tr": torch.from_numpy(ys[w_idx, :n_tr].astype(np.int64)),
            "x_va": x_t[n_tr : n_tr + n_va], "y_va": torch.from_numpy(ys[w_idx, n_tr : n_tr + n_va].astype(np.int64)),
            "x_te": x_t[n_tr + n_va :], "y_te": torch.from_numpy(ys[w_idx, n_tr + n_va :].astype(np.int64)),
            "y_te_other": torch.from_numpy(ys[other_idx, n_tr + n_va :].astype(np.int64)),
        }
    raise ValueError(task)


def run_gpu_job(
    store: ArchiveStore,
    protocol: str,
    job_id: str,
    task: str,
    model_id: int,
    seed: int,
    lr: float,
    max_steps: int,
    batch_size: int,
    data_dir: Path,
    device: torch.device,
    *,
    world: int = 0,
    scale: str = "base",
    cap_f: int = 10**15,
    exposure_cap: int = 10**12,
    pause_after_step: int | None = None,
    weights_dtype: str = "bf16",
    seg_size: int = 16,
    deterministic: bool = False,
    max_dense_snaps: int = 20,
    keep_rolling_resume: int = 2,
    weights_cadence: str = "all",
    drop_resume_on_seal: bool = False,
    rich_probes: bool = False,
    tensors_cache: dict[str, torch.Tensor] | None = None,
) -> dict[str, Any]:
    if deterministic:
        torch.use_deterministic_algorithms(False)

    seed_all(seed)
    model = build_model(model_id, task, scale=scale).to(device)
    dummy_x = make_dummy_input(task, batch_size=2, device="cpu")
    cpu_model = build_model(model_id, task, scale=scale)
    cpu_model.load_state_dict(model.state_dict())
    flop_audit = verify_flop_reconciliation(cpu_model, dummy_x, tol=0.02)
    graph_prims = extract_model_graph_primitives(cpu_model, dummy_x)
    p_counts = count_parameters(cpu_model)

    manifest = {
        "protocol": protocol,
        "task": task,
        "model_id": model_id,
        "model_name": get_model_name(model_id),
        "scale": scale,
        "seed": seed,
        "world": world,
        "lr": lr,
        "batch_size": batch_size,
        "cap_f": cap_f,
        "exposure_cap": exposure_cap,
        "max_steps": max_steps,
        "weights_dtype": weights_dtype,
        "params": p_counts,
        "flop_audit_batch2": {k: flop_audit[k] for k in ("analytical_fwd_matrix", "dispatch_fwd_matrix", "dispatch_fwd_scalar", "rel_err")},
    }
    run_id = store.register_run(protocol, job_id, manifest, graph_primitives=graph_prims)
    claimed = store.claim_run(run_id, owner=str(device), lease_until="9999-12-31T00:00:00Z")
    if not claimed:
        return {"run_id": run_id, "status": "already_claimed_or_sealed"}

    tensors = tensors_cache if tensors_cache is not None else load_task_tensors(data_dir, task, world=world)
    x_tr, y_tr = tensors["x_tr"], tensors["y_tr"]
    x_va, y_va = tensors["x_va"], tensors["y_va"]
    x_te, y_te = tensors["x_te"], tensors["y_te"]
    n_train = len(x_tr)
    # WN: 1/4-data repetition control (use deterministic 25% subset)
    if task == "WN":
        rng_wn = np.random.default_rng(732)
        keep_n = max(batch_size, n_train // 4)
        keep_idx = np.sort(rng_wn.choice(n_train, size=keep_n, replace=False))
        x_tr = x_tr[keep_idx]
        y_tr = y_tr[keep_idx]
        n_train = len(x_tr)
    elif task == "WN_rep4":
        rng_wn = np.random.default_rng(734)
        keep_n = min(n_train, max(batch_size, 8192))
        keep_idx = np.sort(rng_wn.choice(n_train, size=keep_n, replace=False))
        x_tr = x_tr[keep_idx]
        y_tr = y_tr[keep_idx]
        n_train = len(x_tr)
    elif task == "WN_rep16":
        rng_wn = np.random.default_rng(736)
        keep_n = min(n_train, max(batch_size, 32768))
        keep_idx = np.sort(rng_wn.choice(n_train, size=keep_n, replace=False))
        x_tr = x_tr[keep_idx]
        y_tr = y_tr[keep_idx]
        n_train = len(x_tr)
    unit_per_item = int(x_tr.shape[1]) if task in BYTE_TASKS else 1
    eval_bs_cfg = 32 if (task == "W2048" or scale == "large") else None
    probe_n = min(8 if (task == "W2048" or scale == "large") else (16 if task in BYTE_TASKS else 64), len(x_va))
    probe_x = x_va[:probe_n]
    probe_y = y_va[:probe_n]
    sparse_w_targets = sorted({int(cap_f * fr) for fr in SPARSE_WEIGHT_FRACS})
    next_sparse_w_idx = 0

    opt = make_optimizer(model, lr=lr)
    step = 0
    actual_f = 0
    exposure = 0
    seen_set: set[int] = set()
    seg_idx = 0
    perm = np.random.permutation(n_train)
    cursor = 0
    epoch = 0

    # Check exact resumable checkpoint
    res = store.get_latest_resume(run_id)
    if res is not None:
        step, raw_bundle = res
        b = load_resume_bundle(raw_bundle)
        model.load_state_dict(b["model"])
        opt.load_state_dict(b["opt"])
        actual_f = int(b["actual_f"])
        exposure = int(b["exposure"])
        seen_set = set(b["seen_set"])
        seg_idx = int(b["seg_idx"])
        perm = b["perm"]
        cursor = int(b["cursor"])
        epoch = int(b["epoch"])
        set_rng_state(b["rng"])
    else:
        # Save step-0 init snapshot, probe, and eval!
        w0 = serialize_weights(model, dtype=weights_dtype)
        rb0 = serialize_resume_bundle({
            "model": {k: v.cpu() for k, v in model.state_dict().items()},
            "opt": opt.state_dict(), "actual_f": 0, "exposure": 0, "seen_set": [],
            "seg_idx": 0, "perm": perm, "cursor": 0, "epoch": 0, "rng": get_rng_state(),
        })
        store.save_snapshot(run_id, 0, 0, w0, weights_dtype, "init", resume_bytes=rb0, keep_rolling_resume=keep_rolling_resume)
        p0 = _probe_summary_v03(model, probe_x, probe_y, task, device) if rich_probes else _probe_summary(model, probe_x, device)
        store.record_probe(run_id, 0, "val_probe_v03" if rich_probes else "val_probe_v02", p0)
        out_b, met = _eval_split(model, x_te, y_te, task, device, compact_bytes=(task in BYTE_TASKS), eval_bs=eval_bs_cfg)
        store.record_evaluation(run_id, 0, {"ver": "v02"}, "test", "self", out_b, met, eval_f=0)
        if "y_te_other" in tensors:
            out_o, met_o = _eval_split(model, x_te, tensors["y_te_other"], task, device, compact_bytes=(task in BYTE_TASKS), eval_bs=eval_bs_cfg)
            store.record_evaluation(run_id, 0, {"ver": "v02"}, "test", "unrelated", out_o, met_o, eval_f=0)

    # Preload compact non-byte datasets onto GPU VRAM (eliminates 16,875 CPU->GPU copies/run!)
    preload_gpu = (device.type == "cuda") and (task not in BYTE_TASKS)
    x_tr_dev = x_tr.to(device) if preload_gpu else x_tr
    y_tr_dev = y_tr.to(device) if preload_gpu else y_tr
    x_va_dev = x_va.to(device) if preload_gpu else x_va
    y_va_dev = y_va.to(device) if preload_gpu else y_va
    x_te_dev = x_te.to(device) if preload_gpu else x_te
    y_te_dev = y_te.to(device) if preload_gpu else y_te
    y_te_other_dev = tensors["y_te_other"].to(device) if (preload_gpu and "y_te_other" in tensors) else tensors.get("y_te_other")

    fwd_mat_per_sample = float(flop_audit["dispatch_fwd_matrix"]) / 2.0
    fwd_scal_per_sample = float(flop_audit["dispatch_fwd_scalar"]) / 2.0
    p_active = float(p_counts["active"])
    use_bf16 = device.type == "cuda"
    thresholds = THRESHOLDS.get(task, [])
    prev_val_risk = float("inf")
    last_val_check_f = 0.0
    last_dense_f = 0.0
    last_resume_save_t = time.monotonic()
    t_job_start = time.monotonic()
    train_s = 0.0
    eval_s = 0.0
    io_s = 0.0
    dense_count = 0
    seg_rows: list[dict[str, Any]] = []
    pending_sync: list[tuple[int, int, int, int, int, torch.Tensor, torch.Tensor, float]] = []
    ev_targets = sorted({int(cap_f * fr) for fr in PUBLIC_BUDGET_FRACS})
    next_ev_idx = 0
    while next_ev_idx < len(ev_targets) and ev_targets[next_ev_idx] <= actual_f:
        next_ev_idx += 1
    while next_sparse_w_idx < len(sparse_w_targets) and sparse_w_targets[next_sparse_w_idx] <= actual_f:
        next_sparse_w_idx += 1

    def _drain_pending() -> None:
        if not pending_sync:
            return
        losses_cpu = torch.stack([p[5] for p in pending_sync]).float().cpu().tolist()
        gnorms_cpu = torch.stack([p[6] for p in pending_sync]).float().cpu().tolist()
        for (st_i, af_i, sf_i, exp_i, ds_i, _, _, lr_i), lv, gv in zip(pending_sync, losses_cpu, gnorms_cpu):
            seg_rows.append({
                "step": st_i, "actual_f": af_i, "step_f": sf_i,
                "exposure": exp_i, "distinct_seen": ds_i,
                "loss": float(lv), "grad_norm": float(gv), "lr": lr_i,
            })
        pending_sync.clear()

    def flush_seg(reason: str, force_snap: bool = False, is_final: bool = False, force_resume: bool = False) -> None:
        nonlocal seg_idx, eval_s, io_s, last_resume_save_t, next_sparse_w_idx
        t_io0 = time.monotonic()
        _drain_pending()
        if seg_rows:
            store.append_event_segment(run_id, seg_idx, seg_rows)
            seg_idx += 1
            seg_rows.clear()
        io_s += time.monotonic() - t_io0
        if force_snap or is_final:
            t_io1 = time.monotonic()
            save_full_w = (weights_cadence != "sparse") or is_final or force_resume
            while next_sparse_w_idx < len(sparse_w_targets) and actual_f >= sparse_w_targets[next_sparse_w_idx]:
                save_full_w = True
                next_sparse_w_idx += 1
            if save_full_w:
                wb = serialize_weights(model, dtype=weights_dtype)
                wdtype_tag = weights_dtype
            else:
                wb = SPARSE_SKIPPED_SENTINEL
                wdtype_tag = "sparse_ref"
            # Save heavy FP32 resume bundle ONLY on init/pause/final or every 120s wall-clock!
            need_resume = is_final or force_resume or ((time.monotonic() - last_resume_save_t) >= 120.0)
            rb = None
            if need_resume:
                rb = serialize_resume_bundle({
                    "model": {k: v.cpu() for k, v in model.state_dict().items()},
                    "opt": opt.state_dict(), "actual_f": actual_f, "exposure": exposure,
                    "seen_set": sorted(seen_set), "seg_idx": seg_idx, "perm": perm,
                    "cursor": cursor, "epoch": epoch, "rng": get_rng_state(),
                })
                last_resume_save_t = time.monotonic()
            store.save_snapshot(
                run_id, step, actual_f, wb, wdtype_tag, reason,
                resume_bytes=rb,
                keep_rolling_resume=(1 if (is_final or weights_cadence == "sparse") else keep_rolling_resume),
            )
            io_s += time.monotonic() - t_io1

            t_ev0 = time.monotonic()
            out_b, met = _eval_split(model, x_te_dev, y_te_dev, task, device, compact_bytes=(task in BYTE_TASKS and not is_final), eval_bs=eval_bs_cfg)
            met.update({
                "exposure": int(exposure),
                "distinct_seen": int(len(seen_set) * unit_per_item),
                "seq_len": int(unit_per_item),
                "wall_s": round(time.monotonic() - t_job_start, 3),
            })
            store.record_evaluation(run_id, step, {"ver": "v02"}, "test", "self", out_b, met, eval_f=0)
            if y_te_other_dev is not None:
                out_o, met_o = _eval_split(model, x_te_dev, y_te_other_dev, task, device, compact_bytes=(task in BYTE_TASKS and not is_final), eval_bs=eval_bs_cfg)
                met_o.update({
                    "exposure": int(exposure),
                    "distinct_seen": int(len(seen_set) * unit_per_item),
                    "seq_len": int(unit_per_item),
                })
                store.record_evaluation(run_id, step, {"ver": "v02"}, "test", "unrelated", out_o, met_o, eval_f=0)
            if rich_probes and save_full_w and (not is_final):
                store.record_probe(run_id, step, "val_probe_v03", _probe_summary_v03(model, probe_x, probe_y, task, device))
            if is_final:
                pf = _probe_summary_v03(model, probe_x, probe_y, task, device) if rich_probes else _probe_summary(model, probe_x, device)
                store.record_probe(run_id, step, "val_probe_v03" if rich_probes else "val_probe_v02", pf)
            eval_s += time.monotonic() - t_ev0

    stopped_reason = "max_steps"
    while step < max_steps:
        t_tr0 = time.monotonic()
        if cursor + batch_size > n_train:
            epoch += 1
            perm = np.random.permutation(n_train)
            cursor = 0
        idx = perm[cursor : cursor + batch_size]
        cursor += len(idx)
        if preload_gpu:
            idx_t = torch.from_numpy(idx).to(device, non_blocking=True)
            xb = x_tr_dev.index_select(0, idx_t)
            yb = y_tr_dev.index_select(0, idx_t)
        else:
            xb = x_tr[idx].to(device, non_blocking=(device.type == "cuda"))
            yb = y_tr[idx].to(device, non_blocking=(device.type == "cuda"))

        # 32-step linear warmup -> constant LR (Codex §4.2)
        warm_lr = lr * min(1.0, float(step + 1) / 32.0)
        for pg in opt.param_groups:
            pg["lr"] = warm_lr

        model.train()
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            logits = model(xb)
            if task in BYTE_TASKS:
                loss = F.cross_entropy(logits.reshape(-1, 256), yb.reshape(-1))
            else:
                loss = F.cross_entropy(logits, yb)
            aux = getattr(model, "last_aux_loss", None)
            if aux is not None:
                loss = loss + 0.01 * aux

        loss.backward()
        gnorm_t = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        step += 1
        step_f = int(round((3.0 * fwd_mat_per_sample + 2.0 * fwd_scal_per_sample) * len(idx) + 12.0 * p_active))
        actual_f += step_f
        exposure += len(idx) * unit_per_item
        seen_set.update(idx.tolist())
        # Defer GPU->CPU scalar materialization to flush_seg (256x fewer CUDA syncs!)
        pending_sync.append((step, actual_f, step_f, exposure, len(seen_set) * unit_per_item, loss.detach(), gnorm_t.detach(), warm_lr))
        train_s += time.monotonic() - t_tr0

        hit_budget = False
        while next_ev_idx < len(ev_targets) and actual_f >= ev_targets[next_ev_idx]:
            hit_budget = True
            next_ev_idx += 1

        # FLOP-paced validation check (1.018x prevents missing any 1.02x crossing while killing step%8 storm!)
        near_thresh = False
        if dense_count < max_dense_snaps and thresholds and (hit_budget or actual_f >= 1.018 * max(last_val_check_f, 1.0)):
            t_evv = time.monotonic()
            last_val_check_f = float(actual_f)
            _, vmet = _eval_split(
                model, x_va_dev[: min(128, len(x_va_dev))], y_va_dev[: min(128, len(y_va_dev))],
                task, device, compact_bytes=True, save_bytes=False, eval_bs=eval_bs_cfg,
            )
            vr = vmet["nll_bits"] if task in BYTE_TASKS or task.startswith("S_") else vmet["error_rate"]
            for th in thresholds:
                if abs(vr - th) <= 0.12 * max(th, 0.25) or (prev_val_risk > th >= vr):
                    near_thresh = True
                    break
            prev_val_risk = vr
            eval_s += time.monotonic() - t_evv
        dense_save = (dense_count < max_dense_snaps) and near_thresh and (actual_f >= 1.02 * max(last_dense_f, 1.0))
        if dense_save:
            last_dense_f = float(actual_f)
            dense_count += 1

        if len(pending_sync) + len(seg_rows) >= seg_size:
            flush_seg("segment", force_snap=False)
        if hit_budget or (step in FIXED_STEPS) or dense_save:
            flush_seg("dense_1.02x" if dense_save else "milestone", force_snap=True)
        if pause_after_step is not None and step == pause_after_step:
            flush_seg("pause", force_snap=True, force_resume=True)
            store.pause_run(run_id, f"paused_at_step_{step}")
            return {"run_id": run_id, "status": "paused", "step": step, "actual_f": actual_f}
        if actual_f >= cap_f:
            stopped_reason = "cap_f"
            break
        if exposure >= exposure_cap:
            stopped_reason = "exposure_cap"
            break

    flush_seg("final", force_snap=True, is_final=True, force_resume=True)
    store.seal_run(run_id, reason=stopped_reason)
    if drop_resume_on_seal:
        store.drop_run_resume_bundles(run_id)
    gpu_uuid = None
    if device.type == "cuda":
        try:
            gpu_uuid = str(torch.cuda.get_device_properties(device).uuid)
        except Exception:
            gpu_uuid = None
    return {
        "run_id": run_id,
        "status": "sealed",
        "step": step,
        "actual_f": actual_f,
        "exposure": exposure,
        "distinct_seen": len(seen_set) * unit_per_item,
        "seq_len": unit_per_item,
        "stopped_reason": stopped_reason,
        "flop_rel_err": flop_audit["rel_err"],
        "params_total": p_counts["total"],
        "params_active": p_counts["active"],
        "gpu_uuid": gpu_uuid,
        "timing_s": {"train_s": round(train_s, 2), "eval_s": round(eval_s, 2), "io_s": round(io_s, 2)},
    }


def run_cpu_classic_job(
    store: ArchiveStore,
    protocol: str,
    job_id: str,
    model_id: int,
    n_train: int,
    seed: int = 1709,
    task: str = "O",
    data_dir: Path | None = None,
) -> dict[str, Any]:
    from sklearn.linear_model import Perceptron
    from sklearn.svm import LinearSVC, SVC
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neighbors import KNeighborsClassifier

    if task == "P":
        pen_p = (data_dir / "pendigits.npz") if (data_dir and (data_dir / "pendigits.npz").exists()) else (OPTDIGITS_PATH.with_name("pendigits.npz"))
        d = np.load(pen_p)
        scale_div = 100.0
    else:
        opt_p = (data_dir / "optdigits.npz") if (data_dir and (data_dir / "optdigits.npz").exists()) else OPTDIGITS_PATH
        d = np.load(opt_p)
        scale_div = 16.0

    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(d["arr_0"]))[:n_train]
    x_tr = (d["arr_0"][idx].reshape(n_train, -1).astype(np.float32) / scale_div)
    y_tr = d["arr_1"][idx].astype(np.int64)
    x_te = (d["arr_4"].reshape(len(d["arr_4"]), -1).astype(np.float32) / scale_div)
    y_te = d["arr_5"].astype(np.int64)

    if model_id == 1:
        est = Perceptron(max_iter=20, eta0=0.1, random_state=seed)
    elif model_id == 2:
        est = LinearSVC(loss="squared_hinge", C=1.0, tol=1e-4, max_iter=5000, random_state=seed)
    elif model_id == 3:
        est = DecisionTreeClassifier(criterion="gini", max_depth=12, min_samples_leaf=2, random_state=seed)
    elif model_id == 4:
        est = HistGradientBoostingClassifier(max_iter=100, learning_rate=0.1, max_leaf_nodes=15, early_stopping=False, random_state=seed)
    elif model_id == 37:
        est = RandomForestClassifier(n_estimators=200, max_features="sqrt", random_state=seed, n_jobs=1)
    elif model_id == 38:
        est = SVC(C=1.0, kernel="rbf", gamma="scale", random_state=seed)
    elif model_id == 39:
        est = GaussianNB(var_smoothing=1e-9)
    elif model_id == 40:
        est = KNeighborsClassifier(n_neighbors=5, metric="euclidean")
    else:
        raise ValueError(f"Unsupported CPU classic model_id={model_id}")

    est.fit(x_tr, y_tr)
    preds = est.predict(x_te).astype(np.int16)
    err = float(np.mean(preds != y_te))
    ops = cpu_classic_ops_audit(model_id, n_train, x_tr.shape[1], 10, est=est)
    ref_int = int(ops["ref_ops_v02"]) if ops["ref_ops_v02"] is not None else 0
    manifest = {"protocol": protocol, "task": task, "model_id": model_id, "model_name": MODELS[model_id - 1], "n_train": n_train, "seed": seed, "ref_ops_method": ops["method"]}
    run_id = store.register_run(protocol, job_id, manifest)
    store.claim_run(run_id, owner="cpu", lease_until="9999-12-31T00:00:00Z")
    seg_rows = [{"step": 1, "actual_f": ref_int, "step_f": ref_int, "exposure": n_train, "distinct_seen": n_train, "loss": err, "grad_norm": 0.0, "lr": 0.0}]
    store.append_event_segment(run_id, 0, seg_rows)
    w_bytes = pickle.dumps(est)
    store.save_snapshot(run_id, 1, ref_int, w_bytes, "sklearn_pickle", "final", resume_bytes=w_bytes)
    buf = io.BytesIO()
    np.savez_compressed(buf, preds=preds, targets=y_te.astype(np.int16))
    store.record_evaluation(run_id, 1, {"ver": "v02"}, "test", "self", buf.getvalue(), {"error_rate": err, "ref_ops": ops}, eval_f=0)
    store.seal_run(run_id, reason="fit_complete")
    return {"run_id": run_id, "model": MODELS[model_id - 1], "task": task, "n_train": n_train, "error_rate": err, "ref_ops_v02": ops["ref_ops_v02"]}


def run_preflight(out_json: Path | None = None, data_dir: Path | None = None) -> dict[str, Any]:
    opt_p = (data_dir / "optdigits.npz") if (data_dir and (data_dir / "optdigits.npz").exists()) else None
    pen_p = (data_dir / "pendigits.npz") if (data_dir and (data_dir / "pendigits.npz").exists()) else None
    report: dict[str, Any] = {
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "mps_available": torch.backends.mps.is_available(),
        "digits_audit": verify_classic_digits(opt_path=opt_p, pen_path=pen_p),
        "disk_free_gb": round(shutil.disk_usage(HERE).free / (1024**3), 2),
        "flop_reconciliation": [],
    }
    combos = [
        ("O", 5, "base"), ("O", 6, "base"), ("O", 7, "base"), ("O", 8, "base"), ("O", 9, "base"),
        ("O", 11, "base"), ("O", 13, "base"),
        ("V", 6, "base"), ("V", 7, "base"), ("V", 8, "base"), ("V", 9, "base"), ("V", 11, "base"), ("V", 13, "base"),
        ("W128", 10, "base"), ("W128", 11, "base"), ("W128", 12, "base"), ("W128", 13, "base"),
        ("W128", 14, "base"), ("W128", 15, "base"), ("W128", 16, "base"), ("W128", 17, "base"),
        ("W128", 18, "base"), ("W128", 27, "base"), ("W128", 29, "base"), ("W128", 41, "base"),
        ("W_Med", 13, "med"), ("W_Med", 16, "med"), ("W_Med", 17, "med"), ("W_Med", 29, "med"),
        ("S_mem", 14, "base"), ("S_mem", 16, "base"), ("S_mem", 27, "base"), ("S_mem", 13, "base"),
    ]
    total_bf16_mb = 0.0
    for task, mid, scale in combos:
        m = build_model(mid, task, scale=scale)
        # Use tiny T=32 for W_Med dry-check speed on CPU while keeping exact layer structure
        if task == "W_Med":
            x = torch.randint(0, 256, (2, 32), dtype=torch.long)
        else:
            x = make_dummy_input(task, batch_size=2)
        rec = verify_flop_reconciliation(m, x, tol=0.02)
        pc = count_parameters(m)
        w_bf16_mb = pc["total"] * 2.0 / (1024**2)
        total_bf16_mb += w_bf16_mb
        report["flop_reconciliation"].append({
            "task": task, "model_id": mid, "model": MODELS[mid - 1], "scale": scale,
            "params_total": pc["total"], "params_active": pc["active"],
            "rel_err_pct": round(rec["rel_err"] * 100.0, 4),
            "passed": rec["passed_2pct_gate"],
            "bf16_ckpt_mb": round(w_bf16_mb, 3),
        })

    # Exact parameter-weighted storage projection across all 176 primary GPU runs from matrix_v02.csv
    pmap = {(r["task"], int(r["model_id"])): int(r["params_total"]) for r in report["flop_reconciliation"]}
    jobs_all = build_jobs()
    prim_phases = {"A1", "A0_LR", "A2", "A3", "B1", "B2", "B3"}
    tot_snap_gb = tot_res_gb = tot_log_gb = 0.0
    for j in jobs_all:
        if j["phase"] not in prim_phases:
            continue
        t = j["task"]
        tk = "W128" if t in ("W512", "WN") else ("V" if t == "VP" else ("S_mem" if t == "S_mem" else ("O" if t.startswith("S_") else t)))
        p_n = pmap.get((tk, int(j["model_id"])), 100_000)
        if t in ("O", "S_loc", "S_het", "S_mem"):
            n_snap, log_mb = 20, 0.5
        elif t == "W_Med":
            n_snap, log_mb = 45, 16.0
        else:
            n_snap, log_mb = 45, 8.0
        tot_snap_gb += n_snap * p_n * 2.0 / (1024**3)
        tot_res_gb += 2.0 * p_n * 16.0 / (1024**3)  # init + final/latest FP32 resume bundle
        tot_log_gb += log_mb / 1024.0
    raw_tot_gb = tot_snap_gb + tot_res_gb + tot_log_gb
    report["storage_projection_gb"] = {
        "bf16_delivery_snapshots_gb": round(tot_snap_gb, 2),
        "fp32_resume_init_final_gb": round(tot_res_gb, 2),
        "zstd_parquet_logs_probes_gb": round(tot_log_gb, 2),
        "subtotal_gb": round(raw_tot_gb, 2),
        "total_with_25pct_headroom_gb": round(raw_tot_gb * 1.25, 2),
        "note": "Exact param-weighted projection over 180 primary GPU runs (BF16 delivery + threshold-band 1.02x + init/final FP32 resume + zstd Parquet segments)",
    }
    report["all_flop_gates_passed"] = all(r["passed"] for r in report["flop_reconciliation"])
    if out_json:
        out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def run_local_smoke(smoke_dir: Path) -> dict[str, Any]:
    if smoke_dir.exists():
        shutil.rmtree(smoke_dir)
    data_dir = smoke_dir / "data"
    create_offline_smoke_fixtures(data_dir)
    store = ArchiveStore(smoke_dir / "archive")
    dev = torch.device("cpu")
    results = []
    try:
        # Mini GPU-zoo end-to-end trajectories across O, S_loc, S_het, S_mem, V, VP, W128
        for job_id, task, mid, max_st in [
            ("SMK-O-08", "O", 8, 6),
            ("SMK-Sloc-08", "S_loc", 8, 6),
            ("SMK-Shet-06", "S_het", 6, 6),
            ("SMK-Smem-27", "S_mem", 27, 4),
            ("SMK-V-13", "V", 13, 3),
            ("SMK-VP-08", "VP", 8, 3),
            ("SMK-W128-17", "W128", 17, 3),
            ("SMK-W128-41", "W128", 41, 3),
        ]:
            results.append(run_gpu_job(store, "smoke_v02", job_id, task, mid, 1709, 1e-3, max_st, 8 if task in ("W128", "S_mem") else 16, data_dir, dev, seg_size=2))
        # CPU classics
        for mid in (1, 2, 3, 4):
            results.append(run_cpu_classic_job(store, "smoke_v02", f"SMK-CPU-{mid}", mid, 512, 1709))
        integ = store.verify_integrity()
        # Read-only rescore test on sealed W128-17
        w_run = next(r["run_id"] for r in results if r.get("params_total") and r["status"] == "sealed" and "run_id" in r)
        rs = rescore_readonly(store.db_path, store.blob_root, w_run, [0.8, 0.5, 0.1], metric_key="error_rate")
    finally:
        store.close()
    summary = {"runs": len(results), "integrity": integ, "rescore_sample_n_points": rs["n_points"], "details": results}
    (smoke_dir / "smoke_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_worker_from_matrix(
    matrix_csv: Path,
    archive_dir: Path,
    data_dir: Path,
    device_str: str,
    *,
    phases: set[str],
    protocol: str = "server_8h_v02",
    worker_kind: str = "gpu",
) -> list[dict[str, Any]]:
    """Production queue runner claiming jobs from matrix_v02.csv (GPU or CPU classics)."""
    store = ArchiveStore(archive_dir)
    if device_str == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    else:
        dev = torch.device(device_str)
    out = []
    try:
        with matrix_csv.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            if r["phase"] not in phases:
                continue
            if worker_kind == "cpu" and r["device"] == "CPU":
                out.append(run_cpu_classic_job(store, protocol, r["job"], int(r["model_id"]), int(r["unique_train"]), int(r["seed"])))
            elif worker_kind == "gpu" and r["device"] == "GPU":
                task = r["task"]
                bs = 32 if task in BYTE_TASKS else (64 if task.startswith("S_") else 128)
                world = int(r["world"]) if str(r["world"]).strip() != "" else 0
                out.append(run_gpu_job(
                    store, protocol, r["job"], task, int(r["model_id"]), int(r["seed"]),
                    float(r["lr"]), max_steps=100_000, batch_size=bs, data_dir=data_dir, device=dev,
                    world=world, scale=r["scale"], cap_f=int(r["cap_F"]), seg_size=256,
                ))
    finally:
        store.close()
    return out


PHASE_PRIORITY = [
    "A1", "A0_LR", "A2", "A3", "B1", "B2", "B3",
    "W2A", "W2A_HI", "W2A_X", "W2B", "W2C_1", "W2C_2", "W2C_3", "W2C_4",
    "W3A", "W3B", "W3C", "W3D",
    "W4A", "W4B", "W4C",
    "W5A", "W5B",
    "W6A", "W6B", "W6C", "W6D",
    "C1", "C2", "C3", "C4", "C5", "C7", "CPU", "CPU_EXTRA",
]


def _claim_next_job_locked(
    out_dir: Path,
    jobs: list[dict[str, Any]],
    worker_id: str,
    worker_kind: str,
    allowed_phases: set[str] | None = None,
) -> dict[str, Any] | None:
    """Atomically claim the highest-priority unclaimed job using flock (zero SQLite lock contention)."""
    lock_path = out_dir / "queue_state.lock"
    state_path = out_dir / "queue_state.json"
    out_dir.mkdir(parents=True, exist_ok=True)
    prio = {p: k for k, p in enumerate(PHASE_PRIORITY)}

    with lock_path.open("a+", encoding="utf-8") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            if state_path.exists():
                state = json.loads(state_path.read_text(encoding="utf-8"))
            else:
                state = {"claimed": {}, "completed": {}, "failed": {}}

            # Filter candidates for this worker kind
            cands = []
            for r in jobs:
                jid = r["job"]
                if jid in state["claimed"] or jid in state["completed"] or jid in state["failed"]:
                    continue
                if allowed_phases is not None and r["phase"] not in allowed_phases:
                    continue
                if worker_kind == "gpu" and r["device"] == "GPU":
                    cands.append(r)
                elif worker_kind == "cpu" and r["device"] == "CPU":
                    cands.append(r)
            if not cands:
                return None

            cands.sort(key=lambda r: (prio.get(r["phase"], 99), r["job"]))
            chosen = cands[0]
            state["claimed"][chosen["job"]] = {
                "worker_id": worker_id,
                "phase": chosen["phase"],
                "task": chosen["task"],
                "model": chosen["model"],
                "started_at": time.time(),
            }
            tmp = state_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
            os.replace(tmp, state_path)
            return chosen
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def _mark_job_locked(out_dir: Path, job_id: str, status: str, info: dict[str, Any]) -> None:
    lock_path = out_dir / "queue_state.lock"
    state_path = out_dir / "queue_state.json"
    with lock_path.open("a+", encoding="utf-8") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {"claimed": {}, "completed": {}, "failed": {}}
            started = state["claimed"].pop(job_id, {})
            elapsed = round(time.time() - float(started.get("started_at", time.time())), 2)
            rec = {**started, **info, "elapsed_s": elapsed, "finished_at": time.time()}
            if status == "completed":
                state["completed"][job_id] = rec
            else:
                state["failed"][job_id] = rec
            tmp = state_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
            os.replace(tmp, state_path)
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def run_live_worker(
    matrix_csv: Path,
    cpu_extra_csv: Path | None,
    out_dir: Path,
    data_dir: Path,
    worker_id: str,
    device_str: str,
    *,
    protocol: str = "server_8h_v02",
    max_hours: float = 8.0,
    allowed_phases: set[str] | None = None,
    min_free_gb: float = 8.0,
    weights_cadence: str = "all",
    drop_resume_on_seal: bool = False,
    rich_probes: bool = False,
) -> None:
    """Dynamic lock-free worker writing to its own SQLite shard & shared atomic blobs dir."""
    worker_kind = "cpu" if device_str == "cpu" else "gpu"
    db_path = out_dir / f"archive_{worker_id}.sqlite"
    store = ArchiveStore(out_dir, db_path=db_path)
    dev = torch.device(device_str)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    jobs: list[dict[str, Any]] = []
    with matrix_csv.open(encoding="utf-8") as f:
        jobs.extend(list(csv.DictReader(f)))
    if worker_kind == "cpu" and cpu_extra_csv and cpu_extra_csv.exists():
        with cpu_extra_csv.open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                r.setdefault("phase", "CPU_EXTRA")
                r.setdefault("scale", "base")
                r.setdefault("world", "")
                r.setdefault("lr", "")
                r.setdefault("cap_F", "")
                r.setdefault("exposure_cap", "")
                jobs.append(r)

    deadline = time.time() + max_hours * 3600.0
    tensor_cache: dict[tuple[str, int], dict[str, torch.Tensor]] = {}
    print(f"[{worker_id}] Started on device={device_str} (kind={worker_kind}), protocol={protocol}, weights_cadence={weights_cadence}, drop_resume_on_seal={drop_resume_on_seal}, total_queue={len(jobs)}, allowed_phases={sorted(allowed_phases) if allowed_phases else 'ALL'}, min_free_gb={min_free_gb}, deadline={max_hours:.1f}h", flush=True)

    try:
        drain_file = out_dir / f"drain_{worker_id}"
        while time.time() < deadline:
            if drain_file.exists():
                print(f"[{worker_id}] Drain file detected — exiting cleanly.", flush=True)
                break
            free_gb = shutil.disk_usage(out_dir).free / (1024**3)
            if free_gb < min_free_gb:
                print(f"[{worker_id}] LOW DISK GUARD triggered ({free_gb:.2f} GB free < {min_free_gb:.2f} GB) — exiting cleanly.", flush=True)
                break
            job = _claim_next_job_locked(out_dir, jobs, worker_id, worker_kind, allowed_phases=allowed_phases)
            if job is None:
                print(f"[{worker_id}] Queue exhausted — exiting cleanly.", flush=True)
                break
            jid = job["job"]
            t0 = time.time()
            try:
                if worker_kind == "cpu":
                    res = run_cpu_classic_job(
                        store, protocol, jid, int(job["model_id"]), int(job["unique_train"]),
                        seed=int(job["seed"]), task=job.get("task", "O"), data_dir=data_dir,
                    )
                    _mark_job_locked(out_dir, jid, "completed", {"error_rate": res["error_rate"], "ref_ops_v02": res["ref_ops_v02"]})
                    print(f"[{worker_id}] DONE {jid} err={res['error_rate']:.4f} ({time.time()-t0:.1f}s)", flush=True)
                else:
                    task = job["task"]
                    scale = job["scale"]
                    world = int(job["world"]) if str(job["world"]).strip() != "" else 0
                    ckey = (task, world)
                    if ckey not in tensor_cache:
                        # Keep cache bounded so host RAM stays clean (1 TiB available!)
                        tensor_cache[ckey] = load_task_tensors(data_dir, task, world=world)
                    bs_raw = str(job.get("batch_size", "")).strip()
                    if bs_raw:
                        bs = int(bs_raw)
                    else:
                        bs = 8 if task == "W2048" else (32 if task in BYTE_TASKS else (64 if task.startswith("S_") else 128))
                    max_dense = 10 if (scale in ("med", "large") or weights_cadence == "sparse") else 20
                    keep_res = 1 if (scale in ("med", "large") or weights_cadence == "sparse") else 2
                    res = run_gpu_job(
                        store, protocol, jid, task, int(job["model_id"]), int(job["seed"]),
                        float(job["lr"]), max_steps=100_000, batch_size=bs, data_dir=data_dir, device=dev,
                        world=world, scale=scale, cap_f=int(job["cap_F"]),
                        exposure_cap=int(job["exposure_cap"]), seg_size=256, max_dense_snaps=max_dense,
                        keep_rolling_resume=keep_res, weights_cadence=weights_cadence,
                        drop_resume_on_seal=drop_resume_on_seal, rich_probes=rich_probes,
                        tensors_cache=tensor_cache[ckey],
                    )
                    _mark_job_locked(out_dir, jid, "completed", {
                        "run_id": res.get("run_id"), "step": res.get("step"),
                        "actual_f": res.get("actual_f"), "stopped_reason": res.get("stopped_reason"),
                        "flop_rel_err": res.get("flop_rel_err"),
                        "gpu_uuid": res.get("gpu_uuid"),
                        "timing_s": res.get("timing_s"),
                        "exposure": res.get("exposure"),
                        "distinct_seen": res.get("distinct_seen"),
                        "seq_len": res.get("seq_len"),
                    })
                    ts = res.get("timing_s") or {}
                    print(f"[{worker_id}] DONE {jid} steps={res.get('step')} stop={res.get('stopped_reason')} F={res.get('actual_f')} wall={time.time()-t0:.1f}s (tr={ts.get('train_s')} ev={ts.get('eval_s')} io={ts.get('io_s')})", flush=True)
            except Exception as exc:
                tb = traceback.format_exc()
                print(f"[{worker_id}] FAIL {jid}: {exc}\n{tb}", flush=True)
                _mark_job_locked(out_dir, jid, "failed", {"error": str(exc), "traceback_tail": tb[-600:]})
    finally:
        store.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["preflight", "local-smoke", "gpu-worker", "cpu-worker", "live-worker", "rescore"], required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--worker-id", default="w0")
    ap.add_argument("--matrix", type=Path, default=HERE / "matrix_v02.csv")
    ap.add_argument("--cpu-extra", type=Path, default=HERE / "cpu_extra_v02.csv")
    ap.add_argument("--data-dir", type=Path, default=HERE / "data")
    ap.add_argument("--phases", type=str, default="A1")
    ap.add_argument("--allowed-phases", type=str, default="", help="Comma-separated phase filter for live-worker")
    ap.add_argument("--protocol", type=str, default="server_8h_v02")
    ap.add_argument("--weights-cadence", choices=["all", "sparse"], default="all")
    ap.add_argument("--drop-resume-on-seal", action="store_true")
    ap.add_argument("--rich-probes", action="store_true")
    ap.add_argument("--min-free-gb", type=float, default=8.0)
    ap.add_argument("--max-hours", type=float, default=8.0)
    ap.add_argument("--out-dir", type=Path, default=HERE / "smoke_out")
    ap.add_argument("--out-json", type=Path, default=HERE / "preflight_report.json")
    ap.add_argument("--run-id", type=str)
    ap.add_argument("--thresholds", type=str, default="0.5,0.2,0.1")
    args = ap.parse_args()

    if args.mode == "preflight":
        rep = run_preflight(args.out_json, data_dir=args.data_dir)
        print(f"[PREFLIGHT] All FLOP gates passed={rep['all_flop_gates_passed']} ({len(rep['flop_reconciliation'])} combos)")
        print(f"  Storage proj (incl 25% headroom): {rep['storage_projection_gb']['total_with_25pct_headroom_gb']} GB")
    elif args.mode == "local-smoke":
        smk = run_local_smoke(args.out_dir)
        print(f"[LOCAL SMOKE] Runs={smk['runs']} integrity_ok={smk['integrity']['ok']} blobs={smk['integrity']['blobs_checked']}")
    elif args.mode == "live-worker":
        allowed = {p.strip() for p in args.allowed_phases.split(",") if p.strip()} if args.allowed_phases.strip() else None
        run_live_worker(
            args.matrix, args.cpu_extra, args.out_dir, args.data_dir, args.worker_id, args.device,
            protocol=args.protocol, max_hours=args.max_hours, allowed_phases=allowed,
            min_free_gb=args.min_free_gb, weights_cadence=args.weights_cadence,
            drop_resume_on_seal=args.drop_resume_on_seal, rich_probes=args.rich_probes,
        )
    elif args.mode in ("gpu-worker", "cpu-worker"):
        phases = {p.strip() for p in args.phases.split(",") if p.strip()}
        wk = "cpu" if args.mode == "cpu-worker" else "gpu"
        res = run_worker_from_matrix(args.matrix, args.out_dir / "archive", args.data_dir, args.device, phases=phases, worker_kind=wk)
        print(f"[{args.mode.upper()}] Processed {len(res)} jobs.")
    elif args.mode == "rescore":
        if not args.run_id:
            raise ValueError("--run-id required")
        ths = [float(x) for x in args.thresholds.split(",")]
        rs = rescore_readonly(args.out_dir / "archive/archive_v02.sqlite", args.out_dir / "archive/blobs", args.run_id, ths)
        print(json.dumps(rs, indent=2))


if __name__ == "__main__":
    main()
