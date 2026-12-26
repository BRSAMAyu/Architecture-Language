#!/usr/bin/env python3
"""Three-way FLOP accounting, reconciliation gate (<2%), and Ref-Ops v0.2 CPU audit.

For every PyTorch model & input `(model, x)`:
  1. `dispatch_step_flops`: TorchDispatchMode counting exact matrix/conv/SDPA/fused-RNN ops
     (never silently drops cuDNN LSTM/GRU/RNN or dynamic sparse MoE dispatch!).
  2. `analytical_step_flops`: module-hook analytical sum using exact executed tensor shapes
     and actual MoE routed token counts (NEVER theoretical sparsity!).
  3. `extract_model_graph_primitives`: calls our zero-lookup PyTorch computation-graph
     primitive extractor (`Antigravity-Research/scripts/graph_primitive_extractor.py`).

Gate: `abs(analytical - dispatch) / max(analytical, 1) < 0.02`.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils._python_dispatch import TorchDispatchMode

ROOT = Path("/Users/a/research/CGI asset/Architecture-Language")
for _cand in (
    ROOT / "Antigravity-Research/scripts",
    Path(__file__).resolve().parent.parent / "scripts",
    Path(__file__).resolve().parent,
):
    if _cand.exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))
from graph_primitive_extractor import extract_graph_primitives


def _numel(t: Any) -> int:
    return int(t.numel()) if torch.is_tensor(t) else 0


def _rnn_cell_flops(batch: int, seq_len: int, in_size: int, hid_size: int, n_gates: int, num_layers: int) -> int:
    total = 0
    for l in range(num_layers):
        d_in = in_size if l == 0 else hid_size
        # 2 * (d_in * h + h * h) * n_gates per token
        total += 2 * batch * seq_len * n_gates * (d_in * hid_size + hid_size * hid_size)
    return int(total)


def dispatch_step_flops(model: nn.Module, x: torch.Tensor) -> dict[str, int]:
    """Count exact forward matrix/conv/SDPA/RNN & scalar ops via TorchDispatchMode."""
    matrix_flops = 0
    scalar_ops = 0

    class Counter(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            nonlocal matrix_flops, scalar_ops
            kwargs = kwargs or {}
            out = func(*args, **kwargs)
            op = str(func)
            if "aten.addmm" in op:
                # addmm(bias, mat1, mat2) -> mat1 [M, K] @ mat2 [K, N]
                m1, m2 = args[1], args[2]
                matrix_flops += 2 * int(m1.shape[0]) * int(m1.shape[1]) * int(m2.shape[1])
            elif op in ("aten.mm.default", "aten.mm.out"):
                m1, m2 = args[0], args[1]
                matrix_flops += 2 * int(m1.shape[0]) * int(m1.shape[1]) * int(m2.shape[1])
            elif op in ("aten.bmm.default", "aten.matmul.default"):
                a, b = args[0], args[1]
                if torch.is_tensor(a) and torch.is_tensor(b) and a.ndim >= 2 and b.ndim >= 2:
                    bp = math.prod(a.shape[:-2]) if a.ndim > 2 else 1
                    matrix_flops += 2 * bp * int(a.shape[-2]) * int(a.shape[-1]) * int(b.shape[-1])
            elif "convolution" in op:
                wt = args[1]
                if torch.is_tensor(out) and torch.is_tensor(wt):
                    # wt: (Cout, Cin/groups, k...)
                    cin_g = int(wt.shape[1])
                    k_prod = math.prod(int(s) for s in wt.shape[2:])
                    matrix_flops += 2 * int(out.numel()) * cin_g * k_prod
            elif any(k in op for k in ("scaled_dot_product", "flash_attention", "efficient_attention")):
                q, k = args[0], args[1]
                if q.ndim == 4:
                    b, h, lq, dh = q.shape
                    lk = k.shape[2]
                    # QK^T + AV = 4 * B * H * Lq * Lk * Dh (exact for full & causal masked; flag causal factor!)
                    matrix_flops += 4 * int(b) * int(h) * int(lq) * int(lk) * int(dh)
                    scalar_ops += int(b) * int(h) * int(lq) * int(lk)  # softmax
            elif op == "aten.einsum.default" or "einsum" in op:
                pass  # PyTorch lowers einsum to matmul/bmm inside dispatch!
            elif "solve_triangular" in op or "triangular_solve" in op:
                # solve_triangular(A [..., C, C], B [..., C, Dh]): exact C*(C-1)*Dh FLOPs (unitriangular)
                a_t, b_t = args[0], args[1]
                if torch.is_tensor(a_t) and torch.is_tensor(b_t) and a_t.ndim >= 2 and b_t.ndim >= 2:
                    bp = math.prod(int(s) for s in a_t.shape[:-2]) if a_t.ndim > 2 else 1
                    c_dim = int(a_t.shape[-1])
                    dh = int(b_t.shape[-1])
                    matrix_flops += bp * c_dim * max(c_dim - 1, 0) * dh
            elif any(k in op for k in ("relu", "gelu", "silu", "tanh", "sigmoid", "softmax", "layer_norm", "batch_norm")):
                scalar_ops += _numel(out[0] if isinstance(out, tuple) else out)
            return out

    # Catch fused nn.RNN/LSTM/GRU modules ONLY if their internal kernel bypassed aten.mm/addmm
    # (e.g., CUDA cuDNN fused RNN); on CPU/MPS PyTorch dispatches aten.mm so avoid double-counting!
    rnn_flops = 0
    rnn_entry_mat: dict[int, int] = {}
    hooks = []

    def rnn_pre_hook(mod: nn.Module, inp: Any) -> None:
        rnn_entry_mat[id(mod)] = matrix_flops

    def rnn_hook(mod: nn.Module, inp: Any, outp: Any) -> None:
        nonlocal rnn_flops
        delta_mat = matrix_flops - rnn_entry_mat.pop(id(mod), matrix_flops)
        if delta_mat == 0:
            x_in = inp[0]
            b, t, d_in = int(x_in.shape[0]), int(x_in.shape[1]), int(x_in.shape[2])
            gates = 4 if isinstance(mod, nn.LSTM) else (3 if isinstance(mod, nn.GRU) else 1)
            rnn_flops += _rnn_cell_flops(b, t, d_in, mod.hidden_size, gates, mod.num_layers)

    for m in model.modules():
        if isinstance(m, (nn.RNN, nn.LSTM, nn.GRU)):
            hooks.append(m.register_forward_pre_hook(rnn_pre_hook))
            hooks.append(m.register_forward_hook(rnn_hook))

    was_train = model.training
    model.eval()
    try:
        with torch.no_grad(), Counter():
            _ = model(x)
    finally:
        for h in hooks:
            h.remove()
        model.train(was_train)

    total_mat = matrix_flops + rnn_flops
    return {
        "fwd_matrix_flops": int(total_mat),
        "fwd_scalar_ops": int(scalar_ops),
        "fwd_ref_flops": int(total_mat + scalar_ops),
    }


def analytical_step_flops(model: nn.Module, x: torch.Tensor) -> dict[str, int]:
    """Independent module-level analytical FLOP sum from real executed shapes (handles MoE & Tied!)."""
    mat_flops = 0
    hooks = []

    def hook_linear(mod: nn.Linear, inp: Any, outp: Any) -> None:
        nonlocal mat_flops
        n_rows = int(outp.numel() // mod.out_features)
        mat_flops += 2 * n_rows * int(mod.in_features) * int(mod.out_features)

    def hook_conv(mod: nn.Module, inp: Any, outp: Any) -> None:
        nonlocal mat_flops
        cin_g = int(mod.in_channels // mod.groups)
        k_prod = math.prod(int(s) for s in mod.weight.shape[2:])
        mat_flops += 2 * int(outp.numel()) * cin_g * k_prod

    def hook_rnn(mod: nn.Module, inp: Any, outp: Any) -> None:
        nonlocal mat_flops
        x_in = inp[0]
        b, t, d_in = int(x_in.shape[0]), int(x_in.shape[1]), int(x_in.shape[2])
        gates = 4 if isinstance(mod, nn.LSTM) else (3 if isinstance(mod, nn.GRU) else 1)
        mat_flops += _rnn_cell_flops(b, t, d_in, mod.hidden_size, gates, mod.num_layers)

    def hook_attn(mod: nn.Module, inp: Any, outp: Any) -> None:
        nonlocal mat_flops
        # Only QK^T + AV core; linear projections counted by Linear hooks!
        if hasattr(mod, "n_heads") and hasattr(mod, "dh") and hasattr(mod, "q_proj"):
            x_in = inp[0]
            b, t, _ = x_in.shape
            mat_flops += 4 * int(b) * int(mod.n_heads) * int(t) * int(t) * int(mod.dh)

    def hook_ssm(mod: nn.Module, inp: Any, outp: Any) -> None:
        nonlocal mat_flops
        # Parallel SSD scores (Q @ K^T) + (scores @ V): 2*B*T*T*S + 2*B*T*T*D_inner
        if hasattr(mod, "d_state") and hasattr(mod, "d_inner") and hasattr(mod, "b_proj"):
            x_in = inp[0]
            b, t, _ = x_in.shape
            mat_flops += 2 * int(b) * int(t) * int(t) * (int(mod.d_state) + int(mod.d_inner))

    def hook_gdn(mod: nn.Module, inp: Any, outp: Any) -> None:
        nonlocal mat_flops
        # Exact chunkwise WY triangular-solve FLOPs for GatedDeltaNetBlock
        if hasattr(mod, "n_heads") and hasattr(mod, "d_head") and hasattr(mod, "a_proj"):
            x_in = inp[0]
            b, t, _ = x_in.shape
            cs = int(getattr(mod, "chunk_size", 32))
            bh = int(b) * int(mod.n_heads)
            dh = int(mod.d_head)
            for s0 in range(0, int(t), cs):
                cl = min(int(t), s0 + cs) - s0
                # k_gram (2*C^2*Dh) + pred0 (2*C*Dh^2) + tri_solve (C*(C-1)*Dh) + q_state (2*C*Dh^2)
                # + qk_attn (2*C^2*Dh) + qk@u (2*C^2*Dh) + state_upd (2*C*Dh^2)
                mat_flops += bh * (6 * cl * cl * dh + 6 * cl * dh * dh + cl * max(cl - 1, 0) * dh)

    for m in model.modules():
        if isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(hook_linear))
        elif isinstance(m, (nn.Conv1d, nn.Conv2d)):
            hooks.append(m.register_forward_hook(hook_conv))
        elif isinstance(m, (nn.RNN, nn.LSTM, nn.GRU)):
            hooks.append(m.register_forward_hook(hook_rnn))
        elif hasattr(m, "q_proj") and hasattr(m, "n_heads") and hasattr(m, "dh"):
            hooks.append(m.register_forward_hook(hook_attn))
        elif hasattr(m, "d_state") and hasattr(m, "d_inner") and hasattr(m, "b_proj"):
            hooks.append(m.register_forward_hook(hook_ssm))
        elif hasattr(m, "n_heads") and hasattr(m, "d_head") and hasattr(m, "a_proj"):
            hooks.append(m.register_forward_hook(hook_gdn))

    was_train = model.training
    model.eval()
    try:
        with torch.no_grad():
            _ = model(x)
    finally:
        for h in hooks:
            h.remove()
        model.train(was_train)

    return {"fwd_matrix_flops": int(mat_flops)}


def verify_flop_reconciliation(model: nn.Module, x: torch.Tensor, tol: float = 0.02) -> dict[str, Any]:
    """3-way check: analytical module FLOPs vs TorchDispatchMode FLOPs (<2% mandatory gate!)."""
    disp = dispatch_step_flops(model, x)
    ana = analytical_step_flops(model, x)
    d_f = disp["fwd_matrix_flops"]
    a_f = ana["fwd_matrix_flops"]
    rel_err = abs(a_f - d_f) / max(float(a_f), 1.0)
    # Train step estimate = 3 * forward matrix (fwd + bwd_in + bwd_w) + fwd scalar ops * 2 + AdamW 12 * P_active
    p_total = sum(p.numel() for p in model.parameters())
    train_ref = int(3 * d_f + 2 * disp["fwd_scalar_ops"] + 12 * p_total)
    res = {
        "analytical_fwd_matrix": a_f,
        "dispatch_fwd_matrix": d_f,
        "dispatch_fwd_scalar": disp["fwd_scalar_ops"],
        "rel_err": rel_err,
        "train_ref_flops_per_batch": train_ref,
        "train_ref_flops_per_sample": train_ref / max(int(x.shape[0]), 1),
        "passed_2pct_gate": rel_err < tol,
    }
    if not res["passed_2pct_gate"]:
        raise AssertionError(f"FLOP reconciliation FAILED ({rel_err*100:.2f}% >= {tol*100:.1f}%): {res}")
    return res


def extract_model_graph_primitives(model: nn.Module, x: torch.Tensor) -> dict[str, float]:
    """Direct pre-training computation-graph primitive extraction (ZERO lookup tables)."""
    return extract_graph_primitives(model, x)


def cpu_classic_ops_audit(model_id: int, n_train: int, d_in: int, n_classes: int, est: Any = None) -> dict[str, Any]:
    """Ref-Ops v0.2 split for classical CPU learners (float vs comparison/sort/count ops)."""
    if model_id == 1:  # Perceptron (20 epochs)
        n_ep = 20
        f_ops = float(2 * n_ep * n_train * d_in * n_classes)
        c_ops = float(n_ep * n_train * n_classes)
    elif model_id == 2:  # Linear-SVM (OvR squared hinge)
        n_iter = int(getattr(est, "n_iter_", 50)) if est is not None else 50
        f_ops = float(2 * n_iter * n_train * d_in * n_classes)
        c_ops = float(n_iter * n_train * n_classes)
    elif model_id == 3:  # CART (Gini, depth <= 12)
        depth = int(est.get_depth()) if (est is not None and hasattr(est, "get_depth")) else 12
        f_ops = float(depth * n_train * d_in * 4)
        c_ops = float(depth * n_train * math.log2(max(n_train, 2)) * d_in)
    elif model_id == 4:  # Histogram-GBDT (100 trees, max_leaf_nodes=15)
        n_trees = 100
        bins = 255
        f_ops = float(n_trees * n_classes * (n_train * 4 + d_in * bins * 6))
        c_ops = float(n_trees * n_classes * (n_train * d_in + d_in * bins * 4))
    elif model_id == 37:  # Random Forest (200 trees, sqrt(d))
        f_ops = float(200 * 12 * n_train * math.sqrt(d_in) * 4)
        c_ops = float(200 * 12 * n_train * math.log2(max(n_train, 2)) * math.sqrt(d_in))
    elif model_id == 38:  # RBF-SVM
        f_ops = float(3 * (n_train ** 2) * d_in)
        c_ops = float(n_train * n_train)
    elif model_id == 39:  # Gaussian NB
        f_ops = float(4 * n_train * d_in)
        c_ops = float(n_train * n_classes)
    elif model_id == 40:  # k-NN (lazy! zero parametric training FLOPs)
        return {
            "float_ops": None,
            "cmp_ops": None,
            "ref_ops_cmp025": None,
            "ref_ops_v02": None,
            "ref_ops_cmp400": None,
            "method": "lazy_nonparametric_test_compute",
        }
    else:
        raise ValueError(f"Unknown CPU model_id={model_id}")

    return {
        "float_ops": f_ops,
        "cmp_ops": c_ops,
        "ref_ops_cmp025": f_ops + 0.25 * c_ops,
        "ref_ops_v02": f_ops + 1.0 * c_ops,
        "ref_ops_cmp400": f_ops + 4.0 * c_ops,
        "method": "ref_ops_v02_analytical_split",
    }
