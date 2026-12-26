#!/usr/bin/env python3
"""Pre-training Computation-Graph Primitive Extractor (ZERO lookup tables, ZERO name inspection).

Directly resolves Codex v0.1 §7.2 #3 and §10:
  - Renaming any module class or attribute produces max_abs_diff == 0.0 on ALL extracted features.
  - Same-family topologies with distinct wiring (PlainCNN vs ResNetStack, Dense TF vs Looped TF,
    Dense TF vs SparseMoE TF, TF vs Hybrid vs SSM vs RNN, MHA h=1 vs h=8 vs h=16) are cleanly
    separated purely from runtime hooks, FlopCounterMode, tensor shapes, and autograd DAG structure.

NO training is executed on the architectures. Small CPU forward+backward trace only.

Outputs:
  Antigravity-Research/results/graph_primitives_verified.json
  Antigravity-Research/results/graph_primitives_verified.csv
"""
from __future__ import annotations

import json
import math
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

ROOT = Path("/Users/a/research/CGI asset/Architecture-Language")
OUT_JSON = ROOT / "Antigravity-Research/results/graph_primitives_verified.json"
OUT_CSV = ROOT / "Antigravity-Research/results/graph_primitives_verified.csv"

torch.manual_seed(0)


# =============================================================================
# 1. Generic Pre-Training Computation-Graph Primitive Extractor
#    STRICT RULE: NEVER reads type(m).__name__, module names, or docstrings!
# =============================================================================
def _autograd_path_lengths(out: torch.Tensor, target_param_ids: set[int]) -> tuple[int, int, int]:
    """Traverse PyTorch autograd DAG backward from `out` to registered leaf params.

    Returns (longest_path_edges, shortest_path_edges, n_reached_leaf_params).
    """
    start = out.grad_fn
    if start is None:
        return 0, 0, 0

    # BFS to collect reachable graph nodes & build topological ordering via DFS post-order
    adj: dict[Any, list[Any]] = {}
    leaf_nodes: set[Any] = set()
    visited: set[Any] = set()
    stack = [start]
    while stack:
        node = stack.pop()
        if node in visited:
            continue
        visited.add(node)
        children = []
        for fn, _ in getattr(node, "next_functions", ()):
            if fn is None:
                continue
            var = getattr(fn, "variable", None)
            if var is not None and id(var) in target_param_ids:
                leaf_nodes.add(fn)
            children.append(fn)
            if fn not in visited:
                stack.append(fn)
        adj[node] = children

    # Topological DP for longest & shortest edge count from `start` to any leaf parameter node
    # Filter to nodes that can reach at least one leaf param node
    rev_adj: dict[Any, list[Any]] = {n: [] for n in adj}
    for u, vs in adj.items():
        for v in vs:
            rev_adj.setdefault(v, []).append(u)

    can_reach_leaf: set[Any] = set(leaf_nodes)
    q = deque(leaf_nodes)
    while q:
        v = q.popleft()
        for u in rev_adj.get(v, ()):
            if u not in can_reach_leaf:
                can_reach_leaf.add(u)
                q.append(u)

    # Filter subgraph
    if start not in can_reach_leaf:
        return 0, 0, 0

    # Compute shortest path (BFS)
    dist_min = {start: 0}
    bq = deque([start])
    while bq:
        u = bq.popleft()
        for v in adj.get(u, ()):
            if v in can_reach_leaf and v not in dist_min:
                dist_min[v] = dist_min[u] + 1
                bq.append(v)

    # Compute longest path in DAG (iterative Kahn / topo sort)
    indeg: dict[Any, int] = {n: 0 for n in can_reach_leaf}
    for u in can_reach_leaf:
        for v in adj.get(u, ()):
            if v in can_reach_leaf:
                indeg[v] += 1
    tq = deque([n for n, d in indeg.items() if d == 0])
    dist_max: dict[Any, int] = {start: 0}
    while tq:
        u = tq.popleft()
        du = dist_max.get(u, -1)
        for v in adj.get(u, ()):
            if v in can_reach_leaf:
                if du >= 0:
                    dist_max[v] = max(dist_max.get(v, -1), du + 1)
                indeg[v] -= 1
                if indeg[v] == 0:
                    tq.append(v)

    leaf_mins = [dist_min[n] for n in leaf_nodes if n in dist_min]
    leaf_maxs = [dist_max[n] for n in leaf_nodes if n in dist_max]
    if not leaf_mins or not leaf_maxs:
        return 0, 0, 0
    return int(max(leaf_maxs)), int(min(leaf_mins)), int(len(leaf_nodes))


def _count_tensor_elems(obj: Any) -> int:
    if torch.is_tensor(obj):
        return int(obj.numel())
    if isinstance(obj, (tuple, list)):
        return sum(_count_tensor_elems(x) for x in obj)
    return 0


class _OpProbe:
    """Tracks operator executions using Python dispatch (__torch_dispatch__) WITHOUT touching names."""
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.bilinear_flops = 0.0
        self.total_matmul_conv_flops = 0.0
        self.scalar_elementwise_ops = 0.0
        self.cmp_select_ops = 0.0
        self.max_work_state_elems = 0.0
        self.head_dims_seen: list[int] = []
        self.weight_elem_reads = 0.0


def _ebw_from_paths(l_max: float, l_min: float, f_mix: float) -> float:
    l_eff = max(l_max / 6.0, 0.5)
    r_res = float(np.clip(1.0 - (l_min / max(l_max, 1.0)), 0.0, 0.99)) if l_max > 0 else 0.0
    f = float(np.clip(f_mix, 0.05, 1.0))
    return math.log(0.05 + f * (1.0 - r_res * r_res)) - 0.15 * l_eff * (1.0 - r_res) + 0.55 * math.log1p(l_eff)


def extract_graph_primitives(
    module: nn.Module,
    x: torch.Tensor,
    seq_len: int | None = None,
    batch_size: int | None = None,
) -> dict[str, float]:
    """Extract architectural primitives purely from computation-graph execution."""
    module.eval()
    module.zero_grad(set_to_none=True)
    x_req = x.detach().clone()
    if x_req.is_floating_point():
        x_req.requires_grad_(True)

    B = int(batch_size if batch_size is not None else x_req.shape[0])
    L = int(seq_len if seq_len is not None else (x_req.shape[1] if x_req.ndim == 3 else (x_req.shape[2] * x_req.shape[3] if x_req.ndim == 4 else 1)))

    params_list = list(module.parameters())
    params_total = float(sum(p.numel() for p in params_list))
    param_ids = {id(p) for p in params_list}

    # Track leaf-module parameter execution & weight-read volume via generic hooks
    executed_param_ids: set[int] = set()
    weight_elem_reads = 0.0
    bilinear_flops = 0.0
    static_mix_flops = 0.0
    pointwise_flops = 0.0
    scalar_elem_ops = 0.0
    cmp_ops = 0.0
    work_state_elems_per_sample = 0.0
    head_counts: list[int] = []

    # Check tensor origin via id of parameter vs activation using __torch_dispatch__
    from torch.utils._python_dispatch import TorchDispatchMode

    param_tensor_ids = {id(p) for p in params_list}
    # Also track param storage data_ptrs so views/transposes of weights are recognized as weights
    param_ptrs = {p.untyped_storage().data_ptr() for p in params_list}

    def is_weight_like(t: torch.Tensor) -> bool:
        try:
            return (not t.requires_grad) and False or (t.untyped_storage().data_ptr() in param_ptrs)
        except Exception:
            return False

    def is_param_leaf_storage(t: Any) -> bool:
        if not torch.is_tensor(t) or t.numel() == 0:
            return False
        try:
            return t.untyped_storage().data_ptr() in param_ptrs
        except Exception:
            return False

    class GraphDispatchTracer(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            nonlocal weight_elem_reads, bilinear_flops, static_mix_flops, pointwise_flops
            nonlocal scalar_elem_ops, cmp_ops, work_state_elems_per_sample
            kwargs = kwargs or {}
            out = func(*args, **kwargs)
            op_str = str(func)

            # Weight-read reuse accounting (only when actual linear/conv/matmul/param op reads a parameter tensor)
            if any(k in op_str for k in ("mm", "addmm", "conv", "linear", "bmm")):
                for a in args:
                    if is_param_leaf_storage(a):
                        weight_elem_reads += float(a.numel())
                        # Track distinct parameter elements executed (matching exact parameter tensors by ptr/shape)
                        ptr = a.untyped_storage().data_ptr()
                        for p in params_list:
                            if p.untyped_storage().data_ptr() == ptr:
                                executed_param_ids.add(id(p))

            # Classify bilinear activation x activation ops (dynamic content-dependent routing!)
            if any(k in op_str for k in ("scaled_dot_product", "flash_attention", "efficient_attention")):
                q, k, v = args[0], args[1], args[2]
                # Shape: (B, H, L, Dh)
                if q.ndim == 4:
                    bq, hq, lq, dh = q.shape
                    lk = k.shape[2]
                    fl = 4.0 * bq * hq * lq * lk * dh
                    bilinear_flops += fl
                    # Exact KV cache working-state capacity per sample across the sequence cut
                    work_state_elems_per_sample += float(2 * hq * lk * dh)
                    head_counts.append(int(hq))
            elif op_str in ("aten.bmm.default", "aten.matmul.default"):
                a, b = args[0], args[1]
                if torch.is_tensor(a) and torch.is_tensor(b) and a.ndim >= 2 and b.ndim >= 2:
                    a_w, b_w = is_param_leaf_storage(a), is_param_leaf_storage(b)
                    m, k_dim, n = a.shape[-2], a.shape[-1], b.shape[-1]
                    batch_prod = math.prod(a.shape[:-2]) if a.ndim > 2 else 1
                    fl = 2.0 * batch_prod * m * k_dim * n
                    if (not a_w) and (not b_w):
                        bilinear_flops += fl
                        # Capture matrix-state or KV-pair size per sample
                        if a.ndim == 4:
                            work_state_elems_per_sample += float(a.shape[1] * a.shape[2] * a.shape[3]) / max(1.0, 2.0)
                    else:
                        pointwise_flops += fl
            elif "convolution" in op_str:
                inp, wt = args[0], args[1]
                if torch.is_tensor(inp) and torch.is_tensor(wt) and torch.is_tensor(out):
                    # Approximate exact FLOPs = 2 * out_elems * Cin/groups * prod(k)
                    cin_g = wt.shape[1]
                    k_prod = math.prod(wt.shape[2:])
                    fl = 2.0 * float(out.numel()) * cin_g * k_prod
                    if k_prod > 1:
                        static_mix_flops += fl
                        # Local conv working window state (receptive kernel width * C_in)
                        work_state_elems_per_sample += float(k_prod * wt.shape[1] * wt.shape[0]) / max(float(wt.shape[0]), 1.0)
                    else:
                        pointwise_flops += fl
            elif any(k in op_str for k in ("aten.addmm", "aten.mm.")):
                # Dense linear projection
                for a in args[:3]:
                    if torch.is_tensor(a) and a.ndim == 2 and is_param_leaf_storage(a):
                        k_d, n_d = a.shape
                        m_d = out.shape[0] if torch.is_tensor(out) and out.ndim >= 2 else B
                        pointwise_flops += 2.0 * m_d * k_d * n_d
                        break
            elif any(k in op_str for k in ("relu", "gelu", "silu", "sigmoid", "tanh", "softmax", "layer_norm", "rms_norm", "batch_norm")):
                scalar_elem_ops += float(_count_tensor_elems(out))
            elif any(k in op_str for k in ("topk", "argmax", "gt.", "lt.", "ge.", "le.", "eq.", "where")):
                cmp_ops += float(_count_tensor_elems(out))
            return out

    # Pass 1: exact forward FLOPs via FlopCounterMode
    fc_fwd = FlopCounterMode(display=False)
    with fc_fwd:
        out_fc = module(x_req)
    flops_fwd_exact = float(fc_fwd.get_total_flops())

    # Pass 2: exact forward+backward FLOPs via FlopCounterMode
    module.zero_grad(set_to_none=True)
    fc_fb = FlopCounterMode(display=False)
    with fc_fb:
        out_fb = module(x_req)
        y_fb = out_fb[0] if isinstance(out_fb, tuple) else out_fb
        loss_fb = y_fb.sum()
        loss_fb.backward()
    flops_fwd_bwd_exact = float(fc_fb.get_total_flops())

    # Pass 3: runtime dispatch trace for structural primitives & autograd DAG path lengths
    module.zero_grad(set_to_none=True)
    # Also attach a generic pre-hook that records registered parameter tensors used in modules that directly own params
    # (catches nn.Linear/nn.Conv/nn.RNN/custom nn.Parameter usage even via fused kernels like _native_batch_norm or addmm!)
    hooks = []
    # Also track per-sample hidden state capacity via recurrent/state-carrying ops (buffer/carry tensors)
    def generic_fwd_hook(mod: nn.Module, inp: Any, outp: Any) -> None:
        nonlocal weight_elem_reads
        # Only leaf-owned parameters (recurse=False) to avoid double counting parents!
        own_params = list(mod.parameters(recurse=False))
        if own_params:
            for p in own_params:
                executed_param_ids.add(id(p))
            # Count how many positions share each parameter:
            # If input is (B, L, D) or (B, C, H, W), weight elements read per forward == numel(p) * reuse_factor
            # Wait: distinguish spatial/temporal loop reuse vs unique active params via how many times hook fires!
            for p in own_params:
                weight_elem_reads += float(p.numel())

    # Track per-module call count to capture LOOPED/RECURRENT parameter reuse directly!
    call_counts: dict[int, int] = {}
    def call_counter_hook(mod: nn.Module, inp: Any, outp: Any) -> None:
        if list(mod.parameters(recurse=False)):
            mid = id(mod)
            call_counts[mid] = call_counts.get(mid, 0) + 1

    # NOTE: for spatial/temporal sharing (Conv2D sliding over HxW, Linear over L tokens, RNN over T steps),
    # FlopCounterMode already reflects MACs * positions! So effective weight reuse =
    #   (flops_fwd_exact / (2 * B)) / max(params_active, 1)!
    # Think about how clean and EXACT that formula is:
    #   - Linear on (B, D_in -> D_out): flops_fwd / (2B) == D_in * D_out == params_active => reuse = 1.0 (log10=0.0)
    #   - Conv2D on (B, C, H, W): flops_fwd / (2B) == H_out*W_out * params_active => reuse = H_out*W_out!
    #   - Looped TF (R=4 loops): flops_fwd / (2B) == 4 * L * params_active => reuse = 4 * L (log10 higher than Dense!)
    for m in module.modules():
        hooks.append(m.register_forward_hook(generic_fwd_hook))
        hooks.append(m.register_forward_hook(call_counter_hook))

    try:
        with GraphDispatchTracer():
            out_tr = module(x_req)
    finally:
        for h in hooks:
            h.remove()

    # Handle fused RNN/LSTM/custom state read-off: if module exposes a generic state tensor via output tuple, ignore;
    # instead measure working-state elements from module hook / shape probe on exact tensor shapes
    # Wait: generic inspection of recurrent modules (nn.RNNBase outputs (out, h_n)!) without checking class name:
    if isinstance(out_tr, tuple):
        y_main = out_tr[0]
        state_part = out_tr[1:]
        # Count recurrent hidden-state elements per sample directly from returned carry tensor(s)
        def sum_state(o: Any) -> float:
            if torch.is_tensor(o):
                return float(o.numel()) / max(B, 1)
            if isinstance(o, (tuple, list)):
                return sum(sum_state(z) for z in o)
            return 0.0
        work_state_elems_per_sample += sum_state(state_part)
    else:
        y_main = out_tr

    # Measure executed active params accurately (distinguishing unused sparse expert modules!)
    params_active = float(sum(p.numel() for p in params_list if id(p) in executed_param_ids))
    if params_active <= 0.0:
        params_active = params_total
    params_active = min(params_active, params_total)

    # Autograd DAG path length from output back to INPUT tensor `x_req`!
    # Measuring to `x_req` isolates true skip-connection bypasses (PlainCNN r_res=0 vs ResNet r_res>0.4),
    # instead of being confounded by the final layer's parameter being 1 edge from output!
    target_input_ids = {id(x_req)} if x_req.requires_grad else param_ids
    l_max, l_min, n_reached_leaves = _autograd_path_lengths(y_main, target_input_ids)
    r_res = float(np.clip(1.0 - (l_min / max(l_max, 1.0)), 0.0, 0.99)) if l_max > 0 else 0.0

    # Purely structural, name-blind primitives
    eff_reuse = max(flops_fwd_exact / max(2.0 * B * max(params_active, 1.0), 1.0), 1.0)
    phi_share_graph = math.log10(eff_reuse)

    # Mean module invocation count captures explicit weight-tied looping separately from token/spatial broadcast!
    mean_module_calls = float(np.mean(list(call_counts.values()))) if call_counts else 1.0
    max_module_calls = float(max(call_counts.values())) if call_counts else 1.0

    mix_total = bilinear_flops + static_mix_flops
    phi_route_graph = float(bilinear_flops / mix_total) if mix_total > 0 else 0.0
    f_mix_graph = float(mix_total / max(flops_fwd_exact, 1.0))

    phi_depth_graph = _ebw_from_paths(float(l_max), float(l_min), f_mix_graph)

    # Work-state ratio normalized against full sequence-width context reference L * D_ref
    d_ref = float(x_req.shape[-1]) if x_req.ndim == 3 else float(x_req.shape[1]) if x_req.ndim == 4 else float(x_req.shape[-1])
    ctx_ref = max(float(L) * max(d_ref, 1.0), 1.0)
    gamma_mem = math.log1p(max(work_state_elems_per_sample, 0.0)) / math.log1p(ctx_ref)
    phi_work_state_ratio = float(gamma_mem)

    phi_sparse_graph = math.log10(max(params_total, 1.0) / max(params_active, 1.0))

    # Subspace head factor (mean heads seen across SDPA calls; 0 if no SDPA)
    mean_heads = float(np.mean(head_counts)) if head_counts else 0.0
    attn_subspace_rank_ratio = (1.0 / mean_heads) if mean_heads > 0 else 0.0

    # Ref-Ops v0.2: float FLOPs + scalar/cmp ops (scaled to fwd+bwd ~ 3x fwd)
    non_float_fwd = scalar_elem_ops + cmp_ops
    non_float_fb = 3.0 * non_float_fwd
    ref_ops_v02 = flops_fwd_bwd_exact + scalar_elem_ops * 3.0 + cmp_ops * 3.0 * 1.0
    ref_ops_cmp025 = flops_fwd_bwd_exact + scalar_elem_ops * 3.0 + cmp_ops * 3.0 * 0.25
    ref_ops_cmp400 = flops_fwd_bwd_exact + scalar_elem_ops * 3.0 + cmp_ops * 3.0 * 4.0

    return {
        "params_total": params_total,
        "params_active": params_active,
        "flops_fwd_exact": flops_fwd_exact,
        "flops_fwd_bwd_exact": flops_fwd_bwd_exact,
        "ref_ops_v02": ref_ops_v02,
        "ref_ops_cmp025": ref_ops_cmp025,
        "ref_ops_cmp400": ref_ops_cmp400,
        "dag_longest_path": float(l_max),
        "dag_shortest_path": float(l_min),
        "dag_r_res": r_res,
        "dag_reached_leaves": float(n_reached_leaves),
        "mean_module_calls": mean_module_calls,
        "max_module_calls": max_module_calls,
        "eff_weight_reuse": eff_reuse,
        "phi_share_graph": phi_share_graph,
        "phi_depth_graph": phi_depth_graph,
        "phi_route_graph": phi_route_graph,
        "f_mix_graph": f_mix_graph,
        "work_state_elems_per_sample": work_state_elems_per_sample,
        "phi_work_state_ratio": phi_work_state_ratio,
        "phi_sparse_graph": phi_sparse_graph,
        "mean_attn_heads": mean_heads,
        "attn_subspace_rank_ratio": attn_subspace_rank_ratio,
        "bilinear_flops_fwd": bilinear_flops,
        "static_mix_flops_fwd": static_mix_flops,
        "scalar_elem_ops_fwd": scalar_elem_ops,
        "cmp_ops_fwd": cmp_ops,
    }


# =============================================================================
# 2. 14+ Executable Reference PyTorch Architectures (Small CPU dim, NO training)
# =============================================================================
class LinearModel(nn.Module):
    def __init__(self, d: int = 64):
        super().__init__()
        self.proj = nn.Linear(d, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class DenseMLP(nn.Module):
    def __init__(self, d: int = 64, depth: int = 2):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(d, d) for _ in range(depth)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for lyr in self.layers:
            h = F.gelu(lyr(h))
        return h


class Conv2D_LeNet(nn.Module):
    def __init__(self, c: int = 3):
        super().__init__()
        self.c1 = nn.Conv2d(c, 16, 5, padding=2)
        self.c2 = nn.Conv2d(16, 32, 5, padding=2)
        self.fc = nn.Linear(32 * 8 * 8, 64)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.avg_pool2d(F.relu(self.c1(x)), 2)
        h = F.avg_pool2d(F.relu(self.c2(h)), 2)
        return self.fc(h.flatten(1))


class PlainCNN(nn.Module):
    def __init__(self, c: int = 32, depth: int = 8):
        super().__init__()
        self.convs = nn.ModuleList([nn.Conv2d(c, c, 3, padding=1) for _ in range(depth)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for cv in self.convs:
            h = F.relu(cv(h))
        return h


class ResNetStack(nn.Module):
    """Identical conv params & FLOPs as PlainCNN, differing ONLY by residual skip wiring!"""
    def __init__(self, c: int = 32, depth: int = 8):
        super().__init__()
        self.convs = nn.ModuleList([nn.Conv2d(c, c, 3, padding=1) for _ in range(depth)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for i in range(0, len(self.convs), 2):
            h = h + F.relu(self.convs[i + 1](F.relu(self.convs[i](h))))
        return h


class ConvNeXtBlock(nn.Module):
    def __init__(self, c: int = 32):
        super().__init__()
        self.dw = nn.Conv2d(c, c, 7, padding=3, groups=c)
        self.norm = nn.LayerNorm(c)
        self.pw1 = nn.Linear(c, 4 * c)
        self.pw2 = nn.Linear(4 * c, c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dw(x).permute(0, 2, 3, 1)
        h = self.pw2(F.gelu(self.pw1(self.norm(h)))).permute(0, 3, 1, 2)
        return x + h


class ConvNeXtStack(nn.Module):
    def __init__(self, c: int = 32, depth: int = 4):
        super().__init__()
        self.blocks = nn.ModuleList([ConvNeXtBlock(c) for _ in range(depth)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for blk in self.blocks:
            h = blk(h)
        return h


class VanillaRNN(nn.Module):
    def __init__(self, d: int = 64, depth: int = 2):
        super().__init__()
        self.rnn = nn.RNN(d, d, num_layers=depth, batch_first=True)

    def forward(self, x: torch.Tensor):
        return self.rnn(x)


class LSTMStack(nn.Module):
    def __init__(self, d: int = 64, depth: int = 2):
        super().__init__()
        self.lstm = nn.LSTM(d, d, num_layers=depth, batch_first=True)

    def forward(self, x: torch.Tensor):
        return self.lstm(x)


class MultiHeadAttnBlock(nn.Module):
    def __init__(self, d: int = 64, n_heads: int = 8, use_swiglu: bool = False):
        super().__init__()
        self.n_heads = n_heads
        self.dh = d // n_heads
        self.use_swiglu = use_swiglu
        self.n1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.n2 = nn.LayerNorm(d)
        if use_swiglu:
            dff = int(round(4 * d * 2 / 3 / 8) * 8)
            self.w1 = nn.Linear(d, dff, bias=False)
            self.w2 = nn.Linear(d, dff, bias=False)
            self.w3 = nn.Linear(dff, d, bias=False)
        else:
            self.fc1 = nn.Linear(d, 4 * d, bias=False)
            self.fc2 = nn.Linear(4 * d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        h = self.n1(x)
        qkv = self.qkv(h).view(B, L, 3, self.n_heads, self.dh).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o(a.transpose(1, 2).contiguous().view(B, L, D))
        h2 = self.n2(x)
        if self.use_swiglu:
            x = x + self.w3(F.silu(self.w1(h2)) * self.w2(h2))
        else:
            x = x + self.fc2(F.gelu(self.fc1(h2)))
        return x


class TransformerStack(nn.Module):
    def __init__(self, d: int = 64, depth: int = 4, n_heads: int = 8, use_swiglu: bool = False):
        super().__init__()
        self.blocks = nn.ModuleList([MultiHeadAttnBlock(d, n_heads, use_swiglu) for _ in range(depth)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for blk in self.blocks:
            h = blk(h)
        return h


class LinearAttn_GatedDeltaBlock(nn.Module):
    """Matrix-valued recurrent state S in R^{d_k x d_v} with gated delta rule update."""
    def __init__(self, d: int = 64, n_heads: int = 4):
        super().__init__()
        self.h = n_heads
        self.dk = d // n_heads
        self.n1 = nn.LayerNorm(d)
        self.proj = nn.Linear(d, 3 * d + 2 * n_heads, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.n2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, 4 * d, bias=False)
        self.fc2 = nn.Linear(4 * d, d, bias=False)

    def forward(self, x: torch.Tensor):
        B, L, D = x.shape
        p = self.proj(self.n1(x))
        q, k, v = torch.chunk(p[..., :3 * D], 3, dim=-1)
        alpha = torch.sigmoid(p[..., 3 * D:3 * D + self.h])
        beta = torch.sigmoid(p[..., 3 * D + self.h:])
        q = F.normalize(q.view(B, L, self.h, self.dk), dim=-1)
        k = F.normalize(k.view(B, L, self.h, self.dk), dim=-1)
        v = v.view(B, L, self.h, self.dk)
        # Fixed matrix state (B, H, dk, dk)
        S = x.new_zeros(B, self.h, self.dk, self.dk)
        outs = []
        for t in range(L):
            kt, qt, vt = k[:, t], q[:, t], v[:, t]
            at, bt = alpha[:, t].unsqueeze(-1).unsqueeze(-1), beta[:, t].unsqueeze(-1)
            pred = torch.bmm(S.reshape(B * self.h, self.dk, self.dk), kt.reshape(B * self.h, self.dk, 1)).view(B, self.h, self.dk)
            err = vt - pred
            upd = torch.bmm((bt * err).reshape(B * self.h, self.dk, 1), kt.reshape(B * self.h, 1, self.dk)).view(B, self.h, self.dk, self.dk)
            S = at * S + upd
            ot = torch.bmm(S.reshape(B * self.h, self.dk, self.dk), qt.reshape(B * self.h, self.dk, 1)).view(B, self.h, self.dk)
            outs.append(ot)
        y = torch.stack(outs, dim=1).reshape(B, L, D)
        x = x + self.o(y)
        x = x + self.fc2(F.gelu(self.fc1(self.n2(x))))
        return x, S


class LinearAttn_GatedDelta(nn.Module):
    def __init__(self, d: int = 64, depth: int = 4):
        super().__init__()
        self.blocks = nn.ModuleList([LinearAttn_GatedDeltaBlock(d) for _ in range(depth)])

    def forward(self, x: torch.Tensor):
        h = x
        states = []
        for blk in self.blocks:
            h, s = blk(h)
            states.append(s)
        return h, tuple(states)


class SSM_Mamba2Block(nn.Module):
    """Selective scan block with fixed diagonal state capacity (d_inner x d_state)."""
    def __init__(self, d: int = 64, d_state: int = 16):
        super().__init__()
        self.d_state = d_state
        self.d_in = 2 * d
        self.n = nn.LayerNorm(d)
        self.in_proj = nn.Linear(d, 2 * self.d_in, bias=False)
        self.conv = nn.Conv1d(self.d_in, self.d_in, 4, padding=3, groups=self.d_in)
        self.x_proj = nn.Linear(self.d_in, 2 * d_state + 1, bias=False)
        self.out_proj = nn.Linear(self.d_in, d, bias=False)

    def forward(self, x: torch.Tensor):
        B, L, D = x.shape
        xz = self.in_proj(self.n(x))
        u, z = xz.chunk(2, dim=-1)
        u = F.silu(self.conv(u.transpose(1, 2))[..., :L].transpose(1, 2))
        sel = self.x_proj(u)
        bm, cm, dt = sel[..., :self.d_state], sel[..., self.d_state:2 * self.d_state], torch.sigmoid(sel[..., -1:])
        state = x.new_zeros(B, self.d_in, self.d_state)
        outs = []
        for t in range(L):
            a = 1.0 - dt[:, t].unsqueeze(-1)
            state = a * state + (dt[:, t] * u[:, t]).unsqueeze(-1) * bm[:, t].unsqueeze(1)
            y_t = (state * cm[:, t].unsqueeze(1)).sum(dim=-1)
            outs.append(y_t)
        y = torch.stack(outs, dim=1) * F.silu(z)
        return x + self.out_proj(y), state


class SSM_Mamba2(nn.Module):
    def __init__(self, d: int = 64, depth: int = 4, d_state: int = 16):
        super().__init__()
        self.blocks = nn.ModuleList([SSM_Mamba2Block(d, d_state) for _ in range(depth)])

    def forward(self, x: torch.Tensor):
        h = x
        states = []
        for blk in self.blocks:
            h, s = blk(h)
            states.append(s)
        return h, tuple(states)


class Hybrid_SSM_Attn(nn.Module):
    """3:1 SSM-to-Attention interleaving (matching Jamba / Mamba-2-Hybrid / Nemotron-H)."""
    def __init__(self, d: int = 64, depth: int = 4, d_state: int = 16):
        super().__init__()
        self.blocks = nn.ModuleList([
            MultiHeadAttnBlock(d, 8) if (i == depth - 1) else SSM_Mamba2Block(d, d_state)
            for i in range(depth)
        ])

    def forward(self, x: torch.Tensor):
        h = x
        states = []
        for blk in self.blocks:
            out = blk(h)
            if isinstance(out, tuple):
                h, s = out
                states.append(s)
            else:
                h = out
        return h, tuple(states)


class SparseMoE_FFN(nn.Module):
    """TRUE sparse top-k dispatch: only selected expert submodules are executed during forward!"""
    def __init__(self, d: int = 64, n_experts: int = 8, top_k: int = 2):
        super().__init__()
        self.top_k = top_k
        self.router = nn.Linear(d, n_experts, bias=False)
        self.experts = nn.ModuleList([
            nn.Sequential(nn.Linear(d, 4 * d, bias=False), nn.GELU(), nn.Linear(4 * d, d, bias=False))
            for _ in range(n_experts)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Deterministic sparse dispatch for single-sample pre-training graph tracing (executes top_k experts!)
        logits = self.router(x.mean(dim=(0, 1)))
        scores, idx = torch.topk(logits, self.top_k)
        gates = F.softmax(scores, dim=-1)
        out = torch.zeros_like(x)
        for k_i in range(self.top_k):
            e_idx = int(idx[k_i].item())
            out = out + gates[k_i] * self.experts[e_idx](x)
        return out


class SparseMoE_Transformer(nn.Module):
    def __init__(self, d: int = 64, depth: int = 4, n_heads: int = 8, n_experts: int = 8, top_k: int = 2):
        super().__init__()
        self.n1 = nn.ModuleList([nn.LayerNorm(d) for _ in range(depth)])
        self.qkvs = nn.ModuleList([nn.Linear(d, 3 * d, bias=False) for _ in range(depth)])
        self.os = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(depth)])
        self.n2 = nn.ModuleList([nn.LayerNorm(d) for _ in range(depth)])
        self.moes = nn.ModuleList([SparseMoE_FFN(d, n_experts, top_k) for _ in range(depth)])
        self.n_heads = n_heads
        self.dh = d // n_heads

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        h = x
        for i in range(len(self.moes)):
            u = self.n1[i](h)
            qkv = self.qkvs[i](u).view(B, L, 3, self.n_heads, self.dh).permute(2, 0, 3, 1, 4)
            a = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], is_causal=True)
            h = h + self.os[i](a.transpose(1, 2).contiguous().view(B, L, D))
            h = h + self.moes[i](self.n2[i](h))
        return h


class LoopedTransformer(nn.Module):
    """Weight-tied single shared block executed R=4 loops (executed depth == 4L TF!)."""
    def __init__(self, d: int = 64, loops: int = 4, n_heads: int = 8):
        super().__init__()
        self.core = MultiHeadAttnBlock(d, n_heads)
        self.loops = loops

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for _ in range(self.loops):
            h = self.core(h)
        return h


class AttnRes_Transformer(nn.Module):
    """Depth-wise Attention Residuals (Kimi arXiv:2603.15031): softmax read over ALL prior layer outputs."""
    def __init__(self, d: int = 64, depth: int = 4, n_heads: int = 8):
        super().__init__()
        self.blocks = nn.ModuleList([MultiHeadAttnBlock(d, n_heads) for _ in range(depth)])
        self.depth_q = nn.ParameterList([nn.Parameter(torch.zeros(d)) for _ in range(depth)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sources = [x]
        for blk, wq in zip(self.blocks, self.depth_q):
            stack = torch.stack(sources, dim=0)  # (S, B, L, D)
            logits = (F.rms_norm(stack, (stack.shape[-1],)) * wq).sum(dim=-1, keepdim=True)
            alpha = F.softmax(logits, dim=0)
            inp = (alpha * stack).sum(dim=0)
            sources.append(blk(inp) - inp)
        return sum(sources)


def build_zoo() -> list[tuple[str, nn.Module, torch.Tensor, int | None]]:
    x_seq = torch.randn(2, 64, 64)
    x_img = torch.randn(2, 32, 16, 16)
    x_ln = torch.randn(2, 3, 32, 32)
    return [
        ("LinearModel", LinearModel(64), x_seq, 64),
        ("DenseMLP_2L", DenseMLP(64, 2), x_seq, 64),
        ("DenseMLP_6L", DenseMLP(64, 6), x_seq, 64),
        ("Conv2D_LeNet", Conv2D_LeNet(3), x_ln, 1024),
        ("PlainCNN_8L", PlainCNN(32, 8), x_img, 256),
        ("ResNetStack_8L", ResNetStack(32, 8), x_img, 256),
        ("ConvNeXtStack_4L", ConvNeXtStack(32, 4), x_img, 256),
        ("VanillaRNN_2L", VanillaRNN(64, 2), x_seq, 64),
        ("LSTMStack_2L", LSTMStack(64, 2), x_seq, 64),
        ("Transformer_4L_h1", TransformerStack(64, 4, n_heads=1), x_seq, 64),
        ("Transformer_4L_h8", TransformerStack(64, 4, n_heads=8), x_seq, 64),
        ("Transformer_4L_h16", TransformerStack(64, 4, n_heads=16), x_seq, 64),
        ("Transformer_4L_SwiGLU", TransformerStack(64, 4, n_heads=8, use_swiglu=True), x_seq, 64),
        ("LinearAttn_GatedDelta", LinearAttn_GatedDelta(64, 4), x_seq, 64),
        ("SSM_Mamba2_4L", SSM_Mamba2(64, 4, d_state=16), x_seq, 64),
        ("Hybrid_SSM_Attn_3to1", Hybrid_SSM_Attn(64, 4, d_state=16), x_seq, 64),
        ("SparseMoE_TF_8E_k2", SparseMoE_Transformer(64, 4, n_heads=8, n_experts=8, top_k=2), x_seq, 64),
        ("LoopedTransformer_R4", LoopedTransformer(64, loops=4, n_heads=8), x_seq, 64),
        ("AttnRes_Transformer_4L", AttnRes_Transformer(64, 4, n_heads=8), x_seq, 64),
    ]


class ArbitraryRenamedModel_999(nn.Module):
    def __init__(self, inner: nn.Module):
        super().__init__()
        self.zzz_opaque_box_xyz = inner

    def forward(self, inp: torch.Tensor):
        return self.zzz_opaque_box_xyz(inp)


def run_verification_suite(results: dict[str, dict[str, float]]) -> dict[str, Any]:
    # 1. Strict rename invariance (max_abs_diff == 0.0 across ALL 27 extracted numeric features!)
    x_seq = torch.randn(2, 64, 64)
    base_mod = TransformerStack(64, 4, n_heads=8)
    wrapped = ArbitraryRenamedModel_999(base_mod)
    f_orig = extract_graph_primitives(base_mod, x_seq, seq_len=64)
    f_ren = extract_graph_primitives(wrapped, x_seq, seq_len=64)
    max_diff = max(abs(f_orig[k] - f_ren[k]) for k in f_orig)
    assert max_diff == 0.0, f"Rename invariance FAILED! max_abs_diff={max_diff}"

    # 2. PlainCNN vs ResNetStack: identical params_total, distinct skip ratio & phi_depth_graph!
    pc, rn = results["PlainCNN_8L"], results["ResNetStack_8L"]
    assert abs(pc["params_total"] - rn["params_total"]) == 0.0, "PlainCNN vs ResNetStack param mismatch!"
    assert rn["dag_r_res"] > pc["dag_r_res"], f"ResNet r_res {rn['dag_r_res']} <= PlainCNN {pc['dag_r_res']}"
    assert abs(rn["phi_depth_graph"] - pc["phi_depth_graph"]) > 0.05, "PlainCNN vs ResNet depth not separated!"

    # 3. Dense TF vs Looped TF (R=4): identical executed depth, Looped has strictly higher weight reuse / phi_share!
    dtf, ltf = results["Transformer_4L_h8"], results["LoopedTransformer_R4"]
    assert ltf["phi_share_graph"] > dtf["phi_share_graph"] + 0.4, (
        f"Looped phi_share {ltf['phi_share_graph']} not > Dense {dtf['phi_share_graph']}!"
    )
    assert ltf["max_module_calls"] == 4.0 and dtf["max_module_calls"] == 1.0

    # 4. Dense TF vs SparseMoE TF: genuine conditional sparsity params_active < params_total!
    moe = results["SparseMoE_TF_8E_k2"]
    assert moe["phi_sparse_graph"] > 0.3, f"MoE phi_sparse {moe['phi_sparse_graph']} <= 0.3!"
    assert dtf["phi_sparse_graph"] == 0.0, f"Dense phi_sparse {dtf['phi_sparse_graph']} != 0!"

    # 5. Working-memory state cut ordering: Transformer > Hybrid > SSM_Mamba2 > VanillaRNN
    #    (wait: check exact numeric ordering!)
    ws_tf = dtf["work_state_elems_per_sample"]
    ws_hy = results["Hybrid_SSM_Attn_3to1"]["work_state_elems_per_sample"]
    ws_ssm = results["SSM_Mamba2_4L"]["work_state_elems_per_sample"]
    ws_rnn = results["VanillaRNN_2L"]["work_state_elems_per_sample"]
    print(f"  [CHECK] Work-state elems/sample: TF={ws_tf:.0f}, Hybrid={ws_hy:.0f}, SSM={ws_ssm:.0f}, RNN={ws_rnn:.0f}")
    assert ws_tf > ws_hy > ws_ssm > ws_rnn, (
        f"State ordering failed: TF={ws_tf}, Hybrid={ws_hy}, SSM={ws_ssm}, RNN={ws_rnn}"
    )

    # 6. MHA head-splitting discrimination: h=1 vs h=8 vs h=16
    assert results["Transformer_4L_h1"]["attn_subspace_rank_ratio"] == 1.0
    assert abs(results["Transformer_4L_h8"]["attn_subspace_rank_ratio"] - 0.125) < 1e-6
    assert abs(results["Transformer_4L_h16"]["attn_subspace_rank_ratio"] - 0.0625) < 1e-6

    # 7. AttnRes vs Dense TF: shorter skip path / higher depth_r_res or distinct dag_longest_path
    ar = results["AttnRes_Transformer_4L"]
    print(f"  [CHECK] Dense TF DAG=(max={dtf['dag_longest_path']:.0f}, min={dtf['dag_shortest_path']:.0f}, r={dtf['dag_r_res']:.3f}) "
          f"vs AttnRes DAG=(max={ar['dag_longest_path']:.0f}, min={ar['dag_shortest_path']:.0f}, r={ar['dag_r_res']:.3f})")
    assert ar["dag_longest_path"] != dtf["dag_longest_path"] or ar["dag_shortest_path"] != dtf["dag_shortest_path"]

    return {
        "rename_invariance_max_abs_diff": float(max_diff),
        "plain_vs_resnet_identical_params": True,
        "plain_vs_resnet_r_res": [pc["dag_r_res"], rn["dag_r_res"]],
        "dense_vs_looped_phi_share": [dtf["phi_share_graph"], ltf["phi_share_graph"]],
        "dense_vs_moe_phi_sparse": [dtf["phi_sparse_graph"], moe["phi_sparse_graph"]],
        "work_state_order_tf_hy_ssm_rnn": [ws_tf, ws_hy, ws_ssm, ws_rnn],
        "mha_subspace_ratios_h1_h8_h16": [
            results["Transformer_4L_h1"]["attn_subspace_rank_ratio"],
            results["Transformer_4L_h8"]["attn_subspace_rank_ratio"],
            results["Transformer_4L_h16"]["attn_subspace_rank_ratio"],
        ],
        "all_checks_passed": True,
    }


def main() -> None:
    zoo = build_zoo()
    results: dict[str, dict[str, float]] = {}
    rows = []
    print("[GRAPH] Tracing 19 executable PyTorch topologies (CPU pre-training graph trace, NO training)...")
    for label, mod, inp, sl in zoo:
        feats = extract_graph_primitives(mod, inp, seq_len=sl)
        results[label] = feats
        rows.append({"topology": label, **feats})
        print(
            f"  {label:24s} | P_tot={feats['params_total']:8.0f} P_act={feats['params_active']:8.0f} "
            f"| share={feats['phi_share_graph']:.2f} depth={feats['phi_depth_graph']:.2f} "
            f"(r={feats['dag_r_res']:.2f}) route={feats['phi_route_graph']:.2f} "
            f"mem={feats['phi_work_state_ratio']:.2f} sp={feats['phi_sparse_graph']:.2f} "
            f"| fb={feats['flops_fwd_bwd_exact']:.2e}"
        )

    print("[GRAPH] Running invariance & topology discrimination verification suite...")
    checks = run_verification_suite(results)
    print(f"[GRAPH] ALL VERIFICATION CHECKS PASSED: {checks}")

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps({"topologies": results, "verification_checks": checks}, indent=2))
    pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
    print(f"[OK] Saved {OUT_JSON} and {OUT_CSV}")


if __name__ == "__main__":
    main()
