#!/usr/bin/env python3
"""Zero-Lookup Computation-Graph Primitive Extractor v2 (ZERO training, ZERO name inspection).

Extends v1 (`graph_primitive_extractor.py`) with 6 strictly name-blind causal probes:
  1. `dag_op_lmax / dag_op_lmin / dag_op_r_res / phi_op_depth_causal / phi_res_dilution`:
     Counts ONLY >=2D parameterized operator transforms along the autograd DAG (zero weight on
     pure softmax/stack/add/1D-norm depth aggregations -> fixes the 41 AttnRes-TF counterexample!).
  2. `phi_shift_equivariance` (`phi_shift_cos_out`, `phi_shift_cos_jac`):
     Controlled window-shift equivariance probe in embedding space (separates RoPE / SSM / GDN /
     TCN / LSTM from absolute positional embeddings -> fixes W512 <-> W2048 LOTO!).
  3. `phi_spatial_equiv`:
     2D cyclic shift invariance probe on image inputs (separates GAP-CNN / ConvNeXt from MLP / ViT
     -> addresses V <-> VP!).
  4. `phi_grad_horizon` & `phi_layer_grad_cond`:
     Universal Jacobian propagation ratio ||dy_{L-1}/dE_4|| / ||dy_{L-1}/dE_{L-5}|| & 2D-layer
     gradient norm conditioning (replaces architecture-specific retention hooks!).
  5. `phi_selective_erase`:
     Controlled same-key vs orthogonal-key overwrite perturbation probe in embedding space
     (separates Delta-rule error-correcting overwrite [GDN] from additive decay [Mamba-2]!).

STRICT RULE: NEVER reads type(m).__name__, module/attribute names, model IDs, or lookup tables!
"""
from __future__ import annotations

import math
import sys
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from graph_primitive_extractor import extract_graph_primitives


def _is_2d_param_node(node: Any) -> bool:
    """Return True if an autograd node directly consumes a >=2D leaf Parameter (no name check!)."""
    if node is None:
        return False
    # Direct or 1-hop transpose/view to AccumulateGrad(var) with var.ndim >= 2
    seen = {node}
    frontier = [(node, 0)]
    while frontier:
        cur, depth = frontier.pop(0)
        for fn, _ in getattr(cur, "next_functions", ()):
            if fn is None or fn in seen:
                continue
            seen.add(fn)
            var = getattr(fn, "variable", None)
            if var is not None:
                if var.requires_grad and var.ndim >= 2:
                    return True
                continue
            if depth < 1:
                frontier.append((fn, depth + 1))
    return False


def _autograd_op_weighted_paths(
    out: torch.Tensor,
    target_tensor: torch.Tensor,
) -> tuple[int, int]:
    """Compute (longest, shortest) 2D-operator-weighted paths from `out` back to `target_tensor`.

    Nodes whose direct (<=1-hop) inputs contain a >=2D trainable parameter have weight 1;
    all routing/aggregation/softmax/stack/elementwise/1D-norm nodes have weight 0.
    """
    start = out.grad_fn
    tgt_id = id(target_tensor)
    if start is None or not target_tensor.requires_grad:
        return 0, 0

    adj: dict[Any, list[Any]] = {}
    targets: set[Any] = set()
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
            if var is not None and id(var) == tgt_id:
                targets.add(fn)
            children.append(fn)
            if fn not in visited:
                stack.append(fn)
        adj[node] = children

    if not targets:
        # Fallback: target_tensor is non-leaf intermediate with grad_fn
        t_fn = target_tensor.grad_fn
        if t_fn is not None and t_fn in adj:
            targets.add(t_fn)
    if not targets:
        return 0, 0

    rev_adj: dict[Any, list[Any]] = {n: [] for n in adj}
    for u, vs in adj.items():
        for v in vs:
            rev_adj.setdefault(v, []).append(u)

    can_reach: set[Any] = set(targets)
    q = deque(targets)
    while q:
        v = q.popleft()
        for u in rev_adj.get(v, ()):
            if u not in can_reach:
                can_reach.add(u)
                q.append(u)

    if start not in can_reach:
        return 0, 0

    node_w = {n: (1 if _is_2d_param_node(n) else 0) for n in can_reach}

    # Topological order on `can_reach` subgraph (Kahn)
    indeg: dict[Any, int] = {n: 0 for n in can_reach}
    for u in can_reach:
        for v in adj.get(u, ()):
            if v in can_reach:
                indeg[v] += 1
    topo: list[Any] = []
    tq = deque([n for n, d in indeg.items() if d == 0])
    while tq:
        u = tq.popleft()
        topo.append(u)
        for v in adj.get(u, ()):
            if v in can_reach:
                indeg[v] -= 1
                if indeg[v] == 0:
                    tq.append(v)

    d_max: dict[Any, int] = {start: node_w[start]}
    d_min: dict[Any, int] = {start: node_w[start]}
    for u in topo:
        if u not in d_max:
            continue
        for v in adj.get(u, ()):
            if v in can_reach:
                w = node_w[v]
                cand_max = d_max[u] + w
                cand_min = d_min[u] + w
                if v not in d_max or cand_max > d_max[v]:
                    d_max[v] = cand_max
                if v not in d_min or cand_min < d_min[v]:
                    d_min[v] = cand_min

    valid_t = [t for t in targets if t in d_max]
    if not valid_t:
        return 0, 0
    return int(max(d_max[t] for t in valid_t)), int(min(d_min[t] for t in valid_t))


def _first_seq_tensor_hook(module: nn.Module, x: torch.Tensor, replace_fn=None) -> tuple[dict[str, Any], torch.Tensor]:
    """Run forward while intercepting the FIRST 3D floating tensor (no module/class name check!)."""
    captured: dict[str, Any] = {"tensor": None, "fired": False}
    hooks = []

    def hk(mod: nn.Module, inp: Any, outp: Any):
        if captured["fired"]:
            return None
        t = outp[0] if isinstance(outp, tuple) else outp
        if torch.is_tensor(t) and t.is_floating_point() and t.ndim == 3:
            captured["fired"] = True
            if replace_fn is not None:
                new_t = replace_fn(t)
                captured["tensor"] = new_t
                if isinstance(outp, tuple):
                    return (new_t,) + outp[1:]
                return new_t
            else:
                if not t.requires_grad:
                    t = t.detach().requires_grad_(True)
                    captured["tensor"] = t
                    if isinstance(outp, tuple):
                        return (t,) + outp[1:]
                    return t
                t.retain_grad()
                captured["tensor"] = t
        return None

    for sub in module.modules():
        # Only leaf modules so we intercept the embedding/projection output BEFORE pos_emb add!
        if len(list(sub.children())) == 0:
            hooks.append(sub.register_forward_hook(hk))
    try:
        out = module(x)
    finally:
        for h in hooks:
            h.remove()
    y = out[0] if isinstance(out, tuple) else out
    return captured, y


def _compute_dag_op_and_grad_probes(
    module: nn.Module,
    x: torch.Tensor,
) -> dict[str, float]:
    """Zero-lookup operator-weighted DAG paths, Jacobian horizon, and 2D gradient conditioning."""
    module.eval()
    module.zero_grad(set_to_none=True)
    res: dict[str, float] = {
        "dag_op_lmax": 0.0,
        "dag_op_lmin": 0.0,
        "dag_op_r_res": 0.0,
        "phi_op_depth_causal": 0.0,
        "phi_res_dilution": 1.0,
        "phi_grad_horizon": 0.0,
        "phi_grad_far_log10": 0.0,
        "phi_layer_grad_cond": 0.0,
    }

    if x.is_floating_point():
        x_req = x.detach().clone().requires_grad_(True)
        out = module(x_req)
        y = out[0] if isinstance(out, tuple) else out
        lmax_op, lmin_op = _autograd_op_weighted_paths(y, x_req)
        res["dag_op_lmax"] = float(lmax_op)
        res["dag_op_lmin"] = float(lmin_op)
        r_res = float(np.clip(1.0 - (lmin_op / max(lmax_op, 1)), 0.0, 0.99)) if lmax_op > 0 else 0.0
        res["dag_op_r_res"] = r_res
        res["phi_op_depth_causal"] = float(r_res / math.log1p(max(lmax_op, 1))) if lmax_op > 0 else 0.0

        gen = torch.Generator(device=y.device)
        gen.manual_seed(17)
        u = torch.randn(y.shape, generator=gen, device=y.device, dtype=y.dtype)
        (y * u).sum().backward()
        g2d = [float(p.grad.detach().float().norm().item()) for p in module.parameters() if p.grad is not None and p.ndim >= 2]
        g2d_nz = [g for g in g2d if g > 1e-15]
        if len(g2d_nz) >= 2:
            res["phi_layer_grad_cond"] = float(math.log10(max(g2d_nz) / max(min(g2d_nz), 1e-15)))
        module.zero_grad(set_to_none=True)
        return res

    # Integer token sequence input -> intercept first 3D floating embedding tensor E
    captured, y = _first_seq_tensor_hook(module, x)
    emb_t = captured["tensor"]
    if emb_t is None:
        return res
    lmax_op, lmin_op = _autograd_op_weighted_paths(y, emb_t)
    res["dag_op_lmax"] = float(lmax_op)
    res["dag_op_lmin"] = float(lmin_op)
    r_res = float(np.clip(1.0 - (lmin_op / max(lmax_op, 1)), 0.0, 0.99)) if lmax_op > 0 else 0.0
    res["dag_op_r_res"] = r_res
    res["phi_op_depth_causal"] = float(r_res / math.log1p(max(lmax_op, 1))) if lmax_op > 0 else 0.0

    # Backprop from final token output y[:, -1] back to embedding tensor E
    if y.ndim == 3:
        y_end = y[:, -1, :]
    else:
        y_end = y
    gen = torch.Generator(device=y_end.device)
    gen.manual_seed(17)
    u = torch.randn(y_end.shape, generator=gen, device=y_end.device, dtype=y_end.dtype)
    (y_end * u).sum().backward()

    if emb_t.grad is not None:
        g_e = emb_t.grad.detach().float()  # (B, L, D)
        seq_l = g_e.shape[1]
        pos_near = max(0, seq_l - 5)
        pos_far = min(4, pos_near)
        gn = float(g_e[:, pos_near, :].norm().item())
        gf = float(g_e[:, pos_far, :].norm().item())
        res["phi_grad_horizon"] = float(math.log10((gf + 1e-12) / (gn + 1e-12)))
        res["phi_grad_far_log10"] = float(math.log10(gf + 1e-12))

    g2d = [float(p.grad.detach().float().norm().item()) for p in module.parameters() if p.grad is not None and p.ndim >= 2]
    g2d_nz = [g for g in g2d if g > 1e-15]
    if len(g2d_nz) >= 2:
        res["phi_layer_grad_cond"] = float(math.log10(max(g2d_nz) / max(min(g2d_nz), 1e-15)))
    module.zero_grad(set_to_none=True)
    return res


def _compute_shift_equivariance(module: nn.Module, x_tok: torch.Tensor) -> dict[str, float]:
    """Measure translation equivariance on integer sequence inputs (RoPE/SSM/GDN/TCN vs abs_pos)."""
    if x_tok.is_floating_point() or x_tok.ndim != 2 or x_tok.shape[1] < 48:
        return {"phi_shift_cos_out": 0.0, "phi_shift_cos_jac": 0.0, "phi_shift_equivariance": 0.0}

    seq_l = x_tok.shape[1]
    win = 12
    s1 = 4
    s2 = min(seq_l - win - 2, 36)
    x_one = x_tok[:1]

    # Measure empirical std of embedding first so perturbations sit at natural scale
    cap0, _ = _first_seq_tensor_hook(module, x_one)
    if cap0["tensor"] is None:
        return {"phi_shift_cos_out": 0.0, "phi_shift_cos_jac": 0.0, "phi_shift_equivariance": 0.0}
    d_emb = int(cap0["tensor"].shape[-1])
    e_std = max(float(cap0["tensor"].detach().float().std().item()), 0.02)

    gen = torch.Generator()
    gen.manual_seed(101)
    pat = torch.randn(1, win, d_emb, generator=gen) * e_std

    def _run_at(s_pos: int) -> tuple[torch.Tensor, np.ndarray]:
        module.zero_grad(set_to_none=True)

        def _repl(t: torch.Tensor) -> torch.Tensor:
            e = torch.zeros_like(t, dtype=t.dtype)
            e[:, s_pos : s_pos + win, :] = pat.to(device=t.device, dtype=t.dtype)
            return e.detach().requires_grad_(True)

        cap, y = _first_seq_tensor_hook(module, x_one, replace_fn=_repl)
        e_in = cap["tensor"]
        if y.ndim == 3:
            y_pos = y[0, s_pos + win - 1, :]
        else:
            y_pos = y[0]
        y_vec = y_pos.detach().float().clone()
        gen_u = torch.Generator(device=y_pos.device)
        gen_u.manual_seed(202)
        u = torch.randn(y_pos.shape, generator=gen_u, device=y_pos.device, dtype=y_pos.dtype)
        (y_pos * u).sum().backward()
        jac_prof = e_in.grad[0, s_pos : s_pos + win, :].detach().float().norm(dim=-1).cpu().numpy()
        module.zero_grad(set_to_none=True)
        return y_vec, jac_prof

    y1, j1 = _run_at(s1)
    y2, j2 = _run_at(s2)

    c_out = float(F.cosine_similarity(y1.unsqueeze(0), y2.unsqueeze(0), dim=-1).item())
    n1, n2 = float(np.linalg.norm(j1)), float(np.linalg.norm(j2))
    c_jac = float(np.dot(j1, j2) / max(n1 * n2, 1e-12))
    # Combine strictly bounded [0, 1]-like equivariance score (0.5 * out + 0.5 * jac)
    comb = float(0.5 * max(0.0, c_out) + 0.5 * max(0.0, c_jac))
    return {
        "phi_shift_cos_out": float(c_out) if math.isfinite(c_out) else 0.0,
        "phi_shift_cos_jac": float(c_jac) if math.isfinite(c_jac) else 0.0,
        "phi_shift_equivariance": float(comb) if math.isfinite(comb) else 0.0,
    }


def _compute_spatial_equiv(module: nn.Module, x_img: torch.Tensor) -> float:
    """Measure 2D cyclic translation invariance on image inputs (B, C, H, W)."""
    if (not x_img.is_floating_point()) or x_img.ndim != 4:
        return 0.0
    module.eval()
    cos_vals = []
    with torch.no_grad():
        y0 = module(x_img).float().reshape(x_img.shape[0], -1)
        for dy, dx in ((4, 4), (8, 12)):
            xr = torch.roll(x_img, shifts=(dy, dx), dims=(-2, -1))
            yr = module(xr).float().reshape(x_img.shape[0], -1)
            cv = F.cosine_similarity(y0, yr, dim=-1).mean().item()
            if math.isfinite(cv):
                cos_vals.append(float(cv))
    return float(np.mean(cos_vals)) if cos_vals else 0.0


def _compute_selective_erase(module: nn.Module, x_tok: torch.Tensor) -> dict[str, float]:
    """Controlled same-key vs orthogonal-key overwrite probe (Delta-rule vs additive decay!)."""
    if x_tok.is_floating_point() or x_tok.ndim != 2 or x_tok.shape[1] < 32:
        return {"phi_selective_erase": 0.0, "phi_erase_log_ratio": 0.0, "phi_key_coupling_mag": 0.0, "erase_s_same": 0.0, "erase_s_orth": 0.0}

    x_one = x_tok[:1, :32]
    cap0, _ = _first_seq_tensor_hook(module, x_one)
    if cap0["tensor"] is None:
        return {"phi_selective_erase": 0.0, "phi_erase_log_ratio": 0.0, "phi_key_coupling_mag": 0.0, "erase_s_same": 0.0, "erase_s_orth": 0.0}
    d_emb = int(cap0["tensor"].shape[-1])
    e_std = max(float(cap0["tensor"].detach().float().std().item()), 0.05)

    t_old, t_new, t_qry = 2, 14, 31
    s_same_list, s_orth_list, lr_list, lr_abs_list = [], [], [], []

    for draw in range(8):
        gen = torch.Generator()
        gen.manual_seed(500 + draw)
        raw = torch.randn(4, d_emb, generator=gen)
        # Gram-Schmidt orthonormal basis (k, k_orth, v1, v2)
        q_mat, _ = torch.linalg.qr(raw.T)
        k_vec = q_mat[:, 0] * (e_std * math.sqrt(d_emb) * 0.5)
        k_orth = q_mat[:, 1] * (e_std * math.sqrt(d_emb) * 0.5)
        v1 = q_mat[:, 2] * (e_std * math.sqrt(d_emb) * 0.5)
        v2 = q_mat[:, 3] * (e_std * math.sqrt(d_emb) * 0.5)

        def _probe_seq(k_mid: torch.Tensor) -> tuple[float, float]:
            module.zero_grad(set_to_none=True)

            def _repl(t: torch.Tensor) -> torch.Tensor:
                e = torch.zeros_like(t, dtype=t.dtype)
                e[0, t_old] = (k_vec + v1).to(device=t.device, dtype=t.dtype)
                e[0, t_new] = (k_mid + v2).to(device=t.device, dtype=t.dtype)
                e[0, t_qry] = k_vec.to(device=t.device, dtype=t.dtype)
                return e.detach().requires_grad_(True)

            cap, y = _first_seq_tensor_hook(module, x_one, replace_fn=_repl)
            e_in = cap["tensor"]
            y_end = y[0, t_qry] if y.ndim == 3 else y[0]
            gen_u = torch.Generator(device=y_end.device)
            gen_u.manual_seed(900 + draw)
            u = torch.randn(y_end.shape, generator=gen_u, device=y_end.device, dtype=y_end.dtype)
            (y_end * u).sum().backward()
            g_old = float(e_in.grad[0, t_old].detach().float().norm().item())
            g_new = float(e_in.grad[0, t_new].detach().float().norm().item())
            module.zero_grad(set_to_none=True)
            return g_old, g_new

        go_s, gn_s = _probe_seq(k_vec)
        go_o, gn_o = _probe_seq(k_orth)
        ss = go_s / (go_s + gn_s + 1e-12)
        so = go_o / (go_o + gn_o + 1e-12)
        lratio = math.log10((go_o + 1e-12) / (go_s + 1e-12))
        s_same_list.append(ss)
        s_orth_list.append(so)
        lr_list.append(lratio)
        lr_abs_list.append(abs(lratio))

    ss_m = float(np.mean(s_same_list))
    so_m = float(np.mean(s_orth_list))
    return {
        "phi_selective_erase": float(so_m - ss_m),
        "phi_erase_log_ratio": float(np.mean(lr_list)),
        "phi_key_coupling_mag": float(np.mean(lr_abs_list)),
        "erase_s_same": ss_m,
        "erase_s_orth": so_m,
    }


def extract_graph_primitives_v2(
    module: nn.Module,
    x: torch.Tensor,
    *,
    x_horizon: torch.Tensor | None = None,
) -> dict[str, float]:
    """Extract v1 + v2 zero-lookup computation-graph & causal perturbation primitives."""
    # Ensure pristine state before & after
    was_train = module.training
    module.eval()
    try:
        prims = dict(extract_graph_primitives(module, x))
        dag_grad = _compute_dag_op_and_grad_probes(module, x_horizon if x_horizon is not None else x)
        prims.update(dag_grad)
        if prims["dag_op_lmax"] > 0:
            prims["phi_res_dilution"] = float(prims["dag_longest_path"] / max(prims["dag_op_lmax"], 1.0))

        shift_d = _compute_shift_equivariance(module, x)
        prims.update(shift_d)
        prims["phi_spatial_equiv"] = _compute_spatial_equiv(module, x)
        erase_d = _compute_selective_erase(module, x)
        prims.update(erase_d)
    finally:
        module.zero_grad(set_to_none=True)
        module.train(was_train)
    return prims
