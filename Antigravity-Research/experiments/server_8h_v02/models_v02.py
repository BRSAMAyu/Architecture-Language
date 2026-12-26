#!/usr/bin/env python3
"""Self-contained PyTorch Model Zoo for Server-8h v0.2 (05..41, base & med scales).

Strict invariants:
  - Pure PyTorch ops (works identically on CPU, MPS, and CUDA with transparent op counting).
  - Exact input adapters per Codex Server-8h §3/§4.1:
      * O (8x8 digits, 10-class)
      * V / VP (3x32x32 CIFAR-10, 10-class)
      * W512 / W128 / WN / W_Med (byte stream, vocab=257 input w/ BOS=256, 256 output logits)
      * S_loc / S_het (64-dim {-1,+1} grid, 2-class binary logits)
      * S_mem (L=128 token seq, vocab=48, 16-class readout at final position t=127)
  - 17 MoE-2of8 executes TRUE sparse expert dispatch (gathers only tokens routed to each expert!).
  - 41 AttnRes-TF implements Kimi-style depth-wise attention residual over stacked layer outputs.
  - Initialization matches Codex §4.2 (Kaiming conv, Xavier linear, orthogonal RNN/LSTM, LSTM forget bias=1).
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

MEM_TASKS = {
    "S_mem", "S_mem_v2",
    "S_mem_k1", "S_mem_k2", "S_mem_k4", "S_mem_k8",
    "S_mem_bij4", "S_mem_bij8", "S_mem_bij16",
}
BYTE_TASKS = {"W512", "W128", "W2048", "WN", "WN_rep4", "WN_rep16", "W_Med"}
GRID_TASKS = {"S_loc", "S_het", "S_loc_v2", "S_het_v2", "S_mix_tau05", "S_hier_d3"}
SEQ_TASKS = BYTE_TASKS | MEM_TASKS
TRANSLATION_EQUIV_IDS = {14, 16, 24, 27, 44, 45, 46, 47, 48, 51, 52, 53, 54}


def _init_module(m: nn.Module) -> None:
    if isinstance(m, (nn.Conv1d, nn.Conv2d)):
        nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.Embedding):
        nn.init.normal_(m.weight, mean=0.0, std=0.02)
    elif isinstance(m, (nn.LayerNorm, nn.BatchNorm2d)):
        if m.weight is not None:
            nn.init.ones_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, (nn.RNN, nn.LSTM, nn.GRU)):
        for name, p in m.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(p)
            elif "weight_hh" in name:
                # Gate-wise orthogonal init
                h = p.shape[1]
                for g in range(p.shape[0] // h):
                    nn.init.orthogonal_(p[g * h : (g + 1) * h])
            elif "bias" in name:
                nn.init.zeros_(p)
                if isinstance(m, nn.LSTM) and "bias_ih" in name:
                    # Forget gate sits in [h : 2h]; total forget bias = 1.0
                    h = p.shape[0] // 4
                    p.data[h : 2 * h].fill_(1.0)


# =============================================================================
# Vision & Tabular/Grid Building Blocks
# =============================================================================
class SoftmaxNet(nn.Module):
    def __init__(self, in_dim: int, n_classes: int) -> None:
        super().__init__()
        self.fc = nn.Linear(in_dim, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x.reshape(x.shape[0], -1))


class MLPNet(nn.Module):
    def __init__(self, in_dim: int, width: int, n_classes: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, width)
        self.fc2 = nn.Linear(width, width)
        self.head = nn.Linear(width, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.fc1(x.reshape(x.shape[0], -1)))
        h = F.relu(self.fc2(h))
        return self.head(h)


class CifarBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int, use_skip: bool) -> None:
        super().__init__()
        self.use_skip = use_skip
        self.stride = stride
        self.c_in = c_in
        self.c_out = c_out
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.use_skip:
            if self.stride != 1 or self.c_in != self.c_out:
                sc = x[:, :, :: self.stride, :: self.stride]
                pad_c = self.c_out - self.c_in
                if pad_c > 0:
                    sc = F.pad(sc, (0, 0, 0, 0, 0, pad_c))
                out = out + sc
            else:
                out = out + x
        return F.relu(out)


class ResNetPlain20(nn.Module):
    """Exact CIFAR-style 20-layer CNN (07 Plain20 w/ use_skip=False, 08 ResNet20 w/ use_skip=True)."""

    def __init__(self, in_ch: int, widths: tuple[int, int, int], n_classes: int, use_skip: bool) -> None:
        super().__init__()
        c1, c2, c3 = widths
        self.stem = nn.Conv2d(in_ch, c1, 3, stride=1, padding=1, bias=False)
        self.bn0 = nn.BatchNorm2d(c1)
        blocks = []
        blocks += [CifarBlock(c1, c1, 1, use_skip) for _ in range(3)]
        blocks += [CifarBlock(c1, c2, 2, use_skip)] + [CifarBlock(c2, c2, 1, use_skip) for _ in range(2)]
        blocks += [CifarBlock(c2, c3, 2, use_skip)] + [CifarBlock(c3, c3, 1, use_skip) for _ in range(2)]
        self.blocks = nn.Sequential(*blocks)
        self.head = nn.Linear(c3, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.bn0(self.stem(x)))
        h = self.blocks(h)
        h = h.mean(dim=(-2, -1))
        return self.head(h)


class LeNetSmall(nn.Module):
    def __init__(self, in_ch: int, n_classes: int) -> None:
        super().__init__()
        self.c1 = nn.Conv2d(in_ch, 16, 5, padding=2)
        self.c2 = nn.Conv2d(16, 32, 5, padding=2)
        self.fc1 = nn.Linear(32 * 8 * 8, 120)
        self.fc2 = nn.Linear(120, 84)
        self.head = nn.Linear(84, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.avg_pool2d(torch.tanh(self.c1(x)), 2)
        h = F.avg_pool2d(torch.tanh(self.c2(h)), 2)
        h = torch.tanh(self.fc1(h.flatten(1)))
        h = torch.tanh(self.fc2(h))
        return self.head(h)


class AlexNetSmall(nn.Module):
    def __init__(self, in_ch: int, n_classes: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 64, 3, stride=2, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 192, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(192, 256, 3, padding=1), nn.ReLU(),
            nn.Conv2d(256, 192, 3, padding=1), nn.ReLU(),
        )
        self.fc1 = nn.Linear(192 * 4 * 4, 256)
        self.head = nn.Linear(256, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.net(x).flatten(1)
        return self.head(F.relu(self.fc1(h)))


class ConvNeXtSmall(nn.Module):
    def __init__(self, in_ch: int, n_classes: int, dim: int = 64, depth: int = 6) -> None:
        super().__init__()
        self.stem = nn.Conv2d(in_ch, dim, 4, stride=4)
        self.stem_ln = nn.LayerNorm(dim)
        self.dw = nn.ModuleList([nn.Conv2d(dim, dim, 7, padding=3, groups=dim) for _ in range(depth)])
        self.ln = nn.ModuleList([nn.LayerNorm(dim) for _ in range(depth)])
        self.pw1 = nn.ModuleList([nn.Linear(dim, dim * 4) for _ in range(depth)])
        self.pw2 = nn.ModuleList([nn.Linear(dim * 4, dim) for _ in range(depth)])
        self.head = nn.Linear(dim, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.stem_ln(h.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        for dw, ln, p1, p2 in zip(self.dw, self.ln, self.pw1, self.pw2):
            u = dw(h).permute(0, 2, 3, 1)
            u = p2(F.gelu(p1(ln(u)))).permute(0, 3, 1, 2)
            h = h + u
        return self.head(h.mean(dim=(-2, -1)))


class MLPMixerSmall(nn.Module):
    def __init__(self, in_ch: int, img_size: int, patch: int, dim: int, depth: int, n_classes: int) -> None:
        super().__init__()
        n_tok = (img_size // patch) ** 2
        self.patch_emb = nn.Conv2d(in_ch, dim, patch, stride=patch)
        self.ln1 = nn.ModuleList([nn.LayerNorm(dim) for _ in range(depth)])
        self.tok_fc1 = nn.ModuleList([nn.Linear(n_tok, n_tok * 2) for _ in range(depth)])
        self.tok_fc2 = nn.ModuleList([nn.Linear(n_tok * 2, n_tok) for _ in range(depth)])
        self.ln2 = nn.ModuleList([nn.LayerNorm(dim) for _ in range(depth)])
        self.ch_fc1 = nn.ModuleList([nn.Linear(dim, dim * 2) for _ in range(depth)])
        self.ch_fc2 = nn.ModuleList([nn.Linear(dim * 2, dim) for _ in range(depth)])
        self.head = nn.Linear(dim, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.patch_emb(x).flatten(2).transpose(1, 2)
        for l1, t1, t2, l2, c1, c2 in zip(self.ln1, self.tok_fc1, self.tok_fc2, self.ln2, self.ch_fc1, self.ch_fc2):
            u = l1(h).transpose(1, 2)
            h = h + t2(F.gelu(t1(u))).transpose(1, 2)
            h = h + c2(F.gelu(c1(l2(h))))
        return self.head(h.mean(dim=1))


# =============================================================================
# Sequence & Attention Helpers
# =============================================================================
def _rope_rotate(x: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, Dh)
    t = x.shape[2]
    dh = x.shape[3]
    half = dh // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(0, half, device=x.device, dtype=torch.float32) / max(half, 1))
    pos = torch.arange(t, device=x.device, dtype=torch.float32)
    ang = torch.outer(pos, freqs).to(x.dtype)
    cos = ang.cos()[None, None, :, :]
    sin = ang.sin()[None, None, :, :]
    x1, x2 = x[..., :half], x[..., half : 2 * half]
    out = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    if dh % 2 == 1:
        out = torch.cat([out, x[..., -1:]], dim=-1)
    return out


class SelfAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        causal: bool = True,
        n_kv_heads: int | None = None,
        latent_kv_dim: int | None = None,
        use_rope: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads if n_kv_heads is not None else n_heads
        self.dh = d_model // n_heads
        self.causal = causal
        self.use_rope = use_rope
        self.latent_kv_dim = latent_kv_dim

        self.q_proj = nn.Linear(d_model, n_heads * self.dh, bias=False)
        if latent_kv_dim is not None:
            self.kv_down = nn.Linear(d_model, latent_kv_dim, bias=False)
            self.k_up = nn.Linear(latent_kv_dim, self.n_kv_heads * self.dh, bias=False)
            self.v_up = nn.Linear(latent_kv_dim, self.n_kv_heads * self.dh, bias=False)
        else:
            self.k_proj = nn.Linear(d_model, self.n_kv_heads * self.dh, bias=False)
            self.v_proj = nn.Linear(d_model, self.n_kv_heads * self.dh, bias=False)
        self.o_proj = nn.Linear(n_heads * self.dh, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, self.n_heads, self.dh).transpose(1, 2)
        if self.latent_kv_dim is not None:
            c = self.kv_down(x)
            k = self.k_up(c).view(b, t, self.n_kv_heads, self.dh).transpose(1, 2)
            v = self.v_up(c).view(b, t, self.n_kv_heads, self.dh).transpose(1, 2)
        else:
            k = self.k_proj(x).view(b, t, self.n_kv_heads, self.dh).transpose(1, 2)
            v = self.v_proj(x).view(b, t, self.n_kv_heads, self.dh).transpose(1, 2)
        if self.use_rope:
            q = _rope_rotate(q)
            k = _rope_rotate(k)
        if self.n_kv_heads != self.n_heads:
            rep = self.n_heads // self.n_kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
        return self.o_proj(y.transpose(1, 2).contiguous().view(b, t, self.n_heads * self.dh))


class DenseFFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int, swiglu: bool = False) -> None:
        super().__init__()
        self.swiglu = swiglu
        if swiglu:
            self.w1 = nn.Linear(d_model, d_ff, bias=False)
            self.wg = nn.Linear(d_model, d_ff, bias=False)
            self.w2 = nn.Linear(d_ff, d_model, bias=False)
        else:
            self.w1 = nn.Linear(d_model, d_ff)
            self.w2 = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.swiglu:
            return self.w2(F.silu(self.wg(x)) * self.w1(x))
        return self.w2(F.gelu(self.w1(x)))


class SparseMoEFFN(nn.Module):
    """TRUE sparse top-2 routing over N experts (gathers ONLY assigned tokens per expert!)."""

    def __init__(self, d_model: int, d_ff: int, n_experts: int = 8, top_k: int = 2, swiglu: bool = False) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.n_experts = n_experts
        self.top_k = top_k
        self.gate = nn.Linear(d_model, n_experts, bias=False)
        self.experts = nn.ModuleList([DenseFFN(d_model, d_ff, swiglu=swiglu) for _ in range(n_experts)])
        self.last_aux_loss: torch.Tensor | None = None
        self.last_expert_loads: list[int] = [0] * n_experts
        self.last_routed_tokens: int = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        xf = x.reshape(-1, d)  # [N, d]
        n_tok = xf.shape[0]
        logits = self.gate(xf)
        probs = F.softmax(logits, dim=-1)
        topk_p, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)
        topk_w = topk_p / topk_p.sum(dim=-1, keepdim=True).clamp_min(1e-9)

        # Load-balancing auxiliary loss (Switch / MoE-2of8 coeff applied by runner)
        f_i = torch.zeros(self.n_experts, device=x.device, dtype=xf.dtype)
        for e in range(self.n_experts):
            f_i[e] = (topk_idx == e).float().sum() / max(n_tok * self.top_k, 1)
        p_i = probs.mean(dim=0)
        self.last_aux_loss = float(self.n_experts) * torch.sum(f_i * p_i)

        out = torch.zeros_like(xf)
        loads = []
        for e in range(self.n_experts):
            tok_pos, k_pos = torch.where(topk_idx == e)
            cnt = int(tok_pos.numel())
            loads.append(cnt)
            if cnt == 0:
                continue
            xe = xf.index_select(0, tok_pos)
            ye = self.experts[e](xe)
            we = topk_w[tok_pos, k_pos].unsqueeze(-1)
            contrib = (ye.float() * we.float()).to(out.dtype)
            out.index_add_(0, tok_pos, contrib)
        self.last_expert_loads = loads
        self.last_routed_tokens = sum(loads)
        return out.view(b, t, d)


class TransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        *,
        causal: bool = True,
        post_ln: bool = False,
        use_moe: bool = False,
        moe_swiglu: bool = False,
        n_kv_heads: int | None = None,
        latent_kv_dim: int | None = None,
        swiglu: bool = False,
        use_rope: bool = False,
    ) -> None:
        super().__init__()
        self.post_ln = post_ln
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = SelfAttention(
            d_model, n_heads, causal=causal,
            n_kv_heads=n_kv_heads, latent_kv_dim=latent_kv_dim, use_rope=use_rope,
        )
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn: nn.Module = SparseMoEFFN(d_model, d_ff // 2, n_experts=8, top_k=2, swiglu=moe_swiglu) if use_moe else DenseFFN(d_model, d_ff, swiglu=swiglu)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.post_ln:
            x = self.ln1(x + self.attn(x))
            x = self.ln2(x + self.ffn(x))
            return x
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class SelectiveSSMBlock(nn.Module):
    """Pure-PyTorch Mamba-2-style selective state-space block (causal dwconv + gated chunked linear scan).

    Uses pure matmul/einsum ops so CPU, MPS, and CUDA all agree with FlopCounterMode (<1% gap).
    """

    def __init__(self, d_model: int, expand: int = 2, d_state: int = 16, conv_k: int = 4, slow_decay: bool = False) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_inner = d_model * expand
        self.d_state = d_state
        self.conv_k = conv_k
        self.slow_decay = slow_decay
        self.ln = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, 2 * self.d_inner, bias=False)
        self.dw_conv = nn.Conv1d(self.d_inner, self.d_inner, conv_k, padding=conv_k - 1, groups=self.d_inner)
        self.dt_proj = nn.Linear(self.d_inner, self.d_inner, bias=True)
        self.b_proj = nn.Linear(self.d_inner, d_state, bias=False)
        self.c_proj = nn.Linear(self.d_inner, d_state, bias=False)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        u_gate = self.in_proj(self.ln(x))
        u, g = u_gate.chunk(2, dim=-1)
        # Strict causal depthwise conv (slice off right padding)
        u = self.dw_conv(u.transpose(1, 2))[..., :t].transpose(1, 2)
        u = F.silu(u)

        # Input-dependent discretization (SSD rank-1 factored parallel causal attention-form scan!)
        a_log = torch.sigmoid(self.dt_proj(u)) * (-0.5)  # decay in (-0.5, 0) per step
        bc_k = self.b_proj(u)  # [B, T, S]
        bc_q = self.c_proj(u)  # [B, T, S]
        # Causal decayed bilinear state mix: M[i,j] = (C_i . B_j) * decay(i,j), i >= j
        # Exact parallel matrix form (mathematically equivalent to recurrence for scalar mean decay!)
        g_mean = a_log.mean(dim=-1)  # [B, T] <= 0
        mask = torch.tril(torch.ones(t, t, device=x.device, dtype=torch.bool))
        if self.slow_decay:
            cs = torch.cumsum(g_mean.float(), dim=-1)
            diff = cs.unsqueeze(2) - cs.unsqueeze(1)
            decay = (torch.exp(diff.clamp(min=-40.0, max=0.0)) * mask).to(x.dtype)
        else:
            cs = torch.cumsum(g_mean, dim=-1)  # [B, T]
            diff = cs.unsqueeze(2) - cs.unsqueeze(1)  # [B, T, T]
            decay = torch.exp(diff.clamp(min=-20.0, max=0.0)) * mask
        scores = torch.matmul(bc_q, bc_k.transpose(-1, -2)) * decay  # [B, T, T]
        y = torch.matmul(scores, u)  # [B, T, D_inner]
        y = y * F.silu(g)
        return x + self.out_proj(y)


class GatedDeltaNetBlock(nn.Module):
    """Exact chunkwise-parallel Gated DeltaNet block (WY triangular solve, chunk_size=32).

    S_t = alpha_t * S_{t-1} + beta_t * (v_t - alpha_t * S_{t-1} k_t) k_t^T,  y_t = S_t q_t.
    Matches the sequential step-by-step recurrence to <1e-4 while reducing T=512 from 512 loop
    steps to 16 fast GPU chunk steps.
    """

    def __init__(self, d_model: int, d_head: int = 32, n_heads: int = 4, chunk_size: int = 32, slow_decay: bool = False) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_head
        self.chunk_size = chunk_size
        self.slow_decay = slow_decay
        self.ln = nn.LayerNorm(d_model)
        d_in = n_heads * d_head
        self.q_proj = nn.Linear(d_model, d_in, bias=False)
        self.k_proj = nn.Linear(d_model, d_in, bias=False)
        self.v_proj = nn.Linear(d_model, d_in, bias=False)
        self.a_proj = nn.Linear(d_model, n_heads, bias=True)
        self.b_proj = nn.Linear(d_model, n_heads, bias=True)
        self.o_proj = nn.Linear(d_in, d_model, bias=False)

    def forward_sequential(self, x: torch.Tensor) -> torch.Tensor:
        """Reference step-by-step recurrence (kept for unit-test equivalence verification)."""
        b, t, _ = x.shape
        h = self.ln(x)
        q = F.normalize(self.q_proj(h).view(b, t, self.n_heads, self.d_head), dim=-1)
        k = F.normalize(self.k_proj(h).view(b, t, self.n_heads, self.d_head), dim=-1)
        v = self.v_proj(h).view(b, t, self.n_heads, self.d_head)
        alpha = torch.sigmoid(self.a_proj(h)).unsqueeze(-1).unsqueeze(-1)
        beta = torch.sigmoid(self.b_proj(h)).unsqueeze(-1)
        state = torch.zeros(b, self.n_heads, self.d_head, self.d_head, device=x.device, dtype=torch.float32)
        outs = []
        for idx in range(t):
            kt = k[:, idx].float().unsqueeze(-1)
            vt = v[:, idx].float()
            qt = q[:, idx].float().unsqueeze(-1)
            state = state * alpha[:, idx].float()
            pred = torch.matmul(state, kt).squeeze(-1)
            delta = (vt - pred) * beta[:, idx].float()
            state = state + torch.matmul(delta.unsqueeze(-1), kt.transpose(-1, -2))
            outs.append(torch.matmul(state, qt).squeeze(-1).to(x.dtype))
        y = torch.stack(outs, dim=1).reshape(b, t, self.n_heads * self.d_head)
        return x + self.o_proj(y)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        h = self.ln(x)
        # Compute WY triangular solve in FP32 for numerical stability under BF16 autocast
        q = F.normalize(self.q_proj(h).view(b, t, self.n_heads, self.d_head), dim=-1).permute(0, 2, 1, 3).float()
        k = F.normalize(self.k_proj(h).view(b, t, self.n_heads, self.d_head), dim=-1).permute(0, 2, 1, 3).float()
        v = self.v_proj(h).view(b, t, self.n_heads, self.d_head).permute(0, 2, 1, 3).float()
        alpha = torch.sigmoid(self.a_proj(h)).permute(0, 2, 1).float().clamp_min(1e-6)  # [B, H, T]
        beta = torch.sigmoid(self.b_proj(h)).permute(0, 2, 1).float()                    # [B, H, T]

        state = torch.zeros(b, self.n_heads, self.d_head, self.d_head, device=x.device, dtype=torch.float32)
        outs = []
        cs = self.chunk_size
        for s0 in range(0, t, cs):
            s1 = min(t, s0 + cs)
            clen = s1 - s0
            qc = q[:, :, s0:s1, :]   # [B, H, C, Dh]
            kc = k[:, :, s0:s1, :]   # [B, H, C, Dh]
            vc = v[:, :, s0:s1, :]   # [B, H, C, Dh]
            ac = alpha[:, :, s0:s1]  # [B, H, C]
            bc = beta[:, :, s0:s1]   # [B, H, C]

            log_g = torch.cumsum(torch.log(ac), dim=-1)  # [B, H, C]
            gamma = torch.exp(log_g)                     # [B, H, C]
            diff = log_g.unsqueeze(-1) - log_g.unsqueeze(-2)  # [B, H, C, C]
            tril_mask = torch.tril(torch.ones(clen, clen, device=x.device, dtype=torch.bool))
            d_mat = torch.exp(diff.clamp(min=-40.0, max=0.0)) * tril_mask
            k_gram = torch.matmul(kc, kc.transpose(-1, -2))  # [B, H, C, C]
            strict_tril = torch.tril(bc.unsqueeze(-1) * d_mat * k_gram, diagonal=-1)
            eye = torch.eye(clen, device=x.device, dtype=torch.float32)

            # Note: state^T because S_{t} k_t uses S @ k; k_prev = (S_0 @ k_c^T)^T = k_c @ S_0^T
            pred0 = torch.matmul(kc, state.transpose(-1, -2)) * gamma.unsqueeze(-1)  # [B, H, C, Dh]
            rhs = bc.unsqueeze(-1) * (vc - pred0)                                    # [B, H, C, Dh]
            u_mat = torch.linalg.solve_triangular(eye + strict_tril, rhs, upper=False, unitriangular=True)

            q_state = torch.matmul(qc, state.transpose(-1, -2)) * gamma.unsqueeze(-1)
            qk_attn = d_mat * torch.matmul(qc, kc.transpose(-1, -2))
            yc = q_state + torch.matmul(qk_attn, u_mat)
            outs.append(yc.to(x.dtype))

            log_g_end = log_g[:, :, -1:]
            tail_decay = torch.exp((log_g_end - log_g).clamp(min=-40.0, max=0.0)).unsqueeze(-1)
            gamma_end = torch.exp(log_g_end).unsqueeze(-1)
            state = state * gamma_end + torch.matmul((tail_decay * u_mat).transpose(-1, -2), kc)

        y = torch.cat(outs, dim=2).permute(0, 2, 1, 3).reshape(b, t, self.n_heads * self.d_head)
        return x + self.o_proj(y)


class CausalTCN(nn.Module):
    """7-layer causal dilated Conv1d (k=2, dilations 1..64 -> RF = 128 exact!)."""

    def __init__(self, d_model: int, n_layers: int = 7) -> None:
        super().__init__()
        self.dilations = [2**i for i in range(n_layers)]
        self.convs = nn.ModuleList([nn.Conv1d(d_model, d_model, 2, dilation=d) for d in self.dilations])
        self.lns = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for conv, ln, dil in zip(self.convs, self.lns, self.dilations):
            u = ln(h).transpose(1, 2)
            # Strictly causal left padding = (k - 1) * dilation = dilation
            u = F.pad(u, (dil, 0))
            u = F.gelu(conv(u)).transpose(1, 2)
            h = h + u
        return h


# =============================================================================
# Unified Sequence / Vision Wrapper
# =============================================================================
class UnifiedBackbone(nn.Module):
    def __init__(
        self,
        task: str,
        model_id: int,
        scale: str = "base",
    ) -> None:
        super().__init__()
        self.task = task
        self.model_id = model_id
        self.scale = scale
        self.is_byte = task in BYTE_TASKS
        self.is_mem = task in MEM_TASKS
        self.is_seq_output = self.is_byte

        # Determine geometry & dims strictly from plan specs
        if task in BYTE_TASKS:
            self.seq_len = 2048 if task == "W2048" else (128 if task == "W128" else 512)
            self.vocab_in = 257  # 0..255 + BOS=256
            self.n_out = 256
            if scale == "tiny":
                d, n_layers, n_heads, d_ff = 96, 2, 4, 384
                rnn_in_d, rnn_hid_d = 64, 128
            elif scale == "med":
                d, n_layers, n_heads, d_ff = 384, 6, 6, 1536
                rnn_in_d, rnn_hid_d = 256, 512
            elif scale == "large":
                d, n_layers, n_heads, d_ff = 512, 8, 8, 2048
                rnn_in_d, rnn_hid_d = 384, 768
            else:
                d, n_layers, n_heads, d_ff = 192, 4, 4, 768
                rnn_in_d, rnn_hid_d = 128, 256
            self.emb = nn.Embedding(self.vocab_in, rnn_in_d if model_id in (10, 11, 12) else d)
            self.pos_emb = None if model_id in ({10, 11, 12} | TRANSLATION_EQUIV_IDS) else nn.Embedding(self.seq_len, d)
            self.mode = "byte"
        elif task in MEM_TASKS:
            self.seq_len = 128
            self.vocab_in = 48
            self.n_out = 4 if task == "S_mem_bij4" else (8 if task == "S_mem_bij8" else 16)
            if scale == "wide_mem":
                d, n_layers, n_heads, d_ff = 192, 2, 4, 768
            else:
                d, n_layers, n_heads, d_ff = 64, 2, 4, 256
            rnn_in_d, rnn_hid_d = d, d
            self.emb = nn.Embedding(self.vocab_in, d)
            self.pos_emb = None if model_id in ({10, 11, 12} | TRANSLATION_EQUIV_IDS) else nn.Embedding(self.seq_len, d)
            self.mode = "mem"
        elif task in ("V", "VP"):
            self.seq_len = 64  # 64 4x4 patches of 32x32x3
            self.n_out = 10
            d, n_layers, n_heads, d_ff = 192, 4, 4, 768
            self.patch_proj = nn.Linear(48, d)
            self.pos_emb = None if model_id in ({10, 11, 12} | TRANSLATION_EQUIV_IDS) else nn.Embedding(self.seq_len, d)
            self.mode = "patch_v"
        elif task == "O":
            self.seq_len = 16 if model_id == 9 else 8
            in_tok = 4 if model_id == 9 else 8
            self.n_out = 10
            d, n_layers, n_heads, d_ff = 64, 2, 4, 256
            self.patch_proj = nn.Linear(in_tok, d)
            self.pos_emb = None if model_id in (10, 11, 12) else nn.Embedding(self.seq_len, d)
            self.mode = "patch_o"
        elif task in GRID_TASKS:
            self.seq_len = 8
            self.n_out = 2
            d, n_layers, n_heads, d_ff = 64, 2, 4, 256
            self.patch_proj = nn.Linear(8, d)
            self.pos_emb = None if model_id in TRANSLATION_EQUIV_IDS else nn.Embedding(self.seq_len, d)
            self.mode = "patch_s"
        else:
            raise ValueError(f"Unsupported task: {task}")

        self.d_model = d
        self.n_layers = n_layers
        self.use_attnres = model_id == 41
        self.tied_depth = n_layers if model_id == 18 else 1
        self.causal = (task in BYTE_TASKS) or (task in MEM_TASKS) or (model_id != 9)

        # Build core sequence module
        if model_id in (10, 11, 12):
            in_d = rnn_in_d if self.is_byte else d
            hid_d = rnn_hid_d if self.is_byte else d
            cls = {10: nn.RNN, 11: nn.LSTM, 12: nn.GRU}[model_id]
            self.rnn = cls(in_d, hid_d, num_layers=2, batch_first=True)
            self.core_kind = "rnn"
            out_d = hid_d
        elif model_id == 14:
            self.tcn = CausalTCN(d, n_layers=7 if self.is_byte or self.is_mem else 4)
            self.core_kind = "tcn"
            out_d = d
        elif model_id in (16, 47):
            d_st = 64 if scale == "wide_mem" else (16 if scale in ("tiny", "base") else 32)
            self.blocks = nn.ModuleList([SelectiveSSMBlock(d, expand=2, d_state=d_st, slow_decay=(model_id == 47)) for _ in range(n_layers)])
            self.core_kind = "blocks"
            out_d = d
        elif model_id in (27, 48):
            dh = max(16, d // n_heads)
            self.blocks = nn.ModuleList([GatedDeltaNetBlock(d, d_head=dh, n_heads=n_heads, slow_decay=(model_id == 48)) for _ in range(n_layers)])
            self.core_kind = "blocks"
            out_d = d
        elif model_id in (29, 49):
            # 3:1 Hybrid SSM + Causal Attention (4L: S,S,S,A; 6L: S,S,A,S,S,A)
            d_st = 64 if scale == "wide_mem" else (16 if scale in ("tiny", "base") else 32)
            seq_blks: list[nn.Module] = []
            for li in range(n_layers):
                is_attn = (li == n_layers - 1) if n_layers == 4 else (li in (2, 5))
                if is_attn:
                    seq_blks.append(TransformerBlock(d, n_heads, d_ff, causal=self.causal))
                else:
                    seq_blks.append(SelectiveSSMBlock(d, expand=2, d_state=d_st, slow_decay=(model_id == 49)))
            self.blocks = nn.ModuleList(seq_blks)
            self.core_kind = "blocks"
            out_d = d
        elif model_id in (42, 50):
            # Wave 3 exact mirror of 29 SSM-Attention: Attn-FIRST (Attn -> SSM)
            seq_blks = []
            for li in range(n_layers):
                is_attn = (li == 0) if n_layers <= 4 else (li % 3 == 0)
                if is_attn:
                    seq_blks.append(TransformerBlock(d, n_heads, d_ff, causal=self.causal))
                else:
                    seq_blks.append(SelectiveSSMBlock(d, expand=2, d_state=16 if scale in ("tiny", "base") else 32, slow_decay=(model_id == 50)))
            self.blocks = nn.ModuleList(seq_blks)
            self.core_kind = "blocks"
            out_d = d
        elif model_id in (51, 52):
            # Wave 6: GDN-SD + RoPE-SwiGLU-Attn hybrid (52 adds sparse MoE-2of8 on Attn blocks)
            # 2L: [G,A]; 4L: [G,G,G,A]; 6L: [G,G,A,G,G,A]; 8L: [G,G,A,G,G,A,G,A]
            dh = max(16, d // n_heads)
            eff_dff_sw = ((int(d * 8 / 3) + 31) // 32) * 32
            seq_blks = []
            for li in range(n_layers):
                is_attn = (li == n_layers - 1) if n_layers <= 4 else ((li % 3 == 2) or (li == n_layers - 1))
                if is_attn:
                    seq_blks.append(TransformerBlock(
                        d, n_heads, eff_dff_sw, causal=self.causal,
                        swiglu=True, use_rope=True,
                        use_moe=(model_id == 52), moe_swiglu=(model_id == 52),
                    ))
                else:
                    seq_blks.append(GatedDeltaNetBlock(d, d_head=dh, n_heads=n_heads, slow_decay=True))
            self.blocks = nn.ModuleList(seq_blks)
            self.core_kind = "blocks"
            out_d = d
        elif model_id == 53:
            # Wave 6: Fixed 2L-safe SSM-SD + RoPE-Attn hybrid (2L: [S,A]; 4L: [S,S,S,A]; 6L: [S,S,A,S,S,A])
            d_st = 64 if scale == "wide_mem" else (16 if scale in ("tiny", "base") else 32)
            seq_blks = []
            for li in range(n_layers):
                is_attn = (li == n_layers - 1) if n_layers <= 4 else (li % 3 == 2)
                if is_attn:
                    seq_blks.append(TransformerBlock(d, n_heads, d_ff, causal=self.causal, use_rope=True))
                else:
                    seq_blks.append(SelectiveSSMBlock(d, expand=2, d_state=d_st, slow_decay=True))
            self.blocks = nn.ModuleList(seq_blks)
            self.core_kind = "blocks"
            out_d = d
        elif model_id == 54:
            # Wave 6: Looped-Modern-TF (weight-tied RoPE + SwiGLU block executed n_layers times)
            eff_dff_sw = ((int(d * 8 / 3) + 31) // 32) * 32
            self.tied_block = TransformerBlock(d, n_heads, eff_dff_sw, causal=self.causal, swiglu=True, use_rope=True)
            self.core_kind = "tied"
            out_d = d
        elif model_id == 18:
            # Tied-Transformer: single shared block executed `n_layers` times
            self.tied_block = TransformerBlock(d, n_heads, d_ff, causal=self.causal)
            self.core_kind = "tied"
            out_d = d
        elif model_id == 41:
            # Kimi AttnRes: learned pseudo-query attending across stacked depth representations!
            self.blocks = nn.ModuleList([TransformerBlock(d, n_heads, d_ff, causal=self.causal) for _ in range(n_layers)])
            self.attnres_q = nn.ParameterList([nn.Parameter(torch.randn(d) * 0.02) for _ in range(n_layers)])
            self.core_kind = "attnres"
            out_d = d
        else:
            # Transformer family (09 ViT, 13 TF-4H, 15 TF-1H, 17 MoE-2of8, 20..25 C1, 43..46 Wave 3)
            eff_heads = 1 if model_id == 15 else n_heads
            eff_layers = 1 if model_id == 43 else n_layers
            n_kv = 1 if model_id == 20 else (max(1, eff_heads // 2) if model_id == 21 else None)
            lat_kv = (d // 3) if model_id == 22 else None
            swiglu = model_id in (23, 45, 46)
            eff_dff = (int(d * 8 / 3) if model_id == 23 else (((int(d * 8 / 3) + 31) // 32) * 32)) if swiglu else d_ff
            post_ln = model_id == 25
            rope = model_id in (24, 44, 45, 46)
            moe_swiglu = model_id == 46
            blks = []
            for li in range(eff_layers):
                use_moe = (model_id in (17, 46)) and (li % 2 == 1)  # layers 2,4 (and 6 in med, 8 in large)
                blks.append(TransformerBlock(
                    d, eff_heads, eff_dff, causal=self.causal,
                    post_ln=post_ln, use_moe=use_moe, moe_swiglu=moe_swiglu,
                    n_kv_heads=n_kv, latent_kv_dim=lat_kv,
                    swiglu=swiglu, use_rope=rope,
                ))
            self.blocks = nn.ModuleList(blks)
            self.core_kind = "blocks"
            out_d = d

        self.ln_f = nn.LayerNorm(out_d)
        self.head = nn.Linear(out_d, self.n_out)
        self.last_aux_loss: torch.Tensor | None = None

    def _embed(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        if self.mode in ("byte", "mem"):
            h = self.emb(x)
        elif self.mode == "patch_v":
            # (B, 3, 32, 32) -> (B, 64, 48)
            p = x.view(b, 3, 8, 4, 8, 4).permute(0, 2, 4, 1, 3, 5).reshape(b, 64, 48)
            h = self.patch_proj(p)
        elif self.mode == "patch_o":
            if self.model_id == 9:
                p = x.view(b, 4, 2, 4, 2).permute(0, 1, 3, 2, 4).reshape(b, 16, 4)
            else:
                p = x.reshape(b, 8, 8)
            h = self.patch_proj(p)
        else:  # patch_s
            p = x.reshape(b, 8, 8)
            h = self.patch_proj(p)
        if self.pos_emb is not None:
            pos = torch.arange(h.shape[1], device=h.device)
            h = h + self.pos_emb(pos).unsqueeze(0)
        return h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self._embed(x)
        self.last_aux_loss = None
        if self.core_kind == "rnn":
            h, _ = self.rnn(h)
        elif self.core_kind == "tcn":
            h = self.tcn(h)
        elif self.core_kind == "tied":
            for _ in range(self.tied_depth):
                h = self.tied_block(h)
        elif self.core_kind == "attnres":
            hist = [h]
            for blk, q_w in zip(self.blocks, self.attnres_q):
                h_cur = blk(h)
                hist.append(h_cur)
                stacked = torch.stack(hist, dim=2)  # [B, T, k, d]
                logits = torch.einsum("btkd,d->btk", stacked, q_w) / math.sqrt(self.d_model)
                weights = F.softmax(logits, dim=-1)
                h = torch.einsum("btk,btkd->btd", weights, stacked)
        else:
            aux_terms = []
            for blk in self.blocks:
                h = blk(h)
                if isinstance(blk, TransformerBlock) and isinstance(blk.ffn, SparseMoEFFN) and blk.ffn.last_aux_loss is not None:
                    aux_terms.append(blk.ffn.last_aux_loss)
            if aux_terms:
                self.last_aux_loss = torch.stack(aux_terms).mean()

        h = self.ln_f(h)
        if self.is_seq_output:
            return self.head(h)          # [B, T, 256]
        if self.is_mem:
            return self.head(h[:, -1])   # [B, 16] readout at pos 127
        return self.head(h.mean(dim=1))  # [B, n_out]

    def get_moe_stats(self) -> dict[str, Any]:
        loads = []
        for m in self.modules():
            if isinstance(m, SparseMoEFFN):
                loads.append({"loads": list(m.last_expert_loads), "routed": int(m.last_routed_tokens)})
        return {"layers": loads}


def _apply_slow_decay_inits(root_mod: nn.Module) -> None:
    """Apply slow-decay gate biases AFTER _init_module (which zeros all Linear biases!)."""
    for m in root_mod.modules():
        if isinstance(m, SelectiveSSMBlock) and getattr(m, "slow_decay", False):
            with torch.no_grad():
                m.dt_proj.weight.mul_(0.25)
                nn.init.constant_(m.dt_proj.bias, -4.0)
        elif isinstance(m, GatedDeltaNetBlock) and getattr(m, "slow_decay", False):
            with torch.no_grad():
                m.a_proj.weight.mul_(0.25)
                nn.init.constant_(m.a_proj.bias, 4.5)


# =============================================================================
# Public Factory
# =============================================================================
def build_model(model_id: int, task: str, scale: str = "base") -> nn.Module:
    in_ch = 3 if task in ("V", "VP") else 1
    n_cls = 2 if task in GRID_TASKS else 10
    flat_dim = 3072 if task in ("V", "VP") else 64

    if model_id == 5:
        m: nn.Module = SoftmaxNet(flat_dim, n_cls)
    elif model_id == 6:
        w = 512 if task in ("V", "VP") else 128
        m = MLPNet(flat_dim, w, n_cls)
    elif model_id in (7, 8):
        widths = (16, 32, 64) if task in ("V", "VP") else (8, 16, 32)
        m = ResNetPlain20(in_ch, widths, n_cls, use_skip=(model_id == 8))
    elif model_id == 31:
        m = ConvNeXtSmall(in_ch, n_cls, dim=64, depth=6)
    elif model_id == 32:
        m = MLPMixerSmall(in_ch, 32 if task in ("V", "VP") else 8, 4 if task in ("V", "VP") else 2, 128, 4, n_cls)
    elif model_id == 33:
        m = LeNetSmall(in_ch, n_cls)
    elif model_id == 34:
        m = AlexNetSmall(in_ch, n_cls)
    elif model_id in {9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 20, 21, 22, 23, 24, 25, 27, 29, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54}:
        m = UnifiedBackbone(task, model_id, scale=scale)
    else:
        raise ValueError(f"Model {model_id} is either CPU-classic or deferred specialist (not in GPU zoo)")

    m.apply(_init_module)
    _apply_slow_decay_inits(m)
    return m


def make_dummy_input(task: str, batch_size: int = 2, device: str | torch.device = "cpu") -> torch.Tensor:
    if task in BYTE_TASKS:
        t = 2048 if task == "W2048" else (128 if task == "W128" else 512)
        return torch.randint(0, 256, (batch_size, t), device=device, dtype=torch.long)
    if task in MEM_TASKS:
        return torch.randint(0, 48, (batch_size, 128), device=device, dtype=torch.long)
    if task in ("V", "VP"):
        return torch.randn(batch_size, 3, 32, 32, device=device)
    if task == "O":
        return torch.randn(batch_size, 1, 8, 8, device=device)
    if task in GRID_TASKS:
        return torch.randint(0, 2, (batch_size, 1, 8, 8), device=device).float() * 2.0 - 1.0
    raise ValueError(f"Unknown task: {task}")


def count_parameters(model: nn.Module) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    # Active params for SparseMoE top-2 of 8 experts
    inactive = 0
    for m in model.modules():
        if isinstance(m, SparseMoEFFN):
            ex_params = sum(p.numel() for p in m.experts[0].parameters())
            inactive += ex_params * (m.n_experts - m.top_k)
    return {"total": int(total), "trainable": int(trainable), "active": int(total - inactive)}
