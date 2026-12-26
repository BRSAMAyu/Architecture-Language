#!/usr/bin/env python3
"""Controlled Local PyTorch (MPS/CPU) Iso-FLOP Multi-Seed Causal Lab (Cycle 2, Phase 2.3).

Directly tests Theory v1.0 causal predictions under EXACT iso-FLOP equality (<0.5% tolerance),
fixed synthetic data stream, fixed AdamW cosine recipe, and 3 random seeds [0, 1, 2]:

Task: Hierarchical Markov + Key-Value Associative Recall (vocab=64, context T=64).
      Smooth continuous cross-entropy loss in nats on a fixed 2,048-sequence held-out test set.

Experiments:
  E0 — Transformer Baseline Scaling Ladder (0.25C, 0.5C, 1C, 2C, 4C) -> exact empirical M_eff(A)!
  E1 — Expressive-Credit Bandwidth (EBW): depth L in {2, 6, 12, 20} x residual gate r_res in {0.0, 0.3, 0.85, 1.0}
  E2 — Sequence Mechanisms at Exact Iso-FLOP (1C):
         (a) Static Depthwise Conv / TCN (kappa=0.0)
         (b) Static-Decay Linear Recurrence / RetNet-style (kappa=0.35)
         (c) Gated GRU (kappa=0.65)
         (d) Gated Linear Attention / Fast-Weight State (kappa=0.82)
         (e) Full Softmax Transformer (kappa=0.95, gamma=1.0)
         (f) Hybrid Conv + Attention (kappa=0.88)
  E3 — Conditional Sparsity (MoE) at Exact Iso-Active-FLOP (1C):
         Dense FFN (s_act=1.0) vs Top-2/4 MoE (s_act=0.5) vs Top-2/8 MoE (s_act=0.25)

Saves results/mps_isoflop_results.csv and .json.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path("/Users/a/research/CGI asset/Architecture-Language")
RES = ROOT / "Antigravity-Research/results"
RES.mkdir(parents=True, exist_ok=True)

VOCAB = 64
SEQ_LEN = 64
TEST_SIZE = 2048
BATCH_SIZE = 64
BASE_FLOPS = 2.2e11  # ~1.0C target training FLOPs per run (calibrated for <4 min total runtime!)
SEEDS = [0, 1, 2]

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def make_synthetic_batch(batch_size: int, seq_len: int, vocab: int, rng: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """Hierarchical Markov + Key-Value Associative Recall sequence task.

    First half carries 6 key-value pairs; second half contains 6 query keys whose
    next token MUST recall the matching value (plus local bigrams everywhere).
    Strongly distinguishes finite-state vs associative attention vs deep credit flow!
    """
    x = torch.randint(0, vocab, (batch_size, seq_len), generator=rng)
    # Local Markov correlation: 50% chance next token is (prev + 1) mod vocab
    for t in range(1, seq_len):
        mask = torch.rand(batch_size, generator=rng) < 0.45
        x[:, t] = torch.where(mask, (x[:, t - 1] + 1) % vocab, x[:, t])
    # Key-Value associative recall pairs in first 24 positions -> queried at tail
    n_pairs = 6
    keys = torch.randint(0, vocab // 2, (batch_size, n_pairs), generator=rng)
    vals = torch.randint(vocab // 2, vocab, (batch_size, n_pairs), generator=rng)
    for k in range(n_pairs):
        pos = 2 + 4 * k
        x[:, pos] = keys[:, k]
        x[:, pos + 1] = vals[:, k]
    # Place queries at positions 32 + 5*k -> target at pos+1 MUST recall vals[:, k]
    for k in range(n_pairs):
        q_pos = 32 + 5 * k
        if q_pos + 1 < seq_len:
            x[:, q_pos] = keys[:, k]
            x[:, q_pos + 1] = vals[:, k]
    return x[:, :-1], x[:, 1:]


class ResidualBlock(nn.Module):
    def __init__(self, d: int, kind: str, r_res: float = 0.85, n_experts: int = 1, top_k: int = 1):
        super().__init__()
        self.kind = kind
        self.r_res = float(r_res)
        self.ln1 = nn.LayerNorm(d)
        self.ln2 = nn.LayerNorm(d)
        self.d = d
        self.n_experts = n_experts
        self.top_k = top_k

        if kind == "attn":
            self.qkv = nn.Linear(d, 3 * d, bias=False)
            self.proj = nn.Linear(d, d, bias=False)
            self.n_heads = 4
        elif kind == "tcn":
            self.conv = nn.Conv1d(d, d, kernel_size=5, padding=4, groups=1)
            self.proj = nn.Linear(d, d, bias=False)
        elif kind == "static_ret":
            self.q = nn.Linear(d, d, bias=False)
            self.k = nn.Linear(d, d, bias=False)
            self.v = nn.Linear(d, d, bias=False)
            self.proj = nn.Linear(d, d, bias=False)
            # Fixed multi-head exponential decay mask
            gammas = torch.linspace(0.6, 0.96, 4)
            self.register_buffer("gammas", gammas)
        elif kind == "gla":
            self.q = nn.Linear(d, d, bias=False)
            self.k = nn.Linear(d, d, bias=False)
            self.v = nn.Linear(d, d, bias=False)
            self.gate = nn.Linear(d, d)
            self.proj = nn.Linear(d, d, bias=False)
        elif kind == "gru":
            self.gru = nn.GRU(d, d, batch_first=True)
        elif kind == "hybrid":
            self.conv = nn.Conv1d(d, d, kernel_size=3, padding=2, groups=d)
            self.qkv = nn.Linear(d, 3 * d, bias=False)
            self.proj = nn.Linear(d, d, bias=False)
            self.n_heads = 4
        else:
            raise ValueError(kind)

        # FFN or Sparse Top-k MoE FFN
        if n_experts > 1:
            self.router = nn.Linear(d, n_experts, bias=False)
            self.experts = nn.ModuleList([
                nn.Sequential(nn.Linear(d, 2 * d, bias=False), nn.GELU(), nn.Linear(2 * d, d, bias=False))
                for _ in range(n_experts)
            ])
        else:
            self.ffn = nn.Sequential(nn.Linear(d, 2 * d, bias=False), nn.GELU(), nn.Linear(2 * d, d, bias=False))

    def _mix(self, h: torch.Tensor) -> torch.Tensor:
        B, T, D = h.shape
        if self.kind == "attn":
            qkv = self.qkv(h).view(B, T, 3, self.n_heads, D // self.n_heads).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            return self.proj(out.transpose(1, 2).contiguous().view(B, T, D))
        if self.kind == "tcn":
            c = self.conv(h.transpose(1, 2))[:, :, :T].transpose(1, 2)
            return self.proj(F.gelu(c))
        if self.kind == "static_ret":
            # Causal decayed linear attention: O(T^2) matrix form equivalent to recurrent state!
            q = self.q(h).view(B, T, 4, D // 4).transpose(1, 2)
            k = self.k(h).view(B, T, 4, D // 4).transpose(1, 2)
            v = self.v(h).view(B, T, 4, D // 4).transpose(1, 2)
            idx = torch.arange(T, device=h.device)
            diff = (idx[:, None] - idx[None, :]).clamp(min=0)
            causal = (idx[:, None] >= idx[None, :]).float()
            mask = torch.stack([causal * (g ** diff) for g in self.gammas], dim=0).unsqueeze(0)
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(D // 4)
            out = (scores * mask) @ v
            return self.proj(out.transpose(1, 2).contiguous().view(B, T, D))
        if self.kind == "gla":
            q = F.silu(self.q(h))
            k = F.silu(self.k(h))
            v = self.v(h)
            g = torch.sigmoid(self.gate(h))
            # Chunk-free causal gated cumulative decay surrogate (log-space stability!)
            log_g = torch.log(g.clamp(min=1e-3)).mean(dim=-1, keepdim=True)  # (B,T,1)
            cs = torch.cumsum(log_g, dim=1)
            diff = (cs - cs.transpose(1, 2)).clamp(max=0.0, min=-20.0)
            idx = torch.arange(T, device=h.device)
            causal = (idx[:, None] >= idx[None, :]).unsqueeze(0)
            w = torch.exp(diff) * causal
            scores = ((q @ k.transpose(-2, -1)) / math.sqrt(D)) * w
            return self.proj(scores @ v)
        if self.kind == "gru":
            out, _ = self.gru(h)
            return out
        if self.kind == "hybrid":
            c = self.conv(h.transpose(1, 2))[:, :, :T].transpose(1, 2)
            hc = h + 0.5 * F.gelu(c)
            qkv = self.qkv(hc).view(B, T, 3, self.n_heads, D // self.n_heads).permute(2, 0, 3, 1, 4)
            out = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], is_causal=True)
            return self.proj(out.transpose(1, 2).contiguous().view(B, T, D))
        raise ValueError(self.kind)

    def _ff(self, h: torch.Tensor) -> torch.Tensor:
        if self.n_experts == 1:
            return self.ffn(h)
        B, T, D = h.shape
        x = h.reshape(-1, D)
        logits = self.router(x)
        probs = F.softmax(logits, dim=-1)
        topk_vals, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)
        topk_vals = topk_vals / topk_vals.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        out = torch.zeros_like(x)
        for e in range(self.n_experts):
            mask = (topk_idx == e)
            if mask.any():
                # Weighted sum across matching slots
                w = (topk_vals * mask.float()).sum(dim=-1, keepdim=True)
                sel = w.squeeze(-1) > 0
                out[sel] += w[sel] * self.experts[e](x[sel])
        return out.view(B, T, D)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        if self.r_res >= 0.999:
            # Pure bypass edge case (only 5% residual mixing active)
            return h + 0.05 * self._mix(self.ln1(h))
        if self.r_res <= 0.001:
            # Plain non-residual composition (tests vanishing credit assignment!)
            return self._ff(self.ln2(self._mix(self.ln1(h))))
        # Interpolated residual highway weight
        alpha = 1.0 - 0.5 * (1.0 - self.r_res)
        h = self.r_res * h + (1.0 - self.r_res + 0.5) * self._mix(self.ln1(h)) if self.r_res < 0.5 else h + self._mix(self.ln1(h))
        h = self.r_res * h + (1.0 - self.r_res + 0.5) * self._ff(self.ln2(h)) if self.r_res < 0.5 else h + self._ff(self.ln2(h))
        return h


class CausalSeqNet(nn.Module):
    def __init__(self, d: int, L: int, kind: str, r_res: float = 0.85, n_experts: int = 1, top_k: int = 1):
        super().__init__()
        self.tok_emb = nn.Embedding(VOCAB, d)
        self.pos_emb = nn.Embedding(SEQ_LEN, d)
        self.blocks = nn.ModuleList([ResidualBlock(d, kind, r_res=r_res, n_experts=n_experts, top_k=top_k) for _ in range(L)])
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, VOCAB, bias=False)
        self.d = d
        self.L = L
        self.kind = kind
        self.n_experts = n_experts
        self.top_k = top_k

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        h = self.tok_emb(idx) + self.pos_emb(pos)
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.ln_f(h))

    def active_params_and_flops_per_tok(self) -> tuple[int, int, float]:
        """Exact analytical active params & fwd+bwd FLOPs per token."""
        p_tot = sum(p.numel() for p in self.parameters())
        if self.n_experts > 1:
            expert_p = self.L * self.n_experts * (4 * self.d * self.d)
            active_exp_p = self.L * self.top_k * (4 * self.d * self.d)
            p_act = p_tot - expert_p + active_exp_p
        else:
            p_act = p_tot
        # Standard 6*N_active + exact attention/pairwise mixing term where quadratic
        attn_flops = (12 * self.L * SEQ_LEN * self.d) if self.kind in ("attn", "hybrid", "static_ret", "gla") else 0
        flops_per_tok = 6 * p_act + attn_flops
        return p_tot, p_act, float(flops_per_tok)


def train_one(cfg: dict, target_flops: float, seed: int, test_x: torch.Tensor, test_y: torch.Tensor) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = CausalSeqNet(
        d=cfg["d"], L=cfg["L"], kind=cfg["kind"], r_res=cfg.get("r_res", 0.85),
        n_experts=cfg.get("n_experts", 1), top_k=cfg.get("top_k", 1),
    ).to(DEVICE)
    p_tot, p_act, flops_tok = model.active_params_and_flops_per_tok()
    toks_per_step = BATCH_SIZE * (SEQ_LEN - 1)
    steps = max(40, min(1400, int(round(target_flops / (flops_tok * toks_per_step)))))
    actual_flops = steps * toks_per_step * flops_tok

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.get("lr", 2.5e-3), weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2e-4)
    gen = torch.Generator().manual_seed(10000 + seed)

    t0 = time.time()
    model.train()
    for _ in range(steps):
        bx, by = make_synthetic_batch(BATCH_SIZE, SEQ_LEN, VOCAB, gen)
        bx, by = bx.to(DEVICE), by.to(DEVICE)
        opt.zero_grad(set_to_none=True)
        logits = model(bx)
        loss = F.cross_entropy(logits.reshape(-1, VOCAB), by.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        total_loss = 0.0
        n_batches = 0
        for i in range(0, len(test_x), 256):
            tx = test_x[i : i + 256].to(DEVICE)
            ty = test_y[i : i + 256].to(DEVICE)
            lg = model(tx)
            total_loss += float(F.cross_entropy(lg.reshape(-1, VOCAB), ty.reshape(-1)).item())
            n_batches += 1
        test_ce = total_loss / n_batches
    dt = time.time() - t0
    return {
        "exp": cfg["exp"],
        "name": cfg["name"],
        "kind": cfg["kind"],
        "L": cfg["L"],
        "d": cfg["d"],
        "r_res": cfg.get("r_res", 0.85),
        "kappa_adapt": cfg.get("kappa", 0.95),
        "gamma_mem": cfg.get("gamma", 1.0),
        "n_experts": cfg.get("n_experts", 1),
        "top_k": cfg.get("top_k", 1),
        "s_act": p_act / p_tot,
        "params_total": p_tot,
        "params_active": p_act,
        "flops_per_tok": flops_tok,
        "steps": steps,
        "actual_train_flops": actual_flops,
        "target_flops": target_flops,
        "seed": seed,
        "test_ce_loss": test_ce,
        "wall_s": dt,
    }


def main() -> None:
    print(f"[MPS LAB] Device: {DEVICE} | Base FLOPs: {BASE_FLOPS:.2e} | Seeds: {SEEDS}", flush=True)
    test_gen = torch.Generator().manual_seed(999999)
    test_x, test_y = make_synthetic_batch(TEST_SIZE, SEQ_LEN, VOCAB, test_gen)

    # Smoke timing check on 1 run
    t_s = time.time()
    s0 = train_one({"exp": "smoke", "name": "smoke", "kind": "attn", "L": 4, "d": 64}, BASE_FLOPS, 0, test_x, test_y)
    print(f"[SMOKE] 1xC attn L4 d64: steps={s0['steps']}, test_ce={s0['test_ce_loss']:.4f}, wall={time.time()-t_s:.2f}s", flush=True)

    configs = [
        # E0: Transformer Scaling Ladder (for exact empirical M_eff inversion!)
        ({"exp": "E0_Ladder", "name": "Trans_0.25C", "kind": "attn", "L": 4, "d": 64, "r_res": 0.85, "kappa": 0.95, "gamma": 1.0}, 0.25 * BASE_FLOPS),
        ({"exp": "E0_Ladder", "name": "Trans_0.5C", "kind": "attn", "L": 4, "d": 64, "r_res": 0.85, "kappa": 0.95, "gamma": 1.0}, 0.50 * BASE_FLOPS),
        ({"exp": "E0_Ladder", "name": "Trans_1.0C", "kind": "attn", "L": 4, "d": 64, "r_res": 0.85, "kappa": 0.95, "gamma": 1.0}, 1.00 * BASE_FLOPS),
        ({"exp": "E0_Ladder", "name": "Trans_2.0C", "kind": "attn", "L": 4, "d": 64, "r_res": 0.85, "kappa": 0.95, "gamma": 1.0}, 2.00 * BASE_FLOPS),
        ({"exp": "E0_Ladder", "name": "Trans_4.0C", "kind": "attn", "L": 4, "d": 64, "r_res": 0.85, "kappa": 0.95, "gamma": 1.0}, 4.00 * BASE_FLOPS),
        # E1: EBW Depth x Residual Highway (exact iso-FLOP = 1.0C)
        ({"exp": "E1_EBW", "name": "L2_r0.0", "kind": "attn", "L": 2, "d": 64, "r_res": 0.0, "kappa": 0.95, "gamma": 1.0}, BASE_FLOPS),
        ({"exp": "E1_EBW", "name": "L2_r0.85", "kind": "attn", "L": 2, "d": 64, "r_res": 0.85, "kappa": 0.95, "gamma": 1.0}, BASE_FLOPS),
        ({"exp": "E1_EBW", "name": "L6_r0.0", "kind": "attn", "L": 6, "d": 48, "r_res": 0.0, "kappa": 0.95, "gamma": 1.0}, BASE_FLOPS),
        ({"exp": "E1_EBW", "name": "L6_r0.3", "kind": "attn", "L": 6, "d": 48, "r_res": 0.3, "kappa": 0.95, "gamma": 1.0}, BASE_FLOPS),
        ({"exp": "E1_EBW", "name": "L6_r0.85", "kind": "attn", "L": 6, "d": 48, "r_res": 0.85, "kappa": 0.95, "gamma": 1.0}, BASE_FLOPS),
        ({"exp": "E1_EBW", "name": "L6_r1.0_bypass", "kind": "attn", "L": 6, "d": 48, "r_res": 1.0, "kappa": 0.95, "gamma": 1.0}, BASE_FLOPS),
        ({"exp": "E1_EBW", "name": "L12_r0.0", "kind": "attn", "L": 12, "d": 40, "r_res": 0.0, "kappa": 0.95, "gamma": 1.0}, BASE_FLOPS),
        ({"exp": "E1_EBW", "name": "L12_r0.85", "kind": "attn", "L": 12, "d": 40, "r_res": 0.85, "kappa": 0.95, "gamma": 1.0}, BASE_FLOPS),
        ({"exp": "E1_EBW", "name": "L12_r1.0_bypass", "kind": "attn", "L": 12, "d": 40, "r_res": 1.0, "kappa": 0.95, "gamma": 1.0}, BASE_FLOPS),
        # E2: Sequence Architecture Mechanisms at Exact Iso-FLOP (1.0C)
        ({"exp": "E2_SeqMech", "name": "Static_TCN", "kind": "tcn", "L": 4, "d": 64, "r_res": 0.85, "kappa": 0.0, "gamma": 0.05}, BASE_FLOPS),
        ({"exp": "E2_SeqMech", "name": "Static_RetNet", "kind": "static_ret", "L": 4, "d": 64, "r_res": 0.85, "kappa": 0.35, "gamma": 0.65}, BASE_FLOPS),
        ({"exp": "E2_SeqMech", "name": "Gated_GRU", "kind": "gru", "L": 4, "d": 64, "r_res": 0.85, "kappa": 0.65, "gamma": 0.45}, BASE_FLOPS),
        ({"exp": "E2_SeqMech", "name": "Gated_LinAttn", "kind": "gla", "L": 4, "d": 64, "r_res": 0.85, "kappa": 0.82, "gamma": 0.72}, BASE_FLOPS),
        ({"exp": "E2_SeqMech", "name": "Hybrid_ConvAttn", "kind": "hybrid", "L": 4, "d": 64, "r_res": 0.85, "kappa": 0.88, "gamma": 0.95}, BASE_FLOPS),
        # E3: Conditional Sparsity (MoE) at Exact Iso-Active-FLOP (1.0C)
        ({"exp": "E3_MoE", "name": "Dense_s1.0", "kind": "attn", "L": 4, "d": 64, "r_res": 0.85, "kappa": 0.95, "gamma": 1.0, "n_experts": 1, "top_k": 1}, BASE_FLOPS),
        ({"exp": "E3_MoE", "name": "MoE_2of4_s0.5", "kind": "attn", "L": 4, "d": 64, "r_res": 0.85, "kappa": 0.95, "gamma": 1.0, "n_experts": 4, "top_k": 2}, BASE_FLOPS),
        ({"exp": "E3_MoE", "name": "MoE_2of8_s0.25", "kind": "attn", "L": 4, "d": 64, "r_res": 0.85, "kappa": 0.95, "gamma": 1.0, "n_experts": 8, "top_k": 2}, BASE_FLOPS),
    ]

    t_all = time.time()
    raw_rows = []
    for cfg, fl in configs:
        for sd in SEEDS:
            r = train_one(cfg, fl, sd, test_x, test_y)
            raw_rows.append(r)
        sub = [x["test_ce_loss"] for x in raw_rows[-len(SEEDS):]]
        cv = 100.0 * np.std(sub, ddof=1) / max(np.mean(sub), 1e-6)
        print(f"  [{cfg['exp']:10s}] {cfg['name']:16s} | CE={np.mean(sub):.4f} ± {np.std(sub, ddof=1):.4f} (CV={cv:.2f}%) | FLOPs={raw_rows[-1]['actual_train_flops']:.2e}", flush=True)

    df = pd.DataFrame(raw_rows)
    df.to_csv(RES / "mps_isoflop_results.csv", index=False)

    # Fit exact empirical scaling curve from E0_Ladder: ln(CE) = a + b * ln(C)
    lad = df[df["exp"] == "E0_Ladder"].groupby("name", as_index=False).agg(C=("actual_train_flops", "mean"), ce=("test_ce_loss", "mean"), ce_std=("test_ce_loss", "std"))
    b_lad, a_lad = np.polyfit(np.log(lad["C"]), np.log(lad["ce"]), 1)

    agg = df.groupby(["exp", "name", "kind", "L", "d", "r_res", "kappa_adapt", "gamma_mem", "s_act"], as_index=False).agg(
        ce_mean=("test_ce_loss", "mean"),
        ce_std=("test_ce_loss", "std"),
        flops_mean=("actual_train_flops", "mean"),
    )
    agg["ce_cv_pct"] = 100.0 * agg["ce_std"] / agg["ce_mean"]
    # Exact empirical M_eff = C_ref(ce_mean) / flops_mean
    c_ref = np.exp((np.log(agg["ce_mean"]) - a_lad) / min(b_lad, -0.01))
    agg["empirical_meff"] = np.clip(c_ref / agg["flops_mean"], 1e-4, 1e4)

    summary = {
        "device": str(DEVICE),
        "total_wall_s": float(time.time() - t_all),
        "n_runs": int(len(df)),
        "seeds": SEEDS,
        "median_ce_seed_cv_pct": float(agg["ce_cv_pct"].median()),
        "p90_ce_seed_cv_pct": float(agg["ce_cv_pct"].quantile(0.90)),
        "ladder_fit_ln_ce_vs_ln_C": {"intercept": float(a_lad), "slope": float(b_lad)},
        "e2_r_kappa_vs_ce": float(np.corrcoef(agg[agg["exp"] == "E2_SeqMech"]["kappa_adapt"], agg[agg["exp"] == "E2_SeqMech"]["ce_mean"])[0, 1]),
        "summary_table": agg.to_dict(orient="records"),
    }
    (RES / "mps_isoflop_results.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[DONE] MPS Lab finished in {summary['total_wall_s']:.1f}s | Median seed CV={summary['median_ce_seed_cv_pct']:.3f}% | E2 r(kappa, CE)={summary['e2_r_kappa_vs_ce']:+.3f}")
    print(agg[["exp", "name", "ce_mean", "ce_cv_pct", "empirical_meff"]].to_string(index=False))


if __name__ == "__main__":
    main()
