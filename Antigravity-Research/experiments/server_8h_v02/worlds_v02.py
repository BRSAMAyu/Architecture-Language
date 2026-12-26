#!/usr/bin/env python3
"""Three orthogonal controllable synthetic worlds with exact closed-form Bayes oracles.

Extends Codex's Server-8h/worlds.py (S_loc) with:
  - S_het: High-heterogeneity non-translation-invariant world (Codex v0.1 §9.2)
           where GAP CNN (ResNet20) is structurally handicapped vs MLP/Transformer.
  - S_mem: Controllable-distance associative KV retrieval sequence (L=128, V=48)
           requiring 64 bits of working memory across ~94 distractors (v0.2 b_work < R_query).

All worlds use independent SeedSequence streams and support formal root SHA-256 commitment.
Zero training or external data.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

DEV_ROOT = 74101  # Development/smoke ONLY — never reuse for formal server runs!

# ---------------------------------------------------------------------------
# Shared information-theoretic helpers
# ---------------------------------------------------------------------------
def entropy_bits(probs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Shannon entropy in bits for binary scalar prob or categorical distribution (last axis)."""
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim == 0 or (p.ndim == 1 and p.size != 1 and not np.isclose(p.sum(), 1.0)):
        pc = np.clip(p, eps, 1.0 - eps)
        return -(pc * np.log2(pc) + (1.0 - pc) * np.log2(1.0 - pc))
    pc = np.clip(p, eps, 1.0)
    return -np.sum(pc * np.log2(pc), axis=-1)


def compute_delta_experience(loss_aa: float, loss_ab: float, loss_ba: float, loss_bb: float) -> float:
    """Exact cross-world experience contribution: positive = correct experience beats unrelated."""
    return 0.5 * ((loss_ab + loss_ba) - (loss_aa + loss_bb))


def commit_formal_root(root_int: int, out_path: Path | None = None) -> dict[str, str]:
    """Commit SHA-256 hash of formal root seed before seeing any formal experiment results."""
    payload = f"server_8h_v02_formal_root:{int(root_int)}".encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    rec = {"commitment_sha256": digest, "note": "Keep root_int sealed until formal runs seal."}
    if out_path is not None:
        out_path.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return rec


def _check_zero_collisions(x: np.ndarray, n_train: int, n_val: int) -> bool:
    """Verify no exact covariate collision across train/val/test splits."""
    seen: set[bytes] = set()
    flat = np.ascontiguousarray(x).reshape(len(x), -1)
    for row in flat:
        b = row.tobytes()
        if b in seen:
            return False
        seen.add(b)
    return True


# ---------------------------------------------------------------------------
# World 1: S_loc — 8x8 Adjacent-Edge XOR (224 rules, 10% flip noise)
# ---------------------------------------------------------------------------
LOC_EDGES = [(i, j) for i in range(64) for j in (i + 1, i + 8) if j < 64 and (j == i + 8 or i % 8 < 7)]
assert len(LOC_EDGES) == 112


def _loc_candidates(x: np.ndarray) -> np.ndarray:
    a, b = np.array(LOC_EDGES).T
    prod = x[:, a] * x[:, b]
    return np.concatenate([prod, -prod], axis=1)


def pair_loc(
    pair_id: int,
    *,
    root: int = DEV_ROOT,
    n_train: int = 256,
    n_val: int = 512,
    n_test: int = 2048,
    noise: float = 0.10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate paired (A, B) S_loc worlds sharing identical covariates X.
    Returns (x[N,64] in {-1,+1}, ys[2,N] in {0,1}, rule_ids[2]).
    """
    n_tot = n_train + n_val + n_test
    for attempt in range(8):
        streams = np.random.SeedSequence([root, 101, pair_id, attempt]).spawn(3)
        x = np.random.default_rng(streams[0]).choice(np.array([-1, 1], dtype=np.int8), (n_tot, 64))
        if not _check_zero_collisions(x, n_train, n_val):
            continue
        h = _loc_candidates(x)
        ys, rids = [], []
        for st in streams[1:]:
            rng = np.random.default_rng(st)
            rid = int(rng.integers(h.shape[1]))
            clean = h[:, rid] > 0
            ys.append((clean ^ (rng.random(n_tot) < noise)).astype(np.int64))
            rids.append(rid)
        return x, np.stack(ys), np.array(rids, dtype=np.int64)
    raise RuntimeError("Failed to sample collision-free S_loc pair")


def oracle_loc(train_x: np.ndarray, train_y: np.ndarray, query_x: np.ndarray, noise: float = 0.10) -> np.ndarray:
    """Exact Bayes P(Y=1 | query_x, train) under uniform prior over 224 edge-XOR rules."""
    if len(train_x) == 0:
        return np.full(len(query_x), 0.5, dtype=np.float64)
    h_tr = _loc_candidates(train_x) > 0
    err = (h_tr != train_y[:, None]).sum(axis=0)
    log_odds = np.log((1.0 - noise) / noise)
    lw = -(err - err.min()) * log_odds
    w = np.exp(lw)
    w /= w.sum()
    return noise + (1.0 - 2.0 * noise) * ((_loc_candidates(query_x) > 0) @ w)


# ---------------------------------------------------------------------------
# World 2: S_het — Non-Translation-Invariant Position-Specific Rules (128 rules)
# ---------------------------------------------------------------------------
def _het_candidates(x: np.ndarray) -> np.ndarray:
    # 64 positive rules (x_i == +1) + 64 negative rules (x_i == -1)
    return np.concatenate([x > 0, x < 0], axis=1)


def pair_het(
    pair_id: int,
    *,
    root: int = DEV_ROOT,
    n_train: int = 128,
    n_val: int = 512,
    n_test: int = 2048,
    noise: float = 0.10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Paired (A, B) position-specific worlds (Codex v0.1 §9.2 CNN-sharing reversal)."""
    n_tot = n_train + n_val + n_test
    for attempt in range(8):
        streams = np.random.SeedSequence([root, 202, pair_id, attempt]).spawn(3)
        x = np.random.default_rng(streams[0]).choice(np.array([-1, 1], dtype=np.int8), (n_tot, 64))
        if not _check_zero_collisions(x, n_train, n_val):
            continue
        h = _het_candidates(x)
        ys, rids = [], []
        for st in streams[1:]:
            rng = np.random.default_rng(st)
            rid = int(rng.integers(h.shape[1]))
            clean = h[:, rid]
            ys.append((clean ^ (rng.random(n_tot) < noise)).astype(np.int64))
            rids.append(rid)
        return x, np.stack(ys), np.array(rids, dtype=np.int64)
    raise RuntimeError("Failed to sample collision-free S_het pair")


def oracle_het(train_x: np.ndarray, train_y: np.ndarray, query_x: np.ndarray, noise: float = 0.10) -> np.ndarray:
    """Exact Bayes P(Y=1 | query_x, train) under uniform prior over 128 coordinate-sign rules."""
    if len(train_x) == 0:
        return np.full(len(query_x), 0.5, dtype=np.float64)
    err = (_het_candidates(train_x) != train_y[:, None]).sum(axis=0)
    log_odds = np.log((1.0 - noise) / noise)
    w = np.exp(-(err - err.min()) * log_odds)
    w /= w.sum()
    return noise + (1.0 - 2.0 * noise) * (_het_candidates(query_x) @ w)


# ---------------------------------------------------------------------------
# World 3: S_mem — Associative KV Retrieval (L=128, V=48, 256 world rules)
# ---------------------------------------------------------------------------
MEM_SEQ_LEN = 128
MEM_VOCAB = 48
MEM_N_KEYS = 16  # keys: 0..15, vals: 16..31, distractors: 32..47
MEM_N_HYP = 256  # (offset_w in 0..15, shift_w in 0..15)


def _mem_hyp_table(kv_vals: np.ndarray, query_keys: np.ndarray) -> np.ndarray:
    """Return predicted class index [N, 256] for all (offset_w, shift_w) hypotheses.

    kv_vals: [N, 16] with values in 0..15 (subtracted 16).
    query_keys: [N] in 0..15.
    Rule (offset, shift): target = (kv_vals[n, (q + offset) % 16] + shift) % 16.
    """
    N = len(query_keys)
    offs = np.arange(16)[None, :]  # [1, 16]
    idx = (query_keys[:, None] + offs) % 16  # [N, 16]
    base_v = kv_vals[np.arange(N)[:, None], idx]  # [N, 16]
    shifts = np.arange(16)[None, None, :]  # [1, 1, 16]
    preds = (base_v[:, :, None] + shifts) % 16  # [N, 16, 16]
    return preds.reshape(N, 256)


def _extract_mem_kv_q(seq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Recover per-sequence (kv_vals[N,16] in 0..15, query_key[N] in 0..15) from tokens."""
    N = seq.shape[0]
    kv_vals = np.zeros((N, 16), dtype=np.int64)
    for pair_idx in range(16):
        k = seq[:, 2 * pair_idx]
        v = seq[:, 2 * pair_idx + 1] - 16
        kv_vals[np.arange(N), k] = v
    query_keys = seq[:, 126]
    return kv_vals, query_keys


def pair_mem(
    pair_id: int,
    *,
    root: int = DEV_ROOT,
    n_train: int = 256,
    n_val: int = 512,
    n_test: int = 1024,
    noise: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Paired (A, B) associative KV retrieval sequences (L=128, V=48).

    Layout: positions 0..31 contain 16 shuffled (key, val) pairs (64 bits per-sequence state);
            positions 32..125 contain 94 distractor tokens (32..47);
            position 126 contains query_key (0..15);
            position 127 is a pad/readout token (0) where model predicts 16-class target (0..15).
    """
    n_tot = n_train + n_val + n_test
    streams = np.random.SeedSequence([root, 303, pair_id]).spawn(3)
    rng_x = np.random.default_rng(streams[0])
    seq = np.zeros((n_tot, MEM_SEQ_LEN), dtype=np.int64)
    kv_vals = np.zeros((n_tot, 16), dtype=np.int64)
    query_keys = rng_x.integers(0, 16, size=n_tot)

    for i in range(n_tot):
        keys_perm = rng_x.permutation(16)
        vals_perm = rng_x.integers(0, 16, size=16)
        kv_vals[i, keys_perm] = vals_perm
        for j in range(16):
            seq[i, 2 * j] = keys_perm[j]
            seq[i, 2 * j + 1] = 16 + vals_perm[j]
        seq[i, 32:126] = rng_x.integers(32, 48, size=94)
        seq[i, 126] = query_keys[i]
        seq[i, 127] = 0

    hyp_all = _mem_hyp_table(kv_vals, query_keys)  # [N, 256]
    ys, rids = [], []
    for st in streams[1:]:
        rng = np.random.default_rng(st)
        rid = int(rng.integers(MEM_N_HYP))
        y = hyp_all[:, rid].copy()
        flip_mask = rng.random(n_tot) < noise
        n_flip = int(flip_mask.sum())
        if n_flip > 0:
            # Uniform over the 15 wrong classes -> exact symmetric channel!
            delta = rng.integers(1, 16, size=n_flip)
            y[flip_mask] = (y[flip_mask] + delta) % 16
        ys.append(y.astype(np.int64))
        rids.append(rid)
    return seq, np.stack(ys), np.array(rids, dtype=np.int64)


def oracle_mem(train_x: np.ndarray, train_y: np.ndarray, query_x: np.ndarray, noise: float = 0.05) -> np.ndarray:
    """Exact Bayes 16-class distribution P(Y=c | query_x, train) over 256 (offset, shift) rules."""
    nq = len(query_x)
    if len(train_x) == 0:
        return np.full((nq, 16), 1.0 / 16.0, dtype=np.float64)
    kv_tr, q_tr = _extract_mem_kv_q(train_x)
    hyp_tr = _mem_hyp_table(kv_tr, q_tr)  # [N_tr, 256]
    err = (hyp_tr != train_y[:, None]).sum(axis=0)
    log_odds = np.log((1.0 - noise) / (noise / 15.0))
    w = np.exp(-(err - err.min()) * log_odds)
    w /= w.sum()

    kv_q, q_q = _extract_mem_kv_q(query_x)
    hyp_q = _mem_hyp_table(kv_q, q_q)  # [N_q, 256]
    # Exact posterior predictive: P(c) = noise/15 + (1 - noise - noise/15) * sum_{h: hyp_q==c} w[h]
    probs = np.full((nq, 16), noise / 15.0, dtype=np.float64)
    coef = (1.0 - noise) - (noise / 15.0)
    for c in range(16):
        probs[:, c] += coef * ((hyp_q == c) @ w)
    return probs


def pair_mem_k(
    pair_id: int,
    n_kv_pairs: int,
    *,
    root: int = DEV_ROOT,
    n_train: int = 32768,
    n_val: int = 512,
    n_test: int = 1024,
    noise: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parameterized working-memory KV retrieval (R_query = 4 * n_kv_pairs bits, L0=4.0 bit).

    Identical sequence length (L=128), vocab (48), and 16-class readout at pos=127 as S_mem_v2,
    varying only the number of (key, val) pairs placed before the distractor gap (32..125+ pad).
    """
    assert 1 <= n_kv_pairs <= 16
    n_tot = n_train + n_val + n_test
    streams = np.random.SeedSequence([root, 500 + n_kv_pairs, pair_id]).spawn(3)
    rng_x = np.random.default_rng(streams[0])
    seq = np.zeros((n_tot, MEM_SEQ_LEN), dtype=np.int64)
    kv_vals = np.zeros((n_tot, n_kv_pairs), dtype=np.int64)
    query_keys = rng_x.integers(0, n_kv_pairs, size=n_tot)

    d_start = 2 * n_kv_pairs
    d_len = 126 - d_start
    for i in range(n_tot):
        keys_perm = rng_x.permutation(n_kv_pairs)
        vals_perm = rng_x.integers(0, 16, size=n_kv_pairs)
        kv_vals[i, keys_perm] = vals_perm
        for j in range(n_kv_pairs):
            seq[i, 2 * j] = keys_perm[j]
            seq[i, 2 * j + 1] = 16 + vals_perm[j]
        seq[i, d_start:126] = rng_x.integers(32, 48, size=d_len)
        seq[i, 126] = query_keys[i]
        seq[i, 127] = 0

    n_hyp = n_kv_pairs * 16
    offs = np.arange(n_kv_pairs)[None, :]
    idx = (query_keys[:, None] + offs) % n_kv_pairs
    base_v = kv_vals[np.arange(n_tot)[:, None], idx]
    shifts = np.arange(16)[None, None, :]
    hyp_all = ((base_v[:, :, None] + shifts) % 16).reshape(n_tot, n_hyp)

    ys, rids = [], []
    for st in streams[1:]:
        rng = np.random.default_rng(st)
        rid = int(rng.integers(n_hyp))
        y = hyp_all[:, rid].copy()
        flip_mask = rng.random(n_tot) < noise
        n_flip = int(flip_mask.sum())
        if n_flip > 0:
            y[flip_mask] = (y[flip_mask] + rng.integers(1, 16, size=n_flip)) % 16
        ys.append(y.astype(np.int64))
        rids.append(rid)
    return seq, np.stack(ys), np.array(rids, dtype=np.int64)


def pair_mem_bijective(
    pair_id: int,
    n_kv_pairs: int,
    *,
    root: int = DEV_ROOT,
    n_train: int = 65536,
    n_val: int = 512,
    n_test: int = 1024,
    noise: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Zero-shortcut bijective associative KV retrieval (L=128, V=48, BoV* == log2(K) exact!).

    Every sequence contains ALL K distinct values 0..K-1 in a random permutation (NO replacement),
    paired with ALL K distinct keys 0..K-1 in a random permutation:
      - positions 0..2K-1   : K (key_j, 16 + val_j) pairs
      - positions 2K..126   : 127 - 2K distractors (32..47)
      - position 127        : query_key DIRECTLY at final readout position!
    World rule: (offset_w in 0..K-1, shift_w in 0..K-1), target in 0..K-1,
      y = (kv_vals[(q + offset_w) % K] + shift_w) % K, with symmetric channel noise over K-1 errors.
    Because every value in 0..K-1 appears exactly once in every sequence, ANY estimator that
    ignores query_key or key-value bindings has exact Shannon entropy log2(K) == L0 (0 shortcut bits!).
    """
    if n_kv_pairs not in (4, 8, 16):
        raise ValueError(f"n_kv_pairs must be in (4, 8, 16), got {n_kv_pairs}")
    k = int(n_kv_pairs)
    n_tot = n_train + n_val + n_test
    streams = np.random.SeedSequence([root, 700 + k, pair_id]).spawn(3)
    rng_x = np.random.default_rng(streams[0])
    seq = np.zeros((n_tot, MEM_SEQ_LEN), dtype=np.int64)
    kv_vals = np.zeros((n_tot, k), dtype=np.int64)
    query_keys = rng_x.integers(0, k, size=n_tot)

    d_start = 2 * k
    d_len = 127 - d_start
    for i in range(n_tot):
        keys_perm = rng_x.permutation(k)
        vals_perm = rng_x.permutation(k)  # Exact bijection: zero value-multiset shortcut!
        kv_vals[i, keys_perm] = vals_perm
        for j in range(k):
            seq[i, 2 * j] = keys_perm[j]
            seq[i, 2 * j + 1] = 16 + vals_perm[j]
        seq[i, d_start:127] = rng_x.integers(32, 48, size=d_len)
        seq[i, 127] = query_keys[i]

    n_hyp = k * k
    offs = np.arange(k)[None, :]
    idx = (query_keys[:, None] + offs) % k
    base_v = kv_vals[np.arange(n_tot)[:, None], idx]
    shifts = np.arange(k)[None, None, :]
    hyp_all = ((base_v[:, :, None] + shifts) % k).reshape(n_tot, n_hyp)

    ys, rids = [], []
    for st in streams[1:]:
        rng = np.random.default_rng(st)
        rid = int(rng.integers(n_hyp))
        y = hyp_all[:, rid].copy()
        flip_mask = rng.random(n_tot) < noise
        n_flip = int(flip_mask.sum())
        if n_flip > 0:
            y[flip_mask] = (y[flip_mask] + rng.integers(1, k, size=n_flip)) % k
        ys.append(y.astype(np.int64))
        rids.append(rid)
    return seq, np.stack(ys), np.array(rids, dtype=np.int64)


def bov_oracle_bits_bijective(n_kv_pairs: int, noise: float = 0.05) -> float:
    """Exact shift-aware BoV* oracle entropy for bijective KV retrieval (equals log2(K) exactly)."""
    k = int(n_kv_pairs)
    inv_k = 1.0 / float(k)
    p_hit = (noise / float(k - 1)) + ((1.0 - noise) - noise / float(k - 1)) * inv_k
    # Exact check: p_hit == 1/K identically for all symmetric noise levels
    probs = np.full(k, p_hit, dtype=np.float64)
    return float(-np.sum(probs * np.log2(probs)))


# ---------------------------------------------------------------------------
# World 4: S_mix_tau05 — 50/50 Equal-Weight Mixture of S_loc + S_het (exact Bayes)
# ---------------------------------------------------------------------------
def pair_mix_tau05(
    pair_id: int,
    *,
    root: int = DEV_ROOT,
    n_train: int = 4096,
    n_val: int = 512,
    n_test: int = 2048,
    noise: float = 0.10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Paired (A, B) 50/50 mixture of local edge-XOR (tau=0) and position-specific (tau=1).

    For each sample x and world rule (r_loc, r_het), P(Y=1|x) = 0.5 + (0.5-noise)*(0.5*s_loc + 0.5*s_het)
    where s_loc, s_het in {-1,+1}. Bayes floor = 0.5*H(noise) + 0.5*1.0 = 0.7345 bit (< L0=1.0).
    Returns (x[N,64], ys[2,N], rule_ids[2,2]).
    """
    n_tot = n_train + n_val + n_test
    for attempt in range(8):
        streams = np.random.SeedSequence([root, 404, pair_id, attempt]).spawn(3)
        x = np.random.default_rng(streams[0]).choice(np.array([-1, 1], dtype=np.int8), (n_tot, 64))
        if not _check_zero_collisions(x, n_train, n_val):
            continue
        h_loc = _loc_candidates(x) > 0
        h_het = _het_candidates(x)
        ys, rids = [], []
        for st in streams[1:]:
            rng = np.random.default_rng(st)
            r_l = int(rng.integers(h_loc.shape[1]))
            r_h = int(rng.integers(h_het.shape[1]))
            choose_het = rng.random(n_tot) < 0.5
            clean = np.where(choose_het, h_het[:, r_h], h_loc[:, r_l])
            ys.append((clean ^ (rng.random(n_tot) < noise)).astype(np.int64))
            rids.append((r_l, r_h))
        return x, np.stack(ys), np.array(rids, dtype=np.int64)
    raise RuntimeError("Failed to sample collision-free S_mix_tau05 pair")


def oracle_mix_tau05(train_x: np.ndarray, train_y: np.ndarray, query_x: np.ndarray, noise: float = 0.10) -> np.ndarray:
    """Exact Bayes P(Y=1 | query_x, train) over all 224 x 128 = 28,672 (r_loc, r_het) pairs."""
    if len(train_x) == 0:
        return np.full(len(query_x), 0.5, dtype=np.float64)
    hl_tr = (_loc_candidates(train_x) > 0).astype(np.float32)  # [N, 224]
    hh_tr = _het_candidates(train_x).astype(np.float32)        # [N, 128]
    y_tr = train_y.astype(np.float32)
    # Per-sample log likelihood under p=1-noise (match both), noise (miss both), 0.5 (split)
    ll_both = np.log(1.0 - noise)
    ll_none = np.log(noise)
    ll_half = np.log(0.5)
    # Match matrices: ml[i, l] in {0,1}, mh[i, h] in {0,1}
    ml = (hl_tr == y_tr[:, None]).astype(np.float32)
    mh = (hh_tr == y_tr[:, None]).astype(np.float32)
    # Total count of matches across (l, h): sum_i (ml + mh) -> use matrix multiply for (ml*mh)
    # ll = c2*ll_both + c0*ll_none + c1*ll_half where c2=ml.T@mh, c0=(1-ml).T@(1-mh), c1=N-c2-c0
    n_obs = float(len(train_y))
    c2 = ml.T @ mh
    c0 = (1.0 - ml).T @ (1.0 - mh)
    c1 = n_obs - c2 - c0
    lp = c2 * ll_both + c0 * ll_none + c1 * ll_half
    lp -= lp.max()
    w = np.exp(lp.astype(np.float64))
    w /= w.sum()
    w_loc = w.sum(axis=1)
    w_het = w.sum(axis=0)
    p_loc = ((_loc_candidates(query_x) > 0) @ w_loc)
    p_het = (_het_candidates(query_x) @ w_het)
    return noise + (1.0 - 2.0 * noise) * (0.5 * p_loc + 0.5 * p_het)


# ---------------------------------------------------------------------------
# World 5: S_hier_d3 — Distant Degree-3 Compositional Parity (256 rules)
# ---------------------------------------------------------------------------
def _sample_hier_d3_tuples(root: int = DEV_ROOT, n_tuples: int = 128, min_l1: int = 3) -> np.ndarray:
    """Deterministically sample 128 distinct distant 3-tuples (Q0, Q1, Q2/Q3) on 8x8 grid."""
    rng = np.random.default_rng(np.random.SeedSequence([root, 601]))
    q0 = [r * 8 + c for r in range(4) for c in range(4)]
    q1 = [r * 8 + c for r in range(4) for c in range(4, 8)]
    q23 = [r * 8 + c for r in range(4, 8) for c in range(8)]

    def _l1(a: int, b: int) -> int:
        return abs(a // 8 - b // 8) + abs(a % 8 - b % 8)

    tuples: list[tuple[int, int, int]] = []
    seen: set[tuple[int, int, int]] = set()
    for _ in range(n_tuples * 200):
        i0 = int(q0[int(rng.integers(len(q0)))])
        i1 = int(q1[int(rng.integers(len(q1)))])
        i2 = int(q23[int(rng.integers(len(q23)))])
        if _l1(i0, i1) < min_l1 or _l1(i0, i2) < min_l1 or _l1(i1, i2) < min_l1:
            continue
        t = (i0, i1, i2)
        if t in seen:
            continue
        seen.add(t)
        tuples.append(t)
        if len(tuples) == n_tuples:
            return np.array(tuples, dtype=np.int64)
    raise RuntimeError(f"Failed to sample {n_tuples} distant 3-tuples with min_l1={min_l1}")


def _hier_d3_candidates(x: np.ndarray, tuples: np.ndarray | None = None, *, root: int = DEV_ROOT) -> np.ndarray:
    """Return boolean [N, 256] hypothesis table: 128 distant 3-way parities x 2 signs."""
    if tuples is None:
        tuples = _sample_hier_d3_tuples(root=root)
    prod = x[:, tuples[:, 0]] * x[:, tuples[:, 1]] * x[:, tuples[:, 2]]
    return np.concatenate([prod > 0, prod < 0], axis=1)


def pair_hier_d3(
    pair_id: int,
    *,
    root: int = DEV_ROOT,
    n_train: int = 8192,
    n_val: int = 512,
    n_test: int = 2048,
    noise: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Paired (A, B) distant degree-3 compositional parity worlds on 8x8 {-1,+1} grid.

    Exact zero 1st- and 2nd-order mutual information: linear, Naive Bayes, and degree-2 models
    have theoretical floor 1.0000 bit (50% error); Bayes floor at noise=0.05 is H(0.05)=0.2864 bit.
    Pairwise L1 distance >= 3 ensures no single 3x3 conv kernel observes all 3 active coordinates.
    """
    n_tot = n_train + n_val + n_test
    tuples = _sample_hier_d3_tuples(root=root)
    for attempt in range(8):
        streams = np.random.SeedSequence([root, 602, pair_id, attempt]).spawn(3)
        x = np.random.default_rng(streams[0]).choice(np.array([-1, 1], dtype=np.int8), (n_tot, 64))
        if not _check_zero_collisions(x, n_train, n_val):
            continue
        h = _hier_d3_candidates(x, tuples=tuples)
        ys, rids = [], []
        for st in streams[1:]:
            rng = np.random.default_rng(st)
            rid = int(rng.integers(h.shape[1]))
            clean = h[:, rid]
            ys.append((clean ^ (rng.random(n_tot) < noise)).astype(np.int64))
            rids.append(rid)
        return x, np.stack(ys), np.array(rids, dtype=np.int64)
    raise RuntimeError("Failed to sample collision-free S_hier_d3 pair")


def oracle_hier_d3(
    train_x: np.ndarray,
    train_y: np.ndarray,
    query_x: np.ndarray,
    noise: float = 0.05,
    *,
    root: int = DEV_ROOT,
) -> np.ndarray:
    """Exact Bayes P(Y=1 | query_x, train) over uniform prior on 256 distant 3-parity rules."""
    if len(train_x) == 0:
        return np.full(len(query_x), 0.5, dtype=np.float64)
    tuples = _sample_hier_d3_tuples(root=root)
    err = (_hier_d3_candidates(train_x, tuples=tuples) != train_y[:, None]).sum(axis=0)
    log_odds = np.log((1.0 - noise) / noise)
    w = np.exp(-(err - err.min()) * log_odds)
    w /= w.sum()
    return noise + (1.0 - 2.0 * noise) * (_hier_d3_candidates(query_x, tuples=tuples) @ w)


def _self_test() -> None:
    # 1. S_loc
    xl, yl, _ = pair_loc(0, root=DEV_ROOT)
    assert _check_zero_collisions(xl, 256, 512)
    assert np.allclose(oracle_loc(xl[:0], yl[0, :0], xl[768:]), 0.5)
    h10 = float(entropy_bits(0.10))
    print(f"[S_loc] floor={h10:.4f} bit | n=16:{entropy_bits(oracle_loc(xl[:16], yl[0,:16], xl[768:])).mean():.4f} "
          f"n=32:{entropy_bits(oracle_loc(xl[:32], yl[0,:32], xl[768:])).mean():.4f} "
          f"n=256:{entropy_bits(oracle_loc(xl[:256], yl[0,:256], xl[768:])).mean():.4f}")

    # 2. S_het
    xh, yh, _ = pair_het(0, root=DEV_ROOT)
    assert _check_zero_collisions(xh, 128, 512)
    assert np.allclose(oracle_het(xh[:0], yh[0, :0], xh[640:]), 0.5)
    print(f"[S_het] floor={h10:.4f} bit | n=8:{entropy_bits(oracle_het(xh[:8], yh[0,:8], xh[640:])).mean():.4f} "
          f"n=32:{entropy_bits(oracle_het(xh[:32], yh[0,:32], xh[640:])).mean():.4f} "
          f"n=128:{entropy_bits(oracle_het(xh[:128], yh[0,:128], xh[640:])).mean():.4f}")

    # 3. S_mem
    xm, ym, _ = pair_mem(0, root=DEV_ROOT)
    p0 = oracle_mem(xm[:0], ym[0, :0], xm[768:])
    assert np.allclose(p0.sum(axis=-1), 1.0) and np.allclose(p0, 1.0 / 16.0)
    h_mem_floor = float(entropy_bits(np.array([0.95] + [0.05 / 15.0] * 15)).item())
    p2 = oracle_mem(xm[:2], ym[0, :2], xm[768:])
    p8 = oracle_mem(xm[:8], ym[0, :8], xm[768:])
    p256 = oracle_mem(xm[:256], ym[0, :256], xm[768:])
    assert np.allclose(p256.sum(axis=-1), 1.0)
    print(f"[S_mem] floor={h_mem_floor:.4f} bit (L0=4.0000) | n=2:{entropy_bits(p2).mean():.4f} "
          f"n=8:{entropy_bits(p8).mean():.4f} n=256:{entropy_bits(p256).mean():.4f}")
    print("OK: All 3 orthogonal synthetic worlds passed exact Bayes oracle self-tests.")


if __name__ == "__main__":
    _self_test()
