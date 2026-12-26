#!/usr/bin/env python3
"""Dataset preparer & integrity verifier for Server-8h v0.2.

Modes:
  --offline-smoke <dir>  : Verifies read-only OptDigits/PenDigits, generates dev S_loc/S_het/S_mem,
                           and writes tiny deterministic V/VP/W512/W128 fixtures for offline tests.
  --prepare-worlds <dir> : Generates S_loc/S_het/S_mem worlds (dev root 74101 or --formal-root INT
                           with SHA-256 commitment written BEFORE any formal training).
  --fetch-real <dir>     : Downloads CIFAR-10 (V/VP, stratified split seed 702, perm seed 708)
                           and WikiText-103 raw (W512/W128, cross-split duplicate audit).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tarfile
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
ROOT = Path("/Users/a/research/CGI asset/Architecture-Language")
OPTDIGITS_PATH = ROOT / "Training-History/data/optdigits.npz"
PENDIGITS_PATH = ROOT / "Training-History/data/pendigits.npz"
EXPECTED_OPTDIGITS_SHA = "4bda60fc04f1b1d884fe77fe4939f12e39879b4bccbcf60acdb83a7f437ea6f3"

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import worlds_v02 as W


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_classic_digits(opt_path: Path | None = None, pen_path: Path | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    pairs = [
        ("optdigits", opt_path if opt_path is not None else OPTDIGITS_PATH),
        ("pendigits", pen_path if pen_path is not None else PENDIGITS_PATH),
    ]
    for name, path in pairs:
        assert path.exists(), f"Missing read-only archive: {path}"
        digest = sha256_file(path)
        if name == "optdigits":
            assert digest == EXPECTED_OPTDIGITS_SHA, f"OptDigits SHA mismatch: {digest}"
        d = np.load(path)
        out[name] = {"path": str(path), "sha256": digest, "shapes": {k: list(d[k].shape) for k in d.files}}
    return out


def make_spatial_permutation(n_pixels: int = 1024, seed: int = 708) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.Generator(np.random.PCG64(seed))
    perm = rng.permutation(n_pixels)
    inv = np.argsort(perm)
    assert np.array_equal(perm[inv], np.arange(n_pixels))
    return perm, inv


def verify_mlp_permutation_invariance(perm: np.ndarray, in_ch: int = 3, h: int = 32, w: int = 32) -> float:
    """Zero-training proof that permuting input pixels & matching fc1 columns yields identical logits."""
    torch.manual_seed(0)
    flat = in_ch * h * w
    mlp1 = nn.Sequential(nn.Linear(flat, 32), nn.ReLU(), nn.Linear(32, 10))
    mlp2 = nn.Sequential(nn.Linear(flat, 32), nn.ReLU(), nn.Linear(32, 10))
    mlp2.load_state_dict(mlp1.state_dict())

    # Column indices for channel-major (C, H, W) flattened
    col_perm = np.concatenate([c * (h * w) + perm for c in range(in_ch)])
    col_perm_t = torch.from_numpy(col_perm).long()
    with torch.no_grad():
        mlp2[0].weight.copy_(mlp1[0].weight[:, col_perm_t])
        x = torch.randn(4, in_ch, h, w)
        x_p = x.view(4, in_ch, h * w)[:, :, torch.from_numpy(perm).long()].view(4, in_ch, h, w)
        y1 = mlp1(x.reshape(4, -1))
        y2 = mlp2(x_p.reshape(4, -1))
        max_diff = float((y1 - y2).abs().max().item())
    assert max_diff < 1e-5, f"MLP permutation invariance violated: {max_diff}"
    return max_diff


def save_synthetic_worlds(out_dir: Path, root: int, n_pairs: int = 2, is_formal: bool = False) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    meta: dict[str, Any] = {"n_pairs": n_pairs, "is_formal": is_formal}
    if is_formal:
        meta["commitment"] = W.commit_formal_root(root, out_dir / "formal_root_commitment.json")
    else:
        meta["dev_root"] = root

    for kind, fn, oracle_fn, tr, va in [
        ("S_loc", W.pair_loc, W.oracle_loc, 256, 512),
        ("S_het", W.pair_het, W.oracle_het, 128, 512),
        ("S_mem", W.pair_mem, W.oracle_mem, 256, 512),
    ]:
        kdir = out_dir / kind
        kdir.mkdir(parents=True, exist_ok=True)
        for pid in range(n_pairs):
            x, ys, rids = fn(pid, root=root, n_train=tr, n_val=va, n_test=1024 if kind == "S_mem" else 2048)
            np.savez_compressed(
                kdir / f"pair_{pid}.npz",
                x=x, ys=ys, rule_ids=rids, n_train=np.int64(tr), n_val=np.int64(va),
            )
            # Precompute exact Bayes oracle floor on test set for both worlds
            q_x = x[tr + va :]
            le_list = []
            for w_idx in range(2):
                p = oracle_fn(x[:tr], ys[w_idx, :tr], q_x)
                le_list.append(float(W.entropy_bits(p).mean()))
            meta[f"{kind}_pair{pid}_oracle_L_E_bits"] = le_list
    (out_dir / "worlds_manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def create_offline_smoke_fixtures(out_dir: Path) -> dict[str, Any]:
    """Create tiny deterministic fixtures for V/VP/W so offline smoke tests run with zero network."""
    out_dir.mkdir(parents=True, exist_ok=True)
    info: dict[str, Any] = {}
    info["digits"] = verify_classic_digits()
    info["worlds"] = save_synthetic_worlds(out_dir / "worlds", root=W.DEV_ROOT, n_pairs=1, is_formal=False)

    perm, inv = make_spatial_permutation(1024, seed=708)
    np.save(out_dir / "vp_perm_708.npy", perm)
    np.save(out_dir / "vp_inv_perm_708.npy", inv)
    info["vp_mlp_invariance_max_diff"] = verify_mlp_permutation_invariance(perm)

    rng = np.random.Generator(np.random.PCG64(702))
    # Tiny V fixture: 256 train / 64 val / 64 test
    x_tr = rng.standard_normal((256, 3, 32, 32)).astype(np.float32)
    y_tr = rng.integers(0, 10, size=256).astype(np.int64)
    x_va = rng.standard_normal((64, 3, 32, 32)).astype(np.float32)
    y_va = rng.integers(0, 10, size=64).astype(np.int64)
    x_te = rng.standard_normal((64, 3, 32, 32)).astype(np.float32)
    y_te = rng.integers(0, 10, size=64).astype(np.int64)
    np.savez_compressed(out_dir / "v_smoke.npz", x_tr=x_tr, y_tr=y_tr, x_va=x_va, y_va=y_va, x_te=x_te, y_te=y_te)

    # Tiny W byte fixture: repeated structured ASCII bytes (train 32 KiB, val 4 KiB, test 4 KiB)
    phrase = b"The quick brown fox jumps over the lazy dog. Universal compute efficiency! \n"
    train_b = np.frombuffer((phrase * 500)[:32768], dtype=np.uint8)
    val_b = np.frombuffer((phrase * 80)[:4096], dtype=np.uint8)
    test_b = np.frombuffer((phrase * 80)[:4096], dtype=np.uint8)
    np.savez_compressed(out_dir / "w_smoke.npz", train=train_b, val=val_b, test=test_b)
    info["fixtures"] = ["v_smoke.npz", "w_smoke.npz", "vp_perm_708.npy"]
    (out_dir / "smoke_manifest.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def fetch_real_datasets(out_dir: Path, hf_base: str = "https://hf-mirror.com") -> None:
    """Prepare official CIFAR-10 (local /autodl-pub cache first!) and WikiText-103 raw Parquet shards."""
    out_dir.mkdir(parents=True, exist_ok=True)
    # 1. CIFAR-10 official tarball (prefer local SeetaCloud public cache!)
    local_pub_cifar = Path("/autodl-pub/data/cifar-10/cifar-10-python.tar.gz")
    cifar_tgz = out_dir / "cifar-10-python.tar.gz"
    if not cifar_tgz.exists():
        if local_pub_cifar.exists():
            print(f"[FETCH] Using local cache {local_pub_cifar}")
            cifar_tgz = local_pub_cifar
        else:
            print("[FETCH] Downloading CIFAR-10 from Toronto mirror...")
            urllib.request.urlretrieve("https://cave.cs.toronto.edu/kriz/cifar-10-python.tar.gz", cifar_tgz)
    if not (out_dir / "cifar10_v.npz").exists():
        with tarfile.open(cifar_tgz, "r:gz") as tf:
            tf.extractall(out_dir)

        import pickle
        xs, ys = [], []
        base = out_dir / "cifar-10-batches-py"
        for i in range(1, 6):
            with (base / f"data_batch_{i}").open("rb") as f:
                d = pickle.load(f, encoding="bytes")
            xs.append(d[b"data"].reshape(-1, 3, 32, 32))
            ys.append(np.array(d[b"labels"], dtype=np.int64))
        X_all = np.concatenate(xs, axis=0).astype(np.float32) / 255.0
        y_all = np.concatenate(ys, axis=0)
        with (base / "test_batch").open("rb") as f:
            dt = pickle.load(f, encoding="bytes")
        X_te = dt[b"data"].reshape(-1, 3, 32, 32).astype(np.float32) / 255.0
        y_te = np.array(dt[b"labels"], dtype=np.int64)

        # Stratified split seed 702: 500/class val -> 45,000 train, 5,000 val
        rng = np.random.Generator(np.random.PCG64(702))
        tr_idx, va_idx = [], []
        for c in range(10):
            idx = np.where(y_all == c)[0]
            rng.shuffle(idx)
            va_idx.extend(idx[:500].tolist())
            tr_idx.extend(idx[500:].tolist())
        tr_idx, va_idx = np.array(tr_idx), np.array(va_idx)
        mu = X_all[tr_idx].mean(axis=(0, 2, 3), keepdims=True)
        sd = X_all[tr_idx].std(axis=(0, 2, 3), keepdims=True).clip(min=1e-6)
        np.savez_compressed(
            out_dir / "cifar10_v.npz",
            x_tr=(X_all[tr_idx] - mu) / sd, y_tr=y_all[tr_idx],
            x_va=(X_all[va_idx] - mu) / sd, y_va=y_all[va_idx],
            x_te=(X_te - mu) / sd, y_te=y_te,
            mu=mu, sd=sd,
        )
    perm, inv = make_spatial_permutation(1024, seed=708)
    np.save(out_dir / "vp_perm_708.npy", perm)
    np.save(out_dir / "vp_inv_perm_708.npy", inv)
    diff = verify_mlp_permutation_invariance(perm)
    print(f"[OK] CIFAR-10 ready (45k/5k/10k, VP perm 708 max_diff={diff:.2e}, sha={sha256_file(out_dir / 'cifar10_v.npz')[:16]})")

    # 2. WikiText-103 raw byte stream from 4 official Parquet shards via hf-mirror.com
    wt_out = out_dir / "wt103_bytes.npz"
    if not wt_out.exists():
        import pyarrow.parquet as pq
        base_url = f"{hf_base.rstrip('/')}/datasets/Salesforce/wikitext/resolve/main/wikitext-103-raw-v1"
        shards = {
            "train": ["train-00000-of-00002.parquet", "train-00001-of-00002.parquet"],
            "validation": ["validation-00000-of-00001.parquet"],
            "test": ["test-00000-of-00001.parquet"],
        }
        splits: dict[str, bytes] = {}
        raw_dir = out_dir / "wt103_shards"
        raw_dir.mkdir(parents=True, exist_ok=True)
        for sp, files in shards.items():
            lines_sp: list[str] = []
            for fn in files:
                lp = raw_dir / fn
                if not lp.exists() or lp.stat().st_size < 10_000:
                    url = f"{base_url}/{fn}"
                    print(f"[FETCH] Downloading {url} ...")
                    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                    with urllib.request.urlopen(req, timeout=180) as resp, lp.open("wb") as fout:
                        while True:
                            chunk = resp.read(1 << 20)
                            if not chunk:
                                break
                            fout.write(chunk)
                tbl = pq.read_table(lp, columns=["text"])
                for s in tbl["text"].to_pylist():
                    if s and s.strip():
                        lines_sp.append(s.rstrip("\r\n"))
            splits[sp] = ("\n".join(lines_sp) + "\n").encode("utf-8")
            print(f"[WT103] {sp}: {len(lines_sp)} lines, {len(splits[sp])/1e6:.2f} MB UTF-8")

        tr_lines = set(l for l in splits["train"].splitlines() if len(l) > 40)
        audit_overlap = {}
        for sp in ("validation", "test"):
            lines = [l for l in splits[sp].splitlines() if len(l) > 40]
            dup = sum(1 for l in lines if l in tr_lines)
            audit_overlap[sp] = {"dup_gt40b": dup, "total_gt40b": len(lines)}
            print(f"[AUDIT] WT103 {sp} >40B overlap with train: {dup}/{len(lines)}")

        np.savez(
            wt_out,
            train=np.frombuffer(splits["train"], dtype=np.uint8),
            val=np.frombuffer(splits["validation"], dtype=np.uint8),
            test=np.frombuffer(splits["test"], dtype=np.uint8),
        )
        manifest = {
            "cifar10_v_sha256": sha256_file(out_dir / "cifar10_v.npz"),
            "wt103_bytes_sha256": sha256_file(wt_out),
            "wt103_bytes_mb": {k: round(len(v) / 1e6, 2) for k, v in splits.items()},
            "wt103_overlap_audit": audit_overlap,
        }
        (out_dir / "real_datasets_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    else:
        print(f"[OK] WikiText-103 already ready: {wt_out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline-smoke", type=Path)
    ap.add_argument("--prepare-worlds", type=Path)
    ap.add_argument("--formal-root", type=int, default=None)
    ap.add_argument("--n-pairs", type=int, default=2)
    ap.add_argument("--fetch-real", type=Path)
    ap.add_argument("--hf-base", type=str, default="https://huggingface.co")
    args = ap.parse_args()

    if args.offline_smoke:
        info = create_offline_smoke_fixtures(args.offline_smoke)
        print(f"[OK] Offline smoke fixtures created -> {args.offline_smoke} | VP MLP diff={info['vp_mlp_invariance_max_diff']:.2e}")
    if args.prepare_worlds:
        root = args.formal_root if args.formal_root is not None else W.DEV_ROOT
        meta = save_synthetic_worlds(args.prepare_worlds, root=root, n_pairs=args.n_pairs, is_formal=(args.formal_root is not None))
        print(f"[OK] Worlds prepared -> {args.prepare_worlds} (formal={meta['is_formal']})")
    if args.fetch_real:
        fetch_real_datasets(args.fetch_real, hf_base=args.hf_base)


if __name__ == "__main__":
    main()
