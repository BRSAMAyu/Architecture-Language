#!/usr/bin/env python3
"""Generate formal Wave 6 compositional parity world (S_hier_d3) & verify zero-shortcut + Bayes oracle."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import worlds_v02 as W

FORMAL_ROOT_W6 = 74206


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _max_lower_order_corr(x_tr: np.ndarray, y_tr: np.ndarray) -> dict[str, float]:
    """Verify exact near-zero 1st- and 2nd-order mutual correlation against y in {-1, +1}."""
    yv = (y_tr.astype(np.float64) * 2.0 - 1.0)
    xf = x_tr.astype(np.float64)
    c1 = np.abs(xf.T @ yv) / float(len(yv))
    # Sample/check all 64*63/2 = 2016 pairs
    max_c2 = 0.0
    n_pairs = 0
    for i in range(64):
        xi = xf[:, i]
        if i + 1 < 64:
            prods = xf[:, i + 1 :] * xi[:, None]
            c2 = np.abs(prods.T @ yv) / float(len(yv))
            max_c2 = max(max_c2, float(c2.max()))
            n_pairs += c2.size
    return {"max_abs_c1": round(float(c1.max()), 5), "max_abs_c2": round(float(max_c2), 5), "n_pairs_checked": n_pairs}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--n-pairs", type=int, default=2)
    args = ap.parse_args()

    out_dir = args.data_dir / "worlds" / "S_hier_d3"
    out_dir.mkdir(parents=True, exist_ok=True)
    commit = W.commit_formal_root(FORMAL_ROOT_W6, out_path=args.data_dir / "worlds" / "wave6_root_commitment.json")
    manifest: dict[str, object] = {
        "world": "S_hier_d3",
        "formal_root_commitment": commit["commitment_sha256"],
        "bayes_floor_bits": round(float(W.entropy_bits(0.05)), 6),
        "n_pairs": args.n_pairs,
        "files": [],
    }
    tuples = W._sample_hier_d3_tuples(root=FORMAL_ROOT_W6)
    min_l1 = 999
    for i0, i1, i2 in tuples:
        for a, b in ((i0, i1), (i0, i2), (i1, i2)):
            min_l1 = min(min_l1, abs(int(a) // 8 - int(b) // 8) + abs(int(a) % 8 - int(b) % 8))
    manifest["min_pairwise_l1"] = int(min_l1)
    assert min_l1 >= 3

    for pid in range(args.n_pairs):
        x, ys, rids = W.pair_hier_d3(pid, root=FORMAL_ROOT_W6, n_train=8192, n_val=512, n_test=2048, noise=0.05)
        n_tr, n_va, n_te = 8192, 512, 2048
        corr_w0 = _max_lower_order_corr(x[:n_tr], ys[0, :n_tr])
        corr_w1 = _max_lower_order_corr(x[:n_tr], ys[1, :n_tr])
        p8 = float(W.entropy_bits(W.oracle_hier_d3(x[:8], ys[0, :8], x[n_tr + n_va :], noise=0.05, root=FORMAL_ROOT_W6)).mean())
        p32 = float(W.entropy_bits(W.oracle_hier_d3(x[:32], ys[0, :32], x[n_tr + n_va :], noise=0.05, root=FORMAL_ROOT_W6)).mean())
        p256 = float(W.entropy_bits(W.oracle_hier_d3(x[:256], ys[0, :256], x[n_tr + n_va :], noise=0.05, root=FORMAL_ROOT_W6)).mean())
        assert p8 > p32 >= p256, f"Oracle non-monotonic: {p8}, {p32}, {p256}"
        assert corr_w0["max_abs_c1"] < 0.050 and corr_w0["max_abs_c2"] < 0.055, f"Shortcut leak w0: {corr_w0}"
        assert corr_w1["max_abs_c1"] < 0.050 and corr_w1["max_abs_c2"] < 0.055, f"Shortcut leak w1: {corr_w1}"

        fp = out_dir / f"pair_{pid}.npz"
        np.savez_compressed(fp, x=x, ys=ys, rule_ids=rids, n_train=n_tr, n_val=n_va, n_test=n_te, noise=0.05, tuples=tuples)
        manifest["files"].append({
            "path": str(fp.relative_to(args.data_dir)),
            "sha256": _sha256_file(fp),
            "corr_w0": corr_w0,
            "corr_w1": corr_w1,
            "oracle_bits_n8_n32_n256": [round(p8, 4), round(p32, 4), round(p256, 4)],
        })
        print(f"[S_hier_d3 pair_{pid}] min_l1={min_l1} corr_w0={corr_w0} oracle=[{p8:.4f}, {p32:.4f}, {p256:.4f}] -> {fp}")

    mp = out_dir / "manifest.json"
    mp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[DONE] Wrote {mp}")


if __name__ == "__main__":
    main()
