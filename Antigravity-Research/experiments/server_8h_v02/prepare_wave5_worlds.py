#!/usr/bin/env python3
"""Generate formal Wave 5A zero-shortcut bijective KV retrieval worlds S_mem_bij{4,8,16}."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import secrets
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import worlds_v02 as W


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--commit-out", type=Path, required=True)
    ap.add_argument("--sealed-root-file", type=Path, required=True)
    ap.add_argument("--n-pairs", type=int, default=2)
    args = ap.parse_args()

    if args.sealed_root_file.exists():
        root = int(args.sealed_root_file.read_text(encoding="utf-8").strip())
    else:
        root = secrets.randbelow(2**31 - 1000) + 1000
        args.sealed_root_file.parent.mkdir(parents=True, exist_ok=True)
        args.sealed_root_file.write_text(str(root), encoding="utf-8")

    sha = hashlib.sha256(f"wave5_v02_formal_root:{root}".encode("utf-8")).hexdigest()
    args.commit_out.parent.mkdir(parents=True, exist_ok=True)
    args.commit_out.write_text(json.dumps({
        "protocol": "wave5_v02",
        "commitment_sha256": sha,
        "n_pairs": args.n_pairs,
        "worlds": {
            f"S_mem_bij{k}": {
                "n_kv_pairs": k,
                "n_classes": k,
                "R_query_bits": round(k * math.log2(k), 4),
                "L0_bits": round(math.log2(k), 4),
                "BoV_star_oracle_bits": round(W.bov_oracle_bits_bijective(k, noise=0.05), 6),
                "query_pos": 127,
                "n_train": 65536,
                "n_val": 512,
                "n_test": 1024,
                "noise": 0.05,
                "bijective_values": True,
            }
            for k in (4, 8, 16)
        },
    }, indent=2), encoding="utf-8")

    wdir = args.data_dir / "worlds"
    for k in (4, 8, 16):
        task = f"S_mem_bij{k}"
        for pid in range(args.n_pairs):
            out_p = wdir / task / f"pair_{pid}.npz"
            out_p.parent.mkdir(parents=True, exist_ok=True)
            if out_p.exists():
                continue
            x, ys, rids = W.pair_mem_bijective(pid, k, root=root, n_train=65536, n_val=512, n_test=1024, noise=0.05)
            np.savez_compressed(out_p, x=x, ys=ys, rule_ids=rids, n_train=65536, n_val=512, n_test=1024, n_kv_pairs=k)
            print(f"Wrote {out_p} (bij K={k}, L0=BoV*={math.log2(k):.3f}b) x={x.shape} ys={ys.shape}", flush=True)
    print(f"[WAVE5 WORLDS OK] commit_sha256={sha}")


if __name__ == "__main__":
    main()
