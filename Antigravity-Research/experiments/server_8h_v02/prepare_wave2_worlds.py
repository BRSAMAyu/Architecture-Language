#!/usr/bin/env python3
"""Generate formal Wave 2B synthetic world pairs with a fresh SHA-256 committed root."""
from __future__ import annotations

import argparse
import hashlib
import json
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

    sha = hashlib.sha256(f"wave2_v02_formal_root:{root}".encode("utf-8")).hexdigest()
    args.commit_out.write_text(json.dumps({
        "protocol": "wave2_v02",
        "commitment_sha256": sha,
        "n_pairs": args.n_pairs,
        "worlds": {
            "S_loc_v2": {"n_train": 4096, "n_val": 512, "n_test": 2048, "noise": 0.10, "L0_bits": 1.0, "floor_bits": float(W.entropy_bits(0.10))},
            "S_het_v2": {"n_train": 4096, "n_val": 512, "n_test": 2048, "noise": 0.10, "L0_bits": 1.0, "floor_bits": float(W.entropy_bits(0.10))},
            "S_mix_tau05": {"n_train": 4096, "n_val": 512, "n_test": 2048, "noise": 0.10, "L0_bits": 1.0, "floor_bits": 0.7345},
            "S_mem_v2": {"n_train": 32768, "n_val": 512, "n_test": 1024, "noise": 0.05, "L0_bits": 4.0, "floor_bits": float(W.entropy_bits(np.array([0.95] + [0.05/15.0]*15)).item())},
        },
    }, indent=2), encoding="utf-8")

    wdir = args.data_dir / "worlds"
    for pid in range(args.n_pairs):
        for task, fn, n_tr, n_va, n_te in [
            ("S_loc_v2", W.pair_loc, 4096, 512, 2048),
            ("S_het_v2", W.pair_het, 4096, 512, 2048),
            ("S_mix_tau05", W.pair_mix_tau05, 4096, 512, 2048),
            ("S_mem_v2", W.pair_mem, 32768, 512, 1024),
        ]:
            out_p = wdir / task / f"pair_{pid}.npz"
            out_p.parent.mkdir(parents=True, exist_ok=True)
            if out_p.exists():
                continue
            x, ys, rids = fn(pid, root=root, n_train=n_tr, n_val=n_va, n_test=n_te)
            np.savez_compressed(out_p, x=x, ys=ys, rule_ids=rids, n_train=n_tr, n_val=n_va, n_test=n_te)
            print(f"Wrote {out_p} x={x.shape} ys={ys.shape}", flush=True)
    print(f"[WAVE2 WORLDS OK] commit_sha256={sha}")


if __name__ == "__main__":
    main()
