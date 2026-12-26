#!/usr/bin/env python3
"""Lightweight 15s hardware telemetry daemon for SeetaCloud 2x RTX 4090."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path


def sample(disk_path: Path) -> dict:
    ts = time.time()
    gpus = []
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        )
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 7:
                gpus.append({
                    "idx": int(parts[0]),
                    "uuid": parts[1],
                    "util_pct": float(parts[2]),
                    "mem_used_mb": float(parts[3]),
                    "mem_total_mb": float(parts[4]),
                    "power_w": float(parts[5]),
                    "temp_c": float(parts[6]),
                })
    except Exception as exc:
        gpus = [{"error": str(exc)}]
    du = shutil.disk_usage(disk_path)
    load1, load5, load15 = os.getloadavg()
    return {
        "ts": ts,
        "gpus": gpus,
        "disk_free_gb": round(du.free / (1024**3), 2),
        "disk_used_gb": round(du.used / (1024**3), 2),
        "load_avg": [round(load1, 2), round(load5, 2), round(load15, 2)],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--disk", type=Path, default=Path("/root/autodl-tmp"))
    ap.add_argument("--interval", type=float, default=15.0)
    ap.add_argument("--max-hours", type=float, default=8.5)
    args = ap.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    end_t = time.time() + args.max_hours * 3600.0
    while time.time() < end_t:
        rec = sample(args.disk)
        with args.out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
