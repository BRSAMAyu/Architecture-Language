#!/usr/bin/env python3
"""Zero-dependency CLI to search & compare architectures in how-architectures-scale.

Usage:
  python3 tools/query_arch.py "GDN-MoE"
  python3 tools/query_arch.py "ResNet"
  python3 tools/query_arch.py --compare "GDN-MoE-Hybrid" "Modern-MoE" "GDN-SD"
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

DATA_PATH = Path(__file__).resolve().parent.parent / "docs" / "data" / "explorer_data.json"


def _fmt(v, unit: str = "") -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.4f}{unit}"
    return f"{v}{unit}"


def _print_controlled(r: dict) -> None:
    print(f"  [ID {r['model_id']:02d}] {r['model']}  (family={r['family'] or '—'}, axes={_fmt(r['n_axes'])})")
    print(f"    LM:   W512={_fmt(r['w512_bits'])} | W2048={_fmt(r['w2048_bits'])} | Med(2e15)={_fmt(r['med_2e15_bits'])} | Large(2e15)={_fmt(r['large_2e15_bits'])} bit/B")
    print(f"    Rep:  Tax 2×={_fmt(r['rep_tax_2x_bits'])} | Tax 8×={_fmt(r['rep_tax_8x_bits'])} bit/B")
    print(f"    Vis:  V={_fmt(r['v_err'])} | VP={_fmt(r['vp_err'])} | Δ(VP−V)={_fmt(r['vp_minus_v'])}")
    print(f"    CF:   S_mem_bij={_fmt(r['bij_pass'])} | S_hier_d3 err={_fmt(r['hier_d3_best_err'])} (sens={_fmt(r['hier_d3_cf_sens'])}, minAct={_fmt(r['hier_d3_min_act_bits'], 'b')})")
    if r.get("phi_op_depth_causal") is not None:
        print(f"    Graph: op_depth={_fmt(r['phi_op_depth_causal'])} | dilution={_fmt(r['phi_res_dilution'])} | shift_eq={_fmt(r['phi_shift_equivariance'])} | horizon={_fmt(r['phi_grad_horizon'])} | key_cpl={_fmt(r['phi_key_coupling_mag'])}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Search & compare architectures in how-architectures-scale.")
    ap.add_argument("query", nargs="?", help="Search substring (model, family, mechanism, domain)")
    ap.add_argument("--compare", nargs="+", metavar="MODEL", help="Side-by-side comparison of controlled 4090 models")
    ap.add_argument("--limit", type=int, default=8, help="Max historical model matches to show")
    args = ap.parse_args()

    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))

    if args.compare:
        chosen = []
        for q in args.compare:
            ql = q.lower()
            hit = next((r for r in data["controlled_4090_models"] if r["model"].lower() == ql), None)
            if hit is None:
                hit = next((r for r in data["controlled_4090_models"] if ql in r["model"].lower()), None)
            if hit:
                chosen.append(hit)
            else:
                print(f"[WARN] Controlled model not found: {q}")
        if not chosen:
            sys.exit(1)
        fields = [
            ("W512 bit/B", "w512_bits"),
            ("W2048 bit/B", "w2048_bits"),
            ("Med 2e15 bit/B", "med_2e15_bits"),
            ("Large 2e15 bit/B", "large_2e15_bits"),
            ("8x Rep Tax", "rep_tax_8x_bits"),
            ("V err", "v_err"),
            ("VP err", "vp_err"),
            ("S_mem_bij pass", "bij_pass"),
            ("S_hier_d3 err", "hier_d3_best_err"),
            ("S_hier_d3 sens", "hier_d3_cf_sens"),
            ("phi_grad_horizon", "phi_grad_horizon"),
            ("phi_key_coupling", "phi_key_coupling_mag"),
            ("phi_shift_equiv", "phi_shift_equivariance"),
            ("phi_res_dilution", "phi_res_dilution"),
        ]
        hdr = f"{'Metric':20s}" + "".join(f" | {c['model']:>18s}" for c in chosen)
        print(hdr)
        print("-" * len(hdr))
        for lbl, k in fields:
            print(f"{lbl:20s}" + "".join(f" | {_fmt(c.get(k)):>18s}" for c in chosen))
        return

    if not args.query:
        st = data["pipeline_stats"]
        print(f"how-architectures-scale Explorer ({st['updated']})")
        print(f"  Historical: {st['historical_obs']:,} obs | {st['historical_models']:,} models | {st['historical_families']} families ({st['year_span']})")
        print(f"  Controlled: {st['gpu_runs_dedup']:,} GPU runs | {st['cpu_mechanism_runs']:,} CPU runs | {st['zero_lookup_topologies']} zero-lookup topologies")
        print(f"  Frontier:   {st['frontier_mechanisms']} mechanisms (2017–2026) | NB101: {st['nb101_records']:,} records")
        return

    ql = args.query.lower()
    ctrl = [r for r in data["controlled_4090_models"] if ql in r["model"].lower() or ql in r["family"].lower()]
    fams = [r for r in data["historical_families"] if ql in r["family"].lower() or ql in r["paradigm"].lower() or ql in r["domains"].lower()]
    front = [r for r in data["frontier_mechanisms"] if ql in str(r["name"]).lower() or ql in str(r["key_mechanism_verified"]).lower()]
    hist = [r for r in data["historical_models"] if ql in r["m"].lower() or ql in r["f"].lower()]

    print(f"=== Query: '{args.query}' ===")
    if ctrl:
        print(f"\n[Controlled 4090 Models: {len(ctrl)}]")
        for r in ctrl[:args.limit]:
            _print_controlled(r)
    if front:
        print(f"\n[Frontier Mechanisms 2017–2026: {len(front)}]")
        for r in front[:args.limit]:
            print(f"  - {r['name']} ({r['year']}, {r['source_ref']}): {r['key_mechanism_verified']}")
            print(f"    Limit/Cost: {r['failure_boundary_or_cost']}")
    if fams:
        print(f"\n[Historical Families 1950–2026: {len(fams)}]")
        for r in fams[:args.limit]:
            print(f"  - {r['family']} ({r['year_min']}–{r['year_max']}): n_obs={r['n_obs']}, models={r['n_models']}, domains=[{r['domains']}], A/B/C/D={r['grade_A']}/{r['grade_B']}/{r['grade_C']}/{r['grade_D']}")
    if hist:
        print(f"\n[Historical Model Entries: {len(hist)}]")
        for r in hist[:args.limit]:
            print(f"  - {r['m']} [{r['f']} | {r['d']} | {r['y'] or '—'} | Grade {r['g']} | n={r['n']} | bm={r['b']}]")
    if not (ctrl or front or fams or hist):
        print("  No matching entries found.")


if __name__ == "__main__":
    main()
