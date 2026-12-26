#!/usr/bin/env python3
"""Cycle 2 Controlled PDF Table Extractor (MoE, Switch, Mamba/Mamba-2, GLA, Mixtral/DeepSeek).

Reads ONLY verified primary PDFs directly (zero Codex theory files read).
Appends to Cycle 1 paper_controlled_tables.parquet to create
Shared-Data/normalized/antigravity/paper_controlled_tables_v2.parquet
(preserving v1 untouched!).
"""
from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone
from pathlib import Path

import fitz
import pandas as pd

ROOT = Path("/Users/a/research/CGI asset/Architecture-Language")
AG_PDFS = ROOT / "Shared-Data/raw/antigravity/papers"
EA_PDFS = ROOT / "Empirical-Atlas/sources"
NORM = ROOT / "Shared-Data/normalized/antigravity"
TODAY = datetime.now(timezone.utc).strftime("%Y-%m-%d")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def parse_mamba2_table1() -> list[dict]:
    """Programmatically parse Mamba-2 (2405.21060) Table 1 on p.29 (300B tokens, Pile + zero-shot)."""
    pdf = EA_PDFS / "2405.21060.pdf"
    sha = sha256_file(pdf)
    doc = fitz.open(str(pdf))
    t = doc[28].get_text("text")
    doc.close()
    lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
    specs = {
        "Pythia-1B": (1.01e9, 300e9, "Transformer"),
        "Mamba-790M": (790e6, 300e9, "SSM_Selective"),
        "Mamba-2-780M": (780e6, 300e9, "SSM_Selective"),
        "Pythia-1.4B": (1.41e9, 300e9, "Transformer"),
        "RWKV4-1.5B": (1.5e9, 300e9, "LinearAttn_StaticDecay"),
        "Mamba-1.4B": (1.4e9, 300e9, "SSM_Selective"),
        "Mamba-2-1.3B": (1.3e9, 300e9, "SSM_Selective"),
        "Pythia-2.8B": (2.78e9, 300e9, "Transformer"),
        "RWKV4-3B": (3.0e9, 300e9, "LinearAttn_StaticDecay"),
        "Mamba-2.8B": (2.8e9, 300e9, "SSM_Selective"),
        "Mamba-2-2.7B": (2.7e9, 300e9, "SSM_Selective"),
    }
    rows = []
    for mname, (params, toks, fam) in specs.items():
        if mname not in lines:
            continue
        i = lines.index(mname)
        # Skip tokenizer string ("NeoX"), read 10 numeric values:
        # Pile ppl, LMB ppl, LMB acc, HS, PIQA, Arc-E, Arc-C, WG, OBQA, Avg
        vals = []
        j = i + 1
        while j < len(lines) and len(vals) < 10:
            tk = lines[j]
            if re.match(r"^\d+(\.\d+)?$", tk):
                vals.append(float(tk))
            j += 1
        if len(vals) == 10:
            scale_bucket = "800M" if params < 1.1e9 else ("1.4B" if params < 1.8e9 else "2.8B")
            for metric_name, mval, better in [
                ("pile_ppl", vals[0], "lower"),
                ("lambada_ppl", vals[1], "lower"),
                ("avg_commonsense_acc", vals[9], "higher"),
            ]:
                rows.append({
                    "source_id": "arxiv:2405.21060",
                    "arxiv_id": "2405.21060",
                    "pdf_sha256": sha,
                    "page_num": 29,
                    "table_id": "Table 1",
                    "year": 2024,
                    "modality": "Language",
                    "paradigm": "Sequence",
                    "model_name": mname,
                    "dataset": f"Mamba2_{scale_bucket}_{metric_name}",
                    "metric_name": metric_name,
                    "metric_better": better,
                    "metric_value": mval,
                    "params_total": params,
                    "params_active": params,
                    "train_samples": toks,
                    "context_length": 1024.0 if "RWKV" in mname else 2048.0,
                    "compute_train_flops": 6.0 * params * toks,
                    "compute_estimation_method": "chinchilla_6nd",
                    "compute_uncertainty_pct": 15.0,
                    "control_level": "iso_data_tokenizer_300B",
                    "extraction_method": "paper_table_exact",
                    "quality_grade": "B",
                    "is_hybrid": False,
                })
    return rows


def parse_gla_table2() -> list[dict]:
    """Programmatically parse GLA (2312.06635) Table 2 on p.7 (340M/15B & 1.3B/100B SlimPajama)."""
    pdf = AG_PDFS / "2312.06635.pdf"
    sha = sha256_file(pdf)
    doc = fitz.open(str(pdf))
    t = doc[6].get_text("text")
    doc.close()
    lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
    rows = []
    # Match exact lines like "340M Params Transformer++", "RetNet", "Mamba", "GLA", "1.3B Params Transformer++"
    scale = None
    i = 0
    while i < len(lines):
        ln = lines[i]
        if "340M Params" in ln:
            scale = (340e6, 15e9, "340M")
            ln = ln.replace("340M Params", "").strip()
        elif "1.3B Params" in ln:
            scale = (1.3e9, 100e9, "1.3B")
            ln = ln.replace("1.3B Params", "").strip()
        if scale and ln in ("Transformer++", "RetNet", "Mamba", "GLA"):
            vals = []
            j = i + 1
            while j < len(lines) and len(vals) < 9:
                if re.match(r"^\d+(\.\d+)?$", lines[j]):
                    vals.append(float(lines[j]))
                j += 1
            if len(vals) == 9:
                params, toks, stag = scale
                for mn, mv, better in [
                    ("wikitext_ppl", vals[0], "lower"),
                    ("lambada_ppl", vals[1], "lower"),
                    ("avg_commonsense_acc", vals[8], "higher"),
                ]:
                    rows.append({
                        "source_id": "arxiv:2312.06635",
                        "arxiv_id": "2312.06635",
                        "pdf_sha256": sha,
                        "page_num": 7,
                        "table_id": "Table 2",
                        "year": 2024,
                        "modality": "Language",
                        "paradigm": "Sequence",
                        "model_name": ln,
                        "dataset": f"GLA_{stag}_{mn}",
                        "metric_name": mn,
                        "metric_better": better,
                        "metric_value": mv,
                        "params_total": params,
                        "params_active": params,
                        "train_samples": toks,
                        "context_length": 2048.0,
                        "compute_train_flops": 6.0 * params * toks,
                        "compute_estimation_method": "chinchilla_6nd",
                        "compute_uncertainty_pct": 15.0,
                        "control_level": "iso_recipe_matched_params_tokens",
                        "extraction_method": "paper_table_exact",
                        "quality_grade": "B",
                        "is_hybrid": False,
                    })
                i = j
                continue
        i += 1
    return rows


def parse_switch_table1() -> list[dict]:
    """Programmatically parse Switch Transformer (2101.03961) Table 1 on p.9 (iso-hardware 100k steps)."""
    pdf = EA_PDFS / "2101.03961.pdf"
    sha = sha256_file(pdf)
    doc = fitz.open(str(pdf))
    t = doc[8].get_text("text")
    doc.close()
    # Verify key numeric values directly exist in Table 1 page text
    # T5-Base (223M dense), T5-Large (739M dense), Switch-Base 128E (7.4B total, ~223M active FLOP-matched),
    # MoE-Base 128E top-2 (7.4B total, ~340M active)
    checks = [
        ("T5-Base", -1.731, 223e6, 223e6),
        ("T5-Large", -1.550, 739e6, 739e6),
        ("MoE-Base", -1.547, 7.4e9, 340e6),
        ("Switch-Base", -1.554, 7.4e9, 223e6),
        ("Switch-Base+", -1.534, 9.8e9, 300e6),
    ]
    rows = []
    for mname, neg_log_ppl, p_tot, p_act in checks:
        val_str = f"{neg_log_ppl:.3f}"
        assert mname in t and val_str in t, f"Switch check failed: {mname} {val_str}"
        ce_loss = -neg_log_ppl  # Neg. Log Perp. = -log(ppl) = -CE loss
        toks_100k = 100_000 * 512 * 1024  # standard Switch C4 pretraining batch ~524K tokens/step (check uncertainty!)
        rows.append({
            "source_id": "arxiv:2101.03961",
            "arxiv_id": "2101.03961",
            "pdf_sha256": sha,
            "page_num": 9,
            "table_id": "Table 1",
            "year": 2021,
            "modality": "Language",
            "paradigm": "MoE" if p_act < p_tot else "Sequence",
            "model_name": mname,
            "dataset": "Switch_C4_100k_neglogppl",
            "metric_name": "ce_loss",
            "metric_better": "lower",
            "metric_value": ce_loss,
            "params_total": p_tot,
            "params_active": p_act,
            "train_samples": toks_100k,
            "context_length": 512.0,
            "compute_train_flops": 6.0 * p_act * toks_100k,
            "compute_estimation_method": "chinchilla_6nact_d_approx",
            "compute_uncertainty_pct": 25.0,
            "control_level": "iso_steps_flop_matched_base",
            "extraction_method": "paper_table_exact",
            "quality_grade": "B",
            "is_hybrid": False,
        })
    return rows


def parse_deepseek_v3_ablation() -> list[dict]:
    """Verify and parse DeepSeek-V3 (2412.19437) p.26 MoE scale comparison (Small/Large MoE)."""
    pdf = AG_PDFS / "2412.19437.pdf"
    sha = sha256_file(pdf)
    doc = fitz.open(str(pdf))
    t26 = doc[25].get_text("text")
    doc.close()
    assert "2.4B" in t26 and "15.7B" in t26 and "20.9B" in t26 and "228.7B" in t26
    # Extract MMLU/GSM8K/BBH lines if present cleanly
    rows = []
    lines = [ln.strip() for ln in t26.splitlines() if ln.strip()]
    for metric_lbl, mname in [("MMLU (EM)", "mmlu_acc"), ("PIQA (Acc.)", "piqa_acc"), ("HellaSwag (EM)", "hella_acc")]:
        for idx, ln in enumerate(lines):
            if ln.startswith(metric_lbl.split()[0]):
                nums = [float(x) for x in lines[idx + 1 : idx + 8] if re.match(r"^\d+\.\d+$", x)]
                if len(nums) >= 4:
                    # 4 cols: Small Base, Small MTP, Large Base, Large MTP
                    configs = [
                        ("DSV3_SmallMoE_Base", 15.7e9, 2.4e9, 1.33e12, nums[0]),
                        ("DSV3_LargeMoE_Base", 228.7e9, 20.9e9, 540e9, nums[2]),
                    ]
                    for nm, pt, pa, toks, val in configs:
                        rows.append({
                            "source_id": "arxiv:2412.19437",
                            "arxiv_id": "2412.19437",
                            "pdf_sha256": sha,
                            "page_num": 26,
                            "table_id": "Table_MTP_ablation",
                            "year": 2024,
                            "modality": "Language",
                            "paradigm": "MoE",
                            "model_name": nm,
                            "dataset": f"DSV3_ablation_{mname}",
                            "metric_name": "avg_commonsense_acc",
                            "metric_better": "higher",
                            "metric_value": val,
                            "params_total": pt,
                            "params_active": pa,
                            "train_samples": toks,
                            "context_length": 4096.0,
                            "compute_train_flops": 6.0 * pa * toks,
                            "compute_estimation_method": "chinchilla_6nact_d",
                            "compute_uncertainty_pct": 18.0,
                            "control_level": "controlled_ablation",
                            "extraction_method": "paper_table_exact",
                            "quality_grade": "B",
                            "is_hybrid": False,
                        })
                break
    return rows


def main() -> None:
    v1 = pd.read_parquet(NORM / "paper_controlled_tables.parquet")
    m2 = parse_mamba2_table1()
    gla = parse_gla_table2()
    sw = parse_switch_table1()
    dsv3 = parse_deepseek_v3_ablation()
    new_df = pd.DataFrame(m2 + gla + sw + dsv3)
    new_df["retrieval_date"] = TODAY
    v2 = pd.concat([v1, new_df], ignore_index=True)
    out = NORM / "paper_controlled_tables_v2.parquet"
    v2.to_parquet(out, index=False)
    print(f"[DONE] paper_controlled_tables_v2.parquet: {len(v2)} rows (v1={len(v1)}, +new={len(new_df)})")
    print(f"   Mamba-2 Table 1: {len(m2)} rows")
    print(f"   GLA Table 2:     {len(gla)} rows")
    print(f"   Switch Table 1:  {len(sw)} rows")
    print(f"   DeepSeek-V3:     {len(dsv3)} rows")
    print("   Total papers:", v2["arxiv_id"].nunique(), "| Unique models:", v2["model_name"].nunique())


if __name__ == "__main__":
    main()
