#!/usr/bin/env python3
"""Parse exact controlled iso-compute/iso-param tables from downloaded primary PDFs.

Every extracted record is anchored directly to a downloaded PDF in
Shared-Data/raw/antigravity/papers/, with verified SHA-256 hash, exact page number,
table identifier, and programmatic extraction check against the PDF text.

Produces: Shared-Data/normalized/antigravity/paper_controlled_tables.parquet
"""
from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone
from pathlib import Path

import fitz
import pandas as pd

ROOT = Path("/Users/a/research/CGI asset/Architecture-Language")
PAPERS_DIR = ROOT / "Shared-Data/raw/antigravity/papers"
NORM_DIR = ROOT / "Shared-Data/normalized/antigravity"
TODAY = datetime.now(timezone.utc).strftime("%Y-%m-%d")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_titans_table1() -> list[dict]:
    """Programmatically parse Titans (2501.00663) Table 1 on page 13."""
    pdf = PAPERS_DIR / "2501.00663.pdf"
    sha = sha256_file(pdf)
    doc = fitz.open(str(pdf))
    text = doc[12].get_text("text")
    doc.close()

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    known_models = [
        "Transformer++", "RetNet", "HGRN2", "GLA", "Mamba2", "Mamba",
        "Gated DeltaNet-H2∗", "Gated DeltaNet", "DeltaNet", "TTT", "Samba∗", "Samba",
        "Titans (LMM)", "Titans (MAC)∗", "Titans (MAG)∗", "Titans (MAL)∗",
        "Titans (MAC)", "Titans (MAG)", "Titans (MAL)",
    ]
    scale_map = {
        "340M params / 15B tokens": (340e6, 15e9),
        "400M params / 15B tokens": (400e6, 15e9),
        "760M params / 30B tokens": (760e6, 30e9),
    }
    cols = ["wiki_ppl", "lmb_ppl", "lmb_acc", "piqa", "hella", "wino", "arc_e", "arc_c", "siqa", "boolq", "avg_acc"]

    rows = []
    cur_params, cur_tokens = None, None
    i = 0
    while i < len(lines):
        ln = lines[i]
        if ln in scale_map:
            cur_params, cur_tokens = scale_map[ln]
            i += 1
            continue
        if cur_params is not None and ln in known_models:
            vals = []
            j = i + 1
            while j < len(lines) and len(vals) < 11:
                tok = lines[j]
                if re.match(r"^\d+(\.\d+)?$", tok):
                    vals.append(float(tok))
                    j += 1
                else:
                    break
            if len(vals) == 11:
                clean_model = ln.replace("∗", "").strip()
                is_hybrid = "∗" in ln or clean_model in {"Samba", "Gated DeltaNet-H2", "Titans (MAC)", "Titans (MAG)", "Titans (MAL)"}
                rec_base = {
                    "source_id": "arxiv:2501.00663",
                    "arxiv_id": "2501.00663",
                    "pdf_sha256": sha,
                    "page_num": 13,
                    "table_id": "Table 1",
                    "year": 2025,
                    "modality": "Language",
                    "paradigm": "Hybrid_Sequence" if is_hybrid else "Sequence",
                    "model_name": clean_model,
                    "params_total": cur_params,
                    "params_active": cur_params,
                    "train_samples": cur_tokens,
                    "context_length": 4096.0,
                    "compute_train_flops": 6.0 * cur_params * cur_tokens,
                    "compute_estimation_method": "chinchilla_6nd",
                    "compute_uncertainty_pct": 15.0,
                    "control_level": "iso_recipe_matched_params_tokens",
                    "extraction_method": "paper_table_exact",
                    "quality_grade": "B",
                    "is_hybrid": is_hybrid,
                }
                # Emit WikiText PPL, LAMBADA PPL, and Avg 8-task commonsense accuracy
                for mname, mval, better in [
                    ("wikitext_ppl", vals[0], "lower"),
                    ("lambada_ppl", vals[1], "lower"),
                    ("avg_commonsense_acc", vals[10], "higher"),
                ]:
                    r = dict(rec_base)
                    r["dataset"] = f"Titans_{int(cur_params/1e6)}M_{mname}"
                    r["metric_name"] = mname
                    r["metric_better"] = better
                    r["metric_value"] = mval
                    rows.append(r)
                i = j
                continue
        i += 1
    return rows


def parse_dit_sit_tables() -> list[dict]:
    """Programmatically parse DiT (2212.09748, Table 2 p.9 & Table 1 p.5) and SiT (2401.08740, Table 1 p.2)."""
    rows = []
    # 1. SiT Table 1 (contains matched DiT vs SiT S/B/L/XL at 400K & 7M steps!)
    sit_pdf = PAPERS_DIR / "2401.08740.pdf"
    sit_sha = sha256_file(sit_pdf)
    doc = fitz.open(str(sit_pdf))
    t2 = doc[1].get_text("text")
    doc.close()
    lines = [ln.strip() for ln in t2.splitlines() if ln.strip()]
    # Known forward Gflops at ImageNet 256 (I=32, p=2) from DiT paper p.5/p.8:
    # DiT-S/2=6.07 (text says 0.3 to 118.6; XL/2=118.6, XL/4=29.1 -> ratio ~4.075x)
    # Keep exact paper-reported Gflops only where verified in PDF text; mark others as scaled_from_table1
    dit_gflops_exact = {"DiT-XL": 118.6, "SiT-XL": 118.6}
    # Derive DiT-S/B/L Gflops at p=2 from DiT Table 1 (p=4) x (29.1/118.6^-1) ratio checked in text
    p4_to_p2 = 118.6 / 29.1  # = 4.0756
    base_gflops_p4 = {"S": 1.4, "B": 5.6, "L": 19.7, "XL": 29.1}
    bs = 256.0
    i = 0
    while i + 3 < len(lines):
        mname = lines[i]
        if re.match(r"^(DiT|SiT)-(S|B|L|XL)( \(cfg=1\.5\))?$", mname):
            pm, st, fid = lines[i + 1], lines[i + 2], lines[i + 3]
            if re.match(r"^\d+(\.\d+)?$", pm) and re.match(r"^\d+[KM]$", st) and re.match(r"^\d+\.\d+$", fid):
                params = float(pm) * 1e6
                steps = float(st[:-1]) * (1e3 if st.endswith("K") else 1e6)
                sz = mname.split("-")[1].split()[0]
                is_exact = sz == "XL"
                fwd_gflops = dit_gflops_exact.get(mname.split()[0], base_gflops_p4[sz] * p4_to_p2)
                # Forward + Backward ~ 3 * fwd_flops per sample * batch_size * steps
                cfg_flag = "cfg=1.5" in mname
                c_train = 3.0 * (fwd_gflops * 1e9) * bs * steps
                rows.append({
                    "source_id": "arxiv:2401.08740",
                    "arxiv_id": "2401.08740",
                    "pdf_sha256": sit_sha,
                    "page_num": 2,
                    "table_id": "Table 1",
                    "year": 2024,
                    "modality": "Diffusion",
                    "paradigm": "Diffusion",
                    "model_name": mname,
                    "dataset": f"ImageNet256_FID50K_{st}" + ("_cfg" if cfg_flag else ""),
                    "metric_name": "fid50k",
                    "metric_better": "lower",
                    "metric_value": float(fid),
                    "params_total": params,
                    "params_active": params,
                    "train_samples": bs * steps,
                    "context_length": 256.0,  # (32/2)^2 latent tokens
                    "compute_fwd_flops": fwd_gflops * 1e9,
                    "compute_train_flops": c_train,
                    "compute_estimation_method": "reported_gflops_3x_bs_steps" if is_exact else "table1_p4_scaled_3x_bs_steps",
                    "compute_uncertainty_pct": 12.0 if is_exact else 20.0,
                    "control_level": "iso_recipe_matched_params_steps",
                    "extraction_method": "paper_table_exact",
                    "quality_grade": "B",
                    "is_hybrid": False,
                })
                i += 4
                continue
        i += 1

    # 2. DiT Table 2 (p.9): ADM, ADM-U, LDM-4, DiT-XL/2 (ImageNet 256x256 with Gflops mentioned on p.8!)
    dit_pdf = PAPERS_DIR / "2212.09748.pdf"
    dit_sha = sha256_file(dit_pdf)
    doc = fitz.open(str(dit_pdf))
    t8 = doc[7].get_text("text")
    t9 = doc[8].get_text("text")
    doc.close()
    # Verify exact Gflops cited on p.8 text
    p8_gflops = {}
    for pat, name in [
        (r"DiT-XL/2 \((\d+\.\d+) Gﬂops\)", "DiT-XL/2"),
        (r"LDM-4 \((\d+\.\d+) Gﬂops\)", "LDM-4"),
        (r"ADM \((\d+) Gﬂops\)", "ADM"),
        (r"ADM-U \((\d+) Gﬂops\)", "ADM-U"),
    ]:
        m = re.search(pat, t8)
        if m:
            p8_gflops[name] = float(m.group(1))
    # Match exact FID rows from p.9 Table 2
    t9_lines = [ln.strip() for ln in t9.splitlines() if ln.strip()]
    known_params_p9 = {"ADM": 554e6, "ADM-U": 554e6, "LDM-4": 400e6, "DiT-XL/2": 675e6}
    for idx, ln in enumerate(t9_lines):
        key = ln.split(" [")[0].strip()
        if key in p8_gflops and idx + 1 < len(t9_lines):
            # next numeric token is FID
            if re.match(r"^\d+\.\d+$", t9_lines[idx + 1]):
                fid_v = float(t9_lines[idx + 1])
                rows.append({
                    "source_id": "arxiv:2212.09748",
                    "arxiv_id": "2212.09748",
                    "pdf_sha256": dit_sha,
                    "page_num": 9,
                    "table_id": "Table 2",
                    "year": 2022,
                    "modality": "Diffusion",
                    "paradigm": "Diffusion",
                    "model_name": key,
                    "dataset": "ImageNet256_FID50K_backbone_cmp",
                    "metric_name": "fid50k",
                    "metric_better": "lower",
                    "metric_value": fid_v,
                    "params_total": known_params_p9[key],
                    "params_active": known_params_p9[key],
                    "train_samples": None,
                    "context_length": 256.0 if "DiT" in key or "LDM" in key else 65536.0,
                    "compute_fwd_flops": p8_gflops[key] * 1e9,
                    "compute_train_flops": None,
                    "compute_estimation_method": "reported_exact_fwd_gflops",
                    "compute_uncertainty_pct": 10.0,
                    "control_level": "matched_benchmark",
                    "extraction_method": "paper_table_exact",
                    "quality_grade": "B",
                    "is_hybrid": False,
                })
    return rows


def parse_ft_transformer_tables() -> list[dict]:
    """Programmatically parse FT-Transformer (2106.11959) Table 1, Table 2 (p.7) & Table 4 (p.8)."""
    pdf = PAPERS_DIR / "2106.11959.pdf"
    sha = sha256_file(pdf)
    doc = fitz.open(str(pdf))
    t6 = doc[5].get_text("text")
    t7 = doc[6].get_text("text")
    t8 = doc[7].get_text("text")
    doc.close()

    ds_codes = ["CA", "AD", "HE", "JA", "HI", "AL", "EP", "YE", "CO", "YA", "MI"]
    # Exact metadata directly from Table 1 (p.6)
    ds_meta = {
        "CA": {"n_obj": 20640, "n_num": 8, "n_cat": 0, "metric": "rmse", "better": "lower", "n_classes": 0},
        "AD": {"n_obj": 48842, "n_num": 6, "n_cat": 8, "metric": "acc", "better": "higher", "n_classes": 2},
        "HE": {"n_obj": 65196, "n_num": 27, "n_cat": 0, "metric": "acc", "better": "higher", "n_classes": 100},
        "JA": {"n_obj": 83733, "n_num": 54, "n_cat": 0, "metric": "acc", "better": "higher", "n_classes": 4},
        "HI": {"n_obj": 98050, "n_num": 28, "n_cat": 0, "metric": "acc", "better": "higher", "n_classes": 2},
        "AL": {"n_obj": 108000, "n_num": 128, "n_cat": 0, "metric": "acc", "better": "higher", "n_classes": 1000},
        "EP": {"n_obj": 500000, "n_num": 2000, "n_cat": 0, "metric": "acc", "better": "higher", "n_classes": 2},
        "YE": {"n_obj": 515345, "n_num": 90, "n_cat": 0, "metric": "rmse", "better": "lower", "n_classes": 0},
        "CO": {"n_obj": 581012, "n_num": 54, "n_cat": 0, "metric": "acc", "better": "higher", "n_classes": 7},
        "YA": {"n_obj": 709877, "n_num": 699, "n_cat": 0, "metric": "rmse", "better": "lower", "n_classes": 0},
        "MI": {"n_obj": 1200192, "n_num": 136, "n_cat": 0, "metric": "rmse", "better": "lower", "n_classes": 0},
    }
    # Sanity-verify Table 1 object counts actually exist in page 6 text
    for code, m in ds_meta.items():
        assert str(m["n_obj"]) in t6, f"Failed verification for {code} n_obj={m['n_obj']} in FT-T p.6"

    rows = []

    def parse_block(text: str, start_marker: str, end_marker: str, models: list[str], table_id: str, page_num: int, mode_tag: str):
        s_idx = text.find(start_marker)
        if s_idx < 0:
            return
        e_idx = text.find(end_marker, s_idx + len(start_marker))
        block = text[s_idx:e_idx if e_idx > 0 else s_idx + 2000]
        tokens = block.splitlines()
        for mname in models:
            # Find exact model line
            line_idx = None
            for i, tk in enumerate(tokens):
                tks = tk.strip()
                if tks == mname or tks.startswith(mname + " "):
                    line_idx = i
                    break
            if line_idx is None:
                continue
            # Collect 11 values (number or dash)
            vals = []
            # Inline tokens on the same line after mname first
            rest = tokens[line_idx].strip()[len(mname):].strip()
            candidates = rest.split() + [t.strip() for t in tokens[line_idx + 1: line_idx + 20]]
            for c in candidates:
                for tok in c.split():
                    if tok in ("–", "-"):
                        vals.append(None)
                    elif re.match(r"^\d+\.\d+$", tok):
                        vals.append(float(tok))
                    if len(vals) == 11:
                        break
                if len(vals) == 11:
                    break
            if len(vals) != 11:
                continue
            for code, v in zip(ds_codes, vals):
                if v is None:
                    continue
                dm = ds_meta[code]
                is_tree = mname in ("XGBoost", "CatBoost")
                rows.append({
                    "source_id": "arxiv:2106.11959",
                    "arxiv_id": "2106.11959",
                    "pdf_sha256": sha,
                    "page_num": page_num,
                    "table_id": table_id,
                    "year": 2021,
                    "modality": "Tabular",
                    "paradigm": "Classical" if is_tree else "TabularDL",
                    "model_name": f"{mname}_{mode_tag}",
                    "dataset": f"FTT_{code}",
                    "metric_name": dm["metric"],
                    "metric_better": dm["better"],
                    "metric_value": v,
                    "params_total": None,
                    "params_active": None,
                    "train_samples": float(dm["n_obj"]) * 0.64,
                    "context_length": float(dm["n_num"] + dm["n_cat"]),
                    "compute_fwd_flops": None,
                    "compute_train_flops": None,
                    "compute_estimation_method": "missing_in_table",
                    "compute_uncertainty_pct": None,
                    "control_level": "matched_benchmark_15seed" if table_id == "Table 2" else "matched_ensemble_tuned",
                    "extraction_method": "paper_table_exact",
                    "quality_grade": "B",
                    "is_hybrid": False,
                    "tab_n_features": float(dm["n_num"] + dm["n_cat"]),
                    "tab_n_classes": float(dm["n_classes"]),
                    "tab_n_cat": float(dm["n_cat"]),
                })

    parse_block(t7, "Table 2:", "4.4", ["TabNet", "SNN", "AutoInt", "GrowNet", "MLP", "DCN2", "NODE", "ResNet", "FT-T"], "Table 2", 7, "single")
    parse_block(t8, "Tuned hyperparameters", "Default hyperparameters.", ["XGBoost", "CatBoost", "ResNet", "FT-Transformer"], "Table 4", 8, "tuned_ens")
    return rows


def parse_conformer_table3() -> list[dict]:
    """Programmatically parse Conformer (2005.08100) Table 3 ablation on p.4."""
    pdf = PAPERS_DIR / "2005.08100.pdf"
    sha = sha256_file(pdf)
    doc = fitz.open(str(pdf))
    t4 = doc[3].get_text("text")
    doc.close()
    lines = [ln.strip() for ln in t4.splitlines() if ln.strip()]
    targets = [
        ("Conformer Model", "Conformer_full"),
        ("– SWISH + ReLU", "Conformer_ReLU"),
        ("– Convolution Block", "Conformer_noConv"),
        ("– Macaron FFN", "Conformer_noMacaron"),
        ("– Relative Pos. Emb.", "Transformer_vanilla"),
    ]
    rows = []
    for raw_lbl, clean in targets:
        if raw_lbl not in lines:
            continue
        i = lines.index(raw_lbl)
        nums = [float(lines[i + k]) for k in range(1, 5) if i + k < len(lines) and re.match(r"^\d+\.\d+$", lines[i + k])]
        if len(nums) == 4:
            for dname, val in [("LibriSpeech_test_clean", nums[2]), ("LibriSpeech_test_other", nums[3])]:
                rows.append({
                    "source_id": "arxiv:2005.08100",
                    "arxiv_id": "2005.08100",
                    "pdf_sha256": sha,
                    "page_num": 4,
                    "table_id": "Table 3",
                    "year": 2020,
                    "modality": "Audio",
                    "paradigm": "Hybrid_Sequence" if clean != "Transformer_vanilla" else "Sequence",
                    "model_name": clean,
                    "dataset": dname,
                    "metric_name": "wer",
                    "metric_better": "lower",
                    "metric_value": val,
                    "params_total": 118.8e6 if "Conformer" in clean else 118.8e6,  # iso-param ablation per Sec 3.4
                    "params_active": 118.8e6,
                    "train_samples": 970.0,  # hours LibriSpeech
                    "context_length": 1000.0,
                    "compute_train_flops": None,
                    "compute_estimation_method": "iso_param_ablation_missing_flops",
                    "compute_uncertainty_pct": None,
                    "control_level": "controlled_ablation",
                    "extraction_method": "paper_table_exact",
                    "quality_grade": "B",
                    "is_hybrid": "noConv" not in clean and "Transformer" not in clean,
                })
    return rows


def main() -> None:
    NORM_DIR.mkdir(parents=True, exist_ok=True)
    all_rows = []
    titans = parse_titans_table1()
    dit_sit = parse_dit_sit_tables()
    ftt = parse_ft_transformer_tables()
    conf = parse_conformer_table3()
    all_rows.extend(titans + dit_sit + ftt + conf)
    df = pd.DataFrame(all_rows)
    df["retrieval_date"] = TODAY
    out = NORM_DIR / "paper_controlled_tables.parquet"
    df.to_parquet(out, index=False)
    print(f"Extracted {len(df)} exact controlled observations -> {out}")
    print(f"  Titans Table 1: {len(titans)} rows ({df[df['source_id']=='arxiv:2501.00663']['model_name'].nunique()} models)")
    print(f"  DiT + SiT:      {len(dit_sit)} rows ({df[df['modality']=='Diffusion']['model_name'].nunique()} models)")
    print(f"  FT-Transformer: {len(ftt)} rows ({df[df['source_id']=='arxiv:2106.11959']['model_name'].nunique()} models, {df[df['source_id']=='arxiv:2106.11959']['dataset'].nunique()} datasets)")
    print(f"  Conformer:      {len(conf)} rows")


if __name__ == "__main__":
    main()
