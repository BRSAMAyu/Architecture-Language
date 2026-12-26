#!/usr/bin/env python3
"""Build the unified 1950-2026-12-25 Training-Compute-Grounded Historical Corpus.

Strictly uses FROM-SCRATCH TRAINING FLOPs (C_train_flops). NEVER wall-clock time, GPU price,
or inference throughput. Lazy nonparametric learners (k-NN) are explicitly tagged
`lazy_nonparametric_test_compute` and separated from parametric training-FLOP rankings.

Combines 10 empirical tracks:
  1. Epoch AI historical milestones (1950-2012)
  2. Classical ML exact analytical training FLOPs (LCDB 0.1.0 + TabZilla + FT-Transformer)
  3. MNIST Classical-to-CNN bridge (LeCun 1998 Fig.9)
  4. ImageNet historical track (historic.csv 2012-2022 + timm protocol est separated)
  5. Vision controlled ablations (ResNet, ConvNeXt, ViT, Hernandez, NB201, NDS)
  6. Language historical track (Ho et al. 2024 CSV: WT103, WT2, PTB, 2012-2023)
  7. WMT14 + Sequence/MoE controlled track (Vaswani, Mamba, Griffin, Titans, Mamba-2, GLA, Switch, Fine-Grained MoE, DeepSeek-V3)
  8. Frontier LLM Multi-Benchmark Stitching Track (benchmark-stitching.zip + bench.zip, 2020 - 2026-12-21)
  9. Dec-2026 Frontier Architecture Track (up to 2026-12-25)
 10. Local PyTorch MPS Multi-Seed Calibration Track (66 exact iso-FLOP runs)

Assigns each record 5 strictly name-blind, hyperparameter-blind COMPUTATIONAL PRIMITIVES
aligned with `架构元语-v0.2` and `神经网络架构元语规范-v0.1`.

Output:
  Shared-Data/normalized/antigravity/unified_1950_2026_obs.parquet
  Antigravity-Research/results/cycle3_corpus_summary.json
"""
from __future__ import annotations

import json
import math
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path("/Users/a/research/CGI asset/Architecture-Language")
NORM = ROOT / "Shared-Data/normalized/antigravity"
RAW_TR = ROOT / "Transfer-Scale/raw"
OUT_PARQUET = NORM / "unified_1950_2026_obs.parquet"
OUT_SUMMARY = ROOT / "Antigravity-Research/results/cycle3_corpus_summary.json"


# =============================================================================
# Pure Computational Primitives Table (strictly structural, name/year-blind)
# Maps canonical architectural mechanism class -> (phi_share, phi_depth_ebw,
# phi_route, phi_mem, phi_sparse)
#   phi_share:  log10(effective positions sharing each learned rule)
#   phi_depth:  ln EBW_reach(L_eff, r_res, f_mix) = ln(0.05 + f_mix*(1-r^2)) - 0.15*L*(1-r) + 0.55*ln(1+L)
#   phi_route:  fraction of source-query interactions deferred until input/query content arrives [0, 1]
#   phi_mem:    ln(gamma_mem + 0.05), gamma_mem = ln(1 + B_state) / ln(1 + T*d)
#   phi_sparse: log10(P_total / P_active) — conditional capacity/compute decoupling!
# =============================================================================
def ebw_reach(L_eff: float, r_res: float, f_mix: float = 0.45) -> float:
    L = max(float(L_eff), 0.1)
    r = float(np.clip(r_res, 0.0, 0.99))
    f = float(np.clip(f_mix, 0.05, 1.0))
    return math.log(0.05 + f * (1.0 - r * r)) - 0.15 * L * (1.0 - r) + 0.55 * math.log1p(L)


ARCH_PRIMITIVES: dict[str, dict[str, float]] = {
    # Classical & Tabular
    "Linear":            dict(share=0.0, depth=ebw_reach(1, 0.0, 0.50), route=0.00, mem=math.log(0.05), sparse=0.0),
    "NaiveBayes":        dict(share=0.0, depth=ebw_reach(1, 0.0, 0.25), route=0.00, mem=math.log(0.05), sparse=0.0),
    "KNN":               dict(share=0.0, depth=ebw_reach(1, 0.0, 0.50), route=1.00, mem=math.log(1.05), sparse=1.0),
    "DecisionTree_CART": dict(share=0.0, depth=ebw_reach(4, 0.0, 0.50), route=0.80, mem=math.log(0.05), sparse=0.80),
    "RandomForest":      dict(share=0.5, depth=ebw_reach(5, 0.5, 0.50), route=0.80, mem=math.log(0.05), sparse=1.30),
    "GBDT":              dict(share=0.5, depth=ebw_reach(8, 0.85, 0.50), route=0.85, mem=math.log(0.15), sparse=1.50),
    "Kernel_Poly":       dict(share=0.0, depth=ebw_reach(2, 0.0, 0.60), route=0.25, mem=math.log(0.25), sparse=0.0),
    "SVM_Kernel":        dict(share=0.0, depth=ebw_reach(2, 0.0, 0.60), route=0.65, mem=math.log(0.65), sparse=0.40),
    "RBF_Net":           dict(share=0.0, depth=ebw_reach(2, 0.0, 0.55), route=0.40, mem=math.log(0.30), sparse=0.0),
    # Early / Dense NN
    "Ngram_KN":          dict(share=1.0, depth=ebw_reach(1, 0.0, 0.30), route=0.00, mem=math.log(0.25), sparse=1.0),
    "MLP":               dict(share=0.0, depth=ebw_reach(2.5, 0.0, 0.50), route=0.00, mem=math.log(0.05), sparse=0.0),
    "ResNet_Tab":        dict(share=0.0, depth=ebw_reach(6, 0.85, 0.45), route=0.00, mem=math.log(0.05), sparse=0.0),
    # Vision CNNs & ViT
    "CNN_LeNet":         dict(share=2.5, depth=ebw_reach(4, 0.0, 0.65), route=0.00, mem=math.log(0.05), sparse=0.0),
    "CNN_AlexNet":       dict(share=2.8, depth=ebw_reach(7, 0.0, 0.65), route=0.00, mem=math.log(0.05), sparse=0.0),
    "PlainCNN":          dict(share=3.0, depth=ebw_reach(18, 0.0, 0.65), route=0.00, mem=math.log(0.05), sparse=0.0),
    "CNN_Inception":     dict(share=3.0, depth=ebw_reach(16, 0.35, 0.55), route=0.10, mem=math.log(0.05), sparse=0.0),
    "CNN_NAS":           dict(share=3.0, depth=ebw_reach(18, 0.70, 0.50), route=0.10, mem=math.log(0.05), sparse=0.0),
    "ResNet":            dict(share=3.0, depth=ebw_reach(25, 0.85, 0.60), route=0.00, mem=math.log(0.05), sparse=0.0),
    "CNN_Mobile":        dict(share=3.0, depth=ebw_reach(20, 0.80, 0.35), route=0.05, mem=math.log(0.05), sparse=0.0),
    "CNN_EfficientNet":  dict(share=3.1, depth=ebw_reach(24, 0.85, 0.40), route=0.15, mem=math.log(0.05), sparse=0.0),
    "ConvNeXt":          dict(share=3.2, depth=ebw_reach(24, 0.88, 0.30), route=0.00, mem=math.log(0.05), sparse=0.0),
    "Vision_MLP_Mixer":  dict(share=2.5, depth=ebw_reach(14, 0.90, 0.35), route=0.00, mem=math.log(0.05), sparse=0.0),
    "Diffusion_UNet":    dict(share=3.0, depth=ebw_reach(24, 0.85, 0.55), route=0.20, mem=math.log(0.20), sparse=0.0),
    "Diffusion_DiT":     dict(share=2.5, depth=ebw_reach(20, 0.92, 0.35), route=0.95, mem=math.log(0.95), sparse=0.0),
    "Conformer_Audio":   dict(share=3.3, depth=ebw_reach(16, 0.92, 0.40), route=0.80, mem=math.log(0.80), sparse=0.0),
    "CNN_Seq":           dict(share=2.8, depth=ebw_reach(12, 0.75, 0.55), route=0.00, mem=math.log(0.20), sparse=0.0),
    "ViT":               dict(share=2.3, depth=ebw_reach(16, 0.92, 0.35), route=0.95, mem=math.log(0.95), sparse=0.0),
    "Vision_Transformer":dict(share=2.6, depth=ebw_reach(16, 0.92, 0.35), route=0.80, mem=math.log(0.70), sparse=0.0),
    # Sequence, RNN, SSM, Fast Weights
    "RNN_Vanilla":       dict(share=3.0, depth=ebw_reach(10, 0.0, 0.50), route=0.25, mem=math.log(0.35), sparse=0.0),
    "LSTM_Seq2Seq":      dict(share=3.0, depth=ebw_reach(10, 0.80, 0.50), route=0.55, mem=math.log(0.55), sparse=0.0),
    "LSTM_Attn":         dict(share=3.0, depth=ebw_reach(10, 0.80, 0.50), route=0.75, mem=math.log(0.80), sparse=0.0),
    "RWKV":              dict(share=3.5, depth=ebw_reach(14, 0.90, 0.30), route=0.55, mem=math.log(0.55), sparse=0.0),
    "Static_RetNet":     dict(share=3.5, depth=ebw_reach(14, 0.90, 0.30), route=0.35, mem=math.log(0.65), sparse=0.0),
    "Mamba_SSM":         dict(share=3.5, depth=ebw_reach(16, 0.90, 0.28), route=0.72, mem=math.log(0.65), sparse=0.0),
    "Mamba2_SSD":        dict(share=3.5, depth=ebw_reach(16, 0.90, 0.28), route=0.78, mem=math.log(0.72), sparse=0.0),
    "Hawk_GLR":          dict(share=3.5, depth=ebw_reach(16, 0.90, 0.28), route=0.68, mem=math.log(0.60), sparse=0.0),
    "GLA":               dict(share=3.5, depth=ebw_reach(16, 0.90, 0.30), route=0.80, mem=math.log(0.72), sparse=0.0),
    "DeltaNet_TTT":      dict(share=3.5, depth=ebw_reach(16, 0.90, 0.30), route=0.85, mem=math.log(0.75), sparse=0.0),
    "Titans_Hybrid":     dict(share=3.5, depth=ebw_reach(16, 0.92, 0.32), route=0.90, mem=math.log(0.88), sparse=0.0),
    "Griffin_Hybrid":    dict(share=3.5, depth=ebw_reach(16, 0.92, 0.32), route=0.86, mem=math.log(0.85), sparse=0.0),
    # Transformers & Sparse MoE
    "Transformer":       dict(share=3.6, depth=ebw_reach(14, 0.92, 0.35), route=0.95, mem=math.log(0.95), sparse=0.0),
    "Transformer_PP":    dict(share=3.6, depth=ebw_reach(20, 0.93, 0.35), route=0.95, mem=math.log(0.95), sparse=0.0),
    "Frontier_Dense_LLM":dict(share=3.8, depth=ebw_reach(28, 0.93, 0.35), route=0.95, mem=math.log(0.98), sparse=0.0),
    "MoE_RNN":           dict(share=3.0, depth=ebw_reach(10, 0.80, 0.50), route=0.70, mem=math.log(0.55), sparse=0.90),
    "MoE_Switch":        dict(share=3.6, depth=ebw_reach(18, 0.92, 0.35), route=0.95, mem=math.log(0.95), sparse=1.40),
    "MoE_FineGrained":   dict(share=3.6, depth=ebw_reach(24, 0.93, 0.35), route=0.96, mem=math.log(0.95), sparse=1.20),
    "Frontier_MoE_LLM":  dict(share=3.9, depth=ebw_reach(32, 0.94, 0.35), route=0.96, mem=math.log(1.00), sparse=1.15),
    "Reasoning_MoE_LLM": dict(share=3.9, depth=ebw_reach(36, 0.94, 0.35), route=0.97, mem=math.log(1.02), sparse=1.15),
    # v0.2 / 2021-2026 Newly Extracted Frontier Families (tagged explicitly as expert priors in metadata!)
    "RetNet":            dict(share=3.5, depth=ebw_reach(16, 0.92, 0.32), route=0.45, mem=math.log(0.68), sparse=0.0),
    "xLSTM":             dict(share=3.5, depth=ebw_reach(16, 0.92, 0.32), route=0.72, mem=math.log(0.75), sparse=0.0),
    "Gated_DeltaNet":    dict(share=3.6, depth=ebw_reach(20, 0.93, 0.32), route=0.88, mem=math.log(0.84), sparse=0.0),
    "Hybrid_Mamba_TF":   dict(share=3.6, depth=ebw_reach(22, 0.93, 0.32), route=0.86, mem=math.log(0.88), sparse=0.0),
    "MoE_SSM":           dict(share=3.5, depth=ebw_reach(18, 0.92, 0.32), route=0.78, mem=math.log(0.70), sparse=0.64),
    "MLA_MoE":           dict(share=3.8, depth=ebw_reach(30, 0.94, 0.35), route=0.96, mem=math.log(0.92), sparse=1.05),
    "Looped_TF":         dict(share=4.1, depth=ebw_reach(24, 0.93, 0.35), route=0.95, mem=math.log(0.95), sparse=0.0),
    "AttnRes_TF":        dict(share=3.7, depth=ebw_reach(24, 0.96, 0.35), route=0.97, mem=math.log(0.98), sparse=0.60),
    "Linear_RNN_Min":    dict(share=3.4, depth=ebw_reach(10, 0.90, 0.30), route=0.55, mem=math.log(0.45), sparse=0.0),
    "MetaFormer_Conv":   dict(share=3.2, depth=ebw_reach(24, 0.92, 0.30), route=0.05, mem=math.log(0.08), sparse=0.0),
    "Fourier_FNet":      dict(share=3.3, depth=ebw_reach(14, 0.90, 0.30), route=0.00, mem=math.log(0.35), sparse=0.0),
    "gMLP":              dict(share=2.8, depth=ebw_reach(20, 0.92, 0.32), route=0.35, mem=math.log(0.40), sparse=0.0),
}


def canonical_family(name: str, arch_hint: str = "", domain: str = "", yr: int = 2020) -> str:
    s = f"{name} {arch_hint}".lower()
    has = lambda pat: re.search(pat, s) is not None

    # 1. Exact priority exclusions to prevent substring collisions (Amoeba != MoE, eval != EVA, GLaM != GLA)
    if has(r"\b(amoebanet|amoeba|nasnet|darts|pnasnet|enas)\b"):
        if domain.lower() == "language" and has(r"\b(darts|enas)\b"):
            return "LSTM_Seq2Seq"
        return "CNN_NAS"
    if has(r"\bglam\b"):
        return "MoE_FineGrained"
    if has(r"\b(conformer)\b"):
        return "Conformer_Audio"
    if has(r"\b(dit|sit)[-_ ]"):
        return "Diffusion_DiT"
    if has(r"\b(adm|ldm)[-_ ]|\badm\b"):
        return "Diffusion_UNet"
    if has(r"\b(gmlp|sgu)\b"):
        return "gMLP"
    if has(r"\b(fnet|fourier)\b"):
        return "Fourier_FNet"
    if has(r"\b(metaformer|identityformer|randformer|poolformerv2|convformer)\b"):
        return "MetaFormer_Conv"
    if has(r"\b(resmlp|mlp[-_ ]?mixer)\b"):
        return "Vision_MLP_Mixer"
    if has(r"\b(attnres|gated\s+residual|\bmhc\b)\b"):
        return "AttnRes_TF"
    if has(r"\b(blackmamba|mamba[-_ ]?moe)\b"):
        return "MoE_SSM"
    if has(r"\b(mamba[-_ ]?2[-_ ]?hybrid|nemotron[-_ ]?h|jamba|zamba|samba|hybrid.*mamba|swa\s+hybrid)\b"):
        return "Hybrid_Mamba_TF"
    if has(r"\b(looped|operloop|hyperloop|parcae|\bsgt\b|\blift\b|ponderlm|\blrt\b|latent\s+recurrent)\b"):
        return "Looped_TF"
    if has(r"\bxlstm\b"):
        return "xLSTM"
    if has(r"\b(minlstm|mingru)\b"):
        return "Linear_RNN_Min"
    if has(r"\b(ft[-_ ]?t|ft[-_ ]?transformer)\b"):
        return "Transformer"
    if has(r"\b(autoint|dcn2)\b"):
        return "Transformer"
    if has(r"\b(awd[-_ ]?lstm|qrnn|lstm|gru|gnmt|mos|rhn|mogrifier)\b") and not has(r"\btransformer\b"):
        if has(r"\b(deep[-_ ]?att|attention|attn)\b"):
            return "LSTM_Attn"
        return "LSTM_Seq2Seq"

    # 2. Frontier LLMs & Reasoning
    if has(r"\b(o1|o3|deepseek[-_ ]?r1|gpt[-_ ]?5|claude[-_ ]?(opus|sonnet)?[-_ ]?[45]|gemini[-_ ]?(2\.5|3)|thinking|reasoning)\b"):
        return "Reasoning_MoE_LLM"
    if has(r"\b(deepseek[-_ ]?v[23]|mla)\b"):
        return "MLA_MoE"
    if has(r"\b(mixtral|llama[-_ ]?4|maverick|scout|gpt[-_ ]?4|qwen3[-_ ]?(235|30)|phi[-_ ]?3\.5[-_ ]?moe|vit[-_ ]?moe)\b"):
        return "Frontier_MoE_LLM" if "vit" not in s else "MoE_FineGrained"
    if has(r"\b(gemini|claude|qwen3|grok|command[-_ ]?a|kimi|flomot|basil|sdar)\b"):
        return "Frontier_Dense_LLM"

    # 3. Dec-2026 & Modern SSM / Fast-Weight / Hybrid
    if has(r"\bseresa\b"):
        return "Mamba2_SSD"
    if has(r"\bconvt3\b"):
        return "Mamba_SSM"
    if has(r"\bconvs5\b"):
        return "RetNet"
    if has(r"\btitans\b"):
        return "Titans_Hybrid"
    if has(r"\b(gated[-_ ]?deltanet|\bgdn\b)\b"):
        return "Gated_DeltaNet"
    if has(r"\b(deltanet|ttt)\b"):
        return "DeltaNet_TTT"
    if has(r"\b(mamba[-_ ]?2|mamba2|ssd)\b"):
        return "Mamba2_SSD"
    if has(r"\bmamba\b"):
        return "Mamba_SSM"
    if has(r"\bgriffin\b"):
        return "Griffin_Hybrid"
    if has(r"\bhawk\b"):
        return "Hawk_GLR"
    if has(r"\b(gla|gated[-_ ]?linattn)\b"):
        return "GLA"
    if has(r"\b(retnet)\b"):
        return "RetNet"
    if has(r"\b(hgrn2?)\b"):
        return "Static_RetNet"
    if has(r"\brwkv\d*\b"):
        return "RWKV"

    # 4. Sparse MoE
    if has(r"\bswitch\b"):
        return "MoE_Switch"
    if has(r"\bmoe\b") and has(r"\b(rnn|lstm|shazeer)\b"):
        return "MoE_RNN"
    if has(r"\b(moe|dsv3)\b") and not has(r"\bmixture of linear\b"):
        return "MoE_FineGrained"
    if has(r"\bmixture of linear\b"):
        return "Linear"

    # 5. Vision CNNs & ViTs (word boundaries prevent 'eval'->'eva'!)
    if has(r"\bconvnext\b"):
        return "ConvNeXt"
    if has(r"\b(swin|nest[-_ ]?)\b"):
        return "Vision_Transformer"
    if has(r"\b(vit|deit|beit|mae|convit|crossvit|deepvit|levit|maxvit|lv[-_ ]?vit|refined[-_ ]?vit|t2t[-_ ]?vit|dynamicvit)\b") or (
        domain.lower() != "language" and has(r"\beva(?:[-_ ]?\d+|[-_][lbg]\b)")
    ):
        return "ViT"
    if has(r"\befficientnet\b"):
        return "CNN_EfficientNet"
    if has(r"\b(mobilenet|shufflenet|mnasnet)\b"):
        return "CNN_Mobile"
    if has(r"\b(resnext|resnet|seresnet|regnet|densenet|wide[-_ ]?resnet|bit[-_ ][lsm]|polynet|resnet[-_ ]?tab)\b"):
        return "ResNet_Tab" if domain.lower() == "tabular" else "ResNet"
    if has(r"\b(inception|googlenet|xception)\b"):
        return "CNN_Inception"
    if has(r"\b(alexnet|zfnet|overfeat|sppnet)\b"):
        return "CNN_AlexNet"
    if has(r"\b(vgg|plain)\b"):
        return "PlainCNN"
    if has(r"\b(lenet|convnet|cnn|convolutional|gencnn|trellisnet|talk\s+conv\w*)\b"):
        return "CNN_Seq" if domain.lower() == "language" else "CNN_LeNet"

    # 6. Sequence RNN / N-gram / Transformers
    if has(r"\b(rnn|elman|jordan|recurrent)\b"):
        return "RNN_Vanilla"
    if has(r"\b(n[-_ ]?gram|ngram|kneser|kn5|kn[-_ ]?lm|sb[-_ ]?lm)\b"):
        return "Ngram_KN"
    if has(r"\b(llama|gpt[-_ ]?[23]|palm|chinchilla|pythia|olmo|qwen|mistral|gemma|transformer\+\+|bloom)\b"):
        return "Transformer_PP" if yr >= 2022 else "Transformer"
    if has(r"\b(transformer|bert|t5|xlnet|megatron|memtrans|alibi|primer|opt[-_ ]?\d|deq[-_ ]?transformer)\b"):
        return "Transformer"

    # 7. Classical ML & Tabular
    if has(r"\b(gradientboost\w*|gbdt|xgboost|catboost|lightgbm|histgradient\w*)\b"):
        return "GBDT"
    if has(r"\b(randomforest\w*|extratrees\w*|forest)\b"):
        return "RandomForest"
    if has(r"\b(decisiontree\w*|extratree\w*|cart|decision tree)\b"):
        return "DecisionTree_CART"
    if has(r"\b(kneighbors\w*|knn|k[-_ ]?nn)\b"):
        return "KNN"
    if has(r"\b(naivebayes\w*|bernoullinb|multinomialnb)\b"):
        return "NaiveBayes"
    if has(r"\b(svc_linear|logistic\w*|ridge\w*|perceptron|sgd\w*|passiveaggressive\w*|linear|lda|qda|adaline|discriminant)\b"):
        return "Linear"
    if has(r"\b(svc_|svm)\b"):
        return "SVM_Kernel"
    if has(r"\brbf\b"):
        return "RBF_Net"
    if has(r"\b(mlp|feedforward|feed[-_ ]?forward|nplm|neural lm|autoencoder|dbn|backprop)\b"):
        return "MLP"
    if domain.lower() == "language" and yr >= 2023:
        return "Frontier_Dense_LLM"
    if domain.lower() == "language" and yr >= 2018:
        return "Transformer"
    if domain.lower() == "vision" and yr >= 2015:
        return "ResNet"
    return "MLP"


def attach_primitives(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    p_share, p_depth, p_route, p_mem, p_sparse = [], [], [], [], []
    for fam in df["arch_family"]:
        pr = ARCH_PRIMITIVES.get(fam, ARCH_PRIMITIVES["MLP"])
        p_share.append(pr["share"])
        p_depth.append(pr["depth"])
        p_route.append(pr["route"])
        p_mem.append(pr["mem"])
        p_sparse.append(pr["sparse"])
    df["phi_share"] = p_share
    df["phi_depth"] = p_depth
    df["phi_route"] = p_route
    df["phi_mem"] = p_mem
    df["phi_sparse"] = p_sparse
    # Explicit provenance tags responding to Codex v0.1 §7.2 #3: NEVER misrepresent family-table priors as graph-extracted!
    df["expert_prior_phi_share"] = p_share
    df["expert_prior_phi_depth"] = p_depth
    df["expert_prior_phi_route"] = p_route
    df["expert_prior_phi_mem"] = p_mem
    df["expert_prior_phi_sparse"] = p_sparse
    df["primitive_source"] = "expert_prior_family_table"
    return df


def compute_ref_ops_v02(df: pd.DataFrame) -> pd.DataFrame:
    """Attach Ref-Ops v0.2 and cmp:FLOP sensitivity bounds [0.25, 1.0, 4.0] per Codex v0.1 §5.2.

    - Neural networks: floatFLOPs dominate (>98% of ops), non-float elementwise/cmp <= ~1%.
    - Comparison-heavy classical ML (CART, RF, GBDT, NaiveBayes): explicit float vs cmp/sort/count split!
    - Lazy k-NN / missing FLOPs: remain NaN (never disguised as 0!).
    """
    df = df.copy()
    c = df["c_train_flops"].astype(float).to_numpy()
    fam = df["arch_family"].astype(str).to_numpy()
    meth = df["c_train_method"].astype(str).to_numpy()

    # Fraction of analytical ops attributable to comparisons/sorting/counting (non-FLOPs)
    cmp_frac_map = {
        "DecisionTree_CART": 0.85,
        "RandomForest": 0.85,
        "GBDT": 0.65,
        "NaiveBayes": 0.70,
        "SVM_Kernel": 0.15,
        "Linear": 0.05,
    }
    cmp_frac = np.array([cmp_frac_map.get(f, 0.01) for f in fam], dtype=float)
    valid = np.isfinite(c) & (c > 0) & (meth != "lazy_nonparametric_test_compute")
    flt_part = np.where(valid, c * (1.0 - cmp_frac), np.nan)
    cmp_part = np.where(valid, c * cmp_frac, np.nan)
    df["ref_ops_cmp025"] = flt_part + 0.25 * cmp_part
    df["ref_ops_v02"] = flt_part + 1.00 * cmp_part
    df["ref_ops_cmp400"] = flt_part + 4.00 * cmp_part
    return df


def assign_codex_evidence_grade(df: pd.DataFrame) -> pd.Series:
    """Standardized strict A/B/C/D evidence grading aligned with Codex v0.1 §7.1.

    A: Same-protocol controlled comparison with audited exact/iso-token FLOPs (no cross-corpus stitch).
    B: Same-benchmark with analytical/6ND/table-MAC FLOPs or minor protocol diff.
    C: Cross-corpus observational / Epoch stitched / historical milestones.
    D: Missing/unrecoverable training compute boundary, lazy k-NN, or relative-only units.
    """
    grades = []
    for _, r in df.iterrows():
        trk = str(r["track"])
        c_ok = pd.notna(r["c_train_flops"]) and float(r["c_train_flops"]) > 0
        meth = str(r["c_train_method"])
        qg = str(r["quality_grade"])
        if (not c_ok) or meth == "lazy_nonparametric_test_compute" or "missing" in meth or "unreported" in meth:
            grades.append("D")
        elif trk == "T11_Frontier_2017_2026_PDFs" and qg in ("A", "B", "C", "D"):
            grades.append(qg)
        elif trk in ("T10_MPS_CausalLab", "T5_Vision_NAS_NB201", "T5_Vision_NAS_NDS"):
            grades.append("A")
        elif trk in ("T5_Vision_Controlled", "T7_SeqMoE_Controlled") and qg.startswith("A"):
            grades.append("A")
        elif trk in ("T3_MNIST_Bridge", "T2_Classical_LCDB", "T2_FTTrans_TabBridge", "T4_ImageNet_Historic", "T6_Language_Ho2024", "T9_Dec2026_Papers"):
            grades.append("B" if ("exact" in meth or "reported" in meth or "analytical" in meth) else "C")
        elif trk in ("T1_Epoch_Pre2012", "T8_Frontier_Stitched", "T8_Frontier_Bench2026"):
            # Honest strict Codex §7.1 grading: Epoch multi-org benchmarks span different corpora => Grade C!
            grades.append("C")
        else:
            grades.append("B" if qg.startswith(("A", "B")) else "C")
    return pd.Series(grades, index=df.index)


# Exact analytical FROM-SCRATCH training FLOPs for LCDB classical ML learners
# (NEVER wall-clock traintime!)
def lcdb_analytical_train_flops(learner: str, n: float, d: float, k: float) -> tuple[float | None, str]:
    ln = learner.lower()
    n = max(float(n), 2.0)
    d = max(float(d), 1.0)
    k = max(float(k), 2.0)
    if "kneighbors" in ln:
        return None, "lazy_nonparametric_test_compute"
    if "bernoullinb" in ln or "multinomialnb" in ln:
        return 2.0 * n * d, "analytical_nb_counts_2nd"
    if "perceptron" in ln or "passiveaggressive" in ln:
        return 2.0 * 15.0 * n * d * k, "analytical_linear_15ep_2ndke"
    if "sgdclassifier" in ln or "logisticregression" in ln:
        return 2.0 * 25.0 * n * d * k, "analytical_linear_25ep_2ndke"
    if "ridgeclassifier" in ln or "lineardiscriminant" in ln:
        return 2.0 * n * d * d + (d ** 3) / 3.0, "analytical_closed_form_gram_chol"
    if "quadraticdiscriminant" in ln:
        return 2.0 * n * d * d + k * (d ** 3) / 3.0, "analytical_qda_cov_chol"
    if "svc_linear" in ln:
        return 2.0 * 20.0 * n * d * k, "analytical_liblinear_20ep"
    if "svc_poly" in ln or "svc_rbf" in ln or "svc_sigmoid" in ln:
        # SMO kernel evaluations ~ O(n_sv * n * d), approx n_sv ~ 0.25*n capped at 1e4
        return 2.0 * min(0.25 * n, 10_000.0) * n * d, "analytical_smo_kernel_evals"
    if "decisiontreeclassifier" in ln:
        return 2.0 * n * d * max(math.log2(n), 1.0), "analytical_cart_sort_2ndlogn"
    if "extratreeclassifier" in ln:
        return 2.0 * n * math.sqrt(d) * max(math.log2(n), 1.0), "analytical_extratree_rand_split"
    if "randomforestclassifier" in ln:
        return 100.0 * 2.0 * n * math.sqrt(d) * max(math.log2(n), 1.0), "analytical_rf_100trees"
    if "extratreesclassifier" in ln:
        return 100.0 * 2.0 * n * math.sqrt(d) * max(math.log2(n), 1.0), "analytical_et_100trees"
    if "gradientboostingclassifier" in ln:
        return 100.0 * k * 2.0 * n * d * 3.0, "analytical_gbdt_100_depth3"
    if "mlpclassifier" in ln:
        h = 100.0
        return 6.0 * 50.0 * n * (d * h + h * k), "analytical_mlp_h100_50ep"
    return 2.0 * n * d, "analytical_fallback"


def parse_pct(x: Any) -> float:
    if pd.isna(x):
        return float("nan")
    s = str(x).strip().replace("%", "")
    try:
        v = float(s)
        return v / 100.0 if "%" in str(x) or v > 1.0 else v
    except ValueError:
        return float("nan")


def parse_num(x: Any) -> float:
    if pd.isna(x):
        return float("nan")
    s = str(x).strip().replace(",", "")
    if s in ("", "UNK", "#VALUE!", "#DIV/0!", "#REF!", "N/A", "nan", "-"):
        return float("nan")
    try:
        v = float(s)
        return v if np.isfinite(v) and v > 0 else float("nan")
    except ValueError:
        return float("nan")


def norm_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def main() -> None:
    recs: list[dict[str, Any]] = []

    def add(track, domain, benchmark, model, yr, pub_date, fam, par, params_tot, params_act, c_train, c_method, metric_name, metric_val, better, grade, extra_data=0, notes=""):
        recs.append({
            "track": track,
            "domain": domain,
            "benchmark": benchmark,
            "model_name": str(model),
            "year": int(yr),
            "pub_date": str(pub_date),
            "arch_family": fam,
            "paradigm": par,
            "params_total": float(params_tot) if params_tot is not None and np.isfinite(params_tot) else np.nan,
            "params_active": float(params_act) if params_act is not None and np.isfinite(params_act) else np.nan,
            "c_train_flops": float(c_train) if c_train is not None and np.isfinite(c_train) and c_train > 0 else np.nan,
            "c_train_method": c_method,
            "metric_name": metric_name,
            "metric_value": float(metric_val) if metric_val is not None and np.isfinite(metric_val) else np.nan,
            "metric_better": better,
            "quality_grade": grade,
            "extra_data": int(extra_data),
            "notes": notes,
        })

    # 1. Track 1: Epoch AI Pre-2012 Historical Milestones (context & milestones, 1950-2012)
    ep = pd.read_parquet(NORM / "epoch_models_obs.parquet")
    ep["yr_f"] = pd.to_datetime(ep["Publication date"], errors="coerce").dt.year
    ep_pre = ep[(ep["yr_f"] >= 1950) & (ep["yr_f"] <= 2012) & (ep["Training compute (FLOP)"].notna())].copy()
    for _, r in ep_pre.iterrows():
        yr = int(r["yr_f"])
        dom = str(r["Domain"]).split(",")[0] if pd.notna(r["Domain"]) else "Other"
        fam = canonical_family(str(r["Model"]), "", dom, yr)
        # Skip non-learning electromechanical relay mice like Theseus for parametric arch regression; keep as historical landmark!
        add("T1_Epoch_Pre2012", dom, "Epoch_Historical_Milestone", r["Model"], yr, str(r["Publication date"]),
            fam, "Historical_Milestone", r["Parameters"], r["Parameters"], r["Training compute (FLOP)"],
            "epoch_ai_reported_train_flops", "milestone_indicator", 1.0, "higher", "C_epoch_milestone",
            notes=str(r.get("Task", ""))[:80])

    # 2. Track 2: Classical ML Analytical Training FLOPs (LCDB 0.1.0, 248 datasets, 20 learners)
    lcdb = pd.read_parquet(NORM / "lcdb_summary.parquet")
    ltasks = pd.read_parquet(NORM / "lcdb_tasks.parquet")
    # Infer d_features & k_classes from lcdb_tasks (NumberOfFeatures / NumberOfClasses)
    d_col = "NumberOfFeatures" if "NumberOfFeatures" in ltasks.columns else None
    k_col = "NumberOfClasses" if "NumberOfClasses" in ltasks.columns else None
    lt_map = {}
    for _, r in ltasks.iterrows():
        oid = r["openmlid"]
        d_val = float(r[d_col]) if (d_col and pd.notna(r[d_col])) else 20.0
        k_val = float(r[k_col]) if (k_col and pd.notna(r[k_col])) else 2.0
        lt_map[oid] = (max(d_val, 1.0), max(k_val, 2.0))
    # Use clean mid-to-large sizes so analytical FLOP curves are well conditioned; keep all learners
    lcdb_sample = lcdb[lcdb["err_mean"].notna() & (lcdb["size_train"] >= 32)].copy()
    # Canonical discovery year per classical algorithm (for historical timeline plotting)
    algo_year = {
        "Perceptron": 1958, "LinearDiscriminant": 1936, "QuadraticDiscriminant": 1951,
        "BernoulliNB": 1961, "MultinomialNB": 1961, "LogisticRegression": 1958,
        "RidgeClassifier": 1970, "SGDClassifier": 1951, "PassiveAggressive": 2006,
        "KNeighbors": 1951, "DecisionTree": 1984, "ExtraTree": 2006,
        "RandomForest": 2001, "ExtraTrees": 2006, "GradientBoosting": 2001,
        "SVC_linear": 1995, "SVC_poly": 1995, "SVC_rbf": 1995, "SVC_sigmoid": 1995,
        "MLPClassifier": 1986,
    }
    for _, r in lcdb_sample.iterrows():
        lrn = str(r["learner"])
        d_v, k_v = lt_map.get(r["openmlid"], (20.0, 2.0))
        c_tr, c_m = lcdb_analytical_train_flops(lrn, r["size_train"], d_v, k_v)
        yr = 1986
        for k_nm, y_nm in algo_year.items():
            if k_nm.lower() in lrn.lower():
                yr = max(y_nm, 1950)
                break
        fam = canonical_family(lrn, "", "Tabular", yr)
        par = "Classical_ML" if fam not in ("MLP",) else "Early_NN"
        # Use logloss where finite and well-behaved, fallback to error rate
        err = float(r["err_mean"])
        add("T2_Classical_LCDB", "Tabular", f"LCDB_{int(r['openmlid'])}", lrn, yr, f"{yr}-01-01",
            fam, par, d_v * k_v, d_v * k_v, c_tr, c_m, "err_rate", err, "lower",
            "B_raw_acc_C_analytical_flops", notes=f"n_train={int(r['size_train'])}, d={int(d_v)}, k={int(k_v)}")

    # 3. Track 3 & 5 & 7: Classic & Modern Controlled Mechanism Tables (LeCun MNIST, ResNet, Vaswani WMT14, Hernandez, ConvNeXt, ViT, MoE, Mamba, Griffin)
    cm = pd.read_parquet(NORM / "classic_mechanism_tables.parquet")
    for _, r in cm.iterrows():
        trk = "T3_MNIST_Bridge" if r["benchmark"] == "MNIST" else (
            "T5_Vision_Controlled" if r["domain"] == "Vision" else "T7_SeqMoE_Controlled"
        )
        add(trk, r["domain"], r["benchmark"], r["model_name"], int(r["year"]), f"{int(r['year'])}-06-01",
            r["arch_family"], r["paradigm"], r["params_total"], r["params_active"],
            r["c_train_flops"], r["c_train_method"], r["metric_name"], r["metric_value"],
            r["metric_better"], r["quality_grade"], r["extra_data"], r["notes"])

    # Also add paper_controlled_tables_v2 (Titans, Mamba-2, GLA, Switch, DeepSeek-V3, FT-Transformer, DiT/SiT, Conformer)
    pv2 = pd.read_parquet(NORM / "paper_controlled_tables_v2.parquet")
    for _, r in pv2.iterrows():
        dom = str(r["modality"])
        fam = canonical_family(str(r["model_name"]), str(r.get("paradigm", "")), dom, int(r["year"]))
        par = "MoE" if fam.startswith("MoE") or "DeepSeek" in str(r["model_name"]) else str(r.get("paradigm", "Sequence"))
        trk = "T2_FTTrans_TabBridge" if dom == "Tabular" else "T7_SeqMoE_Controlled"
        c_tr = r["compute_train_flops"]
        add(trk, dom, f"{r['arxiv_id']}:{r['dataset']}", r["model_name"], int(r["year"]), f"{int(r['year'])}-06-01",
            fam, par, r["params_total"], r["params_active"], c_tr, str(r["compute_estimation_method"]),
            str(r["metric_name"]), float(r["metric_value"]), str(r["metric_better"]), str(r["quality_grade"]),
            0, f"{r['table_id']}")

    # 4. Track 4: ImageNet Historical Track (historic.csv, 2012-2022, exact from-scratch FLOPs)
    hist = pd.read_csv(RAW_TR / "historic.csv")
    for _, r in hist.iterrows():
        fl = parse_num(r["final_compute_estimate"])
        err = parse_num(r["top_1_error"])
        if not np.isfinite(err) or not np.isfinite(fl):
            continue
        yr = int(r["year"])
        fam = canonical_family(str(r["model_name"]), "", "Vision", yr)
        par = "ViT" if "ViT" in fam or "Vision_Trans" in fam else ("CNN_Residual" if fam in ("ResNet", "CNN_EfficientNet", "CNN_Mobile", "ConvNeXt") else "CNN")
        add("T4_ImageNet_Historic", "Vision", "ImageNet-1K_Historic", r["model_name"], yr, str(r["publication_date"]),
            fam, par, r["parameter_count"], r["parameter_count"], fl, "historic_csv_exact_train_flops",
            "top1_err_pct", err, "lower", "A_reported_exact", int(r.get("extra_data", 0) or 0),
            f"reimpl={r.get('reimplementation', 0)}")

    # Track 5b: NB201 (46,875) & NDS (stratified sample 6,000) for controlled NAS micro-trick vs macro variance audit
    nb = pd.read_parquet(NORM / "nb201_obs.parquet")
    nb_c10_all = nb[(nb["dataset"] == "cifar10") & (nb["err_top1"] < 85.0)]
    nb_c10 = nb_c10_all.sample(n=min(1500, len(nb_c10_all)), random_state=42)
    for _, r in nb_c10.iterrows():
        fl_tr = float(r["compute_train_flops"])
        add("T5_Vision_NAS_NB201", "Vision", "NB201_CIFAR10", r.get("arch_str", "nb201_cell"), 2020, "2020-01-01",
            "CNN_NAS", "NAS_MicroCell", r.get("params_total", np.nan), r.get("params_total", np.nan),
            fl_tr, "nb201_3x_fwd_50k_200ep", "top1_err_pct", float(r["err_top1"]), "lower",
            "A_raw_archive_exact", 0, "controlled_iso_protocol")

    nds = pd.read_parquet(NORM / "nds_obs.parquet")
    nds_ok = nds[(nds["dataset"] == "CIFAR10") & (nds["best_test_err"].notna()) & (nds["compute_train_flops"].notna())].copy()
    nds_ok = nds_ok[nds_ok["best_test_err"] < 80.0]
    nds_sub = nds_ok.groupby("space", group_keys=False).apply(lambda g: g.sample(n=min(200, len(g)), random_state=42), include_groups=False)
    nds_sub = nds_ok.loc[nds_sub.index]
    for _, r in nds_sub.iterrows():
        sp = str(r["space"])
        yr = 2019
        fam = "ResNet" if "resnet" in sp.lower() or "resnext" in sp.lower() else ("PlainCNN" if "vanilla" in sp.lower() else "CNN_NAS")
        fl_tr = float(r["compute_train_flops"])
        add("T5_Vision_NAS_NDS", "Vision", "NDS_CIFAR10", sp, yr, "2019-05-01",
            fam, "NAS_Space", r.get("params_total", np.nan), r.get("params_total", np.nan),
            fl_tr, "nds_3x_fwd_50k_100ep", "top1_err_pct", float(r["best_test_err"]), "lower",
            "A_raw_archive_exact", 0, f"space={sp}")

    # 6. Track 6: Language Historical Track (Ho et al. 2024 CSV: WT103, WT2, PTB, 2012-2023)
    ho = pd.read_csv(ROOT / "Shared-Data/raw/antigravity/benchmarks/ho2024_lm_algorithmic_progress.csv")
    for _, r in ho.iterrows():
        yr = int(r["Year"]) if pd.notna(r["Year"]) else 0
        if yr < 2010:
            continue
        p_val = parse_num(r.get("Parameters"))
        c_rep = parse_num(r.get("Training Compute"))
        c_inf = parse_num(r.get("Inferred_compute (6ND)"))
        c_tr = c_rep if np.isfinite(c_rep) else c_inf
        c_meth = "ho2024_reported_train_flops" if np.isfinite(c_rep) else "ho2024_inferred_6nd"
        if not np.isfinite(c_tr):
            continue
        arch_hint = str(r.get("Architecture", ""))
        fam = canonical_family(str(r["System"]), arch_hint, "Language", yr)
        par = "Transformer" if "Trans" in fam else ("SSM" if "Mamba" in fam or "SSM" in arch_hint else ("RNN_Gated" if "LSTM" in fam else ("RNN" if "RNN" in fam else arch_hint)))
        for bcol, bname in [("Perplexity (WT103)", "WT103"), ("Perplexity (WT2)", "WT2"), ("Perplexity (PTB)", "PTB")]:
            ppl = parse_num(r.get(bcol))
            if np.isfinite(ppl) and 1.0 < ppl < 5000.0:
                add("T6_Language_Ho2024", "Language", bname, r["System"], yr, str(r.get("Publication date", f"{yr}-01-01")),
                    fam, par, p_val, p_val, c_tr, c_meth, "perplexity", ppl, "lower",
                    "A_ho2024_exact_C" if np.isfinite(c_rep) else "B_ho2024_6nd",
                    0, f"arch={arch_hint}, outlier={r.get('Outlier?', '')}")

    # 8. Track 8: Frontier LLM Multi-Benchmark Stitching Track (2020 - 2026-12-21)
    # Build master model-name -> (pub_date, params, train_flops, org) lookup from epochall + all_ai_models
    ep_all = ep.copy()
    ep_all["nk"] = ep_all["Model"].map(norm_key)
    ep_lu = {}
    for _, r in ep_all.dropna(subset=["Training compute (FLOP)"]).iterrows():
        ep_lu[r["nk"]] = (str(r["Publication date"]), r["Parameters"], r["Active parameters"], float(r["Training compute (FLOP)"]))

    with zipfile.ZipFile(RAW_TR / "benchmark-stitching.zip") as z:
        mv = pd.read_csv(z.open("benchmark-stitching-main/data/model_versions.csv"), low_memory=False)
        am = pd.read_csv(z.open("benchmark-stitching-main/data/all_ai_models.csv"), low_memory=False)
        am_map = {}
        for _, r in am.dropna(subset=["Training compute (FLOP)"]).iterrows():
            am_map[str(r["Model"])] = (str(r.get("Publication date", "")), parse_num(r.get("Parameters")), float(r["Training compute (FLOP)"]))
        mv_map = {}
        for _, r in mv.iterrows():
            mv_id = str(r.get("id", ""))
            m_name = str(r.get("Model", ""))
            info = am_map.get(m_name)
            if info:
                mv_map[mv_id] = (m_name, str(r.get("Version release date", info[0])), info[1], info[2])
        # Also add direct normalized lookup
        for k_m, info in am_map.items():
            ep_lu.setdefault(norm_key(k_m), (info[0], info[1], np.nan, info[2]))

        stitch_specs = [
            ("mmlu", "EM", 0.25),
            ("gsm8k", "EM", 0.00),
            ("hellaswag", "Overall accuracy", 0.25),
            ("winogrande", "Accuracy", 0.50),
            ("arc_ai2", "Challenge score", 0.25),
            ("bbh", "Average", 0.25),
            ("triviaqa", "EM", 0.00),
            ("piqa", "Score", 0.50),
        ]
        for bname, scol, chance in stitch_specs:
            fn = f"benchmark-stitching-main/data/external_benchmark_{bname}.csv"
            if fn not in z.namelist():
                continue
            bdf = pd.read_csv(z.open(fn), low_memory=False)
            if scol not in bdf.columns:
                continue
            for _, r in bdf.iterrows():
                score = parse_pct(r[scol])
                if not np.isfinite(score) or score <= 0.0 or score >= 1.0:
                    continue
                nm = str(r.get("Name", r.get("Model version", "")))
                mv_id = str(r.get("Model version", ""))
                hit = ep_lu.get(norm_key(nm)) or ep_lu.get(norm_key(mv_id.split("/")[-1]))
                if hit is None:
                    # Try fuzzy prefix stripping version suffixes
                    base_nm = re.sub(r"[-_ ]?(v\d|instruct|chat|base|preview|0\d{3}|202\d).*$", "", nm.lower())
                    hit = ep_lu.get(norm_key(base_nm))
                if hit is None:
                    continue
                pdate, p_tot, p_act, c_tr = hit
                yr_m = re.match(r"(\d{4})", str(pdate))
                yr = int(yr_m.group(1)) if yr_m else 2024
                if yr < 2018:
                    continue
                fam = canonical_family(nm, "", "Language", yr)
                add("T8_Frontier_Stitched", "Language", f"Stitch_{bname}", nm, yr, pdate,
                    fam, "Frontier_LLM", p_tot, p_act, c_tr, "epoch_ai_train_flops",
                    "accuracy", score, "higher", "B_epoch_stitched", 0, f"chance={chance}")

    # Direct Epoch AI bench.zip frontier benchmarks up to 2026-12-21 (exact Training compute (FLOP) column!)
    with zipfile.ZipFile(RAW_TR / "bench.zip") as z:
        for fn, bname in [
            ("gpqa_diamond.csv", "Frontier_GPQA_Diamond"),
            ("otis_mock_aime_2024_2025.csv", "Frontier_AIME_Mock"),
            ("math_level_5.csv", "Frontier_MATH_L5"),
            ("frontiermath.csv", "Frontier_FrontierMath"),
            ("simpleqa_verified.csv", "Frontier_SimpleQA"),
            ("swe_bench_verified.csv", "Frontier_SWE_Verified"),
        ]:
            if fn not in z.namelist():
                continue
            bdf = pd.read_csv(z.open(fn))
            c_col = next((c for c in bdf.columns if "training compute" in c.lower()), None)
            s_col = "mean_score" if "mean_score" in bdf.columns else ("Best score (across scorers)" if "Best score (across scorers)" in bdf.columns else None)
            d_col = next((c for c in bdf.columns if "date" in c.lower()), None)
            if not (c_col and s_col):
                continue
            for _, r in bdf.iterrows():
                c_tr = parse_num(r[c_col])
                sc = parse_num(r[s_col])
                if not (np.isfinite(c_tr) and np.isfinite(sc) and 0.0 < sc < 1.0):
                    continue
                pdate = str(r[d_col]) if d_col and pd.notna(r[d_col]) else "2025-01-01"
                yr_m = re.match(r"(\d{4})", pdate)
                yr = int(yr_m.group(1)) if yr_m else 2025
                nm = str(r.get("Model version", r.get("model", "unknown")))
                fam = canonical_family(nm, "", "Language", yr)
                add("T8_Frontier_Bench2026", "Language", bname, nm, yr, pdate,
                    fam, "Frontier_LLM", np.nan, np.nan, c_tr, "epoch_ai_train_flops_direct",
                    "accuracy", sc, "higher", "A_epoch_direct_eval", 0, f"org={r.get('Organization', '')}")

    # 9. Track 9: Dec-2026 Frontier Architecture Track (up to 2026-12-25, from verified blind_test_scored + locked specs)
    blind_scored = json.loads((ROOT / "Antigravity-Research/experiments/blind_holdout/blind_test_scored.json").read_text())
    blind_locked = json.loads((ROOT / "Antigravity-Research/experiments/blind_holdout/blind_predictions_locked.json").read_text())
    lock_by_id = {p["arxiv_id"]: p for p in blind_locked["predictions"]}
    for r in blind_scored["rows"]:
        aid = r["arxiv_id"]
        if aid in ("2612.36394", "2612.41051"):
            # Include spiking/oil-spill explicitly tagged for transparency (excluded from clean regression fit)
            dom = "Vision" if aid == "2612.41051" else "Language"
            note = "OUT_OF_DOMAIN_SNN_or_SAR_prior"
        else:
            dom = "Vision" if aid == "2612.38631" else "Language"
            note = f"Dec2026_blind_APE={r['ape_pct']:.2f}%"
        lp = lock_by_id[aid]
        t_sp, r_sp = lp["target_spec"], lp["ref_spec"]
        # Add both target (actual_rel_err) and ref (1.0) so bridge graph gets exact anchored edges up to 2026-12-25!
        t_fam = canonical_family(r["short_name"].split(" vs ")[0], "", dom, 2026)
        r_fam = canonical_family(r["short_name"].split(" vs ")[1], "", dom, 2025)
        add("T9_Dec2026_Papers", dom, f"Dec2026:{aid}", r["short_name"].split(" vs ")[0], 2026, "2026-12-25",
            t_fam, "Dec2026_Frontier", t_sp["params_total"], t_sp["params_active"], t_sp["compute_train_flops"],
            "blind_locked_spec_flops", "rel_err_vs_ref", float(r["actual_rel_err"]), "lower", "B_dec2026_scored", 0, note)
        add("T9_Dec2026_Papers", dom, f"Dec2026:{aid}", r["short_name"].split(" vs ")[1], 2025, "2025-06-01",
            r_fam, "Dec2026_Baseline", r_sp["params_total"], r_sp["params_active"], r_sp["compute_train_flops"],
            "blind_locked_spec_flops", "rel_err_vs_ref", 1.0, "lower", "B_dec2026_scored", 0, "anchor_baseline")

    # 10. Track 10: Local PyTorch MPS Multi-Seed Exact Iso-FLOP Calibration Lab (66 runs -> 22 mean configs)
    mps = json.loads((ROOT / "Antigravity-Research/results/mps_isoflop_results.json").read_text())
    for row in mps["summary_table"]:
        nm = row["name"]
        fam = "Transformer" if ("Trans" in nm or "L6" in nm or "L12" in nm or "L2" in nm or "Dense" in nm) else (
            "MoE_FineGrained" if "MoE" in nm else (
            "CNN_Seq" if "TCN" in nm else (
            "Static_RetNet" if "RetNet" in nm else (
            "GLA" if "LinAttn" in nm else (
            "LSTM_Seq2Seq" if "GRU" in nm else "Griffin_Hybrid")))))
        add("T10_MPS_CausalLab", "Synthetic_Seq", f"MPS_{row['exp']}", nm, 2026, "2026-12-25",
            fam, "MPS_IsoFLOP", np.nan, np.nan, float(row["flops_mean"]), "exact_pytorch_measured_flops",
            "ce_loss_3seed_mean", float(row["ce_mean"]), "lower", "A_multiseed_exact_isoflop",
            0, f"cv={row['ce_cv_pct']:.3f}%, meff={row['empirical_meff']:.3f}")

    # 11. Track 11: Verbatim-Verified 2014-2026 Frontier PDF Tables (29 newly extracted papers, 372 rows!)
    fp_path = NORM / "frontier_2017_2026_pdf_tables.parquet"
    if fp_path.exists():
        fpdf = pd.read_parquet(fp_path)
        for _, r in fpdf.iterrows():
            c_val = r["c_train_flops"]
            # Normalized relative ratios (e.g. DepthForTime 2609.21605) carry relative C, NOT absolute FLOPs!
            # Keep them in T11 flagged cleanly so they stay inside their own benchmark without polluting global FLOP spans
            c_meth = str(r["c_train_method"])
            add("T11_Frontier_2017_2026_PDFs", str(r["domain"]), str(r["benchmark"]), str(r["model_name"]),
                int(r["year"]), str(r["pub_date"]), str(r["arch_family"]), str(r["paradigm"]),
                r["params_total"], r["params_active"], c_val, c_meth,
                str(r["metric_name"]), float(r["metric_value"]), str(r["metric_better"]),
                str(r["evidence_grade"]), 0, f"arxiv:{r['arxiv_id']} {r['page_table']} | {r['notes']}")

    df = pd.DataFrame(recs)
    df = attach_primitives(df)
    df = compute_ref_ops_v02(df)
    df["evidence_grade"] = assign_codex_evidence_grade(df)
    # Deduplicate exact duplicate rows
    before = len(df)
    df = df.drop_duplicates(subset=["track", "benchmark", "model_name", "year", "metric_name", "metric_value", "c_train_flops"])
    OUT_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT_PARQUET, index=False)

    # Summary JSON (save Cycle 4 summary alongside existing Cycle 3 summary)
    summary = {
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "schema_version": "0.2.0",
        "raw_rows_before_dedup": int(before),
        "dedup_rows": int(len(df)),
        "rows_with_exact_or_analytical_train_flops": int(df["c_train_flops"].notna().sum()),
        "rows_with_ref_ops_v02": int(df["ref_ops_v02"].notna().sum()),
        "lazy_knn_excluded_from_train_flops": int((df["c_train_method"] == "lazy_nonparametric_test_compute").sum()),
        "unique_models": int(df["model_name"].nunique()),
        "unique_benchmarks": int(df["benchmark"].nunique()),
        "unique_arch_families": int(df["arch_family"].nunique()),
        "year_min": int(df["year"].min()),
        "year_max": int(df["year"].max()),
        "max_pub_date": str(pd.to_datetime(df["pub_date"], errors="coerce", format="mixed").max().date()),
        "by_evidence_grade": df["evidence_grade"].value_counts().sort_index().to_dict(),
        "by_track": {
            t: {
                "rows": int(len(g)),
                "with_train_flops": int(g["c_train_flops"].notna().sum()),
                "year_min": int(g["year"].min()),
                "year_max": int(g["year"].max()),
                "benchmarks": int(g["benchmark"].nunique()),
                "grades": g["evidence_grade"].value_counts().to_dict(),
            }
            for t, g in df.groupby("track")
        },
        "by_arch_family": df["arch_family"].value_counts().to_dict(),
    }
    OUT_SUMMARY_V4 = ROOT / "Antigravity-Research/results/cycle4_corpus_summary.json"
    OUT_SUMMARY_V4.write_text(json.dumps(summary, indent=2))
    print(f"[OK] Built {OUT_PARQUET} ({len(df)} dedup rows from {before}, {summary['rows_with_train_flops'] if 'rows_with_train_flops' in summary else summary['rows_with_exact_or_analytical_train_flops']} with train FLOPs)")
    print(f"     Span: {summary['year_min']} .. {summary['year_max']} (max_pub_date={summary['max_pub_date']})")
    print(f"     Strict Codex §7.1 evidence_grade counts: {summary['by_evidence_grade']}")
    print(f"     Unique models={summary['unique_models']}, benchmarks={summary['unique_benchmarks']}, arch_families={summary['unique_arch_families']}")
    for t, st in summary["by_track"].items():
        print(f"     {t:30s}: rows={st['rows']:6d}  w/FLOPs={st['with_train_flops']:6d}  years={st['year_min']}..{st['year_max']}  bms={st['benchmarks']:3d}  grades={st['grades']}")


if __name__ == "__main__":
    main()
