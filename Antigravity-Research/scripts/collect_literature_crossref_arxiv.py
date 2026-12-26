#!/usr/bin/env python3
"""Collect a global ML historical literature index (1943-2026) via Crossref + arXiv API.

Fallback after OpenAlex returned HTTP 429 (shared IP daily budget exhausted until 05:15 UTC).
Queries Crossref REST API (works with DOI, citations, publication year, venue, authors) and
arXiv API across 27 ML paradigms spanning 1943-2026, plus 40 landmark historical papers.

Saves:
  - Shared-Data/raw/antigravity/crossref_arxiv_raw.jsonl
  - Shared-Data/raw/antigravity/literature_queries_meta.json
  - Shared-Data/normalized/antigravity/literature_index.parquet
  - Antigravity-Research/literature/historical_coverage_summary.csv
  - Antigravity-Research/literature/landmark_timeline.csv
Updates Shared-Data/manifests/antigravity/manifest.csv.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path("/Users/a/research/CGI asset/Architecture-Language")
RAW_DIR = ROOT / "Shared-Data/raw/antigravity"
NORM_DIR = ROOT / "Shared-Data/normalized/antigravity"
MANIFEST = ROOT / "Shared-Data/manifests/antigravity/manifest.csv"
LIT_DIR = ROOT / "Antigravity-Research/literature"

MAILTO = "antigravity-research@example.org"
UA = f"AntigravityICEResearch/1.0 (mailto:{MAILTO})"
TODAY = datetime.now(timezone.utc).strftime("%Y-%m-%d")

# Crossref queries: (tag, query_text, y0, y1, rows_target)
CROSSREF_QUERIES = [
    ("Early_Cybernetics_Perceptron", "perceptron learning machine pattern recognition", 1943, 1989, 800),
    ("Classical_Linear_Logistic", "logistic regression linear classifier statistical learning", 1960, 2005, 800),
    ("Bayes_HMM_Graphical", "hidden Markov model naive Bayes Bayesian network", 1966, 2026, 1000),
    ("SVM_Kernel", "support vector machine kernel classification reproducing kernel", 1992, 2026, 1000),
    ("Trees_RF_GBDT", "random forest gradient boosting XGBoost LightGBM decision tree", 1984, 2026, 1000),
    ("Gaussian_Process", "Gaussian process regression classification kernel", 1995, 2026, 800),
    ("Evolutionary_Symbolic", "genetic algorithm evolutionary algorithm neuro-symbolic inductive logic", 1970, 2026, 800),
    ("Hopfield_Boltzmann_RBM", "Hopfield network Boltzmann machine restricted Boltzmann deep belief", 1980, 2022, 800),
    ("Autoencoder_Reservoir", "autoencoder echo state network reservoir computing liquid state", 1986, 2026, 800),
    ("MLP_Backprop", "backpropagation multilayer perceptron neural network learning", 1974, 2010, 800),
    ("CNN_Vision", "convolutional neural network ResNet DenseNet EfficientNet ImageNet", 1989, 2026, 1000),
    ("RNN_LSTM_GRU", "long short-term memory gated recurrent temporal convolutional sequence", 1986, 2026, 800),
    ("Transformer_Attention", "transformer self-attention language model scaling", 2017, 2026, 1000),
    ("GNN", "graph neural network graph convolutional graph attention transformer", 2005, 2026, 800),
    ("MoE_Conditional", "mixture of experts conditional computation sparse gating neural", 1991, 2026, 600),
    ("GAN_VAE_Flow", "generative adversarial network variational autoencoder normalizing flow", 2013, 2026, 800),
    ("Diffusion_FlowMatch", "diffusion model flow matching score-based generative", 2019, 2026, 800),
    ("RL_WorldModel", "reinforcement learning world model deep Q-network policy gradient", 1988, 2026, 1000),
    ("Meta_Continual_NAS", "meta-learning continual learning neural architecture search", 2000, 2026, 800),
    ("Multimodal_Speech", "vision-language CLIP Whisper Conformer multimodal transformer", 2019, 2026, 800),
    ("Tabular_DL", "tabular deep learning FT-Transformer TabPFN tree-based", 2019, 2026, 400),
]

# arXiv targeted modern & controlled-efficiency queries: (tag, search_query, max_results)
ARXIV_QUERIES = [
    ("SSM_LinearAttn_RWKV", 'cat:cs.LG AND (ti:Mamba OR ti:RWKV OR ti:RetNet OR ti:"state space" OR ti:"linear attention" OR ti:DeltaNet OR ti:Hyena OR ti:Griffin)', 600),
    ("Transformer_Scaling", '(cat:cs.LG OR cat:cs.CL) AND (all:"scaling law" OR all:"compute-optimal" OR all:"iso-FLOP" OR all:"efficiency") AND all:transformer', 600),
    ("ViT_Mixer_MetaFormer", 'cat:cs.CV AND (ti:"Vision Transformer" OR ti:"MLP-Mixer" OR ti:MetaFormer OR ti:ConvNeXt OR ti:Swin OR ti:EfficientNet)', 500),
    ("MoE_Sparse", '(cat:cs.LG OR cat:cs.CL) AND (ti:"Mixture of Experts" OR ti:"Mixture-of-Experts" OR ti:MoE OR abs:"sparse gating")', 500),
    ("Diffusion_DiT_Flow", '(cat:cs.CV OR cat:cs.LG) AND (ti:"Diffusion Transformer" OR ti:"Flow Matching" OR ti:DDPM OR ti:"latent diffusion" OR ti:"rectified flow")', 500),
    ("SSL_JEPA_Contrastive", '(cat:cs.CV OR cat:cs.LG) AND (ti:JEPA OR ti:"masked autoencoder" OR ti:"contrastive learning" OR ti:"self-supervised")', 500),
    ("TestTime_Memory_ODE", 'cat:cs.LG AND (ti:"test-time training" OR ti:"test-time" OR ti:"fast weights" OR ti:"Neural ODE" OR ti:"Neural Turing" OR ti:"energy-based")', 400),
    ("GNN_GraphTrans", 'cat:cs.LG AND (ti:"graph neural" OR ti:"graph transformer" OR ti:"message passing" OR ti:GraphGym)', 500),
    ("Tabular_DL_Bench", 'cat:cs.LG AND (ti:tabular OR abs:TabZilla OR abs:TabPFN OR abs:FT-Transformer OR abs:LCBench)', 400),
    ("NAS_Benchmark", 'cat:cs.LG AND (ti:"neural architecture search" OR abs:NAS-Bench OR abs:NASLib)', 400),
    ("RL_WorldModel_MuZero", 'cat:cs.LG AND (ti:"world model" OR ti:"model-based reinforcement" OR ti:MuZero OR ti:"reinforcement learning")', 400),
    ("Multimodal_Audio_Reasoning", '(cat:cs.CL OR cat:cs.SD OR cat:cs.CV) AND (ti:Conformer OR ti:Whisper OR ti:CLIP OR ti:"reasoning model" OR ti:"chain-of-thought" OR ti:"vision-language")', 500),
    ("Classical_Kernel_Tree_GP", '(cat:cs.LG OR cat:stat.ML) AND (ti:"support vector" OR ti:"Gaussian process" OR ti:"random forest" OR ti:"gradient boosting" OR ti:"kernel")', 500),
    ("NeuroSymbolic_Evol", 'cat:cs.LG AND (ti:"neuro-symbolic" OR ti:"symbolic" OR ti:"evolutionary")', 300),
]

LANDMARK_QUERIES = [
    (1943, "McCulloch Pitts logical calculus ideas immanent nervous activity"),
    (1958, "Rosenblatt perceptron probabilistic model information storage"),
    (1967, "Cover Hart nearest neighbor pattern classification"),
    (1969, "Minsky Papert Perceptrons"),
    (1982, "Hopfield neural networks physical systems emergent collective"),
    (1984, "Breiman Friedman Classification and Regression Trees"),
    (1986, "Rumelhart Hinton Williams learning representations back-propagating errors"),
    (1989, "LeCun backpropagation applied handwritten zip code recognition"),
    (1991, "Jacobs Jordan Nowlan Hinton adaptive mixtures local experts"),
    (1995, "Cortes Vapnik support-vector networks"),
    (1997, "Hochreiter Schmidhuber long short-term memory"),
    (2001, "Breiman random forests"),
    (2001, "Friedman greedy function approximation gradient boosting machine"),
    (2006, "Hinton Osindero Teh fast learning algorithm deep belief nets"),
    (2012, "Krizhevsky Sutskever Hinton ImageNet classification deep convolutional"),
    (2013, "Kingma Welling auto-encoding variational Bayes"),
    (2014, "Goodfellow generative adversarial nets"),
    (2015, "He Zhang Ren Sun deep residual learning image recognition"),
    (2016, "Chen Guestrin XGBoost scalable tree boosting"),
    (2016, "Kipf Welling semi-supervised classification graph convolutional networks"),
    (2017, "Vaswani attention is all you need"),
    (2017, "Finn Abbeel Levine model-agnostic meta-learning"),
    (2018, "Chen Rubanova neural ordinary differential equations"),
    (2018, "Devlin BERT pre-training deep bidirectional transformers"),
    (2019, "Tan Le EfficientNet rethinking model scaling"),
    (2020, "Kaplan scaling laws neural language models"),
    (2020, "Ho Jain Abbeel denoising diffusion probabilistic models"),
    (2020, "Dosovitskiy image is worth 16x16 words"),
    (2021, "Radford CLIP learning transferable visual models"),
    (2021, "Gorishniy revisiting deep learning models tabular data"),
    (2022, "Hoffmann training compute-optimal large language models"),
    (2022, "Peebles Xie scalable diffusion models transformers"),
    (2022, "Grinsztajn why tree-based models outperform deep learning tabular"),
    (2022, "Hollmann TabPFN transformer small tabular classification"),
    (2023, "Gu Dao Mamba linear-time sequence modeling selective state spaces"),
    (2023, "Sun retentive network successor transformer"),
    (2024, "Dao Gu transformers are SSMs structured state space duality"),
    (2024, "Sun learning to learn at test time RNNs"),
    (2024, "DeepSeek-V3 technical report"),
    (2025, "Titans learning to memorize at test time"),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def append_manifest(rel_path: str, kind: str, source_url: str, path: Path, license_terms: str, notes: str) -> None:
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    header = ["file_path", "kind", "source_url", "sha256", "size_bytes", "retrieval_date", "license_or_terms", "notes"]
    rows = []
    if MANIFEST.exists():
        with open(MANIFEST, "r", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r["file_path"] != rel_path]
    rows.append({
        "file_path": rel_path,
        "kind": kind,
        "source_url": source_url,
        "sha256": sha256_file(path),
        "size_bytes": str(path.stat().st_size),
        "retrieval_date": TODAY,
        "license_or_terms": license_terms,
        "notes": notes,
    })
    with open(MANIFEST, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        w.writerows(rows)


def http_get(url: str, timeout: int = 30, retries: int = 3) -> bytes:
    for attempt in range(retries):
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(1.8 * (attempt + 1))
    return b""


def extract_cr_year(item: dict) -> int | None:
    for k in ("published-print", "published-online", "published", "issued", "created"):
        dp = (item.get(k) or {}).get("date-parts")
        if dp and dp[0] and dp[0][0]:
            return int(dp[0][0])
    return None


def parse_crossref_item(item: dict, tag: str) -> dict | None:
    doi = (item.get("DOI") or "").strip().lower()
    titles = item.get("title") or []
    title = re.sub(r"\s+", " ", titles[0]).strip() if titles else ""
    if not title or not doi:
        return None
    # Skip obvious figure captions or datasets
    if title.lower().startswith(("figure ", "table ", "dataset ", "appendix ")):
        return None
    year = extract_cr_year(item)
    auths = []
    for a in (item.get("author") or [])[:10]:
        nm = f"{a.get('given', '')} {a.get('family', '')}".strip()
        if nm:
            auths.append(nm)
    venues = item.get("container-title") or []
    venue = venues[0] if venues else ""
    return {
        "source_api": "crossref",
        "doi": doi,
        "arxiv_id": None,
        "paper_id": f"doi:{doi}",
        "title": title,
        "authors": "; ".join(auths),
        "year": year,
        "publication_date": str(year) if year else None,
        "venue": venue,
        "cited_by_count": int(item.get("is-referenced-by-count") or 0),
        "type": item.get("type") or "",
        "source_url": f"https://doi.org/{doi}",
        "paradigm_tag": tag,
        "retrieval_date": TODAY,
    }


def parse_arxiv_feed(xml_bytes: bytes, tag: str) -> list[dict]:
    ns = {"a": "http://www.w3.org/2005/Atom", "x": "http://arxiv.org/schemas/atom"}
    root = ET.fromstring(xml_bytes)
    out = []
    for e in root.findall("a:entry", ns):
        raw_id = (e.findtext("a:id", "", ns) or "").split("/")[-1]
        aid = re.sub(r"v\d+$", "", raw_id)
        if not aid:
            continue
        title = re.sub(r"\s+", " ", (e.findtext("a:title", "", ns) or "").strip())
        pub = (e.findtext("a:published", "", ns) or "")[:10]
        yr = int(pub[:4]) if pub[:4].isdigit() else None
        auths = [a.findtext("a:name", "", ns).strip() for a in e.findall("a:author", ns)[:10]]
        doi_el = e.find("x:doi", ns)
        doi = doi_el.text.strip().lower() if (doi_el is not None and doi_el.text) else None
        cats = [c.attrib.get("term", "") for c in e.findall("a:category", ns)[:4]]
        out.append({
            "source_api": "arxiv",
            "doi": doi,
            "arxiv_id": aid,
            "paper_id": f"arxiv:{aid}",
            "title": title,
            "authors": "; ".join(a for a in auths if a),
            "year": yr,
            "publication_date": pub or None,
            "venue": f"arXiv ({','.join(cats)})" if cats else "arXiv",
            "cited_by_count": 0,
            "type": "preprint",
            "source_url": f"https://arxiv.org/abs/{aid}",
            "paradigm_tag": tag,
            "retrieval_date": TODAY,
        })
    return out


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    NORM_DIR.mkdir(parents=True, exist_ok=True)
    LIT_DIR.mkdir(parents=True, exist_ok=True)

    raw_jsonl = RAW_DIR / "crossref_arxiv_raw.jsonl"
    meta_file = RAW_DIR / "literature_queries_meta.json"
    meta = json.loads(meta_file.read_text()) if meta_file.exists() else {}

    records = {}
    tags = defaultdict(set)
    if raw_jsonl.exists():
        with open(raw_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                pid = rec["paper_id"]
                tags[pid].add(rec.get("paradigm_tag", ""))
                if pid not in records:
                    records[pid] = rec

    out_f = open(raw_jsonl, "a", encoding="utf-8")
    try:
        # 1. Crossref (historical 1943-2026 + citations + journals/proceedings)
        for tag, query, y0, y1, target in CROSSREF_QUERIES:
            key = f"cr:{tag}"
            if meta.get(key, {}).get("done"):
                continue
            fetched = 0
            err = None
            per_page = 200
            filt = f"from-pub-date:{y0},until-pub-date:{y1}"
            sel = "DOI,title,author,published-print,published-online,published,issued,container-title,is-referenced-by-count,type"
            print(f"[CROSSREF] {tag} ({y0}-{y1}, target={target})", flush=True)
            for offset in range(0, target, per_page):
                rows = min(per_page, target - offset)
                url = (
                    f"https://api.crossref.org/works?query={urllib.parse.quote(query)}"
                    f"&filter={urllib.parse.quote(filt)}&sort=is-referenced-by-count&order=desc"
                    f"&rows={rows}&offset={offset}&select={sel}&mailto={MAILTO}"
                )
                try:
                    data = json.loads(http_get(url, timeout=30).decode("utf-8"))
                    items = (data.get("message") or {}).get("items") or []
                    if not items:
                        break
                    for it in items:
                        rec = parse_crossref_item(it, tag)
                        if not rec:
                            continue
                        out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        pid = rec["paper_id"]
                        tags[pid].add(tag)
                        if pid not in records:
                            records[pid] = rec
                        fetched += 1
                    out_f.flush()
                    if len(items) < rows:
                        break
                except Exception as e:
                    err = str(e)
                    print(f"  [ERR] {key} offset={offset}: {e}", flush=True)
                    break
                time.sleep(0.25)
            meta[key] = {"fetched": fetched, "done": err is None, "error": err, "year_range": [y0, y1]}
            meta_file.write_text(json.dumps(meta, indent=2))
            print(f"  -> fetched={fetched}, unique_total={len(records)}", flush=True)

        # 2. arXiv (modern architectures, SSMs, MoE, scaling laws, 2010-2026)
        for tag, q, max_n in ARXIV_QUERIES:
            key = f"ax:{tag}"
            if meta.get(key, {}).get("done"):
                continue
            fetched = 0
            err = None
            page_sz = 200
            print(f"[ARXIV] {tag} (target={max_n})", flush=True)
            for start in range(0, max_n, page_sz):
                cnt = min(page_sz, max_n - start)
                url = (
                    f"https://export.arxiv.org/api/query?search_query={urllib.parse.quote(q)}"
                    f"&sortBy=relevance&sortOrder=descending&start={start}&max_results={cnt}"
                )
                try:
                    xml_bytes = http_get(url, timeout=35)
                    items = parse_arxiv_feed(xml_bytes, tag)
                    if not items:
                        break
                    for rec in items:
                        out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        pid = rec["paper_id"]
                        tags[pid].add(tag)
                        if pid not in records:
                            records[pid] = rec
                        fetched += 1
                    out_f.flush()
                    if len(items) < cnt:
                        break
                except Exception as e:
                    err = str(e)
                    print(f"  [ERR] {key} start={start}: {e}", flush=True)
                    break
                time.sleep(0.9)
            meta[key] = {"fetched": fetched, "done": err is None, "error": err}
            meta_file.write_text(json.dumps(meta, indent=2))
            print(f"  -> fetched={fetched}, unique_total={len(records)}", flush=True)
    finally:
        out_f.close()

    # Cross-API deduplication by normalized title+year when DOI matches or missing
    dedup_rows = []
    seen_doi = {}
    seen_title_yr = {}
    for pid, rec in records.items():
        r = dict(rec)
        r["paradigm_tags"] = "|".join(sorted(t for t in tags[pid] if t))
        r["source_namespace"] = "antigravity"
        r.pop("paradigm_tag", None)
        doi = r.get("doi")
        tnorm = re.sub(r"[^a-z0-9]+", " ", (r.get("title") or "").lower()).strip()
        tk = (tnorm, r.get("year"))
        if doi and doi in seen_doi:
            prev = seen_doi[doi]
            merged = sorted(set((prev["paradigm_tags"] + "|" + r["paradigm_tags"]).split("|")))
            prev["paradigm_tags"] = "|".join(t for t in merged if t)
            if not prev.get("arxiv_id") and r.get("arxiv_id"):
                prev["arxiv_id"] = r["arxiv_id"]
            if r["cited_by_count"] > prev["cited_by_count"]:
                prev["cited_by_count"] = r["cited_by_count"]
            continue
        if len(tnorm) > 15 and tk in seen_title_yr:
            prev = seen_title_yr[tk]
            merged = sorted(set((prev["paradigm_tags"] + "|" + r["paradigm_tags"]).split("|")))
            prev["paradigm_tags"] = "|".join(t for t in merged if t)
            if not prev.get("arxiv_id") and r.get("arxiv_id"):
                prev["arxiv_id"] = r["arxiv_id"]
            if not prev.get("doi") and r.get("doi"):
                prev["doi"] = r["doi"]
            continue
        dedup_rows.append(r)
        if doi:
            seen_doi[doi] = r
        if len(tnorm) > 15:
            seen_title_yr[tk] = r

    df = pd.DataFrame(dedup_rows)
    df = df.sort_values(["year", "cited_by_count"], ascending=[True, False], na_position="last").reset_index(drop=True)
    out_pq = NORM_DIR / "literature_index.parquet"
    df.to_parquet(out_pq, index=False)

    # Coverage summary
    bins = [(1940, 1969), (1970, 1989), (1990, 1999), (2000, 2009), (2010, 2016), (2017, 2020), (2021, 2023), (2024, 2026)]
    summary = []
    for y0, y1 in bins:
        sub = df[df["year"].between(y0, y1)]
        summary.append({
            "period": f"{y0}-{y1}",
            "papers_dedup": int(len(sub)),
            "from_crossref": int((sub["source_api"] == "crossref").sum()),
            "from_arxiv": int((sub["source_api"] == "arxiv").sum()),
            "with_doi": int(sub["doi"].notna().sum()),
            "with_arxiv_id": int(sub["arxiv_id"].notna().sum()),
            "median_citations_crossref": float(sub.loc[sub["source_api"] == "crossref", "cited_by_count"].median()) if (sub["source_api"] == "crossref").any() else 0.0,
        })
    pd.DataFrame(summary).to_csv(LIT_DIR / "historical_coverage_summary.csv", index=False)

    # Landmark timeline via Crossref
    landmarks = []
    for yr, q in LANDMARK_QUERIES:
        url = (
            f"https://api.crossref.org/works?query={urllib.parse.quote(q)}"
            f"&filter=from-pub-date:{yr-1},until-pub-date:{yr+2}"
            f"&sort=relevance&rows=3&select=DOI,title,author,published-print,published-online,published,issued,container-title,is-referenced-by-count,type&mailto={MAILTO}"
        )
        try:
            items = (json.loads(http_get(url, timeout=20).decode("utf-8")).get("message") or {}).get("items") or []
            picked = None
            for it in items:
                p = parse_crossref_item(it, "landmark")
                if p:
                    picked = p
                    break
            if picked:
                picked["target_year"] = yr
                picked["query"] = q
                landmarks.append(picked)
            else:
                landmarks.append({"target_year": yr, "query": q, "title": "NOT_FOUND"})
        except Exception as e:
            landmarks.append({"target_year": yr, "query": q, "title": f"ERROR: {e}"})
        time.sleep(0.2)
    pd.DataFrame(landmarks).to_csv(LIT_DIR / "landmark_timeline.csv", index=False)

    append_manifest(
        "Shared-Data/raw/antigravity/crossref_arxiv_raw.jsonl",
        "raw_api_jsonl",
        "https://api.crossref.org/works + https://export.arxiv.org/api/query",
        raw_jsonl,
        "CC0/public metadata",
        f"Crossref+arXiv fallback after OpenAlex 429; raw fetched={sum(v['fetched'] for v in meta.values())}",
    )
    append_manifest(
        "Shared-Data/normalized/antigravity/literature_index.parquet",
        "normalized_parquet",
        "https://api.crossref.org/works + https://export.arxiv.org/api/query",
        out_pq,
        "CC0/public metadata",
        f"Deduplicated papers={len(df)}, year span={df['year'].dropna().min():.0f}-{df['year'].dropna().max():.0f}",
    )
    print(f"[DONE] Literature index: {len(df)} deduplicated papers | Years: {df['year'].dropna().min():.0f}-{df['year'].dropna().max():.0f}", flush=True)
    print(f"       Crossref={int((df['source_api']=='crossref').sum())}, arXiv={int((df['source_api']=='arxiv').sum())}, Landmarks={len(landmarks)}", flush=True)


if __name__ == "__main__":
    main()
