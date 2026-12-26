#!/usr/bin/env python3
"""Collect a global ML historical literature index (1943-2026) via OpenAlex API.

Resumable, polite rate limiting, deduplicated by OpenAlex ID / normalized DOI.
Saves:
  - Shared-Data/raw/antigravity/openalex_queries_meta.json
  - Shared-Data/normalized/antigravity/literature_index.parquet
  - Antigravity-Research/literature/historical_coverage_summary.csv
  - Antigravity-Research/literature/landmark_timeline.csv
Updates Shared-Data/manifests/antigravity/manifest.csv.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import time
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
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

# Targeted paradigm queries spanning 1943-2026 & missing venues/fields
PARADIGM_QUERIES = [
    ("Perceptron_Linear", "perceptron OR \"linear classifier\" OR \"logistic regression\" machine learning", 1950, 2005, 800),
    ("SVM_Kernel", "\"support vector machine\" OR \"kernel method\" OR \"reproducing kernel\"", 1990, 2026, 1200),
    ("Trees_RF_GBDT", "\"random forest\" OR \"gradient boosting\" OR \"XGBoost\" OR \"LightGBM\" OR \"decision tree\" classification", 1984, 2026, 1400),
    ("Bayes_HMM_Graphical", "\"hidden Markov model\" OR \"naive Bayes\" OR \"Bayesian network\" OR \"graphical model\" machine learning", 1966, 2026, 1200),
    ("Gaussian_Process", "\"Gaussian process\" regression classification kernel", 1995, 2026, 1000),
    ("Evolutionary_Symbolic", "\"genetic algorithm\" OR \"evolutionary algorithm\" OR \"inductive logic programming\" OR \"neuro-symbolic\"", 1970, 2026, 1000),
    ("Early_NN_Hopfield_RBM", "\"Hopfield network\" OR \"Boltzmann machine\" OR \"restricted Boltzmann\" OR \"deep belief network\" OR \"self-organizing map\"", 1980, 2020, 1200),
    ("Autoencoder_Reservoir", "\"autoencoder\" OR \"echo state network\" OR \"reservoir computing\" OR \"liquid state machine\"", 1985, 2026, 1200),
    ("Classical_MLP_Backprop", "backpropagation \"multilayer perceptron\" OR \"neural network\" learning", 1974, 2006, 1000),
    ("CNN_Vision", "\"convolutional neural network\" OR ResNet OR DenseNet OR EfficientNet OR ConvNeXt ImageNet", 1989, 2026, 1600),
    ("ViT_Mixer_MetaFormer", "\"vision transformer\" OR \"MLP-Mixer\" OR \"MetaFormer\" OR \"Swin Transformer\" image classification", 2020, 2026, 1200),
    ("RNN_LSTM_GRU_TCN", "\"long short-term memory\" OR \"gated recurrent\" OR \"temporal convolutional\" OR \"recurrent neural network\" sequence", 1986, 2026, 1400),
    ("Transformer_Attention", "transformer \"self-attention\" \"language model\" scaling", 2017, 2026, 1600),
    ("SSM_LinearAttn_RWKV", "\"state space model\" OR Mamba OR RWKV OR RetNet OR \"linear attention\" OR Hyena OR DeltaNet OR TTT sequence", 2020, 2026, 1400),
    ("GNN", "\"graph neural network\" OR \"graph convolutional\" OR \"graph attention\" OR \"graph transformer\"", 2005, 2026, 1400),
    ("MoE_Conditional", "\"mixture of experts\" OR \"conditional computation\" OR \"sparse gating\" neural network", 1991, 2026, 1200),
    ("Memory_NTM_ODE", "\"neural Turing machine\" OR \"memory-augmented\" OR \"neural ODE\" OR \"energy-based model\"", 2014, 2026, 1000),
    ("GAN_VAE_Generative", "\"generative adversarial network\" OR \"variational autoencoder\" OR \"normalizing flow\"", 2013, 2026, 1400),
    ("Diffusion_FlowMatching", "\"diffusion model\" OR \"flow matching\" OR \"score-based generative\" OR \"diffusion transformer\"", 2019, 2026, 1400),
    ("SSL_Contrastive_JEPA", "\"contrastive learning\" OR \"self-supervised learning\" OR JEPA OR \"masked autoencoder\" representation", 2018, 2026, 1400),
    ("RL_WorldModel", "\"reinforcement learning\" OR \"world model\" OR \"model-based reinforcement\" OR \"deep Q-network\" policy", 1988, 2026, 1400),
    ("Meta_Continual_TTT", "\"meta-learning\" OR \"continual learning\" OR \"test-time training\" OR \"test-time adaptation\" OR \"fast weights\"", 1995, 2026, 1200),
    ("NAS_Adaptive_Scaling", "\"neural architecture search\" OR \"scaling law\" OR \"adaptive computation\" OR \"compute-optimal\"", 2016, 2026, 1400),
    ("Multimodal_Audio_Speech", "\"vision-language\" OR CLIP OR Whisper OR Conformer OR multimodal transformer speech", 2019, 2026, 1200),
    ("Tabular_DL", "\"tabular deep learning\" OR \"FT-Transformer\" OR TabNet OR TabPFN OR \"tree-based\" tabular", 2019, 2026, 800),
    ("Reasoning_LLM_Efficiency", "\"reasoning model\" OR \"chain-of-thought\" OR \"inference-time compute\" OR \"compute efficiency\" language model", 2022, 2026, 1000),
    ("Early_AI_Foundations", "\"pattern recognition\" OR \"cybernetics\" OR \"learning machine\" OR \"statistical learning\" OR \"VC dimension\"", 1943, 1995, 1000),
]

LANDMARK_QUERIES = [
    ("1943", "McCulloch Pitts logical calculus ideas immanent nervous activity"),
    ("1958", "Rosenblatt perceptron probabilistic model information storage"),
    ("1967", "Cover Hart nearest neighbor pattern classification"),
    ("1969", "Minsky Papert perceptrons computational geometry"),
    ("1982", "Hopfield neural networks physical systems emergent collective"),
    ("1984", "Breiman Friedman Classification and Regression Trees"),
    ("1986", "Rumelhart Hinton Williams learning representations back-propagating errors"),
    ("1989", "LeCun backpropagation applied handwritten zip code recognition"),
    ("1991", "Jacobs Jordan Nowlan Hinton adaptive mixtures local experts"),
    ("1995", "Cortes Vapnik support-vector networks"),
    ("1997", "Hochreiter Schmidhuber long short-term memory"),
    ("2001", "Breiman random forests"),
    ("2001", "Friedman greedy function approximation gradient boosting machine"),
    ("2006", "Hinton Osindero Teh fast learning algorithm deep belief nets"),
    ("2012", "Krizhevsky Sutskever Hinton ImageNet classification deep convolutional"),
    ("2013", "Kingma Welling auto-encoding variational Bayes"),
    ("2014", "Goodfellow generative adversarial nets"),
    ("2015", "He Zhang Ren Sun deep residual learning image recognition"),
    ("2016", "Chen Guestrin XGBoost scalable tree boosting"),
    ("2016", "Kipf Welling semi-supervised classification graph convolutional networks"),
    ("2017", "Vaswani attention is all you need"),
    ("2017", "Finn Abbeel Levine model-agnostic meta-learning"),
    ("2018", "Chen Rubanova neural ordinary differential equations"),
    ("2018", "Devlin BERT pre-training deep bidirectional transformers"),
    ("2019", "Tan Le EfficientNet rethinking model scaling"),
    ("2020", "Kaplan scaling laws neural language models"),
    ("2020", "Ho Jain Abbeel denoising diffusion probabilistic models"),
    ("2020", "Dosovitskiy image is worth 16x16 words transformer"),
    ("2021", "Radford CLIP learning transferable visual models"),
    ("2021", "Gorishniy revisiting deep learning models tabular data"),
    ("2022", "Hoffmann training compute-optimal large language models"),
    ("2022", "Peebles Xie scalable diffusion models transformers DiT"),
    ("2022", "Grinsztajn why tree-based models outperform deep learning tabular"),
    ("2022", "Hollmann TabPFN transformer small tabular classification"),
    ("2023", "Gu Dao Mamba linear-time sequence modeling selective state spaces"),
    ("2023", "Sun retentive network successor transformer"),
    ("2024", "Dao Gu transformers are SSMs structured state space duality"),
    ("2024", "Sun learning to learn at test time RNNs expressive hidden state"),
    ("2024", "DeepSeek-V3 technical report"),
    ("2025", "Behrouz Zhong Mirrokni Titans learning to memorize at test time"),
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
            r = csv.DictReader(f)
            rows = [row for row in r if row["file_path"] != rel_path]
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


def fetch_json(url: str, retries: int = 3, timeout: int = 25) -> dict:
    for attempt in range(retries):
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            if attempt == retries - 1:
                raise
            time.sleep(1.5 * (attempt + 1))
    return {}


def parse_work(w: dict, tag: str) -> dict:
    oa_id = (w.get("id") or "").replace("https://openalex.org/", "")
    doi = (w.get("doi") or "").replace("https://doi.org/", "").strip().lower() or None
    ids = w.get("ids") or {}
    arxiv_id = None
    # OpenAlex sometimes includes primary_location landing_page_url or locations with arxiv
    for loc in (w.get("locations") or []):
        src_url = (loc.get("landing_page_url") or "") + " " + (loc.get("pdf_url") or "")
        if "arxiv.org/" in src_url:
            for part in src_url.split():
                if "arxiv.org/abs/" in part:
                    arxiv_id = part.split("arxiv.org/abs/")[-1].split("?")[0].split("v")[0]
                    break
                if "arxiv.org/pdf/" in part:
                    arxiv_id = part.split("arxiv.org/pdf/")[-1].replace(".pdf", "").split("?")[0]
                    break
        if arxiv_id:
            break

    authorships = w.get("authorships") or []
    authors = "; ".join(
        (a.get("author") or {}).get("display_name", "")
        for a in authorships[:12]
        if (a.get("author") or {}).get("display_name")
    )
    inst = None
    for a in authorships:
        insts = a.get("institutions") or []
        if insts and insts[0].get("display_name"):
            inst = insts[0]["display_name"]
            break

    primary_loc = w.get("primary_location") or {}
    source = primary_loc.get("source") or {}
    venue = source.get("display_name") or ""
    landing = primary_loc.get("landing_page_url") or (f"https://doi.org/{doi}" if doi else w.get("id"))

    concepts = [c.get("display_name", "") for c in (w.get("concepts") or [])[:5] if c.get("display_name")]
    return {
        "openalex_id": oa_id,
        "doi": doi,
        "arxiv_id": arxiv_id,
        "title": (w.get("title") or "").strip(),
        "authors": authors,
        "institution": inst,
        "publication_date": w.get("publication_date"),
        "year": w.get("publication_year"),
        "venue": venue,
        "venue_type": source.get("type") or "",
        "cited_by_count": w.get("cited_by_count") or 0,
        "type": w.get("type") or "",
        "is_oa": bool((w.get("open_access") or {}).get("is_oa")),
        "source_url": landing,
        "concepts": "|".join(concepts),
        "paradigm_tag": tag,
        "retrieval_date": TODAY,
    }


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    NORM_DIR.mkdir(parents=True, exist_ok=True)
    LIT_DIR.mkdir(parents=True, exist_ok=True)

    cache_path = RAW_DIR / "openalex_raw_records.jsonl"
    seen_queries_path = RAW_DIR / "openalex_queries_meta.json"
    query_meta = json.loads(seen_queries_path.read_text()) if seen_queries_path.exists() else {}

    records_by_oa: dict[str, dict] = {}
    tags_by_oa: dict[str, set[str]] = defaultdict(set)

    if cache_path.exists():
        with open(cache_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                oid = rec.get("openalex_id")
                if not oid:
                    continue
                tags_by_oa[oid].add(rec.get("paradigm_tag", ""))
                if oid not in records_by_oa:
                    records_by_oa[oid] = rec

    out_f = open(cache_path, "a", encoding="utf-8")
    try:
        for tag, query, y0, y1, target_n in PARADIGM_QUERIES:
            if tag in query_meta and query_meta[tag].get("done"):
                print(f"[SKIP] {tag}: already fetched {query_meta[tag]['fetched']}")
                continue
            cursor = "*"
            fetched = 0
            pages = 0
            max_pages = max(1, (target_n + 199) // 200)
            q_enc = urllib.parse.quote(query)
            filt = f"publication_year:{y0}-{y1},type:article|preprint|book-chapter|proceedings-article"
            sel = "id,doi,title,publication_date,publication_year,cited_by_count,type,open_access,authorships,primary_location,locations,concepts,ids"
            err_msg = None
            print(f"[QUERY] {tag} ({y0}-{y1}, target={target_n})")
            while cursor and fetched < target_n and pages < max_pages:
                url = (
                    f"https://api.openalex.org/works?search={q_enc}"
                    f"&filter={urllib.parse.quote(filt)}"
                    f"&sort=cited_by_count:desc"
                    f"&per-page=200&cursor={urllib.parse.quote(cursor)}"
                    f"&select={sel}&mailto={MAILTO}"
                )
                try:
                    data = fetch_json(url)
                except Exception as e:
                    err_msg = str(e)
                    print(f"  [ERR] {tag} page {pages}: {e}")
                    break
                results = data.get("results") or []
                if not results:
                    break
                for w in results:
                    rec = parse_work(w, tag)
                    oid = rec["openalex_id"]
                    if not oid:
                        continue
                    out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    tags_by_oa[oid].add(tag)
                    if oid not in records_by_oa:
                        records_by_oa[oid] = rec
                    fetched += 1
                out_f.flush()
                cursor = (data.get("meta") or {}).get("next_cursor")
                pages += 1
                time.sleep(0.18)

            query_meta[tag] = {
                "query": query,
                "year_range": [y0, y1],
                "target": target_n,
                "fetched": fetched,
                "pages": pages,
                "done": err_msg is None,
                "error": err_msg,
                "retrieved_at": TODAY,
            }
            seen_queries_path.write_text(json.dumps(query_meta, indent=2))
            print(f"  -> fetched={fetched}, unique_total={len(records_by_oa)}")
    finally:
        out_f.close()

    # Deduplicate by normalized DOI as well (keep highest citation record)
    dedup_rows = []
    seen_doi: dict[str, dict] = {}
    for oid, rec in records_by_oa.items():
        rec_out = dict(rec)
        rec_out["paradigm_tags"] = "|".join(sorted(t for t in tags_by_oa[oid] if t))
        rec_out["paper_id"] = f"oa:{oid}"
        rec_out["source_namespace"] = "antigravity"
        rec_out.pop("paradigm_tag", None)
        doi = rec_out.get("doi")
        if doi:
            if doi in seen_doi:
                # Merge paradigm tags, keep higher citations
                prev = seen_doi[doi]
                merged_tags = sorted(set((prev["paradigm_tags"] + "|" + rec_out["paradigm_tags"]).split("|")))
                if rec_out["cited_by_count"] > prev["cited_by_count"]:
                    rec_out["paradigm_tags"] = "|".join(t for t in merged_tags if t)
                    seen_doi[doi] = rec_out
                else:
                    prev["paradigm_tags"] = "|".join(t for t in merged_tags if t)
            else:
                seen_doi[doi] = rec_out
        else:
            dedup_rows.append(rec_out)
    dedup_rows.extend(seen_doi.values())

    df = pd.DataFrame(dedup_rows)
    df = df.sort_values(["year", "cited_by_count"], ascending=[True, False]).reset_index(drop=True)
    out_parquet = NORM_DIR / "literature_index.parquet"
    df.to_parquet(out_parquet, index=False)

    # Coverage summary
    summary_rows = []
    decade_bins = [(1940, 1969), (1970, 1989), (1990, 1999), (2000, 2009), (2010, 2016), (2017, 2020), (2021, 2023), (2024, 2026)]
    for y0, y1 in decade_bins:
        sub = df[(df["year"] >= y0) & (df["year"] <= y1)]
        summary_rows.append({
            "period": f"{y0}-{y1}",
            "papers_dedup": int(len(sub)),
            "with_doi": int(sub["doi"].notna().sum()),
            "with_venue": int((sub["venue"].fillna("") != "").sum()),
            "median_citations": float(sub["cited_by_count"].median()) if len(sub) else 0.0,
            "total_citations": int(sub["cited_by_count"].sum()),
        })
    pd.DataFrame(summary_rows).to_csv(LIT_DIR / "historical_coverage_summary.csv", index=False)

    # Landmark timeline lookup
    landmarks = []
    for yr, lq in LANDMARK_QUERIES:
        url = (
            f"https://api.openalex.org/works?search={urllib.parse.quote(lq)}"
            f"&sort=relevance_score:desc&per-page=3"
            f"&select=id,doi,title,publication_date,publication_year,cited_by_count,primary_location,authorships"
            f"&mailto={MAILTO}"
        )
        try:
            res = fetch_json(url).get("results") or []
            if res:
                top = res[0]
                rec = parse_work(top, "landmark")
                rec["target_year"] = int(yr)
                rec["query"] = lq
                landmarks.append(rec)
        except Exception as e:
            landmarks.append({"target_year": int(yr), "query": lq, "title": f"ERROR: {e}"})
        time.sleep(0.15)
    landmark_csv = LIT_DIR / "landmark_timeline.csv"
    pd.DataFrame(landmarks).to_csv(landmark_csv, index=False)

    # Update manifest
    append_manifest(
        "Shared-Data/raw/antigravity/openalex_raw_records.jsonl",
        "raw_api_jsonl",
        "https://api.openalex.org/works",
        cache_path,
        "CC0 (OpenAlex metadata)",
        f"27 paradigm queries spanning 1943-2026; raw count={sum(v['fetched'] for v in query_meta.values())}",
    )
    append_manifest(
        "Shared-Data/normalized/antigravity/literature_index.parquet",
        "normalized_parquet",
        "https://api.openalex.org/works",
        out_parquet,
        "CC0 (OpenAlex metadata)",
        f"Deduplicated papers={len(df)}, year span={df['year'].min()}-{df['year'].max()}",
    )
    print(f"[DONE] Total deduplicated papers: {len(df)} | Years: {df['year'].min()}-{df['year'].max()}")
    print(f"       With DOI: {df['doi'].notna().sum()} | With arXiv ID: {df['arxiv_id'].notna().sum()} | Landmarks: {len(landmarks)}")


if __name__ == "__main__":
    main()
