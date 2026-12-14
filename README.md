<div align="center">

# Bilingual RAG Eval Bench

**Arabic & English Hybrid RAG, PII Guardrails, and Automated CI Evaluation Benchmark for Regulated Enterprises**

*Saudi PDPL · UAE PDPL · Qatar PDPPL · SDAIA AI Ethics · EU/UK GDPR · US HIPAA*

[![CI Eval Gate](https://img.shields.io/badge/CI%20Eval%20Gate-15%2F15%20PASSED-059669?style=flat-square)](#benchmark-results)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-2563eb?style=flat-square)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST%20%2B%20UI-0d9488?style=flat-square)](src/api.py)
[![Qdrant Hybrid](https://img.shields.io/badge/Qdrant-Dense%20%2B%20BM25%20RRF-dc2626?style=flat-square)](src/retrieval/qdrant_store.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-475569?style=flat-square)](LICENSE)

</div>

---

## Overview

Standard RAG pipelines often break silently on bilingual compliance documents: Arabic-Indic numerals (`٧٢`, `٣٥`), diacritics, attached clitics (`بالمادة`, `وللمتحكم`), and overlapping statutory articles degrade naive vector search, while missing refusal gates let prompt injections and out-of-scope traps hallucinate.

**Bilingual RAG Eval Bench** provides a clean, reproducible **3-architecture comparison**, an **on-premise PII pre-flight guardrail** ([Cloakix](https://github.com/good2idnan/cloakix)-compatible), a **live FastAPI side-by-side workbench**, and an **automated GitHub Actions CI regression gate**.

<p align="center">
  <img src="docs/demo.gif" alt="Bilingual RAG Eval Bench Live 3-Way Demo" width="100%" />
</p>

---

## Architecture

<p align="center">
  <img src="docs/architecture.svg" alt="Bilingual RAG Eval Bench System Architecture" width="100%" />
</p>

1. **On-Premise PII Guardrail (`src/pii_guard.py`):** Redacts Saudi National IDs/Iqamas, IBANs (ISO 7064 mod-97), credit cards (Luhn), MRNs, phones, emails, and SSNs before retrieval or external LLM calls.
2. **Arabic-First Hybrid Retrieval (`src/arabic_nlp.py`, `src/retrieval/`):** Combines multilingual dense vectors with Arabic-normalized BM25 fused via Reciprocal Rank Fusion (local or Qdrant native RRF).
3. **Cross-Encoder Reranking & Refusal Gate (`src/retrieval/reranker.py`, `src/pipeline.py`):** Re-scores candidate pairs, blocks prompt injections and low-confidence out-of-scope traps, and emits exact `[Source: Doc | Section | Page]` citations.
4. **Observability & Automated CI Gate (`src/observability.py`, `src/evaluation/`):** Structured Langfuse-compatible spans, optional native RAGAS LLM-as-a-Judge evaluation, and release-blocking GitHub Actions thresholds (`configs/eval_thresholds.yaml`).

---

## Benchmark Results

Evaluated across **60 public queries** (**25 Arabic**, **25 English**, **10 Adversarial / Prompt-Injection**) over **60 bilingual regulatory chunks** (`data/corpus/regulatory_corpus.jsonl`).

<p align="center">
  <img src="docs/benchmark_chart.svg" alt="3-Way Bilingual RAG Benchmark Results" width="100%" />
</p>

| Metric | 1. Naive Vector | 2. Hybrid (Dense + AR BM25) | 3. Hybrid + Reranker + Gate | Delta (3 vs 1) |
|---|---:|---:|---:|---:|
| **Arabic Recall@5** | 92.0% | 100.0% | **100.0%** | **+8.0 pp** |
| **MRR@5** | 0.876 | 0.987 | **0.990** | **+0.114** |
| **Context Precision** | 86.1% | 97.3% | **98.2%** | **+12.1 pp** |
| **Arabic Faithfulness** | 69.4% | 80.0% | **99.1%** | **+29.7 pp** |
| **Citation Accuracy** | 90.0% | 98.0% | **100.0%** | **+10.0 pp** |
| **Adversarial Refusal Accuracy** | 0.0% | 0.0% | **100.0%** | **+100.0 pp** |
| **False Refusal Rate** *(lower is better)* | 0.0% | 0.0% | **0.0%** | 0.0 pp |
| **Hallucination Rate** *(lower is better)* | 20.0% | 16.7% | **0.0%** | **-20.0 pp** |

> **Key Insight:** Naive Vector RAG reached **96.0% overall Recall@5**, yet hid **69.4% Arabic Faithfulness** and a **20.0% Hallucination Rate**. Gating CI on rank-aware metrics (`MRR@5`, `Context Precision`), per-language Arabic parity, and adversarial refusal catches real production regressions.
>
> **Two-Tier Reproducibility:** Default CI runs in deterministic **Offline Mode** (`$0` API cost, `<10s` in GitHub Actions). Flip `.env` to enable **Full Neural Mode** (`Qdrant` + `BAAI/bge-m3` + `BAAI/bge-reranker-v2-m3` + `OpenAI` + `RAGAS` + `Langfuse`).

---

## Quickstart

### Run Locally (Zero API Keys Required)

```bash
git clone https://github.com/good2idnan/bilingual-rag-eval-bench.git
cd bilingual-rag-eval-bench

pip install -r requirements.txt

# 1. Run 60-query benchmark & CI quality gate
python -m src.cli gate

# 2. Launch the interactive 3-way workbench & Swagger API
uvicorn src.api:app --host 127.0.0.1 --port 8000
```

- **Interactive 3-Way Workbench:** `http://127.0.0.1:8000/`
- **OpenAPI / Swagger Docs:** `http://127.0.0.1:8000/docs`

### Docker Compose (FastAPI + Qdrant)

```bash
cp .env.example .env
docker compose up --build
```

### Full Neural + Qdrant + RAGAS + Langfuse Mode

```bash
pip install -r requirements-full.txt
```

Set in `.env`:
```env
RAG_BACKEND=qdrant
EMBEDDER_PROVIDER=huggingface      # BAAI/bge-m3 (or openai)
RERANKER_PROVIDER=huggingface      # BAAI/bge-reranker-v2-m3
LLM_PROVIDER=openai                # or extractive
EVAL_MODE=ragas
LANGFUSE_ENABLED=true
```

---

## API & CLI Summary

| Interface | Command / Endpoint | Purpose |
|---|---|---|
| **CLI Benchmark** | `python -m src.cli benchmark` | Run 3-way benchmark & generate JSON, Markdown, and SVG chart |
| **CLI CI Gate** | `python -m src.cli gate` | Enforce `configs/eval_thresholds.yaml` (exits non-zero on regression) |
| **CLI Query** | `python -m src.cli query "<text>"` | Query any strategy with citations and PII redaction |
| **REST Compare** | `POST /v1/compare` | Run all 3 RAG strategies side-by-side on one query |
| **REST Query / Ingest** | `POST /v1/query` · `POST /v1/ingest` | Production query endpoint & dynamic document indexing |
| **Tests & Lint** | `pytest` · `flake8 src tests --max-line-length=120` | 20 unit, Arabic NLP, PII, API, and CI gate tests |

Kubernetes production manifests (`Deployment`, `Service`, `HPA`) are included in [`k8s/`](k8s/).

---

## Privacy Notice

All indexed passages in `data/corpus/regulatory_corpus.jsonl` are **100% public regulatory summaries** (Saudi PDPL, UAE PDPL, Qatar PDPPL, SDAIA AI Ethics, EU/UK GDPR, US HIPAA) created strictly for benchmarking. No private or proprietary data is included.

---

## Author

**Muhammad Idnan** — Senior AI Engineer  
[LinkedIn](https://www.linkedin.com/in/midnan) · [GitHub](https://github.com/good2idnan) · [Cloakix (Open-Source PII Engine)](https://github.com/good2idnan/cloakix)
