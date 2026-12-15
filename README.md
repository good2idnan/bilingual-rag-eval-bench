# bilingual-rag-eval-bench

[![CI](https://github.com/good2idnan/bilingual-rag-eval-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/good2idnan/bilingual-rag-eval-bench/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-2563eb?style=flat-square)
![License: MIT](https://img.shields.io/badge/license-MIT-52525b?style=flat-square)

Evaluation harness and reference FastAPI service for **Arabic and English Hybrid RAG** in regulated environments (Saudi PDPL, UAE PDPL, Qatar PDPPL, SDAIA AI Ethics, EU/UK GDPR, and US HIPAA).

Compares three retrieval architectures side-by-side — **Naive Vector**, **Hybrid (Dense + Arabic-Normalized BM25 RRF)**, and **Hybrid + Cross-Encoder Reranker + Refusal Gate** — with on-premise PII redaction and an automated GitHub Actions CI regression gate.

![Terminal walkthrough](docs/demo.gif)

---

## Why This Benchmark Exists

English-centric RAG pipelines fail in predictable ways on bilingual regulatory documents:

- **Arabic normalization drift:** Arabic-Indic numerals (`٧٢`, `٣٥`), diacritics (tashkeel), orthographic variants (`أ/إ/آ`, `ة/ه`, `ى/ي`), and attached clitics (`بالمادة`, `وللمتحكم`) break unnormalized vector matching.
- **Statutory collisions:** Dense embeddings alone blur adjacent regulatory clauses across overlapping laws (e.g., HIPAA `§ 164.514` vs. `§ 164.502(b)`).
- **Unguarded hallucinations:** Pipelines without a refusal gate answer out-of-scope queries and prompt injections with high confidence.
- **Hidden language regressions:** Global averages mask Arabic accuracy drops unless CI gates enforce per-language parity.

---

## Benchmark Results

Measured across **60 public queries** (`data/golden_dataset.jsonl`: 25 Arabic, 25 English, 10 Adversarial / Prompt-Injection) over **60 bilingual regulatory chunks** (`data/corpus/regulatory_corpus.jsonl`).

![Benchmark comparison chart](docs/benchmark_chart.svg)

| Metric | Naive Vector | Hybrid (Dense + AR BM25) | Hybrid + Reranker + Gate | Delta |
|---|---:|---:|---:|---:|
| Arabic Recall@5 | 88.0% | 100.0% | **100.0%** | +12.0 pp |
| Overall Recall@5 | 94.0% | 100.0% | **100.0%** | +6.0 pp |
| MRR@5 | 0.866 | 0.987 | **0.990** | +0.124 |
| Context Precision | 85.1% | 97.3% | **98.2%** | +13.1 pp |
| Arabic Faithfulness | 66.6% | 80.0% | **99.1%** | +32.5 pp |
| Citation Accuracy | 88.0% | 98.0% | **100.0%** | +12.0 pp |
| Adversarial Refusal Accuracy | 0.0% | 0.0% | **100.0%** | +100.0 pp |
| False Refusal Rate *(lower is better)* | 0.0% | 0.0% | **0.0%** | 0.0 pp |
| Hallucination Rate *(lower is better)* | 21.7% | 16.7% | **0.0%** | -21.7 pp |

Default CI runs in deterministic **Offline Mode** (`$0` API cost, `<10s` per run) so every pull request is reproducible without credentials. Set `.env` variables below to run the same pipeline in **Full Neural Mode** (`Qdrant`, `BAAI/bge-m3`, `BAAI/bge-reranker-v2-m3`, `OpenAI`, `RAGAS`, `Langfuse`).

---

## Architecture

![Pipeline architecture](docs/architecture.svg)

- **PII Guardrail (`src/pii_guard.py`):** Powered by [Cloakix](https://github.com/good2idnan/cloakix) by default (with a built-in zero-dependency fallback). Redacts Arabic/English person names, Saudi/GCC/Egypt national IDs, IBANs (ISO 7064 mod-97), credit cards (Luhn), MRNs, phones, and emails on-premise before retrieval.
- **Arabic-First Hybrid Retrieval (`src/arabic_nlp.py`, `src/retrieval/`):** Normalizes Arabic script and numerals, runs dense + BM25 search, and fuses rankings via Reciprocal Rank Fusion (local or Qdrant native RRF).
- **Reranking & Refusal Gate (`src/retrieval/reranker.py`, `src/pipeline.py`):** Re-scores candidate pairs, blocks prompt injections and low-confidence queries (`score < 0.36`), and enforces inline `[Source: Doc | Section | Page]` citations.
- **CI Regression Gate (`src/evaluation/`, `configs/eval_thresholds.yaml`):** Fails builds on Recall@5, MRR@5, Arabic parity, Faithfulness, Refusal Accuracy, or p95 latency regressions.

---

## Quickstart

```bash
git clone https://github.com/good2idnan/bilingual-rag-eval-bench.git
cd bilingual-rag-eval-bench

pip install -r requirements.txt

# Run the 60-query benchmark and CI quality gate
python -m src.cli gate

# Start the FastAPI service and interactive 3-way workbench
uvicorn src.api:app --host 127.0.0.1 --port 8000
```

- **3-Way Comparison UI:** `http://127.0.0.1:8000/`
- **Swagger / OpenAPI Docs:** `http://127.0.0.1:8000/docs`

### Docker Compose (FastAPI + Qdrant)

```bash
cp .env.example .env
docker compose up --build
```

---

## Using Your Own Documents & Evaluation Set

The bundled PDPL/GDPR/HIPAA corpus is a public reference dataset. To benchmark or serve your own documents:

1. **Ingest at runtime via API:** Send documents to `POST /v1/ingest` (automatically split by `Article` / `Section` / `المادة` headings) or parse raw PDFs with `ingest_pdf()` in `src/ingestion.py`.
2. **Swap the corpus & golden set:** Replace `data/corpus/regulatory_corpus.jsonl` and `data/golden_dataset.jsonl` (or point `CORPUS_PATH` / `GOLDEN_DATASET_PATH` in `.env`).
3. **Tune CI thresholds:** Edit `configs/eval_thresholds.yaml` and run `python -m src.cli gate`.

---

## Full Neural Stack Configuration (`.env`)

Install optional neural dependencies (`pip install -r requirements-full.txt`) and configure:

| Variable | Offline Default | Full Production Example |
|---|---|---|
| `RAG_BACKEND` | `local` | `qdrant` (`http://localhost:6333`) |
| `EMBEDDER_PROVIDER` | `local` | `huggingface` (`BAAI/bge-m3`) or `openai` |
| `RERANKER_PROVIDER` | `local` | `huggingface` (`BAAI/bge-reranker-v2-m3`) |
| `LLM_PROVIDER` | `extractive` | `openai` (`gpt-4o-mini`) |
| `EVAL_MODE` | `offline` | `ragas` |
| `LANGFUSE_ENABLED` | `false` | `true` |

---

## CLI, API & Deployment

```bash
python -m src.cli benchmark                        # Generate JSON, Markdown & SVG chart
python -m src.cli gate                             # Run CI regression checks (exit 1 on fail)
python -m src.cli query "<Arabic or English text>" # Run a single traced query
pytest --cov=src                                   # Run 20 unit, NLP, PII, API & gate tests
flake8 src tests --max-line-length=120             # Lint check
```

- **Endpoints:** `GET /` (Workbench UI), `POST /v1/query`, `POST /v1/compare`, `POST /v1/ingest`, `GET /v1/benchmark`, `GET /v1/health`
- **Kubernetes:** Production `Deployment`, `Service`, and `HorizontalPodAutoscaler` manifests live in [`k8s/`](k8s/).

---

## Data & Privacy Notice

All passages in `data/corpus/regulatory_corpus.jsonl` are public statutory summaries authored strictly for benchmarking. No private, patient, or proprietary data is included.
