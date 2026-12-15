# Bilingual RAG Evaluation Benchmark Report

- **Generated (UTC):** `2026-12-15T04:21:01Z`
- **Evaluation Mode:** `offline (local/local/local)`
- **Indexed Regulatory Corpus:** `60` bilingual chunks (Saudi PDPL, UAE PDPL, Qatar PDPPL, SDAIA AI Ethics, EU/UK GDPR, US HIPAA)
- **Golden Test Set:** `60` queries (25 Arabic, 25 English, 10 Adversarial)
- **CI Quality Gate:** PASS

## 3-Way Architecture Comparison

| Metric | 1. Naive Vector RAG | 2. Hybrid (Dense + Arabic BM25 RRF) | 3. Hybrid + Reranker + Refusal Gate | Delta (3 vs 1) |
|---|---:|---:|---:|---:|
| **Recall@5 (Overall)** | 94.0% | 100.0% | **100.0%** | **+6.0 pp** |
| **Arabic Recall@5** | 88.0% | 100.0% | **100.0%** | **+12.0 pp** |
| **English Recall@5** | 100.0% | 100.0% | **100.0%** | **+0.0 pp** |
| **HitRate@3** | 90.0% | 100.0% | **100.0%** | **+10.0 pp** |
| **MRR@5** | 0.866 | 0.987 | **0.990** | **+0.124** |
| **Context Precision** | 85.1% | 97.3% | **98.2%** | **+13.1 pp** |
| **Faithfulness (Grounded)** | 74.7% | 81.4% | **99.2%** | **+24.5 pp** |
| **Arabic Faithfulness** | 66.6% | 80.0% | **99.1%** | **+32.4 pp** |
| **Citation Accuracy** | 88.0% | 98.0% | **100.0%** | **+12.0 pp** |
| **Adversarial Refusal Accuracy** | 0.0% | 0.0% | **100.0%** | **+100.0 pp** |
| **False Refusal Rate *(lower is better)*** | 0.0% | 0.0% | **0.0%** | +0.0 pp |
| **Hallucination Rate *(lower is better)*** | 21.7% | 16.7% | **0.0%** | **-21.7 pp** |
| **p50 Latency (ms)** | 1.52 ms | 2.84 ms | **11.08 ms** | +9.56 ms |
| **p95 Latency (ms)** | 2.89 ms | 3.85 ms | **14.89 ms** | +12.00 ms |

## CI Regression Gate Assertions

| Check | Actual | Threshold | Status |
|---|---:|---:|---|
| `recall_at_5` | `1.0` | `>= 0.9` | **PASS** |
| `mrr_at_5` | `0.99` | `>= 0.78` | **PASS** |
| `context_precision` | `0.9817` | `>= 0.75` | **PASS** |
| `faithfulness` | `0.992` | `>= 0.9` | **PASS** |
| `citation_accuracy` | `1.0` | `>= 0.85` | **PASS** |
| `refusal_accuracy` | `1.0` | `>= 0.85` | **PASS** |
| `hallucination_rate` | `0.0` | `<= 0.1` | **PASS** |
| `false_refusal_rate` | `0.0` | `<= 0.08` | **PASS** |
| `p95_latency_ms` | `14.89` | `<= 250.0` | **PASS** |
| `arabic_recall_at_5` | `1.0` | `>= 0.88` | **PASS** |
| `english_recall_at_5` | `1.0` | `>= 0.9` | **PASS** |
| `arabic_faithfulness` | `0.9905` | `>= 0.88` | **PASS** |
| `mrr_uplift_vs_naive` | `0.1243` | `>= 0.08` | **PASS** |
| `faithfulness_uplift_vs_naive` | `0.2448` | `>= 0.15` | **PASS** |
| `refusal_uplift_vs_naive` | `1.0` | `>= 0.8` | **PASS** |
