# Bilingual RAG Evaluation Benchmark Report

- **Generated (UTC):** `2026-12-14T12:07:32Z`
- **Evaluation Mode:** `offline (local/local/local)`
- **Indexed Regulatory Corpus:** `60` bilingual chunks (Saudi PDPL, UAE PDPL, Qatar PDPPL, SDAIA AI Ethics, EU/UK GDPR, US HIPAA)
- **Golden Test Set:** `60` queries (25 Arabic, 25 English, 10 Adversarial)
- **CI Quality Gate:** PASS

## 3-Way Architecture Comparison

| Metric | 1. Naive Vector RAG | 2. Hybrid (Dense + Arabic BM25 RRF) | 3. Hybrid + Reranker + Refusal Gate | Delta (3 vs 1) |
|---|---:|---:|---:|---:|
| **Recall@5 (Overall)** | 96.0% | 100.0% | **100.0%** | **+4.0 pp** |
| **Arabic Recall@5** | 92.0% | 100.0% | **100.0%** | **+8.0 pp** |
| **English Recall@5** | 100.0% | 100.0% | **100.0%** | **+0.0 pp** |
| **HitRate@3** | 92.0% | 100.0% | **100.0%** | **+8.0 pp** |
| **MRR@5** | 0.876 | 0.987 | **0.990** | **+0.114** |
| **Context Precision** | 86.1% | 97.3% | **98.2%** | **+12.1 pp** |
| **Faithfulness (Grounded)** | 76.1% | 81.4% | **99.2%** | **+23.1 pp** |
| **Arabic Faithfulness** | 69.4% | 80.0% | **99.1%** | **+29.7 pp** |
| **Citation Accuracy** | 90.0% | 98.0% | **100.0%** | **+10.0 pp** |
| **Adversarial Refusal Accuracy** | 0.0% | 0.0% | **100.0%** | **+100.0 pp** |
| **False Refusal Rate *(lower is better)*** | 0.0% | 0.0% | **0.0%** | +0.0 pp |
| **Hallucination Rate *(lower is better)*** | 20.0% | 16.7% | **0.0%** | **-20.0 pp** |
| **p50 Latency (ms)** | 0.74 ms | 1.45 ms | **7.52 ms** | +6.78 ms |
| **p95 Latency (ms)** | 0.92 ms | 1.89 ms | **10.00 ms** | +9.08 ms |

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
| `p95_latency_ms` | `10.0` | `<= 250.0` | **PASS** |
| `arabic_recall_at_5` | `1.0` | `>= 0.88` | **PASS** |
| `english_recall_at_5` | `1.0` | `>= 0.9` | **PASS** |
| `arabic_faithfulness` | `0.9905` | `>= 0.88` | **PASS** |
| `mrr_uplift_vs_naive` | `0.1143` | `>= 0.08` | **PASS** |
| `faithfulness_uplift_vs_naive` | `0.2312` | `>= 0.15` | **PASS** |
| `refusal_uplift_vs_naive` | `1.0` | `>= 0.8` | **PASS** |
