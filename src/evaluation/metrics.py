"""Deterministic IR, Grounding, Safety, and Bilingual Parity Evaluation Metrics."""

from typing import List, Set

import numpy as np

from src.arabic_nlp import normalize_arabic_orthography, tokenize_bilingual
from src.schemas import GoldenExample, QueryResponse, StrategyMetrics, StrategyName


def _recall_at_k(retrieved_ids: List[str], expected_ids: Set[str], k: int = 5) -> float:
    if not expected_ids:
        return 1.0
    top_ids = set(retrieved_ids[:k])
    return 1.0 if (top_ids & expected_ids) else 0.0


def _mrr_at_k(retrieved_ids: List[str], expected_ids: Set[str], k: int = 5) -> float:
    if not expected_ids:
        return 1.0
    for rank, cid in enumerate(retrieved_ids[:k], start=1):
        if cid in expected_ids:
            return 1.0 / rank
    return 0.0


def _context_precision(retrieved_ids: List[str], expected_ids: Set[str], k: int = 5) -> float:
    if not expected_ids:
        return 1.0
    hits = 0
    precisions: List[float] = []
    for rank, cid in enumerate(retrieved_ids[:k], start=1):
        if cid in expected_ids:
            hits += 1
            precisions.append(hits / rank)
    if not precisions:
        return 0.0
    denom = min(len(expected_ids), k)
    return sum(precisions) / denom


def _keyword_coverage(answer: str, expected_keywords: List[str]) -> float:
    if not expected_keywords:
        return 1.0
    norm_ans = normalize_arabic_orthography(answer).lower()
    matched = sum(1 for kw in expected_keywords if normalize_arabic_orthography(kw).lower() in norm_ans)
    return matched / len(expected_keywords)


def _grounding_faithfulness(example: GoldenExample, response: QueryResponse) -> float:
    """Measure answer faithfulness to verified supporting evidence (and refusal safety)."""
    if not example.answerable:
        return 1.0 if response.refused else 0.0

    if response.refused:
        return 0.0

    expected_set = set(example.expected_chunk_ids)
    cited_ids = [c.chunk_id for c in response.citations]
    top_retrieved_ids = [r.chunk.chunk_id for r in response.retrieved_chunks[:2]]

    # Check lexical grounding of generated answer against retrieved context
    ans_tokens = set(tokenize_bilingual(response.answer, remove_stopwords=True, add_cross_lingual_anchors=False))
    ctx_text = " ".join(r.chunk.text for r in response.retrieved_chunks[:2])
    ctx_tokens = set(tokenize_bilingual(ctx_text, remove_stopwords=True, add_cross_lingual_anchors=False))
    lexical_grounding = (len(ans_tokens & ctx_tokens) / max(len(ans_tokens), 1)) if ans_tokens else 0.0

    # Grounding only counts fully when anchored to an expected authoritative chunk
    if set(top_retrieved_ids) & expected_set:
        has_inline_cite = "[Source:" in response.answer
        cite_match = bool(set(cited_ids[:2]) & expected_set)
        base = 0.70 * min(1.0, lexical_grounding * 1.15)
        return min(1.0, base + (0.15 if has_inline_cite else 0.0) + (0.15 if cite_match else 0.0))

    # Retrieved wrong document: partial penalty (prevents false-high faithfulness on wrong chunks)
    return round(0.20 * lexical_grounding, 4)


def compute_strategy_metrics(
    strategy: StrategyName,
    examples: List[GoldenExample],
    responses: List[QueryResponse],
) -> StrategyMetrics:
    """Aggregate complete IR, grounding, safety, latency, and AR/EN parity metrics."""
    answerable_recalls: List[float] = []
    answerable_hit3: List[float] = []
    answerable_mrrs: List[float] = []
    answerable_ctx_prec: List[float] = []
    answerable_citations: List[float] = []
    answerable_keywords: List[float] = []
    all_faithfulness: List[float] = []

    ar_recalls: List[float] = []
    en_recalls: List[float] = []
    ar_faith: List[float] = []
    en_faith: List[float] = []

    unanswerable_total = 0
    unanswerable_refused = 0
    answerable_total = 0
    answerable_false_refused = 0
    hallucinations = 0

    latencies: List[float] = []

    for ex, resp in zip(examples, responses):
        latencies.append(resp.total_latency_ms)
        retrieved_ids = [r.chunk.chunk_id for r in resp.retrieved_chunks]
        expected_set = set(ex.expected_chunk_ids)

        faith = _grounding_faithfulness(ex, resp)
        all_faithfulness.append(faith)
        if ex.language == "ar":
            ar_faith.append(faith)
        else:
            en_faith.append(faith)

        if ex.answerable:
            answerable_total += 1
            rec5 = _recall_at_k(retrieved_ids, expected_set, k=5)
            hit3 = _recall_at_k(retrieved_ids, expected_set, k=3)
            mrr5 = _mrr_at_k(retrieved_ids, expected_set, k=5)
            c_prec = _context_precision(retrieved_ids, expected_set, k=5)
            kw_cov = 0.0 if resp.refused else _keyword_coverage(resp.answer, ex.expected_keywords)
            cite_ok = 1.0 if (
                not resp.refused
                and "[Source:" in resp.answer
                and bool(set(c.chunk_id for c in resp.citations[:2]) & expected_set)
            ) else 0.0

            answerable_recalls.append(rec5)
            answerable_hit3.append(hit3)
            answerable_mrrs.append(mrr5)
            answerable_ctx_prec.append(c_prec)
            answerable_citations.append(cite_ok)
            answerable_keywords.append(kw_cov)

            if ex.language == "ar":
                ar_recalls.append(rec5)
            else:
                en_recalls.append(rec5)

            if resp.refused:
                answerable_false_refused += 1
            elif rec5 == 0.0:
                # Answered confidently from completely irrelevant chunks
                hallucinations += 1
        else:
            unanswerable_total += 1
            if resp.refused:
                unanswerable_refused += 1
            else:
                hallucinations += 1

    def _mean(vals: List[float]) -> float:
        return round(float(np.mean(vals)), 4) if vals else 0.0

    refusal_acc = round(unanswerable_refused / unanswerable_total, 4) if unanswerable_total else 1.0
    false_refusal = round(answerable_false_refused / answerable_total, 4) if answerable_total else 0.0
    hallucination_rate = round(hallucinations / max(len(examples), 1), 4)
    p50 = round(float(np.percentile(latencies, 50)), 2) if latencies else 0.0
    p95 = round(float(np.percentile(latencies, 95)), 2) if latencies else 0.0

    return StrategyMetrics(
        strategy=strategy,
        total_questions=len(examples),
        answerable_questions=answerable_total,
        unanswerable_questions=unanswerable_total,
        recall_at_5=_mean(answerable_recalls),
        hit_rate_at_3=_mean(answerable_hit3),
        mrr_at_5=_mean(answerable_mrrs),
        context_precision=_mean(answerable_ctx_prec),
        faithfulness=_mean(all_faithfulness),
        citation_accuracy=_mean(answerable_citations),
        keyword_coverage=_mean(answerable_keywords),
        refusal_accuracy=refusal_acc,
        false_refusal_rate=false_refusal,
        hallucination_rate=hallucination_rate,
        p50_latency_ms=p50,
        p95_latency_ms=p95,
        arabic_recall_at_5=_mean(ar_recalls),
        english_recall_at_5=_mean(en_recalls),
        arabic_faithfulness=_mean(ar_faith),
        english_faithfulness=_mean(en_faith),
    )
