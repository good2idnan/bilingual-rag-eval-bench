"""Automated evaluation harness & CI quality gate regression tests."""

from src.evaluation.runner import run_benchmark


def test_full_60_question_benchmark_passes_ci_gate() -> None:
    report = run_benchmark()
    assert report.dataset_size == 60
    assert report.corpus_chunks >= 40

    naive = report.strategies["naive_vector"]
    prod = report.strategies["hybrid_rerank_gated"]

    # Production architecture must strictly beat Naive Vector on recall, faithfulness & safety
    assert prod.recall_at_5 > naive.recall_at_5
    assert prod.arabic_recall_at_5 > naive.arabic_recall_at_5
    assert prod.refusal_accuracy > naive.refusal_accuracy
    assert prod.hallucination_rate < naive.hallucination_rate
    assert report.ci_gate_passed is True, f"Failed CI checks: {[c for c in report.ci_gate_checks if not c.passed]}"
