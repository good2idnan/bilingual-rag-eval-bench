"""Optional Native RAGAS (LLM-as-a-Judge) Evaluation Adapter.

When `EVAL_MODE=ragas` and `ragas` + `OPENAI_API_KEY` are configured, runs
official RAGAS metrics (Faithfulness, Answer Relevancy, Context Precision,
Context Recall) over the retrieved outputs from any benchmark strategy.
"""

from typing import Any, Dict, List

from src.schemas import GoldenExample, QueryResponse


def run_ragas_evaluation(
    examples: List[GoldenExample],
    responses: List[QueryResponse],
) -> Dict[str, Any]:
    """Execute native RAGAS evaluation over answerable golden examples."""
    try:
        from datasets import Dataset  # type: ignore
        from ragas import evaluate  # type: ignore
        from ragas.metrics import (  # type: ignore
            answer_relevancy,
            context_precision,
            context_recall,
            faithfulness,
        )
    except ImportError as exc:
        raise ImportError(
            "Native RAGAS evaluation requires optional dependencies. "
            "Install with: pip install -r requirements-full.txt"
        ) from exc

    rows = []
    for ex, resp in zip(examples, responses):
        if not ex.answerable:
            continue
        rows.append(
            {
                "question": ex.query,
                "answer": resp.answer,
                "contexts": [r.chunk.text for r in resp.retrieved_chunks[:3]],
                "ground_truth": ex.reference_answer,
            }
        )

    dataset = Dataset.from_list(rows)
    result = evaluate(
        dataset=dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
    )
    return dict(result)
