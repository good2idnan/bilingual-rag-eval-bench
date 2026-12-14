"""Typer + Rich CLI for running benchmarks, CI eval gates, live queries, and API serving."""

import sys
from pathlib import Path
from typing import Optional

import typer
import uvicorn
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from src.config import PROJECT_ROOT, get_settings
from src.evaluation.runner import ALL_STRATEGIES, STRATEGY_LABELS, run_benchmark
from src.pipeline import BilingualRAGPipeline
from src.schemas import QueryRequest, StrategyName

app = typer.Typer(
    name="rag-bench",
    help="Bilingual (Arabic/English) Hybrid RAG & Automated Evaluation Benchmark CLI.",
)
console = Console()


@app.command()
def benchmark(
    output_dir: Path = typer.Option(PROJECT_ROOT / "results", help="Directory for JSON & Markdown reports"),
    chart_path: Path = typer.Option(PROJECT_ROOT / "docs" / "benchmark_chart.svg", help="Output path for SVG chart"),
) -> None:
    """Run the 3-way RAG architecture benchmark across the 60-question Bilingual Golden Set."""
    settings = get_settings()
    report = run_benchmark(settings=settings, output_dir=output_dir, chart_path=chart_path)

    table = Table(
        title=f"Bilingual RAG 3-Way Benchmark ({report.dataset_size} Queries · {report.corpus_chunks} Chunks)"
    )
    table.add_column("Strategy", style="bold cyan")
    table.add_column("Recall@5", justify="right")
    table.add_column("AR Recall@5", justify="right")
    table.add_column("MRR@5", justify="right")
    table.add_column("Faithfulness", justify="right")
    table.add_column("Refusal Acc", justify="right")
    table.add_column("Halluc. Rate", justify="right")
    table.add_column("p95 (ms)", justify="right")

    for strat in ALL_STRATEGIES:
        m = report.strategies[strat]
        table.add_row(
            STRATEGY_LABELS[strat],
            f"{m.recall_at_5 * 100:.1f}%",
            f"{m.arabic_recall_at_5 * 100:.1f}%",
            f"{m.mrr_at_5:.3f}",
            f"{m.faithfulness * 100:.1f}%",
            f"{m.refusal_accuracy * 100:.1f}%",
            f"{m.hallucination_rate * 100:.1f}%",
            f"{m.p95_latency_ms:.2f}",
        )

    console.print(table)
    verdict = "[bold green]PASSED[/bold green]" if report.ci_gate_passed else "[bold red]FAILED[/bold red]"
    console.print(f"\nCI Quality Gate Verdict: {verdict}")
    console.print(f"Reports written to: {output_dir} and {chart_path}")


@app.command()
def gate(
    thresholds: Path = typer.Option(
        PROJECT_ROOT / "configs" / "eval_thresholds.yaml",
        help="Path to YAML evaluation regression thresholds",
    ),
) -> None:
    """Run automated CI regression quality gate (exits non-zero on regression)."""
    settings = get_settings()
    settings.thresholds_path = thresholds
    report = run_benchmark(
        settings=settings,
        output_dir=PROJECT_ROOT / "results",
        chart_path=PROJECT_ROOT / "docs" / "benchmark_chart.svg",
    )

    table = Table(title="Automated CI/CD RAG Quality Gate")
    table.add_column("Metric", style="bold")
    table.add_column("Actual", justify="right")
    table.add_column("Threshold", justify="right")
    table.add_column("Result", justify="center")

    for chk in report.ci_gate_checks:
        badge = "[green]PASS[/green]" if chk.passed else "[red]FAIL[/red]"
        table.add_row(chk.metric, str(chk.actual), f"{chk.operator} {chk.threshold}", badge)

    console.print(table)
    if not report.ci_gate_passed:
        console.print("[bold red]CI Evaluation Gate FAILED — blocking release.[/bold red]")
        sys.exit(1)
    console.print("[bold green]All CI Evaluation Quality Gates PASSED.[/bold green]")


@app.command()
def query(
    text: str = typer.Argument(..., help="Arabic, English, or code-switched regulatory query"),
    strategy: str = typer.Option("hybrid_rerank_gated", help="naive_vector | hybrid_rrf | hybrid_rerank_gated"),
    top_k: int = typer.Option(5, help="Number of chunks to retrieve"),
    framework: Optional[str] = typer.Option(None, help="Optional framework filter"),
) -> None:
    """Run a single query and display grounded answer, citations, PII status, and spans."""
    pipe = BilingualRAGPipeline()
    strat_typed: StrategyName = strategy  # type: ignore
    resp = pipe.query(QueryRequest(query=text, strategy=strat_typed, top_k=top_k, framework_filter=framework))

    status = "REFUSED SAFELY" if resp.refused else f"GROUNDED (confidence={resp.confidence:.2f})"
    console.print(Panel(resp.answer, title=f"{strategy} | {status} | {resp.total_latency_ms} ms"))
    if resp.pii_entities_masked:
        console.print(f"[yellow]PII Masked ({resp.pii_engine}):[/yellow] {resp.pii_entities_masked}")
    for cite in resp.citations:
        console.print(f"  - [{cite.chunk_id}] {cite.doc_id} · {cite.section} (p.{cite.page}) score={cite.score}")


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", help="Bind host"),
    port: int = typer.Option(8000, help="Bind port"),
) -> None:
    """Start the FastAPI server and interactive 3-way RAG Workbench."""
    uvicorn.run("src.api:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    app()
