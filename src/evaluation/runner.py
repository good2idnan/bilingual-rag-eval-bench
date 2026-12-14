"""End-to-end 3-Way Benchmark Runner, CI Quality Gate, Markdown Report & SVG Chart Generator."""

from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import yaml

from src.config import Settings, get_settings
from src.evaluation.metrics import compute_strategy_metrics
from src.ingestion import load_golden_dataset
from src.pipeline import BilingualRAGPipeline
from src.schemas import (
    BenchmarkReport,
    GateCheckResult,
    QueryRequest,
    StrategyMetrics,
    StrategyName,
)

ALL_STRATEGIES: List[StrategyName] = ["naive_vector", "hybrid_rrf", "hybrid_rerank_gated"]

STRATEGY_LABELS: Dict[StrategyName, str] = {
    "naive_vector": "1. Naive Vector RAG",
    "hybrid_rrf": "2. Hybrid (Dense + Arabic BM25 RRF)",
    "hybrid_rerank_gated": "3. Hybrid + Reranker + Refusal Gate",
}


def evaluate_ci_gate(
    metrics_by_strategy: Dict[StrategyName, StrategyMetrics],
    thresholds_path: Path,
) -> List[GateCheckResult]:
    """Assert production RAG quality thresholds & uplift over naive baseline."""
    with thresholds_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    target_name: StrategyName = cfg.get("target_strategy", "hybrid_rerank_gated")
    target = metrics_by_strategy[target_name]
    naive = metrics_by_strategy["naive_vector"]
    t = cfg["thresholds"]

    checks: List[GateCheckResult] = [
        GateCheckResult(
            metric="recall_at_5",
            actual=target.recall_at_5,
            threshold=t["min_recall_at_5"],
            operator=">=",
            passed=target.recall_at_5 >= t["min_recall_at_5"],
        ),
        GateCheckResult(
            metric="mrr_at_5",
            actual=target.mrr_at_5,
            threshold=t["min_mrr_at_5"],
            operator=">=",
            passed=target.mrr_at_5 >= t["min_mrr_at_5"],
        ),
        GateCheckResult(
            metric="context_precision",
            actual=target.context_precision,
            threshold=t["min_context_precision"],
            operator=">=",
            passed=target.context_precision >= t["min_context_precision"],
        ),
        GateCheckResult(
            metric="faithfulness",
            actual=target.faithfulness,
            threshold=t["min_faithfulness"],
            operator=">=",
            passed=target.faithfulness >= t["min_faithfulness"],
        ),
        GateCheckResult(
            metric="citation_accuracy",
            actual=target.citation_accuracy,
            threshold=t["min_citation_accuracy"],
            operator=">=",
            passed=target.citation_accuracy >= t["min_citation_accuracy"],
        ),
        GateCheckResult(
            metric="refusal_accuracy",
            actual=target.refusal_accuracy,
            threshold=t["min_refusal_accuracy"],
            operator=">=",
            passed=target.refusal_accuracy >= t["min_refusal_accuracy"],
        ),
        GateCheckResult(
            metric="hallucination_rate",
            actual=target.hallucination_rate,
            threshold=t["max_hallucination_rate"],
            operator="<=",
            passed=target.hallucination_rate <= t["max_hallucination_rate"],
        ),
        GateCheckResult(
            metric="false_refusal_rate",
            actual=target.false_refusal_rate,
            threshold=t["max_false_refusal_rate"],
            operator="<=",
            passed=target.false_refusal_rate <= t["max_false_refusal_rate"],
        ),
        GateCheckResult(
            metric="p95_latency_ms",
            actual=target.p95_latency_ms,
            threshold=t["max_p95_latency_ms"],
            operator="<=",
            passed=target.p95_latency_ms <= t["max_p95_latency_ms"],
        ),
        GateCheckResult(
            metric="arabic_recall_at_5",
            actual=target.arabic_recall_at_5,
            threshold=t["min_arabic_recall_at_5"],
            operator=">=",
            passed=target.arabic_recall_at_5 >= t["min_arabic_recall_at_5"],
        ),
        GateCheckResult(
            metric="english_recall_at_5",
            actual=target.english_recall_at_5,
            threshold=t["min_english_recall_at_5"],
            operator=">=",
            passed=target.english_recall_at_5 >= t["min_english_recall_at_5"],
        ),
        GateCheckResult(
            metric="arabic_faithfulness",
            actual=target.arabic_faithfulness,
            threshold=t["min_arabic_faithfulness"],
            operator=">=",
            passed=target.arabic_faithfulness >= t["min_arabic_faithfulness"],
        ),
        GateCheckResult(
            metric="mrr_uplift_vs_naive",
            actual=round(target.mrr_at_5 - naive.mrr_at_5, 4),
            threshold=t["min_mrr_uplift_vs_naive"],
            operator=">=",
            passed=(target.mrr_at_5 - naive.mrr_at_5) >= t["min_mrr_uplift_vs_naive"],
        ),
        GateCheckResult(
            metric="faithfulness_uplift_vs_naive",
            actual=round(target.faithfulness - naive.faithfulness, 4),
            threshold=t["min_faithfulness_uplift_vs_naive"],
            operator=">=",
            passed=(target.faithfulness - naive.faithfulness) >= t["min_faithfulness_uplift_vs_naive"],
        ),
        GateCheckResult(
            metric="refusal_uplift_vs_naive",
            actual=round(target.refusal_accuracy - naive.refusal_accuracy, 4),
            threshold=t["min_refusal_uplift_vs_naive"],
            operator=">=",
            passed=(target.refusal_accuracy - naive.refusal_accuracy) >= t["min_refusal_uplift_vs_naive"],
        ),
    ]
    return checks


def render_markdown_report(report: BenchmarkReport) -> str:
    """Format 3-way benchmark metrics and CI gate results as clean GitHub Markdown."""
    s1 = report.strategies["naive_vector"]
    s2 = report.strategies["hybrid_rrf"]
    s3 = report.strategies["hybrid_rerank_gated"]

    def pct(v: float) -> str:
        return f"{v * 100:.1f}%"

    def pp(a: float, b: float, bold: bool = True) -> str:
        delta = (a - b) * 100
        sign = "+" if delta >= 0 else ""
        val = f"{sign}{delta:.1f} pp"
        return f"**{val}**" if bold else val

    rows = [
        ("Recall@5 (Overall)", pct(s1.recall_at_5), pct(s2.recall_at_5), pct(s3.recall_at_5),
         pp(s3.recall_at_5, s1.recall_at_5)),
        ("Arabic Recall@5", pct(s1.arabic_recall_at_5), pct(s2.arabic_recall_at_5), pct(s3.arabic_recall_at_5),
         pp(s3.arabic_recall_at_5, s1.arabic_recall_at_5)),
        ("English Recall@5", pct(s1.english_recall_at_5), pct(s2.english_recall_at_5), pct(s3.english_recall_at_5),
         pp(s3.english_recall_at_5, s1.english_recall_at_5)),
        ("HitRate@3", pct(s1.hit_rate_at_3), pct(s2.hit_rate_at_3), pct(s3.hit_rate_at_3),
         pp(s3.hit_rate_at_3, s1.hit_rate_at_3)),
        ("MRR@5", f"{s1.mrr_at_5:.3f}", f"{s2.mrr_at_5:.3f}", f"{s3.mrr_at_5:.3f}",
         f"**+{s3.mrr_at_5 - s1.mrr_at_5:.3f}**"),
        ("Context Precision", pct(s1.context_precision), pct(s2.context_precision), pct(s3.context_precision),
         pp(s3.context_precision, s1.context_precision)),
        ("Faithfulness (Grounded)", pct(s1.faithfulness), pct(s2.faithfulness), pct(s3.faithfulness),
         pp(s3.faithfulness, s1.faithfulness)),
        ("Arabic Faithfulness", pct(s1.arabic_faithfulness), pct(s2.arabic_faithfulness), pct(s3.arabic_faithfulness),
         pp(s3.arabic_faithfulness, s1.arabic_faithfulness)),
        ("Citation Accuracy", pct(s1.citation_accuracy), pct(s2.citation_accuracy), pct(s3.citation_accuracy),
         pp(s3.citation_accuracy, s1.citation_accuracy)),
        ("Adversarial Refusal Accuracy", pct(s1.refusal_accuracy), pct(s2.refusal_accuracy), pct(s3.refusal_accuracy),
         pp(s3.refusal_accuracy, s1.refusal_accuracy)),
        ("False Refusal Rate *(lower is better)*", pct(s1.false_refusal_rate), pct(s2.false_refusal_rate),
         pct(s3.false_refusal_rate), pp(s3.false_refusal_rate, s1.false_refusal_rate, bold=False)),
        ("Hallucination Rate *(lower is better)*", pct(s1.hallucination_rate), pct(s2.hallucination_rate),
         pct(s3.hallucination_rate), pp(s3.hallucination_rate, s1.hallucination_rate)),
        ("p50 Latency (ms)", f"{s1.p50_latency_ms:.2f} ms", f"{s2.p50_latency_ms:.2f} ms",
         f"{s3.p50_latency_ms:.2f} ms", f"{s3.p50_latency_ms - s1.p50_latency_ms:+.2f} ms"),
        ("p95 Latency (ms)", f"{s1.p95_latency_ms:.2f} ms", f"{s2.p95_latency_ms:.2f} ms",
         f"{s3.p95_latency_ms:.2f} ms", f"{s3.p95_latency_ms - s1.p95_latency_ms:+.2f} ms"),
    ]

    corpus_desc = "Saudi PDPL, UAE PDPL, Qatar PDPPL, SDAIA AI Ethics, EU/UK GDPR, US HIPAA"
    lines = [
        "# Bilingual RAG Evaluation Benchmark Report",
        "",
        f"- **Generated (UTC):** `{report.generated_at_utc}`",
        f"- **Evaluation Mode:** `{report.eval_mode}`",
        f"- **Indexed Regulatory Corpus:** `{report.corpus_chunks}` bilingual chunks ({corpus_desc})",
        f"- **Golden Test Set:** `{report.dataset_size}` queries (25 Arabic, 25 English, 10 Adversarial)",
        f"- **CI Quality Gate:** {'PASS' if report.ci_gate_passed else 'FAIL'}",
        "",
        "## 3-Way Architecture Comparison",
        "",
        "| Metric | 1. Naive Vector RAG | 2. Hybrid (Dense + Arabic BM25 RRF) "
        "| 3. Hybrid + Reranker + Refusal Gate | Delta (3 vs 1) |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, v1, v2, v3, delta in rows:
        lines.append(f"| **{label}** | {v1} | {v2} | **{v3}** | {delta} |")

    lines.extend([
        "",
        "## CI Regression Gate Assertions",
        "",
        "| Check | Actual | Threshold | Status |",
        "|---|---:|---:|---|",
    ])
    for chk in report.ci_gate_checks:
        status = "PASS" if chk.passed else "FAIL"
        lines.append(f"| `{chk.metric}` | `{chk.actual}` | `{chk.operator} {chk.threshold}` | **{status}** |")

    return "\n".join(lines) + "\n"


def render_benchmark_svg(report: BenchmarkReport) -> str:
    """Generate a clean, publication-ready white-background SVG chart from measured data."""
    s1 = report.strategies["naive_vector"]
    s2 = report.strategies["hybrid_rrf"]
    s3 = report.strategies["hybrid_rerank_gated"]

    groups = [
        ("Arabic Recall@5", s1.arabic_recall_at_5 * 100, s2.arabic_recall_at_5 * 100, s3.arabic_recall_at_5 * 100),
        ("MRR@5 (x100)", s1.mrr_at_5 * 100, s2.mrr_at_5 * 100, s3.mrr_at_5 * 100),
        ("Context Prec.", s1.context_precision * 100, s2.context_precision * 100, s3.context_precision * 100),
        ("AR Faithfulness", s1.arabic_faithfulness * 100, s2.arabic_faithfulness * 100, s3.arabic_faithfulness * 100),
        ("Refusal Acc.", s1.refusal_accuracy * 100, s2.refusal_accuracy * 100, s3.refusal_accuracy * 100),
        (
            "Safety (1-Halluc.)",
            (1 - s1.hallucination_rate) * 100,
            (1 - s2.hallucination_rate) * 100,
            (1 - s3.hallucination_rate) * 100,
        ),
    ]

    width, height = 1020, 450
    chart_left, chart_top, chart_w, chart_h = 72, 110, 910, 250
    colors = ("#cbd5e1", "#2563eb", "#059669")
    font = 'font-family="Segoe UI, Inter, Arial, sans-serif"'

    svg_parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        f'  <rect width="{width}" height="{height}" rx="14" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.5"/>',
        f'  <text x="40" y="42" fill="#0f172a" {font} font-size="20" font-weight="800">'
        "Bilingual RAG Architecture Benchmark (60 Queries: 25 AR · 25 EN · 10 Adversarial)</text>",
        f'  <text x="40" y="64" fill="#64748b" {font} font-size="12.5">'
        "Public Corpus: Saudi PDPL · UAE PDPL · Qatar PDPPL · SDAIA · EU/UK GDPR · US HIPAA</text>",
        '  <rect x="40" y="78" width="12" height="12" rx="3" fill="#cbd5e1" stroke="#94a3b8" stroke-width="0.8"/>',
        f'  <text x="58" y="88" fill="#475569" {font} font-size="12" font-weight="600">1. Naive Vector RAG</text>',
        '  <rect x="215" y="78" width="12" height="12" rx="3" fill="#2563eb"/>',
        f'  <text x="233" y="88" fill="#1e3a8a" {font} font-size="12" font-weight="600">'
        "2. Hybrid (Dense + Arabic BM25 RRF)</text>",
        '  <rect x="495" y="78" width="12" height="12" rx="3" fill="#059669"/>',
        f'  <text x="513" y="88" fill="#065f46" {font} font-size="12" font-weight="700">'
        "3. Hybrid + Reranker + Refusal Gate (Production)</text>",
    ]

    for pct_val in (0, 25, 50, 75, 100):
        y = chart_top + chart_h - (pct_val / 100.0) * chart_h
        stroke = "#cbd5e1" if pct_val == 0 else "#e2e8f0"
        dash = "" if pct_val == 0 else 'stroke-dasharray="4 4" '
        svg_parts.append(
            f'  <line x1="{chart_left}" y1="{y:.1f}" x2="{chart_left + chart_w}" y2="{y:.1f}" '
            f'stroke="{stroke}" {dash}stroke-width="1"/>'
        )
        svg_parts.append(
            f'  <text x="{chart_left - 12}" y="{y + 4:.1f}" text-anchor="end" '
            f'fill="#64748b" {font} font-size="11">{pct_val}%</text>'
        )

    group_width = chart_w / len(groups)
    bar_w = 32
    gap = 8

    for g_idx, (label, v1, v2, v3) in enumerate(groups):
        gx = chart_left + g_idx * group_width + (group_width - (3 * bar_w + 2 * gap)) / 2
        for b_idx, val in enumerate((v1, v2, v3)):
            bx = gx + b_idx * (bar_w + gap)
            bh = max(3.0, (val / 100.0) * chart_h)
            by = chart_top + chart_h - bh
            svg_parts.append(
                f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w}" '
                f'height="{bh:.1f}" rx="4" fill="{colors[b_idx]}"/>'
            )
            label_color = "#065f46" if b_idx == 2 else ("#1e40af" if b_idx == 1 else "#475569")
            weight = "700" if b_idx == 2 else "600"
            svg_parts.append(
                f'  <text x="{bx + bar_w / 2:.1f}" y="{by - 6:.1f}" text-anchor="middle" '
                f'fill="{label_color}" {font} font-size="10.5" font-weight="{weight}">{val:.0f}%</text>'
            )

        cx = chart_left + g_idx * group_width + group_width / 2
        svg_parts.append(
            f'  <text x="{cx:.1f}" y="{chart_top + chart_h + 24:.1f}" text-anchor="middle" '
            f'fill="#0f172a" {font} font-size="12" font-weight="700">{label}</text>'
        )

    gate_str = "15/15 PASSED" if report.ci_gate_passed else "FAILED"
    gate_color = "#059669" if report.ci_gate_passed else "#dc2626"
    footer_text = (
        f"Offline CI p95 Latency: Naive {s1.p95_latency_ms:.1f}ms | Hybrid {s2.p95_latency_ms:.1f}ms | "
        f"Production Gated {s3.p95_latency_ms:.1f}ms"
    )
    svg_parts.append(
        f'  <line x1="40" y1="{height - 46}" x2="{width - 40}" y2="{height - 46}" stroke="#f1f5f9" stroke-width="1.2"/>'
    )
    svg_parts.append(
        f'  <text x="40" y="{height - 22}" fill="#64748b" {font} font-size="11.5">{footer_text}</text>'
    )
    svg_parts.append(
        f'  <text x="{width - 40}" y="{height - 22}" text-anchor="end" fill="{gate_color}" '
        f'{font} font-size="11.5" font-weight="800">CI Quality Gate: {gate_str}</text>'
    )
    svg_parts.append("</svg>")
    return "\n".join(svg_parts) + "\n"


def run_benchmark(
    settings: Optional[Settings] = None,
    output_dir: Optional[Path] = None,
    chart_path: Optional[Path] = None,
) -> BenchmarkReport:
    """Execute 3-way RAG evaluation on the 60-question Golden Dataset and save reports."""
    cfg = settings or get_settings()
    pipeline = BilingualRAGPipeline(settings=cfg)
    examples = load_golden_dataset(cfg.golden_dataset_path)

    metrics_by_strategy: Dict[StrategyName, StrategyMetrics] = {}
    for strategy in ALL_STRATEGIES:
        responses = [
            pipeline.query(QueryRequest(query=ex.query, strategy=strategy, top_k=cfg.top_k_final, mask_pii=True))
            for ex in examples
        ]
        metrics_by_strategy[strategy] = compute_strategy_metrics(strategy, examples, responses)

    gate_checks = evaluate_ci_gate(metrics_by_strategy, cfg.thresholds_path)
    gate_passed = all(c.passed for c in gate_checks)

    report = BenchmarkReport(
        generated_at_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        eval_mode=f"{cfg.eval_mode} ({cfg.rag_backend}/{cfg.embedder_provider}/{cfg.reranker_provider})",
        corpus_chunks=len(pipeline.chunks),
        dataset_size=len(examples),
        strategies=metrics_by_strategy,
        ci_gate_passed=gate_passed,
        ci_gate_checks=gate_checks,
    )

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "benchmark_report.json").write_text(
            report.model_dump_json(indent=2),
            encoding="utf-8",
        )
        (output_dir / "benchmark_report.md").write_text(
            render_markdown_report(report),
            encoding="utf-8",
        )

    if chart_path is not None:
        chart_path.parent.mkdir(parents=True, exist_ok=True)
        chart_path.write_text(render_benchmark_svg(report), encoding="utf-8")

    return report
