"""FastAPI Production Service & Interactive Side-by-Side Bilingual RAG Workbench."""

from pathlib import Path
from typing import Dict

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

from src.config import PROJECT_ROOT, get_settings
from src.evaluation.runner import ALL_STRATEGIES, run_benchmark
from src.ingestion import chunk_text_structure_aware
from src.pii_guard import CLOAKIX_VERSION
from src.pipeline import BilingualRAGPipeline
from src.schemas import BenchmarkReport, IngestRequest, QueryRequest, QueryResponse, StrategyName

settings = get_settings()
pipeline = BilingualRAGPipeline(settings=settings)
WORKBENCH_PATH = Path(__file__).resolve().parent / "templates" / "workbench.html"

app = FastAPI(
    title="Bilingual RAG Eval Bench API",
    description=(
        "Production-grade Arabic/English Hybrid RAG API comparing Naive Vector vs. "
        "Hybrid (Dense + Arabic BM25 RRF) vs. Hybrid + Reranker + Refusal Gate "
        "across Saudi PDPL, UAE PDPL, Qatar PDPPL, SDAIA AI Ethics, EU/UK GDPR, and US HIPAA."
    ),
    version="1.0.0",
)


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def workbench_ui() -> HTMLResponse:
    """Serve the interactive 3-way Bilingual RAG comparison UI."""
    return HTMLResponse(content=WORKBENCH_PATH.read_text(encoding="utf-8"))


@app.get("/v1/health")
def health() -> Dict[str, object]:
    """Liveness and readiness probe for Docker & Kubernetes."""
    return {
        "status": "healthy",
        "backend": settings.rag_backend,
        "indexed_chunks": len(pipeline.chunks),
        "pii_engine": pipeline.pii_guard.engine_name,
        "cloakix_version": CLOAKIX_VERSION or None,
        "langfuse_active": pipeline.tracer.langfuse_active,
    }


@app.post("/v1/query", response_model=QueryResponse)
def query_rag(request: QueryRequest) -> QueryResponse:
    """Execute a traced bilingual RAG query using the chosen strategy."""
    return pipeline.query(request)


@app.post("/v1/compare", response_model=Dict[StrategyName, QueryResponse])
def compare_strategies(request: QueryRequest) -> Dict[StrategyName, QueryResponse]:
    """Run all 3 RAG strategies side-by-side on the exact same query."""
    return {
        strat: pipeline.query(
            QueryRequest(
                query=request.query,
                strategy=strat,
                top_k=request.top_k,
                mask_pii=request.mask_pii,
                framework_filter=request.framework_filter,
            )
        )
        for strat in ALL_STRATEGIES
    }


@app.post("/v1/ingest")
def ingest_document(request: IngestRequest) -> Dict[str, object]:
    """Chunk and index a new public regulatory document at runtime."""
    new_chunks = chunk_text_structure_aware(
        text=request.text,
        doc_id=request.doc_id,
        framework=request.framework,
        title=request.title,
        page=request.page,
        section=request.section,
        chunk_id_prefix=request.doc_id.upper().replace(" ", "-"),
    )
    added = pipeline.add_chunks(new_chunks)
    return {
        "status": "indexed",
        "doc_id": request.doc_id,
        "chunks_added": added,
        "total_indexed_chunks": len(pipeline.chunks),
    }


@app.get("/v1/benchmark", response_model=BenchmarkReport)
def get_benchmark(refresh: bool = False) -> BenchmarkReport:
    """Return the latest 3-way evaluation benchmark report (or recompute live)."""
    report_path = Path(PROJECT_ROOT) / "results" / "benchmark_report.json"
    if not refresh and report_path.exists():
        return BenchmarkReport.model_validate_json(report_path.read_text(encoding="utf-8"))
    try:
        return run_benchmark(
            settings=settings,
            output_dir=Path(PROJECT_ROOT) / "results",
            chart_path=Path(PROJECT_ROOT) / "docs" / "benchmark_chart.svg",
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
