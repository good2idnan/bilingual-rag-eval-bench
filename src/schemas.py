"""Strict Pydantic v2 data contracts for documents, retrieval, API, and evaluation."""

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

StrategyName = Literal["naive_vector", "hybrid_rrf", "hybrid_rerank_gated"]


class DocumentChunk(BaseModel):
    """Canonical chunk schema stored in local memory or Qdrant."""

    chunk_id: str
    doc_id: str
    framework: str
    language: Literal["ar", "en", "mixed"]
    section: str
    page: int = Field(ge=1)
    title: str
    text: str


class RetrievedChunk(BaseModel):
    """Chunk with retrieval/rerank scoring metadata."""

    chunk: DocumentChunk
    score: float
    dense_score: Optional[float] = None
    sparse_score: Optional[float] = None
    rerank_score: Optional[float] = None
    rank: int = Field(ge=1)


class TraceSpan(BaseModel):
    """Structured observability span (compatible with Langfuse / OpenTelemetry)."""

    stage: str
    latency_ms: float
    metadata: Dict[str, Any] = Field(default_factory=dict)


class Citation(BaseModel):
    """Exact document citation returned with every non-refused response."""

    chunk_id: str
    doc_id: str
    framework: str
    section: str
    page: int
    score: float


class QueryRequest(BaseModel):
    """POST /v1/query request payload."""

    query: str = Field(..., min_length=2, max_length=2000)
    strategy: StrategyName = "hybrid_rerank_gated"
    top_k: int = Field(default=5, ge=1, le=15)
    mask_pii: bool = True
    framework_filter: Optional[str] = None


class QueryResponse(BaseModel):
    """POST /v1/query structured response."""

    trace_id: str
    strategy: StrategyName
    detected_language: Literal["ar", "en", "mixed"]
    sanitized_query: str
    pii_entities_masked: List[str] = Field(default_factory=list)
    pii_engine: str = "none"
    refused: bool = False
    refusal_reason: Optional[str] = None
    confidence: float = Field(ge=0.0, le=1.0)
    answer: str
    citations: List[Citation] = Field(default_factory=list)
    retrieved_chunks: List[RetrievedChunk] = Field(default_factory=list)
    total_latency_ms: float
    spans: List[TraceSpan] = Field(default_factory=list)


class IngestRequest(BaseModel):
    """POST /v1/ingest request payload for adding public documents dynamically."""

    doc_id: str = Field(..., min_length=2, max_length=100)
    framework: str = Field(..., min_length=2, max_length=100)
    title: str = Field(..., min_length=2, max_length=300)
    section: str = Field(default="Section 1", max_length=200)
    page: int = Field(default=1, ge=1)
    text: str = Field(..., min_length=20)


class GoldenExample(BaseModel):
    """Single item from the 60-question Bilingual Golden Evaluation Set."""

    id: str
    language: Literal["ar", "en"]
    category: str
    answerable: bool
    query: str
    expected_chunk_ids: List[str] = Field(default_factory=list)
    expected_keywords: List[str] = Field(default_factory=list)
    reference_answer: str


class StrategyMetrics(BaseModel):
    """Aggregated evaluation metrics for one RAG architecture."""

    strategy: StrategyName
    total_questions: int
    answerable_questions: int
    unanswerable_questions: int
    recall_at_5: float
    hit_rate_at_3: float
    mrr_at_5: float
    context_precision: float
    faithfulness: float
    citation_accuracy: float
    keyword_coverage: float
    refusal_accuracy: float
    false_refusal_rate: float
    hallucination_rate: float
    p50_latency_ms: float
    p95_latency_ms: float
    arabic_recall_at_5: float
    english_recall_at_5: float
    arabic_faithfulness: float
    english_faithfulness: float


class GateCheckResult(BaseModel):
    """Single CI threshold assertion result."""

    metric: str
    actual: float
    threshold: float
    operator: Literal[">=", "<="]
    passed: bool


class BenchmarkReport(BaseModel):
    """Complete 3-way benchmark report + CI gate verdict."""

    generated_at_utc: str
    eval_mode: str
    corpus_chunks: int
    dataset_size: int
    strategies: Dict[StrategyName, StrategyMetrics]
    ci_gate_passed: bool
    ci_gate_checks: List[GateCheckResult] = Field(default_factory=list)
