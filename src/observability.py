"""Langfuse-ready structured tracing & latency observability layer."""

import time
import uuid
from contextlib import contextmanager
from typing import Any, Dict, Generator, List, Optional

from src.config import Settings
from src.schemas import TraceSpan

try:
    from langfuse import Langfuse  # type: ignore

    LANGFUSE_SDK_AVAILABLE = True
except ImportError:
    Langfuse = None
    LANGFUSE_SDK_AVAILABLE = False


class ObservabilityTracer:
    """Records per-stage spans locally and optionally exports traces to Langfuse."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._client = None
        if (
            settings.langfuse_enabled
            and LANGFUSE_SDK_AVAILABLE
            and settings.langfuse_public_key
            and settings.langfuse_secret_key
        ):
            self._client = Langfuse(
                public_key=settings.langfuse_public_key,
                secret_key=settings.langfuse_secret_key,
                host=settings.langfuse_host,
            )

    @property
    def langfuse_active(self) -> bool:
        return self._client is not None

    def new_trace(self, name: str, metadata: Optional[Dict[str, Any]] = None) -> "TraceSession":
        trace_id = f"rag-{uuid.uuid4().hex[:12]}"
        lf_trace = None
        if self._client is not None:
            lf_trace = self._client.trace(id=trace_id, name=name, metadata=metadata or {})
        return TraceSession(trace_id=trace_id, lf_trace=lf_trace)


class TraceSession:
    """Tracks spans for a single RAG query execution."""

    def __init__(self, trace_id: str, lf_trace: Any = None) -> None:
        self.trace_id = trace_id
        self._lf_trace = lf_trace
        self.spans: List[TraceSpan] = []
        self._started_at = time.perf_counter()

    @contextmanager
    def span(self, stage: str, metadata: Optional[Dict[str, Any]] = None) -> Generator[Dict[str, Any], None, None]:
        meta: Dict[str, Any] = dict(metadata or {})
        t0 = time.perf_counter()
        lf_span = self._lf_trace.span(name=stage, metadata=meta) if self._lf_trace is not None else None
        try:
            yield meta
        finally:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            self.spans.append(TraceSpan(stage=stage, latency_ms=elapsed_ms, metadata=meta))
            if lf_span is not None:
                lf_span.end(metadata=meta)

    def total_latency_ms(self) -> float:
        return round((time.perf_counter() - self._started_at) * 1000.0, 3)

    def finalize(self, output: Dict[str, Any]) -> None:
        if self._lf_trace is not None:
            self._lf_trace.update(output=output)
