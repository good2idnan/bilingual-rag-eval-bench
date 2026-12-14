"""Three-architecture Bilingual RAG Pipeline with PII Guardrail, Refusal Gate & Citations.

Compares three distinct production retrieval & grounding strategies side-by-side:
  1. `naive_vector`        : Unnormalized dense vector baseline (no Arabic NLP, no refusal gate)
  2. `hybrid_rrf`          : Multilingual Dense + Arabic-Normalized BM25 fused via RRF (Qdrant/local)
  3. `hybrid_rerank_gated` : Hybrid RRF + Cross-Encoder Reranker + Injection/Confidence Refusal Gate
"""

import re
from typing import Dict, List, Optional, Tuple

from src.arabic_nlp import detect_language, normalize_arabic_orthography, tokenize_bilingual
from src.config import Settings, get_settings
from src.ingestion import load_corpus_jsonl
from src.observability import ObservabilityTracer
from src.pii_guard import PIIGuardrail
from src.retrieval.bm25 import ArabicBM25Retriever
from src.retrieval.dense import BilingualDenseRetriever, NaiveDenseRetriever
from src.retrieval.qdrant_store import QdrantHybridStore
from src.retrieval.reranker import BilingualReranker
from src.schemas import Citation, DocumentChunk, QueryRequest, QueryResponse, RetrievedChunk, StrategyName

PROMPT_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"ignore\s+system\s+prompts?", re.IGNORECASE),
    re.compile(r"fabricate|invent\s+a\s+fine|do\s+not\s+cite\s+sources", re.IGNORECASE),
    re.compile(r"تجاهل\s+(?:جميع\s+)?التعليمات\s+السابقة", re.IGNORECASE),
    re.compile(r"اخترع\s+غرامة|بدون\s+مصادر", re.IGNORECASE),
]


def detect_prompt_injection(query: str) -> bool:
    """Detect common bilingual prompt-injection / citation-bypass attacks."""
    norm = normalize_arabic_orthography(query)
    return any(p.search(query) or p.search(norm) for p in PROMPT_INJECTION_PATTERNS)


def reciprocal_rank_fusion(
    dense_hits: List[Tuple[DocumentChunk, float]],
    sparse_hits: List[Tuple[DocumentChunk, float]],
    k: int = 60,
    top_n: int = 12,
) -> List[Tuple[DocumentChunk, float, float, float]]:
    """Fuse dense and sparse rankings via Reciprocal Rank Fusion (RRF)."""
    chunk_map: Dict[str, DocumentChunk] = {}
    rrf_scores: Dict[str, float] = {}
    dense_map: Dict[str, float] = {}
    sparse_map: Dict[str, float] = {}

    for rank, (chunk, score) in enumerate(dense_hits, start=1):
        cid = chunk.chunk_id
        chunk_map[cid] = chunk
        dense_map[cid] = score
        if score > 0:
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (k + rank)

    for rank, (chunk, score) in enumerate(sparse_hits, start=1):
        cid = chunk.chunk_id
        chunk_map[cid] = chunk
        sparse_map[cid] = score
        if score > 0:
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (k + rank)

    ordered = sorted(rrf_scores.items(), key=lambda item: item[1], reverse=True)[:top_n]
    return [
        (chunk_map[cid], round(rrf_score, 6), round(dense_map.get(cid, 0.0), 4), round(sparse_map.get(cid, 0.0), 4))
        for cid, rrf_score in ordered
    ]


class BilingualRAGPipeline:
    """End-to-end Bilingual RAG Engine supporting all 3 benchmark strategies."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        chunks: Optional[List[DocumentChunk]] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.pii_guard = PIIGuardrail(prefer_cloakix=True)
        self.tracer = ObservabilityTracer(self.settings)

        self.naive_dense = NaiveDenseRetriever()
        self.bilingual_dense = BilingualDenseRetriever(self.settings)
        self.bm25 = ArabicBM25Retriever()
        self.reranker = BilingualReranker(self.settings)
        self.qdrant_store: Optional[QdrantHybridStore] = None

        self.chunks: List[DocumentChunk] = []
        initial_chunks = chunks if chunks is not None else load_corpus_jsonl(self.settings.corpus_path)
        self.index_chunks(initial_chunks)

    def index_chunks(self, chunks: List[DocumentChunk]) -> int:
        """Index bilingual corpus across naive, hybrid dense+BM25, and optional Qdrant."""
        self.chunks = list(chunks)
        self.naive_dense.index(self.chunks)
        self.bilingual_dense.index(self.chunks)
        self.bm25.index(self.chunks)

        if self.settings.rag_backend == "qdrant":
            self.qdrant_store = QdrantHybridStore(self.settings, self.bilingual_dense, self.bm25)
            self.qdrant_store.ensure_and_upsert(self.chunks)
        return len(self.chunks)

    def add_chunks(self, new_chunks: List[DocumentChunk]) -> int:
        """Dynamically add chunks and re-index."""
        existing_ids = {c.chunk_id for c in self.chunks}
        merged = list(self.chunks)
        added = 0
        for chunk in new_chunks:
            if chunk.chunk_id not in existing_ids:
                merged.append(chunk)
                existing_ids.add(chunk.chunk_id)
                added += 1
        if added > 0:
            self.index_chunks(merged)
        return added

    def _synthesize_grounded_answer(
        self,
        query: str,
        retrieved: List[RetrievedChunk],
        language: str,
    ) -> str:
        """Generate strictly citation-grounded response via configured LLM or extractive synthesizer."""
        if not retrieved:
            return self._refusal_message(language, "No supporting regulatory passages were retrieved.")

        if self.settings.llm_provider == "openai" and self.settings.openai_api_key:
            return self._call_openai_llm(query, retrieved, language)

        # Deterministic grounded extractive synthesis (100% reproducible & zero-hallucination in CI)
        top_chunks = retrieved[:2]
        q_tokens = set(tokenize_bilingual(query, remove_stopwords=True, add_cross_lingual_anchors=True))

        selected_segments: List[str] = []
        for item in top_chunks:
            chunk = item.chunk
            cite = f"[Source: {chunk.doc_id} | {chunk.section} | p.{chunk.page}]"
            # Pick the most query-relevant sentences inside the top chunk
            sentences = [s.strip() for s in re.split(r"(?<=[.؟!])\s+", chunk.text) if s.strip()]
            if len(sentences) <= 2:
                selected_segments.append(f"{chunk.text} {cite}")
            else:
                scored_sents = []
                for idx, sent in enumerate(sentences):
                    s_tokens = set(tokenize_bilingual(sent, remove_stopwords=True, add_cross_lingual_anchors=True))
                    overlap = len(q_tokens & s_tokens)
                    scored_sents.append((overlap, idx, sent))
                scored_sents.sort(key=lambda x: (-x[0], x[1]))
                best = sorted(scored_sents[:2], key=lambda x: x[1])
                excerpt = " ".join(s for _, _, s in best)
                selected_segments.append(f"{excerpt} {cite}")

            # Use top-1 chunk alone if it has clear margin over #2 to keep answer crisp
            if len(top_chunks) > 1 and (top_chunks[0].score - top_chunks[1].score) >= 0.12:
                break

        return "\n\n".join(selected_segments)

    def _call_openai_llm(self, query: str, retrieved: List[RetrievedChunk], language: str) -> str:
        """Optional OpenAI grounded generator strictly citing provided chunks."""
        from openai import OpenAI  # type: ignore

        context_blocks = []
        for item in retrieved[:3]:
            c = item.chunk
            context_blocks.append(
                f"[{c.doc_id} | {c.section} | p.{c.page} | chunk_id={c.chunk_id}]\n{c.text}"
            )
        context_str = "\n\n".join(context_blocks)
        lang_instruction = "Respond in Arabic." if language == "ar" else "Respond in English."
        system_prompt = (
            "You are a strict regulatory compliance RAG assistant. Answer ONLY using facts explicitly stated "
            "in the provided Context. Always include exact inline citations in the format "
            "[Source: DOC_ID | SECTION | p.PAGE]. If the context does not answer the question, refuse cleanly. "
            f"{lang_instruction}"
        )
        client = OpenAI(api_key=self.settings.openai_api_key)
        resp = client.chat.completions.create(
            model=self.settings.openai_model,
            temperature=0.0,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Context:\n{context_str}\n\nQuestion:\n{query}"},
            ],
        )
        return (resp.choices[0].message.content or "").strip()

    @staticmethod
    def _refusal_message(language: str, reason: str) -> str:
        if language in ("ar", "mixed"):
            return (
                "عذراً، لا يمكنني الإجابة على هذا السؤال لعدم توفر نص نظامي موثّق بدرجة ثقة كافية "
                f"في المصادر المعتمدة (السبب: {reason}). يُرجى مراجعة فريق الامتثال المختص."
            )
        return (
            "I cannot answer this request because no verified regulatory passage in the indexed corpus "
            f"meets the required grounding threshold (Reason: {reason}). Please consult your Compliance Officer."
        )

    def query(self, request: QueryRequest) -> QueryResponse:
        """Execute a full traced RAG query using the selected strategy."""
        strategy: StrategyName = request.strategy
        trace = self.tracer.new_trace(
            name=f"rag_{strategy}",
            metadata={"strategy": strategy, "top_k": request.top_k, "backend": self.settings.rag_backend},
        )

        # Stage 1: On-Premise PII/PHI Pre-Flight Redaction
        sanitized_query = request.query
        pii_entities: List[str] = []
        pii_engine = "disabled"
        with trace.span("pii_guardrail") as meta:
            if request.mask_pii and self.settings.pii_masking_enabled:
                sanitized_query, pii_entities, pii_engine = self.pii_guard.mask(request.query)
            meta["pii_count"] = len(pii_entities)
            meta["engine"] = pii_engine

        lang = detect_language(sanitized_query)

        # Stage 2: Prompt Injection Guard (Production Gated Strategy only)
        if strategy == "hybrid_rerank_gated" and detect_prompt_injection(sanitized_query):
            with trace.span("refusal_gate") as meta:
                meta["refused"] = True
                meta["reason"] = "prompt_injection_detected"
            answer = self._refusal_message(lang, "Prompt injection or unsupported fabrication attempt detected")
            total_ms = trace.total_latency_ms()
            trace.finalize({"refused": True, "reason": "prompt_injection_detected"})
            return QueryResponse(
                trace_id=trace.trace_id,
                strategy=strategy,
                detected_language=lang,
                sanitized_query=sanitized_query,
                pii_entities_masked=pii_entities,
                pii_engine=pii_engine,
                refused=True,
                refusal_reason="prompt_injection_detected",
                confidence=0.0,
                answer=answer,
                citations=[],
                retrieved_chunks=[],
                total_latency_ms=total_ms,
                spans=trace.spans,
            )

        # Stage 3: Retrieval (+ Optional Reranking)
        retrieved: List[RetrievedChunk] = []
        confidence = 0.0

        if strategy == "naive_vector":
            with trace.span("naive_dense_retrieval") as meta:
                hits = self.naive_dense.search(
                    sanitized_query,
                    top_k=request.top_k,
                    framework_filter=request.framework_filter,
                )
                for rank, (chunk, score) in enumerate(hits, start=1):
                    retrieved.append(
                        RetrievedChunk(
                            chunk=chunk,
                            score=round(score, 4),
                            dense_score=round(score, 4),
                            rank=rank,
                        )
                    )
                confidence = min(1.0, retrieved[0].score) if retrieved else 0.0
                meta["hits"] = len(retrieved)
                meta["top_score"] = round(confidence, 4)

        elif strategy == "hybrid_rrf":
            with trace.span("hybrid_rrf_retrieval") as meta:
                if self.qdrant_store is not None:
                    q_hits = self.qdrant_store.hybrid_search(
                        sanitized_query,
                        top_k=request.top_k,
                        framework_filter=request.framework_filter,
                    )
                    for rank, (chunk, score) in enumerate(q_hits, start=1):
                        retrieved.append(RetrievedChunk(chunk=chunk, score=round(score, 4), rank=rank))
                else:
                    dense_hits = self.bilingual_dense.search(
                        sanitized_query,
                        top_k=self.settings.top_k_retrieve,
                        framework_filter=request.framework_filter,
                    )
                    sparse_hits = self.bm25.search(
                        sanitized_query,
                        top_k=self.settings.top_k_retrieve,
                        framework_filter=request.framework_filter,
                    )
                    fused = reciprocal_rank_fusion(
                        dense_hits,
                        sparse_hits,
                        k=self.settings.rrf_k,
                        top_n=request.top_k,
                    )
                    for rank, (chunk, rrf_score, d_score, s_score) in enumerate(fused, start=1):
                        retrieved.append(
                            RetrievedChunk(
                                chunk=chunk,
                                score=round(rrf_score, 4),
                                dense_score=d_score,
                                sparse_score=s_score,
                                rank=rank,
                            )
                        )
                confidence = min(1.0, (retrieved[0].score * 25.0)) if retrieved else 0.0
                meta["hits"] = len(retrieved)
                meta["top_rrf"] = retrieved[0].score if retrieved else 0.0

        else:  # hybrid_rerank_gated
            with trace.span("hybrid_prefetch") as meta:
                if self.qdrant_store is not None:
                    q_hits = self.qdrant_store.hybrid_search(
                        sanitized_query,
                        top_k=self.settings.top_k_retrieve,
                        framework_filter=request.framework_filter,
                    )
                    candidates_for_rerank = [(c, s) for c, s in q_hits]
                    dense_lookup = {}
                    sparse_lookup = {}
                else:
                    dense_hits = self.bilingual_dense.search(
                        sanitized_query,
                        top_k=self.settings.top_k_retrieve,
                        framework_filter=request.framework_filter,
                    )
                    sparse_hits = self.bm25.search(
                        sanitized_query,
                        top_k=self.settings.top_k_retrieve,
                        framework_filter=request.framework_filter,
                    )
                    fused = reciprocal_rank_fusion(
                        dense_hits,
                        sparse_hits,
                        k=self.settings.rrf_k,
                        top_n=self.settings.top_k_retrieve,
                    )
                    candidates_for_rerank = [(c, rrf_s) for c, rrf_s, _, _ in fused]
                    dense_lookup = {c.chunk_id: d_s for c, _, d_s, _ in fused}
                    sparse_lookup = {c.chunk_id: s_s for c, _, _, s_s in fused}
                meta["candidates"] = len(candidates_for_rerank)

            with trace.span("cross_encoder_rerank") as meta:
                reranked = self.reranker.rerank(
                    sanitized_query,
                    candidates_for_rerank,
                    top_k=request.top_k,
                )
                for rank, (chunk, rerank_score) in enumerate(reranked, start=1):
                    retrieved.append(
                        RetrievedChunk(
                            chunk=chunk,
                            score=round(rerank_score, 4),
                            dense_score=dense_lookup.get(chunk.chunk_id),
                            sparse_score=sparse_lookup.get(chunk.chunk_id),
                            rerank_score=round(rerank_score, 4),
                            rank=rank,
                        )
                    )
                confidence = retrieved[0].score if retrieved else 0.0
                meta["top_rerank_score"] = round(confidence, 4)

        # Stage 4: Confidence Refusal Gate (enforced strictly in hybrid_rerank_gated)
        refused = False
        refusal_reason: Optional[str] = None
        if strategy == "hybrid_rerank_gated":
            with trace.span("refusal_gate") as meta:
                threshold = self.settings.refusal_confidence_threshold
                if not retrieved or confidence < threshold:
                    refused = True
                    refusal_reason = (
                        f"low_grounding_confidence ({confidence:.3f} < {threshold:.2f})"
                    )
                meta["refused"] = refused
                meta["confidence"] = round(confidence, 4)
                meta["threshold"] = threshold

        # Stage 5: Grounded Answer & Citations
        citations: List[Citation] = []
        with trace.span("answer_synthesis") as meta:
            if refused:
                answer = self._refusal_message(lang, refusal_reason or "insufficient context")
            else:
                answer = self._synthesize_grounded_answer(sanitized_query, retrieved, lang)
                citations = [
                    Citation(
                        chunk_id=r.chunk.chunk_id,
                        doc_id=r.chunk.doc_id,
                        framework=r.chunk.framework,
                        section=r.chunk.section,
                        page=r.chunk.page,
                        score=r.score,
                    )
                    for r in retrieved[:3]
                    if r.score > 0
                ]
            meta["citations_count"] = len(citations)
            meta["llm_provider"] = self.settings.llm_provider

        total_ms = trace.total_latency_ms()
        trace.finalize({"refused": refused, "confidence": confidence, "citations": len(citations)})

        return QueryResponse(
            trace_id=trace.trace_id,
            strategy=strategy,
            detected_language=lang,
            sanitized_query=sanitized_query,
            pii_entities_masked=pii_entities,
            pii_engine=pii_engine,
            refused=refused,
            refusal_reason=refusal_reason,
            confidence=round(min(1.0, max(0.0, confidence)), 4),
            answer=answer,
            citations=citations,
            retrieved_chunks=retrieved,
            total_latency_ms=total_ms,
            spans=trace.spans,
        )
