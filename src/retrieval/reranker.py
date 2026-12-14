"""Cross-Encoder & Bilingual Pairwise Reranker (BGE-Reranker-v2-M3 / Cohere / Calibrated Local)."""

import math
import re
from typing import List, Set, Tuple

from src.arabic_nlp import (
    detect_language,
    extract_numbers_and_articles,
    extract_regulatory_frameworks,
    normalize_arabic_orthography,
    tokenize_bilingual,
)
from src.config import Settings
from src.schemas import DocumentChunk

# High-value regulatory domain anchors to verify true in-domain grounding
REGULATORY_DOMAIN_TERMS: Set[str] = {
    "pdpl", "gdpr", "hipaa", "sdaia", "ico", "hhs", "phi", "ephi", "baa", "dpo",
    "dpia", "ropa", "scc", "sccs", "bcr", "bcrs", "idta", "rag", "ragas", "langfuse",
    "pii", "consent", "breach", "erasure", "transfer", "fine", "fines", "penalty",
    "penalties", "safeguard", "safeguards", "controller", "processor", "privacy",
    "security", "encryption", "pseudonymization", "deidentification", "de-identify",
    "de-identifying", "safeharbor", "harbor", "harbour", "profiling", "automated",
    "ethics", "ai", "llm", "audit", "retention", "confidentiality", "adequacy",
    "data", "personal", "health", "medical", "compliance", "authority", "article",
    "section", "cfr", "164", "160",
    # Normalized Arabic domain stems
    "بيان", "بيانات", "شخصي", "شخصيه", "صحيه", "حساسه", "تسريب", "خرق", "ابلاغ",
    "غرامه", "غرامات", "عقوبه", "عقوبات", "سجن", "موافقه", "اتلاف", "احتفاظ",
    "اخفاء", "هويه", "نقل", "خارج", "مملكه", "سدايا", "متحكم", "مسؤول", "سجل",
    "ماده", "مادتان", "نظام", "لائحه", "اخلاقيات", "ذكاء", "اصطناعي", "هلوسه",
    "اشراف", "بشري", "تشفير", "صلاحيات", "خصوصيه", "امن", "امنيه", "مؤتمته",
    "تقييم", "اثر", "مرضي", "ملفات", "طبيه", "ملاذ", "توليدي", "استرجاع", "رفض",
}

STATUTORY_CLAUSE_RE = re.compile(
    r"(?:article|art\.?|section|§|المادة|الماده|القسم)\s*(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)


def _bigrams(tokens: List[str]) -> Set[Tuple[str, str]]:
    if len(tokens) < 2:
        return set()
    return {(tokens[i], tokens[i + 1]) for i in range(len(tokens) - 1)}


def _extract_explicit_clause_numbers(text: str) -> Set[str]:
    norm = normalize_arabic_orthography(text)
    return set(STATUTORY_CLAUSE_RE.findall(norm))


class BilingualReranker:
    """Reranks candidate chunks into calibrated [0.0, 1.0] relevance probabilities."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.provider = settings.reranker_provider
        self._hf_cross_encoder = None

    def _score_huggingface(self, query: str, chunks: List[DocumentChunk]) -> List[float]:
        if self._hf_cross_encoder is None:
            from sentence_transformers import CrossEncoder  # type: ignore

            self._hf_cross_encoder = CrossEncoder(self.settings.hf_reranker_model)
        pairs = [(query, f"{c.framework} | {c.section} | {c.title}\n{c.text}") for c in chunks]
        raw_logits = self._hf_cross_encoder.predict(pairs)
        return [float(1.0 / (1.0 + math.exp(-float(x)))) for x in raw_logits]

    def _score_local_pairwise(
        self,
        query: str,
        candidates: List[Tuple[DocumentChunk, float]],
    ) -> List[float]:
        """Calibrated bilingual cross-feature scorer (lexical, bigram, framework, clause, language)."""
        q_lang = detect_language(query)
        q_tokens = tokenize_bilingual(query, remove_stopwords=True, add_cross_lingual_anchors=True)
        q_unique = set(q_tokens)
        q_bigrams = _bigrams(q_tokens)
        q_frameworks = extract_regulatory_frameworks(query)
        q_numbers = extract_numbers_and_articles(query)
        q_clauses = _extract_explicit_clause_numbers(query)

        # Out-of-domain guard: fraction of query tokens that belong to regulatory vocabulary
        domain_hits = sum(1 for t in q_unique if t in REGULATORY_DOMAIN_TERMS)
        domain_ratio = (domain_hits / max(len(q_unique), 1))

        # Detect cross-framework comparison intent (e.g. "Compare PDPL vs GDPR vs HIPAA")
        is_comparison = len(q_frameworks) >= 2 or any(
            w in normalize_arabic_orthography(query).lower()
            for w in ("compare", "comparison", "difference", "فرق", "مقارنه", "بين")
        )

        scores: List[float] = []
        for chunk, base_rrf in candidates:
            full_doc = f"{chunk.framework} {chunk.section} {chunk.title} {chunk.text}"
            doc_tokens = tokenize_bilingual(full_doc, remove_stopwords=True, add_cross_lingual_anchors=True)
            title_tokens = set(
                tokenize_bilingual(
                    f"{chunk.section} {chunk.title}",
                    remove_stopwords=True,
                    add_cross_lingual_anchors=True,
                )
            )
            doc_set = set(doc_tokens)
            doc_bigrams = _bigrams(doc_tokens)
            doc_frameworks = extract_regulatory_frameworks(full_doc)
            doc_numbers = extract_numbers_and_articles(full_doc)

            if not q_unique:
                scores.append(0.0)
                continue

            # 1. Token coverage (recall of query concepts inside candidate chunk)
            overlap = q_unique & doc_set
            token_coverage = len(overlap) / len(q_unique)

            # 2. Title & section heading alignment
            title_overlap = len(q_unique & title_tokens) / max(min(len(q_unique), 6), 1)

            # 3. Phrase / bigram match
            bigram_overlap = (len(q_bigrams & doc_bigrams) / len(q_bigrams)) if q_bigrams else 0.0

            # 4. Framework alignment bonus / mismatch penalty
            fw_bonus = 0.0
            if is_comparison and chunk.framework == "Cross-Framework Matrix":
                fw_bonus += 0.22
            elif q_frameworks:
                if q_frameworks & doc_frameworks:
                    fw_bonus += 0.14
                    if len(q_frameworks) == 1 and chunk.framework == "Cross-Framework Matrix":
                        fw_bonus -= 0.03
                else:
                    fw_bonus -= 0.22

            # 5. Statutory article / number precision (critical for regulatory RAG!)
            num_bonus = 0.0
            if q_clauses:
                matched_clauses = q_clauses & doc_numbers
                if matched_clauses:
                    num_bonus += 0.20
                else:
                    # Query asks for a specific article/section not present in this chunk!
                    num_bonus -= 0.26
            elif q_numbers:
                matched_nums = q_numbers & doc_numbers
                if matched_nums:
                    num_bonus += 0.12
                else:
                    num_bonus -= 0.06

            # 6. Language alignment (Arabic query prefers Arabic chunk; EN query prefers EN chunk)
            lang_bonus = 0.0
            if q_lang == "ar" and chunk.language == "ar":
                lang_bonus = 0.12
            elif q_lang == "en" and chunk.language == "en":
                lang_bonus = 0.12
            elif q_lang == "mixed":
                lang_bonus = 0.08 if chunk.language == "ar" else 0.05
            else:
                lang_bonus = -0.06

            # 7. Penalize heavily when most query terms are completely outside the corpus
            #    (prevents hallucinating on "airline baggage under SDAIA" or "drone delivery under HIPAA")
            unmatched_content_terms = [
                t for t in q_unique
                if t not in doc_set and t not in REGULATORY_DOMAIN_TERMS and not t.isdigit()
            ]
            unmatched_ratio = len(unmatched_content_terms) / len(q_unique)
            oos_penalty = 0.0
            if unmatched_ratio >= 0.35:
                oos_penalty = -0.50 * unmatched_ratio
            if domain_ratio < 0.20 and token_coverage < 0.35:
                oos_penalty -= 0.22

            # Combine into calibrated probability [0.0, 1.0]
            raw = (
                0.44 * token_coverage
                + 0.16 * min(title_overlap, 1.0)
                + 0.14 * bigram_overlap
                + 0.10 * min(base_rrf * 25.0, 1.0)
                + fw_bonus
                + num_bonus
                + lang_bonus
                + oos_penalty
            )
            calibrated = max(0.0, min(1.0, raw))
            scores.append(round(calibrated, 4))

        return scores

    def rerank(
        self,
        query: str,
        candidates: List[Tuple[DocumentChunk, float]],
        top_k: int = 5,
    ) -> List[Tuple[DocumentChunk, float]]:
        """Score and re-order candidate chunks, returning top_k (chunk, score)."""
        if not candidates:
            return []

        if self.provider == "huggingface":
            chunks_only = [c for c, _ in candidates]
            scores = self._score_huggingface(query, chunks_only)
        else:
            scores = self._score_local_pairwise(query, candidates)

        reranked = [(chunk, score) for (chunk, _), score in zip(candidates, scores)]
        reranked.sort(key=lambda item: item[1], reverse=True)
        return reranked[:top_k]
