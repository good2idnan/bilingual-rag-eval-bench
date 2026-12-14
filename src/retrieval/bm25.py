"""Arabic-aware BM25Okapi sparse retriever for exact regulatory & bilingual recall."""

import math
from collections import Counter
from typing import Dict, List, Optional, Tuple

from src.arabic_nlp import tokenize_bilingual
from src.schemas import DocumentChunk


class ArabicBM25Retriever:
    """Zero-dependency BM25Okapi over Arabic-normalized bilingual tokens."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._chunks: List[DocumentChunk] = []
        self._doc_term_freqs: List[Counter] = []
        self._doc_lengths: List[int] = []
        self._avg_doc_len: float = 1.0
        self._idf: Dict[str, float] = {}
        self._vocab_index: Dict[str, int] = {}

    def index(self, chunks: List[DocumentChunk]) -> None:
        self._chunks = list(chunks)
        self._doc_term_freqs = []
        self._doc_lengths = []
        doc_freq: Counter = Counter()

        for chunk in self._chunks:
            # Upweight section & title slightly for statutory precision
            composite = f"{chunk.framework} {chunk.section} {chunk.title} {chunk.title} {chunk.text}"
            tokens = tokenize_bilingual(composite, remove_stopwords=True, add_cross_lingual_anchors=True)
            tf = Counter(tokens)
            self._doc_term_freqs.append(tf)
            self._doc_lengths.append(len(tokens))
            for term in tf.keys():
                doc_freq[term] += 1

        n_docs = len(self._chunks)
        self._avg_doc_len = (sum(self._doc_lengths) / n_docs) if n_docs > 0 else 1.0
        self._idf = {
            term: math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            for term, df in doc_freq.items()
        }
        self._vocab_index = {term: idx + 1 for idx, term in enumerate(sorted(self._idf.keys()))}

    def to_sparse_vector(self, text: str) -> Tuple[List[int], List[float]]:
        """Encode text as (indices, values) for Qdrant SparseVector hybrid search."""
        tokens = tokenize_bilingual(text, remove_stopwords=True, add_cross_lingual_anchors=True)
        tf = Counter(tokens)
        indices: List[int] = []
        values: List[float] = []
        for term, count in tf.items():
            idx = self._vocab_index.get(term)
            if idx is None:
                continue
            idf = self._idf.get(term, 0.5)
            indices.append(idx)
            values.append(float((1.0 + math.log(count)) * idf))
        return indices, values

    def search(
        self,
        query: str,
        top_k: int = 12,
        framework_filter: Optional[str] = None,
    ) -> List[Tuple[DocumentChunk, float]]:
        if not self._chunks:
            return []

        q_tokens = tokenize_bilingual(query, remove_stopwords=True, add_cross_lingual_anchors=True)
        if not q_tokens:
            return []

        scored: List[Tuple[DocumentChunk, float]] = []
        for idx, chunk in enumerate(self._chunks):
            if framework_filter and chunk.framework.lower() != framework_filter.lower():
                continue
            tf = self._doc_term_freqs[idx]
            dl = self._doc_lengths[idx]
            score = 0.0
            for term in q_tokens:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                idf = self._idf.get(term, 0.0)
                denom = freq + self.k1 * (1.0 - self.b + self.b * (dl / self._avg_doc_len))
                score += idf * ((freq * (self.k1 + 1.0)) / denom)
            scored.append((chunk, score))

        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]
