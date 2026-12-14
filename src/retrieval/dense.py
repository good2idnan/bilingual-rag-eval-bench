"""Dense semantic retrievers: Naive baseline, Bilingual local dense, and HF/OpenAI neural adapters."""

from typing import List, Optional, Tuple

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from src.arabic_nlp import normalize_arabic_orthography, tokenize_bilingual, tokenize_naive
from src.config import Settings
from src.schemas import DocumentChunk


class BaseDenseRetriever:
    """Common interface for dense vector search."""

    def index(self, chunks: List[DocumentChunk]) -> None:
        raise NotImplementedError

    def search(
        self,
        query: str,
        top_k: int = 10,
        framework_filter: Optional[str] = None,
    ) -> List[Tuple[DocumentChunk, float]]:
        raise NotImplementedError


class NaiveDenseRetriever(BaseDenseRetriever):
    """Baseline unnormalized dense vector retriever (simulates default dense-only RAG).

    Projects raw unnormalized text into a compact dense embedding space (LSA/SVD)
    without Arabic orthographic normalization, diacritic stripping, Arabic-Indic
    digit conversion, or BM25 sparse fusion — reproducing how pure dense vectors
    lose exact statutory references and degrade on Arabic morphological variants.
    """

    def __init__(self, embedding_dim: int = 16) -> None:
        self.embedding_dim = embedding_dim
        self._vectorizer = TfidfVectorizer(
            tokenizer=tokenize_naive,
            token_pattern=None,
            lowercase=False,
            sublinear_tf=False,
        )
        self._svd: Optional[TruncatedSVD] = None
        self._chunks: List[DocumentChunk] = []
        self._dense_matrix: Optional[np.ndarray] = None

    def index(self, chunks: List[DocumentChunk]) -> None:
        self._chunks = list(chunks)
        texts = [f"{c.title} {c.text}" for c in self._chunks]
        sparse_mat = self._vectorizer.fit_transform(texts)
        n_components = min(self.embedding_dim, max(2, min(sparse_mat.shape) - 1))
        self._svd = TruncatedSVD(n_components=n_components, random_state=42)
        projected = self._svd.fit_transform(sparse_mat)
        self._dense_matrix = normalize(projected, norm="l2")

    def search(
        self,
        query: str,
        top_k: int = 10,
        framework_filter: Optional[str] = None,
    ) -> List[Tuple[DocumentChunk, float]]:
        if not self._chunks or self._dense_matrix is None or self._svd is None:
            return []
        q_sparse = self._vectorizer.transform([query])
        q_proj = self._svd.transform(q_sparse)
        q_dense = normalize(q_proj, norm="l2")[0]
        scores = np.asarray(self._dense_matrix @ q_dense).ravel()

        ranked_indices = np.argsort(-scores)
        results: List[Tuple[DocumentChunk, float]] = []
        for idx in ranked_indices:
            chunk = self._chunks[int(idx)]
            if framework_filter and chunk.framework.lower() != framework_filter.lower():
                continue
            results.append((chunk, float(max(0.0, scores[int(idx)]))))
            if len(results) >= top_k:
                break
        return results


class BilingualDenseRetriever(BaseDenseRetriever):
    """Production dense retriever supporting local multilingual vectors, BGE-M3, or OpenAI."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.provider = settings.embedder_provider
        self._chunks: List[DocumentChunk] = []

        # Local bilingual subword + word dense encoder (zero-cost deterministic mirror)
        self._word_vec = TfidfVectorizer(
            tokenizer=lambda s: tokenize_bilingual(s, remove_stopwords=True, add_cross_lingual_anchors=True),
            token_pattern=None,
            lowercase=False,
            sublinear_tf=True,
            ngram_range=(1, 2),
        )
        self._char_vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            sublinear_tf=True,
            min_df=1,
        )
        self._word_matrix = None
        self._char_matrix = None

        # Optional neural embedder
        self._hf_model = None
        self._dense_embeddings: Optional[np.ndarray] = None

    def _encode_neural(self, texts: List[str]) -> np.ndarray:
        if self.provider == "huggingface":
            if self._hf_model is None:
                from sentence_transformers import SentenceTransformer  # type: ignore

                self._hf_model = SentenceTransformer(self.settings.hf_embedding_model)
            vecs = self._hf_model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
            return np.asarray(vecs, dtype=np.float32)

        if self.provider == "openai":
            from openai import OpenAI  # type: ignore

            client = OpenAI(api_key=self.settings.openai_api_key)
            resp = client.embeddings.create(model=self.settings.openai_embedding_model, input=texts)
            vecs = np.asarray([d.embedding for d in resp.data], dtype=np.float32)
            norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
            return vecs / norms

        raise ValueError(f"Unsupported neural embedder provider: {self.provider}")

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """Public embedding helper used by Qdrant store in neural mode."""
        if self.provider in ("huggingface", "openai"):
            return self._encode_neural(texts)
        norm_texts = [normalize_arabic_orthography(t).lower() for t in texts]
        mat = self._char_vec.transform(norm_texts).toarray().astype(np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12
        return mat / norms

    def index(self, chunks: List[DocumentChunk]) -> None:
        self._chunks = list(chunks)
        texts = [f"{c.framework} {c.section} {c.title} {c.text}" for c in self._chunks]

        if self.provider in ("huggingface", "openai"):
            self._dense_embeddings = self._encode_neural(texts)
            return

        norm_texts = [normalize_arabic_orthography(t).lower() for t in texts]
        self._word_matrix = self._word_vec.fit_transform(texts)
        self._char_matrix = self._char_vec.fit_transform(norm_texts)

    def search(
        self,
        query: str,
        top_k: int = 12,
        framework_filter: Optional[str] = None,
    ) -> List[Tuple[DocumentChunk, float]]:
        if not self._chunks:
            return []

        if self.provider in ("huggingface", "openai") and self._dense_embeddings is not None:
            q_vec = self._encode_neural([query])[0]
            scores = self._dense_embeddings @ q_vec
        else:
            q_word = self._word_vec.transform([query])
            q_char = self._char_vec.transform([normalize_arabic_orthography(query).lower()])
            word_scores = np.asarray((self._word_matrix @ q_word.T).toarray()).ravel()
            char_scores = np.asarray((self._char_matrix @ q_char.T).toarray()).ravel()
            scores = 0.65 * word_scores + 0.35 * char_scores

        ranked_indices = np.argsort(-scores)
        results: List[Tuple[DocumentChunk, float]] = []
        for idx in ranked_indices:
            chunk = self._chunks[int(idx)]
            if framework_filter and chunk.framework.lower() != framework_filter.lower():
                continue
            results.append((chunk, float(scores[int(idx)])))
            if len(results) >= top_k:
                break
        return results
