"""Production Qdrant Hybrid Vector Store (Dense + Sparse BM25 + Native RRF Fusion)."""

import uuid
from typing import List, Optional, Tuple

from src.config import Settings
from src.retrieval.bm25 import ArabicBM25Retriever
from src.retrieval.dense import BilingualDenseRetriever
from src.schemas import DocumentChunk

try:
    from qdrant_client import QdrantClient, models  # type: ignore

    QDRANT_AVAILABLE = True
except ImportError:
    QdrantClient = None
    models = None
    QDRANT_AVAILABLE = False


class QdrantHybridStore:
    """Manages a Qdrant collection with named dense + sparse vectors and native RRF."""

    def __init__(
        self,
        settings: Settings,
        dense_retriever: BilingualDenseRetriever,
        bm25_retriever: ArabicBM25Retriever,
    ) -> None:
        if not QDRANT_AVAILABLE:
            raise ImportError("qdrant-client is not installed. Install with: pip install -r requirements-full.txt")

        self.settings = settings
        self.dense = dense_retriever
        self.bm25 = bm25_retriever
        self.collection = settings.qdrant_collection
        self.client = QdrantClient(
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key or None,
            timeout=30.0,
        )

    def ensure_and_upsert(self, chunks: List[DocumentChunk]) -> int:
        """Create/recreate hybrid collection and upsert all bilingual chunks."""
        texts = [f"{c.framework} {c.section} {c.title} {c.text}" for c in chunks]
        dense_vecs = self.dense.embed_texts(texts)
        dim = int(dense_vecs.shape[1])

        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config={
                    "dense": models.VectorParams(size=dim, distance=models.Distance.COSINE),
                },
                sparse_vectors_config={
                    "bm25_sparse": models.SparseVectorParams(
                        modifier=models.Modifier.IDF,
                    ),
                },
            )

        points = []
        for chunk, vec in zip(chunks, dense_vecs):
            s_idx, s_val = self.bm25.to_sparse_vector(f"{chunk.framework} {chunk.section} {chunk.title} {chunk.text}")
            point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk.chunk_id))
            points.append(
                models.PointStruct(
                    id=point_id,
                    vector={
                        "dense": vec.tolist(),
                        "bm25_sparse": models.SparseVector(indices=s_idx, values=s_val),
                    },
                    payload=chunk.model_dump(),
                )
            )

        self.client.upsert(collection_name=self.collection, points=points, wait=True)
        return len(points)

    def hybrid_search(
        self,
        query: str,
        top_k: int = 12,
        framework_filter: Optional[str] = None,
    ) -> List[Tuple[DocumentChunk, float]]:
        """Execute Qdrant native Hybrid Prefetch (Dense + Sparse) with RRF Fusion."""
        q_dense = self.dense.embed_texts([query])[0].tolist()
        s_idx, s_val = self.bm25.to_sparse_vector(query)

        q_filter = None
        if framework_filter:
            q_filter = models.Filter(
                must=[models.FieldCondition(key="framework", match=models.MatchValue(value=framework_filter))]
            )

        prefetches = [
            models.Prefetch(query=q_dense, using="dense", limit=top_k * 2, filter=q_filter),
        ]
        if s_idx:
            prefetches.append(
                models.Prefetch(
                    query=models.SparseVector(indices=s_idx, values=s_val),
                    using="bm25_sparse",
                    limit=top_k * 2,
                    filter=q_filter,
                )
            )

        response = self.client.query_points(
            collection_name=self.collection,
            prefetch=prefetches,
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=top_k,
            with_payload=True,
        )

        results: List[Tuple[DocumentChunk, float]] = []
        for pt in response.points:
            chunk = DocumentChunk.model_validate(pt.payload)
            results.append((chunk, float(pt.score)))
        return results
