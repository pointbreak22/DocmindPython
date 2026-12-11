"""Dense retrieval with an optional cross-encoder reranking stage."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from docmind.embeddings import Embedder
from docmind.models import SearchHit
from docmind.vectorstore import QdrantStore


class Reranker(Protocol):
    def rerank(self, query: str, hits: list[SearchHit]) -> list[SearchHit]: ...


class CrossEncoderReranker:
    """Re-scores (query, chunk) pairs jointly: slower than bi-encoders, but more precise."""

    def __init__(self, model_name: str) -> None:
        from sentence_transformers import CrossEncoder

        self._model = CrossEncoder(model_name)

    def rerank(self, query: str, hits: list[SearchHit]) -> list[SearchHit]:
        if not hits:
            return hits
        scores = self._model.predict([(query, h.chunk.text) for h in hits])
        rescored = [h.model_copy(update={"score": float(s)}) for h, s in zip(hits, scores, strict=True)]
        return sorted(rescored, key=lambda h: h.score, reverse=True)


class Retriever:
    def __init__(
        self,
        embedder: Embedder,
        store: QdrantStore,
        reranker: Reranker | None = None,
        candidate_k: int = 20,
        min_score: float = 0.0,
    ) -> None:
        self.embedder = embedder
        self.store = store
        self.reranker = reranker
        self.candidate_k = candidate_k
        self.min_score = min_score

    def retrieve(self, query: str, top_k: int = 5, doc_ids: Sequence[str] | None = None) -> list[SearchHit]:
        vector = self.embedder.embed_query(query)
        limit = max(top_k, self.candidate_k) if self.reranker else top_k
        hits = self.store.search(vector, limit=limit, doc_ids=doc_ids)
        if self.reranker:
            hits = self.reranker.rerank(query, hits)
        else:
            hits = [h for h in hits if h.score >= self.min_score]
        return hits[:top_k]
