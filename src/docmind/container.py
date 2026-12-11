"""Builds the object graph from settings (simple composition root)."""

from __future__ import annotations

from docmind.config import Settings
from docmind.embeddings import Embedder, HashingEmbedder, SentenceTransformerEmbedder
from docmind.llm import build_llm
from docmind.rag import RAGService
from docmind.retrieval import CrossEncoderReranker, Retriever
from docmind.vectorstore import QdrantStore


def build_service(settings: Settings, embedder: Embedder | None = None) -> RAGService:
    if embedder is None:
        embedder = (
            HashingEmbedder()  # offline mode: no model download, lower quality
            if settings.embedding_model == "hashing"
            else SentenceTransformerEmbedder(settings.embedding_model)
        )
    store = QdrantStore.from_url(settings.qdrant_url, settings.collection, embedder.dim)
    reranker = CrossEncoderReranker(settings.reranker_model) if settings.reranker_model else None
    retriever = Retriever(
        embedder, store, reranker, candidate_k=settings.candidate_k, min_score=settings.min_score
    )
    return RAGService(
        embedder,
        store,
        retriever,
        build_llm(settings),
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        top_k=settings.top_k,
    )
