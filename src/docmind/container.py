"""Builds the object graph from settings (simple composition root)."""

from __future__ import annotations

from docmind.config import Settings
from docmind.embeddings import Embedder, HashingEmbedder, SentenceTransformerEmbedder
from docmind.llm import build_llm
from docmind.rag import RAGService
from docmind.retrieval import CrossEncoderReranker, Retriever
from docmind.sparse import BM25Encoder
from docmind.storage import FileStore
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
    bm25 = BM25Encoder()
    retriever = Retriever(
        embedder,
        store,
        reranker,
        bm25=bm25,
        candidate_k=settings.candidate_k,
        min_score=settings.min_score,
        default_mode=settings.search_mode,
    )
    return RAGService(
        embedder,
        store,
        retriever,
        build_llm(settings),
        files=FileStore(settings.data_dir),
        bm25=bm25,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        top_k=settings.top_k,
        history_turns=settings.history_turns,
    )
