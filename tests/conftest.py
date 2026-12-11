from __future__ import annotations

from pathlib import Path

import pytest
from qdrant_client import QdrantClient

from docmind.embeddings import HashingEmbedder
from docmind.llm.fake import FakeLLM
from docmind.rag import RAGService
from docmind.retrieval import Retriever
from docmind.storage import FileStore
from docmind.vectorstore import QdrantStore

SAMPLE_DOCS = Path(__file__).resolve().parent.parent / "sample_docs"


@pytest.fixture
def embedder() -> HashingEmbedder:
    return HashingEmbedder(dim=256)


@pytest.fixture
def store(embedder: HashingEmbedder) -> QdrantStore:
    return QdrantStore(QdrantClient(location=":memory:"), "test", embedder.dim)


@pytest.fixture
def service(embedder: HashingEmbedder, store: QdrantStore, tmp_path: Path) -> RAGService:
    retriever = Retriever(embedder, store, candidate_k=10)
    return RAGService(
        embedder,
        store,
        retriever,
        FakeLLM(),
        files=FileStore(tmp_path / "files"),
        chunk_size=300,
        chunk_overlap=50,
    )


@pytest.fixture
def indexed_service(service: RAGService) -> RAGService:
    for f in sorted(SAMPLE_DOCS.glob("*.md")):
        service.ingest_file(f)
    return service
