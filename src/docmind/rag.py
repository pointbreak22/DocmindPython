"""The RAG pipeline: ingest files, retrieve relevant chunks, generate a cited answer."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from pathlib import Path

from anyio import to_thread

from docmind.embeddings import Embedder
from docmind.ingestion import chunk_document, load_document
from docmind.llm.base import LLM
from docmind.models import Answer, Citation, IngestReport, SearchHit
from docmind.prompts import SYSTEM_PROMPT, build_user_prompt
from docmind.retrieval import Retriever
from docmind.vectorstore import QdrantStore


class RAGService:
    def __init__(
        self,
        embedder: Embedder,
        store: QdrantStore,
        retriever: Retriever,
        llm: LLM,
        chunk_size: int = 800,
        chunk_overlap: int = 150,
        top_k: int = 5,
    ) -> None:
        self.embedder = embedder
        self.store = store
        self.retriever = retriever
        self.llm = llm
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.top_k = top_k

    # ---------- ingestion (CPU-bound, sync) ----------
    def ingest_file(self, path: str | Path, source_name: str | None = None) -> IngestReport:
        doc = load_document(path)
        if source_name:
            doc = doc.model_copy(update={"source": source_name})
        chunks = chunk_document(doc, self.chunk_size, self.chunk_overlap)
        self.store.delete_document(doc.doc_id)  # re-ingest replaces older versions
        if chunks:
            vectors = self.embedder.embed_documents([c.text for c in chunks])
            self.store.upsert(chunks, vectors)
        return IngestReport(source=doc.source, doc_id=doc.doc_id, chunks=len(chunks))

    # ---------- retrieval ----------
    async def search(
        self, query: str, top_k: int | None = None, doc_ids: Sequence[str] | None = None
    ) -> list[SearchHit]:
        return await to_thread.run_sync(lambda: self.retriever.retrieve(query, top_k or self.top_k, doc_ids))

    @staticmethod
    def citations(hits: list[SearchHit]) -> list[Citation]:
        return [
            Citation(
                index=i,
                source=h.chunk.source,
                title=h.chunk.title,
                page=h.chunk.page,
                snippet=h.chunk.text[:300],
                score=round(h.score, 4),
            )
            for i, h in enumerate(hits, start=1)
        ]

    # ---------- generation ----------
    async def stream_answer(self, question: str, hits: list[SearchHit]) -> AsyncIterator[str]:
        if not hits:
            yield "Не нашёл ничего подходящего в загруженных документах. / No relevant documents found."
            return
        async for delta in self.llm.stream(SYSTEM_PROMPT, build_user_prompt(question, hits)):
            yield delta

    async def ask(
        self, question: str, top_k: int | None = None, doc_ids: Sequence[str] | None = None
    ) -> Answer:
        hits = await self.search(question, top_k, doc_ids)
        text = "".join([d async for d in self.stream_answer(question, hits)])
        return Answer(
            question=question,
            answer=text.strip(),
            citations=self.citations(hits),
            model=self.llm.name,
        )
