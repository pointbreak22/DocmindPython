"""The RAG pipeline: ingest files, retrieve relevant chunks, generate a cited answer."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from pathlib import Path

from anyio import to_thread

from docmind.embeddings import Embedder
from docmind.ingestion import chunk_document, load_document
from docmind.llm.base import LLM, ChatMessage
from docmind.models import Answer, Citation, IngestReport, SearchHit, Turn
from docmind.prompts import SYSTEM_PROMPT, build_user_prompt
from docmind.retrieval import Retriever
from docmind.sparse import BM25Encoder
from docmind.storage import FileStore
from docmind.vectorstore import QdrantStore, SearchMode

NO_RESULTS = "Не нашёл ничего подходящего в загруженных документах. / No relevant documents found."


class RAGService:
    def __init__(
        self,
        embedder: Embedder,
        store: QdrantStore,
        retriever: Retriever,
        llm: LLM,
        files: FileStore | None = None,
        bm25: BM25Encoder | None = None,
        chunk_size: int = 800,
        chunk_overlap: int = 150,
        top_k: int = 5,
        history_turns: int = 6,
    ) -> None:
        self.embedder = embedder
        self.store = store
        self.retriever = retriever
        self.llm = llm
        self.files = files
        self.bm25 = bm25 or retriever.bm25
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.top_k = top_k
        self.history_turns = history_turns

    # ---------- ingestion (CPU-bound, sync) ----------
    def ingest_file(
        self, path: str | Path, source_name: str | None = None, keep_original: bool = False
    ) -> IngestReport:
        path = Path(path)
        doc = load_document(path)
        if source_name:
            doc = doc.model_copy(update={"source": source_name})
        chunks = chunk_document(doc, self.chunk_size, self.chunk_overlap)
        self.store.delete_document(doc.doc_id)  # re-ingest replaces older versions
        if chunks:
            texts = [c.text for c in chunks]
            dense = self.embedder.embed_documents(texts)
            sparse = [self.bm25.encode_document(t) for t in texts]
            self.store.upsert(chunks, dense, sparse)
        if keep_original and self.files:
            self.files.save(doc.doc_id, path, path.suffix)
        return IngestReport(source=doc.source, doc_id=doc.doc_id, chunks=len(chunks))

    def delete_document(self, doc_id: str) -> None:
        self.store.delete_document(doc_id)
        if self.files:
            self.files.delete(doc_id)

    # ---------- retrieval ----------
    @staticmethod
    def retrieval_query(question: str, history: Sequence[Turn] = ()) -> str:
        """A follow-up such as "and for sick leave?" is searched together with the previous question."""
        previous = next((t.content for t in reversed(history) if t.role == "user"), None)
        return f"{previous}\n{question}" if previous else question

    async def search(
        self,
        query: str,
        top_k: int | None = None,
        doc_ids: Sequence[str] | None = None,
        mode: SearchMode | None = None,
    ) -> list[SearchHit]:
        return await to_thread.run_sync(
            lambda: self.retriever.retrieve(query, top_k or self.top_k, doc_ids, mode)
        )

    @staticmethod
    def citations(hits: list[SearchHit]) -> list[Citation]:
        return [
            Citation(
                index=i,
                doc_id=h.chunk.doc_id,
                source=h.chunk.source,
                title=h.chunk.title,
                page=h.chunk.page,
                snippet=h.chunk.text[:300],
                score=round(h.score, 4),
            )
            for i, h in enumerate(hits, start=1)
        ]

    # ---------- generation ----------
    def build_messages(
        self, question: str, hits: list[SearchHit], history: Sequence[Turn] = ()
    ) -> list[ChatMessage]:
        """Recent history (alternating, starting with the user) + the question with its sources."""
        recent = list(history)[-self.history_turns :] if self.history_turns else []
        messages: list[ChatMessage] = []
        for turn in recent:
            if not turn.content.strip():
                continue
            if not messages and turn.role != "user":
                continue
            if messages and messages[-1]["role"] == turn.role:
                messages[-1] = {"role": turn.role, "content": messages[-1]["content"] + "\n\n" + turn.content}
            else:
                messages.append({"role": turn.role, "content": turn.content})
        if messages and messages[-1]["role"] == "user":
            messages.pop()  # an unanswered question: the new one replaces it
        messages.append({"role": "user", "content": build_user_prompt(question, hits)})
        return messages

    async def stream_answer(
        self, question: str, hits: list[SearchHit], history: Sequence[Turn] = ()
    ) -> AsyncIterator[str]:
        if not hits:
            yield NO_RESULTS
            return
        async for delta in self.llm.stream(SYSTEM_PROMPT, self.build_messages(question, hits, history)):
            yield delta

    async def ask(
        self,
        question: str,
        top_k: int | None = None,
        doc_ids: Sequence[str] | None = None,
        history: Sequence[Turn] = (),
        mode: SearchMode | None = None,
    ) -> Answer:
        hits = await self.search(self.retrieval_query(question, history), top_k, doc_ids, mode)
        text = "".join([d async for d in self.stream_answer(question, hits, history)])
        return Answer(
            question=question,
            answer=text.strip(),
            citations=self.citations(hits),
            model=self.llm.name,
        )
