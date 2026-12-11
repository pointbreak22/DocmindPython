"""FastAPI application: upload documents, search, and ask questions with streamed answers."""

from __future__ import annotations

import json
import tempfile
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from anyio import to_thread
from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

from docmind import __version__
from docmind.api.schemas import (
    ChatAsk,
    ChatCreate,
    ChatUpdate,
    DocumentOut,
    HealthOut,
    QueryRequest,
    SearchHitOut,
)
from docmind.chats import Chat, ChatMessage, ChatNotFoundError, ChatStore
from docmind.config import get_settings
from docmind.ingestion import SUPPORTED_EXTENSIONS
from docmind.llm import LLMError
from docmind.models import Answer, IngestReport, Turn
from docmind.rag import RAGService

MAX_UPLOAD_BYTES = 50 * 1024 * 1024


def get_service(request: Request) -> RAGService:
    return request.app.state.service  # type: ignore[no-any-return]


Service = Annotated[RAGService, Depends(get_service)]


def get_chats(request: Request) -> ChatStore:
    return request.app.state.chats  # type: ignore[no-any-return]


Chats = Annotated[ChatStore, Depends(get_chats)]


def sse(event: str, data: object) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _ingest(svc: RAGService, path: Path, name: str) -> IngestReport:
    return svc.ingest_file(path, name, keep_original=True)


def create_app(service: RAGService | None = None, chats: ChatStore | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if service is not None:
            app.state.service = service
            app.state.chats = chats or ChatStore(":memory:")
        else:
            from docmind.container import build_service

            settings = get_settings()
            app.state.service = await to_thread.run_sync(build_service, settings)
            app.state.chats = chats or ChatStore(settings.chats_db)
        yield

    app = FastAPI(
        title="DocMind",
        version=__version__,
        description="Semantic search and grounded Q&A over your own documents.",
        lifespan=lifespan,
    )

    @app.get("/health", response_model=HealthOut)
    async def health(svc: Service) -> HealthOut:
        return HealthOut(status="ok", chunks=svc.store.count(), llm=svc.llm.name)

    @app.post("/documents", response_model=list[IngestReport], status_code=201)
    async def upload(
        svc: Service,
        store: Chats,
        files: Annotated[list[UploadFile], File()],
        chat_id: Annotated[
            str | None, Query(description="Attach the uploaded documents to this chat")
        ] = None,
    ) -> list[IngestReport]:
        reports = []
        for f in files:
            name = Path(f.filename or "upload").name
            suffix = Path(name).suffix.lower()
            if suffix not in SUPPORTED_EXTENSIONS:
                raise HTTPException(415, f"{name}: unsupported type, use {sorted(SUPPORTED_EXTENSIONS)}")
            data = await f.read()
            if len(data) > MAX_UPLOAD_BYTES:
                raise HTTPException(413, f"{name}: file is larger than 50 MB")
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / f"doc{suffix}"
                path.write_bytes(data)
                reports.append(await to_thread.run_sync(_ingest, svc, path, name))
        if chat_id:
            try:
                store.attach(chat_id, [r.doc_id for r in reports])
            except ChatNotFoundError as e:
                raise HTTPException(404, str(e)) from e
        return reports

    @app.get("/documents", response_model=list[DocumentOut])
    async def list_documents(svc: Service) -> list[dict[str, object]]:
        docs = await to_thread.run_sync(svc.store.list_documents)
        for d in docs:
            d["has_file"] = bool(svc.files and svc.files.get(str(d["doc_id"])))
        return docs

    @app.get("/documents/{doc_id}/file", response_class=FileResponse)
    async def get_document_file(svc: Service, doc_id: str) -> FileResponse:
        """The original uploaded file, shown inline (PDF viewers honour `#page=N`)."""
        try:
            path = svc.files.get(doc_id) if svc.files else None
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        if path is None:
            raise HTTPException(404, "Original file not stored for this document")
        # Markdown and text are shown as plain text instead of being downloaded
        media = "text/plain; charset=utf-8" if path.suffix in {".md", ".markdown", ".txt"} else None
        return FileResponse(path, media_type=media, content_disposition_type="inline")

    @app.delete("/documents/{doc_id}", status_code=204)
    async def delete_document(svc: Service, store: Chats, doc_id: str) -> None:
        try:
            await to_thread.run_sync(svc.delete_document, doc_id)
            store.forget_document(doc_id)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e

    @app.post("/search", response_model=list[SearchHitOut])
    async def search(svc: Service, req: QueryRequest) -> list[SearchHitOut]:
        hits = await svc.search(req.question, req.top_k, req.doc_ids, req.mode)
        return [SearchHitOut(score=h.score, chunk=h.chunk) for h in hits]

    @app.post("/ask", response_model=Answer)
    async def ask(svc: Service, req: QueryRequest) -> Answer:
        try:
            return await svc.ask(req.question, req.top_k, req.doc_ids, req.history, req.mode)
        except LLMError as e:
            raise HTTPException(502, str(e)) from e

    @app.post("/ask/stream")
    async def ask_stream(svc: Service, req: QueryRequest) -> StreamingResponse:
        """Server-Sent Events: one `citations` event, then `token` events, then `done`."""
        query = svc.retrieval_query(req.question, req.history)
        hits = await svc.search(query, req.top_k, req.doc_ids, req.mode)

        async def events() -> AsyncIterator[str]:
            yield sse("citations", [c.model_dump() for c in svc.citations(hits)])
            try:
                async for delta in svc.stream_answer(req.question, hits, req.history):
                    yield sse("token", delta)
            except LLMError as e:
                yield sse("error", str(e))
            yield sse("done", {"model": svc.llm.name, "mode": req.mode or svc.retriever.default_mode})

        return StreamingResponse(events(), media_type="text/event-stream")

    # ---------- chats ----------
    @app.exception_handler(ChatNotFoundError)
    async def _chat_not_found(_: Request, exc: ChatNotFoundError) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    @app.get("/chats", response_model=list[Chat])
    async def list_chats(store: Chats) -> list[Chat]:
        return store.all()

    @app.post("/chats", response_model=Chat, status_code=201)
    async def create_chat(store: Chats, req: ChatCreate) -> Chat:
        return store.create(req.title, req.doc_ids, req.top_k, req.mode)

    @app.get("/chats/{chat_id}", response_model=Chat)
    async def get_chat(store: Chats, chat_id: str) -> Chat:
        return store.get(chat_id)

    @app.patch("/chats/{chat_id}", response_model=Chat)
    async def update_chat(store: Chats, chat_id: str, req: ChatUpdate) -> Chat:
        """Rename, change attached documents, or save search settings."""
        return store.update(chat_id, req.title, req.doc_ids, req.top_k, req.mode)

    @app.delete("/chats/{chat_id}", status_code=204)
    async def delete_chat(store: Chats, chat_id: str) -> None:
        store.delete(chat_id)

    @app.get("/chats/{chat_id}/messages", response_model=list[ChatMessage])
    async def chat_messages(store: Chats, chat_id: str) -> list[ChatMessage]:
        return store.messages(chat_id)

    @app.delete("/chats/{chat_id}/messages", status_code=204)
    async def clear_chat(store: Chats, chat_id: str) -> None:
        store.clear(chat_id)

    @app.post("/chats/{chat_id}/ask/stream")
    async def chat_ask_stream(svc: Service, store: Chats, chat_id: str, req: ChatAsk) -> StreamingResponse:
        """Like /ask/stream, but scoped to the chat's documents and settings; both the question
        and the answer are saved to the chat's history."""
        chat = store.get(chat_id)
        question = req.question
        if req.regenerate:
            question = store.drop_last_exchange(chat_id) or question
        history = [
            Turn(role=m.role, content=m.content)  # type: ignore[arg-type]
            for m in store.messages(chat_id)
            if not m.error and m.content
        ][-20:]
        mode = chat.mode if chat.mode in ("hybrid", "dense", "sparse") else None
        hits = await svc.search(
            svc.retrieval_query(question, history),
            chat.top_k,
            chat.doc_ids or None,
            mode,  # type: ignore[arg-type]
        )
        citations = svc.citations(hits)
        store.add_message(chat_id, "user", question)

        async def events() -> AsyncIterator[str]:
            yield sse("citations", [c.model_dump() for c in citations])
            parts: list[str] = []
            error = False
            try:
                async for delta in svc.stream_answer(question, hits, history):
                    parts.append(delta)
                    yield sse("token", delta)
            except LLMError as e:
                parts, error = [str(e)], True
                yield sse("error", str(e))
            finally:
                store.add_message(
                    chat_id, "assistant", "".join(parts).strip(), citations, svc.llm.name, chat.mode, error
                )
            yield sse("done", {"model": svc.llm.name, "mode": chat.mode})

        return StreamingResponse(events(), media_type="text/event-stream")

    return app


app = create_app()
