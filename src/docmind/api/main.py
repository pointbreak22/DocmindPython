"""FastAPI application: upload documents, search, and ask questions with streamed answers."""

from __future__ import annotations

import json
import tempfile
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from anyio import to_thread
from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse

from docmind import __version__
from docmind.api.schemas import DocumentOut, HealthOut, QueryRequest, SearchHitOut
from docmind.config import get_settings
from docmind.ingestion import SUPPORTED_EXTENSIONS
from docmind.llm import LLMError
from docmind.models import Answer, IngestReport
from docmind.rag import RAGService

MAX_UPLOAD_BYTES = 50 * 1024 * 1024


def get_service(request: Request) -> RAGService:
    return request.app.state.service  # type: ignore[no-any-return]


Service = Annotated[RAGService, Depends(get_service)]


def create_app(service: RAGService | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if service is not None:
            app.state.service = service
        else:
            from docmind.container import build_service

            app.state.service = await to_thread.run_sync(build_service, get_settings())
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
    async def upload(svc: Service, files: Annotated[list[UploadFile], File()]) -> list[IngestReport]:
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
                reports.append(await to_thread.run_sync(svc.ingest_file, path, name))
        return reports

    @app.get("/documents", response_model=list[DocumentOut])
    async def list_documents(svc: Service) -> list[dict[str, object]]:
        return await to_thread.run_sync(svc.store.list_documents)

    @app.delete("/documents/{doc_id}", status_code=204)
    async def delete_document(svc: Service, doc_id: str) -> None:
        await to_thread.run_sync(svc.store.delete_document, doc_id)

    @app.post("/search", response_model=list[SearchHitOut])
    async def search(svc: Service, req: QueryRequest) -> list[SearchHitOut]:
        hits = await svc.search(req.question, req.top_k, req.doc_ids)
        return [SearchHitOut(score=h.score, chunk=h.chunk) for h in hits]

    @app.post("/ask", response_model=Answer)
    async def ask(svc: Service, req: QueryRequest) -> Answer:
        try:
            return await svc.ask(req.question, req.top_k, req.doc_ids)
        except LLMError as e:
            raise HTTPException(502, str(e)) from e

    @app.post("/ask/stream")
    async def ask_stream(svc: Service, req: QueryRequest) -> StreamingResponse:
        """Server-Sent Events: one `citations` event, then `token` events, then `done`."""
        hits = await svc.search(req.question, req.top_k, req.doc_ids)

        def sse(event: str, data: object) -> str:
            return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

        async def events() -> AsyncIterator[str]:
            yield sse("citations", [c.model_dump() for c in svc.citations(hits)])
            try:
                async for delta in svc.stream_answer(req.question, hits):
                    yield sse("token", delta)
            except LLMError as e:
                yield sse("error", str(e))
            yield sse("done", {"model": svc.llm.name})

        return StreamingResponse(events(), media_type="text/event-stream")

    return app


app = create_app()
