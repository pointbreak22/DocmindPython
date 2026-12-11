"""UI state. The UI is a thin client of the DocMind REST API (no RAG logic lives here)."""

from __future__ import annotations

import dataclasses
import json
import os

import httpx
import reflex as rx

API_URL = os.getenv("DOCMIND_API_URL", "http://localhost:8000").rstrip("/")


@dataclasses.dataclass
class Citation:
    index: int
    title: str
    source: str
    snippet: str
    score: float
    page: int = 0  # 0 = no page (non-PDF)


@dataclasses.dataclass
class Message:
    role: str  # "user" | "assistant"
    content: str
    citations: list[Citation] = dataclasses.field(default_factory=list)
    model: str = ""
    error: bool = False


@dataclasses.dataclass
class Doc:
    doc_id: str
    title: str
    source: str
    chunks: int


SUGGESTIONS = [
    "Сколько дней отпуска можно перенести на следующий год?",
    "Which algorithm does Qdrant use for indexing?",
    "Why does chunk overlap matter in RAG?",
]


class State(rx.State):
    messages: list[Message] = []
    documents: list[Doc] = []
    selected: list[str] = []
    top_k: int = 5
    loading: bool = False
    uploading: bool = False
    api_ok: bool = True
    llm_name: str = ""

    # ---------- documents ----------
    @rx.event
    async def load_documents(self):
        try:
            async with httpx.AsyncClient(timeout=10) as client:
                health = (await client.get(f"{API_URL}/health")).json()
                docs = (await client.get(f"{API_URL}/documents")).json()
        except httpx.HTTPError:
            self.api_ok = False
            return
        self.api_ok = True
        self.llm_name = health.get("llm", "")
        self.documents = [Doc(**d) for d in docs]
        known = {d.doc_id for d in self.documents}
        self.selected = [s for s in self.selected if s in known]

    @rx.event
    async def handle_upload(self, files: list[rx.UploadFile]):
        if not files:
            yield rx.toast.warning("Выберите файлы для загрузки")
            return
        self.uploading = True
        yield
        payload = [("files", (f.name, await f.read(), "application/octet-stream")) for f in files]
        try:
            async with httpx.AsyncClient(timeout=600) as client:
                r = await client.post(f"{API_URL}/documents", files=payload)
            r.raise_for_status()
            total = sum(item["chunks"] for item in r.json())
            yield rx.toast.success(f"Проиндексировано файлов: {len(files)}, фрагментов: {total}")
        except httpx.HTTPStatusError as e:
            yield rx.toast.error(e.response.json().get("detail", "Ошибка загрузки"))
        except httpx.HTTPError:
            yield rx.toast.error("API недоступен")
        finally:
            self.uploading = False
        yield rx.clear_selected_files("upload")
        yield State.load_documents

    @rx.event
    async def delete_document(self, doc_id: str):
        async with httpx.AsyncClient(timeout=30) as client:
            await client.delete(f"{API_URL}/documents/{doc_id}")
        return State.load_documents

    @rx.event
    def toggle_selected(self, doc_id: str, checked: bool):
        if checked and doc_id not in self.selected:
            self.selected.append(doc_id)
        elif not checked and doc_id in self.selected:
            self.selected.remove(doc_id)

    @rx.event
    def set_top_k(self, value: list[int | float]):
        self.top_k = int(value[0])

    @rx.event
    def clear_chat(self):
        self.messages = []

    # ---------- chat ----------
    @rx.event
    def ask(self, form_data: dict):
        question = (form_data.get("question") or "").strip()
        if not question or self.loading:
            return None
        return self._start(question)

    @rx.event
    def ask_suggestion(self, question: str):
        return self._start(question)

    def _start(self, question: str):
        self.messages.append(Message(role="user", content=question))
        self.messages.append(Message(role="assistant", content=""))
        self.loading = True
        return State.stream_answer(question)

    def _update_last(self, **changes) -> None:
        self.messages[-1] = dataclasses.replace(self.messages[-1], **changes)

    @rx.event(background=True)
    async def stream_answer(self, question: str):
        async with self:
            body = {"question": question, "top_k": self.top_k, "doc_ids": self.selected or None}
        event = ""
        try:
            async with (
                httpx.AsyncClient(timeout=httpx.Timeout(300, connect=10)) as client,
                client.stream("POST", f"{API_URL}/ask/stream", json=body) as resp,
            ):
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if line.startswith("event: "):
                        event = line[7:]
                        continue
                    if not line.startswith("data: "):
                        continue
                    data = json.loads(line[6:])
                    async with self:
                        if event == "citations":
                            cits = [Citation(**{**c, "page": c.get("page") or 0}) for c in data]
                            self._update_last(citations=cits)
                        elif event == "token":
                            self._update_last(content=self.messages[-1].content + data)
                        elif event == "error":
                            self._update_last(content=data, error=True)
                        elif event == "done":
                            self._update_last(model=data.get("model", ""))
        except httpx.HTTPError as e:
            async with self:
                self._update_last(content=f"Не удалось получить ответ: {e}", error=True)
        finally:
            async with self:
                self.loading = False
