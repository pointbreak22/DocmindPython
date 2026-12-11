"""UI state. The UI is a thin client of the DocMind REST API (no RAG logic lives here)."""

from __future__ import annotations

import dataclasses
import json
import os

import httpx
import reflex as rx

API_URL = os.getenv("DOCMIND_API_URL", "http://localhost:8000").rstrip("/")
# Address of the API as seen from the user's browser (differs from API_URL inside Docker)
PUBLIC_API_URL = os.getenv("DOCMIND_PUBLIC_API_URL", API_URL).rstrip("/")
HISTORY_MESSAGES = 6


@dataclasses.dataclass
class Citation:
    index: int
    doc_id: str
    title: str
    source: str
    snippet: str
    score: float
    page: int = 0  # 0 = no page (non-PDF)
    url: str = ""


@dataclasses.dataclass
class Message:
    role: str  # "user" | "assistant"
    content: str
    citations: list[Citation] = dataclasses.field(default_factory=list)
    model: str = ""
    mode: str = ""
    error: bool = False


@dataclasses.dataclass
class Doc:
    doc_id: str
    title: str
    source: str
    chunks: int
    pages: int = 0
    has_file: bool = False
    url: str = ""


SUGGESTIONS = [
    "Сколько дней отпуска можно перенести на следующий год?",
    "What does error E-4471 mean?",
    "Why does chunk overlap matter in RAG?",
]

MODES = {"hybrid": "Гибрид", "dense": "По смыслу", "sparse": "По словам"}


def _file_url(doc_id: str, page: int = 0) -> str:
    url = f"{PUBLIC_API_URL}/documents/{doc_id}/file"
    return f"{url}#page={page}" if page else url


class State(rx.State):
    messages: list[Message] = []
    documents: list[Doc] = []
    selected: list[str] = []
    top_k: int = 5
    search_mode: str = "hybrid"
    loading: bool = False
    uploading: bool = False
    api_ok: bool = True
    llm_name: str = ""
    panel_open: bool = False  # documents panel on phones (always shown on desktop)

    @rx.event
    def toggle_panel(self):
        self.panel_open = not self.panel_open

    @rx.var
    def total_chunks(self) -> int:
        return sum(d.chunks for d in self.documents)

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
        self.documents = [Doc(**d, url=_file_url(d["doc_id"]) if d.get("has_file") else "") for d in docs]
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
    def clear_selection(self):
        self.selected = []

    @rx.event
    def set_top_k(self, value: list[int | float]):
        self.top_k = int(value[0])

    @rx.event
    def set_search_mode(self, value: str | list[str]):
        value = value[0] if isinstance(value, list) else value
        if value in MODES:
            self.search_mode = value

    @rx.event
    def clear_chat(self):
        self.messages = []

    @rx.event
    def copy_answer(self, text: str):
        return [rx.set_clipboard(text), rx.toast.info("Ответ скопирован")]

    # ---------- chat ----------
    @rx.event
    def ask(self, form_data: dict):
        question = (form_data.get("question") or "").strip()
        if not question or self.loading:
            return None
        return self._start(question)

    @rx.event
    def ask_suggestion(self, question: str):
        if self.loading:
            return None
        return self._start(question)

    @rx.event
    def regenerate(self):
        """Ask the last question again (e.g. after switching the search mode)."""
        if self.loading or len(self.messages) < 2 or self.messages[-1].role != "assistant":
            return None
        self.messages = self.messages[:-1]
        question = self.messages.pop().content
        return self._start(question)

    def _start(self, question: str):
        self.messages.append(Message(role="user", content=question))
        self.messages.append(Message(role="assistant", content=""))
        self.loading = True
        # A new question always jumps to the bottom, even if the user had scrolled up.
        return [rx.call_script("window.__docmindStick && window.__docmindStick()"), State.stream_answer]

    def _update_last(self, **changes) -> None:
        self.messages[-1] = dataclasses.replace(self.messages[-1], **changes)

    def _history(self) -> list[dict[str, str]]:
        """Previous turns (without the pending question/answer pair), for follow-ups."""
        turns = [
            {"role": m.role, "content": m.content} for m in self.messages[:-2] if m.content and not m.error
        ]
        return turns[-HISTORY_MESSAGES:]

    @rx.event(background=True)
    async def stream_answer(self):
        async with self:
            body = {
                "question": self.messages[-2].content,
                "top_k": self.top_k,
                "doc_ids": self.selected or None,
                "mode": self.search_mode,
                "history": self._history(),
            }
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
                            cits = []
                            for c in data:
                                page = c.get("page") or 0
                                c = {k: v for k, v in c.items() if k in Citation.__dataclass_fields__}
                                c["page"] = page
                                cits.append(Citation(**c, url=_file_url(c["doc_id"], page)))
                            self._update_last(citations=cits)
                        elif event == "token":
                            self._update_last(content=self.messages[-1].content + data)
                        elif event == "error":
                            self._update_last(content=data, error=True)
                        elif event == "done":
                            self._update_last(
                                model=data.get("model", ""), mode=MODES.get(data.get("mode", ""), "")
                            )
        except httpx.HTTPError as e:
            async with self:
                self._update_last(content=f"Не удалось получить ответ: {e}", error=True)
        finally:
            async with self:
                self.loading = False
