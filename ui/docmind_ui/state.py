"""UI state. The UI is a thin client of the DocMind REST API (no RAG logic lives here)."""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
import os

import httpx
import reflex as rx

API_URL = os.getenv("DOCMIND_API_URL", "http://localhost:8000").rstrip("/")
# Address of the API as seen from the user's browser (differs from API_URL inside Docker)
PUBLIC_API_URL = os.getenv("DOCMIND_PUBLIC_API_URL", API_URL).rstrip("/")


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


@dataclasses.dataclass
class ChatItem:
    id: str
    title: str
    messages: int
    docs: int


SUGGESTIONS = [
    "Сколько дней отпуска можно перенести на следующий год?",
    "What does error E-4471 mean?",
    "Why does chunk overlap matter in RAG?",
]

MODES = {"hybrid": "Гибрид", "dense": "По смыслу", "sparse": "По словам"}


def _file_url(doc_id: str, page: int = 0) -> str:
    url = f"{PUBLIC_API_URL}/documents/{doc_id}/file"
    return f"{url}#page={page}" if page else url


def _citation(c: dict) -> Citation:
    page = c.get("page") or 0
    fields = {k: v for k, v in c.items() if k in Citation.__dataclass_fields__ and k not in ("page", "url")}
    return Citation(**fields, page=page, url=_file_url(c["doc_id"], page))


class State(rx.State):
    chats: list[ChatItem] = []
    # The open chat is remembered in the browser, so a reload returns to it.
    chat_id: str = rx.LocalStorage("", name="docmind_chat_id")
    messages: list[Message] = []
    documents: list[Doc] = []
    selected: list[str] = []
    top_k: int = 5
    search_mode: str = "hybrid"
    loading: bool = False
    regenerating: bool = False
    reconnecting: bool = False
    uploading: bool = False
    api_ok: bool = True
    llm_name: str = ""
    panel_open: bool = False  # documents panel on phones (always shown on desktop)

    @rx.event
    def toggle_panel(self):
        self.panel_open = not self.panel_open

    @rx.var
    def chat_title(self) -> str:
        return next((c.title for c in self.chats if c.id == self.chat_id), "")

    @rx.var
    def total_chunks(self) -> int:
        return sum(d.chunks for d in self.documents)

    # ---------- startup ----------
    @rx.event
    async def on_load(self):
        await self._load_documents()
        if not self.api_ok:
            return State.wait_for_api
        if self.api_ok:
            await self._load_chats()
            if not self.chats:
                await self._create_chat()
            if self.chat_id not in {c.id for c in self.chats}:
                self.chat_id = self.chats[0].id
            await self._open_chat(self.chat_id)

    @rx.event(background=True)
    async def wait_for_api(self):
        """While the API is down (e.g. restarting), poll it and reconnect on its own."""
        async with self:
            if self.reconnecting:
                return
            self.reconnecting = True
        try:
            for _ in range(200):  # ~10 minutes
                await asyncio.sleep(3)
                try:
                    async with httpx.AsyncClient(timeout=3) as client:
                        (await client.get(f"{API_URL}/health")).raise_for_status()
                except httpx.HTTPError:
                    continue
                yield State.on_load
                return
        finally:
            async with self:
                self.reconnecting = False

    # ---------- documents ----------
    @rx.event
    async def load_documents(self):
        await self._load_documents()

    async def _load_documents(self) -> None:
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

    # ---------- chats ----------
    async def _load_chats(self) -> None:
        async with httpx.AsyncClient(timeout=10) as client:
            data = (await client.get(f"{API_URL}/chats")).json()
        self.chats = [
            ChatItem(id=c["id"], title=c["title"], messages=c["messages"], docs=len(c["doc_ids"]))
            for c in data
        ]

    async def _create_chat(self) -> str:
        async with httpx.AsyncClient(timeout=10) as client:
            chat = (
                await client.post(f"{API_URL}/chats", json={"top_k": self.top_k, "mode": self.search_mode})
            ).json()
        await self._load_chats()
        return str(chat["id"])

    async def _open_chat(self, chat_id: str) -> None:
        async with httpx.AsyncClient(timeout=10) as client:
            chat = (await client.get(f"{API_URL}/chats/{chat_id}")).json()
            history = (await client.get(f"{API_URL}/chats/{chat_id}/messages")).json()
        self.chat_id = chat_id
        known = {d.doc_id for d in self.documents}
        self.selected = [d for d in chat["doc_ids"] if d in known]
        self.top_k = chat["top_k"]
        self.search_mode = chat["mode"]
        self.messages = [
            Message(
                role=m["role"],
                content=m["content"],
                citations=[_citation(c) for c in m["citations"]],
                model=m["model"],
                mode=MODES.get(m["mode"], ""),
                error=m["error"],
            )
            for m in history
        ]

    async def _patch_chat(self, **changes) -> None:
        if not self.chat_id:
            return
        async with httpx.AsyncClient(timeout=10) as client:
            await client.patch(f"{API_URL}/chats/{self.chat_id}", json=changes)

    @rx.event
    async def new_chat(self):
        if self.loading:
            return
        chat_id = await self._create_chat()
        await self._open_chat(chat_id)
        self.panel_open = False

    @rx.event
    async def select_chat(self, chat_id: str):
        if self.loading or chat_id == self.chat_id:
            return
        await self._open_chat(chat_id)
        self.panel_open = False

    @rx.event
    async def delete_chat(self, chat_id: str):
        if self.loading:
            return
        async with httpx.AsyncClient(timeout=10) as client:
            await client.delete(f"{API_URL}/chats/{chat_id}")
        await self._load_chats()
        if not self.chats:
            await self._create_chat()
        if chat_id == self.chat_id or self.chat_id not in {c.id for c in self.chats}:
            await self._open_chat(self.chats[0].id)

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
                params = {"chat_id": self.chat_id} if self.chat_id else None
                r = await client.post(f"{API_URL}/documents", files=payload, params=params)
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
        await self._load_documents()
        await self._load_chats()
        if self.chat_id:
            await self._open_chat(self.chat_id)

    @rx.event
    async def delete_document(self, doc_id: str):
        async with httpx.AsyncClient(timeout=30) as client:
            await client.delete(f"{API_URL}/documents/{doc_id}")
        await self._load_documents()
        await self._load_chats()

    @rx.event
    async def toggle_selected(self, doc_id: str, checked: bool):
        """Attach a document to the open chat (or detach it); saved with the chat."""
        if checked and doc_id not in self.selected:
            self.selected.append(doc_id)
        elif not checked and doc_id in self.selected:
            self.selected.remove(doc_id)
        await self._patch_chat(doc_ids=list(self.selected))
        await self._load_chats()

    @rx.event
    async def clear_selection(self):
        self.selected = []
        await self._patch_chat(doc_ids=[])
        await self._load_chats()

    @rx.event
    def preview_top_k(self, value: list[int | float]):
        self.top_k = int(value[0])

    @rx.event
    async def set_top_k(self, value: list[int | float]):
        self.top_k = int(value[0])
        await self._patch_chat(top_k=self.top_k)

    @rx.event
    async def set_search_mode(self, value: str | list[str]):
        value = value[0] if isinstance(value, list) else value
        if value in MODES:
            self.search_mode = value
            await self._patch_chat(mode=value)

    @rx.event
    async def clear_chat(self):
        if self.loading or not self.chat_id:
            return
        async with httpx.AsyncClient(timeout=10) as client:
            await client.delete(f"{API_URL}/chats/{self.chat_id}/messages")
        self.messages = []
        await self._load_chats()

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
        return self._start(question, regenerate=True)

    def _start(self, question: str, regenerate: bool = False):
        self.messages.append(Message(role="user", content=question))
        self.messages.append(Message(role="assistant", content=""))
        self.loading = True
        self.regenerating = regenerate
        # A new question always jumps to the bottom, even if the user had scrolled up.
        return [rx.call_script("window.__docmindStick && window.__docmindStick()"), State.stream_answer]

    def _update_last(self, **changes) -> None:
        self.messages[-1] = dataclasses.replace(self.messages[-1], **changes)

    @rx.event(background=True)
    async def stream_answer(self):
        async with self:
            body = {"question": self.messages[-2].content, "regenerate": self.regenerating}
            url = f"{API_URL}/chats/{self.chat_id}/ask/stream"
        event = ""
        try:
            async with (
                httpx.AsyncClient(timeout=httpx.Timeout(300, connect=10)) as client,
                client.stream("POST", url, json=body) as resp,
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
                            self._update_last(citations=[_citation(c) for c in data])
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
                self.regenerating = False
                with contextlib.suppress(httpx.HTTPError):
                    await self._load_chats()  # titles and message counts
