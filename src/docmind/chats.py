"""Chat sessions: each chat keeps its own history, attached documents and search settings.

Stored in SQLite (standard library only), so chats survive restarts and page reloads.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, Field

from docmind.models import Citation

DEFAULT_TITLE = "Новый чат"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS chats (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    top_k INTEGER NOT NULL DEFAULT 5,
    mode TEXT NOT NULL DEFAULT 'hybrid',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chat_documents (
    chat_id TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
    doc_id TEXT NOT NULL,
    PRIMARY KEY (chat_id, doc_id)
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    chat_id TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    citations TEXT NOT NULL DEFAULT '[]',
    model TEXT NOT NULL DEFAULT '',
    mode TEXT NOT NULL DEFAULT '',
    error INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS messages_chat ON messages(chat_id, id);
"""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class Chat(BaseModel):
    id: str
    title: str
    doc_ids: list[str] = Field(default_factory=list, description="Search is limited to these documents")
    top_k: int = 5
    mode: str = "hybrid"
    messages: int = 0
    created_at: str
    updated_at: str


class ChatMessage(BaseModel):
    id: int
    role: str
    content: str
    citations: list[Citation] = Field(default_factory=list)
    model: str = ""
    mode: str = ""
    error: bool = False
    created_at: str


class ChatNotFoundError(LookupError):
    pass


class ChatStore:
    def __init__(self, path: str | Path = ":memory:") -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA foreign_keys = ON")
        self._db.executescript(_SCHEMA)
        self._lock = threading.Lock()

    # ---------- chats ----------
    def create(
        self, title: str | None = None, doc_ids: list[str] | None = None, top_k: int = 5, mode: str = "hybrid"
    ) -> Chat:
        chat_id, now = uuid.uuid4().hex, _now()
        with self._lock, self._db:
            self._db.execute(
                "INSERT INTO chats (id, title, top_k, mode, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (chat_id, title or DEFAULT_TITLE, top_k, mode, now, now),
            )
            self._db.executemany(
                "INSERT OR IGNORE INTO chat_documents VALUES (?, ?)", [(chat_id, d) for d in doc_ids or []]
            )
        return self.get(chat_id)

    def all(self) -> list[Chat]:
        with self._lock:
            ids = [
                r["id"] for r in self._db.execute("SELECT id FROM chats ORDER BY updated_at DESC, rowid DESC")
            ]
        return [self.get(i) for i in ids]

    def get(self, chat_id: str) -> Chat:
        with self._lock:
            row = self._db.execute("SELECT * FROM chats WHERE id = ?", (chat_id,)).fetchone()
            if row is None:
                raise ChatNotFoundError(f"Chat {chat_id} not found")
            docs = [
                r["doc_id"]
                for r in self._db.execute(
                    "SELECT doc_id FROM chat_documents WHERE chat_id = ? ORDER BY rowid", (chat_id,)
                )
            ]
            count = self._db.execute(
                "SELECT COUNT(*) FROM messages WHERE chat_id = ?", (chat_id,)
            ).fetchone()[0]
        return Chat(**dict(row), doc_ids=docs, messages=count)

    def update(
        self,
        chat_id: str,
        title: str | None = None,
        doc_ids: list[str] | None = None,
        top_k: int | None = None,
        mode: str | None = None,
    ) -> Chat:
        self.get(chat_id)
        with self._lock, self._db:
            for column, value in (("title", title), ("top_k", top_k), ("mode", mode)):
                if value is not None:
                    self._db.execute(f"UPDATE chats SET {column} = ? WHERE id = ?", (value, chat_id))
            if doc_ids is not None:
                self._db.execute("DELETE FROM chat_documents WHERE chat_id = ?", (chat_id,))
                self._db.executemany(
                    "INSERT OR IGNORE INTO chat_documents VALUES (?, ?)", [(chat_id, d) for d in doc_ids]
                )
        return self.get(chat_id)

    def attach(self, chat_id: str, doc_ids: list[str]) -> Chat:
        self.get(chat_id)
        with self._lock, self._db:
            self._db.executemany(
                "INSERT OR IGNORE INTO chat_documents VALUES (?, ?)", [(chat_id, d) for d in doc_ids]
            )
        return self.get(chat_id)

    def delete(self, chat_id: str) -> None:
        self.get(chat_id)
        with self._lock, self._db:
            self._db.execute("DELETE FROM chats WHERE id = ?", (chat_id,))

    def forget_document(self, doc_id: str) -> None:
        """Called when a document is deleted from the library."""
        with self._lock, self._db:
            self._db.execute("DELETE FROM chat_documents WHERE doc_id = ?", (doc_id,))

    # ---------- messages ----------
    def messages(self, chat_id: str) -> list[ChatMessage]:
        self.get(chat_id)
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM messages WHERE chat_id = ? ORDER BY id", (chat_id,)
            ).fetchall()
        return [
            ChatMessage(
                id=r["id"],
                role=r["role"],
                content=r["content"],
                citations=[Citation(**c) for c in json.loads(r["citations"])],
                model=r["model"],
                mode=r["mode"],
                error=bool(r["error"]),
                created_at=r["created_at"],
            )
            for r in rows
        ]

    def add_message(
        self,
        chat_id: str,
        role: str,
        content: str,
        citations: list[Citation] | None = None,
        model: str = "",
        mode: str = "",
        error: bool = False,
    ) -> None:
        now = _now()
        with self._lock, self._db:
            self._db.execute(
                "INSERT INTO messages (chat_id, role, content, citations, model, mode, error, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    chat_id,
                    role,
                    content,
                    json.dumps([c.model_dump() for c in citations or []], ensure_ascii=False),
                    model,
                    mode,
                    int(error),
                    now,
                ),
            )
            self._db.execute("UPDATE chats SET updated_at = ? WHERE id = ?", (now, chat_id))
            if role == "user":
                # The first question becomes the chat's title.
                self._db.execute(
                    "UPDATE chats SET title = ? WHERE id = ? AND title = ?",
                    (_title_from(content), chat_id, DEFAULT_TITLE),
                )

    def drop_last_exchange(self, chat_id: str) -> str | None:
        """Remove the last answer and its question (for "regenerate"); returns that question."""
        with self._lock, self._db:
            rows = self._db.execute(
                "SELECT id, role, content FROM messages WHERE chat_id = ? ORDER BY id DESC LIMIT 2",
                (chat_id,),
            ).fetchall()
            if len(rows) < 2 or rows[0]["role"] != "assistant" or rows[1]["role"] != "user":
                return None
            self._db.execute("DELETE FROM messages WHERE id IN (?, ?)", (rows[0]["id"], rows[1]["id"]))
            return str(rows[1]["content"])

    def clear(self, chat_id: str) -> None:
        self.get(chat_id)
        with self._lock, self._db:
            self._db.execute("DELETE FROM messages WHERE chat_id = ?", (chat_id,))


def _title_from(question: str, limit: int = 48) -> str:
    text = " ".join(question.split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"
