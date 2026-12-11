"""Domain models shared by ingestion, retrieval and the API."""

from __future__ import annotations

import hashlib
import uuid
from typing import Literal

from pydantic import BaseModel, Field


class Section(BaseModel):
    """A contiguous piece of a source document (e.g. one PDF page)."""

    text: str
    page: int | None = None


class Document(BaseModel):
    source: str
    title: str
    sections: list[Section]

    @property
    def doc_id(self) -> str:
        return hashlib.sha1(self.source.encode()).hexdigest()[:16]


class Chunk(BaseModel):
    doc_id: str
    source: str
    title: str
    text: str
    chunk_index: int
    page: int | None = None

    @property
    def id(self) -> str:
        # Deterministic id => re-ingesting the same file overwrites instead of duplicating.
        return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{self.doc_id}:{self.chunk_index}"))


class SearchHit(BaseModel):
    chunk: Chunk
    score: float


class Turn(BaseModel):
    """One previous message of the conversation, for follow-up questions."""

    role: Literal["user", "assistant"]
    content: str = Field(max_length=8000)


class Citation(BaseModel):
    index: int = Field(description="Number used in the answer, e.g. [1]")
    doc_id: str
    source: str
    title: str
    page: int | None
    snippet: str
    score: float


class Answer(BaseModel):
    question: str
    answer: str
    citations: list[Citation]
    model: str


class IngestReport(BaseModel):
    source: str
    doc_id: str
    chunks: int
