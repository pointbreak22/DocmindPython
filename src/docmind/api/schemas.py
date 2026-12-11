from __future__ import annotations

from pydantic import BaseModel, Field

from docmind.models import Chunk


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000, examples=["What is the refund policy?"])
    top_k: int | None = Field(None, ge=1, le=20)
    doc_ids: list[str] | None = Field(None, description="Restrict the search to these documents")


class SearchHitOut(BaseModel):
    score: float
    chunk: Chunk


class DocumentOut(BaseModel):
    doc_id: str
    source: str
    title: str
    chunks: int


class HealthOut(BaseModel):
    status: str
    chunks: int
    llm: str
