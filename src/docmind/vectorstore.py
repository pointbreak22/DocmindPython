"""Thin wrapper over Qdrant: create collection, upsert chunks, search, delete, list."""

from __future__ import annotations

from collections.abc import Sequence

from qdrant_client import QdrantClient
from qdrant_client import models as qm

from docmind.models import Chunk, SearchHit


class QdrantStore:
    def __init__(self, client: QdrantClient, collection: str, dim: int) -> None:
        self.client = client
        self.collection = collection
        self.dim = dim
        self._ensure_collection()

    @classmethod
    def from_url(cls, url: str, collection: str, dim: int) -> QdrantStore:
        client = QdrantClient(location=":memory:") if url == ":memory:" else QdrantClient(url=url)
        return cls(client, collection, dim)

    def _ensure_collection(self) -> None:
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                self.collection,
                vectors_config=qm.VectorParams(size=self.dim, distance=qm.Distance.COSINE),
            )
            if self.client._client.__class__.__name__ == "QdrantLocal":
                return  # local mode ignores payload indexes
            self.client.create_payload_index(
                self.collection, field_name="doc_id", field_schema=qm.PayloadSchemaType.KEYWORD
            )

    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        points = [
            qm.PointStruct(id=c.id, vector=list(v), payload=c.model_dump())
            for c, v in zip(chunks, vectors, strict=True)
        ]
        for i in range(0, len(points), 256):
            self.client.upsert(self.collection, points=points[i : i + 256], wait=True)

    def search(
        self, vector: Sequence[float], limit: int, doc_ids: Sequence[str] | None = None
    ) -> list[SearchHit]:
        flt = (
            qm.Filter(must=[qm.FieldCondition(key="doc_id", match=qm.MatchAny(any=list(doc_ids)))])
            if doc_ids
            else None
        )
        res = self.client.query_points(
            self.collection, query=list(vector), limit=limit, query_filter=flt, with_payload=True
        )
        return [SearchHit(chunk=Chunk.model_validate(p.payload), score=float(p.score)) for p in res.points]

    def delete_document(self, doc_id: str) -> None:
        self.client.delete(
            self.collection,
            points_selector=qm.FilterSelector(
                filter=qm.Filter(must=[qm.FieldCondition(key="doc_id", match=qm.MatchValue(value=doc_id))])
            ),
            wait=True,
        )

    def list_documents(self) -> list[dict[str, object]]:
        """Aggregate stored chunks into one row per document."""
        docs: dict[str, dict[str, object]] = {}
        offset = None
        while True:
            points, offset = self.client.scroll(
                self.collection,
                limit=512,
                offset=offset,
                with_payload=["doc_id", "source", "title"],
                with_vectors=False,
            )
            for p in points:
                pl = p.payload or {}
                row = docs.setdefault(
                    str(pl["doc_id"]),
                    {"doc_id": pl["doc_id"], "source": pl["source"], "title": pl["title"], "chunks": 0},
                )
                row["chunks"] = int(row["chunks"]) + 1  # type: ignore[call-overload]
            if offset is None:
                break
        return sorted(docs.values(), key=lambda d: str(d["title"]))

    def count(self) -> int:
        return self.client.count(self.collection, exact=True).count
