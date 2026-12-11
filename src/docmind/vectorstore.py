"""Qdrant wrapper: one dense and one BM25 sparse vector per chunk, with three search modes."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from qdrant_client import QdrantClient
from qdrant_client import models as qm

from docmind.models import Chunk, SearchHit
from docmind.sparse import SparseVector

SearchMode = Literal["hybrid", "dense", "sparse"]
DENSE, SPARSE = "dense", "bm25"


class IncompatibleCollectionError(RuntimeError):
    pass


class QdrantStore:
    def __init__(self, client: QdrantClient, collection: str, dim: int) -> None:
        self.client = client
        self.collection = collection
        self.dim = dim
        self._ensure_collection()

    @classmethod
    def from_url(cls, url: str, collection: str, dim: int) -> QdrantStore:
        """`http(s)://...` = Qdrant server, `:memory:` = in-process and temporary,
        anything else = a local folder (embedded Qdrant that persists without Docker)."""
        if url == ":memory:":
            client = QdrantClient(location=":memory:")
        elif url.startswith(("http://", "https://")):
            client = QdrantClient(url=url)
        else:
            Path(url).mkdir(parents=True, exist_ok=True)
            client = QdrantClient(path=url)
        return cls(client, collection, dim)

    def _ensure_collection(self) -> None:
        if self.client.collection_exists(self.collection):
            params = self.client.get_collection(self.collection).config.params
            if not isinstance(params.vectors, dict) or SPARSE not in (params.sparse_vectors or {}):
                raise IncompatibleCollectionError(
                    f"Collection {self.collection!r} was created by an older DocMind version "
                    "without hybrid search. Delete it or set DOCMIND_COLLECTION to a new name "
                    "and re-index your documents."
                )
            return
        self.client.create_collection(
            self.collection,
            vectors_config={DENSE: qm.VectorParams(size=self.dim, distance=qm.Distance.COSINE)},
            # IDF is computed by Qdrant over the whole collection: BM25 without a separate index
            sparse_vectors_config={SPARSE: qm.SparseVectorParams(modifier=qm.Modifier.IDF)},
        )
        if self.client._client.__class__.__name__ != "QdrantLocal":  # local mode ignores indexes
            self.client.create_payload_index(
                self.collection, field_name="doc_id", field_schema=qm.PayloadSchemaType.KEYWORD
            )

    def upsert(
        self,
        chunks: Sequence[Chunk],
        dense: Sequence[Sequence[float]],
        sparse: Sequence[SparseVector],
    ) -> None:
        if not len(chunks) == len(dense) == len(sparse):
            raise ValueError("chunks and vectors must have the same length")
        points = [
            qm.PointStruct(
                id=c.id,
                vector={
                    DENSE: list(d),
                    SPARSE: qm.SparseVector(indices=s.indices, values=s.values),
                },
                payload=c.model_dump(),
            )
            for c, d, s in zip(chunks, dense, sparse, strict=True)
        ]
        for i in range(0, len(points), 256):
            self.client.upsert(self.collection, points=points[i : i + 256], wait=True)

    @staticmethod
    def _doc_filter(doc_ids: Sequence[str] | None) -> qm.Filter | None:
        if not doc_ids:
            return None
        return qm.Filter(must=[qm.FieldCondition(key="doc_id", match=qm.MatchAny(any=list(doc_ids)))])

    def search(
        self,
        dense: Sequence[float],
        sparse: SparseVector,
        limit: int,
        mode: SearchMode = "hybrid",
        doc_ids: Sequence[str] | None = None,
        candidates: int = 20,
    ) -> list[SearchHit]:
        flt = self._doc_filter(doc_ids)
        sparse_q = qm.SparseVector(indices=sparse.indices, values=sparse.values)
        if mode == "dense" or (mode == "hybrid" and not sparse.indices):
            res = self.client.query_points(
                self.collection, query=list(dense), using=DENSE, limit=limit, query_filter=flt
            )
        elif mode == "sparse":
            if not sparse.indices:
                return []
            res = self.client.query_points(
                self.collection, query=sparse_q, using=SPARSE, limit=limit, query_filter=flt
            )
        else:
            # Reciprocal Rank Fusion: each list votes 1/(k + rank); robust to different score scales
            n = max(limit, candidates)
            res = self.client.query_points(
                self.collection,
                prefetch=[
                    qm.Prefetch(query=list(dense), using=DENSE, limit=n, filter=flt),
                    qm.Prefetch(query=sparse_q, using=SPARSE, limit=n, filter=flt),
                ],
                query=qm.FusionQuery(fusion=qm.Fusion.RRF),
                limit=limit,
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
                with_payload=["doc_id", "source", "title", "page"],
                with_vectors=False,
            )
            for p in points:
                pl = p.payload or {}
                row = docs.setdefault(
                    str(pl["doc_id"]),
                    {
                        "doc_id": pl["doc_id"],
                        "source": pl["source"],
                        "title": pl["title"],
                        "chunks": 0,
                        "pages": 0,
                    },
                )
                row["chunks"] = int(row["chunks"]) + 1  # type: ignore[call-overload]
                row["pages"] = max(int(row["pages"]), int(pl.get("page") or 0))  # type: ignore[call-overload]
            if offset is None:
                break
        return sorted(docs.values(), key=lambda d: str(d["title"]))

    def count(self) -> int:
        return self.client.count(self.collection, exact=True).count
