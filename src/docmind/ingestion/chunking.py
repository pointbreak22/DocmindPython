"""Recursive character splitter with overlap.

Splits on the "largest" natural boundary that fits (paragraph -> line -> sentence -> word),
so chunks rarely cut a sentence in half. Written from scratch on purpose: it is small,
dependency-free and easy to test.
"""

from __future__ import annotations

import re

from docmind.models import Chunk, Document

_SEPARATORS = ["\n\n", "\n", r"(?<=[.!?…])\s+", " "]


def _split_by(text: str, sep: str) -> list[str]:
    parts = re.split(sep, text) if sep.startswith("(?") else text.split(sep)
    return [p for p in parts if p.strip()]


def _recursive_split(text: str, size: int, seps: list[str]) -> list[str]:
    if len(text) <= size:
        return [text]
    if not seps:  # no boundary left: hard cut
        return [text[i : i + size] for i in range(0, len(text), size)]
    sep, rest = seps[0], seps[1:]
    pieces = _split_by(text, sep)
    if len(pieces) == 1:
        return _recursive_split(text, size, rest)
    out: list[str] = []
    for p in pieces:
        out.extend(_recursive_split(p, size, rest) if len(p) > size else [p])
    return out


def split_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be in [0, chunk_size)")
    text = text.strip()
    if not text:
        return []

    pieces = _recursive_split(text, chunk_size, _SEPARATORS)
    chunks: list[str] = []
    current = ""
    for piece in pieces:
        candidate = f"{current} {piece}".strip() if current else piece
        if len(candidate) <= chunk_size:
            current = candidate
            continue
        chunks.append(current)
        # carry the tail of the previous chunk forward, starting at a word boundary
        tail = current[-overlap:] if overlap else ""
        if tail and " " in tail:
            tail = tail[tail.index(" ") + 1 :]
        current = f"{tail} {piece}".strip() if tail else piece
        if len(current) > chunk_size:
            current = piece
    if current:
        chunks.append(current)
    return chunks


def chunk_document(doc: Document, chunk_size: int = 800, overlap: int = 150) -> list[Chunk]:
    chunks: list[Chunk] = []
    for section in doc.sections:
        for text in split_text(section.text, chunk_size, overlap):
            chunks.append(
                Chunk(
                    doc_id=doc.doc_id,
                    source=doc.source,
                    title=doc.title,
                    text=text,
                    chunk_index=len(chunks),
                    page=section.page,
                )
            )
    return chunks
