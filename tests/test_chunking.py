import itertools

import pytest

from docmind.ingestion.chunking import chunk_document, split_text
from docmind.models import Document, Section


def test_short_text_is_single_chunk():
    assert split_text("Hello world.", chunk_size=100, overlap=10) == ["Hello world."]


def test_empty_text_gives_no_chunks():
    assert split_text("   \n ", 100, 10) == []


def test_chunks_respect_size_limit():
    text = " ".join(f"Sentence number {i} is here." for i in range(200))
    chunks = split_text(text, chunk_size=200, overlap=40)
    assert len(chunks) > 5
    assert all(len(c) <= 200 for c in chunks)


def test_overlap_carries_context_forward():
    text = "\n\n".join(f"Paragraph {i} " + "word " * 30 for i in range(5))
    chunks = split_text(text, chunk_size=200, overlap=60)
    for prev, nxt in itertools.pairwise(chunks):
        assert prev.split()[-1] in nxt.split()[:15]


def test_prefers_paragraph_boundaries():
    text = "A" * 50 + "\n\n" + "B" * 50
    assert split_text(text, chunk_size=60, overlap=0) == ["A" * 50, "B" * 50]


def test_long_word_is_hard_cut():
    chunks = split_text("x" * 250, chunk_size=100, overlap=0)
    assert [len(c) for c in chunks] == [100, 100, 50]


@pytest.mark.parametrize(("size", "overlap"), [(0, 0), (100, 100), (100, -1)])
def test_invalid_params(size, overlap):
    with pytest.raises(ValueError):
        split_text("text", size, overlap)


def test_chunk_document_keeps_pages_and_ids():
    doc = Document(
        source="a.pdf",
        title="A",
        sections=[Section(text="first page " * 50, page=1), Section(text="second", page=2)],
    )
    chunks = chunk_document(doc, chunk_size=200, overlap=20)
    assert chunks[0].page == 1 and chunks[-1].page == 2
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert len({c.id for c in chunks}) == len(chunks)
