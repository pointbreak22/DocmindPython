import math

import pytest

from docmind.embeddings import Embedder, HashingEmbedder


def test_hashing_embedder_is_normalized_and_deterministic():
    e = HashingEmbedder(dim=64)
    assert isinstance(e, Embedder)
    v1, v2 = e.embed_query("hello world"), e.embed_query("hello world")
    assert v1 == v2 and len(v1) == 64
    assert math.isclose(sum(x * x for x in v1), 1.0, rel_tol=1e-6)


@pytest.mark.slow
def test_sentence_transformer_multilingual_similarity():
    from docmind.embeddings import SentenceTransformerEmbedder

    e = SentenceTransformerEmbedder("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    ru, en, other = e.embed_documents(["Сколько дней отпуска?", "How many vacation days?", "Rust database"])
    dot = lambda a, b: sum(x * y for x, y in zip(a, b, strict=True))  # noqa: E731
    assert dot(ru, en) > dot(ru, other)
