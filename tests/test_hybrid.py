import pytest

from docmind.models import Turn

# A rare exact identifier is a classic case where keywords beat embeddings.
ERROR_DOC = "# Error codes\n\nError E-4471 means the license server is unreachable. Restart the agent."


@pytest.fixture
def svc(indexed_service, tmp_path):
    p = tmp_path / "errors.md"
    p.write_text(ERROR_DOC, encoding="utf-8")
    indexed_service.ingest_file(p)
    return indexed_service


@pytest.mark.parametrize("mode", ["hybrid", "dense", "sparse"])
async def test_every_mode_finds_plain_question(svc, mode):
    hits = await svc.search("How many paid vacation days per year?", top_k=2, mode=mode)
    assert hits[0].chunk.title == "Vacation and Leave Policy"


async def test_sparse_and_hybrid_find_exact_identifier(svc):
    for mode in ("sparse", "hybrid"):
        hits = await svc.search("what does E-4471 mean", top_k=1, mode=mode)
        assert hits[0].chunk.title == "Error codes", mode


async def test_sparse_matches_russian_word_forms(svc, tmp_path):
    p = tmp_path / "ru.md"
    p.write_text("# Отпуск\n\nСотрудник может перенести не более десяти дней отпуска.", encoding="utf-8")
    svc.ingest_file(p)
    hits = await svc.search("сколько дней отпуском переносится", top_k=1, mode="sparse")
    assert hits[0].chunk.title == "Отпуск"


async def test_stopword_only_query_falls_back_to_dense(svc):
    assert await svc.search("the and of", top_k=1, mode="hybrid")
    assert await svc.search("the and of", top_k=1, mode="sparse") == []


async def test_hybrid_respects_document_filter(svc):
    docs = {d["title"]: d["doc_id"] for d in svc.store.list_documents()}
    hits = await svc.search("E-4471", mode="hybrid", doc_ids=[docs["Qdrant Overview"]])
    assert hits and {h.chunk.title for h in hits} == {"Qdrant Overview"}


def test_followup_query_includes_previous_question(svc):
    history = [
        Turn(role="user", content="How many vacation days do I get?"),
        Turn(role="assistant", content="28 days [1]"),
    ]
    assert svc.retrieval_query("and sick leave?", history) == (
        "How many vacation days do I get?\nand sick leave?"
    )
    assert svc.retrieval_query("first question") == "first question"


def test_messages_alternate_and_end_with_sources(svc):
    history = [
        Turn(role="assistant", content="stray greeting"),
        Turn(role="user", content="q1"),
        Turn(role="assistant", content="a1"),
        Turn(role="user", content="unanswered"),
    ]
    msgs = svc.build_messages("q2", [], history)
    assert [m["role"] for m in msgs] == ["user", "assistant", "user"]
    assert msgs[0]["content"] == "q1" and msgs[-1]["content"].endswith("Question: q2")


def test_history_is_trimmed(svc):
    svc.history_turns = 2
    history = [Turn(role=r, content=f"{r}{i}") for i in range(5) for r in ("user", "assistant")]
    msgs = svc.build_messages("q", [], history)
    assert [m["content"] for m in msgs[:-1]] == ["user4", "assistant4"]
