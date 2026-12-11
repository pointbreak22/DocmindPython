from docmind.prompts import build_user_prompt


async def test_retrieves_relevant_document(indexed_service):
    hits = await indexed_service.search("How many vacation days do employees get?", top_k=3)
    assert hits[0].chunk.title == "Vacation and Leave Policy"
    assert "28 calendar days" in hits[0].chunk.text


async def test_filter_by_document(indexed_service):
    docs = indexed_service.store.list_documents()
    qdrant_id = next(d["doc_id"] for d in docs if d["title"] == "Qdrant Overview")
    hits = await indexed_service.search("vacation days", doc_ids=[qdrant_id])
    assert hits and all(h.chunk.doc_id == qdrant_id for h in hits)


async def test_ask_returns_cited_answer(indexed_service):
    ans = await indexed_service.ask("Which algorithm does Qdrant use for indexing?")
    assert "[1]" in ans.answer
    assert ans.citations[0].index == 1
    assert ans.model == "fake:extractive"


def test_reingest_replaces_chunks(service, tmp_path):
    p = tmp_path / "doc.md"
    p.write_text("# Doc\n\n" + "alpha beta gamma. " * 100, encoding="utf-8")
    service.ingest_file(p)
    first = service.store.count()
    p.write_text("# Doc\n\nshort now.", encoding="utf-8")
    service.ingest_file(p)
    assert service.store.count() == 1 < first


def test_delete_document(indexed_service):
    docs = indexed_service.store.list_documents()
    indexed_service.delete_document(docs[0]["doc_id"])
    assert len(indexed_service.store.list_documents()) == len(docs) - 1


async def test_no_documents_gives_graceful_answer(service):
    ans = await service.ask("anything?")
    assert ans.citations == []
    assert "No relevant documents" in ans.answer


def test_prompt_numbers_sources_and_escapes_titles(indexed_service):
    from docmind.models import Chunk, SearchHit

    hit = SearchHit(
        chunk=Chunk(doc_id="d", source="s", title='a "b"', text="body", chunk_index=0, page=3),
        score=0.5,
    )
    prompt = build_user_prompt("q?", [hit])
    assert '<source id="1" title="a &quot;b&quot;" page="3">' in prompt
    assert prompt.endswith("Question: q?")
