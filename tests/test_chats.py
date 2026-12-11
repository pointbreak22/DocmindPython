import json

import pytest
from fastapi.testclient import TestClient

from docmind.api.main import create_app
from docmind.chats import DEFAULT_TITLE, ChatNotFoundError, ChatStore


@pytest.fixture
def chats(tmp_path):
    return ChatStore(tmp_path / "chats.db")


@pytest.fixture
def client(service, chats):
    with TestClient(create_app(service, chats)) as c:
        yield c


def _upload(client, name, content, chat_id=None):
    params = {"chat_id": chat_id} if chat_id else None
    r = client.post("/documents", params=params, files=[("files", (name, content, "text/markdown"))])
    assert r.status_code == 201, r.text
    return r.json()[0]["doc_id"]


def _ask(client, chat_id, question, **extra):
    with client.stream("POST", f"/chats/{chat_id}/ask/stream", json={"question": question, **extra}) as r:
        assert r.status_code == 200
        text = "".join(r.iter_text())
    events, data = [], []
    for line in text.splitlines():
        if line.startswith("event: "):
            events.append(line[7:])
        elif line.startswith("data: "):
            data.append(json.loads(line[6:]))
    return dict(zip(events, data, strict=False)), events


def test_store_persists_between_instances(tmp_path):
    path = tmp_path / "c.db"
    store = ChatStore(path)
    chat = store.create(doc_ids=["a" * 16], top_k=8, mode="dense")
    store.add_message(chat.id, "user", "Сколько дней отпуска можно перенести на следующий год и как?")
    again = ChatStore(path).get(chat.id)
    assert again.doc_ids == ["a" * 16] and again.top_k == 8 and again.mode == "dense"
    assert again.title.startswith("Сколько дней отпуска") and again.messages == 1


def test_store_errors(chats):
    with pytest.raises(ChatNotFoundError):
        chats.get("nope")
    chat = chats.create()
    assert chats.drop_last_exchange(chat.id) is None


def test_chat_lifecycle_via_api(client):
    chat = client.post("/chats", json={}).json()
    assert chat["title"] == DEFAULT_TITLE and chat["doc_ids"] == []

    pets = _upload(client, "pets.md", b"# Pets\n\nCats sleep sixteen hours a day.", chat_id=chat["id"])
    _upload(client, "cars.md", b"# Cars\n\nCats is also a car brand that sleeps in garages.")
    chat = client.get(f"/chats/{chat['id']}").json()
    assert chat["doc_ids"] == [pets]  # only the document uploaded into this chat

    by_event, events = _ask(client, chat["id"], "How long do cats sleep?")
    assert events[0] == "citations" and events[-1] == "done"
    assert {c["doc_id"] for c in by_event["citations"]} == {pets}  # search is scoped to the chat

    msgs = client.get(f"/chats/{chat['id']}/messages").json()
    assert [m["role"] for m in msgs] == ["user", "assistant"]
    assert "sixteen hours" in msgs[1]["content"] and msgs[1]["citations"][0]["doc_id"] == pets
    assert client.get(f"/chats/{chat['id']}").json()["title"] == "How long do cats sleep?"

    # regenerate replaces the last exchange instead of appending a duplicate
    _ask(client, chat["id"], "ignored", regenerate=True)
    assert len(client.get(f"/chats/{chat['id']}/messages").json()) == 2

    # settings are saved with the chat
    updated = client.patch(
        f"/chats/{chat['id']}", json={"top_k": 9, "mode": "sparse", "title": "Котики"}
    ).json()
    assert (updated["top_k"], updated["mode"], updated["title"]) == (9, "sparse", "Котики")
    assert client.patch(f"/chats/{chat['id']}", json={"mode": "fuzzy"}).status_code == 422

    # deleting a document detaches it from chats
    client.delete(f"/documents/{pets}")
    assert client.get(f"/chats/{chat['id']}").json()["doc_ids"] == []

    assert client.delete(f"/chats/{chat['id']}/messages").status_code == 204
    assert client.get(f"/chats/{chat['id']}/messages").json() == []
    assert client.delete(f"/chats/{chat['id']}").status_code == 204
    assert client.get(f"/chats/{chat['id']}").status_code == 404


def test_chats_are_listed_newest_first(client):
    a = client.post("/chats", json={"title": "A"}).json()
    b = client.post("/chats", json={"title": "B"}).json()
    assert [c["id"] for c in client.get("/chats").json()][:2] == [b["id"], a["id"]]


def test_upload_into_unknown_chat(client):
    r = client.post(
        "/documents", params={"chat_id": "missing"}, files=[("files", ("x.md", b"# X\n\nx", "text/markdown"))]
    )
    assert r.status_code == 404


def test_local_qdrant_path(tmp_path):
    from docmind.vectorstore import QdrantStore

    store = QdrantStore.from_url(str(tmp_path / "qdrant"), "docs", 8)
    assert (tmp_path / "qdrant").exists()
    assert store.count() == 0
