import pytest
from fastapi.testclient import TestClient

from docmind.api.main import create_app


@pytest.fixture
def client(service):
    with TestClient(create_app(service)) as c:
        yield c


def _upload(client, name, content):
    return client.post("/documents", files=[("files", (name, content, "text/markdown"))])


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "chunks": 0, "llm": "fake:extractive"}


def test_upload_list_search_delete(client):
    r = _upload(client, "pets.md", b"# Pets\n\nCats sleep sixteen hours a day.")
    assert r.status_code == 201
    doc_id = r.json()[0]["doc_id"]

    docs = client.get("/documents").json()
    assert docs == [
        {"doc_id": doc_id, "source": "pets.md", "title": "Pets", "chunks": 1, "pages": 0, "has_file": True}
    ]

    original = client.get(f"/documents/{doc_id}/file")
    assert original.status_code == 200 and b"sixteen hours" in original.content

    hits = client.post("/search", json={"question": "how long do cats sleep"}).json()
    assert "sixteen hours" in hits[0]["chunk"]["text"]

    assert client.delete(f"/documents/{doc_id}").status_code == 204
    assert client.get("/documents").json() == []
    assert client.get(f"/documents/{doc_id}/file").status_code == 404


def test_file_endpoint_rejects_bad_ids(client):
    assert client.get("/documents/..%2F..%2Fetc/file").status_code in (400, 404)
    assert client.get("/documents/not-a-hex-id/file").status_code == 400


def test_ask_with_history_and_mode(client):
    _upload(client, "pets.md", b"# Pets\n\nCats sleep sixteen hours a day. Dogs sleep twelve hours.")
    body = {
        "question": "and dogs?",
        "mode": "sparse",
        "history": [
            {"role": "user", "content": "How long do cats sleep?"},
            {"role": "assistant", "content": "Sixteen hours [1]."},
        ],
    }
    r = client.post("/ask", json=body)
    assert r.status_code == 200 and r.json()["citations"][0]["doc_id"]
    assert client.post("/ask", json={**body, "mode": "fuzzy"}).status_code == 422


def test_rejects_unsupported_type(client):
    r = client.post("/documents", files=[("files", ("x.exe", b"MZ", "application/octet-stream"))])
    assert r.status_code == 415


def test_ask(client):
    _upload(client, "pets.md", b"# Pets\n\nCats sleep sixteen hours a day.")
    r = client.post("/ask", json={"question": "How long do cats sleep?"})
    body = r.json()
    assert r.status_code == 200
    assert "sixteen hours" in body["answer"] and body["citations"][0]["source"] == "pets.md"


def test_ask_validation(client):
    assert client.post("/ask", json={"question": ""}).status_code == 422


def test_ask_stream_sse(client):
    _upload(client, "pets.md", b"# Pets\n\nCats sleep sixteen hours a day.")
    with client.stream("POST", "/ask/stream", json={"question": "cats?"}) as r:
        text = "".join(r.iter_text())
    events = [line.split(": ", 1)[1] for line in text.splitlines() if line.startswith("event: ")]
    assert events[0] == "citations" and events[-1] == "done" and "token" in events
