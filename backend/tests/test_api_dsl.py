import pytest
from fastapi.testclient import TestClient

import db
import main


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "test.db")
    with TestClient(main.app) as c:
        yield c


def upload(client, name, text):
    r = client.post("/api/upload", files={"file": (name, text.encode(), "text/plain")})
    assert r.status_code == 200, r.text


def test_dsl_search_end_to_end(client):
    upload(client, "acme.txt", "Acme invoice. Net 30. Late fee 2%.")
    upload(client, "globex.txt", "Globex refund issued. Late fee waived.")

    r = client.post("/api/search/dsl", json={"must": ["Late"], "must_not": ["refund"]})
    assert r.status_code == 200
    body = r.json()
    assert body["query"]["must"] == ["late"]  # canonical form echoed back
    assert [res["filename"] for res in body["results"]] == ["acme.txt"]


def test_invalid_dsl_is_rejected_with_422(client):
    upload(client, "acme.txt", "Acme invoice.")
    for payload in (
        {"must": ["late"], "unknown": 1},
        {"must_not": ["refund"]},
        {"must": ["late fee"]},
        {"must": ["late"], "top_k": 500},
    ):
        assert client.post("/api/search/dsl", json=payload).status_code == 422, payload


def test_dsl_search_with_empty_corpus(client):
    r = client.post("/api/search/dsl", json={"must": ["late"]})
    assert r.status_code == 400
