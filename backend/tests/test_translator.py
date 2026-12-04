"""Guardrail tests for REQ-001: invalid model output must never reach the executor."""

import pytest
from fastapi.testclient import TestClient

import db
import main
import translator


class FakeModel:
    """Returns scripted outputs in order and records every call."""

    def __init__(self, *outputs):
        self.outputs = list(outputs)
        self.calls = []

    def __call__(self, messages):
        self.calls.append(messages)
        return self.outputs.pop(0)


# ---------- translate() ----------

def test_valid_first_try():
    model = FakeModel('{"must": ["late"], "must_not": ["refund"]}')
    dsl, errors = translator.translate("late but not refund", model)
    assert dsl.must == ["late"] and dsl.must_not == ["refund"]
    assert errors == [] and len(model.calls) == 1


def test_tolerates_prose_and_fences_around_json():
    model = FakeModel('Sure! ```json\n{"should": ["churn"]}\n```')
    dsl, _ = translator.translate("churn", model)
    assert dsl.should == ["churn"]


def test_retry_feeds_back_error_then_succeeds():
    model = FakeModel('{"must": ["late fee"]}', '{"phrases": ["late fee"]}')
    dsl, errors = translator.translate("\"late fee\"", model)
    assert dsl.phrases == ["late fee"]
    assert len(errors) == 1 and "invalid query" in errors[0]
    retry_msgs = model.calls[1]
    assert retry_msgs[-2] == {"role": "assistant", "content": '{"must": ["late fee"]}'}
    assert "rejected" in retry_msgs[-1]["content"]


@pytest.mark.parametrize("bad", [
    "no json here",
    '["a", "list"]',
    '{"must": ["late"], "sql": "DROP TABLE"}',
    '{"must_not": ["refund"]}',
    '{"must": ["the"]}',
    '{"must": ["late"], "top_k": 9999}',
    '{"filename": "*.pdf"}',
])
def test_gives_up_after_two_invalid_outputs(bad):
    model = FakeModel(bad, bad)
    dsl, errors = translator.translate("anything", model)
    assert dsl is None and len(errors) == 2 and len(model.calls) == 2


# ---------- /api/search/nl ----------

@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "test.db")
    with TestClient(main.app) as c:
        c.post("/api/upload", files={"file": ("acme.txt", b"Acme invoice. Net 30. Late fee 2%.", "text/plain")})
        c.post("/api/upload", files={"file": ("globex.txt", b"Globex refund issued. Late fee waived.", "text/plain")})
        yield c


def use_model(monkeypatch, model):
    monkeypatch.setattr(translator, "get_translator", lambda: model)


def spy_executor(monkeypatch):
    seen = []
    real = main.execute_dsl

    def spy(dsl, rows):
        assert isinstance(dsl, translator.QueryDSL)
        seen.append(dsl)
        return real(dsl, rows)

    monkeypatch.setattr(main, "execute_dsl", spy)
    return seen


def test_nl_search_uses_dsl_when_valid(client, monkeypatch):
    use_model(monkeypatch, FakeModel('{"must": ["late"], "must_not": ["refund"]}'))
    executed = spy_executor(monkeypatch)
    body = client.post("/api/search/nl", json={"query": "late fee but not refund"}).json()
    assert body["mode"] == "dsl" and body["fallback_reason"] is None
    assert [r["filename"] for r in body["results"]] == ["acme.txt"]
    assert len(executed) == 1


def test_nl_search_falls_back_and_never_executes_invalid_output(client, monkeypatch):
    use_model(monkeypatch, FakeModel('{"must_not": ["refund"]}', "still not valid"))
    executed = spy_executor(monkeypatch)
    body = client.post("/api/search/nl", json={"query": "late fee"}).json()
    assert body["mode"] == "keyword_fallback"
    assert body["fallback_reason"] == "invalid_translation"
    assert body["dsl"] is None
    assert executed == []  # the executor was never called
    assert {r["filename"] for r in body["results"]} == {"acme.txt", "globex.txt"}


def test_nl_search_without_translator_falls_back(client, monkeypatch):
    use_model(monkeypatch, None)
    body = client.post("/api/search/nl", json={"query": "refund"}).json()
    assert body["mode"] == "keyword_fallback"
    assert body["fallback_reason"] == "translator_unavailable"
    assert [r["filename"] for r in body["results"]] == ["globex.txt"]


def test_nl_search_rejects_empty_and_oversized(client):
    assert client.post("/api/search/nl", json={"query": "   "}).status_code == 400
    assert client.post("/api/search/nl", json={"query": "x" * 501}).status_code == 422


def test_keyword_search_endpoint_unchanged(client):
    body = client.post("/api/search", json={"query": "refund", "top_k": 5}).json()
    assert [r["filename"] for r in body["results"]] == ["globex.txt"]
