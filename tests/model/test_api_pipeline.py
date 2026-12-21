"""
End-to-end API pipeline tests.

Marker: mock_model  ->  these tests use the deterministic FakeProvider from
conftest.py. They prove that upload -> index -> retrieve -> prompt -> answer
-> citations -> conversation persistence is wired correctly. They do NOT
prove real model quality (see tests/integration/test_real_model.py).
"""
from __future__ import annotations

import json

import pytest

from brain.model_router import ModelRouter
from tests.conftest import FakeProvider, UnhealthyProvider

pytestmark = pytest.mark.mock_model

CODING_TEXT = (
    "Aethroxis coding standard: always validate input and use parameterized queries "
    "to prevent SQL injection. Never build SQL strings by concatenation.\n"
)
CYBER_TEXT = (
    "Aethroxis security runbook: rotate API keys every 90 days and enable MFA on all admin accounts.\n"
)


def _upload(c, domain, name, text):
    return c.post(
        "/api/v1/knowledge/upload",
        data={"domain": domain},
        files={"file": (name, text.encode("utf-8"), "text/plain")},
    )


def test_helpful_health_reports_honest_state(client):
    c, rt, fake = client
    h = c.get("/api/v1/health").json()
    assert h["status"] == "healthy"
    assert h["model"]["any_healthy"] is True
    assert h["model"]["backends"]["fake-test-provider"]["healthy"] is True
    assert "hashing" in h["embedder"]["active"]
    assert set(h["knowledge"]["domains"].keys()) == {"coding", "code_editing", "cybersecurity"}


def test_live_endpoint_is_lightweight(client):
    c, rt, _ = client
    r = c.get("/api/v1/live")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_health_degraded_when_only_backend_is_down(runtime):
    from fastapi.testclient import TestClient

    from apps.api import main as api_main

    rt = runtime()
    rt.router = ModelRouter([UnhealthyProvider()])
    rt.engine.router = rt.router
    previous = api_main.runtime
    api_main.runtime = rt
    try:
        c = TestClient(api_main.app)
        h = c.get("/api/v1/health").json()
        assert h["status"] == "degraded"
        assert h["model"]["any_healthy"] is False
        # and chat must fail honestly (503), never with fabricated text
        r = c.post("/api/v1/chat", json={"message": "hello"})
        assert r.status_code == 503
        assert "healthy" in r.json()["detail"].lower() or "backend" in r.json()["detail"].lower()
    finally:
        api_main.runtime = previous


def test_models_endpoint(client):
    c, rt, fake = client
    data = c.get("/api/v1/models").json()
    names = [p["name"] for p in data["providers"]]
    assert "fake-test-provider" in names
    assert data["default_model"] == "test-model"


def test_upload_index_and_list_domains(client):
    c, rt, _ = client
    r = _upload(c, "coding", "standard.md", CODING_TEXT)
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "indexed" and body["domain"] == "coding" and body["chunks"] >= 1
    _upload(c, "cybersecurity", "runbook.md", CYBER_TEXT)

    domains = {d["name"]: d for d in c.get("/api/v1/knowledge/domains").json()["domains"]}
    assert domains["coding"]["documents"] == 1
    assert domains["coding"]["vectors"] >= 1
    assert domains["cybersecurity"]["documents"] == 1
    assert domains["code_editing"]["documents"] == 0


def test_chat_grounded_uses_retrieval_and_citations(client):
    c, rt, fake = client
    _upload(c, "coding", "standard.md", CODING_TEXT)
    _upload(c, "cybersecurity", "runbook.md", CYBER_TEXT)

    r = c.post("/api/v1/chat", json={"message": "How do I prevent SQL injection in code?"})
    assert r.status_code == 200
    data = r.json()
    # FakeProvider appends [ctx] only when retrieved sources were passed to the model
    assert data["answer"].startswith("FAKE-ANSWER [ctx]")
    assert data["domain"] == "coding"
    assert data["retrieval_performed"] is True
    assert data["citations"], "expected at least one citation"
    assert {x["source"] for x in data["citations"]} == {"standard.md"}
    assert all(x["domain"] == "coding" for x in data["citations"])
    assert "Retrieved" in data["reasoning"]
    assert data["model"] == "fake-model"
    assert data["conversation_id"].startswith("conv_")
    # the prompt really contained the retrieved context + [S1] marker
    last_prompt = fake.calls[-1].messages[-1]["content"]
    assert "Retrieved sources" in last_prompt and "[S1] (standard.md)" in last_prompt


def test_chat_explicit_domain_and_no_match_note(client):
    c, rt, fake = client
    _upload(c, "coding", "standard.md", CODING_TEXT)
    r = c.post("/api/v1/chat", json={"message": "What is the capital of Mars?", "domain": "cybersecurity"})
    data = r.json()
    assert data["domain"] == "cybersecurity"
    assert data["retrieval_performed"] is False
    assert data["citations"] == []
    assert data["answer"].startswith("FAKE-ANSWER [no-ctx]")
    assert "not grounded in your dataset" in data["answer"]
    assert "general knowledge" in data["reasoning"]


def test_chat_hindi_question_reports_language(client):
    c, rt, fake = client
    _upload(c, "code_editing", "niyam.txt", "कोड समीक्षा नियम: हर pull request में टेस्ट ज़रूरी है।")
    r = c.post("/api/v1/chat", json={"message": "कोड समीक्षा के नियम क्या हैं?", "domain": "code_editing"})
    data = r.json()
    assert data["language"] == "hi"
    assert data["retrieval_performed"] is True
    assert data["citations"][0]["source"] == "niyam.txt"


def test_conversation_persistence_and_history_in_prompt(client):
    c, rt, fake = client
    r1 = c.post("/api/v1/chat", json={"message": "My project name is Falcon."}).json()
    cid = r1["conversation_id"]
    r2 = c.post("/api/v1/chat", json={"message": "What is my project name?", "conversation_id": cid}).json()
    assert r2["conversation_id"] == cid
    # second call's prompt must include the first exchange as history
    second_prompt = fake.calls[-1].messages
    contents = [m["content"] for m in second_prompt]
    assert any("My project name is Falcon." in x for x in contents)
    assert any("FAKE-ANSWER" in x for x in contents)

    conv = c.get(f"/api/v1/conversations/{cid}").json()
    roles = [m["role"] for m in conv["messages"]]
    assert roles == ["user", "assistant", "user", "assistant"]
    listed = c.get("/api/v1/conversations").json()["conversations"]
    assert any(x["id"] == cid and x["msg_count"] == 4 for x in listed)


def test_streaming_endpoint_emits_sse_events(client):
    c, rt, fake = client
    _upload(c, "coding", "standard.md", CODING_TEXT)
    with c.stream("POST", "/api/v1/chat/stream",
                  json={"message": "How to prevent SQL injection?", "domain": "coding"}) as resp:
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        events = []
        for line in resp.iter_lines():
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))
    types = [e["type"] for e in events]
    assert types[0] == "meta" and types[-1] == "done"
    assert "token" in types
    meta = events[0]
    assert meta["retrieval_performed"] is True and meta["citations"]
    tokens = "".join(e["text"] for e in events if e["type"] == "token")
    assert tokens == "FAKE STREAM"
    done = events[-1]
    assert done["answer"] == "FAKE STREAM"
    assert done["conversation_id"] == meta["conversation_id"]
    # persisted
    conv = c.get(f"/api/v1/conversations/{meta['conversation_id']}").json()
    assert len(conv["messages"]) == 2


def test_streaming_reports_error_when_backend_down(runtime):
    from fastapi.testclient import TestClient

    from apps.api import main as api_main

    rt = runtime()
    rt.router = ModelRouter([UnhealthyProvider()])
    rt.engine.router = rt.router
    previous = api_main.runtime
    api_main.runtime = rt
    try:
        c = TestClient(api_main.app)
        with c.stream("POST", "/api/v1/chat/stream", json={"message": "hi"}) as resp:
            lines = [l for l in resp.iter_lines() if l.startswith("data: ")]
        events = [json.loads(l[6:]) for l in lines]
        assert events[-1]["type"] == "error"
    finally:
        api_main.runtime = previous


def test_index_endpoint_rescans_domain_folder(client):
    c, rt, _ = client
    docs = rt.ingestion.domain_dir("code_editing")
    docs.mkdir(parents=True, exist_ok=True)
    (docs / "rules.md").write_text("Refactor rule: keep functions under 40 lines.", encoding="utf-8")
    r = c.post("/api/v1/knowledge/index", json={"domain": "code_editing"})
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "done" and body["indexed"] == 1
    domains = {d["name"]: d for d in c.get("/api/v1/knowledge/domains").json()["domains"]}
    assert domains["code_editing"]["documents"] == 1


def test_ui_served(client):
    c, rt, _ = client
    r = c.get("/")
    assert r.status_code == 200
    assert "Aethroxis Brain" in r.text
    assert c.get("/app.js").status_code == 200
    assert c.get("/styles.css").status_code == 200
