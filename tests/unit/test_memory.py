"""
Memory layer tests: conversation summary, project memory, user-approved
preferences (secret refusal, view/update/delete), working context, prompt
integration, and tenant isolation through the API.

The API tests use the FakeProvider from conftest (mock model) - they prove
wiring and isolation only.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from apps.api import main as api_main
from brain.core.config_manager import Settings
from memory.manager import (
    MemoryManager,
    ProjectMemoryStore,
    UserMemoryStore,
    WorkingContextStore,
    summarize_messages,
)
from memory.user_memory import looks_like_secret

pytestmark = pytest.mark.mock_model


# ------------------------------------------------------------- summary
def test_summarize_messages_empty_and_invalid_input():
    assert summarize_messages([]) == ""
    assert summarize_messages([{"role": "user", "content": "hi"}], max_chars=0) == ""
    assert summarize_messages([{"role": "system", "content": "sys"}]) == ""
    assert summarize_messages([{"role": "user", "content": "   "}]) == ""


def test_summarize_messages_extractive_and_bounded():
    msgs = [
        {"role": "user", "content": "First question " + "detail " * 60},
        {"role": "assistant", "content": "First answer " + "word " * 80},
        {"role": "user", "content": "Second question"},
        {"role": "assistant", "content": "Second answer"},
    ]
    summary = summarize_messages(msgs, max_chars=220)
    assert summary.startswith("Earlier turns summary: ")
    assert "user: Second question" in summary
    assert "assistant: Second answer" in summary
    assert len(summary) <= len("Earlier turns summary: ") + 220 + 10
    # The earliest turn is dropped when the budget is tight.
    assert "First question" not in summary
    # Chronological order is preserved.
    assert summary.index("Second question") < summary.index("Second answer")


def test_summarize_messages_truncates_single_long_line():
    msgs = [{"role": "user", "content": "x" * 1000}]
    summary = summarize_messages(msgs, max_chars=140)
    assert summary.startswith("Earlier turns summary: user: ")
    assert summary.endswith("…")
    assert len(summary) < 200


# ------------------------------------------------------------- working context
def test_working_context_crud_persistence_and_tenant_isolation(tmp_path):
    path = tmp_path / "wc.json"
    store = WorkingContextStore(str(path), max_entries=500)
    assert store.get("default", "conv_1") is None
    entry = store.update("default", "conv_1", last_domain="coding", last_question="hi")
    assert entry["last_domain"] == "coding"
    assert "updated_at" in entry

    assert store.get("default", "conv_1")["last_question"] == "hi"
    assert store.get("acme", "conv_1") is None  # tenant isolation
    store.update("acme", "conv_1", last_domain="cybersecurity")
    assert store.get("default", "conv_1")["last_domain"] == "coding"
    assert store.get("acme", "conv_1")["last_domain"] == "cybersecurity"

    # Persisted and reloaded by a fresh instance.
    reloaded = WorkingContextStore(str(path))
    assert reloaded.get("acme", "conv_1")["last_domain"] == "cybersecurity"
    assert reloaded.delete("acme", "conv_1") is True
    assert reloaded.delete("acme", "conv_1") is False
    assert WorkingContextStore(str(path)).get("acme", "conv_1") is None

    with pytest.raises(ValueError):
        store.update("default", "", last_domain="coding")
    with pytest.raises(ValueError):
        store.get("bad tenant!", "conv_1")


def test_working_context_prunes_to_max_entries(tmp_path):
    store = WorkingContextStore(str(tmp_path / "wc.json"), max_entries=2)
    store.update("default", "c1", last_domain="coding")
    store.update("default", "c2", last_domain="coding")
    store.update("default", "c3", last_domain="coding")
    reloaded = WorkingContextStore(str(tmp_path / "wc.json"), max_entries=2)
    present = [cid for cid in ("c1", "c2", "c3") if reloaded.get("default", cid)]
    assert "c3" in present
    assert len(present) == 2


def test_working_context_survives_corrupt_file(tmp_path):
    path = tmp_path / "wc.json"
    path.write_text("{broken json", encoding="utf-8")
    store = WorkingContextStore(str(path))
    assert store.get("default", "anything") is None
    store.update("default", "c1", last_domain="coding")
    assert json.loads(path.read_text(encoding="utf-8"))["default:c1"]["last_domain"] == "coding"


# ------------------------------------------------------------- project memory
def test_project_memory_config_decisions_and_delete(tmp_path):
    store = ProjectMemoryStore(str(tmp_path / "projects"))
    assert store.get("default", "demo") == {"project_id": "demo", "config": {}, "decisions": []}
    data = store.set_config("default", "demo", "stack", "python")
    assert data["config"] == {"stack": "python"}
    data = store.set_config("default", "demo", "db", {"engine": "sqlite", "wal": True})
    assert data["config"]["db"] == {"engine": "sqlite", "wal": True}

    data = store.add_decision(
        "default", "demo", "Use SQLite", "Local first storage", author="alice", tags=["db", "v1"]
    )
    assert len(data["decisions"]) == 1
    dec = data["decisions"][0]
    assert dec["id"].startswith("dec_")
    assert dec["title"] == "Use SQLite"
    assert dec["author"] == "alice"
    assert dec["tags"] == ["db", "v1"]

    text = store.context_text("default", "demo")
    assert "Project memory (user-approved) for project 'demo':" in text
    assert "stack=python" in text
    assert "decision: Use SQLite - Local first storage" in text
    assert store.context_text("acme", "demo") == ""
    assert store.context_text("default", "") == ""

    # Tenant separation for the same project id.
    store.set_config("acme", "demo", "stack", "rust")
    assert store.get("default", "demo")["config"]["stack"] == "python"
    assert store.get("acme", "demo")["config"]["stack"] == "rust"

    assert store.delete("default", "demo") is True
    assert store.delete("default", "demo") is False
    assert store.get("default", "demo")["config"] == {}
    assert store.get("acme", "demo")["config"]["stack"] == "rust"


@pytest.mark.parametrize("bad", ["", "..", "../escape", "a/b", "a\\b", ".hidden", "x" * 65, "bad id"])
def test_project_memory_and_user_memory_reject_unsafe_scope_ids(tmp_path, bad):
    projects = ProjectMemoryStore(str(tmp_path / "projects"))
    with pytest.raises(ValueError):
        projects.get("default", bad)
    with pytest.raises(ValueError):
        projects.set_config("default", bad, "k", "v")
    with pytest.raises(ValueError):
        projects.add_decision("default", bad, "t", "d")
    users = UserMemoryStore(str(tmp_path / "users"))
    with pytest.raises(ValueError):
        users.get_all(bad)


def test_project_memory_refuses_secret_looking_values(tmp_path):
    store = ProjectMemoryStore(str(tmp_path / "projects"))
    with pytest.raises(ValueError) as exc:
        store.set_config("default", "demo", "api_key", "abc")
    assert "secret-looking" in str(exc.value)
    with pytest.raises(ValueError):
        store.set_config("default", "demo", "note", "sk-1234567890abcdefghij")  # secret-scan: ignore
    with pytest.raises(ValueError):
        store.set_config("default", "demo", "token_value", "plain")
    with pytest.raises(ValueError):
        store.add_decision("default", "demo", "Deploy", "use password=supersecret in prod")
    assert store.get("default", "demo")["config"] == {}
    assert store.get("default", "demo")["decisions"] == []


def test_project_memory_validation_and_corrupt_file(tmp_path):
    store = ProjectMemoryStore(str(tmp_path / "projects"))
    with pytest.raises(ValueError):
        store.set_config("default", "demo", "bad key!", "v")
    with pytest.raises(ValueError):
        store.set_config("default", "demo", "obj", {1, 2, 3})  # not JSON serializable
    with pytest.raises(ValueError):
        store.add_decision("default", "demo", "   ", "no title")

    path = tmp_path / "projects" / "default" / "demo.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("not json at all", encoding="utf-8")
    assert store.get("default", "demo") == {"project_id": "demo", "config": {}, "decisions": []}
    store.set_config("default", "demo", "ok", "yes")
    assert store.get("default", "demo")["config"] == {"ok": "yes"}


# ------------------------------------------------------------- user memory
def test_looks_like_secret_detection():
    assert looks_like_secret("api_key", "value") is True
    assert looks_like_secret("user_password", "x") is True
    assert looks_like_secret("note", "sk-1234567890abcdef") is True  # secret-scan: ignore
    assert looks_like_secret("note", "ghp_abcdefgh12345678") is True
    assert looks_like_secret("note", "-----BEGIN RSA PRIVATE KEY-----") is True  # secret-scan: ignore
    assert looks_like_secret("note", "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8") is True
    assert looks_like_secret("language", "hi") is False
    assert looks_like_secret("theme", "dark") is False
    assert looks_like_secret("response_style", "concise bullet points") is False


def test_user_memory_store_crud_isolation_and_secret_refusal(tmp_path):
    store = UserMemoryStore(str(tmp_path / "users"))
    assert store.get_all("default") == {}
    store.set_preference("default", "language", "hi")
    store.set_preference("default", "theme", "dark")
    assert store.get_all("default") == {"language": "hi", "theme": "dark"}
    assert (tmp_path / "users" / "default.json").is_file()

    # Tenant isolation.
    store.set_preference("acme", "language", "en")
    assert store.get_all("acme") == {"language": "en"}
    assert store.get_all("default")["language"] == "hi"

    # Secret refusal (nothing stored).
    with pytest.raises(ValueError) as exc:
        store.set_preference("default", "api_key", "value")
    assert "secret-looking" in str(exc.value)
    with pytest.raises(ValueError):
        store.set_preference("default", "note", "sk-abcdefgh12345678")  # secret-scan: ignore
    assert "api_key" not in store.get_all("default")

    assert store.context_text("default") == "User-approved preferences: language=hi, theme=dark"
    assert store.delete_preference("default", "theme") is True
    assert store.delete_preference("default", "theme") is False
    store.delete_all("acme")
    assert store.get_all("acme") == {}
    assert store.get_all("default") == {"language": "hi"}

    with pytest.raises(ValueError):
        store.set_preference("default", "bad key!", "x")


def test_memory_manager_paths_and_prompt_context(make_settings, tmp_path):
    settings = make_settings()
    mgr = MemoryManager(settings)
    assert mgr.prompt_context("default") == ""
    mgr.user.set_preference("default", "response_style", "concise")
    mgr.projects.set_config("default", "demo", "stack", "python")
    mgr.projects.add_decision("default", "demo", "Use SQLite", "Local first")
    ctx = mgr.prompt_context("default", "demo")
    assert ctx.startswith(
        "Memory (user-approved preferences and project notes; not retrieved dataset sources):"
    )
    assert "User-approved preferences: response_style=concise" in ctx
    assert "Project memory (user-approved) for project 'demo':" in ctx
    assert "config: stack=python" in ctx
    assert "decision: Use SQLite - Local first" in ctx
    # Another tenant sees nothing.
    assert mgr.prompt_context("acme", "demo") == ""
    # Unknown project only contributes user preferences.
    only_user = mgr.prompt_context("default", "unknown-project")
    assert "User-approved preferences" in only_user
    assert "Project memory" not in only_user
    # Invalid project id does not crash.
    assert "User-approved preferences" in mgr.prompt_context("default", "../bad")

    # Default locations follow the configured data_dir.
    assert (Path(settings.data_dir) / "user_memory" / "default.json").is_file()
    assert (Path(settings.data_dir) / "projects" / "default" / "demo.json").is_file()
    mgr.working.update("default", "conv_x", last_domain="coding")
    assert (Path(settings.data_dir) / "working_context.json").is_file()

    # Explicit overrides are honored.
    custom_user = tmp_path / "custom_user_memory"
    custom_projects = tmp_path / "custom_projects"
    custom_wc = tmp_path / "custom_wc.json"
    custom = make_settings(
        user_memory_path=str(custom_user),
        projects_dir=str(custom_projects),
        working_context_path=str(custom_wc),
    )
    mgr2 = MemoryManager(custom)
    mgr2.user.set_preference("default", "language", "en")
    mgr2.projects.set_config("default", "p1", "k", "v")
    mgr2.working.update("default", "c1", last_domain="coding")
    assert (custom_user / "default.json").is_file()
    assert (custom_projects / "default" / "p1.json").is_file()
    assert custom_wc.is_file()


# ------------------------------------------------------------- API memory endpoints (default client)
def test_user_memory_api_view_update_delete_and_secret_refusal(client):
    c, rt, _ = client
    assert c.get("/api/v1/memory/user").json() == {"preferences": {}}

    r = c.put("/api/v1/memory/user", json={"key": "language", "value": "hi"})
    assert r.status_code == 200
    assert r.json() == {"preferences": {"language": "hi"}}
    assert rt.memory.user.get_all("default") == {"language": "hi"}

    # Secret-looking key or value is refused with 400 and nothing is stored.
    r = c.put("/api/v1/memory/user", json={"key": "api_key", "value": "abc"})
    assert r.status_code == 400
    assert "secret-looking" in r.json()["detail"]
    r = c.put("/api/v1/memory/user", json={"key": "note", "value": "sk-1234567890abcdef"})  # secret-scan: ignore
    assert r.status_code == 400
    assert rt.memory.user.get_all("default") == {"language": "hi"}

    # Invalid key syntax is a validation error.
    r = c.put("/api/v1/memory/user", json={"key": "bad key!", "value": "x"})
    assert r.status_code == 422

    r = c.delete("/api/v1/memory/user/language")
    assert r.status_code == 200 and r.json() == {"deleted": "language"}
    assert c.delete("/api/v1/memory/user/language").status_code == 404

    c.put("/api/v1/memory/user", json={"key": "theme", "value": "dark"})
    c.put("/api/v1/memory/user", json={"key": "language", "value": "en"})
    r = c.delete("/api/v1/memory/user")
    assert r.status_code == 200 and r.json() == {"deleted": "all"}
    assert c.get("/api/v1/memory/user").json() == {"preferences": {}}


def test_project_memory_api_flow(client):
    c, rt, _ = client
    r = c.get("/api/v1/memory/projects/demo")
    assert r.status_code == 200
    assert r.json() == {"project_id": "demo", "config": {}, "decisions": []}

    r = c.put("/api/v1/memory/projects/demo/config", json={"key": "stack", "value": "python"})
    assert r.status_code == 200
    assert r.json()["config"] == {"stack": "python"}

    r = c.post("/api/v1/memory/projects/demo/decisions", json={
        "title": "Use SQLite", "description": "Local first", "author": "alice", "tags": ["db"],
    })
    assert r.status_code == 200
    assert r.json()["decisions"][0]["title"] == "Use SQLite"

    data = c.get("/api/v1/memory/projects/demo").json()
    assert data["config"] == {"stack": "python"}
    assert len(data["decisions"]) == 1

    # Secret refusal and validation errors.
    r = c.put("/api/v1/memory/projects/demo/config", json={"key": "api_key", "value": "x"})
    assert r.status_code == 400
    r = c.post("/api/v1/memory/projects/demo/decisions", json={"title": "x", "description": ""})
    assert r.status_code == 200  # empty description is allowed
    r = c.get("/api/v1/memory/projects/bad..name")
    assert r.status_code == 400
    assert "invalid project id" in r.json()["detail"]

    r = c.delete("/api/v1/memory/projects/demo")
    assert r.status_code == 200 and r.json() == {"deleted": "demo"}
    assert c.delete("/api/v1/memory/projects/demo").status_code == 404
    assert c.get("/api/v1/memory/projects/demo").json()["config"] == {}


def test_working_context_api_tracks_chat_and_can_be_deleted(client):
    c, rt, _ = client
    assert c.get("/api/v1/memory/working?conversation_id=missing").status_code == 404
    assert c.delete("/api/v1/memory/working?conversation_id=missing").status_code == 404

    r = c.post("/api/v1/chat", json={"message": "How do I prevent SQL injection?", "domain": "coding"})
    assert r.status_code == 200
    cid = r.json()["conversation_id"]

    r = c.get(f"/api/v1/memory/working?conversation_id={cid}")
    assert r.status_code == 200
    body = r.json()
    assert body["conversation_id"] == cid
    ctx = body["context"]
    assert ctx["last_domain"] == "coding"
    assert ctx["last_profile"] == "general"
    assert ctx["last_provider"] == "fake-test-provider"
    assert ctx["last_model"] == "fake-model"
    assert ctx["last_question"] == "How do I prevent SQL injection?"
    assert "retrieval_status" in ctx

    r = c.delete(f"/api/v1/memory/working?conversation_id={cid}")
    assert r.status_code == 200 and r.json() == {"deleted": cid}
    assert c.get(f"/api/v1/memory/working?conversation_id={cid}").json()["context"] == {}

    # Deleting the conversation also clears its working context.
    r2 = c.post("/api/v1/chat", json={"message": "Explain Python decorators"})
    cid2 = r2.json()["conversation_id"]
    assert c.delete(f"/api/v1/conversations/{cid2}").status_code == 200
    assert c.get(f"/api/v1/memory/working?conversation_id={cid2}").status_code == 404


def test_memory_context_is_injected_into_system_prompt_not_retrieval(client):
    c, rt, fake = client
    c.put("/api/v1/memory/user", json={"key": "language", "value": "hi"})
    c.put("/api/v1/memory/projects/demo/config", json={"key": "stack", "value": "python"})
    c.post("/api/v1/memory/projects/demo/decisions", json={
        "title": "Use SQLite", "description": "Local first",
    })

    r = c.post("/api/v1/chat", json={"message": "Hello there", "project_id": "demo"})
    assert r.status_code == 200
    assert r.json()["conversation_id"].startswith("conv_")
    call = fake.calls[-1]
    system = call.messages[0]["content"]
    user = call.messages[-1]["content"]
    assert "User-approved preferences: language=hi" in system
    assert "Project memory (user-approved) for project 'demo':" in system
    assert "config: stack=python" in system
    assert "decision: Use SQLite - Local first" in system
    # Memory is context, not retrieved dataset evidence.
    assert "Project memory" not in user
    assert "User-approved preferences" not in user
    # Second turn: working context from the first turn is included.
    r2 = c.post("/api/v1/chat", json={
        "message": "Follow up", "project_id": "demo", "conversation_id": r.json()["conversation_id"],
    })
    assert r2.status_code == 200
    system2 = fake.calls[-1].messages[0]["content"]
    assert "Working context (task state of this conversation):" in system2
    assert "last_question=Hello there" in system2
    # Project id is persisted on the conversation.
    conv = c.get(f"/api/v1/conversations/{r.json()['conversation_id']}").json()
    assert conv["project_id"] == "demo"


def test_conversation_summary_is_generated_and_used_on_later_turns(runtime, fake_provider):
    rt = runtime(fake_provider, summarize_after_messages=2, max_history_messages=4)
    previous = api_main.runtime
    api_main.runtime = rt
    try:
        c = TestClient(api_main.app)
        r1 = c.post("/api/v1/chat", json={"message": "First question about Python?"})
        assert r1.status_code == 200
        cid = r1.json()["conversation_id"]
        assert c.get(f"/api/v1/conversations/{cid}").json()["summary"] == ""

        r2 = c.post("/api/v1/chat", json={"message": "Second question?", "conversation_id": cid})
        assert r2.status_code == 200
        conv = c.get(f"/api/v1/conversations/{cid}").json()
        summary = conv["summary"]
        assert summary.startswith("Earlier turns summary:")
        assert "user: First question about Python?" in summary
        assert "assistant: FAKE-ANSWER" in summary
        assert conv["messages"][-1]["role"] == "assistant"

        # Third turn: the summary is placed in the system prompt.
        fake_provider.calls.clear()
        r3 = c.post("/api/v1/chat", json={"message": "Third question?", "conversation_id": cid})
        assert r3.status_code == 200
        system3 = fake_provider.calls[-1].messages[0]["content"]
        assert "Earlier turns summary:" in system3
        assert "user: First question about Python?" in system3
        # And recent history is still present as messages.
        contents = [m["content"] for m in fake_provider.calls[-1].messages]
        assert any("Second question?" in x for x in contents)
    finally:
        api_main.runtime = previous


# ------------------------------------------------------------- tenant isolation through API
def _with_client(rt):
    previous = api_main.runtime
    api_main.runtime = rt
    tc = TestClient(api_main.app)
    return tc, previous


def test_tenant_api_keys_isolate_memory_conversations_and_knowledge(runtime, fake_provider):
    rt = runtime(
        fake_provider,
        tenant_api_keys=("acme=key-acme-1234567", "beta=key-beta-12345678"),
    )
    tc, previous = _with_client(rt)
    try:
        acme = {"X-API-Key": "key-acme-1234567"}
        beta = {"X-API-Key": "key-beta-12345678"}

        # Missing / invalid keys are rejected.
        assert tc.get("/api/v1/memory/user").status_code == 401
        assert tc.get("/api/v1/memory/user", headers={"X-API-Key": "wrong"}).status_code == 401
        assert tc.get("/api/v1/memory/user", headers={"Authorization": "Bearer key-acme-1234567"}).status_code == 200
        assert tc.get("/api/v1/health").json()["security"]["auth_mode"] == "tenant-api-keys"
        assert tc.get("/api/v1/health").json()["security"]["tenant_isolation_header"] is False

        # acme stores a preference and a document, then chats about it.
        r = tc.put("/api/v1/memory/user", headers=acme, json={"key": "language", "value": "hi"})
        assert r.status_code == 200
        r = tc.post(
            "/api/v1/knowledge/upload", headers=acme,
            data={"domain": "coding"},
            files={"file": ("acme_codeword.md", b"The ACME codeword is ZEBRA-111.\n", "text/markdown")},
        )
        assert r.status_code == 200 and r.json()["status"] == "indexed"
        assert r.json()["tenant"] == "acme"

        r = tc.post("/api/v1/chat", headers=acme, json={
            "message": "What is the ACME codeword?", "domain": "coding",
        })
        assert r.status_code == 200
        acme_chat = r.json()
        acme_conv = acme_chat["conversation_id"]
        assert acme_chat["retrieval_performed"] is True
        assert acme_chat["citations"][0]["source"] == "acme_codeword.md"
        assert acme_chat["answer"].startswith("X") or "ctx" in acme_chat["answer"]

        # X-Tenant-Id is ignored when per-tenant keys are configured.
        r = tc.get("/api/v1/memory/user", headers={**acme, "X-Tenant-Id": "beta"})
        assert r.status_code == 200 and r.json()["preferences"] == {"language": "hi"}

        # beta sees none of acme's memory, knowledge, conversations or working context.
        assert tc.get("/api/v1/memory/user", headers=beta).json()["preferences"] == {}
        assert tc.get("/api/v1/knowledge/documents", headers=beta).json()["documents"] == []
        beta_domains = {d["name"]: d for d in tc.get("/api/v1/knowledge/domains", headers=beta).json()["domains"]}
        assert beta_domains["coding"]["documents"] == 0
        assert beta_domains["coding"]["vectors"] == 0
        acme_domains = {d["name"]: d for d in tc.get("/api/v1/knowledge/domains", headers=acme).json()["domains"]}
        assert acme_domains["coding"]["documents"] == 1
        assert acme_domains["coding"]["vectors"] >= 1

        assert tc.get(f"/api/v1/conversations/{acme_conv}", headers=beta).status_code == 404
        assert tc.delete(f"/api/v1/conversations/{acme_conv}", headers=beta).status_code == 404
        assert tc.get(f"/api/v1/memory/working?conversation_id={acme_conv}", headers=beta).status_code == 404
        assert tc.delete("/api/v1/knowledge/documents/coding/acme_codeword.md", headers=beta).status_code == 404
        beta_convs = tc.get("/api/v1/conversations", headers=beta).json()["conversations"]
        assert beta_convs == []

        # beta asking the same question with acme's conversation id gets its own
        # conversation and no acme evidence.
        r = tc.post("/api/v1/chat", headers=beta, json={
            "message": "What is the ACME codeword?", "domain": "coding",
            "conversation_id": acme_conv,
        })
        assert r.status_code == 200
        beta_chat = r.json()
        assert beta_chat["conversation_id"] != acme_conv
        assert beta_chat["retrieval_performed"] is False
        assert beta_chat["citations"] == []
        assert "not grounded in your dataset" in beta_chat["answer"]
        assert "ZEBRA-111" not in beta_chat["answer"]
        beta_convs = tc.get("/api/v1/conversations", headers=beta).json()["conversations"]
        assert [c["id"] for c in beta_convs] == [beta_chat["conversation_id"]]

        # acme still has its original conversation intact.
        conv = tc.get(f"/api/v1/conversations/{acme_conv}", headers=acme).json()
        assert [m["role"] for m in conv["messages"]] == ["user", "assistant"]
    finally:
        api_main.runtime = previous


def test_single_api_key_with_tenant_header_and_disable_switch(runtime, fake_provider):
    key = "single-secret-key-123456"
    rt = runtime(fake_provider, api_key=key, allow_tenant_header=True, cors_origins=("http://localhost:8000",))
    tc, previous = _with_client(rt)
    try:
        assert tc.get("/api/v1/memory/user").status_code == 401
        assert tc.get("/api/v1/memory/user", headers={"X-API-Key": "nope"}).status_code == 401
        assert tc.get("/api/v1/health").json()["security"]["auth_mode"] == "single-api-key"

        # Default tenant.
        r = tc.put("/api/v1/memory/user", headers={"X-API-Key": key},
                   json={"key": "language", "value": "en"})
        assert r.status_code == 200
        assert rt.memory.user.get_all("default") == {"language": "en"}

        # Header-selected tenant via Authorization: Bearer.
        r = tc.put("/api/v1/memory/user", headers={
            "Authorization": f"Bearer {key}", "X-Tenant-Id": "acme",
        }, json={"key": "language", "value": "hi"})
        assert r.status_code == 200
        assert r.json()["preferences"] == {"language": "hi"}
        assert rt.memory.user.get_all("acme") == {"language": "hi"}
        assert rt.memory.user.get_all("default") == {"language": "en"}
        assert tc.get("/api/v1/memory/user", headers={"X-API-Key": key}).json()["preferences"] == {"language": "en"}

        # Invalid tenant header is rejected.
        r = tc.get("/api/v1/memory/user", headers={"X-API-Key": key, "X-Tenant-Id": "bad tenant!"})
        assert r.status_code == 401
        assert "X-Tenant-Id" in r.json()["detail"]

        # allow_tenant_header=False ignores the header (no client-selected tenant).
        rt.settings.allow_tenant_header = False
        r = tc.put("/api/v1/memory/user", headers={"X-API-Key": key, "X-Tenant-Id": "other"},
                   json={"key": "theme", "value": "dark"})
        assert r.status_code == 200
        assert rt.memory.user.get_all("other") == {}
        assert rt.memory.user.get_all("default") == {"language": "en", "theme": "dark"}
    finally:
        api_main.runtime = previous
