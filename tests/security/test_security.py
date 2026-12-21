"""
Security tests: path traversal, input validation, auth, rate limiting,
upload limits, SQL-injection-shaped input, conversation deletion.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from apps.api import main as api_main
from knowledge.ingestion.pipeline import IngestionPipeline

pytestmark = pytest.mark.unit


# ---------------- filename / path traversal (pure) ----------------
@pytest.mark.parametrize(
    "raw,expected",
    [
        ("../../etc/passwd", "passwd"),
        ("..\\..\\Windows\\win.ini", "win.ini"),
        ("notes.md", "notes.md"),
        ("my file (1).txt", "my file (1).txt"),
        ("a/b/c/report.pdf", "report.pdf"),
    ],
)
def test_safe_filename_strips_directories(raw, expected):
    assert IngestionPipeline.safe_filename(raw) == expected


@pytest.mark.parametrize("raw", ["", "..", ".", "../", ".hidden"])
def test_safe_filename_rejects_empty_and_dotfiles(raw):
    with pytest.raises(ValueError):
        IngestionPipeline.safe_filename(raw)


def test_upload_with_traversal_name_stays_inside_domain_dir(runtime):
    rt = runtime()
    result = rt.ingestion.ingest_upload("coding", "../../../evil.txt", b"some harmless text")
    assert result["status"] == "indexed"
    domain_dir = rt.ingestion.domain_dir("coding").resolve()
    stored = (domain_dir / result["source"]).resolve()
    assert stored.parent == domain_dir
    assert stored.name == "evil.txt"
    assert stored.exists()
    assert not (rt.ingestion.documents_root / "evil.txt").exists()
    assert not (rt.ingestion.documents_root.parent / "evil.txt").exists()


# ---------------- API-level validation (mock model fixture) ----------------
def test_api_rejects_invalid_domain_on_upload(client):
    c, rt, _ = client
    r = c.post("/api/v1/knowledge/upload", data={"domain": "../etc"},
               files={"file": ("a.txt", b"hello world", "text/plain")})
    assert r.status_code == 400
    r2 = c.post("/api/v1/knowledge/upload", data={"domain": "coding"},
                files={"file": ("malware.exe", b"MZ", "application/octet-stream")})
    assert r2.status_code == 400
    assert "unsupported" in r2.json()["detail"]


def test_api_rejects_oversized_upload(client):
    c, rt, _ = client  # max_upload_mb = 1
    big = b"a" * (1024 * 1024 + 10)
    r = c.post("/api/v1/knowledge/upload", data={"domain": "coding"},
               files={"file": ("big.txt", big, "text/plain")})
    assert r.status_code == 413


def test_api_validates_chat_payload(client):
    c, rt, _ = client
    assert c.post("/api/v1/chat", json={"message": ""}).status_code == 422
    assert c.post("/api/v1/chat", json={"message": "x" * 9000}).status_code == 422
    assert c.post("/api/v1/chat", json={"message": "hi", "domain": "nope"}).status_code == 422


def test_api_blocks_unknown_domain_index(client):
    c, rt, _ = client
    r = c.post("/api/v1/knowledge/index", json={"domain": "coding'; DROP TABLE documents;--"})
    assert r.status_code == 400
    # table still intact
    assert rt.metadata.domain_stats() == {}


def test_sql_injection_shaped_question_is_parameterised(client):
    c, rt, _ = client
    r = c.post("/api/v1/chat", json={"message": "'; DROP TABLE conversations; --"})
    assert r.status_code == 200
    # conversations table must still exist and hold the new conversation
    assert rt.metadata.list_conversations(limit=10)


def test_api_key_enforced_when_configured(runtime, fake_provider):
    from fastapi.testclient import TestClient

    rt = runtime(fake_provider, api_key="super-secret-key")  # secret-scan: ignore (test fixture)
    previous = api_main.runtime
    api_main.runtime = rt
    try:
        c = TestClient(api_main.app)
        assert c.post("/api/v1/chat", json={"message": "hi"}).status_code == 401
        assert c.post("/api/v1/chat", json={"message": "hi"},
                      headers={"X-API-Key": "wrong"}).status_code == 401
        ok = c.post("/api/v1/chat", json={"message": "hi"},
                    headers={"X-API-Key": "super-secret-key"})
        assert ok.status_code == 200
        ok2 = c.get("/api/v1/knowledge/domains",
                    headers={"Authorization": "Bearer super-secret-key"})
        assert ok2.status_code == 200
        assert c.get("/api/v1/knowledge/domains").status_code == 401
    finally:
        api_main.runtime = previous


def test_rate_limit_returns_429(runtime, fake_provider):
    from fastapi.testclient import TestClient

    api_main._rate_buckets.clear()
    rt = runtime(fake_provider, rate_limit_per_minute=2)
    previous = api_main.runtime
    api_main.runtime = rt
    try:
        c = TestClient(api_main.app)
        assert c.get("/api/v1/knowledge/domains").status_code == 200
        assert c.get("/api/v1/knowledge/domains").status_code == 200
        assert c.get("/api/v1/knowledge/domains").status_code == 429
    finally:
        api_main.runtime = previous
        api_main._rate_buckets.clear()


def test_user_memory_refuses_secrets_and_allows_deletion(tmp_path):
    from memory.user_memory import UserMemory

    um = UserMemory(storage_path=str(tmp_path / "user.json"))
    um.set_preference("language", "hi")
    assert um.get_preference("language") == "hi"
    for key, value in [
        ("api_key", "abc"),
        ("password", "hunter2"),
        ("openai", "sk-abc1234567890abcd"),  # secret-scan: ignore (fake value for negative test)
        ("github", "ghp_abcdefgh12345678"),  # secret-scan: ignore (fake value for negative test)
        ("blob", "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"),
    ]:
        with pytest.raises(ValueError):
            um.set_preference(key, value)
    assert "api_key" not in um.get_all_preferences()
    um.delete_all()
    assert um.get_all_preferences() == {}
    assert not (tmp_path / "user.json").exists()


def test_audit_log_records_events_without_secrets(client):
    import json

    c, rt, _ = client
    up = c.post("/api/v1/knowledge/upload", data={"domain": "coding"},
                files={"file": ("a.txt", b"hello world", "text/plain")})
    assert up.status_code == 200
    r = c.post("/api/v1/chat", json={"message": "hello"})
    cid = r.json()["conversation_id"]
    c.delete(f"/api/v1/conversations/{cid}")
    log = Path(rt.settings.audit_log)
    assert log.exists()
    events = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    names = [e["event"] for e in events]
    assert "upload" in names and "chat" in names and "conversation_deleted" in names
    chat_event = next(e for e in events if e["event"] == "chat")
    assert "message" not in chat_event and "answer" not in chat_event


def test_dotenv_loader_does_not_override_existing_env(tmp_path, monkeypatch):
    from brain.core.config_manager import load_dotenv_file

    env_file = tmp_path / ".env"
    env_file.write_text("AETHROXIS_TEST_A=from-file\nAETHROXIS_TEST_B=from-file\n", encoding="utf-8")
    monkeypatch.setenv("AETHROXIS_TEST_B", "from-env")
    monkeypatch.delenv("AETHROXIS_TEST_A", raising=False)
    try:
        load_dotenv_file(env_file)
        import os

        assert os.environ["AETHROXIS_TEST_A"] == "from-file"
        assert os.environ["AETHROXIS_TEST_B"] == "from-env"
    finally:
        import os

        os.environ.pop("AETHROXIS_TEST_A", None)


def test_delete_conversation_removes_data(client):
    c, rt, _ = client
    r = c.post("/api/v1/chat", json={"message": "Remember this secret: BANANA-9"})
    assert r.status_code == 200
    cid = r.json()["conversation_id"]
    assert c.get(f"/api/v1/conversations/{cid}").status_code == 200
    assert any(x["id"] == cid for x in c.get("/api/v1/conversations").json()["conversations"])

    d = c.delete(f"/api/v1/conversations/{cid}")
    assert d.status_code == 200 and d.json()["deleted"] == cid
    assert c.get(f"/api/v1/conversations/{cid}").status_code == 404
    assert c.delete(f"/api/v1/conversations/{cid}").status_code == 404
    assert all(x["id"] != cid for x in c.get("/api/v1/conversations").json()["conversations"])
    assert not rt.metadata.get_messages(cid)
