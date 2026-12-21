"""
Failure-path tests: honest health states, corrupt storage, atomic ingestion
rollback, retrieval outages and backend failures. These tests deliberately
break dependencies and assert the system reports the problem instead of
fabricating success or answers.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from brain.core.exceptions import ModelError, StorageError, VectorStoreError
from brain.model_router import ModelRouter
from knowledge.metadata_store import MetadataStore

pytestmark = pytest.mark.unit


def _counts(rt) -> dict:
    conn = rt.metadata.conn
    return {
        t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
        for t in ("documents", "chunks", "chunks_fts", "document_versions")
    }


# =====================================================================
# Honest health reporting
# =====================================================================
def test_health_unhealthy_when_metadata_store_fails(client, monkeypatch):
    c, rt, _ = client
    assert c.get("/api/v1/health").json()["status"] == "healthy"
    monkeypatch.setattr(rt.metadata, "health", lambda: {
        "ok": False, "error": "sqlite3.OperationalError: database is locked", "schema_version": 3,
    })
    h = c.get("/api/v1/health").json()
    assert h["status"] == "unhealthy"
    assert h["components"]["metadata"]["ok"] is False
    assert "locked" in h["components"]["metadata"]["error"]
    # The model itself is still reachable and reported truthfully.
    assert h["model"]["any_healthy"] is True
    monkeypatch.undo()
    assert c.get("/api/v1/health").json()["status"] == "healthy"


def test_health_unhealthy_when_vector_store_fails(client, monkeypatch):
    c, rt, _ = client
    monkeypatch.setattr(rt.vectors, "health", lambda: {
        "ok": False, "error": "dimension mismatch in collections: aethroxis_coding",
        "dim": 768, "collections": ["aethroxis_coding"], "collection_dims": {"aethroxis_coding": 384},
    })
    h = c.get("/api/v1/health").json()
    assert h["status"] == "unhealthy"
    assert h["components"]["vector_store"]["ok"] is False
    assert h["components"]["embedder_ok"] is True

    # If vector counts also fail, health still answers with zero counts (degraded info, no 500).
    monkeypatch.setattr(rt.vectors, "health", lambda: {"ok": True, "error": None, "dim": 384, "collections": []})
    monkeypatch.setattr(rt.vectors, "counts", lambda: (_ for _ in ()).throw(
        VectorStoreError("cannot list collections")))
    h2 = c.get("/api/v1/health").json()
    assert h2["status"] == "healthy"
    assert h2["knowledge"]["domains"]["coding"]["vectors"] == 0


def test_health_unhealthy_when_embedder_unavailable(client, monkeypatch):
    c, rt, _ = client
    monkeypatch.setattr(rt.embedder, "health", lambda: {
        "active": "unavailable", "neural_available": False, "dimension_valid": False,
        "fallback": False, "dim": 384, "last_error": "RuntimeError: cannot pick",
    })
    h = c.get("/api/v1/health").json()
    assert h["status"] == "unhealthy"
    assert h["components"]["embedder_ok"] is False
    assert h["embedder"]["active"] == "unavailable"


def test_health_degraded_not_healthy_when_all_backends_down(runtime):
    from fastapi.testclient import TestClient

    from apps.api import main as api_main
    from tests.conftest import UnhealthyProvider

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
        assert "start the local model" in h["model"]["note"]
        # Critical components are still fine.
        assert h["components"]["metadata"]["ok"] is True
        assert h["components"]["vector_store"]["ok"] is True
        assert h["components"]["embedder_ok"] is True
    finally:
        api_main.runtime = previous


# =====================================================================
# Corrupt metadata database is rejected, never silently reset
# =====================================================================
def test_corrupt_metadata_database_raises_and_is_not_overwritten(tmp_path):
    bad = tmp_path / "corrupt.db"
    garbage = b"this is definitely not a sqlite database\x00\x01"
    bad.write_bytes(garbage)
    with pytest.raises(sqlite3.DatabaseError):
        MetadataStore(str(bad))
    # The original bytes must remain untouched (no silent reinitialization).
    assert bad.read_bytes() == garbage


# =====================================================================
# Atomic upload rollback via API
# =====================================================================
def test_upload_with_vector_store_down_is_atomic_and_reported(client, monkeypatch):
    c, rt, _ = client

    def fail_upsert(*args, **kwargs):
        raise VectorStoreError("connection refused")

    monkeypatch.setattr(rt.vectors, "upsert", fail_upsert)
    r = c.post("/api/v1/knowledge/upload", data={"domain": "coding"},
               files={"file": ("note.md", b"# Note\n\nImportant content.\n", "text/markdown")})
    assert r.status_code == 400
    detail = r.json()["detail"]
    assert "vector store failed" in detail and "connection refused" in detail
    monkeypatch.undo()
    assert rt.ingestion.list_documents() == []
    assert _counts(rt) == {"documents": 0, "chunks": 0, "chunks_fts": 0, "document_versions": 0}
    domain_dir = rt.ingestion.domain_dir("coding")
    assert not domain_dir.exists() or list(domain_dir.iterdir()) == []
    assert rt.vectors.count_ids("coding") == 0


def test_upload_with_metadata_store_down_rolls_back_vectors_and_file(client, monkeypatch):
    c, rt, _ = client

    def fail_metadata(*args, **kwargs):
        raise StorageError("disk full")

    monkeypatch.setattr(rt.metadata, "add_document_with_chunks", fail_metadata)
    r = c.post("/api/v1/knowledge/upload", data={"domain": "cybersecurity"},
               files={"file": ("policy.md", b"# Policy\n\nRotate keys every 90 days.\n", "text/markdown")})
    assert r.status_code == 400
    detail = r.json()["detail"]
    assert "metadata store failed" in detail and "disk full" in detail
    monkeypatch.undo()
    assert rt.ingestion.list_documents() == []
    domain_dir = rt.ingestion.domain_dir("cybersecurity")
    assert not domain_dir.exists() or list(domain_dir.iterdir()) == []
    # Vectors were upserted before the metadata failure and rolled back.
    assert rt.vectors.count_ids("cybersecurity") == 0
    assert _counts(rt)["documents"] == 0


# =====================================================================
# Retrieval outage: distinct from "no matching documents"
# =====================================================================
def test_chat_reports_retrieval_outage_instead_of_pretending_no_results(client, monkeypatch):
    c, rt, _ = client
    up = c.post("/api/v1/knowledge/upload", data={"domain": "coding"},
                files={"file": ("standard.md", b"# Standard\n\nAlways use parameterized queries.\n",
                                "text/markdown")})
    assert up.status_code == 200
    assert c.post("/api/v1/chat", json={
        "message": "How to prevent SQL injection?", "domain": "coding",
    }).status_code == 200

    monkeypatch.setattr(rt.vectors, "search", lambda *a, **k: (_ for _ in ()).throw(
        VectorStoreError("vector backend down")))
    monkeypatch.setattr(rt.metadata, "fts_search", lambda *a, **k: (_ for _ in ()).throw(
        StorageError("fts backend down")))
    r = c.post("/api/v1/chat", json={
        "message": "How to prevent SQL injection?", "domain": "coding",
    })
    assert r.status_code == 200
    data = r.json()
    assert data["citations"] == []
    assert data["retrieval_performed"] is False
    assert data["degraded"] is True
    assert "Knowledge retrieval failed for: coding." in data["reasoning"]
    assert "Knowledge retrieval failed for the coding domain" in data["answer"]
    assert "vector search unavailable; keyword results only" in data["warnings"]
    assert "keyword search unavailable; vector results only" in data["warnings"]
    # The request still produced a usable conversation record.
    conv = c.get(f"/api/v1/conversations/{data['conversation_id']}").json()
    assert [m["role"] for m in conv["messages"]] == ["user", "assistant"]
    monkeypatch.undo()

    # A genuine no-match query is NOT reported as an outage.
    clean = c.post("/api/v1/chat", json={
        "message": "zebra quantum banana", "domain": "coding",
    }).json()
    assert clean["degraded"] is False
    assert "Knowledge retrieval failed" not in clean["reasoning"]
    assert "not grounded in your dataset" in clean["answer"]


# =====================================================================
# Model backend fails mid-request / mid-stream
# =====================================================================
def test_chat_returns_503_when_provider_fails_and_never_fabricates(client, monkeypatch):
    c, rt, fake = client

    async def fail_chat(request):
        raise ModelError("backend dropped connection")

    monkeypatch.setattr(fake, "chat", fail_chat)
    r = c.post("/api/v1/chat", json={"message": "hello"})
    assert r.status_code == 503
    assert "backend dropped connection" in r.json()["detail"]
    # No fabricated assistant turn is persisted.
    convs = c.get("/api/v1/conversations").json()["conversations"]
    for conv in convs:
        detail = c.get(f"/api/v1/conversations/{conv['id']}").json()
        assert all(m["role"] != "assistant" for m in detail["messages"])


def test_stream_reports_error_when_provider_fails(client, monkeypatch):
    c, rt, fake = client

    async def fail_stream(request):
        raise ModelError("backend dropped stream")
        yield ""  # pragma: no cover

    monkeypatch.setattr(fake, "chat_stream", fail_stream)
    with c.stream("POST", "/api/v1/chat/stream", json={"message": "hello"}) as resp:
        assert resp.status_code == 200
        lines = [line for line in resp.iter_lines() if line.startswith("data: ")]
    events = [json.loads(line[6:]) for line in lines]
    assert events, "expected at least one SSE event"
    assert events[-1]["type"] == "error"
    assert "backend dropped stream" in events[-1]["detail"]
    assert all(e["type"] != "done" for e in events)
    # No assistant message was persisted from the failed stream.
    convs = c.get("/api/v1/conversations").json()["conversations"]
    for conv in convs:
        detail = c.get(f"/api/v1/conversations/{conv['id']}").json()
        assert all(m["role"] != "assistant" for m in detail["messages"])


def test_stream_emits_error_when_all_providers_unhealthy(runtime, monkeypatch):
    """A provider that raises ModelError immediately (no healthy backend)."""
    from fastapi.testclient import TestClient

    from apps.api import main as api_main
    from tests.conftest import ScriptedProvider

    provider = ScriptedProvider(
        replies=[ModelError("all inference backends failed") for _ in range(10)],
        stream_replies=[ModelError("all inference backends failed") for _ in range(10)],
    )
    rt = runtime(provider)
    rt.router = ModelRouter([provider])
    rt.engine.router = rt.router
    previous = api_main.runtime
    api_main.runtime = rt
    try:
        c = TestClient(api_main.app)
        r = c.post("/api/v1/chat", json={"message": "hello"})
        assert r.status_code == 503
        with c.stream("POST", "/api/v1/chat/stream", json={"message": "hello"}) as resp:
            lines = [line for line in resp.iter_lines() if line.startswith("data: ")]
        events = [json.loads(line[6:]) for line in lines]
        assert events[-1]["type"] == "error"
        assert "all inference backends failed" in events[-1]["detail"]
    finally:
        api_main.runtime = previous
