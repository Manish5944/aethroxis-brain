"""
Backup / restore tests (database.backup + scripts/backup.py + scripts/restore.py).

All files live under pytest's tmp_path; nothing touches the real project
databases. Covers consistent SQLite snapshots, checksum verification, tamper
detection, safety backups, restore of every component, and refusal to restore
while the API port is listening.
"""
from __future__ import annotations

import json
import os
import socket
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from apps.api import main as api_main
from brain.core.config_manager import Settings
from database.backup import (
    BACKUP_FORMAT,
    BackupError,
    create_backup,
    load_manifest,
    restore_backup,
    sha256_file,
    sqlite_backup,
    sqlite_integrity,
    verify_backup,
)
from knowledge.metadata_store import MetadataStore

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]


def _populated_runtime(runtime):
    rt = runtime()
    result = rt.ingestion.ingest_upload(
        "coding", "alpha.md", b"# Alpha\n\nAlpha service uses parameterized queries.\n"
    )
    assert result["status"] == "indexed"
    cid = rt.metadata.create_conversation("First conversation", tenant="default")
    rt.metadata.add_message(cid, "user", "hello")
    rt.metadata.add_message(cid, "assistant", "hi there", [{"source": "alpha.md"}])
    rt.memory.user.set_preference("default", "language", "en")
    rt.memory.projects.set_config("default", "demo", "stack", "python")
    rt.memory.working.update("default", cid, last_domain="coding")
    return rt, cid, result


def _close_runtime(rt):
    try:
        rt.vectors.close()
    finally:
        rt.metadata.close()


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


# ------------------------------------------------------------- sqlite snapshot
def test_sqlite_backup_is_consistent_with_live_wal_connection(tmp_path):
    src = tmp_path / "live.db"
    store = MetadataStore(str(src))
    try:
        cid = store.create_conversation("Live conversation")
        store.add_message(cid, "user", "hello")
        store.add_message(cid, "assistant", "world")
        snap = tmp_path / "snap.db"
        sqlite_backup(src, snap)
        assert sqlite_integrity(snap) == "ok"
        conn = sqlite3.connect(str(snap))
        try:
            assert conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0] == 1
            assert conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0] == 2
        finally:
            conn.close()
    finally:
        store.close()


def test_sqlite_backup_missing_source_and_corrupt_snapshot(tmp_path):
    with pytest.raises(BackupError):
        sqlite_backup(tmp_path / "missing.db", tmp_path / "out.db")
    assert sqlite_integrity(tmp_path / "missing.db") == "missing database file"
    junk = tmp_path / "junk.db"
    junk.write_bytes(b"this is not a sqlite database" * 10)
    assert sqlite_integrity(junk) != "ok"


# ------------------------------------------------------------- create + verify
def test_create_backup_copies_all_components_and_counts(runtime, tmp_path):
    rt, cid, ingested = _populated_runtime(runtime)
    dest = tmp_path / "backups" / "b1"
    manifest = create_backup(rt.settings, dest, with_documents=True, label="test-label")

    assert manifest["format"] == BACKUP_FORMAT
    assert manifest["label"] == "test-label"
    assert manifest["created_at"]
    assert set(manifest["components"]) == {"metadata", "vectors", "memory", "documents"}
    assert "metadata.db" in manifest["components"]["metadata"]
    assert any(f.startswith("vectors/") for f in manifest["components"]["vectors"])
    assert "memory/user_memory/default.json" in manifest["components"]["memory"]
    assert "memory/projects/default/demo.json" in manifest["components"]["memory"]
    assert "memory/working_context.json" in manifest["components"]["memory"]
    assert "documents/coding/documents/alpha.md" in manifest["components"]["documents"]
    # lock files are never copied
    assert all(not f["path"].endswith((".lock", "/LOCK")) for f in manifest["files"])
    assert manifest["counts"]["documents"] == 1
    assert manifest["counts"]["chunks"] == ingested["chunks"]
    assert manifest["counts"]["conversations"] == 1
    assert manifest["counts"]["messages"] == 2

    # Every listed file exists and its checksum matches the manifest.
    for entry in manifest["files"]:
        path = dest / entry["path"]
        assert path.is_file()
        assert path.stat().st_size == entry["size"]
        assert sha256_file(path) == entry["sha256"]
    assert (dest / "manifest.json").is_file()
    assert load_manifest(dest) == json.loads((dest / "manifest.json").read_text(encoding="utf-8"))
    verified = verify_backup(dest)
    assert verified["label"] == "test-label"

    # Backup metadata.db is an independent consistent snapshot.
    conn = sqlite3.connect(str(dest / "metadata.db"))
    try:
        assert conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0] == 1
        assert conn.execute("SELECT version FROM documents").fetchone()[0] == 1
    finally:
        conn.close()


def test_create_backup_without_documents_and_without_existing_files(make_settings, tmp_path):
    settings = make_settings()
    dest = tmp_path / "empty-backup"
    manifest = create_backup(settings, dest)
    assert manifest["components"] == {"metadata": [], "memory": []}
    assert manifest["files"] == []
    assert "documents" not in manifest["components"]
    verify_backup(dest)  # nothing to mismatch


def test_create_backup_refuses_non_empty_destination(make_settings, tmp_path):
    settings = make_settings()
    dest = tmp_path / "occupied"
    dest.mkdir()
    (dest / "something.txt").write_text("keep me", encoding="utf-8")
    with pytest.raises(BackupError) as exc:
        create_backup(settings, dest)
    assert "already exists" in str(exc.value)
    assert (dest / "something.txt").read_text(encoding="utf-8") == "keep me"

    # An existing empty directory is fine.
    empty = tmp_path / "empty"
    empty.mkdir()
    manifest = create_backup(settings, empty)
    assert manifest["format"] == BACKUP_FORMAT


# ------------------------------------------------------------- tamper detection
def _fresh_backup(runtime, tmp_path):
    rt, cid, _ = _populated_runtime(runtime)
    dest = tmp_path / "backups" / "src"
    create_backup(rt.settings, dest, with_documents=True, label="tamper")
    return rt, dest


def test_verify_detects_tampered_file(runtime, tmp_path):
    rt, dest = _fresh_backup(runtime, tmp_path)
    target = dest / "memory" / "user_memory" / "default.json"
    target.write_text('{"tampered": true}', encoding="utf-8")
    with pytest.raises(BackupError) as exc:
        verify_backup(dest)
    msg = str(exc.value)
    assert "memory/user_memory/default.json" in msg
    assert ("size mismatch" in msg) or ("checksum mismatch" in msg)


def test_verify_detects_checksum_mismatch_with_same_size(runtime, tmp_path):
    rt, dest = _fresh_backup(runtime, tmp_path)
    target = dest / "memory" / "user_memory" / "default.json"
    data = bytearray(target.read_bytes())
    data[-2] = ord("X") if data[-2] != ord("X") else ord("Y")
    target.write_bytes(bytes(data))
    with pytest.raises(BackupError) as exc:
        verify_backup(dest)
    msg = str(exc.value)
    assert "checksum mismatch" in msg
    assert "size mismatch" not in msg


def test_verify_detects_missing_and_unexpected_files(runtime, tmp_path):
    rt, dest = _fresh_backup(runtime, tmp_path)
    (dest / "documents" / "coding" / "documents" / "alpha.md").unlink()
    with pytest.raises(BackupError) as exc:
        verify_backup(dest)
    assert "missing file" in str(exc.value)

    rt2, dest2 = _fresh_backup(runtime, tmp_path / "second")
    (dest2 / "intruder.txt").write_text("unexpected", encoding="utf-8")
    with pytest.raises(BackupError) as exc2:
        verify_backup(dest2)
    assert "unexpected unlisted file" in str(exc2.value)


def test_verify_detects_unsafe_manifest_path(runtime, tmp_path):
    rt, dest = _fresh_backup(runtime, tmp_path)
    manifest_path = dest / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"].append({"path": "../outside.txt", "sha256": "0" * 64, "size": 1})
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(BackupError) as exc:
        verify_backup(dest)
    assert "unsafe path" in str(exc.value)


def test_verify_detects_corrupt_database_even_if_manifest_rehashed(runtime, tmp_path):
    rt, dest = _fresh_backup(runtime, tmp_path)
    db_path = dest / "metadata.db"
    db_path.write_bytes(b"corrupt database bytes" * 50)
    manifest_path = dest / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for entry in manifest["files"]:
        if entry["path"] == "metadata.db":
            entry["sha256"] = sha256_file(db_path)
            entry["size"] = db_path.stat().st_size
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(BackupError) as exc:
        verify_backup(dest)
    assert "integrity check failed" in str(exc.value)


def test_load_manifest_errors(tmp_path):
    with pytest.raises(BackupError) as exc:
        load_manifest(tmp_path)
    assert "missing manifest.json" in str(exc.value)

    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "manifest.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(BackupError) as exc2:
        load_manifest(bad)
    assert "could not read manifest" in str(exc2.value)

    wrong = tmp_path / "wrong"
    wrong.mkdir()
    (wrong / "manifest.json").write_text(json.dumps({"format": 999}), encoding="utf-8")
    with pytest.raises(BackupError) as exc3:
        load_manifest(wrong)
    assert "unsupported backup format" in str(exc3.value)


# ------------------------------------------------------------- restore
def test_restore_roundtrip_restores_state_and_creates_safety_backup(runtime, tmp_path):
    rt, cid, ingested = _populated_runtime(runtime)
    settings = rt.settings
    dest = tmp_path / "backups" / "b1"
    create_backup(settings, dest, with_documents=True, label="roundtrip")

    # Mutate every component after the backup was taken.
    deleted = rt.ingestion.delete_document("coding", "alpha.md")
    assert deleted["status"] == "deleted"
    assert rt.ingestion.ingest_upload(
        "coding", "beta.md", b"# Beta\n\nBeta content added after the backup.\n"
    )["status"] == "indexed"
    cid2 = rt.metadata.create_conversation("Second conversation", tenant="default")
    rt.metadata.add_message(cid2, "user", "added later")
    rt.memory.user.set_preference("default", "language", "fr")
    rt.memory.projects.set_config("default", "demo", "stack", "node")
    rt.memory.projects.set_config("default", "other", "flag", True)
    rt.memory.working.update("default", cid, last_domain="cybersecurity")
    _close_runtime(rt)

    mem_dir = Path(settings.data_dir) / "user_memory"
    (mem_dir / "ghost.json").write_text('{"ghost": 1}', encoding="utf-8")
    # Simulated stale WAL sidecars must be removed by a metadata restore.
    Path(settings.metadata_db + "-wal").write_bytes(b"stale wal")
    Path(settings.metadata_db + "-shm").write_bytes(b"stale shm")

    result = restore_backup(
        dest, settings, components=["metadata", "vectors", "memory", "documents"],
        check_running=False,
    )
    assert set(result["restored"]) == {"metadata", "vectors", "memory", "documents"}
    assert result["source_backup"] == str(dest)
    assert result["backup_created_at"]

    # Safety backup captured the PRE-restore state (including documents).
    safety = Path(result["safety_backup"])
    assert safety.is_dir()
    assert safety.parent == dest.parent
    safety_manifest = verify_backup(safety)
    assert safety_manifest["label"] == "pre-restore"
    assert "documents" in safety_manifest["components"]
    assert "documents/coding/documents/beta.md" in safety_manifest["components"]["documents"]
    assert safety_manifest["counts"]["conversations"] == 2
    safety_prefs = json.loads(
        (safety / "memory" / "user_memory" / "default.json").read_text(encoding="utf-8")
    )
    assert safety_prefs == {"language": "fr"}

    # Stale sidecars are gone, ghost memory file is gone.
    assert not Path(settings.metadata_db + "-wal").exists()
    assert not Path(settings.metadata_db + "-shm").exists()
    assert not (mem_dir / "ghost.json").exists()

    # Reopen with the same settings: everything matches the backup.
    rt2 = api_main.Runtime(settings)
    try:
        docs = rt2.metadata.list_documents("coding", tenant="default")
        assert [d["source"] for d in docs] == ["alpha.md"]
        assert docs[0]["version"] == 1
        assert [f["source"] for f in rt2.ingestion.list_documents(tenant="default")] == ["alpha.md"]
        stored_docs = Path(settings.documents_root) / "coding" / "documents"
        assert sorted(p.name for p in stored_docs.iterdir() if p.is_file()) == ["alpha.md"]
        convs = rt2.metadata.list_conversations(tenant="default")
        assert [c["title"] for c in convs] == ["First conversation"]
        msgs = rt2.metadata.get_messages(cid, limit=10)
        assert [m["role"] for m in msgs] == ["user", "assistant"]
        assert msgs[1]["citations"] == [{"source": "alpha.md"}]
        assert rt2.memory.user.get_all("default") == {"language": "en"}
        assert rt2.memory.projects.get("default", "demo")["config"] == {"stack": "python"}
        assert rt2.memory.projects.get("default", "other")["config"] == {}
        assert rt2.memory.working.get("default", cid)["last_domain"] == "coding"
        # Vectors were restored and are searchable through hybrid retrieval.
        assert rt2.vectors.count_ids("coding", tenant="default") == ingested["chunks"]
        retrieval = rt2.retriever.retrieve("alpha service parameterized queries", "coding")
        assert retrieval.has_results
        assert retrieval.citations[0].source == "alpha.md"
    finally:
        _close_runtime(rt2)


def test_restore_metadata_only_leaves_other_components(runtime, tmp_path):
    rt, cid, _ = _populated_runtime(runtime)
    settings = rt.settings
    dest = tmp_path / "backups" / "meta-only"
    create_backup(settings, dest, label="meta")
    # mutate metadata + memory
    cid2 = rt.metadata.create_conversation("Only in current", tenant="default")
    rt.memory.user.set_preference("default", "language", "de")
    _close_runtime(rt)
    (Path(settings.data_dir) / "user_memory" / "current-only.json").write_text("{}", encoding="utf-8")

    result = restore_backup(dest, settings, components=["metadata"], check_running=False)
    assert set(result["restored"]) == {"metadata"}
    # Memory was NOT restored (component not selected).
    assert (Path(settings.data_dir) / "user_memory" / "current-only.json").exists()
    rt2 = api_main.Runtime(settings)
    try:
        assert rt2.memory.user.get_all("default") == {"language": "de"}
        convs = rt2.metadata.list_conversations(tenant="default")
        assert [c["title"] for c in convs] == ["First conversation"]
    finally:
        _close_runtime(rt2)
    # Safety backup only exists because there was existing state; metadata only.
    assert Path(result["safety_backup"]).is_dir()


def test_restore_refuses_while_api_port_is_listening(make_settings, tmp_path):
    settings = make_settings()
    rt = api_main.Runtime(settings)
    try:
        rt.ingestion.ingest_upload("coding", "doc.md", b"# Doc\n\nSome content here.\n")
    finally:
        _close_runtime(rt)
    dest = tmp_path / "backups" / "b"
    create_backup(settings, dest, label="port-test")

    port = _free_port()
    settings.api_port = port
    server = socket.socket()
    server.bind(("127.0.0.1", port))
    server.listen(1)
    try:
        with pytest.raises(BackupError) as exc:
            restore_backup(dest, settings)
        assert "Stop services first" in str(exc.value)
        assert "scripts\\stop.ps1" in str(exc.value)
        # Nothing was created next to the backup.
        assert not any(p.name.startswith("pre-restore-") for p in dest.parent.iterdir())
    finally:
        server.close()


def test_restore_refuses_missing_documents_component(make_settings, tmp_path):
    settings = make_settings()
    dest = tmp_path / "backups" / "no-docs"
    create_backup(settings, dest, with_documents=False)
    with pytest.raises(BackupError) as exc:
        restore_backup(dest, settings, components=["documents"], check_running=False)
    assert "contains no documents component" in str(exc.value)
    assert "--with-documents" in str(exc.value)


def test_restore_rejects_unknown_component(make_settings, tmp_path):
    settings = make_settings()
    dest = tmp_path / "backups" / "b"
    create_backup(settings, dest)
    with pytest.raises(BackupError) as exc:
        restore_backup(dest, settings, components=["metadata", "bogus"], check_running=False)
    assert "unknown components: bogus" in str(exc.value)


def test_restore_aborts_if_safety_backup_fails(runtime, tmp_path, monkeypatch):
    rt, cid, _ = _populated_runtime(runtime)
    settings = rt.settings
    dest = tmp_path / "backups" / "b1"
    create_backup(settings, dest, label="safety-check")
    # Current state has an extra conversation that must survive a failed restore.
    rt.metadata.create_conversation("Current state must survive", tenant="default")
    _close_runtime(rt)

    real_create = __import__("database.backup", fromlist=["create_backup"]).create_backup

    def failing_create(settings_, dest_, **kwargs):
        if kwargs.get("label") == "pre-restore":
            raise BackupError("disk full simulation")
        return real_create(settings_, dest_, **kwargs)

    monkeypatch.setattr("database.backup.create_backup", failing_create)
    with pytest.raises(BackupError) as exc:
        restore_backup(dest, settings, components=["metadata"], check_running=False)
    assert "safety backup" in str(exc.value)
    # Original database was not replaced.
    store = MetadataStore(settings.metadata_db)
    try:
        titles = [c["title"] for c in store.list_conversations(tenant="default")]
        assert "Current state must survive" in titles
    finally:
        store.close()


# ------------------------------------------------------------- CLI scripts
def _cli_env(tmp_path):
    env = os.environ.copy()
    env.update({
        "PYTHONUTF8": "1",
        "DATA_DIR": str(tmp_path / "data"),
        "VECTOR_DIR": str(tmp_path / "data" / "vector"),
        "METADATA_DB": str(tmp_path / "data" / "metadata.db"),
        "DOCUMENTS_ROOT": str(tmp_path / "knowledge_domains"),
        "API_HOST": "127.0.0.1",
        "API_PORT": str(_free_port()),
    })
    for key in ("USER_MEMORY_PATH", "PROJECTS_DIR", "WORKING_CONTEXT_PATH"):
        env.pop(key, None)
    return env


def test_backup_and_restore_cli_roundtrip(tmp_path):
    env = _cli_env(tmp_path)
    settings = Settings(
        data_dir=env["DATA_DIR"],
        vector_dir=env["VECTOR_DIR"],
        metadata_db=env["METADATA_DB"],
        documents_root=env["DOCUMENTS_ROOT"],
        api_port=int(env["API_PORT"]),
    )
    Path(settings.documents_root).mkdir(parents=True, exist_ok=True)
    store = MetadataStore(settings.metadata_db)
    try:
        cid = store.create_conversation("CLI conversation", tenant="default")
        store.add_message(cid, "user", "hello from cli")
    finally:
        store.close()
    (tmp_path / "knowledge_domains" / "coding" / "documents").mkdir(parents=True)
    (tmp_path / "knowledge_domains" / "coding" / "documents" / "cli.md").write_text(
        "# CLI\n\ncli document\n", encoding="utf-8"
    )

    dest = tmp_path / "backups" / "cli-backup"
    proc = subprocess.run(
        [sys.executable, "scripts/backup.py", "--dest", str(dest),
         "--with-documents", "--label", "cli-test"],
        cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    summary = json.loads(proc.stdout)
    assert summary["verified"] is True
    assert summary["backup"] == str(dest)
    assert "documents" in summary["components"]
    assert summary["counts"]["conversations"] == 1

    # Change the database so we can observe the restore.
    store = MetadataStore(settings.metadata_db)
    try:
        store.create_conversation("Added after backup", tenant="default")
    finally:
        store.close()

    # Interactive cancel path makes no changes.
    cancelled = subprocess.run(
        [sys.executable, "scripts/restore.py", str(dest)],
        cwd=str(ROOT), env=env, input="no\n", capture_output=True, text=True, timeout=120,
    )
    assert cancelled.returncode == 1
    assert "cancelled" in cancelled.stdout
    store = MetadataStore(settings.metadata_db)
    try:
        assert len(store.list_conversations(tenant="default")) == 2
    finally:
        store.close()

    # Confirmed restore with documents.
    proc2 = subprocess.run(
        [sys.executable, "scripts/restore.py", str(dest), "--with-documents", "--yes"],
        cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=120,
    )
    assert proc2.returncode == 0, proc2.stderr
    out = json.loads(proc2.stdout)
    assert "metadata" in out["restored"]
    assert "documents" in out["restored"]
    assert out["restored_components"] == ["documents", "memory", "metadata"]
    assert Path(out["safety_backup"]).is_dir()
    store = MetadataStore(settings.metadata_db)
    try:
        convs = store.list_conversations(tenant="default")
        assert [c["title"] for c in convs] == ["CLI conversation"]
    finally:
        store.close()


def test_restore_cli_rejects_tampered_backup(tmp_path):
    env = _cli_env(tmp_path)
    dest = tmp_path / "backups" / "tampered"
    dest.mkdir(parents=True)
    (dest / "manifest.json").write_text(json.dumps({
        "format": BACKUP_FORMAT, "components": {"metadata": ["metadata.db"]},
        "files": [{"path": "metadata.db", "sha256": "0" * 64, "size": 3}],
    }), encoding="utf-8")
    (dest / "metadata.db").write_bytes(b"abc")
    proc = subprocess.run(
        [sys.executable, "scripts/restore.py", str(dest), "--yes"],
        cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 1
    assert "verify failed" in proc.stderr
    assert "checksum mismatch" in proc.stderr
