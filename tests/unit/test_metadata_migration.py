"""
MetadataStore schema migration tests.

Builds a database with the legacy (pre-upgrade, commit 075c9d9) schema, then
opens it through MetadataStore and proves the in-place migration preserves all
rows, defaults tenant_id to 'default', enforces tenant-scoped uniqueness and is
idempotent on reopen. No real databases/ are touched.
"""
from __future__ import annotations

import sqlite3

import pytest

from brain.core.exceptions import StorageError
from knowledge.metadata_store import SCHEMA_VERSION, MetadataStore

pytestmark = pytest.mark.unit

LEGACY_SCHEMA = """
CREATE TABLE app_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    domain TEXT NOT NULL,
    source TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    added_at REAL NOT NULL,
    meta_json TEXT DEFAULT '{}',
    UNIQUE(domain, sha256)
);
CREATE TABLE document_versions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    domain TEXT NOT NULL,
    source TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    version INTEGER NOT NULL,
    meta_json TEXT DEFAULT '{}',
    added_at REAL NOT NULL
);
CREATE TABLE chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    domain TEXT NOT NULL,
    source TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    content TEXT NOT NULL,
    vector_id TEXT NOT NULL,
    added_at REAL NOT NULL
);
CREATE VIRTUAL TABLE chunks_fts USING fts5(content, tokenize='unicode61');
CREATE TABLE conversations (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL DEFAULT 'New chat',
    project_id TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    citations_json TEXT DEFAULT '[]',
    created_at REAL NOT NULL
);
CREATE INDEX idx_documents_domain ON documents(domain);
CREATE INDEX idx_documents_source ON documents(domain, source);
CREATE INDEX idx_chunks_domain ON chunks(domain);
CREATE INDEX idx_chunks_doc ON chunks(doc_id);
CREATE INDEX idx_messages_conv ON messages(conversation_id, id);
"""

SHA_A = "a" * 64
SHA_B = "b" * 64


def _make_legacy_db(path) -> str:
    conn = sqlite3.connect(str(path))
    conn.executescript(LEGACY_SCHEMA)
    conn.execute("INSERT INTO app_meta(key, value) VALUES('schema_version', '1')")
    conn.execute(
        "INSERT INTO documents(id, domain, source, sha256, added_at, meta_json) "
        "VALUES(1, 'coding', 'legacy.md', ?, 1000.0, '{\"title\": \"Legacy\"}')",
        (SHA_A,),
    )
    conn.execute(
        "INSERT INTO documents(id, domain, source, sha256, added_at, meta_json) "
        "VALUES(2, 'cybersecurity', 'sec.txt', ?, 1001.0, '{}')",
        (SHA_B,),
    )
    conn.execute(
        "INSERT INTO document_versions(domain, source, sha256, version, meta_json, added_at) "
        "VALUES('coding', 'legacy.md', ?, 1, '{}', 1000.0)",
        (SHA_A,),
    )
    conn.execute(
        "INSERT INTO chunks(id, doc_id, domain, source, chunk_index, content, vector_id, added_at) "
        "VALUES(10, 1, 'coding', 'legacy.md', 0, 'Legacy chunk about ROTATETOKEN keys', 'vec-10', 1000.0)"
    )
    conn.execute("INSERT INTO chunks_fts(rowid, content) VALUES(10, 'Legacy chunk about ROTATETOKEN keys')")
    conn.execute(
        "INSERT INTO chunks(id, doc_id, domain, source, chunk_index, content, vector_id, added_at) "
        "VALUES(11, 2, 'cybersecurity', 'sec.txt', 0, 'Security chunk about FIREWALLTOKEN rules', 'vec-11', 1001.0)"
    )
    conn.execute("INSERT INTO chunks_fts(rowid, content) VALUES(11, 'Security chunk about FIREWALLTOKEN rules')")
    conn.execute(
        "INSERT INTO conversations(id, title, project_id, created_at, updated_at) "
        "VALUES('conv_legacy', 'Old chat', 'proj-1', 1000.0, 1005.0)"
    )
    conn.execute(
        "INSERT INTO messages(conversation_id, role, content, citations_json, created_at) "
        "VALUES('conv_legacy', 'user', 'old question', '[]', 1001.0)"
    )
    conn.execute(
        "INSERT INTO messages(conversation_id, role, content, citations_json, created_at) "
        "VALUES('conv_legacy', 'assistant', 'old answer [S1]', '[{\"source\": \"legacy.md\"}]', 1002.0)"
    )
    conn.commit()
    conn.close()
    return str(path)


def test_legacy_database_migrates_in_place_without_data_loss(tmp_path):
    db_path = _make_legacy_db(tmp_path / "legacy.db")
    store = MetadataStore(db_path)
    try:
        assert store.schema_version() == SCHEMA_VERSION == 3
        assert store.health()["ok"] is True

        # Every legacy column that existed before is still present after migration.
        doc_cols = store._columns("documents")
        assert {"id", "domain", "tenant_id", "source", "sha256", "added_at",
                "updated_at", "version", "meta_json"} <= doc_cols
        for table in ("chunks", "document_versions", "conversations"):
            assert "tenant_id" in store._columns(table)
        assert {"summary", "summary_count", "project_id"} <= store._columns("conversations")

        # Documents preserved with default tenant and version 1.
        docs = {d["id"]: d for d in store.list_documents(tenant="default")}
        assert set(docs) == {1, 2}
        legacy = store.find_by_source("coding", "legacy.md")
        assert legacy["tenant_id"] == "default"
        assert legacy["sha256"] == SHA_A and legacy["version"] == 1
        assert legacy["added_at"] == 1000.0 and legacy["updated_at"] == 1000.0
        assert legacy["meta_json"] == '{"title": "Legacy"}'
        assert store.find_document("coding", SHA_A) == 1
        assert store.find_document("coding", SHA_A, tenant="acme") is None

        # Version history and chunks preserved.
        versions = store.get_document_versions("coding", "legacy.md")
        assert [v["version"] for v in versions] == [1] and versions[0]["sha256"] == SHA_A
        assert store.get_vector_ids("coding") == ["vec-10"]
        assert store.get_vector_ids("cybersecurity") == ["vec-11"]
        rows = store.conn.execute(
            "SELECT id, doc_id, tenant_id, domain, source, chunk_index, content, vector_id "
            "FROM chunks ORDER BY id"
        ).fetchall()
        assert [tuple(r) for r in rows] == [
            (10, 1, "default", "coding", "legacy.md", 0,
             "Legacy chunk about ROTATETOKEN keys", "vec-10"),
            (11, 2, "default", "cybersecurity", "sec.txt", 0,
             "Security chunk about FIREWALLTOKEN rules", "vec-11"),
        ]

        # FTS rows join through chunks and stay searchable + domain scoped.
        hits = store.fts_search("ROTATETOKEN", "coding")
        assert len(hits) == 1 and hits[0]["source"] == "legacy.md"
        assert hits[0]["version"] == 1 and hits[0]["id"] == "vec-10"
        assert store.fts_search("FIREWALLTOKEN", "coding") == []
        assert len(store.fts_search("FIREWALLTOKEN", "cybersecurity")) == 1

        # Conversations and messages preserved, new columns defaulted.
        conv = store.get_conversation("conv_legacy")
        assert conv["id"] == "conv_legacy" and conv["title"] == "Old chat"
        assert conv["tenant_id"] == "default" and conv["project_id"] == "proj-1"
        assert conv["summary"] == "" and conv["summary_count"] == 0
        assert conv["created_at"] == 1000.0 and conv["updated_at"] == 1005.0
        assert store.conversation_exists("conv_legacy", tenant="default") is True
        assert store.conversation_exists("conv_legacy", tenant="acme") is False
        msgs = store.get_messages("conv_legacy")
        assert [(m["role"], m["content"]) for m in msgs] == [
            ("user", "old question"), ("assistant", "old answer [S1]"),
        ]
        assert len(store.list_conversations(tenant="default")) == 1
        assert store.list_conversations(tenant="acme") == []

        # Foreign keys intact.
        assert store.conn.execute("PRAGMA foreign_key_check").fetchall() == []
        assert store.conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"

        # New tenant-scoped uniqueness: the same sha256 may now exist in another tenant.
        doc_id = store.add_document("coding", "copy.md", SHA_A, tenant="acme")
        assert doc_id != 1
        assert store.find_document("coding", SHA_A, tenant="acme") == doc_id
        assert store.find_document("coding", SHA_A, tenant="default") == 1
        # But not twice in the same tenant.
        with pytest.raises(StorageError):
            store.add_document("coding", "copy2.md", SHA_A, tenant="acme")
        # Domain stats without tenant count both; tenant filter separates them.
        assert store.domain_stats()["coding"]["documents"] == 2
        assert store.domain_stats(tenant="default")["coding"]["documents"] == 1
        assert store.domain_stats(tenant="acme")["coding"]["documents"] == 1
        assert store.list_tenants_with_documents() == ["acme", "default"]

        # Signatures are namespaced per tenant/domain after migration.
        assert store.get_embedding_signature("coding") is None
        store.set_embedding_signature("coding", "hashing|dim=384")
        store.set_embedding_signature("coding", "other|dim=8", tenant="acme")
        assert store.get_embedding_signature("coding") == "hashing|dim=384"
        assert store.get_embedding_signature("coding", tenant="acme") == "other|dim=8"
    finally:
        store.close()

    # Reopening an already-migrated database is a no-op that preserves data.
    reopened = MetadataStore(db_path)
    try:
        assert reopened.schema_version() == 3
        assert len(reopened.list_documents()) == 3
        assert reopened.find_by_source("coding", "legacy.md")["sha256"] == SHA_A
        assert reopened.get_conversation("conv_legacy")["title"] == "Old chat"
        assert reopened.get_embedding_signature("coding") == "hashing|dim=384"
        assert reopened.get_embedding_signature("coding", tenant="acme") == "other|dim=8"
        assert reopened.conn.execute("PRAGMA foreign_key_check").fetchall() == []
        counts = {
            t: reopened.conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
            for t in ("documents", "chunks", "chunks_fts", "document_versions", "messages")
        }
        assert counts["documents"] == 3 and counts["chunks"] == 2
        assert counts["chunks_fts"] == 2 and counts["messages"] == 2
        # A second migration pass must leave the schema version intact.
        reopened._migrate()
        assert reopened.schema_version() == 3
    finally:
        reopened.close()


def test_migrating_database_with_legacy_unique_conflict_is_reported_cleanly(tmp_path):
    """A corrupted legacy table that already holds duplicate (domain, sha) rows
    must not silently lose or duplicate data."""
    db_path = tmp_path / "bad.db"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(LEGACY_SCHEMA)
    # Bypass the legacy UNIQUE index by dropping it is not possible in SQLite;
    # instead simulate a legacy schema missing the unique constraint altogether.
    conn.executescript("""
        DROP TABLE documents;
        CREATE TABLE documents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            domain TEXT NOT NULL,
            source TEXT NOT NULL,
            sha256 TEXT NOT NULL,
            added_at REAL NOT NULL,
            meta_json TEXT DEFAULT '{}'
        );
        INSERT INTO documents(domain, source, sha256, added_at) VALUES('coding', 'a.md', 'dup', 1.0);
        INSERT INTO documents(domain, source, sha256, added_at) VALUES('coding', 'b.md', 'dup', 2.0);
    """)
    conn.commit()
    conn.close()

    with pytest.raises(StorageError, match="schema migration failed"):
        MetadataStore(str(db_path))
