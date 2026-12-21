"""
Aethroxis Brain - metadata store (SQLite)

Stores documents (tenant + domain scoped, version history, embedding signature
per tenant/domain), chunks (with FTS5 keyword index), conversations
(tenant-scoped with summary memory) and messages.

SQLite keeps the local install dependency-free. All access goes through a
re-entrant lock because the single connection is shared by API worker threads.
Schema changes are explicit migrations so legacy databases are upgraded in
place without data loss. The SQL is parameterised, but this module does NOT
claim PostgreSQL support; see docs/ARCHITECTURE.md for the storage boundary.
"""
from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

from brain.core.exceptions import StorageError
from knowledge.text_utils import word_tokens

SCHEMA_VERSION = 3

SCHEMA = """
CREATE TABLE IF NOT EXISTS app_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    domain TEXT NOT NULL,
    tenant_id TEXT NOT NULL DEFAULT 'default',
    source TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    added_at REAL NOT NULL,
    updated_at REAL NOT NULL DEFAULT 0,
    version INTEGER NOT NULL DEFAULT 1,
    meta_json TEXT DEFAULT '{}',
    UNIQUE(domain, tenant_id, sha256)
);
CREATE TABLE IF NOT EXISTS document_versions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    domain TEXT NOT NULL,
    tenant_id TEXT NOT NULL DEFAULT 'default',
    source TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    version INTEGER NOT NULL,
    meta_json TEXT DEFAULT '{}',
    added_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    domain TEXT NOT NULL,
    tenant_id TEXT NOT NULL DEFAULT 'default',
    source TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    content TEXT NOT NULL,
    vector_id TEXT NOT NULL,
    added_at REAL NOT NULL
);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    content, tokenize='unicode61'
);
CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL DEFAULT 'default',
    title TEXT NOT NULL DEFAULT 'New chat',
    project_id TEXT NOT NULL DEFAULT '',
    summary TEXT NOT NULL DEFAULT '',
    summary_count INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    citations_json TEXT DEFAULT '[]',
    created_at REAL NOT NULL
);
"""

INDEXES = """
CREATE INDEX IF NOT EXISTS idx_documents_domain ON documents(domain, tenant_id);
CREATE INDEX IF NOT EXISTS idx_documents_source ON documents(domain, tenant_id, source);
CREATE INDEX IF NOT EXISTS idx_doc_versions_lookup ON document_versions(domain, tenant_id, source, version);
CREATE INDEX IF NOT EXISTS idx_chunks_domain ON chunks(domain, tenant_id);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
CREATE INDEX IF NOT EXISTS idx_chunks_source ON chunks(domain, tenant_id, source);
CREATE INDEX IF NOT EXISTS idx_conversations_tenant ON conversations(tenant_id, updated_at);
CREATE INDEX IF NOT EXISTS idx_messages_conv ON messages(conversation_id, id);
"""

_TENANT_RE = re.compile(r"^[A-Za-z0-9_-]{1,40}$")


def validate_tenant(tenant: Optional[str]) -> str:
    value = (tenant or "default").strip()
    if not value:
        value = "default"
    if not _TENANT_RE.match(value):
        raise ValueError("invalid tenant id")
    return value


_validate_tenant = validate_tenant


def _fts_query(text: str) -> Optional[str]:
    # Stopwords are stripped so "What is the capital of France?" does not
    # match every chunk that happens to contain "is"/"the"/"of".
    tokens = word_tokens(text)[:16]
    if not tokens:
        return None
    return " OR ".join(f'"{t}"' for t in tokens)


class MetadataStore:
    def __init__(self, db_path: str):
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(
            self.db_path, check_same_thread=False, timeout=30.0
        )
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.execute("PRAGMA busy_timeout=5000")
        self.conn.executescript(SCHEMA)
        self._migrate()
        self.conn.executescript(INDEXES)
        self._set_meta("schema_version", str(SCHEMA_VERSION))
        self.conn.commit()

    # ---------------- migrations / health ----------------
    def _columns(self, table: str) -> set:
        rows = self.conn.execute(f"PRAGMA table_info({table})").fetchall()
        return {r["name"] for r in rows}

    def _add_column(self, table: str, column: str, ddl: str) -> None:
        if column not in self._columns(table):
            self.conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {ddl}")

    def _migrate(self) -> None:
        """Bring legacy databases (commit 075c9d9) up to the current schema."""
        if "tenant_id" not in self._columns("documents"):
            self._rebuild_documents_with_tenant()
        self._add_column("documents", "version", "INTEGER NOT NULL DEFAULT 1")
        self._add_column("documents", "updated_at", "REAL NOT NULL DEFAULT 0")
        self._add_column("chunks", "tenant_id", "TEXT NOT NULL DEFAULT 'default'")
        self._add_column("document_versions", "tenant_id", "TEXT NOT NULL DEFAULT 'default'")
        self._add_column("conversations", "tenant_id", "TEXT NOT NULL DEFAULT 'default'")
        self._add_column("conversations", "project_id", "TEXT NOT NULL DEFAULT ''")
        self._add_column("conversations", "summary", "TEXT NOT NULL DEFAULT ''")
        self._add_column("conversations", "summary_count", "INTEGER NOT NULL DEFAULT 0")

    def _rebuild_documents_with_tenant(self) -> None:
        """Upgrade the legacy UNIQUE(domain, sha256) table to tenant scope."""
        conn = self.conn
        conn.commit()
        old_cols = self._columns("documents")
        version_expr = "version" if "version" in old_cols else "1"
        updated_expr = "updated_at" if "updated_at" in old_cols else "added_at"
        meta_expr = "meta_json" if "meta_json" in old_cols else "'{}'"
        conn.execute("PRAGMA foreign_keys=OFF")
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("""
                CREATE TABLE documents_migrating (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    domain TEXT NOT NULL,
                    tenant_id TEXT NOT NULL DEFAULT 'default',
                    source TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    added_at REAL NOT NULL,
                    updated_at REAL NOT NULL DEFAULT 0,
                    version INTEGER NOT NULL DEFAULT 1,
                    meta_json TEXT DEFAULT '{}',
                    UNIQUE(domain, tenant_id, sha256)
                )
            """)
            conn.execute(
                "INSERT INTO documents_migrating "
                "(id, domain, tenant_id, source, sha256, added_at, updated_at, version, meta_json) "
                f"SELECT id, domain, 'default', source, sha256, added_at, "
                f"{updated_expr}, {version_expr}, {meta_expr} FROM documents"
            )
            conn.execute("DROP TABLE documents")
            conn.execute("ALTER TABLE documents_migrating RENAME TO documents")
            conn.execute("COMMIT")
        except Exception as exc:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise StorageError(f"schema migration failed: {exc}") from exc
        finally:
            conn.execute("PRAGMA foreign_keys=ON")
        problems = conn.execute("PRAGMA foreign_key_check").fetchall()
        if problems:
            raise StorageError(
                f"schema migration left {len(problems)} foreign key violation(s)"
            )

    def _get_meta(self, key: str, default: Optional[str] = None) -> Optional[str]:
        row = self.conn.execute(
            "SELECT value FROM app_meta WHERE key=?", (key,)
        ).fetchone()
        return row["value"] if row else default

    def _set_meta(self, key: str, value: str) -> None:
        self.conn.execute(
            "INSERT INTO app_meta(key, value) VALUES(?,?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, value),
        )

    def schema_version(self) -> int:
        with self._lock:
            try:
                return int(self._get_meta("schema_version", "0") or 0)
            except (sqlite3.Error, ValueError):
                return 0

    def health(self) -> Dict[str, Any]:
        """Cheap read/write sanity check used by /health."""
        try:
            with self._lock:
                self.conn.execute("SELECT 1 FROM documents LIMIT 1").fetchone()
                # A rollback-only write checks writability without changing data.
                self.conn.execute("BEGIN IMMEDIATE")
                self.conn.execute("ROLLBACK")
            return {"ok": True, "error": None, "schema_version": self.schema_version()}
        except Exception as exc:  # noqa: BLE001
            return {
                "ok": False,
                "error": f"{type(exc).__name__}: {str(exc)[:150]}",
                "schema_version": 0,
            }

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            try:
                yield self.conn
                self.conn.commit()
            except sqlite3.Error as exc:
                self.conn.rollback()
                raise StorageError(f"metadata write failed: {exc}") from exc
            except Exception:
                self.conn.rollback()
                raise

    # ---------------- documents & chunks ----------------
    def find_document(self, domain: str, sha256: str, tenant: str = "default") -> Optional[int]:
        tenant_id = validate_tenant(tenant)
        with self._lock:
            row = self.conn.execute(
                "SELECT id FROM documents WHERE domain=? AND tenant_id=? AND sha256=?",
                (domain, tenant_id, sha256),
            ).fetchone()
            return row["id"] if row else None

    def find_document_record(self, domain: str, sha256: str,
                             tenant: str = "default") -> Optional[Dict[str, Any]]:
        tenant_id = validate_tenant(tenant)
        with self._lock:
            row = self.conn.execute(
                "SELECT * FROM documents WHERE domain=? AND tenant_id=? AND sha256=?",
                (domain, tenant_id, sha256),
            ).fetchone()
            return dict(row) if row else None

    def find_by_source(self, domain: str, source: str,
                       tenant: str = "default") -> Optional[Dict[str, Any]]:
        tenant_id = validate_tenant(tenant)
        with self._lock:
            row = self.conn.execute(
                "SELECT * FROM documents WHERE domain=? AND tenant_id=? AND source=? "
                "ORDER BY id DESC LIMIT 1",
                (domain, tenant_id, source),
            ).fetchone()
            return dict(row) if row else None

    def latest_version(self, domain: str, source: str, tenant: str = "default") -> int:
        tenant_id = validate_tenant(tenant)
        with self._lock:
            row = self.conn.execute(
                "SELECT COALESCE(MAX(version), 0) AS v FROM document_versions "
                "WHERE domain=? AND tenant_id=? AND source=?",
                (domain, tenant_id, source),
            ).fetchone()
            hist = int(row["v"] or 0) if row else 0
            cur = self.conn.execute(
                "SELECT COALESCE(MAX(version), 0) AS v FROM documents "
                "WHERE domain=? AND tenant_id=? AND source=?",
                (domain, tenant_id, source),
            ).fetchone()
            return max(hist, int(cur["v"] or 0) if cur else 0)

    def get_document_versions(self, domain: str, source: str,
                              tenant: str = "default") -> List[Dict[str, Any]]:
        tenant_id = validate_tenant(tenant)
        with self._lock:
            rows = self.conn.execute(
                "SELECT source, sha256, version, added_at FROM document_versions "
                "WHERE domain=? AND tenant_id=? AND source=? ORDER BY version DESC",
                (domain, tenant_id, source),
            ).fetchall()
        return [dict(r) for r in rows]

    def add_document(self, domain: str, source: str, sha256: str,
                     meta: Optional[Dict[str, Any]] = None,
                     version: int = 1, tenant: str = "default") -> int:
        """Legacy single-row insert (prefer add_document_with_chunks)."""
        tenant_id = validate_tenant(tenant)
        with self._write() as conn:
            now = time.time()
            cur = conn.execute(
                "INSERT INTO documents(domain, tenant_id, source, sha256, added_at, "
                "updated_at, version, meta_json) VALUES(?,?,?,?,?,?,?,?)",
                (domain, tenant_id, source, sha256, now, now, int(version),
                 json.dumps(meta or {}, ensure_ascii=False)),
            )
            doc_id = int(cur.lastrowid)
            conn.execute(
                "INSERT INTO document_versions(domain, tenant_id, source, sha256, version, "
                "meta_json, added_at) VALUES(?,?,?,?,?,?,?)",
                (domain, tenant_id, source, sha256, int(version),
                 json.dumps(meta or {}, ensure_ascii=False), now),
            )
            return doc_id

    def add_chunks(self, doc_id: int, domain: str, source: str,
                   chunks: Sequence[str], vector_ids: Sequence[str],
                   tenant: str = "default") -> List[int]:
        tenant_id = validate_tenant(tenant)
        with self._write() as conn:
            ids: List[int] = []
            now = time.time()
            for i, (content, vid) in enumerate(zip(chunks, vector_ids)):
                cur = conn.execute(
                    "INSERT INTO chunks(doc_id, domain, tenant_id, source, chunk_index, "
                    "content, vector_id, added_at) VALUES(?,?,?,?,?,?,?,?)",
                    (doc_id, domain, tenant_id, source, i, content, vid, now),
                )
                cid = int(cur.lastrowid)
                conn.execute(
                    "INSERT INTO chunks_fts(rowid, content) VALUES(?,?)", (cid, content)
                )
                ids.append(cid)
            return ids

    def add_document_with_chunks(
        self,
        domain: str,
        source: str,
        sha256: str,
        meta: Optional[Dict[str, Any]],
        chunks: Sequence[str],
        vector_ids: Sequence[str],
        *,
        version: int = 1,
        embedder_signature: Optional[str] = None,
        replace_source: Optional[str] = None,
        tenant: str = "default",
    ) -> Dict[str, Any]:
        """Atomically replace/insert a document with all chunks and FTS rows.

        Returns ``{doc_id, chunk_ids, version, removed_vector_ids}``. Either
        everything is committed or nothing is; callers delete new vectors on
        failure so no orphan vectors remain from this call.
        """
        if len(chunks) != len(vector_ids):
            raise StorageError("chunk/vector id count mismatch")
        tenant_id = validate_tenant(tenant)
        with self._lock:
            removed_vector_ids: List[str] = []
            try:
                now = time.time()
                if replace_source:
                    rows = self.conn.execute(
                        "SELECT id, vector_id FROM chunks WHERE domain=? AND tenant_id=? "
                        "AND source=?",
                        (domain, tenant_id, replace_source),
                    ).fetchall()
                    removed_vector_ids = [r["vector_id"] for r in rows]
                    chunk_ids_old = [r["id"] for r in rows]
                    if chunk_ids_old:
                        marks = ",".join("?" for _ in chunk_ids_old)
                        self.conn.execute(
                            f"DELETE FROM chunks_fts WHERE rowid IN ({marks})", chunk_ids_old
                        )
                    self.conn.execute(
                        "DELETE FROM chunks WHERE domain=? AND tenant_id=? AND source=?",
                        (domain, tenant_id, replace_source),
                    )
                    self.conn.execute(
                        "DELETE FROM documents WHERE domain=? AND tenant_id=? AND source=?",
                        (domain, tenant_id, replace_source),
                    )
                conflict = self.conn.execute(
                    "SELECT id, source FROM documents WHERE domain=? AND tenant_id=? AND sha256=?",
                    (domain, tenant_id, sha256),
                ).fetchone()
                if conflict is not None:
                    raise StorageError(
                        f"identical content already indexed as '{conflict['source']}'"
                    )
                cur = self.conn.execute(
                    "INSERT INTO documents(domain, tenant_id, source, sha256, added_at, "
                    "updated_at, version, meta_json) VALUES(?,?,?,?,?,?,?,?)",
                    (domain, tenant_id, source, sha256, now, now, int(version),
                     json.dumps(meta or {}, ensure_ascii=False)),
                )
                doc_id = int(cur.lastrowid)
                chunk_ids: List[int] = []
                for i, (content, vid) in enumerate(zip(chunks, vector_ids)):
                    ccur = self.conn.execute(
                        "INSERT INTO chunks(doc_id, domain, tenant_id, source, chunk_index, "
                        "content, vector_id, added_at) VALUES(?,?,?,?,?,?,?,?)",
                        (doc_id, domain, tenant_id, source, i, content, vid, now),
                    )
                    cid = int(ccur.lastrowid)
                    self.conn.execute(
                        "INSERT INTO chunks_fts(rowid, content) VALUES(?,?)", (cid, content)
                    )
                    chunk_ids.append(cid)
                self.conn.execute(
                    "INSERT INTO document_versions(domain, tenant_id, source, sha256, "
                    "version, meta_json, added_at) VALUES(?,?,?,?,?,?,?)",
                    (domain, tenant_id, source, sha256, int(version),
                     json.dumps(meta or {}, ensure_ascii=False), now),
                )
                if embedder_signature:
                    self._set_meta(f"embedder:{tenant_id}:{domain}", embedder_signature)
                self.conn.commit()
                return {
                    "doc_id": doc_id,
                    "chunk_ids": chunk_ids,
                    "version": int(version),
                    "removed_vector_ids": removed_vector_ids,
                }
            except Exception as exc:
                self.conn.rollback()
                if isinstance(exc, StorageError):
                    raise
                if isinstance(exc, sqlite3.Error):
                    raise StorageError(f"metadata transaction failed: {exc}") from exc
                raise

    def fts_search(self, query: str, domain: str, limit: int = 24,
                   tenant: str = "default") -> List[Dict[str, Any]]:
        fts_q = _fts_query(query)
        if not fts_q:
            return []
        tenant_id = validate_tenant(tenant)
        try:
            with self._lock:
                rows = self.conn.execute(
                    "SELECT c.id, c.content, c.source, c.chunk_index, c.vector_id, "
                    "COALESCE(d.version, 1) AS doc_version, d.sha256 AS sha256, "
                    "bm25(chunks_fts) AS rank "
                    "FROM chunks_fts JOIN chunks c ON c.id = chunks_fts.rowid "
                    "LEFT JOIN documents d ON d.id = c.doc_id "
                    "WHERE chunks_fts MATCH ? AND c.domain = ? AND c.tenant_id = ? "
                    "ORDER BY rank LIMIT ?",
                    (fts_q, domain, tenant_id, limit),
                ).fetchall()
        except sqlite3.Error as exc:
            raise StorageError(f"keyword search failed: {exc}") from exc
        return [
            {
                "id": r["vector_id"],
                "chunk_id": r["id"],
                "content": r["content"],
                "source": r["source"],
                "chunk_index": r["chunk_index"],
                "version": int(r["doc_version"] or 1),
                "rank": -float(r["rank"]),
            }
            for r in rows
        ]

    def domain_stats(self, tenant: Optional[str] = None) -> Dict[str, Dict[str, int]]:
        """Per-domain counts. Domains with no documents/chunks are omitted."""
        tenant_id = validate_tenant(tenant) if tenant is not None else None
        with self._lock:
            stats: Dict[str, Dict[str, int]] = {}
            if tenant_id is None:
                doc_rows = self.conn.execute(
                    "SELECT domain, COUNT(*) AS docs FROM documents GROUP BY domain"
                ).fetchall()
                chunk_rows = self.conn.execute(
                    "SELECT domain, COUNT(*) AS chunks FROM chunks GROUP BY domain"
                ).fetchall()
            else:
                doc_rows = self.conn.execute(
                    "SELECT domain, COUNT(*) AS docs FROM documents WHERE tenant_id=? "
                    "GROUP BY domain", (tenant_id,)
                ).fetchall()
                chunk_rows = self.conn.execute(
                    "SELECT domain, COUNT(*) AS chunks FROM chunks WHERE tenant_id=? "
                    "GROUP BY domain", (tenant_id,)
                ).fetchall()
            for row in doc_rows:
                if int(row["docs"]) <= 0:
                    continue
                stats[row["domain"]] = {"documents": int(row["docs"]), "chunks": 0}
            for row in chunk_rows:
                if int(row["chunks"]) <= 0:
                    continue
                stats.setdefault(row["domain"], {"documents": 0, "chunks": 0})
                stats[row["domain"]]["chunks"] = int(row["chunks"])
            return stats

    def list_documents(self, domain: Optional[str] = None,
                       tenant: Optional[str] = None) -> List[Dict[str, Any]]:
        sql = (
            "SELECT d.*, (SELECT COUNT(*) FROM chunks c WHERE c.doc_id=d.id) AS chunks "
            "FROM documents d"
        )
        clauses: List[str] = []
        params: List[Any] = []
        if domain:
            clauses.append("d.domain=?")
            params.append(domain)
        if tenant is not None:
            clauses.append("d.tenant_id=?")
            params.append(validate_tenant(tenant))
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY d.domain, d.source, d.id DESC"
        with self._lock:
            rows = self.conn.execute(sql, tuple(params)).fetchall()
        out = []
        for r in rows:
            item = dict(r)
            try:
                item["meta"] = json.loads(item.pop("meta_json") or "{}")
            except json.JSONDecodeError:
                item["meta"] = {}
            out.append(item)
        return out

    def list_tenants_with_documents(self) -> List[str]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT DISTINCT tenant_id FROM documents"
            ).fetchall()
            rows2 = self.conn.execute(
                "SELECT DISTINCT tenant_id FROM chunks"
            ).fetchall()
        return sorted({str(r["tenant_id"]) for r in rows + rows2 if r["tenant_id"]})

    def delete_document_detailed(self, domain: str, source: str,
                                 tenant: str = "default") -> Dict[str, Any]:
        tenant_id = validate_tenant(tenant)
        with self._lock:
            try:
                doc = self.conn.execute(
                    "SELECT id FROM documents WHERE domain=? AND tenant_id=? AND source=?",
                    (domain, tenant_id, source),
                ).fetchone()
                chunk_rows = self.conn.execute(
                    "SELECT id, vector_id FROM chunks WHERE domain=? AND tenant_id=? AND source=?",
                    (domain, tenant_id, source),
                ).fetchall()
                if doc is None and not chunk_rows:
                    return {"deleted": False, "doc_id": None, "chunks": 0, "vector_ids": []}
                vector_ids = [r["vector_id"] for r in chunk_rows]
                chunk_ids = [r["id"] for r in chunk_rows]
                if chunk_ids:
                    marks = ",".join("?" for _ in chunk_ids)
                    self.conn.execute(
                        f"DELETE FROM chunks_fts WHERE rowid IN ({marks})", chunk_ids
                    )
                self.conn.execute(
                    "DELETE FROM chunks WHERE domain=? AND tenant_id=? AND source=?",
                    (domain, tenant_id, source),
                )
                self.conn.execute(
                    "DELETE FROM documents WHERE domain=? AND tenant_id=? AND source=?",
                    (domain, tenant_id, source),
                )
                self.conn.commit()
                return {
                    "deleted": True,
                    "doc_id": int(doc["id"]) if doc is not None else None,
                    "chunks": len(chunk_ids),
                    "vector_ids": vector_ids,
                }
            except sqlite3.Error as exc:
                self.conn.rollback()
                raise StorageError(f"delete document failed: {exc}") from exc

    def delete_document(self, domain: str, source: str, tenant: str = "default") -> int:
        """Backward-compatible wrapper: deletes metadata and returns chunk count."""
        return int(self.delete_document_detailed(domain, source, tenant=tenant)["chunks"])

    def get_vector_ids(self, domain: str, tenant: str = "default") -> List[str]:
        tenant_id = validate_tenant(tenant)
        with self._lock:
            rows = self.conn.execute(
                "SELECT vector_id FROM chunks WHERE domain=? AND tenant_id=?",
                (domain, tenant_id),
            ).fetchall()
        return [r["vector_id"] for r in rows]

    # ---------------- embedding signatures ----------------
    def get_embedding_signature(self, domain: str, tenant: str = "default") -> Optional[str]:
        tenant_id = validate_tenant(tenant)
        with self._lock:
            return self._get_meta(f"embedder:{tenant_id}:{domain}")

    def set_embedding_signature(self, domain: str, signature: Optional[str],
                                tenant: str = "default") -> None:
        tenant_id = validate_tenant(tenant)
        with self._write() as conn:
            key = f"embedder:{tenant_id}:{domain}"
            if signature:
                self._set_meta(key, signature)
            else:
                conn.execute("DELETE FROM app_meta WHERE key=?", (key,))

    # ---------------- orphan cleanup ----------------
    def orphan_cleanup_metadata(self) -> Dict[str, int]:
        """Remove DB-side orphans left by older non-atomic versions."""
        with self._lock:
            try:
                # Order matters: remove orphan chunks BEFORE orphan FTS rows so
                # the FTS rows of those chunks are removed in the same pass.
                chunk_cur = self.conn.execute(
                    "DELETE FROM chunks WHERE doc_id NOT IN (SELECT id FROM documents)"
                )
                chunks_deleted = chunk_cur.rowcount if chunk_cur.rowcount is not None else 0
                fts_cur = self.conn.execute(
                    "DELETE FROM chunks_fts WHERE rowid NOT IN (SELECT id FROM chunks)"
                )
                fts_deleted = fts_cur.rowcount if fts_cur.rowcount is not None else 0
                empty_cur = self.conn.execute(
                    "DELETE FROM documents WHERE id NOT IN (SELECT DISTINCT doc_id FROM chunks)"
                )
                empty_docs = empty_cur.rowcount if empty_cur.rowcount is not None else 0
                self.conn.commit()
                return {
                    "fts_orphans_removed": max(0, int(fts_deleted)),
                    "chunks_without_document_removed": max(0, int(chunks_deleted)),
                    "documents_without_chunks_removed": max(0, int(empty_docs)),
                }
            except sqlite3.Error as exc:
                self.conn.rollback()
                raise StorageError(f"orphan cleanup failed: {exc}") from exc

    # ---------------- conversations (tenant-scoped) ----------------
    def create_conversation(self, title: str = "New chat", tenant: str = "default",
                            project_id: str = "") -> str:
        tenant_id = validate_tenant(tenant)
        cid = f"conv_{uuid.uuid4().hex[:12]}"
        now = time.time()
        with self._write() as conn:
            conn.execute(
                "INSERT INTO conversations(id, tenant_id, title, project_id, created_at, updated_at) "
                "VALUES(?,?,?,?,?,?)",
                (cid, tenant_id, title[:120], (project_id or "")[:64], now, now),
            )
        return cid

    def touch_conversation(self, cid: str, title: Optional[str] = None,
                           project_id: Optional[str] = None) -> None:
        with self._write() as conn:
            if title and project_id:
                conn.execute(
                    "UPDATE conversations SET updated_at=?, title=?, project_id=? WHERE id=?",
                    (time.time(), title[:120], project_id[:64], cid),
                )
            elif title:
                conn.execute(
                    "UPDATE conversations SET updated_at=?, title=? WHERE id=?",
                    (time.time(), title[:120], cid),
                )
            elif project_id:
                conn.execute(
                    "UPDATE conversations SET updated_at=?, project_id=? WHERE id=?",
                    (time.time(), project_id[:64], cid),
                )
            else:
                conn.execute(
                    "UPDATE conversations SET updated_at=? WHERE id=?",
                    (time.time(), cid),
                )

    def get_conversation(self, cid: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self.conn.execute(
                "SELECT * FROM conversations WHERE id=?", (cid,)
            ).fetchone()
            return dict(row) if row else None

    def conversation_exists(self, cid: str, tenant: Optional[str] = None) -> bool:
        with self._lock:
            if tenant is None:
                row = self.conn.execute(
                    "SELECT 1 FROM conversations WHERE id=?", (cid,)
                ).fetchone()
            else:
                row = self.conn.execute(
                    "SELECT 1 FROM conversations WHERE id=? AND tenant_id=?",
                    (cid, validate_tenant(tenant)),
                ).fetchone()
            return row is not None

    def list_conversations(self, limit: int = 50,
                           tenant: Optional[str] = None) -> List[Dict[str, Any]]:
        sql = (
            "SELECT c.*, (SELECT COUNT(*) FROM messages m WHERE m.conversation_id=c.id) AS msg_count, "
            "(SELECT content FROM messages m WHERE m.conversation_id=c.id ORDER BY m.id DESC LIMIT 1) AS last_msg "
            "FROM conversations c"
        )
        params: List[Any] = []
        if tenant is not None:
            sql += " WHERE c.tenant_id=?"
            params.append(validate_tenant(tenant))
        sql += " ORDER BY c.updated_at DESC LIMIT ?"
        params.append(int(limit))
        with self._lock:
            rows = self.conn.execute(sql, tuple(params)).fetchall()
            return [dict(r) for r in rows]

    def delete_conversation(self, cid: str, tenant: Optional[str] = None) -> bool:
        with self._lock:
            try:
                if tenant is None:
                    row = self.conn.execute(
                        "SELECT id FROM conversations WHERE id=?", (cid,)
                    ).fetchone()
                else:
                    row = self.conn.execute(
                        "SELECT id FROM conversations WHERE id=? AND tenant_id=?",
                        (cid, validate_tenant(tenant)),
                    ).fetchone()
                if row is None:
                    return False
                self.conn.execute("DELETE FROM messages WHERE conversation_id=?", (cid,))
                cur = self.conn.execute("DELETE FROM conversations WHERE id=?", (cid,))
                self.conn.commit()
                return cur.rowcount > 0
            except sqlite3.Error as exc:
                self.conn.rollback()
                raise StorageError(f"delete conversation failed: {exc}") from exc

    def add_message(self, cid: str, role: str, content: str,
                    citations: Optional[list] = None) -> None:
        with self._write() as conn:
            conn.execute(
                "INSERT INTO messages(conversation_id, role, content, citations_json, created_at) "
                "VALUES(?,?,?,?,?)",
                (cid, role, content, json.dumps(citations or [], ensure_ascii=False), time.time()),
            )

    def get_messages(self, cid: str, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT role, content, citations_json, created_at FROM messages "
                "WHERE conversation_id=? ORDER BY id DESC LIMIT ?",
                (cid, limit),
            ).fetchall()
        out = []
        for r in reversed(rows):
            try:
                citations = json.loads(r["citations_json"] or "[]")
            except json.JSONDecodeError:
                citations = []
            out.append({
                "role": r["role"],
                "content": r["content"],
                "citations": citations,
                "created_at": r["created_at"],
            })
        return out

    def get_message_count(self, cid: str) -> int:
        with self._lock:
            row = self.conn.execute(
                "SELECT COUNT(*) AS n FROM messages WHERE conversation_id=?", (cid,)
            ).fetchone()
            return int(row["n"]) if row else 0

    def update_summary(self, cid: str, summary: str, summary_count: int) -> None:
        with self._write() as conn:
            conn.execute(
                "UPDATE conversations SET summary=?, summary_count=? WHERE id=?",
                (summary or "", int(summary_count), cid),
            )

    def close(self) -> None:
        with self._lock:
            try:
                self.conn.close()
            except sqlite3.Error:
                pass
