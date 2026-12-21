"""
Aethroxis Brain - metadata store (SQLite, PostgreSQL-ready schema)

Stores documents, chunks (with FTS5 keyword index), conversations and
messages. SQLite keeps the local install dependency-free; the same schema
maps to PostgreSQL for production (see docs/deployment).
"""
from __future__ import annotations

import json
import re
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from knowledge.text_utils import word_tokens

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    domain TEXT NOT NULL,
    source TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    added_at REAL NOT NULL,
    meta_json TEXT DEFAULT '{}',
    UNIQUE(domain, sha256)
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    domain TEXT NOT NULL,
    source TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    content TEXT NOT NULL,
    vector_id TEXT NOT NULL,
    added_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_domain ON chunks(domain);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    content, tokenize='unicode61'
);
CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL DEFAULT 'New chat',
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
CREATE INDEX IF NOT EXISTS idx_messages_conv ON messages(conversation_id);
"""

def _fts_query(text: str) -> str:
    # Stopwords are stripped so "What is the capital of France?" does not
    # match every chunk that happens to contain "is"/"the"/"of".
    tokens = word_tokens(text)[:16]
    if not tokens:
        return '""'
    return " OR ".join(f'"{t}"' for t in tokens)


class MetadataStore:
    def __init__(self, db_path: str):
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    # ---------------- documents & chunks ----------------
    def find_document(self, domain: str, sha256: str) -> Optional[int]:
        row = self.conn.execute(
            "SELECT id FROM documents WHERE domain=? AND sha256=?", (domain, sha256)
        ).fetchone()
        return row["id"] if row else None

    def add_document(self, domain: str, source: str, sha256: str,
                     meta: Optional[Dict[str, Any]] = None) -> int:
        cur = self.conn.execute(
            "INSERT INTO documents(domain, source, sha256, added_at, meta_json) VALUES(?,?,?,?,?)",
            (domain, source, sha256, time.time(), json.dumps(meta or {}, ensure_ascii=False)),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def add_chunks(self, doc_id: int, domain: str, source: str,
                   chunks: Sequence[str], vector_ids: Sequence[str]) -> List[int]:
        ids: List[int] = []
        now = time.time()
        for i, (content, vid) in enumerate(zip(chunks, vector_ids)):
            cur = self.conn.execute(
                "INSERT INTO chunks(doc_id, domain, source, chunk_index, content, vector_id, added_at) "
                "VALUES(?,?,?,?,?,?,?)",
                (doc_id, domain, source, i, content, vid, now),
            )
            cid = int(cur.lastrowid)
            self.conn.execute(
                "INSERT INTO chunks_fts(rowid, content) VALUES(?,?)", (cid, content)
            )
            ids.append(cid)
        self.conn.commit()
        return ids

    def fts_search(self, query: str, domain: str, limit: int = 24) -> List[Dict[str, Any]]:
        try:
            rows = self.conn.execute(
                "SELECT c.id, c.content, c.source, c.chunk_index, c.vector_id, bm25(chunks_fts) AS rank "
                "FROM chunks_fts JOIN chunks c ON c.id = chunks_fts.rowid "
                "WHERE chunks_fts MATCH ? AND c.domain = ? "
                "ORDER BY rank LIMIT ?",
                (_fts_query(query), domain, limit),
            ).fetchall()
        except sqlite3.OperationalError:
            return []
        return [
            {
                "id": r["vector_id"],
                "chunk_id": r["id"],
                "content": r["content"],
                "source": r["source"],
                "chunk_index": r["chunk_index"],
                "rank": -float(r["rank"]),
            }
            for r in rows
        ]

    def domain_stats(self) -> Dict[str, Dict[str, int]]:
        stats: Dict[str, Dict[str, int]] = {}
        for row in self.conn.execute(
            "SELECT domain, COUNT(DISTINCT doc_id) AS docs, COUNT(*) AS chunks "
            "FROM chunks GROUP BY domain"
        ):
            stats[row["domain"]] = {"documents": row["docs"], "chunks": row["chunks"]}
        return stats

    def delete_document(self, domain: str, source: str) -> int:
        ids = [r["id"] for r in self.conn.execute(
            "SELECT id FROM chunks WHERE domain=? AND source=?", (domain, source)
        )]
        for cid in ids:
            self.conn.execute("DELETE FROM chunks_fts WHERE rowid=?", (cid,))
        self.conn.execute("DELETE FROM chunks WHERE domain=? AND source=?", (domain, source))
        self.conn.execute("DELETE FROM documents WHERE domain=? AND source=?", (domain, source))
        self.conn.commit()
        return len(ids)

    # ---------------- conversations ----------------
    def create_conversation(self, title: str = "New chat") -> str:
        cid = f"conv_{uuid.uuid4().hex[:12]}"
        now = time.time()
        self.conn.execute(
            "INSERT INTO conversations(id, title, created_at, updated_at) VALUES(?,?,?,?)",
            (cid, title[:120], now, now),
        )
        self.conn.commit()
        return cid

    def touch_conversation(self, cid: str, title: Optional[str] = None) -> None:
        if title:
            self.conn.execute(
                "UPDATE conversations SET updated_at=?, title=? WHERE id=?",
                (time.time(), title[:120], cid),
            )
        else:
            self.conn.execute(
                "UPDATE conversations SET updated_at=? WHERE id=?", (time.time(), cid)
            )
        self.conn.commit()

    def conversation_exists(self, cid: str) -> bool:
        return self.conn.execute(
            "SELECT 1 FROM conversations WHERE id=?", (cid,)
        ).fetchone() is not None

    def list_conversations(self, limit: int = 50) -> List[Dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT c.*, (SELECT COUNT(*) FROM messages m WHERE m.conversation_id=c.id) AS msg_count, "
            "(SELECT content FROM messages m WHERE m.conversation_id=c.id ORDER BY m.id DESC LIMIT 1) AS last_msg "
            "FROM conversations c ORDER BY updated_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]

    def delete_conversation(self, cid: str) -> bool:
        self.conn.execute("DELETE FROM messages WHERE conversation_id=?", (cid,))
        cur = self.conn.execute("DELETE FROM conversations WHERE id=?", (cid,))
        self.conn.commit()
        return cur.rowcount > 0

    def add_message(self, cid: str, role: str, content: str,
                    citations: Optional[list] = None) -> None:
        self.conn.execute(
            "INSERT INTO messages(conversation_id, role, content, citations_json, created_at) "
            "VALUES(?,?,?,?,?)",
            (cid, role, content, json.dumps(citations or [], ensure_ascii=False), time.time()),
        )
        self.conn.commit()

    def get_messages(self, cid: str, limit: int = 50) -> List[Dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT role, content, citations_json, created_at FROM messages "
            "WHERE conversation_id=? ORDER BY id DESC LIMIT ?",
            (cid, limit),
        ).fetchall()
        out = []
        for r in reversed(rows):
            out.append({
                "role": r["role"],
                "content": r["content"],
                "citations": json.loads(r["citations_json"] or "[]"),
                "created_at": r["created_at"],
            })
        return out

    def close(self) -> None:
        self.conn.close()
