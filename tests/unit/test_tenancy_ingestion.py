"""
Tenant/domain isolation and ingestion reliability tests.

Uses the real IngestionPipeline, Qdrant local VectorStore, SQLite MetadataStore
and Retriever with the deterministic hashing embedder (no network, no model).
Proves storage/isolation/atomicity behavior only - not model quality.
"""
from __future__ import annotations

import hashlib
import uuid
from pathlib import Path

import pytest

from brain.core.exceptions import VectorStoreError
from knowledge.chunking import RecursiveChunker
from knowledge.embeddings import HashingEmbedder

pytestmark = pytest.mark.unit


def _raw_counts(rt) -> dict:
    conn = rt.metadata.conn
    return {
        "documents": conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0],
        "chunks": conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0],
        "fts": conn.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0],
        "versions": conn.execute("SELECT COUNT(*) FROM document_versions").fetchone()[0],
    }


def _domain_files(rt, domain: str, tenant: str = "default") -> list:
    directory = rt.ingestion.domain_dir(domain, tenant)
    if not directory.exists():
        return []
    return sorted(p.name for p in directory.iterdir() if p.is_file())


# ------------------------------------------------------------- layout
def test_domain_dir_layout_and_validation(runtime):
    rt = runtime()
    root = Path(rt.settings.documents_root)
    assert rt.ingestion.domain_dir("coding") == root / "coding" / "documents"
    assert rt.ingestion.domain_dir("coding", "default") == root / "coding" / "documents"
    assert rt.ingestion.domain_dir("coding", "acme") == root / "coding" / "tenants" / "acme" / "documents"
    with pytest.raises(ValueError):
        rt.ingestion.domain_dir("general")
    with pytest.raises(ValueError):
        rt.ingestion.domain_dir("../escape")
    with pytest.raises(ValueError):
        rt.ingestion.domain_dir("coding", "bad tenant!")


def test_safe_filename_strips_paths_and_rejects_hidden(runtime):
    rt = runtime()
    sf = rt.ingestion.safe_filename
    assert sf("../../etc/passwd.md") == "passwd.md"
    assert sf("sub/dir/note.md") == "note.md"
    assert sf(r"C:\Users\x\report.pdf") == "report.pdf"
    assert sf("normal file (1).md") == "normal file (1).md"
    for bad in ("", ".", "..", ".hidden.md", "....", "???"):
        with pytest.raises(ValueError):
            sf(bad)


# ------------------------------------------------------------- tenant + domain isolation
def test_tenants_are_physically_and_logically_isolated(runtime):
    rt = runtime()
    acme = rt.ingestion.ingest_upload(
        "coding", "vault.md", b"# Vault\n\nThe acme vault code is ORANGE-42.\n", tenant="acme"
    )
    default = rt.ingestion.ingest_upload(
        "coding", "vault.md", b"# Vault\n\nThe default vault code is BLUE-17.\n"
    )
    assert acme["status"] == "indexed" and acme["tenant"] == "acme"
    assert default["status"] == "indexed" and default["tenant"] == "default"
    assert acme["source"] == default["source"] == "vault.md"

    root = Path(rt.settings.documents_root)
    assert (root / "coding" / "tenants" / "acme" / "documents" / "vault.md").is_file()
    assert (root / "coding" / "documents" / "vault.md").is_file()
    assert not (root / "coding" / "documents" / "tenants").exists()

    # Distinct vector collections and counts.
    assert rt.vectors.collection_for("coding", "acme") == "aethroxis_acme__coding"
    assert rt.vectors.collection_for("coding") == "aethroxis_coding"
    assert rt.vectors.count_ids("coding", tenant="acme") == acme["chunks"]
    assert rt.vectors.count_ids("coding", tenant="default") == default["chunks"]

    # Retrieval only ever sees the caller tenant's documents.
    res_acme = rt.retriever.retrieve("acme vault code ORANGE-42", "coding", tenant="acme")
    assert res_acme.has_results
    assert {c.source for c in res_acme.citations} == {"vault.md"}
    assert "ORANGE-42" in res_acme.context and "BLUE-17" not in res_acme.context
    res_default = rt.retriever.retrieve("acme vault code ORANGE-42", "coding")
    assert res_default.has_results
    assert "BLUE-17" in res_default.context and "ORANGE-42" not in res_default.context
    res_beta = rt.retriever.retrieve("acme vault code ORANGE-42", "coding", tenant="beta")
    assert res_beta.has_results is False and res_beta.status == "no_results"

    # FTS search is tenant filtered too.
    assert [h["source"] for h in rt.metadata.fts_search("ORANGE-42", "coding", tenant="acme")] == ["vault.md"]
    assert rt.metadata.fts_search("ORANGE-42", "coding", tenant="default") == []
    assert rt.metadata.fts_search("BLUE-17", "coding", tenant="acme") == []

    # Listing and statistics are tenant scoped.
    assert [d["source"] for d in rt.ingestion.list_documents(tenant="acme")] == ["vault.md"]
    assert rt.metadata.domain_stats(tenant="acme")["coding"]["documents"] == 1
    assert rt.metadata.list_tenants_with_documents() == ["acme", "default"]
    # Uploading identical bytes in a third tenant is allowed (unique is per tenant).
    gamma = rt.ingestion.ingest_upload(
        "coding", "vault.md", b"# Vault\n\nThe acme vault code is ORANGE-42.\n", tenant="beta"
    )
    assert gamma["status"] == "indexed"
    # ... but still a duplicate inside the same tenant.
    dup = rt.ingestion.ingest_upload(
        "coding", "other.md", b"# Vault\n\nThe acme vault code is ORANGE-42.\n", tenant="acme"
    )
    assert dup["status"] == "duplicate"


def test_domains_stay_strictly_separate(runtime):
    rt = runtime()
    a = rt.ingestion.ingest_upload(
        "coding", "same.md", b"# Coding note\n\nAlpha token SHAREDWORD is documented here.\n"
    )
    b = rt.ingestion.ingest_upload(
        "cybersecurity", "same.md", b"# Security note\n\nBeta token SHAREDWORD and unique SECONDTOKEN.\n"
    )
    c = rt.ingestion.ingest_upload(
        "code_editing", "same.md", b"# Editing note\n\nGamma token THIRDTOKEN.\n"
    )
    assert a["status"] == b["status"] == c["status"] == "indexed"

    coding = rt.retriever.retrieve("SHAREDWORD", "coding")
    cyber = rt.retriever.retrieve("SHAREDWORD", "cybersecurity")
    edit = rt.retriever.retrieve("SHAREDWORD", "code_editing")
    assert coding.has_results and {x.domain for x in coding.citations} == {"coding"}
    assert cyber.has_results and {x.domain for x in cyber.citations} == {"cybersecurity"}
    assert edit.has_results is False and edit.status == "no_results"

    # FTS results never cross the domain boundary.
    assert rt.metadata.fts_search("SECONDTOKEN", "coding") == []
    assert len(rt.metadata.fts_search("SECONDTOKEN", "cybersecurity")) == 1
    assert rt.metadata.fts_search("THIRDTOKEN", "cybersecurity") == []
    # Delete in one domain leaves the same-named document in another domain intact.
    deleted = rt.ingestion.delete_document("cybersecurity", "same.md")
    assert deleted["status"] == "deleted"
    assert rt.ingestion.list_documents("coding")
    assert rt.ingestion.list_documents("cybersecurity") == []
    assert rt.retriever.retrieve("SHAREDWORD", "coding").has_results
    assert not rt.retriever.retrieve("SECONDTOKEN", "cybersecurity").has_results


# ------------------------------------------------------------- upload validation / atomicity
@pytest.mark.parametrize(
    "filename,data,detail_part",
    [
        ("payload.exe", b"whatever bytes", "unsupported file type"),
        ("empty.md", b"", "file is empty"),
        ("corrupt.json", b"{not valid json", "invalid JSON"),
        ("allbad.jsonl", b"nope\n{also nope\n", "no valid JSON records"),
        ("no_rows.csv", b"\n , , \n\n", "no rows"),
        ("binary.txt", b"abc\x00def", "looks binary"),
        ("blank.md", b"   \n\t\n  ", "no extractable text"),
        ("fake.pdf", b"this is not a pdf", "not a valid PDF"),
    ],
)
def test_invalid_uploads_leave_no_file_rows_or_vectors(runtime, filename, data, detail_part):
    rt = runtime()
    result = rt.ingestion.ingest_upload("coding", filename, data)
    assert result["status"] == "error"
    assert detail_part in result["detail"]
    assert _domain_files(rt, "coding") == []
    assert _raw_counts(rt) == {"documents": 0, "chunks": 0, "fts": 0, "versions": 0}
    assert rt.vectors.count_ids("coding") == 0


def test_oversized_upload_is_rejected_without_side_effects(runtime):
    rt = runtime()
    too_big = b"a" * (rt.ingestion.max_bytes + 1)
    result = rt.ingestion.ingest_upload("coding", "big.txt", too_big)
    assert result["status"] == "error" and "size limit" in result["detail"]
    assert _domain_files(rt, "coding") == []
    assert _raw_counts(rt)["documents"] == 0


def test_upload_path_traversal_is_contained(runtime):
    rt = runtime()
    result = rt.ingestion.ingest_upload("coding", "../../escape.md", b"# Escape\n\nSafe content here.\n")
    assert result["status"] == "indexed"
    assert result["source"] == "escape.md"
    root = Path(rt.settings.documents_root)
    stored = root / "coding" / "documents" / "escape.md"
    assert stored.is_file()
    assert stored.resolve().is_relative_to((root / "coding" / "documents").resolve())
    assert not (root / "escape.md").exists() and not (root.parent / "escape.md").exists()

    bad = rt.ingestion.ingest_upload("coding", ".hidden.md", b"# Hidden\n\nnope\n")
    assert bad["status"] == "error" and "invalid filename" in bad["detail"]


def test_embedder_failure_removes_upload_and_leaves_no_rows(runtime, monkeypatch):
    rt = runtime()

    def explode(texts):
        raise RuntimeError("embedding backend down")

    monkeypatch.setattr(rt.embedder, "encode", explode)
    result = rt.ingestion.ingest_upload("coding", "note.md", b"# Note\n\nImportant content.\n")
    assert result["status"] == "error"
    assert "embedding failed" in result["detail"] and "RuntimeError" in result["detail"]
    assert _domain_files(rt, "coding") == []
    assert _raw_counts(rt) == {"documents": 0, "chunks": 0, "fts": 0, "versions": 0}
    assert rt.vectors.count_ids("coding") == 0


def test_embedding_count_mismatch_leaves_no_trace(runtime, monkeypatch):
    rt = runtime()
    data = b"# One\n\nFirst section content.\n\n# Two\n\nSecond section content.\n"
    monkeypatch.setattr(rt.embedder, "encode", lambda texts: [[0.0] * 384])
    result = rt.ingestion.ingest_upload("coding", "two.md", data)
    assert result["status"] == "error"
    assert "embedding count mismatch" in result["detail"]
    assert _domain_files(rt, "coding") == []
    assert _raw_counts(rt)["documents"] == 0


def test_vector_upsert_failure_removes_upload_and_rows(runtime, monkeypatch):
    rt = runtime()

    def fail_upsert(*args, **kwargs):
        raise VectorStoreError("qdrant is down")

    monkeypatch.setattr(rt.vectors, "upsert", fail_upsert)
    result = rt.ingestion.ingest_upload("coding", "note.md", b"# Note\n\nImportant content.\n")
    assert result["status"] == "error"
    assert "vector store failed" in result["detail"] and "qdrant is down" in result["detail"]
    assert _domain_files(rt, "coding") == []
    assert _raw_counts(rt)["documents"] == 0
    assert rt.vectors.count_ids("coding") == 0


def test_metadata_failure_rolls_back_new_vectors_and_upload_file(runtime, monkeypatch):
    rt = runtime()
    good = rt.ingestion.ingest_upload(
        "coding", "good.md", b"# Good\n\nThe good document stays searchable.\n"
    )
    assert good["status"] == "indexed"
    before_vectors = rt.vectors.count_ids("coding")
    before_counts = _raw_counts(rt)

    def fail_metadata(*args, **kwargs):
        raise RuntimeError("disk full")

    monkeypatch.setattr(rt.metadata, "add_document_with_chunks", fail_metadata)
    bad = rt.ingestion.ingest_upload(
        "coding", "bad.md", b"# Bad\n\nThis upload must not survive anywhere.\n"
    )
    assert bad["status"] == "error"
    assert "metadata store failed" in bad["detail"] and "disk full" in bad["detail"]

    monkeypatch.undo()
    assert _domain_files(rt, "coding") == ["good.md"]
    assert _raw_counts(rt) == before_counts
    # The new vector was deleted again; only the pre-existing document's vector remains.
    assert rt.vectors.count_ids("coding") == before_vectors
    assert rt.retriever.retrieve("good document searchable", "coding").citations[0].source == "good.md"
    hits = rt.retriever.retrieve("upload survive anywhere", "coding")
    assert all(h["source"] == "good.md" for h in hits.chunks)


# ------------------------------------------------------------- duplicates / replace / versions
def test_duplicate_upload_is_reported_without_reindexing(runtime):
    rt = runtime()
    data = b"# Doc\n\nDuplicate detection content.\n"
    first = rt.ingestion.ingest_upload("coding", "a.md", data)
    assert first["status"] == "indexed" and first["version"] == 1
    counts = _raw_counts(rt)
    vec = rt.vectors.count_ids("coding")
    dup = rt.ingestion.ingest_upload("coding", "renamed_copy.md", data)
    assert dup["status"] == "duplicate"
    assert dup["source"] == "a.md" and dup["version"] == 1
    assert "identical content already indexed" in dup["detail"]
    assert _raw_counts(rt) == counts
    assert rt.vectors.count_ids("coding") == vec
    assert _domain_files(rt, "coding") == ["a.md"]


def test_same_name_different_content_gets_unique_filename(runtime):
    rt = runtime()
    a = rt.ingestion.ingest_upload("coding", "notes.md", b"# Notes\n\nFirst version of notes.\n")
    b = rt.ingestion.ingest_upload("coding", "notes.md", b"# Notes\n\nSecond different notes.\n")
    assert a["status"] == b["status"] == "indexed"
    assert a["source"] == "notes.md"
    assert b["source"] != "notes.md"
    assert b["source"].startswith("notes_") and b["source"].endswith(".md")
    assert "replaced" in b and b["replaced"] is False
    files = _domain_files(rt, "coding")
    assert len(files) == 2 and "notes.md" in files and b["source"] in files
    assert {d["source"] for d in rt.ingestion.list_documents("coding")} == {"notes.md", b["source"]}


def test_ingest_file_replaces_changed_content_and_keeps_version_history(runtime, tmp_path):
    rt = runtime()
    src = tmp_path / "source" / "policy.md"
    src.parent.mkdir()
    src.write_text("# Policy\n\nOld rotation interval is OLDTOKEN ninety days.\n", encoding="utf-8")
    first = rt.ingestion.ingest_file("coding", src, source="policy.md")
    assert first["status"] == "indexed" and first["version"] == 1 and first["replaced"] is False
    old_vec_count = rt.vectors.count_ids("coding")
    assert old_vec_count == first["chunks"]

    # Unchanged content without force -> duplicate; with force -> reindexed.
    same = rt.ingestion.ingest_file("coding", src, source="policy.md")
    assert same["status"] == "duplicate" and "unchanged" in same["detail"]
    forced = rt.ingestion.ingest_file("coding", src, source="policy.md", force=True)
    assert forced["status"] == "indexed" and forced["version"] == 2 and forced["replaced"] is True
    assert rt.vectors.count_ids("coding") == forced["chunks"]

    # Changed content replaces the document and bumps the version.
    src.write_text("# Policy\n\nNew rotation interval is NEWTOKEN thirty days.\n", encoding="utf-8")
    second = rt.ingestion.ingest_file("coding", src, source="policy.md")
    assert second["status"] == "indexed"
    assert second["version"] == 3 and second["replaced"] is True
    assert rt.vectors.count_ids("coding") == second["chunks"]
    assert rt.retriever.retrieve("OLDTOKEN", "coding").has_results is False
    res = rt.retriever.retrieve("NEWTOKEN rotation interval", "coding")
    assert res.has_results and res.citations[0].source == "policy.md" and res.citations[0].version == 3
    # FTS rows for the replaced content are gone.
    assert rt.metadata.fts_search("OLDTOKEN", "coding") == []
    assert len(rt.metadata.fts_search("NEWTOKEN", "coding")) == 1
    docs = rt.ingestion.list_documents("coding")
    assert len(docs) == 1 and docs[0]["version"] == 3
    versions = rt.metadata.get_document_versions("coding", "policy.md")
    assert [v["version"] for v in versions] == [3, 2, 1]
    assert all(v["sha256"] for v in versions)


def test_ingest_file_duplicate_content_under_other_source_and_errors(runtime, tmp_path):
    rt = runtime()
    src = tmp_path / "one.md"
    src.write_text("# One\n\nUnique content ABC.\n", encoding="utf-8")
    assert rt.ingestion.ingest_file("coding", src, source="one.md")["status"] == "indexed"
    other = tmp_path / "two.md"
    other.write_text("# One\n\nUnique content ABC.\n", encoding="utf-8")
    dup = rt.ingestion.ingest_file("coding", other, source="two.md")
    assert dup["status"] == "duplicate" and dup["source"] == "one.md"
    assert rt.ingestion.list_documents("coding")[0]["source"] == "one.md"

    assert rt.ingestion.ingest_file("coding", tmp_path / "missing.md")["status"] == "error"
    empty = tmp_path / "empty.md"
    empty.write_bytes(b"")
    res = rt.ingestion.ingest_file("coding", empty)
    assert res["status"] == "error" and "empty" in res["detail"]
    bad_ext = tmp_path / "x.exe"
    bad_ext.write_bytes(b"abc")
    res = rt.ingestion.ingest_file("coding", bad_ext)
    assert res["status"] == "error" and "unsupported" in res["detail"]
    big = tmp_path / "big.txt"
    big.write_bytes(b"x" * (rt.ingestion.max_bytes + 1))
    res = rt.ingestion.ingest_file("coding", big)
    assert res["status"] == "error" and "size limit" in res["detail"]


# ------------------------------------------------------------- delete + orphan cleanup
def test_delete_document_removes_metadata_fts_vectors_and_file(runtime):
    rt = runtime()
    up = rt.ingestion.ingest_upload(
        "coding", "temp.md", b"# Temp\n\nDeletable content DELETEME here.\n"
    )
    assert up["status"] == "indexed"
    assert rt.vectors.count_ids("coding") == up["chunks"] >= 1
    assert len(rt.metadata.fts_search("DELETEME", "coding")) >= 1

    res = rt.ingestion.delete_document("coding", "temp.md")
    assert res["status"] == "deleted"
    assert res["chunks_removed"] == up["chunks"]
    assert res["vectors_removed"] == up["chunks"]
    assert res["file_removed"] is True
    assert "warnings" not in res
    assert rt.ingestion.list_documents("coding") == []
    assert _raw_counts(rt) == {"documents": 0, "chunks": 0, "fts": 0, "versions": 1}
    assert rt.vectors.count_ids("coding") == 0
    assert rt.metadata.fts_search("DELETEME", "coding") == []
    assert _domain_files(rt, "coding") == []

    again = rt.ingestion.delete_document("coding", "temp.md")
    assert again["status"] == "not_found"

    # remove_file=False keeps the stored file but still removes index rows.
    up2 = rt.ingestion.ingest_upload("coding", "keep.md", b"# Keep\n\nKeep the file on disk.\n")
    assert up2["status"] == "indexed"
    res2 = rt.ingestion.delete_document("coding", "keep.md", remove_file=False)
    assert res2["status"] == "deleted" and res2["file_removed"] is False
    assert _domain_files(rt, "coding") == ["keep.md"]
    assert rt.ingestion.list_documents("coding") == []


def test_delete_vector_failure_still_deletes_metadata_and_warns(runtime, monkeypatch):
    rt = runtime()
    up = rt.ingestion.ingest_upload("coding", "x.md", b"# X\n\nContent for deletion.\n")
    assert up["status"] == "indexed"

    def fail_delete(*args, **kwargs):
        raise VectorStoreError("delete failed")

    monkeypatch.setattr(rt.vectors, "delete_points", fail_delete)
    res = rt.ingestion.delete_document("coding", "x.md")
    assert res["status"] == "deleted"
    assert res["vectors_removed"] == 0 and res["file_removed"] is True
    assert "vector deletion failed; run knowledge cleanup to remove orphans" in res["warnings"]
    assert rt.ingestion.list_documents("coding") == []
    monkeypatch.undo()
    # The leftover vectors are reported and removed by orphan cleanup.
    cleanup = rt.ingestion.orphan_cleanup(domain="coding", tenant="default")
    assert cleanup["status"] == "done"
    assert cleanup["domains"]["coding"]["vectors_removed"] == up["chunks"]
    assert cleanup["total_vectors_removed"] == up["chunks"]
    assert rt.vectors.count_ids("coding") == 0


def test_orphan_cleanup_removes_stray_vectors_and_metadata_orphans(runtime):
    rt = runtime()
    up = rt.ingestion.ingest_upload("coding", "real.md", b"# Real\n\nReal document body.\n")
    assert up["status"] == "indexed"

    # 1. A vector in Qdrant with no matching chunk row.
    vec = rt.embedder.encode_one("stray orphan vector content")
    rt.vectors.upsert("coding", [{
        "id": str(uuid.uuid4()), "vector": vec,
        "payload": {"content": "stray", "source": "ghost.md", "chunk_index": 0},
    }])

    # 2. A document row with no chunks.
    rt.metadata.add_document("coding", "empty_doc.md", "0" * 64, {"x": 1})

    # 3. A chunk whose document does not exist (FK disabled just for this insert)
    #    plus its FTS row and a standalone FTS row.
    conn = rt.metadata.conn
    conn.execute("PRAGMA foreign_keys=OFF")
    try:
        cur = conn.execute(
            "INSERT INTO chunks(doc_id, domain, tenant_id, source, chunk_index, content, "
            "vector_id, added_at) VALUES(?,?,?,?,?,?,?,?)",
            (999999, "coding", "default", "orphan.md", 0, "orphanchunktext", "missing-vec", 0.0),
        )
        conn.execute(
            "INSERT INTO chunks_fts(rowid, content) VALUES(?,?)", (int(cur.lastrowid), "orphanchunktext")
        )
        conn.execute("INSERT INTO chunks_fts(rowid, content) VALUES(?,?)", (888888, "standaloneftstext"))
        conn.commit()
    finally:
        conn.execute("PRAGMA foreign_keys=ON")
    assert conn.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0] >= 3

    report = rt.ingestion.orphan_cleanup(domain="coding", tenant="default")
    assert report["status"] == "done"
    entry = report["domains"]["coding"]  # single tenant => unscoped key
    assert entry["tenant"] == "default" and entry["domain"] == "coding"
    assert entry["vectors_removed"] == 1
    assert entry["error"] is None
    assert report["total_vectors_removed"] == 1
    meta = report["metadata"]
    assert meta["documents_without_chunks_removed"] >= 1
    assert meta["chunks_without_document_removed"] >= 1

    # No orphan rows remain in any table, and the real document is untouched.
    assert conn.execute(
        "SELECT COUNT(*) FROM chunks WHERE doc_id NOT IN (SELECT id FROM documents)"
    ).fetchone()[0] == 0
    assert conn.execute(
        "SELECT COUNT(*) FROM chunks_fts WHERE rowid NOT IN (SELECT id FROM chunks)"
    ).fetchone()[0] == 0
    assert conn.execute(
        "SELECT COUNT(*) FROM documents WHERE id NOT IN (SELECT DISTINCT doc_id FROM chunks)"
    ).fetchone()[0] == 0
    assert rt.vectors.count_ids("coding") == up["chunks"]
    docs = rt.ingestion.list_documents("coding")
    assert [d["source"] for d in docs] == ["real.md"]
    assert rt.retriever.retrieve("real document body", "coding").has_results


# ------------------------------------------------------------- reindex
def test_reindex_empty_or_missing_directory(runtime):
    rt = runtime()
    report = rt.ingestion.reindex_domain("coding")
    assert report["status"] == "empty" and report["scanned"] == 0 and report["indexed"] == 0
    with pytest.raises(ValueError):
        rt.ingestion.reindex_domain("not-a-domain")


def test_reindex_indexes_directory_skips_hidden_and_prunes_missing(runtime):
    rt = runtime()
    directory = rt.ingestion.domain_dir("coding")
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "a.md").write_text("# A\n\nAlpha unique ALPHATOKEN body.\n", encoding="utf-8")
    (directory / "b.md").write_text("# B\n\nBeta unique BETATOKEN body.\n", encoding="utf-8")
    (directory / ".hidden.md").write_text("# Hidden\n\nHIDDEN shouldn't index.\n", encoding="utf-8")
    (directory / "__init__.py").write_text("# package init\n", encoding="utf-8")
    pycache = directory / "__pycache__"
    pycache.mkdir()
    (pycache / "junk.py").write_text("def junk():\n    return 1\n", encoding="utf-8")
    nested = directory / "nested"
    nested.mkdir()
    (nested / "c.txt").write_text("Nested file text NESTEDTOKEN.\n", encoding="utf-8")

    first = rt.ingestion.reindex_domain("coding")
    assert first["status"] == "done"
    assert first["indexed"] == 3 and first["scanned"] == 3 and first["removed"] == 0
    assert first["errors"] == [] and first["duplicates"] == 0
    assert first["reindexed_embedding"] is False
    docs = {d["source"] for d in rt.ingestion.list_documents("coding")}
    assert docs == {"a.md", "b.md", "nested/c.txt"}
    sig = rt.metadata.get_embedding_signature("coding")
    assert sig == rt.embedder.signature and "hashing" in sig

    # Second run without changes: everything is a duplicate, nothing re-embedded.
    vec_before = rt.vectors.count_ids("coding")
    second = rt.ingestion.reindex_domain("coding")
    assert second["indexed"] == 0 and second["duplicates"] == 3 and second["removed"] == 0
    assert rt.vectors.count_ids("coding") == vec_before

    # Remove a source file: reindex prunes its document, chunks, FTS rows, vectors.
    (directory / "b.md").unlink()
    b_vec = rt.metadata.find_by_source("coding", "b.md")["id"]
    third = rt.ingestion.reindex_domain("coding")
    assert third["removed"] == 1 and third["indexed"] == 0 and third["duplicates"] == 2
    docs = {d["source"] for d in rt.ingestion.list_documents("coding")}
    assert docs == {"a.md", "nested/c.txt"}
    assert rt.metadata.find_by_source("coding", "b.md") is None
    assert rt.metadata.fts_search("BETATOKEN", "coding") == []
    assert rt.retriever.retrieve("ALPHATOKEN", "coding").has_results

    # Remove everything: docs go away and the embedder signature is cleared.
    for p in (directory / "a.md", nested / "c.txt"):
        p.unlink()
    fourth = rt.ingestion.reindex_domain("coding")
    assert fourth["removed"] == 2 and fourth["indexed"] == 0
    assert rt.ingestion.list_documents("coding") == []
    assert rt.metadata.get_embedding_signature("coding") is None
    assert rt.vectors.count_ids("coding") == 0
    assert _raw_counts(rt)["fts"] == 0


def _switch_embedder(rt):
    alt = HashingEmbedder(rt.settings.embed_dim)
    alt.kind = "alternate-test-embedder"
    rt.embedder._active = alt
    return alt


def test_reindex_rebuilds_vectors_when_embedder_signature_changes(runtime, monkeypatch):
    rt = runtime()
    up = rt.ingestion.ingest_upload(
        "coding", "doc.md", b"# Doc\n\nRotate keys every 90 days ROTATETOKEN.\n"
    )
    assert up["status"] == "indexed"
    old_sig = rt.metadata.get_embedding_signature("coding")
    assert old_sig == rt.embedder.signature

    alt = _switch_embedder(rt)
    new_sig = rt.embedder.signature
    assert new_sig != old_sig and alt.kind in new_sig

    reset_calls = []
    original_reset = rt.vectors.reset_domain

    def spy_reset(domain, tenant="default"):
        reset_calls.append((domain, tenant))
        return original_reset(domain, tenant)

    monkeypatch.setattr(rt.vectors, "reset_domain", spy_reset)
    report = rt.ingestion.reindex_domain("coding")
    assert report["status"] == "done"
    assert report["reindexed_embedding"] is True
    assert report["indexed"] == 1 and report["errors"] == []
    assert reset_calls == [("coding", "default")]
    assert rt.metadata.get_embedding_signature("coding") == new_sig
    docs = rt.ingestion.list_documents("coding")
    assert docs[0]["version"] == 2  # bumped by forced re-ingest
    assert rt.vectors.count_ids("coding") == docs[0]["chunks"]
    # The collection was recreated with the new embedder's vectors.
    res = rt.retriever.retrieve("ROTATETOKEN keys", "coding")
    assert res.status == "ok" and not res.embedding_mismatch
    assert res.chunks[0]["vector_score"] is not None


def test_reindex_signature_change_reset_failure_is_reported(runtime, monkeypatch):
    rt = runtime()
    assert rt.ingestion.ingest_upload("coding", "doc.md", b"# Doc\n\nSome content.\n")["status"] == "indexed"
    old_sig = rt.metadata.get_embedding_signature("coding")
    _switch_embedder(rt)

    def fail_reset(*args, **kwargs):
        raise VectorStoreError("cannot delete collection")

    monkeypatch.setattr(rt.vectors, "reset_domain", fail_reset)
    report = rt.ingestion.reindex_domain("coding")
    assert report["status"] == "error"
    assert "could not reset vectors" in report["errors"][0]["detail"]
    assert report["indexed"] == 0 and report["reindexed_embedding"] is False
    assert rt.metadata.get_embedding_signature("coding") == old_sig
    assert rt.ingestion.list_documents("coding")[0]["version"] == 1


def test_retrieval_refuses_to_mix_embedding_spaces_until_reindex(runtime):
    rt = runtime()
    up = rt.ingestion.ingest_upload(
        "coding", "doc.md", b"# Doc\n\nParameterized queries prevent injection.\n"
    )
    assert up["status"] == "indexed"
    _switch_embedder(rt)
    # No reindex yet: vector space differs, so vector hits are skipped.
    res = rt.retriever.retrieve("parameterized queries prevent injection", "coding")
    assert res.embedding_mismatch is True
    assert res.degraded is True
    assert any("reindex" in w for w in res.warnings)
    # Keyword search still works and is clearly marked degraded.
    assert res.has_results and res.status == "degraded"
    assert res.chunks[0]["vector_rank"] is None and res.chunks[0]["keyword_rank"] == 1
    # After reindex the mismatch is resolved.
    report = rt.ingestion.reindex_domain("coding")
    assert report["reindexed_embedding"] is True
    fixed = rt.retriever.retrieve("parameterized queries prevent injection", "coding")
    assert fixed.embedding_mismatch is False and fixed.status == "ok"


def test_recursive_chunker_is_heading_aware_and_bounds_chunks():
    chunker = RecursiveChunker(chunk_size=100, chunk_overlap=20)
    result = chunker.chunk("# A\n\n" + "word " * 80 + "\n\n# B\n\nshort", {"source": "x"})
    assert len(result.chunks) >= 3
    assert result.chunks[0].startswith("# A")
    assert result.metadata[0]["source"] == "x"
    assert result.chunk_ids[0] == "chunk_0"
    assert result.chunks[-1].startswith("# B")
    assert all(len(c) <= 100 for c in result.chunks)

