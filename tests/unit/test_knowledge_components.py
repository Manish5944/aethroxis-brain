"""
Knowledge component tests: embeddings, vector store, chunking, document parser.

All offline: no real embedding server, no model, no network. The Qdrant
VectorStore runs in local embedded mode under pytest tmp_path.
"""
from __future__ import annotations

import io
import math
import time
import uuid

import pytest

from brain.core.exceptions import EmbeddingError, VectorStoreError
from knowledge import embeddings as embeddings_mod
from knowledge.chunking import CodeChunker, RecursiveChunker
from knowledge.document_parser import DocumentParser, is_code, is_supported
from knowledge.embeddings import (
    EmbeddingService,
    HashingEmbedder,
    NeuralEmbedder,
)
from knowledge.vector_store import VectorStore

pytestmark = pytest.mark.unit


def _cosine(a, b) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


# =====================================================================
# HashingEmbedder
# =====================================================================
def test_hashing_embedder_dimension_determinism_and_similarity():
    emb = HashingEmbedder(384)
    assert emb.dim == 384 and "hashing" in emb.kind and emb.healthy() is True

    vecs = emb.encode(["rotate access keys every 90 days", "rotate keys every 90 days"])
    assert len(vecs) == 2 and all(len(v) == 384 for v in vecs)
    # Deterministic.
    assert emb.encode(["rotate access keys every 90 days"])[0] == vecs[0]
    assert emb.encode_one("rotate keys every 90 days") == vecs[1]
    # Single string is accepted and returns a list of vectors.
    single = emb.encode("hello world")
    assert isinstance(single, list) and len(single) == 1 and len(single[0]) == 384
    # Unit length (non-empty text).
    assert math.isclose(math.sqrt(sum(x * x for x in vecs[0])), 1.0, rel_tol=1e-6)

    related = emb.encode_one("rotate keys every 90 days")
    unrelated = emb.encode_one("gardening tips for tulips and roses")
    assert _cosine(vecs[0], related) > _cosine(vecs[0], unrelated)
    assert _cosine(vecs[0], unrelated) <= 0.05

    # Empty / stopword-only input produces a zero vector, never NaN.
    zero = emb.encode_one("what is the of and")
    assert zero == [0.0] * 384

    # Unicode (Hindi) is handled without errors and is distinct from English.
    hi = emb.encode_one("कुंजी हर 90 दिन में बदलें")
    assert len(hi) == 384 and any(x != 0.0 for x in hi)
    assert _cosine(hi, unrelated) < 0.2


# =====================================================================
# NeuralEmbedder (HTTP stubbed)
# =====================================================================
class _FakeResponse:
    def __init__(self, payload=None, error=None):
        self.payload = payload
        self.error = error

    def raise_for_status(self):
        if self.error is not None:
            raise RuntimeError(self.error)

    def json(self):
        if self.error is not None:
            raise RuntimeError(self.error)
        return self.payload


def test_neural_embedder_prefixes_sorting_and_parse(monkeypatch):
    calls = []

    def fake_post(url, json=None, timeout=None):
        calls.append({"url": url, "json": json, "timeout": timeout})
        if len(json["input"]) == 1:
            return _FakeResponse({"data": [{"index": 0, "embedding": [1.0, 0.0]}]})
        return _FakeResponse({"data": [
            {"index": 1, "embedding": [0.0, 1.0]},
            {"index": 0, "embedding": [1.0, 0.0]},
        ]})

    monkeypatch.setattr(embeddings_mod.requests, "post", fake_post)
    ne = NeuralEmbedder("http://embed.local/v1/", "e5-small", timeout=5.0, dim=2)
    rows = ne.encode(["hello", "query: keep-prefix"])
    assert rows == [[1.0, 0.0], [0.0, 1.0]]
    assert calls[0]["url"] == "http://embed.local/v1/embeddings"
    assert calls[0]["json"] == {"input": ["passage: hello", "query: keep-prefix"], "model": "e5-small"}
    assert calls[0]["timeout"] == 5.0
    assert ne.encode("solo") == [[1.0, 0.0]]  # auto-sorted: index 0 first
    assert calls[1]["json"]["input"] == ["passage: solo"]

    one = ne.encode_one("what is rotated?")
    assert calls[2]["json"]["input"] == ["query: what is rotated?"]
    assert one == [1.0, 0.0]
    # Already-prefixed query is not double-prefixed.
    ne.encode_one("query: already")
    assert calls[3]["json"]["input"] == ["query: already"]
    # Empty input never hits the backend.
    assert ne.encode([]) == []
    assert len(calls) == 4


def test_neural_embedder_validation_errors(monkeypatch):
    ne = NeuralEmbedder("http://embed.local/v1", "e5", dim=2)
    with pytest.raises(EmbeddingError, match="not a vector"):
        ne._validate(["not-a-list"], 1)
    with pytest.raises(EmbeddingError, match="dimension mismatch"):
        ne._validate([[1.0, 2.0, 3.0]], 1)
    with pytest.raises(EmbeddingError, match="returned 1 vectors for 2 inputs"):
        ne._validate([[1.0, 0.0]], 2)

    # Fewer rows than inputs.
    monkeypatch.setattr(embeddings_mod.requests, "post", lambda *a, **k: _FakeResponse(
        {"data": [{"index": 0, "embedding": [1.0, 0.0]}]}))
    with pytest.raises(EmbeddingError, match="returned 1 vectors for 2 inputs"):
        ne.encode(["a", "b"])

    # Wrong dimension from the server.
    monkeypatch.setattr(embeddings_mod.requests, "post", lambda *a, **k: _FakeResponse(
        {"data": [{"index": 0, "embedding": [1.0]}]}))
    with pytest.raises(EmbeddingError, match="dimension mismatch: expected 2, got 1"):
        ne.encode(["a"])

    # Malformed payload.
    monkeypatch.setattr(embeddings_mod.requests, "post", lambda *a, **k: _FakeResponse(
        {"unexpected": True}))
    with pytest.raises(EmbeddingError, match="neural embedding request failed"):
        ne.encode(["a"])

    # HTTP error status.
    monkeypatch.setattr(embeddings_mod.requests, "post", lambda *a, **k: _FakeResponse(
        error="500 Server Error"))
    with pytest.raises(EmbeddingError, match="neural embedding request failed"):
        ne.encode(["a"])
    assert ne.healthy() is False


def test_neural_embedder_health_checks_dimension(monkeypatch):
    ne = NeuralEmbedder("http://embed.local/v1", "e5", dim=2)
    monkeypatch.setattr(embeddings_mod.requests, "post", lambda *a, **k: _FakeResponse(
        {"data": [{"index": 0, "embedding": [0.1, 0.2]}]}))
    assert ne.healthy() is True
    monkeypatch.setattr(embeddings_mod.requests, "post", lambda *a, **k: _FakeResponse(
        {"data": [{"index": 0, "embedding": [0.1, 0.2, 0.3]}]}))
    assert ne.healthy() is False
    monkeypatch.setattr(embeddings_mod.requests, "post", lambda *a, **k: _FakeResponse(
        {"data": []}))
    assert ne.healthy() is False
    monkeypatch.setattr(embeddings_mod.requests, "post", lambda *a, **k: (_ for _ in ()).throw(
        ConnectionError("refused")))
    assert ne.healthy() is False


# =====================================================================
# EmbeddingService (fallback, validation, recovery)
# =====================================================================
def test_embedding_service_falls_back_to_hashing_when_neural_unavailable(make_settings, monkeypatch):
    settings = make_settings(embed_dim=8, embed_retry_seconds=3600, embed_timeout=0.1)
    svc = EmbeddingService(settings)
    monkeypatch.setattr(svc._neural, "healthy", lambda timeout=None: False)
    assert svc.neural_configured is True

    vecs = svc.encode(["alpha beta gamma"])
    assert len(vecs) == 1 and len(vecs[0]) == 8
    assert "hashing" in svc.kind and "hashing" in svc.signature
    assert svc.signature.endswith("|dim=8")
    assert svc.encode([]) == []
    assert len(svc.encode("single text")) == 1
    assert len(svc.encode_one("single text")) == 8

    health = svc.health()
    assert "hashing" in health["active"]
    assert health["neural_available"] is False
    assert health["fallback"] is True
    assert health["dim"] == 8 and health["dimension_valid"] is True
    assert health["last_error"] is None


def test_embedding_service_uses_neural_falls_back_and_recovers(make_settings, monkeypatch):
    settings = make_settings(embed_dim=8, embed_retry_seconds=3600, embed_timeout=0.1)
    svc = EmbeddingService(settings)
    state = {"healthy": True, "fail": False}

    def healthy(timeout=None):
        return state["healthy"]

    def neural_encode(texts):
        if state["fail"]:
            raise EmbeddingError("neural backend returned 500")
        return [[0.5] * 8 for _ in texts]

    monkeypatch.setattr(svc._neural, "healthy", healthy)
    monkeypatch.setattr(svc._neural, "encode", neural_encode)

    first = svc.encode(["one two"])
    assert first == [[0.5] * 8]
    assert svc.signature.startswith("neural (llama.cpp embeddings)|dim=8")
    h1 = svc.health()
    assert h1["fallback"] is False and h1["neural_available"] is True
    assert h1["active"].startswith("neural")

    # Mid-flight neural failure -> transparent lexical fallback for this call.
    state["fail"] = True
    out = svc.encode(["three four"])
    assert len(out) == 1 and len(out[0]) == 8 and out[0] != [0.5] * 8
    assert "hashing" in svc.signature
    assert "neural backend returned 500" in svc._last_error
    h2 = svc.health()
    assert h2["fallback"] is True and "hashing" in h2["active"]
    assert "neural backend returned 500" in h2["last_error"]

    # The health probe saw the neural server healthy, so the next call re-probes
    # and switches back once encoding works again.
    state["fail"] = False
    recovered = svc.encode(["five six"])
    assert recovered == [[0.5] * 8]
    assert svc.signature.startswith("neural (llama.cpp embeddings)")
    assert svc._last_error is None
    assert svc.health()["fallback"] is False


def test_embedding_service_rejects_wrong_dimension_and_falls_back(make_settings, monkeypatch):
    settings = make_settings(embed_dim=8, embed_retry_seconds=3600)
    svc = EmbeddingService(settings)
    monkeypatch.setattr(svc._neural, "healthy", lambda timeout=None: True)
    monkeypatch.setattr(svc._neural, "encode", lambda texts: [[0.1] * 3 for _ in texts])
    out = svc.encode(["hello"])
    assert len(out) == 1 and len(out[0]) == 8
    assert "dimension" in svc._last_error
    assert "hashing" in svc.signature
    # The neural backend directly validates too.
    with pytest.raises(EmbeddingError, match="dimension mismatch"):
        svc._neural._validate([[0.1] * 3], 1)


def test_embedding_service_hashing_failure_propagates_and_health_error(make_settings, monkeypatch):
    settings = make_settings(embed_dim=8, embed_retry_seconds=3600)
    svc = EmbeddingService(settings)
    monkeypatch.setattr(svc._neural, "healthy", lambda timeout=None: False)
    svc._active = svc._hashing
    svc._next_probe = time.time() + 3600

    def broken(texts):
        raise EmbeddingError("hashing exploded")

    monkeypatch.setattr(svc._hashing, "encode", broken)
    with pytest.raises(EmbeddingError, match="hashing exploded"):
        svc.encode(["hello"])

    monkeypatch.setattr(svc, "_pick", lambda: (_ for _ in ()).throw(RuntimeError("cannot pick")))
    health = svc.health()
    assert health["active"] == "unavailable"
    assert health["neural_available"] is False
    assert health["dimension_valid"] is False and health["fallback"] is False
    assert "RuntimeError: cannot pick" in health["last_error"]


# =====================================================================
# VectorStore (embedded Qdrant)
# =====================================================================
def _point(vec, content, source, **payload):
    return {
        "id": str(uuid.uuid4()),
        "vector": vec,
        "payload": {"content": content, "source": source, "chunk_index": 0, "version": 1, **payload},
    }


def test_vector_store_collection_names_and_parse():
    assert VectorStore.collection_for("coding") == "aethroxis_coding"
    assert VectorStore.collection_for("code_editing", "default") == "aethroxis_code_editing"
    assert VectorStore.collection_for("cybersecurity", "acme") == "aethroxis_acme__cybersecurity"
    assert VectorStore.parse_collection("aethroxis_coding") == ("default", "coding")
    assert VectorStore.parse_collection("aethroxis_acme__code_editing") == ("acme", "code_editing")
    assert VectorStore.parse_collection("aethroxis_acme__cybersecurity") == ("acme", "cybersecurity")
    for bad in ("bad tenant", "../x", "a/b", "x" * 41, "a b", "tenant!"):
        with pytest.raises(ValueError):
            VectorStore.collection_for("coding", bad)
    assert VectorStore.collection_for("coding", "") == "aethroxis_coding"  # empty -> default


def test_vector_store_crud_tenant_filters_deletes_and_health(tmp_path):
    store = VectorStore(str(tmp_path / "vec"), dim=4)
    try:
        assert store.health()["ok"] is True and store.health()["collections"] == []
        store.ensure_collection("coding")
        assert store.collection_dim("coding") == 4

        # Dimension validation on write.
        with pytest.raises(VectorStoreError, match="vector dimension mismatch"):
            store.upsert("coding", [{"id": str(uuid.uuid4()), "vector": [0.1, 0.2]}])
        with pytest.raises(VectorStoreError, match="vector dimension mismatch"):
            store.upsert("coding", [{"id": str(uuid.uuid4()), "vector": "nope"}])
        # Empty upsert is a no-op and does not create a collection.
        store.upsert("code_editing", [])
        assert store.count_ids("code_editing") == 0
        assert "aethroxis_code_editing" not in store.health()["collections"]
        with pytest.raises(ValueError):
            store.upsert("coding", [_point([1, 0, 0, 0], "x", "x.md")], tenant="bad tenant")

        p_default = _point([1, 0, 0, 0], "default alpha content", "alpha.md", tenant_id="spoofed")
        p_default2 = _point([0, 1, 0, 0], "default beta content", "beta.md")
        p_acme = _point([1, 0, 0, 0], "acme alpha content", "alpha.md")
        p_cyber = _point([1, 0, 0, 0], "cyber content", "sec.md")
        store.upsert("coding", [p_default, p_default2], tenant="default")
        store.upsert("coding", [p_acme], tenant="acme")
        store.upsert("cybersecurity", [p_cyber], tenant="default")

        # Counts / ids are per collection.
        assert store.count_ids("coding") == 2
        assert store.count_ids("coding", tenant="acme") == 1
        assert store.count_ids("cybersecurity") == 1
        assert store.count_ids("code_editing") == 0
        assert store.list_ids("coding") == {p_default["id"], p_default2["id"]}
        assert store.list_ids("coding", tenant="acme") == {p_acme["id"]}
        assert store.list_ids("code_editing") == set()

        # Search applies mandatory tenant + domain filters and rewrites payload.
        # (Qdrant local returns up to `limit` points even at score 0, so the
        # Retriever applies the min-score threshold on top of this.)
        hits = store.search("coding", [1, 0, 0, 0], limit=10, tenant="default")
        assert {h["id"] for h in hits} == {p_default["id"], p_default2["id"]}
        assert hits[0]["id"] == p_default["id"]
        assert hits[0]["score"] == pytest.approx(1.0) and hits[1]["score"] == pytest.approx(0.0)
        assert all(h["payload"]["tenant_id"] == "default" for h in hits)
        assert all(h["payload"]["domain"] == "coding" for h in hits)
        acme_hits = store.search("coding", [1, 0, 0, 0], limit=10, tenant="acme")
        assert [h["id"] for h in acme_hits] == [p_acme["id"]]
        assert acme_hits[0]["payload"]["tenant_id"] == "acme"
        assert store.search("coding", [1, 0, 0, 0], tenant="other") == []
        assert store.search("code_editing", [1, 0, 0, 0], tenant="default") == []
        # Query vector validation.
        with pytest.raises(VectorStoreError, match="query vector dimension mismatch"):
            store.search("coding", [1, 0], tenant="default")
        with pytest.raises(VectorStoreError, match="query vector dimension mismatch"):
            store.search("coding", "nope", tenant="default")

        # Delete specific ids.
        store.delete_points("coding", [p_default2["id"]], tenant="default")
        assert store.list_ids("coding") == {p_default["id"]}
        store.delete_points("coding", [])  # no-op
        store.delete_points("missing_domain", ["x"])  # no-op for missing collection

        # Delete by source only removes the matching tenant's points.
        p_gamma = _point([0, 0, 1, 0], "second acme", "gamma.md")
        store.upsert("coding", [p_gamma], tenant="acme")
        store.delete_by_source("coding", "alpha.md", tenant="acme")
        assert store.list_ids("coding", tenant="acme") == {p_gamma["id"]}
        assert store.count_ids("coding", tenant="acme") == 1
        assert store.list_ids("coding", tenant="default") == {p_default["id"]}
    finally:
        store.close()


def test_vector_store_tenant_isolation_delete_by_source_and_reset(tmp_path):
    store = VectorStore(str(tmp_path / "vec"), dim=4)
    try:
        p1 = _point([1, 0, 0, 0], "one", "same.md")
        p2 = _point([0, 1, 0, 0], "two", "other.md")
        p3 = _point([1, 0, 0, 0], "acme one", "same.md")
        store.upsert("coding", [p1, p2], tenant="default")
        store.upsert("coding", [p3], tenant="acme")

        store.delete_by_source("coding", "same.md", tenant="default")
        assert store.list_ids("coding", tenant="default") == {p2["id"]}
        assert store.list_ids("coding", tenant="acme") == {p3["id"]}
        store.delete_by_source("missing", "same.md", tenant="default")  # no-op

        # Reset only touches one tenant/domain collection.
        store.reset_domain("coding", tenant="default")
        assert store.count_ids("coding", tenant="default") == 0
        assert store.list_ids("coding", tenant="acme") == {p3["id"]}
        store.reset_domain("coding", tenant="default")  # idempotent no-op

        # collections_detail / counts / health report both parsed collections.
        detail = {(c["tenant"], c["domain"]) for c in store.collections_detail()}
        assert detail == {("acme", "coding")}
        assert store.counts() == {"aethroxis_acme__coding": 1}
        health = store.health()
        assert health["ok"] is True and health["dim"] == 4
        assert health["collections"] == ["aethroxis_acme__coding"]
        assert health["collection_dims"] == {"aethroxis_acme__coding": 4}
    finally:
        store.close()


def test_vector_store_dimension_mismatch_on_reopen_requires_reindex(tmp_path):
    path = str(tmp_path / "vec")
    store = VectorStore(path, dim=4)
    try:
        store.upsert("cybersecurity", [_point([1, 0, 0, 0], "sec", "s.md")], tenant="default")
    finally:
        store.close()

    # A store expecting a new dimension refuses to mix vector spaces.
    bigger = VectorStore(path, dim=8)
    try:
        assert bigger.health()["ok"] is False
        assert "dimension mismatch" in bigger.health()["error"]
        with pytest.raises(VectorStoreError, match="has dimension 4"):
            bigger.ensure_collection("cybersecurity")
        with pytest.raises(VectorStoreError, match="has dimension 4"):
            bigger.upsert("cybersecurity", [_point([1] * 8, "x", "x.md")])
        with pytest.raises(VectorStoreError, match="has dimension 4"):
            bigger.search("cybersecurity", [1] * 8)
        # Resetting the collection rebuilds it with the new dimension.
        bigger.reset_domain("cybersecurity")
        bigger.upsert("cybersecurity", [_point([1] * 8, "new", "n.md")])
        assert bigger.collection_dim("cybersecurity") == 8
        assert bigger.health()["ok"] is True
    finally:
        bigger.close()

    # The original dimension still reads its old collection when not reset.
    again = VectorStore(path, dim=4)
    try:
        assert again.collection_dim("cybersecurity") == 8  # rebuilt by `bigger`
        with pytest.raises(VectorStoreError, match="has dimension 8"):
            again.ensure_collection("cybersecurity")
    finally:
        again.close()


# =====================================================================
# Chunking
# =====================================================================
def _sample_code(n_funcs=8):
    parts = []
    for i in range(n_funcs):
        body = "\n".join(f"    value_{j} = {j} * {i} + {j}" for j in range(8))
        parts.append(f"def func_{i}():\n{body}\n    return value_0\n")
    return "\n\n".join(parts)


def test_code_chunker_splits_on_definition_boundaries():
    code = _sample_code(8)
    chunker = CodeChunker(chunk_size=420, chunk_overlap=0)
    res = chunker.chunk(code, {"source": "module.py"})
    assert len(res.chunks) >= 4
    # With zero overlap every chunk starts at a function boundary.
    assert all(c.startswith("def ") for c in res.chunks), [c[:30] for c in res.chunks]
    # Every function is present in some chunk.
    combined = "\n".join(res.chunks)
    for i in range(8):
        assert f"def func_{i}():" in combined
    # Chunk boundaries do not split a function mid-line across chunks.
    for chunk in res.chunks:
        assert chunk == chunk.strip()
        assert len(chunk) <= 520  # chunk_size + break search window (100)
    # Metadata and ids are consistent.
    assert len(res.metadata) == len(res.chunks)
    assert res.chunk_ids == [f"code_chunk_{i}" for i in range(len(res.chunks))]
    assert res.metadata[0]["is_code"] is True
    assert res.metadata[0]["source"] == "module.py"
    assert res.metadata[0]["line_start"] == 1
    assert res.metadata[0]["line_end"] >= 1
    assert [m["chunk_index"] for m in res.metadata] == list(range(len(res.chunks)))
    assert res.metadata[0]["total_chunks"] == len(res.chunks)
    lines = [m["line_start"] for m in res.metadata]
    assert lines == sorted(lines)
    assert chunker.get_chunk_info() == {
        "strategy": "code-aware", "chunk_size": 420, "chunk_overlap": 0,
    }


def test_code_chunker_with_overlap_and_small_and_single_line_content():
    code = _sample_code(6)
    chunker = CodeChunker(chunk_size=420, chunk_overlap=80)
    res = chunker.chunk(code, {"source": "m.py"})
    assert len(res.chunks) >= 3
    assert all(len(c) <= 520 for c in res.chunks)  # chunk_size + break search window
    combined = "\n".join(res.chunks)
    for i in range(6):
        assert f"def func_{i}():" in combined
    # Overlapping chunks repeat some source text, so total chunk length exceeds
    # the source length (without overlap it can only be <= source length).
    assert sum(len(c) for c in res.chunks) > len(code)

    # Content shorter than chunk_size -> one chunk.
    small = CodeChunker(chunk_size=500, chunk_overlap=50).chunk("def tiny():\n    return 1\n", {})
    assert len(small.chunks) == 1 and small.chunks[0].startswith("def tiny")
    assert CodeChunker(chunk_size=10, chunk_overlap=999).chunk_overlap == 50  # half of min size 100
    assert CodeChunker(chunk_size=10, chunk_overlap=999).chunk_size == 100  # min 100

    # Single very long line without newlines still makes progress and splits.
    long_line = "def f(): " + "x" * 600
    out = CodeChunker(chunk_size=100, chunk_overlap=20).chunk(long_line, {})
    assert len(out.chunks) >= 5
    assert all(0 < len(c) <= 100 for c in out.chunks)
    assert "".join(out.chunks).count("x") >= 600

    # Empty content -> no chunks.
    assert CodeChunker().chunk("   \n\n  ", {}).chunks == []


def test_recursive_chunker_structure():
    chunker = RecursiveChunker(chunk_size=80, chunk_overlap=10)
    content = "# Title\n\n" + "alpha " * 30 + "\n\n## Sub\n\n" + "beta " * 30
    res = chunker.chunk(content, {"source": "doc.md"})
    assert len(res.chunks) >= 3
    assert res.chunks[0].startswith("# Title")
    assert any(c.startswith("## Sub") for c in res.chunks)
    assert all(len(c) <= 80 for c in res.chunks)
    assert res.chunk_ids[0] == "chunk_0"
    assert res.metadata[-1]["total_chunks"] == len(res.chunks)
    # Headings inside fenced code blocks are not treated as section breaks.
    fenced = "```python\n# not a heading\nprint(1)\n```"
    assert len(RecursiveChunker(chunk_size=500).chunk(fenced, {}).chunks) == 1


# =====================================================================
# Document parser
# =====================================================================
def test_parser_supported_extensions():
    for ext in (".md", ".txt", ".pdf", ".json", ".jsonl", ".csv", ".py", ".js", ".ts", ".sql", ".ps1"):
        assert is_supported("file" + ext) is True
    for ext in (".exe", ".zip", ".png", ".bin", ".docx", ""):
        assert is_supported("file" + ext) is False
    assert is_code("app.py") is True and is_code("README.md") is False
    assert is_code("style.CSS") is True  # case-insensitive


def test_parser_valid_text_markdown_json_jsonl_csv():
    parser = DocumentParser()

    records, err = parser.parse_bytes_detailed("note.txt", "Hello world\nSecond line".encode("utf-8"))
    assert err is None and len(records) == 1
    assert records[0]["content"] == "Hello world\nSecond line"
    assert records[0]["metadata"]["format"] == "txt" and records[0]["metadata"]["bytes"] > 0
    assert parser.parse_bytes("missing.exe", b"abc") is None

    md = "\ufeff# My Title\n\nBody text with **bold**.\n"
    records, err = parser.parse_bytes_detailed("readme.md", md.encode("utf-8"))
    assert err is None
    rec = records[0]
    assert rec["metadata"]["title"] == "My Title"
    assert "Body text" in rec["content"] and not rec["content"].startswith("\ufeff")

    records, err = parser.parse_bytes_detailed("data.json", b'{"name": "Aethroxis", "count": 3}')
    assert err is None and '"name": "Aethroxis"' in records[0]["content"]
    assert records[0]["metadata"]["records"] == 1

    records, err = parser.parse_bytes_detailed(
        "log.jsonl", b'{"a": 1}\nnot-json\n{"b": 2}\n\n'
    )
    assert err is None
    assert records[0]["metadata"]["records"] == 2
    assert records[0]["metadata"]["invalid_lines"] == 1
    assert '"a": 1' in records[0]["content"] and '"b": 2' in records[0]["content"]

    records, err = parser.parse_bytes_detailed("table.csv", b"name,role\nAlice,admin\nBob,user\n")
    assert err is None
    assert records[0]["content"] == "name, role\nAlice, admin\nBob, user"
    assert records[0]["metadata"]["rows"] == 3

    # Hindi text decodes and is preserved.
    records, err = parser.parse_bytes_detailed("niyam.txt", "नियम: कुंजी हर 90 दिन में बदलें।".encode("utf-8"))
    assert err is None and "कुंजी हर 90 दिन में बदलें" in records[0]["content"]


@pytest.mark.parametrize(
    "filename,data,expected",
    [
        ("prog.exe", b"binary", "unsupported file type"),
        ("none.txt", b"", "file is empty"),
        ("noext", b"abc", "unsupported file type: (none)"),
        ("bad.json", b"{not valid json", "invalid JSON"),
        ("empty.jsonl", b"nope\n{also nope\n", "no valid JSON records"),
        ("empty.csv", b"  \n , \n", "no rows"),
        ("nul.txt", b"abc\x00def", "looks binary"),
        ("ctrl.txt", bytes([1, 2, 3, 4, 5, 6, 7]) * 100, "looks binary or unreadable"),
        ("blank.md", b"  \n\t \n", "no extractable text"),
        ("notpdf.pdf", b"hello", "not a valid PDF"),
    ],
)
def test_parser_rejects_invalid_inputs_explicitly(filename, data, expected):
    parser = DocumentParser()
    records, err = parser.parse_bytes_detailed(filename, data)
    assert records == []
    assert err is not None and expected in err
    assert parser.parse_bytes(filename, data) is None


def test_parser_corrupt_and_textless_pdf_errors():
    parser = DocumentParser()
    records, err = parser.parse_bytes_detailed("broken.pdf", b"%PDF-1.4\nthis is complete garbage\n")
    assert records == [] and err and ("corrupt" in err or "PDF" in err)

    pypdf = pytest.importorskip("pypdf")
    writer = pypdf.PdfWriter()
    writer.add_blank_page(width=200, height=200)
    buf = io.BytesIO()
    writer.write(buf)
    records, err = parser.parse_bytes_detailed("blank.pdf", buf.getvalue())
    assert records == []
    assert err is not None and "no extractable text" in err
