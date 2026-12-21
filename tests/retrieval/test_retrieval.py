"""
Hybrid retrieval tests: RRF fusion, reranking, and honest failure reporting.

Two layers:
* unit tests with small stub collaborators (deterministic, no I/O);
* runtime tests with the real SQLite + Qdrant store and hashing embedder.
"""
from __future__ import annotations

import pytest

from brain.core.exceptions import StorageError, VectorStoreError
from knowledge.reranking import LexicalReranker, Reranker, get_reranker
from knowledge.retrieval import Retriever

pytestmark = pytest.mark.unit


# ------------------------------------------------------------- helpers
class _StubEmbedder:
    def __init__(self, signature="stub|dim=2", vector=None, error=None):
        self.signature = signature
        self.vector = vector or [1.0, 0.0]
        self.error = error
        self.calls = []

    def encode_one(self, text):
        self.calls.append(text)
        if self.error is not None:
            raise self.error
        return list(self.vector)


class _StubVectors:
    def __init__(self, hits=None, error=None):
        self.hits = list(hits or [])
        self.error = error
        self.calls = []

    def search(self, domain, vector, limit=24, tenant="default"):
        self.calls.append({"domain": domain, "limit": limit, "tenant": tenant})
        if self.error is not None:
            raise self.error
        return list(self.hits)


class _StubMetadata:
    def __init__(self, fts=None, error=None, signature=None):
        self.fts = list(fts or [])
        self.error = error
        self.signature = signature
        self.calls = []

    def get_embedding_signature(self, domain, tenant="default"):
        return self.signature

    def fts_search(self, query, domain, limit=24, tenant="default"):
        self.calls.append({"query": query, "domain": domain, "limit": limit, "tenant": tenant})
        if self.error is not None:
            raise self.error
        return list(self.fts)


def _hit(pid, source, content, score=0.9, chunk_index=0, version=1):
    return {
        "id": pid,
        "score": score,
        "payload": {
            "content": content,
            "source": source,
            "chunk_index": chunk_index,
            "version": version,
        },
    }


def _reindexed(svc):
    """Force EmbeddingService to stay on its hashing embedder for the test."""
    import time

    svc._active = svc._hashing
    svc._next_probe = time.time() + 3600
    return svc


# ------------------------------------------------------------- reranker unit tests
def test_lexical_reranker_promotes_query_coverage_over_base_score():
    candidates = [
        {"id": "a", "source": "a.md", "content": "Gardening tips for tulips and roses.", "score": 1.0},
        {"id": "b", "source": "b.md", "content": "Rotate keys every 90 days for safety.", "score": 0.4},
    ]
    reranker = LexicalReranker(alpha=0.5)
    ranked = reranker.rerank("rotate keys every 90 days", candidates, top_k=2)
    assert [c["id"] for c in ranked] == ["b", "a"]
    top = ranked[0]
    assert top["lexical_coverage"] == 1.0
    # (1-0.5)*0.4/1.0 + 0.5*(0.7*1.0 + 0.3*1.0) = 0.2 + 0.5 = 0.7
    assert top["rerank_score"] == pytest.approx(0.7)
    assert top["score"] == top["rerank_score"]
    assert top["base_score"] == 0.4
    assert ranked[1]["lexical_coverage"] == 0.0
    assert ranked[1]["rerank_score"] == pytest.approx(0.5)
    # Original candidate dicts are not mutated by the reranker.
    assert "rerank_score" not in candidates[0] and "rerank_score" not in candidates[1]


def test_lexical_reranker_top_k_alpha_and_edge_cases():
    candidates = [
        {"id": "a", "content": "rotate keys", "score": 0.8},
        {"id": "b", "content": "unrelated", "score": 0.7},
        {"id": "c", "content": "keys rotate every day", "score": 0.6},
    ]
    rr = LexicalReranker(alpha=0.0)
    # alpha=0 -> pure normalized fusion order.
    assert [c["id"] for c in rr.rerank("rotate keys", candidates, top_k=3)] == ["a", "b", "c"]
    assert rr.rerank("rotate keys", candidates, top_k=2) == rr.rerank("rotate keys", candidates, top_k=2)[:2]
    assert len(rr.rerank("rotate keys", candidates, top_k=1)) == 1
    assert rr.rerank("rotate keys", [], top_k=5) == []

    # Alpha is clamped to [0, 1].
    assert LexicalReranker(alpha=5).alpha == 1.0
    assert LexicalReranker(alpha=-2).alpha == 0.0

    # A query made only of stopwords still ranks deterministically and does not crash.
    stop = LexicalReranker(alpha=0.5).rerank("what is the", candidates, top_k=3)
    assert [c["id"] for c in stop] == ["a", "b", "c"]
    assert all(c["lexical_coverage"] == 0.0 for c in stop)

    # All-zero base scores must not divide by zero.
    zero = [{"id": "z", "content": "rotate keys", "score": 0.0}]
    out = LexicalReranker(alpha=0.5).rerank("rotate keys", zero, top_k=1)
    assert len(out) == 1 and out[0]["rerank_score"] > 0


def test_reranker_factory():
    none = get_reranker("none")
    assert isinstance(none, Reranker) and none.name == "none"
    assert [c["id"] for c in none.rerank("q", [{"id": "1"}, {"id": "2"}], top_k=1)] == ["1"]
    assert get_reranker("off").name == "none"
    assert get_reranker("disabled").name == "none"
    lex = get_reranker("lexical", 0.4)
    assert isinstance(lex, LexicalReranker) and lex.name == "lexical" and lex.alpha == 0.4
    assert isinstance(get_reranker("something-unknown"), LexicalReranker)
    assert isinstance(get_reranker("", 0.25), LexicalReranker)


# ------------------------------------------------------------- stubbed retrieval pipeline
def test_retriever_fuses_vector_and_keyword_hits_with_rrf():
    vectors = _StubVectors(hits=[
        _hit("v1", "alpha.md", "Rotate keys every 90 days.", score=0.91, version=2),
        _hit("v2", "beta.md", "Backups run nightly.", score=0.80),
    ])
    metadata = _StubMetadata(fts=[
        {"id": "v2", "content": "Backups run nightly.", "source": "beta.md",
         "chunk_index": 0, "version": 3, "rank": 1.2},
        {"id": "k3", "content": "Keyword only chunk about keys.", "source": "gamma.md",
         "chunk_index": 2, "version": 1, "rank": 1.0},
    ])
    embedder = _StubEmbedder()
    retriever = Retriever(
        embedder, vectors, metadata, top_k=10, candidates=24,
        min_vector_score=0.15, reranker_name="none",
    )
    result = retriever.retrieve("rotate keys nightly backups", "coding", tenant="acme")

    # Tenant + domain are passed through to both backends; candidates limit applies.
    assert vectors.calls == [{"domain": "coding", "limit": 24, "tenant": "acme"}]
    assert metadata.calls == [{
        "query": "rotate keys nightly backups", "domain": "coding", "limit": 24, "tenant": "acme",
    }]
    assert embedder.calls == ["rotate keys nightly backups"]

    assert result.status == "ok" and result.degraded is False and result.embedding_mismatch is False
    assert result.has_results and result.used_retrieval
    assert result.errors == [] and result.warnings == []

    # v2 appears in both lists -> highest RRF score: 1/62 + 1/61. v1 is 1/61; k3 is 1/63.
    ids = [c["id"] for c in result.chunks]
    assert set(ids) == {"v1", "v2", "k3"}
    by_id = {c["id"]: c for c in result.chunks}
    assert by_id["v2"]["score"] == pytest.approx(1 / 62 + 1 / 61)
    assert by_id["v2"]["vector_rank"] == 2 and by_id["v2"]["keyword_rank"] == 1
    assert by_id["v1"]["vector_rank"] == 1 and by_id["v1"]["keyword_rank"] is None
    assert by_id["k3"]["vector_rank"] is None and by_id["k3"]["keyword_rank"] == 2
    assert by_id["v2"]["version"] == 3 and by_id["v1"]["version"] == 2  # metadata version wins
    assert by_id["v2"]["vector_score"] == pytest.approx(0.80)

    # Context markers are contiguous [S1]..[S3] and citations stay in ranked order.
    assert [c.source for c in result.citations] == [by_id[i]["source"] for i in ids]
    assert [c.domain for c in result.citations] == ["coding"] * 3
    assert result.citations[0].preview
    assert "[S1] (" in result.context and "[S3] (" in result.context
    assert result.summary() == {
        "performed": True, "status": "ok", "has_results": True,
        "degraded": False, "embedding_mismatch": False, "warnings": [],
    }


def test_retriever_discards_weak_vector_hits_below_threshold():
    vectors = _StubVectors(hits=[
        _hit("strong", "a.md", "relevant", score=0.5),
        _hit("weak", "b.md", "barely related", score=0.14),
    ])
    metadata = _StubMetadata()
    retriever = Retriever(_StubEmbedder(), vectors, metadata, min_vector_score=0.15,
                          reranker_name="none")
    result = retriever.retrieve("q", "coding")
    assert [c["id"] for c in result.chunks] == ["strong"]
    assert result.status == "ok"


def test_retriever_zero_query_vector_skips_vector_search():
    vectors = _StubVectors(hits=[_hit("v1", "a.md", "content", score=0.9)])
    embedder = _StubEmbedder(vector=[0.0, 0.0])
    retriever = Retriever(embedder, vectors, _StubMetadata(), reranker_name="none")
    result = retriever.retrieve("zzz", "coding")
    assert vectors.calls == []
    assert result.status == "no_results" and result.degraded is False


def test_retriever_no_results_is_not_an_error():
    retriever = Retriever(_StubEmbedder(), _StubVectors(), _StubMetadata(), reranker_name="none")
    result = retriever.retrieve("nothing matches", "coding")
    assert result.status == "no_results"
    assert result.has_results is False and result.degraded is False
    assert result.errors == [] and result.warnings == []
    assert result.context == "" and result.citations == []
    assert result.summary()["performed"] is False


def test_retriever_vector_failure_degrades_to_keyword_results():
    vectors = _StubVectors(error=VectorStoreError("qdrant lock held"))
    metadata = _StubMetadata(fts=[{
        "id": "k1", "content": "Rotate keys every 90 days.", "source": "runbook.md",
        "chunk_index": 0, "version": 1, "rank": 2.0,
    }])
    retriever = Retriever(_StubEmbedder(), vectors, metadata, reranker_name="none")
    result = retriever.retrieve("rotate keys", "cybersecurity")
    assert result.status == "degraded"
    assert result.degraded is True and result.has_results is True
    assert result.warnings == ["vector search unavailable; keyword results only"]
    assert len(result.errors) == 1 and result.errors[0].startswith("vector search: VectorStoreError")
    assert result.chunks[0]["vector_rank"] is None and result.chunks[0]["keyword_rank"] == 1
    assert result.citations[0].source == "runbook.md"
    assert result.used_retrieval is True and "Rotate keys every 90 days." in result.context
    assert result.summary()["status"] == "degraded"

    # Same failure with no keyword hits is "degraded" (not error, not clean no_results).
    metadata.fts = []
    empty = retriever.retrieve("zzz", "cybersecurity")
    assert empty.status == "degraded" and empty.has_results is False
    assert empty.errors and empty.warnings


def test_retriever_keyword_failure_degrades_to_vector_results():
    vectors = _StubVectors(hits=[_hit("v1", "runbook.md", "Rotate keys every 90 days.", score=0.9)])
    metadata = _StubMetadata(error=StorageError("fts table missing"))
    retriever = Retriever(_StubEmbedder(), vectors, metadata, reranker_name="none")
    result = retriever.retrieve("rotate keys", "cybersecurity")
    assert result.status == "degraded"
    assert result.degraded is True and result.has_results is True
    assert result.warnings == ["keyword search unavailable; vector results only"]
    assert len(result.errors) == 1 and result.errors[0].startswith("keyword search: StorageError")
    assert result.chunks[0]["vector_rank"] == 1 and result.chunks[0]["keyword_rank"] is None
    assert result.citations[0].source == "runbook.md"

    metadata2 = _StubMetadata(error=StorageError("fts table missing"))
    empty = Retriever(_StubEmbedder(), _StubVectors(), metadata2, reranker_name="none").retrieve(
        "zzz", "cybersecurity"
    )
    assert empty.status == "degraded" and empty.has_results is False


def test_retriever_both_backends_failing_is_error_never_no_results():
    vectors = _StubVectors(error=VectorStoreError("vector backend down"))
    metadata = _StubMetadata(error=StorageError("keyword backend down"))
    retriever = Retriever(_StubEmbedder(), vectors, metadata, reranker_name="none")
    result = retriever.retrieve("rotate keys", "coding")
    assert result.status == "error"
    assert result.degraded is True
    assert result.has_results is False
    assert len(result.errors) == 2
    assert result.errors[0].startswith("vector search: VectorStoreError")
    assert result.errors[1].startswith("keyword search: StorageError")
    assert "vector search unavailable; keyword results only" in result.warnings
    assert "keyword search unavailable; vector results only" in result.warnings
    assert result.citations == [] and result.context == ""


def test_retriever_embedder_error_degrades_to_keyword():
    embedder = _StubEmbedder(error=RuntimeError("embedding crashed"))
    metadata = _StubMetadata(fts=[{
        "id": "k1", "content": "Keys rotate every 90 days.", "source": "a.md",
        "chunk_index": 0, "version": 1, "rank": 1.0,
    }])
    retriever = Retriever(embedder, _StubVectors(), metadata, reranker_name="none")
    result = retriever.retrieve("keys rotate", "coding")
    assert result.status == "degraded" and result.has_results
    assert result.errors[0].startswith("vector search: RuntimeError: embedding crashed")


def test_retriever_skips_vectors_on_signature_mismatch_upfront():
    vectors = _StubVectors(hits=[_hit("v1", "a.md", "content", score=0.9)])
    metadata = _StubMetadata(
        signature="neural-embedder|dim=2",
        fts=[{"id": "k1", "content": "Keyword chunk.", "source": "k.md",
              "chunk_index": 0, "version": 1, "rank": 1.0}],
    )
    embedder = _StubEmbedder(signature="hashing-2|dim=2")
    retriever = Retriever(embedder, vectors, metadata, reranker_name="none")
    result = retriever.retrieve("keyword", "coding")
    assert vectors.calls == [] and embedder.calls == []
    assert result.embedding_mismatch is True
    assert result.degraded is True and result.status == "degraded"
    assert any("reindex" in w for w in result.warnings)
    assert result.has_results and result.chunks[0]["vector_rank"] is None
    assert result.summary()["embedding_mismatch"] is True


def test_retriever_skips_vectors_when_embedder_changes_mid_request():
    class _FlakySignatureEmbedder:
        """Reports the indexed signature first, then a different one after encoding."""

        def __init__(self):
            self.signature_reads = 0

        @property
        def signature(self):
            self.signature_reads += 1
            return "hashing|dim=2" if self.signature_reads == 1 else "fallback|dim=2"

        def encode_one(self, text):
            return [1.0, 0.0]

    vectors = _StubVectors(hits=[_hit("v1", "a.md", "content", score=0.9)])
    metadata = _StubMetadata(
        signature="hashing|dim=2",
        fts=[{"id": "k1", "content": "Keyword hit.", "source": "k.md",
              "chunk_index": 0, "version": 1, "rank": 1.0}],
    )
    retriever = Retriever(_FlakySignatureEmbedder(), vectors, metadata, reranker_name="none")
    result = retriever.retrieve("keyword", "coding")
    assert vectors.calls == []
    assert result.embedding_mismatch is True and result.degraded is True
    assert any("incompatible" in w for w in result.warnings)
    assert [c["id"] for c in result.chunks] == ["k1"]


def test_retriever_applies_reranker_and_falls_back_when_it_fails():
    vectors = _StubVectors(hits=[
        _hit("base-first", "unrelated.md", "Gardening tips for tulips.", score=0.95),
        _hit("coverage-second", "relevant.md", "Rotate keys every 90 days.", score=0.70),
    ])
    metadata = _StubMetadata()
    retriever = Retriever(
        _StubEmbedder(), vectors, metadata, top_k=2,
        reranker=LexicalReranker(alpha=0.8),
    )
    result = retriever.retrieve("rotate keys every 90 days", "coding")
    assert result.status == "ok" and result.degraded is False
    assert [c["id"] for c in result.chunks] == ["coverage-second", "base-first"]
    assert result.citations[0].source == "relevant.md"
    assert result.chunks[0]["rerank_score"] > result.chunks[1]["rerank_score"]
    assert result.context.startswith("[S1] (relevant.md)")

    class _BrokenReranker:
        def rerank(self, query, candidates, top_k):
            raise RuntimeError("reranker exploded")

    retriever2 = Retriever(_StubEmbedder(), vectors, _StubMetadata(), top_k=2,
                           reranker=_BrokenReranker())
    fallback = retriever2.retrieve("rotate keys every 90 days", "coding")
    assert fallback.has_results is True
    assert fallback.degraded is True and fallback.status == "degraded"
    assert "reranker unavailable; fusion order used" in fallback.warnings
    assert [c["id"] for c in fallback.chunks] == ["base-first", "coverage-second"]


# ------------------------------------------------------------- real store + hashing embedder
def test_retrieval_real_store_ok_and_no_results(runtime):
    rt = runtime()
    _reindexed(rt.embedder)
    up = rt.ingestion.ingest_upload(
        "cybersecurity", "runbook.md", b"# Runbook\n\nRotate access keys every 90 days.\n"
    )
    assert up["status"] == "indexed"

    ok = rt.retriever.retrieve("rotate access keys 90 days", "cybersecurity")
    assert ok.status == "ok" and ok.degraded is False and ok.embedding_mismatch is False
    assert ok.has_results is True
    assert ok.citations[0].source == "runbook.md"
    assert ok.citations[0].domain == "cybersecurity"
    assert ok.citations[0].version == 1
    assert ok.chunks[0]["vector_rank"] is not None
    assert ok.chunks[0]["keyword_rank"] is not None
    assert ok.context.startswith("[S1] (runbook.md)")

    none = rt.retriever.retrieve("zebra quantum banana", "cybersecurity")
    assert none.status == "no_results" and none.has_results is False
    assert none.degraded is False and none.errors == [] and none.warnings == []

    # Querying a different domain finds nothing (isolation).
    other = rt.retriever.retrieve("rotate access keys 90 days", "coding")
    assert other.status == "no_results" and other.has_results is False


def test_retrieval_real_store_failure_paths(runtime, monkeypatch):
    rt = runtime()
    _reindexed(rt.embedder)
    rt.ingestion.ingest_upload(
        "cybersecurity", "runbook.md", b"# Runbook\n\nRotate access keys every 90 days.\n"
    )

    # Vector backend fails -> keyword hits still answer, marked degraded.
    monkeypatch.setattr(rt.vectors, "search", lambda *a, **k: (_ for _ in ()).throw(
        VectorStoreError("simulated vector outage")))
    degraded = rt.retriever.retrieve("rotate access keys", "cybersecurity")
    assert degraded.status == "degraded" and degraded.degraded is True
    assert degraded.has_results is True
    assert degraded.chunks[0]["vector_rank"] is None
    assert degraded.errors[0].startswith("vector search: VectorStoreError: simulated vector outage")
    monkeypatch.undo()

    # Keyword backend fails -> vector hits still answer, marked degraded.
    monkeypatch.setattr(rt.metadata, "fts_search", lambda *a, **k: (_ for _ in ()).throw(
        StorageError("simulated fts outage")))
    degraded2 = rt.retriever.retrieve("rotate access keys", "cybersecurity")
    assert degraded2.status == "degraded" and degraded2.degraded is True
    assert degraded2.has_results is True
    assert degraded2.chunks[0]["keyword_rank"] is None
    assert degraded2.errors[0].startswith("keyword search: StorageError: simulated fts outage")
    monkeypatch.undo()

    # Both fail -> status error, never reported as "no results".
    monkeypatch.setattr(rt.vectors, "search", lambda *a, **k: (_ for _ in ()).throw(
        VectorStoreError("vector down")))
    monkeypatch.setattr(rt.metadata, "fts_search", lambda *a, **k: (_ for _ in ()).throw(
        StorageError("fts down")))
    broken = rt.retriever.retrieve("rotate access keys", "cybersecurity")
    assert broken.status == "error" and broken.has_results is False
    assert broken.degraded is True and len(broken.errors) == 2
    assert broken.summary()["status"] == "error"
