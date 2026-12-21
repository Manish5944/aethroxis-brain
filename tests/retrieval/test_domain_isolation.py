"""
Domain isolation + hybrid retrieval tests.

No language model is involved (marker: unit). Uses the deterministic lexical
embedder + local Qdrant + SQLite FTS so results are reproducible offline.
"""
from __future__ import annotations

import pytest

pytestmark = pytest.mark.unit

CODING_DOC = """# Internal coding handbook

The Aethroxis coding codeword is COBALT-42.
Always use parameterized queries to prevent SQL injection in application code.
Python functions should have docstrings.
"""

CYBER_DOC = """# Security playbook

The Aethroxis security codeword is ONYX-77.
Cross-site scripting (XSS) is mitigated with contextual output encoding.
Rotate credentials after any suspected breach.
"""

HINDI_EDIT_DOC = """कोड समीक्षा नियम

हर pull request में टेस्ट ज़रूरी है। कोड समीक्षा के बाद ही merge करें।
"""


def _ingest(rt, domain, name, text):
    return rt.ingestion.ingest_upload(domain, name, text.encode("utf-8"))


def test_ingest_is_isolated_per_domain(runtime):
    rt = runtime()
    r1 = _ingest(rt, "coding", "coding_handbook.md", CODING_DOC)
    r2 = _ingest(rt, "cybersecurity", "security_playbook.md", CYBER_DOC)
    assert r1["status"] == "indexed" and r1["chunks"] >= 1
    assert r2["status"] == "indexed" and r2["chunks"] >= 1

    stats = rt.metadata.domain_stats()
    assert stats["coding"]["documents"] == 1
    assert stats["cybersecurity"]["documents"] == 1
    assert "code_editing" not in stats

    counts = rt.vectors.counts()
    assert counts.get("aethroxis_coding", 0) >= 1
    assert counts.get("aethroxis_cybersecurity", 0) >= 1
    assert "aethroxis_code_editing" not in counts


def test_retrieval_never_crosses_domains(runtime):
    rt = runtime()
    _ingest(rt, "coding", "coding_handbook.md", CODING_DOC)
    _ingest(rt, "cybersecurity", "security_playbook.md", CYBER_DOC)

    coding = rt.retriever.retrieve("What is the Aethroxis coding codeword COBALT-42?", "coding")
    assert coding.has_results
    assert all(c["source"] == "coding_handbook.md" for c in coding.chunks)
    assert all("ONYX" not in c["content"] for c in coding.chunks)
    assert "COBALT-42" in coding.context

    cyber = rt.retriever.retrieve("What is the Aethroxis security codeword ONYX-77?", "cybersecurity")
    assert cyber.has_results
    assert all(c["source"] == "security_playbook.md" for c in cyber.chunks)
    assert all("COBALT" not in c["content"] for c in cyber.chunks)
    assert "ONYX-77" in cyber.context

    # words that exist only in the other domain must not be retrievable here
    assert not rt.retriever.retrieve("ONYX-77", "coding").has_results
    assert not rt.retriever.retrieve("COBALT-42", "cybersecurity").has_results


def test_stopword_only_question_matches_nothing(runtime):
    rt = runtime()
    _ingest(rt, "coding", "coding_handbook.md", CODING_DOC)
    # every word here is an English stopword -> must not "match" the document
    result = rt.retriever.retrieve("What is it that is not in the of and to?", "coding")
    assert not result.has_results
    assert result.citations == []


def test_lexical_relevance_beats_irrelevant_question(runtime):
    rt = runtime()
    _ingest(rt, "coding", "coding_handbook.md", CODING_DOC)
    relevant = rt.retriever.retrieve("How do I prevent SQL injection?", "coding")
    irrelevant = rt.retriever.retrieve("What is the capital of France?", "coding")
    assert relevant.has_results
    assert not irrelevant.has_results


def test_markdown_sections_split_but_code_fences_stay_whole():
    from knowledge.chunking import RecursiveChunker

    md = (
        "# Guide\n\nIntro line.\n\n"
        "## SQL injection\n\nUse placeholders.\n\n"
        "```python\n# this is a code comment, not a heading\ncur.execute('SELECT 1')\n```\n\n"
        "## Python style\n\nKeep functions small.\n"
    )
    chunks = RecursiveChunker(chunk_size=1200, chunk_overlap=100).chunk(md, {"source": "g.md"}).chunks
    assert len(chunks) == 3
    assert chunks[1].startswith("## SQL injection") and "# this is a code comment" in chunks[1]
    assert chunks[2].startswith("## Python style")


def test_keyword_index_is_domain_filtered(runtime):
    rt = runtime()
    _ingest(rt, "coding", "coding_handbook.md", CODING_DOC)
    _ingest(rt, "cybersecurity", "security_playbook.md", CYBER_DOC)

    assert rt.metadata.fts_search("ONYX", "coding") == []
    hits = rt.metadata.fts_search("ONYX", "cybersecurity")
    assert len(hits) == 1
    assert hits[0]["source"] == "security_playbook.md"

    assert rt.metadata.fts_search("COBALT", "cybersecurity") == []
    assert len(rt.metadata.fts_search("COBALT", "coding")) == 1


def test_no_false_citations_for_unrelated_question(runtime):
    rt = runtime()
    _ingest(rt, "coding", "coding_handbook.md", CODING_DOC)
    result = rt.retriever.retrieve("quantum banana smoothie recipe", "coding")
    assert not result.has_results
    assert result.citations == []
    assert result.context == ""
    assert result.used_retrieval is False


def test_hindi_document_is_retrievable(runtime):
    rt = runtime()
    r = _ingest(rt, "code_editing", "code_review_rules.md", HINDI_EDIT_DOC)
    assert r["status"] == "indexed"

    result = rt.retriever.retrieve("कोड समीक्षा के नियम क्या हैं?", "code_editing")
    assert result.has_results
    assert result.chunks[0]["source"] == "code_review_rules.md"

    # not visible from another domain
    assert not rt.retriever.retrieve("कोड समीक्षा", "coding").has_results


def test_duplicate_detection_is_per_domain(runtime):
    rt = runtime()
    first = _ingest(rt, "coding", "handbook.md", CODING_DOC)
    again = _ingest(rt, "coding", "handbook_copy.md", CODING_DOC)
    other_domain = _ingest(rt, "cybersecurity", "handbook.md", CODING_DOC)
    assert first["status"] == "indexed"
    assert again["status"] == "duplicate"
    assert other_domain["status"] == "indexed"  # same bytes, different domain = separate store


def test_citations_carry_verified_metadata_and_markers(runtime):
    rt = runtime()
    _ingest(rt, "coding", "coding_handbook.md", CODING_DOC)
    result = rt.retriever.retrieve("How do I prevent SQL injection with parameterized queries?", "coding")
    assert result.citations
    c = result.citations[0]
    assert c.source == "coding_handbook.md"
    assert c.domain == "coding"
    assert c.preview
    assert "[S1]" in result.context and "coding_handbook.md" in result.context
    scores = [ch["score"] for ch in result.chunks]
    assert scores == sorted(scores, reverse=True)


def test_reindex_domain_scans_folder(runtime, tmp_path):
    rt = runtime()
    docs = rt.ingestion.domain_dir("cybersecurity")
    docs.mkdir(parents=True, exist_ok=True)
    (docs / "note.txt").write_text("Zero trust means never trust, always verify.", encoding="utf-8")
    result = rt.ingestion.reindex_domain("cybersecurity")
    assert result["indexed"] == 1
    assert result["duplicates"] == 0
    second = rt.ingestion.reindex_domain("cybersecurity")
    assert second["indexed"] == 0 and second["duplicates"] == 1


def test_invalid_domain_rejected_in_ingestion(runtime):
    rt = runtime()
    with pytest.raises(ValueError):
        rt.ingestion.ingest_upload("../evil", "x.txt", b"hello")
