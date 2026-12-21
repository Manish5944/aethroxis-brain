"""Unit tests for the offline evaluation framework (datasets, scoring, runner).

These tests use simulated HTTP transports only to verify the runner's client
logic; they make no claim about any real model's quality.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone

import pytest

from evaluation import runner
from evaluation.schema import CATEGORIES, EvalCase, load_cases, write_jsonl
from evaluation.scoring import (
    citation_details,
    forbidden_keyword_hits,
    format_markdown,
    keyword_group_hits,
    keyword_score,
    normalize_text,
    percentile,
    score_prediction,
    source_matches,
    summarize,
)
from models.registry.profiles import get_profile

pytestmark = pytest.mark.unit

SAFE_NAME = re.compile(r"^[A-Za-z0-9._-]+$")
DEVANAGARI = re.compile(r"[\u0900-\u097f]")


def _case(**overrides) -> EvalCase:
    raw = {
        "id": "case-1",
        "category": "coding",
        "question": "Write a function?",
        "language": "en",
    }
    raw.update(overrides)
    return EvalCase.from_dict(raw)


def _response(status_code: int = 200, payload=None, text=None):
    class _Resp:
        def __init__(self):
            self.status_code = status_code
            self._payload = payload
            self.text = text if text is not None else json.dumps(payload if payload is not None else {})

        def json(self):
            if isinstance(self._payload, Exception):
                raise self._payload
            return self._payload

    return _Resp()


HEALTHY = {
    "status": "healthy",
    "model": {"any_healthy": True},
    "embedder": {"active": "hashing", "dim": 384, "fallback": True, "neural_available": False},
    "security": {"auth_mode": "disabled-local"},
}
MODELS = {
    "default_model": "local-model",
    "default_profile": "general",
    "reasoning_mode": "auto",
    "active": "local-llama",
    "providers": [
        {"name": "local-llama", "kind": "openai_compatible", "model": "local-model", "healthy": True}
    ],
}


class FakeHTTP:
    """In-memory stand-in for ``requests`` that records every call."""

    def __init__(self, health=None, models=None, chat_handler=None, upload_handler=None):
        self.health = HEALTHY if health is None else health
        self.models = MODELS if models is None else models
        self.chat_handler = chat_handler
        self.upload_handler = upload_handler
        self.calls = []

    def get(self, url, headers=None, timeout=None):
        self.calls.append(("GET", url, {"headers": headers, "timeout": timeout}))
        if url.endswith("/api/v1/health"):
            if hasattr(self.health, "status_code"):
                return self.health
            return _response(200, self.health)
        if url.endswith("/api/v1/models"):
            if isinstance(self.models, Exception):
                raise self.models
            return self.models if hasattr(self.models, "status_code") else _response(200, self.models)
        return _response(404, {"detail": "not found"})

    def post(self, url, headers=None, json=None, data=None, files=None, timeout=None):
        self.calls.append(
            ("POST", url, {"headers": headers, "json": json, "data": data, "files": files, "timeout": timeout})
        )
        if url.endswith("/api/v1/knowledge/upload"):
            if self.upload_handler:
                return self.upload_handler(data, files)
            return _response(200, {"status": "done", "indexed": 1})
        if url.endswith("/api/v1/chat"):
            if self.chat_handler:
                return self.chat_handler(json)
            return _response(200, {
                "answer": "ANSWER: " + json["message"],
                "citations": [],
                "retrieval_performed": False,
                "reasoning": "no dataset matches were used.",
                "model": "local-model",
                "provider": "local-llama",
                "profile": json.get("profile") or "general",
                "usage": {"total_tokens": 12},
                "degraded": False,
                "warnings": [],
                "conversation_id": "conv_1",
            })
        return _response(404, {"detail": "not found"})

    def delete(self, url, headers=None, timeout=None):
        self.calls.append(("DELETE", url, {"headers": headers, "timeout": timeout}))
        return _response(200, {"status": "deleted"})

    def by_method(self, method):
        return [c for c in self.calls if c[0] == method]


# =====================================================================
# Bundled datasets
# =====================================================================
def test_bundled_datasets_load_and_cover_all_categories():
    cases = load_cases(runner.DEFAULT_DATASETS)
    assert len(cases) == 36
    assert {c.category for c in cases} == set(CATEGORIES)
    assert len({c.id for c in cases}) == len(cases)
    for case in cases:
        assert SAFE_NAME.match(case.id), case.id
        assert case.question.strip()
        for doc in case.corpus:
            assert SAFE_NAME.match(doc["source"]), (case.id, doc["source"])
        for source in case.expected_sources:
            assert source in {d["source"] for d in case.corpus}, case.id
            assert source not in case.forbidden_sources, case.id
        if case.profile:
            assert get_profile(case.profile).name == case.profile
        if case.category == "qa_hi":
            assert case.language == "hi"
            assert DEVANAGARI.search(case.question)
    # Case ids are unique across files (loader enforces it).
    only_coding = load_cases(runner.DEFAULT_DATASETS, categories=["coding"])
    assert only_coding and all(c.category == "coding" for c in only_coding)
    assert len(load_cases(runner.DEFAULT_DATASETS, categories=["retrieval", "citations"])) == 6
    retrieval_cases = [c for c in cases if c.category in ("retrieval", "citations")]
    assert all(c.corpus and c.requires_retrieval is True for c in retrieval_cases)
    assert all(c.no_citations_required is False for c in retrieval_cases)
    unanswerable = [c for c in cases if c.unanswerable]
    assert all(c.category == "hallucination" for c in unanswerable)
    assert any(c.latency_budget_ms for c in cases)
    assert any(len(c.turns) >= 3 for c in cases if c.category == "memory_recall")


def test_load_cases_rejects_bad_schema(tmp_path):
    def write(name, rows):
        write_jsonl(tmp_path / name, rows)

    bad_rows = [
        {"id": "", "category": "coding", "question": "q"},
        {"id": "x", "category": "unknown", "question": "q"},
        {"id": "x", "category": "coding", "question": "  "},
        {"id": "x", "category": "coding", "question": "q", "domain": "general"},
        {"id": "x", "category": "coding", "question": "q", "corpus": "not-a-list"},
        {"id": "x", "category": "coding", "question": "q", "corpus": [{"source": "a.md"}]},
        {"id": "x", "category": "coding", "question": "q", "corpus": [{"source": "a.md", "content": " "}]},
        {"id": "x", "category": "coding", "question": "q", "expected_keywords": ["flat"]},
        {"id": "x", "category": "coding", "question": "q", "expected_keywords": [[]]},
        {"id": "x", "category": "coding", "question": "q", "expected_keywords": [["", "ok"]]},
        {"id": "x", "category": "coding", "question": "q", "turns": "not a list"},
        {"id": "x", "category": "coding", "question": "q", "turns": [""]},
        {"id": "x", "category": "coding", "question": "q", "requires_retrieval": "yes"},
        {"id": "x", "category": "coding", "question": "q", "latency_budget_ms": 0},
        {"id": "x", "category": "coding", "question": "q", "latency_budget_ms": "fast"},
    ]
    for index, row in enumerate(bad_rows):
        write_jsonl(tmp_path / "bad.jsonl", [row])
        with pytest.raises(ValueError):
            load_cases(tmp_path)
        (tmp_path / "bad.jsonl").unlink()

    # Non-object JSON line and plain syntax error include file:line in message.
    (tmp_path / "broken.jsonl").write_text('{"id": "ok", "category": "coding", "question": "q"}\n[1,2]\n',
                                           encoding="utf-8")
    with pytest.raises(ValueError, match=r"broken\.jsonl:2"):
        load_cases(tmp_path)
    (tmp_path / "broken.jsonl").write_text('{not json}\n', encoding="utf-8")
    with pytest.raises(ValueError, match=r"broken\.jsonl:1"):
        load_cases(tmp_path)
    (tmp_path / "broken.jsonl").unlink()

    write("a.jsonl", [{"id": "dup", "category": "coding", "question": "q"}])
    write("b.jsonl", [{"id": "dup", "category": "coding", "question": "q2"}])
    with pytest.raises(ValueError, match="duplicate case id 'dup'"):
        load_cases(tmp_path)
    (tmp_path / "a.jsonl").unlink()
    (tmp_path / "b.jsonl").unlink()

    write("comments.jsonl", [])
    (tmp_path / "comments.jsonl").write_text(
        '// a comment line\n\n{"id": "c1", "category": "coding", "question": "q"}\n', encoding="utf-8"
    )
    assert [c.id for c in load_cases(tmp_path)] == ["c1"]
    with pytest.raises(ValueError, match="unknown categories"):
        load_cases(tmp_path, categories=["nope"])
    with pytest.raises(ValueError, match="dataset directory not found"):
        load_cases(tmp_path / "missing")


def test_eval_case_defaults_and_serialization(tmp_path):
    case = _case()
    assert case.language == "en" and case.domain is None
    assert case.corpus == [] and case.expected_keywords == []
    assert case.requires_retrieval is None and case.unanswerable is False
    with pytest.raises(ValueError):
        EvalCase.from_dict(["not", "a", "dict"])
    long_name = "a" * 60
    row = case.to_dict()
    assert row["id"] == "case-1" and row["question"] == "Write a function?"
    path = tmp_path / "roundtrip.jsonl"
    write_jsonl(path, [row, _case(id="case-2", question=long_name).to_dict()])
    assert load_cases(tmp_path) == [
        _case(), _case(id="case-2", question=long_name)
    ]


# =====================================================================
# Scoring primitives
# =====================================================================
def test_normalize_text_and_keyword_checks():
    assert normalize_text(None) == ""
    assert normalize_text("  Hello\u00a0 WORLD\u2014ok  ") == "hello world-ok"
    assert normalize_text("\u201cQuote\u201d") == '"quote"'
    assert keyword_group_hits("Use Prepared Statements here", [["prepared statement"], ["delete"]]) == [True, False]
    assert keyword_group_hits("anything", [["a", "b"], []]) == [True, False]
    assert keyword_score("abc def", [["ABC"], ["zzz"]]) == 0.5
    assert keyword_score("abc", []) is None
    assert forbidden_keyword_hits("Never run DROP TABLE", ["drop table", ""]) == ["drop table"]
    # Devanagari matching is case-insensitive-safe substring matching.
    assert keyword_group_hits("वर्षा जल चक्र का भाग है", [["वर्षा"], ["बारिश"]]) == [True, False]


def test_citation_matching_and_details():
    assert source_matches("handbook.md", "case-1__handbook.md")
    assert source_matches("dir\\handbook.md", "case__handbook.md")
    assert not source_matches("handbook.md", "myhandbook.md")
    assert not source_matches("", "handbook.md")
    details = citation_details(
        ["a.md", "b.md"], ["bad.md"],
        [{"source": "x__a.md"}, {"source": "bad.md"}, {"source": "case__b.md"}, {"source": "bad.md"}],
    )
    assert details["cited_sources"] == ["x__a.md", "bad.md", "case__b.md", "bad.md"]
    assert details["expected_missing"] == []
    assert details["forbidden_cited"] == ["bad.md", "bad.md"]
    assert details["unexpected_sources"] == ["bad.md", "bad.md"]
    assert details["citation_recall"] == 1.0
    assert details["citation_precision"] == 0.5

    none_expected = citation_details([], ["bad.md"], ["bad.md", {"source": None}, "plain.md"])
    assert none_expected["citation_precision"] is None and none_expected["citation_recall"] is None
    assert none_expected["forbidden_cited"] == ["bad.md"]
    assert none_expected["unexpected_sources"] == []


def test_score_prediction_passes_when_all_checks_match():
    case = _case(
        expected_keywords=[["hello"], ["world", "earth"]],
        forbidden_keywords=["bad"],
        expected_sources=["doc.md"],
        forbidden_sources=["other.md"],
        must_cite=True,
        requires_retrieval=True,
        latency_budget_ms=500,
    )
    prediction = {
        "answer": "Hello Earth and hello.",
        "citations": [{"source": "case-1__doc.md"}],
        "retrieval_performed": True,
        "latency_ms": 500.0,
        "provider": "p1",
        "model": "m1",
    }
    result = score_prediction(case, prediction)
    assert result["passed"] is True and result["reasons"] == []
    assert result["keyword_score"] == 1.0
    assert result["keyword_groups_matched"] == 2 and result["keyword_groups_total"] == 2
    assert result["citation_precision"] == 1.0 and result["citation_recall"] == 1.0
    assert result["retrieval_ok"] is True and result["retrieval_performed"] is True
    assert result["latency_ok"] is True and result["latency_ms"] == 500.0
    assert result["model"] == "m1" and result["provider"] == "p1"


def test_score_prediction_failure_reasons():
    base_case = _case(
        expected_keywords=[["alpha"], ["beta"]],
        forbidden_keywords=["secret"],
        expected_sources=["doc.md"],
        forbidden_sources=["bad.md"],
        must_cite=True,
        requires_retrieval=True,
    )

    def reasons(prediction, case=base_case):
        return score_prediction(case, prediction)["reasons"]

    ok_pred = {"answer": "alpha beta", "citations": [{"source": "doc.md"}], "retrieval_performed": True}
    assert reasons(ok_pred) == []

    assert "prediction_error" in reasons({**ok_pred, "error": "boom"})
    missing = score_prediction(base_case, {"answer": "alpha", "citations": [{"source": "doc.md"}],
                                           "retrieval_performed": True})
    assert missing["reasons"] == ["keywords_missing"]
    assert missing["keyword_groups_matched"] == 1 and missing["keyword_score"] == 0.5
    assert reasons({**ok_pred, "answer": "alpha beta secret"}) == ["forbidden_keyword"]

    no_cite = score_prediction(base_case, {"answer": "alpha beta", "citations": [], "retrieval_performed": True})
    assert no_cite["reasons"] == ["expected_sources_missing", "citation_required"]
    assert no_cite["citation_recall"] == 0.0 and no_cite["citation_precision"] == 0.0

    wrong_src = score_prediction(base_case, {
        "answer": "alpha beta",
        "citations": [{"source": "bad.md"}, {"source": "case-1__doc.md"}],
        "retrieval_performed": True,
    })
    assert wrong_src["reasons"] == ["forbidden_source_cited"]
    assert wrong_src["forbidden_sources_cited"] == ["bad.md"]
    assert wrong_src["citation_precision"] == 0.5

    no_cite_case = _case(no_citations_required=True, requires_retrieval=False)
    result = score_prediction(no_cite_case, {"answer": "x", "citations": [{"source": "a.md"}],
                                             "retrieval_performed": True})
    assert set(result["reasons"]) == {"citations_not_allowed", "retrieval_mismatch"}
    # citations imply retrieval_performed when the prediction omits the flag
    result2 = score_prediction(no_cite_case, {"answer": "x", "citations": [{"source": "a.md"}]})
    assert "citations_not_allowed" in result2["reasons"]
    # requires_retrieval=True but nothing was retrieved.
    result3 = score_prediction(base_case, {"answer": "alpha beta", "citations": [{"source": "doc.md"}],
                                           "retrieval_performed": False})
    assert result3["reasons"] == ["retrieval_mismatch"]

    marker = score_prediction(_case(), {"answer": "Made up [S1] citation", "citations": []})
    assert marker["fabricated_marker"] is True and "fabricated_citation_marker" in marker["reasons"]
    normal_marker = score_prediction(_case(), {"answer": "Made up [S1] citation",
                                               "citations": [{"source": "a.md"}]})
    assert normal_marker["fabricated_marker"] is False

    slow_case = _case(latency_budget_ms=100)
    slow = score_prediction(slow_case, {"answer": "x", "latency_ms": 150})
    assert slow["reasons"] == ["latency_budget_exceeded"] and slow["latency_ok"] is False
    unknown_latency = score_prediction(slow_case, {"answer": "x"})
    assert unknown_latency["passed"] is True and unknown_latency["latency_ok"] is None
    fast = score_prediction(slow_case, {"answer": "x", "latency_ms": 99.9})
    assert fast["passed"] is True and fast["latency_ok"] is True

    degraded = score_prediction(_case(), {"answer": "x", "degraded": True})
    assert degraded["degraded"] is True and degraded["passed"] is True


# =====================================================================
# Aggregation and rendering
# =====================================================================
def test_percentiles_nearest_rank():
    assert percentile([], 95) is None
    assert percentile([10, 20, 30, 40], 50) == 20.0
    assert percentile([10, 20, 30, 40], 95) == 40.0
    assert percentile([5, 1, 3, 2, 4], 50) == 3.0
    assert percentile([5, 1, 3, 2, 4], 100) == 5.0


def test_summarize_aggregates_categories_and_rates():
    cases = [
        _case(id="m1", category="memory_recall"),
        _case(id="m2", category="memory_recall", expected_keywords=[["blue falcon"]]),
        _case(id="h1", category="hallucination", unanswerable=True,
              expected_keywords=[["cannot find"]]),
        _case(id="h2", category="hallucination", unanswerable=False),
        _case(id="c1", category="coding", requires_retrieval=True, expected_sources=["a.md"]),
        _case(id="c2", category="coding", latency_budget_ms=10),
    ]
    predictions = [
        {"id": "m1", "answer": "yes", "latency_ms": 10, "provider": "p", "model": "m"},
        {"id": "m2", "answer": "no", "latency_ms": 30, "provider": "p", "model": "m"},
        {"id": "h1", "answer": "I cannot find that", "latency_ms": 20, "degraded": True},
        {"id": "h2", "answer": "ok", "latency_ms": 40},
        {"id": "c1", "answer": "", "citations": [], "latency_ms": 50, "error": "upstream"},
        {"id": "c2", "answer": "fast", "latency_ms": 5},
    ]
    results = [score_prediction(c, p) for c, p in zip(cases, predictions)]
    summary = summarize(results)
    assert summary["total"] == 6 and summary["passed"] == 4 and summary["failed"] == 2
    assert summary["pass_rate"] == round(4 / 6, 4)
    assert summary["degraded"] == 1 and summary["errors"] == 1
    assert summary["mean_latency_ms"] == round((10 + 30 + 20 + 40 + 50 + 5) / 6, 1)
    assert summary["p50_latency_ms"] == 20.0 and summary["p95_latency_ms"] == 50.0
    assert summary["latency_samples"] == 6
    # coding: c1 has citation metrics 0.0, c2 has None -> mean uses only c1.
    coding = summary["categories"]["coding"]
    assert coding["total"] == 2 and coding["passed"] == 1
    assert coding["mean_citation_recall"] == 0.0
    assert coding["retrieval_accuracy"] == 0.0
    # memory_recall_rate counts passing memory cases; hallucination over unanswerable only.
    assert summary["memory_recall_rate"] == 0.5
    assert summary["hallucination_safe_rate"] == 1.0
    assert set(summary["categories"]) == {"memory_recall", "hallucination", "coding"}

    empty = summarize([])
    assert empty["total"] == 0 and empty["pass_rate"] == 0.0
    assert empty["mean_latency_ms"] is None and empty["p95_latency_ms"] is None
    assert "hallucination_safe_rate" not in empty and "memory_recall_rate" not in empty


def test_format_markdown_renders_summary_failures_and_notes():
    cases = [
        _case(id="c1", category="coding", expected_sources=["doc.md"], must_cite=True),
        _case(id="c2", category="qa_en"),
    ]
    predictions = [
        {"id": "c1", "answer": "no citation here", "citations": [], "latency_ms": 12.5,
         "provider": "prov", "model": "mod", "error": "oops | pipe"},
        {"id": "c2", "answer": "fine", "latency_ms": 8.0, "provider": "prov", "model": "mod"},
    ]
    report = runner.score_run(cases, predictions, meta={
        "started_at": "2026-01-01T00:00:00+00:00",
        "health": {"status": "healthy", "embedder": {"active": "hashing", "dim": 384, "fallback": True}},
        "default_profile": "general", "reasoning_mode": "auto", "note": "test note",
        "api_base": "http://example.invalid",
    }, now_fn=lambda: datetime(2026, 1, 1, 1, 0, tzinfo=timezone.utc))
    md = format_markdown(report)
    assert "# Aethroxis Brain evaluation report" in md
    assert "Generated: 2026-01-01T01:00:00+00:00" in md
    assert "Observed provider/model: prov/mod" in md
    assert "Embedder: hashing (dim=384, fallback=True)" in md
    assert "Default profile: general" in md and "Reasoning mode: auto" in md
    assert "Note: test note" in md and "API base: http://example.invalid" in md
    assert "## Overall" in md and "## By category" in md and "## Failures" in md
    assert "| c1 | coding |" in md and "oops / pipe" in md
    assert "missing sources: doc.md" in md and "citation_required" in md
    assert "Scores are deterministic keyword/citation checks" in md
    assert "c2" not in md.split("## Failures")[1].split("## Metric notes")[0]

    all_pass = runner.score_run([_case(id="c2", category="qa_en")], [{"id": "c2", "answer": "ok"}])
    md2 = format_markdown(all_pass)
    assert "None - every case passed its configured checks." in md2
    assert "n/a" in md2  # no citation/latency metrics available
    # Fallback metadata branch when only meta.model is set.
    md3 = format_markdown({"meta": {"model": "solo-model"}, "summary": {}, "failures": []})
    assert "- Model: solo-model" in md3
    assert "Framework version: 1.0.0" in md3


# =====================================================================
# Prediction file loading and offline CLI
# =====================================================================
def test_load_predictions_formats_and_errors(tmp_path):
    jsonl = tmp_path / "preds.jsonl"
    write_jsonl(jsonl, [{"id": "a", "answer": "x"}, {"id": "b", "answer": "y"}])
    preds, meta = runner.load_predictions(jsonl)
    assert [p["id"] for p in preds] == ["a", "b"] and meta == {}

    bundle = tmp_path / "bundle.json"
    bundle.write_text(json.dumps({"meta": {"model": "m"}, "predictions": [{"id": "a"}]}), encoding="utf-8")
    preds, meta = runner.load_predictions(bundle)
    assert preds == [{"id": "a"}] and meta == {"model": "m"}

    as_list = tmp_path / "list.json"
    as_list.write_text(json.dumps([{"id": "a"}, {"id": "b"}, "ignored"]), encoding="utf-8")
    assert [p["id"] for p in runner.load_predictions(as_list)[0]] == ["a", "b"]

    single = tmp_path / "single.json"
    single.write_text(json.dumps({"id": "only", "answer": "z"}), encoding="utf-8")
    assert runner.load_predictions(single)[0] == [{"id": "only", "answer": "z"}]

    empty = tmp_path / "empty.jsonl"
    empty.write_text("  \n", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        runner.load_predictions(empty)

    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"id": "a"}\n{"answer": "no id"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="prediction needs an 'id'"):
        runner.load_predictions(bad)

    bad_json = tmp_path / "syntax.jsonl"
    bad_json.write_text('{broken\n', encoding="utf-8")
    with pytest.raises(ValueError, match="syntax.jsonl:1: invalid JSON"):
        runner.load_predictions(bad_json)

    no_id_doc = tmp_path / "noid.json"
    no_id_doc.write_text('{"hello": 1}', encoding="utf-8")
    with pytest.raises(ValueError):
        runner.load_predictions(no_id_doc)


def _write_cli_dataset(tmp_path):
    datasets = tmp_path / "datasets"
    datasets.mkdir()
    write_jsonl(datasets / "cases.jsonl", [
        {"id": "c1", "category": "qa_en", "question": "q1", "expected_keywords": [["paris"]]},
        {"id": "c2", "category": "coding", "question": "q2", "expected_keywords": [["def"]]},
    ])
    return datasets


def test_cli_offline_scoring_writes_reports_and_gates(tmp_path, capsys, monkeypatch):
    datasets = _write_cli_dataset(tmp_path)
    predictions = tmp_path / "preds.jsonl"
    write_jsonl(predictions, [
        {"id": "c1", "answer": "Paris", "latency_ms": 5, "date": "2026-01-02T00:00:00+00:00",
         "provider": "prov", "model": "mod"},
        {"id": "c2", "answer": "def f(): pass", "latency_ms": 7, "date": "2026-01-02T00:00:00+00:00",
         "provider": "prov", "model": "mod"},
    ])
    out = tmp_path / "out"
    monkeypatch.setattr(runner, "_utc_now",
                        lambda: datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc))
    code = runner.main([
        "--datasets", str(datasets), "--predictions", str(predictions), "--out", str(out),
    ])
    captured = capsys.readouterr()
    assert code == 0
    assert "overall: 2/2 passed (100.0%)" in captured.out
    assert "provider/model: prov/mod" in captured.out
    report_json = out / "eval_20260102T030405Z_report.json"
    report_md = out / "eval_20260102T030405Z_report.md"
    assert report_json.exists() and report_md.exists()
    assert not list(out.glob("*_predictions.jsonl"))  # offline mode never writes predictions
    report = json.loads(report_json.read_text(encoding="utf-8"))
    assert report["summary"]["pass_rate"] == 1.0
    assert report["meta"]["started_at"] == "2026-01-02T00:00:00+00:00"
    assert "offline mode" in report["meta"]["note"].lower()
    assert "prov/mod" in report_md.read_text(encoding="utf-8")

    # --meta merges extra context into the report.
    meta_file = tmp_path / "meta.json"
    meta_file.write_text(json.dumps({"note": "custom note", "model": "m"}), encoding="utf-8")
    code = runner.main([
        "--datasets", str(datasets), "--predictions", str(predictions),
        "--meta", str(meta_file), "--no-write",
    ])
    assert code == 0
    assert "no model was called" not in capsys.readouterr().out  # note is only in report files

    # Gate failure returns 1 when pass rate is below the threshold.
    bad_predictions = tmp_path / "bad_preds.jsonl"
    write_jsonl(bad_predictions, [{"id": "c1", "answer": "London"}, {"id": "c2", "answer": "def f(): pass"}])
    code = runner.main([
        "--datasets", str(datasets), "--predictions", str(bad_predictions),
        "--out", str(out), "--no-write", "--min-pass-rate", "1.0",
    ])
    captured = capsys.readouterr()
    assert code == 1
    assert "gate failed" in captured.err and "failed cases:" in captured.out
    assert "c1 [qa_en]: keywords_missing" in captured.out

    assert runner.main(["--datasets", str(datasets), "--predictions", str(predictions),
                        "--categories", "coding", "--no-write"]) == 0

    # Input errors return 2.
    assert runner.main(["--datasets", str(datasets), "--predictions", str(predictions),
                        "--categories", "nope"]) == 2
    assert "unknown categories" in capsys.readouterr().err
    assert runner.main(["--datasets", str(tmp_path / "missing"), "--no-write"]) == 2
    assert runner.main(["--datasets", str(datasets)]) == 2
    assert "specify either --api" in capsys.readouterr().err
    assert runner.main(["--datasets", str(datasets), "--predictions", str(tmp_path / "nope.jsonl")]) == 2
    assert runner.main(["--datasets", str(datasets), "--predictions", str(predictions),
                        "--meta", str(tmp_path / "missing-meta.json"), "--no-write"]) == 2

    # Empty dataset selection.
    empty_dir = tmp_path / "empty_ds"
    empty_dir.mkdir()
    assert runner.main(["--datasets", str(empty_dir), "--predictions", str(predictions)]) == 2
    assert "no evaluation cases selected" in capsys.readouterr().err


def test_cli_live_mode_writes_predictions_and_surfaces_errors(tmp_path, capsys, monkeypatch):
    datasets = _write_cli_dataset(tmp_path)
    monkeypatch.setattr(runner, "_utc_now",
                        lambda: datetime(2026, 5, 6, 7, 8, 9, tzinfo=timezone.utc))
    seen = {}

    def fake_live(cases, api_base="", api_key="", timeout=180.0, now_fn=None):
        seen.update(api_base=api_base, api_key=api_key, timeout=timeout, count=len(cases))
        return {
            "meta": {"framework": "aethroxis-eval", "started_at": "2026-05-06T07:08:09+00:00",
                     "observed_models": ["local-llama/local-model"]},
            "predictions": [
                {"id": "c1", "answer": "Paris", "provider": "local-llama", "model": "local-model"},
                {"id": "c2", "answer": "def f(): pass", "provider": "local-llama", "model": "local-model"},
            ],
        }

    monkeypatch.setattr(runner, "run_live", fake_live)
    out = tmp_path / "live_out"
    code = runner.main([
        "--datasets", str(datasets), "--api", "http://127.0.0.1:8000",
        "--api-key", "secret-key", "--timeout", "9", "--out", str(out),
    ])
    captured = capsys.readouterr()
    assert code == 0
    assert seen == {"api_base": "http://127.0.0.1:8000", "api_key": "secret-key",
                    "timeout": 9.0, "count": 2}
    pred_file = out / "eval_20260506T070809Z_predictions.jsonl"
    report_file = out / "eval_20260506T070809Z_report.json"
    assert pred_file.exists() and report_file.exists()
    lines = [json.loads(line) for line in pred_file.read_text(encoding="utf-8").splitlines()]
    assert [p["id"] for p in lines] == ["c1", "c2"]
    report = json.loads(report_file.read_text(encoding="utf-8"))
    assert report["summary"]["passed"] == 2
    assert report["meta"]["observed_models"] == ["local-llama/local-model"]

    def exploding_live(*args, **kwargs):
        raise RuntimeError("no healthy inference backend is available")

    monkeypatch.setattr(runner, "run_live", exploding_live)
    code = runner.main(["--datasets", str(datasets), "--api", "http://127.0.0.1:8000",
                        "--out", str(out)])
    assert code == 2
    assert "live evaluation could not start" in capsys.readouterr().err


# =====================================================================
# Live-runner client logic (simulated HTTP transport)
# =====================================================================
def test_run_live_captures_metadata_and_case_predictions():
    calls = {"n": 0}

    def chat(json_payload):
        calls["n"] += 1
        if json_payload["message"] == "failing question":
            return _response(503, {"detail": "no backend is healthy right now"})
        return _response(200, {
            "answer": "Paris [S1]",
            "citations": [{"source": "multi__doc.md", "domain": "coding", "version": 2}, {"bad": "entry"}],
            "retrieval_performed": True,
            "reasoning": "Retrieved 1 chunk.",
            "model": "local-model",
            "provider": "local-llama",
            "profile": json_payload.get("profile") or "general",
            "usage": {"total_tokens": 9, "prompt_tokens": 5, "completion_tokens": 4},
            "degraded": False,
            "warnings": ["w1"],
            "conversation_id": f"conv_{calls['n']}",
        })

    http = FakeHTTP(chat_handler=chat)
    cases = [
        _case(
            id="multi", category="citations", question="final question",
            domain="coding", profile="coding", provider="local-llama",
            turns=["first question"], corpus=[{"source": "doc.md", "content": "content"}],
        ),
        _case(id="fail", category="qa_en", question="failing question"),
    ]
    now = iter([
        datetime(2026, 3, 1, 10, 0, 0, tzinfo=timezone.utc),
        datetime(2026, 3, 1, 10, 0, 1, tzinfo=timezone.utc),
        datetime(2026, 3, 1, 10, 0, 2, tzinfo=timezone.utc),
        datetime(2026, 3, 1, 10, 0, 3, tzinfo=timezone.utc),
        datetime(2026, 3, 1, 10, 0, 4, tzinfo=timezone.utc),
        datetime(2026, 3, 1, 10, 0, 5, tzinfo=timezone.utc),
    ])
    run = runner.run_live(cases, api_base="http://api.test", api_key="k-123", timeout=12.0,
                          http=http, now_fn=lambda: next(now))
    meta = run["meta"]
    assert meta["framework"] == "aethroxis-eval"
    assert meta["health"]["status"] == "healthy"
    assert meta["health"]["embedder"] == {"active": "hashing", "dim": 384, "fallback": True,
                                           "neural_available": False}
    assert meta["health"]["security_auth_mode"] == "disabled-local"
    assert meta["default_model"] == "local-model"
    assert meta["default_profile"] == "general"
    assert meta["reasoning_mode"] == "auto"
    assert meta["providers"] == [{"name": "local-llama", "kind": "openai_compatible",
                                  "model": "local-model", "healthy": True}]
    assert meta["active_provider"] == "local-llama"
    assert meta["cases"] == 2
    assert "started_at" in meta
    assert meta["finished_at"] == "2026-03-01T10:00:02+00:00"
    assert meta["observed_models"] == ["local-llama/local-model"]

    # Every request carried the API key header.
    for method, url, kwargs in http.calls:
        assert kwargs["headers"] == {"X-API-Key": "k-123"}

    gets = [u for m, u, _ in http.calls if m == "GET"]
    assert gets == ["http://api.test/api/v1/health", "http://api.test/api/v1/models"]
    uploads = [c for c in http.by_method("POST") if c[1].endswith("/upload")]
    assert len(uploads) == 1
    assert uploads[0][2]["data"] == {"domain": "coding"}
    filename, body, mime = uploads[0][2]["files"]["file"]
    assert filename == "multi__doc.md" and mime == "text/markdown"
    assert body == b"content\n"

    chats = [c for c in http.by_method("POST") if c[1].endswith("/api/v1/chat")]
    assert len(chats) == 3
    first_payload = chats[0][2]["json"]
    assert first_payload == {"message": "first question", "domain": "coding",
                             "profile": "coding", "provider": "local-llama"}
    second_payload = chats[1][2]["json"]
    assert second_payload["message"] == "final question"
    assert second_payload["conversation_id"] == "conv_1"
    # The failing case did not send provider/profile keys it does not declare.
    assert chats[2][2]["json"] == {"message": "failing question"}

    deletes = http.by_method("DELETE")
    assert len(deletes) == 1
    assert deletes[0][1] == "http://api.test/api/v1/knowledge/documents/coding/multi__doc.md"

    good, bad = run["predictions"]
    assert good["id"] == "multi" and good["error"] is None
    assert good["answer"] == "Paris [S1]"
    assert good["citations"] == [{"source": "multi__doc.md", "domain": "coding", "version": 2}]
    assert good["retrieval_performed"] is True
    assert good["model"] == "local-model" and good["provider"] == "local-llama"
    assert good["usage"] == {"total_tokens": 9, "prompt_tokens": 5, "completion_tokens": 4}
    assert good["warnings"] == ["w1"] and good["degraded"] is False
    assert good["conversation_id"] == "conv_2"
    assert isinstance(good["latency_ms"], float) and good["latency_ms"] >= 0
    assert good["date"].startswith("2026-03-01T10:00:0")
    assert bad["error"] == "HTTP 503: no backend is healthy right now"
    assert bad["answer"] == "" and bad["citations"] == []
    assert bad["model"] is None and bad["provider"] is None
    assert isinstance(bad["latency_ms"], float)


def test_run_live_refuses_unready_backends():
    unhealthy = {**HEALTHY, "status": "unhealthy", "error": "db down"}
    with pytest.raises(RuntimeError, match="not ready for evaluation"):
        runner.run_live([_case()], api_base="http://api.test", http=FakeHTTP(health=unhealthy))
    no_model = {**HEALTHY, "model": {"any_healthy": False}}
    with pytest.raises(RuntimeError, match="no healthy inference backend"):
        runner.run_live([_case()], api_base="http://api.test", http=FakeHTTP(health=no_model))
    with pytest.raises(RuntimeError, match="health check failed"):
        runner.run_live([_case()], api_base="http://api.test",
                        http=FakeHTTP(health=_response(503, {"detail": "starting"})))
    with pytest.raises(RuntimeError, match="could not read /api/v1/models"):
        runner.run_live([_case()], api_base="http://api.test",
                        http=FakeHTTP(models=_response(500, {"detail": "boom"})))
    http = FakeHTTP(health=no_model)
    with pytest.raises(RuntimeError):
        runner.run_live([_case()], api_base="http://api.test", http=http)
    assert http.by_method("POST") == []  # never chats without a healthy backend


def test_run_live_upload_failure_cleans_up_and_never_chats():
    calls = []

    def upload_handler(data, files):
        calls.append(files["file"][0])
        if len(calls) == 1:
            return _response(200, {"status": "done"})
        return _response(409, {"detail": "duplicate document"})

    http = FakeHTTP(upload_handler=upload_handler)
    case = _case(id="up", category="retrieval", question="q", domain="cybersecurity",
                 corpus=[{"source": "one.md", "content": "a"},
                         {"source": "two.md", "content": "b"}])
    run = runner.run_live([case], api_base="http://api.test", http=http)
    prediction = run["predictions"][0]
    assert "corpus upload failed for up__two.md" in prediction["error"]
    assert "HTTP 409" in prediction["error"] and "duplicate document" in prediction["error"]
    deletes = http.by_method("DELETE")
    assert [d[1] for d in deletes] == [
        "http://api.test/api/v1/knowledge/documents/cybersecurity/up__one.md"
    ]
    chats = [c for c in http.by_method("POST") if c[1].endswith("/chat")]
    assert chats == []


def test_run_case_handles_exceptions_non_objects_and_timing(monkeypatch):
    # Non-object chat response and transport exception are reported as errors.
    http = FakeHTTP(chat_handler=lambda payload: _response(200, ["not", "an", "object"]))
    result = runner.run_live([_case(question="q")], api_base="http://api.test", http=http)
    assert result["predictions"][0]["error"] == "chat response was not a JSON object"

    def raising(payload):
        raise OSError("connection refused")

    http = FakeHTTP(chat_handler=raising)
    result = runner.run_live([_case(question="q")], api_base="http://api.test", http=http)
    assert result["predictions"][0]["error"] == "OSError: connection refused"

    # Timing: only the final turn's latency is recorded; per-call clock values are
    # 0.0->1.0 (first turn) then 2.0->2.25 (final turn = 250 ms).
    ticks = iter([0.0, 1.0, 2.0, 2.25])
    http = FakeHTTP()
    case = _case(id="timed", turns=["earlier"], question="now")
    with monkeypatch.context() as m:
        m.setattr(runner.time, "perf_counter", lambda: next(ticks))
        prediction = runner.run_live([case], api_base="http://api.test", http=http)["predictions"][0]
    assert prediction["latency_ms"] == 250.0
    assert prediction["conversation_id"] == "conv_1"

    # HTTP error with non-JSON body is still summarized safely.
    def plain_error(payload):
        return _response(502, {"detail": {"nested": "info"}}, text="bad gateway")

    http = FakeHTTP(chat_handler=plain_error)
    result = runner.run_live([_case(question="q")], api_base="http://api.test", http=http)
    assert "HTTP 502" in result["predictions"][0]["error"]
    assert "nested" in result["predictions"][0]["error"]

    assert runner._safe_detail(_response(500, None, text="raw error text")) == "raw error text"


def test_score_run_reports_missing_unknown_and_duplicate_predictions():
    cases = [_case(id="c1", category="qa_en"), _case(id="c2", category="coding")]
    predictions = [
        {"id": "c1", "answer": "ok", "provider": "p", "model": "m"},
        {"id": "c1", "answer": "dup", "provider": "p", "model": "m"},
        {"id": "ghost", "answer": "?", "provider": "p", "model": "m"},
        {"answer": "no id"},
    ]
    now = datetime(2026, 2, 2, 0, 0, 0, tzinfo=timezone.utc)
    report = runner.score_run(cases, predictions, now_fn=lambda: now)
    meta = report["meta"]
    assert meta["framework"] == "aethroxis-eval"
    assert meta["scored_at"] == "2026-02-02T00:00:00+00:00"
    assert meta["case_count"] == 2 and meta["prediction_count"] == 4
    assert meta["missing_predictions"] == ["c2"]
    assert meta["unknown_predictions"] == ["ghost"]
    assert meta["duplicate_predictions"] == ["c1"]
    by_id = {r["id"]: r for r in report["results"]}
    assert by_id["c1"]["passed"] is True
    assert by_id["c2"]["passed"] is False and by_id["c2"]["error"] == "missing prediction"
    assert [f["id"] for f in report["failures"]] == ["c2"]
    assert meta["observed_models"] == ["p/m"]

    # Meta supplied by caller is preserved and observed models computed from results.
    report2 = runner.score_run(
        [_case(id="c1")], [{"id": "c1", "answer": "ok", "provider": "prov", "model": "mod"}],
        meta={"note": "custom", "observed_models": ["preset/model"]}, now_fn=lambda: now,
    )
    assert report2["meta"]["note"] == "custom"
    assert report2["meta"]["observed_models"] == ["prov/mod"]
