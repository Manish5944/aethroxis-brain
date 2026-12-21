"""
Model-driven reasoning orchestration tests.

These tests use ScriptedProvider / FakeProvider (deterministic fakes) and a
fake retriever. They prove the orchestration logic: planning, JSON validation,
fallback plans, per-step retrieval, evidence dedup, deterministic validation,
retries, streaming, and honest reporting of provider/model. They do NOT prove
real model quality or reasoning ability.
"""
from __future__ import annotations

import asyncio
import json

import pytest

from brain.core.exceptions import ModelError
from brain.model_router import ModelRouter
from brain.orchestration.planner import (
    ModelPlanner,
    _extract_json_object,
    fallback_plan,
    should_plan,
)
from brain.orchestration.orchestrator import ReasoningOrchestrator
from brain.orchestration.validator import (
    detect_contradictions,
    detect_missing_information,
    validate_answer,
)
from knowledge.retrieval import Citation, RetrievalResult
from models.inference.model_provider import ProviderError
from models.registry.profiles import get_profile
from tests.conftest import FakeProvider, ScriptedProvider, UnhealthyProvider

pytestmark = pytest.mark.mock_model


# --------------------------------------------------------------------- helpers
def _plan_json(subtasks, **extra):
    data = {
        "intent": "answer",
        "complexity": "multi_step" if len(subtasks) > 1 else "simple",
        "needs_retrieval": True,
        "domain": None,
        "subtasks": subtasks,
    }
    data.update(extra)
    return json.dumps(data, ensure_ascii=False)


def _make_result(query, domain, chunks):
    res = RetrievalResult(query=query, domain=domain)
    res.chunks = list(chunks)
    res.citations = [
        Citation(
            source=c.get("source", "unknown"),
            domain=domain,
            chunk_index=int(c.get("chunk_index", 0)),
            score=float(c.get("score", 0.5)),
            preview=(c.get("content") or "")[:160],
            version=int(c.get("version", 1) or 1),
        )
        for c in chunks
    ]
    res.context = "\n\n".join(
        f"[S{i}] ({c.get('source', 'unknown')})\n{c.get('content', '')}"
        for i, c in enumerate(chunks, 1)
    )
    res.used_retrieval = bool(chunks)
    res.status = "ok" if chunks else "no_results"
    return res


class FakeRetriever:
    """Returns pre-built RetrievalResults; records every (query, domain, tenant)."""

    def __init__(self, results=None, default=None, error=None):
        self.results = list(results or [])
        self.default = default
        self.error = error
        self.calls = []

    def retrieve(self, query, domain, tenant="default"):
        self.calls.append({"query": query, "domain": domain, "tenant": tenant})
        if self.error is not None:
            raise self.error
        if self.results:
            item = self.results.pop(0)
            if callable(item):
                return item(query, domain)
            return item
        if self.default is not None:
            return self.default
        return _make_result(query, domain, [])


def _chunk(cid, source, content, chunk_index=0, score=0.8, version=2):
    return {
        "id": cid,
        "source": source,
        "content": content,
        "chunk_index": chunk_index,
        "score": score,
        "version": version,
    }


def _orch(settings, provider, retriever=None):
    router = ModelRouter([provider])
    return ReasoningOrchestrator(router, settings, retriever), router


async def _run(orch, question, domain=None, **kwargs):
    kwargs.setdefault("select_domain", lambda q, e: domain)
    return await orch.run(question, domain=domain, **kwargs)


# ------------------------------------------------------------- should_plan
@pytest.mark.parametrize(
    "question,profile,mode,expected",
    [
        ("What is Python?", get_profile("general"), "auto", False),
        ("What is the capital of France?", get_profile("general"), None, False),
        ("Compare SQL and NoSQL databases.", get_profile("general"), "auto", True),
        ("What is X? What is Y?", get_profile("general"), "auto", True),
        ("What is Python?", get_profile("reasoning"), "auto", True),
        ("What is Python?", get_profile("general"), "always", True),
        ("Compare SQL and NoSQL databases.", get_profile("general"), "off", False),
        ("Steps:\n- install python\n- run tests", get_profile("general"), "auto", True),
        ("x" * 230 + "?", get_profile("general"), "auto", True),
        ("Please analyze " + "the architecture " * 5, get_profile("general"), "auto", True),
        ("Explain step-by-step how git rebase works", get_profile("general"), "auto", True),
    ],
)
def test_should_plan(question, profile, mode, expected):
    assert should_plan(question, profile, mode) is expected


def test_fallback_plan_is_honest_and_single_step():
    plan = fallback_plan("What is X?", "coding", reason="planner unavailable: ModelError")
    assert plan.source == "fallback"
    assert plan.error == "planner unavailable: ModelError"
    assert len(plan.subtasks) == 1
    assert plan.subtasks[0].instruction == "What is X?"
    assert plan.needs_retrieval is True
    assert plan.subtasks[0].use_retrieval is True


def test_fallback_plan_without_domain_disables_retrieval():
    plan = fallback_plan("Hello", None)
    assert plan.needs_retrieval is False
    assert plan.subtasks[0].use_retrieval is False


# ------------------------------------------------------------- JSON extraction
def test_extract_json_object_plain_fenced_and_embedded():
    obj = {"intent": "answer", "subtasks": [{"instruction": "do x"}]}
    plain = json.dumps(obj)
    assert _extract_json_object(plain) == obj
    assert _extract_json_object("```json\n" + plain + "\n```") == obj
    assert _extract_json_object("Here is the plan:\n" + plain + "\nThanks!") == obj
    assert _extract_json_object('prefix {"a": {"b": 1}} suffix') == {"a": {"b": 1}}
    assert _extract_json_object("not json at all") is None
    assert _extract_json_object("") is None
    assert _extract_json_object("[1, 2, 3]") is None


# ------------------------------------------------------------- planner
async def test_planner_parses_model_json_and_clamps_subtasks(make_settings):
    settings = make_settings(max_subtasks=2)
    subtasks = [
        {"title": "One", "instruction": "First instruction", "domain": "coding", "use_retrieval": True},
        {"title": "Two", "instruction": "Second instruction", "domain": "bogus", "use_retrieval": "false"},
        {"title": "Three", "instruction": "Third instruction", "domain": "cybersecurity"},
    ]
    reply = _plan_json(subtasks, domain="coding", notes="short note")
    provider = ScriptedProvider(replies=[reply])
    planner = ModelPlanner(ModelRouter([provider]), settings)
    plan = await planner.plan("multi part question", "coding")
    assert plan.source == "model"
    assert plan.provider == "scripted-test-provider"
    assert plan.model == "scripted-model"
    assert plan.intent == "answer"
    assert plan.domain == "coding"
    assert plan.complexity == "multi_step"
    assert plan.notes == "short note"
    assert len(plan.subtasks) == 2  # clamped to max_subtasks
    assert plan.subtasks[0].domain == "coding"
    assert plan.subtasks[1].domain is None  # unknown domain dropped
    assert plan.subtasks[1].use_retrieval is False
    # The planner asked the model with a JSON-only instruction, no answer.
    sent = provider.calls[0]
    assert "JSON" in sent.messages[0]["content"]
    assert sent.config.temperature == 0.0
    assert sent.config.max_tokens <= 400


async def test_planner_handles_fenced_json_with_prose(make_settings):
    settings = make_settings()
    reply = "Sure, here is the plan:\n```json\n" + _plan_json([
        {"instruction": "Only step", "use_retrieval": False}
    ], domain="not-a-domain") + "\n```\nDone."
    provider = ScriptedProvider(replies=[reply])
    plan = await ModelPlanner(ModelRouter([provider]), settings).plan("q", None)
    assert plan.source == "model"
    assert len(plan.subtasks) == 1
    assert plan.domain is None
    assert plan.needs_retrieval is True  # explicit value in JSON is respected
    assert plan.complexity == "simple"


async def test_planner_invalid_json_falls_back(make_settings):
    provider = ScriptedProvider(replies=["I think the answer is probably 42."])
    plan = await ModelPlanner(ModelRouter([provider]), make_settings()).plan("What is 6*7?", "coding")
    assert plan.source == "fallback"
    assert "not valid JSON" in (plan.error or "")
    assert len(plan.subtasks) == 1
    assert plan.subtasks[0].instruction == "What is 6*7?"


async def test_planner_unavailable_falls_back(make_settings):
    planner = ModelPlanner(ModelRouter([UnhealthyProvider()]), make_settings())
    plan = await planner.plan("Question?", "coding")
    assert plan.source == "fallback"
    assert "planner unavailable" in (plan.error or "")
    assert len(plan.subtasks) == 1


async def test_planner_empty_subtasks_falls_back_with_provider_metadata(make_settings):
    provider = ScriptedProvider(replies=[_plan_json([{"instruction": "  "}])])
    plan = await ModelPlanner(ModelRouter([provider]), make_settings()).plan("Question?", "coding")
    assert plan.source == "fallback"
    assert "no usable subtasks" in (plan.error or "")
    assert plan.provider == "scripted-test-provider"
    assert plan.model == "scripted-model"


async def test_planner_timeout_falls_back(make_settings, monkeypatch):
    provider = ScriptedProvider(replies=["irrelevant"])

    async def boom(coro, timeout):
        coro.close()
        raise asyncio.TimeoutError()

    monkeypatch.setattr("brain.orchestration.planner.asyncio.wait_for", boom)
    plan = await ModelPlanner(ModelRouter([provider]), make_settings()).plan("Question?", "coding")
    assert plan.source == "fallback"
    assert "timed out" in (plan.error or "")


# ------------------------------------------------------------- validator
def test_validate_answer_empty_and_whitespace():
    for raw in ("", "   ", "\n\t"):
        v = validate_answer(raw, 2)
        assert v.ok is False
        assert "empty_answer" in v.issues


def test_validate_answer_strips_fabricated_citations():
    v = validate_answer("Use [S1] and ignore [S7] and [S0].", 1)
    assert v.ok is True
    assert "[S1]" in v.cleaned_text
    assert "[S7]" not in v.cleaned_text
    assert "[S0]" not in v.cleaned_text
    assert v.fabricated_citations == 2
    assert "fabricated_citations_removed" in v.issues


def test_validate_answer_strips_all_markers_when_no_sources():
    v = validate_answer("Answer with no sources [S1][S2].", 0)
    assert v.ok is True
    assert "[S" not in v.cleaned_text
    assert v.fabricated_citations == 2


def test_validate_answer_trims_repetition_loop():
    looped = "The answer is stable. " + " ".join(["repeat this phrase"] * 10)
    v = validate_answer(looped, 0)
    assert v.ok is True
    assert v.loop_trimmed is True
    assert "repetition_loop_trimmed" in v.issues
    assert v.cleaned_text.count("repeat this phrase") < 5


def test_detect_contradictions_between_steps_only():
    outputs = ["The timeout is 30 seconds.", "The timeout is 45 seconds."]
    found = detect_contradictions(outputs)
    assert len(found) == 1
    assert "timeout" in found[0]
    assert "30" in found[0] and "45" in found[0]

    # Same step (or same value) is not reported.
    assert detect_contradictions(["The timeout is 30 seconds and the timeout is 45 seconds."]) == []
    assert detect_contradictions(["The timeout is 30 seconds.", "The timeout is 30 seconds."]) == []


def test_detect_contradictions_ignores_stop_subjects():
    assert detect_contradictions(["It is 5 ms.", "It is 9 ms."]) == []


def test_detect_missing_information_cases():
    rec_empty = [{"attempted": True, "status": "no_results", "has_results": False}]
    rec_ok = [{"attempted": True, "status": "ok", "has_results": True}]
    rec_failed = [{"attempted": True, "status": "error", "has_results": False}]
    rec_skipped = [{"attempted": False, "status": "skipped", "has_results": False}]

    assert detect_missing_information("q", False, rec_empty, False) == []
    assert detect_missing_information("q", True, rec_skipped, False) == []
    assert detect_missing_information("q", True, rec_ok, True) == []
    missing = detect_missing_information("q", True, rec_empty, False)
    assert missing == ["no matching documents were found in the selected domain"]
    failed = detect_missing_information("q", True, rec_failed, False)
    assert "retrieval failed for one or more knowledge domains" in failed
    assert "dataset evidence could not be retrieved" in failed
    # A failed side is reported even if another side returned evidence.
    with_sources = detect_missing_information("q", True, rec_failed, True)
    assert with_sources == ["retrieval failed for one or more knowledge domains"]


async def test_accepted_failure_is_never_retried_by_step_loop(make_settings):
    settings = make_settings(reasoning_mode="off", max_step_retries=2)
    provider = ScriptedProvider(replies=[
        ProviderError("dropped after acceptance", retryable=True, accepted=True),
        "MUST NOT BE USED",
    ])
    orch, _ = _orch(settings, provider, FakeRetriever())
    with pytest.raises(ModelError):
        await _run(orch, "hello", domain=None)
    assert len(provider.calls) == 1


# ------------------------------------------------------------- single step
async def test_single_step_direct_call_reports_real_provider_and_grounds_answer(make_settings):
    settings = make_settings(reasoning_mode="off")
    chunk = _chunk("c1", "runbook.md", "Rotate keys every 90 days.", version=2)
    retriever = FakeRetriever(default=_make_result("q", "cybersecurity", [chunk]))
    provider = ScriptedProvider(replies=["Rotate keys every 90 days [S1]."])
    orch, _ = _orch(settings, provider, retriever)
    result = await _run(
        orch,
        "How often should keys be rotated?",
        domain="cybersecurity",
        history=[{"role": "user", "content": "earlier question"}],
        summary="Earlier turns summary: user: hi",
        memory_context="User-approved preferences: language=en",
        tenant="acme",
    )

    assert len(provider.calls) == 1  # no planner call for simple direct path
    sent = provider.calls[0]
    assert sent.messages[0]["role"] == "system"
    assert "User-approved preferences: language=en" in sent.messages[0]["content"]
    assert "Earlier turns summary" in sent.messages[0]["content"]
    assert sent.messages[1] == {"role": "user", "content": "earlier question"}
    prompt = sent.messages[-1]["content"]
    assert "Retrieved sources" in prompt and "[S1] (runbook.md)" in prompt
    assert "Rotate keys every 90 days." in prompt

    assert retriever.calls == [{
        "query": "How often should keys be rotated?",
        "domain": "cybersecurity",
        "tenant": "acme",
    }]
    assert result.answer == "Rotate keys every 90 days [S1]."
    assert result.provider == "scripted-test-provider"
    assert result.model == "scripted-model"
    assert result.domain == "cybersecurity"
    assert result.retrieval_performed is True
    assert len(result.citations) == 1
    assert result.citations[0]["source"] == "runbook.md"
    assert result.citations[0]["version"] == 2
    assert result.plan["source"] == "direct"
    assert result.steps[0]["provider"] == "scripted-test-provider"
    assert result.steps[0]["model"] == "scripted-model"
    assert result.steps[0]["attempts"] == 1
    assert result.validation["steps_attempted"] == 1
    assert result.usage == {"total_tokens": 4}
    assert "Retrieved 1 chunks from the cybersecurity domain" in result.reasoning
    assert "Provider: scripted-test-provider." in result.reasoning
    assert "Conversation/memory context was applied." in result.reasoning
    assert result.degraded is False
    assert result.retrieval_summary()["status"] == "ok"


async def test_single_step_without_domain_uses_general_knowledge(make_settings):
    settings = make_settings(reasoning_mode="off")
    retriever = FakeRetriever()
    provider = FakeProvider("FAKE")
    orch, _ = _orch(settings, provider, retriever)
    result = await _run(orch, "What is a monad?", domain=None)

    assert retriever.calls == []
    assert result.domain == "general"
    assert result.retrieval_performed is False
    assert result.retrieval_records[0]["status"] == "skipped"
    assert result.citations == []
    assert "Retrieved sources" not in provider.calls[0].messages[-1]["content"]
    assert "Answered from the model's general knowledge (fake-model)" in result.reasoning
    assert result.answer.startswith("FAKE [no-ctx]")
    assert result.provider == "fake-test-provider"
    assert result.model == "fake-model"


async def test_single_step_empty_retrieval_adds_honest_uncertainty_note(make_settings):
    settings = make_settings(reasoning_mode="off")
    retriever = FakeRetriever(default=_make_result("q", "coding", []))
    provider = ScriptedProvider(replies=["General answer about Python."])
    orch, _ = _orch(settings, provider, retriever)
    result = await _run(orch, "Explain decorators", domain="coding")

    assert result.retrieval_performed is False
    assert result.citations == []
    assert result.retrieval_records[0]["attempted"] is True
    assert result.retrieval_records[0]["status"] == "no_results"
    assert "not grounded in your dataset" in result.answer
    assert "coding knowledge domain" in result.answer
    assert "Answered from the model's general knowledge" in result.reasoning
    assert "Retrieved sources" not in provider.calls[0].messages[-1]["content"]
    assert result.degraded is False


async def test_retrieval_error_is_distinguished_from_no_results(make_settings):
    settings = make_settings(reasoning_mode="off")
    failed = RetrievalResult(query="q", domain="coding")
    failed.status = "error"
    failed.degraded = True
    failed.errors = ["vector search: VectorStoreError: boom"]
    retriever = FakeRetriever(default=failed)
    provider = ScriptedProvider(replies=["Answer without sources."])
    orch, _ = _orch(settings, provider, retriever)
    result = await _run(orch, "Explain decorators", domain="coding")

    record = result.retrieval_records[0]
    assert record["status"] == "error"
    assert record["has_results"] is False
    assert record["errors"] == ["vector search: VectorStoreError: boom"]
    assert "Knowledge retrieval failed for the coding domain" in result.answer
    assert "Knowledge retrieval failed for: coding." in result.reasoning
    assert result.degraded is True
    assert result.retrieval_summary()["status"] == "error"


async def test_fabricated_citations_are_removed_and_flagged(make_settings):
    settings = make_settings(reasoning_mode="off")
    chunk = _chunk("c1", "standard.md", "Use parameterized queries.")
    retriever = FakeRetriever(default=_make_result("q", "coding", [chunk]))
    provider = ScriptedProvider(replies=["Use parameterized queries [S1] and [S9]."])
    orch, _ = _orch(settings, provider, retriever)
    result = await _run(orch, "How to prevent SQL injection?", domain="coding")

    assert "[S1]" in result.answer
    assert "[S9]" not in result.answer
    assert "fabricated_citations_removed" in result.warnings
    assert result.validation["fabricated_citations_removed"] == 1
    assert result.degraded is True
    assert "fabricated_citations_removed" in result.reasoning


async def test_empty_or_unusable_model_answer_raises_model_error(make_settings):
    settings = make_settings(reasoning_mode="off")
    provider = ScriptedProvider(replies=["   \n  "])
    orch, _ = _orch(settings, provider, FakeRetriever())
    with pytest.raises(ModelError) as exc:
        await _run(orch, "hello", domain=None)
    assert "empty or unusable" in str(exc.value)


async def test_step_retries_on_transient_model_error(make_settings):
    settings = make_settings(reasoning_mode="off", max_step_retries=1)
    provider = ScriptedProvider(replies=[ProviderError("transient 503"), "Recovered answer."])
    orch, _ = _orch(settings, provider, FakeRetriever())
    result = await _run(orch, "hello", domain=None)
    assert result.answer == "Recovered answer."
    assert result.steps[0]["attempts"] == 2
    assert len(provider.calls) == 2


async def test_step_retries_exhausted_raises_model_error(make_settings):
    settings = make_settings(reasoning_mode="off", max_step_retries=1)
    provider = ScriptedProvider(replies=[ProviderError("down"), ProviderError("still down")])
    orch, _ = _orch(settings, provider, FakeRetriever())
    with pytest.raises(ModelError):
        await _run(orch, "hello", domain=None)
    assert len(provider.calls) == 2


async def test_non_retryable_provider_error_is_not_retried(make_settings):
    settings = make_settings(reasoning_mode="off", max_step_retries=2)
    provider = ScriptedProvider(replies=[ProviderError("bad request", retryable=False)])
    provider.replies.append("MUST NOT BE USED")
    orch, _ = _orch(settings, provider, FakeRetriever())
    with pytest.raises(ModelError):
        await _run(orch, "hello", domain=None)
    assert len(provider.calls) == 1


# ------------------------------------------------------------- multi step
async def test_multi_step_plan_executes_subtasks_and_synthesizes_deduped_evidence(make_settings):
    settings = make_settings(reasoning_mode="always")
    plan_reply = _plan_json([
        {"title": "Rotation policy", "instruction": "What is the key rotation policy?",
         "domain": "coding", "use_retrieval": True},
        {"title": "MFA requirement", "instruction": "Is MFA required for admins?",
         "domain": "cybersecurity", "use_retrieval": True},
    ])
    provider = ScriptedProvider(replies=[
        plan_reply,
        "Rotate keys every 90 days [S1].",   # step 1 (local marker must be stripped from notes)
        "MFA is required for admins [S1].",  # step 2
        "Rotate keys every 90 days and require MFA [S1][S2].",  # synthesis
    ])
    chunk_a = _chunk("c1", "coding.md", "Rotate keys every 90 days.", chunk_index=0)
    chunk_b = _chunk("c2", "cyber.md", "MFA is required.", chunk_index=0)
    retriever = FakeRetriever(results=[
        _make_result("q1", "coding", [chunk_a]),
        _make_result("q2", "cybersecurity", [chunk_b, chunk_a]),
    ])
    orch, _ = _orch(settings, provider, retriever)
    meta_events = []

    async def emit(event):
        meta_events.append(event)

    result = await _run(
        orch,
        "What is the key rotation policy and is MFA required?",
        domain=None,
        # select_domain is only a fallback hint in multi-step when the plan has no domain,
        explicit_domain=None,
        emit=emit,
        make_meta=lambda f: {"type": "meta", **f},
        tenant="default",
        select_domain=lambda q, e: None,
    )

    assert len(provider.calls) == 4  # planner + 2 steps + synthesis
    assert [c["domain"] for c in retriever.calls] == ["coding", "cybersecurity"]
    assert [c["query"] for c in retriever.calls] == [
        "What is the key rotation policy?",
        "Is MFA required for admins?",
    ]

    assert result.plan["source"] == "model"
    assert len(result.plan["subtasks"]) == 2
    assert [s["status"] for s in result.steps] == ["ok", "ok"]
    assert result.steps[0]["domain"] == "coding"
    assert result.steps[1]["domain"] == "cybersecurity"
    # Local [S1] markers are stripped from intermediate notes.
    assert result.steps[0]["output"] == "Rotate keys every 90 days."
    assert result.steps[1]["output"] == "MFA is required for admins."

    # Evidence deduplicated across steps: c1 first (coding.md), then c2.
    assert [c["source"] for c in result.citations] == ["coding.md", "cyber.md"]
    assert [c["domain"] for c in result.citations] == ["coding", "cybersecurity"]
    assert result.domain == "coding+cybersecurity"  # sorted domains with results
    assert result.retrieval_performed is True
    assert len(result.retrieval_records) == 2
    assert all(r["status"] == "ok" for r in result.retrieval_records)

    synth_system = provider.calls[-1].messages[0]["content"]
    synth_user = provider.calls[-1].messages[-1]["content"]
    assert "Intermediate findings from planned subtasks" in synth_system
    assert "1. Rotation policy: Rotate keys every 90 days." in synth_system
    assert "2. MFA requirement: MFA is required for admins." in synth_system
    findings_part = synth_system.split("Intermediate findings from planned subtasks")[1]
    findings_only = findings_part.split("Use them to answer")[0]
    assert "[S1]" not in findings_only
    # Global context renumbers deduplicated evidence [S1], [S2].
    assert "[S1] (coding.md)" in synth_user
    assert "[S2] (cyber.md)" in synth_user
    assert synth_user.count("Rotate keys every 90 days.") == 1
    assert "Question: What is the key rotation policy and is MFA required?" in synth_user

    assert result.answer == "Rotate keys every 90 days and require MFA [S1][S2]."
    assert result.provider == "scripted-test-provider"
    assert result.model == "scripted-model"
    assert result.validation["synthesis_attempts"] == 1
    assert result.validation["fallback_used"] is False
    assert result.validation["contradictions"] == []
    assert result.validation["missing_information"] == []
    assert result.validation["step_errors"] == []
    assert "Plan came from the model planner, scripted-test-provider/scripted-model with 2 subtask(s)." in result.reasoning
    assert "Executed 2/2 planned steps." in result.reasoning
    assert "Retrieved 2 chunks from the coding, cybersecurity domains" in result.reasoning
    assert "across 2 step(s)" in result.reasoning

    assert len(meta_events) == 1
    meta = meta_events[0]
    assert meta["type"] == "meta"
    assert meta["retrieval_performed"] is True
    assert meta["domain"] == "coding+cybersecurity"
    assert [c["source"] for c in meta["citations"]] == ["coding.md", "cyber.md"]


async def test_multi_step_continues_after_step_failure_and_reports_it(make_settings):
    settings = make_settings(reasoning_mode="always", max_step_retries=0)
    plan_reply = _plan_json([
        {"title": "Bad step", "instruction": "This step fails", "domain": "coding", "use_retrieval": False},
        {"title": "Good step", "instruction": "This step works", "domain": "coding", "use_retrieval": False},
    ])
    provider = ScriptedProvider(replies=[
        plan_reply,
        ProviderError("backend hiccup"),
        "Good step answer.",
        "Final synthesis.",
    ])
    orch, _ = _orch(settings, provider, FakeRetriever())
    result = await _run(
        orch, "Do two things", domain=None, select_domain=lambda q, e: None
    )
    assert [s["status"] for s in result.steps] == ["error", "ok"]
    assert result.steps[0]["attempts"] == 0
    assert "No inference backend" in result.steps[0]["error"]
    assert result.validation["step_errors"] == [
        {"index": 1, "title": "Bad step", "error": result.steps[0]["error"]}
    ]
    assert result.answer == "Final synthesis."
    assert result.degraded is True
    assert "Executed 1/2 planned steps." in result.reasoning
    assert "Provider: scripted-test-provider." in result.reasoning


async def test_multi_step_all_steps_failing_raises_model_error(make_settings):
    settings = make_settings(reasoning_mode="always", max_step_retries=0)
    plan_reply = _plan_json([
        {"title": "A", "instruction": "Step A", "domain": "coding", "use_retrieval": False},
        {"title": "B", "instruction": "Step B", "domain": "coding", "use_retrieval": False},
    ])
    provider = ScriptedProvider(replies=[
        plan_reply,
        ProviderError("fail A"),
        ProviderError("fail B"),
    ])
    orch, _ = _orch(settings, provider, FakeRetriever())
    with pytest.raises(ModelError) as exc:
        await _run(orch, "Do two things", domain=None, select_domain=lambda q, e: None)
    assert "All reasoning steps failed" in str(exc.value)
    assert "step 1" in str(exc.value) and "step 2" in str(exc.value)
    assert len(provider.calls) == 3  # no synthesis call


async def test_multi_step_synthesis_empty_uses_step_findings_honestly(make_settings):
    settings = make_settings(reasoning_mode="always", max_step_retries=0)
    plan_reply = _plan_json([
        {"title": "A", "instruction": "Step A", "domain": "coding", "use_retrieval": False},
        {"title": "B", "instruction": "Step B", "domain": "coding", "use_retrieval": False},
    ])
    provider = ScriptedProvider(replies=[plan_reply, "Finding A.", "Finding B.", "   "])
    orch, _ = _orch(settings, provider, FakeRetriever())
    result = await _run(orch, "Do two things", domain=None, select_domain=lambda q, e: None)
    assert "Finding A." in result.answer and "Finding B." in result.answer
    assert result.validation["fallback_used"] is True
    assert "synthesis_empty_used_step_findings" in result.validation["issues"]
    assert "synthesis_empty_used_step_findings" in result.warnings
    assert result.degraded is True
    assert "synthesis_empty_used_step_findings" in result.reasoning


async def test_multi_step_detects_contradictions_and_warns_synthesis(make_settings):
    settings = make_settings(reasoning_mode="always", max_step_retries=0)
    plan_reply = _plan_json([
        {"title": "Step 1", "instruction": "What is the timeout?", "domain": "coding", "use_retrieval": False},
        {"title": "Step 2", "instruction": "Also what is the timeout?", "domain": "coding", "use_retrieval": False},
    ])
    provider = ScriptedProvider(replies=[
        plan_reply,
        "The timeout is 30 seconds.",
        "The timeout is 45 seconds.",
        "Final answer about the timeout.",
    ])
    orch, _ = _orch(settings, provider, FakeRetriever())
    result = await _run(orch, "Find the timeout", domain=None, select_domain=lambda q, e: None)

    synth_system = provider.calls[-1].messages[0]["content"]
    assert "Validation notice - possible conflicting numbers between subtasks" in synth_system
    assert "timeout" in synth_system
    contradictions = result.validation["contradictions"]
    assert len(contradictions) == 1
    assert "timeout" in contradictions[0]
    assert result.degraded is True
    assert "possible numeric conflict" in result.reasoning
    assert "timeout" in result.reasoning


async def test_multi_step_reports_missing_information_when_no_sources(make_settings):
    settings = make_settings(reasoning_mode="always", max_step_retries=0)
    plan_reply = _plan_json([
        {"title": "Step 1", "instruction": "Part one", "domain": "coding", "use_retrieval": True},
        {"title": "Step 2", "instruction": "Part two", "domain": "coding", "use_retrieval": True},
    ])
    provider = ScriptedProvider(replies=[
        plan_reply,
        "Part one answer.",
        "Part two answer.",
        "No sources were found.",
    ])
    retriever = FakeRetriever()  # always empty
    orch, _ = _orch(settings, provider, retriever)
    result = await _run(orch, "Two-part question", domain=None, select_domain=lambda q, e: None)

    synth_system = provider.calls[-1].messages[0]["content"]
    assert "no matching documents were found in the selected domain" in synth_system
    assert result.validation["missing_information"] == [
        "no matching documents were found in the selected domain"
    ]
    assert result.citations == []
    assert result.retrieval_performed is False
    assert result.domain == "coding"
    assert "not grounded in your dataset" in result.answer
    assert result.degraded is True


async def test_explicit_domain_overrides_planner_domains(make_settings):
    settings = make_settings(reasoning_mode="always", max_step_retries=0)
    plan_reply = _plan_json([
        {"title": "Step 1", "instruction": "Part one", "domain": "cybersecurity", "use_retrieval": True},
        {"title": "Step 2", "instruction": "Part two", "domain": "code_editing", "use_retrieval": True},
    ])
    provider = ScriptedProvider(replies=[plan_reply, "A.", "B.", "Final [S1]."])
    retriever = FakeRetriever(default=_make_result("q", "coding", [_chunk("c1", "x.md", "content")]))
    orch, _ = _orch(settings, provider, retriever)
    result = await _run(
        orch,
        "Two-part question",
        domain="coding",
        explicit_domain="coding",
        select_domain=lambda q, e: "coding",
    )
    assert {c["domain"] for c in retriever.calls} == {"coding"}
    assert [s["domain"] for s in result.steps] == ["coding", "coding"]
    assert result.domain == "coding"

    # An invalid explicit domain is ignored (never used as a collection name).
    retriever2 = FakeRetriever(default=_make_result("q", "cybersecurity", []))
    provider2 = ScriptedProvider(replies=[plan_reply, "A.", "B.", "Final."])
    orch2, _ = _orch(settings, provider2, retriever2)
    result2 = await _run(
        orch2, "Two-part question", domain=None, explicit_domain="bogus",
        select_domain=lambda q, e: None,
    )
    assert {c["domain"] for c in retriever2.calls} == {"cybersecurity", "code_editing"}
    # Multiple attempted domains without any results => displayed as general.
    assert result2.domain == "general"
    assert result2.retrieval_performed is False


async def test_planner_fallback_is_labelled_and_then_answered(make_settings):
    settings = make_settings(reasoning_mode="always", max_step_retries=0)
    provider = ScriptedProvider(replies=[
        ProviderError("planner backend down"),
        "Direct answer after fallback.",
    ])
    orch, _ = _orch(settings, provider, FakeRetriever())
    result = await _run(orch, "Simple question", domain=None, select_domain=lambda q, e: None)
    assert result.plan["source"] == "fallback"
    assert "planner unavailable" in result.plan["error"]
    assert "Planner fallback: planner unavailable" in result.reasoning
    assert result.answer == "Direct answer after fallback."
    assert len(provider.calls) == 2
    assert result.steps[0]["attempts"] == 1


async def test_reasoning_profile_triggers_planning_for_simple_question(make_settings):
    settings = make_settings(reasoning_mode="auto", max_step_retries=0)
    plan_reply = _plan_json([
        {"title": "Only step", "instruction": "What is 2+2?", "domain": None, "use_retrieval": False}
    ])
    provider = ScriptedProvider(replies=[plan_reply, "4"])
    orch, _ = _orch(settings, provider, FakeRetriever())
    result = await _run(
        orch, "What is 2+2?", domain=None,
        profile=get_profile("reasoning"), select_domain=lambda q, e: None,
    )
    assert len(provider.calls) == 2
    assert result.plan["source"] == "model"
    assert result.answer == "4"


async def test_planner_single_subtask_without_retrieval_skips_retrieval(make_settings):
    settings = make_settings(reasoning_mode="always", max_step_retries=0)
    plan_reply = _plan_json([
        {"title": "Only step", "instruction": "What is 2+2?", "domain": "coding", "use_retrieval": False}
    ])
    provider = ScriptedProvider(replies=[plan_reply, "4"])
    retriever = FakeRetriever()
    orch, _ = _orch(settings, provider, retriever)
    result = await _run(orch, "What is 2+2?", domain="coding", select_domain=lambda q, e: "coding")
    # Explicit domain is still displayed, but the model plan said no retrieval.
    assert retriever.calls == []
    assert result.retrieval_performed is False
    assert result.domain == "coding"
    assert result.plan["source"] == "model"


# ------------------------------------------------------------- streaming
async def test_single_step_streaming_emits_meta_then_tokens(make_settings):
    settings = make_settings(reasoning_mode="off")
    chunk = _chunk("c1", "runbook.md", "Rotate keys every 90 days.")
    retriever = FakeRetriever(default=_make_result("q", "cybersecurity", [chunk]))
    provider = ScriptedProvider(stream_replies=[["Rotate ", "keys ", "every 90 days [S1]."]])
    orch, _ = _orch(settings, provider, retriever)
    events = []

    async def emit(event):
        events.append(event)

    result = await _run(
        orch, "How often?", domain="cybersecurity", stream=True, emit=emit,
        make_meta=lambda f: {"type": "meta", **f},
    )
    types = [e["type"] for e in events]
    assert types == ["meta", "token", "token", "token"]
    assert events[0]["retrieval_performed"] is True
    assert events[0]["citations"][0]["source"] == "runbook.md"
    assert "".join(e["text"] for e in events if e["type"] == "token") == "Rotate keys every 90 days [S1]."
    assert result.answer == "Rotate keys every 90 days [S1]."
    assert result.provider == "scripted-test-provider"
    assert result.model == "scripted-model"
    assert len(provider.stream_calls) == 1
    assert provider.calls == []


async def test_multi_step_streaming_emits_meta_then_synthesis_tokens(make_settings):
    settings = make_settings(reasoning_mode="always", max_step_retries=0)
    plan_reply = _plan_json([
        {"title": "A", "instruction": "Step A", "domain": "coding", "use_retrieval": False},
        {"title": "B", "instruction": "Step B", "domain": "coding", "use_retrieval": False},
    ])
    provider = ScriptedProvider(
        replies=[plan_reply, "Finding A.", "Finding B."],
        stream_replies=[["Final ", "answer."]],
    )
    orch, _ = _orch(settings, provider, FakeRetriever())
    events = []

    async def emit(event):
        events.append(event)

    result = await _run(
        orch, "Do two things", domain=None, stream=True, emit=emit,
        make_meta=lambda f: {"type": "meta", **f},
        select_domain=lambda q, e: None,
    )
    assert [e["type"] for e in events] == ["meta", "token", "token"]
    assert events[0]["domain"] == "general"  # plan had no domain and no retrieval ran
    assert [e["text"] for e in events[1:]] == ["Final ", "answer."]
    assert result.answer == "Final answer."
    assert len(provider.calls) == 3  # planner + 2 steps
    assert len(provider.stream_calls) == 1  # synthesis only


async def test_streaming_empty_answer_raises_model_error(make_settings):
    settings = make_settings(reasoning_mode="off")
    provider = ScriptedProvider(stream_replies=[[]])
    orch, _ = _orch(settings, provider, FakeRetriever())
    with pytest.raises(ModelError):
        await _run(orch, "hello", domain=None, stream=True,
                   make_meta=lambda f: {"type": "meta", **f})


async def test_streaming_failure_before_first_token_raises_model_error(make_settings):
    settings = make_settings(reasoning_mode="off")
    provider = ScriptedProvider(stream_replies=[ProviderError("connection refused")])
    orch, _ = _orch(settings, provider, FakeRetriever())
    with pytest.raises(ModelError):
        await _run(orch, "hello", domain=None, stream=True,
                   make_meta=lambda f: {"type": "meta", **f})
