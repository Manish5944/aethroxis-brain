"""
Aethroxis Brain - Reasoning Engine

The reasoning engine is the model-driven orchestration pipeline in
``brain.orchestration`` (ModelPlanner -> per-step retrieval + model calls ->
deterministic validation -> synthesis). This module keeps a small facade for
callers that want a structured ``ReasoningResult``.

There is no keyword rule engine and no hard-coded confidence score here: the
model produces the plan, the backend that answered is reported, and the
summary states what the pipeline actually did. No hidden chain-of-thought is
returned or stored.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from brain.orchestration.orchestrator import ReasoningOrchestrator
from brain.orchestration.planner import should_plan
from brain.orchestration.schemas import Plan, Subtask
from brain.response_generator import (
    SYSTEM_PROMPT,
    build_messages,
    clean_repetition,
    sanitize_citation_markers,
)
from models.inference.model_provider import GenerationRequest
from models.registry.profiles import get_profile


@dataclass
class ReasoningResult:
    summary: str
    steps: List[str] = field(default_factory=list)
    requires_retrieval: bool = False
    decomposition: Optional[Dict[str, Any]] = None
    plan: Optional[Dict[str, Any]] = None
    validation: Optional[Dict[str, Any]] = None
    provider: str = ""
    model: str = ""
    answer: str = ""
    citations: List[Dict[str, Any]] = field(default_factory=list)
    # Note: no `confidence` field. A numeric confidence would be fabricated
    # unless calibrated per model/data; validation details are reported instead.


class ReasoningEngine:
    """Facade over ``ReasoningOrchestrator`` (model-driven, no heuristics)."""

    def __init__(self, router=None, settings=None, retriever=None, model_provider=None):
        # `model_provider` is a legacy alias for a router/provider.
        self.router = router or model_provider
        self.settings = settings
        self.retriever = retriever
        self.orchestrator: Optional[ReasoningOrchestrator] = None
        if self.router is not None and self.settings is not None:
            self.orchestrator = ReasoningOrchestrator(self.router, self.settings, self.retriever)

    def _ensure(self) -> ReasoningOrchestrator:
        if self.router is None or self.settings is None:
            raise RuntimeError("ReasoningEngine requires a router and settings")
        if self.orchestrator is None or self.orchestrator.router is not self.router:
            self.orchestrator = ReasoningOrchestrator(self.router, self.settings, self.retriever)
        return self.orchestrator

    def needs_planning(self, question: str, profile: str = "general",
                       mode: Optional[str] = None) -> bool:
        effective = mode or getattr(self.settings, "reasoning_mode", "auto")
        return should_plan(question, get_profile(profile), effective)

    async def plan(self, question: str, domain: Optional[str] = None,
                   provider: Optional[str] = None,
                   history_summary: str = "") -> Plan:
        orch = self._ensure()
        return await orch.planner.plan(
            question, domain, provider=provider, history_summary=history_summary
        )

    async def reason(self, question: str, context: str = "",
                     domain: Optional[str] = None, provider: Optional[str] = None,
                     profile: Optional[str] = None) -> ReasoningResult:
        """Run the orchestration pipeline and return a structured result.

        When ``context`` is supplied and no retriever is configured, the model
        is called directly with that context (no fabricated retrieval record).
        """
        orch = self._ensure()
        prof = get_profile(profile) if profile else get_profile(
            getattr(self.settings, "default_profile", "general")
        )
        if not context or self.retriever is not None:
            result = await orch.run(
                question,
                domain=domain,
                explicit_domain=domain,
                select_domain=lambda _q, explicit: explicit,
                profile=prof,
                provider=provider,
            )
            return ReasoningResult(
                summary=result.reasoning,
                steps=[s.get("title", "") for s in result.steps],
                requires_retrieval=result.retrieval_performed,
                decomposition={"plan": result.plan, "steps": result.steps},
                plan=result.plan,
                validation=result.validation,
                provider=result.provider,
                model=result.model,
                answer=result.answer,
                citations=result.citations,
            )
        # Direct single call with caller-supplied context.
        system = SYSTEM_PROMPT
        if prof.prompt_addendum:
            system += "\n\n" + prof.prompt_addendum
        messages = build_messages(system, [], question, context)
        request = GenerationRequest(messages=messages, config=prof.generation_config())
        response = await self.router.chat(request, provider=provider)
        text = sanitize_citation_markers(clean_repetition(response.text or ""), 0)
        return ReasoningResult(
            summary=(
                f"Answered directly with caller-supplied context using "
                f"{response.model or 'unknown model'} ({response.provider or 'unknown provider'}); "
                "no knowledge-base retrieval was performed by the reasoning facade."
            ),
            steps=["Direct answer from the supplied context"],
            requires_retrieval=False,
            decomposition={"plan": None},
            plan=None,
            validation=None,
            provider=response.provider or "",
            model=response.model or "",
            answer=text,
            citations=[],
        )
