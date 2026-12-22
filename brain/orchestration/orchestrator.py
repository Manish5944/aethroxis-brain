"""
Aethroxis Brain - model-driven reasoning orchestrator.

Flow (single or multi-step):
    question
      -> optional model planner (structured JSON: intent, domain, subtasks)
      -> per-subtask retrieval (selected knowledge domain only) + model call
      -> deterministic validation (citations, loops, numeric conflicts, gaps)
      -> final synthesis from the original question + gathered evidence
      -> honest reasoning summary (what actually happened; no hidden CoT)

Planning is only requested when the profile/REASONING_MODE asks for it or the
question looks multi-part; simple questions take one direct model call. No
step ever fabricates a provider or a confidence score: ``model``/``provider``
come from the backend that actually answered.
"""
from __future__ import annotations

import asyncio
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

from brain.core.exceptions import ModelError
from brain.orchestration.planner import ModelPlanner, fallback_plan, should_plan
from brain.orchestration.schemas import Plan, Subtask
from brain.orchestration.validator import (
    detect_contradictions,
    detect_missing_information,
    validate_answer,
)
from brain.response_generator import (
    SYSTEM_PROMPT,
    build_messages,
    clean_repetition,
    uncertainty_note,
)
from knowledge.retrieval import Citation
from models.inference.model_provider import (
    GenerationConfig,
    GenerationRequest,
    GenerationResponse,
)

logger = logging.getLogger(__name__)

Emit = Callable[[Dict[str, Any]], Awaitable[None]]
DomainSelector = Callable[[str, Optional[str]], Optional[str]]
_CITATION_RE = re.compile(r"\[S(\d+)\]")
_HF_CITATION_RE = re.compile(r"[ \t]*\[HF(\d+)\]")


def sanitize_hf_markers(text: str, n_refs: int) -> Tuple[str, int]:
    """Strip [HF#] markers that do not refer to a real Hugging Face reference."""
    removed = 0

    def repl(match: "re.Match[str]") -> str:
        nonlocal removed
        idx = int(match.group(1))
        if 1 <= idx <= n_refs:
            return match.group(0)
        removed += 1
        return ""

    out = _HF_CITATION_RE.sub(repl, text or "")
    if removed:
        out = re.sub(r"[ \t]+([.,;:!?])", r"\1", out)
        out = re.sub(r"[ \t]{2,}", " ", out)
    return out.strip(), removed


def select_cited_citations(
    answer_text: str, citations: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """Return only the sources the answer actually cited with [S#] markers.

    When a model emits any valid [S#] marker, the markers are the evidence it
    chose to rely on; returning every retrieved chunk as a citation would
    overstate support and hide retrieval noise. If no marker is present (some
    backends/tests do not emit them), all retrieved sources are kept.
    """
    if not citations:
        return citations
    used: List[int] = []
    for match in _CITATION_RE.finditer(answer_text or ""):
        idx = int(match.group(1))
        if 1 <= idx <= len(citations) and idx not in used:
            used.append(idx)
    if not used:
        return citations
    return [c for i, c in enumerate(citations, 1) if i in used]


@dataclass
class OrchestrationResult:
    answer: str
    citations: List[Dict[str, Any]] = field(default_factory=list)
    domain: str = "general"
    retrieval_performed: bool = False
    retrieval_records: List[Dict[str, Any]] = field(default_factory=list)
    reasoning: str = ""
    model: str = ""
    provider: str = ""
    usage: Dict[str, Any] = field(default_factory=dict)
    plan: Dict[str, Any] = field(default_factory=dict)
    steps: List[Dict[str, Any]] = field(default_factory=list)
    validation: Dict[str, Any] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    degraded: bool = False
    hf_meta: Dict[str, Any] = field(default_factory=dict)
    hf_context: str = ""

    def retrieval_summary(self) -> Dict[str, Any]:
        attempted = [r for r in self.retrieval_records if r.get("attempted")]
        if not attempted:
            status = "skipped"
        elif any(r.get("status") == "error" for r in attempted):
            status = "error"
        elif any(r.get("status") == "degraded" for r in attempted):
            status = "degraded"
        elif any(r.get("has_results") for r in attempted):
            status = "ok"
        else:
            status = "no_results"
        return {
            "attempted": bool(attempted),
            "status": status,
            "domains": attempted,
            "warnings": list(self.warnings),
        }


class ReasoningOrchestrator:
    def __init__(self, router, settings, retriever=None):
        self.router = router
        self.settings = settings
        self.retriever = retriever
        self.planner = ModelPlanner(router, settings)

    # ------------------------------------------------------------------ helpers
    def _max_retries(self) -> int:
        try:
            value = int(getattr(self.settings, "max_step_retries", 1))
        except (TypeError, ValueError):
            value = 1
        return max(0, min(value, 2))

    async def _chat_with_retries(
        self, request: GenerationRequest, provider: Optional[str]
    ) -> Tuple[GenerationResponse, int]:
        attempts = 1 + self._max_retries()
        last_exc: Optional[ModelError] = None
        for attempt in range(1, attempts + 1):
            try:
                response = await self.router.chat(request, provider=provider)
                return response, attempt
            except ModelError as exc:
                last_exc = exc
                # Only retry failures that happened before the backend accepted
                # the request; never retry a non-retryable error or a request
                # that may already have produced output (duplicate generation).
                if not getattr(exc, "retryable", True) or getattr(exc, "accepted", False):
                    raise
                if attempt < attempts:
                    await asyncio.sleep(min(0.15 * attempt, 0.4))
        raise last_exc or ModelError("model call failed")

    def _system_prompt(self, profile, memory_context: str, summary: str) -> str:
        parts = [SYSTEM_PROMPT]
        addendum = getattr(profile, "prompt_addendum", "")
        if addendum:
            parts.append(addendum)
        if summary:
            parts.append(summary)
        if memory_context:
            parts.append(memory_context)
        return "\n\n".join(parts)

    def _step_config(self, profile) -> GenerationConfig:
        cfg = profile.generation_config()
        cfg.max_tokens = min(max(160, int(profile.max_tokens) // 2), 400)
        return cfg

    def _retrieval_record(
        self, retrieval, domain: Optional[str], attempted: bool
    ) -> Optional[Dict[str, Any]]:
        if not attempted or not domain:
            return {
                "domain": domain,
                "attempted": False,
                "performed": False,
                "status": "skipped",
                "has_results": False,
                "degraded": False,
                "embedding_mismatch": False,
                "errors": [],
                "warnings": [],
                "chunks": 0,
                "citations": 0,
            }
        if retrieval is None:
            return {
                "domain": domain,
                "attempted": True,
                "performed": False,
                "status": "no_results",
                "has_results": False,
                "degraded": False,
                "embedding_mismatch": False,
                "errors": [],
                "warnings": [],
                "chunks": 0,
                "citations": 0,
            }
        summary = retrieval.summary()
        return {
            "domain": domain,
            "attempted": True,
            "performed": bool(summary.get("performed")),
            "status": summary.get("status", "no_results"),
            "has_results": bool(summary.get("has_results")),
            "degraded": bool(summary.get("degraded")),
            "embedding_mismatch": bool(summary.get("embedding_mismatch")),
            "errors": list(retrieval.errors),
            "warnings": list(retrieval.warnings),
            "chunks": len(retrieval.chunks),
            "citations": len(retrieval.citations),
        }

    def _finalize_answer(
        self,
        raw_text: str,
        citations: List[Dict[str, Any]],
        note_domain: Optional[str],
        retrieval_records: List[Dict[str, Any]],
        hf_n_refs: Optional[int] = None,
    ) -> Tuple[str, Dict[str, Any], List[str]]:
        validation = validate_answer(raw_text, len(citations))
        warnings: List[str] = []
        for rec in retrieval_records:
            for warning in rec.get("warnings") or []:
                if warning not in warnings:
                    warnings.append(warning)
        if not validation.ok:
            raise ModelError(
                "The model backend returned an empty or unusable answer."
            )
        answer_text = validation.cleaned_text
        hf_removed = 0
        if hf_n_refs is not None:
            answer_text, hf_removed = sanitize_hf_markers(answer_text, hf_n_refs)
        if validation.fabricated_citations:
            warnings.append("fabricated_citations_removed")
        if hf_removed:
            warnings.append("fabricated_hf_citations_removed")
        if validation.loop_trimmed:
            warnings.append("repetition_loop_trimmed")
        failed = [r for r in retrieval_records if r.get("status") == "error"]
        hf_grounded = bool(hf_n_refs and re.search(r"\[HF\d+\]", answer_text))
        if not citations:
            if failed:
                domains = sorted({r.get("domain") or "requested" for r in failed})
                answer_text = (
                    f"{answer_text}\n\n_Note: Knowledge retrieval failed for the "
                    f"{', '.join(domains)} domain, so this answer is not grounded in "
                    "your dataset._"
                )
            elif note_domain and not hf_grounded:
                note = uncertainty_note(False, note_domain)
                if note:
                    answer_text = f"{answer_text}\n\n_Note: {note}_"
        out_validation = validation.to_dict() if hasattr(validation, "to_dict") else {
            "ok": validation.ok,
            "issues": list(validation.issues),
            "fabricated_citations_removed": validation.fabricated_citations,
            "loop_trimmed": validation.loop_trimmed,
        }
        if hf_n_refs is not None:
            out_validation["hf_fabricated_citations_removed"] = hf_removed
        return answer_text, out_validation, warnings

    def _reasoning_summary(
        self,
        *,
        plan: Plan,
        citations: List[Dict[str, Any]],
        n_chunks: int,
        domains_used: List[str],
        retrieval_records: List[Dict[str, Any]],
        model_name: str,
        provider_name: str,
        validation: Dict[str, Any],
        steps: List[Dict[str, Any]],
        memory_used: bool,
        hf_meta: Optional[Dict[str, Any]] = None,
    ) -> str:
        parts: List[str] = []
        hf_used = bool(hf_meta and hf_meta.get("used"))
        hf_refs = len(hf_meta.get("refs") or []) if hf_used else 0
        if citations:
            dom_label = ", ".join(domains_used) if domains_used else "knowledge"
            step_note = f" across {len(steps)} step(s)" if len(steps) > 1 else ""
            parts.append(
                f"Retrieved {n_chunks} chunks from the {dom_label} domain"
                f"{'s' if len(domains_used) > 1 else ''} and grounded the answer in "
                f"{len(citations)} source(s){step_note} ({model_name})."
            )
            if hf_used:
                parts.append(
                    f"Also used {hf_refs} Hugging Face reference(s) from "
                    f"{', '.join(hf_meta.get('modules') or [])} ({model_name})."
                )
        elif hf_used:
            parts.append(
                f"Used {hf_refs} Hugging Face reference(s) from "
                f"{', '.join(hf_meta.get('modules') or [])} ({model_name}); "
                "no private knowledge-base matches were used."
            )
        else:
            parts.append(
                f"Answered from the model's general knowledge ({model_name}); "
                "no dataset matches were used."
            )
        failed_domains = sorted({
            r.get("domain") or "unknown"
            for r in retrieval_records
            if r.get("status") == "error"
        })
        if failed_domains:
            parts.append(
                "Knowledge retrieval failed for: " + ", ".join(failed_domains) + "."
            )
        elif any(r.get("status") == "degraded" for r in retrieval_records):
            parts.append("Retrieval ran in degraded mode (see warnings).")
        if plan.source == "model" or len(plan.subtasks) > 1:
            planner_meta = ""
            if plan.provider or plan.model:
                planner_meta = f", {plan.provider or '?'}/{plan.model or '?'}"
            parts.append(
                f"Plan came from the {plan.source} planner{planner_meta} "
                f"with {len(plan.subtasks)} subtask(s)."
            )
        if plan.source == "fallback":
            parts.append(
                "Planner fallback: " + (plan.error or "planner output was not usable") + "."
            )
        if len(steps) > 1:
            ok_steps = sum(1 for s in steps if s.get("status") == "ok")
            parts.append(f"Executed {ok_steps}/{len(steps)} planned steps.")
        issues = list(validation.get("issues") or [])
        contradictions = validation.get("contradictions") or []
        missing = validation.get("missing_information") or []
        for item in contradictions:
            issues.append(f"possible numeric conflict ({item})")
        for item in missing:
            issues.append(item)
        if issues:
            parts.append("Validation: " + "; ".join(issues) + ".")
        if provider_name:
            parts.append(f"Provider: {provider_name}.")
        if memory_used:
            parts.append("Conversation/memory context was applied.")
        return " ".join(parts)

    # ------------------------------------------------------------------ single step
    async def _run_single(
        self,
        question: str,
        *,
        plan: Plan,
        sub_domain: Optional[str],
        use_retrieval: bool,
        history: List[Dict[str, Any]],
        summary: str,
        memory_context: str,
        profile: Any,
        provider: Optional[str],
        emit: Optional[Emit],
        stream: bool,
        make_meta: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]],
        tenant: str = "default",
        hf_context: str = "",
        hf_meta: Optional[Dict[str, Any]] = None,
    ) -> OrchestrationResult:
        hf_meta = dict(hf_meta or {})
        hf_n_refs = len(hf_meta.get("refs") or []) if hf_meta else 0
        hf_used = bool(hf_meta.get("used") and hf_n_refs > 0)
        retrieval = None
        attempted = bool(use_retrieval and sub_domain and self.retriever is not None)
        if attempted:
            retrieval = self.retriever.retrieve(question, sub_domain, tenant=tenant)
        citations = [c.to_dict() for c in retrieval.citations] if retrieval else []
        record = self._retrieval_record(retrieval, sub_domain, attempted)
        retrieval_records = [record] if record else []
        has_sources = bool(retrieval and retrieval.has_results)
        display_domain = sub_domain or "general"

        if emit is not None and make_meta is not None:
            await emit(make_meta({
                "domain": display_domain,
                "citations": citations,
                "retrieval_performed": has_sources,
                "retrieval": record,
            }))

        system = self._system_prompt(profile, memory_context, summary)
        context = retrieval.context if retrieval else ""
        messages = build_messages(system, history, question, context, domain=sub_domain,
                                  hf_context=hf_context)
        request = GenerationRequest(
            messages=messages,
            config=profile.generation_config(),
            stream=stream,
        )

        attempts = 1
        usage: Dict[str, Any] = {}
        if stream:
            parts: List[str] = []
            async for token in self.router.chat_stream(request, provider=provider):
                parts.append(token)
                if len(parts) % 8 == 0 and len("".join(parts)) > 200:
                    joined = "".join(parts)
                    cleaned = clean_repetition(joined)
                    if cleaned != joined.strip():
                        parts = [cleaned]
                        break
                if emit is not None:
                    await emit({"type": "token", "text": token})
            provider_obj = self.router.last_provider or self.router._active
            provider_name = provider_obj.name if provider_obj is not None else ""
            model_name = ""
            if provider_obj is not None:
                model_name = getattr(provider_obj, "last_model", "") or provider_obj.model
            raw_text = "".join(parts)
        else:
            response, attempts = await self._chat_with_retries(request, provider)
            provider_obj = self.router.last_provider or self.router._active
            provider_name = response.provider or (
                provider_obj.name if provider_obj is not None else ""
            )
            model_name = response.model or (
                provider_obj.model if provider_obj is not None else ""
            )
            raw_text = response.text or ""
            usage = response.usage or {}

        answer_text, validation, warnings = self._finalize_answer(
            raw_text, citations, sub_domain, retrieval_records,
            hf_n_refs=hf_n_refs if hf_meta else None,
        )
        if hf_meta.get("errors"):
            validation["hf_errors"] = list(hf_meta["errors"])[:5]
            validation["hf_used"] = hf_used
        citations = select_cited_citations(answer_text, citations)
        validation["steps_attempted"] = 1

        steps = [{
            "index": 1,
            "title": plan.subtasks[0].title if plan.subtasks else "Answer the question",
            "domain": sub_domain,
            "status": "ok",
            "provider": provider_name,
            "model": model_name,
            "attempts": attempts,
            "retrieval": {
                "status": record["status"],
                "has_results": record["has_results"],
                "chunks": record["chunks"],
            },
        }]
        n_chunks = len(retrieval.chunks) if retrieval else 0
        domains_used = [sub_domain] if (sub_domain and citations) else []
        validation["planned"] = 0
        reasoning = self._reasoning_summary(
            plan=plan,
            citations=citations,
            n_chunks=n_chunks,
            domains_used=domains_used,
            retrieval_records=retrieval_records,
            model_name=model_name,
            provider_name=provider_name,
            validation=validation,
            steps=steps,
            memory_used=bool(memory_context),
            hf_meta=hf_meta,
        )
        degraded = bool(
            record.get("degraded")
            or record.get("status") in ("degraded", "error")
            or warnings
            or validation.get("issues")
            or hf_meta.get("errors")
        )
        return OrchestrationResult(
            answer=answer_text,
            citations=citations,
            domain=display_domain,
            retrieval_performed=has_sources,
            retrieval_records=retrieval_records,
            reasoning=reasoning,
            model=model_name,
            provider=provider_name,
            usage=usage,
            plan=plan.to_dict(),
            steps=steps,
            validation=validation,
            warnings=warnings,
            degraded=degraded,
            hf_meta=hf_meta,
            hf_context=hf_context,
        )

    # ------------------------------------------------------------------ multi-step
    async def _run_multi(
        self,
        question: str,
        *,
        plan: Plan,
        explicit_domain: Optional[str],
        select_domain: DomainSelector,
        history: List[Dict[str, Any]],
        summary: str,
        memory_context: str,
        profile: Any,
        provider: Optional[str],
        emit: Optional[Emit],
        stream: bool,
        make_meta: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]],
        tenant: str = "default",
        hf_context: str = "",
        hf_meta: Optional[Dict[str, Any]] = None,
    ) -> OrchestrationResult:
        hf_meta = dict(hf_meta or {})
        hf_n_refs = len(hf_meta.get("refs") or []) if hf_meta else 0
        hf_used = bool(hf_meta.get("used") and hf_n_refs > 0)
        retrieval_records: List[Dict[str, Any]] = []
        evidence: List[Dict[str, Any]] = []  # chunk dicts + "_domain"
        evidence_ids: Dict[str, int] = {}
        steps: List[Dict[str, Any]] = []
        step_outputs: List[str] = []
        findings: List[str] = []
        step_config = self._step_config(profile)
        step_system_base = self._system_prompt(profile, memory_context, summary)

        for index, sub in enumerate(plan.subtasks, 1):
            if explicit_domain:
                sub_domain = explicit_domain
            else:
                sub_domain = sub.domain or plan.domain or select_domain(sub.instruction, None)
                if sub_domain not in getattr(self.settings, "domains", ()):
                    sub_domain = None
            use_retrieval = bool(sub.use_retrieval and sub_domain and self.retriever is not None)
            retrieval = None
            if use_retrieval:
                retrieval = self.retriever.retrieve(sub.instruction, sub_domain, tenant=tenant)
            record = self._retrieval_record(retrieval, sub_domain, use_retrieval)
            retrieval_records.append(record)
            if retrieval and retrieval.has_results:
                for chunk in retrieval.chunks:
                    cid = chunk.get("id") or f"{sub_domain}:{chunk.get('source')}:{chunk.get('chunk_index')}"
                    if cid not in evidence_ids:
                        evidence_ids[cid] = len(evidence) + 1
                        evidence.append({**chunk, "_domain": sub_domain})

            step_system = (
                "You are solving one step of a larger question. Answer only this step "
                "concisely and factually. Do not reveal chain-of-thought. If sources are "
                "provided, rely on them and cite them; if they do not establish the answer, "
                "say so.\n\n" + step_system_base
            )
            step_context = retrieval.context if retrieval else ""
            step_messages = build_messages(
                step_system, [], sub.instruction, step_context, domain=sub_domain,
                hf_context=hf_context,
            )
            step_request = GenerationRequest(
                messages=step_messages, config=step_config, stream=False
            )
            step_entry: Dict[str, Any] = {
                "index": index,
                "title": sub.title,
                "domain": sub_domain,
                "status": "ok",
                "provider": "",
                "model": "",
                "attempts": 0,
                "retrieval": {
                    "status": record["status"],
                    "has_results": record["has_results"],
                    "chunks": record["chunks"],
                },
            }
            try:
                response, attempts = await self._chat_with_retries(step_request, provider)
                step_entry["attempts"] = attempts
                step_entry["provider"] = response.provider or ""
                step_entry["model"] = response.model or ""
                # Strip local [S#] markers: evidence is renumbered globally below.
                step_validation = validate_answer(response.text or "", 0)
                output = step_validation.cleaned_text if step_validation.ok else ""
                if not output.strip():
                    step_entry["status"] = "empty"
                    step_entry["error"] = "step returned no usable text"
                else:
                    step_outputs.append(output)
                    findings.append(
                        f"{index}. {sub.title}: {output[:1000]}"
                    )
                    step_entry["output"] = output[:800]
            except ModelError as exc:
                step_entry["status"] = "error"
                step_entry["error"] = str(exc)[:300]
            steps.append(step_entry)

        successful = [s for s in steps if s.get("status") == "ok"]
        if not successful:
            details = "; ".join(
                f"step {s['index']}: {s.get('error') or 'failed'}" for s in steps
            )
            raise ModelError(f"All reasoning steps failed: {details[:400]}")

        # Global citations for every deduplicated evidence chunk.
        citations: List[Dict[str, Any]] = []
        for idx, chunk in enumerate(evidence, 1):
            source = chunk.get("source") or "unknown"
            citations.append(Citation(
                source=source,
                domain=chunk.get("_domain") or "",
                chunk_index=int(chunk.get("chunk_index", 0)),
                score=float(chunk.get("score", 0.0)),
                preview=(chunk.get("content") or "")[:160].replace("\n", " "),
                version=int(chunk.get("version", 1) or 1),
            ).to_dict())

        attempted_domains = [
            r.get("domain") for r in retrieval_records
            if r.get("attempted") and r.get("domain")
        ]
        domains_used = sorted({
            r.get("domain") for r in retrieval_records
            if r.get("has_results") and r.get("domain")
        })
        if explicit_domain:
            display_domain = explicit_domain
        elif len(domains_used) == 1:
            display_domain = domains_used[0]
        elif len(domains_used) > 1:
            display_domain = "+".join(domains_used)
        elif attempted_domains and len(set(attempted_domains)) == 1:
            display_domain = attempted_domains[0]
        elif plan.domain:
            display_domain = plan.domain
        else:
            display_domain = "general"
        note_domain = display_domain if display_domain != "general" else (
            attempted_domains[0] if len(set(attempted_domains)) == 1 else None
        )
        has_sources = bool(evidence)

        if emit is not None and make_meta is not None:
            await emit(make_meta({
                "domain": display_domain,
                "citations": citations,
                "retrieval_performed": has_sources,
                "retrieval": {
                    "attempted": bool(attempted_domains),
                    "records": retrieval_records,
                },
            }))

        # Deterministic validation between steps and synthesis.
        contradictions = detect_contradictions(step_outputs)
        missing_information = detect_missing_information(
            question, plan.needs_retrieval, retrieval_records, has_sources
        )

        context_blocks = []
        for idx, chunk in enumerate(evidence, 1):
            context_blocks.append(
                f"[S{idx}] ({chunk.get('source') or 'unknown'})\n"
                f"{(chunk.get('content') or '').strip()}"
            )
        global_context = "\n\n".join(context_blocks)

        findings_text = "\n".join(findings)[:6000]
        synthesis_system = self._system_prompt(profile, memory_context, summary)
        extra: List[str] = []
        if findings_text:
            extra.append(
                "Intermediate findings from planned subtasks (citation markers were "
                "removed from these notes). Use them to answer the original question, "
                "and cite ONLY the numbered [S#] sources listed under Retrieved "
                "sources:\n" + findings_text
            )
        if contradictions:
            extra.append(
                "Validation notice - possible conflicting numbers between subtasks: "
                + "; ".join(contradictions)
                + ". Resolve the conflict using the sources, or mention the uncertainty."
            )
        if missing_information:
            extra.append(
                "Validation notice: " + "; ".join(missing_information)
                + ". Do not guess; state clearly when the sources do not establish the answer."
            )
        if extra:
            synthesis_system = synthesis_system + "\n\n" + "\n\n".join(extra)

        messages = build_messages(
            synthesis_system, history, question, global_context,
            domain=explicit_domain, hf_context=hf_context,
        )
        request = GenerationRequest(
            messages=messages,
            config=profile.generation_config(),
            stream=stream,
        )
        usage: Dict[str, Any] = {}
        synthesis_attempts = 1
        if stream:
            parts: List[str] = []
            async for token in self.router.chat_stream(request, provider=provider):
                parts.append(token)
                if len(parts) % 8 == 0 and len("".join(parts)) > 200:
                    joined = "".join(parts)
                    cleaned = clean_repetition(joined)
                    if cleaned != joined.strip():
                        parts = [cleaned]
                        break
                if emit is not None:
                    await emit({"type": "token", "text": token})
            provider_obj = self.router.last_provider or self.router._active
            provider_name = provider_obj.name if provider_obj is not None else ""
            model_name = ""
            if provider_obj is not None:
                model_name = getattr(provider_obj, "last_model", "") or provider_obj.model
            raw_text = "".join(parts)
        else:
            response, synthesis_attempts = await self._chat_with_retries(request, provider)
            provider_obj = self.router.last_provider or self.router._active
            provider_name = response.provider or (
                provider_obj.name if provider_obj is not None else ""
            )
            model_name = response.model or (
                provider_obj.model if provider_obj is not None else ""
            )
            raw_text = response.text or ""
            usage = response.usage or {}

        fallback_used = False
        try:
            answer_text, validation, warnings = self._finalize_answer(
                raw_text, citations, note_domain, retrieval_records,
                hf_n_refs=hf_n_refs if hf_meta else None,
            )
        except ModelError:
            # Synthesis returned nothing usable: use the step findings honestly.
            if not step_outputs:
                raise
            joined = "\n\n".join(step_outputs)
            answer_text, validation, warnings = self._finalize_answer(
                joined, citations, note_domain, retrieval_records,
                hf_n_refs=hf_n_refs if hf_meta else None,
            )
            validation["issues"] = list(validation.get("issues") or []) + [
                "synthesis_empty_used_step_findings"
            ]
            warnings.append("synthesis_empty_used_step_findings")
            fallback_used = True
        if hf_meta.get("errors"):
            validation["hf_errors"] = list(hf_meta["errors"])[:5]
            validation["hf_used"] = hf_used

        validation["contradictions"] = contradictions
        validation["missing_information"] = missing_information
        citations = select_cited_citations(answer_text, citations)
        validation["step_errors"] = [
            {"index": s["index"], "title": s["title"], "error": s.get("error")}
            for s in steps if s.get("status") != "ok"
        ]
        validation["synthesis_attempts"] = synthesis_attempts
        validation["fallback_used"] = fallback_used

        n_chunks = len(evidence)
        reasoning = self._reasoning_summary(
            plan=plan,
            citations=citations,
            n_chunks=n_chunks,
            domains_used=domains_used,
            retrieval_records=retrieval_records,
            model_name=model_name,
            provider_name=provider_name,
            validation=validation,
            steps=steps,
            memory_used=bool(memory_context),
            hf_meta=hf_meta,
        )
        all_warnings = list(warnings)
        for rec in retrieval_records:
            for warning in rec.get("warnings") or []:
                if warning not in all_warnings:
                    all_warnings.append(warning)
        degraded = bool(
            any(r.get("degraded") or r.get("status") in ("degraded", "error")
                for r in retrieval_records)
            or any(s.get("status") != "ok" for s in steps)
            or all_warnings
            or contradictions
            or missing_information
            or validation.get("issues")
            or hf_meta.get("errors")
        )
        return OrchestrationResult(
            answer=answer_text,
            citations=citations,
            domain=display_domain,
            retrieval_performed=has_sources,
            retrieval_records=retrieval_records,
            reasoning=reasoning,
            model=model_name,
            provider=provider_name,
            usage=usage,
            plan=plan.to_dict(),
            steps=steps,
            validation=validation,
            warnings=all_warnings,
            degraded=degraded,
            hf_meta=hf_meta,
            hf_context=hf_context,
        )

    # ------------------------------------------------------------------ entry point
    async def run(
        self,
        question: str,
        *,
        domain: Optional[str],
        explicit_domain: Optional[str] = None,
        select_domain: DomainSelector,
        history: Optional[List[Dict[str, Any]]] = None,
        summary: str = "",
        memory_context: str = "",
        profile: Any = None,
        provider: Optional[str] = None,
        emit: Optional[Emit] = None,
        stream: bool = False,
        make_meta: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
        tenant: str = "default",
        hf_context: str = "",
        hf_meta: Optional[Dict[str, Any]] = None,
    ) -> OrchestrationResult:
        from models.registry.profiles import get_profile

        if profile is None:
            profile = get_profile(getattr(self.settings, "default_profile", "general"))
        history = history or []
        explicit = explicit_domain if explicit_domain in getattr(self.settings, "domains", ()) else None

        mode = getattr(self.settings, "reasoning_mode", "auto")
        if should_plan(question, profile, mode):
            plan = await self.planner.plan(
                question, explicit or domain, provider=provider, history_summary=summary
            )
        else:
            plan = Plan(
                source="direct",
                intent="answer",
                complexity="simple",
                needs_retrieval=bool(domain),
                domain=explicit or domain,
                subtasks=[Subtask(
                    title="Answer the question",
                    instruction=question,
                    domain=explicit or domain,
                    use_retrieval=bool(domain),
                )],
            )

        if len(plan.subtasks) == 1:
            sub = plan.subtasks[0]
            if explicit:
                sub_domain = explicit
            elif plan.source == "model":
                sub_domain = sub.domain or plan.domain or domain or select_domain(question, None)
                if sub_domain not in getattr(self.settings, "domains", ()):
                    sub_domain = None
            else:
                sub_domain = domain
            if plan.source == "model" and not sub.use_retrieval:
                use_retrieval = False
            else:
                use_retrieval = bool(sub_domain)
            return await self._run_single(
                question,
                plan=plan,
                sub_domain=sub_domain,
                use_retrieval=use_retrieval,
                history=history,
                summary=summary,
                memory_context=memory_context,
                profile=profile,
                provider=provider,
                emit=emit,
                stream=stream,
                make_meta=make_meta,
                tenant=tenant,
                hf_context=hf_context,
                hf_meta=hf_meta,
            )

        return await self._run_multi(
            question,
            plan=plan,
            explicit_domain=explicit,
            select_domain=select_domain,
            history=history,
            summary=summary,
            memory_context=memory_context,
            profile=profile,
            provider=provider,
            emit=emit,
            stream=stream,
            make_meta=make_meta,
            tenant=tenant,
            hf_context=hf_context,
            hf_meta=hf_meta,
        )
