"""
Aethroxis Brain - conversation engine

Full pipeline: question -> domain routing hint -> model-driven reasoning
orchestration (optional planning, domain-isolated hybrid retrieval, model
generation, validation, synthesis) -> citations -> persisted messages and
memory update. Supports non-streaming and server-sent-event streaming.

The reasoning summary reports what actually happened (retrieval counts,
planner source, validation findings, real provider/model). There is no fake
confidence score and no hidden chain-of-thought.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any, AsyncGenerator, Dict, Optional, Tuple

from brain.model_router import ModelRouter
from brain.orchestration.orchestrator import ReasoningOrchestrator
from brain.reasoning import ReasoningEngine
from brain.response_generator import is_hindi
from knowledge.metadata_store import MetadataStore
from knowledge.retrieval import Retriever
from memory.manager import MemoryManager, summarize_messages
from models.registry.profiles import get_profile

logger = logging.getLogger(__name__)

DOMAIN_KEYWORDS = {
    "coding": [
        "code", "function", "api", "library", "python", "javascript", "typescript",
        "algorithm", "programming", "class", "import", "compile", "bug", "debug",
        "framework", "react", "node", "sql", "database", "error", "exception",
    ],
    "code_editing": [
        "refactor", "patch", "diff", "before", "after", "fix this", "edit", "change",
        "modify", "rename", "migrate", "rewrite", "improve this", "pull request",
        "commit", "merge conflict", "review",
    ],
    "cybersecurity": [
        "cve", "cwe", "vulnerability", "vulnerable", "exploit", "security", "secure",
        "xss", "csrf", "sql injection", "injection", "malware", "ransomware", "phishing",
        "remediation", "patch management", "threat", "attack", "cwe-", "cve-",
    ],
}


class ConversationEngine:
    def __init__(self, router: ModelRouter, retriever: Retriever,
                 metadata: MetadataStore, settings, memory: Optional[MemoryManager] = None,
                 hf_manager: Any = None):
        self._router = router
        self.retriever = retriever
        self.metadata = metadata
        self.settings = settings
        self.memory = memory or MemoryManager(settings)
        self.orchestrator = ReasoningOrchestrator(router, settings, retriever)
        self.reasoning = ReasoningEngine(router=router, settings=settings, retriever=retriever)
        self.hf_manager = hf_manager
        self.hf_bridge = None
        if hf_manager is not None:
            try:
                from hf_integration.brain_bridge import HFBrainBridge

                self.hf_bridge = HFBrainBridge(settings, hf_manager)
            except Exception:  # noqa: BLE001
                logger.warning("Hugging Face bridge unavailable", exc_info=True)
                self.hf_bridge = None

    # Tests swap ``engine.router`` after Runtime construction; keep the
    # orchestrator and reasoning facade pointed at the same router.
    @property
    def router(self) -> ModelRouter:
        return self._router

    @router.setter
    def router(self, value: ModelRouter) -> None:
        self._router = value
        if hasattr(self, "orchestrator") and self.orchestrator is not None:
            self.orchestrator.router = value
            self.orchestrator.planner.router = value
        if hasattr(self, "reasoning") and self.reasoning is not None:
            self.reasoning.router = value

    # ---------------- domain routing hint ----------------
    def select_domain(self, question: str, explicit: Optional[str]) -> Optional[str]:
        """Pick a knowledge domain hint (explicit wins; keywords are a routing hint)."""
        if explicit:
            return explicit if explicit in self.settings.domains else None
        q = (question or "").lower()
        scores = {d: sum(1 for kw in kws if kw in q) for d, kws in DOMAIN_KEYWORDS.items()}
        best = max(scores, key=scores.get)
        return best if scores[best] > 0 else None

    def _resolve_domain(self, question: str, domain: Optional[str], profile) -> Optional[str]:
        selected = self.select_domain(question, domain)
        if selected is None:
            suggested = getattr(profile, "suggested_domain", None)
            if suggested and suggested in self.settings.domains:
                selected = suggested
        return selected

    # ---------------- conversation / memory helpers ----------------
    def _ensure_conversation(self, conversation_id: Optional[str], question: str,
                             tenant: str, project_id: Optional[str]) -> Tuple[str, str]:
        tenant_id = tenant or "default"
        if conversation_id and self.metadata.conversation_exists(conversation_id, tenant_id):
            conv = self.metadata.get_conversation(conversation_id) or {}
            effective_project = project_id if project_id is not None else (conv.get("project_id") or "")
            if project_id is not None and project_id != (conv.get("project_id") or ""):
                self.metadata.touch_conversation(conversation_id, project_id=project_id)
            return conversation_id, effective_project
        title = (question or "").strip()[:60] or "New chat"
        cid = self.metadata.create_conversation(
            title, tenant=tenant_id, project_id=project_id or ""
        )
        return cid, project_id or ""

    def _memory_block(self, tenant: str, project_id: str, conv: Dict[str, Any],
                      working: Optional[Dict[str, Any]]) -> str:
        parts = []
        summary = (conv or {}).get("summary") or ""
        if summary:
            parts.append(summary if summary.startswith("Earlier turns summary:") else
                         "Earlier turns summary: " + summary)
        try:
            mem_ctx = self.memory.prompt_context(tenant, project_id or "")
        except Exception:  # noqa: BLE001
            logger.warning("could not load memory context", exc_info=True)
            mem_ctx = ""
        if mem_ctx:
            parts.append(mem_ctx)
        if working:
            bits = []
            for key in ("last_domain", "last_profile", "last_provider", "last_model",
                        "retrieval_status"):
                if working.get(key):
                    bits.append(f"{key}={working[key]}")
            if working.get("last_question"):
                bits.append("last_question=" + str(working["last_question"])[:160])
            if bits:
                parts.append(
                    "Working context (task state of this conversation): " + ", ".join(bits)
                )
        return "\n".join(parts)

    def _update_summary(self, conv_id: str) -> None:
        try:
            threshold = max(2, int(getattr(self.settings, "summarize_after_messages", 12)))
            count = self.metadata.get_message_count(conv_id)
            if count < threshold:
                return
            messages = self.metadata.get_messages(conv_id, limit=count + 10)
            window = max(0, int(getattr(self.settings, "max_history_messages", 16)))
            older = messages[:-window] if window and len(messages) > window else []
            if not older:
                older = messages[:-2] if len(messages) > 2 else []
            if not older:
                return
            summary = summarize_messages(older)
            if summary:
                self.metadata.update_summary(conv_id, summary, len(older))
        except Exception:  # noqa: BLE001
            logger.warning("could not update conversation summary", exc_info=True)

    # ---------------- orchestration + persistence ----------------
    async def _execute(self, question: str, *, domain: Optional[str],
                       conversation_id: Optional[str], tenant: str,
                       project_id: Optional[str], profile: Optional[str],
                       provider: Optional[str], stream: bool, emit) -> Dict[str, Any]:
        prof = get_profile(profile or getattr(self.settings, "default_profile", "general"))
        tenant_id = tenant or "default"
        conv_id, effective_project = self._ensure_conversation(
            conversation_id, question, tenant_id, project_id
        )
        conv = self.metadata.get_conversation(conv_id) or {}
        explicit = domain if domain in self.settings.domains else None
        selected = self._resolve_domain(question, domain, prof)
        history = self.metadata.get_messages(
            conv_id, limit=max(0, int(getattr(self.settings, "max_history_messages", 16)))
        )
        working = None
        try:
            working = self.memory.working.get(tenant_id, conv_id)
        except Exception:  # noqa: BLE001
            working = None
        memory_context = self._memory_block(tenant_id, effective_project, conv, working)

        # Hugging Face is optional and invoked only for HF-relevant questions.
        hf_context = ""
        hf_meta: Dict[str, Any] = {}
        if self.hf_bridge is not None:
            try:
                hf_result = await asyncio.to_thread(
                    self.hf_bridge.prepare, question, tenant=tenant_id
                )
                if isinstance(hf_result, dict):
                    hf_context = str(hf_result.get("context") or "")
                    hf_meta = dict(hf_result.get("meta") or {})
            except Exception:  # noqa: BLE001
                logger.warning("Hugging Face bridge failed", exc_info=True)
                hf_meta = {
                    "used": False,
                    "modules": [],
                    "refs": [],
                    "errors": ["HF bridge failed before producing a result"],
                    "live_discovery": False,
                    "indexed_retrieval": False,
                }

        def _hf_meta_view() -> Dict[str, Any]:
            if not hf_meta:
                return {
                    "used": False, "modules": [], "refs": [], "errors": [],
                    "live_discovery": False, "indexed_retrieval": False,
                }
            return {
                "used": bool(hf_meta.get("used")),
                "modules": list(hf_meta.get("modules") or []),
                "refs": list(hf_meta.get("refs") or []),
                "errors": list(hf_meta.get("errors") or []),
                "warnings": list(hf_meta.get("warnings") or []),
                "live_discovery": bool(hf_meta.get("live_discovery")),
                "indexed_retrieval": bool(hf_meta.get("indexed_retrieval")),
                "data_only": True,
                "untrusted": True,
            }

        def make_meta(fields: Dict[str, Any]) -> Dict[str, Any]:
            return {
                "type": "meta",
                "conversation_id": conv_id,
                "domain": fields.get("domain", selected or "general"),
                "citations": fields.get("citations", []),
                "retrieval_performed": bool(fields.get("retrieval_performed")),
                "retrieval": fields.get("retrieval"),
                "profile": prof.name,
                "provider": provider or None,
                "hf": _hf_meta_view(),
            }

        result = await self.orchestrator.run(
            question,
            domain=selected,
            explicit_domain=explicit,
            select_domain=lambda q, e: self.select_domain(q, e),
            history=history,
            summary=conv.get("summary") or "",
            memory_context=memory_context,
            profile=prof,
            provider=provider,
            emit=emit if stream else None,
            stream=stream,
            make_meta=make_meta,
            tenant=tenant_id,
            hf_context=hf_context,
            hf_meta=hf_meta,
        )

        # Persist the exchange only after a successful generation.
        self.metadata.add_message(conv_id, "user", question)
        self.metadata.add_message(conv_id, "assistant", result.answer, result.citations)
        self.metadata.touch_conversation(
            conv_id, project_id=project_id if project_id is not None else None
        )
        self._update_summary(conv_id)
        try:
            self.memory.working.update(
                tenant_id,
                conv_id,
                last_domain=result.domain,
                last_profile=prof.name,
                last_provider=result.provider,
                last_model=result.model,
                retrieval_status=result.retrieval_summary().get("status"),
                last_question=question[:200],
            )
        except Exception:  # noqa: BLE001
            logger.warning("could not update working context", exc_info=True)

        return {
            "answer": result.answer,
            "conversation_id": conv_id,
            "domain": result.domain,
            "citations": result.citations,
            "retrieval_performed": result.retrieval_performed,
            "reasoning": result.reasoning,
            "model": result.model or self.settings.llm_model,
            "provider": result.provider,
            "usage": result.usage,
            "language": "hi" if is_hindi(question) else "en",
            "profile": prof.name,
            "plan": result.plan,
            "steps": result.steps,
            "retrieval": result.retrieval_summary(),
            "validation": result.validation,
            "warnings": result.warnings,
            "degraded": result.degraded,
            "hf": _hf_meta_view(),
        }

    # ---------------- non-streaming ----------------
    async def answer(self, question: str, domain: Optional[str] = None,
                     conversation_id: Optional[str] = None, *,
                     tenant: str = "default", project_id: Optional[str] = None,
                     profile: Optional[str] = None,
                     provider: Optional[str] = None) -> Dict[str, Any]:
        return await self._execute(
            question,
            domain=domain,
            conversation_id=conversation_id,
            tenant=tenant,
            project_id=project_id,
            profile=profile,
            provider=provider,
            stream=False,
            emit=None,
        )

    # ---------------- streaming ----------------
    async def answer_stream(self, question: str, domain: Optional[str] = None,
                            conversation_id: Optional[str] = None, *,
                            tenant: str = "default", project_id: Optional[str] = None,
                            profile: Optional[str] = None,
                            provider: Optional[str] = None
                            ) -> AsyncGenerator[Dict[str, Any], None]:
        queue: "asyncio.Queue[Tuple[str, Any]]" = asyncio.Queue()

        async def emit(event: Dict[str, Any]) -> None:
            await queue.put(("event", event))

        async def runner() -> None:
            try:
                result = await self._execute(
                    question,
                    domain=domain,
                    conversation_id=conversation_id,
                    tenant=tenant,
                    project_id=project_id,
                    profile=profile,
                    provider=provider,
                    stream=True,
                    emit=emit,
                )
                await queue.put(("done", result))
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                from brain.core.exceptions import BrainError

                if isinstance(exc, BrainError):
                    await queue.put(("error", str(exc)))
                else:
                    logger.exception("streaming failed")
                    await queue.put(("error", "internal error while streaming the answer"))
            finally:
                await queue.put(("end", None))

        task = asyncio.create_task(runner())
        try:
            while True:
                kind, payload = await queue.get()
                if kind == "end":
                    break
                if kind == "event":
                    yield payload
                elif kind == "error":
                    yield {"type": "error", "detail": payload}
                    return
                elif kind == "done":
                    yield {
                        "type": "done",
                        "answer": payload["answer"],
                        "conversation_id": payload["conversation_id"],
                        "citations": payload["citations"],
                        "reasoning": payload["reasoning"],
                        "model": payload["model"],
                        "provider": payload["provider"],
                        "profile": payload["profile"],
                        "domain": payload["domain"],
                        "retrieval_performed": payload["retrieval_performed"],
                        "usage": payload["usage"],
                        "language": payload["language"],
                        "validation": payload["validation"],
                        "plan": payload["plan"],
                        "steps": payload["steps"],
                        "warnings": payload["warnings"],
                        "degraded": payload["degraded"],
                        "hf": payload.get("hf") or {
                            "used": False, "modules": [], "refs": [], "errors": [],
                            "live_discovery": False, "indexed_retrieval": False,
                        },
                    }
        finally:
            if not task.done():
                task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
