"""
Aethroxis Brain - conversation engine

Full pipeline: question -> domain selection -> retrieval -> prompt ->
model generation (streaming or not) -> citations -> persisted messages.

Reasoning is not simulated: the summary reports what actually happened.
"""
from __future__ import annotations

import logging
from typing import Any, AsyncGenerator, Dict, Optional, Tuple

from brain.model_router import ModelRouter
from brain.response_generator import (
    SYSTEM_PROMPT,
    build_messages,
    clean_repetition,
    is_hindi,
    sanitize_citation_markers,
    uncertainty_note,
)
from knowledge.metadata_store import MetadataStore
from knowledge.retrieval import Retriever
from models.inference.model_provider import GenerationConfig, GenerationRequest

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
                 metadata: MetadataStore, settings):
        self.router = router
        self.retriever = retriever
        self.metadata = metadata
        self.settings = settings

    def _generation_config(self) -> GenerationConfig:
        """Sampling tuned for small local models: concise, low-temperature,
        with mild repetition penalties (the loop guard is the safety net)."""
        return GenerationConfig(
            max_tokens=512,
            temperature=0.2,
            top_p=0.9,
            frequency_penalty=0.2,
            presence_penalty=0.2,
            repeat_penalty=1.1,
        )

    # ---------------- helpers ----------------
    def select_domain(self, question: str, explicit: Optional[str]) -> Optional[str]:
        if explicit:
            return explicit if explicit in self.settings.domains else None
        q = question.lower()
        scores = {d: sum(1 for kw in kws if kw in q) for d, kws in DOMAIN_KEYWORDS.items()}
        best = max(scores, key=scores.get)
        return best if scores[best] > 0 else None

    def _history(self, conversation_id: Optional[str]) -> list:
        if not conversation_id:
            return []
        return self.metadata.get_messages(conversation_id, limit=self.settings.max_history_messages)

    def _ensure_conversation(self, conversation_id: Optional[str], question: str) -> str:
        if conversation_id and self.metadata.conversation_exists(conversation_id):
            return conversation_id
        title = question.strip()[:60] or "New chat"
        return self.metadata.create_conversation(title)

    def _reasoning_summary(self, retrieval, domain: Optional[str], model_name: str) -> str:
        if retrieval and retrieval.has_results:
            n = len(retrieval.citations)
            return (
                f"Retrieved {len(retrieval.chunks)} chunks from the {domain} domain "
                f"and grounded the answer in {n} source(s) ({model_name})."
            )
        return f"Answered from the model's general knowledge ({model_name}); no dataset matches were used."

    # ---------------- non-streaming ----------------
    async def answer(self, question: str, domain: Optional[str] = None,
                     conversation_id: Optional[str] = None) -> Dict[str, Any]:
        conv_id = self._ensure_conversation(conversation_id, question)
        selected = self.select_domain(question, domain)

        retrieval = None
        if selected:
            retrieval = self.retriever.retrieve(question, selected)

        history = self._history(conv_id)
        context = retrieval.context if retrieval else ""
        messages = build_messages(SYSTEM_PROMPT, history, question, context)

        request = GenerationRequest(
            messages=messages,
            config=self._generation_config(),
        )
        response = await self.router.chat(request)

        citations = [c.to_dict() for c in retrieval.citations] if retrieval else []
        note = uncertainty_note(bool(retrieval and retrieval.has_results), selected or "")
        answer_text = sanitize_citation_markers(
            clean_repetition(response.text), len(citations)
        )
        if note:
            answer_text = f"{answer_text}\n\n_Note: {note}_"

        self.metadata.add_message(conv_id, "user", question)
        self.metadata.add_message(conv_id, "assistant", answer_text, citations)
        self.metadata.touch_conversation(conv_id)

        return {
            "answer": answer_text,
            "conversation_id": conv_id,
            "domain": selected or "general",
            "citations": citations,
            "retrieval_performed": bool(retrieval and retrieval.has_results),
            "reasoning": self._reasoning_summary(retrieval, selected, response.model or ""),
            "model": response.model,
            "usage": response.usage,
            "language": "hi" if is_hindi(question) else "en",
        }

    # ---------------- streaming ----------------
    async def answer_stream(self, question: str, domain: Optional[str] = None,
                            conversation_id: Optional[str] = None) -> AsyncGenerator[Dict[str, Any], None]:
        conv_id = self._ensure_conversation(conversation_id, question)
        selected = self.select_domain(question, domain)

        retrieval = None
        if selected:
            retrieval = self.retriever.retrieve(question, selected)

        citations = [c.to_dict() for c in retrieval.citations] if retrieval else []
        yield {
            "type": "meta",
            "conversation_id": conv_id,
            "domain": selected or "general",
            "citations": citations,
            "retrieval_performed": bool(retrieval and retrieval.has_results),
        }

        history = self._history(conv_id)
        messages = build_messages(SYSTEM_PROMPT, history, question, retrieval.context if retrieval else "")

        request = GenerationRequest(
            messages=messages,
            config=self._generation_config(),
            stream=True,
        )

        parts: list[str] = []
        try:
            async for token in self.router.chat_stream(request):
                parts.append(token)
                # Cheap online loop guard: stop streaming if decoding starts
                # repeating the same phrase over and over.
                if len(parts) % 8 == 0 and len("".join(parts)) > 200:
                    joined = "".join(parts)
                    cleaned = clean_repetition(joined)
                    if cleaned != joined.strip():
                        parts = [cleaned]
                        break
                yield {"type": "token", "text": token}
        except Exception as exc:  # noqa: BLE001
            logger.exception("streaming failed")
            yield {"type": "error", "detail": str(exc)}
            return

        answer_text = sanitize_citation_markers(
            clean_repetition("".join(parts)), len(citations)
        )
        note = uncertainty_note(bool(retrieval and retrieval.has_results), selected or "")
        if note:
            answer_text += f"\n\n_Note: {note}_"

        self.metadata.add_message(conv_id, "user", question)
        self.metadata.add_message(conv_id, "assistant", answer_text, citations)
        self.metadata.touch_conversation(conv_id)

        yield {
            "type": "done",
            "answer": answer_text,
            "conversation_id": conv_id,
            "citations": citations,
            "reasoning": self._reasoning_summary(
                retrieval, selected, self.router.active_model or "model"
            ),
            "model": self.router.active_model or self.settings.llm_model,
        }
