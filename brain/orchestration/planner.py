"""Model-driven planner.

The language model itself produces a small structured plan (JSON). If the
model is unavailable or returns unusable output, a deterministic single-step
fallback plan is used and labelled honestly as ``source="fallback"``. The
planner never asks for or stores chain-of-thought - only task descriptions.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from brain.core.config_manager import Settings
from brain.orchestration.schemas import Plan, Subtask
from models.inference.model_provider import GenerationConfig, GenerationRequest

logger = logging.getLogger(__name__)

_PLAN_GUIDANCE = (
    "You are the planning component of Aethroxis Brain. Decide how to answer the "
    "user's question. Do NOT answer the question and do NOT reveal chain-of-thought "
    "or explanations. Output ONLY one JSON object matching this schema:\n"
    '{{"intent": "answer|lookup|compare|procedure|code|code_edit|security", '
    '"complexity": "simple|multi_step", "needs_retrieval": true|false, '
    '"domain": "coding|code_editing|cybersecurity"|null, '
    '"subtasks": [{{"title": "short label", "instruction": "self-contained question '
    'for another model", "domain": "coding|code_editing|cybersecurity"|null, '
    '"use_retrieval": true|false}}], "notes": "optional short note"}}\n'
    "Rules: use at most {max_subtasks} subtasks; split only when the question truly "
    "needs multiple independent parts; keep each instruction self-contained; never "
    "invent facts. Reply with JSON only."
)


def should_plan(question: str, profile: Any, mode: Optional[str]) -> bool:
    """Decide whether to ask the model for a structured plan."""
    mode = (mode or "auto").strip().lower()
    if mode == "off":
        return False
    if mode == "always":
        return True
    if getattr(profile, "planning_hint", "auto") == "always" or getattr(profile, "name", "") == "reasoning":
        return True
    q = (question or "").strip()
    low = q.lower()
    if len(q) >= 220:
        return True
    if q.count("?") >= 2:
        return True
    if re.search(r"\b(compare|contrast|difference between|pros and cons|trade-?offs?|step[- ]by[- ]step)\b", low):
        return True
    bullet_lines = [
        line for line in q.splitlines()
        if re.match(r"^\s*(?:[-*]|\d+[.)])\s+\S", line)
    ]
    if len(bullet_lines) >= 2:
        return True
    if re.search(r"\b(first|start by)\b.*\b(then|next|after that|finally)\b", low, re.S):
        return True
    if re.search(r"\b(analy[sz]e|evaluate|investigate|root cause|design a|plan a|audit)\b", low) and len(q) > 50:
        return True
    if re.search(r"\band (also|then)\b", low) and len(q) > 60:
        return True
    return False


def _short_title(text: str, limit: int = 70) -> str:
    clean = re.sub(r"\s+", " ", (text or "").strip())
    if len(clean) <= limit:
        return clean or "Answer the question"
    return clean[: limit - 1].rstrip() + "…"


def _extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    """Extract the first valid JSON object from a model reply."""
    raw = (text or "").strip()
    if not raw:
        return None
    raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.IGNORECASE)
    raw = re.sub(r"\s*```$", "", raw)
    candidates: List[str] = [raw]
    first, last = raw.find("{"), raw.rfind("}")
    if first != -1 and last > first:
        candidates.append(raw[first:last + 1])
    for candidate in candidates:
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    # Balanced-brace scan for a JSON object embedded in prose.
    starts = [i for i, ch in enumerate(raw) if ch == "{"]
    for start in starts[:10]:
        depth = 0
        in_str = False
        escape = False
        for i in range(start, min(len(raw), start + 8000)):
            ch = raw[i]
            if in_str:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(raw[start:i + 1])
                        if isinstance(obj, dict):
                            return obj
                    except json.JSONDecodeError:
                        pass
                    break
    return None


def _coerce_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("true", "yes", "1", "on"):
            return True
        if low in ("false", "no", "0", "off"):
            return False
    return default


def fallback_plan(question: str, domain: Optional[str], reason: Optional[str] = None) -> Plan:
    use_retrieval = bool(domain)
    return Plan(
        source="fallback",
        intent="answer",
        complexity="simple",
        needs_retrieval=use_retrieval,
        domain=domain,
        subtasks=[Subtask(
            title=_short_title(question),
            instruction=question.strip(),
            domain=domain,
            use_retrieval=use_retrieval,
        )],
        notes="",
        error=reason,
    )


class ModelPlanner:
    def __init__(self, router, settings: Settings):
        self.router = router
        self.settings = settings

    def _config(self) -> GenerationConfig:
        return GenerationConfig(
            max_tokens=max(96, min(int(self.settings.planning_max_tokens), 400)),
            temperature=0.0,
            top_p=0.9,
            frequency_penalty=0.0,
            presence_penalty=0.0,
            repeat_penalty=1.05,
        )

    def _messages(self, question: str, domain: Optional[str],
                  history_summary: str = "") -> List[Dict[str, str]]:
        allowed = [d for d in self.settings.domains]
        max_subtasks = max(1, min(int(self.settings.max_subtasks), 5))
        system = _PLAN_GUIDANCE.format(max_subtasks=max_subtasks)
        parts = [f"Allowed domains: {', '.join(allowed) or '(none)'}",
                 f"Suggested domain from hints: {domain or 'none'}"]
        if history_summary:
            parts.append("Conversation memory: " + history_summary[:500])
        parts.append("User question:\n" + question.strip()[:4000])
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": "\n".join(parts)},
        ]

    def _parse(self, data: Dict[str, Any], question: str, domain: Optional[str],
               provider: str, model: str) -> Plan:
        allowed = set(self.settings.domains)
        max_subtasks = max(1, min(int(self.settings.max_subtasks), 5))
        intent_raw = str(data.get("intent") or "answer").strip().lower()
        intent = re.sub(r"[^a-z_]", "", intent_raw)[:32] or "answer"
        plan_domain = str(data.get("domain") or "").strip().lower()
        plan_domain = plan_domain if plan_domain in allowed else None
        raw_subtasks = data.get("subtasks")
        subtasks: List[Subtask] = []
        if isinstance(raw_subtasks, list):
            for item in raw_subtasks[:max_subtasks]:
                if not isinstance(item, dict):
                    continue
                instruction = str(item.get("instruction") or "").strip()
                if not instruction:
                    continue
                title = str(item.get("title") or "").strip()
                sub_domain = str(item.get("domain") or "").strip().lower()
                sub_domain = sub_domain if sub_domain in allowed else None
                use_retrieval = _coerce_bool(item.get("use_retrieval"), True)
                subtasks.append(Subtask(
                    title=_short_title(title or instruction),
                    instruction=instruction[:2000],
                    domain=sub_domain,
                    use_retrieval=use_retrieval,
                ))
        if not subtasks:
            fb = fallback_plan(question, domain, "planner returned no usable subtasks")
            fb.provider, fb.model = provider, model
            return fb
        needs_retrieval = _coerce_bool(data.get("needs_retrieval"), any(s.use_retrieval for s in subtasks))
        complexity_raw = str(data.get("complexity") or "").strip().lower()
        complexity = "multi_step" if len(subtasks) > 1 else (
            "multi_step" if complexity_raw == "multi_step" else "simple"
        )
        notes = str(data.get("notes") or "").strip()[:300]
        return Plan(
            source="model",
            intent=intent,
            complexity=complexity,
            needs_retrieval=needs_retrieval,
            domain=plan_domain,
            subtasks=subtasks,
            notes=notes,
            provider=provider,
            model=model,
        )

    async def plan(self, question: str, domain: Optional[str], provider: Optional[str] = None,
                   history_summary: str = "") -> Plan:
        request = GenerationRequest(
            messages=self._messages(question, domain, history_summary),
            config=self._config(),
        )
        t0 = time.time()
        try:
            timeout = max(1.0, float(self.settings.planning_timeout_seconds))
            response = await asyncio.wait_for(
                self.router.chat(request, provider=provider), timeout=timeout
            )
        except asyncio.TimeoutError:
            logger.warning("model planner timed out after %.1fs", time.time() - t0)
            return fallback_plan(question, domain, "planner timed out")
        except Exception as exc:  # noqa: BLE001
            logger.warning("model planner failed: %s", type(exc).__name__)
            return fallback_plan(question, domain, f"planner unavailable: {type(exc).__name__}")
        parsed = _extract_json_object(response.text)
        if parsed is None:
            return fallback_plan(question, domain, "planner output was not valid JSON")
        result = self._parse(
            parsed, question, domain,
            provider=response.provider or "",
            model=response.model or "",
        )
        return result
