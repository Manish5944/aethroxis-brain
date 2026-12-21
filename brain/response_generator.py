"""
Aethroxis Brain - response utilities

Prompt assembly and honest response shaping. No fake chain-of-thought:
the reasoning summary describes what the system actually did (retrieval,
sources used, model backend).
"""
from __future__ import annotations

import re
from typing import Any, Dict, List

SYSTEM_PROMPT = """You are Aethroxis Brain, a precise assistant that answers from the user's private knowledge bases.

Rules:
- When "Retrieved sources" are included, answer from them and cite each source used inline as [S1], [S2], etc. If the sources contain the answer, use them; do not claim the dataset lacks it.
- Only if the retrieved sources do not contain the answer, say clearly: "The available dataset does not establish this answer." Then you may add general knowledge, clearly labelled as general knowledge.
- Never cite a source that is not listed under "Retrieved sources".
- When no sources are provided, answer from general knowledge.
- Answer in the same language as the question (Hindi for Hindi questions, English for English questions).
- Be concise and structured. Use markdown, and fenced code blocks for code.
- Do not reveal internal chain-of-thought or add a reasoning section; the system reports the reasoning summary separately."""


def is_hindi(text: str) -> bool:
    return any("\u0900" <= ch <= "\u097f" for ch in text)


def build_messages(system_prompt: str, history: List[Dict[str, Any]], question: str,
                   context: str = "", max_context_chars: int = 12000) -> List[Dict[str, str]]:
    messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
    for msg in history:
        if msg.get("role") in ("user", "assistant"):
            messages.append({"role": msg["role"], "content": msg["content"]})

    language = "Hindi (हिन्दी)" if is_hindi(question) else "English"
    if context:
        # Sources first, question last: small local models follow this layout
        # noticeably better than question-first prompts.
        user_content = (
            f"Retrieved sources (cite as [S1], [S2]...):\n{context[:max_context_chars]}\n\n"
            f"Question: {question}\n"
            f"Answer in {language}. Ground the answer in the retrieved sources above and cite [S#] where used."
        )
    else:
        user_content = (
            f"Question: {question}\n"
            f"Answer in {language}. No retrieved sources were found."
        )
    messages.append({"role": "user", "content": user_content})
    return messages


def uncertainty_note(retrieved: bool, domain: str) -> str:
    if retrieved:
        return ""
    if domain:
        return (
            f"No matching documents were found in the {domain} knowledge domain, "
            "so this answer is not grounded in your dataset."
        )
    return ""


_CITATION_RE = re.compile(r"[ \t]*\[S(\d+)\]")


def sanitize_citation_markers(text: str, n_sources: int) -> str:
    """Remove inline [S#] markers that do not refer to a real retrieved chunk.

    This is the deterministic half of "never fabricate citations": even if the
    model invents [S7] or cites [S1] when no source was retrieved, the marker
    is stripped before the answer is returned or stored.
    """
    removed = False

    def repl(match: "re.Match[str]") -> str:
        nonlocal removed
        idx = int(match.group(1))
        if 1 <= idx <= n_sources:
            return match.group(0)
        removed = True
        return ""

    out = _CITATION_RE.sub(repl, text)
    if removed:
        out = re.sub(r"[ \t]+([.,;:!?])", r"\1", out)
        out = re.sub(r"[ \t]{2,}", " ", out)
    return out.strip()


_SENTENCE_END = re.compile(r"[.!?।\n]")


def clean_repetition(text: str, min_unit_chars: int = 12, min_repeats: int = 3,
                     max_period: int = 40) -> str:
    """Cut degenerate decoding loops (the same phrase repeated over and over).

    Small local models occasionally fall into a repetition loop. Instead of
    returning hundreds of repeated tokens, the answer is truncated before the
    loop and trimmed back to the last complete sentence.
    """
    text = (text or "").strip()
    words = text.split()
    n = len(words)
    if n < 8:
        return text

    for start in range(n):
        max_period_here = min(max_period, (n - start) // 2)
        for period in range(1, max_period_here + 1):
            unit = words[start:start + period]
            if period == 1:
                if len(unit[0]) < 3:
                    continue
                required = 8
            else:
                if sum(len(w) for w in unit) + period - 1 < min_unit_chars:
                    continue
                required = min_repeats
            reps = 1
            j = start + period
            while j + period <= n and words[j:j + period] == unit:
                reps += 1
                j += period
            if reps >= required:
                cut = " ".join(words[:start + period])
                ends = list(_SENTENCE_END.finditer(cut))
                if ends and ends[-1].end() < len(cut):
                    cut = cut[:ends[-1].end()]
                return cut.strip()
    return text
