"""Data structures for model-driven reasoning orchestration.

A plan contains only structured task descriptions (no hidden chain-of-thought):
intent, complexity, retrieval need, optional domain and bounded subtasks.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class Subtask:
    title: str
    instruction: str
    domain: Optional[str] = None
    use_retrieval: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "title": self.title,
            "domain": self.domain,
            "use_retrieval": self.use_retrieval,
        }


@dataclass
class Plan:
    source: str = "direct"            # direct | model | fallback
    intent: str = "answer"
    complexity: str = "simple"        # simple | multi_step
    needs_retrieval: bool = False
    domain: Optional[str] = None
    subtasks: List[Subtask] = field(default_factory=list)
    notes: str = ""
    provider: str = ""
    model: str = ""
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source": self.source,
            "intent": self.intent,
            "complexity": self.complexity,
            "needs_retrieval": self.needs_retrieval,
            "domain": self.domain,
            "subtasks": [s.to_dict() for s in self.subtasks],
            "provider": self.provider or None,
            "model": self.model or None,
            "error": self.error,
        }
