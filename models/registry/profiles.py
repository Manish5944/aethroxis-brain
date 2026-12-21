"""Aethroxis Brain - model profiles registry.

A profile is a named generation configuration (sampling limits, prompt
addendum, suggested knowledge domain) applied on top of whatever provider and
model is actually configured. Profiles never pretend that a capability or
model exists: the response always reports the real provider and model.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from models.inference.model_provider import GenerationConfig


@dataclass(frozen=True)
class ModelProfile:
    name: str
    description: str
    max_tokens: int = 512
    temperature: float = 0.2
    top_p: float = 0.9
    frequency_penalty: Optional[float] = 0.2
    presence_penalty: Optional[float] = 0.2
    repeat_penalty: Optional[float] = 1.1
    suggested_domain: Optional[str] = None
    prompt_addendum: str = ""
    planning_hint: str = "auto"  # "auto" | "always" | "off"

    def generation_config(self) -> GenerationConfig:
        return GenerationConfig(
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
            frequency_penalty=self.frequency_penalty,
            presence_penalty=self.presence_penalty,
            repeat_penalty=self.repeat_penalty,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "suggested_domain": self.suggested_domain,
            "planning_hint": self.planning_hint,
            "prompt_addendum": self.prompt_addendum,
        }


PROFILES: Dict[str, ModelProfile] = {
    "general": ModelProfile(
        name="general",
        description="General conversation and grounded Q&A (default).",
    ),
    "reasoning": ModelProfile(
        name="reasoning",
        description="Multi-step orchestration: planning, subtask execution, validation and synthesis.",
        max_tokens=700,
        planning_hint="always",
        prompt_addendum=(
            "Show the final answer only. Distinguish clearly between facts taken from the "
            "retrieved sources and anything that is uncertain or general knowledge."
        ),
    ),
    "coding": ModelProfile(
        name="coding",
        description="Coding questions; suggests the coding knowledge domain.",
        max_tokens=640,
        temperature=0.15,
        suggested_domain="coding",
        prompt_addendum="Use fenced code blocks with a language tag for code.",
    ),
    "code_editing": ModelProfile(
        name="code_editing",
        description="Code review / refactoring / patching; suggests the code_editing domain.",
        max_tokens=640,
        temperature=0.15,
        suggested_domain="code_editing",
        prompt_addendum="Prefer small, focused, reviewable changes and preserve behaviour unless asked otherwise.",
    ),
    "cybersecurity": ModelProfile(
        name="cybersecurity",
        description="Defensive security knowledge; suggests the cybersecurity domain.",
        max_tokens=640,
        temperature=0.2,
        suggested_domain="cybersecurity",
        prompt_addendum="Prefer defensive, standards-based guidance; cite the runbook when used.",
    ),
    "local-lite": ModelProfile(
        name="local-lite",
        description="Short answers for slower CPU-only local models (fewer tokens).",
        max_tokens=320,
    ),
}

DEFAULT_PROFILE = "general"


def get_profile(name: Optional[str]) -> ModelProfile:
    """Return a profile by name; raises ValueError for unknown names."""
    key = (name or DEFAULT_PROFILE).strip().lower()
    if key not in PROFILES:
        raise ValueError(f"unknown profile '{name}'; available: {', '.join(sorted(PROFILES))}")
    return PROFILES[key]


def list_profiles() -> List[Dict[str, Any]]:
    return [p.to_dict() for p in PROFILES.values()]
