"""Aethroxis Brain - orchestration package.

Model-driven reasoning orchestration: planning, step execution, validation,
synthesis and working-context tracking.
"""
from brain.orchestration.metrics import UsageTracker
from brain.orchestration.orchestrator import (
    OrchestrationResult,
    ReasoningOrchestrator,
)
from brain.orchestration.planner import ModelPlanner, fallback_plan, should_plan
from brain.orchestration.schemas import Plan, Subtask
from brain.orchestration.validator import (
    AnswerValidation,
    detect_contradictions,
    detect_missing_information,
    validate_answer,
)

__all__ = [
    "UsageTracker",
    "ReasoningOrchestrator",
    "OrchestrationResult",
    "ModelPlanner",
    "fallback_plan",
    "should_plan",
    "Plan",
    "Subtask",
    "AnswerValidation",
    "validate_answer",
    "detect_contradictions",
    "detect_missing_information",
]
