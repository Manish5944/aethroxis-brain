"""
Aethroxis Brain - Reasoning Engine

Supports multi-step problem solving, question decomposition,
context preservation, and reasoning summaries.
Does not simulate reasoning by writing static "thinking..." text.
Provides actual concise reasoning summaries.
"""

from . import ReasoningEngine, ReasoningResult  # Re-export from __init__

__all__ = ["ReasoningEngine", "ReasoningResult"]