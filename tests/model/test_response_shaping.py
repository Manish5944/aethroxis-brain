"""
Response shaping tests (marker: unit, no model involved).

Proves the deterministic guards around a real (or fake) model:
- fabricated [S#] citation markers are stripped;
- degenerate repetition loops are cut before being returned.
"""
from __future__ import annotations

import pytest

from brain.response_generator import (
    build_messages,
    clean_repetition,
    sanitize_citation_markers,
    uncertainty_note,
)

pytestmark = pytest.mark.unit


def test_clean_repetition_cuts_looping_phrase():
    loop = " ".join(["छोटे और स्पष्ट बदलाव के लिए"] * 20)
    text = "कोड समीक्षा के नियम हैं। यह नियमों के लिए छोटे और स्पष्ट बदलाव (diff) रखें। " + loop
    cleaned = clean_repetition(text)
    assert cleaned == "कोड समीक्षा के नियम हैं। यह नियमों के लिए छोटे और स्पष्ट बदलाव (diff) रखें।"
    assert len(cleaned) < len(text) / 2


def test_clean_repetition_leaves_normal_answer_untouched():
    text = "Use parameterized queries to prevent SQL injection. Never concatenate input."
    assert clean_repetition(text) == text


def test_sanitize_removes_fabricated_markers():
    assert sanitize_citation_markers("Paris is the capital [S1].", 0) == "Paris is the capital."
    assert sanitize_citation_markers("See [S1] and [S7].", 1) == "See [S1] and."
    assert sanitize_citation_markers("Grounded answer [S1][S2].", 2) == "Grounded answer [S1][S2]."


def test_uncertainty_note_only_when_domain_expected():
    assert uncertainty_note(True, "coding") == ""
    assert "not grounded in your dataset" in uncertainty_note(False, "coding")
    assert uncertainty_note(False, "") == ""


def test_sources_are_placed_before_question_with_language_hint():
    msgs = build_messages("sys", [], "कोड समीक्षा के नियम क्या हैं?", "[S1] (a.md)\ncontent")
    user = msgs[-1]["content"]
    assert user.index("Retrieved sources") < user.index("Question:")
    assert "[S1] (a.md)" in user
    assert "Hindi" in user
