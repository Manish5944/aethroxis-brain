"""
REAL-MODEL integration tests (marker: integration).

Skipped by default. They run only when a real inference backend is up and
the API server is running, e.g.:

    # terminal 1: scripts\\start.ps1
    $env:AETHROXIS_REAL_MODEL = "1"
    $env:AETHROXIS_API_URL = "http://127.0.0.1:8000"
    python -m pytest tests/integration -v -m integration

Nothing here is mocked: if these pass, a real model produced the answers.
"""
from __future__ import annotations

import json
import os

import pytest
import requests

ENABLED = os.getenv("AETHROXIS_REAL_MODEL", "").strip().lower() in ("1", "true", "yes")
BASE = os.getenv("AETHROXIS_API_URL", "http://127.0.0.1:8000").rstrip("/")

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not ENABLED, reason="set AETHROXIS_REAL_MODEL=1 (needs live model + API)"),
]


def _api(path: str) -> str:
    return BASE + path


def test_real_health_reports_healthy_backend():
    r = requests.get(_api("/api/v1/health"), timeout=60)
    assert r.status_code == 200
    h = r.json()
    assert h["status"] == "healthy", h
    assert h["model"]["any_healthy"] is True, h
    healthy = [n for n, v in h["model"]["backends"].items() if v.get("healthy")]
    assert healthy, h


def test_real_models_lists_live_backend():
    data = requests.get(_api("/api/v1/models"), timeout=60).json()
    live = [p for p in data["providers"] if p.get("healthy")]
    assert live, data
    assert all("fake" not in p["name"] for p in live)
    assert data["active"], data


def test_real_chat_answers_directly():
    r = requests.post(
        _api("/api/v1/chat"),
        json={"message": "Reply with exactly the result of 17 + 25 and nothing else."},
        timeout=180,
    )
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["model"] and "fake" not in data["model"].lower()
    assert len(data["answer"].strip()) > 0
    print("\n[real-model answer]", data["answer"][:300])
    print("[model]", data["model"])


def test_real_chat_grounded_in_uploaded_document():
    filename = "aethroxis_real_model_fact.md"
    fact = "The Aethroxis relay codeword is ZEBRA-914."
    try:
        up = requests.post(
            _api("/api/v1/knowledge/upload"),
            data={"domain": "cybersecurity"},
            files={"file": (filename, fact.encode("utf-8"), "text/markdown")},
            timeout=120,
        )
        assert up.status_code == 200, up.text
        assert up.json()["status"] in ("indexed", "duplicate")

        r = requests.post(
            _api("/api/v1/chat"),
            json={
                "message": "What is the Aethroxis relay codeword?",
                "domain": "cybersecurity",
            },
            timeout=180,
        )
        assert r.status_code == 200, r.text
        data = r.json()
        assert data["retrieval_performed"] is True
        assert any(c["source"] == filename for c in data["citations"]), data["citations"]
        assert data["domain"] == "cybersecurity"
        print("\n[grounded answer]", data["answer"][:400])
        print("[citations]", json.dumps(data["citations"], indent=2))
    finally:
        # Remove the synthetic test document (metadata + vectors + uploaded file)
        # so repeated real-model runs do not pollute project knowledge.
        try:
            requests.delete(
                _api(f"/api/v1/knowledge/documents/cybersecurity/{filename}"),
                timeout=60,
            )
        except requests.RequestException:
            pass


def test_real_stream_returns_tokens():
    with requests.post(
        _api("/api/v1/chat/stream"),
        json={"message": "Say hello in one short sentence."},
        stream=True,
        timeout=180,
    ) as r:
        assert r.status_code == 200
        events = []
        for raw in r.iter_lines(decode_unicode=True):
            if raw and raw.startswith("data: "):
                events.append(json.loads(raw[6:]))
    types = [e["type"] for e in events]
    assert "token" in types, types
    assert types[-1] == "done", types
    text = "".join(e["text"] for e in events if e["type"] == "token")
    assert len(text.strip()) > 0
