"""Usage and latency tracking for model calls (in-memory, per process)."""
from __future__ import annotations

import threading
import time
from typing import Any, Dict, Optional


class UsageTracker:
    """Thread-safe counters of model requests, latency and tokens.

    Keys are ``provider/model``. Nothing here is persisted; it describes the
    current process lifetime and is exposed for monitoring.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._started = time.time()
        self._stats: Dict[str, Dict[str, Any]] = {}

    def _entry(self, provider: str, model: str) -> Dict[str, Any]:
        key = f"{provider or 'unknown'}/{model or 'unknown'}"
        entry = self._stats.get(key)
        if entry is None:
            entry = {
                "provider": provider or "unknown",
                "model": model or "unknown",
                "requests": 0,
                "errors": 0,
                "total_latency_ms": 0.0,
                "max_latency_ms": 0.0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
            }
            self._stats[key] = entry
        return entry

    def record(self, provider: str, model: str, latency_ms: float,
               usage: Optional[Dict[str, int]] = None, error: bool = False) -> None:
        with self._lock:
            e = self._entry(provider, model)
            e["requests"] += 1
            if error:
                e["errors"] += 1
            e["total_latency_ms"] += max(0.0, float(latency_ms))
            e["max_latency_ms"] = max(e["max_latency_ms"], float(latency_ms))
            if usage:
                e["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
                e["completion_tokens"] += int(usage.get("completion_tokens") or 0)
                e["total_tokens"] += int(usage.get("total_tokens") or 0)

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            out = []
            for key, e in sorted(self._stats.items()):
                req = e["requests"]
                out.append({
                    **e,
                    "avg_latency_ms": round(e["total_latency_ms"] / req, 1) if req else 0.0,
                    "total_latency_ms": round(e["total_latency_ms"], 1),
                    "max_latency_ms": round(e["max_latency_ms"], 1),
                })
            return {
                "uptime_seconds": round(time.time() - self._started, 1),
                "models": out,
            }
