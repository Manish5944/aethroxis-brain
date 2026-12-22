"""Common lifecycle/interface base for the five Hugging Face modules.

Every module exposes ``initialize()``, ``health_check()``, ``execute()``,
``get_status()`` and ``shutdown()`` and is registered with the existing
Aethroxis Brain MULTI-SYSTEM registry through the HF connector manager.
"""
from __future__ import annotations

import threading
import time
import uuid
from typing import Any, Dict, Optional, Set

from hf_integration.security import redact_structure, safe_jsonable


class HFModule:
    name: str = "HF_MODULE"
    description: str = ""
    actions: Set[str] = set()

    def __init__(self, settings, *, secrets=()):
        self.settings = settings
        self._secrets = tuple(s for s in secrets if s)
        self._lock = threading.RLock()
        self._initialized = False
        self._shutdown = False
        self._started_at: Optional[float] = None
        self._last_error: Optional[str] = None
        self._last_action: Optional[str] = None
        self._last_success_at: Optional[float] = None
        self._calls = 0
        self._errors = 0

    # ---------------- lifecycle (overridden as needed) ----------------
    def initialize(self) -> Dict[str, Any]:
        with self._lock:
            self._initialized = True
            self._shutdown = False
            self._started_at = time.time()
        return {"ok": True, "system": self.name, "status": "initialized"}

    def health_check(self, **kwargs: Any) -> Dict[str, Any]:
        info = self.get_status()
        healthy = self._initialized and not self._shutdown
        return {
            "ok": healthy,
            "system": self.name,
            "status": "healthy" if healthy else "unavailable",
            "initialized": self._initialized,
            "last_error": self._last_error,
            "details": info,
        }

    def execute(self, action: str, **params: Any) -> Dict[str, Any]:
        if action not in self.actions:
            return self._envelope(
                action, ok=False, status="error",
                error=f"unknown action '{action}' for {self.name}; supported: "
                      f"{', '.join(sorted(self.actions))}",
            )
        if not self._initialized:
            self.initialize()
        if self._shutdown:
            return self._envelope(action, ok=False, status="error",
                                  error=f"{self.name} has been shut down")
        started = time.time()
        with self._lock:
            self._calls += 1
            self._last_action = action
        try:
            fn = getattr(self, action)
            result = fn(**params)
            if isinstance(result, dict) and "ok" in result and "system" in result:
                return safe_jsonable(redact_structure(result, self._secrets))
            ok = True
            if isinstance(result, dict) and result.get("ok") is False:
                ok = False
            with self._lock:
                if ok:
                    self._last_success_at = time.time()
            return self._envelope(action, ok=ok, status="ok" if ok else "error",
                                  data=result, duration_ms=(time.time() - started) * 1000)
        except Exception as exc:  # noqa: BLE001
            from hf_integration.security import redact_text

            with self._lock:
                self._errors += 1
                self._last_error = redact_text(f"{type(exc).__name__}: {exc}", self._secrets)[:500]
            return self._envelope(
                action, ok=False, status="error",
                error=self._last_error,
                duration_ms=(time.time() - started) * 1000,
            )

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "system": self.name,
                "description": self.description,
                "initialized": self._initialized,
                "shutdown": self._shutdown,
                "calls": self._calls,
                "errors": self._errors,
                "last_action": self._last_action,
                "last_error": self._last_error,
                "last_success_at": self._last_success_at,
                "started_at": self._started_at,
                "actions": sorted(self.actions),
            }

    def shutdown(self) -> Dict[str, Any]:
        with self._lock:
            self._shutdown = True
            self._initialized = False
        return {"ok": True, "system": self.name, "status": "shutdown"}

    # ---------------- helpers ----------------
    def _envelope(self, action: str, *, ok: bool, status: str,
                  data: Any = None, error: Optional[str] = None,
                  warnings: Optional[list] = None,
                  provenance: Optional[Dict[str, Any]] = None,
                  duration_ms: Optional[float] = None, **extra: Any) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "ok": bool(ok),
            "system": self.name,
            "action": action,
            "status": status,
            "data": safe_jsonable(data),
            "error": error,
            "warnings": list(warnings or []),
            "provenance": provenance or {
                "source": "huggingface",
                "system": self.name,
                "timestamp": time.time(),
            },
            "duration_ms": round(float(duration_ms or 0.0), 2),
        }
        out.update(safe_jsonable(extra))
        return redact_structure(out, self._secrets)


def new_id(prefix: str = "hf") -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"
