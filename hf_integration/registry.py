"""In-process MULTI-SYSTEM registry used by the Hugging Face integration.

The registry is intentionally generic: any object exposing ``name`` plus the
module lifecycle (``initialize``/``health_check``/``execute``/``get_status``/
``shutdown``) can be registered. It does not duplicate orchestration logic; it
only maps stable system names to live module instances for the connector
manager and Brain bridge.
"""
from __future__ import annotations

import threading
from collections import OrderedDict
from typing import Any, Dict, Iterator, List, Optional


class SystemRegistry:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._systems: "OrderedDict[str, Any]" = OrderedDict()

    def register(self, system: Any, name: Optional[str] = None, *, replace: bool = False) -> str:
        key = str(name or getattr(system, "name", "") or "").strip()
        if not key:
            raise ValueError("registered system must have a non-empty name")
        with self._lock:
            if key in self._systems and not replace:
                raise ValueError(f"system '{key}' is already registered")
            self._systems[key] = system
        return key

    def unregister(self, name: str) -> bool:
        with self._lock:
            return self._systems.pop(name, None) is not None

    def get(self, name: str) -> Optional[Any]:
        with self._lock:
            return self._systems.get(name)

    def require(self, name: str) -> Any:
        system = self.get(name)
        if system is None:
            raise KeyError(
                f"unknown system '{name}'; registered: {', '.join(self.names()) or 'none'}"
            )
        return system

    def names(self) -> List[str]:
        with self._lock:
            return list(self._systems.keys())

    def __contains__(self, name: str) -> bool:
        with self._lock:
            return name in self._systems

    def __len__(self) -> int:
        with self._lock:
            return len(self._systems)

    def __iter__(self) -> Iterator[Any]:
        with self._lock:
            values = list(self._systems.values())
        return iter(values)

    def items(self) -> List[tuple]:
        with self._lock:
            return list(self._systems.items())

    def describe(self) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for key, system in self.items():
            actions = sorted(getattr(system, "actions", set()) or set())
            out.append({
                "name": key,
                "description": getattr(system, "description", ""),
                "actions": actions,
            })
        return out
