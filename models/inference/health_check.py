"""Aethroxis Brain - Health monitoring for model providers."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


@dataclass
class HealthStatus:
    healthy: bool = False
    provider: str = ""
    latency_ms: float = 0.0
    details: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)


class HealthChecker:
    def __init__(self, provider):
        self.provider = provider
        self.history: list[HealthStatus] = []

    async def check(self) -> HealthStatus:
        t0 = time.time()
        try:
            ok = await self.provider.health()
        except Exception as exc:  # noqa: BLE001
            ok = False
            logger.warning("health check raised: %s", exc)
        status = HealthStatus(
            healthy=bool(ok),
            provider=getattr(self.provider, "name", "unknown"),
            latency_ms=(time.time() - t0) * 1000,
            details={
                "model": getattr(self.provider, "model", ""),
                "base_url": getattr(self.provider, "base_url", ""),
                "requests": getattr(self.provider, "requests", 0),
                "errors": getattr(self.provider, "errors", 0),
            },
        )
        self.history = (self.history + [status])[-20:]
        return status


async def check_all(providers: Dict[str, Any]) -> Dict[str, HealthStatus]:
    results: Dict[str, HealthStatus] = {}
    for name, provider in providers.items():
        results[name] = await HealthChecker(provider).check()
    return results
