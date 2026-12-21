"""Aethroxis Brain - conversation memory (in-process buffer + JSON snapshot)."""
from __future__ import annotations

import json
import logging
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class ConversationMemory:
    """Bounded conversation buffer with TTL and optional JSON persistence."""

    def __init__(self, max_messages: int = 100, ttl_hours: int = 24,
                 storage_path: Optional[str] = None):
        self.max_messages = max_messages
        self.ttl_hours = ttl_hours
        self.history: deque = deque(maxlen=max_messages)
        self.created_at = time.time()
        self.last_accessed = time.time()
        self.storage_path = Path(storage_path) if storage_path else None

    # aliases used across the codebase
    def add(self, role: str, content: str, metadata: Optional[Dict[str, Any]] = None) -> None:
        self.history.append({
            "id": f"msg_{len(self.history)}_{int(time.time() * 1000)}",
            "role": role,
            "content": content,
            "timestamp": time.time(),
            "metadata": metadata or {},
        })
        self.last_accessed = time.time()

    add_message = add

    def get_recent(self, n: Optional[int] = None) -> List[Dict[str, Any]]:
        items = list(self.history)
        return items if n is None else items[-n:]

    get_recent_history = get_recent

    def get_full_history(self) -> List[Dict[str, Any]]:
        return list(self.history)

    def get_messages_for_context(self, max_tokens: int = 4000) -> str:
        parts, used = [], 0
        for msg in reversed(list(self.history)):
            cost = len(msg.get("content", "").split())
            if used + cost > max_tokens:
                break
            parts.insert(0, f"{msg['role']}: {msg['content']}")
            used += cost
        return "\n".join(parts)

    def expire_old(self) -> int:
        cutoff = time.time() - self.ttl_hours * 3600
        keep = [m for m in self.history if m.get("timestamp", 0) >= cutoff]
        removed = len(self.history) - len(keep)
        self.history = deque(keep, maxlen=self.max_messages)
        return removed

    def clear(self) -> None:
        self.history.clear()
        self.created_at = time.time()
        self.last_accessed = time.time()

    def save(self, path: Optional[str] = None) -> None:
        target = Path(path) if path else self.storage_path
        if not target:
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(list(self.history), ensure_ascii=False, indent=2),
                          encoding="utf-8")

    def load(self, path: Optional[str] = None) -> None:
        target = Path(path) if path else self.storage_path
        if not target or not target.exists():
            return
        try:
            data = json.loads(target.read_text(encoding="utf-8"))
            self.history = deque(data, maxlen=self.max_messages)
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("could not load conversation memory: %s", exc)
