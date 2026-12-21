"""Aethroxis Brain - project memory (config + architecture decisions)."""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class ProjectMemory:
    def __init__(self, project_dir: Optional[str] = None):
        self.project_dir = Path(project_dir) if project_dir else Path.cwd()
        self.config_file = self.project_dir / ".aethroxis_config.json"
        self.decisions_file = self.project_dir / ".aethroxis_decisions.json"
        self.context: Dict[str, Any] = {}
        self._load()

    def _load(self) -> None:
        try:
            if self.config_file.exists():
                self.context = json.loads(self.config_file.read_text(encoding="utf-8"))
            if self.decisions_file.exists():
                decisions = json.loads(self.decisions_file.read_text(encoding="utf-8"))
                self.context["decisions"] = decisions.get("decisions", [])
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("could not load project memory: %s", exc)
            self.context = {}

    def save(self) -> None:
        try:
            self.config_file.write_text(json.dumps(self.context, indent=2, ensure_ascii=False),
                                        encoding="utf-8")
            decisions = self.context.get("decisions", [])
            if decisions:
                self.decisions_file.write_text(
                    json.dumps({"decisions": decisions}, indent=2, ensure_ascii=False),
                    encoding="utf-8")
        except OSError as exc:
            logger.error("could not save project memory: %s", exc)

    def set_config(self, key: str, value: Any) -> None:
        self.context.setdefault("config", {})[key] = value

    def get_config(self, key: str, default: Any = None) -> Any:
        return self.context.get("config", {}).get(key, default)

    def record_decision(self, title: str, description: str, author: str = "system",
                        tags: Optional[List[str]] = None) -> None:
        self.context.setdefault("decisions", []).append({
            "id": f"dec_{int(time.time() * 1000)}",
            "title": title,
            "description": description,
            "author": author,
            "tags": tags or [],
            "created_at": time.time(),
        })

    def get_project_context(self) -> str:
        parts = [f"Project: {self.context.get('project_name', self.project_dir.name)}"]
        for k, v in self.context.get("config", {}).items():
            parts.append(f"  {k}: {v}")
        for d in self.context.get("decisions", [])[:5]:
            parts.append(f"  decision: {d.get('title')} ({d.get('tags', [])})")
        return "\n".join(parts)
