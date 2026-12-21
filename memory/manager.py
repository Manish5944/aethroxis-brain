"""
Aethroxis Brain - integrated memory layer

Four memory types wired into the runtime pipeline:

* conversation memory  - recent messages + a deterministic summary of earlier
                         turns stored on the conversation row;
* project memory       - tenant/project-scoped config + decisions (JSON files
                         under the data directory, never inside user repos);
* user memory          - tenant-scoped, user-approved preferences that refuse
                         secret-looking keys/values and can be viewed, updated
                         and deleted through the API;
* working context      - per-conversation task state (last domain, profile,
                         provider/model, retrieval status) persisted so a
                         follow-up turn can recover the task context.

No hidden chain-of-thought is stored here. All files are written atomically.
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from memory.user_memory import UserMemory, looks_like_secret

logger = logging.getLogger(__name__)

_SCOPE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


def _validate_scope(value: str, label: str) -> str:
    if not isinstance(value, str) or not _SCOPE_RE.match(value) or ".." in value:
        raise ValueError(f"invalid {label}: use 1-64 letters, digits, '_', '-', '.'")
    return value


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def summarize_messages(messages: List[Dict[str, Any]], max_chars: int = 640) -> str:
    """Deterministic extractive summary of earlier conversation turns."""
    if not messages or max_chars <= 0:
        return ""
    budget = max(120, int(max_chars))
    lines: List[str] = []
    used = 0
    for msg in reversed(messages):
        role = msg.get("role")
        if role not in ("user", "assistant"):
            continue
        content = re.sub(r"\s+", " ", str(msg.get("content", ""))).strip()
        if not content:
            continue
        limit = 170 if role == "user" else 130
        if len(content) > limit:
            content = content[: limit - 1].rstrip() + "…"
        line = f"{role}: {content}"
        if used + len(line) + 1 > budget and lines:
            continue
        if len(line) > budget and not lines:
            line = line[: budget - 1] + "…"
        lines.append(line)
        used += len(line) + 1
        if used >= budget:
            break
    if not lines:
        return ""
    lines.reverse()
    return "Earlier turns summary: " + " | ".join(lines)


class ProjectMemoryStore:
    """Tenant + project scoped config and architecture decisions."""

    def __init__(self, root_dir: str):
        self.root = Path(root_dir)
        self._lock = threading.RLock()

    def _path(self, tenant: str, project_id: str) -> Path:
        tenant = _validate_scope(tenant, "tenant id")
        pid = _validate_scope(project_id, "project id")
        return self.root / tenant / f"{pid}.json"

    def _read(self, path: Path) -> Dict[str, Any]:
        if not path.exists():
            return {"config": {}, "decisions": []}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError("not an object")
            config = data.get("config") if isinstance(data.get("config"), dict) else {}
            decisions = data.get("decisions") if isinstance(data.get("decisions"), list) else []
            return {"config": config, "decisions": decisions}
        except (json.JSONDecodeError, OSError, ValueError) as exc:
            logger.warning("could not load project memory %s: %s", path.name, exc)
            return {"config": {}, "decisions": []}

    def get(self, tenant: str, project_id: str) -> Dict[str, Any]:
        with self._lock:
            path = self._path(tenant, project_id)
            data = self._read(path)
            return {"project_id": _validate_scope(project_id, "project id"), **data}

    def set_config(self, tenant: str, project_id: str, key: str, value: Any) -> Dict[str, Any]:
        if not isinstance(key, str) or not re.match(r"^[A-Za-z0-9_.-]{1,64}$", key):
            raise ValueError("invalid config key")
        if looks_like_secret(key, value):
            raise ValueError(
                "refusing to store a secret-looking value in project memory; "
                "keep credentials in environment variables / a secrets manager"
            )
        try:
            json.dumps(value)
        except (TypeError, ValueError) as exc:
            raise ValueError("config value must be JSON serializable") from exc
        with self._lock:
            path = self._path(tenant, project_id)
            data = self._read(path)
            data["config"][key] = value
            _atomic_write_json(path, data)
            return {"project_id": project_id, **data}

    def add_decision(self, tenant: str, project_id: str, title: str, description: str,
                     author: str = "user", tags: Optional[List[str]] = None) -> Dict[str, Any]:
        title = (title or "").strip()
        description = (description or "").strip()
        if not title:
            raise ValueError("decision title is required")
        if looks_like_secret("decision", f"{title} {description}"):
            raise ValueError("refusing to store a secret-looking value in project memory")
        with self._lock:
            path = self._path(tenant, project_id)
            data = self._read(path)
            data["decisions"].append({
                "id": f"dec_{uuid.uuid4().hex[:10]}",
                "title": title[:120],
                "description": description[:2000],
                "author": (author or "user")[:60],
                "tags": [str(t)[:40] for t in (tags or [])][:10],
                "created_at": time.time(),
            })
            data["decisions"] = data["decisions"][-200:]
            _atomic_write_json(path, data)
            return {"project_id": project_id, **data}

    def delete(self, tenant: str, project_id: str) -> bool:
        with self._lock:
            path = self._path(tenant, project_id)
            if not path.exists():
                return False
            try:
                path.unlink()
                return True
            except OSError as exc:
                logger.warning("could not delete project memory %s: %s", path.name, exc)
                return False

    def context_text(self, tenant: str, project_id: str, max_chars: int = 700) -> str:
        if not project_id:
            return ""
        try:
            data = self.get(tenant, project_id)
        except ValueError:
            return ""
        config = data.get("config") or {}
        decisions = data.get("decisions") or []
        if not config and not decisions:
            return ""
        parts = [f"Project memory (user-approved) for project '{project_id}':"]
        if config:
            pairs = ", ".join(f"{k}={v}" for k, v in list(config.items())[:12])
            parts.append(f"config: {pairs}")
        for dec in decisions[-5:]:
            parts.append(f"decision: {dec.get('title', '')} - {str(dec.get('description', ''))[:160]}")
        return "\n".join(parts)[:max_chars]


class UserMemoryStore:
    """Tenant-scoped wrapper around UserMemory with secret refusal."""

    def __init__(self, root_dir: str):
        self.root = Path(root_dir)
        self._lock = threading.RLock()

    def _path(self, tenant: str) -> Path:
        tenant = _validate_scope(tenant, "tenant id")
        return self.root / f"{tenant}.json"

    def _load(self, tenant: str) -> UserMemory:
        return UserMemory(storage_path=str(self._path(tenant)))

    def get_all(self, tenant: str) -> Dict[str, Any]:
        with self._lock:
            return self._load(tenant).get_all_preferences()

    def set_preference(self, tenant: str, key: str, value: Any) -> None:
        if not isinstance(key, str) or not re.match(r"^[A-Za-z0-9_.-]{1,64}$", key):
            raise ValueError("invalid preference key")
        with self._lock:
            self._load(tenant).set_preference(key, value)

    def delete_preference(self, tenant: str, key: str) -> bool:
        with self._lock:
            return self._load(tenant).remove_preference(key)

    def delete_all(self, tenant: str) -> None:
        with self._lock:
            self._load(tenant).delete_all()

    def context_text(self, tenant: str, max_chars: int = 400) -> str:
        try:
            prefs = self.get_all(tenant)
        except Exception:  # noqa: BLE001
            return ""
        if not prefs:
            return ""
        pairs = ", ".join(f"{k}={v}" for k, v in list(prefs.items())[:12])
        return f"User-approved preferences: {pairs}"[:max_chars]


class WorkingContextStore:
    """Per-conversation task state stored in one atomic JSON file."""

    def __init__(self, path: str, max_entries: int = 500):
        self.path = Path(path)
        self.max_entries = max_entries
        self._lock = threading.RLock()
        self._data: Optional[Dict[str, Dict[str, Any]]] = None

    def _key(self, tenant: str, conversation_id: str) -> str:
        return f"{_validate_scope(tenant, 'tenant id')}:{conversation_id}"

    def _load(self) -> Dict[str, Dict[str, Any]]:
        if self._data is not None:
            return self._data
        data: Dict[str, Dict[str, Any]] = {}
        if self.path.exists():
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    data = {k: v for k, v in raw.items() if isinstance(v, dict)}
            except (json.JSONDecodeError, OSError) as exc:
                logger.warning("could not load working context: %s", exc)
        self._data = data
        return data

    def _save(self, data: Dict[str, Dict[str, Any]]) -> None:
        if len(data) > self.max_entries:
            ordered = sorted(data.items(), key=lambda kv: float(kv[1].get("updated_at", 0)))
            data = dict(ordered[-self.max_entries:])
        self._data = data
        try:
            _atomic_write_json(self.path, data)
        except OSError as exc:
            logger.warning("could not save working context: %s", exc)

    def get(self, tenant: str, conversation_id: str) -> Optional[Dict[str, Any]]:
        if not conversation_id:
            return None
        with self._lock:
            entry = self._load().get(self._key(tenant, conversation_id))
            return dict(entry) if entry else None

    def update(self, tenant: str, conversation_id: str, **fields: Any) -> Dict[str, Any]:
        if not conversation_id:
            raise ValueError("conversation_id is required")
        with self._lock:
            data = dict(self._load())
            key = self._key(tenant, conversation_id)
            entry = dict(data.get(key) or {})
            entry.update(fields)
            entry["updated_at"] = time.time()
            data[key] = entry
            self._save(data)
            return dict(entry)

    def delete(self, tenant: str, conversation_id: str) -> bool:
        with self._lock:
            data = dict(self._load())
            key = self._key(tenant, conversation_id)
            existed = key in data
            if existed:
                del data[key]
                self._save(data)
            return existed


class MemoryManager:
    """Facade holding the project, user and working-context memory stores."""

    def __init__(self, settings):
        data_dir = Path(settings.data_dir)
        self.projects = ProjectMemoryStore(settings.effective_projects_dir)
        self.user = UserMemoryStore(
            getattr(settings, "user_memory_path", "") or str(data_dir / "user_memory")
        )
        self.working = WorkingContextStore(settings.effective_working_context_path)

    def prompt_context(self, tenant: str, project_id: str = "") -> str:
        parts: List[str] = []
        user_ctx = self.user.context_text(tenant)
        if user_ctx:
            parts.append(user_ctx)
        if project_id:
            project_ctx = self.projects.context_text(tenant, project_id)
            if project_ctx:
                parts.append(project_ctx)
        if not parts:
            return ""
        return (
            "Memory (user-approved preferences and project notes; not retrieved dataset sources):\n"
            + "\n".join(parts)
        )

    @staticmethod
    def summarize(messages: List[Dict[str, Any]], max_chars: int = 640) -> str:
        return summarize_messages(messages, max_chars=max_chars)
