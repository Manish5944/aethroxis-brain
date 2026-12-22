"""HF_UNIVERSAL_CONNECTOR_MANAGER.

Registers the five Hugging Face systems, owns the real MCP/API connections,
routes requests to only the required system, validates operations, exposes
connection/task logs and coordinates asynchronous work/cancellation.

All network access is real: MCP connectivity is only reported as ``connected``
after the MCP handshake AND dynamic ``tools/list`` discovery succeeded. No
tools, tool names or schemas are hardcoded here.
"""
from __future__ import annotations

import json
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

from hf_integration.base import new_id
from hf_integration.paths import resolve_hf_dirs
from hf_integration.registry import SystemRegistry
from hf_integration.security import redact_structure, redact_text, safe_jsonable

REQUIRED_SYSTEMS = (
    "HF_MODEL_DISCOVERY",
    "HF_DATASET_DISCOVERY",
    "HF_DATASET_INGESTION",
    "HF_KNOWLEDGE_RETRIEVAL",
    "HF_TRAINING_PIPELINE",
)


class UniversalConnectorManager:
    name = "HF_UNIVERSAL_CONNECTOR_MANAGER"
    description = (
        "Registers HF model/dataset discovery, ingestion, knowledge retrieval and "
        "training systems; manages real MCP/API connections, routing, tasks and logs."
    )

    def __init__(
        self,
        settings,
        *,
        mcp,
        hub,
        model_discovery,
        dataset_discovery,
        dataset_ingestion,
        knowledge_retrieval,
        training_pipeline,
        registry: Optional[SystemRegistry] = None,
    ) -> None:
        self.settings = settings
        self.mcp = mcp
        self.hub = hub
        self.registry = registry or SystemRegistry()
        self._modules = {
            "HF_MODEL_DISCOVERY": model_discovery,
            "HF_DATASET_DISCOVERY": dataset_discovery,
            "HF_DATASET_INGESTION": dataset_ingestion,
            "HF_KNOWLEDGE_RETRIEVAL": knowledge_retrieval,
            "HF_TRAINING_PIPELINE": training_pipeline,
        }
        self._paths = resolve_hf_dirs(settings)
        self._logs_dir = Path(self._paths["hf_logs_dir"])
        self._log_path = self._logs_dir / "hf_integration.jsonl"
        self._token = str(getattr(settings, "hf_token", "") or "").strip()
        self._secrets = (self._token,) if self._token else ()
        self._lock = threading.RLock()
        self._logs_lock = threading.Lock()
        self._logs: Deque[Dict[str, Any]] = deque(maxlen=500)
        self._tasks: Dict[str, Dict[str, Any]] = {}
        self._initialized = False
        self._shutdown = False
        self._started_at: Optional[float] = None
        self._last_sync_at: Optional[float] = None
        self._last_mcp_attempt_at: Optional[float] = None
        self._last_error: Optional[str] = None

    # ------------------------------------------------------------------ logging
    def _sanitize(self, value: Any) -> Any:
        return redact_structure(value, self._secrets)

    def _log(self, event: str, *, ok: bool = True, **fields: Any) -> Dict[str, Any]:
        record = {
            "ts": round(time.time(), 3),
            "event": event,
            "ok": bool(ok),
            **safe_jsonable(fields),
        }
        record = self._sanitize(record)
        with self._logs_lock:
            self._logs.append(record)
            try:
                self._logs_dir.mkdir(parents=True, exist_ok=True)
                with self._log_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            except Exception:  # noqa: BLE001
                pass
        return record

    def recent_logs(self, limit: int = 100) -> List[Dict[str, Any]]:
        limit = max(1, min(int(limit or 100), 500))
        with self._logs_lock:
            return list(self._logs)[-limit:]

    # ------------------------------------------------------------------ lifecycle
    def register_system(self, system: Any, name: Optional[str] = None) -> str:
        return self.registry.register(system, name=name)

    def initialize(self) -> Dict[str, Any]:
        self._logs_dir.mkdir(parents=True, exist_ok=True)
        self._initialized = True
        self._shutdown = False
        self._started_at = time.time()
        registered: List[str] = []
        init_results: Dict[str, Any] = {}
        for name in REQUIRED_SYSTEMS:
            module = self._modules.get(name)
            if module is None:
                self._last_error = f"required system '{name}' was not provided"
                continue
            if name not in self.registry:
                self.registry.register(module, name=name)
            registered.append(name)
            try:
                init_results[name] = module.initialize()
            except Exception as exc:  # noqa: BLE001
                message = redact_text(f"{type(exc).__name__}: {exc}", self._secrets)[:400]
                init_results[name] = {"ok": False, "error": message}
                self._last_error = message
        payload = {
            "ok": len(registered) == len(REQUIRED_SYSTEMS),
            "system": self.name,
            "status": "initialized",
            "registered_systems": registered,
            "initialization": init_results,
            "mcp_connected": False,
            "mcp_note": "MCP is connected only on explicit connect (real handshake + tools/list).",
        }
        self._log("manager_initialize", ok=bool(payload["ok"]),
                  registered=registered)
        return payload

    def shutdown(self) -> Dict[str, Any]:
        self._shutdown = True
        results: Dict[str, Any] = {}
        for name, module in self._modules.items():
            if module is None:
                continue
            try:
                results[name] = module.shutdown()
            except Exception as exc:  # noqa: BLE001
                results[name] = {"ok": False, "error": redact_text(str(exc), self._secrets)[:300]}
        try:
            self.mcp.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            self.hub.close()
        except Exception:  # noqa: BLE001
            pass
        self._initialized = False
        self._log("manager_shutdown", ok=True)
        return {"ok": True, "system": self.name, "status": "shutdown", "systems": results}

    def health_check(self, probe: bool = False) -> Dict[str, Any]:
        systems: Dict[str, Any] = {}
        healthy_systems = 0
        for name in REQUIRED_SYSTEMS:
            module = self._modules.get(name)
            if module is None:
                systems[name] = {"ok": False, "status": "missing",
                                 "error": "system not constructed"}
                continue
            try:
                try:
                    res = module.health_check(probe=bool(probe))
                except TypeError:
                    res = module.health_check()
            except Exception as exc:  # noqa: BLE001
                res = {"ok": False, "status": "error",
                       "error": redact_text(str(exc), self._secrets)[:300]}
            systems[name] = res
            if res.get("ok"):
                healthy_systems += 1
        if probe:
            try:
                mcp_status = self.mcp.check_health(probe=True)
            except Exception as exc:  # noqa: BLE001
                mcp_status = {"ok": False, "healthy": False,
                              "error": redact_text(str(exc), self._secrets)[:300]}
        else:
            try:
                mcp_status = self.mcp.get_status(include_tools=True, include_logs=False)
            except Exception as exc:  # noqa: BLE001
                mcp_status = {"connected": False, "error": redact_text(str(exc), self._secrets)[:300]}
        connected = self._mcp_is_ready(mcp_status)
        ok = bool(self._initialized and not self._shutdown and
                  healthy_systems == len(REQUIRED_SYSTEMS))
        return {
            "ok": ok,
            "system": self.name,
            "status": "healthy" if ok else "unavailable",
            "initialized": self._initialized,
            "mcp": {
                **mcp_status,
                "connected": connected,
                "tools_discovered": int(mcp_status.get("tool_count") or 0) > 0,
            },
            "systems": systems,
            "healthy_systems": healthy_systems,
            "required_systems": len(REQUIRED_SYSTEMS),
            "last_error": self._last_error,
            "last_sync_at": self._last_sync_at,
        }

    @staticmethod
    def _mcp_is_ready(status: Dict[str, Any]) -> bool:
        """MCP is usable only after handshake AND non-empty tool discovery."""
        return bool(status.get("connected") and int(status.get("tool_count") or 0) > 0)

    def get_status(self, *, tenant: Optional[str] = None) -> Dict[str, Any]:
        try:
            mcp_raw = self.mcp.get_status(include_tools=True, include_logs=False)
        except Exception as exc:  # noqa: BLE001
            mcp_raw = {"connected": False,
                       "error": redact_text(str(exc), self._secrets)[:300]}
        tool_count = int(mcp_raw.get("tool_count") or 0)
        mcp_connected = self._mcp_is_ready(mcp_raw)
        tools = mcp_raw.get("tools") if isinstance(mcp_raw.get("tools"), list) else None
        mcp_summary = dict(mcp_raw)
        if tools is not None:
            mcp_summary["tools"] = [
                {k: t.get(k) for k in ("name", "description", "input_schema") if k in t}
                if isinstance(t, dict) else t
                for t in tools
            ]
        mcp_summary["connected"] = mcp_connected
        mcp_summary["protocol_connected"] = bool(mcp_raw.get("connected"))
        mcp_summary["tools_discovered"] = tool_count > 0
        if mcp_raw.get("connected") and tool_count == 0:
            mcp_summary["note"] = (
                "MCP handshake succeeded but tools/list returned no tools; "
                "connectivity is not claimed until tool discovery succeeds."
            )
        systems: Dict[str, Any] = {}
        for name in REQUIRED_SYSTEMS:
            module = self._modules.get(name)
            if module is None:
                systems[name] = {"system": name, "initialized": False, "error": "not constructed"}
                continue
            try:
                systems[name] = module.get_status()
            except Exception as exc:  # noqa: BLE001
                systems[name] = {"system": name, "error": redact_text(str(exc), self._secrets)[:300]}
        training = self._modules.get("HF_TRAINING_PIPELINE")
        ingestion = self._modules.get("HF_DATASET_INGESTION")
        retrieval = self._modules.get("HF_KNOWLEDGE_RETRIEVAL")
        summary = {
            "training_enabled": bool(getattr(self.settings, "training_enabled", False)),
            "training_require_approval": bool(getattr(self.settings, "training_require_approval", True)),
            "ingestion_streaming": bool(getattr(self.settings, "ingestion_streaming", True)),
        }
        if ingestion is not None:
            try:
                summary["ingestions"] = ingestion.list_ingestions()
            except Exception:  # noqa: BLE001
                summary["ingestions"] = None
        if retrieval is not None:
            try:
                if tenant is not None:
                    summary["indexed_datasets"] = retrieval.get_indexed_datasets(tenant=tenant)
                else:
                    summary["indexed_datasets"] = retrieval.get_indexed_datasets()
            except Exception:  # noqa: BLE001
                summary["indexed_datasets"] = None
        if training is not None:
            try:
                summary["training_jobs"] = training.list_training_jobs()
            except Exception:  # noqa: BLE001
                summary["training_jobs"] = None
        with self._lock:
            task_items = [
                t for t in self._tasks.values()
                if tenant is None or t.get("tenant") == tenant
            ]
        recent_tasks = [
            {k: v for k, v in t.items() if not k.startswith("_")}
            for t in task_items[-20:]
        ]
        return {
            "ok": bool(self._initialized and not self._shutdown),
            "system": self.name,
            "status": "ready" if (self._initialized and not self._shutdown) else (
                "shutdown" if self._shutdown else "not_initialized"
            ),
            "initialized": self._initialized,
            "shutdown": self._shutdown,
            "started_at": self._started_at,
            "last_sync_at": self._last_sync_at,
            "last_mcp_attempt_at": self._last_mcp_attempt_at,
            "last_error": self._last_error,
            "mcp": mcp_summary,
            "systems": systems,
            "system_list": self.registry.describe(),
            "tasks": {
                "active": sum(1 for t in task_items if t.get("status") in ("queued", "running")),
                "total": len(task_items),
                "recent": recent_tasks,
            },
            "summary": summary,
            "logs": self.recent_logs(50),
        }

    # ------------------------------------------------------------------ MCP
    def connect_mcp(self, force: bool = False) -> Dict[str, Any]:
        self._last_mcp_attempt_at = time.time()
        try:
            self.mcp.connect(force=force)
            raw = self.mcp.get_status(include_tools=True, include_logs=False)
            ready = self._mcp_is_ready(raw)
            if ready:
                self._last_sync_at = time.time()
                self._last_error = None
                self._log("mcp_connect", ok=True, auth_mode=raw.get("auth_mode"),
                          server=(raw.get("server_info") or {}).get("name"),
                          tool_count=raw.get("tool_count"), endpoint=raw.get("endpoint"))
                return {
                    "ok": True,
                    "connected": True,
                    "tools_discovered": True,
                    "mcp": {**raw, "connected": True, "tools_discovered": True},
                }
            error = (
                "MCP handshake completed but tools/list returned no tools; "
                "connectivity is not claimed until tool discovery succeeds."
            )
            self._last_error = error
            self._log("mcp_connect", ok=False, error=error,
                      tool_count=raw.get("tool_count"), auth_mode=raw.get("auth_mode"))
            return {
                "ok": False, "connected": False, "tools_discovered": False,
                "error": error,
                "mcp": {**raw, "connected": False, "tools_discovered": False},
            }
        except Exception as exc:  # noqa: BLE001
            message = redact_text(str(exc), self._secrets)[:500]
            self._last_error = message
            self._log("mcp_connect", ok=False, error=message)
            try:
                raw = self.mcp.get_status(include_tools=True, include_logs=False)
            except Exception:  # noqa: BLE001
                raw = {}
            return {
                "ok": False, "connected": False, "tools_discovered": False,
                "error": message,
                "mcp": {**raw, "connected": False, "tools_discovered": False},
            }

    def mcp_status(self) -> Dict[str, Any]:
        return self.get_status().get("mcp", {})

    def mcp_tools(self, include_schema: bool = True) -> Dict[str, Any]:
        status = self.mcp_status()
        tools = self.mcp.list_tools(include_schema=include_schema) if status.get("connected") else []
        if not include_schema:
            tools = [
                {k: t.get(k) for k in ("name", "description") if k in t}
                if isinstance(t, dict) else t
                for t in tools
            ]
        return {
            "ok": True,
            "connected": bool(status.get("connected")),
            "tools_discovered": bool(status.get("tools_discovered")),
            "tool_count": len(tools),
            "tools": tools,
            "auth_mode": status.get("auth_mode"),
            "server_info": status.get("server_info"),
            "protocol_version": status.get("protocol_version"),
            "schema_errors": status.get("schema_errors") or [],
            "last_tools_refresh": status.get("last_tools_refresh"),
            "note": None if status.get("connected") else
                    "Not connected. Call connect_mcp() to perform a real MCP handshake and tool discovery.",
        }

    def call_mcp_tool(
        self, tool_name: str, arguments: Optional[Dict[str, Any]] = None,
        *, timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        tool_name = str(tool_name or "").strip()
        if not tool_name:
            return {"ok": False, "error": "tool_name is required"}
        if arguments is not None and not isinstance(arguments, dict):
            return {"ok": False, "error": "arguments must be an object"}
        started = time.time()
        try:
            result = self.mcp.call_tool(tool_name, arguments or {}, timeout=timeout)
            ok = bool(result.get("ok"))
            self._log("mcp_tool_call", ok=ok, tool=tool_name,
                      is_error=bool(result.get("is_error")),
                      duration_ms=result.get("duration_ms"))
            return self._sanitize(result)
        except Exception as exc:  # noqa: BLE001
            message = redact_text(str(exc), self._secrets)[:500]
            self._log("mcp_tool_call", ok=False, tool=tool_name, error=message,
                      duration_ms=round((time.time() - started) * 1000, 2))
            return {"ok": False, "tool": tool_name, "error": message,
                    "is_error": True}

    # ------------------------------------------------------------------ routing
    def execute(self, system: str, action: str,
                params: Optional[Dict[str, Any]] = None, *,
                tenant: Optional[str] = None) -> Dict[str, Any]:
        started = time.time()
        params = dict(params or {})
        system_name = str(system or "").strip()
        action_name = str(action or "").strip()
        module = self.registry.get(system_name)
        if module is None:
            message = (
                f"unknown system '{system_name}'; available: "
                f"{', '.join(self.registry.names()) or 'none'}"
            )
            self._log("route", ok=False, system=system_name, action=action_name, error=message)
            return {
                "ok": False, "system": system_name, "action": action_name,
                "status": "error", "error": message, "data": None,
                "duration_ms": round((time.time() - started) * 1000, 2),
            }
        actions = set(getattr(module, "actions", set()) or set())
        if action_name not in actions:
            message = (
                f"unknown action '{action_name}' for {system_name}; supported: "
                f"{', '.join(sorted(actions))}"
            )
            self._log("route", ok=False, system=system_name, action=action_name, error=message)
            return {
                "ok": False, "system": system_name, "action": action_name,
                "status": "error", "error": message, "data": None,
                "duration_ms": round((time.time() - started) * 1000, 2),
            }
        if tenant is not None and "tenant" in params and params["tenant"] != tenant:
            return {
                "ok": False, "system": system_name, "action": action_name,
                "status": "error", "data": None,
                "error": "tenant parameter does not match authenticated tenant",
            }
        if tenant is not None and "tenant" not in params:
            # Actions that are tenant-scoped (knowledge retrieval/indexing) must
            # always run under the authenticated tenant; never silently default.
            try:
                import inspect

                fn = getattr(module, action_name, None)
                if fn is not None and "tenant" in inspect.signature(fn).parameters:
                    params["tenant"] = tenant
            except (TypeError, ValueError):
                pass
        try:
            result = module.execute(action_name, **params)
        except Exception as exc:  # noqa: BLE001
            message = redact_text(f"{type(exc).__name__}: {exc}", self._secrets)[:500]
            result = {
                "ok": False, "system": system_name, "action": action_name,
                "status": "error", "error": message, "data": None,
            }
        result = self._sanitize(result)
        elapsed = round((time.time() - started) * 1000, 2)
        self._log("route", ok=bool(result.get("ok")), system=system_name,
                  action=action_name, status=result.get("status"),
                  duration_ms=elapsed)
        if isinstance(result, dict):
            result.setdefault("routed_by", self.name)
            result.setdefault("manager_duration_ms", elapsed)
        return result

    def execute_batch(
        self, requests: List[Dict[str, Any]], *, tenant: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Execute several explicit system/action requests (still only the named systems)."""
        results: List[Dict[str, Any]] = []
        for item in requests or []:
            if not isinstance(item, dict):
                results.append({"ok": False, "error": "request entries must be objects"})
                continue
            system = str(item.get("system") or "")
            action = str(item.get("action") or "")
            params = item.get("params") if isinstance(item.get("params"), dict) else {}
            results.append(self.execute(system, action, params, tenant=tenant))
        return results

    # ------------------------------------------------------------------ async tasks
    def submit_task(self, system: str, action: str,
                    params: Optional[Dict[str, Any]] = None, *,
                    tenant: Optional[str] = None) -> Dict[str, Any]:
        module = self.registry.get(str(system or "").strip())
        if module is None:
            return {"ok": False, "error": f"unknown system '{system}'"}
        actions = set(getattr(module, "actions", set()) or set())
        if action not in actions:
            return {"ok": False, "error": f"unknown action '{action}' for {system}"}
        if params is not None and not isinstance(params, dict):
            return {"ok": False, "error": "params must be an object"}
        task_id = new_id("hftask")
        params_copy = dict(params or {})
        with self._lock:
            task = {
                "task_id": task_id,
                "system": system,
                "action": action,
                "params": self._sanitize(params_copy),
                "tenant": tenant,
                "status": "queued",
                "created_at": time.time(),
                "started_at": None,
                "finished_at": None,
                "result": None,
                "error": None,
                "cancellation_requested": False,
                "cancellation": None,
            }
            self._tasks[task_id] = task

        def worker() -> None:
            with self._lock:
                task["status"] = "running"
                task["started_at"] = time.time()
            try:
                result = self.execute(system, action, params_copy, tenant=tenant)
                with self._lock:
                    task["result"] = self._sanitize(result)
                    task["status"] = "completed" if result.get("ok") else "failed"
                    task["error"] = None if result.get("ok") else result.get("error")
                    task["finished_at"] = time.time()
                self._log("task_finished", ok=bool(result.get("ok")),
                          task_id=task_id, system=system, action=action,
                          status=task["status"])
            except Exception as exc:  # noqa: BLE001
                message = redact_text(f"{type(exc).__name__}: {exc}", self._secrets)[:500]
                with self._lock:
                    task["status"] = "failed"
                    task["error"] = message
                    task["finished_at"] = time.time()
                self._log("task_finished", ok=False, task_id=task_id,
                          system=system, action=action, error=message)

        thread = threading.Thread(target=worker, name=f"hf-task-{task_id}", daemon=True)
        with self._lock:
            task["_thread"] = thread
        thread.start()
        self._log("task_submitted", ok=True, task_id=task_id, system=system,
                  action=action, tenant=tenant)
        return {"ok": True, "task_id": task_id, "status": task["status"],
                "system": system, "action": action}

    def get_task(self, task_id: str, *, tenant: Optional[str] = None) -> Dict[str, Any]:
        with self._lock:
            task = self._tasks.get(str(task_id or ""))
            if task is None:
                return {"ok": False, "status": "not_found",
                        "error": "task not found"}
            if tenant is not None and task.get("tenant") != tenant:
                return {"ok": False, "status": "not_found", "error": "task not found"}
            out = {k: v for k, v in task.items() if not k.startswith("_")}
            out["ok"] = True
            out["worker_alive"] = bool(
                task.get("_thread") is not None and task["_thread"].is_alive()
            )
            return self._sanitize(out)

    def list_tasks(self, *, tenant: Optional[str] = None, limit: int = 50) -> Dict[str, Any]:
        limit = max(1, min(int(limit or 50), 200))
        with self._lock:
            items = [
                {k: v for k, v in t.items() if not k.startswith("_")}
                for t in self._tasks.values()
                if tenant is None or t.get("tenant") == tenant
            ]
        items = items[-limit:]
        for item in items:
            item["ok"] = True
        return {"ok": True, "tasks": items, "count": len(items)}

    def cancel_task(self, task_id: str, *, tenant: Optional[str] = None,
                    reason: Optional[str] = None) -> Dict[str, Any]:
        with self._lock:
            task = self._tasks.get(str(task_id or ""))
            if task is None or (tenant is not None and task.get("tenant") != tenant):
                return {"ok": False, "status": "not_found", "error": "task not found"}
            if task["status"] in ("completed", "failed", "cancelled"):
                return {"ok": True, "task_id": task_id, "status": task["status"],
                        "detail": "task is no longer active; state unchanged"}
            task["cancellation_requested"] = True
            system = task["system"]
            action = task["action"]
            params = task.get("params") or {}
        cancellation: Dict[str, Any] = {"requested": True, "detail": None}
        if system == "HF_DATASET_INGESTION":
            ingest_id = params.get("ingest_id")
            if ingest_id:
                cancellation = self.execute(
                    system, "cancel_ingestion", {"ingest_id": ingest_id}, tenant=tenant
                )
            else:
                cancellation = {
                    "ok": False,
                    "error": "task has no explicit ingest_id; cancellation cannot target the running ingestion",
                }
        elif system == "HF_TRAINING_PIPELINE":
            job_id = params.get("job_id")
            if job_id:
                cancellation = self.execute(
                    system, "cancel_training_job", {"job_id": job_id}, tenant=tenant
                )
            else:
                cancellation = {
                    "ok": False,
                    "error": "task has no job_id; cancellation cannot target the training worker",
                }
        else:
            cancellation = {
                "ok": False,
                "detail": f"{system}.{action} is synchronous; cancellation requested but the action cannot be interrupted",
            }
        with self._lock:
            task["cancellation"] = cancellation
            if task["status"] == "queued":
                task["status"] = "cancelled"
                task["finished_at"] = time.time()
        self._log("task_cancel", ok=bool(cancellation.get("ok")) if isinstance(cancellation, dict) else False,
                  task_id=task_id, system=system, action=action,
                  reason=str(reason or "")[:200])
        status = self.get_task(task_id, tenant=tenant)
        return {"ok": True, "task_id": task_id, "status": status.get("status"),
                "cancellation": self._sanitize(cancellation),
                "detail": "cancellation requested; see cancellation result"}
