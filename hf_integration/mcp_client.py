"""Real Model Context Protocol (MCP) client over Streamable HTTP.

Implements the actual MCP JSON-RPC lifecycle against the official Hugging Face
MCP server (``https://huggingface.co/mcp?login`` by default):

* ``initialize`` capability/version negotiation + ``notifications/initialized``
* ``tools/list`` with cursor pagination and input-schema validation
* ``tools/call`` with jsonschema argument validation and response validation
* Bearer token auth (token never logged/returned), timeouts, bounded retries,
  session-expiry reconnect and honest health/status reporting
* execution log (sanitized) in memory + JSONL file
* dynamic tool selection by capability/schema - tool names/schemas are never
  hardcoded here; adapters select from the discovered ``tools/list`` result.
"""
from __future__ import annotations

import json
import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Deque, Dict, Iterable, List, Optional, Sequence, Tuple

import requests

from hf_integration.security import redact_structure, redact_text, safe_jsonable

logger = logging.getLogger(__name__)

SUPPORTED_PROTOCOL_VERSIONS = ("2025-03-26", "2025-06-18", "2024-11-05")
CLIENT_NAME = "aethroxis-brain-hf"
CLIENT_VERSION = "1.0.0"


class MCPError(Exception):
    """Base MCP protocol/transport error (message is always sanitized)."""

    def __init__(self, message: str, *, status_code: Optional[int] = None,
                 code: Optional[int] = None, retryable: bool = False):
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.retryable = retryable


class MCPAuthError(MCPError):
    pass


class MCPConnectionError(MCPError):
    pass


@dataclass
class ToolDefinition:
    name: str
    description: str = ""
    input_schema: Dict[str, Any] = field(default_factory=dict)
    schema_valid: bool = True
    raw: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self, include_schema: bool = True) -> Dict[str, Any]:
        out = {
            "name": self.name,
            "description": self.description[:1000],
            "schema_valid": self.schema_valid,
            "required": list(self.input_schema.get("required") or []),
            "properties": sorted((self.input_schema.get("properties") or {}).keys()),
        }
        if include_schema:
            out["inputSchema"] = safe_jsonable(self.input_schema)
        return out

    def property_names(self) -> List[str]:
        props = self.input_schema.get("properties")
        return list(props.keys()) if isinstance(props, dict) else []


def _load_validator():
    try:
        from jsonschema import Draft202012Validator  # type: ignore

        return Draft202012Validator
    except Exception:  # noqa: BLE001
        return None


class MCPClient:
    def __init__(
        self,
        url: str,
        *,
        token: str = "",
        timeout: float = 30.0,
        connect_timeout: float = 10.0,
        max_retries: int = 2,
        anonymous_fallback_url: Optional[str] = None,
        log_dir: Optional[str] = None,
        client_name: str = CLIENT_NAME,
        client_version: str = CLIENT_VERSION,
    ):
        self.primary_url = str(url or "").strip()
        self.anonymous_fallback_url = (
            str(anonymous_fallback_url).strip() if anonymous_fallback_url else None
        )
        self._token = str(token or "").strip()
        self._secrets = (self._token,) if self._token else ()
        self.timeout = max(1.0, float(timeout))
        self.connect_timeout = max(1.0, float(connect_timeout))
        self.max_retries = max(0, int(max_retries))
        self.client_name = client_name
        self.client_version = client_version
        self._session = requests.Session()
        self._session.headers.update({
            "User-Agent": f"{client_name}/{client_version}",
            "Accept": "application/json, text/event-stream",
            "Content-Type": "application/json",
        })
        self._lock = threading.RLock()
        self._rpc_id = 0
        self._log_dir = Path(log_dir) if log_dir else None
        self._log_lock = threading.Lock()
        self._logs: Deque[Dict[str, Any]] = deque(maxlen=300)

        # connection state
        self.active_url: Optional[str] = None
        self._session_id: Optional[str] = None
        self.connected = False
        self.auth_mode = "none"
        self.fallback_used = False
        self.token_configured = bool(self._token)
        self.server_info: Dict[str, Any] = {}
        self.capabilities: Dict[str, Any] = {}
        self.protocol_version: str = ""
        self.instructions: str = ""
        self.tools: Dict[str, ToolDefinition] = {}
        self.tool_pages = 0
        self.schema_errors: List[str] = []
        self.connected_at: Optional[float] = None
        self.last_tools_refresh: Optional[float] = None
        self.last_error: Optional[str] = None
        self.last_error_at: Optional[float] = None
        self.initialize_count = 0

    # ------------------------------------------------------------------ logging
    def _sanitize(self, value: Any) -> Any:
        return redact_structure(value, self._secrets)

    def _log(self, op: str, ok: bool, **fields: Any) -> None:
        record = {
            "ts": round(time.time(), 3),
            "op": op,
            "ok": bool(ok),
            **{k: safe_jsonable(v) for k, v in fields.items()},
        }
        record = self._sanitize(record)
        with self._log_lock:
            self._logs.append(record)
            if self._log_dir is not None:
                try:
                    self._log_dir.mkdir(parents=True, exist_ok=True)
                    with (self._log_dir / "mcp_execution.jsonl").open(
                        "a", encoding="utf-8"
                    ) as fh:
                        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                except Exception:  # noqa: BLE001
                    pass

    def recent_logs(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._log_lock:
            return list(self._logs)[-max(1, int(limit)):]

    def _set_error(self, message: str) -> str:
        clean = redact_text(message, self._secrets)[:600]
        self.last_error = clean
        self.last_error_at = time.time()
        return clean

    # ------------------------------------------------------------------ headers/RPC
    def _headers(self) -> Dict[str, str]:
        headers = {
            "Accept": "application/json, text/event-stream",
            "Content-Type": "application/json",
        }
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        if self._session_id:
            headers["mcp-session-id"] = self._session_id
        if self.protocol_version:
            headers["mcp-protocol-version"] = self.protocol_version
        return headers

    def _next_id(self) -> int:
        self._rpc_id += 1
        return self._rpc_id

    @staticmethod
    def _parse_body(response: requests.Response) -> Any:
        content_type = (response.headers.get("content-type") or "").lower()
        text = response.text or ""
        if "text/event-stream" in content_type:
            messages: List[Any] = []
            data_lines: List[str] = []

            def flush() -> None:
                if not data_lines:
                    return
                payload = "\n".join(data_lines)
                data_lines.clear()
                payload = payload.strip()
                if not payload or payload == "[DONE]":
                    return
                try:
                    messages.append(json.loads(payload))
                except json.JSONDecodeError:
                    pass

            for line in text.splitlines():
                if line.startswith("data:"):
                    data_lines.append(line[5:].strip())
                elif not line.strip():
                    flush()
            flush()
            if not messages:
                raise MCPError("MCP server returned an empty event stream")
            return messages
        if not text.strip():
            return None
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise MCPError(
                f"MCP server returned non-JSON body ({content_type or 'unknown type'})"
            ) from exc

    @staticmethod
    def _extract_message(parsed: Any, expected_id: Optional[int]) -> Optional[Dict[str, Any]]:
        if parsed is None:
            return None
        if isinstance(parsed, dict):
            return parsed
        if isinstance(parsed, list):
            for item in parsed:
                if isinstance(item, dict) and item.get("id") == expected_id:
                    return item
            for item in parsed:
                if isinstance(item, dict) and ("result" in item or "error" in item):
                    return item
            return parsed[-1] if parsed and isinstance(parsed[-1], dict) else None
        return None

    def _rpc(
        self,
        method: str,
        params: Optional[Dict[str, Any]] = None,
        *,
        notification: bool = False,
        timeout: Optional[float] = None,
        allow_reconnect: bool = True,
    ) -> Optional[Dict[str, Any]]:
        if not self.active_url:
            raise MCPConnectionError("MCP client is not connected")
        req_id = None if notification else self._next_id()
        payload: Dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if not notification:
            payload["id"] = req_id
        if params is not None:
            payload["params"] = params

        attempts = 1 + self.max_retries
        last_exc: Optional[Exception] = None
        reconnect_tried = False
        for attempt in range(1, attempts + 1):
            started = time.time()
            try:
                response = self._session.post(
                    self.active_url,
                    json=payload,
                    headers=self._headers(),
                    timeout=(min(self.connect_timeout, 10.0), float(timeout or self.timeout)),
                    allow_redirects=True,
                )
            except requests.Timeout as exc:
                last_exc = MCPConnectionError(
                    f"MCP request timed out after {timeout or self.timeout}s",
                    retryable=True,
                )
                self._log(method, False, attempt=attempt, error=str(last_exc),
                          duration_ms=(time.time() - started) * 1000)
            except requests.RequestException as exc:
                last_exc = MCPConnectionError(
                    f"MCP connection failed: {type(exc).__name__}",
                    retryable=True,
                )
                self._log(method, False, attempt=attempt, error=str(last_exc),
                          duration_ms=(time.time() - started) * 1000)
            else:
                status = response.status_code
                duration_ms = (time.time() - started) * 1000
                if status in (401, 403):
                    err = MCPAuthError(
                        f"MCP endpoint rejected the request (HTTP {status}). "
                        + (
                            "Check HF_TOKEN / MCP login authorization."
                            if self._token
                            else "Set HF_TOKEN or authorize at https://huggingface.co/settings/mcp."
                        ),
                        status_code=status,
                    )
                    self._set_error(str(err))
                    self._log(method, False, status=status, error=str(err),
                              duration_ms=duration_ms, attempt=attempt)
                    raise err
                if status == 429 or 500 <= status < 600:
                    last_exc = MCPError(
                        f"MCP server temporary failure (HTTP {status})",
                        status_code=status, retryable=True,
                    )
                    self._log(method, False, status=status, error=str(last_exc),
                              duration_ms=duration_ms, attempt=attempt)
                elif status in (400, 404) and not notification and allow_reconnect and not reconnect_tried:
                    # Session may have expired - reconnect once and retry.
                    self._log(method, False, status=status,
                              error="session may have expired; reconnecting",
                              duration_ms=duration_ms, attempt=attempt)
                    reconnect_tried = True
                    self.connected = False
                    self.connect(force=True)
                    payload["id"] = req_id = self._next_id() if not notification else None
                    reconnect_tried = True
                    continue
                elif status >= 400:
                    detail = redact_text((response.text or "")[:200], self._secrets)
                    err = MCPError(
                        f"MCP HTTP {status}: {detail or response.reason}",
                        status_code=status,
                    )
                    self._set_error(str(err))
                    self._log(method, False, status=status, error=str(err),
                              duration_ms=duration_ms, attempt=attempt)
                    raise err
                else:
                    if notification:
                        self._log(method, True, status=status, duration_ms=duration_ms)
                        return None
                    try:
                        parsed = self._parse_body(response)
                    except MCPError as exc:
                        exc.status_code = status
                        last_exc = exc
                        self._log(method, False, status=status, error=str(exc),
                                  duration_ms=duration_ms, attempt=attempt)
                    else:
                        sid = response.headers.get("mcp-session-id")
                        if sid and method == "initialize":
                            self._session_id = sid
                        message = self._extract_message(parsed, req_id)
                        if message is None:
                            last_exc = MCPError("MCP response did not contain a JSON-RPC message")
                            self._log(method, False, status=status, error=str(last_exc),
                                      duration_ms=duration_ms, attempt=attempt)
                        elif "error" in message and message.get("error") is not None:
                            err_obj = message.get("error") or {}
                            code = err_obj.get("code") if isinstance(err_obj, dict) else None
                            msg = redact_text(
                                (err_obj.get("message") if isinstance(err_obj, dict) else str(err_obj))
                                or "MCP JSON-RPC error",
                                self._secrets,
                            )
                            err = MCPError(f"MCP error {code}: {msg}"[:500], code=code)
                            self._set_error(str(err))
                            self._log(method, False, status=status, error=str(err),
                                      duration_ms=duration_ms, attempt=attempt)
                            raise err
                        else:
                            self._log(method, True, status=status, duration_ms=duration_ms,
                                      attempt=attempt)
                            return message
                # retryable HTTP status
            if attempt < attempts:
                time.sleep(min(0.35 * (2 ** (attempt - 1)), 2.0))
        if last_exc is None:
            last_exc = MCPConnectionError("MCP request failed")
        self._set_error(str(last_exc))
        raise last_exc

    # ------------------------------------------------------------------ lifecycle
    def connect(self, force: bool = False) -> Dict[str, Any]:
        with self._lock:
            if self.connected and not force and self.protocol_version:
                return self.get_status()
            self.connected = False
            self._session_id = None
            self.tools = {}
            self.schema_errors = []
            self.protocol_version = ""
            self.server_info = {}
            self.capabilities = {}
            self.instructions = ""
            urls: List[Tuple[str, str]] = [(self.primary_url, "bearer-token" if self._token else "anonymous")]
            if (
                not self._token
                and self.anonymous_fallback_url
                and self.anonymous_fallback_url != self.primary_url
            ):
                urls.append((self.anonymous_fallback_url, "anonymous-fallback"))
            primary_error: Optional[Exception] = None
            for index, (url, auth_mode) in enumerate(urls):
                if not url:
                    continue
                self.active_url = url
                try:
                    self._initialize_once(auth_mode)
                    self.fallback_used = index > 0
                    self.auth_mode = auth_mode
                    self.connected = True
                    self.connected_at = time.time()
                    self.last_error = None
                    self._refresh_tools_locked()
                    self._log("connect", True, url=url, auth_mode=auth_mode,
                              tools=len(self.tools), pages=self.tool_pages,
                              protocol=self.protocol_version)
                    return self.get_status()
                except MCPAuthError as exc:
                    if index == 0:
                        primary_error = exc
                    else:
                        primary_error = primary_error or exc
                    self.connected = False
                    self._log("connect", False, url=url, auth_mode=auth_mode, error=str(exc))
                    continue
                except Exception as exc:  # noqa: BLE001
                    primary_error = primary_error or exc
                    self.connected = False
                    self._set_error(str(exc))
                    self._log("connect", False, url=url, auth_mode=auth_mode, error=str(exc))
                    break
            self.connected = False
            self.active_url = None
            message = self._set_error(str(primary_error or "MCP connection failed"))
            raise MCPConnectionError(message) from primary_error

    def _initialize_once(self, auth_mode: str) -> None:
        params = {
            "protocolVersion": SUPPORTED_PROTOCOL_VERSIONS[0],
            "capabilities": {},
            "clientInfo": {"name": self.client_name, "version": self.client_version},
        }
        response = self._rpc("initialize", params, timeout=min(self.timeout, 45.0),
                             allow_reconnect=False)
        result = (response or {}).get("result")
        if not isinstance(result, dict):
            raise MCPError("MCP initialize returned no result object")
        server_info = result.get("serverInfo")
        if not isinstance(server_info, dict) or not server_info.get("name"):
            raise MCPError("MCP initialize response missing serverInfo.name")
        negotiated = str(result.get("protocolVersion") or "")
        if negotiated not in SUPPORTED_PROTOCOL_VERSIONS:
            raise MCPError(
                f"unsupported MCP protocol version '{negotiated[:40]}' "
                f"(supported: {', '.join(SUPPORTED_PROTOCOL_VERSIONS)})"
            )
        self.protocol_version = negotiated
        self.server_info = safe_jsonable(server_info)
        caps = result.get("capabilities")
        self.capabilities = safe_jsonable(caps) if isinstance(caps, dict) else {}
        self.instructions = str(result.get("instructions") or "")[:4000]
        self.auth_mode = auth_mode
        self.initialize_count += 1
        # notifications/initialized is required by the MCP lifecycle. Some
        # servers return 202/204 with an empty body; tolerate non-auth errors.
        try:
            self._rpc("notifications/initialized", {}, notification=True,
                      timeout=min(self.timeout, 15.0), allow_reconnect=False)
        except MCPAuthError:
            raise
        except MCPError as exc:
            self._log("notifications/initialized", False, error=str(exc))

    def refresh_tools(self) -> Dict[str, Any]:
        with self._lock:
            if not self.connected:
                return self.connect()
            self._refresh_tools_locked()
            return self.get_status()

    def _refresh_tools_locked(self) -> None:
        discovered: Dict[str, ToolDefinition] = {}
        schema_errors: List[str] = []
        cursor: Optional[str] = None
        seen_cursors = set()
        pages = 0
        validator_cls = _load_validator()
        while True:
            pages += 1
            if pages > 25:
                schema_errors.append("tool listing stopped after 25 pages")
                break
            params = {} if cursor is None else {"cursor": cursor}
            response = self._rpc("tools/list", params)
            result = (response or {}).get("result")
            if not isinstance(result, dict):
                raise MCPError("MCP tools/list returned no result object")
            tools = result.get("tools")
            if not isinstance(tools, list):
                raise MCPError("MCP tools/list response has no tools array")
            for raw in tools:
                if not isinstance(raw, dict):
                    continue
                name = str(raw.get("name") or "").strip()
                if not name:
                    schema_errors.append("tool without a name skipped")
                    continue
                schema = raw.get("inputSchema")
                if not isinstance(schema, dict):
                    schema = {"type": "object", "properties": {}}
                valid = True
                if validator_cls is not None:
                    try:
                        validator_cls.check_schema(schema)
                    except Exception as exc:  # noqa: BLE001
                        valid = False
                        schema_errors.append(f"{name}: invalid input schema ({type(exc).__name__})")
                if schema.get("type") not in (None, "object"):
                    valid = False
                    schema_errors.append(f"{name}: input schema type is not object")
                discovered[name] = ToolDefinition(
                    name=name,
                    description=str(raw.get("description") or ""),
                    input_schema=schema,
                    schema_valid=valid,
                    raw=safe_jsonable(raw),
                )
            next_cursor = result.get("nextCursor")
            if not next_cursor:
                break
            if not isinstance(next_cursor, str) or next_cursor in seen_cursors:
                schema_errors.append("invalid or repeated nextCursor ignored")
                break
            seen_cursors.add(next_cursor)
            cursor = next_cursor
        self.tools = discovered
        self.tool_pages = pages
        self.schema_errors = schema_errors
        self.last_tools_refresh = time.time()
        if self.capabilities.get("tools") is None and discovered:
            # Server responded to tools/list even if capability block is partial.
            self.capabilities.setdefault("tools", {"listChanged": False})
        self._log("tools/list", True, tools=len(discovered), pages=pages,
                  schema_errors=len(schema_errors))

    def close(self) -> None:
        with self._lock:
            try:
                self._session.close()
            except Exception:  # noqa: BLE001
                pass
            self._session = requests.Session()
            self._session.headers.update({
                "User-Agent": f"{self.client_name}/{self.client_version}",
                "Accept": "application/json, text/event-stream",
                "Content-Type": "application/json",
            })
            self.connected = False
            self.active_url = None
            self._session_id = None

    # ------------------------------------------------------------------ tools
    def _validate_arguments(self, tool: ToolDefinition, arguments: Dict[str, Any]) -> None:
        if not isinstance(arguments, dict):
            raise MCPError("tool arguments must be a JSON object")
        schema = tool.input_schema or {}
        required = schema.get("required")
        if isinstance(required, list):
            missing = [k for k in required if k not in arguments]
            if missing:
                raise MCPError(
                    f"arguments for tool '{tool.name}' missing required field(s): "
                    f"{', '.join(map(str, missing))}"
                )
        validator_cls = _load_validator()
        if validator_cls is not None:
            try:
                validator = validator_cls(schema)
                errs = sorted(validator.iter_errors(arguments), key=lambda e: list(e.path))
                if errs:
                    first = errs[0]
                    path = ".".join(str(p) for p in first.path) or "(root)"
                    raise MCPError(
                        f"arguments for tool '{tool.name}' failed schema validation at "
                        f"{path}: {first.message[:240]}"
                    )
            except MCPError:
                raise
            except Exception as exc:  # noqa: BLE001
                raise MCPError(f"could not validate arguments for '{tool.name}': {type(exc).__name__}") from exc
        props = schema.get("properties")
        if isinstance(props, dict):
            extra = [k for k in arguments if k not in props]
            if extra and schema.get("additionalProperties") is False:
                raise MCPError(
                    f"arguments for tool '{tool.name}' contain unexpected field(s): "
                    f"{', '.join(map(str, extra))}"
                )

    def call_tool(self, tool_name: str, arguments: Optional[Dict[str, Any]] = None,
                  timeout: Optional[float] = None) -> Dict[str, Any]:
        arguments = dict(arguments or {})
        with self._lock:
            if not self.connected:
                self.connect()
            if tool_name not in self.tools:
                # Tool list may have changed on the server; refresh once.
                self._refresh_tools_locked()
            if tool_name not in self.tools:
                raise MCPError(
                    f"MCP tool '{tool_name}' is not available on the connected server "
                    f"(discovered: {', '.join(sorted(self.tools)) or 'none'})"
                )
            tool = self.tools[tool_name]
            self._validate_arguments(tool, arguments)
            started = time.time()
            response = self._rpc(
                "tools/call",
                {"name": tool_name, "arguments": arguments},
                timeout=timeout or self.timeout,
            )
            result = (response or {}).get("result")
            if not isinstance(result, dict):
                err = MCPError(f"tools/call '{tool_name}' returned no result object")
                self._log("tools/call", False, tool=tool_name, error=str(err),
                          duration_ms=(time.time() - started) * 1000)
                raise err
            content = result.get("content")
            if content is not None and not isinstance(content, list):
                content = [content]
            blocks = content or []
            texts: List[str] = []
            normalized_blocks: List[Dict[str, Any]] = []
            for block in blocks:
                if isinstance(block, dict):
                    btype = block.get("type")
                    if btype == "text" or "text" in block:
                        text = str(block.get("text") or "")
                        texts.append(text)
                        normalized_blocks.append({"type": "text", "text": redact_text(text, self._secrets)})
                    elif btype == "resource" and isinstance(block.get("resource"), dict):
                        res = block["resource"]
                        text = str(res.get("text") or "")
                        if text:
                            texts.append(text)
                        normalized_blocks.append({
                            "type": "resource",
                            "uri": res.get("uri"),
                            "mimeType": res.get("mimeType"),
                            "text_length": len(text),
                        })
                    else:
                        texts.append(json.dumps(safe_jsonable(block), ensure_ascii=False))
                        normalized_blocks.append({"type": btype or "unknown",
                                                  "json": safe_jsonable(block)})
                else:
                    texts.append(str(block))
                    normalized_blocks.append({"type": "text", "text": redact_text(str(block), self._secrets)})
            structured = result.get("structuredContent")
            if structured is None:
                structured = result.get("structured_content")
            is_error = bool(result.get("isError") or result.get("is_error"))
            full_text = "\n".join(texts)
            cleaned_text = redact_text(full_text, self._secrets)
            duration_ms = (time.time() - started) * 1000
            self._log("tools/call", not is_error, tool=tool_name, duration_ms=duration_ms,
                      result_chars=len(cleaned_text), is_error=is_error)
            parsed: Any = None
            for candidate in ([structured] if structured is not None else []) + [cleaned_text]:
                if candidate is None:
                    continue
                try:
                    parsed = json.loads(candidate) if isinstance(candidate, str) else candidate
                    break
                except (json.JSONDecodeError, TypeError):
                    continue
            return {
                "ok": not is_error,
                "tool": tool_name,
                "is_error": is_error,
                "content": normalized_blocks,
                "text": cleaned_text,
                "structured": safe_jsonable(structured) if structured is not None else None,
                "parsed": safe_jsonable(parsed),
                "raw": self._sanitize(safe_jsonable(result)),
                "duration_ms": round(duration_ms, 2),
            }

    # ------------------------------------------------------------------ dynamic tool helpers
    def list_tools(self, include_schema: bool = True) -> List[Dict[str, Any]]:
        with self._lock:
            return [t.to_dict(include_schema=include_schema) for t in self.tools.values()]

    def select_tool(self, predicate: Callable[[ToolDefinition], bool],
                    score: Optional[Callable[[ToolDefinition], float]] = None) -> Optional[ToolDefinition]:
        with self._lock:
            candidates = [t for t in self.tools.values() if predicate(t)]
            if not candidates:
                return None
            if score is not None:
                candidates.sort(key=score, reverse=True)
            return candidates[0]

    def find_repo_details_tool(self) -> Optional[ToolDefinition]:
        def predicate(t: ToolDefinition) -> bool:
            text = f"{t.name} {t.description}".lower()
            if not (("repo" in text or "repository" in text) and
                    any(k in text for k in ("detail", "metadata", "overview", "info"))):
                return False
            for prop, spec in (t.input_schema.get("properties") or {}).items():
                if "repo" in prop.lower() and "id" in prop.lower():
                    return True
            return False

        def score(t: ToolDefinition) -> float:
            text = f"{t.name} {t.description}".lower()
            return sum(1.0 for k in ("detail", "metadata", "overview", "model", "dataset", "license", "card")
                       if k in text)

        return self.select_tool(predicate, score)

    def call_repo_details(
        self,
        repo_id: str,
        repo_type: str = "model",
        *,
        want_structure: bool = False,
        want_preview: bool = False,
        config: Optional[str] = None,
        split: Optional[str] = None,
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Call whichever discovered repo-details tool matches by schema/description."""
        with self._lock:
            if not self.connected:
                self.connect()
            tool = self.find_repo_details_tool()
            if tool is None:
                return {
                    "ok": False, "available": False, "tool": None,
                    "error": "no suitable MCP repo-details tool was discovered on the server",
                }
            props = tool.input_schema.get("properties") or {}
            args: Dict[str, Any] = {}
            repo_prop: Optional[str] = None
            for prop in props:
                low = prop.lower()
                if "repo" in low and "id" in low:
                    repo_prop = prop
                    break
            if repo_prop is None:
                return {"ok": False, "available": False, "tool": tool.name,
                        "error": "discovered repo tool has no repo id field"}
            prop_spec = props.get(repo_prop) or {}
            if str(prop_spec.get("type")) == "array":
                item_spec = prop_spec.get("items") or {}
                if item_spec.get("maxItems") == 0:
                    return {"ok": False, "available": False, "tool": tool.name,
                            "error": "repo tool accepts no repo ids"}
                args[repo_prop] = [repo_id]
            else:
                args[repo_prop] = repo_id
            # repo type field
            for prop, spec in props.items():
                if prop == repo_prop:
                    continue
                low = prop.lower()
                if "type" in low or "kind" in low:
                    enum = spec.get("enum") if isinstance(spec, dict) else None
                    if isinstance(enum, list) and repo_type in enum:
                        args[prop] = repo_type
            # operations field (enum array or string)
            for prop, spec in props.items():
                if not isinstance(spec, dict):
                    continue
                low = prop.lower()
                if "operation" not in low and "detail" not in low and "include" not in low:
                    continue
                spec_type = spec.get("type")
                if spec_type == "array":
                    item_enum = (spec.get("items") or {}).get("enum")
                    if not isinstance(item_enum, list):
                        continue
                    desired: List[str] = []
                    if "overview" in item_enum:
                        desired.append("overview")
                    else:
                        for val in item_enum:
                            if "over" in str(val).lower():
                                desired.append(val)
                                break
                    if want_structure:
                        for val in item_enum:
                            lv = str(val).lower()
                            if "struct" in lv or "split" in lv or "schema" in lv:
                                desired.append(val)
                                break
                    if want_preview:
                        for val in item_enum:
                            if "preview" in str(val).lower():
                                desired.append(val)
                                break
                    if desired:
                        args[prop] = desired
                elif spec_type == "string" and isinstance(spec.get("enum"), list):
                    desired_val = None
                    if want_structure:
                        for val in spec["enum"]:
                            if "struct" in str(val).lower():
                                desired_val = val
                                break
                    if desired_val is None and spec["enum"]:
                        desired_val = spec["enum"][0]
                    if desired_val is not None:
                        args[prop] = desired_val
            if config and "config" in props:
                args["config"] = config
            if split and "split" in props:
                args["split"] = split
            result = self.call_tool(tool.name, args, timeout=timeout)
            if result.get("is_error"):
                return {
                    "ok": False, "available": True, "tool": tool.name,
                    "error": result.get("text", "")[:500] or "MCP repo tool returned an error",
                    "raw": result,
                }
            return {
                "ok": True, "available": True, "tool": tool.name,
                "parsed": result.get("parsed"),
                "structured": result.get("structured"),
                "text": result.get("text", ""),
                "raw": result.get("raw"),
                "arguments": args,
            }

    def find_search_tool(self, kind: str = "models") -> Tuple[Optional[ToolDefinition], str]:
        """Locate a discovered tool that can search HF models/datasets.

        Returns ``(tool, style)`` where style is ``"operations"`` for tools
        whose ``operations[].cmd`` enum includes ``search`` or ``"query"`` for
        tools accepting a plain search query field. Selection is entirely based
        on the discovered name/description/input schema.
        """
        kind_word = "model" if kind == "models" else "dataset"
        schemes = ("hf://models", "hf://datasets") if kind == "models" else ("hf://datasets",)
        best: Optional[Tuple[float, ToolDefinition, str]] = None
        for tool in self.tools.values():
            text = f"{tool.name} {tool.description}".lower()
            if "search" not in text and "discover" not in text and "find" not in text:
                continue
            if not any(k in text for k in (kind_word, "hub", "models", "datasets", "resources", "hf://")):
                continue
            props = tool.input_schema.get("properties") or {}
            score = 0.0
            # style: operations array with cmd enum containing search
            for prop, spec in props.items():
                if not isinstance(spec, dict) or spec.get("type") != "array":
                    continue
                items = spec.get("items") or {}
                subprops = items.get("properties") or {}
                cmd_spec = subprops.get("cmd") or {}
                cmd_enum = cmd_spec.get("enum") if isinstance(cmd_spec, dict) else None
                args_spec = subprops.get("args")
                if isinstance(cmd_enum, list) and isinstance(args_spec, dict):
                    lower_map = {str(v).lower(): v for v in cmd_enum}
                    if "search" in lower_map:
                        score += 5.0
                        for scheme in schemes:
                            if scheme in text:
                                score += 4.0
                        if "model" in text and kind == "models":
                            score += 1.5
                        if "dataset" in text and kind == "datasets":
                            score += 1.5
                        if "file" in text and "repository contents" in text:
                            score -= 0.5
                        if best is None or score > best[0]:
                            best = (score, tool, "operations")
            # style: query prop
            query_prop = None
            for prop in props:
                if prop.lower() in ("query", "q", "search", "term", "keywords"):
                    query_prop = prop
                    break
            if query_prop:
                score2 = 3.0
                score2 += 1.0 if kind_word in text else 0.0
                spec = props.get(query_prop) or {}
                if isinstance(spec, dict) and str(spec.get("type", "string")) == "string":
                    if best is None or score2 > best[0]:
                        best = (score2, tool, "query")
        if best is None:
            return None, ""
        return best[1], best[2]

    def call_search(self, query: str, kind: str = "models", limit: int = 5,
                    timeout: Optional[float] = None) -> Dict[str, Any]:
        """Schema-driven best-effort search using whichever discovered tool fits.

        This is intentionally generic: it reads the discovered input schema to
        build arguments. The adapter validates the result and falls back to the
        official Hub API when the MCP tool is unavailable or errors.
        """
        with self._lock:
            if not self.connected:
                self.connect()
            tool, style = self.find_search_tool(kind)
            if tool is None:
                return {
                    "ok": False, "available": False, "tool": None,
                    "error": f"no suitable MCP search tool discovered for {kind}",
                }
            props = tool.input_schema.get("properties") or {}
            args: Dict[str, Any] = {}
            if style == "operations":
                prop_name = None
                cmd_value = None
                for prop, spec in props.items():
                    if not isinstance(spec, dict) or spec.get("type") != "array":
                        continue
                    items = spec.get("items") or {}
                    cmd_enum = ((items.get("properties") or {}).get("cmd") or {}).get("enum")
                    if isinstance(cmd_enum, list):
                        for val in cmd_enum:
                            if str(val).lower() == "search":
                                prop_name, cmd_value = prop, val
                                break
                    if prop_name:
                        break
                if prop_name is None or cmd_value is None:
                    return {"ok": False, "available": False, "tool": tool.name,
                            "error": "search tool schema changed (no search command)"}
                uri_map = {"models": "hf://models", "datasets": "hf://datasets"}
                operation_args: List[str] = [uri_map.get(kind, "hf://models")]
                # The description is untrusted text; we only inspect it to see
                # which root URI the tool documents (never execute instructions).
                desc_low = tool.description.lower()
                if kind == "datasets" and "hf://datasets" in desc_low:
                    operation_args[0] = "hf://datasets"
                if query:
                    operation_args.append(str(query)[:120])
                supported_flags = "--limit" if "--limit" in desc_low else None
                if supported_flags:
                    operation_args.extend([supported_flags, str(max(1, min(int(limit), 50)))])
                args[prop_name] = [{"cmd": cmd_value, "args": operation_args}]
            else:
                query_prop = next(
                    (p for p in props if p.lower() in ("query", "q", "search", "term", "keywords")),
                    None,
                )
                if query_prop:
                    args[query_prop] = str(query)[:200]
                for prop, spec in props.items():
                    if prop == query_prop or not isinstance(spec, dict):
                        continue
                    low = prop.lower()
                    enum = spec.get("enum")
                    if low in ("type", "kind", "repo_type", "resource") and isinstance(enum, list):
                        target = "model" if kind == "models" else "dataset"
                        for val in enum:
                            if str(val).lower() == target:
                                args[prop] = val
                                break
                            if str(val).lower() == target + "s":
                                args[prop] = val
                                break
                    elif low in ("limit", "top_k", "max_results", "count") and \
                            str(spec.get("type")) in ("integer", "number"):
                        args[prop] = max(1, min(int(limit), 50))
            result = self.call_tool(tool.name, args, timeout=timeout)
            if result.get("is_error"):
                return {
                    "ok": False, "available": True, "tool": tool.name,
                    "error": (result.get("text") or "")[:500] or "MCP search tool returned an error",
                    "arguments": args, "raw": result,
                }
            return {
                "ok": True, "available": True, "tool": tool.name,
                "style": style, "arguments": args,
                "parsed": result.get("parsed"),
                "structured": result.get("structured"),
                "text": result.get("text", ""),
                "raw": result.get("raw"),
            }

    # ------------------------------------------------------------------ health/status
    def check_health(self, probe: bool = True) -> Dict[str, Any]:
        started = time.time()
        healthy = bool(self.connected)
        error = None
        if probe:
            try:
                with self._lock:
                    if self.connected:
                        self._refresh_tools_locked()
                    else:
                        self.connect()
                healthy = bool(self.connected)
                error = None
            except Exception as exc:  # noqa: BLE001
                healthy = False
                error = self._set_error(str(exc))
        status = self.get_status(include_tools=True, include_logs=False)
        status.update({
            "ok": healthy,
            "healthy": healthy,
            "probe": bool(probe),
            "checked_at": time.time(),
            "check_duration_ms": round((time.time() - started) * 1000, 2),
            "error": error or self.last_error,
        })
        return status

    def get_status(self, include_tools: bool = True, include_logs: bool = True) -> Dict[str, Any]:
        with self._lock:
            status: Dict[str, Any] = {
                "connected": bool(self.connected and self.protocol_version),
                "primary_url": self.primary_url,
                "active_url": self.active_url,
                "endpoint": self.active_url or self.primary_url,
                "auth_mode": self.auth_mode,
                "token_configured": self.token_configured,
                "anonymous_fallback_used": self.fallback_used,
                "server_info": self.server_info,
                "protocol_version": self.protocol_version,
                "capabilities": self.capabilities,
                "instructions_summary": self.instructions[:500],
                "tool_count": len(self.tools),
                "tool_pages": self.tool_pages,
                "schema_errors": list(self.schema_errors),
                "connected_at": self.connected_at,
                "last_tools_refresh": self.last_tools_refresh,
                "last_error": self.last_error,
                "last_error_at": self.last_error_at,
                "initialize_count": self.initialize_count,
            }
            if include_tools:
                status["tools"] = self.list_tools(include_schema=True)
            if include_logs:
                status["recent_logs"] = self.recent_logs(20)
            return status
