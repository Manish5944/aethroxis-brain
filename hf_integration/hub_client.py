"""Official Hugging Face Hub API client (with optional huggingface_hub SDK).

All requests use explicit connect/read timeouts, bounded retries for transient
failures and never log or return the token. When the ``huggingface_hub`` SDK is
installed its ``HfApi`` is used for info/whoami/validation helpers (bounded by
a thread timeout), with the public Hub REST API as a transparent fallback for
list/search/cards/dataset-viewer metadata when the SDK or endpoint is slow.
"""
from __future__ import annotations

import concurrent.futures
import json
import logging
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple
from urllib.parse import quote

import requests

from hf_integration.security import (
    MAX_CARD_BYTES,
    bytes_sha256,
    redact_text,
    safe_jsonable,
    validate_repo_id,
    validate_revision,
)

logger = logging.getLogger(__name__)

HUB_BASE = "https://huggingface.co"
API_BASE = f"{HUB_BASE}/api"
DATASETS_SERVER = "https://datasets-server.huggingface.co"


class HubAPIError(Exception):
    def __init__(self, message: str, *, status_code: Optional[int] = None,
                 retryable: bool = False, not_found: bool = False):
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable
        self.not_found = not_found


class HubAuthError(HubAPIError):
    pass


class HubNotFoundError(HubAPIError):
    pass


def _short(value: Any, limit: int = 300) -> str:
    text = str(value).replace("\n", " ").strip()
    return text[:limit] + ("..." if len(text) > limit else "")


class HubClient:
    def __init__(self, token: str = "", timeout: float = 30.0, max_retries: int = 2):
        self._token = str(token or "").strip()
        self._secrets = (self._token,) if self._token else ()
        self.timeout = max(2.0, float(timeout))
        self.max_retries = max(0, int(max_retries))
        self._session = requests.Session()
        self._session.headers.update({
            "User-Agent": "aethroxis-brain-hf/1.0",
            "Accept": "application/json",
        })
        if self._token:
            self._session.headers["Authorization"] = f"Bearer {self._token}"
        self.token_configured = bool(self._token)
        self.sdk_available = False
        self._sdk_api = None
        try:
            from huggingface_hub import HfApi  # type: ignore

            self._sdk_api = HfApi(token=self._token or None)
            self.sdk_available = True
        except Exception:  # noqa: BLE001
            self._sdk_api = None

    # ------------------------------------------------------------------ internals
    def _sanitize(self, value: Any) -> str:
        return redact_text(value, self._secrets)

    def _headers(self) -> Dict[str, str]:
        headers = {"Accept": "application/json", "User-Agent": "aethroxis-brain-hf/1.0"}
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        return headers

    def _request(
        self,
        method: str,
        url: str,
        *,
        params: Optional[Any] = None,
        timeout: Optional[float] = None,
        stream: bool = False,
    ) -> requests.Response:
        last_exc: Optional[Exception] = None
        attempts = 1 + self.max_retries
        for attempt in range(1, attempts + 1):
            try:
                response = self._session.request(
                    method, url, params=params, headers=self._headers(),
                    timeout=(10.0, float(timeout or self.timeout)), stream=stream,
                )
            except requests.Timeout as exc:
                last_exc = HubAPIError(
                    f"Hugging Face Hub request timed out after {int(timeout or self.timeout)}s",
                    retryable=True,
                )
            except requests.RequestException as exc:
                last_exc = HubAPIError(
                    f"Hugging Face Hub connection failed: {type(exc).__name__}",
                    retryable=True,
                )
            else:
                status = response.status_code
                if status in (401, 403):
                    detail = _short(self._sanitize(response.text or ""), 160)
                    raise HubAuthError(
                        f"Hugging Face Hub denied access (HTTP {status})"
                        + (". Check HF_TOKEN permissions / accept the repo license." if self._token
                           else ". This repository may be gated or private; configure HF_TOKEN.")
                        + (f" [{detail}]" if detail and "Unauthorized" not in detail else ""),
                        status_code=status,
                    )
                if status == 404:
                    raise HubNotFoundError("Hugging Face repository or resource not found", status_code=404,
                                           not_found=True)
                if status == 429 or 500 <= status < 600:
                    last_exc = HubAPIError(
                        f"Hugging Face Hub temporary failure (HTTP {status})",
                        status_code=status, retryable=True,
                    )
                elif status >= 400:
                    detail = _short(self._sanitize(response.text or ""), 160)
                    raise HubAPIError(
                        f"Hugging Face Hub returned HTTP {status}: {detail or response.reason}",
                        status_code=status,
                    )
                else:
                    return response
            if attempt < attempts:
                time.sleep(min(0.5 * (2 ** (attempt - 1)), 2.0))
        raise last_exc or HubAPIError("Hugging Face Hub request failed")

    def _get_json(self, url: str, params: Optional[Any] = None,
                  timeout: Optional[float] = None, allow_404: bool = False) -> Any:
        try:
            response = self._request("GET", url, params=params, timeout=timeout)
        except HubNotFoundError:
            if allow_404:
                return None
            raise
        try:
            return response.json()
        except Exception as exc:  # noqa: BLE001
            raise HubAPIError("Hugging Face Hub returned malformed JSON") from exc

    def _run_sdk(self, fn: Callable[..., Any], *args: Any,
                 timeout: Optional[float] = None, **kwargs: Any) -> Any:
        """Run a huggingface_hub HfApi call with a hard wall-clock timeout."""
        if not self.sdk_available or self._sdk_api is None:
            raise HubAPIError("huggingface_hub SDK is not installed")
        timeout = float(timeout or min(self.timeout, 25.0))
        executor = concurrent.futures.ThreadPoolExecutor(max_workers=1,
                                                         thread_name_prefix="hf-sdk")
        future = executor.submit(fn, *args, **kwargs)
        try:
            return future.result(timeout=timeout)
        except concurrent.futures.TimeoutError as exc:
            future.cancel()
            raise HubAPIError(
                f"huggingface_hub call timed out after {int(timeout)}s", retryable=True
            ) from exc
        except Exception as exc:  # noqa: BLE001
            msg = self._sanitize(f"{type(exc).__name__}: {exc}")
            status = getattr(getattr(exc, "response", None), "status_code", None)
            retryable = status in (429, 500, 502, 503, 504) or "timeout" in msg.lower()
            if status in (401, 403):
                raise HubAuthError(
                    "Hugging Face Hub denied access (HTTP %s)." % status, status_code=status
                ) from exc
            if status == 404 or "not found" in msg.lower() or "RepositoryNotFound" in msg:
                raise HubNotFoundError("Hugging Face repository not found", status_code=404,
                                       not_found=True) from exc
            raise HubAPIError(msg[:400], status_code=status, retryable=retryable) from exc
        finally:
            executor.shutdown(wait=False)

    # ------------------------------------------------------------------ auth
    def whoami(self) -> Dict[str, Any]:
        if not self._token:
            return {
                "ok": False, "authenticated": False, "token_configured": False,
                "detail": "HF_TOKEN is not configured; anonymous access only.",
            }
        try:
            if self.sdk_available:
                info = self._run_sdk(self._sdk_api.whoami, timeout=min(self.timeout, 20.0))
                data = {
                    "name": getattr(info, "get", lambda *_: None)("name") if isinstance(info, dict)
                    else getattr(info, "name", None),
                    "type": getattr(info, "get", lambda *_: None)("type") if isinstance(info, dict)
                    else getattr(info, "type", None),
                    "orgs": [o.get("name") if isinstance(o, dict) else getattr(o, "name", None)
                             for o in ((info.get("orgs") if isinstance(info, dict) else getattr(info, "orgs", [])) or [])],
                }
            else:
                data = self._get_json(f"{API_BASE}/whoami-v2", timeout=min(self.timeout, 20.0))
            return {
                "ok": True, "authenticated": True, "token_configured": True,
                "account": data.get("name"), "account_type": data.get("type"),
                "org_count": len(data.get("orgs") or []),
                "source": "huggingface_hub" if self.sdk_available else "hub_api",
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "ok": False, "authenticated": False, "token_configured": True,
                "error": self._sanitize(str(exc))[:300],
            }

    def hub_reachable(self) -> bool:
        try:
            response = self._request(
                "GET", f"{API_BASE}/models", params={"limit": 1}, timeout=min(self.timeout, 8.0)
            )
            return response.status_code == 200
        except Exception:  # noqa: BLE001
            return False

    # ------------------------------------------------------------------ models
    def list_models(self, *, search: Optional[str] = None, author: Optional[str] = None,
                    pipeline_tag: Optional[str] = None, library: Optional[str] = None,
                    filters: Optional[Iterable[str]] = None, sort: str = "downloads",
                    direction: int = -1, limit: int = 10, skip: int = 0) -> List[Dict[str, Any]]:
        params: List[Tuple[str, Any]] = []
        if search:
            params.append(("search", search))
        if author:
            params.append(("author", author))
        if pipeline_tag:
            params.append(("pipeline_tag", pipeline_tag))
        if library:
            params.append(("library", library))
        for f in (filters or []):
            params.append(("filter", f))
        params.extend([
            ("sort", sort), ("direction", str(direction)),
            ("limit", str(max(1, min(int(limit), 100)))), ("skip", str(max(0, int(skip)))),
            ("full", "true"),
        ])
        data = self._get_json(f"{API_BASE}/models", params=params)
        if not isinstance(data, list):
            raise HubAPIError("Hugging Face model list response was malformed")
        return [m for m in data if isinstance(m, dict)]

    def model_info(self, repo_id: str, revision: Optional[str] = None,
                   *, prefer_sdk: bool = True) -> Dict[str, Any]:
        repo_id = validate_repo_id(repo_id, "model")
        revision = validate_revision(revision)
        sdk_error: Optional[str] = None
        if prefer_sdk and self.sdk_available:
            try:
                kwargs: Dict[str, Any] = {"files_metadata": True}
                if revision:
                    kwargs["revision"] = revision
                info = self._run_sdk(self._sdk_api.model_info, repo_id, **kwargs)
                return self._model_info_from_sdk(info)
            except HubAuthError:
                raise
            except HubNotFoundError:
                raise
            except Exception as exc:  # noqa: BLE001
                sdk_error = self._sanitize(str(exc))[:200]
        params = [("blobs", "true")]
        if revision:
            params.append(("revision", revision))
        data = self._get_json(f"{API_BASE}/models/{quote(repo_id, safe='/')}", params=params)
        if not isinstance(data, dict):
            raise HubAPIError("Hugging Face model info response was malformed")
        if sdk_error:
            data = {**data, "_sdk_fallback_reason": sdk_error}
        data.setdefault("id", repo_id)
        return data

    def _model_info_from_sdk(self, info: Any) -> Dict[str, Any]:
        siblings = []
        for sib in (getattr(info, "siblings", None) or []):
            siblings.append({
                "rfilename": getattr(sib, "rfilename", None),
                "size": getattr(sib, "size", None),
                "lfs": safe_jsonable(getattr(sib, "lfs", None)),
            })
        out = {
            "id": getattr(info, "id", None),
            "author": getattr(info, "author", None),
            "sha": getattr(info, "sha", None),
            "lastModified": safe_jsonable(getattr(info, "lastModified", None)),
            "createdAt": safe_jsonable(getattr(info, "createdAt", None)),
            "private": bool(getattr(info, "private", False)),
            "gated": safe_jsonable(getattr(info, "gated", None)),
            "disabled": bool(getattr(info, "disabled", False)),
            "downloads": getattr(info, "downloads", None),
            "likes": getattr(info, "likes", None),
            "library_name": getattr(info, "library_name", None),
            "pipeline_tag": getattr(info, "pipeline_tag", None),
            "tags": list(getattr(info, "tags", None) or []),
            "cardData": safe_jsonable(getattr(info, "cardData", None) or {}),
            "config": safe_jsonable(getattr(info, "config", None) or {}),
            "siblings": siblings,
            "safetensors": safe_jsonable(getattr(info, "safetensors", None)),
            "spaces": list(getattr(info, "spaces", None) or []),
            "source": "huggingface_hub",
        }
        return out

    # ------------------------------------------------------------------ datasets
    def list_datasets(self, *, search: Optional[str] = None, author: Optional[str] = None,
                      filters: Optional[Iterable[str]] = None, sort: str = "downloads",
                      direction: int = -1, limit: int = 10, skip: int = 0,
                      full: bool = True) -> List[Dict[str, Any]]:
        params: List[Tuple[str, Any]] = []
        if search:
            params.append(("search", search))
        if author:
            params.append(("author", author))
        for f in (filters or []):
            params.append(("filter", f))
        params.extend([
            ("sort", sort), ("direction", str(direction)),
            ("limit", str(max(1, min(int(limit), 100)))), ("skip", str(max(0, int(skip)))),
        ])
        if full:
            params.append(("full", "true"))
        data = self._get_json(f"{API_BASE}/datasets", params=params)
        if not isinstance(data, list):
            raise HubAPIError("Hugging Face dataset list response was malformed")
        return [d for d in data if isinstance(d, dict)]

    def dataset_info(self, repo_id: str, revision: Optional[str] = None,
                     *, prefer_sdk: bool = True) -> Dict[str, Any]:
        repo_id = validate_repo_id(repo_id, "dataset")
        revision = validate_revision(revision)
        sdk_error: Optional[str] = None
        if prefer_sdk and self.sdk_available:
            try:
                kwargs: Dict[str, Any] = {"files_metadata": True}
                if revision:
                    kwargs["revision"] = revision
                info = self._run_sdk(self._sdk_api.dataset_info, repo_id, **kwargs)
                data = self._dataset_info_from_sdk(info)
                # SDK dataset_info does not include viewer splits/features in all versions;
                # direct REST gives extra fields when available, but do not fail if slow.
                return data
            except HubAuthError:
                raise
            except HubNotFoundError:
                raise
            except Exception as exc:  # noqa: BLE001
                sdk_error = self._sanitize(str(exc))[:200]
        params = [("blobs", "true")]
        if revision:
            params.append(("revision", revision))
        data = self._get_json(f"{API_BASE}/datasets/{quote(repo_id, safe='/')}", params=params)
        if not isinstance(data, dict):
            raise HubAPIError("Hugging Face dataset info response was malformed")
        if sdk_error:
            data = {**data, "_sdk_fallback_reason": sdk_error}
        data.setdefault("id", repo_id)
        return data

    def _dataset_info_from_sdk(self, info: Any) -> Dict[str, Any]:
        siblings = []
        for sib in (getattr(info, "siblings", None) or []):
            siblings.append({
                "rfilename": getattr(sib, "rfilename", None),
                "size": getattr(sib, "size", None),
                "lfs": safe_jsonable(getattr(sib, "lfs", None)),
            })
        card = safe_jsonable(getattr(info, "cardData", None) or {})
        out = {
            "id": getattr(info, "id", None),
            "author": getattr(info, "author", None),
            "sha": getattr(info, "sha", None),
            "lastModified": safe_jsonable(getattr(info, "lastModified", None)),
            "createdAt": safe_jsonable(getattr(info, "createdAt", None)),
            "private": bool(getattr(info, "private", False)),
            "gated": safe_jsonable(getattr(info, "gated", None)),
            "disabled": bool(getattr(info, "disabled", False)),
            "downloads": getattr(info, "downloads", None),
            "likes": getattr(info, "likes", None),
            "tags": list(getattr(info, "tags", None) or []),
            "cardData": card,
            "siblings": siblings,
            "source": "huggingface_hub",
        }
        for attr in ("description", "paperswithcode_id", "citation"):
            val = getattr(info, attr, None)
            if val:
                out[attr] = val
        return out

    def dataset_tree(self, repo_id: str, revision: Optional[str] = None) -> List[Dict[str, Any]]:
        repo_id = validate_repo_id(repo_id, "dataset")
        rev = revision or "main"
        data = self._get_json(
            f"{API_BASE}/datasets/{quote(repo_id, safe='/')}/tree/{quote(rev, safe='')}",
            params={"recursive": "true"},
            allow_404=True,
        )
        return [item for item in (data or []) if isinstance(item, dict)]

    def dataset_parquet(self, repo_id: str) -> Dict[str, Any]:
        repo_id = validate_repo_id(repo_id, "dataset")
        data = self._get_json(
            f"{API_BASE}/datasets/{quote(repo_id, safe='/')}/parquet", allow_404=True
        )
        return data if isinstance(data, dict) else {}

    def dataset_server_info(self, dataset_id: str) -> Dict[str, Any]:
        repo_id = validate_repo_id(dataset_id, "dataset")
        try:
            data = self._get_json(
                f"{DATASETS_SERVER}/info", params={"dataset": repo_id},
                timeout=min(self.timeout, 25.0), allow_404=True,
            )
        except HubAuthError:
            raise
        except HubAPIError:
            return {}
        return data if isinstance(data, dict) else {}

    def dataset_splits(self, dataset_id: str) -> Dict[str, Any]:
        repo_id = validate_repo_id(dataset_id, "dataset")
        try:
            data = self._get_json(
                f"{DATASETS_SERVER}/splits", params={"dataset": repo_id},
                timeout=min(self.timeout, 25.0), allow_404=True,
            )
        except HubAuthError:
            raise
        except HubAPIError:
            return {}
        return data if isinstance(data, dict) else {}

    def dataset_first_rows(self, dataset_id: str, config: str, split: str,
                           timeout: Optional[float] = None) -> Dict[str, Any]:
        repo_id = validate_repo_id(dataset_id, "dataset")
        try:
            data = self._get_json(
                f"{DATASETS_SERVER}/first-rows",
                params={"dataset": repo_id, "config": config, "split": split},
                timeout=min(self.timeout, 25.0) if timeout is None else timeout,
                allow_404=True,
            )
        except HubAuthError:
            raise
        except HubAPIError:
            return {}
        return data if isinstance(data, dict) else {}

    # ------------------------------------------------------------------ cards
    def fetch_card(self, repo_id: str, repo_type: str = "model",
                   revision: Optional[str] = None, max_bytes: int = MAX_CARD_BYTES) -> Dict[str, Any]:
        """Fetch README/model/dataset card text with a hard size limit."""
        kind = "datasets" if repo_type == "dataset" else "models"
        repo_id = validate_repo_id(repo_id, repo_type)
        rev = validate_revision(revision) or "main"
        encoded_repo = quote(repo_id, safe="/")
        encoded_rev = quote(rev, safe="")
        url = f"{HUB_BASE}/{kind}/{encoded_repo}/raw/{encoded_rev}/README.md"
        try:
            response = self._request("GET", url, timeout=min(self.timeout, 25.0), stream=True)
        except HubNotFoundError:
            return {
                "ok": False, "found": False, "url": url,
                "error": f"{repo_type} card (README.md) not found",
                "content": "", "sha256": None, "size": 0, "truncated": False,
            }
        raw = bytearray()
        truncated = False
        try:
            for chunk in response.iter_content(chunk_size=16384):
                if not chunk:
                    continue
                remaining = max_bytes - len(raw)
                if remaining <= 0:
                    truncated = True
                    break
                raw.extend(chunk[:remaining])
                if len(raw) >= max_bytes:
                    truncated = True
                    break
        finally:
            response.close()
        data = bytes(raw)
        text = data.decode("utf-8", errors="replace")
        return {
            "ok": True, "found": True, "url": url,
            "repo_id": repo_id, "repo_type": repo_type, "revision": rev,
            "content": text, "sha256": bytes_sha256(data), "size": len(data),
            "truncated": truncated, "content_type": response.headers.get("content-type"),
        }

    def close(self) -> None:
        try:
            self._session.close()
        except Exception:  # noqa: BLE001
            pass
