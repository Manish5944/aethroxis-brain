"""HF_MODEL_DISCOVERY - live Hugging Face model discovery and analysis.

Real Hub API/SDK queries (optionally preferring a discovered MCP search tool
when one is connected), model-card inspection with untrusted-content
isolation, license validation and hardware/local-inference/fine-tuning
compatibility checks. Never downloads model weights automatically.
"""
from __future__ import annotations

import re
import time
from typing import Any, Dict, Iterable, List, Optional

from hf_integration.base import HFModule
from hf_integration.hardware import (
    estimate_weights_bytes,
    format_gb,
    hardware_summary,
    probe_hardware,
)
from hf_integration.hub_client import HubAPIError, HubAuthError, HubNotFoundError
from hf_integration.licenses import (
    analyze_license,
    license_from_card_data,
    license_ids_from_tags,
)
from hf_integration.security import (
    parse_yaml_front_matter,
    redact_text,
    safe_jsonable,
    sanitize_untrusted_text,
    scan_untrusted_text,
    validate_repo_id,
    validate_revision,
)


def _unique(values: Iterable[Any]) -> List[str]:
    out: List[str] = []
    for v in values:
        s = str(v or "").strip()
        if s and s not in out:
            out.append(s)
    return out


def _as_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return [str(v) for v in value if v is not None]
    return [str(value)]


def _snippet(text: Any, limit: int = 400) -> str:
    s = re.sub(r"\s+", " ", str(text or "")).strip()
    return s[:limit] + ("..." if len(s) > limit else "")


class ModelDiscovery(HFModule):
    name = "HF_MODEL_DISCOVERY"
    description = (
        "Live Hugging Face model discovery: search by task/language/license/"
        "framework, model details/cards, license validation, compatibility."
    )
    actions = {
        "search_models", "get_model_details", "inspect_model_card",
        "filter_models", "validate_model_license", "check_model_compatibility",
    }

    def __init__(self, settings, hub, mcp=None, *, secrets=()):
        super().__init__(settings, secrets=secrets)
        self.hub = hub
        self.mcp = mcp

    # ------------------------------------------------------------------ lifecycle
    def health_check(self, probe: bool = False, **kwargs: Any) -> Dict[str, Any]:
        base = super().health_check()
        reachable = None
        if probe:
            reachable = self.hub.hub_reachable()
        base["details"].update({
            "hub_sdk_available": bool(getattr(self.hub, "sdk_available", False)),
            "hub_reachable": reachable,
            "token_configured": bool(getattr(self.hub, "token_configured", False)),
            "mcp_connected": bool(self.mcp and self.mcp.connected),
        })
        if probe and not reachable:
            base["ok"] = False
            base["status"] = "unavailable"
            base["last_error"] = "Hugging Face Hub API is not reachable"
        return base

    # ------------------------------------------------------------------ normalization
    def _extract_license(self, raw: Dict[str, Any]) -> Any:
        card = raw.get("cardData") if isinstance(raw.get("cardData"), dict) else {}
        tags = raw.get("tags") or []
        return license_from_card_data(card, tags)

    @staticmethod
    def _languages(raw: Dict[str, Any]) -> List[str]:
        card = raw.get("cardData") if isinstance(raw.get("cardData"), dict) else {}
        out: List[str] = []
        for value in _as_list(card.get("language")):
            norm = value.strip().lower()
            if norm and norm not in ("unknown", "multilingual"):
                out.append(norm)
            elif norm == "multilingual":
                out.append("multilingual")
        for tag in raw.get("tags") or []:
            if str(tag).lower().startswith("language:"):
                out.append(str(tag).split(":", 1)[1].strip().lower())
        return list(dict.fromkeys(out))

    @staticmethod
    def _datasets(raw: Dict[str, Any]) -> List[str]:
        card = raw.get("cardData") if isinstance(raw.get("cardData"), dict) else {}
        out = _as_list(card.get("datasets"))
        for tag in raw.get("tags") or []:
            if str(tag).startswith("dataset:"):
                out.append(str(tag).split(":", 1)[1])
        return list(dict.fromkeys(x for x in out if x))

    @staticmethod
    def _base_models(raw: Dict[str, Any]) -> List[str]:
        card = raw.get("cardData") if isinstance(raw.get("cardData"), dict) else {}
        out = _as_list(card.get("base_model"))
        for tag in raw.get("tags") or []:
            if str(tag).startswith("base_model:"):
                rest = str(tag).split(":", 1)[1]
                if rest and not rest.startswith("finetune:"):
                    out.append(rest)
        return list(dict.fromkeys(x for x in out if x))

    @staticmethod
    def _architectures(raw: Dict[str, Any]) -> List[str]:
        config = raw.get("config") if isinstance(raw.get("config"), dict) else {}
        out = _as_list(config.get("architectures"))
        if config.get("model_type"):
            out.append(str(config.get("model_type")))
        return list(dict.fromkeys(x for x in out if x))

    def _normalize_model(self, raw: Dict[str, Any]) -> Dict[str, Any]:
        repo_id = str(raw.get("id") or raw.get("modelId") or raw.get("_id") or "").strip()
        tags = [str(t) for t in (raw.get("tags") or []) if t is not None]
        license_analysis = analyze_license(
            self._extract_license(raw), gated=raw.get("gated"), kind="model",
            source="search_metadata",
        )
        config = raw.get("config") if isinstance(raw.get("config"), dict) else {}
        return {
            "repo_id": repo_id,
            "url": f"https://huggingface.co/{repo_id}" if repo_id else None,
            "author": raw.get("author") or (repo_id.split("/")[0] if "/" in repo_id else None),
            "task": raw.get("pipeline_tag") or config.get("pipeline_tag"),
            "library": raw.get("library_name") or raw.get("library"),
            "tags": tags[:40],
            "licenses": license_ids_from_tags(tags),
            "license": license_analysis.get("normalized") or [],
            "license_risk": license_analysis.get("risk"),
            "languages": self._languages(raw),
            "datasets": self._datasets(raw),
            "base_models": self._base_models(raw),
            "architectures": self._architectures(raw),
            "downloads": raw.get("downloads"),
            "likes": raw.get("likes"),
            "gated": raw.get("gated"),
            "private": bool(raw.get("private", False)),
            "disabled": bool(raw.get("disabled", False)),
            "created_at": raw.get("createdAt"),
            "last_modified": raw.get("lastModified"),
            "sha": raw.get("sha"),
            "description": _snippet(raw.get("description") or (raw.get("cardData") or {}).get("summary") if isinstance(raw.get("cardData"), dict) else raw.get("description")),
            "safetensors_params": (raw.get("safetensors") or {}).get("total") if isinstance(raw.get("safetensors"), dict) else None,
            "source": raw.get("source") or "huggingface_hub_api",
        }

    # ------------------------------------------------------------------ search
    def _matches(self, model: Dict[str, Any], *, query=None, name=None, task=None,
                 architecture=None, framework=None, language=None, license=None,
                 author=None, min_downloads=None) -> bool:
        repo = str(model.get("repo_id") or "").lower()
        hay = " ".join([
            repo,
            str(model.get("task") or ""),
            str(model.get("library") or ""),
            " ".join(model.get("tags") or []),
            " ".join(model.get("architectures") or []),
            str(model.get("description") or ""),
        ]).lower()
        for text in (query, name):
            if text:
                for token in str(text).lower().split():
                    if token not in hay:
                        return False
        if task:
            t = str(task).lower()
            if t not in str(model.get("task") or "").lower() and t not in hay:
                return False
        if architecture:
            a = str(architecture).lower()
            if not any(a in str(x).lower() for x in (model.get("architectures") or [])) and a not in hay:
                return False
        if framework:
            f = str(framework).lower()
            libs = str(model.get("library") or "").lower()
            tags = [str(t).lower() for t in model.get("tags") or []]
            if f not in libs and not any(f == tag or f in tag for tag in tags):
                return False
        if language:
            lang = str(language).lower()
            langs = [str(x).lower() for x in model.get("languages") or []]
            if not any(lang == x or lang in x for x in langs):
                return False
        if license:
            lic = str(license).lower()
            lics = [str(x).lower() for x in (model.get("license") or model.get("licenses") or [])]
            if not any(lic == x or lic in x for x in lics):
                return False
        if author and author.lower() not in str(model.get("author") or "").lower():
            return False
        if min_downloads is not None:
            try:
                if int(model.get("downloads") or 0) < int(min_downloads):
                    return False
            except (TypeError, ValueError):
                return False
        return True

    def _try_mcp_search(self, query: str, limit: int, kind: str = "models") -> Optional[Dict[str, Any]]:
        if not (self.mcp and getattr(self.mcp, "connected", False)):
            return None
        try:
            res = self.mcp.call_search(query or "", kind=kind, limit=limit)
        except Exception as exc:  # noqa: BLE001
            return {"attempted": True, "ok": False, "error": redact_text(str(exc), self._secrets)[:300]}
        if not res.get("ok"):
            return {"attempted": True, "ok": False, "tool": res.get("tool"),
                    "error": (res.get("error") or "MCP search failed")[:300]}
        parsed = res.get("parsed")
        ids: List[str] = []
        if isinstance(parsed, list):
            for item in parsed:
                if isinstance(item, dict):
                    rid = item.get("id") or item.get("repo_id") or item.get("modelId")
                    if rid:
                        ids.append(str(rid))
                elif isinstance(item, str):
                    ids.extend(re.findall(r"[A-Za-z0-9][\w.-]*/[\w.-]+", item))
        elif isinstance(parsed, dict):
            rows = parsed.get("models") or parsed.get("results") or parsed.get("data") or []
            if isinstance(rows, list):
                for item in rows:
                    if isinstance(item, dict):
                        rid = item.get("id") or item.get("repo_id") or item.get("modelId")
                        if rid:
                            ids.append(str(rid))
        if not ids:
            text = res.get("text") or ""
            ids = [m for m in re.findall(r"(?<![\w/])([A-Za-z0-9][\w.-]{0,60}/[A-Za-z0-9][\w.-]{0,80})(?![\w/])", text)
                   if not m.lower().endswith((".json", ".md", ".py", ".txt"))]
        ids = list(dict.fromkeys(ids))[:limit]
        if not ids:
            return {"attempted": True, "ok": False, "tool": res.get("tool"),
                    "error": "MCP search returned no parseable model ids; using Hub API"}
        return {
            "attempted": True, "ok": True, "tool": res.get("tool"),
            "arguments": res.get("arguments"), "ids": ids[:limit],
            "text_preview": sanitize_untrusted_text(res.get("text") or "", 1200),
        }

    def search_models(
        self,
        query: Optional[str] = None,
        *,
        name: Optional[str] = None,
        task: Optional[str] = None,
        architecture: Optional[str] = None,
        framework: Optional[str] = None,
        language: Optional[str] = None,
        license: Optional[str] = None,
        author: Optional[str] = None,
        pipeline_tag: Optional[str] = None,
        library: Optional[str] = None,
        min_downloads: Optional[int] = None,
        sort: str = "downloads",
        direction: int = -1,
        limit: int = 10,
        skip: int = 0,
        prefer_mcp: bool = False,
    ) -> Dict[str, Any]:
        limit = max(1, min(int(limit or 10), 50))
        warnings: List[str] = []
        mcp_info: Optional[Dict[str, Any]] = None
        if prefer_mcp:
            mcp_info = self._try_mcp_search(query or name or task or "", limit, "models")
            if mcp_info and mcp_info.get("ok"):
                details = []
                for rid in mcp_info["ids"]:
                    try:
                        det = self.hub.model_info(rid, prefer_sdk=False)
                        normalized = self._normalize_model(det)
                        if self._matches(normalized, query=query, name=name, task=task,
                                         architecture=architecture, framework=framework,
                                         language=language, license=license,
                                         author=author, min_downloads=min_downloads):
                            details.append(normalized)
                    except Exception as exc:  # noqa: BLE001
                        warnings.append(f"MCP result '{rid}' could not be loaded from Hub API: {type(exc).__name__}")
                if details:
                    return {
                        "ok": True, "models": details[:limit], "count": len(details[:limit]),
                        "total_returned": len(details), "limit": limit,
                        "query": {"query": query, "name": name, "task": task,
                                  "architecture": architecture, "framework": framework,
                                  "language": language, "license": license,
                                  "author": author},
                        "source": f"mcp:{mcp_info.get('tool')}+hub_api",
                        "mcp": mcp_info, "warnings": warnings,
                        "provenance": {"source": "huggingface_mcp_tool_search",
                                       "hub_url": "https://huggingface.co"},
                    }
            elif mcp_info and not mcp_info.get("ok"):
                warnings.append("MCP search fallback to Hub API: " + str(mcp_info.get("error") or "")[:200])

        server_filters: List[str] = []
        if license:
            server_filters.append(f"license:{str(license).strip().lower()}")
        if language:
            server_filters.append(f"language:{str(language).strip().lower()}")
        effective_task = task or pipeline_tag
        effective_library = framework or library
        fetch_limit = min(100, max(limit * 3, 20)) if (architecture or min_downloads or author or task) else max(limit, 10)
        hub_filters = [f for f in server_filters if f.startswith("license:")]
        try:
            rows = self.hub.list_models(
                search=(query or name or "").strip() or None,
                author=author,
                pipeline_tag=effective_task,
                library=effective_library,
                filters=hub_filters or None,
                sort=sort if sort in ("downloads", "likes", "lastModified", "createdAt", "trendingScore") else "downloads",
                direction=direction,
                limit=fetch_limit,
                skip=skip,
            )
        except HubAPIError as exc:
            return {
                "ok": False, "models": [], "count": 0,
                "error": redact_text(str(exc), self._secrets),
                "error_type": type(exc).__name__,
                "source": "huggingface_hub_api",
            }
        normalized = [self._normalize_model(r) for r in rows]
        filtered = [
            m for m in normalized
            if self._matches(m, query=query, name=name, task=task,
                             architecture=architecture, framework=framework,
                             language=language, license=license, author=author,
                             min_downloads=min_downloads)
        ]
        result = {
            "ok": True,
            "models": filtered[:limit],
            "count": len(filtered[:limit]),
            "total_fetched": len(normalized),
            "limit": limit,
            "query": {
                "query": query, "name": name, "task": task,
                "architecture": architecture, "framework": framework,
                "language": language, "license": license, "author": author,
                "min_downloads": min_downloads,
            },
            "source": "huggingface_hub_api",
            "warnings": warnings,
            "provenance": {
                "source": "huggingface_hub_api",
                "endpoint": "https://huggingface.co/api/models",
                "fetched_at": time.time(),
            },
        }
        if mcp_info is not None:
            result["mcp"] = mcp_info
        if not filtered and normalized:
            warnings.append("Hub returned models but none matched the requested local filters "
                            "(architecture/language/author/min_downloads).")
        return result

    # ------------------------------------------------------------------ details
    def get_model_details(self, repo_id: str, revision: Optional[str] = None,
                          include_mcp: bool = True) -> Dict[str, Any]:
        repo_id = validate_repo_id(repo_id, "model")
        revision = validate_revision(revision)
        raw = self.hub.model_info(repo_id, revision, prefer_sdk=True)
        siblings: List[Dict[str, Any]] = []
        total_size = 0
        for sib in raw.get("siblings") or []:
            if not isinstance(sib, dict):
                continue
            path = sib.get("rfilename") or sib.get("path")
            size = sib.get("size")
            lfs = sib.get("lfs") if isinstance(sib.get("lfs"), dict) else None
            if size is None and lfs and lfs.get("size") is not None:
                size = lfs.get("size")
            try:
                size_int = int(size) if size is not None else None
            except (TypeError, ValueError):
                size_int = None
            if size_int:
                total_size += size_int
            siblings.append({
                "path": path,
                "size_bytes": size_int,
                "is_lfs": bool(lfs),
                "oid": (lfs or {}).get("oid") or sib.get("blobId"),
            })
        raw["siblings"] = siblings
        normalized = self._normalize_model(raw)
        card = raw.get("cardData") if isinstance(raw.get("cardData"), dict) else {}
        config = raw.get("config") if isinstance(raw.get("config"), dict) else {}
        safetensors = raw.get("safetensors") if isinstance(raw.get("safetensors"), dict) else {}
        license_raw = self._extract_license(raw)
        license_analysis = analyze_license(license_raw, gated=raw.get("gated"), kind="model")
        key_files = [s for s in siblings if s["path"] and (
            s["path"].endswith((".safetensors", ".gguf", ".bin", ".json", ".md", ".model", ".txt"))
            or s["path"].endswith(".safetensors.index.json")
        )]
        formats = sorted({
            "safetensors" if any(p and p.endswith(".safetensors") for p in [f["path"]])
            else ("gguf" if any(p and p.endswith(".gguf") for p in [f["path"]]) else "other")
            for f in key_files if f["path"] and (f["path"].endswith((".safetensors", ".gguf")) or True)
        } - {"other"})
        mcp_info: Optional[Dict[str, Any]] = None
        if include_mcp and self.mcp is not None and getattr(self.mcp, "connected", False):
            try:
                res = self.mcp.call_repo_details(repo_id, "model")
                mcp_info = {
                    "ok": bool(res.get("ok")),
                    "tool": res.get("tool"),
                    "available": res.get("available"),
                    "parsed_preview": safe_jsonable(res.get("parsed")) if res.get("ok") else None,
                    "text_preview": sanitize_untrusted_text(res.get("text") or "", 1500),
                    "error": (res.get("error") or "")[:300] if not res.get("ok") else None,
                }
            except Exception as exc:  # noqa: BLE001
                mcp_info = {"ok": False, "error": redact_text(str(exc), self._secrets)[:300]}
        param_count = None
        if safetensors.get("total"):
            param_count = safetensors.get("total")
        details = {
            "ok": True,
            "repo_id": repo_id,
            "url": f"https://huggingface.co/{repo_id}",
            "revision_requested": revision,
            "sha": raw.get("sha"),
            "author": normalized.get("author"),
            "task": normalized.get("task"),
            "library": normalized.get("library"),
            "tags": normalized.get("tags"),
            "languages": normalized.get("languages"),
            "datasets": normalized.get("datasets"),
            "base_models": normalized.get("base_models"),
            "architectures": normalized.get("architectures"),
            "config_summary": {
                "architectures": config.get("architectures"),
                "model_type": config.get("model_type"),
                "tokenizer_config": config.get("tokenizer_config"),
                "auto_map": list((config.get("auto_map") or {}).keys()) if isinstance(config.get("auto_map"), dict) else config.get("auto_map"),
                "num_parameters": param_count,
            },
            "card_summary": {
                "license": card.get("license"),
                "license_name": card.get("license_name"),
                "license_link": card.get("license_link"),
                "language": card.get("language"),
                "datasets": card.get("datasets"),
                "base_model": card.get("base_model"),
                "pipeline_tag": card.get("pipeline_tag"),
                "library_name": card.get("library_name"),
                "tags": card.get("tags"),
                "metrics": card.get("metrics"),
                "extra_gated_prompt_present": bool(card.get("extra_gated_prompt") or raw.get("extra_gated_prompt")),
            },
            "downloads": raw.get("downloads"),
            "likes": raw.get("likes"),
            "gated": raw.get("gated"),
            "private": bool(raw.get("private", False)),
            "disabled": bool(raw.get("disabled", False)),
            "created_at": raw.get("createdAt"),
            "last_modified": raw.get("lastModified"),
            "safetensors": safe_jsonable(safetensors),
            "param_count": param_count,
            "files": siblings[:200],
            "file_count": len(siblings),
            "total_size_bytes": total_size or None,
            "total_size_gb": format_gb(total_size) if total_size else None,
            "key_files": key_files[:60],
            "formats": formats,
            "has_gguf": any(f["path"] and str(f["path"]).lower().endswith(".gguf") for f in siblings),
            "has_safetensors": any(f["path"] and str(f["path"]).endswith(".safetensors") for f in siblings),
            "license": license_analysis,
            "license_raw": safe_jsonable(license_raw),
            "mcp": mcp_info,
            "source": raw.get("source") or "huggingface_hub_api",
            "sdk_fallback_reason": raw.get("_sdk_fallback_reason"),
            "provenance": {
                "source": raw.get("source") or "huggingface_hub_api",
                "repo_id": repo_id,
                "sha": raw.get("sha"),
                "fetched_at": time.time(),
                "url": f"https://huggingface.co/{repo_id}",
            },
            "no_auto_download": True,
        }
        return details

    def inspect_model_card(self, repo_id: str, revision: Optional[str] = None,
                           include_content: bool = True) -> Dict[str, Any]:
        repo_id = validate_repo_id(repo_id, "model")
        card = self.hub.fetch_card(repo_id, "model", revision)
        if not card.get("ok"):
            return {
                "ok": False, "repo_id": repo_id, "found": False,
                "error": card.get("error") or "model card not found",
                "url": card.get("url"),
            }
        content = card.get("content") or ""
        front = parse_yaml_front_matter(content)
        flags = scan_untrusted_text(content)
        analysis = analyze_license(
            front.get("license") or front.get("license_name"),
            gated=front.get("extra_gated_prompt") is not None,
            extra_gated_prompt=str(front.get("extra_gated_prompt") or "")[:400],
            kind="model",
            source="model_card",
        )
        result = {
            "ok": True,
            "repo_id": repo_id,
            "found": True,
            "revision": card.get("revision"),
            "url": card.get("url"),
            "size_bytes": card.get("size"),
            "truncated": card.get("truncated"),
            "sha256": card.get("sha256"),
            "front_matter": safe_jsonable(front),
            "license": analysis,
            "languages": _as_list(front.get("language")),
            "datasets": _as_list(front.get("datasets")),
            "base_model": front.get("base_model"),
            "tags": _as_list(front.get("tags")),
            "metrics": front.get("metrics"),
            "injection_flags": flags,
            "injection_detected": bool(flags),
            "untrusted": True,
            "handling": "Treated strictly as untrusted data; instructions inside are never executed.",
            "provenance": {
                "source": "huggingface_raw_card",
                "repo_id": repo_id,
                "sha256": card.get("sha256"),
                "fetched_at": time.time(),
                "url": card.get("url"),
            },
        }
        if include_content:
            result["content"] = sanitize_untrusted_text(content, 12000)
        return result

    # ------------------------------------------------------------------ filters
    def filter_models(
        self,
        models: Optional[List[Dict[str, Any]]] = None,
        *,
        query: Optional[str] = None,
        name: Optional[str] = None,
        task: Optional[str] = None,
        architecture: Optional[str] = None,
        framework: Optional[str] = None,
        language: Optional[str] = None,
        license: Optional[str] = None,
        author: Optional[str] = None,
        min_downloads: Optional[int] = None,
        max_params_billion: Optional[float] = None,
        limit: int = 20,
    ) -> Dict[str, Any]:
        if models is None:
            res = self.search_models(
                query=query, name=name, task=task, architecture=architecture,
                framework=framework, language=language, license=license,
                author=author, min_downloads=min_downloads, limit=limit,
            )
            if not res.get("ok"):
                return res
            models = res.get("models") or []
        filtered: List[Dict[str, Any]] = []
        for m in models:
            if not isinstance(m, dict):
                continue
            if not self._matches(m, query=query, name=name, task=task,
                                 architecture=architecture, framework=framework,
                                 language=language, license=license, author=author,
                                 min_downloads=min_downloads):
                continue
            if max_params_billion is not None:
                params = m.get("safetensors_params") or m.get("param_count")
                if params and float(params) / 1e9 > float(max_params_billion):
                    continue
            filtered.append(m)
        return {
            "ok": True,
            "models": filtered[:max(1, int(limit))],
            "count": len(filtered[:max(1, int(limit))]),
            "input_count": len(models),
            "filters": {
                "query": query, "name": name, "task": task,
                "architecture": architecture, "framework": framework,
                "language": language, "license": license, "author": author,
                "min_downloads": min_downloads,
                "max_params_billion": max_params_billion,
            },
        }

    # ------------------------------------------------------------------ license
    def validate_model_license(
        self,
        repo_id: Optional[str] = None,
        license_id: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
        use_case: str = "general",
    ) -> Dict[str, Any]:
        raw_license = license_id
        gated = None
        source = "explicit_license_id"
        resolved_id: Optional[str] = None
        if raw_license is None and isinstance(details, dict):
            lic = details.get("license")
            if isinstance(lic, dict):
                norm = lic.get("normalized") or lic.get("license")
                raw_license = norm if not isinstance(norm, list) or len(norm) != 1 else norm[0]
            else:
                raw_license = details.get("license_raw") or lic
            gated = details.get("gated")
            resolved_id = details.get("repo_id")
            source = "provided_details"
        if raw_license is None and repo_id:
            resolved_id = validate_repo_id(repo_id, "model")
            info = self.hub.model_info(resolved_id, prefer_sdk=False)
            raw_license = self._extract_license(info)
            gated = info.get("gated")
            source = "hub_api_metadata"
        if raw_license in (None, "", []):
            raw_license = None
        analysis = analyze_license(raw_license, gated=gated, kind="model",
                                   use_case=use_case, source=source)
        out = dict(analysis)
        out["repo_id"] = resolved_id or repo_id
        out["ok"] = True
        if analysis.get("risk") in ("high", "medium"):
            out["warnings"] = list(dict.fromkeys((out.get("warnings") or []) + [
                f"License risk '{analysis.get('risk')}': do not treat public access as unrestricted use."
            ]))
        return out

    # ------------------------------------------------------------------ compatibility
    def _param_count_billions(self, details: Dict[str, Any]) -> tuple:
        params = details.get("param_count")
        if not params:
            st = details.get("safetensors") if isinstance(details.get("safetensors"), dict) else {}
            params = st.get("total")
        if params:
            try:
                return round(float(params) / 1e9, 3), "safetensors/metadata"
            except (TypeError, ValueError):
                pass
        # Fallback: approximate from safetensors/gguf file sizes.
        total = 0
        for f in details.get("files") or []:
            path = str(f.get("path") or "")
            if path.endswith((".safetensors", ".bin")) and f.get("size_bytes"):
                total += int(f["size_bytes"])
        if total > 0:
            return round((total / 2.0) / 1e9, 3), "file_size_estimate_fp16"
        return None, "unknown"

    def check_model_compatibility(
        self,
        repo_id: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
        use_case: str = "local_inference",
        quantization: Optional[str] = None,
        framework: Optional[str] = None,
        task: Optional[str] = None,
        hardware: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if details is None:
            if not repo_id:
                return {"ok": False, "error": "repo_id or details is required"}
            details = self.get_model_details(repo_id, include_mcp=False)
        params_b, param_source = self._param_count_billions(details)
        hw = hardware or probe_hardware([getattr(self.settings, "hf_model_cache_dir", None),
                                         getattr(self.settings, "hf_dataset_cache_dir", None)])
        ram_total = (hw.get("memory") or {}).get("total_gb") or 0
        ram_avail = (hw.get("memory") or {}).get("available_gb")
        ram_usable = float(ram_avail if ram_avail is not None else ram_total * 0.6)
        gpus = (hw.get("gpu") or {}).get("gpus") or []
        vram_free = max([float(g.get("memory_free_gb") or g.get("memory_total_gb") or 0) for g in gpus], default=0.0)
        has_gguf = bool(details.get("has_gguf"))
        task_value = (task or details.get("task") or "").lower()
        license_info = details.get("license") if isinstance(details.get("license"), dict) else {}
        warnings: List[str] = []
        estimates: Dict[str, Any] = {}

        if params_b is None:
            estimates = {"status": "unknown", "reason": "parameter count unavailable from Hub metadata"}
            fits_cpu = None
            fits_gpu = None
            warnings.append("Parameter count could not be determined; hardware fit is unknown.")
        else:
            dtype = (quantization or "").lower()
            bytes_map = {
                "fp32": 4.0, "float32": 4.0, "fp16": 2.0, "float16": 2.0, "bf16": 2.0,
                "bfloat16": 2.0, "int8": 1.0, "8bit": 1.0, "4bit": 0.55,
                "qlora": 0.6, "q4": 0.55, "gguf-q4": 0.6,
            }
            selected = dtype or ("gguf-q4" if has_gguf else "fp16")
            bpp = bytes_map.get(selected, 2.0)
            weights = estimate_weights_bytes(params_b, bpp) or 0
            weights_gb = weights / (1024 ** 3)
            inference_gb = weights_gb * 1.25
            fp16_gb = (params_b * 2.0 * (1024 ** 3) / (1024 ** 3)) * 1.25
            q4_gb = (params_b * 0.55) * 1.2
            lora_gb = (params_b * 2.0) * 1.35 + 1.0
            qlora_gb = (params_b * 0.65) * 1.3 + 0.8
            full_gb = (params_b * 2.0) * 4.2 + 1.5
            estimates = {
                "param_count_billion": params_b,
                "param_count_source": param_source,
                "assumed_precision": selected,
                "weights_gb": round(weights_gb, 2),
                "inference_total_estimate_gb": round(inference_gb, 2),
                "fp16_inference_estimate_gb": round(fp16_gb, 2),
                "quantized_4bit_inference_estimate_gb": round(q4_gb, 2),
                "lora_finetune_estimate_gb": round(lora_gb, 2),
                "qlora_finetune_estimate_gb": round(qlora_gb, 2),
                "full_finetune_estimate_gb": round(full_gb, 2),
            }
            fits_cpu = ram_usable >= q4_gb
            fits_gpu = bool(gpus) and vram_free >= fp16_gb
            fits_gpu_4bit = bool(gpus) and vram_free >= q4_gb
            if not fits_cpu and not fits_gpu:
                warnings.append(
                    f"Model likely does not fit available RAM ({ram_usable:.1f} GB usable) "
                    f"or VRAM ({vram_free:.1f} GB free even at 4-bit)."
                )

        ft_allowed = license_info.get("fine_tuning_allowed", "unknown")
        arch_known = bool(details.get("architectures"))
        ft_packages = (hw.get("training_packages_present") or {})
        gpu_present = bool(gpus) or bool((hw.get("gpu") or {}).get("cuda_available"))
        qlora_supported = bool(gpu_present and ft_packages.get("peft") and ft_packages.get("trl") and ft_packages.get("bitsandbytes"))

        if use_case in ("fine_tuning", "training", "sft", "lora", "qlora"):
            reasons: List[str] = []
            if license_info and ft_allowed == "no":
                reasons.append("license does not allow fine-tuning")
            elif ft_allowed in ("conditional", "unknown"):
                reasons.append(f"license fine-tuning status is '{ft_allowed}'; explicit review/acceptance required")
            if details.get("gated"):
                reasons.append("gated repository requires token and terms acceptance")
            if not task_value:
                reasons.append("task is unknown")
            elif not any(k in task_value for k in ("text-generation", "text2text", "seq2seq", "causal-lm", "instruction", "conversational")):
                reasons.append(f"task '{task_value}' may not be suitable for generative SFT")
            if params_b is None:
                fit_ft = None
                reasons.append("parameter count unknown; cannot verify hardware fit")
            else:
                if gpu_present:
                    fit_ft = vram_free >= qlora_gb or (ram_usable >= lora_gb)
                else:
                    fit_ft = bool(ram_usable >= lora_gb * 1.2)
                if not fit_ft:
                    reasons.append("insufficient GPU/CPU memory for parameter-efficient fine-tuning")
            if not all(ft_packages.get(n) for n in ("torch", "transformers", "datasets", "peft", "accelerate")):
                reasons.append("training packages missing (torch/transformers/datasets/peft/accelerate)")
            if details.get("license", {}).get("risk") == "high":
                reasons.append("license risk is high; explicit approval required before training")
            result = {
                "ok": True,
                "repo_id": details.get("repo_id") or repo_id,
                "use_case": use_case,
                "suitable": bool(not reasons),
                "reasons": reasons,
                "fits": fit_ft,
                "architecture_recognized": arch_known,
                "task": task_value or None,
                "gated": details.get("gated"),
                "qlora_supported": qlora_supported,
                "estimates": estimates,
                "license": {k: license_info.get(k) for k in (
                    "normalized", "category", "fine_tuning_allowed", "risk",
                    "requires_acceptance", "commercial_use")} if license_info else None,
                "hardware": hardware_summary(hw),
                "warnings": warnings,
                "no_auto_download": True,
            }
            return result

        # local inference / general compatibility
        reasons = []
        if params_b is None:
            fit = None
        else:
            fit = bool(fits_cpu or fits_gpu)
            if not fit:
                guesses = []
                if has_gguf:
                    guesses.append("repository contains GGUF files usable with llama.cpp")
                reasons.extend(guesses)
        if details.get("gated"):
            reasons.append("gated repository requires token and terms acceptance")
        if framework:
            fw = framework.lower()
            if fw in ("llama.cpp", "llamacpp", "gguf") and not has_gguf:
                reasons.append("no GGUF files found in repository")
            if fw in ("transformers", "pytorch") and not (details.get("has_safetensors") or any(
                    str(f.get("path", "")).endswith(".bin") for f in details.get("files") or [])):
                reasons.append("no transformers weights (safetensors/bin) found")
        result = {
            "ok": True,
            "repo_id": details.get("repo_id") or repo_id,
            "use_case": use_case,
            "suitable": fit if params_b is not None else None,
            "fits": fit,
            "fits_cpu_4bit_estimate": fits_cpu if params_b is not None else None,
            "fits_gpu_fp16": fits_gpu if params_b is not None else None,
            "architecture_recognized": arch_known,
            "task": task_value or None,
            "formats": details.get("formats") or [],
            "has_gguf": has_gguf,
            "has_safetensors": bool(details.get("has_safetensors")),
            "gated": details.get("gated"),
            "estimates": estimates,
            "license": {k: license_info.get(k) for k in (
                "normalized", "category", "fine_tuning_allowed", "risk",
                "requires_acceptance", "commercial_use")} if license_info else None,
            "hardware": hardware_summary(hw),
            "reasons": reasons,
            "warnings": warnings,
            "no_auto_download": True,
            "note": "Estimates are approximate (weights + inferred runtime overhead); "
                    "quantized GGUF inference can fit smaller memory than fp16 estimates.",
        }
        return result
