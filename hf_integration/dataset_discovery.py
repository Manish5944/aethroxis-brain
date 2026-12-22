"""HF_DATASET_DISCOVERY - live Hugging Face dataset discovery and analysis.

Real Hub API plus datasets-server metadata (splits/features/first rows) and
optional MCP enrichment. Cards are treated as untrusted data. Public access
is never reported as an unrestricted license.
"""
from __future__ import annotations

import re
import time
from typing import Any, Dict, Iterable, List, Optional

from hf_integration.base import HFModule
from hf_integration.hub_client import HubAPIError
from hf_integration.licenses import (
    analyze_license,
    license_from_card_data,
    license_ids_from_tags,
)
from hf_integration.security import (
    bytes_sha256,
    parse_yaml_front_matter,
    redact_text,
    safe_jsonable,
    sanitize_untrusted_text,
    scan_untrusted_text,
    validate_config_name,
    validate_repo_id,
    validate_revision,
    validate_split,
)

CATEGORY_KEYWORDS: Dict[str, Dict[str, Any]] = {
    "coding": {
        "search": "code",
        "keywords": ["code", "coding", "programming", "python", "javascript", "software",
                     "github", "stackoverflow", "humaneval", "mbpp", "code_contests",
                     "competitive programming", "sql", "developer"],
    },
    "math": {
        "search": "math",
        "keywords": ["math", "mathematics", "algebra", "geometry", "calculus", "gsm8k",
                     "math500", "competition math", "arithmetic", "theorem"],
    },
    "physics": {
        "search": "physics",
        "keywords": ["physics", "quantum", "mechanics", "astrophysics", "particle",
                     "thermodynamics", "electromagnetism", "relativity", "optics"],
    },
    "science": {
        "search": "science",
        "keywords": ["science", "chemistry", "biology", "medicine", "medical", "pubmed",
                     "arxiv", "scientific", "astronomy", "climate", "genomics"],
    },
    "cybersecurity": {
        "search": "security",
        "keywords": ["cyber", "security", "cve", "cwe", "vulnerability", "malware",
                     "phishing", "exploit", "penetration", "pentest", "threat", "ctf"],
    },
    "research": {
        "search": "research",
        "keywords": ["research", "paper", "papers", "arxiv", "literature", "scholar",
                     "scientific paper", "survey", "publication", "citation"],
    },
    "multilingual": {
        "search": "multilingual",
        "keywords": ["multilingual", "translation", "bilingual", "parallel corpus",
                     "language pair", "hindi", "spanish", "french", "german", "chinese"],
    },
    "instruction": {
        "search": "instruction",
        "keywords": ["instruction", "instruct", "sft", "alpaca", "assistant", "dialogue",
                     "chat", "conversation", "prompt", "response", "preference"],
    },
    "reasoning": {
        "search": "reasoning",
        "keywords": ["reasoning", "chain-of-thought", "chain of thought", "cot", "logic",
                     "commonsense", "proof", "word problem", "deduction"],
    },
    "qa": {
        "search": "question answering",
        "keywords": ["question-answering", "question answering", "qa", "squad", "trivia",
                     "reading comprehension", "exam", "quiz", "multiple choice"],
    },
}


def _as_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return [str(v) for v in value if v is not None]
    return [str(value)]


def _snippet(text: Any, limit: int = 500) -> str:
    s = re.sub(r"\s+", " ", str(text or "")).strip()
    return s[:limit] + ("..." if len(s) > limit else "")


class DatasetDiscovery(HFModule):
    name = "HF_DATASET_DISCOVERY"
    description = (
        "Live Hugging Face dataset discovery across domains: cards, metadata, "
        "splits, features, license validation, classification and suitability."
    )
    actions = {
        "search_datasets", "get_dataset_details", "inspect_dataset_card",
        "inspect_dataset_splits", "inspect_dataset_features",
        "validate_dataset_license", "classify_dataset",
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
            "mcp_connected": bool(self.mcp and self.mcp.connected),
        })
        return base

    # ------------------------------------------------------------------ helpers
    def _extract_license_raw(self, raw: Dict[str, Any]) -> Any:
        card = raw.get("cardData") if isinstance(raw.get("cardData"), dict) else {}
        return license_from_card_data(card, raw.get("tags") or [])

    @staticmethod
    def _languages(raw: Dict[str, Any]) -> List[str]:
        card = raw.get("cardData") if isinstance(raw.get("cardData"), dict) else {}
        out: List[str] = []
        for value in _as_list(card.get("language")):
            out.append(value.strip().lower())
        for tag in raw.get("tags") or []:
            if str(tag).lower().startswith("language:"):
                out.append(str(tag).split(":", 1)[1].strip().lower())
        return list(dict.fromkeys(x for x in out if x))

    @staticmethod
    def _task_categories(raw: Dict[str, Any]) -> List[str]:
        card = raw.get("cardData") if isinstance(raw.get("cardData"), dict) else {}
        out = [str(v) for v in _as_list(card.get("task_categories"))]
        out += [str(v) for v in _as_list(card.get("task_ids"))]
        for tag in raw.get("tags") or []:
            t = str(tag)
            if t.startswith(("task_categories:", "task_ids:")):
                out.append(t.split(":", 1)[1])
        return list(dict.fromkeys(x for x in out if x))

    @staticmethod
    def _size_categories(raw: Dict[str, Any]) -> List[str]:
        card = raw.get("cardData") if isinstance(raw.get("cardData"), dict) else {}
        out = [str(v) for v in _as_list(card.get("size_categories"))]
        for tag in raw.get("tags") or []:
            if str(tag).startswith("size_categories:"):
                out.append(str(tag).split(":", 1)[1])
        return list(dict.fromkeys(out))

    def _normalize_dataset(self, raw: Dict[str, Any]) -> Dict[str, Any]:
        repo_id = str(raw.get("id") or "").strip()
        tags = [str(t) for t in (raw.get("tags") or []) if t is not None]
        card = raw.get("cardData") if isinstance(raw.get("cardData"), dict) else {}
        lic_raw = self._extract_license_raw(raw)
        lic = analyze_license(lic_raw, gated=raw.get("gated"),
                              extra_gated_prompt=str(card.get("extra_gated_prompt") or raw.get("extra_gated_prompt") or "") or None,
                              kind="dataset")
        description = raw.get("description")
        if not description and isinstance(card, dict):
            description = card.get("pretty_name") or card.get("summary")
        return {
            "repo_id": repo_id,
            "url": f"https://huggingface.co/datasets/{repo_id}" if repo_id else None,
            "author": raw.get("author") or (repo_id.split("/")[0] if "/" in repo_id else None),
            "description": _snippet(description, 500),
            "tags": tags[:40],
            "task_categories": self._task_categories(raw),
            "languages": self._languages(raw),
            "size_categories": self._size_categories(raw),
            "licenses": license_ids_from_tags(tags),
            "license": lic.get("normalized") or [],
            "license_risk": lic.get("risk"),
            "gated": raw.get("gated"),
            "private": bool(raw.get("private", False)),
            "disabled": bool(raw.get("disabled", False)),
            "downloads": raw.get("downloads"),
            "likes": raw.get("likes"),
            "created_at": raw.get("createdAt"),
            "last_modified": raw.get("lastModified"),
            "sha": raw.get("sha"),
            "source": raw.get("source") or "huggingface_hub_api",
        }

    # ------------------------------------------------------------------ search
    def search_datasets(
        self,
        query: Optional[str] = None,
        *,
        category: Optional[str] = None,
        language: Optional[str] = None,
        license: Optional[str] = None,
        author: Optional[str] = None,
        task_category: Optional[str] = None,
        sort: str = "downloads",
        direction: int = -1,
        limit: int = 10,
        skip: int = 0,
        prefer_mcp: bool = False,
    ) -> Dict[str, Any]:
        limit = max(1, min(int(limit or 10), 50))
        warnings: List[str] = []
        cat_key = (category or "").strip().lower()
        if cat_key and cat_key not in CATEGORY_KEYWORDS:
            warnings.append(
                f"Unknown category '{category}'; known: {', '.join(sorted(CATEGORY_KEYWORDS))}"
            )
            cat_key = ""
        search_text = (query or "").strip()
        if not search_text and cat_key:
            search_text = CATEGORY_KEYWORDS[cat_key]["search"]

        server_filters: List[str] = []
        if license:
            server_filters.append(f"license:{str(license).strip().lower()}")
        if task_category:
            server_filters.append(f"task_categories:{task_category.strip().lower()}")
        try:
            rows = self.hub.list_datasets(
                search=search_text or None,
                author=author,
                filters=server_filters or None,
                sort=sort if sort in ("downloads", "likes", "lastModified", "createdAt", "trendingScore") else "downloads",
                direction=direction,
                limit=min(100, max(limit * 2, 20)),
                skip=skip,
            )
        except HubAPIError as exc:
            return {
                "ok": False, "datasets": [], "count": 0,
                "error": redact_text(str(exc), self._secrets),
                "error_type": type(exc).__name__,
                "source": "huggingface_hub_api",
            }
        normalized: List[Dict[str, Any]] = []
        for row in rows:
            norm = self._normalize_dataset(row)
            if license:
                lics = [str(x).lower() for x in (norm.get("licenses") or [])]
                lp = str(license).lower()
                if lics and not any(lp == x or lp in x for x in lics):
                    continue
            if language:
                lang = str(language).lower()
                langs = [str(x).lower() for x in norm.get("languages") or []]
                if langs and not any(lang == x or lang in x for x in langs) and "multilingual" not in langs:
                    continue
            if author and author.lower() not in str(norm.get("author") or "").lower():
                continue
            norm["classification"] = self.classify_dataset(details=norm, include_ok=False)
            normalized.append(norm)
        if cat_key:
            matched = [d for d in normalized
                       if cat_key in (d.get("classification", {}).get("categories") or [])]
            if matched:
                normalized = matched
            else:
                warnings.append(
                    f"Hub returned {len(normalized)} dataset(s) for '{search_text}', but none "
                    f"matched category '{cat_key}' heuristically; showing unfiltered Hub results."
                )
        result = {
            "ok": True,
            "datasets": normalized[:limit],
            "count": len(normalized[:limit]),
            "total_fetched": len(rows),
            "limit": limit,
            "query": {
                "query": search_text, "category": cat_key or category,
                "language": language, "license": license, "author": author,
                "task_category": task_category,
            },
            "source": "huggingface_hub_api",
            "warnings": warnings,
            "categories_available": sorted(CATEGORY_KEYWORDS),
            "provenance": {
                "source": "huggingface_hub_api",
                "endpoint": "https://huggingface.co/api/datasets",
                "fetched_at": time.time(),
            },
        }
        return result

    # ------------------------------------------------------------------ details
    def get_dataset_details(self, repo_id: str, revision: Optional[str] = None,
                            include_tree: bool = True) -> Dict[str, Any]:
        repo_id = validate_repo_id(repo_id, "dataset")
        revision = validate_revision(revision)
        raw = self.hub.dataset_info(repo_id, revision, prefer_sdk=True)
        normalized = self._normalize_dataset(raw)
        card = raw.get("cardData") if isinstance(raw.get("cardData"), dict) else {}
        lic_raw = self._extract_license_raw(raw)
        gated_prompt = card.get("extra_gated_prompt") or raw.get("extra_gated_prompt")
        lic = analyze_license(lic_raw, gated=raw.get("gated"),
                              extra_gated_prompt=str(gated_prompt)[:400] if gated_prompt else None,
                              kind="dataset")
        siblings: List[Dict[str, Any]] = []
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
            siblings.append({"path": path, "size_bytes": size_int, "is_lfs": bool(lfs)})
        tree: List[Dict[str, Any]] = []
        if include_tree and (not siblings or all(s.get("size_bytes") is None for s in siblings)):
            try:
                tree = self.hub.dataset_tree(repo_id, revision)
            except Exception as exc:  # noqa: BLE001
                tree = []
                normalized.setdefault("warnings", []).append(
                    f"dataset tree unavailable: {type(exc).__name__}"
                )
            if tree:
                siblings = [
                    {
                        "path": item.get("path"),
                        "size_bytes": item.get("size"),
                        "is_lfs": str(item.get("oid") or "").startswith("lfs") or False,
                    }
                    for item in tree if isinstance(item, dict)
                ]
        data_files = [s for s in siblings if s.get("path") and s["path"] not in ("README.md", ".gitattributes") and not str(s["path"]).endswith(".md")]
        data_size = sum(int(s["size_bytes"]) for s in data_files if s.get("size_bytes"))
        total_size = sum(int(s["size_bytes"]) for s in siblings if s.get("size_bytes"))
        configs = card.get("configs") if isinstance(card.get("configs"), list) else []
        config_names: List[str] = []
        for cfg in configs:
            if isinstance(cfg, dict) and cfg.get("config_name"):
                config_names.append(str(cfg["config_name"]))
        result = {
            "ok": True,
            "repo_id": repo_id,
            "url": f"https://huggingface.co/datasets/{repo_id}",
            "revision_requested": revision,
            "sha": raw.get("sha"),
            "author": normalized.get("author"),
            "description": normalized.get("description"),
            "tags": normalized.get("tags"),
            "task_categories": normalized.get("task_categories"),
            "languages": normalized.get("languages"),
            "size_categories": normalized.get("size_categories"),
            "license": lic,
            "license_raw": safe_jsonable(lic_raw),
            "gated": raw.get("gated"),
            "gated_prompt_present": bool(gated_prompt),
            "private": bool(raw.get("private", False)),
            "disabled": bool(raw.get("disabled", False)),
            "downloads": raw.get("downloads"),
            "likes": raw.get("likes"),
            "created_at": raw.get("createdAt"),
            "last_modified": raw.get("lastModified"),
            "card_configs": config_names[:50],
            "files": siblings[:200],
            "file_count": len(siblings),
            "data_file_count": len(data_files),
            "data_size_bytes": data_size or None,
            "data_size_gb": round(data_size / (1024 ** 3), 3) if data_size else None,
            "total_size_bytes": total_size or None,
            "total_size_gb": round(total_size / (1024 ** 3), 3) if total_size else None,
            "row_count_hint": raw.get("row_count") or raw.get("num_rows"),
            "classification": self.classify_dataset(details={**normalized, "license": lic}, include_ok=False),
            "source": raw.get("source") or "huggingface_hub_api",
            "sdk_fallback_reason": raw.get("_sdk_fallback_reason"),
            "provenance": {
                "source": raw.get("source") or "huggingface_hub_api",
                "repo_id": repo_id,
                "sha": raw.get("sha"),
                "fetched_at": time.time(),
                "url": f"https://huggingface.co/datasets/{repo_id}",
            },
            "no_auto_download": True,
        }
        return result

    def inspect_dataset_card(self, repo_id: str, revision: Optional[str] = None,
                             include_content: bool = True) -> Dict[str, Any]:
        repo_id = validate_repo_id(repo_id, "dataset")
        card = self.hub.fetch_card(repo_id, "dataset", revision)
        if not card.get("ok"):
            return {
                "ok": False, "repo_id": repo_id, "found": False,
                "error": card.get("error") or "dataset card not found",
                "url": card.get("url"),
            }
        content = card.get("content") or ""
        front = parse_yaml_front_matter(content)
        flags = scan_untrusted_text(content)
        gated_prompt = front.get("extra_gated_prompt")
        analysis = analyze_license(
            front.get("license") or front.get("license_name"),
            gated=bool(gated_prompt), extra_gated_prompt=str(gated_prompt)[:400] if gated_prompt else None,
            kind="dataset", source="dataset_card",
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
            "task_categories": _as_list(front.get("task_categories")) + _as_list(front.get("task_ids")),
            "size_categories": _as_list(front.get("size_categories")),
            "configs": safe_jsonable(front.get("configs")),
            "tags": _as_list(front.get("tags")),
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

    # ------------------------------------------------------------------ splits/features
    def inspect_dataset_splits(self, repo_id: str, config: Optional[str] = None,
                               include_mcp: bool = True) -> Dict[str, Any]:
        repo_id = validate_repo_id(repo_id, "dataset")
        config = validate_config_name(config)
        splits: List[Dict[str, Any]] = []
        warnings: List[str] = []
        sources: List[str] = []
        configs: List[str] = []
        # 1) datasets-server /splits (real viewer metadata)
        try:
            raw_splits = self.hub.dataset_splits(repo_id)
        except Exception as exc:  # noqa: BLE001
            raw_splits = {}
            warnings.append(f"datasets-server splits failed: {type(exc).__name__}")
        for item in (raw_splits.get("splits") or []):
            if not isinstance(item, dict):
                continue
            cfg = str(item.get("config") or "")
            if cfg and cfg not in configs:
                configs.append(cfg)
            if config and cfg != config:
                continue
            splits.append({
                "config": cfg,
                "split": item.get("split"),
                "num_examples": item.get("num_examples"),
                "num_bytes": item.get("num_bytes"),
            })
        if splits:
            sources.append("datasets-server:/splits")
        # 2) datasets-server /info (features + splits incl. num_examples)
        try:
            info = self.hub.dataset_server_info(repo_id)
        except Exception as exc:  # noqa: BLE001
            info = {}
            warnings.append(f"datasets-server info failed: {type(exc).__name__}")
        info_map = info.get("dataset_info") if isinstance(info, dict) else None
        if isinstance(info_map, dict) and info_map:
            if "datasets-server:/info" not in sources:
                sources.append("datasets-server:/info")
            for cfg, cfg_info in info_map.items():
                if config and cfg != config:
                    continue
                if cfg not in configs:
                    configs.append(cfg)
                cfg_splits = (cfg_info or {}).get("splits") if isinstance(cfg_info, dict) else []
                for sp in cfg_splits or []:
                    if not isinstance(sp, dict):
                        continue
                    name = sp.get("name") or sp.get("split")
                    existing = next((s for s in splits if s["config"] == cfg and s["split"] == name), None)
                    entry = {
                        "config": cfg,
                        "split": name,
                        "num_examples": sp.get("num_examples"),
                        "num_bytes": sp.get("num_bytes"),
                        "features": len(sp.get("features") or []),
                    }
                    if existing is not None:
                        existing.update({k: v for k, v in entry.items() if v is not None})
                    else:
                        splits.append(entry)
        # 3) parquet endpoint fallback
        if not splits:
            try:
                pq = self.hub.dataset_parquet(repo_id)
            except Exception:  # noqa: BLE001
                pq = {}
            for item in (pq.get("parquet_files") or []) if isinstance(pq, dict) else []:
                if not isinstance(item, dict):
                    continue
                cfg, name = str(item.get("config") or ""), str(item.get("split") or "")
                if config and cfg != config:
                    continue
                if cfg and cfg not in configs:
                    configs.append(cfg)
                if not any(s["config"] == cfg and s["split"] == name for s in splits):
                    splits.append({"config": cfg, "split": name, "num_examples": None,
                                   "num_bytes": item.get("size"), "source": "parquet_endpoint"})
            if splits and "hub-api:/parquet" not in sources:
                sources.append("hub-api:/parquet")
        # 4) optional MCP repo structure enrichment (never required)
        mcp_info = None
        if include_mcp and self.mcp is not None and getattr(self.mcp, "connected", False):
            try:
                res = self.mcp.call_repo_details(repo_id, "dataset", want_structure=True,
                                                 config=config)
                mcp_info = {
                    "ok": bool(res.get("ok")), "tool": res.get("tool"),
                    "available": res.get("available"),
                    "text_preview": sanitize_untrusted_text(res.get("text") or "", 2000),
                    "error": (res.get("error") or "")[:300] if not res.get("ok") else None,
                }
            except Exception as exc:  # noqa: BLE001
                mcp_info = {"ok": False, "error": redact_text(str(exc), self._secrets)[:300]}
        if not splits and mcp_info and mcp_info.get("text_preview"):
            sources.append("mcp_repo_details_preview")
        warnings.append(
            "Split row counts are only available when the dataset is served by the Hugging Face "
            "datasets-server viewer; some datasets (scripts/gated/custom) are not."
        )
        return {
            "ok": True,
            "repo_id": repo_id,
            "config": config,
            "configs": configs,
            "splits": splits,
            "count": len(splits),
            "sources": sources,
            "mcp": mcp_info,
            "warnings": warnings if not splits else warnings[-1:],
            "available": bool(splits),
            "provenance": {"source": "huggingface_datasets_server", "fetched_at": time.time(),
                           "repo_id": repo_id},
        }

    def inspect_dataset_features(self, repo_id: str, config: Optional[str] = None,
                                 split: Optional[str] = None) -> Dict[str, Any]:
        repo_id = validate_repo_id(repo_id, "dataset")
        config = validate_config_name(config)
        split = validate_split(split) if split else None
        warnings: List[str] = []
        selected_config, selected_split = config, split
        available: List[Dict[str, Any]] = []
        if not selected_config or not selected_split:
            splits_res = self.inspect_dataset_splits(repo_id, config=selected_config,
                                                     include_mcp=False)
            for item in splits_res.get("splits") or []:
                available.append({"config": item.get("config"), "split": item.get("split")})
            if splits_res.get("splits"):
                first = splits_res["splits"][0]
                selected_config = selected_config or first.get("config")
                selected_split = selected_split or first.get("split")
        if not selected_config or not selected_split:
            return {
                "ok": False, "repo_id": repo_id,
                "error": "No configuration/split could be resolved for this dataset; "
                         "the datasets-server viewer may not support it.",
                "warnings": warnings, "available": available,
            }
        first_rows = self.hub.dataset_first_rows(repo_id, str(selected_config), str(selected_split))
        features_raw = first_rows.get("features") if isinstance(first_rows, dict) else None
        if not features_raw:
            return {
                "ok": False, "repo_id": repo_id, "config": selected_config, "split": selected_split,
                "error": "datasets-server returned no features for this dataset/config/split",
                "available": available, "warnings": warnings,
                "source": "huggingface_datasets_server",
            }
        features: List[Dict[str, Any]] = []
        for idx, feat in enumerate(features_raw):
            if not isinstance(feat, dict):
                continue
            ftype = feat.get("type") if isinstance(feat.get("type"), dict) else {}
            dtype = ftype.get("dtype") or ftype.get("_type") or ftype.get("type") or str(ftype)[:80]
            features.append({
                "index": feat.get("feature_idx", idx),
                "name": feat.get("name"),
                "dtype": dtype if isinstance(dtype, str) else safe_jsonable(dtype),
                "type": safe_jsonable(ftype),
            })
        sample_rows: List[Dict[str, Any]] = []
        for row in (first_rows.get("rows") or [])[:3]:
            if isinstance(row, dict):
                sample_rows.append(safe_jsonable(row.get("row") or {}))
        return {
            "ok": True,
            "repo_id": repo_id,
            "config": selected_config,
            "split": selected_split,
            "features": features,
            "feature_count": len(features),
            "sample_rows": sample_rows,
            "sample_rows_shown": len(sample_rows),
            "total_rows_sampled_by_server": len(first_rows.get("rows") or []),
            "available": available,
            "untrusted": True,
            "warnings": warnings,
            "source": "huggingface_datasets_server:/first-rows",
            "provenance": {"source": "huggingface_datasets_server", "fetched_at": time.time(),
                           "repo_id": repo_id, "config": selected_config, "split": selected_split},
        }

    # ------------------------------------------------------------------ license
    def validate_dataset_license(
        self,
        repo_id: Optional[str] = None,
        license_id: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
        use_case: str = "general",
    ) -> Dict[str, Any]:
        raw_license = license_id
        gated = None
        extra_prompt = None
        source = "explicit_license_id"
        resolved_id: Optional[str] = None
        if raw_license is None and isinstance(details, dict):
            lic = details.get("license")
            if isinstance(lic, dict):
                norm = lic.get("normalized") or lic.get("license")
                raw_license = norm[0] if isinstance(norm, list) and norm else norm
            else:
                raw_license = details.get("license_raw") or lic
            gated = details.get("gated")
            resolved_id = details.get("repo_id")
            source = "provided_details"
        if raw_license is None and repo_id:
            resolved_id = validate_repo_id(repo_id, "dataset")
            info = self.hub.dataset_info(resolved_id, prefer_sdk=False)
            raw_license = self._extract_license_raw(info)
            gated = info.get("gated")
            card = info.get("cardData") if isinstance(info.get("cardData"), dict) else {}
            extra_prompt = card.get("extra_gated_prompt") or info.get("extra_gated_prompt")
            source = "hub_api_metadata"
        if raw_license in (None, "", []):
            raw_license = None
        analysis = analyze_license(
            raw_license, gated=gated,
            extra_gated_prompt=str(extra_prompt)[:400] if extra_prompt else None,
            kind="dataset", use_case=use_case, source=source,
        )
        out = dict(analysis)
        out["repo_id"] = resolved_id or repo_id
        out["ok"] = True
        out["public_access_is_not_unrestricted"] = True
        if analysis.get("risk") in ("high", "medium"):
            out["warnings"] = list(dict.fromkeys((out.get("warnings") or []) + [
                f"Dataset license risk '{analysis.get('risk')}': review terms before RAG/SFT/evaluation use."
            ]))
        return out

    # ------------------------------------------------------------------ classification
    def classify_dataset(self, repo_id: Optional[str] = None,
                         details: Optional[Dict[str, Any]] = None,
                         card: Optional[Dict[str, Any]] = None,
                         include_ok: bool = True) -> Dict[str, Any]:
        info: Dict[str, Any] = {}
        if isinstance(details, dict):
            info.update(details)
        if isinstance(card, dict):
            fm = card.get("front_matter") if isinstance(card.get("front_matter"), dict) else {}
            info.setdefault("tags", card.get("tags") or fm.get("tags") or [])
            info.setdefault("task_categories", card.get("task_categories") or fm.get("task_categories") or [])
            info.setdefault("languages", card.get("languages") or fm.get("language") or [])
            info.setdefault("description", "")
            content = card.get("content") or ""
        else:
            content = ""
        if repo_id and not info:
            try:
                info = self.get_dataset_details(repo_id, include_tree=False)
            except Exception as exc:  # noqa: BLE001
                return {"ok": False, "repo_id": repo_id,
                        "error": redact_text(str(exc), self._secrets)[:300]}
            include_ok = True
        text_parts = [
            str(info.get("repo_id") or repo_id or ""),
            str(info.get("description") or ""),
            " ".join(str(t) for t in info.get("tags") or []),
            " ".join(str(t) for t in info.get("task_categories") or []),
            " ".join(str(t) for t in info.get("languages") or []),
            str(content)[:20000],
        ]
        hay = " ".join(text_parts).lower()
        scores: Dict[str, int] = {}
        evidence: Dict[str, List[str]] = {}
        for cat, spec in CATEGORY_KEYWORDS.items():
            hits = [kw for kw in spec["keywords"] if kw in hay]
            if hits:
                scores[cat] = len(hits)
                evidence[cat] = hits[:6]
        languages = [str(x).lower() for x in (info.get("languages") or [])]
        if len([x for x in languages if x and x != "unknown"]) > 1 and "multilingual" not in scores:
            scores["multilingual"] = 1
            evidence["multilingual"] = ["multiple language tags: " + ", ".join(languages[:5])]
        elif "multilingual" in hay:
            scores["multilingual"] = max(scores.get("multilingual", 0), 1)
            evidence.setdefault("multilingual", []).append("multilingual keyword/tag")
        categories = sorted(scores.keys(), key=lambda c: (-scores[c], c))
        tasks = " ".join(str(t) for t in (info.get("task_categories") or [])).lower()
        tags = " ".join(str(t) for t in (info.get("tags") or [])).lower()
        suitability = {
            "rag": {
                "suitable": bool(scores.get("qa") or scores.get("instruction") or scores.get("reasoning")
                                 or scores.get("research") or scores.get("science") or scores.get("coding")
                                 or scores.get("math") or "text" in hay or len(hay) > 300),
                "confidence": "medium" if any(c in scores for c in ("qa", "instruction", "research", "reasoning")) else "low",
                "reason": "textual/QA/instruction content can be chunked and embedded for retrieval",
            },
            "sft": {
                "suitable": bool(scores.get("instruction") or scores.get("qa") or scores.get("reasoning")
                                 or any(k in hay for k in ("sft", "instruction tuning", "dialogue", "chat", "preference", "prompt", "response"))),
                "confidence": "high" if (scores.get("instruction") or "sft" in hay or "instruction" in tasks) else ("medium" if "qa" in scores else "low"),
                "reason": "instruction/QA/dialogue-style supervision signals detected"
                          if (scores.get("instruction") or scores.get("qa")) else
                          "no clear prompt/response supervision detected in metadata",
            },
            "evaluation": {
                "suitable": bool(scores.get("qa") or scores.get("reasoning") or scores.get("math")
                                 or scores.get("physics") or scores.get("cybersecurity")
                                 or any(k in tasks for k in ("question-answering", "multiple-choice", "text-classification"))
                                 or any(k in tags for k in ("benchmark", "leaderboard", "evaluation", "exam"))),
                "confidence": "medium" if (scores.get("qa") or "benchmark" in tags) else "low",
                "reason": "benchmark/QA/reasoning signals detected" if (scores.get("qa") or scores.get("reasoning"))
                          else "classification is a metadata heuristic; verify task/labels",
            },
        }
        lic = info.get("license") if isinstance(info.get("license"), dict) else None
        result = {
            "repo_id": info.get("repo_id") or repo_id,
            "categories": categories,
            "evidence": evidence,
            "scores": scores,
            "suitability": suitability,
            "language_count": len(languages),
            "license": {
                "normalized": lic.get("normalized"),
                "category": lic.get("category"),
                "risk": lic.get("risk"),
                "public_access_is_not_unrestricted": True,
            } if lic else None,
            "method": "heuristic metadata/task/tag keyword classification",
            "note": "Classification is heuristic and evidence-based, not a guarantee of data quality.",
        }
        if include_ok:
            result["ok"] = True
        return result
