"""HF_DATASET_INGESTION - streaming-first dataset ingestion with safety limits.

Uses ``datasets.load_dataset(..., streaming=True)`` (official Hugging Face
library) with ``trust_remote_code=False`` and never downloads full dataset
volumes by default. Records are validated, normalized, deduplicated with
provenance preserved, written as JSONL with SHA-256 integrity checks, and
checkpointed so cancelled/failed/limited jobs can be resumed. Disk, memory,
export-size and record-count limits are enforced with live monitoring.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Dict, Generator, Iterable, List, Optional, Set, Tuple

from hf_integration.base import HFModule, new_id
from hf_integration.hardware import process_rss_mb
from hf_integration.licenses import analyze_license
from hf_integration.paths import resolve_hf_dirs
from hf_integration.security import (
    bytes_sha256,
    file_sha256,
    redact_text,
    safe_jsonable,
    sanitize_untrusted_text,
    scan_untrusted_text,
    validate_config_name,
    validate_repo_id,
    validate_revision,
    validate_split,
)

logger = logging.getLogger(__name__)

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{2,79}$")
_SLUG_RE = re.compile(r"[^A-Za-z0-9._-]+")
_MAX_FIELDS = 128
_MAX_DEPTH = 6
_WRITE_CHUNK_BYTES = 8 * 1024 * 1024
_CANCEL_EVENT = "cancel"


class IngestionError(Exception):
    pass


def _slug(text: str) -> str:
    return _SLUG_RE.sub("__", text)[:120].strip("._-") or "dataset"


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def _clean_scalar(value: Any, max_chars: int) -> Any:
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            return None
        return value
    if isinstance(value, str):
        return sanitize_untrusted_text(value, max_chars=max_chars)
    if isinstance(value, (bytes, bytearray, memoryview)):
        data = bytes(value)
        return f"[binary sha256={bytes_sha256(data)[:16]} length={len(data)}]"
    if isinstance(value, Mapping):
        if len(value) > _MAX_FIELDS:
            value = dict(list(value.items())[:_MAX_FIELDS])
        out: Dict[str, Any] = {}
        for k, v in value.items():
            key = sanitize_untrusted_text(str(k), 200)
            out[key] = _clean_nested(v, max_chars, 1)
        return out
    if isinstance(value, (list, tuple, set)):
        items = list(value)
        if len(items) > _MAX_FIELDS:
            items = items[:_MAX_FIELDS]
        return [_clean_nested(v, max_chars, 1) for v in items]
    return sanitize_untrusted_text(str(value), max_chars)


def _clean_nested(value: Any, max_chars: int, depth: int) -> Any:
    if depth >= _MAX_DEPTH:
        if isinstance(value, (Mapping, list, tuple, set, bytes, bytearray, memoryview)):
            return f"[nested value truncated: {type(value).__name__}]"
        return _clean_scalar(value, max_chars)
    if isinstance(value, Mapping):
        if len(value) > _MAX_FIELDS:
            value = dict(list(value.items())[:_MAX_FIELDS])
        out: Dict[str, Any] = {}
        for k, v in value.items():
            out[sanitize_untrusted_text(str(k), 200)] = _clean_nested(v, max_chars, depth + 1)
        return out
    if isinstance(value, (list, tuple, set)):
        items = list(value)
        if len(items) > _MAX_FIELDS:
            items = items[:_MAX_FIELDS]
        return [_clean_nested(v, max_chars, depth + 1) for v in items]
    return _clean_scalar(value, max_chars)


def _clean_record(record: Dict[str, Any], max_chars: int) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in record.items():
        key = sanitize_untrusted_text(str(k), 200) or "field"
        out[key] = _clean_nested(v, max_chars, 1)
    return out


def _stringify_value(value: Any) -> str:
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    if isinstance(value, (int, float, bool)):
        return str(value)
    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except Exception:  # noqa: BLE001
        return str(value)


def _extract_primary_text(fields: Dict[str, Any]) -> str:
    def get(k: str) -> str:
        return _stringify_value(fields.get(k)).strip()

    # Chat / conversation formats
    for key in ("messages", "conversations", "conversation"):
        conv = fields.get(key)
        if isinstance(conv, list) and conv:
            lines = []
            for turn in conv[:40]:
                if isinstance(turn, Mapping):
                    role = turn.get("role") or turn.get("from") or turn.get("speaker") or ""
                    content = turn.get("content") or turn.get("value") or turn.get("text") or ""
                    if isinstance(content, list):
                        content = " ".join(_stringify_value(x) for x in content)
                    if content:
                        lines.append(f"{role}: {content}".strip(": "))
            if lines:
                return "\n".join(lines)
    # Instruction / prompt / QA pairs
    pairs = (
        ("instruction", "input", "output"),
        ("instruction", "output"),
        ("prompt", "response"),
        ("prompt", "completion"),
        ("prompt", "output"),
        ("question", "answer"),
        ("question", "context", "answer"),
        ("input", "output"),
        ("query", "answer"),
        ("problem", "solution"),
        ("instruction", "response"),
    )
    for keys in pairs:
        if all(k in fields for k in keys) and get(keys[-1]) or (keys[0] in fields and any(get(k) for k in keys)):
            parts = []
            labels = {"instruction": "Instruction", "input": "Input", "output": "Response",
                      "prompt": "Prompt", "response": "Response", "completion": "Completion",
                      "question": "Question", "context": "Context", "answer": "Answer",
                      "query": "Query", "problem": "Problem", "solution": "Solution"}
            for k in keys:
                val = get(k)
                if val:
                    parts.append(f"{labels.get(k, k.title())}:\n{val}")
            if parts:
                return "\n\n".join(parts)
    for key in ("text", "content", "sentence", "document", "article", "code", "translation",
                "body", "prompt", "question", "instruction", "output", "answer", "summary"):
        val = get(key)
        if val:
            return val
    # Fallback: all scalar/text fields in original order.
    parts = []
    for k, v in fields.items():
        if isinstance(v, (str, int, float, bool)) and str(v).strip():
            parts.append(f"{k}: {_stringify_value(v).strip()}")
    if parts:
        return "\n".join(parts)
    fallback = _canonical_json(fields)
    return "" if fallback in ("{}", "[]", "null") else fallback


class DatasetIngestion(HFModule):
    name = "HF_DATASET_INGESTION"
    description = (
        "Streaming-first Hugging Face dataset ingestion: validation, "
        "normalization, dedup, checkpoints/resume, cancellation and limits."
    )
    actions = {
        "ingest_dataset", "stream_dataset", "validate_records", "normalize_records",
        "deduplicate_records", "save_dataset_checkpoint", "resume_ingestion",
        "cancel_ingestion", "get_ingestion", "list_ingestions", "verify_ingestion",
    }

    def __init__(self, settings, hub, discovery=None, *, secrets=()):
        super().__init__(settings, secrets=secrets)
        self.hub = hub
        self.discovery = discovery
        self._paths = resolve_hf_dirs(settings)
        self.storage_root = Path(self._paths["hf_ingestion_storage_dir"])
        self.storage_root.mkdir(parents=True, exist_ok=True)
        self._jobs_lock = threading.RLock()
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._token = str(getattr(settings, "hf_token", "") or "").strip()

    # ------------------------------------------------------------------ lifecycle
    def initialize(self) -> Dict[str, Any]:
        self.storage_root.mkdir(parents=True, exist_ok=True)
        res = super().initialize()
        res["storage_root"] = str(self.storage_root)
        return res

    def health_check(self, **kwargs: Any) -> Dict[str, Any]:
        base = super().health_check()
        datasets_version = None
        try:
            import datasets as _datasets  # type: ignore

            datasets_version = getattr(_datasets, "__version__", "installed")
            datasets_available = True
        except Exception as exc:  # noqa: BLE001
            datasets_available = False
            base["last_error"] = f"datasets library unavailable: {type(exc).__name__}"
        disk = {}
        try:
            usage = shutil.disk_usage(str(self.storage_root))
            disk = {"free_mb": round(usage.free / (1024 ** 2), 1),
                    "total_mb": round(usage.total / (1024 ** 2), 1)}
        except Exception as exc:  # noqa: BLE001
            disk = {"error": type(exc).__name__}
        with self._jobs_lock:
            active = [k for k, v in self._jobs.items() if v.get("status") == "running"]
        base["details"].update({
            "datasets_library_available": datasets_available,
            "datasets_version": datasets_version,
            "streaming_setting": bool(getattr(self.settings, "ingestion_streaming", True)),
            "storage_root": str(self.storage_root),
            "disk": disk,
            "process_rss_mb": process_rss_mb(),
            "active_jobs": active,
            "max_records_setting": int(getattr(self.settings, "ingestion_max_records", 1000)),
            "batch_size_setting": int(getattr(self.settings, "ingestion_batch_size", 100)),
        })
        if not datasets_available:
            base["ok"] = False
            base["status"] = "degraded"
        return base

    # ------------------------------------------------------------------ settings helpers
    def _cfg_int(self, name: str, default: int) -> int:
        try:
            return int(getattr(self.settings, name, default))
        except (TypeError, ValueError):
            return default

    def _limits(self) -> Dict[str, int]:
        return {
            "max_records": max(1, self._cfg_int("ingestion_max_records", 1000)),
            "batch_size": max(1, min(self._cfg_int("ingestion_batch_size", 100), 500)),
            "max_field_chars": max(100, self._cfg_int("ingestion_max_field_chars", 20000)),
            "max_record_bytes": max(1024, self._cfg_int("ingestion_max_record_bytes", 256 * 1024)),
            "max_export_bytes": max(1, self._cfg_int("ingestion_max_export_mb", 512)) * 1024 * 1024,
            "max_memory_mb": max(128, self._cfg_int("ingestion_max_memory_mb", 1024)),
        }

    def _validate_ingest_id(self, value: str) -> str:
        if not isinstance(value, str) or not _ID_RE.match(value):
            raise ValueError("invalid ingest_id")
        return value

    def _ingest_dir(self, dataset_id: str, ingest_id: str) -> Path:
        self._validate_ingest_id(ingest_id)
        root = self.storage_root.resolve()
        path = (root / _slug(dataset_id) / ingest_id).resolve()
        if root not in path.parents:
            raise ValueError("invalid ingestion path")
        return path

    def find_ingestion_dir(self, ingest_id: str) -> Optional[Path]:
        self._validate_ingest_id(ingest_id)
        root = self.storage_root.resolve()
        matches = list(root.glob(f"*/{ingest_id}"))
        for match in matches:
            resolved = match.resolve()
            if root in resolved.parents and (resolved / "manifest.json").is_file():
                return resolved
        return None

    # ------------------------------------------------------------------ load_dataset access
    @staticmethod
    def _require_datasets():
        try:
            from datasets import load_dataset  # type: ignore
        except Exception as exc:  # noqa: BLE001
            raise IngestionError(
                "The Hugging Face 'datasets' library is not installed; streaming "
                "ingestion is unavailable (install datasets>=3.0)."
            ) from exc
        return load_dataset

    def _open_stream(self, dataset_id: str, config: Optional[str], split: str,
                     revision: Optional[str], token: Optional[str] = None):
        load_dataset = self._require_datasets()
        kwargs: Dict[str, Any] = {
            "name": config,
            "split": split,
            "streaming": True,
            "trust_remote_code": False,
        }
        if revision:
            kwargs["revision"] = revision
        tok = token if token is not None else (self._token or None)
        if tok:
            kwargs["token"] = tok
        return load_dataset(dataset_id, **kwargs)

    # ------------------------------------------------------------------ validation/normalization
    def validate_records(
        self,
        records: Iterable[Any],
        *,
        max_field_chars: Optional[int] = None,
        max_record_bytes: Optional[int] = None,
        drop_suspicious: bool = False,
        max_records: Optional[int] = None,
    ) -> Dict[str, Any]:
        limits = self._limits()
        max_chars = int(max_field_chars or limits["max_field_chars"])
        max_bytes = int(max_record_bytes or limits["max_record_bytes"])
        cap = int(max_records or limit_default(limits["max_records"]))
        valid: List[Dict[str, Any]] = []
        invalid: List[Dict[str, Any]] = []
        flags_found: List[Dict[str, Any]] = []
        truncated = 0
        seen_count = 0
        if isinstance(records, (str, bytes, dict)):
            return {"ok": False, "error": "records must be an iterable of record mappings"}
        try:
            iterator = iter(records)
        except TypeError:
            return {"ok": False, "error": "records must be an iterable of record mappings"}
        for idx, rec in enumerate(iterator):
            if seen_count >= cap:
                break
            seen_count += 1
            if not isinstance(rec, Mapping):
                invalid.append({"index": idx, "reason": "not_a_mapping",
                                "type": type(rec).__name__})
                continue
            if not rec:
                invalid.append({"index": idx, "reason": "empty_record"})
                continue
            raw_str = ""
            try:
                cleaned = _clean_record(dict(rec), max_chars)
                raw_str = json.dumps(cleaned, ensure_ascii=False, default=str)
            except Exception as exc:  # noqa: BLE001
                invalid.append({"index": idx, "reason": "unserializable",
                                "error": type(exc).__name__})
                continue
            if len(cleaned) > _MAX_FIELDS:
                invalid.append({"index": idx, "reason": "too_many_fields",
                                "fields": len(cleaned)})
                continue
            byte_len = len(raw_str.encode("utf-8"))
            if byte_len > max_bytes:
                invalid.append({"index": idx, "reason": "record_too_large",
                                "bytes": byte_len, "limit": max_bytes})
                continue
            if "[truncated]" in raw_str:
                truncated += 1
            # Malformed value checks: all fields must be JSON-safe after cleaning.
            if not isinstance(cleaned, dict) or not cleaned:
                invalid.append({"index": idx, "reason": "empty_after_cleaning"})
                continue
            flags: List[str] = []
            text_probe = " ".join(
                str(v) for v in cleaned.values() if isinstance(v, str)
            )[:4000]
            flags = scan_untrusted_text(text_probe)
            if flags:
                flags_found.append({"index": idx, "flags": flags})
                if drop_suspicious:
                    invalid.append({"index": idx, "reason": "suspicious_instruction_content",
                                    "flags": flags})
                    continue
            valid.append(cleaned)
        return {
            "ok": True,
            "valid_records": valid,
            "valid_count": len(valid),
            "invalid": invalid[:100],
            "invalid_count": len(invalid),
            "malformed_count": len(invalid),
            "total_seen": seen_count,
            "truncated_field_records": truncated,
            "untrusted_flags": flags_found[:100],
            "untrusted_flag_count": len(flags_found),
            "limits": {"max_field_chars": max_chars, "max_record_bytes": max_bytes,
                       "max_records": cap},
        }

    def normalize_records(
        self,
        records: Iterable[Dict[str, Any]],
        *,
        dataset_id: str,
        config: Optional[str] = None,
        split: str = "train",
        revision: Optional[str] = None,
        license_info: Optional[Dict[str, Any]] = None,
        start_index: int = 0,
    ) -> Dict[str, Any]:
        dataset_id = validate_repo_id(dataset_id, "dataset")
        split = validate_split(split)
        limits = self._limits()
        normalized: List[Dict[str, Any]] = []
        if isinstance(records, (str, bytes, dict)):
            return {"ok": False, "error": "records must be an iterable of record mappings"}
        for offset, rec in enumerate(records):
            if not isinstance(rec, Mapping):
                continue
            cleaned = _clean_record(dict(rec), limits["max_field_chars"])
            stream_index = int(start_index) + offset
            text = _extract_primary_text(cleaned)
            if not text.strip():
                text = _canonical_json(cleaned)
            text = sanitize_untrusted_text(text, max_chars=max(limits["max_field_chars"], 20000))
            content_sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
            fields_json = _canonical_json(cleaned)
            fields_sha = hashlib.sha256(fields_json.encode("utf-8")).hexdigest()
            dedup_key = hashlib.sha256(
                (fields_json + "\n" + text).encode("utf-8")
            ).hexdigest()
            record_id = hashlib.sha256(
                f"{dataset_id}|{config or ''}|{split}|{stream_index}|{content_sha}".encode("utf-8")
            ).hexdigest()[:32]
            lic = license_info if isinstance(license_info, dict) else {}
            normalized.append({
                "record_id": record_id,
                "stream_index": stream_index,
                "text": text,
                "fields": cleaned,
                "content_sha256": content_sha,
                "fields_sha256": fields_sha,
                "dedup_key": dedup_key,
                "injection_flags": scan_untrusted_text(text[:4000]),
                "untrusted": True,
                "source": {
                    "dataset_id": dataset_id,
                    "config": config,
                    "split": split,
                    "revision": revision or "unknown",
                    "license": lic.get("normalized") or [],
                    "license_category": lic.get("category"),
                    "license_risk": lic.get("risk"),
                    "record_index": stream_index,
                    "url": f"https://huggingface.co/datasets/{dataset_id}",
                },
            })
        return {
            "ok": True,
            "records": normalized,
            "count": len(normalized),
            "dataset_id": dataset_id,
            "config": config,
            "split": split,
            "revision": revision,
        }

    def deduplicate_records(
        self,
        records: Iterable[Dict[str, Any]],
        *,
        seen_hashes: Optional[Set[str]] = None,
        existing_hashes: Optional[Iterable[str]] = None,
    ) -> Dict[str, Any]:
        seen = seen_hashes if seen_hashes is not None else set()
        if not isinstance(seen, set):
            return {"ok": False, "error": "seen_hashes must be a set when provided"}
        if existing_hashes:
            for h in existing_hashes:
                if h:
                    seen.add(str(h))
        unique: List[Dict[str, Any]] = []
        duplicates: List[Dict[str, Any]] = []
        for idx, rec in enumerate(records or []):
            if not isinstance(rec, Mapping):
                continue
            if rec.get("dedup_key"):
                key = str(rec["dedup_key"])
            elif rec.get("content_sha256"):
                key = str(rec["content_sha256"])
            else:
                key = hashlib.sha256(_canonical_json(safe_jsonable(rec)).encode("utf-8")).hexdigest()
            if key in seen:
                duplicates.append({"index": idx, "dedup_key": key,
                                   "record_id": rec.get("record_id")})
                continue
            seen.add(key)
            unique.append(dict(rec))
        return {
            "ok": True,
            "unique_records": unique,
            "unique_count": len(unique),
            "duplicates_count": len(duplicates),
            "duplicates": duplicates[:50],
            "seen_count": len(seen),
        }

    # ------------------------------------------------------------------ checkpoint/manifest IO
    def save_dataset_checkpoint(self, checkpoint: Dict[str, Any],
                                ingest_id: Optional[str] = None) -> Dict[str, Any]:
        if not isinstance(checkpoint, dict):
            return {"ok": False, "error": "checkpoint must be an object"}
        cp = dict(checkpoint)
        target_id = ingest_id or cp.get("ingest_id")
        if not target_id:
            return {"ok": False, "error": "ingest_id or checkpoint.ingest_id is required"}
        self._validate_ingest_id(str(target_id))
        directory = self.find_ingestion_dir(str(target_id))
        if directory is None:
            dataset_id = cp.get("dataset_id")
            if not dataset_id:
                return {"ok": False, "error": "checkpoint directory not found for ingest_id"}
            directory = self._ingest_dir(validate_repo_id(str(dataset_id), "dataset"), str(target_id))
        directory.mkdir(parents=True, exist_ok=True)
        cp["ingest_id"] = target_id
        cp["updated_at"] = time.time()
        path = directory / "checkpoint.json"
        _atomic_write_json(path, cp)
        return {
            "ok": True,
            "ingest_id": target_id,
            "checkpoint_path": str(path),
            "updated_at": cp["updated_at"],
            "status": cp.get("status"),
        }

    def _load_checkpoint_and_manifest(self, ingest_id: str) -> Tuple[Optional[Path], Dict[str, Any], Dict[str, Any]]:
        directory = self.find_ingestion_dir(ingest_id)
        if directory is None:
            return None, {}, {}
        manifest = {}
        checkpoint = {}
        try:
            manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            manifest = {}
        try:
            checkpoint = json.loads((directory / "checkpoint.json").read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            checkpoint = {}
        return directory, manifest, checkpoint

    def verify_ingestion(self, ingest_id: str) -> Dict[str, Any]:
        directory, manifest, _checkpoint = self._load_checkpoint_and_manifest(str(ingest_id))
        if directory is None or not manifest:
            return {"ok": False, "error": "ingestion not found"}
        records_path = directory / "records.jsonl"
        if not records_path.is_file():
            return {"ok": False, "ingest_id": ingest_id,
                    "error": "records.jsonl is missing", "manifest_path": str(directory / "manifest.json")}
        actual_sha = file_sha256(records_path)
        expected_sha = manifest.get("records_sha256")
        lines = 0
        with records_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    lines += 1
        integrity_ok = bool(expected_sha) and actual_sha == expected_sha
        count_ok = lines == int(manifest.get("records_written") or 0)
        return {
            "ok": bool(integrity_ok and count_ok),
            "ingest_id": ingest_id,
            "dataset_id": manifest.get("dataset_id"),
            "status": manifest.get("status"),
            "records_path": str(records_path),
            "records_lines": lines,
            "records_written": manifest.get("records_written"),
            "sha256_actual": actual_sha,
            "sha256_expected": expected_sha,
            "integrity_ok": integrity_ok,
            "count_ok": count_ok,
            "bytes": records_path.stat().st_size,
        }

    # ------------------------------------------------------------------ streaming
    def _iter_raw_stream(self, dataset_id: str, config: Optional[str], split: str,
                         revision: Optional[str], cancel_event: Optional[threading.Event] = None,
                         max_records: Optional[int] = None) -> Generator[Any, None, None]:
        ds = self._open_stream(dataset_id, config, split, revision)
        count = 0
        for rec in ds:
            if cancel_event is not None and cancel_event.is_set():
                return
            yield rec
            count += 1
            if max_records is not None and count >= int(max_records):
                return

    def stream_dataset(
        self,
        dataset_id: str,
        *,
        config: Optional[str] = None,
        split: str = "train",
        batch_size: Optional[int] = None,
        max_records: Optional[int] = None,
        revision: Optional[str] = None,
        include_metadata: bool = True,
        cancel_event: Optional[threading.Event] = None,
    ) -> Generator[Dict[str, Any], None, None]:
        """Yield streaming batches directly from ``datasets.load_dataset(streaming=True)``."""
        dataset_id = validate_repo_id(dataset_id, "dataset")
        config = validate_config_name(config)
        split = validate_split(split)
        revision = validate_revision(revision)
        limits = self._limits()
        bs = max(1, min(int(batch_size or limits["batch_size"]), 500))
        cap = min(int(max_records), limits["max_records"]) if max_records else limits["max_records"]
        source = {
            "dataset_id": dataset_id, "config": config, "split": split,
            "revision_requested": revision,
            "url": f"https://huggingface.co/datasets/{dataset_id}",
            "streaming": True, "trust_remote_code": False,
        }
        batch: List[Any] = []
        batch_index = 0
        seen = 0
        try:
            for rec in self._iter_raw_stream(dataset_id, config, split, revision,
                                             cancel_event=cancel_event, max_records=cap):
                batch.append(rec)
                seen += 1
                if len(batch) >= bs:
                    yield {
                        "ok": True, "batch_index": batch_index, "records": batch,
                        "count": len(batch), "seen": seen, "source": source if include_metadata else None,
                    }
                    batch = []
                    batch_index += 1
                if cancel_event is not None and cancel_event.is_set():
                    break
            if batch:
                yield {"ok": True, "batch_index": batch_index, "records": batch,
                       "count": len(batch), "seen": seen,
                       "source": source if include_metadata else None}
        except IngestionError as exc:
            yield {"ok": False, "batch_index": batch_index, "error": str(exc),
                   "error_type": type(exc).__name__, "seen": seen, "source": source}
        except Exception as exc:  # noqa: BLE001
            msg = redact_text(f"{type(exc).__name__}: {exc}", self._secrets)[:400]
            yield {"ok": False, "batch_index": batch_index,
                   "error": f"dataset stream failed: {msg}",
                   "error_type": type(exc).__name__, "seen": seen, "source": source}

    def execute(self, action: str, **params: Any) -> Dict[str, Any]:
        if action == "stream_dataset":
            if not self._initialized:
                self.initialize()
            started = time.time()
            try:
                max_batches = max(1, min(int(params.pop("max_batches", 2) or 2), 10))
                params.pop("cancel_event", None)
                gen = self.stream_dataset(**params)
                batches: List[Dict[str, Any]] = []
                ok = True
                error = None
                for _ in range(max_batches):
                    try:
                        batch = next(gen)
                    except StopIteration:
                        break
                    if not batch.get("ok"):
                        ok = False
                        error = batch.get("error")
                        break
                    batches.append({
                        "batch_index": batch.get("batch_index"),
                        "count": batch.get("count"),
                        "seen": batch.get("seen"),
                        "records_preview": safe_jsonable(batch.get("records", [])[:2]),
                    })
                try:
                    gen.close()
                except Exception:  # noqa: BLE001
                    pass
                return self._envelope(
                    action, ok=ok, status="ok" if ok else "error",
                    data={
                        "batches": batches, "batch_count": len(batches),
                        "records_previewed": sum(b.get("count") or 0 for b in batches),
                        "note": "Preview consumed from a real streaming iterator; "
                                "no dataset was fully downloaded.",
                    },
                    error=error,
                    duration_ms=(time.time() - started) * 1000,
                    provenance={"source": "huggingface_datasets_streaming",
                                "streaming": True},
                )
            except Exception as exc:  # noqa: BLE001
                return self._envelope(action, ok=False, status="error",
                                      error=redact_text(str(exc), self._secrets)[:400])
        return super().execute(action, **params)

    # ------------------------------------------------------------------ ingestion core
    def _resource_status(self, limits: Dict[str, int], bytes_written: int,
                         output_dir: Path) -> Optional[str]:
        try:
            usage = shutil.disk_usage(str(output_dir))
            free_mb = usage.free / (1024 ** 2)
            if free_mb < 48:
                return f"low disk space ({free_mb:.1f} MB free)"
        except Exception:  # noqa: BLE001
            pass
        rss = process_rss_mb()
        if rss is not None and rss > float(limits["max_memory_mb"]):
            return f"process memory {rss:.1f} MB exceeds limit {limits['max_memory_mb']} MB"
        try:
            import psutil  # type: ignore

            avail_mb = psutil.virtual_memory().available / (1024 ** 2)
            if avail_mb < 192:
                return f"system available memory too low ({avail_mb:.1f} MB)"
        except Exception:  # noqa: BLE001
            pass
        if bytes_written > limits["max_export_bytes"]:
            return (f"export size exceeded limit {limits['max_export_bytes'] // (1024 ** 2)} MB")
        return None

    def _license_context(self, dataset_id: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Best-effort Hub metadata lookup with license analysis."""
        meta: Dict[str, Any] = {}
        try:
            info = self.hub.dataset_info(dataset_id, prefer_sdk=False)
            if isinstance(info, dict):
                meta = {
                    "sha": info.get("sha"),
                    "gated": info.get("gated"),
                    "private": info.get("private"),
                    "last_modified": info.get("lastModified"),
                    "downloads": info.get("downloads"),
                    "likes": info.get("likes"),
                    "license_raw": info.get("cardData", {}).get("license") if isinstance(info.get("cardData"), dict) else None,
                    "card_license_tags": [t for t in (info.get("tags") or []) if str(t).lower().startswith("license:")],
                    "card_language": info.get("cardData", {}).get("language") if isinstance(info.get("cardData"), dict) else None,
                    "card_task_categories": info.get("cardData", {}).get("task_categories") if isinstance(info.get("cardData"), dict) else None,
                }
        except Exception as exc:  # noqa: BLE001
            meta = {"metadata_error": f"{type(exc).__name__}: {redact_text(str(exc), self._secrets)[:200]}"}
        raw_license = meta.get("license_raw")
        if not raw_license:
            for tag in meta.get("card_license_tags") or []:
                raw_license = str(tag).split(":", 1)[1]
                break
        if self.discovery is not None:
            try:
                analysis = self.discovery.validate_dataset_license(
                    license_id=raw_license if raw_license is not None else "",
                    details={"gated": meta.get("gated"), "license_raw": raw_license},
                )
            except Exception:  # noqa: BLE001
                analysis = analyze_license(raw_license, gated=meta.get("gated"), kind="dataset")
        else:
            analysis = analyze_license(raw_license, gated=meta.get("gated"), kind="dataset")
        if raw_license is None:
            # License truly absent from Hub metadata: keep unknown/high risk.
            analysis = analyze_license(None, gated=meta.get("gated"), kind="dataset", source="hub_metadata")
        return meta, analysis

    def ingest_dataset(
        self,
        dataset_id: str,
        *,
        config: Optional[str] = None,
        split: str = "train",
        revision: Optional[str] = None,
        max_records: Optional[int] = None,
        batch_size: Optional[int] = None,
        accept_license: bool = False,
        ingest_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        dataset_id = validate_repo_id(dataset_id, "dataset")
        config = validate_config_name(config)
        split = validate_split(split)
        revision = validate_revision(revision)
        limits = self._limits()
        if not bool(getattr(self.settings, "ingestion_streaming", True)):
            return {
                "ok": False, "status": "blocked",
                "error": "INGESTION_STREAMING must be true; full dataset downloads are disabled.",
            }
        bs = max(1, min(int(batch_size or limits["batch_size"]), 500))
        cap = min(int(max_records), limits["max_records"]) if max_records else limits["max_records"]
        cap = max(1, int(cap))
        if ingest_id is not None:
            self._validate_ingest_id(ingest_id)
        else:
            ingest_id = "ing_" + time.strftime("%Y%m%d_%H%M%S") + "_" + new_id("x").split("_")[-1][:6]

        meta, license_analysis = self._license_context(dataset_id)
        if license_analysis.get("risk") in ("high", "unknown") or license_analysis.get("category") in ("custom", "non_commercial", "unknown"):
            if not accept_license:
                return {
                    "ok": False, "status": "license_review_required",
                    "error": (
                        "Dataset license requires explicit review before ingestion "
                        f"(license={license_analysis.get('normalized') or 'unknown'}, "
                        f"category={license_analysis.get('category')}, risk={license_analysis.get('risk')}). "
                        "Inspect the card and call again with accept_license=true if permitted."
                    ),
                    "dataset_id": dataset_id,
                    "license": license_analysis,
                }
        if meta.get("gated") and not self._token:
            return {
                "ok": False, "status": "gated_auth_required",
                "error": "Dataset is gated and HF_TOKEN is not configured; cannot stream it.",
                "dataset_id": dataset_id, "license": license_analysis,
            }

        directory = self._ingest_dir(dataset_id, ingest_id)
        with self._jobs_lock:
            existing = self._jobs.get(ingest_id)
            if existing and existing.get("status") == "running":
                return {"ok": False, "status": "already_running",
                        "error": f"ingestion job {ingest_id} is already running"}
            cancel_event = threading.Event()
            self._jobs[ingest_id] = {
                "ingest_id": ingest_id, "dataset_id": dataset_id,
                "status": "running", "started_at": time.time(),
                "cancel_event": cancel_event,
            }
        try:
            directory.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            with self._jobs_lock:
                self._jobs.pop(ingest_id, None)
            return {"ok": False, "status": "exists",
                    "error": f"ingestion directory already exists for {ingest_id}"}

        manifest: Dict[str, Any] = {
            "schema_version": 1,
            "ingest_id": ingest_id,
            "dataset_id": dataset_id,
            "dataset_url": f"https://huggingface.co/datasets/{dataset_id}",
            "config": config,
            "split": split,
            "revision_requested": revision,
            "resolved_revision": meta.get("sha"),
            "license": license_analysis,
            "hub_metadata": safe_jsonable(meta),
            "streaming": True,
            "trust_remote_code": False,
            "max_records": cap,
            "batch_size": bs,
            "requested_max_records": max_records,
            "accept_license": bool(accept_license),
            "license_accepted": bool(accept_license),
            "status": "running",
            "created_at": time.time(),
            "updated_at": time.time(),
            "records_seen": 0,
            "records_written": 0,
            "duplicates": 0,
            "invalid": 0,
            "batches": 0,
            "bytes_written": 0,
            "truncated_field_records": 0,
            "untrusted_flag_count": 0,
            "warnings": list(license_analysis.get("warnings") or []) + (
                [f"Hub metadata warning: {meta['metadata_error']}"] if meta.get("metadata_error") else []
            ),
            "records_sha256": None,
            "records_bytes": 0,
            "records_file": "records.jsonl",
            "rejected_file": "rejected.jsonl",
            "manifest_path": str(directory / "manifest.json"),
            "checkpoint_path": str(directory / "checkpoint.json"),
            "storage_dir": str(directory),
        }
        checkpoint: Dict[str, Any] = {
            "ingest_id": ingest_id, "dataset_id": dataset_id,
            "config": config, "split": split,
            "revision_requested": revision, "resolved_revision": meta.get("sha"),
            "status": "running", "batch_size": bs, "max_records": cap,
            "records_seen": 0, "records_written": 0, "duplicates": 0,
            "invalid": 0, "batches": 0, "bytes_written": 0,
            "last_stream_index": -1, "started_at": time.time(),
            "updated_at": time.time(), "errors": [],
        }
        _atomic_write_json(directory / "manifest.json", manifest)
        _atomic_write_json(directory / "checkpoint.json", checkpoint)
        result = self._run_ingestion(
            directory, manifest, checkpoint, cancel_event,
            resume_from_seen=0, seen_hashes=set(), existing_records=False,
        )
        return result

    def _run_ingestion(
        self,
        directory: Path,
        manifest: Dict[str, Any],
        checkpoint: Dict[str, Any],
        cancel_event: threading.Event,
        *,
        resume_from_seen: int,
        seen_hashes: Set[str],
        existing_records: bool,
        base_written: int = 0,
    ) -> Dict[str, Any]:
        limits = self._limits()
        dataset_id = manifest["dataset_id"]
        config = manifest.get("config")
        split = manifest.get("split") or "train"
        revision = manifest.get("revision_requested")
        batch_size = int(manifest.get("batch_size") or limits["batch_size"])
        max_records = int(manifest.get("max_records") or limits["max_records"])
        records_path = directory / "records.jsonl"
        rejected_path = directory / "rejected.jsonl"
        records_sha = manifest.get("records_sha256")
        checkpoint_interval_batches = max(1, 1)
        started = time.time()
        stream_attempts = 3
        attempt = 0
        final_status = "completed"
        stop_reason: Optional[str] = None
        last_error: Optional[str] = None
        lines_written_this_run = 0
        state = {
            "seen": 0,
            "written": 0,
            "duplicates": 0,
            "invalid": 0,
            "batches": 0,
            "bytes_written": 0,
            "truncated": 0,
            "flags": 0,
            "last_stream_index": -1,
        }

        def write_jsonl(fh, items: List[Dict[str, Any]]) -> int:
            written_bytes = 0
            for item in items:
                line = json.dumps(item, ensure_ascii=False, separators=(",", ":"), default=str) + "\n"
                fh.write(line)
                written_bytes += len(line.encode("utf-8"))
            fh.flush()
            return written_bytes

        initial_resume = max(0, int(resume_from_seen or 0))
        base_written_count = max(0, int(base_written or 0)) if existing_records else 0
        state["bytes_written"] = (records_path.stat().st_size if existing_records and records_path.is_file() else 0)
        if initial_resume >= max_records:
            stop_reason = "max_records"
        with records_path.open("a" if existing_records else "w", encoding="utf-8") as out_fh:
            while attempt < stream_attempts and stop_reason is None:
                attempt += 1
                try:
                    iterator = self._iter_raw_stream(
                        dataset_id, config, split, revision,
                        cancel_event=cancel_event,
                    )
                    raw_index = -1
                    batch_raw: List[Tuple[int, Any]] = []
                    skip_count = initial_resume + state["seen"]
                    attempt_remaining = max(0, max_records - skip_count)
                    if attempt_remaining <= 0:
                        stop_reason = "max_records"
                        close = getattr(iterator, "close", None)
                        if callable(close):
                            try:
                                close()
                            except Exception:  # noqa: BLE001
                                pass
                        break
                    try:
                        for rec in iterator:
                            if cancel_event.is_set():
                                stop_reason = "cancelled"
                                break
                            raw_index += 1
                            if raw_index < skip_count:
                                continue
                            batch_raw.append((raw_index, rec))
                            consumed_attempt = raw_index - skip_count + 1
                            total_after = initial_resume + state["seen"] + len(batch_raw)
                            if (len(batch_raw) >= batch_size
                                    or consumed_attempt >= attempt_remaining
                                    or total_after >= max_records):
                                loop = self._process_batch(
                                    batch_raw, out_fh, state, seen_hashes, manifest,
                                    limits, rejected_path, records_path, batch_size,
                                )
                                state["seen"] += loop[1]
                                batch_raw = []
                                self._persist_progress(
                                    directory, manifest, checkpoint, state, status="running",
                                    base_seen=initial_resume, base_written=base_written_count,
                                )
                                if loop[2] is not None:
                                    stop_reason = loop[2]
                                    break
                                if initial_resume + state["seen"] >= max_records:
                                    stop_reason = "max_records"
                                    break
                                res_err = self._resource_status(limits, state["bytes_written"], directory)
                                if res_err:
                                    stop_reason = "resource_limit:" + res_err
                                    break
                    finally:
                        close = getattr(iterator, "close", None)
                        if callable(close):
                            try:
                                close()
                            except Exception:  # noqa: BLE001
                                pass
                    if stop_reason is None:
                        if batch_raw:
                            loop = self._process_batch(
                                batch_raw, out_fh, state, seen_hashes, manifest,
                                limits, rejected_path, records_path, batch_size,
                            )
                            state["seen"] += loop[1]
                            batch_raw = []
                            if loop[2] is not None:
                                stop_reason = loop[2]
                        if stop_reason is None:
                            if initial_resume + state["seen"] >= max_records:
                                stop_reason = "max_records"
                            else:
                                stop_reason = "end_of_split"
                    elif stop_reason != "max_records" and stop_reason != "cancelled":
                        # resource limit or other terminal: flush partial batch
                        if batch_raw:
                            loop = self._process_batch(
                                batch_raw, out_fh, state, seen_hashes, manifest,
                                limits, rejected_path, records_path, batch_size,
                            )
                            state["seen"] += loop[1]
                            batch_raw = []
                    break
                except IngestionError as exc:
                    last_error = str(exc)
                    break
                except Exception as exc:  # noqa: BLE001
                    last_error = redact_text(f"{type(exc).__name__}: {exc}", self._secrets)[:500]
                    if attempt < stream_attempts and not cancel_event.is_set():
                        logger.warning("dataset stream error (attempt %s/%s): %s",
                                       attempt, stream_attempts, last_error)
                        checkpoint["errors"] = list(checkpoint.get("errors") or [])[-4:] + [last_error]
                        last_error = None
                        time.sleep(min(1.0 * attempt, 2.0))
                        continue
                    break

        # Finalize status.
        if stop_reason and stop_reason.startswith("cancelled"):
            final_status = "cancelled"
        elif stop_reason and stop_reason.startswith("resource_limit"):
            final_status = "resource_limit"
            last_error = stop_reason.split(":", 1)[1] if ":" in stop_reason else stop_reason
        elif stop_reason in ("max_records", "end_of_split") and last_error is None:
            final_status = "completed"
        elif last_error is not None:
            final_status = "failed"
        else:
            final_status = "completed"

        records_sha = file_sha256(records_path)
        total_written = 0
        with records_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    total_written += 1
        total_seen = initial_resume + state["seen"]
        now = time.time()
        manifest.update({
            "status": final_status,
            "updated_at": now,
            "finished_at": now,
            "records_seen": total_seen,
            "records_written": total_written,
            "duplicates": int(manifest.get("duplicates") or 0) + state["duplicates"],
            "invalid": int(manifest.get("invalid") or 0) + state["invalid"],
            "batches": int(manifest.get("batches") or 0) + state["batches"],
            "bytes_written": records_path.stat().st_size,
            "truncated_field_records": int(manifest.get("truncated_field_records") or 0) + state["truncated"],
            "untrusted_flag_count": int(manifest.get("untrusted_flag_count") or 0) + state["flags"],
            "records_sha256": records_sha,
            "records_bytes": records_path.stat().st_size,
            "records_file": records_path.name,
            "limit_reached": stop_reason == "max_records",
            "end_reason": stop_reason,
            "accept_license": bool(manifest.get("accept_license", False)),
            "duration_seconds": round(now - started, 3),
        })
        if last_error:
            manifest["error"] = last_error
            manifest.setdefault("errors", [])
            manifest["errors"] = (list(manifest["errors"]) + [last_error])[-5:]
        checkpoint.update({
            "status": final_status,
            "updated_at": now,
            "records_seen": total_seen,
            "records_written": total_written,
            "duplicates": manifest["duplicates"],
            "invalid": manifest["invalid"],
            "batches": manifest["batches"],
            "bytes_written": manifest["bytes_written"],
            "last_stream_index": state["last_stream_index"],
            "errors": (list(checkpoint.get("errors") or []) + ([last_error] if last_error else []))[-5:],
            "end_reason": stop_reason,
        })
        _atomic_write_json(directory / "manifest.json", manifest)
        _atomic_write_json(directory / "checkpoint.json", checkpoint)
        with self._jobs_lock:
            job = self._jobs.get(manifest["ingest_id"])
            if job is not None:
                job["status"] = final_status
                job["finished_at"] = now
        ok = final_status == "completed"
        return {
            "ok": ok,
            "status": final_status,
            "ingest_id": manifest["ingest_id"],
            "dataset_id": dataset_id,
            "summary": {
                "config": config, "split": split,
                "revision": manifest.get("resolved_revision") or revision,
                "records_seen": total_seen,
                "records_written": total_written,
                "duplicates_skipped": manifest["duplicates"],
                "invalid_skipped": manifest["invalid"],
                "batches": manifest["batches"],
                "bytes_written": manifest["bytes_written"],
                "limit_reached": manifest.get("limit_reached"),
                "end_reason": stop_reason,
                "duration_seconds": manifest["duration_seconds"],
            },
            "records_path": str(records_path),
            "manifest_path": str(directory / "manifest.json"),
            "checkpoint_path": str(directory / "checkpoint.json"),
            "license": manifest.get("license"),
            "integrity": {"records_sha256": records_sha, "algorithm": "sha256"},
            "warnings": manifest.get("warnings") or [],
            "error": last_error,
            "provenance": {
                "source": "huggingface_datasets_streaming",
                "dataset_id": dataset_id,
                "revision": manifest.get("resolved_revision"),
                "ingest_id": manifest["ingest_id"],
                "streaming": True,
            },
        }

    def _process_batch(
        self,
        batch_raw: List[Tuple[int, Any]],
        out_fh,
        state: Dict[str, Any],
        seen_hashes: Set[str],
        manifest: Dict[str, Any],
        limits: Dict[str, int],
        rejected_path: Path,
        records_path: Path,
        batch_size: int,
    ) -> Tuple[int, int, Optional[str]]:
        raw_records = [rec for _idx, rec in batch_raw]
        start_stream_index = batch_raw[0][0] if batch_raw else 0
        validation = self.validate_records(
            raw_records,
            max_records=limits["max_records"],
            max_field_chars=limits["max_field_chars"],
            max_record_bytes=limits["max_record_bytes"],
        )
        if not validation.get("ok"):
            return 0, len(raw_records), "validation_error:" + str(validation.get("error"))
        invalid_list = list(validation.get("invalid") or [])
        state["invalid"] += int(validation.get("invalid_count") or 0)
        state["truncated"] += int(validation.get("truncated_field_records") or 0)
        state["flags"] += int(validation.get("untrusted_flag_count") or 0)
        if invalid_list:
            try:
                with rejected_path.open("a", encoding="utf-8") as rfh:
                    for inv in invalid_list[:100]:
                        rfh.write(json.dumps({
                            "stream_index": start_stream_index + int(inv.get("index") or 0),
                            "reason": inv.get("reason"),
                            "error": inv.get("error"),
                        }, ensure_ascii=False) + "\n")
            except Exception:  # noqa: BLE001
                pass
        valid_input = list(validation.get("valid_records") or [])
        norm = self.normalize_records(
            valid_input,
            dataset_id=manifest["dataset_id"],
            config=manifest.get("config"),
            split=manifest.get("split") or "train",
            revision=manifest.get("resolved_revision") or manifest.get("revision_requested"),
            license_info=manifest.get("license"),
            start_index=start_stream_index,
        )
        normalized_all = list(norm.get("records") or [])
        dedup = self.deduplicate_records(normalized_all, seen_hashes=seen_hashes)
        unique = list(dedup.get("unique_records") or [])
        state["duplicates"] += int(dedup.get("duplicates_count") or 0)
        now = time.time()
        for rec in unique:
            rec["ingested_at"] = now
        written_bytes = 0
        if unique:
            for item in unique:
                line = json.dumps(item, ensure_ascii=False, separators=(",", ":"), default=str) + "\n"
                out_fh.write(line)
                written_bytes += len(line.encode("utf-8"))
            out_fh.flush()
        state["written"] += len(unique)
        state["bytes_written"] += written_bytes
        state["batches"] += 1
        if batch_raw:
            state["last_stream_index"] = batch_raw[-1][0]
        return len(unique), len(raw_records), None

    def _persist_progress(self, directory: Path, manifest: Dict[str, Any],
                          checkpoint: Dict[str, Any], state: Dict[str, Any],
                          status: str = "running", *, base_seen: int = 0,
                          base_written: int = 0) -> None:
        now = time.time()
        manifest["updated_at"] = now
        checkpoint.update({
            "status": status,
            "updated_at": now,
            "batches": state["batches"],
            "records_written": int(base_written) + state["written"],
            "records_seen": int(base_seen) + state["seen"],
            "duplicates": state["duplicates"],
            "invalid": state["invalid"],
            "bytes_written": state["bytes_written"],
            "last_stream_index": state["last_stream_index"],
        })
        try:
            _atomic_write_json(directory / "manifest.json", manifest)
            _atomic_write_json(directory / "checkpoint.json", checkpoint)
        except Exception:  # noqa: BLE001
            logger.warning("could not persist ingestion checkpoint", exc_info=True)

    # ------------------------------------------------------------------ resume/cancel/inspect
    def resume_ingestion(
        self,
        ingest_id: str,
        *,
        max_records: Optional[int] = None,
        batch_size: Optional[int] = None,
        accept_license: bool = False,
    ) -> Dict[str, Any]:
        self._validate_ingest_id(str(ingest_id))
        directory, manifest, checkpoint = self._load_checkpoint_and_manifest(str(ingest_id))
        if directory is None or not manifest:
            return {"ok": False, "status": "not_found",
                    "error": f"no ingestion found for ingest_id '{ingest_id}'"}
        status = manifest.get("status")
        if status == "completed":
            return {"ok": True, "status": "already_completed", "ingest_id": ingest_id,
                    "summary": manifest.get("summary") or {
                        "records_seen": manifest.get("records_seen"),
                        "records_written": manifest.get("records_written"),
                    },
                    "integrity": self.verify_ingestion(str(ingest_id))}
        license_risk = (manifest.get("license") or {}).get("risk")
        if license_risk == "high" and not (accept_license or manifest.get("license_accepted")):
            return {"ok": False, "status": "license_review_required",
                    "error": "High-risk/unknown license requires explicit accept_license=true on resume.",
                    "license": manifest.get("license")}
        records_path = directory / "records.jsonl"
        if not records_path.is_file():
            return {"ok": False, "status": "failed",
                    "error": "cannot resume: records file is missing"}
        # Verify existing prefix integrity (hash chain not available, but line/hash consistency).
        resume_from_seen = int(checkpoint.get("records_seen") or 0)
        existing_hashes: Set[str] = set()
        existing_written = 0
        with records_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                existing_written += 1
                try:
                    rec = json.loads(line)
                    key = rec.get("dedup_key") or rec.get("content_sha256")
                    if key:
                        existing_hashes.add(str(key))
                except Exception:  # noqa: BLE001
                    return {"ok": False, "status": "corrupt",
                            "error": "existing records.jsonl contains malformed JSON; cannot resume safely"}
        if existing_written != int(checkpoint.get("records_written") or 0):
            # Trust actual file as source of truth for counts/dedup, but keep going
            # only if the checkpoint isn't ahead of what is on disk.
            if existing_written < int(checkpoint.get("records_written") or 0):
                resume_from_seen = 0
                # Rebuild hashes, re-scan from start; duplicates are skipped.
            checkpoint["records_written"] = existing_written
        if max_records is not None:
            manifest["max_records"] = max(1, min(int(max_records), self._limits()["max_records"]))
        if batch_size is not None:
            manifest["batch_size"] = max(1, min(int(batch_size), 500))
        manifest["status"] = "running"
        manifest["license_accepted"] = bool(manifest.get("license_accepted") or accept_license)
        manifest["resumed_at"] = time.time()
        manifest["resume_count"] = int(manifest.get("resume_count") or 0) + 1
        manifest["records_written"] = int(manifest.get("records_written") or existing_written)
        with self._jobs_lock:
            active = self._jobs.get(str(ingest_id))
            if active and active.get("status") == "running":
                return {"ok": False, "status": "already_running",
                        "error": f"ingestion job {ingest_id} is already running"}
            cancel_event = threading.Event()
            self._jobs[str(ingest_id)] = {
                "ingest_id": str(ingest_id), "dataset_id": manifest["dataset_id"],
                "status": "running", "started_at": time.time(), "cancel_event": cancel_event,
            }
        _atomic_write_json(directory / "manifest.json", manifest)
        _atomic_write_json(directory / "checkpoint.json", checkpoint)
        result = self._run_ingestion(
            directory, manifest, checkpoint, cancel_event,
            resume_from_seen=resume_from_seen, seen_hashes=existing_hashes,
            existing_records=existing_written > 0, base_written=existing_written,
        )
        return result

    def cancel_ingestion(self, ingest_id: str) -> Dict[str, Any]:
        ingest_id = str(ingest_id)
        if not _ID_RE.match(ingest_id):
            return {"ok": False, "error": "invalid ingest_id"}
        with self._jobs_lock:
            job = self._jobs.get(ingest_id)
            if job and job.get("cancel_event") is not None:
                job["cancel_event"].set()
                job["status"] = "cancelling"
                return {"ok": True, "ingest_id": ingest_id, "status": "cancelling",
                        "detail": "cancellation requested; the loop stops at the next record/batch boundary"}
        directory, manifest, checkpoint = self._load_checkpoint_and_manifest(ingest_id)
        if directory is None or not manifest:
            return {"ok": False, "status": "not_found", "error": "ingestion not found"}
        if manifest.get("status") in ("completed", "failed", "cancelled"):
            return {"ok": True, "ingest_id": ingest_id, "status": manifest.get("status"),
                    "detail": "job is not running; state unchanged"}
        manifest["status"] = "cancelled"
        checkpoint["status"] = "cancelled"
        manifest["updated_at"] = time.time()
        checkpoint["updated_at"] = time.time()
        _atomic_write_json(directory / "manifest.json", manifest)
        _atomic_write_json(directory / "checkpoint.json", checkpoint)
        return {"ok": True, "ingest_id": ingest_id, "status": "cancelled"}

    def get_ingestion(self, ingest_id: str) -> Dict[str, Any]:
        directory, manifest, checkpoint = self._load_checkpoint_and_manifest(str(ingest_id))
        if directory is None:
            return {"ok": False, "status": "not_found", "error": "ingestion not found"}
        return {
            "ok": True,
            "ingest_id": ingest_id,
            "status": manifest.get("status"),
            "manifest": manifest,
            "checkpoint": checkpoint,
            "integrity": self.verify_ingestion(str(ingest_id)),
        }

    def list_ingestions(self, limit: int = 20) -> Dict[str, Any]:
        items: List[Dict[str, Any]] = []
        try:
            manifests = sorted(
                self.storage_root.glob("*/*/manifest.json"),
                key=lambda p: p.stat().st_mtime if p.exists() else 0,
                reverse=True,
            )
        except Exception:  # noqa: BLE001
            manifests = []
        for path in manifests[:max(1, min(int(limit or 20), 100))]:
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                items.append({
                    "ingest_id": data.get("ingest_id"),
                    "dataset_id": data.get("dataset_id"),
                    "config": data.get("config"),
                    "split": data.get("split"),
                    "status": data.get("status"),
                    "records_written": data.get("records_written"),
                    "records_seen": data.get("records_seen"),
                    "duplicates": data.get("duplicates"),
                    "invalid": data.get("invalid"),
                    "limited": data.get("limit_reached"),
                    "license": {
                        "normalized": (data.get("license") or {}).get("normalized"),
                        "risk": (data.get("license") or {}).get("risk"),
                    },
                    "updated_at": data.get("updated_at"),
                    "finished_at": data.get("finished_at"),
                    "records_sha256": data.get("records_sha256"),
                    "manifest_path": str(path),
                })
            except Exception:  # noqa: BLE001
                continue
        return {"ok": True, "ingestions": items, "count": len(items),
                "storage_root": str(self.storage_root)}


def limit_default(value: int) -> int:
    return max(1, int(value))
