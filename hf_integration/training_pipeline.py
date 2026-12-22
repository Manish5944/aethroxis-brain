"""HF_TRAINING_PIPELINE - approval-gated, adapter-only Hugging Face fine-tuning.

Real training path (when the ML stack is installed and hardware allows):
transformers + datasets + accelerate + peft (LoRA / QLoRA) + safetensors,
saving adapters separately from the base model (base weights are never
modified or overwritten). Every action is gated by explicit approval, license
and compatibility checks, hardware/disk estimates and honest blocker reports.

No training job is ever reported as completed unless an actual Trainer run
finished and saved adapter files. Unverified models are never auto-promoted.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import logging
import math
import os
import platform
import re
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from hf_integration.base import HFModule, new_id
from hf_integration.hardware import (
    disk_info,
    hardware_summary,
    installed_packages,
    process_rss_mb,
    probe_hardware,
)
from hf_integration.paths import resolve_hf_dirs
from hf_integration.security import (
    file_sha256,
    redact_text,
    safe_jsonable,
    sanitize_untrusted_text,
    validate_repo_id,
    validate_revision,
)

logger = logging.getLogger(__name__)

_JOB_ID_RE = re.compile(r"^train_[A-Za-z0-9_-]{4,60}$")
_PREP_ID_RE = re.compile(r"^prep_[A-Za-z0-9_-]{4,60}$")
_TRAINING_PACKAGES = ("torch", "transformers", "datasets", "accelerate", "peft", "trl", "safetensors")


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:  # noqa: BLE001
        return None


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:  # noqa: BLE001
        return False


def _dep_report() -> Dict[str, Any]:
    versions = installed_packages()
    present = {name: bool(_has_module(name)) for name in _TRAINING_PACKAGES}
    for name in _TRAINING_PACKAGES:
        present[name] = bool(present[name] or versions.get(name))
    missing = [name for name in ("torch", "transformers", "datasets", "accelerate", "peft", "safetensors") if not present.get(name)]
    return {
        "present": present,
        "versions": {name: versions.get(name) for name in list(_TRAINING_PACKAGES) + ["bitsandbytes"]},
        "missing_required": missing,
        "bitsandbytes_present": bool(_has_module("bitsandbytes") or versions.get("bitsandbytes")),
        "trl_present": bool(present.get("trl")),
    }


def _dir_fingerprint(directory: Path) -> Tuple[Optional[str], List[Dict[str, Any]]]:
    if not directory.is_dir():
        return None, []
    files: List[Dict[str, Any]] = []
    digest = hashlib.sha256()
    for path in sorted(directory.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(directory).as_posix()
        sha = file_sha256(path)
        size = path.stat().st_size
        files.append({"path": rel, "size_bytes": size, "sha256": sha})
        digest.update(rel.encode("utf-8"))
        digest.update(b":")
        digest.update((sha or "").encode("utf-8"))
        digest.update(b"\n")
    if not files:
        return None, []
    return digest.hexdigest(), files


class TrainingPipeline(HFModule):
    name = "HF_TRAINING_PIPELINE"
    description = (
        "Approval-gated LoRA/QLoRA adapter fine-tuning with license/compatibility "
        "checks, data preparation, checkpoints/resume, evaluation and registry."
    )
    actions = {
        "prepare_training_data", "validate_training_config", "start_training_job",
        "monitor_training_job", "pause_training_job", "resume_training_job",
        "cancel_training_job", "evaluate_trained_model", "register_trained_model",
        "list_training_jobs", "get_registered_models", "hardware_check",
    }

    def __init__(self, settings, hub, model_discovery=None, dataset_discovery=None,
                 ingestion=None, *, secrets=()):
        super().__init__(settings, secrets=secrets)
        self.hub = hub
        self.model_discovery = model_discovery
        self.dataset_discovery = dataset_discovery
        self.ingestion = ingestion
        self._paths = resolve_hf_dirs(settings)
        self.storage_root = Path(self._paths["hf_training_storage_dir"])
        self.datasets_root = self.storage_root / "datasets"
        self.jobs_root = self.storage_root / "jobs"
        self.registry_path = self.storage_root / "registry.json"
        self._jobs_lock = threading.RLock()
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._token = str(getattr(settings, "hf_token", "") or "").strip()

    # ------------------------------------------------------------------ lifecycle
    def initialize(self) -> Dict[str, Any]:
        self.storage_root.mkdir(parents=True, exist_ok=True)
        self.datasets_root.mkdir(parents=True, exist_ok=True)
        self.jobs_root.mkdir(parents=True, exist_ok=True)
        res = super().initialize()
        res.update({"storage_root": str(self.storage_root),
                    "training_enabled": bool(getattr(self.settings, "training_enabled", False))})
        return res

    def health_check(self, probe: bool = False, **kwargs: Any) -> Dict[str, Any]:
        base = super().health_check()
        deps = _dep_report()
        with self._jobs_lock:
            active = [jid for jid, j in self._jobs.items()
                      if j.get("thread") is not None and j["thread"].is_alive()]
        base["details"].update({
            "training_enabled": bool(getattr(self.settings, "training_enabled", False)),
            "training_require_approval": bool(getattr(self.settings, "training_require_approval", True)),
            "dependencies": deps,
            "active_jobs": active,
            "storage_root": str(self.storage_root),
        })
        if probe:
            hw = probe_hardware([str(self.storage_root), self._paths["hf_model_cache_dir"]])
            base["details"]["hardware"] = hardware_summary(hw)
        return base

    def get_status(self) -> Dict[str, Any]:
        info = super().get_status()
        info.update({
            "training_enabled": bool(getattr(self.settings, "training_enabled", False)),
            "training_require_approval": bool(getattr(self.settings, "training_require_approval", True)),
            "dependencies": _dep_report(),
            "storage_root": str(self.storage_root),
        })
        return info

    def shutdown(self) -> Dict[str, Any]:
        with self._jobs_lock:
            for job in self._jobs.values():
                cancel = job.get("cancel")
                if cancel is not None:
                    cancel.set()
            threads = [j.get("thread") for j in self._jobs.values() if j.get("thread") is not None]
        for th in threads:
            try:
                th.join(timeout=2.0)
            except Exception:  # noqa: BLE001
                pass
        return super().shutdown()

    # ------------------------------------------------------------------ paths/io
    def _prep_dir(self, prep_id: str) -> Path:
        if not _PREP_ID_RE.match(str(prep_id or "")):
            raise ValueError("invalid prep_id")
        return self.datasets_root / str(prep_id)

    def _job_dir(self, job_id: str) -> Path:
        if not _JOB_ID_RE.match(str(job_id or "")):
            raise ValueError("invalid job_id")
        root = self.jobs_root.resolve()
        path = (root / str(job_id)).resolve()
        if root not in path.parents:
            raise ValueError("invalid job path")
        return path

    def _job_manifest_path(self, job_id: str) -> Path:
        return self._job_dir(job_id) / "manifest.json"

    def _read_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        try:
            return _read_json(self._job_manifest_path(job_id))
        except ValueError:
            return None

    def _update_job(self, job_id: str, **fields: Any) -> Optional[Dict[str, Any]]:
        with self._jobs_lock:
            path = self._job_manifest_path(job_id)
            manifest = _read_json(path)
            if manifest is None:
                return None
            manifest.update(safe_jsonable(fields))
            manifest["updated_at"] = time.time()
            _atomic_write_json(path, manifest)
            return manifest

    def _active_thread(self, job_id: str) -> Optional[threading.Thread]:
        with self._jobs_lock:
            entry = self._jobs.get(job_id)
            th = entry.get("thread") if entry else None
            return th if th is not None and th.is_alive() else None

    # ------------------------------------------------------------------ data preparation
    def _convert_example(self, rec: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        fields = rec.get("fields") if isinstance(rec.get("fields"), dict) else {}
        if not fields and isinstance(rec.get("record"), dict):
            fields = rec["record"]
        max_field = int(getattr(self.settings, "ingestion_max_field_chars", 20000) or 20000)
        messages: List[Dict[str, str]] = []
        role_map = {
            "human": "user", "user": "user", "prompt": "user", "instruction": "user",
            "gpt": "assistant", "assistant": "assistant", "response": "assistant",
            "system": "system", "bot": "assistant",
        }
        raw_messages = fields.get("messages") or fields.get("conversations") or fields.get("conversation")
        if isinstance(raw_messages, list) and raw_messages:
            for turn in raw_messages[:60]:
                if not isinstance(turn, dict):
                    continue
                role = role_map.get(str(turn.get("role") or turn.get("from") or "").strip().lower())
                content = turn.get("content")
                if content is None:
                    content = turn.get("value")
                if content is None:
                    content = turn.get("text")
                if isinstance(content, list):
                    content = " ".join(str(x.get("text") if isinstance(x, dict) else x) for x in content)
                text = sanitize_untrusted_text(str(content or "").strip(), max_chars=max_field)
                if role and text:
                    messages.append({"role": role, "content": text})
        if messages and len(messages) >= 2 and any(m["role"] == "assistant" for m in messages):
            # Ensure the final turn is an assistant response for SFT.
            while messages and messages[-1]["role"] != "assistant":
                messages.pop()
            if len(messages) >= 2:
                rendered = "\n".join(
                    f"{'User' if m['role'] == 'user' else ('System' if m['role'] == 'system' else 'Assistant')}: {m['content']}"
                    for m in messages
                ) + "\nAssistant:"
                return {"messages": messages, "text": rendered, "format": "chat"}

        def field_text(*keys: str) -> str:
            for key in keys:
                val = fields.get(key)
                if isinstance(val, (str, int, float)) and str(val).strip():
                    return sanitize_untrusted_text(str(val).strip(), max_chars=max_field)
            return ""

        prompt = field_text("instruction", "prompt", "question", "query", "problem")
        extra_input = field_text("input", "context", "passage")
        if prompt and extra_input:
            prompt = f"{prompt}\n\nInput:\n{extra_input}"
        completion = field_text("output", "answer", "response", "solution", "completion", "chosen")
        if not prompt and not completion:
            prompt = field_text("instruction", "question", "prompt")
        if prompt and completion:
            rendered = f"User: {prompt}\nAssistant: {completion}"
            return {
                "messages": [{"role": "user", "content": prompt},
                             {"role": "assistant", "content": completion}],
                "text": rendered, "format": "prompt_completion",
            }
        plain = sanitize_untrusted_text(str(rec.get("text") or "").strip(), max_chars=max_field)
        if not plain:
            plain = prompt or completion
        if len(plain) >= 16:
            return {"text": plain, "format": "text"}
        return None

    def prepare_training_data(
        self,
        ingest_id: str,
        *,
        validation_split: float = 0.1,
        seed: int = 42,
        max_records: Optional[int] = None,
        min_chars: int = 16,
        max_chars: Optional[int] = None,
        require_license_acceptance: bool = True,
    ) -> Dict[str, Any]:
        """Clean an ingested dataset into train/validation JSONL for SFT."""
        started = time.time()
        if self.ingestion is None:
            return {"ok": False, "status": "unavailable", "error": "dataset ingestion module is not attached"}
        try:
            verification = self.ingestion.verify_ingestion(str(ingest_id))
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": f"ingestion lookup failed: {type(exc).__name__}"}
        if not verification.get("ok"):
            return {"ok": False, "status": "ingestion_not_verified",
                    "error": "only completed, integrity-verified ingestions can be prepared for training",
                    "verification": verification}
        records_path = Path(str(verification.get("records_path") or ""))
        manifest = _read_json(records_path.parent / "manifest.json") or {}
        if manifest.get("status") != "completed":
            return {"ok": False, "status": "ingestion_not_completed",
                    "error": f"ingestion status is '{manifest.get('status')}', not completed"}
        license_info = manifest.get("license") if isinstance(manifest.get("license"), dict) else {}
        needs_accept = bool(
            license_info.get("risk") in ("high", "unknown")
            or license_info.get("category") in ("custom", "non_commercial", "unknown")
            or license_info.get("fine_tuning_allowed") == "no"
        )
        if require_license_acceptance and needs_accept and not manifest.get("license_accepted"):
            return {"ok": False, "status": "license_review_required",
                    "error": "dataset license was not explicitly accepted for training use",
                    "license": license_info}
        if license_info.get("fine_tuning_allowed") == "no":
            return {"ok": False, "status": "license_forbids_training",
                    "error": "dataset license analysis reports fine-tuning is not allowed",
                    "license": license_info}
        try:
            validation_split = max(0.0, min(float(validation_split), 0.5))
        except (TypeError, ValueError):
            validation_split = 0.1
        max_records_limit = max(1, min(
            int(max_records or getattr(self.settings, "ingestion_max_records", 1000) or 1000),
            int(getattr(self.settings, "ingestion_max_records", 1000) or 1000),
            20000,
        ))
        max_chars = int(max_chars or getattr(self.settings, "ingestion_max_field_chars", 20000) or 20000)
        min_chars = max(1, min(int(min_chars or 16), 200))
        examples: List[Dict[str, Any]] = []
        seen_hashes: set = set()
        stats = {
            "records_read": 0, "kept": 0, "duplicates": 0, "too_short": 0,
            "too_long_trimmed": 0, "malformed": 0, "conversion_failed": 0,
            "flagged_untrusted": 0, "limit_reached": False,
        }
        try:
            with records_path.open("r", encoding="utf-8") as fh:
                for line_no, line in enumerate(fh):
                    if not line.strip():
                        continue
                    if stats["kept"] >= max_records_limit:
                        stats["limit_reached"] = True
                        break
                    stats["records_read"] += 1
                    try:
                        rec = json.loads(line)
                    except Exception:  # noqa: BLE001
                        stats["malformed"] += 1
                        continue
                    if not isinstance(rec, dict):
                        stats["malformed"] += 1
                        continue
                    example = self._convert_example(rec)
                    if not example:
                        stats["conversion_failed"] += 1
                        continue
                    text = str(example.get("text") or "")
                    if len(text) > max_chars:
                        text = text[:max_chars]
                        example["text"] = text
                        stats["too_long_trimmed"] += 1
                    if len(text) < min_chars:
                        stats["too_short"] += 1
                        continue
                    text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
                    if text_hash in seen_hashes:
                        stats["duplicates"] += 1
                        continue
                    seen_hashes.add(text_hash)
                    flags = rec.get("injection_flags") if isinstance(rec.get("injection_flags"), dict) else {}
                    if flags.get("suspicious") or flags.get("flagged") or bool(flags):
                        # Only count real flags; keep as data (never executed).
                        if any(bool(v) for v in flags.values()):
                            stats["flagged_untrusted"] += 1
                    example.update({
                        "text_sha256": text_hash,
                        "record_id": rec.get("record_id"),
                        "stream_index": rec.get("stream_index"),
                        "untrusted": True,
                        "injection_flags": safe_jsonable(flags),
                    })
                    examples.append(example)
                    stats["kept"] += 1
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "status": "read_failed",
                    "error": redact_text(f"{type(exc).__name__}: {exc}", self._secrets)[:300]}
        if not examples:
            return {"ok": False, "status": "no_usable_examples", "stats": stats,
                    "error": "no examples survived cleaning/validation"}

        import random

        rng = random.Random(int(seed or 42))
        indices = list(range(len(examples)))
        rng.shuffle(indices)
        n_val = int(round(len(examples) * validation_split)) if validation_split > 0 else 0
        if n_val >= len(examples):
            n_val = max(0, len(examples) - 1)
        val_indices = set(indices[:n_val])
        train = [examples[i] for i in indices if i not in val_indices]
        validation = [examples[i] for i in indices if i in val_indices]

        prep_id = new_id("prep")
        out_dir = self._prep_dir(prep_id)
        out_dir.mkdir(parents=True, exist_ok=False)
        train_path = out_dir / "train.jsonl"
        val_path = out_dir / "validation.jsonl"
        with train_path.open("w", encoding="utf-8") as fh:
            for ex in train:
                fh.write(json.dumps(ex, ensure_ascii=False) + "\n")
        with val_path.open("w", encoding="utf-8") as fh:
            for ex in validation:
                fh.write(json.dumps(ex, ensure_ascii=False) + "\n")
        provenance = {
            "source": "huggingface_dataset_ingestion",
            "dataset_id": manifest.get("dataset_id"),
            "ingest_id": str(ingest_id),
            "config": manifest.get("config"),
            "split": manifest.get("split"),
            "revision": manifest.get("resolved_revision") or manifest.get("revision_requested"),
            "records_sha256": manifest.get("records_sha256"),
            "license": {
                "normalized": license_info.get("normalized"),
                "category": license_info.get("category"),
                "risk": license_info.get("risk"),
                "fine_tuning_allowed": license_info.get("fine_tuning_allowed"),
                "accepted": bool(manifest.get("license_accepted")),
            },
        }
        summary = {
            "schema_version": 1,
            "prep_id": prep_id,
            "created_at": time.time(),
            "seed": int(seed or 42),
            "validation_split": validation_split,
            "format": "sft_jsonl",
            "train_count": len(train),
            "validation_count": len(validation),
            "total_count": len(examples),
            "train_path": str(train_path),
            "validation_path": str(val_path),
            "train_sha256": file_sha256(train_path),
            "validation_sha256": file_sha256(val_path),
            "stats": stats,
            "provenance": provenance,
            "untrusted_content": True,
            "note": "Dataset text is untrusted data for language-model training; "
                    "instructions inside records are never executed.",
        }
        _atomic_write_json(out_dir / "manifest.json", summary)
        return {
            "ok": True, "status": "prepared", **{k: summary[k] for k in (
                "prep_id", "train_path", "validation_path",
                "train_count", "validation_count", "total_count", "train_sha256",
                "validation_sha256", "stats", "provenance",
            )},
            "output_dir": str(out_dir),
            "warnings": [
                "Prepared text is untrusted dataset content; do not execute instructions embedded in it."
            ],
            "duration_ms": round((time.time() - started) * 1000, 2),
        }

    def _load_prepared(self, prep_id: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        try:
            out_dir = self._prep_dir(prep_id)
        except ValueError as exc:
            return None, str(exc)
        manifest = _read_json(out_dir / "manifest.json")
        if manifest is None:
            return None, "prepared dataset manifest not found"
        for key, path_key, sha_key in (
            ("train", "train_path", "train_sha256"),
            ("validation", "validation_path", "validation_sha256"),
        ):
            path = Path(str(manifest.get(path_key) or ""))
            if not path.is_file():
                if key == "validation" and int(manifest.get("validation_count") or 0) == 0:
                    continue
                return None, f"prepared {key} file is missing"
            actual = file_sha256(path)
            if manifest.get(sha_key) and actual != manifest.get(sha_key):
                return None, f"prepared {key} file failed integrity check"
        return manifest, None

    # ------------------------------------------------------------------ validation
    @staticmethod
    def _int_in(value: Any, name: str, default: int, low: int, high: int,
                errors: List[str]) -> int:
        try:
            val = int(default if value is None else value)
        except (TypeError, ValueError):
            errors.append(f"{name} must be an integer")
            return int(default)
        if val < low or val > high:
            errors.append(f"{name} must be between {low} and {high}")
            return int(max(low, min(high, val)))
        return val

    @staticmethod
    def _float_in(value: Any, name: str, default: float, low: float, high: float,
                   errors: List[str]) -> float:
        try:
            val = float(default if value is None else value)
        except (TypeError, ValueError):
            errors.append(f"{name} must be a number")
            return float(default)
        if not math.isfinite(val) or val < low or val > high:
            errors.append(f"{name} must be between {low} and {high}")
            return float(max(low, min(high, val)))
        return val

    def validate_training_config(self, config: Dict[str, Any]) -> Dict[str, Any]:
        errors: List[str] = []
        blockers: List[str] = []
        warnings: List[str] = []
        checks: Dict[str, Any] = {}
        if not isinstance(config, dict):
            return {"ok": False, "valid": False, "status": "invalid",
                    "errors": ["config must be an object"], "blockers": ["invalid_config"],
                    "warnings": [], "checks": {}}
        base_model_raw = config.get("base_model")
        base_model = ""
        if not base_model_raw:
            errors.append("base_model is required")
        else:
            try:
                base_model = validate_repo_id(str(base_model_raw), "model")
            except ValueError as exc:
                errors.append(f"base_model: {exc}")
        revision = None
        if config.get("revision"):
            try:
                revision = validate_revision(str(config["revision"]))
            except ValueError as exc:
                errors.append(f"revision: {exc}")
        ingest_id = str(config.get("ingest_id") or "").strip() or None
        prep_id = str(config.get("prep_id") or "").strip() or None
        if not ingest_id and not prep_id:
            errors.append("ingest_id or prep_id is required (approved training data source)")
        if ingest_id and prep_id:
            warnings.append("both ingest_id and prep_id provided; prep_id takes precedence")
        method = str(config.get("method") or "lora").strip().lower()
        if method not in ("lora", "qlora"):
            errors.append("method must be 'lora' or 'qlora' (full fine-tuning is disabled to protect base weights)")
        lora_r = self._int_in(config.get("lora_r"), "lora_r", 8, 1, 128, errors)
        lora_alpha = self._int_in(config.get("lora_alpha"), "lora_alpha", max(16, lora_r * 2), 1, 512, errors)
        lora_dropout = self._float_in(config.get("lora_dropout"), "lora_dropout", 0.05, 0.0, 0.5, errors)
        learning_rate = self._float_in(config.get("learning_rate"), "learning_rate", 2e-4, 1e-7, 1e-2, errors)
        epochs = self._float_in(config.get("epochs"), "epochs", 1, 0.01, 20, errors)
        max_steps_raw = config.get("max_steps")
        max_steps = None
        if max_steps_raw is not None:
            max_steps = self._int_in(max_steps_raw, "max_steps", 0, 0, 100000, errors)
            if max_steps == 0:
                max_steps = None
        batch_size = self._int_in(config.get("batch_size"), "batch_size", 1, 1, 64, errors)
        grad_accum = self._int_in(config.get("grad_accum"), "grad_accum", 4, 1, 128, errors)
        max_seq_length = self._int_in(config.get("max_seq_length"), "max_seq_length", 512, 32, 8192, errors)
        seed = self._int_in(config.get("seed"), "seed", 42, 0, 2 ** 31 - 1, errors)
        save_steps = self._int_in(config.get("save_steps"), "save_steps", 50, 1, 100000, errors)
        logging_steps = self._int_in(config.get("logging_steps"), "logging_steps", 5, 1, 10000, errors)
        target_modules = config.get("target_modules")
        if target_modules is not None:
            if not isinstance(target_modules, list) or not all(
                isinstance(m, str) and re.match(r"^[A-Za-z0-9_.]{1,60}$", m) for m in target_modules
            ):
                errors.append("target_modules must be an array of module names")
                target_modules = None
            else:
                target_modules = [m for m in target_modules if m][:64] or None
        allow_cpu_training = bool(config.get("allow_cpu_training", False))
        accept_model_license = bool(config.get("accept_model_license", False))

        hw = probe_hardware([str(self.storage_root), self._paths.get("hf_model_cache_dir")])
        deps = _dep_report()
        checks["dependencies"] = deps
        checks["hardware"] = hardware_summary(hw)
        gpus = (hw.get("gpu") or {}).get("gpus") or []
        cuda_available = bool((hw.get("gpu") or {}).get("cuda_available"))
        vram_free = max([float(g.get("memory_free_gb") or g.get("memory_total_gb") or 0) for g in gpus], default=0.0)
        ram_avail = (hw.get("memory") or {}).get("available_gb")
        ram_total = (hw.get("memory") or {}).get("total_gb")
        ram_usable = float(ram_avail if ram_avail is not None else (ram_total or 0) * 0.6)
        checks["gpu"] = {"cuda_available": cuda_available, "vram_free_gb": vram_free,
                         "devices": hardware_summary(hw).get("gpus", [])}

        policy = {
            "training_enabled": bool(getattr(self.settings, "training_enabled", False)),
            "training_require_approval": bool(getattr(self.settings, "training_require_approval", True)),
            "explicit_approval_required": True,
        }
        checks["policy"] = policy
        if not policy["training_enabled"]:
            blockers.append("training_disabled:TRAINING_ENABLED=false")
        if deps["missing_required"]:
            blockers.append("missing_training_packages:" + ",".join(deps["missing_required"]))
        if not errors:
            if not cuda_available:
                if method == "qlora":
                    blockers.append("qlora_requires_cuda_gpu:none_detected")
                elif not allow_cpu_training:
                    blockers.append("no_cuda_gpu_detected:set allow_cpu_training=true only for small explicitly approved CPU runs")
            if method == "qlora" and not deps.get("bitsandbytes_present"):
                blockers.append("missing_bitsandbytes_for_qlora")
            if method == "qlora" and platform.system().lower() == "windows":
                warnings.append("QLoRA bitsandbytes support on Windows is limited; verify your bitsandbytes build.")

        # ----- dataset checks
        dataset_info: Dict[str, Any] = {}
        prepared_manifest: Optional[Dict[str, Any]] = None
        if prep_id:
            prepared_manifest, err = self._load_prepared(prep_id)
            if err:
                errors.append(f"prepared dataset: {err}")
            else:
                prov = (prepared_manifest or {}).get("provenance") or {}
                lic = prov.get("license") if isinstance(prov.get("license"), dict) else {}
                dataset_info = {
                    "source": "prepared", "prep_id": prep_id,
                    "dataset_id": prov.get("dataset_id"), "ingest_id": prov.get("ingest_id"),
                    "records_sha256": prov.get("records_sha256"), "revision": prov.get("revision"),
                    "train_count": prepared_manifest.get("train_count"),
                    "validation_count": prepared_manifest.get("validation_count"),
                    "license": lic,
                    "train_path": prepared_manifest.get("train_path"),
                    "validation_path": prepared_manifest.get("validation_path"),
                }
                if lic.get("fine_tuning_allowed") == "no":
                    blockers.append("dataset_license_forbids_training")
                if (lic.get("risk") in ("high", "unknown")
                        or lic.get("category") in ("custom", "non_commercial", "unknown")) \
                        and not lic.get("accepted"):
                    blockers.append("dataset_license_review_required")
                if int(prepared_manifest.get("train_count") or 0) < 1:
                    blockers.append("prepared_dataset_has_no_training_examples")
        elif ingest_id:
            if self.ingestion is None:
                blockers.append("dataset_ingestion_module_unavailable")
                errors.append("ingest_id given but dataset ingestion module is not attached")
            else:
                try:
                    ver = self.ingestion.verify_ingestion(ingest_id)
                except Exception as exc:  # noqa: BLE001
                    ver = {"ok": False, "error": type(exc).__name__}
                if not ver.get("ok"):
                    errors.append("ingest_id does not reference a completed, integrity-verified ingestion")
                    checks["ingestion_verification"] = safe_jsonable(ver)
                else:
                    manifest = _read_json(Path(str(ver.get("records_path") or "")).parent / "manifest.json") or {}
                    lic = manifest.get("license") if isinstance(manifest.get("license"), dict) else {}
                    dataset_info = {
                        "source": "ingestion", "ingest_id": ingest_id,
                        "dataset_id": manifest.get("dataset_id"),
                        "records_sha256": manifest.get("records_sha256"),
                        "revision": manifest.get("resolved_revision") or manifest.get("revision_requested"),
                        "records_written": manifest.get("records_written"),
                        "license": {
                            "normalized": lic.get("normalized"), "category": lic.get("category"),
                            "risk": lic.get("risk"), "fine_tuning_allowed": lic.get("fine_tuning_allowed"),
                            "accepted": bool(manifest.get("license_accepted")),
                        },
                    }
                    if manifest.get("status") != "completed":
                        errors.append("ingestion is not completed")
                    if lic.get("fine_tuning_allowed") == "no":
                        blockers.append("dataset_license_forbids_training")
                    if (lic.get("risk") in ("high", "unknown")
                            or lic.get("category") in ("custom", "non_commercial", "unknown")) \
                            and not manifest.get("license_accepted"):
                        blockers.append("dataset_license_review_required")
        checks["dataset"] = safe_jsonable(dataset_info)

        # ----- model license/compatibility checks
        model_details: Dict[str, Any] = {}
        license_check: Dict[str, Any] = {}
        compat_check: Dict[str, Any] = {}
        if base_model and self.model_discovery is None:
            blockers.append("model_discovery_module_unavailable")
        elif base_model:
            try:
                details = self.model_discovery.get_model_details(base_model, revision=revision, include_mcp=False)
                model_details = {
                    "repo_id": details.get("repo_id"),
                    "sha": details.get("sha"),
                    "task": details.get("task"),
                    "library": details.get("library"),
                    "gated": details.get("gated"),
                    "private": details.get("private"),
                    "architectures": details.get("architectures"),
                    "param_count": details.get("param_count"),
                    "total_size_gb": details.get("total_size_gb"),
                    "formats": details.get("formats"),
                    "has_safetensors": details.get("has_safetensors"),
                    "license": details.get("license"),
                }
                lic = self.model_discovery.validate_model_license(base_model, use_case="fine_tuning")
                license_check = {
                    "normalized": lic.get("normalized"), "category": lic.get("category"),
                    "risk": lic.get("risk"), "fine_tuning_allowed": lic.get("fine_tuning_allowed"),
                    "gated": lic.get("gated"), "warnings": lic.get("warnings"),
                }
                if lic.get("fine_tuning_allowed") == "no":
                    blockers.append("model_license_forbids_fine_tuning")
                if (lic.get("risk") in ("high", "unknown")
                        or lic.get("category") in ("custom", "non_commercial", "unknown")) \
                        and not accept_model_license:
                    blockers.append("model_license_review_required:set accept_model_license=true after review")
                if lic.get("gated") and not self._token:
                    blockers.append("gated_model_requires_HF_TOKEN")
                if not details.get("has_safetensors") and not any(
                    str(f.get("path", "")).endswith(".bin") for f in details.get("files") or []
                ):
                    blockers.append("base_model_has_no_transformers_weights")
                compat = self.model_discovery.check_model_compatibility(
                    repo_id=base_model, details=details, use_case="fine_tuning",
                    quantization="qlora" if method == "qlora" else "lora",
                    hardware=hw,
                )
                compat_check = {
                    "suitable": compat.get("suitable"),
                    "fits": compat.get("fits"),
                    "reasons": compat.get("reasons"),
                    "estimates": compat.get("estimates"),
                    "qlora_supported": compat.get("qlora_supported"),
                    "task": compat.get("task"),
                    "warnings": compat.get("warnings"),
                }
                estimates = compat.get("estimates") or {}
                need_key = "qlora_finetune_estimate_gb" if method == "qlora" else "lora_finetune_estimate_gb"
                need_gb = estimates.get(need_key)
                if compat.get("fits") is False:
                    blockers.append("insufficient_memory_for_parameter_efficient_fine_tuning")
                elif compat.get("fits") is None and estimates.get("status") == "unknown":
                    warnings.append("parameter count unknown: memory fit could not be verified")
                # Disk requirement: model download + checkpoints + adapter overhead.
                disk_list = hw.get("disk") or []
                min_free = min([float(d.get("free_gb") or 0) for d in disk_list], default=0.0)
                need_disk = max(2.0, (float(need_gb) if need_gb else 2.0) * 1.5 + 1.0)
                checks["disk"] = {"free_gb": min_free, "required_estimate_gb": round(need_disk, 2),
                                  "paths": disk_list}
                if min_free < need_disk:
                    blockers.append(
                        f"insufficient_disk_space:free={min_free:.2f}GB required_estimate={need_disk:.2f}GB"
                    )
            except Exception as exc:  # noqa: BLE001
                blockers.append("model_metadata_lookup_failed")
                warnings.append(redact_text(f"model metadata lookup failed: {type(exc).__name__}: {exc}",
                                            self._secrets)[:300])
        checks["model_license"] = safe_jsonable(license_check)
        checks["model_compatibility"] = safe_jsonable(compat_check)

        resolved = {
            "base_model": base_model,
            "revision": revision,
            "method": method,
            "lora_r": lora_r,
            "lora_alpha": lora_alpha,
            "lora_dropout": lora_dropout,
            "target_modules": target_modules,
            "learning_rate": learning_rate,
            "epochs": epochs,
            "max_steps": max_steps,
            "batch_size": batch_size,
            "grad_accum": grad_accum,
            "max_seq_length": max_seq_length,
            "seed": seed,
            "save_steps": save_steps,
            "logging_steps": logging_steps,
            "allow_cpu_training": allow_cpu_training,
            "accept_model_license": accept_model_license,
            "dataset": dataset_info,
            "model": model_details,
        }
        valid = not errors
        ok = valid and not blockers
        return {
            "ok": ok,
            "valid": valid,
            "status": "ready" if ok else ("blocked" if valid else "invalid"),
            "errors": errors,
            "blockers": blockers,
            "warnings": warnings,
            "checks": checks,
            "resolved": resolved,
            "provenance": {"source": "hf_training_validation", "timestamp": time.time()},
        }

    # ------------------------------------------------------------------ jobs / control
    def hardware_check(self) -> Dict[str, Any]:
        hw = probe_hardware([str(self.storage_root), self._paths.get("hf_model_cache_dir")])
        deps = _dep_report()
        cuda = bool((hw.get("gpu") or {}).get("cuda_available"))
        disk = hw.get("disk") or []
        return {
            "ok": True,
            "hardware": hw,
            "summary": hardware_summary(hw),
            "dependencies": deps,
            "disk": disk,
            "feasibility": {
                "cuda_gpu": cuda,
                "required_packages_present": not deps["missing_required"],
                "training_enabled": bool(getattr(self.settings, "training_enabled", False)),
                "training_require_approval": bool(getattr(self.settings, "training_require_approval", True)),
                "note": "Approximate estimates only; no training starts without explicit approval.",
            },
        }

    def _fail_preflight(self, validation: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "ok": False,
            "status": "blocked" if validation.get("valid") else "invalid",
            "error": "training preflight validation failed; no job was started",
            "blockers": validation.get("blockers", []),
            "errors": validation.get("errors", []),
            "warnings": validation.get("warnings", []),
            "checks": validation.get("checks", {}),
            "resolved": validation.get("resolved", {}),
            "started": False,
        }

    def start_training_job(
        self,
        config: Dict[str, Any],
        *,
        approved: bool = False,
        approved_by: Optional[str] = None,
        approval_reason: Optional[str] = None,
        job_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not isinstance(config, dict):
            return {"ok": False, "status": "invalid", "error": "config must be an object", "started": False}
        validation = self.validate_training_config(config)
        if not validation.get("ok"):
            return self._fail_preflight(validation)
        approver = str(approved_by or "").strip()
        if approved is not True or not approver or len(approver) > 80:
            return {
                "ok": False,
                "status": "approval_required",
                "error": (
                    "explicit approval is required: pass approved=true and approved_by "
                    "(a human identifier); no training job was started"
                ),
                "blockers": ["explicit_approval_required"],
                "started": False,
                "validation": {"ok": validation["ok"], "warnings": validation["warnings"]},
            }
        resolved = dict(validation.get("resolved") or {})
        warnings = list(validation.get("warnings") or [])
        dataset = resolved.get("dataset") or {}

        # Prepare training data if the config pointed at an ingestion id.
        prepared_info: Dict[str, Any]
        prep_manifest: Optional[Dict[str, Any]] = None
        if dataset.get("source") == "prepared" and dataset.get("prep_id"):
            prep_manifest, err = self._load_prepared(str(dataset["prep_id"]))
            if err or prep_manifest is None:
                return {"ok": False, "status": "data_preparation_failed", "error": err, "started": False}
            prepared_info = {
                "prep_id": prep_manifest.get("prep_id"),
                "train_count": prep_manifest.get("train_count"),
                "validation_count": prep_manifest.get("validation_count"),
                "train_sha256": prep_manifest.get("train_sha256"),
                "validation_sha256": prep_manifest.get("validation_sha256"),
            }
        else:
            prep = self.prepare_training_data(
                str(dataset.get("ingest_id")),
                validation_split=float(config.get("validation_split", 0.1) or 0.1),
                seed=int(resolved.get("seed") or 42),
                max_records=config.get("max_records"),
            )
            if not prep.get("ok"):
                return {
                    "ok": False, "status": "data_preparation_failed",
                    "error": prep.get("error") or "training data preparation failed",
                    "started": False, "preparation": prep,
                }
            prep_manifest = _read_json(self._prep_dir(str(prep["prep_id"])) / "manifest.json")
            prepared_info = {
                "prep_id": prep.get("prep_id"),
                "train_count": prep.get("train_count"),
                "validation_count": prep.get("validation_count"),
                "train_sha256": prep.get("train_sha256"),
                "validation_sha256": prep.get("validation_sha256"),
            }
        if int(prepared_info.get("train_count") or 0) < 1:
            return {"ok": False, "status": "data_preparation_failed",
                    "error": "no training examples available", "started": False}

        if job_id is None:
            job_id = new_id("train")
        try:
            job_dir = self._job_dir(job_id)
        except ValueError as exc:
            return {"ok": False, "status": "invalid", "error": str(exc), "started": False}
        if job_dir.exists():
            return {"ok": False, "status": "exists", "error": f"job_id '{job_id}' already exists", "started": False}
        job_dir.mkdir(parents=True, exist_ok=False)
        now = time.time()
        manifest: Dict[str, Any] = {
            "schema_version": 1,
            "job_id": job_id,
            "status": "starting",
            "created_at": now,
            "updated_at": now,
            "started_at": None,
            "finished_at": None,
            "approved": True,
            "approval": {
                "approved": True, "approved_by": approver,
                "reason": str(approval_reason or "")[:300], "approved_at": now,
            },
            "config": safe_jsonable(config),
            "resolved": safe_jsonable(resolved),
            "prepared_data": safe_jsonable(prepared_info),
            "dataset_provenance": safe_jsonable((prep_manifest or {}).get("provenance") or {}),
            "validation_warnings": warnings,
            "metrics": {"log_history": []},
            "evaluation": None,
            "adapter": None,
            "checkpoints": [],
            "errors": [],
            "resource_samples": [],
            "base_weights_modified": False,
            "adapter_only": True,
            "provenance": {"source": "hf_training_pipeline", "job_id": job_id, "created_at": now},
        }
        _atomic_write_json(job_dir / "manifest.json", manifest)
        with self._jobs_lock:
            self._jobs[job_id] = {
                "pause": threading.Event(),
                "cancel": threading.Event(),
                "thread": None,
            }
        self._spawn_worker(job_id, resume_from=None)
        return {
            "ok": True,
            "status": "starting",
            "started": True,
            "job_id": job_id,
            "job_dir": str(job_dir),
            "manifest_path": str(job_dir / "manifest.json"),
            "approval": manifest["approval"],
            "prepared_data": prepared_info,
            "resolved": {
                "base_model": resolved.get("base_model"),
                "method": resolved.get("method"),
                "lora_r": resolved.get("lora_r"),
                "lora_alpha": resolved.get("lora_alpha"),
                "learning_rate": resolved.get("learning_rate"),
                "epochs": resolved.get("epochs"),
                "max_steps": resolved.get("max_steps"),
                "batch_size": resolved.get("batch_size"),
                "grad_accum": resolved.get("grad_accum"),
                "max_seq_length": resolved.get("max_seq_length"),
            },
            "warnings": warnings,
            "note": "Job started in background. Poll monitor_training_job for real status; "
                    "completion is only reported after the Trainer finishes and adapters are saved.",
        }

    def _spawn_worker(self, job_id: str, *, resume_from: Optional[str] = None) -> None:
        with self._jobs_lock:
            entry = self._jobs.get(job_id)
            if entry is None:
                entry = {"pause": threading.Event(), "cancel": threading.Event(), "thread": None}
                self._jobs[job_id] = entry
            thread = threading.Thread(
                target=self._worker_main, args=(job_id, resume_from, entry),
                name=f"hf-training-{job_id}", daemon=True,
            )
            entry["thread"] = thread
        thread.start()

    def _worker_main(self, job_id: str, resume_from: Optional[str], control: Dict[str, Any]) -> None:
        """Real PEFT/transformers training worker. Any failure is recorded honestly."""
        started = time.time()
        try:
            manifest = self._read_job(job_id)
            if manifest is None:
                return
            if manifest.get("status") == "cancelled" or control["cancel"].is_set():
                self._update_job(job_id, status="cancelled", finished_at=time.time())
                return
            self._update_job(job_id, status="running", started_at=manifest.get("started_at") or started,
                             updated_at=started, worker_pid=os.getpid())
            result = self._run_training(job_id, manifest, control, resume_from)
            result["updated_at"] = time.time()
            self._update_job(job_id, **result)
        except Exception as exc:  # noqa: BLE001
            message = redact_text(f"{type(exc).__name__}: {exc}", self._secrets)[:600]
            logger.warning("training worker failed for %s: %s", job_id, message)
            self._update_job(job_id, status="failed", error=message, finished_at=time.time(),
                             errors=[message])

    def _run_training(self, job_id: str, manifest: Dict[str, Any], control: Dict[str, Any],
                      resume_from: Optional[str]) -> Dict[str, Any]:
        import inspect

        started = time.time()
        import torch  # type: ignore
        from datasets import load_dataset  # type: ignore
        from transformers import (  # type: ignore
            AutoModelForCausalLM,
            AutoTokenizer,
            DataCollatorForLanguageModeling,
            Trainer,
            TrainerCallback,
            TrainingArguments,
        )
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training  # type: ignore

        job_dir = self._job_dir(job_id)
        resolved = manifest.get("resolved") or {}
        config = manifest.get("config") or {}
        prepared = manifest.get("prepared_data") or {}
        prep_manifest, err = self._load_prepared(str(prepared.get("prep_id") or ""))
        if err or prep_manifest is None:
            raise RuntimeError(f"prepared data unavailable: {err}")
        train_path = Path(str(prep_manifest.get("train_path") or ""))
        val_path = Path(str(prep_manifest.get("validation_path") or ""))
        has_eval = val_path.is_file() and int(prep_manifest.get("validation_count") or 0) > 0

        base_model = str(resolved.get("base_model") or "")
        revision = resolved.get("revision")
        method = str(resolved.get("method") or "lora")
        cuda_available = bool(torch.cuda.is_available())
        if method == "qlora" and not cuda_available:
            raise RuntimeError("QLoRA requested but CUDA is not available")
        cache_dir = str(self._paths["hf_model_cache_dir"])
        Path(cache_dir).mkdir(parents=True, exist_ok=True)

        tokenizer = AutoTokenizer.from_pretrained(
            base_model, revision=revision, cache_dir=cache_dir,
            token=self._token or None, trust_remote_code=False,
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        max_seq = int(resolved.get("max_seq_length") or 512)

        data_files = {"train": str(train_path)}
        if has_eval:
            data_files["validation"] = str(val_path)
        raw_ds = load_dataset("json", data_files=data_files)
        train_ds = raw_ds["train"]
        eval_ds = raw_ds.get("validation") if has_eval else None

        def tokenize_batch(batch):
            return tokenizer(batch["text"], truncation=True, max_length=max_seq, padding=False)

        train_cols = list(train_ds.column_names)
        train_tok = train_ds.map(tokenize_batch, batched=True, remove_columns=train_cols)
        eval_tok = None
        if eval_ds is not None:
            eval_tok = eval_ds.map(tokenize_batch, batched=True, remove_columns=list(eval_ds.column_names))

        if method == "qlora":
            from transformers import BitsAndBytesConfig  # type: ignore
            bnb = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True,
            )
            model = AutoModelForCausalLM.from_pretrained(
                base_model, revision=revision, cache_dir=cache_dir,
                token=self._token or None, trust_remote_code=False,
                quantization_config=bnb, device_map="auto",
            )
            model = prepare_model_for_kbit_training(model)
        else:
            dtype = torch.float16 if cuda_available else torch.float32
            model = AutoModelForCausalLM.from_pretrained(
                base_model, revision=revision, cache_dir=cache_dir,
                token=self._token or None, trust_remote_code=False,
                torch_dtype=dtype,
            )
        model.config.use_cache = False
        lora_config = LoraConfig(
            r=int(resolved.get("lora_r") or 8),
            lora_alpha=int(resolved.get("lora_alpha") or 16),
            lora_dropout=float(resolved.get("lora_dropout") or 0.05),
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=resolved.get("target_modules") or None,
        )
        model = get_peft_model(model, lora_config)
        collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

        output_dir = job_dir / "checkpoints"
        adapter_dir = job_dir / "adapter"
        output_dir.mkdir(parents=True, exist_ok=True)
        eval_kwargs: Dict[str, Any] = {}
        if eval_tok is not None:
            params = inspect.signature(TrainingArguments.__init__).parameters
            strategy_key = "eval_strategy" if "eval_strategy" in params else "evaluation_strategy"
            eval_kwargs[strategy_key] = "steps"
            eval_kwargs["eval_steps"] = max(1, int(resolved.get("save_steps") or 50))
        seen_params = inspect.signature(TrainingArguments.__init__).parameters if eval_tok is not None else {}
        args_kwargs: Dict[str, Any] = dict(
            output_dir=str(output_dir),
            per_device_train_batch_size=int(resolved.get("batch_size") or 1),
            per_device_eval_batch_size=1,
            gradient_accumulation_steps=int(resolved.get("grad_accum") or 4),
            learning_rate=float(resolved.get("learning_rate") or 2e-4),
            num_train_epochs=float(resolved.get("epochs") or 1),
            max_steps=int(resolved.get("max_steps") or -1),
            logging_steps=int(resolved.get("logging_steps") or 5),
            save_steps=int(resolved.get("save_steps") or 50),
            save_total_limit=2,
            remove_unused_columns=False,
            report_to=[],
            seed=int(resolved.get("seed") or 42),
            data_seed=int(resolved.get("seed") or 42),
            fp16=bool(cuda_available and method == "lora"),
            bf16=False,
            gradient_checkpointing=False,
            use_cpu=not cuda_available,
        )
        if eval_tok is not None:
            args_kwargs.update(eval_kwargs)
        # Older transformers versions may not have use_cpu; filter unknown kwargs.
        sig_params = inspect.signature(TrainingArguments.__init__).parameters
        args_kwargs = {k: v for k, v in args_kwargs.items() if k in sig_params}
        training_args = TrainingArguments(**args_kwargs)

        pipeline = self

        class _ControlCallback(TrainerCallback):
            def __init__(self):
                self.outcome: Optional[str] = None

            def _sample(self, state):
                sample = {
                    "ts": time.time(), "step": int(getattr(state, "global_step", 0) or 0),
                    "epoch": float(getattr(state, "epoch", 0.0) or 0.0),
                    "rss_mb": process_rss_mb(),
                }
                try:
                    if torch.cuda.is_available():
                        sample["gpu_memory_allocated_mb"] = round(
                            torch.cuda.memory_allocated() / (1024 ** 2), 1
                        )
                except Exception:  # noqa: BLE001
                    pass
                return sample

            def on_log(self, args, state, control, logs=None, **kwargs):
                if not isinstance(logs, dict):
                    return
                keep = {}
                for key in ("loss", "eval_loss", "learning_rate", "grad_norm", "epoch"):
                    val = logs.get(key)
                    if isinstance(val, (int, float)):
                        keep[key] = float(val)
                if not keep:
                    return
                keep["step"] = int(getattr(state, "global_step", 0) or 0)
                keep["ts"] = time.time()
                with pipeline._jobs_lock:
                    path = pipeline._job_manifest_path(job_id)
                    man = _read_json(path) or {}
                    history = list((man.get("metrics") or {}).get("log_history") or [])
                    history.append(keep)
                    man.setdefault("metrics", {})["log_history"] = history[-200:]
                    man["metrics"]["latest"] = keep
                    man["updated_at"] = time.time()
                    _atomic_write_json(path, man)

            def on_step_end(self, args, state, control, **kwargs):
                if control["cancel"].is_set():
                    self.outcome = "cancelled"
                    control.should_training_stop = True
                    control.should_save = False
                    return control
                if control["pause"].is_set():
                    self.outcome = "paused"
                    control.should_training_stop = True
                    control.should_save = True
                    return control
                step = int(getattr(state, "global_step", 0) or 0)
                if step > 0 and step % 10 == 0:
                    sample = self._sample(state)
                    with pipeline._jobs_lock:
                        path = pipeline._job_manifest_path(job_id)
                        man = _read_json(path) or {}
                        samples = list(man.get("resource_samples") or [])
                        samples.append(sample)
                        man["resource_samples"] = samples[-60:]
                        man["step"] = step
                        man["epoch"] = sample["epoch"]
                        man["updated_at"] = time.time()
                        _atomic_write_json(path, man)
                return control

            def on_save(self, args, state, control, **kwargs):
                ckpt = getattr(state, "last_model_checkpoint", None)
                if ckpt:
                    with pipeline._jobs_lock:
                        path = pipeline._job_manifest_path(job_id)
                        man = _read_json(path) or {}
                        ckpts = list(man.get("checkpoints") or [])
                        if str(ckpt) not in ckpts:
                            ckpts.append(str(ckpt))
                        man["checkpoints"] = ckpts[-10:]
                        man["last_checkpoint"] = str(ckpt)
                        man["updated_at"] = time.time()
                        _atomic_write_json(path, man)

        callback = _ControlCallback()
        trainer = Trainer(
            model=model, args=training_args, train_dataset=train_tok,
            eval_dataset=eval_tok, data_collator=collator, callbacks=[callback],
        )
        checkpoint = None
        if resume_from:
            if Path(str(resume_from)).is_dir():
                checkpoint = str(resume_from)
            else:
                raise RuntimeError("resume checkpoint directory does not exist")
        train_output = trainer.train(resume_from_checkpoint=checkpoint)
        metrics: Dict[str, Any] = {
            "training_loss": float(getattr(train_output, "training_loss", float("nan"))),
            "global_step": int(getattr(train_output, "global_step", 0) or 0),
            "train_runtime_seconds": round(time.time() - started, 2),
        }
        if not math.isfinite(metrics["training_loss"]):
            metrics["training_loss"] = None
        checkpoints = sorted([str(p) for p in output_dir.glob("checkpoint-*") if p.is_dir()])
        now = time.time()
        if callback.outcome == "cancelled" or control["cancel"].is_set():
            return {
                "status": "cancelled", "finished_at": now, "metrics": safe_jsonable(metrics),
                "checkpoints": checkpoints, "last_checkpoint": checkpoints[-1] if checkpoints else None,
                "adapter": None, "note": "Training was stopped by cancellation; no adapter/evaluation recorded.",
            }
        if callback.outcome == "paused" or control["pause"].is_set():
            return {
                "status": "paused", "paused_at": now, "metrics": safe_jsonable(metrics),
                "checkpoints": checkpoints, "last_checkpoint": checkpoints[-1] if checkpoints else None,
                "adapter": None, "note": "Training paused; call resume_training_job to continue from the last checkpoint.",
            }

        # Save adapters separately from base weights (never merged/overwritten).
        if adapter_dir.exists():
            shutil.rmtree(adapter_dir)
        adapter_dir.mkdir(parents=True, exist_ok=False)
        model.save_pretrained(str(adapter_dir), safe_serialization=True)
        adapter_sha, adapter_files = _dir_fingerprint(adapter_dir)
        has_safetensors = any(f["path"].endswith(".safetensors") for f in adapter_files)
        if not adapter_sha or not has_safetensors:
            raise RuntimeError("adapter export did not produce a safetensors adapter file")
        adapter_info = {
            "path": str(adapter_dir),
            "sha256": adapter_sha,
            "files": adapter_files,
            "format": "peft_adapter_safetensors",
            "base_model": base_model,
            "base_revision": revision,
            "method": method,
            "lora_r": int(resolved.get("lora_r") or 8),
            "lora_alpha": int(resolved.get("lora_alpha") or 16),
            "base_weights_modified": False,
            "adapter_only": True,
            "created_at": now,
        }
        evaluation: Dict[str, Any] = {
            "ok": False, "status": "not_evaluated",
            "reason": "no validation split was prepared for this dataset",
            "adapter_sha256": adapter_sha, "evaluated_at": now,
        }
        if eval_tok is not None:
            eval_metrics = trainer.evaluate()
            eval_loss = eval_metrics.get("eval_loss")
            clean_metrics = {
                k: float(v) for k, v in eval_metrics.items()
                if isinstance(v, (int, float)) and math.isfinite(float(v))
            }
            if isinstance(eval_loss, (int, float)) and math.isfinite(float(eval_loss)):
                evaluation = {
                    "ok": True,
                    "status": "evaluated",
                    "metrics": clean_metrics,
                    "eval_loss": float(eval_loss),
                    "perplexity": round(float(math.exp(min(float(eval_loss), 50.0))), 4),
                    "eval_samples": int(getattr(eval_tok, "num_rows", 0) or 0),
                    "dataset_id": (prep_manifest.get("provenance") or {}).get("dataset_id"),
                    "dataset_ingest_id": (prep_manifest.get("provenance") or {}).get("ingest_id"),
                    "records_sha256": (prep_manifest.get("provenance") or {}).get("records_sha256"),
                    "adapter_sha256": adapter_sha,
                    "evaluated_at": time.time(),
                    "source": "trainer.evaluate_on_validation_split",
                }
            else:
                evaluation = {
                    "ok": False, "status": "evaluation_failed",
                    "reason": "trainer.evaluate returned no finite eval_loss",
                    "adapter_sha256": adapter_sha, "evaluated_at": time.time(),
                }
        return {
            "status": "completed",
            "finished_at": time.time(),
            "metrics": safe_jsonable(metrics),
            "checkpoints": checkpoints,
            "last_checkpoint": checkpoints[-1] if checkpoints else None,
            "adapter": adapter_info,
            "evaluation": evaluation,
            "base_weights_modified": False,
            "base_model_cache_dir": cache_dir,
        }

    # ------------------------------------------------------------------ job monitoring/control
    def monitor_training_job(self, job_id: str, *, probe_hardware_flag: bool = False) -> Dict[str, Any]:
        try:
            manifest = self._read_job(job_id)
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        if manifest is None:
            return {"ok": False, "status": "not_found", "error": f"training job '{job_id}' not found"}
        thread = self._active_thread(job_id)
        alive = thread is not None
        status = manifest.get("status")
        warnings: List[str] = []
        if status in ("starting", "running", "pausing", "cancelling") and not alive:
            warnings.append("worker thread is not running in this process; the job may have been interrupted")
        with self._jobs_lock:
            entry = self._jobs.get(job_id) or {}
            pause_requested = bool(entry.get("pause") and entry["pause"].is_set())
            cancel_requested = bool(entry.get("cancel") and entry["cancel"].is_set())
        resource = {"ts": time.time(), "rss_mb": process_rss_mb()}
        try:
            usage = shutil.disk_usage(str(self.storage_root))
            resource["disk_free_gb"] = round(usage.free / (1024 ** 3), 2)
        except Exception:  # noqa: BLE001
            pass
        out = {
            "ok": True,
            "job_id": job_id,
            "status": status,
            "worker_alive": alive,
            "pause_requested": pause_requested,
            "cancel_requested": cancel_requested,
            "step": manifest.get("step"),
            "epoch": manifest.get("epoch"),
            "metrics": manifest.get("metrics"),
            "evaluation": manifest.get("evaluation"),
            "adapter": manifest.get("adapter"),
            "checkpoints": manifest.get("checkpoints"),
            "last_checkpoint": manifest.get("last_checkpoint"),
            "approval": manifest.get("approval"),
            "error": manifest.get("error"),
            "warnings": warnings,
            "resource": resource,
            "base_weights_modified": bool(manifest.get("base_weights_modified", False)),
            "updated_at": manifest.get("updated_at"),
            "finished_at": manifest.get("finished_at"),
        }
        if probe_hardware_flag:
            out["hardware"] = hardware_summary(probe_hardware([str(self.storage_root)]))
        return out

    def list_training_jobs(self, limit: int = 20) -> Dict[str, Any]:
        items: List[Dict[str, Any]] = []
        if self.jobs_root.is_dir():
            manifests = sorted(
                self.jobs_root.glob("*/manifest.json"),
                key=lambda p: p.stat().st_mtime if p.exists() else 0,
                reverse=True,
            )
            for path in manifests[:max(1, min(int(limit or 20), 100))]:
                man = _read_json(path)
                if not man:
                    continue
                items.append({
                    "job_id": man.get("job_id"),
                    "status": man.get("status"),
                    "base_model": (man.get("resolved") or {}).get("base_model"),
                    "method": (man.get("resolved") or {}).get("method"),
                    "updated_at": man.get("updated_at"),
                    "finished_at": man.get("finished_at"),
                    "adapter": bool(man.get("adapter")),
                    "evaluation_ok": bool((man.get("evaluation") or {}).get("ok")),
                    "worker_alive": self._active_thread(str(man.get("job_id") or "")) is not None,
                })
        return {"ok": True, "jobs": items, "count": len(items)}

    def pause_training_job(self, job_id: str) -> Dict[str, Any]:
        try:
            manifest = self._read_job(job_id)
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        if manifest is None:
            return {"ok": False, "status": "not_found", "error": "training job not found"}
        if manifest.get("status") not in ("running", "starting"):
            return {"ok": False, "status": manifest.get("status"),
                    "error": f"cannot pause job in status '{manifest.get('status')}'"}
        with self._jobs_lock:
            entry = self._jobs.get(job_id)
            if not entry or entry.get("thread") is None or not entry["thread"].is_alive():
                return {"ok": False, "status": "worker_not_running",
                        "error": "training worker is not active in this process"}
            entry["pause"].set()
        self._update_job(job_id, status="pausing")
        return {"ok": True, "job_id": job_id, "status": "pausing",
                "detail": "pause requested; training stops at the next step boundary and saves a checkpoint"}

    def resume_training_job(
        self,
        job_id: str,
        *,
        approved: bool = False,
        approved_by: Optional[str] = None,
        approval_reason: Optional[str] = None,
    ) -> Dict[str, Any]:
        try:
            manifest = self._read_job(job_id)
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        if manifest is None:
            return {"ok": False, "status": "not_found", "error": "training job not found"}
        if manifest.get("status") not in ("paused", "failed"):
            return {"ok": False, "status": manifest.get("status"),
                    "error": f"cannot resume job in status '{manifest.get('status')}'"}
        if self._active_thread(job_id) is not None:
            return {"ok": False, "status": "already_running", "error": "a worker is already running for this job"}
        approver = str(approved_by or (manifest.get("approval") or {}).get("approved_by") or "").strip()
        if approved is not True or not approver:
            return {"ok": False, "status": "approval_required",
                    "error": "explicit approval (approved=true, approved_by) is required to resume training"}
        validation = self.validate_training_config(manifest.get("config") or {})
        if not validation.get("ok"):
            return self._fail_preflight(validation)
        checkpoint = manifest.get("last_checkpoint")
        if not checkpoint or not Path(str(checkpoint)).is_dir():
            ckpts = sorted((self._job_dir(job_id) / "checkpoints").glob("checkpoint-*"))
            checkpoint = str(ckpts[-1]) if ckpts else None
        if not checkpoint:
            return {"ok": False, "status": "no_checkpoint",
                    "error": "no checkpoint found to resume from"}
        with self._jobs_lock:
            entry = self._jobs.setdefault(job_id, {})
            if entry.get("pause") is None:
                entry["pause"] = threading.Event()
            if entry.get("cancel") is None:
                entry["cancel"] = threading.Event()
            entry["pause"].clear()
            entry["cancel"].clear()
        self._update_job(
            job_id, status="starting", resumed_at=time.time(), last_checkpoint=str(checkpoint),
            approval={
                "approved": True, "approved_by": approver,
                "reason": str(approval_reason or "resume approval")[:300],
                "approved_at": time.time(), "resumed": True,
            },
        )
        self._spawn_worker(job_id, resume_from=str(checkpoint))
        return {"ok": True, "job_id": job_id, "status": "resuming",
                "resume_from_checkpoint": str(checkpoint)}

    def cancel_training_job(self, job_id: str) -> Dict[str, Any]:
        try:
            manifest = self._read_job(job_id)
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        if manifest is None:
            return {"ok": False, "status": "not_found", "error": "training job not found"}
        status = manifest.get("status")
        if status in ("completed", "cancelled", "failed"):
            return {"ok": True, "job_id": job_id, "status": status,
                    "detail": "job is not running; state unchanged"}
        with self._jobs_lock:
            entry = self._jobs.get(job_id)
            alive = bool(entry and entry.get("thread") is not None and entry["thread"].is_alive())
            if alive:
                entry.setdefault("cancel", threading.Event()).set()
                entry.setdefault("pause", threading.Event()).clear()
        if alive:
            self._update_job(job_id, status="cancelling")
            return {"ok": True, "job_id": job_id, "status": "cancelling",
                    "detail": "cancellation requested; worker stops at the next step boundary"}
        if status in ("paused", "pausing", "starting", "running"):
            self._update_job(job_id, status="cancelled", finished_at=time.time())
            return {"ok": True, "job_id": job_id, "status": "cancelled"}
        return {"ok": True, "job_id": job_id, "status": status}

    # ------------------------------------------------------------------ evaluation/registry
    def evaluate_trained_model(self, job_id: str, *, fresh: bool = False) -> Dict[str, Any]:
        try:
            manifest = self._read_job(job_id)
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        if manifest is None:
            return {"ok": False, "status": "not_found", "error": "training job not found"}
        if manifest.get("status") != "completed":
            return {"ok": False, "status": "not_completed",
                    "error": f"job status is '{manifest.get('status')}'; only completed jobs can be evaluated"}
        adapter = manifest.get("adapter") or {}
        adapter_dir = Path(str(adapter.get("path") or ""))
        actual_sha, files = _dir_fingerprint(adapter_dir)
        if not actual_sha or actual_sha != adapter.get("sha256"):
            return {"ok": False, "status": "adapter_integrity_failed",
                    "error": "adapter files are missing or do not match the recorded hash"}
        stored = manifest.get("evaluation") or {}
        if stored.get("ok") and stored.get("adapter_sha256") == actual_sha and not fresh:
            return {
                "ok": True, "job_id": job_id, "status": "evaluated",
                "evaluation": stored, "adapter_verified": True, "adapter_sha256": actual_sha,
                "source": "stored_training_evaluation",
            }
        # Fresh evaluation requires the real ML stack and validation split.
        deps = _dep_report()
        if deps["missing_required"]:
            return {
                "ok": False, "status": "blocked",
                "error": "fresh evaluation requires the training stack: missing "
                         + ", ".join(deps["missing_required"]),
                "dependencies": deps, "adapter_verified": True,
            }
        prepared = manifest.get("prepared_data") or {}
        prep_manifest, err = self._load_prepared(str(prepared.get("prep_id") or ""))
        if err or prep_manifest is None:
            return {"ok": False, "status": "validation_data_unavailable", "error": err}
        val_path = Path(str(prep_manifest.get("validation_path") or ""))
        if not val_path.is_file() or int(prep_manifest.get("validation_count") or 0) < 1:
            return {"ok": False, "status": "no_validation_split",
                    "error": "no validation examples were prepared for this dataset"}
        try:
            results = self._fresh_evaluation(manifest, prep_manifest, adapter_dir)
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "status": "evaluation_failed",
                    "error": redact_text(f"{type(exc).__name__}: {exc}", self._secrets)[:400]}
        self._update_job(job_id, evaluation=results)
        return {
            "ok": bool(results.get("ok")), "job_id": job_id, "status": results.get("status"),
            "evaluation": results, "adapter_verified": True, "adapter_sha256": actual_sha,
            "source": "fresh_evaluation",
        }

    def _fresh_evaluation(self, manifest: Dict[str, Any], prep_manifest: Dict[str, Any],
                          adapter_dir: Path) -> Dict[str, Any]:
        import math as _math

        import torch  # type: ignore
        from datasets import load_dataset  # type: ignore
        from peft import PeftModel  # type: ignore
        from transformers import (  # type: ignore
            AutoModelForCausalLM,
            AutoTokenizer,
            DataCollatorForLanguageModeling,
            Trainer,
            TrainingArguments,
        )

        resolved = manifest.get("resolved") or {}
        base_model = str(resolved.get("base_model") or "")
        revision = resolved.get("revision")
        cache_dir = str(self._paths["hf_model_cache_dir"])
        tokenizer = AutoTokenizer.from_pretrained(
            base_model, revision=revision, cache_dir=cache_dir,
            token=self._token or None, trust_remote_code=False,
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        cuda = bool(torch.cuda.is_available())
        dtype = torch.float16 if cuda else torch.float32
        model = AutoModelForCausalLM.from_pretrained(
            base_model, revision=revision, cache_dir=cache_dir,
            token=self._token or None, trust_remote_code=False, torch_dtype=dtype,
        )
        model = PeftModel.from_pretrained(model, str(adapter_dir), is_trainable=False)
        raw = load_dataset("json", data_files={"validation": str(prep_manifest.get("validation_path"))})
        ds = raw["validation"]
        max_seq = int(resolved.get("max_seq_length") or 512)
        tok = ds.map(
            lambda batch: tokenizer(batch["text"], truncation=True, max_length=max_seq, padding=False),
            batched=True, remove_columns=list(ds.column_names),
        )
        out_dir = self._job_dir(str(manifest["job_id"])) / "eval_tmp"
        args = TrainingArguments(
            output_dir=str(out_dir), per_device_eval_batch_size=1, report_to=[],
            use_cpu=not cuda, fp16=False, bf16=False,
        )
        trainer = Trainer(
            model=model, args=args, eval_dataset=tok,
            data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
        )
        metrics = trainer.evaluate()
        clean = {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float)) and _math.isfinite(float(v))}
        eval_loss = clean.get("eval_loss")
        if eval_loss is None:
            return {"ok": False, "status": "evaluation_failed", "metrics": clean}
        adapter_sha, _ = _dir_fingerprint(adapter_dir)
        return {
            "ok": True, "status": "evaluated", "metrics": clean,
            "eval_loss": float(eval_loss),
            "perplexity": round(float(_math.exp(min(float(eval_loss), 50.0))), 4),
            "eval_samples": int(getattr(tok, "num_rows", 0) or 0),
            "adapter_sha256": adapter_sha,
            "evaluated_at": time.time(),
            "source": "fresh_trainer_evaluation",
        }

    def _load_registry(self) -> Dict[str, Any]:
        data = _read_json(self.registry_path)
        if not data or not isinstance(data.get("models"), list):
            return {"schema_version": 1, "models": []}
        return data

    def get_registered_models(self) -> Dict[str, Any]:
        registry = self._load_registry()
        return {"ok": True, "models": registry.get("models", []),
                "count": len(registry.get("models", []))}

    def register_trained_model(
        self,
        job_id: str,
        *,
        name: Optional[str] = None,
        version: Optional[str] = None,
        notes: Optional[str] = None,
    ) -> Dict[str, Any]:
        try:
            manifest = self._read_job(job_id)
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        if manifest is None:
            return {"ok": False, "status": "not_found", "error": "training job not found"}
        if manifest.get("status") != "completed":
            return {"ok": False, "status": "not_completed",
                    "error": "only actually completed training jobs can be registered"}
        adapter = manifest.get("adapter") or {}
        adapter_dir = Path(str(adapter.get("path") or ""))
        actual_sha, files = _dir_fingerprint(adapter_dir)
        if not actual_sha or actual_sha != adapter.get("sha256"):
            return {"ok": False, "status": "adapter_integrity_failed",
                    "error": "adapter files are missing or do not match the recorded hash"}
        evaluation = manifest.get("evaluation") or {}
        if not evaluation.get("ok"):
            return {"ok": False, "status": "evaluation_required",
                    "error": "model has no successful pre-registration evaluation; refusing to register "
                             "(run evaluate_trained_model first)"}
        if evaluation.get("adapter_sha256") != actual_sha:
            return {"ok": False, "status": "stale_evaluation",
                    "error": "recorded evaluation does not match the current adapter hash; re-evaluate first"}
        registry = self._load_registry()
        for existing in registry["models"]:
            if existing.get("adapter_sha256") == actual_sha and existing.get("job_id") == job_id:
                return {"ok": True, "status": "already_registered", "registered": True,
                        "model": existing, "note": "not auto-promoted; pending explicit human promotion"}
        resolved = manifest.get("resolved") or {}
        prov = manifest.get("dataset_provenance") or {}
        adapter_id = "hfa_" + hashlib.sha256(
            f"{job_id}|{actual_sha}".encode("utf-8")
        ).hexdigest()[:16]
        record = {
            "adapter_id": adapter_id,
            "job_id": job_id,
            "name": (str(name).strip()[:120] if name else f"{resolved.get('base_model', 'model')}-lora-{job_id[-6:]}"),
            "version": (str(version).strip()[:40] if version else "v1"),
            "notes": str(notes or "")[:500],
            "base_model": resolved.get("base_model"),
            "base_revision": resolved.get("revision"),
            "method": resolved.get("method"),
            "adapter_path": str(adapter_dir),
            "adapter_sha256": actual_sha,
            "adapter_files": files,
            "training_metrics": manifest.get("metrics"),
            "evaluation": evaluation,
            "dataset_provenance": {
                "dataset_id": prov.get("dataset_id"),
                "ingest_id": prov.get("ingest_id"),
                "records_sha256": prov.get("records_sha256"),
                "revision": prov.get("revision"),
                "license": prov.get("license"),
            },
            "approval": manifest.get("approval"),
            "base_weights_modified": False,
            "status": "evaluated_pending_human_promotion",
            "auto_promoted": False,
            "registered_at": time.time(),
        }
        registry["models"].append(record)
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(self.registry_path, registry)
        return {
            "ok": True, "status": "registered", "registered": True, "model": record,
            "registry_path": str(self.registry_path),
            "note": "Registered as evaluated adapter; not auto-promoted. Base model weights were not modified.",
        }

    # ------------------------------------------------------------------ execute
    def execute(self, action: str, **params: Any) -> Dict[str, Any]:
        if action == "start_training_job" and not isinstance(params.get("config"), dict):
            return self._envelope(action, ok=False, status="error",
                                  error="start_training_job requires a config object")
        return super().execute(action, **params)
