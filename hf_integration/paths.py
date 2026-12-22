"""Resolve Hugging Face storage paths from Settings.

If a test/custom deployment overrides ``data_dir`` but leaves HF directory
settings at their repository defaults, the HF paths are rebased under the
custom ``data_dir`` so tests and deployments stay self-contained. Explicit
overrides (from env or constructor) are always respected.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict

from brain.core.config_manager import PROJECT_ROOT, Settings

_DEFAULT_ROOT = str(PROJECT_ROOT / "databases")
_DEFAULT_HF_ROOT = str(Path(_DEFAULT_ROOT) / "hf")
_DEFAULTS = {
    "hf_dataset_cache_dir": str(Path(_DEFAULT_HF_ROOT) / "cache" / "datasets"),
    "hf_model_cache_dir": str(Path(_DEFAULT_HF_ROOT) / "cache" / "models"),
    "hf_embedding_storage_dir": str(Path(_DEFAULT_HF_ROOT) / "knowledge"),
    "hf_ingestion_storage_dir": str(Path(_DEFAULT_HF_ROOT) / "ingestion"),
    "hf_training_storage_dir": str(Path(_DEFAULT_HF_ROOT) / "training"),
    "hf_logs_dir": str(Path(_DEFAULT_HF_ROOT) / "logs"),
}


def resolve_hf_dirs(settings: Settings) -> Dict[str, str]:
    data_dir = str(getattr(settings, "data_dir", _DEFAULT_ROOT) or _DEFAULT_ROOT)
    rebase = Path(data_dir).resolve() != Path(_DEFAULT_ROOT).resolve()
    out: Dict[str, str] = {}
    for field, default in _DEFAULTS.items():
        value = str(getattr(settings, field, default) or default)
        if rebase and Path(value).resolve() == Path(default).resolve():
            rel = Path(value).relative_to(Path(_DEFAULT_HF_ROOT))
            value = str(Path(data_dir) / "hf" / rel)
        out[field] = value
    return out


def ensure_hf_dirs(settings: Settings) -> Dict[str, str]:
    dirs = resolve_hf_dirs(settings)
    for path in dirs.values():
        Path(path).mkdir(parents=True, exist_ok=True)
    return dirs
