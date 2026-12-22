"""Hardware, storage and dependency probing (honest, never crashes)."""
from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


def _package_version(name: str) -> Optional[str]:
    try:
        return importlib.metadata.version(name)
    except Exception:  # noqa: BLE001
        return None


TRACKED_PACKAGES = (
    "huggingface_hub", "datasets", "transformers", "torch", "accelerate",
    "peft", "trl", "safetensors", "bitsandbytes", "jsonschema", "mcp",
    "sentence_transformers", "faiss_cpu", "pyarrow", "psutil",
)


def installed_packages() -> Dict[str, Optional[str]]:
    return {name: _package_version(name) for name in TRACKED_PACKAGES}


def _memory_info() -> Dict[str, Any]:
    out: Dict[str, Any] = {"total_gb": None, "available_gb": None, "source": "unavailable"}
    try:
        import psutil  # type: ignore

        vm = psutil.virtual_memory()
        out = {
            "total_gb": round(vm.total / (1024 ** 3), 2),
            "available_gb": round(vm.available / (1024 ** 3), 2),
            "percent_used": float(vm.percent),
            "source": "psutil",
        }
        return out
    except Exception:  # noqa: BLE001
        pass
    try:  # POSIX fallback
        if hasattr(os, "sysconf"):
            total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
            out = {
                "total_gb": round(total / (1024 ** 3), 2),
                "available_gb": None,
                "percent_used": None,
                "source": "sysconf",
            }
    except Exception:  # noqa: BLE001
        pass
    return out


def process_rss_mb() -> Optional[float]:
    try:
        import psutil  # type: ignore

        return round(psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2), 1)
    except Exception:  # noqa: BLE001
        return None


def disk_info(paths: Iterable[Optional[str]] = ()) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    seen = set()
    for raw in paths:
        if not raw:
            continue
        p = Path(raw)
        probe = p
        while not probe.exists() and probe.parent != probe:
            probe = probe.parent
        try:
            usage = shutil.disk_usage(str(probe))
            key = str(probe)
            if key in seen:
                continue
            seen.add(key)
            out.append({
                "path": str(p),
                "probe_path": key,
                "total_gb": round(usage.total / (1024 ** 3), 2),
                "used_gb": round(usage.used / (1024 ** 3), 2),
                "free_gb": round(usage.free / (1024 ** 3), 2),
                "writable_parent": os.access(str(probe), os.W_OK),
            })
        except Exception as exc:  # noqa: BLE001
            out.append({"path": str(p), "error": type(exc).__name__})
    return out


def _gpu_info() -> Dict[str, Any]:
    gpus: List[Dict[str, Any]] = []
    source = "none"
    error: Optional[str] = None
    exe = shutil.which("nvidia-smi")
    if exe:
        try:
            proc = subprocess.run(
                [exe, "--query-gpu=name,memory.total,memory.free,driver_version",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=4, check=False,
            )
            if proc.returncode == 0:
                source = "nvidia-smi"
                for line in proc.stdout.splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) >= 3:
                        try:
                            total_mb = float(parts[1])
                            free_mb = float(parts[2])
                        except ValueError:
                            total_mb, free_mb = None, None
                        gpus.append({
                            "name": parts[0],
                            "memory_total_gb": round(total_mb / 1024, 2) if total_mb else None,
                            "memory_free_gb": round(free_mb / 1024, 2) if free_mb else None,
                            "driver": parts[3] if len(parts) > 3 else None,
                            "backend": "cuda",
                        })
            else:
                error = (proc.stderr or "nvidia-smi failed")[:200]
        except Exception as exc:  # noqa: BLE001
            error = f"{type(exc).__name__}: {str(exc)[:150]}"
    return {
        "gpus": gpus,
        "cuda_available": bool(gpus),
        "count": len(gpus),
        "source": source,
        "error": error,
        "torch_cuda_available": _torch_cuda_probe(),
    }


def _torch_cuda_probe() -> Optional[bool]:
    try:
        import torch  # type: ignore

        return bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001
        return None


def probe_hardware(storage_paths: Iterable[Optional[str]] = ()) -> Dict[str, Any]:
    mem = _memory_info()
    gpu = _gpu_info()
    return {
        "ok": True,
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "cpu": {
            "logical_count": os.cpu_count(),
            "processor": platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER") or "unknown",
        },
        "memory": mem,
        "process_rss_mb": process_rss_mb(),
        "disk": disk_info(storage_paths),
        "gpu": gpu,
        "packages": installed_packages(),
        "training_packages_present": {
            name: bool(installed_packages().get(name))
            for name in ("torch", "transformers", "datasets", "accelerate", "peft", "trl", "safetensors")
        },
    }


def estimate_weights_bytes(params_billions: Optional[float], bytes_per_param: float = 2.0) -> Optional[int]:
    if not params_billions or params_billions <= 0:
        return None
    return int(params_billions * (10 ** 9) * bytes_per_param)


def format_gb(num_bytes: Optional[float]) -> Optional[float]:
    if num_bytes is None:
        return None
    return round(num_bytes / (1024 ** 3), 3)


def hardware_summary(hw: Dict[str, Any]) -> Dict[str, Any]:
    """Compact JSON-safe subset for status endpoints/logs."""
    return {
        "cpu_count": (hw.get("cpu") or {}).get("logical_count"),
        "ram_total_gb": (hw.get("memory") or {}).get("total_gb"),
        "ram_available_gb": (hw.get("memory") or {}).get("available_gb"),
        "gpus": [
            {"name": g.get("name"), "memory_total_gb": g.get("memory_total_gb"),
             "memory_free_gb": g.get("memory_free_gb")}
            for g in (hw.get("gpu") or {}).get("gpus", [])
        ],
        "cuda_available": bool((hw.get("gpu") or {}).get("cuda_available")),
        "disk": [
            {"path": d.get("path"), "free_gb": d.get("free_gb")} for d in hw.get("disk", [])
        ],
        "python": hw.get("python"),
    }


def json_dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str)
