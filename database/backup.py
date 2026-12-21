"""Aethroxis Brain - consistent backup and restore for local storage.

What is backed up
-----------------
* ``metadata``  - SQLite database snapshot created with sqlite3's online backup
                  API (consistent even while WAL files exist).
* ``vectors``   - the embedded Qdrant directory (stop the API first for a
                  consistent copy; the restore helper refuses to run while the
                  API port is listening).
* ``memory``    - user preferences, project memory and working-context JSON.
* ``documents`` - optional (``with_documents=True``): the knowledge_domains
                  folder with the original uploaded files.

Every backup has a ``manifest.json`` with SHA-256 checksums and sizes for every
file. ``verify_backup`` re-hashes every file before a restore.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import socket
import sqlite3
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BACKUP_FORMAT = 1
_SKIP_NAMES = {".lock", "LOCK"}


class BackupError(RuntimeError):
    """Raised when a backup or restore cannot be completed safely."""


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk_size)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def sqlite_integrity(path: Path) -> str:
    """Run ``PRAGMA integrity_check`` on a SQLite file. Returns 'ok' or detail."""
    if not Path(path).is_file():
        return "missing database file"
    conn = None
    try:
        # immutable=1 keeps verification strictly read-only: SQLite must not
        # create -wal/-shm sidecar files inside a backup folder when checking.
        conn = sqlite3.connect(
            f"file:{Path(path).as_posix()}?mode=ro&immutable=1", uri=True
        )
        rows = conn.execute("PRAGMA integrity_check").fetchall()
        result = "; ".join(str(r[0]) for r in rows) if rows else "no result"
        return "ok" if result.strip().lower() == "ok" else result
    except sqlite3.Error as exc:
        return f"sqlite error: {exc}"
    finally:
        if conn is not None:
            conn.close()


def sqlite_backup(src: Path, dst: Path) -> None:
    """Create a consistent snapshot of ``src`` at ``dst`` using the backup API."""
    src = Path(src)
    dst = Path(dst)
    if not src.is_file():
        raise BackupError(f"source database not found: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{uuid.uuid4().hex[:8]}.tmp")
    src_conn = None
    dst_conn = None
    try:
        src_conn = sqlite3.connect(f"file:{src.as_posix()}?mode=ro", uri=True, timeout=30.0)
        dst_conn = sqlite3.connect(str(tmp))
        with dst_conn:
            src_conn.backup(dst_conn)
        dst_conn.close()
        dst_conn = None
        src_conn.close()
        src_conn = None
        # The online backup copies the source's WAL journal mode into the
        # snapshot. Convert it to a single self-contained rollback-journal
        # file so the backup folder never contains -wal/-shm sidecars.
        conv = sqlite3.connect(str(tmp))
        try:
            conv.execute("PRAGMA journal_mode=DELETE")
            conv.commit()
        finally:
            conv.close()
        for side in (Path(str(tmp) + "-wal"), Path(str(tmp) + "-shm")):
            if side.exists():
                try:
                    side.unlink()
                except OSError:
                    pass
        check = sqlite_integrity(tmp)
        if check != "ok":
            raise BackupError(f"snapshot failed integrity check: {check}")
        os.replace(tmp, dst)
    except sqlite3.Error as exc:
        raise BackupError(f"sqlite backup failed: {exc}") from exc
    finally:
        for conn in (dst_conn, src_conn):
            if conn is not None:
                try:
                    conn.close()
                except sqlite3.Error:
                    pass
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _db_counts(db_path: Path) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    if not Path(db_path).is_file():
        return counts
    conn = None
    try:
        conn = sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True)
        for table in ("documents", "chunks", "conversations", "messages"):
            try:
                row = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()
                counts[table] = int(row[0]) if row else 0
            except sqlite3.Error:
                counts[table] = 0
        try:
            row = conn.execute(
                "SELECT value FROM app_meta WHERE key='schema_version'"
            ).fetchone()
            counts["schema_version"] = int(row[0]) if row else 0
        except (sqlite3.Error, ValueError):
            counts["schema_version"] = 0
    except sqlite3.Error:
        pass
    finally:
        if conn is not None:
            conn.close()
    return counts


def _copy_dir(src: Path, dst: Path) -> List[str]:
    """Copy regular files below ``src`` into ``dst``; return relative posix paths."""
    copied: List[str] = []
    if not src.exists():
        return copied
    for path in sorted(src.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        if path.name in _SKIP_NAMES:
            continue
        rel = path.relative_to(src)
        out = dst / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, out)
        copied.append(rel.as_posix())
    return copied


def _memory_layout(settings) -> Dict[str, Path]:
    return {
        "user_memory": Path(getattr(settings, "user_memory_path", "") or
                            (Path(settings.data_dir) / "user_memory")),
        "projects": Path(settings.effective_projects_dir),
        "working_context": Path(settings.effective_working_context_path),
    }


def _check_not_running(settings) -> None:
    host = getattr(settings, "api_host", "127.0.0.1") or "127.0.0.1"
    if host in ("0.0.0.0", "::", ""):
        host = "127.0.0.1"
    port = int(getattr(settings, "api_port", 8000))
    try:
        with socket.create_connection((host, port), timeout=0.4):
            raise BackupError(
                f"API appears to be running on {host}:{port}. Stop services first: "
                "powershell -ExecutionPolicy Bypass -File scripts\\stop.ps1"
            )
    except (OSError, ConnectionRefusedError):
        return


def _file_entry(backup_dir: Path, rel: str) -> Dict[str, Any]:
    path = backup_dir / rel
    return {"path": rel, "sha256": sha256_file(path), "size": path.stat().st_size}


def create_backup(settings, dest: Path, *, with_documents: bool = False,
                  label: str = "") -> Dict[str, Any]:
    """Create a backup folder at ``dest`` and return its manifest.

    ``dest`` must not already exist as a non-empty directory.
    """
    dest = Path(dest)
    if dest.exists() and any(dest.iterdir()):
        raise BackupError(f"backup destination already exists and is not empty: {dest}")
    dest.mkdir(parents=True, exist_ok=True)

    components: Dict[str, List[str]] = {}
    files: List[Dict[str, Any]] = []
    source = {
        "metadata_db": str(settings.metadata_db),
        "vector_dir": str(settings.vector_dir),
        "data_dir": str(settings.data_dir),
        "documents_root": str(settings.documents_root),
    }

    # 1. metadata db
    meta_src = Path(settings.metadata_db)
    if meta_src.is_file():
        sqlite_backup(meta_src, dest / "metadata.db")
        components["metadata"] = ["metadata.db"]
        files.append(_file_entry(dest, "metadata.db"))
    else:
        components["metadata"] = []

    # 2. vectors
    vec_src = Path(settings.vector_dir)
    vec_files: List[str] = []
    if vec_src.is_dir():
        rels = _copy_dir(vec_src, dest / "vectors")
        vec_files = [f"vectors/{r}" for r in rels]
        files.extend(_file_entry(dest, r) for r in vec_files)
        components["vectors"] = vec_files
    # absent vector dir => component omitted

    # 3. memory
    memory_files: List[str] = []
    layout = _memory_layout(settings)
    for rel in _copy_dir(layout["user_memory"], dest / "memory" / "user_memory"):
        memory_files.append(f"memory/user_memory/{rel}")
    for rel in _copy_dir(layout["projects"], dest / "memory" / "projects"):
        memory_files.append(f"memory/projects/{rel}")
    wc = layout["working_context"]
    if wc.is_file():
        target = dest / "memory" / "working_context.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(wc, target)
        memory_files.append("memory/working_context.json")
    files.extend(_file_entry(dest, r) for r in memory_files)
    components["memory"] = memory_files

    # 4. documents (optional)
    if with_documents:
        docs_src = Path(settings.documents_root)
        doc_files: List[str] = []
        if docs_src.is_dir():
            rels = _copy_dir(docs_src, dest / "documents")
            doc_files = [f"documents/{r}" for r in rels]
            files.extend(_file_entry(dest, r) for r in doc_files)
        components["documents"] = doc_files

    counts = _db_counts(dest / "metadata.db") if (dest / "metadata.db").is_file() else {}
    manifest: Dict[str, Any] = {
        "format": BACKUP_FORMAT,
        "label": label,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "created_unix": time.time(),
        "source": source,
        "components": components,
        "files": files,
        "counts": counts,
    }
    manifest_path = dest / "manifest.json"
    tmp = manifest_path.with_name(f".manifest.{uuid.uuid4().hex[:8]}.tmp")
    tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, manifest_path)
    return manifest


def load_manifest(backup_dir: Path) -> Dict[str, Any]:
    manifest_path = Path(backup_dir) / "manifest.json"
    if not manifest_path.is_file():
        raise BackupError(f"not a backup folder (missing manifest.json): {backup_dir}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BackupError(f"could not read manifest: {exc}") from exc
    if not isinstance(manifest, dict) or manifest.get("format") != BACKUP_FORMAT:
        raise BackupError(f"unsupported backup format: {manifest.get('format')!r}")
    return manifest


def verify_backup(backup_dir: Path) -> Dict[str, Any]:
    """Verify manifest, sizes and SHA-256 checksums of every listed file."""
    backup_dir = Path(backup_dir)
    manifest = load_manifest(backup_dir)
    problems: List[str] = []
    listed = set()
    for entry in manifest.get("files") or []:
        rel = str(entry.get("path") or "")
        if not rel or rel.startswith("/") or ".." in Path(rel).parts:
            problems.append(f"unsafe path in manifest: {rel!r}")
            continue
        listed.add(rel.replace("\\", "/"))
        path = backup_dir / rel
        if not path.is_file():
            problems.append(f"missing file: {rel}")
            continue
        size = path.stat().st_size
        if int(entry.get("size", -1)) != size:
            problems.append(f"size mismatch: {rel}")
        if sha256_file(path) != entry.get("sha256"):
            problems.append(f"checksum mismatch: {rel}")
    # Unexpected extra files mean the backup folder was modified after creation.
    for path in sorted(backup_dir.rglob("*")):
        if not path.is_file() or path.name == "manifest.json":
            continue
        rel = path.relative_to(backup_dir).as_posix()
        if rel not in listed:
            problems.append(f"unexpected unlisted file: {rel}")
    if "metadata" in (manifest.get("components") or {}):
        db = backup_dir / "metadata.db"
        if db.is_file():
            check = sqlite_integrity(db)
            if check != "ok":
                problems.append(f"database integrity check failed: {check}")
    if problems:
        raise BackupError("backup verification failed: " + "; ".join(problems[:10]))
    return manifest


def _atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{uuid.uuid4().hex[:8]}.tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def _remove_path(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()


def restore_backup(backup_dir: Path, settings, *, components: Optional[List[str]] = None,
                   check_running: bool = True) -> Dict[str, Any]:
    """Restore a verified backup into the paths configured in ``settings``.

    A safety backup of the current state is written next to ``backup_dir``
    before anything is replaced. Existing files are never removed without
    that safety copy (unless there is nothing to copy).
    """
    backup_dir = Path(backup_dir)
    manifest = verify_backup(backup_dir)
    if check_running:
        _check_not_running(settings)
    available = set((manifest.get("components") or {}).keys())
    selected = set(components) if components else {"metadata", "vectors", "memory"}
    unknown = selected - {"metadata", "vectors", "memory", "documents"}
    if unknown:
        raise BackupError(f"unknown components: {', '.join(sorted(unknown))}")
    if "documents" in selected and "documents" not in available:
        raise BackupError(
            "this backup contains no documents component; create it with "
            "scripts\\backup.py --with-documents"
        )
    selected &= available

    safety_dir: Optional[Path] = None
    has_existing = any([
        Path(settings.metadata_db).exists(),
        Path(settings.vector_dir).exists(),
        Path(settings.data_dir).exists(),
        Path(settings.documents_root).exists(),
    ])
    if has_existing:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        safety_dir = backup_dir.parent / f"pre-restore-{stamp}"
        suffix = 1
        while safety_dir.exists():
            suffix += 1
            safety_dir = backup_dir.parent / f"pre-restore-{stamp}-{suffix}"
        try:
            create_backup(
                settings, safety_dir,
                with_documents=("documents" in selected), label="pre-restore",
            )
        except Exception as exc:  # noqa: BLE001
            raise BackupError(f"could not create safety backup before restore: {exc}") from exc

    restored: Dict[str, Any] = {}
    try:
        if "metadata" in selected and "metadata" in available:
            meta_target = Path(settings.metadata_db)
            meta_target.parent.mkdir(parents=True, exist_ok=True)
            _atomic_copy(backup_dir / "metadata.db", meta_target)
            for suffix in ("-wal", "-shm"):
                side = Path(str(meta_target) + suffix)
                if side.exists():
                    side.unlink()
            check = sqlite_integrity(meta_target)
            if check != "ok":
                raise BackupError(f"restored database failed integrity check: {check}")
            restored["metadata"] = str(meta_target)

        if "vectors" in selected and "vectors" in available:
            vec_target = Path(settings.vector_dir)
            _remove_path(vec_target)
            src = backup_dir / "vectors"
            if src.is_dir():
                shutil.copytree(src, vec_target)
            else:
                vec_target.mkdir(parents=True, exist_ok=True)
            restored["vectors"] = str(vec_target)

        if "memory" in selected and "memory" in available:
            layout = _memory_layout(settings)
            _remove_path(layout["user_memory"])
            _remove_path(layout["projects"])
            if layout["working_context"].exists():
                layout["working_context"].unlink()
            src_root = backup_dir / "memory"
            if (src_root / "user_memory").is_dir():
                shutil.copytree(src_root / "user_memory", layout["user_memory"])
            if (src_root / "projects").is_dir():
                shutil.copytree(src_root / "projects", layout["projects"])
            if (src_root / "working_context.json").is_file():
                _atomic_copy(
                    src_root / "working_context.json", layout["working_context"]
                )
            restored["memory"] = "ok"

        if "documents" in selected and "documents" in available:
            docs_target = Path(settings.documents_root)
            _remove_path(docs_target)
            src = backup_dir / "documents"
            if src.is_dir():
                shutil.copytree(src, docs_target)
            else:
                docs_target.mkdir(parents=True, exist_ok=True)
            restored["documents"] = str(docs_target)
    except BackupError:
        raise
    except Exception as exc:  # noqa: BLE001
        where = f"; safety backup is at {safety_dir}" if safety_dir else ""
        raise BackupError(f"restore failed: {type(exc).__name__}: {exc}{where}") from exc

    return {
        "restored": restored,
        "safety_backup": str(safety_dir) if safety_dir else None,
        "source_backup": str(backup_dir),
        "backup_created_at": manifest.get("created_at"),
    }
