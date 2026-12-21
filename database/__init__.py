"""Aethroxis Brain - storage helpers (SQLite-only).

SQLite is the metadata store for this project. This package contains
migration-aware inspection plus consistent backup/restore helpers used by
``scripts/backup.py`` and ``scripts/restore.py``. PostgreSQL is NOT implemented
and is not claimed anywhere in the runtime.
"""
from database.backup import (
    BackupError,
    BACKUP_FORMAT,
    create_backup,
    restore_backup,
    sha256_file,
    sqlite_backup,
    sqlite_integrity,
    verify_backup,
)

__all__ = [
    "BackupError",
    "BACKUP_FORMAT",
    "create_backup",
    "restore_backup",
    "verify_backup",
    "sha256_file",
    "sqlite_backup",
    "sqlite_integrity",
]
