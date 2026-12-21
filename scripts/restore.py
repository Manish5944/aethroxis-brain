"""Restore a verified Aethroxis Brain backup.

Usage:
    python scripts/restore.py <backup_dir> [--components metadata,vectors,memory]
                              [--with-documents] [--yes]

Safety:
* every file is re-hashed against manifest.json before anything is touched;
* restore is refused while the API port is listening (stop services first);
* a safety backup of the current state is created next to the backup folder
  before files are replaced;
* ``--with-documents`` is required to restore the knowledge_domains folder.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brain.core.config_manager import get_settings
from database.backup import BackupError, restore_backup, verify_backup


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Restore an Aethroxis Brain backup")
    parser.add_argument("backup_dir", help="path to a backup folder containing manifest.json")
    parser.add_argument("--components", default="metadata,vectors,memory",
                        help="comma separated: metadata,vectors,memory,documents")
    parser.add_argument("--with-documents", action="store_true",
                        help="also restore the knowledge_domains folder")
    parser.add_argument("--yes", action="store_true", help="skip the interactive confirmation")
    args = parser.parse_args(argv)

    backup_dir = Path(args.backup_dir)
    try:
        manifest = verify_backup(backup_dir)
    except BackupError as exc:
        print(f"verify failed: {exc}", file=sys.stderr)
        return 1

    components = [c.strip() for c in args.components.split(",") if c.strip()]
    if args.with_documents and "documents" not in components:
        components.append("documents")
    if "documents" not in components:
        components = [c for c in components if c != "documents"]

    settings = get_settings(reload=True)
    # The plan goes to stderr so stdout stays a single machine-readable JSON
    # document on success.
    print(json.dumps({
        "backup": str(backup_dir),
        "created_at": manifest.get("created_at"),
        "components": sorted((manifest.get("components") or {}).keys()),
        "restoring": components,
        "targets": {
            "metadata_db": settings.metadata_db,
            "vector_dir": settings.vector_dir,
            "data_dir": settings.data_dir,
            "documents_root": settings.documents_root,
        },
    }, indent=2), file=sys.stderr)
    if not args.yes:
        reply = input("Type 'restore' to replace the current files (a safety backup is made first): ")
        if reply.strip().lower() != "restore":
            print("cancelled")
            return 1

    try:
        result = restore_backup(backup_dir, settings, components=components)
    except BackupError as exc:
        print(f"restore failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({**result, "restored_components": sorted(result["restored"].keys())}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
