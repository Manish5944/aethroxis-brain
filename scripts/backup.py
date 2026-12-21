"""Create a verified, consistent backup of Aethroxis Brain local data.

Usage:
    python scripts/backup.py [--dest DIR] [--with-documents] [--label TEXT]

Default destination: <project>/backups/backup-YYYYmmdd-HHMMSS
The SQLite snapshot uses the sqlite3 online backup API. Stop the API/llama
processes first if you want a guaranteed-consistent vector folder copy:
    powershell -ExecutionPolicy Bypass -File scripts\\stop.ps1
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brain.core.config_manager import get_settings
from database.backup import BackupError, create_backup, verify_backup


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Backup Aethroxis Brain local data")
    parser.add_argument("--dest", default="", help="destination folder (must be new/empty)")
    parser.add_argument("--with-documents", action="store_true",
                        help="also copy knowledge_domains (original uploaded files)")
    parser.add_argument("--label", default="", help="optional label stored in the manifest")
    args = parser.parse_args(argv)

    settings = get_settings(reload=True)
    dest = Path(args.dest) if args.dest else (
        ROOT / "backups" / f"backup-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    )
    try:
        manifest = create_backup(settings, dest, with_documents=args.with_documents,
                                 label=args.label)
        verify_backup(dest)
    except BackupError as exc:
        print(f"backup failed: {exc}", file=sys.stderr)
        return 1
    summary = {
        "backup": str(dest),
        "created_at": manifest.get("created_at"),
        "files": len(manifest.get("files") or []),
        "components": sorted((manifest.get("components") or {}).keys()),
        "counts": manifest.get("counts") or {},
        "verified": True,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
