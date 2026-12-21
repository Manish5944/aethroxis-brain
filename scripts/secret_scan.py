"""
Pre-publish secret scan for the Aethroxis Brain repository.

Usage:
    python scripts/secret_scan.py            # scan git-tracked files (or all non-ignored files)
    python scripts/secret_scan.py --staged   # scan files staged in git index

Exits 1 when a potential secret is found. Patterns are intentionally simple and
print only the file, line number and a redacted preview - never the full value.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", "databases", "logs", ".run",
             "infrastructure", "node_modules", ".venv", "venv"}
SKIP_NAMES = {".env"}
ALLOW_NAMES = {".env.example"}  # placeholders only

PATTERNS = [
    ("deepseek/openai-style key", re.compile(r"\bsk-[A-Za-z0-9]{16,}\b")),
    ("github token", re.compile(r"\b(ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b")),
    ("github fine-grained token", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    ("aws access key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("google api key", re.compile(r"\bAIza[0-9A-Za-z_\-]{30,}\b")),
    ("slack token", re.compile(r"\bxox[baprs]-[A-Za-z0-9\-]{10,}\b")),
    ("private key block", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("hardcoded secret assignment",
     re.compile(r"(?i)\b(api_secret_key|api_key|password|passwd|secret_key)\s*=\s*['\"][^'\"\s]{8,}['\"]")),
]


def _redact(value: str) -> str:
    if len(value) <= 8:
        return "***"
    return value[:4] + "..." + value[-2:]


def _candidate_files(staged: bool) -> list[Path]:
    try:
        if staged:
            out = subprocess.run(
                ["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR"],
                cwd=ROOT, capture_output=True, text=True, check=True,
            ).stdout
        else:
            out = subprocess.run(
                ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
                cwd=ROOT, capture_output=True, text=True, check=True,
            ).stdout
        rels = [line.strip() for line in out.splitlines() if line.strip()]
        return [ROOT / r for r in rels if (ROOT / r).is_file()]
    except Exception:
        files = []
        for p in ROOT.rglob("*"):
            if p.is_file() and not any(part in SKIP_DIRS for part in p.parts):
                files.append(p)
        return files


def main(argv: list[str]) -> int:
    staged = "--staged" in argv
    files = _candidate_files(staged)
    findings = []
    scanned = 0
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        if path.name in SKIP_NAMES or path.name in ALLOW_NAMES:
            continue
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".gif", ".ico", ".pdf", ".gguf",
                                   ".exe", ".dll", ".zip", ".sqlite", ".db", ".pyc"}:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        scanned += 1
        for lineno, line in enumerate(text.splitlines(), 1):
            if "secret_scan.py" in rel and ("re.compile" in line or "PATTERNS" in line):
                continue
            if "secret-scan: ignore" in line:
                continue
            # obvious documentation placeholders
            if any(tok in line for tok in ("sk-...", "<your", "YOUR_KEY", "xxx...", "example")):
                if not re.search(r"\bsk-[A-Za-z0-9]{16,}\b", line):
                    continue
            for label, rx in PATTERNS:
                m = rx.search(line)
                if m:
                    findings.append((rel, lineno, label, _redact(m.group(0))))

    print(f"secret-scan: scanned {scanned} files")
    if findings:
        for rel, lineno, label, preview in findings:
            print(f"  FINDING {rel}:{lineno}  [{label}]  {preview}")
        print(f"secret-scan: {len(findings)} potential finding(s) - review before publishing")
        return 1
    print("secret-scan: no secrets found")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
