"""
Fast parallel range downloader with resume + checksum verification.

Usage:
    python pdownload.py <url> <dest> [threads] [--sha256 HEX] [--max-seconds N]

Behaviour:
* resumes partial downloads from ``<dest>.parts/`` (one file per range);
* truncates/restarts parts that do not match the probed size or URL;
* falls back to a single stream when the server ignores Range requests;
* verifies final size and, when provided, SHA-256 before atomically moving
  the assembled file into place;
* never leaves a corrupt/partial file at ``dest``.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
import threading
import time
from typing import List, Optional, Tuple

import requests

CHUNK = 1024 * 256
_CR_RE = re.compile(r"bytes\s+(\d+)-(\d+)/(\d+|\*)", re.IGNORECASE)


class NoRangeSupport(RuntimeError):
    pass


def _parse_content_range(value: str) -> Optional[Tuple[int, int, Optional[int]]]:
    m = _CR_RE.search(value or "")
    if not m:
        return None
    start = int(m.group(1))
    end = int(m.group(2))
    total = None if m.group(3) == "*" else int(m.group(3))
    return start, end, total


def probe(url: str) -> Tuple[int, bool, str]:
    """Return ``(size, accepts_ranges, final_url)``. ``size`` is -1 if unknown."""
    final_url = url
    size = 0
    accept = False
    try:
        r = requests.head(url, allow_redirects=True, timeout=30)
        final_url = r.url or url
        if r.ok:
            size = int(r.headers.get("content-length") or 0)
            accept = "bytes" in (r.headers.get("accept-ranges") or "").lower()
    except requests.RequestException:
        pass
    if size <= 0 or not accept:
        # Some servers do not answer HEAD properly; probe with a tiny GET.
        try:
            with requests.get(url, headers={"Range": "bytes=0-0"}, stream=True, timeout=30) as r:
                final_url = r.url or final_url
                if r.status_code == 206:
                    parsed = _parse_content_range(r.headers.get("content-range", ""))
                    if parsed:
                        size = parsed[2] or size
                    accept = True
                elif r.status_code == 200:
                    size = int(r.headers.get("content-length") or 0) or size
                    accept = False
        except requests.RequestException:
            pass
    return size, accept, final_url


def sha256_of(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(1024 * 1024 * 4)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def _cleanup(part_dir: str, state_path: str) -> None:
    shutil.rmtree(part_dir, ignore_errors=True)
    try:
        if os.path.exists(state_path):
            os.remove(state_path)
    except OSError:
        pass


def _single_stream(url: str, dest: str, size: int, expected_sha: Optional[str],
                   max_seconds: Optional[float]) -> bool:
    tmp = dest + ".tmp"
    if os.path.exists(tmp):
        try:
            os.remove(tmp)
        except OSError:
            pass
    t0 = time.time()
    written = 0
    try:
        with requests.get(url, stream=True, timeout=(15, 120)) as r:
            r.raise_for_status()
            with open(tmp, "wb") as fh:
                for chunk in r.iter_content(CHUNK):
                    if max_seconds and time.time() - t0 > max_seconds:
                        raise TimeoutError("download time limit reached")
                    if chunk:
                        fh.write(chunk)
                        written += len(chunk)
        if size > 0 and written != size:
            raise RuntimeError(f"size mismatch: got {written} bytes, expected {size}")
        if expected_sha:
            actual = sha256_of(tmp)
            if actual.lower() != expected_sha.lower():
                raise RuntimeError(
                    f"checksum mismatch: expected {expected_sha.lower()}, got {actual}"
                )
        os.replace(tmp, dest)
    except Exception as exc:  # noqa: BLE001
        print(f"[error] download failed: {exc}", flush=True)
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except OSError:
            pass
        return False
    print(f"[done] {dest} {written/1048576:.1f} MB in {time.time()-t0:.0f}s", flush=True)
    return True


def _load_state(state_path: str) -> Optional[dict]:
    if not os.path.exists(state_path):
        return None
    try:
        with open(state_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _save_state(state_path: str, data: dict) -> None:
    tmp = state_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh)
    os.replace(tmp, state_path)


def download(url: str, dest: str, threads: int = 8, max_seconds: Optional[float] = None,
             expected_sha256: Optional[str] = None) -> bool:
    dest = os.path.abspath(dest)
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    size, accept, final_url = probe(url)
    print(f"[probe] size={size/1048576:.1f} MB ranges={accept}", flush=True)

    if size <= 0 or not accept or threads <= 1:
        if size <= 0 and not accept:
            print("[info] server does not report size/ranges; using single stream", flush=True)
        return _single_stream(final_url, dest, size, expected_sha256, max_seconds)

    state_path = dest + ".state"
    part_dir = dest + ".parts"
    state = _load_state(state_path)
    if state is not None and (state.get("url") != final_url or state.get("size") != size
                              or state.get("threads") != threads):
        print("[info] previous partial download does not match this file; restarting", flush=True)
        _cleanup(part_dir, state_path)
        state = None
    if state is None:
        _cleanup(part_dir, state_path)
        _save_state(state_path, {"url": final_url, "size": size, "threads": threads})
    os.makedirs(part_dir, exist_ok=True)

    n = max(1, min(int(threads), 16))
    base = size // n
    ranges: List[Tuple[int, int]] = []
    for i in range(n):
        start = i * base
        end = size - 1 if i == n - 1 else (i + 1) * base - 1
        ranges.append((start, end))

    done = [0] * n
    lock = threading.Lock()
    stop = threading.Event()
    errors: List[str] = []
    no_ranges = threading.Event()

    for i, (start, end) in enumerate(ranges):
        part = os.path.join(part_dir, f"part_{i:02d}")
        expected_len = end - start + 1
        if os.path.exists(part):
            actual = os.path.getsize(part)
            if actual > expected_len:
                with open(part, "r+b") as fh:
                    fh.truncate(expected_len)
                actual = expected_len
            done[i] = actual

    def part_path(i: int) -> str:
        return os.path.join(part_dir, f"part_{i:02d}")

    def worker(i: int) -> None:
        start, end = ranges[i]
        expected_len = end - start + 1
        part = part_path(i)
        pos = start + done[i]
        if pos > end:
            return
        # Only append when the existing part is shorter than the range; if it
        # already exists with the right length we are done.
        if done[i] == expected_len:
            return
        mode = "ab" if os.path.exists(part) else "wb"
        attempts = 0
        while pos <= end and not stop.is_set():
            try:
                headers = {"Range": f"bytes={pos}-{end}"}
                with requests.get(final_url, headers=headers, stream=True, timeout=(15, 60)) as r:
                    if r.status_code == 200:
                        # Server ignored the Range header - do not corrupt parts.
                        no_ranges.set()
                        stop.set()
                        return
                    if r.status_code == 416 and pos > end:
                        return
                    if r.status_code != 206:
                        raise RuntimeError(f"HTTP {r.status_code}")
                    parsed = _parse_content_range(r.headers.get("content-range", ""))
                    if parsed and parsed[0] != pos:
                        raise RuntimeError(
                            f"server returned range starting at {parsed[0]}, expected {pos}"
                        )
                    if pos == start and done[i] == 0:
                        mode = "wb"
                    with open(part, mode) as fh:
                        mode = "ab"
                        for chunk in r.iter_content(CHUNK):
                            if stop.is_set():
                                return
                            if not chunk:
                                continue
                            remaining = end - pos + 1
                            if remaining <= 0:
                                break
                            if len(chunk) > remaining:
                                chunk = chunk[:remaining]
                            fh.write(chunk)
                            pos += len(chunk)
                            with lock:
                                done[i] = pos - start
                            if pos > end:
                                break
                attempts = 0
                if pos <= end:
                    raise RuntimeError("connection ended before the range completed")
            except NoRangeSupport:
                no_ranges.set()
                stop.set()
                return
            except Exception as exc:  # noqa: BLE001
                attempts += 1
                if attempts > 8:
                    with lock:
                        errors.append(f"part {i}: {exc}")
                    stop.set()
                    return
                time.sleep(min(2 * attempts, 8))

    t0 = time.time()
    workers = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(n)]
    for w in workers:
        w.start()

    last = 0.0
    max_seen = 0
    while any(w.is_alive() for w in workers):
        time.sleep(0.5)
        with lock:
            cur = sum(done)
        if cur != max_seen:
            # persist progress state occasionally so an interrupted run resumes cleanly
            max_seen = cur
        if max_seconds and time.time() - t0 > max_seconds:
            stop.set()
            break
        if time.time() - last > 5:
            last = time.time()
            rate = cur / max(time.time() - t0, 0.1) / 1048576
            print(f"[dl] {cur/1048576:.1f}/{size/1048576:.1f} MB  {rate:.2f} MB/s", flush=True)
    for w in workers:
        w.join(timeout=5)

    if no_ranges.is_set():
        print("[info] server ignored Range requests; falling back to single stream", flush=True)
        _cleanup(part_dir, state_path)
        return _single_stream(final_url, dest, size, expected_sha256, max_seconds)

    if stop.is_set() or errors or sum(done) < size:
        with lock:
            cur = sum(done)
        print(f"[partial] {cur/1048576:.1f} MB kept (resumable), errors={errors}", flush=True)
        return False

    # Assemble and verify before replacing the destination.
    tmp = dest + ".assembling"
    with open(tmp, "wb") as out:
        for i in range(n):
            with open(part_path(i), "rb") as fh:
                shutil.copyfileobj(fh, out, length=1024 * 1024 * 4)
    actual_size = os.path.getsize(tmp)
    if actual_size != size:
        print(f"[error] assembled size {actual_size} != expected {size}; keeping parts", flush=True)
        try:
            os.remove(tmp)
        except OSError:
            pass
        return False
    if expected_sha256:
        actual = sha256_of(tmp)
        if actual.lower() != expected_sha256.lower():
            print(
                f"[error] checksum mismatch: expected {expected_sha256.lower()}, got {actual}. "
                "Removing corrupt parts - re-run to download again.",
                flush=True,
            )
            try:
                os.remove(tmp)
            except OSError:
                pass
            _cleanup(part_dir, state_path)
            return False
        print(f"[ok] SHA-256 verified: {actual}", flush=True)
    os.replace(tmp, dest)
    _cleanup(part_dir, state_path)
    dt = time.time() - t0
    print(f"[done] {dest} {size/1048576:.1f} MB in {dt:.0f}s ({size/1048576/max(dt,1):.2f} MB/s)", flush=True)
    return True


def _parse_cli(argv: List[str]):
    positional: List[str] = []
    sha = None
    max_seconds = None
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == "--sha256":
            i += 1
            if i >= len(argv):
                raise SystemExit("--sha256 requires a value")
            sha = argv[i]
        elif arg == "--max-seconds":
            i += 1
            if i >= len(argv):
                raise SystemExit("--max-seconds requires a value")
            max_seconds = float(argv[i])
        elif arg.startswith("--sha256="):
            sha = arg.split("=", 1)[1]
        elif arg.startswith("--max-seconds="):
            max_seconds = float(arg.split("=", 1)[1])
        else:
            positional.append(arg)
        i += 1
    if len(positional) < 2:
        raise SystemExit("usage: pdownload.py <url> <dest> [threads] [--sha256 HEX] [--max-seconds N]")
    url, dest = positional[0], positional[1]
    threads = int(positional[2]) if len(positional) > 2 else 8
    return url, dest, threads, max_seconds, sha


if __name__ == "__main__":
    url, dest, threads, max_seconds, sha = _parse_cli(sys.argv[1:])
    ok = download(url, dest, threads, max_seconds=max_seconds, expected_sha256=sha)
    sys.exit(0 if ok else 1)
