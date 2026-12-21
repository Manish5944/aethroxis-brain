"""
Fast parallel range downloader with resume (no external dependencies).

Usage:
    python pdownload.py <url> <dest> [threads]
"""
import os
import sys
import threading
import time
import requests

CHUNK = 1024 * 256


def probe(url):
    r = requests.head(url, allow_redirects=True, timeout=30)
    r.raise_for_status()
    size = int(r.headers.get("content-length", 0))
    accept = r.headers.get("accept-ranges", "")
    return size, accept, r.url


def download(url, dest, threads=8, max_seconds=None):
    size, accept, final_url = probe(url)
    print(f"[probe] size={size/1048576:.1f} MB ranges={accept}", flush=True)
    if size == 0:
        raise RuntimeError("server did not report content-length")

    state_path = dest + ".state"
    part_dir = dest + ".parts"
    os.makedirs(part_dir, exist_ok=True)

    # split into N contiguous ranges aligned across runs
    n = threads
    base = size // n
    ranges = []
    for i in range(n):
        start = i * base
        end = size - 1 if i == n - 1 else (i + 1) * base - 1
        ranges.append((start, end))

    done = [0] * n
    lock = threading.Lock()
    stop = threading.Event()
    errors = []

    def have(part):
        return os.path.exists(part) and os.path.getsize(part) > 0

    for i, (start, end) in enumerate(ranges):
        part = os.path.join(part_dir, f"part_{i:02d}")
        if have(part) and os.path.getsize(part) <= end - start + 1:
            done[i] = os.path.getsize(part)

    def worker(i):
        start, end = ranges[i]
        part = os.path.join(part_dir, f"part_{i:02d}")
        pos = start + done[i]
        attempts = 0
        while pos <= end and not stop.is_set():
            try:
                headers = {"Range": f"bytes={pos}-{end}"}
                with requests.get(final_url, headers=headers, stream=True, timeout=60) as r:
                    if r.status_code not in (200, 206):
                        raise RuntimeError(f"HTTP {r.status_code}")
                    with open(part, "ab") as f:
                        for chunk in r.iter_content(CHUNK):
                            if stop.is_set():
                                return
                            if chunk:
                                f.write(chunk)
                                pos += len(chunk)
                                with lock:
                                    done[i] += len(chunk)
                attempts = 0
            except Exception as exc:  # noqa: BLE001
                attempts += 1
                if attempts > 8:
                    errors.append(f"part {i}: {exc}")
                    return
                time.sleep(2)

    t0 = time.time()
    workers = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(n)]
    for w in workers:
        w.start()

    last = 0.0
    while any(w.is_alive() for w in workers):
        time.sleep(1.0)
        with lock:
            cur = sum(done)
        if max_seconds and time.time() - t0 > max_seconds:
            stop.set()
            break
        if time.time() - last > 5:
            last = time.time()
            rate = cur / max(time.time() - t0, 0.1) / 1048576
            print(f"[dl] {cur/1048576:.1f}/{size/1048576:.1f} MB  {rate:.2f} MB/s", flush=True)

    if stop.is_set() or errors or sum(done) < size:
        with lock:
            cur = sum(done)
        print(f"[partial] {cur/1048576:.1f} MB kept (resumable), errors={errors}", flush=True)
        return False

    # assemble
    tmp = dest + ".assembling"
    with open(tmp, "wb") as out:
        for i in range(n):
            with open(os.path.join(part_dir, f"part_{i:02d}"), "rb") as f:
                while True:
                    b = f.read(1024 * 1024 * 4)
                    if not b:
                        break
                    out.write(b)
    os.replace(tmp, dest)
    for i in range(n):
        try:
            os.remove(os.path.join(part_dir, f"part_{i:02d}"))
        except OSError:
            pass
    try:
        os.rmdir(part_dir)
    except OSError:
        pass
    dt = time.time() - t0
    print(f"[done] {dest} {size/1048576:.1f} MB in {dt:.0f}s ({size/1048576/max(dt,1):.2f} MB/s)", flush=True)
    return True


if __name__ == "__main__":
    url = sys.argv[1]
    dest = sys.argv[2]
    threads = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    ok = download(url, dest, threads)
    sys.exit(0 if ok else 1)
