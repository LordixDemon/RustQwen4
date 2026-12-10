#!/usr/bin/env python3
"""Cross-platform resumable parallel downloader for Qwen4-35B-A3B-Unbound v1.2 Q8_0 + Vision BF16.

Notes:
- Embedded 1207 MTP (blk.40) is already inside Shard-1 (Qwen4-35B-A3B-Unbound-Q8_0-00001-of-00002.gguf).
- Shard-2 (PLE/Engram, 20.27 GiB) is byte-identical to stock / SC117 Q8_0 PLE; if an identical
  verified file already exists in sibling models/ directories on the same filesystem, this script
  creates a zero-copy hardlink (0 extra disk space, 0 network traffic), otherwise downloads it cleanly.

Zero external dependencies (Python 3.9+ stdlib only). Works on Windows and Linux.
Usage:
    python scripts/download_unbound.py [target_dir]
"""
import concurrent.futures
import hashlib
import json
import os
import sys
import threading
import time
import urllib.request

CHUNK_SIZE = 32 * 1024 * 1024  # 32 MiB per chunk
WORKERS = 8

FILES = [
    {
        "name": "mmproj-BF16.gguf",
        "url": "https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-GGUF/resolve/main/mmproj-BF16.gguf",
        "size": 902822592,
        "sha256": "0b6ddbf8bf4aa1ed9534457cd2cb694b16bea0914410e41c454dc6938018237e",
    },
    {
        "name": "Qwen4-35B-A3B-Unbound-Q8_0-00002-of-00002.gguf",
        "url": "https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-GGUF/resolve/main/Q8_0/Qwen4-35B-A3B-Unbound-Q8_0-00002-of-00002.gguf",
        "size": 21760487616,
        "sha256": "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e",
        "allow_hardlink_reuse": True,
    },
    {
        "name": "Qwen4-35B-A3B-Unbound-Q8_0-00001-of-00002.gguf",
        "url": "https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-GGUF/resolve/main/Q8_0/Qwen4-35B-A3B-Unbound-Q8_0-00001-of-00002.gguf",
        "size": 38232743872,
        "sha256": "58df3f449eefddd513b383073720fd9781a3e61e78736a450ef66995537f0f50",
    },
]


def verify_sha256(path, expected):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(16 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    got = h.hexdigest()
    return got == expected, got


def try_hardlink_sibling(models_root, dst, total, expected_sha):
    """Search sibling model directories for a byte-identical file and create a zero-copy hardlink."""
    if not os.path.isdir(models_root):
        return False
    dst_abs = os.path.abspath(dst)
    for root, _dirs, files in os.walk(models_root):
        for fname in files:
            if not fname.endswith(".gguf"):
                continue
            cand = os.path.abspath(os.path.join(root, fname))
            if cand == dst_abs:
                continue
            try:
                if os.path.getsize(cand) != total:
                    continue
            except OSError:
                continue
            print(
                f"[REUSE] Found size-matched candidate {cand} ({total / (1024**3):.2f} GiB), verifying SHA-256...",
                flush=True,
            )
            ok, got = verify_sha256(cand, expected_sha)
            if not ok:
                print(f"[REUSE] Candidate SHA-256 differs ({got[:12]}...), skipping.", flush=True)
                continue
            try:
                os.link(cand, dst)
                print(f"[LINK]  Hardlinked {os.path.basename(dst)} -> {cand} (0 extra bytes!)", flush=True)
                return True
            except OSError as e:
                print(f"[WARN]  Hardlink failed ({e}); will download instead.", flush=True)
                return False
    return False


def download_file(models_root, out_dir, spec):
    name = spec["name"]
    url = spec["url"]
    total = spec["size"]
    expected_sha = spec["sha256"]
    dst = os.path.join(out_dir, name)
    part = dst + ".part"
    state_path = dst + ".state.json"

    if os.path.exists(dst) and os.path.getsize(dst) == total:
        print(f"[SKIP] {name} already exists ({total / (1024**3):.2f} GiB), verifying SHA-256...", flush=True)
        ok, got = verify_sha256(dst, expected_sha)
        if ok:
            print(f"[OK]   {name} SHA-256 verified.", flush=True)
            return
        print(f"[WARN] {name} SHA-256 mismatch ({got}), re-downloading.", flush=True)
        os.remove(dst)

    if spec.get("allow_hardlink_reuse") and try_hardlink_sibling(models_root, dst, total, expected_sha):
        return

    n_chunks = (total + CHUNK_SIZE - 1) // CHUNK_SIZE
    done_chunks = set()
    if os.path.exists(part) and os.path.exists(state_path):
        try:
            with open(state_path, "r") as f:
                st = json.load(f)
            if st.get("size") == total and st.get("chunk_size") == CHUNK_SIZE:
                done_chunks = set(st.get("done", []))
        except Exception:
            done_chunks = set()

    if not os.path.exists(part) or os.path.getsize(part) != total:
        with open(part, "wb") as f:
            f.truncate(total)
        done_chunks = set()

    pending = [i for i in range(n_chunks) if i not in done_chunks]
    already_bytes = sum(min(CHUNK_SIZE, total - i * CHUNK_SIZE) for i in done_chunks)
    print(
        f"[START] {name}: {total / (1024**3):.2f} GiB ({n_chunks} chunks, {len(done_chunks)} cached, {len(pending)} left)",
        flush=True,
    )

    lock = threading.Lock()
    bytes_done = [already_bytes]
    t0 = time.time()
    t_last = [t0]
    bytes_since_t0 = [0]

    def save_state():
        tmp = state_path + ".tmp"
        with open(tmp, "w") as sf:
            json.dump({"size": total, "chunk_size": CHUNK_SIZE, "done": sorted(done_chunks)}, sf)
        os.replace(tmp, state_path)

    def fetch_chunk(idx):
        start = idx * CHUNK_SIZE
        end = min(start + CHUNK_SIZE, total) - 1
        expected_len = end - start + 1
        for attempt in range(1, 8):
            try:
                req = urllib.request.Request(
                    url,
                    headers={"Range": f"bytes={start}-{end}", "User-Agent": "RustQwen4-Downloader/1.0"},
                )
                with urllib.request.urlopen(req, timeout=60) as resp:
                    if resp.status not in (200, 206):
                        raise RuntimeError(f"HTTP {resp.status}")
                    buf = bytearray()
                    while len(buf) < expected_len:
                        piece = resp.read(min(1024 * 1024, expected_len - len(buf)))
                        if not piece:
                            break
                        buf.extend(piece)
                    if len(buf) != expected_len:
                        raise RuntimeError(f"short read {len(buf)} != {expected_len}")
                with lock:
                    with open(part, "r+b") as f:
                        f.seek(start)
                        f.write(buf)
                    done_chunks.add(idx)
                    bytes_done[0] += expected_len
                    bytes_since_t0[0] += expected_len
                    if len(done_chunks) % 4 == 0 or len(done_chunks) == n_chunks:
                        save_state()
                    now = time.time()
                    if now - t_last[0] >= 5.0 or len(done_chunks) == n_chunks:
                        dt = max(now - t0, 1e-3)
                        mbps = bytes_since_t0[0] / (1024 * 1024) / dt
                        pct = 100.0 * bytes_done[0] / total
                        rem_s = (total - bytes_done[0]) / max(bytes_since_t0[0] / dt, 1.0)
                        print(
                            f"  [{name}] {pct:5.1f}%  {bytes_done[0]/(1024**3):5.2f}/{total/(1024**3):.2f} GiB  {mbps:6.1f} MiB/s  ETA {rem_s:5.0f}s",
                            flush=True,
                        )
                        t_last[0] = now
                return
            except Exception as e:
                if attempt == 7:
                    raise RuntimeError(f"chunk {idx} failed after 7 tries: {e}") from e
                time.sleep(min(2 * attempt, 15))

    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = [ex.submit(fetch_chunk, i) for i in pending]
        for fut in concurrent.futures.as_completed(futs):
            fut.result()

    print(f"[HASH]  {name} verifying SHA-256...", flush=True)
    ok, got = verify_sha256(part, expected_sha)
    if not ok:
        raise RuntimeError(f"SHA-256 mismatch for {name}: got {got}, expected {expected_sha}")
    os.replace(part, dst)
    if os.path.exists(state_path):
        os.remove(state_path)
    print(f"[DONE]  {name} verified OK! ({total / (1024**3):.2f} GiB)", flush=True)


def main():
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    models_root = os.path.join(repo_root, "models")
    out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(models_root, "unbound-v1.2-q8")
    os.makedirs(out_dir, exist_ok=True)
    t_all = time.time()
    for spec in FILES:
        download_file(models_root, out_dir, spec)
    print(f"=== ALL 3 FILES READY & SHA-256 VERIFIED in {time.time() - t_all:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
