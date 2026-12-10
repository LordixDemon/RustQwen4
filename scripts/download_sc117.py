#!/usr/bin/env python3
"""Cross-platform resumable parallel downloader for SC117 Qwen4-35B-A3B UD-Q8_K_XL + Vision + 1207 MTP-BF16.

Zero external dependencies (Python 3.9+ stdlib only). Works on Windows and Linux.
Usage:
    python scripts/download_sc117.py [target_dir]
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
        "url": "https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF/resolve/main/mmproj-BF16.gguf",
        "size": 902822144,
        "sha256": "db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e",
    },
    {
        "name": "mtp-Qwen4-35B-A3B-BF16.gguf",
        "url": "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/MTP/mtp-Qwen4-35B-A3B-BF16.gguf",
        "size": 3763559936,
        "sha256": "4e5f55ce1e550633125d821aa82f55a7f1223d7d19c57ad887f5ab453806a899",
    },
    {
        "name": "Qwen4-35B-A3B-abliterated-UD-Q8_K_XL-00002-of-00002.gguf",
        "url": "https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF/resolve/main/UD-Q8_K_XL/Qwen4-35B-A3B-abliterated-UD-Q8_K_XL-00002-of-00002.gguf",
        "size": 21760487616,
        "sha256": "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e",
    },
    {
        "name": "Qwen4-35B-A3B-abliterated-UD-Q8_K_XL-00001-of-00002.gguf",
        "url": "https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF/resolve/main/UD-Q8_K_XL/Qwen4-35B-A3B-abliterated-UD-Q8_K_XL-00001-of-00002.gguf",
        "size": 40530169952,
        "sha256": "547cc05a95fef0ba62db3e4fb516025509f27e09ee9f6f86fd031a3841ecd967",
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


def download_file(out_dir, spec):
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
    out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(repo_root, "models", "sc117-ud-q8-k-xl")
    os.makedirs(out_dir, exist_ok=True)
    t_all = time.time()
    for spec in FILES:
        download_file(out_dir, spec)
    print(f"=== ALL 4 FILES DOWNLOADED & SHA-256 VERIFIED in {time.time() - t_all:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
