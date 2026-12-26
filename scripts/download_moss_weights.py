"""Resumable 20-thread chunked downloader for Comfy-Org/MOSS-Image weights into D:\\moss-image-cache\\models.
Uses urllib.request (avoids httpx2 SSL EOF issues on Windows proxies) with automatic 8 MB chunk resume.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import time
import urllib.request

HF_BASES = [
    os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/") + "/Comfy-Org/MOSS-Image/resolve/main",
    "https://hf-mirror.com/Comfy-Org/MOSS-Image/resolve/main",
]
DEFAULT_DIR = Path(os.environ.get("MOSS_CACHE_DIR", r"D:\moss-image-cache")) / "models"
UA = "moss-image-intel-xpu/0.1"


def _resolve_url(rel: str) -> tuple[str, int]:
    last_err: Exception | None = None
    for base in HF_BASES:
        url = f"{base}/{rel}"
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, headers={"Range": "bytes=0-0", "User-Agent": UA})
                with urllib.request.urlopen(req, timeout=25) as resp:
                    cr = resp.headers.get("Content-Range", "")
                    if "/" in cr:
                        return url, int(cr.split("/")[-1])
                    cl = resp.headers.get("Content-Length")
                    if cl:
                        return url, int(cl)
            except Exception as exc:
                last_err = exc
                time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed to resolve {rel}: {last_err}")


def _fetch_range(url: str, start: int, end: int, retries: int = 6, timeout: int = 45) -> bytes:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}", "User-Agent": UA})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
            if len(data) == (end - start + 1):
                return data
        except Exception as exc:
            if attempt == retries - 1:
                raise RuntimeError(f"Range {start}-{end} failed: {exc}") from exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Short read on {start}-{end}")


def download_parallel(rel: str, dest: Path, *, workers: int = 16, chunk_mb: int = 8) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    url, total = _resolve_url(rel)
    if dest.exists() and dest.stat().st_size == total:
        print(f"[download] Already complete: {dest} ({total / 1e9:.2f} GB)", flush=True)
        return dest

    part = Path(str(dest) + ".part")
    state = Path(str(dest) + ".state.json")
    chunk_size = chunk_mb * 1024 * 1024
    num_chunks = (total + chunk_size - 1) // chunk_size
    done: set[int] = set()
    if part.exists() and state.exists():
        try:
            st = json.loads(state.read_text(encoding="utf-8"))
            if st.get("total") == total and st.get("chunk_size") == chunk_size:
                done = set(st.get("done", []))
        except Exception:
            done = set()

    if not part.exists() or part.stat().st_size != total:
        with open(part, "wb") as f:
            f.seek(total - 1)
            f.write(b"\x00")
        done = set()

    rem = [i for i in range(num_chunks) if i not in done]
    print(f"[download] {dest.name}: {total / 1e9:.2f} GB ({len(done)}/{num_chunks} cached, {len(rem)} left, {workers}t) from {url.split('/Comfy-Org')[0]}", flush=True)

    t0 = time.perf_counter()
    bytes_new = 0
    last_log = t0
    with open(part, "r+b") as fh, ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {}
        for cid in rem:
            s = cid * chunk_size
            e = min(total - 1, s + chunk_size - 1)
            futs[pool.submit(_fetch_range, url, s, e)] = (cid, s, e)
        for fut in as_completed(futs):
            cid, s, e = futs[fut]
            buf = fut.result()
            fh.seek(s)
            fh.write(buf)
            done.add(cid)
            bytes_new += len(buf)
            now = time.perf_counter()
            if len(done) % 16 == 0 or (now - last_log) >= 15.0 or len(done) == num_chunks:
                fh.flush()
                state.write_text(json.dumps({"total": total, "chunk_size": chunk_size, "done": sorted(done)}), encoding="utf-8")
                pct = 100.0 * len(done) / num_chunks
                mb_s = (bytes_new / 1e6) / max(now - t0, 1e-3)
                print(f"  {dest.name}: {pct:5.1f}% ({len(done)}/{num_chunks}) | {mb_s:.1f} MB/s", flush=True)
                last_log = now

    if part.exists():
        if dest.exists():
            dest.unlink()
        part.rename(dest)
    if state.exists():
        state.unlink()
    print(f"[download] DONE: {dest} ({total / 1e9:.2f} GB in {time.perf_counter() - t0:.1f}s)", flush=True)
    return dest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dit", choices=["sft_int8", "base_int8", "sft_bf16"], default="sft_int8")
    parser.add_argument("--te", choices=["int8", "w4a8", "none"], default="int8")
    parser.add_argument("--vae", choices=["small", "full"], default="small")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--out", type=Path, default=DEFAULT_DIR)
    args = parser.parse_args()

    dit_map = {
        "sft_int8": "diffusion_models/moss_image_sft_int8_convrot.safetensors",
        "base_int8": "diffusion_models/moss_image_base_int8_convrot.safetensors",
        "sft_bf16": "diffusion_models/moss_image_sft_bf16.safetensors",
    }
    files = [dit_map[args.dit]]
    if args.te == "int8":
        files.append("text_encoders/qwen3.5_9b_int8_convrot.safetensors")
    elif args.te == "w4a8":
        files.append("text_encoders/qwen3.5_9b_w4a8_gptq.safetensors")
    files.append("vae/flux2-vae_small.safetensors" if args.vae == "small" else "vae/flux2-vae.safetensors")

    for rel in files:
        download_parallel(rel, args.out / rel, workers=args.workers)


if __name__ == "__main__":
    main()
