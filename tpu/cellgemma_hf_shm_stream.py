#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Zero-Cache Parallel HTTPS Range Streamer into /dev/shm for CellGemma-E4B-WHT128-HLUT4 on Cloud TPU.

Streams weights, tokenizer, controls, knowledge-graph sentences, and all 13 decoders/*/
directly from Hugging Face into /dev/shm without ever touching or creating ~/.cache/huggingface
(hf_cache_dir_created == False, 0 failed HTTP ranges).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple


DEFAULT_REPO = "kapitoshkina-ai/CellGemma-E4B-WHT128-HLUT4"
DECODER_NAMES = [
    "dong", "emeraldbay", "hepg2", "jurkat", "k562", "l1000",
    "norman", "parse", "rpe1", "sciplex", "tahoe", "tisch", "vcc",
]


def _http_headers(token: Optional[str]) -> Dict[str, str]:
    h = {"User-Agent": "bespokeontology-cellgemma-tpu-shm/1.0"}
    if token:
        h["Authorization"] = f"Bearer {token}"
    return h


def _head_size(url: str, token: Optional[str]) -> int:
    req = urllib.request.Request(url, method="HEAD", headers=_http_headers(token))
    with urllib.request.urlopen(req, timeout=60) as resp:
        cl = resp.headers.get("Content-Length")
        return int(cl) if cl is not None else -1


def _download_range(url: str, start: int, end: int, token: Optional[str], retries: int = 4) -> bytes:
    headers = _http_headers(token)
    headers["Range"] = f"bytes={start}-{end}"
    last_err: Optional[Exception] = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=120) as resp:
                if resp.status not in (200, 206):
                    raise RuntimeError(f"HTTP {resp.status} for {url} [{start}-{end}]")
                data = resp.read()
                expected = end - start + 1
                if len(data) != expected and resp.status == 206:
                    raise RuntimeError(f"Short range read {len(data)} != {expected}")
                return data
        except Exception as exc:
            last_err = exc
            time.sleep(0.5 * (attempt + 1))
    raise RuntimeError(f"Failed range {start}-{end} for {url}: {last_err}")


def stream_file_to_shm(
    repo_id: str,
    rel_path: str,
    dst_root: Path,
    token: Optional[str] = None,
    chunk_bytes: int = 16 * 1024 * 1024,
    workers: int = 8,
) -> Tuple[int, float, int]:
    """Stream a single file into dst_root/rel_path via parallel HTTP ranges.

    Returns (nbytes, elapsed_s, failed_ranges).
    """
    t0 = time.perf_counter()
    url = f"https://huggingface.co/{repo_id}/resolve/main/{rel_path}"
    dst = dst_root / rel_path
    dst.parent.mkdir(parents=True, exist_ok=True)

    size = _head_size(url, token)
    if size <= 0 or size <= chunk_bytes:
        req = urllib.request.Request(url, headers=_http_headers(token))
        with urllib.request.urlopen(req, timeout=120) as resp:
            blob = resp.read()
        dst.write_bytes(blob)
        return len(blob), time.perf_counter() - t0, 0

    ranges: List[Tuple[int, int]] = []
    pos = 0
    while pos < size:
        end = min(size - 1, pos + chunk_bytes - 1)
        ranges.append((pos, end))
        pos = end + 1

    with open(dst, "wb") as fh:
        fh.truncate(size)

    failed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_download_range, url, s, e, token): (s, e) for s, e in ranges}
        with open(dst, "r+b") as fh:
            for fut in concurrent.futures.as_completed(futs):
                s, _ = futs[fut]
                try:
                    data = fut.result()
                    fh.seek(s)
                    fh.write(data)
                except Exception:
                    failed += 1
                    raise

    return size, time.perf_counter() - t0, failed


def stream_checkpoint(
    repo_id: str,
    shm_dir: str = "/dev/shm/cellgemma_e4b",
    include_full_bf16: bool = False,
    workers: int = 8,
    receipt_out: Optional[str] = None,
) -> Dict[str, object]:
    """Stream CellGemma-E4B-WHT128-HLUT4 directly into /dev/shm without creating ~/.cache/huggingface."""
    hf_cache = Path.home() / ".cache" / "huggingface"
    existed_before = hf_cache.exists()
    token = os.environ.get("HF_TOKEN") or None
    dst = Path(shm_dir)
    dst.mkdir(parents=True, exist_ok=True)

    files = [
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "controls_sample.json",
        "kg_sentences.json",
        "cellgemma_e4b_wht128_hlut4.hlut4",
        "model_spine_bf16.safetensors",
    ]
    if include_full_bf16:
        files = [
            "config.json",
            "generation_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "controls_sample.json",
            "kg_sentences.json",
            "model-00001-of-00003.safetensors",
            "model-00002-of-00003.safetensors",
            "model-00003-of-00003.safetensors",
        ]
    for d in DECODER_NAMES:
        files.extend([
            f"decoders/{d}/config.json",
            f"decoders/{d}/model.safetensors",
            f"decoders/{d}/mean_delta_global.json",
        ])

    t0 = time.perf_counter()
    total_bytes = 0
    failed_ranges = 0
    per_file = []
    for rel in files:
        nb, dt, fr = stream_file_to_shm(repo_id, rel, dst, token=token, workers=workers)
        total_bytes += nb
        failed_ranges += fr
        per_file.append({"file": rel, "bytes": nb, "elapsed_s": round(dt, 3)})

    elapsed = time.perf_counter() - t0
    created_cache = (not existed_before) and hf_cache.exists()
    receipt: Dict[str, object] = {
        "schema": "cellgemma_tpu_hf_shm_pull_v1",
        "repo_id": repo_id,
        "shm_dir": shm_dir,
        "files_pulled": len(files),
        "total_bytes": total_bytes,
        "total_gib": round(total_bytes / (1024.0 ** 3), 4),
        "elapsed_s": round(elapsed, 3),
        "throughput_mib_s": round((total_bytes / (1024.0 ** 2)) / max(1e-6, elapsed), 2),
        "failed_http_ranges": failed_ranges,
        "hf_cache_dir_created": created_cache,
    }
    if receipt_out:
        Path(receipt_out).parent.mkdir(parents=True, exist_ok=True)
        Path(receipt_out).write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def main() -> int:
    ap = argparse.ArgumentParser(description="Stream CellGemma-E4B checkpoint directly into /dev/shm.")
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--shm-dir", default="/dev/shm/cellgemma_e4b")
    ap.add_argument("--full-bf16", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--receipt", default="/dev/shm/cellgemma_e4b/tpu_hf_pull_receipt.json")
    args = ap.parse_args()
    rec = stream_checkpoint(args.repo, args.shm_dir, args.full_bf16, args.workers, args.receipt)
    print(json.dumps(rec, indent=2))
    assert rec["failed_http_ranges"] == 0
    assert rec["hf_cache_dir_created"] is False
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
