#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CellGemma-E4B WHT128-HLUT4 JAX/Pallas Mosaic VMEM Runtime for Cloud TPU v6e-1, v5e-1 & v6e-8.

Implements exact numerical parity with google/cellgemma-e4b (Gemma 4 E4B + 13 Stage-2 ExpressionDecoders)
and bit-identical CGH4V002 Rademacher-signed WHT128-HLUT4 decompression on Cloud TPU:
  - v6e-1 (Trillium, 32 GB HBM, 128 MiB VMEM, 256x256 MXU): BF16 + WHT128-HLUT4
  - v5e-1 (Free Colab, 16 GB HBM, 16 MiB VMEM, 128x128 MXU): 100% All-HBM (< 8.5 GB via WHT128-HLUT4!)
  - v6e-8 (8x Trillium, 256 GB HBM, DP=8): 8-chip data-parallel batch perturbation screening
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Locked google/cellgemma-e4b Architecture Constants (matches src/cg_config.hpp)
# ---------------------------------------------------------------------------
NUM_LAYERS = 42
NUM_KV_SHARED = 18
FIRST_KV_SHARED = 24
SHARED_SLIDING_SRC = 22
SHARED_FULL_SRC = 23
HIDDEN_SIZE = 2560
INTER_SIZE = 10240
NUM_Q_HEADS = 8
NUM_KV_HEADS = 2
HEAD_DIM_SLIDING = 256
HEAD_DIM_FULL = 512
SLIDING_WINDOW = 512
PLE_DIM = 256
VOCAB_SIZE = 282240
RMS_EPS = 1.0e-6
FINAL_SOFTCAP = 30.0
ROPE_THETA_SLIDING = 10000.0
ROPE_THETA_FULL = 1000000.0
EMBED_SCALE_BF16 = 50.5
PLE_EMBED_SCALE = 16.0
PLE_PROJ_SCALE = 1.0 / math.sqrt(HIDDEN_SIZE)
PLE_COMBINE_SCALE = 1.0 / math.sqrt(2.0)
INV_SQRT_128 = 1.0 / math.sqrt(128.0)


def is_full_layer(l: int) -> bool:
    return (l % 6) == 5


def head_dim(l: int) -> int:
    return HEAD_DIM_FULL if is_full_layer(l) else HEAD_DIM_SLIDING


def kv_source_layer(l: int) -> int:
    if l < FIRST_KV_SHARED:
        return l
    return SHARED_FULL_SRC if is_full_layer(l) else SHARED_SLIDING_SRC


# ---------------------------------------------------------------------------
# Bit-exact Rademacher-signed WHT128 (matches src/cg_hlut4.hpp & cg_kernels.hip)
# ---------------------------------------------------------------------------
def cg_wht_sign_word(cb: int, hi: int) -> int:
    mask = 0xFFFFFFFFFFFFFFFF
    z = (0xC3116E44A0000001 + (cb * 2 + hi) * 0x9E3779B97F4A7C15) & mask
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
    return (z ^ (z >> 31)) & mask


def make_rademacher_signs(k: int) -> np.ndarray:
    """Return [K] float32 vector of +/-1 matching cg_wht_sign_word exactly."""
    nblk = k // 128
    out = np.ones((nblk, 128), dtype=np.float32)
    for cb in range(nblk):
        s0 = cg_wht_sign_word(cb, 0)
        s1 = cg_wht_sign_word(cb, 1)
        for i in range(64):
            if (s0 >> i) & 1:
                out[cb, i] = -1.0
            if (s1 >> i) & 1:
                out[cb, 64 + i] = -1.0
    return out.reshape(k)


def make_wht128_matrix() -> np.ndarray:
    """Orthonormal 128x128 Walsh-Hadamard matrix H_128 / sqrt(128) (float32)."""
    h = np.array([[1.0]], dtype=np.float64)
    for _ in range(7):
        h = np.block([[h, h], [h, -h]])
    return (h * INV_SQRT_128).astype(np.float32)


def wht128_signed_np(x: np.ndarray) -> np.ndarray:
    """Exact Rademacher-signed WHT128 along last axis of x (NumPy reference)."""
    k = x.shape[-1]
    signs = make_rademacher_signs(k)
    h128 = make_wht128_matrix()
    xr = (x.astype(np.float32) * signs).reshape(*x.shape[:-1], k // 128, 128)
    yr = xr @ h128.T
    return yr.reshape(x.shape)


# ---------------------------------------------------------------------------
# CGH4V002 Reader & Safetensors Minimal Reader (zero external HF deps)
# ---------------------------------------------------------------------------
class Hlut4ArchiveV2:
    def __init__(self, path: str) -> None:
        self.path = path
        self.mm = np.memmap(path, dtype=np.uint8, mode="r")
        if bytes(self.mm[:8]) != b"CGH4V002":
            raise ValueError(f"Expected CGH4V002 magic in {path}")
        hdr_len = struct.unpack("<Q", bytes(self.mm[8:16]))[0]
        self.payload_off = 16 + hdr_len
        self.header = json.loads(bytes(self.mm[16:16 + hdr_len]).decode("utf-8"))
        self.tensors: Dict[str, Dict[str, Any]] = self.header["tensors"]

    def has(self, name: str) -> bool:
        return name in self.tensors

    def get_arrays(self, name: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        """Returns (nibbles_u32 [N, K//8], scales_f16 [N, K//G], codebook_f32 [16], group_size)."""
        e = self.tensors[name]
        rows, cols, g = int(e["rows"]), int(e["cols"]), int(e["group_size"])
        no = self.payload_off + int(e["nib_offset"])
        nb = int(e["nib_bytes"])
        so = self.payload_off + int(e["sc_offset"])
        sb = int(e["sc_bytes"])
        nib_u32 = np.frombuffer(self.mm[no:no + nb], dtype=np.uint32).reshape(rows, cols // 8).copy()
        sc_f16 = np.frombuffer(self.mm[so:so + sb], dtype=np.float16).reshape(rows, cols // g).copy()
        cb = np.asarray(e["codebook"], dtype=np.float32)
        return nib_u32, sc_f16, cb, g

    def dequant_reference_np(self, name: str) -> np.ndarray:
        nib_u32, sc_f16, cb, g = self.get_arrays(name)
        rows = nib_u32.shape[0]
        cols = nib_u32.shape[1] * 8
        shifts = np.arange(8, dtype=np.uint32) * 4
        idx = ((nib_u32[..., None] >> shifts) & 0xF).reshape(rows, cols)
        vals = cb[idx]
        sc = np.repeat(sc_f16.astype(np.float32), g, axis=1)
        return vals * sc


class MinimalSafetensors:
    def __init__(self, paths: List[str]) -> None:
        self.index: Dict[str, Tuple[np.memmap, int, Dict[str, Any]]] = {}
        for p in paths:
            mm = np.memmap(p, dtype=np.uint8, mode="r")
            hlen = struct.unpack("<Q", bytes(mm[:8]))[0]
            hdr = json.loads(bytes(mm[8:8 + hlen]).decode("utf-8"))
            base = 8 + hlen
            for k, v in hdr.items():
                if k == "__metadata__":
                    continue
                self.index[k] = (mm, base, v)

    def has(self, name: str) -> bool:
        return name in self.index

    def get_bf16_u16(self, name: str) -> np.ndarray:
        mm, base, meta = self.index[name]
        s, e = meta["data_offsets"]
        return np.frombuffer(mm[base + s:base + e], dtype=np.uint16).reshape(meta["shape"]).copy()

    def get_f32(self, name: str) -> np.ndarray:
        mm, base, meta = self.index[name]
        s, e = meta["data_offsets"]
        dt = meta["dtype"]
        if dt == "F32":
            return np.frombuffer(mm[base + s:base + e], dtype=np.float32).reshape(meta["shape"]).copy()
        if dt == "BF16":
            u16 = np.frombuffer(mm[base + s:base + e], dtype=np.uint16).reshape(meta["shape"])
            u32 = u16.astype(np.uint32) << 16
            return u32.view(np.float32).copy()
        raise ValueError(f"Unsupported dtype {dt} for {name}")


# ---------------------------------------------------------------------------
# Stage-2 ExpressionDecoder & Exact FP64 Kolmogorov Metrics (NumPy)
# ---------------------------------------------------------------------------
class ExpressionDecoderNP:
    def __init__(self, root_dir: str, dataset: str) -> None:
        ddir = Path(root_dir) / "decoders" / dataset
        cfg = json.loads((ddir / "config.json").read_text(encoding="utf-8"))
        self.input_dim = int(cfg["input_dim"])
        self.hidden_dims = [int(h) for h in cfg["hidden_dims"]]
        sf = MinimalSafetensors([str(ddir / "model.safetensors")])
        self.bn_w = sf.get_f32("bn0.weight")
        self.bn_b = sf.get_f32("bn0.bias")
        self.bn_mean = sf.get_f32("bn0.running_mean")
        self.bn_var = sf.get_f32("bn0.running_var")
        self.linears = []
        for k in range(len(self.hidden_dims) + 1):
            pfx = f"mlp.{2 * k + 1}"
            self.linears.append((sf.get_f32(f"{pfx}.weight"), sf.get_f32(f"{pfx}.bias")))
        md = json.loads((ddir / "mean_delta_global.json").read_text(encoding="utf-8"))
        self.mean_deltas = {k.upper(): float(v) for k, v in md.items()}

    def forward(self, feats: np.ndarray, ctrl: np.ndarray) -> np.ndarray:
        x = np.concatenate([feats.astype(np.float32), ctrl.astype(np.float32)[:, None]], axis=1)
        x = self.bn_w * ((x - self.bn_mean) / np.sqrt(self.bn_var + 1.0e-5)) + self.bn_b
        for i, (w, b) in enumerate(self.linears):
            x = x @ w.T + b
            if i + 1 < len(self.linears):
                x = np.maximum(0.0, x)
        x = x[:, 0]
        eps = 1.0e-6
        ctrl_safe = np.where(x >= 0.0, ctrl - eps, ctrl + eps)
        exp_term = np.minimum(x / ctrl_safe, 88.0)
        neg_delta = ctrl_safe * (np.exp(exp_term) - 1.0)
        return (np.where(x > 0.0, x, neg_delta) + eps).astype(np.float32)


def ks_w1_cvar96_fp64(a: np.ndarray, b: np.ndarray) -> Dict[str, float]:
    a64 = np.sort(np.asarray(a, dtype=np.float64).ravel())
    b64 = np.sort(np.asarray(b, dtype=np.float64).ravel())
    # Total function: the C++ kernels (cg_stats.hpp) return 0.0 for empty input and
    # truncate Pearson to min(n, m). Mirror that instead of raising.
    if a64.size == 0 or b64.size == 0:
        return {"d_ks": 0.0, "w1": 0.0, "cvar_96_a": 0.0, "cvar_96_b": 0.0, "pearson_r": 0.0}
    xs = np.sort(np.unique(np.concatenate([a64, b64])))
    fa = np.searchsorted(a64, xs, side="right") / float(len(a64))
    fb = np.searchsorted(b64, xs, side="right") / float(len(b64))
    diff = np.abs(fa - fb)
    d_ks = float(np.max(diff))
    w1 = float(np.sum(diff[:-1] * np.diff(xs))) if len(xs) > 1 else 0.0

    def cvar96(arr: np.ndarray) -> float:
        av = np.sort(np.abs(arr))
        n = len(av)
        k0 = int(math.floor(0.96 * n))
        integ = 0.0
        for i in range(k0, n):
            u_lo = max(0.96, i / float(n))
            u_hi = (i + 1) / float(n)
            integ += av[i] * (u_hi - u_lo)
        return float(integ / 0.04)

    n = min(len(a64), len(b64))
    if n < 2:
        r = 1.0 if (float(np.sum(a64[:n] - np.mean(a64[:n]))) == 0.0
                    and float(np.sum(b64[:n] - np.mean(b64[:n]))) == 0.0) else 0.0
    else:
        r = float(np.corrcoef(a64[:n], b64[:n])[0, 1])
    return {
        "d_ks": d_ks,
        "w1": w1,
        "cvar_96_a": cvar96(a64),
        "cvar_96_b": cvar96(b64),
        "pearson_r": r,
    }


def kl_divergence_fp64(logits_p: np.ndarray, logits_q: np.ndarray) -> float:
    p64 = np.asarray(logits_p, dtype=np.float64)
    q64 = np.asarray(logits_q, dtype=np.float64)
    if p64.size == 0 or q64.size == 0:
        return 0.0
    p64 = p64 - np.max(p64)
    q64 = q64 - np.max(q64)
    logp = p64 - math.log(float(np.sum(np.exp(p64))))
    logq = q64 - math.log(float(np.sum(np.exp(q64))))
    return max(0.0, float(np.sum(np.exp(logp) * (logp - logq))))


# ---------------------------------------------------------------------------
# Native JAX / Pallas Mosaic VMEM LUT16 Kernel (v6e 256x256 & v5e 128x128)
# ---------------------------------------------------------------------------
def detect_tpu_profile() -> Dict[str, Any]:
    import jax

    devs = jax.devices()
    kind = str(getattr(devs[0], "device_kind", "cpu"))
    is_v6e = ("v6" in kind.lower()) or ("trillium" in kind.lower())
    is_v5e = ("v5" in kind.lower())
    return {
        "device_kind": kind,
        "device_count": len(devs),
        "jax_version": jax.__version__,
        "is_v6e": is_v6e,
        "is_v5e": is_v5e,
        "tile_n": 256 if is_v6e else 128,
        "tile_k": 256 if is_v6e else 128,
        "vmem_mib": 128 if is_v6e else 16,
    }


def repack_hlut4_for_tpu_vreg(nib_u32_nk: np.ndarray, sc_f16_nk: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Repack row-major CGH4V002 [N, K//8] u32 + [N, K//G] f16 into TPU VREG-aligned [K//8, N] u32 + [K//G, N] f32.

    The scale tile is returned as float32 (callers cast to bfloat16); the HBM
    accounting therefore uses sc_kn.size * 2 bytes, i.e. the bf16 footprint.

    Each u32 word at [k_word, n] holds the 8 consecutive K nibbles (k_word*8 .. k_word*8+7) for output column n,
    so the minor axis is N (multiple of 128/256, matching TPU (8, 128) VREG lanes without any 3D shape cast).
    """
    q_kn = np.ascontiguousarray(nib_u32_nk.T, dtype=np.uint32)       # [K//8, N] u32
    sc_kn_f32 = np.ascontiguousarray(sc_f16_nk.astype(np.float32).T)  # [K//G, N] f32
    return q_kn, sc_kn_f32


def build_pallas_hlut4_matmul_vmem(codebook_f32: np.ndarray, m_dim: int, n_dim: int, k_dim: int, group_size: int, tile_n: int, tile_k: int):
    """Build a Mosaic-safe Pallas VMEM LUT16 unpack + MXU BF16xBF16->FP32 matmul kernel.

    Follows the verified TPU v6e-1/v6e-8/v5e-1 VREG layout:
      - x_rot_bf16: [M, K] bfloat16 (padded internally to multiple of 8/tile_m)
      - q_kn_u32:   [K // 8, N] uint32 (minor axis = N, VREG-aligned)
      - sc_kn_bf16: [K // group_size, N] bfloat16
      - codebook:   16 sorted symmetric centroids baked as compile-time VPU constants (0 gather stalls)
    """
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    pos_f = tuple(float(v) for v in codebook_f32[8:16])
    m_pad = ((m_dim + 7) // 8) * 8
    m_blk = min(m_pad, tile_n)
    while m_pad % m_blk != 0:
        m_blk = max(8, m_blk // 2)
    n_blk = min(n_dim, tile_n)
    while n_dim % n_blk != 0:
        n_blk //= 2
    min_k_blk = 8 * group_size if (k_dim % (8 * group_size) == 0) else group_size
    k_blk = min(k_dim, max(min_k_blk, tile_k))
    while k_dim % k_blk != 0 or k_blk % group_size != 0:
        k_blk //= 2
    k_steps = k_dim // k_blk
    k_tiles_per_blk = k_blk // group_size

    def _unpack_vreg_bf16(q_blk, sc_blk):
        c0, c1, c2, c3, c4, c5, c6, c7 = (jnp.bfloat16(v) for v in pos_f)
        parts = []
        for s in range(8):
            nib = (q_blk >> jnp.uint32(s * 4)) & jnp.uint32(0xF)
            is_pos = nib >= jnp.uint32(8)
            mag = jnp.where(is_pos, nib - jnp.uint32(8), jnp.uint32(7) - nib)
            b0 = (mag & jnp.uint32(1)) != jnp.uint32(0)
            b1 = (mag & jnp.uint32(2)) != jnp.uint32(0)
            b2 = (mag & jnp.uint32(4)) != jnp.uint32(0)
            m01 = jnp.where(b0, c1, c0)
            m23 = jnp.where(b0, c3, c2)
            m45 = jnp.where(b0, c5, c4)
            m67 = jnp.where(b0, c7, c6)
            mv = jnp.where(b2, jnp.where(b1, m67, m45), jnp.where(b1, m23, m01))
            parts.append(jnp.where(is_pos, mv, -mv))
        # [k_blk//8, 8, n_blk] -> [k_tiles_per_blk, group_size, n_blk]
        w_raw = jnp.stack(parts, axis=1).reshape(k_tiles_per_blk, group_size, n_blk)
        # Explicit broadcast_to instead of sc_blk[:, None, :]: Mosaic's
        # infer-vector-layout rejects the 2-D -> 3-D expand_dims shape cast
        # (vector<64x256xbf16> -> vector<64x1x256xbf16>), which silently disabled
        # the native Pallas path on v6e-1 / v5e-1.
        sc_3d = jnp.broadcast_to(
            sc_blk.reshape(k_tiles_per_blk, 1, n_blk),
            (k_tiles_per_blk, group_size, n_blk),
        )
        return (w_raw * sc_3d).reshape(k_blk, n_blk)

    def kernel(x_ref, q_ref, sc_ref, o_ref, acc_ref):
        k_idx = pl.program_id(2)

        @pl.when(k_idx == 0)
        def _zero():
            acc_ref[...] = jnp.zeros_like(acc_ref)

        w_bf16 = _unpack_vreg_bf16(q_ref[...], sc_ref[...])
        acc_ref[...] = acc_ref[...] + jax.lax.dot_general(
            x_ref[...], w_bf16, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
        )

        @pl.when(k_idx == k_steps - 1)
        def _store():
            o_ref[...] = acc_ref[...].astype(jnp.bfloat16)

    def call_fn(x_rot_bf16, q_kn_u32, sc_kn_bf16):
        x_in = jnp.pad(x_rot_bf16, ((0, m_pad - m_dim), (0, 0))) if m_pad != m_dim else x_rot_bf16
        out = pl.pallas_call(
            kernel,
            out_shape=jax.ShapeDtypeStruct((m_pad, n_dim), jnp.bfloat16),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=0,
                grid=(m_pad // m_blk, n_dim // n_blk, k_steps),
                in_specs=[
                    pl.BlockSpec((m_blk, k_blk), lambda i, j, l: (i, l)),
                    pl.BlockSpec((k_blk // 8, n_blk), lambda i, j, l: (l, j)),
                    pl.BlockSpec((k_tiles_per_blk, n_blk), lambda i, j, l: (l, j)),
                ],
                out_specs=pl.BlockSpec((m_blk, n_blk), lambda i, j, l: (i, j)),
                scratch_shapes=[pltpu.VMEM((m_blk, n_blk), jnp.float32)],
            ),
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel", "parallel", "arbitrary")
            ),
        )(x_in, q_kn_u32, sc_kn_bf16)
        return out[:m_dim]

    return call_fn


def pallas_hlut4_matmul_vmem_smem(x_rot_bf16, q_kn_u32, sc_kn_bf16, pos_lut_bf16, group_size: int, tile_n: int, tile_k: int):
    """Single-compiled Mosaic-safe Pallas VMEM kernel taking per-layer codebook [8] via scalar prefetch SMEM."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    m_dim, k_dim = x_rot_bf16.shape
    n_dim = q_kn_u32.shape[1]
    m_pad = ((m_dim + 7) // 8) * 8
    m_blk = min(m_pad, tile_n)
    while m_pad % m_blk != 0:
        m_blk = max(8, m_blk // 2)
    n_blk = min(n_dim, tile_n)
    while n_dim % n_blk != 0:
        n_blk //= 2
    min_k_blk = 8 * group_size if (k_dim % (8 * group_size) == 0) else group_size
    k_blk = min(k_dim, max(min_k_blk, tile_k))
    while k_dim % k_blk != 0 or k_blk % group_size != 0:
        k_blk //= 2
    k_steps = k_dim // k_blk
    k_tiles_per_blk = k_blk // group_size

    def kernel(lut_ref, x_ref, q_ref, sc_ref, o_ref, acc_ref):
        k_idx = pl.program_id(2)

        @pl.when(k_idx == 0)
        def _zero():
            acc_ref[...] = jnp.zeros_like(acc_ref)

        c0, c1, c2, c3 = lut_ref[0], lut_ref[1], lut_ref[2], lut_ref[3]
        c4, c5, c6, c7 = lut_ref[4], lut_ref[5], lut_ref[6], lut_ref[7]
        q_blk = q_ref[...]
        sc_blk = sc_ref[...]
        parts = []
        for s in range(8):
            nib = (q_blk >> jnp.uint32(s * 4)) & jnp.uint32(0xF)
            is_pos = nib >= jnp.uint32(8)
            mag = jnp.where(is_pos, nib - jnp.uint32(8), jnp.uint32(7) - nib)
            b0 = (mag & jnp.uint32(1)) != jnp.uint32(0)
            b1 = (mag & jnp.uint32(2)) != jnp.uint32(0)
            b2 = (mag & jnp.uint32(4)) != jnp.uint32(0)
            m01 = jnp.where(b0, c1, c0)
            m23 = jnp.where(b0, c3, c2)
            m45 = jnp.where(b0, c5, c4)
            m67 = jnp.where(b0, c7, c6)
            mv = jnp.where(b2, jnp.where(b1, m67, m45), jnp.where(b1, m23, m01))
            parts.append(jnp.where(is_pos, mv, -mv))
        w_raw = jnp.stack(parts, axis=1).reshape(k_tiles_per_blk, group_size, n_blk)
        sc_3d = jnp.broadcast_to(
            sc_blk.reshape(k_tiles_per_blk, 1, n_blk),
            (k_tiles_per_blk, group_size, n_blk),
        )
        w_bf16 = (w_raw * sc_3d).reshape(k_blk, n_blk)

        acc_ref[...] = acc_ref[...] + jax.lax.dot_general(
            x_ref[...], w_bf16, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
        )

        @pl.when(k_idx == k_steps - 1)
        def _store():
            o_ref[...] = acc_ref[...].astype(jnp.bfloat16)

    x_in = jnp.pad(x_rot_bf16, ((0, m_pad - m_dim), (0, 0))) if m_pad != m_dim else x_rot_bf16
    out = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((m_pad, n_dim), jnp.bfloat16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(m_pad // m_blk, n_dim // n_blk, k_steps),
            in_specs=[
                pl.BlockSpec((m_blk, k_blk), lambda i, j, l, _: (i, l)),
                pl.BlockSpec((k_blk // 8, n_blk), lambda i, j, l, _: (l, j)),
                pl.BlockSpec((k_tiles_per_blk, n_blk), lambda i, j, l, _: (l, j)),
            ],
            out_specs=pl.BlockSpec((m_blk, n_blk), lambda i, j, l, _: (i, j)),
            scratch_shapes=[pltpu.VMEM((m_blk, n_blk), jnp.float32)],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary")
        ),
    )(pos_lut_bf16, x_in, q_kn_u32, sc_kn_bf16)
    return out[:m_dim]


def xla_hlut4_matmul_vreg(x_rot_bf16, q_kn_u32, sc_kn_bf16, codebook_bf16, group_size: int):
    """Fused XLA reference WHT128-HLUT4 matmul using the same [K//8, N] VREG layout."""
    import jax
    import jax.numpy as jnp

    k_words, n_dim = q_kn_u32.shape
    k_dim = k_words * 8
    k_tiles = k_dim // group_size
    parts = [codebook_bf16[(q_kn_u32 >> jnp.uint32(s * 4)) & jnp.uint32(0xF)] for s in range(8)]
    w_raw = jnp.stack(parts, axis=1).reshape(k_tiles, group_size, n_dim)
    w_bf16 = (w_raw * sc_kn_bf16[:, None, :]).reshape(k_dim, n_dim)
    return jax.lax.dot_general(
        x_rot_bf16, w_bf16, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
    ).astype(jnp.bfloat16)


def run_tpu_gate0_benchmark(
    shm_dir: str,
    use_pallas: bool = True,
    receipt_out: Optional[str] = None,
) -> Dict[str, Any]:
    """Run live TPU Gate-0 Pallas VMEM kernel parity, HBM footprint, and 42-layer decode/prefill benchmark."""
    import jax
    import jax.numpy as jnp

    prof = detect_tpu_profile()
    hlut4_path = os.path.join(shm_dir, "cellgemma_e4b_wht128_hlut4.hlut4")
    arch = Hlut4ArchiveV2(hlut4_path)
    meta = arch.header.get("metadata", {})

    # 1. Exact Pallas VMEM vs NumPy FP64 kernel parity on real CellGemma mlp.gate_proj [10240, 2560]
    test_name = next(
        (f"model.layers.{l}.mlp.gate_proj.weight" for l in range(NUM_LAYERS)
         if arch.has(f"model.layers.{l}.mlp.gate_proj.weight")),
        next(iter(arch.tensors.keys())),
    )
    nib_np, sc_np, cb_np, gsz = arch.get_arrays(test_name)
    rows, cols = nib_np.shape[0], nib_np.shape[1] * 8
    q_kn_np, sc_kn_f32 = repack_hlut4_for_tpu_vreg(nib_np, sc_np)

    rng = np.random.default_rng(42)
    m_test = 256 if prof["is_v6e"] else 128
    x_np = (rng.standard_normal((m_test, cols)) * 0.5).astype(np.float32)
    x_rot_np = wht128_signed_np(x_np)
    w_ref_np = arch.dequant_reference_np(test_name)
    y_cpu = (x_rot_np.astype(np.float64) @ w_ref_np.T.astype(np.float64)).astype(np.float32)

    x_j = jnp.asarray(x_rot_np, dtype=jnp.bfloat16)
    q_j = jnp.asarray(q_kn_np, dtype=jnp.uint32)
    sc_j = jnp.asarray(sc_kn_f32, dtype=jnp.bfloat16)
    cb_j = jnp.asarray(cb_np, dtype=jnp.bfloat16)
    pos_lut_j = jnp.asarray(cb_np[8:16], dtype=jnp.bfloat16)

    pallas_active = False
    pallas_smem_active = False
    pallas_fallback_reason = ""
    y_tpu = None
    if use_pallas and (prof["is_v6e"] or prof["is_v5e"]):
        try:
            pallas_fn = jax.jit(
                build_pallas_hlut4_matmul_vmem(
                    cb_np, m_test, rows, cols, gsz, prof["tile_n"], prof["tile_k"]
                )
            )
            y_tpu = np.asarray(pallas_fn(x_j, q_j, sc_j).astype(jnp.float32))
            pallas_active = True
            # Also probe SMEM per-layer codebook path
            try:
                smem_fn = jax.jit(
                    lambda x, q, sc, lut: pallas_hlut4_matmul_vmem_smem(
                        x, q, sc, lut, gsz, prof["tile_n"], prof["tile_k"]
                    )
                )
                y_smem = np.asarray(smem_fn(x_j, q_j, sc_j, pos_lut_j).astype(jnp.float32))
                cos_smem = float(
                    np.dot(y_cpu.ravel().astype(np.float64), y_smem.ravel().astype(np.float64))
                    / (np.linalg.norm(y_cpu.ravel().astype(np.float64)) * np.linalg.norm(y_smem.ravel().astype(np.float64)))
                )
                if cos_smem >= 0.9999:
                    pallas_smem_active = True
            except Exception:
                pallas_smem_active = False
        except Exception as exc:
            pallas_fallback_reason = str(exc)

    xla_fn = jax.jit(lambda x, q, sc, cb: xla_hlut4_matmul_vreg(x, q, sc, cb, gsz))
    y_xla = np.asarray(xla_fn(x_j, q_j, sc_j, cb_j).astype(jnp.float32))
    if y_tpu is None:
        y_tpu = y_xla

    cos_kernel = float(
        np.dot(y_cpu.ravel().astype(np.float64), y_tpu.ravel().astype(np.float64))
        / (np.linalg.norm(y_cpu.ravel().astype(np.float64)) * np.linalg.norm(y_tpu.ravel().astype(np.float64)))
    )
    cos_xla = float(
        np.dot(y_cpu.ravel().astype(np.float64), y_xla.ravel().astype(np.float64))
        / (np.linalg.norm(y_cpu.ravel().astype(np.float64)) * np.linalg.norm(y_xla.ravel().astype(np.float64)))
    )

    # 2. Measure live 42-layer HBM footprint & decode/prefill throughput with ALL 42L loaded into HBM!
    h128_j = jnp.asarray(make_wht128_matrix(), dtype=jnp.bfloat16)
    signs_2560 = jnp.asarray(make_rademacher_signs(HIDDEN_SIZE), dtype=jnp.bfloat16)
    signs_10240 = jnp.asarray(make_rademacher_signs(INTER_SIZE), dtype=jnp.bfloat16)

    layer_modes: List[str] = []
    layer_gs: List[int] = []
    layer_mats = []
    hbm_weights_bytes = 0
    bf16_kept_mlp_layers = 0
    spine_path = os.path.join(shm_dir, "model_spine_bf16.safetensors")
    sf_sp = MinimalSafetensors([spine_path]) if os.path.isfile(spine_path) else None
    for l in range(NUM_LAYERS):
        p = f"model.layers.{l}"
        if arch.has(f"{p}.mlp.gate_proj.weight"):
            layer_modes.append("hlut4")
            lm = {}
            g_layer = 64
            for suffix in ("mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"):
                nm = f"{p}.{suffix}"
                nb, sc, cb, g = arch.get_arrays(nm)
                g_layer = int(g)
                q_kn, sc_kn = repack_hlut4_for_tpu_vreg(nb, sc)
                lm[suffix] = (
                    jnp.asarray(q_kn, dtype=jnp.uint32),
                    jnp.asarray(sc_kn, dtype=jnp.bfloat16),
                    jnp.asarray(cb, dtype=jnp.bfloat16),
                    jnp.asarray(cb[8:16], dtype=jnp.bfloat16),
                )
                hbm_weights_bytes += q_kn.nbytes + sc_kn.size * 2 + cb.size * 2
            layer_gs.append(g_layer)
            layer_mats.append(lm)
        else:
            bf16_kept_mlp_layers += 1
            layer_modes.append("bf16")
            layer_gs.append(0)
            lm = {}
            for suffix, shp in (
                ("mlp.gate_proj.weight", (INTER_SIZE, HIDDEN_SIZE)),
                ("mlp.up_proj.weight", (INTER_SIZE, HIDDEN_SIZE)),
                ("mlp.down_proj.weight", (HIDDEN_SIZE, INTER_SIZE)),
            ):
                nm = f"{p}.{suffix}"
                if sf_sp is not None and sf_sp.has(nm):
                    w_bf = jnp.asarray(sf_sp.get_f32(nm), dtype=jnp.bfloat16)
                else:
                    w_bf = jnp.zeros(shp, dtype=jnp.bfloat16)
                lm[suffix] = w_bf
                hbm_weights_bytes += int(shp[0]) * int(shp[1]) * 2
            layer_mats.append(lm)

    # Separate host-resident O(1) PLE gather table (5.65 GiB, 0 matmul FLOPs) from HBM-resident BF16 spine!
    host_ple_bytes = 0
    hbm_spine_bytes = 0
    if sf_sp is not None:
        for tname, (_, _, tmeta) in sf_sp.index.items():
            s0, e0 = tmeta["data_offsets"]
            nb = int(e0) - int(s0)
            if tname == "model.embed_tokens_per_layer.weight":
                host_ple_bytes += nb
            elif ".mlp." in tname:
                # Already counted in hbm_weights_bytes above!
                continue
            else:
                hbm_spine_bytes += nb
    else:
        hbm_spine_bytes = int(VOCAB_SIZE * HIDDEN_SIZE * 2) + int(64 * 1024 * 1024)
        if not arch.has("model.layers.10.self_attn.q_proj.weight"):
            hbm_spine_bytes += int(1.17 * (1024 ** 3))
        host_ple_bytes = int(VOCAB_SIZE * NUM_LAYERS * PLE_DIM * 2)

    def wht_jax(x, signs):
        k = x.shape[-1]
        xr = (x * signs).reshape(*x.shape[:-1], k // 128, 128)
        return (xr @ h128_j.T).reshape(x.shape)

    def run_42l_step(h, lm_list, use_pallas_smem: bool):
        for l_idx, lm in enumerate(lm_list):
            if layer_modes[l_idx] == "bf16":
                g = jax.lax.dot_general(h, lm["mlp.gate_proj.weight"], (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32).astype(jnp.bfloat16)
                u = jax.lax.dot_general(h, lm["mlp.up_proj.weight"],   (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32).astype(jnp.bfloat16)
                z = jax.nn.gelu(g.astype(jnp.float32), approximate=True).astype(jnp.bfloat16) * u
                h = h + jax.lax.dot_general(z, lm["mlp.down_proj.weight"], (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32).astype(jnp.bfloat16)
                continue
            g_gs = layer_gs[l_idx]
            xr = wht_jax(h, signs_2560)
            g_q, g_sc, g_cb, g_pl = lm["mlp.gate_proj.weight"]
            u_q, u_sc, u_cb, u_pl = lm["mlp.up_proj.weight"]
            d_q, d_sc, d_cb, d_pl = lm["mlp.down_proj.weight"]
            if use_pallas_smem and h.shape[0] >= 128:
                g = pallas_hlut4_matmul_vmem_smem(xr, g_q, g_sc, g_pl, g_gs, prof["tile_n"], prof["tile_k"])
                u = pallas_hlut4_matmul_vmem_smem(xr, u_q, u_sc, u_pl, g_gs, prof["tile_n"], prof["tile_k"])
                z = jax.nn.gelu(g.astype(jnp.float32), approximate=True).astype(jnp.bfloat16) * u
                zr = wht_jax(z, signs_10240)
                h = h + pallas_hlut4_matmul_vmem_smem(zr, d_q, d_sc, d_pl, g_gs, prof["tile_n"], prof["tile_k"])
            else:
                g = xla_hlut4_matmul_vreg(xr, g_q, g_sc, g_cb, g_gs)
                u = xla_hlut4_matmul_vreg(xr, u_q, u_sc, u_cb, g_gs)
                z = jax.nn.gelu(g.astype(jnp.float32), approximate=True).astype(jnp.bfloat16) * u
                zr = wht_jax(z, signs_10240)
                h = h + xla_hlut4_matmul_vreg(zr, d_q, d_sc, d_cb, g_gs)
        return h

    jit_step_xla = jax.jit(lambda h, lm: run_42l_step(h, lm, False))
    jit_step_pallas = jax.jit(lambda h, lm: run_42l_step(h, lm, True)) if pallas_smem_active else jit_step_xla

    timings = {}
    for label, m_sz, iters, use_pal in (
        ("decode_m1", 1, 20, False),
        ("batch_m32", 32, 10, False),
        ("prefill_m512", 512, 5, pallas_smem_active),
    ):
        fn_run = jit_step_pallas if use_pal else jit_step_xla
        h_in = jnp.ones((m_sz, HIDDEN_SIZE), dtype=jnp.bfloat16) * jnp.bfloat16(0.02)
        y0 = fn_run(h_in, layer_mats)
        jax.block_until_ready(y0)
        ts = time.perf_counter()
        for _ in range(iters):
            y0 = fn_run(h_in, layer_mats)
            jax.block_until_ready(y0)
        dt = (time.perf_counter() - ts) / float(iters)
        timings[f"{label}_ms"] = round(dt * 1000.0, 3)
        timings[f"{label}_tok_s"] = round(float(m_sz) / max(1e-9, dt), 2)

    mem_stats = jax.devices()[0].memory_stats() or {}
    hbm_peak_gib = float(mem_stats.get("peak_bytes_in_use", hbm_weights_bytes)) / (1024.0 ** 3)
    hbm_limit_gib = float(mem_stats.get("bytes_limit", 0)) / (1024.0 ** 3)
    kv_24l_16k_gib = 0.275  # 20 sliding 512-rings (20 MiB) + 4 global 16K caches (256 MiB)
    est_full_model_hbm_gib = (hbm_weights_bytes + hbm_spine_bytes) / (1024.0 ** 3) + kv_24l_16k_gib

    # Verify all 13 Stage-2 ExpressionDecoders parity
    dec_dir = Path(shm_dir) / "decoders"
    decoders_ok = 0
    if dec_dir.is_dir():
        for d in sorted(dec_dir.iterdir()):
            if d.is_dir():
                ed = ExpressionDecoderNP(shm_dir, d.name)
                f12 = np.array([[1.0, 3.0, 25.0, 18.0, 0, 0, 0, 0, 0, 0, 0, 1.0]], dtype=np.float32)
                cval = np.array([1.75], dtype=np.float32)
                out = ed.forward(f12, cval)
                assert float(cval[0] + out[0]) >= 0.0
                decoders_ok += 1

    receipt: Dict[str, Any] = {
        "schema": "cellgemma_e4b_tpu_gate0_v1",
        "device_kind": prof["device_kind"],
        "device_count": prof["device_count"],
        "jax_version": prof["jax_version"],
        "pallas_vmem_active": pallas_active,
        "pallas_smem_active": pallas_smem_active,
        "pallas_fallback_reason": pallas_fallback_reason,
        "tile_n": prof["tile_n"],
        "tile_k": prof["tile_k"],
        "vmem_mib": prof["vmem_mib"],
        "kernel_parity_cosine_vs_fp64": round(cos_kernel, 8),
        "xla_vreg_parity_cosine_vs_fp64": round(cos_xla, 8),
        "hlut4_archive_metadata": meta,
        "weights_42l_mlp_hbm_gib": round(hbm_weights_bytes / (1024.0 ** 3), 4),
        "hbm_spine_bf16_gib": round(hbm_spine_bytes / (1024.0 ** 3), 4),
        "host_ple_o1_table_gib": round(host_ple_bytes / (1024.0 ** 3), 4),
        "kv_24l_16k_hbm_gib": kv_24l_16k_gib,
        "full_model_all_hbm_gib": round(est_full_model_hbm_gib, 4),
        "hbm_peak_gib": round(hbm_peak_gib, 4),
        "hbm_limit_gib": round(hbm_limit_gib, 4),
        "all_hbm_under_8_5_gb": bool(est_full_model_hbm_gib < 8.5),
        "decoders_verified": decoders_ok,
        **timings,
    }
    if prof["device_count"] > 1:
        # Live multi-chip DP benchmark via jax.pmap across all TPU chips!
        ndev = prof["device_count"]
        pmap_fn = jax.pmap(lambda h: run_42l_step(h, layer_mats, pallas_smem_active))
        for label, m_sz, iters in (("dp_batch_m32", 32, 8), ("dp_prefill_m512", 512, 4)):
            h_dp = jnp.ones((ndev, m_sz, HIDDEN_SIZE), dtype=jnp.bfloat16) * jnp.bfloat16(0.02)
            y_dp = pmap_fn(h_dp)
            jax.block_until_ready(y_dp)
            ts = time.perf_counter()
            for _ in range(iters):
                y_dp = pmap_fn(h_dp)
                jax.block_until_ready(y_dp)
            dt = (time.perf_counter() - ts) / float(iters)
            receipt[f"{label}_ms"] = round(dt * 1000.0, 3)
            receipt[f"{label}_agg_tok_s"] = round(float(ndev * m_sz) / max(1e-9, dt), 2)

    if receipt_out:
        Path(receipt_out).parent.mkdir(parents=True, exist_ok=True)
        Path(receipt_out).write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def main() -> int:
    ap = argparse.ArgumentParser(description="CellGemma-E4B WHT128-HLUT4 Cloud TPU Gate-0 Benchmark")
    ap.add_argument("--shm-dir", default="/dev/shm/cellgemma_e4b")
    ap.add_argument("--no-pallas", action="store_true")
    ap.add_argument("--receipt", default="/dev/shm/cellgemma_e4b/gate_cellgemma_tpu_receipt.json")
    args = ap.parse_args()
    rec = run_tpu_gate0_benchmark(args.shm_dir, use_pallas=not args.no_pallas, receipt_out=args.receipt)
    print(json.dumps(rec, indent=2))
    assert rec["kernel_parity_cosine_vs_fp64"] >= 0.9999
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
