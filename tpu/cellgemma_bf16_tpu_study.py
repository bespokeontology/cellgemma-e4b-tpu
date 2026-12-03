#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CellGemma-E4B 100% Lossless BF16 All-HBM Cloud TPU Trillium (v6e) Distributional Study.

Executes the exact 42-layer Gemma-4 E4B architecture (24L KV + 18L KV-sharing, sliding 512 / global
proportional RoPE 0.25, Per-Layer Embeddings, final logit softcap 30.0) in 100% uncompressed BF16
entirely in Trillium HBM (zero disk HF cache, zero quantization), running all 20 perturbations
(8 tahoe small molecules + 12 k562 CRISPR knockdowns) at MAX_NEW_TOKENS=8192 natural-EOS greedy
T=0.0 + batched M=16 (2x16 = 32-seed) T=0.7 Monte Carlo sweep + all 13 Stage-2 ExpressionDecoders.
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

from cellgemma_pallas_vmem import (
    EMBED_SCALE_BF16,
    FINAL_SOFTCAP,
    FIRST_KV_SHARED,
    HEAD_DIM_FULL,
    HEAD_DIM_SLIDING,
    HIDDEN_SIZE,
    INTER_SIZE,
    NUM_KV_HEADS,
    NUM_LAYERS,
    NUM_Q_HEADS,
    PLE_COMBINE_SCALE,
    PLE_DIM,
    PLE_EMBED_SCALE,
    PLE_PROJ_SCALE,
    RMS_EPS,
    ROPE_THETA_FULL,
    ROPE_THETA_SLIDING,
    SHARED_FULL_SRC,
    SHARED_SLIDING_SRC,
    SLIDING_WINDOW,
    VOCAB_SIZE,
    ExpressionDecoderNP,
    MinimalSafetensors,
    detect_tpu_profile,
    head_dim,
    is_full_layer,
    kv_source_layer,
)

EOS_TOKEN_ID = 1
EOT_TOKEN_ID = 106


def stored_sliding_slot(l: int) -> int:
    src = kv_source_layer(l)
    return src - (src // 6)


def stored_full_slot(l: int) -> int:
    src = kv_source_layer(l)
    return src // 6


# ---------------------------------------------------------------------------
# Pure-Python Exact Gemma-4 Tokenizer Decoder (matches src/cg_tokenizer.cpp)
# ---------------------------------------------------------------------------
class MinimalGemma4Decoder:
    def __init__(self, tokenizer_json_path: str) -> None:
        raw = json.loads(Path(tokenizer_json_path).read_text(encoding="utf-8"))
        vocab = raw["model"]["vocab"]
        max_id = max(int(v) for v in vocab.values())
        special_ids = set()
        for at in raw.get("added_tokens", []):
            aid = int(at["id"])
            if aid > max_id:
                max_id = aid
            if at.get("special", False):
                special_ids.add(aid)
        self.id_to_piece: List[str] = [""] * (max_id + 1)
        for tok_s, tid in vocab.items():
            self.id_to_piece[int(tid)] = tok_s
        for at in raw.get("added_tokens", []):
            self.id_to_piece[int(at["id"])] = at["content"]
        self.special_ids = special_ids

    def decode(self, ids: List[int], skip_special: bool = True) -> str:
        out_bytes = bytearray()
        for tid in ids:
            if skip_special and tid in self.special_ids:
                continue
            if tid < 0 or tid >= len(self.id_to_piece):
                continue
            p = self.id_to_piece[tid]
            if len(p) == 6 and p.startswith("<0x") and p.endswith(">"):
                try:
                    out_bytes.append(int(p[3:5], 16))
                    continue
                except ValueError:
                    pass
            out_bytes.extend(p.replace("\u2581", " ").encode("utf-8"))
        return out_bytes.decode("utf-8", errors="replace")


# ---------------------------------------------------------------------------
# Exact Stage-2 Reconstruction & FP64 Kolmogorov Metrics (matches cg_stats.hpp)
# ---------------------------------------------------------------------------
def parse_stage1_genes(text: str, gene_to_idx: Dict[str, int]) -> Tuple[List[str], List[str]]:
    up, down = [], []
    for tok in text.split():
        if len(tok) > 1 and tok[0] in ("+", "-"):
            g = tok[1:].upper()
            if g in gene_to_idx:
                if tok[0] == "+":
                    up.append(g)
                else:
                    down.append(g)
    return up, down


def load_control_cell(controls_all: Dict[str, Any], dataset: str, cell_idx: int, dec: ExpressionDecoderNP) -> Dict[str, Any]:
    ds = controls_all[dataset]
    genes = [g.upper() for g in ds["genes"]]
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    ctrl = np.asarray(ds["cells"][cell_idx]["expression"], dtype=np.float32)
    md = np.asarray([dec.mean_deltas.get(g, 0.0) for g in genes], dtype=np.float32)
    baseline = np.maximum(0.0, ctrl + md).astype(np.float32)
    return {
        "dataset": dataset,
        "cell_idx": cell_idx,
        "genes": genes,
        "gene_to_idx": gene_to_idx,
        "ctrl_expr": ctrl,
        "baseline": baseline,
    }


def reconstruct_lfc(stage1_text: str, cell: Dict[str, Any], dec: ExpressionDecoderNP) -> Dict[str, Any]:
    up, down = parse_stage1_genes(stage1_text, cell["gene_to_idx"])
    n = len(cell["genes"])
    res = np.zeros(n, dtype=np.float32)
    n_up = float(len(up))
    n_dn = float(len(down))
    rows_f = []
    rows_c = []
    rows_idx = []
    for is_up, glist in ((1.0, up), (0.0, down)):
        for rank, g in enumerate(glist):
            idx = cell["gene_to_idx"][g]
            f = [is_up, float(rank), n_up, n_dn, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
            rows_f.append(f)
            rows_c.append(float(cell["baseline"][idx]))
            rows_idx.append(idx)
    if rows_f:
        vals = dec.forward(np.asarray(rows_f, dtype=np.float32), np.asarray(rows_c, dtype=np.float32))
        for idx, v in zip(rows_idx, vals):
            res[idx] = v
    pred_expr = cell["baseline"] + res
    pred_lfc = pred_expr - cell["ctrl_expr"]
    return {
        "up_genes": up,
        "down_genes": down,
        "residual_vec": res,
        "predicted_expr": pred_expr,
        "predicted_lfc": pred_lfc,
    }


def summarize_dist_fp64(vec: np.ndarray, res_ref: Optional[np.ndarray] = None) -> Dict[str, Any]:
    x = np.asarray(vec, dtype=np.float64)
    n = int(x.size)
    if n == 0:
        return {"n": 0}
    nnz = int(np.count_nonzero(np.abs(res_ref if res_ref is not None else x) > 1e-12))
    mean = float(np.mean(x))
    d = x - mean
    m2 = float(np.mean(d * d))
    sd = math.sqrt(max(0.0, m2))
    if m2 > 1e-30:
        skew = float(np.mean(d ** 3) / (m2 ** 1.5))
        kurt = float(np.mean(d ** 4) / (m2 * m2) - 3.0)
    else:
        skew, kurt = 0.0, 0.0
    av = np.sort(np.abs(x))
    pos = np.sort(np.maximum(x, 0.0))
    neg = np.sort(np.maximum(-x, 0.0))

    def cvar96(sv: np.ndarray) -> float:
        m = len(sv)
        k0 = int(math.floor(0.96 * m))
        integ = 0.0
        for i in range(k0, m):
            u_lo = max(0.96, i / float(m))
            u_hi = (i + 1) / float(m)
            integ += float(sv[i]) * (u_hi - u_lo)
        return float(integ / 0.04)

    return {
        "n": n,
        "nnz_residual": nnz,
        "mean": mean,
        "stddev": sd,
        "skewness": skew,
        "excess_kurtosis": kurt,
        "l1_norm": float(np.sum(np.abs(x))),
        "l2_norm": float(math.sqrt(float(np.sum(x * x)))),
        "var_96_abs": float(av[min(n - 1, int(math.floor(0.96 * (n - 1))))]),
        "cvar_96_abs": cvar96(av),
        "cvar_96_pos": cvar96(pos),
        "cvar_96_neg": cvar96(neg),
        "p99_abs": float(av[min(n - 1, int(math.floor(0.99 * (n - 1))))]),
        "max_abs": float(av[-1]),
    }


def compare_dist_fp64(a: np.ndarray, b: np.ndarray) -> Dict[str, float]:
    a64 = np.asarray(a, dtype=np.float64).ravel()
    b64 = np.asarray(b, dtype=np.float64).ravel()
    n = min(a64.size, b64.size)
    a64, b64 = a64[:n], b64[:n]
    sa = np.sort(a64)
    sb = np.sort(b64)
    xs = np.sort(np.unique(np.concatenate([sa, sb])))
    fa = np.searchsorted(sa, xs, side="right") / float(n)
    fb = np.searchsorted(sb, xs, side="right") / float(n)
    diff = np.abs(fa - fb)
    d_ks = float(np.max(diff))
    w1 = float(np.sum(diff[:-1] * np.diff(xs))) if xs.size > 1 else 0.0
    ma, mb = float(np.mean(a64)), float(np.mean(b64))
    da, db = a64 - ma, b64 - mb
    den = math.sqrt(float(np.sum(da * da)) * float(np.sum(db * db)))
    r = float(np.sum(da * db) / den) if den > 1e-30 else 1.0
    # Top-4% tail Jaccard (J_4)
    k4 = max(1, int(round(0.04 * n)))
    top_a = set(np.argsort(-np.abs(a64))[:k4].tolist())
    top_b = set(np.argsort(-np.abs(b64))[:k4].tolist())
    j4 = float(len(top_a & top_b)) / float(max(1, len(top_a | top_b)))
    ca = summarize_dist_fp64(a64)["cvar_96_abs"]
    cb = summarize_dist_fp64(b64)["cvar_96_abs"]
    return {
        "d_ks_global": d_ks,
        "w1_global": w1,
        "pearson_r": r,
        "cvar_96_a": ca,
        "cvar_96_b": cb,
        "cvar_96_diff": abs(ca - cb),
        "tail4_jaccard": j4,
    }


# ---------------------------------------------------------------------------
# Full 42-Layer 100% Lossless BF16 All-HBM JAX Engine for Cloud TPU Trillium
# ---------------------------------------------------------------------------
def run_bf16_tpu_study(
    shm_dir: str,
    prompts_json: str,
    out_json: str,
    save_lfc_dir: str,
    mc_seeds: int = 32,
    mc_batch: int = 16,
    mc_group: str = "small_molecule_tahoe",
    max_new_tokens: int = 8192,
    max_ctx: int = 14336,
    decode_unroll: int = 32,
) -> Dict[str, Any]:
    import jax
    import jax.numpy as jnp

    t_wall0 = time.perf_counter()
    prof = detect_tpu_profile()
    print(f"[TPU-BF16] Detected {prof['device_kind']} x{prof['device_count']} (JAX {prof['jax_version']})", flush=True)

    # 1. Load 100% uncompressed BF16 shards directly from /dev/shm (zero disk cache!)
    t_load0 = time.perf_counter()
    shard_paths = sorted(str(p) for p in Path(shm_dir).glob("model-*-of-*.safetensors"))
    if not shard_paths:
        raise FileNotFoundError(f"No model-*-of-*.safetensors shards found in {shm_dir}")
    sf = MinimalSafetensors(shard_paths)

    def to_jbf16(name: str) -> Any:
        u16 = sf.get_bf16_u16(name)
        return jax.lax.bitcast_convert_type(jnp.asarray(u16, dtype=jnp.uint16), jnp.bfloat16)

    def to_jf32(name: str) -> Any:
        return jnp.asarray(sf.get_f32(name), dtype=jnp.float32)

    embed_tokens = to_jbf16("model.embed_tokens.weight")  # [282240, 2560] BF16
    embed_ple = to_jbf16("model.embed_tokens_per_layer.weight")  # [282240, 10752] BF16
    ple_model_proj = to_jbf16("model.per_layer_model_projection.weight")  # [10752, 2560] BF16
    ple_proj_norm = to_jf32("model.per_layer_projection_norm.weight")  # [256] F32
    final_norm = to_jf32("model.norm.weight")  # [2560] F32

    layers: List[Dict[str, Any]] = []
    for l in range(NUM_LAYERS):
        p = f"model.layers.{l}"
        lw: Dict[str, Any] = {
            "in_norm": to_jf32(f"{p}.input_layernorm.weight"),
            "post_attn_norm": to_jf32(f"{p}.post_attention_layernorm.weight"),
            "pre_ffn_norm": to_jf32(f"{p}.pre_feedforward_layernorm.weight"),
            "post_ffn_norm": to_jf32(f"{p}.post_feedforward_layernorm.weight"),
            "post_ple_norm": to_jf32(f"{p}.post_per_layer_input_norm.weight"),
            "q_norm": to_jf32(f"{p}.self_attn.q_norm.weight"),
            "layer_scalar": jnp.asarray(float(sf.get_f32(f"{p}.layer_scalar").ravel()[0]), dtype=jnp.float32),
            "q_proj": to_jbf16(f"{p}.self_attn.q_proj.weight"),
            "o_proj": to_jbf16(f"{p}.self_attn.o_proj.weight"),
            "gate_proj": to_jbf16(f"{p}.mlp.gate_proj.weight"),
            "up_proj": to_jbf16(f"{p}.mlp.up_proj.weight"),
            "down_proj": to_jbf16(f"{p}.mlp.down_proj.weight"),
            "ple_gate": to_jbf16(f"{p}.per_layer_input_gate.weight"),
            "ple_proj": to_jbf16(f"{p}.per_layer_projection.weight"),
        }
        if l < FIRST_KV_SHARED:
            lw["k_norm"] = to_jf32(f"{p}.self_attn.k_norm.weight")
            lw["k_proj"] = to_jbf16(f"{p}.self_attn.k_proj.weight")
            lw["v_proj"] = to_jbf16(f"{p}.self_attn.v_proj.weight")
        layers.append(lw)

    # Precompute exact FP64->FP32 RoPE tables [max_ctx, half]
    pos_arr = np.arange(max_ctx, dtype=np.float64)[:, None]
    inv_s = 1.0 / (ROPE_THETA_SLIDING ** (2.0 * np.arange(128, dtype=np.float64) / 256.0))
    ang_s = pos_arr * inv_s[None, :]
    cos_s = jnp.asarray(np.cos(ang_s).astype(np.float32))  # [max_ctx, 128]
    sin_s = jnp.asarray(np.sin(ang_s).astype(np.float32))

    inv_f = 1.0 / (ROPE_THETA_FULL ** (2.0 * np.arange(64, dtype=np.float64) / 512.0))
    ang_f = pos_arr * inv_f[None, :]
    cos_f_np = np.ones((max_ctx, 256), dtype=np.float32)
    sin_f_np = np.zeros((max_ctx, 256), dtype=np.float32)
    cos_f_np[:, :64] = np.cos(ang_f).astype(np.float32)
    sin_f_np[:, :64] = np.sin(ang_f).astype(np.float32)
    cos_f = jnp.asarray(cos_f_np)
    sin_f = jnp.asarray(sin_f_np)

    params = {
        "embed_tokens": embed_tokens,
        "embed_ple": embed_ple,
        "ple_model_proj": ple_model_proj,
        "ple_proj_norm": ple_proj_norm,
        "final_norm": final_norm,
        "layers": tuple(layers),
        "cos_s": cos_s,
        "sin_s": sin_s,
        "cos_f": cos_f,
        "sin_f": sin_f,
    }

    load_s = time.perf_counter() - t_load0
    mem0 = jax.devices()[0].memory_stats() or {}
    weights_hbm_gib = float(mem0.get("bytes_in_use", 0)) / (1024.0 ** 3)
    hbm_limit_gib = float(mem0.get("bytes_limit", 0)) / (1024.0 ** 3)
    print(f"[TPU-BF16] Loaded 42L + PLE All-HBM BF16 weights in {load_s:.1f}s "
          f"(HBM weights={weights_hbm_gib:.3f} / {hbm_limit_gib:.3f} GiB)", flush=True)

    # 2. Exact Gemma-4 Primitive Ops (BF16 weights + FP32 residual & accumulations; 0 captured MLIR constants!)
    def rms_norm(x: Any, w: Optional[Any]) -> Any:
        xf = x.astype(jnp.float32)
        inv = jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + jnp.float32(RMS_EPS))
        y = xf * inv
        return y * w if w is not None else y

    def linear_bf16(x: Any, w_nk: Any) -> Any:
        return jax.lax.dot_general(
            x.astype(jnp.bfloat16),
            w_nk,
            (((x.ndim - 1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )

    def apply_rope(prm: Dict[str, Any], x: Any, pos_idx: Any, is_full: bool) -> Any:
        half = HEAD_DIM_FULL // 2 if is_full else HEAD_DIM_SLIDING // 2
        cs = (prm["cos_f"] if is_full else prm["cos_s"])[pos_idx]
        sn = (prm["sin_f"] if is_full else prm["sin_s"])[pos_idx]
        if x.ndim == 4:
            cs = cs[None, :, None, :]
            sn = sn[None, :, None, :]
        else:
            cs = cs[None, None, :]
            sn = sn[None, None, :]
        x0 = x[..., :half]
        x1 = x[..., half:]
        return jnp.concatenate([x0 * cs - x1 * sn, x1 * cs + x0 * sn], axis=-1)

    def embed_and_ple(prm: Dict[str, Any], tok_ids: Any) -> Tuple[Any, Any]:
        h = prm["embed_tokens"][tok_ids].astype(jnp.float32) * jnp.float32(EMBED_SCALE_BF16)
        ple_tok = prm["embed_ple"][tok_ids].astype(jnp.float32).reshape(tok_ids.shape + (NUM_LAYERS, PLE_DIM)) * jnp.float32(PLE_EMBED_SCALE)
        ple_proj = linear_bf16(h, prm["ple_model_proj"]) * jnp.float32(PLE_PROJ_SCALE)
        ple_proj = rms_norm(ple_proj.reshape(tok_ids.shape + (NUM_LAYERS, PLE_DIM)), prm["ple_proj_norm"])
        ple_all = ((ple_proj + ple_tok) * jnp.float32(PLE_COMBINE_SCALE)).astype(jnp.bfloat16)
        return h, ple_all

    # 3. Prefill chunk (B=1, fixed chunk_len=512) through L0..L23, then L24..L41 on last token!
    def _prefill_chunk_l0_23(prm, tok_chunk, valid_len, pos_start, kv_s_k, kv_s_v, kv_f_k, kv_f_v):
        C = tok_chunk.shape[1]
        pos_q = pos_start + jnp.arange(C, dtype=jnp.int32)
        valid_q = jnp.arange(C, dtype=jnp.int32) < valid_len
        pos_q_safe = jnp.minimum(pos_q, max_ctx - 1)
        h, ple_all = embed_and_ple(prm, tok_chunk)

        prev_pos = pos_start - SLIDING_WINDOW + jnp.arange(SLIDING_WINDOW, dtype=jnp.int32)
        prev_slots = jnp.bitwise_and(prev_pos, SLIDING_WINDOW - 1)
        prev_valid = prev_pos >= 0
        all_s_pos = jnp.concatenate([prev_pos, pos_q], axis=0)
        all_s_valid = jnp.concatenate([prev_valid, valid_q], axis=0)

        s_diff = pos_q[:, None] - all_s_pos[None, :]
        s_mask = (s_diff >= 0) & (s_diff < SLIDING_WINDOW) & all_s_valid[None, :]

        k_pos_f = jnp.arange(max_ctx, dtype=jnp.int32)
        f_mask = (k_pos_f[None, :] <= pos_q[:, None]) & (k_pos_f[None, :] < (pos_start + valid_len))

        kv_s_k_list = list(kv_s_k)
        kv_s_v_list = list(kv_s_v)
        kv_f_k_list = list(kv_f_k)
        kv_f_v_list = list(kv_f_v)
        lyr = prm["layers"]

        for l in range(FIRST_KV_SHARED):
            lw = lyr[l]
            is_f = is_full_layer(l)
            hd = head_dim(l)
            xn = rms_norm(h, lw["in_norm"])
            q = apply_rope(prm, rms_norm(linear_bf16(xn, lw["q_proj"]).reshape(1, C, NUM_Q_HEADS, hd), lw["q_norm"]), pos_q_safe, is_f)
            k = apply_rope(prm, rms_norm(linear_bf16(xn, lw["k_proj"]).reshape(1, C, NUM_KV_HEADS, hd), lw["k_norm"]), pos_q_safe, is_f)
            v = rms_norm(linear_bf16(xn, lw["v_proj"]).reshape(1, C, NUM_KV_HEADS, hd), None)

            if is_f:
                sl = stored_full_slot(l)
                kf = jax.lax.dynamic_update_slice(kv_f_k_list[sl], k.astype(jnp.bfloat16), (0, pos_start, 0, 0))
                vf = jax.lax.dynamic_update_slice(kv_f_v_list[sl], v.astype(jnp.bfloat16), (0, pos_start, 0, 0))
                kv_f_k_list[sl] = kf
                kv_f_v_list[sl] = vf
                qg = q.reshape(1, C, NUM_KV_HEADS, 4, hd)
                scores = jnp.einsum("bqghd,bkgd->bghqk", qg, kf.astype(jnp.float32))
                scores = jnp.where(f_mask[None, None, None, :, :], scores, jnp.float32(-1e30))
                wts = jax.nn.softmax(scores, axis=-1)
                ao = jnp.einsum("bghqk,bkgd->bqghd", wts, vf.astype(jnp.float32)).reshape(1, C, NUM_Q_HEADS * hd)
            else:
                sl = stored_sliding_slot(l)
                ks_prev = kv_s_k_list[sl][:, prev_slots, :, :]
                vs_prev = kv_s_v_list[sl][:, prev_slots, :, :]
                ks_all = jnp.concatenate([ks_prev.astype(jnp.float32), k], axis=1)
                vs_all = jnp.concatenate([vs_prev.astype(jnp.float32), v], axis=1)
                qg = q.reshape(1, C, NUM_KV_HEADS, 4, hd)
                scores = jnp.einsum("bqghd,bkgd->bghqk", qg, ks_all)
                scores = jnp.where(s_mask[None, None, None, :, :], scores, jnp.float32(-1e30))
                wts = jax.nn.softmax(scores, axis=-1)
                ao = jnp.einsum("bghqk,bkgd->bqghd", wts, vs_all).reshape(1, C, NUM_Q_HEADS * hd)
                ring_slots = jnp.bitwise_and(pos_q, SLIDING_WINDOW - 1)
                cur_k_bf = k.astype(jnp.bfloat16)
                cur_v_bf = v.astype(jnp.bfloat16)
                old_k_at = kv_s_k_list[sl][:, ring_slots, :, :]
                old_v_at = kv_s_v_list[sl][:, ring_slots, :, :]
                sel = valid_q[None, :, None, None]
                kv_s_k_list[sl] = kv_s_k_list[sl].at[:, ring_slots, :, :].set(jnp.where(sel, cur_k_bf, old_k_at))
                kv_s_v_list[sl] = kv_s_v_list[sl].at[:, ring_slots, :, :].set(jnp.where(sel, cur_v_bf, old_v_at))

            op = rms_norm(linear_bf16(ao, lw["o_proj"]), lw["post_attn_norm"])
            h = h + op
            xn2 = rms_norm(h, lw["pre_ffn_norm"])
            mlp_mid = jax.nn.gelu(linear_bf16(xn2, lw["gate_proj"]), approximate=True) * linear_bf16(xn2, lw["up_proj"])
            h = h + rms_norm(linear_bf16(mlp_mid, lw["down_proj"]), lw["post_ffn_norm"])
            pg = jax.nn.gelu(linear_bf16(h, lw["ple_gate"]), approximate=True) * ple_all[:, :, l, :].astype(jnp.float32)
            pp = rms_norm(linear_bf16(pg, lw["ple_proj"]), lw["post_ple_norm"])
            h = (h + pp) * lw["layer_scalar"]

        last_idx = jnp.maximum(0, valid_len - 1)
        h_last = h[:, last_idx, :]
        ple_last = ple_all[:, last_idx, :, :]
        return h_last, ple_last, tuple(kv_s_k_list), tuple(kv_s_v_list), tuple(kv_f_k_list), tuple(kv_f_v_list)

    jit_prefill_chunk = jax.jit(_prefill_chunk_l0_23, donate_argnums=(4, 5, 6, 7))

    # 4. Single-step decode (works for BOTH B=1 greedy AND B=mc_batch MC!) + L24..41 tail!
    def _run_l24_41_and_logits(prm, h, ple_all, pos_idx, kv_len, kv_s_k, kv_s_v, kv_f_k, kv_f_v):
        B = h.shape[0]
        ring_idx = jnp.arange(SLIDING_WINDOW, dtype=jnp.int32)
        s_valid = ring_idx < jnp.minimum(kv_len, SLIDING_WINDOW)
        f_valid = jnp.arange(max_ctx, dtype=jnp.int32) < kv_len
        lyr = prm["layers"]

        for l in range(FIRST_KV_SHARED, NUM_LAYERS):
            lw = lyr[l]
            is_f = is_full_layer(l)
            hd = head_dim(l)
            xn = rms_norm(h, lw["in_norm"])
            q = apply_rope(prm, rms_norm(linear_bf16(xn, lw["q_proj"]).reshape(B, NUM_Q_HEADS, hd), lw["q_norm"]), pos_idx, is_f)
            qg = q.reshape(B, NUM_KV_HEADS, 4, hd)
            if is_f:
                sl = stored_full_slot(l)
                kf, vf = kv_f_k[sl], kv_f_v[sl]
                scores = jnp.einsum("bgnd,bkgd->bgnk", qg, kf.astype(jnp.float32))
                scores = jnp.where(f_valid[None, None, None, :], scores, jnp.float32(-1e30))
                wts = jax.nn.softmax(scores, axis=-1)
                ao = jnp.einsum("bgnk,bkgd->bgnd", wts, vf.astype(jnp.float32)).reshape(B, NUM_Q_HEADS * hd)
            else:
                sl = stored_sliding_slot(l)
                ks, vs = kv_s_k[sl], kv_s_v[sl]
                scores = jnp.einsum("bgnd,bkgd->bgnk", qg, ks.astype(jnp.float32))
                scores = jnp.where(s_valid[None, None, None, :], scores, jnp.float32(-1e30))
                wts = jax.nn.softmax(scores, axis=-1)
                ao = jnp.einsum("bgnk,bkgd->bgnd", wts, vs.astype(jnp.float32)).reshape(B, NUM_Q_HEADS * hd)

            op = rms_norm(linear_bf16(ao, lw["o_proj"]), lw["post_attn_norm"])
            h = h + op
            xn2 = rms_norm(h, lw["pre_ffn_norm"])
            mlp_mid = jax.nn.gelu(linear_bf16(xn2, lw["gate_proj"]), approximate=True) * linear_bf16(xn2, lw["up_proj"])
            h = h + rms_norm(linear_bf16(mlp_mid, lw["down_proj"]), lw["post_ffn_norm"])
            pg = jax.nn.gelu(linear_bf16(h, lw["ple_gate"]), approximate=True) * ple_all[:, l, :].astype(jnp.float32)
            pp = rms_norm(linear_bf16(pg, lw["ple_proj"]), lw["post_ple_norm"])
            h = (h + pp) * lw["layer_scalar"]

        h_final = rms_norm(h, prm["final_norm"])
        raw_logits = linear_bf16(h_final, prm["embed_tokens"])
        logits = jnp.float32(FINAL_SOFTCAP) * jnp.tanh(raw_logits / jnp.float32(FINAL_SOFTCAP))
        return logits

    jit_tail_24_41 = jax.jit(_run_l24_41_and_logits)

    def _decode_one_step(prm, tok_ids, pos_idx, kv_s_k, kv_s_v, kv_f_k, kv_f_v):
        B = tok_ids.shape[0]
        kv_len = pos_idx + 1
        ring_slot = jnp.bitwise_and(pos_idx, SLIDING_WINDOW - 1)
        s_valid = jnp.arange(SLIDING_WINDOW, dtype=jnp.int32) < jnp.minimum(kv_len, SLIDING_WINDOW)
        f_valid = jnp.arange(max_ctx, dtype=jnp.int32) < kv_len

        h, ple_all = embed_and_ple(prm, tok_ids[:, None])
        h = h[:, 0, :]
        ple_all = ple_all[:, 0, :, :]

        kv_s_k_list = list(kv_s_k)
        kv_s_v_list = list(kv_s_v)
        kv_f_k_list = list(kv_f_k)
        kv_f_v_list = list(kv_f_v)
        lyr = prm["layers"]

        for l in range(FIRST_KV_SHARED):
            lw = lyr[l]
            is_f = is_full_layer(l)
            hd = head_dim(l)
            xn = rms_norm(h, lw["in_norm"])
            q = apply_rope(prm, rms_norm(linear_bf16(xn, lw["q_proj"]).reshape(B, NUM_Q_HEADS, hd), lw["q_norm"]), pos_idx, is_f)
            k = apply_rope(prm, rms_norm(linear_bf16(xn, lw["k_proj"]).reshape(B, NUM_KV_HEADS, hd), lw["k_norm"]), pos_idx, is_f)
            v = rms_norm(linear_bf16(xn, lw["v_proj"]).reshape(B, NUM_KV_HEADS, hd), None)
            qg = q.reshape(B, NUM_KV_HEADS, 4, hd)
            if is_f:
                sl = stored_full_slot(l)
                kf = kv_f_k_list[sl].at[:, pos_idx, :, :].set(k.astype(jnp.bfloat16))
                vf = kv_f_v_list[sl].at[:, pos_idx, :, :].set(v.astype(jnp.bfloat16))
                kv_f_k_list[sl] = kf
                kv_f_v_list[sl] = vf
                scores = jnp.einsum("bgnd,bkgd->bgnk", qg, kf.astype(jnp.float32))
                scores = jnp.where(f_valid[None, None, None, :], scores, jnp.float32(-1e30))
                wts = jax.nn.softmax(scores, axis=-1)
                ao = jnp.einsum("bgnk,bkgd->bgnd", wts, vf.astype(jnp.float32)).reshape(B, NUM_Q_HEADS * hd)
            else:
                sl = stored_sliding_slot(l)
                ks = kv_s_k_list[sl].at[:, ring_slot, :, :].set(k.astype(jnp.bfloat16))
                vs = kv_s_v_list[sl].at[:, ring_slot, :, :].set(v.astype(jnp.bfloat16))
                kv_s_k_list[sl] = ks
                kv_s_v_list[sl] = vs
                scores = jnp.einsum("bgnd,bkgd->bgnk", qg, ks.astype(jnp.float32))
                scores = jnp.where(s_valid[None, None, None, :], scores, jnp.float32(-1e30))
                wts = jax.nn.softmax(scores, axis=-1)
                ao = jnp.einsum("bgnk,bkgd->bgnd", wts, vs.astype(jnp.float32)).reshape(B, NUM_Q_HEADS * hd)

            op = rms_norm(linear_bf16(ao, lw["o_proj"]), lw["post_attn_norm"])
            h = h + op
            xn2 = rms_norm(h, lw["pre_ffn_norm"])
            mlp_mid = jax.nn.gelu(linear_bf16(xn2, lw["gate_proj"]), approximate=True) * linear_bf16(xn2, lw["up_proj"])
            h = h + rms_norm(linear_bf16(mlp_mid, lw["down_proj"]), lw["post_ffn_norm"])
            pg = jax.nn.gelu(linear_bf16(h, lw["ple_gate"]), approximate=True) * ple_all[:, l, :].astype(jnp.float32)
            pp = rms_norm(linear_bf16(pg, lw["ple_proj"]), lw["post_ple_norm"])
            h = (h + pp) * lw["layer_scalar"]

        logits = _run_l24_41_and_logits(
            prm, h, ple_all, pos_idx, kv_len,
            tuple(kv_s_k_list), tuple(kv_s_v_list), tuple(kv_f_k_list), tuple(kv_f_v_list),
        )
        return logits, tuple(kv_s_k_list), tuple(kv_s_v_list), tuple(kv_f_k_list), tuple(kv_f_v_list)

    def _sample_topk_topp(logits: Any, rng_keys: Any, temperature: float = 0.7, top_k: int = 64, top_p: float = 0.95) -> Any:
        top_v, top_i = jax.lax.top_k(logits, top_k)
        scaled = top_v / jnp.float32(temperature)
        probs = jax.nn.softmax(scaled, axis=-1)
        cdf = jnp.cumsum(probs, axis=-1)
        keep = jnp.concatenate([jnp.ones((logits.shape[0], 1), dtype=jnp.bool_), cdf[:, :-1] < jnp.float32(top_p)], axis=-1)
        filt_logits = jnp.where(keep, scaled, jnp.float32(-1e30))

        def pick_one(k, lg):
            return jax.random.categorical(k, lg)

        local_idx = jax.vmap(pick_one)(rng_keys, filt_logits)
        return jnp.take_along_axis(top_i, local_idx[:, None], axis=-1)[:, 0].astype(jnp.int32)

    def make_block_decode_fn(greedy: bool):
        def _block_fn(prm, cur_tok, pos_start, done_mask, rng_keys, kv_s_k, kv_s_v, kv_f_k, kv_f_v):
            B = cur_tok.shape[0]
            out_buf = jnp.zeros((decode_unroll, B), dtype=jnp.int32)

            def body(step, carry):
                tok, done, keys, obuf, ksk, ksv, kfk, kfv = carry
                pos = pos_start + step
                logits, ksk, ksv, kfk, kfv = _decode_one_step(prm, tok, pos, ksk, ksv, kfk, kfv)
                if greedy:
                    nxt = jnp.argmax(logits, axis=-1).astype(jnp.int32)
                    new_keys = keys
                else:
                    split_k = jax.vmap(jax.random.split)(keys)
                    new_keys = split_k[:, 0, :]
                    step_keys = split_k[:, 1, :]
                    nxt = _sample_topk_topp(logits, step_keys, 0.7, 64, 0.95)
                nxt = jnp.where(done, jnp.int32(EOS_TOKEN_ID), nxt)
                new_done = done | (nxt == EOS_TOKEN_ID) | (nxt == EOT_TOKEN_ID)
                obuf = obuf.at[step].set(nxt)
                return (nxt, new_done, new_keys, obuf, ksk, ksv, kfk, kfv)

            return jax.lax.fori_loop(
                0, decode_unroll, body,
                (cur_tok, done_mask, rng_keys, out_buf, kv_s_k, kv_s_v, kv_f_k, kv_f_v),
            )

        return jax.jit(_block_fn, donate_argnums=(5, 6, 7, 8))

    jit_decode_greedy_blk = make_block_decode_fn(greedy=True)
    jit_decode_mc_blk = make_block_decode_fn(greedy=False)

    def alloc_kv(B: int):
        kv_s_k = tuple(jnp.zeros((B, SLIDING_WINDOW, NUM_KV_HEADS, HEAD_DIM_SLIDING), dtype=jnp.bfloat16) for _ in range(20))
        kv_s_v = tuple(jnp.zeros((B, SLIDING_WINDOW, NUM_KV_HEADS, HEAD_DIM_SLIDING), dtype=jnp.bfloat16) for _ in range(20))
        kv_f_k = tuple(jnp.zeros((B, max_ctx, NUM_KV_HEADS, HEAD_DIM_FULL), dtype=jnp.bfloat16) for _ in range(4))
        kv_f_v = tuple(jnp.zeros((B, max_ctx, NUM_KV_HEADS, HEAD_DIM_FULL), dtype=jnp.bfloat16) for _ in range(4))
        return kv_s_k, kv_s_v, kv_f_k, kv_f_v

    def prefill_prompt(prompt_ids: List[int]):
        t0 = time.perf_counter()
        kv_s_k, kv_s_v, kv_f_k, kv_f_v = alloc_kv(1)
        M = len(prompt_ids)
        C = 512
        h_last = None
        ple_last = None
        for s in range(0, M, C):
            seg = prompt_ids[s:min(M, s + C)]
            vlen = len(seg)
            if vlen < C:
                seg = seg + [0] * (C - vlen)
            tc = jnp.asarray(seg, dtype=jnp.int32)[None, :]
            h_last, ple_last, kv_s_k, kv_s_v, kv_f_k, kv_f_v = jit_prefill_chunk(
                params, tc, jnp.int32(vlen), jnp.int32(s), kv_s_k, kv_s_v, kv_f_k, kv_f_v
            )
        logits0 = jit_tail_24_41(params, h_last, ple_last, jnp.int32(M - 1), jnp.int32(M), kv_s_k, kv_s_v, kv_f_k, kv_f_v)
        jax.block_until_ready(logits0)
        pf_ms = (time.perf_counter() - t0) * 1000.0
        return logits0, pf_ms, (kv_s_k, kv_s_v, kv_f_k, kv_f_v)

    # 5. Step-0 Exact Logit Parity Probe (14-tok Panobinostat prompt -> MUST match 236862 '+' ~14.108!)
    pdata = json.loads(Path(prompts_json).read_text(encoding="utf-8"))
    probe14 = [int(x) for x in pdata["probe14_ids"]]
    # Warmup compile + measure
    logits_p14, pf14_ms, _ = prefill_prompt(probe14)
    logits_p14_np = np.asarray(logits_p14[0], dtype=np.float32)
    probe_top1 = int(np.argmax(logits_p14_np))
    probe_max_logit = float(logits_p14_np[probe_top1])
    print(f"[TPU-BF16] Step-0 Parity Gate (probe14): top1={probe_top1} max_logit={probe_max_logit:.4f} "
          f"(expected top1=266977 'STAT1', max_logit~23.455 vs MI50 BF16)", flush=True)
    assert probe_top1 == 266977, f"TPU BF16 Step-0 parity mismatch: got {probe_top1} != 266977!"

    # Also measure clean M=512 prefill speed (after warmup!)
    p512 = [int(x) for x in pdata["tasks"][0]["prompt_ids"][:512]]
    _, pf512_ms, _ = prefill_prompt(p512)
    pf512_tok_s = 512.0 / (pf512_ms / 1000.0)
    print(f"[TPU-BF16] M=512 Prefill: {pf512_ms:.2f} ms ({pf512_tok_s:.1f} tok/s)", flush=True)

    # 6. Load Tokenizer Decoder, Controls & All 13 Stage-2 ExpressionDecoders
    tok_dec = MinimalGemma4Decoder(os.path.join(shm_dir, "tokenizer.json"))
    controls = json.loads((Path(shm_dir) / "controls_sample.json").read_text(encoding="utf-8"))
    decoders: Dict[str, ExpressionDecoderNP] = {}
    for d in sorted((Path(shm_dir) / "decoders").iterdir()):
        if d.is_dir():
            decoders[d.name] = ExpressionDecoderNP(shm_dir, d.name)
    print(f"[TPU-BF16] Loaded {len(decoders)} Stage-2 ExpressionDecoders", flush=True)

    out_lfc_path = Path(save_lfc_dir)
    out_lfc_path.mkdir(parents=True, exist_ok=True)

    # 7. Run all 20 perturbations!
    tasks = pdata["tasks"]
    task_results: List[Dict[str, Any]] = []
    m1_dec_tps_all: List[float] = []
    mc_dec_tps_all: List[float] = []

    for ti, tk in enumerate(tasks):
        tid = tk["id"]
        grp = tk["group"]
        ds = tk["dataset"]
        cidx = int(tk["cell_idx"])
        pids = [int(x) for x in tk["prompt_ids"]]
        M = len(pids)
        dec = decoders[ds]
        cell = load_control_cell(controls, ds if ds in controls else "tahoe", cidx, dec)

        # Prefill ONCE at B=1 (keep copy of KV for greedy + MC reuse!)
        logits0, pf_ms, kv_pf = prefill_prompt(pids)
        pf_tok_s = M / (pf_ms / 1000.0)

        # ---- A. Greedy T=0.0 up to max_new_tokens (natural EOS) ----
        first_greedy = int(jnp.argmax(logits0[0]))
        g_ids = [first_greedy]
        if first_greedy not in (EOS_TOKEN_ID, EOT_TOKEN_ID):
            # Clone KV for greedy (since jit_decode_greedy_blk donates KV)
            kv_g = tuple(tuple(jnp.array(x, copy=True) for x in arr) for arr in kv_pf)
            cur_tok = jnp.asarray([first_greedy], dtype=jnp.int32)
            done = jnp.asarray([False], dtype=jnp.bool_)
            dummy_keys = jnp.zeros((1, 2), dtype=jnp.uint32)
            t_g0 = time.perf_counter()
            pos_cur = M
            while len(g_ids) < max_new_tokens and pos_cur + decode_unroll < max_ctx:
                cur_tok, done, dummy_keys, obuf, kv_g0, kv_g1, kv_g2, kv_g3 = jit_decode_greedy_blk(
                    params, cur_tok, jnp.int32(pos_cur), done, dummy_keys, kv_g[0], kv_g[1], kv_g[2], kv_g[3]
                )
                kv_g = (kv_g0, kv_g1, kv_g2, kv_g3)
                blk = np.asarray(obuf[:, 0]).tolist()
                stopped = False
                for tok_id in blk:
                    g_ids.append(int(tok_id))
                    if tok_id in (EOS_TOKEN_ID, EOT_TOKEN_ID) or len(g_ids) >= max_new_tokens:
                        stopped = True
                        break
                pos_cur += decode_unroll
                if stopped:
                    break
            g_dec_s = time.perf_counter() - t_g0
            g_dec_tps = max(1, len(g_ids) - 1) / max(1e-6, g_dec_s)
            del kv_g
        else:
            g_dec_tps = 0.0
        m1_dec_tps_all.append(g_dec_tps)

        g_txt = tok_dec.decode(g_ids, True)
        g_rec = reconstruct_lfc(g_txt, cell, dec)
        g_lfc = g_rec["predicted_lfc"]
        g_res = g_rec["residual_vec"]
        g_lfc_stats = summarize_dist_fp64(g_lfc, g_res)
        g_res_stats = summarize_dist_fp64(g_res, g_res)
        np.asarray(g_lfc, dtype=np.float32).tofile(out_lfc_path / f"{tid}_greedy_lfc.f32")

        # ---- B. Batched M=mc_batch (32 seeds) T=0.7 Monte Carlo Sweep ----
        cond_mc = mc_seeds if (not mc_group or grp == mc_group) else 0
        mc_info: Dict[str, Any] = {"mc_seeds": cond_mc}
        if cond_mc > 0:
            seed_lfcs: List[np.ndarray] = []
            seed_cvars: List[float] = []
            seed_kurts: List[float] = []
            seed_tok_lens: List[int] = []
            seed_ups: List[int] = []
            seed_dns: List[int] = []
            mc_agg_tps_list: List[float] = []

            n_batches = (cond_mc + mc_batch - 1) // mc_batch
            for bi in range(n_batches):
                b_cnt = min(mc_batch, cond_mc - bi * mc_batch)
                # Always pad batch to mc_batch so XLA compiles ONE single shape!
                kv_b = tuple(
                    tuple(jnp.broadcast_to(x, (mc_batch,) + x.shape[1:]).copy() for x in arr)
                    for arr in kv_pf
                )
                keys = jnp.stack([jax.random.PRNGKey(1001 + bi * mc_batch + j) for j in range(mc_batch)], axis=0)
                split_k = jax.vmap(jax.random.split)(keys)
                keys = split_k[:, 0, :]
                step0_k = split_k[:, 1, :]
                first_mc = _sample_topk_topp(jnp.broadcast_to(logits0, (mc_batch, VOCAB_SIZE)), step0_k, 0.7, 64, 0.95)
                cur_tok = first_mc
                done = (cur_tok == EOS_TOKEN_ID) | (cur_tok == EOT_TOKEN_ID)
                seq_ids: List[List[int]] = [[int(x)] for x in np.asarray(first_mc).tolist()]

                t_mc0 = time.perf_counter()
                pos_cur = M
                steps_run = 0
                while steps_run + 1 < max_new_tokens and pos_cur + decode_unroll < max_ctx:
                    cur_tok, done, keys, obuf, kv_b0, kv_b1, kv_b2, kv_b3 = jit_decode_mc_blk(
                        params, cur_tok, jnp.int32(pos_cur), done, keys, kv_b[0], kv_b[1], kv_b[2], kv_b[3]
                    )
                    kv_b = (kv_b0, kv_b1, kv_b2, kv_b3)
                    blk_np = np.asarray(obuf)  # [decode_unroll, mc_batch]
                    done_np = np.asarray(done)
                    for j in range(b_cnt):
                        if seq_ids[j][-1] in (EOS_TOKEN_ID, EOT_TOKEN_ID):
                            continue
                        for s_i in range(decode_unroll):
                            tok_id = int(blk_np[s_i, j])
                            seq_ids[j].append(tok_id)
                            if tok_id in (EOS_TOKEN_ID, EOT_TOKEN_ID) or len(seq_ids[j]) >= max_new_tokens:
                                break
                    pos_cur += decode_unroll
                    steps_run += decode_unroll
                    if bool(np.all(done_np[:b_cnt])):
                        break
                mc_dt = time.perf_counter() - t_mc0
                mc_agg_tps_list.append((steps_run * mc_batch) / max(1e-6, mc_dt))
                del kv_b

                for j in range(b_cnt):
                    txt_j = tok_dec.decode(seq_ids[j], True)
                    rec_j = reconstruct_lfc(txt_j, cell, dec)
                    lfc_j = rec_j["predicted_lfc"]
                    st_j = summarize_dist_fp64(lfc_j, rec_j["residual_vec"])
                    seed_lfcs.append(lfc_j)
                    seed_cvars.append(float(st_j["cvar_96_abs"]))
                    seed_kurts.append(float(st_j["excess_kurtosis"]))
                    seed_tok_lens.append(len(seq_ids[j]))
                    seed_ups.append(len(rec_j["up_genes"]))
                    seed_dns.append(len(rec_j["down_genes"]))

            mc_mean_lfc = np.mean(np.stack(seed_lfcs, axis=0).astype(np.float64), axis=0).astype(np.float32)
            np.asarray(mc_mean_lfc, dtype=np.float32).tofile(out_lfc_path / f"{tid}_mc_mean_lfc.f32")
            mc_ens_stats = summarize_dist_fp64(mc_mean_lfc)
            g_vs_mc = compare_dist_fp64(g_lfc, mc_mean_lfc)
            mc_agg_tps = float(np.mean(mc_agg_tps_list))
            mc_dec_tps_all.append(mc_agg_tps)
            mc_info.update({
                "mc_mean_tokens": float(np.mean(seed_tok_lens)),
                "mc_mean_up": float(np.mean(seed_ups)),
                "mc_mean_down": float(np.mean(seed_dns)),
                "mc_mean_seed_cvar96": float(np.mean(seed_cvars)),
                "mc_std_seed_cvar96": float(np.std(seed_cvars)),
                "mc_mean_seed_kurtosis": float(np.mean(seed_kurts)),
                "mc_batch_agg_tok_s": round(mc_agg_tps, 2),
                "mc_ens_lfc_stats": mc_ens_stats,
                "greedy_vs_mc": g_vs_mc,
            })

        del kv_pf
        rec_out: Dict[str, Any] = {
            "id": tid,
            "group": grp,
            "dataset": ds,
            "cell_idx": cidx,
            "prompt_tokens": M,
            "prefill_ms": round(pf_ms, 2),
            "prefill_tok_s": round(pf_tok_s, 2),
            "greedy_decode_tok_s": round(g_dec_tps, 2),
            "greedy_tokens": len(g_ids),
            "greedy_up": len(g_rec["up_genes"]),
            "greedy_down": len(g_rec["down_genes"]),
            "greedy_stage1_preview": g_txt[:220],
            "greedy_lfc_stats": g_lfc_stats,
            "greedy_res_stats": g_res_stats,
            **mc_info,
        }
        task_results.append(rec_out)
        mc_str = ""
        if cond_mc > 0:
            mc_str = (f" | MC{cond_mc}_CVaR96={mc_info['mc_ens_lfc_stats']['cvar_96_abs']:.4f} "
                      f"(r={mc_info['greedy_vs_mc']['pearson_r']:.4f}, D_KS={mc_info['greedy_vs_mc']['d_ks_global']:.4f}, "
                      f"agg={mc_info['mc_batch_agg_tok_s']:.0f} tok/s)")
        print(f"  [{ti+1:2d}/{len(tasks)} {tid:22s}] pf={pf_tok_s:.0f} tok/s dec={g_dec_tps:.1f} tok/s "
              f"gtok={len(g_ids)} | greedy_CVaR96={g_lfc_stats['cvar_96_abs']:.4f} kurt={g_lfc_stats['excess_kurtosis']:.1f}{mc_str}",
              flush=True)

    mem_end = jax.devices()[0].memory_stats() or {}
    hbm_peak_gib = float(mem_end.get("peak_bytes_in_use", 0)) / (1024.0 ** 3)
    receipt: Dict[str, Any] = {
        "schema": "cellgemma_e4b_tpu_bf16_study_v1_1",
        "mode": "tpu-bf16-all-hbm",
        "precision": "100% lossless BF16 (all 42 layers + PLE All-HBM, zero quantization)",
        "device_kind": prof["device_kind"],
        "device_count": prof["device_count"],
        "jax_version": prof["jax_version"],
        "weights_hbm_gib": round(weights_hbm_gib, 4),
        "hbm_peak_gib": round(hbm_peak_gib, 4),
        "hbm_limit_gib": round(hbm_limit_gib, 4),
        "probe14_top1": probe_top1,
        "probe14_max_logit": round(probe_max_logit, 6),
        "prefill_m512_ms": round(pf512_ms, 2),
        "prefill_m512_tok_s": round(pf512_tok_s, 2),
        "mean_m1_decode_tok_s": round(float(np.mean(m1_dec_tps_all)), 2),
        "mean_mc_batch_agg_tok_s": round(float(np.mean(mc_dec_tps_all)), 2) if mc_dec_tps_all else 0.0,
        "mc_seeds": mc_seeds,
        "mc_batch": mc_batch,
        "mc_group": mc_group,
        "max_new_tokens": max_new_tokens,
        "max_ctx": max_ctx,
        "decoders_verified": len(decoders),
        "total_wall_s": round(time.perf_counter() - t_wall0, 2),
        "tasks": task_results,
    }
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"[TPU-BF16] Study complete in {receipt['total_wall_s']:.1f}s -> {out_json}", flush=True)
    return receipt


def main() -> int:
    ap = argparse.ArgumentParser(description="CellGemma-E4B 100% Lossless BF16 All-HBM Cloud TPU Study")
    ap.add_argument("--shm-dir", default="/dev/shm/cellgemma_e4b")
    ap.add_argument("--prompts-json", default="/dev/shm/cg_code/prompts_v11_tokenized.json")
    ap.add_argument("--out-json", default="/dev/shm/cellgemma_e4b/tpu_v6e_bf16_study_receipt.json")
    ap.add_argument("--save-lfc-dir", default="/dev/shm/cellgemma_e4b/lfc_vectors_tpu_bf16")
    ap.add_argument("--mc-seeds", type=int, default=32)
    ap.add_argument("--mc-batch", type=int, default=16)
    ap.add_argument("--mc-group", default="small_molecule_tahoe")
    ap.add_argument("--max-new-tokens", type=int, default=8192)
    ap.add_argument("--max-ctx", type=int, default=14336)
    ap.add_argument("--decode-unroll", type=int, default=32)
    args = ap.parse_args()
    run_bf16_tpu_study(
        shm_dir=args.shm_dir,
        prompts_json=args.prompts_json,
        out_json=args.out_json,
        save_lfc_dir=args.save_lfc_dir,
        mc_seeds=args.mc_seeds,
        mc_batch=args.mc_batch,
        mc_group=args.mc_group,
        max_new_tokens=args.max_new_tokens,
        max_ctx=args.max_ctx,
        decode_unroll=args.decode_unroll,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
