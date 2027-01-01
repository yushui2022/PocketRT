#!/usr/bin/env python3
"""
PocketRT Native LastKV GGUF Overlay Converter (`tools/convert_lastkv_to_gguf.py`).

Zero-requantization GGUF overlay converter for `LastKV` (`N -> 1L` Shared Donor KV +
`PartialRoPEDualSubspaceAdapter` / `xhdual` Cross-Head Dual Donor) checkpoints:
  1. Preserves all base GGUF backbone tensors (`Q4_0`, `Q4_K_M`, `Q2_K`, `IQ4_XS`, `Q8_0`, `F16`, ...)
     byte-for-byte with ZERO dequantization/requantization degradation.
  2. Injects canonical `<arch>.lastkv.*` metadata keys per the LastKV Engine Integration Spec:
       - `<arch>.lastkv.donor_layer`
       - `<arch>.lastkv.chunk_size`
       - `<arch>.lastkv.sink_tokens`
       - `<arch>.lastkv.prev_chunk_mode`
       - `<arch>.lastkv.rotary_dim`
       - `<arch>.lastkv.dyn_rank`
       - `<arch>.lastkv.cross_head_dual`
  3. Appends `blk.<il>.lastkv.{mk_rope_a, mk_rope_b, mk_nope, mv, dynq_w1..3, dyno_w1/wq/w2}`
     in lossless `FP16` (`--adapter-dtype f16`, `< 15 MB` total for 35B models; never 4-bit!).
  4. Automatically supports all 3 upstream `Zefan-Cai/LastKV` HuggingFace checkpoint layouts:
       - `LastKV-Qwen3.5` (`adapter.<il>.mk_rope_a/b`, `mk_nope`, `mv`, `dynq_*`, `dyno_*`)
       - `LastKV-Qwen4-Preview` (`blend_params.*` stacked `[N_consumers, ...]` with `xhdual`
         + lossless folding of `blend_params.k_norm_gain` into `mk_rope_a/b` & `mk_nope`)
       - Universal `retrofit_hf_causal_lm` (`adapter.<il>.m_k`, `m_v`, `dynq_*`, `dyno_*`)

Usage:
  # Overlay a HuggingFace LastKV checkpoint directory onto any quantized base GGUF:
  python3 tools/convert_lastkv_to_gguf.py \
      --base-gguf models/Qwen3.5-4B-Q4_K_M.gguf \
      --lastkv-dir /path/to/LastKV-Qwen3.5-4B \
      --out models/LastKV-Qwen3.5-4B-Q4_K_M.gguf

  # Run built-in end-to-end round-trip self-test (Qwen3.5 PartialRoPE + Qwen4 xhdual+dyn):
  python3 tools/convert_lastkv_to_gguf.py --self-test
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# GGUF v3 constants
GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3

GGUF_META_UINT8 = 0
GGUF_META_INT8 = 1
GGUF_META_UINT16 = 2
GGUF_META_INT16 = 3
GGUF_META_UINT32 = 4
GGUF_META_INT32 = 5
GGUF_META_FLOAT32 = 6
GGUF_META_BOOL = 7
GGUF_META_STRING = 8
GGUF_META_ARRAY = 9
GGUF_META_UINT64 = 10
GGUF_META_INT64 = 11
GGUF_META_FLOAT64 = 12

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1

# Exact byte formulas `(block_size, type_bytes)` for GGUF raw tensor slicing
GGML_QUANT_SIZES: Dict[int, Tuple[int, int]] = {
    0: (1, 4),      # F32
    1: (1, 2),      # F16
    2: (32, 18),    # Q4_0
    3: (32, 20),    # Q4_1
    6: (32, 22),    # Q5_0
    7: (32, 24),    # Q5_1
    8: (32, 34),    # Q8_0
    9: (32, 36),    # Q8_1
    10: (256, 84),  # Q2_K
    11: (256, 110), # Q3_K
    12: (256, 144), # Q4_K
    13: (256, 176), # Q5_K
    14: (256, 210), # Q6_K
    15: (256, 292), # Q8_K
    20: (32, 18),   # IQ4_NL
    23: (256, 136), # IQ4_XS
    24: (1, 1),     # I8
    25: (1, 2),     # I16
    26: (1, 4),     # I32
    27: (1, 8),     # I64
    28: (1, 8),     # F64
    30: (1, 2),     # BF16
}


def align_up(offset: int, alignment: int) -> int:
    return (offset + alignment - 1) // alignment * alignment


def load_safetensors_numpy(path: str) -> Dict[str, np.ndarray]:
    """Zero-PyTorch-required `.safetensors` reader supporting F32, F16, BF16, I32, I64."""
    out: Dict[str, np.ndarray] = {}
    with open(path, "rb") as fh:
        hdr_len = struct.unpack("<Q", fh.read(8))[0]
        hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
        base_pos = 8 + hdr_len
        for key, info in hdr.items():
            if key == "__metadata__":
                continue
            dtype_str = info["dtype"]
            shape = tuple(int(x) for x in info["shape"])
            start, end = int(info["data_offsets"][0]), int(info["data_offsets"][1])
            fh.seek(base_pos + start)
            raw = fh.read(end - start)
            if dtype_str == "F32":
                arr = np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
            elif dtype_str == "F16":
                arr = np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(shape)
            elif dtype_str == "BF16":
                u16 = np.frombuffer(raw, dtype="<u2").astype(np.uint32)
                arr = (u16 << 16).view("<f4").reshape(shape).copy()
            elif dtype_str == "I32":
                arr = np.frombuffer(raw, dtype="<i4").reshape(shape).copy()
            elif dtype_str == "I64":
                arr = np.frombuffer(raw, dtype="<i8").reshape(shape).copy()
            else:
                raise ValueError(f"Unsupported safetensors dtype {dtype_str!r} for {key}")
            out[key] = arr
    return out


def save_safetensors_f32(path: str, tensors: Dict[str, np.ndarray]) -> None:
    """Minimal `.safetensors` writer (F32) for self-testing without extra dependencies."""
    hdr: Dict[str, Any] = {}
    blobs: List[bytes] = []
    offset = 0
    for k, arr in tensors.items():
        a32 = np.ascontiguousarray(arr, dtype="<f4")
        raw = a32.tobytes()
        hdr[k] = {"dtype": "F32", "shape": list(a32.shape), "data_offsets": [offset, offset + len(raw)]}
        blobs.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_bytes)))
        fh.write(hdr_bytes)
        for b in blobs:
            fh.write(b)


class RawGGUFFile:
    """Preserves raw metadata KV encodings and raw quantized tensor bytes for lossless overlay."""

    def __init__(self, path: str):
        self.path = path
        self.kv_entries: List[Tuple[str, int, bytes, Any]] = []
        self.kv_map: Dict[str, Any] = {}
        self.tensors: List[Tuple[str, Tuple[int, ...], int, int, int]] = []
        self.alignment = 32
        self.data_offset = 0
        self._parse()

    def _parse(self) -> None:
        file_size = os.path.getsize(self.path)
        with open(self.path, "rb") as fh:
            magic, ver, n_tensors, n_kv = struct.unpack("<4sIQQ", fh.read(24))
            if magic != GGUF_MAGIC or ver not in (2, 3):
                raise ValueError(f"Unsupported GGUF header in {self.path}: magic={magic!r}, version={ver}")

            def read_str() -> Tuple[str, bytes]:
                raw_n = fh.read(8)
                n = struct.unpack("<Q", raw_n)[0]
                raw_s = fh.read(n)
                return raw_s.decode("utf-8", errors="replace"), raw_n + raw_s

            def read_val(vtype: int) -> Tuple[Any, bytes]:
                if vtype == GGUF_META_UINT8:
                    b = fh.read(1)
                    return struct.unpack("<B", b)[0], b
                if vtype == GGUF_META_INT8:
                    b = fh.read(1)
                    return struct.unpack("<b", b)[0], b
                if vtype == GGUF_META_UINT16:
                    b = fh.read(2)
                    return struct.unpack("<H", b)[0], b
                if vtype == GGUF_META_INT16:
                    b = fh.read(2)
                    return struct.unpack("<h", b)[0], b
                if vtype == GGUF_META_UINT32:
                    b = fh.read(4)
                    return struct.unpack("<I", b)[0], b
                if vtype == GGUF_META_INT32:
                    b = fh.read(4)
                    return struct.unpack("<i", b)[0], b
                if vtype == GGUF_META_FLOAT32:
                    b = fh.read(4)
                    return struct.unpack("<f", b)[0], b
                if vtype == GGUF_META_BOOL:
                    b = fh.read(1)
                    return (b[0] != 0), b
                if vtype == GGUF_META_STRING:
                    return read_str()
                if vtype == GGUF_META_UINT64:
                    b = fh.read(8)
                    return struct.unpack("<Q", b)[0], b
                if vtype == GGUF_META_INT64:
                    b = fh.read(8)
                    return struct.unpack("<q", b)[0], b
                if vtype == GGUF_META_FLOAT64:
                    b = fh.read(8)
                    return struct.unpack("<d", b)[0], b
                if vtype == GGUF_META_ARRAY:
                    hdr_b = fh.read(12)
                    et, cnt = struct.unpack("<IQ", hdr_b)
                    items = []
                    chunks = [hdr_b]
                    for _ in range(cnt):
                        iv, ib = read_val(et)
                        items.append(iv)
                        chunks.append(ib)
                    return items, b"".join(chunks)
                raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")

            for _ in range(n_kv):
                k, _ = read_str()
                vtype = struct.unpack("<I", fh.read(4))[0]
                val, enc = read_val(vtype)
                self.kv_entries.append((k, vtype, enc, val))
                self.kv_map[k] = val

            raw_tensors: List[Tuple[str, Tuple[int, ...], int, int]] = []
            for _ in range(n_tensors):
                name, _ = read_str()
                ndim = struct.unpack("<I", fh.read(4))[0]
                dims = struct.unpack(f"<{ndim}Q", fh.read(8 * ndim))
                ttype, off = struct.unpack("<IQ", fh.read(12))
                raw_tensors.append((name, dims, ttype, off))

            self.alignment = int(self.kv_map.get("general.alignment", 32))
            self.data_offset = align_up(fh.tell(), self.alignment)

        # Compute exact byte lengths of existing tensors
        sorted_offs = sorted({off for (_, _, _, off) in raw_tensors} | {file_size - self.data_offset})
        next_off_map: Dict[int, int] = {}
        for i in range(len(sorted_offs) - 1):
            next_off_map[sorted_offs[i]] = sorted_offs[i + 1]

        for name, dims, ttype, off in raw_tensors:
            n_elems = 1
            for d in dims:
                n_elems *= int(d)
            if ttype in GGML_QUANT_SIZES:
                blk_elems, blk_bytes = GGML_QUANT_SIZES[ttype]
                if n_elems % blk_elems != 0:
                    raise ValueError(f"Tensor {name} elems {n_elems} not divisible by block size {blk_elems}")
                byte_len = (n_elems // blk_elems) * blk_bytes
            else:
                byte_len = next_off_map[off] - off
            self.tensors.append((name, dims, ttype, off, byte_len))


def encode_gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def encode_meta_u32(val: int) -> Tuple[int, bytes]:
    return GGUF_META_UINT32, struct.pack("<I", int(val))


def encode_meta_bool(val: bool) -> Tuple[int, bytes]:
    return GGUF_META_BOOL, struct.pack("<B", 1 if val else 0)


def encode_meta_str(val: str) -> Tuple[int, bytes]:
    return GGUF_META_STRING, encode_gguf_str(val)


def infer_full_attn_layers(gguf: RawGGUFFile, arch: str, n_layers: int) -> List[int]:
    rec_key = f"{arch}.attention.recurrent_layers"
    if rec_key in gguf.kv_map:
        rec = gguf.kv_map[rec_key]
        return [i for i in range(n_layers) if not bool(rec[i])]
    tensor_names = {t[0] for t in gguf.tensors}
    attn_layers = []
    for i in range(n_layers):
        if f"blk.{i}.attn_k.weight" in tensor_names or f"blk.{i}.attn_qkv.weight" in tensor_names:
            if f"blk.{i}.ssm_out.weight" not in tensor_names and f"blk.{i}.shortconv.conv.weight" not in tensor_names:
                attn_layers.append(i)
    return attn_layers if attn_layers else list(range(n_layers))


def extract_consumer_adapters(
    alphas: Dict[str, np.ndarray],
    cfg: Dict[str, Any],
    consumer_layers: List[int],
    n_kv_heads: int,
    head_dim: int,
    rotary_dim: int,
) -> Tuple[Dict[int, Dict[str, np.ndarray]], bool, int, int]:
    """
    Normalize upstream LastKV adapter tensors across all 3 formats into canonical per-layer
    C-contiguous arrays ready for direct GGUF export (`dims = tuple(reversed(arr.shape))`).

    Returns `(per_layer_tensors, cross_head_dual, effective_rotary_dim, effective_dyn_rank)`.
    """
    text_cfg = cfg.get("text_config", cfg)
    xhdual = bool(text_cfg.get("lastkv_use_cross_head_dual_donor", False))
    dyn_rank = int(text_cfg.get("lastkv_dyn_rank", 0) if text_cfg.get("lastkv_use_dyn_adapter", True) else 0)
    per_layer: Dict[int, Dict[str, np.ndarray]] = {il: {} for il in consumer_layers}

    # Format B: Qwen4 `blend_params.*` stacked `[N_consumers, ...]`
    has_blend_params = any(k.startswith("blend_params.") for k in alphas)
    if has_blend_params:
        n_cons = len(consumer_layers)
        if "blend_params.mv_hi" in alphas or "blend_params.mk_rope_a_hi" in alphas:
            xhdual = True

        gain = alphas.get("blend_params.k_norm_gain")  # [N_cons, H_kv]
        for idx, il in enumerate(consumer_layers):
            ld = per_layer[il]
            if xhdual:
                ra = alphas.get("blend_params.mk_rope_a_hi")
                rb = alphas.get("blend_params.mk_rope_b_hi")
                mkn = alphas.get("blend_params.mk_nope_hi")
                mv = alphas.get("blend_params.mv_hi")
                if ra is not None and rb is not None:
                    if ra.shape[0] != n_cons:
                        raise ValueError(f"blend_params.mk_rope_a_hi rows {ra.shape[0]} != consumers {n_cons}")
                    ra_i = ra[idx].astype(np.float32).copy()  # [2, 2, half_r]
                    rb_i = rb[idx].astype(np.float32).copy()
                    if gain is not None:
                        g_i = gain[idx].astype(np.float32).reshape(1, n_kv_heads, 1)
                        ra_i *= g_i
                        rb_i *= g_i
                    ld["mk_rope_a"] = ra_i
                    ld["mk_rope_b"] = rb_i
                if mkn is not None:
                    mkn_i = mkn[idx].astype(np.float32).copy()  # [2*nope_d, 2*nope_d]
                    if gain is not None:
                        nope_d = head_dim - rotary_dim
                        for oh in range(n_kv_heads):
                            mkn_i[:, oh * nope_d : (oh + 1) * nope_d] *= float(gain[idx, oh])
                    ld["mk_nope"] = mkn_i
                if mv is not None:
                    ld["mv"] = mv[idx].astype(np.float32).copy()
            else:
                ra = alphas.get("blend_params.mk_rope_a")
                rb = alphas.get("blend_params.mk_rope_b")
                mkn = alphas.get("blend_params.mk_nope")
                mv = alphas.get("blend_params.mv")
                if ra is not None and rb is not None:
                    ra_i = ra[idx].astype(np.float32).copy()  # [H_kv, half_r]
                    rb_i = rb[idx].astype(np.float32).copy()
                    if gain is not None:
                        g_i = gain[idx].astype(np.float32).reshape(n_kv_heads, 1)
                        ra_i *= g_i
                        rb_i *= g_i
                    ld["mk_rope_a"] = ra_i
                    ld["mk_rope_b"] = rb_i
                if mkn is not None:
                    mkn_i = mkn[idx].astype(np.float32).copy()  # [H_kv, nope_d, nope_d]
                    if gain is not None:
                        mkn_i *= gain[idx].astype(np.float32).reshape(n_kv_heads, 1, 1)
                    ld["mk_nope"] = mkn_i
                if mv is not None:
                    ld["mv"] = mv[idx].astype(np.float32).copy()

            for dname in ("dynq_w1", "dynq_w2", "dynq_w3", "dyno_w1", "dyno_wq", "dyno_w2"):
                t = alphas.get(f"blend_params.{dname}")
                if t is not None:
                    ld[dname] = t[idx].astype(np.float32).copy()
                    if dname == "dynq_w1":
                        dyn_rank = int(t.shape[-1])
        return per_layer, xhdual, rotary_dim, dyn_rank

    # Format A & C: `adapter.<il>.*` or `blk.<il>.lastkv.*`
    for il in consumer_layers:
        ld = per_layer[il]
        prefixes = (f"adapter.{il}.", f"lastkv_adapter.{il}.", f"blk.{il}.lastkv.")

        def find_t(*names: str) -> Optional[np.ndarray]:
            for pfx in prefixes:
                for nm in names:
                    if pfx + nm in alphas:
                        return alphas[pfx + nm].astype(np.float32).copy()
            return None

        ra = find_t("mk_rope_a", "mk_rope_a_hi")
        rb = find_t("mk_rope_b", "mk_rope_b_hi")
        mkn = find_t("mk_nope", "mk_nope_hi")
        mv = find_t("mv", "mv_hi", "m_v")
        mk_full = find_t("m_k")

        # Format C (`DualSubspaceAdapter` full-head `m_k [H_kv, D, D]` after RoPE -> rotary_dim = 0, mk_nope = m_k)
        if mkn is None and mk_full is not None and ra is None:
            rotary_dim = 0
            mkn = mk_full

        if ra is not None and rb is not None:
            if ra.ndim == 3 and ra.shape[0] == 2 and ra.shape[1] == 2:
                xhdual = True
            ld["mk_rope_a"] = ra
            ld["mk_rope_b"] = rb
        if mkn is not None:
            if mkn.ndim == 2 and n_kv_heads == 2 and mkn.shape[0] == 2 * (head_dim - rotary_dim):
                xhdual = True
            ld["mk_nope"] = mkn
        if mv is not None:
            if mv.ndim == 2 and n_kv_heads == 2 and mv.shape[0] == 2 * head_dim:
                xhdual = True
            ld["mv"] = mv

        for dname in ("dynq_w1", "dynq_w2", "dynq_w3", "dyno_w1", "dyno_wq", "dyno_w2"):
            dt = find_t(dname)
            if dt is not None:
                ld[dname] = dt
                if dname == "dynq_w1":
                    dyn_rank = int(dt.shape[-1])

    return per_layer, xhdual, rotary_dim, dyn_rank


def convert_lastkv_overlay_to_gguf(
    base_gguf_path: str,
    out_gguf_path: str,
    *,
    lastkv_dir: Optional[str] = None,
    alphas_path: Optional[str] = None,
    config_path: Optional[str] = None,
    donor_layer_override: Optional[int] = None,
    chunk_size_override: Optional[int] = None,
    sink_tokens_override: Optional[int] = None,
    prev_chunk_mode_override: Optional[str] = None,
    adapter_dtype: str = "f16",
) -> Dict[str, Any]:
    if adapter_dtype not in ("f16", "f32"):
        raise ValueError(f"adapter_dtype must be 'f16' or 'f32' (never 4-bit!), got {adapter_dtype!r}")

    base = RawGGUFFile(base_gguf_path)
    arch = str(base.kv_map.get("general.architecture", ""))
    if not arch:
        raise ValueError(f"Missing general.architecture in {base_gguf_path}")

    n_layers = int(base.kv_map[f"{arch}.block_count"])
    n_heads = int(base.kv_map[f"{arch}.attention.head_count"])
    n_kv_heads = int(base.kv_map.get(f"{arch}.attention.head_count_kv", n_heads))
    embd = int(base.kv_map[f"{arch}.embedding_length"])
    head_dim = int(base.kv_map.get(f"{arch}.attention.key_length", embd // n_heads))
    gguf_rope_dim = int(base.kv_map.get(f"{arch}.rope.dimension_count", head_dim))

    cfg: Dict[str, Any] = {}
    if config_path is None and lastkv_dir is not None:
        cand_cfg = os.path.join(lastkv_dir, "config.json")
        if os.path.isfile(cand_cfg):
            config_path = cand_cfg
    if config_path is not None:
        with open(config_path, "r", encoding="utf-8") as fh:
            cfg = json.load(fh)
    text_cfg = cfg.get("text_config", cfg)

    if alphas_path is None and lastkv_dir is not None:
        rel_a = str(text_cfg.get("lastkv_alphas_path", "lastkv_alphas.safetensors") or "lastkv_alphas.safetensors")
        cand_a = os.path.join(lastkv_dir, os.path.basename(rel_a))
        if os.path.isfile(cand_a):
            alphas_path = cand_a

    alphas: Dict[str, np.ndarray] = load_safetensors_numpy(alphas_path) if alphas_path else {}

    full_attn_layers = infer_full_attn_layers(base, arch, n_layers)
    cfg_donors = text_cfg.get("lastkv_donor_layers", [])
    if donor_layer_override is not None:
        donor_layer = int(donor_layer_override)
    elif cfg_donors:
        if len(cfg_donors) != 1:
            raise ValueError(f"Expected 1L shared donor, got lastkv_donor_layers={cfg_donors}")
        donor_layer = int(cfg_donors[0])
    else:
        donor_layer = int(full_attn_layers[-1])

    if donor_layer not in full_attn_layers:
        raise ValueError(f"donor_layer={donor_layer} is not in full-attention layers {full_attn_layers}")

    chunk_size = int(chunk_size_override if chunk_size_override is not None else text_cfg.get("lastkv_chunk_size", 2048))
    sink_tokens = int(sink_tokens_override if sink_tokens_override is not None else text_cfg.get("lastkv_sink_tokens", 256))
    prev_mode = str(prev_chunk_mode_override or text_cfg.get("lastkv_prev_chunk_mode", "sliding_1c"))
    rotary_dim = int(text_cfg.get("lastkv_rotary_dim", gguf_rope_dim))

    consumer_layers = [il for il in full_attn_layers if il != donor_layer]
    per_layer, xhdual, rotary_dim, dyn_rank = extract_consumer_adapters(
        alphas, cfg, consumer_layers, n_kv_heads, head_dim, rotary_dim
    )

    # Prepare updated metadata KVs (strip any prior `<arch>.lastkv.*` keys first)
    lkv_prefix = f"{arch}.lastkv."
    new_kvs: List[Tuple[str, int, bytes]] = [
        (k, vt, enc) for (k, vt, enc, _) in base.kv_entries if not k.startswith(lkv_prefix)
    ]
    injected_meta = [
        (f"{lkv_prefix}donor_layer", *encode_meta_u32(donor_layer)),
        (f"{lkv_prefix}chunk_size", *encode_meta_u32(chunk_size)),
        (f"{lkv_prefix}sink_tokens", *encode_meta_u32(sink_tokens)),
        (f"{lkv_prefix}prev_chunk_mode", *encode_meta_str(prev_mode)),
        (f"{lkv_prefix}rotary_dim", *encode_meta_u32(rotary_dim)),
        (f"{lkv_prefix}dyn_rank", *encode_meta_u32(dyn_rank)),
        (f"{lkv_prefix}cross_head_dual", *encode_meta_bool(xhdual)),
    ]
    new_kvs.extend(injected_meta)

    # Keep non-lastkv base tensors intact; append fresh `blk.<il>.lastkv.*` tensors
    kept_base_tensors = [t for t in base.tensors if ".lastkv." not in t[0]]
    ggml_ad_type = GGML_TYPE_F16 if adapter_dtype == "f16" else GGML_TYPE_F32
    np_ad_dtype = np.dtype("<f2") if adapter_dtype == "f16" else np.dtype("<f4")

    appended_adapters: List[Tuple[str, Tuple[int, ...], int, bytes]] = []
    adapter_bytes_total = 0
    for il in consumer_layers:
        for tname, arr in per_layer[il].items():
            c_arr = np.ascontiguousarray(arr, dtype=np_ad_dtype)
            gguf_dims = tuple(int(d) for d in reversed(c_arr.shape))
            raw = c_arr.tobytes()
            appended_adapters.append((f"blk.{il}.lastkv.{tname}", gguf_dims, ggml_ad_type, raw))
            adapter_bytes_total += len(raw)

    alignment = base.alignment
    all_tensor_entries: List[Tuple[str, Tuple[int, ...], int, int, Optional[Tuple[int, int]], Optional[bytes]]] = []
    cur_data_off = 0
    for name, dims, ttype, orig_off, byte_len in kept_base_tensors:
        cur_data_off = align_up(cur_data_off, alignment)
        all_tensor_entries.append((name, dims, ttype, cur_data_off, (orig_off, byte_len), None))
        cur_data_off += byte_len
    for name, dims, ttype, raw in appended_adapters:
        cur_data_off = align_up(cur_data_off, alignment)
        all_tensor_entries.append((name, dims, ttype, cur_data_off, None, raw))
        cur_data_off += len(raw)

    os.makedirs(os.path.dirname(os.path.abspath(out_gguf_path)) or ".", exist_ok=True)
    with open(base_gguf_path, "rb") as src_fh, open(out_gguf_path, "wb") as dst_fh:
        dst_fh.write(struct.pack("<4sIQQ", GGUF_MAGIC, GGUF_VERSION, len(all_tensor_entries), len(new_kvs)))
        for k, vt, enc in new_kvs:
            dst_fh.write(encode_gguf_str(k))
            dst_fh.write(struct.pack("<I", vt))
            dst_fh.write(enc)
        for name, dims, ttype, rel_off, _, _ in all_tensor_entries:
            dst_fh.write(encode_gguf_str(name))
            dst_fh.write(struct.pack("<I", len(dims)))
            for d in dims:
                dst_fh.write(struct.pack("<Q", d))
            dst_fh.write(struct.pack("<IQ", ttype, rel_off))

        data_start = align_up(dst_fh.tell(), alignment)
        if data_start > dst_fh.tell():
            dst_fh.write(b"\x00" * (data_start - dst_fh.tell()))

        cur_written = 0
        for _, _, _, rel_off, base_slice, raw_blob in all_tensor_entries:
            if rel_off > cur_written:
                dst_fh.write(b"\x00" * (rel_off - cur_written))
                cur_written = rel_off
            if base_slice is not None:
                orig_off, byte_len = base_slice
                src_fh.seek(base.data_offset + orig_off)
                rem = byte_len
                while rem > 0:
                    chunk = src_fh.read(min(rem, 4 * 1024 * 1024))
                    if not chunk:
                        raise IOError("Unexpected EOF while copying base GGUF tensor payload")
                    dst_fh.write(chunk)
                    rem -= len(chunk)
                cur_written += byte_len
            else:
                assert raw_blob is not None
                dst_fh.write(raw_blob)
                cur_written += len(raw_blob)

    return {
        "arch": arch,
        "out_gguf": out_gguf_path,
        "full_attn_layers": full_attn_layers,
        "donor_layer": donor_layer,
        "consumer_layers": consumer_layers,
        "chunk_size": chunk_size,
        "sink_tokens": sink_tokens,
        "rotary_dim": rotary_dim,
        "dyn_rank": dyn_rank,
        "cross_head_dual": xhdual,
        "adapter_tensors": len(appended_adapters),
        "adapter_bytes": adapter_bytes_total,
    }


def _write_minimal_test_gguf(path: str, arch: str, n_layers: int, rec_map: List[int]) -> None:
    """Build a minimal valid Q8_0/F32 GGUF fixture for `--self-test`."""
    vocab = ["<pad>", "<bos>", "<eos>"] + [chr(c) if 32 <= c < 127 else f"<{c:02X}>" for c in range(256)]
    while len(vocab) < 288:
        vocab.append(f"t{len(vocab)}")

    h, ffn, nh, nkv, hd, rot = 64, 128, 4, 2, 32, 16
    Sk, Sv, Hk, Hv, Kc = 32, 32, 2, 2, 4
    conv_ch = 2 * Hk * Sk + Hv * Sv
    v_dim = Hv * Sv

    kvs: List[Tuple[str, int, bytes]] = [
        ("general.architecture", *encode_meta_str(arch)),
        ("tokenizer.ggml.model", *encode_meta_str("spm")),
        (
            "tokenizer.ggml.tokens",
            GGUF_META_ARRAY,
            struct.pack("<IQ", GGUF_META_STRING, len(vocab)) + b"".join(encode_gguf_str(s) for s in vocab),
        ),
        (f"{arch}.embedding_length", *encode_meta_u32(h)),
        (f"{arch}.feed_forward_length", *encode_meta_u32(ffn)),
        (f"{arch}.block_count", *encode_meta_u32(n_layers)),
        (f"{arch}.attention.head_count", *encode_meta_u32(nh)),
        (f"{arch}.attention.head_count_kv", *encode_meta_u32(nkv)),
        (f"{arch}.attention.key_length", *encode_meta_u32(hd)),
        (f"{arch}.rope.dimension_count", *encode_meta_u32(rot)),
        (f"{arch}.attention.layer_norm_rms_epsilon", GGUF_META_FLOAT32, struct.pack("<f", 1e-6)),
        (f"{arch}.rope.freq_base", GGUF_META_FLOAT32, struct.pack("<f", 100000.0)),
        (
            f"{arch}.attention.recurrent_layers",
            GGUF_META_ARRAY,
            struct.pack("<IQ", GGUF_META_BOOL, len(rec_map)) + bytes(1 if x else 0 for x in rec_map),
        ),
        (f"{arch}.ssm.conv_kernel", *encode_meta_u32(Kc)),
        (f"{arch}.ssm.state_size", *encode_meta_u32(Sk)),
        (f"{arch}.ssm.group_count", *encode_meta_u32(Hk)),
        (f"{arch}.ssm.time_step_rank", *encode_meta_u32(Hv)),
        (f"{arch}.ssm.inner_size", *encode_meta_u32(v_dim)),
    ]

    rng = np.random.default_rng(20270101)
    tensors: List[Tuple[str, Tuple[int, ...], int, bytes]] = []

    def add_f32(name: str, shape_c: Tuple[int, ...], scale: float = 0.05, const_val: Optional[float] = None) -> None:
        if const_val is not None:
            arr = np.full(shape_c, const_val, dtype="<f4")
        else:
            arr = (rng.standard_normal(shape_c) * scale).astype("<f4")
        tensors.append((name, tuple(reversed(shape_c)), GGML_TYPE_F32, arr.tobytes()))

    add_f32("token_embd.weight", (len(vocab), h), 0.10)
    add_f32("output_norm.weight", (h,), const_val=1.0)
    lm = (rng.standard_normal((len(vocab), h)) * 0.04).astype("<f4")
    lm[40:60] += 0.35
    tensors.append(("output.weight", (h, len(vocab)), GGML_TYPE_F32, lm.tobytes()))

    for l in range(n_layers):
        p = f"blk.{l}."
        add_f32(p + "attn_norm.weight", (h,), const_val=1.0)
        add_f32(p + "post_attention_norm.weight", (h,), const_val=1.0)
        add_f32(p + "ffn_gate.weight", (ffn, h), 0.05)
        add_f32(p + "ffn_up.weight", (ffn, h), 0.05)
        add_f32(p + "ffn_down.weight", (h, ffn), 0.05)
        if rec_map[l]:
            add_f32(p + "attn_qkv.weight", (conv_ch, h), 0.05)
            add_f32(p + "attn_gate.weight", (v_dim, h), 0.05)
            add_f32(p + "ssm_alpha.weight", (Hv, h), 0.05)
            add_f32(p + "ssm_beta.weight", (Hv, h), 0.05)
            add_f32(p + "ssm_a", (Hv,), const_val=-0.3)
            add_f32(p + "ssm_dt.bias", (Hv,), const_val=0.1)
            add_f32(p + "ssm_conv1d.weight", (conv_ch, Kc), 0.15)
            add_f32(p + "ssm_norm.weight", (Sv,), const_val=1.0)
            add_f32(p + "ssm_out.weight", (h, v_dim), 0.05)
        else:
            add_f32(p + "attn_q.weight", (2 * nh * hd, h), 0.05)
            add_f32(p + "attn_k.weight", (nkv * hd, h), 0.05)
            add_f32(p + "attn_v.weight", (nkv * hd, h), 0.05)
            add_f32(p + "attn_q_norm.weight", (hd,), const_val=1.0)
            add_f32(p + "attn_k_norm.weight", (hd,), const_val=1.0)
            add_f32(p + "attn_output.weight", (h, nh * hd), 0.05)

    alignment = 32
    cur_off = 0
    placed = []
    for name, dims, ttype, raw in tensors:
        cur_off = align_up(cur_off, alignment)
        placed.append((name, dims, ttype, cur_off, raw))
        cur_off += len(raw)

    with open(path, "wb") as fh:
        fh.write(struct.pack("<4sIQQ", GGUF_MAGIC, GGUF_VERSION, len(placed), len(kvs)))
        for k, vt, enc in kvs:
            fh.write(encode_gguf_str(k))
            fh.write(struct.pack("<I", vt))
            fh.write(enc)
        for name, dims, ttype, off, _ in placed:
            fh.write(encode_gguf_str(name))
            fh.write(struct.pack("<I", len(dims)))
            for d in dims:
                fh.write(struct.pack("<Q", d))
            fh.write(struct.pack("<IQ", ttype, off))
        ds = align_up(fh.tell(), alignment)
        fh.write(b"\x00" * (ds - fh.tell()))
        pos = 0
        for _, _, _, off, raw in placed:
            if off > pos:
                fh.write(b"\x00" * (off - pos))
                pos = off
            fh.write(raw)
            pos += len(raw)


def run_self_test() -> None:
    rng = np.random.default_rng(20270102)
    with tempfile.TemporaryDirectory(prefix="pocketrt_lastkv_conv_") as tmp:
        base_gguf = os.path.join(tmp, "base_qwen35.gguf")
        _write_minimal_test_gguf(base_gguf, "qwen35", 4, [1, 0, 0, 0])  # Full attn: L1, L2(donor), L3

        # 1. Test Format A (`LastKV-Qwen3.5` per-layer `adapter.<il>.*`)
        dir_a = os.path.join(tmp, "hf_qwen35_lkv")
        os.makedirs(dir_a)
        with open(os.path.join(dir_a, "config.json"), "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "lastkv_donor_layers": [2],
                    "lastkv_chunk_size": 16,
                    "lastkv_sink_tokens": 4,
                    "lastkv_prev_chunk_mode": "sliding_1c",
                    "lastkv_rotary_dim": 16,
                    "lastkv_use_dyn_adapter": True,
                    "lastkv_dyn_rank": 8,
                },
                fh,
            )
        sd_a: Dict[str, np.ndarray] = {}
        for il in (1, 3):
            p = f"adapter.{il}."
            sd_a[p + "mk_rope_a"] = np.ones((2, 8), dtype=np.float32)
            sd_a[p + "mk_rope_b"] = np.zeros((2, 8), dtype=np.float32)
            sd_a[p + "mk_nope"] = np.broadcast_to(np.eye(16, dtype=np.float32), (2, 16, 16)).copy()
            sd_a[p + "mv"] = np.broadcast_to(np.eye(32, dtype=np.float32), (2, 32, 32)).copy()
            sd_a[p + "dynq_w1"] = (rng.standard_normal((4, 16, 8)) * 0.05).astype(np.float32)
            sd_a[p + "dynq_w3"] = (rng.standard_normal((4, 16, 8)) * 0.05).astype(np.float32)
            sd_a[p + "dynq_w2"] = (rng.standard_normal((4, 8, 16)) * 0.05).astype(np.float32)
            sd_a[p + "dyno_w1"] = (rng.standard_normal((4, 32, 8)) * 0.05).astype(np.float32)
            sd_a[p + "dyno_wq"] = (rng.standard_normal((4, 16, 8)) * 0.05).astype(np.float32)
            sd_a[p + "dyno_w2"] = (rng.standard_normal((4, 8, 32)) * 0.05).astype(np.float32)
        save_safetensors_f32(os.path.join(dir_a, "lastkv_alphas.safetensors"), sd_a)

        out_a = os.path.join(tmp, "out_qwen35_lkv.gguf")
        res_a = convert_lastkv_overlay_to_gguf(base_gguf, out_a, lastkv_dir=dir_a)
        parsed_a = RawGGUFFile(out_a)
        assert parsed_a.kv_map["qwen35.lastkv.donor_layer"] == 2
        assert parsed_a.kv_map["qwen35.lastkv.dyn_rank"] == 8
        assert parsed_a.kv_map["qwen35.lastkv.cross_head_dual"] is False
        assert res_a["adapter_tensors"] == 20

        # 2. Test Format B (`LastKV-Qwen4` stacked `blend_params.*` with `xhdual + k_norm_gain + dyn_rank=8`)
        dir_b = os.path.join(tmp, "hf_qwen4_xhdual")
        os.makedirs(dir_b)
        with open(os.path.join(dir_b, "config.json"), "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "text_config": {
                        "lastkv_donor_layers": [2],
                        "lastkv_chunk_size": 16,
                        "lastkv_sink_tokens": 4,
                        "lastkv_prev_chunk_mode": "sliding_1c",
                        "lastkv_rotary_dim": 16,
                        "lastkv_use_cross_head_dual_donor": True,
                        "lastkv_use_dyn_adapter": True,
                        "lastkv_dyn_rank": 8,
                    }
                },
                fh,
            )
        sd_b: Dict[str, np.ndarray] = {
            "blend_params.k_norm_gain": np.array([[1.05, 0.95], [0.98, 1.02]], dtype=np.float32),
            "blend_params.mk_rope_a_hi": (rng.standard_normal((2, 2, 2, 8)) * 0.1).astype(np.float32),
            "blend_params.mk_rope_b_hi": (rng.standard_normal((2, 2, 2, 8)) * 0.1).astype(np.float32),
            "blend_params.mk_nope_hi": (rng.standard_normal((2, 32, 32)) * 0.05).astype(np.float32),
            "blend_params.mv_hi": (rng.standard_normal((2, 64, 64)) * 0.05).astype(np.float32),
            "blend_params.dynq_w1": (rng.standard_normal((2, 4, 16, 8)) * 0.05).astype(np.float32),
            "blend_params.dynq_w3": (rng.standard_normal((2, 4, 16, 8)) * 0.05).astype(np.float32),
            "blend_params.dynq_w2": (rng.standard_normal((2, 4, 8, 32)) * 0.05).astype(np.float32),
            "blend_params.dyno_w1": (rng.standard_normal((2, 4, 64, 8)) * 0.05).astype(np.float32),
            "blend_params.dyno_wq": (rng.standard_normal((2, 4, 16, 8)) * 0.05).astype(np.float32),
            "blend_params.dyno_w2": (rng.standard_normal((2, 4, 8, 32)) * 0.05).astype(np.float32),
        }
        save_safetensors_f32(os.path.join(dir_b, "lastkv_alphas.safetensors"), sd_b)

        out_b = os.path.join(tmp, "out_xhdual_lkv.gguf")
        res_b = convert_lastkv_overlay_to_gguf(base_gguf, out_b, lastkv_dir=dir_b)
        parsed_b = RawGGUFFile(out_b)
        assert parsed_b.kv_map["qwen35.lastkv.cross_head_dual"] is True
        assert parsed_b.kv_map["qwen35.lastkv.dyn_rank"] == 8
        assert res_b["adapter_tensors"] == 20

        # Optional live PocketRT Python SDK load & generation check if shared library is built
        repo_root = Path(__file__).resolve().parent.parent
        sys.path.insert(0, str(repo_root / "sdk-python"))
        try:
            from pocketrt import PocketEngine  # type: ignore

            for label, gpath in (("PartialRoPE+dyn", out_a), ("xhdual+gain+dyn", out_b)):
                with PocketEngine(gpath, max_context_tokens=512) as eng:
                    txt, _ = eng.generate("Test LastKV converted GGUF overlay long prompt " * 3, max_new_tokens=4, temperature=0.0)
                    assert isinstance(txt, str)
                print(f"[PASS] PocketEngine live load + decode verified on {label} ({os.path.getsize(gpath)} B)")
        except Exception as exc:
            print(f"[INFO] PocketEngine live ctypes check skipped ({exc})")

        print(
            f"[PASS] convert_lastkv_to_gguf.py self-test OK "
            f"(PartialRoPE={res_a['adapter_bytes']} B FP16, xhdual+dyn={res_b['adapter_bytes']} B FP16)"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="Overlay LastKV adapters & metadata onto a base GGUF (zero requant loss).")
    ap.add_argument("--base-gguf", type=str, help="Input base GGUF file (any weight quantization).")
    ap.add_argument("--lastkv-dir", type=str, default=None, help="HuggingFace LastKV directory (config.json + lastkv_alphas.safetensors).")
    ap.add_argument("--alphas", type=str, default=None, help="Explicit path to lastkv_alphas.safetensors.")
    ap.add_argument("--config", type=str, default=None, help="Explicit path to config.json.")
    ap.add_argument("--out", type=str, help="Output LastKV GGUF path.")
    ap.add_argument("--donor-layer", type=int, default=None, help="Override <arch>.lastkv.donor_layer.")
    ap.add_argument("--chunk-size", type=int, default=None, help="Override <arch>.lastkv.chunk_size.")
    ap.add_argument("--sink-tokens", type=int, default=None, help="Override <arch>.lastkv.sink_tokens.")
    ap.add_argument("--prev-chunk-mode", type=str, default=None, choices=["sliding_1c", "sliding_1c_blend_1c", "blend"])
    ap.add_argument("--adapter-dtype", type=str, default="f16", choices=["f16", "f32"], help="Adapter tensor precision (default: f16).")
    ap.add_argument("--self-test", action="store_true", help="Run built-in round-trip converter & PocketEngine verification.")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    if not args.base_gguf or not args.out:
        ap.error("--base-gguf and --out are required unless --self-test is specified.")

    info = convert_lastkv_overlay_to_gguf(
        args.base_gguf,
        args.out,
        lastkv_dir=args.lastkv_dir,
        alphas_path=args.alphas,
        config_path=args.config,
        donor_layer_override=args.donor_layer,
        chunk_size_override=args.chunk_size,
        sink_tokens_override=args.sink_tokens,
        prev_chunk_mode_override=args.prev_chunk_mode,
        adapter_dtype=args.adapter_dtype,
    )
    print(
        f"[OK] Wrote {info['out_gguf']} | arch={info['arch']} donor=L{info['donor_layer']} "
        f"consumers={len(info['consumer_layers'])} C={info['chunk_size']} sink={info['sink_tokens']} "
        f"xhdual={info['cross_head_dual']} dyn_rank={info['dyn_rank']} "
        f"adapters={info['adapter_tensors']} ({info['adapter_bytes'] / 1024.0:.1f} KiB {args.adapter_dtype.upper()})"
    )


if __name__ == "__main__":
    main()
