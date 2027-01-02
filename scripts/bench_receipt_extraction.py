#!/usr/bin/env python3
"""
PocketRT Offline Receipt JSON Extraction Accuracy & Latency Benchmark.

Evaluates 11 real-world receipts (10 official ICDAR-2019 SROIE scanned receipts +
1 Asprise McDonald's smartphone photo) under strict zero-network `prt_extract_json`.

Usage:
  python3 scripts/bench_receipt_extraction.py \
      --model ~/.cache/pocketrt/Qwen3VL-2B-Instruct-Q4_K_M.gguf \
      --mmproj ~/.cache/pocketrt/mmproj-Qwen3VL-2B-Instruct-F16.gguf
"""
import argparse
import ctypes
import json
import sys
import time
from pathlib import Path
from PIL import Image, ImageOps

REPO = Path(__file__).resolve().parent.parent
TEST_DIR = REPO / "tests/fixtures/receipts"


class EngineConfig(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("backend", ctypes.c_int),
        ("vision_accel", ctypes.c_int),
        ("memory_tier", ctypes.c_int),
        ("max_context_tokens", ctypes.c_uint32),
        ("max_image_slices", ctypes.c_uint32),
        ("num_threads", ctypes.c_uint32),
        ("max_dirty_ram_bytes", ctypes.c_uint64),
        ("coreml_vit_bundle_path", ctypes.c_char_p),
        ("qnn_plugin_lib_path", ctypes.c_char_p),
        ("enable_template_patch_cache", ctypes.c_bool),
        ("enable_prefix_kv_pinning", ctypes.c_bool),
        ("mmproj_gguf_path", ctypes.c_char_p),
        ("kv_quant", ctypes.c_int),
        ("sliding_window_sink_tokens", ctypes.c_uint32),
    ]


class ImageView(ctypes.Structure):
    _fields_ = [
        ("format", ctypes.c_int),
        ("width", ctypes.c_uint32),
        ("height", ctypes.c_uint32),
        ("stride_bytes", ctypes.c_uint32),
        ("plane0_data", ctypes.c_void_p),
        ("plane1_data", ctypes.c_void_p),
        ("plane1_stride_bytes", ctypes.c_uint32),
        ("platform_native_handle", ctypes.c_void_p),
    ]


class PerfMetrics(ctypes.Structure):
    _fields_ = [
        ("vision_preprocess_ms", ctypes.c_double),
        ("vision_encode_ms", ctypes.c_double),
        ("prefill_ms", ctypes.c_double),
        ("decode_ms", ctypes.c_double),
        ("prompt_tokens", ctypes.c_uint32),
        ("visual_tokens", ctypes.c_uint32),
        ("visual_patches_total", ctypes.c_uint32),
        ("visual_patches_cached", ctypes.c_uint32),
        ("generated_tokens_total", ctypes.c_uint32),
        ("jump_ahead_tokens_fast", ctypes.c_uint32),
        ("model_forward_steps", ctypes.c_uint32),
        ("effective_tokens_per_sec", ctypes.c_double),
        ("single_step_tokens_per_sec", ctypes.c_double),
        ("effective_bandwidth_gbps", ctypes.c_double),
        ("speculative_tokens_drafted", ctypes.c_uint32),
        ("speculative_tokens_accepted", ctypes.c_uint32),
    ]


SCHEMA = json.dumps({
    "type": "object",
    "properties": {
        "merchant": {"type": "string", "maxLength": 48},
        "date": {"type": "string", "maxLength": 24},
        "total": {"type": "number"},
    },
    "required": ["merchant", "date", "total"],
})

PROMPT = (
    b"Read this receipt image carefully and extract strict JSON with merchant "
    b"(store/company name), date, and final total amount paid (grand total / "
    b"rounded total, NOT tax/GST/change/cash)."
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", default=str(REPO / "build-host/libpocketrt.dylib"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--mmproj", required=True)
    ap.add_argument("--max-slices", type=int, default=9)
    ap.add_argument("--max-edge", type=int, default=1536)
    args = ap.parse_args()

    lib = ctypes.CDLL(args.lib)
    lib.prt_default_engine_config.restype = EngineConfig
    lib.prt_engine_create.argtypes = [ctypes.c_char_p, ctypes.POINTER(EngineConfig), ctypes.POINTER(ctypes.c_void_p)]
    lib.prt_engine_create.restype = ctypes.c_int
    lib.prt_engine_destroy.argtypes = [ctypes.c_void_p]
    lib.prt_session_create.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    lib.prt_session_create.restype = ctypes.c_int
    lib.prt_session_destroy.argtypes = [ctypes.c_void_p]
    lib.prt_session_reset.argtypes = [ctypes.c_void_p, ctypes.c_bool]
    lib.prt_extract_json.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ImageView), ctypes.c_char_p, ctypes.c_char_p,
        ctypes.c_char_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(PerfMetrics),
    ]
    lib.prt_extract_json.restype = ctypes.c_int

    gt_items = json.loads((TEST_DIR / "ground_truth.json").read_text(encoding="utf-8"))

    cfg = lib.prt_default_engine_config()
    cfg.backend = 0  # AUTO
    cfg.mmproj_gguf_path = args.mmproj.encode("utf-8")
    cfg.max_context_tokens = 4096
    cfg.max_image_slices = args.max_slices

    eng = ctypes.c_void_p()
    st = lib.prt_engine_create(args.model.encode("utf-8"), ctypes.byref(cfg), ctypes.byref(eng))
    if st != 0:
        sys.exit(f"prt_engine_create failed: {st}")
    sess = ctypes.c_void_p()
    if lib.prt_session_create(eng, ctypes.byref(sess)) != 0:
        sys.exit("prt_session_create failed")

    valid_n = total_ok_n = merch_hit_n = 0
    walls = []
    print(f"=== PocketRT Real-Receipt Benchmark ({Path(args.model).name}, {len(gt_items)} images) ===")
    for it in gt_items:
        im = ImageOps.exif_transpose(Image.open(TEST_DIR / it["file"])).convert("RGBA")
        w, h = im.size
        if max(w, h) > args.max_edge:
            s = float(args.max_edge) / float(max(w, h))
            im = im.resize((int(w * s), int(h * s)), Image.Resampling.LANCZOS)
        w, h = im.size
        buf_img = ctypes.create_string_buffer(im.tobytes(), w * h * 4)
        view = ImageView(format=0, width=w, height=h, stride_bytes=w * 4, plane0_data=ctypes.cast(buf_img, ctypes.c_void_p))

        lib.prt_session_reset(sess, False)
        out = ctypes.create_string_buffer(8192)
        olen = ctypes.c_size_t(0)
        met = PerfMetrics()

        t0 = time.perf_counter()
        rc = lib.prt_extract_json(sess, ctypes.byref(view), PROMPT, SCHEMA.encode("utf-8"), out, len(out), ctypes.byref(olen), ctypes.byref(met))
        wall_ms = (time.perf_counter() - t0) * 1000.0
        walls.append(wall_ms)
        txt = out.value.decode("utf-8", errors="replace")

        try:
            parsed = json.loads(txt)
            v_ok = (rc == 0 and all(k in parsed for k in ("merchant", "date", "total")))
        except Exception:
            parsed = {}
            v_ok = False
        if v_ok:
            valid_n += 1
        t_ok = v_ok and isinstance(parsed.get("total"), (int, float)) and abs(float(parsed["total"]) - float(it["total"])) < 0.05
        if t_ok:
            total_ok_n += 1
        gt_words = [w for w in it["company"].upper().replace(".", "").split() if len(w) >= 3]
        pred_m = str(parsed.get("merchant", "")).upper().replace(".", "")
        m_ok = any(w in pred_m for w in gt_words[:2]) if gt_words else False
        if m_ok:
            merch_hit_n += 1

        print(f"  [{it['file']:21s}] valid={str(v_ok):5s} total={'OK' if t_ok else 'XX'} (gt={it['total']:6.2f}) merch={'OK' if m_ok else 'XX'} | {wall_ms:4.0f}ms vtok={met.visual_tokens} jump={met.jump_ahead_tokens_fast} | {txt}")

    warm_avg = sum(walls[1:]) / max(1, len(walls) - 1)
    print(f"SUMMARY: ValidJSON={valid_n}/{len(gt_items)} | Total(±0.05)={total_ok_n}/{len(gt_items)} | MerchantHit={merch_hit_n}/{len(gt_items)} | WarmAvg={warm_avg:.0f}ms")

    lib.prt_session_destroy(sess)
    lib.prt_engine_destroy(eng)


if __name__ == "__main__":
    main()
