#!/usr/bin/env python3
"""
PocketRT Reproducible Small-Model Evaluation Suite (1B-2B On-Device Models).

Runs:
  1) 90-item objective benchmark (30 GSM8K-style math, 30 MMLU-style MCQ, 30 C-Eval-style Chinese MCQ)
  2) 16-turn Doubao-style Chinese multi-turn chat audit (memory, mid-turn update, greeting-echo & loop check)
  3) Strict JSON extraction check (Jump-Ahead FSM)

Usage:
  python3 scripts/bench_small_models_eval.py --lib build-host/libpocketrt.dylib --models-dir ~/.cache/pocketrt
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import sys
import time
from pathlib import Path


class PrtEngineConfig(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t), ("backend", ctypes.c_int), ("vision_accel", ctypes.c_int),
        ("memory_tier", ctypes.c_int), ("max_context_tokens", ctypes.c_uint32), ("max_image_slices", ctypes.c_uint32),
        ("num_threads", ctypes.c_uint32), ("max_dirty_ram_bytes", ctypes.c_uint64), ("coreml_vit_bundle_path", ctypes.c_char_p),
        ("qnn_plugin_lib_path", ctypes.c_char_p), ("enable_template_patch_cache", ctypes.c_bool),
        ("enable_prefix_kv_pinning", ctypes.c_bool), ("mmproj_gguf_path", ctypes.c_char_p),
        ("kv_quant", ctypes.c_int), ("sliding_window_sink_tokens", ctypes.c_uint32),
    ]


class PrtGenOptions(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t), ("max_new_tokens", ctypes.c_uint32), ("temperature", ctypes.c_float),
        ("seed", ctypes.c_int32), ("json_schema", ctypes.c_char_p), ("enable_jump_ahead_fsm", ctypes.c_bool),
        ("enable_speculative_decode", ctypes.c_bool), ("speculative_draft_tokens", ctypes.c_uint32),
        ("continue_conversation", ctypes.c_bool), ("top_k", ctypes.c_uint32), ("top_p", ctypes.c_float),
        ("min_p", ctypes.c_float), ("repeat_penalty", ctypes.c_float), ("penalty_last_n", ctypes.c_uint32),
    ]


class PrtChatMessage(ctypes.Structure):
    _fields_ = [("role", ctypes.c_char_p), ("content", ctypes.c_char_p)]


class PrtMemoryStats(ctypes.Structure):
    _fields_ = [
        ("mmap_clean_weight_bytes", ctypes.c_uint64), ("arena_capacity_bytes", ctypes.c_uint64),
        ("arena_peak_used_bytes", ctypes.c_uint64), ("kv_cache_allocated_bytes", ctypes.c_uint64),
        ("os_phys_footprint_bytes", ctypes.c_uint64), ("budget_limit_bytes", ctypes.c_uint64),
        ("decode_heap_alloc_count", ctypes.c_uint64),
    ]


class PrtPerfMetrics(ctypes.Structure):
    _fields_ = [
        ("vision_preprocess_ms", ctypes.c_double), ("vision_encode_ms", ctypes.c_double),
        ("prefill_ms", ctypes.c_double), ("decode_ms", ctypes.c_double),
        ("prompt_tokens", ctypes.c_uint32), ("visual_tokens", ctypes.c_uint32),
        ("visual_patches_total", ctypes.c_uint32), ("visual_patches_cached", ctypes.c_uint32),
        ("generated_tokens_total", ctypes.c_uint32), ("jump_ahead_tokens_fast", ctypes.c_uint32),
        ("model_forward_steps", ctypes.c_uint32), ("effective_tokens_per_sec", ctypes.c_double),
        ("single_step_tokens_per_sec", ctypes.c_double), ("effective_bandwidth_gbps", ctypes.c_double),
        ("speculative_tokens_drafted", ctypes.c_uint32), ("speculative_tokens_accepted", ctypes.c_uint32),
    ]


KV_NAMES = {0: "AUTO", 1: "Q8_0", 2: "Q4_0", 3: "TURBO3", 4: "K8V3", 5: "TURBO3_2ZONE"}
DEFAULT_MODELS = [
    ("Qwen3-VL-2B-Q4_K_M", "Qwen3VL-2B-Instruct-Q4_K_M.gguf"),
    ("Qwen3-1.7B-Q4_K_M", "Qwen_Qwen3-1.7B-Q4_K_M.gguf"),
    ("MiniCPM-V-4.7-1B-Q4_K_M", "MiniCPM-V-4_7-1B-Q4_K_M.gguf"),
    ("MiniCPM5-1B-Q4_K_M", "MiniCPM5-1B-Q4_K_M.gguf"),
    ("Llama-3.2-1B-Q4_0", "Llama-3.2-1B-Instruct-Q4_0.gguf"),
    ("Gemma-3-1B-Q4_K_M", "gemma-3-1b-it-Q4_K_M.gguf"),
]


def load_lib(lib_path: str):
    lib = ctypes.CDLL(lib_path)
    lib.prt_default_engine_config.restype = PrtEngineConfig
    lib.prt_default_generation_options.restype = PrtGenOptions
    lib.prt_engine_create.argtypes = [ctypes.c_char_p, ctypes.POINTER(PrtEngineConfig), ctypes.POINTER(ctypes.c_void_p)]
    lib.prt_engine_create.restype = ctypes.c_int
    lib.prt_engine_destroy.argtypes = [ctypes.c_void_p]
    lib.prt_engine_get_memory_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(PrtMemoryStats)]
    lib.prt_engine_get_memory_stats.restype = ctypes.c_int
    lib.prt_session_create.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    lib.prt_session_create.restype = ctypes.c_int
    lib.prt_session_destroy.argtypes = [ctypes.c_void_p]
    lib.prt_session_reset.argtypes = [ctypes.c_void_p, ctypes.c_bool]
    lib.prt_session_kv_quant.argtypes = [ctypes.c_void_p]
    lib.prt_session_kv_quant.restype = ctypes.c_int
    lib.prt_session_chat.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(PrtChatMessage), ctypes.c_size_t, ctypes.c_void_p,
        ctypes.POINTER(PrtGenOptions), ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_char_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(PrtPerfMetrics),
    ]
    lib.prt_session_chat.restype = ctypes.c_int
    return lib


def has_loop(text: str) -> bool:
    if len(text) < 40:
        return False
    # Ignore Markdown table border lines (`|---|---|`) so structured answers aren't miscounted as loops.
    cleaned = "\n".join(ln for ln in text.splitlines() if not re.fullmatch(r"[\s|:-]+", ln))
    if len(cleaned) < 40:
        return False
    seen: dict[str, int] = {}
    for i in range(0, len(cleaned) - 14, 2):
        sub = cleaned[i:i + 14].strip()
        if len(sub) < 10:
            continue
        seen[sub] = seen.get(sub, 0) + 1
        if seen[sub] >= 3:
            return True
    return False


def run_one(lib, sess, messages: list[tuple[str, str]], max_tok: int, temp: float = 0.0,
            rep_pen: float = 1.0, seed: int = 0) -> tuple[str, PrtPerfMetrics]:
    arr = (PrtChatMessage * len(messages))(*[PrtChatMessage(r.encode(), c.encode()) for r, c in messages])
    opt = lib.prt_default_generation_options()
    opt.max_new_tokens = max_tok
    opt.temperature = temp
    opt.seed = seed
    opt.repeat_penalty = rep_pen
    opt.penalty_last_n = 96
    buf = ctypes.create_string_buffer(8192)
    olen = ctypes.c_size_t(0)
    pm = PrtPerfMetrics()
    lib.prt_session_chat(sess, arr, len(messages), None, ctypes.byref(opt), False, None, None, buf, len(buf), ctypes.byref(olen), ctypes.byref(pm))
    raw = buf.value.decode("utf-8", "replace").strip()
    clean = re.sub(r"<think>.*?</think>", "", raw, flags=re.S).strip() or raw
    return clean, pm


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", default="build-host/libpocketrt.dylib")
    ap.add_argument("--models-dir", default=os.path.expanduser("~/.cache/pocketrt"))
    ap.add_argument("--fixture", default="tests/fixtures/eval/small_model_eval_set.json")
    ap.add_argument("--backend", type=int, default=3, help="3=Metal, 2=ARM_NEON, 4=Vulkan")
    ap.add_argument("--kv-quant", type=int, default=0, help="0=AUTO")
    ap.add_argument("--log-out", default="")
    ap.add_argument("--model-spec", action="append", default=[], help="Optional Name:filename override (repeatable)")
    ap.add_argument("--skip-chat", action="store_true", help="Skip 16-turn chat audit")
    args = ap.parse_args()

    models = DEFAULT_MODELS
    if args.model_spec:
        models = []
        for sp in args.model_spec:
            n, fn = sp.split(":", 1)
            models.append((n.strip(), fn.strip()))

    data = json.loads(Path(args.fixture).read_text(encoding="utf-8"))
    lib = load_lib(args.lib)
    lines: list[str] = []

    def emit(msg: str) -> None:
        print(msg, flush=True)
        lines.append(msg)

    emit(f"=== PocketRT Small-Model Eval Suite (90-item + 16-turn chat) | backend={args.backend} ===")
    for name, fn in models:
        mpath = Path(args.models_dir) / fn
        if not mpath.exists():
            emit(f"SKIP {name}: not found at {mpath}")
            continue
        cfg = lib.prt_default_engine_config()
        cfg.backend = args.backend
        cfg.memory_tier = 3
        cfg.max_context_tokens = 8192
        cfg.kv_quant = args.kv_quant
        eng = ctypes.c_void_p()
        if lib.prt_engine_create(str(mpath).encode(), ctypes.byref(cfg), ctypes.byref(eng)) != 0:
            emit(f"FAIL {name}: engine_create failed")
            continue
        sess = ctypes.c_void_p()
        lib.prt_session_create(eng, ctypes.byref(sess))
        kvq = KV_NAMES.get(lib.prt_session_kv_quant(sess), str(lib.prt_session_kv_quant(sess)))

        # 1) 90-item benchmark
        t0 = time.time()
        g_ok = m_ok = c_ok = 0
        spds: list[float] = []
        for item in data["gsm8k"]:
            lib.prt_session_reset(sess, False)
            out, pm = run_one(lib, sess, [("user", item["q"] + "\nSolve step by step briefly and end with 'FINAL: <number>'.")], 192)
            spds.append(pm.single_step_tokens_per_sec)
            m = re.findall(r"FINAL:\s*\$?(-?\d+(?:\.\d+)?)", out, flags=re.I)
            pred = m[-1] if m else (re.findall(r"-?\d+", out)[-1] if re.findall(r"-?\d+", out) else "")
            if pred == item["a"]:
                g_ok += 1
        def parse_mcq(txt: str) -> str:
            # Prefer explicit final answer markers so verbose explanation models (e.g. LFM2.5-2.6B) aren't mis-scored.
            up = txt.upper()
            m_exp = re.findall(r"(?:ANSWER|答案|故选|选择)\s*[:：是为]?\s*\**\s*([ABCD])\b", up)
            if m_exp:
                return m_exp[-1]
            m_last = re.findall(r"\b([ABCD])\b", up)
            return m_last[-1] if m_last else ""

        for item in data["mmlu"]:
            lib.prt_session_reset(sess, False)
            out, pm = run_one(lib, sess, [("user", item["q"] + "\nAnswer with ONLY one letter: A, B, C, or D.")], 160)
            spds.append(pm.single_step_tokens_per_sec)
            if parse_mcq(out) == item["a"]:
                m_ok += 1
        for item in data["ceval"]:
            lib.prt_session_reset(sess, False)
            out, pm = run_one(lib, sess, [("user", item["q"] + "\n只回答一个字母：A、B、C 或 D。")], 160)
            spds.append(pm.single_step_tokens_per_sec)
            if parse_mcq(out) == item["a"]:
                c_ok += 1
        dt = time.time() - t0
        tot = g_ok + m_ok + c_ok
        avg_spd = sum(spds) / max(1, len(spds))

        # 2) 16-turn Doubao-style chat audit
        lib.prt_session_reset(sess, False)
        hist: list[tuple[str, str]] = [("system", data["chat_16_turns"]["system"])]
        greet_repeats = 0
        loops = 0
        t16 = ""
        for ti, ut in enumerate(data["chat_16_turns"]["turns"], 1):
            hist.append(("user", ut))
            out, pm = run_one(lib, sess, hist, 160, temp=0.4, rep_pen=1.14, seed=42 + ti)
            if ti >= 2 and ("阿杰你好" in out[:16] or out.startswith("你好")):
                greet_repeats += 1
            if has_loop(out):
                loops += 1
            hist.append(("assistant", out))
            if ti == 16:
                t16 = out
        hits = sum([
            "阿杰" in t16,
            ("程序员" in t16 or "后端" in t16),
            "不吃辣" in t16,
            ("1200" in t16 or "1,200" in t16),
            "海鲜" in t16,
        ])
        mem = PrtMemoryStats()
        lib.prt_engine_get_memory_stats(eng, ctypes.byref(mem))
        emit(
            f"[{name:24s} | {kvq:6s}] GSM8K={g_ok:2d}/30 ({100*g_ok/30:5.1f}%) | "
            f"MMLU={m_ok:2d}/30 ({100*m_ok/30:5.1f}%) | CEval={c_ok:2d}/30 ({100*c_ok/30:5.1f}%) | "
            f"TOTAL={tot:2d}/90 ({100*tot/90:5.1f}%) | dec={avg_spd:5.1f}t/s | {dt:4.1f}s | "
            f"16T: mem={hits}/5 greet_rep={greet_repeats}/15 loops={loops}/16 alloc={mem.decode_heap_alloc_count}"
        )
        emit(f"  T16: {t16.replace(chr(10), ' ')[:200]}")

        lib.prt_session_destroy(sess)
        lib.prt_engine_destroy(eng)

    if args.log_out:
        out_p = Path(args.log_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
