#!/usr/bin/env python3
"""PocketRT Real-Model Cross-Backend Greedy Parity, Decode Soak & Independent Schema Validator.

Runs against locally cached official GGUFs (defaults to ~/.cache/pocketrt):
  1. ARM_NEON vs Metal greedy output parity (reports exact match / common prefix honestly).
  2. 10-turn sequential decode soak (checks 0 StaticArena overflows + phys_footprint plateau).
  3. Independent Python validation of constrained JSON output against schema rules
     AND confirms unsupported schemas fail closed with PRT_ERR_SCHEMA_INVALID (-8).
"""
from __future__ import annotations

import argparse
import os
import pathlib
import sys
import time
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "sdk-python"))
from pocketrt import PocketBackend, PocketEngine, PocketKVQuant, PocketRTError  # noqa: E402

DEFAULT_MODELS = [
    ("Qwen2.5-0.5B-Instruct-Q4_0", "qwen2.5-0.5b-instruct-q4_0.gguf"),
    ("SmolLM2-135M-Instruct-Q4_K_M", "SmolLM2-135M-Instruct-Q4_K_M.gguf"),
    ("Qwen3-1.7B-Q4_K_M", "Qwen_Qwen3-1.7B-Q4_K_M.gguf"),
    ("LFM2.5-1.2B-Instruct-Q4_K_M", "LFM2.5-1.2B-Instruct-Q4_K_M.gguf"),
    ("MiniCPM-V-4.7-1B-Q4_K_M", "MiniCPM-V-4_7-1B-Q4_K_M.gguf"),
]

RECEIPT_SCHEMA = {
    "type": "object",
    "properties": {
        "merchant": {"type": "string", "maxLength": 24},
        "total": {"type": "number", "minimum": 0},
        "currency": {"enum": ["CNY", "USD"]},
        "paid": {"type": "boolean"},
        "discount_code": {"type": ["string", "null"], "maxLength": 16},
    },
    "required": ["merchant", "total", "currency", "paid"],
    "additionalProperties": False,
}

BAD_SCHEMAS = [
    '{"type":["string","number"]}',
    '{"type":["object","null"],"properties":{"x":{"type":"string"}}}',
    '{"$ref":"#/$defs/x","$defs":{"x":{"type":"string"}}}',
    '{"type":"string","pattern":"^[a-z]+$"}',
]


def validate_against_schema(obj: Any, schema: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    if not isinstance(obj, dict):
        return [f"expected object, got {type(obj).__name__}"]
    props = schema["properties"]
    for req in schema.get("required", []):
        if req not in obj:
            errs.append(f"missing required key: {req}")
    if schema.get("additionalProperties") is False:
        extra = set(obj.keys()) - set(props.keys())
        if extra:
            errs.append(f"unexpected keys: {sorted(extra)}")
    for k, rule in props.items():
        if k not in obj:
            continue
        v = obj[k]
        if "enum" in rule:
            if v not in rule["enum"]:
                errs.append(f"{k}={v!r} not in enum {rule['enum']}")
            continue
        t = rule["type"]
        nullable = False
        if isinstance(t, list) and "null" in t:
            nullable = True
            t = next(x for x in t if x != "null")
        if nullable and v is None:
            continue
        if t == "string":
            if not isinstance(v, str):
                errs.append(f"{k}: expected str, got {type(v).__name__}")
            elif len(v) > rule.get("maxLength", 10**9):
                errs.append(f"{k}: len {len(v)} > maxLength {rule['maxLength']}")
        elif t == "number":
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                errs.append(f"{k}: expected number, got {type(v).__name__}")
            elif "minimum" in rule and v < rule["minimum"]:
                errs.append(f"{k}: {v} < minimum {rule['minimum']}")
        elif t == "boolean":
            if not isinstance(v, bool):
                errs.append(f"{k}: expected bool, got {type(v).__name__}")
    return errs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", default=str(ROOT / "build-host/libpocketrt.dylib"))
    ap.add_argument("--models-dir", default=os.path.expanduser("~/.cache/pocketrt"))
    ap.add_argument("--soak-turns", type=int, default=10)
    ap.add_argument("--log-out", default="")
    args = ap.parse_args()

    lines: list[str] = []

    def emit(s: str) -> None:
        print(s, flush=True)
        lines.append(s)

    emit(f"=== PocketRT Real-Model Parity, Soak & Independent Schema Check ===")
    emit(f"lib={args.lib} | models_dir={args.models_dir} | soak_turns={args.soak_turns}")

    prompt = "List 3 concise facts about the Pacific Ocean in one short sentence."
    receipt_prompt = "Receipt: Starbucks Coffee, Total 38.50 USD, Paid by card. Extract JSON."
    failures = 0
    tested = 0

    for label, fname in DEFAULT_MODELS:
        mpath = pathlib.Path(args.models_dir) / fname
        if not mpath.exists():
            emit(f"[SKIP] {label} (not found at {mpath})")
            continue
        tested += 1
        t0 = time.time()

        # 1. Cross-backend greedy parity: ARM_NEON vs Metal
        with PocketEngine(
            mpath,
            backend=PocketBackend.ARM_NEON,
            max_context_tokens=2048,
            kv_quant=PocketKVQuant.Q8_0,
            lib_path=args.lib,
        ) as eng_cpu:
            out_cpu, m_cpu = eng_cpu.chat(
                [{"role": "user", "content": prompt}],
                max_new_tokens=24,
                temperature=0.0,
                enable_thinking=False,
            )

        with PocketEngine(
            mpath,
            backend=PocketBackend.METAL,
            max_context_tokens=2048,
            kv_quant=PocketKVQuant.Q8_0,
            lib_path=args.lib,
        ) as eng_gpu:
            out_gpu, m_gpu = eng_gpu.chat(
                [{"role": "user", "content": prompt}],
                max_new_tokens=24,
                temperature=0.0,
                enable_thinking=False,
            )
            exact = out_cpu == out_gpu
            lcp = 0
            for a, b in zip(out_cpu, out_gpu):
                if a != b:
                    break
                lcp += 1

            # 2. Multi-turn soak: check 0 arena overflows & phys_footprint stability
            eng_gpu.reset(keep_pinned_prefix=False)
            msgs: list[dict[str, str]] = []
            phys_hist: list[float] = []
            max_alloc_viol = 0
            for turn in range(args.soak_turns):
                msgs.append({"role": "user", "content": f"Turn {turn + 1}: say ok {turn + 1} in 3 words."})
                rep, _ = eng_gpu.chat(msgs, max_new_tokens=12, temperature=0.0, enable_thinking=False)
                msgs.append({"role": "assistant", "content": rep})
                ms = eng_gpu.memory_stats()
                phys_hist.append(ms.os_phys_footprint_bytes / (1024 * 1024))
                max_alloc_viol = max(max_alloc_viol, ms.decode_heap_alloc_count)
            drift_mb = phys_hist[-1] - phys_hist[1] if len(phys_hist) >= 2 else 0.0

            # 3. Independent schema validation & fail-closed rejection checks
            eng_gpu.reset(keep_pinned_prefix=False)
            schema_errs: list[str] = []
            parsed_obj: dict[str, Any] = {}
            try:
                parsed_obj, jm = eng_gpu.extract_json(receipt_prompt, RECEIPT_SCHEMA)
                schema_errs = validate_against_schema(parsed_obj, RECEIPT_SCHEMA)
                j_ms = jm.decode_ms
                j_steps = jm.model_forward_steps
            except PocketRTError as exc:
                schema_errs = [f"extract_json failed: {exc}"]
                j_ms, j_steps = 0.0, 0

            bad_ok = 0
            for bs in BAD_SCHEMAS:
                eng_gpu.reset(keep_pinned_prefix=False)
                try:
                    eng_gpu.extract_json("Extract.", bs)
                except PocketRTError as exc:
                    if exc.status_code == -8:  # PRT_ERR_SCHEMA_INVALID
                        bad_ok += 1

        dt = time.time() - t0
        ok = (max_alloc_viol == 0) and (not schema_errs) and (bad_ok == len(BAD_SCHEMAS)) and (drift_mb < 64.0)
        if not ok:
            failures += 1
        emit(
            f"[{'PASS' if ok else 'FAIL'}] {label} | parity={'EXACT' if exact else f'DIFF(lcp={lcp}/{max(len(out_cpu), len(out_gpu))})'} | "
            f"soak={args.soak_turns}T phys={phys_hist[0]:.1f}->{phys_hist[-1]:.1f}MB (d={drift_mb:+.1f}MB) arena_ovf={max_alloc_viol} | "
            f"json_valid={not schema_errs} ({j_ms:.1f}ms, {j_steps} steps, fail_closed={bad_ok}/{len(BAD_SCHEMAS)}) | {dt:.1f}s"
        )
        if not exact:
            emit(f"       NEON : {out_cpu[:80]!r}")
            emit(f"       METAL: {out_gpu[:80]!r}")
        if schema_errs:
            emit(f"       SCHEMA_ERRS: {schema_errs} | obj={parsed_obj!r}")
        else:
            emit(f"       JSON: {parsed_obj}")

    emit(f"=== SUMMARY: tested={tested} failures={failures} ===")
    if args.log_out:
        out_p = pathlib.Path(args.log_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 1 if failures > 0 or tested == 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
