#!/usr/bin/env python3
"""
PocketRT C ABI Layout, Symbol Export & Android JNI Parity Gate (`scripts/check_abi_layout.py`).

Prevents accidental pre-1.0 / post-1.0 ABI breaks by verifying:
  1. Exact `sizeof` & `offsetof` of every public `prt_*_t` struct in `core/include/pocket_rt.h`
  2. Every `PRT_API prt_*` declaration in `pocket_rt.h` is exported by `libpocketrt.{dylib,so}`
  3. Every `PocketNative.native*` call in `sdk-android/.../PocketEngine.kt` exists in `PocketNative.java`
"""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

REPO_ROOT = Path(__file__).resolve().parent.parent
HEADER = REPO_ROOT / "core" / "include" / "pocket_rt.h"

LAYOUT_CHECK_CPP = r"""
#include "pocket_rt.h"
#include <cstddef>
#include <cstdint>
#include <cstdio>

// Snapshot baseline: PocketRT ABI 0x000302 (64-bit LP64 arm64/x86_64)
static_assert(sizeof(void*) == 8, "64-bit LP64 baseline expected");
static_assert(PRT_ABI_VERSION_CURRENT == 0x000302u, "Update check_abi_layout.py when bumping ABI version");

static_assert(sizeof(prt_capabilities_t) == 152, "prt_capabilities_t size drifted");
static_assert(offsetof(prt_capabilities_t, cpu_logical_cores) == 12, "prt_capabilities_t.cpu_logical_cores drifted");
static_assert(offsetof(prt_capabilities_t, device_name) == 23, "prt_capabilities_t.device_name drifted");

static_assert(sizeof(prt_memory_stats_t) == 56, "prt_memory_stats_t size drifted");
static_assert(offsetof(prt_memory_stats_t, kv_cache_allocated_bytes) == 24, "prt_memory_stats_t.kv drifted");
static_assert(offsetof(prt_memory_stats_t, os_phys_footprint_bytes) == 32, "prt_memory_stats_t.phys drifted");
static_assert(offsetof(prt_memory_stats_t, decode_heap_alloc_count) == 48, "prt_memory_stats_t.allocs drifted");

static_assert(sizeof(prt_perf_metrics_t) == 96, "prt_perf_metrics_t size drifted");
static_assert(offsetof(prt_perf_metrics_t, prompt_tokens) == 32, "prt_perf_metrics_t.prompt_tokens drifted");
static_assert(offsetof(prt_perf_metrics_t, effective_tokens_per_sec) == 64, "prt_perf_metrics_t.eff drifted");
static_assert(offsetof(prt_perf_metrics_t, speculative_tokens_accepted) == 92, "prt_perf_metrics_t.spec_acc drifted");

static_assert(sizeof(prt_engine_config_t) == 80, "prt_engine_config_t size drifted");
static_assert(offsetof(prt_engine_config_t, struct_size) == 0, "prt_engine_config_t.struct_size must stay at 0");
static_assert(offsetof(prt_engine_config_t, max_dirty_ram_bytes) == 32, "prt_engine_config_t.max_dirty_ram_bytes drifted");
static_assert(offsetof(prt_engine_config_t, mmproj_gguf_path) == 64, "prt_engine_config_t.mmproj_gguf_path drifted");
static_assert(offsetof(prt_engine_config_t, kv_quant) == 72, "prt_engine_config_t.kv_quant drifted");

static_assert(sizeof(prt_generation_options_t) == 64, "prt_generation_options_t size drifted");
static_assert(offsetof(prt_generation_options_t, struct_size) == 0, "prt_generation_options_t.struct_size must stay at 0");
static_assert(offsetof(prt_generation_options_t, json_schema) == 24, "prt_generation_options_t.json_schema drifted");
static_assert(offsetof(prt_generation_options_t, continue_conversation) == 40, "prt_generation_options_t.continue_conversation drifted");
static_assert(offsetof(prt_generation_options_t, penalty_last_n) == 60, "prt_generation_options_t.penalty_last_n drifted");

int main() {
    std::printf("ABI layout static_assert OK: caps=%zu mem=%zu perf=%zu cfg=%zu gen=%zu\n",
                sizeof(prt_capabilities_t), sizeof(prt_memory_stats_t),
                sizeof(prt_perf_metrics_t), sizeof(prt_engine_config_t),
                sizeof(prt_generation_options_t));
    return 0;
}
"""


def check_struct_layout() -> None:
    cc = shutil.which("c++") or shutil.which("clang++") or shutil.which("g++")
    if not cc:
        raise RuntimeError("No C++ compiler found to check ABI struct layout")
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "abi_check.cpp"
        exe = Path(td) / "abi_check"
        src.write_text(LAYOUT_CHECK_CPP, encoding="utf-8")
        proc = subprocess.run(
            [cc, "-std=c++20", f"-I{REPO_ROOT / 'core' / 'include'}", str(src), "-o", str(exe)],
            capture_output=True, text=True,
        )
        if proc.returncode != 0:
            # Print actual sizes to help intentional ABI bumps
            print(proc.stderr, file=sys.stderr)
            raise RuntimeError("C ABI struct layout check FAILED (breaking offset/size drift detected!)")
        out = subprocess.check_output([str(exe)], text=True).strip()
        print(f"  [PASS 1/3] {out}")


def check_exported_symbols(lib_path: Path) -> None:
    hdr_txt = HEADER.read_text(encoding="utf-8")
    declared = sorted(set(re.findall(r"PRT_API\s+[\w\s\*]+?\b(prt_[a-z0-9_]+)\s*\(", hdr_txt)))
    assert len(declared) >= 35, f"Unexpectedly few PRT_API symbols parsed: {len(declared)}"
    nm_cmd = ["nm", "-gU", str(lib_path)] if sys.platform == "darwin" else ["nm", "-D", "--defined-only", str(lib_path)]
    nm_out = subprocess.check_output(nm_cmd, text=True)
    exported = set()
    for line in nm_out.splitlines():
        parts = line.split()
        if not parts:
            continue
        sym = parts[-1].split("@")[0].lstrip("_")
        if sym.startswith("prt_"):
            exported.add(sym)
    missing = [s for s in declared if s not in exported]
    if missing:
        raise RuntimeError(f"Missing exported PRT_API symbols in {lib_path}: {missing}")
    print(f"  [PASS 2/3] Exported C ABI symbols verified: {len(declared)}/{len(declared)} present in {lib_path.name}")


def check_android_jni_parity() -> None:
    kt = (REPO_ROOT / "sdk-android/src/main/kotlin/org/pocketrt/PocketEngine.kt").read_text(encoding="utf-8")
    jv = (REPO_ROOT / "apps/android-showcase/src/org/pocketrt/PocketNative.java").read_text(encoding="utf-8")
    called = set(re.findall(r"PocketNative\.(native[A-Za-z0-9_]+)", kt))
    declared = set(re.findall(r"\bnative\s+[\w<>\[\]]+\s+(native[A-Za-z0-9_]+)\s*\(", jv))
    missing = sorted(called - declared)
    if missing:
        raise RuntimeError(f"PocketEngine.kt calls JNI methods missing from PocketNative.java: {missing}")
    print(f"  [PASS 3/3] Android JNI parity OK: {len(called)} Kotlin calls matched in PocketNative.java ({len(declared)} declared)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", default="", help="Optional path to libpocketrt.{dylib,so} for symbol export check")
    args = ap.parse_args()

    print("=== PocketRT C ABI Layout, Symbol & Android JNI Parity Audit ===")
    check_struct_layout()
    if args.lib:
        lib_p = Path(args.lib).resolve()
        if not lib_p.is_file():
            raise FileNotFoundError(f"Library not found: {lib_p}")
        check_exported_symbols(lib_p)
    else:
        print("  [SKIP 2/3] No --lib specified (layout + JNI checked)")
    check_android_jni_parity()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
