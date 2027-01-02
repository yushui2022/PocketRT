# PocketRT Engineering Constitution (`AGENTS.md`)

This document defines hard architectural invariants, verification gates, and
honesty rules for all contributors and coding agents working on **PocketRT**.

## 1. Core Positioning & Tiered Scope

PocketRT is an **independent, MIT-licensed C++20 embedded inference runtime**
(written from scratch, not forked from `llama.cpp`) behind a single public C
header (`core/include/pocket_rt.h`), with Swift, Android (`sdk-android` Gradle
Kotlin module + standalone zero-dep Java AAR), and zero-dependency Python
`ctypes` wrappers.

To prevent surface-area drift, model × backend support is explicitly tiered in
[`docs/SUPPORT_MATRIX.md`](docs/SUPPORT_MATRIX.md):
- **Tier 1 (Supported — Real-GGUF CI + Parity Soak)**: `Qwen2.5-0.5B`,
  `SmolLM2-135M`, `LFM2.5-VL-450M` (and soak-verified on macOS: `Qwen3-1.7B`,
  `LFM2.5-1.2B`, `MiniCPM-V-4.7-1B`) on Apple Metal & Arm64 NEON / Lavapipe.
- **Tier 2 (Experimental — Synthetic Oracle / Spot-Checked)**: additional
  architectures (`Gemma-2/3/4`, `Phi-3.5/4`, `Mistral/Ministral`, `Granite`,
  `Qwen3.5/4` 35B MoE, `QNN HTP` dynamic plugin). Do **not** add new model
  families until Tier-1 CI is green and raw evidence exists.

## 2. Hard Invariants (Zero Exceptions)

1. **Binary Size Budget (`< 800 KB` Hard iOS `arm64` Gate · `< 6.0 MB` Android JNI Ceiling)**:
   - Never link heavy external runtimes (`onnxruntime`, `protobuf`, `opencv`, `boost`, `curl`) into `PocketRTCore`.
   - Core runtime (`core/` and `backends/`) must contain **0 network symbols** (`socket`, `connect`, `getaddrinfo`).
   - `libvulkan.so` and Qualcomm QNN (`libpocketrt_qnn.so` / `libQnnHtp.so`) must load via `dlopen`, never as hard link dependencies.
   - Orchestration/loaders/schema compilers compile with `-Oz`; hot kernels compile with `-O3`. Android ELFs enforce `16KB` (`0x4000`) page alignment.
   - `scripts/audit_binary_size.sh` enforces **`< 800 KB` (`819,200` bytes)** on linked iOS `arm64` Mach-O delta in CI.

2. **4GB Device Survival & Honest Allocation Bounds**:
   - Weights load via page-aligned read-only `mmap(PROT_READ)` (`MAP_SHARED` on Apple platforms so Metal `newBufferWithBytesNoCopy` keeps weight pages clean and outside `phys_footprint`).
   - Activations use a pre-sized `StaticArena`; KV caches use 16KB demand-paged anonymous `mmap`.
   - Be exact about allocation telemetry: `prt_memory_stats_t.decode_heap_alloc_count` tracks `StaticArena` overflows inside `DecodeNoMallocGuard` (not global `malloc`/`new`). Suite 38D verifies **`0` real `operator new` calls** across both model forward decode steps and `JumpAheadJsonDecoder::select_next_value_token` via global interposition (`fwd=0, fsm_select=0`), while outer string formatting / user-facing SDK copies remain outside the hot loop — never claim "zero allocations in the entire host process" unless interposition covers it.

3. **iOS Foreground GPU Execution Rule**:
   - `MetalBackend` checks foreground permission on iOS, trims temporary vision scratch buffers on background notification, and falls back to Arm64 NEON CPU when backgrounded.

4. **Differential Oracle, Cross-OS ASan/UBSan & Real-Model CI Gates**:
   - Every hardware backend must pass numerical parity against `cpu_ref` across all Oracle suites (`tests/oracle/`), using `[Suite NN]` headers (never hardcoded `/M` denominators that drift).
   - **Both Linux (`ubuntu-24.04`) and macOS (`macos-15`) CI must run ASan + UBSan** across the full Oracle suite so platform-specific Metal/xzone/heap bugs cannot merge.
   - Official HuggingFace GGUF end-to-end checks run in `scripts/run_real_model_e2e_ci.py`; multi-model cross-backend greedy parity + soak checks live in `scripts/run_real_model_parity_check.py`.

5. **Fail-Closed Structured Output & Pre-1.0 ABI Discipline**:
   - `JumpAheadJsonDecoder` supports a documented JSON Schema subset (including nullable primitive unions `["<primitive>","null"]`, genuine optional non-`required` fields, streaming cross-BPE UTF-8, `maxLength` `1..1024` codepoints, and `maxItems` `0..32`). Any unsupported keyword (`$ref`, `anyOf`/`oneOf`/`allOf`, non-null/composite union `type`, bare `"null"`, `pattern`, `uniqueItems`, `minItems > 0`, `minLength > 0`, `additionalProperties != false`, etc.) **must fail closed** with `PRT_ERR_SCHEMA_INVALID (-8)` — never silently ignore constraints.
   - Public C option structs must preserve prefix field order and negotiate layout via `struct_size` and `prt_abi_version()` until `1.0.0`.

6. **Evidence Traceability & Zero-Drift Documentation Rule (Enforced in CI)**:
   - **Every headline number in `README.md`, `docs/README.zh-CN.md`, and `docs/BENCHMARK_REPORT.md` must trace to an archived raw log in `docs/benchmarks/raw/` or live CI output** (if a legacy capture lacks a raw log, say so explicitly).
   - Lead JSON comparisons with **wall-clock decode latency (`ms`) + forward steps**, treating `eff tok/s` as an auxiliary metric only.
   - Label `scripts/bench_small_models_eval.py` honestly as a local `*-style` sanity suite, never as official leaderboard scores.
   - Do not use static hardcoded green CI badges; use the live GitHub Actions workflow badge.
   - Every PR/release must pass `python3 ./scripts/check_docs_consistency.py`.
   - Record significant architectural decisions, human interventions, and bug escapes honestly in [`docs/DECISION_LOG.md`](docs/DECISION_LOG.md).

## 3. Build & Verification Commands

```bash
# 1. C++20/Metal/Vulkan suites, roofline, thermal self-test & Swift XCTests:
./scripts/run_tests_and_bench.sh

# 2. Docs traceability, suite/shader counts, badge & raw-log link gate:
python3 ./scripts/check_docs_consistency.py

# 3. C ABI struct layout, exported symbols & Android JNI parity:
python3 ./scripts/check_abi_layout.py --lib build-host/libpocketrt.dylib

# 4. Real-model HuggingFace GGUF E2E CI gate, internal parity/soak & head-to-head llama.cpp quality parity:
python3 ./scripts/run_real_model_e2e_ci.py --auto-download
python3 ./scripts/run_real_model_parity_check.py --lib build-host/libpocketrt.dylib
python3 ./scripts/eval_llamacpp_quality_parity.py --llama-bin /path/to/llama-completion --mtmd-bin /path/to/llama-mtmd-cli --lib build-host/libpocketrt.dylib

# 5. Apple .xcframework + strict < 800 KB iOS arm64 delta gate & Android AAR:
./scripts/build_xcframework.sh && ./scripts/audit_binary_size.sh
./scripts/build_android_aar.sh
```
