# PocketRT Engineering Constitution (`AGENTS.md`)

This document defines hard architectural invariants, verification gates, and
platform safety rules for all contributors and coding agents working on **PocketRT**.

## 1. Core Positioning & Scope

PocketRT is a clean-room, MIT-licensed C++20 embedded inference runtime and
multi-language SDK (`Swift Package`, `Android Prefab-v2 AAR`, and zero-dependency
`Python ctypes`) behind a single public C header (`core/include/pocket_rt.h`).
It targets ~15 mainstream mobile/edge GGUF model families:
- **0.5B–4B Vision-Language, Text, Tool-Router & Embedding models** (`Qwen3-VL`,
  `MiniCPM-V 4.7 / MiniCPM5`, `LiquidAI LFM2.5-VL`, `SmolVLM2`, `Qwen2.5/3`,
  `Llama-3.2`, `Gemma-2/3`, `Phi-3.5/4-mini`, `Mistral/Ministral`,
  `DeepSeek-R1-Distill`, `Qwen3-Embedding`), including 4GB RAM devices such as iPhone 13.
- **Flash-streamed Sparse MoE models up to 35B-A3B** (`Qwen4-35B-A3B` `qwen4exp`,
  `Qwen3.5-35B-A3B` `qwen35moe`) on 16GB+ phones and Apple Silicon Macs.

## 2. Hard Invariants (Zero Exceptions)

1. **Binary Size Budget (`< 800 KB` Target Linked iOS `arm64` Delta · `< 6.0 MB` Hard CI Ceiling)**:
   - Never link heavy external runtimes (`onnxruntime`, `protobuf`, `opencv`, `boost`, `curl`) into `PocketRTCore`.
   - Core runtime (`core/` and `backends/`) must contain **0 network symbols** (`socket`, `connect`, `getaddrinfo`).
   - Vendor-specific accelerators (`libvulkan.so`, Qualcomm QNN `libpocketrt_qnn.so` / `libQnnHtp.so`) must load dynamically via `dlopen`, never as hard link dependencies of the core library.
   - Orchestration, loaders, and schema compilers compile with `-Oz`; hot compute kernels (`backends/arm_neon_cpu`, `backends/metal`, `backends/vulkan`) compile with `-O3`. Release artifacts strip debug symbols into external `.dSYM` / `.debug` archives, and Android ELFs enforce `16KB` (`0x4000`) page alignment.

2. **4GB Device Survival & Zero Decode-Loop Heap Allocation**:
   - All model weights load via page-aligned read-only `mmap(PROT_READ)` (`MAP_SHARED` on Apple platforms so Metal `newBufferWithBytesNoCopy` weight pages stay clean and OS-reclaimable outside `phys_footprint`).
   - Activation buffers allocate from a pre-sized `StaticArena` (`core/runtime/memory_budget.hpp`), and KV caches use 16KB demand-paged anonymous `mmap`.
   - Inside token decode steps, `DecodeAllocationTracker` / `StaticArena::AllocationLockGuard` enforces **0 dynamic heap allocations**.

3. **iOS Foreground GPU Execution Rule**:
   - Apple iOS prohibits submitting `MTLCommandBuffer` work from backgrounded apps (`MTLCommandBufferErrorNotPermitted`).
   - `MetalBackend` checks foreground execution permission on iOS, trims temporary vision scratch buffers on background notification, and gracefully falls back to Arm64 NEON CPU when backgrounded.

4. **Differential Numerical Oracle & Real-Model CI Gates (`tests/oracle`, `scripts/run_real_model_e2e_ci.py`)**:
   - Every hardware backend (`arm_neon_cpu`, `metal`, `vulkan`, and dynamic `qnn_htp_plugin`) must be validated against the FP32 scalar reference backend (`cpu_ref`) across all C++ differential suites (`macOS Metal` + `Linux Mesa Lavapipe Software Vulkan 1.3`), plus multi-model official HuggingFace GGUF end-to-end quality gates in CI.
   - Acceptance thresholds:
     - FP32 / FP16 ops: `max_abs_err < 1e-3`, `cosine_similarity > 0.9999`
     - Quantized (`Q8_0`, `Q4_0`, `Q2_K`–`Q6_K`, `IQ4_NL`, `IQ4_XS`) & compressed KV (`Turbo3`, `K8V3`, `TURBO3_2ZONE`, `LastKV`) end-to-end paths: `cosine_similarity > 0.998`, with deterministic greedy decoding parity on reference fixtures.

5. **Structured Output & Pre-1.0 ABI Discipline (`core/structured`, `core/include/pocket_rt.h`)**:
   - `prt_session_extract_json` and `prt_session_route_tool` use the Jump-Ahead Compressed FSM + sparse LM-head row evaluation so 100% of non-cancelled outputs parse as valid JSON matching the caller's schema.
   - Public C option structs must preserve prefix field order and negotiate layout via `struct_size` and `prt_abi_version()` until the `1.0.0` binary ABI freeze.

## 3. Build & Verification Commands

- **Full C++20 / Metal / Vulkan Differential Suites, Roofline, Thermal Self-Test & Swift XCTests**:
  ```bash
  ./scripts/run_tests_and_bench.sh
  ```
- **Official HuggingFace GGUF Real-Model E2E Quality & Zero-Alloc CI Gate**:
  ```bash
  python3 ./scripts/run_real_model_e2e_ci.py --auto-download
  ```
- **Apple `.xcframework` & `< 800 KB` iOS `arm64` Linked Binary Delta Audit**:
  ```bash
  ./scripts/build_xcframework.sh && ./scripts/audit_binary_size.sh
  ```
- **Android `arm64-v8a` 16KB-Aligned Prefab-v2 AAR & QNN Plugin Build**:
  ```bash
  ./scripts/build_android_aar.sh
  ```
