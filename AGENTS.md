# PocketRT Engineering Constitution (`AGENTS.md`)

This document defines hard architectural invariants, verification gates, and
platform safety rules for all contributors and coding agents working on **PocketRT**.

## 1. Core Positioning & Scope

PocketRT is a neutral, MIT-licensed, ultra-lightweight (**3–6 MB mobile app binary delta**)
cross-platform (iOS + Android + macOS/Linux host) heterogeneous multimodal inference
runtime designed for 0.5B–2B Vision-Language and Function-Calling models (`Qwen3-VL`,
`MiniCPM-V / MiniCPM-OCR`, `LiquidAI LFM2.5-VL`, `SmolVLM2`).

## 2. Hard Invariants (Zero Exceptions)

1. **Binary Size Budget (`< 6 MB` Mobile App Delta)**:
   - Never link heavy external runtimes (`onnxruntime`, `protobuf`, `opencv`, `boost`) into `PocketRTCore`.
   - Vendor-specific accelerators (e.g., Qualcomm QNN `libQnnHtp.so`) must remain optional `dlopen` plugins (`backends/qnn_plugin`), never hard link dependencies of the core library.
   - Glue, loaders, and schema compilers compile with `-Oz`; hot math kernels (`backends/kleidiai_cpu`, `backends/metal`, `backends/vulkan`) compile with `-O3`. Release artifacts strip debug symbols into external `.dSYM` / unstripped symbol archives.

2. **4GB Device Survival & Zero Decode-Loop Heap Allocation**:
   - All model weights load via page-aligned read-only `mmap(PROT_READ)`.
   - Activation buffers allocate from a pre-sized `StaticArena` (`core/runtime/memory_budget.hpp`).
   - Inside token decode steps, `StaticArena::AllocationLockGuard` enforces **0 dynamic heap allocations**, keeping iPhone 13 (4GB) `phys_footprint` dirty RAM strictly `< 350 MB`.

3. **iOS Foreground GPU Execution Rule**:
   - Apple iOS prohibits submitting `MTLCommandBuffer` work from backgrounded apps (`MTLCommandBufferErrorNotPermitted`).
   - Never design features around background Metal GPU execution; `MetalBackend` checks foreground execution permission on iOS and gracefully falls back to CPU if backgrounded.

4. **Numerical Oracle Gate (`tests/oracle`)**:
   - Every hardware backend kernel (`kleidiai_cpu`, `metal`, `vulkan`) must be validated against the FP32 scalar reference backend (`cpu_ref`).
   - Acceptance thresholds:
     - FP32 / FP16 ops: `max_abs_err < 1e-3`, `cosine_similarity > 0.9999`
     - Quantized (`Q8_0`, `Q4_0`, `Q4_K`) ops & end-to-end layers: `cosine_similarity > 0.998`, and deterministic greedy decoding parity on reference fixtures.

5. **Structured Output Integrity (`core/structured`)**:
   - `prt_extract_json` and `prt_route_tool_call` use the Jump-Ahead Compressed FSM Constrained Decoder: deterministic grammar spans fast-forward in a single batched micro-prefill pass, and value tokens are logit-masked so 100% of outputs parse as valid JSON matching the caller's schema.

## 3. Build & Verification Commands

- **Swift Package Manager (macOS / iOS native)**:
  ```bash
  swift test
  ```
- **Standalone C++20 & Metal Verification + Benchmarks**:
  ```bash
  ./scripts/run_tests_and_bench.sh
  ```
- **iOS `PocketRT.xcframework` & Binary Delta Audit**:
  ```bash
  ./scripts/build_xcframework.sh
  ./scripts/audit_binary_size.sh
  ```
