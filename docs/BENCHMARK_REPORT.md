# PocketRT v0.1.0 Verified Binary Size & Hardware Benchmark Report

All measurements below are reproducible via `./scripts/run_tests_and_bench.sh`, `./scripts/build_xcframework.sh`, and `./scripts/audit_binary_size.sh`.

- **Host Test Hardware**: Apple M5 Max (18 logical cores, 64.0 GB Unified Memory)
- **Toolchain**: Apple Clang / Xcode 27.3 (`MacOSX27.3.sdk`, `iPhoneOS27.3.sdk`, `iPhoneSimulator27.3.sdk`, target `arm64-apple-ios16.4`)

---

## 1. Three-Tier iOS `arm64` Binary Size Audit (`./scripts/audit_binary_size.sh`)

| Artifact Tier | Baseline (`llama.xcframework + onnxruntime.xcframework`) | **PocketRT (`POCKETRT_SLIM=ON`)** | Reduction |
| :--- | :--- | :--- | :--- |
| **1. Universal `.xcframework` Disk Size** | ~369.00 MB (`189 MB + 180 MB`) | **1.84 MB** (`ios-arm64` + `ios-sim` + `macos-arm64`) | **201× smaller** |
| **2. Single-Slice `ios-arm64` Library** | Multi-ten MB unstripped static archive | **`603.9 KB`** (`.a`) / **`222.5 KB`** (`.dylib`, `.dSYM` separated) | **>98% smaller** |
| **3. Linked iOS `arm64` Mach-O App Delta** | Prohibitive for size-sensitive mobile apps | **`+157.4 KB` (`+0.154 MB`)** (`48.5 KB` blank → `205.9 KB` linked) | **38× under 6 MB budget** |

---

## 2. Differential Numerical Oracle Parity (`./scripts/run_tests_and_runtime.sh`)

Validated against unoptimized FP32 scalar reference (`CPU-FP32-Reference-Oracle`):

| Kernel / Pipeline | Arm64 KleidiAI-NEON Cosine Sim | Apple Metal Simdgroup Cosine Sim | Metal Max Abs Error | Status |
| :--- | :--- | :--- | :--- | :--- |
| `F32` Batched MatMul (`[4, 384] × [384, 512]`) | `1.000000` | `1.000000` | `7.63e-06` | PASS |
| `Q8_0` Batched MatMul (`34B / 32-elem block`) | `1.000000` | `1.000000` | `7.63e-06` | PASS |
| `Q4_0` Batched MatMul (`18B / 32-elem block`) | `1.000000` | `1.000000` | `7.63e-06` | PASS |
| `Q4_K` Super-Block MatMul (`144B / 256-elem`) | `1.000000` | `1.000000` | `7.63e-06` | PASS |
| `NV12 -> CHW` Fused GPU Preprocess + Patch Hashes | Exact | Exact (16/16 hashes) | `3.28e-05` | PASS |
| End-to-End ViT + GQA LLM Greedy Token Parity | Exact | Exact (`Ref == Metal`) | `0` decode heap allocs | PASS |

---

## 3. Micro-Kernel & Jump-Ahead Structured Decoding Benchmarks

1. **1B-Scale FFN `Q4_0` Matrix-Vector Multiply (`[4096 × 2048]`, 4.50 MB weights)**:
   - `CPU-FP32-Reference-Oracle`: `1.800 ms/op` (`2.44 GB/s`)
   - `Arm64-KleidiAI-NEON-SIMD` (`vdotq_s32` dynamic `Q8_0` activation quantization): **`0.097 ms/op` (`45.36 GB/s`, `18.6×` speedup over scalar reference)**
   - `Apple-Metal-UnifiedMemory-Simdgroup` (zero-copy `mmap` buffer): **`0.154 ms/op` (`28.54 GB/s`, single-op synchronous command commit)**
2. **Fused 1080p NV12 (`1920×1080`) → `448×448` ViT Preprocess + 1,024 Patch Hashes**:
   - Single-pass Metal compute shader: **`0.488 ms/frame`**
3. **Jump-Ahead Compressed FSM Structured JSON Extraction Ablation (6-Field Invoice Schema)**:
   - Standard Token-by-Token Constrained FSM: `908.33 ms` | `167` serial forward steps | `192.7 effective tok/s`
   - **PocketRT Jump-Ahead FSM**: **`405.22 ms` | `73` serial forward steps | `431.9 effective tok/s` (`2.24×` end-to-end wall-clock speedup; up to `4.39×` fewer forward steps on short-value receipt schemas)**
4. **Shared-Template Patch Cache (10 Album Screenshots with Shared Top UI Header)**:
   - Reused **`72 / 160` patches (`45.0%` patch projection skip rate)** with 10/10 strict JSON schema validity.
