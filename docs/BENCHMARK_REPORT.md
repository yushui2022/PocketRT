# PocketRT v0.1.0 Verified Binary Size & Hardware Benchmark Report

All measurements below are reproducible via `./scripts/run_tests_and_bench.sh`, `./scripts/build_xcframework.sh`, `./scripts/audit_binary_size.sh`, and `./scripts/run_on_iphone.sh <UDID>`.

- **Physical Mobile Test Hardware**: **iPhone 13 (`iPhone14,5`, Apple A15 Bionic, 6 cores, 3.58 GB usable LPDDR4X RAM, 34.1 GB/s theoretical peak DRAM bandwidth, iOS 27.2.1)**
- **Host Workstation Hardware**: **Apple M5 Max** (18 logical cores, 64.0 GB Unified Memory)
- **Toolchain**: Apple Clang / Xcode 27.3 (`MacOSX27.3.sdk`, `iPhoneOS27.3.sdk`, `iPhoneSimulator27.3.sdk`, deployment target `arm64-apple-ios16.4`)

---

## 1. Three-Tier iOS `arm64` Binary Size Audit (`./scripts/audit_binary_size.sh`)

| Artifact Tier | Baseline (`llama.xcframework + onnxruntime.xcframework`) | **PocketRT (`POCKETRT_SLIM=ON`)** | Reduction |
| :--- | :--- | :--- | :--- |
| **1. Universal `.xcframework` Disk Size** | ~369.00 MB (`189 MB + 180 MB`) | **1.98 MB** (`ios-arm64` + `ios-sim` + `macos-arm64`) | **186× smaller** |
| **2. Single-Slice `ios-arm64` Library** | Multi-ten MB unstripped static archive | **`651.1 KB`** (`.a`) / **`238.9 KB`** (`.dylib`, `.dSYM` separated) | **>98% smaller** |
| **3. Linked iOS `arm64` Mach-O App Delta** | Prohibitive for size-sensitive mobile apps | **`+173.8 KB` (`+0.170 MB`)** (`48.5 KB` blank → `222.3 KB` linked) | **35× under 6 MB budget** |

---

## 2. Physical 4GB iPhone 13 (`iPhone14,5`, Apple A15 Bionic) Live Real-Model & Silicon Verification (`./scripts/run_on_iphone.sh`)

### 2A. Real Pretrained Model Live on 4GB iPhone 13: Official `Qwen/Qwen2.5-0.5B-Instruct-GGUF` (`Q4_0`, `408.9 MiB` / `428.7 MB`)

Executed end-to-end on the physical USB-connected **iPhone 13 (`iPhone14,5`, 3.58 GB usable RAM, iOS 27.2.1)** with `PRT_MEM_TIER_AUTO` (auto-selected `4GB_STRICT` `<350 MB` Dirty RAM ceiling) and real HuggingFace `qwen2.5-0.5b-instruct-q4_0.gguf` staged inside the app's `Documents/` container:

| Real Pretrained Model Metric on Physical 4GB iPhone 13 (A15) | Measured Result | Notes |
| :--- | :--- | :--- |
| **Cold Load Time (`mmap` + 151,936-Token BPE Build)** | **`110.5 ms`** | `403.2 MB` read-only file-backed `mmap` weights (`0 MB` dirty!) |
| **Real Free-Form Chinese Q&A (`用一句话介绍上海东方明珠。`)** | **`72.0 tok/s`** (`333.3 ms` for 24 tok) | Output: *"上海东方明珠是上海的一座标志性建筑，位于上海市中心，是一座现代化的国际大都市的标志性建筑。"* (`~24.9 GB/s` sustained = **73% of A15's 34.1 GB/s LPDDR4X peak!**) |
| **Real Receipt Strict JSON (`Standard FSM` → `Jump-Ahead FSM`)** | **`74.1 → 91.1 eff tok/s`** (`607.3 → 493.9 ms`, **`1.23×` faster**, `38 → 22` forward steps) | `VALID` JSON: `{"merchant_name":"FamilyMart Shanghai Xuhui,","order_id":88421,"total_amount":38.5,"currency":"CNY","verified":true}` |
| **Real Offline Function Calling Router (`add_expense` vs `set_alarm`)** | **`283.0 ms` decode (`91.9 eff tok/s`, 13 steps)** | `VALID` Tool Call: `{"tool":"add_expense","arguments":{"category":"dining","amount":42.5}}` |
| **Peak iOS Kernel Dirty RAM (`task_vm_info.phys_footprint`)** | **`29.02 MB / 350.0 MB Budget`** | **12× below** the 4GB iPhone Jetsam kill ceiling (`16.42 MB` post-load, `29.02 MB` peak across all 3 generations!) |
| **Decode Loop Heap Allocations** | **`0` (`Hard Gate == 0`)** | Strictly zero `malloc`/`free` inside autoregressive & micro-prefill decode |

### 2B. Multi-Model Matrix on the Same Physical 4GB iPhone 13 (Qwen × MiniCPM, one app run, 2 Firestorm P-cores, KleidiAI-NEON)

All three official checkpoints loaded back-to-back inside one app process from `Documents/`, ChatML prompts, greedy decoding (Qwen3 / MiniCPM5 with thinking disabled via empty `<think></think>`):

| Model (official GGUF) | Arch / Quant | Weights | Load | Chinese Q&A Decode | Receipt JSON (Std → Jump-Ahead) | Tool Call | Peak Dirty RAM |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `Qwen/Qwen2.5-0.5B-Instruct` | `qwen2` · `Q4_0` | 403.2 MB | 118.5 ms | **66.4 tok/s** | 71.0 → **83.5 eff tok/s** (35 → 22 steps) | ✅ `add_expense(dining, 42.5)` | **43.13 MB** |
| `Qwen/Qwen3-0.6B` | `qwen3` (QK-Norm) · `Q8_0` | 604.1 MB | 123.5 ms | **43.0 tok/s** | 47.5 → **54.5 eff tok/s** (40 → 27 steps) | ⚠️ picked `set_alarm` with out-of-range ints (schema had no bounds; host run picked `add_expense`) | **75.47 MB** |
| `openbmb/MiniCPM5-1B` | `llama` (NORM RoPE, GQA 16/2) · `Q8_0` | 1095.2 MB | 112.2 ms | **29.5 tok/s** | 33.3 → **40.7 eff tok/s** (32 → 18 steps) | ✅ `add_expense(dining, 42.5)` | **53.08 MB** |
| `openbmb/MiniCPM-V-4.7-1B` (LLM tower) | `qwen35` hybrid: 18 Gated DeltaNet + 6 gated-attention layers · `Q4_0` + `Q6_K` head | 603.9 MB | 243.1 ms | **25.5 tok/s** | 25.9 → **31.1 eff tok/s** (35 → 22 steps) | ✅ `add_expense(dining, 42.50)` | **75.22 MB** |

**MiniCPM-V-4.7 numerical parity vs llama.cpp v1.2.0 (same GGUF, M5 Max):** identical 32-token prompt tokenization, identical top-10 next-token ranking (top logit 23.67 vs 23.94), and identical greedy continuations on Chinese Q&A (15/15 tokens) and receipt JSON (52/52 tokens). On a long English answer the two diverge at token 17 on a near-tie (`" a"` 21.28 vs `" where"` 21.17 in llama.cpp); PocketRT's FP32 reference backend picks the same token as llama.cpp, so the flip comes from Q8 activation quantization, not from the architecture math. Vision tower (SigLIP-400M + vit_merger + merger) is not implemented yet.

Real outputs on device (`用一句话介绍上海东方明珠。`):
- **Qwen2.5-0.5B**: 上海东方明珠是上海的一座标志性建筑，位于上海市中心，是一座现代化的国际大都市的标志性建筑。
- **Qwen3-0.6B**: 上海东方明珠是上海的标志性建筑，位于上海中心大厦的顶部，是世界上海之最。 *(factually wrong — 0.6B model hallucination)*
- **MiniCPM5-1B**: 上海东方明珠是上海的标志性建筑之一，以其独特的观光塔和现代设计闻名。

All three receipt JSON outputs were schema-valid with `order_id: 88421`, `total_amount: 38.5`, `currency: "CNY"`, `verified: true`. Known gap: CPU prefill is not yet M-tiled (MiniCPM5 33-token prefill = 3.39 s on device); batched prefill micro-kernels / Metal prefill offload are the next optimization.

### 2C. Physical iPhone 13 (A15) Micro-Kernel Roofline & Background GPU Safety Guard

Verified on the same physical **4GB iPhone 13 (`iPhone14,5`, `3.58 GB` physical RAM)** across both Foreground Active Metal mode and Screen-Locked Background Safety mode:

| Test / Hardware Metric on Physical iPhone 13 (A15) | Measured Result | Engineering Significance |
| :--- | :--- | :--- |
| **Auto Memory Tier Detection** | `3.58 GB RAM -> 4GB_STRICT (<350 MB Dirty)` | Automatically protects 4GB iPhones from iOS Jetsam kills |
| **Silicon Differential Oracle (`Q4_0`, `Q8_0`, `Q4_K`)** | **`NEON cos = 1.000000` · `A15 Metal cos = 1.000000`** | Exact numerical parity on physical A15 CPU & GPU |
| **1B-FFN `Q4_0` GEMV `[4096 × 2048]` (`M=1` KleidiAI-NEON)** | **`0.173 ms/op` · `25.35 GB/s`** | **74.3% of iPhone 13's 34.1 GB/s theoretical LPDDR4X peak** (persistent zero-malloc P-core pool, 0 fence latency) |
| **1B-FFN `Q4_0` GEMV `[4096 × 2048]` (16-op A15 Metal Pipeline)** | **`0.274 ms/op` GPU HW (`16.01 GB/s`, 47.0% Peak)** | Zero-copy 16KB page-aligned `mmap` (`newBufferWithBytesNoCopy`), 2-row aligned `ushort` simdgroup shader |
| **Fused 1080p `NV12 → 448×448` ViT Preprocess + 1,024 Hashes** | **`1.194 ms/frame`** on A15 GPU | Single-pass YUV→RGB + bilinear resize + normalization + FNV-1a template patch hashes |
| **Structured Receipt JSON Extraction (`Jump-Ahead FSM`)** | **`69 → 11` forward steps (`6.27×` fewer weight reads)** | `100%` valid JSON (`{"merchant_name":"FamilyMart",...}`), `64` deterministic syntax tokens fast-forwarded |
| **Real iOS Kernel Dirty RAM (`task_vm_info.phys_footprint`)** | **`35.36 – 54.47 MB`** (Foreground Metal) / **`9.22 MB`** (Background NEON) | **6.4×–38× below** the 350.0 MB `4GB_STRICT` Jetsam ceiling |
| **Decode Loop Heap Allocations** | **`0`** (`Hard Gate == 0`) | Zero `malloc`/`free` fragmentation during autoregressive & micro-prefill decoding |
| **iOS Screen-Locked / Background GPU Guard** | **PASS (`exit code 0`)** | Automatically disables `MTLCommandBuffer` submission when screen-locked/backgrounded and falls back to `KleidiAI-NEON` (`16.15 GB/s` sustained on locked screen) without `IOGPU` crash |

---

## 3. Differential Numerical Oracle Parity (`./scripts/run_tests_and_bench.sh`)

Validated against unoptimized FP32 scalar reference (`CPU-FP32-Reference-Oracle`):

| Kernel / Pipeline | Arm64 KleidiAI-NEON Cosine Sim | Apple Metal Simdgroup Cosine Sim | Metal Max Abs Error | Status |
| :--- | :--- | :--- | :--- | :--- |
| `F32` Batched MatMul (`[4, 384] × [384, 512]`) | `1.000000` | `1.000000` | `7.63e-06` | PASS |
| `Q8_0` Batched MatMul (`34B / 32-elem block`) | `1.000000` | `1.000000` | `1.53e-05` | PASS |
| `Q4_0` Batched MatMul (`18B / 32-elem block`) | `1.000000` | `1.000000` | `1.53e-05` | PASS |
| `Q4_K` Super-Block MatMul (`144B / 256-elem`) | `1.000000` | `1.000000` | `7.63e-06` | PASS |
| `NV12 -> CHW` Fused GPU Preprocess + Patch Hashes | Exact | Exact (16/16 hashes) | `3.28e-05` | PASS |
| End-to-End ViT + GQA LLM Greedy Token Parity | Exact | Exact (`Ref == Metal`) | `0` decode heap allocs | PASS |

---

## 4. Apple M5 Max Workstation Roofline & Jump-Ahead Ablation

1. **1B-Scale FFN `Q4_0` Matrix-Vector Multiply (`[4096 × 2048]`, 4.50 MB weights)**:
   - `CPU-FP32-Reference-Oracle`: `2.238 ms/op` (`1.96 GB/s`)
   - `Arm64-KleidiAI-NEON-SIMD` (persistent zero-malloc P-core worker pool + `vdotq_s32` dynamic `Q8_0` dot product): **`0.065 ms/op` (`67.98 GB/s`, `34.7×` speedup over scalar reference)**
   - `Apple-Metal-UnifiedMemory-Simdgroup` (2-row aligned `ushort` shader, single-op synchronous commit): **`0.134 ms/op` (`32.82 GB/s`)**
2. **Fused 1080p NV12 (`1920×1080`) → `448×448` ViT Preprocess + 1,024 Patch Hashes**:
   - Single-pass Metal compute shader: **`0.563 ms/frame`**
3. **Jump-Ahead Compressed FSM Structured JSON Extraction Ablation (6-Field Invoice Schema)**:
   - Standard Token-by-Token Constrained FSM: `728.80 ms` | `167` serial forward steps | `240.1 effective tok/s`
   - **PocketRT Jump-Ahead FSM**: **`341.38 ms` | `73` serial forward steps | `512.6 effective tok/s` (`2.13×–2.24×` end-to-end wall-clock speedup; up to `6.27×` fewer forward steps on short-value receipt schemas)**
4. **Shared-Template Patch Cache (10 Album Screenshots with Shared Top UI Header)**:
   - Reused **`72 / 160` patches (`45.0%` patch projection skip rate)** with 10/10 strict JSON schema validity.
