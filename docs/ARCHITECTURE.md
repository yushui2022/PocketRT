# PocketRT System Architecture (`v0.3.x`)

PocketRT is an independent, MIT-licensed C++20 inference runtime and multi-language SDK (`Swift Package` + `Android Prefab-v2 AAR` + zero-dependency `Python ctypes`) engineered from scratch for **embedding multimodal VLMs, mainstream LLMs, RAG embeddings, and flash-streamed 35B sparse MoE models directly inside commercial mobile and desktop apps**.

Unlike general-purpose server/CLI frameworks or heavyweight AOT compiler stacks, PocketRT optimizes simultaneously for **small host binary delta (`+609.9 KB` on iOS `arm64` under a `< 800 KB` CI gate; `~522 KB` compressed Android APK delta)**, **minimal OS dirty RAM (`O_RDONLY + MAP_SHARED` zero-copy weights + verified `0` `operator new` calls in forward decode & JSON FSM selection)**, and **fail-closed structured JSON / offline tool calling**.

---

## 1. Five-Layer Runtime Stack

```mermaid
flowchart TD
    subgraph L5["Layer 5: Idiomatic Host SDKs & Showcase Apps"]
        SWIFT["sdk-ios (Swift Package + Codable + Universal Chat Templates)"]
        KOTLIN["sdk-android (16KB-Aligned JNI + Prefab v2 AAR + Kotlin)"]
        PYTHON["sdk-python (Zero-Dependency Python ctypes + Platform Wheels)"]
        SERVE["apps/pocketrt-serve (Local OpenAI-Compatible SSE Server)"]
    end

    subgraph L4["Layer 4: Stable Single-Header C ABI (core/include/pocket_rt.h)"]
        ABI["struct_size Prefix Negotiation & prt_abi_version()"]
        ARENA["Explicit Memory-Tier Policy (4GB_STRICT / 6GB_BALANCED / 8GB_PRO) & StaticArena"]
        FSM["Jump-Ahead Compressed JSON Schema FSM & Sparse LM Head"]
        KV["16KB Demand-Paged KV Pool + .kvsnap v3 + Auto-LCP Prefix Reuse"]
    end

    subgraph L3["Layer 3: Multimodal Vision & Hybrid Model Graph Layer"]
        PREPROC["Zero-Copy NV12/RGBA/CVPixelBuffer Fused GPU Image Preprocess"]
        VIT["Whole-Tile 1-CmdBuf GPU ViT (Metal MMA FlashAttn-2 & 58-Shader Tiled/Streaming Vulkan ViT)"]
        ARCHS["~15 Mobile Model Families: Qwen2.5/3/3.5/4, Qwen3-VL, MiniCPM-V 4.7/5, LFM2.5-VL, SmolVLM2, Llama, Gemma-2/3/4, Phi-3.5/4, Mistral/Ministral-3, Granite-4.2, DeepSeek"]
        MOE["Flash-Streaming Sparse MoE: Counting-Sort Grouped GEMM + Async L->L+1 LES Prefetch + Global Exact-LRU"]
    end

    subgraph L2["Layer 2: Orthogonal Long-Context KV Compression"]
        QUANT["Hadamard RHT Turbo3 (3.5 bpe) / Asymmetric K8V3 (6.0 bpe) / Q4_0 / Q8_0"]
        TWOZONE["Two-Zone FP16 Hot-Ring + Pinned <tools> Spans + Exact FP32 LSE Merge"]
        SPARSE["MIT Quest 16-Token Page Bounding-Box Sparsity + MFlashKV Compact 128K QSA + Native LastKV (N->1L)"]
    end

    subgraph L1["Layer 1: Pluggable Hardware Backends"]
        METAL["Apple Metal Unified Graph (simdgroup_matrix MMA + zlib-packed MSL)"]
        ANE["Apple CoreML 16-Core ANE Async Fixed-Shape ViT Offload"]
        VULKAN["Android/Linux Khronos Vulkan 1.1+ (58 spirv-val Shaders, All 15 Quants, MoE/Qwen4, Argmax & LastKV, Live Lavapipe CI)"]
        QNN["Optional Qualcomm QNN Hexagon HTP v2.1 Plugin (libpocketrt_qnn.so: Zero Proprietary Headers, Fused Gate+Up, W8A16/FP16/W8A8 + rpcmem ION LRU)"]
        NEON["Independent MIT Arm64 NEON (Runtime AT_HWCAP SDOT & 8x8 BFMMLA + Apple Accelerate AMX)"]
        REF["Scalar FP32 Reference Oracle (Differential Verification Ground Truth)"]
    end

    L5 --> L4 --> L3 --> L2 --> L1
```

---

## 2. Repository Layout

```text
PocketRT/
├── CMakeLists.txt                 # Per-directory mixed -Oz (glue) / -O3 (kernels) + 16KB ELF alignment
├── Package.swift                  # Zero-unsafeFlags SwiftPM manifest
├── core/
│   ├── include/pocket_rt.h        # Single public C ABI header (struct_size forward/backward negotiation)
│   ├── internal/                  # Internal ComputeBackend interface, block quant structs, tensor types
│   ├── runtime/                   # GGUF mmap loader, 16KB paged KV cache, LastKV/Quest/QSA, MoE LES/LRU
│   ├── structured/                # Jump-Ahead compressed JSON Schema FSM & BPE token trie
│   ├── vision/                    # Safe image clamping, dynamic HD slicing, template patch hash cache
│   └── shaders/vulkan/            # 58 GLSL compute shaders + spirv-val pre-compiled generated_spirv.hpp
├── backends/
│   ├── metal/                     # Modular Metal backend (graph/forward/MTP+ViT) + 4 .metal sources + zlib packer
│   ├── coreml_ane/                # Non-blocking async 16-Core CoreML ANE fixed-tile ViT accelerator
│   ├── vulkan/                    # Modular dlopen("libvulkan.so") LLM (prepare/forward/sync) + Whole-Graph ViT
│   ├── arm_neon_cpu/              # Independent MIT Arm64 NEON / SDOT / 8x8 BFMMLA (split kernels/matmul/attn) + FP32 Ref
│   └── qnn_plugin/                # Minimal QNN ABI & FastRPC bridge (excluded on iOS arm64)
├── tools/
│   ├── qnn_htp_plugin/            # Standalone NDK-buildable libpocketrt_qnn.so (Vtable + rpcmem ION LRU)
│   ├── repack_moe_gguf.py         # Lossless 16KB page-aligned & OpenBMB les.moe.layout (LCO-*) repacker
│   ├── convert_lastkv_to_gguf.py  # Native LastKV (N->1L donor) GGUF metadata & adapter converter
│   ├── export_coreml_ane.py       # Offline mmproj.gguf -> CoreML ANE .mlpackage exporter
│   └── bench_sustained_thermal.cpp# 15-minute sustained thermal retention & Coulomb mAh/1K-tok harness
├── sdk-ios/                       # Swift Codable & AsyncThrowingStream SDK + XCTest suite
├── sdk-android/                   # Android JNI + Kotlin SDK + Prefab v2 native C ABI packaging
├── sdk-python/                    # Zero-dependency ctypes SDK + prebuilt wheel packaging
├── apps/                          # iOS SwiftUI Showcase, Android Showcase, Device Benches & SSE Server
└── tests/
    ├── oracle/                    # 40 differential operator, ABI, security & zero-alloc test suites (Metal + Mesa Lavapipe Vulkan CI)
    ├── fuzz/                      # ASan+UBSan libFuzzer-compatible parser & image harness (2,010 CI smoke inputs)
    └── bench/                     # Micro-kernel Roofline, KV memory & Jump-Ahead ablation benchmarks
```

---

## 3. Core Architectural Mechanisms

### 3.1 Binary Size Discipline (`+609.9 KB` iOS `arm64` Delta, `< 800 KB` CI Gate)
1. **Split Optimization Tiers**: Runtime orchestration (`core/runtime/`, `core/structured/`, `core/vision/`) compiles with `-Oz -ffunction-sections -fdata-sections -fvisibility=hidden`, while compute-bound kernels (`backends/arm_neon_cpu/`, `backends/vulkan/`) compile with `-O3` and runtime `AT_HWCAP` / `sysctlbyname` dispatch (`+dotprod` and `+bf16+fp16` in isolated translation units so older ARMv8.0 devices never hit `SIGILL`).
2. **Zlib-Compressed Embedded MSL**: All Apple Metal shaders (`~266 KB` raw MSL across `backends/metal/kernels/*.metal`) are comment-stripped, minified, and `zlib-9` compressed into `metal_kernels_packed.inc`, inflated once in memory via system `libz` at engine init.
3. **Platform Dead-Code Elimination**: Optional Android Qualcomm FastRPC/QNN host glue is compiled out on `TARGET_OS_IPHONE`, keeping the linked iOS `arm64` Mach-O delta at **`+609.9 KB`** (`19.7×` smaller than `llama.cpp + libmtmd`'s `+11.72 MB`, scoped to ~15 mobile model families vs. `llama.cpp`'s 100+ architectures; hard CI gate `< 800 KB` in `scripts/audit_binary_size.sh`).

### 3.2 Zero-Dirty-Weight `mmap` & Verified Zero-Alloc Decode
- **iOS Jetsam Survival (`O_RDONLY + MAP_SHARED`)**: On iOS/XNU, mapping a GGUF with `MAP_PRIVATE` and passing it to `newBufferWithBytesNoCopy:` causes CPU-touched pages to be promoted into non-reclaimable `vm.internal` (`phys_footprint`) dirty pages, triggering Jetsam `SIGKILL` on 4GB iPhones. PocketRT maps GGUF checkpoints strictly read-only with `MAP_SHARED`, keeping all weight pages clean and OS-reclaimable.
- **Adaptive Memory-Tier Prefill Chunking**: `EngineImpl::recommended_prefill_chunk_limit()` sizes prefill batches by `MemoryTier` (`128` on `4GB_STRICT` or large-PLE Gemma-4 to protect Jetsam `phys_footprint`, `256` on `6GB_BALANCED`, `512` on `8GB_PRO` dense/hybrid models with `>= 8 GB` RAM and an automatic `arena <= max_dirty_ram_bytes / 4` guard).
- **Android Smart Memory Routing**:
  - When `VK_EXT_external_memory_host` is available, `VulkanDynamicBackend::register_mmap_weights` imports multiple read-only `mmap` regions (`model.gguf` + `mmproj.gguf`) zero-copy into `VkBuffer`s.
  - On mobile GPUs without host-pointer import, `PRT_BACKEND_AUTO` enforces explicit `MemoryPolicy` dirty-RAM budgets (`gpu_budget_bytes`) on both LLM and Whole-Graph Vulkan ViT weight slabs: 8GB–24GB phones run Whole-Graph Resident Vulkan ViT at full GPU speed, while `PRT_MEM_TIER_4GB_STRICT` (`< 350 MB` dirty ceiling) automatically falls back to zero-copy `mmap` Arm64 `SDOT`/`BFMMLA` whenever non-zero-copy slab uploads would breach the budget.
- **Zero-Heap-Alloc Decode Loop & Honest Telemetry**: All per-step scratch tensors come from a pre-sized `StaticArena`, and `JumpAheadJsonDecoder::select_next_value_token` uses a fixed inline `FrameStack` + single-leaf `FixedStr<1024>` buffer (`FsmState`). Runtime field `decode_heap_alloc_count` tracks `StaticArena` overflow violations inside `DecodeNoMallocGuard`, while `Suite 38D` interposes global `operator new` / `new[]` to assert **`fwd=0, fsm_select=0`** real heap allocations.

### 3.3 Heterogeneous Silicon Backends
- **Apple Metal & CoreML ANE**:
  - Single-`MTLCommandBuffer` unified graph covering dense Transformers, `Qwen3-VL` (`3D IMRoPE` + `DeepStack`), `LiquidAI LFM2.5` (`ShortConv`), `Qwen3.5` / `MiniCPM-V 4.7` (`Gated DeltaNet` + `4D IMRoPE`), `Gemma-4`, Sparse MoE, `Qwen4` (`HC=4` + `PLE` + `blk.40` native MTP + Compact 128K QSA), on-GPU `TURBO3_2ZONE` + *Quest*, and on-GPU `LastKV`.
  - Whole-Graph Metal ViT combines `64×32` zero-spill `simdgroup_matrix` GEMMs with **4-simdgroup Matrix-Core Bidirectional FlashAttention-2 (`prt_vit_bidir_attn_mma`)** and reusable multi-slice scratch buffers (automatically freed on `UIApplicationDidEnterBackgroundNotification` while mid-flight decode transparently falls back to CPU NEON without crashing iOS background GPU guards).
- **Android/Linux Khronos Vulkan 1.1+ (58 `spirv-val` Shaders, Live Mesa Lavapipe CI)**:
  - Loaded dynamically via `dlopen("libvulkan.so")` (pinned with `RTLD_NODELETE` when supported) with startup numerical self-tests against the CPU reference to quarantine buggy mobile drivers automatically, and continuously verified live in GitHub Actions CI against Mesa Lavapipe Vulkan 1.3 across all **40/40** Oracle suites.
  - Wave-width-agnostic shaders (Wave8/16/32/64/128 portable, avoiding `gl_NumSubgroups` driver bugs on Adreno 740 and FP16 scale-accumulation overflow on Adreno 830) cover all 15 GGUF quant types (`Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/IQ4_NL/IQ4_XS/F16/BF16/F32`), dense LLMs, `Qwen3.5` / `MiniCPM-V 4.7` Gated DeltaNet, `LFM2.5` ShortConv, Sparse MoE, `Qwen4` (`HC`/`PLE`/`QSA`), `128K YaRN`, `Turbo3`/`K8V3`/`TURBO3_2ZONE` + *Quest*, **Unified-Graph On-GPU Native `LastKV` (`N → 1L` w/ `PartialRoPE`, SwiGLU `dynq/dyno`, `xhdual`, 2-Zone & `.kvsnap`)**, **On-GPU Two-Stage Greedy & Batched `M=2..4` Speculative-Verify Argmax (`argmax_f32`)**, and **Whole-Tile 1-`VkCommandBuffer` + 1-Layer Streaming (`> 256 MB` non-zero-copy) `32×32×16`-Tiled 4-VLM ViT**.
- **Qualcomm QNN Hexagon HTP v2.1 Dynamic Plugin (`libpocketrt_qnn.so`)**:
  - Built directly with standard Android NDK and minimal ABI declarations (`backends/qnn_plugin/qnn_minimal_abi.h` — **zero proprietary Qualcomm SDK headers required at build time**; requires Qualcomm runtime libraries on device).
  - Binds `QnnInterface_getProviders` vtables (`QAIRT 2.x` `144 B` `Qnn_TensorV2_t` + `PowerMode=16` `DcvsV3` burst voting), single-pass register-resident Arm64 NEON direct unpackers for `Q4_0`/`Q8_0` and K-Quants (`Q4_K`/`Q6_K`/`Q2_K`/`Q3_K` → `W8A8`/`FP16`/`W8A16`), and `libcdsprpc.so` `rpcmem` segmented ION DMA LRU slots (respecting `<= 12 GB` `384 MB` / HyperOS `900 MB` FastRPC mapping caps).
  - Supports Hexagon v73 (`W8A8` INT8 HMX) and v75/v79/v81 (native `FP16` HMX, **row-chunked `prt_qnn_llm_matmul_pair` single-FastRPC `Gate+Up` dual-projection fusion across prefill & decode**, and **`POCKETRT_QNN_W8A16=1`** on-DSP `qti.aisw::Dequantize + FP16 MatMul` doubling resident weight capacity), with 2-strike SSR mid-decode fallback to Arm64 CPU.
- **Independent MIT Arm64 NEON (`PRT_BACKEND_ARM_NEON`)**:
  - Self-contained MIT micro-kernels (`backends/arm_neon_cpu/`, keeping `PRT_BACKEND_KLEIDIAI_CPU` solely as a deprecated backward-compatibility enum alias without linking Arm's external KleidiAI library): 4-row `SDOT`, `ARMv8.6/v9 8×8 BFMMLA`, 2-barrier `Q2_K`/`Q3_K` MoE kernels, and Apple Accelerate AMX strip-dequant GEMM.

### 3.4 Orthogonal KV Cache Stack & Flash-Streaming 35B MoE
- **Demand-Paged 128K KV + Orthogonal Compression**:
  - **Foundation**: 16KB page-aligned anonymous `mmap` faults physical RAM only for active context length and reclaims tail pages via `madvise`.
  - **Quantization**: Walsh-Hadamard rotated `Turbo3` (`3.5 bpe`), asymmetric `K8V3` (`K=Q8_0, V=Turbo3`, `6.0 bpe`), and Two-Zone `TURBO3_2ZONE` (lossless `FP16` hot ring + non-contiguous pinned `<tools>` spans + far `Turbo3` merged via exact FP32 log-sum-exp).
  - **Sparsity & Reuse**: MIT *Quest* 16-token page bounding-box Top-K pruning, MiniMax *MFlashKV* compact `512-Ring + FP16` QSA (`-89.7%` to `-99.0%` index RAM at 128K), native `LastKV` (`N → 1L` shared KV donor), and `.kvsnap` v3 disk snapshots with `Auto-LCP` prefix reuse.
- **Flash-Streaming Sparse MoE (`Qwen3.5-35B-A3B` & `Qwen4-35B-A3B`)**:
  - Counting-sort Expert-Major Grouped GEMM during Prefill (`M > 1`), lock-free background `L → L+1` LES router lookahead (`madvise(MADV_WILLNEED)`), global unpartitioned Exact-LRU cold expert eviction (`MADV_DONTNEED`), and zero-copy loading of 16KB-aligned & OpenBMB `les.moe.layout` (`LCO-*`) GGUFs.

### 3.5 Jump-Ahead Structured JSON & Offline Tool Routing
`core/structured/json_schema_fsm.cpp` compiles JSON Schemas and function-calling tool specs into a compressed deterministic pushdown automaton over the BPE vocabulary. Whenever the grammar permits a unique literal continuation (such as `{"merchant_name":"`, `","currency":"`, or the unambiguous suffix of an optional property key), PocketRT bypasses LM-head evaluation and sampling entirely, batching the deterministic tokens into a single Micro-Prefill pass and evaluating only valid candidate rows (`matvec_rows` sparse LM head) at grammar branch points. It supports streaming cross-BPE-token RFC 3629 UTF-8 validation (rare CJK & 4-byte Emoji + codepoint `maxLength` up to `1024`), genuine optional non-`required` object fields, nullable primitive unions `["<primitive>","null"]`, and `maxItems` `0..32`, while failing closed (`PRT_ERR_SCHEMA_INVALID`) on unsupported keywords and preserving `0` real `operator new` calls (`fsm_select=0`).
