<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/pocketrt-logo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/pocketrt-logo-light.svg">
  <img src="docs/assets/pocketrt-logo-light.svg" width="290" alt="PocketRT">
</picture>

### Lightweight C++20 Multimodal & Structured-JSON Inference Runtime for Mobile Apps

<p>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-16a34a?style=flat-square" alt="MIT License"></a>
  <a href="https://github.com/yushui2022/PocketRT/releases/latest"><img src="https://img.shields.io/badge/Releases-v0.3.1_(APK_%7C_IPA_%7C_SDK_%7C_Whl)-2563eb?style=flat-square" alt="Releases"></a>
  <a href="docs/BENCHMARK_REPORT.md"><img src="https://img.shields.io/badge/iOS_arm64_Delta-+609.6_KB_(gate_<800KB)-b04322?style=flat-square" alt="iOS Binary Delta"></a>
  <a href="docs/BENCHMARK_REPORT.md"><img src="https://img.shields.io/badge/Android_AAR-1.48_MB_(~522KB_APK)-0d9488?style=flat-square" alt="Android AAR Size"></a>
  <a href="https://github.com/yushui2022/PocketRT/actions/workflows/ci.yml"><img src="https://github.com/yushui2022/PocketRT/actions/workflows/ci.yml/badge.svg?style=flat-square" alt="CI Status"></a>
  <img src="https://img.shields.io/badge/Targets-iOS_16%2B_%7C_Android_8%2B_%7C_macOS_%7C_Linux_%7C_Python-475569?style=flat-square" alt="Platforms">
</p>

<p>
  <strong>English</strong> · <a href="docs/README.zh-CN.md">简体中文</a>
</p>

<p>
  <a href="https://github.com/yushui2022/PocketRT/releases/latest"><strong>Download APK / IPA / SDKs</strong></a> ·
  <a href="#head-to-head-vs-llamacpp-4gb-iphone-13">Benchmarks vs llama.cpp</a> ·
  <a href="#3-line-quickstart">Quickstart</a> ·
  <a href="docs/MODELS.md">Models</a> ·
  <a href="docs/BENCHMARK_REPORT.md">Full Report</a>
</p>

</div>

---

**PocketRT** is a standalone, MIT-licensed C++20 inference runtime and multi-language SDK (`Swift Package`, `Android Prefab-v2 AAR`, and zero-dependency `Python ctypes`) for embedding **0.5B–4B Multimodal VLMs, Mainstream LLMs & On-Device Embeddings** — plus flash-streamed **35B-A3B Sparse MoE** checkpoints — inside iOS, macOS, Android, and desktop applications.

Written from scratch behind a single C header ([`core/include/pocket_rt.h`](core/include/pocket_rt.h)) rather than forked from `llama.cpp`, PocketRT focuses on four mobile integration constraints:

- **Small host binary footprint**: **`+609.6 KB`** linked iOS `arm64` Mach-O delta (hard CI gate `< 800 KB` in [`scripts/audit_binary_size.sh`](scripts/audit_binary_size.sh)) and **`~522 KB`** compressed Android APK delta (`1.48 MB` standalone zero-dep Prefab-v2 AAR, 16KB page-aligned; Kotlin `PocketEngine` lives in `sdk-android/`). Scoped intentionally to ~15 mainstream mobile model families.
- **Low iOS Jetsam dirty memory & honest decode allocation bounds**: Read-only `O_RDONLY + MAP_SHARED` GGUF mapping keeps weight pages clean and OS-reclaimable outside `phys_footprint`, paired with a 16KB demand-paged KV pool and a pre-allocated `StaticArena`. Real `operator new` interposition in Suite 38D checks **`0` heap allocations during forward decode steps**; note that `prt_memory_stats_t.decode_heap_alloc_count` tracks `StaticArena` overflows inside `DecodeNoMallocGuard`, and JSON FSM candidate selection (`select_next_value_token`) still allocates small heap scratch vectors outside that guard.
- **Constrained JSON subset & fail-closed validation**: A Jump-Ahead compressed FSM fast-forwards deterministic syntax spans and evaluates only valid candidate rows in the LM head (`0` network symbols inside `core/` and `backends/`). Supports a strict JSON Schema subset (`type`: `object`/`array`/`string`/`integer`/`number`/`boolean`, `properties`, `items`, `maxItems` `0..16`, `maxLength` `1..256`, `minimum`/`maximum`, string `enum`, `required` subset of `properties`, `additionalProperties: false`); unsupported keywords (`$ref`, `anyOf`/`oneOf`/`allOf`, union `type`, `pattern`, `uniqueItems`, `minItems > 0`, etc.) **fail closed** with `PRT_ERR_SCHEMA_INVALID (-8)` rather than being silently ignored.
- **Native mobile silicon backends**: Apple Metal + async 16-Core CoreML ANE on iOS/macOS; clean-room Arm64 NEON (`SDOT` / `8×8 BFMMLA`), 58-shader Vulkan 1.1+ compute (all 15 GGUF quants, sparse MoE & Qwen4 HC/PLE/QSA), and an optional `dlopen` Qualcomm QNN Hexagon HTP operator plugin (`libpocketrt_qnn.so`, `377 KB`) on Android/Linux.

---

## Head-to-Head vs. `llama.cpp` (4GB iPhone 13 & Apple M5 Max)

Measured live on the same physical **4GB iPhone 13 (`iPhone14,5`, Apple A15, iOS 27.2.1)** and **Apple M5 Max (64 GB)** with identical official GGUF files (`n_ctx=2048`), identical Mach `task_vm_info` telemetry, and explicit **`llama_synchronize(ctx)`** on `llama.cpp v1.2.0` (`Release`, Metal embedded + Accelerate + `libmtmd`).

> **Memory & JSON throughput accounting note**:
> - **Dirty (`phys_footprint`)** is the Mach counter iOS Jetsam uses to kill apps on OOM; it sums CPU dirty pages + Metal `IOGPU` graphics ledger buffers while excluding clean, OS-reclaimable `MAP_SHARED` GGUF file pages. **CPU-Mapped RSS (`task_vm_info.resident_size`)** counts user `pmap` pages faulted by the **CPU**: because PocketRT Unified Metal touches only the ~64 KB GGUF header on the CPU and lets the Apple GPU IOMMU read `newBufferWithBytesNoCopy:` weight pages directly (without CPU PTE faults), `phys_footprint` (which includes `IOGPU` buffers) can reproducibly exceed `resident_size` on Unified Metal, whereas `llama.cpp` touches weight pages on the CPU during load.
> - **`eff tok/s` (effective application JSON throughput)** includes deterministic JSON syntax tokens fast-forwarded by PocketRT's Jump-Ahead FSM (`generated_tokens_total / decode_s`), whereas **`step tok/s`** measures raw per-forward-pass kernel speed (`model_forward_steps / decode_s`). Use [`./scripts/bench_vs_llamacpp.sh`](scripts/bench_vs_llamacpp.sh) to inspect 5-trial **P50/P95 end-to-end wall-clock latency (`ms`)**, **actual forward steps**, and **automated JSON field semantic equivalence** side-by-side.

### Physical 4GB iPhone 13 (`iPhone14,5`, Apple A15)

> *Archive note: Raw logs in [`docs/benchmarks/raw/`](docs/benchmarks/raw/) currently cover `apple_m5_max/` and `honor_win_rt_sm8750/` only; iPhone 13 rows below are earlier project-measured captures awaiting raw-log archival.*

| Workload (Same GGUF File) | Engine / Mode | Cold Load | Vision | Warm Prefill | Decode | Dirty (`phys_footprint`) | CPU-Mapped RSS (`resident_size`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **iOS `arm64` Linked Binary Delta** *(dead-stripped)* | `llama.cpp` (LLM + `mtmd`, 100+ archs) | — | — | — | — | **`+11.72 MB`** *(+10.55 MB LLM-only)* | — |
| | **PocketRT `v0.3.1` (`main`)** (~15 mobile families) | — | — | — | — | **`+609.6 KB` (`19.7×` smaller)** *(v0.1 core: +415.8 KB)* | — |
| **`Qwen2.5-0.5B Q4_0`** · Text Q&A | `llama.cpp` Metal (`ngl=99`) | `720 ms` | — | **`49.4 ms`** | `52.5 tok/s` | `101.5 MB` | `520.5 MB` |
| | **PocketRT** (Unified Metal) | `103–891 ms` | — | `51.8 ms` | **`78.7 tok/s`** *(`1.50×`)* | **`31.6 MB`** | **`68.0 MB`** |
| **`Qwen2.5-0.5B Q4_0`** · Strict Receipt JSON | `llama.cpp` Metal + GBNF | `147 ms` | — | `131.8 ms` | `24.2 tok/s` (`1,650 ms`) | `74.2 MB` | `543.6 MB` |
| | **PocketRT** (Metal + Jump-Ahead) | **`104 ms`** | — | **`127.5 ms`** | **`598 ms`** (`2.76×` wall; `95.4 eff tok/s` incl. skipped syntax) | **`24.8 MB`** | **`64.9 MB`** |
| **`LFM2.5-VL-450M Q4_0`** · Receipt VLM (`448×448`) | `llama.cpp` Metal (`ngl=99`) | `605 ms` | `228.1 ms` | **`158.7 ms`** | `94.8 tok/s` | `254.1 MB` | `529.2 MB` |
| | **PocketRT** (Metal + Async 16-Core ANE) | **`219 ms`** | **`112.3 ms`** | `295.5 ms` | **`110.6 tok/s`** *(`1.17×`)* | **`68.9 MB`** | **`346.4 MB`** |
| **`MiniCPM-V-4.7-1B Q4_0`** · Receipt VLM (`448×448`) | `llama.cpp` Metal (`ngl=99`) | `3,367 ms` | `1,005.7 ms` | `293.7 ms` | `37.9 tok/s` | `1,242.2 MB` | `1,579.8 MB` |
| | **PocketRT** (Metal + Async 16-Core ANE) | **`165 ms`** *(`20.4×`)* | **`152.4 ms`** *(warm ANE)* | **`253.2 ms`** | **`42.2 tok/s`** *(`1.11×`)* | **`153.5 MB`** *(`8.1×`)* | **`1,100.4 MB`** |
| **`Qwen3-VL-2B Q4_K_M`** · Receipt VLM (`Q4_0` KV) | `llama.cpp` Metal (`ngl=99`) | **`SIGKILL`** | *Jetsam OOM* | *Killed on load* | *OOM* | *Exceeded 4GB Jetsam* | — |
| | **PocketRT** (Metal + Async 16-Core ANE) | **`105 ms`** | **`176.0 ms`** *(warm ANE)* | `2,094.1 ms` | **`15.1–17.8 tok/s`** | **`114.3 MB`** | `603.1 MB` |

### Apple M5 Max (64 GB Unified Memory, Synchronized Metal)

| Official GGUF (Text / VLM) | `llama.cpp v1.2.0` Metal (Prefill · Decode · Dirty RAM) | **PocketRT Unified Metal** (Prefill · Decode · Dirty RAM) | Speedup / Memory Win |
| :--- | :---: | :---: | :---: |
| **`Qwen2.5-0.5B Q4_0`** (Text) | `8.5 ms` · `542.4 tok/s` · `266.1 MB` | **`7.5 ms`** · **`730.4 tok/s`** · **`197.2 MB`** | **`1.35×` decode · `-69 MB`** |
| **`Qwen2.5-0.5B Q4_0`** (Strict JSON) | `16.5 ms` · `415.2 ms` (`103.6 tok/s`) · `288.9 MB` | **`9.9 ms`** · **`65.4 ms`** (`871.6 eff tok/s` aux.) · **`195.5 MB`** | **`6.35×` faster wall-clock decode** *(aux. `8.41× eff` incl. skipped syntax)* |
| **`LFM2.5-VL-450M Q4_0`** (Text / VLM) | `6.2 ms` · `816.9 / 819.2 tok/s` · `451.5 MB` | **`5.0 ms`** · **`1,157.1 / 1,027.1 tok/s`** · **`240.3 MB`** | **`1.42×` decode · `1.88×` Dirty** |
| **`MiniCPM-V-4.7-1B Q4_0`** (Text / VLM) | `12.2 / 23.2 ms` · `399.3 / 396.4 tok/s` · `1,589 MB` | **`8.9 / 17.0 ms`** · **`510.5 / 499.1 tok/s`** · **`335.6 MB`** | **`1.28×` decode · `4.73×` Dirty** |
| **`Qwen3-VL-2B Q4_K_M`** (Text / VLM) | `18.6 ms` · `292.9 / 252.8* tok/s` · `1,391 MB` | **`16.0 ms`** · **`328.5 / 291.7 tok/s`** · **`286.2 MB`** | **`1.12×–1.15×` · `4.86×` Dirty** |
| **`Qwen4-35B-A3B Q4_0`** (`32.17 GB` Sparse MoE, 256E/top-8, QSA 32K) | `97.73 tok/s` (`M=1`, no `blk.40` MTP in upstream run) | **`105.1 tok/s`** (`M=1` matched) · **`149.9 tok/s`** (`blk.40` MTP `K=1`, `122.0` ZH) · **`438.6 MB`** Dirty | **`+7.5%` matched `M=1` · `+53.3%` w/ native `blk.40` MTP** |
| **`Qwen3.5-35B-A3B Q2_K`** (`bartowski` `13.51 GB` Sparse MoE) | *— (PocketRT `Q2_K` Metal + 2-barrier Android CPU MoE)* | **M5 Max**: **`136.4 tok/s`** (`194.1 eff` JSON) · **Redmi K70 (16GB Android)**: **`7.49–9.40 tok/s`** · **`137.8 MB`** Dirty | **Flash-streamed 35B MoE on 16GB phone · `0` allocs** |

*\*`llama.cpp` VLM Q8_0 KV matched is `252.8 tok/s` (`290.7 tok/s` with FP16 KV at `1,391 MB`); PocketRT Q4_0 KV hits `291.7 tok/s` at `285.6 MB`.*

**Honest tradeoffs:**
- **Choose PocketRT when** you are embedding ~15 mainstream mobile VLM/LLM families into a size- and memory-constrained app: **`+609.6 KB`** linked iOS `arm64` delta (`19.7×` smaller than 100+-arch `llama.cpp + mtmd`, reflecting narrower mobile scope), `3×–8×` lower iOS `phys_footprint` dirty RAM (`MAP_SHARED` zero-copy Metal runs `Qwen3-VL-2B` on a 4GB iPhone 13 where `llama.cpp` Metal hits `SIGKILL`), `1.12×–1.50×` faster Metal single-token decode (`+7.5%` matched `M=1` and `+53.3%` with native `blk.40` MTP on `Qwen4-35B-A3B`), `2.76×–6.35×` shorter end-to-end strict JSON wall-clock decode (auxiliary `3.94×–8.41× eff tok/s` includes FSM-skipped syntax tokens), `25.2–64.4 ms` Whole-Tile Metal ViT + async 16-Core ANE vision, demand-paged 128K KV, and `0` forward-loop `operator new` calls.
- **Choose `llama.cpp` when** you need mature battle-tested production stability across 100+ model architectures, faster desktop GPU ViT vision (`9–27 ms` vs PocketRT's `25.2–64.4 ms` Metal ViT / `45–97 ms` ANE on M5 Max), faster long `M > 200` VLM prefill on `LFM2.5-VL`/`Qwen3-VL-2B`, audio/diffusion pipelines, or server continuous batching.

> Full M5 Max head-to-head numbers, 4-VLM Metal ViT matrix, Qwen4 `blk.40` MTP (`149.9 tok/s`) + 32K QSA needle retrieval (`3K/6.7K/12.8K`), **physical HONOR WIN RT Snapdragon 8 Elite (`SM8750` / Adreno 830 / Hexagon HTP v79, Android 17)**: **`38/38` Oracle PASS**, **`0.187 ms` live Hexagon HTP v79 `Q4_K` Direct NEON** & **`POCKETRT_QNN_W8A16=1`** (`3.94×` faster fused `Gate+Up` pair `1.029 ms`, `Qwen2.5-0.5B Q4_K_M` `+16.6%` / `Qwen3-0.6B` `+19.7%` prefill & `-32.5%` ION evictions, `523 KB` zero-header `libpocketrt_qnn.so`), **Adreno 830 Whole-Tile 1-CmdBuf Vulkan ViT + On-GPU Argmax** (`LFM2.5-VL` **`623.5 ms`** ViT / **`143.1 tok/s`** text & **`104.8 tok/s`** VLM decode / `240.9 eff` JSON; **`MiniCPM-V 4.7` Vulkan DeltaNet GPU `49.2 tok/s` / `101.4 eff` JSON**, `Qwen3-0.6B` **`53.6 tok/s`**, `Qwen3-VL-2B` **`24.8 tok/s`**), **`65.74 GB/s`** Adreno 830 `Q4_0` HW BW, **`0.520 ms`** 1080p NV12 preprocess + 15m unplugged Wi-Fi thermal/power (`6.29 W`, `40.0/74.3°C`, `55.4 MB` Dirty) & [archived raw logs](docs/benchmarks/raw/honor_win_rt_sm8750/), physical **Xiaomi Redmi K70 (`SM8550` / Adreno 740, 16GB HyperOS)**: `7.49–9.40 tok/s` 35B-A3B `Q2_K` (`137.8 MB` Dirty), + **RK3568 Mali-G52** are in [docs/BENCHMARK_REPORT.md](docs/BENCHMARK_REPORT.md). Reproduce locally with [`./scripts/bench_vs_llamacpp.sh`](scripts/bench_vs_llamacpp.sh).

---

## Key Capabilities

- **3-Part Orthogonal KV Cache Stack (`Paging · Quant/Sparsity/Sharing · Persistence`) — Verified up to 98K–128K Synthetic/Needle Context**:
  - **Paging & Long-Context Base (128K Demand-Paged `mmap` + Auto-YaRN RoPE + `hd=256` Flash-Prefill)**: 16KB page-aligned anonymous `mmap` KV pool (`16K–128K` virtual ctx, faulting `0` physical RAM until written), native GGUF `rope.scaling.*` & automatic **YaRN NTK-by-parts RoPE** (`mscale^2` attention scaling — verified live on `Qwen3-0.6B` **`48K` (`46,555` tok) > `40,960` native limit** with `EXACT HIT`), full `hd=64/128/256` FP32-SRAM Metal Flash-Prefill (`MiniCPM-V-4.7` **`32K` `1,906 tok/s`** / **`98K` `774 tok/s`**; `Qwen4-35B-A3B` **`64K` QSA `610 tok/s`**), plus OS page reclaim (`MADV_FREE_REUSABLE` / `MADV_DONTNEED`) wired to iOS/Android memory warnings.
  - **Compression & Sparsity (`Turbo3`, `K8V3`, `TURBO3_2ZONE` & MIT *Quest*)**: Deterministic Randomized Fast Walsh-Hadamard Transform (`RHT`) + closed-form Least-Squares scale refit. `PRT_KV_QUANT_AUTO` selects symmetric **`Turbo3`** (`14 B / 32`, `-58.8%` vs `Q8_0`, `-78.1%` vs `FP16`) for Hybrid models (`MiniCPM-V-4.7` 98K `270.9 MB` KV, `Qwen4-35B` 64K `362.9 MB` KV, 100% needle hits), and asymmetric **`K8V3`** (`K=Q8_0 [34 B] + V=Turbo3 [14 B]`, `-29.4%` vs `Q8_0`, `-62.5%` vs `FP16`) for Dense 24–28L models (`Qwen3`/`Qwen2.5`/`Qwen3-VL`) to eliminate softmax Key outlier collapse (`max|K|=518.4`). **`PRT_KV_QUANT_TURBO3_2ZONE`** adds zero-retraining Two-Zone Online-Softmax `LSE` Merge: an SLC-friendly lossless `FP16` Hot-Ring + non-contiguous `FP16` **Pinned Spans** (`prt_session_pin_span` + automatic `<tools>...</tools>` schema pinning) merged via exact log-sum-exp with the `3.50 bpe` `Turbo3` Far-Pool (`9,732×` lower local/needle error, `0` decode heap allocs), plus training-free **MIT *Quest* 16-Token Page `[k_min, k_max]` outward-rounded `FP16` bounding-box indexing** (`7.3×` Far-Zone pruning at `cos = 0.999722`).
  - **Cross-Layer Sharing & Compact Sparse Index (`LastKV` `N → 1L` + MFlashKV Compact QSA Indexer)**: Native zero-copy GGUF execution for post-trained `LastKV` models (`<arch>.lastkv.*` + `FP16` `blk.<il>.lastkv.*`, `< 1e-5` parity across all 5 `LastKV` reference cases in CI — pass `LASTKV_GOLDEN_DIR=/path/to/safetensors` to verify directly against upstream `.safetensors` dumps). Stacks `N → 1L` cross-layer donor sharing (`8L → 1L` on `Qwen3.5`, `10L → 1L` on `Qwen4-35B-A3B`) directly on top of **`Turbo3` (`3.50 bpe`)**, cutting `Qwen4-35B-A3B` 128K KV from `2.50 GB` (`FP16`) to **`~56 MB`**. Inspired by MiniMax **MFlashKV**, Qwen4's QSA Indexer replaces full-context raw unpooled keys with a `512`-slot power-of-2 tail ring + `FP16` pooled index, collapsing 128K 10-layer QSA memory from `800.0 MiB` to **`82.50 MiB` (`-89.7%`)** — and to **`8.25 MiB` (`-99.0%`)** under `LastKV` single-pool sharing!
  - **Flash-Streaming Sparse MoE Engine (Grouped GEMM Prefill + Lock-Free Async `L → L+1` LES Lookahead + Global Unpartitioned Exact-LRU + 16KB `LCO-*` Zero-Copy Loader)**: Zero-alloc `StaticArena` Counting-Sort **Expert-Major Grouped GEMM** (`M > 1` Prefill & speculative/MTP verify with hoisted batched Shared Expert, ascending-`eid` elevator flash scan, and `0.00e+00` canonical slot reduction parity), a zero-dirty-RAM sleeping SPSC I/O worker running **`L → L+1` monotonic router lookahead (`93.1%` hit rate, `~4 µs`/layer)** + single global unpartitioned cross-layer Exact-LRU (`MADV_DONTNEED` cold eviction), **`tools/repack_moe_gguf.py`** zero-loss 16KB page-aligned MoE repacker, and native zero-copy execution of OpenBMB **`les.moe.layout` v1 (`LCO-*`)** expert-major packed GGUFs (`3 → 1` flash IOPS per expert across CPU & Apple Metal GPU).
  - **Persistence & Reuse (`.kvsnap` v3, `R07` Ring-Rollback Guard, Auto-LCP & Rolling Compaction)**: Active-only atomic `.kvsnap` (`PKVS` v3 with 64-bit model fingerprint, non-contiguous pinned spans, compact `LastKV` consumer state & FNV-1a integrity check; `54–121 ms` restore on 8K–32K `MiniCPM-V-4.7`), rollback-safe prompt-tail ring checkpointing (preventing `> 2W` `--think` or speculative rollouts from corrupting cached prompt prefixes on `rewind_to`), automatic Longest-Common-Prefix KV reuse (`4,457.7 ms` cold 8K prefill → `43.8 ms` on warm cached-prefix hit on `Qwen3-0.6B`, i.e. `101.9×` warm-cache reuse vs. cold prefill), and **rolling context compaction** (`compactContext` / `compact_context` + automatic near-ceiling UI compaction in both iOS & Android Showcase Apps).
- **Cross-Platform Vendor-Native Core & Zero-Header Qualcomm QNN Hexagon HTP Operator Module (`libpocketrt_qnn.so`)**: Apple Metal (including wide-M `BM=64` `simdgroup_matrix` ViT/Prefill GEMM, Whole-Tile Single-CommandBuffer VLM Head Patch + `2×2` Window Merger + Trailing Spatial Projector fusion, single-sweep `M=1..4` On-GPU Argmax, single-CommandBuffer on-GPU Native `LastKV` w/ PartialRoPE + SwiGLU `dynq/dyno` + `xhdual` + Single-Pool QSA, and on-GPU `TURBO3_2ZONE` + MIT *Quest* bounding-box sparsity), Accelerate AMX, CoreML 16-Core ANE, runtime `FEAT_DotProd` / `AT_HWCAP` Arm64 4-row `SDOT` + `AT_HWCAP2` `ARMv8.6/v9 8×8 BFMMLA` (`365 GFLOPS`), **58 embedded `spirv-val`-verified Vulkan 1.0/1.1+ SPIR-V shaders** (executed live on **Linux Mesa Lavapipe Software Vulkan 1.3** across `40/40` differential suites in GitHub Actions CI, covering all 15 quant types, sparse MoE, and Qwen4 HC/PLE/QSA; including **Whole-Tile Resident Single-`VkCommandBuffer` & 1-Layer Streaming ViT Vision Encoder** `32×32×16` shared-memory tiled `f16_bf16_gemm` w/ exact FP32 accumulation + fused bias/residual/GELU, `vit_qkv_split_rope2d`, `vit_spatial_win` `2×2` window merger, and 8-way parallel `vit_bidir_attn` supporting SigLIP `hd=72` & Qwen3-VL `2D RoPE`/DeepStack + multi-region zero-copy `mmap` coexistence; **On-GPU Two-Stage `M=1..4` Greedy & Speculative Argmax (`argmax_f32`)** eliminating `608 KB–2.4 MB` per-step logit readback; **Unified-Graph On-GPU Native `LastKV` (`N → 1L`, `lastkv_consumer_store` + `lastkv_consumer_gqa`)** w/ PartialRoPE, SwiGLU `dynq/dyno`, `xhdual`, `TURBO3_2ZONE` & `.kvsnap`; `SPV_KHR_integer_dot_product` `dp4a`, wide-wave `TILE_M=4` GEMM, `IQ4_NL`, `GeGLU`, `Qwen3.5` / `MiniCPM-V 4.7` Gated DeltaNet & interleaved `[Q | Gate]` attention w/ 4D `IMRoPE`, on-GPU Two-Zone `TURBO3_2ZONE` Hot-Ring/Pinned-Span + MIT *Quest* `[k_min, k_max]` bounding-box sparsity, Hadamard `Turbo3`/`K8V3` KV & partial/128K YaRN `mscale^2` RoPE, Gemma-2/3 4-norm & softcap, Wave8/16/32/64/128 portable, dynamic `dlopen` — zero hard `libvulkan.so` dependency), and a real out-of-the-box **Qualcomm QNN / Hexagon HTP + FastRPC `rpcmem` dynamic operator module** (`scripts/build_qnn_plugin.sh` or `-DPOCKETRT_BUILD_QNN_PLUGIN=ON` -> 16KB-aligned `libpocketrt_qnn.so` (`377 KB`) compiled with Android NDK alone via clean-room `backends/qnn_plugin/qnn_minimal_abi.h`: supports zero-flat-symbol `QnnInterface_getProviders` / `QnnSystemInterface_getProviders` vtable resolution on `-fvisibility=hidden` Maven/OEM `libQnnHtp.so`, **single-pass register-resident Arm64 NEON direct `Q4_0`/`Q8_0` & full K-Quant (`Q4_K`/`Q6_K`/`Q2_K`/`Q3_K`) -> `W8A8`/`FP16`/`W8A16` unpacking**, ViT `.bin` v1 + dynamic `qti.aisw::MatMul` `W8A8`/`FP16`, **row-chunked fused dual-projection `prt_qnn_llm_matmul_pair` (`Gate+Up` in 1 FastRPC call)**, **`W8A16` (`POCKETRT_QNN_W8A16=1`) on-DSP `qti.aisw::Dequantize + FP16 MatMul` (`2×` `rpcmem` slot density)** & Counting-Sort Sparse MoE v2, zero-copy `libcdsprpc.so` `rpcmem` ION `QNN_TENSORMEMTYPE_MEMHANDLE` Exact-LRU slots strictly bounded by `384 MB` (`<=12 GB` RAM) / Xiaomi HyperOS `900 MB` FastRPC guard, DCVS v3 `BURST` power voting, and 2-strike DSP SSR mid-decode fallback).
- **Universal GGUF Ecosystem, Modern Samplers, Multi-Image VLM & On-Device RAG**:
  - **Broad Mainstream GGUF Architectures, Quants & Zero-Copy External Linking**: Native zero-copy execution (`F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, **`IQ4_NL`**, **`IQ4_XS`**) for `Qwen2.5/3/3.5/4`, `Qwen3-VL`, `MiniCPM-V 4.7 / MiniCPM5`, `LiquidAI LFM2.5-VL`, `SmolVLM2`, **`Llama-3.2`**, **`Gemma-2 / Gemma-3`**, **`Phi-3.5 / Phi-4-mini`**, **`Mistral / Ministral`**, and **`DeepSeek-R1-Distill`**, zero-copy external GGUF file linking (`0` bytes duplicated in app storage), **multi-image VLM comparison** (`prt_session_generate_images` / `prt_session_chat_images`), and zero-dependency **multi-page PDF structured JSON extraction** (`PDFKit` on iOS, `PdfRenderer` on Android).
  - **Zero-Alloc Anti-Repetition & Modern Samplers (`repeat_penalty`, `min_p`, `top_p`, `top_k`)**: Pre-allocated session arena ring buffer + `O(V)` partial Top-K / `min_p` / nucleus `top_p` filtering — 100% lossless bit-exact between `M=1` standard and `M=4` / Qwen4 MTP speculative decoding (`0` decode heap allocations) across C ABI, Swift/Kotlin/Python SDKs, Showcase UIs, and OpenAI endpoints.
  - **Auto-Detected Multi-Turn Chat Templates (`prt_session_chat`) & Multimodal OpenAI `image_url`**: Inspects `tokenizer.chat_template` in GGUF metadata across 7 families (`ChatML`, `Llama-3`, `Gemma`, `Phi-3/4`, `Mistral`, `DeepSeek-R1`, `SmolVLM2`), and supports OpenAI-compatible `POST /v1/chat/completions` (both text and `data:image/...;base64,...` multimodal `image_url` arrays, JSON + SSE) in `pocketrt-serve` and mobile Showcase `LocalApiServer`s.
  - **On-Device Semantic Embeddings & Local RAG (`prt_session_embed_text`)**: Extracts L2-normalized FP32 dense embeddings (`AUTO / MEAN / CLS / LAST` pooling + `prt_cosine_similarity`) across Metal, Arm64 NEON, and Vulkan, plus OpenAI-compatible `POST /v1/embeddings` in both `pocketrt-serve` and the mobile Showcase `LocalApiServer`.
- **Structured JSON & Tool Calling**: Jump-Ahead Compressed FSM skips deterministic syntax tokens and evaluates only FSM-allowed rows in the LM head (`matvec_rows`). Unsupported schema keywords fail closed with `PRT_ERR_SCHEMA_INVALID (-8)`.
- **Hardening & Zero-Network Core**: Bounds/recursion checks for GGUF & JSON Schema, Attention-Sink sliding window, atomic `cancel()`, oversized image clamping, and zero network symbols inside `core/` & `backends/`. Optional opt-in local OpenAI-compatible API server (`127.0.0.1:8080`) lives strictly in `apps/` / `tools/`. Official verified GGUF links and CN mirrors live in [docs/MODELS.md](docs/MODELS.md).

---

## Research Foundations & Referenced Papers

PocketRT systematically adapts frontier systems and ML papers from leading labs into a zero-retraining, zero-decode-allocation mobile C++20/Metal/Vulkan/NEON runtime:

| Subsystem | Referenced Paper / System | Core Mechanism Adapted & PocketRT Mobile Engineering |
| :--- | :--- | :--- |
| **Rotated Low-Bit KV Quantization** | **Google *TurboQuant*** *(ICLR 2026)* · ***QuaRot / PolarQuant*** *(2024–2025)* | In-register Randomized Fast Walsh-Hadamard Transform (`RHT`) + 3-bit Lloyd-Max centroids + closed-form LSQ scale refit: symmetric **`Turbo3` (`3.50 bpe`, `-78.1%` vs FP16)** for Hybrid models and outlier-safe asymmetric **`K8V3` (`6.00 bpe`)** for Dense models. |
| **Cross-Layer Shared KV Cache** | ***LastKV*** *(Zefan Cai et al., 2026)* | Native zero-copy GGUF execution of `N → 1L` shared donor KV (`8L/10L → 1L`) + `O(1)` consumer ring + `PartialRoPE` SwiGLU dual-subspace adapter; stacks orthogonally on `Turbo3` for **`36×–45×` total KV compression** (`< 1e-5` across all 5 official golden fixtures). |
| **Two-Zone Anchors & Exact LSE Merge** | **MIT *DuoAttention*** *(ICLR 2025)* · ***StreamingLLM*** *(ICLR 2024)* | Disjoint Two-Zone Online-Softmax `LSE` merge combining an SLC-resident lossless `FP16` Hot-Ring + Attention Sink + non-contiguous `FP16` **Pinned Spans** (auto-pinning `<tools>` schemas) with the `3.50 bpe` `Turbo3` Far-Pool (**`9,732×` lower local/tool error**). |
| **Compact Sparse Attention Index** | **MiniMax *MFlashKV*** *(2026)* | Replaces Qwen4 QSA full-context raw unpooled keys with a `512`-slot power-of-2 tail ring and stores pooled keys in `IEEE FP16`, shrinking 128K 10-layer QSA memory from `800.0 MiB` to **`82.50 MiB` (`-89.7%`)** — and **`8.25 MiB` (`-99.0%`)** with `LastKV`. |
| **Page Bounding-Box KV Sparsity** | **MIT *Quest*** *(ICML 2024)* · **ByteDance *ShadowKV*** *(2025)* | Training-free 16-token page outward-rounded `FP16` `[k_min, k_max]` bounding boxes in the Hadamard-rotated domain for exact upper-bound Far-Zone page pruning (`7.3×` pruning at `cos = 0.999722`, `0` decode allocs). |
| **16KB Demand Paging & Context Extension** | **UC Berkeley *vLLM PagedAttention*** *(SOSP 2023)* · ***YaRN*** *(ICLR 2024)* | 16KB OS demand-paged anonymous `mmap` KV pool (`0` physical RAM faulted until touched + `MADV_FREE_REUSABLE` / `MADV_DONTNEED` reclaim on memory warnings) + automatic NTK-by-parts YaRN RoPE (`mscale^2` temperature scaling up to `128K`). |
| **Prefix Reuse & Rollback Persistence** | **LMSYS *SGLang RadixAttention*** · ***LMCache*** *(2024)* | Automatic Longest-Common-Prefix KV reuse (`4,457.7 ms → 43.8 ms` warm cached-prefix hit vs. cold 8K prefill), `R07` rollback-safe prompt-tail ring checkpointing across `> 2W` `--think` rollouts, and atomic `.kvsnap` v3 disk snapshots. |
| **Flash-Aware MoE Bundling & Alignment** | **Apple *LLM in a Flash*** *(ACL 2024)* | `tools/repack_moe_gguf.py` places hot resident tensors first, aligns all tensors to 16KB physical OS pages, and losslessly bundles per-expert `gate/up/down` slices to eliminate cross-page flash read amplification. |
| **Lookahead Expert Scheduling & Grouped GEMM** | **OpenBMB *LES 1.0 / 2.0* & `llama.cpp-omni`** *(2026)* | Zero-dirty-RAM sleeping SPSC I/O worker running `L → L+1` monotonic router lookahead (**`93.1%` hit rate**, `~4 µs`/layer), zero-alloc Counting-Sort **Expert-Major Grouped GEMM** prefill, and native zero-copy `les.moe.layout` v1 (`LCO-*`) support (`3 → 1` flash IOPS/expert). |
| **Global Expert LRU & Mobile NPU Guards** | **SJTU IPADS *PowerInfer-2*** · ***MoE-Infinity*** *(2024)* · ***MobiInfer*** *(2026)* | Unpartitioned cross-layer global Exact-LRU cold-expert eviction (`MADV_DONTNEED`) + elevator ascending-`eid` flash scan, plus Qualcomm Hexagon HTP `v68/v73` `W8A8` vs `v75/v79` `FP16` routing & Xiaomi HyperOS `900 MB` FastRPC mapping budget guard. |
| **Jump-Ahead Structured JSON** | **LMSYS *SGLang Compressed FSM*** · ***Outlines*** *(2024)* | Compiled JSON Schema subset deterministic jump-ahead token fast-forwarding paired with sparse FSM-allowed LM-head evaluation (`matvec_rows`), cutting JSON wall-clock decode `2.76×–6.35×` (`3.9×–8.4× eff tok/s` incl. skipped syntax; fails closed on unsupported keywords). |
| **Native MTP & Speculative Verification** | **DeepSeek-V3 / Qwen4 *Native MTP*** · ***EAGLE-3*** *(2025)* | Single-CommandBuffer on-GPU Qwen4 `blk.40` native Multi-Token Prediction with `O(1)` step-0 DeltaNet/PLE snapshot rollback (**`+42.6%` decode speedup**, **`+53.3%` faster** than `llama.cpp`) and deduplicated multi-token MoE verification. |

---

## 3-Line Quickstart

### iOS / macOS (Swift Package Manager)

Add `https://github.com/yushui2022/PocketRT.git` in Xcode or `Package.swift`:

```swift
import PocketRT

struct Receipt: Codable { let merchant: String; let total: Double; let currency: String }

let engine = try PocketEngine(modelURL: ggufURL, mmprojURL: mmprojURL, backend: .auto, memoryTier: .strict4GB)
let (reply, _) = try await engine.chat([.user("Summarize this receipt")], enableThinking: false)
let (receipt, _, metrics) = try await engine.extract(cgImage, as: Receipt.self, jsonSchema: schemaJSON)
let vec = try await engine.embed("Lunch 38.5 CNY") // L2-normalized FP32 vector for on-device RAG
```

### Android (`sdk-android` Gradle Kotlin Module vs. Standalone Zero-Dep `.aar`)

- **`sdk-android/` Gradle module** (`PocketEngine.kt`, uses `kotlinx-coroutines-android` + `kotlinx-serialization-json`):

```kotlin
import org.pocketrt.*

PocketEngine(
    modelPath = ggufPath,
    mmprojPath = mmprojPath,
    backend = PocketBackend.AUTO,
    memoryTier = PocketMemoryTier.STRICT_4GB,
).use { engine ->
    val (reply, _) = engine.chat(listOf(PocketChatMessage.user("Summarize this receipt")))
    val res = engine.extract<Receipt>(bitmap, jsonSchema = schemaJson)
    val vec = engine.embed("Lunch 38.5 CNY")
}
```

- **Standalone `PocketRT-arm64-v8a.aar`** (zero external Maven dependencies — ships `org.pocketrt.PocketLiteEngine`, `org.pocketrt.PocketNative`, and NDK Prefab v2 C headers):

```java
try (org.pocketrt.PocketLiteEngine engine = new org.pocketrt.PocketLiteEngine(ggufPath)) {
    String reply = engine.chatUser("Summarize this receipt");
    String json  = engine.extractJson(bitmap, "Extract receipt fields", schemaJson);
    float[] vec  = engine.embed("Lunch 38.5 CNY");
}
```

### Python (Zero-Dependency `pip` / `ctypes` SDK — macOS / Linux)

Install with `pip install ./sdk-python` (or import `sdk-python/pocketrt.py` directly):

```python
from pocketrt import PocketEngine

with PocketEngine("models/Qwen3-0.6B-Q8_0.gguf") as engine:
    reply, metrics = engine.chat([{"role": "user", "content": "Give me 3 mobile RAG tips."}])
    q_vec, doc_vec = engine.embed(["mobile invoice total", "Receipt: Coffee 38.50 CNY"])
    score = PocketEngine.cosine_similarity(q_vec, doc_vec)
```

---

## Build, Showcase App & Reproduce Benchmarks

```bash
# 1. Run 40 operator, security & runtime differential suites (synthetic GGUF numerical parity across FP32-Ref / Arm64 NEON / Metal / Vulkan 58 SPIR-V shaders / QNN provider harness, JSON truncation/completion contracts, hostile-GGUF bounds & 0 decode heap allocations), 5-stage roofline, sustained thermal self-test, and Swift XCTests:
./scripts/run_tests_and_bench.sh

# 1a. Run Real-Model Official HuggingFace GGUF E2E Quality, P50/P95 JSON Latency & TURBO3_2ZONE Gate (also enforced in GitHub Actions CI):
python3 ./scripts/run_real_model_e2e_ci.py --auto-download

# 1b. Run 15-minute sustained thermal decay & Coulomb-counted battery power (`mAh / 1K tokens`) benchmark (host or unplugged Android via Wi-Fi ADB):
./scripts/run_sustained_thermal_bench.sh --android --model /data/local/tmp/model.gguf --backend auto --qnn --duration-sec 900

# 2. Reproduce PocketRT vs. llama.cpp head-to-head on your Mac (5-trial P50/P95 E2E latency, forward steps & JSON semantic equivalence assertion):
./scripts/bench_vs_llamacpp.sh --llama-src /path/to/llama.cpp --llama-build /path/to/llama.cpp/build-metal --models-dir /path/to/ggufs --image receipt.png

# 3. Build universal Apple Silicon .xcframework (ios-arm64 + ios-arm64-simulator + macos-arm64) & audit iOS arm64 binary delta (+609.6 KB, < 800 KB gate):
./scripts/build_xcframework.sh && ./scripts/audit_binary_size.sh

# 4. Build & install the SwiftUI Showcase App on USB iPhone (or build unsigned v0.3.1 IPA for Releases):
./scripts/run_showcase_ios.sh <DEVICE_UDID>
./scripts/build_ios_showcase_ipa.sh

# 5. Offline workstation model converters (install optional export deps first via `pip install -r tools/requirements-export.txt`):
python3 tools/export_coreml_ane.py --mmproj mmproj.gguf --out Vision_ANE.mlpackage --quant lut8 --compile
python3 tools/export_qnn_htp.py --mmproj mmproj.gguf --out build-qnn --htp-arch v79
python3 tools/convert_lastkv_to_gguf.py --base-gguf Qwen3.5-4B-Q4_K_M.gguf --lastkv-dir LastKV-Qwen3.5-4B --out LastKV-Qwen3.5-4B-Q4_K_M.gguf
python3 tools/repack_moe_gguf.py --in Qwen_Qwen3.5-35B-A3B-Q2_K.gguf --out Qwen_Qwen3.5-35B-A3B-Q2_K-16k.gguf --mode standard

# 6. Build Android arm64-v8a AAR (Prefab v2 + classes.jar; ~522 KB APK delta, 16KB aligned) + native Android Showcase APK & run ADB verification:
./scripts/build_android_aar.sh && ./scripts/build_android_showcase_apk.sh && ./scripts/run_on_android.sh --models-dir /path/to/ggufs

# 7. Optional standalone zero-dependency local OpenAI-compatible server (/v1/chat/completions w/ multimodal image_url + /v1/embeddings, 128K + Turbo3/K8V3 + Auto-LCP, strictly outside zero-network Core SDK):
./scripts/build_serve.sh
./build-host/pocketrt-serve --model models/Qwen3-0.6B-Q8_0.gguf --ctx 131072 --kv auto --port 8080 --no-think
```

---

## Scope, Dependencies, ABI & Licensing Boundaries

To help engineering teams evaluate PocketRT accurately:

- **Synthetic Differential Suites, Local Sanity Evals & Real-Model Boundaries**: The `40/40` C++ suites in `tests/oracle/` use compact deterministic GGUF fixtures, ASan/UBSan checks, live Linux Mesa Lavapipe Vulkan 1.3 execution (58-shader static audit + live parity for all 15 quant types, sparse MoE, and Qwen4 HC/PLE/QSA), and a QNN provider simulator to verify operator parity, fail-closed schema validation, JSON completion/truncation contracts, and hostile-GGUF bounds. Real-model CI ([`scripts/run_real_model_e2e_ci.py`](scripts/run_real_model_e2e_ci.py)) gates **`Qwen2.5-0.5B-Instruct Q4_0`**, **`SmolLM2-135M-Instruct Q4_K_M`**, and macOS **`LFM2.5-VL-450M` receipt extraction**. The 90-item harness in [`scripts/bench_small_models_eval.py`](scripts/bench_small_models_eval.py) is a **local `GSM8K-style / MMLU-style / CEval-style` sanity suite**, not an official leaderboard benchmark, and `llama.cpp` tables in [docs/BENCHMARK_REPORT.md](docs/BENCHMARK_REPORT.md) are project-measured reports (not independently reproduced). `prt_memory_stats_t.kv_cache_allocated_bytes` reports OS-resident KV pages via `mincore()` (on Apple Metal, `IOGPU` marks the entire no-copy KV `MTLBuffer` `MINCORE_INCORE` on first GPU write while XNU compresses zero/low-entropy backing pages inside `os_phys_footprint_bytes`). Always validate your own SHA-256-verified GGUF checkpoint, schemas, prompts, thermal profile, and target devices before production rollout.
- **Zero-Dependency Runtime vs. Offline Converter Tools**: Core `libpocketrt`, `PocketRT.xcframework`, `PocketRT-arm64-v8a.aar`, and `sdk-python/pocketrt.py` have **zero** third-party package or network dependencies. Offline workstation export scripts under `tools/` (`export_coreml_ane.py`, `convert_lastkv_to_gguf.py`, `export_qnn_htp.py`) require `numpy` / `torch` / `coremltools` / `safetensors` — install them via [`tools/requirements-export.txt`](tools/requirements-export.txt).
- **Clean-Room Arm64 NEON Naming & Qualcomm QNN Runtime Requirements**: `PRT_BACKEND_ARM_NEON` (aliased as `PRT_BACKEND_KLEIDIAI_CPU` for backward compatibility) consists 100% of PocketRT's own MIT-licensed Armv8.2/v8.6/v9 NEON (`SDOT`/`BFMMLA`) micro-kernels and does **not** link Arm's external KleidiAI library. Similarly, `libpocketrt_qnn.so` compiles with Android NDK alone using clean-room ABI declarations (`qnn_minimal_abi.h`), while actual Hexagon DSP execution on a Snapdragon phone requires Qualcomm's QNN HTP (`libQnnHtp.so` + `libQnnHtpV*Skel.so`) and device FastRPC (`libcdsprpc.so`) libraries at runtime.
- **Apple Silicon Slices, Pre-1.0 Maturity & C ABI Policy**: PocketRT is an actively iterating `v0.3.x` pre-`1.0` runtime (open-sourced in late Dec 2026 with AI-assisted development gated by 40 differential suites, live Metal/Lavapipe-Vulkan CI, and real-GGUF E2E checks). Prebuilt `PocketRT.xcframework` targets Apple Silicon (`ios-arm64`, `ios-arm64-simulator`, `macos-arm64`; Intel `x86_64` Macs build from CMake source). While `PRT_ABI_VERSION_MAJOR == 0`, option structs carry `struct_size` negotiation (`prt_abi_version()`), and consumers should pin exact release tags/commits, ship matching header + binary versions, and complete target-device thermal/accuracy validation before production deployment.
- **MIT Code License vs. Model Weights**: PocketRT's [MIT License](LICENSE) covers all source code, shaders, SDKs, and tools in this repository; downloaded GGUF model checkpoints remain governed by their respective upstream model licenses.

See [docs/MODELS.md](docs/MODELS.md) for verified model downloads, [docs/SUPPORT_MATRIX.md](docs/SUPPORT_MATRIX.md) for Tier-1 CI-gated vs Tier-2 experimental support, [docs/DECISION_LOG.md](docs/DECISION_LOG.md) for bug escapes & engineering decisions, [docs/BENCHMARK_REPORT.md](docs/BENCHMARK_REPORT.md) for measurements & raw logs, [llms.txt](llms.txt) / [skills/pocketrt/SKILL.md](skills/pocketrt/SKILL.md) for agent integration, and [CONTRIBUTING.md](CONTRIBUTING.md) for contribution guidelines.

## License

[MIT License](LICENSE). See [NOTICE](NOTICE) for open-source specification attributions.
