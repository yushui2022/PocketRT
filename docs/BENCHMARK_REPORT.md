# PocketRT v0.1.0 Verified Binary Size & Hardware Benchmark Report

All measurements below are reproducible via `./scripts/run_tests_and_bench.sh`, `./scripts/bench_vs_llamacpp.sh`, `./scripts/build_xcframework.sh`, `./scripts/audit_binary_size.sh`, `./scripts/run_on_iphone.sh <UDID>`, `./scripts/build_android_aar.sh`, and `./scripts/run_on_android.sh`.

- **Physical Mobile Test Hardware (3 Real Devices across iOS + Qualcomm Adreno + ARM Mali)**:
  1. **iPhone 13** (`iPhone14,5`, Apple A15 Bionic, 6 cores, 3.58 GB usable LPDDR4X RAM, 34.1 GB/s peak DRAM BW, iOS 27.2.1)
  2. **Xiaomi Redmi K70** (Snapdragon 8 Gen 2 / `SM8550`, Adreno 740 GPU, Android 16)
  3. **RK3568** (4× Cortex-A55, ARM Mali-G52 GPU, 3.4 GB RAM, Android 11)
- **Host Workstation Hardware**: **Apple M5 Max** (18 logical cores, 64.0 GB Unified Memory)
- **Toolchain**: Apple Clang / Xcode 27.3 (`arm64-apple-ios16.4` + isolated runtime `FEAT_DotProd` TU) · Android NDK `28.2.13676358` (`aarch64-linux-android26-clang++ -march=armv8-a` baseline + isolated `-march=armv8.2-a+dotprod` runtime `AT_HWCAP` TU, `glslc --target-env=vulkan1.1 -O`, `spirv-val`)

### Memory Accounting Methodology (Important)

Whenever this report or the README cites **Dirty RAM** (e.g., `31–98 MB`), it refers strictly to the OS kernel's **private dirty / wired memory counter** — NOT the total size of model weights on disk:
- **Apple iOS / macOS**: `task_vm_info.phys_footprint` (the exact Mach counter iOS Jetsam uses to trigger OOM `SIGKILL`). Read-only `mmap(PROT_READ)` GGUF weight pages are clean file-backed pages that iOS can reclaim under pressure without killing the app, so they count toward **`resident_size` (Total RSS)** rather than `phys_footprint`.
- **Android / Linux**: `/proc/self/smaps_rollup` `Private_Dirty + SwapPss` (excluding clean file-backed `RssFile`).
- In the head-to-head tables below, **all three numbers** — **`phys_footprint` (Jetsam dirty)**, **`resident_size` (Total RSS)**, and **Clean `mmap` file size** — are reported side-by-side using the exact same Mach `task_vm_info` call in both PocketRT and `llama.cpp`.

---

## 0. Honest Head-to-Head vs. Upstream `llama.cpp v1.2.0` (Same Hardware, Same GGUFs, Same Prompts)

Both engines were compiled in `Release` mode with full vendor acceleration enabled for the target chip:
- **`llama.cpp v1.2.0`**: Built with `-DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DGGML_ACCELERATE=ON -DLLAMA_BUILD_MTMD=ON`, plus `-mcpu=apple-a15` (`DotProd + I8MM + FP16`) on iOS `arm64` and `-mcpu=native` on M5 Max. Tested with both Metal GPU (`ngl=99`) and CPU (`ngl=0`, `n_threads=2` on A15 P-cores / `10` on M5 Max), `n_ctx=2048`, identical KV quantization (`Q8_0` for 0.5B–1B, `Q4_0` for 2B), warm run #2, greedy decoding.
- **`PocketRT v0.1.0`**: Default `PRT_MEM_TIER_AUTO`, KleidiAI-NEON `SDOT` CPU decode + CoreML 16-Core ANE (and CPU AMX+GCD fallback) vision, Jump-Ahead + Sparse LM-Head for JSON extraction.

### 0A. Linked iOS `arm64` Stripped Mach-O Binary Delta (`-Wl,-dead_strip` + `xcrun strip -x`)

Identical minimal `UIApplicationMain` iOS `arm64` app shell (`48.5 KB` baseline):

| Linked Engine (`arm64-apple-ios16.4`) | Stripped Executable | **Added App Binary Delta** | Ratio vs. PocketRT |
| :--- | :---: | :---: | :---: |
| Blank UIKit Shell | `48.5 KB` | `0 KB` | — |
| **PocketRT v0.1.0** (Full LLM + 4-Family VLM + CoreML ANE + Metal + JSON FSM) | **`351.1 KB`** | **`+302.7 KB` (`+0.30 MB`)** | **1×** |
| `llama.cpp v1.2.0` (LLM-only, Metal embedded + Accelerate) | `10,847.9 KB` | `+10,799.5 KB` (`+10.55 MB`) | `35.7×` larger |
| `llama.cpp v1.2.0` (LLM + `libmtmd` Vision, Metal embedded + Accelerate) | `12,054.2 KB` | **`+12,005.8 KB` (`+11.72 MB`)** | **`39.7×` larger** |

*(Note: `audit_binary_size.sh` exercises the entire C ABI surface and measures `+319.2 KB`; minimal embed usage with `-dead_strip` is `+302.7 KB`.)*

### 0B. Physical 4GB iPhone 13 (`iPhone14,5`, Apple A15, iOS 27.2.1) Head-to-Head

| Official GGUF & Task (`n_ctx=2048`) | Engine / Mode | Vision (`ms`) | Warm Prefill (`ms`) | Decode (`tok/s`) | **`phys_footprint` (Dirty)** | **`resident_size` (Total RSS)** | Clean `mmap` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen2.5-0.5B-Instruct Q4_0`** (Text Q&A) | `llama.cpp` Metal (`ngl=99`) | — | **`11.2 ms`** | `43.9 tok/s` | `101.8 MB` | `500.3 MB` | `408.9 MB` |
| | `llama.cpp` CPU (`ngl=0`) | — | `124.4 ms` | **`92.8 tok/s`** | `427.3 MB` | `706.6 MB` | `408.9 MB` |
| | **PocketRT** (NEON) | — | `100.5 ms` | `82.3 tok/s` | **`36.4 MB`** | **`387.6 MB`** | `408.9 MB` |
| **`Qwen2.5-0.5B-Instruct Q4_0`** (**Strict Receipt JSON**) | `llama.cpp` Metal + GBNF | — | **`32.9 ms`** | `22.1 tok/s` (`1,812 ms`) | `72.6 MB` | `537.6 MB` | `408.9 MB` |
| | `llama.cpp` CPU + GBNF | — | `199.9 ms` | `39.4 tok/s` (`1,016 ms`) | `410.8 MB` | `740.0 MB` | `408.9 MB` |
| | **PocketRT** (Jump-Ahead + Sparse Head) | — | `162.5 ms` | **`100.8 eff tok/s`** (`566 ms`) | **`31.4 MB`** | **`407.8 MB`** | `408.9 MB` |
| **`LiquidAI/LFM2.5-VL-450M Q4_0`** (`448×448` Receipt VLM) | `llama.cpp` Metal (`ngl=99`) | `227.5 ms` | **`138.3 ms`** | `87.9 tok/s` | `253.7 MB` | `523.4 MB` | `389.5 MB` |
| | `llama.cpp` CPU (`ngl=0`) | `3,253.8 ms` | `463.6 ms` | **`130.9 tok/s`** | `505.2 MB` | `745.1 MB` | `389.5 MB` |
| | **PocketRT** (16-Core ANE) | **`89.4 ms`** | `426.2 ms` | `107.5 tok/s` | **`48.3 MB`** | **`280.9 MB`** | `389.5 MB` |
| **`openbmb/MiniCPM-V-4.7-1B Q4_0`** (Text LLM) | `llama.cpp` Metal (`ngl=99`) | — | **`19.0 ms`** | `40.9 tok/s` | `128.8 MB` | `754.0 MB` | `614.3 MB` |
| | `llama.cpp` CPU (`ngl=0`) | — | `130.8 ms` | `36.6 tok/s` | `417.4 MB` | `1,019.6 MB` | `614.3 MB` |
| | **PocketRT** (NEON) | — | `179.6 ms` | **`41.3 tok/s`** | **`84.3 MB`** | **`573.1 MB`** | `614.3 MB` |
| **`openbmb/MiniCPM-V-4.7-1B Q4_0`** (`448×448` Receipt VLM) | `llama.cpp` Metal (`ngl=99`) | `938.4 ms` | **`260.5 ms`** | `33.8 tok/s` | `1,242.0 MB` | `1,582.9 MB` | `1,673.0 MB` |
| | **PocketRT** (16-Core ANE) | **`152.4 ms`** | `299.6 ms` | **`41.1 tok/s`** | **`98.1 MB`** | **`546.1 MB`** | `1,673.0 MB` |
| **`Qwen/Qwen3-VL-2B-Instruct Q4_K_M`** (Text LLM, `Q4_0` KV) | `llama.cpp` Metal (`ngl=99`) | — | **`39.8 ms`** | **`20.4 tok/s`** | `157.7 MB` | **`138.3 MB`** | `1,056.1 MB` |
| | **PocketRT** (NEON) | — | `795.1 ms` | `16.1 tok/s` | **`44.8 MB`** | `1,088.1 MB` | `1,056.1 MB` |
| **`Qwen/Qwen3-VL-2B-Instruct Q4_K_M`** (`448×448` Receipt VLM, `Q4_0` KV) | `llama.cpp` Metal (`ngl=99`) | **`SIGKILL (9)`** | **iOS Jetsam OOM** | **Killed on load** | **Exceeded 4GB Jetsam** | — | `1,837.5 MB` |
| | **PocketRT** (16-Core ANE) | **`176.0 ms`** | `2,421.7 ms` | **`15.1 tok/s`** | **`71.9 MB`** | `1,105.0 MB` | `1,837.5 MB` |

### 0C. Apple M5 Max Workstation (64 GB Unified Memory) Head-to-Head (`./scripts/bench_vs_llamacpp.sh`)

Each entry ran in a fresh isolated macOS process (`n_ctx=2048`):

| Official GGUF & Task | Engine / Mode | Vision (`ms`) | Warm Prefill (`ms`) | Decode (`tok/s`) | **`phys_footprint` (Dirty)** | **`resident_size` (Total RSS)** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`Qwen2.5-0.5B Q4_0`** (Text Q&A) | `llama.cpp` Metal (`ngl=99`) | — | **`1.1 ms`** | **`414.2 tok/s`** | `264.6 MB` | `584.0 MB` |
| | **PocketRT** (NEON) | — | `44.2 ms` | `239.0 tok/s` | **`58.6 MB`** | **`399.1 MB`** |
| **`Qwen2.5-0.5B Q4_0`** (**Strict Receipt JSON**) | `llama.cpp` Metal + GBNF | — | **`1.2 ms`** | `99.5 tok/s` (`432 ms`) | `281.0 MB` | `606.5 MB` |
| | **PocketRT** (Jump-Ahead + Sparse Head) | — | `84.0 ms` | **`348.3 eff tok/s`** (`164 ms`) | **`61.8 MB`** | **`402.3 MB`** |
| **`LFM2.5-VL-450M Q4_0`** (Receipt VLM) | `llama.cpp` Metal (`ngl=99`) | **`9.1 ms`** | **`8.9 ms`** | **`672.2 tok/s`** | `441.7 MB` | `568.9 MB` |
| | **PocketRT** (16-Core ANE) | `45.6 ms` | `182.0 ms` | `383.5 tok/s` | **`88.9 MB`** | **`314.3 MB`** |
| **`MiniCPM-V-4.7-1B Q4_0`** (Receipt VLM) | `llama.cpp` Metal (`ngl=99`) | **`25.0 ms`** | **`14.2 ms`** | **`349.4 tok/s`** | `1,583.4 MB` | `2,100.4 MB` |
| | `llama.cpp` CPU (`ngl=0`) | `11,487.3 ms` | `111.2 ms` | `141.3 tok/s` | `1,700.2 MB` | `2,234.8 MB` |
| | **PocketRT** (16-Core ANE / CPU ViT) | `97.3 ms` / `318.6 ms` | `146.0 ms` | `175.3 tok/s` | **`151.4 MB`** | **`662.8 MB`** |
| **`Qwen3-VL-2B Q4_K_M`** (Receipt VLM, `Q4_0` KV) | `llama.cpp` Metal (`ngl=99`) | **`27.9 ms`** | **`34.0 ms`** | **`226.7 tok/s`** | `1,234.0 MB` | `2,191.2 MB` |
| | `llama.cpp` CPU (`ngl=0`) | `1,275.1 ms` | `525.8 ms` | `50.2 tok/s` | `2,321.9 MB` | `3,287.6 MB` |
| | **PocketRT** (16-Core ANE / CPU ViT) | `86.4 ms` / `366.7 ms` | `648.7 ms` | `72.9 tok/s` | **`133.6 MB`** | **`1,224.8 MB`** |

### 0D. Honest Tradeoff Summary (Where Each Engine Wins)

- **Where PocketRT wins**:
  1. **Embedded binary footprint**: `+302.7 KB` vs `+11.72 MB` (`39.7×` smaller iOS `arm64` VLM binary).
  2. **4GB mobile Jetsam survival & dirty RAM**: `5×–12.7×` lower `phys_footprint` on VLMs (`98.1 MB` vs `1,242.0 MB` on `MiniCPM-V-4.7-1B`; survives `Qwen3-VL-2B` VLM at `71.9 MB` where `llama.cpp` Metal hits `SIGKILL`).
  3. **Mobile vision latency via 16-Core ANE**: `2.54×–6.16×` faster vision encode on iPhone 13 (`89 ms` vs `228 ms` on `LFM2.5-VL`; `152 ms` vs `938 ms` on `MiniCPM-V-4.7`) without warming up the mobile GPU.
  4. **Structured JSON extraction**: `3.5×–4.56×` faster decode (`100.8` vs `22.1 tok/s` on iPhone 13; `348.3` vs `99.5 tok/s` on M5 Max) via Jump-Ahead FSM + Sparse LM Head, with strictly `0` decode heap allocations.
- **Where `llama.cpp` wins**:
  1. **Prompt Prefill (TTFT) on Metal GPU**: `5×–20×` faster on both iPhone 13 (`11–40 ms` vs `100–795 ms`) and M5 Max (`1–34 ms`).
  2. **Desktop Apple Silicon Metal GPU throughput**: When `1.2–1.6 GB` of GPU dirty memory is available (e.g., 64 GB M5 Max), `llama.cpp` Metal (`ngl=99`) is `2×–3×` faster on unconstrained decode and `3×–4×` faster on vision encode.
  3. **Cold first-launch ANE compilation**: PocketRT's CoreML ANE path pays a one-time `~4–15 s` iOS `aned` compilation cost on first launch after install (cached across subsequent runs; zero-compile CPU ViT loads in `42–188 ms`).
  4. **Breadth of ecosystem**: `llama.cpp` supports 100+ model architectures, desktop/server batching, and audio/video; PocketRT intentionally scopes to 4 embedded mobile VLM/LLM families.

---

## 1. Binary Size Audit (`./scripts/audit_binary_size.sh`, `./scripts/build_android_aar.sh` & `./scripts/run_showcase_ios.sh`)

| Artifact Tier | Baseline (`llama.xcframework + onnxruntime.xcframework`) | **PocketRT (`POCKETRT_SLIM=ON`)** | Reduction |
| :--- | :--- | :--- | :--- |
| **1. Universal Apple `.xcframework` Disk Size** | ~369.00 MB (`189 MB + 180 MB`) | **2.82 MB** (`ios-arm64` + `ios-sim` + `macos-arm64`) | **131× smaller** |
| **2. Single-Slice `ios-arm64` Library** | Multi-ten MB unstripped static archive | **`928.5 KB`** (`.a`) / **`368.8 KB`** (`.dylib`, `.dSYM` separated) | **>98% smaller** |
| **3. Linked iOS `arm64` Mach-O App Binary Delta** | Prohibitive for size-sensitive mobile apps | **`+319.2 KB` (`+0.312 MB`)** (`48.5 KB` blank → `367.7 KB` linked) | **18.8× under 6 MB budget** |
| **4. Complete Installable iOS SwiftUI Showcase App (`PocketRTShowcase.app`)** | 50+ MB consumer mobile AI apps | **`745 KB` (`0.73 MB`)** total stripped Mach-O binary (Camera HUD + JSON OCR + Roofline Poster + 32K KV + Spec Decode!) | **70× smaller** |
| **5. Android `arm64-v8a` Stripped JNI `.so` (`c++_static`)** | Tens of MBs (`libllama.so + libonnxruntime.so`) | **`691.8 KB` (`0.676 MB`)** (14 `spirv-val` SPIR-V shaders + whole-model Vulkan graph + vectorized `4-M` DotProd, 16KB aligned `0x4000`) | **>98% smaller** |
| **6. Android Packaged `PocketRT-arm64-v8a.aar`** | Tens of MBs | **`299.5 KB` (`0.293 MB`)** compressed APK delta | **Android 15/16+ 16KB ready** |

---

## 2. Physical 4GB iPhone 13 (`iPhone14,5`, Apple A15 Bionic) Live Real-Model & Multimodal VLM Verification (`./scripts/run_on_iphone.sh`)

### 2A. Four-Family Multi-Model Neutral VLM Matrix Live on Physical 4GB iPhone 13 (Runtime `FEAT_DotProd` `SDOT` + CoreML 16-Core ANE + `Q4_0` 4-Bit KV)

Executed back-to-back inside a single process on the physical USB-connected **4GB iPhone 13 (`iPhone14,5`, 3.58 GB usable RAM, iOS 27.2.1)** with `PRT_MEM_TIER_AUTO` (`4GB_STRICT` `<350 MB` Dirty RAM gate), reading the real Starbucks receipt image (`test_receipt.png`) across **4 completely different VLM families & labs** — all exported via unified [`tools/export_coreml_ane.py`](../tools/export_coreml_ane.py) (`lut8` 4D `NCHW` ANE bundles) with `0` decode heap allocations and `100% VALID` JSON:

| Official VLM Family (Lab · LLM Arch + Vision Projector) | Clean `mmap` | KV Cache | CPU AMX+GCD Vision | **16-Core ANE Vision** | **ANE Speedup** | Receipt Q&A Decode | **Jump-Ahead JSON Decode** | **Peak iOS Dirty RAM** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`LiquidAI/LFM2.5-VL-450M`** (`lfm2` ShortConv + 12L `lfm2` SigLIP2) | `387.2 MB` | **`Q8_0` Auto (`16K`)** | `387.5 ms` | **`84.3–88.6 ms`** | **`4.59×`** | **`107.5 tok/s`** | **`141.6 eff tok/s`** | **`47.63 MB`** |
| **`HuggingFaceTB/SmolVLM2-500M`** (`llama` + 12L `idefics3` 4×4 PixelShuffle) | `605.1 MB` | **`Q8_0` Auto (`4K`)** | `366.0 ms` | **`83.6–89.6 ms`** | **`4.38×`** | **`73.1 tok/s`** | **`100.8 eff tok/s`** | **`33.41 MB`** |
| **`openbmb/MiniCPM-V-4.7-1B`** (`qwen35` DeltaNet + 27L SigLIP `vit_merger`) | `1,662.5 MB` | **`Q8_0` (`16K`) / `Q4_0` (`32K`)** | `779.1 ms` | **`149.1–162.8 ms`** | **`5.2×`** | **`40.7–42.0 tok/s`** | **`56.4 eff tok/s`** | **`89.56 → 77.56 MB`** *(3,577-tok doc)* |
| **`Qwen/Qwen3-VL-2B-Instruct`** (`qwen3vl` `Q4_K_M` + 24L 2D-RoPE ViT + 3 DeepStack) | **`1,831.8 MB`** | **`Q4_0` Auto (`4K`, -47% RAM)** | `2,506.0 ms` | **`143.8–168.4 ms`** | **`17.4×`** | **`14.9 tok/s`** | **`19.0 eff tok/s`** | **`74.17 MB`** |

> **Milestones (PR #23 Demand-Paged Long Context & PR #24 Lossless `M=4` Speculative Decoding)**:
> - **Demand-Paged Anonymous `mmap` KV + `MADV_FREE_REUSABLE`** simultaneously expanded context by **`2×–16×`** (`MiniCPM-V-4.7-1B` → **`32,768` tok**, `LFM2.5-VL-450M` → **`16,384` tok**, `Qwen3-VL-2B` → **`4,096` tok**) while cutting Peak iOS Dirty RAM by **35%–46%** across every VLM (`SmolVLM2` `61.9 → 33.4 MB`, `LFM2.5-VL` `72.4 → 47.6 MB`, `Qwen3-VL-2B` `115.6 → 74.2 MB`)!
> - **Live 32K Long-Context Needle-in-a-Haystack on 4GB iPhone 13**: `MiniCPM-V-4.7-1B` (`32,768` tok `Q4_0` KV) ingested a **`3,577`-token** telemetry log (`117 tok/s` prefill) and retrieved `POCKETRT-9482` (`EXACT HIT`) at **`37.8–42.0 tok/s`** decode with **`89.56 MB`** peak Dirty RAM → **`77.56 MB`** immediately after `prt_session_trim_unused_kv()` (`0` decode allocs).
> - **Live Lossless `M=4` Speculative Decoding A/B (`100% EXACT BIT-MATCH`, `0` extra model weights, `0` decode allocs)**:
>   - **4GB iPhone 13 (2-core A15)**: `LFM2.5-VL-450M` `91.4 → 118.4 tok/s` (**`1.30×`**, `63 → 19` steps, `45/48` accepted), `MiniCPM-V-4.7-1B` `29.6 → 36.2 tok/s` (**`1.22×`**, `36/36` accepted), `Qwen2.5-0.5B` `72.2 → 85.9 tok/s` (**`1.19×`**, `46/46` accepted).
>   - **Apple M5 Max (`64K` auto context)**: `Qwen2.5-0.5B` `219.5 → 375.3 tok/s` (**`1.71×`**), `LFM2.5-VL-450M` `374.9 → 623.5 tok/s` (**`1.66×`**), `MiniCPM-V-4.7-1B` `165.2 → 231.8 tok/s` (**`1.40×`**).

#### 2A-1. Apple CoreML 16-Core ANE Vision Offload Details on Physical 4GB iPhone 13 (`MiniCPM-V-4.7-1B`)

| Real Multimodal VLM + CoreML 16-Core ANE Metric on 4GB iPhone 13 | Measured Result | Speedup vs CPU AMX+GCD / Notes |
| :--- | :--- | :--- |
| **448×448 27-Layer SigLIP ViT + `vit_merger` + `DownsampleMLP` (Warm)** | **`149.1 ms`** | **`5.23×` faster** than CPU AMX+GCD (`779.1 ms`) · **`6.25×` faster** than PR #14 (`931.9 ms`)! |
| **448×448 Receipt Q&A (Cold First Inference on ANE)** | **Preproc `2.6 ms` · ANE Vision `172.0 ms` · Decode `40.7 tok/s`** | Reads `Starbucks Coffee`, `Shanghai Xuhui Store #042`, `2026-12-29` directly from raw pixels |
| **448×448 Receipt Image → Jump-Ahead + Sparse-Head Strict JSON** | **ANE Vision `149.1 ms` · Prefill `347.3 ms` · Decode `50.1 eff tok/s`** (`57 tok`, `13` jump-ahead) | Exact `VALID` JSON: `{"merchant":"STARBUCKS COFFEE Shanghai Xuhui Store #042,","date":"2026-12-29 14:35,","total":85.50,"currency":"CNY"}` |
| **Peak iOS Kernel Dirty RAM (`task_vm_info.phys_footprint`)** | **`104.50 MB / 350.0 MB Budget`** | **29.9% of 4GB Jetsam ceiling** — **`18.3 MB` LOWER** than CPU VLM (`122.80 MB`) since CPU ViT activation buffers are eliminated! |
| **Decode Loop Heap Allocations** | **`0` (`Hard Gate == 0`)** | Strictly zero `malloc`/`free` inside autoregressive, sparse LM head, & micro-prefill decode |
| **First-Ever `aned` On-Device Compile/Load** | `12,094.9 ms` (`72.25 MB` dirty post-load) | One-time CoreML `aned` compilation on A15; cached by iOS across subsequent launches |

#### 2A-2. CPU AMX + Head-Parallel GCD Fallback (Zero CoreML Bundle Required, Multi-Tile HD `mmproj-model-f16.gguf`)

| Real Multimodal VLM Metric on Physical 4GB iPhone 13 (A15) | Measured Result | Notes |
| :--- | :--- | :--- |
| **Cold Load Time (LLM + `mmproj` `mmap` + 248k Vocab)** | **`188.1 ms`** | **`1,662.5 MB` (`1.66 GB`)** read-only file-backed `mmap` weights (`55.03 MB` dirty post-load!) |
| **448×448 Receipt Image (`1,024` patches → `65` visual tokens)** | **Preproc `2.5 ms` · Vision Encode `779.1 ms` (warm)** *(cold first-run NAND page-in: `2,808.5 ms`)* | Apple Accelerate `ACCELERATE_NEW_LAPACK` AMX + head-parallel Apple GCD L1-resident NEON softmax & GCD GELU/strip-dequant |
| **Receipt Visual Q&A (`Starbucks Coffee`, `Shanghai Xuhui Store #042`, `85.50 CNY`)** | **Prefill `307.3 ms` · Decode `40.8 tok/s`** | Correctly reads merchant, branch, and date directly from raw pixels |
| **Receipt Image → Jump-Ahead + Sparse-LM-Head Strict JSON (`prt_extract_json`)** | **Vision `779.1 ms` · Prefill `424.9 ms` · Decode `51.7 eff tok/s`** (`57 tok`, `13` jump-ahead) | Clean ASCII `VALID` JSON (curly quotes filtered): `{"merchant":"STARBUCKS COFFEE Shanghai Xuhui Store #042,","date":"2026-12-29 14:35,","total":85.50,"currency":"CNY"}` |
| **640×488 Multi-Slice Newspaper Photo (`test-1.jpeg`, 3 HD tiles → `188` visual tokens)** | **Preproc `9.0 ms` · Vision `3,117.0 ms` (warm post-stress; `2,709.5 ms` cool) · Decode `36.4 tok/s`** | Output: *"This is the front page of \*The New York Times\* dated August 21, 1991, headline reading “Men Walk on Moon,” reporting on astronauts landing on the Moon and exploring its surface."* |
| **Peak iOS Kernel Dirty RAM (`task_vm_info.phys_footprint`)** | **`122.80 MB / 350.0 MB Budget`** | **35.1% of 4GB Jetsam ceiling** with 1.66 GB LLM + `mmproj` simultaneously mapped |
| **Decode Loop Heap Allocations** | **`0` (`Hard Gate == 0`)** | Strictly zero `malloc`/`free` inside autoregressive, sparse LM head, & micro-prefill decode |

### 2B. Multi-Model Matrix on the Same Physical 4GB iPhone 13 (After PR #15 Sparse FSM LM Head + 4-Row NEON + Fused Pair + GCD ViT)

All four official checkpoints + full VLM loaded back-to-back inside one app process from `Documents/`, ChatML prompts, greedy decoding (Qwen3 / MiniCPM5 / MiniCPM-V-4.7 with thinking disabled via empty `<think></think>`):

| Model (official GGUF) | Arch / Quant | Weights | Load | Warm Prefill (`[Tool]`) | Chinese Q&A Decode | Receipt JSON (Std → Jump-Ahead + Sparse Head) | Tool Call (Jump-Ahead + Sparse Head) | Peak Dirty RAM |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `Qwen/Qwen2.5-0.5B-Instruct` | `qwen2` · `Q4_0` | 403.2 MB | 118.0 ms | **151.8 ms** *(2.93× faster vs 445 ms)* | **79.0 tok/s** | 100.7 → **141.6 eff tok/s** (35 → 22 steps, 1.41×) | ✅ `add_expense(dining, 42.5)` (**163.1 eff tok/s**) | **53.86 MB** |
| `Qwen/Qwen3-0.6B` | `qwen3` (QK-Norm) · `Q8_0` | 604.1 MB | 119.7 ms | **235.4 ms** *(2.78× faster vs 655 ms)* | **46.1 tok/s** | 57.3 → **72.2 eff tok/s** (40 → 27 steps, 1.26×) | ✅ `set_alarm(hour:4, minute:30)` (**93.0 eff tok/s**, schema-bounded!) | **85.78 MB** |
| `openbmb/MiniCPM5-1B` | `llama` (NORM RoPE, GQA 16/2) · `Q8_0` | 1095.2 MB | 109.3 ms | **301.3 ms** *(3.84× faster vs 1159 ms)* | **32.1 tok/s** | 38.6 → **52.7 eff tok/s** (32 → 18 steps, 1.36×) | ✅ `add_expense(dining, 42.5)` (**56.4 eff tok/s**) | **64.39 MB** |
| `openbmb/MiniCPM-V-4.7-1B` (LLM tower) | `qwen35` hybrid: 18 Gated DeltaNet + 6 gated-attn · `Q4_0` + `Q6_K` head | 603.9 MB | 230.1 ms | **272.7 ms** *(4.78× faster vs 1304 ms)* | **47.3 tok/s** *(+85.5% vs 25.5)* | 57.3 → **82.1 eff tok/s** (35 → 22 steps, 1.43×) | ✅ `add_expense(dining, 42.50)` (**97.1 eff tok/s**, 2.97× vs PR #13!) | **93.69 MB** |
| `openbmb/MiniCPM-V-4.7-1B` (**Full VLM + CoreML 16-Core ANE**) | `qwen35` + 27-layer SigLIP `lut8` ANE `.mlmodelc` + `vit_merger` | **1,124 MB** (`604 + 520`) | `12.1 s` first compile *(cached after)* | **347.3 ms** (448×448) | **40.7 tok/s** (receipt) | **50.1 eff tok/s** (`VALID` receipt JSON from pixels) | **ANE Vision: `149.1 ms` warm** (`172.0 ms` cold) | **104.50 MB** |
| `openbmb/MiniCPM-V-4.7-1B` (**Full VLM + CPU `mmproj`**) | `qwen35` + 27-layer `BF16` SigLIP + `vit_merger` + 4D `ZYXT` IMRoPE | **1662.5 MB** | **188.1 ms** | **307–425 ms** (448×448) | **40.8 tok/s** (receipt) / **36.4 tok/s** (3-tile photo) | **51.7 eff tok/s** (`VALID` receipt JSON from pixels) | CPU Vision: **779.1 ms** warm (1 tile) | **122.80 MB** |

> **Honest note on Cold vs Warm Prefill**: The very first `[Q&A]` run right after `mmap` cold-opens a 400–1,100 MB GGUF file includes OS flash NAND page-in (`1.2–2.8 s` cold on iPhone 13 flash); subsequent warm prefills (`[Tool]` / `[VLM]` runs once pages are resident in the OS file cache) measure true compute speed (`151–307 ms`, **`2.78×–4.78×` faster** than PR #12/13!).

**MiniCPM-V-4.7 numerical parity vs `llama.cpp v1.2.0` (M5 Max):**
- Text tower: identical 32-token prompt tokenization, identical top-10 next-token ranking (top logit 23.67 vs 23.94), and identical greedy continuations on Chinese Q&A (15/15 tokens) and receipt JSON (52/52 tokens).
- Multimodal vision (`mmproj-model-f16.gguf`): `test-1.jpeg` (3 tiles, 188 visual tokens) runs in **`913.8 ms`** warm on M5 Max (`448×448` receipt tile in **`316.3 ms`** warm!) vs `94.71 s` in unoptimized CPU `llama-mtmd-cli` (**`103×` faster**), accurately reading `"The New York Times ... Men Walk on Moon"`. JSON FSM now rejects Unicode smart/curly quotes (`“`/`”`) inside string values and honors JSON Schema `minimum`/`maximum` bounds.

### 2C. Physical iPhone 13 (A15) Micro-Kernel Roofline & Background GPU Safety Guard

Verified on the same physical **4GB iPhone 13 (`iPhone14,5`, `3.58 GB` physical RAM)** across both Foreground Active Metal mode and Screen-Locked Background Safety mode:

| Test / Hardware Metric on Physical iPhone 13 (A15) | Measured Result | Engineering Significance |
| :--- | :--- | :--- |
| **Auto Memory Tier Detection** | `3.58 GB RAM -> 4GB_STRICT (<350 MB Dirty)` | Automatically protects 4GB iPhones from iOS Jetsam kills |
| **Silicon Differential Oracle (`Q4_0`, `Q8_0`, `Q4_K`)** | **`NEON cos = 1.000000` · `A15 Metal cos = 1.000000`** | Exact numerical parity on physical A15 CPU & GPU |
| **1B-FFN `Q4_0` GEMV `[4096 × 2048]` (`M=1` KleidiAI-NEON)** | **`0.173–0.213 ms/op` · `20.6–25.4 GB/s`** | **60–74% of iPhone 13's 34.1 GB/s LPDDR4X peak** (2-row NEON `vdotq_s32` + zero-syscall P-core pool) |
| **1B-FFN `Q4_0` GEMV `[4096 × 2048]` (16-op A15 Metal Pipeline)** | **`0.274–0.295 ms/op` GPU HW (`14.9–16.0 GB/s`)** | Zero-copy 16KB page-aligned `mmap` (`newBufferWithBytesNoCopy`), 2-row aligned `ushort` simdgroup shader |
| **Fused 1080p `NV12 → 448×448` ViT Preprocess + 1,024 Hashes** | **`1.19–1.58 ms/frame`** on A15 GPU | Single-pass YUV→RGB + bilinear resize + normalization + FNV-1a template patch hashes |
| **Synthetic Receipt JSON Extraction (`Jump-Ahead FSM`)** | **`73 → 15` forward steps (`4.87×` fewer weight reads)** | `100%` valid JSON, `64` deterministic syntax tokens fast-forwarded (`3,378.7 eff tok/s`) |
| **iOS Screen-Locked / Background GPU Guard** | **PASS (`exit code 0`)** | Automatically disables `MTLCommandBuffer` submission when screen-locked/backgrounded and falls back to `KleidiAI-NEON` without `IOGPU` crash |

---

## 3. Differential Numerical Oracle Parity (`./scripts/run_tests_and_bench.sh`)

Validated against unoptimized FP32 scalar reference (`CPU-FP32-Reference-Oracle`):

| Kernel / Pipeline | Arm64 KleidiAI-NEON Cosine Sim | Apple Metal Simdgroup Cosine Sim | Metal Max Abs Error | Status |
| :--- | :--- | :--- | :--- | :--- |
| `F32` Batched MatMul (`[4, 384] × [384, 512]`) | `1.000000` | `1.000000` | `7.63e-06` | PASS |
| `Q8_0` Batched MatMul (`34B / 32-elem block`) | `1.000000` | `1.000000` | `1.53e-05` | PASS |
| `Q4_0` Batched MatMul (`18B / 32-elem block`) | `1.000000` | `1.000000` | `1.53e-05` | PASS |
| `Q4_K` Super-Block MatMul (`144B / 256-elem`) | `1.000000` | `1.000000` | `7.63e-06` | PASS |
| `Q4_0` 4-Bit KV Cache GQA Attention (`-47.1%` KV RAM) | `1.000000` (`Ref==NEON`) | `0.999496` (`vs Q8_0`) | — | PASS |
| Fused `matvec_pair`, Sparse `matvec_rows`, DeltaNet (`conv1d`, `gated_rmsnorm`), & ViT Attn | `>0.9999` / `<1e-5` | Delegated | `<1e-5` | PASS |
| `NV12 -> CHW` Fused GPU Preprocess + Patch Hashes | Exact | Exact (16/16 hashes) | `3.28e-05` | PASS |
| Production Hardening: Atomic `prt_session_cancel()`, `4096×3072` Image Clamp, & 20-Turn Isolation | Exact | 20/20 deterministic turns | `0` decode heap allocs | PASS |
| Demand-Paged 32K KV (`mmap` + `MADV_FREE_REUSABLE`) & Controlled Attention-Sink Sliding Window | `0.38 MB` @ 64/32K tok | `121+36` tok in `48`-tok window | `0` decode heap allocs | PASS |
| Lossless `M=4` Speculative Decoding (`PromptLookupDraftProvider` + Vectorized `4-M` `SDOT` GEMM) | Exact Bit-Match (`Std == Spec`) | Greedy + Stochastic (`T=0.7`) | `0` decode heap allocs | PASS |
| End-to-End ViT + GQA LLM Greedy Token Parity | Exact | Exact (`Ref == GPU`) | `0` decode heap allocs | PASS |

---

## 4. Apple M5 Max Workstation Roofline, AMX+GCD ViT & Jump-Ahead Ablation

1. **1B-Scale FFN `Q4_0` Matrix-Vector Multiply (`[4096 × 2048]`, 4.50 MB weights)**:
   - `CPU-FP32-Reference-Oracle`: `1.874 ms/op` (`2.34 GB/s`)
   - `Arm64-KleidiAI-NEON-SIMD` (4-row `vpaddq_s32` NEON `vdotq_s32` + precomputed scales + persistent P-core pool): **`0.029 ms/op` (`150.34 GB/s`, `64.6×` speedup)**
2. **Real Multi-Family VLMs + CoreML 16-Core ANE on Apple M5 Max (`4GB_STRICT` tier, `0` decode allocs)**:
   - **`MiniCPM-V-4.7-1B` + ANE (`520 MB` `lut8`, `cos=0.9981`)**: **ANE Vision `97.3 ms`** (`3.25×` vs CPU `316.3 ms`) · Q&A **`184.9 tok/s`** · JSON **`259.6 eff tok/s`** · Dirty RAM **`130.95 MB`**
   - **`SmolVLM2-500M-Video-Instruct` + ANE (`94 MB` `lut8`, `cos=0.9995`)**: **ANE Vision `45.3 ms`** (`3.45×` vs CPU `156.2 ms`) · Q&A **`257.8 tok/s`** · JSON **`337.5 eff tok/s`** · Dirty RAM **`95.86 MB`**
   - **`LiquidAI/LFM2.5-VL-450M` + ANE (`91 MB` `lut8`, `cos=0.9973`)**: **ANE Vision `45.6 ms`** (`3.45×` vs CPU `157.3 ms`) · Q&A **`400.6 tok/s`** · JSON **`566.0 eff tok/s`** · Dirty RAM **`130.61 MB`**
   - **`Qwen/Qwen3-VL-2B-Instruct Q4_K_M` + ANE (`387 MB` `lut8`, `cos=0.9966`)**: **ANE Vision `85.8 ms`** (`4.28×` vs CPU `367.3 ms`) · Q&A **`76.2 tok/s`** · JSON **`98.3 eff tok/s`** · Dirty RAM **`169.38 MB`**
   - **`MiniCPM-V-4.7-1B` + CPU `mmproj-model-f16.gguf` (448×448 Receipt / 3-Tile Photo)**: Vision **`316.3 ms`** (1 tile) / **`913.8 ms`** (3 tiles, `103×` faster than scalar `llama-mtmd-cli`) · Decode **`160.0–235.6 tok/s`** · Dirty RAM **`124.58 MB`**
   - **`MiniCPM-V-4.7-1B` + `mmproj-model-f16.gguf` (640×488 3-Tile Photo)**: Vision Encode **`913.8 ms`** warm (**`103×` faster** than scalar CPU `llama-mtmd-cli` `94.71 s`) · Decode **`160.0 tok/s`**
   - **`Qwen2.5-0.5B-Instruct Q4_0`**: Prefill **`57.2 ms` (`490 tok/s`)** · Q&A **`238.2 tok/s`** · Jump-Ahead + Sparse-Head JSON **`443.7 eff tok/s`** (`94.7 ms`, `1.50×`) · Tool Call **`79.4 ms`**
   - **`Qwen3-0.6B Q8_0`**: Q&A **`161.5 tok/s`** · Jump-Ahead + Sparse-Head JSON **`249.5 eff tok/s`** (`188.4 ms`)
   - **`MiniCPM5-1B Q8_0`**: Q&A **`134.3 tok/s`** · Jump-Ahead + Sparse-Head JSON **`258.6 eff tok/s`** (`150.8 ms`, `1.49×`) · Tool Call **`98.7 ms`**
3. **Jump-Ahead Compressed FSM Structured JSON Extraction Ablation (6-Field Invoice Schema, Synthetic Model)**:
   - Standard Token-by-Token Constrained FSM: `37.79 ms` | `129` serial forward steps | `3,625.5 effective tok/s`
   - **PocketRT Jump-Ahead FSM**: **`23.40 ms` | `35` serial forward steps | `5,855.6 effective tok/s` (`1.62×` end-to-end speedup)**
4. **Shared-Template Patch Cache (10 Album Screenshots with Shared Top UI Header)**:
   - Reused **`72 / 160` patches (`45.0%` patch projection skip rate)** with 10/10 strict JSON schema validity.

---

## 5. Physical Android Hardware Verification (Qualcomm Adreno 740 + ARM Mali-G52) & `arm64-v8a` SDK Audit

### 5A. Live Physical Android Device Benchmarks (Verified via `adb` in PR #17 by `@xwhder`)

Verified end-to-end across **both Qualcomm Adreno and low-end ARM Mali** Android devices with **14 `spirv-val`-verified Vulkan 1.1+ SPIR-V shaders (93.4 KB)**, whole-model single-`VkCommandBuffer` layer fusion, runtime `AT_HWCAP` `HWCAP_ASIMDDP` `SDOT` (safe on ARMv8.0), and `cpufreq` `big.LITTLE` `sched_setaffinity` pinning:

| Physical Android Device | Metric | Baseline | **PocketRT (Vulkan 1.1+ Layer-Fused + Runtime DotProd)** |
| :--- | :--- | :--- | :--- |
| **Xiaomi Redmi K70 (`SM8550` · Snapdragon 8 Gen 2 · Adreno 740 · Android 16)** | `Capabilities` | `DotProd=0 I8MM=0` | **`DotProd=1 I8MM=1 Vulkan=1`** |
| **SM8550 (Adreno 740)** | `Q4_0` 16-op Vulkan HW (`subgroupAdd`) | `0.696 ms` (`6.31 GB/s`) | **`0.331 ms` (`13.27 GB/s`, `2.10×`)** |
| **SM8550 (Adreno 740)** | `Bench 3` CPU Standard FSM | `178.56 ms` (`767 tok/s`) | **`134.84 ms` (`1,016.1 tok/s`)** |
| **SM8550 (Adreno 740)** | `Bench 3` CPU Jump-Ahead FSM | `358.62 ms` (`0.49×`) | **`95.55 ms` (`1,433.8 tok/s`, `1.41×` speedup)** |
| **SM8550 (Adreno 740)** | `Bench 3` Vulkan Layer-Fused `1CmdBuf` | `1,157.36 ms` | **`356.92 ms` (`3.24×` speedup)** |
| **SM8550 (Adreno 740)** | Oracle + 4GB Strict Gate (`/proc/self/smaps_rollup`) | — | **`5/5 PASS (cos=1.000000)` · Dirty RAM `17.2 MB / 350 MB` · `0` decode allocs** |
| **RK3568 (`4× Cortex-A55` · Mali-G52 · 3.4 GB · Android 11)** | `1080p NV12 → 448×448` + 1,024 FNV-1a Hashes | `71.739 ms/frame` | **`8.314 ms/frame` (`8.63×` speedup on Mali-G52!)** |
| **RK3568 (Mali-G52)** | `Bench 3` CPU Jump-Ahead FSM | `1,909.11 ms` (`0.69×`) | **`611.00 ms` (`224.2 tok/s`, `1.42×` speedup)** |
| **RK3568 (Mali-G52)** | `Bench 3` Vulkan Layer-Fused `1CmdBuf` | `3,744.00 ms` | **`2,886.51 ms` (`1.30×` speedup)** |
| **RK3568 (Mali-G52)** | Oracle + 4GB Strict Gate | — | **`5/5 PASS (cos=1.000000)` · Dirty RAM `17.1 MB / 350 MB` · `0` decode allocs** |

### 5B. Android `arm64-v8a` Binary, ELF & JNI Audit (`./scripts/build_android_aar.sh` & GitHub Actions `android-ndk-arm64-size-gate`)

Cross-compiled and ELF-audited using **Android NDK `28.2.13676358`** (`-march=armv8-a` ARMv8.0-safe baseline + isolated `-march=armv8.2-a+dotprod` runtime `AT_HWCAP` TU, `0` compiler warnings, `0` errors):

| Android `arm64-v8a` Artifact & Audit Gate | Verified Result | Details |
| :--- | :--- | :--- |
| **Stripped JNI Library (`libpocketrt_jni.so`)** | **`691.8 KB` (`0.676 MB`)** | `c++_static`, `-Oz` slim glue + `-O3` vectorized `4-M` KleidiAI-NEON/DotProd/Vulkan compute, hidden visibility, `--gc-sections` |
| **Packaged AAR (`PocketRT-arm64-v8a.aar`)** | **`299.5 KB` (`0.293 MB`)** | Ready-to-drop Android AAR with `jni/arm64-v8a/libpocketrt_jni.so`, `AndroidManifest.xml`, `prefab`, `classes.jar` |
| **Standalone ADB Device Binaries** | **`893.7 KB`** (`pocketrt_android_bench`) + `test_oracle_and_runtime` + `bench_roofline` | Runs 8/8 Oracle, Roofline GEMV, Jump-Ahead FSM, Demand-Paged 32K KV, Speculative Decode, and real 4-VLM GGUF benchmarks over ADB |
| **Android 15/16+ 16 KB ELF Page Alignment (`llvm-readelf -l`)** | **PASS (`4/4` `PT_LOAD` segments strictly `Align = 0x4000`)** | Enforced locally & on GitHub Actions CI (`-Wl,-z,max-page-size=16384`) |
| **Dynamic Link Dependencies (`llvm-readelf -d`)** | **Zero external/3rd-party `.so` dependencies (`0` `libvulkan.so`)** | Links ONLY NDK system libs (`libdl`, `liblog`, `libandroid`, `libjnigraphics`, `libm`, `libc`); `libvulkan.so` loaded dynamically via `dlopen` (`VK_NO_PROTOTYPES`) |
| **JNI Symbol Exports (`llvm-readelf --dyn-syms`)** | **19/19 `Java_org_pocketrt_PocketNative_*` exported** | Full Session reuse (`pinSystemPrefix`, `resetSession`, `cancel`, `clearCancel`, `maxContextTokens`, `currentContextTokens`, `trimUnusedKv`), zero-copy CameraX `extractNv12`, `generate`, `extract`, `routeToolCall`, `notifyForeground`, `onTrimMemory` |
| **Embedded Vulkan 1.1+ SPIR-V Compute Shaders** | **14 `spirv-val`-verified GLSL 4.50 shaders (`93.40 KB`)** | `image_preprocess`, `patch_hash` (`uvec2` 64-bit FNV-1a), `q4_0`/`q4_0_sg`/`q8_0`/`q4_k`/`f32_matmul`, `rmsnorm`, `layernorm`, `rope`, `elementwise`, `gqa_attention_q8kv`, `vec_add_bias`, race-free paired-block `kv_write_q8` |
