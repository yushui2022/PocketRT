<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/pocketrt-logo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/pocketrt-logo-light.svg">
  <img src="docs/assets/pocketrt-logo-light.svg" width="280" alt="PocketRT">
</picture>

### Ultra-Lightweight Heterogeneous Multimodal & Structured Inference Runtime for iOS & Android

<p>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-16a34a?style=flat-square" alt="MIT License"></a>
  <a href="docs/BENCHMARK_REPORT.md"><img src="https://img.shields.io/badge/iOS_arm64_Delta-+319.2_KB-0d9488?style=flat-square" alt="iOS Binary Delta"></a>
  <a href="docs/BENCHMARK_REPORT.md"><img src="https://img.shields.io/badge/Android_AAR-299.5_KB_(14_Vulkan_SPIR--V_%7C_16KB_Aligned)-0f766e?style=flat-square" alt="Android AAR Size"></a>
  <a href="docs/BENCHMARK_REPORT.md"><img src="https://img.shields.io/badge/iPhone_13_4--VLM_ANE-32K_Ctx_%7C_33--74MB_RAM_%7C_1.30x_Spec-0f172a?style=flat-square" alt="iPhone 13 4-Family VLM CoreML ANE + 32K Ctx + Speculative Verified"></a>
  <a href="docs/BENCHMARK_REPORT.md"><img src="https://img.shields.io/badge/Android_HW_Verified-Adreno_740_%2B_Mali--G52-1d4ed8?style=flat-square" alt="Physical Android Adreno 740 + Mali-G52 Verified"></a>
  <img src="https://img.shields.io/badge/Platforms-iOS_16%2B_%7C_Android_8%2B_%7C_macOS_%7C_Linux-475569?style=flat-square" alt="Platforms">
</p>

<p>
  <strong>English</strong> · <a href="docs/README.zh-CN.md">简体中文</a>
</p>

<p>
  <a href="#why-pocketrt">Why PocketRT</a> ·
  <a href="#three-real-world-mobile-workloads-zero-gimmicks">Workloads</a> ·
  <a href="#3-line-quickstart">3-Line SDK</a> ·
  <a href="docs/MODELS.md">Model Catalog</a> ·
  <a href="#build-verify--audit-locally">Build &amp; Device Test</a> ·
  <a href="docs/BENCHMARK_REPORT.md">Benchmarks</a> ·
  <a href="plan.md">Architecture Plan</a>
</p>

</div>

---

**PocketRT** is a neutral, MIT-licensed, zero-bloat C++20 heterogeneous runtime and 3-line native SDK (`Swift Package` + `Android AAR`) built to embed **0.5B–2B Vision-Language & Function-Calling models** (`Qwen3-VL`, `MiniCPM-V 4.7 / MiniCPM-OCR`, `LiquidAI LFM2.5-VL`, `SmolVLM2`) directly inside production mobile apps — even on **4GB RAM legacy devices like iPhone 13** and mid-range Android phones.

Instead of bundling 350+ MB of monolithic C++ subtrees and generic ONNX runtimes, PocketRT unifies vendor-native silicon primitives (**Apple Metal, Accelerate AMX & CoreML 16-Core ANE**, **runtime `AT_HWCAP` / `FEAT_DotProd` Arm KleidiAI-NEON `SDOT`**, **14 `spirv-val`-verified Khronos Vulkan 1.1+ compute shaders with whole-model single-`VkCommandBuffer` layer fusion**, and an optional **Qualcomm QNN Hexagon HTP** vision offload plugin) behind a single stable C ABI ([`core/include/pocket_rt.h`](core/include/pocket_rt.h)) adding only **`+319.2 KB`** to a linked iOS `arm64` app binary and **`299.5 KB`** (`691.8 KB` stripped `.so`, 16KB page-aligned, zero `libvulkan.so` hard dependency) as an Android `arm64-v8a` AAR.

---

## Why PocketRT?

| Metric / Capability | Typical Lab Mobile Demos (`llama + ORT`) | **PocketRT (`v0.1.0`)** |
| :--- | :--- | :--- |
| **License & Commercial Rights** | Often restricted or model-locked | **100% MIT · 4-Family Multi-Model Neutral · Modular C++20 Core** |
| **SDK Distribution Size** | ~369 MB (`189 MB llama + 180 MB ORT`) | **2.82 MB** universal 3-slice `.xcframework` (**131× smaller**) · **299.5 KB** Android `arm64-v8a` `.aar` (`691.8 KB` `.so`) · **745 KB** full iOS SwiftUI Showcase App |
| **Linked iOS `arm64` App Delta** | Tens of MBs | **`+319.2 KB` (`+0.312 MB`)** with separated `.dSYM` & vectorized `FEAT_DotProd` `4-M` `SDOT` |
| **4GB iPhone 13 Multi-VLM + 16-Core ANE + 32K Demand-Paged KV** | Single-model demos or Jetsam crash on 2B VLMs / >2K ctx | **All 4 distinct VLM families verified live on 4GB iPhone 13 with `0` decode `malloc`s: `LiquidAI/LFM2.5-VL-450M` (`16K` ctx, `84–88 ms` ANE, `107.5 / 141.6 tok/s`, `47.6 MB` RAM), `SmolVLM2-500M` (`4K` ctx, `83.6 ms` ANE, `73.1 / 100.8 tok/s`, `33.4 MB` RAM), `MiniCPM-V-4.7-1B` (`32K` ctx needle hit @ `3,577` tok, `37.8–42.0 tok/s`, `89.6 -> 77.6 MB` post-trim), and `Qwen3-VL-2B-Instruct` (`1.83 GB` mmap, `4K` auto `Q4_0` KV, `144 ms` ANE, only `74.2 MB` RAM!)** |
| **Physical Android Verified (Adreno 740 + Mali-G52)** | Locked to latest flagship Snapdragon NPU only | **Verified on Xiaomi Redmi K70 (`SM8550` / Adreno 740, `3.24×` layer-fused Vulkan Jump-Ahead, `2.10×` Q4_0 HW BW, `1,433.8 tok/s` DotProd CPU) & low-end RK3568 (`Mali-G52`, 3.4GB, `8.63×` NV12 Vulkan preprocess = `8.31 ms/frame`), `17.2 MB` Dirty RAM, `0` decode allocs** |
| **Lossless Speculative Decode & Long-Context Hardening** | Crashes on large photos/long ctx, no cancel or spec decode | **Zero-weight `M=4` Lossless Speculative Decoding (`1.19×–1.30×` exact bit-match on 2-core A15 up to `118.4 tok/s`, `1.40×–1.71×` on M5 Max up to `623.5 tok/s`, extensible `DraftProvider` for DSpark/EAGLE), incremental multi-turn KV (`continue_conversation`), demand-paged `mmap` KV + `MADV_FREE_REUSABLE`/`MADV_DONTNEED`, Attention-Sink sliding window, `Q4_0` KV, atomic `cancel()`, & `4096×3072+` image clamp** |
| **Structured JSON & Tool Calls** | Token-by-token full-vocab logit masking | **Jump-Ahead Compressed FSM + Sparse FSM-Masked LM Head (`matvec_rows`) (`1.26×–3.24×` faster, up to `6.09×` fewer weight reads, bit-exact logits)** |

---

## Three Real-World Mobile Workloads (Zero Gimmicks)

1. **Offline Album, Receipt & PDF Privacy Batch Extraction**:
   Batch-convert receipts, medical lab reports, IDs, and chat screenshots stored in the user's local photo library into **100% schema-valid typed JSON (`Swift Codable` / `Kotlin Serializable`)** in airplane mode — overlapping Image `N+1` Vision encoding with Image `N` LLM Jump-Ahead decoding while reusing repeated UI chrome via `SharedTemplatePatchCache`.
2. **In-App Offline Function Calling (`<300 ms` Tool Router)**:
   Route natural-language or multimodal user intents directly to typed in-app APIs (`{"tool":"add_expense","arguments":{...}}`), cutting cloud LLM API bills by 80%+.
3. **Heterogeneous Silicon Roofline Benchmark**:
   Compare CPU (`Arm KleidiAI-NEON`), GPU (`Metal` / `Vulkan`), and Jump-Ahead FSM throughput, effective DRAM bandwidth (`GB/s`), and real kernel dirty memory (`phys_footprint`).

---

## 3-Line Quickstart

### iOS / macOS (Zero-CMake Swift Package Manager)

Add `https://github.com/yushui2022/PocketRT.git` in Xcode or `Package.swift`:

```swift
import PocketRT

struct Receipt: Codable { let merchant: String; let total: Double; let currency: String }

let engine = try PocketEngine(modelURL: ggufURL, mmprojURL: mmprojURL, backend: .auto, memoryTier: .strict4GB)
let (receipt, _, metrics) = try await engine.extract(cgImage, as: Receipt.self, jsonSchema: schemaJSON)
let (toolCallJSON, _) = try await engine.routeToolCall(query: "Lunch 38.5 CNY", toolsJSON: toolsCatalogJSON)
```

### Android (Kotlin Coroutines + `kotlinx.serialization`, Full iOS Parity)

```kotlin
import org.pocketrt.*

PocketEngine(
    modelPath = ggufPath,
    mmprojPath = mmprojPath,
    backend = PocketBackend.AUTO,
    memoryTier = PocketMemoryTier.STRICT_4GB,
).use { engine ->
    val res = engine.extract<Receipt>(bitmap, jsonSchema = schemaJson)
    val (toolCallJson, metrics) = engine.routeToolCall("Lunch 38.5 CNY", toolsCatalogJson)
}
```

---

## Build, Verify & Audit Locally

```bash
# 1. Run 9-part Differential Numerical Oracle (FP32 Ref vs KleidiAI-NEON vs Metal/Vulkan + Q4_0 KV + Cancel + Oversized Clamp + Demand-Paged 32K KV/Sink + Lossless M=4 Speculative Decode + Incremental Multi-Turn),
#    Hardware Roofline Benchmark, and Swift Package XCTests:
./scripts/run_tests_and_bench.sh

# 2. Cross-compile universal PocketRT.xcframework (ios-arm64 + ios-sim + macos-arm64)
#    with external .dSYM separation and audit exact linked iOS arm64 binary delta:
./scripts/build_xcframework.sh
./scripts/audit_binary_size.sh

# 3. Export & compile ANY supported mmproj (MiniCPM-V-4.7 / Qwen3-VL / LFM2.5-VL / SmolVLM2) to Apple 16-Core ANE (.mlmodelc):
python3 tools/export_coreml_ane.py --mmproj mmproj.gguf --out Vision_ANE.mlpackage --quant lut8 --compile

# 4. Build, sign, and launch the 745 KB SwiftUI Showcase App (Live NV12 Camera HUD, Offline JSON OCR, 30s Roofline Poster) on USB iPhone:
./scripts/run_showcase_ios.sh <DEVICE_UDID>

# 5. Run the automated 7-model / 4-VLM hardware gate on USB iPhone:
./scripts/run_on_iphone.sh <DEVICE_UDID>

# 6. Cross-compile Android arm64-v8a (14 Vulkan 1.1 SPIR-V shaders + runtime AT_HWCAP DotProd + 16KB aligned AAR)
#    and run live verification on a USB-connected Android device:
./scripts/build_android_aar.sh
./scripts/run_on_android.sh --models-dir <path_to_gguf_models>
```

See [docs/BENCHMARK_REPORT.md](docs/BENCHMARK_REPORT.md) for full verified measurements and [CONTRIBUTING.md](CONTRIBUTING.md) for parallel track conventions.

## License

Released under the [MIT License](LICENSE). See [NOTICE](NOTICE) for open-source specification and pattern attributions.
