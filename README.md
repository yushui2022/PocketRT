<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/pocketrt-logo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/pocketrt-logo-light.svg">
  <img src="docs/assets/pocketrt-logo-light.svg" width="290" alt="PocketRT">
</picture>

### Ultra-Lightweight Heterogeneous Multimodal & Structured Inference Runtime for iOS & Android

<p>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-16a34a?style=flat-square" alt="MIT License"></a>
  <a href="docs/BENCHMARK_REPORT.md"><img src="https://img.shields.io/badge/iOS_arm64_Delta-+287.0_KB-b04322?style=flat-square" alt="iOS Binary Delta"></a>
  <a href="docs/BENCHMARK_REPORT.md"><img src="https://img.shields.io/badge/Android_AAR-234.4_KB_(16KB_Aligned)-0d9488?style=flat-square" alt="Android AAR Size"></a>
  <a href="docs/BENCHMARK_REPORT.md"><img src="https://img.shields.io/badge/iPhone_13_4--VLM_ANE-86--151ms_ViT_%7C_16--117_tok%2Fs_%7C_62--115MB_RAM-0f172a?style=flat-square" alt="iPhone 13 4-Family VLM CoreML ANE Verified"></a>
  <a href="AGENTS.md"><img src="https://img.shields.io/badge/4GB_Dirty_RAM-%3C350_MB_Gate-2563eb?style=flat-square" alt="4GB Strict Budget"></a>
  <img src="https://img.shields.io/badge/Platforms-iOS_16%2B_%7C_Android_8%2B_%7C_macOS_%7C_Linux-475569?style=flat-square" alt="Platforms">
</p>

<p>
  <strong>English</strong> · <a href="docs/README.zh-CN.md">简体中文</a>
</p>

<p>
  <a href="#why-pocketrt">Why PocketRT</a> ·
  <a href="#three-real-world-mobile-workloads-zero-gimmicks">Workloads</a> ·
  <a href="#3-line-quickstart">3-Line SDK</a> ·
  <a href="#build-verify--audit-locally">Build &amp; Device Test</a> ·
  <a href="docs/BENCHMARK_REPORT.md">Benchmarks</a> ·
  <a href="plan.md">Architecture Plan</a>
</p>

</div>

---

**PocketRT** is a neutral, MIT-licensed, zero-bloat C++20 heterogeneous runtime and 3-line native SDK (`Swift Package` + `Android AAR`) built to embed **0.5B–2B Vision-Language & Function-Calling models** (`Qwen3-VL`, `MiniCPM-V 4.7 / MiniCPM-OCR`, `LiquidAI LFM2.5-VL`, `SmolVLM2`) directly inside production mobile apps — even on **4GB RAM legacy devices like iPhone 13** and mid-range Android phones.

Instead of bundling 350+ MB of monolithic C++ subtrees and generic ONNX runtimes, PocketRT unifies vendor-native silicon primitives (**Apple Metal, Accelerate AMX & CoreML 16-Core ANE**, **Arm KleidiAI / NEON `dotprod`**, **Khronos Vulkan 1.1+ embedded SPIR-V compute shaders**, and an optional **Qualcomm QNN Hexagon HTP** vision offload plugin) behind a single stable C ABI ([`core/include/pocket_rt.h`](core/include/pocket_rt.h)) adding only **`+287.0 KB`** to a linked iOS `arm64` app binary and **`234.4 KB`** (`546.8 KB` stripped `.so`, 16KB page-aligned) as an Android `arm64-v8a` AAR.

---

## Why PocketRT?

| Metric / Capability | Typical Lab Mobile Demos (`llama + ORT`) | **PocketRT (`v0.1.0`)** |
| :--- | :--- | :--- |
| **License & Commercial Rights** | Often restricted or model-locked | **100% MIT · 4-Family Multi-Model Neutral** |
| **SDK Distribution Size** | ~369 MB (`189 MB llama + 180 MB ORT`) | **2.58 MB** universal 3-slice `.xcframework` (**143× smaller**) · **234.4 KB** Android `arm64-v8a` `.aar` (`546.8 KB` `.so`) |
| **Linked iOS `arm64` App Delta** | Tens of MBs | **`+287.0 KB` (`+0.280 MB`)** with separated `.dSYM` |
| **4GB iPhone 13 Multi-VLM + 16-Core ANE Verified** | Single-model demos or Jetsam crash on 2B VLMs | **All 4 distinct VLM families verified live on the same 4GB iPhone 13 with `0` decode `malloc`s: `MiniCPM-V-4.7-1B` (`149 ms` ANE, `51 eff tok/s`, `104 MB` RAM), `Qwen3-VL-2B-Instruct` (`1.83 GB` mmap, `147 ms` ANE = `16.7×` faster, `115 MB` RAM!), `LiquidAI/LFM2.5-VL-450M` (`86 ms` ANE, `117 eff tok/s`, `70 MB` RAM), and `SmolVLM2-500M` (`89 ms` ANE, `82 eff tok/s`, `62 MB` RAM)** |
| **Structured JSON & Tool Calls** | Token-by-token full-vocab logit masking | **Jump-Ahead Compressed FSM + Sparse FSM-Masked LM Head (`matvec_rows`) (`1.26×–2.97×` faster, up to `4.87×` fewer weight reads, bit-exact logits)** |
| **Heterogeneous Vision Split** | Monolithic GPU or CPU execution | **Unified Apple 16-Core ANE exporter (`86–151 ms` on A15 / `45–97 ms` on M5 Max across SigLIP, Idefics3, LFM2, & Qwen3-VL DeepStack) / AMX / QNN + Dynamic LLM on Metal / Vulkan 1.1 SPIR-V / KleidiAI** |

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
# 1. Run 5-part Differential Numerical Oracle (FP32 Ref vs KleidiAI-NEON vs Metal),
#    Hardware Roofline Benchmark, and Swift Package XCTests:
./scripts/run_tests_and_bench.sh

# 2. Cross-compile universal PocketRT.xcframework (ios-arm64 + ios-sim + macos-arm64)
#    with external .dSYM separation and audit exact linked iOS arm64 binary delta:
./scripts/build_xcframework.sh
./scripts/audit_binary_size.sh

# 3. Export & compile ANY supported mmproj (MiniCPM-V-4.7 / Qwen3-VL / LFM2.5-VL / SmolVLM2) to Apple 16-Core ANE (.mlmodelc):
python3 tools/export_coreml_ane.py --mmproj mmproj.gguf --out Vision_ANE.mlpackage --quant lut8 --compile

# 4. Sign, install, and run live hardware Roofline, CoreML ANE & Jetsam verification on USB iPhone:
./scripts/run_on_iphone.sh <DEVICE_UDID>

# 5. Cross-compile Android arm64-v8a (16KB page-aligned libpocketrt_jni.so + Vulkan 1.1 SPIR-V + AAR)
#    and run live verification on a USB-connected Android device:
./scripts/build_android_aar.sh
./scripts/run_on_android.sh --models-dir <path_to_gguf_models>
```

See [docs/BENCHMARK_REPORT.md](docs/BENCHMARK_REPORT.md) for full verified measurements and [CONTRIBUTING.md](CONTRIBUTING.md) for parallel track conventions.

## License

Released under the [MIT License](LICENSE). See [NOTICE](NOTICE) for open-source specification and pattern attributions.
