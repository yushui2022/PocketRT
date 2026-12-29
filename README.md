<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/pocketrt-logo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/pocketrt-logo-light.svg">
  <img src="docs/assets/pocketrt-logo-light.svg" width="290" alt="PocketRT">
</picture>

### Ultra-Lightweight Heterogeneous Multimodal & Structured Inference Runtime for iOS & Android

<p>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-16a34a?style=flat-square" alt="MIT License"></a>
  <a href="docs/BENCHMARK_REPORT.md"><img src="https://img.shields.io/badge/iOS_arm64_Delta-+270.9_KB-b04322?style=flat-square" alt="iOS Binary Delta"></a>
  <a href="docs/BENCHMARK_REPORT.md"><img src="https://img.shields.io/badge/iPhone_13_MiniCPM--V--4.7-0.78s_ViT_%7C_47--97_tok%2Fs_%7C_123MB_RAM-0f172a?style=flat-square" alt="iPhone 13 Real VLM Verified"></a>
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

Instead of bundling 350+ MB of monolithic C++ subtrees and generic ONNX runtimes, PocketRT unifies vendor-native silicon primitives (**Apple Metal, Accelerate AMX & CoreML ANE**, **Arm KleidiAI / NEON `dotprod`**, **Khronos Vulkan 1.1+**, and an optional **Qualcomm QNN Hexagon HTP** vision offload plugin) behind a single stable C ABI ([`core/include/pocket_rt.h`](core/include/pocket_rt.h)) adding only **`+270.9 KB`** to a linked iOS `arm64` app binary.

---

## Why PocketRT?

| Metric / Capability | Typical Lab Mobile Demos (`llama + ORT`) | **PocketRT (`v0.1.0`)** |
| :--- | :--- | :--- |
| **License & Commercial Rights** | Often restricted or model-locked | **100% MIT · Multi-Model Neutral** |
| **SDK Distribution Size** | ~369 MB (`189 MB llama + 180 MB ORT`) | **2.49 MB** universal 3-slice `.xcframework` (**148× smaller**) |
| **Linked iOS `arm64` App Delta** | Tens of MBs | **`+270.9 KB` (`+0.265 MB`)** with separated `.dSYM` |
| **4GB iPhone 13 Real-VLM Verified** | Unbounded KV/activations risk Jetsam kill | **Full `MiniCPM-V-4.7-1B` + 27-layer `mmproj` (`1.66 GB` mmap, `0.78 s` warm ViT, `41–97 eff tok/s`, `122.8 MB` Dirty RAM), plus `Qwen2.5-0.5B` (`79–163 tok/s`), `Qwen3-0.6B` (`46–93 tok/s`), and `MiniCPM5-1B` (`32–56 tok/s`) live on 4GB iPhone 13 with `0` decode `malloc`s** |
| **Structured JSON & Tool Calls** | Token-by-token full-vocab logit masking | **Jump-Ahead Compressed FSM + Sparse FSM-Masked LM Head (`matvec_rows`) (`1.26×–2.97×` faster, up to `4.87×` fewer weight reads, bit-exact logits)** |
| **Heterogeneous Vision Split** | Monolithic GPU or CPU execution | **Fixed-shape ViT on AMX / ANE / Qualcomm QNN + Dynamic LLM on Metal / Vulkan / KleidiAI** |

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

### Android (Kotlin Coroutines + `kotlinx.serialization`)

```kotlin
import org.pocketrt.*

PocketEngine(modelPath, backend = PocketBackend.AUTO, memoryTier = PocketMemoryTier.STRICT_4GB).use { engine ->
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

# 3. Sign, install, and run live hardware Roofline & Jetsam verification on a USB-connected iPhone:
./scripts/run_on_iphone.sh <DEVICE_UDID>
```

See [docs/BENCHMARK_REPORT.md](docs/BENCHMARK_REPORT.md) for full verified measurements and [CONTRIBUTING.md](CONTRIBUTING.md) for parallel track conventions.

## License

Released under the [MIT License](LICENSE). See [NOTICE](NOTICE) for open-source specification and pattern attributions.
