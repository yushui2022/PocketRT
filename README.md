<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/pocketrt-logo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/pocketrt-logo-light.svg">
  <img src="docs/assets/pocketrt-logo-light.svg" width="290" alt="PocketRT">
</picture>

### Lightweight C++20 Multimodal & Structured-JSON Inference Runtime for Mobile Apps

<p>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-16a34a?style=flat-square" alt="MIT License"></a>
  <a href="docs/BENCHMARK_REPORT.md"><img src="https://img.shields.io/badge/iOS_arm64_Delta-+303_KB-b04322?style=flat-square" alt="iOS Binary Delta"></a>
  <a href="docs/BENCHMARK_REPORT.md"><img src="https://img.shields.io/badge/Android_AAR-299.5_KB-0d9488?style=flat-square" alt="Android AAR Size"></a>
  <img src="https://img.shields.io/badge/Targets-iOS_16%2B_%7C_Android_8%2B_%7C_macOS_%7C_Linux-475569?style=flat-square" alt="Platforms">
</p>

<p>
  <strong>English</strong> · <a href="docs/README.zh-CN.md">简体中文</a>
</p>

<p>
  <a href="#head-to-head-vs-llamacpp-4gb-iphone-13">Benchmarks vs llama.cpp</a> ·
  <a href="#3-line-quickstart">Quickstart</a> ·
  <a href="docs/MODELS.md">Models</a> ·
  <a href="apps/ios-showcase/">iOS Showcase App</a> ·
  <a href="docs/BENCHMARK_REPORT.md">Full Report</a>
</p>

</div>

---

**PocketRT** is a standalone, MIT-licensed C++20 inference runtime and native SDK (`Swift Package` + `Android AAR`) for embedding **0.5B–2B Vision-Language & Tool-Calling models** (`Qwen3-VL`, `MiniCPM-V 4.7`, `LiquidAI LFM2.5-VL`, `SmolVLM2`, `Qwen2.5/3`) directly inside iOS and Android apps — including **4GB RAM legacy devices like iPhone 13**.

Built from scratch (not a `llama.cpp` fork) behind a single C ABI ([`core/include/pocket_rt.h`](core/include/pocket_rt.h)), PocketRT prioritizes **tiny binary delta (`+303 KB` iOS / `299.5 KB` Android AAR)**, **low iOS Jetsam dirty memory**, **16-Core CoreML ANE vision offload**, and **Jump-Ahead structured JSON extraction** with strictly zero network access inside the runtime.

---

## Head-to-Head vs. `llama.cpp` (4GB iPhone 13)

Measured live on the same physical **4GB iPhone 13 (`iPhone14,5`, Apple A15, iOS 27.2.1)** with identical official GGUF files (`n_ctx=2048`) and identical Mach `task_vm_info` telemetry. `llama.cpp v1.2.0` was compiled in `Release` mode with Metal embedded, Accelerate, `libmtmd`, and `-mcpu=apple-a15` (`DotProd + I8MM + FP16`).

> **Memory accounting note**: **Dirty (`phys_footprint`)** is the Mach counter iOS Jetsam uses to kill apps on OOM; it excludes clean, OS-reclaimable read-only `mmap` weight pages. **Total RSS (`resident_size`)** includes both dirty memory and resident clean `mmap` pages from the GGUF file on disk. All three numbers are shown below.

| Workload (Same GGUF File) | Engine / Mode | Vision | Warm Prefill | Decode | Dirty (`phys_footprint`) | Total RSS (`resident_size`) | Clean `mmap` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **iOS `arm64` Linked Binary Delta** *(dead-stripped)* | `llama.cpp` (LLM + `mtmd`) | — | — | — | **`+11.72 MB`** *(+10.55 MB LLM-only)* | — | — |
| | **PocketRT** (LLM + 4-VLM + ANE) | — | — | — | **`+302.7 KB` (`39.7×` smaller)** | — | — |
| **`Qwen2.5-0.5B Q4_0`** · Strict Receipt JSON | `llama.cpp` Metal + GBNF | — | **`32.9 ms`** | `22.1 tok/s` | `72.6 MB` | `537.6 MB` | `408.9 MB` |
| | `llama.cpp` CPU + GBNF | — | `199.9 ms` | `39.4 tok/s` | `410.8 MB` | `740.0 MB` | `408.9 MB` |
| | **PocketRT** (Jump-Ahead + Sparse Head) | — | `162.5 ms` | **`100.8 eff tok/s`** | **`31.4 MB`** | **`407.8 MB`** | `408.9 MB` |
| **`LFM2.5-VL-450M Q4_0`** · Receipt VLM (`448×448`) | `llama.cpp` Metal (`ngl=99`) | `227.5 ms` | **`138.3 ms`** | `87.9 tok/s` | `253.7 MB` | `523.4 MB` | `389.5 MB` |
| | **PocketRT** (16-Core ANE + NEON) | **`89.4 ms`** | `426.2 ms` | **`107.5 tok/s`** | **`48.3 MB`** | **`280.9 MB`** | `389.5 MB` |
| **`MiniCPM-V-4.7-1B Q4_0`** · Receipt VLM (`448×448`) | `llama.cpp` Metal (`ngl=99`) | `938.4 ms` | **`260.5 ms`** | `33.8 tok/s` | `1,242.0 MB` | `1,582.9 MB` | `1,673.0 MB` |
| | **PocketRT** (16-Core ANE + NEON) | **`152.4 ms`** | `299.6 ms` | **`41.1 tok/s`** | **`98.1 MB`** | **`546.1 MB`** | `1,673.0 MB` |
| **`Qwen3-VL-2B Q4_K_M`** · Receipt VLM (`Q4_0` KV) | `llama.cpp` Metal (`ngl=99`) | **`SIGKILL`** | *Jetsam OOM* | *Killed on load* | *Exceeded 4GB Jetsam* | — | `1,837.5 MB` |
| | **PocketRT** (16-Core ANE + NEON) | **`176.0 ms`** | `2,421.7 ms` | **`15.1 tok/s`** | **`71.9 MB`** | `1,105.0 MB` | `1,837.5 MB` |

**Honest tradeoffs:**
- **Choose PocketRT when** you are embedding a 0.5B–2B VLM/JSON extractor inside a size- and memory-constrained mobile app: `39.7×` smaller iOS binary, `5×–12.7×` lower iOS Jetsam dirty memory on VLMs (survives 2B VLMs on 4GB iPhones), `2.5×–6.2×` faster mobile vision via 16-Core ANE, `3.5×–4.5×` faster strict JSON extraction, demand-paged 16K–32K KV, lossless `M=4` speculative decode, and `0` decode-loop heap allocations.
- **Choose `llama.cpp` when** you are targeting desktop/server GPUs (on 64 GB M5 Max, `llama.cpp` Metal is `2×–3×` faster on unconstrained decode), need ultra-fast Metal prompt prefill (`11–40 ms` vs `100–795 ms`), want zero first-launch CoreML compile delay (`~4–15 s` one-time iOS `aned` cache warmup on ANE; PocketRT's CPU ViT fallback loads in `42–188 ms`), or need 100+ model architectures / audio / desktop serving.

> Full M5 Max head-to-head numbers, 4-VLM matrix, 32K long-context needle hit, speculative decode (`1.19×–1.71×`), and physical Android verification (**Redmi K70 Adreno 740** + **RK3568 Mali-G52**, 14 `spirv-val` Vulkan 1.1 shaders, 16KB ELF aligned) are in [docs/BENCHMARK_REPORT.md](docs/BENCHMARK_REPORT.md). Reproduce locally with [`./scripts/bench_vs_llamacpp.sh`](scripts/bench_vs_llamacpp.sh).

---

## Key Capabilities

- **Cross-Platform Vendor-Native Core**: Apple Metal, Accelerate AMX, CoreML 16-Core ANE, runtime `FEAT_DotProd` / `AT_HWCAP` Arm64 `SDOT` kernels, 14 embedded Vulkan 1.1+ SPIR-V shaders (with dynamic `dlopen` — zero hard `libvulkan.so` dependency), and an optional Qualcomm QNN Hexagon HTP plugin.
- **Structured JSON & Tool Calling**: Jump-Ahead Compressed FSM skips deterministic JSON syntax tokens and evaluates only FSM-allowed rows in the LM head (`matvec_rows`), producing 100% schema-valid output (`Swift Codable` / `Kotlin Serializable`).
- **4GB Mobile Hardening**: Demand-paged anonymous `mmap` KV cache (`16K–32K` ctx) with `MADV_FREE_REUSABLE` / `MADV_DONTNEED` reclaim, `Q4_0`/`Q8_0` KV quantization, incremental multi-turn reuse (`continue_conversation`), Attention-Sink sliding window, atomic `cancel()`, and oversized image downsampling.
- **Zero-Network Runtime**: Official verified GGUF links and CN mirrors live in [docs/MODELS.md](docs/MODELS.md); the SDK never phones home or downloads weights on its own.

---

## 3-Line Quickstart

### iOS / macOS (Swift Package Manager)

Add `https://github.com/yushui2022/PocketRT.git` in Xcode or `Package.swift`:

```swift
import PocketRT

struct Receipt: Codable { let merchant: String; let total: Double; let currency: String }

let engine = try PocketEngine(modelURL: ggufURL, mmprojURL: mmprojURL, backend: .auto, memoryTier: .strict4GB)
let (receipt, _, metrics) = try await engine.extract(cgImage, as: Receipt.self, jsonSchema: schemaJSON)
let (toolCallJSON, _) = try await engine.routeToolCall(query: "Lunch 38.5 CNY", toolsJSON: toolsCatalogJSON)
```

### Android (Kotlin + `kotlinx.serialization`)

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

## Build, Showcase App & Reproduce Benchmarks

```bash
# 1. Run 9-part numerical oracle, roofline benchmark, and Swift XCTests:
./scripts/run_tests_and_bench.sh

# 2. Reproduce PocketRT vs. llama.cpp head-to-head on your Mac:
./scripts/bench_vs_llamacpp.sh --llama-src /path/to/llama.cpp --llama-build /path/to/llama.cpp/build-metal --models-dir /path/to/ggufs --image receipt.png

# 3. Build universal Apple .xcframework (2.82 MB) & audit iOS arm64 binary delta:
./scripts/build_xcframework.sh && ./scripts/audit_binary_size.sh

# 4. Build & install the 745 KB SwiftUI Showcase App (Offline JSON OCR, Camera HUD, Roofline) on a USB iPhone:
./scripts/run_showcase_ios.sh <DEVICE_UDID>

# 5. Export any supported mmproj to Apple 16-Core ANE (.mlmodelc):
python3 tools/export_coreml_ane.py --mmproj mmproj.gguf --out Vision_ANE.mlpackage --quant lut8 --compile

# 6. Build Android arm64-v8a AAR (299.5 KB, 16KB aligned) & run ADB device verification:
./scripts/build_android_aar.sh && ./scripts/run_on_android.sh --models-dir /path/to/ggufs
```

See [docs/MODELS.md](docs/MODELS.md) for verified model downloads, [docs/BENCHMARK_REPORT.md](docs/BENCHMARK_REPORT.md) for full telemetry, [plan.md](plan.md) for architecture design, and [CONTRIBUTING.md](CONTRIBUTING.md) for contribution guidelines.

## License

[MIT License](LICENSE). See [NOTICE](NOTICE) for open-source specification attributions.
