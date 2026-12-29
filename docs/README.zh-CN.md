<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/pocketrt-logo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/pocketrt-logo-light.svg">
  <img src="assets/pocketrt-logo-light.svg" width="290" alt="PocketRT">
</picture>

### 面向 iOS 与 Android 的跨平台超轻量异构多模态与结构化推理运行时

<p>
  <a href="../LICENSE"><img src="https://img.shields.io/badge/开源协议-MIT-16a34a?style=flat-square" alt="MIT"></a>
  <a href="BENCHMARK_REPORT.md"><img src="https://img.shields.io/badge/iOS_arm64_净增量-+271.0_KB-b04322?style=flat-square" alt="iOS 净增量"></a>
  <a href="BENCHMARK_REPORT.md"><img src="https://img.shields.io/badge/Android_AAR-220.3_KB_(16KB对齐)-0d9488?style=flat-square" alt="Android AAR 体积"></a>
  <a href="BENCHMARK_REPORT.md"><img src="https://img.shields.io/badge/iPhone_13_ANE实测-149ms看图_%7C_50--97_tok%2Fs_%7C_105MB脏内存-0f172a?style=flat-square" alt="iPhone 13 CoreML ANE 实测"></a>
  <a href="../AGENTS.md"><img src="https://img.shields.io/badge/4GB_老机型红线-%3C350_MB_脏内存-2563eb?style=flat-square" alt="4GB 内存红线"></a>
  <img src="https://img.shields.io/badge/平台-iOS_16%2B_%7C_Android_8%2B_%7C_macOS_%7C_Linux-475569?style=flat-square" alt="支持平台">
</p>

<p>
  <a href="../README.md">English</a> · <strong>简体中文</strong>
</p>

<p>
  <a href="#核心技术特性">核心特性</a> ·
  <a href="#本地一键验证与体积审计">构建与真机实测</a> ·
  <a href="BENCHMARK_REPORT.md">性能与体积报告</a> ·
  <a href="../plan.md">研发总纲</a>
</p>

</div>

---

**PocketRT** 是一个 **100% 中立、纯 MIT 永久免费可商用** 的跨平台（iOS + Android + macOS/Linux）C++20 异构多模态推理引擎与 3 行代码原生嵌入式 SDK（`Swift Package` + `Android AAR`）。

它向下整合芯片原厂底层加速原语（**Apple Metal、Accelerate AMX & CoreML 16 核 ANE**、**Arm 官方 `KleidiAI` / NEON `dotprod` 微内核**、**内置 SPIR-V 计算着色器的标准 `Vulkan 1.1+`** 以及可选的 **高通骁龙 `QNN Hexagon HTP` 动态视觉加速插件**），向上中立支持 **`Qwen3-VL`、`MiniCPM-V 4.7 / MiniCPM-OCR`、`LiquidAI LFM2.5-VL`、`SmolVLM2`** 等 0.5B–2B 端侧模型，接入商业 iOS App 后的**最终真机二进制净增量仅 `+271.0 KB`**，Android `arm64-v8a` 打包 `.aar` 仅 **`220.3 KB`**（16KB 页对齐，剥离后 `.so` 仅 `522.9 KB`）。

---

## 核心技术特性

1. **双端外科手术级超小体积（iOS `+271.0 KB` / Android AAR `220.3 KB`）**：
   彻底剔除 180 MB 级通用 `onnxruntime` 与数十种无关桌面架构，采用分目录混合优化（外围调度与解析 `-Oz`、核心算子 `-O3`）+ 外置 `.dSYM` 符号分离，3 切片通用 `PocketRT.xcframework` 仅 **2.48 MB**（相比 ~369 MB 传统组合缩小 **149 倍**）；Android `arm64-v8a` 原生 JNI `libpocketrt_jni.so`（含 4 枚内嵌 Vulkan 1.1 SPIR-V 着色器，无第三方 `.so` 依赖，严格满足 Android 15/16+ 16KB ELF 页对齐）仅 **`522.9 KB`**，打包 AAR 仅 **`220.3 KB`**。
2. **4GB 老机型 CoreML 16 核 ANE 硬件实测（iPhone 13 视觉编码飙至 `149.1 ms`，脏内存压到 `104.5 MB`）**：
   通过 4D `NCHW` `Conv2d(1×1)` 重排 + 拆分 `2×8,608` `vit_merger` MLP（绕开 A15 ANE 16,384 通道上限）+ iOS 16+ `lut8` 8-bit 调色板量化，将 27 层 SigLIP `mmproj` 完整下沉至 Apple 16 核 ANE（`tools/export_minicpmv47_coreml_ane.py`，`cos = 0.998060`）：在物理连接的 4GB iPhone 13（A15 Bionic）上，448×448 小票视觉编码耗时从 CPU `779.1 ms` 骤降至 **`149.1 ms`**（提速 **`5.23×`**，相比 PR #14 提速 **`6.25×`**；M5 Max 上仅 **`97.3 ms`**！），直接从像素输出严格合法小票 JSON 达 **`50.1 eff tok/s`**，且全程内核脏内存峰值 `phys_footprint` 进一步压低至 **`104.50 MB / 350 MB`**（比 CPU 模式还省 `18.3 MB`！），解码循环严格 **0 次动态堆分配**。同时保留免 CoreML 模型的 CPU AMX+GCD 多切片高清回退通道（`779.1 ms`，`122.8 MB`），并同机实测验证 `Qwen2.5-0.5B`（**`79.0–163.1 tok/s`**）、`Qwen3-0.6B`（**`46.1–93.0 tok/s`**）、`MiniCPM5-1B`（**`32.1–56.4 tok/s`**）。
3. **JSON Schema / Function-Calling 压缩状态机跳步解码 + 稀疏 LM Head 裁剪（Jump-Ahead + Sparse `matvec_rows`）**：
   将 JSON Schema 或工具定义编译为压缩确定性自动机——遇到唯一确定的 JSON 键名与语法符号时直接整段零采样跳步直填并在微批（Micro-Prefill）中推进 KV Cache；遇到枚举、布尔、数字、工具名选择等受限状态时，仅计算 `output.weight` 中合法候选子集的 `K` 行（从 152k–248k 行降至 2–1,100 行，严格比特等价），实测相比普通逐 Token 解码综合提速 **1.4×–2.97×**，且 100% 首次语法合法并支持 `minimum`/`maximum` 数值边界约束。
4. **NPU + GPU 异步重叠相册批处理与共享模板块缓存**：
   针对本地相册账单截图、单据与多页文档批处理，双线程流水线在编码第 `N+1` 张图像特征的同时并行解码第 `N` 张图的 JSON，并对同版式截图顶部公共 UI 块通过 `SharedTemplatePatchCache` 自动跳过重复投影。

---

## 本地一键验证与体积审计

```bash
# 1. 运行五项数值对拍测试 (FP32 参考核 vs Arm64 KleidiAI-NEON vs Apple Metal)、
#    硬件带宽跑分与 Swift Codable XCTest 测试套件：
./scripts/run_tests_and_bench.sh

# 2. 交叉编译三端通用 PocketRT.xcframework 并执行 iOS arm64 真机净增量审计：
./scripts/build_xcframework.sh
./scripts/audit_binary_size.sh

# 3. 将 27 层 MiniCPM-V-4.7 SigLIP mmproj 导出并编译为 Apple 16 核 ANE 原生 .mlmodelc（lut8 量化）：
python3 tools/export_minicpmv47_coreml_ane.py --mmproj mmproj-model-f16.gguf --quant lut8 --compile

# 4. 一键签名安装并在 USB 连接的 iPhone 真机（如 4GB iPhone 13）上运行 CoreML ANE、带宽与 Jetsam 实测：
./scripts/run_on_iphone.sh <DEVICE_UDID>

# 5. 交叉编译 Android arm64-v8a（16KB 对齐 libpocketrt_jni.so + 内嵌 Vulkan 1.1 SPIR-V + AAR）并在安卓真机实测：
./scripts/build_android_aar.sh
./scripts/run_on_android.sh --models-dir <GGUF模型目录>
```

详细实测数据见 [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md)，协作与 PR 规范见 [../CONTRIBUTING.md](../CONTRIBUTING.md)。
