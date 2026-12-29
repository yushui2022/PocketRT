<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/pocketrt-logo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/pocketrt-logo-light.svg">
  <img src="assets/pocketrt-logo-light.svg" width="290" alt="PocketRT">
</picture>

### 面向 iOS 与 Android 的轻量级 C++20 多模态与结构化 JSON 推理运行时

<p>
  <a href="../LICENSE"><img src="https://img.shields.io/badge/开源协议-MIT-16a34a?style=flat-square" alt="MIT"></a>
  <a href="BENCHMARK_REPORT.md"><img src="https://img.shields.io/badge/iOS_arm64_增量-+303_KB-b04322?style=flat-square" alt="iOS 增量"></a>
  <a href="BENCHMARK_REPORT.md"><img src="https://img.shields.io/badge/Android_AAR-299.5_KB-0d9488?style=flat-square" alt="Android AAR"></a>
  <img src="https://img.shields.io/badge/平台-iOS_16%2B_%7C_Android_8%2B_%7C_macOS_%7C_Linux-475569?style=flat-square" alt="支持平台">
</p>

<p>
  <a href="../README.md">English</a> · <strong>简体中文</strong>
</p>

<p>
  <a href="#与-llamacpp-同场实测4gb-iphone-13">同场对比 llama.cpp</a> ·
  <a href="#核心能力">核心能力</a> ·
  <a href="MODELS.md">官方模型清单</a> ·
  <a href="#本地构建展示-app-与复现测试">构建与真机实测</a> ·
  <a href="BENCHMARK_REPORT.md">完整测试报告</a>
</p>

</div>

---

**PocketRT** 是一个独立编写（非 `llama.cpp` fork）、纯 MIT 协议的 C++20 跨平台推理运行时与原生 SDK（`Swift Package` + `Android AAR`），专门用于在生产级 iOS / Android App 内直接嵌入 **0.5B–2B 视觉语言与工具调用模型**（`Qwen3-VL`、`MiniCPM-V 4.7`、`LiquidAI LFM2.5-VL`、`SmolVLM2`、`Qwen2.5/3`），并在 **4GB 内存老机型（如 iPhone 13）** 上稳定运行。

全部能力收口在单一稳定 C ABI（[`core/include/pocket_rt.h`](../core/include/pocket_rt.h)）之后，核心目标是 **极小二进制净增量（iOS `+303 KB` / Android AAR `299.5 KB`）**、**极低 iOS Jetsam 脏内存**、**Apple 16 核 ANE 视觉卸载**、以及 **Jump-Ahead 强约束 JSON 提取**，运行时 100% 零网络请求。

---

## 与 `llama.cpp` 同场实测（4GB iPhone 13）

以下数据全部在同一台物理 **4GB iPhone 13（`iPhone14,5`，Apple A15，iOS 27.2.1）** 上用相同官方 GGUF 文件（`n_ctx=2048`）与相同 Mach `task_vm_info` 接口实测获得。对比基线 **`llama.cpp v1.2.0`** 为 `Release` 构建，全开 Metal 内嵌着色器、Accelerate、`libmtmd` 与 `-mcpu=apple-a15`（`DotProd + I8MM + FP16`）。

> **内存口径说明**：**脏内存（`phys_footprint`）** 是 iOS Jetsam 判定是否杀进程的内核指标，不含只读 `mmap` 映射且可被系统随时回收的权重页；**总常驻内存（`resident_size` / Total RSS）** 同时计入脏内存与当前已读入内存的干净 `mmap` 权重页。下表同时列出三项口径。

| 实测任务（同一份 GGUF 文件） | 引擎 / 后端模式 | 视觉编码 | 热 Prefill | Decode 速度 | 脏内存 (`phys_footprint`) | 总 RSS (`resident_size`) | Clean `mmap` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **iOS `arm64` 链接后二进制增量** *(dead-strip + strip)* | `llama.cpp` (LLM + `mtmd`) | — | — | — | **`+11.72 MB`** *(仅 LLM 为 +10.55 MB)* | — | — |
| | **PocketRT** (LLM + 四家族 VLM + ANE) | — | — | — | **`+302.7 KB`（小 `39.7×`）** | — | — |
| **`Qwen2.5-0.5B Q4_0`** · 小票强约束 JSON | `llama.cpp` Metal + GBNF | — | **`32.9 ms`** | `22.1 tok/s` | `72.6 MB` | `537.6 MB` | `408.9 MB` |
| | `llama.cpp` CPU + GBNF | — | `199.9 ms` | `39.4 tok/s` | `410.8 MB` | `740.0 MB` | `408.9 MB` |
| | **PocketRT** (Jump-Ahead + 稀疏输出头) | — | `162.5 ms` | **`100.8 eff tok/s`** | **`31.4 MB`** | **`407.8 MB`** | `408.9 MB` |
| **`LFM2.5-VL-450M Q4_0`** · 小票识图 (`448×448`) | `llama.cpp` Metal (`ngl=99`) | `227.5 ms` | **`138.3 ms`** | `87.9 tok/s` | `253.7 MB` | `523.4 MB` | `389.5 MB` |
| | **PocketRT** (16 核 ANE + NEON) | **`89.4 ms`** | `426.2 ms` | **`107.5 tok/s`** | **`48.3 MB`** | **`280.9 MB`** | `389.5 MB` |
| **`MiniCPM-V-4.7-1B Q4_0`** · 小票识图 (`448×448`) | `llama.cpp` Metal (`ngl=99`) | `938.4 ms` | **`260.5 ms`** | `33.8 tok/s` | `1,242.0 MB` | `1,582.9 MB` | `1,673.0 MB` |
| | **PocketRT** (16 核 ANE + NEON) | **`152.4 ms`** | `299.6 ms` | **`41.1 tok/s`** | **`98.1 MB`** | **`546.1 MB`** | `1,673.0 MB` |
| **`Qwen3-VL-2B Q4_K_M`** · 小票识图 (`Q4_0` KV) | `llama.cpp` Metal (`ngl=99`) | **`SIGKILL`** | *Jetsam 杀进程* | *加载阶段 OOM* | *超出 4GB Jetsam 上限* | — | `1,837.5 MB` |
| | **PocketRT** (16 核 ANE + NEON) | **`176.0 ms`** | `2,421.7 ms` | **`15.1 tok/s`** | **`71.9 MB`** | `1,105.0 MB` | `1,837.5 MB` |

**坦诚取舍（各自适合的场景）：**
- **适合选 PocketRT 的场景**：把 0.5B–2B 视觉或 JSON 提取能力直接嵌入对包体与内存敏感的商业 App——iOS 二进制小 `39.7×`，多模态脏内存低 `5×–12.7×`（4GB iPhone 13 能稳跑 2B VLM），16 核 ANE 视觉编码快 `2.5×–6.2×`，强约束 JSON 提取快 `3.5×–4.5×`，支持 16K–32K 按需分页长上下文、无损 `M=4` 投机解码，且 decode 循环严格 0 堆分配。
- **适合选 `llama.cpp` 的场景**：桌面/服务器大内存 GPU 推理（例如 64GB M5 Max 上 `llama.cpp` Metal 自由生成快 `2×–3×`）、极致的 Metal Prefill 首字延迟（`11–40 ms` vs `100–795 ms`）、不希望承担 CoreML ANE 首次安装后的单次 `aned` 编译耗时（`~4–15 s`，之后系统缓存；PocketRT CPU 视觉兜底冷加载仅 `42–188 ms`），或需要覆盖 100+ 模型架构与服务端并发。

> Apple M5 Max 同场对比、四家族 VLM 完整数据、32K 长文本大海捞针、投机解码（`1.19×–1.71×`）以及安卓真机双 GPU 实测（**红米 K70 Adreno 740** + **RK3568 Mali-G52**，14 枚 `spirv-val` 校验 Vulkan 1.1 着色器，16KB ELF 页对齐）详见 [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md)。本地可用 [`scripts/bench_vs_llamacpp.sh`](../scripts/bench_vs_llamacpp.sh) 一键复现。

---

## 核心能力

- **芯片原厂异构底座**：Apple Metal、Accelerate AMX、CoreML 16 核 ANE、运行时 `FEAT_DotProd` / `AT_HWCAP` 零 `SIGILL` 的 Arm64 `SDOT` 微内核、14 枚内嵌 Vulkan 1.1+ SPIR-V 着色器（`dlopen` 动态加载，无 `libvulkan.so` 硬依赖），以及可选高通 QNN Hexagon HTP 插件。
- **强约束结构化 JSON 与工具调用**：Jump-Ahead 压缩状态机跳过确定性 JSON 语法字面量，并配合稀疏 LM Head（`matvec_rows`）仅计算合法候选词行，100% 输出合法 `Swift Codable` / `Kotlin Serializable` 结构。
- **4GB 移动端生产级稳健性**：匿名 `mmap` 按需分页 KV（16K–32K）+ `MADV_FREE_REUSABLE`/`MADV_DONTNEED` 主动还页、`Q4_0`/`Q8_0` KV 量化、真增量多轮对话（`continue_conversation`）、Attention-Sink 滑动窗口、`cancel()` 原子中断与超大图片安全降采样。
- **纯净零网络运行时**：官方校验模型直链与国内镜像统一维护在 [MODELS.md](MODELS.md)，SDK 内部零外网请求。

---

## 本地构建、展示 App 与复现测试

```bash
# 1. 运行九项数值对拍测试、硬件带宽跑分与 Swift XCTest：
./scripts/run_tests_and_bench.sh

# 2. 在 Mac 上一键复现 PocketRT vs. llama.cpp 同模型同场对比：
./scripts/bench_vs_llamacpp.sh --llama-src /path/to/llama.cpp --llama-build /path/to/llama.cpp/build-metal --models-dir /path/to/ggufs --image receipt.png

# 3. 编译三端通用 PocketRT.xcframework (2.82 MB) 并审计 iOS arm64 体积净增量：
./scripts/build_xcframework.sh && ./scripts/audit_binary_size.sh

# 4. 一键编译安装 745 KB SwiftUI 真机展示 App（离线票据 JSON OCR / 实时相机 HUD / 跑分海报）到 USB iPhone：
./scripts/run_showcase_ios.sh <DEVICE_UDID>

# 5. 将支持的 mmproj 导出并编译为 Apple 16 核 ANE Bundle (.mlmodelc)：
python3 tools/export_coreml_ane.py --mmproj mmproj.gguf --out Vision_ANE.mlpackage --quant lut8 --compile

# 6. 编译 Android arm64-v8a AAR（299.5 KB，16KB 页对齐）并跑真机 ADB 验证：
./scripts/build_android_aar.sh && ./scripts/run_on_android.sh --models-dir /path/to/ggufs
```

更多信息见 [MODELS.md](MODELS.md)（官方模型清单）、[BENCHMARK_REPORT.md](BENCHMARK_REPORT.md)（完整报告）、[../plan.md](../plan.md)（架构设计）与 [../CONTRIBUTING.md](../CONTRIBUTING.md)（协作规范）。
