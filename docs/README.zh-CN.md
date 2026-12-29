<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/pocketrt-logo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/pocketrt-logo-light.svg">
  <img src="assets/pocketrt-logo-light.svg" width="290" alt="PocketRT">
</picture>

### 面向 iOS 与 Android 的跨平台超轻量异构多模态与结构化推理运行时

<p>
  <a href="../LICENSE"><img src="https://img.shields.io/badge/开源协议-MIT-16a34a?style=flat-square" alt="MIT"></a>
  <a href="BENCHMARK_REPORT.md"><img src="https://img.shields.io/badge/iOS_arm64_净增量-+173.8_KB-b04322?style=flat-square" alt="iOS 净增量"></a>
  <a href="BENCHMARK_REPORT.md"><img src="https://img.shields.io/badge/iPhone_13_实测_Qwen2.5--0.5B-72--92_tok%2Fs_%7C_29MB_脏内存-0f172a?style=flat-square" alt="iPhone 13 真模型实测"></a>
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

它向下整合芯片原厂底层加速原语（**Apple Metal & CoreML 16 核 ANE**、**Arm 官方 `KleidiAI` / NEON `dotprod` 微内核**、**跨高通/联发科标准 `Vulkan 1.1+`** 以及可选的 **高通骁龙 `QNN Hexagon HTP` 动态视觉加速插件**），向上中立支持 **`Qwen3-VL`、`MiniCPM-V 4.7 / MiniCPM-OCR`、`LiquidAI LFM2.5-VL`、`SmolVLM2`** 等 0.5B–2B 端侧模型，接入商业 iOS App 后的**最终真机二进制净增量仅 `+157.4 KB`**。

---

## 核心技术特性

1. **外科手术级超小体积（`+157.4 KB` 真机净增量）**：
   彻底剔除 180 MB 级通用 `onnxruntime` 与数十种无关桌面架构，采用分目录混合优化（外围调度与解析 `-Oz`、核心算子 `-O3`）+ 外置 `.dSYM` 符号分离，3 切片通用 `PocketRT.xcframework` 仅 **1.84 MB**（相比 ~369 MB 传统组合缩小 **201 倍**）。
2. **4GB 内存老机型求生架构（iPhone 13 真机已跑通真实 409 MiB 官方 `Qwen2.5-0.5B-Instruct`）**：
   在物理连接的 4GB iPhone 13（`iPhone14,5`，A15 Bionic，3.58 GB 物理内存）上加载官方 **`qwen2.5-0.5b-instruct-q4_0.gguf`（408.9 MiB）** 实测：**`110.5 ms`** 秒加载 `403.2 MB` 只读 `mmap` 权重，中文自由问答实测 **`72.0 tok/s`**（持续访存 `~24.9 GB/s` = A15 峰值带宽的 `73%`），小票结构化 JSON 提取达 **`91.1 eff tok/s`**，离线 Function Calling 达 **`91.9 eff tok/s`（283 ms）**，全程真实内核脏内存峰值 `phys_footprint` 仅 **`29.02 MB / 350 MB`**，解码循环严格 **0 次动态堆分配**。
3. **JSON Schema / Function-Calling 压缩状态机跳步解码（Jump-Ahead FSM）**：
   将 JSON Schema 或工具定义编译为压缩确定性自动机——遇到唯一确定的 JSON 键名与语法符号（如 `{"merchant_name":"`、`","total_amount":`）时直接整段零采样跳步直填，并在单次微批（Micro-Prefill）中推进 KV Cache，实测减少 **4.39–6.27 倍** 串行权重访存步数，端到端结构化提取提速 **2.13–2.24 倍**，且 100% 首次语法合法。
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

# 3. 一键签名安装并在 USB 连接的 iPhone 真机（如 4GB iPhone 13）上运行硬件带宽与 Jetsam 脏内存实测：
./scripts/run_on_iphone.sh <DEVICE_UDID>
```

详细实测数据见 [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md)，协作与 PR 规范见 [../CONTRIBUTING.md](../CONTRIBUTING.md)。
