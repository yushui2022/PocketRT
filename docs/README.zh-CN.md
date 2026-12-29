<div align="center">

# PocketRT

**面向 iOS 与 Android 的跨平台超轻量异构多模态与结构化推理运行时**

[![License: MIT](https://img.shields.io/badge/License-MIT-16a34a?style=flat-square)](../LICENSE)
[![iOS Binary Delta](https://img.shields.io/badge/iOS_arm64_安装包净增量-+157_KB-2563eb?style=flat-square)](BENCHMARK_REPORT.md)
[![4GB Device Safe](https://img.shields.io/badge/4GB_老机型内存红线-%3C350_MB_脏内存-0f172a?style=flat-square)](../AGENTS.md)

[English](../README.md) · **简体中文** · [研发总纲](../plan.md) · [实测体积与性能报告](BENCHMARK_REPORT.md)

</div>

---

**PocketRT** 是一个 **100% 中立、纯 MIT 永久免费可商用** 的跨平台（iOS + Android + macOS/Linux）C++20 异构多模态推理引擎与 3 行代码原生嵌入式 SDK（`Swift Package` + `Android AAR`）。

它向下整合芯片原厂底层加速原语（**Apple Metal & CoreML 16 核 ANE**、**Arm 官方 `KleidiAI` / NEON `dotprod` 微内核**、**跨高通/联发科标准 `Vulkan 1.1+`** 以及可选的 **高通骁龙 `QNN Hexagon HTP` 动态视觉加速插件**），向上中立支持 **`Qwen3-VL`、`MiniCPM-V 4.7 / MiniCPM-OCR`、`LiquidAI LFM2.5-VL`、`SmolVLM2`** 等 0.5B–2B 端侧模型，接入商业 iOS App 后的**最终真机二进制净增量仅 `+157.4 KB`**。

---

## 核心技术特性

1. **外科手术级超小体积（`+157.4 KB` 真机净增量）**：
   彻底剔除 180 MB 级通用 `onnxruntime` 与数十种无关桌面架构，采用分目录混合优化（外围调度与解析 `-Oz`、核心算子 `-O3`）+ 外置 `.dSYM` 符号分离，3 切片通用 `PocketRT.xcframework` 仅 **1.84 MB**（相比 ~369 MB 传统组合缩小 **201 倍**）。
2. **4GB 内存老机型求生架构（iPhone 13 稳跑不崩）**：
   权重采用 16KB 页对齐只读 `mmap` + Metal `newBufferWithBytesNoCopy` 零拷贝直通统一内存；推理激活值来自预分配 `StaticArena`（解码循环内严格 **0 次动态堆分配**），配合 `Q8_0` 量化 KV Cache 与实时内核 `phys_footprint` 监控，将脏内存严控在 **<350 MB**。
3. **JSON Schema / Function-Calling 压缩状态机跳步解码（Jump-Ahead FSM）**：
   将 JSON Schema 或工具定义编译为压缩确定性自动机——遇到唯一确定的 JSON 键名与语法符号（如 `{"merchant_name":"`、`","total_amount":`）时直接整段零采样跳步直填，并在单次微批（Micro-Prefill）中推进 KV Cache，实测减少 **4.39 倍** 串行权重访存步数，端到端结构化提取提速 **2.24 倍**，且 100% 首次语法合法。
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
```

详细实测数据见 [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md)，协作与 PR 规范见 [../CONTRIBUTING.md](../CONTRIBUTING.md)。
