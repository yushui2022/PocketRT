<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/pocketrt-logo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/pocketrt-logo-light.svg">
  <img src="assets/pocketrt-logo-light.svg" width="280" alt="PocketRT">
</picture>

### 面向 iOS 与 Android 的跨平台超轻量异构多模态与结构化推理运行时

<p>
  <a href="../LICENSE"><img src="https://img.shields.io/badge/开源协议-MIT-16a34a?style=flat-square" alt="MIT"></a>
  <a href="BENCHMARK_REPORT.md"><img src="https://img.shields.io/badge/iOS_arm64_净增量-+319.2_KB-0d9488?style=flat-square" alt="iOS 净增量"></a>
  <a href="BENCHMARK_REPORT.md"><img src="https://img.shields.io/badge/Android_AAR-299.5_KB_(14_Vulkan_SPIR--V_%7C_16KB对齐)-0f766e?style=flat-square" alt="Android AAR 体积"></a>
  <a href="BENCHMARK_REPORT.md"><img src="https://img.shields.io/badge/iPhone_13_四大VLM实测-32K上下文_%7C_33--74MB内存_%7C_1.30x投机解码-0f172a?style=flat-square" alt="iPhone 13 四家族 VLM CoreML ANE + 32K + 投机解码实测"></a>
  <a href="BENCHMARK_REPORT.md"><img src="https://img.shields.io/badge/安卓真机双架构实测-骁龙Adreno_740_%2B_Mali--G52-1d4ed8?style=flat-square" alt="安卓真机实测"></a>
  <img src="https://img.shields.io/badge/平台-iOS_16%2B_%7C_Android_8%2B_%7C_macOS_%7C_Linux-475569?style=flat-square" alt="支持平台">
</p>

<p>
  <a href="../README.md">English</a> · <strong>简体中文</strong>
</p>

<p>
  <a href="#核心技术特性">核心特性</a> ·
  <a href="MODELS.md">官方模型清单</a> ·
  <a href="#本地一键验证与体积审计">构建与真机实测</a> ·
  <a href="BENCHMARK_REPORT.md">性能与体积报告</a> ·
  <a href="../plan.md">研发总纲</a>
</p>

</div>

---

**PocketRT** 是一个 **100% 中立、纯 MIT 永久免费可商用** 的跨平台（iOS + Android + macOS/Linux）C++20 异构多模态推理引擎与 3 行代码原生嵌入式 SDK（`Swift Package` + `Android AAR`）。

它向下整合芯片原厂底层加速原语（**Apple Metal、Accelerate AMX & CoreML 16 核 ANE**、**运行时 `AT_HWCAP` / `FEAT_DotProd` 零 `SIGILL` 与纯向量 `4-M` `SDOT` 的 Arm KleidiAI-NEON 微内核**、**内置 14 枚 `spirv-val` 校验 SPIR-V 着色器与全模型单 `VkCommandBuffer` 层融合图的标准 `Vulkan 1.1+`** 以及可选的 **高通骁龙 `QNN Hexagon HTP` 动态视觉加速插件**），向上完全中立原生支持 **`Qwen3-VL-2B`（3D IMRoPE + DeepStack）、`MiniCPM-V 4.7`（Qwen3.5 DeltaNet 混合架构）、`LiquidAI LFM2.5-VL-450M`（ShortConv 混合架构）、`SmolVLM2-500M`（Idefics3）** 四大不同体系的端侧多模态架构，接入商业 iOS App 后的**最终真机二进制净增量仅 `+319.2 KB`**，包含实时相机 HUD + 离线票据 JSON OCR + 30 秒硬件跑分海报的完整 SwiftUI 展示 App 剥离后也仅 **`745 KB`**；Android `arm64-v8a` 打包 `.aar` 仅 **`299.5 KB`**（16KB 页对齐，剥离后 `.so` 仅 `691.8 KB`，零 `libvulkan.so` 强依赖）。

---

## 核心技术特性

1. **双端外科手术级超小体积（iOS `+319.2 KB` / Android AAR `299.5 KB` / 完整 iOS App `745 KB`）**：
   彻底剔除 180 MB 级通用 `onnxruntime` 与数十种无关桌面架构，采用模块化 C++20 核心 + 分目录混合优化（`-Oz`/`-O3`）+ 外置 `.dSYM` 分离：3 切片通用 `PocketRT.xcframework` 仅 **2.82 MB**（相比 ~369 MB 传统组合缩小 **131 倍**）；Android `arm64-v8a` 原生 JNI `libpocketrt_jni.so`（含 14 枚内嵌 Vulkan 1.1 SPIR-V 着色器与全模型层融合图，无第三方 `.so` 依赖，严格满足 Android 15/16+ 16KB ELF 页对齐）仅 **`691.8 KB`**，打包 AAR 仅 **`299.5 KB`**。
2. **4GB 老机型 iPhone 13「四大血统 VLM + 16 核 ANE + 16K–32K 按需分页长上下文」实测**：
   通过匿名 `mmap` 16KB 页对齐按需分页 KV + `MADV_FREE_REUSABLE` 内存回收 + 按模型 `bytes_per_tok` 自适应上下文，已在物理 4GB iPhone 13 上将短对话脏内存直接再砍 **35%–46%**，同时把上下文扩大 **2×–16×**（全程严格 **0 次 decode 堆分配**、100% 合法小票 JSON）：
   - **`LiquidAI/LFM2.5-VL-450M`**（自动 **`16K` 上下文** `Q8_0`）：ANE 视觉 **`84–88 ms`**，看图问答 **`107.5 tok/s`** · JSON **`141.6 eff tok/s`**，脏内存峰值直降至 **`47.6 MB`**；
   - **`HuggingFaceTB/SmolVLM2-500M`**（自动 **`4K` 上下文** `Q8_0`）：ANE 视觉 **`83.6 ms`**，看图问答 **`73.1 tok/s`** · JSON **`100.8 eff tok/s`**，脏内存峰值直降至 **`33.4 MB`**；
   - **`openbmb/MiniCPM-V-4.7-1B`**（自动 **`16K` `Q8_0` / `32K` `Q4_0`**）：在 4GB iPhone 13 上实测 **`32,768` 上下文 + `3,577` token 长日志大海捞针精准命中**（`117 tok/s` Prefill / `37.8–42.0 tok/s` Decode，峰值脏内存 `89.6 MB` → `trim` 后立刻回落至 `77.6 MB`）；
   - **`Qwen/Qwen3-VL-2B-Instruct`**（`1.83 GB` mmap，自动 **`4K` `Q4_0` KV**）：ANE 视觉 **`143.8–168.4 ms`**，脏内存峰值仅 **`74.2 MB / 350 MB`**（比之前 `115.6 MB` 再降 36%！）。
3. **无损 `M=4` 投机解码引擎（零额外权重、可扩展 `DraftProvider`）**：
   内置 64 KB 固定环表 `PromptLookupDraftProvider`（未来直接插 DSpark / EAGLE-3 特征投机头）+ 纯向量 `vpaddq_s32 + vfmaq_f32` `4-M` `SDOT` 内核与 16 行 Cache-Line 缓冲，贪心 **100% 比特级无损一致**、采样严格保持目标分布，0 堆分配：
   - **4GB iPhone 13（2 颗大核 A15）**：`LFM2.5-VL` `91.4 → 118.4 tok/s`（**`1.30×`**，`63 → 19` 步）、`MiniCPM-V-4.7` `29.6 → 36.2 tok/s`（**`1.22×`**，`36/36` 接受）、`Qwen2.5-0.5B` `72.2 → 85.9 tok/s`（**`1.19×`**，`46/46` 接受）；
   - **Apple M5 Max（`64K` 自动上下文）**：`Qwen2.5-0.5B` **`375.3 tok/s`（`1.71×`）**、`LFM2.5-VL` **`623.5 tok/s`（`1.66×`）**、`MiniCPM-V-4.7` **`231.8 tok/s`（`1.40×`）**。
4. **安卓真机双 GPU 架构实测（高通 Adreno 740 + ARM Mali-G52，不锁旗舰 NPU！）**：
   - **小米红米 K70（骁龙 8 Gen 2 / `SM8550` / Adreno 740 / Android 16）**：14 枚 Vulkan SPIR-V 算子全过 Oracle（`cos=1.000000`），`Q4_0` 16-op Vulkan 硬件带宽翻倍（`2.10×`），Vulkan 单 `VkCommandBuffer` 层融合 Jump-Ahead 提速 **`3.24×`**，运行时 `AT_HWCAP` `DotProd` + 大小核绑核达 **`1,433.8 tok/s`**（`1.41×`），Dirty RAM **`17.2 MB`**；
   - **RK3568（4×A55 / Mali-G52 / 3.4GB / Android 11）**：Vulkan `1080p NV12 → 448×448` + 1024 块 FNV-1a 哈希提速至 **`8.31 ms/frame`（`8.63×`）**，Dirty RAM **`17.1 MB`**。
5. **生产级稳定性防护、真增量多轮对话 & `745 KB` iOS SwiftUI Showcase App（[`apps/ios-showcase/`](../apps/ios-showcase/)）**：
   **100% 零网络纯净运行时**（官方验证模型直链与国内镜像统一收录在 [`docs/MODELS.md`](MODELS.md)）+ **真增量多轮对话（`continue_conversation`，零重算历史 KV）** + 可控 **Attention-Sink 滑动窗口** + **`Q4_0` KV** + **`prt_session_cancel()` 原子中断** + **超大图片（`4096×3072+`）安全降采样** + **Android `onTrimMemory` 触发 `MADV_DONTNEED` 主动还页** + **20 轮零污染会话隔离**；内置完整可运行的飞行模式实时相机 HUD、离线票据 JSON OCR 与 30 秒 Roofline 跑分海报 App。

---

## 本地一键验证与体积审计

```bash
# 1. 运行九项数值对拍、长上下文按需分页、无损投机解码与增量多轮对话测试 + 硬件带宽跑分 + Swift XCTest：
./scripts/run_tests_and_bench.sh

# 2. 交叉编译三端通用 PocketRT.xcframework 并执行 iOS arm64 真机净增量审计：
./scripts/build_xcframework.sh
./scripts/audit_binary_size.sh

# 3. 将任意支持的视觉 mmproj（MiniCPM-V-4.7 / Qwen3-VL / LFM2.5-VL / SmolVLM2）一键导出编译为 Apple 16 核 ANE .mlmodelc：
python3 tools/export_coreml_ane.py --mmproj mmproj.gguf --out Vision_ANE.mlpackage --quant lut8 --compile

# 4. 一键编译安装 745 KB SwiftUI 真机展示 App（飞行模式实时相机 HUD / 离线票据 JSON / 30秒跑分海报）到 USB 连接的 iPhone：
./scripts/run_showcase_ios.sh <DEVICE_UDID>

# 5. 一键在 USB 连接的 iPhone 真机（如 4GB iPhone 13）上运行 7 模型 / 4 家族 VLM 自动化硬件门禁实测：
./scripts/run_on_iphone.sh <DEVICE_UDID>

# 6. 交叉编译 Android arm64-v8a（14 枚内嵌 Vulkan 1.1 SPIR-V + 运行时 AT_HWCAP DotProd + 16KB 对齐 AAR）并在安卓真机实测：
./scripts/build_android_aar.sh
./scripts/run_on_android.sh --models-dir <GGUF模型目录>
```

详细实测数据见 [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md)，协作与 PR 规范见 [../CONTRIBUTING.md](../CONTRIBUTING.md)。
