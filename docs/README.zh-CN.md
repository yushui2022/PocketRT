<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/pocketrt-logo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/pocketrt-logo-light.svg">
  <img src="assets/pocketrt-logo-light.svg" width="290" alt="PocketRT">
</picture>

### 面向 iOS 与 Android 的轻量级 C++20 多模态与结构化 JSON 推理运行时

<p>
  <a href="../LICENSE"><img src="https://img.shields.io/badge/开源协议-MIT-16a34a?style=flat-square" alt="MIT"></a>
  <a href="https://github.com/yushui2022/PocketRT/releases/latest"><img src="https://img.shields.io/badge/Releases-v0.2.0_(APK_%7C_IPA_%7C_SDK)-2563eb?style=flat-square" alt="Releases"></a>
  <a href="BENCHMARK_REPORT.md"><img src="https://img.shields.io/badge/iOS_arm64_增量-+464.6_KB-b04322?style=flat-square" alt="iOS 增量"></a>
  <a href="BENCHMARK_REPORT.md"><img src="https://img.shields.io/badge/Android_AAR-423_KB-0d9488?style=flat-square" alt="Android AAR"></a>
  <img src="https://img.shields.io/badge/Oracle_校验-18%2F18_PASS-16a34a?style=flat-square" alt="18/18 PASS">
  <img src="https://img.shields.io/badge/平台-iOS_16%2B_%7C_Android_8%2B_%7C_macOS_%7C_Linux_%7C_Python-475569?style=flat-square" alt="支持平台">
</p>

<p>
  <a href="../README.md">English</a> · <strong>简体中文</strong>
</p>

<p>
  <a href="https://github.com/yushui2022/PocketRT/releases/latest"><strong>下载 APK / IPA / SDK</strong></a> ·
  <a href="#与-llamacpp-同场实测4gb-iphone-13">同场对比 llama.cpp</a> ·
  <a href="#核心能力">核心能力</a> ·
  <a href="MODELS.md">官方模型清单</a> ·
  <a href="#本地构建展示-app-与复现测试">构建与真机实测</a> ·
  <a href="BENCHMARK_REPORT.md">完整测试报告</a>
</p>

</div>

---

**PocketRT** 是一个独立编写（非 `llama.cpp` fork）、纯 MIT 协议的 C++20 跨平台推理运行时与多语言原生 SDK（`Swift Package` + `Android AAR` + 零依赖 `Python ctypes`），专门用于在生产级 iOS / macOS / Android 与桌面端应用内直接嵌入 **0.5B–4B 多模态视觉模型、主流开源大模型与端侧 RAG 语义向量**（`Qwen3-VL`、`MiniCPM-V 4.7`、`LiquidAI LFM2.5-VL`、`SmolVLM2`、`Qwen2.5/3`、`Llama-3.2`、`Gemma-2/3`、`Phi-3.5/4-mini`、`Mistral/Ministral`、`DeepSeek-R1-Distill`、`Qwen3-Embedding`）以及 **35B-A3B 稀疏 MoE 大模型**（`Qwen4-35B-A3B` `qwen4exp`、`Qwen3.5-35B-A3B` `qwen35moe`），并在 **4GB 内存老机型（如 iPhone 13）** 上稳定运行。

全部能力收口在单一稳定 C ABI（[`core/include/pocket_rt.h`](../core/include/pocket_rt.h)）之后，融合了 **极小二进制净增量（zlib 压缩 MSL 后 iOS `+464.6 KB` / Android AAR `425 KB` / Android 完整 Showcase APK `1.1 MB`）**、**全模型并发 Apple Metal（LLM + 四家族整图 Metal ViT + Qwen4 `blk.40` 原生 MTP 投机解码 `+42.6%` 与 128K QSA 稀疏注意力）& Adreno/Mali Vulkan 统一计算图**、**运行时 `ARMv8.6/v9 8×8 BFMMLA`（`365 GFLOPS`）+ 4 行 `SDOT` + 2-Barrier `Q2_K`/`Q3_K` CPU MoE**（16GB 安卓手机真机实跑 35B-A3B！）、**零阻塞异步 16 核 ANE 视觉卸载**、以及 **Jump-Ahead 强约束 JSON 提取**，核心 SDK 运行时 100% 零网络请求。

---

## 与 `llama.cpp` 同场实测（4GB iPhone 13 & Apple M5 Max）

以下数据全部在同一台物理 **4GB iPhone 13（`iPhone14,5`，Apple A15，iOS 27.2.1）** 与 **Apple M5 Max (64 GB)** 上用相同官方 GGUF 文件（`n_ctx=2048`）、相同 Mach `task_vm_info` 接口实测获得。对比基线 **`llama.cpp v1.2.0`** 为 `Release` 构建，全开 Metal 内嵌着色器、Accelerate、`libmtmd`，并在 Prefill/Decode 后显式调用 **`llama_synchronize(ctx)`** 确保 GPU 计时完全同步对等。

> **内存口径说明**：**脏内存（`phys_footprint`）** 是 iOS Jetsam 判定是否杀进程的内核指标，不含只读 `mmap` 映射且可被系统随时回收的权重页；**总常驻内存（`resident_size` / Total RSS）** 同时计入脏内存与当前已读入内存的干净 `mmap` 权重页。下表同时列出各项口径。

### 物理 4GB iPhone 13（`iPhone14,5`，Apple A15）

| 实测任务（同一份 GGUF 文件） | 引擎 / 后端模式 | 冷加载 | 视觉编码 | 热 Prefill | Decode 速度 | 脏内存 (`phys_footprint`) | 总 RSS (`resident_size`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **iOS `arm64` 链接后二进制增量** *(dead-strip)* | `llama.cpp` (LLM + `mtmd`) | — | — | — | — | **`+11.72 MB`** *(仅 LLM 为 +10.55 MB)* | — |
| | **PocketRT** (LLM + 四家族 VLM + Metal + ANE) | — | — | — | — | **`+415.8 KB`（小 `28.9×`）** | — |
| **`Qwen2.5-0.5B Q4_0`** · 纯文本问答 | `llama.cpp` Metal (`ngl=99`) | `720 ms` | — | **`49.4 ms`** | `52.5 tok/s` | `101.5 MB` | `520.5 MB` |
| | **PocketRT** (统一 Metal 图) | `103–891 ms` | — | `51.8 ms` | **`78.7 tok/s`** *(`1.50×`)* | **`31.6 MB`** | **`68.0 MB`** |
| **`Qwen2.5-0.5B Q4_0`** · 小票强约束 JSON | `llama.cpp` Metal + GBNF | `147 ms` | — | `131.8 ms` | `24.2 tok/s` | `74.2 MB` | `543.6 MB` |
| | **PocketRT** (Metal + Jump-Ahead) | **`104 ms`** | — | **`127.5 ms`** | **`95.4 eff tok/s`** *(`3.94×`)* | **`24.8 MB`** | **`64.9 MB`** |
| **`LFM2.5-VL-450M Q4_0`** · 小票识图 (`448×448`) | `llama.cpp` Metal (`ngl=99`) | `605 ms` | `228.1 ms` | **`158.7 ms`** | `94.8 tok/s` | `254.1 MB` | `529.2 MB` |
| | **PocketRT** (Metal + 异步 16 核 ANE) | **`219 ms`** | **`112.3 ms`** | `295.5 ms` | **`110.6 tok/s`** *(`1.17×`)* | **`68.9 MB`** | **`346.4 MB`** |
| **`MiniCPM-V-4.7-1B Q4_0`** · 小票识图 (`448×448`) | `llama.cpp` Metal (`ngl=99`) | `3,367 ms` | `1,005.7 ms` | `293.7 ms` | `37.9 tok/s` | `1,242.2 MB` | `1,579.8 MB` |
| | **PocketRT** (Metal + 异步 16 核 ANE) | **`165 ms`** *(`20.4×`)* | **`152.4 ms`** *(热态 ANE)* | **`253.2 ms`** | **`42.2 tok/s`** *(`1.11×`)* | **`153.5 MB`** *(`8.1×`)* | **`1,100.4 MB`** |
| **`Qwen3-VL-2B Q4_K_M`** · 小票识图 (`Q4_0` KV) | `llama.cpp` Metal (`ngl=99`) | **`SIGKILL`** | *Jetsam 杀进程* | *加载阶段 OOM* | *OOM* | *超出 4GB Jetsam 上限* | — |
| | **PocketRT** (Metal + 异步 16 核 ANE) | **`105 ms`** | **`176.0 ms`** *(热态 ANE)* | `2,094.1 ms` | **`15.1–17.8 tok/s`** | **`114.3 MB`** | `603.1 MB` |

### Apple M5 Max（64 GB 统一内存，严格同步 Metal 实测）

| 官方 GGUF（纯文本 / 识图 VLM） | `llama.cpp v1.2.0` Metal（Prefill · Decode · 脏内存） | **PocketRT 统一 Metal 图**（Prefill · Decode · 脏内存） | 速度与内存优势 |
| :--- | :---: | :---: | :---: |
| **`Qwen2.5-0.5B Q4_0`** (文本) | `8.5 ms` · `542.4 tok/s` · `266.1 MB` | **`7.5 ms`** · **`730.4 tok/s`** · **`197.2 MB`** | **`1.35×` 解码 · `-69 MB`** |
| **`Qwen2.5-0.5B Q4_0`** (强约束 JSON) | `16.5 ms` · `103.6 tok/s` · `288.9 MB` | **`9.9 ms`** · **`871.6 eff tok/s`** · **`195.5 MB`** | **`8.41×` JSON 解码** |
| **`LFM2.5-VL-450M Q4_0`** (文本 / VLM) | `6.2 ms` · `816.9 / 819.2 tok/s` · `451.5 MB` | **`5.0 ms`** · **`1,157.1 / 1,027.1 tok/s`** · **`240.3 MB`** | **`1.42×` 解码 · `1.88×` 省内存** |
| **`MiniCPM-V-4.7-1B Q4_0`** (文本 / VLM) | `12.2 / 23.2 ms` · `399.3 / 396.4 tok/s` · `1,589 MB` | **`8.9 / 17.0 ms`** · **`510.5 / 499.1 tok/s`** · **`335.6 MB`** | **`1.28×` 解码 · `4.73×` 省内存** |
| **`Qwen3-VL-2B Q4_K_M`** (文本 / VLM) | `18.6 ms` · `292.9 / 252.8* tok/s` · `1,391 MB` | **`16.0 ms`** · **`328.5 / 291.7 tok/s`** · **`286.2 MB`** | **`1.12×–1.15×` · `4.86×` 省内存** |
| **`Qwen4-35B-A3B Q4_0`** (`32.17 GB` 稀疏 MoE，QSA 32K + `blk.40` 原生 MTP) | `97.73 tok/s` (`llama.cpp` 同机基线) | **`642–838 tok/s`** Prefill · **`149.9 tok/s`** MTP `K=1`（中文 `122.0`） · **`212.4 eff tok/s`** JSON · **`417–468 MB`** 脏内存 | **超 `llama.cpp` `+53.3%` · `12.8K` 大海捞针全中 · `0` 堆分配** |
| **`Qwen3.5-35B-A3B Q2_K`** (`13.51 GB` 稀疏 MoE) | *— (PocketRT `Q2_K` Metal + 2-Barrier 安卓 CPU MoE)* | **M5 Max**: **`136.4 tok/s`**（JSON `194.1`） · **红米 K70 (16GB 安卓)**: **`7.49–9.40 tok/s`** · **`137.8 MB`** 脏内存 | **16GB 手机真机直跑 35B MoE · `0` 堆分配** |

*\*`llama.cpp` 同规格 Q8_0 KV 识图解码为 `252.8 tok/s`（FP16 KV 为 `290.7 tok/s`，占 `1,391 MB`）；PocketRT Q4_0 KV 达 `291.7 tok/s`，仅占 `285.6 MB`。*

**坦诚取舍（各自适合的场景）：**
- **适合选 PocketRT 的场景**：把 0.5B–2B 视觉或 JSON 提取（乃至 35B-A3B 稀疏 MoE）直接嵌入对包体与内存敏感的商业 App——iOS 二进制小 `25.8×`（`+464.6 KB`），`MAP_SHARED` 零脏页 Metal 让多模态脏内存低 `3×–8×`（4GB iPhone 13 能全 GPU 稳跑 2B VLM 而 `llama.cpp` 直接 `SIGKILL`），Apple Silicon Metal 解码在 iPhone 13 与 M5 Max 上全线领先 `1.12×–1.50×`（`Qwen4-35B-A3B` 开启原生 `blk.40` MTP 达 **`149.9 tok/s`，快过 `llama.cpp` `+53.3%`**），四家族整图 Metal ViT 达 `78–146 ms`（较 CPU AMX 提速 `2.0×–2.94×`），强约束 JSON 提取快 `3.9×–8.4×`，异步 16 核 ANE 冷加载仅 `105–219 ms`，支持 32K 按需分页与 QSA 稀疏长上下文且 decode 严格 0 堆分配。
- **适合选 `llama.cpp` 的场景**：桌面级超快 Metal GPU 视觉编码（M5 Max 上 `9–27 ms` vs PocketRT ANE `45–97 ms` / 整图 Metal ViT `78–146 ms`）、超长 `M > 200` 图像 token 序列 Prefill（`LFM2.5-VL`/`Qwen3-VL-2B`），或需要覆盖 100+ 模型架构与服务端并发。

> Apple M5 Max 同场对比、四家族整图 Metal ViT 矩阵、Qwen4 `blk.40` MTP（`149.9 tok/s`）+ 32K QSA 长上下文大海捞针（`3K/6.7K/12.8K`）、以及安卓真机 35B-A3B `Q2_K`（**红米 K70 `SM8550` 16GB HyperOS**：`7.49–9.40 tok/s`、`137.8 MB` 脏内存）与四家族 VLM 实测详见 [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md)。本地可用 [`scripts/bench_vs_llamacpp.sh`](../scripts/bench_vs_llamacpp.sh) 一键复现。

---

## 核心能力

- **移动端三层正交 KV Cache 架构（「4 + 1 + 3」黄金组合）—— 真模型实测突破 98K–128K 长上下文**：
  - **底座（路线 4：128K 按需分页内存 + 自动 YaRN RoPE + `hd=256` Flash-Prefill）**：16KB 页对齐匿名 `mmap` KV 池（虚存直达 128K，写入前 0 物理内存缺页），原生解析 GGUF `rope.scaling.*` 并在超出原生训练长度时自动启用 **YaRN NTK-by-parts RoPE**（含 `mscale^2` 注意力缩放——真模型 `Qwen3-0.6B` **`48K`（`46,555` tok）越过 `40,960` 原生上限仍 100% 大海捞针命中**）；全覆盖 `hd=64/128/256` FP32-SRAM Metal Flash-Prefill（`MiniCPM-V-4.7` **`32K` `1,906 tok/s`** / **`98K` `774 tok/s`**；`Qwen4-35B-A3B` **`64K` QSA `610 tok/s`**），接入 iOS/Android 内存告警主动 `madvise` 还页。
  - **压缩层（路线 1：架构自适应 `Turbo3` 3.5-bit 与非对称 `K8V3` 6.0-bit KV 量化）**：确定性随机 Walsh-Hadamard 正交旋转（RHT）+ 闭式最小二乘最优缩放因子重拟合。`PRT_KV_QUANT_AUTO` 按模型架构智能选型——混合架构模型（`MiniCPM-V-4.7` 98K 仅占 `270.9 MB` KV、`Qwen4-35B` 64K 仅占 `362.9 MB` KV，大海捞针全中）自动启用对称 **`Turbo3`**（`14 B / 32`，较 `Q8_0` 省 **-58.8%**、较 FP16 省 **-78.1%**）；稠密 24–28 层模型（`Qwen3` / `Qwen2.5` / `Qwen3-VL`）自动启用非对称 **`K8V3`**（`K=Q8_0 [34 B] + V=Turbo3 [14 B]`，较 `Q8_0` 省 **-29.4%**、较 FP16 省 **-62.5%**），彻底消除 `max|K|=518.4` 离群值导致的 Softmax 塌陷。全链路打通 Metal SIMD-32 原生 Shader 与精确 FP32 质心 Arm64 NEON 加速核（`Ref == NEON == Metal` 逐比特一致，Decode 0 堆分配）。
  - **复用层（路线 3：`.kvsnap` 持久化快照 + 自动最长公共前缀 LCP 复用）**：仅落盘有效区间的原子 `.kvsnap` 快照（`PKVS` v2，带 64-bit 模型指纹与 FNV-1a 防篡改校验；8K–32K `MiniCPM-V-4.7` 恢复仅 `54–121 ms`），结合自动 LCP 前缀缓存命中（真实 8K `Qwen3-0.6B` Prefill 从 `4,457.7 ms` 降至 `43.8 ms`，提速 **`101.9×`**），已接入 `pocketrt-serve`（`--kv auto|q8|q4|t3|k8v3`）与双端 Showcase App（支持 `Context: Auto / 8K / 32K / 128K` 一键切换）。
- **芯片原厂异构底座**：Apple Metal、Accelerate AMX、CoreML 16 核 ANE、运行时 `FEAT_DotProd` / `AT_HWCAP` 4 行 Arm64 `SDOT` 与 `AT_HWCAP2` `ARMv8.6/v9 8×8 BFMMLA`（`365 GFLOPS`）、24 枚内嵌 Vulkan 1.1+ SPIR-V 着色器（`dlopen` 动态加载，无 `libvulkan.so` 硬依赖，覆盖 Dense / `LFM2.5` / `Qwen3-VL` `Q4_K`/`Q6_K`/`Q4_0 KV`/`3D IMRoPE`），以及可选高通 QNN Hexagon HTP 插件。
- **通用开源 GGUF 生态、自动对话模板与端侧 RAG 向量提取**：
  - **主流开源架构全覆盖**：原生零拷贝支持 `Qwen2.5/3/3.5/4`、`Qwen3-VL`、`MiniCPM-V 4.7 / MiniCPM5`、`LiquidAI LFM2.5-VL`、`SmolVLM2`、**`Llama-3.2`**、**`Gemma-2 / Gemma-3`**（原生 GeGLU + 四层 RMSNorm 残差融合 + `sqrt(d)` 词嵌入缩放 + 双频段局部/全局 RoPE + Logit Softcapping）、**`Phi-3.5 / Phi-4-mini`**（零拷贝 `attn_qkv` 与 `ffn_up` 融合张量行切片 + 部分旋转维度 RoPE）、**`Mistral / Ministral`** 与 **`DeepSeek-R1-Distill`**。
  - **7 大家族自动对话模板与多语言 SDK 对齐（`prt_session_chat`）**：直接从 GGUF 元数据自动识别 `ChatML`、`Llama-3`、`Gemma`、`Phi-3/4`、`Mistral`、`DeepSeek-R1`、`SmolVLM2` 模板与 `enable_thinking` 思考开关，多轮对话自动触发 O(1) LCP 前缀 KV 复用；全面对齐 Swift `async/await` + `AsyncThrowingStream`、Kotlin `Flow` 流式接口与零依赖 Python SDK（[`sdk-python/pocketrt.py`](../sdk-python/pocketrt.py)）。
  - **端侧语义向量与本地知识库 RAG（`prt_session_embed_text`）**：在 Metal / Arm64 NEON / Vulkan 上直接提取 L2 归一化 FP32 稠密向量（支持 `AUTO / MEAN / CLS / LAST` 池化与 `prt_cosine_similarity`），并在 `pocketrt-serve` 中原生提供 OpenAI 兼容 `POST /v1/embeddings` 接口。
- **强约束结构化 JSON 与工具调用**：Jump-Ahead 压缩状态机跳过确定性 JSON 语法字面量，并配合稀疏 LM Head（`matvec_rows`）仅计算合法候选词行，100% 输出合法 `Swift Codable` / `Kotlin Serializable` / Python `dict` 结构。
- **生产级安全加固与零网络核心**：抗恶意畸形 GGUF 越界/OOM/递归栈溢出防护、Attention-Sink 滑动窗口、`cancel()` 原子中断、超大图片安全降采样；核心 SDK（`core/` 与 `backends/`）严格零网络请求，可选本地 OpenAI 兼容 API（`127.0.0.1:8080`，支持 JSON 与 SSE 流式）严格隔离在 Showcase App 层（`apps/`）。官方模型直链与镜像见 [MODELS.md](MODELS.md)。

---

## 本地构建、展示 App 与复现测试

```bash
# 1. 运行 18 项数值对拍测试（含 128K 按需分页 Turbo3/K8V3 + Auto-YaRN RoPE、.kvsnap、自动 LCP 复用、通用对话模板、Gemma/Phi/Llama 架构、RAG Embeddings 与畸形 GGUF 加固）、五段式带宽跑分与 Swift XCTest：
./scripts/run_tests_and_bench.sh

# 2. 在 Mac 上一键复现 PocketRT vs. llama.cpp 同模型同场对比：
./scripts/bench_vs_llamacpp.sh --llama-src /path/to/llama.cpp --llama-build /path/to/llama.cpp/build-metal --models-dir /path/to/ggufs --image receipt.png

# 3. 编译三端通用 PocketRT.xcframework (3.64 MB) 并审计 iOS arm64 体积净增量 (+464.6 KB)：
./scripts/build_xcframework.sh && ./scripts/audit_binary_size.sh

# 4. 一键编译安装 SwiftUI 真机展示 App 到 USB iPhone（或编译 454 KB v0.2.0 无签名 IPA 用于 Release）：
./scripts/run_showcase_ios.sh <DEVICE_UDID>
./scripts/build_ios_showcase_ipa.sh

# 5. 将支持的 mmproj 导出并编译为 Apple 16 核 ANE Bundle (.mlmodelc)：
python3 tools/export_coreml_ane.py --mmproj mmproj.gguf --out Vision_ANE.mlpackage --quant lut8 --compile

# 6. 编译 Android arm64-v8a AAR（411.4 KB，16KB 页对齐）+ 993 KB 原生 Showcase APK 并跑真机 ADB 验证：
./scripts/build_android_aar.sh && ./scripts/build_android_showcase_apk.sh && ./scripts/run_on_android.sh --models-dir /path/to/ggufs

# 7. 可选独立零依赖本地 OpenAI 兼容服务端（支持 /v1/chat/completions 与 /v1/embeddings，128K + Turbo3/K8V3 + Auto-LCP，严格位于零网络核心 SDK 之外）：
./scripts/build_serve.sh
./build-host/pocketrt-serve --model models/Qwen3-0.6B-Q8_0.gguf --ctx 131072 --kv auto --port 8080 --no-think
```

更多信息见 [MODELS.md](MODELS.md)（官方模型清单）、[BENCHMARK_REPORT.md](BENCHMARK_REPORT.md)（完整报告）、[../plan.md](../plan.md)（架构设计）与 [../CONTRIBUTING.md](../CONTRIBUTING.md)（协作规范）。
