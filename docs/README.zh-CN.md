<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/pocketrt-logo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/pocketrt-logo-light.svg">
  <img src="assets/pocketrt-logo-light.svg" width="290" alt="PocketRT">
</picture>

### 面向 iOS 与 Android 的轻量级 C++20 多模态与结构化 JSON 推理运行时

<p>
  <a href="../LICENSE"><img src="https://img.shields.io/badge/开源协议-MIT-16a34a?style=flat-square" alt="MIT"></a>
  <a href="https://github.com/yushui2022/PocketRT/releases/latest"><img src="https://img.shields.io/badge/Releases-v0.3.1_(APK_%7C_IPA_%7C_SDK_%7C_Whl)-2563eb?style=flat-square" alt="Releases"></a>
  <a href="BENCHMARK_REPORT.md"><img src="https://img.shields.io/badge/iOS_arm64_增量-+609.6_KB_(门禁<800KB)-b04322?style=flat-square" alt="iOS 增量"></a>
  <a href="BENCHMARK_REPORT.md"><img src="https://img.shields.io/badge/Android_AAR-1.48_MB_(~522KB_APK)-0d9488?style=flat-square" alt="Android AAR 体积"></a>
  <a href="https://github.com/yushui2022/PocketRT/actions/workflows/ci.yml"><img src="https://github.com/yushui2022/PocketRT/actions/workflows/ci.yml/badge.svg?style=flat-square" alt="CI 状态"></a>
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

**PocketRT** 是一个独立编写（非 `llama.cpp` fork）、MIT 协议的 C++20 跨平台推理运行时与多语言 SDK（`Swift Package`、`Android Prefab-v2 AAR` 与零依赖 `Python ctypes`），用于在 iOS、macOS、Android 与桌面应用内嵌入 **0.5B–4B 多模态视觉模型、主流开源语言/向量模型**，以及闪存流式加载的 **35B-A3B 稀疏 MoE** 模型。

全部能力收口在单一 C 头文件（[`core/include/pocket_rt.h`](../core/include/pocket_rt.h)）之后，重点针对移动端内嵌的四个工程约束设计：

- **可控的宿主包体净增量**：通过分目录 `-Oz` / `-O3` 编译与 zlib 压缩内嵌着色器，iOS `arm64` 链接后 Mach-O 净增量为 **`+609.6 KB`**（[`scripts/audit_binary_size.sh`](../scripts/audit_binary_size.sh) 硬 CI 门禁已收紧至 **`< 800 KB`**），Android 压缩 APK 净增量 **`~522 KB`**（独立零依赖 Prefab-v2 AAR `1.48 MB`，满足 16KB 页对齐；Kotlin `PocketEngine` 走 `sdk-android/` 模块），架构范围聚焦于约 15 个主流端侧模型家族。
- **低 iOS Jetsam 脏内存与前向零堆分配说明**：使用只读 `O_RDONLY + MAP_SHARED` 映射 GGUF，使权重页保持干净可回收、不计入 `phys_footprint` 脏内存；配合 16KB 按需匿名分页 KV 池与预分配 `StaticArena`。Suite 38D 通过真实全局 `operator new` 拦截验证模型前向 Decode 单步 **`0` 次堆分配**；需要如实说明的是，运行时字段 `decode_heap_alloc_count` 统计的是 `DecodeNoMallocGuard` 内的 **`StaticArena` 越界次数**（并非全局 `malloc`/`new` hook），且 JSON 状态机候选选择（`select_next_value_token`）在 guard 外仍使用小型堆上临时向量。
- **受控 JSON Schema 子集与 Fail-Closed 校验**：Jump-Ahead 压缩状态机将确定性语法字面量合并为微批 Prefill，并在分叉处仅计算合法词表行（核心库 `0` 网络符号）。当前支持明确子集（`type`：`object`/`array`/`string`/`integer`/`number`/`boolean`、`properties`、`items`、`maxItems` `0..16`、`maxLength` `1..256`、`minimum`/`maximum`、字符串 `enum`、`properties` 内 `required`、`additionalProperties: false`）；遇到 `$ref`、`anyOf`/`oneOf`/`allOf`、联合 `type`、`pattern`、`uniqueItems`、`minItems > 0` 等未支持关键字会直接返回 **`PRT_ERR_SCHEMA_INVALID (-8)` 失败关闭**，不再静默忽略。
- **原生移动芯片异构后端**：Apple 端覆盖统一 Metal 计算图与异步 16 核 CoreML ANE；Android/Linux 端覆盖自研 MIT Arm64 NEON（`SDOT` / `8×8 BFMMLA`）、58 枚着色器的 Vulkan 1.1+ 计算图（覆盖全部 15 种 GGUF 量化、稀疏 MoE 与 Qwen4 HC/PLE/QSA），以及可选 `dlopen` 加载的高通 QNN Hexagon HTP 动态算子插件（`libpocketrt_qnn.so`，`377 KB`）。

---

## 与 `llama.cpp` 同场实测（4GB iPhone 13 & Apple M5 Max）

以下数据全部在同一台物理 **4GB iPhone 13（`iPhone14,5`，Apple A15，iOS 27.2.1）** 与 **Apple M5 Max (64 GB)** 上用相同官方 GGUF 文件（`n_ctx=2048`）、相同 Mach `task_vm_info` 接口实测获得。对比基线 **`llama.cpp v1.2.0`** 为 `Release` 构建，全开 Metal 内嵌着色器、Accelerate、`libmtmd`，并在 Prefill/Decode 后显式调用 **`llama_synchronize(ctx)`** 确保 GPU 计时完全同步对等。

> **内存与 JSON 吞吐口径说明**：
> - **脏内存（`phys_footprint`）** 是 iOS Jetsam 判定是否杀进程的内核指标，汇总 CPU 脏页与 Metal `IOGPU` 驱动显存账本，但不含只读 `MAP_SHARED` 映射且可被系统回收的干净 GGUF 权重页。**CPU 页表常驻内存（`task_vm_info.resident_size`）** 在 Apple XNU 内核中仅统计被 **CPU** 触发缺页映射进用户 `pmap` 的页面：由于 PocketRT 统一 Metal 图在 CPU 侧仅读取约 64 KB 的 GGUF 文件头，主干权重由 Apple GPU IOMMU 通过 `newBufferWithBytesNoCopy:` 直接零拷贝读取（不产生 CPU 页表缺页），因此在统一 Metal 模式下会出现 `phys_footprint`（含 `IOGPU` 账本）高于 `resident_size`（仅 CPU `pmap` 页）的可复现内核现象；而 `llama.cpp` 加载期在 CPU 侧扫描了权重页，故 `resident_size` 包含模型文件体积。
> - **`eff tok/s`（应用层等效 JSON 吞吐）** 包含 Jump-Ahead 状态机确定性快进的 JSON 语法 token（`总输出 token / 解码耗时`），而 **`step tok/s`** 对应实际模型前向步数的裸算子速度（`实际前向次数 / 解码耗时`）。使用 [`scripts/bench_vs_llamacpp.sh`](../scripts/bench_vs_llamacpp.sh) 可同屏对比 5 轮 **P50/P95 端到端墙钟总耗时（`ms`）、实际模型前向次数与双引擎输出 JSON 字段语义一致性断言**。

### 物理 4GB iPhone 13（`iPhone14,5`，Apple A15）

> *原始日志归档说明：目前 [`docs/benchmarks/raw/`](benchmarks/raw/) 已归档 `apple_m5_max/` 与 `honor_win_rt_sm8750/` 原始日志；下表 iPhone 13 数据为早期项目真机实测记录，原始日志尚待补抓归档。*

| 实测任务（同一份 GGUF 文件） | 引擎 / 后端模式 | 冷加载 | 视觉编码 | 热 Prefill | Decode 速度 | 脏内存 (`phys_footprint`) | CPU 映射 RSS (`resident_size`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **iOS `arm64` 链接后二进制增量** *(dead-strip)* | `llama.cpp` (LLM + `mtmd`，100+ 架构) | — | — | — | — | **`+11.72 MB`** *(仅 LLM 为 +10.55 MB)* | — |
| | **PocketRT `v0.3.1` (`main`)** (约 15 个端侧家族) | — | — | — | — | **`+609.6 KB`（小 `19.7×`）** *(v0.1 核心为 +415.8 KB)* | — |
| **`Qwen2.5-0.5B Q4_0`** · 纯文本问答 | `llama.cpp` Metal (`ngl=99`) | `720 ms` | — | **`49.4 ms`** | `52.5 tok/s` | `101.5 MB` | `520.5 MB` |
| | **PocketRT** (统一 Metal 图) | `103–891 ms` | — | `51.8 ms` | **`78.7 tok/s`** *(`1.50×`)* | **`31.6 MB`** | **`68.0 MB`** |
| **`Qwen2.5-0.5B Q4_0`** · 小票强约束 JSON | `llama.cpp` Metal + GBNF | `147 ms` | — | `131.8 ms` | `24.2 tok/s` (`1,650 ms`) | `74.2 MB` | `543.6 MB` |
| | **PocketRT** (Metal + Jump-Ahead) | **`104 ms`** | — | **`127.5 ms`** | **`598 ms`**（墙钟快 `2.76×`；含跳步语法 `95.4 eff tok/s`） | **`24.8 MB`** | **`64.9 MB`** |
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
| **`Qwen2.5-0.5B Q4_0`** (强约束 JSON) | `16.5 ms` · `415.2 ms` (`103.6 tok/s`) · `288.9 MB` | **`9.9 ms`** · **`65.4 ms`**（辅助指标 `871.6 eff tok/s`） · **`195.5 MB`** | **墙钟快 `6.35×`** *（含跳步语法 `8.41× eff`）* |
| **`LFM2.5-VL-450M Q4_0`** (文本 / VLM) | `6.2 ms` · `816.9 / 819.2 tok/s` · `451.5 MB` | **`5.0 ms`** · **`1,157.1 / 1,027.1 tok/s`** · **`240.3 MB`** | **`1.42×` 解码 · 脏内存低 `1.88×`** |
| **`MiniCPM-V-4.7-1B Q4_0`** (文本 / VLM) | `12.2 / 23.2 ms` · `399.3 / 396.4 tok/s` · `1,589 MB` | **`8.9 / 17.0 ms`** · **`510.5 / 499.1 tok/s`** · **`335.6 MB`** | **`1.28×` 解码 · 脏内存低 `4.73×`** |
| **`Qwen3-VL-2B Q4_K_M`** (文本 / VLM) | `18.6 ms` · `292.9 / 252.8* tok/s` · `1,391 MB` | **`16.0 ms`** · **`328.5 / 291.7 tok/s`** · **`286.2 MB`** | **`1.12×–1.15×` · 脏内存低 `4.86×`** |
| **`Qwen4-35B-A3B Q4_0`** (`32.17 GB` 稀疏 MoE，QSA 32K) | `97.73 tok/s`（`M=1`，上游对照未启用 `blk.40` MTP） | **`105.1 tok/s`**（同口径 `M=1`） · **`149.9 tok/s`**（开启 `blk.40` MTP `K=1`，中文 `122.0`） · **`438.6 MB`** 脏内存 | **同口径 `M=1` `+7.5%` · 开启原生 MTP `+53.3%`** |
| **`Qwen3.5-35B-A3B Q2_K`** (`bartowski` `13.51 GB` 稀疏 MoE) | *— (PocketRT `Q2_K` Metal + 2-Barrier 安卓 CPU MoE)* | **M5 Max**: **`136.4 tok/s`**（JSON `194.1 eff`） · **红米 K70 (16GB 安卓)**: **`7.49–9.40 tok/s`** · **`137.8 MB`** 脏内存 | **16GB 手机闪存流式跑 35B MoE · `0` 堆分配** |

*\*`llama.cpp` 同规格 Q8_0 KV 识图解码为 `252.8 tok/s`（FP16 KV 为 `290.7 tok/s`，占 `1,391 MB`）；PocketRT Q4_0 KV 达 `291.7 tok/s`，仅占 `285.6 MB`。*

**坦诚取舍（各自适合的场景）：**
- **适合评估 PocketRT 的场景**：需要将约 15 个主流端侧 VLM/LLM 家族嵌入对包体与内存敏感的移动 App——iOS `arm64` 链接净增量 **`+609.6 KB`**（较支持 100+ 架构的 `llama.cpp + mtmd` 小 `19.7×`，源于聚焦端侧架构），`MAP_SHARED` 零脏页 Metal 使多模态 `phys_footprint` 脏内存低 `3×–8×`（4GB iPhone 13 可稳跑 `Qwen3-VL-2B`，同场景 `llama.cpp` Metal 触发 `SIGKILL`），单步 Metal 解码快 `1.12×–1.50×`（`Qwen4-35B-A3B` 同口径 `M=1` 快 `+7.5%`，开启 GGUF 内置 `blk.40` MTP 后达 `149.9 tok/s`），强约束 JSON 端到端解码墙钟耗时缩短 `2.76×–6.35×`（辅助指标 `3.94×–8.41× eff tok/s` 含跳步语法），整 Tile Metal ViT 达 `25.2–64.4 ms` 且前向 Decode 经真实 `operator new` 插桩验证为 `0` 堆分配。
- **适合优先选 `llama.cpp` 的场景**：需要经过长期大规模生产验证的成熟社区底座、覆盖 100+ 模型架构与语音/扩散模型、桌面大核 GPU 极限 ViT 吞吐（M5 Max 上 `9–27 ms` vs PocketRT Metal ViT `25.2–64.4 ms` / ANE `45–97 ms`）、超长 `M > 200` 图像序列 Prefill，或服务端高并发连续批处理。

> Apple M5 Max 同场对比、四家族整图 Metal ViT 矩阵、Qwen4 `blk.40` MTP（`149.9 tok/s`）+ 32K QSA 长上下文大海捞针（`3K/6.7K/12.8K`）、**荣耀 WIN RT 骁龙 8 Elite（`SM8750` / Adreno 830 / Hexagon HTP v79，Android 17）第二阶段真机实测**：**`38/38` Oracle 全绿**、免闭源头文件 `libpocketrt_qnn.so`（`523 KB`）实测 **Hexagon HTP v79 `Q4_K` NEON 直解 `0.187 ms` 与 `POCKETRT_QNN_W8A16=1`**（行分块 `Gate+Up` 融合 `1.029 ms` 较 FP16 快 `3.94×`，`Qwen2.5-0.5B Q4_K_M` Prefill `+16.6%` / `Qwen3-0.6B` `+19.7%`、ION 驱逐 `-32.5%`）、**Adreno 830 整 Tile 1-CmdBuf Vulkan ViT + GPU 端直接 Argmax**（`LFM2.5-VL` 视觉编码 **`623.5 ms`**、纯文本 **`143.1 tok/s`**、VLM **`104.8 tok/s`** / `240.9 eff` JSON；**`MiniCPM-V 4.7` Vulkan DeltaNet GPU `49.2 tok/s` / `101.4 eff` JSON**、`Qwen3-0.6B` **`53.6 tok/s`**、`Qwen3-VL-2B` **`24.8 tok/s`**）、Adreno 830 `65.74 GB/s` 硬件带宽与 `0.520 ms` 1080p NV12 预处理、15 分钟拔线热衰减/功耗实测（`6.29 W`、`40.0/74.3°C`、`55.4 MB` 脏内存）及[完整原始日志归档](benchmarks/raw/honor_win_rt_sm8750/)，以及**红米 K70（`SM8550` 16GB）35B-A3B `Q2_K`（`7.49–9.40 tok/s`）**详见 [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md)。本地可用 [`scripts/bench_vs_llamacpp.sh`](../scripts/bench_vs_llamacpp.sh) 一键复现。

---

## 核心能力

- **三部分正交 KV Cache 架构（按需分页 · 量化/稀疏/共享 · 持久化）—— 合成/捞针实测覆盖 98K–128K 长上下文**：
  - **底座（128K 按需分页内存 + 自动 YaRN RoPE + `hd=256` Flash-Prefill）**：16KB 页对齐匿名 `mmap` KV 池（虚存直达 128K，写入前 0 物理内存缺页），原生解析 GGUF `rope.scaling.*` 并在超出原生训练长度时自动启用 **YaRN NTK-by-parts RoPE**（含 `mscale^2` 注意力缩放——真模型 `Qwen3-0.6B` **`48K`（`46,555` tok）越过 `40,960` 原生上限仍 100% 大海捞针命中**）；全覆盖 `hd=64/128/256` FP32-SRAM Metal Flash-Prefill（`MiniCPM-V-4.7` **`32K` `1,906 tok/s`** / **`98K` `774 tok/s`**；`Qwen4-35B-A3B` **`64K` QSA `610 tok/s`**），接入 iOS/Android 内存告警主动 `madvise` 还页。
  - **压缩与稀疏层（`Turbo3`、`K8V3`、`TURBO3_2ZONE` 与 MIT *Quest*）**：确定性随机 Walsh-Hadamard 正交旋转（RHT）+ 闭式最小二乘最优缩放因子重拟合。`PRT_KV_QUANT_AUTO` 按模型架构智能选型——混合架构模型（`MiniCPM-V-4.7` 98K 仅占 `270.9 MB` KV、`Qwen4-35B` 64K 仅占 `362.9 MB` KV，大海捞针全中）自动启用对称 **`Turbo3`**（`14 B / 32`，较 `Q8_0` 省 **-58.8%**、较 FP16 省 **-78.1%**）；稠密 24–28 层模型自动启用非对称 **`K8V3`**（`K=Q8_0 + V=Turbo3`，较 FP16 省 **-62.5%**）。**`PRT_KV_QUANT_TURBO3_2ZONE`** 免训练双区架构将常驻芯片 SLC 的无损 `FP16` 热窗口环形缓冲 + 非连续 `FP16` **多区间钉住池**（`prt_session_pin_span` 及 `<tools>...</tools>` 自动无损钉住）与远端 `3.50 bpe` `Turbo3` 池做严格无交集双区 Online-Softmax `LSE` 合并（局部与工具注意力误差降低 **`9,732×`**），并内置免训练 **MIT *Quest* 16-Token 页级外向舍入 `FP16` `[k_min, k_max]` 包围盒稀疏索引**（远端剪枝 `7.3×` 仍保持 `cos = 0.999722`）。
  - **跨层共享与紧凑稀疏索引（原生 `LastKV` `N → 1L` 共享 Donor + MFlashKV 紧凑 QSA Indexer）**：原生零拷贝支持 `LastKV` GGUF（`<arch>.lastkv.*` + `FP16` `blk.<il>.lastkv.*`，内置 5 组参考对齐测试误差 `< 1e-5`；传入 `LASTKV_GOLDEN_DIR` 可直接对拍上游 `.safetensors` 导出）。支持将 `N → 1L` 跨层共享（`Qwen3.5` `8L → 1L`、`Qwen4-35B-A3B` `10L → 1L`）与 **`Turbo3` 3.5-bit** 正交叠加，使 `Qwen4-35B-A3B` 128K 全局 KV 从 `2.50 GB`（FP16）直降至 **`~56 MB`**；吸收 MiniMax **MFlashKV** 思路，将 Qwen4 QSA Indexer 升级为 `512` 槽位环形尾部 + `FP16` 压缩池，使 128K 10 层 QSA 内存从 `800.0 MiB` 直降至 **`82.50 MiB`（`-89.7%`）**，叠加 `LastKV` 单池共享后仅需 **`8.25 MiB`（`-99.0%`）**！
  - **闪存流式稀疏 MoE 引擎（专家分桶批处理 Grouped GEMM + 无锁异步 `L → L+1` LES 前瞻预取 + 全局 Exact-LRU + 16KB 页对齐与 `LCO-*` 零拷贝兼容）**：零堆分配 `StaticArena` 计数排序 **Expert-Major Grouped GEMM**（`M > 1` Prefill 与投机/MTP 批校验将单专家内存/闪存重复扫描压缩为 1 次，电梯升序扫描，与 `M = 1` 逐比特 `0.00e+00` 对齐），零脏内存休眠式 SPSC I/O 线程驱动 **`L → L+1` 单调门控前瞻预取（命中率 `93.1%`，耗时 `~4 µs`/层）** 与跨层统一全局 Exact-LRU 冷专家按需驱逐（`MADV_DONTNEED`），配套 **`tools/repack_moe_gguf.py`** 零精度损失 16KB 页对齐重排工具并原生零拷贝直跑面壁 **`les.moe.layout` v1（`LCO-*`）** 专家紧邻打包 GGUF（单专家闪存随机读从 `3 → 1` 次，全通 CPU 与 Apple Metal GPU）。
  - **持久化与复用层（`.kvsnap` v3、`R07` 抗思考回滚检查点、自动 LCP 复用与滚动压缩）**：仅落盘有效区间的原子 `.kvsnap` 快照（`PKVS` v3，含 64-bit 模型指纹、非连续钉住区间、紧凑 `LastKV` 环形状态与 FNV-1a 校验；8K–32K `MiniCPM-V-4.7` 恢复仅 `54–121 ms`），内置 **`R07` 提示词尾部环形检查点**（防止 `--think` 长思考超过 `2W` 绕环后回滚污染缓存前缀），自动 LCP 热前缀缓存命中（8K `Qwen3-0.6B` 冷启动全量 Prefill `4,457.7 ms` → 命中已缓存前缀后增量 Prefill `43.8 ms`，即热缓存复用比冷重算快 `101.9×`），并打通手动/自动滚动上下文压缩（`prt_session_compact_context`）。
- **芯片原厂异构底座与免闭源头文件高通 QNN Hexagon HTP 动态算子库（`libpocketrt_qnn.so`）**：Apple Metal（含宽分块 `BM=64` 矩阵核 ViT/Prefill GEMM、整 Tile 首部 Patch+窗注意力+尾部 Projector 单 CommandBuffer 融合、单趟扫权重 `M=2..4` 投机验证 GPU Argmax、单 CommandBuffer 全 GPU 原生 `LastKV` 跨层共享与 SwiGLU `dynq/dyno` / `xhdual` / 单池 QSA、以及全 GPU 双区 `TURBO3_2ZONE` + MIT *Quest* 包围盒稀疏检索，0 CPU 回退）、Accelerate AMX、CoreML 16 核 ANE、运行时 `FEAT_DotProd` / `AT_HWCAP` 4 行 Arm64 `SDOT` 与 `AT_HWCAP2` `ARMv8.6/v9 8×8 BFMMLA`（`365 GFLOPS`）、**52 枚经 `spirv-val` 校验的内嵌 Vulkan 1.0/1.1+ SPIR-V 着色器**（在 GitHub Actions Linux Mesa Lavapipe 软件 Vulkan 1.3 上持续执行 **`37/37`** 全套数值对拍；含**整 Tile 单 `VkCommandBuffer` 与单层流式 ViT 视觉编码器** `32×32×16` 共享内存分块 `f16_bf16_gemm`、`vit_qkv_split_rope2d`、`vit_spatial_win` `2×2` 窗注意力下采样与 8 路并行归约 `vit_bidir_attn`；**GPU 端两阶段直接贪心与 `M=2..4` 投机验证 Argmax** `argmax_f32` 免除每步 `608 KB–2.4 MB` Logits 回传；**统一计算图全 GPU 原生 `LastKV`（`N → 1L`）** `lastkv_consumer_store` + `lastkv_consumer_gqa` 闭合 `PartialRoPE`、`SwiGLU`、`xhdual`、双区 `TURBO3_2ZONE` 与 `.kvsnap`；`dp4a` 整数点积、宽波 `TILE_M=4` GEMM、`IQ4_NL`、`GeGLU`、`Qwen3.5` / `MiniCPM-V 4.7` 混合 Gated DeltaNet 与 4D `IMRoPE`、全 GPU 双区 `TURBO3_2ZONE` + MIT *Quest* 页包围盒稀疏检索、`Turbo3`/`K8V3` 与 128K YaRN RoPE，全面兼容 Wave8/16/32/64/128 Adreno、Mali 与桌面驱动），以及仅凭标准 Android NDK 即可直接编译的 16KB 页对齐**高通 QNN / Hexagon HTP + FastRPC `rpcmem` 动态算子库实体**（`scripts/build_qnn_plugin.sh` 或 CMake `-DPOCKETRT_BUILD_QNN_PLUGIN=ON` -> `libpocketrt_qnn.so`，基于净室 `backends/qnn_plugin/qnn_minimal_abi.h`：原生支持 `QnnInterface_getProviders` 纯函数表绑定、**单趟寄存器级 Arm64 NEON 直解包 `Q4_0`/`Q8_0` 及全系 K 量化（`Q4_K`/`Q6_K`/`Q2_K`/`Q3_K`）-> `W8A8`/`FP16`/`W8A16`**、ViT `.bin` v1、动态 `qti.aisw::MatMul` 图缓存、**行分块对称双投影融合 `prt_qnn_llm_matmul_pair`（Prefill 与 Decode 单次 FastRPC 完成 `Gate+Up`）**、**`W8A16`（`POCKETRT_QNN_W8A16=1`）DSP 原生 `Dequantize + FP16 MatMul`（`rpcmem` 权重容量翻倍 `2×`）** + 计数排序稀疏 MoE v2，通过 `libcdsprpc.so` `rpcmem` ION 分段 LRU 槽位池严格保护 `<=12 GB` 机型 `384 MB` / HyperOS `900 MB` FastRPC 上限，支持 DCVS v3 `BURST` 投票与解码中途 2 次 DSP 故障零丢词回退）。
- **通用开源 GGUF 生态、现代防复读采样器、多图 VLM 与多页 PDF 提取**：
  - **主流架构、量化格式与外部零拷贝挂载**：原生零拷贝支持 `F32`/`F16`/`BF16`、`Q4_0`/`Q4_1`/`Q5_0`/`Q8_0`、`Q2_K`–`Q6_K` 及社区主流 **`IQ4_NL`（4.50 bpw）与 `IQ4_XS`（4.25 bpw）** 量化；支持 `Qwen2.5/3/3.5/4`、`Qwen3-VL`、`MiniCPM-V 4.7 / MiniCPM5`、`LiquidAI LFM2.5-VL`、`SmolVLM2`、**`Llama-3.2`**、**`Gemma-2 / Gemma-3`**、**`Phi-3.5 / Phi-4-mini`**、**`Mistral / Ministral`** 与 **`DeepSeek-R1-Distill`**；双端 Showcase 支持外部存储 GGUF **零拷贝原地挂载**（0 字节重复拷贝）、**多图对比问答**（`prt_session_generate_images` / `prt_session_chat_images`）及**多页 PDF 结构化 JSON 提取**（iOS `PDFKit` / Android `PdfRenderer`，零第三方依赖）。
  - **零堆分配现代采样器（`repeat_penalty` / `min_p` / `top_p` / `top_k`）**：在预分配 Arena 环形窗口内完成防复读惩罚与 `min_p`/核采样，并与 `M=4` 及 Qwen4 原生 MTP 投机解码保持逐比特无损一致（Decode 0 堆分配）。
  - **7 大家族自动对话模板、多模态 OpenAI `image_url` 与预编译 Python Wheel**：C ABI、Swift/Kotlin/Python SDK（含 GitHub Actions 自动构建的 `macos-arm64` / `linux-x86_64` / `linux-aarch64` 预编译 Wheel、Android Prefab v2 AAR 与二进制 XCFramework）、`pocketrt-serve` 与双端 Showcase `LocalApiServer` 全面接入 GGUF 自动模板识别、OpenAI `/v1/chat/completions` 多模态 `data:image/...;base64,...` `image_url` 及 `POST /v1/embeddings` 语义向量接口。
- **强约束结构化 JSON 与工具调用**：Jump-Ahead 压缩状态机跳过确定性语法字面量，并配合稀疏 LM Head（`matvec_rows`）仅计算合法候选词行；未支持的 Schema 关键字严格 fail-closed 返回 `PRT_ERR_SCHEMA_INVALID (-8)`（详见上方支持子集）。
- **安全加固与零网络核心**：包含 GGUF / JSON Schema 越界与递归防护、Attention-Sink 滑动窗口、`cancel()` 原子中断、超大图片降采样；核心 SDK（`core/` 与 `backends/`）严格 `0` 网络符号，可选本地 OpenAI 兼容服务端严格隔离在 `apps/` / `tools/`。官方模型直链与镜像见 [MODELS.md](MODELS.md)。

---

## 前沿论文与系统工程渊源

PocketRT 系统吸收并改编了 2023–2026 年各大实验室与大厂的高含金量端侧/系统推理成果，在**零重训兼容标准 GGUF、Decode 阶段 0 堆分配、核心包体 `< 600 KB`** 三条铁律下完成工程化落地：

| 核心子系统 | 参考论文 / 代表系统 | 借鉴维度与 PocketRT 移动端工程落地 |
| :--- | :--- | :--- |
| **旋转低比特 KV 量化** | **Google *TurboQuant*** *(ICLR 2026)* · ***QuaRot / PolarQuant*** *(2024–2025)* | 寄存器内随机快速 Walsh-Hadamard 正交旋转（`RHT`）抚平通道离群值 + 3-bit Lloyd-Max 质心 + 闭式最小二乘缩放重拟合：混合架构启用对称 **`Turbo3`（`3.50 bpe`，较 FP16 省 `-78.1%`）**，稠密架构启用防 Key 离群坍缩的非对称 **`K8V3`（`6.00 bpe`）**。 |
| **跨层共享 KV 压缩** | ***LastKV*** *(蔡泽凡等, 2026)* | 原生零拷贝直跑 `N → 1L` 跨层共享 Donor KV（`8L/10L → 1L`）+ `O(1)` 有界环形 Consumer + `PartialRoPE` SwiGLU 双子空间适配器；与 `Turbo3` 正交叠加实现 **`36×–45×` 极限 KV 压缩**（官方 5 组黄金对齐误差 `< 1e-5`）。 |
| **双区锚点与精确 LSE 合并** | **MIT *DuoAttention*** *(ICLR 2025)* · ***StreamingLLM*** *(ICLR 2024)* | 常驻芯片 SLC 的无损 `FP16` 热窗口环形缓冲 + Attention Sink + 非连续 `FP16` **多区间钉住池**（自动识别并钉住 `<tools>` 工具定义）与 `Turbo3` 远端池做严格无交集双区 Online-Softmax `LSE` 精确合并（局部与工具注意力误差降低 **`9,732×`**）。 |
| **紧凑稀疏注意力索引** | **MiniMax *MFlashKV*** *(2026)* | 将 Qwen4 QSA 未池化原始 Key 从全长 `max_seq_len` 压缩为 `512` 槽位 2 幂环形缓冲，并将池化索引降为 `IEEE FP16`，使 128K 10 层 QSA 索引内存从 `800.0 MiB` 骤降至 **`82.50 MiB`（`-89.7%`）**，叠加 `LastKV` 单池共享后仅 **`8.25 MiB`（`-99.0%`）**。 |
| **页级包围盒稀疏检索** | **MIT *Quest*** *(ICML 2024)* · **ByteDance *ShadowKV*** *(2025)* | 免训练在 Hadamard 旋转域为每 16-Token 页维护外向舍入 `FP16` `[k_min, k_max]` 数学精确上界包围盒，零堆分配跳过远端低贡献页（远端剪枝 `7.3×` 仍保持 `cos = 0.999722`）。 |
| **16KB 按需分页与长上下文外推** | **UC Berkeley *vLLM PagedAttention*** *(SOSP 2023)* · ***YaRN*** *(ICLR 2024)* | 16KB 物理页对齐匿名 `mmap` KV 虚拟内存池（写入前 0 物理内存缺页，内存告警自动触发 `MADV_FREE_REUSABLE` / `MADV_DONTNEED` 还页）+ 自动 NTK-by-parts YaRN RoPE（`mscale^2` 注意力温度缩放，实测直达 `98K–128K`）。 |
| **前缀复用与抗回滚快照** | **LMSYS *SGLang RadixAttention*** · ***LMCache*** *(2024)* | 自动最长公共前缀 KV 缓存复用（`Auto-LCP`，8K 冷 Prefill `4,457.7 ms` → 热前缀缓存命中 `43.8 ms`）、`R07` 提示词尾部环形检查点（防止超长 `--think` 绕环回滚污染前缀）以及 `PKVS` v3 原子 `.kvsnap` 闪存快照恢复。 |
| **闪存感知权重捆绑与页对齐** | **Apple *LLM in a Flash*** *(ACL 2024)* | 提供 `tools/repack_moe_gguf.py` 将常驻热权重前置、对齐 iOS/Android 16KB 物理页边界，并无损捆绑单专家 `gate/up/down` 行列权重，消除跨页读放大与闪存随机寻道。 |
| **跨层前瞻预取与专家分桶 GEMM** | **面壁智能 *LES 1.0 / 2.0* & `llama.cpp-omni`** *(2026)* | 零脏内存休眠式 SPSC I/O 线程利用 `L → L+1` 单调门控近似提前发起异步 `MADV_WILLNEED`（耗时 `~4 µs`/层，实测命中率 **`93.1%`**）；Prefill 与投机校验采用零分配计数排序 **Expert-Major Grouped GEMM**，并原生零拷贝直跑面壁 `les.moe.layout` v1（`LCO-*`）格式（单专家闪存 IOPS 从 `3 → 1`）。 |
| **跨层全局 LRU 与移动端 NPU 保护** | **上海交大 IPADS *PowerInfer-2*** · ***MoE-Infinity*** *(2024)* · ***MobiInfer*** *(2026)* | 采用不按层死板切分的跨层全局统一 Exact-LRU 冷专家按需驱逐（`MADV_DONTNEED`）+ 电梯升序闪存扫描；高通 Hexagon HTP 支持 `v68/v73` `W8A8` 与 `v75/v79` `FP16` 架构路由及小米澎湃 OS `900 MB` FastRPC 内存映射保护墙。 |
| **强约束 JSON 跳步解码** | **LMSYS *SGLang Compressed FSM*** · ***Outlines*** *(2024)* | 预编译 JSON Schema 支持子集的确定性跳步状态机（Jump-Ahead）并配合稀疏 LM Head（`matvec_rows`），端到端解码墙钟缩短 `2.76×–6.35×`（含跳步语法 `3.9×–8.4× eff tok/s`，未支持关键字 fail-closed 报错）。 |
| **原生多词预测与零重放回滚** | **DeepSeek-V3 / Qwen4 *Native MTP*** · ***EAGLE-3*** *(2025)* | 单 CommandBuffer 全 GPU 执行 Qwen4 `blk.40` 原生 MTP 草稿生成与批校验，配合 DeltaNet / PLE `step-0` `O(1)` 状态快照回滚（解码提速 **`+42.6%`**，较 `llama.cpp` 快 **`+53.3%`**）与多词专家去重校验。 |

---

## 本地构建、展示 App 与复现测试

```bash
# 1. 运行 40 组算子、安全边界与运行时差分测试（基于确定性合成 GGUF 对拍 FP32-Ref / Arm64 NEON / Metal / Vulkan 58 枚着色器 / QNN 仿真 Provider、JSON 完整性与截断状态契约、异常 GGUF 维度防护与 Decode 0 堆分配）、五段式带宽跑分、热衰减压测自检与 Swift XCTest：
./scripts/run_tests_and_bench.sh

# 1a. 运行真实官方 HuggingFace GGUF 端到端质量、P50/P95 JSON 墙钟延迟与 TURBO3_2ZONE 回归门禁（已同步接入 GitHub Actions CI）：
python3 ./scripts/run_real_model_e2e_ci.py --auto-download

# 1b. 运行 15 分钟持续推理热衰减与库仑计毫安时功耗（`mAh / 1K tokens`）压测（支持本机或无线 ADB 拔线测安卓真机）：
./scripts/run_sustained_thermal_bench.sh --android --model /data/local/tmp/model.gguf --backend auto --qnn --duration-sec 900

# 2. 在 Mac 上一键复现 PocketRT vs. llama.cpp 同模型同场对比（5 轮热态 P50/P95 总耗时、前向步数与双边 JSON 字段语义等价断言）：
./scripts/bench_vs_llamacpp.sh --llama-src /path/to/llama.cpp --llama-build /path/to/llama.cpp/build-metal --models-dir /path/to/ggufs --image receipt.png

# 3. 编译 Apple Silicon 通用 PocketRT.xcframework（ios-arm64 + ios-arm64-simulator + macos-arm64）并审计 iOS arm64 体积净增量 (+609.6 KB，<800 KB 门禁)：
./scripts/build_xcframework.sh && ./scripts/audit_binary_size.sh

# 4. 一键编译安装 SwiftUI 真机展示 App 到 USB iPhone（或编译 v0.3.1 无签名 IPA 用于 Release）：
./scripts/run_showcase_ios.sh <DEVICE_UDID>
./scripts/build_ios_showcase_ipa.sh

# 5. 离线模型转换与重排工具（开发机首次运行请先按需安装离线转换依赖：`pip install -r tools/requirements-export.txt`）：
python3 tools/export_coreml_ane.py --mmproj mmproj.gguf --out Vision_ANE.mlpackage --quant lut8 --compile
python3 tools/export_qnn_htp.py --mmproj mmproj.gguf --out build-qnn --htp-arch v79
python3 tools/convert_lastkv_to_gguf.py --base-gguf Qwen3.5-4B-Q4_K_M.gguf --lastkv-dir LastKV-Qwen3.5-4B --out LastKV-Qwen3.5-4B-Q4_K_M.gguf
python3 tools/repack_moe_gguf.py --in Qwen_Qwen3.5-35B-A3B-Q2_K.gguf --out Qwen_Qwen3.5-35B-A3B-Q2_K-16k.gguf --mode standard

# 6. 编译 Android arm64-v8a 独立零依赖 AAR（含 Prefab v2 + Java PocketLiteEngine/PocketNative，16KB 页对齐；高级 Kotlin PocketEngine 请直接引入 sdk-android/ Gradle 源码模块）+ 原生 Showcase APK 并跑真机 ADB 验证：
./scripts/build_android_aar.sh && ./scripts/build_android_showcase_apk.sh && ./scripts/run_on_android.sh --models-dir /path/to/ggufs

# 7. 可选独立零依赖本地 OpenAI 兼容服务端（支持 /v1/chat/completions 多模态 image_url 与 /v1/embeddings，128K + Turbo3/K8V3 + Auto-LCP，严格位于零网络核心 SDK 之外）：
./scripts/build_serve.sh
./build-host/pocketrt-serve --model models/Qwen3-0.6B-Q8_0.gguf --ctx 131072 --kv auto --port 8080 --no-think
```

---

## 适用边界、依赖说明与许可证范围

为方便研发团队客观做技术评估与选型，明确以下工程边界：

- **差分算子套件、自建冒烟题集与真实模型边界**：`tests/oracle/` 中的 `40/40` C++ 套件基于确定性微型合成 GGUF、ASan/UBSan、Linux Mesa Lavapipe 软件 Vulkan 1.3 真执行（含 58 枚 SPIR-V 静态校验及全部 15 种量化 / MoE / Qwen4 统一图对拍）与 QNN 仿真 Provider，回归算子数值等价、Fail-Closed Schema 校验、JSON 完整性/截断错误码与异常 GGUF 维度上界。真实官方权重 CI（[`scripts/run_real_model_e2e_ci.py`](../scripts/run_real_model_e2e_ci.py)）覆盖 **`Qwen2.5-0.5B-Instruct Q4_0`**、**`SmolLM2-135M-Instruct Q4_K_M`** 及 macOS **`LFM2.5-VL-450M` 真图小票提取**。[`scripts/bench_small_models_eval.py`](../scripts/bench_small_models_eval.py) 为**自建 90 题 `GSM8K-style / MMLU-style / CEval-style` 简易回归集**，不是官方标准榜单成绩；[BENCHMARK_REPORT.md](BENCHMARK_REPORT.md) 中与 `llama.cpp` 的对比数据为项目组自测报告（尚待第三方复现）。`prt_memory_stats_t.kv_cache_allocated_bytes` 通过 OS `mincore()` 返回真实常驻页字节数（在 Apple Metal 上，`IOGPU` 会在首次提交时将整块 no-copy KV `MTLBuffer` 标记为 `MINCORE_INCORE`，而 XNU 仍会压缩零页/低熵页，因此 `os_phys_footprint_bytes` 可低于 `kv_cache_allocated_bytes`）。上线前请务必在目标机型上用可信 SHA-256 校验过的 GGUF 与业务 Schema 做独立验收。
- **零依赖运行时 SDK vs. Kotlin 模块与离线导出工具链**：核心 `libpocketrt`、`PocketRT.xcframework`、独立 `PocketRT-arm64-v8a.aar`（内含 Prefab v2 + 零依赖 Java `org.pocketrt.PocketLiteEngine` / `PocketNative`）以及 Python SDK（`sdk-python/pocketrt.py`）均**零第三方包依赖、零网络调用**；如需协程与类型安全封装的高级 Kotlin **`PocketEngine`**，请使用仓库内的 [`sdk-android/`](../sdk-android/) Gradle 源码模块（依赖 `kotlinx-coroutines-android` 与 `kotlinx-serialization-json`）。仅在开发机上运行 `tools/` 下的离线模型导出脚本（CoreML ANE / LastKV 叠加 / QNN 导出）时才需安装 `numpy`、`torch`、`coremltools`、`safetensors`（详见 [`tools/requirements-export.txt`](../tools/requirements-export.txt)）。
- **自研 Arm64 NEON 命名与骁龙 QNN 设备侧运行时**：`PRT_BACKEND_ARM_NEON`（保留 `PRT_BACKEND_KLEIDIAI_CPU` 兼容别名）是仓库内完全自研的 MIT 协议 Armv8.2/v8.6/v9 NEON（`SDOT`/`BFMMLA`）微内核，**并非链接 Arm 官方 KleidiAI 库**。同理，`libpocketrt_qnn.so` 编译期仅需标准 Android NDK（零专有头文件），但在骁龙手机真机上开启 Hexagon NPU 加速时，仍需加载对应的 Qualcomm QNN HTP 运行时库（`libQnnHtp.so` / `libQnnHtpV*Skel.so`）与系统 FastRPC 库（`libcdsprpc.so`）。
- **Apple Silicon 架构切片、早期版本成熟度与 `0.x` C ABI 约定**：PocketRT 目前处于快速演进的 `v0.3.x`（`pre-1.0`）阶段（2026 年 12 月底开源，采用 AI 辅助工程开发并由 40 套差分对拍、Metal/Lavapipe-Vulkan CI 与真模型门禁持续校验）。预编译 `PocketRT.xcframework` 包含 `ios-arm64`、`ios-arm64-simulator` 与 `macos-arm64` 三个 Apple Silicon 切片（Intel `x86_64` Mac 请通过 CMake 源码编译）。在 `1.0.0` 正式冻结二进制 ABI 前，公开配置结构体通过首字段 `struct_size` 与 `prt_abi_version()` 协商兼容；商业项目集成时应固定具体 Release 标签或 Commit、保持头文件与库同版本配套，并在目标机型上完成长稳与业务准确率验收。
- **MIT 代码协议 vs. 模型权重协议**：本仓库的 [MIT 协议](../LICENSE) 仅覆盖 PocketRT 源码、着色器、SDK 与工具脚本；用户自行下载的第三方 GGUF 模型权重仍遵循各自上游模型的原始许可证。

更多信息见 [MODELS.md](MODELS.md)（官方模型清单）、[SUPPORT_MATRIX.md](SUPPORT_MATRIX.md)（Tier-1/Tier-2 分级支持矩阵）、[DECISION_LOG.md](DECISION_LOG.md)（工程决策与 Bug 逃逸日志）、[BENCHMARK_REPORT.md](BENCHMARK_REPORT.md)（完整报告与原始日志）、[../llms.txt](../llms.txt) / [../skills/pocketrt/SKILL.md](../skills/pocketrt/SKILL.md)（Agent 集成指南）与 [../CONTRIBUTING.md](../CONTRIBUTING.md)（协作规范）。
