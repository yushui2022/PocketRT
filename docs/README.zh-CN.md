<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/pocketrt-logo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/pocketrt-logo-light.svg">
  <img src="assets/pocketrt-logo-light.svg" width="290" alt="PocketRT">
</picture>

### 面向 iOS 与 Android 的跨平台超轻量异构多模态与结构化推理运行时

<p>
  <a href="../LICENSE"><img src="https://img.shields.io/badge/开源协议-MIT-16a34a?style=flat-square" alt="MIT"></a>
  <a href="BENCHMARK_REPORT.md"><img src="https://img.shields.io/badge/iOS_arm64_净增量-+303.1_KB-b04322?style=flat-square" alt="iOS 净增量"></a>
  <a href="BENCHMARK_REPORT.md"><img src="https://img.shields.io/badge/Android_AAR-295.5_KB_(14_Vulkan_SPIR--V_%7C_16KB对齐)-0d9488?style=flat-square" alt="Android AAR 体积"></a>
  <a href="BENCHMARK_REPORT.md"><img src="https://img.shields.io/badge/iPhone_13_四大VLM实测-85--151ms_ANE_%7C_19--135_tok%2Fs_%7C_Q4_KV_2K-0f172a?style=flat-square" alt="iPhone 13 四家族 VLM CoreML ANE 实测"></a>
  <a href="BENCHMARK_REPORT.md"><img src="https://img.shields.io/badge/安卓真机双架构实测-骁龙Adreno_740_%2B_Mali--G52-1d4ed8?style=flat-square" alt="安卓真机实测"></a>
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

它向下整合芯片原厂底层加速原语（**Apple Metal、Accelerate AMX & CoreML 16 核 ANE**、**运行时 `AT_HWCAP` / `FEAT_DotProd` 零 `SIGILL` 的 Arm KleidiAI-NEON `SDOT` 微内核**、**内置 14 枚 `spirv-val` 校验 SPIR-V 着色器与全模型单 `VkCommandBuffer` 层融合图的标准 `Vulkan 1.1+`** 以及可选的 **高通骁龙 `QNN Hexagon HTP` 动态视觉加速插件**），向上完全中立原生支持 **`Qwen3-VL-2B`（3D IMRoPE + DeepStack）、`MiniCPM-V 4.7`（Qwen3.5 DeltaNet 混合架构）、`LiquidAI LFM2.5-VL-450M`（ShortConv 混合架构）、`SmolVLM2-500M`（Idefics3）** 四大不同体系的端侧多模态架构，接入商业 iOS App 后的**最终真机二进制净增量仅 `+303.1 KB`**，包含实时相机 HUD + 离线票据 JSON OCR + 30 秒硬件跑分海报的完整 SwiftUI 展示 App 剥离后也仅 **`729 KB`**；Android `arm64-v8a` 打包 `.aar` 仅 **`295.5 KB`**（16KB 页对齐，剥离后 `.so` 仅 `685.5 KB`，零 `libvulkan.so` 强依赖）。

---

## 核心技术特性

1. **双端外科手术级超小体积（iOS `+303.1 KB` / Android AAR `295.5 KB` / 完整 iOS App `729 KB`）**：
   彻底剔除 180 MB 级通用 `onnxruntime` 与数十种无关桌面架构，采用模块化 C++20 核心（`gguf_arch_loader.cpp` + `vision_encoders.cpp` + `model_runtime.cpp`）+ 分目录混合优化（`-Oz`/`-O3`）+ 外置 `.dSYM` 分离：3 切片通用 `PocketRT.xcframework` 仅 **2.79 MB**（相比 ~369 MB 传统组合缩小 **132 倍**）；Android `arm64-v8a` 原生 JNI `libpocketrt_jni.so`（含 14 枚内嵌 Vulkan 1.1 SPIR-V 着色器与全模型层融合图，无第三方 `.so` 依赖，严格满足 Android 15/16+ 16KB ELF 页对齐）仅 **`685.5 KB`**，打包 AAR 仅 **`295.5 KB`**。
2. **4GB 老机型 iPhone 13「四大血统 VLM + 16 核 ANE + 运行时 `SDOT` + `Q4_0` 4-bit KV」实测破百 tok/s**：
   通过统一 4D `NCHW` CoreML ANE 导出器（[`tools/export_coreml_ane.py`](../tools/export_coreml_ane.py)）+ 运行时 `FEAT_DotProd` `SDOT` 隔离编译单元 + `Q4_0` 4-bit KV Cache（省 **47.1%** KV 内存，`cos=0.9995`），已在物理 4GB iPhone 13（A15 Bionic）单进程内全部跑通以下 4 家不同实验室的多模态模型（全程严格 **0 次 decode 堆分配**、100% 合法小票 JSON）：
   - **`LiquidAI/LFM2.5-VL-450M`**（`387 MB` `lfm2` ShortConv + 12 层 SigLIP2）：ANE 视觉 **`85.0 ms`**，看图问答 **`105.1 tok/s`**（老机破百！）· JSON **`135.2 eff tok/s`**，脏内存峰值仅 **`72.4 MB`**；
   - **`HuggingFaceTB/SmolVLM2-500M`**（`605 MB` `llama` + 12 层 `idefics3` 4×4 PixelShuffle）：ANE 视觉 **`88.7 ms`**，看图问答 **`73.1 tok/s`** · JSON **`99.4 eff tok/s`**，脏内存峰值仅 **`61.9 MB`**；
   - **`openbmb/MiniCPM-V-4.7-1B`**（`1.66 GB` `qwen35` DeltaNet + 27 层 SigLIP `vit_merger`）：ANE 视觉 **`149.1 ms`**（提速 **`5.2×`**），JSON **`56.4 eff tok/s`**，脏内存峰值 **`104.6 MB / 350 MB`**；
   - **`Qwen/Qwen3-VL-2B-Instruct`**（`1.83 GB` `Q4_K_M` + 24 层 2D-RoPE ViT + 3 层 DeepStack）：ANE 视觉 **`151.3 ms`**（比 CPU 提速 **`16.8×`**！），自动开启 **`Q4_0` 4-bit KV @ `2,048` 上下文**，Q&A **`14.5 tok/s`** · JSON **`19.0 eff tok/s`**，脏内存峰值仍仅 **`115.6 MB / 350 MB`**！
3. **安卓真机双 GPU 架构实测（高通 Adreno 740 + ARM Mali-G52，不锁旗舰 NPU！）**：
   - **小米红米 K70（骁龙 8 Gen 2 / `SM8550` / Adreno 740 / Android 16）**：14 枚 Vulkan SPIR-V 算子全过 5/5 Oracle（`cos=1.000000`），`Q4_0` 16-op Vulkan 硬件带宽翻倍（`0.696 → 0.331 ms`, **`2.10×`**），Vulkan 单 `VkCommandBuffer` 层融合 Jump-Ahead 提速 **`3.24×`**，运行时 `AT_HWCAP` `DotProd` + 大小核绑核达 **`1,433.8 tok/s`**（`1.41×`），Dirty RAM **`17.2 MB`**，`0` decode alloc；
   - **RK3568（4×A55 / Mali-G52 / 3.4GB / Android 11）**：Vulkan `1080p NV12 → 448×448` + 1024 块 FNV-1a 哈希从 `71.74 ms` 提速至 **`8.31 ms/frame`（`8.63×`）**，Dirty RAM **`17.1 MB`**，`0` decode alloc。
4. **生产级稳定性防护（专治端侧推理真实翻车坑）**：
   - **`Q4_0` 4-bit KV Cache**（`-47.1%` 内存）+ **`prt_session_cancel()` 原子中断**（毫秒级打断并自动干净回滚 KV，安卓 `close()` 零 UAF）+ **超大分辨率图片（`4096×3072+`）自动安全降采样防 OOM** + **Android `onTrimMemory` / iOS 后台 Metal 停提交保护** + **20 轮连续多会话零 KV 污染隔离**。
5. **开箱即用的 `729 KB` iOS SwiftUI Showcase App（[`apps/ios-showcase/`](../apps/ios-showcase/)）**：
   内置飞行模式实时 NV12 相机 HUD、相册/小票强类型 JSON 提取（支持 ANE / Jump-Ahead / Q4 KV 切换与实时取消）、30 秒硬件 Roofline 跑分与一键导出 3× 高清极客成绩单海报、以及本地 `.gguf` 文件导入。

---

## 本地一键验证与体积审计

```bash
# 1. 运行六项数值对拍与生产加固测试 (FP32 参考核 vs Arm64 KleidiAI-NEON vs Metal/Vulkan + Q4_0 KV + Cancel + 大图保护 + 20轮隔离)、
#    硬件带宽跑分与 Swift Codable XCTest 测试套件：
./scripts/run_tests_and_bench.sh

# 2. 交叉编译三端通用 PocketRT.xcframework 并执行 iOS arm64 真机净增量审计：
./scripts/build_xcframework.sh
./scripts/audit_binary_size.sh

# 3. 将任意支持的视觉 mmproj（MiniCPM-V-4.7 / Qwen3-VL / LFM2.5-VL / SmolVLM2）一键导出编译为 Apple 16 核 ANE .mlmodelc：
python3 tools/export_coreml_ane.py --mmproj mmproj.gguf --out Vision_ANE.mlpackage --quant lut8 --compile

# 4. 一键编译安装 729 KB SwiftUI 真机展示 App（飞行模式实时相机 HUD / 离线票据 JSON / 30秒跑分海报）到 USB 连接的 iPhone：
./scripts/run_showcase_ios.sh <DEVICE_UDID>

# 5. 一键在 USB 连接的 iPhone 真机（如 4GB iPhone 13）上运行 7 模型 / 4 家族 VLM 自动化硬件门禁实测：
./scripts/run_on_iphone.sh <DEVICE_UDID>

# 6. 交叉编译 Android arm64-v8a（14 枚内嵌 Vulkan 1.1 SPIR-V + 运行时 AT_HWCAP DotProd + 16KB 对齐 AAR）并在安卓真机实测：
./scripts/build_android_aar.sh
./scripts/run_on_android.sh --models-dir <GGUF模型目录>
```

详细实测数据见 [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md)，协作与 PR 规范见 [../CONTRIBUTING.md](../CONTRIBUTING.md)。
