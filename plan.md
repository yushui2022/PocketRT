# PocketRT — 跨平台超轻量移动端多模态推理引擎研发规划

> [!IMPORTANT]
> **一句话定义**：**PocketRT** 是一个 **100% 独立自有品牌、纯 MIT 永久免费可商用** 的跨平台（iOS + Android）超轻量多模态端侧推理运行时（Runtime）与嵌入式 SDK。通过外科手术级依赖与算子裁剪，将实验室级 ~369 MB 的臃肿依赖压缩至 **真机安装包净增量仅 3–6 MB**，把运行期脏内存控制在 **<350 MB**，让 5 年前仅 4GB 内存的 **iPhone 13** 与主流中端安卓机也能在飞行模式下毫秒级运行 `MiniCPM-V-4.7-1B` 实时视频流理解与强类型 JSON 提取。

---

## 一、战略定位与竞品错位矩阵

PocketRT 直接瞄准全球商业 App 落地端侧多模态最刚需但目前空缺的 **「移动端多模态 SQLite」** 生态位：

| 对比维度 | `IPADS-SAI/Mobiinfer-Android` | `OpenBMB/MiniCPM-V-Apps` | `MLX-Swift` (Apple) | **PocketRT (`yushui2022/PocketRT`)** |
| :--- | :--- | :--- | :--- | :--- |
| **开源与商用许可** | Apache 头 + **附加禁止免费商用锁** | MIT（全家桶演示 App） | MIT | **100% 纯 MIT 永久免费可商用** |
| **跨平台覆盖** | 仅 Android 高通旗舰（无 iOS，天玑受限） | iOS / Android / 鸿蒙工程各自割裂 | 仅 Apple 生态（无 Android） | **iOS + Android 统一 C ABI 与双端原生 SDK** |
| **依赖与体积增量** | 重型实验室工程（主打 15GB 35B 模型） | ~369 MB（`189MB llama + 180MB ORT`） | 中等（绑定 Swift/Metal） | **SDK 分发包 ~8–12 MB，真机 IPA/APK 净增量 3–6 MB** |
| **主力硬件靶心** | 12–16GB 最新骁龙 8 Elite 旗舰 | 通用演示，4GB 老机内存逼近红线 | 新款 iPhone / Mac | **下探守住 4GB iPhone 13 & 主流骁龙/天玑安卓机不闪退** |
| **流式视觉与输出** | 常规离线对话 | 常规单图/相机调用，无帧差缓存 | 无跨端视觉帧差管线 | **GPU 零拷贝融合预处理 + 14×14 帧差跳过缓存 + GBNF 强类型 JSON** |

---

## 二、技术血统与架构边界（自研核心 vs 国际上游算子底座）

`MiniCPM-V 4.7`（`ggml-org/llama.cpp#29416`）与 `MiniCPM-OCR 1.0`（`#30979`）已正式合入国际上游主仓。PocketRT **无需挂载 350MB 的重型分支子模块**，采用清晰的三层正交架构：

### 1. PocketRT 100% 原创自研核心（核心差异化层）
- **跨端统一运行时与单头文件 C ABI（`include/pocket_rt.h`）**：剥离庞大的 CLI/Server 外围包袱，面向移动端封装轻量会话状态机、环形 KV 管理与异步流回调。
- **4GB 机型显式内存预算调度器（Memory Budget Arena）**：根据设备物理内存档位（4GB / 6GB / 8GB+）自适应锁定上下文窗口、高清切片数上限与 `Q8_0` KV Cache，严控 iOS `phys_footprint`（脏内存）< 350 MB，杜绝 iOS Jetsam 与 Android LMK 杀进程。
- **双端相机帧零拷贝融合预处理算子（`.metal` & `.comp`）**：
  - **iOS**：`CVPixelBuffer` (NV12) → `CVMetalTextureCache` 直通 Metal GPU 纹理，单趟 Kernel 完成 YUV 转 RGB、缩放、归一化与 Patch 切分；
  - **Android**：`CameraX / ImageReader` → `AHardwareBuffer` (`VK_ANDROID_external_memory_android_hardware_buffer`) 直通 Vulkan Compute Shader。
- **Delta-Patch 帧差视觉块跳过缓存（核心算法-系统协同创新）**：在 GPU 预处理阶段同步计算 `14 × 14` 视觉块特征差，静态背景块直接跳过或复用历史视觉 Token；配合 **I/P 帧刷新机制**（镜头停稳对焦 0.3s 或每满 8 帧强制全图无损刷新防漏字），将连续视频流 TTFT 与机身发热压降 40%–65%。
- **强类型 JSON Schema 约束采样器 + 3 行代码双端 SDK（Swift Package / Kotlin AAR）**。

### 2. 国际芯片原厂与上游开源算子底座（硬件执行层）
- **Arm 官方 `KleidiAI`（Apache-2.0 / BSD）**：采用 Arm 原厂手写的移动端 AArch64 SIMD/汇编微内核（`dotprod` / `i8mm` / `SME2`），提供全系移动端 CPU 带宽极限兜底。
- **Apple 原生硬件加速栈（系统内置，0 MB 体积增量）**：iOS `Metal`（`simdgroup_matrix` 8×8 硬件矩阵指令）+ `Accelerate.framework` + 可选 `CoreML.framework`。
- **外科裁剪版 `ggml` 张量数学核（`ggml-metal` + `ggml-vulkan`，MIT 协议）**：仅保留经过全球数百款高通 Adreno / 联发科 Mali 手机显卡驱动验证的核心张量算子与 `MiniCPM / Qwen-VL` 图定义，砍掉其余 80+ 无关架构、冷门量化格式与 `onnxruntime` 依赖，并通过 `ComputeBackend` 抽象层支持**热点算子逐个自研替换**。

### 3. 可选加速模块单点移植（解耦设计）
- 针对 **DSpark 投机解码加速**，单点干净移植 MIT 许可的轻量投机头调度逻辑（`dflash`），并在仓库 `NOTICE` 中规范保留 `ggml`（Georgi Gerganov）、Arm `KleidiAI` 及 `OpenBMB / tc-mb` 的开源版权声明。

---

## 三、五层系统架构与仓库目录结构

```mermaid
flowchart TD
    subgraph L5["Layer 5: 双端原生 SDK 与官方 Showcase App"]
        IOS_SDK["iOS Swift Package (PocketRT.xcframework)"]
        AND_SDK["Android Gradle AAR (Kotlin Coroutines)"]
        APP["官方 Showcase: 飞行模式相机 HUD | 离线票据 JSON | 多代芯片跑分榜"]
    end

    subgraph L4["Layer 4: 统一 C ABI 与多模态流式运行时 (PocketRT Core)"]
        CAPI["稳定单头文件 pocket_rt.h"]
        BUDGET["4GB 显式内存预算器 & Prefix KV 锁定"]
        JSON_FSM["GBNF / JSON Schema 强类型约束解码器"]
        DSPARK["DSpark 投机解码调度器"]
    end

    subgraph L3["Layer 3: 零拷贝视觉流与帧差缓存层"]
        IOS_CAM["iOS CVPixelBuffer -> CVMetalTextureCache"]
        AND_CAM["Android AHardwareBuffer -> Vulkan External Mem"]
        DELTA["Fused YUV-Resize-Norm + 14x14 Delta-Patch I/P 帧跳过缓存"]
    end

    subgraph L2["Layer 2: 极简模型计算图层"]
        MODELS["MiniCPM-V 4.7 1B | MiniCPM-OCR 1.0 | Qwen-VL / LFM2.5-VL"]
    end

    subgraph L1["Layer 1: 可插拔跨芯片算子后端"]
        METAL["Apple Metal (A15-A20 / M-Series simdgroup + 自研融合 Kernel)"]
        VULKAN["Android Vulkan 1.1+ (高通 Adreno + 联发科 Mali 通用 SPIR-V)"]
        KLEIDI["Arm64 CPU (Arm KleidiAI + NEON dotprod/i8mm 100% 机型保底)"]
    end

    L5 --> L4
    L4 --> L3
    L3 --> L2
    L2 --> L1
```

### 标准目录结构
```text
PocketRT/
├── LICENSE                        # MIT 开源许可证
├── NOTICE                         # 第三方开源组件版权致谢 (ggml, Arm KleidiAI, OpenBMB)
├── AGENTS.md                      # 自动化研发与算子验证规范：逐层数值误差 <1e-3 + 真机性能门禁
├── CMakeLists.txt                 # 支持 POCKETRT_SLIM=ON 裁剪与分目录 -Oz / -O3 混合优化
├── plan.md                        # 项目研发总纲与里程碑规划
├── core/
│   ├── include/pocket_rt.h        # ★ 跨平台唯一稳定 C ABI 头文件
│   ├── runtime/                   # 会话管理、4GB 内存预算器、Prefix KV 锁定、DSpark 调度
│   ├── vision/                    # Delta-Patch 帧差缓存状态机 (I/P 帧策略)、动态高清切片控制
│   ├── grammar/                   # JSON Schema -> 确定性语法约束采样器
│   └── shaders/                   # 自研零拷贝融合预处理 Shader
│       ├── metal/yuv_patch_diff.metal
│       └── vulkan/yuv_patch_diff.comp
├── vendor/
│   ├── ggml-slim/                 # 外科手术裁剪后的极简算子底座
│   └── patches/                   # 正交裁剪补丁集，确保低成本跟进上游更新
├── sdk-ios/                       # Swift Package 封装 + CVMetalTextureCache 相机桥接
├── sdk-android/                   # JNI + Kotlin AAR 封装 + AHardwareBuffer 相机桥接
├── apps/
│   ├── ios-showcase/              # iOS TestFlight 演示与多代 iPhone 带宽跑分 App
│   └── android-showcase/          # Android 演示与多芯片跑分 App
└── tests/
    ├── oracle/                    # 与参考实现 FP32 逐层 Cosine Similarity (>0.999) 对拍套件
    └── bench/                     # 内存峰值、TTFT、tok/s、带宽利用率与 10 分钟温升自动化压测
```

---

## 四、体积裁剪三刀拆解与五大工程取舍（Trade-offs）

### 1. 从 ~369 MB 到「真机净增量 3–6 MB」的三刀裁剪
1. **第一刀（移除 180 MB `onnxruntime` → 0 MB）**：剔除仅为单款版面检测器引入的全量微软 ONNX Runtime。单张票据/相机流直接端到端由 `MiniCPM-V-4.7-1B` 处理；重度多栏整页 PDF 排版需求拆分为可选的 iOS 原生 `CoreML`（0 MB 运行时体积）或极轻量外置扩展模块。
2. **第二刀（剥离 130 MB+ 调试符号与冗余目标）**：关闭 `-g` 内嵌 DWARF 符号与冗余 CLI/TTS 目标，启用 **分目录混合编译**（外围胶水与解析器 `-Oz` 压体积，矩阵计算与 SIMD 热路径强制 `-O3` 保满血吞吐）+ LTO + 符号分离（CI 独立归档外置 `.dSYM` / 未剥离 `.so`）。
3. **第三刀（打破运行时 `switch(arch)` 链接死锁）**：通过 `POCKETRT_SLIM` 编译期宏剔除 80+ 无关大模型架构及移动端冷门量化 Shader（仅保留 `F32 / F16 / Q8_0 / Q4_0 / Q4_K_M / IQ4_XS`），大幅缩减内嵌 `.metallib` 与 SPIR-V 体积。

### 2. 核心工程取舍与化解机制

| 裁剪/优化决策 | 核心工程收益 | 边界代价（Trade-off） | 架构化解方案 |
| :--- | :--- | :--- | :--- |
| **移除 180MB ONNX** | 外部巨型依赖清零 | 超密集双栏整页学术 PDF 直接裸扫可能跨栏串行 | 核心包 0 ONNX；复杂整页排版检测拆为按需加载的原生轻量插件 |
| **裁剪 80+ 模型架构** | 真机安装包净增量压至 3–6 MB | 不支持直接加载冷门模型架构或 `IQ1` 极端量化 | CMake 提供 `POCKETRT_SLIM=ON`（默认生产档）与 `FULL_ARCH=ON` 双档 |
| **符号剥离 + `-Oz`** | 静态库体积缩减 70%+ | 裸崩溃地址不可读；全局 `-Oz` 会拖慢 CPU 算子 10% | Release 自动产出独立 `.dSYM` 符号包；计算核目录独立锁定 `-O3` |
| **4GB 预算 + 量化 KV** | iPhone 13 脏内存 <350MB 不闪退 | 4GB 机限制最大高清切片数；`Q4_0` KV 对长串数字有轻微折损 | 票据结构化提取默认锁零掉点 `Q8_0` KV；8GB+ 机型自动解锁全量高清切片 |
| **14×14 帧差跳过** | 连续相机流延迟与发热降 40%–65% | 画面仅极小局部（如单个小数点）变化时可能漏检 | 引入视频编码 **I/P 帧策略**：镜头停稳对焦 0.3s 或每满 8 帧强制全图刷新 |

---

## 五、双端硬件适配矩阵

- **iOS / macOS 全系（iPhone 13 A15 → iPhone 16 Pro Max A18 Pro → iPhone 18 Pro / Apple Silicon Mac）**：
  - 同构 Apple GPU + 统一内存，一套 `.metal` 算子全系兼容。
  - **平台红线**：严格遵循 iOS 前台 GPU 调度规范（避免后台提交 `MTLCommandBuffer` 触发系统权限拦截）。
- **Android 全系（高通骁龙 Adreno + 联发科天玑 Mali + 主流 Arm64 设备）**：
  - 开源主线不绑定闭源碎片化的厂商私有 NPU SDK（QNN / NeuroPilot 留作企业定制扩展后端）。
  - 采用 **`Vulkan 1.1+ Compute（跨芯片主力 GPU）` + `Arm KleidiAI / NEON（100% 机型 CPU 保底）`** 双保险：显卡驱动异常机型毫秒级无缝回退至 Arm64 `dotprod`/`i8mm` CPU 算子，确保全机型零闪退。

---

## 六、三大核心 Showcase 场景与三级评测基准

1. **飞行模式实时相机全双工 HUD**：
   - 在 4GB 内存的 iPhone 13 上开启飞行模式断网运行，60fps 相机实时扫描论文、电路板、药盒、单据，屏幕顶部 HUD 实时绘制脏内存（Dirty RAM）、帧差跳过率（Delta-Skip %）、生成速度（tok/s）与物理带宽利用率。
2. **离线隐私票据 / 证件 / 截图 → 强类型 JSON 提取 SDK**：
   - 面向金融、医疗、跨境 ERP、效率工具类正规商业 App，3 行 Swift / Kotlin 代码本地 0.5–1 秒输出严格匹配 Schema 的合法 JSON，数据零出境、零云端 API 成本。
3. **移动端多模态「Roofline 硬件极限跑分榜」**：
   - 一键在多代 iPhone 与安卓机型上完成 30 秒标准基准压测，生成包含 **三级包体积（SDK 磁盘包 / 单架构库 / 真机 IPA·APK 净增量）、脏内存峰值、单步带宽利用率、DSpark 加速比与 5 分钟温升曲线** 的标准成绩单。

---

## 七、四周研发里程碑与模块分工

### 1. 研发模块分工（4 个并行 Track）
- **Track A（核心运行时 & iOS / Metal 后端）**：仓库架构、`pocket_rt.h` C ABI、三刀裁剪构建链、4GB 内存预算器、iOS `CVMetalTextureCache` 零拷贝融合 `.metal` Shader 与 Swift Package 封装。
- **Track B（Android NDK / Vulkan & KleidiAI 后端）**：Android CMake 构建链、Vulkan + Arm `KleidiAI` 联调、CameraX `AHardwareBuffer` 零拷贝 Vulkan 管线、Kotlin AAR 封装及骁龙/天玑多机兼容压测。
- **Track C（视觉帧差算法 & 精度/性能评测基准）**：逐层数值对拍套件（Oracle）、**Delta-Patch I/P 帧视觉缓存**阈值与精度消融实验（OCRBench / DocVQA）、跨机型 Roofline 性能剖析报告。
- **Track D（双端 Showcase App & CI 工具链）**：双端相机 HUD 与跑分榜 UI、跑分海报导出、多机自动化回归测试与中英双语开发者文档。

### 2. 四周冲刺计划

| 阶段 | 核心目标 | 验收标准（Definition of Done） |
| :--- | :--- | :--- |
| **Week 1** | **立仓、冻结 C ABI、完成体积三刀裁剪与基线剖析** | 1. 冻结 `core/include/pocket_rt.h` 接口定义；<br>2. 用 Xcode Instruments / Android Profiler 采集官方基线在 iPhone 13 与安卓真机上的内存与耗时分布；<br>3. 完成 ONNX 移除、符号分离与架构裁剪，**真机库净增量压进 <6 MB**，双端跑通 `MiniCPM-V-4.7-1B` 且数值对拍一致。 |
| **Week 2** | **打通零拷贝融合 Shader、帧差缓存与 4GB 内存锁** | 1. 双端实现相机帧 GPU 零拷贝预处理（`<2 ms`）+ `14×14` Delta-Patch I/P 帧跳过缓存；<br>2. 落地 `Q8_0` KV Cache、DSpark 投机解码与 GBNF JSON 强约束；<br>3. **iPhone 13 (4GB) 飞行模式连续相机流运行 10 分钟脏内存 <350 MB、零闪退**。 |
| **Week 3** | **封装 3 行代码双端 SDK + 多代真机横评** | 1. 产出开箱即用的 Swift Package 与 Android AAR；<br>2. 完成双端三大 Showcase 场景集成；<br>3. 产出 **iPhone 13 / 16 Pro Max / 18 Pro + 骁龙/天玑安卓机** Before/After 全维度实测对比表。 |
| **Week 4** | **公开体验发布 + 上游回馈与国际技术社区首发** | 1. 发布公开 iOS TestFlight、Android APK 与 v0.1.0 SDK Release；<br>2. 将通用瘦身与底层优化向上游回馈高质量 PR；<br>3. 发布真机飞行模式一镜到底实测视频与英文深度架构剖析文档。 |

---

## 八、开源与可持续商业化架构（Open-Core）

- **MIT 永久开源核心（Community Edition）**：提供完整的跨端轻量推理内核、零拷贝相机流、Delta-Patch 帧差缓存、强类型 JSON 提取与 Swift/Kotlin SDK，最大化降低全球移动 App 团队接入端侧多模态的门槛。
- **企业级增值扩展（Enterprise Add-ons）**：面向对资产保护与专有硬件有严苛要求的金融、医疗与智能硬件厂商，提供 **端侧硬件绑定加密模型容器（Encrypted `mmap` Weight Vault，防止安装包内微调模型权重被解包窃取）**、**特定芯片私有 NPU 深度定制后端（QNN / NeuroPilot）** 以及 **碎片化商用机型长期兼容 SLA**。
