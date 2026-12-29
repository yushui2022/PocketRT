# PocketRT — 跨平台移动端异构多模态推理运行时研发总纲 (V2)

> [!IMPORTANT]
> **一句话定义**：**PocketRT** 是一个 **中立、纯 MIT 永久免费可商用、真机安装包净增量仅 3–6 MB** 的跨平台（iOS + Android）移动端异构推理运行时（Runtime）与嵌入式 SDK。它向下驯服芯片原厂底层加速栈（**高通 QNN Hexagon NPU、Apple Metal & CoreML ANE、Arm 官方 `KleidiAI`、标准 `Vulkan`**），向上中立支持 **`Qwen3-VL`、`MiniCPM-V / OCR`、`LiquidAI LFM2.5-VL`、`SmolVLM2`** 等主流 0.5B–2B 端侧模型，让 4GB 内存老机型（iPhone 13 起步）与主流安卓机也能以 **<350 MB 脏内存** 离线完成**本地相册/单据强类型 JSON 提取**与**端侧毫秒级 Function Calling**。

---

## 一、核心设计哲学与生态位定位

### 1. 为什么开源社区与商业公司需要 PocketRT？
1. **芯片原厂算力极强，但原厂 SDK 极难直接落地**：高通 QNN（QAIRT）、Arm `KleidiAI`、Apple ANE/Metal 与 Android Vulkan 各自割裂、配置繁琐，普通移动团队难以跨 iOS/Android 维护两套底层 C++ 推理管线。
2. **中立多模型底座，零绑定、零冗余包袱**：不依附单一模型团队的演示分支，不携带 `onnxruntime` 等百兆级外部通用依赖，像移动端推理界的 **SQLite** 一样，3 行 Swift / Kotlin 代码即可嵌入正规商业 App。
3. **砍掉花哨伪需求，直击真实高频商业刚需**：放弃“举着手机长时间开摄像头实时扫桌面”的炫技玩具路线，专注解决移动 App 最痛的 **本地相册/截图/PDF 隐私结构化提取** 与 **App 内置零成本离线 Function Calling（工具调用）**。

### 2. 竞品错位对比矩阵

| 对比维度 | `IPADS-SAI/Mobiinfer-Android` | 模型厂商官方演示 App | `MLX-Swift` (Apple) | **PocketRT (`yushui2022/PocketRT`)** |
| :--- | :--- | :--- | :--- | :--- |
| **开源与商用许可** | Apache 头 + **附加禁止免费商用锁** | 各家绑定自家单一模型栈 | MIT | **100% 纯 MIT 永久免费可商用 · 多模型中立** |
| **跨平台与异构芯片** | 仅 Android 高通旗舰（无 iOS，天玑受限） | iOS / Android 代码割裂 | 仅 Apple 生态（无 Android） | **iOS (ANE+Metal) + Android (高通 QNN + Vulkan + Arm KleidiAI)** |
| **依赖与包体增量** | 重型研究工程（主打 15GB 35B 模型） | 常附带数百 MB 调试库与 ONNX 依赖 | 中等（仅限 Swift） | **核心 SDK ~8–12 MB，真机 IPA/APK 净增量仅 3–6 MB** |
| **硬件下限靶心** | 12–16GB 最新骁龙 8 Elite 旗舰 | 4GB 老机型易触碰内存红线 | 新款 iPhone / Mac | **显式内存预算制，死守 4GB iPhone 13 & 中端安卓机不闪退** |
| **结构化输出加速** | 常规自由文本生成 | 常规对话问答 | 常规自由文本生成 | **压缩状态机跳步解码（JSON Jump-Ahead）+ NPU/GPU 批处理流水线** |

---

## 二、技术血统与异构硬件分工（纯正原厂算子底座 + 自研运行时）

PocketRT 站在芯片巨头的官方底层硬件接口之上，通过自研轻量 C++20 运行时抹平跨端鸿沟：

### 1. 绝妙的异构分工：固定尺寸走 NPU，动态解码走 GPU / Arm KleidiAI
多模态模型天然分为「固定尺寸图像编码」与「动态长度文本解码」两段，恰好避开移动端 NPU 最头疼的动态 Shape 编译泥潭：
- **前半段 · 视觉编码塔（ViT，固定输入尺寸如 `448×448`）→ 优先卸载至专核 NPU**：
  - **iOS**：调度系统内置零体积 **`CoreML.framework`（唤醒 16 核 Apple ANE）** 或 Metal `simdgroup_matrix`；
  - **Android（高通骁龙机型）**：通过可选硬件加速插件 **`pocketrt-qnn`** 对接 **高通官方 QAIRT / QNN（Hexagon HTP NPU）**，将最耗电的图像编码功耗降低 60%–70%；
  - **Android（联发科天玑及其他机型）**：自动无缝走标准 **Vulkan Compute**。
- **后半段 · 语言与结构化解码（动态 Token 长度）→ 走高带宽 GPU + Arm 官方 CPU 微内核**：
  - **iOS GPU**：Apple 原生 **`Metal`**（A15–A20 / M 系列硬件 `simdgroup` 归约与矩阵指令）；
  - **Android GPU**：跨高通 Adreno / 联发科 Mali 标准 **`Vulkan 1.1+ Compute` (SPIR-V)**；
  - **全平台 CPU 极限保底**：直接集成 **英国 Arm 官方开源的 `ARM-software/KleidiAI`（Apache-2.0 AArch64 `dotprod` / `i8mm` / `SME2` 汇编微内核）**，确保任何残血显卡驱动的老旧安卓机都能 100% 稳定回退运行。

### 2. PocketRT 100% 原创自研的四大系统壁垒
1. **4GB 机型显式内存预算器（Memory Budget Arena）**：自动识别 4GB / 6GB / 8GB+ 机型，动态锁定最大高清图像切片数、静态激活内存池与 `Q8_0` 量化 KV Cache，运行循环内 **0 次动态 `malloc`**，将 iPhone 13 脏内存（`phys_footprint`）严控在 **<350 MB**。
2. **JSON / Function-Calling「压缩状态机跳步解码」（Jump-Ahead Constrained Decoding）**：
   - 传统语法采样对固定 JSON 键名（如 `{"merchant_name": "`、`", "total_amount": `）仍要逐 Token 跑十几次昂贵的全模型访存；
   - PocketRT 将 JSON Schema 编译为压缩确定性自动机：**遇到唯一确定性的语法前缀/键名序列时直接整段零采样直填，合并为单次微批（Micro-Prefill）推进 KV Cache**，使仅需填值的结构化提取与端侧工具调用提速 **40%–60%**！
3. **NPU + GPU 双核异步批处理流水线（Pipelined Album/Doc Batching）**：在后台批量解析手机相册多张账单截图或多页 PDF 时，**NPU（ANE / 高通 QNN）预编码第 `N+1` 张图片特征的同时，GPU（Metal / Vulkan）并行解码第 `N` 张图片的 JSON 结果**，吞吐率接近翻倍，且支持同版式截图的 **System Schema Prefix KV 永久驻留复用**。
4. **图像缓冲区零拷贝直通**：iOS `CGImage / CVPixelBuffer` → `CVMetalTextureCache`、Android `Bitmap / HardwareBuffer` → Vulkan External Memory，单趟融合 Shader 完成色彩空间转换、缩放与归一化，消除 CPU 侧冗余像素拷贝。

### 3. Day-1 中立多模型支持矩阵（0.5B–2B 黄金档）
- **`Qwen3-VL`（0.6B / 2B）**：强空间定位与通用多语言指令遵循（8GB+ 机型主力与海外社区高认知度标杆）；
- **`MiniCPM-V 4.7 1B` & `MiniCPM-OCR 1.0`**：1B 量级最强中英密集小字单据 OCR 与 16x/4x 动态视觉压缩（4GB iPhone 13 首选主力）；
- **`LiquidAI LFM2.5-VL`（450M / 1.6B）**：超低 KV Cache 内存占用的混合架构（英文极客圈热门对比标杆）；
- **`SmolVLM2`（500M）**：极致轻量级快速分类与简单图文路由基线。

---

## 三、五层系统架构与仓库目录规范

```mermaid
flowchart TD
    subgraph L5["Layer 5: 双端原生 SDK 与基准应用"]
        IOS_SDK["iOS Swift Package (PocketRT.xcframework)"]
        AND_SDK["Android Gradle AAR + 可选 pocketrt-qnn 插件"]
        APP["官方 Showcase: 相册/单据离线 JSON 提取 | 端侧 Function Calling | 异构算力跑分榜"]
    end

    subgraph L4["Layer 4: 统一 C ABI 与结构化推理运行时 (PocketRT Core)"]
        CAPI["单头文件稳定接口 pocket_rt.h"]
        BUDGET["4GB 显式内存预算器 & Prefix KV 常驻池"]
        JUMP_FSM["JSON Schema / Tool-Call 压缩跳步解码器 (Jump-Ahead FSM)"]
        PIPE["NPU (看第 N+1 图) + GPU (解第 N 图) 异步批处理流水线"]
    end

    subgraph L3["Layer 3: 零拷贝图像预处理层"]
        IOS_IMG["iOS ImageIO / CVMetalTextureCache 融合预处理"]
        AND_IMG["Android HardwareBuffer / Vulkan External Mem 融合预处理"]
    end

    subgraph L2["Layer 2: 中立多模型图适配层"]
        MODELS["Qwen3-VL | MiniCPM-V 4.7 1B / OCR | LFM2.5-VL | SmolVLM2"]
    end

    subgraph L1["Layer 1: 芯片原厂异构硬件后端 (Pluggable Hardware Backends)"]
        NPU["专核 NPU 视觉卸载: Apple CoreML ANE | 高通 QNN Hexagon HTP (插件)"]
        GPU["主力动态解码 GPU: Apple Metal (simdgroup) | Android Vulkan 1.1+ (SPIR-V)"]
        CPU["全机型保底 CPU: Arm 官方 KleidiAI (dotprod / i8mm / SME2)"]
    end

    L5 --> L4
    L4 --> L3
    L3 --> L2
    L2 --> L1
```

### 仓库标准目录结构
```text
PocketRT/
├── LICENSE                        # MIT 开源许可证
├── NOTICE                         # 规范致谢 Arm KleidiAI, ggml 基础原语, Qualcomm QNN 接口规范
├── AGENTS.md                      # 算子与运行时研发红线：逐层数值误差 <1e-3 + 真机带宽/内存门禁
├── CMakeLists.txt                 # POCKETRT_SLIM=ON 裁剪构建、分目录 -Oz / -O3 混合编译与插件开关
├── plan.md                        # 项目架构与研发路线总纲
├── core/
│   ├── include/pocket_rt.h        # ★ 跨平台唯一稳定 C ABI 头文件
│   ├── runtime/                   # 会话管理、4GB 内存预算器、Prefix KV 池、NPU-GPU 异步批流水线
│   ├── structured/                # JSON Schema / Function-Calling 压缩状态机与跳步解码 (Jump-Ahead)
│   ├── vision/                    # 零拷贝图像输入、动态切片控制与固定 Shape NPU 视觉卸载桥接
│   └── shaders/                   # 自研图像色彩/缩放/归一化融合 Shader
│       ├── metal/image_preprocess.metal
│       └── vulkan/image_preprocess.comp
├── backends/
│   ├── metal/                     # iOS / macOS Metal 后端
│   ├── coreml_ane/                # iOS CoreML ANE 固定尺寸 ViT 视觉编码后端
│   ├── vulkan/                    # Android 跨芯片 (高通 Adreno / 联发科 Mali) Vulkan 后端
│   ├── kleidiai_cpu/              # Arm 官方 KleidiAI + AArch64 NEON 全机型兜底后端
│   └── qnn_plugin/                # [可选插件] 高通骁龙 QNN (Hexagon HTP) 视觉加速动态模块
├── sdk-ios/                       # Swift Package (支持 Swift Codable 强类型直接返回)
├── sdk-android/                   # JNI + Kotlin AAR (支持 Kotlin Serialization 强类型返回)
├── apps/
│   ├── ios-showcase/              # iOS TestFlight 演示与多代芯片异构跑分 App
│   └── android-showcase/          # Android 演示与骁龙/天玑异构跑分 App
└── tests/
    ├── oracle/                    # 多模型 FP32 参考实现逐层 Cosine Similarity (>0.999) 对拍套件
    └── bench/                     # 包体积增量、脏内存峰值、JSON 跳步加速比、每瓦能效自动化评测
```

---

## 四、极致轻量裁剪与关键工程取舍（Trade-offs）

### 1. 真机安装包净增量压至 `3–6 MB` 的三大纪律
1. **核心包零巨型外部运行时**：绝不引入 180MB 级通用 `onnxruntime`；高通 QNN 专有库拆分为按需引入的可选插件 `pocketrt-qnn`，不污染通用主包体积。
2. **分目录编译优化与符号外置**：外围解析与调度层开启 `-Oz` 压体积，核心矩阵与 SIMD 计算目录单独锁定 `-O3` 保满血吞吐，开启 LTO + `strip -x`，CI 自动分离产出独立 `.dSYM` / 未剥离 `.so` 供线上崩溃符号化还原。
3. **精简架构与量化矩阵**：编译期仅编译移动端黄金模型图与主流精度（`F32 / F16 / Q8_0 / Q4_0 / Q4_K_M / IQ4_XS`），剔除数十种桌面/服务端冷门架构与冗余 Shader 变体。

### 2. 核心工程取舍与化解表

| 架构决策 | 换来的核心收益 | 边界代价（Trade-off） | 工业级化解机制 |
| :--- | :--- | :--- | :--- |
| **高通 QNN 仅加速固定尺寸 ViT + 插件化** | 吃满骁龙 NPU 低功耗红利，彻底避开动态 Shape 编译噩梦且主包不膨胀 | LLM 动态解码阶段仍走 Vulkan / Arm KleidiAI | ViT 恰占多模态看图首字延迟与功耗大头；动态解码为带宽受限，GPU/KleidiAI 已逼近物理带宽上限 |
| **裁剪至四大端侧主流模型家族** | 真机 IPA/APK 净增量仅 3–6 MB | 不支持随便拖入冷门架构（如 RWKV/Mamba）运行 | CMake 保留模块开关，商业 App 只需 1–2 款认证最优模型 |
| **4GB 预算 + `Q8_0` KV Cache** | iPhone 13 脏内存 <350MB 绝不触发 Jetsam | 4GB 老机限制单图最大高清切片数（如 ≤4 片） | 8GB+ 机型（iPhone 16PM / 18 Pro / 主流安卓）自动识别并解锁 9+ 全高清切片 |
| **JSON 跳步解码（Jump-Ahead FSM）** | 结构化提取与工具调用提速 40%–60%，100% 语法合法 | 仅对给定 JSON Schema / Tool 定义场景生效 | 自由聊天自动回退常规采样；而 B 端 SDK 90% 调用恰为结构化输出 |

---

## 五、三大实用 Showcase 场景（零噱头、强商业说服力）

双端官方 Showcase App（上架公开 TestFlight 与 Android Release APK）直接内置以下 3 个真实场景：

1. **【隐私刚需】本地相册账单 / 证件 / PDF 单据离线批处理提取器**：
   - 开启飞行模式，从手机本地相册一次勾选 10 张超市小票、网购订单截图、发票或化验单，展示 **NPU+GPU 异步流水线 + JSON 跳步解码** 在 iPhone 13（4GB）与安卓机上秒级批量导出结构化表格/JSON，全程 `Dirty RAM < 350 MB`、零网络请求。
2. **【开发者刚需】App 内置离线 Function Calling 沙盒**：
   - 预置一套模拟商业 App 工具集（记账、日程创建、智能家居控制、离线表单填报），用户输入自然语言或附带一张截图，`<300ms` 在端侧直接生成 100% 类型安全的函数调用参数并触发本地动作。
3. **【技术破圈】移动端异构 AI「3DMark / Roofline 硬件能效跑分榜」**：
   - 一键横评当前手机在 **CPU (Arm KleidiAI) vs GPU (Metal / Vulkan) vs NPU+GPU 异构** 模式下的首字延迟（TTFT）、物理内存带宽榨取率（% of Peak GB/s）、JSON 跳步加速倍率与连续运行温升曲线，生成极客跑分对比卡。

---

## 六、四周研发里程碑与并行分工

### 1. 并行研发 Track
- **Track A（核心运行时 & Apple Metal / ANE 后端）**：`pocket_rt.h` C ABI、4GB 内存预算器、JSON 压缩状态机跳步解码器、iOS Metal + CoreML ANE 异构管线、Swift Package（支持 `Codable` 直接映射）。
- **Track B（Android Vulkan / Arm KleidiAI & 高通 QNN 插件）**：Android CMake 极简构建、Arm `KleidiAI` + Vulkan 通用后端、骁龙 `pocketrt-qnn` 视觉加速插件、Kotlin AAR SDK。
- **Track C（多模型对齐 & 性能/精度评测基准）**：`MiniCPM-V 4.7 1B` / `Qwen3-VL` / `LFM2.5-VL` 逐层数值对拍（Oracle）、JSON 跳步解码与 NPU+GPU 流水线消融实验、多机型 Roofline 剖析数据。
- **Track D（双端 Showcase App & 自动化发布）**：相册批处理提取、离线 Function Calling 与硬件跑分榜双端 UI、CI 自动分离 `.dSYM` 与三级包体积回归门禁。

### 2. 四周冲刺节点

| 阶段 | 核心目标 | 验收红线（Definition of Done） |
| :--- | :--- | :--- |
| **Week 1** | **冻结 C ABI、打通极简双端底座（Metal + Vulkan + KleidiAI）** | 1. 冻结 `core/include/pocket_rt.h`；<br>2. 完成无 ONNX 极简构建链，**双端真机安装包净增量压进 <6 MB**；<br>3. 在 iPhone 13 与安卓真机上跑通 `MiniCPM-V-4.7-1B` 与 `Qwen3-VL` 基础图文推理，与 FP32 参考输出对拍一致。 |
| **Week 2** | **落地 JSON 跳步解码、4GB 内存锁与 NPU 视觉卸载** | 1. 实现 JSON Schema / Function-Calling **Jump-Ahead 跳步解码**（实测结构化输出提速 >35%）；<br>2. 打通 iOS CoreML ANE 与 Android 高通 `pocketrt-qnn` 可选视觉卸载插件；<br>3. **iPhone 13 (4GB) 飞行模式连续批处理 50 张相册单据截图，脏内存 <350 MB、零闪退**。 |
| **Week 3** | **NPU+GPU 异步批流水线 + 3 行代码强类型双端 SDK** | 1. 完成相册多图 NPU+GPU 异步重叠流水线；<br>2. 封装 Swift `PocketRT.extract(image, as: Receipt.self)` 与 Kotlin 同名强类型 SDK；<br>3. 集齐 **iPhone 13 / 16 Pro Max / 18 Pro + 骁龙/天玑安卓真机** 全维度跑分与消融对比数据。 |
| **Week 4** | **公开 TestFlight / AAR 发布 & 全球开源社区首发** | 1. 发布 v0.1.0 Swift Package、Maven AAR、公开 TestFlight 与 Android 跑分 APK；<br>2. 发布深度英文架构剖析长文（聚焦跨芯片 NPU+GPU 异构、4GB 内存预算与 JSON 跳步解码），向全球开发者与各大端侧模型社区同步开放生态接入。 |

---

## 七、可持续开源商业模式（Open-Core）

- **MIT 永久免费开源核心**：完整开放跨端异构运行时、Swift/Kotlin 强类型 SDK、JSON 跳步解码器及主流模型支持，成为移动 App 接入本地多模态与离线工具调用的首选工业标准。
- **企业级增值组件（Enterprise Edition）**：面向金融、医疗、政务与智能硬件厂商提供 **① 端侧硬件绑定加密模型容器（Encrypted `mmap` Weight Vault，保护商业微调权重不被解包窃取）**、**② 专有芯片 NPU 深度定制与量化调优服务**、**③ 碎片化商用设备长期兼容 SLA**。
