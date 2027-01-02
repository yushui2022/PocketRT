# 一个外行 + 旗舰 Agent 集群在 5 天里交付了什么：一个端侧移动推理运行时，附完整验证收据

> **经过五轮外部严格审计后修正的核心命题**：
> **「一个人 + 旗舰 Agent 集群，可以执行一个前沿实验室规模的系统工程计划——前提是人类导演亲自持有验证架构。」**
>
> 被压缩到近乎免费的是**实现劳动**；而**知道什么是真的**——尤其是在从零编写的数值计算这种“沉默失败域”里——依然是人类导演不可外包的瓶颈。

---

## 一、为什么做这个实验（从 Moltskin 到 PocketRT）

在 PocketRT 之前，我做过第一次验证：**Moltskin**（10 周、427 个 PR、基于 Chromium 159 的 10 个 C++ 补丁、3,300+ Star）。它证明了不懂指纹底层的外行，靠品味 + 验证 + 分发可以指挥 Agent 交付真实的系统级产品。

PocketRT（`2026-12-29` → `2027-01-02`）刻意加大了难度，把战场从**响亮失败域**切换到了**沉默失败域**：

| 维度 | Moltskin（第一次实验） | PocketRT（第二次实验） |
|---|---|---|
| 正确性底座 | 上游 Chromium（千万小时验证过的基底），自己只维护 10 个补丁 | **从零编写的 C++20/Metal/Vulkan/NEON**，每一行数值正确性都是自己的债 |
| 失败模式 | **响亮**：目标网站识别出你 → 用户立刻反馈 | **沉默**：`cos=0.998` 掩盖任务掉点；3.5-bit KV 在合成高斯捞针全中，但真实 Qwen3 权重会直接崩盘；堆损坏只在 macOS `xzone` 或慢速软渲染 Vulkan 上爆发 |
| 审计时成熟度 | 10 周、427 PR、真实用户洗礼 | **5 个自然日**、`137+` 次提交、`83` 个合并 PR、`pre-1.0`（`v0.3.x`） |

第 5 天最重要的教训只有一句话：**验证预算必须随失败模式的沉默程度成倍放大。**

---

## 二、5 天里真实交付了什么（全部可核验的硬数字）

以下数据直接采自 `main@fad2ee6`（`2026-12-29` → `2027-01-02`，共 5 位 Git 贡献者：导演 `129` 次提交 + 4 位社区协作者 `8` 次提交，含 Vulkan 着色器与骁龙 8 Elite 真机联调）：

- **手写源码规模**：**`103,513` 行**（核心与四后端 C++20/Obj-C++ `42,602` 行、手写 Metal 与 58 枚 GLSL 着色器 `14,134` 行、Swift/Kotlin/Java/Python SDK 与双端 App `23,381` 行、测试/Oracle/Fuzz/CI 脚本 `23,396` 行）——明确剔除了 `generated_spirv.hpp` 中 `23,961` 行编译生成的 SPIR-V 数组。
- **包体与安全红线（CI 自动硬门禁）**：
  - iOS `arm64` 链接后宿主 App Mach-O 净增量：**`+609.8 KB`**（空壳 `48.5 KB` → 链接后 `658.3 KB`，[`scripts/audit_binary_size.sh`](../scripts/audit_binary_size.sh) 硬门禁 **`< 800 KB`**），定位聚焦约 15 个主流端侧模型家族（而非 `llama.cpp + mtmd` 的 100+ 架构）。
  - Android `arm64-v8a` 独立零依赖 Prefab-v2 AAR：**`1.47 MB`**（`1,506.1 KB`；`libpocketrt_jni.so = 1,812.7 KB` stripped，严格 `16KB` ELF 页对齐，`0` 硬链接 `libvulkan`，`0` 网络符号）。
- **真实插桩零堆分配**：`Suite 38D` 通过全局 `operator new` 插桩，现已硬断言 **`fwd=0, fsm_select=0 (verified)`**（覆盖前向 Decode 与 JSON FSM 候选选词全路径——此前外部探针抓出的 10 次 FSM 临时分配已彻底清零）。
- **5 组并行 CI 全绿（[`run 53286567421`](https://github.com/yushui2022/PocketRT/actions/runs/53286567421)）**：
  1. Apple Silicon：40 组 Metal Oracle + Swift XCTest + **macOS ASan/UBSan（含 Metal）** + 通用 `.xcframework` + `< 800 KB` iOS 门禁 + C ABI/JNI 对齐 + 11 项三架构真模型 E2E（含真实 SROIE 小票 VLM 与 20 轮连续 Decode Soak）。
  2. Linux CMake + **实况 Mesa Lavapipe Vulkan 1.3**：40 组 Vulkan/QNN Oracle + 零网络/`dlopen` 审计 + 真实 `SmolLM2 Q4_K_M` 实况 Vulkan + `TURBO3_2ZONE` `.kvsnap` 跨后端恢复。
  3. Linux **ASan + UBSan**：40 组套件 + **2,008 组恶意输入 Fuzz**（JSON/FSM 实步选词、GGUF 魔数变异、Tokenizer、`ImagePipeline`）。
  4. Android NDK 28.2 `arm64-v8a` 交叉编译 + `16KB` 页对齐 + AAR + 净室 `libpocketrt_qnn.so` 插件。
  5. 文档数字/套件数/实时徽章/相对链接一致性门禁（`scripts/check_docs_consistency.py`，5 秒完成）。

---

## 三、核心收据：与上游 `llama.cpp` 的真实任务级质量对拍

外部审计一针见血地指出：40 组合成 GGUF 的余弦对拍只能证明算子实现没写歪，**不能证明真实模型任务不掉点**。为此我们编写了公开可复现脚本 [`scripts/eval_llamacpp_quality_parity.py`](../scripts/eval_llamacpp_quality_parity.py)，在同一台 Apple M5 Max 上使用 **SHA-256 完全相同的 GGUF 文件与逐字节一致的原始 Prompt**，与上游 `llama.cpp 1.2.0-dev`（`llama-completion` & `llama-mtmd-cli`）做了三项直面硬刚。完整未删改原始日志归档于：[`docs/benchmarks/raw/apple_m5_max/llamacpp_quality_parity_v031.log`](benchmarks/raw/apple_m5_max/llamacpp_quality_parity_v031.log)。

### 3.1 贪心解码一致性对拍（16 道中英文/数学/代码/JSON 题，`temp=0.0`）

| 真实官方 GGUF 模型 | `PocketRT Metal` vs `llama.cpp Q8_0` | `PocketRT Metal` vs `llama.cpp FP16` | `llama.cpp` 自身 `Q8_0` vs `FP16`（基线波动） |
| :--- | :---: | :---: | :---: |
| **`LFM2.5-1.2B-Instruct Q4_K_M`** | **`16/16 (100.0%)`**，F1 `1.0000` | **`16/16 (100.0%)`**，F1 `1.0000` | `16/16 (100.0%)`，F1 `1.0000` |
| **`SmolLM2-135M-Instruct Q4_K_M`** | `12/16 (75.0%)`，F1 `0.9533` | **`13/16 (81.2%)`**，F1 `0.9618` | `13/16 (81.2%)`，F1 `0.9737` |
| **`Qwen3-1.7B Q4_K_M`** | `13/16 (81.2%)`，F1 `0.8750` | **`14/16 (87.5%)`**，F1 `0.8958` | `15/16 (93.8%)`，F1 `0.9792` |
| **`Qwen2.5-0.5B-Instruct Q4_0`** | **`9/16 (56.2%)`**，F1 `0.8441` | `8/16 (50.0%)`，F1 `0.7792` | `9/16 (56.2%)`，F1 `0.8167` |

*结论*：4 个真实模型上，PocketRT 与 `llama.cpp` 的贪心输出差异基本落在 `llama.cpp` 自身 `Q8_0 vs FP16` 浮点舍入波动区间内（其中混合架构 `LFM2.5-1.2B` 在 Metal 与 Arm64 NEON 上均做到 **16/16 逐字符 100% 一致**）。

### 3.2 真实 11 张小票 JSON 提取 F1（ICDAR-2019 SROIE + Asprise 实拍）

| 模型 | 推理引擎 | 合法 JSON | 总价命中 (`±0.05`) | 日期命中 | 商户 TokF1 | 33 字段总准率 | 平均耗时 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3-VL-2B Q4_K_M`** | PocketRT（热会话，`576` 视觉 token） | `11/11` | `10/11` | `11/11` | `0.510` | `27/33 (81.8%)` | `548 ms` |
| **`Qwen3-VL-2B Q4_K_M`** | `llama-mtmd-cli`（冷 CLI，原生高分辨率） | `11/11` | **`11/11`** | `11/11` | **`0.727`** | **`30/33 (90.9%)`** | `2,718 ms` |
| **`LFM2.5-VL-450M Q4_0`** | PocketRT（热会话，`256` 视觉 token） | `11/11` | `7/11` | `7/11` | `0.696` | `22/33 (66.7%)` | `76 ms` |
| **`LFM2.5-VL-450M Q4_0`** | `llama-mtmd-cli`（冷 CLI） | `11/11` | **`9/11`** | **`8/11`** | **`0.761`** | **`26/33 (78.8%)`** | `404 ms` |

*坦诚取舍*：`llama-mtmd-cli` 保留了更高原生分辨率，因此在 33 字段准确率上胜出（`90.9%` vs `81.8%`）；PocketRT 为了手机内存与延迟把 `Qwen3-VL` 限制在 `768×768`（`576` 视觉 token）。同时需注明：`llama-mtmd-cli` 的 `2,718 ms` 包含每次 CLI 启动的冷加载时间，不能直接和 PocketRT 热会话的 `548 ms` 当作纯算子速度差来吹。

### 3.3 多深度大海捞针网格（`2K / 4K / 8K` × `5` 深度）——这次评估直接抓到了真故障！

| 模型 | `llama.cpp Q8_0` | `PocketRT Q8_0` | `PocketRT K8V3` (6.0 bpe) | `PocketRT TURBO3_2ZONE` (3.5 bpe 远区 K) |
| :--- | :---: | :---: | :---: | :---: |
| **`Qwen3-1.7B Q4_K_M`** | **`15/15 (100%)`** (`14.2s`) | **`15/15 (100%)`** (`40.0s`) | **`15/15 (100%)`** (`40.4s`) | **`0/15 (0.0%)` — 崩塌** (`77.3s`) |
| **`LFM2.5-1.2B Q4_K_M`** | `8/15 (53.3%)` (`9.1s`) | `7/15 (46.7%)` (`21.8s`) | `4/15 (26.7%)` (`22.2s`) | **`12/15 (80.0%，8K 5/5)`** (`33.2s`) |

**这一张表完美印证了外部审计的核心警告：**
1. 40 组合成 Oracle 全部绿灯，因为合成高斯权重没有 Qwen 家族的极端 Key 通道离群值；
2. 换成真实权重多深度捞针后，立刻暴露出 PocketRT 的 `Turbo3`（目前只做了 3-bit MSE Lloyd-Max，未加 Google TurboQuant 的 1-bit QJL 无偏内积残差）在 `Qwen3-1.7B` 上直接 **`0/15` 崩塌**；而 **`K8V3`（8-bit Key + 3.5-bit Value）稳拿 `15/15 (100%)`**；同时在 Key 分布更平滑的 `LFM2.5-1.2B` 上，`TURBO3_2ZONE` 反而跑出 `12/15 (80%)`（`8K` 5/5 全中），超过 `llama.cpp Q8_0` 的 `8/15`。
3. 同一份日志也诚实暴露了桌面长 Prefill 差距：2K–8K Metal Prefill 下 `llama.cpp` 比 PocketRT 快 **`2.5–2.8×`**（`14.2s` vs `40.0s`）。

---

## 四、5 起真实 Bug 逃逸复盘（人类导演必须站在哪）

完整复盘记录在 [`docs/DECISION_LOG.md`](DECISION_LOG.md)。这 5 起真实逃逸精准画出了“Agent 实现能力”与“人类验证职责”的分界线：

1. **`Suite 38D → Suite 39` Apple `xzone` 堆损坏（`6ab9312`）**：Agent 把夹具第 7 个参数 `context_length=256` 当成了 `vocab_size`，写穿 `logits` 12 字节，导致 `Suite 39` 在 macOS 硬化分配器上崩掉。**制度化修复**：把 **macOS ASan + UBSan（含 Metal）** 焊死在每个 PR 的 CI 里。
2. **Linux Lavapipe 间歇性 `SIGSEGV`（`fad2ee6`）**：`submit_and_wait()` 写死了 `5.0 s` 围栏超时，且 `VK_TIMEOUT` 时既不隔离 `device_lost_` 也不调用 `vkDeviceWaitIdle`；30 层 `SmolLM2` 在 4 核软渲染 Lavapipe 上刚好在 `4.8–5.5 s` 临界点抖动，超时回退时对**仍在执行的 `cmd_buf_`** 调了 `vkResetCommandBuffer`（违反 `VUID-vkResetCommandBuffer-commandBuffer-00045`），导致驱动线程 `T35` 崩毁。**制度化修复**：软件 ICD `120 s` / 硬件 GPU `30 s` 自适应超时 + 超时隔离 + 全链路 `vkDeviceWaitIdle`。
3. **“Decode 严格 0 堆分配”口径虚高（`cfa8683` → `4476184`）**：外部探针发现在 `DecodeNoMallocGuard` 外的 `select_next_value_token` 存在 10 次 `operator new`。**制度化修复**：在 `Suite 38D` 上真全局 `operator new` 插桩，并把这 10 次全数改写为栈上零分配，现已硬断言 `fwd=0, fsm_select=0 (verified)`。
4. **JSON Schema 未支持关键字被静默忽略（`cfa8683`）**：`{"type":["string","null"]}` 静默吐出 `{}`，`maxItems: 0` 强吐非空数组。**制度化修复**：改为严格 fail-closed 返回 `PRT_ERR_SCHEMA_INVALID (-8)`，补齐 13 组回归用例。
5. **高速提交带来的全局文档腐烂（`5ba1dc1` → `4476184`）**：`593.6` vs `609.6`、`37/37` vs `40/40`、分母漂移与消失的 Layer 2。**制度化修复**：用 `AGENTS.md` 宪法 + CI 门禁脚本 `scripts/check_docs_consistency.py` 强制全局对账。

---

## 五、距离真正的 `v1.0.0` 还差哪 5 件真事（绝不粉饰）

PocketRT 目前是**诚实、可复核的 `pre-1.0`（`v0.3.x`）工程预览版**，在以下 5 件事真正闭环前不会标榜 `v1.0.0`（详见 [`docs/EXTERNAL_REPRO.md`](EXTERNAL_REPRO.md)）：

1. **物理 4GB iPhone 13 原始日志与演示录屏**：目前 `docs/benchmarks/raw/` 只有 `apple_m5_max/` 与 `honor_win_rt_sm8750/`；需插上真机执行 `./scripts/run_iphone13_jetsam_capture.sh` 留存原始 Jetsam 日志，并录制 30 秒离线小票抽取演示。
2. **至少 2 份独立第三方外部复现**：由非作者本人在陌生设备上按 [`docs/EXTERNAL_REPRO.md`](EXTERNAL_REPRO.md) 跑完并公开提交未删改日志。
3. **补齐 `TURBO3_2ZONE` 的 1-bit QJL 残差或 K8 远区模式**：解决 `Qwen2.5/Qwen3` 3.5-bit Key 崩塌问题（在此之前 Qwen 家族明确推荐使用 `Q8_0` 或 `K8V3`）。
4. **安卓碎片真机与 15 分钟热稳态曲线**：补齐天玑 Mali-Immortalis 与中端 6GB–8GB 机型的 `scripts/run_sustained_thermal_bench.sh` 实测归档。
5. **正式冻结 `1.0.0` C ABI**：在拿到外部真实集成反馈后再锁定 `core/include/pocket_rt.h` 二进制兼容性承诺。

---

*欢迎任何开发者来证伪本文中的任意一个数字：按 [`docs/EXTERNAL_REPRO.md`](EXTERNAL_REPRO.md) 执行 3 条命令即可复现，失败日志与通过日志同等欢迎。*
