# 骁龙 8 Elite 真机联调、NPU 算子验证与 PR 协作指南（戴尔电脑 + Antigravity 专版）

本文档专为**使用戴尔电脑（Windows 11 / WSL2 / Linux）+ Antigravity (`agy`) + USB/无线连接骁龙 8 Elite (`SM8750`) 安卓真机**的协作者编写。

你只需要花 **3 分钟完成第 1、2 步的 Fork 与手机连接**，然后把 **第 3 步的「一键执行 Prompt」直接复制发给你的 Antigravity AI 助手**，它就会自动在你的电脑上驱动手机完成编译、NPU 联调、15 分钟热衰减/功耗压测、报告填表，并帮你准备好标准 Pull Request。

---

## 第一步：Fork 仓库并在 Antigravity 中打开新窗口

1. 用你自己的 GitHub 账号登录浏览器，打开主仓库：
   https://github.com/yushui2022/PocketRT
2. 点击页面右上角的 **Fork** 按钮 -> **Create fork**，把仓库 Fork 到你自己的 GitHub 名下（假设你的 GitHub 用户名叫 `<你的用户名>`）。
3. 打开 **Antigravity**，新建一个独立窗口（**File -> New Window**），在终端里克隆**你自己的 Fork** 并设为上游跟踪，然后把该目录设为当前 Workspace：

```bash
git clone https://github.com/<你的用户名>/PocketRT.git
cd PocketRT
git remote add upstream https://github.com/yushui2022/PocketRT.git
git checkout -b feat/snapdragon-8-elite-htp-benchmarks
```

> **提示（Windows 11 戴尔电脑）**：
> - 如果你装了 **WSL2 (Ubuntu)** 或 **Git Bash**，所有 `scripts/*.sh` 脚本都可直接运行；
> - 即使没有 WSL2、纯原生 **Windows 11 PowerShell**，项目也原生提供了 `CMakeLists.txt` + Android NDK 工具链构建，你的 Antigravity 会自动按当前系统选择构建命令。

---

## 第二步：骁龙 8 Elite 手机开启 USB 调试并插上戴尔电脑

1. 在骁龙 8 Elite 手机上打开 **设置 -> 关于本机 -> 版本号**，连续点击 7 次开启「开发者选项」。
2. 进入 **系统设置 -> 开发者选项**，打开：
   - **USB 调试**（必开）
   - 若为小米澎湃 HyperOS / vivo OriginOS / OPPO ColorOS / 一加 ColorOS：顺手打开 **「USB 安装」** 与 **「USB 调试（安全设置）」**，并将系统的「省电模式」关闭（保持均衡或性能模式，测试过程中尽量清空后台常驻大应用）。
3. 用支持数据传输的 USB 线把手机插到戴尔电脑上，手机屏幕弹出「允许 USB 调试吗？」时勾选 **「一律允许使用这台计算机进行调试」-> 确定**。
4. （可选检查）在终端输入 `adb devices`，能看到一行 `<序列号>    device` 即表示连接成功（如果电脑还没装 `adb` / Android NDK / CMake 也没关系，下一步让你的 Antigravity 自动帮你配好即可）。

---

## 第三步：直接复制以下 Prompt 发给你的 Antigravity (`agy`)

在你的 Antigravity 对话框里，**完整复制粘贴下面整段话**发送给 AI 助手即可开跑：

````markdown
我现在用 USB 连接了一台高通骁龙 8 Elite（SM8750，Hexagon HTP v79 + Adreno 830 + Oryon CPU）安卓真机到我这台戴尔电脑上，当前目录是我从 `yushui2022/PocketRT` Fork 出来的仓库（分支 `feat/snapdragon-8-elite-htp-benchmarks`）。

请你先完整阅读仓库里的 `README.md`、`docs/BENCHMARK_REPORT.md`、`backends/qnn_plugin/qnn_minimal_abi.h`、`backends/qnn_plugin/qnn_htp_plugin.cpp`、`tools/qnn_htp_plugin/pocketrt_qnn_htp_wrapper.cpp`、`tools/bench_sustained_thermal.cpp`、`scripts/build_android_aar.sh` 和 `scripts/run_sustained_thermal_bench.sh`，然后帮我按顺序在真机上实测、联调并填好报告准备提 PR：

### 任务 1：检测本机工具链与骁龙 8 Elite 真机环境
1. 检查本机 OS（Windows PowerShell / Git Bash / WSL2 / Linux）、`adb`、Android NDK（推荐 NDK r27/r28）与 `cmake`/`ninja`。若缺少命令行工具，请按当前系统自动定位 Android SDK 或用包管理器补齐。
2. 通过 `adb shell` 读取并记录这台手机的精确硬件画像：机型品牌型号（`ro.product.model` / `ro.product.marketname`）、SoC（`ro.soc.model`）、系统版本、物理内存大小（`/proc/meminfo`）、Vulkan 驱动版本以及 `/vendor/lib64/libcdsprpc.so` 是否存在。
3. 编译 `arm64-v8a` 全套原生二进制（`libpocketrt_jni.so`、`libpocketrt_qnn.so`、`test_oracle_and_runtime`、`bench_roofline`、`pocketrt_android_bench`、`bench_sustained_thermal`）：
   - Linux / WSL2 / Git Bash 下运行 `./scripts/build_android_aar.sh` 与 `./scripts/build_qnn_plugin.sh`；
   - 原生 Windows 下可直接用单条 CMake 命令一键编译含 `libpocketrt_qnn.so` 在内的全套 16KB 页对齐产物：`cmake -S . -B build-android-arm64 -G Ninja -DCMAKE_TOOLCHAIN_FILE="<NDK>/build/cmake/android.toolchain.cmake" -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-26 -DANDROID_STL=c++_static -DCMAKE_BUILD_TYPE=Release -DPOCKETRT_SLIM=ON -DPOCKETRT_BUILD_ANDROID_JNI=ON -DPOCKETRT_BUILD_ANDROID_CLI_TESTS=ON -DPOCKETRT_BUILD_QNN_PLUGIN=ON -DPOCKETRT_BUILD_TESTS=OFF && cmake --build build-android-arm64 -j`。
4. 将 `test_oracle_and_runtime`、`bench_roofline`、`pocketrt_android_bench` 推到手机 `/data/local/tmp/pocketrt/` 运行，确认 33 项 Oracle 数值对拍（含 Adreno 830 Vulkan 45 枚 SPIR-V 着色器、`Qwen3.5` / `MiniCPM-V 4.7` Gated DeltaNet、双区 `TURBO3_2ZONE` + MIT *Quest*、128K YaRN、`Turbo3`/`K8V3`）与微内核带宽跑分 100% 通过。

### 任务 2：骁龙 8 Elite Hexagon HTP v79 (`libpocketrt_qnn.so`) 真机 DSP 联调与优化（核心任务！）
1. 从高通公开 Maven Central（`https://repo1.maven.org/maven2/com/qualcomm/qti/qnn-runtime/`）下载最新的 `qnn-runtime-<version>.aar` 并解压出 `jni/arm64-v8a/` 下的运行时库（`libQnnHtp.so`、`libQnnSystem.so`、`libQnnHtpV79Stub.so`、以及 Hexagon DSP 侧 `libQnnHtpV79Skel.so` 等），推送到手机 `/data/local/tmp/pocketrt/qnn/`（不要把高通二进制 `.so` 提交进 git 仓库！），并在执行时设置 `LD_LIBRARY_PATH=/data/local/tmp/pocketrt/qnn` 与 `ADSP_LIBRARY_PATH=/data/local/tmp/pocketrt/qnn`。
2. 在骁龙 8 Elite 真机上用 `libpocketrt_qnn.so` 实测 `prt_qnn_llm_init`、`prt_qnn_llm_matmul` 与 `prt_qnn_llm_moe_routed`：
   - **验证免头文件 `QnnInterface_getProviders` 函数表与单趟 Arm64 NEON 直解包**：主仓库已在 `backends/qnn_plugin/qnn_minimal_abi.h` 与 `tools/qnn_htp_plugin/pocketrt_qnn_htp_wrapper.cpp` 中内置了免闭源头文件的 48 槽 `QnnInterface_getProviders` / 16 槽 `QnnSystemInterface_getProviders` 动态函数表解析（兼容 `-fvisibility=hidden` 的官方 `libQnnHtp.so`）以及单趟寄存器级 Arm64 NEON `Q4_0`/`Q8_0` -> `W8A8`/`FP16` 直解包。请在骁龙 8 Elite 真机上实测确认符号 100% 绑定成功（`bound_via_vtable` 遥测正常），若遇到新版 QAIRT ABI 细微差异请现场对齐修复。
   - 验证 `v79` 下 `W8A8` (`SFIXED_POINT_8`) 与 `FP16` (`FLOAT_16`) HMX 两条路径及 `libcdsprpc.so` `rpcmem` ION `QNN_TENSORMEMTYPE_MEMHANDLE` 零拷贝在真机 DSP 上无 FastRPC 报错、输出与 CPU 对齐且 Decode 0 堆分配。如果发现真机瓶颈（如 `Q2_K`/`Q4_K` 专家直解包、图缓存分桶或 FastRPC 窗口参数），请顺手做针对性性能优化并保留全部 33 项 Oracle 通过。

### 任务 3：真模型端到端性能矩阵实测（轻量 VLM + 35B 稀疏 MoE）
使用 `HF_ENDPOINT=https://hf-mirror.com` 下载官方测试 GGUF（参考 `docs/MODELS.md`，存放在仓库外的临时目录或忽略目录，切勿 git add 模型文件）：
1. 必测轻量文本与多模态模型：`Qwen3-0.6B-Q8_0.gguf`、`LFM2.5-VL-450M-Q4_0.gguf`（含 `mmproj`）、`MiniCPM-V-4_7-1B-Q4_0.gguf`（含 `mmproj`）、`Qwen3VL-2B-Instruct-Q4_K_M.gguf`（含 `mmproj`）。
2. 若手机物理内存 >= 16GB，加测旗舰稀疏 MoE：`bartowski/Qwen_Qwen3.5-35B-A3B-GGUF` 下的 `Qwen_Qwen3.5-35B-A3B-Q2_K.gguf`（`13.51 GB`）或 `unsloth/Qwen3.5-35B-A3B-GGUF` 下的 `Qwen3.5-35B-A3B-UD-Q2_K_XL.gguf`（`12.16 GB`；24GB 内存机型可再测 `Q4_K_M` 或 `Qwen4-35B-A3B`），并用 `python3 tools/repack_moe_gguf.py --mode standard` 测试 16KB 页对齐重排前后的速度对比。
3. 对比记录 **Arm64 CPU (`BFMMLA`/SDOT)**、**Vulkan GPU (Adreno 830)**、以及 **Hexagon HTP v79 NPU (`--qnn-plugin`)** 下的冷加载耗时、Prefill `tok/s`、Decode `tok/s`、Jump-Ahead JSON `eff tok/s` 与峰值脏内存（`Private_Dirty` MB）。

### 任务 4：无线 ADB 拔线 15 分钟持续热衰减与 `mAh / 1K tokens` 功耗实测
1. 当你要开始测 15 分钟功耗前，先提示我把手机和电脑连到同一个 Wi-Fi：你帮我执行 `adb tcpip 5555` 获取手机局域网 IP 并 `adb connect <手机IP>:5555`，确认无线 ADB 连上后，**提醒我拔掉 USB 数据线**（确保电池处于真实放电状态，硬件库仑计 `charge_counter` 与 `current_now` 读数真实准确）。
2. 在拔线无线 ADB 状态下运行 `bench_sustained_thermal`（`--duration-sec 900 --window-sec 30`，至少跑一组代表性端侧模型如 `Qwen3-VL-2B` 或 `Qwen3.5-35B-A3B`），获取完整的 `Cold Peak tok/s`、`5m / 10m / 15m tok/s`、`15m Retention (%)`、`Bat / SoC Peak (°C)`、`Avg Power (W)` 与 `mAh / 1K tok` 报告。

### 任务 5：更新测试报告并自检代码规范
1. 将本次骁龙 8 Elite 真机测出的所有真实数据更新进 `docs/BENCHMARK_REPORT.md`（包括第 9 节 15 分钟热衰减与功耗表）及 `README.md` / `docs/README.zh-CN.md` 的对应说明中（客观如实填写，不夸大）。
2. 严格检查：
   - 核心库无闭源二进制混入、`core/` 与 `backends/` 0 网络调用、Decode 阶段 0 堆分配；
   - `git status` 干净，绝对不要把 `.gguf`、`*.aar`、`libQnn*.so`、`build-*` 临时目录提交进 Git；
   - 本机跑通 `./scripts/run_tests_and_bench.sh`（或 CMake `ctest`）全部通过。
3. 整理好 commit 并告诉我如何推送并发起 PR 到 `yushui2022/PocketRT`。
````

---

## 第四步：无线拔线测 15 分钟功耗时的配合小贴士

在跑任务 4（15 分钟热稳态与每千 Token 毫安时耗电 `mAh / 1K tok`）时，**为什么必须拔掉 USB 线？**
- 插着 USB 线时手机处于充电/供电状态，内核 `/sys/class/power_supply/battery/current_now` 和库仑计 `charge_counter` 测到的是充电电流而非真实推理耗电。
- 操作只需 10 秒（你的 Antigravity 到这一步会自动提示你）：
  1. 确保戴尔电脑与骁龙 8 Elite 连在同一个路由器 Wi-Fi 下；
  2. Antigravity 执行 `adb tcpip 5555` 和 `adb connect <手机Wi-Fi_IP>:5555` 成功后，**直接拔掉手机 USB 线**；
  3. 手机屏幕保持常亮或锁屏后台（建议插测试前把自动息屏调到 10–30 分钟，不套厚重保护壳，记录室温），静置跑完 15 分钟即可拿到硬核的稳态曲线和 `mAh / 1K tok` 数据！

---

## 第五步：跑完后如何提交 Pull Request（PR）回主仓库

等你的 Antigravity 跑完实测、修好真机 NPU 细节并更新完 `docs/BENCHMARK_REPORT.md` 后：

### 方式 A：直接让你的 Antigravity 用命令行一键提 PR（最快）
在 Antigravity 里对它说：**「帮我 commit 推送到我的 origin Fork，并用 `gh pr create` 向 `yushui2022/PocketRT` 的 `main` 分支发起 PR」**。它会执行类似下面的命令：

```bash
# 1. 检查没有误加任何 .gguf 大文件或临时编译目录
git status

# 2. 提交（保留 Co-authored-by 方便 GitHub 统计双人协作徽章）
git commit -m "perf(qnn): verify & tune Hexagon HTP v79 on Snapdragon 8 Elite + 15m thermal/power report"

# 3. 推送到你自己的 Fork 仓库
git push -u origin feat/snapdragon-8-elite-htp-benchmarks

# 4. 直接向主仓库发起 Pull Request
gh pr create --repo yushui2022/PocketRT --base main \
  --head <你的GitHub用户名>:feat/snapdragon-8-elite-htp-benchmarks \
  --title "perf(android): Snapdragon 8 Elite Hexagon HTP v79 tuning & 15m sustained thermal/power benchmarks"
```

### 方式 B：在 GitHub 网页点两下鼠标提 PR
1. `git push -u origin feat/snapdragon-8-elite-htp-benchmarks` 推送成功后，用浏览器打开你自己的 Fork 页面：`https://github.com/<你的用户名>/PocketRT`。
2. 页面上方会自动弹出一个黄色横幅 **`feat/snapdragon-8-elite-htp-benchmarks had recent pushes`**，点击右侧绿色的 **Compare & pull request** 按钮。
3. 确认顶部方向是：
   - **base repository**: `yushui2022/PocketRT` · **base**: `main`
   - **head repository**: `<你的用户名>/PocketRT` · **compare**: `feat/snapdragon-8-elite-htp-benchmarks`
4. 点击 **Create pull request**，把 PR 链接发给我就大功告成了！

---

## 第六步：第二轮（Phase 2 · post-PR #81/#82）骁龙 8 Elite 专项复测、整层 FFN 下沉与原始日志归档

主分支最新合入了 **52 枚 Vulkan 着色器（整 Tile 首尾融合 ViT + GPU 两阶段直接 Argmax + Vulkan 统一图原生 `LastKV`）**、**`libpocketrt_qnn.so` 全系 K 量化（`Q4_K`/`Q6_K`/`Q2_K`/`Q3_K`）单趟 Arm64 NEON 寄存器直解包**以及 **第 38 套生产安全门禁**。第二轮在荣耀 WIN RT（`SM8750` / Adreno 830 / Hexagon HTP v79）上重点推进以下 4 件事：

1. **同步最新 `upstream/main` 并归档可第三方复核的原始真机日志（`docs/benchmarks/raw/honor_win_rt_sm8750/`）**：
   - 先把自己的 Fork 同步到 `yushui2022/PocketRT:main` 最新提交，新建分支 `feat/sm8750-phase2-raw-logs-and-qnn-kquant`。
   - 将手机 `getprop ro.soc.model` / `uname -a`、`test_oracle_and_runtime`（确认 **`38/38 PASS`**）、`pocketrt_android_bench` 输出，以及 `bench_sustained_thermal --out-json ... --out-md ...` 生成的**原始未删改日志/JSON 文件**保存进 `docs/benchmarks/raw/honor_win_rt_sm8750/`（单个文本日志 `< 200 KB`，严禁提交 `.gguf`/`.so`），彻底补齐真机原始证据链。
2. **实测四大新特性在骁龙 8 Elite 真机上的净收益并更新 `docs/BENCHMARK_REPORT.md`**：
   - **QNN HTP v79 K-Quant 单趟 NEON 直解包 + `POCKETRT_QNN_W8A16=1`**：实测 `Qwen3VL-2B-Instruct-Q4_K_M.gguf`（以及 `bartowski/Llama-3.2-1B-Instruct-GGUF` `Q4_K_M`）在 HTP v79 `W8A16=1` 下的 `direct_neon_unpack_rows` 遥测、冷槽位解包提速、Prefill 与 Decode `tok/s`。
   - **Adreno 830 GPU 端两阶段直接 Argmax（免除每步 `608 KB` Logits GPU→CPU 回传）**：重测 `LFM2.5-VL-450M`、`Qwen3-0.6B`、`MiniCPM-V-4.7-1B` 在 Vulkan 图下开启贪心解码与 `M=4` 投机校验后的 Decode `tok/s` 提升（对比 PR `#80` 基线 `115.5 / 52.5 / 40.9 tok/s`）。
   - **整 Tile 首尾全融合 Vulkan ViT + 多核 NEON 双三次图像缩放**：重测 `LFM2.5-VL-450M`（对比 PR `#80` `622.2 ms`）、`SmolVLM2-500M` 及 `MiniCPM-V-4.7-1B`（单切片 `448×448` 与流式多切片）的最新视觉编码耗时。
   - **Adreno 830 Vulkan 统一图原生 `LastKV`（`N → 1L`）真机验证**：验证 `LastKV` 模型在 Adreno 830 Vulkan 图上 `0` CPU 回退跑通且与 Arm64 NEON 数值一致。
3. **（进阶高价值破局）探索 QNN HTP v79「整层 SwiGLU FFN 单图融合」（减少 FastRPC 往返）**：
   - 第一轮真机数据显示：逐算子跨 CPU↔DSP 的 FastRPC 调度开销让 0.6B 稠密模型上 QNN (`32.2 tok/s`) 慢于 Adreno 830 Vulkan 整图 (`52.5 tok/s`)。若时间允许，可在 `pocketrt_qnn_htp_wrapper.cpp` 中尝试把整个 SwiGLU FFN（`Gate MatMul + SiLU/Swish + Up MatMul + ElementWiseMultiply + Down MatMul`）编译进 **1 张 QNN Graph（单次 `QnnGraph_execute` FastRPC 完成整层 FFN）**，实测端到端 `tok/s` 跃升。
4. **拔线无线 ADB 归档一组无后台抢占的 `LFM2.5-VL-450M`（或 `Qwen3-0.6B`）15 分钟热稳态 + 库仑计 `mAh / 1K tok` 原始 JSON/MD 报告**：
   - 测试前清理后台高占内存应用，用 `--out-json docs/benchmarks/raw/honor_win_rt_sm8750/sustained_15m_lfm25vl.json --out-md docs/benchmarks/raw/honor_win_rt_sm8750/sustained_15m_lfm25vl.md` 直接落盘原始证据并提 PR。
