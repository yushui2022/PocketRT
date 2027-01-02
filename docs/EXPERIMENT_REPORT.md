# What One Non-Specialist + Coding Agents Built in 5 Days: An Embedded Mobile Inference Runtime, With Verification Receipts

> **Thesis (revised honestly after five external audits)**:
> *"One human director + frontier coding agents can execute a research-lab-scale systems engineering plan — **provided the human personally owns the verification architecture**."*
>
> Implementation labor has been compressed by an order of magnitude. **Knowing what is actually true** — especially in a silent-failure domain like clean-room numerical inference — remains the human bottleneck.

---

## 1. Why This Experiment Exists (From Moltskin to PocketRT)

Before PocketRT, I ran a first experiment: **Moltskin** (10 weeks, 427 PRs, patched Chromium 159 with 10 C++ patches, 3,300+ stars). Moltskin proved that a non-specialist directing coding agents can ship real systems software.

PocketRT (`2026-12-29` → `2027-01-02`) intentionally raised the difficulty by moving from a **loud-failure** domain to a **silent-failure** domain:

| Dimension | Moltskin (Experiment 1) | PocketRT (Experiment 2) |
|---|---|---|
| Correctness base | Upstream Chromium (battle-tested); I owned 10 patches | **Clean-room C++20/Metal/Vulkan/NEON** — every numerical bug is our own debt |
| Failure mode | **Loud**: target site detects you → users report it immediately | **Silent**: `cos=0.998` hides task drift; 3.5-bit KV passes synthetic Gaussian needles while failing on real Qwen3 keys; heap corruption triggers only under Apple `xzone` or slow software Vulkan |
| Maturity at time of audit | 10 weeks, 427 PRs, community battle-tested | **5 calendar days**, `137+` commits, `83` merged PRs, `pre-1.0` (`v0.3.x`) |

The lesson of Day 5 is simple: **verification budget must scale with how silently your domain fails.**

---

## 2. What Was Actually Shipped in 5 Calendar Days (Exact Counts)

Measured directly on `main@fad2ee6` (`2026-12-29` → `2027-01-02`, 5 git authors: `129` commits by the project director + `8` commits from 4 external contributors on Vulkan shaders and SM8750 bring-up):

- **Handwritten code**: **`103,513` lines** (`42,602` C++20/Obj-C++ core & backends, `14,134` Metal & 58 GLSL compute shaders, `23,381` Swift/Kotlin/Java/Python SDKs & showcase apps, `23,396` tests/oracle/fuzz/CI scripts) — explicitly excluding `23,961` generated SPIR-V words in `generated_spirv.hpp`.
- **Binary discipline (CI-gated)**:
  - Linked iOS `arm64` Mach-O host app delta: **`+609.8 KB`** (`48.5 KB` blank → `658.3 KB` linked, hard CI gate **`< 800 KB`** in [`scripts/audit_binary_size.sh`](../scripts/audit_binary_size.sh)), scoped intentionally to ~15 mobile model families vs. `llama.cpp + mtmd`'s 100+ architectures.
  - Standalone zero-dep Android `arm64-v8a` Prefab-v2 AAR: **`1.47 MB`** (`1,506.1 KB`; `libpocketrt_jni.so = 1,812.7 KB` stripped, 16KB ELF aligned, `0` hard `libvulkan` link dep, `0` network symbols).
- **Zero-allocation verified hot path**: Global `operator new` interposition in `Suite 38D` asserts **`fwd=0, fsm_select=0 (verified)`** across both forward decode steps and constrained JSON FSM candidate selection (after eliminating the final 10 scratch allocations exposed by an external probe).
- **5-Job Parallel CI (`run 53286567421` — 5/5 Green)**:
  1. Apple Silicon: 40-suite Metal Oracle + Swift XCTest + **macOS ASan/UBSan (incl. Metal)** + universal `.xcframework` + `< 800 KB` iOS gate + C ABI/JNI parity + 11-gate Tri-Architecture Real-Model E2E (incl. real-image LFM2.5-VL + 20-turn sequential decode soak).
  2. Linux CMake + **Live Mesa Lavapipe Vulkan 1.3**: 40-suite Vulkan/QNN Oracle + zero-network/dlopen audit + live real-model `SmolLM2` `Q4_K_M` + `TURBO3_2ZONE` `.kvsnap` E2E.
  3. Linux **ASan + UBSan**: 40 suites + **2,008-input hostile parser fuzz** (JSON/FSM stepping, magic-seeded GGUF, Tokenizer, `ImagePipeline`).
  4. Android NDK 28.2 `arm64-v8a` cross-compile + 16KB align + AAR + `libpocketrt_qnn.so` clean-room plugin.
  5. Docs, counts, live CI badge, relative-link & UI consistency gate (`scripts/check_docs_consistency.py`, 5s).

---

## 3. Receipts: Head-to-Head Task-Level Quality Parity vs. `llama.cpp`

External reviewers rightly warned that 40 synthetic differential suites prove kernel math parity, **not real-model task correctness**. We therefore built an open, single-command harness — [`scripts/eval_llamacpp_quality_parity.py`](../scripts/eval_llamacpp_quality_parity.py) — and ran it on Apple M5 Max against `llama.cpp 1.2.0-dev` (`llama-completion` & `llama-mtmd-cli`) over identical SHA-256 GGUF files. Full unedited log: [`docs/benchmarks/raw/apple_m5_max/llamacpp_quality_parity_v031.log`](benchmarks/raw/apple_m5_max/llamacpp_quality_parity_v031.log).

### 3.1 Greedy Output Parity (16 Diverse Prompts, Identical Raw Prompt, `temp=0.0`)

| Model (Identical GGUF) | `PocketRT Metal` vs `llama.cpp Q8_0` | `PocketRT Metal` vs `llama.cpp FP16` | `llama.cpp Q8_0` vs `llama.cpp FP16` (Baseline Variance) |
| :--- | :---: | :---: | :---: |
| **`LFM2.5-1.2B-Instruct Q4_K_M`** | **`16/16 (100.0%)`**, F1 `1.0000` | **`16/16 (100.0%)`**, F1 `1.0000` | `16/16 (100.0%)`, F1 `1.0000` |
| **`SmolLM2-135M-Instruct Q4_K_M`** | `12/16 (75.0%)`, F1 `0.9533` | **`13/16 (81.2%)`**, F1 `0.9618` | `13/16 (81.2%)`, F1 `0.9737` |
| **`Qwen3-1.7B Q4_K_M`** | `13/16 (81.2%)`, F1 `0.8750` | **`14/16 (87.5%)`**, F1 `0.8958` | `15/16 (93.8%)`, F1 `0.9792` |
| **`Qwen2.5-0.5B-Instruct Q4_0`** | **`9/16 (56.2%)`**, F1 `0.8441` | `8/16 (50.0%)`, F1 `0.7792` | `9/16 (56.2%)`, F1 `0.8167` |

*Takeaway*: Across all four models, PocketRT's greedy divergence against `llama.cpp` sits at the same order of magnitude as `llama.cpp`'s own `Q8_0` vs. `FP16` KV tie-breaking noise (`LFM2.5-1.2B` matches `16/16` character-for-character on both Metal and Arm64 NEON).

### 3.2 Real-World 11-Receipt Extraction (ICDAR-2019 SROIE + Asprise)

| Model | Engine | Valid JSON | Total (`±0.05`) | Date Match | Merchant TokF1 | 33-Field Acc | Avg Wall-Clock |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3-VL-2B Q4_K_M`** | PocketRT (warm, `576` vtok) | `11/11` | `10/11` | `11/11` | `0.510` | `27/33 (81.8%)` | `548 ms` |
| **`Qwen3-VL-2B Q4_K_M`** | `llama-mtmd-cli` (cold CLI, higher res) | `11/11` | **`11/11`** | `11/11` | **`0.727`** | **`30/33 (90.9%)`** | `2,718 ms` |
| **`LFM2.5-VL-450M Q4_0`** | PocketRT (warm, `256` vtok) | `11/11` | `7/11` | `7/11` | `0.696` | `22/33 (66.7%)` | `76 ms` |
| **`LFM2.5-VL-450M Q4_0`** | `llama-mtmd-cli` (cold CLI) | `11/11` | **`9/11`** | **`8/11`** | **`0.761`** | **`26/33 (78.8%)`** | `404 ms` |

*Honest tradeoff*: `llama-mtmd-cli` wins raw OCR accuracy (`90.9%` vs `81.8%` on `Qwen3-VL-2B`) by retaining native high visual resolution, whereas PocketRT caps `Qwen3-VL` to `768×768` (`576` visual tokens) to keep mobile RAM/latency bounded. Note also that `llama-mtmd-cli`'s wall-clock includes per-invocation process/model reload while PocketRT reuses a warm session.

### 3.3 Multi-Depth Needle Grid (`2K / 4K / 8K` × `5` Depths) — Where the Eval Caught a Real Failure!

| Model | `llama.cpp Q8_0` | `PocketRT Q8_0` | `PocketRT K8V3` (6.0 bpe) | `PocketRT TURBO3_2ZONE` (3.5 bpe Far-K) |
| :--- | :---: | :---: | :---: | :---: |
| **`Qwen3-1.7B Q4_K_M`** | **`15/15 (100%)`** (`14.2s`) | **`15/15 (100%)`** (`40.0s`) | **`15/15 (100%)`** (`40.4s`) | **`0/15 (0.0%)` — FAIL** (`77.3s`) |
| **`LFM2.5-1.2B Q4_K_M`** | `8/15 (53.3%)` (`9.1s`) | `7/15 (46.7%)` (`21.8s`) | `4/15 (26.7%)` (`22.2s`) | **`12/15 (80.0%, 5/5 at 8K)`** (`33.2s`) |

**Why this single table justifies the entire Phase-1 investment:**
1. All 40 synthetic differential suites passed `TURBO3_2ZONE` (`cos > 0.999`) because synthetic Gaussian GGUFs lack Qwen's extreme Key channel outliers.
2. Our falsifiable real-model multi-depth needle eval **immediately exposed** that PocketRT's 3-bit MSE Lloyd-Max `Turbo3` Keys (lacking Google TurboQuant's 1-bit QJL inner-product residual) collapse (`0/15`) on `Qwen3-1.7B`, while **`K8V3`** (8-bit Keys + 3.5-bit Turbo3 Values) holds **`15/15 (100%)`** — and on `LFM2.5-1.2B`, `TURBO3_2ZONE` actually outperformed `Q8_0` (`12/15` vs `8/15`).
3. It also confirmed honestly that on 2K–8K desktop Metal prefills, `llama.cpp` is **`2.5–2.8×` faster** (`14.2s` vs `40.0s`).

---

## 4. Bug Escapes & What They Taught Us About Human-Directed Agent Engineering

Full postmortems live in [`docs/DECISION_LOG.md`](DECISION_LOG.md). Five real escapes illustrate the exact boundary between agent generation speed and human verification oversight:

1. **Suite 38D → Suite 39 Apple `xzone` Heap Corruption (`6ab9312`)**: An agent passed `context_length=256` thinking it was `vocab_size`, overflowing `logits` by 12 bytes and crashing `Suite 39`. **Structural fix**: Added **macOS ASan/UBSan (incl. Metal)** to CI on every PR.
2. **Intermittent Linux Lavapipe `SIGSEGV` (`fad2ee6`)**: `submit_and_wait()` hardcoded a `5.0 s` `vkWaitForFences` timeout without quarantining `device_lost_` or calling `vkDeviceWaitIdle`. When 30-layer `SmolLM2` `TURBO3_2ZONE` prefill crossed `5.0 s` on 4-core CPU Lavapipe, fallback called `vkResetCommandBuffer` on an in-flight command buffer (`VUID-vkResetCommandBuffer-commandBuffer-00045`), crashing `libvulkan_lvp.so` thread `T35`. **Structural fix**: Adaptive `30s/120s` fence timeout, immediate device quarantine + `vkDeviceWaitIdle` drain on timeout and teardown.
3. **"0 Decode Heap Allocations" Telemetry Overclaim (`cfa8683` → `4476184`)**: External probe caught 10 `operator new` calls inside `JumpAheadJsonDecoder::select_next_value_token` invisible to `StaticArena`'s overflow counter. **Structural fix**: Global `operator new` interposition in `Suite 38D`, then eliminated all 10 allocations (`fwd=0, fsm_select=0 (verified)`).
4. **Silent JSON Schema Ignores (`cfa8683`)**: `{"type":["string","null"]}` silently emitted `{}` and `maxItems: 0` forced non-empty arrays. **Structural fix**: Strict fail-closed `PRT_ERR_SCHEMA_INVALID (-8)` + 13 regression cases.
5. **Global Documentation Drift (`5ba1dc1` → `4476184`)**: Fast agent commits left `593.6` vs `609.6`, `37/37` vs `40/40`, `Layer 4/1/3`, and drifting `/N` suite denominators across files. **Structural fix**: Automated CI gate `scripts/check_docs_consistency.py` enforced by `AGENTS.md` Section 2.6.

---

## 5. What Is Still Missing Before `v1.0.0` (No Pretending)

PocketRT is an **honest, verifiable `pre-1.0` (`v0.3.x`) preview**, not yet a frozen production standard. Five concrete items remain before `v1.0.0` (tracked in [`docs/EXTERNAL_REPRO.md`](EXTERNAL_REPRO.md)):

1. **Physical 4GB iPhone 13 raw Jetsam log + demo recording**: Currently `docs/benchmarks/raw/` has `apple_m5_max/` and `honor_win_rt_sm8750/` only; run `./scripts/run_iphone13_jetsam_capture.sh` on a tethered iPhone 13 to archive raw `SIGKILL` vs `phys_footprint` logs.
2. **Independent third-party reproductions**: At least 2 external developers running [`docs/EXTERNAL_REPRO.md`](EXTERNAL_REPRO.md) on their own hardware and posting unedited logs.
3. **1-bit QJL residual or K8-FarZone upgrade for `TURBO3_2ZONE`**: So Qwen2.5/Qwen3 high-norm Keys achieve `15/15` under 2-Zone Quest too (until then, use `Q8_0` or `K8V3`).
4. **Android driver diversity & 15-minute thermal soak logs**: MediaTek Mali-Immortalis and mid-range 6GB–8GB Android captures via `scripts/run_sustained_thermal_bench.sh`.
5. **ABI 1.0 freeze**: Lock `core/include/pocket_rt.h` struct offsets and symbol exports once external feedback settles.

---

*Want to verify or falsify any number in this report? Follow the 3-command guide in [`docs/EXTERNAL_REPRO.md`](EXTERNAL_REPRO.md) — failing logs are just as welcome as passing ones.*
