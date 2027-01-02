# PocketRT Decision, Intervention & Bug-Escape Log (`DECISION_LOG.md`)

This log records engineering decisions, human director interventions, external
audit catches, bug escapes, and scope trade-offs chronologically. Every entry
links to the commit, CI run, or raw log that proved (or disproved) the claim.

---

## Project Experiment Telemetry (Snapshot: `2026-12-29` → `2027-01-02`, 5 Calendar Days)

- **Scale**: `137+` commits (`39 / 24 / 12 / 24 / 38` per day), `83` merged PRs, `5` git authors (`Orlando Liu` + 4 community contributors: `xwhder` Vulkan shaders, `Amamiya` SM8750 bring-up, `tbs567-rgb`, `Aster`).
- **Codebase Breakdown** (tracked lines on `fad2ee6`): `42,602` C++20/Obj-C++ core & backends, `14,134` handwritten Metal/GLSL shaders, `23,381` Swift/Kotlin/Java/Python SDKs & showcase apps, `23,396` tests/oracle/fuzz/scripts/CI (`103,513` handwritten lines total, explicitly excluding `23,961` generated SPIR-V words in `generated_spirv.hpp`).
- **API / Token Cost Accounting**: Interactive coding-agent token spend was not metered per session during Days 1–5 (logged honestly as untracked; future sessions record major intervention milestones below).

## Human Director Intervention Log

| Date | Agent Proposal / Trajectory | Human Director Intervention / Veto | Verified Outcome |
| :--- | :--- | :--- | :--- |
| 2026-12-29 | Initially planned surgical trim of `ggml` + Arm `KleidiAI` (`plan.md`). | Enforced zero-dependency single-header C ABI + strict binary budget & clean-room MIT core; later required explicit provenance clarification in `NOTICE` and `PRT_BACKEND_ARM_NEON` alias. | Independent C++20 runtime (`+609.9 KB` iOS `arm64` delta vs `< 800 KB` CI gate), `0` network symbols, honest `NOTICE`. |
| 2026-12-30 | Generated synthetic Starbucks/FamilyMart receipts to demo JSON extraction. | **Vetoed** synthetic receipts (*"感觉不对！是你自己做的，给真实的"*); required real scanned receipts + simulator/device validation. | Archived 11 real receipts (10 ICDAR-2019 SROIE + 1 Asprise photo) in `tests/fixtures/receipts/` & `scripts/bench_receipt_extraction.py`. |
| 2026-12-31 | Proposed chasing vendor-proprietary NPU assembly (Hexagon HMX / Dimensity Neuron) to match `MobiInfer` peak 35B speed. | **Vetoed** proprietary NPU chase to protect `< 1 MB` cross-platform footprint; redirected focus to mobile chat UX, structured JSON reliability, and 1B–3B phone models. | QNN stayed a separate `dlopen` optional plugin (`0 B` in core iOS/Android binaries); core remained standard-GGUF portable. |
| 2027-01-01 | Maintained tight `600 KB` marketing headline while adding features & new models rapidly. | Raised binary gate explicitly to **`< 800 KB`** (*"放宽到 800KB 是为了完善项目而不是变成一个 demo"*), while inviting multiple harsh external AI audits. | `scripts/audit_binary_size.sh` tightened from `6.0 MB` to `800 KB` (`819,200 B`); eliminated silent marketing-vs-gate drift. |
| 2027-01-02 | Agents kept expanding model families and paper features while leaving `Suite 39` xzone crash, `c_api.cpp` missing `try/catch`, stale docs, and unverified real-model parity behind. | **Froze new model families**; ordered convergence sprint (*"把快速扩张的病根完善掉"*) + open `llama.cpp` task-level quality parity & multi-depth needle evals. | 4 monoliths split (`<= 1,681` lines), `fsm_select=0` real `operator new`, macOS+Linux ASan+2,008-input Fuzz, Vulkan `VK_TIMEOUT` UAF fixed, real `Qwen3` `TURBO3_2ZONE` 0/15 failure caught & documented. |

---

## 2027-01-02 — Stabilization, Real-Model Parity & Honesty Pass

### Bug Escape #1: `Suite 38D` `logits(256)` 12-Byte Heap Overflow → `Suite 39` xzone Crash
- **Reported by**: External AI review running `./scripts/run_tests_and_bench.sh` on macOS M5 Max (`EXC_BREAKPOINT` inside `libsystem_malloc` xzone freelist during `Suite 39`).
- **Root cause**: My own `Suite 38D` edit (`cfa8683`) allocated `std::vector<float> logits(256)` assuming the 7th parameter of `build_test_multimodal_gguf(..., 256)` was `vocab_size`. It was `context_length`; the fixture had `259+` tokens, causing a 12-byte heap-buffer-overflow past `logits` that corrupted macOS `xzone` before `Suite 39` ran.
- **Fix**: `6ab9312` sizes `emb` and `logits` from `eng.hparams().hidden_dim` / `eng.hparams().vocab_size`.
- **Structural prevention**: Added **macOS ASan + UBSan** directly to `.github/workflows/ci.yml` alongside Linux ASan/UBSan.

### Bug Escape #2: Backend Fallback Flags Dropped (`attn_sliding_window_`, `attn_skip_kv_write_`)
- **Caught by**: Linux `ubuntu-24.04` CI (`run 53273362879`) — `Suite 39` dropped from `0.9999` (ARM64) to `0.9950` (x86_64 scalar fallback).
- **Root cause**: All 4 backend delegators (`ArmNeonCpuBackend`, `MetalBackend`, `VulkanDynamicBackend`, `QnnHtpLlmBackend`) forwarded `gqa_attention_q8kv(...)` to their inner fallback without forwarding `attn_sliding_window_` and/or `attn_skip_kv_write_`.
- **Fix**: `8ca2d5f` forwards and resets both flags across all 4 delegators. Linux Mesa Lavapipe CI (`run 53274432019`) turned **4/4 green**.

### Bug Escape #3: Silent JSON Schema Ignores & `maxItems: 0` Clamping
- **Reported by**: External AI review probes (`{"type":["string","null"]}` → `{}`, `{"type":"array","items":{"type":"string"},"maxItems":0}` → `["...`).
- **Root cause**: `JumpAheadJsonDecoder::build_spec_from_node` defaulted unknown/array `type` to `"object"`, clamped `maxItems` to `[1, 16]`, and ignored unsupported keywords (`$ref`, `anyOf`, `oneOf`, `allOf`, `pattern`, `uniqueItems`, `minItems`).
- **Fix**: `cfa8683` enforces fail-closed validation returning `PRT_ERR_SCHEMA_INVALID (-8)` on unsupported constructs, handles `maxItems: 0` by emitting `"[]"`, and adds 13 regression cases in `Suite 38D`.

### Measurement Correction #4: `DecodeAllocationTracker` Naming vs. Real `operator new`
- **Reported by**: External AI review probe showing `select_next_value_token` performed real heap allocations while `DecodeAllocationTracker` stayed `0`.
- **Finding**: Confirmed — `DecodeAllocationTracker` only increments on `StaticArena` overflow inside `DecodeNoMallocGuard`.
- **Fix**: `cfa8683` clarified comments in `core/include/pocket_rt.h`, `memory_budget.hpp`, `README.md`, and `docs/README.zh-CN.md`, and added real global `operator new` interposition in `Suite 38D` reporting honestly: `fwd=0, fsm_select=10 (honest)`.

### Measurement Correction #5: `LFM2.5-2.6B` Truncated Eval & `Granite-4.2-3B` Loop False Positive
- **Finding**: `LFM2.5-2.6B` template emits concise `<think>`/explanation before the final answer letter; `scripts/bench_small_models_eval.py` had `max_tok=8`, causing fake `MMLU 14/30`, `CEval 11/30`. Raising `max_tok=160` + `parse_mcq()` yielded `GSM8K=30/30, MMLU=27/30, CEval=20/30, 16T mem=5/5, loops=0/16` (`docs/benchmarks/raw/apple_m5_max/lfm25_26b_eval_v031_recheck.log`). `Granite-4.2-3B` loop counter dropped `7/16 -> 0/16` (`mem=3/5`, `T16` still missed `1200` vs `120 元/天`).

### Kernel Telemetry Finding #6: Metal `IOGPU` Marks Entire No-Copy KV `MTLBuffer` as `MINCORE_INCORE`
- **Finding**: After switching `kv_cache_allocated_bytes` from formulaic `committed_bytes()` to OS `mincore()`, `Ministral-3-3B` (`ctx=32768`, `ptok=538`) still showed `kv_mincore=1248.0 MB` vs `phys=218.0 MB` on Metal (while NEON showed `kv_mincore=21.1 MB`, `phys=126.4 MB`). Isolated 2-second probe confirmed Apple `IOGPU` marks all pages of a bound `newBufferWithBytesNoCopy` `MTLBuffer` as `MINCORE_INCORE` after even a 4-byte GPU write, while XNU compresses zero/low-entropy backing pages in `phys_footprint`.
- **Archive**: `docs/benchmarks/raw/apple_m5_max/ministral3_3b_mincore_recheck.log`.
- **Follow-up**: Chunked/growing Metal KV `MTLBuffer` binding (deferred until after CI stabilizes).

### Bug Escape #7: Intermittent Linux Lavapipe `SIGSEGV` on `TURBO3_2ZONE` (`SmolLM2` Gate 9 & `Suite 31`)
- **Caught by**: Linux `ubuntu-24.04` CI (`run 53279957854`, `run 53281851152`, `run 53283640892`, `run 53285040435`) — identical C++/shader binaries passed `run 53278583517` 4/4 green, then hit intermittent `SIGSEGV` on Mesa Lavapipe (`LLVM 20.1.2`, 4 worker threads) during `TURBO3_2ZONE` (`eg2.chat` at `run_real_model_e2e_ci.py:292` and `Suite 31`), while Linux ASan+UBSan (non-Vulkan) and macOS ASan+UBSan (`SmolLM2` 7–9 probe + 40/40 Oracle) stayed 0-error.
- **Root cause (confirmed via live ASan backtrace in `run 53285040435`)**:
  - `VulkanDynamicBackend::submit_and_wait()` (`backends/vulkan/vulkan_llm_graph_sync.hpp`) used a hardcoded **`5.0 s` (`5,000,000,000 ns`)** `vkWaitForFences` timeout and returned `false` on `VK_TIMEOUT` **without** marking `device_lost_` or draining the queue; `cleanup()` / `destroy_llm_graph()` also omitted `vkDeviceWaitIdle`.
  - On 4-core CPU Mesa Lavapipe, a single 30-layer `SmolLM2` `TURBO3_2ZONE` prefill submit (or heavy `Suite 31` chunk) fluctuates around `4.8–5.5 s`. Whenever it crossed `5.0 s`, `wait_for_fences` returned `VK_TIMEOUT`, `forward_llm_unified_graph()` returned `false`, and `model_runtime.cpp` immediately fell back to per-op Vulkan `submit_single()`, calling **`vkResetCommandBuffer(cmd_buf_, 0)` while `cmd_buf_` was still executing on Lavapipe's queue worker thread (`T35`)** — a direct Vulkan spec violation (`VUID-vkResetCommandBuffer-commandBuffer-00045`) causing UAF `SIGSEGV` inside `libvulkan_lvp.so`.
- **Fix**:
  1. Loaded `vkDeviceWaitIdle` in `VkFnTable`, detected software CPU Vulkan ICDs (`VK_PHYSICAL_DEVICE_TYPE_CPU`), raised `submit_and_wait()` fence timeout to `30 s` on real GPUs / `120 s` on software CPU ICDs, quarantined `device_lost_ = true` + drained via `vkDeviceWaitIdle` on any `VK_TIMEOUT`, and added `vkDeviceWaitIdle` to `cleanup()` (under `gpu_mu_`), `destroy_llm_graph()`, and `destroy_vit_graph_slot()`.
  2. Pinned `libvulkan.so` with `RTLD_NODELETE` (`88f83b8`) and placed `VulkanDynamicBackend` in the TU anonymous namespace (eliminating GCC `-Wsubobject-linkage` warnings).
  3. Kept unbuffered Oracle `stdout` + Linux `SIGSEGV` `backtrace_symbols_fd` (`-rdynamic`) and zero-apt ASan `handle_segv=1` fallback on Linux E2E failure so any future native crash is diagnosed in one CI pass.

### Finding #8: Real-Model `PocketRT vs. llama.cpp` Quality Parity & Silent `TURBO3_2ZONE` Failure on Qwen3
- **Eval harness**: Added open, reproducible [`scripts/eval_llamacpp_quality_parity.py`](../scripts/eval_llamacpp_quality_parity.py) comparing identical SHA-256 GGUFs and identical raw prompts against `llama.cpp 1.2.0-dev` (`llama-completion` & `llama-mtmd-cli`), archived verbatim in [`docs/benchmarks/raw/apple_m5_max/llamacpp_quality_parity_v031.log`](benchmarks/raw/apple_m5_max/llamacpp_quality_parity_v031.log).
- **Greedy Output Parity (16 prompts, `temp=0.0`)**:
  - `LFM2.5-1.2B-Instruct Q4_K_M`: **`16/16 (100.0%)` Exact**, `TokenF1=1.0000` vs `llama.cpp Q8_0` & `FP16` on both Metal and Arm64 NEON.
  - `SmolLM2-135M Q4_K_M`: **`13/16 (81.2%)` Exact**, `TokenF1=0.9618` vs `llama.cpp FP16` (matching `llama.cpp`'s own `Q8_0 vs FP16 = 13/16`).
  - `Qwen3-1.7B Q4_K_M`: **`14/16 (87.5%)` Exact**, `TokenF1=0.8958` vs `llama.cpp FP16` (`NEON vs llama.cpp Q8_0 = 14/16, 0.9137`); transparently logged `math_add` Metal rounding flip (`'17'` vs `'45'`).
  - `Qwen2.5-0.5B Q4_0`: **`9/16 (56.2%)` Exact**, `TokenF1=0.8441` vs `llama.cpp Q8_0` (matching `llama.cpp`'s own `Q8_0 vs FP16 = 9/16, 0.8167`).
- **SROIE 11-Receipt Extraction F1 (`PocketRT` vs `llama-mtmd-cli --json-schema`)**:
  - Exposed missing `max_image_slices` parameter in `sdk-python/pocketrt.py` (`Qwen3-VL-2B` jumped from `448px / 196 vtok / 72.7%` to `768px / 576 vtok / 81.8%`: `ValidJSON=11/11`, `Date=11/11`, `Total(±0.05)=10/11`, `33-Field-Acc=27/33`, `548 ms` warm session).
  - `llama-mtmd-cli` scored higher on native higher resolution (`30/33 = 90.9%`, `Total(±0.05)=11/11`, `2,718 ms` cold CLI); `LFM2.5-VL-450M` scored `22/33 (66.7%, 76 ms)` vs `llama-mtmd-cli` `26/33 (78.8%, 404 ms)`.
- **Silent Failure Caught — Multi-Depth Needle Grid (`2K/4K/8K` × `5` depths = 15 cells)**:
  - `Qwen3-1.7B Q4_K_M`: `llama.cpp Q8_0 = 15/15`, `PocketRT Q8_0 = 15/15`, **`PocketRT K8V3 = 15/15 (100.0%)`**, **but `PocketRT TURBO3_2ZONE = 0/15 (0.0%)`**!
  - `LFM2.5-1.2B Q4_K_M`: `llama.cpp Q8_0 = 8/15 (53.3%)`, `PocketRT Q8_0 = 7/15 (46.7%)`, `PocketRT K8V3 = 4/15 (26.7%)`, **`PocketRT TURBO3_2ZONE = 12/15 (80.0%, 5/5 at 8K)`**!
  - **Root cause**: PocketRT's `Turbo3` implements the 3-bit MSE Lloyd-Max stage (`14 B / 32 elems`) without Google TurboQuant's 1-bit QJL inner-product residual; on `Qwen2.5`/`Qwen3` high-norm Key distributions, 3-bit Key RMS error injects large softmax logit noise, whereas `K8V3` (8-bit Keys + 3.5-bit Turbo3 Values) achieves `15/15`. Synthetic Gaussian Oracle suites missed this completely — validating the need for real-model task-level evals.
  - **Action**: Updated `docs/SUPPORT_MATRIX.md` and READMEs to explicitly recommend `Q8_0` or `K8V3` on `Qwen2.5`/`Qwen3` and warn against `TURBO3`/`TURBO3_2ZONE` on Qwen keys until QJL residual or K8-FarZone support is added.

### Finding #9: Post-`v0.3.2` Code Audit — JSON FSM Practicality Gaps & 2K–8K Metal Prefill Profiling
- **Audit catches**: Independent source audit of `v0.3.2` (`dfdfaaf`) flagged four concrete engineering gaps: (1) JSON FSM lacked streaming cross-BPE UTF-8 validation (blocking rare CJK / 4-byte Emoji split across BPE tokens) and counted raw bytes rather than Unicode codepoints for `maxLength`, (2) non-`required` object properties were still emitted unconditionally and nullable primitive unions `["T","null"]` were rejected, (3) per-`Frame` `FixedStr<264>` inflated stack copy size while capping `maxLength` at `256` B / `maxItems` at `16`, and (4) `2K–8K` Metal prefill (`40.0 s` on `Qwen3-1.7B` 15-cell needle) trailed `llama.cpp` (`14.2 s`).
- **Fixes shipped**:
  1. **Zero-Alloc Single-Leaf `FsmState` + Streaming UTF-8 + Optional/Nullable JSON**: Moved `FixedStr<1024>` out of `Frame` into `FsmState` (~`9×` smaller `FrameStack`), implemented cross-BPE RFC 3629 streaming UTF-8 + codepoint `maxLength` (`1..1024`, default `128`, rejecting split UTF-16 surrogates & split U+201C/U+201D smart quotes), genuine optional non-`required` object fields (`OBJ_OPT_CHOICE` / `OBJ_OPT_KEY` with unique-prefix Jump-Ahead), nullable primitive unions `["<primitive>","null"]` + nullable `enum`, and `maxItems` `0..32` (default `8`) — keeping `Suite 38D` **`fwd=0, fsm_select=0`** real `operator new` calls and adding only **`+0.1 KB`** to the linked iOS `arm64` Mach-O delta (`+609.8 KB -> +609.9 KB`; Android JNI `.so` `1,812.7 -> 1,816.7 KB`). Verified on real `Qwen3-1.7B` (`{'shop':'金龍茶室','badge':'🎉龍年','coupon':None}` omitting optional `note` in 9 steps / `46.8 ms`, and including `'note':'少冰去糖'` in 12 steps / `61.2 ms`) and 5-model parity check (`5/5 PASS`).
  2. **Adaptive `prefill_chunk_limit_` & Honest Kernel Bottleneck Diagnosis**: Replaced fixed `256` chunk cap with `EngineImpl::recommended_prefill_chunk_limit()` (`128` on `4GB_STRICT`/Gemma-4 PLE, `256` on `6GB_BALANCED`, `512` on `8GB_PRO` dense/hybrid with `arena <= max_dirty_ram_bytes / 4` guard). Re-benchmarking `Qwen3-1.7B` 2K–8K × 5 needle on M5 Max improved `Q8_0` from `40.0 s -> 38.6 s` (`-3.5%`, `15/15`), `K8V3` from `40.4 s -> 38.0 s` (`-5.9%`, `15/15`), and `2ZONE` from `77.3 s -> 74.2 s`. Profiling confirmed the remaining `~2.6×` gap vs. `llama.cpp` (`14.7 s`) is compute-bound inside Metal `prt_gemm_sg64x32` (`BN=32`) and scalar per-key `prt_gqa_flash_prefill` (deferred cleanly to `v0.4` rather than rushing risky shader rewrites during stabilization).

### Structural Debt Reduction (Post-Audit Convergence)
- **Zero-Alloc Constrained JSON FSM**: Replaced heap-allocated `std::vector<Frame>` / `std::string` candidate copies inside `JumpAheadJsonDecoder::select_next_value_token` with inline trivially-copyable `FixedStr<264>` + `FrameStack` + single-winner re-apply. `Suite 38D` global `operator new` interposition now asserts **`fwd=0, fsm_select=0 (verified)`** (down from `10`).
- **Modularized 4 Backend/Plugin Monoliths (`+0.0 KB` binary delta)**: Split `arm_neon_cpu_backend.cpp` (`4,194 → 1,057 / 1,462 / 1,681`), `metal_backend.mm` (`4,118 → 1,659 / 1,427 / 1,037`), `vulkan_llm_graph.hpp` (`3,321 → 1,470 / 1,161 / 693`), and `pocketrt_qnn_htp_wrapper.cpp` (`2,993 → 1,572 / 548 / 879`).
- **Expanded Safety, Fuzzing & Global Consistency**: Added `PRT_CAPI_TRY` to `prt_probe_capabilities`/`prt_session_reset`/`destroy` entrypoints, expanded standalone ASan+UBSan fuzzing to `2,008` inputs across 4 targets (JSON/FSM stepping, magic-seeded GGUF, Tokenizer, `ImagePipeline`), normalized `run_real_model_e2e_ci.py` labels (`[PASS 01]..[PASS 10]`), reconciled `docs/ARCHITECTURE.md` + GitHub Repo About (`+609.6 KB`, `<800 KB` gate), and extended `scripts/check_docs_consistency.py` across `ARCHITECTURE.md`, `llms.txt`, `SKILL.md`, and `run_real_model_e2e_ci.py`.

### Scope & Governance Decisions
- **Froze new model families**; created tiered [`docs/SUPPORT_MATRIX.md`](SUPPORT_MATRIX.md).
- **Tightened iOS `arm64` binary delta CI gate** from `6.0 MB` to **`800 KB` (`819,200` B)** (`audit_binary_size.sh`); reconciled `+609.6 KB` everywhere (live CI `run 53274432019`).
- **Replaced static green CI badge** with live GitHub Actions badge and added `scripts/check_docs_consistency.py` to block count/link/badge drift automatically.
- **Disclosed raw-log gap**: `docs/benchmarks/raw/` currently covers `apple_m5_max/` and `honor_win_rt_sm8750/` only; 4GB iPhone 13 raw logs remain pending re-capture.
- **Normalized Oracle headers** to `[Suite 01] .. [Suite 40]` with no hardcoded `/N` denominator.
