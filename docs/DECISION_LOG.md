# PocketRT Decision & Bug-Escape Log (`DECISION_LOG.md`)

This log records engineering decisions, external audit catches, bug escapes,
and scope trade-offs chronologically. Every entry links to the commit, test, or
raw log that proved (or disproved) the claim.

---

## 2027-01-02 — Stabilization & Honesty Pass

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
