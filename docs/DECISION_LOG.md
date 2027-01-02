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

### Bug Escape #7: Intermittent Linux Lavapipe `exit 139` (`SIGSEGV`) on `SmolLM2` Vulkan E2E (`5881eb3`)
- **Caught by**: Linux `ubuntu-24.04` CI (`run 53279957854`) on docs-only commit `5881eb3` (exact same C++/Python/shader code passed `run 53278583517` 4/4 green in 22.4s; `53279957854` crashed at 23.2s with buffered stdout).
- **Investigation**: Audited `TURBO3_2ZONE` / `Quest` / `kv_write_turbo3` / `gqa_2zone_quest` / `argmax_f32` / `session_kvsnap` bounds and ran the exact `SmolLM2-135M` 7/9–9/9 sequence under macOS ASan+UBSan (`0` errors). Identified a real teardown hazard: `run_real_model_e2e_ci.py --secondary-only` performed 3 `dlopen("libvulkan.so.1")` / `dlclose()` cycles (`probe_capabilities()`, Engine 1, Engine 2) against Mesa Lavapipe (`libvulkan_lvp` + LLVM) inside one process.
- **Fix**: Pin `libvulkan.so` with `RTLD_NODELETE` (skipping `::dlclose` while still destroying every `VkDevice`/`VkInstance` and GPU buffer cleanly) and enable `PYTHONFAULTHANDLER=1 python3 -u` in the CI step so any future signal prints the exact step and stack trace.
- **Honest caveat**: Because the original failure was intermittent and lacked a core dump, treat `dlclose`/Lavapipe teardown as the primary mitigated cause rather than a proven sole cause until confirmed across multiple Linux CI runs.

### Scope & Governance Decisions
- **Froze new model families**; created tiered [`docs/SUPPORT_MATRIX.md`](SUPPORT_MATRIX.md).
- **Tightened iOS `arm64` binary delta CI gate** from `6.0 MB` to **`800 KB` (`819,200` B)** (`audit_binary_size.sh`); reconciled `+609.6 KB` everywhere (live CI `run 53274432019`).
- **Replaced static green CI badge** with live GitHub Actions badge and added `scripts/check_docs_consistency.py` to block count/link/badge drift automatically.
- **Disclosed raw-log gap**: `docs/benchmarks/raw/` currently covers `apple_m5_max/` and `honor_win_rt_sm8750/` only; 4GB iPhone 13 raw logs remain pending re-capture.
- **Normalized Oracle headers** to `[Suite 01] .. [Suite 40]` with no hardcoded `/N` denominator.
