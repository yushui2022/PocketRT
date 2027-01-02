# PocketRT Support Matrix (Tiered Maintenance Policy)

To keep verification honest and maintenance sustainable, PocketRT separates
**CI-gated Tier-1 combinations** from **Experimental Tier-2 paths**. Only Tier-1
cells are backed by continuous real-model CI checks.

---

## Tier 1 — Supported (CI-Gated Real GGUF + ASan/UBSan)

| Model Family | Reference GGUF | Metal (macOS / iOS) | Arm64 NEON | Linux Vulkan (Lavapipe) | Verification Gate |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`qwen2`** | `Qwen2.5-0.5B-Instruct Q4_0` | ✅ CI + Parity | ✅ CI + Parity | ✅ Covered via Suite | `run_real_model_e2e_ci.py` + `run_real_model_parity_check.py` |
| **`llama`** | `SmolLM2-135M-Instruct Q4_K_M` | ✅ CI + Parity | ✅ CI + Parity | ✅ CI Live (`--require-vulkan`) | `run_real_model_e2e_ci.py` + `run_real_model_parity_check.py` |
| **`lfm2` (VLM)** | `LFM2.5-VL-450M Q4_0` + `mmproj` | ✅ CI (`--with-vlm`) | ✅ Fallback | Experimental | `run_real_model_e2e_ci.py --with-vlm` (macOS) |

*Real-model verification logs archived in `docs/benchmarks/raw/apple_m5_max/`:*
- *Internal parity & soak (`real_model_parity_soak_v031.log` via `scripts/run_real_model_parity_check.py`): `Qwen2.5-0.5B` & `SmolLM2-135M` achieved `EXACT` greedy parity (`NEON == Metal`), while `Qwen3-1.7B`, `LFM2.5-1.2B`, and `MiniCPM-V-4.7-1B` diverged only after `lcp=18..61` chars from `Q4_K`/BF16 rounding; all 5 passed 10-turn soak (`d <= +0.1 MB`, `arena_ovf=0`), independent JSON Schema validation, and `3/3` fail-closed rejections. Every PR now also runs a 20-turn sequential decode soak (`Gate 11`) in Apple Silicon CI.*
- *Head-to-head task-level parity vs. upstream `llama.cpp 1.2.0-dev` (`llamacpp_quality_parity_v031.log` via `scripts/eval_llamacpp_quality_parity.py`): `LFM2.5-1.2B` achieved `16/16 (100%)` exact greedy match, `SmolLM2-135M` `13/16` (`TokenF1=0.962`), `Qwen3-1.7B` `14/16` (`TokenF1=0.896`), `Qwen2.5-0.5B` `9/16` (`TokenF1=0.844`, matching `llama.cpp`'s own `Q8_0 vs FP16 = 9/16`). On 11 real SROIE/Asprise receipts, `Qwen3-VL-2B` (`768px / 576 vtok`) achieved `27/33 (81.8%)` field accuracy vs `llama-mtmd-cli`'s higher-res `30/33 (90.9%)`.*

---

## Tier 2 — Experimental (Synthetic Oracle + Spot-Checked; Test on Target Device)

- **Additional LLM/VLM families**: `Qwen3-VL-2B`, `Qwen3.5-0.8B/2B/4B`, `MiniCPM5-1B`, `Llama-3.2-1B`, `Gemma-2/3/4` (`Gemma-4-E2B` runs CPU/NEON + Metal; `TURBO3_2ZONE`/`LastKV` disabled on Gemma-4 Metal), `Phi-3.5/4-mini`, `Mistral`/`Ministral-3-3B`, `Granite-4.2-3B`, `DeepSeek-R1-Distill`, `SmolVLM2`.
- **Flash-streamed Sparse MoE**: `Qwen3.5-35B-A3B` (`qwen35moe`), `Qwen4-35B-A3B` (`qwen4exp`, HC/PLE/QSA/MTP). Verified by synthetic Oracle (`Suites 10, 26, 28, 40`) and project-measured M5 Max / Redmi K70 logs; not run on every PR CI.
- **Android Hardware Vulkan (`Adreno` / `Mali`)**: 58 SPIR-V shaders execute live in CI on **Mesa Lavapipe** software Vulkan 1.3 and passed HONOR WIN RT (`SM8750` / Adreno 830) spot runs. MediaTek Mali-Immortalis and older Adreno 6xx drivers remain unverified in CI.
- **Qualcomm QNN Hexagon HTP Plugin (`libpocketrt_qnn.so`)**: Clean-room ABI wrapper tested in CI against a fake provider (`Suites 20, 30, 32, 33, 35, 37`) plus archived HONOR WIN RT `SM8750` logs (`docs/benchmarks/raw/honor_win_rt_sm8750/`). Requires Qualcomm system libraries (`libQnnHtp.so`, `libcdsprpc.so`) on device.
- **KV Compression Modes**: `Q8_0` is the safest default (`15/15` on `Qwen3-1.7B` 2K–8K × 5-depth needle, matching `llama.cpp Q8_0`). **`K8V3`** (8-bit Keys + 3.5-bit Values, `6.0 bpe`) also achieved **`15/15 (100%)`** on `Qwen3-1.7B` 2K–8K needle. **Important caveat (`llamacpp_quality_parity_v031.log`)**: 3.5-bit Key modes (`TURBO3` and `TURBO3_2ZONE` Far-Zone, currently implemented without a 1-bit QJL inner-product residual) scored **`12/15 (80%)`** on `LFM2.5-1.2B` (`5/5` at 8K), **but collapsed (`0/15`) on `Qwen3-1.7B`** due to high-norm Qwen Key outliers. Use `Q8_0` or `K8V3` on `Qwen2.5`/`Qwen3`; treat `TURBO3`/`TURBO3_2ZONE` and `LastKV` (`N -> 1L`) as experimental until validated on your target model and prompts.

---

## Tier 3 — Explicit Non-Goals

- Full 100+ architecture parity with `llama.cpp`, audio/TTS/diffusion pipelines, or multi-tenant server batching.
- Unvalidated arbitrary JSON Schema keywords (rejected fail-closed with `PRT_ERR_SCHEMA_INVALID (-8)`).
- Pre-1.0 binary drop-in ABI compatibility across mismatched header/library versions (always ship matching header + binary until `1.0.0`).
