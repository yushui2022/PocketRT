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

*Real-model parity soak (`docs/benchmarks/raw/apple_m5_max/real_model_parity_soak_v031.log`) additionally ran on Apple M5 Max via `scripts/run_real_model_parity_check.py`: `Qwen2.5-0.5B` & `SmolLM2-135M` achieved `EXACT` greedy parity (`NEON == Metal`), while `Qwen3-1.7B`, `LFM2.5-1.2B`, and `MiniCPM-V-4.7-1B` diverged only after `lcp=18..61` chars from `Q4_K`/BF16 rounding; all 5 passed 10-turn soak (`d <= +0.1 MB`, `arena_ovf=0`), independent JSON Schema validation, and `3/3` fail-closed rejections.*

---

## Tier 2 — Experimental (Synthetic Oracle + Spot-Checked; Test on Target Device)

- **Additional LLM/VLM families**: `Qwen3-VL-2B`, `Qwen3.5-0.8B/2B/4B`, `MiniCPM5-1B`, `Llama-3.2-1B`, `Gemma-2/3/4` (`Gemma-4-E2B` runs CPU/NEON + Metal; `TURBO3_2ZONE`/`LastKV` disabled on Gemma-4 Metal), `Phi-3.5/4-mini`, `Mistral`/`Ministral-3-3B`, `Granite-4.2-3B`, `DeepSeek-R1-Distill`, `SmolVLM2`.
- **Flash-streamed Sparse MoE**: `Qwen3.5-35B-A3B` (`qwen35moe`), `Qwen4-35B-A3B` (`qwen4exp`, HC/PLE/QSA/MTP). Verified by synthetic Oracle (`Suites 10, 26, 28, 40`) and project-measured M5 Max / Redmi K70 logs; not run on every PR CI.
- **Android Hardware Vulkan (`Adreno` / `Mali`)**: 58 SPIR-V shaders execute live in CI on **Mesa Lavapipe** software Vulkan 1.3 and passed HONOR WIN RT (`SM8750` / Adreno 830) spot runs. MediaTek Mali-Immortalis and older Adreno 6xx drivers remain unverified in CI.
- **Qualcomm QNN Hexagon HTP Plugin (`libpocketrt_qnn.so`)**: Clean-room ABI wrapper tested in CI against a fake provider (`Suites 20, 30, 32, 33, 35, 37`) plus archived HONOR WIN RT `SM8750` logs (`docs/benchmarks/raw/honor_win_rt_sm8750/`). Requires Qualcomm system libraries (`libQnnHtp.so`, `libcdsprpc.so`) on device.
- **KV Compression Modes**: `Q8_0` is the safest default. `Turbo3`, `K8V3`, `TURBO3_2ZONE` + Quest, and `LastKV` (`N -> 1L`) pass synthetic numerical parity and spot needle checks; real-task quality drift on your prompts must be validated before shipping.

---

## Tier 3 — Explicit Non-Goals

- Full 100+ architecture parity with `llama.cpp`, audio/TTS/diffusion pipelines, or multi-tenant server batching.
- Unvalidated arbitrary JSON Schema keywords (rejected fail-closed with `PRT_ERR_SCHEMA_INVALID (-8)`).
- Pre-1.0 binary drop-in ABI compatibility across mismatched header/library versions (always ship matching header + binary until `1.0.0`).
