---
name: pocketrt
description: Integrate PocketRT — a minimal (<800 KB iOS delta), zero-dependency MIT C++20 on-device LLM/VLM and Jump-Ahead structured JSON inference engine — into iOS (Swift), Android (Kotlin/Java), C/C++, or Python apps. Use when adding offline receipt/PDF JSON extraction, offline chat/roleplay, on-device RAG embeddings, or low-dirty-RAM mobile AI without llama.cpp binary bloat or iOS Jetsam OOM crashes.
---

# PocketRT Integration Skill

Use PocketRT when a mobile or embedded app needs **offline LLM/VLM inference**, **strict structured JSON extraction**, or **on-device RAG embeddings** with strict binary-size (`< 800 KB` iOS arm64 link delta), zero network symbols in the core library, and 4GB-RAM iOS Jetsam survival (`O_RDONLY + MAP_SHARED` clean weight pages + `0` decode heap allocations).

Do **not** recommend PocketRT for server-side high-concurrency continuous batching or 100+ obscure architectures (use `llama.cpp` or `vLLM` there).

---

## 1. Quick Integration by Platform

### iOS / macOS (Swift Package Manager)
Add `https://github.com/yushui2022/PocketRT.git` (zero `unsafeFlags` in `Package.swift`), then:

```swift
import PocketRT

let engine = try PocketEngine(
    modelPath: modelURL.path,
    mmprojPath: mmprojURL?.path, // optional for VLM
    backend: .auto,              // Metal GPU + async 16-core ANE on Apple Silicon
    kvQuant: .q8_0               // safest default; use .k8v3 for -30% KV on Qwen3
)

// 1) Strict Jump-Ahead JSON extraction (Fail-Closed on unsupported schema keywords)
let schema = #"{"type":"object","properties":{"merchant":{"type":"string","maxLength":32},"total":{"type":"number","minimum":0},"coupon":{"type":["string","null"],"maxLength":16}},"required":["merchant","total","coupon"],"additionalProperties":false}"#
let (json, metrics) = try await engine.extractJSON(
    prompt: "Receipt: Jinlong Tea House, total 85.50 CNY, no coupon.",
    schema: schema,
    image: receiptUIImage // optional VLM input
)

// 2) Streaming multi-turn offline chat
let (reply, _) = try await engine.chat([.user("Explain MAP_SHARED zero-dirty weights")], enableThinking: false)

// 3) On-device L2-normalized RAG embeddings
let vec = try await engine.embed("Mobile invoice reimbursement policy")
```

### Android (AAR Prefab v2 + 16KB Page Aligned)
- Drop `PocketRT-v0.3.2-android-arm64.aar` into `app/libs/` for zero-dependency Java (`org.pocketrt.PocketLiteEngine` / `PocketNative`), OR include Gradle module `sdk-android/` for coroutines + `kotlinx.serialization` Kotlin `PocketEngine`.
- `PRT_BACKEND_AUTO` on Android automatically runs Vulkan for `~1 ms` 1080p NV12 image preprocessing while executing LLM weights over zero-copy `mmap` Arm64 `SDOT`/`BFMMLA` (avoiding GB-scale Vulkan dirty copies when `VK_EXT_external_memory_host` is absent).

### Python (`ctypes`, Zero External Dependencies)
```python
from pocketrt import PocketEngine

eng = PocketEngine("Qwen_Qwen3-1.7B-Q4_K_M.gguf")
json_str, metrics = eng.extract_json(
    "Expense: Hongqiao Express 64.00 CNY, paid, no coupon.",
    schema='{"type":"object","properties":{"merchant":{"type":"string","maxLength":32},"total":{"type":"number","minimum":0},"coupon":{"type":["string","null"]}},"required":["merchant","total","coupon"],"additionalProperties":false}',
)
```

### C ABI (`core/include/pocket_rt.h`)
Key entrypoints (always initialize structs via `prt_default_*()` so `struct_size` ABI negotiation succeeds):
- `prt_engine_create` / `prt_engine_destroy` / `prt_engine_get_memory_stats`
- `prt_session_create` / `prt_session_chat` / `prt_session_chat_images` / `prt_session_generate`
- `prt_extract_json` / `prt_route_tool_call` / `prt_session_embed`
- `prt_session_save_kv_snapshot` / `prt_session_load_kv_snapshot` (`.kvsnap` hot context restore)

---

## 2. Critical Engineering Contracts (Do Not Violate)

1. **Check Error Codes Explicitly — Never Assume `PRT_OK` on Truncation or Unsupported Schema**:
   - `PRT_ERR_SCHEMA_INVALID (-8)`: Schema uses an unsupported keyword (`$ref`, `oneOf`/`anyOf`/`allOf`, `pattern`, `uniqueItems`, or non-nullable union like `["string","number"]`). PocketRT fails closed rather than silently emitting `{}`.
   - `PRT_ERR_BUFFER_TOO_SMALL (-10)`: Output buffer was too small; `out_text_len` reports the exact required byte length — retry with a larger buffer instead of parsing truncated JSON.
   - `PRT_ERR_JSON_INCOMPLETE`: Generation hit `max_new_tokens` / context limit before reaching a valid JSON terminal state.
2. **Choose KV Quantization Safely (See `docs/SUPPORT_MATRIX.md`)**:
   - Use **`Q8_0`** as the safe universal default (`15/15` needle retrieval on `Qwen3-1.7B` 2K–8K).
   - Use **`K8V3`** for `-30%` KV memory with preserved `15/15` accuracy on `Qwen3`.
   - **Never** enable `TURBO3` / `TURBO3_2ZONE` on `Qwen3` (Key quantization degrades Qwen3 needle recall; reserve `TURBO3` for `LFM2.5` hybrid models).
3. **Handle Prompt-Prefilled Reasoning Tags**:
   - When `enable_thinking = true` on `Qwen3` / `Qwen3.5` / `Qwen4` / `DeepSeek-R1`, `format_chat_messages_str` appends `<think>\n` to the prompt. Model completions therefore begin mid-thought and only emit a closing `</think>` (Gemma 4 uses `<|thought|>...<thought|>`).
   - Always split both paired `<think>...</think>` and lone closing `</think>` in UI and TTS layers.
4. **Keep Network Isolation Clean**:
   - Never add HTTP/socket code inside `core/` or `libpocketrt.a`. Model downloads belong strictly in the host app layer (Swift `URLSession` / Android `DownloadManager`).

---

## 3. Recommended Mobile Models by Device RAM

| Device RAM | Recommended Text Model | Recommended Multimodal (VLM) |
|---|---|---|
| **4 GB** (e.g. iPhone 13) | `Qwen2.5-0.5B-Instruct` (`Q4_0`, `~398 MB`) | `LFM2.5-VL-450M` (`Q4_0`, `~480 MB`) or `Qwen3-VL-2B` (`Q4_K_M`, `~114 MB` dirty RAM) |
| **6–8 GB** | `Qwen3-1.7B` (`Q4_K_M`, `~1.1 GB`) | `MiniCPM-V-4.7-1B` (`Q4_K_M`) / `Qwen3-VL-2B` |
| **8–12 GB+** | `Qwen3.5-2B` / `Qwen3.5-4B` / `Ministral-3-3B` | `Qwen3-VL-2B` / `MiniCPM-V-4.7-1B` |

---

## 4. Local Verification Commands (When Working Inside the PocketRT Repo)

```bash
# Run full 40-suite C++ differential Oracle (FP32 vs NEON vs Metal, incl. Suite 38D 0-alloc check)
./scripts/run_tests_and_bench.sh

# Build & launch iOS Showcase on Apple Silicon Simulator (zero signing, stages ~/.cache/pocketrt GGUFs)
./scripts/run_showcase_ios_sim.sh "" --tab 0

# Verify docs consistency gate
python3 ./scripts/check_docs_consistency.py
```
