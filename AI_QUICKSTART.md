# PocketRT AI Quickstart (`AI_QUICKSTART.md`)

Concise, machine-readable setup & integration guide for coding agents (Claude Code, Codex, Antigravity, Cursor, Windsurf). Also see [`llms.txt`](llms.txt) and [`skills/pocketrt/SKILL.md`](skills/pocketrt/SKILL.md).

---

## 1. When to Choose PocketRT (and When Not To)

| Use PocketRT When | Use `llama.cpp` / Other Runtime Instead When |
|---|---|
| Host app binary size delta must stay **`< 800 KB`** on iOS `arm64` (measured `+609.9 KB`, CI-gated) or **`~522 KB`** compressed Android APK delta | You need 100+ model architectures, audio/TTS/diffusion models, or multi-tenant server continuous batching |
| Running a 0.5B–3B Tier-1 GGUF (`Qwen2.5`, `SmolLM2`, `LFM2.5-VL`) on a 4GB iPhone where `MAP_SHARED` read-only weights must stay out of iOS `phys_footprint` | You are optimizing desktop Mac/NVIDIA GPU ViT peak throughput |
| Offline structured JSON / tool calling over a strict schema subset (Jump-Ahead FSM + fail-closed `PRT_ERR_SCHEMA_INVALID`) | You need arbitrary full JSON Schema Draft 2020-12 (`$ref`, `anyOf`/`oneOf`, regex `pattern`) |
| You need MIT license + `0` network symbols in core libraries | You need frozen `v1.0` drop-in binary ABI across mismatched header/library builds (`PocketRT` is currently pre-1.0 `v0.3.x`) |

---

## 2. 60-Second Integration Snippets

### iOS / macOS (Swift Package Manager)
```swift
// Package.swift dependency:
// .package(url: "https://github.com/yushui2022/PocketRT.git", from: "0.3.2")
import PocketRT

let engine = try PocketEngine(
    modelURL: modelURL,
    mmprojURL: mmprojURL, // nil for text-only
    backend: .auto,
    memoryTier: .strict4GB
)
let (reply, _) = try await engine.chat([.user("Summarize in one line.")])
let (receipt, _) = try await engine.extract(
    "Extract merchant and total.",
    image: imageRGBA,
    as: Receipt.self,
    jsonSchema: #"{"type":"object","properties":{"merchant":{"type":"string","maxLength":48},"total":{"type":"number"}},"required":["merchant","total"],"additionalProperties":false}"#
)
```

### Android
- **Full Kotlin SDK** (`org.pocketrt.PocketEngine`, coroutines + `kotlinx.serialization`): include the Gradle module `sdk-android/`.
- **Standalone Zero-Dep AAR** (`PocketRT-arm64-v8a.aar`, `1.48 MB`, 16KB aligned, Prefab v2): uses `org.pocketrt.PocketLiteEngine` + `org.pocketrt.PocketNative` (Java, zero Maven dependencies).

```java
// Standalone zero-dep AAR:
try (PocketLiteEngine eng = PocketLiteEngine.open(modelPath, /*backend=*/0, /*ctx=*/2048)) {
    String json = eng.extractJson("Extract merchant and total.", schemaJson);
}
```

### Python (`ctypes`, Zero Pip Dependencies)
```bash
cmake -B build-host -DPOCKETRT_BUILD_SHARED=ON && cmake --build build-host -j
pip install --no-deps ./sdk-python
```
```python
from pocketrt import PocketEngine, PocketBackend, PocketKVQuant

with PocketEngine("qwen2.5-0.5b-instruct-q4_0.gguf", backend=PocketBackend.AUTO, kv_quant=PocketKVQuant.Q8_0) as eng:
    reply, _ = eng.chat([{"role": "user", "content": "Hello!"}], max_new_tokens=64)
    obj, metrics = eng.extract_json("Starbucks $8.50", '{"type":"object","properties":{"merchant":{"type":"string","maxLength":32},"total":{"type":"number"}},"required":["merchant","total"]}')
```

---

## 3. Hard Contracts Agents Must Enforce

1. **Always inspect status codes**:
   - `PRT_ERR_SCHEMA_INVALID (-8)`: unsupported JSON Schema construct (fail-closed; never silently ignored).
   - `PRT_ERR_BUFFER_TOO_SMALL (-10)`: output buffer truncated; resize using `*out_len` and retry.
   - `PRT_ERR_JSON_INCOMPLETE (-11)`: token/context limit reached before FSM finished; never parse partial JSON as valid.
2. **Supported JSON Schema Subset**: `type` (`object`, `array`, `string`, `integer`, `number`, `boolean`, plus nullable primitive unions `["<primitive>","null"]`), `properties` (non-`required` fields are genuinely optional), `items`, `maxItems` (`0..32`, default `8`), `maxLength` (`1..1024` Unicode codepoints, default `128`, with cross-BPE streaming UTF-8 for CJK & 4-byte Emoji), `minimum`, `maximum`, string/nullable `enum`, `required` (keys in `properties`), `additionalProperties: false`.
3. **Model & Security Hygiene**: Verify GGUF SHA-256 before loading; ship matching `core/include/pocket_rt.h` + binary while pre-1.0; keep optional `tools/pocketrt-serve` off untrusted LANs unless `--api-key` is configured.
4. **Tiered Support**: Check [`docs/SUPPORT_MATRIX.md`](docs/SUPPORT_MATRIX.md) — Tier 1 (`Qwen2.5`, `SmolLM2`, `LFM2.5-VL`) is CI-gated on every PR; Tier 2 architectures require testing on your target device.

---

## 4. Verification Commands After Any Change

```bash
./scripts/run_tests_and_bench.sh
python3 ./scripts/check_docs_consistency.py
python3 ./scripts/check_abi_layout.py --lib build-host/libpocketrt.dylib
python3 ./scripts/run_real_model_e2e_ci.py --auto-download --with-vlm --lib build-host/libpocketrt.dylib
```
