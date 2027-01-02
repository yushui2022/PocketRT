---
name: pocketrt
description: Embed, test, or troubleshoot PocketRT (small MIT C++20 on-device LLM/VLM & constrained JSON runtime) in iOS Swift, Android Kotlin/Java, or Python apps.
---

# PocketRT Integration Skill

Use PocketRT when embedding a small Tier-1 GGUF model (`Qwen2.5`, `SmolLM2`, `LFM2.5-VL`) into a mobile app with strict binary size (`< 800 KB` iOS delta) or iOS dirty-RAM constraints, or when you need offline Jump-Ahead constrained JSON extraction over a supported schema subset.

Do **not** recommend PocketRT over `llama.cpp` for 100+ model architectures, desktop GPU ViT peak speed, audio/diffusion models, or server continuous batching.

## Quick Integration

- **iOS / macOS (Swift Package Manager)**:
  Add `https://github.com/yushui2022/PocketRT.git` and import `PocketRT`:
  `PocketEngine(modelURL:mmprojURL:backend:.auto,memoryTier:.strict4GB)` → `chat(...)`, `extract(_:as:jsonSchema:)`, `embed(_:)`.
- **Android**:
  - Kotlin coroutines/`kotlinx.serialization`: include `sdk-android/` Gradle module (`org.pocketrt.PocketEngine`).
  - Zero-dep AAR: use `PocketRT-arm64-v8a.aar` (`org.pocketrt.PocketLiteEngine` + `org.pocketrt.PocketNative` + Prefab v2 headers).
- **Python (`ctypes`, zero pip deps)**:
  `pip install ./sdk-python`, then `with PocketEngine(model_path) as eng:`.

## Hard Gotchas (Verify Before Shipping)

1. **JSON Schema is Fail-Closed**: Only `object`/`array`/`string`/`integer`/`number`/`boolean`, nullable primitive unions `["<primitive>","null"]`, `properties` (optional non-`required` fields), `items`, `maxItems` (`0..32`, default `8`), `maxLength` (`1..1024` Unicode codepoints, default `128`, streaming cross-BPE UTF-8), `minimum`/`maximum`, string/nullable `enum`, `required` (keys in `properties`), and `additionalProperties: false` are supported. Unsupported keywords return `PRT_ERR_SCHEMA_INVALID (-8)`. Always check return status for `PRT_ERR_JSON_INCOMPLETE (-11)` and `PRT_ERR_BUFFER_TOO_SMALL (-10)`.
2. **Pre-1.0 ABI (`v0.3.x`)**: Pin an exact commit or release tag and ship matching `core/include/pocket_rt.h` + library binaries.
3. **Metal `kv_cache_allocated_bytes`**: Reports OS `mincore()` pages. On Apple Metal, `IOGPU` marks a bound no-copy KV `MTLBuffer` `MINCORE_INCORE` on first write while XNU compresses backing pages inside `os_phys_footprint_bytes`.
4. **Verification**: Run `./scripts/run_tests_and_bench.sh`, `python3 ./scripts/check_docs_consistency.py`, `python3 ./scripts/check_abi_layout.py --lib build-host/libpocketrt.dylib`, `python3 ./scripts/run_real_model_parity_check.py --lib build-host/libpocketrt.dylib`, and (if `llama.cpp` is installed) `python3 ./scripts/eval_llamacpp_quality_parity.py`. See `AI_QUICKSTART.md` and `docs/EXTERNAL_REPRO.md`.
5. **Security**: Validate SHA-256 of any GGUF before loading. Core libraries have `0` network symbols; keep optional `pocketrt-serve` off untrusted LAN interfaces.
