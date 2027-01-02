# Contributing to PocketRT

Thank you for contributing to **PocketRT**! To keep the runtime ultra-lightweight (**`< 800 KB` linked iOS `arm64` binary delta hard CI gate**), deterministic across heterogeneous mobile silicon, and safe on 4GB devices (e.g., iPhone 13 and mid-range Android phones), please follow the engineering rules below.

## 1. Parallel Development Tracks

- **Track A (`core/`, `backends/metal/`, `backends/coreml_ane/`, `sdk-ios/`)**: Core C ABI, 4GB memory budget arena, Jump-Ahead JSON Schema / Function-Calling FSM, Apple Metal & CoreML ANE backends, and Swift `Codable` SDK.
- **Track B (`backends/vulkan/`, `backends/arm_neon_cpu/`, `backends/qnn_plugin/`, `sdk-android/`)**: Clean-room MIT Arm64 NEON (`SDOT` / `BFMMLA`) SIMD kernels, Khronos Vulkan 1.1+ compute shaders, optional Qualcomm QNN HTP plugin, and Kotlin Coroutines AAR SDK.
- **Track C (`tests/oracle/`, `tests/bench/`)**: Multi-model (`Qwen3-VL`, `MiniCPM-V / OCR`, `LFM2.5-VL`, `SmolVLM2`) numerical parity fixtures and Roofline / Jump-Ahead ablation benchmarks.
- **Track D (`apps/`, `docs/`)**: iOS TestFlight & Android Showcase applications and bilingual developer documentation.

## 2. Pre-PR Verification Commands

Before opening or merging a Pull Request:

```bash
# 1. Run differential numerical oracle, roofline benchmarks, and Swift Codable XCTests
./scripts/run_tests_and_bench.sh

# 2. Cross-compile universal PocketRT.xcframework and verify iOS arm64 binary delta < 800 KB
./scripts/build_xcframework.sh
./scripts/audit_binary_size.sh

# 3. Run docs consistency, ABI layout, and real-model parity/soak checks
python3 ./scripts/check_docs_consistency.py
python3 ./scripts/check_abi_layout.py --lib build-host/libpocketrt.dylib
```

## 3. Pull Request & Pair-Programming (`Co-authored-by`) Conventions

1. Work on feature branches (`feat/<module>-<topic>`, `fix/<module>-<issue>`, `perf/<backend>-<kernel>`) and merge via **Pull Requests** rather than pushing directly to `main`.
2. When pair-programming across iOS/Android tracks, working with lab researchers on benchmarks, or collaborating with coding agents, include standard GitHub `Co-authored-by:` trailers separated by a blank line at the bottom of the commit / Squash-Merge message:

```text
feat(structured): add compressed FSM jump-ahead JSON schema decoder

Reduces serial weight-read forward steps by 2.2x-4.4x on typed receipt
and function-calling schemas over the supported subset (unsupported keywords fail closed).

Co-authored-by: Collaborator Name <ID+username@users.noreply.github.com>
```

> **Note on GitHub `Pair Extraordinaire` Badges**: GitHub counts merged Pull Requests containing valid `Co-authored-by:` trailers (whose email matches a real GitHub account, such as `<id>+<handle>@users.noreply.github.com` or `Claude <noreply@anthropic.com>`) **when merged on a Public repository** (1 = Base, 10 = Bronze `x2`, 24 = Silver `x3`, 48 = Gold `x4`). Ensure the `Co-authored-by:` line remains preserved in the final Squash-and-Merge commit description.
