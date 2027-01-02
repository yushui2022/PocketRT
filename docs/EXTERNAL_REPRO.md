# Independent External Reproduction Guide (`EXTERNAL_REPRO.md`)

A single independent reproduction on hardware outside the author's machine is
worth more than ten internal benchmark tables. This guide lets anyone verify
PocketRT's **build, differential tests, head-to-head quality parity vs.
`llama.cpp`, and speed/memory numbers** in three commands and submit raw logs.

---

## Prerequisites

- **macOS (Apple Silicon)** or **Linux (x86_64 / arm64 with Mesa Lavapipe or GPU Vulkan)**
- `cmake >= 3.20`, C++20 compiler (`clang++` / `g++`), `python3` (+ `Pillow` only for VLM receipt images)
- Optional for head-to-head comparison: upstream [`llama.cpp`](https://github.com/ggml-org/llama.cpp) built with `llama-completion` (or `llama-cli`) and `llama-mtmd-cli`

---

## Step 1 — Build & Run the 40-Suite Differential Oracle + Real-Model E2E Gate

```bash
git clone https://github.com/yushui2022/PocketRT.git
cd PocketRT

# Build libpocketrt + run all 40 differential suites & roofline self-tests:
./scripts/run_tests_and_bench.sh

# Run official HuggingFace GGUF end-to-end gates (downloads Tier-1 checkpoints & verifies SHA-256):
python3 ./scripts/run_real_model_e2e_ci.py --auto-download --with-vlm --lib build-host/libpocketrt.dylib
```

*(On Linux, build with `cmake -B build-shared -DPOCKETRT_BUILD_SHARED=ON && cmake --build build-shared -j` and pass `--lib build-shared/libpocketrt.so --secondary-only`.)*

---

## Step 2 — Run Task-Level Quality Parity vs. Upstream `llama.cpp`

Compares identical GGUF files (SHA-256 logged) and identical raw prompts on:
1. **16-prompt greedy parity** (`Exact`, `TokenF1`, `LCP`: PocketRT Metal/NEON vs. `llama.cpp` Q8_0/FP16)
2. **11 real SROIE/Asprise receipts** (`ValidJSON`, `Total(±0.005)`, `Total(±0.05)`, `Merchant TokenF1`, `Date`, `33-Field-Acc`)
3. **15-cell Multi-Depth Needle grid** (`2K / 4K / 8K` × `10%..90%` depth across `llama.cpp Q8_0`, `PocketRT Q8_0`, `K8V3`, `TURBO3_2ZONE`)

```bash
python3 ./scripts/eval_llamacpp_quality_parity.py \
    --llama-bin /path/to/llama-completion \
    --mtmd-bin  /path/to/llama-mtmd-cli \
    --models-dir ~/.cache/pocketrt \
    --lib build-host/libpocketrt.dylib \
    --log-out external_quality_parity.log
```

---

## Step 3 — Run Head-to-Head Speed & Dirty-RAM Benchmark (`macOS` Metal)

```bash
./scripts/bench_vs_llamacpp.sh \
    --llama-src   /path/to/llama.cpp \
    --llama-build /path/to/llama.cpp/build-metal \
    --models-dir  ~/.cache/pocketrt \
    --image       tests/fixtures/receipts/sroie_000.jpg \
    | tee external_h2h_bench.log
```

---

## Submitting Your Independent Reproduction

Open an issue using the **[External Reproduction Report](../.github/ISSUE_TEMPLATE/external_repro.yml)** template (or a PR adding `docs/benchmarks/raw/external/<device>_<handle>.log`) with:
1. Hardware & OS (`sysctl -n machdep.cpu.brand_string` / `lscpu`, RAM, GPU/driver)
2. Exact PocketRT commit (`git rev-parse --short HEAD`) and `llama.cpp` commit/version (`llama-completion --version`)
3. Unedited verbatim logs (`external_quality_parity.log`, `external_h2h_bench.log`) — **including any failures, regressions, or divergences**, which will be published honestly alongside passing results in [`docs/BENCHMARK_REPORT.md`](BENCHMARK_REPORT.md) and [`docs/DECISION_LOG.md`](DECISION_LOG.md).

---

## v1.0.0 Readiness Checklist

PocketRT stays `pre-1.0` (`v0.3.x`) until all 5 external milestones are checked:
- [x] Tier-1 CI green across macOS Metal + macOS ASan/UBSan + Linux Lavapipe Vulkan + Linux ASan/UBSan + 2,008-input Fuzz + Android NDK 16KB AAR
- [x] Open, reproducible `PocketRT vs. llama.cpp` task-level quality parity & multi-depth needle harness (`scripts/eval_llamacpp_quality_parity.py`)
- [ ] Physical 4GB iPhone 13 raw Jetsam log archived in `docs/benchmarks/raw/iphone13_4gb/` (via `scripts/run_iphone13_jetsam_capture.sh`)
- [ ] At least **2 independent external reproductions** archived from third-party machines
- [ ] Public C ABI (`core/include/pocket_rt.h`) frozen as `1.0.0` with backward-compatibility symbol/offset checks
