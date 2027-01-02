#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${ROOT_DIR}/build-host"
mkdir -p "${BUILD_DIR}"

echo "==> [1/4] Compiling PocketRTCore (-Oz slim glue) + Hardware Kernels (-O3 SIMD/Metal)..."
CORE_SRCS=(
    "${ROOT_DIR}/core/runtime/gguf_loader.cpp"
    "${ROOT_DIR}/core/runtime/gguf_arch_loader.cpp"
    "${ROOT_DIR}/core/runtime/memory_budget.cpp"
    "${ROOT_DIR}/core/runtime/tokenizer.cpp"
    "${ROOT_DIR}/core/runtime/vision_encoders.cpp"
    "${ROOT_DIR}/core/runtime/model_runtime.cpp"
    "${ROOT_DIR}/core/runtime/session_generate.cpp"
    "${ROOT_DIR}/core/runtime/session_multimodal.cpp"
    "${ROOT_DIR}/core/runtime/forward_qwen4.cpp"
    "${ROOT_DIR}/core/runtime/session_kvsnap.cpp"
    "${ROOT_DIR}/core/runtime/c_api.cpp"
    "${ROOT_DIR}/core/structured/json_schema_fsm.cpp"
    "${ROOT_DIR}/core/vision/image_pipeline.cpp"
)
KERNEL_CPP_SRCS=(
    "${ROOT_DIR}/backends/arm_neon_cpu/cpu_ref_backend.cpp"
    "${ROOT_DIR}/backends/arm_neon_cpu/arm_neon_cpu_backend.cpp"
    "${ROOT_DIR}/backends/arm_neon_cpu/arm_neon_cpu_dotprod.cpp"
    "${ROOT_DIR}/backends/arm_neon_cpu/arm_neon_cpu_bf16.cpp"
    "${ROOT_DIR}/backends/vulkan/vulkan_backend.cpp"
    "${ROOT_DIR}/backends/qnn_plugin/qnn_htp_plugin.cpp"
)

OBJS=()
for src in "${CORE_SRCS[@]}"; do
    obj="${BUILD_DIR}/$(basename "${src}").o"
    clang++ -std=c++20 -Oz -fPIC -ffunction-sections -fdata-sections -fvisibility=hidden \
        -I"${ROOT_DIR}/core" -I"${ROOT_DIR}/core/include" -I"${ROOT_DIR}/core/internal" \
        -c "${src}" -o "${obj}"
    OBJS+=("${obj}")
done

for src in "${KERNEL_CPP_SRCS[@]}"; do
    obj="${BUILD_DIR}/$(basename "${src}").o"
    clang++ -std=c++20 -O3 -fPIC -ffunction-sections -fdata-sections -fvisibility=hidden \
        -I"${ROOT_DIR}/core" -I"${ROOT_DIR}/core/include" -I"${ROOT_DIR}/core/internal" \
        -c "${src}" -o "${obj}"
    OBJS+=("${obj}")
done

if [[ "$(uname -s)" == "Darwin" ]]; then
    for mm_src in "${ROOT_DIR}/backends/metal/metal_backend.mm" "${ROOT_DIR}/backends/coreml_ane/coreml_ane_accel.mm"; do
        obj="${BUILD_DIR}/$(basename "${mm_src}").o"
        clang++ -std=c++20 -O3 -fobjc-arc -ffunction-sections -fdata-sections -fvisibility=hidden \
            -I"${ROOT_DIR}/core" -I"${ROOT_DIR}/core/include" -I"${ROOT_DIR}/core/internal" \
            -c "${mm_src}" -o "${obj}"
        OBJS+=("${obj}")
    done
    LINK_FLAGS=(-Wl,-dead_strip -lz -framework Foundation -framework Metal -framework CoreVideo -framework CoreML -framework Accelerate)
else
    LINK_FLAGS=(-Wl,--gc-sections -lpthread -ldl)
fi

libtool -static -o "${BUILD_DIR}/libpocketrt.a" "${OBJS[@]}" 2>/dev/null || ar rcs "${BUILD_DIR}/libpocketrt.a" "${OBJS[@]}"
if [[ "$(uname -s)" == "Darwin" ]]; then
    clang++ -dynamiclib "${OBJS[@]}" "${LINK_FLAGS[@]}" -o "${BUILD_DIR}/libpocketrt.dylib"
else
    clang++ -shared "${OBJS[@]}" "${LINK_FLAGS[@]}" -o "${BUILD_DIR}/libpocketrt.so"
fi

echo "==> [2/4] Building Host QNN HTP Operator Module & Running 38 Operator, Security & Runtime Differential Suites..."
"${ROOT_DIR}/scripts/build_qnn_plugin.sh" --host
FAKE_EXT="so"
FAKE_LDFLAGS=(-ldl)
if [[ "$(uname -s)" == "Darwin" ]]; then
    FAKE_EXT="dylib"
    FAKE_LDFLAGS=()
fi
clang++ -std=c++20 -O3 -shared -fPIC -fvisibility=hidden \
    -I"${ROOT_DIR}/core" -I"${ROOT_DIR}/core/include" -I"${ROOT_DIR}/core/internal" \
    "${ROOT_DIR}/tests/oracle/fake_qnn_htp_provider.cpp" \
    ${FAKE_LDFLAGS[@]+"${FAKE_LDFLAGS[@]}"} \
    -o "${BUILD_DIR}/libfake_qnn_htp.${FAKE_EXT}"

clang++ -std=c++20 -O2 -I"${ROOT_DIR}/core" -I"${ROOT_DIR}/core/include" \
    "${ROOT_DIR}/tests/oracle/test_oracle_and_runtime.cpp" "${BUILD_DIR}/libpocketrt.a" \
    "${LINK_FLAGS[@]}" -o "${BUILD_DIR}/test_oracle_and_runtime"
"${BUILD_DIR}/test_oracle_and_runtime"

echo
echo "==> [3/4] Running PocketRT Hardware Roofline, Jump-Ahead & Sustained Thermal Self-Test..."
clang++ -std=c++20 -O3 -I"${ROOT_DIR}/core" -I"${ROOT_DIR}/core/include" \
    "${ROOT_DIR}/tests/bench/bench_roofline.cpp" "${BUILD_DIR}/libpocketrt.a" \
    "${LINK_FLAGS[@]}" -o "${BUILD_DIR}/bench_roofline"
"${BUILD_DIR}/bench_roofline"
"${ROOT_DIR}/scripts/run_sustained_thermal_bench.sh" --self-test

if command -v swift >/dev/null 2>&1 && [[ "$(uname -s)" == "Darwin" ]]; then
    echo
    echo "==> [4/4] Running Swift Package Manager Build & XCTest Suite (PocketEngine Codable SDK)..."
    (cd "${ROOT_DIR}" && swift test)
fi
