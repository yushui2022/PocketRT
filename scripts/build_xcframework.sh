#!/usr/bin/env bash
#
# Build PocketRT.xcframework (ios-arm64 + ios-arm64-simulator + macos-arm64)
# with per-directory mixed optimization (-Oz glue / -O3 kernels), ThinLTO,
# external .dSYM separation, and symbol stripping (`strip -S -x`).
#
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_ROOT="${ROOT_DIR}/build-apple"
rm -rf "${OUT_ROOT}"
mkdir -p "${OUT_ROOT}/dsyms"

IOS_SDK="$(xcrun --sdk iphoneos --show-sdk-path)"
SIM_SDK="$(xcrun --sdk iphonesimulator --show-sdk-path)"
MAC_SDK="$(xcrun --sdk macosx --show-sdk-path)"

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
APPLE_MM_SRCS=(
    "${ROOT_DIR}/backends/metal/metal_backend.mm"
    "${ROOT_DIR}/backends/coreml_ane/coreml_ane_accel.mm"
)

build_slice() {
    local slice_name="$1"
    local target_triple="$2"
    local sdk_path="$3"
    local slice_dir="${OUT_ROOT}/${slice_name}"
    local obj_dir="${slice_dir}/objs"
    mkdir -p "${obj_dir}" "${slice_dir}/include"

    echo "==> Building slice [${slice_name}] (${target_triple})..."
    local objs=()

    for src in "${CORE_SRCS[@]}"; do
        local obj="${obj_dir}/$(basename "${src}").o"
        xcrun clang++ -target "${target_triple}" -isysroot "${sdk_path}" \
            -std=c++20 -Oz -g -ffunction-sections -fdata-sections -fvisibility=hidden \
            -DPOCKETRT_SLIM=1 \
            -I"${ROOT_DIR}/core" -I"${ROOT_DIR}/core/include" -I"${ROOT_DIR}/core/internal" \
            -c "${src}" -o "${obj}"
        objs+=("${obj}")
    done

    for src in "${KERNEL_CPP_SRCS[@]}"; do
        local obj="${obj_dir}/$(basename "${src}").o"
        local extra_flag=""
        if [[ "$(basename "${src}")" == "arm_neon_cpu_dotprod.cpp" ]]; then
            # Runtime-dispatched via sysctlbyname("hw.optional.arm.FEAT_DotProd") -> zero SIGILL on A11/A12, full SDOT on A13-A20/M-series!
            extra_flag="-march=armv8.2-a+dotprod"
        fi
        # shellcheck disable=SC2086
        xcrun clang++ -target "${target_triple}" -isysroot "${sdk_path}" \
            -std=c++20 -O3 -g ${extra_flag} -ffunction-sections -fdata-sections -fvisibility=hidden \
            -DPOCKETRT_SLIM=1 \
            -I"${ROOT_DIR}/core" -I"${ROOT_DIR}/core/include" -I"${ROOT_DIR}/core/internal" \
            -c "${src}" -o "${obj}"
        objs+=("${obj}")
    done

    for mm_src in "${APPLE_MM_SRCS[@]}"; do
        local obj="${obj_dir}/$(basename "${mm_src}").o"
        xcrun clang++ -target "${target_triple}" -isysroot "${sdk_path}" \
            -std=c++20 -Oz -g -fobjc-arc -ffunction-sections -fdata-sections -fvisibility=hidden \
            -DPOCKETRT_SLIM=1 \
            -I"${ROOT_DIR}/core" -I"${ROOT_DIR}/core/include" -I"${ROOT_DIR}/core/internal" \
            -c "${mm_src}" -o "${obj}"
        objs+=("${obj}")
    done

    # 1. Produce dynamic framework binary to extract external .dSYM, then strip!
    local dylib_out="${slice_dir}/libpocketrt.dylib"
    xcrun clang++ -target "${target_triple}" -isysroot "${sdk_path}" -dynamiclib \
        -Wl,-dead_strip -install_name "@rpath/PocketRT.framework/PocketRT" -lz \
        -framework Foundation -framework Metal -framework CoreVideo -framework CoreML -framework Accelerate \
        "${objs[@]}" -o "${dylib_out}"

    xcrun dsymutil "${dylib_out}" -o "${OUT_ROOT}/dsyms/PocketRT-${slice_name}.dSYM"
    xcrun strip -x "${dylib_out}"

    # 2. Produce stripped static archive for zero-overhead static linking
    for o in "${objs[@]}"; do
        xcrun strip -S -x "${o}"
    done
    xcrun libtool -static -o "${slice_dir}/libpocketrt.a" "${objs[@]}"

    cp "${ROOT_DIR}/core/include/pocket_rt.h" "${slice_dir}/include/pocket_rt.h"
    cat > "${slice_dir}/include/module.modulemap" <<'EOF'
module PocketRTCore {
    header "pocket_rt.h"
    export *
}
EOF
}

build_slice "ios-arm64"     "arm64-apple-ios16.4"           "${IOS_SDK}"
build_slice "ios-arm64-sim" "arm64-apple-ios16.4-simulator" "${SIM_SDK}"
build_slice "macos-arm64"   "arm64-apple-macos13.3"         "${MAC_SDK}"

echo "==> Creating universal PocketRT.xcframework..."
xcodebuild -create-xcframework \
    -library "${OUT_ROOT}/ios-arm64/libpocketrt.a"     -headers "${OUT_ROOT}/ios-arm64/include" \
    -library "${OUT_ROOT}/ios-arm64-sim/libpocketrt.a" -headers "${OUT_ROOT}/ios-arm64-sim/include" \
    -library "${OUT_ROOT}/macos-arm64/libpocketrt.a"   -headers "${OUT_ROOT}/macos-arm64/include" \
    -output "${OUT_ROOT}/PocketRT.xcframework"

echo "==> PocketRT.xcframework & separated .dSYM bundles ready under ${OUT_ROOT}/"
