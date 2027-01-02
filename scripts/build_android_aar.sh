#!/usr/bin/env bash
#
# Cross-compile PocketRT Android arm64-v8a artifacts (Android NDK API 26+, Armv8.2-A + DotProd + FP16):
#   1. build-android/arm64-v8a/libpocketrt.a          (stripped static core)
#   2. build-android/arm64-v8a/libpocketrt_jni.so     (stripped JNI shared library + separated .debug)
#   3. build-android/arm64-v8a/pocketrt_android_bench (standalone ADB verification & Roofline binary)
#   4. build-android/PocketRT-arm64-v8a.aar           (ready-to-drop Android AAR archive)
#   5. Three-Tier Android arm64-v8a Binary Size Audit (<6 MB ceiling gate)
#
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_ROOT="${ROOT_DIR}/build-android"

NDK_DIR="${ANDROID_NDK_HOME:-${ANDROID_NDK_ROOT:-}}"
if [[ -z "${NDK_DIR}" ]]; then
    for sdk_cand in "${ANDROID_HOME:-}" "${ANDROID_SDK_ROOT:-}" "${HOME}/Library/Android/sdk" "${HOME}/Android/Sdk"; do
        if [[ -n "${sdk_cand}" && -d "${sdk_cand}/ndk" ]]; then
            NDK_DIR="$(ls -d "${sdk_cand}/ndk/"* 2>/dev/null | sort -V | tail -n 1 || true)"
            [[ -n "${NDK_DIR}" && -d "${NDK_DIR}" ]] && break
        fi
    done
fi
if [[ -z "${NDK_DIR}" || ! -d "${NDK_DIR}" ]]; then
    echo "Error: Android NDK not found. Set ANDROID_NDK_HOME or install NDK via Android Studio." >&2
    exit 1
fi

HOST_TAG="$(uname -s | tr '[:upper:]' '[:lower:]')-$(uname -m)"
TOOLCHAIN="${NDK_DIR}/toolchains/llvm/prebuilt/${HOST_TAG}"
if [[ ! -d "${TOOLCHAIN}" ]]; then
    TOOLCHAIN="${NDK_DIR}/toolchains/llvm/prebuilt/darwin-x86_64"
fi
if [[ ! -d "${TOOLCHAIN}" ]]; then
    TOOLCHAIN="${NDK_DIR}/toolchains/llvm/prebuilt/linux-x86_64"
fi
if [[ ! -d "${TOOLCHAIN}" ]]; then
    TOOLCHAIN="${NDK_DIR}/toolchains/llvm/prebuilt/windows-x86_64"
fi

CXX="${TOOLCHAIN}/bin/aarch64-linux-android26-clang++"
[[ -x "${CXX}" ]] || CXX="${TOOLCHAIN}/bin/aarch64-linux-android26-clang++.cmd"
AR="${TOOLCHAIN}/bin/llvm-ar"
[[ -x "${AR}" ]] || AR="${TOOLCHAIN}/bin/llvm-ar.exe"
OBJCOPY="${TOOLCHAIN}/bin/llvm-objcopy"
[[ -x "${OBJCOPY}" ]] || OBJCOPY="${TOOLCHAIN}/bin/llvm-objcopy.exe"
STRIP="${TOOLCHAIN}/bin/llvm-strip"
[[ -x "${STRIP}" ]] || STRIP="${TOOLCHAIN}/bin/llvm-strip.exe"

echo "==> Using Android NDK: ${NDK_DIR}"
echo "==> Compiler         : ${CXX}"

# Pre-verified 48 SPIR-V shaders live in core/shaders/vulkan/generated_spirv.hpp.
# Set POCKETRT_RECOMPILE_SHADERS=1 to regenerate them from core/shaders/vulkan/*.comp.
if [[ "${POCKETRT_RECOMPILE_SHADERS:-0}" == "1" && -x "${ROOT_DIR}/scripts/compile_vulkan_shaders.sh" ]]; then
    "${ROOT_DIR}/scripts/compile_vulkan_shaders.sh"
fi

rm -rf "${OUT_ROOT}"
ABI_DIR="${OUT_ROOT}/arm64-v8a"
OBJ_DIR="${ABI_DIR}/objs"
SYM_DIR="${OUT_ROOT}/symbols"
mkdir -p "${OBJ_DIR}" "${SYM_DIR}"

# Baseline arm64-v8a flags (ARMv8.0-safe, zero SIGILL); runtime AT_HWCAP TUs add +dotprod and +bf16+fp16 separately!
ARCH_FLAGS=(-march=armv8-a -fPIC -ffunction-sections -fdata-sections -fvisibility=hidden -DPOCKETRT_SLIM=1)
DOTPROD_FLAGS=(-march=armv8.2-a+dotprod -fPIC -ffunction-sections -fdata-sections -fvisibility=hidden -DPOCKETRT_SLIM=1)
BF16_FLAGS=(-march=armv8.6-a+bf16+fp16 -fPIC -ffunction-sections -fdata-sections -fvisibility=hidden -DPOCKETRT_SLIM=1)
INC_FLAGS=(-I"${ROOT_DIR}/core" -I"${ROOT_DIR}/core/include" -I"${ROOT_DIR}/core/internal")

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
KERNEL_SRCS=(
    "${ROOT_DIR}/backends/arm_neon_cpu/cpu_ref_backend.cpp"
    "${ROOT_DIR}/backends/arm_neon_cpu/arm_neon_cpu_backend.cpp"
    "${ROOT_DIR}/backends/vulkan/vulkan_backend.cpp"
    "${ROOT_DIR}/backends/qnn_plugin/qnn_htp_plugin.cpp"
)
DOTPROD_SRC="${ROOT_DIR}/backends/arm_neon_cpu/arm_neon_cpu_dotprod.cpp"
BF16_SRC="${ROOT_DIR}/backends/arm_neon_cpu/arm_neon_cpu_bf16.cpp"

echo "==> [1/4] Compiling PocketRTCore (-Oz) & Arm64 NEON/DotProd/BFMMLA/Vulkan1.1 Kernels (-O3) for arm64-v8a..."
OBJS=()
for src in "${CORE_SRCS[@]}"; do
    obj="${OBJ_DIR}/$(basename "${src}").o"
    "${CXX}" -std=c++20 -Oz -g "${ARCH_FLAGS[@]}" "${INC_FLAGS[@]}" -c "${src}" -o "${obj}"
    OBJS+=("${obj}")
done
for src in "${KERNEL_SRCS[@]}"; do
    obj="${OBJ_DIR}/$(basename "${src}").o"
    "${CXX}" -std=c++20 -O3 -g "${ARCH_FLAGS[@]}" "${INC_FLAGS[@]}" -c "${src}" -o "${obj}"
    OBJS+=("${obj}")
done
DOTPROD_OBJ="${OBJ_DIR}/arm_neon_cpu_dotprod.cpp.o"
"${CXX}" -std=c++20 -O3 -g "${DOTPROD_FLAGS[@]}" "${INC_FLAGS[@]}" -c "${DOTPROD_SRC}" -o "${DOTPROD_OBJ}"
OBJS+=("${DOTPROD_OBJ}")
BF16_OBJ="${OBJ_DIR}/arm_neon_cpu_bf16.cpp.o"
"${CXX}" -std=c++20 -O3 -g "${BF16_FLAGS[@]}" "${INC_FLAGS[@]}" -c "${BF16_SRC}" -o "${BF16_OBJ}"
OBJS+=("${BF16_OBJ}")

"${AR}" rcs "${ABI_DIR}/libpocketrt.a" "${OBJS[@]}"

echo "==> [2/4] Linking Android JNI libpocketrt_jni.so (static c++_static, gc-sections, external .debug)..."
JNI_OBJ="${OBJ_DIR}/pocket_rt_jni.cpp.o"
"${CXX}" -std=c++20 -Oz -g "${ARCH_FLAGS[@]}" "${INC_FLAGS[@]}" \
    -c "${ROOT_DIR}/sdk-android/src/main/cpp/pocket_rt_jni.cpp" -o "${JNI_OBJ}"

JNI_SO="${ABI_DIR}/libpocketrt_jni.so"
"${CXX}" -shared -static-libstdc++ -Wl,--gc-sections -Wl,--exclude-libs,ALL \
    -Wl,-z,max-page-size=16384 \
    "${JNI_OBJ}" "${ABI_DIR}/libpocketrt.a" -ldl -llog -landroid -ljnigraphics \
    -o "${JNI_SO}"

"${OBJCOPY}" --only-keep-debug "${JNI_SO}" "${SYM_DIR}/libpocketrt_jni.so.debug"
"${STRIP}" --strip-unneeded "${JNI_SO}"

echo "==> [3/4] Linking standalone Android arm64-v8a ADB hardware benchmark & oracle binaries..."
BENCH_BIN="${ABI_DIR}/pocketrt_android_bench"
"${CXX}" -std=c++20 -O3 -static-libstdc++ -Wl,--gc-sections -Wl,-z,max-page-size=16384 \
    "${ARCH_FLAGS[@]}" "${INC_FLAGS[@]}" \
    "${ROOT_DIR}/apps/android-device-bench/android_device_bench.cpp" \
    "${ABI_DIR}/libpocketrt.a" -ldl -llog -landroid \
    -o "${BENCH_BIN}"
"${STRIP}" --strip-unneeded "${BENCH_BIN}"

ORACLE_BIN="${ABI_DIR}/test_oracle_and_runtime"
"${CXX}" -std=c++20 -O2 -static-libstdc++ -Wl,--gc-sections -Wl,-z,max-page-size=16384 \
    "${ARCH_FLAGS[@]}" "${INC_FLAGS[@]}" \
    "${ROOT_DIR}/tests/oracle/test_oracle_and_runtime.cpp" \
    "${ABI_DIR}/libpocketrt.a" -ldl -llog -landroid \
    -o "${ORACLE_BIN}"
"${STRIP}" --strip-unneeded "${ORACLE_BIN}"

ROOFLINE_BIN="${ABI_DIR}/bench_roofline"
"${CXX}" -std=c++20 -O3 -static-libstdc++ -Wl,--gc-sections -Wl,-z,max-page-size=16384 \
    "${ARCH_FLAGS[@]}" "${INC_FLAGS[@]}" \
    "${ROOT_DIR}/tests/bench/bench_roofline.cpp" \
    "${ABI_DIR}/libpocketrt.a" -ldl -llog -landroid \
    -o "${ROOFLINE_BIN}"
"${STRIP}" --strip-unneeded "${ROOFLINE_BIN}"

THERMAL_BIN="${ABI_DIR}/bench_sustained_thermal"
"${CXX}" -std=c++20 -O3 -static-libstdc++ -Wl,--gc-sections -Wl,-z,max-page-size=16384 \
    "${ARCH_FLAGS[@]}" "${INC_FLAGS[@]}" \
    "${ROOT_DIR}/tools/bench_sustained_thermal.cpp" \
    "${ABI_DIR}/libpocketrt.a" -ldl -llog -landroid \
    -o "${THERMAL_BIN}"
"${STRIP}" --strip-unneeded "${THERMAL_BIN}"

echo "==> [4/4] Building Companion 16KB QNN HTP Plugin & Packaging PocketRT-arm64-v8a.aar (Prefab v2)..."
"${ROOT_DIR}/scripts/build_qnn_plugin.sh"
AAR_STAGE="${OUT_ROOT}/aar-stage"
AAR_CLASSES="${OUT_ROOT}/aar-classes"
PREFAB_MOD="${AAR_STAGE}/prefab/modules/pocketrt"
PREFAB_LIB="${PREFAB_MOD}/libs/android.arm64-v8a"
mkdir -p "${AAR_STAGE}/jni/arm64-v8a" "${PREFAB_MOD}/include" "${PREFAB_LIB}" "${AAR_CLASSES}"
cp "${ROOT_DIR}/sdk-android/src/main/AndroidManifest.xml" "${AAR_STAGE}/AndroidManifest.xml"
cp "${JNI_SO}" "${AAR_STAGE}/jni/arm64-v8a/libpocketrt_jni.so"
cp "${JNI_SO}" "${PREFAB_LIB}/libpocketrt_jni.so"
cp "${ROOT_DIR}/core/include/pocket_rt.h" "${PREFAB_MOD}/include/pocket_rt.h"
cat > "${AAR_STAGE}/prefab/prefab.json" <<'EOF'
{
  "schema_version": 2,
  "name": "PocketRT",
  "version": "0.3.2",
  "dependencies": []
}
EOF
cat > "${PREFAB_MOD}/module.json" <<'EOF'
{
  "export_libraries": [],
  "library_name": "libpocketrt_jni",
  "android": {}
}
EOF
cat > "${PREFAB_LIB}/abi.json" <<'EOF'
{
  "abi": "arm64-v8a",
  "api": 26,
  "ndk": 28,
  "stl": "c++_static",
  "static": false
}
EOF
touch "${AAR_STAGE}/R.txt"

ANDROID_SDK_DIR="${ANDROID_HOME:-${ANDROID_SDK_ROOT:-}}"
if [[ -z "${ANDROID_SDK_DIR}" ]]; then
    ANDROID_SDK_DIR="$(cd "${NDK_DIR}/../.." 2>/dev/null && pwd || true)"
fi
PLATFORM_JAR="$(ls -d "${ANDROID_SDK_DIR}/platforms"/android-*/android.jar 2>/dev/null | sort -V | tail -n 1 || true)"
mkdir -p "${AAR_CLASSES}/META-INF"
cat > "${AAR_CLASSES}/META-INF/pocketrt-sdk.properties" <<'EOF'
artifact=pocketrt-lite-zero-dep
abi=0x000302
version=0.3.2
java_classes=org.pocketrt.PocketNative,org.pocketrt.PocketLiteEngine
kotlin_module=sdk-android/
EOF
if [[ -n "${PLATFORM_JAR}" && -f "${PLATFORM_JAR}" ]] && command -v javac >/dev/null 2>&1; then
    javac -source 11 -target 11 -cp "${PLATFORM_JAR}" -d "${AAR_CLASSES}" \
        "${ROOT_DIR}/apps/android-showcase/src/org/pocketrt/PocketNative.java" \
        "${ROOT_DIR}/apps/android-showcase/src/org/pocketrt/PocketLiteEngine.java"
    (cd "${AAR_CLASSES}" && jar cf "${AAR_STAGE}/classes.jar" .)
    JAR_LIST="$(jar tf "${AAR_STAGE}/classes.jar")"
    for cls in "org/pocketrt/PocketNative.class" "org/pocketrt/PocketLiteEngine.class"; do
        if ! grep -q "^${cls}$" <<< "${JAR_LIST}"; then
            echo "ERROR: classes.jar missing required class ${cls}" >&2
            exit 1
        fi
    done
    echo "Verified AAR classes.jar contains PocketNative + PocketLiteEngine (zero-dep Java API)."
elif [[ "${POCKETRT_REQUIRE_AAR_JAVA:-0}" == "1" ]]; then
    echo "ERROR: POCKETRT_REQUIRE_AAR_JAVA=1 but android.jar or javac not found (SDK=${ANDROID_SDK_DIR})" >&2
    exit 1
else
    echo "WARNING: android.jar/javac missing; packaging native-only Prefab AAR without compiled Java wrappers." >&2
    (cd "${AAR_CLASSES}" && jar cf "${AAR_STAGE}/classes.jar" META-INF)
fi
find "${AAR_STAGE}" -name ".DS_Store" -delete
(cd "${AAR_STAGE}" && COPYFILE_DISABLE=1 zip -qr -X "${OUT_ROOT}/PocketRT-arm64-v8a.aar" AndroidManifest.xml R.txt classes.jar jni prefab -x "*.DS_Store" -x "*__MACOSX*")

SO_BYTES="$(stat -f%z "${JNI_SO}" 2>/dev/null || stat -c%s "${JNI_SO}")"
AAR_BYTES="$(stat -f%z "${OUT_ROOT}/PocketRT-arm64-v8a.aar" 2>/dev/null || stat -c%s "${OUT_ROOT}/PocketRT-arm64-v8a.aar")"
BENCH_BYTES="$(stat -f%z "${BENCH_BIN}" 2>/dev/null || stat -c%s "${BENCH_BIN}")"

python3 - "${SO_BYTES}" "${AAR_BYTES}" "${BENCH_BYTES}" <<'PY'
import sys
so_b, aar_b, bench_b = map(int, sys.argv[1:4])
print("=== PocketRT Android arm64-v8a Binary Size Audit ===")
print(f"1. Stripped JNI libpocketrt_jni.so (16KB page aligned) : {so_b/1024:.1f} KB ({so_b/1048576:.3f} MB)")
print(f"2. Packaged PocketRT-arm64-v8a.aar (compressed APK)    : {aar_b/1024:.1f} KB ({aar_b/1048576:.3f} MB)")
print(f"3. Standalone ADB Benchmark Binary                     : {bench_b/1024:.1f} KB ({bench_b/1048576:.3f} MB)")
if so_b >= 6 * 1024 * 1024:
    print("GATE FAILED: libpocketrt_jni.so exceeded 6.0 MB ceiling!", file=sys.stderr)
    sys.exit(1)
print("GATE PASSED: Android arm64-v8a native delta is well below the 6.0 MB ceiling!")
PY
