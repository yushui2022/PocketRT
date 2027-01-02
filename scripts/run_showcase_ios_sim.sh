#!/usr/bin/env bash
#
# Build, Install, Stage Local Cached GGUFs, and Launch PocketRTShowcase.app
# on an Apple Silicon iOS Simulator (zero physical iPhone or code signing required).
#
# Usage:
#   ./scripts/run_showcase_ios_sim.sh [SIM_UDID]
#   POCKETRT_STAGE_MODELS=0 ./scripts/run_showcase_ios_sim.sh   # skip symlinking ~/.cache/pocketrt GGUFs
#
set -euo pipefail
unset SDKROOT

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_ROOT="${ROOT_DIR}/build-apple"
SIM_LIB_DIR="${OUT_ROOT}/ios-arm64-sim"
SIM_LIB="${SIM_LIB_DIR}/libpocketrt.a"
APP_DIR="${OUT_ROOT}/PocketRTShowcase-sim.app"
OBJ_DIR="${OUT_ROOT}/showcase-sim-objs"
BUNDLE_ID="${POCKETRT_BUNDLE_ID:-com.wenma.pocketrt.devicebench}"
SIM_UDID="${1:-}"

if [[ -z "${SIM_UDID}" ]]; then
    SIM_UDID="$(xcrun simctl list devices booted | awk -F '[()]' '/Booted/ { print $2; exit }')"
fi
if [[ -z "${SIM_UDID}" ]]; then
    SIM_UDID="$(xcrun simctl list devices available | awk -F '[()]' '/iPhone/ { print $2; exit }')"
    if [[ -z "${SIM_UDID}" ]]; then
        echo "Error: No available iPhone Simulator found." >&2
        exit 1
    fi
    echo "==> Booting iOS Simulator (${SIM_UDID})..."
    xcrun simctl boot "${SIM_UDID}" || true
fi

SIM_SDK="$(xcrun --sdk iphonesimulator --show-sdk-path)"
TARGET="arm64-apple-ios16.4-simulator"

# Rebuild ios-arm64-sim/libpocketrt.a if missing or stale compared to core/ or backends/
NEED_LIB=0
if [[ ! -f "${SIM_LIB}" ]]; then
    NEED_LIB=1
elif [[ -n "$(find "${ROOT_DIR}/core" "${ROOT_DIR}/backends" \( -name '*.cpp' -o -name '*.hpp' -o -name '*.h' -o -name '*.mm' -o -name '*.inc' \) -newer "${SIM_LIB}" -print -quit)" ]]; then
    NEED_LIB=1
fi

if [[ "${NEED_LIB}" == "1" ]]; then
    echo "==> [1/4] Compiling libpocketrt.a for iOS Simulator (${TARGET})..."
    LIB_OBJ_DIR="${SIM_LIB_DIR}/objs"
    rm -rf "${LIB_OBJ_DIR}"
    mkdir -p "${LIB_OBJ_DIR}"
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
    OBJS=()
    for src in "${CORE_SRCS[@]}"; do
        obj="${LIB_OBJ_DIR}/$(basename "${src}").o"
        xcrun clang++ -target "${TARGET}" -isysroot "${SIM_SDK}" \
            -std=c++20 -Oz -ffunction-sections -fdata-sections -fvisibility=hidden \
            -DPOCKETRT_SLIM=1 \
            -I"${ROOT_DIR}/core" -I"${ROOT_DIR}/core/include" -I"${ROOT_DIR}/core/internal" \
            -c "${src}" -o "${obj}" &
        OBJS+=("${obj}")
    done
    for src in "${KERNEL_CPP_SRCS[@]}"; do
        obj="${LIB_OBJ_DIR}/$(basename "${src}").o"
        extra_flag=""
        if [[ "$(basename "${src}")" == "arm_neon_cpu_dotprod.cpp" ]]; then
            extra_flag="-march=armv8.2-a+dotprod"
        fi
        # shellcheck disable=SC2086
        xcrun clang++ -target "${TARGET}" -isysroot "${SIM_SDK}" \
            -std=c++20 -O3 ${extra_flag} -ffunction-sections -fdata-sections -fvisibility=hidden \
            -DPOCKETRT_SLIM=1 \
            -I"${ROOT_DIR}/core" -I"${ROOT_DIR}/core/include" -I"${ROOT_DIR}/core/internal" \
            -c "${src}" -o "${obj}" &
        OBJS+=("${obj}")
    done
    for mm_src in "${APPLE_MM_SRCS[@]}"; do
        obj="${LIB_OBJ_DIR}/$(basename "${mm_src}").o"
        xcrun clang++ -target "${TARGET}" -isysroot "${SIM_SDK}" \
            -std=c++20 -Oz -fobjc-arc -ffunction-sections -fdata-sections -fvisibility=hidden \
            -DPOCKETRT_SLIM=1 \
            -I"${ROOT_DIR}/core" -I"${ROOT_DIR}/core/include" -I"${ROOT_DIR}/core/internal" \
            -c "${mm_src}" -o "${obj}" &
        OBJS+=("${obj}")
    done
    wait
    rm -f "${SIM_LIB}"
    xcrun libtool -static -o "${SIM_LIB}" "${OBJS[@]}"
else
    echo "==> [1/4] Reusing up-to-date ${SIM_LIB}"
fi

rm -rf "${APP_DIR}" "${OBJ_DIR}"
mkdir -p "${APP_DIR}" "${OBJ_DIR}"

echo "==> [2/4] Compiling PocketRTShowcase SwiftUI App for Simulator (${TARGET})..."
xcrun clang++ -target "${TARGET}" -isysroot "${SIM_SDK}" \
    -std=c++20 -O2 -fobjc-arc \
    -I"${ROOT_DIR}/core" -I"${ROOT_DIR}/core/include" -I"${ROOT_DIR}/core/internal" \
    -I"${ROOT_DIR}/apps/ios-showcase" \
    -c "${ROOT_DIR}/apps/ios-showcase/PocketRTBenchBridge.mm" \
    -o "${OBJ_DIR}/PocketRTBenchBridge.o"

xcrun swiftc -target "${TARGET}" -sdk "${SIM_SDK}" -O \
    -import-objc-header "${ROOT_DIR}/apps/ios-showcase/PocketRTBridge.h" \
    -I "${ROOT_DIR}/core/include" \
    "${ROOT_DIR}/apps/ios-showcase/DesignSystem.swift" \
    "${ROOT_DIR}/apps/ios-showcase/MSComponents.swift" \
    "${ROOT_DIR}/apps/ios-showcase/ModelCatalog.swift" \
    "${ROOT_DIR}/apps/ios-showcase/ChatStore.swift" \
    "${ROOT_DIR}/apps/ios-showcase/KnowledgeBaseStore.swift" \
    "${ROOT_DIR}/apps/ios-showcase/TavernStore.swift" \
    "${ROOT_DIR}/apps/ios-showcase/VoiceAssistant.swift" \
    "${ROOT_DIR}/apps/ios-showcase/LocalApiServer.swift" \
    "${ROOT_DIR}/apps/ios-showcase/TavernView.swift" \
    "${ROOT_DIR}/apps/ios-showcase/ChatView.swift" \
    "${ROOT_DIR}/apps/ios-showcase/CameraHUDView.swift" \
    "${ROOT_DIR}/apps/ios-showcase/ReceiptExtractorView.swift" \
    "${ROOT_DIR}/apps/ios-showcase/RooflineBenchView.swift" \
    "${ROOT_DIR}/apps/ios-showcase/PocketRTShowcaseApp.swift" \
    "${OBJ_DIR}/PocketRTBenchBridge.o" \
    "${SIM_LIB}" \
    -lc++ -lz -Xlinker -dead_strip \
    -framework SwiftUI -framework Charts -framework UIKit -framework Foundation -framework Combine \
    -framework AVFoundation -framework Speech -framework PhotosUI -framework UniformTypeIdentifiers -framework Network -framework PDFKit \
    -framework CoreGraphics -framework CoreVideo -framework Metal -framework CoreML -framework Accelerate \
    -o "${APP_DIR}/PocketRTShowcase"

bash "${ROOT_DIR}/scripts/build_ios_appicon.sh" "${APP_DIR}"

cat > "${APP_DIR}/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleExecutable</key>
    <string>PocketRTShowcase</string>
    <key>CFBundleIdentifier</key>
    <string>${BUNDLE_ID}</string>
    <key>CFBundleName</key>
    <string>PocketRT</string>
    <key>CFBundleDisplayName</key>
    <string>PocketRT</string>
    <key>CFBundleIconName</key>
    <string>AppIcon</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>0.3.2</string>
    <key>CFBundleVersion</key>
    <string>1</string>
    <key>LSRequiresIPhoneOS</key>
    <true/>
    <key>MinimumOSVersion</key>
    <string>16.4</string>
    <key>UIDeviceFamily</key>
    <array><integer>1</integer><integer>2</integer></array>
    <key>UILaunchScreen</key>
    <dict/>
    <key>UIFileSharingEnabled</key>
    <true/>
    <key>LSSupportsOpeningDocumentsInPlace</key>
    <true/>
    <key>NSCameraUsageDescription</key>
    <string>PocketRT runs offline on-device vision inference directly on live camera frames with zero network access.</string>
    <key>NSPhotoLibraryUsageDescription</key>
    <string>Select receipts or documents to extract structured JSON completely offline.</string>
    <key>NSMicrophoneUsageDescription</key>
    <string>PocketRT uses on-device speech recognition for offline voice input with zero cloud upload.</string>
    <key>NSSpeechRecognitionUsageDescription</key>
    <string>Transcribe spoken messages locally on-device for hands-free offline chat and roleplay.</string>
</dict>
</plist>
EOF

codesign --force --sign - "${APP_DIR}"

echo "==> [3/4] Installing PocketRTShowcase-sim.app onto iOS Simulator (${SIM_UDID})..."
xcrun simctl terminate "${SIM_UDID}" "${BUNDLE_ID}" >/dev/null 2>&1 || true
xcrun simctl install "${SIM_UDID}" "${APP_DIR}"

if [[ "${POCKETRT_STAGE_MODELS:-1}" == "1" ]]; then
    DATA_DIR="$(xcrun simctl get_app_container "${SIM_UDID}" "${BUNDLE_ID}" data)"
    DOCS_DIR="${DATA_DIR}/Documents"
    mkdir -p "${DOCS_DIR}"
    CACHE_DIR="${POCKETRT_MODELS_DIR:-$HOME/.cache/pocketrt}"
    STAGED=0
    for f in \
        "Qwen_Qwen3-1.7B-Q4_K_M.gguf" \
        "qwen2.5-0.5b-instruct-q4_0.gguf" \
        "LFM2.5-VL-450M-Q4_0.gguf" \
        "mmproj-LFM2.5-VL-450m-F16.gguf" \
        "MiniCPM-V-4_7-1B-Q4_K_M.gguf" \
        "Qwen3VL-2B-Instruct-Q4_K_M.gguf" \
        "mmproj-Qwen3VL-2B-Instruct-F16.gguf"
    do
        if [[ -f "${CACHE_DIR}/${f}" && ! -e "${DOCS_DIR}/${f}" ]]; then
            ln -s "${CACHE_DIR}/${f}" "${DOCS_DIR}/${f}"
            STAGED=$((STAGED + 1))
        fi
    done
    echo "    Staged ${STAGED} cached GGUF link(s) into Simulator Documents/ (${DOCS_DIR})"
fi

echo "==> [4/4] Launching PocketRTShowcase on iOS Simulator (${SIM_UDID})..."
shift 1 2>/dev/null || true
xcrun simctl launch "${SIM_UDID}" "${BUNDLE_ID}" "$@"
echo "==> Simulator ready! Bring Simulator to front with: open -a Simulator"
