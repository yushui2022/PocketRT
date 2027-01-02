#!/usr/bin/env bash
#
# Builds a clean, unsigned arm64-apple-ios16.4 PocketRTShowcase.ipa (no private provisioning profile
# or developer certificate embedded) suitable for GitHub Releases and sideloading via AltStore,
# SideStore, Sideloadly, or Xcode re-signing.
#
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_ROOT="${ROOT_DIR}/build-apple"
BUNDLE_ID="${POCKETRT_BUNDLE_ID:-org.pocketrt.showcase}"
VERSION="${POCKETRT_VERSION:-0.3.2}"
IPA_OUT="${OUT_ROOT}/PocketRTShowcase-v${VERSION}-ios-arm64-unsigned.ipa"

if [[ ! -f "${OUT_ROOT}/ios-arm64/libpocketrt.a" ]]; then
    "${ROOT_DIR}/scripts/build_xcframework.sh"
fi

IOS_SDK="$(env -u SDKROOT xcrun --sdk iphoneos --show-sdk-path)"
STAGE_DIR="${OUT_ROOT}/ipa-stage"
APP_DIR="${STAGE_DIR}/Payload/PocketRTShowcase.app"
OBJ_DIR="${OUT_ROOT}/showcase-ipa-objs"
rm -rf "${STAGE_DIR}" "${OBJ_DIR}" "${IPA_OUT}"
mkdir -p "${APP_DIR}" "${OBJ_DIR}"

echo "==> [1/3] Compiling PocketRTShowcase SwiftUI App (arm64-apple-ios16.4, unsigned, SDK=${IOS_SDK})..."
env -u SDKROOT xcrun clang++ -target arm64-apple-ios16.4 -isysroot "${IOS_SDK}" \
    -std=c++20 -O3 -fobjc-arc \
    -I"${ROOT_DIR}/core" -I"${ROOT_DIR}/core/include" -I"${ROOT_DIR}/core/internal" \
    -I"${ROOT_DIR}/apps/ios-showcase" \
    -c "${ROOT_DIR}/apps/ios-showcase/PocketRTBenchBridge.mm" \
    -o "${OBJ_DIR}/PocketRTBenchBridge.o"

env -u SDKROOT xcrun swiftc -target arm64-apple-ios16.4 -sdk "${IOS_SDK}" -O \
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
    "${OUT_ROOT}/ios-arm64/libpocketrt.a" \
    -lc++ -lz -Xlinker -dead_strip \
    -framework SwiftUI -framework Charts -framework UIKit -framework Foundation -framework Combine \
    -framework AVFoundation -framework Speech -framework PhotosUI -framework UniformTypeIdentifiers -framework Network -framework PDFKit \
    -framework CoreGraphics -framework CoreVideo -framework Metal -framework CoreML -framework Accelerate \
    -o "${APP_DIR}/PocketRTShowcase"

xcrun strip -x "${APP_DIR}/PocketRTShowcase"
APP_BIN_KB=$(($(stat -f%z "${APP_DIR}/PocketRTShowcase") / 1024))
echo "    Stripped Mach-O binary: ${APP_BIN_KB} KB"

echo "==> [2/3] Compiling AppIcon Assets.car & writing Info.plist (neutral bundle id ${BUNDLE_ID})..."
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
    <key>CFBundleIcons</key>
    <dict>
        <key>CFBundlePrimaryIcon</key>
        <dict>
            <key>CFBundleIconFiles</key>
            <array>
                <string>AppIcon60x60</string>
            </array>
            <key>CFBundleIconName</key>
            <string>AppIcon</string>
        </dict>
    </dict>
    <key>CFBundleIcons~ipad</key>
    <dict>
        <key>CFBundlePrimaryIcon</key>
        <dict>
            <key>CFBundleIconFiles</key>
            <array>
                <string>AppIcon60x60</string>
                <string>AppIcon76x76</string>
                <string>AppIcon83.5x83.5</string>
            </array>
            <key>CFBundleIconName</key>
            <string>AppIcon</string>
        </dict>
    </dict>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>${VERSION}</string>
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

# Pure zero-demo runtime package (no bundled sample demo images in IPA)

echo "==> [3/3] Packaging ${IPA_OUT} (clean POSIX zip, 0 __MACOSX / .DS_Store metadata)..."
find "${STAGE_DIR}" -name ".DS_Store" -delete
(cd "${STAGE_DIR}" && COPYFILE_DISABLE=1 zip -qr -9 -X "${IPA_OUT}" Payload -x "*.DS_Store" -x "*__MACOSX*")
! unzip -l "${IPA_OUT}" | grep -E "(__MACOSX|\.DS_Store)"
IPA_KB=$(awk -v b="$(stat -f%z "${IPA_OUT}")" 'BEGIN { printf "%.1f KB (%.3f MB)", b/1024, b/1048576 }')
echo "==> Built clean unsigned iOS IPA: ${IPA_OUT} (${IPA_KB})"
