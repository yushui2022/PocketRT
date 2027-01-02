#!/usr/bin/env bash
#
# Compile, Sign, Install, and Launch PocketRT Showcase & Benchmark SwiftUI App
# directly on a physical connected iPhone (reuses staged GGUFs & CoreML ANE bundles in Documents/).
#
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_ROOT="${ROOT_DIR}/build-apple"
DEVICE_ID="${1:-}"
BUNDLE_ID="${POCKETRT_BUNDLE_ID:-com.wenma.pocketrt.devicebench}"

if [[ -z "${DEVICE_ID}" ]]; then
    DEVICE_ID="$(xcrun devicectl list devices 2>/dev/null | awk '/connected|available \(paired\)/ { for (i=1;i<=NF;i++) if ($i ~ /^[0-9A-F]{8}-[0-9A-F]{16}$/) { print $i; exit } }')"
fi
if [[ -z "${DEVICE_ID}" ]]; then
    echo "Usage: $0 <IPHONE_UDID> (connect a paired physical iPhone over USB)" >&2
    exit 1
fi

if [[ ! -f "${OUT_ROOT}/ios-arm64/libpocketrt.a" ]]; then
    "${ROOT_DIR}/scripts/build_xcframework.sh"
fi

IOS_SDK="$(xcrun --sdk iphoneos --show-sdk-path)"
APP_DIR="${OUT_ROOT}/PocketRTShowcase.app"
OBJ_DIR="${OUT_ROOT}/showcase-objs"
ENT_PLIST="${OUT_ROOT}/showcase_entitlements.plist"
rm -rf "${APP_DIR}" "${OBJ_DIR}"
mkdir -p "${APP_DIR}" "${OBJ_DIR}"

echo "==> [1/4] Compiling PocketRTShowcase SwiftUI App (arm64-apple-ios16.4, linking +416 KB libpocketrt.a)..."
xcrun clang++ -target arm64-apple-ios16.4 -isysroot "${IOS_SDK}" \
    -std=c++20 -O3 -fobjc-arc \
    -I"${ROOT_DIR}/core" -I"${ROOT_DIR}/core/include" -I"${ROOT_DIR}/core/internal" \
    -I"${ROOT_DIR}/apps/ios-showcase" \
    -c "${ROOT_DIR}/apps/ios-showcase/PocketRTBenchBridge.mm" \
    -o "${OBJ_DIR}/PocketRTBenchBridge.o"

xcrun swiftc -target arm64-apple-ios16.4 -sdk "${IOS_SDK}" -O \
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
echo "    Compiled PocketRTShowcase stripped Mach-O binary: ${APP_BIN_KB} KB"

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

PROFILE_PATH=""
for p in "$HOME/Library/Developer/Xcode/UserData/Provisioning Profiles"/*.mobileprovision; do
    [[ -f "$p" ]] || continue
    if security cms -D -i "$p" 2>/dev/null | grep -q "${DEVICE_ID}"; then
        if security cms -D -i "$p" 2>/dev/null | grep -q '\.\*</string>'; then
            PROFILE_PATH="$p"
            break
        fi
    fi
done
if [[ -z "${PROFILE_PATH}" ]]; then
    echo "Error: Could not find a wildcard provisioning profile containing device ${DEVICE_ID}" >&2
    exit 1
fi

TEAM_ID="$(security cms -D -i "${PROFILE_PATH}" | plutil -extract TeamIdentifier.0 raw -)"
CERT_SHA1="$(python3 -c '
import hashlib, plistlib, subprocess, sys
pl = plistlib.loads(subprocess.check_output(["security", "cms", "-D", "-i", sys.argv[1]]))
print(hashlib.sha1(pl["DeveloperCertificates"][0]).hexdigest().upper())
' "${PROFILE_PATH}")"

cp "${PROFILE_PATH}" "${APP_DIR}/embedded.mobileprovision"

cat > "${ENT_PLIST}" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>application-identifier</key>
    <string>${TEAM_ID}.${BUNDLE_ID}</string>
    <key>com.apple.developer.team-identifier</key>
    <string>${TEAM_ID}</string>
    <key>get-task-allow</key>
    <true/>
</dict>
</plist>
EOF

echo "==> [2/4] Signing PocketRTShowcase.app (Team=${TEAM_ID}, Cert=${CERT_SHA1:0:10}...)..."
codesign --force --sign "${CERT_SHA1}" --entitlements "${ENT_PLIST}" "${APP_DIR}"

echo "==> [3/4] Installing PocketRTShowcase.app onto physical iPhone (${DEVICE_ID})..."
xcrun devicectl device install app --device "${DEVICE_ID}" "${APP_DIR}"
sleep 1

echo "==> [4/4] Launching PocketRT Showcase App on your iPhone (${DEVICE_ID})!"
xcrun devicectl device process launch --terminate-existing --device "${DEVICE_ID}" "${BUNDLE_ID}"
echo "==> Done! Pick up your iPhone 13 (even in Airplane Mode!) and test Camera HUD, JSON OCR, and Roofline Scorecard."
