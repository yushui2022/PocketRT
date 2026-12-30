#!/usr/bin/env bash
#
# Build, Sign, Install, and Execute PocketRT Hardware Verification & Roofline Suite
# directly on a physical connected iPhone (e.g. iPhone 13 4GB RAM) via `xcrun devicectl`.
#
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_ROOT="${ROOT_DIR}/build-apple"
DEVICE_ID="${1:-}"
BUNDLE_ID="${POCKETRT_BUNDLE_ID:-org.pocketrt.devicebench}"

if [[ -z "${DEVICE_ID}" ]]; then
    DEVICE_ID="$(xcrun devicectl list devices 2>/dev/null | awk '/connected|available \(paired\)/ { for (i=1;i<=NF;i++) if ($i ~ /^[0-9A-F]{8}-[0-9A-F]{16}$/) { print $i; exit } }')"
fi
if [[ -z "${DEVICE_ID}" ]]; then
    echo "Usage: $0 <IPHONE_UDID> (or connect a paired physical iPhone over USB)" >&2
    exit 1
fi

if [[ ! -f "${OUT_ROOT}/ios-arm64/libpocketrt.a" ]]; then
    "${ROOT_DIR}/scripts/build_xcframework.sh"
fi

IOS_SDK="$(xcrun --sdk iphoneos --show-sdk-path)"
APP_DIR="${OUT_ROOT}/PocketRTDeviceBench.app"
ENT_PLIST="${OUT_ROOT}/bench_entitlements.plist"
rm -rf "${APP_DIR}"
mkdir -p "${APP_DIR}"

echo "==> [1/4] Compiling PocketRTDeviceBench (arm64-apple-ios16.4)..."
xcrun clang++ -target arm64-apple-ios16.4 -isysroot "${IOS_SDK}" \
    -std=c++20 -O3 -fobjc-arc -Wl,-dead_strip \
    -I"${ROOT_DIR}/core" -I"${ROOT_DIR}/core/include" -I"${ROOT_DIR}/core/internal" \
    -framework UIKit -framework CoreGraphics -framework Foundation -framework Metal -framework CoreVideo -framework CoreML -framework Accelerate -lz \
    "${ROOT_DIR}/apps/ios-device-bench/ios_device_bench.mm" \
    "${OUT_ROOT}/ios-arm64/libpocketrt.a" \
    -o "${APP_DIR}/PocketRTDeviceBench"

cat > "${APP_DIR}/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleExecutable</key>
    <string>PocketRTDeviceBench</string>
    <key>CFBundleIdentifier</key>
    <string>${BUNDLE_ID}</string>
    <key>CFBundleName</key>
    <string>PocketRTBench</string>
    <key>CFBundleDisplayName</key>
    <string>PocketRT</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>0.1.0</string>
    <key>CFBundleVersion</key>
    <string>1</string>
    <key>LSRequiresIPhoneOS</key>
    <true/>
    <key>CFBundleSupportedPlatforms</key>
    <array>
        <string>iPhoneOS</string>
    </array>
    <key>DTPlatformName</key>
    <string>iphoneos</string>
    <key>MinimumOSVersion</key>
    <string>16.4</string>
    <key>UIDeviceFamily</key>
    <array>
        <integer>1</integer>
    </array>
    <key>UILaunchScreen</key>
    <dict/>
    <key>UIApplicationSceneManifest</key>
    <dict>
        <key>UIApplicationSupportsMultipleScenes</key>
        <false/>
        <key>UISceneConfigurations</key>
        <dict>
            <key>UIWindowSceneSessionRoleApplication</key>
            <array>
                <dict>
                    <key>UISceneConfigurationName</key>
                    <string>Default Configuration</string>
                    <key>UISceneDelegateClassName</key>
                    <string>BenchAppDelegate</string>
                </dict>
            </array>
        </dict>
    </dict>
</dict>
</plist>
EOF

# Locate matching development provisioning profile containing DEVICE_ID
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

echo "==> [2/4] Signing PocketRTDeviceBench.app (Team=${TEAM_ID}, Cert=${CERT_SHA1:0:10}...)..."
codesign --force --sign "${CERT_SHA1}" --entitlements "${ENT_PLIST}" "${APP_DIR}"

echo "==> [3/4] Installing PocketRTDeviceBench.app onto physical iPhone (${DEVICE_ID})..."
xcrun devicectl device install app --device "${DEVICE_ID}" "${APP_DIR}"
sleep 1

echo "==> [4/4] Launching live benchmark on physical iPhone (${DEVICE_ID})..."
xcrun devicectl device process launch --console --terminate-existing --device "${DEVICE_ID}" "${BUNDLE_ID}" || true

echo "==> Pulling saved report from iPhone Documents container..."
REPORT_OUT="${OUT_ROOT}/iphone13_benchmark_report.txt"
rm -f "${REPORT_OUT}"
xcrun devicectl device copy from \
    --device "${DEVICE_ID}" \
    --domain-type appDataContainer \
    --domain-identifier "${BUNDLE_ID}" \
    --source "Documents/iphone13_benchmark_report.txt" \
    --destination "${REPORT_OUT}" >/dev/null 2>&1 || true

if [[ -f "${REPORT_OUT}" ]]; then
    echo "================ SAVED IPHONE REPORT ================"
    cat "${REPORT_OUT}"
fi
