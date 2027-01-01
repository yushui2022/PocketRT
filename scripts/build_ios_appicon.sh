#!/usr/bin/env bash
# Compiles a genuine iOS AppIcon Assets.car + fallback PNGs inside <APP_DIR>
# using scripts/render_app_icons.swift + Xcode actool.
set -euo pipefail

APP_DIR="${1:?Usage: build_ios_appicon.sh <APP_DIR>}"
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_DIR}"' EXIT

ASSETS_DIR="${TMP_DIR}/AppIcon.xcassets"
ICONSET="${ASSETS_DIR}/AppIcon.appiconset"
mkdir -p "${ICONSET}"

cat > "${ASSETS_DIR}/Contents.json" <<'EOF'
{
  "info": { "author": "xcode", "version": 1 }
}
EOF

env -u SDKROOT swift "${ROOT_DIR}/scripts/render_app_icons.swift" "${ICONSET}/AppIcon-1024.png" 1024
env -u SDKROOT swift "${ROOT_DIR}/scripts/render_app_icons.swift" "${ICONSET}/AppIcon-180.png" 180
env -u SDKROOT swift "${ROOT_DIR}/scripts/render_app_icons.swift" "${ICONSET}/AppIcon-120.png" 120
env -u SDKROOT swift "${ROOT_DIR}/scripts/render_app_icons.swift" "${ICONSET}/AppIcon-167.png" 167
env -u SDKROOT swift "${ROOT_DIR}/scripts/render_app_icons.swift" "${ICONSET}/AppIcon-152.png" 152

cat > "${ICONSET}/Contents.json" <<'EOF'
{
  "images": [
    { "filename": "AppIcon-120.png", "idiom": "iphone", "scale": "2x", "size": "60x60" },
    { "filename": "AppIcon-180.png", "idiom": "iphone", "scale": "3x", "size": "60x60" },
    { "filename": "AppIcon-152.png", "idiom": "ipad", "scale": "2x", "size": "76x76" },
    { "filename": "AppIcon-167.png", "idiom": "ipad", "scale": "2x", "size": "83.5x83.5" },
    { "filename": "AppIcon-1024.png", "idiom": "ios-marketing", "scale": "1x", "size": "1024x1024" }
  ],
  "info": { "author": "xcode", "version": 1 }
}
EOF

env -u SDKROOT xcrun actool \
    --compile "${APP_DIR}" \
    --platform iphoneos \
    --minimum-deployment-target 16.4 \
    --app-icon AppIcon \
    --output-partial-info-plist "${TMP_DIR}/assetcatalog_info.plist" \
    --notices --warnings --errors \
    "${ASSETS_DIR}" >/dev/null

# Ensure direct icon files exist alongside Assets.car for maximum SpringBoard compatibility
cp -f "${ICONSET}/AppIcon-120.png" "${APP_DIR}/AppIcon60x60@2x.png"
cp -f "${ICONSET}/AppIcon-180.png" "${APP_DIR}/AppIcon60x60@3x.png"
cp -f "${ICONSET}/AppIcon-152.png" "${APP_DIR}/AppIcon76x76@2x~ipad.png"
cp -f "${ICONSET}/AppIcon-167.png" "${APP_DIR}/AppIcon83.5x83.5@2x~ipad.png"
