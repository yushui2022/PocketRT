#!/usr/bin/env bash
set -euo pipefail

# Builds & signs a 16KB page-aligned native PocketRT Android Showcase APK (~1 MB)
# using pure Android SDK CLI tools (aapt2 + javac + d8 + zipalign -P 16 + apksigner) — zero Gradle required.

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
APP_DIR="$REPO_ROOT/apps/android-showcase"
OUT_DIR="$REPO_ROOT/build-android/showcase-apk"
SO_PATH="$REPO_ROOT/build-android/arm64-v8a/libpocketrt_jni.so"
APK_OUT="$REPO_ROOT/build-android/PocketRTShowcase.apk"

ANDROID_SDK="${ANDROID_HOME:-${ANDROID_SDK_ROOT:-$HOME/Library/Android/sdk}}"
BUILD_TOOLS="$(ls -d "$ANDROID_SDK/build-tools"/* 2>/dev/null | sort -V | tail -n 1 || true)"
PLATFORM_JAR="$(ls -d "$ANDROID_SDK/platforms"/android-*/android.jar 2>/dev/null | sort -V | tail -n 1 || true)"

if [[ -z "$BUILD_TOOLS" || -z "$PLATFORM_JAR" ]]; then
  echo "ERROR: Android SDK build-tools or android.jar not found under $ANDROID_SDK" >&2
  exit 1
fi

if [[ ! -f "$SO_PATH" ]]; then
  echo "==> libpocketrt_jni.so missing; building arm64-v8a engine first..."
  "$REPO_ROOT/scripts/build_android_aar.sh"
fi

rm -rf "$OUT_DIR"
mkdir -p \
  "$OUT_DIR/res/mipmap-xhdpi" \
  "$OUT_DIR/res/mipmap-xxhdpi" \
  "$OUT_DIR/res/mipmap-xxxhdpi" \
  "$OUT_DIR/res/mipmap-anydpi-v26" \
  "$OUT_DIR/res/drawable-xxxhdpi" \
  "$OUT_DIR/res/values" \
  "$OUT_DIR/assets" "$OUT_DIR/gen" "$OUT_DIR/classes" "$OUT_DIR/dex" "$OUT_DIR/pkg/lib/arm64-v8a"

# 1. Generate optically centered high-DPI & Android Adaptive PocketRT Kangaroo launcher icons
if command -v swift >/dev/null 2>&1 && [[ -f "$REPO_ROOT/scripts/render_app_icons.swift" ]]; then
  env -u SDKROOT swift "$REPO_ROOT/scripts/render_app_icons.swift" "$OUT_DIR/res/mipmap-xhdpi/ic_launcher.png" 96
  env -u SDKROOT swift "$REPO_ROOT/scripts/render_app_icons.swift" "$OUT_DIR/res/mipmap-xxhdpi/ic_launcher.png" 144
  env -u SDKROOT swift "$REPO_ROOT/scripts/render_app_icons.swift" "$OUT_DIR/res/mipmap-xxxhdpi/ic_launcher.png" 192
  env -u SDKROOT swift "$REPO_ROOT/scripts/render_app_icons.swift" "$OUT_DIR/res/drawable-xxxhdpi/ic_launcher_foreground.png" 432 --transparent
  cat > "$OUT_DIR/res/values/ic_launcher_background.xml" <<'EOF'
<?xml version="1.0" encoding="utf-8"?>
<resources>
    <color name="ic_launcher_background">#FAFBFD</color>
</resources>
EOF
  cat > "$OUT_DIR/res/mipmap-anydpi-v26/ic_launcher.xml" <<'EOF'
<?xml version="1.0" encoding="utf-8"?>
<adaptive-icon xmlns:android="http://schemas.android.com/apk/res/android">
    <background android:drawable="@color/ic_launcher_background"/>
    <foreground android:drawable="@drawable/ic_launcher_foreground"/>
</adaptive-icon>
EOF
fi
if [[ ! -f "$OUT_DIR/res/mipmap-xxhdpi/ic_launcher.png" ]]; then
  python3 - "$OUT_DIR/res/mipmap-xxhdpi/ic_launcher.png" <<'PY'
import struct, zlib, sys
w, h = 144, 144
raw = bytearray()
for y in range(h):
    raw.append(0)
    for x in range(w):
        dx, dy = x - 72, y - 72
        if dx*dx + dy*dy < 52*52:
            raw.extend((176, 67, 34, 255))
        else:
            raw.extend((250, 251, 253, 255))
def chunk(t, d):
    return struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(t + d) & 0xffffffff)
png = b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 6, 0, 0, 0)) + chunk(b'IDAT', zlib.compress(bytes(raw), 9)) + chunk(b'IEND', b'')
open(sys.argv[1], 'wb').write(png)
PY
fi

# 2. Pure zero-demo runtime package (no bundled sample demo images in APK)

echo "==> [1/5] Compiling Android resources & Manifest with aapt2..."
"$BUILD_TOOLS/aapt2" compile --dir "$OUT_DIR/res" -o "$OUT_DIR/res.zip"
AAPT_ASSETS_ARGS=()
if [[ -n "$(ls -A "$OUT_DIR/assets" 2>/dev/null)" ]]; then
  AAPT_ASSETS_ARGS=(-A "$OUT_DIR/assets")
fi
"$BUILD_TOOLS/aapt2" link \
  -o "$OUT_DIR/unsigned.apk" \
  -I "$PLATFORM_JAR" \
  --manifest "$APP_DIR/AndroidManifest.xml" \
  --java "$OUT_DIR/gen" \
  ${AAPT_ASSETS_ARGS[@]+"${AAPT_ASSETS_ARGS[@]}"} \
  "$OUT_DIR/res.zip"

echo "==> [2/5] Compiling Java sources (JDK -> bytecode)..."
javac -source 11 -target 11 -cp "$PLATFORM_JAR" -d "$OUT_DIR/classes" \
  "$APP_DIR/src/org/pocketrt/PocketNative.java" \
  "$APP_DIR/src/org/pocketrt/showcase/DesignSystem.java" \
  "$APP_DIR/src/org/pocketrt/showcase/ChatStore.java" \
  "$APP_DIR/src/org/pocketrt/showcase/TavernStore.java" \
  "$APP_DIR/src/org/pocketrt/showcase/VoiceAssistant.java" \
  "$APP_DIR/src/org/pocketrt/showcase/TavernPanelBuilder.java" \
  "$APP_DIR/src/org/pocketrt/showcase/LocalApiServer.java" \
  "$APP_DIR/src/org/pocketrt/showcase/MainActivity.java" \
  "$OUT_DIR/gen/org/pocketrt/showcase/R.java"

echo "==> [3/5] Dexing with d8 (min-api 26)..."
"$BUILD_TOOLS/d8" --min-api 26 --lib "$PLATFORM_JAR" --output "$OUT_DIR/dex" \
  $(find "$OUT_DIR/classes" -name "*.class")

echo "==> [4/5] Packaging classes.dex + uncompressed 16KB-aligned libpocketrt_jni.so..."
cp "$OUT_DIR/dex/classes.dex" "$OUT_DIR/pkg/classes.dex"
cp "$SO_PATH" "$OUT_DIR/pkg/lib/arm64-v8a/libpocketrt_jni.so"
(
  cd "$OUT_DIR/pkg"
  zip -q -u "$OUT_DIR/unsigned.apk" classes.dex
  # Store .so UNCOMPRESSED (-0) so Android 15/16+ can mmap it directly at 16KB alignment (extractNativeLibs=false)!
  zip -q -0 -u "$OUT_DIR/unsigned.apk" lib/arm64-v8a/libpocketrt_jni.so
)

echo "==> [5/5] Aligning to 16KB page boundaries (zipalign -P 16) & signing with apksigner..."
"$BUILD_TOOLS/zipalign" -f -P 16 4 "$OUT_DIR/unsigned.apk" "$OUT_DIR/aligned.apk"

KEYSTORE="$HOME/.android/debug.keystore"
if [[ ! -f "$KEYSTORE" ]]; then
  mkdir -p "$HOME/.android"
  keytool -genkeypair -v -keystore "$KEYSTORE" -storepass android -alias androiddebugkey \
    -keypass android -keyalg RSA -keysize 2048 -validity 10000 \
    -dname "CN=PocketRT Debug,O=PocketRT,C=US" >/dev/null 2>&1
fi

"$BUILD_TOOLS/apksigner" sign \
  --ks "$KEYSTORE" \
  --ks-pass pass:android \
  --key-pass pass:android \
  --out "$APK_OUT" \
  "$OUT_DIR/aligned.apk"

"$BUILD_TOOLS/apksigner" verify "$APK_OUT"
APK_KB=$(awk -v b="$(stat -f%z "$APK_OUT" 2>/dev/null || stat -c%s "$APK_OUT")" 'BEGIN { printf "%.1f KB (%.3f MB)", b/1024, b/1048576 }')
echo "==> Built & verified 16KB-aligned APK: $APK_OUT ($APK_KB)"
