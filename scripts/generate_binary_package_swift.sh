#!/usr/bin/env bash
#
# Packages PocketRT.xcframework.zip, computes the official SwiftPM SHA-256 checksum,
# and emits build-apple/Package.binary.swift for zero-compile binary Swift Package distribution.
# (Root Package.swift remains pure source-based and unsafeFlags-free for standard remote SPM.)
#
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_ROOT="${ROOT_DIR}/build-apple"
VERSION="${POCKETRT_VERSION:-0.3.1}"
REPO_URL="${POCKETRT_REPO_URL:-https://github.com/yushui2022/PocketRT}"
ZIP_PATH="${OUT_ROOT}/PocketRT.xcframework.zip"
MANIFEST_OUT="${OUT_ROOT}/Package.binary.swift"

if [[ ! -d "${OUT_ROOT}/PocketRT.xcframework" ]]; then
    env -u SDKROOT "${ROOT_DIR}/scripts/build_xcframework.sh"
fi

rm -f "${ZIP_PATH}"
find "${OUT_ROOT}/PocketRT.xcframework" -name ".DS_Store" -delete
(
    cd "${OUT_ROOT}"
    COPYFILE_DISABLE=1 zip -qr -9 -X "${ZIP_PATH}" PocketRT.xcframework -x "*.DS_Store" -x "*__MACOSX*" -x "*/._*"
)
if unzip -l "${ZIP_PATH}" | grep -qE "(__MACOSX|\.DS_Store|/\._)"; then
    echo "ERROR: ${ZIP_PATH} contains macOS AppleDouble / __MACOSX metadata!" >&2
    exit 1
fi

CHECKSUM="$(env -u SDKROOT swift package compute-checksum "${ZIP_PATH}")"
DOWNLOAD_URL="${REPO_URL}/releases/download/v${VERSION}/PocketRT.xcframework.zip"

cat > "${MANIFEST_OUT}" <<EOF
// swift-tools-version: 5.9
import PackageDescription

// Zero-compile Binary SwiftPM Manifest for PocketRT v${VERSION}
// Checksum verified against: ${ZIP_PATH##*/}
let package = Package(
    name: "PocketRT",
    platforms: [
        .iOS(.v16),
        .macOS(.v13)
    ],
    products: [
        .library(
            name: "PocketRT",
            targets: ["PocketRT"]
        )
    ],
    targets: [
        .binaryTarget(
            name: "PocketRTCore",
            url: "${DOWNLOAD_URL}",
            checksum: "${CHECKSUM}"
        ),
        .target(
            name: "PocketRT",
            dependencies: ["PocketRTCore"],
            path: "sdk-ios/Sources/PocketRT",
            linkerSettings: [
                .linkedLibrary("c++"),
                .linkedLibrary("z"),
                .linkedFramework("Foundation"),
                .linkedFramework("Metal"),
                .linkedFramework("CoreVideo"),
                .linkedFramework("CoreML"),
                .linkedFramework("Accelerate")
            ]
        )
    ]
)
EOF

ZIP_MB="$(awk -v b="$(stat -f%z "${ZIP_PATH}" 2>/dev/null || stat -c%s "${ZIP_PATH}")" 'BEGIN { printf "%.2f MB", b/1048576 }')"
echo "==> Packaged ${ZIP_PATH} (${ZIP_MB})"
echo "    SHA-256 : ${CHECKSUM}"
echo "    Manifest: ${MANIFEST_OUT}"
