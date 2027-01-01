#!/usr/bin/env bash
#
# Build optional Qualcomm Snapdragon QNN / Hexagon HTP vision plugin (`libpocketrt_qnn.so`).
#
# Usage:
#   1. Production Android arm64-v8a against Qualcomm QAIRT / QNN SDK:
#        QNN_SDK_ROOT=/opt/qcom/aistack/qairt/2.29.0 ./scripts/build_qnn_plugin.sh
#   2. Host / CI deterministic mock plugin verification:
#        ./scripts/build_qnn_plugin.sh --mock
#
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="${ROOT_DIR}/tools/qnn_htp_plugin/pocketrt_qnn_htp_wrapper.cpp"

if [[ "${1:-}" == "--mock" ]]; then
    OUT_DIR="${ROOT_DIR}/build-host"
    mkdir -p "${OUT_DIR}"
    EXT="so"
    if [[ "$(uname -s)" == "Darwin" ]]; then EXT="dylib"; fi
    OUT="${OUT_DIR}/libpocketrt_qnn.${EXT}"
    CXX_BIN="${CXX:-clang++}"
    "${CXX_BIN}" -std=c++20 -O2 -shared -fPIC -fvisibility=hidden \
        -DPOCKETRT_QNN_MOCK_TEST=1 "${SRC}" -o "${OUT}"
    echo "==> Built host mock QNN plugin: ${OUT}"
    exit 0
fi

QNN_ROOT="${QNN_SDK_ROOT:-${QAIRT_SDK_ROOT:-}}"
if [[ -z "${QNN_ROOT}" || ! -d "${QNN_ROOT}/include/QNN" ]]; then
    echo "Error: Set QNN_SDK_ROOT (or QAIRT_SDK_ROOT) to a Qualcomm QAIRT SDK containing include/QNN." >&2
    echo "       (Or pass --mock to build the host CI test plugin.)" >&2
    exit 1
fi

NDK_DIR="${ANDROID_NDK_HOME:-}"
if [[ -z "${NDK_DIR}" ]]; then
    NDK_DIR="$(ls -d "${HOME}/Library/Android/sdk/ndk/"* 2>/dev/null | sort -V | tail -n 1 || true)"
fi
if [[ -z "${NDK_DIR}" || ! -d "${NDK_DIR}" ]]; then
    echo "Error: ANDROID_NDK_HOME not found." >&2
    exit 1
fi

HOST_TAG="$(uname -s | tr '[:upper:]' '[:lower:]')-$(uname -m)"
TOOLCHAIN="${NDK_DIR}/toolchains/llvm/prebuilt/${HOST_TAG}"
[[ -d "${TOOLCHAIN}" ]] || TOOLCHAIN="${NDK_DIR}/toolchains/llvm/prebuilt/darwin-x86_64"
[[ -d "${TOOLCHAIN}" ]] || TOOLCHAIN="${NDK_DIR}/toolchains/llvm/prebuilt/linux-x86_64"

CXX="${TOOLCHAIN}/bin/aarch64-linux-android26-clang++"
STRIP="${TOOLCHAIN}/bin/llvm-strip"
OUT_DIR="${ROOT_DIR}/build-android/arm64-v8a"
mkdir -p "${OUT_DIR}"
OUT_SO="${OUT_DIR}/libpocketrt_qnn.so"

"${CXX}" -std=c++20 -Oz -shared -fPIC -static-libstdc++ \
    -ffunction-sections -fdata-sections -fvisibility=hidden \
    -Wl,--gc-sections -Wl,-z,max-page-size=16384 \
    -DPOCKETRT_WITH_QAIRT_SDK=1 -I"${QNN_ROOT}/include/QNN" \
    "${SRC}" -ldl -llog -o "${OUT_SO}"
"${STRIP}" --strip-unneeded "${OUT_SO}"

SZ="$(stat -f%z "${OUT_SO}" 2>/dev/null || stat -c%s "${OUT_SO}")"
echo "==> Built 16KB-aligned Qualcomm QNN HTP plugin: ${OUT_SO} ($((SZ / 1024)) KB)"
