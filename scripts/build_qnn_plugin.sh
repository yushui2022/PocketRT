#!/usr/bin/env bash
#
# Build optional Qualcomm Snapdragon QNN / Hexagon HTP Vision (v1) + LLM/MoE (v2)
# dynamic operator plugin (`libpocketrt_qnn.so`).
#
# Usage:
#   1. Out-of-the-box Production Android arm64-v8a (ZERO proprietary QAIRT headers needed;
#      uses clean-room `backends/qnn_plugin/qnn_minimal_abi.h` + Android NDK):
#        ./scripts/build_qnn_plugin.sh
#      (If `QNN_SDK_ROOT` / `QAIRT_SDK_ROOT` is set to a Qualcomm SDK containing `include/QNN`,
#       automatically enables `-DPOCKETRT_WITH_QAIRT_SDK=1` provider-table binding as well.)
#   2. Host Production Provider Verification (`QnnHtpLlmOperatorEngine` + `rpcmem` LRU slots):
#        ./scripts/build_qnn_plugin.sh --host
#   3. Host Legacy Deterministic ViT Mock Binary Verification (`PQNN` magic header):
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
    OUT="${OUT_DIR}/libpocketrt_qnn_mock.${EXT}"
    CXX_BIN="${CXX:-clang++}"
    "${CXX_BIN}" -std=c++20 -O2 -shared -fPIC -fvisibility=hidden \
        -I"${ROOT_DIR}/core" -I"${ROOT_DIR}/core/include" -I"${ROOT_DIR}/core/internal" \
        -DPOCKETRT_QNN_MOCK_TEST=1 "${SRC}" -o "${OUT}"
    cp "${OUT}" "${OUT_DIR}/libpocketrt_qnn.${EXT}"
    echo "==> Built host mock QNN plugin: ${OUT}"
    exit 0
fi

if [[ "${1:-}" == "--host" ]]; then
    OUT_DIR="${ROOT_DIR}/build-host"
    mkdir -p "${OUT_DIR}"
    EXT="so"
    EXTRA_LDFLAGS=(-ldl)
    if [[ "$(uname -s)" == "Darwin" ]]; then
        EXT="dylib"
        EXTRA_LDFLAGS=()
    fi
    OUT="${OUT_DIR}/libpocketrt_qnn.${EXT}"
    CXX_BIN="${CXX:-clang++}"
    "${CXX_BIN}" -std=c++20 -O3 -shared -fPIC -fvisibility=hidden \
        -I"${ROOT_DIR}/core" -I"${ROOT_DIR}/core/include" -I"${ROOT_DIR}/core/internal" \
        "${SRC}" ${EXTRA_LDFLAGS[@]+"${EXTRA_LDFLAGS[@]}"} -o "${OUT}"
    SZ="$(stat -f%z "${OUT}" 2>/dev/null || stat -c%s "${OUT}")"
    echo "==> Built host QNN HTP + rpcmem operator plugin: ${OUT} ($((SZ / 1024)) KB)"
    exit 0
fi

NDK_DIR="${ANDROID_NDK_HOME:-}"
if [[ -z "${NDK_DIR}" ]]; then
    NDK_DIR="$(ls -d "${HOME}/Library/Android/sdk/ndk/"* 2>/dev/null | sort -V | tail -n 1 || true)"
fi
if [[ -z "${NDK_DIR}" || ! -d "${NDK_DIR}" ]]; then
    NDK_DIR="$(ls -d "${ANDROID_HOME:-/nonexistent}/ndk/"* 2>/dev/null | sort -V | tail -n 1 || true)"
fi
if [[ -z "${NDK_DIR}" || ! -d "${NDK_DIR}" ]]; then
    echo "Error: ANDROID_NDK_HOME not found." >&2
    exit 1
fi

HOST_TAG="$(uname -s | tr '[:upper:]' '[:lower:]')-$(uname -m)"
TOOLCHAIN="${NDK_DIR}/toolchains/llvm/prebuilt/${HOST_TAG}"
[[ -d "${TOOLCHAIN}" ]] || TOOLCHAIN="${NDK_DIR}/toolchains/llvm/prebuilt/darwin-x86_64"
[[ -d "${TOOLCHAIN}" ]] || TOOLCHAIN="${NDK_DIR}/toolchains/llvm/prebuilt/linux-x86_64"
[[ -d "${TOOLCHAIN}" ]] || TOOLCHAIN="${NDK_DIR}/toolchains/llvm/prebuilt/windows-x86_64"

CXX="${TOOLCHAIN}/bin/aarch64-linux-android26-clang++"
[[ -x "${CXX}" ]] || CXX="${TOOLCHAIN}/bin/aarch64-linux-android26-clang++.cmd"
STRIP="${TOOLCHAIN}/bin/llvm-strip"
[[ -x "${STRIP}" ]] || STRIP="${TOOLCHAIN}/bin/llvm-strip.exe"
OUT_DIR="${ROOT_DIR}/build-android/arm64-v8a"
mkdir -p "${OUT_DIR}"
OUT_SO="${OUT_DIR}/libpocketrt_qnn.so"

QNN_FLAGS=()
QNN_ROOT="${QNN_SDK_ROOT:-${QAIRT_SDK_ROOT:-}}"
if [[ -n "${QNN_ROOT}" && -d "${QNN_ROOT}/include/QNN" ]]; then
    QNN_FLAGS=(-DPOCKETRT_WITH_QAIRT_SDK=1 -I"${QNN_ROOT}/include/QNN")
    MODE_LABEL="QAIRT-SDK + minimal-ABI"
else
    MODE_LABEL="zero-proprietary-header clean-room QNN/rpcmem ABI"
fi

"${CXX}" -std=c++20 -O3 -march=armv8.2-a+fp16+dotprod -shared -fPIC -static-libstdc++ \
    -fno-exceptions -fno-rtti -ffunction-sections -fdata-sections -fvisibility=hidden \
    -Wl,--gc-sections -Wl,--exclude-libs,ALL -Wl,-z,max-page-size=16384 \
    -I"${ROOT_DIR}/core" -I"${ROOT_DIR}/core/include" -I"${ROOT_DIR}/core/internal" \
    ${QNN_FLAGS[@]+"${QNN_FLAGS[@]}"} \
    "${SRC}" -ldl -llog -o "${OUT_SO}"
"${STRIP}" --strip-unneeded "${OUT_SO}"

SZ="$(stat -f%z "${OUT_SO}" 2>/dev/null || stat -c%s "${OUT_SO}")"
echo "==> Built 16KB-aligned Qualcomm QNN HTP v1+v2 plugin (${MODE_LABEL}): ${OUT_SO} ($((SZ / 1024)) KB)"
