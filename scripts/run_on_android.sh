#!/usr/bin/env bash
#
# Push and execute PocketRT Android arm64-v8a Hardware Verification & Roofline Suite
# on a connected physical Android device (or arm64 Android emulator) over ADB.
#
# Usage:
#   ./scripts/run_on_android.sh [ADB_SERIAL] [--models-dir /path/to/local/ggufs]
#
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_ROOT="${ROOT_DIR}/build-android"
BENCH_BIN="${OUT_ROOT}/arm64-v8a/pocketrt_android_bench"

SERIAL=""
LOCAL_MODELS_DIR=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --models-dir) LOCAL_MODELS_DIR="$2"; shift 2 ;;
        *) SERIAL="$1"; shift ;;
    esac
done

ADB="$(command -v adb || echo "${HOME}/Library/Android/sdk/platform-tools/adb")"
if [[ ! -x "${ADB}" ]]; then
    echo "Error: adb not found." >&2
    exit 1
fi

if [[ ! -x "${BENCH_BIN}" ]]; then
    "${ROOT_DIR}/scripts/build_android_aar.sh"
fi

ADB_ARGS=()
if [[ -n "${SERIAL}" ]]; then
    ADB_ARGS=(-s "${SERIAL}")
fi

DEV_STATE="$("${ADB}" "${ADB_ARGS[@]}" get-state 2>/dev/null || true)"
if [[ "${DEV_STATE}" != "device" ]]; then
    echo "Error: No connected Android device in 'device' state. Run 'adb devices' to check." >&2
    exit 1
fi

ABI="$("${ADB}" "${ADB_ARGS[@]}" shell getprop ro.product.cpu.abi | tr -d '\r')"
echo "==> Connected Android Device ABI: ${ABI}"
if [[ "${ABI}" != "arm64-v8a" ]]; then
    echo "Error: Expected arm64-v8a Android device, got '${ABI}'." >&2
    exit 1
fi

REMOTE_DIR="/data/local/tmp/pocketrt"
"${ADB}" "${ADB_ARGS[@]}" shell "mkdir -p ${REMOTE_DIR}/models"
echo "==> Pushing pocketrt_android_bench -> ${REMOTE_DIR}/ ..."
"${ADB}" "${ADB_ARGS[@]}" push "${BENCH_BIN}" "${REMOTE_DIR}/pocketrt_android_bench" >/dev/null
"${ADB}" "${ADB_ARGS[@]}" shell "chmod +x ${REMOTE_DIR}/pocketrt_android_bench"

REMOTE_MODELS_ARG=""
if [[ -n "${LOCAL_MODELS_DIR}" && -d "${LOCAL_MODELS_DIR}" ]]; then
    REMOTE_MODELS_ARG="${REMOTE_DIR}/models"
    for f in qwen2.5-0.5b-instruct-q4_0.gguf Qwen3-0.6B-Q8_0.gguf MiniCPM5-1B-Q8_0.gguf MiniCPM-V-4_7-1B-Q4_0.gguf; do
        if [[ -f "${LOCAL_MODELS_DIR}/${f}" ]]; then
            if ! "${ADB}" "${ADB_ARGS[@]}" shell "test -f ${REMOTE_DIR}/models/${f}"; then
                echo "==> Staging ${f} -> ${REMOTE_DIR}/models/ ..."
                "${ADB}" "${ADB_ARGS[@]}" push "${LOCAL_MODELS_DIR}/${f}" "${REMOTE_DIR}/models/${f}"
            fi
        fi
    done
fi

REPORT_OUT="${OUT_ROOT}/android_benchmark_report.txt"
echo "==> Executing PocketRT Android arm64-v8a Verification Suite..."
"${ADB}" "${ADB_ARGS[@]}" shell "${REMOTE_DIR}/pocketrt_android_bench ${REMOTE_MODELS_ARG}" | tee "${REPORT_OUT}"
echo "==> Saved Android report to ${REPORT_OUT}"
