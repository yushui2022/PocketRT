#!/usr/bin/env bash
#
# PocketRT 15-Minute Sustained Thermal Decay & Battery Power (`mAh / 1K tokens`) Runner
#
# Modes:
#   1. Fast CI Self-Test (< 2s):
#        ./scripts/run_sustained_thermal_bench.sh --self-test
#   2. Host macOS / Linux Sustained Run:
#        ./scripts/run_sustained_thermal_bench.sh --model models/Qwen3-0.6B-Q8_0.gguf --duration-sec 900
#   3. Physical Android Phone via `adb` (reads `/sys/class/power_supply/battery` + `thermal_zone*`):
#        ./scripts/run_sustained_thermal_bench.sh --android --model /data/local/tmp/model.gguf \
#            --backend auto --qnn --duration-sec 900 --out-dir build-android/thermal-report
#
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_HOST="${ROOT_DIR}/build-host"

build_host_thermal_bin() {
    mkdir -p "${BUILD_HOST}"
    if [[ ! -f "${BUILD_HOST}/libpocketrt.a" ]]; then
        "${ROOT_DIR}/scripts/run_tests_and_bench.sh"
    fi
    local link_flags=()
    if [[ "$(uname -s)" == "Darwin" ]]; then
        link_flags=(-Wl,-dead_strip -lz -framework Foundation -framework IOKit -framework Metal -framework CoreVideo -framework CoreML -framework Accelerate)
    else
        link_flags=(-Wl,--gc-sections -lpthread -ldl)
    fi
    clang++ -std=c++20 -O3 -I"${ROOT_DIR}/core" -I"${ROOT_DIR}/core/include" \
        "${ROOT_DIR}/tools/bench_sustained_thermal.cpp" "${BUILD_HOST}/libpocketrt.a" \
        "${link_flags[@]}" -o "${BUILD_HOST}/bench_sustained_thermal"
}

if [[ "${1:-}" == "--self-test" ]]; then
    build_host_thermal_bin
    "${BUILD_HOST}/bench_sustained_thermal" --self-test
    exit 0
fi

if [[ "${1:-}" == "--android" ]]; then
    shift
    DEV_MODEL=""
    DURATION="900"
    WINDOW="30"
    BACKEND="auto"
    KV_QUANT="auto"
    USE_QNN=0
    OUT_DIR="${ROOT_DIR}/build-android/thermal-report"

    while [[ $# -gt 0 ]]; do
        case "$1" in
            --model)        DEV_MODEL="$2"; shift 2 ;;
            --duration-sec) DURATION="$2"; shift 2 ;;
            --window-sec)   WINDOW="$2"; shift 2 ;;
            --backend)      BACKEND="$2"; shift 2 ;;
            --kv-quant)     KV_QUANT="$2"; shift 2 ;;
            --qnn)          USE_QNN=1; shift ;;
            --out-dir)      OUT_DIR="$2"; shift 2 ;;
            *) echo "Unknown --android flag: $1" >&2; exit 1 ;;
        esac
    done

    if [[ -z "${DEV_MODEL}" ]]; then
        echo "Error: --android requires --model <local_or_device_path.gguf>" >&2
        exit 1
    fi

    if [[ ! -f "${ROOT_DIR}/build-android/arm64-v8a/bench_sustained_thermal" ]]; then
        "${ROOT_DIR}/scripts/build_android_aar.sh"
    fi

    REMOTE_DIR="/data/local/tmp/pocketrt_thermal"
    adb shell "mkdir -p ${REMOTE_DIR}"
    adb push "${ROOT_DIR}/build-android/arm64-v8a/bench_sustained_thermal" "${REMOTE_DIR}/bench_sustained_thermal" >/dev/null
    adb shell "chmod +x ${REMOTE_DIR}/bench_sustained_thermal"

    QNN_ARGS=""
    if [[ "${USE_QNN}" == "1" ]]; then
        if [[ ! -f "${ROOT_DIR}/build-android/arm64-v8a/libpocketrt_qnn.so" ]]; then
            "${ROOT_DIR}/scripts/build_qnn_plugin.sh"
        fi
        adb push "${ROOT_DIR}/build-android/arm64-v8a/libpocketrt_qnn.so" "${REMOTE_DIR}/libpocketrt_qnn.so" >/dev/null
        QNN_ARGS="--qnn-plugin ${REMOTE_DIR}/libpocketrt_qnn.so"
    fi

    REMOTE_MODEL="${DEV_MODEL}"
    if [[ -f "${DEV_MODEL}" ]]; then
        REMOTE_MODEL="${REMOTE_DIR}/$(basename "${DEV_MODEL}")"
        echo "==> Pushing local GGUF (${DEV_MODEL}) -> ${REMOTE_MODEL}..."
        adb push "${DEV_MODEL}" "${REMOTE_MODEL}"
    fi

    echo "==> Tip: Unplug USB charging (or run 'adb shell dumpsys battery unplug' / Wi-Fi ADB) for exact battery discharge mAh!"
    mkdir -p "${OUT_DIR}"
    # shellcheck disable=SC2086
    adb shell "LD_LIBRARY_PATH=${REMOTE_DIR}:\$LD_LIBRARY_PATH ${REMOTE_DIR}/bench_sustained_thermal \
        --model '${REMOTE_MODEL}' --duration-sec ${DURATION} --window-sec ${WINDOW} \
        --backend ${BACKEND} --kv-quant ${KV_QUANT} ${QNN_ARGS} \
        --out-md ${REMOTE_DIR}/sustained_report.md --out-json ${REMOTE_DIR}/sustained_report.json"

    adb pull "${REMOTE_DIR}/sustained_report.md" "${OUT_DIR}/sustained_report.md" >/dev/null
    adb pull "${REMOTE_DIR}/sustained_report.json" "${OUT_DIR}/sustained_report.json" >/dev/null
    echo "==> Saved Android sustained thermal & battery power reports to: ${OUT_DIR}/"
    exit 0
fi

build_host_thermal_bin
exec "${BUILD_HOST}/bench_sustained_thermal" "$@"
