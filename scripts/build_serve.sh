#!/usr/bin/env bash
#
# Build optional standalone zero-dependency local OpenAI-compatible server:
#   build-host/pocketrt-serve
# Kept strictly outside core/ and backends/ so PocketRT Core SDK stays 100% zero-network.
#
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${ROOT_DIR}/build-host"

if [[ ! -f "${BUILD_DIR}/libpocketrt.a" ]]; then
    echo "==> Building libpocketrt.a first..."
    "${ROOT_DIR}/scripts/run_tests_and_bench.sh" >/dev/null
fi

if [[ "$(uname -s)" == "Darwin" ]]; then
    LINK_FLAGS=(-Wl,-dead_strip -lz -framework Foundation -framework Metal -framework CoreVideo -framework CoreML -framework Accelerate -framework CoreGraphics -framework ImageIO)
else
    LINK_FLAGS=(-Wl,--gc-sections -lpthread -ldl)
fi

echo "==> Compiling standalone tools/pocketrt-serve.cpp -> ${BUILD_DIR}/pocketrt-serve..."
clang++ -std=c++20 -O2 \
    -I"${ROOT_DIR}/core" -I"${ROOT_DIR}/core/include" -I"${ROOT_DIR}/core/internal" \
    "${ROOT_DIR}/tools/pocketrt-serve.cpp" "${BUILD_DIR}/libpocketrt.a" \
    "${LINK_FLAGS[@]}" -o "${BUILD_DIR}/pocketrt-serve"

BIN_KB=$(($(stat -f%z "${BUILD_DIR}/pocketrt-serve" 2>/dev/null || stat -c%s "${BUILD_DIR}/pocketrt-serve") / 1024))
echo "==> Built ${BUILD_DIR}/pocketrt-serve (${BIN_KB} KB)"
