#!/usr/bin/env bash
#
# Physical 4GB iPhone 13 (or any tethered iOS device) Raw Jetsam & Receipt Demo Capture
#
# Runs PocketRT's on-device benchmark/receipt probe via Xcode `devicectl` and archives
# a verbatim raw log with device model, iOS version, PocketRT git SHA, and model SHA-256
# directly into `docs/benchmarks/raw/iphone13_4gb/` so every iPhone 13 claim in README
# and BENCHMARK_REPORT.md is backed by a traceable raw artifact.
#
# Usage:
#   ./scripts/run_iphone13_jetsam_capture.sh [out_log_name]
#
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${ROOT_DIR}/docs/benchmarks/raw/iphone13_4gb"
LOG_NAME="${1:-iphone13_4gb_qwen3vl2b_capture_$(date +%Y%m%d_%H%M%S).log}"
OUT_LOG="${OUT_DIR}/${LOG_NAME}"

mkdir -p "${OUT_DIR}"

echo "=== PocketRT Physical iPhone 13 Raw Capture ==="
if ! command -v xcrun >/dev/null 2>&1; then
    echo "Error: xcrun / Xcode command-line tools not found." >&2
    exit 1
fi

DEVICES_OUT="$(xcrun devicectl list devices 2>&1 || true)"
if ! echo "${DEVICES_OUT}" | grep -Eqi "connected|available"; then
    echo "No tethered physical iOS device detected by 'xcrun devicectl list devices'." >&2
    echo "Connect a 4GB iPhone 13 via USB, unlock/trust this Mac, then re-run:" >&2
    echo "  ./scripts/run_iphone13_jetsam_capture.sh" >&2
    exit 2
fi

{
    echo "=== PocketRT Physical iOS Device Raw Log ==="
    echo "Timestamp     : $(date '+%Y-%m-%d %H:%M:%S %Z')"
    echo "PocketRT Git  : $(git -C "${ROOT_DIR}" rev-parse --short HEAD) ($(git -C "${ROOT_DIR}" status --short | wc -l | tr -d ' ') dirty files)"
    echo "Host Xcode    : $(xcodebuild -version | tr '\n' ' ')"
    echo ""
    echo "--- Connected iOS Devices ---"
    echo "${DEVICES_OUT}"
    echo ""
    echo "--- Running scripts/run_on_iphone.sh ---"
    "${ROOT_DIR}/scripts/run_on_iphone.sh"
} 2>&1 | tee "${OUT_LOG}"

echo ""
echo "Archived verbatim iPhone raw log -> ${OUT_LOG}"
echo "Tip: Record a 30s QuickTime screen capture of offline SROIE receipt extraction on the"
echo "     tethered iPhone 13 at the same time for the Phase-3 showcase demo."
