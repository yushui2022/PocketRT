#!/usr/bin/env bash
#
# Three-Tier iOS arm64 Binary Size Delta Audit
# Measures:
#   1. Full PocketRT.xcframework disk footprint (3 slices: iOS + iOS-Sim + macOS)
#   2. Single-slice ios-arm64 static & dynamic stripped library sizes
#   3. Exact linked iOS arm64 Mach-O App Binary Delta (`PocketRTHostApp - BlankHostApp`)
#      Enforces hard gate: App Binary Delta < 6,000,000 bytes (6.0 MB).
#
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_ROOT="${ROOT_DIR}/build-apple"

if [[ ! -d "${OUT_ROOT}/PocketRT.xcframework" ]]; then
    "${ROOT_DIR}/scripts/build_xcframework.sh"
fi

IOS_SDK="$(xcrun --sdk iphoneos --show-sdk-path)"
AUDIT_DIR="${OUT_ROOT}/size-audit"
rm -rf "${AUDIT_DIR}"
mkdir -p "${AUDIT_DIR}"

cat > "${AUDIT_DIR}/blank_host.mm" <<'EOF'
#import <Foundation/Foundation.h>
int main(int argc, char** argv) {
    @autoreleasepool {
        NSLog(@"Blank host %d", argc);
    }
    return 0;
}
EOF

cat > "${AUDIT_DIR}/pocketrt_host.mm" <<'EOF'
#import <Foundation/Foundation.h>
#include "pocket_rt.h"

int main(int argc, char** argv) {
    @autoreleasepool {
        prt_capabilities_t caps;
        prt_probe_capabilities(&caps);
        prt_engine_config_t cfg = prt_default_engine_config();
        prt_engine_t* eng = nullptr;
        if (argc > 1 && prt_engine_create(argv[1], &cfg, &eng) == PRT_OK) {
            prt_session_t* sess = nullptr;
            if (prt_session_create(eng, &sess) == PRT_OK) {
                char out[1024];
                size_t len = 0;
                prt_perf_metrics_t m;
                prt_extract_json(sess, nullptr, "Extract", "{\"type\":\"object\"}", out, sizeof(out), &len, &m);
                prt_route_tool_call(sess, "Hi", nullptr, "[{\"name\":\"ping\"}]", out, sizeof(out), &len, &m);
                prt_session_destroy(sess);
            }
            prt_extract_json_batch_pipelined(eng, nullptr, 0, "Batch", "{\"type\":\"object\"}", nullptr, nullptr, nullptr);
            prt_memory_stats_t ms;
            prt_engine_get_memory_stats(eng, &ms);
            NSLog(@"PocketRT %s dirty=%llu", prt_version_string(), (unsigned long long)ms.os_phys_footprint_bytes);
            prt_engine_destroy(eng);
        }
    }
    return 0;
}
EOF

xcrun clang++ -target arm64-apple-ios16.4 -isysroot "${IOS_SDK}" -Oz -fobjc-arc \
    -Wl,-dead_strip -framework Foundation \
    "${AUDIT_DIR}/blank_host.mm" -o "${AUDIT_DIR}/BlankHostApp"
xcrun strip -x "${AUDIT_DIR}/BlankHostApp"

xcrun clang++ -target arm64-apple-ios16.4 -isysroot "${IOS_SDK}" -Oz -fobjc-arc \
    -I"${ROOT_DIR}/core/include" \
    -Wl,-dead_strip -lz \
    -framework Foundation -framework Metal -framework CoreVideo -framework CoreML -framework Accelerate \
    "${AUDIT_DIR}/pocketrt_host.mm" "${OUT_ROOT}/ios-arm64/libpocketrt.a" \
    -o "${AUDIT_DIR}/PocketRTHostApp"
xcrun strip -x "${AUDIT_DIR}/PocketRTHostApp"

XCFRAMEWORK_KB="$(du -sk "${OUT_ROOT}/PocketRT.xcframework" | awk '{print $1}')"
IOS_STATIC_BYTES="$(stat -f%z "${OUT_ROOT}/ios-arm64/libpocketrt.a")"
IOS_DYLIB_BYTES="$(stat -f%z "${OUT_ROOT}/ios-arm64/libpocketrt.dylib")"
BLANK_APP_BYTES="$(stat -f%z "${AUDIT_DIR}/BlankHostApp")"
PRT_APP_BYTES="$(stat -f%z "${AUDIT_DIR}/PocketRTHostApp")"
DELTA_BYTES=$(( PRT_APP_BYTES - BLANK_APP_BYTES ))

python3 - <<EOF
xc_mb = ${XCFRAMEWORK_KB} / 1024.0
st_kb = ${IOS_STATIC_BYTES} / 1024.0
dy_kb = ${IOS_DYLIB_BYTES} / 1024.0
bl_kb = ${BLANK_APP_BYTES} / 1024.0
pr_kb = ${PRT_APP_BYTES} / 1024.0
dl_kb = ${DELTA_BYTES} / 1024.0
dl_mb = dl_kb / 1024.0
ratio = (369.0 * 1024.0) / max(1.0, float(${XCFRAMEWORK_KB}))

print("=== PocketRT iOS arm64 Three-Tier Binary Size Audit ===")
print(f"1. Universal PocketRT.xcframework (3 slices) : {xc_mb:.2f} MB  (vs ~369 MB llama+ORT baseline -> {ratio:.0f}x smaller!)")
print(f"2. Single-slice ios-arm64 libpocketrt.a      : {st_kb:.1f} KB")
print(f"   Single-slice ios-arm64 libpocketrt.dylib  : {dy_kb:.1f} KB  (external .dSYM separated)")
print(f"3. Linked iOS arm64 Mach-O App Binary Delta  : +{dl_kb:.1f} KB (+{dl_mb:.3f} MB)  [Blank={bl_kb:.1f} KB -> Linked={pr_kb:.1f} KB]")
assert ${DELTA_BYTES} < 6000000, f"Binary size gate failed: {dl_mb:.2f} MB >= 6.0 MB"
status = "WITHIN 800 KB TARGET" if ${DELTA_BYTES} < 800 * 1024 else "OVER 800 KB TARGET (below 6.0 MB hard gate)"
print(f"GATE PASSED: Linked iOS arm64 binary delta is {status} (hard ceiling 6.0 MB)!")
EOF
