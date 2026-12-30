#include "../../core/internal/backend_iface.hpp"
#include "../../core/runtime/memory_budget.hpp"

#if defined(__APPLE__)
#include <TargetConditionals.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <CoreVideo/CoreVideo.h>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <mutex>
#include <vector>

namespace pocketrt {

namespace {

static const char* kEmbeddedMetalSource = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant uint W_TYPE    [[function_constant(0)]];
constant uint ATTN_HD   [[function_constant(1)]];
constant bool RMS_FUSED [[function_constant(2)]];
constant uint W_TYPE_B  [[function_constant(3)]];

struct MvParams {
    ulong w_off;
    ulong b_off;
    ulong rms_off;
    uint  batch_m;
    uint  out_dim;
    uint  in_dim;
    uint  mode;   // 0: store y = scale*dot, 1: y += scale*dot, 2: store y = dot + bias[row]
    float scale;
    float rms_eps;
};

struct GateUpParams {
    ulong wg_off;
    ulong wu_off;
    ulong rms_off;
    uint  batch_m;
    uint  out_dim;
    uint  in_dim;
    float rms_eps;
};

struct SparseMvParams {
    ulong w_off;
    uint  num_rows;
    uint  in_dim;
    float scale;
};

struct LmArgmaxParams {
    ulong w_off;
    ulong rms_off;
    uint  vocab_size;
    uint  in_dim;
    uint  row_stride; // num_tgs * 8 * 2 (or num_tgs * 8 for multi-M)
    uint  batch_m;    // 1..4
    float scale;
};

struct ArgmaxPair { float val; uint idx; };

inline void store_mv_out(device float* y, device const uchar* w_raw, constant MvParams& p, uint m, uint row, float val) {
    const ulong idx = ulong(m) * ulong(p.out_dim) + ulong(row);
    if (p.mode == 1u) {
        y[idx] = fma(val, p.scale, y[idx]);
    } else if (p.mode == 2u) {
        device const float* bias = reinterpret_cast<device const float*>(w_raw + p.b_off);
        y[idx] = val + bias[row];
    } else {
        y[idx] = val * p.scale;
    }
}

// ============================================================================
// 1. ULTRA-HIGH-BANDWIDTH 1-SIMDGROUP/TG DECODE KERNELS (M = 1..7)
//    Explicitly unrolled NR=2 scalar accumulators (zero dynamic-array spill!)
//    + exact FP32 float4 ALU -> 100% Oracle parity & ~950+ tok/s HW throughput!
// ============================================================================

kernel void prt_q4_0_mv4(
    device const uchar* w_raw [[buffer(0)]],
    device const float* x     [[buffer(1)]],
    device float* y           [[buffer(2)]],
    constant MvParams& p      [[buffer(3)]],
    uint3 tgid                [[threadgroup_position_in_grid]],
    uint tiisg                [[thread_index_in_simdgroup]]
) {
    const uint row0 = tgid.x * 2u;
    const uint m    = tgid.y;
    if (row0 >= p.out_dim || m >= p.batch_m) return;
    const uint nb = p.in_dim >> 5;
    const ulong rstride = ulong(nb) * 18ul;
    const bool has1 = (row0 + 1u) < p.out_dim;
    device const uchar* base0 = w_raw + p.w_off + ulong(row0) * rstride;
    device const uchar* base1 = has1 ? (base0 + rstride) : base0;
    device const float* xm = x + ulong(m) * ulong(p.in_dim);
    device const float* rw = RMS_FUSED ? reinterpret_cast<device const float*>(w_raw + p.rms_off) : nullptr;

    const uint bl = tiisg >> 2;
    const uint sl = tiisg & 3u;
    const uint xs = sl * 4u;
    const ulong qs = 2ul + ulong(sl) * 4ul;

    float acc0 = 0.0f, acc1 = 0.0f, ss = 0.0f;
    for (uint b = bl; b < nb; b += 8u) {
        const uint off_l = (b << 5) + xs;
        float4 xl = *reinterpret_cast<device const packed_float4*>(xm + off_l);
        float4 xh = *reinterpret_cast<device const packed_float4*>(xm + off_l + 16u);
        if (RMS_FUSED) {
            ss += dot(xl, xl) + dot(xh, xh);
            xl *= *reinterpret_cast<device const packed_float4*>(rw + off_l);
            xh *= *reinterpret_cast<device const packed_float4*>(rw + off_l + 16u);
        }
        const float4 xhs = xh * (1.0f / 16.0f);
        const float  sx  = -8.0f * ((xl.x + xl.y) + (xl.z + xl.w) + (xh.x + xh.y) + (xh.z + xh.w));
        const ulong boff = ulong(b) * 18ul;

        device const uchar* rp0 = base0 + boff;
        const float  d0 = float(*reinterpret_cast<device const half*>(rp0));
        const uchar4 q0 = *reinterpret_cast<device const packed_uchar4*>(rp0 + qs);
        acc0 = fma(d0, dot(float4(q0 & 0x0Fu), xl) + dot(float4(q0 & 0xF0u), xhs) + sx, acc0);

        device const uchar* rp1 = base1 + boff;
        const float  d1 = float(*reinterpret_cast<device const half*>(rp1));
        const uchar4 q1 = *reinterpret_cast<device const packed_uchar4*>(rp1 + qs);
        acc1 = fma(d1, dot(float4(q1 & 0x0Fu), xl) + dot(float4(q1 & 0xF0u), xhs) + sx, acc1);
    }
    const float inv = RMS_FUSED ? rsqrt(simd_sum(ss) / float(p.in_dim) + p.rms_eps) : 1.0f;
    const float t0 = simd_sum(acc0) * inv;
    const float t1 = simd_sum(acc1) * inv;
    if (tiisg == 0) {
        store_mv_out(y, w_raw, p, m, row0, t0);
        if (has1) store_mv_out(y, w_raw, p, m, row0 + 1u, t1);
    }
}

kernel void prt_q4_0_gate_up_swiglu(
    device const uchar* w_raw [[buffer(0)]],
    device const float* x     [[buffer(1)]],
    device float* y           [[buffer(2)]],
    constant GateUpParams& p  [[buffer(3)]],
    uint3 tgid                [[threadgroup_position_in_grid]],
    uint tiisg                [[thread_index_in_simdgroup]]
) {
    const uint row = tgid.x;
    const uint m   = tgid.y;
    if (row >= p.out_dim || m >= p.batch_m) return;
    const uint nb = p.in_dim >> 5;
    const ulong rstride = ulong(nb) * 18ul;
    device const uchar* bg = w_raw + p.wg_off + ulong(row) * rstride;
    device const uchar* bu = w_raw + p.wu_off + ulong(row) * rstride;
    device const float* xm = x + ulong(m) * ulong(p.in_dim);
    device const float* rw = RMS_FUSED ? reinterpret_cast<device const float*>(w_raw + p.rms_off) : nullptr;

    const uint bl = tiisg >> 2;
    const uint sl = tiisg & 3u;
    const uint xs = sl * 4u;
    const ulong qs = 2ul + ulong(sl) * 4ul;

    float ag = 0.0f, au = 0.0f, ss = 0.0f;
    for (uint b = bl; b < nb; b += 8u) {
        const uint off_l = (b << 5) + xs;
        float4 xl = *reinterpret_cast<device const packed_float4*>(xm + off_l);
        float4 xh = *reinterpret_cast<device const packed_float4*>(xm + off_l + 16u);
        if (RMS_FUSED) {
            ss += dot(xl, xl) + dot(xh, xh);
            xl *= *reinterpret_cast<device const packed_float4*>(rw + off_l);
            xh *= *reinterpret_cast<device const packed_float4*>(rw + off_l + 16u);
        }
        const float4 xhs = xh * (1.0f / 16.0f);
        const float  sx  = -8.0f * ((xl.x + xl.y) + (xl.z + xl.w) + (xh.x + xh.y) + (xh.z + xh.w));
        const ulong boff = ulong(b) * 18ul;

        device const uchar* rpg = bg + boff;
        const float  dg = float(*reinterpret_cast<device const half*>(rpg));
        const uchar4 qg = *reinterpret_cast<device const packed_uchar4*>(rpg + qs);
        ag = fma(dg, dot(float4(qg & 0x0Fu), xl) + dot(float4(qg & 0xF0u), xhs) + sx, ag);

        device const uchar* rpu = bu + boff;
        const float  du = float(*reinterpret_cast<device const half*>(rpu));
        const uchar4 qu = *reinterpret_cast<device const packed_uchar4*>(rpu + qs);
        au = fma(du, dot(float4(qu & 0x0Fu), xl) + dot(float4(qu & 0xF0u), xhs) + sx, au);
    }
    const float inv = RMS_FUSED ? rsqrt(simd_sum(ss) / float(p.in_dim) + p.rms_eps) : 1.0f;
    const float gv = simd_sum(ag) * inv;
    const float uv = simd_sum(au) * inv;
    if (tiisg == 0) {
        y[ulong(m) * ulong(p.out_dim) + ulong(row)] = (gv / (1.0f + exp(-gv))) * uv;
    }
}

kernel void prt_q8_0_mv4(
    device const uchar* w_raw [[buffer(0)]],
    device const float* x     [[buffer(1)]],
    device float* y           [[buffer(2)]],
    constant MvParams& p      [[buffer(3)]],
    uint3 tgid                [[threadgroup_position_in_grid]],
    uint tiisg                [[thread_index_in_simdgroup]]
) {
    const uint row0 = tgid.x * 2u;
    const uint m    = tgid.y;
    if (row0 >= p.out_dim || m >= p.batch_m) return;
    const uint nb = p.in_dim >> 5;
    const ulong rstride = ulong(nb) * 34ul;
    const bool has1 = (row0 + 1u) < p.out_dim;
    device const uchar* base0 = w_raw + p.w_off + ulong(row0) * rstride;
    device const uchar* base1 = has1 ? (base0 + rstride) : base0;
    device const float* xm = x + ulong(m) * ulong(p.in_dim);
    device const float* rw = RMS_FUSED ? reinterpret_cast<device const float*>(w_raw + p.rms_off) : nullptr;

    const uint bl = tiisg >> 2;
    const uint sl = (tiisg & 3u) * 8u;

    float acc0 = 0.0f, acc1 = 0.0f, ss = 0.0f;
    for (uint b = bl; b < nb; b += 8u) {
        const uint off_l = (b << 5) + sl;
        float4 x0 = *reinterpret_cast<device const packed_float4*>(xm + off_l);
        float4 x1 = *reinterpret_cast<device const packed_float4*>(xm + off_l + 4u);
        if (RMS_FUSED) {
            ss += dot(x0, x0) + dot(x1, x1);
            x0 *= *reinterpret_cast<device const packed_float4*>(rw + off_l);
            x1 *= *reinterpret_cast<device const packed_float4*>(rw + off_l + 4u);
        }
        const ulong boff = ulong(b) * 34ul;

        device const uchar* rp0 = base0 + boff;
        const float d0 = float(*reinterpret_cast<device const half*>(rp0));
        acc0 = fma(d0, dot(float4(*reinterpret_cast<device const packed_char4*>(rp0 + 2ul + sl)), x0)
                     + dot(float4(*reinterpret_cast<device const packed_char4*>(rp0 + 6ul + sl)), x1), acc0);

        device const uchar* rp1 = base1 + boff;
        const float d1 = float(*reinterpret_cast<device const half*>(rp1));
        acc1 = fma(d1, dot(float4(*reinterpret_cast<device const packed_char4*>(rp1 + 2ul + sl)), x0)
                     + dot(float4(*reinterpret_cast<device const packed_char4*>(rp1 + 6ul + sl)), x1), acc1);
    }
    const float inv = RMS_FUSED ? rsqrt(simd_sum(ss) / float(p.in_dim) + p.rms_eps) : 1.0f;
    const float t0 = simd_sum(acc0) * inv;
    const float t1 = simd_sum(acc1) * inv;
    if (tiisg == 0) {
        store_mv_out(y, w_raw, p, m, row0, t0);
        if (has1) store_mv_out(y, w_raw, p, m, row0 + 1u, t1);
    }
}

kernel void prt_q8_0_gate_up_swiglu(
    device const uchar* w_raw [[buffer(0)]],
    device const float* x     [[buffer(1)]],
    device float* y           [[buffer(2)]],
    constant GateUpParams& p  [[buffer(3)]],
    uint3 tgid                [[threadgroup_position_in_grid]],
    uint tiisg                [[thread_index_in_simdgroup]]
) {
    const uint row = tgid.x;
    const uint m   = tgid.y;
    if (row >= p.out_dim || m >= p.batch_m) return;
    const uint nb = p.in_dim >> 5;
    const ulong rstride = ulong(nb) * 34ul;
    device const uchar* bg = w_raw + p.wg_off + ulong(row) * rstride;
    device const uchar* bu = w_raw + p.wu_off + ulong(row) * rstride;
    device const float* xm = x + ulong(m) * ulong(p.in_dim);
    device const float* rw = RMS_FUSED ? reinterpret_cast<device const float*>(w_raw + p.rms_off) : nullptr;

    const uint bl = tiisg >> 2;
    const uint sl = (tiisg & 3u) * 8u;
    float ag = 0.0f, au = 0.0f, ss = 0.0f;
    for (uint b = bl; b < nb; b += 8u) {
        const uint off_l = (b << 5) + sl;
        float4 x0 = *reinterpret_cast<device const packed_float4*>(xm + off_l);
        float4 x1 = *reinterpret_cast<device const packed_float4*>(xm + off_l + 4u);
        if (RMS_FUSED) {
            ss += dot(x0, x0) + dot(x1, x1);
            x0 *= *reinterpret_cast<device const packed_float4*>(rw + off_l);
            x1 *= *reinterpret_cast<device const packed_float4*>(rw + off_l + 4u);
        }
        const ulong boff = ulong(b) * 34ul;

        device const uchar* rpg = bg + boff;
        const float dg = float(*reinterpret_cast<device const half*>(rpg));
        ag = fma(dg, dot(float4(*reinterpret_cast<device const packed_char4*>(rpg + 2ul + sl)), x0)
                   + dot(float4(*reinterpret_cast<device const packed_char4*>(rpg + 6ul + sl)), x1), ag);

        device const uchar* rpu = bu + boff;
        const float du = float(*reinterpret_cast<device const half*>(rpu));
        au = fma(du, dot(float4(*reinterpret_cast<device const packed_char4*>(rpu + 2ul + sl)), x0)
                   + dot(float4(*reinterpret_cast<device const packed_char4*>(rpu + 6ul + sl)), x1), au);
    }
    const float inv = RMS_FUSED ? rsqrt(simd_sum(ss) / float(p.in_dim) + p.rms_eps) : 1.0f;
    const float gv = simd_sum(ag) * inv;
    const float uv = simd_sum(au) * inv;
    if (tiisg == 0) y[ulong(m) * ulong(p.out_dim) + ulong(row)] = (gv / (1.0f + exp(-gv))) * uv;
}

kernel void prt_q4_k_mv2(
    device const uchar* w_raw [[buffer(0)]],
    device const float* x     [[buffer(1)]],
    device float* y           [[buffer(2)]],
    constant MvParams& p      [[buffer(3)]],
    uint3 tgid                [[threadgroup_position_in_grid]],
    uint tiisg                [[thread_index_in_simdgroup]]
) {
    const uint row0 = tgid.x * 2u;
    const uint m    = tgid.y;
    if (row0 >= p.out_dim || m >= p.batch_m) return;
    const uint nb = p.in_dim >> 8;
    const ulong rstride = ulong(nb) * 144ul;
    const bool has1 = (row0 + 1u) < p.out_dim;
    device const uchar* base0 = w_raw + p.w_off + ulong(row0) * rstride;
    device const uchar* base1 = has1 ? (base0 + rstride) : base0;
    device const float* xm = x + ulong(m) * ulong(p.in_dim);
    device const float* rw = RMS_FUSED ? reinterpret_cast<device const float*>(w_raw + p.rms_off) : nullptr;

    const uint bl  = tiisg >> 3;
    const uint s   = tiisg & 7u;
    const uint grp = s >> 1;
    const uint hi  = s & 1u;
    const ulong q_off = 16ul + ulong(grp) * 32ul;
    const float scl   = hi ? (1.0f / 16.0f) : 1.0f;
    const uchar mask  = hi ? 0xF0u : 0x0Fu;

    float acc0 = 0.0f, acc1 = 0.0f, ss = 0.0f;
    for (uint b = bl; b < nb; b += 4u) {
        const ulong boff = ulong(b) * 144ul;
        device const uchar* blk0 = base0 + boff;
        device const uchar* blk1 = base1 + boff;
        const float d0  = float(*reinterpret_cast<device const half*>(blk0));
        const float dm0 = float(*reinterpret_cast<device const half*>(blk0 + 2ul));
        const float d1  = float(*reinterpret_cast<device const half*>(blk1));
        const float dm1 = float(*reinterpret_cast<device const half*>(blk1 + 2ul));
        const uchar sc0 = (s < 4u) ? (blk0[4u + s] & 63u) : uchar((blk0[8u + s] & 0x0Fu) | ((blk0[s] >> 6) << 4));
        const uchar mn0 = (s < 4u) ? (blk0[8u + s] & 63u) : uchar((blk0[8u + s] >> 4)    | ((blk0[4u + s] >> 6) << 4));
        const uchar sc1 = (s < 4u) ? (blk1[4u + s] & 63u) : uchar((blk1[8u + s] & 0x0Fu) | ((blk1[s] >> 6) << 4));
        const uchar mn1 = (s < 4u) ? (blk1[8u + s] & 63u) : uchar((blk1[8u + s] >> 4)    | ((blk1[4u + s] >> 6) << 4));
        const uint x_off = (b << 8) + (s << 5);
        device const uchar* qp0 = blk0 + q_off;
        device const uchar* qp1 = blk1 + q_off;
        float dp0 = 0.0f, dp1 = 0.0f, sx = 0.0f;
        for (uint k = 0; k < 8u; ++k) {
            float4 v = *reinterpret_cast<device const packed_float4*>(xm + x_off + k * 4u);
            if (RMS_FUSED) {
                ss += dot(v, v);
                v *= *reinterpret_cast<device const packed_float4*>(rw + x_off + k * 4u);
            }
            sx += (v.x + v.y) + (v.z + v.w);
            dp0 += dot(float4((*reinterpret_cast<device const packed_uchar4*>(qp0 + k * 4u)) & mask), v);
            dp1 += dot(float4((*reinterpret_cast<device const packed_uchar4*>(qp1 + k * 4u)) & mask), v);
        }
        acc0 = fma(d0 * float(sc0) * scl, dp0, fma(-dm0 * float(mn0), sx, acc0));
        acc1 = fma(d1 * float(sc1) * scl, dp1, fma(-dm1 * float(mn1), sx, acc1));
    }
    const float inv = RMS_FUSED ? rsqrt(simd_sum(ss) / float(p.in_dim) + p.rms_eps) : 1.0f;
    const float t0 = simd_sum(acc0) * inv;
    const float t1 = simd_sum(acc1) * inv;
    if (tiisg == 0) {
        store_mv_out(y, w_raw, p, m, row0, t0);
        if (has1) store_mv_out(y, w_raw, p, m, row0 + 1u, t1);
    }
}

kernel void prt_q4_k_gate_up_swiglu(
    device const uchar* w_raw [[buffer(0)]],
    device const float* x     [[buffer(1)]],
    device float* y           [[buffer(2)]],
    constant GateUpParams& p  [[buffer(3)]],
    uint3 tgid                [[threadgroup_position_in_grid]],
    uint tiisg                [[thread_index_in_simdgroup]]
) {
    const uint row = tgid.x;
    const uint m   = tgid.y;
    if (row >= p.out_dim || m >= p.batch_m) return;
    const uint nb = p.in_dim >> 8;
    const ulong rstride = ulong(nb) * 144ul;
    device const uchar* bg = w_raw + p.wg_off + ulong(row) * rstride;
    device const uchar* bu = w_raw + p.wu_off + ulong(row) * rstride;
    device const float* xm = x + ulong(m) * ulong(p.in_dim);
    device const float* rw = RMS_FUSED ? reinterpret_cast<device const float*>(w_raw + p.rms_off) : nullptr;

    const uint bl  = tiisg >> 3;
    const uint s   = tiisg & 7u;
    const uint grp = s >> 1;
    const uint hi  = s & 1u;
    const ulong q_off = 16ul + ulong(grp) * 32ul;
    const float scl   = hi ? (1.0f / 16.0f) : 1.0f;
    const uchar mask  = hi ? 0xF0u : 0x0Fu;

    float ag = 0.0f, au = 0.0f, ss = 0.0f;
    for (uint b = bl; b < nb; b += 4u) {
        const ulong boff = ulong(b) * 144ul;
        device const uchar* blkg = bg + boff;
        device const uchar* blku = bu + boff;
        const float dg  = float(*reinterpret_cast<device const half*>(blkg));
        const float dmg = float(*reinterpret_cast<device const half*>(blkg + 2ul));
        const float du  = float(*reinterpret_cast<device const half*>(blku));
        const float dmu = float(*reinterpret_cast<device const half*>(blku + 2ul));
        const uchar scg = (s < 4u) ? (blkg[4u + s] & 63u) : uchar((blkg[8u + s] & 0x0Fu) | ((blkg[s] >> 6) << 4));
        const uchar mng = (s < 4u) ? (blkg[8u + s] & 63u) : uchar((blkg[8u + s] >> 4)    | ((blkg[4u + s] >> 6) << 4));
        const uchar scu = (s < 4u) ? (blku[4u + s] & 63u) : uchar((blku[8u + s] & 0x0Fu) | ((blku[s] >> 6) << 4));
        const uchar mnu = (s < 4u) ? (blku[8u + s] & 63u) : uchar((blku[8u + s] >> 4)    | ((blku[4u + s] >> 6) << 4));
        const uint x_off = (b << 8) + (s << 5);
        device const uchar* qpg = blkg + q_off;
        device const uchar* qpu = blku + q_off;
        float dpg = 0.0f, dpu = 0.0f, sx = 0.0f;
        for (uint k = 0; k < 8u; ++k) {
            float4 v = *reinterpret_cast<device const packed_float4*>(xm + x_off + k * 4u);
            if (RMS_FUSED) {
                ss += dot(v, v);
                v *= *reinterpret_cast<device const packed_float4*>(rw + x_off + k * 4u);
            }
            sx += (v.x + v.y) + (v.z + v.w);
            dpg += dot(float4((*reinterpret_cast<device const packed_uchar4*>(qpg + k * 4u)) & mask), v);
            dpu += dot(float4((*reinterpret_cast<device const packed_uchar4*>(qpu + k * 4u)) & mask), v);
        }
        ag = fma(dg * float(scg) * scl, dpg, fma(-dmg * float(mng), sx, ag));
        au = fma(du * float(scu) * scl, dpu, fma(-dmu * float(mnu), sx, au));
    }
    const float inv = RMS_FUSED ? rsqrt(simd_sum(ss) / float(p.in_dim) + p.rms_eps) : 1.0f;
    const float gv = simd_sum(ag) * inv;
    const float uv = simd_sum(au) * inv;
    if (tiisg == 0) y[ulong(m) * ulong(p.out_dim) + ulong(row)] = (gv / (1.0f + exp(-gv))) * uv;
}

kernel void prt_q6_k_mv2(
    device const uchar* w_raw [[buffer(0)]],
    device const float* x     [[buffer(1)]],
    device float* y           [[buffer(2)]],
    constant MvParams& p      [[buffer(3)]],
    uint3 tgid                [[threadgroup_position_in_grid]],
    uint tiisg                [[thread_index_in_simdgroup]]
) {
    const uint row0 = tgid.x * 2u;
    const uint m    = tgid.y;
    if (row0 >= p.out_dim || m >= p.batch_m) return;
    const uint nb = p.in_dim >> 8;
    const ulong rstride = ulong(nb) * 210ul;
    const bool has1 = (row0 + 1u) < p.out_dim;
    device const uchar* base0 = w_raw + p.w_off + ulong(row0) * rstride;
    device const uchar* base1 = has1 ? (base0 + rstride) : base0;
    device const float* xm = x + ulong(m) * ulong(p.in_dim);
    device const float* rw = RMS_FUSED ? reinterpret_cast<device const float*>(w_raw + p.rms_off) : nullptr;

    const uint bl       = tiisg >> 4;
    const uint s        = tiisg & 15u;
    const uint half_idx = s >> 3;
    const uint quad     = (s >> 1) & 3u;
    const uint l0       = (s & 1u) * 16u;
    const uint x_sub    = half_idx * 128u + quad * 32u + l0;
    const ulong ql_off  = ulong(half_idx * 64u + ((quad & 1u) ? 32u : 0u) + l0);
    const ulong qh_off  = 128ul + ulong(half_idx * 32u + l0);
    const uchar nib_sh  = uchar((quad >= 2u) ? 4u : 0u);
    const uchar qh_sh   = uchar(quad * 2u);

    float acc0 = 0.0f, acc1 = 0.0f, ss = 0.0f;
    for (uint b = bl; b < nb; b += 2u) {
        const ulong boff = ulong(b) * 210ul;
        device const uchar* blk0 = base0 + boff;
        device const uchar* blk1 = base1 + boff;
        const float dsc0 = float(*reinterpret_cast<device const half*>(blk0 + 208ul)) * float(as_type<char>(blk0[192u + s]));
        const float dsc1 = float(*reinterpret_cast<device const half*>(blk1 + 208ul)) * float(as_type<char>(blk1[192u + s]));
        const uint x_off = (b << 8) + x_sub;
        float dp0 = 0.0f, dp1 = 0.0f, sx = 0.0f;
        for (uint k = 0; k < 4u; ++k) {
            float4 v = *reinterpret_cast<device const packed_float4*>(xm + x_off + k * 4u);
            if (RMS_FUSED) {
                ss += dot(v, v);
                v *= *reinterpret_cast<device const packed_float4*>(rw + x_off + k * 4u);
            }
            sx += (v.x + v.y) + (v.z + v.w);
            const uchar4 ql0 = *reinterpret_cast<device const packed_uchar4*>(blk0 + ql_off + k * 4u);
            const uchar4 qh0 = *reinterpret_cast<device const packed_uchar4*>(blk0 + qh_off + k * 4u);
            dp0 += dot(float4(((ql0 >> nib_sh) & uchar(0x0Fu)) | (((qh0 >> qh_sh) & uchar(3u)) << 4)), v);
            const uchar4 ql1 = *reinterpret_cast<device const packed_uchar4*>(blk1 + ql_off + k * 4u);
            const uchar4 qh1 = *reinterpret_cast<device const packed_uchar4*>(blk1 + qh_off + k * 4u);
            dp1 += dot(float4(((ql1 >> nib_sh) & uchar(0x0Fu)) | (((qh1 >> qh_sh) & uchar(3u)) << 4)), v);
        }
        acc0 = fma(dsc0, fma(-32.0f, sx, dp0), acc0);
        acc1 = fma(dsc1, fma(-32.0f, sx, dp1), acc1);
    }
    const float inv = RMS_FUSED ? rsqrt(simd_sum(ss) / float(p.in_dim) + p.rms_eps) : 1.0f;
    const float t0 = simd_sum(acc0) * inv;
    const float t1 = simd_sum(acc1) * inv;
    if (tiisg == 0) {
        store_mv_out(y, w_raw, p, m, row0, t0);
        if (has1) store_mv_out(y, w_raw, p, m, row0 + 1u, t1);
    }
}

kernel void prt_float_mv(
    device const uchar* w_raw [[buffer(0)]],
    device const float* x     [[buffer(1)]],
    device float* y           [[buffer(2)]],
    constant MvParams& p      [[buffer(3)]],
    uint3 tgid                [[threadgroup_position_in_grid]],
    uint tiisg                [[thread_index_in_simdgroup]]
) {
    const uint row0 = tgid.x * 2u;
    const uint m    = tgid.y;
    if (row0 >= p.out_dim || m >= p.batch_m) return;
    const bool has1 = (row0 + 1u) < p.out_dim;
    device const float* xm = x + ulong(m) * ulong(p.in_dim);
    device const float* rw = RMS_FUSED ? reinterpret_cast<device const float*>(w_raw + p.rms_off) : nullptr;
    float acc0 = 0.0f, acc1 = 0.0f, ss = 0.0f;
    if (W_TYPE == 1u) {
        device const half* w0 = reinterpret_cast<device const half*>(w_raw + p.w_off) + ulong(row0) * ulong(p.in_dim);
        device const half* w1 = has1 ? (w0 + ulong(p.in_dim)) : w0;
        for (uint i = tiisg; i < p.in_dim; i += 32u) {
            float xv = xm[i];
            if (RMS_FUSED) { ss = fma(xv, xv, ss); xv *= rw[i]; }
            acc0 = fma(float(w0[i]), xv, acc0);
            acc1 = fma(float(w1[i]), xv, acc1);
        }
    } else if (W_TYPE == 30u) {
        device const ushort* w0 = reinterpret_cast<device const ushort*>(w_raw + p.w_off) + ulong(row0) * ulong(p.in_dim);
        device const ushort* w1 = has1 ? (w0 + ulong(p.in_dim)) : w0;
        for (uint i = tiisg; i < p.in_dim; i += 32u) {
            float xv = xm[i];
            if (RMS_FUSED) { ss = fma(xv, xv, ss); xv *= rw[i]; }
            acc0 = fma(as_type<float>(uint(w0[i]) << 16), xv, acc0);
            acc1 = fma(as_type<float>(uint(w1[i]) << 16), xv, acc1);
        }
    } else {
        device const float* w0 = reinterpret_cast<device const float*>(w_raw + p.w_off) + ulong(row0) * ulong(p.in_dim);
        device const float* w1 = has1 ? (w0 + ulong(p.in_dim)) : w0;
        for (uint i = tiisg; i < p.in_dim; i += 32u) {
            float xv = xm[i];
            if (RMS_FUSED) { ss = fma(xv, xv, ss); xv *= rw[i]; }
            acc0 = fma(w0[i], xv, acc0);
            acc1 = fma(w1[i], xv, acc1);
        }
    }
    const float inv = RMS_FUSED ? rsqrt(simd_sum(ss) / float(p.in_dim) + p.rms_eps) : 1.0f;
    const float t0 = simd_sum(acc0) * inv;
    const float t1 = simd_sum(acc1) * inv;
    if (tiisg == 0) {
        store_mv_out(y, w_raw, p, m, row0, t0);
        if (has1) store_mv_out(y, w_raw, p, m, row0 + 1u, t1);
    }
}

inline ulong type_rstride_wt(uint in_dim, uint wt) {
    if      (wt == 2u)  return ulong(in_dim >> 5) * 18ul;
    else if (wt == 3u)  return ulong(in_dim >> 5) * 20ul;
    else if (wt == 6u)  return ulong(in_dim >> 5) * 22ul;
    else if (wt == 8u)  return ulong(in_dim >> 5) * 34ul;
    else if (wt == 10u) return ulong(in_dim >> 8) * 84ul;
    else if (wt == 11u) return ulong(in_dim >> 8) * 110ul;
    else if (wt == 12u) return ulong(in_dim >> 8) * 144ul;
    else if (wt == 13u) return ulong(in_dim >> 8) * 176ul;
    else if (wt == 14u) return ulong(in_dim >> 8) * 210ul;
    else if (wt == 1u || wt == 30u) return ulong(in_dim) * 2ul;
    return ulong(in_dim) * 4ul;
}

kernel void prt_q2_k_mv2(
    device const uchar* w_raw [[buffer(0)]],
    device const float* x     [[buffer(1)]],
    device float* y           [[buffer(2)]],
    constant MvParams& p      [[buffer(3)]],
    uint3 tgid                [[threadgroup_position_in_grid]],
    uint tiisg                [[thread_index_in_simdgroup]]
) {
    const uint row0 = tgid.x * 2u;
    const uint m    = tgid.y;
    if (row0 >= p.out_dim || m >= p.batch_m) return;
    const uint nb = p.in_dim >> 8;
    const ulong rstride = ulong(nb) * 84ul;
    const bool has1 = (row0 + 1u) < p.out_dim;
    device const uchar* base0 = w_raw + p.w_off + ulong(row0) * rstride;
    device const uchar* base1 = has1 ? (base0 + rstride) : base0;
    device const float* xm = x + ulong(m) * ulong(p.in_dim);
    device const float* rw = RMS_FUSED ? reinterpret_cast<device const float*>(w_raw + p.rms_off) : nullptr;

    const uint bl    = tiisg >> 4;
    const uint s     = tiisg & 15u;
    const uint hi    = s >> 3;
    const uint shift = ((s >> 1) & 3u) * 2u;
    const uint l0    = (s & 1u) * 16u;
    const ulong q_off = 16ul + ulong(hi * 32u + l0);

    float acc0 = 0.0f, acc1 = 0.0f, ss = 0.0f;
    for (uint b = bl; b < nb; b += 2u) {
        const ulong boff = ulong(b) * 84ul;
        device const uchar* blk0 = base0 + boff;
        device const uchar* blk1 = base1 + boff;
        const float d0  = float(*reinterpret_cast<device const half*>(blk0 + 80ul));
        const float dm0 = float(*reinterpret_cast<device const half*>(blk0 + 82ul));
        const float d1  = float(*reinterpret_cast<device const half*>(blk1 + 80ul));
        const float dm1 = float(*reinterpret_cast<device const half*>(blk1 + 82ul));
        const uchar sc0 = blk0[s], sc1 = blk1[s];
        const uint x_off = (b << 8) + (s << 4);
        device const uchar* qp0 = blk0 + q_off;
        device const uchar* qp1 = blk1 + q_off;
        float dp0 = 0.0f, dp1 = 0.0f, sx = 0.0f;
        for (uint j = 0; j < 4u; ++j) {
            float4 v = *reinterpret_cast<device const packed_float4*>(xm + x_off + j * 4u);
            if (RMS_FUSED) {
                ss += dot(v, v);
                v *= *reinterpret_cast<device const packed_float4*>(rw + x_off + j * 4u);
            }
            sx += (v.x + v.y) + (v.z + v.w);
            const uchar4 q0 = ((*reinterpret_cast<device const packed_uchar4*>(qp0 + j * 4u)) >> shift) & uchar(3u);
            const uchar4 q1 = ((*reinterpret_cast<device const packed_uchar4*>(qp1 + j * 4u)) >> shift) & uchar(3u);
            dp0 += dot(float4(q0), v);
            dp1 += dot(float4(q1), v);
        }
        acc0 = fma(d0 * float(sc0 & 0x0Fu), dp0, fma(-dm0 * float(sc0 >> 4), sx, acc0));
        acc1 = fma(d1 * float(sc1 & 0x0Fu), dp1, fma(-dm1 * float(sc1 >> 4), sx, acc1));
    }
    const float inv = RMS_FUSED ? rsqrt(simd_sum(ss) / float(p.in_dim) + p.rms_eps) : 1.0f;
    const float t0 = simd_sum(acc0) * inv;
    const float t1 = simd_sum(acc1) * inv;
    if (tiisg == 0) {
        store_mv_out(y, w_raw, p, m, row0, t0);
        if (has1) store_mv_out(y, w_raw, p, m, row0 + 1u, t1);
    }
}

kernel void prt_q3_k_mv2(
    device const uchar* w_raw [[buffer(0)]],
    device const float* x     [[buffer(1)]],
    device float* y           [[buffer(2)]],
    constant MvParams& p      [[buffer(3)]],
    uint3 tgid                [[threadgroup_position_in_grid]],
    uint tiisg                [[thread_index_in_simdgroup]]
) {
    const uint row0 = tgid.x * 2u;
    const uint m    = tgid.y;
    if (row0 >= p.out_dim || m >= p.batch_m) return;
    const uint nb = p.in_dim >> 8;
    const ulong rstride = ulong(nb) * 110ul;
    const bool has1 = (row0 + 1u) < p.out_dim;
    device const uchar* base0 = w_raw + p.w_off + ulong(row0) * rstride;
    device const uchar* base1 = has1 ? (base0 + rstride) : base0;
    device const float* xm = x + ulong(m) * ulong(p.in_dim);
    device const float* rw = RMS_FUSED ? reinterpret_cast<device const float*>(w_raw + p.rms_off) : nullptr;

    const uint bl    = tiisg >> 4;
    const uint s     = tiisg & 15u;
    const uint hi    = s >> 3;
    const uint shift = ((s >> 1) & 3u) * 2u;
    const uint l0    = (s & 1u) * 16u;
    const uchar hm_m = uchar(1u << (s >> 1));
    const ulong q_off = 32ul + ulong(hi * 32u + l0);
    const ulong h_off = ulong(l0);

    float acc0 = 0.0f, acc1 = 0.0f, ss = 0.0f;
    for (uint b = bl; b < nb; b += 2u) {
        const ulong boff = ulong(b) * 110ul;
        device const uchar* blk0 = base0 + boff;
        device const uchar* blk1 = base1 + boff;
        const float d0 = float(*reinterpret_cast<device const half*>(blk0 + 108ul));
        const float d1 = float(*reinterpret_cast<device const half*>(blk1 + 108ul));
        const uchar lo0 = (s < 8u) ? (blk0[96u + s] & 0x0Fu) : (blk0[96u + s - 8u] >> 4);
        const uchar hi0 = (blk0[104u + (s & 3u)] >> ((s >> 2) * 2u)) & 3u;
        const float sc0 = float(int(lo0 | (hi0 << 4)) - 32);
        const uchar lo1 = (s < 8u) ? (blk1[96u + s] & 0x0Fu) : (blk1[96u + s - 8u] >> 4);
        const uchar hi1 = (blk1[104u + (s & 3u)] >> ((s >> 2) * 2u)) & 3u;
        const float sc1 = float(int(lo1 | (hi1 << 4)) - 32);
        const uint x_off = (b << 8) + (s << 4);
        device const uchar* qp0 = blk0 + q_off;
        device const uchar* hp0 = blk0 + h_off;
        device const uchar* qp1 = blk1 + q_off;
        device const uchar* hp1 = blk1 + h_off;
        float dp0 = 0.0f, dp1 = 0.0f;
        for (uint j = 0; j < 4u; ++j) {
            float4 v = *reinterpret_cast<device const packed_float4*>(xm + x_off + j * 4u);
            if (RMS_FUSED) {
                ss += dot(v, v);
                v *= *reinterpret_cast<device const packed_float4*>(rw + x_off + j * 4u);
            }
            const uchar4 q0 = ((*reinterpret_cast<device const packed_uchar4*>(qp0 + j * 4u)) >> shift) & uchar(3u);
            const uchar4 h0 = (*reinterpret_cast<device const packed_uchar4*>(hp0 + j * 4u)) & hm_m;
            const float4 w0 = float4(int4(q0) - select(int4(4), int4(0), h0 != uchar4(0)));
            dp0 += dot(w0, v);
            const uchar4 q1 = ((*reinterpret_cast<device const packed_uchar4*>(qp1 + j * 4u)) >> shift) & uchar(3u);
            const uchar4 h1 = (*reinterpret_cast<device const packed_uchar4*>(hp1 + j * 4u)) & hm_m;
            const float4 w1 = float4(int4(q1) - select(int4(4), int4(0), h1 != uchar4(0)));
            dp1 += dot(w1, v);
        }
        acc0 = fma(d0 * sc0, dp0, acc0);
        acc1 = fma(d1 * sc1, dp1, acc1);
    }
    const float inv = RMS_FUSED ? rsqrt(simd_sum(ss) / float(p.in_dim) + p.rms_eps) : 1.0f;
    const float t0 = simd_sum(acc0) * inv;
    const float t1 = simd_sum(acc1) * inv;
    if (tiisg == 0) {
        store_mv_out(y, w_raw, p, m, row0, t0);
        if (has1) store_mv_out(y, w_raw, p, m, row0 + 1u, t1);
    }
}

kernel void prt_q4_1_mv2(
    device const uchar* w_raw [[buffer(0)]],
    device const float* x     [[buffer(1)]],
    device float* y           [[buffer(2)]],
    constant MvParams& p      [[buffer(3)]],
    uint3 tgid                [[threadgroup_position_in_grid]],
    uint tiisg                [[thread_index_in_simdgroup]]
) {
    const uint row0 = tgid.x * 2u;
    const uint m    = tgid.y;
    if (row0 >= p.out_dim || m >= p.batch_m) return;
    const uint nb = p.in_dim >> 5;
    const ulong rstride = ulong(nb) * 20ul;
    const bool has1 = (row0 + 1u) < p.out_dim;
    device const uchar* base0 = w_raw + p.w_off + ulong(row0) * rstride;
    device const uchar* base1 = has1 ? (base0 + rstride) : base0;
    device const float* xm = x + ulong(m) * ulong(p.in_dim);
    device const float* rw = RMS_FUSED ? reinterpret_cast<device const float*>(w_raw + p.rms_off) : nullptr;

    const uint bl = tiisg >> 2;
    const uint sl = tiisg & 3u;
    const uint xs = sl * 4u;
    const ulong qs = 4ul + ulong(sl) * 4ul;

    float acc0 = 0.0f, acc1 = 0.0f, ss = 0.0f;
    for (uint b = bl; b < nb; b += 8u) {
        const uint off_l = (b << 5) + xs;
        float4 xl = *reinterpret_cast<device const packed_float4*>(xm + off_l);
        float4 xh = *reinterpret_cast<device const packed_float4*>(xm + off_l + 16u);
        if (RMS_FUSED) {
            ss += dot(xl, xl) + dot(xh, xh);
            xl *= *reinterpret_cast<device const packed_float4*>(rw + off_l);
            xh *= *reinterpret_cast<device const packed_float4*>(rw + off_l + 16u);
        }
        const float4 xhs = xh * (1.0f / 16.0f);
        const float  sx  = (xl.x + xl.y) + (xl.z + xl.w) + (xh.x + xh.y) + (xh.z + xh.w);
        const ulong boff = ulong(b) * 20ul;

        device const uchar* rp0 = base0 + boff;
        const float  d0 = float(*reinterpret_cast<device const half*>(rp0));
        const float  m0 = float(*reinterpret_cast<device const half*>(rp0 + 2ul));
        const uchar4 q0 = *reinterpret_cast<device const packed_uchar4*>(rp0 + qs);
        acc0 = fma(d0, dot(float4(q0 & 0x0Fu), xl) + dot(float4(q0 & 0xF0u), xhs), fma(m0, sx, acc0));

        device const uchar* rp1 = base1 + boff;
        const float  d1 = float(*reinterpret_cast<device const half*>(rp1));
        const float  m1 = float(*reinterpret_cast<device const half*>(rp1 + 2ul));
        const uchar4 q1 = *reinterpret_cast<device const packed_uchar4*>(rp1 + qs);
        acc1 = fma(d1, dot(float4(q1 & 0x0Fu), xl) + dot(float4(q1 & 0xF0u), xhs), fma(m1, sx, acc1));
    }
    const float inv = RMS_FUSED ? rsqrt(simd_sum(ss) / float(p.in_dim) + p.rms_eps) : 1.0f;
    const float t0 = simd_sum(acc0) * inv;
    const float t1 = simd_sum(acc1) * inv;
    if (tiisg == 0) {
        store_mv_out(y, w_raw, p, m, row0, t0);
        if (has1) store_mv_out(y, w_raw, p, m, row0 + 1u, t1);
    }
}

kernel void prt_q5_0_mv2(
    device const uchar* w_raw [[buffer(0)]],
    device const float* x     [[buffer(1)]],
    device float* y           [[buffer(2)]],
    constant MvParams& p      [[buffer(3)]],
    uint3 tgid                [[threadgroup_position_in_grid]],
    uint tiisg                [[thread_index_in_simdgroup]]
) {
    const uint row0 = tgid.x * 2u;
    const uint m    = tgid.y;
    if (row0 >= p.out_dim || m >= p.batch_m) return;
    const uint nb = p.in_dim >> 5;
    const ulong rstride = ulong(nb) * 22ul;
    const bool has1 = (row0 + 1u) < p.out_dim;
    device const uchar* base0 = w_raw + p.w_off + ulong(row0) * rstride;
    device const uchar* base1 = has1 ? (base0 + rstride) : base0;
    device const float* xm = x + ulong(m) * ulong(p.in_dim);
    device const float* rw = RMS_FUSED ? reinterpret_cast<device const float*>(w_raw + p.rms_off) : nullptr;

    const uint bl = tiisg >> 2;
    const uint sl = tiisg & 3u;
    const uint xs = sl * 4u;
    const ulong qs = 6ul + ulong(sl) * 4ul;

    float acc0 = 0.0f, acc1 = 0.0f, ss = 0.0f;
    for (uint b = bl; b < nb; b += 8u) {
        const uint off_l = (b << 5) + xs;
        float4 xl = *reinterpret_cast<device const packed_float4*>(xm + off_l);
        float4 xh = *reinterpret_cast<device const packed_float4*>(xm + off_l + 16u);
        if (RMS_FUSED) {
            ss += dot(xl, xl) + dot(xh, xh);
            xl *= *reinterpret_cast<device const packed_float4*>(rw + off_l);
            xh *= *reinterpret_cast<device const packed_float4*>(rw + off_l + 16u);
        }
        const ulong boff = ulong(b) * 22ul;

        device const uchar* rp0 = base0 + boff;
        const float  d0 = float(*reinterpret_cast<device const half*>(rp0));
        const uchar4 b0 = *reinterpret_cast<device const packed_uchar4*>(rp0 + 2ul);
        const uint   h0 = uint(b0.x) | (uint(b0.y) << 8) | (uint(b0.z) << 16) | (uint(b0.w) << 24);
        const uchar4 q0 = *reinterpret_cast<device const packed_uchar4*>(rp0 + qs);
        const uint   hl0 = (h0 >> xs) & 0xFu, hh0 = (h0 >> (xs + 16u)) & 0xFu;
        const float4 wl0 = float4(q0 & 0x0Fu) + float4((hl0 & 1u) ? 0.0f : -16.0f, (hl0 & 2u) ? 0.0f : -16.0f, (hl0 & 4u) ? 0.0f : -16.0f, (hl0 & 8u) ? 0.0f : -16.0f);
        const float4 wh0 = float4(q0 >> 4)    + float4((hh0 & 1u) ? 0.0f : -16.0f, (hh0 & 2u) ? 0.0f : -16.0f, (hh0 & 4u) ? 0.0f : -16.0f, (hh0 & 8u) ? 0.0f : -16.0f);
        acc0 = fma(d0, dot(wl0, xl) + dot(wh0, xh), acc0);

        device const uchar* rp1 = base1 + boff;
        const float  d1 = float(*reinterpret_cast<device const half*>(rp1));
        const uchar4 b1 = *reinterpret_cast<device const packed_uchar4*>(rp1 + 2ul);
        const uint   h1 = uint(b1.x) | (uint(b1.y) << 8) | (uint(b1.z) << 16) | (uint(b1.w) << 24);
        const uchar4 q1 = *reinterpret_cast<device const packed_uchar4*>(rp1 + qs);
        const uint   hl1 = (h1 >> xs) & 0xFu, hh1 = (h1 >> (xs + 16u)) & 0xFu;
        const float4 wl1 = float4(q1 & 0x0Fu) + float4((hl1 & 1u) ? 0.0f : -16.0f, (hl1 & 2u) ? 0.0f : -16.0f, (hl1 & 4u) ? 0.0f : -16.0f, (hl1 & 8u) ? 0.0f : -16.0f);
        const float4 wh1 = float4(q1 >> 4)    + float4((hh1 & 1u) ? 0.0f : -16.0f, (hh1 & 2u) ? 0.0f : -16.0f, (hh1 & 4u) ? 0.0f : -16.0f, (hh1 & 8u) ? 0.0f : -16.0f);
        acc1 = fma(d1, dot(wl1, xl) + dot(wh1, xh), acc1);
    }
    const float inv = RMS_FUSED ? rsqrt(simd_sum(ss) / float(p.in_dim) + p.rms_eps) : 1.0f;
    const float t0 = simd_sum(acc0) * inv;
    const float t1 = simd_sum(acc1) * inv;
    if (tiisg == 0) {
        store_mv_out(y, w_raw, p, m, row0, t0);
        if (has1) store_mv_out(y, w_raw, p, m, row0 + 1u, t1);
    }
}

kernel void prt_q5_k_mv2(
    device const uchar* w_raw [[buffer(0)]],
    device const float* x     [[buffer(1)]],
    device float* y           [[buffer(2)]],
    constant MvParams& p      [[buffer(3)]],
    uint3 tgid                [[threadgroup_position_in_grid]],
    uint tiisg                [[thread_index_in_simdgroup]]
) {
    const uint row0 = tgid.x * 2u;
    const uint m    = tgid.y;
    if (row0 >= p.out_dim || m >= p.batch_m) return;
    const uint nb = p.in_dim >> 8;
    const ulong rstride = ulong(nb) * 176ul;
    const bool has1 = (row0 + 1u) < p.out_dim;
    device const uchar* base0 = w_raw + p.w_off + ulong(row0) * rstride;
    device const uchar* base1 = has1 ? (base0 + rstride) : base0;
    device const float* xm = x + ulong(m) * ulong(p.in_dim);
    device const float* rw = RMS_FUSED ? reinterpret_cast<device const float*>(w_raw + p.rms_off) : nullptr;

    const uint bl  = tiisg >> 3;
    const uint s   = tiisg & 7u;
    const uint grp = s >> 1;
    const uint hi  = s & 1u;
    const ulong q_off = 48ul + ulong(grp) * 32ul;

    float acc0 = 0.0f, acc1 = 0.0f, ss = 0.0f;
    for (uint b = bl; b < nb; b += 4u) {
        const ulong boff = ulong(b) * 176ul;
        device const uchar* blk0 = base0 + boff;
        device const uchar* blk1 = base1 + boff;
        const float d0  = float(*reinterpret_cast<device const half*>(blk0));
        const float dm0 = float(*reinterpret_cast<device const half*>(blk0 + 2ul));
        const float d1  = float(*reinterpret_cast<device const half*>(blk1));
        const float dm1 = float(*reinterpret_cast<device const half*>(blk1 + 2ul));
        const uchar sc0 = (s < 4u) ? (blk0[4u + s] & 63u) : uchar((blk0[8u + s] & 0x0Fu) | ((blk0[s] >> 6) << 4));
        const uchar mn0 = (s < 4u) ? (blk0[8u + s] & 63u) : uchar((blk0[8u + s] >> 4)    | ((blk0[4u + s] >> 6) << 4));
        const uchar sc1 = (s < 4u) ? (blk1[4u + s] & 63u) : uchar((blk1[8u + s] & 0x0Fu) | ((blk1[s] >> 6) << 4));
        const uchar mn1 = (s < 4u) ? (blk1[8u + s] & 63u) : uchar((blk1[8u + s] >> 4)    | ((blk1[4u + s] >> 6) << 4));
        const uint x_off = (b << 8) + (s << 5);
        device const uchar* qp0 = blk0 + q_off;
        device const uchar* qp1 = blk1 + q_off;
        device const uchar* hp0 = blk0 + 16ul;
        device const uchar* hp1 = blk1 + 16ul;
        float dp0 = 0.0f, dp1 = 0.0f, sx = 0.0f;
        for (uint k = 0; k < 8u; ++k) {
            float4 v = *reinterpret_cast<device const packed_float4*>(xm + x_off + k * 4u);
            if (RMS_FUSED) {
                ss += dot(v, v);
                v *= *reinterpret_cast<device const packed_float4*>(rw + x_off + k * 4u);
            }
            sx += (v.x + v.y) + (v.z + v.w);
            const uchar4 ql0 = *reinterpret_cast<device const packed_uchar4*>(qp0 + k * 4u);
            const uchar4 qh0 = *reinterpret_cast<device const packed_uchar4*>(hp0 + k * 4u);
            const uchar4 q5_0 = (hi ? (ql0 >> 4) : (ql0 & 0x0Fu)) | (((qh0 >> s) & uchar(1u)) << 4);
            dp0 += dot(float4(q5_0), v);
            const uchar4 ql1 = *reinterpret_cast<device const packed_uchar4*>(qp1 + k * 4u);
            const uchar4 qh1 = *reinterpret_cast<device const packed_uchar4*>(hp1 + k * 4u);
            const uchar4 q5_1 = (hi ? (ql1 >> 4) : (ql1 & 0x0Fu)) | (((qh1 >> s) & uchar(1u)) << 4);
            dp1 += dot(float4(q5_1), v);
        }
        acc0 = fma(d0 * float(sc0), dp0, fma(-dm0 * float(mn0), sx, acc0));
        acc1 = fma(d1 * float(sc1), dp1, fma(-dm1 * float(mn1), sx, acc1));
    }
    const float inv = RMS_FUSED ? rsqrt(simd_sum(ss) / float(p.in_dim) + p.rms_eps) : 1.0f;
    const float t0 = simd_sum(acc0) * inv;
    const float t1 = simd_sum(acc1) * inv;
    if (tiisg == 0) {
        store_mv_out(y, w_raw, p, m, row0, t0);
        if (has1) store_mv_out(y, w_raw, p, m, row0 + 1u, t1);
    }
}

inline float dot_row_typed(device const uchar* rp, device const float* x, uint in_dim, uint wt, uint tiisg) {
    float acc = 0.0f;
    if (wt == 2u) {
        const uint nb = in_dim >> 5, bl = tiisg >> 2, sl = tiisg & 3u, xs = sl * 4u;
        const ulong qs = 2ul + ulong(sl) * 4ul;
        for (uint b = bl; b < nb; b += 8u) {
            device const float* xb = x + (b << 5) + xs;
            const float4 xl  = *reinterpret_cast<device const packed_float4*>(xb);
            const float4 xh  = *reinterpret_cast<device const packed_float4*>(xb + 16);
            const float4 xhs = xh * (1.0f / 16.0f);
            const float sx   = -8.0f * ((xl.x + xl.y) + (xl.z + xl.w) + (xh.x + xh.y) + (xh.z + xh.w));
            device const uchar* blk = rp + ulong(b) * 18ul;
            const float d = float(*reinterpret_cast<device const half*>(blk));
            const uchar4 q = *reinterpret_cast<device const packed_uchar4*>(blk + qs);
            acc = fma(d, dot(float4(q & 0x0Fu), xl) + dot(float4(q & 0xF0u), xhs) + sx, acc);
        }
    } else if (wt == 3u) {
        const uint nb = in_dim >> 5, bl = tiisg >> 2, sl = tiisg & 3u, xs = sl * 4u;
        const ulong qs = 4ul + ulong(sl) * 4ul;
        for (uint b = bl; b < nb; b += 8u) {
            device const float* xb = x + (b << 5) + xs;
            const float4 xl  = *reinterpret_cast<device const packed_float4*>(xb);
            const float4 xh  = *reinterpret_cast<device const packed_float4*>(xb + 16);
            const float4 xhs = xh * (1.0f / 16.0f);
            const float sx   = (xl.x + xl.y) + (xl.z + xl.w) + (xh.x + xh.y) + (xh.z + xh.w);
            device const uchar* blk = rp + ulong(b) * 20ul;
            const float d = float(*reinterpret_cast<device const half*>(blk));
            const float m = float(*reinterpret_cast<device const half*>(blk + 2ul));
            const uchar4 q = *reinterpret_cast<device const packed_uchar4*>(blk + qs);
            acc = fma(d, dot(float4(q & 0x0Fu), xl) + dot(float4(q & 0xF0u), xhs), fma(m, sx, acc));
        }
    } else if (wt == 6u) {
        const uint nb = in_dim >> 5, bl = tiisg >> 2, sl = tiisg & 3u, xs = sl * 4u;
        const ulong qs = 6ul + ulong(sl) * 4ul;
        for (uint b = bl; b < nb; b += 8u) {
            device const float* xb = x + (b << 5) + xs;
            const float4 xl = *reinterpret_cast<device const packed_float4*>(xb);
            const float4 xh = *reinterpret_cast<device const packed_float4*>(xb + 16);
            device const uchar* blk = rp + ulong(b) * 22ul;
            const float d = float(*reinterpret_cast<device const half*>(blk));
            const uchar4 hb = *reinterpret_cast<device const packed_uchar4*>(blk + 2ul);
            const uint qh = uint(hb.x) | (uint(hb.y) << 8) | (uint(hb.z) << 16) | (uint(hb.w) << 24);
            const uchar4 q = *reinterpret_cast<device const packed_uchar4*>(blk + qs);
            const uint hl = (qh >> xs) & 0xFu, hh = (qh >> (xs + 16u)) & 0xFu;
            const float4 wl = float4(q & 0x0Fu) + float4((hl & 1u) ? 0.0f : -16.0f, (hl & 2u) ? 0.0f : -16.0f, (hl & 4u) ? 0.0f : -16.0f, (hl & 8u) ? 0.0f : -16.0f);
            const float4 wh = float4(q >> 4)    + float4((hh & 1u) ? 0.0f : -16.0f, (hh & 2u) ? 0.0f : -16.0f, (hh & 4u) ? 0.0f : -16.0f, (hh & 8u) ? 0.0f : -16.0f);
            acc = fma(d, dot(wl, xl) + dot(wh, xh), acc);
        }
    } else if (wt == 8u) {
        const uint nb = in_dim >> 5, bl = tiisg >> 2, sl = (tiisg & 3u) * 8u;
        for (uint b = bl; b < nb; b += 8u) {
            device const uchar* blk = rp + ulong(b) * 34ul;
            const float d = float(*reinterpret_cast<device const half*>(blk));
            device const float* xb = x + (b << 5) + sl;
            acc = fma(d, dot(float4(*reinterpret_cast<device const packed_char4*>(blk + 2ul + sl)), *reinterpret_cast<device const packed_float4*>(xb))
                       + dot(float4(*reinterpret_cast<device const packed_char4*>(blk + 6ul + sl)), *reinterpret_cast<device const packed_float4*>(xb + 4)), acc);
        }
    } else if (wt == 10u) {
        const uint nb = in_dim >> 8, bl = tiisg >> 4, s = tiisg & 15u, hi = s >> 3;
        const uint shift = ((s >> 1) & 3u) * 2u, l0 = (s & 1u) * 16u;
        const ulong q_off = 16ul + ulong(hi * 32u + l0);
        for (uint b = bl; b < nb; b += 2u) {
            device const uchar* blk = rp + ulong(b) * 84ul;
            const float d  = float(*reinterpret_cast<device const half*>(blk + 80ul));
            const float dm = float(*reinterpret_cast<device const half*>(blk + 82ul));
            const uchar sc = blk[s];
            device const float* xb = x + (b << 8) + (s << 4);
            device const uchar* qp = blk + q_off;
            float dp = 0.0f, sx = 0.0f;
            for (uint j = 0; j < 4u; ++j) {
                const float4 v = *reinterpret_cast<device const packed_float4*>(xb + j * 4u);
                sx += (v.x + v.y) + (v.z + v.w);
                const uchar4 q = ((*reinterpret_cast<device const packed_uchar4*>(qp + j * 4u)) >> shift) & uchar(3u);
                dp += dot(float4(q), v);
            }
            acc = fma(d * float(sc & 0x0Fu), dp, fma(-dm * float(sc >> 4), sx, acc));
        }
    } else if (wt == 11u) {
        const uint nb = in_dim >> 8, bl = tiisg >> 4, s = tiisg & 15u, hi = s >> 3;
        const uint shift = ((s >> 1) & 3u) * 2u, l0 = (s & 1u) * 16u;
        const uchar hm_m = uchar(1u << (s >> 1));
        const ulong q_off = 32ul + ulong(hi * 32u + l0), h_off = ulong(l0);
        for (uint b = bl; b < nb; b += 2u) {
            device const uchar* blk = rp + ulong(b) * 110ul;
            const float d  = float(*reinterpret_cast<device const half*>(blk + 108ul));
            const uchar lo = (s < 8u) ? (blk[96u + s] & 0x0Fu) : (blk[96u + s - 8u] >> 4);
            const uchar hb = (blk[104u + (s & 3u)] >> ((s >> 2) * 2u)) & 3u;
            const float sc = float(int(lo | (hb << 4)) - 32);
            device const float* xb = x + (b << 8) + (s << 4);
            device const uchar* qp = blk + q_off;
            device const uchar* hp = blk + h_off;
            float dp = 0.0f;
            for (uint j = 0; j < 4u; ++j) {
                const float4 v = *reinterpret_cast<device const packed_float4*>(xb + j * 4u);
                const uchar4 q = ((*reinterpret_cast<device const packed_uchar4*>(qp + j * 4u)) >> shift) & uchar(3u);
                const uchar4 h = (*reinterpret_cast<device const packed_uchar4*>(hp + j * 4u)) & hm_m;
                dp += dot(float4(int4(q) - select(int4(4), int4(0), h != uchar4(0))), v);
            }
            acc = fma(d * sc, dp, acc);
        }
    } else if (wt == 12u) {
        const uint nb = in_dim >> 8, bl = tiisg >> 3, s = tiisg & 7u, grp = s >> 1, hi = s & 1u;
        const float scl = hi ? (1.0f / 16.0f) : 1.0f;
        const uchar mask = hi ? 0xF0u : 0x0Fu;
        const ulong q_off = 16ul + ulong(grp) * 32ul;
        for (uint b = bl; b < nb; b += 4u) {
            device const uchar* blk = rp + ulong(b) * 144ul;
            const float d = float(*reinterpret_cast<device const half*>(blk));
            const float dm = float(*reinterpret_cast<device const half*>(blk + 2ul));
            uchar sc = (s < 4u) ? (blk[4u + s] & 63u) : uchar((blk[8u + s] & 0x0Fu) | ((blk[s] >> 6) << 4));
            uchar mn = (s < 4u) ? (blk[8u + s] & 63u) : uchar((blk[8u + s] >> 4)    | ((blk[4u + s] >> 6) << 4));
            device const float* xb = x + (b << 8) + (s << 5);
            device const uchar* qp = blk + q_off;
            float dp = 0.0f, sx = 0.0f;
            for (uint j = 0; j < 8u; ++j) {
                const float4 v = *reinterpret_cast<device const packed_float4*>(xb + j * 4u);
                sx += (v.x + v.y) + (v.z + v.w);
                dp += dot(float4((*reinterpret_cast<device const packed_uchar4*>(qp + j * 4u)) & mask), v * scl);
            }
            acc = fma(d * float(sc), dp, fma(-dm * float(mn), sx, acc));
        }
    } else if (wt == 13u) {
        const uint nb = in_dim >> 8, bl = tiisg >> 3, s = tiisg & 7u, grp = s >> 1, hi = s & 1u;
        const ulong q_off = 48ul + ulong(grp) * 32ul;
        for (uint b = bl; b < nb; b += 4u) {
            device const uchar* blk = rp + ulong(b) * 176ul;
            const float d = float(*reinterpret_cast<device const half*>(blk));
            const float dm = float(*reinterpret_cast<device const half*>(blk + 2ul));
            uchar sc = (s < 4u) ? (blk[4u + s] & 63u) : uchar((blk[8u + s] & 0x0Fu) | ((blk[s] >> 6) << 4));
            uchar mn = (s < 4u) ? (blk[8u + s] & 63u) : uchar((blk[8u + s] >> 4)    | ((blk[4u + s] >> 6) << 4));
            device const float* xb = x + (b << 8) + (s << 5);
            device const uchar* qp = blk + q_off;
            device const uchar* hp = blk + 16ul;
            float dp = 0.0f, sx = 0.0f;
            for (uint j = 0; j < 8u; ++j) {
                const float4 v = *reinterpret_cast<device const packed_float4*>(xb + j * 4u);
                sx += (v.x + v.y) + (v.z + v.w);
                const uchar4 ql = *reinterpret_cast<device const packed_uchar4*>(qp + j * 4u);
                const uchar4 qh = *reinterpret_cast<device const packed_uchar4*>(hp + j * 4u);
                const uchar4 q5 = (hi ? (ql >> 4) : (ql & 0x0Fu)) | (((qh >> s) & uchar(1u)) << 4);
                dp += dot(float4(q5), v);
            }
            acc = fma(d * float(sc), dp, fma(-dm * float(mn), sx, acc));
        }
    } else if (wt == 14u) {
        const uint nb = in_dim >> 8, bl = tiisg >> 4, s = tiisg & 15u, hi = s >> 3, qd = (s >> 1) & 3u, l0 = (s & 1u) * 16u;
        const ulong qlo = ulong(hi * 64u + ((qd & 1u) ? 32u : 0u) + l0);
        const ulong qho = 128ul + ulong(hi * 32u + l0);
        const uchar nsh = uchar((qd >= 2u) ? 4u : 0u), qsh = uchar(qd * 2u);
        for (uint b = bl; b < nb; b += 2u) {
            device const uchar* blk = rp + ulong(b) * 210ul;
            const float d  = float(*reinterpret_cast<device const half*>(blk + 208ul));
            const float sc = float(as_type<char>(blk[192u + s]));
            device const float* xb = x + (b << 8) + hi * 128u + qd * 32u + l0;
            float dp = 0.0f, sx = 0.0f;
            for (uint j = 0; j < 4u; ++j) {
                const float4 v = *reinterpret_cast<device const packed_float4*>(xb + j * 4u);
                sx += (v.x + v.y) + (v.z + v.w);
                const uchar4 ql = *reinterpret_cast<device const packed_uchar4*>(blk + qlo + j * 4u);
                const uchar4 qh = *reinterpret_cast<device const packed_uchar4*>(blk + qho + j * 4u);
                dp += dot(float4(((ql >> nsh) & uchar(0x0Fu)) | (((qh >> qsh) & uchar(3u)) << 4)), v);
            }
            acc = fma(d * sc, fma(-32.0f, sx, dp), acc);
        }
    } else if (wt == 1u) {
        device const half* wr = reinterpret_cast<device const half*>(rp);
        for (uint i = tiisg; i < in_dim; i += 32u) acc = fma(float(wr[i]), x[i], acc);
    } else if (wt == 30u) {
        device const ushort* wr = reinterpret_cast<device const ushort*>(rp);
        for (uint i = tiisg; i < in_dim; i += 32u) acc = fma(as_type<float>(uint(wr[i]) << 16), x[i], acc);
    } else {
        device const float* wr = reinterpret_cast<device const float*>(rp);
        for (uint i = tiisg; i < in_dim; i += 32u) acc = fma(wr[i], x[i], acc);
    }
    return simd_sum(acc);
}

// ============================================================================
// 1B. FUSED LM-HEAD + PARALLEL ARGMAX (ZERO 1MB LOGIT DRAM WRITE OR READ!)
//     Up to 2048 TGs x 256 threads (8 sg/TG) = 16,384 simdgroups -> 536 GB/s (98% DRAM roof)!
//     Fuses output_norm (inv_rms > 0 cancels out of argmax!) -> 0 norm dispatch/barrier!
// ============================================================================

kernel void prt_lmhead_argmax_s1(
    device const uchar* w_raw   [[buffer(0)]],
    device const float* x       [[buffer(1)]],
    device ArgmaxPair* partials [[buffer(2)]],
    constant LmArgmaxParams& p  [[buffer(3)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint tiisg                  [[thread_index_in_simdgroup]],
    uint sgitg                  [[simdgroup_index_in_threadgroup]]
) {
    const uint sg_global = tgid * 8u + sgitg;
    device const float* rw = RMS_FUSED ? reinterpret_cast<device const float*>(w_raw + p.rms_off) : nullptr;
    float best_v = -3.402823466e+38f;
    uint  best_i = 0u;

    if (W_TYPE == 2u) {
        const uint nb = p.in_dim >> 5;
        const ulong rstride = ulong(nb) * 18ul;
        const uint bl = tiisg >> 2, sl = tiisg & 3u, xs = sl * 4u;
        const ulong qs = 2ul + ulong(sl) * 4ul;
        for (uint row0 = sg_global * 2u; row0 < p.vocab_size; row0 += p.row_stride) {
            const bool has1 = (row0 + 1u) < p.vocab_size;
            device const uchar* base0 = w_raw + p.w_off + ulong(row0) * rstride;
            device const uchar* base1 = has1 ? (base0 + rstride) : base0;
            float acc0 = 0.0f, acc1 = 0.0f;
            for (uint b = bl; b < nb; b += 8u) {
                const uint off_l = (b << 5) + xs;
                float4 xl = *reinterpret_cast<device const packed_float4*>(x + off_l);
                float4 xh = *reinterpret_cast<device const packed_float4*>(x + off_l + 16u);
                if (RMS_FUSED) {
                    xl *= *reinterpret_cast<device const packed_float4*>(rw + off_l);
                    xh *= *reinterpret_cast<device const packed_float4*>(rw + off_l + 16u);
                }
                const float4 xhs = xh * (1.0f / 16.0f);
                const float  sx  = -8.0f * ((xl.x + xl.y) + (xl.z + xl.w) + (xh.x + xh.y) + (xh.z + xh.w));
                const ulong boff = ulong(b) * 18ul;
                device const uchar* rp0 = base0 + boff;
                const float  d0 = float(*reinterpret_cast<device const half*>(rp0));
                const uchar4 q0 = *reinterpret_cast<device const packed_uchar4*>(rp0 + qs);
                acc0 = fma(d0, dot(float4(q0 & 0x0Fu), xl) + dot(float4(q0 & 0xF0u), xhs) + sx, acc0);
                device const uchar* rp1 = base1 + boff;
                const float  d1 = float(*reinterpret_cast<device const half*>(rp1));
                const uchar4 q1 = *reinterpret_cast<device const packed_uchar4*>(rp1 + qs);
                acc1 = fma(d1, dot(float4(q1 & 0x0Fu), xl) + dot(float4(q1 & 0xF0u), xhs) + sx, acc1);
            }
            const float v0 = simd_sum(acc0) * p.scale;
            if (v0 > best_v || (v0 == best_v && row0 < best_i)) { best_v = v0; best_i = row0; }
            const float v1 = simd_sum(acc1) * p.scale;
            if (has1 && (v1 > best_v || (v1 == best_v && (row0 + 1u) < best_i))) { best_v = v1; best_i = row0 + 1u; }
        }
    } else if (W_TYPE == 8u) {
        const uint nb = p.in_dim >> 5;
        const ulong rstride = ulong(nb) * 34ul;
        const uint bl = tiisg >> 2, sl = (tiisg & 3u) * 8u;
        for (uint row0 = sg_global * 2u; row0 < p.vocab_size; row0 += p.row_stride) {
            const bool has1 = (row0 + 1u) < p.vocab_size;
            device const uchar* base0 = w_raw + p.w_off + ulong(row0) * rstride;
            device const uchar* base1 = has1 ? (base0 + rstride) : base0;
            float acc0 = 0.0f, acc1 = 0.0f;
            for (uint b = bl; b < nb; b += 8u) {
                const uint off_l = (b << 5) + sl;
                float4 x0 = *reinterpret_cast<device const packed_float4*>(x + off_l);
                float4 x1 = *reinterpret_cast<device const packed_float4*>(x + off_l + 4u);
                if (RMS_FUSED) {
                    x0 *= *reinterpret_cast<device const packed_float4*>(rw + off_l);
                    x1 *= *reinterpret_cast<device const packed_float4*>(rw + off_l + 4u);
                }
                const ulong boff = ulong(b) * 34ul;
                device const uchar* rp0 = base0 + boff;
                const float d0 = float(*reinterpret_cast<device const half*>(rp0));
                acc0 = fma(d0, dot(float4(*reinterpret_cast<device const packed_char4*>(rp0 + 2ul + sl)), x0)
                             + dot(float4(*reinterpret_cast<device const packed_char4*>(rp0 + 6ul + sl)), x1), acc0);
                device const uchar* rp1 = base1 + boff;
                const float d1 = float(*reinterpret_cast<device const half*>(rp1));
                acc1 = fma(d1, dot(float4(*reinterpret_cast<device const packed_char4*>(rp1 + 2ul + sl)), x0)
                             + dot(float4(*reinterpret_cast<device const packed_char4*>(rp1 + 6ul + sl)), x1), acc1);
            }
            const float v0 = simd_sum(acc0) * p.scale;
            if (v0 > best_v || (v0 == best_v && row0 < best_i)) { best_v = v0; best_i = row0; }
            const float v1 = simd_sum(acc1) * p.scale;
            if (has1 && (v1 > best_v || (v1 == best_v && (row0 + 1u) < best_i))) { best_v = v1; best_i = row0 + 1u; }
        }
    } else if (W_TYPE == 12u) {
        const uint nb = p.in_dim >> 8;
        const ulong rstride = ulong(nb) * 144ul;
        const uint bl = tiisg >> 3, s = tiisg & 7u, grp = s >> 1, hi = s & 1u;
        const ulong q_off = 16ul + ulong(grp) * 32ul;
        const float scl = hi ? (1.0f / 16.0f) : 1.0f;
        const uchar mask = hi ? 0xF0u : 0x0Fu;
        for (uint row0 = sg_global * 2u; row0 < p.vocab_size; row0 += p.row_stride) {
            const bool has1 = (row0 + 1u) < p.vocab_size;
            device const uchar* base0 = w_raw + p.w_off + ulong(row0) * rstride;
            device const uchar* base1 = has1 ? (base0 + rstride) : base0;
            float acc0 = 0.0f, acc1 = 0.0f;
            for (uint b = bl; b < nb; b += 4u) {
                const ulong boff = ulong(b) * 144ul;
                device const uchar* blk0 = base0 + boff;
                device const uchar* blk1 = base1 + boff;
                const float d0  = float(*reinterpret_cast<device const half*>(blk0));
                const float dm0 = float(*reinterpret_cast<device const half*>(blk0 + 2ul));
                const float d1  = float(*reinterpret_cast<device const half*>(blk1));
                const float dm1 = float(*reinterpret_cast<device const half*>(blk1 + 2ul));
                const uchar sc0 = (s < 4u) ? (blk0[4u + s] & 63u) : uchar((blk0[8u + s] & 0x0Fu) | ((blk0[s] >> 6) << 4));
                const uchar mn0 = (s < 4u) ? (blk0[8u + s] & 63u) : uchar((blk0[8u + s] >> 4)    | ((blk0[4u + s] >> 6) << 4));
                const uchar sc1 = (s < 4u) ? (blk1[4u + s] & 63u) : uchar((blk1[8u + s] & 0x0Fu) | ((blk1[s] >> 6) << 4));
                const uchar mn1 = (s < 4u) ? (blk1[8u + s] & 63u) : uchar((blk1[8u + s] >> 4)    | ((blk1[4u + s] >> 6) << 4));
                const uint x_off = (b << 8) + (s << 5);
                device const uchar* qp0 = blk0 + q_off;
                device const uchar* qp1 = blk1 + q_off;
                float dp0 = 0.0f, dp1 = 0.0f, sx = 0.0f;
                for (uint k = 0; k < 8u; ++k) {
                    float4 vv = *reinterpret_cast<device const packed_float4*>(x + x_off + k * 4u);
                    if (RMS_FUSED) vv *= *reinterpret_cast<device const packed_float4*>(rw + x_off + k * 4u);
                    sx += (vv.x + vv.y) + (vv.z + vv.w);
                    dp0 += dot(float4((*reinterpret_cast<device const packed_uchar4*>(qp0 + k * 4u)) & mask), vv);
                    dp1 += dot(float4((*reinterpret_cast<device const packed_uchar4*>(qp1 + k * 4u)) & mask), vv);
                }
                acc0 = fma(d0 * float(sc0) * scl, dp0, fma(-dm0 * float(mn0), sx, acc0));
                acc1 = fma(d1 * float(sc1) * scl, dp1, fma(-dm1 * float(mn1), sx, acc1));
            }
            const float v0 = simd_sum(acc0) * p.scale;
            if (v0 > best_v || (v0 == best_v && row0 < best_i)) { best_v = v0; best_i = row0; }
            const float v1 = simd_sum(acc1) * p.scale;
            if (has1 && (v1 > best_v || (v1 == best_v && (row0 + 1u) < best_i))) { best_v = v1; best_i = row0 + 1u; }
        }
    } else if (W_TYPE == 14u) {
        const uint nb = p.in_dim >> 8;
        const ulong rstride = ulong(nb) * 210ul;
        const uint bl = tiisg >> 4, s = tiisg & 15u, hi = s >> 3, qd = (s >> 1) & 3u, l0 = (s & 1u) * 16u;
        const uint x_sub = hi * 128u + qd * 32u + l0;
        const ulong qlo = ulong(hi * 64u + ((qd & 1u) ? 32u : 0u) + l0);
        const ulong qho = 128ul + ulong(hi * 32u + l0);
        const uchar nsh = uchar((qd >= 2u) ? 4u : 0u), qsh = uchar(qd * 2u);
        for (uint row0 = sg_global * 2u; row0 < p.vocab_size; row0 += p.row_stride) {
            const bool has1 = (row0 + 1u) < p.vocab_size;
            device const uchar* base0 = w_raw + p.w_off + ulong(row0) * rstride;
            device const uchar* base1 = has1 ? (base0 + rstride) : base0;
            float acc0 = 0.0f, acc1 = 0.0f;
            for (uint b = bl; b < nb; b += 2u) {
                const ulong boff = ulong(b) * 210ul;
                device const uchar* blk0 = base0 + boff;
                device const uchar* blk1 = base1 + boff;
                const float dsc0 = float(*reinterpret_cast<device const half*>(blk0 + 208ul)) * float(as_type<char>(blk0[192u + s]));
                const float dsc1 = float(*reinterpret_cast<device const half*>(blk1 + 208ul)) * float(as_type<char>(blk1[192u + s]));
                const uint x_off = (b << 8) + x_sub;
                float dp0 = 0.0f, dp1 = 0.0f, sx = 0.0f;
                for (uint k = 0; k < 4u; ++k) {
                    float4 vv = *reinterpret_cast<device const packed_float4*>(x + x_off + k * 4u);
                    if (RMS_FUSED) vv *= *reinterpret_cast<device const packed_float4*>(rw + x_off + k * 4u);
                    sx += (vv.x + vv.y) + (vv.z + vv.w);
                    const uchar4 ql0 = *reinterpret_cast<device const packed_uchar4*>(blk0 + qlo + k * 4u);
                    const uchar4 qh0 = *reinterpret_cast<device const packed_uchar4*>(blk0 + qho + k * 4u);
                    dp0 += dot(float4(((ql0 >> nsh) & uchar(0x0Fu)) | (((qh0 >> qsh) & uchar(3u)) << 4)), vv);
                    const uchar4 ql1 = *reinterpret_cast<device const packed_uchar4*>(blk1 + qlo + k * 4u);
                    const uchar4 qh1 = *reinterpret_cast<device const packed_uchar4*>(blk1 + qho + k * 4u);
                    dp1 += dot(float4(((ql1 >> nsh) & uchar(0x0Fu)) | (((qh1 >> qsh) & uchar(3u)) << 4)), vv);
                }
                acc0 = fma(dsc0, fma(-32.0f, sx, dp0), acc0);
                acc1 = fma(dsc1, fma(-32.0f, sx, dp1), acc1);
            }
            const float v0 = simd_sum(acc0) * p.scale;
            if (v0 > best_v || (v0 == best_v && row0 < best_i)) { best_v = v0; best_i = row0; }
            const float v1 = simd_sum(acc1) * p.scale;
            if (has1 && (v1 > best_v || (v1 == best_v && (row0 + 1u) < best_i))) { best_v = v1; best_i = row0 + 1u; }
        }
    } else {
        device const float* wb = reinterpret_cast<device const float*>(w_raw + p.w_off);
        const uint s_f32 = p.row_stride >> 1;
        for (uint row = sg_global; row < p.vocab_size; row += s_f32) {
            device const float* wr = wb + ulong(row) * ulong(p.in_dim);
            float acc = 0.0f;
            for (uint i = tiisg; i < p.in_dim; i += 32u) {
                float xv = x[i];
                if (RMS_FUSED) xv *= rw[i];
                acc = fma(wr[i], xv, acc);
            }
            const float v = simd_sum(acc) * p.scale;
            if (v > best_v || (v == best_v && row < best_i)) { best_v = v; best_i = row; }
        }
    }

    threadgroup float sm_v[8];
    threadgroup uint  sm_i[8];
    if (tiisg == 0) { sm_v[sgitg] = best_v; sm_i[sgitg] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0 && tiisg == 0) {
        float mv = sm_v[0]; uint mi = sm_i[0];
        for (uint k = 1u; k < 8u; ++k) {
            if (sm_v[k] > mv || (sm_v[k] == mv && sm_i[k] < mi)) { mv = sm_v[k]; mi = sm_i[k]; }
        }
        partials[tgid] = { mv, mi };
    }
}

kernel void prt_argmax_s2_256(
    device const ArgmaxPair* partials [[buffer(0)]],
    device uint* out_token            [[buffer(1)]],
    constant uint& num_partials       [[buffer(2)]],
    uint3 tgid                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint tiisg                        [[thread_index_in_simdgroup]],
    uint sgitg                        [[simdgroup_index_in_threadgroup]]
) {
    const uint m = tgid.y;
    device const ArgmaxPair* pm = partials + ulong(m) * ulong(num_partials);
    float v = -3.402823466e+38f;
    uint  i = 0xFFFFFFFFu;
    for (uint k = tid; k < num_partials; k += 256u) {
        const ArgmaxPair ap = pm[k];
        if (ap.val > v || (ap.val == v && ap.idx < i)) { v = ap.val; i = ap.idx; }
    }
    const float sg_max = simd_max(v);
    const uint  sg_idx = simd_min((v == sg_max) ? i : 0xFFFFFFFFu);
    threadgroup float sm_v[8];
    threadgroup uint  sm_i[8];
    if (tiisg == 0) { sm_v[sgitg] = sg_max; sm_i[sgitg] = sg_idx; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0 && tiisg == 0) {
        float mv = sm_v[0]; uint mi = sm_i[0];
        for (uint k = 1u; k < 8u; ++k) {
            if (sm_v[k] > mv || (sm_v[k] == mv && sm_i[k] < mi)) { mv = sm_v[k]; mi = sm_i[k]; }
        }
        out_token[m] = mi;
    }
}

// Multi-token (batch_m = 2..4) single-weight-sweep LM-Head Argmax for lossless MTP verify!
// Reads output.weight ONCE across all M tokens -> saves 2-3x DRAM bandwidth on 248K vocab!
kernel void prt_lmhead_argmax_m_s1(
    device const uchar* w_raw   [[buffer(0)]],
    device const float* x       [[buffer(1)]],
    device ArgmaxPair* partials [[buffer(2)]],
    constant LmArgmaxParams& p  [[buffer(3)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint tiisg                  [[thread_index_in_simdgroup]],
    uint sgitg                  [[simdgroup_index_in_threadgroup]]
) {
    const uint sg_global = tgid * 8u + sgitg;
    const uint num_tgs   = p.row_stride >> 3;
    const uint M         = min(p.batch_m, 4u);
    device const float* rw = RMS_FUSED ? reinterpret_cast<device const float*>(w_raw + p.rms_off) : nullptr;
    device const float* x0 = x;
    device const float* x1 = (M > 1u) ? (x + ulong(p.in_dim))       : x0;
    device const float* x2 = (M > 2u) ? (x + 2ul * ulong(p.in_dim)) : x0;
    device const float* x3 = (M > 3u) ? (x + 3ul * ulong(p.in_dim)) : x0;

    float best_v[4] = { -3.402823466e+38f, -3.402823466e+38f, -3.402823466e+38f, -3.402823466e+38f };
    uint  best_i[4] = { 0u, 0u, 0u, 0u };

    if (W_TYPE == 14u) {
        const uint nb = p.in_dim >> 8;
        const ulong rstride = ulong(nb) * 210ul;
        const uint bl = tiisg >> 4, s = tiisg & 15u, hi = s >> 3, qd = (s >> 1) & 3u, l0 = (s & 1u) * 16u;
        const uint x_sub = hi * 128u + qd * 32u + l0;
        const ulong qlo = ulong(hi * 64u + ((qd & 1u) ? 32u : 0u) + l0);
        const ulong qho = 128ul + ulong(hi * 32u + l0);
        const uchar nsh = uchar((qd >= 2u) ? 4u : 0u), qsh = uchar(qd * 2u);
        for (uint row = sg_global; row < p.vocab_size; row += p.row_stride) {
            device const uchar* base = w_raw + p.w_off + ulong(row) * rstride;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (uint b = bl; b < nb; b += 2u) {
                device const uchar* blk = base + ulong(b) * 210ul;
                const float dsc = float(*reinterpret_cast<device const half*>(blk + 208ul)) * float(as_type<char>(blk[192u + s]));
                const uint xo = (b << 8) + x_sub;
                float dp0 = 0.0f, dp1 = 0.0f, dp2 = 0.0f, dp3 = 0.0f;
                for (uint k = 0; k < 4u; ++k) {
                    const uchar4 ql = *reinterpret_cast<device const packed_uchar4*>(blk + qlo + k * 4u);
                    const uchar4 qh = *reinterpret_cast<device const packed_uchar4*>(blk + qho + k * 4u);
                    const float4 q6 = float4(((ql >> nsh) & uchar(0x0Fu)) | (((qh >> qsh) & uchar(3u)) << 4)) - 32.0f;
                    const float4 rm = RMS_FUSED ? (*reinterpret_cast<device const packed_float4*>(rw + xo + k * 4u)) : float4(1.0f);
                    dp0 += dot(q6, (*reinterpret_cast<device const packed_float4*>(x0 + xo + k * 4u)) * rm);
                    if (M > 1u) dp1 += dot(q6, (*reinterpret_cast<device const packed_float4*>(x1 + xo + k * 4u)) * rm);
                    if (M > 2u) dp2 += dot(q6, (*reinterpret_cast<device const packed_float4*>(x2 + xo + k * 4u)) * rm);
                    if (M > 3u) dp3 += dot(q6, (*reinterpret_cast<device const packed_float4*>(x3 + xo + k * 4u)) * rm);
                }
                a0 = fma(dsc, dp0, a0);
                if (M > 1u) a1 = fma(dsc, dp1, a1);
                if (M > 2u) a2 = fma(dsc, dp2, a2);
                if (M > 3u) a3 = fma(dsc, dp3, a3);
            }
            const float v0 = simd_sum(a0) * p.scale;
            if (v0 > best_v[0] || (v0 == best_v[0] && row < best_i[0])) { best_v[0] = v0; best_i[0] = row; }
            if (M > 1u) { const float v1 = simd_sum(a1) * p.scale; if (v1 > best_v[1] || (v1 == best_v[1] && row < best_i[1])) { best_v[1] = v1; best_i[1] = row; } }
            if (M > 2u) { const float v2 = simd_sum(a2) * p.scale; if (v2 > best_v[2] || (v2 == best_v[2] && row < best_i[2])) { best_v[2] = v2; best_i[2] = row; } }
            if (M > 3u) { const float v3 = simd_sum(a3) * p.scale; if (v3 > best_v[3] || (v3 == best_v[3] && row < best_i[3])) { best_v[3] = v3; best_i[3] = row; } }
        }
    } else if (W_TYPE == 2u) {
        const uint nb = p.in_dim >> 5;
        const ulong rstride = ulong(nb) * 18ul;
        const uint bl = tiisg >> 2, sl = tiisg & 3u, xs = sl * 4u;
        const ulong qs = 2ul + ulong(sl) * 4ul;
        for (uint row = sg_global; row < p.vocab_size; row += p.row_stride) {
            device const uchar* base = w_raw + p.w_off + ulong(row) * rstride;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (uint b = bl; b < nb; b += 8u) {
                device const uchar* rp = base + ulong(b) * 18ul;
                const float  d = float(*reinterpret_cast<device const half*>(rp));
                const uchar4 q = *reinterpret_cast<device const packed_uchar4*>(rp + qs);
                const float4 ql = float4(q & 0x0Fu) - 8.0f;
                const float4 qh = float4(q >> 4)    - 8.0f;
                const uint ol = (b << 5) + xs;
                const float4 rl = RMS_FUSED ? (*reinterpret_cast<device const packed_float4*>(rw + ol))       : float4(1.0f);
                const float4 rh = RMS_FUSED ? (*reinterpret_cast<device const packed_float4*>(rw + ol + 16u)) : float4(1.0f);
                a0 = fma(d, dot(ql, (*reinterpret_cast<device const packed_float4*>(x0 + ol)) * rl) + dot(qh, (*reinterpret_cast<device const packed_float4*>(x0 + ol + 16u)) * rh), a0);
                if (M > 1u) a1 = fma(d, dot(ql, (*reinterpret_cast<device const packed_float4*>(x1 + ol)) * rl) + dot(qh, (*reinterpret_cast<device const packed_float4*>(x1 + ol + 16u)) * rh), a1);
                if (M > 2u) a2 = fma(d, dot(ql, (*reinterpret_cast<device const packed_float4*>(x2 + ol)) * rl) + dot(qh, (*reinterpret_cast<device const packed_float4*>(x2 + ol + 16u)) * rh), a2);
                if (M > 3u) a3 = fma(d, dot(ql, (*reinterpret_cast<device const packed_float4*>(x3 + ol)) * rl) + dot(qh, (*reinterpret_cast<device const packed_float4*>(x3 + ol + 16u)) * rh), a3);
            }
            const float v0 = simd_sum(a0) * p.scale;
            if (v0 > best_v[0] || (v0 == best_v[0] && row < best_i[0])) { best_v[0] = v0; best_i[0] = row; }
            if (M > 1u) { const float v1 = simd_sum(a1) * p.scale; if (v1 > best_v[1] || (v1 == best_v[1] && row < best_i[1])) { best_v[1] = v1; best_i[1] = row; } }
            if (M > 2u) { const float v2 = simd_sum(a2) * p.scale; if (v2 > best_v[2] || (v2 == best_v[2] && row < best_i[2])) { best_v[2] = v2; best_i[2] = row; } }
            if (M > 3u) { const float v3 = simd_sum(a3) * p.scale; if (v3 > best_v[3] || (v3 == best_v[3] && row < best_i[3])) { best_v[3] = v3; best_i[3] = row; } }
        }
    } else {
        const ulong rstride = type_rstride_wt(p.in_dim, W_TYPE);
        for (uint row = sg_global; row < p.vocab_size; row += p.row_stride) {
            device const uchar* rp = w_raw + p.w_off + ulong(row) * rstride;
            for (uint m = 0; m < M; ++m) {
                const float vm = dot_row_typed(rp, x + ulong(m) * ulong(p.in_dim), p.in_dim, W_TYPE, tiisg) * p.scale;
                if (vm > best_v[m] || (vm == best_v[m] && row < best_i[m])) { best_v[m] = vm; best_i[m] = row; }
            }
        }
    }

    threadgroup float sm_v[8];
    threadgroup uint  sm_i[8];
    for (uint m = 0; m < M; ++m) {
        if (tiisg == 0) { sm_v[sgitg] = best_v[m]; sm_i[sgitg] = best_i[m]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg == 0 && tiisg == 0) {
            float mv = sm_v[0]; uint mi = sm_i[0];
            for (uint k = 1u; k < 8u; ++k) {
                if (sm_v[k] > mv || (sm_v[k] == mv && sm_i[k] < mi)) { mv = sm_v[k]; mi = sm_i[k]; }
            }
            partials[ulong(m) * ulong(num_tgs) + ulong(tgid)] = { mv, mi };
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Sparse FSM LM-Head on GPU (supports all 10 GGUF types!)
kernel void prt_sparse_mv_rows(
    device const uchar* w_raw  [[buffer(0)]],
    device const float* x      [[buffer(1)]],
    device const uint* row_ids [[buffer(2)]],
    device float* y_sparse     [[buffer(3)]],
    constant SparseMvParams& p [[buffer(4)]],
    uint3 tgid                 [[threadgroup_position_in_grid]],
    uint tiisg                 [[thread_index_in_simdgroup]]
) {
    const uint k = tgid.x;
    if (k >= p.num_rows) return;
    const uint row = row_ids[k];
    const ulong rs = type_rstride_wt(p.in_dim, W_TYPE);
    const float tot = dot_row_typed(w_raw + p.w_off + ulong(row) * rs, x, p.in_dim, W_TYPE, tiisg);
    if (tiisg == 0) y_sparse[row] = tot * p.scale;
}

// ============================================================================
// 2. ZERO-SPILL COALESCED MATRIX-CORE GEMMs (4 accumulators -> 0 stack spill!)
//    (A) prt_gemm_sg8x32:  BM=8, BN=32, BK=32, 1 simdgroup (32 thr) for M=8..32
//    (B) prt_gemm_sg32x32: BM=32, BN=32, BK=64, 4 simdgroups (128 thr) for M>32 & ViT
// ============================================================================

inline void dequant_row32_4lanes(
    device const uchar* w_row,
    uint k0,
    uint in_dim,
    uint sl, // 0..3 (each lane writes 8 elems of a 32-elem chunk!)
    threadgroup half* dst32
) {
    if (W_TYPE == 2u) {
        device const uchar* blk = w_row + ulong(k0 >> 5) * 18ul;
        const half d   = *reinterpret_cast<device const half*>(blk);
        const half m8d = d * half(-8.0h);
        const uchar4 q = *reinterpret_cast<device const packed_uchar4*>(blk + 2u + sl * 4u);
        *reinterpret_cast<threadgroup half4*>(dst32 + sl * 4u)       = fma(half4(q & 0x0Fu), d, m8d);
        *reinterpret_cast<threadgroup half4*>(dst32 + 16u + sl * 4u) = fma(half4(q >> 4),    d, m8d);
    } else if (W_TYPE == 3u) {
        device const uchar* blk = w_row + ulong(k0 >> 5) * 20ul;
        const half d   = *reinterpret_cast<device const half*>(blk);
        const half m   = *reinterpret_cast<device const half*>(blk + 2u);
        const uchar4 q = *reinterpret_cast<device const packed_uchar4*>(blk + 4u + sl * 4u);
        *reinterpret_cast<threadgroup half4*>(dst32 + sl * 4u)       = fma(half4(q & 0x0Fu), d, m);
        *reinterpret_cast<threadgroup half4*>(dst32 + 16u + sl * 4u) = fma(half4(q >> 4),    d, m);
    } else if (W_TYPE == 6u) {
        device const uchar* blk = w_row + ulong(k0 >> 5) * 22ul;
        const half d = *reinterpret_cast<device const half*>(blk);
        const uchar4 hb = *reinterpret_cast<device const packed_uchar4*>(blk + 2u);
        const uint qh = uint(hb.x) | (uint(hb.y) << 8) | (uint(hb.z) << 16) | (uint(hb.w) << 24);
        const uint xs = sl * 4u;
        const uchar4 q = *reinterpret_cast<device const packed_uchar4*>(blk + 6u + xs);
        const uint hl = (qh >> xs) & 0xFu, hh = (qh >> (xs + 16u)) & 0xFu;
        const half4 olo = half4((hl & 1u) ? 0.0h : -16.0h, (hl & 2u) ? 0.0h : -16.0h, (hl & 4u) ? 0.0h : -16.0h, (hl & 8u) ? 0.0h : -16.0h);
        const half4 ohi = half4((hh & 1u) ? 0.0h : -16.0h, (hh & 2u) ? 0.0h : -16.0h, (hh & 4u) ? 0.0h : -16.0h, (hh & 8u) ? 0.0h : -16.0h);
        *reinterpret_cast<threadgroup half4*>(dst32 + xs)       = (half4(q & 0x0Fu) + olo) * d;
        *reinterpret_cast<threadgroup half4*>(dst32 + 16u + xs) = (half4(q >> 4)    + ohi) * d;
    } else if (W_TYPE == 8u) {
        device const uchar* blk = w_row + ulong(k0 >> 5) * 34ul;
        const half d = *reinterpret_cast<device const half*>(blk);
        const uint c0 = sl * 8u;
        const char4 q0 = *reinterpret_cast<device const packed_char4*>(blk + 2u + c0);
        const char4 q1 = *reinterpret_cast<device const packed_char4*>(blk + 6u + c0);
        *reinterpret_cast<threadgroup half4*>(dst32 + c0)      = half4(q0) * d;
        *reinterpret_cast<threadgroup half4*>(dst32 + c0 + 4u) = half4(q1) * d;
    } else if (W_TYPE == 10u) {
        device const uchar* blk = w_row + ulong(k0 >> 8) * 84ul;
        const uint sub   = (k0 >> 5) & 7u;
        const uint hi    = sub >> 2;
        const uint shift = (sub & 3u) * 2u;
        const uint s     = sub * 2u + (sl >> 1);
        const uint c0    = sl * 8u;
        const float d    = float(*reinterpret_cast<device const half*>(blk + 80ul));
        const float dm   = float(*reinterpret_cast<device const half*>(blk + 82ul));
        const uchar sc   = blk[s];
        const half ds    = half(d * float(sc & 0x0Fu));
        const half ms    = half(-dm * float(sc >> 4));
        device const uchar* qp = blk + 16ul + ulong(hi * 32u + c0);
        const uchar4 q0 = ((*reinterpret_cast<device const packed_uchar4*>(qp))      >> shift) & uchar(3u);
        const uchar4 q1 = ((*reinterpret_cast<device const packed_uchar4*>(qp + 4u)) >> shift) & uchar(3u);
        *reinterpret_cast<threadgroup half4*>(dst32 + c0)      = fma(half4(q0), ds, ms);
        *reinterpret_cast<threadgroup half4*>(dst32 + c0 + 4u) = fma(half4(q1), ds, ms);
    } else if (W_TYPE == 11u) {
        device const uchar* blk = w_row + ulong(k0 >> 8) * 110ul;
        const uint sub   = (k0 >> 5) & 7u;
        const uint hi    = sub >> 2;
        const uint shift = (sub & 3u) * 2u;
        const uint s     = sub * 2u + (sl >> 1);
        const uint c0    = sl * 8u;
        const uchar hm_m = uchar(1u << sub);
        const float d    = float(*reinterpret_cast<device const half*>(blk + 108ul));
        const uchar lo   = (s < 8u) ? (blk[96u + s] & 0x0Fu) : (blk[96u + s - 8u] >> 4);
        const uchar hb   = (blk[104u + (s & 3u)] >> ((s >> 2) * 2u)) & 3u;
        const half dsc   = half(d * float(int(lo | (hb << 4)) - 32));
        device const uchar* qp = blk + 32ul + ulong(hi * 32u + c0);
        device const uchar* hp = blk + ulong(c0);
        const uchar4 q0 = ((*reinterpret_cast<device const packed_uchar4*>(qp))      >> shift) & uchar(3u);
        const uchar4 h0 = (*reinterpret_cast<device const packed_uchar4*>(hp))       & hm_m;
        const uchar4 q1 = ((*reinterpret_cast<device const packed_uchar4*>(qp + 4u)) >> shift) & uchar(3u);
        const uchar4 h1 = (*reinterpret_cast<device const packed_uchar4*>(hp + 4u))  & hm_m;
        *reinterpret_cast<threadgroup half4*>(dst32 + c0)      = half4(int4(q0) - select(int4(4), int4(0), h0 != uchar4(0))) * dsc;
        *reinterpret_cast<threadgroup half4*>(dst32 + c0 + 4u) = half4(int4(q1) - select(int4(4), int4(0), h1 != uchar4(0))) * dsc;
    } else if (W_TYPE == 12u) {
        device const uchar* blk = w_row + ulong(k0 >> 8) * 144ul;
        const uint s   = (k0 >> 5) & 7u;
        const uint grp = s >> 1;
        const uint hi  = s & 1u;
        const float d  = float(*reinterpret_cast<device const half*>(blk));
        const float dm = float(*reinterpret_cast<device const half*>(blk + 2ul));
        uchar scv = (s < 4u) ? (blk[4u + s] & 63u) : uchar((blk[8u + s] & 0x0Fu) | ((blk[s] >> 6) << 4));
        uchar mnv = (s < 4u) ? (blk[8u + s] & 63u) : uchar((blk[8u + s] >> 4)    | ((blk[4u + s] >> 6) << 4));
        const half ds = half(d * float(scv));
        const half ms = half(-dm * float(mnv));
        const uint c0 = sl * 8u;
        device const uchar* qp = blk + 16ul + ulong(grp) * 32ul + c0;
        const uchar4 q0 = *reinterpret_cast<device const packed_uchar4*>(qp);
        const uchar4 q1 = *reinterpret_cast<device const packed_uchar4*>(qp + 4u);
        *reinterpret_cast<threadgroup half4*>(dst32 + c0)      = fma(hi ? half4(q0 >> 4) : half4(q0 & 0x0Fu), ds, ms);
        *reinterpret_cast<threadgroup half4*>(dst32 + c0 + 4u) = fma(hi ? half4(q1 >> 4) : half4(q1 & 0x0Fu), ds, ms);
    } else if (W_TYPE == 13u) {
        device const uchar* blk = w_row + ulong(k0 >> 8) * 176ul;
        const uint s   = (k0 >> 5) & 7u;
        const uint grp = s >> 1;
        const uint hi  = s & 1u;
        const float d  = float(*reinterpret_cast<device const half*>(blk));
        const float dm = float(*reinterpret_cast<device const half*>(blk + 2ul));
        uchar scv = (s < 4u) ? (blk[4u + s] & 63u) : uchar((blk[8u + s] & 0x0Fu) | ((blk[s] >> 6) << 4));
        uchar mnv = (s < 4u) ? (blk[8u + s] & 63u) : uchar((blk[8u + s] >> 4)    | ((blk[4u + s] >> 6) << 4));
        const half ds = half(d * float(scv));
        const half ms = half(-dm * float(mnv));
        const uint c0 = sl * 8u;
        device const uchar* qp = blk + 48ul + ulong(grp) * 32ul + c0;
        device const uchar* hp = blk + 16ul + c0;
        const uchar4 q0 = *reinterpret_cast<device const packed_uchar4*>(qp);
        const uchar4 q1 = *reinterpret_cast<device const packed_uchar4*>(qp + 4u);
        const uchar4 h0 = *reinterpret_cast<device const packed_uchar4*>(hp);
        const uchar4 h1 = *reinterpret_cast<device const packed_uchar4*>(hp + 4u);
        const uchar4 v0 = (hi ? (q0 >> 4) : (q0 & 0x0Fu)) | (((h0 >> s) & uchar(1u)) << 4);
        const uchar4 v1 = (hi ? (q1 >> 4) : (q1 & 0x0Fu)) | (((h1 >> s) & uchar(1u)) << 4);
        *reinterpret_cast<threadgroup half4*>(dst32 + c0)      = fma(half4(v0), ds, ms);
        *reinterpret_cast<threadgroup half4*>(dst32 + c0 + 4u) = fma(half4(v1), ds, ms);
    } else if (W_TYPE == 14u) {
        device const uchar* blk = w_row + ulong(k0 >> 8) * 210ul;
        const uint sub      = (k0 >> 5) & 7u;
        const uint half_idx = sub >> 2;
        const uint quad     = sub & 3u;
        const float d       = float(*reinterpret_cast<device const half*>(blk + 208ul));
        const uint c0       = sl * 8u;
        const uint sc_idx   = half_idx * 8u + quad * 2u + (sl >> 1);
        const half dsc      = half(d * float(as_type<char>(blk[192u + sc_idx])));
        const half m32      = dsc * half(-32.0h);
        const ulong qlo     = ulong(half_idx * 64u + ((quad & 1u) ? 32u : 0u) + c0);
        const ulong qho     = 128ul + ulong(half_idx * 32u + c0);
        const uchar nsh     = uchar((quad >= 2u) ? 4u : 0u);
        const uchar qsh     = uchar(quad * 2u);
        for (uint j = 0; j < 8u; j += 4u) {
            const uchar4 ql = *reinterpret_cast<device const packed_uchar4*>(blk + qlo + j);
            const uchar4 qh = *reinterpret_cast<device const packed_uchar4*>(blk + qho + j);
            const half4 q6  = half4(((ql >> nsh) & uchar(0x0Fu)) | (((qh >> qsh) & uchar(3u)) << 4));
            *reinterpret_cast<threadgroup half4*>(dst32 + c0 + j) = fma(q6, dsc, m32);
        }
    } else if (W_TYPE == 1u) {
        const uint c0 = sl * 8u;
        device const half* hp = reinterpret_cast<device const half*>(w_row) + k0 + c0;
        if ((k0 + c0 + 7u) < in_dim) {
            *reinterpret_cast<threadgroup half4*>(dst32 + c0)      = *reinterpret_cast<device const packed_half4*>(hp);
            *reinterpret_cast<threadgroup half4*>(dst32 + c0 + 4u) = *reinterpret_cast<device const packed_half4*>(hp + 4u);
        } else {
            for (uint j = 0; j < 8u; ++j) dst32[c0 + j] = ((k0 + c0 + j) < in_dim) ? hp[j] : half(0.0h);
        }
    } else if (W_TYPE == 30u) {
        const uint c0 = sl * 8u;
        device const ushort* bp = reinterpret_cast<device const ushort*>(w_row) + k0 + c0;
        if ((k0 + c0 + 7u) < in_dim) {
            for (uint j = 0; j < 8u; j += 4u) {
                const ushort4 u = *reinterpret_cast<device const packed_ushort4*>(bp + j);
                const float4 fv = float4(as_type<float>(uint(u.x) << 16), as_type<float>(uint(u.y) << 16),
                                         as_type<float>(uint(u.z) << 16), as_type<float>(uint(u.w) << 16));
                *reinterpret_cast<threadgroup half4*>(dst32 + c0 + j) = half4(clamp(fv, -65504.0f, 65504.0f));
            }
        } else {
            for (uint j = 0; j < 8u; ++j)
                dst32[c0 + j] = ((k0 + c0 + j) < in_dim) ? half(clamp(as_type<float>(uint(bp[j]) << 16), -65504.0f, 65504.0f)) : half(0.0h);
        }
    } else {
        const uint c0 = sl * 8u;
        device const float* fp = reinterpret_cast<device const float*>(w_row) + k0 + c0;
        if ((k0 + c0 + 7u) < in_dim) {
            *reinterpret_cast<threadgroup half4*>(dst32 + c0)      = half4(clamp(*reinterpret_cast<device const packed_float4*>(fp), -65504.0f, 65504.0f));
            *reinterpret_cast<threadgroup half4*>(dst32 + c0 + 4u) = half4(clamp(*reinterpret_cast<device const packed_float4*>(fp + 4u), -65504.0f, 65504.0f));
        } else {
            for (uint j = 0; j < 8u; ++j)
                dst32[c0 + j] = ((k0 + c0 + j) < in_dim) ? half(clamp(fp[j], -65504.0f, 65504.0f)) : half(0.0h);
        }
    }
}

inline ulong type_rstride(uint in_dim) {
    return type_rstride_wt(in_dim, W_TYPE);
}

// (A) 1-Simdgroup Coalesced Matrix-Core GEMM (BM=8, BN=32, BK=32, 32 threads, ZERO stack spill!)
kernel void prt_gemm_sg8x32(
    device const uchar* w_raw [[buffer(0)]],
    device const float* x     [[buffer(1)]],
    device float* y           [[buffer(2)]],
    constant MvParams& p      [[buffer(3)]],
    uint3 tgid                [[threadgroup_position_in_grid]],
    uint tiisg                [[thread_index_in_simdgroup]]
) {
    const uint n0 = tgid.x * 32u;
    const uint m0 = tgid.y * 8u;
    if (n0 >= p.out_dim || m0 >= p.batch_m) return;

    threadgroup half  sa[8 * 36];   // 576 B
    threadgroup half  sb[32 * 36];  // 2304 B
    threadgroup float sc[64];       // 256 B -> ONLY 3.1 KB TOTAL!

    simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c1 = c0, c2 = c0, c3 = c0;

    const uint r8   = tiisg >> 2;        // 0..7
    const uint sl   = tiisg & 3u;        // 0..3 (4 consecutive lanes per row -> coalesced!)
    const uint col8 = sl * 8u;
    const ulong rs  = type_rstride(p.in_dim);
    const bool mv   = (m0 + r8) < p.batch_m;
    device const float* xr = mv ? (x + ulong(m0 + r8) * ulong(p.in_dim)) : nullptr;

    for (uint k0 = 0; k0 < p.in_dim; k0 += 32u) {
        threadgroup half* sad = sa + r8 * 36u + col8;
        if (mv && (k0 + col8 + 7u) < p.in_dim) {
            *reinterpret_cast<threadgroup half4*>(sad)      = half4(clamp(*reinterpret_cast<device const packed_float4*>(xr + k0 + col8), -65504.0f, 65504.0f));
            *reinterpret_cast<threadgroup half4*>(sad + 4u) = half4(clamp(*reinterpret_cast<device const packed_float4*>(xr + k0 + col8 + 4u), -65504.0f, 65504.0f));
        } else {
            for (uint j = 0; j < 8u; ++j)
                sad[j] = (mv && (k0 + col8 + j) < p.in_dim) ? half(clamp(xr[k0 + col8 + j], -65504.0f, 65504.0f)) : half(0.0h);
        }

        // 4 coalesced passes of 8 rows x 4 lanes = 32 rows of B!
        for (uint pass = 0; pass < 4u; ++pass) {
            const uint br = pass * 8u + r8;
            threadgroup half* sbd = sb + br * 36u;
            if ((n0 + br) < p.out_dim) {
                dequant_row32_4lanes(w_raw + p.w_off + ulong(n0 + br) * rs, k0, p.in_dim, sl, sbd);
            } else {
                *reinterpret_cast<threadgroup half4*>(sbd + col8)      = half4(0.0h);
                *reinterpret_cast<threadgroup half4*>(sbd + col8 + 4u) = half4(0.0h);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a, b0, b1, b2, b3;
            simdgroup_load(a,  sa + kk, 36, ulong2(0), false);
            simdgroup_load(b0, sb + 0u  * 36u + kk, 36, ulong2(0), true);
            simdgroup_load(b1, sb + 8u  * 36u + kk, 36, ulong2(0), true);
            simdgroup_load(b2, sb + 16u * 36u + kk, 36, ulong2(0), true);
            simdgroup_load(b3, sb + 24u * 36u + kk, 36, ulong2(0), true);
            simdgroup_multiply_accumulate(c0, a, b0, c0);
            simdgroup_multiply_accumulate(c1, a, b1, c1);
            simdgroup_multiply_accumulate(c2, a, b2, c2);
            simdgroup_multiply_accumulate(c3, a, b3, c3);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.mode == 0u && p.scale == 1.0f && (m0 + 8u) <= p.batch_m && (n0 + 32u) <= p.out_dim) {
        simdgroup_store(c0, y + ulong(m0) * ulong(p.out_dim) + ulong(n0 + 0u),  p.out_dim);
        simdgroup_store(c1, y + ulong(m0) * ulong(p.out_dim) + ulong(n0 + 8u),  p.out_dim);
        simdgroup_store(c2, y + ulong(m0) * ulong(p.out_dim) + ulong(n0 + 16u), p.out_dim);
        simdgroup_store(c3, y + ulong(m0) * ulong(p.out_dim) + ulong(n0 + 24u), p.out_dim);
    } else {
        simdgroup_float8x8 cs[4] = { c0, c1, c2, c3 };
        for (uint j = 0; j < 4u; ++j) {
            simdgroup_store(cs[j], sc, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = tiisg; idx < 64u; idx += 32u) {
                const uint gm = m0 + (idx >> 3);
                const uint gn = n0 + j * 8u + (idx & 7u);
                if (gm < p.batch_m && gn < p.out_dim) store_mv_out(y, w_raw, p, gm, gn, sc[idx]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// (B) 4-Simdgroup Coalesced Matrix-Core GEMM (BM=32, BN=32, BK=64, 128 threads, ZERO stack spill!)
kernel void prt_gemm_sg32x32(
    device const uchar* w_raw [[buffer(0)]],
    device const float* x     [[buffer(1)]],
    device float* y           [[buffer(2)]],
    constant MvParams& p      [[buffer(3)]],
    uint3 tgid                [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]],
    uint tiisg                [[thread_index_in_simdgroup]],
    uint sgitg                [[simdgroup_index_in_threadgroup]]
) {
    const uint n0 = tgid.x * 32u;
    const uint m0 = tgid.y * 32u;
    if (n0 >= p.out_dim || m0 >= p.batch_m) return;

    threadgroup half sa[32 * 68]; // 4352 B
    threadgroup half sb[32 * 68]; // 4352 B -> TOTAL 8.7 KB (reuses sa for epilogue!)

    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = c00, c10 = c00, c11 = c00;

    const uint sg_m = (sgitg >> 1) * 16u;
    const uint sg_n = (sgitg & 1u) * 16u;
    const uint r16  = tid >> 3;        // 0..15
    const uint lane = tid & 7u;        // 0..7 (8 coalesced lanes per row = 64 elems!)
    const uint blk_rel = lane >> 2;    // 0 or 1 (32-elem sub-chunk)
    const uint sl   = lane & 3u;       // 0..3
    const ulong rs  = type_rstride(p.in_dim);

    for (uint k0 = 0; k0 < p.in_dim; k0 += 64u) {
        const uint k_sub = k0 + blk_rel * 32u;
        for (uint pass = 0; pass < 2u; ++pass) {
            const uint ar = pass * 16u + r16;
            const uint ac = lane * 8u;
            threadgroup half* sad = sa + ar * 68u + ac;
            if ((m0 + ar) < p.batch_m && (k0 + ac + 7u) < p.in_dim) {
                device const float* xp = x + ulong(m0 + ar) * ulong(p.in_dim) + k0 + ac;
                *reinterpret_cast<threadgroup half4*>(sad)      = half4(clamp(*reinterpret_cast<device const packed_float4*>(xp), -65504.0f, 65504.0f));
                *reinterpret_cast<threadgroup half4*>(sad + 4u) = half4(clamp(*reinterpret_cast<device const packed_float4*>(xp + 4u), -65504.0f, 65504.0f));
            } else {
                device const float* xp = ((m0 + ar) < p.batch_m) ? (x + ulong(m0 + ar) * ulong(p.in_dim)) : nullptr;
                for (uint j = 0; j < 8u; ++j)
                    sad[j] = (xp && (k0 + ac + j) < p.in_dim) ? half(clamp(xp[k0 + ac + j], -65504.0f, 65504.0f)) : half(0.0h);
            }
        }
        for (uint pass = 0; pass < 2u; ++pass) {
            const uint br = pass * 16u + r16;
            threadgroup half* sbd = sb + br * 68u + blk_rel * 32u;
            if ((n0 + br) < p.out_dim && k_sub < p.in_dim) {
                dequant_row32_4lanes(w_raw + p.w_off + ulong(n0 + br) * rs, k_sub, p.in_dim, sl, sbd);
            } else {
                const uint c0 = sl * 8u;
                *reinterpret_cast<threadgroup half4*>(sbd + c0)      = half4(0.0h);
                *reinterpret_cast<threadgroup half4*>(sbd + c0 + 4u) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < 64u; kk += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, sa + (sg_m + 0u) * 68u + kk, 68, ulong2(0), false);
            simdgroup_load(a1, sa + (sg_m + 8u) * 68u + kk, 68, ulong2(0), false);
            simdgroup_load(b0, sb + (sg_n + 0u) * 68u + kk, 68, ulong2(0), true);
            simdgroup_load(b1, sb + (sg_n + 8u) * 68u + kk, 68, ulong2(0), true);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.mode == 0u && p.scale == 1.0f && (m0 + 32u) <= p.batch_m && (n0 + 32u) <= p.out_dim) {
        simdgroup_store(c00, y + ulong(m0 + sg_m + 0u) * ulong(p.out_dim) + ulong(n0 + sg_n + 0u), p.out_dim);
        simdgroup_store(c01, y + ulong(m0 + sg_m + 0u) * ulong(p.out_dim) + ulong(n0 + sg_n + 8u), p.out_dim);
        simdgroup_store(c10, y + ulong(m0 + sg_m + 8u) * ulong(p.out_dim) + ulong(n0 + sg_n + 0u), p.out_dim);
        simdgroup_store(c11, y + ulong(m0 + sg_m + 8u) * ulong(p.out_dim) + ulong(n0 + sg_n + 8u), p.out_dim);
    } else {
        threadgroup float* sc_sg = reinterpret_cast<threadgroup float*>(sa) + sgitg * 64u;
        simdgroup_float8x8 cs[4] = { c00, c01, c10, c11 };
        for (uint t = 0; t < 4u; ++t) {
            simdgroup_store(cs[t], sc_sg, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = tiisg; idx < 64u; idx += 32u) {
                const uint gm = m0 + sg_m + (t >> 1) * 8u + (idx >> 3);
                const uint gn = n0 + sg_n + (t & 1u) * 8u + (idx & 7u);
                if (gm < p.batch_m && gn < p.out_dim) store_mv_out(y, w_raw, p, gm, gn, sc_sg[idx]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ============================================================================
// 3. FUSED ON-GPU TRANSFORMER + HYBRID RECURRENT PRIMITIVES
// ============================================================================

struct RmsParams { ulong w_off; uint batch_m; uint dim; float eps; };
kernel void prt_rmsnorm(
    device const float* x     [[buffer(0)]],
    device const uchar* w_raw [[buffer(1)]],
    device float* y           [[buffer(2)]],
    constant RmsParams& p     [[buffer(3)]],
    uint tgid                 [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]],
    uint tiisg                [[thread_index_in_simdgroup]],
    uint sgitg                [[simdgroup_index_in_threadgroup]]
) {
    if (tgid >= p.batch_m) return;
    device const float* xr = x + ulong(tgid) * ulong(p.dim);
    device float* yr       = y + ulong(tgid) * ulong(p.dim);
    device const float* wr = reinterpret_cast<device const float*>(w_raw + p.w_off);

    float ss = 0.0f;
    for (uint i = tid; i < p.dim; i += 128u) { float v = xr[i]; ss = fma(v, v, ss); }
    ss = simd_sum(ss);
    threadgroup float sbuf[4];
    if (tiisg == 0) sbuf[sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt(((sbuf[0] + sbuf[1]) + (sbuf[2] + sbuf[3])) / float(p.dim) + p.eps);
    for (uint i = tid; i < p.dim; i += 128u) yr[i] = xr[i] * inv * wr[i];
}

// ULTRA-FUSED QK-Norm + RoPE/IMRoPE + Quantized KV-Write
struct QkRopeKvParams {
    ulong qn_off;
    ulong kn_off;
    ulong k_layer_off;
    ulong v_layer_off;
    uint  batch_m;
    uint  start_pos;
    uint  nh;
    uint  nkv;
    uint  hd;
    uint  rope_dims;
    uint  rope_base;
    uint  flags; // bit0:neox, bit1:pos4d, bit2:qnorm, bit3:knorm, bit4:q4_kv, bit5:q_interleaved_gate
    int   sec0;
    int   sec1;
    int   sec2;
    int   sect_dims;
    float theta;
    float eps;
};

inline void quant_write_kv_head(
    threadgroup const float* hbuf,
    device uchar* kv_mmap,
    ulong layer_off,
    uint pos,
    uint nkv,
    uint kh,
    uint hd,
    bool is_q4,
    uint tiisg
) {
    const uint bph = hd >> 5;
    for (uint blk = 0; blk < bph; ++blk) {
        const float val = hbuf[blk * 32u + tiisg];
        const ulong blk_idx = (ulong(pos) * ulong(nkv) + ulong(kh)) * ulong(bph) + ulong(blk);
        if (is_q4) {
            device uchar* dst = kv_mmap + layer_off + blk_idx * 18ul;
            const float amax = simd_max(fabs(val));
            const uint winner = simd_min((fabs(val) == amax) ? tiisg : 32u);
            const float max_val = simd_broadcast(val, winner);
            const float d = max_val / -8.0f;
            const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
            const uint q = uint(clamp(int(rint(val * id)) + 8, 0, 15));
            const uint q_hi = simd_shuffle_xor(q, 16u);
            if (tiisg == 0) *reinterpret_cast<device half*>(dst) = half(d);
            if (tiisg < 16u) dst[2u + tiisg] = uchar(q | (q_hi << 4));
        } else {
            device uchar* dst = kv_mmap + layer_off + blk_idx * 34ul;
            const float amax = simd_max(fabs(val));
            const float d = amax / 127.0f;
            const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
            const char q = char(clamp(int(rint(val * id)), -127, 127));
            if (tiisg == 0) *reinterpret_cast<device half*>(dst) = half(d);
            dst[2u + tiisg] = as_type<uchar>(q);
        }
    }
}

inline void apply_rope_hbuf(
    threadgroup float* hbuf,
    device const int* pos_4d,
    constant QkRopeKvParams& p,
    uint m,
    uint tiisg
) {
    const uint half_rot = p.rope_dims >> 1;
    const bool neox = (p.flags & 1u) != 0u;
    const bool use_pos4d = (p.flags & 2u) != 0u;
    for (uint i = tiisg; i < half_rot; i += 32u) {
        float pos = float(p.rope_base + m);
        if (use_pos4d) {
            device const int* p4 = pos_4d + ulong(m) * 4ul;
            const int sector = int(i) % p.sect_dims;
            if      (sector % 3 == 1 && sector < 3 * p.sec1) pos = float(p4[1]);
            else if (sector % 3 == 2 && sector < 3 * p.sec2) pos = float(p4[2]);
            else if (sector % 3 == 0 && sector < 3 * p.sec0) pos = float(p4[0]);
            else                                             pos = float(p4[3]);
        }
        const float ang = pos * pow(p.theta, -2.0f * float(i) / float(p.rope_dims));
        const float c = cos(ang), s = sin(ang);
        if (neox) {
            const float x0 = hbuf[i], x1 = hbuf[i + half_rot];
            hbuf[i]            = x0 * c - x1 * s;
            hbuf[i + half_rot] = x0 * s + x1 * c;
        } else {
            const float x0 = hbuf[2u * i], x1 = hbuf[2u * i + 1u];
            hbuf[2u * i]      = x0 * c - x1 * s;
            hbuf[2u * i + 1u] = x0 * s + x1 * c;
        }
    }
}

kernel void prt_qk_norm_rope_kv(
    device const float* q_src [[buffer(0)]],
    device float* q_dst       [[buffer(1)]],
    device const float* k_src [[buffer(2)]],
    device const float* v_src [[buffer(3)]],
    device const uchar* w_raw [[buffer(4)]],
    device const int* pos_4d  [[buffer(5)]],
    device uchar* kv_mmap     [[buffer(6)]],
    constant QkRopeKvParams& p [[buffer(7)]],
    uint3 tgid                [[threadgroup_position_in_grid]],
    uint tiisg                [[thread_index_in_simdgroup]]
) {
    const uint hid = tgid.x;
    const uint m   = tgid.y;
    if (m >= p.batch_m) return;

    const uint hd = p.hd;
    const bool is_q4 = (p.flags & 16u) != 0u;
    threadgroup float hbuf[256];

    if (hid < p.nh) {
        const bool interleaved = (p.flags & 32u) != 0u;
        const ulong q_stride = interleaved ? ulong(2u * hd) : ulong(hd);
        device const float* qs = q_src + (ulong(m) * ulong(p.nh) + ulong(hid)) * q_stride;
        float ss = 0.0f;
        for (uint i = tiisg; i < hd; i += 32u) {
            const float v = qs[i];
            hbuf[i] = v;
            ss = fma(v, v, ss);
        }
        if ((p.flags & 4u) != 0u) {
            const float inv = rsqrt(simd_sum(ss) / float(hd) + p.eps);
            device const float* qnw = reinterpret_cast<device const float*>(w_raw + p.qn_off);
            for (uint i = tiisg; i < hd; i += 32u) hbuf[i] *= inv * qnw[i];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        apply_rope_hbuf(hbuf, pos_4d, p, m, tiisg);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        device float* qd = q_dst + (ulong(m) * ulong(p.nh) + ulong(hid)) * ulong(hd);
        for (uint i = tiisg; i < hd; i += 32u) qd[i] = hbuf[i];
    } else if (hid < p.nh + p.nkv) {
        const uint kh = hid - p.nh;
        device const float* ks = k_src + (ulong(m) * ulong(p.nkv) + ulong(kh)) * ulong(hd);
        float ss = 0.0f;
        for (uint i = tiisg; i < hd; i += 32u) {
            const float v = ks[i];
            hbuf[i] = v;
            ss = fma(v, v, ss);
        }
        if ((p.flags & 8u) != 0u) {
            const float inv = rsqrt(simd_sum(ss) / float(hd) + p.eps);
            device const float* knw = reinterpret_cast<device const float*>(w_raw + p.kn_off);
            for (uint i = tiisg; i < hd; i += 32u) hbuf[i] *= inv * knw[i];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        apply_rope_hbuf(hbuf, pos_4d, p, m, tiisg);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        quant_write_kv_head(hbuf, kv_mmap, p.k_layer_off, p.start_pos + m, p.nkv, kh, hd, is_q4, tiisg);
    } else if (hid < p.nh + 2u * p.nkv) {
        const uint vh = hid - p.nh - p.nkv;
        device const float* vs = v_src + (ulong(m) * ulong(p.nkv) + ulong(vh)) * ulong(hd);
        for (uint i = tiisg; i < hd; i += 32u) hbuf[i] = vs[i];
        simdgroup_barrier(mem_flags::mem_threadgroup);
        quant_write_kv_head(hbuf, kv_mmap, p.v_layer_off, p.start_pos + m, p.nkv, vh, hd, is_q4, tiisg);
    }
}

// Compile-time HeadDim-Specialized 8-SG Online-Softmax GQA (zero register spill, dynamic smem!)
struct GqaParams {
    ulong k_layer_off;
    ulong v_layer_off;
    uint  batch_m;
    uint  start_pos;
    uint  n_heads;
    uint  n_kv_heads;
    uint  head_dim;
    uint  is_q4;
    float scale;
};
kernel void prt_gqa_attn(
    device const float* q_buf   [[buffer(0)]],
    device const uchar* kv_mmap [[buffer(1)]],
    device float* attn_out      [[buffer(2)]],
    constant GqaParams& p       [[buffer(3)]],
    threadgroup float* sg_acc   [[threadgroup(0)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint tiisg                  [[thread_index_in_simdgroup]],
    uint sgitg                  [[simdgroup_index_in_threadgroup]]
) {
    const uint h = tgid.x;
    const uint m = tgid.y;
    if (h >= p.n_heads || m >= p.batch_m) return;

    const uint kv_len = p.start_pos + m + 1u;
    const uint kv_h   = h / (p.n_heads / p.n_kv_heads);
    const uint hd     = (ATTN_HD > 0u) ? ATTN_HD : p.head_dim;
    const uint bph    = hd >> 5;
    constexpr float kLog2E = 1.4426950408889634f;

    device const float* qh = q_buf + (ulong(m) * ulong(p.n_heads) + ulong(h)) * ulong(hd);
    float q_reg[8];
    float acc[8];
    for (uint c = 0; c < bph; ++c) {
        q_reg[c] = qh[c * 32u + tiisg] * p.scale;
        acc[c]   = 0.0f;
    }

    device const uchar* kl = kv_mmap + p.k_layer_off;
    device const uchar* vl = kv_mmap + p.v_layer_off;
    float m_i = -1e30f;
    float l_i = 0.0f;

    if (p.is_q4 != 0u) {
        const uint q_idx = 2u + (tiisg & 15u);
        const bool is_lo = (tiisg < 16u);
        for (uint pos = sgitg; pos < kv_len; pos += 8u) {
            const ulong base_blk = (ulong(pos) * ulong(p.n_kv_heads) + ulong(kv_h)) * ulong(bph);
            float dot_local = 0.0f;
            for (uint c = 0; c < bph; ++c) {
                device const uchar* kb = kl + (base_blk + ulong(c)) * 18ul;
                const float dk = float(*reinterpret_cast<device const half*>(kb));
                const uchar qb = kb[q_idx];
                dot_local = fma(q_reg[c], dk * (float(is_lo ? (qb & 0xFu) : (qb >> 4)) - 8.0f), dot_local);
            }
            const float score = simd_sum(dot_local);
            const float m_new = max(m_i, score);
            const float alpha = fast::exp2((m_i - m_new) * kLog2E);
            const float w     = fast::exp2((score - m_new) * kLog2E);
            l_i = fma(l_i, alpha, w);
            m_i = m_new;
            for (uint c = 0; c < bph; ++c) {
                device const uchar* vb = vl + (base_blk + ulong(c)) * 18ul;
                const float dv = float(*reinterpret_cast<device const half*>(vb));
                const uchar qb = vb[q_idx];
                acc[c] = fma(acc[c], alpha, w * dv * (float(is_lo ? (qb & 0xFu) : (qb >> 4)) - 8.0f));
            }
        }
    } else {
        for (uint pos = sgitg; pos < kv_len; pos += 8u) {
            const ulong base_blk = (ulong(pos) * ulong(p.n_kv_heads) + ulong(kv_h)) * ulong(bph);
            float dot_local = 0.0f;
            for (uint c = 0; c < bph; ++c) {
                device const uchar* kb = kl + (base_blk + ulong(c)) * 34ul;
                const float dk = float(*reinterpret_cast<device const half*>(kb));
                dot_local = fma(q_reg[c], dk * float(as_type<char>(kb[2u + tiisg])), dot_local);
            }
            const float score = simd_sum(dot_local);
            const float m_new = max(m_i, score);
            const float alpha = fast::exp2((m_i - m_new) * kLog2E);
            const float w     = fast::exp2((score - m_new) * kLog2E);
            l_i = fma(l_i, alpha, w);
            m_i = m_new;
            for (uint c = 0; c < bph; ++c) {
                device const uchar* vb = vl + (base_blk + ulong(c)) * 34ul;
                const float dv = float(*reinterpret_cast<device const half*>(vb));
                acc[c] = fma(acc[c], alpha, w * dv * float(as_type<char>(vb[2u + tiisg])));
            }
        }
    }

    threadgroup float sg_m[8];
    threadgroup float sg_l[8];
    if (tiisg == 0) { sg_m[sgitg] = m_i; sg_l[sgitg] = l_i; }
    for (uint c = 0; c < bph; ++c) sg_acc[sgitg * hd + c * 32u + tiisg] = acc[c];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0) {
        float gm = sg_m[0];
        for (uint k = 1u; k < 8u; ++k) gm = max(gm, sg_m[k]);
        float w_sg[8];
        float sum_l = 0.0f;
        for (uint k = 0u; k < 8u; ++k) {
            w_sg[k] = (sg_l[k] > 0.0f) ? fast::exp2((sg_m[k] - gm) * kLog2E) : 0.0f;
            sum_l = fma(w_sg[k], sg_l[k], sum_l);
        }
        const float inv_l = 1.0f / max(1e-30f, sum_l);
        device float* out_h = attn_out + (ulong(m) * ulong(p.n_heads) + ulong(h)) * ulong(hd);
        for (uint c = 0; c < bph; ++c) {
            const uint idx = c * 32u + tiisg;
            float sum_v = 0.0f;
            for (uint k = 0u; k < 8u; ++k) sum_v = fma(w_sg[k], sg_acc[k * hd + idx], sum_v);
            out_h[idx] = sum_v * inv_l;
        }
    }
}

// Flash-Prefill GQA (BQ=8 queries/TG, BKV=8 keys/tile -> 8x less KV DRAM & dequant on VLM prefill!)
kernel void prt_gqa_flash_prefill(
    device const float* q_buf   [[buffer(0)]],
    device const uchar* kv_mmap [[buffer(1)]],
    device float* attn_out      [[buffer(2)]],
    constant GqaParams& p       [[buffer(3)]],
    threadgroup half* smem_kv   [[threadgroup(0)]], // 2 * 8 * hd halves
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint tiisg                  [[thread_index_in_simdgroup]],
    uint sgitg                  [[simdgroup_index_in_threadgroup]]
) {
    const uint h  = tgid.x;
    const uint m0 = tgid.y * 8u;
    const uint m  = m0 + sgitg;
    if (h >= p.n_heads || m0 >= p.batch_m) return;

    const bool m_valid = (m < p.batch_m);
    const uint kv_h    = h / (p.n_heads / p.n_kv_heads);
    const uint hd      = (ATTN_HD > 0u) ? ATTN_HD : p.head_dim;
    const uint bph     = hd >> 5;
    const uint max_kv  = p.start_pos + min(m0 + 8u, p.batch_m);
    const uint my_kv   = p.start_pos + m + 1u;
    constexpr float kLog2E = 1.4426950408889634f;

    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    if (m_valid) {
        device const float* qh = q_buf + (ulong(m) * ulong(p.n_heads) + ulong(h)) * ulong(hd);
        q0 = qh[tiisg] * p.scale;
        q1 = qh[32u + tiisg] * p.scale;
        if (bph == 4u) {
            q2 = qh[64u + tiisg] * p.scale;
            q3 = qh[96u + tiisg] * p.scale;
        }
    }
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float m_i = -1e30f, l_i = 0.0f;

    threadgroup half* sk = smem_kv;
    threadgroup half* sv = smem_kv + 8u * hd;
    device const uchar* kl = kv_mmap + p.k_layer_off;
    device const uchar* vl = kv_mmap + p.v_layer_off;
    const uint q4_idx = 2u + (tiisg & 15u);
    const bool is_lo  = (tiisg < 16u);

    for (uint k0 = 0; k0 < max_kv; k0 += 8u) {
        const uint kpos = k0 + sgitg;
        if (kpos < max_kv) {
            const ulong bb = (ulong(kpos) * ulong(p.n_kv_heads) + ulong(kv_h)) * ulong(bph);
            threadgroup half* kd = sk + sgitg * hd;
            threadgroup half* vd = sv + sgitg * hd;
            if (p.is_q4 != 0u) {
                for (uint c = 0; c < bph; ++c) {
                    device const uchar* kb = kl + (bb + ulong(c)) * 18ul;
                    device const uchar* vb = vl + (bb + ulong(c)) * 18ul;
                    const half dk = *reinterpret_cast<device const half*>(kb);
                    const half dv = *reinterpret_cast<device const half*>(vb);
                    const uchar qk = kb[q4_idx], qv = vb[q4_idx];
                    kd[c * 32u + tiisg] = dk * (half(is_lo ? (qk & 0xFu) : (qk >> 4)) - half(8.0h));
                    vd[c * 32u + tiisg] = dv * (half(is_lo ? (qv & 0xFu) : (qv >> 4)) - half(8.0h));
                }
            } else {
                for (uint c = 0; c < bph; ++c) {
                    device const uchar* kb = kl + (bb + ulong(c)) * 34ul;
                    device const uchar* vb = vl + (bb + ulong(c)) * 34ul;
                    kd[c * 32u + tiisg] = *reinterpret_cast<device const half*>(kb) * half(as_type<char>(kb[2u + tiisg]));
                    vd[c * 32u + tiisg] = *reinterpret_cast<device const half*>(vb) * half(as_type<char>(vb[2u + tiisg]));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (m_valid) {
            const uint kend = min(8u, (k0 < my_kv) ? (my_kv - k0) : 0u);
            for (uint j = 0; j < kend; ++j) {
                threadgroup const half* kj = sk + j * hd;
                float dl = fma(q0, float(kj[tiisg]), q1 * float(kj[32u + tiisg]));
                if (bph == 4u) dl = fma(q2, float(kj[64u + tiisg]), fma(q3, float(kj[96u + tiisg]), dl));
                const float sc = simd_sum(dl);
                const float mn = max(m_i, sc);
                const float al = fast::exp2((m_i - mn) * kLog2E);
                const float w  = fast::exp2((sc  - mn) * kLog2E);
                l_i = fma(l_i, al, w);
                m_i = mn;
                threadgroup const half* vj = sv + j * hd;
                a0 = fma(a0, al, w * float(vj[tiisg]));
                a1 = fma(a1, al, w * float(vj[32u + tiisg]));
                if (bph == 4u) {
                    a2 = fma(a2, al, w * float(vj[64u + tiisg]));
                    a3 = fma(a3, al, w * float(vj[96u + tiisg]));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (m_valid) {
        const float il = 1.0f / max(1e-30f, l_i);
        device float* oh = attn_out + (ulong(m) * ulong(p.n_heads) + ulong(h)) * ulong(hd);
        oh[tiisg] = a0 * il;
        oh[32u + tiisg] = a1 * il;
        if (bph == 4u) {
            oh[64u + tiisg] = a2 * il;
            oh[96u + tiisg] = a3 * il;
        }
    }
}

kernel void prt_swiglu(device const float* gate [[buffer(0)]], device const float* up [[buffer(1)]],
                       device float* out [[buffer(2)]], constant uint& n [[buffer(3)]], uint gid [[thread_position_in_grid]]) {
    if (gid >= n) return;
    const float g = gate[gid];
    out[gid] = (g / (1.0f + exp(-g))) * up[gid];
}

struct MulSigGateParams { uint batch_m; uint nh; uint hd; };
kernel void prt_mul_sigmoid_interleaved(
    device float* y              [[buffer(0)]],
    device const float* big      [[buffer(1)]],
    constant MulSigGateParams& p [[buffer(2)]],
    uint3 gid                    [[thread_position_in_grid]]
) {
    const uint d = gid.x, h = gid.y, m = gid.z;
    if (d >= p.hd || h >= p.nh || m >= p.batch_m) return;
    const ulong q_idx = (ulong(m) * ulong(p.nh) + ulong(h)) * ulong(p.hd) + ulong(d);
    const ulong g_idx = (ulong(m) * ulong(p.nh) + ulong(h)) * ulong(2u * p.hd) + ulong(p.hd + d);
    y[q_idx] *= (1.0f / (1.0f + exp(-big[g_idx])));
}

struct DeepStackParams { uint batch_offset; uint count; uint n_layers; uint layer_idx; uint hidden_dim; };
kernel void prt_deepstack_add(
    device float* x          [[buffer(0)]],
    device const float* ds   [[buffer(1)]],
    constant DeepStackParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint d = gid.x, k = gid.y;
    if (d >= p.hidden_dim || k >= p.count) return;
    x[ulong(p.batch_offset + k) * ulong(p.hidden_dim) + ulong(d)] +=
        ds[(ulong(k) * ulong(p.n_layers) + ulong(p.layer_idx)) * ulong(p.hidden_dim) + ulong(d)];
}

// LiquidAI LFM2 ShortConv
struct Lfm2ConvParams { ulong cw_off; ulong cs_off; uint batch_m; uint H; uint Kc; uint save_snap; ulong snap_layer_off; ulong snap_step_stride; };
kernel void prt_lfm2_shortconv(
    device const float* bcx   [[buffer(0)]],
    device const uchar* w_raw [[buffer(1)]],
    device float* rec_mmap    [[buffer(2)]],
    device float* y_out       [[buffer(3)]],
    device float* snap_buf    [[buffer(4)]],
    constant Lfm2ConvParams& p [[buffer(5)]],
    uint c [[thread_position_in_grid]]
) {
    if (c >= p.H) return;
    device const float* cw = reinterpret_cast<device const float*>(w_raw + p.cw_off) + ulong(c) * ulong(p.Kc);
    device float* cs = rec_mmap + p.cs_off;
    const uint d_conv = p.Kc - 1u;
    float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0; k < d_conv; ++k) s[k] = cs[ulong(k) * ulong(p.H) + ulong(c)];
    for (uint t = 0; t < p.batch_m; ++t) {
        device const float* row = bcx + ulong(t) * 3ul * ulong(p.H);
        const float B = row[c], C = row[p.H + c], X = row[2u * p.H + c];
        const float bx = B * X;
        float acc = cw[d_conv] * bx;
        for (uint k = 0; k < d_conv; ++k) acc = fma(cw[k], s[k], acc);
        for (uint k = 0; k + 1u < d_conv; ++k) s[k] = s[k + 1u];
        if (d_conv > 0u) s[d_conv - 1u] = bx;
        y_out[ulong(t) * ulong(p.H) + ulong(c)] = C * acc;
        if (p.save_snap != 0u) {
            device float* dst_s = snap_buf + ulong(t) * p.snap_step_stride + p.snap_layer_off;
            for (uint k = 0; k < d_conv; ++k) dst_s[ulong(k) * ulong(p.H) + ulong(c)] = s[k];
        }
    }
    for (uint k = 0; k < d_conv; ++k) cs[ulong(k) * ulong(p.H) + ulong(c)] = s[k];
}

// FUSED Qwen3.5 / MiniCPM-V-4.7 / Qwen4 Conv1D + SiLU + QK L2-Norm (+ optional step-0 snapshot for O(1) MTP rollback!)
struct Q35ConvL2Params {
    ulong cw_off; ulong cs_off;
    uint batch_m; uint conv_ch; uint Kc; uint Hk; uint Hv; uint Sk; uint Sv; uint src_stride; uint save_step0;
    float eps;
};
kernel void prt_q35_conv_silu_l2norm(
    device const float* big    [[buffer(0)]],
    device const uchar* w_raw  [[buffer(1)]],
    device float* rec_mmap     [[buffer(2)]],
    device float* conv_out     [[buffer(3)]],
    constant Q35ConvL2Params& p [[buffer(4)]],
    device float* snap_buf     [[buffer(5)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint tiisg                 [[thread_index_in_simdgroup]]
) {
    const uint key_dim = p.Hk * p.Sk;
    const bool is_qk = (tgid < 2u * p.Hk);
    const uint head_dim = is_qk ? p.Sk : p.Sv;
    const uint c_base = is_qk
        ? ((tgid < p.Hk) ? (tgid * p.Sk) : (key_dim + (tgid - p.Hk) * p.Sk))
        : (2u * key_dim + (tgid - 2u * p.Hk) * p.Sv);
    const uint n_vec = head_dim >> 5;
    const uint d_conv = p.Kc - 1u;

    device const float* cw_all = reinterpret_cast<device const float*>(w_raw + p.cw_off);
    device float* cs_all = rec_mmap + p.cs_off;

    float st[8][6];
    for (uint v = 0; v < n_vec; ++v) {
        const uint c = c_base + v * 32u + tiisg;
        for (uint k = 0; k < d_conv; ++k) st[v][k] = cs_all[ulong(k) * ulong(p.conv_ch) + ulong(c)];
    }

    for (uint t = 0; t < p.batch_m; ++t) {
        float yv[8];
        float ss = 0.0f;
        for (uint v = 0; v < n_vec; ++v) {
            const uint c = c_base + v * 32u + tiisg;
            device const float* cw = cw_all + ulong(c) * ulong(p.Kc);
            const float xt = big[ulong(t) * ulong(p.src_stride) + ulong(c)];
            float sum = xt * cw[d_conv];
            for (uint k = 0; k < d_conv; ++k) sum = fma(st[v][k], cw[k], sum);
            for (uint k = 0; k + 1u < d_conv; ++k) st[v][k] = st[v][k + 1u];
            if (d_conv > 0u) st[v][d_conv - 1u] = xt;
            const float sv = sum / (1.0f + exp(-sum));
            yv[v] = sv;
            ss = fma(sv, sv, ss);
        }
        if (p.save_step0 != 0u && t == 0u) {
            device float* cs_snap = snap_buf + p.cs_off;
            for (uint v = 0; v < n_vec; ++v) {
                const uint c = c_base + v * 32u + tiisg;
                for (uint k = 0; k < d_conv; ++k) cs_snap[ulong(k) * ulong(p.conv_ch) + ulong(c)] = st[v][k];
            }
        }
        const float inv = is_qk ? rsqrt(simd_sum(ss) + p.eps) : 1.0f;
        for (uint v = 0; v < n_vec; ++v) {
            const uint c = c_base + v * 32u + tiisg;
            conv_out[ulong(t) * ulong(p.conv_ch) + ulong(c)] = yv[v] * inv;
        }
    }
    for (uint v = 0; v < n_vec; ++v) {
        const uint c = c_base + v * 32u + tiisg;
        for (uint k = 0; k < d_conv; ++k) cs_all[ulong(k) * ulong(p.conv_ch) + ulong(c)] = st[v][k];
    }
}

// Multi-step Register-Resident DeltaNet (+ optional step-0 snapshot for O(1) MTP rollback!)
struct Q35DeltaFusedParams {
    ulong s_off; ulong dt_off; ulong a_off; ulong nw_off;
    uint batch_m; uint conv_ch; uint Hk; uint Hv; uint Sk; uint Sv; uint ab_stride; uint alpha_col_off; uint save_step0;
    float out_scale; float eps;
};
kernel void prt_q35_delta_net_multi(
    device const float* conv_out [[buffer(0)]],
    device const float* alpha    [[buffer(1)]],
    device const float* beta     [[buffer(2)]],
    device const uchar* w_raw    [[buffer(3)]],
    device float* rec_mmap       [[buffer(4)]],
    device float* core_out       [[buffer(5)]],
    constant Q35DeltaFusedParams& p [[buffer(6)]],
    device float* snap_buf       [[buffer(7)]],
    uint3 tgid                   [[threadgroup_position_in_grid]],
    uint tiisg                   [[thread_index_in_simdgroup]]
) {
    const uint row_idx = tgid.x;
    if (row_idx >= p.Hv * p.Sv) return;
    const uint hv = row_idx / p.Sv;
    const uint j  = row_idx % p.Sv;
    const uint hk = hv % p.Hk;
    const uint n_vec = p.Sk >> 5;

    device const float* dt_b  = reinterpret_cast<device const float*>(w_raw + p.dt_off);
    device const float* a_neg = reinterpret_cast<device const float*>(w_raw + p.a_off);
    const ulong row_off = p.s_off + (ulong(hv) * ulong(p.Sv) + ulong(j)) * ulong(p.Sk);
    device float* s_row = rec_mmap + row_off;

    const uint key_dim = p.Hk * p.Sk;
    const float dt_h = dt_b[hv];
    const float a_h  = a_neg[hv];

    if (n_vec == 4u) {
        float s0 = s_row[tiisg], s1 = s_row[32u + tiisg], s2 = s_row[64u + tiisg], s3 = s_row[96u + tiisg];
        for (uint t = 0; t < p.batch_m; ++t) {
            device const float* co = conv_out + ulong(t) * ulong(p.conv_ch);
            device const float* qd = co + ulong(hk * p.Sk);
            device const float* kd = co + ulong(key_dim + hk * p.Sk);
            const float vd_j = co[2u * key_dim + hv * p.Sv + j];

            const float bta   = 1.0f / (1.0f + exp(-beta[ulong(t) * ulong(p.ab_stride) + ulong(hv)]));
            const float ab    = alpha[ulong(t) * ulong(p.ab_stride) + ulong(p.alpha_col_off + hv)] + dt_h;
            const float sp    = (ab > 20.0f) ? ab : log(1.0f + exp(ab));
            const float decay = exp(sp * a_h);

            const float k0 = kd[tiisg], k1 = kd[32u + tiisg], k2 = kd[64u + tiisg], k3 = kd[96u + tiisg];
            const float dk_loc = fma(s0, k0, fma(s1, k1, fma(s2, k2, s3 * k3)));
            const float delta_j = bta * (vd_j - simd_sum(dk_loc) * decay);
            s0 = fma(s0, decay, k0 * delta_j);
            s1 = fma(s1, decay, k1 * delta_j);
            s2 = fma(s2, decay, k2 * delta_j);
            s3 = fma(s3, decay, k3 * delta_j);
            if (p.save_step0 != 0u && t == 0u) {
                device float* sr = snap_buf + row_off;
                sr[tiisg] = s0; sr[32u + tiisg] = s1; sr[64u + tiisg] = s2; sr[96u + tiisg] = s3;
            }
            const float o_loc = fma(s0, qd[tiisg], fma(s1, qd[32u + tiisg], fma(s2, qd[64u + tiisg], s3 * qd[96u + tiisg])));
            const float out_val = simd_sum(o_loc) * p.out_scale;
            if (tiisg == 0) core_out[ulong(t) * ulong(p.Hv * p.Sv) + ulong(hv * p.Sv + j)] = out_val;
        }
        s_row[tiisg] = s0; s_row[32u + tiisg] = s1; s_row[64u + tiisg] = s2; s_row[96u + tiisg] = s3;
        return;
    }

    float s_reg[8];
    for (uint c = 0; c < n_vec; ++c) s_reg[c] = s_row[c * 32u + tiisg];
    for (uint t = 0; t < p.batch_m; ++t) {
        device const float* co = conv_out + ulong(t) * ulong(p.conv_ch);
        device const float* qd = co + ulong(hk * p.Sk);
        device const float* kd = co + ulong(key_dim + hk * p.Sk);
        const float vd_j = co[2u * key_dim + hv * p.Sv + j];

        const float bta   = 1.0f / (1.0f + exp(-beta[ulong(t) * ulong(p.ab_stride) + ulong(hv)]));
        const float ab    = alpha[ulong(t) * ulong(p.ab_stride) + ulong(p.alpha_col_off + hv)] + dt_h;
        const float sp    = (ab > 20.0f) ? ab : log(1.0f + exp(ab));
        const float decay = exp(sp * a_h);

        float dk_loc = 0.0f;
        float k_reg[8];
        for (uint c = 0; c < n_vec; ++c) {
            k_reg[c] = kd[c * 32u + tiisg];
            dk_loc = fma(s_reg[c], k_reg[c], dk_loc);
        }
        const float delta_j = bta * (vd_j - simd_sum(dk_loc) * decay);
        float o_loc = 0.0f;
        for (uint c = 0; c < n_vec; ++c) {
            const float sn = fma(s_reg[c], decay, k_reg[c] * delta_j);
            s_reg[c] = sn;
            o_loc = fma(sn, qd[c * 32u + tiisg], o_loc);
        }
        if (p.save_step0 != 0u && t == 0u) {
            device float* sr = snap_buf + row_off;
            for (uint c = 0; c < n_vec; ++c) sr[c * 32u + tiisg] = s_reg[c];
        }
        const float out_val = simd_sum(o_loc) * p.out_scale;
        if (tiisg == 0) core_out[ulong(t) * ulong(p.Hv * p.Sv) + ulong(hv * p.Sv + j)] = out_val;
    }
    for (uint c = 0; c < n_vec; ++c) s_row[c * 32u + tiisg] = s_reg[c];
}

struct Q35GatedNormParams {
    ulong nw_off;
    uint batch_m; uint Hv; uint Sv; uint z_stride; uint z_col_off; uint use_sigmoid;
    float eps;
};
kernel void prt_q35_gated_rmsnorm_silu(
    device float* inout       [[buffer(0)]],
    device const float* z     [[buffer(1)]],
    device const uchar* w_raw [[buffer(2)]],
    constant Q35GatedNormParams& p [[buffer(3)]],
    uint3 tgid                [[threadgroup_position_in_grid]],
    uint tiisg                [[thread_index_in_simdgroup]]
) {
    const uint mh = tgid.x;
    if (mh >= p.batch_m * p.Hv) return;
    const uint m  = mh / p.Hv;
    const uint hv = mh % p.Hv;
    device float* xr = inout + ulong(mh) * ulong(p.Sv);
    device const float* zr = z + ulong(m) * ulong(p.z_stride) + ulong(p.z_col_off) + ulong(hv) * ulong(p.Sv);
    device const float* wr = reinterpret_cast<device const float*>(w_raw + p.nw_off);

    float ss = 0.0f;
    for (uint i = tiisg; i < p.Sv; i += 32u) { float v = xr[i]; ss = fma(v, v, ss); }
    const float inv = rsqrt(simd_sum(ss) / float(p.Sv) + p.eps);
    for (uint i = tiisg; i < p.Sv; i += 32u) {
        const float zv = zr[i];
        const float gv = (p.use_sigmoid != 0u) ? (1.0f / (1.0f + exp(-zv))) : (zv / (1.0f + exp(-zv)));
        xr[i] = (xr[i] * inv * wr[i]) * gv;
    }
}

// ============================================================================
// 3B. SPARSE MoE + QWEN4 HYPER-CONNECTIONS & PLE ENGRAM KERNELS
// ============================================================================

struct MoeTopkParams { uint batch_m; uint n_exp; uint top_k; float weight_scale; };
kernel void prt_moe_topk_softmax(
    device const float* logits [[buffer(0)]],
    device uint* topk_ids      [[buffer(1)]],
    device float* topk_w       [[buffer(2)]],
    constant MoeTopkParams& p  [[buffer(3)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint tiisg                 [[thread_index_in_simdgroup]]
) {
    if (tgid >= p.batch_m) return;
    device const float* rl = logits + ulong(tgid) * ulong(p.n_exp);
    threadgroup float probs[512];

    float lmax = -3.402823466e+38f;
    for (uint e = tiisg; e < p.n_exp; e += 32u) lmax = max(lmax, rl[e]);
    const float max_l = simd_max(lmax);

    float lsum = 0.0f;
    for (uint e = tiisg; e < p.n_exp; e += 32u) {
        const float v = exp(rl[e] - max_l);
        probs[e] = v;
        lsum += v;
    }
    const float sum_e = simd_sum(lsum);
    const float inv_s = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
    for (uint e = tiisg; e < p.n_exp; e += 32u) probs[e] *= inv_s;
    simdgroup_barrier(mem_flags::mem_threadgroup);

    float w_sum = 0.0f;
    uint  sel_id[16];
    float sel_wt[16];
    for (uint k = 0; k < p.top_k; ++k) {
        float bm = -2.0f;
        uint  bi = 0xFFFFFFFFu;
        for (uint e = tiisg; e < p.n_exp; e += 32u) {
            const float v = probs[e];
            if (v > bm || (v == bm && e < bi)) { bm = v; bi = e; }
        }
        const float gm = simd_max(bm);
        const uint  gi = simd_min((bm == gm) ? bi : 0xFFFFFFFFu);
        if (tiisg == 0) {
            sel_id[k] = gi;
            sel_wt[k] = gm;
            probs[gi] = -2.0f;
            w_sum += gm;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tiisg == 0) {
        const float inv_w = p.weight_scale / max(w_sum, 6.103515625e-5f);
        device uint*  oid = topk_ids + ulong(tgid) * ulong(p.top_k);
        device float* owt = topk_w   + ulong(tgid) * ulong(p.top_k);
        for (uint k = 0; k < p.top_k; ++k) {
            oid[k] = sel_id[k];
            owt[k] = sel_wt[k] * inv_w;
        }
    }
}

struct MoeGateUpParams {
    ulong wg_off; ulong wu_off;
    ulong wg_exp_stride; ulong wu_exp_stride;
    ulong wg_row_stride; ulong wu_row_stride;
    uint batch_m; uint top_k; uint e_ffn; uint h;
};
kernel void prt_moe_gate_up_swiglu(
    device const uchar* w_raw   [[buffer(0)]],
    device const float* x       [[buffer(1)]],
    device const uint* topk_ids [[buffer(2)]],
    device float* moe_act       [[buffer(3)]],
    constant MoeGateUpParams& p [[buffer(4)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint tiisg                  [[thread_index_in_simdgroup]]
) {
    const uint row0 = tgid.x * 2u, k = tgid.y, m = tgid.z;
    if (row0 >= p.e_ffn || k >= p.top_k || m >= p.batch_m) return;
    const bool has1 = (row0 + 1u) < p.e_ffn;
    const uint eid = topk_ids[ulong(m) * ulong(p.top_k) + ulong(k)];
    device const float* xm = x + ulong(m) * ulong(p.h);
    device const uchar* rg0 = w_raw + p.wg_off + ulong(eid) * p.wg_exp_stride + ulong(row0) * p.wg_row_stride;
    device const uchar* ru0 = w_raw + p.wu_off + ulong(eid) * p.wu_exp_stride + ulong(row0) * p.wu_row_stride;
    device const uchar* rg1 = has1 ? (rg0 + p.wg_row_stride) : rg0;
    device const uchar* ru1 = has1 ? (ru0 + p.wu_row_stride) : ru0;

    float g0, u0, g1, u1;
    if (W_TYPE == 2u && W_TYPE_B == 2u) {
        const uint nb = p.h >> 5, bl = tiisg >> 2, sl = tiisg & 3u, xs = sl * 4u;
        const ulong qs = 2ul + ulong(sl) * 4ul;
        float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
        for (uint b = bl; b < nb; b += 8u) {
            device const float* xb = xm + (b << 5) + xs;
            const float4 xl  = *reinterpret_cast<device const packed_float4*>(xb);
            const float4 xh  = *reinterpret_cast<device const packed_float4*>(xb + 16);
            const float4 xhs = xh * (1.0f / 16.0f);
            const float  sx  = -8.0f * ((xl.x + xl.y) + (xl.z + xl.w) + (xh.x + xh.y) + (xh.z + xh.w));
            const ulong boff = ulong(b) * 18ul;

            device const uchar* bg0 = rg0 + boff;
            const uchar4 qg0 = *reinterpret_cast<device const packed_uchar4*>(bg0 + qs);
            ag0 = fma(float(*reinterpret_cast<device const half*>(bg0)), dot(float4(qg0 & 0x0Fu), xl) + dot(float4(qg0 & 0xF0u), xhs) + sx, ag0);

            device const uchar* bu0 = ru0 + boff;
            const uchar4 qu0 = *reinterpret_cast<device const packed_uchar4*>(bu0 + qs);
            au0 = fma(float(*reinterpret_cast<device const half*>(bu0)), dot(float4(qu0 & 0x0Fu), xl) + dot(float4(qu0 & 0xF0u), xhs) + sx, au0);

            device const uchar* bg1 = rg1 + boff;
            const uchar4 qg1 = *reinterpret_cast<device const packed_uchar4*>(bg1 + qs);
            ag1 = fma(float(*reinterpret_cast<device const half*>(bg1)), dot(float4(qg1 & 0x0Fu), xl) + dot(float4(qg1 & 0xF0u), xhs) + sx, ag1);

            device const uchar* bu1 = ru1 + boff;
            const uchar4 qu1 = *reinterpret_cast<device const packed_uchar4*>(bu1 + qs);
            au1 = fma(float(*reinterpret_cast<device const half*>(bu1)), dot(float4(qu1 & 0x0Fu), xl) + dot(float4(qu1 & 0xF0u), xhs) + sx, au1);
        }
        g0 = simd_sum(ag0); u0 = simd_sum(au0);
        g1 = simd_sum(ag1); u1 = simd_sum(au1);
    } else {
        g0 = dot_row_typed(rg0, xm, p.h, W_TYPE, tiisg);
        u0 = dot_row_typed(ru0, xm, p.h, W_TYPE_B, tiisg);
        g1 = has1 ? dot_row_typed(rg1, xm, p.h, W_TYPE, tiisg) : 0.0f;
        u1 = has1 ? dot_row_typed(ru1, xm, p.h, W_TYPE_B, tiisg) : 0.0f;
    }
    if (tiisg == 0) {
        const ulong base_o = (ulong(m) * ulong(p.top_k) + ulong(k)) * ulong(p.e_ffn) + ulong(row0);
        moe_act[base_o] = (g0 / (1.0f + exp(-g0))) * u0;
        if (has1) moe_act[base_o + 1ul] = (g1 / (1.0f + exp(-g1))) * u1;
    }
}

struct MoeDownParams {
    ulong wd_off; ulong wd_exp_stride; ulong wd_row_stride;
    uint batch_m; uint top_k; uint e_ffn; uint h;
    uint has_shared; uint has_shared_gate; uint add_residual;
    float res_scale;
};
kernel void prt_moe_down_accum(
    device const uchar* w_raw   [[buffer(0)]],
    device const float* moe_act [[buffer(1)]],
    device const uint* topk_ids [[buffer(2)]],
    device const float* topk_w  [[buffer(3)]],
    device const float* sh_out  [[buffer(4)]],
    device const float* sh_gate [[buffer(5)]],
    device float* out           [[buffer(6)]],
    constant MoeDownParams& p   [[buffer(7)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint tiisg                  [[thread_index_in_simdgroup]]
) {
    const uint row0 = tgid.x * 2u, m = tgid.y;
    if (row0 >= p.h || m >= p.batch_m) return;
    const bool has1 = (row0 + 1u) < p.h;
    float acc0 = 0.0f, acc1 = 0.0f;

    if (W_TYPE == 2u || W_TYPE == 3u) {
        const uint nb = p.e_ffn >> 5, bl = tiisg >> 2, sl = tiisg & 3u, xs = sl * 4u;
        const ulong bsz = (W_TYPE == 2u) ? 18ul : 20ul;
        const ulong qs  = (W_TYPE == 2u ? 2ul : 4ul) + ulong(sl) * 4ul;
        for (uint k = 0; k < p.top_k; ++k) {
            const uint  eid = topk_ids[ulong(m) * ulong(p.top_k) + ulong(k)];
            const float wt  = topk_w[ulong(m) * ulong(p.top_k) + ulong(k)];
            device const float* ak = moe_act + (ulong(m) * ulong(p.top_k) + ulong(k)) * ulong(p.e_ffn);
            device const uchar* r0 = w_raw + p.wd_off + ulong(eid) * p.wd_exp_stride + ulong(row0) * p.wd_row_stride;
            device const uchar* r1 = has1 ? (r0 + p.wd_row_stride) : r0;
            float d0_loc = 0.0f, d1_loc = 0.0f;
            for (uint b = bl; b < nb; b += 8u) {
                device const float* xb = ak + (b << 5) + xs;
                const float4 xl  = *reinterpret_cast<device const packed_float4*>(xb);
                const float4 xh  = *reinterpret_cast<device const packed_float4*>(xb + 16);
                const float4 xhs = xh * (1.0f / 16.0f);
                const float  sx  = (xl.x + xl.y) + (xl.z + xl.w) + (xh.x + xh.y) + (xh.z + xh.w);
                const ulong boff = ulong(b) * bsz;
                device const uchar* b0 = r0 + boff;
                const uchar4 q0 = *reinterpret_cast<device const packed_uchar4*>(b0 + qs);
                const float s0 = float(*reinterpret_cast<device const half*>(b0));
                device const uchar* b1 = r1 + boff;
                const uchar4 q1 = *reinterpret_cast<device const packed_uchar4*>(b1 + qs);
                const float s1 = float(*reinterpret_cast<device const half*>(b1));
                if (W_TYPE == 2u) {
                    const float m8 = -8.0f * sx;
                    d0_loc = fma(s0, dot(float4(q0 & 0x0Fu), xl) + dot(float4(q0 & 0xF0u), xhs) + m8, d0_loc);
                    d1_loc = fma(s1, dot(float4(q1 & 0x0Fu), xl) + dot(float4(q1 & 0xF0u), xhs) + m8, d1_loc);
                } else {
                    const float mm0 = float(*reinterpret_cast<device const half*>(b0 + 2ul));
                    const float mm1 = float(*reinterpret_cast<device const half*>(b1 + 2ul));
                    d0_loc = fma(s0, dot(float4(q0 & 0x0Fu), xl) + dot(float4(q0 & 0xF0u), xhs), fma(mm0, sx, d0_loc));
                    d1_loc = fma(s1, dot(float4(q1 & 0x0Fu), xl) + dot(float4(q1 & 0xF0u), xhs), fma(mm1, sx, d1_loc));
                }
            }
            acc0 = fma(wt, simd_sum(d0_loc), acc0);
            acc1 = fma(wt, simd_sum(d1_loc), acc1);
        }
    } else {
        for (uint k = 0; k < p.top_k; ++k) {
            const uint  eid = topk_ids[ulong(m) * ulong(p.top_k) + ulong(k)];
            const float wt  = topk_w[ulong(m) * ulong(p.top_k) + ulong(k)];
            device const float* ak = moe_act + (ulong(m) * ulong(p.top_k) + ulong(k)) * ulong(p.e_ffn);
            device const uchar* r0 = w_raw + p.wd_off + ulong(eid) * p.wd_exp_stride + ulong(row0) * p.wd_row_stride;
            acc0 = fma(wt, dot_row_typed(r0, ak, p.e_ffn, W_TYPE, tiisg), acc0);
            if (has1) acc1 = fma(wt, dot_row_typed(r0 + p.wd_row_stride, ak, p.e_ffn, W_TYPE, tiisg), acc1);
        }
    }
    if (tiisg == 0) {
        const ulong idx0 = ulong(m) * ulong(p.h) + ulong(row0);
        const float sc = (p.has_shared != 0u)
            ? ((p.has_shared_gate != 0u) ? (1.0f / (1.0f + exp(-sh_gate[m]))) : 1.0f) : 0.0f;
        if (p.has_shared != 0u) {
            acc0 = fma(sc, sh_out[idx0], acc0);
            if (has1) acc1 = fma(sc, sh_out[idx0 + 1ul], acc1);
        }
        if (p.add_residual != 0u) {
            out[idx0] = fma(acc0, p.res_scale, out[idx0]);
            if (has1) out[idx0 + 1ul] = fma(acc1, p.res_scale, out[idx0 + 1ul]);
        } else {
            out[idx0] = acc0 * p.res_scale;
            if (has1) out[idx0 + 1ul] = acc1 * p.res_scale;
        }
    }
}

struct HcInitParams { uint batch_m; uint hc; uint h; };
kernel void prt_hc_init(
    device const float* x  [[buffer(0)]],
    device float* res_hc   [[buffer(1)]],
    constant HcInitParams& p [[buffer(2)]],
    uint gid               [[thread_position_in_grid]]
) {
    if (gid >= p.batch_m * p.hc * p.h) return;
    const uint d = gid % p.h;
    const uint m = gid / (p.hc * p.h);
    res_hc[gid] = x[ulong(m) * ulong(p.h) + ulong(d)];
}

struct HcNormParams { ulong w_off; uint batch_m; uint hc; uint h; float eps; };
kernel void prt_hc_norm(
    device const float* x     [[buffer(0)]],
    device const uchar* w_raw [[buffer(1)]],
    device float* y           [[buffer(2)]],
    constant HcNormParams& p  [[buffer(3)]],
    uint3 tgid                [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]],
    uint tiisg                [[thread_index_in_simdgroup]],
    uint sgitg                [[simdgroup_index_in_threadgroup]]
) {
    const uint s = tgid.x, m = tgid.y;
    if (s >= p.hc || m >= p.batch_m) return;
    const ulong off = (ulong(m) * ulong(p.hc) + ulong(s)) * ulong(p.h);
    device const float* xr = x + off;
    device float* yr       = y + off;
    device const float* wr = reinterpret_cast<device const float*>(w_raw + p.w_off) + ulong(s) * ulong(p.h);

    float ss = 0.0f;
    for (uint i = tid; i < p.h; i += 128u) { float v = xr[i]; ss = fma(v, v, ss); }
    ss = simd_sum(ss);
    threadgroup float sbuf[4];
    if (tiisg == 0) sbuf[sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt(((sbuf[0] + sbuf[1]) + (sbuf[2] + sbuf[3])) / float(p.h) + p.eps);
    for (uint i = tid; i < p.h; i += 128u) yr[i] = xr[i] * inv * wr[i];
}

struct HcSplitSiluParams { uint batch_m; uint hc_lr; uint hc; uint has_inj; };
kernel void prt_hc_split_silu(
    device const float* raw [[buffer(0)]],
    device float* lo        [[buffer(1)]],
    device float* inj       [[buffer(2)]],
    constant HcSplitSiluParams& p [[buffer(3)]],
    uint gid                [[thread_position_in_grid]]
) {
    const uint stride = p.hc_lr + (p.has_inj != 0u ? p.hc : 0u);
    if (gid >= p.batch_m * stride) return;
    const uint m = gid / stride;
    const uint c = gid % stride;
    const float v = raw[gid];
    if (c < p.hc_lr) {
        lo[ulong(m) * ulong(p.hc_lr) + ulong(c)] = v / (1.0f + exp(-v));
    } else if (p.has_inj != 0u) {
        inj[ulong(m) * ulong(p.hc) + ulong(c - p.hc_lr)] = v;
    }
}

struct HcGateCollapseParams { uint batch_m; uint hc; uint h; float inv_hc; };
kernel void prt_hc_gate_collapse(
    device const float* hc_xn   [[buffer(0)]],
    device const float* hc_gate [[buffer(1)]],
    device float* out_mixed     [[buffer(2)]],
    constant HcGateCollapseParams& p [[buffer(3)]],
    uint gid                    [[thread_position_in_grid]]
) {
    if (gid >= p.batch_m * p.h) return;
    const uint m = gid / p.h;
    const uint d = gid % p.h;
    float acc = 0.0f;
    for (uint s = 0; s < p.hc; ++s) {
        const ulong idx = (ulong(m) * ulong(p.hc) + ulong(s)) * ulong(p.h) + ulong(d);
        acc += hc_xn[idx] / (1.0f + exp(-hc_gate[idx]));
    }
    out_mixed[gid] = acc * p.inv_hc;
}

struct HcCombineParams { uint batch_m; uint hc; uint h; uint inj_stride; uint inj_col_off; };
kernel void prt_hc_combine(
    device float* res_hc        [[buffer(0)]],
    device const float* blk_out [[buffer(1)]],
    device const float* inj     [[buffer(2)]],
    constant HcCombineParams& p [[buffer(3)]],
    uint gid                    [[thread_position_in_grid]]
) {
    if (gid >= p.batch_m * p.hc * p.h) return;
    const uint d   = gid % p.h;
    const uint tmp = gid / p.h;
    const uint s   = tmp % p.hc;
    const uint m   = tmp / p.hc;
    const float w  = 2.0f / (1.0f + exp(-inj[ulong(m) * ulong(p.inj_stride) + ulong(p.inj_col_off + s)]));
    res_hc[gid] = fma(w, blk_out[ulong(m) * ulong(p.h) + ulong(d)], res_hc[gid]);
}

// FUSED Qwen4 HC SiLU(hc_lo_raw) + W_up(Q4_0) + Sigmoid-Gate Collapse (saves 160 barriers + 5MB DRAM/tok!)
struct HcUpCollapseParams {
    ulong wu_off;
    uint batch_m; uint hc; uint h; uint hc_lr; uint raw_stride;
    float inv_hc;
};
kernel void prt_hc_silu_up_collapse_q4_0(
    device const uchar* w_raw     [[buffer(0)]],
    device const float* hc_lo_raw [[buffer(1)]],
    device const float* hc_xn     [[buffer(2)]],
    device float* out_mixed       [[buffer(3)]],
    constant HcUpCollapseParams& p [[buffer(4)]],
    uint3 tgid                    [[threadgroup_position_in_grid]],
    uint tiisg                    [[thread_index_in_simdgroup]]
) {
    const uint d = tgid.x, m = tgid.y;
    if (d >= p.h || m >= p.batch_m) return;
    const uint nb = p.hc_lr >> 5;
    const ulong rstride = ulong(nb) * 18ul;
    const uint bl = tiisg >> 2, sl = tiisg & 3u, xs = sl * 4u;
    const ulong qs = 2ul + ulong(sl) * 4ul;
    device const float* xm = hc_lo_raw + ulong(m) * ulong(p.raw_stride);
    device const uchar* wb = w_raw + p.wu_off;

    if (nb == 8u) {
        const uint off_l = (bl << 5) + xs;
        float4 xl = *reinterpret_cast<device const packed_float4*>(xm + off_l);
        float4 xh = *reinterpret_cast<device const packed_float4*>(xm + off_l + 16u);
        xl = xl / (1.0f + exp(-xl));
        xh = xh / (1.0f + exp(-xh));
        const float4 xhs = xh * (1.0f / 16.0f);
        const float  sx  = -8.0f * ((xl.x + xl.y) + (xl.z + xl.w) + (xh.x + xh.y) + (xh.z + xh.w));
        const ulong boff = ulong(bl) * 18ul;
        float mixed = 0.0f;
        for (uint s = 0; s < p.hc; ++s) {
            device const uchar* rp = wb + ulong(s * p.h + d) * rstride + boff;
            const uchar4 q = *reinterpret_cast<device const packed_uchar4*>(rp + qs);
            const float acc = float(*reinterpret_cast<device const half*>(rp)) *
                              (dot(float4(q & 0x0Fu), xl) + dot(float4(q & 0xF0u), xhs) + sx);
            const float g = simd_sum(acc);
            if (tiisg == 0) {
                mixed += hc_xn[(ulong(m) * ulong(p.hc) + ulong(s)) * ulong(p.h) + ulong(d)] / (1.0f + exp(-g));
            }
        }
        if (tiisg == 0) out_mixed[ulong(m) * ulong(p.h) + ulong(d)] = mixed * p.inv_hc;
        return;
    }

    float mixed = 0.0f;
    for (uint s = 0; s < p.hc; ++s) {
        device const uchar* base = wb + ulong(s * p.h + d) * rstride;
        float acc = 0.0f;
        for (uint b = bl; b < nb; b += 8u) {
            const uint off_l = (b << 5) + xs;
            float4 xl = *reinterpret_cast<device const packed_float4*>(xm + off_l);
            float4 xh = *reinterpret_cast<device const packed_float4*>(xm + off_l + 16u);
            xl = xl / (1.0f + exp(-xl));
            xh = xh / (1.0f + exp(-xh));
            const float4 xhs = xh * (1.0f / 16.0f);
            const float  sx  = -8.0f * ((xl.x + xl.y) + (xl.z + xl.w) + (xh.x + xh.y) + (xh.z + xh.w));
            device const uchar* rp = base + ulong(b) * 18ul;
            const uchar4 q = *reinterpret_cast<device const packed_uchar4*>(rp + qs);
            acc = fma(float(*reinterpret_cast<device const half*>(rp)),
                      dot(float4(q & 0x0Fu), xl) + dot(float4(q & 0xF0u), xhs) + sx, acc);
        }
        const float g = simd_sum(acc);
        if (tiisg == 0) {
            mixed += hc_xn[(ulong(m) * ulong(p.hc) + ulong(s)) * ulong(p.h) + ulong(d)] / (1.0f + exp(-g));
        }
    }
    if (tiisg == 0) out_mixed[ulong(m) * ulong(p.h) + ulong(d)] = mixed * p.inv_hc;
}

struct PleGateParams { uint batch_m; uint hc; uint h; float inv_sqrt_h; };
kernel void prt_ple_gate(
    device const float* ple_k [[buffer(0)]],
    device const float* ple_q [[buffer(1)]],
    device const float* ple_v [[buffer(2)]],
    device float* ple_gv      [[buffer(3)]],
    constant PleGateParams& p [[buffer(4)]],
    uint3 tgid                [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]],
    uint tiisg                [[thread_index_in_simdgroup]],
    uint sgitg                [[simdgroup_index_in_threadgroup]]
) {
    const uint s = tgid.x, m = tgid.y;
    if (s >= p.hc || m >= p.batch_m) return;
    const ulong off = (ulong(m) * ulong(p.hc) + ulong(s)) * ulong(p.h);
    device const float* ks = ple_k + off;
    device const float* qs = ple_q + off;
    float dp = 0.0f;
    for (uint i = tid; i < p.h; i += 128u) dp = fma(ks[i], qs[i], dp);
    dp = simd_sum(dp);
    threadgroup float sbuf[4];
    if (tiisg == 0) sbuf[sgitg] = dp;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float sv  = ((sbuf[0] + sbuf[1]) + (sbuf[2] + sbuf[3])) * p.inv_sqrt_h;
    const float mag = sqrt(max(fabs(sv), 1e-6f));
    const float sgn = (sv > 0.0f) ? 1.0f : ((sv < 0.0f) ? -1.0f : 0.0f);
    const float gate = 1.0f / (1.0f + exp(-(sgn * mag)));
    device const float* vm = ple_v + ulong(m) * ulong(p.h);
    device float* gvs = ple_gv + off;
    for (uint i = tid; i < p.h; i += 128u) gvs[i] = vm[i] * gate;
}

struct PleConvParams {
    ulong cw_off;
    uint batch_m; uint hc_dim; uint kern; uint dil; uint hist; uint cw_is_f16; uint save_step0;
};
kernel void prt_ple_dilated_conv_add(
    device const float* ple_cn [[buffer(0)]],
    device const float* ple_gv [[buffer(1)]],
    device const uchar* w_raw  [[buffer(2)]],
    device float* ple_state    [[buffer(3)]],
    device float* res_hc       [[buffer(4)]],
    constant PleConvParams& p  [[buffer(5)]],
    device float* ple_snap     [[buffer(6)]],
    uint c                     [[thread_position_in_grid]]
) {
    if (c >= p.hc_dim) return;
    float wc[8];
    if (p.cw_is_f16 != 0u) {
        device const half* wh = reinterpret_cast<device const half*>(w_raw + p.cw_off) + ulong(c) * ulong(p.kern);
        for (uint k = 0; k < p.kern; ++k) wc[k] = float(wh[k]);
    } else {
        device const float* wf = reinterpret_cast<device const float*>(w_raw + p.cw_off) + ulong(c) * ulong(p.kern);
        for (uint k = 0; k < p.kern; ++k) wc[k] = wf[k];
    }
    float hs[16];
    for (uint k = 0; k < p.hist; ++k) hs[k] = ple_state[ulong(k) * ulong(p.hc_dim) + ulong(c)];

    for (uint t = 0; t < p.batch_m; ++t) {
        const ulong idx = ulong(t) * ulong(p.hc_dim) + ulong(c);
        const float nt = ple_cn[idx];
        float acc = wc[p.kern - 1u] * nt;
        for (uint k = 0; k + 1u < p.kern; ++k) {
            const uint tap = p.hist - (p.kern - 1u - k) * p.dil;
            acc = fma(wc[k], hs[tap], acc);
        }
        const float co = acc / (1.0f + exp(-acc));
        res_hc[idx] += ple_gv[idx] + co;
        if (p.hist > 0u) {
            for (uint k = 0; k + 1u < p.hist; ++k) hs[k] = hs[k + 1u];
            hs[p.hist - 1u] = nt;
        }
        if (p.save_step0 != 0u && t == 0u) {
            for (uint k = 0; k < p.hist; ++k) ple_snap[ulong(k) * ulong(p.hc_dim) + ulong(c)] = hs[k];
        }
    }
    for (uint k = 0; k < p.hist; ++k) ple_state[ulong(k) * ulong(p.hc_dim) + ulong(c)] = hs[k];
}

// ============================================================================
// 3C. QWEN4 QSA 32K SPARSE ATTENTION & NATIVE BLK.40 MTP KERNELS
// ============================================================================

struct QsaKrawParams { ulong raw_layer_off; uint batch_m; uint start_pos; uint idx_dim; };
kernel void prt_qsa_kraw_store(
    device const float* k_raw [[buffer(0)]],
    device uchar* qsa_mmap    [[buffer(1)]],
    constant QsaKrawParams& p [[buffer(2)]],
    uint gid                  [[thread_position_in_grid]]
) {
    if (gid >= p.batch_m * p.idx_dim) return;
    const uint m = gid / p.idx_dim;
    const uint d = gid % p.idx_dim;
    device float* dst = reinterpret_cast<device float*>(qsa_mmap + p.raw_layer_off);
    dst[ulong(p.start_pos + m) * ulong(p.idx_dim) + ulong(d)] = k_raw[gid];
}

struct QsaKpoolParams {
    ulong raw_layer_off; ulong pool_layer_off; ulong kn_off;
    uint p_first; uint n_new; uint kpool; uint idx_dim; uint rope_dims;
    int  rope_delta;
    float theta; float eps;
};
kernel void prt_qsa_kpool_build(
    device uchar* qsa_mmap     [[buffer(0)]],
    device const uchar* w_raw  [[buffer(1)]],
    constant QsaKpoolParams& p [[buffer(2)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint tiisg                 [[thread_index_in_simdgroup]]
) {
    if (tgid >= p.n_new) return;
    const uint pid = p.p_first + tgid;
    device const float* kraw = reinterpret_cast<device const float*>(qsa_mmap + p.raw_layer_off);
    device float* kpool_out  = reinterpret_cast<device float*>(qsa_mmap + p.pool_layer_off) + ulong(pid) * ulong(p.idx_dim);
    device const float* knw  = reinterpret_cast<device const float*>(w_raw + p.kn_off);
    threadgroup float kbuf[256];
    const float inv_kp = 1.0f / float(p.kpool);
    float ss = 0.0f;
    for (uint i = tiisg; i < p.idx_dim; i += 32u) {
        float s = 0.0f;
        for (uint k = 0; k < p.kpool; ++k) s += kraw[ulong(pid * p.kpool + k) * ulong(p.idx_dim) + ulong(i)];
        const float v = s * inv_kp;
        kbuf[i] = v;
        ss = fma(v, v, ss);
    }
    const float inv = rsqrt(simd_sum(ss) / float(p.idx_dim) + p.eps);
    for (uint i = tiisg; i < p.idx_dim; i += 32u) kbuf[i] *= inv * knw[i];
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const uint half_rot = p.rope_dims >> 1;
    const float pos = float(int(pid * p.kpool) + p.rope_delta);
    for (uint i = tiisg; i < half_rot; i += 32u) {
        const float ang = pos * pow(p.theta, -2.0f * float(i) / float(p.rope_dims));
        const float c = cos(ang), sn = sin(ang);
        const float x0 = kbuf[i], x1 = kbuf[i + half_rot];
        kbuf[i]            = x0 * c - x1 * sn;
        kbuf[i + half_rot] = x0 * sn + x1 * c;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tiisg; i < p.idx_dim; i += 32u) kpool_out[i] = kbuf[i];
}

struct QsaQnormParams {
    ulong qn_off;
    uint batch_m; uint idx_nh; uint idx_dim; uint rope_dims; uint rope_base;
    float theta; float eps;
};
kernel void prt_qsa_qnorm_rope(
    device float* q_idx        [[buffer(0)]],
    device const uchar* w_raw  [[buffer(1)]],
    constant QsaQnormParams& p [[buffer(2)]],
    uint3 tgid                 [[threadgroup_position_in_grid]],
    uint tiisg                 [[thread_index_in_simdgroup]]
) {
    const uint ih = tgid.x, m = tgid.y;
    if (ih >= p.idx_nh || m >= p.batch_m) return;
    device float* qh = q_idx + (ulong(m) * ulong(p.idx_nh) + ulong(ih)) * ulong(p.idx_dim);
    device const float* qnw = reinterpret_cast<device const float*>(w_raw + p.qn_off);
    threadgroup float qbuf[256];
    float ss = 0.0f;
    for (uint i = tiisg; i < p.idx_dim; i += 32u) {
        const float v = qh[i];
        qbuf[i] = v;
        ss = fma(v, v, ss);
    }
    const float inv = rsqrt(simd_sum(ss) / float(p.idx_dim) + p.eps);
    for (uint i = tiisg; i < p.idx_dim; i += 32u) qbuf[i] *= inv * qnw[i];
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const uint half_rot = p.rope_dims >> 1;
    const float pos = float(p.rope_base + m);
    for (uint i = tiisg; i < half_rot; i += 32u) {
        const float ang = pos * pow(p.theta, -2.0f * float(i) / float(p.rope_dims));
        const float c = cos(ang), sn = sin(ang);
        const float x0 = qbuf[i], x1 = qbuf[i + half_rot];
        qbuf[i]            = x0 * c - x1 * sn;
        qbuf[i + half_rot] = x0 * sn + x1 * c;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tiisg; i < p.idx_dim; i += 32u) qh[i] = qbuf[i];
}

struct QsaTopkParams {
    ulong pool_layer_off;
    uint batch_m; uint start_pos; uint idx_nh; uint idx_dim; uint kpool; uint n_top_pool; uint max_pools;
    float inv_sqrt_dim;
};
kernel void prt_qsa_score_topk(
    device const float* q_idx   [[buffer(0)]],
    device const uchar* qsa_mmap [[buffer(1)]],
    device uint* scores_all     [[buffer(2)]],
    device uint* sel_pools      [[buffer(3)]],
    device uint* sel_count      [[buffer(4)]],
    constant QsaTopkParams& p   [[buffer(5)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint tiisg                  [[thread_index_in_simdgroup]],
    uint sgitg                  [[simdgroup_index_in_threadgroup]]
) {
    const uint m = tgid;
    if (m >= p.batch_m) return;
    const uint causal_len = p.start_pos + m + 1u;
    const uint n_pool     = causal_len / p.kpool;
    if (n_pool <= p.n_top_pool) {
        if (tid == 0) sel_count[m] = 0u;
        return;
    }

    device const float* kpool_l = reinterpret_cast<device const float*>(qsa_mmap + p.pool_layer_off);
    device uint* scores_m       = scores_all + ulong(m) * ulong(p.max_pools);
    threadgroup float qs[1024];
    const uint q_tot = p.idx_nh * p.idx_dim;
    device const float* qm = q_idx + ulong(m) * ulong(q_tot);
    for (uint i = tid; i < q_tot; i += 256u) qs[i] = qm[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase A: Coalesced 8-SG pool scoring
    const uint n_vec = p.idx_dim >> 5;
    for (uint pid = sgitg; pid < n_pool; pid += 8u) {
        device const float* kp = kpool_l + ulong(pid) * ulong(p.idx_dim);
        float kv[8];
        for (uint c = 0; c < n_vec; ++c) kv[c] = kp[c * 32u + tiisg];
        float sc = 0.0f;
        for (uint ih = 0; ih < p.idx_nh; ++ih) {
            float dl = 0.0f;
            const uint qb = ih * p.idx_dim;
            for (uint c = 0; c < n_vec; ++c) dl = fma(qs[qb + c * 32u + tiisg], kv[c], dl);
            sc += max(0.0f, simd_sum(dl));
        }
        if (tiisg == 0) {
            const float v = sc * p.inv_sqrt_dim;
            scores_m[pid] = (v > 0.0f) ? as_type<uint>(v) : 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    // Phase B: Exact 4-pass 256-bin MSB Radix Top-K select
    threadgroup atomic_uint hist[256];
    threadgroup uint s_match;
    threadgroup uint s_mask;
    threadgroup uint s_rem;
    if (tid == 0) { s_match = 0u; s_mask = 0u; s_rem = p.n_top_pool; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int shift = 24; shift >= 0; shift -= 8) {
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint cmask = s_mask, cmatch = s_match;
        for (uint k = tid; k < n_pool; k += 256u) {
            const uint bv = scores_m[k];
            if ((bv & cmask) == cmatch) {
                atomic_fetch_add_explicit(&hist[(bv >> uint(shift)) & 0xFFu], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            uint acc = 0u;
            uint b_cut = 0u;
            for (int b = 255; b >= 0; --b) {
                const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                if (acc + c >= s_rem) { b_cut = uint(b); break; }
                acc += c;
            }
            s_rem  -= acc;
            s_match |= (b_cut << uint(shift));
            s_mask  |= (0xFFu << uint(shift));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Phase C: Deterministic ascending-index emission matching CPU tie-breaking
    const uint threshold = s_match;
    const uint eq_budget = s_rem;
    threadgroup uint sg_eq_sum[8];
    threadgroup uint sg_tk_sum[8];
    uint eq_taken  = 0u;
    uint out_taken = 0u;
    device uint* sel_m = sel_pools + ulong(m) * ulong(p.n_top_pool);
    for (uint c0 = 0u; c0 < n_pool; c0 += 256u) {
        const uint pidx  = c0 + tid;
        const uint bv    = (pidx < n_pool) ? scores_m[pidx] : 0u;
        const bool is_gt = (pidx < n_pool) && (bv > threshold);
        const bool is_eq = (pidx < n_pool) && (bv == threshold);
        const uint eq_u  = is_eq ? 1u : 0u;
        const uint eq_sg_rank = simd_prefix_exclusive_sum(eq_u);
        const uint eq_sg_tot  = simd_sum(eq_u);
        if (tiisg == 0) sg_eq_sum[sgitg] = eq_sg_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint eq_sg_base = 0u, chunk_eq_tot = 0u;
        for (uint k = 0u; k < 8u; ++k) {
            if (k < sgitg) eq_sg_base += sg_eq_sum[k];
            chunk_eq_tot += sg_eq_sum[k];
        }
        const bool take = is_gt || (is_eq && (eq_taken + eq_sg_base + eq_sg_rank < eq_budget));
        const uint tk_u = take ? 1u : 0u;
        const uint tk_sg_rank = simd_prefix_exclusive_sum(tk_u);
        const uint tk_sg_tot  = simd_sum(tk_u);
        if (tiisg == 0) sg_tk_sum[sgitg] = tk_sg_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint tk_sg_base = 0u, chunk_tk_tot = 0u;
        for (uint k = 0u; k < 8u; ++k) {
            if (k < sgitg) tk_sg_base += sg_tk_sum[k];
            chunk_tk_tot += sg_tk_sum[k];
        }
        if (take && (out_taken + tk_sg_base + tk_sg_rank) < p.n_top_pool) {
            sel_m[out_taken + tk_sg_base + tk_sg_rank] = pidx;
        }
        eq_taken  += chunk_eq_tot;
        out_taken += chunk_tk_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) sel_count[m] = p.n_top_pool;
}

struct GqaQsaParams {
    ulong k_layer_off;
    ulong v_layer_off;
    uint  batch_m;
    uint  start_pos;
    uint  n_heads;
    uint  n_kv_heads;
    uint  head_dim;
    uint  is_q4;
    uint  kpool;
    uint  n_top_pool;
    float scale;
};
kernel void prt_gqa_attn_qsa(
    device const float* q_buf     [[buffer(0)]],
    device const uchar* kv_mmap   [[buffer(1)]],
    device const uint*  sel_pools [[buffer(2)]],
    device const uint*  sel_count [[buffer(3)]],
    device float* attn_out        [[buffer(4)]],
    constant GqaQsaParams& p      [[buffer(5)]],
    threadgroup float* sg_acc     [[threadgroup(0)]],
    uint3 tgid                    [[threadgroup_position_in_grid]],
    uint tiisg                    [[thread_index_in_simdgroup]],
    uint sgitg                    [[simdgroup_index_in_threadgroup]]
) {
    const uint h = tgid.x;
    const uint m = tgid.y;
    if (h >= p.n_heads || m >= p.batch_m) return;

    const uint causal_len  = p.start_pos + m + 1u;
    const uint n_sel       = sel_count[m];
    const uint tail_start  = (causal_len / p.kpool) * p.kpool;
    const uint total_cells = (n_sel == 0u) ? causal_len : (n_sel * p.kpool + (causal_len - tail_start));
    device const uint* sel_m = sel_pools + ulong(m) * ulong(p.n_top_pool);

    const uint kv_h   = h / (p.n_heads / p.n_kv_heads);
    const uint hd     = (ATTN_HD > 0u) ? ATTN_HD : p.head_dim;
    const uint bph    = hd >> 5;
    constexpr float kLog2E = 1.4426950408889634f;

    device const float* qh = q_buf + (ulong(m) * ulong(p.n_heads) + ulong(h)) * ulong(hd);
    float q_reg[8];
    float acc[8];
    for (uint c = 0; c < bph; ++c) {
        q_reg[c] = qh[c * 32u + tiisg] * p.scale;
        acc[c]   = 0.0f;
    }

    device const uchar* kl = kv_mmap + p.k_layer_off;
    device const uchar* vl = kv_mmap + p.v_layer_off;
    float m_i = -1e30f;
    float l_i = 0.0f;
    const uint pooled_cells = n_sel * p.kpool;

    if (p.is_q4 != 0u) {
        const uint q_idx = 2u + (tiisg & 15u);
        const bool is_lo = (tiisg < 16u);
        for (uint idx = sgitg; idx < total_cells; idx += 8u) {
            const uint pos = (n_sel == 0u) ? idx
                : ((idx < pooled_cells) ? (sel_m[idx / p.kpool] * p.kpool + (idx % p.kpool)) : (tail_start + (idx - pooled_cells)));
            const ulong base_blk = (ulong(pos) * ulong(p.n_kv_heads) + ulong(kv_h)) * ulong(bph);
            float dot_local = 0.0f;
            for (uint c = 0; c < bph; ++c) {
                device const uchar* kb = kl + (base_blk + ulong(c)) * 18ul;
                const float dk = float(*reinterpret_cast<device const half*>(kb));
                const uchar qb = kb[q_idx];
                dot_local = fma(q_reg[c], dk * (float(is_lo ? (qb & 0xFu) : (qb >> 4)) - 8.0f), dot_local);
            }
            const float score = simd_sum(dot_local);
            const float m_new = max(m_i, score);
            const float alpha = fast::exp2((m_i - m_new) * kLog2E);
            const float w     = fast::exp2((score - m_new) * kLog2E);
            l_i = fma(l_i, alpha, w);
            m_i = m_new;
            for (uint c = 0; c < bph; ++c) {
                device const uchar* vb = vl + (base_blk + ulong(c)) * 18ul;
                const float dv = float(*reinterpret_cast<device const half*>(vb));
                const uchar qb = vb[q_idx];
                acc[c] = fma(acc[c], alpha, w * dv * (float(is_lo ? (qb & 0xFu) : (qb >> 4)) - 8.0f));
            }
        }
    } else {
        for (uint idx = sgitg; idx < total_cells; idx += 8u) {
            const uint pos = (n_sel == 0u) ? idx
                : ((idx < pooled_cells) ? (sel_m[idx / p.kpool] * p.kpool + (idx % p.kpool)) : (tail_start + (idx - pooled_cells)));
            const ulong base_blk = (ulong(pos) * ulong(p.n_kv_heads) + ulong(kv_h)) * ulong(bph);
            float dot_local = 0.0f;
            for (uint c = 0; c < bph; ++c) {
                device const uchar* kb = kl + (base_blk + ulong(c)) * 34ul;
                const float dk = float(*reinterpret_cast<device const half*>(kb));
                dot_local = fma(q_reg[c], dk * float(as_type<char>(kb[2u + tiisg])), dot_local);
            }
            const float score = simd_sum(dot_local);
            const float m_new = max(m_i, score);
            const float alpha = fast::exp2((m_i - m_new) * kLog2E);
            const float w     = fast::exp2((score - m_new) * kLog2E);
            l_i = fma(l_i, alpha, w);
            m_i = m_new;
            for (uint c = 0; c < bph; ++c) {
                device const uchar* vb = vl + (base_blk + ulong(c)) * 34ul;
                const float dv = float(*reinterpret_cast<device const half*>(vb));
                acc[c] = fma(acc[c], alpha, w * dv * float(as_type<char>(vb[2u + tiisg])));
            }
        }
    }

    threadgroup float sg_m[8];
    threadgroup float sg_l[8];
    if (tiisg == 0) { sg_m[sgitg] = m_i; sg_l[sgitg] = l_i; }
    for (uint c = 0; c < bph; ++c) sg_acc[sgitg * hd + c * 32u + tiisg] = acc[c];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0) {
        float gm = sg_m[0];
        for (uint k = 1u; k < 8u; ++k) gm = max(gm, sg_m[k]);
        float w_sg[8];
        float sum_l = 0.0f;
        for (uint k = 0u; k < 8u; ++k) {
            w_sg[k] = (sg_l[k] > 0.0f) ? fast::exp2((sg_m[k] - gm) * kLog2E) : 0.0f;
            sum_l = fma(w_sg[k], sg_l[k], sum_l);
        }
        const float inv_l = 1.0f / max(1e-30f, sum_l);
        device float* out_h = attn_out + (ulong(m) * ulong(p.n_heads) + ulong(h)) * ulong(hd);
        for (uint c = 0; c < bph; ++c) {
            const uint idx = c * 32u + tiisg;
            float sum_v = 0.0f;
            for (uint k = 0u; k < 8u; ++k) sum_v = fma(w_sg[k], sg_acc[k * hd + idx], sum_v);
            out_h[idx] = sum_v * inv_l;
        }
    }
}

struct MtpEhParams { ulong enorm_off; ulong hnorm_off; uint batch_m; uint hc; uint h; float eps; };
kernel void prt_mtp_enorm_hnorm_concat(
    device const float* tok_emb [[buffer(0)]],
    device const float* h_in    [[buffer(1)]],
    device const uchar* w_raw   [[buffer(2)]],
    device float* eh_in         [[buffer(3)]],
    constant MtpEhParams& p     [[buffer(4)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint tiisg                  [[thread_index_in_simdgroup]],
    uint sgitg                  [[simdgroup_index_in_threadgroup]]
) {
    const uint m = tgid;
    if (m >= p.batch_m) return;
    const uint hc_dim = p.hc * p.h;
    device const float* em = tok_emb + ulong(m) * ulong(p.h);
    device const float* hm = h_in    + ulong(m) * ulong(hc_dim);
    device const float* ew = reinterpret_cast<device const float*>(w_raw + p.enorm_off);
    device const float* hw = reinterpret_cast<device const float*>(w_raw + p.hnorm_off);

    float sse = 0.0f;
    for (uint i = tid; i < p.h; i += 256u) { const float v = em[i]; sse = fma(v, v, sse); }
    sse = simd_sum(sse);
    float ssh = 0.0f;
    for (uint i = tid; i < hc_dim; i += 256u) { const float v = hm[i]; ssh = fma(v, v, ssh); }
    ssh = simd_sum(ssh);

    threadgroup float sbe[8];
    threadgroup float sbh[8];
    if (tiisg == 0) { sbe[sgitg] = sse; sbh[sgitg] = ssh; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_e = 0.0f, tot_h = 0.0f;
    for (uint k = 0; k < 8u; ++k) { tot_e += sbe[k]; tot_h += sbh[k]; }
    const float inv_e = rsqrt(tot_e / float(p.h)      + p.eps);
    const float inv_h = rsqrt(tot_h / float(hc_dim)   + p.eps);

    for (uint s = 0; s < p.hc; ++s) {
        device float* dst = eh_in + (ulong(m) * ulong(p.hc) + ulong(s)) * ulong(2u * p.h);
        const ulong soff = ulong(s) * ulong(p.h);
        for (uint i = tid; i < p.h; i += 256u) {
            dst[i]       = em[i]        * inv_e * ew[i];
            dst[p.h + i] = hm[soff + i] * inv_h * hw[soff + i];
        }
    }
}

// ============================================================================
// 4. FUSED ZERO-COPY CAMERA PREPROCESS KERNEL (NV12 / RGBA / BGRA / RGB)
// ============================================================================

struct PreprocessParams {
    uint  src_w, src_h, src_stride, uv_stride;
    uint  dst_w, dst_h, format;
    float mean_r, mean_g, mean_b;
    float inv_std_r, inv_std_g, inv_std_b;
};

inline float3 fetch_rgb01_msl(device const uchar* p0, device const uchar* p1, constant PreprocessParams& p, uint sx, uint sy) {
    sx = min(sx, p.src_w - 1u); sy = min(sy, p.src_h - 1u);
    if (p.format == 3u) {
        const float y = float(p0[ulong(sy) * p.src_stride + sx]);
        const uint uv_x = sx & ~1u; const uint uv_y = sy >> 1;
        const float u = float(p1[ulong(uv_y) * p.uv_stride + uv_x]) - 128.0f;
        const float v = float(p1[ulong(uv_y) * p.uv_stride + uv_x + 1u]) - 128.0f;
        return clamp(float3((y + 1.402f * v) / 255.0f,
                            (y - 0.344136f * u - 0.714136f * v) / 255.0f,
                            (y + 1.772f * u) / 255.0f), 0.0f, 1.0f);
    } else if (p.format == 1u) {
        device const uchar* px = p0 + ulong(sy) * p.src_stride + sx * 4u;
        return float3(px[2], px[1], px[0]) / 255.0f;
    } else if (p.format == 2u) {
        device const uchar* px = p0 + ulong(sy) * p.src_stride + sx * 3u;
        return float3(px[0], px[1], px[2]) / 255.0f;
    } else {
        device const uchar* px = p0 + ulong(sy) * p.src_stride + sx * 4u;
        return float3(px[0], px[1], px[2]) / 255.0f;
    }
}

kernel void prt_preprocess_image_fused(
    device const uchar* plane0 [[buffer(0)]],
    device const uchar* plane1 [[buffer(1)]],
    constant PreprocessParams& p [[buffer(2)]],
    device float* out_chw      [[buffer(3)]],
    uint2 gid                  [[thread_position_in_grid]]
) {
    if (gid.x >= p.dst_w || gid.y >= p.dst_h) return;
    const float fy = ((float(gid.y) + 0.5f) * float(p.src_h) / float(p.dst_h)) - 0.5f;
    const float fx = ((float(gid.x) + 0.5f) * float(p.src_w) / float(p.dst_w)) - 0.5f;
    const int y0 = clamp(int(floor(fy)), 0, int(p.src_h) - 1);
    const int y1 = min(y0 + 1, int(p.src_h) - 1);
    const int x0 = clamp(int(floor(fx)), 0, int(p.src_w) - 1);
    const int x1 = min(x0 + 1, int(p.src_w) - 1);
    const float wy = clamp(fy - float(y0), 0.0f, 1.0f);
    const float wx = clamp(fx - float(x0), 0.0f, 1.0f);
    const float3 rgb = mix(
        mix(fetch_rgb01_msl(plane0, plane1, p, uint(x0), uint(y0)), fetch_rgb01_msl(plane0, plane1, p, uint(x1), uint(y0)), wx),
        mix(fetch_rgb01_msl(plane0, plane1, p, uint(x0), uint(y1)), fetch_rgb01_msl(plane0, plane1, p, uint(x1), uint(y1)), wx),
        wy
    );
    const ulong plane = ulong(p.dst_w) * ulong(p.dst_h);
    const ulong idx   = ulong(gid.y) * ulong(p.dst_w) + ulong(gid.x);
    out_chw[idx]             = (rgb.x - p.mean_r) * p.inv_std_r;
    out_chw[plane + idx]     = (rgb.y - p.mean_g) * p.inv_std_g;
    out_chw[2 * plane + idx] = (rgb.z - p.mean_b) * p.inv_std_b;
}
)MSL";

// Host mirrors of MSL constant parameter structs
struct MvParamsHost {
    uint64_t w_off, b_off, rms_off;
    uint32_t batch_m, out_dim, in_dim, mode;
    float scale, rms_eps;
};
struct GateUpParamsHost {
    uint64_t wg_off, wu_off, rms_off;
    uint32_t batch_m, out_dim, in_dim;
    float rms_eps;
};
struct SparseMvParamsHost {
    uint64_t w_off;
    uint32_t num_rows, in_dim;
    float scale;
};
struct LmArgmaxParamsHost {
    uint64_t w_off, rms_off;
    uint32_t vocab_size, in_dim, row_stride, batch_m;
    float scale;
};
struct RmsParamsHost { uint64_t w_off; uint32_t batch_m, dim; float eps; };
struct QkRopeKvParamsHost {
    uint64_t qn_off, kn_off, k_layer_off, v_layer_off;
    uint32_t batch_m, start_pos, nh, nkv, hd, rope_dims, rope_base, flags;
    int32_t sec0, sec1, sec2, sect_dims;
    float theta, eps;
};
struct GqaParamsHost {
    uint64_t k_layer_off, v_layer_off;
    uint32_t batch_m, start_pos, n_heads, n_kv_heads, head_dim, is_q4;
    float scale;
};
struct MulSigGateParamsHost { uint32_t batch_m, nh, hd; };
struct DeepStackParamsHost { uint32_t batch_offset, count, n_layers, layer_idx, hidden_dim; };
struct Lfm2ConvParamsHost {
    uint64_t cw_off, cs_off;
    uint32_t batch_m, H, Kc, save_snap;
    uint64_t snap_layer_off, snap_step_stride;
};
struct Q35ConvL2ParamsHost {
    uint64_t cw_off, cs_off;
    uint32_t batch_m, conv_ch, Kc, Hk, Hv, Sk, Sv, src_stride, save_step0;
    float eps;
};
struct Q35DeltaFusedParamsHost {
    uint64_t s_off, dt_off, a_off, nw_off;
    uint32_t batch_m, conv_ch, Hk, Hv, Sk, Sv, ab_stride, alpha_col_off, save_step0;
    float out_scale, eps;
};
struct Q35GatedNormParamsHost {
    uint64_t nw_off;
    uint32_t batch_m, Hv, Sv, z_stride, z_col_off, use_sigmoid;
    float eps;
};
struct MoeTopkParamsHost { uint32_t batch_m, n_exp, top_k; float weight_scale; };
struct MoeGateUpParamsHost {
    uint64_t wg_off, wu_off, wg_exp_stride, wu_exp_stride, wg_row_stride, wu_row_stride;
    uint32_t batch_m, top_k, e_ffn, h;
};
struct MoeDownParamsHost {
    uint64_t wd_off, wd_exp_stride, wd_row_stride;
    uint32_t batch_m, top_k, e_ffn, h, has_shared, has_shared_gate, add_residual;
    float res_scale;
};
struct HcInitParamsHost { uint32_t batch_m, hc, h; };
struct HcNormParamsHost { uint64_t w_off; uint32_t batch_m, hc, h; float eps; };
struct HcSplitSiluParamsHost { uint32_t batch_m, hc_lr, hc, has_inj; };
struct HcGateCollapseParamsHost { uint32_t batch_m, hc, h; float inv_hc; };
struct HcCombineParamsHost { uint32_t batch_m, hc, h, inj_stride, inj_col_off; };
struct HcUpCollapseParamsHost { uint64_t wu_off; uint32_t batch_m, hc, h, hc_lr, raw_stride; float inv_hc; };
struct PleGateParamsHost { uint32_t batch_m, hc, h; float inv_sqrt_h; };
struct PleConvParamsHost { uint64_t cw_off; uint32_t batch_m, hc_dim, kern, dil, hist, cw_is_f16, save_step0; };
struct QsaKrawParamsHost { uint64_t raw_layer_off; uint32_t batch_m, start_pos, idx_dim; };
struct QsaKpoolParamsHost {
    uint64_t raw_layer_off, pool_layer_off, kn_off;
    uint32_t p_first, n_new, kpool, idx_dim, rope_dims;
    int32_t  rope_delta;
    float theta, eps;
};
struct QsaQnormParamsHost {
    uint64_t qn_off;
    uint32_t batch_m, idx_nh, idx_dim, rope_dims, rope_base;
    float theta, eps;
};
struct QsaTopkParamsHost {
    uint64_t pool_layer_off;
    uint32_t batch_m, start_pos, idx_nh, idx_dim, kpool, n_top_pool, max_pools;
    float inv_sqrt_dim;
};
struct GqaQsaParamsHost {
    uint64_t k_layer_off, v_layer_off;
    uint32_t batch_m, start_pos, n_heads, n_kv_heads, head_dim, is_q4, kpool, n_top_pool;
    float scale;
};
struct MtpEhParamsHost { uint64_t enorm_off, hnorm_off; uint32_t batch_m, hc, h; float eps; };

static constexpr uint32_t kNumSpecTypes = 12u;
static int tensor_type_to_slot(TensorType t) noexcept {
    switch (t) {
        case TensorType::F32:  return 0;
        case TensorType::F16:  return 1;
        case TensorType::Q4_0: return 2;
        case TensorType::Q8_0: return 3;
        case TensorType::Q4_K: return 4;
        case TensorType::Q6_K: return 5;
        case TensorType::BF16: return 6;
        case TensorType::Q4_1: return 7;
        case TensorType::Q5_0: return 8;
        case TensorType::Q5_K: return 9;
        case TensorType::Q2_K: return 10;
        case TensorType::Q3_K: return 11;
    }
    return -1;
}
static uint32_t slot_to_wt_code(int slot) noexcept {
    static constexpr uint32_t kCodes[kNumSpecTypes] = { 0u, 1u, 2u, 8u, 12u, 14u, 30u, 3u, 6u, 13u, 10u, 11u };
    return (slot >= 0 && slot < int(kNumSpecTypes)) ? kCodes[slot] : 0u;
}

} // namespace

class MetalBackend final : public ComputeBackend {
public:
    explicit MetalBackend(ComputeBackend* fallback)
        : fallback_(fallback),
          hybrid_dispatch_(fallback != nullptr) {
        if (!fallback_) {
            owned_fallback_ = create_cpu_ref_backend();
            fallback_ = owned_fallback_.get();
        }
    }

    bool init() {
        @autoreleasepool {
            device_ = MTLCreateSystemDefaultDevice();
            if (!device_) return false;
            queue_ = [device_ newCommandQueue];
            if (!queue_) return false;

            NSError* err = nil;
            MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
#if (defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000) || \
    (defined(__IPHONE_OS_VERSION_MAX_ALLOWED) && __IPHONE_OS_VERSION_MAX_ALLOWED >= 180000)
            if (@available(macOS 15.0, iOS 18.0, *)) {
                opts.mathMode = MTLMathModeFast;
            }
#else
            opts.fastMathEnabled = YES;
#endif
            NSString* src = [NSString stringWithUTF8String:kEmbeddedMetalSource];
            library_ = [device_ newLibraryWithSource:src options:opts error:&err];
            if (!library_) return false;

            // Only compile tiny core non-specialized PSOs eagerly; specialize GEMM/Sparse/LMHead/GQA/RMS-Fused LAZILY
            // per model during prepare_llm_graph() -> fast load_ms & minimal shader compiler footprint!
            pso_q4_0_mv_[0]  = make_pso_rms(@"prt_q4_0_mv4", false);
            pso_q4_0_gu_[0]  = make_pso_rms(@"prt_q4_0_gate_up_swiglu", false);
            pso_q8_0_mv_[0]  = make_pso_rms(@"prt_q8_0_mv4", false);
            pso_q8_0_gu_[0]  = make_pso_rms(@"prt_q8_0_gate_up_swiglu", false);
            pso_q4_k_mv_[0]  = make_pso_rms(@"prt_q4_k_mv2", false);
            pso_q4_k_gu_[0]  = make_pso_rms(@"prt_q4_k_gate_up_swiglu", false);
            pso_q6_k_mv_[0]  = make_pso_rms(@"prt_q6_k_mv2", false);
            pso_rmsnorm_     = make_pso(@"prt_rmsnorm");
            pso_qk_rope_kv_  = make_pso(@"prt_qk_norm_rope_kv");
            pso_swiglu_      = make_pso(@"prt_swiglu");
            pso_mul_sig_ig_  = make_pso(@"prt_mul_sigmoid_interleaved");
            pso_ds_add_      = make_pso(@"prt_deepstack_add");
            pso_lfm2_conv_   = make_pso(@"prt_lfm2_shortconv");
            pso_q35_convl2_  = make_pso(@"prt_q35_conv_silu_l2norm");
            pso_q35_dmulti_  = make_pso(@"prt_q35_delta_net_multi");
            pso_q35_gnorm_   = make_pso(@"prt_q35_gated_rmsnorm_silu");
            pso_argmax_s2_   = make_pso(@"prt_argmax_s2_256");
            pso_img_         = make_pso(@"prt_preprocess_image_fused");

            if (!pso_q4_0_mv_[0] || !pso_q8_0_mv_[0] || !pso_q4_k_mv_[0] || !pso_q6_k_mv_[0] ||
                !pso_rmsnorm_ || !pso_qk_rope_kv_ || !pso_argmax_s2_ || !pso_img_) {
                return false;
            }
            return true;
        }
    }

    prt_backend_type_t type() const noexcept override { return PRT_BACKEND_METAL; }
    const char* name() const noexcept override { return "Apple-Metal-UnifiedMemory-Simdgroup"; }

    void set_app_foreground(bool fg) noexcept override {
        is_foreground_.store(fg, std::memory_order_relaxed);
    }

    void register_mmap_weights(const void* base_ptr, size_t byte_len) override {
        @autoreleasepool {
            if (!base_ptr || byte_len == 0 || !device_) return;
            const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(base_ptr);
            const size_t page_sz = 16384;
            const uintptr_t aligned_addr = raw_addr & ~(static_cast<uintptr_t>(page_sz - 1));
            const size_t prefix = static_cast<size_t>(raw_addr - aligned_addr);
            const size_t aligned_len = (byte_len + prefix + page_sz - 1) & ~(page_sz - 1);
            if (aligned_len > static_cast<size_t>([device_ maxBufferLength])) {
                return;
            }

            for (auto& reg : mmap_regions_) {
                if (reg.base == reinterpret_cast<const uint8_t*>(aligned_addr) && reg.len == aligned_len) return;
            }
            id<MTLBuffer> buf = [device_ newBufferWithBytesNoCopy:reinterpret_cast<void*>(aligned_addr)
                                                           length:aligned_len
                                                          options:(MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked)
                                                      deallocator:nil];
            if (buf) {
                mmap_regions_.push_back({reinterpret_cast<const uint8_t*>(aligned_addr), aligned_len, buf});
            }
        }
    }

    // ========================================================================
    // Whole-Model Concurrent Single-MTLCommandBuffer Fused Unified Graph
    // ========================================================================
    bool prepare_llm_graph(
        const LlmModelGraphDesc& desc,
        uint32_t max_context_tokens,
        uint32_t max_batch_tokens,
        uint64_t /*max_gpu_budget_bytes*/
    ) override {
        const bool has_out_norm = desc.is_qwen4
            ? (desc.hc_head_norm.data && desc.hc_head_down.data && desc.hc_head_up.data)
            : (desc.output_norm.data != nullptr);
        if (!device_ || desc.n_layers == 0 || !desc.layers || !has_out_norm || !desc.output_weight.data) {
            return false;
        }
        id<MTLBuffer> main_wbuf = nil;
        uint64_t dummy_off = 0;
        if (!resolve_weight_ptr(desc.output_weight.data, 16, main_wbuf, dummy_off) || !main_wbuf) {
            return false;
        }
        auto check_ref = [&](const GraphTensorRef& r, bool required) -> bool {
            if (!r.data) return !required;
            id<MTLBuffer> b = nil;
            uint64_t off = 0;
            if (!resolve_weight_ptr(r.data, 4, b, off) || b != main_wbuf) return false;
            return true;
        };
        auto check_linear = [&](const GraphTensorRef& r, uint32_t in_d, bool required) -> bool {
            if (!check_ref(r, required)) return false;
            if (!r.data) return true;
            return linear_supported(r.type, in_d);
        };

        const uint32_t h   = desc.hidden_dim;
        const uint32_t ffn = std::max({desc.ffn_dim, desc.expert_ffn_dim, desc.shared_ffn_dim});
        const uint32_t hd  = desc.head_dim;
        const uint32_t nh  = desc.n_heads;
        const uint32_t nkv = desc.n_kv_heads;
        const uint32_t q_dim = nh * hd;
        const uint32_t kv_dim = nkv * hd;
        const uint32_t hc = desc.is_qwen4 ? desc.hc_mult : 1u;
        const uint32_t hc_dim = hc * h;
        const uint32_t hc_lr = desc.hc_low_rank;
        if ((hd % 32u) != 0 || hd > 256u) return false;
        if (!check_linear(desc.output_weight, h, true)) return false;
        if (desc.is_qwen4) {
            if (hc == 0 || hc > 8u || hc_lr == 0) return false;
            if (!check_ref(desc.hc_head_norm, true) ||
                !check_linear(desc.hc_head_down, hc_dim, true) ||
                !check_linear(desc.hc_head_up, hc_lr, true)) return false;
        } else {
            if (!check_ref(desc.output_norm, true)) return false;
        }

        const uint32_t conv_ch = desc.hybrid_lfm2
            ? h : (2u * desc.ssm_n_k_heads * desc.ssm_head_k_dim + desc.ssm_n_v_heads * desc.ssm_head_v_dim);
        const uint32_t value_dim = desc.ssm_n_v_heads * desc.ssm_head_v_dim;
        if ((desc.hybrid_qwen35 || desc.is_qwen4) &&
            ((desc.ssm_head_k_dim % 32u) != 0 || desc.ssm_head_k_dim > 256u ||
             (desc.ssm_head_v_dim % 32u) != 0 || desc.ssm_head_v_dim > 256u ||
             desc.ssm_conv_kernel > 7u)) {
            return false;
        }
        if (desc.hybrid_lfm2 && desc.ssm_conv_kernel > 5u) return false;
        if (desc.is_moe && (desc.n_experts == 0 || desc.n_experts > 512u || desc.n_experts_used == 0 || desc.n_experts_used > 16u)) {
            return false;
        }
        if (desc.has_ple) {
            const uint32_t hist = (desc.ple_conv_kernel > 0 ? (desc.ple_conv_kernel - 1u) : 0u) * desc.ple_ngram_size;
            if (desc.ple_conv_kernel == 0 || desc.ple_conv_kernel > 8u || hist > 16u) return false;
        }

        bool used_types[kNumSpecTypes] = { false };
        bool used_moe_gu[kNumSpecTypes][kNumSpecTypes] = { { false } };
        bool used_moe_dn[kNumSpecTypes] = { false };
        auto mark_type = [&](const GraphTensorRef& r) {
            if (!r.data) return;
            int sl = tensor_type_to_slot(r.type);
            if (sl >= 0) used_types[sl] = true;
        };

        std::vector<LlmLayerGraphDesc> layers_copy(desc.layers, desc.layers + desc.n_layers);
        mark_type(desc.output_weight);
        if (desc.is_qwen4) { mark_type(desc.hc_head_down); mark_type(desc.hc_head_up); }
        bool any_merged_qkvz = false;
        for (uint32_t l = 0; l < desc.n_layers; ++l) {
            const auto& lw = layers_copy[l];
            if (desc.is_qwen4) {
                if (desc.has_ple && l == desc.ple_layer) {
                    if (!check_linear(lw.ple_key, desc.ple_dim, true) ||
                        !check_linear(lw.ple_value, desc.ple_dim, true) ||
                        !check_ref(lw.ple_norm_key, true) || !check_ref(lw.ple_norm_query, true) ||
                        !check_ref(lw.ple_norm_conv, true) || !check_ref(lw.ple_conv1d, true)) return false;
                    mark_type(lw.ple_key); mark_type(lw.ple_value);
                }
                auto check_hc_pair = [&](const GraphTensorRef& hn, const GraphTensorRef& hd_w,
                                         const GraphTensorRef& hu, const GraphTensorRef& hi,
                                         const GraphTensorRef& hdi) -> bool {
                    if (!check_ref(hn, true) || !check_linear(hu, hc_lr, true)) return false;
                    if (hdi.data) {
                        if (!check_linear(hdi, hc_dim, true)) return false;
                        mark_type(hdi);
                    } else {
                        if (!check_linear(hd_w, hc_dim, true) || !check_linear(hi, hc_dim, true)) return false;
                        mark_type(hd_w); mark_type(hi);
                    }
                    mark_type(hu);
                    return true;
                };
                if (!check_hc_pair(lw.hc_attn_norm, lw.hc_attn_down, lw.hc_attn_up, lw.hc_attn_inject, lw.hc_attn_down_inject)) return false;
                if (!check_hc_pair(lw.hc_ffn_norm,  lw.hc_ffn_down,  lw.hc_ffn_up,  lw.hc_ffn_inject,  lw.hc_ffn_down_inject))  return false;
            } else {
                if (!check_ref(lw.attn_norm, true)) return false;
            }

            if (desc.hybrid_qwen35 || desc.is_qwen4) {
                if (!desc.is_qwen4 && !check_ref(lw.post_attn_norm, true)) return false;
                if (lw.is_recurrent) {
                    if (lw.ssm_qkv_gate.data) {
                        if (!check_linear(lw.ssm_qkv_gate, h, true)) return false;
                        mark_type(lw.ssm_qkv_gate);
                        any_merged_qkvz = true;
                    } else {
                        if (!check_linear(lw.ssm_qkv, h, true) || !check_linear(lw.ssm_z, h, true)) return false;
                        mark_type(lw.ssm_qkv); mark_type(lw.ssm_z);
                    }
                    if (lw.ssm_beta_alpha.data) {
                        if (!check_linear(lw.ssm_beta_alpha, h, true)) return false;
                        mark_type(lw.ssm_beta_alpha);
                    } else {
                        if (!check_linear(lw.ssm_alpha, h, true) || !check_linear(lw.ssm_beta, h, true)) return false;
                        mark_type(lw.ssm_alpha); mark_type(lw.ssm_beta);
                    }
                    if (!check_ref(lw.ssm_a, true) || !check_ref(lw.ssm_dt_bias, true) ||
                        !check_ref(lw.ssm_conv1d, true) || !check_ref(lw.ssm_norm, true) ||
                        !check_linear(lw.ssm_out, value_dim, true)) return false;
                    mark_type(lw.ssm_out);
                } else {
                    if (!check_linear(lw.wq, h, true) || !check_linear(lw.wk, h, true) || !check_linear(lw.wv, h, true) ||
                        !check_ref(lw.q_norm, true) || !check_ref(lw.k_norm, true) ||
                        !check_linear(lw.wo, q_dim, true)) return false;
                    mark_type(lw.wq); mark_type(lw.wk); mark_type(lw.wv); mark_type(lw.wo);
                    if (desc.is_qwen4 && lw.index_k_proj.data && lw.index_q_proj.data) {
                        if (!check_linear(lw.index_k_proj, h, true) || !check_linear(lw.index_q_proj, h, true) ||
                            !check_ref(lw.index_k_norm, true) || !check_ref(lw.index_q_norm, true)) return false;
                        mark_type(lw.index_k_proj); mark_type(lw.index_q_proj);
                    }
                }
            } else if (desc.hybrid_lfm2) {
                if (!check_ref(lw.ffn_norm, true)) return false;
                if (lw.is_recurrent) {
                    if (!check_linear(lw.sc_in_proj, h, true) || !check_ref(lw.sc_conv, true) ||
                        !check_linear(lw.sc_out_proj, h, true)) return false;
                    mark_type(lw.sc_in_proj); mark_type(lw.sc_out_proj);
                } else {
                    if (!check_linear(lw.wq, h, true) || !check_linear(lw.wk, h, true) || !check_linear(lw.wv, h, true) ||
                        !check_ref(lw.q_norm, true) || !check_ref(lw.k_norm, true) ||
                        !check_linear(lw.wo, q_dim, true)) return false;
                    mark_type(lw.wq); mark_type(lw.wk); mark_type(lw.wv); mark_type(lw.wo);
                    if (desc.is_qwen4 && lw.index_k_proj.data && lw.index_q_proj.data) {
                        if (!check_linear(lw.index_k_proj, h, true) || !check_linear(lw.index_q_proj, h, true) ||
                            !check_ref(lw.index_k_norm, true) || !check_ref(lw.index_q_norm, true)) return false;
                        mark_type(lw.index_k_proj); mark_type(lw.index_q_proj);
                    }
                }
            } else {
                if (!check_ref(lw.ffn_norm, true) ||
                    !check_linear(lw.wq, h, true) || !check_linear(lw.wk, h, true) || !check_linear(lw.wv, h, true) ||
                    !check_ref(lw.bq, false) || !check_ref(lw.bk, false) || !check_ref(lw.bv, false) ||
                    !check_ref(lw.q_norm, false) || !check_ref(lw.k_norm, false) ||
                    !check_linear(lw.wo, q_dim, true)) return false;
                mark_type(lw.wq); mark_type(lw.wk); mark_type(lw.wv); mark_type(lw.wo);
            }

            if (desc.is_moe && lw.ffn_gate_inp.data) {
                if (!check_linear(lw.ffn_gate_inp, h, true) ||
                    !check_linear(lw.ffn_down_exps, desc.expert_ffn_dim, true)) return false;
                mark_type(lw.ffn_gate_inp);
                int sg = -1, su = -1;
                if (lw.ffn_gate_up_exps.data) {
                    if (!check_linear(lw.ffn_gate_up_exps, h, true)) return false;
                    sg = su = tensor_type_to_slot(lw.ffn_gate_up_exps.type);
                } else {
                    if (!check_linear(lw.ffn_gate_exps, h, true) || !check_linear(lw.ffn_up_exps, h, true)) return false;
                    sg = tensor_type_to_slot(lw.ffn_gate_exps.type);
                    su = tensor_type_to_slot(lw.ffn_up_exps.type);
                }
                int sd = tensor_type_to_slot(lw.ffn_down_exps.type);
                if (sg < 0 || su < 0 || sd < 0) return false;
                used_moe_gu[sg][su] = true;
                used_moe_dn[sd] = true;
                if (lw.ffn_gate_shexp.data && lw.ffn_up_shexp.data && lw.ffn_down_shexp.data) {
                    if (!check_linear(lw.ffn_gate_shexp, h, true) ||
                        !check_linear(lw.ffn_up_shexp, h, true) ||
                        !check_linear(lw.ffn_down_shexp, desc.shared_ffn_dim, true) ||
                        !check_linear(lw.ffn_gate_inp_shexp, h, false)) return false;
                    mark_type(lw.ffn_gate_shexp); mark_type(lw.ffn_up_shexp);
                    mark_type(lw.ffn_down_shexp); mark_type(lw.ffn_gate_inp_shexp);
                }
            } else {
                if (!check_linear(lw.w_gate, h, true) || !check_linear(lw.w_up, h, true) || !check_linear(lw.w_down, ffn, true)) {
                    return false;
                }
                mark_type(lw.w_gate); mark_type(lw.w_up); mark_type(lw.w_down);
            }
        }

        // Validate optional Qwen4 native blk.40 MTP draft block
        bool mtp_ready = false;
        if (desc.is_qwen4 && desc.has_mtp) {
            const auto& ml = desc.mtp_layer;
            auto check_hc_m = [&](const GraphTensorRef& hn, const GraphTensorRef& hd_w,
                                  const GraphTensorRef& hu, const GraphTensorRef& hi,
                                  const GraphTensorRef& hdi) -> bool {
                if (!check_ref(hn, true) || !check_linear(hu, hc_lr, true)) return false;
                if (hdi.data) { if (!check_linear(hdi, hc_dim, true)) return false; mark_type(hdi); }
                else          { if (!check_linear(hd_w, hc_dim, true) || !check_linear(hi, hc_dim, true)) return false; mark_type(hd_w); mark_type(hi); }
                mark_type(hu);
                return true;
            };
            bool ok = check_ref(desc.mtp_enorm, true) && check_ref(desc.mtp_hnorm, true) &&
                      check_linear(desc.mtp_eh_proj, 2u * h, true) &&
                      check_ref(desc.mtp_hc_head_norm, true) &&
                      check_linear(desc.mtp_hc_head_down, hc_dim, true) &&
                      check_linear(desc.mtp_hc_head_up, hc_lr, true) &&
                      check_hc_m(ml.hc_attn_norm, ml.hc_attn_down, ml.hc_attn_up, ml.hc_attn_inject, ml.hc_attn_down_inject) &&
                      check_hc_m(ml.hc_ffn_norm,  ml.hc_ffn_down,  ml.hc_ffn_up,  ml.hc_ffn_inject,  ml.hc_ffn_down_inject) &&
                      check_linear(ml.wq, h, true) && check_linear(ml.wk, h, true) && check_linear(ml.wv, h, true) &&
                      check_ref(ml.q_norm, true) && check_ref(ml.k_norm, true) && check_linear(ml.wo, q_dim, true);
            if (ok) {
                mark_type(desc.mtp_eh_proj); mark_type(desc.mtp_hc_head_down); mark_type(desc.mtp_hc_head_up);
                mark_type(ml.wq); mark_type(ml.wk); mark_type(ml.wv); mark_type(ml.wo);
                if (ml.index_k_proj.data && ml.index_q_proj.data) {
                    ok = check_linear(ml.index_k_proj, h, true) && check_linear(ml.index_q_proj, h, true) &&
                         check_ref(ml.index_k_norm, true) && check_ref(ml.index_q_norm, true);
                    if (ok) { mark_type(ml.index_k_proj); mark_type(ml.index_q_proj); }
                }
            }
            if (ok) {
                if (desc.is_moe && ml.ffn_gate_inp.data) {
                    ok = check_linear(ml.ffn_gate_inp, h, true) && check_linear(ml.ffn_down_exps, desc.expert_ffn_dim, true);
                    int sg = -1, su = -1;
                    if (ok && ml.ffn_gate_up_exps.data) {
                        ok = check_linear(ml.ffn_gate_up_exps, h, true);
                        sg = su = tensor_type_to_slot(ml.ffn_gate_up_exps.type);
                    } else if (ok) {
                        ok = check_linear(ml.ffn_gate_exps, h, true) && check_linear(ml.ffn_up_exps, h, true);
                        sg = tensor_type_to_slot(ml.ffn_gate_exps.type);
                        su = tensor_type_to_slot(ml.ffn_up_exps.type);
                    }
                    int sd = tensor_type_to_slot(ml.ffn_down_exps.type);
                    if (ok && sg >= 0 && su >= 0 && sd >= 0) {
                        mark_type(ml.ffn_gate_inp);
                        used_moe_gu[sg][su] = true;
                        used_moe_dn[sd] = true;
                        if (ml.ffn_gate_shexp.data && ml.ffn_up_shexp.data && ml.ffn_down_shexp.data) {
                            ok = check_linear(ml.ffn_gate_shexp, h, true) && check_linear(ml.ffn_up_shexp, h, true) &&
                                 check_linear(ml.ffn_down_shexp, desc.shared_ffn_dim, true) &&
                                 check_linear(ml.ffn_gate_inp_shexp, h, false);
                            if (ok) {
                                mark_type(ml.ffn_gate_shexp); mark_type(ml.ffn_up_shexp);
                                mark_type(ml.ffn_down_shexp); mark_type(ml.ffn_gate_inp_shexp);
                            }
                        }
                    } else { ok = false; }
                } else {
                    ok = check_linear(ml.w_gate, h, true) && check_linear(ml.w_up, h, true) && check_linear(ml.w_down, ffn, true);
                    if (ok) { mark_type(ml.w_gate); mark_type(ml.w_up); mark_type(ml.w_down); }
                }
            }
            mtp_ready = ok;
        }

        // Pre-warm ONLY the specialized PSOs actually needed by this model (0 allocs during decode!)
        {
            std::lock_guard<std::mutex> lk(gpu_mu_);
            if (!get_gqa_pso(hd)) return false;
            if (hd == 64u || hd == 128u) get_gqa_flash_pso(hd);
            for (int sl = 0; sl < int(kNumSpecTypes); ++sl) {
                if (!used_types[sl]) continue;
                if (!get_gemm8x32_pso(sl) || !get_gemm32x32_pso(sl)) return false;
                if (sl == 2) { get_q4_0_mv_rms(); get_q4_0_gu_rms(); }
                else if (sl == 3) { get_q8_0_mv_rms(); get_q8_0_gu_rms(); }
                else if (sl == 4) { get_q4_k_mv_rms(); get_q4_k_gu_rms(); }
                else if (sl == 5) { get_q6_k_mv_rms(); }
                else if (sl == 7) { if (!get_q4_1_mv_pso(false) || !get_q4_1_mv_pso(true)) return false; }
                else if (sl == 8) { if (!get_q5_0_mv_pso(false) || !get_q5_0_mv_pso(true)) return false; }
                else if (sl == 9) { if (!get_q5_k_mv_pso(false) || !get_q5_k_mv_pso(true)) return false; }
                else if (sl == 10) { if (!get_q2_k_mv_pso(false) || !get_q2_k_mv_pso(true)) return false; }
                else if (sl == 11) { if (!get_q3_k_mv_pso(false) || !get_q3_k_mv_pso(true)) return false; }
                else if (sl == 0 || sl == 1 || sl == 6) {
                    if (!get_float_mv_pso(sl, false) || !get_float_mv_pso(sl, true)) return false;
                }
            }
            if (desc.is_moe) {
                if (!pso_moe_topk_) pso_moe_topk_ = make_pso(@"prt_moe_topk_softmax");
                if (!pso_moe_topk_) return false;
                for (int sg = 0; sg < int(kNumSpecTypes); ++sg) {
                    for (int su = 0; su < int(kNumSpecTypes); ++su) {
                        if (used_moe_gu[sg][su] && !get_moe_gu_pso(sg, su)) return false;
                    }
                    if (used_moe_dn[sg] && !get_moe_down_pso(sg)) return false;
                }
            }
            if (desc.is_qwen4) {
                if (!pso_hc_init_)          pso_hc_init_          = make_pso(@"prt_hc_init");
                if (!pso_hc_norm_)          pso_hc_norm_          = make_pso(@"prt_hc_norm");
                if (!pso_hc_split_silu_)    pso_hc_split_silu_    = make_pso(@"prt_hc_split_silu");
                if (!pso_hc_gate_collapse_) pso_hc_gate_collapse_ = make_pso(@"prt_hc_gate_collapse");
                if (!pso_hc_combine_)       pso_hc_combine_       = make_pso(@"prt_hc_combine");
                if (!pso_hc_up_collapse_q4_) pso_hc_up_collapse_q4_ = make_pso(@"prt_hc_silu_up_collapse_q4_0");
                if (!pso_hc_init_ || !pso_hc_norm_ || !pso_hc_split_silu_ || !pso_hc_gate_collapse_ || !pso_hc_combine_) return false;
                if (desc.has_ple) {
                    if (!pso_ple_gate_) pso_ple_gate_ = make_pso(@"prt_ple_gate");
                    if (!pso_ple_conv_) pso_ple_conv_ = make_pso(@"prt_ple_dilated_conv_add");
                    if (!pso_ple_gate_ || !pso_ple_conv_) return false;
                }
                if (desc.indexer_kpool > 1u && desc.indexer_head_size > 0 && desc.indexer_n_head > 0) {
                    if (!pso_qsa_kraw_)  pso_qsa_kraw_  = make_pso(@"prt_qsa_kraw_store");
                    if (!pso_qsa_kpool_) pso_qsa_kpool_ = make_pso(@"prt_qsa_kpool_build");
                    if (!pso_qsa_qnorm_) pso_qsa_qnorm_ = make_pso(@"prt_qsa_qnorm_rope");
                    if (!pso_qsa_topk_)  pso_qsa_topk_  = make_pso(@"prt_qsa_score_topk");
                    if (!pso_qsa_kraw_ || !pso_qsa_kpool_ || !pso_qsa_qnorm_ || !pso_qsa_topk_ || !get_gqa_qsa_pso(hd)) return false;
                }
                if (mtp_ready) {
                    if (!pso_mtp_eh_concat_) pso_mtp_eh_concat_ = make_pso(@"prt_mtp_enorm_hnorm_concat");
                    if (!pso_mtp_eh_concat_) mtp_ready = false;
                }
            }
            int out_sl = tensor_type_to_slot(desc.output_weight.type);
            if (out_sl >= 0) {
                get_lm_argmax_pso(out_sl, !desc.is_qwen4);
                get_lm_argmax_m_pso(out_sl, !desc.is_qwen4);
                get_sparse_pso(out_sl);
            }
        }

        const uint32_t max_m = std::max<uint32_t>(max_batch_tokens, 64u);
        auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
        size_t off = 0;
        auto reserve = [&](size_t bytes) -> size_t {
            size_t r = off;
            off += align256(std::max<size_t>(bytes, 256ULL));
            return r;
        };

        const size_t qkv_w = any_merged_qkvz ? (size_t(conv_ch) + value_dim) : size_t(conv_ch);
        size_t big_w = (desc.hybrid_qwen35 || desc.is_qwen4)
            ? std::max<size_t>(qkv_w, 2ULL * q_dim)
            : (desc.hybrid_lfm2 ? std::max<size_t>(3ULL * h, q_dim) : q_dim);
        if (desc.is_qwen4) big_w = std::max<size_t>(big_w, hc_dim);
        const size_t mid_w = (desc.hybrid_qwen35 || desc.is_qwen4) ? std::max<size_t>(value_dim, q_dim) : q_dim;

        GraphScratchLayout lay {};
        lay.x        = reserve(size_t(max_m) * h * sizeof(float));
        lay.xn       = reserve(size_t(max_m) * h * sizeof(float));
        lay.big      = reserve(size_t(max_m) * big_w * sizeof(float));
        lay.mid1     = reserve(size_t(max_m) * mid_w * sizeof(float));
        lay.mid2     = reserve(size_t(max_m) * mid_w * sizeof(float));
        lay.kbuf     = reserve(size_t(max_m) * kv_dim * sizeof(float));
        lay.vbuf     = reserve(size_t(max_m) * kv_dim * sizeof(float));
        lay.gate     = reserve(size_t(max_m) * ffn * sizeof(float));
        lay.up       = reserve(size_t(max_m) * ffn * sizeof(float));
        lay.act      = reserve(size_t(max_m) * ffn * sizeof(float));
        if (desc.hybrid_qwen35 || desc.is_qwen4) {
            lay.conv_out = reserve(size_t(max_m) * conv_ch * sizeof(float));
            lay.alpha    = reserve(size_t(max_m) * desc.ssm_n_v_heads * sizeof(float));
            lay.beta     = reserve(size_t(max_m) * 2ULL * desc.ssm_n_v_heads * sizeof(float));
        }
        if (desc.is_moe) {
            lay.moe_logits  = reserve(size_t(max_m) * desc.n_experts * sizeof(float));
            lay.moe_ids     = reserve(size_t(max_m) * desc.n_experts_used * sizeof(uint32_t));
            lay.moe_w       = reserve(size_t(max_m) * desc.n_experts_used * sizeof(float));
            lay.moe_act     = reserve(size_t(max_m) * desc.n_experts_used * desc.expert_ffn_dim * sizeof(float));
            lay.moe_sh_out  = reserve(size_t(max_m) * h * sizeof(float));
            lay.moe_sh_gate = reserve(size_t(max_m) * sizeof(float));
        }
        if (desc.is_qwen4) {
            lay.res_hc    = reserve(size_t(max_m) * hc_dim * sizeof(float));
            lay.hc_xn     = reserve(size_t(max_m) * hc_dim * sizeof(float));
            lay.hc_gate   = reserve(size_t(max_m) * hc_dim * sizeof(float));
            lay.hc_lo_raw = reserve(size_t(max_m) * (hc_lr + hc) * sizeof(float));
            lay.hc_lo     = reserve(size_t(max_m) * hc_lr * sizeof(float));
            lay.hc_inj    = reserve(size_t(max_m) * hc * sizeof(float));
            if (desc.has_ple) {
                lay.ple_emb = reserve(size_t(max_m) * desc.ple_dim * sizeof(float));
            }
            if (desc.indexer_kpool > 1u && desc.indexer_head_size > 0 && desc.indexer_n_head > 0) {
                const uint32_t max_pools  = std::max<uint32_t>(1u, max_context_tokens / desc.indexer_kpool);
                const uint32_t n_top_pool = std::max<uint32_t>(1u, desc.indexer_top_k / desc.indexer_kpool);
                lay.qsa_kraw      = reserve(size_t(max_m) * desc.indexer_head_size * sizeof(float));
                lay.qsa_q         = reserve(size_t(max_m) * desc.indexer_n_head * desc.indexer_head_size * sizeof(float));
                lay.qsa_scores    = reserve(size_t(max_m) * max_pools * sizeof(uint32_t));
                lay.qsa_sel_pools = reserve(size_t(max_m) * n_top_pool * sizeof(uint32_t));
                lay.qsa_sel_cnt   = reserve(size_t(max_m) * sizeof(uint32_t));
            }
            if (mtp_ready) {
                lay.mtp_h_in  = reserve(size_t(max_m) * hc_dim * sizeof(float));
                lay.mtp_eh_in = reserve(size_t(max_m) * hc * 2ULL * h * sizeof(float));
            }
        }
        lay.pos4d    = reserve(desc.use_imrope ? (size_t(max_m) * 4ULL * sizeof(int32_t)) : 256ULL);
        lay.ds_buf   = reserve(desc.use_imrope ? (size_t(max_m) * 3ULL * h * sizeof(float)) : 256ULL);
        lay.row_ids  = reserve(size_t(desc.vocab_size) * sizeof(uint32_t));
        lay.logits   = reserve(4ULL * desc.vocab_size * sizeof(float));
        lay.am_part  = reserve(4ULL * 2048ULL * 8ULL);
        lay.am_out   = reserve(256ULL);
        if (desc.hybrid_lfm2) {
            const uint32_t n_rec = [&]() { uint32_t c = 0; for (auto& lw : layers_copy) if (lw.is_recurrent) ++c; return c; }();
            const size_t snap_bytes = 4ULL * n_rec * (desc.ssm_conv_kernel > 0 ? desc.ssm_conv_kernel - 1u : 1u) * h * sizeof(float);
            lay.rec_snap = reserve(snap_bytes);
        } else {
            lay.rec_snap = reserve(256ULL);
        }

        @autoreleasepool {
            id<MTLBuffer> sbuf = [device_ newBufferWithLength:off
                                                      options:(MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked)];
            if (!sbuf) return false;
            std::lock_guard<std::mutex> lk(gpu_mu_);
            graph_desc_ = desc;
            graph_desc_.has_mtp = mtp_ready;
            graph_layers_ = std::move(layers_copy);
            graph_desc_.layers = graph_layers_.data();
            graph_wbuf_ = main_wbuf;
            graph_wbase_ = find_region_base(main_wbuf);
            graph_scratch_ = sbuf;
            graph_layout_ = lay;
            graph_max_m_ = max_m;
            graph_max_ctx_ = max_context_tokens;
            graph_ready_ = true;
            return true;
        }
    }

    bool forward_llm_unified_graph(const LlmGraphRunParams& rp) override {
        if (!graph_ready_ || !is_foreground_.load(std::memory_order_relaxed)) return false;
        if (!rp.kv_cache || !rp.input_embeds || rp.batch_m == 0 || rp.batch_m > graph_max_m_) return false;
        if (rp.compute_all_logits && rp.batch_m > 4u) return false;

        std::lock_guard<std::mutex> lk(gpu_mu_);

        id<MTLBuffer> kv_buf = bind_nocopy_cached(rp.kv_cache->raw_kv_mmap_base(), rp.kv_cache->raw_kv_total_bytes());
        if (!kv_buf) return false;

        id<MTLBuffer> rec_buf = nil;
        if (graph_desc_.hybrid_qwen35 || graph_desc_.hybrid_lfm2 || graph_desc_.is_qwen4) {
            rec_buf = bind_nocopy_cached(rp.kv_cache->recurrent_data(), rp.kv_cache->recurrent_mmap_bytes());
            if (!rec_buf) return false;
        }
        id<MTLBuffer> ple_buf = nil;
        if (graph_desc_.is_qwen4 && graph_desc_.has_ple && rp.ple_emb) {
            ple_buf = bind_nocopy_cached(rp.kv_cache->ple_conv_state(), rp.kv_cache->ple_conv_mmap_bytes());
            if (!ple_buf) return false;
        }
        id<MTLBuffer> qsa_buf = nil;
        if (graph_desc_.is_qwen4 && graph_desc_.indexer_kpool > 1u && rp.kv_cache->raw_qsa_mmap_base()) {
            qsa_buf = bind_nocopy_cached(rp.kv_cache->raw_qsa_mmap_base(), rp.kv_cache->raw_qsa_total_bytes());
            if (!qsa_buf) return false;
        }
        id<MTLBuffer> rec_snap_buf = nil;
        if (rp.rec_step0_snap_buf && rp.kv_cache->recurrent_mmap_bytes() > 0) {
            rec_snap_buf = bind_nocopy_cached(rp.rec_step0_snap_buf, rp.kv_cache->recurrent_mmap_bytes());
            if (!rec_snap_buf) return false;
        }
        id<MTLBuffer> ple_snap_buf = nil;
        if (rp.ple_step0_snap_buf && rp.kv_cache->ple_conv_mmap_bytes() > 0) {
            ple_snap_buf = bind_nocopy_cached(rp.ple_step0_snap_buf, rp.kv_cache->ple_conv_mmap_bytes());
            if (!ple_snap_buf) return false;
        }

        const auto& gd = graph_desc_;
        const auto& L  = graph_layout_;
        const uint32_t M   = rp.batch_m;
        const uint32_t h   = gd.hidden_dim;
        const uint32_t ffn = gd.ffn_dim;
        const uint32_t nh  = gd.n_heads;
        const uint32_t nkv = gd.n_kv_heads;
        const uint32_t hd  = gd.head_dim;
        const uint32_t q_dim  = nh * hd;
        const uint32_t kv_dim = nkv * hd;
        const uint32_t hc     = gd.is_qwen4 ? gd.hc_mult : 1u;
        const uint32_t hc_dim = hc * h;
        const uint32_t hc_lr  = gd.hc_low_rank;
        const uint32_t is_q4_kv = rp.kv_cache->is_q4_kv() ? 1u : 0u;
        const uint64_t kv_layer_stride = rp.kv_cache->raw_kv_layer_stride_bytes();
        const uint64_t kv_half_bytes   = rp.kv_cache->raw_kv_half_bytes();
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));

        auto* sb_bytes = static_cast<uint8_t*>([graph_scratch_ contents]);
        std::memcpy(sb_bytes + L.x, rp.input_embeds, size_t(M) * h * sizeof(float));
        if (gd.is_qwen4 && gd.has_ple && rp.ple_emb) {
            std::memcpy(sb_bytes + L.ple_emb, rp.ple_emb, size_t(M) * gd.ple_dim * sizeof(float));
        }
        if (rp.pos_4d && gd.use_imrope) {
            std::memcpy(sb_bytes + L.pos4d, rp.pos_4d, size_t(M) * 4ULL * sizeof(int32_t));
        }
        const bool has_ds = (gd.use_imrope && rp.deepstack_data && rp.deepstack_count > 0 &&
                             rp.deepstack_n_layers > 0 && rp.deepstack_n_layers <= 3u);
        if (has_ds) {
            std::memcpy(sb_bytes + L.ds_buf, rp.deepstack_data,
                        size_t(rp.deepstack_count) * rp.deepstack_n_layers * h * sizeof(float));
        }
        const int out_slot = tensor_type_to_slot(gd.output_weight.type);
        const bool use_sparse = (rp.out_logits && !rp.compute_all_logits &&
                                 rp.active_logit_rows && rp.num_active_logit_rows > 0 &&
                                 rp.num_active_logit_rows * 8u < gd.vocab_size &&
                                 out_slot >= 0 && pso_sparse_spec_[out_slot] != nil);
        if (use_sparse) {
            std::memcpy(sb_bytes + L.row_ids, rp.active_logit_rows, size_t(rp.num_active_logit_rows) * sizeof(uint32_t));
        }
        const int lm_rms_idx = gd.is_qwen4 ? 0 : 1;
        const bool do_gpu_argmax = (rp.out_argmax_token && rp.out_argmax_computed &&
                                    (!rp.compute_all_logits || rp.out_argmax_all_m) && !use_sparse &&
                                    out_slot >= 0 &&
                                    (rp.out_argmax_all_m && M > 1u
                                        ? (M <= 4u && pso_lm_argmax_m_[lm_rms_idx][out_slot] != nil)
                                        : (pso_lm_argmax_[lm_rms_idx][out_slot] != nil)));
        const bool need_logits = (rp.out_logits != nullptr) || do_gpu_argmax;

        id<MTLComputePipelineState> gqa_pso = get_gqa_pso(hd);
        id<MTLComputePipelineState> gqa_flash_pso = (hd == 64u || hd == 128u) ? get_gqa_flash_pso(hd) : nil;
        id<MTLComputePipelineState> gqa_qsa_pso = (qsa_buf != nil) ? get_gqa_qsa_pso(hd) : nil;
        if (!gqa_pso) return false;

        auto woff = [&](const GraphTensorRef& ref) -> uint64_t {
            return ref.data ? static_cast<uint64_t>(static_cast<const uint8_t*>(ref.data) - graph_wbase_) : 0ULL;
        };

        @autoreleasepool {
            id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

            id<MTLResource> res_scratch = graph_scratch_;
            id<MTLResource> res_s_kv[2]  = { graph_scratch_, kv_buf };
            id<MTLResource> res_s_rec[3] = { graph_scratch_, rec_buf, rec_snap_buf ? rec_snap_buf : rec_buf };
            id<MTLResource> res_s_ple[3] = { graph_scratch_, ple_buf, ple_snap_buf ? ple_snap_buf : ple_buf };
            id<MTLResource> res_s_qsa[2] = { graph_scratch_, qsa_buf };
            auto barrier = [&]() {
                [enc memoryBarrierWithResources:&res_scratch count:1];
            };
            auto barrier_kv = [&]() {
                [enc memoryBarrierWithResources:res_s_kv count:2];
            };
            auto barrier_rec = [&]() {
                [enc memoryBarrierWithResources:res_s_rec count:(rec_snap_buf ? 3 : 2)];
            };
            auto barrier_ple = [&]() {
                [enc memoryBarrierWithResources:res_s_ple count:(ple_snap_buf ? 3 : 2)];
            };
            auto barrier_qsa = [&]() {
                [enc memoryBarrierWithResources:res_s_qsa count:2];
            };

            auto enc_rmsnorm = [&](size_t x_off, const GraphTensorRef& w, size_t y_off, uint32_t rows, uint32_t dim) {
                RmsParamsHost rp_h { woff(w), rows, dim, gd.rms_eps };
                [enc setComputePipelineState:pso_rmsnorm_];
                [enc setBuffer:graph_scratch_ offset:x_off atIndex:0];
                [enc setBuffer:graph_wbuf_    offset:0     atIndex:1];
                [enc setBuffer:graph_scratch_ offset:y_off atIndex:2];
                [enc setBytes:&rp_h length:sizeof(rp_h) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            };

            auto enc_linear = [&](const GraphTensorRef& w, size_t x_off, size_t y_off,
                                  uint32_t m_cnt, uint32_t out_d, uint32_t in_d,
                                  uint32_t mode, float scale, const GraphTensorRef& bias = {},
                                  const GraphTensorRef& rms_w = {}) {
                const bool use_rms = (rms_w.data != nullptr && m_cnt < 8u);
                MvParamsHost mp { woff(w), woff(bias), use_rms ? woff(rms_w) : 0ULL, m_cnt, out_d, in_d, mode, scale, gd.rms_eps };
                const bool is_float_t = (w.type == TensorType::F16 || w.type == TensorType::BF16 || w.type == TensorType::F32);
                const int slot = tensor_type_to_slot(w.type);
                if (m_cnt >= 8u && slot >= 0 && (is_float_t || (in_d % 32u == 0))) {
                    if (m_cnt <= 10u) {
                        [enc setComputePipelineState:pso_gemm8x32_[slot]];
                        [enc setBuffer:graph_wbuf_    offset:0     atIndex:0];
                        [enc setBuffer:graph_scratch_ offset:x_off atIndex:1];
                        [enc setBuffer:graph_scratch_ offset:y_off atIndex:2];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((out_d + 31u) / 32u, (m_cnt + 7u) / 8u, 1)
                            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    } else {
                        [enc setComputePipelineState:pso_gemm32x32_[slot]];
                        [enc setBuffer:graph_wbuf_    offset:0     atIndex:0];
                        [enc setBuffer:graph_scratch_ offset:x_off atIndex:1];
                        [enc setBuffer:graph_scratch_ offset:y_off atIndex:2];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((out_d + 31u) / 32u, (m_cnt + 31u) / 32u, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                } else {
                    const int ri = use_rms ? 1 : 0;
                    id<MTLComputePipelineState> pso = nil;
                    const uint32_t rows_per_tg = 2u;
                    if      (w.type == TensorType::Q4_0) pso = pso_q4_0_mv_[ri];
                    else if (w.type == TensorType::Q4_1) pso = pso_q4_1_mv_[ri];
                    else if (w.type == TensorType::Q5_0) pso = pso_q5_0_mv_[ri];
                    else if (w.type == TensorType::Q8_0) pso = pso_q8_0_mv_[ri];
                    else if (w.type == TensorType::Q2_K) pso = pso_q2_k_mv_[ri];
                    else if (w.type == TensorType::Q3_K) pso = pso_q3_k_mv_[ri];
                    else if (w.type == TensorType::Q4_K) pso = pso_q4_k_mv_[ri];
                    else if (w.type == TensorType::Q5_K) pso = pso_q5_k_mv_[ri];
                    else if (w.type == TensorType::Q6_K) pso = pso_q6_k_mv_[ri];
                    else                                 pso = pso_float_mv_[ri][slot];
                    [enc setComputePipelineState:pso];
                    [enc setBuffer:graph_wbuf_    offset:0     atIndex:0];
                    [enc setBuffer:graph_scratch_ offset:x_off atIndex:1];
                    [enc setBuffer:graph_scratch_ offset:y_off atIndex:2];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((out_d + rows_per_tg - 1u) / rows_per_tg, m_cnt, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
            };

            const bool fuse_rms_decode = (M < 8u);

            auto enc_ffn = [&](const LlmLayerGraphDesc& lw, const GraphTensorRef& norm_w, float res_scale) {
                const size_t ffn_in = fuse_rms_decode ? L.x : L.xn;
                const GraphTensorRef ffn_rms = fuse_rms_decode ? norm_w : GraphTensorRef{};
                if (!fuse_rms_decode) {
                    enc_rmsnorm(L.x, norm_w, L.xn, M, h);
                    barrier();
                }
                const bool fused_gu = (M < 8u && lw.w_gate.type == lw.w_up.type &&
                    (lw.w_gate.type == TensorType::Q4_0 || lw.w_gate.type == TensorType::Q8_0 || lw.w_gate.type == TensorType::Q4_K));
                if (fused_gu) {
                    const int ri = fuse_rms_decode ? 1 : 0;
                    GateUpParamsHost gp { woff(lw.w_gate), woff(lw.w_up), fuse_rms_decode ? woff(norm_w) : 0ULL, M, ffn, h, gd.rms_eps };
                    id<MTLComputePipelineState> pso = (lw.w_gate.type == TensorType::Q4_0) ? pso_q4_0_gu_[ri]
                        : ((lw.w_gate.type == TensorType::Q8_0) ? pso_q8_0_gu_[ri] : pso_q4_k_gu_[ri]);
                    [enc setComputePipelineState:pso];
                    [enc setBuffer:graph_wbuf_    offset:0      atIndex:0];
                    [enc setBuffer:graph_scratch_ offset:ffn_in atIndex:1];
                    [enc setBuffer:graph_scratch_ offset:L.act  atIndex:2];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(ffn, M, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    barrier();
                } else {
                    enc_linear(lw.w_gate, ffn_in, L.gate, M, ffn, h, 0u, 1.0f, {}, ffn_rms);
                    enc_linear(lw.w_up,   ffn_in, L.up,   M, ffn, h, 0u, 1.0f, {}, ffn_rms);
                    barrier();
                    uint32_t n_el = M * ffn;
                    [enc setComputePipelineState:pso_swiglu_];
                    [enc setBuffer:graph_scratch_ offset:L.gate atIndex:0];
                    [enc setBuffer:graph_scratch_ offset:L.up   atIndex:1];
                    [enc setBuffer:graph_scratch_ offset:L.act  atIndex:2];
                    [enc setBytes:&n_el length:sizeof(n_el) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((n_el + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barrier();
                }
                enc_linear(lw.w_down, L.act, L.x, M, h, ffn, 1u, res_scale);
                barrier();
            };

            auto enc_moe_ffn = [&](const LlmLayerGraphDesc& lw, size_t x_in_off, size_t out_off,
                                   bool add_residual, float res_scale) {
                const uint32_t n_exp = gd.n_experts;
                const uint32_t top_k = gd.n_experts_used;
                const uint32_t e_ffn = gd.expert_ffn_dim;
                const uint32_t s_ffn = gd.shared_ffn_dim;
                const bool has_sh = (lw.ffn_gate_shexp.data && lw.ffn_up_shexp.data && lw.ffn_down_shexp.data);
                const bool has_sh_gate = has_sh && (lw.ffn_gate_inp_shexp.data != nullptr);

                // Step 1: Router + Shared Expert (fused gate+up+swiglu when M<8!) CONCURRENTLY!
                const bool fused_sh_gu = (has_sh && M < 8u && lw.ffn_gate_shexp.type == lw.ffn_up_shexp.type &&
                    (lw.ffn_gate_shexp.type == TensorType::Q4_0 || lw.ffn_gate_shexp.type == TensorType::Q8_0 ||
                     lw.ffn_gate_shexp.type == TensorType::Q4_K));
                enc_linear(lw.ffn_gate_inp, x_in_off, L.moe_logits, M, n_exp, h, 0u, 1.0f);
                if (has_sh) {
                    if (has_sh_gate) enc_linear(lw.ffn_gate_inp_shexp, x_in_off, L.moe_sh_gate, M, 1u, h, 0u, 1.0f);
                    if (fused_sh_gu) {
                        GateUpParamsHost gp { woff(lw.ffn_gate_shexp), woff(lw.ffn_up_shexp), 0ULL, M, s_ffn, h, gd.rms_eps };
                        id<MTLComputePipelineState> pso = (lw.ffn_gate_shexp.type == TensorType::Q4_0) ? pso_q4_0_gu_[0]
                            : ((lw.ffn_gate_shexp.type == TensorType::Q8_0) ? pso_q8_0_gu_[0] : pso_q4_k_gu_[0]);
                        [enc setComputePipelineState:pso];
                        [enc setBuffer:graph_wbuf_    offset:0        atIndex:0];
                        [enc setBuffer:graph_scratch_ offset:x_in_off atIndex:1];
                        [enc setBuffer:graph_scratch_ offset:L.act    atIndex:2];
                        [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(s_ffn, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    } else {
                        enc_linear(lw.ffn_gate_shexp, x_in_off, L.gate, M, s_ffn, h, 0u, 1.0f);
                        enc_linear(lw.ffn_up_shexp,   x_in_off, L.up,   M, s_ffn, h, 0u, 1.0f);
                    }
                }
                barrier();

                // Step 2: Top-K Softmax + Shared Expert (Down if fused_sh_gu, else SwiGLU) CONCURRENTLY!
                MoeTopkParamsHost tp { M, n_exp, top_k, gd.expert_weights_scale };
                [enc setComputePipelineState:pso_moe_topk_];
                [enc setBuffer:graph_scratch_ offset:L.moe_logits atIndex:0];
                [enc setBuffer:graph_scratch_ offset:L.moe_ids    atIndex:1];
                [enc setBuffer:graph_scratch_ offset:L.moe_w      atIndex:2];
                [enc setBytes:&tp length:sizeof(tp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                if (has_sh) {
                    if (fused_sh_gu) {
                        enc_linear(lw.ffn_down_shexp, L.act, L.moe_sh_out, M, h, s_ffn, 0u, 1.0f);
                    } else {
                        uint32_t n_el = M * s_ffn;
                        [enc setComputePipelineState:pso_swiglu_];
                        [enc setBuffer:graph_scratch_ offset:L.gate atIndex:0];
                        [enc setBuffer:graph_scratch_ offset:L.up   atIndex:1];
                        [enc setBuffer:graph_scratch_ offset:L.act  atIndex:2];
                        [enc setBytes:&n_el length:sizeof(n_el) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((n_el + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                }
                barrier();

                // Step 3: Routed Experts Gate+Up+SwiGLU (NR=2!) + Shared Expert Down (if not already done) CONCURRENTLY!
                const bool merged_gu = (lw.ffn_gate_up_exps.data != nullptr);
                const TensorType tg = merged_gu ? lw.ffn_gate_up_exps.type : lw.ffn_gate_exps.type;
                const TensorType tu = merged_gu ? lw.ffn_gate_up_exps.type : lw.ffn_up_exps.type;
                const uint64_t rsg = tensor_row_bytes(tg, h);
                const uint64_t rsu = tensor_row_bytes(tu, h);
                const uint64_t wg_off = merged_gu ? woff(lw.ffn_gate_up_exps) : woff(lw.ffn_gate_exps);
                const uint64_t wu_off = merged_gu ? (woff(lw.ffn_gate_up_exps) + uint64_t(e_ffn) * rsg) : woff(lw.ffn_up_exps);
                const uint64_t eg_str = uint64_t(merged_gu ? (2u * e_ffn) : e_ffn) * rsg;
                const uint64_t eu_str = uint64_t(merged_gu ? (2u * e_ffn) : e_ffn) * rsu;
                MoeGateUpParamsHost gup { wg_off, wu_off, eg_str, eu_str, rsg, rsu, M, top_k, e_ffn, h };
                [enc setComputePipelineState:pso_moe_gu_[tensor_type_to_slot(tg)][tensor_type_to_slot(tu)]];
                [enc setBuffer:graph_wbuf_    offset:0         atIndex:0];
                [enc setBuffer:graph_scratch_ offset:x_in_off  atIndex:1];
                [enc setBuffer:graph_scratch_ offset:L.moe_ids atIndex:2];
                [enc setBuffer:graph_scratch_ offset:L.moe_act atIndex:3];
                [enc setBytes:&gup length:sizeof(gup) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((e_ffn + 1u) / 2u, top_k, M) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                if (has_sh && !fused_sh_gu) {
                    enc_linear(lw.ffn_down_shexp, L.act, L.moe_sh_out, M, h, s_ffn, 0u, 1.0f);
                }
                barrier();

                // Step 4: Routed Experts Down (NR=2!) + Fused Weighted Accum + Shared Expert Gate + Residual Add!
                const uint64_t rsd = tensor_row_bytes(lw.ffn_down_exps.type, e_ffn);
                MoeDownParamsHost mdp {
                    woff(lw.ffn_down_exps), uint64_t(h) * rsd, rsd,
                    M, top_k, e_ffn, h,
                    has_sh ? 1u : 0u, has_sh_gate ? 1u : 0u, add_residual ? 1u : 0u, res_scale
                };
                [enc setComputePipelineState:pso_moe_down_[tensor_type_to_slot(lw.ffn_down_exps.type)]];
                [enc setBuffer:graph_wbuf_    offset:0             atIndex:0];
                [enc setBuffer:graph_scratch_ offset:L.moe_act     atIndex:1];
                [enc setBuffer:graph_scratch_ offset:L.moe_ids     atIndex:2];
                [enc setBuffer:graph_scratch_ offset:L.moe_w       atIndex:3];
                [enc setBuffer:graph_scratch_ offset:L.moe_sh_out  atIndex:4];
                [enc setBuffer:graph_scratch_ offset:L.moe_sh_gate atIndex:5];
                [enc setBuffer:graph_scratch_ offset:out_off       atIndex:6];
                [enc setBytes:&mdp length:sizeof(mdp) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake((h + 1u) / 2u, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                barrier();
            };

            auto enc_hc_norm = [&](size_t in_off, const GraphTensorRef& w, size_t out_off, uint32_t m_cnt) {
                HcNormParamsHost np { woff(w), m_cnt, hc, h, gd.rms_eps };
                [enc setComputePipelineState:pso_hc_norm_];
                [enc setBuffer:graph_scratch_ offset:in_off  atIndex:0];
                [enc setBuffer:graph_wbuf_    offset:0       atIndex:1];
                [enc setBuffer:graph_scratch_ offset:out_off atIndex:2];
                [enc setBytes:&np length:sizeof(np) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(hc, m_cnt, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            };

            // Returns true if inject scalars are stored inline at L.hc_lo_raw[m*(hc_lr+hc) + hc_lr..+hc-1]
            auto enc_hc_mix = [&](size_t in_hc_off, uint32_t m_cnt,
                                  const GraphTensorRef& w_norm, const GraphTensorRef& w_down,
                                  const GraphTensorRef& w_up, const GraphTensorRef& w_inj,
                                  const GraphTensorRef& w_down_inj, size_t out_mixed_off, size_t out_inj_off) -> bool {
                const float inv_hc = 1.0f / static_cast<float>(hc);
                enc_hc_norm(in_hc_off, w_norm, L.hc_xn, m_cnt);
                barrier();
                const bool merged_di = (w_down_inj.data != nullptr);
                if (merged_di) {
                    enc_linear(w_down_inj, L.hc_xn, L.hc_lo_raw, m_cnt, hc_lr + hc, hc_dim, 0u, inv_hc);
                    barrier();
                    if (m_cnt < 8u && w_up.type == TensorType::Q4_0 && (hc_lr % 32u) == 0 && pso_hc_up_collapse_q4_ != nil) {
                        HcUpCollapseParamsHost ucp { woff(w_up), m_cnt, hc, h, hc_lr, hc_lr + hc, inv_hc };
                        [enc setComputePipelineState:pso_hc_up_collapse_q4_];
                        [enc setBuffer:graph_wbuf_    offset:0             atIndex:0];
                        [enc setBuffer:graph_scratch_ offset:L.hc_lo_raw   atIndex:1];
                        [enc setBuffer:graph_scratch_ offset:L.hc_xn       atIndex:2];
                        [enc setBuffer:graph_scratch_ offset:out_mixed_off atIndex:3];
                        [enc setBytes:&ucp length:sizeof(ucp) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(h, m_cnt, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        barrier();
                        return true;
                    }
                    HcSplitSiluParamsHost sp { m_cnt, hc_lr, hc, out_inj_off ? 1u : 0u };
                    const uint32_t tot = m_cnt * (hc_lr + (out_inj_off ? hc : 0u));
                    [enc setComputePipelineState:pso_hc_split_silu_];
                    [enc setBuffer:graph_scratch_ offset:L.hc_lo_raw  atIndex:0];
                    [enc setBuffer:graph_scratch_ offset:L.hc_lo      atIndex:1];
                    [enc setBuffer:graph_scratch_ offset:out_inj_off  atIndex:2];
                    [enc setBytes:&sp length:sizeof(sp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((tot + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barrier();
                } else {
                    enc_linear(w_down, L.hc_xn, L.hc_lo_raw, m_cnt, hc_lr, hc_dim, 0u, inv_hc);
                    if (out_inj_off && w_inj.data) {
                        enc_linear(w_inj, L.hc_xn, out_inj_off, m_cnt, hc, hc_dim, 0u, inv_hc);
                    }
                    barrier();
                    if (m_cnt < 8u && w_up.type == TensorType::Q4_0 && (hc_lr % 32u) == 0 && pso_hc_up_collapse_q4_ != nil) {
                        HcUpCollapseParamsHost ucp { woff(w_up), m_cnt, hc, h, hc_lr, hc_lr, inv_hc };
                        [enc setComputePipelineState:pso_hc_up_collapse_q4_];
                        [enc setBuffer:graph_wbuf_    offset:0             atIndex:0];
                        [enc setBuffer:graph_scratch_ offset:L.hc_lo_raw   atIndex:1];
                        [enc setBuffer:graph_scratch_ offset:L.hc_xn       atIndex:2];
                        [enc setBuffer:graph_scratch_ offset:out_mixed_off atIndex:3];
                        [enc setBytes:&ucp length:sizeof(ucp) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(h, m_cnt, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        barrier();
                        return false;
                    }
                    HcSplitSiluParamsHost sp { m_cnt, hc_lr, hc, 0u };
                    const uint32_t tot = m_cnt * hc_lr;
                    [enc setComputePipelineState:pso_hc_split_silu_];
                    [enc setBuffer:graph_scratch_ offset:L.hc_lo_raw atIndex:0];
                    [enc setBuffer:graph_scratch_ offset:L.hc_lo     atIndex:1];
                    [enc setBuffer:graph_scratch_ offset:L.hc_inj    atIndex:2];
                    [enc setBytes:&sp length:sizeof(sp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((tot + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barrier();
                }
                enc_linear(w_up, L.hc_lo, L.hc_gate, m_cnt, hc_dim, hc_lr, 0u, 1.0f);
                barrier();
                HcGateCollapseParamsHost gcp { m_cnt, hc, h, inv_hc };
                [enc setComputePipelineState:pso_hc_gate_collapse_];
                [enc setBuffer:graph_scratch_ offset:L.hc_xn       atIndex:0];
                [enc setBuffer:graph_scratch_ offset:L.hc_gate     atIndex:1];
                [enc setBuffer:graph_scratch_ offset:out_mixed_off atIndex:2];
                [enc setBytes:&gcp length:sizeof(gcp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((m_cnt * h + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();
                return false;
            };

            auto enc_hc_combine = [&](size_t blk_out_off, uint32_t m_cnt, bool inj_inline_in_raw) {
                HcCombineParamsHost cp {
                    m_cnt, hc, h,
                    inj_inline_in_raw ? (hc_lr + hc) : hc,
                    inj_inline_in_raw ? hc_lr : 0u
                };
                [enc setComputePipelineState:pso_hc_combine_];
                [enc setBuffer:graph_scratch_ offset:L.res_hc                                atIndex:0];
                [enc setBuffer:graph_scratch_ offset:blk_out_off                           atIndex:1];
                [enc setBuffer:graph_scratch_ offset:(inj_inline_in_raw ? L.hc_lo_raw : L.hc_inj) atIndex:2];
                [enc setBytes:&cp length:sizeof(cp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((m_cnt * hc_dim + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();
            };

            auto enc_qk_rope_kv_and_gqa = [&](uint32_t kv_slot,
                                              size_t q_src_off, size_t q_dst_off,
                                              size_t k_off, size_t v_off, size_t attn_out_off,
                                              const GraphTensorRef& qn, const GraphTensorRef& kn,
                                              bool q_interleaved_gate,
                                              const LlmLayerGraphDesc* qsa_lw = nullptr,
                                              bool qsa_need_sparse = false) {
                const uint64_t kl_off = uint64_t(kv_slot) * kv_layer_stride;
                const uint64_t vl_off = kv_half_bytes + kl_off;
                const uint32_t rdims = gd.rope_dims ? gd.rope_dims : hd;
                const int32_t sect_d = std::max<int32_t>(1, gd.mrope_sections[0] + gd.mrope_sections[1] + gd.mrope_sections[2] + gd.mrope_sections[3]);
                uint32_t flg = 0u;
                if (gd.rope_neox || rp.pos_4d != nullptr) flg |= 1u;
                if (rp.pos_4d != nullptr && gd.use_imrope) flg |= 2u;
                if (qn.data) flg |= 4u;
                if (kn.data) flg |= 8u;
                if (is_q4_kv) flg |= 16u;
                if (q_interleaved_gate) flg |= 32u;

                QkRopeKvParamsHost qkp {
                    woff(qn), woff(kn), kl_off, vl_off,
                    M, rp.start_pos, nh, nkv, hd, rdims, rp.rope_base, flg,
                    gd.mrope_sections[0], gd.mrope_sections[1], gd.mrope_sections[2], sect_d,
                    gd.rope_theta, gd.rms_eps
                };
                [enc setComputePipelineState:pso_qk_rope_kv_];
                [enc setBuffer:graph_scratch_ offset:q_src_off atIndex:0];
                [enc setBuffer:graph_scratch_ offset:q_dst_off atIndex:1];
                [enc setBuffer:graph_scratch_ offset:k_off     atIndex:2];
                [enc setBuffer:graph_scratch_ offset:v_off     atIndex:3];
                [enc setBuffer:graph_wbuf_    offset:0         atIndex:4];
                [enc setBuffer:graph_scratch_ offset:L.pos4d   atIndex:5];
                [enc setBuffer:kv_buf         offset:0         atIndex:6];
                [enc setBytes:&qkp length:sizeof(qkp) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(nh + 2u * nkv, M, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                const bool do_qsa_k = (qsa_lw && qsa_buf != nil && qsa_lw->index_k_proj.data &&
                                       gd.indexer_kpool > 1u && kv_slot < rp.kv_cache->qsa_num_layers());
                const uint64_t qsa_raw_off  = do_qsa_k ? (uint64_t(kv_slot) * rp.kv_cache->raw_qsa_raw_layer_stride_bytes()) : 0ULL;
                const uint64_t qsa_pool_off = do_qsa_k ? (rp.kv_cache->raw_qsa_pool_base_offset_bytes() + uint64_t(kv_slot) * rp.kv_cache->raw_qsa_pool_layer_stride_bytes()) : 0ULL;
                if (do_qsa_k) {
                    QsaKrawParamsHost krp { qsa_raw_off, M, rp.start_pos, gd.indexer_head_size };
                    [enc setComputePipelineState:pso_qsa_kraw_];
                    [enc setBuffer:graph_scratch_ offset:L.qsa_kraw atIndex:0];
                    [enc setBuffer:qsa_buf        offset:0          atIndex:1];
                    [enc setBytes:&krp length:sizeof(krp) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake((M * gd.indexer_head_size + 255u) / 256u, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    if (qsa_need_sparse) {
                        QsaQnormParamsHost qnp {
                            woff(qsa_lw->index_q_norm), M, gd.indexer_n_head, gd.indexer_head_size,
                            rdims, rp.rope_base, gd.rope_theta, gd.rms_eps
                        };
                        [enc setComputePipelineState:pso_qsa_qnorm_];
                        [enc setBuffer:graph_scratch_ offset:L.qsa_q atIndex:0];
                        [enc setBuffer:graph_wbuf_    offset:0       atIndex:1];
                        [enc setBytes:&qnp length:sizeof(qnp) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(gd.indexer_n_head, M, 1)
                            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    }
                    barrier_qsa();
                    const uint32_t p_first = rp.start_pos / gd.indexer_kpool;
                    const uint32_t p_end   = (rp.start_pos + M) / gd.indexer_kpool;
                    if (p_end > p_first) {
                        const int32_t rope_delta = static_cast<int32_t>(rp.rope_base) - static_cast<int32_t>(rp.start_pos);
                        QsaKpoolParamsHost kpp {
                            qsa_raw_off, qsa_pool_off, woff(qsa_lw->index_k_norm),
                            p_first, p_end - p_first, gd.indexer_kpool, gd.indexer_head_size,
                            rdims, rope_delta, gd.rope_theta, gd.rms_eps
                        };
                        [enc setComputePipelineState:pso_qsa_kpool_];
                        [enc setBuffer:qsa_buf     offset:0 atIndex:0];
                        [enc setBuffer:graph_wbuf_ offset:0 atIndex:1];
                        [enc setBytes:&kpp length:sizeof(kpp) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(p_end - p_first, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        barrier_qsa();
                    }
                }
                barrier_kv();

                if (do_qsa_k && qsa_need_sparse && gqa_qsa_pso != nil) {
                    const uint32_t n_top_pool = std::max<uint32_t>(1u, gd.indexer_top_k / gd.indexer_kpool);
                    const uint32_t max_pools  = std::max<uint32_t>(1u, graph_max_ctx_ / gd.indexer_kpool);
                    QsaTopkParamsHost tkp {
                        qsa_pool_off, M, rp.start_pos, gd.indexer_n_head, gd.indexer_head_size,
                        gd.indexer_kpool, n_top_pool, max_pools,
                        1.0f / std::sqrt(static_cast<float>(gd.indexer_head_size))
                    };
                    [enc setComputePipelineState:pso_qsa_topk_];
                    [enc setBuffer:graph_scratch_ offset:L.qsa_q         atIndex:0];
                    [enc setBuffer:qsa_buf        offset:0               atIndex:1];
                    [enc setBuffer:graph_scratch_ offset:L.qsa_scores    atIndex:2];
                    [enc setBuffer:graph_scratch_ offset:L.qsa_sel_pools atIndex:3];
                    [enc setBuffer:graph_scratch_ offset:L.qsa_sel_cnt   atIndex:4];
                    [enc setBytes:&tkp length:sizeof(tkp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barrier();

                    GqaQsaParamsHost gqp {
                        kl_off, vl_off, M, rp.start_pos, nh, nkv, hd, is_q4_kv,
                        gd.indexer_kpool, n_top_pool, attn_scale
                    };
                    [enc setComputePipelineState:gqa_qsa_pso];
                    [enc setBuffer:graph_scratch_ offset:q_dst_off       atIndex:0];
                    [enc setBuffer:kv_buf         offset:0               atIndex:1];
                    [enc setBuffer:graph_scratch_ offset:L.qsa_sel_pools atIndex:2];
                    [enc setBuffer:graph_scratch_ offset:L.qsa_sel_cnt   atIndex:3];
                    [enc setBuffer:graph_scratch_ offset:attn_out_off    atIndex:4];
                    [enc setBytes:&gqp length:sizeof(gqp) atIndex:5];
                    [enc setThreadgroupMemoryLength:(8u * hd * sizeof(float)) atIndex:0];
                    [enc dispatchThreadgroups:MTLSizeMake(nh, M, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    GqaParamsHost gqp { kl_off, vl_off, M, rp.start_pos, nh, nkv, hd, is_q4_kv, attn_scale };
                    if (M >= 16u && gqa_flash_pso != nil) {
                        [enc setComputePipelineState:gqa_flash_pso];
                        [enc setBuffer:graph_scratch_ offset:q_dst_off    atIndex:0];
                        [enc setBuffer:kv_buf         offset:0            atIndex:1];
                        [enc setBuffer:graph_scratch_ offset:attn_out_off atIndex:2];
                        [enc setBytes:&gqp length:sizeof(gqp) atIndex:3];
                        [enc setThreadgroupMemoryLength:(16u * hd * sizeof(uint16_t)) atIndex:0];
                        [enc dispatchThreadgroups:MTLSizeMake(nh, (M + 7u) / 8u, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else {
                        [enc setComputePipelineState:gqa_pso];
                        [enc setBuffer:graph_scratch_ offset:q_dst_off    atIndex:0];
                        [enc setBuffer:kv_buf         offset:0            atIndex:1];
                        [enc setBuffer:graph_scratch_ offset:attn_out_off atIndex:2];
                        [enc setBytes:&gqp length:sizeof(gqp) atIndex:3];
                        [enc setThreadgroupMemoryLength:(8u * hd * sizeof(float)) atIndex:0];
                        [enc dispatchThreadgroups:MTLSizeMake(nh, M, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                }
                barrier();
            };

            const uint32_t conv_ch = gd.hybrid_lfm2
                ? h : (2u * gd.ssm_n_k_heads * gd.ssm_head_k_dim + gd.ssm_n_v_heads * gd.ssm_head_v_dim);
            const uint32_t value_dim = gd.ssm_n_v_heads * gd.ssm_head_v_dim;
            const size_t rec_stride = rp.kv_cache->recurrent_layer_stride();
            const size_t rec_conv_elems = rp.kv_cache->recurrent_conv_elems();

            auto enc_deltanet_layer = [&](const LlmLayerGraphDesc& lw, size_t att_in, const GraphTensorRef& att_rms,
                                          size_t out_dst, uint32_t out_mode, bool use_sigmoid_gate) {
                const bool merged_qkvz = (lw.ssm_qkv_gate.data != nullptr);
                const bool merged_ba   = (lw.ssm_beta_alpha.data != nullptr);
                if (merged_qkvz) {
                    enc_linear(lw.ssm_qkv_gate, att_in, L.big, M, conv_ch + value_dim, h, 0u, 1.0f, {}, att_rms);
                } else {
                    enc_linear(lw.ssm_qkv, att_in, L.big,  M, conv_ch,   h, 0u, 1.0f, {}, att_rms);
                    enc_linear(lw.ssm_z,   att_in, L.mid1, M, value_dim, h, 0u, 1.0f, {}, att_rms);
                }
                if (merged_ba) {
                    enc_linear(lw.ssm_beta_alpha, att_in, L.beta, M, 2u * gd.ssm_n_v_heads, h, 0u, 1.0f, {}, att_rms);
                } else {
                    enc_linear(lw.ssm_beta,  att_in, L.beta,  M, gd.ssm_n_v_heads, h, 0u, 1.0f, {}, att_rms);
                    enc_linear(lw.ssm_alpha, att_in, L.alpha, M, gd.ssm_n_v_heads, h, 0u, 1.0f, {}, att_rms);
                }
                barrier();

                const uint64_t cs_off = uint64_t(lw.slot) * rec_stride;
                const uint64_t s_off  = cs_off + rec_conv_elems;
                const uint32_t save_s0 = (rec_snap_buf != nil) ? 1u : 0u;
                Q35ConvL2ParamsHost cl2 {
                    woff(lw.ssm_conv1d), cs_off, M, conv_ch, gd.ssm_conv_kernel,
                    gd.ssm_n_k_heads, gd.ssm_n_v_heads, gd.ssm_head_k_dim, gd.ssm_head_v_dim,
                    merged_qkvz ? (conv_ch + value_dim) : conv_ch, save_s0, gd.rms_eps
                };
                [enc setComputePipelineState:pso_q35_convl2_];
                [enc setBuffer:graph_scratch_ offset:L.big      atIndex:0];
                [enc setBuffer:graph_wbuf_    offset:0          atIndex:1];
                [enc setBuffer:rec_buf        offset:0          atIndex:2];
                [enc setBuffer:graph_scratch_ offset:L.conv_out atIndex:3];
                [enc setBytes:&cl2 length:sizeof(cl2) atIndex:4];
                [enc setBuffer:(rec_snap_buf ? rec_snap_buf : rec_buf) offset:0 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(2u * gd.ssm_n_k_heads + gd.ssm_n_v_heads, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                barrier_rec();

                Q35DeltaFusedParamsHost dp {
                    s_off, woff(lw.ssm_dt_bias), woff(lw.ssm_a), woff(lw.ssm_norm),
                    M, conv_ch, gd.ssm_n_k_heads, gd.ssm_n_v_heads, gd.ssm_head_k_dim, gd.ssm_head_v_dim,
                    merged_ba ? (2u * gd.ssm_n_v_heads) : gd.ssm_n_v_heads,
                    merged_ba ? gd.ssm_n_v_heads : 0u, save_s0,
                    1.0f / std::sqrt(static_cast<float>(gd.ssm_head_v_dim)), gd.rms_eps
                };
                [enc setComputePipelineState:pso_q35_dmulti_];
                [enc setBuffer:graph_scratch_ offset:L.conv_out                    atIndex:0];
                [enc setBuffer:graph_scratch_ offset:(merged_ba ? L.beta : L.alpha) atIndex:1];
                [enc setBuffer:graph_scratch_ offset:L.beta                        atIndex:2];
                [enc setBuffer:graph_wbuf_    offset:0                             atIndex:3];
                [enc setBuffer:rec_buf        offset:0                             atIndex:4];
                [enc setBuffer:graph_scratch_ offset:L.mid2                        atIndex:5];
                [enc setBytes:&dp length:sizeof(dp) atIndex:6];
                [enc setBuffer:(rec_snap_buf ? rec_snap_buf : rec_buf) offset:0    atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(gd.ssm_n_v_heads * gd.ssm_head_v_dim, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                barrier_rec();

                Q35GatedNormParamsHost gnp {
                    woff(lw.ssm_norm), M, gd.ssm_n_v_heads, gd.ssm_head_v_dim,
                    merged_qkvz ? (conv_ch + value_dim) : value_dim,
                    merged_qkvz ? conv_ch : 0u,
                    use_sigmoid_gate ? 1u : 0u, gd.rms_eps
                };
                [enc setComputePipelineState:pso_q35_gnorm_];
                [enc setBuffer:graph_scratch_ offset:L.mid2                        atIndex:0];
                [enc setBuffer:graph_scratch_ offset:(merged_qkvz ? L.big : L.mid1) atIndex:1];
                [enc setBuffer:graph_wbuf_    offset:0                             atIndex:2];
                [enc setBytes:&gnp length:sizeof(gnp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(M * gd.ssm_n_v_heads, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                barrier();

                enc_linear(lw.ssm_out, L.mid2, out_dst, M, h, value_dim, out_mode, 1.0f);
                barrier();
            };

            if (gd.is_qwen4) {
                HcInitParamsHost hip { M, hc, h };
                [enc setComputePipelineState:pso_hc_init_];
                [enc setBuffer:graph_scratch_ offset:L.x      atIndex:0];
                [enc setBuffer:graph_scratch_ offset:L.res_hc atIndex:1];
                [enc setBytes:&hip length:sizeof(hip) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((M * hc_dim + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();

                for (uint32_t l = 0; l < gd.n_layers; ++l) {
                    const auto& lw = graph_layers_[l];

                    // Optional PLE Engram residual injection at layer 1
                    if (gd.has_ple && l == gd.ple_layer && rp.ple_emb && ple_buf != nil) {
                        enc_linear(lw.ple_key,   L.ple_emb, L.big, M, hc_dim, gd.ple_dim, 0u, 1.0f);
                        enc_linear(lw.ple_value, L.ple_emb, L.x,   M, h,      gd.ple_dim, 0u, 1.0f);
                        enc_hc_norm(L.res_hc, lw.ple_norm_query, L.hc_gate, M);
                        barrier();
                        enc_hc_norm(L.big, lw.ple_norm_key, L.hc_xn, M);
                        barrier();
                        PleGateParamsHost pgp { M, hc, h, 1.0f / std::sqrt(static_cast<float>(h)) };
                        [enc setComputePipelineState:pso_ple_gate_];
                        [enc setBuffer:graph_scratch_ offset:L.hc_xn   atIndex:0];
                        [enc setBuffer:graph_scratch_ offset:L.hc_gate atIndex:1];
                        [enc setBuffer:graph_scratch_ offset:L.x       atIndex:2];
                        [enc setBuffer:graph_scratch_ offset:L.big     atIndex:3];
                        [enc setBytes:&pgp length:sizeof(pgp) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(hc, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        barrier();
                        enc_hc_norm(L.big, lw.ple_norm_conv, L.hc_xn, M);
                        barrier();
                        const uint32_t hist = (gd.ple_conv_kernel - 1u) * gd.ple_ngram_size;
                        PleConvParamsHost pcp {
                            woff(lw.ple_conv1d), M, hc_dim, gd.ple_conv_kernel, gd.ple_ngram_size, hist,
                            (lw.ple_conv1d.type == TensorType::F16) ? 1u : 0u,
                            (ple_snap_buf != nil) ? 1u : 0u
                        };
                        [enc setComputePipelineState:pso_ple_conv_];
                        [enc setBuffer:graph_scratch_ offset:L.hc_xn  atIndex:0];
                        [enc setBuffer:graph_scratch_ offset:L.big    atIndex:1];
                        [enc setBuffer:graph_wbuf_    offset:0        atIndex:2];
                        [enc setBuffer:ple_buf        offset:0        atIndex:3];
                        [enc setBuffer:graph_scratch_ offset:L.res_hc atIndex:4];
                        [enc setBytes:&pcp length:sizeof(pcp) atIndex:5];
                        [enc setBuffer:(ple_snap_buf ? ple_snap_buf : ple_buf) offset:0 atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake((hc_dim + 127u) / 128u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        barrier_ple();
                    }

                    // Pre-attention HC mixer -> L.x [M, h] + inject
                    const bool att_inj_raw = enc_hc_mix(L.res_hc, M, lw.hc_attn_norm, lw.hc_attn_down, lw.hc_attn_up,
                                                        lw.hc_attn_inject, lw.hc_attn_down_inject, L.x, L.hc_inj);

                    if (lw.is_recurrent) {
                        enc_deltanet_layer(lw, L.x, GraphTensorRef{}, L.xn, 0u, /*use_sigmoid_gate=*/true);
                    } else {
                        const bool has_qsa = (qsa_buf != nil && lw.index_k_proj.data && lw.index_q_proj.data &&
                                              gd.indexer_kpool > 1u && lw.slot < rp.kv_cache->qsa_num_layers());
                        const uint32_t n_top_pool = (gd.indexer_kpool > 0) ? std::max<uint32_t>(1u, gd.indexer_top_k / gd.indexer_kpool) : 0u;
                        const bool need_qsa_sparse = has_qsa && ((rp.start_pos + M) / gd.indexer_kpool > n_top_pool);
                        enc_linear(lw.wq, L.x, L.big,  M, 2u * q_dim, h, 0u, 1.0f);
                        enc_linear(lw.wk, L.x, L.kbuf, M, kv_dim,     h, 0u, 1.0f);
                        enc_linear(lw.wv, L.x, L.vbuf, M, kv_dim,     h, 0u, 1.0f);
                        if (has_qsa) {
                            enc_linear(lw.index_k_proj, L.x, L.qsa_kraw, M, gd.indexer_head_size, h, 0u, 1.0f);
                            if (need_qsa_sparse) {
                                enc_linear(lw.index_q_proj, L.x, L.qsa_q, M, gd.indexer_n_head * gd.indexer_head_size, h, 0u, 1.0f);
                            }
                        }
                        barrier();
                        enc_qk_rope_kv_and_gqa(lw.slot, L.big, L.mid2, L.kbuf, L.vbuf, L.mid1,
                                               lw.q_norm, lw.k_norm, /*q_interleaved_gate=*/true,
                                               has_qsa ? &lw : nullptr, need_qsa_sparse);
                        MulSigGateParamsHost msg { M, nh, hd };
                        [enc setComputePipelineState:pso_mul_sig_ig_];
                        [enc setBuffer:graph_scratch_ offset:L.mid1 atIndex:0];
                        [enc setBuffer:graph_scratch_ offset:L.big  atIndex:1];
                        [enc setBytes:&msg length:sizeof(msg) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake((hd + 31u) / 32u, nh, M)
                            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        barrier();
                        enc_linear(lw.wo, L.mid1, L.xn, M, h, q_dim, 0u, 1.0f);
                        barrier();
                    }
                    enc_hc_combine(L.xn, M, att_inj_raw);

                    // Pre-FFN HC mixer -> L.x [M, h] + inject
                    const bool ffn_inj_raw = enc_hc_mix(L.res_hc, M, lw.hc_ffn_norm, lw.hc_ffn_down, lw.hc_ffn_up,
                                                        lw.hc_ffn_inject, lw.hc_ffn_down_inject, L.x, L.hc_inj);
                    if (gd.is_moe && lw.ffn_gate_inp.data) {
                        enc_moe_ffn(lw, L.x, L.xn, /*add_residual=*/false, 1.0f);
                    } else {
                        enc_linear(lw.w_gate, L.x, L.gate, M, ffn, h, 0u, 1.0f);
                        enc_linear(lw.w_up,   L.x, L.up,   M, ffn, h, 0u, 1.0f);
                        barrier();
                        uint32_t n_el = M * ffn;
                        [enc setComputePipelineState:pso_swiglu_];
                        [enc setBuffer:graph_scratch_ offset:L.gate atIndex:0];
                        [enc setBuffer:graph_scratch_ offset:L.up   atIndex:1];
                        [enc setBuffer:graph_scratch_ offset:L.act  atIndex:2];
                        [enc setBytes:&n_el length:sizeof(n_el) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((n_el + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        barrier();
                        enc_linear(lw.w_down, L.act, L.xn, M, h, ffn, 0u, 1.0f);
                        barrier();
                    }
                    enc_hc_combine(L.xn, M, ffn_inj_raw);
                }
            } else for (uint32_t l = 0; l < gd.n_layers; ++l) {
                const auto& lw = graph_layers_[l];
                const size_t att_in = fuse_rms_decode ? L.x : L.xn;
                const GraphTensorRef att_rms = fuse_rms_decode ? lw.attn_norm : GraphTensorRef{};
                if (!fuse_rms_decode) {
                    enc_rmsnorm(L.x, lw.attn_norm, L.xn, M, h);
                    barrier();
                }

                if (gd.hybrid_qwen35) {
                    if (lw.is_recurrent) {
                        enc_deltanet_layer(lw, att_in, att_rms, L.x, 1u, /*use_sigmoid_gate=*/false);
                    } else {
                        enc_linear(lw.wq, att_in, L.big,  M, 2u * q_dim, h, 0u, 1.0f, {}, att_rms);
                        enc_linear(lw.wk, att_in, L.kbuf, M, kv_dim,     h, 0u, 1.0f, {}, att_rms);
                        enc_linear(lw.wv, att_in, L.vbuf, M, kv_dim,     h, 0u, 1.0f, {}, att_rms);
                        barrier();

                        enc_qk_rope_kv_and_gqa(lw.slot, L.big, L.mid2, L.kbuf, L.vbuf, L.mid1,
                                               lw.q_norm, lw.k_norm, /*q_interleaved_gate=*/true);

                        MulSigGateParamsHost msg { M, nh, hd };
                        [enc setComputePipelineState:pso_mul_sig_ig_];
                        [enc setBuffer:graph_scratch_ offset:L.mid1 atIndex:0];
                        [enc setBuffer:graph_scratch_ offset:L.big  atIndex:1];
                        [enc setBytes:&msg length:sizeof(msg) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake((hd + 31u) / 32u, nh, M)
                            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        barrier();

                        enc_linear(lw.wo, L.mid1, L.x, M, h, q_dim, 1u, 1.0f);
                        barrier();
                    }
                    if (gd.is_moe && lw.ffn_gate_inp.data) {
                        enc_rmsnorm(L.x, lw.post_attn_norm, L.xn, M, h);
                        barrier();
                        enc_moe_ffn(lw, L.xn, L.x, /*add_residual=*/true, 1.0f);
                    } else {
                        enc_ffn(lw, lw.post_attn_norm, 1.0f);
                    }
                } else if (gd.hybrid_lfm2) {
                    if (lw.is_recurrent) {
                        enc_linear(lw.sc_in_proj, att_in, L.big, M, 3u * h, h, 0u, 1.0f, {}, att_rms);
                        barrier();
                        const uint64_t cs_off = uint64_t(lw.slot) * rec_stride;
                        const uint64_t snap_l_off = uint64_t(lw.slot) * rec_conv_elems;
                        Lfm2ConvParamsHost lp {
                            woff(lw.sc_conv), cs_off, M, h, gd.ssm_conv_kernel,
                            (rp.out_rec_step_snapshots != nullptr) ? 1u : 0u,
                            snap_l_off, rp.kv_cache->recurrent_floats()
                        };
                        [enc setComputePipelineState:pso_lfm2_conv_];
                        [enc setBuffer:graph_scratch_ offset:L.big      atIndex:0];
                        [enc setBuffer:graph_wbuf_    offset:0          atIndex:1];
                        [enc setBuffer:rec_buf        offset:0          atIndex:2];
                        [enc setBuffer:graph_scratch_ offset:L.mid1     atIndex:3];
                        [enc setBuffer:graph_scratch_ offset:L.rec_snap atIndex:4];
                        [enc setBytes:&lp length:sizeof(lp) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake((h + 127u) / 128u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        barrier_rec();

                        enc_linear(lw.sc_out_proj, L.mid1, L.x, M, h, h, 1u, 1.0f);
                        barrier();
                    } else {
                        enc_linear(lw.wq, att_in, L.big,  M, q_dim,  h, 0u, 1.0f, {}, att_rms);
                        enc_linear(lw.wk, att_in, L.kbuf, M, kv_dim, h, 0u, 1.0f, {}, att_rms);
                        enc_linear(lw.wv, att_in, L.vbuf, M, kv_dim, h, 0u, 1.0f, {}, att_rms);
                        barrier();
                        enc_qk_rope_kv_and_gqa(lw.slot, L.big, L.big, L.kbuf, L.vbuf, L.mid1,
                                               lw.q_norm, lw.k_norm, false);
                        enc_linear(lw.wo, L.mid1, L.x, M, h, q_dim, 1u, 1.0f);
                        barrier();
                    }
                    enc_ffn(lw, lw.ffn_norm, 1.0f);
                } else {
                    enc_linear(lw.wq, att_in, L.big,  M, q_dim,  h, lw.bq.data ? 2u : 0u, 1.0f, lw.bq, att_rms);
                    enc_linear(lw.wk, att_in, L.kbuf, M, kv_dim, h, lw.bk.data ? 2u : 0u, 1.0f, lw.bk, att_rms);
                    enc_linear(lw.wv, att_in, L.vbuf, M, kv_dim, h, lw.bv.data ? 2u : 0u, 1.0f, lw.bv, att_rms);
                    barrier();

                    enc_qk_rope_kv_and_gqa(l, L.big, L.big, L.kbuf, L.vbuf, L.mid1,
                                           lw.q_norm, lw.k_norm, false);

                    enc_linear(lw.wo, L.mid1, L.x, M, h, q_dim, 1u, gd.scale_depth_factor);
                    barrier();
                    enc_ffn(lw, lw.ffn_norm, gd.scale_depth_factor);

                    if (has_ds && l < rp.deepstack_n_layers) {
                        DeepStackParamsHost dsp { rp.deepstack_offset, rp.deepstack_count, rp.deepstack_n_layers, l, h };
                        [enc setComputePipelineState:pso_ds_add_];
                        [enc setBuffer:graph_scratch_ offset:L.x      atIndex:0];
                        [enc setBuffer:graph_scratch_ offset:L.ds_buf atIndex:1];
                        [enc setBytes:&dsp length:sizeof(dsp) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake((h + 63u) / 64u, rp.deepstack_count, 1)
                            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        barrier();
                    }
                }
            }

            // Output Norm / Qwen4 HC Head Mixer + LM Head
            if (need_logits) {
                if (gd.is_qwen4) {
                    if (rp.out_argmax_all_m && do_gpu_argmax && M > 1u && M <= 4u) {
                        enc_hc_mix(L.res_hc, M, gd.hc_head_norm, gd.hc_head_down, gd.hc_head_up, {}, {}, L.x, 0);
                        const uint32_t lm_tgs = std::clamp<uint32_t>((gd.vocab_size + 7u) / 8u, 1u, 2048u);
                        LmArgmaxParamsHost lap { woff(gd.output_weight), 0ULL, gd.vocab_size, h, lm_tgs * 8u, M, gd.logit_scale };
                        [enc setComputePipelineState:pso_lm_argmax_m_[0][out_slot]];
                        [enc setBuffer:graph_wbuf_    offset:0         atIndex:0];
                        [enc setBuffer:graph_scratch_ offset:L.x       atIndex:1];
                        [enc setBuffer:graph_scratch_ offset:L.am_part atIndex:2];
                        [enc setBytes:&lap length:sizeof(lap) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(lm_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        barrier();
                        [enc setComputePipelineState:pso_argmax_s2_];
                        [enc setBuffer:graph_scratch_ offset:L.am_part atIndex:0];
                        [enc setBuffer:graph_scratch_ offset:L.am_out  atIndex:1];
                        [enc setBytes:&lm_tgs length:sizeof(lm_tgs) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(1, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else if (rp.compute_all_logits && M > 1u) {
                        enc_hc_mix(L.res_hc, M, gd.hc_head_norm, gd.hc_head_down, gd.hc_head_up, {}, {}, L.x, 0);
                        enc_linear(gd.output_weight, L.x, L.logits, M, gd.vocab_size, h, 0u, gd.logit_scale);
                    } else {
                        const size_t last_hc_off = L.res_hc + size_t(M - 1u) * hc_dim * sizeof(float);
                        enc_hc_mix(last_hc_off, 1u, gd.hc_head_norm, gd.hc_head_down, gd.hc_head_up, {}, {}, L.xn, 0);
                        if (do_gpu_argmax) {
                            const uint32_t lm_tgs = std::clamp<uint32_t>((gd.vocab_size + 15u) / 16u, 1u, 2048u);
                            LmArgmaxParamsHost lap { woff(gd.output_weight), 0ULL, gd.vocab_size, h, lm_tgs * 16u, 1u, gd.logit_scale };
                            [enc setComputePipelineState:pso_lm_argmax_[0][out_slot]];
                            [enc setBuffer:graph_wbuf_    offset:0         atIndex:0];
                            [enc setBuffer:graph_scratch_ offset:L.xn      atIndex:1];
                            [enc setBuffer:graph_scratch_ offset:L.am_part atIndex:2];
                            [enc setBytes:&lap length:sizeof(lap) atIndex:3];
                            [enc dispatchThreadgroups:MTLSizeMake(lm_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            barrier();
                            [enc setComputePipelineState:pso_argmax_s2_];
                            [enc setBuffer:graph_scratch_ offset:L.am_part atIndex:0];
                            [enc setBuffer:graph_scratch_ offset:L.am_out  atIndex:1];
                            [enc setBytes:&lm_tgs length:sizeof(lm_tgs) atIndex:2];
                            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        } else if (use_sparse) {
                            SparseMvParamsHost sp { woff(gd.output_weight), rp.num_active_logit_rows, h, gd.logit_scale };
                            [enc setComputePipelineState:pso_sparse_spec_[out_slot]];
                            [enc setBuffer:graph_wbuf_    offset:0         atIndex:0];
                            [enc setBuffer:graph_scratch_ offset:L.xn      atIndex:1];
                            [enc setBuffer:graph_scratch_ offset:L.row_ids atIndex:2];
                            [enc setBuffer:graph_scratch_ offset:L.logits  atIndex:3];
                            [enc setBytes:&sp length:sizeof(sp) atIndex:4];
                            [enc dispatchThreadgroups:MTLSizeMake(rp.num_active_logit_rows, 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        } else {
                            enc_linear(gd.output_weight, L.xn, L.logits, 1u, gd.vocab_size, h, 0u, gd.logit_scale);
                        }
                    }
                } else if (rp.compute_all_logits && M > 1u) {
                    enc_rmsnorm(L.x, gd.output_norm, L.xn, M, h);
                    barrier();
                    enc_linear(gd.output_weight, L.xn, L.logits, M, gd.vocab_size, h, 0u, gd.logit_scale);
                } else {
                    const size_t last_x_off = L.x + size_t(M - 1u) * h * sizeof(float);
                    if (do_gpu_argmax) {
                        const uint32_t lm_tgs = std::clamp<uint32_t>((gd.vocab_size + 15u) / 16u, 1u, 2048u);
                        LmArgmaxParamsHost lap { woff(gd.output_weight), woff(gd.output_norm), gd.vocab_size, h, lm_tgs * 16u, 1u, gd.logit_scale };
                        [enc setComputePipelineState:pso_lm_argmax_[1][out_slot]];
                        [enc setBuffer:graph_wbuf_    offset:0          atIndex:0];
                        [enc setBuffer:graph_scratch_ offset:last_x_off atIndex:1];
                        [enc setBuffer:graph_scratch_ offset:L.am_part  atIndex:2];
                        [enc setBytes:&lap length:sizeof(lap) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(lm_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        barrier();
                        [enc setComputePipelineState:pso_argmax_s2_];
                        [enc setBuffer:graph_scratch_ offset:L.am_part atIndex:0];
                        [enc setBuffer:graph_scratch_ offset:L.am_out  atIndex:1];
                        [enc setBytes:&lm_tgs length:sizeof(lm_tgs) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else if (use_sparse) {
                        enc_rmsnorm(last_x_off, gd.output_norm, L.xn, 1u, h);
                        barrier();
                        SparseMvParamsHost sp { woff(gd.output_weight), rp.num_active_logit_rows, h, gd.logit_scale };
                        [enc setComputePipelineState:pso_sparse_spec_[out_slot]];
                        [enc setBuffer:graph_wbuf_    offset:0         atIndex:0];
                        [enc setBuffer:graph_scratch_ offset:L.xn      atIndex:1];
                        [enc setBuffer:graph_scratch_ offset:L.row_ids atIndex:2];
                        [enc setBuffer:graph_scratch_ offset:L.logits  atIndex:3];
                        [enc setBytes:&sp length:sizeof(sp) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(rp.num_active_logit_rows, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    } else {
                        enc_linear(gd.output_weight, last_x_off, L.logits, 1u, gd.vocab_size, h, 0u, gd.logit_scale, {}, gd.output_norm);
                    }
                }
            }

            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted) return false;

            if (rp.out_h_nextn && gd.is_qwen4) {
                std::memcpy(rp.out_h_nextn, sb_bytes + L.res_hc, size_t(M) * hc_dim * sizeof(float));
            }
            if (rp.out_rec_step_snapshots && gd.hybrid_lfm2 && rp.kv_cache->recurrent_floats() > 0) {
                std::memcpy(rp.out_rec_step_snapshots, sb_bytes + L.rec_snap,
                            size_t(M) * rp.kv_cache->recurrent_floats() * sizeof(float));
            }
            if (do_gpu_argmax) {
                const uint32_t n_am = (rp.out_argmax_all_m && M > 1u) ? M : 1u;
                std::memcpy(rp.out_argmax_token, sb_bytes + L.am_out, size_t(n_am) * sizeof(uint32_t));
                *rp.out_argmax_computed = true;
            } else if (rp.out_logits) {
                const auto* gpu_logits = reinterpret_cast<const float*>(sb_bytes + L.logits);
                if (rp.compute_all_logits && M > 1u) {
                    std::memcpy(rp.out_logits, gpu_logits, size_t(M) * gd.vocab_size * sizeof(float));
                } else if (use_sparse) {
                    for (uint32_t k = 0; k < rp.num_active_logit_rows; ++k) {
                        const uint32_t rid = rp.active_logit_rows[k];
                        if (rid < gd.vocab_size) rp.out_logits[rid] = gpu_logits[rid];
                    }
                } else {
                    std::memcpy(rp.out_logits, gpu_logits, size_t(gd.vocab_size) * sizeof(float));
                }
            }
            return true;
        }
    }

    // Qwen4 Native blk.40 MTP (Multi-Token Prediction) Single-Command-Buffer GPU Pass
    bool forward_qwen4_mtp_graph(const Qwen4MtpRunParams& mp) override {
        if (!graph_ready_ || !graph_desc_.is_qwen4 || !graph_desc_.has_mtp || !is_foreground_.load(std::memory_order_relaxed)) {
            return false;
        }
        if (!mp.kv_cache || !mp.tok_embeds || !mp.h_in || mp.batch_m == 0 || mp.batch_m > graph_max_m_) {
            return false;
        }
        std::lock_guard<std::mutex> lk(gpu_mu_);
        id<MTLBuffer> kv_buf = bind_nocopy_cached(mp.kv_cache->raw_kv_mmap_base(), mp.kv_cache->raw_kv_total_bytes());
        if (!kv_buf) return false;
        id<MTLBuffer> qsa_buf = nil;
        if (graph_desc_.indexer_kpool > 1u && mp.kv_cache->raw_qsa_mmap_base()) {
            qsa_buf = bind_nocopy_cached(mp.kv_cache->raw_qsa_mmap_base(), mp.kv_cache->raw_qsa_total_bytes());
            if (!qsa_buf) return false;
        }

        const auto& gd = graph_desc_;
        const auto& L  = graph_layout_;
        const auto& ml = gd.mtp_layer;
        const uint32_t M      = mp.batch_m;
        const uint32_t h      = gd.hidden_dim;
        const uint32_t hc     = gd.hc_mult;
        const uint32_t hc_dim = hc * h;
        const uint32_t hc_lr  = gd.hc_low_rank;
        const uint32_t nh     = gd.n_heads;
        const uint32_t nkv    = gd.n_kv_heads;
        const uint32_t hd     = gd.head_dim;
        const uint32_t q_dim  = nh * hd;
        const uint32_t kv_dim = nkv * hd;
        const uint32_t ffn    = gd.ffn_dim;
        const uint32_t is_q4_kv = mp.kv_cache->is_q4_kv() ? 1u : 0u;
        const uint64_t kv_layer_stride = mp.kv_cache->raw_kv_layer_stride_bytes();
        const uint64_t kv_half_bytes   = mp.kv_cache->raw_kv_half_bytes();
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));
        const int out_slot = tensor_type_to_slot(gd.output_weight.type);

        id<MTLComputePipelineState> gqa_pso       = get_gqa_pso(hd);
        id<MTLComputePipelineState> gqa_flash_pso = (hd == 64u || hd == 128u) ? get_gqa_flash_pso(hd) : nil;
        id<MTLComputePipelineState> gqa_qsa_pso   = (qsa_buf != nil) ? get_gqa_qsa_pso(hd) : nil;
        if (!gqa_pso || !pso_mtp_eh_concat_) return false;

        auto* sb_bytes = static_cast<uint8_t*>([graph_scratch_ contents]);
        std::memcpy(sb_bytes + L.x,        mp.tok_embeds, size_t(M) * h * sizeof(float));
        std::memcpy(sb_bytes + L.mtp_h_in, mp.h_in,       size_t(M) * hc_dim * sizeof(float));

        auto woff = [&](const GraphTensorRef& ref) -> uint64_t {
            return ref.data ? static_cast<uint64_t>(static_cast<const uint8_t*>(ref.data) - graph_wbase_) : 0ULL;
        };

        @autoreleasepool {
            id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

            id<MTLResource> res_s = graph_scratch_;
            id<MTLResource> res_kv[2]  = { graph_scratch_, kv_buf };
            id<MTLResource> res_qsa[2] = { graph_scratch_, qsa_buf };
            auto barrier     = [&]() { [enc memoryBarrierWithResources:&res_s  count:1]; };
            auto barrier_kv  = [&]() { [enc memoryBarrierWithResources:res_kv  count:2]; };
            auto barrier_qsa = [&]() { [enc memoryBarrierWithResources:res_qsa count:2]; };

            auto enc_linear = [&](const GraphTensorRef& w, size_t x_off, size_t y_off,
                                  uint32_t m_cnt, uint32_t out_d, uint32_t in_d,
                                  uint32_t mode, float scale) {
                MvParamsHost mp_h { woff(w), 0ULL, 0ULL, m_cnt, out_d, in_d, mode, scale, gd.rms_eps };
                const bool is_float_t = (w.type == TensorType::F16 || w.type == TensorType::BF16 || w.type == TensorType::F32);
                const int slot = tensor_type_to_slot(w.type);
                if (m_cnt >= 8u && slot >= 0 && (is_float_t || (in_d % 32u == 0))) {
                    id<MTLComputePipelineState> gp = (m_cnt <= 10u) ? pso_gemm8x32_[slot] : pso_gemm32x32_[slot];
                    [enc setComputePipelineState:gp];
                    [enc setBuffer:graph_wbuf_    offset:0     atIndex:0];
                    [enc setBuffer:graph_scratch_ offset:x_off atIndex:1];
                    [enc setBuffer:graph_scratch_ offset:y_off atIndex:2];
                    [enc setBytes:&mp_h length:sizeof(mp_h) atIndex:3];
                    if (m_cnt <= 10u) {
                        [enc dispatchThreadgroups:MTLSizeMake((out_d + 31u) / 32u, (m_cnt + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    } else {
                        [enc dispatchThreadgroups:MTLSizeMake((out_d + 31u) / 32u, (m_cnt + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                } else {
                    id<MTLComputePipelineState> pso = nil;
                    if      (w.type == TensorType::Q4_0) pso = pso_q4_0_mv_[0];
                    else if (w.type == TensorType::Q4_1) pso = pso_q4_1_mv_[0];
                    else if (w.type == TensorType::Q5_0) pso = pso_q5_0_mv_[0];
                    else if (w.type == TensorType::Q8_0) pso = pso_q8_0_mv_[0];
                    else if (w.type == TensorType::Q2_K) pso = pso_q2_k_mv_[0];
                    else if (w.type == TensorType::Q3_K) pso = pso_q3_k_mv_[0];
                    else if (w.type == TensorType::Q4_K) pso = pso_q4_k_mv_[0];
                    else if (w.type == TensorType::Q5_K) pso = pso_q5_k_mv_[0];
                    else if (w.type == TensorType::Q6_K) pso = pso_q6_k_mv_[0];
                    else                                 pso = pso_float_mv_[0][slot];
                    [enc setComputePipelineState:pso];
                    [enc setBuffer:graph_wbuf_    offset:0     atIndex:0];
                    [enc setBuffer:graph_scratch_ offset:x_off atIndex:1];
                    [enc setBuffer:graph_scratch_ offset:y_off atIndex:2];
                    [enc setBytes:&mp_h length:sizeof(mp_h) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((out_d + 1u) / 2u, m_cnt, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
            };

            auto enc_hc_mix = [&](size_t in_hc_off, uint32_t m_cnt,
                                  const GraphTensorRef& w_norm, const GraphTensorRef& w_down,
                                  const GraphTensorRef& w_up, const GraphTensorRef& w_inj,
                                  const GraphTensorRef& w_down_inj, size_t out_mixed_off, size_t out_inj_off) -> bool {
                const float inv_hc = 1.0f / static_cast<float>(hc);
                HcNormParamsHost np { woff(w_norm), m_cnt, hc, h, gd.rms_eps };
                [enc setComputePipelineState:pso_hc_norm_];
                [enc setBuffer:graph_scratch_ offset:in_hc_off atIndex:0];
                [enc setBuffer:graph_wbuf_    offset:0         atIndex:1];
                [enc setBuffer:graph_scratch_ offset:L.hc_xn   atIndex:2];
                [enc setBytes:&np length:sizeof(np) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(hc, m_cnt, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier();
                const bool merged_di = (w_down_inj.data != nullptr);
                if (merged_di) {
                    enc_linear(w_down_inj, L.hc_xn, L.hc_lo_raw, m_cnt, hc_lr + hc, hc_dim, 0u, inv_hc);
                    barrier();
                    if (m_cnt < 8u && w_up.type == TensorType::Q4_0 && (hc_lr % 32u) == 0 && pso_hc_up_collapse_q4_ != nil) {
                        HcUpCollapseParamsHost ucp { woff(w_up), m_cnt, hc, h, hc_lr, hc_lr + hc, inv_hc };
                        [enc setComputePipelineState:pso_hc_up_collapse_q4_];
                        [enc setBuffer:graph_wbuf_    offset:0             atIndex:0];
                        [enc setBuffer:graph_scratch_ offset:L.hc_lo_raw   atIndex:1];
                        [enc setBuffer:graph_scratch_ offset:L.hc_xn       atIndex:2];
                        [enc setBuffer:graph_scratch_ offset:out_mixed_off atIndex:3];
                        [enc setBytes:&ucp length:sizeof(ucp) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(h, m_cnt, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        barrier();
                        return true;
                    }
                    HcSplitSiluParamsHost sp { m_cnt, hc_lr, hc, out_inj_off ? 1u : 0u };
                    const uint32_t tot = m_cnt * (hc_lr + (out_inj_off ? hc : 0u));
                    [enc setComputePipelineState:pso_hc_split_silu_];
                    [enc setBuffer:graph_scratch_ offset:L.hc_lo_raw atIndex:0];
                    [enc setBuffer:graph_scratch_ offset:L.hc_lo     atIndex:1];
                    [enc setBuffer:graph_scratch_ offset:out_inj_off atIndex:2];
                    [enc setBytes:&sp length:sizeof(sp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((tot + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barrier();
                } else {
                    enc_linear(w_down, L.hc_xn, L.hc_lo_raw, m_cnt, hc_lr, hc_dim, 0u, inv_hc);
                    if (out_inj_off && w_inj.data) enc_linear(w_inj, L.hc_xn, out_inj_off, m_cnt, hc, hc_dim, 0u, inv_hc);
                    barrier();
                    if (m_cnt < 8u && w_up.type == TensorType::Q4_0 && (hc_lr % 32u) == 0 && pso_hc_up_collapse_q4_ != nil) {
                        HcUpCollapseParamsHost ucp { woff(w_up), m_cnt, hc, h, hc_lr, hc_lr, inv_hc };
                        [enc setComputePipelineState:pso_hc_up_collapse_q4_];
                        [enc setBuffer:graph_wbuf_    offset:0             atIndex:0];
                        [enc setBuffer:graph_scratch_ offset:L.hc_lo_raw   atIndex:1];
                        [enc setBuffer:graph_scratch_ offset:L.hc_xn       atIndex:2];
                        [enc setBuffer:graph_scratch_ offset:out_mixed_off atIndex:3];
                        [enc setBytes:&ucp length:sizeof(ucp) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(h, m_cnt, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        barrier();
                        return false;
                    }
                    HcSplitSiluParamsHost sp { m_cnt, hc_lr, hc, 0u };
                    const uint32_t tot = m_cnt * hc_lr;
                    [enc setComputePipelineState:pso_hc_split_silu_];
                    [enc setBuffer:graph_scratch_ offset:L.hc_lo_raw atIndex:0];
                    [enc setBuffer:graph_scratch_ offset:L.hc_lo     atIndex:1];
                    [enc setBuffer:graph_scratch_ offset:L.hc_inj    atIndex:2];
                    [enc setBytes:&sp length:sizeof(sp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((tot + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barrier();
                }
                enc_linear(w_up, L.hc_lo, L.hc_gate, m_cnt, hc_dim, hc_lr, 0u, 1.0f);
                barrier();
                HcGateCollapseParamsHost gcp { m_cnt, hc, h, inv_hc };
                [enc setComputePipelineState:pso_hc_gate_collapse_];
                [enc setBuffer:graph_scratch_ offset:L.hc_xn       atIndex:0];
                [enc setBuffer:graph_scratch_ offset:L.hc_gate     atIndex:1];
                [enc setBuffer:graph_scratch_ offset:out_mixed_off atIndex:2];
                [enc setBytes:&gcp length:sizeof(gcp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((m_cnt * h + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();
                return false;
            };

            auto enc_hc_combine = [&](size_t blk_out_off, uint32_t m_cnt, bool inj_inline) {
                HcCombineParamsHost cp { m_cnt, hc, h, inj_inline ? (hc_lr + hc) : hc, inj_inline ? hc_lr : 0u };
                [enc setComputePipelineState:pso_hc_combine_];
                [enc setBuffer:graph_scratch_ offset:L.res_hc                             atIndex:0];
                [enc setBuffer:graph_scratch_ offset:blk_out_off                        atIndex:1];
                [enc setBuffer:graph_scratch_ offset:(inj_inline ? L.hc_lo_raw : L.hc_inj) atIndex:2];
                [enc setBytes:&cp length:sizeof(cp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((m_cnt * hc_dim + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();
            };

            // 1. RMSNorm(tok_embeds) + RMSNorm(h_in) -> concat [e_norm ; h_norm] -> eh_proj -> res_hc [M, hc, h]
            MtpEhParamsHost ehp { woff(gd.mtp_enorm), woff(gd.mtp_hnorm), M, hc, h, gd.rms_eps };
            [enc setComputePipelineState:pso_mtp_eh_concat_];
            [enc setBuffer:graph_scratch_ offset:L.x         atIndex:0];
            [enc setBuffer:graph_scratch_ offset:L.mtp_h_in  atIndex:1];
            [enc setBuffer:graph_wbuf_    offset:0           atIndex:2];
            [enc setBuffer:graph_scratch_ offset:L.mtp_eh_in atIndex:3];
            [enc setBytes:&ehp length:sizeof(ehp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
            enc_linear(gd.mtp_eh_proj, L.mtp_eh_in, L.res_hc, M * hc, h, 2u * h, 0u, 1.0f);
            barrier();

            // 2. Full Attention (KV slot gd.mtp_kv_slot + optional QSA sparse indexer)
            const bool att_inj_raw = enc_hc_mix(L.res_hc, M, ml.hc_attn_norm, ml.hc_attn_down, ml.hc_attn_up,
                                                ml.hc_attn_inject, ml.hc_attn_down_inject, L.x, L.hc_inj);
            const uint32_t kv_slot = gd.mtp_kv_slot;
            const bool has_qsa = (qsa_buf != nil && ml.index_k_proj.data && ml.index_q_proj.data &&
                                  gd.indexer_kpool > 1u && kv_slot < mp.kv_cache->qsa_num_layers());
            const uint32_t n_top_pool = (gd.indexer_kpool > 0) ? std::max<uint32_t>(1u, gd.indexer_top_k / gd.indexer_kpool) : 0u;
            const bool need_qsa_sparse = has_qsa && ((mp.start_pos + M) / gd.indexer_kpool > n_top_pool);

            enc_linear(ml.wq, L.x, L.big,  M, 2u * q_dim, h, 0u, 1.0f);
            enc_linear(ml.wk, L.x, L.kbuf, M, kv_dim,     h, 0u, 1.0f);
            enc_linear(ml.wv, L.x, L.vbuf, M, kv_dim,     h, 0u, 1.0f);
            if (has_qsa) {
                enc_linear(ml.index_k_proj, L.x, L.qsa_kraw, M, gd.indexer_head_size, h, 0u, 1.0f);
                if (need_qsa_sparse) {
                    enc_linear(ml.index_q_proj, L.x, L.qsa_q, M, gd.indexer_n_head * gd.indexer_head_size, h, 0u, 1.0f);
                }
            }
            barrier();

            const uint64_t kl_off = uint64_t(kv_slot) * kv_layer_stride;
            const uint64_t vl_off = kv_half_bytes + kl_off;
            const uint32_t rdims  = gd.rope_dims ? gd.rope_dims : hd;
            const uint32_t flg    = (gd.rope_neox ? 1u : 0u) | 4u | 8u | (is_q4_kv ? 16u : 0u) | 32u;
            QkRopeKvParamsHost qkp {
                woff(ml.q_norm), woff(ml.k_norm), kl_off, vl_off,
                M, mp.start_pos, nh, nkv, hd, rdims, mp.rope_base, flg,
                gd.mrope_sections[0], gd.mrope_sections[1], gd.mrope_sections[2], 32,
                gd.rope_theta, gd.rms_eps
            };
            [enc setComputePipelineState:pso_qk_rope_kv_];
            [enc setBuffer:graph_scratch_ offset:L.big   atIndex:0];
            [enc setBuffer:graph_scratch_ offset:L.mid2  atIndex:1];
            [enc setBuffer:graph_scratch_ offset:L.kbuf  atIndex:2];
            [enc setBuffer:graph_scratch_ offset:L.vbuf  atIndex:3];
            [enc setBuffer:graph_wbuf_    offset:0       atIndex:4];
            [enc setBuffer:graph_scratch_ offset:L.pos4d atIndex:5];
            [enc setBuffer:kv_buf         offset:0       atIndex:6];
            [enc setBytes:&qkp length:sizeof(qkp) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(nh + 2u * nkv, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            const uint64_t qsa_raw_off  = has_qsa ? (uint64_t(kv_slot) * mp.kv_cache->raw_qsa_raw_layer_stride_bytes()) : 0ULL;
            const uint64_t qsa_pool_off = has_qsa ? (mp.kv_cache->raw_qsa_pool_base_offset_bytes() + uint64_t(kv_slot) * mp.kv_cache->raw_qsa_pool_layer_stride_bytes()) : 0ULL;
            if (has_qsa) {
                QsaKrawParamsHost krp { qsa_raw_off, M, mp.start_pos, gd.indexer_head_size };
                [enc setComputePipelineState:pso_qsa_kraw_];
                [enc setBuffer:graph_scratch_ offset:L.qsa_kraw atIndex:0];
                [enc setBuffer:qsa_buf        offset:0          atIndex:1];
                [enc setBytes:&krp length:sizeof(krp) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((M * gd.indexer_head_size + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                if (need_qsa_sparse) {
                    QsaQnormParamsHost qnp { woff(ml.index_q_norm), M, gd.indexer_n_head, gd.indexer_head_size, rdims, mp.rope_base, gd.rope_theta, gd.rms_eps };
                    [enc setComputePipelineState:pso_qsa_qnorm_];
                    [enc setBuffer:graph_scratch_ offset:L.qsa_q atIndex:0];
                    [enc setBuffer:graph_wbuf_    offset:0       atIndex:1];
                    [enc setBytes:&qnp length:sizeof(qnp) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(gd.indexer_n_head, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
                barrier_qsa();
                const uint32_t p_first = mp.start_pos / gd.indexer_kpool;
                const uint32_t p_end   = (mp.start_pos + M) / gd.indexer_kpool;
                if (p_end > p_first) {
                    QsaKpoolParamsHost kpp {
                        qsa_raw_off, qsa_pool_off, woff(ml.index_k_norm),
                        p_first, p_end - p_first, gd.indexer_kpool, gd.indexer_head_size,
                        rdims, static_cast<int32_t>(mp.rope_base) - static_cast<int32_t>(mp.start_pos),
                        gd.rope_theta, gd.rms_eps
                    };
                    [enc setComputePipelineState:pso_qsa_kpool_];
                    [enc setBuffer:qsa_buf     offset:0 atIndex:0];
                    [enc setBuffer:graph_wbuf_ offset:0 atIndex:1];
                    [enc setBytes:&kpp length:sizeof(kpp) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(p_end - p_first, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    barrier_qsa();
                }
            }
            barrier_kv();

            if (need_qsa_sparse && gqa_qsa_pso != nil) {
                const uint32_t max_pools = std::max<uint32_t>(1u, graph_max_ctx_ / gd.indexer_kpool);
                QsaTopkParamsHost tkp {
                    qsa_pool_off, M, mp.start_pos, gd.indexer_n_head, gd.indexer_head_size,
                    gd.indexer_kpool, n_top_pool, max_pools, 1.0f / std::sqrt(static_cast<float>(gd.indexer_head_size))
                };
                [enc setComputePipelineState:pso_qsa_topk_];
                [enc setBuffer:graph_scratch_ offset:L.qsa_q         atIndex:0];
                [enc setBuffer:qsa_buf        offset:0               atIndex:1];
                [enc setBuffer:graph_scratch_ offset:L.qsa_scores    atIndex:2];
                [enc setBuffer:graph_scratch_ offset:L.qsa_sel_pools atIndex:3];
                [enc setBuffer:graph_scratch_ offset:L.qsa_sel_cnt   atIndex:4];
                [enc setBytes:&tkp length:sizeof(tkp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();
                GqaQsaParamsHost gqp { kl_off, vl_off, M, mp.start_pos, nh, nkv, hd, is_q4_kv, gd.indexer_kpool, n_top_pool, attn_scale };
                [enc setComputePipelineState:gqa_qsa_pso];
                [enc setBuffer:graph_scratch_ offset:L.mid2          atIndex:0];
                [enc setBuffer:kv_buf         offset:0               atIndex:1];
                [enc setBuffer:graph_scratch_ offset:L.qsa_sel_pools atIndex:2];
                [enc setBuffer:graph_scratch_ offset:L.qsa_sel_cnt   atIndex:3];
                [enc setBuffer:graph_scratch_ offset:L.mid1          atIndex:4];
                [enc setBytes:&gqp length:sizeof(gqp) atIndex:5];
                [enc setThreadgroupMemoryLength:(8u * hd * sizeof(float)) atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(nh, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                GqaParamsHost gqp { kl_off, vl_off, M, mp.start_pos, nh, nkv, hd, is_q4_kv, attn_scale };
                if (M >= 16u && gqa_flash_pso != nil) {
                    [enc setComputePipelineState:gqa_flash_pso];
                    [enc setBuffer:graph_scratch_ offset:L.mid2 atIndex:0];
                    [enc setBuffer:kv_buf         offset:0      atIndex:1];
                    [enc setBuffer:graph_scratch_ offset:L.mid1 atIndex:2];
                    [enc setBytes:&gqp length:sizeof(gqp) atIndex:3];
                    [enc setThreadgroupMemoryLength:(16u * hd * sizeof(uint16_t)) atIndex:0];
                    [enc dispatchThreadgroups:MTLSizeMake(nh, (M + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    [enc setComputePipelineState:gqa_pso];
                    [enc setBuffer:graph_scratch_ offset:L.mid2 atIndex:0];
                    [enc setBuffer:kv_buf         offset:0      atIndex:1];
                    [enc setBuffer:graph_scratch_ offset:L.mid1 atIndex:2];
                    [enc setBytes:&gqp length:sizeof(gqp) atIndex:3];
                    [enc setThreadgroupMemoryLength:(8u * hd * sizeof(float)) atIndex:0];
                    [enc dispatchThreadgroups:MTLSizeMake(nh, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }
            barrier();

            MulSigGateParamsHost msg { M, nh, hd };
            [enc setComputePipelineState:pso_mul_sig_ig_];
            [enc setBuffer:graph_scratch_ offset:L.mid1 atIndex:0];
            [enc setBuffer:graph_scratch_ offset:L.big  atIndex:1];
            [enc setBytes:&msg length:sizeof(msg) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((hd + 31u) / 32u, nh, M) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            barrier();
            enc_linear(ml.wo, L.mid1, L.xn, M, h, q_dim, 0u, 1.0f);
            barrier();
            enc_hc_combine(L.xn, M, att_inj_raw);

            // 3. FFN (Sparse MoE + Gated Shared Expert, or Dense SwiGLU)
            const bool ffn_inj_raw = enc_hc_mix(L.res_hc, M, ml.hc_ffn_norm, ml.hc_ffn_down, ml.hc_ffn_up,
                                                ml.hc_ffn_inject, ml.hc_ffn_down_inject, L.x, L.hc_inj);
            if (gd.is_moe && ml.ffn_gate_inp.data) {
                const uint32_t n_exp = gd.n_experts, top_k = gd.n_experts_used;
                const uint32_t e_ffn = gd.expert_ffn_dim, s_ffn = gd.shared_ffn_dim;
                const bool has_sh = (ml.ffn_gate_shexp.data && ml.ffn_up_shexp.data && ml.ffn_down_shexp.data);
                const bool has_sh_gate = has_sh && (ml.ffn_gate_inp_shexp.data != nullptr);
                const bool fused_sh_gu = (has_sh && M < 8u && ml.ffn_gate_shexp.type == ml.ffn_up_shexp.type &&
                    (ml.ffn_gate_shexp.type == TensorType::Q4_0 || ml.ffn_gate_shexp.type == TensorType::Q8_0 || ml.ffn_gate_shexp.type == TensorType::Q4_K));
                enc_linear(ml.ffn_gate_inp, L.x, L.moe_logits, M, n_exp, h, 0u, 1.0f);
                if (has_sh) {
                    if (has_sh_gate) enc_linear(ml.ffn_gate_inp_shexp, L.x, L.moe_sh_gate, M, 1u, h, 0u, 1.0f);
                    if (fused_sh_gu) {
                        GateUpParamsHost gp { woff(ml.ffn_gate_shexp), woff(ml.ffn_up_shexp), 0ULL, M, s_ffn, h, gd.rms_eps };
                        id<MTLComputePipelineState> pso = (ml.ffn_gate_shexp.type == TensorType::Q4_0) ? pso_q4_0_gu_[0]
                            : ((ml.ffn_gate_shexp.type == TensorType::Q8_0) ? pso_q8_0_gu_[0] : pso_q4_k_gu_[0]);
                        [enc setComputePipelineState:pso];
                        [enc setBuffer:graph_wbuf_    offset:0     atIndex:0];
                        [enc setBuffer:graph_scratch_ offset:L.x   atIndex:1];
                        [enc setBuffer:graph_scratch_ offset:L.act atIndex:2];
                        [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(s_ffn, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    } else {
                        enc_linear(ml.ffn_gate_shexp, L.x, L.gate, M, s_ffn, h, 0u, 1.0f);
                        enc_linear(ml.ffn_up_shexp,   L.x, L.up,   M, s_ffn, h, 0u, 1.0f);
                    }
                }
                barrier();
                MoeTopkParamsHost tp { M, n_exp, top_k, gd.expert_weights_scale };
                [enc setComputePipelineState:pso_moe_topk_];
                [enc setBuffer:graph_scratch_ offset:L.moe_logits atIndex:0];
                [enc setBuffer:graph_scratch_ offset:L.moe_ids    atIndex:1];
                [enc setBuffer:graph_scratch_ offset:L.moe_w      atIndex:2];
                [enc setBytes:&tp length:sizeof(tp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                if (has_sh) {
                    if (fused_sh_gu) {
                        enc_linear(ml.ffn_down_shexp, L.act, L.moe_sh_out, M, h, s_ffn, 0u, 1.0f);
                    } else {
                        uint32_t n_el = M * s_ffn;
                        [enc setComputePipelineState:pso_swiglu_];
                        [enc setBuffer:graph_scratch_ offset:L.gate atIndex:0];
                        [enc setBuffer:graph_scratch_ offset:L.up   atIndex:1];
                        [enc setBuffer:graph_scratch_ offset:L.act  atIndex:2];
                        [enc setBytes:&n_el length:sizeof(n_el) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((n_el + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                }
                barrier();
                const bool merged_gu = (ml.ffn_gate_up_exps.data != nullptr);
                const TensorType tg = merged_gu ? ml.ffn_gate_up_exps.type : ml.ffn_gate_exps.type;
                const TensorType tu = merged_gu ? ml.ffn_gate_up_exps.type : ml.ffn_up_exps.type;
                const uint64_t rsg = tensor_row_bytes(tg, h), rsu = tensor_row_bytes(tu, h);
                const uint64_t wg_off = merged_gu ? woff(ml.ffn_gate_up_exps) : woff(ml.ffn_gate_exps);
                const uint64_t wu_off = merged_gu ? (woff(ml.ffn_gate_up_exps) + uint64_t(e_ffn) * rsg) : woff(ml.ffn_up_exps);
                const uint64_t eg_str = uint64_t(merged_gu ? (2u * e_ffn) : e_ffn) * rsg;
                const uint64_t eu_str = uint64_t(merged_gu ? (2u * e_ffn) : e_ffn) * rsu;
                MoeGateUpParamsHost gup { wg_off, wu_off, eg_str, eu_str, rsg, rsu, M, top_k, e_ffn, h };
                [enc setComputePipelineState:pso_moe_gu_[tensor_type_to_slot(tg)][tensor_type_to_slot(tu)]];
                [enc setBuffer:graph_wbuf_    offset:0         atIndex:0];
                [enc setBuffer:graph_scratch_ offset:L.x       atIndex:1];
                [enc setBuffer:graph_scratch_ offset:L.moe_ids atIndex:2];
                [enc setBuffer:graph_scratch_ offset:L.moe_act atIndex:3];
                [enc setBytes:&gup length:sizeof(gup) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((e_ffn + 1u) / 2u, top_k, M) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                if (has_sh && !fused_sh_gu) enc_linear(ml.ffn_down_shexp, L.act, L.moe_sh_out, M, h, s_ffn, 0u, 1.0f);
                barrier();
                const uint64_t rsd = tensor_row_bytes(ml.ffn_down_exps.type, e_ffn);
                MoeDownParamsHost mdp { woff(ml.ffn_down_exps), uint64_t(h) * rsd, rsd, M, top_k, e_ffn, h, has_sh ? 1u : 0u, has_sh_gate ? 1u : 0u, 0u, 1.0f };
                [enc setComputePipelineState:pso_moe_down_[tensor_type_to_slot(ml.ffn_down_exps.type)]];
                [enc setBuffer:graph_wbuf_    offset:0             atIndex:0];
                [enc setBuffer:graph_scratch_ offset:L.moe_act     atIndex:1];
                [enc setBuffer:graph_scratch_ offset:L.moe_ids     atIndex:2];
                [enc setBuffer:graph_scratch_ offset:L.moe_w       atIndex:3];
                [enc setBuffer:graph_scratch_ offset:L.moe_sh_out  atIndex:4];
                [enc setBuffer:graph_scratch_ offset:L.moe_sh_gate atIndex:5];
                [enc setBuffer:graph_scratch_ offset:L.xn          atIndex:6];
                [enc setBytes:&mdp length:sizeof(mdp) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake((h + 1u) / 2u, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                barrier();
            } else {
                enc_linear(ml.w_gate, L.x, L.gate, M, ffn, h, 0u, 1.0f);
                enc_linear(ml.w_up,   L.x, L.up,   M, ffn, h, 0u, 1.0f);
                barrier();
                uint32_t n_el = M * ffn;
                [enc setComputePipelineState:pso_swiglu_];
                [enc setBuffer:graph_scratch_ offset:L.gate atIndex:0];
                [enc setBuffer:graph_scratch_ offset:L.up   atIndex:1];
                [enc setBuffer:graph_scratch_ offset:L.act  atIndex:2];
                [enc setBytes:&n_el length:sizeof(n_el) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((n_el + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();
                enc_linear(ml.w_down, L.act, L.xn, M, h, ffn, 0u, 1.0f);
                barrier();
            }
            enc_hc_combine(L.xn, M, ffn_inj_raw);

            // 4. Optional MTP Head Mixer -> Shared output.weight -> Draft Argmax / Logits
            const bool do_am = (mp.compute_last_argmax && mp.out_argmax_token && out_slot >= 0 && pso_lm_argmax_[0][out_slot] != nil);
            if (do_am || mp.out_last_logits) {
                const size_t last_hc_off = L.res_hc + size_t(M - 1u) * hc_dim * sizeof(float);
                enc_hc_mix(last_hc_off, 1u, gd.mtp_hc_head_norm, gd.mtp_hc_head_down, gd.mtp_hc_head_up, {}, {}, L.xn, 0);
                if (do_am) {
                    const uint32_t lm_tgs = std::clamp<uint32_t>((gd.vocab_size + 15u) / 16u, 1u, 2048u);
                    LmArgmaxParamsHost lap { woff(gd.output_weight), 0ULL, gd.vocab_size, h, lm_tgs * 16u, 1u, gd.logit_scale };
                    [enc setComputePipelineState:pso_lm_argmax_[0][out_slot]];
                    [enc setBuffer:graph_wbuf_    offset:0         atIndex:0];
                    [enc setBuffer:graph_scratch_ offset:L.xn      atIndex:1];
                    [enc setBuffer:graph_scratch_ offset:L.am_part atIndex:2];
                    [enc setBytes:&lap length:sizeof(lap) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(lm_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barrier();
                    [enc setComputePipelineState:pso_argmax_s2_];
                    [enc setBuffer:graph_scratch_ offset:L.am_part atIndex:0];
                    [enc setBuffer:graph_scratch_ offset:L.am_out  atIndex:1];
                    [enc setBytes:&lm_tgs length:sizeof(lm_tgs) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    enc_linear(gd.output_weight, L.xn, L.logits, 1u, gd.vocab_size, h, 0u, gd.logit_scale);
                }
            }

            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted) return false;

            if (mp.out_h_nextn) {
                std::memcpy(mp.out_h_nextn, sb_bytes + L.res_hc, size_t(M) * hc_dim * sizeof(float));
            }
            if (do_am) {
                *mp.out_argmax_token = *reinterpret_cast<const uint32_t*>(sb_bytes + L.am_out);
            } else if (mp.out_last_logits) {
                std::memcpy(mp.out_last_logits, sb_bytes + L.logits, size_t(gd.vocab_size) * sizeof(float));
                if (mp.compute_last_argmax && mp.out_argmax_token) {
                    *mp.out_argmax_token = static_cast<uint32_t>(
                        std::max_element(mp.out_last_logits, mp.out_last_logits + gd.vocab_size) - mp.out_last_logits
                    );
                }
            }
            return true;
        }
    }

    void invalidate_llm_graph(const void* /*session_key*/) noexcept override {}

    void matvec(
        TensorType w_type,
        const void* w_data,
        const float* x,
        float* y,
        uint32_t out_dim,
        uint32_t in_dim,
        StaticArena& scratch
    ) override {
        if (hybrid_dispatch_ || !is_foreground_.load(std::memory_order_relaxed)) {
            fallback_->matvec(w_type, w_data, x, y, out_dim, in_dim, scratch);
            return;
        }
        matmul(w_type, w_data, x, y, 1, out_dim, in_dim, scratch);
    }

    void matvec_pair(
        TensorType w_type,
        const void* w_a,
        const void* w_b,
        const float* x,
        float* y_a,
        float* y_b,
        uint32_t out_a,
        uint32_t out_b,
        uint32_t in_dim,
        StaticArena& scratch
    ) override {
        if (hybrid_dispatch_ || !is_foreground_.load(std::memory_order_relaxed)) {
            fallback_->matvec_pair(w_type, w_a, w_b, x, y_a, y_b, out_a, out_b, in_dim, scratch);
            return;
        }
        ComputeBackend::matvec_pair(w_type, w_a, w_b, x, y_a, y_b, out_a, out_b, in_dim, scratch);
    }

    void matvec_rows(
        TensorType w_type,
        const void* w_data,
        const float* x,
        float* y_sparse_by_id,
        const uint32_t* row_ids,
        uint32_t num_rows,
        uint32_t in_dim,
        StaticArena& scratch
    ) override {
        fallback_->matvec_rows(w_type, w_data, x, y_sparse_by_id, row_ids, num_rows, in_dim, scratch);
    }

    // Batched MatMul (powers fast coalesced simdgroup Metal ViT for F16/BF16/F32 with ANY in_dim!)
    void matmul(
        TensorType w_type,
        const void* w_data,
        const float* x,
        float* y,
        uint32_t batch_m,
        uint32_t out_dim,
        uint32_t in_dim,
        StaticArena& scratch
    ) override {
        if (!is_foreground_.load(std::memory_order_relaxed)) {
            fallback_->matmul(w_type, w_data, x, y, batch_m, out_dim, in_dim, scratch);
            return;
        }

        const size_t work_elements = static_cast<size_t>(batch_m) * out_dim * in_dim;
        const bool is_float_t = (w_type == TensorType::F16 || w_type == TensorType::BF16 || w_type == TensorType::F32);
#if TARGET_OS_IPHONE
        // On iOS (34.1 GB/s LPDDR4X), single-op matmul memcpy across CPU<->GPU is slower than
        // zero-copy Apple AMX (Accelerate) and allocates 32 MB IO staging buffers; keep iOS ViT fallback
        // on zero-copy AMX while 16-Core ANE warms up and Metal runs the full LLM graph!
        const bool is_heavy_gemm = false;
#else
        const bool is_heavy_gemm = (batch_m >= 32u && work_elements >= 33554432ULL && is_float_t);
#endif
        if (hybrid_dispatch_ && !is_heavy_gemm) {
            fallback_->matmul(w_type, w_data, x, y, batch_m, out_dim, in_dim, scratch);
            return;
        }
        if (!linear_supported(w_type, in_dim)) {
            fallback_->matmul(w_type, w_data, x, y, batch_m, out_dim, in_dim, scratch);
            return;
        }

        const size_t w_total_bytes = static_cast<size_t>(out_dim) * tensor_row_bytes(w_type, in_dim);
        const size_t x_bytes = static_cast<size_t>(batch_m) * in_dim * sizeof(float);
        const size_t y_bytes = static_cast<size_t>(batch_m) * out_dim * sizeof(float);
        const size_t max_io  = std::max(x_bytes, y_bytes);
        if (max_io > 32ULL * 1024ULL * 1024ULL) {
            fallback_->matmul(w_type, w_data, x, y, batch_m, out_dim, in_dim, scratch);
            return;
        }

        std::lock_guard<std::mutex> lk(gpu_mu_);
        id<MTLBuffer> w_buf = nil;
        uint64_t w_off = 0;
        const bool in_zc = resolve_weight_ptr(w_data, w_total_bytes, w_buf, w_off);
        if (!in_zc && (hybrid_dispatch_ || DecodeAllocationTracker::is_in_decode_scope())) {
            fallback_->matmul(w_type, w_data, x, y, batch_m, out_dim, in_dim, scratch);
            return;
        }
        if (!ensure_io_buffers(max_io)) {
            fallback_->matmul(w_type, w_data, x, y, batch_m, out_dim, in_dim, scratch);
            return;
        }

        const int slot = tensor_type_to_slot(w_type);
        if (slot < 0) {
            fallback_->matmul(w_type, w_data, x, y, batch_m, out_dim, in_dim, scratch);
            return;
        }

        @autoreleasepool {
            if (!in_zc) {
                w_buf = [device_ newBufferWithBytes:w_data length:w_total_bytes options:MTLResourceStorageModeShared];
                w_off = 0;
                if (!w_buf) {
                    fallback_->matmul(w_type, w_data, x, y, batch_m, out_dim, in_dim, scratch);
                    return;
                }
            }
            std::memcpy([in_buf_ contents], x, x_bytes);
            MvParamsHost mp { w_off, 0ULL, 0ULL, batch_m, out_dim, in_dim, 0u, 1.0f, 1e-6f };

            id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            if (batch_m >= 8u && (is_float_t || (in_dim % 32u == 0))) {
                if (batch_m <= 32u) {
                    id<MTLComputePipelineState> gp = get_gemm8x32_pso(slot);
                    if (!gp) { fallback_->matmul(w_type, w_data, x, y, batch_m, out_dim, in_dim, scratch); return; }
                    [enc setComputePipelineState:gp];
                    [enc setBuffer:w_buf    offset:0 atIndex:0];
                    [enc setBuffer:in_buf_  offset:0 atIndex:1];
                    [enc setBuffer:out_buf_ offset:0 atIndex:2];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((out_dim + 31u) / 32u, (batch_m + 7u) / 8u, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                } else {
                    id<MTLComputePipelineState> gp = get_gemm32x32_pso(slot);
                    if (!gp) { fallback_->matmul(w_type, w_data, x, y, batch_m, out_dim, in_dim, scratch); return; }
                    [enc setComputePipelineState:gp];
                    [enc setBuffer:w_buf    offset:0 atIndex:0];
                    [enc setBuffer:in_buf_  offset:0 atIndex:1];
                    [enc setBuffer:out_buf_ offset:0 atIndex:2];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((out_dim + 31u) / 32u, (batch_m + 31u) / 32u, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
            } else {
                id<MTLComputePipelineState> pso = nil;
                const uint32_t rows_per_tg = 2u;
                if      (w_type == TensorType::Q4_0) pso = pso_q4_0_mv_[0];
                else if (w_type == TensorType::Q4_1) pso = get_q4_1_mv_pso(false);
                else if (w_type == TensorType::Q5_0) pso = get_q5_0_mv_pso(false);
                else if (w_type == TensorType::Q8_0) pso = pso_q8_0_mv_[0];
                else if (w_type == TensorType::Q2_K) pso = get_q2_k_mv_pso(false);
                else if (w_type == TensorType::Q3_K) pso = get_q3_k_mv_pso(false);
                else if (w_type == TensorType::Q4_K) pso = pso_q4_k_mv_[0];
                else if (w_type == TensorType::Q5_K) pso = get_q5_k_mv_pso(false);
                else if (w_type == TensorType::Q6_K) pso = pso_q6_k_mv_[0];
                else                                 pso = get_float_mv_pso(slot, false);
                if (!pso) { fallback_->matmul(w_type, w_data, x, y, batch_m, out_dim, in_dim, scratch); return; }
                [enc setComputePipelineState:pso];
                [enc setBuffer:w_buf    offset:0 atIndex:0];
                [enc setBuffer:in_buf_  offset:0 atIndex:1];
                [enc setBuffer:out_buf_ offset:0 atIndex:2];
                [enc setBytes:&mp length:sizeof(mp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((out_dim + rows_per_tg - 1u) / rows_per_tg, batch_m, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted) {
                fallback_->matmul(w_type, w_data, x, y, batch_m, out_dim, in_dim, scratch);
                return;
            }
            std::memcpy(y, [out_buf_ contents], y_bytes);
        }
    }

    double benchmark_pipelined_q4_0_gemv(
        const void* w_data,
        const float* x,
        float* y,
        uint32_t out_dim,
        uint32_t in_dim,
        uint32_t layers_per_step,
        uint32_t steps,
        StaticArena& scratch,
        double* out_pure_device_ms_per_op
    ) override {
        if (!is_foreground_.load(std::memory_order_relaxed) || !pso_q4_0_mv_[0] || (in_dim % 32 != 0)) {
            auto t0 = std::chrono::steady_clock::now();
            ComputeBackend::benchmark_pipelined_q4_0_gemv(w_data, x, y, out_dim, in_dim, layers_per_step, steps, scratch, out_pure_device_ms_per_op);
            double total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return total_ms / std::max(1u, layers_per_step * steps);
        }

        std::lock_guard<std::mutex> lk(gpu_mu_);
        const size_t w_total_bytes = static_cast<size_t>(out_dim) * tensor_row_bytes(TensorType::Q4_0, in_dim);
        const size_t x_bytes = static_cast<size_t>(in_dim) * sizeof(float);
        const size_t y_bytes = static_cast<size_t>(out_dim) * sizeof(float);
        if (!ensure_io_buffers(std::max(x_bytes, y_bytes))) return 0.0;

        @autoreleasepool {
            id<MTLBuffer> w_buf = nil;
            uint64_t w_off = 0;
            if (!resolve_weight_ptr(w_data, w_total_bytes, w_buf, w_off)) {
                w_buf = [device_ newBufferWithBytes:w_data length:w_total_bytes options:MTLResourceStorageModeShared];
                w_off = 0;
            }
            std::memcpy([in_buf_ contents], x, x_bytes);
            MvParamsHost mp { w_off, 0ULL, 0ULL, 1u, out_dim, in_dim, 0u, 1.0f, 1e-6f };
            MTLSize tg_size = MTLSizeMake(32, 1, 1);
            MTLSize grid_groups = MTLSizeMake((out_dim + 1u) / 2u, 1, 1);

            auto encode_step = [&]() -> id<MTLCommandBuffer> {
                id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                [enc setComputePipelineState:pso_q4_0_mv_[0]];
                [enc setBuffer:w_buf    offset:0 atIndex:0];
                [enc setBuffer:in_buf_  offset:0 atIndex:1];
                [enc setBuffer:out_buf_ offset:0 atIndex:2];
                [enc setBytes:&mp length:sizeof(mp) atIndex:3];
                for (uint32_t l = 0; l < layers_per_step; ++l) {
                    [enc dispatchThreadgroups:grid_groups threadsPerThreadgroup:tg_size];
                }
                [enc endEncoding];
                [cmd commit];
                return cmd;
            };

            for (int w = 0; w < 2; ++w) {
                id<MTLCommandBuffer> wc = encode_step();
                [wc waitUntilCompleted];
            }

            double gpu_hw_ms_total = 0.0;
            auto t0 = std::chrono::steady_clock::now();
            for (uint32_t s = 0; s < steps; ++s) {
                id<MTLCommandBuffer> cmd = encode_step();
                [cmd waitUntilCompleted];
                if (cmd.GPUEndTime > cmd.GPUStartTime) {
                    gpu_hw_ms_total += (cmd.GPUEndTime - cmd.GPUStartTime) * 1000.0;
                }
            }
            double wall_ms_total = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            std::memcpy(y, [out_buf_ contents], y_bytes);

            const double total_ops = static_cast<double>(std::max(1u, layers_per_step * steps));
            if (out_pure_device_ms_per_op) {
                *out_pure_device_ms_per_op = (gpu_hw_ms_total > 0.0) ? (gpu_hw_ms_total / total_ops) : (wall_ms_total / total_ops);
            }
            return wall_ms_total / total_ops;
        }
    }

    void rmsnorm(const float* x, const float* weight, float* y, uint32_t batch_m, uint32_t dim, float eps) override {
        fallback_->rmsnorm(x, weight, y, batch_m, dim, eps);
    }
    void layernorm(const float* x, const float* weight, const float* bias, float* y, uint32_t batch_m, uint32_t dim, float eps) override {
        fallback_->layernorm(x, weight, bias, y, batch_m, dim, eps);
    }
    void rope_inplace(float* qk, uint32_t batch_m, uint32_t num_heads, uint32_t head_dim, const uint32_t* pos_ids, float rope_theta, bool neox_style) override {
        fallback_->rope_inplace(qk, batch_m, num_heads, head_dim, pos_ids, rope_theta, neox_style);
    }
    void swiglu(const float* gate, const float* up, float* out, uint32_t n) override {
        fallback_->swiglu(gate, up, out, n);
    }
    void gelu_inplace(float* x, uint32_t n) override { fallback_->gelu_inplace(x, n); }
    void gelu_erf_inplace(float* x, uint32_t n) override { fallback_->gelu_erf_inplace(x, n); }
    void gated_delta_net_step(const float* q, const float* k, const float* v, const float* alpha, const float* beta,
                              const float* dt_bias, const float* a_neg, float* S, float* out,
                              uint32_t Hk, uint32_t Hv, uint32_t Sk, uint32_t Sv, float out_scale) override {
        fallback_->gated_delta_net_step(q, k, v, alpha, beta, dt_bias, a_neg, S, out, Hk, Hv, Sk, Sv, out_scale);
    }
    void ssm_conv1d_silu_step(const float* xt, const float* cw, float* conv_state, float* out, uint32_t conv_ch, uint32_t Kc) override {
        fallback_->ssm_conv1d_silu_step(xt, cw, conv_state, out, conv_ch, Kc);
    }
    void gated_rmsnorm_silu(float* inout, const float* z, const float* weight, uint32_t n_heads, uint32_t head_dim, float eps) override {
        fallback_->gated_rmsnorm_silu(inout, z, weight, n_heads, head_dim, eps);
    }
    void mul_sigmoid_inplace(float* y, const float* gate, uint32_t n) override { fallback_->mul_sigmoid_inplace(y, gate, n); }
    void vit_window_attn_4x4(const float* q, const float* k, const float* v, float* out, uint32_t n_win, uint32_t n_heads, uint32_t head_dim, float scale) override {
        fallback_->vit_window_attn_4x4(q, k, v, out, n_win, n_heads, head_dim, scale);
    }
    void vit_bidirectional_attn(const float* q, const float* k, const float* v, float* out, uint32_t n_tok, uint32_t n_heads, uint32_t head_dim, float scale, StaticArena& scratch) override {
        fallback_->vit_bidirectional_attn(q, k, v, out, n_tok, n_heads, head_dim, scale, scratch);
    }
    void gqa_attention_q8kv(uint32_t layer_idx, const float* q, const float* k_new, const float* v_new, float* attn_out,
                            uint32_t batch_m, uint32_t start_pos, uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
                            float scale, QuantizedKVCache& kv_cache, StaticArena& scratch) override {
        fallback_->gqa_attention_q8kv(layer_idx, q, k_new, v_new, attn_out, batch_m, start_pos, n_heads, n_kv_heads, head_dim, scale, kv_cache, scratch);
    }

    void preprocess_image_fused(
        const prt_image_view_t& src,
        uint32_t target_w,
        uint32_t target_h,
        uint32_t patch_size,
        const float mean_rgb[3],
        const float inv_std_rgb[3],
        float* out_chw_rgb,
        uint64_t* out_patch_hashes
    ) override {
        prt_image_view_t resolved = src;
        CVPixelBufferRef cv_buf = nullptr;
        if (!resolved.plane0_data && resolved.platform_native_handle) {
            cv_buf = reinterpret_cast<CVPixelBufferRef>(resolved.platform_native_handle);
            if (CVPixelBufferLockBaseAddress(cv_buf, kCVPixelBufferLock_ReadOnly) == kCVReturnSuccess) {
                resolved.width = static_cast<uint32_t>(CVPixelBufferGetWidth(cv_buf));
                resolved.height = static_cast<uint32_t>(CVPixelBufferGetHeight(cv_buf));
                if (CVPixelBufferIsPlanar(cv_buf) && CVPixelBufferGetPlaneCount(cv_buf) >= 2) {
                    resolved.format = PRT_PIXEL_NV12;
                    resolved.plane0_data = static_cast<const uint8_t*>(CVPixelBufferGetBaseAddressOfPlane(cv_buf, 0));
                    resolved.stride_bytes = static_cast<uint32_t>(CVPixelBufferGetBytesPerRowOfPlane(cv_buf, 0));
                    resolved.plane1_data = static_cast<const uint8_t*>(CVPixelBufferGetBaseAddressOfPlane(cv_buf, 1));
                    resolved.plane1_stride_bytes = static_cast<uint32_t>(CVPixelBufferGetBytesPerRowOfPlane(cv_buf, 1));
                } else {
                    resolved.format = PRT_PIXEL_BGRA8888;
                    resolved.plane0_data = static_cast<const uint8_t*>(CVPixelBufferGetBaseAddress(cv_buf));
                    resolved.stride_bytes = static_cast<uint32_t>(CVPixelBufferGetBytesPerRow(cv_buf));
                }
            } else {
                cv_buf = nullptr;
            }
        }

        if (!is_foreground_.load(std::memory_order_relaxed) || !pso_img_ || !resolved.plane0_data) {
            fallback_->preprocess_image_fused(resolved, target_w, target_h, patch_size, mean_rgb, inv_std_rgb, out_chw_rgb, out_patch_hashes);
            if (cv_buf) CVPixelBufferUnlockBaseAddress(cv_buf, kCVPixelBufferLock_ReadOnly);
            return;
        }

        struct PreprocessParamsHost {
            uint32_t src_w, src_h, src_stride, uv_stride;
            uint32_t dst_w, dst_h, format;
            float mean_r, mean_g, mean_b;
            float inv_std_r, inv_std_g, inv_std_b;
        } params {};

        const uint32_t bpp = (resolved.format == PRT_PIXEL_NV12) ? 1u : ((resolved.format == PRT_PIXEL_RGB888) ? 3u : 4u);
        params.src_w = resolved.width;
        params.src_h = resolved.height;
        params.src_stride = resolved.stride_bytes > 0 ? resolved.stride_bytes : (resolved.width * bpp);
        params.uv_stride = resolved.plane1_stride_bytes > 0 ? resolved.plane1_stride_bytes : resolved.width;
        params.dst_w = target_w;
        params.dst_h = target_h;
        params.format = static_cast<uint32_t>(resolved.format);
        params.mean_r = mean_rgb[0]; params.mean_g = mean_rgb[1]; params.mean_b = mean_rgb[2];
        params.inv_std_r = inv_std_rgb[0]; params.inv_std_g = inv_std_rgb[1]; params.inv_std_b = inv_std_rgb[2];

        const size_t p0_bytes = static_cast<size_t>(params.src_stride) * params.src_h;
        const size_t p1_bytes = (resolved.format == PRT_PIXEL_NV12 && resolved.plane1_data)
            ? static_cast<size_t>(params.uv_stride) * ((params.src_h + 1) / 2)
            : 16;
        const size_t out_bytes = 3ULL * target_w * target_h * sizeof(float);

        bool gpu_ok = false;
        {
            std::lock_guard<std::mutex> lk(gpu_mu_);
            if (out_bytes <= 32ULL * 1024ULL * 1024ULL && ensure_io_buffers(out_bytes)) {
                @autoreleasepool {
                    id<MTLBuffer> b0 = [device_ newBufferWithBytes:resolved.plane0_data length:p0_bytes options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b1 = (resolved.format == PRT_PIXEL_NV12 && resolved.plane1_data)
                        ? [device_ newBufferWithBytes:resolved.plane1_data length:p1_bytes options:MTLResourceStorageModeShared]
                        : b0;
                    if (b0 && b1) {
                        id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                        [enc setComputePipelineState:pso_img_];
                        [enc setBuffer:b0 offset:0 atIndex:0];
                        [enc setBuffer:b1 offset:0 atIndex:1];
                        [enc setBytes:&params length:sizeof(params) atIndex:2];
                        [enc setBuffer:out_buf_ offset:0 atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((target_w + 15) / 16, (target_h + 15) / 16, 1)
                            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                        [enc endEncoding];
                        [cmd commit];
                        [cmd waitUntilCompleted];
                        if (cmd.status == MTLCommandBufferStatusCompleted) {
                            std::memcpy(out_chw_rgb, [out_buf_ contents], out_bytes);
                            gpu_ok = true;
                        }
                    }
                }
            }
        }
        if (cv_buf) CVPixelBufferUnlockBaseAddress(cv_buf, kCVPixelBufferLock_ReadOnly);

        if (!gpu_ok) {
            fallback_->preprocess_image_fused(src, target_w, target_h, patch_size, mean_rgb, inv_std_rgb, out_chw_rgb, out_patch_hashes);
            return;
        }
        if (out_patch_hashes && patch_size > 0) {
            const size_t plane = static_cast<size_t>(target_w) * target_h;
            const float* rp = out_chw_rgb;
            const float* gp = out_chw_rgb + plane;
            const float* bp = out_chw_rgb + 2 * plane;
            const uint32_t gx = target_w / patch_size;
            const uint32_t gy = target_h / patch_size;
            for (uint32_t py = 0; py < gy; ++py) {
                for (uint32_t px = 0; px < gx; ++px) {
                    uint64_t h = 14695981039346656037ULL;
                    for (uint32_t dy = 0; dy < patch_size; dy += 7) {
                        for (uint32_t dx = 0; dx < patch_size; dx += 7) {
                            float mr = 0.0f, mg = 0.0f, mb = 0.0f;
                            for (uint32_t sy = 0; sy < 4 && (dy + sy) < patch_size; ++sy) {
                                for (uint32_t sx = 0; sx < 4 && (dx + sx) < patch_size; ++sx) {
                                    const size_t idx = static_cast<size_t>(py * patch_size + dy + sy) * target_w + (px * patch_size + dx + sx);
                                    mr += rp[idx]; mg += gp[idx]; mb += bp[idx];
                                }
                            }
                            const uint8_t qr = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround((mr * 0.0625f + 2.0f) * 8.0f)), 0, 31));
                            const uint8_t qg = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround((mg * 0.0625f + 2.0f) * 8.0f)), 0, 31));
                            const uint8_t qb = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround((mb * 0.0625f + 2.0f) * 8.0f)), 0, 31));
                            h = (h ^ qr) * 1099511628211ULL;
                            h = (h ^ qg) * 1099511628211ULL;
                            h = (h ^ qb) * 1099511628211ULL;
                        }
                    }
                    out_patch_hashes[py * gx + px] = h;
                }
            }
        }
    }

private:
    struct MmapRegion {
        const uint8_t* base = nullptr;
        size_t len = 0;
        id<MTLBuffer> buf = nil;
    };
    struct NocopyEntry {
        void* ptr = nullptr;
        size_t len = 0;
        id<MTLBuffer> buf = nil;
    };
    struct GraphScratchLayout {
        size_t x = 0, xn = 0, big = 0, mid1 = 0, mid2 = 0;
        size_t kbuf = 0, vbuf = 0, gate = 0, up = 0, act = 0;
        size_t conv_out = 0, alpha = 0, beta = 0;
        size_t moe_logits = 0, moe_ids = 0, moe_w = 0, moe_act = 0, moe_sh_out = 0, moe_sh_gate = 0;
        size_t res_hc = 0, hc_xn = 0, hc_gate = 0, hc_lo_raw = 0, hc_lo = 0, hc_inj = 0, ple_emb = 0;
        size_t qsa_kraw = 0, qsa_q = 0, qsa_scores = 0, qsa_sel_pools = 0, qsa_sel_cnt = 0;
        size_t mtp_h_in = 0, mtp_eh_in = 0;
        size_t pos4d = 0, ds_buf = 0, row_ids = 0, logits = 0;
        size_t am_part = 0, am_out = 0, rec_snap = 0;
    };

    id<MTLComputePipelineState> make_pso(NSString* fn_name) {
        id<MTLFunction> fn = [library_ newFunctionWithName:fn_name];
        if (!fn) return nil;
        NSError* err = nil;
        return [device_ newComputePipelineStateWithFunction:fn error:&err];
    }

    id<MTLComputePipelineState> make_pso_fc(NSString* fn_name, uint32_t fc_val, NSUInteger fc_idx) {
        MTLFunctionConstantValues* cv = [[MTLFunctionConstantValues alloc] init];
        [cv setConstantValue:&fc_val type:MTLDataTypeUInt atIndex:fc_idx];
        NSError* err = nil;
        id<MTLFunction> fn = [library_ newFunctionWithName:fn_name constantValues:cv error:&err];
        if (!fn) return nil;
        return [device_ newComputePipelineStateWithFunction:fn error:&err];
    }

    id<MTLComputePipelineState> make_pso_rms(NSString* fn_name, bool rms_fused) {
        MTLFunctionConstantValues* cv = [[MTLFunctionConstantValues alloc] init];
        [cv setConstantValue:&rms_fused type:MTLDataTypeBool atIndex:2];
        NSError* err = nil;
        id<MTLFunction> fn = [library_ newFunctionWithName:fn_name constantValues:cv error:&err];
        if (!fn) return nil;
        return [device_ newComputePipelineStateWithFunction:fn error:&err];
    }

    id<MTLComputePipelineState> make_pso_wt_rms(NSString* fn_name, uint32_t wt_code, bool rms_fused) {
        MTLFunctionConstantValues* cv = [[MTLFunctionConstantValues alloc] init];
        [cv setConstantValue:&wt_code   type:MTLDataTypeUInt atIndex:0];
        [cv setConstantValue:&rms_fused type:MTLDataTypeBool atIndex:2];
        NSError* err = nil;
        id<MTLFunction> fn = [library_ newFunctionWithName:fn_name constantValues:cv error:&err];
        if (!fn) return nil;
        return [device_ newComputePipelineStateWithFunction:fn error:&err];
    }

    id<MTLComputePipelineState> get_q4_0_mv_rms() { if (!pso_q4_0_mv_[1]) pso_q4_0_mv_[1] = make_pso_rms(@"prt_q4_0_mv4", true); return pso_q4_0_mv_[1]; }
    id<MTLComputePipelineState> get_q4_0_gu_rms() { if (!pso_q4_0_gu_[1]) pso_q4_0_gu_[1] = make_pso_rms(@"prt_q4_0_gate_up_swiglu", true); return pso_q4_0_gu_[1]; }
    id<MTLComputePipelineState> get_q4_1_mv_pso(bool rms) { int i = rms ? 1 : 0; if (!pso_q4_1_mv_[i]) pso_q4_1_mv_[i] = make_pso_rms(@"prt_q4_1_mv2", rms); return pso_q4_1_mv_[i]; }
    id<MTLComputePipelineState> get_q5_0_mv_pso(bool rms) { int i = rms ? 1 : 0; if (!pso_q5_0_mv_[i]) pso_q5_0_mv_[i] = make_pso_rms(@"prt_q5_0_mv2", rms); return pso_q5_0_mv_[i]; }
    id<MTLComputePipelineState> get_q8_0_mv_rms() { if (!pso_q8_0_mv_[1]) pso_q8_0_mv_[1] = make_pso_rms(@"prt_q8_0_mv4", true); return pso_q8_0_mv_[1]; }
    id<MTLComputePipelineState> get_q8_0_gu_rms() { if (!pso_q8_0_gu_[1]) pso_q8_0_gu_[1] = make_pso_rms(@"prt_q8_0_gate_up_swiglu", true); return pso_q8_0_gu_[1]; }
    id<MTLComputePipelineState> get_q2_k_mv_pso(bool rms) { int i = rms ? 1 : 0; if (!pso_q2_k_mv_[i]) pso_q2_k_mv_[i] = make_pso_rms(@"prt_q2_k_mv2", rms); return pso_q2_k_mv_[i]; }
    id<MTLComputePipelineState> get_q3_k_mv_pso(bool rms) { int i = rms ? 1 : 0; if (!pso_q3_k_mv_[i]) pso_q3_k_mv_[i] = make_pso_rms(@"prt_q3_k_mv2", rms); return pso_q3_k_mv_[i]; }
    id<MTLComputePipelineState> get_q4_k_mv_rms() { if (!pso_q4_k_mv_[1]) pso_q4_k_mv_[1] = make_pso_rms(@"prt_q4_k_mv2", true); return pso_q4_k_mv_[1]; }
    id<MTLComputePipelineState> get_q4_k_gu_rms() { if (!pso_q4_k_gu_[1]) pso_q4_k_gu_[1] = make_pso_rms(@"prt_q4_k_gate_up_swiglu", true); return pso_q4_k_gu_[1]; }
    id<MTLComputePipelineState> get_q5_k_mv_pso(bool rms) { int i = rms ? 1 : 0; if (!pso_q5_k_mv_[i]) pso_q5_k_mv_[i] = make_pso_rms(@"prt_q5_k_mv2", rms); return pso_q5_k_mv_[i]; }
    id<MTLComputePipelineState> get_q6_k_mv_rms() { if (!pso_q6_k_mv_[1]) pso_q6_k_mv_[1] = make_pso_rms(@"prt_q6_k_mv2", true); return pso_q6_k_mv_[1]; }
    id<MTLComputePipelineState> get_moe_gu_pso(int sg, int su) {
        if (sg < 0 || sg >= int(kNumSpecTypes) || su < 0 || su >= int(kNumSpecTypes)) return nil;
        if (!pso_moe_gu_[sg][su]) {
            MTLFunctionConstantValues* cv = [[MTLFunctionConstantValues alloc] init];
            uint32_t cg = slot_to_wt_code(sg), cu = slot_to_wt_code(su);
            [cv setConstantValue:&cg type:MTLDataTypeUInt atIndex:0];
            [cv setConstantValue:&cu type:MTLDataTypeUInt atIndex:3];
            NSError* err = nil;
            id<MTLFunction> fn = [library_ newFunctionWithName:@"prt_moe_gate_up_swiglu" constantValues:cv error:&err];
            if (fn) pso_moe_gu_[sg][su] = [device_ newComputePipelineStateWithFunction:fn error:&err];
        }
        return pso_moe_gu_[sg][su];
    }
    id<MTLComputePipelineState> get_moe_down_pso(int sd) {
        if (sd < 0 || sd >= int(kNumSpecTypes)) return nil;
        if (!pso_moe_down_[sd]) pso_moe_down_[sd] = make_pso_fc(@"prt_moe_down_accum", slot_to_wt_code(sd), 0);
        return pso_moe_down_[sd];
    }

    id<MTLComputePipelineState> get_gemm8x32_pso(int slot) {
        if (slot < 0 || slot >= int(kNumSpecTypes)) return nil;
        if (!pso_gemm8x32_[slot]) pso_gemm8x32_[slot] = make_pso_fc(@"prt_gemm_sg8x32", slot_to_wt_code(slot), 0);
        return pso_gemm8x32_[slot];
    }
    id<MTLComputePipelineState> get_gemm32x32_pso(int slot) {
        if (slot < 0 || slot >= int(kNumSpecTypes)) return nil;
        if (!pso_gemm32x32_[slot]) pso_gemm32x32_[slot] = make_pso_fc(@"prt_gemm_sg32x32", slot_to_wt_code(slot), 0);
        return pso_gemm32x32_[slot];
    }
    id<MTLComputePipelineState> get_float_mv_pso(int slot, bool rms) {
        if (slot < 0 || slot >= int(kNumSpecTypes)) return nil;
        int ri = rms ? 1 : 0;
        if (!pso_float_mv_[ri][slot]) pso_float_mv_[ri][slot] = make_pso_wt_rms(@"prt_float_mv", slot_to_wt_code(slot), rms);
        return pso_float_mv_[ri][slot];
    }
    id<MTLComputePipelineState> get_sparse_pso(int slot) {
        if (slot < 0 || slot >= int(kNumSpecTypes)) return nil;
        if (!pso_sparse_spec_[slot]) pso_sparse_spec_[slot] = make_pso_fc(@"prt_sparse_mv_rows", slot_to_wt_code(slot), 0);
        return pso_sparse_spec_[slot];
    }
    id<MTLComputePipelineState> get_lm_argmax_pso(int slot, bool rms) {
        if (slot != 0 && slot != 2 && slot != 3 && slot != 4 && slot != 5) return nil;
        int ri = rms ? 1 : 0;
        if (!pso_lm_argmax_[ri][slot]) pso_lm_argmax_[ri][slot] = make_pso_wt_rms(@"prt_lmhead_argmax_s1", slot_to_wt_code(slot), rms);
        return pso_lm_argmax_[ri][slot];
    }
    id<MTLComputePipelineState> get_lm_argmax_m_pso(int slot, bool rms) {
        if (slot < 0 || slot >= int(kNumSpecTypes)) return nil;
        int ri = rms ? 1 : 0;
        if (!pso_lm_argmax_m_[ri][slot]) pso_lm_argmax_m_[ri][slot] = make_pso_wt_rms(@"prt_lmhead_argmax_m_s1", slot_to_wt_code(slot), rms);
        return pso_lm_argmax_m_[ri][slot];
    }
    id<MTLComputePipelineState> get_gqa_pso(uint32_t hd) {
        int s = (hd == 64u) ? 0 : ((hd == 128u) ? 1 : ((hd == 256u) ? 2 : 3));
        uint32_t fc_hd = (s < 3) ? hd : 0u;
        if (!pso_gqa_spec_[s]) pso_gqa_spec_[s] = make_pso_fc(@"prt_gqa_attn", fc_hd, 1);
        return pso_gqa_spec_[s];
    }
    id<MTLComputePipelineState> get_gqa_qsa_pso(uint32_t hd) {
        int s = (hd == 64u) ? 0 : ((hd == 128u) ? 1 : ((hd == 256u) ? 2 : 3));
        uint32_t fc_hd = (s < 3) ? hd : 0u;
        if (!pso_gqa_qsa_spec_[s]) pso_gqa_qsa_spec_[s] = make_pso_fc(@"prt_gqa_attn_qsa", fc_hd, 1);
        return pso_gqa_qsa_spec_[s];
    }
    id<MTLComputePipelineState> get_gqa_flash_pso(uint32_t hd) {
        int s = (hd == 64u) ? 0 : ((hd == 128u) ? 1 : -1);
        if (s < 0) return nil;
        if (!pso_gqa_flash_[s]) pso_gqa_flash_[s] = make_pso_fc(@"prt_gqa_flash_prefill", hd, 1);
        return pso_gqa_flash_[s];
    }

    bool ensure_io_buffers(size_t req_bytes) {
        if (req_bytes <= io_cap_bytes_ && in_buf_ && out_buf_) return true;
        if (DecodeAllocationTracker::is_in_decode_scope()) return false;
        const size_t new_cap = std::max<size_t>(4ULL * 1024ULL * 1024ULL,
            std::min<size_t>(32ULL * 1024ULL * 1024ULL, (req_bytes + 1048575ULL) & ~1048575ULL));
        if (new_cap < req_bytes) return false;
        @autoreleasepool {
            id<MTLBuffer> nb_in  = [device_ newBufferWithLength:new_cap options:MTLResourceStorageModeShared];
            id<MTLBuffer> nb_out = [device_ newBufferWithLength:new_cap options:MTLResourceStorageModeShared];
            if (!nb_in || !nb_out) return false;
            in_buf_ = nb_in;
            out_buf_ = nb_out;
            io_cap_bytes_ = new_cap;
            return true;
        }
    }

    static bool linear_supported(TensorType t, uint32_t in_dim) noexcept {
        switch (t) {
            case TensorType::Q4_0:
            case TensorType::Q4_1:
            case TensorType::Q5_0:
            case TensorType::Q8_0: return (in_dim % 32u == 0);
            case TensorType::Q2_K:
            case TensorType::Q3_K:
            case TensorType::Q4_K:
            case TensorType::Q5_K:
            case TensorType::Q6_K: return (in_dim % 256u == 0);
            case TensorType::F16:
            case TensorType::BF16:
            case TensorType::F32:  return true;
        }
        return false;
    }

    bool resolve_weight_ptr(const void* ptr, size_t len, id<MTLBuffer> __strong& out_buf, uint64_t& out_off) const noexcept {
        const auto* u8 = static_cast<const uint8_t*>(ptr);
        for (const auto& reg : mmap_regions_) {
            if (reg.buf && u8 >= reg.base && u8 + len <= reg.base + reg.len) {
                out_buf = reg.buf;
                out_off = static_cast<uint64_t>(u8 - reg.base);
                return true;
            }
        }
        return false;
    }

    const uint8_t* find_region_base(id<MTLBuffer> buf) const noexcept {
        for (const auto& reg : mmap_regions_) {
            if (reg.buf == buf) return reg.base;
        }
        return nullptr;
    }

    id<MTLBuffer> bind_nocopy_cached(void* ptr, size_t byte_len) {
        if (!ptr || byte_len == 0 || !device_) return nil;
        for (const auto& e : nocopy_cache_) {
            if (e.ptr == ptr && e.len == byte_len) return e.buf;
        }
        const size_t page_sz = 16384;
        if ((reinterpret_cast<uintptr_t>(ptr) & (page_sz - 1)) != 0 || (byte_len & (page_sz - 1)) != 0) {
            return nil;
        }
        @autoreleasepool {
            id<MTLBuffer> buf = [device_ newBufferWithBytesNoCopy:ptr
                                                           length:byte_len
                                                          options:(MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked)
                                                      deallocator:nil];
            if (!buf) return nil;
            if (nocopy_cache_.size() >= 16) nocopy_cache_.erase(nocopy_cache_.begin());
            nocopy_cache_.push_back({ptr, byte_len, buf});
            return buf;
        }
    }

    ComputeBackend* fallback_ = nullptr;
    std::unique_ptr<ComputeBackend> owned_fallback_;
    bool hybrid_dispatch_ = true;
    std::atomic<bool> is_foreground_{true};
    std::mutex gpu_mu_;

    id<MTLDevice> device_ = nil;
    id<MTLCommandQueue> queue_ = nil;
    id<MTLLibrary> library_ = nil;

    id<MTLComputePipelineState> pso_q4_0_mv_[2]  = { nil };
    id<MTLComputePipelineState> pso_q4_0_gu_[2]  = { nil };
    id<MTLComputePipelineState> pso_q4_1_mv_[2]  = { nil };
    id<MTLComputePipelineState> pso_q5_0_mv_[2]  = { nil };
    id<MTLComputePipelineState> pso_q8_0_mv_[2]  = { nil };
    id<MTLComputePipelineState> pso_q8_0_gu_[2]  = { nil };
    id<MTLComputePipelineState> pso_q2_k_mv_[2]  = { nil };
    id<MTLComputePipelineState> pso_q3_k_mv_[2]  = { nil };
    id<MTLComputePipelineState> pso_q4_k_mv_[2]  = { nil };
    id<MTLComputePipelineState> pso_q4_k_gu_[2]  = { nil };
    id<MTLComputePipelineState> pso_q5_k_mv_[2]  = { nil };
    id<MTLComputePipelineState> pso_q6_k_mv_[2]  = { nil };
    id<MTLComputePipelineState> pso_float_mv_[2][kNumSpecTypes]   = { { nil } };
    id<MTLComputePipelineState> pso_gemm8x32_[kNumSpecTypes]      = { nil };
    id<MTLComputePipelineState> pso_gemm32x32_[kNumSpecTypes]     = { nil };
    id<MTLComputePipelineState> pso_sparse_spec_[kNumSpecTypes]   = { nil };
    id<MTLComputePipelineState> pso_lm_argmax_[2][kNumSpecTypes]   = { { nil } };
    id<MTLComputePipelineState> pso_lm_argmax_m_[2][kNumSpecTypes] = { { nil } };
    id<MTLComputePipelineState> pso_moe_gu_[kNumSpecTypes][kNumSpecTypes] = { { nil } };
    id<MTLComputePipelineState> pso_moe_down_[kNumSpecTypes]      = { nil };
    id<MTLComputePipelineState> pso_gqa_spec_[4]                  = { nil };
    id<MTLComputePipelineState> pso_gqa_qsa_spec_[4]              = { nil };
    id<MTLComputePipelineState> pso_gqa_flash_[2]                 = { nil };
    id<MTLComputePipelineState> pso_rmsnorm_          = nil;
    id<MTLComputePipelineState> pso_qk_rope_kv_       = nil;
    id<MTLComputePipelineState> pso_swiglu_           = nil;
    id<MTLComputePipelineState> pso_mul_sig_ig_       = nil;
    id<MTLComputePipelineState> pso_ds_add_           = nil;
    id<MTLComputePipelineState> pso_lfm2_conv_        = nil;
    id<MTLComputePipelineState> pso_q35_convl2_       = nil;
    id<MTLComputePipelineState> pso_q35_dmulti_       = nil;
    id<MTLComputePipelineState> pso_q35_gnorm_        = nil;
    id<MTLComputePipelineState> pso_moe_topk_         = nil;
    id<MTLComputePipelineState> pso_hc_init_          = nil;
    id<MTLComputePipelineState> pso_hc_norm_          = nil;
    id<MTLComputePipelineState> pso_hc_split_silu_    = nil;
    id<MTLComputePipelineState> pso_hc_gate_collapse_ = nil;
    id<MTLComputePipelineState> pso_hc_combine_       = nil;
    id<MTLComputePipelineState> pso_hc_up_collapse_q4_ = nil;
    id<MTLComputePipelineState> pso_ple_gate_         = nil;
    id<MTLComputePipelineState> pso_ple_conv_         = nil;
    id<MTLComputePipelineState> pso_qsa_kraw_         = nil;
    id<MTLComputePipelineState> pso_qsa_kpool_        = nil;
    id<MTLComputePipelineState> pso_qsa_qnorm_        = nil;
    id<MTLComputePipelineState> pso_qsa_topk_         = nil;
    id<MTLComputePipelineState> pso_mtp_eh_concat_    = nil;
    id<MTLComputePipelineState> pso_argmax_s2_        = nil;
    id<MTLComputePipelineState> pso_img_              = nil;

    size_t io_cap_bytes_ = 0;
    id<MTLBuffer> in_buf_  = nil;
    id<MTLBuffer> out_buf_ = nil;
    std::vector<MmapRegion> mmap_regions_;
    std::vector<NocopyEntry> nocopy_cache_;

    bool graph_ready_ = false;
    LlmModelGraphDesc graph_desc_ {};
    std::vector<LlmLayerGraphDesc> graph_layers_;
    id<MTLBuffer> graph_wbuf_ = nil;
    const uint8_t* graph_wbase_ = nullptr;
    id<MTLBuffer> graph_scratch_ = nil;
    GraphScratchLayout graph_layout_ {};
    uint32_t graph_max_m_ = 0;
    uint32_t graph_max_ctx_ = 0;
};

std::unique_ptr<ComputeBackend> create_metal_backend(ComputeBackend* cpu_fallback) {
    auto b = std::make_unique<MetalBackend>(cpu_fallback);
    if (!b->init()) return nullptr;
    return b;
}

} // namespace pocketrt

#else

namespace pocketrt {
std::unique_ptr<ComputeBackend> create_metal_backend(ComputeBackend*) {
    return nullptr;
}
} // namespace pocketrt

#endif
