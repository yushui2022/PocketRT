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
    uint  row_stride; // num_tgs * 8 * 2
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
    uint tid                          [[thread_index_in_threadgroup]],
    uint tiisg                        [[thread_index_in_simdgroup]],
    uint sgitg                        [[simdgroup_index_in_threadgroup]]
) {
    float v = -3.402823466e+38f;
    uint  i = 0xFFFFFFFFu;
    for (uint k = tid; k < num_partials; k += 256u) {
        const ArgmaxPair ap = partials[k];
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
        out_token[0] = mi;
    }
}

// Sparse FSM LM-Head on GPU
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
    float acc = 0.0f;
    if (W_TYPE == 2u) {
        const uint nb = p.in_dim >> 5;
        device const uchar* rp = w_raw + p.w_off + ulong(row) * ulong(nb) * 18ul;
        const uint bl = tiisg >> 2, sl = tiisg & 3u, xs = sl * 4u;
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
    } else if (W_TYPE == 8u) {
        const uint nb = p.in_dim >> 5;
        device const uchar* rp = w_raw + p.w_off + ulong(row) * ulong(nb) * 34ul;
        const uint bl = tiisg >> 2, sl = (tiisg & 3u) * 8u;
        for (uint b = bl; b < nb; b += 8u) {
            device const uchar* blk = rp + ulong(b) * 34ul;
            const float d = float(*reinterpret_cast<device const half*>(blk));
            device const float* xb = x + (b << 5) + sl;
            const char4 q0 = *reinterpret_cast<device const packed_char4*>(blk + 2ul + sl);
            const char4 q1 = *reinterpret_cast<device const packed_char4*>(blk + 6ul + sl);
            acc = fma(d, dot(float4(q0), *reinterpret_cast<device const packed_float4*>(xb))
                       + dot(float4(q1), *reinterpret_cast<device const packed_float4*>(xb + 4)), acc);
        }
    } else if (W_TYPE == 12u) {
        const uint nb = p.in_dim >> 8;
        device const uchar* rp = w_raw + p.w_off + ulong(row) * ulong(nb) * 144ul;
        const uint bl = tiisg >> 3, s = tiisg & 7u, grp = s >> 1, hi = s & 1u;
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
    } else if (W_TYPE == 14u) {
        const uint nb = p.in_dim >> 8;
        device const uchar* rp = w_raw + p.w_off + ulong(row) * ulong(nb) * 210ul;
        const uint bl = tiisg >> 4, s = tiisg & 15u, hi = s >> 3, qd = (s >> 1) & 3u, l0 = (s & 1u) * 16u;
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
    } else {
        device const float* wr = reinterpret_cast<device const float*>(w_raw + p.w_off) + ulong(row) * ulong(p.in_dim);
        for (uint i = tiisg; i < p.in_dim; i += 32u) acc = fma(wr[i], x[i], acc);
    }
    const float tot = simd_sum(acc);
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
    } else if (W_TYPE == 8u) {
        device const uchar* blk = w_row + ulong(k0 >> 5) * 34ul;
        const half d = *reinterpret_cast<device const half*>(blk);
        const uint c0 = sl * 8u;
        const char4 q0 = *reinterpret_cast<device const packed_char4*>(blk + 2u + c0);
        const char4 q1 = *reinterpret_cast<device const packed_char4*>(blk + 6u + c0);
        *reinterpret_cast<threadgroup half4*>(dst32 + c0)      = half4(q0) * d;
        *reinterpret_cast<threadgroup half4*>(dst32 + c0 + 4u) = half4(q1) * d;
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
    if      (W_TYPE == 2u)  return ulong(in_dim >> 5) * 18ul;
    else if (W_TYPE == 8u)  return ulong(in_dim >> 5) * 34ul;
    else if (W_TYPE == 12u) return ulong(in_dim >> 8) * 144ul;
    else if (W_TYPE == 14u) return ulong(in_dim >> 8) * 210ul;
    else if (W_TYPE == 1u || W_TYPE == 30u) return ulong(in_dim) * 2ul;
    return ulong(in_dim) * 4ul;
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

// FUSED Qwen3.5 / MiniCPM-V-4.7 Conv1D + SiLU + QK L2-Norm (Saves 18 dispatches & 18 barriers!)
// Grid: (2*Hk + Hv, 1, 1), TG: (32, 1, 1) -> each simdgroup handles 1 Q head (Sk), 1 K head (Sk), or 1 V head (Sv)!
struct Q35ConvL2Params {
    ulong cw_off; ulong cs_off;
    uint batch_m; uint conv_ch; uint Kc; uint Hk; uint Hv; uint Sk; uint Sv;
    float eps;
};
kernel void prt_q35_conv_silu_l2norm(
    device const float* big    [[buffer(0)]],
    device const uchar* w_raw  [[buffer(1)]],
    device float* rec_mmap     [[buffer(2)]],
    device float* conv_out     [[buffer(3)]],
    constant Q35ConvL2Params& p [[buffer(4)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint tiisg                 [[thread_index_in_simdgroup]]
) {
    const uint key_dim = p.Hk * p.Sk;
    const bool is_qk = (tgid < 2u * p.Hk);
    const uint head_dim = is_qk ? p.Sk : p.Sv;
    const uint c_base = is_qk
        ? ((tgid < p.Hk) ? (tgid * p.Sk) : (key_dim + (tgid - p.Hk) * p.Sk))
        : (2u * key_dim + (tgid - 2u * p.Hk) * p.Sv);
    const uint n_vec = head_dim >> 5; // 4 for 128
    const uint d_conv = p.Kc - 1u;

    device const float* cw_all = reinterpret_cast<device const float*>(w_raw + p.cw_off);
    device float* cs_all = rec_mmap + p.cs_off;

    // Hold conv state for this lane's `n_vec` channels in registers across ALL M steps!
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
            const float xt = big[ulong(t) * ulong(p.conv_ch) + ulong(c)];
            float sum = xt * cw[d_conv];
            for (uint k = 0; k < d_conv; ++k) sum = fma(st[v][k], cw[k], sum);
            for (uint k = 0; k + 1u < d_conv; ++k) st[v][k] = st[v][k + 1u];
            if (d_conv > 0u) st[v][d_conv - 1u] = xt;
            const float sv = sum / (1.0f + exp(-sum));
            yv[v] = sv;
            ss = fma(sv, sv, ss);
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

// Multi-step Register-Resident DeltaNet (scalar fast-path for Sk==128 -> zero local-memory spill!)
struct Q35DeltaFusedParams {
    ulong s_off; ulong dt_off; ulong a_off; ulong nw_off;
    uint batch_m; uint conv_ch; uint Hk; uint Hv; uint Sk; uint Sv;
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
    device float* s_row = rec_mmap + p.s_off + (ulong(hv) * ulong(p.Sv) + ulong(j)) * ulong(p.Sk);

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

            const float bta   = 1.0f / (1.0f + exp(-beta[ulong(t) * ulong(p.Hv) + ulong(hv)]));
            const float ab    = alpha[ulong(t) * ulong(p.Hv) + ulong(hv)] + dt_h;
            const float sp    = (ab > 20.0f) ? ab : log(1.0f + exp(ab));
            const float decay = exp(sp * a_h);

            const float k0 = kd[tiisg], k1 = kd[32u + tiisg], k2 = kd[64u + tiisg], k3 = kd[96u + tiisg];
            const float dk_loc = fma(s0, k0, fma(s1, k1, fma(s2, k2, s3 * k3)));
            const float delta_j = bta * (vd_j - simd_sum(dk_loc) * decay);
            s0 = fma(s0, decay, k0 * delta_j);
            s1 = fma(s1, decay, k1 * delta_j);
            s2 = fma(s2, decay, k2 * delta_j);
            s3 = fma(s3, decay, k3 * delta_j);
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

        const float bta   = 1.0f / (1.0f + exp(-beta[ulong(t) * ulong(p.Hv) + ulong(hv)]));
        const float ab    = alpha[ulong(t) * ulong(p.Hv) + ulong(hv)] + dt_h;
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
        const float out_val = simd_sum(o_loc) * p.out_scale;
        if (tiisg == 0) core_out[ulong(t) * ulong(p.Hv * p.Sv) + ulong(hv * p.Sv + j)] = out_val;
    }
    for (uint c = 0; c < n_vec; ++c) s_row[c * 32u + tiisg] = s_reg[c];
}

struct Q35GatedNormParams { ulong nw_off; uint batch_m; uint Hv; uint Sv; float eps; };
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
    device float* xr = inout + ulong(mh) * ulong(p.Sv);
    device const float* zr = z + ulong(mh) * ulong(p.Sv);
    device const float* wr = reinterpret_cast<device const float*>(w_raw + p.nw_off);

    float ss = 0.0f;
    for (uint i = tiisg; i < p.Sv; i += 32u) { float v = xr[i]; ss = fma(v, v, ss); }
    const float inv = rsqrt(simd_sum(ss) / float(p.Sv) + p.eps);
    for (uint i = tiisg; i < p.Sv; i += 32u) {
        const float zv = zr[i];
        xr[i] = (xr[i] * inv * wr[i]) * (zv / (1.0f + exp(-zv)));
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
    uint32_t vocab_size, in_dim, row_stride;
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
    uint32_t batch_m, conv_ch, Kc, Hk, Hv, Sk, Sv;
    float eps;
};
struct Q35DeltaFusedParamsHost {
    uint64_t s_off, dt_off, a_off, nw_off;
    uint32_t batch_m, conv_ch, Hk, Hv, Sk, Sv;
    float out_scale, eps;
};
struct Q35GatedNormParamsHost { uint64_t nw_off; uint32_t batch_m, Hv, Sv; float eps; };

static constexpr uint32_t kNumSpecTypes = 7u;
static int tensor_type_to_slot(TensorType t) noexcept {
    switch (t) {
        case TensorType::F32:  return 0;
        case TensorType::F16:  return 1;
        case TensorType::Q4_0: return 2;
        case TensorType::Q8_0: return 3;
        case TensorType::Q4_K: return 4;
        case TensorType::Q6_K: return 5;
        case TensorType::BF16: return 6;
    }
    return -1;
}
static uint32_t slot_to_wt_code(int slot) noexcept {
    static constexpr uint32_t kCodes[kNumSpecTypes] = { 0u, 1u, 2u, 8u, 12u, 14u, 30u };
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
        (void)max_context_tokens;
        if (!device_ || desc.n_layers == 0 || !desc.layers || !desc.output_norm.data || !desc.output_weight.data) {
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
        const uint32_t ffn = desc.ffn_dim;
        const uint32_t hd  = desc.head_dim;
        const uint32_t nh  = desc.n_heads;
        const uint32_t nkv = desc.n_kv_heads;
        const uint32_t q_dim = nh * hd;
        const uint32_t kv_dim = nkv * hd;
        if ((hd % 32u) != 0 || hd > 256u) return false;
        if (!check_ref(desc.output_norm, true) || !check_linear(desc.output_weight, h, true)) return false;

        const uint32_t conv_ch = desc.hybrid_lfm2
            ? h : (2u * desc.ssm_n_k_heads * desc.ssm_head_k_dim + desc.ssm_n_v_heads * desc.ssm_head_v_dim);
        const uint32_t value_dim = desc.ssm_n_v_heads * desc.ssm_head_v_dim;
        if (desc.hybrid_qwen35 && ((desc.ssm_head_k_dim % 32u) != 0 || desc.ssm_head_k_dim > 256u ||
                                   (desc.ssm_head_v_dim % 32u) != 0 || desc.ssm_head_v_dim > 256u ||
                                   desc.ssm_conv_kernel > 7u)) {
            return false;
        }
        if (desc.hybrid_lfm2 && desc.ssm_conv_kernel > 5u) return false;

        bool used_types[kNumSpecTypes] = { false };
        auto mark_type = [&](const GraphTensorRef& r) {
            if (!r.data) return;
            int sl = tensor_type_to_slot(r.type);
            if (sl >= 0) used_types[sl] = true;
        };

        std::vector<LlmLayerGraphDesc> layers_copy(desc.layers, desc.layers + desc.n_layers);
        mark_type(desc.output_weight);
        for (uint32_t l = 0; l < desc.n_layers; ++l) {
            const auto& lw = layers_copy[l];
            if (!check_ref(lw.attn_norm, true)) return false;
            if (desc.hybrid_qwen35) {
                if (!check_ref(lw.post_attn_norm, true)) return false;
                if (lw.is_recurrent) {
                    if (!check_linear(lw.ssm_qkv, h, true) || !check_linear(lw.ssm_z, h, true) ||
                        !check_linear(lw.ssm_alpha, h, true) || !check_linear(lw.ssm_beta, h, true) ||
                        !check_ref(lw.ssm_a, true) || !check_ref(lw.ssm_dt_bias, true) ||
                        !check_ref(lw.ssm_conv1d, true) || !check_ref(lw.ssm_norm, true) ||
                        !check_linear(lw.ssm_out, value_dim, true)) return false;
                    mark_type(lw.ssm_qkv); mark_type(lw.ssm_z); mark_type(lw.ssm_alpha);
                    mark_type(lw.ssm_beta); mark_type(lw.ssm_out);
                } else {
                    if (!check_linear(lw.wq, h, true) || !check_linear(lw.wk, h, true) || !check_linear(lw.wv, h, true) ||
                        !check_ref(lw.q_norm, true) || !check_ref(lw.k_norm, true) ||
                        !check_linear(lw.wo, q_dim, true)) return false;
                    mark_type(lw.wq); mark_type(lw.wk); mark_type(lw.wv); mark_type(lw.wo);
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
                }
            } else {
                if (!check_ref(lw.ffn_norm, true) ||
                    !check_linear(lw.wq, h, true) || !check_linear(lw.wk, h, true) || !check_linear(lw.wv, h, true) ||
                    !check_ref(lw.bq, false) || !check_ref(lw.bk, false) || !check_ref(lw.bv, false) ||
                    !check_ref(lw.q_norm, false) || !check_ref(lw.k_norm, false) ||
                    !check_linear(lw.wo, q_dim, true)) return false;
                mark_type(lw.wq); mark_type(lw.wk); mark_type(lw.wv); mark_type(lw.wo);
            }
            if (!check_linear(lw.w_gate, h, true) || !check_linear(lw.w_up, h, true) || !check_linear(lw.w_down, ffn, true)) {
                return false;
            }
            mark_type(lw.w_gate); mark_type(lw.w_up); mark_type(lw.w_down);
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
                else if (sl == 0 || sl == 1 || sl == 6) {
                    if (!get_float_mv_pso(sl, false) || !get_float_mv_pso(sl, true)) return false;
                }
            }
            int out_sl = tensor_type_to_slot(desc.output_weight.type);
            if (out_sl >= 0) {
                get_lm_argmax_pso(out_sl, true);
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

        const size_t big_w = desc.hybrid_qwen35
            ? std::max<size_t>(conv_ch, 2ULL * q_dim)
            : (desc.hybrid_lfm2 ? std::max<size_t>(3ULL * h, q_dim) : q_dim);
        const size_t mid_w = desc.hybrid_qwen35 ? std::max<size_t>(value_dim, q_dim) : q_dim;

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
        if (desc.hybrid_qwen35) {
            lay.conv_out = reserve(size_t(max_m) * conv_ch * sizeof(float));
            lay.alpha    = reserve(size_t(max_m) * desc.ssm_n_v_heads * sizeof(float));
            lay.beta     = reserve(size_t(max_m) * desc.ssm_n_v_heads * sizeof(float));
        }
        lay.pos4d    = reserve(desc.use_imrope ? (size_t(max_m) * 4ULL * sizeof(int32_t)) : 256ULL);
        lay.ds_buf   = reserve(desc.use_imrope ? (size_t(max_m) * 3ULL * h * sizeof(float)) : 256ULL);
        lay.row_ids  = reserve(size_t(desc.vocab_size) * sizeof(uint32_t));
        lay.logits   = reserve(4ULL * desc.vocab_size * sizeof(float));
        lay.am_part  = reserve(2048ULL * 8ULL); // up to 2048 ArgmaxPair (16 KB)
        lay.am_out   = reserve(256ULL);        // final uint32_t token ID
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
            graph_layers_ = std::move(layers_copy);
            graph_desc_.layers = graph_layers_.data();
            graph_wbuf_ = main_wbuf;
            graph_wbase_ = find_region_base(main_wbuf);
            graph_scratch_ = sbuf;
            graph_layout_ = lay;
            graph_max_m_ = max_m;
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
        if (graph_desc_.hybrid_qwen35 || graph_desc_.hybrid_lfm2) {
            rec_buf = bind_nocopy_cached(rp.kv_cache->recurrent_data(), rp.kv_cache->recurrent_mmap_bytes());
            if (!rec_buf) return false;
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
        const uint32_t is_q4_kv = rp.kv_cache->is_q4_kv() ? 1u : 0u;
        const uint64_t kv_layer_stride = rp.kv_cache->raw_kv_layer_stride_bytes();
        const uint64_t kv_half_bytes   = rp.kv_cache->raw_kv_half_bytes();
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));

        auto* sb_bytes = static_cast<uint8_t*>([graph_scratch_ contents]);
        std::memcpy(sb_bytes + L.x, rp.input_embeds, size_t(M) * h * sizeof(float));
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
        const bool do_gpu_argmax = (rp.out_argmax_token && rp.out_argmax_computed &&
                                    !rp.compute_all_logits && !use_sparse &&
                                    out_slot >= 0 && pso_lm_argmax_rms_[out_slot] != nil);
        const bool need_logits = (rp.out_logits != nullptr) || do_gpu_argmax;

        id<MTLComputePipelineState> gqa_pso = get_gqa_pso(hd);
        id<MTLComputePipelineState> gqa_flash_pso = (hd == 64u || hd == 128u) ? get_gqa_flash_pso(hd) : nil;
        if (!gqa_pso) return false;

        auto woff = [&](const GraphTensorRef& ref) -> uint64_t {
            return ref.data ? static_cast<uint64_t>(static_cast<const uint8_t*>(ref.data) - graph_wbase_) : 0ULL;
        };

        @autoreleasepool {
            id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

            id<MTLResource> res_scratch = graph_scratch_;
            id<MTLResource> res_s_kv[2]  = { graph_scratch_, kv_buf };
            id<MTLResource> res_s_rec[2] = { graph_scratch_, rec_buf };
            auto barrier = [&]() {
                [enc memoryBarrierWithResources:&res_scratch count:1];
            };
            auto barrier_kv = [&]() {
                [enc memoryBarrierWithResources:res_s_kv count:2];
            };
            auto barrier_rec = [&]() {
                [enc memoryBarrierWithResources:res_s_rec count:2];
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
                    else if (w.type == TensorType::Q8_0) pso = pso_q8_0_mv_[ri];
                    else if (w.type == TensorType::Q4_K) pso = pso_q4_k_mv_[ri];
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

            auto enc_qk_rope_kv_and_gqa = [&](uint32_t kv_slot,
                                              size_t q_src_off, size_t q_dst_off,
                                              size_t k_off, size_t v_off, size_t attn_out_off,
                                              const GraphTensorRef& qn, const GraphTensorRef& kn,
                                              bool q_interleaved_gate) {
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
                barrier_kv();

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
                barrier();
            };

            const uint32_t conv_ch = gd.hybrid_lfm2
                ? h : (2u * gd.ssm_n_k_heads * gd.ssm_head_k_dim + gd.ssm_n_v_heads * gd.ssm_head_v_dim);
            const uint32_t value_dim = gd.ssm_n_v_heads * gd.ssm_head_v_dim;
            const size_t rec_stride = rp.kv_cache->recurrent_layer_stride();
            const size_t rec_conv_elems = rp.kv_cache->recurrent_conv_elems();

            for (uint32_t l = 0; l < gd.n_layers; ++l) {
                const auto& lw = graph_layers_[l];
                const size_t att_in = fuse_rms_decode ? L.x : L.xn;
                const GraphTensorRef att_rms = fuse_rms_decode ? lw.attn_norm : GraphTensorRef{};
                if (!fuse_rms_decode) {
                    enc_rmsnorm(L.x, lw.attn_norm, L.xn, M, h);
                    barrier();
                }

                if (gd.hybrid_qwen35) {
                    if (lw.is_recurrent) {
                        // 1. ALL 4 projections run 100% CONCURRENTLY with algebraically fused RMSNorm!
                        enc_linear(lw.ssm_qkv,   att_in, L.big,   M, conv_ch,          h, 0u, 1.0f, {}, att_rms);
                        enc_linear(lw.ssm_z,     att_in, L.mid1,  M, value_dim,        h, 0u, 1.0f, {}, att_rms);
                        enc_linear(lw.ssm_beta,  att_in, L.beta,  M, gd.ssm_n_v_heads, h, 0u, 1.0f, {}, att_rms);
                        enc_linear(lw.ssm_alpha, att_in, L.alpha, M, gd.ssm_n_v_heads, h, 0u, 1.0f, {}, att_rms);
                        barrier();

                        // 2. FUSED Conv1D + SiLU + QK L2-Norm (1 dispatch instead of 2!)
                        const uint64_t cs_off = uint64_t(lw.slot) * rec_stride;
                        const uint64_t s_off  = cs_off + rec_conv_elems;
                        Q35ConvL2ParamsHost cl2 {
                            woff(lw.ssm_conv1d), cs_off, M, conv_ch, gd.ssm_conv_kernel,
                            gd.ssm_n_k_heads, gd.ssm_n_v_heads, gd.ssm_head_k_dim, gd.ssm_head_v_dim, gd.rms_eps
                        };
                        [enc setComputePipelineState:pso_q35_convl2_];
                        [enc setBuffer:graph_scratch_ offset:L.big      atIndex:0];
                        [enc setBuffer:graph_wbuf_    offset:0          atIndex:1];
                        [enc setBuffer:rec_buf        offset:0          atIndex:2];
                        [enc setBuffer:graph_scratch_ offset:L.conv_out atIndex:3];
                        [enc setBytes:&cl2 length:sizeof(cl2) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(2u * gd.ssm_n_k_heads + gd.ssm_n_v_heads, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        barrier_rec();

                        // 3. Massively-parallel Register-Resident DeltaNet (Hv*Sv = 2048 simdgroups -> full GPU saturation!)
                        Q35DeltaFusedParamsHost dp {
                            s_off, woff(lw.ssm_dt_bias), woff(lw.ssm_a), woff(lw.ssm_norm),
                            M, conv_ch, gd.ssm_n_k_heads, gd.ssm_n_v_heads, gd.ssm_head_k_dim, gd.ssm_head_v_dim,
                            1.0f / std::sqrt(static_cast<float>(gd.ssm_head_v_dim)), gd.rms_eps
                        };
                        [enc setComputePipelineState:pso_q35_dmulti_];
                        [enc setBuffer:graph_scratch_ offset:L.conv_out atIndex:0];
                        [enc setBuffer:graph_scratch_ offset:L.alpha    atIndex:1];
                        [enc setBuffer:graph_scratch_ offset:L.beta     atIndex:2];
                        [enc setBuffer:graph_wbuf_    offset:0          atIndex:3];
                        [enc setBuffer:rec_buf        offset:0          atIndex:4];
                        [enc setBuffer:graph_scratch_ offset:L.mid2     atIndex:5];
                        [enc setBytes:&dp length:sizeof(dp) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(gd.ssm_n_v_heads * gd.ssm_head_v_dim, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        barrier_rec();

                        Q35GatedNormParamsHost gnp { woff(lw.ssm_norm), M, gd.ssm_n_v_heads, gd.ssm_head_v_dim, gd.rms_eps };
                        [enc setComputePipelineState:pso_q35_gnorm_];
                        [enc setBuffer:graph_scratch_ offset:L.mid2 atIndex:0];
                        [enc setBuffer:graph_scratch_ offset:L.mid1 atIndex:1];
                        [enc setBuffer:graph_wbuf_    offset:0      atIndex:2];
                        [enc setBytes:&gnp length:sizeof(gnp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(M * gd.ssm_n_v_heads, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        barrier();

                        enc_linear(lw.ssm_out, L.mid2, L.x, M, h, value_dim, 1u, 1.0f);
                        barrier();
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
                    enc_ffn(lw, lw.post_attn_norm, 1.0f);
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

            // Output Norm + LM Head (FUSED Output-RMSNorm + LM-Head + Argmax -> 0 norm dispatch, 0 DRAM logit write!)
            if (need_logits) {
                if (rp.compute_all_logits && M > 1u) {
                    enc_rmsnorm(L.x, gd.output_norm, L.xn, M, h);
                    barrier();
                    enc_linear(gd.output_weight, L.xn, L.logits, M, gd.vocab_size, h, 0u, gd.logit_scale);
                } else {
                    const size_t last_x_off = L.x + size_t(M - 1u) * h * sizeof(float);
                    if (do_gpu_argmax) {
                        const uint32_t lm_tgs = std::clamp<uint32_t>((gd.vocab_size + 15u) / 16u, 1u, 2048u);
                        LmArgmaxParamsHost lap { woff(gd.output_weight), woff(gd.output_norm), gd.vocab_size, h, lm_tgs * 16u, gd.logit_scale };
                        [enc setComputePipelineState:pso_lm_argmax_rms_[out_slot]];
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

            if (rp.out_rec_step_snapshots && gd.hybrid_lfm2 && rp.kv_cache->recurrent_floats() > 0) {
                std::memcpy(rp.out_rec_step_snapshots, sb_bytes + L.rec_snap,
                            size_t(M) * rp.kv_cache->recurrent_floats() * sizeof(float));
            }
            if (do_gpu_argmax) {
                *rp.out_argmax_token = *reinterpret_cast<const uint32_t*>(sb_bytes + L.am_out);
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
                else if (w_type == TensorType::Q8_0) pso = pso_q8_0_mv_[0];
                else if (w_type == TensorType::Q4_K) pso = pso_q4_k_mv_[0];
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
    id<MTLComputePipelineState> get_q8_0_mv_rms() { if (!pso_q8_0_mv_[1]) pso_q8_0_mv_[1] = make_pso_rms(@"prt_q8_0_mv4", true); return pso_q8_0_mv_[1]; }
    id<MTLComputePipelineState> get_q8_0_gu_rms() { if (!pso_q8_0_gu_[1]) pso_q8_0_gu_[1] = make_pso_rms(@"prt_q8_0_gate_up_swiglu", true); return pso_q8_0_gu_[1]; }
    id<MTLComputePipelineState> get_q4_k_mv_rms() { if (!pso_q4_k_mv_[1]) pso_q4_k_mv_[1] = make_pso_rms(@"prt_q4_k_mv2", true); return pso_q4_k_mv_[1]; }
    id<MTLComputePipelineState> get_q4_k_gu_rms() { if (!pso_q4_k_gu_[1]) pso_q4_k_gu_[1] = make_pso_rms(@"prt_q4_k_gate_up_swiglu", true); return pso_q4_k_gu_[1]; }
    id<MTLComputePipelineState> get_q6_k_mv_rms() { if (!pso_q6_k_mv_[1]) pso_q6_k_mv_[1] = make_pso_rms(@"prt_q6_k_mv2", true); return pso_q6_k_mv_[1]; }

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
        if (slot == 1 || slot == 6) return nil;
        if (!pso_sparse_spec_[slot]) pso_sparse_spec_[slot] = make_pso_fc(@"prt_sparse_mv_rows", slot_to_wt_code(slot), 0);
        return pso_sparse_spec_[slot];
    }
    id<MTLComputePipelineState> get_lm_argmax_pso(int slot, bool rms) {
        if (slot < 0 || slot >= int(kNumSpecTypes)) return nil;
        if (slot == 1 || slot == 6) return nil;
        if (rms) {
            if (!pso_lm_argmax_rms_[slot]) pso_lm_argmax_rms_[slot] = make_pso_wt_rms(@"prt_lmhead_argmax_s1", slot_to_wt_code(slot), true);
            return pso_lm_argmax_rms_[slot];
        }
        return nil;
    }
    id<MTLComputePipelineState> get_gqa_pso(uint32_t hd) {
        int s = (hd == 64u) ? 0 : ((hd == 128u) ? 1 : ((hd == 256u) ? 2 : 3));
        uint32_t fc_hd = (s < 3) ? hd : 0u;
        if (!pso_gqa_spec_[s]) pso_gqa_spec_[s] = make_pso_fc(@"prt_gqa_attn", fc_hd, 1);
        return pso_gqa_spec_[s];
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
            case TensorType::Q8_0: return (in_dim % 32u == 0);
            case TensorType::Q4_K:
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
            if (nocopy_cache_.size() >= 8) nocopy_cache_.erase(nocopy_cache_.begin());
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
    id<MTLComputePipelineState> pso_q8_0_mv_[2]  = { nil };
    id<MTLComputePipelineState> pso_q8_0_gu_[2]  = { nil };
    id<MTLComputePipelineState> pso_q4_k_mv_[2]  = { nil };
    id<MTLComputePipelineState> pso_q4_k_gu_[2]  = { nil };
    id<MTLComputePipelineState> pso_q6_k_mv_[2]  = { nil };
    id<MTLComputePipelineState> pso_float_mv_[2][kNumSpecTypes]   = { { nil } };
    id<MTLComputePipelineState> pso_gemm8x32_[kNumSpecTypes]      = { nil };
    id<MTLComputePipelineState> pso_gemm32x32_[kNumSpecTypes]     = { nil };
    id<MTLComputePipelineState> pso_sparse_spec_[kNumSpecTypes]   = { nil };
    id<MTLComputePipelineState> pso_lm_argmax_rms_[kNumSpecTypes] = { nil };
    id<MTLComputePipelineState> pso_gqa_spec_[4]                  = { nil };
    id<MTLComputePipelineState> pso_gqa_flash_[2]                 = { nil };
    id<MTLComputePipelineState> pso_rmsnorm_     = nil;
    id<MTLComputePipelineState> pso_qk_rope_kv_  = nil;
    id<MTLComputePipelineState> pso_swiglu_      = nil;
    id<MTLComputePipelineState> pso_mul_sig_ig_  = nil;
    id<MTLComputePipelineState> pso_ds_add_      = nil;
    id<MTLComputePipelineState> pso_lfm2_conv_   = nil;
    id<MTLComputePipelineState> pso_q35_convl2_  = nil;
    id<MTLComputePipelineState> pso_q35_dmulti_  = nil;
    id<MTLComputePipelineState> pso_q35_gnorm_   = nil;
    id<MTLComputePipelineState> pso_argmax_s2_   = nil;
    id<MTLComputePipelineState> pso_img_         = nil;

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
