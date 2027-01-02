#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant uint W_TYPE    [[function_constant(0)]];
constant uint ATTN_HD   [[function_constant(1)]];
constant bool RMS_FUSED [[function_constant(2)]];
constant uint W_TYPE_B  [[function_constant(3)]];

constant char kIQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

inline float4 iq4nl_lut4(uchar4 idx) {
    return float4(float(kIQ4NL[idx.x]), float(kIQ4NL[idx.y]), float(kIQ4NL[idx.z]), float(kIQ4NL[idx.w]));
}

struct MvParams {
    ulong w_off;
    ulong b_off;
    ulong rms_off;
    uint  batch_m;
    uint  out_dim;
    uint  in_dim;
    uint  mode;   // 0: y=scale*dot, 1: y+=scale*dot, 2: y=dot+bias, 3: y+=dot+bias, 4: y=gelu_tanh(dot+bias), 5: y=gelu_erf(dot+bias)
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

inline float erf_approx_msl(float x) {
    const float s = (x < 0.0f) ? -1.0f : 1.0f;
    const float ax = fabs(x);
    const float t = 1.0f / (1.0f + 0.3275911f * ax);
    const float poly = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    return s * (1.0f - poly * exp(-ax * ax));
}

inline void store_mv_out(device float* y, device const uchar* w_raw, constant MvParams& p, uint m, uint row, float val) {
    const ulong idx = ulong(m) * ulong(p.out_dim) + ulong(row);
    if (p.mode == 1u) {
        y[idx] = fma(val, p.scale, y[idx]);
    } else if (p.mode == 2u) {
        const float b = (p.b_off != ~0ul) ? reinterpret_cast<device const float*>(w_raw + p.b_off)[row] : 0.0f;
        y[idx] = val + b;
    } else if (p.mode == 3u) {
        const float b = (p.b_off != ~0ul) ? reinterpret_cast<device const float*>(w_raw + p.b_off)[row] : 0.0f;
        y[idx] += val + b;
    } else if (p.mode == 4u) {
        const float v = val + ((p.b_off != ~0ul) ? reinterpret_cast<device const float*>(w_raw + p.b_off)[row] : 0.0f);
        const float t = tanh(clamp(0.7978845608f * (v + 0.044715f * v * v * v), -15.0f, 15.0f));
        y[idx] = 0.5f * v * (1.0f + t);
    } else if (p.mode == 5u) {
        const float v = val + ((p.b_off != ~0ul) ? reinterpret_cast<device const float*>(w_raw + p.b_off)[row] : 0.0f);
        y[idx] = 0.5f * v * (1.0f + erf_approx_msl(v * 0.7071067811865475f));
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
    else if (wt == 7u)  return ulong(in_dim >> 5) * 24ul;
    else if (wt == 8u)  return ulong(in_dim >> 5) * 34ul;
    else if (wt == 10u) return ulong(in_dim >> 8) * 84ul;
    else if (wt == 11u) return ulong(in_dim >> 8) * 110ul;
    else if (wt == 12u) return ulong(in_dim >> 8) * 144ul;
    else if (wt == 13u) return ulong(in_dim >> 8) * 176ul;
    else if (wt == 14u) return ulong(in_dim >> 8) * 210ul;
    else if (wt == 20u) return ulong(in_dim >> 5) * 18ul;
    else if (wt == 23u) return ulong(in_dim >> 8) * 136ul;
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

kernel void prt_iq4_nl_mv2(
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
        const ulong boff = ulong(b) * 18ul;
        device const uchar* rp0 = base0 + boff;
        const float  d0 = float(*reinterpret_cast<device const half*>(rp0));
        const uchar4 q0 = *reinterpret_cast<device const packed_uchar4*>(rp0 + qs);
        acc0 = fma(d0, dot(iq4nl_lut4(q0 & 0x0Fu), xl) + dot(iq4nl_lut4(q0 >> 4), xh), acc0);

        device const uchar* rp1 = base1 + boff;
        const float  d1 = float(*reinterpret_cast<device const half*>(rp1));
        const uchar4 q1 = *reinterpret_cast<device const packed_uchar4*>(rp1 + qs);
        acc1 = fma(d1, dot(iq4nl_lut4(q1 & 0x0Fu), xl) + dot(iq4nl_lut4(q1 >> 4), xh), acc1);
    }
    const float inv = RMS_FUSED ? rsqrt(simd_sum(ss) / float(p.in_dim) + p.rms_eps) : 1.0f;
    const float t0 = simd_sum(acc0) * inv;
    const float t1 = simd_sum(acc1) * inv;
    if (tiisg == 0) {
        store_mv_out(y, w_raw, p, m, row0, t0);
        if (has1) store_mv_out(y, w_raw, p, m, row0 + 1u, t1);
    }
}

kernel void prt_iq4_xs_mv2(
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
    const ulong rstride = ulong(nb) * 136ul;
    const bool has1 = (row0 + 1u) < p.out_dim;
    device const uchar* base0 = w_raw + p.w_off + ulong(row0) * rstride;
    device const uchar* base1 = has1 ? (base0 + rstride) : base0;
    device const float* xm = x + ulong(m) * ulong(p.in_dim);
    device const float* rw = RMS_FUSED ? reinterpret_cast<device const float*>(w_raw + p.rms_off) : nullptr;

    const uint ib = tiisg >> 2;  // 0..7 sub-blocks of 32
    const uint sl = tiisg & 3u;  // 0..3 (4 packed bytes = 8 elems per lane)
    const uint xs = sl * 4u;
    const ulong q_off = 8ul + ulong(ib * 16u + xs);

    float acc0 = 0.0f, acc1 = 0.0f, ss = 0.0f;
    for (uint b = 0; b < nb; ++b) {
        const uint off_l = (b << 8) + (ib << 5) + xs;
        float4 xl = *reinterpret_cast<device const packed_float4*>(xm + off_l);
        float4 xh = *reinterpret_cast<device const packed_float4*>(xm + off_l + 16u);
        if (RMS_FUSED) {
            ss += dot(xl, xl) + dot(xh, xh);
            xl *= *reinterpret_cast<device const packed_float4*>(rw + off_l);
            xh *= *reinterpret_cast<device const packed_float4*>(rw + off_l + 16u);
        }
        const ulong boff = ulong(b) * 136ul;
        device const uchar* blk0 = base0 + boff;
        const float  d0  = float(*reinterpret_cast<device const half*>(blk0));
        const ushort sh0 = *reinterpret_cast<device const ushort*>(blk0 + 2ul);
        const int    ls0 = int((blk0[4u + (ib >> 1)] >> (4u * (ib & 1u))) & 0x0Fu) | int(((sh0 >> (2u * ib)) & 3u) << 4);
        const uchar4 q0  = *reinterpret_cast<device const packed_uchar4*>(blk0 + q_off);
        acc0 = fma(d0 * float(ls0 - 32), dot(iq4nl_lut4(q0 & 0x0Fu), xl) + dot(iq4nl_lut4(q0 >> 4), xh), acc0);

        device const uchar* blk1 = base1 + boff;
        const float  d1  = float(*reinterpret_cast<device const half*>(blk1));
        const ushort sh1 = *reinterpret_cast<device const ushort*>(blk1 + 2ul);
        const int    ls1 = int((blk1[4u + (ib >> 1)] >> (4u * (ib & 1u))) & 0x0Fu) | int(((sh1 >> (2u * ib)) & 3u) << 4);
        const uchar4 q1  = *reinterpret_cast<device const packed_uchar4*>(blk1 + q_off);
        acc1 = fma(d1 * float(ls1 - 32), dot(iq4nl_lut4(q1 & 0x0Fu), xl) + dot(iq4nl_lut4(q1 >> 4), xh), acc1);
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

kernel void prt_q5_1_mv2(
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
    const ulong rstride = ulong(nb) * 24ul;
    const bool has1 = (row0 + 1u) < p.out_dim;
    device const uchar* base0 = w_raw + p.w_off + ulong(row0) * rstride;
    device const uchar* base1 = has1 ? (base0 + rstride) : base0;
    device const float* xm = x + ulong(m) * ulong(p.in_dim);
    device const float* rw = RMS_FUSED ? reinterpret_cast<device const float*>(w_raw + p.rms_off) : nullptr;

    const uint bl = tiisg >> 2;
    const uint sl = tiisg & 3u;
    const uint xs = sl * 4u;
    const ulong qs = 8ul + ulong(sl) * 4ul;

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
        const float sx = (xl.x + xl.y) + (xl.z + xl.w) + (xh.x + xh.y) + (xh.z + xh.w);
        const ulong boff = ulong(b) * 24ul;

        device const uchar* rp0 = base0 + boff;
        const float  d0 = float(*reinterpret_cast<device const half*>(rp0));
        const float  m0 = float(*reinterpret_cast<device const half*>(rp0 + 2ul));
        const uchar4 b0 = *reinterpret_cast<device const packed_uchar4*>(rp0 + 4ul);
        const uint   h0 = uint(b0.x) | (uint(b0.y) << 8) | (uint(b0.z) << 16) | (uint(b0.w) << 24);
        const uchar4 q0 = *reinterpret_cast<device const packed_uchar4*>(rp0 + qs);
        const uint   hl0 = (h0 >> xs) & 0xFu, hh0 = (h0 >> (xs + 16u)) & 0xFu;
        const float4 wl0 = float4(q0 & 0x0Fu) + float4((hl0 & 1u) ? 16.0f : 0.0f, (hl0 & 2u) ? 16.0f : 0.0f, (hl0 & 4u) ? 16.0f : 0.0f, (hl0 & 8u) ? 16.0f : 0.0f);
        const float4 wh0 = float4(q0 >> 4)    + float4((hh0 & 1u) ? 16.0f : 0.0f, (hh0 & 2u) ? 16.0f : 0.0f, (hh0 & 4u) ? 16.0f : 0.0f, (hh0 & 8u) ? 16.0f : 0.0f);
        acc0 = fma(d0, dot(wl0, xl) + dot(wh0, xh), fma(m0, sx, acc0));

        device const uchar* rp1 = base1 + boff;
        const float  d1 = float(*reinterpret_cast<device const half*>(rp1));
        const float  m1 = float(*reinterpret_cast<device const half*>(rp1 + 2ul));
        const uchar4 b1 = *reinterpret_cast<device const packed_uchar4*>(rp1 + 4ul);
        const uint   h1 = uint(b1.x) | (uint(b1.y) << 8) | (uint(b1.z) << 16) | (uint(b1.w) << 24);
        const uchar4 q1 = *reinterpret_cast<device const packed_uchar4*>(rp1 + qs);
        const uint   hl1 = (h1 >> xs) & 0xFu, hh1 = (h1 >> (xs + 16u)) & 0xFu;
        const float4 wl1 = float4(q1 & 0x0Fu) + float4((hl1 & 1u) ? 16.0f : 0.0f, (hl1 & 2u) ? 16.0f : 0.0f, (hl1 & 4u) ? 16.0f : 0.0f, (hl1 & 8u) ? 16.0f : 0.0f);
        const float4 wh1 = float4(q1 >> 4)    + float4((hh1 & 1u) ? 16.0f : 0.0f, (hh1 & 2u) ? 16.0f : 0.0f, (hh1 & 4u) ? 16.0f : 0.0f, (hh1 & 8u) ? 16.0f : 0.0f);
        acc1 = fma(d1, dot(wl1, xl) + dot(wh1, xh), fma(m1, sx, acc1));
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
    } else if (wt == 7u) {
        const uint nb = in_dim >> 5, bl = tiisg >> 2, sl = tiisg & 3u, xs = sl * 4u;
        const ulong qs = 8ul + ulong(sl) * 4ul;
        for (uint b = bl; b < nb; b += 8u) {
            device const float* xb = x + (b << 5) + xs;
            const float4 xl = *reinterpret_cast<device const packed_float4*>(xb);
            const float4 xh = *reinterpret_cast<device const packed_float4*>(xb + 16);
            const float sx = (xl.x + xl.y) + (xl.z + xl.w) + (xh.x + xh.y) + (xh.z + xh.w);
            device const uchar* blk = rp + ulong(b) * 24ul;
            const float d = float(*reinterpret_cast<device const half*>(blk));
            const float m = float(*reinterpret_cast<device const half*>(blk + 2ul));
            const uchar4 hb = *reinterpret_cast<device const packed_uchar4*>(blk + 4ul);
            const uint qh = uint(hb.x) | (uint(hb.y) << 8) | (uint(hb.z) << 16) | (uint(hb.w) << 24);
            const uchar4 q = *reinterpret_cast<device const packed_uchar4*>(blk + qs);
            const uint hl = (qh >> xs) & 0xFu, hh = (qh >> (xs + 16u)) & 0xFu;
            const float4 wl = float4(q & 0x0Fu) + float4((hl & 1u) ? 16.0f : 0.0f, (hl & 2u) ? 16.0f : 0.0f, (hl & 4u) ? 16.0f : 0.0f, (hl & 8u) ? 16.0f : 0.0f);
            const float4 wh = float4(q >> 4)    + float4((hh & 1u) ? 16.0f : 0.0f, (hh & 2u) ? 16.0f : 0.0f, (hh & 4u) ? 16.0f : 0.0f, (hh & 8u) ? 16.0f : 0.0f);
            acc = fma(d, dot(wl, xl) + dot(wh, xh), fma(m, sx, acc));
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
    } else if (wt == 20u) {
        const uint nb = in_dim >> 5, bl = tiisg >> 2, sl = tiisg & 3u, xs = sl * 4u;
        const ulong qs = 2ul + ulong(sl) * 4ul;
        for (uint b = bl; b < nb; b += 8u) {
            device const float* xb = x + (b << 5) + xs;
            const float4 xl = *reinterpret_cast<device const packed_float4*>(xb);
            const float4 xh = *reinterpret_cast<device const packed_float4*>(xb + 16);
            device const uchar* blk = rp + ulong(b) * 18ul;
            const float d = float(*reinterpret_cast<device const half*>(blk));
            const uchar4 q = *reinterpret_cast<device const packed_uchar4*>(blk + qs);
            acc = fma(d, dot(iq4nl_lut4(q & 0x0Fu), xl) + dot(iq4nl_lut4(q >> 4), xh), acc);
        }
    } else if (wt == 23u) {
        const uint nb = in_dim >> 8, ib = tiisg >> 2, sl = tiisg & 3u, xs = sl * 4u;
        const ulong q_off = 8ul + ulong(ib * 16u + xs);
        for (uint b = 0; b < nb; ++b) {
            device const float* xb = x + (b << 8) + (ib << 5) + xs;
            const float4 xl = *reinterpret_cast<device const packed_float4*>(xb);
            const float4 xh = *reinterpret_cast<device const packed_float4*>(xb + 16);
            device const uchar* blk = rp + ulong(b) * 136ul;
            const float  d  = float(*reinterpret_cast<device const half*>(blk));
            const ushort sh = *reinterpret_cast<device const ushort*>(blk + 2ul);
            const int    ls = int((blk[4u + (ib >> 1)] >> (4u * (ib & 1u))) & 0x0Fu) | int(((sh >> (2u * ib)) & 3u) << 4);
            const uchar4 q  = *reinterpret_cast<device const packed_uchar4*>(blk + q_off);
            acc = fma(d * float(ls - 32), dot(iq4nl_lut4(q & 0x0Fu), xl) + dot(iq4nl_lut4(q >> 4), xh), acc);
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

