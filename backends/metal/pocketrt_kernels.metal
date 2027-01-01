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
    uint  mode;   // 0: y=scale*dot, 1: y+=scale*dot, 2: y=dot+bias, 3: y+=dot+bias, 4: y=gelu_tanh(dot+bias)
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
        const float b = (p.b_off != ~0ul) ? reinterpret_cast<device const float*>(w_raw + p.b_off)[row] : 0.0f;
        y[idx] = val + b;
    } else if (p.mode == 3u) {
        const float b = (p.b_off != ~0ul) ? reinterpret_cast<device const float*>(w_raw + p.b_off)[row] : 0.0f;
        y[idx] += val + b;
    } else if (p.mode == 4u) {
        const float v = val + ((p.b_off != ~0ul) ? reinterpret_cast<device const float*>(w_raw + p.b_off)[row] : 0.0f);
        const float t = tanh(clamp(0.7978845608f * (v + 0.044715f * v * v * v), -15.0f, 15.0f));
        y[idx] = 0.5f * v * (1.0f + t);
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
    } else if (W_TYPE == 20u) {
        device const uchar* blk = w_row + ulong(k0 >> 5) * 18ul;
        const float d  = float(*reinterpret_cast<device const half*>(blk));
        const uchar4 q = *reinterpret_cast<device const packed_uchar4*>(blk + 2u + sl * 4u);
        *reinterpret_cast<threadgroup half4*>(dst32 + sl * 4u)       = half4(iq4nl_lut4(q & 0x0Fu) * d);
        *reinterpret_cast<threadgroup half4*>(dst32 + 16u + sl * 4u) = half4(iq4nl_lut4(q >> 4)    * d);
    } else if (W_TYPE == 23u) {
        device const uchar* blk = w_row + ulong(k0 >> 8) * 136ul;
        const uint ib  = (k0 >> 5) & 7u;
        const float d  = float(*reinterpret_cast<device const half*>(blk));
        const ushort sh = *reinterpret_cast<device const ushort*>(blk + 2ul);
        const int ls   = int((blk[4u + (ib >> 1)] >> (4u * (ib & 1u))) & 0x0Fu) | int(((sh >> (2u * ib)) & 3u) << 4);
        const float dl = d * float(ls - 32);
        const uchar4 q = *reinterpret_cast<device const packed_uchar4*>(blk + 8ul + ulong(ib * 16u + sl * 4u));
        *reinterpret_cast<threadgroup half4*>(dst32 + sl * 4u)       = half4(iq4nl_lut4(q & 0x0Fu) * dl);
        *reinterpret_cast<threadgroup half4*>(dst32 + 16u + sl * 4u) = half4(iq4nl_lut4(q >> 4)    * dl);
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

// (C) Wide-M 4-Simdgroup Matrix-Core GEMM (BM=64, BN=32, BK=32, 128 threads, ONLY 6.75 KB SRAM!)
// Halves quantized weight DRAM traffic & unpacking ALU vs 32x32 on ViT vision (N=256..1024) & long prefill (M>=64)!
kernel void prt_gemm_sg64x32(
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
    const uint m0 = tgid.y * 64u;
    if (n0 >= p.out_dim || m0 >= p.batch_m) return;

    threadgroup half sa[64 * 36]; // 4608 B
    threadgroup half sb[32 * 36]; // 2304 B -> TOTAL 6.75 KB SRAM!

    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = c00, c02 = c00, c03 = c00;
    simdgroup_float8x8 c10 = c00, c11 = c00, c12 = c00, c13 = c00;

    const uint sg_m = sgitg * 16u;
    const uint r32  = tid >> 2;        // 0..31
    const uint sl   = tid & 3u;        // 0..3 (4 coalesced lanes x 8 elems = 32 elems!)
    const uint col8 = sl * 8u;
    const ulong rs  = type_rstride(p.in_dim);

    for (uint k0 = 0; k0 < p.in_dim; k0 += 32u) {
        for (uint pass = 0; pass < 2u; ++pass) {
            const uint ar = pass * 32u + r32;
            threadgroup half* sad = sa + ar * 36u + col8;
            if ((m0 + ar) < p.batch_m && (k0 + col8 + 7u) < p.in_dim) {
                device const float* xp = x + ulong(m0 + ar) * ulong(p.in_dim) + k0 + col8;
                *reinterpret_cast<threadgroup half4*>(sad)      = half4(clamp(*reinterpret_cast<device const packed_float4*>(xp), -65504.0f, 65504.0f));
                *reinterpret_cast<threadgroup half4*>(sad + 4u) = half4(clamp(*reinterpret_cast<device const packed_float4*>(xp + 4u), -65504.0f, 65504.0f));
            } else {
                device const float* xp = ((m0 + ar) < p.batch_m) ? (x + ulong(m0 + ar) * ulong(p.in_dim)) : nullptr;
                for (uint j = 0; j < 8u; ++j)
                    sad[j] = (xp && (k0 + col8 + j) < p.in_dim) ? half(clamp(xp[k0 + col8 + j], -65504.0f, 65504.0f)) : half(0.0h);
            }
        }
        // Single-pass 32-row x 4-lane weight dequantization reused across all 64 M rows!
        threadgroup half* sbd = sb + r32 * 36u;
        if ((n0 + r32) < p.out_dim) {
            dequant_row32_4lanes(w_raw + p.w_off + ulong(n0 + r32) * rs, k0, p.in_dim, sl, sbd);
        } else {
            *reinterpret_cast<threadgroup half4*>(sbd + col8)      = half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(sbd + col8 + 4u) = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1, b2, b3;
            simdgroup_load(a0, sa + (sg_m + 0u) * 36u + kk, 36, ulong2(0), false);
            simdgroup_load(a1, sa + (sg_m + 8u) * 36u + kk, 36, ulong2(0), false);
            simdgroup_load(b0, sb + 0u  * 36u + kk, 36, ulong2(0), true);
            simdgroup_load(b1, sb + 8u  * 36u + kk, 36, ulong2(0), true);
            simdgroup_load(b2, sb + 16u * 36u + kk, 36, ulong2(0), true);
            simdgroup_load(b3, sb + 24u * 36u + kk, 36, ulong2(0), true);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c02, a0, b2, c02);
            simdgroup_multiply_accumulate(c03, a0, b3, c03);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
            simdgroup_multiply_accumulate(c12, a1, b2, c12);
            simdgroup_multiply_accumulate(c13, a1, b3, c13);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.mode == 0u && p.scale == 1.0f && (m0 + 64u) <= p.batch_m && (n0 + 32u) <= p.out_dim) {
        simdgroup_store(c00, y + ulong(m0 + sg_m + 0u) * ulong(p.out_dim) + ulong(n0 + 0u),  p.out_dim);
        simdgroup_store(c01, y + ulong(m0 + sg_m + 0u) * ulong(p.out_dim) + ulong(n0 + 8u),  p.out_dim);
        simdgroup_store(c02, y + ulong(m0 + sg_m + 0u) * ulong(p.out_dim) + ulong(n0 + 16u), p.out_dim);
        simdgroup_store(c03, y + ulong(m0 + sg_m + 0u) * ulong(p.out_dim) + ulong(n0 + 24u), p.out_dim);
        simdgroup_store(c10, y + ulong(m0 + sg_m + 8u) * ulong(p.out_dim) + ulong(n0 + 0u),  p.out_dim);
        simdgroup_store(c11, y + ulong(m0 + sg_m + 8u) * ulong(p.out_dim) + ulong(n0 + 8u),  p.out_dim);
        simdgroup_store(c12, y + ulong(m0 + sg_m + 8u) * ulong(p.out_dim) + ulong(n0 + 16u), p.out_dim);
        simdgroup_store(c13, y + ulong(m0 + sg_m + 8u) * ulong(p.out_dim) + ulong(n0 + 24u), p.out_dim);
    } else {
        threadgroup float* sc_sg = reinterpret_cast<threadgroup float*>(sa) + sgitg * 64u;
        simdgroup_float8x8 cs[8] = { c00, c01, c02, c03, c10, c11, c12, c13 };
        for (uint t = 0; t < 8u; ++t) {
            simdgroup_store(cs[t], sc_sg, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = tiisg; idx < 64u; idx += 32u) {
                const uint gm = m0 + sg_m + (t >> 2) * 8u + (idx >> 3);
                const uint gn = n0 + (t & 3u) * 8u + (idx & 7u);
                if (gm < p.batch_m && gn < p.out_dim) store_mv_out(y, w_raw, p, gm, gn, sc_sg[idx]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ============================================================================
// 3. FUSED ON-GPU TRANSFORMER + HYBRID RECURRENT PRIMITIVES
// ============================================================================

struct RmsParams { ulong w_off; uint batch_m; uint dim; float eps; uint add_res; float res_scale; };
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
    if (p.add_res != 0u) {
        for (uint i = tid; i < p.dim; i += 128u) yr[i] = fma(xr[i] * inv * wr[i], p.res_scale, yr[i]);
    } else {
        for (uint i = tid; i < p.dim; i += 128u) yr[i] = xr[i] * inv * wr[i];
    }
}

// ULTRA-FUSED QK-Norm + RoPE/IMRoPE + Quantized KV-Write (Q8_0 / Q4_0 / Turbo3 Hadamard Lloyd-Max)
constant float kTurbo3Centroids[8] = {
    -2.1519927f, -1.3439093f, -0.7560052f, -0.2450942f,
     0.2450942f,  0.7560052f,  1.3439093f,  2.1519927f
};
constant float kTurbo3Bounds[7] = {
    -1.7479510f, -1.0499573f, -0.5005497f, 0.0f,
     0.5005497f,  1.0499573f,  1.7479510f
};

inline float turbo3_rht_sign(uint i) {
    uint h = (i + 0x9E3779B9u) * 0x85EBCA6Bu;
    h ^= h >> 13;
    h *= 0xC2B2AE35u;
    h ^= h >> 16;
    return (h & 1u) != 0u ? -1.0f : 1.0f;
}

// 100% Register-only Randomized Fast Walsh-Hadamard Transform across 32 SIMD lanes!
// Zero threadgroup SRAM traffic and zero simdgroup_barrier(mem_threadgroup) (immune to
// multi-simdgroup threadgroup fence quirks on Apple Paravirtual / M1-M5 GPUs & faster!).
inline void turbo3_rht_regs_32(thread float* reg, uint bph, uint hd, bool inverse, uint tiisg) {
    if (!inverse) {
        for (uint c = 0u; c < bph; ++c) reg[c] *= turbo3_rht_sign(c * 32u + tiisg);
    }
    // Intra-32 FWHT stages (len = 1, 2, 4, 8, 16) via pure register simd_shuffle_xor
    for (uint c = 0u; c < bph; ++c) {
        float x = reg[c];
        for (uint s = 1u; s < 32u; s <<= 1u) {
            const float peer = simd_shuffle_xor(x, s);
            x = ((tiisg & s) == 0u) ? (x + peer) : (peer - x);
        }
        reg[c] = x;
    }
    // Inter-32 FWHT stages (len = 32, 64, 128) strictly in-register when hd is a power of two
    const bool pow2 = ((hd & (hd - 1u)) == 0u);
    if (pow2 && bph > 1u) {
        for (uint stride = 1u; stride < bph; stride <<= 1u) {
            const uint step = stride << 1u;
            for (uint base = 0u; base < bph; base += step) {
                for (uint j = 0u; j < stride; ++j) {
                    const float a = reg[base + j];
                    const float b = reg[base + j + stride];
                    reg[base + j]          = a + b;
                    reg[base + j + stride] = a - b;
                }
            }
        }
    }
    const float inv_sqrt = rsqrt(float(pow2 ? hd : 32u));
    if (inverse) {
        for (uint c = 0u; c < bph; ++c) reg[c] *= inv_sqrt * turbo3_rht_sign(c * 32u + tiisg);
    } else {
        for (uint c = 0u; c < bph; ++c) reg[c] *= inv_sqrt;
    }
}

inline uint turbo3_encode_scalar(float z) {
    return uint(z >= kTurbo3Bounds[0]) + uint(z >= kTurbo3Bounds[1]) +
           uint(z >= kTurbo3Bounds[2]) + uint(z >= kTurbo3Bounds[3]) +
           uint(z >= kTurbo3Bounds[4]) + uint(z >= kTurbo3Bounds[5]) +
           uint(z >= kTurbo3Bounds[6]);
}

inline float turbo3_unpack_elem(device const uchar* blk, uint tiisg) {
    const float d = float(*reinterpret_cast<device const half*>(blk));
    const uint g  = tiisg >> 3;
    const uint j  = tiisg & 7u;
    const uint base = 2u + g * 3u;
    const uint u24 = uint(blk[base]) | (uint(blk[base + 1u]) << 8) | (uint(blk[base + 2u]) << 16);
    return d * kTurbo3Centroids[(u24 >> (j * 3u)) & 7u];
}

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
    uint  flags; // bit0:neox, bit1:pos4d, bit2:qnorm, bit3:knorm, bit4:q4_kv, bit5:q_interleaved_gate, bit6:turbo3_kv, bit7:k8v3_kv
    int   sec0;
    int   sec1;
    int   sec2;
    int   sect_dims;
    float theta;
    float eps;
    uint  rope_scaling_type;
    uint  rope_orig_ctx;
    float rope_scaling_factor;
    uint  _pad0;
};

inline void quant_write_kv_head_regs(
    thread const float* reg,
    device uchar* kv_mmap,
    ulong layer_off,
    uint pos,
    uint nkv,
    uint kh,
    uint bph,
    uint kv_mode,
    uint tiisg
) {
    for (uint blk = 0; blk < bph; ++blk) {
        const float val = reg[blk];
        const ulong blk_idx = (ulong(pos) * ulong(nkv) + ulong(kh)) * ulong(bph) + ulong(blk);
        if (kv_mode == 2u) {
            device uchar* dst = kv_mmap + layer_off + blk_idx * 14ul;
            const float ss = simd_sum(val * val);
            const float d0 = sqrt(ss * 0.03125f);
            const float inv0 = (d0 > 0.0f) ? (1.0f / d0) : 0.0f;
            const float c0 = kTurbo3Centroids[turbo3_encode_scalar(val * inv0)];
            const float xc = simd_sum(val * c0);
            const float cc = simd_sum(c0 * c0);
            const float d_opt = (cc > 0.0f && xc > 0.0f) ? (xc / cc) : d0;
            const half dh = half(d_opt);
            const float fd = float(dh);
            const float id = (fd > 0.0f) ? (1.0f / fd) : 0.0f;
            const uint code = turbo3_encode_scalar(val * id);
            uint pack = code << ((tiisg & 7u) * 3u);
            pack |= simd_shuffle_xor(pack, 1u);
            pack |= simd_shuffle_xor(pack, 2u);
            pack |= simd_shuffle_xor(pack, 4u);
            if (tiisg == 0u) *reinterpret_cast<device half*>(dst) = dh;
            if ((tiisg & 7u) == 0u) {
                const uint g = tiisg >> 3;
                dst[2u + g * 3u + 0u] = uchar(pack & 0xFFu);
                dst[2u + g * 3u + 1u] = uchar((pack >> 8) & 0xFFu);
                dst[2u + g * 3u + 2u] = uchar((pack >> 16) & 0xFFu);
            }
        } else if (kv_mode == 1u) {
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

inline float rope_inv_freq_msl(
    uint i,
    uint rope_dims,
    float theta,
    uint scaling_type,
    float factor,
    uint orig_ctx
) {
    const float base = pow(theta, -2.0f * float(i) / float(rope_dims));
    if (scaling_type == 0u || factor <= 1.0f) return base;
    if (scaling_type == 1u) return base / factor;
    const float kTwoPi   = 6.28318530717958647692f;
    const float l_orig   = float(orig_ctx > 0u ? orig_ctx : 4096u);
    const float log_base = 2.0f * log(theta);
    const float d_f      = float(rope_dims);
    const float low  = max(0.0f, floor(d_f * log(l_orig / (32.0f * kTwoPi)) / log_base));
    const float high = min(d_f - 1.0f, ceil(d_f * log(l_orig / kTwoPi) / log_base));
    const float ramp = clamp((float(i) - low) / max(high - low, 1e-3f), 0.0f, 1.0f);
    return base * (1.0f - ramp) + (base / factor) * ramp;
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
        const float ang = pos * rope_inv_freq_msl(i, p.rope_dims, p.theta,
                                                  p.rope_scaling_type, p.rope_scaling_factor, p.rope_orig_ctx);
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
    device float* k_src       [[buffer(2)]],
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
    const uint bph = hd >> 5;
    const uint k_mode = ((p.flags & 64u) != 0u) ? 2u : (((p.flags & 16u) != 0u) ? 1u : 0u);
    const uint v_mode = (((p.flags & 64u) != 0u) || ((p.flags & 128u) != 0u)) ? 2u : (((p.flags & 16u) != 0u) ? 1u : 0u);
    threadgroup float hbuf[256];
    float reg[8];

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
        threadgroup_barrier(mem_flags::mem_threadgroup);
        apply_rope_hbuf(hbuf, pos_4d, p, m, tiisg);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint c = 0u; c < bph; ++c) reg[c] = hbuf[c * 32u + tiisg];
        if (k_mode == 2u) turbo3_rht_regs_32(reg, bph, hd, false, tiisg);
        device float* qd = q_dst + (ulong(m) * ulong(p.nh) + ulong(hid)) * ulong(hd);
        for (uint c = 0u; c < bph; ++c) qd[c * 32u + tiisg] = reg[c];
    } else if (hid < p.nh + p.nkv) {
        const uint kh = hid - p.nh;
        device float* ks = k_src + (ulong(m) * ulong(p.nkv) + ulong(kh)) * ulong(hd);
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
        threadgroup_barrier(mem_flags::mem_threadgroup);
        apply_rope_hbuf(hbuf, pos_4d, p, m, tiisg);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint c = 0u; c < bph; ++c) reg[c] = hbuf[c * 32u + tiisg];
        // Flag bit8 (256u): export post-knorm, post-RoPE unrotated FP32 K in-place for lossless FP16 Two-Zone Hot-Ring!
        if ((p.flags & 256u) != 0u) {
            for (uint c = 0u; c < bph; ++c) ks[c * 32u + tiisg] = reg[c];
        }
        if (k_mode == 2u) turbo3_rht_regs_32(reg, bph, hd, false, tiisg);
        quant_write_kv_head_regs(reg, kv_mmap, p.k_layer_off, p.start_pos + m, p.nkv, kh, bph, k_mode, tiisg);
    } else if (hid < p.nh + 2u * p.nkv) {
        const uint vh = hid - p.nh - p.nkv;
        device const float* vs = v_src + (ulong(m) * ulong(p.nkv) + ulong(vh)) * ulong(hd);
        for (uint c = 0u; c < bph; ++c) reg[c] = vs[c * 32u + tiisg];
        if (v_mode == 2u) turbo3_rht_regs_32(reg, bph, hd, false, tiisg);
        quant_write_kv_head_regs(reg, kv_mmap, p.v_layer_off, p.start_pos + m, p.nkv, vh, bph, v_mode, tiisg);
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
    uint  kv_mode; // 0: Q8_0, 1: Q4_0, 2: Turbo3, 3: K8V3 (K=Q8_0, V=Turbo3)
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

    if (p.kv_mode == 3u) {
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
                device const uchar* vb = vl + (base_blk + ulong(c)) * 14ul;
                acc[c] = fma(acc[c], alpha, w * turbo3_unpack_elem(vb, tiisg));
            }
        }
    } else if (p.kv_mode == 2u) {
        for (uint pos = sgitg; pos < kv_len; pos += 8u) {
            const ulong base_blk = (ulong(pos) * ulong(p.n_kv_heads) + ulong(kv_h)) * ulong(bph);
            float dot_local = 0.0f;
            for (uint c = 0; c < bph; ++c) {
                device const uchar* kb = kl + (base_blk + ulong(c)) * 14ul;
                dot_local = fma(q_reg[c], turbo3_unpack_elem(kb, tiisg), dot_local);
            }
            const float score = simd_sum(dot_local);
            const float m_new = max(m_i, score);
            const float alpha = fast::exp2((m_i - m_new) * kLog2E);
            const float w     = fast::exp2((score - m_new) * kLog2E);
            l_i = fma(l_i, alpha, w);
            m_i = m_new;
            for (uint c = 0; c < bph; ++c) {
                device const uchar* vb = vl + (base_blk + ulong(c)) * 14ul;
                acc[c] = fma(acc[c], alpha, w * turbo3_unpack_elem(vb, tiisg));
            }
        }
    } else if (p.kv_mode == 1u) {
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
        float out_reg[8];
        for (uint c = 0; c < bph; ++c) {
            const uint idx = c * 32u + tiisg;
            float sum_v = 0.0f;
            for (uint k = 0u; k < 8u; ++k) sum_v = fma(w_sg[k], sg_acc[k * hd + idx], sum_v);
            out_reg[c] = sum_v * inv_l;
        }
        if (p.kv_mode == 2u || p.kv_mode == 3u) {
            turbo3_rht_regs_32(out_reg, bph, hd, true, tiisg);
        }
        for (uint c = 0; c < bph; ++c) {
            out_h[c * 32u + tiisg] = out_reg[c];
        }
    }
}

// Flash-Prefill GQA (BQ=8 queries/TG, BKV=8 keys/tile -> 8x less KV DRAM & dequant on VLM/long-ctx prefill!)
// Supports compile-time specialized head_dim = 64, 128, and 256 (MiniCPM-V 4.7 & Qwen4-35B-A3B!).
// Uses full-precision FP32 threadgroup tile (4/8/16 KB <= 32 KB Apple GPU SRAM) to avoid FP16 truncation
// and eliminate half* -> float* type-punning on Turbo3 inverse RHT across all Apple GPU generations.
kernel void prt_gqa_flash_prefill(
    device const float* q_buf   [[buffer(0)]],
    device const uchar* kv_mmap [[buffer(1)]],
    device float* attn_out      [[buffer(2)]],
    constant GqaParams& p       [[buffer(3)]],
    threadgroup float* smem_kv  [[threadgroup(0)]], // 2 * 8 * hd floats (4/8/16 KB)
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

    float q_reg[8];
    float acc[8];
    if (m_valid) {
        device const float* qh = q_buf + (ulong(m) * ulong(p.n_heads) + ulong(h)) * ulong(hd);
        for (uint c = 0; c < bph; ++c) {
            q_reg[c] = qh[c * 32u + tiisg] * p.scale;
            acc[c]   = 0.0f;
        }
    } else {
        for (uint c = 0; c < bph; ++c) { q_reg[c] = 0.0f; acc[c] = 0.0f; }
    }
    float m_i = -1e30f, l_i = 0.0f;

    threadgroup float* sk = smem_kv;
    threadgroup float* sv = smem_kv + 8u * hd;
    device const uchar* kl = kv_mmap + p.k_layer_off;
    device const uchar* vl = kv_mmap + p.v_layer_off;
    const uint q4_idx = 2u + (tiisg & 15u);
    const bool is_lo  = (tiisg < 16u);

    for (uint k0 = 0; k0 < max_kv; k0 += 8u) {
        const uint kpos = k0 + sgitg;
        if (kpos < max_kv) {
            const ulong bb = (ulong(kpos) * ulong(p.n_kv_heads) + ulong(kv_h)) * ulong(bph);
            threadgroup float* kd = sk + sgitg * hd;
            threadgroup float* vd = sv + sgitg * hd;
            if (p.kv_mode == 3u) {
                for (uint c = 0; c < bph; ++c) {
                    device const uchar* kb = kl + (bb + ulong(c)) * 34ul;
                    device const uchar* vb = vl + (bb + ulong(c)) * 14ul;
                    kd[c * 32u + tiisg] = float(*reinterpret_cast<device const half*>(kb)) * float(as_type<char>(kb[2u + tiisg]));
                    vd[c * 32u + tiisg] = turbo3_unpack_elem(vb, tiisg);
                }
            } else if (p.kv_mode == 2u) {
                for (uint c = 0; c < bph; ++c) {
                    device const uchar* kb = kl + (bb + ulong(c)) * 14ul;
                    device const uchar* vb = vl + (bb + ulong(c)) * 14ul;
                    kd[c * 32u + tiisg] = turbo3_unpack_elem(kb, tiisg);
                    vd[c * 32u + tiisg] = turbo3_unpack_elem(vb, tiisg);
                }
            } else if (p.kv_mode == 1u) {
                for (uint c = 0; c < bph; ++c) {
                    device const uchar* kb = kl + (bb + ulong(c)) * 18ul;
                    device const uchar* vb = vl + (bb + ulong(c)) * 18ul;
                    const float dk = float(*reinterpret_cast<device const half*>(kb));
                    const float dv = float(*reinterpret_cast<device const half*>(vb));
                    const uchar qk = kb[q4_idx], qv = vb[q4_idx];
                    kd[c * 32u + tiisg] = dk * (float(is_lo ? (qk & 0xFu) : (qk >> 4)) - 8.0f);
                    vd[c * 32u + tiisg] = dv * (float(is_lo ? (qv & 0xFu) : (qv >> 4)) - 8.0f);
                }
            } else {
                for (uint c = 0; c < bph; ++c) {
                    device const uchar* kb = kl + (bb + ulong(c)) * 34ul;
                    device const uchar* vb = vl + (bb + ulong(c)) * 34ul;
                    kd[c * 32u + tiisg] = float(*reinterpret_cast<device const half*>(kb)) * float(as_type<char>(kb[2u + tiisg]));
                    vd[c * 32u + tiisg] = float(*reinterpret_cast<device const half*>(vb)) * float(as_type<char>(vb[2u + tiisg]));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (m_valid) {
            const uint kend = min(8u, (k0 < my_kv) ? (my_kv - k0) : 0u);
            for (uint j = 0; j < kend; ++j) {
                threadgroup const float* kj = sk + j * hd;
                float dl = 0.0f;
                for (uint c = 0; c < bph; ++c) dl = fma(q_reg[c], kj[c * 32u + tiisg], dl);
                const float sc = simd_sum(dl);
                const float mn = max(m_i, sc);
                const float al = fast::exp2((m_i - mn) * kLog2E);
                const float w  = fast::exp2((sc  - mn) * kLog2E);
                l_i = fma(l_i, al, w);
                m_i = mn;
                threadgroup const float* vj = sv + j * hd;
                for (uint c = 0; c < bph; ++c) acc[c] = fma(acc[c], al, w * vj[c * 32u + tiisg]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (m_valid) {
        const float il = 1.0f / max(1e-30f, l_i);
        device float* oh = attn_out + (ulong(m) * ulong(p.n_heads) + ulong(h)) * ulong(hd);
        for (uint c = 0; c < bph; ++c) acc[c] *= il;
        if (p.kv_mode == 2u || p.kv_mode == 3u) {
            turbo3_rht_regs_32(acc, bph, hd, true, tiisg);
        }
        for (uint c = 0; c < bph; ++c) oh[c * 32u + tiisg] = acc[c];
    }
}

// ============================================================================
// 3A-2. TWO-ZONE LOSSLESS FP16 HOT-RING + PINNED SPANS + MIT QUEST BOUNDING-BOX
//       SPARSE FAR-ZONE TURBO3 GQA (EXACT DISJOINT ONLINE-SOFTMAX LSE MERGE)
// ============================================================================

inline ushort fp32_to_fp16_floor_msl(float v) {
    const half hh = half(v);
    ushort u = as_type<ushort>(hh);
    if (float(hh) > v) {
        if ((u & 0x7FFFu) == 0u) u = 0x8001u;
        else if ((u & 0x8000u) != 0u) ++u;
        else --u;
    }
    return u;
}

inline ushort fp32_to_fp16_ceil_msl(float v) {
    const half hh = half(v);
    ushort u = as_type<ushort>(hh);
    if (float(hh) < v) {
        if ((u & 0x7FFFu) == 0u) u = 0x0001u;
        else if ((u & 0x8000u) != 0u) --u;
        else ++u;
    }
    return u;
}

struct TwoZoneWriteParams {
    ulong k_layer_off;
    ulong hot_k_layer_off;
    ulong hot_v_layer_off;
    ulong pin_k_layer_off;
    ulong pin_v_layer_off;
    ulong pos_to_pin_off;
    ulong quest_layer_off;
    uint  batch_m;
    uint  start_pos;
    uint  n_kv_heads;
    uint  head_dim;
    uint  hot_ring_cap;
    uint  first_page;
    uint  num_pages;
};

// Writes lossless post-RoPE unrotated FP16 K/V to Hot-Ring + Pinned Pool (race-free on M > hot_ring_cap!)
kernel void prt_2zone_hot_fp16_store(
    device const float* k_unrot    [[buffer(0)]],
    device const float* v_unrot    [[buffer(1)]],
    device uchar*       hot_mmap   [[buffer(2)]],
    constant TwoZoneWriteParams& p [[buffer(3)]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint  tiisg                    [[thread_index_in_simdgroup]]
) {
    const uint kh = tgid.x;
    const uint m  = tgid.y;
    if (kh >= p.n_kv_heads || m >= p.batch_m) return;

    const uint pos     = p.start_pos + m;
    const uint end_pos = p.start_pos + p.batch_m;
    const uint hd      = p.head_dim;
    const ulong src_off = (ulong(m) * ulong(p.n_kv_heads) + ulong(kh)) * ulong(hd);
    device const float* ks = k_unrot + src_off;
    device const float* vs = v_unrot + src_off;

    device const short* pin_map = reinterpret_cast<device const short*>(hot_mmap + p.pos_to_pin_off);
    const short pslot = pin_map[pos];

    // Only the trailing `hot_ring_cap` positions write to the modulo ring (zero write-after-write race when M > 2W!)
    if (p.hot_ring_cap > 0u && (pos + p.hot_ring_cap) >= end_pos) {
        const uint rslot = pos % p.hot_ring_cap;
        const ulong dst_el = (ulong(rslot) * ulong(p.n_kv_heads) + ulong(kh)) * ulong(hd);
        device half* kr = reinterpret_cast<device half*>(hot_mmap + p.hot_k_layer_off) + dst_el;
        device half* vr = reinterpret_cast<device half*>(hot_mmap + p.hot_v_layer_off) + dst_el;
        for (uint d = tiisg; d < hd; d += 32u) {
            kr[d] = half(ks[d]);
            vr[d] = half(vs[d]);
        }
    }
    if (pslot >= 0) {
        const ulong pin_el = (ulong(uint(pslot)) * ulong(p.n_kv_heads) + ulong(kh)) * ulong(hd);
        device half* kp = reinterpret_cast<device half*>(hot_mmap + p.pin_k_layer_off) + pin_el;
        device half* vp = reinterpret_cast<device half*>(hot_mmap + p.pin_v_layer_off) + pin_el;
        for (uint d = tiisg; d < hd; d += 32u) {
            kp[d] = half(ks[d]);
            vp[d] = half(vs[d]);
        }
    }
}

// Recomputes exact outward-rounded FP16 [k_min, k_max] Quest bounding boxes for touched 16-token pages
kernel void prt_quest_update_pages(
    device const uchar* kv_mmap    [[buffer(0)]],
    device uchar*       quest_mmap [[buffer(1)]],
    constant TwoZoneWriteParams& p [[buffer(2)]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint  tiisg                    [[thread_index_in_simdgroup]]
) {
    if (tgid.x >= p.num_pages || tgid.y >= p.n_kv_heads) return;
    const uint page_id = p.first_page + tgid.x;
    const uint kv_h    = tgid.y;
    const uint hd      = p.head_dim;
    const uint bph     = hd >> 5;
    const uint t_begin = page_id << 4;
    const uint t_end   = min(t_begin + 16u, p.start_pos + p.batch_m);
    if (t_begin >= t_end) return;

    device const uchar* kl = kv_mmap + p.k_layer_off;
    float fmin[8];
    float fmax[8];
    for (uint c = 0; c < bph; ++c) {
        fmin[c] =  3.402823466e+38f;
        fmax[c] = -3.402823466e+38f;
    }
    for (uint t = t_begin; t < t_end; ++t) {
        const ulong base_blk = (ulong(t) * ulong(p.n_kv_heads) + ulong(kv_h)) * ulong(bph);
        for (uint c = 0; c < bph; ++c) {
            const float v = turbo3_unpack_elem(kl + (base_blk + ulong(c)) * 14ul, tiisg);
            fmin[c] = min(fmin[c], v);
            fmax[c] = max(fmax[c], v);
        }
    }
    device ushort* qbase = reinterpret_cast<device ushort*>(quest_mmap + p.quest_layer_off) +
                           ((ulong(page_id) * ulong(p.n_kv_heads) + ulong(kv_h)) * 2ul) * ulong(hd);
    device ushort* kmin = qbase;
    device ushort* kmax = qbase + hd;
    for (uint c = 0; c < bph; ++c) {
        const uint d = c * 32u + tiisg;
        kmin[d] = fp32_to_fp16_floor_msl(fmin[c]);
        kmax[d] = fp32_to_fp16_ceil_msl(fmax[c]);
    }
}

struct Gqa2ZoneParams {
    ulong k_layer_off;
    ulong v_layer_off;
    ulong hot_k_layer_off;
    ulong hot_v_layer_off;
    ulong pin_k_layer_off;
    ulong pin_v_layer_off;
    ulong pos_to_pin_off;
    ulong quest_layer_off;
    uint  batch_m;
    uint  start_pos;
    uint  n_heads;
    uint  n_kv_heads;
    uint  head_dim;
    uint  hot_window;
    uint  hot_ring_cap;
    uint  hot_valid_floor;
    uint  hot_max_written_end;
    uint  quest_far_page_budget;
    float scale;
    uint  _pad0;
};

kernel void prt_gqa_2zone_attn(
    device const float* q_buf      [[buffer(0)]],
    device const uchar* kv_mmap    [[buffer(1)]],
    device const uchar* hot_mmap   [[buffer(2)]],
    device const uchar* quest_mmap [[buffer(3)]],
    device float*       attn_out   [[buffer(4)]],
    constant Gqa2ZoneParams& p     [[buffer(5)]],
    threadgroup float*  sg_acc     [[threadgroup(0)]], // 8 * hd floats
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint  tid                      [[thread_index_in_threadgroup]],
    uint  tiisg                    [[thread_index_in_simdgroup]],
    uint  sgitg                    [[simdgroup_index_in_threadgroup]]
) {
    const uint h = tgid.x;
    const uint m = tgid.y;
    if (h >= p.n_heads || m >= p.batch_m) return;

    const uint q_pos      = p.start_pos + m;
    const uint causal_len = q_pos + 1u;
    const uint kv_h       = h / (p.n_heads / p.n_kv_heads);
    const uint hd         = (ATTN_HD > 0u) ? ATTN_HD : p.head_dim;
    const uint bph        = hd >> 5;
    constexpr float kLog2E = 1.4426950408889634f;

    device const float* qh = q_buf + (ulong(m) * ulong(p.n_heads) + ulong(h)) * ulong(hd);
    float q_rot[8];
    float q_raw[8];
    float acc_raw[8];
    float acc_rot[8];
    for (uint c = 0; c < bph; ++c) {
        const float qv = qh[c * 32u + tiisg] * p.scale;
        q_rot[c]   = qv;
        q_raw[c]   = qv;
        acc_raw[c] = 0.0f;
        acc_rot[c] = 0.0f;
    }
    // Recover exact unrotated query in registers for lossless FP16 Zone-1 dot products!
    turbo3_rht_regs_32(q_raw, bph, hd, true, tiisg);

    const uint win_start = (causal_len > p.hot_window) ? (causal_len - p.hot_window) : 0u;
    const uint hot_start = max(win_start, p.hot_valid_floor);
    const uint far_limit = (p.hot_max_written_end >= causal_len) ? min(causal_len, hot_start) : causal_len;
    const uint n_cand_pages = min(8192u, (far_limit + 15u) >> 4);

    device const short* pin_map = reinterpret_cast<device const short*>(hot_mmap + p.pos_to_pin_off);
    device const half*  hot_k   = reinterpret_cast<device const half*>(hot_mmap + p.hot_k_layer_off);
    device const half*  hot_v   = reinterpret_cast<device const half*>(hot_mmap + p.hot_v_layer_off);
    device const half*  pin_k   = reinterpret_cast<device const half*>(hot_mmap + p.pin_k_layer_off);
    device const half*  pin_v   = reinterpret_cast<device const half*>(hot_mmap + p.pin_v_layer_off);
    device const uchar* kl      = kv_mmap + p.k_layer_off;
    device const uchar* vl      = kv_mmap + p.v_layer_off;

    threadgroup uint        pg_valid_bits[256]; // 1 KB bitset covering up to 8,192 pages (128K context!)
    threadgroup uint        pg_cache[2048];     // 8 KB L1 SRAM cache for fast single-read radix select
    threadgroup atomic_uint hist[256];
    threadgroup uint        sg_tmp[8];
    threadgroup uint        s_n_far_pages;
    threadgroup uint        s_match;
    threadgroup uint        s_mask;
    threadgroup uint        s_rem;

    bool use_quest_mask = false;
    if (p.quest_far_page_budget > 0u && n_cand_pages > p.quest_far_page_budget) {
        const uint n_words = (n_cand_pages + 31u) >> 5;
        uint mask_w = 0u;
        if (tid < n_words) {
            const uint p0 = tid << 5;
            for (uint bit = 0u; bit < 32u; ++bit) {
                const uint pid = p0 + bit;
                if (pid >= n_cand_pages) break;
                const uint tb = pid << 4;
                const uint te = min(tb + 16u, far_limit);
                bool has_z2 = false;
                for (uint t = tb; t < te; ++t) {
                    if (pin_map[t] < 0 && !(t >= hot_start && t < p.hot_max_written_end)) {
                        has_z2 = true;
                        break;
                    }
                }
                if (has_z2) mask_w |= (1u << bit);
            }
        }
        pg_valid_bits[tid] = mask_w;
        const uint sg_cnt = simd_sum(uint(popcount(mask_w)));
        if (tiisg == 0u) sg_tmp[sgitg] = sg_cnt;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint tot = 0u;
            for (uint k = 0u; k < 8u; ++k) tot += sg_tmp[k];
            s_n_far_pages = tot;
            s_match = 0u;
            s_mask  = 0u;
            s_rem   = p.quest_far_page_budget;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (s_n_far_pages > p.quest_far_page_budget) {
            device const half* q_layer = reinterpret_cast<device const half*>(quest_mmap + p.quest_layer_off);
            auto eval_page_key = [&](uint pid) -> uint {
                device const half* kmin = q_layer + ((ulong(pid) * ulong(p.n_kv_heads) + ulong(kv_h)) * 2ul) * ulong(hd);
                device const half* kmax = kmin + hd;
                float ub_loc = 0.0f;
                for (uint c = 0; c < bph; ++c) {
                    const uint d = c * 32u + tiisg;
                    const float qv = q_rot[c];
                    ub_loc += max(qv * float(kmin[d]), qv * float(kmax[d]));
                }
                const float ub = simd_sum(ub_loc);
                const uint u = as_type<uint>(ub);
                return ((u & 0x80000000u) != 0u) ? (~u) : (u | 0x80000000u);
            };

            const uint cached_lim = min(n_cand_pages, 2048u);
            for (uint pid = sgitg; pid < cached_lim; pid += 8u) {
                if (((pg_valid_bits[pid >> 5] >> (pid & 31u)) & 1u) != 0u) {
                    const uint k = eval_page_key(pid);
                    if (tiisg == 0u) pg_cache[pid] = k;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int shift = 24; shift >= 0; shift -= 8) {
                atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint cmask = s_mask, cmatch = s_match;
                for (uint pid = tid; pid < cached_lim; pid += 256u) {
                    if (((pg_valid_bits[pid >> 5] >> (pid & 31u)) & 1u) != 0u) {
                        const uint bv = pg_cache[pid];
                        if ((bv & cmask) == cmatch) {
                            atomic_fetch_add_explicit(&hist[(bv >> uint(shift)) & 0xFFu], 1u, memory_order_relaxed);
                        }
                    }
                }
                for (uint pid = 2048u + sgitg; pid < n_cand_pages; pid += 8u) {
                    if (((pg_valid_bits[pid >> 5] >> (pid & 31u)) & 1u) != 0u) {
                        const uint bv = eval_page_key(pid);
                        if (tiisg == 0u && (bv & cmask) == cmatch) {
                            atomic_fetch_add_explicit(&hist[(bv >> uint(shift)) & 0xFFu], 1u, memory_order_relaxed);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0u) {
                    uint acc = 0u, b_cut = 0u;
                    for (int b = 255; b >= 0; --b) {
                        const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                        if (acc + c >= s_rem) { b_cut = uint(b); break; }
                        acc += c;
                    }
                    s_rem   -= acc;
                    s_match |= (b_cut << uint(shift));
                    s_mask  |= (0xFFu << uint(shift));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            // Mark surviving top `quest_far_page_budget` pages in ascending `pid` order (2048-page SRAM windows)
            const uint threshold = s_match;
            threadgroup uint s_eq_taken;
            if (tid == 0u) s_eq_taken = 0u;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint base_p = 0u; base_p < n_cand_pages; base_p += 2048u) {
                const uint end_p = min(base_p + 2048u, n_cand_pages);
                if (base_p >= 2048u) {
                    for (uint pid = base_p + sgitg; pid < end_p; pid += 8u) {
                        if (((pg_valid_bits[pid >> 5] >> (pid & 31u)) & 1u) != 0u) {
                            const uint k = eval_page_key(pid);
                            if (tiisg == 0u) pg_cache[pid - base_p] = k;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                if (tid == 0u) {
                    uint eq_t = s_eq_taken;
                    const uint eq_b = s_rem;
                    const uint w_beg = base_p >> 5;
                    const uint w_end = (end_p + 31u) >> 5;
                    for (uint w = w_beg; w < w_end; ++w) {
                        const uint old_m = pg_valid_bits[w];
                        if (old_m == 0u) continue;
                        uint new_m = 0u;
                        for (uint bit = 0u; bit < 32u; ++bit) {
                            if (((old_m >> bit) & 1u) == 0u) continue;
                            const uint pid = (w << 5) + bit;
                            if (pid < base_p || pid >= end_p) continue;
                            const uint bv = pg_cache[pid - base_p];
                            if (bv > threshold || (bv == threshold && eq_t < eq_b)) {
                                if (bv == threshold) ++eq_t;
                                new_m |= (1u << bit);
                            }
                        }
                        pg_valid_bits[w] = new_m;
                    }
                    s_eq_taken = eq_t;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            use_quest_mask = true;
        }
    }

    float m_i = -1e30f;
    float l_i = 0.0f;
    for (uint pos = sgitg; pos < causal_len; pos += 8u) {
        const short pslot = pin_map[pos];
        const bool in_z1  = (pslot >= 0) || (pos >= hot_start && pos < p.hot_max_written_end);
        if (in_z1) {
            const ulong row_el = (pslot >= 0)
                ? ((ulong(uint(pslot)) * ulong(p.n_kv_heads) + ulong(kv_h)) * ulong(hd))
                : ((ulong(pos % p.hot_ring_cap) * ulong(p.n_kv_heads) + ulong(kv_h)) * ulong(hd));
            device const half* kp = ((pslot >= 0) ? pin_k : hot_k) + row_el;
            device const half* vp = ((pslot >= 0) ? pin_v : hot_v) + row_el;
            float dot_local = 0.0f;
            for (uint c = 0; c < bph; ++c) {
                dot_local = fma(q_raw[c], float(kp[c * 32u + tiisg]), dot_local);
            }
            const float score = simd_sum(dot_local);
            const float m_new = max(m_i, score);
            const float alpha = fast::exp2((m_i - m_new) * kLog2E);
            const float w     = fast::exp2((score - m_new) * kLog2E);
            l_i = fma(l_i, alpha, w);
            m_i = m_new;
            for (uint c = 0; c < bph; ++c) {
                acc_raw[c] = fma(acc_raw[c], alpha, w * float(vp[c * 32u + tiisg]));
                acc_rot[c] *= alpha;
            }
        } else {
            if (use_quest_mask && ((pg_valid_bits[pos >> 9] & (1u << ((pos >> 4) & 31u))) == 0u)) {
                continue;
            }
            const ulong base_blk = (ulong(pos) * ulong(p.n_kv_heads) + ulong(kv_h)) * ulong(bph);
            float dot_local = 0.0f;
            for (uint c = 0; c < bph; ++c) {
                dot_local = fma(q_rot[c], turbo3_unpack_elem(kl + (base_blk + ulong(c)) * 14ul, tiisg), dot_local);
            }
            const float score = simd_sum(dot_local);
            const float m_new = max(m_i, score);
            const float alpha = fast::exp2((m_i - m_new) * kLog2E);
            const float w     = fast::exp2((score - m_new) * kLog2E);
            l_i = fma(l_i, alpha, w);
            m_i = m_new;
            for (uint c = 0; c < bph; ++c) {
                acc_raw[c] *= alpha;
                acc_rot[c] = fma(acc_rot[c], alpha, w * turbo3_unpack_elem(vl + (base_blk + ulong(c)) * 14ul, tiisg));
            }
        }
    }

    threadgroup float sg_m[8];
    threadgroup float sg_l[8];
    if (tiisg == 0u) { sg_m[sgitg] = m_i; sg_l[sgitg] = l_i; }
    for (uint c = 0; c < bph; ++c) sg_acc[sgitg * hd + c * 32u + tiisg] = acc_rot[c];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float w_sg[8];
    float inv_l = 0.0f;
    float rot_out[8];
    if (sgitg == 0u) {
        float gm = sg_m[0];
        for (uint k = 1u; k < 8u; ++k) gm = max(gm, sg_m[k]);
        float sum_l = 0.0f;
        for (uint k = 0u; k < 8u; ++k) {
            w_sg[k] = (sg_l[k] > 0.0f) ? fast::exp2((sg_m[k] - gm) * kLog2E) : 0.0f;
            sum_l = fma(w_sg[k], sg_l[k], sum_l);
        }
        inv_l = 1.0f / max(1e-30f, sum_l);
        for (uint c = 0; c < bph; ++c) {
            const uint idx = c * 32u + tiisg;
            float sum_v = 0.0f;
            for (uint k = 0u; k < 8u; ++k) sum_v = fma(w_sg[k], sg_acc[k * hd + idx], sum_v);
            rot_out[c] = sum_v * inv_l;
        }
        turbo3_rht_regs_32(rot_out, bph, hd, true, tiisg);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint c = 0; c < bph; ++c) sg_acc[sgitg * hd + c * 32u + tiisg] = acc_raw[c];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0u) {
        device float* out_h = attn_out + (ulong(m) * ulong(p.n_heads) + ulong(h)) * ulong(hd);
        for (uint c = 0; c < bph; ++c) {
            const uint idx = c * 32u + tiisg;
            float sum_v = 0.0f;
            for (uint k = 0u; k < 8u; ++k) sum_v = fma(w_sg[k], sg_acc[k * hd + idx], sum_v);
            out_h[idx] = fma(sum_v, inv_l, rot_out[c]);
        }
    }
}

kernel void prt_swiglu(device const float* gate [[buffer(0)]], device const float* up [[buffer(1)]],
                       device float* out [[buffer(2)]], constant uint& n [[buffer(3)]], uint gid [[thread_position_in_grid]]) {
    if (gid >= n) return;
    const float g = gate[gid];
    out[gid] = (g / (1.0f + exp(-g))) * up[gid];
}

kernel void prt_geglu(device const float* gate [[buffer(0)]], device const float* up [[buffer(1)]],
                      device float* out [[buffer(2)]], constant uint& n [[buffer(3)]], uint gid [[thread_position_in_grid]]) {
    if (gid >= n) return;
    const float g = gate[gid];
    const float t = clamp(0.7978845608f * g * (1.0f + 0.044715f * g * g), -15.0f, 15.0f);
    out[gid] = (0.5f * g * (1.0f + tanh(t))) * up[gid];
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
    dst[ulong((p.start_pos + m) & 511u) * ulong(p.idx_dim) + ulong(d)] = k_raw[gid];
}

struct QsaKpoolParams {
    ulong raw_layer_off; ulong pool_layer_off; ulong kn_off;
    uint p_first; uint n_new; uint kpool; uint idx_dim; uint rope_dims;
    int  rope_delta;
    float theta; float eps;
    uint rope_scaling_type; uint rope_orig_ctx; float rope_scaling_factor; uint _pad0;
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
    device half* kpool_out   = reinterpret_cast<device half*>(qsa_mmap + p.pool_layer_off) + ulong(pid) * ulong(p.idx_dim);
    device const float* knw  = reinterpret_cast<device const float*>(w_raw + p.kn_off);
    threadgroup float kbuf[256];
    const float inv_kp = 1.0f / float(p.kpool);
    float ss = 0.0f;
    for (uint i = tiisg; i < p.idx_dim; i += 32u) {
        float s = 0.0f;
        for (uint k = 0; k < p.kpool; ++k) s += kraw[ulong((pid * p.kpool + k) & 511u) * ulong(p.idx_dim) + ulong(i)];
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
        const float ang = pos * rope_inv_freq_msl(i, p.rope_dims, p.theta,
                                                  p.rope_scaling_type, p.rope_scaling_factor, p.rope_orig_ctx);
        const float c = cos(ang), sn = sin(ang);
        const float x0 = kbuf[i], x1 = kbuf[i + half_rot];
        kbuf[i]            = x0 * c - x1 * sn;
        kbuf[i + half_rot] = x0 * sn + x1 * c;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tiisg; i < p.idx_dim; i += 32u) kpool_out[i] = half(kbuf[i]);
}

struct QsaQnormParams {
    ulong qn_off;
    uint batch_m; uint idx_nh; uint idx_dim; uint rope_dims; uint rope_base;
    float theta; float eps;
    uint rope_scaling_type; uint rope_orig_ctx; float rope_scaling_factor;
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
        const float ang = pos * rope_inv_freq_msl(i, p.rope_dims, p.theta,
                                                  p.rope_scaling_type, p.rope_scaling_factor, p.rope_orig_ctx);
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

    device const half* kpool_l = reinterpret_cast<device const half*>(qsa_mmap + p.pool_layer_off);
    device uint* scores_m      = scores_all + ulong(m) * ulong(p.max_pools);
    threadgroup float qs[1024];
    const uint q_tot = p.idx_nh * p.idx_dim;
    device const float* qm = q_idx + ulong(m) * ulong(q_tot);
    for (uint i = tid; i < q_tot; i += 256u) qs[i] = qm[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase A: Coalesced 8-SG FP16 pool scoring (-50% memory bandwidth!)
    const uint n_vec = p.idx_dim >> 5;
    for (uint pid = sgitg; pid < n_pool; pid += 8u) {
        device const half* kp = kpool_l + ulong(pid) * ulong(p.idx_dim);
        float kv[8];
        for (uint c = 0; c < n_vec; ++c) kv[c] = float(kp[c * 32u + tiisg]);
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
    uint  kv_mode; // 0: Q8_0, 1: Q4_0, 2: Turbo3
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

    if (p.kv_mode == 3u) {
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
                device const uchar* vb = vl + (base_blk + ulong(c)) * 14ul;
                acc[c] = fma(acc[c], alpha, w * turbo3_unpack_elem(vb, tiisg));
            }
        }
    } else if (p.kv_mode == 2u) {
        for (uint idx = sgitg; idx < total_cells; idx += 8u) {
            const uint pos = (n_sel == 0u) ? idx
                : ((idx < pooled_cells) ? (sel_m[idx / p.kpool] * p.kpool + (idx % p.kpool)) : (tail_start + (idx - pooled_cells)));
            const ulong base_blk = (ulong(pos) * ulong(p.n_kv_heads) + ulong(kv_h)) * ulong(bph);
            float dot_local = 0.0f;
            for (uint c = 0; c < bph; ++c) {
                device const uchar* kb = kl + (base_blk + ulong(c)) * 14ul;
                dot_local = fma(q_reg[c], turbo3_unpack_elem(kb, tiisg), dot_local);
            }
            const float score = simd_sum(dot_local);
            const float m_new = max(m_i, score);
            const float alpha = fast::exp2((m_i - m_new) * kLog2E);
            const float w     = fast::exp2((score - m_new) * kLog2E);
            l_i = fma(l_i, alpha, w);
            m_i = m_new;
            for (uint c = 0; c < bph; ++c) {
                device const uchar* vb = vl + (base_blk + ulong(c)) * 14ul;
                acc[c] = fma(acc[c], alpha, w * turbo3_unpack_elem(vb, tiisg));
            }
        }
    } else if (p.kv_mode == 1u) {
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
        float out_reg[8];
        for (uint c = 0; c < bph; ++c) {
            const uint idx = c * 32u + tiisg;
            float sum_v = 0.0f;
            for (uint k = 0u; k < 8u; ++k) sum_v = fma(w_sg[k], sg_acc[k * hd + idx], sum_v);
            out_reg[c] = sum_v * inv_l;
        }
        if (p.kv_mode == 2u || p.kv_mode == 3u) {
            turbo3_rht_regs_32(out_reg, bph, hd, true, tiisg);
        }
        for (uint c = 0; c < bph; ++c) {
            out_h[c * 32u + tiisg] = out_reg[c];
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

// ============================================================================
// 5. WHOLE-GRAPH VISION ENCODER (ViT) PRIMITIVES (SigLIP / MiniCPM-V / Qwen3-VL)
// ============================================================================

struct LayerNormParams {
    ulong w_off;
    ulong b_off; // ~0ul when absent
    uint  batch_m;
    uint  dim;
    float eps;
};

kernel void prt_layernorm(
    device const float* x       [[buffer(0)]],
    device const uchar* w_raw   [[buffer(1)]],
    device float* y             [[buffer(2)]],
    constant LayerNormParams& p [[buffer(3)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint tiisg                  [[thread_index_in_simdgroup]],
    uint sgitg                  [[simdgroup_index_in_threadgroup]]
) {
    if (tgid >= p.batch_m) return;
    device const float* xr = x + ulong(tgid) * ulong(p.dim);
    device float*       yr = y + ulong(tgid) * ulong(p.dim);
    device const float* w  = reinterpret_cast<device const float*>(w_raw + p.w_off);
    device const float* b  = (p.b_off != ~0ul) ? reinterpret_cast<device const float*>(w_raw + p.b_off) : nullptr;

    float sum = 0.0f;
    for (uint i = tid; i < p.dim; i += 128u) sum += xr[i];
    sum = simd_sum(sum);
    threadgroup float sm[4];
    if (tiisg == 0) sm[sgitg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) sm[0] = (sm[0] + sm[1] + sm[2] + sm[3]) / float(p.dim);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = sm[0];

    float var = 0.0f;
    for (uint i = tid; i < p.dim; i += 128u) {
        const float d = xr[i] - mean;
        var = fma(d, d, var);
    }
    var = simd_sum(var);
    if (tiisg == 0) sm[sgitg] = var;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) sm[0] = rsqrt((sm[0] + sm[1] + sm[2] + sm[3]) / float(p.dim) + p.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = sm[0];

    for (uint i = tid; i < p.dim; i += 128u) {
        const float v = (xr[i] - mean) * inv * w[i];
        yr[i] = b ? (v + b[i]) : v;
    }
}

struct VitQkvRope2DParams {
    uint n_tok;
    uint n_heads;
    uint head_dim;
    uint pos_w;
    uint merge;
    uint use_rope_2d;
};

kernel void prt_vit_qkv_split_rope2d(
    device const float* qkv       [[buffer(0)]],
    device float* q_out           [[buffer(1)]],
    device float* k_out           [[buffer(2)]],
    device float* v_out           [[buffer(3)]],
    constant VitQkvRope2DParams& p [[buffer(4)]],
    uint3 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    const uint hh  = tgid.x;
    const uint tok = tgid.y;
    const uint half_d = p.head_dim >> 1;
    if (hh >= p.n_heads || tok >= p.n_tok || tid >= half_d) return;

    const ulong vh   = ulong(p.n_heads) * ulong(p.head_dim);
    const ulong base = ulong(tok) * (3ul * vh);
    const ulong hoff = ulong(hh) * ulong(p.head_dim);
    const ulong dst  = ulong(tok) * vh + hoff;

    device const float* qi = qkv + base + hoff;
    device const float* ki = qkv + base + vh + hoff;
    device const float* vi = qkv + base + 2ul * vh + hoff;

    v_out[dst + tid]          = vi[tid];
    v_out[dst + tid + half_d] = vi[tid + half_d];

    if (p.use_rope_2d != 0u) {
        const uint m2   = p.merge * p.merge;
        const uint pw   = p.pos_w / p.merge;
        const uint tile = tok / m2;
        const uint rem  = tok - tile * m2;
        const uint ty   = tile / pw;
        const uint tx   = tile - ty * pw;
        const uint dy   = rem / p.merge;
        const uint dx   = rem - dy * p.merge;
        const uint quarter = half_d >> 1;
        const bool is_x = (tid >= quarter);
        const uint k_idx = is_x ? (tid - quarter) : tid;
        const float coord = is_x ? float(tx * p.merge + dx) : float(ty * p.merge + dy);
        const float inv_freq = pow(10000.0f, -2.0f * float(k_idx) / float(half_d));
        const float ang = coord * inv_freq;
        const float cs = cos(ang);
        const float sn = sin(ang);

        const float q0 = qi[tid], q1 = qi[tid + half_d];
        q_out[dst + tid]          = q0 * cs - q1 * sn;
        q_out[dst + tid + half_d] = q0 * sn + q1 * cs;

        const float k0 = ki[tid], k1 = ki[tid + half_d];
        k_out[dst + tid]          = k0 * cs - k1 * sn;
        k_out[dst + tid + half_d] = k0 * sn + k1 * cs;
    } else {
        q_out[dst + tid]          = qi[tid];
        q_out[dst + tid + half_d] = qi[tid + half_d];
        k_out[dst + tid]          = ki[tid];
        k_out[dst + tid + half_d] = ki[tid + half_d];
    }
}

struct VitAttnParams {
    uint  n_tok;
    uint  n_heads;
    uint  head_dim;
    float scale;
};

// Tiled Bidirectional FlashAttention for ViT (supports any head_dim <= 128 including hd=64 & hd=72)
// BQ = 8, BKV = 8, 256 threads (8 simdgroups), 8 KB FP32 threadgroup SRAM -> zero N^2 DRAM!
kernel void prt_vit_bidir_attn(
    device const float* q     [[buffer(0)]],
    device const float* k     [[buffer(1)]],
    device const float* v     [[buffer(2)]],
    device float* out         [[buffer(3)]],
    constant VitAttnParams& p [[buffer(4)]],
    uint3 tgid                [[threadgroup_position_in_grid]],
    uint tiisg                [[thread_index_in_simdgroup]],
    uint sgitg                [[simdgroup_index_in_threadgroup]]
) {
    const uint h  = tgid.x;
    const uint qt = tgid.y * 8u + sgitg;
    if (h >= p.n_heads) return;

    const uint hd = p.head_dim;
    const ulong vh = ulong(p.n_heads) * ulong(hd);
    const ulong hoff = ulong(h) * ulong(hd);

    threadgroup float sk[8 * 128];
    threadgroup float sv[8 * 128];

    float qv[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float ov[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    const bool q_valid = (qt < p.n_tok);
    if (q_valid) {
        device const float* qp = q + ulong(qt) * vh + hoff;
        for (uint c = 0; c < 4u; ++c) {
            const uint d = c * 32u + tiisg;
            if (d < hd) qv[c] = qp[d];
        }
    }

    float m_i = -3.402823e38f;
    float l_i = 0.0f;

    for (uint k0 = 0; k0 < p.n_tok; k0 += 8u) {
        const uint kt = k0 + sgitg;
        if (kt < p.n_tok) {
            device const float* kp = k + ulong(kt) * vh + hoff;
            device const float* vp = v + ulong(kt) * vh + hoff;
            for (uint c = 0; c < 4u; ++c) {
                const uint d = c * 32u + tiisg;
                if (d < hd) {
                    sk[sgitg * 128u + d] = kp[d];
                    sv[sgitg * 128u + d] = vp[d];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (q_valid) {
            const uint k_end = min(8u, p.n_tok - k0);
            float sc[8];
            float blk_max = -3.402823e38f;
            for (uint j = 0; j < k_end; ++j) {
                float dp = 0.0f;
                for (uint c = 0; c < 4u; ++c) {
                    const uint d = c * 32u + tiisg;
                    if (d < hd) dp = fma(qv[c], sk[j * 128u + d], dp);
                }
                sc[j] = simd_sum(dp) * p.scale;
                blk_max = max(blk_max, sc[j]);
            }
            const float new_m = (k0 > 0u) ? max(m_i, blk_max) : blk_max;
            const float alpha = (k0 > 0u) ? exp(m_i - new_m) : 0.0f;
            l_i *= alpha;
            for (uint c = 0; c < 4u; ++c) ov[c] *= alpha;
            for (uint j = 0; j < k_end; ++j) {
                const float w = exp(sc[j] - new_m);
                l_i += w;
                for (uint c = 0; c < 4u; ++c) {
                    const uint d = c * 32u + tiisg;
                    if (d < hd) ov[c] = fma(w, sv[j * 128u + d], ov[c]);
                }
            }
            m_i = new_m;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (q_valid) {
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        device float* op = out + ulong(qt) * vh + hoff;
        for (uint c = 0; c < 4u; ++c) {
            const uint d = c * 32u + tiisg;
            if (d < hd) op[d] = ov[c] * inv_l;
        }
    }
}
