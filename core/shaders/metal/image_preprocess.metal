// PocketRT Apple Metal Shader Suite (A15-A20 / M1-M5 Unified Memory)
// Embedded at compile time & also available standalone for Xcode Metal profiling.

#include <metal_stdlib>
using namespace metal;

struct BlockQ4_0_MSL {
    half d;
    uchar qs[16];
};

struct BlockQ8_0_MSL {
    half d;
    char qs[32];
};

struct BlockQ4_K_MSL {
    half d;
    half dmin;
    uchar scales[12];
    uchar qs[128];
};

inline void unpack_q4_k_scale_min_msl(int j, thread const uchar* q, thread uchar& sc, thread uchar& m) {
    if (j < 4) {
        sc = q[j] & 63;
        m  = q[j + 4] & 63;
    } else {
        sc = uchar((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4));
        m  = uchar((q[j + 4] >> 4)   | ((q[j - 0] >> 6) << 4));
    }
}

// 1. 32-Thread Simdgroup 2-Row Naturally-Aligned `ushort` Q4_0 Matrix-Vector Multiply (8 rows/threadgroup)
kernel void prt_q4_0_matmul_simdgroup(
    device const uchar* w_raw        [[buffer(0)]],
    constant ulong& w_byte_offset    [[buffer(1)]],
    device const float* x            [[buffer(2)]],
    device float* y                  [[buffer(3)]],
    constant uint& batch_m           [[buffer(4)]],
    constant uint& out_dim           [[buffer(5)]],
    constant uint& in_dim            [[buffer(6)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint tiisg                       [[thread_index_in_simdgroup]],
    uint sgitg                       [[simdgroup_index_in_threadgroup]]
) {
    const uint row_base = tgid.x * 8u + sgitg * 2u;
    const uint m        = tgid.y;
    if (row_base >= out_dim || m >= batch_m) return;

    const uint nb = in_dim >> 5;
    const ulong row_stride = ulong(nb) * 18ul;
    device const uchar* r0 = w_raw + w_byte_offset + ulong(row_base) * row_stride;
    const bool has1 = (row_base + 1u) < out_dim;
    device const float* xm = x + ulong(m) * ulong(in_dim);
    const uint blk_lane = tiisg >> 3;
    const uint q_off    = (tiisg & 7u) * 2u;

    float sum0 = 0.0f, sum1 = 0.0f;
    if (has1) {
        device const uchar* r1 = r0 + row_stride;
        for (uint b = blk_lane; b < nb; b += 4u) {
            device const float* xb = xm + (b << 5) + q_off;
            const float2 x_lo = float2(xb[0], xb[1]);
            const float2 x_hi = float2(xb[16], xb[17]);
            const ulong boff  = ulong(b) * 18ul;

            const float d0 = float(*reinterpret_cast<device const half*>(r0 + boff));
            const ushort u0 = *reinterpret_cast<device const ushort*>(r0 + boff + 2ul + q_off);
            sum0 = fma(d0, dot(float2(float(u0 & 0x0Fu), float((u0 >> 8) & 0x0Fu)) - 8.0f, x_lo) +
                           dot(float2(float((u0 >> 4) & 0x0Fu), float(u0 >> 12)) - 8.0f, x_hi), sum0);

            const float d1 = float(*reinterpret_cast<device const half*>(r1 + boff));
            const ushort u1 = *reinterpret_cast<device const ushort*>(r1 + boff + 2ul + q_off);
            sum1 = fma(d1, dot(float2(float(u1 & 0x0Fu), float((u1 >> 8) & 0x0Fu)) - 8.0f, x_lo) +
                           dot(float2(float((u1 >> 4) & 0x0Fu), float(u1 >> 12)) - 8.0f, x_hi), sum1);
        }
    } else {
        for (uint b = blk_lane; b < nb; b += 4u) {
            device const float* xb = xm + (b << 5) + q_off;
            const float2 x_lo = float2(xb[0], xb[1]);
            const float2 x_hi = float2(xb[16], xb[17]);
            const ulong boff  = ulong(b) * 18ul;
            const float d0 = float(*reinterpret_cast<device const half*>(r0 + boff));
            const ushort u0 = *reinterpret_cast<device const ushort*>(r0 + boff + 2ul + q_off);
            sum0 = fma(d0, dot(float2(float(u0 & 0x0Fu), float((u0 >> 8) & 0x0Fu)) - 8.0f, x_lo) +
                           dot(float2(float((u0 >> 4) & 0x0Fu), float(u0 >> 12)) - 8.0f, x_hi), sum0);
        }
    }
    const float t0 = simd_sum(sum0);
    const float t1 = has1 ? simd_sum(sum1) : 0.0f;
    if (tiisg == 0) {
        device float* ym = y + ulong(m) * ulong(out_dim) + ulong(row_base);
        ym[0] = t0;
        if (has1) ym[1] = t1;
    }
}

// 2. 32-Thread Simdgroup Coalesced Q8_0 Matrix Multiply
kernel void prt_q8_0_matmul_simdgroup(
    device const uchar* w_raw        [[buffer(0)]],
    constant uint& w_byte_offset     [[buffer(1)]],
    device const float* x            [[buffer(2)]],
    device float* y                  [[buffer(3)]],
    constant uint& batch_m           [[buffer(4)]],
    constant uint& out_dim           [[buffer(5)]],
    constant uint& in_dim            [[buffer(6)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint tiisg                       [[thread_index_in_simdgroup]],
    uint sgitg                       [[simdgroup_index_in_threadgroup]]
) {
    const uint row = tgid.x * 4 + sgitg;
    const uint m   = tgid.y;
    if (row >= out_dim || m >= batch_m) return;

    const uint nb = in_dim / 32;
    device const BlockQ8_0_MSL* w_row = reinterpret_cast<device const BlockQ8_0_MSL*>(
        w_raw + w_byte_offset + ulong(row) * ulong(nb) * 34ul
    );
    device const float* xm = x + ulong(m) * ulong(in_dim);

    float sum = 0.0f;
    for (uint b = tiisg; b < nb; b += 32) {
        const float d = float(w_row[b].d);
        device const float* xb = xm + b * 32;
        float sub = 0.0f;
        for (uint j = 0; j < 32; ++j) {
            sub = fma(float(w_row[b].qs[j]), xb[j], sub);
        }
        sum = fma(d, sub, sum);
    }

    const float total = simd_sum(sum);
    if (tiisg == 0) {
        y[ulong(m) * ulong(out_dim) + ulong(row)] = total;
    }
}

// 3. 32-Thread Simdgroup Q4_K Super-Block Matrix Multiply
kernel void prt_q4_k_matmul_simdgroup(
    device const uchar* w_raw        [[buffer(0)]],
    constant uint& w_byte_offset     [[buffer(1)]],
    device const float* x            [[buffer(2)]],
    device float* y                  [[buffer(3)]],
    constant uint& batch_m           [[buffer(4)]],
    constant uint& out_dim           [[buffer(5)]],
    constant uint& in_dim            [[buffer(6)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint tiisg                       [[thread_index_in_simdgroup]],
    uint sgitg                       [[simdgroup_index_in_threadgroup]]
) {
    const uint row = tgid.x * 4 + sgitg;
    const uint m   = tgid.y;
    if (row >= out_dim || m >= batch_m) return;

    const uint nb = in_dim / 256;
    device const BlockQ4_K_MSL* w_row = reinterpret_cast<device const BlockQ4_K_MSL*>(
        w_raw + w_byte_offset + ulong(row) * ulong(nb) * 144ul
    );
    device const float* xm = x + ulong(m) * ulong(in_dim);

    // 32 lanes cooperate across (nb * 32) inner index l=0..31 within each 64-elem pair!
    float sum = 0.0f;
    const uint l = tiisg; // 0..31
    for (uint b = 0; b < nb; ++b) {
        const float d = float(w_row[b].d);
        const float dmin = float(w_row[b].dmin);
        uchar scales_local[12];
        for (int k = 0; k < 12; ++k) scales_local[k] = w_row[b].scales[k];

        device const float* xb = xm + b * 256;
        for (int grp = 0; grp < 4; ++grp) {
            uchar sc0, m0, sc1, m1;
            unpack_q4_k_scale_min_msl(grp * 2 + 0, scales_local, sc0, m0);
            unpack_q4_k_scale_min_msl(grp * 2 + 1, scales_local, sc1, m1);
            const float d1 = d * float(sc0), m1f = dmin * float(m0);
            const float d2 = d * float(sc1), m2f = dmin * float(m1);
            const uchar qbyte = w_row[b].qs[grp * 32 + l];
            const float w0 = fma(d1, float(qbyte & 0x0F), -m1f);
            const float w1 = fma(d2, float(qbyte >> 4),   -m2f);
            sum = fma(w0, xb[grp * 64 + l], sum);
            sum = fma(w1, xb[grp * 64 + 32 + l], sum);
        }
    }

    const float total = simd_sum(sum);
    if (tiisg == 0) {
        y[ulong(m) * ulong(out_dim) + ulong(row)] = total;
    }
}

// 4. Fused Single-Pass Zero-Copy Image Resize + Color Convert + Normalize Kernel
struct PreprocessParams {
    uint src_w;
    uint src_h;
    uint src_stride;
    uint uv_stride;
    uint dst_w;
    uint dst_h;
    uint format; // 0=RGBA, 1=BGRA, 2=RGB, 3=NV12
    float mean_r;
    float mean_g;
    float mean_b;
    float inv_std_r;
    float inv_std_g;
    float inv_std_b;
};

inline float3 fetch_rgb01_msl(
    device const uchar* plane0,
    device const uchar* plane1,
    constant PreprocessParams& p,
    uint sx,
    uint sy
) {
    sx = min(sx, p.src_w - 1);
    sy = min(sy, p.src_h - 1);
    if (p.format == 3u) {
        const float y = float(plane0[ulong(sy) * p.src_stride + sx]);
        const uint uv_x = sx & ~1u;
        const uint uv_y = sy / 2u;
        const float u = float(plane1[ulong(uv_y) * p.uv_stride + uv_x]) - 128.0f;
        const float v = float(plane1[ulong(uv_y) * p.uv_stride + uv_x + 1u]) - 128.0f;
        return clamp(float3(
            (y + 1.402f * v) / 255.0f,
            (y - 0.344136f * u - 0.714136f * v) / 255.0f,
            (y + 1.772f * u) / 255.0f
        ), 0.0f, 1.0f);
    } else if (p.format == 1u) {
        device const uchar* px = plane0 + ulong(sy) * p.src_stride + sx * 4u;
        return float3(px[2], px[1], px[0]) / 255.0f;
    } else if (p.format == 2u) {
        device const uchar* px = plane0 + ulong(sy) * p.src_stride + sx * 3u;
        return float3(px[0], px[1], px[2]) / 255.0f;
    } else {
        device const uchar* px = plane0 + ulong(sy) * p.src_stride + sx * 4u;
        return float3(px[0], px[1], px[2]) / 255.0f;
    }
}

kernel void prt_preprocess_image_fused(
    device const uchar* plane0       [[buffer(0)]],
    device const uchar* plane1       [[buffer(1)]],
    constant PreprocessParams& p     [[buffer(2)]],
    device float* out_chw            [[buffer(3)]],
    uint2 gid                        [[thread_position_in_grid]]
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

    const float3 c00 = fetch_rgb01_msl(plane0, plane1, p, uint(x0), uint(y0));
    const float3 c10 = fetch_rgb01_msl(plane0, plane1, p, uint(x1), uint(y0));
    const float3 c01 = fetch_rgb01_msl(plane0, plane1, p, uint(x0), uint(y1));
    const float3 c11 = fetch_rgb01_msl(plane0, plane1, p, uint(x1), uint(y1));

    const float3 rgb = mix(mix(c00, c10, wx), mix(c01, c11, wx), wy);
    const ulong plane = ulong(p.dst_w) * ulong(p.dst_h);
    const ulong idx   = ulong(gid.y) * ulong(p.dst_w) + ulong(gid.x);

    out_chw[idx]             = (rgb.x - p.mean_r) * p.inv_std_r;
    out_chw[plane + idx]     = (rgb.y - p.mean_g) * p.inv_std_g;
    out_chw[2 * plane + idx] = (rgb.z - p.mean_b) * p.inv_std_b;
}
