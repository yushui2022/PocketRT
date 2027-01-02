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

// 4-Simdgroup (128 thr) Matrix-Core Bidirectional FlashAttention-2 (`BQ=32, BKV=32`, `hd <= 128`, `hd % 8 == 0`)
// Specialized via `ATTN_HD` (`function_constant(1)`) so `q_reg`/`o_reg` stay 100% in registers with 0 stack spill!
kernel void prt_vit_bidir_attn_mma(
    device const float* q     [[buffer(0)]],
    device const float* k     [[buffer(1)]],
    device const float* v     [[buffer(2)]],
    device float* out         [[buffer(3)]],
    constant VitAttnParams& p [[buffer(4)]],
    uint3 tgid                [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]],
    uint tiisg                [[thread_index_in_simdgroup]],
    uint sgitg                [[simdgroup_index_in_threadgroup]]
) {
    const uint h  = tgid.x;
    const uint q0 = tgid.y * 32u;
    if (h >= p.n_heads || q0 >= p.n_tok) return;

    const uint hd    = p.head_dim;
    const uint nhd   = ATTN_HD >> 3;
    const ulong vh   = ulong(p.n_heads) * ulong(hd);
    const ulong hoff = ulong(h) * ulong(hd);

    threadgroup half  skv[32 * 132];
    threadgroup float ss[4 * 8 * 32];
    threadgroup half  sp[4 * 8 * 36];

    for (uint idx = tid; idx < 32u * hd; idx += 128u) {
        const uint r = idx / hd;
        const uint d = idx - r * hd;
        skv[r * 132u + d] = ((q0 + r) < p.n_tok) ? half(q[ulong(q0 + r) * vh + hoff + d]) : half(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_half8x8 q_reg[16];
    simdgroup_float8x8 o_reg[16];
    #pragma clang loop unroll(full)
    for (uint c = 0; c < 16u; ++c) {
        if (c < nhd) {
            simdgroup_load(q_reg[c], skv + (sgitg * 8u) * 132u + c * 8u, 132, ulong2(0), false);
            o_reg[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float* ss_sg = ss + sgitg * 256u;
    threadgroup half*  sp_sg = sp + sgitg * 288u;
    const uint row8 = tiisg >> 2;
    const uint ln4  = tiisg & 3u;
    const uint c8   = ln4 * 8u;
    const uint sg_q = q0 + sgitg * 8u;

    float m_row = -3.402823e38f;
    float l_row = 0.0f;

    for (uint k0 = 0; k0 < p.n_tok; k0 += 32u) {
        for (uint idx = tid; idx < 32u * hd; idx += 128u) {
            const uint r = idx / hd;
            const uint d = idx - r * hd;
            skv[r * 132u + d] = ((k0 + r) < p.n_tok) ? half(k[ulong(k0 + r) * vh + hoff + d]) : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s1 = s0, s2 = s0, s3 = s0;
        #pragma clang loop unroll(full)
        for (uint c = 0; c < 16u; ++c) {
            if (c < nhd) {
                simdgroup_half8x8 k0t, k1t, k2t, k3t;
                simdgroup_load(k0t, skv + 0u  * 132u + c * 8u, 132, ulong2(0), true);
                simdgroup_load(k1t, skv + 8u  * 132u + c * 8u, 132, ulong2(0), true);
                simdgroup_load(k2t, skv + 16u * 132u + c * 8u, 132, ulong2(0), true);
                simdgroup_load(k3t, skv + 24u * 132u + c * 8u, 132, ulong2(0), true);
                simdgroup_multiply_accumulate(s0, q_reg[c], k0t, s0);
                simdgroup_multiply_accumulate(s1, q_reg[c], k1t, s1);
                simdgroup_multiply_accumulate(s2, q_reg[c], k2t, s2);
                simdgroup_multiply_accumulate(s3, q_reg[c], k3t, s3);
            }
        }
        simdgroup_store(s0, ss_sg + 0u,  32);
        simdgroup_store(s1, ss_sg + 8u,  32);
        simdgroup_store(s2, ss_sg + 16u, 32);
        simdgroup_store(s3, ss_sg + 24u, 32);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        float sv[8];
        float m_loc = -3.402823e38f;
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 8u; ++j) {
            const uint gk = k0 + c8 + j;
            const float val = (gk < p.n_tok) ? (ss_sg[row8 * 32u + c8 + j] * p.scale) : -3.402823e38f;
            sv[j] = val;
            m_loc = max(m_loc, val);
        }
        m_loc = max(m_loc, simd_shuffle_xor(m_loc, 1u));
        m_loc = max(m_loc, simd_shuffle_xor(m_loc, 2u));

        const float new_m = (k0 > 0u) ? max(m_row, m_loc) : m_loc;
        const float alpha = (k0 > 0u) ? exp(m_row - new_m) : 0.0f;

        float l_loc = 0.0f;
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 8u; ++j) {
            const uint gk = k0 + c8 + j;
            const float w = (gk < p.n_tok) ? exp(sv[j] - new_m) : 0.0f;
            l_loc += w;
            sp_sg[row8 * 36u + c8 + j] = half(w);
        }
        l_loc += simd_shuffle_xor(l_loc, 1u);
        l_loc += simd_shuffle_xor(l_loc, 2u);
        m_row = new_m;
        l_row = l_row * alpha + l_loc;

        if (k0 > 0u) {
            if (ln4 == 0u) {
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 8u; ++j) ss_sg[row8 * 8u + j] = (row8 == j) ? alpha : 0.0f;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_float8x8 da;
            simdgroup_load(da, ss_sg, 8, ulong2(0), false);
            #pragma clang loop unroll(full)
            for (uint c = 0; c < 16u; ++c) {
                if (c < nhd) simdgroup_multiply(o_reg[c], da, o_reg[c]);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < 32u * hd; idx += 128u) {
            const uint r = idx / hd;
            const uint d = idx - r * hd;
            skv[r * 132u + d] = ((k0 + r) < p.n_tok) ? half(v[ulong(k0 + r) * vh + hoff + d]) : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_half8x8 p0, p1, p2, p3;
        simdgroup_load(p0, sp_sg + 0u,  36, ulong2(0), false);
        simdgroup_load(p1, sp_sg + 8u,  36, ulong2(0), false);
        simdgroup_load(p2, sp_sg + 16u, 36, ulong2(0), false);
        simdgroup_load(p3, sp_sg + 24u, 36, ulong2(0), false);
        #pragma clang loop unroll(full)
        for (uint c = 0; c < 16u; ++c) {
            if (c < nhd) {
                simdgroup_half8x8 v0, v1, v2, v3;
                simdgroup_load(v0, skv + 0u  * 132u + c * 8u, 132, ulong2(0), false);
                simdgroup_load(v1, skv + 8u  * 132u + c * 8u, 132, ulong2(0), false);
                simdgroup_load(v2, skv + 16u * 132u + c * 8u, 132, ulong2(0), false);
                simdgroup_load(v3, skv + 24u * 132u + c * 8u, 132, ulong2(0), false);
                simdgroup_multiply_accumulate(o_reg[c], p0, v0, o_reg[c]);
                simdgroup_multiply_accumulate(o_reg[c], p1, v1, o_reg[c]);
                simdgroup_multiply_accumulate(o_reg[c], p2, v2, o_reg[c]);
                simdgroup_multiply_accumulate(o_reg[c], p3, v3, o_reg[c]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float inv_l = (l_row > 0.0f) ? (1.0f / l_row) : 0.0f;
    #pragma clang loop unroll(full)
    for (uint c = 0; c < 16u; ++c) {
        if (c < nhd) {
            simdgroup_store(o_reg[c], ss_sg, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (ln4 == 0u && (sg_q + row8) < p.n_tok) {
                device float* op = out + ulong(sg_q + row8) * vh + hoff + c * 8u;
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 8u; ++j) op[j] = ss_sg[row8 * 8u + j] * inv_l;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

struct VitSpatialParams {
    uint op;      // 0: patch_merge_permute (scale x scale), 1: mean_4x_pool (4 contiguous tokens -> 1)
    uint n_elems; // total output floats
    uint vh;
    uint pos_w;
    uint scale;
};

kernel void prt_vit_spatial_ops(
    device const float* src       [[buffer(0)]],
    device float* dst             [[buffer(1)]],
    constant VitSpatialParams& p  [[buffer(2)]],
    uint gid                      [[thread_position_in_grid]]
) {
    if (gid >= p.n_elems) return;
    const uint d = gid % p.vh;
    const uint t = gid / p.vh;
    if (p.op == 0u) {
        const uint s2    = p.scale * p.scale;
        const uint out_w = p.pos_w / p.scale;
        const uint grp   = t / s2;
        const uint sub   = t - grp * s2;
        const uint gy    = grp / out_w;
        const uint gx    = grp - gy * out_w;
        const uint dy    = sub / p.scale;
        const uint dx    = sub - dy * p.scale;
        const uint st    = (gy * p.scale + dy) * p.pos_w + (gx * p.scale + dx);
        dst[gid] = src[ulong(st) * ulong(p.vh) + ulong(d)];
    } else {
        const ulong base = ulong(4u * t) * ulong(p.vh) + ulong(d);
        dst[gid] = 0.25f * (src[base] + src[base + p.vh] + src[base + 2ul * p.vh] + src[base + 3ul * p.vh]);
    }
}

// Exact 4x4 per-window multi-head self-attention for MiniCPM-V 4.7 Intra-ViT Merger
// Grid: (n_heads, n_win, 1), 32 threads (1 simdgroup), zero threadgroup SRAM!
kernel void prt_vit_win_attn_4x4(
    device const float* q     [[buffer(0)]],
    device const float* k     [[buffer(1)]],
    device const float* v     [[buffer(2)]],
    device float* out         [[buffer(3)]],
    constant VitAttnParams& p [[buffer(4)]],
    uint3 tgid                [[threadgroup_position_in_grid]],
    uint tiisg                [[thread_index_in_simdgroup]]
) {
    const uint h = tgid.x;
    const uint w = tgid.y;
    if (h >= p.n_heads || w >= p.n_tok) return;

    const uint hd    = p.head_dim;
    const ulong vh   = ulong(p.n_heads) * ulong(hd);
    const ulong base = ulong(4u * w) * vh + ulong(h) * ulong(hd);

    float qr[4][4];
    float kr[4][4];
    float vr[4][4];
    #pragma clang loop unroll(full)
    for (uint t = 0; t < 4u; ++t) {
        #pragma clang loop unroll(full)
        for (uint c = 0; c < 4u; ++c) {
            const uint d = c * 32u + tiisg;
            const bool ok = (d < hd);
            qr[t][c] = ok ? q[base + ulong(t) * vh + d] : 0.0f;
            kr[t][c] = ok ? k[base + ulong(t) * vh + d] : 0.0f;
            vr[t][c] = ok ? v[base + ulong(t) * vh + d] : 0.0f;
        }
    }

    #pragma clang loop unroll(full)
    for (uint qi = 0; qi < 4u; ++qi) {
        float sc[4];
        float m_val = -3.402823e38f;
        #pragma clang loop unroll(full)
        for (uint ki = 0; ki < 4u; ++ki) {
            float dp = fma(qr[qi][0], kr[ki][0], fma(qr[qi][1], kr[ki][1], fma(qr[qi][2], kr[ki][2], qr[qi][3] * kr[ki][3])));
            sc[ki] = simd_sum(dp) * p.scale;
            m_val = max(m_val, sc[ki]);
        }
        float pr[4];
        float s_exp = 0.0f;
        #pragma clang loop unroll(full)
        for (uint ki = 0; ki < 4u; ++ki) {
            pr[ki] = exp(sc[ki] - m_val);
            s_exp += pr[ki];
        }
        const float inv_s = (s_exp > 0.0f) ? (1.0f / s_exp) : 0.0f;
        device float* op = out + base + ulong(qi) * vh;
        #pragma clang loop unroll(full)
        for (uint c = 0; c < 4u; ++c) {
            const uint d = c * 32u + tiisg;
            if (d < hd) {
                op[d] = (pr[0] * vr[0][c] + pr[1] * vr[1][c] + pr[2] * vr[2][c] + pr[3] * vr[3][c]) * inv_s;
            }
        }
    }
}
