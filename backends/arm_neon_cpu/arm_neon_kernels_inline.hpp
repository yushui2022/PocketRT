// Internal micro-kernels & core-affinity helpers included inside `arm_neon_cpu_backend.cpp`.

#if defined(__aarch64__) || defined(_M_ARM64)

// Fast Arm64 NEON expf(x) for x <= 0 (range reduction + degree-5 minimax poly; max rel err ~1.14e-7 on [-87, 0])
inline float32x4_t fast_exp_neg_neon(float32x4_t x) noexcept {
    x = vmaxq_f32(x, vdupq_n_f32(-87.33654475f));
    const float32x4_t log2e = vdupq_n_f32(1.44269504089f);
    const float32x4_t ln2_hi = vdupq_n_f32(0.693359375f);
    const float32x4_t ln2_lo = vdupq_n_f32(-2.12194440e-4f);
    const float32x4_t fx = vrndnq_f32(vmulq_f32(x, log2e));
    const int32x4_t k = vcvtq_s32_f32(fx);
    float32x4_t r = vfmsq_f32(x, fx, ln2_hi);
    r = vfmsq_f32(r, fx, ln2_lo);
    float32x4_t p = vdupq_n_f32(1.9875691500e-4f);
    p = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), p, r);
    p = vfmaq_f32(r, vmulq_f32(r, r), p);
    p = vaddq_f32(p, vdupq_n_f32(1.0f));
    const int32x4_t pow2n = vshlq_n_s32(vaddq_s32(k, vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(pow2n));
}

// Branchless full-range Arm64 NEON sigmoid(x) using fast_exp_neg_neon(-|x|) (max err < 2e-7 across all FP32)
inline float32x4_t fast_sigmoid_neon(float32x4_t x) noexcept {
    const float32x4_t e = fast_exp_neg_neon(vnegq_f32(vabsq_f32(x)));
    const float32x4_t one = vdupq_n_f32(1.0f);
    const float32x4_t inv = vdivq_f32(one, vaddq_f32(one, e));
    return vbslq_f32(vcltzq_f32(x), vmulq_f32(e, inv), inv);
}

// L1-resident single-row softmax in-place (avoids 3x DRAM sweeps over 4MB score matrices)
inline void softmax_row_l1_neon(float* __restrict row, uint32_t n) noexcept {
    float32x4_t m0 = vdupq_n_f32(-1e30f), m1 = vdupq_n_f32(-1e30f);
    uint32_t j = 0;
    for (; j + 7 < n; j += 8) {
        m0 = vmaxq_f32(m0, vld1q_f32(row + j));
        m1 = vmaxq_f32(m1, vld1q_f32(row + j + 4));
    }
    float max_s = vmaxvq_f32(vmaxq_f32(m0, m1));
    for (; j < n; ++j) if (row[j] > max_s) max_s = row[j];

    const float32x4_t vmax = vdupq_n_f32(max_s);
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    j = 0;
    for (; j + 7 < n; j += 8) {
        const float32x4_t e0 = fast_exp_neg_neon(vsubq_f32(vld1q_f32(row + j),     vmax));
        const float32x4_t e1 = fast_exp_neg_neon(vsubq_f32(vld1q_f32(row + j + 4), vmax));
        vst1q_f32(row + j,     e0);
        vst1q_f32(row + j + 4, e1);
        s0 = vaddq_f32(s0, e0);
        s1 = vaddq_f32(s1, e1);
    }
    float sum = vaddvq_f32(vaddq_f32(s0, s1));
    for (; j < n; ++j) {
        const float e = std::exp(row[j] - max_s);
        row[j] = e;
        sum += e;
    }

    const float inv = 1.0f / sum;
    const float32x4_t vinv = vdupq_n_f32(inv);
    j = 0;
    for (; j + 7 < n; j += 8) {
        vst1q_f32(row + j,     vmulq_f32(vld1q_f32(row + j),     vinv));
        vst1q_f32(row + j + 4, vmulq_f32(vld1q_f32(row + j + 4), vinv));
    }
    for (; j < n; ++j) row[j] *= inv;
}

// Arm Clean-room Arm64 NEON dynamic activation quantizer (FP32 -> Q8_0 using NEON vector absmax & round)
// Also optionally writes the FP32 block scales (`out_scales`) and scale*sum (`out_dsums = d * sum(qs)`)
// so Q4_0/Q8_0/Q6_K/Q4_K matvec/matmul kernels never re-convert fp16->fp32 or re-sum activations per row.
inline void quantize_row_q8_0_neon(
    const float* src,
    BlockQ8_0* dst,
    float* out_scales,
    uint32_t n,
    float* out_dsums = nullptr
) noexcept {
    const uint32_t nb = n / QK8_0;
    for (uint32_t b = 0; b < nb; ++b) {
        const float* x = src + b * QK8_0;
        float32x4_t maxv0 = vabsq_f32(vld1q_f32(x + 0));
        float32x4_t maxv1 = vabsq_f32(vld1q_f32(x + 4));
        for (int i = 8; i < 32; i += 8) {
            maxv0 = vmaxq_f32(maxv0, vabsq_f32(vld1q_f32(x + i)));
            maxv1 = vmaxq_f32(maxv1, vabsq_f32(vld1q_f32(x + i + 4)));
        }
        const float amax = vmaxvq_f32(vmaxq_f32(maxv0, maxv1));
        const float d = amax / 127.0f;
        const float id = d != 0.0f ? (1.0f / d) : 0.0f;
        const uint16_t d16 = fp32_to_fp16(d);
        const float df = fp16_to_fp32(d16);
        dst[b].d = d16;
        if (out_scales) out_scales[b] = df;

        const float32x4_t vid = vdupq_n_f32(id);
        int32_t bsum = 0;
        for (int i = 0; i < 32; i += 8) {
            int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i), vid));
            int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i + 4), vid));
            int16x8_t q16 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
            int8x8_t q8 = vqmovn_s16(q16);
            vst1_s8(dst[b].qs + i, q8);
            if (out_dsums) bsum += static_cast<int32_t>(vaddlv_s8(q8));
        }
        if (out_dsums) out_dsums[b] = df * static_cast<float>(bsum);
    }
}

// Fast NEON row dequantizers for strip-tiled AMX cblas_sgemm (Prompt Prefill & SigLIP BF16 ViT)
inline void dequantize_row_bf16_neon(const uint16_t* __restrict src, float* __restrict dst, uint32_t n) noexcept {
    uint32_t i = 0;
    for (; i + 7 < n; i += 8) {
        const uint16x8_t h = vld1q_u16(src + i);
        vst1q_f32(dst + i,     vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(h)), 16)));
        vst1q_f32(dst + i + 4, vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_high_u16(h)), 16)));
    }
    for (; i < n; ++i) dst[i] = bf16_to_fp32(src[i]);
}

inline void dequantize_row_f16_neon(const uint16_t* __restrict src, float* __restrict dst, uint32_t n) noexcept {
    uint32_t i = 0;
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    for (; i + 7 < n; i += 8) {
        const float16x8_t h = vld1q_f16(reinterpret_cast<const __fp16*>(src + i));
        vst1q_f32(dst + i,     vcvt_f32_f16(vget_low_f16(h)));
        vst1q_f32(dst + i + 4, vcvt_f32_f16(vget_high_f16(h)));
    }
#endif
    for (; i < n; ++i) dst[i] = fp16_to_fp32(src[i]);
}

inline void dequantize_row_q4_0_neon(const BlockQ4_0* __restrict src, float* __restrict dst, uint32_t n) noexcept {
    const uint32_t nb = n / QK4_0;
    const uint8x16_t mask_low = vdupq_n_u8(0x0F);
    const int8x16_t offset_m8 = vdupq_n_s8(-8);
    for (uint32_t b = 0; b < nb; ++b) {
        const float32x4_t vd = vdupq_n_f32(fp16_to_fp32(src[b].d));
        const uint8x16_t packed = vld1q_u8(src[b].qs);
        const int8x16_t lo = vaddq_s8(vreinterpretq_s8_u8(vandq_u8(packed, mask_low)), offset_m8);
        const int8x16_t hi = vaddq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), offset_m8);

        const int16x8_t lo0 = vmovl_s8(vget_low_s8(lo));
        const int16x8_t lo1 = vmovl_s8(vget_high_s8(lo));
        const int16x8_t hi0 = vmovl_s8(vget_low_s8(hi));
        const int16x8_t hi1 = vmovl_s8(vget_high_s8(hi));

        float* out = dst + b * QK4_0;
        vst1q_f32(out + 0,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo0))),  vd));
        vst1q_f32(out + 4,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo0))), vd));
        vst1q_f32(out + 8,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo1))),  vd));
        vst1q_f32(out + 12, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo1))), vd));
        vst1q_f32(out + 16, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi0))),  vd));
        vst1q_f32(out + 20, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi0))), vd));
        vst1q_f32(out + 24, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi1))),  vd));
        vst1q_f32(out + 28, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi1))), vd));
    }
}

inline void dequantize_row_q8_0_neon(const BlockQ8_0* __restrict src, float* __restrict dst, uint32_t n) noexcept {
    const uint32_t nb = n / QK8_0;
    for (uint32_t b = 0; b < nb; ++b) {
        const float32x4_t vd = vdupq_n_f32(fp16_to_fp32(src[b].d));
        const int8x16_t q0 = vld1q_s8(src[b].qs);
        const int8x16_t q1 = vld1q_s8(src[b].qs + 16);
        const int16x8_t s0 = vmovl_s8(vget_low_s8(q0));
        const int16x8_t s1 = vmovl_s8(vget_high_s8(q0));
        const int16x8_t s2 = vmovl_s8(vget_low_s8(q1));
        const int16x8_t s3 = vmovl_s8(vget_high_s8(q1));
        float* out = dst + b * QK8_0;
        vst1q_f32(out + 0,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0))),  vd));
        vst1q_f32(out + 4,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0))), vd));
        vst1q_f32(out + 8,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1))),  vd));
        vst1q_f32(out + 12, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1))), vd));
        vst1q_f32(out + 16, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s2))),  vd));
        vst1q_f32(out + 20, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s2))), vd));
        vst1q_f32(out + 24, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s3))),  vd));
        vst1q_f32(out + 28, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s3))), vd));
    }
}

inline void dequantize_row_any(TensorType w_type, const uint8_t* src, float* dst, uint32_t in_dim) noexcept {
    switch (w_type) {
        case TensorType::BF16: dequantize_row_bf16_neon(reinterpret_cast<const uint16_t*>(src), dst, in_dim); break;
        case TensorType::F16:  dequantize_row_f16_neon(reinterpret_cast<const uint16_t*>(src), dst, in_dim); break;
        case TensorType::Q4_0: dequantize_row_q4_0_neon(reinterpret_cast<const BlockQ4_0*>(src), dst, in_dim); break;
        case TensorType::Q4_1: dequantize_row_q4_1(reinterpret_cast<const BlockQ4_1*>(src), dst, in_dim); break;
        case TensorType::Q5_0: dequantize_row_q5_0(reinterpret_cast<const BlockQ5_0*>(src), dst, in_dim); break;
        case TensorType::Q5_1: dequantize_row_q5_1(reinterpret_cast<const BlockQ5_1*>(src), dst, in_dim); break;
        case TensorType::Q8_0: dequantize_row_q8_0_neon(reinterpret_cast<const BlockQ8_0*>(src), dst, in_dim); break;
        case TensorType::Q2_K: dequantize_row_q2_K(reinterpret_cast<const BlockQ2_K*>(src), dst, in_dim); break;
        case TensorType::Q3_K: dequantize_row_q3_K(reinterpret_cast<const BlockQ3_K*>(src), dst, in_dim); break;
        case TensorType::Q4_K: dequantize_row_q4_K(reinterpret_cast<const BlockQ4_K*>(src), dst, in_dim); break;
        case TensorType::Q5_K:   dequantize_row_q5_K(reinterpret_cast<const BlockQ5_K*>(src), dst, in_dim); break;
        case TensorType::Q6_K:   dequantize_row_q6_K(reinterpret_cast<const BlockQ6_K*>(src), dst, in_dim); break;
        case TensorType::IQ4_NL: dequantize_row_iq4_nl(reinterpret_cast<const BlockIQ4_NL*>(src), dst, in_dim); break;
        case TensorType::IQ4_XS: dequantize_row_iq4_xs(reinterpret_cast<const BlockIQ4_XS*>(src), dst, in_dim); break;
        case TensorType::I8: {
            const auto* s8 = reinterpret_cast<const int8_t*>(src);
            for (uint32_t i = 0; i < in_dim; ++i) dst[i] = static_cast<float>(s8[i]);
            break;
        }
        case TensorType::F32:    std::memcpy(dst, src, in_dim * sizeof(float)); break;
    }
}

// Fast Arm64 NEON dot-product micro-kernels for Q4_1 / Q5_0 / Q5_K x Q8_0 activations
inline float dot_q4_1_q8_0_neon(
    const BlockQ4_1* __restrict w,
    const BlockQ8_0* __restrict x,
    const float* __restrict xd,
    const float* __restrict xds,
    uint32_t nb
) noexcept {
    const uint8x16_t mask_low = vdupq_n_u8(0x0F);
    float acc = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8x16_t packed = vld1q_u8(w[b].qs);
        const int8x16_t w_lo = vreinterpretq_s8_u8(vandq_u8(packed, mask_low));
        const int8x16_t w_hi = vreinterpretq_s8_u8(vshrq_n_u8(packed, 4));
#if defined(__ARM_FEATURE_DOTPROD)
        const int32x4_t isum = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w_lo, vld1q_s8(x[b].qs)), w_hi, vld1q_s8(x[b].qs + 16));
        const int32_t dot = vaddvq_s32(isum);
#else
        int16x8_t p = vmull_s8(vget_low_s8(w_lo), vld1_s8(x[b].qs));
        p = vmlal_s8(p, vget_high_s8(w_lo), vld1_s8(x[b].qs + 8));
        p = vmlal_s8(p, vget_low_s8(w_hi), vld1_s8(x[b].qs + 16));
        p = vmlal_s8(p, vget_high_s8(w_hi), vld1_s8(x[b].qs + 24));
        const int32_t dot = vaddlvq_s16(p);
#endif
        acc += fp16_to_fp32(w[b].d) * xd[b] * static_cast<float>(dot) + fp16_to_fp32(w[b].m) * xds[b];
    }
    return acc;
}

inline float dot_q5_0_q8_0_neon(
    const BlockQ5_0* __restrict w,
    const BlockQ8_0* __restrict x,
    const float* __restrict xd,
    uint32_t nb
) noexcept {
    float acc = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        uint32_t qh = 0;
        std::memcpy(&qh, w[b].qh, sizeof(qh));
        int8_t wlo_arr[16], whi_arr[16];
        for (int j = 0; j < 16; ++j) {
            const uint8_t xh0 = static_cast<uint8_t>(((qh >> j) << 4) & 0x10u);
            const uint8_t xh1 = static_cast<uint8_t>((qh >> (j + 12)) & 0x10u);
            wlo_arr[j] = static_cast<int8_t>(static_cast<int32_t>((w[b].qs[j] & 0x0Fu) | xh0) - 16);
            whi_arr[j] = static_cast<int8_t>(static_cast<int32_t>((w[b].qs[j] >> 4)    | xh1) - 16);
        }
#if defined(__ARM_FEATURE_DOTPROD)
        const int32x4_t isum = vdotq_s32(
            vdotq_s32(vdupq_n_s32(0), vld1q_s8(wlo_arr), vld1q_s8(x[b].qs)),
            vld1q_s8(whi_arr), vld1q_s8(x[b].qs + 16));
        const int32_t dot = vaddvq_s32(isum);
#else
        int32_t dot = 0;
        for (int j = 0; j < 16; ++j) dot += int32_t(wlo_arr[j]) * x[b].qs[j] + int32_t(whi_arr[j]) * x[b].qs[j + 16];
#endif
        acc += fp16_to_fp32(w[b].d) * xd[b] * static_cast<float>(dot);
    }
    return acc;
}

inline float dot_q5_1_q8_0_neon(
    const BlockQ5_1* __restrict w,
    const BlockQ8_0* __restrict x,
    const float* __restrict xd,
    const float* __restrict xds,
    uint32_t nb
) noexcept {
    float acc = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        uint32_t qh = 0;
        std::memcpy(&qh, w[b].qh, sizeof(qh));
        int8_t wlo_arr[16], whi_arr[16];
        for (int j = 0; j < 16; ++j) {
            const uint8_t xh0 = static_cast<uint8_t>(((qh >> j) << 4) & 0x10u);
            const uint8_t xh1 = static_cast<uint8_t>((qh >> (j + 12)) & 0x10u);
            wlo_arr[j] = static_cast<int8_t>((w[b].qs[j] & 0x0Fu) | xh0);
            whi_arr[j] = static_cast<int8_t>((w[b].qs[j] >> 4)    | xh1);
        }
#if defined(__ARM_FEATURE_DOTPROD)
        const int32x4_t isum = vdotq_s32(
            vdotq_s32(vdupq_n_s32(0), vld1q_s8(wlo_arr), vld1q_s8(x[b].qs)),
            vld1q_s8(whi_arr), vld1q_s8(x[b].qs + 16));
        const int32_t dot = vaddvq_s32(isum);
#else
        int32_t dot = 0;
        for (int j = 0; j < 16; ++j) dot += int32_t(wlo_arr[j]) * x[b].qs[j] + int32_t(whi_arr[j]) * x[b].qs[j + 16];
#endif
        acc += fp16_to_fp32(w[b].d) * xd[b] * static_cast<float>(dot) + fp16_to_fp32(w[b].m) * xds[b];
    }
    return acc;
}

inline float dot_q5_k_q8_0_neon(
    const BlockQ5_K* __restrict w,
    const BlockQ8_0* __restrict x,
    const float* __restrict xd,
    const float* __restrict xds,
    uint32_t nb256
) noexcept {
    float total = 0.0f;
    for (uint32_t b = 0; b < nb256; ++b) {
        const BlockQ5_K& blk = w[b];
        const BlockQ8_0* xb = x + static_cast<size_t>(b) * 8;
        const float* xdb    = xd + static_cast<size_t>(b) * 8;
        const float* xdsb   = xds + static_cast<size_t>(b) * 8;
        const uint8_t* ql   = blk.qs;
        const uint8_t* qh   = blk.qh;
        float sum_d = 0.0f, sum_m = 0.0f;
        uint8_t u1 = 1, u2 = 2;
        for (int grp = 0; grp < 4; ++grp) {
            const int is = grp * 2;
            uint8_t sc0, m0, sc1, m1;
            unpack_q4_k_scale_min(is + 0, blk.scales, sc0, m0);
            unpack_q4_k_scale_min(is + 1, blk.scales, sc1, m1);
            int8_t w0[32], w1[32];
            for (int l = 0; l < 32; ++l) {
                w0[l] = static_cast<int8_t>((ql[l] & 0x0F) + ((qh[l] & u1) ? 16 : 0));
                w1[l] = static_cast<int8_t>((ql[l] >> 4)   + ((qh[l] & u2) ? 16 : 0));
            }
#if defined(__ARM_FEATURE_DOTPROD)
            const int32_t dlo = vaddvq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w0), vld1q_s8(xb[is + 0].qs)), vld1q_s8(w0 + 16), vld1q_s8(xb[is + 0].qs + 16)));
            const int32_t dhi = vaddvq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w1), vld1q_s8(xb[is + 1].qs)), vld1q_s8(w1 + 16), vld1q_s8(xb[is + 1].qs + 16)));
#else
            int32_t dlo = 0, dhi = 0;
            for (int l = 0; l < 32; ++l) { dlo += int32_t(w0[l]) * xb[is + 0].qs[l]; dhi += int32_t(w1[l]) * xb[is + 1].qs[l]; }
#endif
            sum_d += static_cast<float>(sc0) * xdb[is + 0] * static_cast<float>(dlo)
                   + static_cast<float>(sc1) * xdb[is + 1] * static_cast<float>(dhi);
            sum_m += static_cast<float>(m0) * xdsb[is + 0]
                   + static_cast<float>(m1) * xdsb[is + 1];
            ql += 32;
            u1 <<= 2;
            u2 <<= 2;
        }
        total += fp16_to_fp32(blk.d) * sum_d - fp16_to_fp32(blk.dmin) * sum_m;
    }
    return total;
}

// Arm64 integer dot-product micro-kernel: Q8_0 weights x Q8_0 quantized activations (1 row)
inline float dot_q8_0_q8_0_neon(const BlockQ8_0* __restrict w, const BlockQ8_0* __restrict x, const float* __restrict xd, uint32_t nb) noexcept {
    float32x4_t acc_f = vdupq_n_f32(0.0f);
    uint32_t b = 0;
#if defined(__ARM_FEATURE_DOTPROD)
    for (; b + 3 < nb; b += 4) {
        int32x4_t isum0 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(w[b + 0].qs), vld1q_s8(x[b + 0].qs));
        isum0 = vdotq_s32(isum0, vld1q_s8(w[b + 0].qs + 16), vld1q_s8(x[b + 0].qs + 16));
        int32x4_t isum1 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(w[b + 1].qs), vld1q_s8(x[b + 1].qs));
        isum1 = vdotq_s32(isum1, vld1q_s8(w[b + 1].qs + 16), vld1q_s8(x[b + 1].qs + 16));
        int32x4_t isum2 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(w[b + 2].qs), vld1q_s8(x[b + 2].qs));
        isum2 = vdotq_s32(isum2, vld1q_s8(w[b + 2].qs + 16), vld1q_s8(x[b + 2].qs + 16));
        int32x4_t isum3 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(w[b + 3].qs), vld1q_s8(x[b + 3].qs));
        isum3 = vdotq_s32(isum3, vld1q_s8(w[b + 3].qs + 16), vld1q_s8(x[b + 3].qs + 16));

        const float s0 = fp16_to_fp32(w[b + 0].d) * (xd ? xd[b + 0] : fp16_to_fp32(x[b + 0].d));
        const float s1 = fp16_to_fp32(w[b + 1].d) * (xd ? xd[b + 1] : fp16_to_fp32(x[b + 1].d));
        const float s2 = fp16_to_fp32(w[b + 2].d) * (xd ? xd[b + 2] : fp16_to_fp32(x[b + 2].d));
        const float s3 = fp16_to_fp32(w[b + 3].d) * (xd ? xd[b + 3] : fp16_to_fp32(x[b + 3].d));

        const float sums[4] = {
            static_cast<float>(vaddvq_s32(isum0)) * s0,
            static_cast<float>(vaddvq_s32(isum1)) * s1,
            static_cast<float>(vaddvq_s32(isum2)) * s2,
            static_cast<float>(vaddvq_s32(isum3)) * s3,
        };
        acc_f = vaddq_f32(acc_f, vld1q_f32(sums));
    }
#endif
    float tail = vaddvq_f32(acc_f);
    for (; b < nb; ++b) {
        const float sx = xd ? xd[b] : fp16_to_fp32(x[b].d);
#if defined(__ARM_FEATURE_DOTPROD)
        int32x4_t isum = vdotq_s32(vdupq_n_s32(0), vld1q_s8(w[b].qs), vld1q_s8(x[b].qs));
        isum = vdotq_s32(isum, vld1q_s8(w[b].qs + 16), vld1q_s8(x[b].qs + 16));
        tail += static_cast<float>(vaddvq_s32(isum)) * (fp16_to_fp32(w[b].d) * sx);
#else
        int32_t isum = 0;
        for (int j = 0; j < 32; ++j) isum += static_cast<int32_t>(w[b].qs[j]) * x[b].qs[j];
        tail += static_cast<float>(isum) * (fp16_to_fp32(w[b].d) * sx);
#endif
    }
    return tail;
}

// 2-row Q8_0 x Q8_0 matvec: loads activation vector x once for two weight rows
inline void dot_q8_0_q8_0_2r_neon(
    const BlockQ8_0* __restrict w0,
    const BlockQ8_0* __restrict w1,
    const BlockQ8_0* __restrict x,
    const float* __restrict xd,
    uint32_t nb,
    float& out0,
    float& out1
) noexcept {
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        const int8x16_t x0 = vld1q_s8(x[b].qs);
        const int8x16_t x1 = vld1q_s8(x[b].qs + 16);
        const float sxb = xd[b];
#if defined(__ARM_FEATURE_DOTPROD)
        int32x4_t i0 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(w0[b].qs), x0);
        i0 = vdotq_s32(i0, vld1q_s8(w0[b].qs + 16), x1);
        int32x4_t i1 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(w1[b].qs), x0);
        i1 = vdotq_s32(i1, vld1q_s8(w1[b].qs + 16), x1);
        acc0 += static_cast<float>(vaddvq_s32(i0)) * (fp16_to_fp32(w0[b].d) * sxb);
        acc1 += static_cast<float>(vaddvq_s32(i1)) * (fp16_to_fp32(w1[b].d) * sxb);
#else
        (void)x0; (void)x1;
        int32_t i0 = 0, i1 = 0;
        for (int j = 0; j < 32; ++j) { i0 += int32_t(w0[b].qs[j]) * x[b].qs[j]; i1 += int32_t(w1[b].qs[j]) * x[b].qs[j]; }
        acc0 += static_cast<float>(i0) * (fp16_to_fp32(w0[b].d) * sxb);
        acc1 += static_cast<float>(i1) * (fp16_to_fp32(w1[b].d) * sxb);
#endif
    }
    out0 = acc0;
    out1 = acc1;
}

// 4-row Q8_0 x Q8_0 matvec: loads activation vector x once for four weight rows + vectorized vpaddq_s32 reduction
inline void dot_q8_0_q8_0_4r_neon(
    const BlockQ8_0* __restrict w0,
    const BlockQ8_0* __restrict w1,
    const BlockQ8_0* __restrict w2,
    const BlockQ8_0* __restrict w3,
    const BlockQ8_0* __restrict x,
    const float* __restrict xd,
    uint32_t nb,
    float& out0,
    float& out1,
    float& out2,
    float& out3
) noexcept {
#if defined(__ARM_FEATURE_DOTPROD)
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (uint32_t b = 0; b < nb; ++b) {
        const int8x16_t x0 = vld1q_s8(x[b].qs);
        const int8x16_t x1 = vld1q_s8(x[b].qs + 16);
        const int32x4_t i0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w0[b].qs), x0), vld1q_s8(w0[b].qs + 16), x1);
        const int32x4_t i1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w1[b].qs), x0), vld1q_s8(w1[b].qs + 16), x1);
        const int32x4_t i2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w2[b].qs), x0), vld1q_s8(w2[b].qs + 16), x1);
        const int32x4_t i3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w3[b].qs), x0), vld1q_s8(w3[b].qs + 16), x1);
        const int32x4_t sum4 = vpaddq_s32(vpaddq_s32(i0, i1), vpaddq_s32(i2, i3));
        const float wd_arr[4] = {
            fp16_to_fp32(w0[b].d), fp16_to_fp32(w1[b].d), fp16_to_fp32(w2[b].d), fp16_to_fp32(w3[b].d)
        };
        acc = vfmaq_f32(acc, vcvtq_f32_s32(sum4), vmulq_f32(vld1q_f32(wd_arr), vdupq_n_f32(xd[b])));
    }
    float res[4];
    vst1q_f32(res, acc);
    out0 = res[0]; out1 = res[1]; out2 = res[2]; out3 = res[3];
#else
    dot_q8_0_q8_0_2r_neon(w0, w1, x, xd, nb, out0, out1);
    dot_q8_0_q8_0_2r_neon(w2, w3, x, xd, nb, out2, out3);
#endif
}

// 4-activation-row M-tiled Q8_0 x Q8_0 GEMM micro-kernel (vectorized vpaddq_s32 + float32x4_t FMA!)
inline void dot_q8_0_q8_0_4m_neon(
    const BlockQ8_0* __restrict w,
    const BlockQ8_0* __restrict x0,
    const BlockQ8_0* __restrict x1,
    const BlockQ8_0* __restrict x2,
    const BlockQ8_0* __restrict x3,
    const float* __restrict xd0,
    const float* __restrict xd1,
    const float* __restrict xd2,
    const float* __restrict xd3,
    uint32_t nb,
    float out[4]
) noexcept {
#if defined(__ARM_FEATURE_DOTPROD)
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (uint32_t b = 0; b < nb; ++b) {
        const float wd = fp16_to_fp32(w[b].d);
        const int8x16_t wlo = vld1q_s8(w[b].qs);
        const int8x16_t whi = vld1q_s8(w[b].qs + 16);
        const int32x4_t i0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), wlo, vld1q_s8(x0[b].qs)), whi, vld1q_s8(x0[b].qs + 16));
        const int32x4_t i1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), wlo, vld1q_s8(x1[b].qs)), whi, vld1q_s8(x1[b].qs + 16));
        const int32x4_t i2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), wlo, vld1q_s8(x2[b].qs)), whi, vld1q_s8(x2[b].qs + 16));
        const int32x4_t i3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), wlo, vld1q_s8(x3[b].qs)), whi, vld1q_s8(x3[b].qs + 16));
        const int32x4_t sum4 = vpaddq_s32(vpaddq_s32(i0, i1), vpaddq_s32(i2, i3));
        const float xd_arr[4] = { xd0[b], xd1[b], xd2[b], xd3[b] };
        acc = vfmaq_f32(acc, vcvtq_f32_s32(sum4), vmulq_f32(vld1q_f32(xd_arr), vdupq_n_f32(wd)));
    }
    vst1q_f32(out, acc);
#else
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        const float wd = fp16_to_fp32(w[b].d);
        int32_t i0 = 0, i1 = 0, i2 = 0, i3 = 0;
        for (int j = 0; j < 32; ++j) {
            const int32_t wv = w[b].qs[j];
            i0 += wv * x0[b].qs[j]; i1 += wv * x1[b].qs[j]; i2 += wv * x2[b].qs[j]; i3 += wv * x3[b].qs[j];
        }
        a0 += static_cast<float>(i0) * (wd * xd0[b]);
        a1 += static_cast<float>(i1) * (wd * xd1[b]);
        a2 += static_cast<float>(i2) * (wd * xd2[b]);
        a3 += static_cast<float>(i3) * (wd * xd3[b]);
    }
    out[0] = a0; out[1] = a1; out[2] = a2; out[3] = a3;
#endif
}

// Arm64 integer dot-product micro-kernel: Q4_0 weights x Q8_0 quantized activations (1 row)
inline float dot_q4_0_q8_0_neon(const BlockQ4_0* __restrict w, const BlockQ8_0* __restrict x, const float* __restrict xd, uint32_t nb) noexcept {
    const uint8x16_t mask_low = vdupq_n_u8(0x0F);
    const int8x16_t offset_m8 = vdupq_n_s8(-8);
    float acc = 0.0f;

    for (uint32_t b = 0; b < nb; ++b) {
        const uint8x16_t packed = vld1q_u8(w[b].qs);
        const int8x16_t w_lo = vaddq_s8(vreinterpretq_s8_u8(vandq_u8(packed, mask_low)), offset_m8);
        const int8x16_t w_hi = vaddq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), offset_m8);
        const float sx = xd ? xd[b] : fp16_to_fp32(x[b].d);
#if defined(__ARM_FEATURE_DOTPROD)
        int32x4_t isum = vdotq_s32(vdupq_n_s32(0), w_lo, vld1q_s8(x[b].qs));
        isum = vdotq_s32(isum, w_hi, vld1q_s8(x[b].qs + 16));
        acc += static_cast<float>(vaddvq_s32(isum)) * (fp16_to_fp32(w[b].d) * sx);
#else
        int16x8_t p0 = vmull_s8(vget_low_s8(w_lo), vld1_s8(x[b].qs));
        p0 = vmlal_s8(p0, vget_high_s8(w_lo), vld1_s8(x[b].qs + 8));
        p0 = vmlal_s8(p0, vget_low_s8(w_hi), vld1_s8(x[b].qs + 16));
        p0 = vmlal_s8(p0, vget_high_s8(w_hi), vld1_s8(x[b].qs + 24));
        acc += static_cast<float>(vaddlvq_s16(p0)) * (fp16_to_fp32(w[b].d) * sx);
#endif
    }
    return acc;
}

// 2-row Q4_0 x Q8_0 matvec: loads x once for two weight rows
inline void dot_q4_0_q8_0_2r_neon(
    const BlockQ4_0* __restrict w0,
    const BlockQ4_0* __restrict w1,
    const BlockQ8_0* __restrict x,
    const float* __restrict xd,
    uint32_t nb,
    float& out0,
    float& out1
) noexcept {
    const uint8x16_t mask_low = vdupq_n_u8(0x0F);
    const int8x16_t offset_m8 = vdupq_n_s8(-8);
    float acc0 = 0.0f, acc1 = 0.0f;

    for (uint32_t b = 0; b < nb; ++b) {
        const int8x16_t x_lo = vld1q_s8(x[b].qs);
        const int8x16_t x_hi = vld1q_s8(x[b].qs + 16);
        const float sxb = xd[b];

        const uint8x16_t p0 = vld1q_u8(w0[b].qs);
        const int8x16_t w0_lo = vaddq_s8(vreinterpretq_s8_u8(vandq_u8(p0, mask_low)), offset_m8);
        const int8x16_t w0_hi = vaddq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p0, 4)), offset_m8);

        const uint8x16_t p1 = vld1q_u8(w1[b].qs);
        const int8x16_t w1_lo = vaddq_s8(vreinterpretq_s8_u8(vandq_u8(p1, mask_low)), offset_m8);
        const int8x16_t w1_hi = vaddq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p1, 4)), offset_m8);
#if defined(__ARM_FEATURE_DOTPROD)
        int32x4_t i0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0_lo, x_lo), w0_hi, x_hi);
        int32x4_t i1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w1_lo, x_lo), w1_hi, x_hi);
        acc0 += static_cast<float>(vaddvq_s32(i0)) * (fp16_to_fp32(w0[b].d) * sxb);
        acc1 += static_cast<float>(vaddvq_s32(i1)) * (fp16_to_fp32(w1[b].d) * sxb);
#else
        int16x8_t q0 = vmull_s8(vget_low_s8(w0_lo), vget_low_s8(x_lo));
        q0 = vmlal_s8(q0, vget_high_s8(w0_lo), vget_high_s8(x_lo));
        q0 = vmlal_s8(q0, vget_low_s8(w0_hi), vget_low_s8(x_hi));
        q0 = vmlal_s8(q0, vget_high_s8(w0_hi), vget_high_s8(x_hi));
        int16x8_t q1 = vmull_s8(vget_low_s8(w1_lo), vget_low_s8(x_lo));
        q1 = vmlal_s8(q1, vget_high_s8(w1_lo), vget_high_s8(x_lo));
        q1 = vmlal_s8(q1, vget_low_s8(w1_hi), vget_low_s8(x_hi));
        q1 = vmlal_s8(q1, vget_high_s8(w1_hi), vget_high_s8(x_hi));
        acc0 += static_cast<float>(vaddlvq_s16(q0)) * (fp16_to_fp32(w0[b].d) * sxb);
        acc1 += static_cast<float>(vaddlvq_s16(q1)) * (fp16_to_fp32(w1[b].d) * sxb);
#endif
    }
    out0 = acc0;
    out1 = acc1;
}

// 4-row Q4_0 x Q8_0 matvec: loads activation vector x once for four weight rows + vectorized vpaddq_s32 reduction (1.65x faster!)
inline void dot_q4_0_q8_0_4r_neon(
    const BlockQ4_0* __restrict w0,
    const BlockQ4_0* __restrict w1,
    const BlockQ4_0* __restrict w2,
    const BlockQ4_0* __restrict w3,
    const BlockQ8_0* __restrict x,
    const float* __restrict xd,
    uint32_t nb,
    float& out0,
    float& out1,
    float& out2,
    float& out3
) noexcept {
#if defined(__ARM_FEATURE_DOTPROD)
    const uint8x16_t mask_low = vdupq_n_u8(0x0F);
    const int8x16_t offset_m8 = vdupq_n_s8(-8);
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (uint32_t b = 0; b < nb; ++b) {
        const int8x16_t x_lo = vld1q_s8(x[b].qs);
        const int8x16_t x_hi = vld1q_s8(x[b].qs + 16);
        const uint8x16_t p0 = vld1q_u8(w0[b].qs);
        const uint8x16_t p1 = vld1q_u8(w1[b].qs);
        const uint8x16_t p2 = vld1q_u8(w2[b].qs);
        const uint8x16_t p3 = vld1q_u8(w3[b].qs);

        const int32x4_t i0 = vdotq_s32(
            vdotq_s32(vdupq_n_s32(0), vaddq_s8(vreinterpretq_s8_u8(vandq_u8(p0, mask_low)), offset_m8), x_lo),
            vaddq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p0, 4)), offset_m8), x_hi);
        const int32x4_t i1 = vdotq_s32(
            vdotq_s32(vdupq_n_s32(0), vaddq_s8(vreinterpretq_s8_u8(vandq_u8(p1, mask_low)), offset_m8), x_lo),
            vaddq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p1, 4)), offset_m8), x_hi);
        const int32x4_t i2 = vdotq_s32(
            vdotq_s32(vdupq_n_s32(0), vaddq_s8(vreinterpretq_s8_u8(vandq_u8(p2, mask_low)), offset_m8), x_lo),
            vaddq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p2, 4)), offset_m8), x_hi);
        const int32x4_t i3 = vdotq_s32(
            vdotq_s32(vdupq_n_s32(0), vaddq_s8(vreinterpretq_s8_u8(vandq_u8(p3, mask_low)), offset_m8), x_lo),
            vaddq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p3, 4)), offset_m8), x_hi);

        const int32x4_t sum4 = vpaddq_s32(vpaddq_s32(i0, i1), vpaddq_s32(i2, i3));
        const float wd_arr[4] = {
            fp16_to_fp32(w0[b].d), fp16_to_fp32(w1[b].d), fp16_to_fp32(w2[b].d), fp16_to_fp32(w3[b].d)
        };
        acc = vfmaq_f32(acc, vcvtq_f32_s32(sum4), vmulq_f32(vld1q_f32(wd_arr), vdupq_n_f32(xd[b])));
    }
    float res[4];
    vst1q_f32(res, acc);
    out0 = res[0]; out1 = res[1]; out2 = res[2]; out3 = res[3];
#else
    dot_q4_0_q8_0_2r_neon(w0, w1, x, xd, nb, out0, out1);
    dot_q4_0_q8_0_2r_neon(w2, w3, x, xd, nb, out2, out3);
#endif
}

// 4-activation-row M-tiled Q4_0 x Q8_0 GEMM micro-kernel (vectorized vpaddq_s32 + float32x4_t FMA!)
inline void dot_q4_0_q8_0_4m_neon(
    const BlockQ4_0* __restrict w,
    const BlockQ8_0* __restrict x0,
    const BlockQ8_0* __restrict x1,
    const BlockQ8_0* __restrict x2,
    const BlockQ8_0* __restrict x3,
    const float* __restrict xd0,
    const float* __restrict xd1,
    const float* __restrict xd2,
    const float* __restrict xd3,
    uint32_t nb,
    float out[4]
) noexcept {
    const uint8x16_t mask_low = vdupq_n_u8(0x0F);
    const int8x16_t offset_m8 = vdupq_n_s8(-8);
#if defined(__ARM_FEATURE_DOTPROD)
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (uint32_t b = 0; b < nb; ++b) {
        const float wd = fp16_to_fp32(w[b].d);
        const uint8x16_t packed = vld1q_u8(w[b].qs);
        const int8x16_t w_lo = vaddq_s8(vreinterpretq_s8_u8(vandq_u8(packed, mask_low)), offset_m8);
        const int8x16_t w_hi = vaddq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), offset_m8);
        const int32x4_t i0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w_lo, vld1q_s8(x0[b].qs)), w_hi, vld1q_s8(x0[b].qs + 16));
        const int32x4_t i1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w_lo, vld1q_s8(x1[b].qs)), w_hi, vld1q_s8(x1[b].qs + 16));
        const int32x4_t i2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w_lo, vld1q_s8(x2[b].qs)), w_hi, vld1q_s8(x2[b].qs + 16));
        const int32x4_t i3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w_lo, vld1q_s8(x3[b].qs)), w_hi, vld1q_s8(x3[b].qs + 16));
        const int32x4_t sum4 = vpaddq_s32(vpaddq_s32(i0, i1), vpaddq_s32(i2, i3));
        const float xd_arr[4] = { xd0[b], xd1[b], xd2[b], xd3[b] };
        acc = vfmaq_f32(acc, vcvtq_f32_s32(sum4), vmulq_f32(vld1q_f32(xd_arr), vdupq_n_f32(wd)));
    }
    vst1q_f32(out, acc);
#else
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        const float wd = fp16_to_fp32(w[b].d);
        const uint8x16_t packed = vld1q_u8(w[b].qs);
        const int8x16_t w_lo = vaddq_s8(vreinterpretq_s8_u8(vandq_u8(packed, mask_low)), offset_m8);
        const int8x16_t w_hi = vaddq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), offset_m8);
        auto dot_one = [&](const BlockQ8_0& xb) -> int32_t {
            int16x8_t p = vmull_s8(vget_low_s8(w_lo), vld1_s8(xb.qs));
            p = vmlal_s8(p, vget_high_s8(w_lo), vld1_s8(xb.qs + 8));
            p = vmlal_s8(p, vget_low_s8(w_hi), vld1_s8(xb.qs + 16));
            p = vmlal_s8(p, vget_high_s8(w_hi), vld1_s8(xb.qs + 24));
            return vaddlvq_s16(p);
        };
        a0 += static_cast<float>(dot_one(x0[b])) * (wd * xd0[b]);
        a1 += static_cast<float>(dot_one(x1[b])) * (wd * xd1[b]);
        a2 += static_cast<float>(dot_one(x2[b])) * (wd * xd2[b]);
        a3 += static_cast<float>(dot_one(x3[b])) * (wd * xd3[b]);
    }
    out[0] = a0; out[1] = a1; out[2] = a2; out[3] = a3;
#endif
}

// Arm64 integer dot-product micro-kernel: Q4_K weights x Q8_0 quantized activations (1 row)
// Uses SDOT (vdotq_s32) on unsigned 4-bit nibbles (0..15 fit in signed int8x16_t!) + precomputed x_ds = d*sum(qs).
inline float dot_q4_k_q8_0_neon(
    const BlockQ4_K* __restrict w,
    const BlockQ8_0* __restrict x,
    const float* __restrict xd,
    const float* __restrict xds,
    uint32_t nb256
) noexcept {
    const uint8x16_t mask_low = vdupq_n_u8(0x0F);
    float total = 0.0f;
    for (uint32_t b = 0; b < nb256; ++b) {
        const BlockQ4_K& blk = w[b];
        const BlockQ8_0* xb = x + static_cast<size_t>(b) * 8;
        const float* xdb    = xd + static_cast<size_t>(b) * 8;
        const float* xdsb   = xds + static_cast<size_t>(b) * 8;
        const uint8_t* q = blk.qs;
        float sum_d = 0.0f;
        float sum_m = 0.0f;
        for (int grp = 0; grp < 4; ++grp) {
            const int is = grp * 2;
            uint8_t sc0, m0, sc1, m1;
            unpack_q4_k_scale_min(is + 0, blk.scales, sc0, m0);
            unpack_q4_k_scale_min(is + 1, blk.scales, sc1, m1);

            const uint8x16_t p0 = vld1q_u8(q);
            const uint8x16_t p1 = vld1q_u8(q + 16);
            const int8x16_t qlo0 = vreinterpretq_s8_u8(vandq_u8(p0, mask_low));
            const int8x16_t qlo1 = vreinterpretq_s8_u8(vandq_u8(p1, mask_low));
            const int8x16_t qhi0 = vreinterpretq_s8_u8(vshrq_n_u8(p0, 4));
            const int8x16_t qhi1 = vreinterpretq_s8_u8(vshrq_n_u8(p1, 4));

            const BlockQ8_0& x0 = xb[is + 0];
            const BlockQ8_0& x1 = xb[is + 1];
#if defined(__ARM_FEATURE_DOTPROD)
            const int32x4_t ilo = vdotq_s32(vdotq_s32(vdupq_n_s32(0), qlo0, vld1q_s8(x0.qs)), qlo1, vld1q_s8(x0.qs + 16));
            const int32x4_t ihi = vdotq_s32(vdotq_s32(vdupq_n_s32(0), qhi0, vld1q_s8(x1.qs)), qhi1, vld1q_s8(x1.qs + 16));
            const int32_t dlo = vaddvq_s32(ilo);
            const int32_t dhi = vaddvq_s32(ihi);
#else
            auto dot32 = [](int8x16_t a0, int8x16_t a1, const int8_t* xp) -> int32_t {
                int16x8_t s = vmull_s8(vget_low_s8(a0), vld1_s8(xp));
                s = vmlal_s8(s, vget_high_s8(a0), vld1_s8(xp + 8));
                s = vmlal_s8(s, vget_low_s8(a1), vld1_s8(xp + 16));
                s = vmlal_s8(s, vget_high_s8(a1), vld1_s8(xp + 24));
                return vaddlvq_s16(s);
            };
            const int32_t dlo = dot32(qlo0, qlo1, x0.qs);
            const int32_t dhi = dot32(qhi0, qhi1, x1.qs);
#endif
            sum_d += static_cast<float>(sc0) * xdb[is + 0] * static_cast<float>(dlo)
                   + static_cast<float>(sc1) * xdb[is + 1] * static_cast<float>(dhi);
            sum_m += static_cast<float>(m0) * xdsb[is + 0]
                   + static_cast<float>(m1) * xdsb[is + 1];
            q += 32;
        }
        total += fp16_to_fp32(blk.d) * sum_d - fp16_to_fp32(blk.dmin) * sum_m;
    }
    return total;
}

// 2-row Q4_K x Q8_0 matvec: loads activation x once for two weight rows + vectorized vpaddq_s32
inline void dot_q4_k_q8_0_2r_neon(
    const BlockQ4_K* __restrict w0,
    const BlockQ4_K* __restrict w1,
    const BlockQ8_0* __restrict x,
    const float* __restrict xd,
    const float* __restrict xds,
    uint32_t nb256,
    float& out0,
    float& out1
) noexcept {
    const uint8x16_t mask_low = vdupq_n_u8(0x0F);
    float tot0 = 0.0f, tot1 = 0.0f;
    for (uint32_t b = 0; b < nb256; ++b) {
        const BlockQ4_K& b0 = w0[b];
        const BlockQ4_K& b1 = w1[b];
        const BlockQ8_0* xb = x + static_cast<size_t>(b) * 8;
        const float* xdb    = xd + static_cast<size_t>(b) * 8;
        const float* xdsb   = xds + static_cast<size_t>(b) * 8;
        const uint8_t* q0 = b0.qs;
        const uint8_t* q1 = b1.qs;
        float sd0 = 0.0f, sm0 = 0.0f;
        float sd1 = 0.0f, sm1 = 0.0f;
        for (int grp = 0; grp < 4; ++grp) {
            const int is = grp * 2;
            uint8_t a_sc0, a_m0, a_sc1, a_m1;
            uint8_t b_sc0, b_m0, b_sc1, b_m1;
            unpack_q4_k_scale_min(is + 0, b0.scales, a_sc0, a_m0);
            unpack_q4_k_scale_min(is + 1, b0.scales, a_sc1, a_m1);
            unpack_q4_k_scale_min(is + 0, b1.scales, b_sc0, b_m0);
            unpack_q4_k_scale_min(is + 1, b1.scales, b_sc1, b_m1);

            const int8x16_t x0a = vld1q_s8(xb[is + 0].qs);
            const int8x16_t x0b = vld1q_s8(xb[is + 0].qs + 16);
            const int8x16_t x1a = vld1q_s8(xb[is + 1].qs);
            const int8x16_t x1b = vld1q_s8(xb[is + 1].qs + 16);

            const uint8x16_t ap0 = vld1q_u8(q0),     ap1 = vld1q_u8(q0 + 16);
            const uint8x16_t bp0 = vld1q_u8(q1),     bp1 = vld1q_u8(q1 + 16);
            const int8x16_t alo0 = vreinterpretq_s8_u8(vandq_u8(ap0, mask_low));
            const int8x16_t alo1 = vreinterpretq_s8_u8(vandq_u8(ap1, mask_low));
            const int8x16_t ahi0 = vreinterpretq_s8_u8(vshrq_n_u8(ap0, 4));
            const int8x16_t ahi1 = vreinterpretq_s8_u8(vshrq_n_u8(ap1, 4));
            const int8x16_t blo0 = vreinterpretq_s8_u8(vandq_u8(bp0, mask_low));
            const int8x16_t blo1 = vreinterpretq_s8_u8(vandq_u8(bp1, mask_low));
            const int8x16_t bhi0 = vreinterpretq_s8_u8(vshrq_n_u8(bp0, 4));
            const int8x16_t bhi1 = vreinterpretq_s8_u8(vshrq_n_u8(bp1, 4));

#if defined(__ARM_FEATURE_DOTPROD)
            const int32x4_t ia_lo = vdotq_s32(vdotq_s32(vdupq_n_s32(0), alo0, x0a), alo1, x0b);
            const int32x4_t ia_hi = vdotq_s32(vdotq_s32(vdupq_n_s32(0), ahi0, x1a), ahi1, x1b);
            const int32x4_t ib_lo = vdotq_s32(vdotq_s32(vdupq_n_s32(0), blo0, x0a), blo1, x0b);
            const int32x4_t ib_hi = vdotq_s32(vdotq_s32(vdupq_n_s32(0), bhi0, x1a), bhi1, x1b);
            const int32x4_t s4 = vpaddq_s32(vpaddq_s32(ia_lo, ia_hi), vpaddq_s32(ib_lo, ib_hi));
            int32_t sv[4];
            vst1q_s32(sv, s4);
#else
            auto dot32v = [](int8x16_t w0v, int8x16_t w1v, int8x16_t x0v, int8x16_t x1v) -> int32_t {
                int16x8_t s = vmull_s8(vget_low_s8(w0v), vget_low_s8(x0v));
                s = vmlal_s8(s, vget_high_s8(w0v), vget_high_s8(x0v));
                s = vmlal_s8(s, vget_low_s8(w1v), vget_low_s8(x1v));
                s = vmlal_s8(s, vget_high_s8(w1v), vget_high_s8(x1v));
                return vaddlvq_s16(s);
            };
            const int32_t sv[4] = {
                dot32v(alo0, alo1, x0a, x0b), dot32v(ahi0, ahi1, x1a, x1b),
                dot32v(blo0, blo1, x0a, x0b), dot32v(bhi0, bhi1, x1a, x1b),
            };
#endif
            const float xd0 = xdb[is + 0], xd1 = xdb[is + 1];
            const float xs0 = xdsb[is + 0], xs1 = xdsb[is + 1];
            sd0 += static_cast<float>(a_sc0) * xd0 * static_cast<float>(sv[0])
                 + static_cast<float>(a_sc1) * xd1 * static_cast<float>(sv[1]);
            sm0 += static_cast<float>(a_m0) * xs0 + static_cast<float>(a_m1) * xs1;
            sd1 += static_cast<float>(b_sc0) * xd0 * static_cast<float>(sv[2])
                 + static_cast<float>(b_sc1) * xd1 * static_cast<float>(sv[3]);
            sm1 += static_cast<float>(b_m0) * xs0 + static_cast<float>(b_m1) * xs1;
            q0 += 32; q1 += 32;
        }
        tot0 += fp16_to_fp32(b0.d) * sd0 - fp16_to_fp32(b0.dmin) * sm0;
        tot1 += fp16_to_fp32(b1.d) * sd1 - fp16_to_fp32(b1.dmin) * sm1;
    }
    out0 = tot0;
    out1 = tot1;
}

// 4-activation-row M-tiled Q4_K x Q8_0 GEMM micro-kernel (unpacks 4-bit weights once for 4 tokens)
inline void dot_q4_k_q8_0_4m_neon(
    const BlockQ4_K* __restrict w,
    const BlockQ8_0* __restrict x0,
    const BlockQ8_0* __restrict x1,
    const BlockQ8_0* __restrict x2,
    const BlockQ8_0* __restrict x3,
    const float* __restrict xd0,
    const float* __restrict xd1,
    const float* __restrict xd2,
    const float* __restrict xd3,
    const float* __restrict xds0,
    const float* __restrict xds1,
    const float* __restrict xds2,
    const float* __restrict xds3,
    uint32_t nb256,
    float out[4]
) noexcept {
    const uint8x16_t mask_low = vdupq_n_u8(0x0F);
    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
    for (uint32_t b = 0; b < nb256; ++b) {
        const BlockQ4_K& blk = w[b];
        const size_t off8 = static_cast<size_t>(b) * 8;
        const uint8_t* q = blk.qs;
        float sd0 = 0.0f, sd1 = 0.0f, sd2 = 0.0f, sd3 = 0.0f;
        float sm0 = 0.0f, sm1 = 0.0f, sm2 = 0.0f, sm3 = 0.0f;
        for (int grp = 0; grp < 4; ++grp) {
            const int is = grp * 2;
            uint8_t sc0, m0, sc1, m1;
            unpack_q4_k_scale_min(is + 0, blk.scales, sc0, m0);
            unpack_q4_k_scale_min(is + 1, blk.scales, sc1, m1);

            const uint8x16_t p0 = vld1q_u8(q), p1 = vld1q_u8(q + 16);
            const int8x16_t qlo0 = vreinterpretq_s8_u8(vandq_u8(p0, mask_low));
            const int8x16_t qlo1 = vreinterpretq_s8_u8(vandq_u8(p1, mask_low));
            const int8x16_t qhi0 = vreinterpretq_s8_u8(vshrq_n_u8(p0, 4));
            const int8x16_t qhi1 = vreinterpretq_s8_u8(vshrq_n_u8(p1, 4));
            const size_t i0 = off8 + is + 0, i1 = off8 + is + 1;
            const float fsc0 = static_cast<float>(sc0), fsc1 = static_cast<float>(sc1);
            const float fm0  = static_cast<float>(m0),  fm1  = static_cast<float>(m1);

#if defined(__ARM_FEATURE_DOTPROD)
            auto d32 = [](int8x16_t a0, int8x16_t a1, const int8_t* xp) -> float {
                return static_cast<float>(vaddvq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), a0, vld1q_s8(xp)), a1, vld1q_s8(xp + 16))));
            };
#else
            auto d32 = [](int8x16_t a0, int8x16_t a1, const int8_t* xp) -> float {
                int16x8_t s = vmull_s8(vget_low_s8(a0), vld1_s8(xp));
                s = vmlal_s8(s, vget_high_s8(a0), vld1_s8(xp + 8));
                s = vmlal_s8(s, vget_low_s8(a1), vld1_s8(xp + 16));
                s = vmlal_s8(s, vget_high_s8(a1), vld1_s8(xp + 24));
                return static_cast<float>(vaddlvq_s16(s));
            };
#endif
            sd0 += fsc0 * xd0[i0] * d32(qlo0, qlo1, x0[i0].qs) + fsc1 * xd0[i1] * d32(qhi0, qhi1, x0[i1].qs);
            sd1 += fsc0 * xd1[i0] * d32(qlo0, qlo1, x1[i0].qs) + fsc1 * xd1[i1] * d32(qhi0, qhi1, x1[i1].qs);
            sd2 += fsc0 * xd2[i0] * d32(qlo0, qlo1, x2[i0].qs) + fsc1 * xd2[i1] * d32(qhi0, qhi1, x2[i1].qs);
            sd3 += fsc0 * xd3[i0] * d32(qlo0, qlo1, x3[i0].qs) + fsc1 * xd3[i1] * d32(qhi0, qhi1, x3[i1].qs);
            sm0 += fm0 * xds0[i0] + fm1 * xds0[i1];
            sm1 += fm0 * xds1[i0] + fm1 * xds1[i1];
            sm2 += fm0 * xds2[i0] + fm1 * xds2[i1];
            sm3 += fm0 * xds3[i0] + fm1 * xds3[i1];
            q += 32;
        }
        const float wd = fp16_to_fp32(blk.d), wdm = fp16_to_fp32(blk.dmin);
        t0 += wd * sd0 - wdm * sm0;
        t1 += wd * sd1 - wdm * sm1;
        t2 += wd * sd2 - wdm * sm2;
        t3 += wd * sd3 - wdm * sm3;
    }
    out[0] = t0; out[1] = t1; out[2] = t2; out[3] = t3;
}

inline float dot_f32_f32_neon(const float* __restrict w, const float* __restrict x, uint32_t n) noexcept {
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    uint32_t i = 0;
    for (; i + 7 < n; i += 8) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(w + i),     vld1q_f32(x + i));
        acc1 = vfmaq_f32(acc1, vld1q_f32(w + i + 4), vld1q_f32(x + i + 4));
    }
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < n; ++i) sum += w[i] * x[i];
    return sum;
}

inline float dot_bf16_f32_neon(const uint16_t* __restrict w, const float* __restrict x, uint32_t n) noexcept {
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    uint32_t i = 0;
    for (; i + 7 < n; i += 8) {
        const uint16x8_t h = vld1q_u16(w + i);
        const float32x4_t w0 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(h)), 16));
        const float32x4_t w1 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_high_u16(h)), 16));
        acc0 = vfmaq_f32(acc0, w0, vld1q_f32(x + i));
        acc1 = vfmaq_f32(acc1, w1, vld1q_f32(x + i + 4));
    }
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < n; ++i) sum += bf16_to_fp32(w[i]) * x[i];
    return sum;
}

inline float dot_f16_f32_neon(const uint16_t* __restrict w, const float* __restrict x, uint32_t n) noexcept {
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    uint32_t i = 0;
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    for (; i + 7 < n; i += 8) {
        const float16x8_t h = vld1q_f16(reinterpret_cast<const __fp16*>(w + i));
        acc0 = vfmaq_f32(acc0, vcvt_f32_f16(vget_low_f16(h)),  vld1q_f32(x + i));
        acc1 = vfmaq_f32(acc1, vcvt_f32_f16(vget_high_f16(h)), vld1q_f32(x + i + 4));
    }
#endif
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < n; ++i) sum += fp16_to_fp32(w[i]) * x[i];
    return sum;
}

// Q6_K weights x Q8_0-quantized activations with precomputed FP32 activation scales `xd` (1 row)
inline float dot_q6_k_q8_0_neon(const BlockQ6_K* __restrict w, const BlockQ8_0* __restrict x, const float* __restrict xd, uint32_t nb256) noexcept {
    float total = 0.0f;
    const uint8x16_t m4 = vdupq_n_u8(0x0F);
    const uint8x16_t m3 = vdupq_n_u8(0x03);
    const int8x16_t  k32 = vdupq_n_s8(32);
    for (uint32_t b = 0; b < nb256; ++b) {
        const BlockQ6_K& blk = w[b];
        const BlockQ8_0* xb = x + static_cast<size_t>(b) * 8;
        const float* xdb = xd + static_cast<size_t>(b) * 8;
        float acc = 0.0f;
        for (int half = 0; half < 2; ++half) {
            const uint8_t* ql = blk.ql + half * 64;
            const uint8_t* qh = blk.qh + half * 32;
            const int8_t*  sc = blk.scales + half * 8;
            const int xbase = half * 4;
            for (int l = 0; l < 32; l += 16) {
                const uint8x16_t ql0 = vld1q_u8(ql + l);
                const uint8x16_t ql1 = vld1q_u8(ql + l + 32);
                const uint8x16_t qh0 = vld1q_u8(qh + l);
                const int8x16_t q1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0, m4), vshlq_n_u8(vandq_u8(qh0, m3), 4))), k32);
                const int8x16_t q2 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1, m4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qh0, 2), m3), 4))), k32);
                const int8x16_t q3 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qh0, 4), m3), 4))), k32);
                const int8x16_t q4 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1, 4), vshlq_n_u8(vshrq_n_u8(qh0, 6), 4))), k32);
                const int8x16_t qs[4] = {q1, q2, q3, q4};
                const int sub = l >> 4;
                for (int k = 0; k < 4; ++k) {
                    const int8x16_t xv = vld1q_s8(xb[xbase + k].qs + l);
#if defined(__ARM_FEATURE_DOTPROD)
                    const int32_t isum = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), qs[k], xv));
#else
                    const int16x8_t p0 = vmull_s8(vget_low_s8(qs[k]), vget_low_s8(xv));
                    const int16x8_t p1 = vmull_s8(vget_high_s8(qs[k]), vget_high_s8(xv));
                    const int32_t isum = vaddvq_s32(vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1)));
#endif
                    acc += static_cast<float>(sc[2 * k + sub] * isum) * xdb[xbase + k];
                }
            }
        }
        total += fp16_to_fp32(blk.d) * acc;
    }
    return total;
}

// 2-row Q6_K x Q8_0 matvec: vectorized vpaddq_s32 + vuzp_s16 sub-block scales (critical for MiniCPM-V 4.7 248k LM head!)
inline void dot_q6_k_q8_0_2r_neon(
    const BlockQ6_K* __restrict w0,
    const BlockQ6_K* __restrict w1,
    const BlockQ8_0* __restrict x,
    const float* __restrict xd,
    uint32_t nb256,
    float& out0,
    float& out1
) noexcept {
    float tot0 = 0.0f, tot1 = 0.0f;
    const uint8x16_t m4 = vdupq_n_u8(0x0F);
    const uint8x16_t m3 = vdupq_n_u8(0x03);
    const int8x16_t  k32 = vdupq_n_s8(32);
    for (uint32_t b = 0; b < nb256; ++b) {
        const BlockQ6_K& b0 = w0[b];
        const BlockQ6_K& b1 = w1[b];
        const BlockQ8_0* xb = x + static_cast<size_t>(b) * 8;
        const float* xdb = xd + static_cast<size_t>(b) * 8;
        float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
        for (int half = 0; half < 2; ++half) {
            const uint8_t* ql0p = b0.ql + half * 64;
            const uint8_t* qh0p = b0.qh + half * 32;
            const int8_t*  sc0p = b0.scales + half * 8;
            const uint8_t* ql1p = b1.ql + half * 64;
            const uint8_t* qh1p = b1.qh + half * 32;
            const int8_t*  sc1p = b1.scales + half * 8;
            const int xbase = half * 4;
            const float32x4_t vxd = vld1q_f32(xdb + xbase);
            const int16x8_t sc0_16 = vmovl_s8(vld1_s8(sc0p));
            const int16x8_t sc1_16 = vmovl_s8(vld1_s8(sc1p));
            const int16x4x2_t sc0_uz = vuzp_s16(vget_low_s16(sc0_16), vget_high_s16(sc0_16));
            const int16x4x2_t sc1_uz = vuzp_s16(vget_low_s16(sc1_16), vget_high_s16(sc1_16));
            const int32x4_t sc0_sub[2] = { vmovl_s16(sc0_uz.val[0]), vmovl_s16(sc0_uz.val[1]) };
            const int32x4_t sc1_sub[2] = { vmovl_s16(sc1_uz.val[0]), vmovl_s16(sc1_uz.val[1]) };

            for (int sub = 0; sub < 2; ++sub) {
                const int l = sub * 16;
                const int8x16_t xv0 = vld1q_s8(xb[xbase + 0].qs + l);
                const int8x16_t xv1 = vld1q_s8(xb[xbase + 1].qs + l);
                const int8x16_t xv2 = vld1q_s8(xb[xbase + 2].qs + l);
                const int8x16_t xv3 = vld1q_s8(xb[xbase + 3].qs + l);

                const uint8x16_t a_ql0 = vld1q_u8(ql0p + l), a_ql1 = vld1q_u8(ql0p + l + 32), a_qh = vld1q_u8(qh0p + l);
                const int8x16_t qa0 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(a_ql0, m4), vshlq_n_u8(vandq_u8(a_qh, m3), 4))), k32);
                const int8x16_t qa1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(a_ql1, m4), vshlq_n_u8(vandq_u8(vshrq_n_u8(a_qh, 2), m3), 4))), k32);
                const int8x16_t qa2 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(a_ql0, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(a_qh, 4), m3), 4))), k32);
                const int8x16_t qa3 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(a_ql1, 4), vshlq_n_u8(vshrq_n_u8(a_qh, 6), 4))), k32);

                const uint8x16_t b_ql0 = vld1q_u8(ql1p + l), b_ql1 = vld1q_u8(ql1p + l + 32), b_qh = vld1q_u8(qh1p + l);
                const int8x16_t qb0 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(b_ql0, m4), vshlq_n_u8(vandq_u8(b_qh, m3), 4))), k32);
                const int8x16_t qb1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(b_ql1, m4), vshlq_n_u8(vandq_u8(vshrq_n_u8(b_qh, 2), m3), 4))), k32);
                const int8x16_t qb2 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(b_ql0, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(b_qh, 4), m3), 4))), k32);
                const int8x16_t qb3 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(b_ql1, 4), vshlq_n_u8(vshrq_n_u8(b_qh, 6), 4))), k32);
#if defined(__ARM_FEATURE_DOTPROD)
                const int32x4_t sa = vpaddq_s32(
                    vpaddq_s32(vdotq_s32(vdupq_n_s32(0), qa0, xv0), vdotq_s32(vdupq_n_s32(0), qa1, xv1)),
                    vpaddq_s32(vdotq_s32(vdupq_n_s32(0), qa2, xv2), vdotq_s32(vdupq_n_s32(0), qa3, xv3))
                );
                const int32x4_t sb = vpaddq_s32(
                    vpaddq_s32(vdotq_s32(vdupq_n_s32(0), qb0, xv0), vdotq_s32(vdupq_n_s32(0), qb1, xv1)),
                    vpaddq_s32(vdotq_s32(vdupq_n_s32(0), qb2, xv2), vdotq_s32(vdupq_n_s32(0), qb3, xv3))
                );
#else
                auto dot16 = [](int8x16_t q, int8x16_t v) -> int32x4_t {
                    return vaddq_s32(vpaddlq_s16(vmull_s8(vget_low_s8(q), vget_low_s8(v))),
                                     vpaddlq_s16(vmull_s8(vget_high_s8(q), vget_high_s8(v))));
                };
                const int32x4_t sa = vpaddq_s32(vpaddq_s32(dot16(qa0, xv0), dot16(qa1, xv1)),
                                                vpaddq_s32(dot16(qa2, xv2), dot16(qa3, xv3)));
                const int32x4_t sb = vpaddq_s32(vpaddq_s32(dot16(qb0, xv0), dot16(qb1, xv1)),
                                                vpaddq_s32(dot16(qb2, xv2), dot16(qb3, xv3)));
#endif
                acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vmulq_s32(sa, sc0_sub[sub])), vxd);
                acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vmulq_s32(sb, sc1_sub[sub])), vxd);
            }
        }
        tot0 += fp16_to_fp32(b0.d) * vaddvq_f32(acc0);
        tot1 += fp16_to_fp32(b1.d) * vaddvq_f32(acc1);
    }
    out0 = tot0;
    out1 = tot1;
}

// 4-activation-row M-tiled Q6_K x Q8_0 GEMM micro-kernel (unpacks 6-bit weights once for 4 tokens)
inline void dot_q6_k_q8_0_4m_neon(
    const BlockQ6_K* __restrict w,
    const BlockQ8_0* __restrict x0,
    const BlockQ8_0* __restrict x1,
    const BlockQ8_0* __restrict x2,
    const BlockQ8_0* __restrict x3,
    const float* __restrict xd0,
    const float* __restrict xd1,
    const float* __restrict xd2,
    const float* __restrict xd3,
    uint32_t nb256,
    float out[4]
) noexcept {
    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
    const uint8x16_t m4 = vdupq_n_u8(0x0F);
    const uint8x16_t m3 = vdupq_n_u8(0x03);
    const int8x16_t  k32 = vdupq_n_s8(32);
    for (uint32_t b = 0; b < nb256; ++b) {
        const BlockQ6_K& blk = w[b];
        const size_t off8 = static_cast<size_t>(b) * 8;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int half = 0; half < 2; ++half) {
            const uint8_t* ql = blk.ql + half * 64;
            const uint8_t* qh = blk.qh + half * 32;
            const int8_t*  sc = blk.scales + half * 8;
            const int xbase = half * 4;
            for (int l = 0; l < 32; l += 16) {
                const uint8x16_t ql0 = vld1q_u8(ql + l), ql1 = vld1q_u8(ql + l + 32), qh0 = vld1q_u8(qh + l);
                const int8x16_t qs[4] = {
                    vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0, m4), vshlq_n_u8(vandq_u8(qh0, m3), 4))), k32),
                    vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1, m4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qh0, 2), m3), 4))), k32),
                    vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qh0, 4), m3), 4))), k32),
                    vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1, 4), vshlq_n_u8(vshrq_n_u8(qh0, 6), 4))), k32),
                };
                const int sub = l >> 4;
                for (int k = 0; k < 4; ++k) {
                    const size_t xi = off8 + xbase + k;
                    const float scf = static_cast<float>(sc[2 * k + sub]);
#if defined(__ARM_FEATURE_DOTPROD)
                    a0 += scf * static_cast<float>(vaddvq_s32(vdotq_s32(vdupq_n_s32(0), qs[k], vld1q_s8(x0[xi].qs + l)))) * xd0[xi];
                    a1 += scf * static_cast<float>(vaddvq_s32(vdotq_s32(vdupq_n_s32(0), qs[k], vld1q_s8(x1[xi].qs + l)))) * xd1[xi];
                    a2 += scf * static_cast<float>(vaddvq_s32(vdotq_s32(vdupq_n_s32(0), qs[k], vld1q_s8(x2[xi].qs + l)))) * xd2[xi];
                    a3 += scf * static_cast<float>(vaddvq_s32(vdotq_s32(vdupq_n_s32(0), qs[k], vld1q_s8(x3[xi].qs + l)))) * xd3[xi];
#else
                    auto dot16 = [&](const int8_t* xp) -> int32_t {
                        const int8x16_t xv = vld1q_s8(xp);
                        return vaddvq_s32(vaddq_s32(vpaddlq_s16(vmull_s8(vget_low_s8(qs[k]), vget_low_s8(xv))),
                                                    vpaddlq_s16(vmull_s8(vget_high_s8(qs[k]), vget_high_s8(xv)))));
                    };
                    a0 += scf * static_cast<float>(dot16(x0[xi].qs + l)) * xd0[xi];
                    a1 += scf * static_cast<float>(dot16(x1[xi].qs + l)) * xd1[xi];
                    a2 += scf * static_cast<float>(dot16(x2[xi].qs + l)) * xd2[xi];
                    a3 += scf * static_cast<float>(dot16(x3[xi].qs + l)) * xd3[xi];
#endif
                }
            }
        }
        const float wd = fp16_to_fp32(blk.d);
        t0 += wd * a0; t1 += wd * a1; t2 += wd * a2; t3 += wd * a3;
    }
    out[0] = t0; out[1] = t1; out[2] = t2; out[3] = t3;
}

inline float dot_q2_k_q8_0_neon(
    const BlockQ2_K* __restrict w,
    const BlockQ8_0* __restrict x,
    const float* __restrict xd,
    uint32_t nb256
) noexcept {
    float total = 0.0f;
    const uint8x16_t m3 = vdupq_n_u8(0x03);
    for (uint32_t b = 0; b < nb256; ++b) {
        const BlockQ2_K& blk = w[b];
        const BlockQ8_0* xb  = x + static_cast<size_t>(b) * 8;
        const float* xdb     = xd + static_cast<size_t>(b) * 8;
        float sum_d = 0.0f, sum_m = 0.0f;
        for (int half = 0; half < 2; ++half) {
            uint8x16_t r0 = vld1q_u8(blk.qs + half * 32);
            uint8x16_t r1 = vld1q_u8(blk.qs + half * 32 + 16);
            for (int j = 0; j < 4; ++j) {
                const int xidx = half * 4 + j;
                const int s0 = half * 8 + j * 2;
                const int8x16_t xv0 = vld1q_s8(xb[xidx].qs);
                const int8x16_t xv1 = vld1q_s8(xb[xidx].qs + 16);
                const int8x16_t q0 = vreinterpretq_s8_u8(vandq_u8(r0, m3));
                const int8x16_t q1 = vreinterpretq_s8_u8(vandq_u8(r1, m3));
#if defined(__ARM_FEATURE_DOTPROD)
                const int32_t dp0 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), q0, xv0));
                const int32_t dp1 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), q1, xv1));
#else
                const int32_t dp0 = vaddlvq_s16(vmlal_s8(vmull_s8(vget_low_s8(q0), vget_low_s8(xv0)), vget_high_s8(q0), vget_high_s8(xv0)));
                const int32_t dp1 = vaddlvq_s16(vmlal_s8(vmull_s8(vget_low_s8(q1), vget_low_s8(xv1)), vget_high_s8(q1), vget_high_s8(xv1)));
#endif
                const int32_t sx0 = static_cast<int32_t>(vaddlvq_s8(xv0));
                const int32_t sx1 = static_cast<int32_t>(vaddlvq_s8(xv1));
                const uint8_t sc0 = blk.scales[s0], sc1 = blk.scales[s0 + 1];
                const float dx = xdb[xidx];
                sum_d += dx * static_cast<float>(static_cast<int32_t>(sc0 & 0x0F) * dp0 + static_cast<int32_t>(sc1 & 0x0F) * dp1);
                sum_m += dx * static_cast<float>(static_cast<int32_t>(sc0 >> 4)   * sx0 + static_cast<int32_t>(sc1 >> 4)   * sx1);
                r0 = vshrq_n_u8(r0, 2);
                r1 = vshrq_n_u8(r1, 2);
            }
        }
        total += fp16_to_fp32(blk.d) * sum_d - fp16_to_fp32(blk.dmin) * sum_m;
    }
    return total;
}

inline float dot_q3_k_q8_0_neon(
    const BlockQ3_K* __restrict w,
    const BlockQ8_0* __restrict x,
    const float* __restrict xd,
    uint32_t nb256
) noexcept {
    float total = 0.0f;
    const uint8x16_t m3 = vdupq_n_u8(0x03);
    const uint8x16_t k4 = vdupq_n_u8(4);
    for (uint32_t b = 0; b < nb256; ++b) {
        const BlockQ3_K& blk = w[b];
        const BlockQ8_0* xb  = x + static_cast<size_t>(b) * 8;
        const float* xdb     = xd + static_cast<size_t>(b) * 8;
        int8_t sc[16];
        unpack_q3_k_scales(blk.scales, sc);
        const uint8x16_t hm0 = vld1q_u8(blk.hmask);
        const uint8x16_t hm1 = vld1q_u8(blk.hmask + 16);
        float acc = 0.0f;
        uint8_t bit = 1;
        for (int half = 0; half < 2; ++half) {
            uint8x16_t r0 = vld1q_u8(blk.qs + half * 32);
            uint8x16_t r1 = vld1q_u8(blk.qs + half * 32 + 16);
            for (int j = 0; j < 4; ++j) {
                const int xidx = half * 4 + j;
                const int s0 = half * 8 + j * 2;
                const uint8x16_t vm = vdupq_n_u8(bit);
                const int8x16_t q0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(r0, m3)), vreinterpretq_s8_u8(vbicq_u8(k4, vtstq_u8(hm0, vm))));
                const int8x16_t q1 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(r1, m3)), vreinterpretq_s8_u8(vbicq_u8(k4, vtstq_u8(hm1, vm))));
                const int8x16_t xv0 = vld1q_s8(xb[xidx].qs);
                const int8x16_t xv1 = vld1q_s8(xb[xidx].qs + 16);
#if defined(__ARM_FEATURE_DOTPROD)
                const int32_t dp0 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), q0, xv0));
                const int32_t dp1 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), q1, xv1));
#else
                const int32_t dp0 = vaddlvq_s16(vmlal_s8(vmull_s8(vget_low_s8(q0), vget_low_s8(xv0)), vget_high_s8(q0), vget_high_s8(xv0)));
                const int32_t dp1 = vaddlvq_s16(vmlal_s8(vmull_s8(vget_low_s8(q1), vget_low_s8(xv1)), vget_high_s8(q1), vget_high_s8(xv1)));
#endif
                acc += xdb[xidx] * static_cast<float>(static_cast<int32_t>(sc[s0]) * dp0 + static_cast<int32_t>(sc[s0 + 1]) * dp1);
                r0 = vshrq_n_u8(r0, 2);
                r1 = vshrq_n_u8(r1, 2);
                bit = static_cast<uint8_t>(bit << 1);
            }
        }
        total += fp16_to_fp32(blk.d) * acc;
    }
    return total;
}

inline float dot_iq4_nl_q8_0_neon(
    const BlockIQ4_NL* __restrict w,
    const BlockQ8_0* __restrict x,
    const float* __restrict xd,
    uint32_t nb
) noexcept {
    const int8x16_t lut = vld1q_s8(kIQ4NLValues);
    const uint8x16_t m4 = vdupq_n_u8(0x0F);
    float acc = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8x16_t p = vld1q_u8(w[b].qs);
        const int8x16_t w_lo = vqtbl1q_s8(lut, vandq_u8(p, m4));
        const int8x16_t w_hi = vqtbl1q_s8(lut, vshrq_n_u8(p, 4));
        const int8x16_t x_lo = vld1q_s8(x[b].qs);
        const int8x16_t x_hi = vld1q_s8(x[b].qs + 16);
#if defined(__ARM_FEATURE_DOTPROD)
        const int32_t dp = vaddvq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), w_lo, x_lo), w_hi, x_hi));
#else
        const int16x8_t p0 = vmlal_s8(vmull_s8(vget_low_s8(w_lo), vget_low_s8(x_lo)), vget_high_s8(w_lo), vget_high_s8(x_lo));
        const int16x8_t p1 = vmlal_s8(vmull_s8(vget_low_s8(w_hi), vget_low_s8(x_hi)), vget_high_s8(w_hi), vget_high_s8(x_hi));
        const int32_t dp = vaddlvq_s16(p0) + vaddlvq_s16(p1);
#endif
        acc += static_cast<float>(dp) * (fp16_to_fp32(w[b].d) * xd[b]);
    }
    return acc;
}

inline float dot_iq4_xs_q8_0_neon(
    const BlockIQ4_XS* __restrict w,
    const BlockQ8_0* __restrict x,
    const float* __restrict xd,
    uint32_t nb256
) noexcept {
    const int8x16_t lut = vld1q_s8(kIQ4NLValues);
    const uint8x16_t m4 = vdupq_n_u8(0x0F);
    float total = 0.0f;
    for (uint32_t b = 0; b < nb256; ++b) {
        const BlockIQ4_XS& blk = w[b];
        const BlockQ8_0* xb = x + static_cast<size_t>(b) * 8;
        const float* xdb = xd + static_cast<size_t>(b) * 8;
        float sub = 0.0f;
        for (int ib = 0; ib < 8; ++ib) {
            const int ls = ((blk.scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0F) | (((blk.scales_h >> (2 * ib)) & 3) << 4);
            const uint8x16_t p = vld1q_u8(blk.qs + ib * 16);
            const int8x16_t w_lo = vqtbl1q_s8(lut, vandq_u8(p, m4));
            const int8x16_t w_hi = vqtbl1q_s8(lut, vshrq_n_u8(p, 4));
            const int8x16_t x_lo = vld1q_s8(xb[ib].qs);
            const int8x16_t x_hi = vld1q_s8(xb[ib].qs + 16);
#if defined(__ARM_FEATURE_DOTPROD)
            const int32_t dp = vaddvq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), w_lo, x_lo), w_hi, x_hi));
#else
            const int16x8_t p0 = vmlal_s8(vmull_s8(vget_low_s8(w_lo), vget_low_s8(x_lo)), vget_high_s8(w_lo), vget_high_s8(x_lo));
            const int16x8_t p1 = vmlal_s8(vmull_s8(vget_low_s8(w_hi), vget_low_s8(x_hi)), vget_high_s8(w_hi), vget_high_s8(x_hi));
            const int32_t dp = vaddlvq_s16(p0) + vaddlvq_s16(p1);
#endif
            sub += static_cast<float>((ls - 32) * dp) * xdb[ib];
        }
        total += fp16_to_fp32(blk.d) * sub;
    }
    return total;
}

inline bool is_q8_dot_supported(TensorType t, uint32_t in_dim) noexcept {
    if ((t == TensorType::Q4_0 || t == TensorType::Q4_1 ||
         t == TensorType::Q5_0 || t == TensorType::Q5_1 || t == TensorType::Q8_0 ||
         t == TensorType::IQ4_NL) && (in_dim % QK8_0) == 0) return true;
    if ((t == TensorType::Q2_K || t == TensorType::Q3_K ||
         t == TensorType::Q4_K || t == TensorType::Q5_K ||
         t == TensorType::Q6_K || t == TensorType::IQ4_XS) && (in_dim % QK_K) == 0) return true;
    return false;
}

inline float dot_any_q8_row_1r(
    TensorType wt, const uint8_t* row,
    const BlockQ8_0* x_q8, const float* x_d, const float* x_ds,
    uint32_t nb, bool use_dp
) noexcept {
    switch (wt) {
        case TensorType::Q4_0: return use_dp ? dot_q4_0_q8_0_1r_dp(reinterpret_cast<const BlockQ4_0*>(row), x_q8, x_d, nb)
                                             : dot_q4_0_q8_0_neon(reinterpret_cast<const BlockQ4_0*>(row), x_q8, x_d, nb);
        case TensorType::Q4_1: return dot_q4_1_q8_0_neon(reinterpret_cast<const BlockQ4_1*>(row), x_q8, x_d, x_ds, nb);
        case TensorType::Q5_0: return dot_q5_0_q8_0_neon(reinterpret_cast<const BlockQ5_0*>(row), x_q8, x_d, nb);
        case TensorType::Q5_1: return dot_q5_1_q8_0_neon(reinterpret_cast<const BlockQ5_1*>(row), x_q8, x_d, x_ds, nb);
        case TensorType::Q8_0: return use_dp ? dot_q8_0_q8_0_1r_dp(reinterpret_cast<const BlockQ8_0*>(row), x_q8, x_d, nb)
                                             : dot_q8_0_q8_0_neon(reinterpret_cast<const BlockQ8_0*>(row), x_q8, x_d, nb);
        case TensorType::Q2_K: return use_dp ? dot_q2_k_q8_0_1r_dp(reinterpret_cast<const BlockQ2_K*>(row), x_q8, x_d, nb / 8)
                                             : dot_q2_k_q8_0_neon(reinterpret_cast<const BlockQ2_K*>(row), x_q8, x_d, nb / 8);
        case TensorType::Q3_K: return use_dp ? dot_q3_k_q8_0_1r_dp(reinterpret_cast<const BlockQ3_K*>(row), x_q8, x_d, nb / 8)
                                             : dot_q3_k_q8_0_neon(reinterpret_cast<const BlockQ3_K*>(row), x_q8, x_d, nb / 8);
        case TensorType::Q4_K: return use_dp ? dot_q4_k_q8_0_1r_dp(reinterpret_cast<const BlockQ4_K*>(row), x_q8, x_d, x_ds, nb / 8)
                                             : dot_q4_k_q8_0_neon(reinterpret_cast<const BlockQ4_K*>(row), x_q8, x_d, x_ds, nb / 8);
        case TensorType::Q5_K: return dot_q5_k_q8_0_neon(reinterpret_cast<const BlockQ5_K*>(row), x_q8, x_d, x_ds, nb / 8);
        case TensorType::Q6_K: return use_dp ? dot_q6_k_q8_0_1r_dp(reinterpret_cast<const BlockQ6_K*>(row), x_q8, x_d, nb / 8)
                                             : dot_q6_k_q8_0_neon(reinterpret_cast<const BlockQ6_K*>(row), x_q8, x_d, nb / 8);
        case TensorType::IQ4_NL: return use_dp ? dot_iq4_nl_q8_0_1r_dp(reinterpret_cast<const BlockIQ4_NL*>(row), x_q8, x_d, nb)
                                               : dot_iq4_nl_q8_0_neon(reinterpret_cast<const BlockIQ4_NL*>(row), x_q8, x_d, nb);
        case TensorType::IQ4_XS: return use_dp ? dot_iq4_xs_q8_0_1r_dp(reinterpret_cast<const BlockIQ4_XS*>(row), x_q8, x_d, nb / 8)
                                               : dot_iq4_xs_q8_0_neon(reinterpret_cast<const BlockIQ4_XS*>(row), x_q8, x_d, nb / 8);
        default: return 0.0f;
    }
}

inline void dot_any_q8_row_2r(
    TensorType wt, const uint8_t* r0, const uint8_t* r1,
    const BlockQ8_0* x_q8, const float* x_d, const float* x_ds,
    uint32_t nb, bool use_dp, float& o0, float& o1
) noexcept {
    if (wt == TensorType::Q4_0) {
        if (use_dp) dot_q4_0_q8_0_2r_dp(reinterpret_cast<const BlockQ4_0*>(r0), reinterpret_cast<const BlockQ4_0*>(r1), x_q8, x_d, nb, o0, o1);
        else        dot_q4_0_q8_0_2r_neon(reinterpret_cast<const BlockQ4_0*>(r0), reinterpret_cast<const BlockQ4_0*>(r1), x_q8, x_d, nb, o0, o1);
    } else if (wt == TensorType::Q8_0) {
        if (use_dp) dot_q8_0_q8_0_2r_dp(reinterpret_cast<const BlockQ8_0*>(r0), reinterpret_cast<const BlockQ8_0*>(r1), x_q8, x_d, nb, o0, o1);
        else        dot_q8_0_q8_0_2r_neon(reinterpret_cast<const BlockQ8_0*>(r0), reinterpret_cast<const BlockQ8_0*>(r1), x_q8, x_d, nb, o0, o1);
    } else if (wt == TensorType::Q2_K && use_dp) {
        dot_q2_k_q8_0_2r_dp(reinterpret_cast<const BlockQ2_K*>(r0), reinterpret_cast<const BlockQ2_K*>(r1), x_q8, x_d, nb / 8, o0, o1);
    } else if (wt == TensorType::Q3_K && use_dp) {
        dot_q3_k_q8_0_2r_dp(reinterpret_cast<const BlockQ3_K*>(r0), reinterpret_cast<const BlockQ3_K*>(r1), x_q8, x_d, nb / 8, o0, o1);
    } else if (wt == TensorType::IQ4_NL && use_dp) {
        dot_iq4_nl_q8_0_2r_dp(reinterpret_cast<const BlockIQ4_NL*>(r0), reinterpret_cast<const BlockIQ4_NL*>(r1), x_q8, x_d, nb, o0, o1);
    } else if (wt == TensorType::IQ4_XS && use_dp) {
        dot_iq4_xs_q8_0_2r_dp(reinterpret_cast<const BlockIQ4_XS*>(r0), reinterpret_cast<const BlockIQ4_XS*>(r1), x_q8, x_d, nb / 8, o0, o1);
    } else if (wt == TensorType::Q4_K) {
        if (use_dp) dot_q4_k_q8_0_2r_dp(reinterpret_cast<const BlockQ4_K*>(r0), reinterpret_cast<const BlockQ4_K*>(r1), x_q8, x_d, x_ds, nb / 8, o0, o1);
        else        dot_q4_k_q8_0_2r_neon(reinterpret_cast<const BlockQ4_K*>(r0), reinterpret_cast<const BlockQ4_K*>(r1), x_q8, x_d, x_ds, nb / 8, o0, o1);
    } else if (wt == TensorType::Q6_K) {
        if (use_dp) dot_q6_k_q8_0_2r_dp(reinterpret_cast<const BlockQ6_K*>(r0), reinterpret_cast<const BlockQ6_K*>(r1), x_q8, x_d, nb / 8, o0, o1);
        else        dot_q6_k_q8_0_2r_neon(reinterpret_cast<const BlockQ6_K*>(r0), reinterpret_cast<const BlockQ6_K*>(r1), x_q8, x_d, nb / 8, o0, o1);
    } else {
        o0 = dot_any_q8_row_1r(wt, r0, x_q8, x_d, x_ds, nb, use_dp);
        o1 = dot_any_q8_row_1r(wt, r1, x_q8, x_d, x_ds, nb, use_dp);
    }
}

inline void dot_any_q8_row_4r(
    TensorType wt, const uint8_t* r0, const uint8_t* r1, const uint8_t* r2, const uint8_t* r3,
    const BlockQ8_0* x_q8, const float* x_d, const float* x_ds,
    uint32_t nb, bool use_dp, float& o0, float& o1, float& o2, float& o3
) noexcept {
    if (wt == TensorType::Q4_0) {
        if (use_dp) dot_q4_0_q8_0_4r_dp(reinterpret_cast<const BlockQ4_0*>(r0), reinterpret_cast<const BlockQ4_0*>(r1),
                                        reinterpret_cast<const BlockQ4_0*>(r2), reinterpret_cast<const BlockQ4_0*>(r3),
                                        x_q8, x_d, nb, o0, o1, o2, o3);
        else        dot_q4_0_q8_0_4r_neon(reinterpret_cast<const BlockQ4_0*>(r0), reinterpret_cast<const BlockQ4_0*>(r1),
                                          reinterpret_cast<const BlockQ4_0*>(r2), reinterpret_cast<const BlockQ4_0*>(r3),
                                          x_q8, x_d, nb, o0, o1, o2, o3);
    } else if (wt == TensorType::Q8_0) {
        if (use_dp) dot_q8_0_q8_0_4r_dp(reinterpret_cast<const BlockQ8_0*>(r0), reinterpret_cast<const BlockQ8_0*>(r1),
                                        reinterpret_cast<const BlockQ8_0*>(r2), reinterpret_cast<const BlockQ8_0*>(r3),
                                        x_q8, x_d, nb, o0, o1, o2, o3);
        else        dot_q8_0_q8_0_4r_neon(reinterpret_cast<const BlockQ8_0*>(r0), reinterpret_cast<const BlockQ8_0*>(r1),
                                          reinterpret_cast<const BlockQ8_0*>(r2), reinterpret_cast<const BlockQ8_0*>(r3),
                                          x_q8, x_d, nb, o0, o1, o2, o3);
    } else if (wt == TensorType::Q4_K && use_dp) {
        dot_q4_k_q8_0_4r_dp(reinterpret_cast<const BlockQ4_K*>(r0), reinterpret_cast<const BlockQ4_K*>(r1),
                            reinterpret_cast<const BlockQ4_K*>(r2), reinterpret_cast<const BlockQ4_K*>(r3),
                            x_q8, x_d, x_ds, nb / 8, o0, o1, o2, o3);
    } else if (wt == TensorType::Q6_K && use_dp) {
        dot_q6_k_q8_0_4r_dp(reinterpret_cast<const BlockQ6_K*>(r0), reinterpret_cast<const BlockQ6_K*>(r1),
                            reinterpret_cast<const BlockQ6_K*>(r2), reinterpret_cast<const BlockQ6_K*>(r3),
                            x_q8, x_d, nb / 8, o0, o1, o2, o3);
    } else {
        dot_any_q8_row_2r(wt, r0, r1, x_q8, x_d, x_ds, nb, use_dp, o0, o1);
        dot_any_q8_row_2r(wt, r2, r3, x_q8, x_d, x_ds, nb, use_dp, o2, o3);
    }
}

#endif // __aarch64__

static std::vector<int> query_android_perf_cores() {
    std::vector<int> selected;
#if defined(__ANDROID__) || defined(__linux__)
    struct CoreFreq { int cpu; uint64_t freq; };
    std::vector<CoreFreq> all;
    const uint32_t hw = std::min(query_logical_cpu_cores(), 64u);
    uint64_t max_freq = 0;
    for (uint32_t c = 0; c < hw; ++c) {
        char path[96];
        std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%u/cpufreq/cpuinfo_max_freq", c);
        uint64_t freq = 0;
        if (FILE* f = std::fopen(path, "r")) {
            unsigned long long v = 0;
            if (std::fscanf(f, "%llu", &v) == 1) freq = static_cast<uint64_t>(v);
            std::fclose(f);
        }
        all.push_back({static_cast<int>(c), freq});
        if (freq > max_freq) max_freq = freq;
    }
    if (max_freq > 0) {
        const uint64_t cutoff = (max_freq * 70ULL) / 100ULL;
        std::sort(all.begin(), all.end(), [](const CoreFreq& a, const CoreFreq& b) {
            return (a.freq != b.freq) ? (a.freq > b.freq) : (a.cpu > b.cpu);
        });
        for (const auto& cf : all) {
            if (cf.freq >= cutoff) selected.push_back(cf.cpu);
        }
    }
#endif
    return selected;
}

static uint32_t query_performance_cpu_cores() noexcept {
#if defined(__APPLE__)
    int32_t pcores = 0;
    size_t sz = sizeof(pcores);
    if (::sysctlbyname("hw.perflevel0.physicalcpu", &pcores, &sz, nullptr, 0) == 0 && pcores > 0) {
        return static_cast<uint32_t>(pcores);
    }
#elif defined(__ANDROID__) || defined(__linux__)
    auto perf = query_android_perf_cores();
    if (!perf.empty()) return static_cast<uint32_t>(perf.size());
#endif
    uint32_t hw = query_logical_cpu_cores();
    return std::max(1u, hw / 2);
}

