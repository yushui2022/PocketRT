// Internal register-resident NEON/scalar GGUF row unpackers included by `pocketrt_qnn_htp_wrapper.cpp`.

constexpr uint32_t kMaxWeightSlots  = 64u;
constexpr uint32_t kMaxCachedGraphs = 64u;
constexpr uint32_t kMaxDequantK     = 32768u;
constexpr uint32_t kMaxMoEPairs     = 512u;
constexpr uint32_t kMaxMoEExperts   = 256u;
constexpr float    kW8A8UnitScale   = 1.0f / 127.0f;

// Universal GGUF row dequantizer into pre-allocated `dst[in_dim]` (0 heap allocations!)
bool dequant_gguf_row_to_f32(uint32_t ggml_type, const void* row_ptr, float* dst, uint32_t in_dim) noexcept {
    switch (static_cast<TensorType>(ggml_type)) {
        case TensorType::F32:
            std::memcpy(dst, row_ptr, static_cast<size_t>(in_dim) * sizeof(float));
            return true;
        case TensorType::F16: {
            const auto* s = static_cast<const uint16_t*>(row_ptr);
            for (uint32_t i = 0; i < in_dim; ++i) dst[i] = fp16_to_fp32(s[i]);
            return true;
        }
        case TensorType::BF16: {
            const auto* s = static_cast<const uint16_t*>(row_ptr);
            for (uint32_t i = 0; i < in_dim; ++i) dst[i] = bf16_to_fp32(s[i]);
            return true;
        }
        case TensorType::Q4_0:
            if ((in_dim % pocketrt::QK4_0) != 0u) return false;
            pocketrt::dequantize_row_q4_0(static_cast<const pocketrt::BlockQ4_0*>(row_ptr), dst, in_dim);
            return true;
        case TensorType::Q4_1:
            if ((in_dim % pocketrt::QK4_1) != 0u) return false;
            pocketrt::dequantize_row_q4_1(static_cast<const pocketrt::BlockQ4_1*>(row_ptr), dst, in_dim);
            return true;
        case TensorType::Q5_0:
            if ((in_dim % pocketrt::QK5_0) != 0u) return false;
            pocketrt::dequantize_row_q5_0(static_cast<const pocketrt::BlockQ5_0*>(row_ptr), dst, in_dim);
            return true;
        case TensorType::Q8_0:
            if ((in_dim % pocketrt::QK8_0) != 0u) return false;
            pocketrt::dequantize_row_q8_0(static_cast<const pocketrt::BlockQ8_0*>(row_ptr), dst, in_dim);
            return true;
        case TensorType::Q2_K:
            if ((in_dim % pocketrt::QK_K) != 0u) return false;
            pocketrt::dequantize_row_q2_K(static_cast<const pocketrt::BlockQ2_K*>(row_ptr), dst, in_dim);
            return true;
        case TensorType::Q3_K:
            if ((in_dim % pocketrt::QK_K) != 0u) return false;
            pocketrt::dequantize_row_q3_K(static_cast<const pocketrt::BlockQ3_K*>(row_ptr), dst, in_dim);
            return true;
        case TensorType::Q4_K:
            if ((in_dim % pocketrt::QK_K) != 0u) return false;
            pocketrt::dequantize_row_q4_K(static_cast<const pocketrt::BlockQ4_K*>(row_ptr), dst, in_dim);
            return true;
        case TensorType::Q5_K:
            if ((in_dim % pocketrt::QK_K) != 0u) return false;
            pocketrt::dequantize_row_q5_K(static_cast<const pocketrt::BlockQ5_K*>(row_ptr), dst, in_dim);
            return true;
        case TensorType::Q6_K:
            if ((in_dim % pocketrt::QK_K) != 0u) return false;
            pocketrt::dequantize_row_q6_K(static_cast<const pocketrt::BlockQ6_K*>(row_ptr), dst, in_dim);
            return true;
        case TensorType::IQ4_NL:
            if ((in_dim % pocketrt::QK4_0) != 0u) return false;
            pocketrt::dequantize_row_iq4_nl(static_cast<const pocketrt::BlockIQ4_NL*>(row_ptr), dst, in_dim);
            return true;
        case TensorType::IQ4_XS:
            if ((in_dim % pocketrt::QK_K) != 0u) return false;
            pocketrt::dequantize_row_iq4_xs(static_cast<const pocketrt::BlockIQ4_XS*>(row_ptr), dst, in_dim);
            return true;
        default:
            return false;
    }
}

inline float quantize_f32_row_to_s8(const float* __restrict src, int8_t* __restrict dst, uint32_t n) noexcept {
    float amax = 0.0f;
#if defined(__aarch64__) || defined(_M_ARM64)
    float32x4_t vmax = vdupq_n_f32(0.0f);
    uint32_t i = 0;
    for (; i + 15u < n; i += 16u) {
        vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(src + i)));
        vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(src + i + 4u)));
        vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(src + i + 8u)));
        vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(src + i + 12u)));
    }
    amax = vmaxvq_f32(vmax);
    for (; i < n; ++i) amax = std::max(amax, std::fabs(src[i]));
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const float32x4_t vinv = vdupq_n_f32(inv);
    uint32_t j = 0;
    for (; j + 15u < n; j += 16u) {
        const int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src + j),       vinv));
        const int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src + j + 4u),  vinv));
        const int32x4_t q2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src + j + 8u),  vinv));
        const int32x4_t q3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src + j + 12u), vinv));
        const int16x8_t s01 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
        const int16x8_t s23 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
        int8x16_t b = vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23));
        b = vmaxq_s8(b, vdupq_n_s8(-127));
        vst1q_s8(dst + j, b);
    }
    for (; j < n; ++j) {
        const int v = static_cast<int>(std::round(src[j] * inv));
        dst[j] = static_cast<int8_t>(std::clamp(v, -127, 127));
    }
#else
    for (uint32_t i = 0; i < n; ++i) amax = std::max(amax, std::fabs(src[i]));
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    for (uint32_t j = 0; j < n; ++j) {
        const int v = static_cast<int>(std::round(src[j] * inv));
        dst[j] = static_cast<int8_t>(std::clamp(v, -127, 127));
    }
#endif
    return amax;
}

inline void convert_f32_row_to_fp16(const float* __restrict src, uint16_t* __restrict dst, uint32_t n) noexcept {
#if defined(__aarch64__) || defined(_M_ARM64)
    uint32_t k = 0;
    for (; k + 7u < n; k += 8u) {
        const float16x4_t h0 = vcvt_f16_f32(vld1q_f32(src + k));
        const float16x4_t h1 = vcvt_f16_f32(vld1q_f32(src + k + 4u));
        vst1q_u16(dst + k, vreinterpretq_u16_f16(vcombine_f16(h0, h1)));
    }
    for (; k < n; ++k) dst[k] = fp32_to_fp16(src[k]);
#else
    for (uint32_t k = 0; k < n; ++k) dst[k] = fp32_to_fp16(src[k]);
#endif
}

// Register-resident direct GGUF `BlockQ4_0` / `BlockQ8_0` -> `rpcmem` `FP16` & `W8A8` unpackers
// Eliminates the `4 * in_dim` intermediate `dequant_row_` FP32 staging buffer on cold-expert LRU misses!
inline void unpack_q4_0_row_to_fp16(
    const pocketrt::BlockQ4_0* __restrict blks,
    uint16_t* __restrict dst,
    uint32_t in_dim
) noexcept {
    const uint32_t nb = in_dim / pocketrt::QK4_0;
#if defined(__aarch64__) || defined(_M_ARM64)
    const uint8x16_t v0f = vdupq_n_u8(0x0Fu);
    const int8x16_t  v8  = vdupq_n_s8(8);
    for (uint32_t b = 0; b < nb; ++b) {
        const float32x4_t vd = vdupq_n_f32(fp16_to_fp32(blks[b].d));
        const uint8x16_t raw = vld1q_u8(blks[b].qs);
        const int8x16_t  lo  = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, v0f)), v8);
        const int8x16_t  hi  = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), v8);

        const int16x8_t lo_a = vmovl_s8(vget_low_s8(lo));
        const int16x8_t lo_b = vmovl_s8(vget_high_s8(lo));
        const float16x4_t h0 = vcvt_f16_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo_a))),  vd));
        const float16x4_t h1 = vcvt_f16_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo_a))), vd));
        const float16x4_t h2 = vcvt_f16_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo_b))),  vd));
        const float16x4_t h3 = vcvt_f16_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo_b))), vd));
        vst1q_u16(dst + b * 32u,      vreinterpretq_u16_f16(vcombine_f16(h0, h1)));
        vst1q_u16(dst + b * 32u + 8u, vreinterpretq_u16_f16(vcombine_f16(h2, h3)));

        const int16x8_t hi_a = vmovl_s8(vget_low_s8(hi));
        const int16x8_t hi_b = vmovl_s8(vget_high_s8(hi));
        const float16x4_t h4 = vcvt_f16_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi_a))),  vd));
        const float16x4_t h5 = vcvt_f16_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi_a))), vd));
        const float16x4_t h6 = vcvt_f16_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi_b))),  vd));
        const float16x4_t h7 = vcvt_f16_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi_b))), vd));
        vst1q_u16(dst + b * 32u + 16u, vreinterpretq_u16_f16(vcombine_f16(h4, h5)));
        vst1q_u16(dst + b * 32u + 24u, vreinterpretq_u16_f16(vcombine_f16(h6, h7)));
    }
#else
    for (uint32_t b = 0; b < nb; ++b) {
        const float d = fp16_to_fp32(blks[b].d);
        uint16_t* out = dst + b * 32u;
        for (uint32_t j = 0; j < 16u; ++j) {
            const int x0 = (blks[b].qs[j] & 0x0Fu) - 8;
            const int x1 = (blks[b].qs[j] >> 4)    - 8;
            out[j]       = fp32_to_fp16(static_cast<float>(x0) * d);
            out[j + 16u] = fp32_to_fp16(static_cast<float>(x1) * d);
        }
    }
#endif
}

inline void unpack_q8_0_row_to_fp16(
    const pocketrt::BlockQ8_0* __restrict blks,
    uint16_t* __restrict dst,
    uint32_t in_dim
) noexcept {
    const uint32_t nb = in_dim / pocketrt::QK8_0;
#if defined(__aarch64__) || defined(_M_ARM64)
    for (uint32_t b = 0; b < nb; ++b) {
        const float32x4_t vd = vdupq_n_f32(fp16_to_fp32(blks[b].d));
        const int8x16_t q0 = vld1q_s8(blks[b].qs);
        const int8x16_t q1 = vld1q_s8(blks[b].qs + 16u);

        const int16x8_t a0 = vmovl_s8(vget_low_s8(q0));
        const int16x8_t a1 = vmovl_s8(vget_high_s8(q0));
        const float16x4_t h0 = vcvt_f16_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a0))),  vd));
        const float16x4_t h1 = vcvt_f16_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(a0))), vd));
        const float16x4_t h2 = vcvt_f16_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a1))),  vd));
        const float16x4_t h3 = vcvt_f16_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(a1))), vd));
        vst1q_u16(dst + b * 32u,      vreinterpretq_u16_f16(vcombine_f16(h0, h1)));
        vst1q_u16(dst + b * 32u + 8u, vreinterpretq_u16_f16(vcombine_f16(h2, h3)));

        const int16x8_t b0 = vmovl_s8(vget_low_s8(q1));
        const int16x8_t b1 = vmovl_s8(vget_high_s8(q1));
        const float16x4_t h4 = vcvt_f16_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(b0))),  vd));
        const float16x4_t h5 = vcvt_f16_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(b0))), vd));
        const float16x4_t h6 = vcvt_f16_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(b1))),  vd));
        const float16x4_t h7 = vcvt_f16_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(b1))), vd));
        vst1q_u16(dst + b * 32u + 16u, vreinterpretq_u16_f16(vcombine_f16(h4, h5)));
        vst1q_u16(dst + b * 32u + 24u, vreinterpretq_u16_f16(vcombine_f16(h6, h7)));
    }
#else
    for (uint32_t b = 0; b < nb; ++b) {
        const float d = fp16_to_fp32(blks[b].d);
        uint16_t* out = dst + b * 32u;
        for (uint32_t j = 0; j < 32u; ++j) out[j] = fp32_to_fp16(static_cast<float>(blks[b].qs[j]) * d);
    }
#endif
}

inline float unpack_q4_0_row_to_w8a8(
    const pocketrt::BlockQ4_0* __restrict blks,
    int8_t* __restrict dst,
    uint32_t in_dim
) noexcept {
    const uint32_t nb = in_dim / pocketrt::QK4_0;
    float amax = 0.0f;
#if defined(__aarch64__) || defined(_M_ARM64)
    const uint8x16_t v0f   = vdupq_n_u8(0x0Fu);
    const int8x16_t  v8    = vdupq_n_s8(8);
    const int8x16_t  vn127 = vdupq_n_s8(-127);
    for (uint32_t b = 0; b < nb; ++b) {
        const float ad = std::fabs(fp16_to_fp32(blks[b].d));
        if (ad == 0.0f) continue;
        const uint8x16_t raw = vld1q_u8(blks[b].qs);
        const int8x16_t  lo  = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, v0f)), v8);
        const int8x16_t  hi  = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), v8);
        const uint8_t qmax = vmaxvq_u8(vreinterpretq_u8_s8(vmaxq_s8(vabsq_s8(lo), vabsq_s8(hi))));
        amax = std::max(amax, ad * static_cast<float>(qmax));
    }
    if (amax == 0.0f) {
        std::memset(dst, 0, in_dim);
        return 0.0f;
    }
    const float32x4_t vinv = vdupq_n_f32(127.0f / amax);
    for (uint32_t b = 0; b < nb; ++b) {
        const float32x4_t vd = vdupq_n_f32(fp16_to_fp32(blks[b].d));
        const uint8x16_t raw = vld1q_u8(blks[b].qs);
        const int8x16_t  lo  = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, v0f)), v8);
        const int8x16_t  hi  = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), v8);

        const int16x8_t lo_a = vmovl_s8(vget_low_s8(lo));
        const int16x8_t lo_b = vmovl_s8(vget_high_s8(lo));
        const int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo_a))),  vd), vinv));
        const int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo_a))), vd), vinv));
        const int32x4_t q2 = vcvtnq_s32_f32(vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo_b))),  vd), vinv));
        const int32x4_t q3 = vcvtnq_s32_f32(vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo_b))), vd), vinv));
        const int8x16_t b_lo = vmaxq_s8(
            vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1))),
                        vqmovn_s16(vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3)))),
            vn127);
        vst1q_s8(dst + b * 32u, b_lo);

        const int16x8_t hi_a = vmovl_s8(vget_low_s8(hi));
        const int16x8_t hi_b = vmovl_s8(vget_high_s8(hi));
        const int32x4_t q4 = vcvtnq_s32_f32(vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi_a))),  vd), vinv));
        const int32x4_t q5 = vcvtnq_s32_f32(vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi_a))), vd), vinv));
        const int32x4_t q6 = vcvtnq_s32_f32(vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi_b))),  vd), vinv));
        const int32x4_t q7 = vcvtnq_s32_f32(vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi_b))), vd), vinv));
        const int8x16_t b_hi = vmaxq_s8(
            vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(q4), vqmovn_s32(q5))),
                        vqmovn_s16(vcombine_s16(vqmovn_s32(q6), vqmovn_s32(q7)))),
            vn127);
        vst1q_s8(dst + b * 32u + 16u, b_hi);
    }
#else
    for (uint32_t b = 0; b < nb; ++b) {
        const float ad = std::fabs(fp16_to_fp32(blks[b].d));
        int qmax = 0;
        for (uint32_t j = 0; j < 16u; ++j) {
            qmax = std::max(qmax, std::abs(static_cast<int>(blks[b].qs[j] & 0x0Fu) - 8));
            qmax = std::max(qmax, std::abs(static_cast<int>(blks[b].qs[j] >> 4) - 8));
        }
        amax = std::max(amax, ad * static_cast<float>(qmax));
    }
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        const float d = fp16_to_fp32(blks[b].d);
        int8_t* out = dst + b * 32u;
        for (uint32_t j = 0; j < 16u; ++j) {
            const float f0 = (static_cast<float>(static_cast<int>(blks[b].qs[j] & 0x0Fu) - 8) * d) * inv;
            const float f1 = (static_cast<float>(static_cast<int>(blks[b].qs[j] >> 4) - 8) * d) * inv;
            out[j]       = static_cast<int8_t>(std::clamp(static_cast<int>(std::round(f0)), -127, 127));
            out[j + 16u] = static_cast<int8_t>(std::clamp(static_cast<int>(std::round(f1)), -127, 127));
        }
    }
#endif
    return amax;
}

inline float unpack_q8_0_row_to_w8a8(
    const pocketrt::BlockQ8_0* __restrict blks,
    int8_t* __restrict dst,
    uint32_t in_dim
) noexcept {
    const uint32_t nb = in_dim / pocketrt::QK8_0;
    float amax = 0.0f;
#if defined(__aarch64__) || defined(_M_ARM64)
    const int8x16_t vn127 = vdupq_n_s8(-127);
    for (uint32_t b = 0; b < nb; ++b) {
        const float ad = std::fabs(fp16_to_fp32(blks[b].d));
        if (ad == 0.0f) continue;
        const int8x16_t a0 = vqabsq_s8(vld1q_s8(blks[b].qs));
        const int8x16_t a1 = vqabsq_s8(vld1q_s8(blks[b].qs + 16u));
        const uint8_t qmax = vmaxvq_u8(vreinterpretq_u8_s8(vmaxq_s8(a0, a1)));
        amax = std::max(amax, ad * static_cast<float>(qmax));
    }
    if (amax == 0.0f) {
        std::memset(dst, 0, in_dim);
        return 0.0f;
    }
    const float32x4_t vinv = vdupq_n_f32(127.0f / amax);
    for (uint32_t b = 0; b < nb; ++b) {
        const float32x4_t vd = vdupq_n_f32(fp16_to_fp32(blks[b].d));
        const int8x16_t r0 = vld1q_s8(blks[b].qs);
        const int8x16_t r1 = vld1q_s8(blks[b].qs + 16u);

        const int16x8_t a0 = vmovl_s8(vget_low_s8(r0));
        const int16x8_t a1 = vmovl_s8(vget_high_s8(r0));
        const int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a0))),  vd), vinv));
        const int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(a0))), vd), vinv));
        const int32x4_t q2 = vcvtnq_s32_f32(vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a1))),  vd), vinv));
        const int32x4_t q3 = vcvtnq_s32_f32(vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(a1))), vd), vinv));
        const int8x16_t b0 = vmaxq_s8(
            vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1))),
                        vqmovn_s16(vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3)))),
            vn127);
        vst1q_s8(dst + b * 32u, b0);

        const int16x8_t c0 = vmovl_s8(vget_low_s8(r1));
        const int16x8_t c1 = vmovl_s8(vget_high_s8(r1));
        const int32x4_t q4 = vcvtnq_s32_f32(vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(c0))),  vd), vinv));
        const int32x4_t q5 = vcvtnq_s32_f32(vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(c0))), vd), vinv));
        const int32x4_t q6 = vcvtnq_s32_f32(vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(c1))),  vd), vinv));
        const int32x4_t q7 = vcvtnq_s32_f32(vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(c1))), vd), vinv));
        const int8x16_t b1 = vmaxq_s8(
            vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(q4), vqmovn_s32(q5))),
                        vqmovn_s16(vcombine_s16(vqmovn_s32(q6), vqmovn_s32(q7)))),
            vn127);
        vst1q_s8(dst + b * 32u + 16u, b1);
    }
#else
    for (uint32_t b = 0; b < nb; ++b) {
        const float ad = std::fabs(fp16_to_fp32(blks[b].d));
        int qmax = 0;
        for (uint32_t j = 0; j < 32u; ++j) qmax = std::max(qmax, std::abs(static_cast<int>(blks[b].qs[j])));
        amax = std::max(amax, ad * static_cast<float>(qmax));
    }
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        const float d = fp16_to_fp32(blks[b].d);
        int8_t* out = dst + b * 32u;
        for (uint32_t j = 0; j < 32u; ++j) {
            const float f = (static_cast<float>(blks[b].qs[j]) * d) * inv;
            out[j] = static_cast<int8_t>(std::clamp(static_cast<int>(std::round(f)), -127, 127));
        }
    }
#endif
    return amax;
}

#if defined(__aarch64__) || defined(_M_ARM64)
inline void neon_store_u8x16_affine_fp16(
    uint8x16_t uq,
    float dl,
    float neg_ml,
    uint16_t* __restrict dst16
) noexcept {
    const float32x4_t vdl  = vdupq_n_f32(dl);
    const float32x4_t vnml = vdupq_n_f32(neg_ml);
    const uint16x8_t lo16  = vmovl_u8(vget_low_u8(uq));
    const uint16x8_t hi16  = vmovl_u8(vget_high_u8(uq));
    const float16x4_t h0 = vcvt_f16_f32(vfmaq_f32(vnml, vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16))),  vdl));
    const float16x4_t h1 = vcvt_f16_f32(vfmaq_f32(vnml, vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo16))), vdl));
    const float16x4_t h2 = vcvt_f16_f32(vfmaq_f32(vnml, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16))),  vdl));
    const float16x4_t h3 = vcvt_f16_f32(vfmaq_f32(vnml, vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi16))), vdl));
    vst1q_u16(dst16,      vreinterpretq_u16_f16(vcombine_f16(h0, h1)));
    vst1q_u16(dst16 + 8u, vreinterpretq_u16_f16(vcombine_f16(h2, h3)));
}

inline float neon_amax_u8x16_affine(uint8x16_t uq, float dl, float neg_ml) noexcept {
    const float v0 = std::fabs(dl * static_cast<float>(vminvq_u8(uq)) + neg_ml);
    const float v1 = std::fabs(dl * static_cast<float>(vmaxvq_u8(uq)) + neg_ml);
    return std::max(v0, v1);
}

inline void neon_store_u8x16_affine_s8(
    uint8x16_t uq,
    float dl,
    float neg_ml,
    float32x4_t vinv,
    int8_t* __restrict dst8
) noexcept {
    const float32x4_t vdl  = vdupq_n_f32(dl);
    const float32x4_t vnml = vdupq_n_f32(neg_ml);
    const uint16x8_t lo16  = vmovl_u8(vget_low_u8(uq));
    const uint16x8_t hi16  = vmovl_u8(vget_high_u8(uq));
    const int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(vfmaq_f32(vnml, vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16))),  vdl), vinv));
    const int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(vfmaq_f32(vnml, vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo16))), vdl), vinv));
    const int32x4_t q2 = vcvtnq_s32_f32(vmulq_f32(vfmaq_f32(vnml, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16))),  vdl), vinv));
    const int32x4_t q3 = vcvtnq_s32_f32(vmulq_f32(vfmaq_f32(vnml, vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi16))), vdl), vinv));
    const int8x16_t b = vmaxq_s8(
        vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1))),
                    vqmovn_s16(vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3)))),
        vdupq_n_s8(-127));
    vst1q_s8(dst8, b);
}
#endif

// Single-pass register-resident K-Quant (`Q4_K`, `Q6_K`, `Q2_K`, `Q3_K`) -> `rpcmem` `FP16` & `W8A8/W8A16` unpackers
inline void unpack_q4_k_row_to_fp16(
    const pocketrt::BlockQ4_K* __restrict blks,
    uint16_t* __restrict dst,
    uint32_t in_dim
) noexcept {
    const uint32_t nb = in_dim / pocketrt::QK_K;
#if defined(__aarch64__) || defined(_M_ARM64)
    const uint8x16_t v0f = vdupq_n_u8(0x0Fu);
    for (uint32_t b = 0; b < nb; ++b) {
        const float d    = fp16_to_fp32(blks[b].d);
        const float dmin = fp16_to_fp32(blks[b].dmin);
        const uint8_t* q = blks[b].qs;
        uint16_t* y      = dst + static_cast<size_t>(b) * pocketrt::QK_K;
        for (int grp = 0; grp < 4; ++grp) {
            uint8_t sc0, m0, sc1, m1;
            pocketrt::unpack_q4_k_scale_min(grp * 2 + 0, blks[b].scales, sc0, m0);
            pocketrt::unpack_q4_k_scale_min(grp * 2 + 1, blks[b].scales, sc1, m1);
            const float d1 = d * sc0, nm1 = -dmin * m0;
            const float d2 = d * sc1, nm2 = -dmin * m1;
            const uint8x16_t r0 = vld1q_u8(q + grp * 32 + 0);
            const uint8x16_t r1 = vld1q_u8(q + grp * 32 + 16);
            neon_store_u8x16_affine_fp16(vandq_u8(r0, v0f), d1, nm1, y + grp * 64 + 0);
            neon_store_u8x16_affine_fp16(vandq_u8(r1, v0f), d1, nm1, y + grp * 64 + 16);
            neon_store_u8x16_affine_fp16(vshrq_n_u8(r0, 4), d2, nm2, y + grp * 64 + 32);
            neon_store_u8x16_affine_fp16(vshrq_n_u8(r1, 4), d2, nm2, y + grp * 64 + 48);
        }
    }
#else
    for (uint32_t b = 0; b < nb; ++b) {
        float tmp[pocketrt::QK_K];
        pocketrt::dequantize_row_q4_K(blks + b, tmp, pocketrt::QK_K);
        convert_f32_row_to_fp16(tmp, dst + static_cast<size_t>(b) * pocketrt::QK_K, pocketrt::QK_K);
    }
#endif
}

inline float unpack_q4_k_row_to_w8a8(
    const pocketrt::BlockQ4_K* __restrict blks,
    int8_t* __restrict dst,
    uint32_t in_dim
) noexcept {
    const uint32_t nb = in_dim / pocketrt::QK_K;
    float amax = 0.0f;
#if defined(__aarch64__) || defined(_M_ARM64)
    const uint8x16_t v0f = vdupq_n_u8(0x0Fu);
    for (uint32_t b = 0; b < nb; ++b) {
        const float d    = fp16_to_fp32(blks[b].d);
        const float dmin = fp16_to_fp32(blks[b].dmin);
        const uint8_t* q = blks[b].qs;
        for (int grp = 0; grp < 4; ++grp) {
            uint8_t sc0, m0, sc1, m1;
            pocketrt::unpack_q4_k_scale_min(grp * 2 + 0, blks[b].scales, sc0, m0);
            pocketrt::unpack_q4_k_scale_min(grp * 2 + 1, blks[b].scales, sc1, m1);
            const float d1 = d * sc0, nm1 = -dmin * m0;
            const float d2 = d * sc1, nm2 = -dmin * m1;
            const uint8x16_t r0 = vld1q_u8(q + grp * 32 + 0);
            const uint8x16_t r1 = vld1q_u8(q + grp * 32 + 16);
            amax = std::max(amax, neon_amax_u8x16_affine(vandq_u8(r0, v0f), d1, nm1));
            amax = std::max(amax, neon_amax_u8x16_affine(vandq_u8(r1, v0f), d1, nm1));
            amax = std::max(amax, neon_amax_u8x16_affine(vshrq_n_u8(r0, 4), d2, nm2));
            amax = std::max(amax, neon_amax_u8x16_affine(vshrq_n_u8(r1, 4), d2, nm2));
        }
    }
    if (amax == 0.0f) { std::memset(dst, 0, in_dim); return 0.0f; }
    const float32x4_t vinv = vdupq_n_f32(127.0f / amax);
    for (uint32_t b = 0; b < nb; ++b) {
        const float d    = fp16_to_fp32(blks[b].d);
        const float dmin = fp16_to_fp32(blks[b].dmin);
        const uint8_t* q = blks[b].qs;
        int8_t* y        = dst + static_cast<size_t>(b) * pocketrt::QK_K;
        for (int grp = 0; grp < 4; ++grp) {
            uint8_t sc0, m0, sc1, m1;
            pocketrt::unpack_q4_k_scale_min(grp * 2 + 0, blks[b].scales, sc0, m0);
            pocketrt::unpack_q4_k_scale_min(grp * 2 + 1, blks[b].scales, sc1, m1);
            const float d1 = d * sc0, nm1 = -dmin * m0;
            const float d2 = d * sc1, nm2 = -dmin * m1;
            const uint8x16_t r0 = vld1q_u8(q + grp * 32 + 0);
            const uint8x16_t r1 = vld1q_u8(q + grp * 32 + 16);
            neon_store_u8x16_affine_s8(vandq_u8(r0, v0f), d1, nm1, vinv, y + grp * 64 + 0);
            neon_store_u8x16_affine_s8(vandq_u8(r1, v0f), d1, nm1, vinv, y + grp * 64 + 16);
            neon_store_u8x16_affine_s8(vshrq_n_u8(r0, 4), d2, nm2, vinv, y + grp * 64 + 32);
            neon_store_u8x16_affine_s8(vshrq_n_u8(r1, 4), d2, nm2, vinv, y + grp * 64 + 48);
        }
    }
#else
    for (uint32_t b = 0; b < nb; ++b) {
        float tmp[pocketrt::QK_K];
        pocketrt::dequantize_row_q4_K(blks + b, tmp, pocketrt::QK_K);
        for (uint32_t j = 0; j < pocketrt::QK_K; ++j) amax = std::max(amax, std::fabs(tmp[j]));
    }
    if (amax == 0.0f) { std::memset(dst, 0, in_dim); return 0.0f; }
    const float inv = 127.0f / amax;
    for (uint32_t b = 0; b < nb; ++b) {
        float tmp[pocketrt::QK_K];
        pocketrt::dequantize_row_q4_K(blks + b, tmp, pocketrt::QK_K);
        int8_t* y = dst + static_cast<size_t>(b) * pocketrt::QK_K;
        for (uint32_t j = 0; j < pocketrt::QK_K; ++j) {
            y[j] = static_cast<int8_t>(std::clamp(static_cast<int>(std::round(tmp[j] * inv)), -127, 127));
        }
    }
#endif
    return amax;
}

inline void unpack_q6_k_row_to_fp16(
    const pocketrt::BlockQ6_K* __restrict blks,
    uint16_t* __restrict dst,
    uint32_t in_dim
) noexcept {
    const uint32_t nb = in_dim / pocketrt::QK_K;
#if defined(__aarch64__) || defined(_M_ARM64)
    const uint8x16_t v0f = vdupq_n_u8(0x0Fu);
    const uint8x16_t v30 = vdupq_n_u8(0x30u);
    for (uint32_t b = 0; b < nb; ++b) {
        const float d = fp16_to_fp32(blks[b].d);
        for (int hf = 0; hf < 2; ++hf) {
            const uint8_t* ql = blks[b].ql + hf * 64;
            const uint8_t* qh = blks[b].qh + hf * 32;
            const int8_t*  sc = blks[b].scales + hf * 8;
            uint16_t* y = dst + static_cast<size_t>(b) * pocketrt::QK_K + hf * 128;

            const uint8x16_t ql0 = vld1q_u8(ql + 0),  ql1 = vld1q_u8(ql + 16);
            const uint8x16_t ql2 = vld1q_u8(ql + 32), ql3 = vld1q_u8(ql + 48);
            const uint8x16_t qh0 = vld1q_u8(qh + 0),  qh1 = vld1q_u8(qh + 16);

            const uint8x16_t u0 = vorrq_u8(vandq_u8(ql0, v0f), vandq_u8(vshlq_n_u8(qh0, 4), v30));
            const uint8x16_t u1 = vorrq_u8(vandq_u8(ql1, v0f), vandq_u8(vshlq_n_u8(qh1, 4), v30));
            const uint8x16_t u2 = vorrq_u8(vandq_u8(ql2, v0f), vandq_u8(vshlq_n_u8(qh0, 2), v30));
            const uint8x16_t u3 = vorrq_u8(vandq_u8(ql3, v0f), vandq_u8(vshlq_n_u8(qh1, 2), v30));
            const uint8x16_t u4 = vorrq_u8(vshrq_n_u8(ql0, 4), vandq_u8(qh0, v30));
            const uint8x16_t u5 = vorrq_u8(vshrq_n_u8(ql1, 4), vandq_u8(qh1, v30));
            const uint8x16_t u6 = vorrq_u8(vshrq_n_u8(ql2, 4), vandq_u8(vshrq_n_u8(qh0, 2), v30));
            const uint8x16_t u7 = vorrq_u8(vshrq_n_u8(ql3, 4), vandq_u8(vshrq_n_u8(qh1, 2), v30));

            const uint8x16_t us[8] = { u0, u1, u2, u3, u4, u5, u6, u7 };
            for (int k = 0; k < 8; ++k) {
                const float dl = d * static_cast<float>(sc[k]);
                neon_store_u8x16_affine_fp16(us[k], dl, -32.0f * dl, y + k * 16);
            }
        }
    }
#else
    for (uint32_t b = 0; b < nb; ++b) {
        float tmp[pocketrt::QK_K];
        pocketrt::dequantize_row_q6_K(blks + b, tmp, pocketrt::QK_K);
        convert_f32_row_to_fp16(tmp, dst + static_cast<size_t>(b) * pocketrt::QK_K, pocketrt::QK_K);
    }
#endif
}

inline float unpack_q6_k_row_to_w8a8(
    const pocketrt::BlockQ6_K* __restrict blks,
    int8_t* __restrict dst,
    uint32_t in_dim
) noexcept {
    const uint32_t nb = in_dim / pocketrt::QK_K;
    float amax = 0.0f;
#if defined(__aarch64__) || defined(_M_ARM64)
    const uint8x16_t v0f = vdupq_n_u8(0x0Fu);
    const uint8x16_t v30 = vdupq_n_u8(0x30u);
    for (uint32_t b = 0; b < nb; ++b) {
        const float d = fp16_to_fp32(blks[b].d);
        for (int hf = 0; hf < 2; ++hf) {
            const uint8_t* ql = blks[b].ql + hf * 64;
            const uint8_t* qh = blks[b].qh + hf * 32;
            const int8_t*  sc = blks[b].scales + hf * 8;
            const uint8x16_t ql0 = vld1q_u8(ql + 0),  ql1 = vld1q_u8(ql + 16);
            const uint8x16_t ql2 = vld1q_u8(ql + 32), ql3 = vld1q_u8(ql + 48);
            const uint8x16_t qh0 = vld1q_u8(qh + 0),  qh1 = vld1q_u8(qh + 16);
            const uint8x16_t us[8] = {
                vorrq_u8(vandq_u8(ql0, v0f), vandq_u8(vshlq_n_u8(qh0, 4), v30)),
                vorrq_u8(vandq_u8(ql1, v0f), vandq_u8(vshlq_n_u8(qh1, 4), v30)),
                vorrq_u8(vandq_u8(ql2, v0f), vandq_u8(vshlq_n_u8(qh0, 2), v30)),
                vorrq_u8(vandq_u8(ql3, v0f), vandq_u8(vshlq_n_u8(qh1, 2), v30)),
                vorrq_u8(vshrq_n_u8(ql0, 4), vandq_u8(qh0, v30)),
                vorrq_u8(vshrq_n_u8(ql1, 4), vandq_u8(qh1, v30)),
                vorrq_u8(vshrq_n_u8(ql2, 4), vandq_u8(vshrq_n_u8(qh0, 2), v30)),
                vorrq_u8(vshrq_n_u8(ql3, 4), vandq_u8(vshrq_n_u8(qh1, 2), v30))
            };
            for (int k = 0; k < 8; ++k) {
                const float dl = d * static_cast<float>(sc[k]);
                amax = std::max(amax, neon_amax_u8x16_affine(us[k], dl, -32.0f * dl));
            }
        }
    }
    if (amax == 0.0f) { std::memset(dst, 0, in_dim); return 0.0f; }
    const float32x4_t vinv = vdupq_n_f32(127.0f / amax);
    for (uint32_t b = 0; b < nb; ++b) {
        const float d = fp16_to_fp32(blks[b].d);
        for (int hf = 0; hf < 2; ++hf) {
            const uint8_t* ql = blks[b].ql + hf * 64;
            const uint8_t* qh = blks[b].qh + hf * 32;
            const int8_t*  sc = blks[b].scales + hf * 8;
            int8_t* y = dst + static_cast<size_t>(b) * pocketrt::QK_K + hf * 128;
            const uint8x16_t ql0 = vld1q_u8(ql + 0),  ql1 = vld1q_u8(ql + 16);
            const uint8x16_t ql2 = vld1q_u8(ql + 32), ql3 = vld1q_u8(ql + 48);
            const uint8x16_t qh0 = vld1q_u8(qh + 0),  qh1 = vld1q_u8(qh + 16);
            const uint8x16_t us[8] = {
                vorrq_u8(vandq_u8(ql0, v0f), vandq_u8(vshlq_n_u8(qh0, 4), v30)),
                vorrq_u8(vandq_u8(ql1, v0f), vandq_u8(vshlq_n_u8(qh1, 4), v30)),
                vorrq_u8(vandq_u8(ql2, v0f), vandq_u8(vshlq_n_u8(qh0, 2), v30)),
                vorrq_u8(vandq_u8(ql3, v0f), vandq_u8(vshlq_n_u8(qh1, 2), v30)),
                vorrq_u8(vshrq_n_u8(ql0, 4), vandq_u8(qh0, v30)),
                vorrq_u8(vshrq_n_u8(ql1, 4), vandq_u8(qh1, v30)),
                vorrq_u8(vshrq_n_u8(ql2, 4), vandq_u8(vshrq_n_u8(qh0, 2), v30)),
                vorrq_u8(vshrq_n_u8(ql3, 4), vandq_u8(vshrq_n_u8(qh1, 2), v30))
            };
            for (int k = 0; k < 8; ++k) {
                const float dl = d * static_cast<float>(sc[k]);
                neon_store_u8x16_affine_s8(us[k], dl, -32.0f * dl, vinv, y + k * 16);
            }
        }
    }
#else
    for (uint32_t b = 0; b < nb; ++b) {
        float tmp[pocketrt::QK_K];
        pocketrt::dequantize_row_q6_K(blks + b, tmp, pocketrt::QK_K);
        for (uint32_t j = 0; j < pocketrt::QK_K; ++j) amax = std::max(amax, std::fabs(tmp[j]));
    }
    if (amax == 0.0f) { std::memset(dst, 0, in_dim); return 0.0f; }
    const float inv = 127.0f / amax;
    for (uint32_t b = 0; b < nb; ++b) {
        float tmp[pocketrt::QK_K];
        pocketrt::dequantize_row_q6_K(blks + b, tmp, pocketrt::QK_K);
        int8_t* y = dst + static_cast<size_t>(b) * pocketrt::QK_K;
        for (uint32_t j = 0; j < pocketrt::QK_K; ++j) {
            y[j] = static_cast<int8_t>(std::clamp(static_cast<int>(std::round(tmp[j] * inv)), -127, 127));
        }
    }
#endif
    return amax;
}

inline void unpack_q2_k_row_to_fp16(
    const pocketrt::BlockQ2_K* __restrict blks,
    uint16_t* __restrict dst,
    uint32_t in_dim
) noexcept {
    const uint32_t nb = in_dim / pocketrt::QK_K;
#if defined(__aarch64__) || defined(_M_ARM64)
    const uint8x16_t v03 = vdupq_n_u8(0x03u);
    for (uint32_t b = 0; b < nb; ++b) {
        const float d    = fp16_to_fp32(blks[b].d);
        const float dmin = fp16_to_fp32(blks[b].dmin);
        uint16_t* y      = dst + static_cast<size_t>(b) * pocketrt::QK_K;
        for (int hf = 0; hf < 2; ++hf) {
            const uint8x16_t q0 = vld1q_u8(blks[b].qs + hf * 32 + 0);
            const uint8x16_t q1 = vld1q_u8(blks[b].qs + hf * 32 + 16);
            const uint8x16_t u[8] = {
                vandq_u8(q0, v03), vandq_u8(q1, v03),
                vandq_u8(vshrq_n_u8(q0, 2), v03), vandq_u8(vshrq_n_u8(q1, 2), v03),
                vandq_u8(vshrq_n_u8(q0, 4), v03), vandq_u8(vshrq_n_u8(q1, 4), v03),
                vshrq_n_u8(q0, 6),                vshrq_n_u8(q1, 6)
            };
            for (int k = 0; k < 8; ++k) {
                const uint8_t sc = blks[b].scales[hf * 8 + k];
                neon_store_u8x16_affine_fp16(u[k], d * static_cast<float>(sc & 0x0Fu),
                                             -dmin * static_cast<float>(sc >> 4), y + hf * 128 + k * 16);
            }
        }
    }
#else
    for (uint32_t b = 0; b < nb; ++b) {
        float tmp[pocketrt::QK_K];
        pocketrt::dequantize_row_q2_K(blks + b, tmp, pocketrt::QK_K);
        convert_f32_row_to_fp16(tmp, dst + static_cast<size_t>(b) * pocketrt::QK_K, pocketrt::QK_K);
    }
#endif
}

inline float unpack_q2_k_row_to_w8a8(
    const pocketrt::BlockQ2_K* __restrict blks,
    int8_t* __restrict dst,
    uint32_t in_dim
) noexcept {
    const uint32_t nb = in_dim / pocketrt::QK_K;
    float amax = 0.0f;
#if defined(__aarch64__) || defined(_M_ARM64)
    const uint8x16_t v03 = vdupq_n_u8(0x03u);
    for (uint32_t b = 0; b < nb; ++b) {
        const float d    = fp16_to_fp32(blks[b].d);
        const float dmin = fp16_to_fp32(blks[b].dmin);
        for (int hf = 0; hf < 2; ++hf) {
            const uint8x16_t q0 = vld1q_u8(blks[b].qs + hf * 32 + 0);
            const uint8x16_t q1 = vld1q_u8(blks[b].qs + hf * 32 + 16);
            const uint8x16_t u[8] = {
                vandq_u8(q0, v03), vandq_u8(q1, v03),
                vandq_u8(vshrq_n_u8(q0, 2), v03), vandq_u8(vshrq_n_u8(q1, 2), v03),
                vandq_u8(vshrq_n_u8(q0, 4), v03), vandq_u8(vshrq_n_u8(q1, 4), v03),
                vshrq_n_u8(q0, 6),                vshrq_n_u8(q1, 6)
            };
            for (int k = 0; k < 8; ++k) {
                const uint8_t sc = blks[b].scales[hf * 8 + k];
                amax = std::max(amax, neon_amax_u8x16_affine(u[k], d * static_cast<float>(sc & 0x0Fu),
                                                             -dmin * static_cast<float>(sc >> 4)));
            }
        }
    }
    if (amax == 0.0f) { std::memset(dst, 0, in_dim); return 0.0f; }
    const float32x4_t vinv = vdupq_n_f32(127.0f / amax);
    for (uint32_t b = 0; b < nb; ++b) {
        const float d    = fp16_to_fp32(blks[b].d);
        const float dmin = fp16_to_fp32(blks[b].dmin);
        int8_t* y        = dst + static_cast<size_t>(b) * pocketrt::QK_K;
        for (int hf = 0; hf < 2; ++hf) {
            const uint8x16_t q0 = vld1q_u8(blks[b].qs + hf * 32 + 0);
            const uint8x16_t q1 = vld1q_u8(blks[b].qs + hf * 32 + 16);
            const uint8x16_t u[8] = {
                vandq_u8(q0, v03), vandq_u8(q1, v03),
                vandq_u8(vshrq_n_u8(q0, 2), v03), vandq_u8(vshrq_n_u8(q1, 2), v03),
                vandq_u8(vshrq_n_u8(q0, 4), v03), vandq_u8(vshrq_n_u8(q1, 4), v03),
                vshrq_n_u8(q0, 6),                vshrq_n_u8(q1, 6)
            };
            for (int k = 0; k < 8; ++k) {
                const uint8_t sc = blks[b].scales[hf * 8 + k];
                neon_store_u8x16_affine_s8(u[k], d * static_cast<float>(sc & 0x0Fu),
                                           -dmin * static_cast<float>(sc >> 4), vinv, y + hf * 128 + k * 16);
            }
        }
    }
#else
    for (uint32_t b = 0; b < nb; ++b) {
        float tmp[pocketrt::QK_K];
        pocketrt::dequantize_row_q2_K(blks + b, tmp, pocketrt::QK_K);
        for (uint32_t j = 0; j < pocketrt::QK_K; ++j) amax = std::max(amax, std::fabs(tmp[j]));
    }
    if (amax == 0.0f) { std::memset(dst, 0, in_dim); return 0.0f; }
    const float inv = 127.0f / amax;
    for (uint32_t b = 0; b < nb; ++b) {
        float tmp[pocketrt::QK_K];
        pocketrt::dequantize_row_q2_K(blks + b, tmp, pocketrt::QK_K);
        int8_t* y = dst + static_cast<size_t>(b) * pocketrt::QK_K;
        for (uint32_t j = 0; j < pocketrt::QK_K; ++j) {
            y[j] = static_cast<int8_t>(std::clamp(static_cast<int>(std::round(tmp[j] * inv)), -127, 127));
        }
    }
#endif
    return amax;
}

inline void unpack_q3_k_row_to_fp16(
    const pocketrt::BlockQ3_K* __restrict blks,
    uint16_t* __restrict dst,
    uint32_t in_dim
) noexcept {
    const uint32_t nb = in_dim / pocketrt::QK_K;
#if defined(__aarch64__) || defined(_M_ARM64)
    const uint8x16_t v03 = vdupq_n_u8(0x03u);
    const uint8x16_t v04 = vdupq_n_u8(0x04u);
    for (uint32_t b = 0; b < nb; ++b) {
        const float d = fp16_to_fp32(blks[b].d);
        int8_t sc[16];
        pocketrt::unpack_q3_k_scales(blks[b].scales, sc);
        const uint8x16_t hm0 = vld1q_u8(blks[b].hmask + 0);
        const uint8x16_t hm1 = vld1q_u8(blks[b].hmask + 16);
        uint16_t* y = dst + static_cast<size_t>(b) * pocketrt::QK_K;
        for (int hf = 0; hf < 2; ++hf) {
            const uint8x16_t q0 = vld1q_u8(blks[b].qs + hf * 32 + 0);
            const uint8x16_t q1 = vld1q_u8(blks[b].qs + hf * 32 + 16);
            const uint8x16_t lo[8] = {
                vandq_u8(q0, v03), vandq_u8(q1, v03),
                vandq_u8(vshrq_n_u8(q0, 2), v03), vandq_u8(vshrq_n_u8(q1, 2), v03),
                vandq_u8(vshrq_n_u8(q0, 4), v03), vandq_u8(vshrq_n_u8(q1, 4), v03),
                vshrq_n_u8(q0, 6),                vshrq_n_u8(q1, 6)
            };
            for (int k = 0; k < 8; ++k) {
                const uint8x16_t vm = vdupq_n_u8(static_cast<uint8_t>(1u << (hf * 4 + (k >> 1))));
                const uint8x16_t hbit = vandq_u8(vtstq_u8((k & 1) ? hm1 : hm0, vm), v04);
                const float dl = d * static_cast<float>(sc[hf * 8 + k]);
                neon_store_u8x16_affine_fp16(vorrq_u8(lo[k], hbit), dl, -4.0f * dl, y + hf * 128 + k * 16);
            }
        }
    }
#else
    for (uint32_t b = 0; b < nb; ++b) {
        float tmp[pocketrt::QK_K];
        pocketrt::dequantize_row_q3_K(blks + b, tmp, pocketrt::QK_K);
        convert_f32_row_to_fp16(tmp, dst + static_cast<size_t>(b) * pocketrt::QK_K, pocketrt::QK_K);
    }
#endif
}

inline float unpack_q3_k_row_to_w8a8(
    const pocketrt::BlockQ3_K* __restrict blks,
    int8_t* __restrict dst,
    uint32_t in_dim
) noexcept {
    const uint32_t nb = in_dim / pocketrt::QK_K;
    float amax = 0.0f;
#if defined(__aarch64__) || defined(_M_ARM64)
    const uint8x16_t v03 = vdupq_n_u8(0x03u);
    const uint8x16_t v04 = vdupq_n_u8(0x04u);
    for (uint32_t b = 0; b < nb; ++b) {
        const float d = fp16_to_fp32(blks[b].d);
        int8_t sc[16];
        pocketrt::unpack_q3_k_scales(blks[b].scales, sc);
        const uint8x16_t hm0 = vld1q_u8(blks[b].hmask + 0);
        const uint8x16_t hm1 = vld1q_u8(blks[b].hmask + 16);
        for (int hf = 0; hf < 2; ++hf) {
            const uint8x16_t q0 = vld1q_u8(blks[b].qs + hf * 32 + 0);
            const uint8x16_t q1 = vld1q_u8(blks[b].qs + hf * 32 + 16);
            const uint8x16_t lo[8] = {
                vandq_u8(q0, v03), vandq_u8(q1, v03),
                vandq_u8(vshrq_n_u8(q0, 2), v03), vandq_u8(vshrq_n_u8(q1, 2), v03),
                vandq_u8(vshrq_n_u8(q0, 4), v03), vandq_u8(vshrq_n_u8(q1, 4), v03),
                vshrq_n_u8(q0, 6),                vshrq_n_u8(q1, 6)
            };
            for (int k = 0; k < 8; ++k) {
                const uint8x16_t vm = vdupq_n_u8(static_cast<uint8_t>(1u << (hf * 4 + (k >> 1))));
                const uint8x16_t hbit = vandq_u8(vtstq_u8((k & 1) ? hm1 : hm0, vm), v04);
                const float dl = d * static_cast<float>(sc[hf * 8 + k]);
                amax = std::max(amax, neon_amax_u8x16_affine(vorrq_u8(lo[k], hbit), dl, -4.0f * dl));
            }
        }
    }
    if (amax == 0.0f) { std::memset(dst, 0, in_dim); return 0.0f; }
    const float32x4_t vinv = vdupq_n_f32(127.0f / amax);
    for (uint32_t b = 0; b < nb; ++b) {
        const float d = fp16_to_fp32(blks[b].d);
        int8_t sc[16];
        pocketrt::unpack_q3_k_scales(blks[b].scales, sc);
        const uint8x16_t hm0 = vld1q_u8(blks[b].hmask + 0);
        const uint8x16_t hm1 = vld1q_u8(blks[b].hmask + 16);
        int8_t* y = dst + static_cast<size_t>(b) * pocketrt::QK_K;
        for (int hf = 0; hf < 2; ++hf) {
            const uint8x16_t q0 = vld1q_u8(blks[b].qs + hf * 32 + 0);
            const uint8x16_t q1 = vld1q_u8(blks[b].qs + hf * 32 + 16);
            const uint8x16_t lo[8] = {
                vandq_u8(q0, v03), vandq_u8(q1, v03),
                vandq_u8(vshrq_n_u8(q0, 2), v03), vandq_u8(vshrq_n_u8(q1, 2), v03),
                vandq_u8(vshrq_n_u8(q0, 4), v03), vandq_u8(vshrq_n_u8(q1, 4), v03),
                vshrq_n_u8(q0, 6),                vshrq_n_u8(q1, 6)
            };
            for (int k = 0; k < 8; ++k) {
                const uint8x16_t vm = vdupq_n_u8(static_cast<uint8_t>(1u << (hf * 4 + (k >> 1))));
                const uint8x16_t hbit = vandq_u8(vtstq_u8((k & 1) ? hm1 : hm0, vm), v04);
                const float dl = d * static_cast<float>(sc[hf * 8 + k]);
                neon_store_u8x16_affine_s8(vorrq_u8(lo[k], hbit), dl, -4.0f * dl, vinv, y + hf * 128 + k * 16);
            }
        }
    }
#else
    for (uint32_t b = 0; b < nb; ++b) {
        float tmp[pocketrt::QK_K];
        pocketrt::dequantize_row_q3_K(blks + b, tmp, pocketrt::QK_K);
        for (uint32_t j = 0; j < pocketrt::QK_K; ++j) amax = std::max(amax, std::fabs(tmp[j]));
    }
    if (amax == 0.0f) { std::memset(dst, 0, in_dim); return 0.0f; }
    const float inv = 127.0f / amax;
    for (uint32_t b = 0; b < nb; ++b) {
        float tmp[pocketrt::QK_K];
        pocketrt::dequantize_row_q3_K(blks + b, tmp, pocketrt::QK_K);
        int8_t* y = dst + static_cast<size_t>(b) * pocketrt::QK_K;
        for (uint32_t j = 0; j < pocketrt::QK_K; ++j) {
            y[j] = static_cast<int8_t>(std::clamp(static_cast<int>(std::round(tmp[j] * inv)), -127, 127));
        }
    }
#endif
    return amax;
}

