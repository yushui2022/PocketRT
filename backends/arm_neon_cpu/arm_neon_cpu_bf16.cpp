#include "arm_neon_cpu_bf16.hpp"

#include <algorithm>
#include <cstring>

#if (defined(__aarch64__) || defined(_M_ARM64)) && (defined(__ANDROID__) || defined(__linux__))
#  include <sys/auxv.h>
#  include <asm/hwcap.h>
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
#  include <arm_neon.h>
#endif

namespace pocketrt {

bool has_runtime_arm_bf16_fp16() noexcept {
#if (defined(__aarch64__) || defined(_M_ARM64)) && \
    defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC) && \
    defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) && \
    (defined(__ANDROID__) || defined(__linux__))
    static const bool cached = []() noexcept {
        const unsigned long hc  = ::getauxval(AT_HWCAP);
        const unsigned long hc2 = ::getauxval(AT_HWCAP2);
#  ifdef HWCAP_ASIMDHP
        const bool has_fp16 = (hc & HWCAP_ASIMDHP) != 0;
#  else
        const bool has_fp16 = (hc & (1UL << 10)) != 0;
#  endif
#  ifdef HWCAP2_BF16
        const bool has_bf16 = (hc2 & HWCAP2_BF16) != 0;
#  else
        const bool has_bf16 = (hc2 & (1UL << 14)) != 0;
#  endif
        return has_fp16 && has_bf16;
    }();
    return cached;
#else
    return false;
#endif
}

#if (defined(__aarch64__) || defined(_M_ARM64)) && \
    defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC) && \
    defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)

float dot_f16_f32_fp16hw(const uint16_t* __restrict w, const float* __restrict x, uint32_t n) noexcept {
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    uint32_t i = 0;
    for (; i + 7 < n; i += 8) {
        const float16x8_t h = vld1q_f16(reinterpret_cast<const __fp16*>(w + i));
        acc0 = vfmaq_f32(acc0, vcvt_f32_f16(vget_low_f16(h)),  vld1q_f32(x + i));
        acc1 = vfmaq_f32(acc1, vcvt_f32_f16(vget_high_f16(h)), vld1q_f32(x + i + 4));
    }
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < n; ++i) sum += fp16_to_fp32(w[i]) * x[i];
    return sum;
}

void dequantize_row_f16_fp16hw(const uint16_t* __restrict src, float* __restrict dst, uint32_t n) noexcept {
    uint32_t i = 0;
    for (; i + 7 < n; i += 8) {
        const float16x8_t h = vld1q_f16(reinterpret_cast<const __fp16*>(src + i));
        vst1q_f32(dst + i,     vcvt_f32_f16(vget_low_f16(h)));
        vst1q_f32(dst + i + 4, vcvt_f32_f16(vget_high_f16(h)));
    }
    for (; i < n; ++i) dst[i] = fp16_to_fp32(src[i]);
}

namespace {

inline bfloat16x4_t load_f32_to_bf16_4(const float* p, uint32_t rem) noexcept {
    if (rem >= 4u) return vcvt_bf16_f32(vld1q_f32(p));
    float tmp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t i = 0; i < rem; ++i) tmp[i] = p[i];
    return vcvt_bf16_f32(vld1q_f32(tmp));
}

inline bfloat16x4_t load_f16_to_bf16_4(const uint16_t* p, uint32_t rem) noexcept {
    if (rem >= 4u) {
        return vcvt_bf16_f32(vcvt_f32_f16(vld1_f16(reinterpret_cast<const __fp16*>(p))));
    }
    float tmp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t i = 0; i < rem; ++i) tmp[i] = fp16_to_fp32(p[i]);
    return vcvt_bf16_f32(vld1q_f32(tmp));
}

inline bfloat16x4_t load_bf16_4(const uint16_t* p, uint32_t rem) noexcept {
    if (rem >= 4u) return vld1_bf16(reinterpret_cast<const bfloat16_t*>(p));
    uint16_t tmp[4] = {0, 0, 0, 0};
    for (uint32_t i = 0; i < rem; ++i) tmp[i] = p[i];
    return vld1_bf16(reinterpret_cast<const bfloat16_t*>(tmp));
}

inline void dequant_q4_0_to_bf16_row(const BlockQ4_0* __restrict src, bfloat16_t* __restrict dst, uint32_t k0, uint32_t k_cnt) noexcept {
    const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
    const int8x16_t off_m8   = vdupq_n_s8(-8);
    const uint32_t b_start = k0 >> 5;
    const uint32_t nb = k_cnt >> 5;
    for (uint32_t b = 0; b < nb; ++b) {
        const BlockQ4_0& blk = src[b_start + b];
        const float32x4_t vd = vdupq_n_f32(fp16_to_fp32(blk.d));
        const uint8x16_t packed = vld1q_u8(blk.qs);
        const int8x16_t lo = vaddq_s8(vreinterpretq_s8_u8(vandq_u8(packed, mask_lo)), off_m8);
        const int8x16_t hi = vaddq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), off_m8);
        const int16x8_t lo0 = vmovl_s8(vget_low_s8(lo)), lo1 = vmovl_s8(vget_high_s8(lo));
        const int16x8_t hi0 = vmovl_s8(vget_low_s8(hi)), hi1 = vmovl_s8(vget_high_s8(hi));
        bfloat16_t* out = dst + b * 32u;
        vst1_bf16(out +  0, vcvt_bf16_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo0))),  vd)));
        vst1_bf16(out +  4, vcvt_bf16_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo0))), vd)));
        vst1_bf16(out +  8, vcvt_bf16_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo1))),  vd)));
        vst1_bf16(out + 12, vcvt_bf16_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo1))), vd)));
        vst1_bf16(out + 16, vcvt_bf16_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi0))),  vd)));
        vst1_bf16(out + 20, vcvt_bf16_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi0))), vd)));
        vst1_bf16(out + 24, vcvt_bf16_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi1))),  vd)));
        vst1_bf16(out + 28, vcvt_bf16_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi1))), vd)));
    }
}

inline void dequant_q8_0_to_bf16_row(const BlockQ8_0* __restrict src, bfloat16_t* __restrict dst, uint32_t k0, uint32_t k_cnt) noexcept {
    const uint32_t b_start = k0 >> 5;
    const uint32_t nb = k_cnt >> 5;
    for (uint32_t b = 0; b < nb; ++b) {
        const BlockQ8_0& blk = src[b_start + b];
        const float32x4_t vd = vdupq_n_f32(fp16_to_fp32(blk.d));
        const int8x16_t q0 = vld1q_s8(blk.qs), q1 = vld1q_s8(blk.qs + 16);
        const int16x8_t s0 = vmovl_s8(vget_low_s8(q0)), s1 = vmovl_s8(vget_high_s8(q0));
        const int16x8_t s2 = vmovl_s8(vget_low_s8(q1)), s3 = vmovl_s8(vget_high_s8(q1));
        bfloat16_t* out = dst + b * 32u;
        vst1_bf16(out +  0, vcvt_bf16_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0))),  vd)));
        vst1_bf16(out +  4, vcvt_bf16_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0))), vd)));
        vst1_bf16(out +  8, vcvt_bf16_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1))),  vd)));
        vst1_bf16(out + 12, vcvt_bf16_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1))), vd)));
        vst1_bf16(out + 16, vcvt_bf16_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s2))),  vd)));
        vst1_bf16(out + 20, vcvt_bf16_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s2))), vd)));
        vst1_bf16(out + 24, vcvt_bf16_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s3))),  vd)));
        vst1_bf16(out + 28, vcvt_bf16_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s3))), vd)));
    }
}

inline void dequant_q4_k_to_bf16_row(const BlockQ4_K* __restrict src, bfloat16_t* __restrict dst, uint32_t k0, uint32_t k_cnt) noexcept {
    const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
    const uint32_t b_start = k0 >> 8;
    const uint32_t nb = k_cnt >> 8;
    for (uint32_t b = 0; b < nb; ++b) {
        const BlockQ4_K& blk = src[b_start + b];
        const float d = fp16_to_fp32(blk.d);
        const float dmin = fp16_to_fp32(blk.dmin);
        const uint8_t* q = blk.qs;
        bfloat16_t* out = dst + b * 256u;
        for (int grp = 0; grp < 4; ++grp) {
            uint8_t sc0, m0, sc1, m1;
            unpack_q4_k_scale_min(grp * 2 + 0, blk.scales, sc0, m0);
            unpack_q4_k_scale_min(grp * 2 + 1, blk.scales, sc1, m1);
            const float32x4_t vd0 = vdupq_n_f32(d * float(sc0)), vm0 = vdupq_n_f32(-dmin * float(m0));
            const float32x4_t vd1 = vdupq_n_f32(d * float(sc1)), vm1 = vdupq_n_f32(-dmin * float(m1));
            const uint8x16_t p0 = vld1q_u8(q), p1 = vld1q_u8(q + 16);
            const uint8x16_t lo0 = vandq_u8(p0, mask_lo), lo1 = vandq_u8(p1, mask_lo);
            const uint8x16_t hi0 = vshrq_n_u8(p0, 4),     hi1 = vshrq_n_u8(p1, 4);
            auto store16 = [](bfloat16_t* dp, uint8x16_t v, float32x4_t vd, float32x4_t vm) {
                const uint16x8_t a = vmovl_u8(vget_low_u8(v)), b_ = vmovl_u8(vget_high_u8(v));
                vst1_bf16(dp +  0, vcvt_bf16_f32(vfmaq_f32(vm, vcvtq_f32_u32(vmovl_u16(vget_low_u16(a))),  vd)));
                vst1_bf16(dp +  4, vcvt_bf16_f32(vfmaq_f32(vm, vcvtq_f32_u32(vmovl_u16(vget_high_u16(a))), vd)));
                vst1_bf16(dp +  8, vcvt_bf16_f32(vfmaq_f32(vm, vcvtq_f32_u32(vmovl_u16(vget_low_u16(b_))), vd)));
                vst1_bf16(dp + 12, vcvt_bf16_f32(vfmaq_f32(vm, vcvtq_f32_u32(vmovl_u16(vget_high_u16(b_))),vd)));
            };
            bfloat16_t* go = out + grp * 64;
            store16(go +  0, lo0, vd0, vm0); store16(go + 16, lo1, vd0, vm0);
            store16(go + 32, hi0, vd1, vm1); store16(go + 48, hi1, vd1, vm1);
            q += 32;
        }
    }
}

inline void dequant_q6_k_to_bf16_row(const BlockQ6_K* __restrict src, bfloat16_t* __restrict dst, uint32_t k0, uint32_t k_cnt) noexcept {
    const uint8x16_t m4 = vdupq_n_u8(0x0F);
    const uint8x16_t m3 = vdupq_n_u8(0x03);
    const int8x16_t k32 = vdupq_n_s8(32);
    const uint32_t b_start = k0 >> 8;
    const uint32_t nb = k_cnt >> 8;
    auto store16_s8 = [](bfloat16_t* dp, int8x16_t v, float32x4_t vd) {
        const int16x8_t a = vmovl_s8(vget_low_s8(v)), b_ = vmovl_s8(vget_high_s8(v));
        vst1_bf16(dp +  0, vcvt_bf16_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a))),  vd)));
        vst1_bf16(dp +  4, vcvt_bf16_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(a))), vd)));
        vst1_bf16(dp +  8, vcvt_bf16_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(b_))), vd)));
        vst1_bf16(dp + 12, vcvt_bf16_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(b_))),vd)));
    };
    for (uint32_t b = 0; b < nb; ++b) {
        const BlockQ6_K& blk = src[b_start + b];
        const float d = fp16_to_fp32(blk.d);
        bfloat16_t* out = dst + b * 256u;
        for (int half = 0; half < 2; ++half) {
            const uint8_t* ql = blk.ql + half * 64;
            const uint8_t* qh = blk.qh + half * 32;
            const int8_t*  sc = blk.scales + half * 8;
            bfloat16_t* ho = out + half * 128;
            for (int sub = 0; sub < 2; ++sub) {
                const int l = sub * 16;
                const uint8x16_t ql0 = vld1q_u8(ql + l), ql1 = vld1q_u8(ql + l + 32), qh0 = vld1q_u8(qh + l);
                const int8x16_t q1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0, m4), vshlq_n_u8(vandq_u8(qh0, m3), 4))), k32);
                const int8x16_t q2 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1, m4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qh0, 2), m3), 4))), k32);
                const int8x16_t q3 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qh0, 4), m3), 4))), k32);
                const int8x16_t q4 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1, 4), vshlq_n_u8(vshrq_n_u8(qh0, 6), 4))), k32);
                store16_s8(ho +  0 + l, q1, vdupq_n_f32(d * float(sc[0 + sub])));
                store16_s8(ho + 32 + l, q2, vdupq_n_f32(d * float(sc[2 + sub])));
                store16_s8(ho + 64 + l, q3, vdupq_n_f32(d * float(sc[4 + sub])));
                store16_s8(ho + 96 + l, q4, vdupq_n_f32(d * float(sc[6 + sub])));
            }
        }
    }
}

inline void dequant_q4_1_to_bf16_row(const BlockQ4_1* __restrict src, bfloat16_t* __restrict dst, uint32_t k0, uint32_t k_cnt) noexcept {
    float tmp[32];
    const uint32_t b_start = k0 >> 5;
    const uint32_t nb = k_cnt >> 5;
    for (uint32_t b = 0; b < nb; ++b) {
        dequantize_row_q4_1(src + b_start + b, tmp, 32);
        bfloat16_t* out = dst + b * 32u;
        for (uint32_t i = 0; i < 32u; i += 4u) vst1_bf16(out + i, vcvt_bf16_f32(vld1q_f32(tmp + i)));
    }
}

inline void dequant_q5_0_to_bf16_row(const BlockQ5_0* __restrict src, bfloat16_t* __restrict dst, uint32_t k0, uint32_t k_cnt) noexcept {
    float tmp[32];
    const uint32_t b_start = k0 >> 5;
    const uint32_t nb = k_cnt >> 5;
    for (uint32_t b = 0; b < nb; ++b) {
        dequantize_row_q5_0(src + b_start + b, tmp, 32);
        bfloat16_t* out = dst + b * 32u;
        for (uint32_t i = 0; i < 32u; i += 4u) vst1_bf16(out + i, vcvt_bf16_f32(vld1q_f32(tmp + i)));
    }
}

inline void dequant_q5_1_to_bf16_row(const BlockQ5_1* __restrict src, bfloat16_t* __restrict dst, uint32_t k0, uint32_t k_cnt) noexcept {
    float tmp[32];
    const uint32_t b_start = k0 >> 5;
    const uint32_t nb = k_cnt >> 5;
    for (uint32_t b = 0; b < nb; ++b) {
        dequantize_row_q5_1(src + b_start + b, tmp, 32);
        bfloat16_t* out = dst + b * 32u;
        for (uint32_t i = 0; i < 32u; i += 4u) vst1_bf16(out + i, vcvt_bf16_f32(vld1q_f32(tmp + i)));
    }
}

inline void dequant_q5_k_to_bf16_row(const BlockQ5_K* __restrict src, bfloat16_t* __restrict dst, uint32_t k0, uint32_t k_cnt) noexcept {
    float tmp[256];
    const uint32_t b_start = k0 >> 8;
    const uint32_t nb = k_cnt >> 8;
    for (uint32_t b = 0; b < nb; ++b) {
        dequantize_row_q5_K(src + b_start + b, tmp, 256);
        bfloat16_t* out = dst + b * 256u;
        for (uint32_t i = 0; i < 256u; i += 4u) vst1_bf16(out + i, vcvt_bf16_f32(vld1q_f32(tmp + i)));
    }
}

inline void dequant_q2_k_to_bf16_row(const BlockQ2_K* __restrict src, bfloat16_t* __restrict dst, uint32_t k0, uint32_t k_cnt) noexcept {
    float tmp[256];
    const uint32_t b_start = k0 >> 8;
    const uint32_t nb = k_cnt >> 8;
    for (uint32_t b = 0; b < nb; ++b) {
        dequantize_row_q2_K(src + b_start + b, tmp, 256);
        bfloat16_t* out = dst + b * 256u;
        for (uint32_t i = 0; i < 256u; i += 4u) vst1_bf16(out + i, vcvt_bf16_f32(vld1q_f32(tmp + i)));
    }
}

inline void dequant_q3_k_to_bf16_row(const BlockQ3_K* __restrict src, bfloat16_t* __restrict dst, uint32_t k0, uint32_t k_cnt) noexcept {
    float tmp[256];
    const uint32_t b_start = k0 >> 8;
    const uint32_t nb = k_cnt >> 8;
    for (uint32_t b = 0; b < nb; ++b) {
        dequantize_row_q3_K(src + b_start + b, tmp, 256);
        bfloat16_t* out = dst + b * 256u;
        for (uint32_t i = 0; i < 256u; i += 4u) vst1_bf16(out + i, vcvt_bf16_f32(vld1q_f32(tmp + i)));
    }
}

inline void dequant_iq4_nl_to_bf16_row(const BlockIQ4_NL* __restrict src, bfloat16_t* __restrict dst, uint32_t k0, uint32_t k_cnt) noexcept {
    float tmp[32];
    const uint32_t b_start = k0 >> 5;
    const uint32_t nb = k_cnt >> 5;
    for (uint32_t b = 0; b < nb; ++b) {
        dequantize_row_iq4_nl(src + b_start + b, tmp, 32);
        bfloat16_t* out = dst + b * 32u;
        for (uint32_t i = 0; i < 32u; i += 4u) vst1_bf16(out + i, vcvt_bf16_f32(vld1q_f32(tmp + i)));
    }
}

inline void dequant_iq4_xs_to_bf16_row(const BlockIQ4_XS* __restrict src, bfloat16_t* __restrict dst, uint32_t k0, uint32_t k_cnt) noexcept {
    float tmp[256];
    const uint32_t b_start = k0 >> 8;
    const uint32_t nb = k_cnt >> 8;
    for (uint32_t b = 0; b < nb; ++b) {
        dequantize_row_iq4_xs(src + b_start + b, tmp, 256);
        bfloat16_t* out = dst + b * 256u;
        for (uint32_t i = 0; i < 256u; i += 4u) vst1_bf16(out + i, vcvt_bf16_f32(vld1q_f32(tmp + i)));
    }
}

// Core 8x8 BFMMLA micro-kernel over a packed K-chunk (`k4_cnt` steps of 4 K-elements):
// Both xp (4 x bfloat16x8_t = 64B/step) and wp (4 x bfloat16x8_t = 64B/step) are sequential!
inline void run_bfmmla_8x8_chunk(
    const bfloat16_t* __restrict xp,
    const bfloat16_t* __restrict wp,
    uint32_t k4_cnt,
    float32x4_t c[4][4]
) noexcept {
    for (uint32_t k4 = 0; k4 < k4_cnt; ++k4, xp += 32, wp += 32) {
        const bfloat16x8_t x0 = vld1q_bf16(xp +  0);
        const bfloat16x8_t x1 = vld1q_bf16(xp +  8);
        const bfloat16x8_t x2 = vld1q_bf16(xp + 16);
        const bfloat16x8_t x3 = vld1q_bf16(xp + 24);
        const bfloat16x8_t w0 = vld1q_bf16(wp +  0);
        const bfloat16x8_t w1 = vld1q_bf16(wp +  8);
        const bfloat16x8_t w2 = vld1q_bf16(wp + 16);
        const bfloat16x8_t w3 = vld1q_bf16(wp + 24);

        c[0][0] = vbfmmlaq_f32(c[0][0], x0, w0); c[0][1] = vbfmmlaq_f32(c[0][1], x0, w1);
        c[0][2] = vbfmmlaq_f32(c[0][2], x0, w2); c[0][3] = vbfmmlaq_f32(c[0][3], x0, w3);
        c[1][0] = vbfmmlaq_f32(c[1][0], x1, w0); c[1][1] = vbfmmlaq_f32(c[1][1], x1, w1);
        c[1][2] = vbfmmlaq_f32(c[1][2], x1, w2); c[1][3] = vbfmmlaq_f32(c[1][3], x1, w3);
        c[2][0] = vbfmmlaq_f32(c[2][0], x2, w0); c[2][1] = vbfmmlaq_f32(c[2][1], x2, w1);
        c[2][2] = vbfmmlaq_f32(c[2][2], x2, w2); c[2][3] = vbfmmlaq_f32(c[2][3], x2, w3);
        c[3][0] = vbfmmlaq_f32(c[3][0], x3, w0); c[3][1] = vbfmmlaq_f32(c[3][1], x3, w1);
        c[3][2] = vbfmmlaq_f32(c[3][2], x3, w2); c[3][3] = vbfmmlaq_f32(c[3][3], x3, w3);
    }
}

inline void store_8x8_tile(
    float* __restrict y, uint32_t ldc,
    uint32_t m0, uint32_t M,
    uint32_t n0, uint32_t n_limit,
    const float32x4_t c[4][4],
    float alpha
) noexcept {
    const bool full_n = (n0 + 8u <= n_limit);
    const bool do_scale = (alpha != 1.0f);
    const float32x4_t valpha = vdupq_n_f32(alpha);
    for (uint32_t p = 0; p < 4u; ++p) {
        const uint32_t mr0 = m0 + p * 2u;
        const uint32_t mr1 = mr0 + 1u;
        if (mr0 >= M) break;
        const float32x4_t a0 = do_scale ? vmulq_f32(c[p][0], valpha) : c[p][0];
        const float32x4_t a1 = do_scale ? vmulq_f32(c[p][1], valpha) : c[p][1];
        const float32x4_t a2 = do_scale ? vmulq_f32(c[p][2], valpha) : c[p][2];
        const float32x4_t a3 = do_scale ? vmulq_f32(c[p][3], valpha) : c[p][3];
        if (full_n) {
            float* dst0 = y + static_cast<size_t>(mr0) * ldc + n0;
            vst1_f32(dst0 + 0, vget_low_f32(a0));
            vst1_f32(dst0 + 2, vget_low_f32(a1));
            vst1_f32(dst0 + 4, vget_low_f32(a2));
            vst1_f32(dst0 + 6, vget_low_f32(a3));
            if (mr1 < M) {
                float* dst1 = y + static_cast<size_t>(mr1) * ldc + n0;
                vst1_f32(dst1 + 0, vget_high_f32(a0));
                vst1_f32(dst1 + 2, vget_high_f32(a1));
                vst1_f32(dst1 + 4, vget_high_f32(a2));
                vst1_f32(dst1 + 6, vget_high_f32(a3));
            }
        } else {
            float tmp0[8], tmp1[8];
            vst1_f32(tmp0 + 0, vget_low_f32(a0));  vst1_f32(tmp0 + 2, vget_low_f32(a1));
            vst1_f32(tmp0 + 4, vget_low_f32(a2));  vst1_f32(tmp0 + 6, vget_low_f32(a3));
            vst1_f32(tmp1 + 0, vget_high_f32(a0)); vst1_f32(tmp1 + 2, vget_high_f32(a1));
            vst1_f32(tmp1 + 4, vget_high_f32(a2)); vst1_f32(tmp1 + 6, vget_high_f32(a3));
            const uint32_t nc = n_limit - n0;
            std::memcpy(y + static_cast<size_t>(mr0) * ldc + n0, tmp0, nc * sizeof(float));
            if (mr1 < M) {
                std::memcpy(y + static_cast<size_t>(mr1) * ldc + n0, tmp1, nc * sizeof(float));
            }
        }
    }
}

void pack_strided_f32_to_bf16_panels(
    const float* __restrict x, uint32_t ldx,
    bfloat16_t* __restrict dst,
    uint32_t M, uint32_t K
) noexcept {
    const uint32_t k4_total = (K + 3u) >> 2;
    const bfloat16x4_t zero4 = vdup_n_bf16(vcvth_bf16_f32(0.0f));
    for (uint32_t m0 = 0; m0 < M; m0 += 8u) {
        bfloat16_t* panel = dst + static_cast<size_t>(m0 >> 3) * k4_total * 32u;
        const float* rows[8];
        for (uint32_t i = 0; i < 8u; ++i) {
            rows[i] = (m0 + i < M) ? (x + static_cast<size_t>(m0 + i) * ldx) : nullptr;
        }
        for (uint32_t k4 = 0; k4 < k4_total; ++k4) {
            const uint32_t k = k4 << 2;
            const uint32_t rem = K - k;
            bfloat16_t* out = panel + static_cast<size_t>(k4) * 32u;
            for (uint32_t p = 0; p < 4u; ++p) {
                const bfloat16x4_t r0 = rows[p * 2]     ? load_f32_to_bf16_4(rows[p * 2] + k, rem)     : zero4;
                const bfloat16x4_t r1 = rows[p * 2 + 1] ? load_f32_to_bf16_4(rows[p * 2 + 1] + k, rem) : zero4;
                vst1q_bf16(out + p * 8u, vcombine_bf16(r0, r1));
            }
        }
    }
}

} // namespace

void pack_x_f32_to_bf16_panels(const float* x, uint16_t* x_pack, uint32_t M, uint32_t K) noexcept {
    pack_strided_f32_to_bf16_panels(x, K, reinterpret_cast<bfloat16_t*>(x_pack), M, K);
}

void bfmmla_gemm_strip(
    TensorType w_type,
    const void* w_data,
    const uint16_t* x_pack_u16,
    float* y,
    uint32_t M,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t r0,
    uint32_t r1,
    float alpha
) noexcept {
    const auto* x_pack = reinterpret_cast<const bfloat16_t*>(x_pack_u16);
    const auto* w_base = static_cast<const uint8_t*>(w_data);
    const size_t row_bytes = tensor_row_bytes(w_type, in_dim);
    const uint32_t k4_total = (in_dim + 3u) >> 2;
    const uint32_t m_panels = (M + 7u) >> 3;
    const bfloat16x4_t zero4 = vdup_n_bf16(vcvth_bf16_f32(0.0f));

    // Chunk K in blocks of 512 (multiple of 256 for Q4_K/Q6_K, 32 for Q4_0/Q8_0):
    // 8 rows * 512 BF16 = 8 KB L1-resident panel buffer!
    constexpr uint32_t kChunkK = 512u;
    alignas(64) bfloat16_t wp[8u * kChunkK];
    alignas(64) bfloat16_t qtmp[8u][kChunkK];

    for (uint32_t n = r0; n < r1; n += 8u) {
        const uint32_t n_cnt = std::min<uint32_t>(8u, r1 - n);
        // If in_dim <= kChunkK, pack W once and sweep all M panels with zero partial writes to Y!
        if (in_dim <= kChunkK) {
            const uint32_t k4_cnt = k4_total;
            if (w_type == TensorType::BF16 || w_type == TensorType::F16 || w_type == TensorType::F32) {
                for (uint32_t k4 = 0; k4 < k4_cnt; ++k4) {
                    const uint32_t k = k4 << 2;
                    const uint32_t rem = in_dim - k;
                    bfloat16_t* dst = wp + static_cast<size_t>(k4) * 32u;
                    for (uint32_t p = 0; p < 4u; ++p) {
                        const uint32_t idx0 = p * 2u, idx1 = idx0 + 1u;
                        bfloat16x4_t v0 = zero4, v1 = zero4;
                        if (idx0 < n_cnt) {
                            const uint8_t* rp = w_base + static_cast<size_t>(n + idx0) * row_bytes;
                            if (w_type == TensorType::BF16)     v0 = load_bf16_4(reinterpret_cast<const uint16_t*>(rp) + k, rem);
                            else if (w_type == TensorType::F16) v0 = load_f16_to_bf16_4(reinterpret_cast<const uint16_t*>(rp) + k, rem);
                            else                                v0 = load_f32_to_bf16_4(reinterpret_cast<const float*>(rp) + k, rem);
                        }
                        if (idx1 < n_cnt) {
                            const uint8_t* rp = w_base + static_cast<size_t>(n + idx1) * row_bytes;
                            if (w_type == TensorType::BF16)     v1 = load_bf16_4(reinterpret_cast<const uint16_t*>(rp) + k, rem);
                            else if (w_type == TensorType::F16) v1 = load_f16_to_bf16_4(reinterpret_cast<const uint16_t*>(rp) + k, rem);
                            else                                v1 = load_f32_to_bf16_4(reinterpret_cast<const float*>(rp) + k, rem);
                        }
                        vst1q_bf16(dst + p * 8u, vcombine_bf16(v0, v1));
                    }
                }
            } else {
                for (uint32_t j = 0; j < n_cnt; ++j) {
                    const uint8_t* rp = w_base + static_cast<size_t>(n + j) * row_bytes;
                    if (w_type == TensorType::Q4_0)      dequant_q4_0_to_bf16_row(reinterpret_cast<const BlockQ4_0*>(rp), qtmp[j], 0, in_dim);
                    else if (w_type == TensorType::Q4_1) dequant_q4_1_to_bf16_row(reinterpret_cast<const BlockQ4_1*>(rp), qtmp[j], 0, in_dim);
                    else if (w_type == TensorType::Q5_0) dequant_q5_0_to_bf16_row(reinterpret_cast<const BlockQ5_0*>(rp), qtmp[j], 0, in_dim);
                    else if (w_type == TensorType::Q5_1) dequant_q5_1_to_bf16_row(reinterpret_cast<const BlockQ5_1*>(rp), qtmp[j], 0, in_dim);
                    else if (w_type == TensorType::Q8_0) dequant_q8_0_to_bf16_row(reinterpret_cast<const BlockQ8_0*>(rp), qtmp[j], 0, in_dim);
                    else if (w_type == TensorType::Q2_K) dequant_q2_k_to_bf16_row(reinterpret_cast<const BlockQ2_K*>(rp), qtmp[j], 0, in_dim);
                    else if (w_type == TensorType::Q3_K) dequant_q3_k_to_bf16_row(reinterpret_cast<const BlockQ3_K*>(rp), qtmp[j], 0, in_dim);
                    else if (w_type == TensorType::Q4_K)   dequant_q4_k_to_bf16_row(reinterpret_cast<const BlockQ4_K*>(rp), qtmp[j], 0, in_dim);
                    else if (w_type == TensorType::Q5_K)   dequant_q5_k_to_bf16_row(reinterpret_cast<const BlockQ5_K*>(rp), qtmp[j], 0, in_dim);
                    else if (w_type == TensorType::IQ4_NL) dequant_iq4_nl_to_bf16_row(reinterpret_cast<const BlockIQ4_NL*>(rp), qtmp[j], 0, in_dim);
                    else if (w_type == TensorType::IQ4_XS) dequant_iq4_xs_to_bf16_row(reinterpret_cast<const BlockIQ4_XS*>(rp), qtmp[j], 0, in_dim);
                    else                                   dequant_q6_k_to_bf16_row(reinterpret_cast<const BlockQ6_K*>(rp), qtmp[j], 0, in_dim);
                }
                for (uint32_t j = n_cnt; j < 8u; ++j) std::memset(qtmp[j], 0, in_dim * sizeof(bfloat16_t));
                for (uint32_t k4 = 0; k4 < k4_cnt; ++k4) {
                    const uint32_t k = k4 << 2;
                    bfloat16_t* dst = wp + static_cast<size_t>(k4) * 32u;
                    for (uint32_t p = 0; p < 4u; ++p) {
                        vst1q_bf16(dst + p * 8u, vcombine_bf16(vld1_bf16(qtmp[p * 2] + k), vld1_bf16(qtmp[p * 2 + 1] + k)));
                    }
                }
            }
            for (uint32_t mp = 0; mp < m_panels; ++mp) {
                float32x4_t c[4][4] {};
                for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) c[i][j] = vdupq_n_f32(0.0f);
                run_bfmmla_8x8_chunk(x_pack + static_cast<size_t>(mp) * k4_total * 32u, wp, k4_cnt, c);
                store_8x8_tile(y, out_dim, mp * 8u, M, n, r1, c, alpha);
            }
        } else {
            // Large K > 512: chunk K into L1-resident 512-wide strips and accumulate into Y!
            for (uint32_t kb = 0; kb < in_dim; kb += kChunkK) {
                const uint32_t kc = std::min<uint32_t>(kChunkK, in_dim - kb);
                const uint32_t k4_off = kb >> 2;
                const uint32_t k4_cnt = (kc + 3u) >> 2;
                if (w_type == TensorType::BF16 || w_type == TensorType::F16 || w_type == TensorType::F32) {
                    for (uint32_t k4 = 0; k4 < k4_cnt; ++k4) {
                        const uint32_t k = kb + (k4 << 2);
                        const uint32_t rem = in_dim - k;
                        bfloat16_t* dst = wp + static_cast<size_t>(k4) * 32u;
                        for (uint32_t p = 0; p < 4u; ++p) {
                            const uint32_t idx0 = p * 2u, idx1 = idx0 + 1u;
                            bfloat16x4_t v0 = zero4, v1 = zero4;
                            if (idx0 < n_cnt) {
                                const uint8_t* rp = w_base + static_cast<size_t>(n + idx0) * row_bytes;
                                if (w_type == TensorType::BF16)     v0 = load_bf16_4(reinterpret_cast<const uint16_t*>(rp) + k, rem);
                                else if (w_type == TensorType::F16) v0 = load_f16_to_bf16_4(reinterpret_cast<const uint16_t*>(rp) + k, rem);
                                else                                v0 = load_f32_to_bf16_4(reinterpret_cast<const float*>(rp) + k, rem);
                            }
                            if (idx1 < n_cnt) {
                                const uint8_t* rp = w_base + static_cast<size_t>(n + idx1) * row_bytes;
                                if (w_type == TensorType::BF16)     v1 = load_bf16_4(reinterpret_cast<const uint16_t*>(rp) + k, rem);
                                else if (w_type == TensorType::F16) v1 = load_f16_to_bf16_4(reinterpret_cast<const uint16_t*>(rp) + k, rem);
                                else                                v1 = load_f32_to_bf16_4(reinterpret_cast<const float*>(rp) + k, rem);
                            }
                            vst1q_bf16(dst + p * 8u, vcombine_bf16(v0, v1));
                        }
                    }
                } else {
                    for (uint32_t j = 0; j < n_cnt; ++j) {
                        const uint8_t* rp = w_base + static_cast<size_t>(n + j) * row_bytes;
                        if (w_type == TensorType::Q4_0)      dequant_q4_0_to_bf16_row(reinterpret_cast<const BlockQ4_0*>(rp), qtmp[j], kb, kc);
                        else if (w_type == TensorType::Q4_1) dequant_q4_1_to_bf16_row(reinterpret_cast<const BlockQ4_1*>(rp), qtmp[j], kb, kc);
                        else if (w_type == TensorType::Q5_0) dequant_q5_0_to_bf16_row(reinterpret_cast<const BlockQ5_0*>(rp), qtmp[j], kb, kc);
                        else if (w_type == TensorType::Q5_1) dequant_q5_1_to_bf16_row(reinterpret_cast<const BlockQ5_1*>(rp), qtmp[j], kb, kc);
                        else if (w_type == TensorType::Q8_0) dequant_q8_0_to_bf16_row(reinterpret_cast<const BlockQ8_0*>(rp), qtmp[j], kb, kc);
                        else if (w_type == TensorType::Q2_K) dequant_q2_k_to_bf16_row(reinterpret_cast<const BlockQ2_K*>(rp), qtmp[j], kb, kc);
                        else if (w_type == TensorType::Q3_K) dequant_q3_k_to_bf16_row(reinterpret_cast<const BlockQ3_K*>(rp), qtmp[j], kb, kc);
                        else if (w_type == TensorType::Q4_K)   dequant_q4_k_to_bf16_row(reinterpret_cast<const BlockQ4_K*>(rp), qtmp[j], kb, kc);
                        else if (w_type == TensorType::Q5_K)   dequant_q5_k_to_bf16_row(reinterpret_cast<const BlockQ5_K*>(rp), qtmp[j], kb, kc);
                        else if (w_type == TensorType::IQ4_NL) dequant_iq4_nl_to_bf16_row(reinterpret_cast<const BlockIQ4_NL*>(rp), qtmp[j], kb, kc);
                        else if (w_type == TensorType::IQ4_XS) dequant_iq4_xs_to_bf16_row(reinterpret_cast<const BlockIQ4_XS*>(rp), qtmp[j], kb, kc);
                        else                                   dequant_q6_k_to_bf16_row(reinterpret_cast<const BlockQ6_K*>(rp), qtmp[j], kb, kc);
                    }
                    for (uint32_t j = n_cnt; j < 8u; ++j) std::memset(qtmp[j], 0, kc * sizeof(bfloat16_t));
                    for (uint32_t k4 = 0; k4 < k4_cnt; ++k4) {
                        const uint32_t k = k4 << 2;
                        bfloat16_t* dst = wp + static_cast<size_t>(k4) * 32u;
                        for (uint32_t p = 0; p < 4u; ++p) {
                            vst1q_bf16(dst + p * 8u, vcombine_bf16(vld1_bf16(qtmp[p * 2] + k), vld1_bf16(qtmp[p * 2 + 1] + k)));
                        }
                    }
                }

                const bool first_k = (kb == 0u);
                const bool last_k  = (kb + kc >= in_dim);
                for (uint32_t mp = 0; mp < m_panels; ++mp) {
                    float32x4_t c[4][4] {};
                    if (first_k) {
                        for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) c[i][j] = vdupq_n_f32(0.0f);
                    } else {
                        const uint32_t m0 = mp * 8u;
                        const bool full_n = (n + 8u <= r1);
                        for (uint32_t p = 0; p < 4u; ++p) {
                            const uint32_t mr0 = m0 + p * 2u, mr1 = mr0 + 1u;
                            if (mr0 >= M) {
                                for (int j = 0; j < 4; ++j) c[p][j] = vdupq_n_f32(0.0f);
                                continue;
                            }
                            if (full_n) {
                                const float* s0 = y + static_cast<size_t>(mr0) * out_dim + n;
                                const float* s1 = (mr1 < M) ? (y + static_cast<size_t>(mr1) * out_dim + n) : nullptr;
                                for (uint32_t j = 0; j < 4u; ++j) {
                                    const float32x2_t lo = vld1_f32(s0 + j * 2u);
                                    const float32x2_t hi = s1 ? vld1_f32(s1 + j * 2u) : vdup_n_f32(0.0f);
                                    c[p][j] = vcombine_f32(lo, hi);
                                }
                            } else {
                                float t0[8] = {}, t1[8] = {};
                                const uint32_t nc = r1 - n;
                                std::memcpy(t0, y + static_cast<size_t>(mr0) * out_dim + n, nc * sizeof(float));
                                if (mr1 < M) std::memcpy(t1, y + static_cast<size_t>(mr1) * out_dim + n, nc * sizeof(float));
                                for (uint32_t j = 0; j < 4u; ++j) {
                                    c[p][j] = vcombine_f32(vld1_f32(t0 + j * 2u), vld1_f32(t1 + j * 2u));
                                }
                            }
                        }
                    }
                    run_bfmmla_8x8_chunk(x_pack + (static_cast<size_t>(mp) * k4_total + k4_off) * 32u, wp, k4_cnt, c);
                    store_8x8_tile(y, out_dim, mp * 8u, M, n, r1, c, last_k ? alpha : 1.0f);
                }
            }
        }
    }
}

void bfmmla_sgemm_nt_strided(
    const float* A, uint32_t lda,
    const float* B, uint32_t ldb,
    float* C, uint32_t ldc,
    uint32_t M, uint32_t N, uint32_t K,
    float alpha,
    uint16_t* a_pack_scratch
) noexcept {
    auto* a_pack = reinterpret_cast<bfloat16_t*>(a_pack_scratch);
    pack_strided_f32_to_bf16_panels(A, lda, a_pack, M, K);

    const uint32_t k4_total = (K + 3u) >> 2;
    const uint32_t m_panels = (M + 7u) >> 3;
    const bfloat16x4_t zero4 = vdup_n_bf16(vcvth_bf16_f32(0.0f));
    constexpr uint32_t kChunkK = 512u;
    alignas(64) bfloat16_t wp[8u * kChunkK];

    for (uint32_t n = 0; n < N; n += 8u) {
        const uint32_t n_cnt = std::min<uint32_t>(8u, N - n);
        for (uint32_t kb = 0; kb < K; kb += kChunkK) {
            const uint32_t kc = std::min<uint32_t>(kChunkK, K - kb);
            const uint32_t k4_off = kb >> 2;
            const uint32_t k4_cnt = (kc + 3u) >> 2;
            for (uint32_t k4 = 0; k4 < k4_cnt; ++k4) {
                const uint32_t k = kb + (k4 << 2);
                const uint32_t rem = K - k;
                bfloat16_t* dst = wp + static_cast<size_t>(k4) * 32u;
                for (uint32_t p = 0; p < 4u; ++p) {
                    const bfloat16x4_t v0 = (p * 2u < n_cnt)
                        ? load_f32_to_bf16_4(B + static_cast<size_t>(n + p * 2u) * ldb + k, rem) : zero4;
                    const bfloat16x4_t v1 = (p * 2u + 1u < n_cnt)
                        ? load_f32_to_bf16_4(B + static_cast<size_t>(n + p * 2u + 1u) * ldb + k, rem) : zero4;
                    vst1q_bf16(dst + p * 8u, vcombine_bf16(v0, v1));
                }
            }
            const bool first_k = (kb == 0u);
            const bool last_k  = (kb + kc >= K);
            for (uint32_t mp = 0; mp < m_panels; ++mp) {
                float32x4_t c[4][4] {};
                if (first_k) {
                    for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) c[i][j] = vdupq_n_f32(0.0f);
                } else {
                    const uint32_t m0 = mp * 8u;
                    for (uint32_t p = 0; p < 4u; ++p) {
                        const uint32_t mr0 = m0 + p * 2u, mr1 = mr0 + 1u;
                        float t0[8] = {}, t1[8] = {};
                        if (mr0 < M) std::memcpy(t0, C + static_cast<size_t>(mr0) * ldc + n, n_cnt * sizeof(float));
                        if (mr1 < M) std::memcpy(t1, C + static_cast<size_t>(mr1) * ldc + n, n_cnt * sizeof(float));
                        for (uint32_t j = 0; j < 4u; ++j) {
                            c[p][j] = vcombine_f32(vld1_f32(t0 + j * 2u), vld1_f32(t1 + j * 2u));
                        }
                    }
                }
                run_bfmmla_8x8_chunk(a_pack + (static_cast<size_t>(mp) * k4_total + k4_off) * 32u, wp, k4_cnt, c);
                store_8x8_tile(C, ldc, mp * 8u, M, n, N, c, last_k ? alpha : 1.0f);
            }
        }
    }
}

void bfmmla_sgemm_nn_strided(
    const float* A, uint32_t lda,
    const float* B, uint32_t ldb,
    float* C, uint32_t ldc,
    uint32_t M, uint32_t N, uint32_t K,
    uint16_t* a_pack_scratch
) noexcept {
    auto* a_pack = reinterpret_cast<bfloat16_t*>(a_pack_scratch);
    pack_strided_f32_to_bf16_panels(A, lda, a_pack, M, K);

    const uint32_t k4_total = (K + 3u) >> 2;
    const uint32_t m_panels = (M + 7u) >> 3;
    constexpr uint32_t kChunkK = 512u;
    alignas(64) bfloat16_t wp[8u * kChunkK];

    for (uint32_t n = 0; n < N; n += 8u) {
        const uint32_t n_cnt = std::min<uint32_t>(8u, N - n);
        for (uint32_t kb = 0; kb < K; kb += kChunkK) {
            const uint32_t kc = std::min<uint32_t>(kChunkK, K - kb);
            const uint32_t k4_off = kb >> 2;
            const uint32_t k4_cnt = (kc + 3u) >> 2;
            // Pack B[kb..kb+kc, n..n+8] (row-major in B -> transposed into 2x4 BF16 panels)
            for (uint32_t k4 = 0; k4 < k4_cnt; ++k4) {
                const uint32_t k0 = kb + (k4 << 2);
                float col[8][4] = {};
                for (uint32_t dk = 0; dk < 4u && (k0 + dk) < K; ++dk) {
                    const float* brow = B + static_cast<size_t>(k0 + dk) * ldb + n;
                    for (uint32_t j = 0; j < n_cnt; ++j) col[j][dk] = brow[j];
                }
                bfloat16_t* dst = wp + static_cast<size_t>(k4) * 32u;
                for (uint32_t p = 0; p < 4u; ++p) {
                    const bfloat16x4_t v0 = vcvt_bf16_f32(vld1q_f32(col[p * 2u]));
                    const bfloat16x4_t v1 = vcvt_bf16_f32(vld1q_f32(col[p * 2u + 1u]));
                    vst1q_bf16(dst + p * 8u, vcombine_bf16(v0, v1));
                }
            }
            const bool first_k = (kb == 0u);
            for (uint32_t mp = 0; mp < m_panels; ++mp) {
                float32x4_t c[4][4] {};
                if (first_k) {
                    for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) c[i][j] = vdupq_n_f32(0.0f);
                } else {
                    const uint32_t m0 = mp * 8u;
                    for (uint32_t p = 0; p < 4u; ++p) {
                        const uint32_t mr0 = m0 + p * 2u, mr1 = mr0 + 1u;
                        float t0[8] = {}, t1[8] = {};
                        if (mr0 < M) std::memcpy(t0, C + static_cast<size_t>(mr0) * ldc + n, n_cnt * sizeof(float));
                        if (mr1 < M) std::memcpy(t1, C + static_cast<size_t>(mr1) * ldc + n, n_cnt * sizeof(float));
                        for (uint32_t j = 0; j < 4u; ++j) {
                            c[p][j] = vcombine_f32(vld1_f32(t0 + j * 2u), vld1_f32(t1 + j * 2u));
                        }
                    }
                }
                run_bfmmla_8x8_chunk(a_pack + (static_cast<size_t>(mp) * k4_total + k4_off) * 32u, wp, k4_cnt, c);
                store_8x8_tile(C, ldc, mp * 8u, M, n, N, c, 1.0f);
            }
        }
    }
}

#elif defined(__aarch64__) || defined(_M_ARM64)

// Stubs when compiled without +bf16+fp16 (e.g. Apple/SwiftPM or non-bf16 builds); never called at runtime.
float dot_f16_f32_fp16hw(const uint16_t* w, const float* x, uint32_t n) noexcept {
    float s = 0.0f;
    for (uint32_t i = 0; i < n; ++i) s += fp16_to_fp32(w[i]) * x[i];
    return s;
}
void dequantize_row_f16_fp16hw(const uint16_t* src, float* dst, uint32_t n) noexcept {
    for (uint32_t i = 0; i < n; ++i) dst[i] = fp16_to_fp32(src[i]);
}
void pack_x_f32_to_bf16_panels(const float*, uint16_t*, uint32_t, uint32_t) noexcept {}
void bfmmla_gemm_strip(TensorType, const void*, const uint16_t*, float*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float) noexcept {}
void bfmmla_sgemm_nt_strided(const float*, uint32_t, const float*, uint32_t, float*, uint32_t, uint32_t, uint32_t, uint32_t, float, uint16_t*) noexcept {}
void bfmmla_sgemm_nn_strided(const float*, uint32_t, const float*, uint32_t, float*, uint32_t, uint32_t, uint32_t, uint32_t, uint16_t*) noexcept {}

#endif

} // namespace pocketrt
