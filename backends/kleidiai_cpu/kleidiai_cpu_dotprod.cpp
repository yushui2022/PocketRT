#include "kleidiai_cpu_dotprod.hpp"

#if (defined(__aarch64__) || defined(_M_ARM64)) && (defined(__ANDROID__) || defined(__linux__))
#  include <sys/auxv.h>
#  include <asm/hwcap.h>
#elif (defined(__aarch64__) || defined(_M_ARM64)) && defined(__APPLE__)
#  include <sys/sysctl.h>
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
#  include <arm_neon.h>
#endif

namespace pocketrt {

bool has_runtime_arm_dotprod() noexcept {
#if (defined(__aarch64__) || defined(_M_ARM64)) && defined(__APPLE__) && defined(__clang__)
    static const bool cached = []() noexcept {
        int32_t v = 0;
        size_t sz = sizeof(v);
        if (::sysctlbyname("hw.optional.arm.FEAT_DotProd", &v, &sz, nullptr, 0) == 0) {
            return v != 0;
        }
        return false;
    }();
    return cached;
#elif (defined(__aarch64__) || defined(_M_ARM64)) && defined(__ARM_FEATURE_DOTPROD) && (defined(__ANDROID__) || defined(__linux__))
    static const bool cached = []() noexcept {
#  ifdef HWCAP_ASIMDDP
        return (::getauxval(AT_HWCAP) & HWCAP_ASIMDDP) != 0;
#  else
        return (::getauxval(AT_HWCAP) & (1UL << 20)) != 0;
#  endif
    }();
    return cached;
#elif (defined(__aarch64__) || defined(_M_ARM64)) && defined(__ARM_FEATURE_DOTPROD)
    return true;
#else
    return false;
#endif
}

bool has_runtime_arm_i8mm() noexcept {
#if (defined(__aarch64__) || defined(_M_ARM64)) && defined(__APPLE__)
    static const bool cached = []() noexcept {
        int32_t v = 0;
        size_t sz = sizeof(v);
        if (::sysctlbyname("hw.optional.arm.FEAT_I8MM", &v, &sz, nullptr, 0) == 0) {
            return v != 0;
        }
        return false;
    }();
    return cached;
#elif (defined(__aarch64__) || defined(_M_ARM64)) && (defined(__ANDROID__) || defined(__linux__))
    static const bool cached = []() noexcept {
#  ifdef HWCAP2_I8MM
        return (::getauxval(AT_HWCAP2) & HWCAP2_I8MM) != 0;
#  else
        return (::getauxval(AT_HWCAP2) & (1UL << 13)) != 0;
#  endif
    }();
    return cached;
#else
    return false;
#endif
}

// Compiled with -march=armv8.2-a+dotprod on Arm64 Android/Linux, and target("dotprod") attribute on Apple Clang
// (so remote iOS 16+ SwiftPM builds enable SDOT with zero unsafeFlags!), strictly gated by has_runtime_arm_dotprod().
#if (defined(__aarch64__) || defined(_M_ARM64)) && (defined(__ARM_FEATURE_DOTPROD) || (defined(__APPLE__) && defined(__clang__)))
#if defined(__APPLE__) && defined(__clang__) && !defined(__ARM_FEATURE_DOTPROD)
#pragma clang attribute push (__attribute__((target("dotprod"))), apply_to=function)
#define POCKETRT_PUSHED_DOTPROD_ATTR 1
#endif

float dot_q8_0_q8_0_1r_dp(const BlockQ8_0* __restrict w, const BlockQ8_0* __restrict x, const float* __restrict xd, uint32_t nb) noexcept {
    float32x4_t acc_f = vdupq_n_f32(0.0f);
    uint32_t b = 0;
    for (; b + 3 < nb; b += 4) {
        int32x4_t i0 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(w[b + 0].qs), vld1q_s8(x[b + 0].qs));
        i0 = vdotq_s32(i0, vld1q_s8(w[b + 0].qs + 16), vld1q_s8(x[b + 0].qs + 16));
        int32x4_t i1 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(w[b + 1].qs), vld1q_s8(x[b + 1].qs));
        i1 = vdotq_s32(i1, vld1q_s8(w[b + 1].qs + 16), vld1q_s8(x[b + 1].qs + 16));
        int32x4_t i2 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(w[b + 2].qs), vld1q_s8(x[b + 2].qs));
        i2 = vdotq_s32(i2, vld1q_s8(w[b + 2].qs + 16), vld1q_s8(x[b + 2].qs + 16));
        int32x4_t i3 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(w[b + 3].qs), vld1q_s8(x[b + 3].qs));
        i3 = vdotq_s32(i3, vld1q_s8(w[b + 3].qs + 16), vld1q_s8(x[b + 3].qs + 16));

        const float sums[4] = {
            static_cast<float>(vaddvq_s32(i0)) * (fp16_to_fp32(w[b + 0].d) * (xd ? xd[b + 0] : fp16_to_fp32(x[b + 0].d))),
            static_cast<float>(vaddvq_s32(i1)) * (fp16_to_fp32(w[b + 1].d) * (xd ? xd[b + 1] : fp16_to_fp32(x[b + 1].d))),
            static_cast<float>(vaddvq_s32(i2)) * (fp16_to_fp32(w[b + 2].d) * (xd ? xd[b + 2] : fp16_to_fp32(x[b + 2].d))),
            static_cast<float>(vaddvq_s32(i3)) * (fp16_to_fp32(w[b + 3].d) * (xd ? xd[b + 3] : fp16_to_fp32(x[b + 3].d))),
        };
        acc_f = vaddq_f32(acc_f, vld1q_f32(sums));
    }
    float tail = vaddvq_f32(acc_f);
    for (; b < nb; ++b) {
        int32x4_t i0 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(w[b].qs), vld1q_s8(x[b].qs));
        i0 = vdotq_s32(i0, vld1q_s8(w[b].qs + 16), vld1q_s8(x[b].qs + 16));
        const float sx = xd ? xd[b] : fp16_to_fp32(x[b].d);
        tail += static_cast<float>(vaddvq_s32(i0)) * (fp16_to_fp32(w[b].d) * sx);
    }
    return tail;
}

void dot_q8_0_q8_0_2r_dp(
    const BlockQ8_0* __restrict w0, const BlockQ8_0* __restrict w1,
    const BlockQ8_0* __restrict x, const float* __restrict xd,
    uint32_t nb, float& out0, float& out1
) noexcept {
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        const int8x16_t x0 = vld1q_s8(x[b].qs);
        const int8x16_t x1 = vld1q_s8(x[b].qs + 16);
        const float sxb = xd[b];
        int32x4_t i0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w0[b].qs), x0), vld1q_s8(w0[b].qs + 16), x1);
        int32x4_t i1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w1[b].qs), x0), vld1q_s8(w1[b].qs + 16), x1);
        acc0 += static_cast<float>(vaddvq_s32(i0)) * (fp16_to_fp32(w0[b].d) * sxb);
        acc1 += static_cast<float>(vaddvq_s32(i1)) * (fp16_to_fp32(w1[b].d) * sxb);
    }
    out0 = acc0;
    out1 = acc1;
}

void dot_q8_0_q8_0_2m_dp(
    const BlockQ8_0* __restrict w,
    const BlockQ8_0* __restrict x0, const BlockQ8_0* __restrict x1,
    const float* __restrict xd0, const float* __restrict xd1,
    uint32_t nb, float out[2]
) noexcept {
    float a0 = 0.0f, a1 = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        const float wd = fp16_to_fp32(w[b].d);
        const int8x16_t wlo = vld1q_s8(w[b].qs);
        const int8x16_t whi = vld1q_s8(w[b].qs + 16);
        int32x4_t i0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), wlo, vld1q_s8(x0[b].qs)), whi, vld1q_s8(x0[b].qs + 16));
        int32x4_t i1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), wlo, vld1q_s8(x1[b].qs)), whi, vld1q_s8(x1[b].qs + 16));
        a0 += static_cast<float>(vaddvq_s32(i0)) * (wd * xd0[b]);
        a1 += static_cast<float>(vaddvq_s32(i1)) * (wd * xd1[b]);
    }
    out[0] = a0; out[1] = a1;
}

void dot_q8_0_q8_0_4m_dp(
    const BlockQ8_0* __restrict w,
    const BlockQ8_0* __restrict x0, const BlockQ8_0* __restrict x1,
    const BlockQ8_0* __restrict x2, const BlockQ8_0* __restrict x3,
    const float* __restrict xd0, const float* __restrict xd1,
    const float* __restrict xd2, const float* __restrict xd3,
    uint32_t nb, float out[4]
) noexcept {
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
        const float xd_arr[4] = {xd0[b], xd1[b], xd2[b], xd3[b]};
        acc = vfmaq_f32(acc, vcvtq_f32_s32(sum4), vmulq_f32(vdupq_n_f32(wd), vld1q_f32(xd_arr)));
    }
    vst1q_f32(out, acc);
}

float dot_q4_0_q8_0_1r_dp(const BlockQ4_0* __restrict w, const BlockQ8_0* __restrict x, const float* __restrict xd, uint32_t nb) noexcept {
    const uint8x16_t mask_low = vdupq_n_u8(0x0F);
    const int8x16_t offset_m8 = vdupq_n_s8(-8);
    float acc = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8x16_t packed = vld1q_u8(w[b].qs);
        const int8x16_t w_lo = vaddq_s8(vreinterpretq_s8_u8(vandq_u8(packed, mask_low)), offset_m8);
        const int8x16_t w_hi = vaddq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), offset_m8);
        const float sx = xd ? xd[b] : fp16_to_fp32(x[b].d);
        int32x4_t isum = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w_lo, vld1q_s8(x[b].qs)), w_hi, vld1q_s8(x[b].qs + 16));
        acc += static_cast<float>(vaddvq_s32(isum)) * (fp16_to_fp32(w[b].d) * sx);
    }
    return acc;
}

void dot_q4_0_q8_0_2r_dp(
    const BlockQ4_0* __restrict w0, const BlockQ4_0* __restrict w1,
    const BlockQ8_0* __restrict x, const float* __restrict xd,
    uint32_t nb, float& out0, float& out1
) noexcept {
    const uint8x16_t mask_low = vdupq_n_u8(0x0F);
    const int8x16_t offset_m8 = vdupq_n_s8(-8);
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        const int8x16_t x_lo = vld1q_s8(x[b].qs);
        const int8x16_t x_hi = vld1q_s8(x[b].qs + 16);
        const float sxb = xd[b];
        const uint8x16_t p0 = vld1q_u8(w0[b].qs);
        const uint8x16_t p1 = vld1q_u8(w1[b].qs);
        const int8x16_t w0_lo = vaddq_s8(vreinterpretq_s8_u8(vandq_u8(p0, mask_low)), offset_m8);
        const int8x16_t w0_hi = vaddq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p0, 4)), offset_m8);
        const int8x16_t w1_lo = vaddq_s8(vreinterpretq_s8_u8(vandq_u8(p1, mask_low)), offset_m8);
        const int8x16_t w1_hi = vaddq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p1, 4)), offset_m8);
        int32x4_t i0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0_lo, x_lo), w0_hi, x_hi);
        int32x4_t i1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w1_lo, x_lo), w1_hi, x_hi);
        acc0 += static_cast<float>(vaddvq_s32(i0)) * (fp16_to_fp32(w0[b].d) * sxb);
        acc1 += static_cast<float>(vaddvq_s32(i1)) * (fp16_to_fp32(w1[b].d) * sxb);
    }
    out0 = acc0;
    out1 = acc1;
}

void dot_q4_0_q8_0_2m_dp(
    const BlockQ4_0* __restrict w,
    const BlockQ8_0* __restrict x0, const BlockQ8_0* __restrict x1,
    const float* __restrict xd0, const float* __restrict xd1,
    uint32_t nb, float out[2]
) noexcept {
    const uint8x16_t mask_low = vdupq_n_u8(0x0F);
    const int8x16_t offset_m8 = vdupq_n_s8(-8);
    float a0 = 0.0f, a1 = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        const float wd = fp16_to_fp32(w[b].d);
        const uint8x16_t packed = vld1q_u8(w[b].qs);
        const int8x16_t w_lo = vaddq_s8(vreinterpretq_s8_u8(vandq_u8(packed, mask_low)), offset_m8);
        const int8x16_t w_hi = vaddq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), offset_m8);
        int32x4_t i0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w_lo, vld1q_s8(x0[b].qs)), w_hi, vld1q_s8(x0[b].qs + 16));
        int32x4_t i1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w_lo, vld1q_s8(x1[b].qs)), w_hi, vld1q_s8(x1[b].qs + 16));
        a0 += static_cast<float>(vaddvq_s32(i0)) * (wd * xd0[b]);
        a1 += static_cast<float>(vaddvq_s32(i1)) * (wd * xd1[b]);
    }
    out[0] = a0; out[1] = a1;
}

void dot_q4_0_q8_0_4m_dp(
    const BlockQ4_0* __restrict w,
    const BlockQ8_0* __restrict x0, const BlockQ8_0* __restrict x1,
    const BlockQ8_0* __restrict x2, const BlockQ8_0* __restrict x3,
    const float* __restrict xd0, const float* __restrict xd1,
    const float* __restrict xd2, const float* __restrict xd3,
    uint32_t nb, float out[4]
) noexcept {
    const uint8x16_t mask_low = vdupq_n_u8(0x0F);
    const int8x16_t offset_m8 = vdupq_n_s8(-8);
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
        const float xd_arr[4] = {xd0[b], xd1[b], xd2[b], xd3[b]};
        acc = vfmaq_f32(acc, vcvtq_f32_s32(sum4), vmulq_f32(vdupq_n_f32(wd), vld1q_f32(xd_arr)));
    }
    vst1q_f32(out, acc);
}

float dot_q6_k_q8_0_1r_dp(const BlockQ6_K* __restrict w, const BlockQ8_0* __restrict x, const float* __restrict xd, uint32_t nb256) noexcept {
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
                const uint8x16_t ql0 = vld1q_u8(ql + l), ql1 = vld1q_u8(ql + l + 32), qh0 = vld1q_u8(qh + l);
                const int8x16_t qs[4] = {
                    vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0, m4), vshlq_n_u8(vandq_u8(qh0, m3), 4))), k32),
                    vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1, m4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qh0, 2), m3), 4))), k32),
                    vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qh0, 4), m3), 4))), k32),
                    vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1, 4), vshlq_n_u8(vshrq_n_u8(qh0, 6), 4))), k32),
                };
                const int sub = l >> 4;
                for (int k = 0; k < 4; ++k) {
                    const int32_t isum = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), qs[k], vld1q_s8(xb[xbase + k].qs + l)));
                    acc += static_cast<float>(sc[2 * k + sub] * isum) * xdb[xbase + k];
                }
            }
        }
        total += fp16_to_fp32(blk.d) * acc;
    }
    return total;
}

void dot_q6_k_q8_0_2r_dp(
    const BlockQ6_K* __restrict w0, const BlockQ6_K* __restrict w1,
    const BlockQ8_0* __restrict x, const float* __restrict xd,
    uint32_t nb256, float& out0, float& out1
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
            const uint8_t* ql0p = b0.ql + half * 64, *qh0p = b0.qh + half * 32;
            const int8_t*  sc0p = b0.scales + half * 8;
            const uint8_t* ql1p = b1.ql + half * 64, *qh1p = b1.qh + half * 32;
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

                const int32x4_t sa = vpaddq_s32(
                    vpaddq_s32(vdotq_s32(vdupq_n_s32(0), qa0, xv0), vdotq_s32(vdupq_n_s32(0), qa1, xv1)),
                    vpaddq_s32(vdotq_s32(vdupq_n_s32(0), qa2, xv2), vdotq_s32(vdupq_n_s32(0), qa3, xv3)));
                const int32x4_t sb = vpaddq_s32(
                    vpaddq_s32(vdotq_s32(vdupq_n_s32(0), qb0, xv0), vdotq_s32(vdupq_n_s32(0), qb1, xv1)),
                    vpaddq_s32(vdotq_s32(vdupq_n_s32(0), qb2, xv2), vdotq_s32(vdupq_n_s32(0), qb3, xv3)));
                acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vmulq_s32(sa, sc0_sub[sub])), vxd);
                acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vmulq_s32(sb, sc1_sub[sub])), vxd);
            }
        }
        tot0 += fp16_to_fp32(b0.d) * vaddvq_f32(acc0);
        tot1 += fp16_to_fp32(b1.d) * vaddvq_f32(acc1);
    }
    out0 = tot0; out1 = tot1;
}

void dot_q6_k_q8_0_4r_dp(
    const BlockQ6_K* __restrict w0, const BlockQ6_K* __restrict w1,
    const BlockQ6_K* __restrict w2, const BlockQ6_K* __restrict w3,
    const BlockQ8_0* __restrict x, const float* __restrict xd,
    uint32_t nb256, float& out0, float& out1, float& out2, float& out3
) noexcept {
    float32x4_t tot = vdupq_n_f32(0.0f);
    const uint8x16_t m4 = vdupq_n_u8(0x0F);
    const uint8x16_t m3 = vdupq_n_u8(0x03);
    const int8x16_t  k32 = vdupq_n_s8(32);
    const BlockQ6_K* ws[4] = {w0, w1, w2, w3};
    for (uint32_t b = 0; b < nb256; ++b) {
        const BlockQ8_0* xb = x + static_cast<size_t>(b) * 8;
        const float* xdb = xd + static_cast<size_t>(b) * 8;
        float32x4_t acc[4] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
        for (int half = 0; half < 2; ++half) {
            const int xbase = half * 4;
            const float32x4_t vxd = vld1q_f32(xdb + xbase);
            int32x4_t sc_sub[4][2];
            for (int r = 0; r < 4; ++r) {
                const int16x8_t sc16 = vmovl_s8(vld1_s8(ws[r][b].scales + half * 8));
                const int16x4x2_t uz = vuzp_s16(vget_low_s16(sc16), vget_high_s16(sc16));
                sc_sub[r][0] = vmovl_s16(uz.val[0]);
                sc_sub[r][1] = vmovl_s16(uz.val[1]);
            }
            for (int sub = 0; sub < 2; ++sub) {
                const int l = sub * 16;
                const int8x16_t xv0 = vld1q_s8(xb[xbase + 0].qs + l);
                const int8x16_t xv1 = vld1q_s8(xb[xbase + 1].qs + l);
                const int8x16_t xv2 = vld1q_s8(xb[xbase + 2].qs + l);
                const int8x16_t xv3 = vld1q_s8(xb[xbase + 3].qs + l);
                for (int r = 0; r < 4; ++r) {
                    const uint8_t* qlp = ws[r][b].ql + half * 64 + l;
                    const uint8_t* qhp = ws[r][b].qh + half * 32 + l;
                    const uint8x16_t ql0 = vld1q_u8(qlp), ql1 = vld1q_u8(qlp + 32), qh = vld1q_u8(qhp);
                    const int8x16_t q0 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0, m4), vshlq_n_u8(vandq_u8(qh, m3), 4))), k32);
                    const int8x16_t q1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1, m4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qh, 2), m3), 4))), k32);
                    const int8x16_t q2 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qh, 4), m3), 4))), k32);
                    const int8x16_t q3 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1, 4), vshlq_n_u8(vshrq_n_u8(qh, 6), 4))), k32);
                    const int32x4_t sr = vpaddq_s32(
                        vpaddq_s32(vdotq_s32(vdupq_n_s32(0), q0, xv0), vdotq_s32(vdupq_n_s32(0), q1, xv1)),
                        vpaddq_s32(vdotq_s32(vdupq_n_s32(0), q2, xv2), vdotq_s32(vdupq_n_s32(0), q3, xv3)));
                    acc[r] = vfmaq_f32(acc[r], vcvtq_f32_s32(vmulq_s32(sr, sc_sub[r][sub])), vxd);
                }
            }
        }
        const float32x4_t sum4 = vpaddq_f32(vpaddq_f32(acc[0], acc[1]), vpaddq_f32(acc[2], acc[3]));
        const float wd_arr[4] = {
            fp16_to_fp32(w0[b].d), fp16_to_fp32(w1[b].d), fp16_to_fp32(w2[b].d), fp16_to_fp32(w3[b].d)
        };
        tot = vfmaq_f32(tot, sum4, vld1q_f32(wd_arr));
    }
    float res[4];
    vst1q_f32(res, tot);
    out0 = res[0]; out1 = res[1]; out2 = res[2]; out3 = res[3];
}

void dot_q6_k_q8_0_4m_dp(
    const BlockQ6_K* __restrict w,
    const BlockQ8_0* __restrict x0, const BlockQ8_0* __restrict x1,
    const BlockQ8_0* __restrict x2, const BlockQ8_0* __restrict x3,
    const float* __restrict xd0, const float* __restrict xd1,
    const float* __restrict xd2, const float* __restrict xd3,
    uint32_t nb256, float out[4]
) noexcept {
    float32x4_t tot = vdupq_n_f32(0.0f);
    const uint8x16_t m4 = vdupq_n_u8(0x0F);
    const uint8x16_t m3 = vdupq_n_u8(0x03);
    const int8x16_t  k32 = vdupq_n_s8(32);
    for (uint32_t b = 0; b < nb256; ++b) {
        const BlockQ6_K& blk = w[b];
        const size_t off8 = static_cast<size_t>(b) * 8;
        float32x4_t acc = vdupq_n_f32(0.0f);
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
                    const int32x4_t i0 = vdotq_s32(vdupq_n_s32(0), qs[k], vld1q_s8(x0[xi].qs + l));
                    const int32x4_t i1 = vdotq_s32(vdupq_n_s32(0), qs[k], vld1q_s8(x1[xi].qs + l));
                    const int32x4_t i2 = vdotq_s32(vdupq_n_s32(0), qs[k], vld1q_s8(x2[xi].qs + l));
                    const int32x4_t i3 = vdotq_s32(vdupq_n_s32(0), qs[k], vld1q_s8(x3[xi].qs + l));
                    const int32x4_t sum4 = vpaddq_s32(vpaddq_s32(i0, i1), vpaddq_s32(i2, i3));
                    const float xd_arr[4] = {xd0[xi], xd1[xi], xd2[xi], xd3[xi]};
                    acc = vfmaq_f32(acc, vcvtq_f32_s32(sum4), vmulq_f32(vdupq_n_f32(static_cast<float>(sc[2 * k + sub])), vld1q_f32(xd_arr)));
                }
            }
        }
        tot = vfmaq_f32(tot, acc, vdupq_n_f32(fp16_to_fp32(blk.d)));
    }
    vst1q_f32(out, tot);
}

void dot_q8_0_q8_0_4r_dp(
    const BlockQ8_0* __restrict w0, const BlockQ8_0* __restrict w1,
    const BlockQ8_0* __restrict w2, const BlockQ8_0* __restrict w3,
    const BlockQ8_0* __restrict x, const float* __restrict xd,
    uint32_t nb, float& out0, float& out1, float& out2, float& out3
) noexcept {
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
}

void dot_q4_0_q8_0_4r_dp(
    const BlockQ4_0* __restrict w0, const BlockQ4_0* __restrict w1,
    const BlockQ4_0* __restrict w2, const BlockQ4_0* __restrict w3,
    const BlockQ8_0* __restrict x, const float* __restrict xd,
    uint32_t nb, float& out0, float& out1, float& out2, float& out3
) noexcept {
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
}

float dot_q4_k_q8_0_1r_dp(
    const BlockQ4_K* __restrict w, const BlockQ8_0* __restrict x,
    const float* __restrict xd, const float* __restrict xds, uint32_t nb256
) noexcept {
    const uint8x16_t mask_low = vdupq_n_u8(0x0F);
    float total = 0.0f;
    for (uint32_t b = 0; b < nb256; ++b) {
        const BlockQ4_K& blk = w[b];
        const BlockQ8_0* xb = x + static_cast<size_t>(b) * 8;
        const float* xdb    = xd + static_cast<size_t>(b) * 8;
        const float* xdsb   = xds + static_cast<size_t>(b) * 8;
        const uint8_t* q = blk.qs;
        float sum_d = 0.0f, sum_m = 0.0f;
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
            const int32x4_t ilo = vdotq_s32(vdotq_s32(vdupq_n_s32(0), qlo0, vld1q_s8(xb[is + 0].qs)), qlo1, vld1q_s8(xb[is + 0].qs + 16));
            const int32x4_t ihi = vdotq_s32(vdotq_s32(vdupq_n_s32(0), qhi0, vld1q_s8(xb[is + 1].qs)), qhi1, vld1q_s8(xb[is + 1].qs + 16));
            sum_d += static_cast<float>(sc0) * xdb[is + 0] * static_cast<float>(vaddvq_s32(ilo))
                   + static_cast<float>(sc1) * xdb[is + 1] * static_cast<float>(vaddvq_s32(ihi));
            sum_m += static_cast<float>(m0) * xdsb[is + 0] + static_cast<float>(m1) * xdsb[is + 1];
            q += 32;
        }
        total += fp16_to_fp32(blk.d) * sum_d - fp16_to_fp32(blk.dmin) * sum_m;
    }
    return total;
}

void dot_q4_k_q8_0_2r_dp(
    const BlockQ4_K* __restrict w0, const BlockQ4_K* __restrict w1,
    const BlockQ8_0* __restrict x, const float* __restrict xd, const float* __restrict xds,
    uint32_t nb256, float& out0, float& out1
) noexcept {
    const uint8x16_t mask_low = vdupq_n_u8(0x0F);
    float tot0 = 0.0f, tot1 = 0.0f;
    for (uint32_t b = 0; b < nb256; ++b) {
        const BlockQ4_K& b0 = w0[b], &b1 = w1[b];
        const BlockQ8_0* xb = x + static_cast<size_t>(b) * 8;
        const float* xdb    = xd + static_cast<size_t>(b) * 8;
        const float* xdsb   = xds + static_cast<size_t>(b) * 8;
        const uint8_t* q0 = b0.qs, *q1 = b1.qs;
        float sd0 = 0.0f, sm0 = 0.0f, sd1 = 0.0f, sm1 = 0.0f;
        for (int grp = 0; grp < 4; ++grp) {
            const int is = grp * 2;
            uint8_t a_sc0, a_m0, a_sc1, a_m1, b_sc0, b_m0, b_sc1, b_m1;
            unpack_q4_k_scale_min(is + 0, b0.scales, a_sc0, a_m0);
            unpack_q4_k_scale_min(is + 1, b0.scales, a_sc1, a_m1);
            unpack_q4_k_scale_min(is + 0, b1.scales, b_sc0, b_m0);
            unpack_q4_k_scale_min(is + 1, b1.scales, b_sc1, b_m1);
            const int8x16_t x0a = vld1q_s8(xb[is + 0].qs), x0b = vld1q_s8(xb[is + 0].qs + 16);
            const int8x16_t x1a = vld1q_s8(xb[is + 1].qs), x1b = vld1q_s8(xb[is + 1].qs + 16);
            const uint8x16_t ap0 = vld1q_u8(q0), ap1 = vld1q_u8(q0 + 16);
            const uint8x16_t bp0 = vld1q_u8(q1), bp1 = vld1q_u8(q1 + 16);
            const int32x4_t ia_lo = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(ap0, mask_low)), x0a),
                                              vreinterpretq_s8_u8(vandq_u8(ap1, mask_low)), x0b);
            const int32x4_t ia_hi = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vshrq_n_u8(ap0, 4)), x1a),
                                              vreinterpretq_s8_u8(vshrq_n_u8(ap1, 4)), x1b);
            const int32x4_t ib_lo = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(bp0, mask_low)), x0a),
                                              vreinterpretq_s8_u8(vandq_u8(bp1, mask_low)), x0b);
            const int32x4_t ib_hi = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vshrq_n_u8(bp0, 4)), x1a),
                                              vreinterpretq_s8_u8(vshrq_n_u8(bp1, 4)), x1b);
            int32_t sv[4];
            vst1q_s32(sv, vpaddq_s32(vpaddq_s32(ia_lo, ia_hi), vpaddq_s32(ib_lo, ib_hi)));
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
    out0 = tot0; out1 = tot1;
}

void dot_q4_k_q8_0_4r_dp(
    const BlockQ4_K* __restrict w0, const BlockQ4_K* __restrict w1,
    const BlockQ4_K* __restrict w2, const BlockQ4_K* __restrict w3,
    const BlockQ8_0* __restrict x, const float* __restrict xd, const float* __restrict xds,
    uint32_t nb256, float& out0, float& out1, float& out2, float& out3
) noexcept {
    const uint8x16_t mask_low = vdupq_n_u8(0x0F);
    float32x4_t tot = vdupq_n_f32(0.0f);
    for (uint32_t b = 0; b < nb256; ++b) {
        const BlockQ4_K& b0 = w0[b], &b1 = w1[b], &b2 = w2[b], &b3 = w3[b];
        const BlockQ8_0* xb = x + static_cast<size_t>(b) * 8;
        const float* xdb    = xd + static_cast<size_t>(b) * 8;
        const float* xdsb   = xds + static_cast<size_t>(b) * 8;
        float32x4_t sd = vdupq_n_f32(0.0f);
        float32x4_t sm = vdupq_n_f32(0.0f);
        for (int grp = 0; grp < 4; ++grp) {
            const int is = grp * 2;
            const int qoff = grp * 32;
            uint8_t s00, m00, s01, m01, s10, m10, s11, m11, s20, m20, s21, m21, s30, m30, s31, m31;
            unpack_q4_k_scale_min(is + 0, b0.scales, s00, m00); unpack_q4_k_scale_min(is + 1, b0.scales, s01, m01);
            unpack_q4_k_scale_min(is + 0, b1.scales, s10, m10); unpack_q4_k_scale_min(is + 1, b1.scales, s11, m11);
            unpack_q4_k_scale_min(is + 0, b2.scales, s20, m20); unpack_q4_k_scale_min(is + 1, b2.scales, s21, m21);
            unpack_q4_k_scale_min(is + 0, b3.scales, s30, m30); unpack_q4_k_scale_min(is + 1, b3.scales, s31, m31);

            const int8x16_t x0a = vld1q_s8(xb[is + 0].qs), x0b = vld1q_s8(xb[is + 0].qs + 16);
            const int8x16_t x1a = vld1q_s8(xb[is + 1].qs), x1b = vld1q_s8(xb[is + 1].qs + 16);

            const uint8x16_t p0a = vld1q_u8(b0.qs + qoff), p0b = vld1q_u8(b0.qs + qoff + 16);
            const uint8x16_t p1a = vld1q_u8(b1.qs + qoff), p1b = vld1q_u8(b1.qs + qoff + 16);
            const uint8x16_t p2a = vld1q_u8(b2.qs + qoff), p2b = vld1q_u8(b2.qs + qoff + 16);
            const uint8x16_t p3a = vld1q_u8(b3.qs + qoff), p3b = vld1q_u8(b3.qs + qoff + 16);

            const int32x4_t l0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p0a, mask_low)), x0a),
                                           vreinterpretq_s8_u8(vandq_u8(p0b, mask_low)), x0b);
            const int32x4_t l1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p1a, mask_low)), x0a),
                                           vreinterpretq_s8_u8(vandq_u8(p1b, mask_low)), x0b);
            const int32x4_t l2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p2a, mask_low)), x0a),
                                           vreinterpretq_s8_u8(vandq_u8(p2b, mask_low)), x0b);
            const int32x4_t l3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(p3a, mask_low)), x0a),
                                           vreinterpretq_s8_u8(vandq_u8(p3b, mask_low)), x0b);
            const int32x4_t sum_lo = vpaddq_s32(vpaddq_s32(l0, l1), vpaddq_s32(l2, l3));

            const int32x4_t h0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vshrq_n_u8(p0a, 4)), x1a),
                                           vreinterpretq_s8_u8(vshrq_n_u8(p0b, 4)), x1b);
            const int32x4_t h1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vshrq_n_u8(p1a, 4)), x1a),
                                           vreinterpretq_s8_u8(vshrq_n_u8(p1b, 4)), x1b);
            const int32x4_t h2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vshrq_n_u8(p2a, 4)), x1a),
                                           vreinterpretq_s8_u8(vshrq_n_u8(p2b, 4)), x1b);
            const int32x4_t h3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vshrq_n_u8(p3a, 4)), x1a),
                                           vreinterpretq_s8_u8(vshrq_n_u8(p3b, 4)), x1b);
            const int32x4_t sum_hi = vpaddq_s32(vpaddq_s32(h0, h1), vpaddq_s32(h2, h3));

            const float sc0_v[4] = {float(s00), float(s10), float(s20), float(s30)};
            const float sc1_v[4] = {float(s01), float(s11), float(s21), float(s31)};
            const float mn0_v[4] = {float(m00), float(m10), float(m20), float(m30)};
            const float mn1_v[4] = {float(m01), float(m11), float(m21), float(m31)};
            sd = vfmaq_f32(sd, vcvtq_f32_s32(sum_lo), vmulq_f32(vld1q_f32(sc0_v), vdupq_n_f32(xdb[is + 0])));
            sd = vfmaq_f32(sd, vcvtq_f32_s32(sum_hi), vmulq_f32(vld1q_f32(sc1_v), vdupq_n_f32(xdb[is + 1])));
            sm = vfmaq_f32(sm, vld1q_f32(mn0_v), vdupq_n_f32(xdsb[is + 0]));
            sm = vfmaq_f32(sm, vld1q_f32(mn1_v), vdupq_n_f32(xdsb[is + 1]));
        }
        const float wd_v[4]  = {fp16_to_fp32(b0.d),    fp16_to_fp32(b1.d),    fp16_to_fp32(b2.d),    fp16_to_fp32(b3.d)};
        const float wdm_v[4] = {fp16_to_fp32(b0.dmin), fp16_to_fp32(b1.dmin), fp16_to_fp32(b2.dmin), fp16_to_fp32(b3.dmin)};
        tot = vfmaq_f32(tot, sd, vld1q_f32(wd_v));
        tot = vfmsq_f32(tot, sm, vld1q_f32(wdm_v));
    }
    float res[4];
    vst1q_f32(res, tot);
    out0 = res[0]; out1 = res[1]; out2 = res[2]; out3 = res[3];
}

void dot_q4_k_q8_0_4m_dp(
    const BlockQ4_K* __restrict w,
    const BlockQ8_0* __restrict x0, const BlockQ8_0* __restrict x1,
    const BlockQ8_0* __restrict x2, const BlockQ8_0* __restrict x3,
    const float* __restrict xd0, const float* __restrict xd1,
    const float* __restrict xd2, const float* __restrict xd3,
    const float* __restrict xds0, const float* __restrict xds1,
    const float* __restrict xds2, const float* __restrict xds3,
    uint32_t nb256, float out[4]
) noexcept {
    const uint8x16_t mask_low = vdupq_n_u8(0x0F);
    float32x4_t tot = vdupq_n_f32(0.0f);
    for (uint32_t b = 0; b < nb256; ++b) {
        const BlockQ4_K& blk = w[b];
        const size_t off8 = static_cast<size_t>(b) * 8;
        const uint8_t* q = blk.qs;
        float32x4_t sd = vdupq_n_f32(0.0f);
        float32x4_t sm = vdupq_n_f32(0.0f);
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

            const int32x4_t l0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), qlo0, vld1q_s8(x0[i0].qs)), qlo1, vld1q_s8(x0[i0].qs + 16));
            const int32x4_t l1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), qlo0, vld1q_s8(x1[i0].qs)), qlo1, vld1q_s8(x1[i0].qs + 16));
            const int32x4_t l2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), qlo0, vld1q_s8(x2[i0].qs)), qlo1, vld1q_s8(x2[i0].qs + 16));
            const int32x4_t l3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), qlo0, vld1q_s8(x3[i0].qs)), qlo1, vld1q_s8(x3[i0].qs + 16));
            const int32x4_t sum_lo = vpaddq_s32(vpaddq_s32(l0, l1), vpaddq_s32(l2, l3));
            const float xd_lo[4] = {xd0[i0], xd1[i0], xd2[i0], xd3[i0]};
            sd = vfmaq_f32(sd, vcvtq_f32_s32(sum_lo), vmulq_f32(vdupq_n_f32(static_cast<float>(sc0)), vld1q_f32(xd_lo)));

            const int32x4_t h0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), qhi0, vld1q_s8(x0[i1].qs)), qhi1, vld1q_s8(x0[i1].qs + 16));
            const int32x4_t h1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), qhi0, vld1q_s8(x1[i1].qs)), qhi1, vld1q_s8(x1[i1].qs + 16));
            const int32x4_t h2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), qhi0, vld1q_s8(x2[i1].qs)), qhi1, vld1q_s8(x2[i1].qs + 16));
            const int32x4_t h3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), qhi0, vld1q_s8(x3[i1].qs)), qhi1, vld1q_s8(x3[i1].qs + 16));
            const int32x4_t sum_hi = vpaddq_s32(vpaddq_s32(h0, h1), vpaddq_s32(h2, h3));
            const float xd_hi[4] = {xd0[i1], xd1[i1], xd2[i1], xd3[i1]};
            sd = vfmaq_f32(sd, vcvtq_f32_s32(sum_hi), vmulq_f32(vdupq_n_f32(static_cast<float>(sc1)), vld1q_f32(xd_hi)));

            const float xs_lo[4] = {xds0[i0], xds1[i0], xds2[i0], xds3[i0]};
            const float xs_hi[4] = {xds0[i1], xds1[i1], xds2[i1], xds3[i1]};
            sm = vfmaq_f32(sm, vdupq_n_f32(static_cast<float>(m0)), vld1q_f32(xs_lo));
            sm = vfmaq_f32(sm, vdupq_n_f32(static_cast<float>(m1)), vld1q_f32(xs_hi));
            q += 32;
        }
        tot = vfmaq_f32(tot, sd, vdupq_n_f32(fp16_to_fp32(blk.d)));
        tot = vfmsq_f32(tot, sm, vdupq_n_f32(fp16_to_fp32(blk.dmin)));
    }
    vst1q_f32(out, tot);
}

float dot_q2_k_q8_0_1r_dp(const BlockQ2_K* __restrict w, const BlockQ8_0* __restrict x, const float* __restrict xd, uint32_t nb256) noexcept {
    float total = 0.0f;
    const uint8x16_t m3 = vdupq_n_u8(0x03);
    for (uint32_t b = 0; b < nb256; ++b) {
        const BlockQ2_K& blk = w[b];
        const BlockQ8_0* xb  = x + static_cast<size_t>(b) * 8;
        const float* xdb     = xd + static_cast<size_t>(b) * 8;
        float sum_d = 0.0f, sum_m = 0.0f;
        for (int half = 0; half < 2; ++half) {
            const uint8x16_t q0_all = vld1q_u8(blk.qs + half * 32);
            const uint8x16_t q1_all = vld1q_u8(blk.qs + half * 32 + 16);
            uint8x16_t r0 = q0_all, r1 = q1_all;
            for (int j = 0; j < 4; ++j) {
                const int xidx = half * 4 + j;
                const int s0 = half * 8 + j * 2;
                const int8x16_t xv0 = vld1q_s8(xb[xidx].qs);
                const int8x16_t xv1 = vld1q_s8(xb[xidx].qs + 16);
                const int8x16_t wq0 = vreinterpretq_s8_u8(vandq_u8(r0, m3));
                const int8x16_t wq1 = vreinterpretq_s8_u8(vandq_u8(r1, m3));
                const int32_t dp0 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), wq0, xv0));
                const int32_t dp1 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), wq1, xv1));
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

void dot_q2_k_q8_0_2r_dp(
    const BlockQ2_K* __restrict w0, const BlockQ2_K* __restrict w1,
    const BlockQ8_0* __restrict x, const float* __restrict xd,
    uint32_t nb256, float& out0, float& out1
) noexcept {
    float tot0 = 0.0f, tot1 = 0.0f;
    const uint8x16_t m3 = vdupq_n_u8(0x03);
    for (uint32_t b = 0; b < nb256; ++b) {
        const BlockQ2_K& b0 = w0[b];
        const BlockQ2_K& b1 = w1[b];
        const BlockQ8_0* xb = x + static_cast<size_t>(b) * 8;
        const float* xdb    = xd + static_cast<size_t>(b) * 8;
        float sd0 = 0.0f, sm0 = 0.0f, sd1 = 0.0f, sm1 = 0.0f;
        for (int half = 0; half < 2; ++half) {
            uint8x16_t a0 = vld1q_u8(b0.qs + half * 32), a1 = vld1q_u8(b0.qs + half * 32 + 16);
            uint8x16_t c0 = vld1q_u8(b1.qs + half * 32), c1 = vld1q_u8(b1.qs + half * 32 + 16);
            for (int j = 0; j < 4; ++j) {
                const int xidx = half * 4 + j;
                const int s0 = half * 8 + j * 2;
                const int8x16_t xv0 = vld1q_s8(xb[xidx].qs);
                const int8x16_t xv1 = vld1q_s8(xb[xidx].qs + 16);
                const int32_t sx0 = static_cast<int32_t>(vaddlvq_s8(xv0));
                const int32_t sx1 = static_cast<int32_t>(vaddlvq_s8(xv1));
                const float dx = xdb[xidx];

                const int32_t dpa0 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(a0, m3)), xv0));
                const int32_t dpa1 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(a1, m3)), xv1));
                const uint8_t sca0 = b0.scales[s0], sca1 = b0.scales[s0 + 1];
                sd0 += dx * static_cast<float>(static_cast<int32_t>(sca0 & 0x0F) * dpa0 + static_cast<int32_t>(sca1 & 0x0F) * dpa1);
                sm0 += dx * static_cast<float>(static_cast<int32_t>(sca0 >> 4)   * sx0  + static_cast<int32_t>(sca1 >> 4)   * sx1);

                const int32_t dpc0 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(c0, m3)), xv0));
                const int32_t dpc1 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(c1, m3)), xv1));
                const uint8_t scc0 = b1.scales[s0], scc1 = b1.scales[s0 + 1];
                sd1 += dx * static_cast<float>(static_cast<int32_t>(scc0 & 0x0F) * dpc0 + static_cast<int32_t>(scc1 & 0x0F) * dpc1);
                sm1 += dx * static_cast<float>(static_cast<int32_t>(scc0 >> 4)   * sx0  + static_cast<int32_t>(scc1 >> 4)   * sx1);

                a0 = vshrq_n_u8(a0, 2); a1 = vshrq_n_u8(a1, 2);
                c0 = vshrq_n_u8(c0, 2); c1 = vshrq_n_u8(c1, 2);
            }
        }
        tot0 += fp16_to_fp32(b0.d) * sd0 - fp16_to_fp32(b0.dmin) * sm0;
        tot1 += fp16_to_fp32(b1.d) * sd1 - fp16_to_fp32(b1.dmin) * sm1;
    }
    out0 = tot0; out1 = tot1;
}

float dot_q3_k_q8_0_1r_dp(const BlockQ3_K* __restrict w, const BlockQ8_0* __restrict x, const float* __restrict xd, uint32_t nb256) noexcept {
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
                const int32_t dp0 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), q0, vld1q_s8(xb[xidx].qs)));
                const int32_t dp1 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), q1, vld1q_s8(xb[xidx].qs + 16)));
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

void dot_q3_k_q8_0_2r_dp(
    const BlockQ3_K* __restrict w0, const BlockQ3_K* __restrict w1,
    const BlockQ8_0* __restrict x, const float* __restrict xd,
    uint32_t nb256, float& out0, float& out1
) noexcept {
    float tot0 = 0.0f, tot1 = 0.0f;
    const uint8x16_t m3 = vdupq_n_u8(0x03);
    const uint8x16_t k4 = vdupq_n_u8(4);
    for (uint32_t b = 0; b < nb256; ++b) {
        const BlockQ3_K& b0 = w0[b];
        const BlockQ3_K& b1 = w1[b];
        const BlockQ8_0* xb = x + static_cast<size_t>(b) * 8;
        const float* xdb    = xd + static_cast<size_t>(b) * 8;
        int8_t sc0[16], sc1[16];
        unpack_q3_k_scales(b0.scales, sc0);
        unpack_q3_k_scales(b1.scales, sc1);
        const uint8x16_t hma0 = vld1q_u8(b0.hmask), hma1 = vld1q_u8(b0.hmask + 16);
        const uint8x16_t hmc0 = vld1q_u8(b1.hmask), hmc1 = vld1q_u8(b1.hmask + 16);
        float acc0 = 0.0f, acc1 = 0.0f;
        uint8_t bit = 1;
        for (int half = 0; half < 2; ++half) {
            uint8x16_t a0 = vld1q_u8(b0.qs + half * 32), a1 = vld1q_u8(b0.qs + half * 32 + 16);
            uint8x16_t c0 = vld1q_u8(b1.qs + half * 32), c1 = vld1q_u8(b1.qs + half * 32 + 16);
            for (int j = 0; j < 4; ++j) {
                const int xidx = half * 4 + j;
                const int s0 = half * 8 + j * 2;
                const uint8x16_t vm = vdupq_n_u8(bit);
                const int8x16_t xv0 = vld1q_s8(xb[xidx].qs);
                const int8x16_t xv1 = vld1q_s8(xb[xidx].qs + 16);
                const float dx = xdb[xidx];

                const int8x16_t qa0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(a0, m3)), vreinterpretq_s8_u8(vbicq_u8(k4, vtstq_u8(hma0, vm))));
                const int8x16_t qa1 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(a1, m3)), vreinterpretq_s8_u8(vbicq_u8(k4, vtstq_u8(hma1, vm))));
                const int32_t dpa0 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), qa0, xv0));
                const int32_t dpa1 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), qa1, xv1));
                acc0 += dx * static_cast<float>(static_cast<int32_t>(sc0[s0]) * dpa0 + static_cast<int32_t>(sc0[s0 + 1]) * dpa1);

                const int8x16_t qc0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(c0, m3)), vreinterpretq_s8_u8(vbicq_u8(k4, vtstq_u8(hmc0, vm))));
                const int8x16_t qc1 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(c1, m3)), vreinterpretq_s8_u8(vbicq_u8(k4, vtstq_u8(hmc1, vm))));
                const int32_t dpc0 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), qc0, xv0));
                const int32_t dpc1 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), qc1, xv1));
                acc1 += dx * static_cast<float>(static_cast<int32_t>(sc1[s0]) * dpc0 + static_cast<int32_t>(sc1[s0 + 1]) * dpc1);

                a0 = vshrq_n_u8(a0, 2); a1 = vshrq_n_u8(a1, 2);
                c0 = vshrq_n_u8(c0, 2); c1 = vshrq_n_u8(c1, 2);
                bit = static_cast<uint8_t>(bit << 1);
            }
        }
        tot0 += fp16_to_fp32(b0.d) * acc0;
        tot1 += fp16_to_fp32(b1.d) * acc1;
    }
    out0 = tot0; out1 = tot1;
}

float dot_turbo3_q8_0_1r_dp(const BlockTurbo3* __restrict w, const BlockQ8_0* __restrict x, const float* __restrict xd, uint32_t nb) noexcept {
    // Scaled int8 Lloyd-Max codebook: round(kTurbo3Centroids[i] * 127 / 2.1519927) -> vqtbl1q_s8 + SDOT!
    static constexpr int8_t kLutArr[16] = {-127, -79, -45, -14, 14, 45, 79, 127, 0, 0, 0, 0, 0, 0, 0, 0};
    constexpr float kLutScale = 2.1519927f / 127.0f;
    const int8x16_t lut = vld1q_s8(kLutArr);
    const int32x4_t sh0 = {0, -3, -6, -9};
    const int32x4_t sh1 = {-12, -15, -18, -21};
    const uint8x8_t m7  = vdup_n_u8(7);

    auto unpack8 = [&](const uint8_t* p) -> uint8x8_t {
        const uint32_t u24 = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) | (static_cast<uint32_t>(p[2]) << 16);
        const uint32x4_t v = vdupq_n_u32(u24);
        const uint16x4_t lo = vmovn_u32(vshlq_u32(v, sh0));
        const uint16x4_t hi = vmovn_u32(vshlq_u32(v, sh1));
        return vand_u8(vmovn_u16(vcombine_u16(lo, hi)), m7);
    };

    float total = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t* qs = w[b].qs;
        const uint8x16_t idx0 = vcombine_u8(unpack8(qs + 0), unpack8(qs + 3));
        const uint8x16_t idx1 = vcombine_u8(unpack8(qs + 6), unpack8(qs + 9));
        const int8x16_t k0 = vqtbl1q_s8(lut, idx0);
        const int8x16_t k1 = vqtbl1q_s8(lut, idx1);
        const int32x4_t acc = vdotq_s32(vdotq_s32(vdupq_n_s32(0), k0, vld1q_s8(x[b].qs)),
                                        k1, vld1q_s8(x[b].qs + 16));
        total += fp16_to_fp32(w[b].d) * xd[b] * static_cast<float>(vaddvq_s32(acc));
    }
    return total * kLutScale;
}

float dot_iq4_nl_q8_0_1r_dp(const BlockIQ4_NL* __restrict w, const BlockQ8_0* __restrict x, const float* __restrict xd, uint32_t nb) noexcept {
    const int8x16_t lut = vld1q_s8(kIQ4NLValues);
    const uint8x16_t m4 = vdupq_n_u8(0x0F);
    float acc = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8x16_t p = vld1q_u8(w[b].qs);
        const int8x16_t w_lo = vqtbl1q_s8(lut, vandq_u8(p, m4));
        const int8x16_t w_hi = vqtbl1q_s8(lut, vshrq_n_u8(p, 4));
        const int32x4_t isum = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w_lo, vld1q_s8(x[b].qs)), w_hi, vld1q_s8(x[b].qs + 16));
        const float sx = xd ? xd[b] : fp16_to_fp32(x[b].d);
        acc += static_cast<float>(vaddvq_s32(isum)) * (fp16_to_fp32(w[b].d) * sx);
    }
    return acc;
}

void dot_iq4_nl_q8_0_2r_dp(
    const BlockIQ4_NL* __restrict w0, const BlockIQ4_NL* __restrict w1,
    const BlockQ8_0* __restrict x, const float* __restrict xd,
    uint32_t nb, float& out0, float& out1
) noexcept {
    const int8x16_t lut = vld1q_s8(kIQ4NLValues);
    const uint8x16_t m4 = vdupq_n_u8(0x0F);
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        const int8x16_t x_lo = vld1q_s8(x[b].qs);
        const int8x16_t x_hi = vld1q_s8(x[b].qs + 16);
        const float sxb = xd[b];
        const uint8x16_t p0 = vld1q_u8(w0[b].qs);
        const uint8x16_t p1 = vld1q_u8(w1[b].qs);
        const int32x4_t i0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vqtbl1q_s8(lut, vandq_u8(p0, m4)), x_lo),
                                       vqtbl1q_s8(lut, vshrq_n_u8(p0, 4)), x_hi);
        const int32x4_t i1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vqtbl1q_s8(lut, vandq_u8(p1, m4)), x_lo),
                                       vqtbl1q_s8(lut, vshrq_n_u8(p1, 4)), x_hi);
        acc0 += static_cast<float>(vaddvq_s32(i0)) * (fp16_to_fp32(w0[b].d) * sxb);
        acc1 += static_cast<float>(vaddvq_s32(i1)) * (fp16_to_fp32(w1[b].d) * sxb);
    }
    out0 = acc0;
    out1 = acc1;
}

float dot_iq4_xs_q8_0_1r_dp(const BlockIQ4_XS* __restrict w, const BlockQ8_0* __restrict x, const float* __restrict xd, uint32_t nb256) noexcept {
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
            const int32x4_t isum = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vqtbl1q_s8(lut, vandq_u8(p, m4)), vld1q_s8(xb[ib].qs)),
                                             vqtbl1q_s8(lut, vshrq_n_u8(p, 4)), vld1q_s8(xb[ib].qs + 16));
            sub += static_cast<float>((ls - 32) * vaddvq_s32(isum)) * xdb[ib];
        }
        total += fp16_to_fp32(blk.d) * sub;
    }
    return total;
}

void dot_iq4_xs_q8_0_2r_dp(
    const BlockIQ4_XS* __restrict w0, const BlockIQ4_XS* __restrict w1,
    const BlockQ8_0* __restrict x, const float* __restrict xd,
    uint32_t nb256, float& out0, float& out1
) noexcept {
    const int8x16_t lut = vld1q_s8(kIQ4NLValues);
    const uint8x16_t m4 = vdupq_n_u8(0x0F);
    float tot0 = 0.0f, tot1 = 0.0f;
    for (uint32_t b = 0; b < nb256; ++b) {
        const BlockIQ4_XS& b0 = w0[b];
        const BlockIQ4_XS& b1 = w1[b];
        const BlockQ8_0* xb = x + static_cast<size_t>(b) * 8;
        const float* xdb = xd + static_cast<size_t>(b) * 8;
        float s0 = 0.0f, s1 = 0.0f;
        for (int ib = 0; ib < 8; ++ib) {
            const int8x16_t x_lo = vld1q_s8(xb[ib].qs);
            const int8x16_t x_hi = vld1q_s8(xb[ib].qs + 16);
            const int ls0 = ((b0.scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0F) | (((b0.scales_h >> (2 * ib)) & 3) << 4);
            const int ls1 = ((b1.scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0F) | (((b1.scales_h >> (2 * ib)) & 3) << 4);
            const uint8x16_t p0 = vld1q_u8(b0.qs + ib * 16);
            const uint8x16_t p1 = vld1q_u8(b1.qs + ib * 16);
            const int32x4_t i0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vqtbl1q_s8(lut, vandq_u8(p0, m4)), x_lo),
                                           vqtbl1q_s8(lut, vshrq_n_u8(p0, 4)), x_hi);
            const int32x4_t i1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vqtbl1q_s8(lut, vandq_u8(p1, m4)), x_lo),
                                           vqtbl1q_s8(lut, vshrq_n_u8(p1, 4)), x_hi);
            s0 += static_cast<float>((ls0 - 32) * vaddvq_s32(i0)) * xdb[ib];
            s1 += static_cast<float>((ls1 - 32) * vaddvq_s32(i1)) * xdb[ib];
        }
        tot0 += fp16_to_fp32(b0.d) * s0;
        tot1 += fp16_to_fp32(b1.d) * s1;
    }
    out0 = tot0;
    out1 = tot1;
}

#ifdef POCKETRT_PUSHED_DOTPROD_ATTR
#pragma clang attribute pop
#undef POCKETRT_PUSHED_DOTPROD_ATTR
#endif

#elif defined(__aarch64__) || defined(_M_ARM64)
// Link-safe unreachable stubs when this TU is compiled without +dotprod (e.g. generic arm64 SwiftPM).
// Guarded at runtime by has_runtime_arm_dotprod() returning false whenever __ARM_FEATURE_DOTPROD is absent.
float dot_q8_0_q8_0_1r_dp(const BlockQ8_0*, const BlockQ8_0*, const float*, uint32_t) noexcept { return 0.0f; }
void  dot_q8_0_q8_0_2r_dp(const BlockQ8_0*, const BlockQ8_0*, const BlockQ8_0*, const float*, uint32_t, float& o0, float& o1) noexcept { o0 = o1 = 0.0f; }
void  dot_q8_0_q8_0_4r_dp(const BlockQ8_0*, const BlockQ8_0*, const BlockQ8_0*, const BlockQ8_0*, const BlockQ8_0*, const float*, uint32_t, float& o0, float& o1, float& o2, float& o3) noexcept { o0 = o1 = o2 = o3 = 0.0f; }
void  dot_q8_0_q8_0_2m_dp(const BlockQ8_0*, const BlockQ8_0*, const BlockQ8_0*, const float*, const float*, uint32_t, float o[2]) noexcept { o[0] = o[1] = 0.0f; }
void  dot_q8_0_q8_0_4m_dp(const BlockQ8_0*, const BlockQ8_0*, const BlockQ8_0*, const BlockQ8_0*, const BlockQ8_0*, const float*, const float*, const float*, const float*, uint32_t, float o[4]) noexcept { o[0] = o[1] = o[2] = o[3] = 0.0f; }

float dot_q4_0_q8_0_1r_dp(const BlockQ4_0*, const BlockQ8_0*, const float*, uint32_t) noexcept { return 0.0f; }
void  dot_q4_0_q8_0_2r_dp(const BlockQ4_0*, const BlockQ4_0*, const BlockQ8_0*, const float*, uint32_t, float& o0, float& o1) noexcept { o0 = o1 = 0.0f; }
void  dot_q4_0_q8_0_4r_dp(const BlockQ4_0*, const BlockQ4_0*, const BlockQ4_0*, const BlockQ4_0*, const BlockQ8_0*, const float*, uint32_t, float& o0, float& o1, float& o2, float& o3) noexcept { o0 = o1 = o2 = o3 = 0.0f; }
void  dot_q4_0_q8_0_2m_dp(const BlockQ4_0*, const BlockQ8_0*, const BlockQ8_0*, const float*, const float*, uint32_t, float o[2]) noexcept { o[0] = o[1] = 0.0f; }
void  dot_q4_0_q8_0_4m_dp(const BlockQ4_0*, const BlockQ8_0*, const BlockQ8_0*, const BlockQ8_0*, const BlockQ8_0*, const float*, const float*, const float*, const float*, uint32_t, float o[4]) noexcept { o[0] = o[1] = o[2] = o[3] = 0.0f; }

float dot_q4_k_q8_0_1r_dp(const BlockQ4_K*, const BlockQ8_0*, const float*, const float*, uint32_t) noexcept { return 0.0f; }
void  dot_q4_k_q8_0_2r_dp(const BlockQ4_K*, const BlockQ4_K*, const BlockQ8_0*, const float*, const float*, uint32_t, float& o0, float& o1) noexcept { o0 = o1 = 0.0f; }
void  dot_q4_k_q8_0_4r_dp(const BlockQ4_K*, const BlockQ4_K*, const BlockQ4_K*, const BlockQ4_K*, const BlockQ8_0*, const float*, const float*, uint32_t, float& o0, float& o1, float& o2, float& o3) noexcept { o0 = o1 = o2 = o3 = 0.0f; }
void  dot_q4_k_q8_0_4m_dp(const BlockQ4_K*, const BlockQ8_0*, const BlockQ8_0*, const BlockQ8_0*, const BlockQ8_0*, const float*, const float*, const float*, const float*, const float*, const float*, const float*, const float*, uint32_t, float o[4]) noexcept { o[0] = o[1] = o[2] = o[3] = 0.0f; }

float dot_q6_k_q8_0_1r_dp(const BlockQ6_K*, const BlockQ8_0*, const float*, uint32_t) noexcept { return 0.0f; }
void  dot_q6_k_q8_0_2r_dp(const BlockQ6_K*, const BlockQ6_K*, const BlockQ8_0*, const float*, uint32_t, float& o0, float& o1) noexcept { o0 = o1 = 0.0f; }
void  dot_q6_k_q8_0_4r_dp(const BlockQ6_K*, const BlockQ6_K*, const BlockQ6_K*, const BlockQ6_K*, const BlockQ8_0*, const float*, uint32_t, float& o0, float& o1, float& o2, float& o3) noexcept { o0 = o1 = o2 = o3 = 0.0f; }
void  dot_q6_k_q8_0_4m_dp(const BlockQ6_K*, const BlockQ8_0*, const BlockQ8_0*, const BlockQ8_0*, const BlockQ8_0*, const float*, const float*, const float*, const float*, uint32_t, float o[4]) noexcept { o[0] = o[1] = o[2] = o[3] = 0.0f; }

float dot_q2_k_q8_0_1r_dp(const BlockQ2_K*, const BlockQ8_0*, const float*, uint32_t) noexcept { return 0.0f; }
void  dot_q2_k_q8_0_2r_dp(const BlockQ2_K*, const BlockQ2_K*, const BlockQ8_0*, const float*, uint32_t, float& o0, float& o1) noexcept { o0 = o1 = 0.0f; }
float dot_q3_k_q8_0_1r_dp(const BlockQ3_K*, const BlockQ8_0*, const float*, uint32_t) noexcept { return 0.0f; }
void  dot_q3_k_q8_0_2r_dp(const BlockQ3_K*, const BlockQ3_K*, const BlockQ8_0*, const float*, uint32_t, float& o0, float& o1) noexcept { o0 = o1 = 0.0f; }
float dot_iq4_nl_q8_0_1r_dp(const BlockIQ4_NL*, const BlockQ8_0*, const float*, uint32_t) noexcept { return 0.0f; }
void  dot_iq4_nl_q8_0_2r_dp(const BlockIQ4_NL*, const BlockIQ4_NL*, const BlockQ8_0*, const float*, uint32_t, float& o0, float& o1) noexcept { o0 = o1 = 0.0f; }
float dot_iq4_xs_q8_0_1r_dp(const BlockIQ4_XS*, const BlockQ8_0*, const float*, uint32_t) noexcept { return 0.0f; }
void  dot_iq4_xs_q8_0_2r_dp(const BlockIQ4_XS*, const BlockIQ4_XS*, const BlockQ8_0*, const float*, uint32_t, float& o0, float& o1) noexcept { o0 = o1 = 0.0f; }
float dot_turbo3_q8_0_1r_dp(const BlockTurbo3*, const BlockQ8_0*, const float*, uint32_t) noexcept { return 0.0f; }

#endif // __aarch64__ && __ARM_FEATURE_DOTPROD

} // namespace pocketrt
