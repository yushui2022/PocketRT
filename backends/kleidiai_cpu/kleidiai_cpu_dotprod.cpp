#include "kleidiai_cpu_dotprod.hpp"

#if (defined(__aarch64__) || defined(_M_ARM64)) && (defined(__ANDROID__) || defined(__linux__))
#  include <sys/auxv.h>
#  include <asm/hwcap.h>
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
#  include <arm_neon.h>
#endif

namespace pocketrt {

bool has_runtime_arm_dotprod() noexcept {
#if defined(__ARM_FEATURE_DOTPROD) && (defined(__APPLE__) || (!defined(__ANDROID__) && !defined(__linux__)))
    return true;
#elif (defined(__aarch64__) || defined(_M_ARM64)) && (defined(__ANDROID__) || defined(__linux__))
    static const bool cached = []() noexcept {
#  ifdef HWCAP_ASIMDDP
        return (::getauxval(AT_HWCAP) & HWCAP_ASIMDDP) != 0;
#  else
        return (::getauxval(AT_HWCAP) & (1UL << 20)) != 0;
#  endif
    }();
    return cached;
#else
    return false;
#endif
}

bool has_runtime_arm_i8mm() noexcept {
#if defined(__ARM_FEATURE_MATMUL_INT8) && defined(__APPLE__)
    return true;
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

// This TU is compiled with -march=armv8.2-a+dotprod on Arm64 Android/Linux only,
// and only ever invoked after has_runtime_arm_dotprod() returns true (zero SIGILL risk on ARMv8.0!).
#if (defined(__aarch64__) || defined(_M_ARM64)) && defined(__ARM_FEATURE_DOTPROD)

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
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        const float wd = fp16_to_fp32(w[b].d);
        const int8x16_t wlo = vld1q_s8(w[b].qs);
        const int8x16_t whi = vld1q_s8(w[b].qs + 16);
        int32x4_t i0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), wlo, vld1q_s8(x0[b].qs)), whi, vld1q_s8(x0[b].qs + 16));
        int32x4_t i1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), wlo, vld1q_s8(x1[b].qs)), whi, vld1q_s8(x1[b].qs + 16));
        int32x4_t i2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), wlo, vld1q_s8(x2[b].qs)), whi, vld1q_s8(x2[b].qs + 16));
        int32x4_t i3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), wlo, vld1q_s8(x3[b].qs)), whi, vld1q_s8(x3[b].qs + 16));
        a0 += static_cast<float>(vaddvq_s32(i0)) * (wd * xd0[b]);
        a1 += static_cast<float>(vaddvq_s32(i1)) * (wd * xd1[b]);
        a2 += static_cast<float>(vaddvq_s32(i2)) * (wd * xd2[b]);
        a3 += static_cast<float>(vaddvq_s32(i3)) * (wd * xd3[b]);
    }
    out[0] = a0; out[1] = a1; out[2] = a2; out[3] = a3;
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
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        const float wd = fp16_to_fp32(w[b].d);
        const uint8x16_t packed = vld1q_u8(w[b].qs);
        const int8x16_t w_lo = vaddq_s8(vreinterpretq_s8_u8(vandq_u8(packed, mask_low)), offset_m8);
        const int8x16_t w_hi = vaddq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), offset_m8);
        int32x4_t i0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w_lo, vld1q_s8(x0[b].qs)), w_hi, vld1q_s8(x0[b].qs + 16));
        int32x4_t i1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w_lo, vld1q_s8(x1[b].qs)), w_hi, vld1q_s8(x1[b].qs + 16));
        int32x4_t i2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w_lo, vld1q_s8(x2[b].qs)), w_hi, vld1q_s8(x2[b].qs + 16));
        int32x4_t i3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w_lo, vld1q_s8(x3[b].qs)), w_hi, vld1q_s8(x3[b].qs + 16));
        a0 += static_cast<float>(vaddvq_s32(i0)) * (wd * xd0[b]);
        a1 += static_cast<float>(vaddvq_s32(i1)) * (wd * xd1[b]);
        a2 += static_cast<float>(vaddvq_s32(i2)) * (wd * xd2[b]);
        a3 += static_cast<float>(vaddvq_s32(i3)) * (wd * xd3[b]);
    }
    out[0] = a0; out[1] = a1; out[2] = a2; out[3] = a3;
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
        float acc0 = 0.0f, acc1 = 0.0f;
        for (int half = 0; half < 2; ++half) {
            const uint8_t* ql0p = b0.ql + half * 64, *qh0p = b0.qh + half * 32;
            const int8_t*  sc0p = b0.scales + half * 8;
            const uint8_t* ql1p = b1.ql + half * 64, *qh1p = b1.qh + half * 32;
            const int8_t*  sc1p = b1.scales + half * 8;
            const int xbase = half * 4;
            for (int l = 0; l < 32; l += 16) {
                const uint8x16_t a_ql0 = vld1q_u8(ql0p + l), a_ql1 = vld1q_u8(ql0p + l + 32), a_qh = vld1q_u8(qh0p + l);
                const uint8x16_t b_ql0 = vld1q_u8(ql1p + l), b_ql1 = vld1q_u8(ql1p + l + 32), b_qh = vld1q_u8(qh1p + l);
                const int8x16_t qa[4] = {
                    vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(a_ql0, m4), vshlq_n_u8(vandq_u8(a_qh, m3), 4))), k32),
                    vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(a_ql1, m4), vshlq_n_u8(vandq_u8(vshrq_n_u8(a_qh, 2), m3), 4))), k32),
                    vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(a_ql0, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(a_qh, 4), m3), 4))), k32),
                    vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(a_ql1, 4), vshlq_n_u8(vshrq_n_u8(a_qh, 6), 4))), k32),
                };
                const int8x16_t qb[4] = {
                    vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(b_ql0, m4), vshlq_n_u8(vandq_u8(b_qh, m3), 4))), k32),
                    vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(b_ql1, m4), vshlq_n_u8(vandq_u8(vshrq_n_u8(b_qh, 2), m3), 4))), k32),
                    vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(b_ql0, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(b_qh, 4), m3), 4))), k32),
                    vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(b_ql1, 4), vshlq_n_u8(vshrq_n_u8(b_qh, 6), 4))), k32),
                };
                const int sub = l >> 4;
                for (int k = 0; k < 4; ++k) {
                    const int8x16_t xv = vld1q_s8(xb[xbase + k].qs + l);
                    const float xd_k = xdb[xbase + k];
                    acc0 += static_cast<float>(sc0p[2 * k + sub] * vaddvq_s32(vdotq_s32(vdupq_n_s32(0), qa[k], xv))) * xd_k;
                    acc1 += static_cast<float>(sc1p[2 * k + sub] * vaddvq_s32(vdotq_s32(vdupq_n_s32(0), qb[k], xv))) * xd_k;
                }
            }
        }
        tot0 += fp16_to_fp32(b0.d) * acc0;
        tot1 += fp16_to_fp32(b1.d) * acc1;
    }
    out0 = tot0; out1 = tot1;
}

void dot_q6_k_q8_0_4m_dp(
    const BlockQ6_K* __restrict w,
    const BlockQ8_0* __restrict x0, const BlockQ8_0* __restrict x1,
    const BlockQ8_0* __restrict x2, const BlockQ8_0* __restrict x3,
    const float* __restrict xd0, const float* __restrict xd1,
    const float* __restrict xd2, const float* __restrict xd3,
    uint32_t nb256, float out[4]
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
                    a0 += scf * static_cast<float>(vaddvq_s32(vdotq_s32(vdupq_n_s32(0), qs[k], vld1q_s8(x0[xi].qs + l)))) * xd0[xi];
                    a1 += scf * static_cast<float>(vaddvq_s32(vdotq_s32(vdupq_n_s32(0), qs[k], vld1q_s8(x1[xi].qs + l)))) * xd1[xi];
                    a2 += scf * static_cast<float>(vaddvq_s32(vdotq_s32(vdupq_n_s32(0), qs[k], vld1q_s8(x2[xi].qs + l)))) * xd2[xi];
                    a3 += scf * static_cast<float>(vaddvq_s32(vdotq_s32(vdupq_n_s32(0), qs[k], vld1q_s8(x3[xi].qs + l)))) * xd3[xi];
                }
            }
        }
        const float wd = fp16_to_fp32(blk.d);
        t0 += wd * a0; t1 += wd * a1; t2 += wd * a2; t3 += wd * a3;
    }
    out[0] = t0; out[1] = t1; out[2] = t2; out[3] = t3;
}

#endif // __aarch64__ && __ARM_FEATURE_DOTPROD

} // namespace pocketrt
