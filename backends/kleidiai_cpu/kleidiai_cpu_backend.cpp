#include "../../core/internal/backend_iface.hpp"
#include "../../core/runtime/memory_budget.hpp"
#include "kleidiai_cpu_dotprod.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__aarch64__) || defined(_M_ARM64)
#  include <arm_neon.h>
#endif

#if defined(__ANDROID__) || defined(__linux__)
#  include <sched.h>
#  include <unistd.h>
#endif

#if defined(__APPLE__)
#  include <AvailabilityMacros.h>
#  if (defined(__IPHONE_OS_VERSION_MIN_REQUIRED) && __IPHONE_OS_VERSION_MIN_REQUIRED >= 160400) || \
      (defined(__MAC_OS_X_VERSION_MIN_REQUIRED) && __MAC_OS_X_VERSION_MIN_REQUIRED >= 130300)
#    ifndef ACCELERATE_NEW_LAPACK
#      define ACCELERATE_NEW_LAPACK 1
#    endif
#  endif
#  include <Accelerate/Accelerate.h>
#  include <pthread/qos.h>
#  include <sys/sysctl.h>
#endif

namespace pocketrt {

namespace {

#if defined(__aarch64__) || defined(_M_ARM64)

// Arm KleidiAI-style dynamic activation quantizer (FP32 -> Q8_0 using NEON vector absmax & round)
// Also optionally writes the FP32 block scales into `out_scales` so matvec/matmul never re-convert fp16->fp32 per row.
inline void quantize_row_q8_0_neon(const float* src, BlockQ8_0* dst, float* out_scales, uint32_t n) noexcept {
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
        dst[b].d = d16;
        if (out_scales) out_scales[b] = fp16_to_fp32(d16);

        const float32x4_t vid = vdupq_n_f32(id);
        for (int i = 0; i < 32; i += 8) {
            int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i), vid));
            int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i + 4), vid));
            int16x8_t q16 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
            int8x8_t q8 = vqmovn_s16(q16);
            vst1_s8(dst[b].qs + i, q8);
        }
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
        case TensorType::Q8_0: dequantize_row_q8_0_neon(reinterpret_cast<const BlockQ8_0*>(src), dst, in_dim); break;
        case TensorType::Q6_K: dequantize_row_q6_K(reinterpret_cast<const BlockQ6_K*>(src), dst, in_dim); break;
        case TensorType::Q4_K: dequantize_row_q4_K(reinterpret_cast<const BlockQ4_K*>(src), dst, in_dim); break;
        case TensorType::F32:  std::memcpy(dst, src, in_dim * sizeof(float)); break;
    }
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

// 4-activation-row M-tiled Q8_0 x Q8_0 GEMM micro-kernel (loads each weight block once for 4 tokens)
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
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        const float wd = fp16_to_fp32(w[b].d);
        const int8x16_t wlo = vld1q_s8(w[b].qs);
        const int8x16_t whi = vld1q_s8(w[b].qs + 16);
#if defined(__ARM_FEATURE_DOTPROD)
        int32x4_t i0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), wlo, vld1q_s8(x0[b].qs)), whi, vld1q_s8(x0[b].qs + 16));
        int32x4_t i1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), wlo, vld1q_s8(x1[b].qs)), whi, vld1q_s8(x1[b].qs + 16));
        int32x4_t i2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), wlo, vld1q_s8(x2[b].qs)), whi, vld1q_s8(x2[b].qs + 16));
        int32x4_t i3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), wlo, vld1q_s8(x3[b].qs)), whi, vld1q_s8(x3[b].qs + 16));
        a0 += static_cast<float>(vaddvq_s32(i0)) * (wd * xd0[b]);
        a1 += static_cast<float>(vaddvq_s32(i1)) * (wd * xd1[b]);
        a2 += static_cast<float>(vaddvq_s32(i2)) * (wd * xd2[b]);
        a3 += static_cast<float>(vaddvq_s32(i3)) * (wd * xd3[b]);
#else
        (void)wlo; (void)whi;
        int32_t i0 = 0, i1 = 0, i2 = 0, i3 = 0;
        for (int j = 0; j < 32; ++j) {
            const int32_t wv = w[b].qs[j];
            i0 += wv * x0[b].qs[j]; i1 += wv * x1[b].qs[j]; i2 += wv * x2[b].qs[j]; i3 += wv * x3[b].qs[j];
        }
        a0 += static_cast<float>(i0) * (wd * xd0[b]);
        a1 += static_cast<float>(i1) * (wd * xd1[b]);
        a2 += static_cast<float>(i2) * (wd * xd2[b]);
        a3 += static_cast<float>(i3) * (wd * xd3[b]);
#endif
    }
    out[0] = a0; out[1] = a1; out[2] = a2; out[3] = a3;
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

// 4-activation-row M-tiled Q4_0 x Q8_0 GEMM micro-kernel (unpacks each weight block once for 4 tokens)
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
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        const float wd = fp16_to_fp32(w[b].d);
        const uint8x16_t packed = vld1q_u8(w[b].qs);
        const int8x16_t w_lo = vaddq_s8(vreinterpretq_s8_u8(vandq_u8(packed, mask_low)), offset_m8);
        const int8x16_t w_hi = vaddq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), offset_m8);
#if defined(__ARM_FEATURE_DOTPROD)
        int32x4_t i0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w_lo, vld1q_s8(x0[b].qs)), w_hi, vld1q_s8(x0[b].qs + 16));
        int32x4_t i1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w_lo, vld1q_s8(x1[b].qs)), w_hi, vld1q_s8(x1[b].qs + 16));
        int32x4_t i2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w_lo, vld1q_s8(x2[b].qs)), w_hi, vld1q_s8(x2[b].qs + 16));
        int32x4_t i3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w_lo, vld1q_s8(x3[b].qs)), w_hi, vld1q_s8(x3[b].qs + 16));
        a0 += static_cast<float>(vaddvq_s32(i0)) * (wd * xd0[b]);
        a1 += static_cast<float>(vaddvq_s32(i1)) * (wd * xd1[b]);
        a2 += static_cast<float>(vaddvq_s32(i2)) * (wd * xd2[b]);
        a3 += static_cast<float>(vaddvq_s32(i3)) * (wd * xd3[b]);
#else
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
#endif
    }
    out[0] = a0; out[1] = a1; out[2] = a2; out[3] = a3;
}

// Arm64 NEON Q4_K x FP32 micro-kernel
inline float dot_q4_k_f32_neon(const BlockQ4_K* __restrict w, const float* __restrict x, uint32_t nb) noexcept {
    float total = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        const float d = fp16_to_fp32(w[b].d);
        const float dmin = fp16_to_fp32(w[b].dmin);
        const uint8_t* q = w[b].qs;
        const float* xb = x + b * QK_K;
        int is = 0;
        float32x4_t acc_v = vdupq_n_f32(0.0f);
        for (int j = 0; j < static_cast<int>(QK_K); j += 64) {
            uint8_t sc0, m0, sc1, m1;
            unpack_q4_k_scale_min(is + 0, w[b].scales, sc0, m0);
            unpack_q4_k_scale_min(is + 1, w[b].scales, sc1, m1);
            const float32x4_t vd1 = vdupq_n_f32(d * sc0);
            const float32x4_t vm1 = vdupq_n_f32(dmin * m0);
            const float32x4_t vd2 = vdupq_n_f32(d * sc1);
            const float32x4_t vm2 = vdupq_n_f32(dmin * m1);

            for (int l = 0; l < 32; l += 4) {
                const float qlo[4] = {
                    static_cast<float>(q[l + 0] & 0x0F),
                    static_cast<float>(q[l + 1] & 0x0F),
                    static_cast<float>(q[l + 2] & 0x0F),
                    static_cast<float>(q[l + 3] & 0x0F),
                };
                const float qhi[4] = {
                    static_cast<float>(q[l + 0] >> 4),
                    static_cast<float>(q[l + 1] >> 4),
                    static_cast<float>(q[l + 2] >> 4),
                    static_cast<float>(q[l + 3] >> 4),
                };
                float32x4_t w0 = vfmsq_f32(vmulq_f32(vld1q_f32(qlo), vd1), vdupq_n_f32(1.0f), vm1);
                float32x4_t w1 = vfmsq_f32(vmulq_f32(vld1q_f32(qhi), vd2), vdupq_n_f32(1.0f), vm2);
                acc_v = vfmaq_f32(acc_v, w0, vld1q_f32(xb + j + l));
                acc_v = vfmaq_f32(acc_v, w1, vld1q_f32(xb + j + 32 + l));
            }
            q += 32;
            is += 2;
        }
        total += vaddvq_f32(acc_v);
    }
    return total;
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

// 2-row Q6_K x Q8_0 matvec: critical for MiniCPM-V 4.7 248k-row Q6_K LM head!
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
        float acc0 = 0.0f, acc1 = 0.0f;
        for (int half = 0; half < 2; ++half) {
            const uint8_t* ql0p = b0.ql + half * 64;
            const uint8_t* qh0p = b0.qh + half * 32;
            const int8_t*  sc0p = b0.scales + half * 8;
            const uint8_t* ql1p = b1.ql + half * 64;
            const uint8_t* qh1p = b1.qh + half * 32;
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
#if defined(__ARM_FEATURE_DOTPROD)
                    const int32_t s0 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), qa[k], xv));
                    const int32_t s1 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), qb[k], xv));
#else
                    const int32_t s0 = vaddvq_s32(vaddq_s32(vpaddlq_s16(vmull_s8(vget_low_s8(qa[k]), vget_low_s8(xv))),
                                                            vpaddlq_s16(vmull_s8(vget_high_s8(qa[k]), vget_high_s8(xv)))));
                    const int32_t s1 = vaddvq_s32(vaddq_s32(vpaddlq_s16(vmull_s8(vget_low_s8(qb[k]), vget_low_s8(xv))),
                                                            vpaddlq_s16(vmull_s8(vget_high_s8(qb[k]), vget_high_s8(xv)))));
#endif
                    acc0 += static_cast<float>(sc0p[2 * k + sub] * s0) * xd_k;
                    acc1 += static_cast<float>(sc1p[2 * k + sub] * s1) * xd_k;
                }
            }
        }
        tot0 += fp16_to_fp32(b0.d) * acc0;
        tot1 += fp16_to_fp32(b1.d) * acc1;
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

// Persistent pre-spawned P-core worker pool with zero runtime heap allocations
// (safe inside DecodeAllocationTracker no-malloc scope and free of pthread_create overhead).
class PersistentSpinPool {
public:
    using TaskFn = void(*)(void* ctx, uint32_t r0, uint32_t r1);

    explicit PersistentSpinPool(uint32_t num_threads)
        : num_threads_(std::max(1u, num_threads)) {
#if defined(__ANDROID__) || defined(__linux__)
        perf_cores_ = query_android_perf_cores();
#endif
        if (num_threads_ > 1) {
            workers_.reserve(num_threads_ - 1);
            for (uint32_t t = 1; t < num_threads_; ++t) {
                workers_.emplace_back([this]() {
#if defined(__APPLE__)
                    ::pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#elif defined(__ANDROID__) || defined(__linux__)
                    if (!perf_cores_.empty()) {
                        cpu_set_t set;
                        CPU_ZERO(&set);
                        for (int c : perf_cores_) {
                            if (c >= 0 && c < CPU_SETSIZE) CPU_SET(c, &set);
                        }
                        ::sched_setaffinity(0, sizeof(set), &set);
                    }
#endif
                    worker_loop();
                });
            }
        }
    }

    ~PersistentSpinPool() {
        if (workers_.empty()) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_.store(true, std::memory_order_release);
            gen_.fetch_add(1, std::memory_order_acq_rel);
        }
        cv_.notify_all();
        for (auto& w : workers_) {
            if (w.joinable()) w.join();
        }
    }

    uint32_t size() const noexcept { return num_threads_; }

    void parallel_for(uint32_t total_rows, uint32_t tile_rows, TaskFn fn, void* ctx) noexcept {
        if (num_threads_ <= 1 || total_rows <= tile_rows || !call_mu_.try_lock()) {
            fn(ctx, 0, total_rows);
            return;
        }
        std::lock_guard<std::mutex> call_lk(call_mu_, std::adopt_lock);

        task_fn_ = fn;
        task_ctx_ = ctx;
        total_rows_ = total_rows;
        tile_rows_ = tile_rows;
        next_row_.store(0, std::memory_order_relaxed);
        pending_workers_.store(num_threads_ - 1, std::memory_order_release);

        gen_.fetch_add(1, std::memory_order_acq_rel);
        if (sleeping_workers_.load(std::memory_order_acquire) > 0) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_.notify_all();
        }

        drain_tiles();

        while (pending_workers_.load(std::memory_order_acquire) != 0) {
#if defined(__aarch64__) || defined(_M_ARM64)
            asm volatile("yield" ::: "memory");
#else
            std::this_thread::yield();
#endif
        }
    }

private:
    void drain_tiles() noexcept {
        while (true) {
            const uint32_t r0 = next_row_.fetch_add(tile_rows_, std::memory_order_relaxed);
            if (r0 >= total_rows_) break;
            const uint32_t r1 = std::min(total_rows_, r0 + tile_rows_);
            task_fn_(task_ctx_, r0, r1);
        }
    }

    void worker_loop() noexcept {
        uint64_t seen_gen = 0;
        while (true) {
            // Brief zero-syscall spin (~150us) covers RMSNorm/SwiGLU gaps between layers inside a forward pass,
            // eliminating 160+ pthread_cond_broadcast kernel wakeups per token while still parking cleanly when idle!
            uint64_t cur_gen = gen_.load(std::memory_order_acquire);
            if (cur_gen == seen_gen && !stop_.load(std::memory_order_acquire)) {
                for (int spin = 0; spin < 4000; ++spin) {
#if defined(__aarch64__) || defined(_M_ARM64)
                    asm volatile("yield" ::: "memory");
#else
                    std::this_thread::yield();
#endif
                    cur_gen = gen_.load(std::memory_order_acquire);
                    if (cur_gen != seen_gen || stop_.load(std::memory_order_acquire)) break;
                }
            }
            if (cur_gen == seen_gen && !stop_.load(std::memory_order_acquire)) {
                std::unique_lock<std::mutex> lk(mu_);
                sleeping_workers_.fetch_add(1, std::memory_order_acq_rel);
                cv_.wait(lk, [&]() {
                    return gen_.load(std::memory_order_acquire) != seen_gen ||
                           stop_.load(std::memory_order_acquire);
                });
                sleeping_workers_.fetch_sub(1, std::memory_order_acq_rel);
            }
            if (stop_.load(std::memory_order_acquire)) return;
            seen_gen = gen_.load(std::memory_order_acquire);
            drain_tiles();
            pending_workers_.fetch_sub(1, std::memory_order_release);
        }
    }

    uint32_t num_threads_ = 1;
    std::vector<int> perf_cores_;
    std::vector<std::thread> workers_;
    std::mutex call_mu_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::atomic<uint64_t> gen_{0};
    std::atomic<bool> stop_{false};
    std::atomic<uint32_t> sleeping_workers_{0};

    TaskFn task_fn_ = nullptr;
    void* task_ctx_ = nullptr;
    uint32_t total_rows_ = 0;
    uint32_t tile_rows_ = 64;
    std::atomic<uint32_t> next_row_{0};
    std::atomic<uint32_t> pending_workers_{0};
};

} // namespace

class KleidiAICpuBackend final : public ComputeBackend {
public:
    explicit KleidiAICpuBackend(uint32_t num_threads)
        : num_threads_(num_threads == 0
              ? std::clamp(query_performance_cpu_cores(), 1u, 8u)
              : std::clamp(num_threads, 1u, 16u)),
          use_dotprod_(has_runtime_arm_dotprod()),
          pool_(num_threads_),
          ref_(create_cpu_ref_backend()) {}

    prt_backend_type_t type() const noexcept override { return PRT_BACKEND_KLEIDIAI_CPU; }
    const char* name() const noexcept override { return "Arm64-KleidiAI-NEON-SIMD"; }

    void matvec(
        TensorType w_type,
        const void* w_data,
        const float* x,
        float* y,
        uint32_t out_dim,
        uint32_t in_dim,
        StaticArena& scratch
    ) override {
#if defined(__aarch64__) || defined(_M_ARM64)
        if (((w_type == TensorType::Q4_0 || w_type == TensorType::Q8_0) && (in_dim % QK8_0) == 0) ||
            (w_type == TensorType::Q6_K && (in_dim % QK_K) == 0)) {
            StaticArena::Scope scope(scratch);
            const uint32_t nb = in_dim / QK8_0;
            BlockQ8_0* x_q8 = scratch.alloc_array<BlockQ8_0>(nb);
            float* x_d = scratch.alloc_array<float>(nb);
            if (x_q8 && x_d) {
                quantize_row_q8_0_neon(x, x_q8, x_d, in_dim);
                const size_t row_bytes = tensor_row_bytes(w_type, in_dim);
                const auto* base = static_cast<const uint8_t*>(w_data);

                struct MatvecCtx {
                    TensorType w_type;
                    const uint8_t* base;
                    size_t row_bytes;
                    const BlockQ8_0* x_q8;
                    const float* x_d;
                    float* y;
                    uint32_t nb;
                    bool use_dp;
                } ctx {w_type, base, row_bytes, x_q8, x_d, y, nb, use_dotprod_};

                auto task_fn = +[](void* raw, uint32_t r0, uint32_t r1) {
                    const auto& c = *static_cast<const MatvecCtx*>(raw);
                    uint32_t r = r0;
                    if (c.w_type == TensorType::Q4_0) {
                        for (; r + 1 < r1; r += 2) {
                            const auto* row0 = reinterpret_cast<const BlockQ4_0*>(c.base + static_cast<size_t>(r) * c.row_bytes);
                            const auto* row1 = reinterpret_cast<const BlockQ4_0*>(c.base + static_cast<size_t>(r + 1) * c.row_bytes);
                            if (c.use_dp) dot_q4_0_q8_0_2r_dp(row0, row1, c.x_q8, c.x_d, c.nb, c.y[r], c.y[r + 1]);
                            else          dot_q4_0_q8_0_2r_neon(row0, row1, c.x_q8, c.x_d, c.nb, c.y[r], c.y[r + 1]);
                        }
                        if (r < r1) {
                            const auto* row = reinterpret_cast<const BlockQ4_0*>(c.base + static_cast<size_t>(r) * c.row_bytes);
                            c.y[r] = c.use_dp
                                ? dot_q4_0_q8_0_1r_dp(row, c.x_q8, c.x_d, c.nb)
                                : dot_q4_0_q8_0_neon(row, c.x_q8, c.x_d, c.nb);
                        }
                    } else if (c.w_type == TensorType::Q6_K) {
                        const uint32_t nb256 = c.nb / 8;
                        for (; r + 1 < r1; r += 2) {
                            const auto* row0 = reinterpret_cast<const BlockQ6_K*>(c.base + static_cast<size_t>(r) * c.row_bytes);
                            const auto* row1 = reinterpret_cast<const BlockQ6_K*>(c.base + static_cast<size_t>(r + 1) * c.row_bytes);
                            if (c.use_dp) dot_q6_k_q8_0_2r_dp(row0, row1, c.x_q8, c.x_d, nb256, c.y[r], c.y[r + 1]);
                            else          dot_q6_k_q8_0_2r_neon(row0, row1, c.x_q8, c.x_d, nb256, c.y[r], c.y[r + 1]);
                        }
                        if (r < r1) {
                            const auto* row = reinterpret_cast<const BlockQ6_K*>(c.base + static_cast<size_t>(r) * c.row_bytes);
                            c.y[r] = c.use_dp
                                ? dot_q6_k_q8_0_1r_dp(row, c.x_q8, c.x_d, nb256)
                                : dot_q6_k_q8_0_neon(row, c.x_q8, c.x_d, nb256);
                        }
                    } else {
                        for (; r + 1 < r1; r += 2) {
                            const auto* row0 = reinterpret_cast<const BlockQ8_0*>(c.base + static_cast<size_t>(r) * c.row_bytes);
                            const auto* row1 = reinterpret_cast<const BlockQ8_0*>(c.base + static_cast<size_t>(r + 1) * c.row_bytes);
                            if (c.use_dp) dot_q8_0_q8_0_2r_dp(row0, row1, c.x_q8, c.x_d, c.nb, c.y[r], c.y[r + 1]);
                            else          dot_q8_0_q8_0_2r_neon(row0, row1, c.x_q8, c.x_d, c.nb, c.y[r], c.y[r + 1]);
                        }
                        if (r < r1) {
                            const auto* row = reinterpret_cast<const BlockQ8_0*>(c.base + static_cast<size_t>(r) * c.row_bytes);
                            c.y[r] = c.use_dp
                                ? dot_q8_0_q8_0_1r_dp(row, c.x_q8, c.x_d, c.nb)
                                : dot_q8_0_q8_0_neon(row, c.x_q8, c.x_d, c.nb);
                        }
                    }
                };
                if (num_threads_ <= 1 || out_dim < 256) {
                    task_fn(&ctx, 0, out_dim);
                } else {
                    const uint32_t tile = std::max(64u, (out_dim / (num_threads_ * 16u)) & ~1u);
                    pool_.parallel_for(out_dim, tile, task_fn, &ctx);
                }
                return;
            }
        }
        if (w_type == TensorType::BF16 || w_type == TensorType::F16 || w_type == TensorType::F32) {
            const size_t row_bytes = tensor_row_bytes(w_type, in_dim);
            struct FloatMatvecCtx {
                TensorType w_type;
                const uint8_t* base;
                size_t row_bytes;
                const float* x;
                float* y;
                uint32_t in_dim;
            } ctx {w_type, static_cast<const uint8_t*>(w_data), row_bytes, x, y, in_dim};
            auto task_fn = +[](void* raw, uint32_t r0, uint32_t r1) {
                const auto& c = *static_cast<const FloatMatvecCtx*>(raw);
                if (c.w_type == TensorType::BF16) {
                    for (uint32_t r = r0; r < r1; ++r) {
                        c.y[r] = dot_bf16_f32_neon(reinterpret_cast<const uint16_t*>(c.base + static_cast<size_t>(r) * c.row_bytes), c.x, c.in_dim);
                    }
                } else if (c.w_type == TensorType::F16) {
                    for (uint32_t r = r0; r < r1; ++r) {
                        c.y[r] = dot_f16_f32_neon(reinterpret_cast<const uint16_t*>(c.base + static_cast<size_t>(r) * c.row_bytes), c.x, c.in_dim);
                    }
                } else {
                    for (uint32_t r = r0; r < r1; ++r) {
                        c.y[r] = dot_f32_f32_neon(reinterpret_cast<const float*>(c.base + static_cast<size_t>(r) * c.row_bytes), c.x, c.in_dim);
                    }
                }
            };
            if (num_threads_ <= 1 || out_dim < 256) {
                task_fn(&ctx, 0, out_dim);
            } else {
                pool_.parallel_for(out_dim, 64, task_fn, &ctx);
            }
            return;
        }
        if (w_type == TensorType::Q4_K && (in_dim % QK_K) == 0) {
            const uint32_t nb = in_dim / QK_K;
            const size_t row_bytes = tensor_row_bytes(w_type, in_dim);
            const auto* base = static_cast<const uint8_t*>(w_data);
            for (uint32_t r = 0; r < out_dim; ++r) {
                const auto* row = reinterpret_cast<const BlockQ4_K*>(base + static_cast<size_t>(r) * row_bytes);
                y[r] = dot_q4_k_f32_neon(row, x, nb);
            }
            return;
        }
#endif
        ref_->matvec(w_type, w_data, x, y, out_dim, in_dim, scratch);
    }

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
        if (batch_m == 1) {
            matvec(w_type, w_data, x, y, out_dim, in_dim, scratch);
            return;
        }
#if defined(__APPLE__)
        // Apple Accelerate AMX hardware fast-path (1.5-6+ TFLOP/s on A15..M5 Max!):
        // - Direct cblas_sgemm for F32 (outside decode no-malloc guard)
        // - Parallel NEON strip-dequant into a bounded <=4 MB arena tile + AMX cblas_sgemm
        //   for BF16/F16/Q4_0/Q8_0/Q6_K/Q4_K when batch_m >= 16 (LLM Prompt Prefill & SigLIP ViT!).
        const bool in_decode_guard = DecodeAllocationTracker::is_in_decode_scope();
        if (w_type == TensorType::F32 && !in_decode_guard) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            cblas_sgemm(
                CblasRowMajor, CblasNoTrans, CblasTrans,
                static_cast<int>(batch_m), static_cast<int>(out_dim), static_cast<int>(in_dim),
                1.0f, x, static_cast<int>(in_dim),
                static_cast<const float*>(w_data), static_cast<int>(in_dim),
                0.0f, y, static_cast<int>(out_dim)
            );
#pragma clang diagnostic pop
            return;
        }
        const uint32_t amx_min_m = (w_type == TensorType::BF16 || w_type == TensorType::F16) ? 4u : 16u;
        if (!in_decode_guard && batch_m >= amx_min_m && in_dim > 0) {
            StaticArena::Scope scope(scratch);
            // Pick a bounded tile of weight rows (up to 12 MB when arena permits, auto-scaled on tight arenas)
            // so AMX cblas_sgemm runs large tiles without ever waking PersistentSpinPool to starve GCD/AMX!
            const size_t avail_floats = (scratch.capacity() > scratch.used() + 65536)
                ? ((scratch.capacity() - scratch.used() - 65536) / sizeof(float))
                : 0;
            const uint32_t max_tile_rows = std::min<uint32_t>(
                out_dim,
                std::min<uint32_t>(4096u, static_cast<uint32_t>(std::min<size_t>(avail_floats, 5ULL * 1024ULL * 1024ULL) / in_dim))
            );
            if (max_tile_rows >= 16u || (max_tile_rows == out_dim && max_tile_rows >= 1u)) {
                float* w_tile = scratch.alloc_array<float>(static_cast<size_t>(max_tile_rows) * in_dim);
                if (w_tile) {
                    const size_t row_bytes = tensor_row_bytes(w_type, in_dim);
                    const auto* base = static_cast<const uint8_t*>(w_data);
                    for (uint32_t r0 = 0; r0 < out_dim; r0 += max_tile_rows) {
                        const uint32_t r_cnt = std::min(max_tile_rows, out_dim - r0);
                        // Single-thread NEON row dequant avoids waking PersistentSpinPool (which would spin on
                        // P-cores and starve Apple Accelerate's multi-core AMX cblas_sgemm by 5-8x!).
                        for (uint32_t i = 0; i < r_cnt; ++i) {
                            dequantize_row_any(w_type, base + static_cast<size_t>(r0 + i) * row_bytes,
                                               w_tile + static_cast<size_t>(i) * in_dim, in_dim);
                        }
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
                        cblas_sgemm(
                            CblasRowMajor, CblasNoTrans, CblasTrans,
                            static_cast<int>(batch_m), static_cast<int>(r_cnt), static_cast<int>(in_dim),
                            1.0f, x, static_cast<int>(in_dim),
                            w_tile, static_cast<int>(in_dim),
                            0.0f, y + r0, static_cast<int>(out_dim)
                        );
#pragma clang diagnostic pop
                    }
                    return;
                }
            }
        }
#endif
#if defined(__aarch64__) || defined(_M_ARM64)
        // Zero-malloc 4-M register-blocked NEON vdotq_s32 GEMM (Jump-Ahead micro-prefill & non-Apple Arm64):
        // Quantize all M activation rows once into Q8_0 + precomputed scales, then unpack each weight row once per 4 tokens!
        if (((w_type == TensorType::Q4_0 || w_type == TensorType::Q8_0) && (in_dim % QK8_0) == 0) ||
            (w_type == TensorType::Q6_K && (in_dim % QK_K) == 0)) {
            StaticArena::Scope scope(scratch);
            const uint32_t nb = in_dim / QK8_0;
            BlockQ8_0* x_q8_all = scratch.alloc_array<BlockQ8_0>(static_cast<size_t>(batch_m) * nb);
            float* x_d_all      = scratch.alloc_array<float>(static_cast<size_t>(batch_m) * nb);
            if (x_q8_all && x_d_all) {
                for (uint32_t m = 0; m < batch_m; ++m) {
                    quantize_row_q8_0_neon(
                        x + static_cast<size_t>(m) * in_dim,
                        x_q8_all + static_cast<size_t>(m) * nb,
                        x_d_all + static_cast<size_t>(m) * nb,
                        in_dim
                    );
                }
                const size_t row_bytes = tensor_row_bytes(w_type, in_dim);
                const auto* base = static_cast<const uint8_t*>(w_data);

                struct MatmulCtx {
                    TensorType w_type;
                    const uint8_t* base;
                    size_t row_bytes;
                    const BlockQ8_0* x_q8_all;
                    const float* x_d_all;
                    float* y;
                    uint32_t batch_m;
                    uint32_t out_dim;
                    uint32_t nb;
                    bool use_dp;
                } ctx {w_type, base, row_bytes, x_q8_all, x_d_all, y, batch_m, out_dim, nb, use_dotprod_};

                auto task_fn = +[](void* raw, uint32_t r0, uint32_t r1) {
                    const auto& c = *static_cast<const MatmulCtx*>(raw);
                    const uint32_t nb = c.nb;
                    for (uint32_t r = r0; r < r1; ++r) {
                        const uint8_t* w_row = c.base + static_cast<size_t>(r) * c.row_bytes;
                        uint32_t m = 0;
                        if (c.w_type == TensorType::Q4_0) {
                            const auto* w4 = reinterpret_cast<const BlockQ4_0*>(w_row);
                            for (; m + 3 < c.batch_m; m += 4) {
                                float out4[4];
                                if (c.use_dp) {
                                    dot_q4_0_q8_0_4m_dp(
                                        w4,
                                        c.x_q8_all + static_cast<size_t>(m + 0) * nb,
                                        c.x_q8_all + static_cast<size_t>(m + 1) * nb,
                                        c.x_q8_all + static_cast<size_t>(m + 2) * nb,
                                        c.x_q8_all + static_cast<size_t>(m + 3) * nb,
                                        c.x_d_all + static_cast<size_t>(m + 0) * nb,
                                        c.x_d_all + static_cast<size_t>(m + 1) * nb,
                                        c.x_d_all + static_cast<size_t>(m + 2) * nb,
                                        c.x_d_all + static_cast<size_t>(m + 3) * nb,
                                        nb, out4);
                                } else {
                                    dot_q4_0_q8_0_4m_neon(
                                        w4,
                                        c.x_q8_all + static_cast<size_t>(m + 0) * nb,
                                        c.x_q8_all + static_cast<size_t>(m + 1) * nb,
                                        c.x_q8_all + static_cast<size_t>(m + 2) * nb,
                                        c.x_q8_all + static_cast<size_t>(m + 3) * nb,
                                        c.x_d_all + static_cast<size_t>(m + 0) * nb,
                                        c.x_d_all + static_cast<size_t>(m + 1) * nb,
                                        c.x_d_all + static_cast<size_t>(m + 2) * nb,
                                        c.x_d_all + static_cast<size_t>(m + 3) * nb,
                                        nb, out4);
                                }
                                c.y[static_cast<size_t>(m + 0) * c.out_dim + r] = out4[0];
                                c.y[static_cast<size_t>(m + 1) * c.out_dim + r] = out4[1];
                                c.y[static_cast<size_t>(m + 2) * c.out_dim + r] = out4[2];
                                c.y[static_cast<size_t>(m + 3) * c.out_dim + r] = out4[3];
                            }
                            if (m + 1 < c.batch_m && c.use_dp) {
                                float out2[2];
                                dot_q4_0_q8_0_2m_dp(
                                    w4,
                                    c.x_q8_all + static_cast<size_t>(m + 0) * nb,
                                    c.x_q8_all + static_cast<size_t>(m + 1) * nb,
                                    c.x_d_all + static_cast<size_t>(m + 0) * nb,
                                    c.x_d_all + static_cast<size_t>(m + 1) * nb,
                                    nb, out2);
                                c.y[static_cast<size_t>(m + 0) * c.out_dim + r] = out2[0];
                                c.y[static_cast<size_t>(m + 1) * c.out_dim + r] = out2[1];
                                m += 2;
                            }
                            for (; m < c.batch_m; ++m) {
                                c.y[static_cast<size_t>(m) * c.out_dim + r] = c.use_dp
                                    ? dot_q4_0_q8_0_1r_dp(w4, c.x_q8_all + static_cast<size_t>(m) * nb, c.x_d_all + static_cast<size_t>(m) * nb, nb)
                                    : dot_q4_0_q8_0_neon(w4, c.x_q8_all + static_cast<size_t>(m) * nb, c.x_d_all + static_cast<size_t>(m) * nb, nb);
                            }
                        } else if (c.w_type == TensorType::Q6_K) {
                            const auto* w6 = reinterpret_cast<const BlockQ6_K*>(w_row);
                            const uint32_t nb256 = nb / 8;
                            for (; m + 3 < c.batch_m; m += 4) {
                                float out4[4];
                                if (c.use_dp) {
                                    dot_q6_k_q8_0_4m_dp(
                                        w6,
                                        c.x_q8_all + static_cast<size_t>(m + 0) * nb,
                                        c.x_q8_all + static_cast<size_t>(m + 1) * nb,
                                        c.x_q8_all + static_cast<size_t>(m + 2) * nb,
                                        c.x_q8_all + static_cast<size_t>(m + 3) * nb,
                                        c.x_d_all + static_cast<size_t>(m + 0) * nb,
                                        c.x_d_all + static_cast<size_t>(m + 1) * nb,
                                        c.x_d_all + static_cast<size_t>(m + 2) * nb,
                                        c.x_d_all + static_cast<size_t>(m + 3) * nb,
                                        nb256, out4);
                                } else {
                                    dot_q6_k_q8_0_4m_neon(
                                        w6,
                                        c.x_q8_all + static_cast<size_t>(m + 0) * nb,
                                        c.x_q8_all + static_cast<size_t>(m + 1) * nb,
                                        c.x_q8_all + static_cast<size_t>(m + 2) * nb,
                                        c.x_q8_all + static_cast<size_t>(m + 3) * nb,
                                        c.x_d_all + static_cast<size_t>(m + 0) * nb,
                                        c.x_d_all + static_cast<size_t>(m + 1) * nb,
                                        c.x_d_all + static_cast<size_t>(m + 2) * nb,
                                        c.x_d_all + static_cast<size_t>(m + 3) * nb,
                                        nb256, out4);
                                }
                                c.y[static_cast<size_t>(m + 0) * c.out_dim + r] = out4[0];
                                c.y[static_cast<size_t>(m + 1) * c.out_dim + r] = out4[1];
                                c.y[static_cast<size_t>(m + 2) * c.out_dim + r] = out4[2];
                                c.y[static_cast<size_t>(m + 3) * c.out_dim + r] = out4[3];
                            }
                            for (; m < c.batch_m; ++m) {
                                c.y[static_cast<size_t>(m) * c.out_dim + r] = c.use_dp
                                    ? dot_q6_k_q8_0_1r_dp(w6, c.x_q8_all + static_cast<size_t>(m) * nb, c.x_d_all + static_cast<size_t>(m) * nb, nb256)
                                    : dot_q6_k_q8_0_neon(w6, c.x_q8_all + static_cast<size_t>(m) * nb, c.x_d_all + static_cast<size_t>(m) * nb, nb256);
                            }
                        } else {
                            const auto* w8 = reinterpret_cast<const BlockQ8_0*>(w_row);
                            for (; m + 3 < c.batch_m; m += 4) {
                                float out4[4];
                                if (c.use_dp) {
                                    dot_q8_0_q8_0_4m_dp(
                                        w8,
                                        c.x_q8_all + static_cast<size_t>(m + 0) * nb,
                                        c.x_q8_all + static_cast<size_t>(m + 1) * nb,
                                        c.x_q8_all + static_cast<size_t>(m + 2) * nb,
                                        c.x_q8_all + static_cast<size_t>(m + 3) * nb,
                                        c.x_d_all + static_cast<size_t>(m + 0) * nb,
                                        c.x_d_all + static_cast<size_t>(m + 1) * nb,
                                        c.x_d_all + static_cast<size_t>(m + 2) * nb,
                                        c.x_d_all + static_cast<size_t>(m + 3) * nb,
                                        nb, out4);
                                } else {
                                    dot_q8_0_q8_0_4m_neon(
                                        w8,
                                        c.x_q8_all + static_cast<size_t>(m + 0) * nb,
                                        c.x_q8_all + static_cast<size_t>(m + 1) * nb,
                                        c.x_q8_all + static_cast<size_t>(m + 2) * nb,
                                        c.x_q8_all + static_cast<size_t>(m + 3) * nb,
                                        c.x_d_all + static_cast<size_t>(m + 0) * nb,
                                        c.x_d_all + static_cast<size_t>(m + 1) * nb,
                                        c.x_d_all + static_cast<size_t>(m + 2) * nb,
                                        c.x_d_all + static_cast<size_t>(m + 3) * nb,
                                        nb, out4);
                                }
                                c.y[static_cast<size_t>(m + 0) * c.out_dim + r] = out4[0];
                                c.y[static_cast<size_t>(m + 1) * c.out_dim + r] = out4[1];
                                c.y[static_cast<size_t>(m + 2) * c.out_dim + r] = out4[2];
                                c.y[static_cast<size_t>(m + 3) * c.out_dim + r] = out4[3];
                            }
                            if (m + 1 < c.batch_m && c.use_dp) {
                                float out2[2];
                                dot_q8_0_q8_0_2m_dp(
                                    w8,
                                    c.x_q8_all + static_cast<size_t>(m + 0) * nb,
                                    c.x_q8_all + static_cast<size_t>(m + 1) * nb,
                                    c.x_d_all + static_cast<size_t>(m + 0) * nb,
                                    c.x_d_all + static_cast<size_t>(m + 1) * nb,
                                    nb, out2);
                                c.y[static_cast<size_t>(m + 0) * c.out_dim + r] = out2[0];
                                c.y[static_cast<size_t>(m + 1) * c.out_dim + r] = out2[1];
                                m += 2;
                            }
                            for (; m < c.batch_m; ++m) {
                                c.y[static_cast<size_t>(m) * c.out_dim + r] = c.use_dp
                                    ? dot_q8_0_q8_0_1r_dp(w8, c.x_q8_all + static_cast<size_t>(m) * nb, c.x_d_all + static_cast<size_t>(m) * nb, nb)
                                    : dot_q8_0_q8_0_neon(w8, c.x_q8_all + static_cast<size_t>(m) * nb, c.x_d_all + static_cast<size_t>(m) * nb, nb);
                            }
                        }
                    }
                };
                if (num_threads_ <= 1 || out_dim * batch_m < 256) {
                    task_fn(&ctx, 0, out_dim);
                } else {
                    pool_.parallel_for(out_dim, 64, task_fn, &ctx);
                }
                return;
            }
        }
        // 4-M weight-reusing NEON F32 GEMM (prevents Jump-Ahead from re-reading F32 output weights M times!)
        if (w_type == TensorType::F32 && in_dim > 0) {
            struct F32MatmulCtx {
                const float* w;
                const float* x;
                float* y;
                uint32_t batch_m, out_dim, in_dim;
            } ctx {static_cast<const float*>(w_data), x, y, batch_m, out_dim, in_dim};
            auto task_fn = +[](void* raw, uint32_t r0, uint32_t r1) {
                const auto& c = *static_cast<const F32MatmulCtx*>(raw);
                for (uint32_t r = r0; r < r1; ++r) {
                    const float* w_row = c.w + static_cast<size_t>(r) * c.in_dim;
                    uint32_t m = 0;
                    for (; m + 3 < c.batch_m; m += 4) {
                        const float* x0 = c.x + static_cast<size_t>(m + 0) * c.in_dim;
                        const float* x1 = c.x + static_cast<size_t>(m + 1) * c.in_dim;
                        const float* x2 = c.x + static_cast<size_t>(m + 2) * c.in_dim;
                        const float* x3 = c.x + static_cast<size_t>(m + 3) * c.in_dim;
                        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                        float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
                        uint32_t i = 0;
                        for (; i + 3 < c.in_dim; i += 4) {
                            const float32x4_t wv = vld1q_f32(w_row + i);
                            a0 = vfmaq_f32(a0, wv, vld1q_f32(x0 + i));
                            a1 = vfmaq_f32(a1, wv, vld1q_f32(x1 + i));
                            a2 = vfmaq_f32(a2, wv, vld1q_f32(x2 + i));
                            a3 = vfmaq_f32(a3, wv, vld1q_f32(x3 + i));
                        }
                        float s0 = vaddvq_f32(a0), s1 = vaddvq_f32(a1), s2 = vaddvq_f32(a2), s3 = vaddvq_f32(a3);
                        for (; i < c.in_dim; ++i) {
                            const float wv = w_row[i];
                            s0 += wv * x0[i]; s1 += wv * x1[i]; s2 += wv * x2[i]; s3 += wv * x3[i];
                        }
                        c.y[static_cast<size_t>(m + 0) * c.out_dim + r] = s0;
                        c.y[static_cast<size_t>(m + 1) * c.out_dim + r] = s1;
                        c.y[static_cast<size_t>(m + 2) * c.out_dim + r] = s2;
                        c.y[static_cast<size_t>(m + 3) * c.out_dim + r] = s3;
                    }
                    for (; m < c.batch_m; ++m) {
                        c.y[static_cast<size_t>(m) * c.out_dim + r] =
                            dot_f32_f32_neon(w_row, c.x + static_cast<size_t>(m) * c.in_dim, c.in_dim);
                    }
                }
            };
            if (num_threads_ <= 1 || out_dim * batch_m < 256) task_fn(&ctx, 0, out_dim);
            else pool_.parallel_for(out_dim, 64, task_fn, &ctx);
            return;
        }
#endif
        for (uint32_t m = 0; m < batch_m; ++m) {
            matvec(w_type, w_data, x + static_cast<size_t>(m) * in_dim, y + static_cast<size_t>(m) * out_dim, out_dim, in_dim, scratch);
        }
    }

    void rmsnorm(
        const float* x,
        const float* weight,
        float* y,
        uint32_t batch_m,
        uint32_t dim,
        float eps
    ) override {
#if defined(__aarch64__) || defined(_M_ARM64)
        for (uint32_t m = 0; m < batch_m; ++m) {
            const float* xm = x + static_cast<size_t>(m) * dim;
            float* ym = y + static_cast<size_t>(m) * dim;
            float32x4_t acc = vdupq_n_f32(0.0f);
            uint32_t i = 0;
            for (; i + 3 < dim; i += 4) {
                float32x4_t v = vld1q_f32(xm + i);
                acc = vfmaq_f32(acc, v, v);
            }
            float ss = vaddvq_f32(acc);
            for (; i < dim; ++i) ss += xm[i] * xm[i];
            const float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(dim) + eps);
            const float32x4_t vscale = vdupq_n_f32(inv_rms);
            i = 0;
            for (; i + 3 < dim; i += 4) {
                vst1q_f32(ym + i, vmulq_f32(vmulq_f32(vld1q_f32(xm + i), vscale), vld1q_f32(weight + i)));
            }
            for (; i < dim; ++i) ym[i] = xm[i] * inv_rms * weight[i];
        }
#else
        ref_->rmsnorm(x, weight, y, batch_m, dim, eps);
#endif
    }

    void layernorm(
        const float* x,
        const float* weight,
        const float* bias,
        float* y,
        uint32_t batch_m,
        uint32_t dim,
        float eps
    ) override {
#if defined(__aarch64__) || defined(_M_ARM64)
        struct LnCtx {
            const float* x;
            const float* weight;
            const float* bias;
            float* y;
            uint32_t dim;
            float eps;
        } ctx {x, weight, bias, y, dim, eps};
        auto fn = +[](void* raw, uint32_t m0, uint32_t m1) {
            const auto& c = *static_cast<const LnCtx*>(raw);
            const uint32_t dim = c.dim;
            const float inv_dim = 1.0f / static_cast<float>(dim);
            for (uint32_t m = m0; m < m1; ++m) {
                const float* xm = c.x + static_cast<size_t>(m) * dim;
                float* ym = c.y + static_cast<size_t>(m) * dim;
                float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
                uint32_t i = 0;
                for (; i + 7 < dim; i += 8) {
                    s0 = vaddq_f32(s0, vld1q_f32(xm + i));
                    s1 = vaddq_f32(s1, vld1q_f32(xm + i + 4));
                }
                float sum = vaddvq_f32(vaddq_f32(s0, s1));
                for (; i < dim; ++i) sum += xm[i];
                const float mean = sum * inv_dim;

                const float32x4_t vmean = vdupq_n_f32(mean);
                float32x4_t v0 = vdupq_n_f32(0.0f), v1 = vdupq_n_f32(0.0f);
                i = 0;
                for (; i + 7 < dim; i += 8) {
                    const float32x4_t d0 = vsubq_f32(vld1q_f32(xm + i),     vmean);
                    const float32x4_t d1 = vsubq_f32(vld1q_f32(xm + i + 4), vmean);
                    v0 = vfmaq_f32(v0, d0, d0);
                    v1 = vfmaq_f32(v1, d1, d1);
                }
                float var = vaddvq_f32(vaddq_f32(v0, v1));
                for (; i < dim; ++i) { const float d = xm[i] - mean; var += d * d; }
                const float inv_std = 1.0f / std::sqrt(var * inv_dim + c.eps);
                const float32x4_t vinv = vdupq_n_f32(inv_std);
                i = 0;
                if (c.bias) {
                    for (; i + 3 < dim; i += 4) {
                        const float32x4_t nv = vmulq_f32(vsubq_f32(vld1q_f32(xm + i), vmean), vinv);
                        vst1q_f32(ym + i, vfmaq_f32(vld1q_f32(c.bias + i), nv, vld1q_f32(c.weight + i)));
                    }
                    for (; i < dim; ++i) ym[i] = (xm[i] - mean) * inv_std * c.weight[i] + c.bias[i];
                } else {
                    for (; i + 3 < dim; i += 4) {
                        const float32x4_t nv = vmulq_f32(vsubq_f32(vld1q_f32(xm + i), vmean), vinv);
                        vst1q_f32(ym + i, vmulq_f32(nv, vld1q_f32(c.weight + i)));
                    }
                    for (; i < dim; ++i) ym[i] = (xm[i] - mean) * inv_std * c.weight[i];
                }
            }
        };
        // Never wake PersistentSpinPool during layernorm (keeps AMX GCD cores uncontested during ViT!)
        fn(&ctx, 0, batch_m);
#else
        ref_->layernorm(x, weight, bias, y, batch_m, dim, eps);
#endif
    }

    void rope_inplace(
        float* qk,
        uint32_t batch_m,
        uint32_t num_heads,
        uint32_t head_dim,
        const uint32_t* pos_ids,
        float rope_theta,
        bool neox_style
    ) override {
        ref_->rope_inplace(qk, batch_m, num_heads, head_dim, pos_ids, rope_theta, neox_style);
    }

    void swiglu(const float* gate, const float* up, float* out, uint32_t n) override {
#if defined(__APPLE__)
        float tmp[256];
        for (uint32_t off = 0; off < n; off += 256) {
            const int cnt = static_cast<int>(std::min(256u, n - off));
            for (int i = 0; i < cnt; ++i) tmp[i] = -gate[off + i];
            vvexpf(tmp, tmp, &cnt);
            for (int i = 0; i < cnt; ++i) out[off + i] = (gate[off + i] / (1.0f + tmp[i])) * up[off + i];
        }
#else
        for (uint32_t i = 0; i < n; ++i) {
            const float g = gate[i];
            out[i] = (g / (1.0f + std::exp(-g))) * up[i];
        }
#endif
    }

    void gelu_inplace(float* x, uint32_t n) override {
#if defined(__APPLE__)
        // Fast Apple vForce vvtanhf without waking PersistentSpinPool (keeps AMX GCD cores uncontested!)
        constexpr float kSqrt2OverPi = 0.7978845608f;
        float tmp[256];
        for (uint32_t off = 0; off < n; off += 256) {
            const int cnt = static_cast<int>(std::min(256u, n - off));
            for (int i = 0; i < cnt; ++i) {
                const float v = x[off + i];
                tmp[i] = kSqrt2OverPi * (v + 0.044715f * v * v * v);
            }
            vvtanhf(tmp, tmp, &cnt);
            for (int i = 0; i < cnt; ++i) {
                x[off + i] = 0.5f * x[off + i] * (1.0f + tmp[i]);
            }
        }
#else
        ref_->gelu_inplace(x, n);
#endif
    }

    void gelu_erf_inplace(float* x, uint32_t n) override {
        ComputeBackend::gelu_erf_inplace(x, n);
    }

    // Parallel Arm64 NEON Gated DeltaNet recurrent step (0 heap allocs, fused 1-write-per-row algebra!):
    // Cuts state memory write traffic by 50% vs 2-pass store and parallelizes across all Hv value heads.
    void gated_delta_net_step(
        const float* q,
        const float* k,
        const float* v,
        const float* alpha,
        const float* beta,
        const float* dt_bias,
        const float* a_neg,
        float* S,
        float* out,
        uint32_t Hk,
        uint32_t Hv,
        uint32_t Sk,
        uint32_t Sv,
        float out_scale
    ) override {
#if defined(__aarch64__) || defined(_M_ARM64)
        struct DeltaCtx {
            const float* q;
            const float* k;
            const float* v;
            const float* alpha;
            const float* beta;
            const float* dt_bias;
            const float* a_neg;
            float* S;
            float* out;
            uint32_t Hk, Sk, Sv;
            float out_scale;
        } ctx {q, k, v, alpha, beta, dt_bias, a_neg, S, out, Hk, Sk, Sv, out_scale};

        auto fn = +[](void* raw, uint32_t h0, uint32_t h1) {
            const auto& c = *static_cast<const DeltaCtx*>(raw);
            const uint32_t Sk = c.Sk;
            const uint32_t Sv = c.Sv;
            for (uint32_t hv = h0; hv < h1; ++hv) {
                const float bta = 1.0f / (1.0f + std::exp(-c.beta[hv]));
                const float ab = c.alpha[hv] + c.dt_bias[hv];
                const float softplus = (ab > 20.0f) ? ab : std::log1p(std::exp(ab));
                const float decay = std::exp(softplus * c.a_neg[hv]);
                const float32x4_t vdecay = vdupq_n_f32(decay);

                const float* qd = c.q + static_cast<size_t>(hv % c.Hk) * Sk;
                const float* kd = c.k + static_cast<size_t>(hv % c.Hk) * Sk;
                const float* vd = c.v + static_cast<size_t>(hv) * Sv;
                float* Mh = c.S + static_cast<size_t>(hv) * Sv * Sk;
                float* od = c.out + static_cast<size_t>(hv) * Sv;

                for (uint32_t j = 0; j < Sv; ++j) {
                    float* __restrict row = Mh + static_cast<size_t>(j) * Sk;
                    // Pass 1 (read-only): raw_dk = dot(row, k) -> no redundant write to DRAM!
                    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
                    float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
                    uint32_t i = 0;
                    for (; i + 15 < Sk; i += 16) {
                        s0 = vfmaq_f32(s0, vld1q_f32(row + i +  0), vld1q_f32(kd + i +  0));
                        s1 = vfmaq_f32(s1, vld1q_f32(row + i +  4), vld1q_f32(kd + i +  4));
                        s2 = vfmaq_f32(s2, vld1q_f32(row + i +  8), vld1q_f32(kd + i +  8));
                        s3 = vfmaq_f32(s3, vld1q_f32(row + i + 12), vld1q_f32(kd + i + 12));
                    }
                    float raw_dk = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
                    for (; i < Sk; ++i) raw_dk += row[i] * kd[i];

                    const float delta = (vd[j] - raw_dk * decay) * bta;
                    const float32x4_t vdelta = vdupq_n_f32(delta);

                    // Pass 2 (L1-resident fused update + dot(row_new, q)): single write per state element!
                    float32x4_t q0 = vdupq_n_f32(0.0f), q1 = vdupq_n_f32(0.0f);
                    float32x4_t q2 = vdupq_n_f32(0.0f), q3 = vdupq_n_f32(0.0f);
                    i = 0;
                    for (; i + 15 < Sk; i += 16) {
                        float32x4_t r0 = vfmaq_f32(vmulq_f32(vld1q_f32(row + i +  0), vdecay), vdelta, vld1q_f32(kd + i +  0));
                        float32x4_t r1 = vfmaq_f32(vmulq_f32(vld1q_f32(row + i +  4), vdecay), vdelta, vld1q_f32(kd + i +  4));
                        float32x4_t r2 = vfmaq_f32(vmulq_f32(vld1q_f32(row + i +  8), vdecay), vdelta, vld1q_f32(kd + i +  8));
                        float32x4_t r3 = vfmaq_f32(vmulq_f32(vld1q_f32(row + i + 12), vdecay), vdelta, vld1q_f32(kd + i + 12));
                        vst1q_f32(row + i +  0, r0);
                        vst1q_f32(row + i +  4, r1);
                        vst1q_f32(row + i +  8, r2);
                        vst1q_f32(row + i + 12, r3);
                        q0 = vfmaq_f32(q0, r0, vld1q_f32(qd + i +  0));
                        q1 = vfmaq_f32(q1, r1, vld1q_f32(qd + i +  4));
                        q2 = vfmaq_f32(q2, r2, vld1q_f32(qd + i +  8));
                        q3 = vfmaq_f32(q3, r3, vld1q_f32(qd + i + 12));
                    }
                    float dq = vaddvq_f32(vaddq_f32(vaddq_f32(q0, q1), vaddq_f32(q2, q3)));
                    for (; i < Sk; ++i) {
                        const float nv = row[i] * decay + delta * kd[i];
                        row[i] = nv;
                        dq += nv * qd[i];
                    }
                    od[j] = dq * c.out_scale;
                }
            }
        };
        if (num_threads_ <= 1 || Hv < 2) {
            fn(&ctx, 0, Hv);
        } else {
            const uint32_t tile = std::max(1u, Hv / (num_threads_ * 2u));
            pool_.parallel_for(Hv, tile, fn, &ctx);
        }
#else
        ComputeBackend::gated_delta_net_step(q, k, v, alpha, beta, dt_bias, a_neg, S, out, Hk, Hv, Sk, Sv, out_scale);
#endif
    }

    // AMX cblas_sgemm accelerated ViT bidirectional self-attention (only 1 head [n_tok x n_tok] scratch!)
    void vit_bidirectional_attn(
        const float* q,
        const float* k,
        const float* v,
        float* out,
        uint32_t n_tok,
        uint32_t n_heads,
        uint32_t head_dim,
        float scale,
        StaticArena& scratch
    ) override {
#if defined(__APPLE__)
        if (!DecodeAllocationTracker::is_in_decode_scope() && n_tok >= 8) {
            StaticArena::Scope scope(scratch);
            float* scores = scratch.alloc_array<float>(static_cast<size_t>(n_tok) * n_tok);
            if (scores) {
                const uint32_t hidden = n_heads * head_dim;
                for (uint32_t h = 0; h < n_heads; ++h) {
                    const uint32_t h_off = h * head_dim;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
                    cblas_sgemm(
                        CblasRowMajor, CblasNoTrans, CblasTrans,
                        static_cast<int>(n_tok), static_cast<int>(n_tok), static_cast<int>(head_dim),
                        scale,
                        q + h_off, static_cast<int>(hidden),
                        k + h_off, static_cast<int>(hidden),
                        0.0f, scores, static_cast<int>(n_tok)
                    );
#pragma clang diagnostic pop
                    // Vectorized softmax: subtract row max, ONE batched vvexpf across entire [n_tok x n_tok], then NEON normalize!
                    for (uint32_t i = 0; i < n_tok; ++i) {
                        float* row = scores + static_cast<size_t>(i) * n_tok;
                        float max_s = -1e30f;
#if defined(__aarch64__) || defined(_M_ARM64)
                        float32x4_t mv = vdupq_n_f32(-1e30f);
                        uint32_t j = 0;
                        for (; j + 3 < n_tok; j += 4) mv = vmaxq_f32(mv, vld1q_f32(row + j));
                        max_s = vmaxvq_f32(mv);
                        for (; j < n_tok; ++j) if (row[j] > max_s) max_s = row[j];
                        const float32x4_t vmax = vdupq_n_f32(max_s);
                        j = 0;
                        for (; j + 3 < n_tok; j += 4) vst1q_f32(row + j, vsubq_f32(vld1q_f32(row + j), vmax));
                        for (; j < n_tok; ++j) row[j] -= max_s;
#else
                        for (uint32_t j = 0; j < n_tok; ++j) if (row[j] > max_s) max_s = row[j];
                        for (uint32_t j = 0; j < n_tok; ++j) row[j] -= max_s;
#endif
                    }
                    const int total_s = static_cast<int>(n_tok * n_tok);
                    vvexpf(scores, scores, &total_s);
                    for (uint32_t i = 0; i < n_tok; ++i) {
                        float* row = scores + static_cast<size_t>(i) * n_tok;
                        float sum = 0.0f;
#if defined(__aarch64__) || defined(_M_ARM64)
                        float32x4_t sv = vdupq_n_f32(0.0f);
                        uint32_t j = 0;
                        for (; j + 3 < n_tok; j += 4) sv = vaddq_f32(sv, vld1q_f32(row + j));
                        sum = vaddvq_f32(sv);
                        for (; j < n_tok; ++j) sum += row[j];
                        const float inv = 1.0f / sum;
                        const float32x4_t vinv = vdupq_n_f32(inv);
                        j = 0;
                        for (; j + 3 < n_tok; j += 4) vst1q_f32(row + j, vmulq_f32(vld1q_f32(row + j), vinv));
                        for (; j < n_tok; ++j) row[j] *= inv;
#else
                        for (uint32_t j = 0; j < n_tok; ++j) sum += row[j];
                        const float inv = 1.0f / sum;
                        for (uint32_t j = 0; j < n_tok; ++j) row[j] *= inv;
#endif
                    }
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
                    cblas_sgemm(
                        CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        static_cast<int>(n_tok), static_cast<int>(head_dim), static_cast<int>(n_tok),
                        1.0f,
                        scores, static_cast<int>(n_tok),
                        v + h_off, static_cast<int>(hidden),
                        0.0f, out + h_off, static_cast<int>(hidden)
                    );
#pragma clang diagnostic pop
                }
                return;
            }
        }
#endif
        ComputeBackend::vit_bidirectional_attn(q, k, v, out, n_tok, n_heads, head_dim, scale, scratch);
    }

    void gqa_attention_q8kv(
        uint32_t layer_idx,
        const float* q,
        const float* k_new,
        const float* v_new,
        float* attn_out,
        uint32_t batch_m,
        uint32_t start_pos,
        uint32_t n_heads,
        uint32_t n_kv_heads,
        uint32_t head_dim,
        float scale,
        QuantizedKVCache& kv_cache,
        StaticArena& scratch
    ) override {
#if defined(__aarch64__) || defined(_M_ARM64)
        kv_cache.write_kv_batch(layer_idx, start_pos, batch_m, k_new, v_new);
        StaticArena::Scope scope(scratch);
        const uint32_t max_seq = start_pos + batch_m;
        const uint32_t nb = head_dim / QK8_0;
        float* scores = scratch.alloc_array<float>(max_seq);
        BlockQ8_0* q_q8 = scratch.alloc_array<BlockQ8_0>(nb);
        float* q_d = scratch.alloc_array<float>(nb);
        const uint32_t group_ratio = n_heads / n_kv_heads;

        if (scores && q_q8 && q_d) {
            for (uint32_t m = 0; m < batch_m; ++m) {
                const uint32_t causal_len = start_pos + m + 1;
                for (uint32_t h = 0; h < n_heads; ++h) {
                    const uint32_t kvh = h / group_ratio;
                    const float* qh = q + (static_cast<size_t>(m) * n_heads + h) * head_dim;
                    quantize_row_q8_0_neon(qh, q_q8, q_d, head_dim);

                    float max_s = -1e30f;
                    for (uint32_t t = 0; t < causal_len; ++t) {
                        const float dot = use_dotprod_
                            ? dot_q8_0_q8_0_1r_dp(kv_cache.k_blocks(layer_idx, t, kvh), q_q8, q_d, nb)
                            : dot_q8_0_q8_0_neon(kv_cache.k_blocks(layer_idx, t, kvh), q_q8, q_d, nb);
                        scores[t] = dot * scale;
                        if (scores[t] > max_s) max_s = scores[t];
                    }

                    float sum = 0.0f;
                    for (uint32_t t = 0; t < causal_len; ++t) {
                        scores[t] = std::exp(scores[t] - max_s);
                        sum += scores[t];
                    }
                    const float inv_sum = 1.0f / sum;

                    float* out_h = attn_out + (static_cast<size_t>(m) * n_heads + h) * head_dim;
                    std::memset(out_h, 0, head_dim * sizeof(float));
                    for (uint32_t t = 0; t < causal_len; ++t) {
                        const float w = scores[t] * inv_sum;
                        const float32x4_t vw = vdupq_n_f32(w);
                        const BlockQ8_0* vb = kv_cache.v_blocks(layer_idx, t, kvh);
                        for (uint32_t b = 0; b < nb; ++b) {
                            const float32x4_t vd = vmulq_f32(vw, vdupq_n_f32(fp16_to_fp32(vb[b].d)));
                            float* dst_b = out_h + b * QK8_0;
                            for (int j = 0; j < 32; j += 8) {
                                int8x8_t q8 = vld1_s8(vb[b].qs + j);
                                int16x8_t q16 = vmovl_s8(q8);
                                float32x4_t f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16)));
                                float32x4_t f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16)));
                                vst1q_f32(dst_b + j,     vfmaq_f32(vld1q_f32(dst_b + j),     f0, vd));
                                vst1q_f32(dst_b + j + 4, vfmaq_f32(vld1q_f32(dst_b + j + 4), f1, vd));
                            }
                        }
                    }
                }
            }
            return;
        }
#endif
        ref_->gqa_attention_q8kv(layer_idx, q, k_new, v_new, attn_out, batch_m, start_pos, n_heads, n_kv_heads, head_dim, scale, kv_cache, scratch);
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
        ref_->preprocess_image_fused(src, target_w, target_h, patch_size, mean_rgb, inv_std_rgb, out_chw_rgb, out_patch_hashes);
    }

private:
    uint32_t num_threads_ = 2;
    bool use_dotprod_ = false;
    PersistentSpinPool pool_;
    std::unique_ptr<ComputeBackend> ref_;
};

std::unique_ptr<ComputeBackend> create_kleidiai_cpu_backend(uint32_t num_threads) {
    return std::make_unique<KleidiAICpuBackend>(num_threads);
}

} // namespace pocketrt
