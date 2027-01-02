#include "../../core/internal/backend_iface.hpp"
#include "../../core/runtime/memory_budget.hpp"
#include "../../core/runtime/lastkv_ops.hpp"
#include "arm_neon_cpu_dotprod.hpp"
#include "arm_neon_cpu_bf16.hpp"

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
#  include <dispatch/dispatch.h>
#  include <pthread/qos.h>
#  include <sys/sysctl.h>
#endif

namespace pocketrt {

namespace {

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

class ArmNeonCpuBackend final : public ComputeBackend {
public:
    explicit ArmNeonCpuBackend(uint32_t num_threads)
        : num_threads_(num_threads == 0
              ? std::clamp(query_performance_cpu_cores(), 1u, 8u)
              : std::clamp(num_threads, 1u, 16u)),
          use_dotprod_(has_runtime_arm_dotprod()),
          use_bf16_fp16_(has_runtime_arm_bf16_fp16()),
          pool_(num_threads_),
          ref_(create_cpu_ref_backend()) {}

    prt_backend_type_t type() const noexcept override { return PRT_BACKEND_ARM_NEON; }
    const char* name() const noexcept override { return "Arm64-NEON-DotProd-BFMMLA"; }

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
        if (is_q8_dot_supported(w_type, in_dim)) {
            StaticArena::Scope scope(scratch);
            const uint32_t nb = in_dim / QK8_0;
            const bool need_ds = (w_type == TensorType::Q4_K || w_type == TensorType::Q5_K || w_type == TensorType::Q4_1 || w_type == TensorType::Q5_1);
            BlockQ8_0* x_q8 = scratch.alloc_array<BlockQ8_0>(nb);
            float* x_d = scratch.alloc_array<float>(nb);
            float* x_ds = need_ds ? scratch.alloc_array<float>(nb) : nullptr;
            if (x_q8 && x_d && (!need_ds || x_ds)) {
                quantize_row_q8_0_neon(x, x_q8, x_d, in_dim, x_ds);
                const size_t row_bytes = tensor_row_bytes(w_type, in_dim);
                const auto* base = static_cast<const uint8_t*>(w_data);

                struct MatvecCtx {
                    TensorType w_type;
                    const uint8_t* base;
                    size_t row_bytes;
                    const BlockQ8_0* x_q8;
                    const float* x_d;
                    const float* x_ds;
                    float* y;
                    uint32_t nb;
                    bool use_dp;
                } ctx {w_type, base, row_bytes, x_q8, x_d, x_ds, y, nb, use_dotprod_};

                auto task_fn = +[](void* raw, uint32_t r0, uint32_t r1) {
                    const auto& c = *static_cast<const MatvecCtx*>(raw);
                    uint32_t r = r0;
                    if (c.w_type == TensorType::Q4_0) {
                        for (; r + 3 < r1; r += 4) {
                            const auto* w0 = reinterpret_cast<const BlockQ4_0*>(c.base + static_cast<size_t>(r + 0) * c.row_bytes);
                            const auto* w1 = reinterpret_cast<const BlockQ4_0*>(c.base + static_cast<size_t>(r + 1) * c.row_bytes);
                            const auto* w2 = reinterpret_cast<const BlockQ4_0*>(c.base + static_cast<size_t>(r + 2) * c.row_bytes);
                            const auto* w3 = reinterpret_cast<const BlockQ4_0*>(c.base + static_cast<size_t>(r + 3) * c.row_bytes);
                            if (c.use_dp) dot_q4_0_q8_0_4r_dp(w0, w1, w2, w3, c.x_q8, c.x_d, c.nb, c.y[r], c.y[r + 1], c.y[r + 2], c.y[r + 3]);
                            else          dot_q4_0_q8_0_4r_neon(w0, w1, w2, w3, c.x_q8, c.x_d, c.nb, c.y[r], c.y[r + 1], c.y[r + 2], c.y[r + 3]);
                        }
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
                    } else if (c.w_type == TensorType::Q4_K) {
                        const uint32_t nb256 = c.nb / 8;
                        if (c.use_dp) {
                            for (; r + 3 < r1; r += 4) {
                                const auto* w0 = reinterpret_cast<const BlockQ4_K*>(c.base + static_cast<size_t>(r + 0) * c.row_bytes);
                                const auto* w1 = reinterpret_cast<const BlockQ4_K*>(c.base + static_cast<size_t>(r + 1) * c.row_bytes);
                                const auto* w2 = reinterpret_cast<const BlockQ4_K*>(c.base + static_cast<size_t>(r + 2) * c.row_bytes);
                                const auto* w3 = reinterpret_cast<const BlockQ4_K*>(c.base + static_cast<size_t>(r + 3) * c.row_bytes);
                                dot_q4_k_q8_0_4r_dp(w0, w1, w2, w3, c.x_q8, c.x_d, c.x_ds, nb256, c.y[r], c.y[r + 1], c.y[r + 2], c.y[r + 3]);
                            }
                        }
                        for (; r + 1 < r1; r += 2) {
                            const auto* row0 = reinterpret_cast<const BlockQ4_K*>(c.base + static_cast<size_t>(r) * c.row_bytes);
                            const auto* row1 = reinterpret_cast<const BlockQ4_K*>(c.base + static_cast<size_t>(r + 1) * c.row_bytes);
                            if (c.use_dp) dot_q4_k_q8_0_2r_dp(row0, row1, c.x_q8, c.x_d, c.x_ds, nb256, c.y[r], c.y[r + 1]);
                            else          dot_q4_k_q8_0_2r_neon(row0, row1, c.x_q8, c.x_d, c.x_ds, nb256, c.y[r], c.y[r + 1]);
                        }
                        if (r < r1) {
                            const auto* row = reinterpret_cast<const BlockQ4_K*>(c.base + static_cast<size_t>(r) * c.row_bytes);
                            c.y[r] = c.use_dp
                                ? dot_q4_k_q8_0_1r_dp(row, c.x_q8, c.x_d, c.x_ds, nb256)
                                : dot_q4_k_q8_0_neon(row, c.x_q8, c.x_d, c.x_ds, nb256);
                        }
                    } else if (c.w_type == TensorType::Q6_K) {
                        const uint32_t nb256 = c.nb / 8;
                        if (c.use_dp) {
                            for (; r + 3 < r1; r += 4) {
                                const auto* w0 = reinterpret_cast<const BlockQ6_K*>(c.base + static_cast<size_t>(r + 0) * c.row_bytes);
                                const auto* w1 = reinterpret_cast<const BlockQ6_K*>(c.base + static_cast<size_t>(r + 1) * c.row_bytes);
                                const auto* w2 = reinterpret_cast<const BlockQ6_K*>(c.base + static_cast<size_t>(r + 2) * c.row_bytes);
                                const auto* w3 = reinterpret_cast<const BlockQ6_K*>(c.base + static_cast<size_t>(r + 3) * c.row_bytes);
                                dot_q6_k_q8_0_4r_dp(w0, w1, w2, w3, c.x_q8, c.x_d, nb256, c.y[r], c.y[r + 1], c.y[r + 2], c.y[r + 3]);
                            }
                        }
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
                    } else if (c.w_type == TensorType::Q4_1) {
                        for (; r < r1; ++r) {
                            const auto* row = reinterpret_cast<const BlockQ4_1*>(c.base + static_cast<size_t>(r) * c.row_bytes);
                            c.y[r] = dot_q4_1_q8_0_neon(row, c.x_q8, c.x_d, c.x_ds, c.nb);
                        }
                    } else if (c.w_type == TensorType::Q5_0) {
                        for (; r < r1; ++r) {
                            const auto* row = reinterpret_cast<const BlockQ5_0*>(c.base + static_cast<size_t>(r) * c.row_bytes);
                            c.y[r] = dot_q5_0_q8_0_neon(row, c.x_q8, c.x_d, c.nb);
                        }
                    } else if (c.w_type == TensorType::Q5_1) {
                        for (; r < r1; ++r) {
                            const auto* row = reinterpret_cast<const BlockQ5_1*>(c.base + static_cast<size_t>(r) * c.row_bytes);
                            c.y[r] = dot_q5_1_q8_0_neon(row, c.x_q8, c.x_d, c.x_ds, c.nb);
                        }
                    } else if (c.w_type == TensorType::Q2_K) {
                        const uint32_t nb256 = c.nb / 8;
                        if (c.use_dp) {
                            for (; r + 1 < r1; r += 2) {
                                const auto* w0 = reinterpret_cast<const BlockQ2_K*>(c.base + static_cast<size_t>(r) * c.row_bytes);
                                const auto* w1 = reinterpret_cast<const BlockQ2_K*>(c.base + static_cast<size_t>(r + 1) * c.row_bytes);
                                dot_q2_k_q8_0_2r_dp(w0, w1, c.x_q8, c.x_d, nb256, c.y[r], c.y[r + 1]);
                            }
                        }
                        for (; r < r1; ++r) {
                            const auto* row = reinterpret_cast<const BlockQ2_K*>(c.base + static_cast<size_t>(r) * c.row_bytes);
                            c.y[r] = c.use_dp ? dot_q2_k_q8_0_1r_dp(row, c.x_q8, c.x_d, nb256)
                                              : dot_q2_k_q8_0_neon(row, c.x_q8, c.x_d, nb256);
                        }
                    } else if (c.w_type == TensorType::Q3_K) {
                        const uint32_t nb256 = c.nb / 8;
                        if (c.use_dp) {
                            for (; r + 1 < r1; r += 2) {
                                const auto* w0 = reinterpret_cast<const BlockQ3_K*>(c.base + static_cast<size_t>(r) * c.row_bytes);
                                const auto* w1 = reinterpret_cast<const BlockQ3_K*>(c.base + static_cast<size_t>(r + 1) * c.row_bytes);
                                dot_q3_k_q8_0_2r_dp(w0, w1, c.x_q8, c.x_d, nb256, c.y[r], c.y[r + 1]);
                            }
                        }
                        for (; r < r1; ++r) {
                            const auto* row = reinterpret_cast<const BlockQ3_K*>(c.base + static_cast<size_t>(r) * c.row_bytes);
                            c.y[r] = c.use_dp ? dot_q3_k_q8_0_1r_dp(row, c.x_q8, c.x_d, nb256)
                                              : dot_q3_k_q8_0_neon(row, c.x_q8, c.x_d, nb256);
                        }
                    } else if (c.w_type == TensorType::Q5_K) {
                        const uint32_t nb256 = c.nb / 8;
                        for (; r < r1; ++r) {
                            const auto* row = reinterpret_cast<const BlockQ5_K*>(c.base + static_cast<size_t>(r) * c.row_bytes);
                            c.y[r] = dot_q5_k_q8_0_neon(row, c.x_q8, c.x_d, c.x_ds, nb256);
                        }
                    } else if (c.w_type == TensorType::IQ4_NL || c.w_type == TensorType::IQ4_XS) {
                        for (; r + 1 < r1; r += 2) {
                            dot_any_q8_row_2r(c.w_type, c.base + static_cast<size_t>(r) * c.row_bytes,
                                              c.base + static_cast<size_t>(r + 1) * c.row_bytes,
                                              c.x_q8, c.x_d, c.x_ds, c.nb, c.use_dp, c.y[r], c.y[r + 1]);
                        }
                        if (r < r1) {
                            c.y[r] = dot_any_q8_row_1r(c.w_type, c.base + static_cast<size_t>(r) * c.row_bytes,
                                                       c.x_q8, c.x_d, c.x_ds, c.nb, c.use_dp);
                        }
                    } else {
                        for (; r + 3 < r1; r += 4) {
                            const auto* w0 = reinterpret_cast<const BlockQ8_0*>(c.base + static_cast<size_t>(r + 0) * c.row_bytes);
                            const auto* w1 = reinterpret_cast<const BlockQ8_0*>(c.base + static_cast<size_t>(r + 1) * c.row_bytes);
                            const auto* w2 = reinterpret_cast<const BlockQ8_0*>(c.base + static_cast<size_t>(r + 2) * c.row_bytes);
                            const auto* w3 = reinterpret_cast<const BlockQ8_0*>(c.base + static_cast<size_t>(r + 3) * c.row_bytes);
                            if (c.use_dp) dot_q8_0_q8_0_4r_dp(w0, w1, w2, w3, c.x_q8, c.x_d, c.nb, c.y[r], c.y[r + 1], c.y[r + 2], c.y[r + 3]);
                            else          dot_q8_0_q8_0_4r_neon(w0, w1, w2, w3, c.x_q8, c.x_d, c.nb, c.y[r], c.y[r + 1], c.y[r + 2], c.y[r + 3]);
                        }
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
                    const uint32_t tile = std::max(64u, (out_dim / (num_threads_ * 16u)) & ~3u);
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
                bool use_fp16hw;
            } ctx {w_type, static_cast<const uint8_t*>(w_data), row_bytes, x, y, in_dim, use_bf16_fp16_};
            auto task_fn = +[](void* raw, uint32_t r0, uint32_t r1) {
                const auto& c = *static_cast<const FloatMatvecCtx*>(raw);
                if (c.w_type == TensorType::BF16) {
                    for (uint32_t r = r0; r < r1; ++r) {
                        c.y[r] = dot_bf16_f32_neon(reinterpret_cast<const uint16_t*>(c.base + static_cast<size_t>(r) * c.row_bytes), c.x, c.in_dim);
                    }
                } else if (c.w_type == TensorType::F16) {
                    if (c.use_fp16hw) {
                        for (uint32_t r = r0; r < r1; ++r) {
                            c.y[r] = dot_f16_f32_fp16hw(reinterpret_cast<const uint16_t*>(c.base + static_cast<size_t>(r) * c.row_bytes), c.x, c.in_dim);
                        }
                    } else {
                        for (uint32_t r = r0; r < r1; ++r) {
                            c.y[r] = dot_f16_f32_neon(reinterpret_cast<const uint16_t*>(c.base + static_cast<size_t>(r) * c.row_bytes), c.x, c.in_dim);
                        }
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
#endif
        ref_->matvec(w_type, w_data, x, y, out_dim, in_dim, scratch);
    }

    void matvec_pair(
        TensorType w_type,
        const void* w_a,
        const void* w_b,
        const float* x,
        float* y_a,
        float* y_b,
        uint32_t out_a,
        uint32_t out_b,
        uint32_t in_dim,
        StaticArena& scratch
    ) override {
#if defined(__aarch64__) || defined(_M_ARM64)
        if (is_q8_dot_supported(w_type, in_dim)) {
            StaticArena::Scope scope(scratch);
            const uint32_t nb = in_dim / QK8_0;
            const bool need_ds = (w_type == TensorType::Q4_K || w_type == TensorType::Q5_K || w_type == TensorType::Q4_1 || w_type == TensorType::Q5_1);
            BlockQ8_0* x_q8 = scratch.alloc_array<BlockQ8_0>(nb);
            float* x_d = scratch.alloc_array<float>(nb);
            float* x_ds = need_ds ? scratch.alloc_array<float>(nb) : nullptr;
            if (x_q8 && x_d && (!need_ds || x_ds)) {
                quantize_row_q8_0_neon(x, x_q8, x_d, in_dim, x_ds);
                const size_t row_bytes = tensor_row_bytes(w_type, in_dim);
                struct PairCtx {
                    TensorType w_type;
                    const uint8_t* base_a;
                    const uint8_t* base_b;
                    size_t row_bytes;
                    const BlockQ8_0* x_q8;
                    const float* x_d;
                    const float* x_ds;
                    float* y_a;
                    float* y_b;
                    uint32_t out_a;
                    uint32_t nb;
                    bool use_dp;
                } ctx {
                    w_type,
                    static_cast<const uint8_t*>(w_a),
                    static_cast<const uint8_t*>(w_b),
                    row_bytes, x_q8, x_d, x_ds, y_a, y_b, out_a, nb, use_dotprod_
                };

                auto task_fn = +[](void* raw, uint32_t g0, uint32_t g1) {
                    const auto& c = *static_cast<const PairCtx*>(raw);
                    auto do_mat = [&](const uint8_t* base, float* y, uint32_t r0, uint32_t r1) {
                        uint32_t r = r0;
                        if (c.w_type == TensorType::Q4_0) {
                            for (; r + 3 < r1; r += 4) {
                                const auto* w0 = reinterpret_cast<const BlockQ4_0*>(base + static_cast<size_t>(r + 0) * c.row_bytes);
                                const auto* w1 = reinterpret_cast<const BlockQ4_0*>(base + static_cast<size_t>(r + 1) * c.row_bytes);
                                const auto* w2 = reinterpret_cast<const BlockQ4_0*>(base + static_cast<size_t>(r + 2) * c.row_bytes);
                                const auto* w3 = reinterpret_cast<const BlockQ4_0*>(base + static_cast<size_t>(r + 3) * c.row_bytes);
                                if (c.use_dp) dot_q4_0_q8_0_4r_dp(w0, w1, w2, w3, c.x_q8, c.x_d, c.nb, y[r], y[r + 1], y[r + 2], y[r + 3]);
                                else          dot_q4_0_q8_0_4r_neon(w0, w1, w2, w3, c.x_q8, c.x_d, c.nb, y[r], y[r + 1], y[r + 2], y[r + 3]);
                            }
                            for (; r + 1 < r1; r += 2) {
                                const auto* w0 = reinterpret_cast<const BlockQ4_0*>(base + static_cast<size_t>(r + 0) * c.row_bytes);
                                const auto* w1 = reinterpret_cast<const BlockQ4_0*>(base + static_cast<size_t>(r + 1) * c.row_bytes);
                                if (c.use_dp) dot_q4_0_q8_0_2r_dp(w0, w1, c.x_q8, c.x_d, c.nb, y[r], y[r + 1]);
                                else          dot_q4_0_q8_0_2r_neon(w0, w1, c.x_q8, c.x_d, c.nb, y[r], y[r + 1]);
                            }
                            if (r < r1) {
                                const auto* row = reinterpret_cast<const BlockQ4_0*>(base + static_cast<size_t>(r) * c.row_bytes);
                                y[r] = c.use_dp ? dot_q4_0_q8_0_1r_dp(row, c.x_q8, c.x_d, c.nb) : dot_q4_0_q8_0_neon(row, c.x_q8, c.x_d, c.nb);
                            }
                        } else if (c.w_type == TensorType::Q4_K) {
                            const uint32_t nb256 = c.nb / 8;
                            if (c.use_dp) {
                                for (; r + 3 < r1; r += 4) {
                                    const auto* w0 = reinterpret_cast<const BlockQ4_K*>(base + static_cast<size_t>(r + 0) * c.row_bytes);
                                    const auto* w1 = reinterpret_cast<const BlockQ4_K*>(base + static_cast<size_t>(r + 1) * c.row_bytes);
                                    const auto* w2 = reinterpret_cast<const BlockQ4_K*>(base + static_cast<size_t>(r + 2) * c.row_bytes);
                                    const auto* w3 = reinterpret_cast<const BlockQ4_K*>(base + static_cast<size_t>(r + 3) * c.row_bytes);
                                    dot_q4_k_q8_0_4r_dp(w0, w1, w2, w3, c.x_q8, c.x_d, c.x_ds, nb256, y[r], y[r + 1], y[r + 2], y[r + 3]);
                                }
                            }
                            for (; r + 1 < r1; r += 2) {
                                const auto* w0 = reinterpret_cast<const BlockQ4_K*>(base + static_cast<size_t>(r + 0) * c.row_bytes);
                                const auto* w1 = reinterpret_cast<const BlockQ4_K*>(base + static_cast<size_t>(r + 1) * c.row_bytes);
                                if (c.use_dp) dot_q4_k_q8_0_2r_dp(w0, w1, c.x_q8, c.x_d, c.x_ds, nb256, y[r], y[r + 1]);
                                else          dot_q4_k_q8_0_2r_neon(w0, w1, c.x_q8, c.x_d, c.x_ds, nb256, y[r], y[r + 1]);
                            }
                            if (r < r1) {
                                const auto* row = reinterpret_cast<const BlockQ4_K*>(base + static_cast<size_t>(r) * c.row_bytes);
                                y[r] = c.use_dp ? dot_q4_k_q8_0_1r_dp(row, c.x_q8, c.x_d, c.x_ds, nb256) : dot_q4_k_q8_0_neon(row, c.x_q8, c.x_d, c.x_ds, nb256);
                            }
                        } else if (c.w_type == TensorType::Q6_K) {
                            const uint32_t nb256 = c.nb / 8;
                            if (c.use_dp) {
                                for (; r + 3 < r1; r += 4) {
                                    const auto* w0 = reinterpret_cast<const BlockQ6_K*>(base + static_cast<size_t>(r + 0) * c.row_bytes);
                                    const auto* w1 = reinterpret_cast<const BlockQ6_K*>(base + static_cast<size_t>(r + 1) * c.row_bytes);
                                    const auto* w2 = reinterpret_cast<const BlockQ6_K*>(base + static_cast<size_t>(r + 2) * c.row_bytes);
                                    const auto* w3 = reinterpret_cast<const BlockQ6_K*>(base + static_cast<size_t>(r + 3) * c.row_bytes);
                                    dot_q6_k_q8_0_4r_dp(w0, w1, w2, w3, c.x_q8, c.x_d, nb256, y[r], y[r + 1], y[r + 2], y[r + 3]);
                                }
                            }
                            for (; r + 1 < r1; r += 2) {
                                const auto* w0 = reinterpret_cast<const BlockQ6_K*>(base + static_cast<size_t>(r + 0) * c.row_bytes);
                                const auto* w1 = reinterpret_cast<const BlockQ6_K*>(base + static_cast<size_t>(r + 1) * c.row_bytes);
                                if (c.use_dp) dot_q6_k_q8_0_2r_dp(w0, w1, c.x_q8, c.x_d, nb256, y[r], y[r + 1]);
                                else          dot_q6_k_q8_0_2r_neon(w0, w1, c.x_q8, c.x_d, nb256, y[r], y[r + 1]);
                            }
                            if (r < r1) {
                                const auto* row = reinterpret_cast<const BlockQ6_K*>(base + static_cast<size_t>(r) * c.row_bytes);
                                y[r] = c.use_dp ? dot_q6_k_q8_0_1r_dp(row, c.x_q8, c.x_d, nb256) : dot_q6_k_q8_0_neon(row, c.x_q8, c.x_d, nb256);
                            }
                        } else if (c.w_type == TensorType::Q4_1) {
                            for (; r < r1; ++r) {
                                const auto* row = reinterpret_cast<const BlockQ4_1*>(base + static_cast<size_t>(r) * c.row_bytes);
                                y[r] = dot_q4_1_q8_0_neon(row, c.x_q8, c.x_d, c.x_ds, c.nb);
                            }
                        } else if (c.w_type == TensorType::Q5_0) {
                            for (; r < r1; ++r) {
                                const auto* row = reinterpret_cast<const BlockQ5_0*>(base + static_cast<size_t>(r) * c.row_bytes);
                                y[r] = dot_q5_0_q8_0_neon(row, c.x_q8, c.x_d, c.nb);
                            }
                        } else if (c.w_type == TensorType::Q5_1) {
                            for (; r < r1; ++r) {
                                const auto* row = reinterpret_cast<const BlockQ5_1*>(base + static_cast<size_t>(r) * c.row_bytes);
                                y[r] = dot_q5_1_q8_0_neon(row, c.x_q8, c.x_d, c.x_ds, c.nb);
                            }
                        } else if (c.w_type == TensorType::Q2_K) {
                            const uint32_t nb256 = c.nb / 8;
                            if (c.use_dp) {
                                for (; r + 1 < r1; r += 2) {
                                    const auto* w0 = reinterpret_cast<const BlockQ2_K*>(base + static_cast<size_t>(r) * c.row_bytes);
                                    const auto* w1 = reinterpret_cast<const BlockQ2_K*>(base + static_cast<size_t>(r + 1) * c.row_bytes);
                                    dot_q2_k_q8_0_2r_dp(w0, w1, c.x_q8, c.x_d, nb256, y[r], y[r + 1]);
                                }
                            }
                            for (; r < r1; ++r) {
                                const auto* row = reinterpret_cast<const BlockQ2_K*>(base + static_cast<size_t>(r) * c.row_bytes);
                                y[r] = c.use_dp ? dot_q2_k_q8_0_1r_dp(row, c.x_q8, c.x_d, nb256)
                                                : dot_q2_k_q8_0_neon(row, c.x_q8, c.x_d, nb256);
                            }
                        } else if (c.w_type == TensorType::Q3_K) {
                            const uint32_t nb256 = c.nb / 8;
                            if (c.use_dp) {
                                for (; r + 1 < r1; r += 2) {
                                    const auto* w0 = reinterpret_cast<const BlockQ3_K*>(base + static_cast<size_t>(r) * c.row_bytes);
                                    const auto* w1 = reinterpret_cast<const BlockQ3_K*>(base + static_cast<size_t>(r + 1) * c.row_bytes);
                                    dot_q3_k_q8_0_2r_dp(w0, w1, c.x_q8, c.x_d, nb256, y[r], y[r + 1]);
                                }
                            }
                            for (; r < r1; ++r) {
                                const auto* row = reinterpret_cast<const BlockQ3_K*>(base + static_cast<size_t>(r) * c.row_bytes);
                                y[r] = c.use_dp ? dot_q3_k_q8_0_1r_dp(row, c.x_q8, c.x_d, nb256)
                                                : dot_q3_k_q8_0_neon(row, c.x_q8, c.x_d, nb256);
                            }
                        } else if (c.w_type == TensorType::Q5_K) {
                            const uint32_t nb256 = c.nb / 8;
                            for (; r < r1; ++r) {
                                const auto* row = reinterpret_cast<const BlockQ5_K*>(base + static_cast<size_t>(r) * c.row_bytes);
                                y[r] = dot_q5_k_q8_0_neon(row, c.x_q8, c.x_d, c.x_ds, nb256);
                            }
                        } else if (c.w_type == TensorType::IQ4_NL || c.w_type == TensorType::IQ4_XS) {
                            for (; r + 1 < r1; r += 2) {
                                dot_any_q8_row_2r(c.w_type, base + static_cast<size_t>(r) * c.row_bytes,
                                                  base + static_cast<size_t>(r + 1) * c.row_bytes,
                                                  c.x_q8, c.x_d, c.x_ds, c.nb, c.use_dp, y[r], y[r + 1]);
                            }
                            if (r < r1) {
                                y[r] = dot_any_q8_row_1r(c.w_type, base + static_cast<size_t>(r) * c.row_bytes,
                                                         c.x_q8, c.x_d, c.x_ds, c.nb, c.use_dp);
                            }
                        } else {
                            for (; r + 3 < r1; r += 4) {
                                const auto* w0 = reinterpret_cast<const BlockQ8_0*>(base + static_cast<size_t>(r + 0) * c.row_bytes);
                                const auto* w1 = reinterpret_cast<const BlockQ8_0*>(base + static_cast<size_t>(r + 1) * c.row_bytes);
                                const auto* w2 = reinterpret_cast<const BlockQ8_0*>(base + static_cast<size_t>(r + 2) * c.row_bytes);
                                const auto* w3 = reinterpret_cast<const BlockQ8_0*>(base + static_cast<size_t>(r + 3) * c.row_bytes);
                                if (c.use_dp) dot_q8_0_q8_0_4r_dp(w0, w1, w2, w3, c.x_q8, c.x_d, c.nb, y[r], y[r + 1], y[r + 2], y[r + 3]);
                                else          dot_q8_0_q8_0_4r_neon(w0, w1, w2, w3, c.x_q8, c.x_d, c.nb, y[r], y[r + 1], y[r + 2], y[r + 3]);
                            }
                            for (; r + 1 < r1; r += 2) {
                                const auto* w0 = reinterpret_cast<const BlockQ8_0*>(base + static_cast<size_t>(r + 0) * c.row_bytes);
                                const auto* w1 = reinterpret_cast<const BlockQ8_0*>(base + static_cast<size_t>(r + 1) * c.row_bytes);
                                if (c.use_dp) dot_q8_0_q8_0_2r_dp(w0, w1, c.x_q8, c.x_d, c.nb, y[r], y[r + 1]);
                                else          dot_q8_0_q8_0_2r_neon(w0, w1, c.x_q8, c.x_d, c.nb, y[r], y[r + 1]);
                            }
                            if (r < r1) {
                                const auto* row = reinterpret_cast<const BlockQ8_0*>(base + static_cast<size_t>(r) * c.row_bytes);
                                y[r] = c.use_dp ? dot_q8_0_q8_0_1r_dp(row, c.x_q8, c.x_d, c.nb) : dot_q8_0_q8_0_neon(row, c.x_q8, c.x_d, c.nb);
                            }
                        }
                    };
                    if (g0 < c.out_a) do_mat(c.base_a, c.y_a, g0, std::min(g1, c.out_a));
                    if (g1 > c.out_a) do_mat(c.base_b, c.y_b, g0 > c.out_a ? (g0 - c.out_a) : 0u, g1 - c.out_a);
                };

                const uint32_t total = out_a + out_b;
                if (num_threads_ <= 1 || total < 256) {
                    task_fn(&ctx, 0, total);
                } else {
                    const uint32_t tile = std::max(64u, (total / (num_threads_ * 16u)) & ~3u);
                    pool_.parallel_for(total, tile, task_fn, &ctx);
                }
                return;
            }
        }
#endif
        ComputeBackend::matvec_pair(w_type, w_a, w_b, x, y_a, y_b, out_a, out_b, in_dim, scratch);
    }

    void matvec_rows(
        TensorType w_type,
        const void* w_data,
        const float* x,
        float* y_sparse_by_id,
        const uint32_t* row_ids,
        uint32_t num_rows,
        uint32_t in_dim,
        StaticArena& scratch
    ) override {
        if (num_rows == 0) return;
#if defined(__aarch64__) || defined(_M_ARM64)
        if (is_q8_dot_supported(w_type, in_dim)) {
            StaticArena::Scope scope(scratch);
            const uint32_t nb = in_dim / QK8_0;
            const bool need_ds = (w_type == TensorType::Q4_K || w_type == TensorType::Q5_K || w_type == TensorType::Q4_1 || w_type == TensorType::Q5_1);
            BlockQ8_0* x_q8 = scratch.alloc_array<BlockQ8_0>(nb);
            float* x_d = scratch.alloc_array<float>(nb);
            float* x_ds = need_ds ? scratch.alloc_array<float>(nb) : nullptr;
            if (x_q8 && x_d && (!need_ds || x_ds)) {
                quantize_row_q8_0_neon(x, x_q8, x_d, in_dim, x_ds);
                const size_t row_bytes = tensor_row_bytes(w_type, in_dim);
                struct SparseCtx {
                    TensorType w_type;
                    const uint8_t* base;
                    size_t row_bytes;
                    const BlockQ8_0* x_q8;
                    const float* x_d;
                    const float* x_ds;
                    float* y;
                    const uint32_t* row_ids;
                    uint32_t nb;
                    bool use_dp;
                } ctx {w_type, static_cast<const uint8_t*>(w_data), row_bytes, x_q8, x_d, x_ds, y_sparse_by_id, row_ids, nb, use_dotprod_};

                auto task_fn = +[](void* raw, uint32_t k0, uint32_t k1) {
                    const auto& c = *static_cast<const SparseCtx*>(raw);
                    uint32_t k = k0;
                    if (c.w_type == TensorType::Q4_0) {
                        for (; k + 3 < k1; k += 4) {
                            const uint32_t r0 = c.row_ids[k + 0], r1 = c.row_ids[k + 1], r2 = c.row_ids[k + 2], r3 = c.row_ids[k + 3];
                            const auto* w0 = reinterpret_cast<const BlockQ4_0*>(c.base + static_cast<size_t>(r0) * c.row_bytes);
                            const auto* w1 = reinterpret_cast<const BlockQ4_0*>(c.base + static_cast<size_t>(r1) * c.row_bytes);
                            const auto* w2 = reinterpret_cast<const BlockQ4_0*>(c.base + static_cast<size_t>(r2) * c.row_bytes);
                            const auto* w3 = reinterpret_cast<const BlockQ4_0*>(c.base + static_cast<size_t>(r3) * c.row_bytes);
                            if (c.use_dp) dot_q4_0_q8_0_4r_dp(w0, w1, w2, w3, c.x_q8, c.x_d, c.nb, c.y[r0], c.y[r1], c.y[r2], c.y[r3]);
                            else          dot_q4_0_q8_0_4r_neon(w0, w1, w2, w3, c.x_q8, c.x_d, c.nb, c.y[r0], c.y[r1], c.y[r2], c.y[r3]);
                        }
                        for (; k < k1; ++k) {
                            const uint32_t r = c.row_ids[k];
                            const auto* row = reinterpret_cast<const BlockQ4_0*>(c.base + static_cast<size_t>(r) * c.row_bytes);
                            c.y[r] = c.use_dp ? dot_q4_0_q8_0_1r_dp(row, c.x_q8, c.x_d, c.nb) : dot_q4_0_q8_0_neon(row, c.x_q8, c.x_d, c.nb);
                        }
                    } else if (c.w_type == TensorType::Q4_K) {
                        const uint32_t nb256 = c.nb / 8;
                        for (; k + 1 < k1; k += 2) {
                            const uint32_t r0 = c.row_ids[k + 0], r1 = c.row_ids[k + 1];
                            const auto* w0 = reinterpret_cast<const BlockQ4_K*>(c.base + static_cast<size_t>(r0) * c.row_bytes);
                            const auto* w1 = reinterpret_cast<const BlockQ4_K*>(c.base + static_cast<size_t>(r1) * c.row_bytes);
                            if (c.use_dp) dot_q4_k_q8_0_2r_dp(w0, w1, c.x_q8, c.x_d, c.x_ds, nb256, c.y[r0], c.y[r1]);
                            else          dot_q4_k_q8_0_2r_neon(w0, w1, c.x_q8, c.x_d, c.x_ds, nb256, c.y[r0], c.y[r1]);
                        }
                        if (k < k1) {
                            const uint32_t r = c.row_ids[k];
                            const auto* row = reinterpret_cast<const BlockQ4_K*>(c.base + static_cast<size_t>(r) * c.row_bytes);
                            c.y[r] = c.use_dp ? dot_q4_k_q8_0_1r_dp(row, c.x_q8, c.x_d, c.x_ds, nb256) : dot_q4_k_q8_0_neon(row, c.x_q8, c.x_d, c.x_ds, nb256);
                        }
                    } else if (c.w_type == TensorType::Q6_K) {
                        const uint32_t nb256 = c.nb / 8;
                        for (; k + 1 < k1; k += 2) {
                            const uint32_t r0 = c.row_ids[k + 0], r1 = c.row_ids[k + 1];
                            const auto* w0 = reinterpret_cast<const BlockQ6_K*>(c.base + static_cast<size_t>(r0) * c.row_bytes);
                            const auto* w1 = reinterpret_cast<const BlockQ6_K*>(c.base + static_cast<size_t>(r1) * c.row_bytes);
                            if (c.use_dp) dot_q6_k_q8_0_2r_dp(w0, w1, c.x_q8, c.x_d, nb256, c.y[r0], c.y[r1]);
                            else          dot_q6_k_q8_0_2r_neon(w0, w1, c.x_q8, c.x_d, nb256, c.y[r0], c.y[r1]);
                        }
                        if (k < k1) {
                            const uint32_t r = c.row_ids[k];
                            const auto* row = reinterpret_cast<const BlockQ6_K*>(c.base + static_cast<size_t>(r) * c.row_bytes);
                            c.y[r] = c.use_dp ? dot_q6_k_q8_0_1r_dp(row, c.x_q8, c.x_d, nb256) : dot_q6_k_q8_0_neon(row, c.x_q8, c.x_d, nb256);
                        }
                    } else if (c.w_type == TensorType::Q4_1) {
                        for (; k < k1; ++k) {
                            const uint32_t r = c.row_ids[k];
                            const auto* row = reinterpret_cast<const BlockQ4_1*>(c.base + static_cast<size_t>(r) * c.row_bytes);
                            c.y[r] = dot_q4_1_q8_0_neon(row, c.x_q8, c.x_d, c.x_ds, c.nb);
                        }
                    } else if (c.w_type == TensorType::Q5_0) {
                        for (; k < k1; ++k) {
                            const uint32_t r = c.row_ids[k];
                            const auto* row = reinterpret_cast<const BlockQ5_0*>(c.base + static_cast<size_t>(r) * c.row_bytes);
                            c.y[r] = dot_q5_0_q8_0_neon(row, c.x_q8, c.x_d, c.nb);
                        }
                    } else if (c.w_type == TensorType::Q5_1) {
                        for (; k < k1; ++k) {
                            const uint32_t r = c.row_ids[k];
                            const auto* row = reinterpret_cast<const BlockQ5_1*>(c.base + static_cast<size_t>(r) * c.row_bytes);
                            c.y[r] = dot_q5_1_q8_0_neon(row, c.x_q8, c.x_d, c.x_ds, c.nb);
                        }
                    } else if (c.w_type == TensorType::Q2_K) {
                        const uint32_t nb256 = c.nb / 8;
                        for (; k < k1; ++k) {
                            const uint32_t r = c.row_ids[k];
                            const auto* row = reinterpret_cast<const BlockQ2_K*>(c.base + static_cast<size_t>(r) * c.row_bytes);
                            c.y[r] = c.use_dp ? dot_q2_k_q8_0_1r_dp(row, c.x_q8, c.x_d, nb256)
                                              : dot_q2_k_q8_0_neon(row, c.x_q8, c.x_d, nb256);
                        }
                    } else if (c.w_type == TensorType::Q3_K) {
                        const uint32_t nb256 = c.nb / 8;
                        for (; k < k1; ++k) {
                            const uint32_t r = c.row_ids[k];
                            const auto* row = reinterpret_cast<const BlockQ3_K*>(c.base + static_cast<size_t>(r) * c.row_bytes);
                            c.y[r] = c.use_dp ? dot_q3_k_q8_0_1r_dp(row, c.x_q8, c.x_d, nb256)
                                              : dot_q3_k_q8_0_neon(row, c.x_q8, c.x_d, nb256);
                        }
                    } else if (c.w_type == TensorType::Q5_K) {
                        const uint32_t nb256 = c.nb / 8;
                        for (; k < k1; ++k) {
                            const uint32_t r = c.row_ids[k];
                            const auto* row = reinterpret_cast<const BlockQ5_K*>(c.base + static_cast<size_t>(r) * c.row_bytes);
                            c.y[r] = dot_q5_k_q8_0_neon(row, c.x_q8, c.x_d, c.x_ds, nb256);
                        }
                    } else if (c.w_type == TensorType::IQ4_NL || c.w_type == TensorType::IQ4_XS) {
                        for (; k < k1; ++k) {
                            const uint32_t r = c.row_ids[k];
                            c.y[r] = dot_any_q8_row_1r(c.w_type, c.base + static_cast<size_t>(r) * c.row_bytes,
                                                       c.x_q8, c.x_d, c.x_ds, c.nb, c.use_dp);
                        }
                    } else {
                        for (; k + 3 < k1; k += 4) {
                            const uint32_t r0 = c.row_ids[k + 0], r1 = c.row_ids[k + 1], r2 = c.row_ids[k + 2], r3 = c.row_ids[k + 3];
                            const auto* w0 = reinterpret_cast<const BlockQ8_0*>(c.base + static_cast<size_t>(r0) * c.row_bytes);
                            const auto* w1 = reinterpret_cast<const BlockQ8_0*>(c.base + static_cast<size_t>(r1) * c.row_bytes);
                            const auto* w2 = reinterpret_cast<const BlockQ8_0*>(c.base + static_cast<size_t>(r2) * c.row_bytes);
                            const auto* w3 = reinterpret_cast<const BlockQ8_0*>(c.base + static_cast<size_t>(r3) * c.row_bytes);
                            if (c.use_dp) dot_q8_0_q8_0_4r_dp(w0, w1, w2, w3, c.x_q8, c.x_d, c.nb, c.y[r0], c.y[r1], c.y[r2], c.y[r3]);
                            else          dot_q8_0_q8_0_4r_neon(w0, w1, w2, w3, c.x_q8, c.x_d, c.nb, c.y[r0], c.y[r1], c.y[r2], c.y[r3]);
                        }
                        for (; k < k1; ++k) {
                            const uint32_t r = c.row_ids[k];
                            const auto* row = reinterpret_cast<const BlockQ8_0*>(c.base + static_cast<size_t>(r) * c.row_bytes);
                            c.y[r] = c.use_dp ? dot_q8_0_q8_0_1r_dp(row, c.x_q8, c.x_d, c.nb) : dot_q8_0_q8_0_neon(row, c.x_q8, c.x_d, c.nb);
                        }
                    }
                };
                if (num_threads_ <= 1 || num_rows < 256) {
                    task_fn(&ctx, 0, num_rows);
                } else {
                    const uint32_t tile = std::max(64u, (num_rows / (num_threads_ * 8u)) & ~3u);
                    pool_.parallel_for(num_rows, tile, task_fn, &ctx);
                }
                return;
            }
        }
        if (w_type == TensorType::BF16 || w_type == TensorType::F16 || w_type == TensorType::F32) {
            const size_t row_bytes = tensor_row_bytes(w_type, in_dim);
            const auto* base = static_cast<const uint8_t*>(w_data);
            for (uint32_t k = 0; k < num_rows; ++k) {
                const uint32_t r = row_ids[k];
                const uint8_t* ptr = base + static_cast<size_t>(r) * row_bytes;
                if (w_type == TensorType::BF16) y_sparse_by_id[r] = dot_bf16_f32_neon(reinterpret_cast<const uint16_t*>(ptr), x, in_dim);
                else if (w_type == TensorType::F16) y_sparse_by_id[r] = use_bf16_fp16_
                    ? dot_f16_f32_fp16hw(reinterpret_cast<const uint16_t*>(ptr), x, in_dim)
                    : dot_f16_f32_neon(reinterpret_cast<const uint16_t*>(ptr), x, in_dim);
                else y_sparse_by_id[r] = dot_f32_f32_neon(reinterpret_cast<const float*>(ptr), x, in_dim);
            }
            return;
        }
#endif
        ComputeBackend::matvec_rows(w_type, w_data, x, y_sparse_by_id, row_ids, num_rows, in_dim, scratch);
    }

    bool matvec_moe_routed(
        const MoeRoutedDesc& d,
        const float* x,
        float* y_out,
        StaticArena& scratch
    ) override {
#if defined(__aarch64__) || defined(_M_ARM64)
        if (d.top_k == 0 || d.e_ffn == 0 || d.hidden_dim == 0 || !d.down_data) return false;
        const bool merged = (d.gate_up_data != nullptr);
        const TensorType gt = merged ? d.gate_up_type : d.gate_type;
        const TensorType ut = merged ? d.gate_up_type : d.up_type;
        if (!is_q8_dot_supported(gt, d.hidden_dim) ||
            !is_q8_dot_supported(ut, d.hidden_dim) ||
            !is_q8_dot_supported(d.down_type, d.e_ffn)) {
            return false;
        }
        StaticArena::Scope scope(scratch);
        const uint32_t nb_h = d.hidden_dim / QK8_0;
        const uint32_t nb_e = d.e_ffn / QK8_0;
        const bool need_ds_x = (gt == TensorType::Q4_K || gt == TensorType::Q5_K || gt == TensorType::Q4_1 || gt == TensorType::Q5_1 ||
                                ut == TensorType::Q4_K || ut == TensorType::Q5_K || ut == TensorType::Q4_1 || ut == TensorType::Q5_1);
        const bool need_ds_a = (d.down_type == TensorType::Q4_K || d.down_type == TensorType::Q5_K || d.down_type == TensorType::Q4_1 || d.down_type == TensorType::Q5_1);

        BlockQ8_0* x_q8  = scratch.alloc_array<BlockQ8_0>(nb_h);
        float* x_d       = scratch.alloc_array<float>(nb_h);
        float* x_ds      = need_ds_x ? scratch.alloc_array<float>(nb_h) : nullptr;
        float* act_f32   = scratch.alloc_array<float>(static_cast<size_t>(d.top_k) * d.e_ffn);
        BlockQ8_0* a_q8  = scratch.alloc_array<BlockQ8_0>(static_cast<size_t>(d.top_k) * nb_e);
        float* a_d       = scratch.alloc_array<float>(static_cast<size_t>(d.top_k) * nb_e);
        float* a_ds      = need_ds_a ? scratch.alloc_array<float>(static_cast<size_t>(d.top_k) * nb_e) : nullptr;
        if (!x_q8 || !x_d || (need_ds_x && !x_ds) || !act_f32 || !a_q8 || !a_d || (need_ds_a && !a_ds)) {
            return false;
        }

        // Quantize shared input x ONCE across all top_k experts
        quantize_row_q8_0_neon(x, x_q8, x_d, d.hidden_dim, x_ds);

        // Stage 1: Single parallel_for over all (top_k * e_ffn) fused Gate+Up+SwiGLU rows
        struct Stage1Ctx {
            const MoeRoutedDesc* d;
            TensorType gt, ut;
            bool merged;
            size_t g_rb, u_rb;
            const BlockQ8_0* x_q8;
            const float* x_d;
            const float* x_ds;
            float* act_f32;
            uint32_t nb_h;
            bool use_dp;
        } s1 {
            &d, gt, ut, merged,
            tensor_row_bytes(gt, d.hidden_dim),
            tensor_row_bytes(ut, d.hidden_dim),
            x_q8, x_d, x_ds, act_f32, nb_h, use_dotprod_
        };

        auto fn1 = +[](void* raw, uint32_t j0, uint32_t j1) {
            const auto& c = *static_cast<const Stage1Ctx*>(raw);
            const uint32_t e_ffn = c.d->e_ffn;
            uint32_t j = j0;
            while (j < j1) {
                const uint32_t k = j / e_ffn;
                const uint32_t r_start = j - k * e_ffn;
                const uint32_t r_end = std::min(e_ffn, r_start + (j1 - j));
                const uint32_t eid = c.d->expert_ids[k];
                const uint8_t* bg = c.merged
                    ? (static_cast<const uint8_t*>(c.d->gate_up_data) + static_cast<size_t>(eid) * c.d->gate_up_exp_stride)
                    : (static_cast<const uint8_t*>(c.d->gate_data)    + static_cast<size_t>(eid) * c.d->gate_exp_stride);
                const uint8_t* bu = c.merged
                    ? (bg + static_cast<size_t>(e_ffn) * c.u_rb)
                    : (static_cast<const uint8_t*>(c.d->up_data)      + static_cast<size_t>(eid) * c.d->up_exp_stride);
                float* dst = c.act_f32 + static_cast<size_t>(k) * e_ffn;
                uint32_t r = r_start;
                for (; r + 3 < r_end; r += 4) {
                    float g0, g1, g2, g3, u0, u1, u2, u3;
                    dot_any_q8_row_4r(c.gt,
                        bg + static_cast<size_t>(r + 0) * c.g_rb, bg + static_cast<size_t>(r + 1) * c.g_rb,
                        bg + static_cast<size_t>(r + 2) * c.g_rb, bg + static_cast<size_t>(r + 3) * c.g_rb,
                        c.x_q8, c.x_d, c.x_ds, c.nb_h, c.use_dp, g0, g1, g2, g3);
                    dot_any_q8_row_4r(c.ut,
                        bu + static_cast<size_t>(r + 0) * c.u_rb, bu + static_cast<size_t>(r + 1) * c.u_rb,
                        bu + static_cast<size_t>(r + 2) * c.u_rb, bu + static_cast<size_t>(r + 3) * c.u_rb,
                        c.x_q8, c.x_d, c.x_ds, c.nb_h, c.use_dp, u0, u1, u2, u3);
                    const float g_arr[4] = {g0, g1, g2, g3};
                    const float u_arr[4] = {u0, u1, u2, u3};
                    const float32x4_t vg = vld1q_f32(g_arr);
                    const float32x4_t vu = vld1q_f32(u_arr);
                    vst1q_f32(dst + r, vmulq_f32(vmulq_f32(vg, fast_sigmoid_neon(vg)), vu));
                }
                for (; r + 1 < r_end; r += 2) {
                    float g0, g1, u0, u1;
                    dot_any_q8_row_2r(c.gt, bg + static_cast<size_t>(r) * c.g_rb, bg + static_cast<size_t>(r + 1) * c.g_rb,
                                      c.x_q8, c.x_d, c.x_ds, c.nb_h, c.use_dp, g0, g1);
                    dot_any_q8_row_2r(c.ut, bu + static_cast<size_t>(r) * c.u_rb, bu + static_cast<size_t>(r + 1) * c.u_rb,
                                      c.x_q8, c.x_d, c.x_ds, c.nb_h, c.use_dp, u0, u1);
                    dst[r]     = (g0 / (1.0f + std::exp(-g0))) * u0;
                    dst[r + 1] = (g1 / (1.0f + std::exp(-g1))) * u1;
                }
                if (r < r_end) {
                    const float g = dot_any_q8_row_1r(c.gt, bg + static_cast<size_t>(r) * c.g_rb, c.x_q8, c.x_d, c.x_ds, c.nb_h, c.use_dp);
                    const float u = dot_any_q8_row_1r(c.ut, bu + static_cast<size_t>(r) * c.u_rb, c.x_q8, c.x_d, c.x_ds, c.nb_h, c.use_dp);
                    dst[r] = (g / (1.0f + std::exp(-g))) * u;
                }
                j += (r_end - r_start);
            }
        };

        const uint32_t total_gu = d.top_k * d.e_ffn;
        if (num_threads_ <= 1 || total_gu < 128) {
            fn1(&s1, 0, total_gu);
        } else {
            const uint32_t tile = std::max<uint32_t>(64u, (total_gu / (num_threads_ * 4u)) & ~3u);
            pool_.parallel_for(total_gu, tile, fn1, &s1);
        }

        // Quantize all top_k SwiGLU activations into L1-resident Q8_0 (~4 KB total!)
        for (uint32_t k = 0; k < d.top_k; ++k) {
            quantize_row_q8_0_neon(
                act_f32 + static_cast<size_t>(k) * d.e_ffn,
                a_q8    + static_cast<size_t>(k) * nb_e,
                a_d     + static_cast<size_t>(k) * nb_e,
                d.e_ffn,
                a_ds ? (a_ds + static_cast<size_t>(k) * nb_e) : nullptr
            );
        }

        // Stage 2: Single parallel_for over hidden_dim tiles with EXPERT-OUTER sequential 4-row streaming!
        // Prevents TLB/prefetcher thrashing across 8 experts separated by tens of MB in 35B MoE files.
        struct Stage2Ctx {
            const MoeRoutedDesc* d;
            size_t dn_rb;
            const BlockQ8_0* a_q8;
            const float* a_d;
            const float* a_ds;
            float* y_out;
            uint32_t nb_e;
            bool use_dp;
        } s2 {
            &d, tensor_row_bytes(d.down_type, d.e_ffn), a_q8, a_d, a_ds, y_out, nb_e, use_dotprod_
        };

        auto fn2 = +[](void* raw, uint32_t r0, uint32_t r1) {
            const auto& c = *static_cast<const Stage2Ctx*>(raw);
            const auto* base = static_cast<const uint8_t*>(c.d->down_data);
            const TensorType dt = c.d->down_type;
            constexpr uint32_t kChunk = 128u;
            float acc[kChunk];
            for (uint32_t rb = r0; rb < r1; rb += kChunk) {
                const uint32_t cnt = std::min<uint32_t>(kChunk, r1 - rb);
                std::memset(acc, 0, cnt * sizeof(float));
                for (uint32_t k = 0; k < c.d->top_k; ++k) {
                    const uint8_t* bd = base + static_cast<size_t>(c.d->expert_ids[k]) * c.d->down_exp_stride;
                    const float w = c.d->expert_weights[k];
                    const BlockQ8_0* aq = c.a_q8 + static_cast<size_t>(k) * c.nb_e;
                    const float* ad     = c.a_d  + static_cast<size_t>(k) * c.nb_e;
                    const float* ads    = c.a_ds ? (c.a_ds + static_cast<size_t>(k) * c.nb_e) : nullptr;
                    uint32_t i = 0;
                    for (; i + 3 < cnt; i += 4) {
                        const uint32_t r = rb + i;
                        float o0, o1, o2, o3;
                        dot_any_q8_row_4r(dt,
                            bd + static_cast<size_t>(r + 0) * c.dn_rb, bd + static_cast<size_t>(r + 1) * c.dn_rb,
                            bd + static_cast<size_t>(r + 2) * c.dn_rb, bd + static_cast<size_t>(r + 3) * c.dn_rb,
                            aq, ad, ads, c.nb_e, c.use_dp, o0, o1, o2, o3);
                        acc[i + 0] += w * o0;
                        acc[i + 1] += w * o1;
                        acc[i + 2] += w * o2;
                        acc[i + 3] += w * o3;
                    }
                    for (; i + 1 < cnt; i += 2) {
                        const uint32_t r = rb + i;
                        float o0, o1;
                        dot_any_q8_row_2r(dt,
                            bd + static_cast<size_t>(r + 0) * c.dn_rb, bd + static_cast<size_t>(r + 1) * c.dn_rb,
                            aq, ad, ads, c.nb_e, c.use_dp, o0, o1);
                        acc[i + 0] += w * o0;
                        acc[i + 1] += w * o1;
                    }
                    if (i < cnt) {
                        acc[i] += w * dot_any_q8_row_1r(dt, bd + static_cast<size_t>(rb + i) * c.dn_rb, aq, ad, ads, c.nb_e, c.use_dp);
                    }
                }
                for (uint32_t i = 0; i < cnt; ++i) c.y_out[rb + i] += acc[i];
            }
        };

        if (num_threads_ <= 1 || d.hidden_dim < 128) {
            fn2(&s2, 0, d.hidden_dim);
        } else {
            const uint32_t tile = std::max<uint32_t>(64u, (d.hidden_dim / (num_threads_ * 4u)) & ~3u);
            pool_.parallel_for(d.hidden_dim, tile, fn2, &s2);
        }
        return true;
#else
        if (d.top_k == 0 || d.e_ffn == 0 || d.hidden_dim == 0 || !d.down_data) return false;
        const bool merged = (d.gate_up_data != nullptr);
        if (!merged && (!d.gate_data || !d.up_data)) return false;
        StaticArena::Scope scope(scratch);
        float* g_buf = scratch.alloc_array<float>(merged ? (2ULL * d.e_ffn) : d.e_ffn);
        float* u_buf = merged ? nullptr : scratch.alloc_array<float>(d.e_ffn);
        float* a_buf = scratch.alloc_array<float>(d.e_ffn);
        float* o_buf = scratch.alloc_array<float>(d.hidden_dim);
        if (!g_buf || (!merged && !u_buf) || !a_buf || !o_buf) return false;
        for (uint32_t k = 0; k < d.top_k; ++k) {
            const uint32_t eid = d.expert_ids[k];
            const float ew = d.expert_weights[k];
            if (merged) {
                const auto* bp = static_cast<const uint8_t*>(d.gate_up_data) + static_cast<size_t>(eid) * d.gate_up_exp_stride;
                ref_->matvec(d.gate_up_type, bp, x, g_buf, 2u * d.e_ffn, d.hidden_dim, scratch);
                ref_->swiglu(g_buf, g_buf + d.e_ffn, a_buf, d.e_ffn);
            } else {
                const auto* bg = static_cast<const uint8_t*>(d.gate_data) + static_cast<size_t>(eid) * d.gate_exp_stride;
                const auto* bu = static_cast<const uint8_t*>(d.up_data)   + static_cast<size_t>(eid) * d.up_exp_stride;
                ref_->matvec(d.gate_type, bg, x, g_buf, d.e_ffn, d.hidden_dim, scratch);
                ref_->matvec(d.up_type,   bu, x, u_buf, d.e_ffn, d.hidden_dim, scratch);
                ref_->swiglu(g_buf, u_buf, a_buf, d.e_ffn);
            }
            const auto* bd = static_cast<const uint8_t*>(d.down_data) + static_cast<size_t>(eid) * d.down_exp_stride;
            ref_->matvec(d.down_type, bd, a_buf, o_buf, d.hidden_dim, d.e_ffn, scratch);
            for (uint32_t i = 0; i < d.hidden_dim; ++i) y_out[i] += ew * o_buf[i];
        }
        return true;
#endif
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
                        // Parallel Apple GCD strip-dequant shares Accelerate's dispatch pool with ZERO AMX spin contention!
                        if (r_cnt >= 256u && num_threads_ > 1u) {
                            struct DeqCtx {
                                TensorType wt;
                                const uint8_t* base;
                                float* w_tile;
                                size_t row_bytes;
                                uint32_t r0, r_cnt, in_dim, rows_per_chunk;
                            } dctx {w_type, base, w_tile, row_bytes, r0, r_cnt, in_dim, 0};
                            const size_t chunks = std::min<size_t>(num_threads_ * 2u, (r_cnt + 63u) / 64u);
                            dctx.rows_per_chunk = (r_cnt + static_cast<uint32_t>(chunks) - 1u) / static_cast<uint32_t>(chunks);
                            dispatch_apply_f(chunks, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), &dctx,
                                +[](void* raw, size_t c) {
                                    const auto& d = *static_cast<const DeqCtx*>(raw);
                                    const uint32_t i0 = static_cast<uint32_t>(c) * d.rows_per_chunk;
                                    const uint32_t i1 = std::min(d.r_cnt, i0 + d.rows_per_chunk);
                                    for (uint32_t i = i0; i < i1; ++i) {
                                        dequantize_row_any(d.wt, d.base + static_cast<size_t>(d.r0 + i) * d.row_bytes,
                                                           d.w_tile + static_cast<size_t>(i) * d.in_dim, d.in_dim);
                                    }
                                });
                        } else {
                            for (uint32_t i = 0; i < r_cnt; ++i) {
                                dequantize_row_any(w_type, base + static_cast<size_t>(r0 + i) * row_bytes,
                                                   w_tile + static_cast<size_t>(i) * in_dim, in_dim);
                            }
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
#if !defined(__APPLE__) && (defined(__aarch64__) || defined(_M_ARM64))
        // Runtime-dispatched ARMv8.6/v9 8x8 BFMMLA GEMM (365-450+ GFLOPS on Snapdragon 8 Gen 2 / Dimensity 9xxx!):
        // Accelerates ALL 3 VLM ViTs (F16/BF16) by 25x-50x AND multi-token LLM Prefill (Q4_0/Q8_0/Q4_K/Q6_K) by 5x-10x!
        if (use_bf16_fp16_ && !DecodeAllocationTracker::is_in_decode_scope() && in_dim > 0) {
            const bool is_float_w = (w_type == TensorType::F16 || w_type == TensorType::BF16 || w_type == TensorType::F32);
            const bool aligned_q  = ((w_type == TensorType::Q4_0 || w_type == TensorType::Q4_1 ||
                                      w_type == TensorType::Q5_0 || w_type == TensorType::Q5_1 || w_type == TensorType::Q8_0 ||
                                      w_type == TensorType::IQ4_NL) && (in_dim % QK8_0) == 0) ||
                                    ((w_type == TensorType::Q2_K || w_type == TensorType::Q3_K ||
                                      w_type == TensorType::Q4_K || w_type == TensorType::Q5_K ||
                                      w_type == TensorType::Q6_K || w_type == TensorType::IQ4_XS) && (in_dim % QK_K) == 0);
            const uint32_t min_m  = is_float_w ? 8u : 16u;
            if ((is_float_w || aligned_q) && batch_m >= min_m) {
                StaticArena::Scope scope(scratch);
                const size_t x_pack_elems = static_cast<size_t>((batch_m + 7u) >> 3) * ((in_dim + 3u) >> 2) * 32ULL;
                uint16_t* x_pack = scratch.alloc_array<uint16_t>(x_pack_elems);
                if (x_pack) {
                    pack_x_f32_to_bf16_panels(x, x_pack, batch_m, in_dim);
                    struct BfmmlaCtx {
                        TensorType w_type;
                        const void* w_data;
                        const uint16_t* x_pack;
                        float* y;
                        uint32_t M, out_dim, in_dim;
                    } bctx {w_type, w_data, x_pack, y, batch_m, out_dim, in_dim};
                    auto task_fn = +[](void* raw, uint32_t r0, uint32_t r1) {
                        const auto& c = *static_cast<const BfmmlaCtx*>(raw);
                        bfmmla_gemm_strip(c.w_type, c.w_data, c.x_pack, c.y, c.M, c.out_dim, c.in_dim, r0, r1, 1.0f);
                    };
                    if (num_threads_ <= 1 || out_dim < 32u) {
                        task_fn(&bctx, 0, out_dim);
                    } else {
                        const uint32_t raw_tile = out_dim / (num_threads_ * 4u);
                        const uint32_t tile = std::max<uint32_t>(32u, (raw_tile + 7u) & ~7u);
                        pool_.parallel_for(out_dim, tile, task_fn, &bctx);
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
            ((w_type == TensorType::Q6_K || w_type == TensorType::Q4_K) && (in_dim % QK_K) == 0)) {
            StaticArena::Scope scope(scratch);
            const uint32_t nb = in_dim / QK8_0;
            BlockQ8_0* x_q8_all = scratch.alloc_array<BlockQ8_0>(static_cast<size_t>(batch_m) * nb);
            float* x_d_all      = scratch.alloc_array<float>(static_cast<size_t>(batch_m) * nb);
            float* x_ds_all     = (w_type == TensorType::Q4_K) ? scratch.alloc_array<float>(static_cast<size_t>(batch_m) * nb) : nullptr;
            if (x_q8_all && x_d_all && (w_type != TensorType::Q4_K || x_ds_all)) {
                for (uint32_t m = 0; m < batch_m; ++m) {
                    quantize_row_q8_0_neon(
                        x + static_cast<size_t>(m) * in_dim,
                        x_q8_all + static_cast<size_t>(m) * nb,
                        x_d_all + static_cast<size_t>(m) * nb,
                        in_dim,
                        x_ds_all ? (x_ds_all + static_cast<size_t>(m) * nb) : nullptr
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
                    const float* x_ds_all;
                    float* y;
                    uint32_t batch_m;
                    uint32_t out_dim;
                    uint32_t nb;
                    bool use_dp;
                } ctx {w_type, base, row_bytes, x_q8_all, x_d_all, x_ds_all, y, batch_m, out_dim, nb, use_dotprod_};

                auto task_fn = +[](void* raw, uint32_t r0, uint32_t r1) {
                    const auto& c = *static_cast<const MatmulCtx*>(raw);
                    const uint32_t nb = c.nb;
                    // Dedicated M=4 (Speculative Verify / 4-token Micro-Prefill) fast path with 16-row
                    // 64B cache-line write buffering (eliminates strided TLB/cache thrash on 150K-248K LM heads!).
                    if (c.batch_m == 4u && c.use_dp) {
                        const BlockQ8_0* x0 = c.x_q8_all + static_cast<size_t>(0) * nb;
                        const BlockQ8_0* x1 = c.x_q8_all + static_cast<size_t>(1) * nb;
                        const BlockQ8_0* x2 = c.x_q8_all + static_cast<size_t>(2) * nb;
                        const BlockQ8_0* x3 = c.x_q8_all + static_cast<size_t>(3) * nb;
                        const float* xd0 = c.x_d_all + static_cast<size_t>(0) * nb;
                        const float* xd1 = c.x_d_all + static_cast<size_t>(1) * nb;
                        const float* xd2 = c.x_d_all + static_cast<size_t>(2) * nb;
                        const float* xd3 = c.x_d_all + static_cast<size_t>(3) * nb;
                        float tile[4][16];
                        for (uint32_t rb = r0; rb < r1; rb += 16u) {
                            const uint32_t cnt = std::min<uint32_t>(16u, r1 - rb);
                            for (uint32_t i = 0; i < cnt; ++i) {
                                const uint8_t* w_row = c.base + static_cast<size_t>(rb + i) * c.row_bytes;
                                float out4[4];
                                if (c.w_type == TensorType::Q4_0) {
                                    dot_q4_0_q8_0_4m_dp(reinterpret_cast<const BlockQ4_0*>(w_row),
                                                        x0, x1, x2, x3, xd0, xd1, xd2, xd3, nb, out4);
                                } else if (c.w_type == TensorType::Q6_K) {
                                    dot_q6_k_q8_0_4m_dp(reinterpret_cast<const BlockQ6_K*>(w_row),
                                                        x0, x1, x2, x3, xd0, xd1, xd2, xd3, nb / 8u, out4);
                                } else if (c.w_type == TensorType::Q4_K) {
                                    dot_q4_k_q8_0_4m_dp(reinterpret_cast<const BlockQ4_K*>(w_row),
                                                        x0, x1, x2, x3, xd0, xd1, xd2, xd3,
                                                        c.x_ds_all + static_cast<size_t>(0) * nb,
                                                        c.x_ds_all + static_cast<size_t>(1) * nb,
                                                        c.x_ds_all + static_cast<size_t>(2) * nb,
                                                        c.x_ds_all + static_cast<size_t>(3) * nb,
                                                        nb / 8u, out4);
                                } else {
                                    dot_q8_0_q8_0_4m_dp(reinterpret_cast<const BlockQ8_0*>(w_row),
                                                        x0, x1, x2, x3, xd0, xd1, xd2, xd3, nb, out4);
                                }
                                tile[0][i] = out4[0];
                                tile[1][i] = out4[1];
                                tile[2][i] = out4[2];
                                tile[3][i] = out4[3];
                            }
                            std::memcpy(c.y + static_cast<size_t>(0) * c.out_dim + rb, tile[0], cnt * sizeof(float));
                            std::memcpy(c.y + static_cast<size_t>(1) * c.out_dim + rb, tile[1], cnt * sizeof(float));
                            std::memcpy(c.y + static_cast<size_t>(2) * c.out_dim + rb, tile[2], cnt * sizeof(float));
                            std::memcpy(c.y + static_cast<size_t>(3) * c.out_dim + rb, tile[3], cnt * sizeof(float));
                        }
                        return;
                    }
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
                        } else if (c.w_type == TensorType::Q4_K) {
                            const auto* w4k = reinterpret_cast<const BlockQ4_K*>(w_row);
                            const uint32_t nb256 = nb / 8;
                            for (; m + 3 < c.batch_m; m += 4) {
                                float out4[4];
                                if (c.use_dp) {
                                    dot_q4_k_q8_0_4m_dp(
                                        w4k,
                                        c.x_q8_all + static_cast<size_t>(m + 0) * nb,
                                        c.x_q8_all + static_cast<size_t>(m + 1) * nb,
                                        c.x_q8_all + static_cast<size_t>(m + 2) * nb,
                                        c.x_q8_all + static_cast<size_t>(m + 3) * nb,
                                        c.x_d_all + static_cast<size_t>(m + 0) * nb,
                                        c.x_d_all + static_cast<size_t>(m + 1) * nb,
                                        c.x_d_all + static_cast<size_t>(m + 2) * nb,
                                        c.x_d_all + static_cast<size_t>(m + 3) * nb,
                                        c.x_ds_all + static_cast<size_t>(m + 0) * nb,
                                        c.x_ds_all + static_cast<size_t>(m + 1) * nb,
                                        c.x_ds_all + static_cast<size_t>(m + 2) * nb,
                                        c.x_ds_all + static_cast<size_t>(m + 3) * nb,
                                        nb256, out4
                                    );
                                } else {
                                    dot_q4_k_q8_0_4m_neon(
                                        w4k,
                                        c.x_q8_all + static_cast<size_t>(m + 0) * nb,
                                        c.x_q8_all + static_cast<size_t>(m + 1) * nb,
                                        c.x_q8_all + static_cast<size_t>(m + 2) * nb,
                                        c.x_q8_all + static_cast<size_t>(m + 3) * nb,
                                        c.x_d_all + static_cast<size_t>(m + 0) * nb,
                                        c.x_d_all + static_cast<size_t>(m + 1) * nb,
                                        c.x_d_all + static_cast<size_t>(m + 2) * nb,
                                        c.x_d_all + static_cast<size_t>(m + 3) * nb,
                                        c.x_ds_all + static_cast<size_t>(m + 0) * nb,
                                        c.x_ds_all + static_cast<size_t>(m + 1) * nb,
                                        c.x_ds_all + static_cast<size_t>(m + 2) * nb,
                                        c.x_ds_all + static_cast<size_t>(m + 3) * nb,
                                        nb256, out4
                                    );
                                }
                                c.y[static_cast<size_t>(m + 0) * c.out_dim + r] = out4[0];
                                c.y[static_cast<size_t>(m + 1) * c.out_dim + r] = out4[1];
                                c.y[static_cast<size_t>(m + 2) * c.out_dim + r] = out4[2];
                                c.y[static_cast<size_t>(m + 3) * c.out_dim + r] = out4[3];
                            }
                            for (; m < c.batch_m; ++m) {
                                c.y[static_cast<size_t>(m) * c.out_dim + r] = c.use_dp
                                    ? dot_q4_k_q8_0_1r_dp(
                                        w4k, c.x_q8_all + static_cast<size_t>(m) * nb,
                                        c.x_d_all + static_cast<size_t>(m) * nb,
                                        c.x_ds_all + static_cast<size_t>(m) * nb, nb256)
                                    : dot_q4_k_q8_0_neon(
                                        w4k, c.x_q8_all + static_cast<size_t>(m) * nb,
                                        c.x_d_all + static_cast<size_t>(m) * nb,
                                        c.x_ds_all + static_cast<size_t>(m) * nb, nb256);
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
        // Generic single-weight-sweep NEON Q8_0 GEMM for all remaining quantized types
        // (Q2_K, Q3_K, Q4_1, Q5_0, Q5_K, IQ4_NL, IQ4_XS — critical for MoE Grouped GEMM B_e=2..15 & MTP verify!):
        // Quantizes M activations once, then sweeps each expert weight row ONCE in L1 across all M tokens!
        if (is_q8_dot_supported(w_type, in_dim)) {
            StaticArena::Scope scope(scratch);
            const uint32_t nb = in_dim / QK8_0;
            const bool need_ds = (w_type == TensorType::Q4_K || w_type == TensorType::Q5_K || w_type == TensorType::Q4_1 || w_type == TensorType::Q5_1);
            BlockQ8_0* x_q8_all = scratch.alloc_array<BlockQ8_0>(static_cast<size_t>(batch_m) * nb);
            float* x_d_all      = scratch.alloc_array<float>(static_cast<size_t>(batch_m) * nb);
            float* x_ds_all     = need_ds ? scratch.alloc_array<float>(static_cast<size_t>(batch_m) * nb) : nullptr;
            if (x_q8_all && x_d_all && (!need_ds || x_ds_all)) {
                for (uint32_t m = 0; m < batch_m; ++m) {
                    quantize_row_q8_0_neon(
                        x + static_cast<size_t>(m) * in_dim,
                        x_q8_all + static_cast<size_t>(m) * nb,
                        x_d_all + static_cast<size_t>(m) * nb,
                        in_dim,
                        x_ds_all ? (x_ds_all + static_cast<size_t>(m) * nb) : nullptr
                    );
                }
                struct GenQ8MatmulCtx {
                    TensorType w_type;
                    const uint8_t* base;
                    size_t row_bytes;
                    const BlockQ8_0* x_q8_all;
                    const float* x_d_all;
                    const float* x_ds_all;
                    float* y;
                    uint32_t batch_m, out_dim, nb;
                    bool use_dp;
                } gctx {w_type, static_cast<const uint8_t*>(w_data), tensor_row_bytes(w_type, in_dim),
                        x_q8_all, x_d_all, x_ds_all, y, batch_m, out_dim, nb, use_dotprod_};
                auto gfn = +[](void* raw, uint32_t r0, uint32_t r1) {
                    const auto& c = *static_cast<const GenQ8MatmulCtx*>(raw);
                    uint32_t r = r0;
                    for (; r + 1 < r1; r += 2) {
                        const uint8_t* w0 = c.base + static_cast<size_t>(r) * c.row_bytes;
                        const uint8_t* w1 = c.base + static_cast<size_t>(r + 1) * c.row_bytes;
                        for (uint32_t m = 0; m < c.batch_m; ++m) {
                            float o0, o1;
                            dot_any_q8_row_2r(
                                c.w_type, w0, w1,
                                c.x_q8_all + static_cast<size_t>(m) * c.nb,
                                c.x_d_all  + static_cast<size_t>(m) * c.nb,
                                c.x_ds_all ? (c.x_ds_all + static_cast<size_t>(m) * c.nb) : nullptr,
                                c.nb, c.use_dp, o0, o1
                            );
                            c.y[static_cast<size_t>(m) * c.out_dim + r]     = o0;
                            c.y[static_cast<size_t>(m) * c.out_dim + r + 1] = o1;
                        }
                    }
                    if (r < r1) {
                        const uint8_t* wr = c.base + static_cast<size_t>(r) * c.row_bytes;
                        for (uint32_t m = 0; m < c.batch_m; ++m) {
                            c.y[static_cast<size_t>(m) * c.out_dim + r] = dot_any_q8_row_1r(
                                c.w_type, wr,
                                c.x_q8_all + static_cast<size_t>(m) * c.nb,
                                c.x_d_all  + static_cast<size_t>(m) * c.nb,
                                c.x_ds_all ? (c.x_ds_all + static_cast<size_t>(m) * c.nb) : nullptr,
                                c.nb, c.use_dp
                            );
                        }
                    }
                };
                if (num_threads_ <= 1 || out_dim * batch_m < 256) gfn(&gctx, 0, out_dim);
                else pool_.parallel_for(out_dim, 64, gfn, &gctx);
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
        // 4-M weight-reusing NEON BF16 / F16 GEMM (covers M=2..7 on all ARM64 & ViT on older ARMv8.0 devices!)
        if ((w_type == TensorType::BF16 || w_type == TensorType::F16) && in_dim > 0) {
            struct HalfMatmulCtx {
                const uint16_t* w;
                const float* x;
                float* y;
                uint32_t batch_m, out_dim, in_dim;
                bool is_bf16;
                bool use_fp16hw;
            } ctx {static_cast<const uint16_t*>(w_data), x, y, batch_m, out_dim, in_dim,
                   w_type == TensorType::BF16, use_bf16_fp16_};
            auto task_fn = +[](void* raw, uint32_t r0, uint32_t r1) {
                const auto& c = *static_cast<const HalfMatmulCtx*>(raw);
                for (uint32_t r = r0; r < r1; ++r) {
                    const uint16_t* w_row = c.w + static_cast<size_t>(r) * c.in_dim;
                    uint32_t m = 0;
                    for (; m + 3 < c.batch_m; m += 4) {
                        const float* x0 = c.x + static_cast<size_t>(m + 0) * c.in_dim;
                        const float* x1 = c.x + static_cast<size_t>(m + 1) * c.in_dim;
                        const float* x2 = c.x + static_cast<size_t>(m + 2) * c.in_dim;
                        const float* x3 = c.x + static_cast<size_t>(m + 3) * c.in_dim;
                        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                        float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
                        uint32_t i = 0;
                        if (c.is_bf16) {
                            for (; i + 7 < c.in_dim; i += 8) {
                                const uint16x8_t h = vld1q_u16(w_row + i);
                                const float32x4_t w0 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(h)), 16));
                                const float32x4_t w1 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_high_u16(h)), 16));
                                a0 = vfmaq_f32(vfmaq_f32(a0, w0, vld1q_f32(x0 + i)), w1, vld1q_f32(x0 + i + 4));
                                a1 = vfmaq_f32(vfmaq_f32(a1, w0, vld1q_f32(x1 + i)), w1, vld1q_f32(x1 + i + 4));
                                a2 = vfmaq_f32(vfmaq_f32(a2, w0, vld1q_f32(x2 + i)), w1, vld1q_f32(x2 + i + 4));
                                a3 = vfmaq_f32(vfmaq_f32(a3, w0, vld1q_f32(x3 + i)), w1, vld1q_f32(x3 + i + 4));
                            }
                        } else {
                            float wbuf[64];
                            for (; i + 63 < c.in_dim; i += 64) {
                                if (c.use_fp16hw) dequantize_row_f16_fp16hw(w_row + i, wbuf, 64);
                                else              dequantize_row_f16_neon(w_row + i, wbuf, 64);
                                for (uint32_t j = 0; j < 64; j += 4) {
                                    const float32x4_t wv = vld1q_f32(wbuf + j);
                                    a0 = vfmaq_f32(a0, wv, vld1q_f32(x0 + i + j));
                                    a1 = vfmaq_f32(a1, wv, vld1q_f32(x1 + i + j));
                                    a2 = vfmaq_f32(a2, wv, vld1q_f32(x2 + i + j));
                                    a3 = vfmaq_f32(a3, wv, vld1q_f32(x3 + i + j));
                                }
                            }
                        }
                        float s0 = vaddvq_f32(a0), s1 = vaddvq_f32(a1), s2 = vaddvq_f32(a2), s3 = vaddvq_f32(a3);
                        for (; i < c.in_dim; ++i) {
                            const float wv = c.is_bf16 ? bf16_to_fp32(w_row[i]) : fp16_to_fp32(w_row[i]);
                            s0 += wv * x0[i]; s1 += wv * x1[i]; s2 += wv * x2[i]; s3 += wv * x3[i];
                        }
                        c.y[static_cast<size_t>(m + 0) * c.out_dim + r] = s0;
                        c.y[static_cast<size_t>(m + 1) * c.out_dim + r] = s1;
                        c.y[static_cast<size_t>(m + 2) * c.out_dim + r] = s2;
                        c.y[static_cast<size_t>(m + 3) * c.out_dim + r] = s3;
                    }
                    for (; m < c.batch_m; ++m) {
                        const float* xm = c.x + static_cast<size_t>(m) * c.in_dim;
                        if (c.is_bf16) c.y[static_cast<size_t>(m) * c.out_dim + r] = dot_bf16_f32_neon(w_row, xm, c.in_dim);
                        else c.y[static_cast<size_t>(m) * c.out_dim + r] = c.use_fp16hw
                            ? dot_f16_f32_fp16hw(w_row, xm, c.in_dim)
                            : dot_f16_f32_neon(w_row, xm, c.in_dim);
                    }
                }
            };
            if (num_threads_ <= 1 || out_dim * batch_m < 256) task_fn(&ctx, 0, out_dim);
            else pool_.parallel_for(out_dim, 32, task_fn, &ctx);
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
        // Parallelize ViT LayerNorm via Apple GCD (zero spin contention with AMX!) outside decode scope
#if defined(__APPLE__)
        if (!DecodeAllocationTracker::is_in_decode_scope() && batch_m >= 64u && num_threads_ > 1u) {
            struct LnGcdCtx { const LnCtx* inner; uint32_t batch_m, rows_per; void (*fn)(void*, uint32_t, uint32_t); };
            const size_t chunks = std::min<size_t>(num_threads_ * 2u, (batch_m + 31u) / 32u);
            LnGcdCtx gctx {&ctx, batch_m, (batch_m + static_cast<uint32_t>(chunks) - 1u) / static_cast<uint32_t>(chunks), fn};
            dispatch_apply_f(chunks, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), &gctx,
                +[](void* raw, size_t c) {
                    const auto& g = *static_cast<const LnGcdCtx*>(raw);
                    const uint32_t m0 = static_cast<uint32_t>(c) * g.rows_per;
                    const uint32_t m1 = std::min(g.batch_m, m0 + g.rows_per);
                    if (m0 < m1) g.fn(const_cast<LnCtx*>(g.inner), m0, m1);
                });
            return;
        }
#else
        if (batch_m >= 32u && num_threads_ > 1u) {
            pool_.parallel_for(batch_m, 16u, fn, &ctx);
            return;
        }
#endif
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
        bool neox_style,
        uint32_t rope_scaling_type = 0,
        float rope_scaling_factor = 1.0f,
        uint32_t rope_orig_ctx = 0,
        uint32_t rope_dims = 0
    ) override {
        ref_->rope_inplace(qk, batch_m, num_heads, head_dim, pos_ids, rope_theta, neox_style,
                           rope_scaling_type, rope_scaling_factor, rope_orig_ctx, rope_dims);
    }

    void swiglu(const float* gate, const float* up, float* out, uint32_t n) override {
#if defined(__aarch64__) || defined(_M_ARM64)
        uint32_t i = 0;
        for (; i + 7 < n; i += 8) {
            const float32x4_t g0 = vld1q_f32(gate + i);
            const float32x4_t g1 = vld1q_f32(gate + i + 4);
            vst1q_f32(out + i,     vmulq_f32(vmulq_f32(g0, fast_sigmoid_neon(g0)), vld1q_f32(up + i)));
            vst1q_f32(out + i + 4, vmulq_f32(vmulq_f32(g1, fast_sigmoid_neon(g1)), vld1q_f32(up + i + 4)));
        }
        for (; i < n; ++i) {
            const float g = gate[i];
            out[i] = (g / (1.0f + std::exp(-g))) * up[i];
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
        // Parallel Apple GCD + vForce vvtanhf (7.4x faster on ViT, zero spin contention with AMX!)
        auto run_range = +[](float* xp, uint32_t b, uint32_t e) {
            constexpr float kSqrt2OverPi = 0.7978845608f;
            float tmp[256];
            for (uint32_t off = b; off < e; off += 256) {
                const int cnt = static_cast<int>(std::min(256u, e - off));
                for (int i = 0; i < cnt; ++i) {
                    const float v = xp[off + i];
                    tmp[i] = kSqrt2OverPi * (v + 0.044715f * v * v * v);
                }
                vvtanhf(tmp, tmp, &cnt);
                for (int i = 0; i < cnt; ++i) {
                    xp[off + i] = 0.5f * xp[off + i] * (1.0f + tmp[i]);
                }
            }
        };
        if (!DecodeAllocationTracker::is_in_decode_scope() && n >= 8192u && num_threads_ > 1u) {
            struct GeluCtx { float* x; uint32_t n, stride; void (*fn)(float*, uint32_t, uint32_t); };
            const size_t chunks = std::min<size_t>(num_threads_ * 2u, (n + 4095u) / 4096u);
            GeluCtx gctx {x, n, (n + static_cast<uint32_t>(chunks) - 1u) / static_cast<uint32_t>(chunks), run_range};
            dispatch_apply_f(chunks, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), &gctx,
                +[](void* raw, size_t c) {
                    const auto& g = *static_cast<const GeluCtx*>(raw);
                    const uint32_t b = static_cast<uint32_t>(c) * g.stride;
                    const uint32_t e = std::min(g.n, b + g.stride);
                    if (b < e) g.fn(g.x, b, e);
                });
            return;
        }
        run_range(x, 0, n);
#elif defined(__aarch64__) || defined(_M_ARM64)
        // Exact algebraic identity: 0.5*x*(1 + tanh(u)) == x * sigmoid(2*u) (vectorized NEON + P-core pool!)
        auto fn = +[](void* raw, uint32_t b, uint32_t e) {
            float* xp = static_cast<float*>(raw);
            const float32x4_t k2s = vdupq_n_f32(2.0f * 0.7978845608f);
            const float32x4_t kc  = vdupq_n_f32(0.044715f);
            uint32_t i = b;
            for (; i + 7 < e; i += 8) {
                const float32x4_t v0 = vld1q_f32(xp + i);
                const float32x4_t v1 = vld1q_f32(xp + i + 4);
                const float32x4_t u0 = vmulq_f32(k2s, vfmaq_f32(v0, kc, vmulq_f32(vmulq_f32(v0, v0), v0)));
                const float32x4_t u1 = vmulq_f32(k2s, vfmaq_f32(v1, kc, vmulq_f32(vmulq_f32(v1, v1), v1)));
                vst1q_f32(xp + i,     vmulq_f32(v0, fast_sigmoid_neon(u0)));
                vst1q_f32(xp + i + 4, vmulq_f32(v1, fast_sigmoid_neon(u1)));
            }
            for (; i < e; ++i) {
                const float v = xp[i];
                const float u = 0.7978845608f * (v + 0.044715f * v * v * v);
                xp[i] = 0.5f * v * (1.0f + std::tanh(u));
            }
        };
        if (n >= 8192u && num_threads_ > 1u) pool_.parallel_for(n, 4096u, fn, x);
        else fn(x, 0, n);
#else
        ref_->gelu_inplace(x, n);
#endif
    }

    void gelu_erf_inplace(float* x, uint32_t n) override {
#if defined(__APPLE__)
        if (!DecodeAllocationTracker::is_in_decode_scope() && n >= 8192u && num_threads_ > 1u) {
            struct ErfCtx { float* x; uint32_t n, stride; };
            const size_t chunks = std::min<size_t>(num_threads_ * 2u, (n + 4095u) / 4096u);
            ErfCtx ectx {x, n, (n + static_cast<uint32_t>(chunks) - 1u) / static_cast<uint32_t>(chunks)};
            dispatch_apply_f(chunks, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), &ectx,
                +[](void* raw, size_t c) {
                    constexpr float kInvSqrt2 = 0.7071067811865475244f;
                    const auto& g = *static_cast<const ErfCtx*>(raw);
                    const uint32_t b = static_cast<uint32_t>(c) * g.stride;
                    const uint32_t e = std::min(g.n, b + g.stride);
                    for (uint32_t i = b; i < e; ++i) {
                        const float v = g.x[i];
                        g.x[i] = 0.5f * v * (1.0f + std::erff(v * kInvSqrt2));
                    }
                });
            return;
        }
#else
        if (n >= 4096u && num_threads_ > 1u) {
            auto fn = +[](void* raw, uint32_t b, uint32_t e) {
                constexpr float kInvSqrt2 = 0.7071067811865475244f;
                float* xp = static_cast<float*>(raw);
                for (uint32_t i = b; i < e; ++i) {
                    const float v = xp[i];
                    xp[i] = 0.5f * v * (1.0f + std::erff(v * kInvSqrt2));
                }
            };
            pool_.parallel_for(n, 2048u, fn, x);
            return;
        }
#endif
        ComputeBackend::gelu_erf_inplace(x, n);
    }

    // -O3 Arm64 NEON causal depthwise Conv1D (fast Kc==4 vld4q_f32 path) + branchless NEON SiLU + state roll
    void ssm_conv1d_silu_step(
        const float* __restrict xt,
        const float* __restrict cw,
        float* __restrict conv_state,
        float* __restrict out,
        uint32_t conv_ch,
        uint32_t Kc
    ) override {
#if defined(__aarch64__) || defined(_M_ARM64)
        if (Kc == 4u) {
            const float* __restrict s0 = conv_state;
            const float* __restrict s1 = conv_state + conv_ch;
            const float* __restrict s2 = conv_state + static_cast<size_t>(2) * conv_ch;
            uint32_t c = 0;
            for (; c + 3 < conv_ch; c += 4) {
                const float32x4x4_t w = vld4q_f32(cw + static_cast<size_t>(c) * 4);
                float32x4_t sum = vmulq_f32(vld1q_f32(s0 + c), w.val[0]);
                sum = vfmaq_f32(sum, vld1q_f32(s1 + c), w.val[1]);
                sum = vfmaq_f32(sum, vld1q_f32(s2 + c), w.val[2]);
                sum = vfmaq_f32(sum, vld1q_f32(xt + c), w.val[3]);
                vst1q_f32(out + c, vmulq_f32(sum, fast_sigmoid_neon(sum)));
            }
            for (; c < conv_ch; ++c) {
                const float* wc = cw + static_cast<size_t>(c) * 4;
                const float sum = s0[c] * wc[0] + s1[c] * wc[1] + s2[c] * wc[2] + xt[c] * wc[3];
                out[c] = sum / (1.0f + std::exp(-sum));
            }
            std::memmove(conv_state, conv_state + conv_ch, static_cast<size_t>(2) * conv_ch * sizeof(float));
            std::memcpy(conv_state + static_cast<size_t>(2) * conv_ch, xt, static_cast<size_t>(conv_ch) * sizeof(float));
            return;
        }
#endif
        ComputeBackend::ssm_conv1d_silu_step(xt, cw, conv_state, out, conv_ch, Kc);
    }

    // -O3 Arm64 NEON per-head gated RMSNorm * SiLU(z) (eliminates 288x vvexpf calls per token in DeltaNet!)
    void gated_rmsnorm_silu(
        float* inout,
        const float* z,
        const float* weight,
        uint32_t n_heads,
        uint32_t head_dim,
        float eps
    ) override {
#if defined(__aarch64__) || defined(_M_ARM64)
        const float inv_hd = 1.0f / static_cast<float>(head_dim);
        for (uint32_t h = 0; h < n_heads; ++h) {
            float* __restrict od = inout + static_cast<size_t>(h) * head_dim;
            const float* __restrict zd = z + static_cast<size_t>(h) * head_dim;
            float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
            uint32_t j = 0;
            for (; j + 7 < head_dim; j += 8) {
                const float32x4_t o0 = vld1q_f32(od + j);
                const float32x4_t o1 = vld1q_f32(od + j + 4);
                s0 = vfmaq_f32(s0, o0, o0);
                s1 = vfmaq_f32(s1, o1, o1);
            }
            float ss = vaddvq_f32(vaddq_f32(s0, s1));
            for (; j < head_dim; ++j) ss += od[j] * od[j];
            const float inv = 1.0f / std::sqrt(ss * inv_hd + eps);
            const float32x4_t vinv = vdupq_n_f32(inv);
            j = 0;
            for (; j + 7 < head_dim; j += 8) {
                const float32x4_t z0 = vld1q_f32(zd + j);
                const float32x4_t z1 = vld1q_f32(zd + j + 4);
                const float32x4_t silu0 = vmulq_f32(z0, fast_sigmoid_neon(z0));
                const float32x4_t silu1 = vmulq_f32(z1, fast_sigmoid_neon(z1));
                vst1q_f32(od + j,     vmulq_f32(vmulq_f32(vmulq_f32(vld1q_f32(od + j),     vinv), vld1q_f32(weight + j)),     silu0));
                vst1q_f32(od + j + 4, vmulq_f32(vmulq_f32(vmulq_f32(vld1q_f32(od + j + 4), vinv), vld1q_f32(weight + j + 4)), silu1));
            }
            for (; j < head_dim; ++j) {
                const float zv = zd[j];
                od[j] = od[j] * inv * weight[j] * (zv / (1.0f + std::exp(-zv)));
            }
        }
#else
        ComputeBackend::gated_rmsnorm_silu(inout, z, weight, n_heads, head_dim, eps);
#endif
    }

    // -O3 Arm64 NEON y[i] *= sigmoid(gate[i])
    void mul_sigmoid_inplace(float* __restrict y, const float* __restrict gate, uint32_t n) override {
#if defined(__aarch64__) || defined(_M_ARM64)
        uint32_t i = 0;
        for (; i + 7 < n; i += 8) {
            vst1q_f32(y + i,     vmulq_f32(vld1q_f32(y + i),     fast_sigmoid_neon(vld1q_f32(gate + i))));
            vst1q_f32(y + i + 4, vmulq_f32(vld1q_f32(y + i + 4), fast_sigmoid_neon(vld1q_f32(gate + i + 4))));
        }
        for (; i < n; ++i) y[i] *= 1.0f / (1.0f + std::exp(-gate[i]));
#else
        ComputeBackend::mul_sigmoid_inplace(y, gate, n);
#endif
    }

    // -O3 Arm64 NEON + Apple GCD 4x4 per-window ViT merger self-attention
    void vit_window_attn_4x4(
        const float* q,
        const float* k,
        const float* v,
        float* out,
        uint32_t n_win,
        uint32_t n_heads,
        uint32_t head_dim,
        float scale
    ) override {
#if defined(__aarch64__) || defined(_M_ARM64)
        struct WinCtx {
            const float* q;
            const float* k;
            const float* v;
            float* out;
            uint32_t n_win, n_heads, head_dim, vh;
            float scale;
        } ctx {q, k, v, out, n_win, n_heads, head_dim, n_heads * head_dim, scale};

        auto run_wins = +[](const WinCtx& c, uint32_t w0, uint32_t w1) {
            const uint32_t hd = c.head_dim;
            const uint32_t vh = c.vh;
            for (uint32_t w = w0; w < w1; ++w) {
                const size_t base_t = static_cast<size_t>(w) * 4;
                for (uint32_t h = 0; h < c.n_heads; ++h) {
                    const uint32_t hoff = h * hd;
                    const float* k0 = c.k + (base_t + 0) * vh + hoff;
                    const float* k1 = c.k + (base_t + 1) * vh + hoff;
                    const float* k2 = c.k + (base_t + 2) * vh + hoff;
                    const float* k3 = c.k + (base_t + 3) * vh + hoff;
                    const float* v0 = c.v + (base_t + 0) * vh + hoff;
                    const float* v1 = c.v + (base_t + 1) * vh + hoff;
                    const float* v2 = c.v + (base_t + 2) * vh + hoff;
                    const float* v3 = c.v + (base_t + 3) * vh + hoff;
                    for (uint32_t i = 0; i < 4; ++i) {
                        const float* qi = c.q + (base_t + i) * vh + hoff;
                        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                        float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
                        uint32_t d = 0;
                        for (; d + 3 < hd; d += 4) {
                            const float32x4_t qv = vld1q_f32(qi + d);
                            a0 = vfmaq_f32(a0, qv, vld1q_f32(k0 + d));
                            a1 = vfmaq_f32(a1, qv, vld1q_f32(k1 + d));
                            a2 = vfmaq_f32(a2, qv, vld1q_f32(k2 + d));
                            a3 = vfmaq_f32(a3, qv, vld1q_f32(k3 + d));
                        }
                        float s[4] = { vaddvq_f32(a0), vaddvq_f32(a1), vaddvq_f32(a2), vaddvq_f32(a3) };
                        for (; d < hd; ++d) {
                            s[0] += qi[d] * k0[d]; s[1] += qi[d] * k1[d];
                            s[2] += qi[d] * k2[d]; s[3] += qi[d] * k3[d];
                        }
                        float32x4_t sv = vmulq_f32(vld1q_f32(s), vdupq_n_f32(c.scale));
                        const float max_s = vmaxvq_f32(sv);
                        const float32x4_t ev = fast_exp_neg_neon(vsubq_f32(sv, vdupq_n_f32(max_s)));
                        const float inv = 1.0f / vaddvq_f32(ev);
                        float w4[4];
                        vst1q_f32(w4, vmulq_f32(ev, vdupq_n_f32(inv)));
                        const float32x4_t vw0 = vdupq_n_f32(w4[0]), vw1 = vdupq_n_f32(w4[1]);
                        const float32x4_t vw2 = vdupq_n_f32(w4[2]), vw3 = vdupq_n_f32(w4[3]);
                        float* oi = c.out + (base_t + i) * vh + hoff;
                        d = 0;
                        for (; d + 3 < hd; d += 4) {
                            float32x4_t acc = vmulq_f32(vw0, vld1q_f32(v0 + d));
                            acc = vfmaq_f32(acc, vw1, vld1q_f32(v1 + d));
                            acc = vfmaq_f32(acc, vw2, vld1q_f32(v2 + d));
                            acc = vfmaq_f32(acc, vw3, vld1q_f32(v3 + d));
                            vst1q_f32(oi + d, acc);
                        }
                        for (; d < hd; ++d) {
                            oi[d] = w4[0] * v0[d] + w4[1] * v1[d] + w4[2] * v2[d] + w4[3] * v3[d];
                        }
                    }
                }
            }
        };
#if defined(__APPLE__)
        if (!DecodeAllocationTracker::is_in_decode_scope() && n_win >= 16u && num_threads_ > 1u) {
            struct WinGcdCtx { const WinCtx* inner; uint32_t per; void (*fn)(const WinCtx&, uint32_t, uint32_t); };
            const size_t chunks = std::min<size_t>(num_threads_ * 2u, (n_win + 7u) / 8u);
            WinGcdCtx gctx {&ctx, (n_win + static_cast<uint32_t>(chunks) - 1u) / static_cast<uint32_t>(chunks), run_wins};
            dispatch_apply_f(chunks, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), &gctx,
                +[](void* raw, size_t c) {
                    const auto& g = *static_cast<const WinGcdCtx*>(raw);
                    const uint32_t w0 = static_cast<uint32_t>(c) * g.per;
                    const uint32_t w1 = std::min(g.inner->n_win, w0 + g.per);
                    if (w0 < w1) g.fn(*g.inner, w0, w1);
                });
            return;
        }
#else
        if (n_win >= 8u && num_threads_ > 1u) {
            struct WinPoolCtx { const WinCtx* inner; void (*fn)(const WinCtx&, uint32_t, uint32_t); } pctx {&ctx, run_wins};
            pool_.parallel_for(n_win, 4u, +[](void* raw, uint32_t w0, uint32_t w1) {
                const auto& p = *static_cast<const WinPoolCtx*>(raw);
                p.fn(*p.inner, w0, w1);
            }, &pctx);
            return;
        }
#endif
        run_wins(ctx, 0, n_win);
#else
        ComputeBackend::vit_window_attn_4x4(q, k, v, out, n_win, n_heads, head_dim, scale);
#endif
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

    // Head-parallel Apple GCD + AMX cblas_sgemm + L1-resident NEON softmax ViT self-attention (4.0x faster!)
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
            const size_t slot_floats = static_cast<size_t>(n_tok) * n_tok;
            const size_t slot_bytes = slot_floats * sizeof(float);
            const size_t avail_bytes = (scratch.capacity() > scratch.used() + 512ULL * 1024ULL)
                ? (scratch.capacity() - scratch.used() - 512ULL * 1024ULL)
                : 0;
            const uint32_t max_par = (n_tok <= 256u) ? 8u : 4u;
            const uint32_t avail_slots = (slot_bytes > 0) ? static_cast<uint32_t>(avail_bytes / slot_bytes) : 0u;
            const uint32_t slots = std::max(1u, std::min({num_threads_, n_heads, avail_slots, max_par}));
            uint32_t eff_slots = slots;
            float* scores_all = scratch.alloc_array<float>(static_cast<size_t>(slots) * slot_floats);
            if (!scores_all && slots > 1u) {
                eff_slots = 1u;
                scores_all = scratch.alloc_array<float>(slot_floats);
            }
            if (scores_all) {
                const uint32_t hidden = n_heads * head_dim;
                if (eff_slots >= 2u && num_threads_ > 1u) {
                    struct HeadParCtx {
                        const float *q, *k, *v;
                        float *out, *scores_all;
                        size_t slot_floats;
                        uint32_t n_tok, n_heads, head_dim, hidden, eff_slots;
                        float scale;
                    } hctx {q, k, v, out, scores_all, slot_floats, n_tok, n_heads, head_dim, hidden, eff_slots, scale};
                    dispatch_apply_f(eff_slots, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), &hctx,
                        +[](void* raw, size_t slot) {
                            const auto& c = *static_cast<const HeadParCtx*>(raw);
                            float* sc = c.scores_all + slot * c.slot_floats;
                            for (uint32_t h = static_cast<uint32_t>(slot); h < c.n_heads; h += c.eff_slots) {
                                const uint32_t h_off = h * c.head_dim;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
                                cblas_sgemm(
                                    CblasRowMajor, CblasNoTrans, CblasTrans,
                                    static_cast<int>(c.n_tok), static_cast<int>(c.n_tok), static_cast<int>(c.head_dim),
                                    c.scale,
                                    c.q + h_off, static_cast<int>(c.hidden),
                                    c.k + h_off, static_cast<int>(c.hidden),
                                    0.0f, sc, static_cast<int>(c.n_tok)
                                );
#pragma clang diagnostic pop
                                for (uint32_t i = 0; i < c.n_tok; ++i) {
#if defined(__aarch64__) || defined(_M_ARM64)
                                    softmax_row_l1_neon(sc + static_cast<size_t>(i) * c.n_tok, c.n_tok);
#else
                                    float* row = sc + static_cast<size_t>(i) * c.n_tok;
                                    float max_s = -1e30f;
                                    for (uint32_t j = 0; j < c.n_tok; ++j) if (row[j] > max_s) max_s = row[j];
                                    float sum = 0.0f;
                                    for (uint32_t j = 0; j < c.n_tok; ++j) { row[j] = std::exp(row[j] - max_s); sum += row[j]; }
                                    const float inv = 1.0f / sum;
                                    for (uint32_t j = 0; j < c.n_tok; ++j) row[j] *= inv;
#endif
                                }
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
                                cblas_sgemm(
                                    CblasRowMajor, CblasNoTrans, CblasNoTrans,
                                    static_cast<int>(c.n_tok), static_cast<int>(c.head_dim), static_cast<int>(c.n_tok),
                                    1.0f,
                                    sc, static_cast<int>(c.n_tok),
                                    c.v + h_off, static_cast<int>(c.hidden),
                                    0.0f, c.out + h_off, static_cast<int>(c.hidden)
                                );
#pragma clang diagnostic pop
                            }
                        });
                    return;
                }

                // Single-slot fallback (tight arena): AMX QK^T -> GCD row-parallel L1-NEON softmax -> AMX PV
                float* scores = scores_all;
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
                    if (n_tok >= 64u && num_threads_ > 1u) {
                        struct SmCtx { float* sc; uint32_t n_tok, rows_per; };
                        const size_t chunks = std::min<size_t>(num_threads_ * 2u, (n_tok + 31u) / 32u);
                        SmCtx sctx {scores, n_tok, (n_tok + static_cast<uint32_t>(chunks) - 1u) / static_cast<uint32_t>(chunks)};
                        dispatch_apply_f(chunks, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), &sctx,
                            +[](void* raw, size_t c) {
                                const auto& s = *static_cast<const SmCtx*>(raw);
                                const uint32_t i0 = static_cast<uint32_t>(c) * s.rows_per;
                                const uint32_t i1 = std::min(s.n_tok, i0 + s.rows_per);
                                for (uint32_t i = i0; i < i1; ++i) {
#if defined(__aarch64__) || defined(_M_ARM64)
                                    softmax_row_l1_neon(s.sc + static_cast<size_t>(i) * s.n_tok, s.n_tok);
#else
                                    float* row = s.sc + static_cast<size_t>(i) * s.n_tok;
                                    float max_s = -1e30f;
                                    for (uint32_t j = 0; j < s.n_tok; ++j) if (row[j] > max_s) max_s = row[j];
                                    float sum = 0.0f;
                                    for (uint32_t j = 0; j < s.n_tok; ++j) { row[j] = std::exp(row[j] - max_s); sum += row[j]; }
                                    const float inv = 1.0f / sum;
                                    for (uint32_t j = 0; j < s.n_tok; ++j) row[j] *= inv;
#endif
                                }
                            });
                    } else {
                        for (uint32_t i = 0; i < n_tok; ++i) {
#if defined(__aarch64__) || defined(_M_ARM64)
                            softmax_row_l1_neon(scores + static_cast<size_t>(i) * n_tok, n_tok);
#else
                            float* row = scores + static_cast<size_t>(i) * n_tok;
                            float max_s = -1e30f;
                            for (uint32_t j = 0; j < n_tok; ++j) if (row[j] > max_s) max_s = row[j];
                            float sum = 0.0f;
                            for (uint32_t j = 0; j < n_tok; ++j) { row[j] = std::exp(row[j] - max_s); sum += row[j]; }
                            const float inv = 1.0f / sum;
                            for (uint32_t j = 0; j < n_tok; ++j) row[j] *= inv;
#endif
                        }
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
#elif defined(__aarch64__) || defined(_M_ARM64)
        // Android / Linux Arm64 head-parallel ViT self-attention (8x8 BFMMLA + L1 NEON softmax or NEON fallback)
        if (n_tok >= 8u && n_heads > 0u) {
            StaticArena::Scope scope(scratch);
            const uint32_t hidden = n_heads * head_dim;
            const size_t slot_floats = static_cast<size_t>(n_tok) * n_tok;
            const bool use_bfmmla_attn = use_bf16_fp16_ && (n_tok > 64u);
            const size_t pack_u16_per_slot = use_bfmmla_attn
                ? (static_cast<size_t>((n_tok + 7u) >> 3) * ((std::max(head_dim, n_tok) + 3u) >> 2) * 32ULL)
                : 0ULL;
            const size_t bytes_per_slot = slot_floats * sizeof(float) + pack_u16_per_slot * sizeof(uint16_t) + 256ULL;
            const size_t avail_bytes = (scratch.capacity() > scratch.used() + 512ULL * 1024ULL)
                ? (scratch.capacity() - scratch.used() - 512ULL * 1024ULL) : 0ULL;
            const uint32_t avail_slots = (bytes_per_slot > 0) ? static_cast<uint32_t>(avail_bytes / bytes_per_slot) : 0u;
            const uint32_t eff_slots = std::max(1u, std::min({num_threads_, n_heads, std::max(1u, avail_slots)}));

            float* scores_all = scratch.alloc_array<float>(static_cast<size_t>(eff_slots) * slot_floats);
            uint16_t* pack_all = (use_bfmmla_attn && scores_all)
                ? scratch.alloc_array<uint16_t>(static_cast<size_t>(eff_slots) * pack_u16_per_slot)
                : nullptr;
            if (scores_all) {
                struct AndroidVitAttnCtx {
                    const float *q, *k, *v;
                    float *out, *scores_all;
                    uint16_t* pack_all;
                    size_t slot_floats, pack_u16_per_slot;
                    uint32_t n_tok, n_heads, head_dim, hidden, eff_slots;
                    float scale;
                } actx {q, k, v, out, scores_all, pack_all, slot_floats, pack_u16_per_slot,
                        n_tok, n_heads, head_dim, hidden, eff_slots, scale};

                auto fn = +[](void* raw, uint32_t s0, uint32_t s1) {
                    const auto& c = *static_cast<const AndroidVitAttnCtx*>(raw);
                    for (uint32_t slot = s0; slot < s1; ++slot) {
                        float* sc = c.scores_all + static_cast<size_t>(slot) * c.slot_floats;
                        uint16_t* pk = c.pack_all ? (c.pack_all + static_cast<size_t>(slot) * c.pack_u16_per_slot) : nullptr;
                        for (uint32_t h = slot; h < c.n_heads; h += c.eff_slots) {
                            const uint32_t h_off = h * c.head_dim;
                            if (pk) {
                                bfmmla_sgemm_nt_strided(
                                    c.q + h_off, c.hidden,
                                    c.k + h_off, c.hidden,
                                    sc, c.n_tok,
                                    c.n_tok, c.n_tok, c.head_dim, c.scale, pk);
                                for (uint32_t i = 0; i < c.n_tok; ++i) {
                                    softmax_row_l1_neon(sc + static_cast<size_t>(i) * c.n_tok, c.n_tok);
                                }
                                bfmmla_sgemm_nn_strided(
                                    sc, c.n_tok,
                                    c.v + h_off, c.hidden,
                                    c.out + h_off, c.hidden,
                                    c.n_tok, c.head_dim, c.n_tok, pk);
                            } else {
                                for (uint32_t i = 0; i < c.n_tok; ++i) {
                                    const float* qi = c.q + static_cast<size_t>(i) * c.hidden + h_off;
                                    float* row = sc + static_cast<size_t>(i) * c.n_tok;
                                    for (uint32_t j = 0; j < c.n_tok; ++j) {
                                        const float* kj = c.k + static_cast<size_t>(j) * c.hidden + h_off;
                                        row[j] = dot_f32_f32_neon(qi, kj, c.head_dim) * c.scale;
                                    }
                                    softmax_row_l1_neon(row, c.n_tok);
                                    float* oi = c.out + static_cast<size_t>(i) * c.hidden + h_off;
                                    std::memset(oi, 0, c.head_dim * sizeof(float));
                                    for (uint32_t j = 0; j < c.n_tok; ++j) {
                                        const float32x4_t vw = vdupq_n_f32(row[j]);
                                        const float* vj = c.v + static_cast<size_t>(j) * c.hidden + h_off;
                                        uint32_t d = 0;
                                        for (; d + 3 < c.head_dim; d += 4) {
                                            vst1q_f32(oi + d, vfmaq_f32(vld1q_f32(oi + d), vw, vld1q_f32(vj + d)));
                                        }
                                        for (; d < c.head_dim; ++d) oi[d] += row[j] * vj[d];
                                    }
                                }
                            }
                        }
                    }
                };
                if (eff_slots <= 1u) fn(&actx, 0, 1);
                else pool_.parallel_for(eff_slots, 1u, fn, &actx);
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
        if (kv_cache.is_turbo3_2zone_kv()) {
            gqa_attention_2zone_hot_fp16_turbo3(
                layer_idx, q, k_new, v_new, attn_out,
                batch_m, start_pos, n_heads, n_kv_heads, head_dim,
                scale, kv_cache, scratch, use_dotprod_
            );
            return;
        }
#if defined(__aarch64__) || defined(_M_ARM64)
        if (!attn_skip_kv_write_) {
            kv_cache.write_kv_batch(layer_idx, start_pos, batch_m, k_new, v_new);
        }
        StaticArena::Scope scope(scratch);
        const uint32_t max_seq = start_pos + batch_m;
        const uint32_t nb = head_dim / QK8_0;
        float* scores = scratch.alloc_array<float>(max_seq);
        const uint32_t group_ratio = n_heads / n_kv_heads;

        if (kv_cache.is_turbo3_kv()) {
            float* q_rot = scratch.alloc_array<float>(head_dim);
            BlockQ8_0* q_q8_t3 = use_dotprod_ ? scratch.alloc_array<BlockQ8_0>(nb) : nullptr;
            float* q_d_t3 = use_dotprod_ ? scratch.alloc_array<float>(nb) : nullptr;
            if (scores && q_rot) {
                for (uint32_t m = 0; m < batch_m; ++m) {
                    const uint32_t causal_len = start_pos + m + 1;
                    const uint32_t kv_start = (attn_sliding_window_ > 0 && causal_len > attn_sliding_window_)
                        ? (causal_len - attn_sliding_window_) : 0u;
                    for (uint32_t h = 0; h < n_heads; ++h) {
                        const uint32_t kvh = h / group_ratio;
                        const float* qh = q + (static_cast<size_t>(m) * n_heads + h) * head_dim;
                        std::memcpy(q_rot, qh, head_dim * sizeof(float));
                        turbo3_rht_forward_inplace(q_rot, head_dim);

                        float max_s = -1e30f;
                        if (use_dotprod_ && q_q8_t3 && q_d_t3) {
                            quantize_row_q8_0_neon(q_rot, q_q8_t3, q_d_t3, head_dim);
                            for (uint32_t t = kv_start; t < causal_len; ++t) {
                                const float dot = dot_turbo3_q8_0_1r_dp(kv_cache.k_blocks_turbo3(layer_idx, t, kvh), q_q8_t3, q_d_t3, nb);
                                scores[t] = dot * scale;
                                if (scores[t] > max_s) max_s = scores[t];
                            }
                        } else {
                            for (uint32_t t = kv_start; t < causal_len; ++t) {
                                const float dot = dot_fp32_turbo3(q_rot, kv_cache.k_blocks_turbo3(layer_idx, t, kvh), nb);
                                scores[t] = dot * scale;
                                if (scores[t] > max_s) max_s = scores[t];
                            }
                        }

                        float sum = 0.0f;
                        for (uint32_t t = kv_start; t < causal_len; ++t) {
                            scores[t] = std::exp(scores[t] - max_s);
                            sum += scores[t];
                        }
                        const float inv_sum = 1.0f / sum;

                        float* out_h = attn_out + (static_cast<size_t>(m) * n_heads + h) * head_dim;
                        std::memset(out_h, 0, head_dim * sizeof(float));
                        for (uint32_t t = kv_start; t < causal_len; ++t) {
                            const float w = scores[t] * inv_sum;
                            const BlockTurbo3* vb = kv_cache.v_blocks_turbo3(layer_idx, t, kvh);
                            for (uint32_t b = 0; b < nb; ++b) {
                                const float32x4_t vd = vdupq_n_f32(w * fp16_to_fp32(vb[b].d));
                                const uint8_t* qs = vb[b].qs;
                                float* dst_b = out_h + b * QK_TURBO3;
                                for (uint32_t g = 0; g < 4; ++g) {
                                    const uint32_t u24 = static_cast<uint32_t>(qs[g * 3]) |
                                                         (static_cast<uint32_t>(qs[g * 3 + 1]) << 8) |
                                                         (static_cast<uint32_t>(qs[g * 3 + 2]) << 16);
                                    const float c0[4] = {
                                        kTurbo3Centroids[u24 & 7u], kTurbo3Centroids[(u24 >> 3) & 7u],
                                        kTurbo3Centroids[(u24 >> 6) & 7u], kTurbo3Centroids[(u24 >> 9) & 7u]
                                    };
                                    const float c1[4] = {
                                        kTurbo3Centroids[(u24 >> 12) & 7u], kTurbo3Centroids[(u24 >> 15) & 7u],
                                        kTurbo3Centroids[(u24 >> 18) & 7u], kTurbo3Centroids[(u24 >> 21) & 7u]
                                    };
                                    vst1q_f32(dst_b + g * 8 + 0, vfmaq_f32(vld1q_f32(dst_b + g * 8 + 0), vld1q_f32(c0), vd));
                                    vst1q_f32(dst_b + g * 8 + 4, vfmaq_f32(vld1q_f32(dst_b + g * 8 + 4), vld1q_f32(c1), vd));
                                }
                            }
                        }
                        turbo3_rht_inverse_inplace(out_h, head_dim);
                    }
                }
                return;
            }
        }

        BlockQ8_0* q_q8 = scratch.alloc_array<BlockQ8_0>(nb);
        float* q_d = scratch.alloc_array<float>(nb);

        if (scores && q_q8 && q_d) {
            const bool is_q4 = kv_cache.is_q4_kv();
            const bool is_k8v3 = kv_cache.is_k8v3_kv();
            const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
            const int8x16_t off_m8 = vdupq_n_s8(-8);
            for (uint32_t m = 0; m < batch_m; ++m) {
                const uint32_t causal_len = start_pos + m + 1;
                const uint32_t kv_start = (attn_sliding_window_ > 0 && causal_len > attn_sliding_window_)
                    ? (causal_len - attn_sliding_window_) : 0u;
                for (uint32_t h = 0; h < n_heads; ++h) {
                    const uint32_t kvh = h / group_ratio;
                    const float* qh = q + (static_cast<size_t>(m) * n_heads + h) * head_dim;
                    quantize_row_q8_0_neon(qh, q_q8, q_d, head_dim);

                    float max_s = -1e30f;
                    if (is_q4) {
                        for (uint32_t t = kv_start; t < causal_len; ++t) {
                            const float dot = use_dotprod_
                                ? dot_q4_0_q8_0_1r_dp(kv_cache.k_blocks_q4(layer_idx, t, kvh), q_q8, q_d, nb)
                                : dot_q4_0_q8_0_neon(kv_cache.k_blocks_q4(layer_idx, t, kvh), q_q8, q_d, nb);
                            scores[t] = dot * scale;
                            if (scores[t] > max_s) max_s = scores[t];
                        }
                    } else {
                        for (uint32_t t = kv_start; t < causal_len; ++t) {
                            const float dot = use_dotprod_
                                ? dot_q8_0_q8_0_1r_dp(kv_cache.k_blocks(layer_idx, t, kvh), q_q8, q_d, nb)
                                : dot_q8_0_q8_0_neon(kv_cache.k_blocks(layer_idx, t, kvh), q_q8, q_d, nb);
                            scores[t] = dot * scale;
                            if (scores[t] > max_s) max_s = scores[t];
                        }
                    }

                    float sum = 0.0f;
                    for (uint32_t t = kv_start; t < causal_len; ++t) {
                        scores[t] = std::exp(scores[t] - max_s);
                        sum += scores[t];
                    }
                    const float inv_sum = 1.0f / sum;

                    float* out_h = attn_out + (static_cast<size_t>(m) * n_heads + h) * head_dim;
                    std::memset(out_h, 0, head_dim * sizeof(float));
                    if (is_k8v3) {
                        for (uint32_t t = kv_start; t < causal_len; ++t) {
                            const float w = scores[t] * inv_sum;
                            const BlockTurbo3* vb = kv_cache.v_blocks_turbo3(layer_idx, t, kvh);
                            for (uint32_t b = 0; b < nb; ++b) {
                                const float32x4_t vd = vdupq_n_f32(w * fp16_to_fp32(vb[b].d));
                                const uint8_t* qs = vb[b].qs;
                                float* dst_b = out_h + b * QK_TURBO3;
                                for (uint32_t g = 0; g < 4; ++g) {
                                    const uint32_t u24 = static_cast<uint32_t>(qs[g * 3]) |
                                                         (static_cast<uint32_t>(qs[g * 3 + 1]) << 8) |
                                                         (static_cast<uint32_t>(qs[g * 3 + 2]) << 16);
                                    const float c0[4] = {
                                        kTurbo3Centroids[u24 & 7u], kTurbo3Centroids[(u24 >> 3) & 7u],
                                        kTurbo3Centroids[(u24 >> 6) & 7u], kTurbo3Centroids[(u24 >> 9) & 7u]
                                    };
                                    const float c1[4] = {
                                        kTurbo3Centroids[(u24 >> 12) & 7u], kTurbo3Centroids[(u24 >> 15) & 7u],
                                        kTurbo3Centroids[(u24 >> 18) & 7u], kTurbo3Centroids[(u24 >> 21) & 7u]
                                    };
                                    vst1q_f32(dst_b + g * 8 + 0, vfmaq_f32(vld1q_f32(dst_b + g * 8 + 0), vld1q_f32(c0), vd));
                                    vst1q_f32(dst_b + g * 8 + 4, vfmaq_f32(vld1q_f32(dst_b + g * 8 + 4), vld1q_f32(c1), vd));
                                }
                            }
                        }
                        turbo3_rht_inverse_inplace(out_h, head_dim);
                    } else if (is_q4) {
                        for (uint32_t t = kv_start; t < causal_len; ++t) {
                            const float32x4_t vw = vdupq_n_f32(scores[t] * inv_sum);
                            const BlockQ4_0* vb = kv_cache.v_blocks_q4(layer_idx, t, kvh);
                            for (uint32_t b = 0; b < nb; ++b) {
                                const float32x4_t vd = vmulq_f32(vw, vdupq_n_f32(fp16_to_fp32(vb[b].d)));
                                const uint8x16_t packed = vld1q_u8(vb[b].qs);
                                const int8x16_t vlo = vaddq_s8(vreinterpretq_s8_u8(vandq_u8(packed, mask_lo)), off_m8);
                                const int8x16_t vhi = vaddq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), off_m8);
                                float* dst_b = out_h + b * QK4_0;
                                const int16x8_t lo0 = vmovl_s8(vget_low_s8(vlo));
                                const int16x8_t lo1 = vmovl_s8(vget_high_s8(vlo));
                                const int16x8_t hi0 = vmovl_s8(vget_low_s8(vhi));
                                const int16x8_t hi1 = vmovl_s8(vget_high_s8(vhi));
                                vst1q_f32(dst_b + 0,  vfmaq_f32(vld1q_f32(dst_b + 0),  vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo0))),  vd));
                                vst1q_f32(dst_b + 4,  vfmaq_f32(vld1q_f32(dst_b + 4),  vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo0))), vd));
                                vst1q_f32(dst_b + 8,  vfmaq_f32(vld1q_f32(dst_b + 8),  vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo1))),  vd));
                                vst1q_f32(dst_b + 12, vfmaq_f32(vld1q_f32(dst_b + 12), vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo1))), vd));
                                vst1q_f32(dst_b + 16, vfmaq_f32(vld1q_f32(dst_b + 16), vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi0))),  vd));
                                vst1q_f32(dst_b + 20, vfmaq_f32(vld1q_f32(dst_b + 20), vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi0))), vd));
                                vst1q_f32(dst_b + 24, vfmaq_f32(vld1q_f32(dst_b + 24), vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi1))),  vd));
                                vst1q_f32(dst_b + 28, vfmaq_f32(vld1q_f32(dst_b + 28), vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi1))), vd));
                            }
                        }
                    } else {
                        for (uint32_t t = kv_start; t < causal_len; ++t) {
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
            }
            return;
        }
#endif
        ref_->set_attention_sliding_window(attn_sliding_window_);
        ref_->set_attention_skip_kv_write(attn_skip_kv_write_);
        ref_->gqa_attention_q8kv(layer_idx, q, k_new, v_new, attn_out, batch_m, start_pos, n_heads, n_kv_heads, head_dim, scale, kv_cache, scratch);
        ref_->set_attention_skip_kv_write(false);
        ref_->set_attention_sliding_window(0u);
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
    bool use_bf16_fp16_ = false;
    PersistentSpinPool pool_;
    std::unique_ptr<ComputeBackend> ref_;
};

std::unique_ptr<ComputeBackend> create_arm_neon_cpu_backend(uint32_t num_threads) {
    return std::make_unique<ArmNeonCpuBackend>(num_threads);
}

} // namespace pocketrt
