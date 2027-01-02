#pragma once

#include "model_runtime.hpp"

#include <chrono>
#include <cstring>

#if defined(__aarch64__) || defined(_M_ARM64)
#  include <arm_neon.h>
#endif

namespace pocketrt {

using Clock = std::chrono::steady_clock;

inline double elapsed_ms(Clock::time_point t0, Clock::time_point t1) noexcept {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

inline constexpr uint32_t kVisualTokenSentinel = UINT32_MAX;

uint32_t build_minicpmv47_canvas_positions(
    const VisualCanvasInfo& canvas,
    uint32_t pos_0,
    bool section_order_zyxt,
    std::vector<int32_t>& out_pos_4d
);

inline void read_tensor_row_to_f32(const TensorView& tv, uint32_t row_idx, uint32_t row_elems, float* dst) noexcept {
    const size_t row_bytes = tensor_row_bytes(tv.type, row_elems);
    const uint8_t* row_ptr = static_cast<const uint8_t*>(tv.data) + static_cast<size_t>(row_idx) * row_bytes;
    switch (tv.type) {
        case TensorType::F32:
            std::memcpy(dst, row_ptr, row_elems * sizeof(float));
            break;
        case TensorType::F16: {
            const auto* src = reinterpret_cast<const uint16_t*>(row_ptr);
            for (uint32_t i = 0; i < row_elems; ++i) dst[i] = fp16_to_fp32(src[i]);
            break;
        }
        case TensorType::BF16: {
            const auto* src = reinterpret_cast<const uint16_t*>(row_ptr);
            for (uint32_t i = 0; i < row_elems; ++i) dst[i] = bf16_to_fp32(src[i]);
            break;
        }
        case TensorType::Q8_0:
            dequantize_row_q8_0(reinterpret_cast<const BlockQ8_0*>(row_ptr), dst, row_elems);
            break;
        case TensorType::Q4_0:
            dequantize_row_q4_0(reinterpret_cast<const BlockQ4_0*>(row_ptr), dst, row_elems);
            break;
        case TensorType::Q4_1:
            dequantize_row_q4_1(reinterpret_cast<const BlockQ4_1*>(row_ptr), dst, row_elems);
            break;
        case TensorType::Q5_0:
            dequantize_row_q5_0(reinterpret_cast<const BlockQ5_0*>(row_ptr), dst, row_elems);
            break;
        case TensorType::Q5_1:
            dequantize_row_q5_1(reinterpret_cast<const BlockQ5_1*>(row_ptr), dst, row_elems);
            break;
        case TensorType::Q2_K:
            dequantize_row_q2_K(reinterpret_cast<const BlockQ2_K*>(row_ptr), dst, row_elems);
            break;
        case TensorType::Q3_K:
            dequantize_row_q3_K(reinterpret_cast<const BlockQ3_K*>(row_ptr), dst, row_elems);
            break;
        case TensorType::Q4_K:
            dequantize_row_q4_K(reinterpret_cast<const BlockQ4_K*>(row_ptr), dst, row_elems);
            break;
        case TensorType::Q5_K:
            dequantize_row_q5_K(reinterpret_cast<const BlockQ5_K*>(row_ptr), dst, row_elems);
            break;
        case TensorType::Q6_K:
            dequantize_row_q6_K(reinterpret_cast<const BlockQ6_K*>(row_ptr), dst, row_elems);
            break;
        case TensorType::IQ4_NL:
            dequantize_row_iq4_nl(reinterpret_cast<const BlockIQ4_NL*>(row_ptr), dst, row_elems);
            break;
        case TensorType::IQ4_XS:
            dequantize_row_iq4_xs(reinterpret_cast<const BlockIQ4_XS*>(row_ptr), dst, row_elems);
            break;
        case TensorType::I8: {
            const auto* src = reinterpret_cast<const int8_t*>(row_ptr);
            for (uint32_t i = 0; i < row_elems; ++i) dst[i] = static_cast<float>(src[i]);
            break;
        }
    }
}

inline void vec_add_scaled_inplace(float* dst, const float* src, float scale, size_t n) noexcept {
#if defined(__aarch64__) || defined(_M_ARM64)
    size_t i = 0;
    if (scale == 1.0f) {
        for (; i + 3 < n; i += 4) vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
        for (; i < n; ++i) dst[i] += src[i];
    } else {
        const float32x4_t vs = vdupq_n_f32(scale);
        for (; i + 3 < n; i += 4) vst1q_f32(dst + i, vfmaq_f32(vld1q_f32(dst + i), vld1q_f32(src + i), vs));
        for (; i < n; ++i) dst[i] += src[i] * scale;
    }
#else
    if (scale == 1.0f) {
        for (size_t i = 0; i < n; ++i) dst[i] += src[i];
    } else {
        for (size_t i = 0; i < n; ++i) dst[i] += src[i] * scale;
    }
#endif
}

inline void add_bias_rows_inplace(float* mat, uint32_t rows, uint32_t cols, const TensorView* bias) noexcept {
    if (!bias || bias->type != TensorType::F32) return;
    const auto* b = static_cast<const float*>(bias->data);
    for (uint32_t r = 0; r < rows; ++r) {
        vec_add_scaled_inplace(mat + static_cast<size_t>(r) * cols, b, 1.0f, cols);
    }
}

inline int round_half_to_even_i(double v) noexcept {
    const double fl = std::floor(v);
    const double diff = v - fl;
    if (diff > 0.5) return static_cast<int>(fl) + 1;
    if (diff < 0.5) return static_cast<int>(fl);
    const int lo = static_cast<int>(fl);
    return (lo % 2 == 0) ? lo : lo + 1;
}

} // namespace pocketrt
