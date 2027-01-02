#include "../../core/internal/backend_iface.hpp"
#include "../../core/runtime/memory_budget.hpp"
#include "../../core/runtime/lastkv_ops.hpp"

#include <cmath>
#include <cstring>
#include <algorithm>

namespace pocketrt {

namespace {

float dot_row_ref(TensorType w_type, const uint8_t* row_ptr, const float* x, uint32_t in_dim) noexcept {
    double acc = 0.0;
    switch (w_type) {
        case TensorType::F32: {
            const auto* w = reinterpret_cast<const float*>(row_ptr);
            for (uint32_t i = 0; i < in_dim; ++i) acc += static_cast<double>(w[i]) * x[i];
            break;
        }
        case TensorType::F16: {
            const auto* w = reinterpret_cast<const uint16_t*>(row_ptr);
            for (uint32_t i = 0; i < in_dim; ++i) acc += static_cast<double>(fp16_to_fp32(w[i])) * x[i];
            break;
        }
        case TensorType::BF16: {
            const auto* w = reinterpret_cast<const uint16_t*>(row_ptr);
            for (uint32_t i = 0; i < in_dim; ++i) acc += static_cast<double>(bf16_to_fp32(w[i])) * x[i];
            break;
        }
        case TensorType::I8: {
            const auto* w = reinterpret_cast<const int8_t*>(row_ptr);
            for (uint32_t i = 0; i < in_dim; ++i) acc += static_cast<double>(w[i]) * x[i];
            break;
        }
        case TensorType::Q8_0: {
            const auto* blks = reinterpret_cast<const BlockQ8_0*>(row_ptr);
            const uint32_t nb = in_dim / QK8_0;
            for (uint32_t b = 0; b < nb; ++b) {
                const float d = fp16_to_fp32(blks[b].d);
                float sub = 0.0f;
                for (uint32_t j = 0; j < QK8_0; ++j) {
                    sub += static_cast<float>(blks[b].qs[j]) * x[b * QK8_0 + j];
                }
                acc += static_cast<double>(d * sub);
            }
            break;
        }
        case TensorType::Q4_0: {
            const auto* blks = reinterpret_cast<const BlockQ4_0*>(row_ptr);
            const uint32_t nb = in_dim / QK4_0;
            for (uint32_t b = 0; b < nb; ++b) {
                const float d = fp16_to_fp32(blks[b].d);
                float sub = 0.0f;
                for (uint32_t j = 0; j < QK4_0 / 2; ++j) {
                    const int v0 = (blks[b].qs[j] & 0x0F) - 8;
                    const int v1 = (blks[b].qs[j] >> 4)   - 8;
                    sub += static_cast<float>(v0) * x[b * QK4_0 + j];
                    sub += static_cast<float>(v1) * x[b * QK4_0 + j + QK4_0 / 2];
                }
                acc += static_cast<double>(d * sub);
            }
            break;
        }
        case TensorType::Q4_1: {
            const auto* blks = reinterpret_cast<const BlockQ4_1*>(row_ptr);
            const uint32_t nb = in_dim / QK4_1;
            for (uint32_t b = 0; b < nb; ++b) {
                const float d = fp16_to_fp32(blks[b].d);
                const float m = fp16_to_fp32(blks[b].m);
                float sub_d = 0.0f, sub_x = 0.0f;
                for (uint32_t j = 0; j < QK4_1 / 2; ++j) {
                    const int v0 = (blks[b].qs[j] & 0x0F);
                    const int v1 = (blks[b].qs[j] >> 4);
                    const float x0 = x[b * QK4_1 + j];
                    const float x1 = x[b * QK4_1 + j + QK4_1 / 2];
                    sub_d += static_cast<float>(v0) * x0 + static_cast<float>(v1) * x1;
                    sub_x += x0 + x1;
                }
                acc += static_cast<double>(d * sub_d + m * sub_x);
            }
            break;
        }
        case TensorType::Q5_0: {
            const auto* blks = reinterpret_cast<const BlockQ5_0*>(row_ptr);
            const uint32_t nb = in_dim / QK5_0;
            for (uint32_t b = 0; b < nb; ++b) {
                const float d = fp16_to_fp32(blks[b].d);
                uint32_t qh = 0;
                std::memcpy(&qh, blks[b].qh, sizeof(qh));
                float sub = 0.0f;
                for (uint32_t j = 0; j < QK5_0 / 2; ++j) {
                    const uint8_t xh0 = static_cast<uint8_t>(((qh >> (j +  0)) << 4) & 0x10u);
                    const uint8_t xh1 = static_cast<uint8_t>(((qh >> (j + 12))     ) & 0x10u);
                    const int32_t v0  = static_cast<int32_t>((blks[b].qs[j] & 0x0Fu) | xh0) - 16;
                    const int32_t v1  = static_cast<int32_t>((blks[b].qs[j] >> 4)    | xh1) - 16;
                    sub += static_cast<float>(v0) * x[b * QK5_0 + j];
                    sub += static_cast<float>(v1) * x[b * QK5_0 + j + QK5_0 / 2];
                }
                acc += static_cast<double>(d * sub);
            }
            break;
        }
        case TensorType::Q5_1: {
            const auto* blks = reinterpret_cast<const BlockQ5_1*>(row_ptr);
            const uint32_t nb = in_dim / QK5_1;
            for (uint32_t b = 0; b < nb; ++b) {
                const float d = fp16_to_fp32(blks[b].d);
                const float m = fp16_to_fp32(blks[b].m);
                uint32_t qh = 0;
                std::memcpy(&qh, blks[b].qh, sizeof(qh));
                float sub_d = 0.0f, sub_x = 0.0f;
                for (uint32_t j = 0; j < QK5_1 / 2; ++j) {
                    const uint8_t xh0 = static_cast<uint8_t>(((qh >> (j +  0)) << 4) & 0x10u);
                    const uint8_t xh1 = static_cast<uint8_t>(((qh >> (j + 12))     ) & 0x10u);
                    const uint8_t v0  = static_cast<uint8_t>((blks[b].qs[j] & 0x0Fu) | xh0);
                    const uint8_t v1  = static_cast<uint8_t>((blks[b].qs[j] >> 4)    | xh1);
                    const float x0 = x[b * QK5_1 + j];
                    const float x1 = x[b * QK5_1 + j + QK5_1 / 2];
                    sub_d += static_cast<float>(v0) * x0 + static_cast<float>(v1) * x1;
                    sub_x += x0 + x1;
                }
                acc += static_cast<double>(d * sub_d + m * sub_x);
            }
            break;
        }
        case TensorType::Q2_K: {
            const auto* blks = reinterpret_cast<const BlockQ2_K*>(row_ptr);
            const uint32_t nb = in_dim / QK_K;
            float tmp[QK_K];
            for (uint32_t b = 0; b < nb; ++b) {
                dequantize_row_q2_K(blks + b, tmp, QK_K);
                for (uint32_t j = 0; j < QK_K; ++j) acc += static_cast<double>(tmp[j]) * x[b * QK_K + j];
            }
            break;
        }
        case TensorType::Q3_K: {
            const auto* blks = reinterpret_cast<const BlockQ3_K*>(row_ptr);
            const uint32_t nb = in_dim / QK_K;
            float tmp[QK_K];
            for (uint32_t b = 0; b < nb; ++b) {
                dequantize_row_q3_K(blks + b, tmp, QK_K);
                for (uint32_t j = 0; j < QK_K; ++j) acc += static_cast<double>(tmp[j]) * x[b * QK_K + j];
            }
            break;
        }
        case TensorType::Q5_K: {
            const auto* blks = reinterpret_cast<const BlockQ5_K*>(row_ptr);
            const uint32_t nb = in_dim / QK_K;
            float tmp[QK_K];
            for (uint32_t b = 0; b < nb; ++b) {
                dequantize_row_q5_K(blks + b, tmp, QK_K);
                for (uint32_t j = 0; j < QK_K; ++j) acc += static_cast<double>(tmp[j]) * x[b * QK_K + j];
            }
            break;
        }
        case TensorType::Q6_K: {
            const auto* blks = reinterpret_cast<const BlockQ6_K*>(row_ptr);
            const uint32_t nb = in_dim / QK_K;
            float tmp[QK_K];
            for (uint32_t b = 0; b < nb; ++b) {
                dequantize_row_q6_K(blks + b, tmp, QK_K);
                for (uint32_t j = 0; j < QK_K; ++j) acc += static_cast<double>(tmp[j]) * x[b * QK_K + j];
            }
            break;
        }
        case TensorType::IQ4_NL: {
            const auto* blks = reinterpret_cast<const BlockIQ4_NL*>(row_ptr);
            const uint32_t nb = in_dim / QK4_0;
            float tmp[QK4_0];
            for (uint32_t b = 0; b < nb; ++b) {
                dequantize_row_iq4_nl(blks + b, tmp, QK4_0);
                for (uint32_t j = 0; j < QK4_0; ++j) acc += static_cast<double>(tmp[j]) * x[b * QK4_0 + j];
            }
            break;
        }
        case TensorType::IQ4_XS: {
            const auto* blks = reinterpret_cast<const BlockIQ4_XS*>(row_ptr);
            const uint32_t nb = in_dim / QK_K;
            float tmp[QK_K];
            for (uint32_t b = 0; b < nb; ++b) {
                dequantize_row_iq4_xs(blks + b, tmp, QK_K);
                for (uint32_t j = 0; j < QK_K; ++j) acc += static_cast<double>(tmp[j]) * x[b * QK_K + j];
            }
            break;
        }
        case TensorType::Q4_K: {
            const auto* blks = reinterpret_cast<const BlockQ4_K*>(row_ptr);
            const uint32_t nb = in_dim / QK_K;
            for (uint32_t b = 0; b < nb; ++b) {
                const float d = fp16_to_fp32(blks[b].d);
                const float dmin = fp16_to_fp32(blks[b].dmin);
                const uint8_t* q = blks[b].qs;
                const float* xb = x + b * QK_K;
                int is = 0;
                for (int j = 0; j < static_cast<int>(QK_K); j += 64) {
                    uint8_t sc0, m0, sc1, m1;
                    unpack_q4_k_scale_min(is + 0, blks[b].scales, sc0, m0);
                    unpack_q4_k_scale_min(is + 1, blks[b].scales, sc1, m1);
                    const float d1 = d * sc0, m1f = dmin * m0;
                    const float d2 = d * sc1, m2f = dmin * m1;
                    for (int l = 0; l < 32; ++l) {
                        acc += static_cast<double>(d1 * static_cast<float>(q[l] & 0x0F) - m1f) * xb[j + l];
                    }
                    for (int l = 0; l < 32; ++l) {
                        acc += static_cast<double>(d2 * static_cast<float>(q[l] >> 4) - m2f) * xb[j + 32 + l];
                    }
                    q += 32;
                    is += 2;
                }
            }
            break;
        }
    }
    return static_cast<float>(acc);
}

void sample_pixel_rgb01(const prt_image_view_t& src, uint32_t sx, uint32_t sy, float out_rgb[3]) noexcept {
    sx = std::min(sx, src.width - 1);
    sy = std::min(sy, src.height - 1);
    if (src.format == PRT_PIXEL_NV12) {
        const uint32_t y_stride = src.stride_bytes > 0 ? src.stride_bytes : src.width;
        const uint32_t uv_stride = src.plane1_stride_bytes > 0 ? src.plane1_stride_bytes : src.width;
        const float y = static_cast<float>(src.plane0_data[static_cast<size_t>(sy) * y_stride + sx]);
        const uint32_t uv_x = sx & ~1u;
        const uint32_t uv_y = sy / 2u;
        const float u = src.plane1_data
            ? static_cast<float>(src.plane1_data[static_cast<size_t>(uv_y) * uv_stride + uv_x]) - 128.0f
            : 0.0f;
        const float v = src.plane1_data
            ? static_cast<float>(src.plane1_data[static_cast<size_t>(uv_y) * uv_stride + uv_x + 1]) - 128.0f
            : 0.0f;
        out_rgb[0] = std::clamp((y + 1.402f * v) / 255.0f, 0.0f, 1.0f);
        out_rgb[1] = std::clamp((y - 0.344136f * u - 0.714136f * v) / 255.0f, 0.0f, 1.0f);
        out_rgb[2] = std::clamp((y + 1.772f * u) / 255.0f, 0.0f, 1.0f);
    } else if (src.format == PRT_PIXEL_BGRA8888) {
        const uint32_t stride = src.stride_bytes > 0 ? src.stride_bytes : src.width * 4u;
        const uint8_t* p = src.plane0_data + static_cast<size_t>(sy) * stride + sx * 4u;
        out_rgb[0] = p[2] / 255.0f;
        out_rgb[1] = p[1] / 255.0f;
        out_rgb[2] = p[0] / 255.0f;
    } else if (src.format == PRT_PIXEL_RGB888) {
        const uint32_t stride = src.stride_bytes > 0 ? src.stride_bytes : src.width * 3u;
        const uint8_t* p = src.plane0_data + static_cast<size_t>(sy) * stride + sx * 3u;
        out_rgb[0] = p[0] / 255.0f;
        out_rgb[1] = p[1] / 255.0f;
        out_rgb[2] = p[2] / 255.0f;
    } else {
        const uint32_t stride = src.stride_bytes > 0 ? src.stride_bytes : src.width * 4u;
        const uint8_t* p = src.plane0_data + static_cast<size_t>(sy) * stride + sx * 4u;
        out_rgb[0] = p[0] / 255.0f;
        out_rgb[1] = p[1] / 255.0f;
        out_rgb[2] = p[2] / 255.0f;
    }
}

} // namespace

class CpuRefBackend final : public ComputeBackend {
public:
    prt_backend_type_t type() const noexcept override { return PRT_BACKEND_CPU_REF; }
    const char* name() const noexcept override { return "CPU-FP32-Reference-Oracle"; }

    void matvec(
        TensorType w_type,
        const void* w_data,
        const float* x,
        float* y,
        uint32_t out_dim,
        uint32_t in_dim,
        StaticArena&
    ) override {
        const size_t row_bytes = tensor_row_bytes(w_type, in_dim);
        const auto* base = static_cast<const uint8_t*>(w_data);
        for (uint32_t r = 0; r < out_dim; ++r) {
            y[r] = dot_row_ref(w_type, base + static_cast<size_t>(r) * row_bytes, x, in_dim);
        }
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
        for (uint32_t m = 0; m < batch_m; ++m) {
            const float* xm = x + static_cast<size_t>(m) * dim;
            float* ym = y + static_cast<size_t>(m) * dim;
            double ss = 0.0;
            for (uint32_t i = 0; i < dim; ++i) ss += static_cast<double>(xm[i]) * xm[i];
            const float inv_rms = 1.0f / std::sqrt(static_cast<float>(ss / dim) + eps);
            for (uint32_t i = 0; i < dim; ++i) ym[i] = xm[i] * inv_rms * weight[i];
        }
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
        for (uint32_t m = 0; m < batch_m; ++m) {
            const float* xm = x + static_cast<size_t>(m) * dim;
            float* ym = y + static_cast<size_t>(m) * dim;
            double sum = 0.0;
            for (uint32_t i = 0; i < dim; ++i) sum += xm[i];
            const float mean = static_cast<float>(sum / dim);
            double var = 0.0;
            for (uint32_t i = 0; i < dim; ++i) {
                const double d = xm[i] - mean;
                var += d * d;
            }
            const float inv_std = 1.0f / std::sqrt(static_cast<float>(var / dim) + eps);
            for (uint32_t i = 0; i < dim; ++i) {
                ym[i] = (xm[i] - mean) * inv_std * weight[i] + (bias ? bias[i] : 0.0f);
            }
        }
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
        const uint32_t rdims = (rope_dims > 0 && rope_dims <= head_dim) ? (rope_dims & ~1u) : head_dim;
        const uint32_t half = rdims / 2;
        for (uint32_t m = 0; m < batch_m; ++m) {
            const float pos = static_cast<float>(pos_ids[m]);
            for (uint32_t h = 0; h < num_heads; ++h) {
                float* vec = qk + (static_cast<size_t>(m) * num_heads + h) * head_dim;
                for (uint32_t i = 0; i < half; ++i) {
                    const float freq = rope_inv_freq(i, rdims, rope_theta,
                                                     rope_scaling_type, rope_scaling_factor, rope_orig_ctx);
                    const float angle = pos * freq;
                    const float c = std::cos(angle);
                    const float s = std::sin(angle);
                    const uint32_t idx0 = neox_style ? i : (2 * i);
                    const uint32_t idx1 = neox_style ? (i + half) : (2 * i + 1);
                    const float v0 = vec[idx0];
                    const float v1 = vec[idx1];
                    vec[idx0] = v0 * c - v1 * s;
                    vec[idx1] = v0 * s + v1 * c;
                }
            }
        }
    }

    void swiglu(const float* gate, const float* up, float* out, uint32_t n) override {
        for (uint32_t i = 0; i < n; ++i) {
            const float g = gate[i];
            const float silu = g / (1.0f + std::exp(-g));
            out[i] = silu * up[i];
        }
    }

    void gelu_inplace(float* x, uint32_t n) override {
        constexpr float kSqrt2OverPi = 0.7978845608f;
        for (uint32_t i = 0; i < n; ++i) {
            const float v = x[i];
            x[i] = 0.5f * v * (1.0f + std::tanh(kSqrt2OverPi * (v + 0.044715f * v * v * v)));
        }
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
                scale, kv_cache, scratch, false
            );
            return;
        }
        if (!attn_skip_kv_write_) {
            kv_cache.write_kv_batch(layer_idx, start_pos, batch_m, k_new, v_new);
        }

        StaticArena::Scope scope(scratch);
        const uint32_t max_seq = start_pos + batch_m;
        float* scores = scratch.alloc_array<float>(max_seq);
        float* kv_tmp = scratch.alloc_array<float>(head_dim);
        const bool is_turbo3 = kv_cache.is_turbo3_kv();
        const bool is_k8v3 = kv_cache.is_k8v3_kv();
        const bool is_q4 = kv_cache.is_q4_kv();
        const bool v_turbo3 = is_turbo3 || is_k8v3;
        float* q_rot = is_turbo3 ? scratch.alloc_array<float>(head_dim) : nullptr;
        const uint32_t group_ratio = n_heads / n_kv_heads;

        for (uint32_t m = 0; m < batch_m; ++m) {
            const uint32_t causal_len = start_pos + m + 1;
            const uint32_t kv_start = (attn_sliding_window_ > 0 && causal_len > attn_sliding_window_)
                ? (causal_len - attn_sliding_window_) : 0u;
            for (uint32_t h = 0; h < n_heads; ++h) {
                const uint32_t kvh = h / group_ratio;
                const float* qh = q + (static_cast<size_t>(m) * n_heads + h) * head_dim;
                if (is_turbo3 && q_rot) {
                    std::memcpy(q_rot, qh, head_dim * sizeof(float));
                    turbo3_rht_forward_inplace(q_rot, head_dim);
                    qh = q_rot;
                }
                float max_s = -1e30f;

                for (uint32_t t = kv_start; t < causal_len; ++t) {
                    if (is_turbo3)  dequantize_row_turbo3(kv_cache.k_blocks_turbo3(layer_idx, t, kvh), kv_tmp, head_dim);
                    else if (is_q4) dequantize_row_q4_0(kv_cache.k_blocks_q4(layer_idx, t, kvh), kv_tmp, head_dim);
                    else            dequantize_row_q8_0(kv_cache.k_blocks(layer_idx, t, kvh), kv_tmp, head_dim);
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < head_dim; ++d) dot += qh[d] * kv_tmp[d];
                    scores[t] = dot * scale;
                    if (scores[t] > max_s) max_s = scores[t];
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
                    if (v_turbo3)   dequantize_row_turbo3(kv_cache.v_blocks_turbo3(layer_idx, t, kvh), kv_tmp, head_dim);
                    else if (is_q4) dequantize_row_q4_0(kv_cache.v_blocks_q4(layer_idx, t, kvh), kv_tmp, head_dim);
                    else            dequantize_row_q8_0(kv_cache.v_blocks(layer_idx, t, kvh), kv_tmp, head_dim);
                    for (uint32_t d = 0; d < head_dim; ++d) out_h[d] += w * kv_tmp[d];
                }
                if (v_turbo3) {
                    turbo3_rht_inverse_inplace(out_h, head_dim);
                }
            }
        }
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
        const size_t plane = static_cast<size_t>(target_w) * target_h;
        float* r_plane = out_chw_rgb;
        float* g_plane = out_chw_rgb + plane;
        float* b_plane = out_chw_rgb + 2 * plane;

        for (uint32_t ty = 0; ty < target_h; ++ty) {
            const float fy = ((static_cast<float>(ty) + 0.5f) * static_cast<float>(src.height) / static_cast<float>(target_h)) - 0.5f;
            const int y0 = std::clamp(static_cast<int>(std::floor(fy)), 0, static_cast<int>(src.height) - 1);
            const int y1 = std::min(y0 + 1, static_cast<int>(src.height) - 1);
            const float wy = std::clamp(fy - static_cast<float>(y0), 0.0f, 1.0f);

            for (uint32_t tx = 0; tx < target_w; ++tx) {
                const float fx = ((static_cast<float>(tx) + 0.5f) * static_cast<float>(src.width) / static_cast<float>(target_w)) - 0.5f;
                const int x0 = std::clamp(static_cast<int>(std::floor(fx)), 0, static_cast<int>(src.width) - 1);
                const int x1 = std::min(x0 + 1, static_cast<int>(src.width) - 1);
                const float wx = std::clamp(fx - static_cast<float>(x0), 0.0f, 1.0f);

                float c00[3], c10[3], c01[3], c11[3];
                sample_pixel_rgb01(src, static_cast<uint32_t>(x0), static_cast<uint32_t>(y0), c00);
                sample_pixel_rgb01(src, static_cast<uint32_t>(x1), static_cast<uint32_t>(y0), c10);
                sample_pixel_rgb01(src, static_cast<uint32_t>(x0), static_cast<uint32_t>(y1), c01);
                sample_pixel_rgb01(src, static_cast<uint32_t>(x1), static_cast<uint32_t>(y1), c11);

                const size_t idx = static_cast<size_t>(ty) * target_w + tx;
                for (int c = 0; c < 3; ++c) {
                    const float top = c00[c] * (1.0f - wx) + c10[c] * wx;
                    const float bot = c01[c] * (1.0f - wx) + c11[c] * wx;
                    const float val = top * (1.0f - wy) + bot * wy;
                    out_chw_rgb[c * plane + idx] = (val - mean_rgb[c]) * inv_std_rgb[c];
                }
            }
        }

        if (out_patch_hashes && patch_size > 0) {
            const uint32_t gx = target_w / patch_size;
            const uint32_t gy = target_h / patch_size;
            for (uint32_t py = 0; py < gy; ++py) {
                for (uint32_t px = 0; px < gx; ++px) {
                    // Average mean RGB over patch before 5-bit quantization so 1e-5 GPU/CPU float rounding never flips bin boundaries!
                    float sr = 0.0f, sg = 0.0f, sb = 0.0f;
                    uint32_t cnt = 0;
                    uint64_t h = 14695981039346656037ULL;
                    for (uint32_t dy = 0; dy < patch_size; dy += 7) {
                        for (uint32_t dx = 0; dx < patch_size; dx += 7) {
                            float mr = 0.0f, mg = 0.0f, mb = 0.0f;
                            for (uint32_t sy = 0; sy < 4 && (dy + sy) < patch_size; ++sy) {
                                for (uint32_t sx = 0; sx < 4 && (dx + sx) < patch_size; ++sx) {
                                    const size_t idx = static_cast<size_t>(py * patch_size + dy + sy) * target_w + (px * patch_size + dx + sx);
                                    mr += r_plane[idx];
                                    mg += g_plane[idx];
                                    mb += b_plane[idx];
                                }
                            }
                            const uint8_t qr = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround((mr * 0.0625f + 2.0f) * 8.0f)), 0, 31));
                            const uint8_t qg = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround((mg * 0.0625f + 2.0f) * 8.0f)), 0, 31));
                            const uint8_t qb = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround((mb * 0.0625f + 2.0f) * 8.0f)), 0, 31));
                            h = (h ^ qr) * 1099511628211ULL;
                            h = (h ^ qg) * 1099511628211ULL;
                            h = (h ^ qb) * 1099511628211ULL;
                            sr += mr; sg += mg; sb += mb; ++cnt;
                        }
                    }
                    (void)sr; (void)sg; (void)sb; (void)cnt;
                    out_patch_hashes[py * gx + px] = h;
                }
            }
        }
    }
};

std::unique_ptr<ComputeBackend> create_cpu_ref_backend() {
    return std::make_unique<CpuRefBackend>();
}

void ComputeBackend::vit_bidirectional_attn(
    const float* q,
    const float* k,
    const float* v,
    float* out,
    uint32_t n_tok,
    uint32_t n_heads,
    uint32_t head_dim,
    float scale,
    StaticArena& scratch
) {
    StaticArena::Scope scope(scratch);
    const uint32_t hidden = n_heads * head_dim;
    float* scores = scratch.alloc_array<float>(n_tok);
    if (!scores) return;
    for (uint32_t h = 0; h < n_heads; ++h) {
        const uint32_t h_off = h * head_dim;
        for (uint32_t i = 0; i < n_tok; ++i) {
            const float* qi = q + static_cast<size_t>(i) * hidden + h_off;
            float max_s = -1e30f;
            for (uint32_t j = 0; j < n_tok; ++j) {
                const float* kj = k + static_cast<size_t>(j) * hidden + h_off;
                float dot = 0.0f;
                for (uint32_t d = 0; d < head_dim; ++d) dot += qi[d] * kj[d];
                scores[j] = dot * scale;
                if (scores[j] > max_s) max_s = scores[j];
            }
            float sum = 0.0f;
            for (uint32_t j = 0; j < n_tok; ++j) {
                scores[j] = std::exp(scores[j] - max_s);
                sum += scores[j];
            }
            const float inv_sum = 1.0f / sum;
            float* oi = out + static_cast<size_t>(i) * hidden + h_off;
            std::memset(oi, 0, head_dim * sizeof(float));
            for (uint32_t j = 0; j < n_tok; ++j) {
                const float w = scores[j] * inv_sum;
                const float* vj = v + static_cast<size_t>(j) * hidden + h_off;
                for (uint32_t d = 0; d < head_dim; ++d) oi[d] += w * vj[d];
            }
        }
    }
}

} // namespace pocketrt
