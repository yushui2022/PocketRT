#pragma once

#include "memory_budget.hpp"
#include "../../backends/kleidiai_cpu/kleidiai_cpu_dotprod.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

#if defined(__aarch64__) || defined(_M_ARM64)
#  include <arm_neon.h>
#endif

namespace pocketrt {

// ── Exact Online-Softmax Natural-Log LSE Merge (`lastkv.ops.lse_merge`) ─────
// Combines two disjoint attention zones (O1, LSE1) and (O2, LSE2) with zero
// double-counting and full -inf empty-zone guards (0 NaNs, 0 heap allocations).
inline void merge_lse_2way(
    const float* o1,
    float lse1,
    const float* o2,
    float lse2,
    float* out,
    uint32_t dim,
    float* out_lse = nullptr
) noexcept {
    const bool f1 = std::isfinite(lse1);
    const bool f2 = std::isfinite(lse2);
    if (!f1 && !f2) {
        std::memset(out, 0, static_cast<size_t>(dim) * sizeof(float));
        if (out_lse) *out_lse = -std::numeric_limits<float>::infinity();
        return;
    }
    if (!f2) {
        if (out != o1) std::memcpy(out, o1, static_cast<size_t>(dim) * sizeof(float));
        if (out_lse) *out_lse = lse1;
        return;
    }
    if (!f1) {
        if (out != o2) std::memcpy(out, o2, static_cast<size_t>(dim) * sizeof(float));
        if (out_lse) *out_lse = lse2;
        return;
    }

    const float m = std::max(lse1, lse2);
    const float w1 = std::exp(lse1 - m);
    const float w2 = std::exp(lse2 - m);
    const float denom = std::max(w1 + w2, 1e-30f);
    const float inv_d = 1.0f / denom;
    const float a1 = w1 * inv_d;
    const float a2 = w2 * inv_d;
    if (out_lse) *out_lse = m + std::log(denom);

#if defined(__aarch64__) || defined(_M_ARM64)
    const float32x4_t va1 = vdupq_n_f32(a1);
    const float32x4_t va2 = vdupq_n_f32(a2);
    uint32_t i = 0;
    for (; i + 3u < dim; i += 4u) {
        const float32x4_t v1 = vld1q_f32(o1 + i);
        const float32x4_t v2 = vld1q_f32(o2 + i);
        vst1q_f32(out + i, vfmaq_f32(vmulq_f32(v1, va1), v2, va2));
    }
    for (; i < dim; ++i) out[i] = a1 * o1[i] + a2 * o2[i];
#else
    for (uint32_t i = 0; i < dim; ++i) {
        out[i] = a1 * o1[i] + a2 * o2[i];
    }
#endif
}

// Combines three disjoint attention zones (e.g. Sink/Pinned + Recent Ring + Far Donor/Pool)
// in a single numerically stable pass.
inline void merge_lse_3way(
    const float* o1,
    float lse1,
    const float* o2,
    float lse2,
    const float* o3,
    float lse3,
    float* out,
    uint32_t dim,
    float* out_lse = nullptr
) noexcept {
    const bool f1 = std::isfinite(lse1);
    const bool f2 = std::isfinite(lse2);
    const bool f3 = std::isfinite(lse3);
    if (!f1 && !f2 && !f3) {
        std::memset(out, 0, static_cast<size_t>(dim) * sizeof(float));
        if (out_lse) *out_lse = -std::numeric_limits<float>::infinity();
        return;
    }
    float m = -std::numeric_limits<float>::infinity();
    if (f1) m = std::max(m, lse1);
    if (f2) m = std::max(m, lse2);
    if (f3) m = std::max(m, lse3);
    const float w1 = f1 ? std::exp(lse1 - m) : 0.0f;
    const float w2 = f2 ? std::exp(lse2 - m) : 0.0f;
    const float w3 = f3 ? std::exp(lse3 - m) : 0.0f;
    const float denom = std::max(w1 + w2 + w3, 1e-30f);
    const float inv_d = 1.0f / denom;
    const float a1 = w1 * inv_d;
    const float a2 = w2 * inv_d;
    const float a3 = w3 * inv_d;
    if (out_lse) *out_lse = m + std::log(denom);

#if defined(__aarch64__) || defined(_M_ARM64)
    const float32x4_t va1 = vdupq_n_f32(a1);
    const float32x4_t va2 = vdupq_n_f32(a2);
    const float32x4_t va3 = vdupq_n_f32(a3);
    uint32_t i = 0;
    for (; i + 3u < dim; i += 4u) {
        float32x4_t acc = vdupq_n_f32(0.0f);
        if (f1) acc = vfmaq_f32(acc, vld1q_f32(o1 + i), va1);
        if (f2) acc = vfmaq_f32(acc, vld1q_f32(o2 + i), va2);
        if (f3) acc = vfmaq_f32(acc, vld1q_f32(o3 + i), va3);
        vst1q_f32(out + i, acc);
    }
    for (; i < dim; ++i) {
        float acc = 0.0f;
        if (f1) acc += a1 * o1[i];
        if (f2) acc += a2 * o2[i];
        if (f3) acc += a3 * o3[i];
        out[i] = acc;
    }
#else
    for (uint32_t i = 0; i < dim; ++i) {
        float acc = 0.0f;
        if (f1) acc += a1 * o1[i];
        if (f2) acc += a2 * o2[i];
        if (f3) acc += a3 * o3[i];
        out[i] = acc;
    }
#endif
}

inline float dot_fp32_fp16_row(const float* __restrict q, const uint16_t* __restrict k_f16, uint32_t dim) noexcept {
#if (defined(__aarch64__) || defined(_M_ARM64)) && defined(__ARM_FP16_FORMAT_IEEE)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    uint32_t i = 0;
    for (; i + 7u < dim; i += 8u) {
        const float16x8_t kh = vreinterpretq_f16_u16(vld1q_u16(k_f16 + i));
        acc0 = vfmaq_f32(acc0, vld1q_f32(q + i),      vcvt_f32_f16(vget_low_f16(kh)));
        acc1 = vfmaq_f32(acc1, vld1q_f32(q + i + 4u), vcvt_f32_f16(vget_high_f16(kh)));
    }
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < dim; ++i) sum += q[i] * fp16_to_fp32(k_f16[i]);
    return sum;
#else
    float sum = 0.0f;
    for (uint32_t i = 0; i < dim; ++i) sum += q[i] * fp16_to_fp32(k_f16[i]);
    return sum;
#endif
}

inline void axpy_fp16_to_fp32(float* __restrict dst, const uint16_t* __restrict v_f16, float w, uint32_t dim) noexcept {
#if (defined(__aarch64__) || defined(_M_ARM64)) && defined(__ARM_FP16_FORMAT_IEEE)
    const float32x4_t vw = vdupq_n_f32(w);
    uint32_t i = 0;
    for (; i + 7u < dim; i += 8u) {
        const float16x8_t vh = vreinterpretq_f16_u16(vld1q_u16(v_f16 + i));
        vst1q_f32(dst + i,      vfmaq_f32(vld1q_f32(dst + i),      vcvt_f32_f16(vget_low_f16(vh)),  vw));
        vst1q_f32(dst + i + 4u, vfmaq_f32(vld1q_f32(dst + i + 4u), vcvt_f32_f16(vget_high_f16(vh)), vw));
    }
    for (; i < dim; ++i) dst[i] += w * fp16_to_fp32(v_f16[i]);
#else
    for (uint32_t i = 0; i < dim; ++i) dst[i] += w * fp16_to_fp32(v_f16[i]);
#endif
}

// ── Two-Zone Disjoint GQA: Zone 1 (Lossless FP16 Hot-Ring + Pinned Spans) + Zone 2 (Turbo3 Far-Pool) ──
// Mathematically exact online-softmax LSE merge with zero double-counting and 0 decode heap allocations.
inline void gqa_attention_2zone_hot_fp16_turbo3(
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
    StaticArena& scratch,
    bool use_arm_dotprod = false
) noexcept {
    kv_cache.write_kv_batch(layer_idx, start_pos, batch_m, k_new, v_new);

    StaticArena::Scope scope(scratch);
    const uint32_t max_seq = start_pos + batch_m;
    const uint32_t nb = head_dim / QK_TURBO3;
    const uint32_t group_ratio = n_heads / n_kv_heads;

    uint32_t* z1_pos = scratch.alloc_array<uint32_t>(max_seq);
    uint32_t* z2_pos = scratch.alloc_array<uint32_t>(max_seq);
    float* scores    = scratch.alloc_array<float>(max_seq);
    float* o_z1      = scratch.alloc_array<float>(head_dim);
    float* o_z2      = scratch.alloc_array<float>(head_dim);
    float* q_rot     = scratch.alloc_array<float>(head_dim);
#if defined(__aarch64__) || defined(_M_ARM64)
    BlockQ8_0* q_q8  = use_arm_dotprod ? scratch.alloc_array<BlockQ8_0>(nb) : nullptr;
    float* q_d       = use_arm_dotprod ? scratch.alloc_array<float>(nb) : nullptr;
#endif
    if (!z1_pos || !z2_pos || !scores || !o_z1 || !o_z2 || !q_rot) return;

    const float neg_inf = -std::numeric_limits<float>::infinity();

    for (uint32_t m = 0; m < batch_m; ++m) {
        const uint32_t q_pos = start_pos + m;
        const uint32_t causal_len = q_pos + 1u;

        // Partition causal keys [0 .. q_pos] into strictly disjoint Zone 1 (FP16) and Zone 2 (Turbo3)
        uint32_t n_z1 = 0;
        uint32_t n_z2 = 0;
        for (uint32_t t = 0; t < causal_len; ++t) {
            if (kv_cache.has_exact_fp16_kv(t, q_pos)) {
                z1_pos[n_z1++] = t;
            } else {
                z2_pos[n_z2++] = t;
            }
        }

        for (uint32_t h = 0; h < n_heads; ++h) {
            const uint32_t kvh = h / group_ratio;
            const float* qh = q + (static_cast<size_t>(m) * n_heads + h) * head_dim;
            float* out_h = attn_out + (static_cast<size_t>(m) * n_heads + h) * head_dim;

            // Zone 1: Exact FP16 (Hot-Ring + Pinned Spans)
            float lse1 = neg_inf;
            if (n_z1 > 0) {
                float max1 = neg_inf;
                for (uint32_t i = 0; i < n_z1; ++i) {
                    const uint16_t* kf = kv_cache.exact_k_fp16(layer_idx, z1_pos[i], q_pos, kvh);
                    const float sc = dot_fp32_fp16_row(qh, kf, head_dim) * scale;
                    scores[i] = sc;
                    if (sc > max1) max1 = sc;
                }
                float sum1 = 0.0f;
                for (uint32_t i = 0; i < n_z1; ++i) {
                    scores[i] = std::exp(scores[i] - max1);
                    sum1 += scores[i];
                }
                if (sum1 > 0.0f && std::isfinite(max1)) {
                    lse1 = max1 + std::log(std::max(sum1, 1e-30f));
                    const float inv1 = 1.0f / std::max(sum1, 1e-30f);
                    std::memset(o_z1, 0, static_cast<size_t>(head_dim) * sizeof(float));
                    for (uint32_t i = 0; i < n_z1; ++i) {
                        const uint16_t* vf = kv_cache.exact_v_fp16(layer_idx, z1_pos[i], q_pos, kvh);
                        axpy_fp16_to_fp32(o_z1, vf, scores[i] * inv1, head_dim);
                    }
                }
            }

            // Fast short-context bypass: when Zone 2 is empty, zero Turbo3 overhead!
            if (n_z2 == 0) {
                if (std::isfinite(lse1)) {
                    std::memcpy(out_h, o_z1, static_cast<size_t>(head_dim) * sizeof(float));
                } else {
                    std::memset(out_h, 0, static_cast<size_t>(head_dim) * sizeof(float));
                }
                continue;
            }

            // Zone 2: Far-History 3.5-bit Hadamard Turbo3 Pool
            std::memcpy(q_rot, qh, static_cast<size_t>(head_dim) * sizeof(float));
            turbo3_rht_forward_inplace(q_rot, head_dim);

            float max2 = neg_inf;
#if defined(__aarch64__) || defined(_M_ARM64)
            if (use_arm_dotprod && q_q8 && q_d) {
                // Quantize rotated FP32 query to Q8_0 for integer dotprod kernel
                for (uint32_t b = 0; b < nb; ++b) {
                    const float* src = q_rot + static_cast<size_t>(b) * QK8_0;
                    float amax = 0.0f;
                    for (uint32_t j = 0; j < QK8_0; ++j) amax = std::max(amax, std::fabs(src[j]));
                    const float d = amax / 127.0f;
                    const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
                    q_d[b] = d;
                    q_q8[b].d = fp32_to_fp16(d);
                    for (uint32_t j = 0; j < QK8_0; ++j) {
                        q_q8[b].qs[j] = static_cast<int8_t>(std::clamp(static_cast<int>(std::lround(src[j] * id)), -127, 127));
                    }
                }
                for (uint32_t i = 0; i < n_z2; ++i) {
                    const float dot = dot_turbo3_q8_0_1r_dp(kv_cache.k_blocks_turbo3(layer_idx, z2_pos[i], kvh), q_q8, q_d, nb);
                    const float sc = dot * scale;
                    scores[i] = sc;
                    if (sc > max2) max2 = sc;
                }
            } else
#endif
            {
                for (uint32_t i = 0; i < n_z2; ++i) {
                    const float dot = dot_fp32_turbo3(q_rot, kv_cache.k_blocks_turbo3(layer_idx, z2_pos[i], kvh), nb);
                    const float sc = dot * scale;
                    scores[i] = sc;
                    if (sc > max2) max2 = sc;
                }
            }

            float sum2 = 0.0f;
            for (uint32_t i = 0; i < n_z2; ++i) {
                scores[i] = std::exp(scores[i] - max2);
                sum2 += scores[i];
            }
            float lse2 = neg_inf;
            std::memset(o_z2, 0, static_cast<size_t>(head_dim) * sizeof(float));
            if (sum2 > 0.0f && std::isfinite(max2)) {
                lse2 = max2 + std::log(std::max(sum2, 1e-30f));
                const float inv2 = 1.0f / std::max(sum2, 1e-30f);
                for (uint32_t i = 0; i < n_z2; ++i) {
                    axpy_turbo3_fp32(o_z2, kv_cache.v_blocks_turbo3(layer_idx, z2_pos[i], kvh), scores[i] * inv2, nb);
                }
                turbo3_rht_inverse_inplace(o_z2, head_dim);
            }

            // Exact Online-Softmax LSE Merge of Zone 1 (FP16) and Zone 2 (Turbo3)
            merge_lse_2way(o_z1, lse1, o_z2, lse2, out_h, head_dim);
        }
    }
}

} // namespace pocketrt
