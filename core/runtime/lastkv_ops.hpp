#pragma once

#include "memory_budget.hpp"
#include "gguf_loader.hpp"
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

// ── MIT Quest Training-Free Page [k_min, k_max] Exact Upper-Bound Score ─────
// Computes sum_{d=0}^{dim-1} max(q_rot[d] * k_min[d], q_rot[d] * k_max[d]),
// which strictly upper-bounds <q_rot, k_rot[t]> for ALL tokens t on the 16-token page!
inline float quest_score_page_upper_bound(
    const float* __restrict q_rot,
    const uint16_t* __restrict k_min_f16,
    const uint16_t* __restrict k_max_f16,
    uint32_t dim
) noexcept {
#if (defined(__aarch64__) || defined(_M_ARM64)) && defined(__ARM_FP16_FORMAT_IEEE)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    uint32_t i = 0;
    for (; i + 7u < dim; i += 8u) {
        const float16x8_t hmin = vreinterpretq_f16_u16(vld1q_u16(k_min_f16 + i));
        const float16x8_t hmax = vreinterpretq_f16_u16(vld1q_u16(k_max_f16 + i));
        const float32x4_t q0   = vld1q_f32(q_rot + i);
        const float32x4_t q1   = vld1q_f32(q_rot + i + 4u);
        const float32x4_t p0a  = vmulq_f32(q0, vcvt_f32_f16(vget_low_f16(hmin)));
        const float32x4_t p0b  = vmulq_f32(q0, vcvt_f32_f16(vget_low_f16(hmax)));
        const float32x4_t p1a  = vmulq_f32(q1, vcvt_f32_f16(vget_high_f16(hmin)));
        const float32x4_t p1b  = vmulq_f32(q1, vcvt_f32_f16(vget_high_f16(hmax)));
        acc0 = vaddq_f32(acc0, vmaxq_f32(p0a, p0b));
        acc1 = vaddq_f32(acc1, vmaxq_f32(p1a, p1b));
    }
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < dim; ++i) {
        const float a = q_rot[i] * fp16_to_fp32(k_min_f16[i]);
        const float b = q_rot[i] * fp16_to_fp32(k_max_f16[i]);
        sum += (a > b) ? a : b;
    }
    return sum;
#else
    float sum = 0.0f;
    for (uint32_t i = 0; i < dim; ++i) {
        const float a = q_rot[i] * fp16_to_fp32(k_min_f16[i]);
        const float b = q_rot[i] * fp16_to_fp32(k_max_f16[i]);
        sum += (a > b) ? a : b;
    }
    return sum;
#endif
}

// ── Two-Zone Disjoint GQA: Zone 1 (Lossless FP16 Hot-Ring + Pinned Spans) + Zone 2 (Turbo3 Far-Pool + Quest) ──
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
    uint32_t* z2_sel = scratch.alloc_array<uint32_t>(max_seq);
    const uint32_t max_qpages = (max_seq + QuantizedKVCache::kQuestPageSize - 1u) / QuantizedKVCache::kQuestPageSize + 1u;
    uint32_t* fp_id  = scratch.alloc_array<uint32_t>(max_qpages);
    uint32_t* fp_off = scratch.alloc_array<uint32_t>(max_qpages);
    uint32_t* fp_cnt = scratch.alloc_array<uint32_t>(max_qpages);
    uint32_t* fp_ord = scratch.alloc_array<uint32_t>(max_qpages);
    float*    fp_ub  = scratch.alloc_array<float>(max_qpages);
    float* scores    = scratch.alloc_array<float>(max_seq);
    float* o_z1      = scratch.alloc_array<float>(head_dim);
    float* o_z2      = scratch.alloc_array<float>(head_dim);
    float* q_rot     = scratch.alloc_array<float>(head_dim);
#if defined(__aarch64__) || defined(_M_ARM64)
    BlockQ8_0* q_q8  = use_arm_dotprod ? scratch.alloc_array<BlockQ8_0>(nb) : nullptr;
    float* q_d       = use_arm_dotprod ? scratch.alloc_array<float>(nb) : nullptr;
#endif
    if (!z1_pos || !z2_pos || !z2_sel || !fp_id || !fp_off || !fp_cnt || !fp_ord || !fp_ub ||
        !scores || !o_z1 || !o_z2 || !q_rot) return;

    const float neg_inf = -std::numeric_limits<float>::infinity();
    const uint32_t quest_budget = kv_cache.has_quest_bounds() ? kv_cache.quest_far_page_budget() : 0u;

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

        // Group sorted Far-Zone tokens into 16-token Quest pages when Far-Zone exceeds `quest_budget` pages.
        uint32_t n_far_pages = 0;
        if (quest_budget > 0 && n_z2 > quest_budget * QuantizedKVCache::kQuestPageSize) {
            for (uint32_t i = 0; i < n_z2; ++i) {
                const uint32_t pid = z2_pos[i] / QuantizedKVCache::kQuestPageSize;
                if (n_far_pages == 0 || fp_id[n_far_pages - 1u] != pid) {
                    fp_id[n_far_pages]  = pid;
                    fp_off[n_far_pages] = i;
                    fp_cnt[n_far_pages] = 1u;
                    ++n_far_pages;
                } else {
                    ++fp_cnt[n_far_pages - 1u];
                }
            }
        }
        const bool do_quest_prune = (quest_budget > 0 && n_far_pages > quest_budget);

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

            // Zone 2: Far-History 3.5-bit Hadamard Turbo3 Pool (+ optional Quest 1/16th Bounding-Box Page Pruning!)
            std::memcpy(q_rot, qh, static_cast<size_t>(head_dim) * sizeof(float));
            turbo3_rht_forward_inplace(q_rot, head_dim);

            const uint32_t* active_z2 = z2_pos;
            uint32_t active_n_z2 = n_z2;
            if (do_quest_prune) {
                for (uint32_t fi = 0; fi < n_far_pages; ++fi) {
                    const uint32_t pid = fp_id[fi];
                    fp_ub[fi] = quest_score_page_upper_bound(
                        q_rot,
                        kv_cache.quest_page_kmin_f16(layer_idx, pid, kvh),
                        kv_cache.quest_page_kmax_f16(layer_idx, pid, kvh),
                        head_dim
                    );
                    fp_ord[fi] = fi;
                }
                auto qcmp = [&](uint32_t a, uint32_t b) {
                    if (fp_ub[a] != fp_ub[b]) return fp_ub[a] > fp_ub[b];
                    return a < b;
                };
                std::nth_element(fp_ord, fp_ord + quest_budget, fp_ord + n_far_pages, qcmp);
                std::sort(fp_ord, fp_ord + quest_budget);
                uint32_t n_sel = 0;
                for (uint32_t bi = 0; bi < quest_budget; ++bi) {
                    const uint32_t fi  = fp_ord[bi];
                    const uint32_t off = fp_off[fi];
                    const uint32_t cnt = fp_cnt[fi];
                    for (uint32_t j = 0; j < cnt; ++j) z2_sel[n_sel++] = z2_pos[off + j];
                }
                active_z2   = z2_sel;
                active_n_z2 = n_sel;
            }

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
                for (uint32_t i = 0; i < active_n_z2; ++i) {
                    const float dot = dot_turbo3_q8_0_1r_dp(kv_cache.k_blocks_turbo3(layer_idx, active_z2[i], kvh), q_q8, q_d, nb);
                    const float sc = dot * scale;
                    scores[i] = sc;
                    if (sc > max2) max2 = sc;
                }
            } else
#endif
            {
                for (uint32_t i = 0; i < active_n_z2; ++i) {
                    const float dot = dot_fp32_turbo3(q_rot, kv_cache.k_blocks_turbo3(layer_idx, active_z2[i], kvh), nb);
                    const float sc = dot * scale;
                    scores[i] = sc;
                    if (sc > max2) max2 = sc;
                }
            }

            float sum2 = 0.0f;
            for (uint32_t i = 0; i < active_n_z2; ++i) {
                scores[i] = std::exp(scores[i] - max2);
                sum2 += scores[i];
            }
            float lse2 = neg_inf;
            std::memset(o_z2, 0, static_cast<size_t>(head_dim) * sizeof(float));
            if (sum2 > 0.0f && std::isfinite(max2)) {
                lse2 = max2 + std::log(std::max(sum2, 1e-30f));
                const float inv2 = 1.0f / std::max(sum2, 1e-30f);
                for (uint32_t i = 0; i < active_n_z2; ++i) {
                    axpy_turbo3_fp32(o_z2, kv_cache.v_blocks_turbo3(layer_idx, active_z2[i], kvh), scores[i] * inv2, nb);
                }
                turbo3_rht_inverse_inplace(o_z2, head_dim);
            }

            // Exact Online-Softmax LSE Merge of Zone 1 (FP16) and Zone 2 (Turbo3)
            merge_lse_2way(o_z1, lse1, o_z2, lse2, out_h, head_dim);
        }
    }
}

// ── Track B: Native LastKV (`N -> 1L` Shared Donor + DualSubspaceAdapter + Two-Zone LSE) ──

struct LastKVAdapterViews {
    const TensorView* mk_rope_a = nullptr;
    const TensorView* mk_rope_b = nullptr;
    const TensorView* mk_nope   = nullptr;
    const TensorView* mv        = nullptr;
    const TensorView* dynq_w1   = nullptr;
    const TensorView* dynq_w2   = nullptr;
    const TensorView* dynq_w3   = nullptr;
    const TensorView* dyno_w1   = nullptr;
    const TensorView* dyno_wq   = nullptr;
    const TensorView* dyno_w2   = nullptr;
    uint32_t rotary_dim = 0;
    uint32_t dyn_rank   = 0;
    bool xhdual         = false;
};

inline float lkv_read_elem(const TensorView* tv, size_t idx) noexcept {
    if (tv->type == TensorType::F32) {
        return static_cast<const float*>(tv->data)[idx];
    }
    if (tv->type == TensorType::F16) {
        return fp16_to_fp32(static_cast<const uint16_t*>(tv->data)[idx]);
    }
    if (tv->type == TensorType::BF16) {
        return bf16_to_fp32(static_cast<const uint16_t*>(tv->data)[idx]);
    }
    return 0.0f;
}

// Dot product `sum_j x[j] * row[j]` over a contiguous row of length `n` in F32 / F16 / BF16.
inline float lkv_dot_contiguous(const float* __restrict x, const TensorView* tv, size_t row_offset_elems, uint32_t n) noexcept {
    if (tv->type == TensorType::F32) {
        const float* w = static_cast<const float*>(tv->data) + row_offset_elems;
#if defined(__aarch64__) || defined(_M_ARM64)
        float32x4_t acc = vdupq_n_f32(0.0f);
        uint32_t i = 0;
        for (; i + 3u < n; i += 4u) acc = vfmaq_f32(acc, vld1q_f32(x + i), vld1q_f32(w + i));
        float sum = vaddvq_f32(acc);
        for (; i < n; ++i) sum += x[i] * w[i];
        return sum;
#else
        float sum = 0.0f;
        for (uint32_t i = 0; i < n; ++i) sum += x[i] * w[i];
        return sum;
#endif
    }
    if (tv->type == TensorType::F16) {
        return dot_fp32_fp16_row(x, static_cast<const uint16_t*>(tv->data) + row_offset_elems, n);
    }
    if (tv->type == TensorType::BF16) {
        const uint16_t* w = static_cast<const uint16_t*>(tv->data) + row_offset_elems;
        float sum = 0.0f;
        for (uint32_t i = 0; i < n; ++i) sum += x[i] * bf16_to_fp32(w[i]);
        return sum;
    }
    return 0.0f;
}

// Row-accumulation `dst[0..out_n) += alpha * W_row[0..out_n)` for row-major `[in_n, out_n]` matrices (`x @ W` without transpose!).
inline void lkv_axpy_row(float* __restrict dst, const TensorView* tv, size_t row_offset_elems, float alpha, uint32_t out_n) noexcept {
    if (alpha == 0.0f) return;
    if (tv->type == TensorType::F32) {
        const float* w = static_cast<const float*>(tv->data) + row_offset_elems;
#if defined(__aarch64__) || defined(_M_ARM64)
        const float32x4_t va = vdupq_n_f32(alpha);
        uint32_t j = 0;
        for (; j + 3u < out_n; j += 4u) vst1q_f32(dst + j, vfmaq_f32(vld1q_f32(dst + j), vld1q_f32(w + j), va));
        for (; j < out_n; ++j) dst[j] += alpha * w[j];
#else
        for (uint32_t j = 0; j < out_n; ++j) dst[j] += alpha * w[j];
#endif
        return;
    }
    if (tv->type == TensorType::F16) {
        axpy_fp16_to_fp32(dst, static_cast<const uint16_t*>(tv->data) + row_offset_elems, alpha, out_n);
        return;
    }
    if (tv->type == TensorType::BF16) {
        const uint16_t* w = static_cast<const uint16_t*>(tv->data) + row_offset_elems;
        for (uint32_t j = 0; j < out_n; ++j) dst[j] += alpha * bf16_to_fp32(w[j]);
    }
}

inline void lkv_matvec_x_mul_w(
    const float* __restrict x,
    const TensorView* w_tv,
    size_t mat_offset_elems,
    uint32_t in_dim,
    uint32_t out_dim,
    float* __restrict y
) noexcept {
    std::memset(y, 0, static_cast<size_t>(out_dim) * sizeof(float));
    for (uint32_t i = 0; i < in_dim; ++i) {
        lkv_axpy_row(y, w_tv, mat_offset_elems + static_cast<size_t>(i) * out_dim, x[i], out_dim);
    }
}

inline float lkv_rms_scalar(const float* x, uint32_t n, float eps = 1e-6f) noexcept {
    if (n == 0) return 1.0f;
    float ss = 0.0f;
    for (uint32_t i = 0; i < n; ++i) ss += x[i] * x[i];
    return std::sqrt(ss / static_cast<float>(n) + eps);
}

// Per-head Partial-RoPE Dual-Subspace Query Transform: `q_head [D] -> q_past [D]` (0 mallocs).
inline void lastkv_project_query_head(
    const float* __restrict q_head,
    uint32_t hq,
    uint32_t kvh,
    uint32_t head_dim,
    const LastKVAdapterViews& ad,
    float* __restrict q_past,
    float* __restrict scratch_vec // size >= 2 * max(head_dim, dyn_rank)
) noexcept {
    const uint32_t rot_d  = std::min(ad.rotary_dim, head_dim);
    const uint32_t half_r = rot_d / 2u;
    const uint32_t nope_d = head_dim - rot_d;

    // 1. RoPE complex rotation on [0 : rot_d)
    if (half_r > 0) {
        if (ad.mk_rope_a && ad.mk_rope_b) {
            const size_t base = static_cast<size_t>(kvh) * half_r;
            for (uint32_t i = 0; i < half_r; ++i) {
                const float a  = lkv_read_elem(ad.mk_rope_a, base + i);
                const float b  = lkv_read_elem(ad.mk_rope_b, base + i);
                const float q0 = q_head[i];
                const float q1 = q_head[half_r + i];
                q_past[i]          = a * q0 + b * q1;
                q_past[half_r + i] = -b * q0 + a * q1;
            }
        } else {
            std::memcpy(q_past, q_head, static_cast<size_t>(rot_d) * sizeof(float));
        }
    }

    // 2. NoPE linear projection `qn @ mk_nope[kvh]^T` + optional gated SwiGLU `dynq` on [rot_d : head_dim)
    if (nope_d > 0) {
        const float* qn = q_head + rot_d;
        float* qp_n = q_past + rot_d;
        if (ad.mk_nope) {
            const size_t mat_off = static_cast<size_t>(kvh) * nope_d * nope_d;
            for (uint32_t o = 0; o < nope_d; ++o) {
                qp_n[o] = lkv_dot_contiguous(qn, ad.mk_nope, mat_off + static_cast<size_t>(o) * nope_d, nope_d);
            }
        } else {
            std::memcpy(qp_n, qn, static_cast<size_t>(nope_d) * sizeof(float));
        }

        if (ad.dyn_rank > 0 && ad.dynq_w1 && ad.dynq_w2 && ad.dynq_w3) {
            const uint32_t R = ad.dyn_rank;
            float* qn_u = scratch_vec;
            float* h1   = scratch_vec + nope_d;
            float* h3   = h1 + R;
            float* dq   = h3 + R;
            const float inv_rms_qn = 1.0f / lkv_rms_scalar(qn, nope_d);
            for (uint32_t i = 0; i < nope_d; ++i) qn_u[i] = qn[i] * inv_rms_qn;

            const size_t up_off = static_cast<size_t>(hq) * nope_d * R;
            const size_t dn_off = static_cast<size_t>(hq) * R * nope_d;
            lkv_matvec_x_mul_w(qn_u, ad.dynq_w1, up_off, nope_d, R, h1);
            lkv_matvec_x_mul_w(qn_u, ad.dynq_w3, up_off, nope_d, R, h3);
            for (uint32_t r = 0; r < R; ++r) {
                const float s = h1[r] / (1.0f + std::exp(-h1[r]));
                h1[r] = s * h3[r];
            }
            lkv_matvec_x_mul_w(h1, ad.dynq_w2, dn_off, R, nope_d, dq);
            const float rms_qpn = lkv_rms_scalar(qp_n, nope_d);
            for (uint32_t i = 0; i < nope_d; ++i) {
                qp_n[i] += std::tanh(dq[i]) * rms_qpn;
            }
        }
    }
}

// Per-head Partial-RoPE Dual-Subspace Donor Output Transform: `o_don [D], q_head [D] -> o_proj [D]` (0 mallocs).
inline void lastkv_project_output_head(
    const float* __restrict o_don,
    const float* __restrict q_head,
    uint32_t hq,
    uint32_t kvh,
    uint32_t head_dim,
    const LastKVAdapterViews& ad,
    float* __restrict o_proj,
    float* __restrict scratch_vec
) noexcept {
    const uint32_t rot_d  = std::min(ad.rotary_dim, head_dim);
    const uint32_t nope_d = head_dim - rot_d;

    if (ad.mv) {
        const size_t mat_off = static_cast<size_t>(kvh) * head_dim * head_dim;
        lkv_matvec_x_mul_w(o_don, ad.mv, mat_off, head_dim, head_dim, o_proj);
    } else {
        std::memcpy(o_proj, o_don, static_cast<size_t>(head_dim) * sizeof(float));
    }

    if (ad.dyn_rank > 0 && ad.dyno_w1 && ad.dyno_w2 && ad.dyno_wq) {
        const uint32_t R = ad.dyn_rank;
        const uint32_t q_in_d = (nope_d > 0) ? nope_d : head_dim;
        const float* q_sub = (nope_d > 0) ? (q_head + rot_d) : q_head;

        float* on_u = scratch_vec;
        float* qn_u = on_u + head_dim;
        float* g1   = qn_u + q_in_d;
        float* gq   = g1 + R;
        float* do_v = gq + R;

        const float inv_rms_on = 1.0f / lkv_rms_scalar(o_don, head_dim);
        for (uint32_t i = 0; i < head_dim; ++i) on_u[i] = o_don[i] * inv_rms_on;
        const float inv_rms_qn = 1.0f / lkv_rms_scalar(q_sub, q_in_d);
        for (uint32_t i = 0; i < q_in_d; ++i) qn_u[i] = q_sub[i] * inv_rms_qn;

        lkv_matvec_x_mul_w(on_u, ad.dyno_w1, static_cast<size_t>(hq) * head_dim * R, head_dim, R, g1);
        lkv_matvec_x_mul_w(qn_u, ad.dyno_wq, static_cast<size_t>(hq) * q_in_d * R,   q_in_d,   R, gq);
        for (uint32_t r = 0; r < R; ++r) {
            const float s = g1[r] / (1.0f + std::exp(-g1[r]));
            g1[r] = s * gq[r];
        }
        lkv_matvec_x_mul_w(g1, ad.dyno_w2, static_cast<size_t>(hq) * R * head_dim, R, head_dim, do_v);
        const float rms_od = lkv_rms_scalar(o_proj, head_dim);
        for (uint32_t i = 0; i < head_dim; ++i) {
            o_proj[i] += std::tanh(do_v[i]) * rms_od;
        }
    }
}

// Cross-Head Dual Donor (`xhdual`, `H_kv == 2`) Query Projection: `q_head [D] -> (q_hi0 [D], q_hi1 [D])` (with optional SwiGLU `dynq`).
inline void lastkv_project_query_xhdual_head(
    const float* __restrict q_head,
    uint32_t hq,
    uint32_t own_kvh, // 0 or 1
    uint32_t head_dim,
    const LastKVAdapterViews& ad,
    float* __restrict q_hi0,
    float* __restrict q_hi1,
    float* __restrict scratch_vec = nullptr
) noexcept {
    const uint32_t rot_d  = std::min(ad.rotary_dim, head_dim);
    const uint32_t half_r = rot_d / 2u;
    const uint32_t nope_d = head_dim - rot_d;

    for (uint32_t d_h = 0; d_h < 2u; ++d_h) {
        float* q_dst = (d_h == 0u) ? q_hi0 : q_hi1;
        if (half_r > 0) {
            if (ad.mk_rope_a && ad.mk_rope_b) {
                const size_t base = (static_cast<size_t>(d_h) * 2ULL + own_kvh) * half_r;
                for (uint32_t i = 0; i < half_r; ++i) {
                    const float a  = lkv_read_elem(ad.mk_rope_a, base + i);
                    const float b  = lkv_read_elem(ad.mk_rope_b, base + i);
                    const float q0 = q_head[i];
                    const float q1 = q_head[half_r + i];
                    q_dst[i]          = a * q0 + b * q1;
                    q_dst[half_r + i] = -b * q0 + a * q1;
                }
            } else {
                std::memcpy(q_dst, q_head, static_cast<size_t>(rot_d) * sizeof(float));
            }
        }
        if (nope_d > 0) {
            const float* qn = q_head + rot_d;
            float* qp_n = q_dst + rot_d;
            if (ad.mk_nope) {
                const size_t stride = 2ULL * nope_d;
                for (uint32_t o = 0; o < nope_d; ++o) {
                    const size_t row_off = (static_cast<size_t>(d_h) * nope_d + o) * stride +
                                           static_cast<size_t>(own_kvh) * nope_d;
                    qp_n[o] = lkv_dot_contiguous(qn, ad.mk_nope, row_off, nope_d);
                }
            } else {
                std::memcpy(qp_n, qn, static_cast<size_t>(nope_d) * sizeof(float));
            }
        }
    }

    if (nope_d > 0 && ad.dyn_rank > 0 && ad.dynq_w1 && ad.dynq_w2 && ad.dynq_w3 && scratch_vec) {
        const uint32_t R = ad.dyn_rank;
        const uint32_t nope2 = 2u * nope_d;
        const float* qn = q_head + rot_d;
        float* qn_u = scratch_vec;
        float* h1   = qn_u + nope_d;
        float* h3   = h1 + R;
        float* dq   = h3 + R;

        const float inv_rms_qn = 1.0f / lkv_rms_scalar(qn, nope_d);
        for (uint32_t i = 0; i < nope_d; ++i) qn_u[i] = qn[i] * inv_rms_qn;

        const size_t up_off = static_cast<size_t>(hq) * nope_d * R;
        const size_t dn_off = static_cast<size_t>(hq) * R * nope2;
        lkv_matvec_x_mul_w(qn_u, ad.dynq_w1, up_off, nope_d, R, h1);
        lkv_matvec_x_mul_w(qn_u, ad.dynq_w3, up_off, nope_d, R, h3);
        for (uint32_t r = 0; r < R; ++r) {
            const float s = h1[r] / (1.0f + std::exp(-h1[r]));
            h1[r] = s * h3[r];
        }
        lkv_matvec_x_mul_w(h1, ad.dynq_w2, dn_off, R, nope2, dq);

        float ss_flat = 0.0f;
        for (uint32_t i = 0; i < nope_d; ++i) {
            const float v0 = q_hi0[rot_d + i];
            const float v1 = q_hi1[rot_d + i];
            ss_flat += v0 * v0 + v1 * v1;
        }
        const float rms_flat = std::sqrt(ss_flat / static_cast<float>(nope2) + 1e-6f);
        for (uint32_t i = 0; i < nope_d; ++i) {
            q_hi0[rot_d + i] += std::tanh(dq[i]) * rms_flat;
            q_hi1[rot_d + i] += std::tanh(dq[nope_d + i]) * rms_flat;
        }
    }
}

// Cross-Head Dual Donor (`xhdual`, `H_kv == 2`) Output Projection: `[o_h0 (D) | o_h1 (D)] -> o_proj [D]` (with optional SwiGLU `dyno`).
inline void lastkv_project_output_xhdual_head(
    const float* __restrict o_h0,
    const float* __restrict o_h1,
    const float* __restrict q_head,
    uint32_t hq,
    uint32_t own_kvh, // 0 or 1
    uint32_t head_dim,
    const LastKVAdapterViews& ad,
    float* __restrict o_proj,
    float* __restrict scratch_vec = nullptr
) noexcept {
    if (!ad.mv) {
        std::memcpy(o_proj, (own_kvh == 0u) ? o_h0 : o_h1, static_cast<size_t>(head_dim) * sizeof(float));
    } else {
        std::memset(o_proj, 0, static_cast<size_t>(head_dim) * sizeof(float));
        const size_t stride = 2ULL * head_dim;
        const size_t col_off = static_cast<size_t>(own_kvh) * head_dim;
        for (uint32_t i = 0; i < head_dim; ++i) {
            lkv_axpy_row(o_proj, ad.mv, static_cast<size_t>(i) * stride + col_off, o_h0[i], head_dim);
        }
        for (uint32_t i = 0; i < head_dim; ++i) {
            lkv_axpy_row(o_proj, ad.mv, static_cast<size_t>(head_dim + i) * stride + col_off, o_h1[i], head_dim);
        }
    }

    if (ad.dyn_rank > 0 && ad.dyno_w1 && ad.dyno_w2 && ad.dyno_wq && q_head && scratch_vec) {
        const uint32_t R = ad.dyn_rank;
        const uint32_t rot_d  = std::min(ad.rotary_dim, head_dim);
        const uint32_t nope_d = head_dim - rot_d;
        const uint32_t q_in_d = (nope_d > 0) ? nope_d : head_dim;
        const float* q_sub    = (nope_d > 0) ? (q_head + rot_d) : q_head;
        const uint32_t hd2    = 2u * head_dim;

        float* oh_u = scratch_vec;
        float* qn_u = oh_u + hd2;
        float* g1   = qn_u + q_in_d;
        float* gq   = g1 + R;
        float* do_v = gq + R;

        float ss_oh = 0.0f;
        for (uint32_t i = 0; i < head_dim; ++i) {
            ss_oh += o_h0[i] * o_h0[i] + o_h1[i] * o_h1[i];
        }
        const float inv_rms_oh = 1.0f / std::sqrt(ss_oh / static_cast<float>(hd2) + 1e-6f);
        for (uint32_t i = 0; i < head_dim; ++i) {
            oh_u[i]            = o_h0[i] * inv_rms_oh;
            oh_u[head_dim + i] = o_h1[i] * inv_rms_oh;
        }
        const float inv_rms_qn = 1.0f / lkv_rms_scalar(q_sub, q_in_d);
        for (uint32_t i = 0; i < q_in_d; ++i) qn_u[i] = q_sub[i] * inv_rms_qn;

        lkv_matvec_x_mul_w(oh_u, ad.dyno_w1, static_cast<size_t>(hq) * hd2 * R,    hd2,    R, g1);
        lkv_matvec_x_mul_w(qn_u, ad.dyno_wq, static_cast<size_t>(hq) * q_in_d * R, q_in_d, R, gq);
        for (uint32_t r = 0; r < R; ++r) {
            const float s = g1[r] / (1.0f + std::exp(-g1[r]));
            g1[r] = s * gq[r];
        }
        lkv_matvec_x_mul_w(g1, ad.dyno_w2, static_cast<size_t>(hq) * R * head_dim, R, head_dim, do_v);
        const float rms_ol = lkv_rms_scalar(o_proj, head_dim);
        for (uint32_t i = 0; i < head_dim; ++i) {
            o_proj[i] += std::tanh(do_v[i]) * rms_ol;
        }
    }
}

// Helper: dot product of an FP32 query against a Donor layer key at `(donor_slot, pos, kvh)`.
inline float lkv_donor_dot_k(
    const QuantizedKVCache& kv,
    uint32_t donor_slot,
    uint32_t pos,
    uint32_t q_pos,
    uint32_t kvh,
    const float* __restrict q_raw,
    const float* __restrict q_rot,
    uint32_t head_dim,
    uint32_t bph
) noexcept {
    if (kv.is_turbo3_2zone_kv() && kv.has_exact_fp16_kv(pos, q_pos)) {
        return dot_fp32_fp16_row(q_raw, kv.exact_k_fp16(donor_slot, pos, q_pos, kvh), head_dim);
    }
    if (kv.is_turbo3_kv() || kv.is_turbo3_2zone_kv()) {
        return dot_fp32_turbo3(q_rot, kv.k_blocks_turbo3(donor_slot, pos, kvh), bph);
    }
    if (kv.is_q4_kv()) {
        const BlockQ4_0* kb = kv.k_blocks_q4(donor_slot, pos, kvh);
        float dot = 0.0f;
        for (uint32_t b = 0; b < bph; ++b) {
            const float d = fp16_to_fp32(kb[b].d);
            const float* qb = q_raw + static_cast<size_t>(b) * 32u;
            float s = 0.0f;
            for (uint32_t j = 0; j < 16u; ++j) {
                const uint8_t byte = kb[b].qs[j];
                s += qb[j] * static_cast<float>(int(byte & 0x0F) - 8)
                   + qb[j + 16u] * static_cast<float>(int(byte >> 4) - 8);
            }
            dot += d * s;
        }
        return dot;
    }
    const BlockQ8_0* kb = kv.k_blocks(donor_slot, pos, kvh);
    float dot = 0.0f;
    for (uint32_t b = 0; b < bph; ++b) {
        const float d = fp16_to_fp32(kb[b].d);
        const float* qb = q_raw + static_cast<size_t>(b) * 32u;
        float s = 0.0f;
        for (uint32_t j = 0; j < 32u; ++j) s += qb[j] * static_cast<float>(kb[b].qs[j]);
        dot += d * s;
    }
    return dot;
}

inline void lkv_donor_axpy_v(
    const QuantizedKVCache& kv,
    uint32_t donor_slot,
    uint32_t pos,
    uint32_t q_pos,
    uint32_t kvh,
    float w,
    float* __restrict out_unrot,
    float* __restrict out_t3_rot,
    bool& any_t3_rot,
    uint32_t head_dim,
    uint32_t bph
) noexcept {
    if (kv.is_turbo3_2zone_kv() && kv.has_exact_fp16_kv(pos, q_pos)) {
        axpy_fp16_to_fp32(out_unrot, kv.exact_v_fp16(donor_slot, pos, q_pos, kvh), w, head_dim);
        return;
    }
    if (kv.is_turbo3_kv() || kv.is_k8v3_kv() || kv.is_turbo3_2zone_kv()) {
        axpy_turbo3_fp32(out_t3_rot, kv.v_blocks_turbo3(donor_slot, pos, kvh), w, bph);
        any_t3_rot = true;
        return;
    }
    if (kv.is_q4_kv()) {
        const BlockQ4_0* vb = kv.v_blocks_q4(donor_slot, pos, kvh);
        for (uint32_t b = 0; b < bph; ++b) {
            const float d = fp16_to_fp32(vb[b].d) * w;
            float* ob = out_unrot + static_cast<size_t>(b) * 32u;
            for (uint32_t j = 0; j < 16u; ++j) {
                const uint8_t byte = vb[b].qs[j];
                ob[j]       += d * static_cast<float>(int(byte & 0x0F) - 8);
                ob[j + 16u] += d * static_cast<float>(int(byte >> 4) - 8);
            }
        }
        return;
    }
    const BlockQ8_0* vb = kv.v_blocks(donor_slot, pos, kvh);
    for (uint32_t b = 0; b < bph; ++b) {
        const float d = fp16_to_fp32(vb[b].d) * w;
        float* ob = out_unrot + static_cast<size_t>(b) * 32u;
        for (uint32_t j = 0; j < 32u; ++j) ob[j] += d * static_cast<float>(vb[b].qs[j]);
    }
}

// Unified LastKV Consumer Layer Two-Zone Attention (`sliding_1c` + `Pinned Spans` + `DualSubspaceAdapter` / `xhdual` + optional Donor QSA).
// Precondition: `batch_m <= kv_cache.lastkv_chunk_size()` (enforced via Split-DAG subchunking in `forward_llm_embeddings`),
// guaranteeing all Donor Zone positions `k <= q_pos - C` satisfy `k < start_pos` and are ALREADY resident in `donor_slot`!
inline void lastkv_consumer_gqa_attention(
    uint32_t consumer_slot,
    uint32_t donor_slot,
    const LastKVAdapterViews& ad,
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
    const uint32_t* opt_donor_qsa_cells = nullptr,
    uint32_t opt_donor_qsa_cell_count = 0
) noexcept {
    StaticArena::Scope scope(scratch);
    const uint32_t max_seq = start_pos + batch_m;
    const uint32_t C       = kv_cache.lastkv_chunk_size();
    const uint32_t sink    = kv_cache.lastkv_sink_tokens();
    const uint32_t bph     = kv_cache.blocks_per_head();
    const uint32_t g_ratio = n_heads / n_kv_heads;
    const size_t kv_stride = static_cast<size_t>(n_kv_heads) * head_dim;
    const bool use_xhdual  = ad.xhdual && (n_kv_heads == 2u);
    const bool need_q_rot  = kv_cache.is_turbo3_kv() || kv_cache.is_turbo3_2zone_kv();

    uint32_t* own_pos = scratch.alloc_array<uint32_t>(max_seq);
    uint32_t* don_pos = scratch.alloc_array<uint32_t>(max_seq);
    float* scores     = scratch.alloc_array<float>(max_seq);
    float* o_own      = scratch.alloc_array<float>(head_dim);
    float* o_don0     = scratch.alloc_array<float>(head_dim);
    float* o_don0_t3  = scratch.alloc_array<float>(head_dim);
    float* o_don1     = use_xhdual ? scratch.alloc_array<float>(head_dim) : nullptr;
    float* o_don1_t3  = use_xhdual ? scratch.alloc_array<float>(head_dim) : nullptr;
    float* o_don_proj = scratch.alloc_array<float>(head_dim);
    float* q_p0       = scratch.alloc_array<float>(head_dim);
    float* q_p0_rot   = need_q_rot ? scratch.alloc_array<float>(head_dim) : nullptr;
    float* q_p1       = use_xhdual ? scratch.alloc_array<float>(head_dim) : nullptr;
    float* q_p1_rot   = (use_xhdual && need_q_rot) ? scratch.alloc_array<float>(head_dim) : nullptr;
    const size_t ad_scratch_floats = 4ULL * std::max<size_t>(2ULL * head_dim, ad.dyn_rank) + 4ULL * head_dim + 16ULL;
    float* ad_scratch = scratch.alloc_array<float>(ad_scratch_floats);

    if (!own_pos || !don_pos || !scores || !o_own || !o_don0 || !o_don0_t3 || !o_don_proj ||
        !q_p0 || !ad_scratch || (use_xhdual && (!o_don1 || !o_don1_t3 || !q_p1))) {
        return;
    }

    const float neg_inf = -std::numeric_limits<float>::infinity();

    for (uint32_t m = 0; m < batch_m; ++m) {
        const uint32_t q_pos = start_pos + m;
        const uint32_t causal_len = q_pos + 1u;

        // Disjoint Two-Zone Partition: Own(q, k) <=> (q - k < C) || (k < sink) || is_pos_pinned(k)
        uint32_t n_own = 0;
        uint32_t n_don = 0;
        if (opt_donor_qsa_cells && opt_donor_qsa_cell_count > 0 && batch_m == 1u) {
            for (uint32_t k = 0; k < causal_len; ++k) {
                const bool is_own = ((q_pos - k) < C) || (k < sink) || kv_cache.is_pos_pinned(k);
                if (is_own && (k >= start_pos || kv_cache.has_consumer_cached_fp16(k))) {
                    own_pos[n_own++] = k;
                }
            }
            for (uint32_t ci = 0; ci < opt_donor_qsa_cell_count; ++ci) {
                const uint32_t k = opt_donor_qsa_cells[ci];
                if (k >= causal_len || k >= start_pos) continue;
                const bool is_own = ((q_pos - k) < C) || (k < sink) || kv_cache.is_pos_pinned(k);
                if (!is_own) don_pos[n_don++] = k;
            }
        } else {
            for (uint32_t k = 0; k < causal_len; ++k) {
                const bool is_own = ((q_pos - k) < C) || (k < sink) || kv_cache.is_pos_pinned(k);
                if (is_own) {
                    if (k >= start_pos || kv_cache.has_consumer_cached_fp16(k)) {
                        own_pos[n_own++] = k;
                    } else if (k < start_pos) {
                        don_pos[n_don++] = k; // safety fallback if uncheckpointed ring slot evicted
                    }
                } else if (k < start_pos) {
                    don_pos[n_don++] = k;
                }
            }
        }

        for (uint32_t h = 0; h < n_heads; ++h) {
            const uint32_t kvh = h / g_ratio;
            const float* qh = q + (static_cast<size_t>(m) * n_heads + h) * head_dim;
            float* out_h = attn_out + (static_cast<size_t>(m) * n_heads + h) * head_dim;

            // 1. Own Zone SDPA + LSE (intra-batch keys from FP32 `k_new/v_new`, prior keys from FP16 consumer pool)
            float lse_own = neg_inf;
            std::memset(o_own, 0, static_cast<size_t>(head_dim) * sizeof(float));
            if (n_own > 0) {
                float max_o = neg_inf;
                for (uint32_t i = 0; i < n_own; ++i) {
                    const uint32_t kp = own_pos[i];
                    float dot = 0.0f;
                    if (kp >= start_pos) {
                        const float* kf = k_new + static_cast<size_t>(kp - start_pos) * kv_stride + static_cast<size_t>(kvh) * head_dim;
                        for (uint32_t d = 0; d < head_dim; ++d) dot += qh[d] * kf[d];
                    } else {
                        const uint16_t* kh = kv_cache.consumer_k_fp16(consumer_slot, kp, kvh);
                        dot = dot_fp32_fp16_row(qh, kh, head_dim);
                    }
                    const float sc = dot * scale;
                    scores[i] = sc;
                    if (sc > max_o) max_o = sc;
                }
                float sum_o = 0.0f;
                for (uint32_t i = 0; i < n_own; ++i) {
                    scores[i] = std::exp(scores[i] - max_o);
                    sum_o += scores[i];
                }
                if (sum_o > 0.0f && std::isfinite(max_o)) {
                    lse_own = max_o + std::log(std::max(sum_o, 1e-30f));
                    const float inv_o = 1.0f / std::max(sum_o, 1e-30f);
                    for (uint32_t i = 0; i < n_own; ++i) {
                        const uint32_t kp = own_pos[i];
                        const float w = scores[i] * inv_o;
                        if (kp >= start_pos) {
                            const float* vf = v_new + static_cast<size_t>(kp - start_pos) * kv_stride + static_cast<size_t>(kvh) * head_dim;
                            for (uint32_t d = 0; d < head_dim; ++d) o_own[d] += w * vf[d];
                        } else {
                            const uint16_t* vh = kv_cache.consumer_v_fp16(consumer_slot, kp, kvh);
                            axpy_fp16_to_fp32(o_own, vh, w, head_dim);
                        }
                    }
                }
            }

            // R04 Zero-Overhead Short-Context Bypass: when Donor Zone is empty, skip adapters & LSE merge completely!
            if (n_don == 0) {
                std::memcpy(out_h, o_own, static_cast<size_t>(head_dim) * sizeof(float));
                continue;
            }

            // 2. Shared Donor Zone SDPA + DualSubspaceAdapter / Cross-Head `xhdual` + LSE Merge
            float lse_don = neg_inf;
            if (!use_xhdual) {
                lastkv_project_query_head(qh, h, kvh, head_dim, ad, q_p0, ad_scratch);
                if (need_q_rot && q_p0_rot) {
                    std::memcpy(q_p0_rot, q_p0, static_cast<size_t>(head_dim) * sizeof(float));
                    turbo3_rht_forward_inplace(q_p0_rot, head_dim);
                }
                float max_d = neg_inf;
                for (uint32_t i = 0; i < n_don; ++i) {
                    const float dot = lkv_donor_dot_k(kv_cache, donor_slot, don_pos[i], q_pos, kvh, q_p0, q_p0_rot, head_dim, bph);
                    const float sc = dot * scale;
                    scores[i] = sc;
                    if (sc > max_d) max_d = sc;
                }
                float sum_d = 0.0f;
                for (uint32_t i = 0; i < n_don; ++i) {
                    scores[i] = std::exp(scores[i] - max_d);
                    sum_d += scores[i];
                }
                if (sum_d > 0.0f && std::isfinite(max_d)) {
                    lse_don = max_d + std::log(std::max(sum_d, 1e-30f));
                    const float inv_d = 1.0f / std::max(sum_d, 1e-30f);
                    std::memset(o_don0, 0, static_cast<size_t>(head_dim) * sizeof(float));
                    std::memset(o_don0_t3, 0, static_cast<size_t>(head_dim) * sizeof(float));
                    bool any_t3 = false;
                    for (uint32_t i = 0; i < n_don; ++i) {
                        lkv_donor_axpy_v(kv_cache, donor_slot, don_pos[i], q_pos, kvh, scores[i] * inv_d,
                                         o_don0, o_don0_t3, any_t3, head_dim, bph);
                    }
                    if (any_t3) {
                        turbo3_rht_inverse_inplace(o_don0_t3, head_dim);
                        for (uint32_t d = 0; d < head_dim; ++d) o_don0[d] += o_don0_t3[d];
                    }
                    lastkv_project_output_head(o_don0, qh, h, kvh, head_dim, ad, o_don_proj, ad_scratch);
                }
            } else {
                lastkv_project_query_xhdual_head(qh, h, kvh, head_dim, ad, q_p0, q_p1, ad_scratch);
                if (need_q_rot && q_p0_rot && q_p1_rot) {
                    std::memcpy(q_p0_rot, q_p0, static_cast<size_t>(head_dim) * sizeof(float));
                    std::memcpy(q_p1_rot, q_p1, static_cast<size_t>(head_dim) * sizeof(float));
                    turbo3_rht_forward_inplace(q_p0_rot, head_dim);
                    turbo3_rht_forward_inplace(q_p1_rot, head_dim);
                }
                float max_d = neg_inf;
                for (uint32_t i = 0; i < n_don; ++i) {
                    const uint32_t dp = don_pos[i];
                    const float dot0 = lkv_donor_dot_k(kv_cache, donor_slot, dp, q_pos, 0u, q_p0, q_p0_rot, head_dim, bph);
                    const float dot1 = lkv_donor_dot_k(kv_cache, donor_slot, dp, q_pos, 1u, q_p1, q_p1_rot, head_dim, bph);
                    const float sc = (dot0 + dot1) * scale;
                    scores[i] = sc;
                    if (sc > max_d) max_d = sc;
                }
                float sum_d = 0.0f;
                for (uint32_t i = 0; i < n_don; ++i) {
                    scores[i] = std::exp(scores[i] - max_d);
                    sum_d += scores[i];
                }
                if (sum_d > 0.0f && std::isfinite(max_d)) {
                    lse_don = max_d + std::log(std::max(sum_d, 1e-30f));
                    const float inv_d = 1.0f / std::max(sum_d, 1e-30f);
                    std::memset(o_don0, 0, static_cast<size_t>(head_dim) * sizeof(float));
                    std::memset(o_don0_t3, 0, static_cast<size_t>(head_dim) * sizeof(float));
                    std::memset(o_don1, 0, static_cast<size_t>(head_dim) * sizeof(float));
                    std::memset(o_don1_t3, 0, static_cast<size_t>(head_dim) * sizeof(float));
                    bool any_t3_0 = false, any_t3_1 = false;
                    for (uint32_t i = 0; i < n_don; ++i) {
                        const uint32_t dp = don_pos[i];
                        const float w = scores[i] * inv_d;
                        lkv_donor_axpy_v(kv_cache, donor_slot, dp, q_pos, 0u, w, o_don0, o_don0_t3, any_t3_0, head_dim, bph);
                        lkv_donor_axpy_v(kv_cache, donor_slot, dp, q_pos, 1u, w, o_don1, o_don1_t3, any_t3_1, head_dim, bph);
                    }
                    if (any_t3_0) {
                        turbo3_rht_inverse_inplace(o_don0_t3, head_dim);
                        for (uint32_t d = 0; d < head_dim; ++d) o_don0[d] += o_don0_t3[d];
                    }
                    if (any_t3_1) {
                        turbo3_rht_inverse_inplace(o_don1_t3, head_dim);
                        for (uint32_t d = 0; d < head_dim; ++d) o_don1[d] += o_don1_t3[d];
                    }
                    lastkv_project_output_xhdual_head(o_don0, o_don1, qh, h, kvh, head_dim, ad, o_don_proj, ad_scratch);
                }
            }

            merge_lse_2way(o_own, lse_own, o_don_proj, lse_don, out_h, head_dim);
        }
    }

    // Persist consumer layer's own K/V into bounded sink / pinned / ring slots AFTER intra-batch attention!
    kv_cache.write_lastkv_consumer_batch(consumer_slot, start_pos, batch_m, k_new, v_new);
}

} // namespace pocketrt
