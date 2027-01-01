#include "runtime_helpers.hpp"
#include "lastkv_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#if defined(__APPLE__) || defined(__linux__) || defined(__ANDROID__)
#  include <sys/mman.h>
#endif

namespace pocketrt {

// ── Async Cross-Layer Lookahead Configuration & Router Scoring (~4 us/layer) ──
void EngineImpl::configure_moe_flash_streaming(bool enable, uint32_t resident_expert_cap) {
    if (!enable || !hp_.is_moe || hp_.n_layers == 0 || hp_.n_experts == 0) {
        flash_streaming_moe_ = false;
        moe_prefetcher_.shutdown();
        return;
    }

    const uint32_t h     = hp_.hidden_dim;
    const uint32_t e_ffn = hp_.expert_ffn_dim;
    std::vector<MoeAsyncPrefetcher::LayerExpertGeometry> geom(hp_.n_layers);
    size_t avg_expert_bytes = 0;
    uint32_t moe_layer_cnt = 0;

    for (uint32_t l = 0; l < hp_.n_layers; ++l) {
        const auto& lw = llm_layers_[l];
        if (!lw.ffn_down_exps) continue;
        auto& g = geom[l];
        size_t exp_b = 0;
        if (lw.moe_expert_stride > 0 && lw.ffn_gate_exps) {
            // Zero-copy `les.moe.layout` expert-major packed carrier: 1 contiguous madvise covers [gate | up | down]!
            const uint8_t* p_min = static_cast<const uint8_t*>(lw.ffn_gate_exps->data);
            if (lw.ffn_up_exps && static_cast<const uint8_t*>(lw.ffn_up_exps->data) < p_min) {
                p_min = static_cast<const uint8_t*>(lw.ffn_up_exps->data);
            }
            if (static_cast<const uint8_t*>(lw.ffn_down_exps->data) < p_min) {
                p_min = static_cast<const uint8_t*>(lw.ffn_down_exps->data);
            }
            g.gu_base   = p_min;
            g.gu_bytes  = lw.moe_expert_stride;
            g.gu_stride = lw.moe_expert_stride;
            g.down_base = nullptr;
            g.down_bytes = 0;
            exp_b = lw.moe_expert_stride;
        } else {
            const size_t dn_bytes = static_cast<size_t>(h) * tensor_row_bytes(lw.ffn_down_exps->type, e_ffn);
            g.down_base   = static_cast<const uint8_t*>(lw.ffn_down_exps->data);
            g.down_bytes  = dn_bytes;
            g.down_stride = dn_bytes;
            exp_b         = dn_bytes;

            if (lw.ffn_gate_up_exps) {
                const size_t gu_bytes = static_cast<size_t>(2u * e_ffn) * tensor_row_bytes(lw.ffn_gate_up_exps->type, h);
                g.gu_base   = static_cast<const uint8_t*>(lw.ffn_gate_up_exps->data);
                g.gu_bytes  = gu_bytes;
                g.gu_stride = gu_bytes;
                exp_b += gu_bytes;
            } else if (lw.ffn_gate_exps && lw.ffn_up_exps) {
                const size_t gb = static_cast<size_t>(e_ffn) * tensor_row_bytes(lw.ffn_gate_exps->type, h);
                const size_t ub = static_cast<size_t>(e_ffn) * tensor_row_bytes(lw.ffn_up_exps->type, h);
                g.gate_base   = static_cast<const uint8_t*>(lw.ffn_gate_exps->data);
                g.gate_bytes  = gb;
                g.gate_stride = gb;
                g.up_base     = static_cast<const uint8_t*>(lw.ffn_up_exps->data);
                g.up_bytes    = ub;
                g.up_stride   = ub;
                exp_b += gb + ub;
            }
        }
        avg_expert_bytes += exp_b;
        ++moe_layer_cnt;
    }
    if (moe_layer_cnt == 0) {
        flash_streaming_moe_ = false;
        return;
    }
    avg_expert_bytes = std::max<size_t>(16384ULL, avg_expert_bytes / moe_layer_cnt);

    uint32_t cap = resident_expert_cap;
    if (cap == 0u) {
        // Reserve ~35% of physical RAM for OS + UI + non-expert hot resident weights + KV cache,
        // dedicating up to ~45% of physical RAM to the global unpartitioned routed-expert page ring.
        const uint64_t phys = query_total_physical_ram_bytes();
        uint64_t page_budget = (phys * 45ULL) / 100ULL;
        if (mem_policy_.tier == PRT_MEM_TIER_4GB_STRICT) {
            page_budget = std::min<uint64_t>(page_budget, 1400ULL * 1024ULL * 1024ULL);
        } else if (mem_policy_.tier == PRT_MEM_TIER_6GB_BALANCED) {
            page_budget = std::min<uint64_t>(page_budget, 2400ULL * 1024ULL * 1024ULL);
        }
        const uint32_t min_cap = std::max<uint32_t>(hp_.n_experts_used * 4u, 32u);
        const uint32_t max_all = hp_.n_layers * hp_.n_experts;
        cap = static_cast<uint32_t>(std::min<uint64_t>(
            max_all,
            std::max<uint64_t>(min_cap, page_budget / avg_expert_bytes)
        ));
    }

    moe_prefetcher_.init(hp_.n_layers, hp_.n_experts, cap, std::move(geom));
    flash_streaming_moe_ = moe_prefetcher_.is_active();
}

// Monotonic Top-K router lookahead (skips `std::exp` softmax since exp is strictly monotonic!):
// Scores `llm_layers_[target_layer].ffn_gate_inp` on `approx_normed_x` (~4 us) and dispatches
// predicted expert IDs in ascending `eid` order to the lock-free SPSC I/O prefetcher.
void EngineImpl::predict_and_submit_moe_lookahead(
    uint32_t target_layer,
    const float* approx_normed_x,
    uint32_t M,
    StaticArena& arena
) noexcept {
    if (!flash_streaming_moe_ || !moe_prefetcher_.is_active() ||
        target_layer >= hp_.n_layers || M == 0 || !approx_normed_x) {
        return;
    }
    const auto& nlw = llm_layers_[target_layer];
    if (!nlw.ffn_gate_inp) return;

    const uint32_t h     = hp_.hidden_dim;
    const uint32_t n_exp = hp_.n_experts;
    const uint32_t top_k = hp_.n_experts_used;
    if (top_k == 0 || n_exp == 0 || top_k > n_exp) return;

    StaticArena::Scope lk_scope(arena);
    // For M == 1 (Decode): score single vector. For M > 1 (Prefill): sample up to 4 evenly spaced rows (incl. tail M-1).
    const uint32_t n_samp = (M == 1u) ? 1u : std::min<uint32_t>(M, 4u);
    float* logits  = arena.alloc_array<float>(static_cast<size_t>(n_samp) * n_exp);
    uint8_t* seen  = arena.alloc_array<uint8_t>(n_exp);
    uint32_t* eids = arena.alloc_array<uint32_t>(n_exp);
    uint32_t* tk_i = arena.alloc_array<uint32_t>(top_k);
    float* tk_v    = arena.alloc_array<float>(top_k);
    if (!logits || !seen || !eids || !tk_i || !tk_v) return;

    if (n_samp == 1u) {
        backend_->matvec(nlw.ffn_gate_inp->type, nlw.ffn_gate_inp->data, approx_normed_x, logits, n_exp, h, arena);
    } else {
        float* x_samp = arena.alloc_array<float>(static_cast<size_t>(n_samp) * h);
        if (!x_samp) return;
        for (uint32_t s = 0; s < n_samp; ++s) {
            const uint32_t m_idx = (s + 1u == n_samp) ? (M - 1u) : ((s * (M - 1u)) / (n_samp - 1u));
            std::memcpy(x_samp + static_cast<size_t>(s) * h,
                        approx_normed_x + static_cast<size_t>(m_idx) * h,
                        static_cast<size_t>(h) * sizeof(float));
        }
        backend_->matmul(nlw.ffn_gate_inp->type, nlw.ffn_gate_inp->data, x_samp, logits, n_samp, n_exp, h, arena);
    }

    std::memset(seen, 0, n_exp);
    for (uint32_t s = 0; s < n_samp; ++s) {
        const float* rl = logits + static_cast<size_t>(s) * n_exp;
        for (uint32_t k = 0; k < top_k; ++k) {
            tk_i[k] = 0u;
            tk_v[k] = -1e30f;
        }
        for (uint32_t e = 0; e < n_exp; ++e) {
            const float v = rl[e];
            if (v > tk_v[top_k - 1u]) {
                uint32_t pos = top_k - 1u;
                while (pos > 0 && v > tk_v[pos - 1u]) {
                    tk_v[pos] = tk_v[pos - 1u];
                    tk_i[pos] = tk_i[pos - 1u];
                    --pos;
                }
                tk_v[pos] = v;
                tk_i[pos] = e;
            }
        }
        for (uint32_t k = 0; k < top_k; ++k) seen[tk_i[k]] = 1u;
    }

    // Emit unique predicted experts in strictly ascending `eid` order (elevator-scan flash sequential I/O!)
    uint32_t n_unique = 0;
    for (uint32_t e = 0; e < n_exp; ++e) {
        if (seen[e]) eids[n_unique++] = e;
    }
    if (n_unique > 0) {
        moe_prefetcher_.submit_lookahead(target_layer, eids, n_unique);
    }
}

// ── Sparse MoE + Gated Shared Expert FFN (Qwen3.5-35B-A3B / Qwen4-35B-A3B) ─
// - Zero-malloc (`StaticArena` only)
// - Async cross-layer `L -> L+1` lookahead prefetch + Global Unpartitioned Exact-LRU cold eviction
// - `M >= 2` Counting-Sort Expert-Major Grouped GEMM + Batched Shared Expert (100% bit-exact with `M == 1`!)
void EngineImpl::run_moe_ffn(
    int32_t layer_idx,
    const LLMLayerWeights& lw,
    const float* x_in,
    float* out_ffn,
    uint32_t M,
    StaticArena& arena
) {
    StaticArena::Scope scope(arena);
    const uint32_t h      = hp_.hidden_dim;
    const uint32_t n_exp  = hp_.n_experts;
    const uint32_t top_k  = hp_.n_experts_used;
    if (M == 0 || top_k == 0 || n_exp == 0 || top_k > n_exp) return;
    const uint32_t e_ffn  = hp_.expert_ffn_dim;
    const uint32_t s_ffn  = hp_.shared_ffn_dim;
    const uint32_t max_ff = std::max(e_ffn, s_ffn);

    // 0. Issue Cross-Layer `L -> L+1` Lookahead BEFORE Layer `L` MoE runs!
    // Gives the sleeping background I/O worker ~4-8 ms of parallel compute overlap
    // (Layer L MoE + Layer L+1 Attention/GDN) to fault in Layer L+1's predicted experts.
    if (flash_streaming_moe_ && layer_idx >= 0 && static_cast<uint32_t>(layer_idx + 1) < hp_.n_layers) {
        predict_and_submit_moe_lookahead(static_cast<uint32_t>(layer_idx + 1), x_in, M, arena);
    }

    float* router_logits  = arena.alloc_array<float>(static_cast<size_t>(M) * n_exp);
    uint32_t* all_sel_ids = arena.alloc_array<uint32_t>(static_cast<size_t>(M) * top_k);
    float* all_sel_w      = arena.alloc_array<float>(static_cast<size_t>(M) * top_k);
    if (!router_logits || !all_sel_ids || !all_sel_w) return;

    if (M == 1u) {
        backend_->matvec(lw.ffn_gate_inp->type, lw.ffn_gate_inp->data, x_in, router_logits, n_exp, h, arena);
    } else {
        backend_->matmul(lw.ffn_gate_inp->type, lw.ffn_gate_inp->data, x_in, router_logits, M, n_exp, h, arena);
    }

    const size_t gate_exp_stride = lw.moe_expert_stride ? lw.moe_expert_stride
        : (lw.ffn_gate_exps ? static_cast<size_t>(e_ffn) * tensor_row_bytes(lw.ffn_gate_exps->type, h) : 0ULL);
    const size_t up_exp_stride   = lw.moe_expert_stride ? lw.moe_expert_stride
        : (lw.ffn_up_exps ? static_cast<size_t>(e_ffn) * tensor_row_bytes(lw.ffn_up_exps->type, h) : 0ULL);
    const size_t gu_exp_stride   = lw.moe_expert_stride ? lw.moe_expert_stride
        : (lw.ffn_gate_up_exps ? static_cast<size_t>(2u * e_ffn) * tensor_row_bytes(lw.ffn_gate_up_exps->type, h) : 0ULL);
    const size_t down_exp_stride = lw.moe_expert_stride ? lw.moe_expert_stride
        : (static_cast<size_t>(h) * tensor_row_bytes(lw.ffn_down_exps->type, e_ffn));

    // 1. Exact Router Softmax + Top-K Selection + F16-clamped Renormalization across all M tokens
    for (uint32_t m = 0; m < M; ++m) {
        float* rl         = router_logits + static_cast<size_t>(m) * n_exp;
        uint32_t* sel_ids = all_sel_ids   + static_cast<size_t>(m) * top_k;
        float* sel_w      = all_sel_w     + static_cast<size_t>(m) * top_k;

        float max_l = rl[0];
        for (uint32_t e = 1; e < n_exp; ++e) if (rl[e] > max_l) max_l = rl[e];
        float sum_e = 0.0f;
        for (uint32_t e = 0; e < n_exp; ++e) {
            rl[e] = std::exp(rl[e] - max_l);
            sum_e += rl[e];
        }
        const float inv_sum = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
        for (uint32_t e = 0; e < n_exp; ++e) rl[e] *= inv_sum;

        for (uint32_t k = 0; k < top_k; ++k) {
            sel_ids[k] = 0u;
            sel_w[k]   = -1.0f;
        }
        for (uint32_t e = 0; e < n_exp; ++e) {
            const float p = rl[e];
            if (p > sel_w[top_k - 1u]) {
                uint32_t pos = top_k - 1u;
                while (pos > 0 && p > sel_w[pos - 1u]) {
                    sel_w[pos]   = sel_w[pos - 1u];
                    sel_ids[pos] = sel_ids[pos - 1u];
                    --pos;
                }
                sel_w[pos]   = p;
                sel_ids[pos] = e;
            }
        }

        float w_sum = 0.0f;
        for (uint32_t k = 0; k < top_k; ++k) w_sum += sel_w[k];
        const float inv_w = hp_.expert_weights_scale / std::max(w_sum, 6.103515625e-5f);
        for (uint32_t k = 0; k < top_k; ++k) sel_w[k] *= inv_w;
    }

    std::memset(out_ffn, 0, static_cast<size_t>(M) * h * sizeof(float));

    // Helper executing one token's routed + shared path (`M == 1` fast path or tiny-arena fallback)
    auto run_single_token_routed = [&](uint32_t m_idx) {
        StaticArena::Scope s1(arena);
        const float* xm         = x_in        + static_cast<size_t>(m_idx) * h;
        float* om               = out_ffn     + static_cast<size_t>(m_idx) * h;
        const uint32_t* sel_ids = all_sel_ids + static_cast<size_t>(m_idx) * top_k;
        const float* sel_w      = all_sel_w   + static_cast<size_t>(m_idx) * top_k;

        if (flash_streaming_moe_ && layer_idx >= 0) {
            moe_prefetcher_.on_decode_experts(static_cast<uint32_t>(layer_idx), sel_ids, top_k);
        }

        ComputeBackend::MoeRoutedDesc md {};
        md.gate_type          = lw.ffn_gate_exps    ? lw.ffn_gate_exps->type    : TensorType::F32;
        md.gate_data          = lw.ffn_gate_exps    ? lw.ffn_gate_exps->data    : nullptr;
        md.gate_exp_stride    = gate_exp_stride;
        md.up_type            = lw.ffn_up_exps      ? lw.ffn_up_exps->type      : TensorType::F32;
        md.up_data            = lw.ffn_up_exps      ? lw.ffn_up_exps->data      : nullptr;
        md.up_exp_stride      = up_exp_stride;
        md.gate_up_type       = lw.ffn_gate_up_exps ? lw.ffn_gate_up_exps->type : TensorType::F32;
        md.gate_up_data       = lw.ffn_gate_up_exps ? lw.ffn_gate_up_exps->data : nullptr;
        md.gate_up_exp_stride = gu_exp_stride;
        md.down_type          = lw.ffn_down_exps->type;
        md.down_data          = lw.ffn_down_exps->data;
        md.down_exp_stride    = down_exp_stride;
        md.top_k              = top_k;
        md.expert_ids         = sel_ids;
        md.expert_weights     = sel_w;
        md.e_ffn              = e_ffn;
        md.hidden_dim         = h;
        if (!backend_->matvec_moe_routed(md, xm, om, arena)) {
            float* gate_tmp = arena.alloc_array<float>(static_cast<size_t>(e_ffn) * 2u);
            float* up_tmp   = gate_tmp ? (gate_tmp + e_ffn) : nullptr;
            float* act_tmp  = arena.alloc_array<float>(e_ffn);
            float* exp_out  = arena.alloc_array<float>(h);
            if (!gate_tmp || !act_tmp || !exp_out) return;
            for (uint32_t k = 0; k < top_k; ++k) {
                const uint32_t eid = sel_ids[k];
                if (lw.ffn_gate_up_exps) {
                    const auto* wgu = static_cast<const uint8_t*>(lw.ffn_gate_up_exps->data) + size_t(eid) * gu_exp_stride;
                    backend_->matvec(lw.ffn_gate_up_exps->type, wgu, xm, gate_tmp, 2u * e_ffn, h, arena);
                } else {
                    const auto* wg = static_cast<const uint8_t*>(lw.ffn_gate_exps->data) + size_t(eid) * gate_exp_stride;
                    const auto* wu = static_cast<const uint8_t*>(lw.ffn_up_exps->data)   + size_t(eid) * up_exp_stride;
                    if (lw.ffn_gate_exps->type == lw.ffn_up_exps->type) {
                        backend_->matvec_pair(lw.ffn_gate_exps->type, wg, wu, xm, gate_tmp, up_tmp, e_ffn, e_ffn, h, arena);
                    } else {
                        backend_->matvec(lw.ffn_gate_exps->type, wg, xm, gate_tmp, e_ffn, h, arena);
                        backend_->matvec(lw.ffn_up_exps->type,   wu, xm, up_tmp,   e_ffn, h, arena);
                    }
                }
                backend_->swiglu(gate_tmp, lw.ffn_gate_up_exps ? (gate_tmp + e_ffn) : up_tmp, act_tmp, e_ffn);
                const auto* wd = static_cast<const uint8_t*>(lw.ffn_down_exps->data) + size_t(eid) * down_exp_stride;
                backend_->matvec(lw.ffn_down_exps->type, wd, act_tmp, exp_out, h, e_ffn, arena);
                vec_add_scaled_inplace(om, exp_out, sel_w[k], h);
            }
        }
    };

    // 2. Routed Experts Execution:
    //    - M == 1: Fused `matvec_moe_routed` + resident-aware async LRU touch
    //    - M >= 2 (Prefill & M=2..4 Speculative/MTP verify): Counting-Sort Expert-Major Grouped GEMM!
    if (M == 1u) {
        run_single_token_routed(0u);
    } else {
        // Optional single-FastRPC batched MoE offload (Qualcomm Hexagon HTP v2 plugin bridge)
        bool htp_batch_done = false;
        {
            ComputeBackend::MoeRoutedDesc bmd {};
            bmd.gate_type          = lw.ffn_gate_exps    ? lw.ffn_gate_exps->type    : TensorType::F32;
            bmd.gate_data          = lw.ffn_gate_exps    ? lw.ffn_gate_exps->data    : nullptr;
            bmd.gate_exp_stride    = gate_exp_stride;
            bmd.up_type            = lw.ffn_up_exps      ? lw.ffn_up_exps->type      : TensorType::F32;
            bmd.up_data            = lw.ffn_up_exps      ? lw.ffn_up_exps->data      : nullptr;
            bmd.up_exp_stride      = up_exp_stride;
            bmd.gate_up_type       = lw.ffn_gate_up_exps ? lw.ffn_gate_up_exps->type : TensorType::F32;
            bmd.gate_up_data       = lw.ffn_gate_up_exps ? lw.ffn_gate_up_exps->data : nullptr;
            bmd.gate_up_exp_stride = gu_exp_stride;
            bmd.down_type          = lw.ffn_down_exps->type;
            bmd.down_data          = lw.ffn_down_exps->data;
            bmd.down_exp_stride    = down_exp_stride;
            bmd.top_k              = top_k;
            bmd.expert_ids         = all_sel_ids;
            bmd.expert_weights     = all_sel_w;
            bmd.e_ffn              = e_ffn;
            bmd.hidden_dim         = h;
            htp_batch_done = backend_->matmul_moe_routed_batch(bmd, M, x_in, out_ffn, arena);
        }
        if (!htp_batch_done) {
        // Adapt tile size (up to 32 tokens) to fit comfortably inside remaining StaticArena headroom.
        const size_t avail_b = (arena.capacity() > arena.used() + 262144ULL)
            ? (arena.capacity() - arena.used() - 262144ULL)
            : 0ULL;
        const size_t per_tile_tok_b = (static_cast<size_t>(top_k + 2u) * h + 3ULL * e_ffn + 2ULL * top_k) * sizeof(float);
        uint32_t m_tile = std::min<uint32_t>(M, 32u);
        if (per_tile_tok_b > 0 && avail_b / per_tile_tok_b < m_tile) {
            m_tile = static_cast<uint32_t>(avail_b / per_tile_tok_b);
        }

        if (m_tile < 2u) {
            for (uint32_t m = 0; m < M; ++m) run_single_token_routed(m);
        } else {
            for (uint32_t m0 = 0; m0 < M; m0 += m_tile) {
                StaticArena::Scope tile_sc(arena);
                const uint32_t tm = std::min(m_tile, M - m0);
                const uint32_t n_assign = tm * top_k;

                uint32_t* counts      = arena.alloc_array<uint32_t>(n_exp);
                uint32_t* offsets     = arena.alloc_array<uint32_t>(n_exp + 1u);
                uint32_t* cursors     = arena.alloc_array<uint32_t>(n_exp);
                uint32_t* bucket_tok  = arena.alloc_array<uint32_t>(n_assign);
                uint32_t* bucket_slot = arena.alloc_array<uint32_t>(n_assign);
                uint32_t* active_eids = arena.alloc_array<uint32_t>(n_exp);
                float* slot_out       = arena.alloc_array<float>(static_cast<size_t>(n_assign) * h);
                float* x_gather       = arena.alloc_array<float>(static_cast<size_t>(tm) * h);
                float* gu_buf         = arena.alloc_array<float>(static_cast<size_t>(tm) * 2u * e_ffn);
                float* act_buf        = arena.alloc_array<float>(static_cast<size_t>(tm) * e_ffn);
                float* exp_buf        = arena.alloc_array<float>(static_cast<size_t>(tm) * h);
                if (!counts || !offsets || !cursors || !bucket_tok || !bucket_slot || !active_eids ||
                    !slot_out || !x_gather || !gu_buf || !act_buf || !exp_buf) {
                    for (uint32_t tl = 0; tl < tm; ++tl) run_single_token_routed(m0 + tl);
                    continue;
                }

                // 2a. Two-pass Counting Sort by `eid = 0 .. n_exp - 1`
                std::memset(counts, 0, static_cast<size_t>(n_exp) * sizeof(uint32_t));
                for (uint32_t tl = 0; tl < tm; ++tl) {
                    const uint32_t* sids = all_sel_ids + static_cast<size_t>(m0 + tl) * top_k;
                    for (uint32_t k = 0; k < top_k; ++k) ++counts[sids[k]];
                }
                offsets[0] = 0u;
                uint32_t n_active = 0u;
                for (uint32_t e = 0; e < n_exp; ++e) {
                    offsets[e + 1u] = offsets[e] + counts[e];
                    cursors[e]      = offsets[e];
                    if (counts[e] > 0u) active_eids[n_active++] = e;
                }
                for (uint32_t tl = 0; tl < tm; ++tl) {
                    const uint32_t* sids = all_sel_ids + static_cast<size_t>(m0 + tl) * top_k;
                    for (uint32_t k = 0; k < top_k; ++k) {
                        const uint32_t pos = cursors[sids[k]]++;
                        bucket_tok[pos]    = tl;
                        bucket_slot[pos]   = k;
                    }
                }

                // 2b. Elevator-scan ascending-`eid` prefetch + Prefill Tail 32-token global LRU warm-up!
                if (flash_streaming_moe_ && layer_idx >= 0 && n_active > 0u) {
                    const bool is_tail_tile = (m0 + tm == M);
                    moe_prefetcher_.submit_batch_union(static_cast<uint32_t>(layer_idx), active_eids, n_active, is_tail_tile);
                }

                // 2c. Execute each active expert ONCE across all `B_e` tokens routed to it!
                for (uint32_t ai = 0; ai < n_active; ++ai) {
                    const uint32_t eid = active_eids[ai];
                    const uint32_t off = offsets[eid];
                    const uint32_t be  = counts[eid];
                    const auto* wd     = static_cast<const uint8_t*>(lw.ffn_down_exps->data) + static_cast<size_t>(eid) * down_exp_stride;

                    if (be == 1u) {
                        const uint32_t tl  = bucket_tok[off];
                        const uint32_t sl  = bucket_slot[off];
                        const float* xm    = x_in + static_cast<size_t>(m0 + tl) * h;
                        float* dst_slot    = slot_out + (static_cast<size_t>(tl) * top_k + sl) * h;
                        if (lw.ffn_gate_up_exps) {
                            const auto* wgu = static_cast<const uint8_t*>(lw.ffn_gate_up_exps->data) + static_cast<size_t>(eid) * gu_exp_stride;
                            backend_->matvec(lw.ffn_gate_up_exps->type, wgu, xm, gu_buf, 2u * e_ffn, h, arena);
                            backend_->swiglu(gu_buf, gu_buf + e_ffn, act_buf, e_ffn);
                        } else {
                            const auto* wg = static_cast<const uint8_t*>(lw.ffn_gate_exps->data) + static_cast<size_t>(eid) * gate_exp_stride;
                            const auto* wu = static_cast<const uint8_t*>(lw.ffn_up_exps->data)   + static_cast<size_t>(eid) * up_exp_stride;
                            float* up_b = gu_buf + e_ffn;
                            if (lw.ffn_gate_exps->type == lw.ffn_up_exps->type) {
                                backend_->matvec_pair(lw.ffn_gate_exps->type, wg, wu, xm, gu_buf, up_b, e_ffn, e_ffn, h, arena);
                            } else {
                                backend_->matvec(lw.ffn_gate_exps->type, wg, xm, gu_buf, e_ffn, h, arena);
                                backend_->matvec(lw.ffn_up_exps->type,   wu, xm, up_b,   e_ffn, h, arena);
                            }
                            backend_->swiglu(gu_buf, up_b, act_buf, e_ffn);
                        }
                        backend_->matvec(lw.ffn_down_exps->type, wd, act_buf, dst_slot, h, e_ffn, arena);
                    } else {
                        for (uint32_t b = 0; b < be; ++b) {
                            std::memcpy(x_gather + static_cast<size_t>(b) * h,
                                        x_in + static_cast<size_t>(m0 + bucket_tok[off + b]) * h,
                                        static_cast<size_t>(h) * sizeof(float));
                        }
                        if (lw.ffn_gate_up_exps) {
                            const auto* wgu = static_cast<const uint8_t*>(lw.ffn_gate_up_exps->data) + static_cast<size_t>(eid) * gu_exp_stride;
                            backend_->matmul(lw.ffn_gate_up_exps->type, wgu, x_gather, gu_buf, be, 2u * e_ffn, h, arena);
                            for (uint32_t b = 0; b < be; ++b) {
                                const float* gr = gu_buf + static_cast<size_t>(b) * 2u * e_ffn;
                                backend_->swiglu(gr, gr + e_ffn, act_buf + static_cast<size_t>(b) * e_ffn, e_ffn);
                            }
                        } else {
                            const auto* wg = static_cast<const uint8_t*>(lw.ffn_gate_exps->data) + static_cast<size_t>(eid) * gate_exp_stride;
                            const auto* wu = static_cast<const uint8_t*>(lw.ffn_up_exps->data)   + static_cast<size_t>(eid) * up_exp_stride;
                            float* up_b = gu_buf + static_cast<size_t>(be) * e_ffn;
                            backend_->matmul(lw.ffn_gate_exps->type, wg, x_gather, gu_buf, be, e_ffn, h, arena);
                            backend_->matmul(lw.ffn_up_exps->type,   wu, x_gather, up_b,   be, e_ffn, h, arena);
                            backend_->swiglu(gu_buf, up_b, act_buf, be * e_ffn);
                        }
                        backend_->matmul(lw.ffn_down_exps->type, wd, act_buf, exp_buf, be, h, e_ffn, arena);
                        for (uint32_t b = 0; b < be; ++b) {
                            const uint32_t tl = bucket_tok[off + b];
                            const uint32_t sl = bucket_slot[off + b];
                            std::memcpy(slot_out + (static_cast<size_t>(tl) * top_k + sl) * h,
                                        exp_buf + static_cast<size_t>(b) * h,
                                        static_cast<size_t>(h) * sizeof(float));
                        }
                    }
                }

                // 2d. Deterministic reduction in canonical `k = 0 .. top_k - 1` order (matches `M == 1` bit-exact!)
                for (uint32_t tl = 0; tl < tm; ++tl) {
                    float* om          = out_ffn   + static_cast<size_t>(m0 + tl) * h;
                    const float* sel_w = all_sel_w + static_cast<size_t>(m0 + tl) * top_k;
                    for (uint32_t k = 0; k < top_k; ++k) {
                        vec_add_scaled_inplace(om, slot_out + (static_cast<size_t>(tl) * top_k + k) * h, sel_w[k], h);
                    }
                }
            }
        }
        } // !htp_batch_done
    }

    // 3. Hoisted Batched Gated Shared Expert (Qwen3.5-MoE & Qwen4 — sweeps shared weights ONCE instead of M times!)
    if (lw.ffn_up_shexp && lw.ffn_gate_shexp && lw.ffn_down_shexp) {
        if (M == 1u) {
            float* gate_tmp = arena.alloc_array<float>(static_cast<size_t>(max_ff) * 2u);
            float* up_tmp   = gate_tmp ? (gate_tmp + max_ff) : nullptr;
            float* act_tmp  = arena.alloc_array<float>(max_ff);
            float* exp_out  = arena.alloc_array<float>(h);
            if (!gate_tmp || !act_tmp || !exp_out) return;
            float sh_scale = 1.0f;
            if (lw.ffn_gate_inp_shexp) {
                float sg = 0.0f;
                backend_->matvec(lw.ffn_gate_inp_shexp->type, lw.ffn_gate_inp_shexp->data, x_in, &sg, 1, h, arena);
                sh_scale = 1.0f / (1.0f + std::exp(-sg));
            }
            if (lw.ffn_gate_shexp->type == lw.ffn_up_shexp->type) {
                backend_->matvec_pair(lw.ffn_gate_shexp->type, lw.ffn_gate_shexp->data, lw.ffn_up_shexp->data,
                                      x_in, gate_tmp, up_tmp, s_ffn, s_ffn, h, arena);
            } else {
                backend_->matvec(lw.ffn_gate_shexp->type, lw.ffn_gate_shexp->data, x_in, gate_tmp, s_ffn, h, arena);
                backend_->matvec(lw.ffn_up_shexp->type,   lw.ffn_up_shexp->data,   x_in, up_tmp,   s_ffn, h, arena);
            }
            backend_->swiglu(gate_tmp, up_tmp, act_tmp, s_ffn);
            backend_->matvec(lw.ffn_down_shexp->type, lw.ffn_down_shexp->data, act_tmp, exp_out, h, s_ffn, arena);
            vec_add_scaled_inplace(out_ffn, exp_out, sh_scale, h);
        } else {
            const uint32_t s_tile = std::min<uint32_t>(M, 64u);
            for (uint32_t s0 = 0; s0 < M; s0 += s_tile) {
                StaticArena::Scope sh_sc(arena);
                const uint32_t sm = std::min(s_tile, M - s0);
                const float* xs   = x_in + static_cast<size_t>(s0) * h;
                float* sh_g       = arena.alloc_array<float>(static_cast<size_t>(sm) * s_ffn);
                float* sh_u       = arena.alloc_array<float>(static_cast<size_t>(sm) * s_ffn);
                float* sh_a       = arena.alloc_array<float>(static_cast<size_t>(sm) * s_ffn);
                float* sh_o       = arena.alloc_array<float>(static_cast<size_t>(sm) * h);
                float* sh_sc_buf  = arena.alloc_array<float>(sm);
                if (!sh_g || !sh_u || !sh_a || !sh_o || !sh_sc_buf) break;

                if (lw.ffn_gate_inp_shexp) {
                    if (sm == 1u) backend_->matvec(lw.ffn_gate_inp_shexp->type, lw.ffn_gate_inp_shexp->data, xs, sh_sc_buf, 1, h, arena);
                    else          backend_->matmul(lw.ffn_gate_inp_shexp->type, lw.ffn_gate_inp_shexp->data, xs, sh_sc_buf, sm, 1, h, arena);
                    for (uint32_t t = 0; t < sm; ++t) sh_sc_buf[t] = 1.0f / (1.0f + std::exp(-sh_sc_buf[t]));
                } else {
                    for (uint32_t t = 0; t < sm; ++t) sh_sc_buf[t] = 1.0f;
                }

                if (sm == 1u) {
                    if (lw.ffn_gate_shexp->type == lw.ffn_up_shexp->type) {
                        backend_->matvec_pair(lw.ffn_gate_shexp->type, lw.ffn_gate_shexp->data, lw.ffn_up_shexp->data,
                                              xs, sh_g, sh_u, s_ffn, s_ffn, h, arena);
                    } else {
                        backend_->matvec(lw.ffn_gate_shexp->type, lw.ffn_gate_shexp->data, xs, sh_g, s_ffn, h, arena);
                        backend_->matvec(lw.ffn_up_shexp->type,   lw.ffn_up_shexp->data,   xs, sh_u, s_ffn, h, arena);
                    }
                    backend_->swiglu(sh_g, sh_u, sh_a, s_ffn);
                    backend_->matvec(lw.ffn_down_shexp->type, lw.ffn_down_shexp->data, sh_a, sh_o, h, s_ffn, arena);
                } else {
                    backend_->matmul(lw.ffn_gate_shexp->type, lw.ffn_gate_shexp->data, xs, sh_g, sm, s_ffn, h, arena);
                    backend_->matmul(lw.ffn_up_shexp->type,   lw.ffn_up_shexp->data,   xs, sh_u, sm, s_ffn, h, arena);
                    backend_->swiglu(sh_g, sh_u, sh_a, sm * s_ffn);
                    backend_->matmul(lw.ffn_down_shexp->type, lw.ffn_down_shexp->data, sh_a, sh_o, sm, h, s_ffn, arena);
                }
                for (uint32_t t = 0; t < sm; ++t) {
                    vec_add_scaled_inplace(out_ffn + static_cast<size_t>(s0 + t) * h,
                                           sh_o + static_cast<size_t>(t) * h, sh_sc_buf[t], h);
                }
            }
        }
    }
}

// ── Qwen4 PLE N-gram Hash Table Gather (0 mallocs, ~1.1 KB/tok from mmap) ──
void EngineImpl::gather_ple_embeddings(
    const uint32_t* batch_token_ids,
    uint32_t M,
    QuantizedKVCache& kv,
    float* out_ple_emb
) const noexcept {
    if (!hp_.has_ple || !per_layer_tok_embd_ || M == 0) return;
    const uint32_t ngram    = hp_.ple_ngram_size;
    const uint32_t per_gram = hp_.ple_heads_per_ngram;
    const uint32_t n_heads  = hp_.ple_n_heads;
    const uint32_t head_dim = hp_.ple_head_dim;
    const uint32_t ple_dim  = n_heads * head_dim;
    const uint32_t n_prev   = ngram - 1u;
    const int32_t eos       = hp_.ple_eos_token_id;
    const int32_t embd_tok  = hp_.ple_image_token_id != 0 ? hp_.ple_image_token_id : eos;

    int32_t* prev = kv.ple_prev_tokens(); // oldest-first [n_prev]
    auto tok_at = [&](uint32_t idx) -> int32_t {
        return batch_token_ids ? static_cast<int32_t>(batch_token_ids[idx]) : embd_tok;
    };

    for (uint32_t i = 0; i < M; ++i) {
        int64_t ctx[4] = {};
        ctx[0] = static_cast<int64_t>(tok_at(i));
        bool cut = false;
        for (uint32_t s = 1; s < ngram; ++s) {
            int32_t t = -1;
            if (!cut) {
                if (i >= s) {
                    t = tok_at(i - s);
                } else {
                    const uint32_t back = s - i; // 1..n_prev
                    t = (back <= n_prev) ? prev[n_prev - back] : -1;
                }
            }
            cut = cut || (t < 0) || (t == eos);
            ctx[s] = static_cast<int64_t>(cut ? eos : t);
        }

        float* dst_tok = out_ple_emb + static_cast<size_t>(i) * ple_dim;
        for (uint32_t n = 2; n <= ngram; ++n) {
            uint64_t mixed = static_cast<uint64_t>(ctx[0]) * hp_.ple_multipliers[0];
            for (uint32_t j = 1; j < n; ++j) {
                mixed ^= static_cast<uint64_t>(ctx[j]) * hp_.ple_multipliers[j];
            }
            const uint32_t base = (n - 2u) * per_gram;
            for (uint32_t g = 0; g < per_gram; ++g) {
                const uint32_t hi  = base + g;
                const uint32_t row = static_cast<uint32_t>(
                    (mixed % static_cast<uint64_t>(hp_.ple_head_vocab_sizes[hi])) + hp_.ple_head_offsets[hi]
                );
                float* dst_h = dst_tok + static_cast<size_t>(hi) * head_dim;
                read_tensor_row_to_f32(*per_layer_tok_embd_, row, head_dim, dst_h);
                if (per_layer_tok_embd_scale_ != 1.0f) {
                    for (uint32_t d = 0; d < head_dim; ++d) dst_h[d] *= per_layer_tok_embd_scale_;
                }
            }
        }
    }

    // Update rolling predecessor token history [oldest .. newest]
    if (n_prev > 0) {
        if (M >= n_prev) {
            for (uint32_t k = 0; k < n_prev; ++k) prev[k] = tok_at(M - n_prev + k);
        } else {
            for (uint32_t k = 0; k + M < n_prev; ++k) prev[k] = prev[k + M];
            for (uint32_t k = 0; k < M; ++k) prev[n_prev - M + k] = tok_at(k);
        }
    }
}

// ── Qwen4 QSA 32K Sparse Attention CPU Helper (zero-malloc, bit-exact with Metal) ─
static void run_qsa_gqa_cpu(
    ComputeBackend& backend,
    const ModelHyperparams& hp,
    const LLMLayerWeights& lw,
    uint32_t slot,
    const float* cur_in,
    const float* q_buf,
    const float* k_buf,
    const float* v_buf,
    float* attn_out,
    uint32_t M,
    uint32_t start_pos,
    uint32_t rope_base,
    const float* inv_freq,
    QuantizedKVCache& kv,
    StaticArena& arena
) {
    const uint32_t h     = hp.hidden_dim;
    const uint32_t nh    = hp.n_heads;
    const uint32_t nkv   = hp.n_kv_heads;
    const uint32_t hd    = hp.head_dim;
    const float attn_sc  = (hp.rope_yarn_attn_factor * hp.rope_yarn_attn_factor) / std::sqrt(static_cast<float>(hd));
    const uint32_t kpool = hp.indexer_kpool;
    const uint32_t idx_d = hp.indexer_head_size;
    const uint32_t idx_h = hp.indexer_n_head;
    const bool has_qsa   = (kpool > 1u && idx_d > 0 && idx_h > 0 &&
                            lw.index_k_proj && lw.index_q_proj && lw.index_k_norm && lw.index_q_norm &&
                            kv.raw_qsa_mmap_base() != nullptr && slot < kv.qsa_num_layers());
    if (!has_qsa) {
        backend.gqa_attention_q8kv(slot, q_buf, k_buf, v_buf, attn_out, M, start_pos, nh, nkv, hd, attn_sc, kv, arena);
        return;
    }

    StaticArena::Scope qsa_sc(arena);
    const uint32_t rope_dims = hp.rope_dims ? hp.rope_dims : hd;
    const uint32_t half_rot  = rope_dims / 2u;
    const int32_t rope_delta = static_cast<int32_t>(rope_base) - static_cast<int32_t>(start_pos);

    // 1. Always project raw indexer K and populate completed k-pools [p_first .. p_end)
    float* k_raw = arena.alloc_array<float>(size_t(M) * idx_d);
    if (!k_raw) {
        backend.gqa_attention_q8kv(slot, q_buf, k_buf, v_buf, attn_out, M, start_pos, nh, nkv, hd, attn_sc, kv, arena);
        return;
    }
    if (M == 1) backend.matvec(lw.index_k_proj->type, lw.index_k_proj->data, cur_in, k_raw, idx_d, h, arena);
    else        backend.matmul(lw.index_k_proj->type, lw.index_k_proj->data, cur_in, k_raw, M, idx_d, h, arena);

    const uint32_t p_first = start_pos / kpool;
    const uint32_t p_end   = (start_pos + M) / kpool;
    const float inv_kp     = 1.0f / static_cast<float>(kpool);
    const auto* knw        = static_cast<const float*>(lw.index_k_norm->data);
    float kp_f32[256];
    for (uint32_t pid = p_first; pid < p_end; ++pid) {
        std::memset(kp_f32, 0, size_t(idx_d) * sizeof(float));
        for (uint32_t k = 0; k < kpool; ++k) {
            const uint32_t t_pos = pid * kpool + k;
            const float* kr = (t_pos >= start_pos)
                ? (k_raw + size_t(t_pos - start_pos) * idx_d)
                : kv.qsa_k_raw(slot, t_pos);
            for (uint32_t i = 0; i < idx_d; ++i) kp_f32[i] += kr[i];
        }
        float ss = 0.0f;
        for (uint32_t i = 0; i < idx_d; ++i) { kp_f32[i] *= inv_kp; ss += kp_f32[i] * kp_f32[i]; }
        const float inv = 1.0f / std::sqrt(ss / static_cast<float>(idx_d) + hp.rms_eps);
        for (uint32_t i = 0; i < idx_d; ++i) kp_f32[i] *= inv * knw[i];
        const float pos = static_cast<float>(static_cast<int32_t>(pid * kpool) + rope_delta);
        for (uint32_t i = 0; i < half_rot; ++i) {
            const float ang = pos * inv_freq[i];
            const float c = std::cos(ang), sn = std::sin(ang);
            const float x0 = kp_f32[i], x1 = kp_f32[i + half_rot];
            kp_f32[i]            = x0 * c - x1 * sn;
            kp_f32[i + half_rot] = x0 * sn + x1 * c;
        }
        uint16_t* kp_dst = kv.qsa_k_pool_f16(slot, pid);
        for (uint32_t i = 0; i < idx_d; ++i) kp_dst[i] = fp32_to_fp16(kp_f32[i]);
    }
    // Persist latest <=512 raw indexer keys into the compact modular ring for future uncompleted pools & MTP rollback.
    const uint32_t ring_cap = kv.qsa_raw_ring_cap();
    const uint32_t m_save0  = (M > ring_cap) ? (M - ring_cap) : 0u;
    for (uint32_t m = m_save0; m < M; ++m) {
        std::memcpy(kv.qsa_k_raw(slot, start_pos + m), k_raw + size_t(m) * idx_d, size_t(idx_d) * sizeof(float));
    }

    // 2. Fast-path dense GQA whenever every token in this batch has n_complete_pools <= n_top_pool!
    const uint32_t n_top_pool = std::max<uint32_t>(1u, hp.indexer_top_k / kpool);
    if ((start_pos + M) / kpool <= n_top_pool) {
        backend.gqa_attention_q8kv(slot, q_buf, k_buf, v_buf, attn_out, M, start_pos, nh, nkv, hd, attn_sc, kv, arena);
        return;
    }

    // 3. Sparse QSA path: write KV batch, score k_pool per token, select top-n_top_pool, run quantized GQA
    kv.write_kv_batch(slot, start_pos, M, k_buf, v_buf);
    float* q_idx = arena.alloc_array<float>(size_t(M) * idx_h * idx_d);
    const uint32_t max_pools_batch = (start_pos + M) / kpool;
    float* scores    = arena.alloc_array<float>(max_pools_batch);
    uint32_t* porder = arena.alloc_array<uint32_t>(max_pools_batch);
    uint32_t* cells  = arena.alloc_array<uint32_t>(n_top_pool * kpool + kpool);
    float* weights   = arena.alloc_array<float>(std::max<uint32_t>(start_pos + M, n_top_pool * kpool + kpool));
    if (!q_idx || !scores || !porder || !cells || !weights) {
        backend.gqa_attention_q8kv(slot, q_buf, k_buf, v_buf, attn_out, M, start_pos, nh, nkv, hd, attn_sc, kv, arena);
        return;
    }
    if (M == 1) backend.matvec(lw.index_q_proj->type, lw.index_q_proj->data, cur_in, q_idx, idx_h * idx_d, h, arena);
    else        backend.matmul(lw.index_q_proj->type, lw.index_q_proj->data, cur_in, q_idx, M, idx_h * idx_d, h, arena);
    const auto* qnw = static_cast<const float*>(lw.index_q_norm->data);
    backend.rmsnorm(q_idx, qnw, q_idx, M * idx_h, idx_d, hp.rms_eps);
    for (uint32_t m = 0; m < M; ++m) {
        const float pos = static_cast<float>(rope_base + m);
        for (uint32_t ih = 0; ih < idx_h; ++ih) {
            float* qh = q_idx + (size_t(m) * idx_h + ih) * idx_d;
            for (uint32_t i = 0; i < half_rot; ++i) {
                const float ang = pos * inv_freq[i];
                const float c = std::cos(ang), sn = std::sin(ang);
                const float x0 = qh[i], x1 = qh[i + half_rot];
                qh[i]            = x0 * c - x1 * sn;
                qh[i + half_rot] = x0 * sn + x1 * c;
            }
        }
    }

    const float inv_sqrt_idx = 1.0f / std::sqrt(static_cast<float>(idx_d));
    const uint32_t bph       = kv.blocks_per_head();
    const uint32_t g_ratio   = nh / nkv;
    const bool is_q4         = kv.is_q4_kv();
    const bool is_t3_2zone   = kv.is_turbo3_2zone_kv();
    const bool is_turbo3     = kv.is_turbo3_kv();
    const bool is_k8v3       = kv.is_k8v3_kv();
    const bool v_turbo3      = is_turbo3 || is_k8v3;
    float* q_rot_buf         = (is_turbo3 || is_t3_2zone) ? arena.alloc_array<float>(hd) : nullptr;
    float* o_z1_buf          = is_t3_2zone ? arena.alloc_array<float>(hd) : nullptr;
    float* o_z2_buf          = is_t3_2zone ? arena.alloc_array<float>(hd) : nullptr;
    float* w_z2_buf          = is_t3_2zone ? arena.alloc_array<float>(std::max<uint32_t>(start_pos + M, n_top_pool * kpool + kpool)) : nullptr;

    for (uint32_t m = 0; m < M; ++m) {
        const uint32_t q_pos      = start_pos + m;
        const uint32_t causal_len = q_pos + 1u;
        const uint32_t n_pool     = causal_len / kpool;
        uint32_t n_cells          = 0;
        const bool sparse_m       = (n_pool > n_top_pool);
        if (sparse_m) {
            const float* qm = q_idx + size_t(m) * idx_h * idx_d;
            for (uint32_t pid = 0; pid < n_pool; ++pid) {
                const uint16_t* kp = kv.qsa_k_pool_f16(slot, pid);
                float sc = 0.0f;
                for (uint32_t ih = 0; ih < idx_h; ++ih) {
                    const float* qh = qm + size_t(ih) * idx_d;
                    const float dp = dot_fp32_fp16_row(qh, kp, idx_d);
                    if (dp > 0.0f) sc += dp;
                }
                scores[pid] = sc * inv_sqrt_idx;
                porder[pid] = pid;
            }
            auto cmp = [&](uint32_t a, uint32_t b) {
                if (scores[a] != scores[b]) return scores[a] > scores[b];
                return a < b;
            };
            std::nth_element(porder, porder + n_top_pool, porder + n_pool, cmp);
            std::sort(porder, porder + n_top_pool);
            for (uint32_t k = 0; k < n_top_pool; ++k) {
                const uint32_t base_p = porder[k] * kpool;
                for (uint32_t j = 0; j < kpool; ++j) cells[n_cells++] = base_p + j;
            }
            for (uint32_t p = n_pool * kpool; p < causal_len; ++p) cells[n_cells++] = p;
        } else {
            n_cells = causal_len;
        }

        for (uint32_t hh = 0; hh < nh; ++hh) {
            const uint32_t kv_h = hh / g_ratio;
            const float* qh_raw = q_buf + (size_t(m) * nh + hh) * hd;
            float* oh           = attn_out + (size_t(m) * nh + hh) * hd;

            if (is_t3_2zone && q_rot_buf && o_z1_buf && o_z2_buf && w_z2_buf) {
                std::memcpy(q_rot_buf, qh_raw, size_t(hd) * sizeof(float));
                turbo3_rht_forward_inplace(q_rot_buf, hd);
                const float neg_inf = -std::numeric_limits<float>::infinity();
                float max1 = neg_inf, max2 = neg_inf;
                uint32_t nz1 = 0, nz2 = 0;
                for (uint32_t ci = 0; ci < n_cells; ++ci) {
                    const uint32_t pos = sparse_m ? cells[ci] : ci;
                    if (kv.has_exact_fp16_kv(pos, q_pos)) {
                        const float sc = dot_fp32_fp16_row(qh_raw, kv.exact_k_fp16(slot, pos, q_pos, kv_h), hd) * attn_sc;
                        weights[ci] = sc;
                        if (sc > max1) max1 = sc;
                        ++nz1;
                    } else {
                        const float sc = dot_fp32_turbo3(q_rot_buf, kv.k_blocks_turbo3(slot, pos, kv_h), bph) * attn_sc;
                        w_z2_buf[ci] = sc;
                        if (sc > max2) max2 = sc;
                        ++nz2;
                    }
                }
                float sum1 = 0.0f, sum2 = 0.0f;
                for (uint32_t ci = 0; ci < n_cells; ++ci) {
                    const uint32_t pos = sparse_m ? cells[ci] : ci;
                    if (kv.has_exact_fp16_kv(pos, q_pos)) {
                        weights[ci] = std::exp(weights[ci] - max1);
                        sum1 += weights[ci];
                    } else {
                        w_z2_buf[ci] = std::exp(w_z2_buf[ci] - max2);
                        sum2 += w_z2_buf[ci];
                    }
                }
                std::memset(o_z1_buf, 0, size_t(hd) * sizeof(float));
                std::memset(o_z2_buf, 0, size_t(hd) * sizeof(float));
                const float inv1 = (nz1 > 0 && sum1 > 0.0f) ? (1.0f / std::max(1e-30f, sum1)) : 0.0f;
                const float inv2 = (nz2 > 0 && sum2 > 0.0f) ? (1.0f / std::max(1e-30f, sum2)) : 0.0f;
                for (uint32_t ci = 0; ci < n_cells; ++ci) {
                    const uint32_t pos = sparse_m ? cells[ci] : ci;
                    if (kv.has_exact_fp16_kv(pos, q_pos)) {
                        axpy_fp16_to_fp32(o_z1_buf, kv.exact_v_fp16(slot, pos, q_pos, kv_h), weights[ci] * inv1, hd);
                    } else {
                        axpy_turbo3_fp32(o_z2_buf, kv.v_blocks_turbo3(slot, pos, kv_h), w_z2_buf[ci] * inv2, bph);
                    }
                }
                if (nz2 > 0) turbo3_rht_inverse_inplace(o_z2_buf, hd);
                const float lse1 = (nz1 > 0 && sum1 > 0.0f && std::isfinite(max1)) ? (max1 + std::log(std::max(1e-30f, sum1))) : neg_inf;
                const float lse2 = (nz2 > 0 && sum2 > 0.0f && std::isfinite(max2)) ? (max2 + std::log(std::max(1e-30f, sum2))) : neg_inf;
                merge_lse_2way(o_z1_buf, lse1, o_z2_buf, lse2, oh, hd);
                continue;
            }

            const float* qh = qh_raw;
            if (is_turbo3 && q_rot_buf) {
                std::memcpy(q_rot_buf, qh, size_t(hd) * sizeof(float));
                turbo3_rht_forward_inplace(q_rot_buf, hd);
                qh = q_rot_buf;
            }
            float max_s = -1e30f;
            for (uint32_t ci = 0; ci < n_cells; ++ci) {
                const uint32_t pos = sparse_m ? cells[ci] : ci;
                float dot = 0.0f;
                if (is_turbo3) {
                    dot = dot_fp32_turbo3(qh, kv.k_blocks_turbo3(slot, pos, kv_h), bph);
                } else if (is_q4) {
                    const BlockQ4_0* kb = kv.k_blocks_q4(slot, pos, kv_h);
                    for (uint32_t b = 0; b < bph; ++b) {
                        const float d = fp16_to_fp32(kb[b].d);
                        const float* qb = qh + size_t(b) * 32u;
                        float s = 0.0f;
                        for (uint32_t j = 0; j < 16u; ++j) {
                            const uint8_t byte = kb[b].qs[j];
                            s += qb[j] * static_cast<float>(int(byte & 0x0F) - 8)
                               + qb[j + 16u] * static_cast<float>(int(byte >> 4) - 8);
                        }
                        dot += d * s;
                    }
                } else {
                    const BlockQ8_0* kb = kv.k_blocks(slot, pos, kv_h);
                    for (uint32_t b = 0; b < bph; ++b) {
                        const float d = fp16_to_fp32(kb[b].d);
                        const float* qb = qh + size_t(b) * 32u;
                        float s = 0.0f;
                        for (uint32_t j = 0; j < 32u; ++j) s += qb[j] * static_cast<float>(kb[b].qs[j]);
                        dot += d * s;
                    }
                }
                const float sc = dot * attn_sc;
                weights[ci] = sc;
                if (sc > max_s) max_s = sc;
            }
            float sum_w = 0.0f;
            for (uint32_t ci = 0; ci < n_cells; ++ci) {
                weights[ci] = std::exp(weights[ci] - max_s);
                sum_w += weights[ci];
            }
            const float inv_w = 1.0f / std::max(1e-30f, sum_w);
            std::memset(oh, 0, size_t(hd) * sizeof(float));
            for (uint32_t ci = 0; ci < n_cells; ++ci) {
                const float w = weights[ci] * inv_w;
                const uint32_t pos = sparse_m ? cells[ci] : ci;
                if (v_turbo3) {
                    axpy_turbo3_fp32(oh, kv.v_blocks_turbo3(slot, pos, kv_h), w, bph);
                } else if (is_q4) {
                    const BlockQ4_0* vb = kv.v_blocks_q4(slot, pos, kv_h);
                    for (uint32_t b = 0; b < bph; ++b) {
                        const float d = fp16_to_fp32(vb[b].d) * w;
                        float* ob = oh + size_t(b) * 32u;
                        for (uint32_t j = 0; j < 16u; ++j) {
                            const uint8_t byte = vb[b].qs[j];
                            ob[j]       += d * static_cast<float>(int(byte & 0x0F) - 8);
                            ob[j + 16u] += d * static_cast<float>(int(byte >> 4) - 8);
                        }
                    }
                } else {
                    const BlockQ8_0* vb = kv.v_blocks(slot, pos, kv_h);
                    for (uint32_t b = 0; b < bph; ++b) {
                        const float d = fp16_to_fp32(vb[b].d) * w;
                        float* ob = oh + size_t(b) * 32u;
                        for (uint32_t j = 0; j < 32u; ++j) ob[j] += d * static_cast<float>(vb[b].qs[j]);
                    }
                }
            }
            if (v_turbo3) turbo3_rht_inverse_inplace(oh, hd);
        }
    }
}

// ── Qwen4-35B-A3B (`qwen4exp`) Forward Pass ────────────────────────────────
// Exact mirror of upstream llama.cpp `src/models/qwen4exp.cpp`:
//   - Hyper-Connections (hc=4 parallel residual streams, low-rank gated mixing)
//   - PLE N-gram Hash Engram (layer 1, signed-sqrt gate + dilated depthwise conv1d)
//   - Hybrid Gated DeltaNet (sigmoid output gate!) + Full GQA/QSA 32K Sparse Attention
//   - Sparse MoE (256 experts, top-8) + Gated Shared Expert
//   - Final Hyper-Connection Head Mixer -> LM Head (0 heap allocations in decode!)
prt_status_t EngineImpl::forward_qwen4_moe(
    const float* input_embeds,
    uint32_t M,
    uint32_t start_pos,
    QuantizedKVCache& kv,
    StaticArena& arena,
    float* out_last_logits,
    const int32_t* pos_4d,
    const uint32_t* active_logit_rows,
    uint32_t num_active_logit_rows,
    bool compute_all_logits,
    const uint32_t* batch_token_ids,
    float* out_h_nextn,
    float* rec_step0_snap_buf,
    float* ple_step0_snap_buf,
    float* out_normed_hidden
) {
    if (M == 0) return PRT_ERR_INVALID_ARGUMENT;
    if (start_pos + M > kv.max_seq_len()) return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
    if (kv.num_recurrent_layers() != hp_.n_rec_layers) return PRT_ERR_INVALID_ARGUMENT;

    StaticArena::Scope scope(arena);
    const uint32_t h         = hp_.hidden_dim;
    const uint32_t hc        = hp_.hc_mult;
    const uint32_t hc_dim    = hc * h;
    const uint32_t hc_lr     = hp_.hc_low_rank;
    const uint32_t hd        = hp_.head_dim;
    const uint32_t nh        = hp_.n_heads;
    const uint32_t nkv       = hp_.n_kv_heads;
    const uint32_t q_dim     = nh * hd;
    const uint32_t kv_dim    = nkv * hd;
    const uint32_t Sk        = hp_.ssm_head_k_dim;
    const uint32_t Hk        = hp_.ssm_n_k_heads;
    const uint32_t Hv        = hp_.ssm_n_v_heads;
    const uint32_t Sv        = hp_.ssm_head_v_dim;
    const uint32_t key_dim   = Hk * Sk;
    const uint32_t value_dim = Hv * Sv;
    const uint32_t conv_ch   = hp_.ssm_conv_channels();
    const uint32_t Kc        = hp_.ssm_conv_kernel;
    const uint32_t rope_dims = hp_.rope_dims ? hp_.rope_dims : hd;
    const uint32_t half_rot  = rope_dims / 2;
    const uint32_t ple_dim   = hp_.has_ple ? (hp_.ple_n_heads * hp_.ple_head_dim) : 0u;
    const float eps          = hp_.rms_eps;
    const float inv_hc       = 1.0f / static_cast<float>(hc);
    const float out_scale    = 1.0f / std::sqrt(static_cast<float>(Sv));

    const size_t big_w = std::max<size_t>({conv_ch + value_dim, 2ULL * q_dim, hc_dim});
    const size_t mid_w = std::max<size_t>(value_dim, q_dim);

    float* res_hc   = arena.alloc_array<float>(size_t(M) * hc_dim);
    float* hc_xn    = arena.alloc_array<float>(size_t(M) * hc_dim);
    float* hc_gate  = arena.alloc_array<float>(size_t(M) * hc_dim);
    float* hc_lo    = arena.alloc_array<float>(size_t(M) * (hc_lr + hc));
    float* inject   = arena.alloc_array<float>(size_t(M) * hc);
    float* cur      = arena.alloc_array<float>(size_t(M) * h);
    float* proj     = arena.alloc_array<float>(size_t(M) * h);
    float* big      = arena.alloc_array<float>(size_t(M) * big_w);
    float* conv_out = arena.alloc_array<float>(size_t(M) * conv_ch);
    float* zbuf     = arena.alloc_array<float>(size_t(M) * mid_w);
    float* core     = arena.alloc_array<float>(size_t(M) * mid_w);
    float* kbuf     = arena.alloc_array<float>(size_t(M) * kv_dim);
    float* vbuf     = arena.alloc_array<float>(size_t(M) * kv_dim);
    float* alpha    = arena.alloc_array<float>(size_t(M) * Hv);
    float* beta     = arena.alloc_array<float>(size_t(M) * Hv);
    float* ple_emb  = ple_dim > 0 ? arena.alloc_array<float>(size_t(M) * ple_dim) : nullptr;
    float* inv_freq = arena.alloc_array<float>(half_rot);
    if (!res_hc || !hc_xn || !hc_gate || !hc_lo || !inject || !cur || !proj || !big ||
        !conv_out || !zbuf || !core || !kbuf || !vbuf || !alpha || !beta || !inv_freq ||
        (ple_dim > 0 && !ple_emb)) {
        return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
    }

    if (hp_.has_ple) {
        gather_ple_embeddings(batch_token_ids, M, kv, ple_emb);
    }

    // Initialize hc identical copies of input_embeds -> res_hc [M, hc, h]
    for (uint32_t m = 0; m < M; ++m) {
        const float* src = input_embeds + size_t(m) * h;
        for (uint32_t s = 0; s < hc; ++s) {
            std::memcpy(res_hc + (size_t(m) * hc + s) * h, src, size_t(h) * sizeof(float));
        }
    }

    for (uint32_t i = 0; i < half_rot; ++i) {
        inv_freq[i] = rope_inv_freq(i, rope_dims, hp_.rope_theta,
                                    hp_.rope_scaling_type, hp_.rope_scaling_factor, hp_.rope_orig_ctx);
    }

    const uint32_t rope_base = kv.current_rope_pos();
    const int32_t sec0 = hp_.mrope_sections[0];
    const int32_t sec1 = hp_.mrope_sections[1];
    const int32_t sec2 = hp_.mrope_sections[2];
    const int32_t sect_dims = std::max<int32_t>(1, sec0 + sec1 + sec2 + hp_.mrope_sections[3]);

    auto linear = [&](const TensorView* w, const float* in, float* out, uint32_t m_cnt, uint32_t out_d, uint32_t in_d) {
        if (m_cnt == 1) backend_->matvec(w->type, w->data, in, out, out_d, in_d, arena);
        else            backend_->matmul(w->type, w->data, in, out, m_cnt, out_d, in_d, arena);
    };
    auto linear_pair = [&](const TensorView* wa, const TensorView* wb, const float* in,
                           float* oa, float* ob, uint32_t m_cnt, uint32_t da, uint32_t db, uint32_t in_d) {
        if (m_cnt == 1 && wa->type == wb->type) {
            backend_->matvec_pair(wa->type, wa->data, wb->data, in, oa, ob, da, db, in_d, arena);
        } else {
            linear(wa, in, oa, m_cnt, da, in_d);
            linear(wb, in, ob, m_cnt, db, in_d);
        }
    };

    // Grouped RMSNorm over [m_cnt, hc, h] with gamma [hc, h]
    auto grouped_rmsnorm = [&](const float* in, const TensorView* w_tv, float* out, uint32_t m_cnt) {
        const auto* gw = static_cast<const float*>(w_tv->data);
        for (uint32_t m = 0; m < m_cnt; ++m) {
            for (uint32_t s = 0; s < hc; ++s) {
                backend_->rmsnorm(
                    in  + (size_t(m) * hc + s) * h,
                    gw  + size_t(s) * h,
                    out + (size_t(m) * hc + s) * h,
                    1, h, eps
                );
            }
        }
    };

    // Hyper-Connection mixer: res_hc [m_cnt, hc, h] -> mixed [m_cnt, h] + optional inject [m_cnt, hc]
    auto run_hc_mix = [&](const float* in_hc, uint32_t m_cnt,
                          const TensorView* w_norm, const TensorView* w_down,
                          const TensorView* w_up, const TensorView* w_inj,
                          const TensorView* w_down_inj, float* out_mixed, float* out_inj) {
        grouped_rmsnorm(in_hc, w_norm, hc_xn, m_cnt);
        if (w_down_inj) {
            const uint32_t total_out = hc_lr + hc;
            linear(w_down_inj, hc_xn, hc_lo, m_cnt, total_out, hc_dim);
            // Split [lo (hc_lr) | inject (hc)] and scale both by 1/hc, SiLU on lo
            for (uint32_t m = 0; m < m_cnt; ++m) {
                const float* src = hc_lo + size_t(m) * total_out;
                if (out_inj) {
                    float* di = out_inj + size_t(m) * hc;
                    for (uint32_t s = 0; s < hc; ++s) di[s] = src[hc_lr + s] * inv_hc;
                }
                float* dl = hc_lo + size_t(m) * hc_lr;
                for (uint32_t i = 0; i < hc_lr; ++i) {
                    const float v = src[i] * inv_hc;
                    dl[i] = v / (1.0f + std::exp(-v));
                }
            }
        } else {
            linear(w_down, hc_xn, hc_lo, m_cnt, hc_lr, hc_dim);
            const size_t n_lo = size_t(m_cnt) * hc_lr;
            for (size_t i = 0; i < n_lo; ++i) {
                const float v = hc_lo[i] * inv_hc;
                hc_lo[i] = v / (1.0f + std::exp(-v));
            }
            if (out_inj && w_inj) {
                linear(w_inj, hc_xn, out_inj, m_cnt, hc, hc_dim);
                const size_t n_ij = size_t(m_cnt) * hc;
                for (size_t i = 0; i < n_ij; ++i) out_inj[i] *= inv_hc;
            }
        }
        linear(w_up, hc_lo, hc_gate, m_cnt, hc_dim, hc_lr);
        // gated = xn * sigmoid(gate); mixed[m, d] = (1/hc) * sum_s gated[m, s, d]
        for (uint32_t m = 0; m < m_cnt; ++m) {
            float* om = out_mixed + size_t(m) * h;
            std::memset(om, 0, size_t(h) * sizeof(float));
            for (uint32_t s = 0; s < hc; ++s) {
                const float* xs = hc_xn   + (size_t(m) * hc + s) * h;
                const float* gs = hc_gate + (size_t(m) * hc + s) * h;
                for (uint32_t d = 0; d < h; ++d) {
                    om[d] += xs[d] / (1.0f + std::exp(-gs[d]));
                }
            }
            for (uint32_t d = 0; d < h; ++d) om[d] *= inv_hc;
        }
    };

    auto run_hc_combine = [&](float* dst_hc, const float* block_out, const float* inj, uint32_t m_cnt) {
        for (uint32_t m = 0; m < m_cnt; ++m) {
            const float* bm = block_out + size_t(m) * h;
            const float* im = inj + size_t(m) * hc;
            for (uint32_t s = 0; s < hc; ++s) {
                const float w = 2.0f / (1.0f + std::exp(-im[s]));
                vec_add_scaled_inplace(dst_hc + (size_t(m) * hc + s) * h, bm, w, h);
            }
        }
    };

    auto rope_rows = [&](float* buf, uint32_t n_heads_r) {
        for (uint32_t t = 0; t < M; ++t) {
            const float p0 = pos_4d ? float(pos_4d[size_t(t) * 4 + 0]) : float(rope_base + t);
            const float p1 = pos_4d ? float(pos_4d[size_t(t) * 4 + 1]) : float(rope_base + t);
            const float p2 = pos_4d ? float(pos_4d[size_t(t) * 4 + 2]) : float(rope_base + t);
            const float p3 = pos_4d ? float(pos_4d[size_t(t) * 4 + 3]) : 0.0f;
            for (uint32_t hh = 0; hh < n_heads_r; ++hh) {
                float* v = buf + (size_t(t) * n_heads_r + hh) * hd;
                for (uint32_t i = 0; i < half_rot; ++i) {
                    float p = p0;
                    if (pos_4d) {
                        const int32_t sector = static_cast<int32_t>(i) % sect_dims;
                        if (sector % 3 == 1 && sector < 3 * sec1)      p = p1;
                        else if (sector % 3 == 2 && sector < 3 * sec2) p = p2;
                        else if (sector % 3 == 0 && sector < 3 * sec0) p = p0;
                        else                                           p = p3;
                    }
                    const float ang = p * inv_freq[i];
                    const float c = std::cos(ang), sn = std::sin(ang);
                    const float x0 = v[i], x1 = v[i + half_rot];
                    v[i]            = x0 * c - x1 * sn;
                    v[i + half_rot] = x0 * sn + x1 * c;
                }
            }
        }
    };

    for (uint32_t l = 0; l < hp_.n_layers; ++l) {
        const auto& lw = llm_layers_[l];
        const uint32_t slot = hp_.layer_slot[l];

        // Optional PLE (Engram) residual injection at layer 1 before attn HC mixer
        if (hp_.has_ple && l == hp_.ple_layer && ple_emb) {
            StaticArena::Scope ple_sc(arena);
            float* ple_k  = arena.alloc_array<float>(size_t(M) * hc_dim);
            float* ple_v  = arena.alloc_array<float>(size_t(M) * h);
            float* ple_q  = arena.alloc_array<float>(size_t(M) * hc_dim);
            float* ple_gv = arena.alloc_array<float>(size_t(M) * hc_dim);
            float* ple_cn = arena.alloc_array<float>(size_t(M) * hc_dim);
            if (!ple_k || !ple_v || !ple_q || !ple_gv || !ple_cn) return PRT_ERR_MEMORY_BUDGET_EXCEEDED;

            linear(lw.ple_key,   ple_emb, ple_k, M, hc_dim, ple_dim);
            linear(lw.ple_value, ple_emb, ple_v, M, h,      ple_dim);
            grouped_rmsnorm(ple_k,  lw.ple_norm_key,   ple_k, M);
            grouped_rmsnorm(res_hc, lw.ple_norm_query, ple_q, M);

            const float inv_sqrt_h = 1.0f / std::sqrt(static_cast<float>(h));
            for (uint32_t m = 0; m < M; ++m) {
                const float* vm = ple_v + size_t(m) * h;
                for (uint32_t s = 0; s < hc; ++s) {
                    const float* ks = ple_k + (size_t(m) * hc + s) * h;
                    const float* qs = ple_q + (size_t(m) * hc + s) * h;
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < h; ++d) dot += ks[d] * qs[d];
                    const float sv   = dot * inv_sqrt_h;
                    const float mag  = std::sqrt(std::max(std::fabs(sv), 1e-6f));
                    const float sgn  = (sv > 0.0f) ? 1.0f : ((sv < 0.0f) ? -1.0f : 0.0f);
                    const float gate = 1.0f / (1.0f + std::exp(-(sgn * mag)));
                    float* gvs = ple_gv + (size_t(m) * hc + s) * h;
                    for (uint32_t d = 0; d < h; ++d) gvs[d] = vm[d] * gate;
                }
            }

            grouped_rmsnorm(ple_gv, lw.ple_norm_conv, ple_cn, M);

            // Dilated causal depthwise conv1d (kern=4, dil=ngram=3, hist=(kern-1)*dil=9) + SiLU
            const uint32_t kern = hp_.ple_conv_kernel;
            const uint32_t dil  = hp_.ple_ngram_size;
            const uint32_t hist = (kern - 1u) * dil;
            float* hist_buf     = kv.ple_conv_state();
            const float* cw     = ple_conv1d_f32_.data();
            for (uint32_t t = 0; t < M; ++t) {
                const float* nt = ple_cn + size_t(t) * hc_dim;
                float* gv_t     = ple_gv + size_t(t) * hc_dim;
                float* rh_t     = res_hc + size_t(t) * hc_dim;
                for (uint32_t c = 0; c < hc_dim; ++c) {
                    const float* wc = cw + size_t(c) * kern;
                    float acc = wc[kern - 1u] * nt[c];
                    if (hist_buf) {
                        for (uint32_t k = 0; k + 1u < kern; ++k) {
                            const uint32_t tap = hist - (kern - 1u - k) * dil;
                            acc += wc[k] * hist_buf[size_t(tap) * hc_dim + c];
                        }
                    }
                    const float co = acc / (1.0f + std::exp(-acc));
                    rh_t[c] += gv_t[c] + co;
                }
                if (hist_buf && hist > 0) {
                    if (hist > 1u) {
                        std::memmove(hist_buf, hist_buf + hc_dim, size_t(hist - 1u) * hc_dim * sizeof(float));
                    }
                    std::memcpy(hist_buf + size_t(hist - 1u) * hc_dim, nt, size_t(hc_dim) * sizeof(float));
                    if (ple_step0_snap_buf && t == 0u) {
                        std::memcpy(ple_step0_snap_buf, hist_buf, size_t(hist) * hc_dim * sizeof(float));
                    }
                }
            }
        }

        // Pre-attention Hyper-Connection mixer
        run_hc_mix(res_hc, M, lw.hc_attn_norm, lw.hc_attn_down, lw.hc_attn_up,
                   lw.hc_attn_inject, lw.hc_attn_down_inject, cur, inject);
        if (l == 0u && flash_streaming_moe_ && hp_.is_moe && lw.ffn_gate_inp) {
            // Overlap Layer 0 MoE paging with Layer 0 Attention/GDN compute!
            predict_and_submit_moe_lookahead(0u, cur, M, arena);
        }

        if (hp_.is_recurrent[l]) {
            if (lw.ssm_qkv_gate) {
                const uint32_t total_qkvz = conv_ch + value_dim;
                linear(lw.ssm_qkv_gate, cur, big, M, total_qkvz, h);
                for (uint32_t t = 0; t < M; ++t) {
                    const float* row = big + size_t(t) * total_qkvz;
                    std::memcpy(zbuf + size_t(t) * value_dim, row + conv_ch, value_dim * sizeof(float));
                }
                // Compact qkv rows in-place at front of `big`
                if (M > 1) {
                    for (uint32_t t = 1; t < M; ++t) {
                        std::memmove(big + size_t(t) * conv_ch, big + size_t(t) * total_qkvz, size_t(conv_ch) * sizeof(float));
                    }
                }
            } else {
                linear_pair(lw.ssm_qkv, lw.ssm_z, cur, big, zbuf, M, conv_ch, value_dim, h);
            }
            if (lw.ssm_beta_alpha) {
                StaticArena::Scope ba_sc(arena);
                float* ba_tmp = arena.alloc_array<float>(size_t(M) * 2u * Hv);
                if (!ba_tmp) return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
                linear(lw.ssm_beta_alpha, cur, ba_tmp, M, 2u * Hv, h);
                for (uint32_t t = 0; t < M; ++t) {
                    const float* row = ba_tmp + size_t(t) * 2u * Hv;
                    std::memcpy(beta  + size_t(t) * Hv, row,      Hv * sizeof(float));
                    std::memcpy(alpha + size_t(t) * Hv, row + Hv, Hv * sizeof(float));
                }
            } else {
                linear_pair(lw.ssm_beta, lw.ssm_alpha, cur, beta, alpha, M, Hv, Hv, h);
            }

            const float* dt_b  = static_cast<const float*>(lw.ssm_dt_bias->data);
            const float* a_neg = static_cast<const float*>(lw.ssm_a->data);
            const float* cw    = static_cast<const float*>(lw.ssm_conv1d->data);
            const float* nw    = static_cast<const float*>(lw.ssm_norm->data);
            float* cs = kv.conv_state(slot);
            float* S  = kv.ssm_state(slot);

            for (uint32_t t = 0; t < M; ++t) {
                const float* xt = big + size_t(t) * conv_ch;
                float* co = conv_out + size_t(t) * conv_ch;
                backend_->ssm_conv1d_silu_step(xt, cw, cs, co, conv_ch, Kc);

                float* q = co;
                float* k = co + key_dim;
                const float* v = co + 2 * key_dim;
                for (uint32_t hk = 0; hk < Hk; ++hk) {
                    float* qh = q + size_t(hk) * Sk;
                    float* kh = k + size_t(hk) * Sk;
                    float sq = 0.0f, sk = 0.0f;
                    for (uint32_t i = 0; i < Sk; ++i) { sq += qh[i] * qh[i]; sk += kh[i] * kh[i]; }
                    const float iq = 1.0f / std::sqrt(sq + eps);
                    const float ik = 1.0f / std::sqrt(sk + eps);
                    for (uint32_t i = 0; i < Sk; ++i) { qh[i] *= iq; kh[i] *= ik; }
                }

                backend_->gated_delta_net_step(
                    q, k, v,
                    alpha + size_t(t) * Hv, beta + size_t(t) * Hv,
                    dt_b, a_neg, S,
                    core + size_t(t) * value_dim,
                    Hk, Hv, Sk, Sv, out_scale
                );
                if (rec_step0_snap_buf && t == 0u) {
                    const size_t rstr = kv.recurrent_layer_stride();
                    const size_t c_el = kv.recurrent_conv_elems();
                    float* snap_l = rec_step0_snap_buf + size_t(slot) * rstr;
                    if (c_el > 0) std::memcpy(snap_l, cs, c_el * sizeof(float));
                    if (rstr > c_el) std::memcpy(snap_l + c_el, S, (rstr - c_el) * sizeof(float));
                }

                // Qwen4 GDN output gate: RMSNorm(o) * w * sigmoid(z) (differs from Qwen3.5's SiLU(z)!)
                float* o_t = core + size_t(t) * value_dim;
                const float* z_t = zbuf + size_t(t) * value_dim;
                backend_->rmsnorm(o_t, nw, o_t, Hv, Sv, eps);
                backend_->mul_sigmoid_inplace(o_t, z_t, value_dim);
            }
            linear(lw.ssm_out, core, proj, M, h, value_dim);
        } else {
            linear(lw.wq, cur, big, M, 2u * q_dim, h);
            linear_pair(lw.wk, lw.wv, cur, kbuf, vbuf, M, kv_dim, kv_dim, h);
            for (uint32_t t = 0; t < M; ++t) {
                for (uint32_t hh = 0; hh < nh; ++hh) {
                    const float* src = big + size_t(t) * 2u * q_dim + size_t(hh) * 2u * hd;
                    std::memcpy(core + size_t(t) * q_dim + size_t(hh) * hd, src,      hd * sizeof(float));
                    std::memcpy(zbuf + size_t(t) * q_dim + size_t(hh) * hd, src + hd, hd * sizeof(float));
                }
            }
            backend_->rmsnorm(core, static_cast<const float*>(lw.q_norm->data), core, M * nh,  hd, eps);
            backend_->rmsnorm(kbuf, static_cast<const float*>(lw.k_norm->data), kbuf, M * nkv, hd, eps);
            rope_rows(core, nh);
            rope_rows(kbuf, nkv);
            float* attn_out = big;
            if (hp_.has_lastkv && l < hp_.lastkv_consumer_slot.size() && hp_.lastkv_consumer_slot[l] >= 0) {
                StaticArena::Scope lkv_sc(arena);
                const uint32_t kpool = hp_.indexer_kpool;
                const uint32_t idx_d = hp_.indexer_head_size;
                const uint32_t idx_h = hp_.indexer_n_head;
                const uint32_t n_top_pool = (kpool > 0) ? std::max<uint32_t>(1u, hp_.indexer_top_k / kpool) : 0u;
                const uint32_t* qsa_cells = nullptr;
                uint32_t qsa_n_cells = 0;

                // Single-Pool Donor QSA Sparse Reuse (M==1 decode beyond top-k horizon):
                // Scores the single shared Donor `qsa_k_pool(0, ...)` without maintaining per-consumer QSA pools!
                if (M == 1u && kpool > 1u && idx_d > 0 && idx_h > 0 &&
                    lw.index_q_proj && lw.index_q_norm &&
                    kv.raw_qsa_mmap_base() != nullptr && kv.qsa_num_layers() > 0 &&
                    (start_pos / kpool) > n_top_pool) {
                    const uint32_t n_pool = start_pos / kpool;
                    float* q_idx     = arena.alloc_array<float>(size_t(idx_h) * idx_d);
                    float* scores    = arena.alloc_array<float>(n_pool);
                    uint32_t* porder = arena.alloc_array<uint32_t>(n_pool);
                    uint32_t* cells  = arena.alloc_array<uint32_t>(n_top_pool * kpool + kpool);
                    if (q_idx && scores && porder && cells) {
                        backend_->matvec(lw.index_q_proj->type, lw.index_q_proj->data, cur, q_idx, idx_h * idx_d, h, arena);
                        backend_->rmsnorm(q_idx, static_cast<const float*>(lw.index_q_norm->data), q_idx, idx_h, idx_d, eps);
                        const float pos = static_cast<float>(rope_base);
                        for (uint32_t ih = 0; ih < idx_h; ++ih) {
                            float* qh = q_idx + size_t(ih) * idx_d;
                            for (uint32_t i = 0; i < half_rot; ++i) {
                                const float ang = pos * inv_freq[i];
                                const float c = std::cos(ang), sn = std::sin(ang);
                                const float x0 = qh[i], x1 = qh[i + half_rot];
                                qh[i]            = x0 * c - x1 * sn;
                                qh[i + half_rot] = x0 * sn + x1 * c;
                            }
                        }
                        const float inv_sqrt_idx = 1.0f / std::sqrt(static_cast<float>(idx_d));
                        for (uint32_t pid = 0; pid < n_pool; ++pid) {
                            const uint16_t* kp = kv.qsa_k_pool_f16(hp_.lastkv_donor_slot, pid);
                            float sc = 0.0f;
                            for (uint32_t ih = 0; ih < idx_h; ++ih) {
                                const float* qh = q_idx + size_t(ih) * idx_d;
                                const float dp = dot_fp32_fp16_row(qh, kp, idx_d);
                                if (dp > 0.0f) sc += dp;
                            }
                            scores[pid] = sc * inv_sqrt_idx;
                            porder[pid] = pid;
                        }
                        auto cmp = [&](uint32_t a, uint32_t b) {
                            if (scores[a] != scores[b]) return scores[a] > scores[b];
                            return a < b;
                        };
                        std::nth_element(porder, porder + n_top_pool, porder + n_pool, cmp);
                        std::sort(porder, porder + n_top_pool);
                        for (uint32_t k = 0; k < n_top_pool; ++k) {
                            const uint32_t base_p = porder[k] * kpool;
                            for (uint32_t j = 0; j < kpool; ++j) cells[qsa_n_cells++] = base_p + j;
                        }
                        for (uint32_t p = n_pool * kpool; p < start_pos; ++p) cells[qsa_n_cells++] = p;
                        qsa_cells = cells;
                    }
                }

                const float q4_attn_sc = (hp_.rope_yarn_attn_factor * hp_.rope_yarn_attn_factor) / std::sqrt(static_cast<float>(hd));
                LastKVAdapterViews ad {
                    lw.lkv_mk_rope_a, lw.lkv_mk_rope_b, lw.lkv_mk_nope, lw.lkv_mv,
                    lw.lkv_dynq_w1, lw.lkv_dynq_w2, lw.lkv_dynq_w3,
                    lw.lkv_dyno_w1, lw.lkv_dyno_wq, lw.lkv_dyno_w2,
                    hp_.lastkv_rotary_dim, hp_.lastkv_dyn_rank, lw.lkv_xhdual
                };
                lastkv_consumer_gqa_attention(
                    static_cast<uint32_t>(hp_.lastkv_consumer_slot[l]), hp_.lastkv_donor_slot, ad,
                    core, kbuf, vbuf, attn_out,
                    M, start_pos, nh, nkv, hd, q4_attn_sc, kv, arena,
                    qsa_cells, qsa_n_cells
                );
            } else {
                run_qsa_gqa_cpu(*backend_, hp_, lw, slot, cur, core, kbuf, vbuf, attn_out,
                                M, start_pos, rope_base, inv_freq, kv, arena);
            }
            backend_->mul_sigmoid_inplace(attn_out, zbuf, M * q_dim);
            linear(lw.wo, attn_out, proj, M, h, q_dim);
        }
        run_hc_combine(res_hc, proj, inject, M);

        // Pre-FFN Hyper-Connection mixer + Sparse MoE FFN
        run_hc_mix(res_hc, M, lw.hc_ffn_norm, lw.hc_ffn_down, lw.hc_ffn_up,
                   lw.hc_ffn_inject, lw.hc_ffn_down_inject, cur, inject);
        if (hp_.is_moe && lw.ffn_gate_inp) {
            run_moe_ffn(static_cast<int32_t>(l), lw, cur, proj, M, arena);
        } else {
            StaticArena::Scope ffn_sc(arena);
            float* gbuf = arena.alloc_array<float>(size_t(M) * hp_.ffn_dim);
            float* ubuf = arena.alloc_array<float>(size_t(M) * hp_.ffn_dim);
            float* abuf = arena.alloc_array<float>(size_t(M) * hp_.ffn_dim);
            if (!gbuf || !ubuf || !abuf) return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
            linear_pair(lw.w_gate, lw.w_up, cur, gbuf, ubuf, M, hp_.ffn_dim, hp_.ffn_dim, h);
            backend_->swiglu(gbuf, ubuf, abuf, M * hp_.ffn_dim);
            linear(lw.w_down, abuf, proj, M, h, hp_.ffn_dim);
        }
        run_hc_combine(res_hc, proj, inject, M);
    }

    kv.advance_seq_len(start_pos + M);
    if (!pos_4d) kv.advance_rope_pos(M);

    if (out_h_nextn) {
        std::memcpy(out_h_nextn, res_hc, size_t(M) * hc_dim * sizeof(float));
    }
    if (out_normed_hidden) {
        run_hc_mix(res_hc, M, hc_head_norm_, hc_head_down_, hc_head_up_, nullptr, nullptr, out_normed_hidden, nullptr);
    }

    // Final Hyper-Connection Head Mixer -> LM Head (no separate output_norm!)
    if (out_last_logits) {
        if (compute_all_logits && M > 1u) {
            run_hc_mix(res_hc, M, hc_head_norm_, hc_head_down_, hc_head_up_, nullptr, nullptr, cur, nullptr);
            backend_->matmul(output_weight_->type, output_weight_->data, cur, out_last_logits, M, hp_.vocab_size, h, arena);
        } else {
            const float* last_hc = res_hc + size_t(M - 1u) * hc_dim;
            run_hc_mix(last_hc, 1u, hc_head_norm_, hc_head_down_, hc_head_up_, nullptr, nullptr, cur, nullptr);
            if (active_logit_rows && num_active_logit_rows > 0 && num_active_logit_rows * 8u < hp_.vocab_size &&
                tokenizer_.vocab_size() <= hp_.vocab_size) {
                backend_->matvec_rows(output_weight_->type, output_weight_->data, cur, out_last_logits,
                                      active_logit_rows, num_active_logit_rows, h, arena);
            } else {
                backend_->matvec(output_weight_->type, output_weight_->data, cur, out_last_logits, hp_.vocab_size, h, arena);
            }
        }
    }
    return PRT_OK;
}

// ── Qwen4 Native blk.40 MTP (Multi-Token Prediction) Draft Block ───────────
prt_status_t EngineImpl::forward_qwen4_mtp(
    const float* tok_embeds,
    const float* h_in,
    uint32_t M,
    uint32_t start_pos,
    QuantizedKVCache& kv,
    StaticArena& arena,
    float* out_h_nextn,
    bool compute_last_argmax,
    uint32_t* out_argmax_token,
    float* out_last_logits
) {
    if (!hp_.is_qwen4 || !hp_.has_mtp || M == 0) return PRT_ERR_INVALID_ARGUMENT;
    if (start_pos + M > kv.max_seq_len()) return PRT_ERR_MEMORY_BUDGET_EXCEEDED;

    // Fast path: Single-Command-Buffer Metal GPU MTP graph
    {
        Qwen4MtpRunParams mp {};
        mp.kv_cache            = &kv;
        mp.tok_embeds          = tok_embeds;
        mp.h_in                = h_in;
        mp.batch_m             = M;
        mp.start_pos           = start_pos;
        mp.rope_base           = start_pos;
        mp.out_h_nextn         = out_h_nextn;
        mp.compute_last_argmax = compute_last_argmax;
        mp.out_argmax_token    = out_argmax_token;
        mp.out_last_logits     = out_last_logits;
        if (backend_->forward_qwen4_mtp_graph(mp)) {
            return PRT_OK;
        }
    }

    // CPU Fallback (KleidiAI-NEON / Reference)
    StaticArena::Scope scope(arena);
    const auto& mw       = mtp_weights_;
    const auto& lw       = mw.layer;
    const uint32_t h     = hp_.hidden_dim;
    const uint32_t hc    = hp_.hc_mult;
    const uint32_t hc_dim= hc * h;
    const uint32_t hc_lr = hp_.hc_low_rank;
    const uint32_t hd    = hp_.head_dim;
    const uint32_t nh    = hp_.n_heads;
    const uint32_t nkv   = hp_.n_kv_heads;
    const uint32_t q_dim = nh * hd;
    const uint32_t kv_dim= nkv * hd;
    const uint32_t rope_dims = hp_.rope_dims ? hp_.rope_dims : hd;
    const uint32_t half_rot  = rope_dims / 2u;
    const float eps      = hp_.rms_eps;
    const float inv_hc   = 1.0f / static_cast<float>(hc);

    float* e_norm   = arena.alloc_array<float>(size_t(M) * h);
    float* h_norm   = arena.alloc_array<float>(size_t(M) * hc_dim);
    float* eh_in    = arena.alloc_array<float>(size_t(M) * hc * 2u * h);
    float* res_hc   = arena.alloc_array<float>(size_t(M) * hc_dim);
    float* hc_xn    = arena.alloc_array<float>(size_t(M) * hc_dim);
    float* hc_gate  = arena.alloc_array<float>(size_t(M) * hc_dim);
    float* hc_lo    = arena.alloc_array<float>(size_t(M) * (hc_lr + hc));
    float* inject   = arena.alloc_array<float>(size_t(M) * hc);
    float* cur      = arena.alloc_array<float>(size_t(M) * h);
    float* proj     = arena.alloc_array<float>(size_t(M) * h);
    float* big      = arena.alloc_array<float>(size_t(M) * std::max<size_t>(2ULL * q_dim, hc_dim));
    float* core     = arena.alloc_array<float>(size_t(M) * q_dim);
    float* zbuf     = arena.alloc_array<float>(size_t(M) * q_dim);
    float* kbuf     = arena.alloc_array<float>(size_t(M) * kv_dim);
    float* vbuf     = arena.alloc_array<float>(size_t(M) * kv_dim);
    float* inv_freq = arena.alloc_array<float>(half_rot);
    if (!e_norm || !h_norm || !eh_in || !res_hc || !hc_xn || !hc_gate || !hc_lo || !inject ||
        !cur || !proj || !big || !core || !zbuf || !kbuf || !vbuf || !inv_freq) {
        return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
    }

    auto linear = [&](const TensorView* w, const float* in, float* out, uint32_t m_cnt, uint32_t out_d, uint32_t in_d) {
        if (m_cnt == 1) backend_->matvec(w->type, w->data, in, out, out_d, in_d, arena);
        else            backend_->matmul(w->type, w->data, in, out, m_cnt, out_d, in_d, arena);
    };
    auto grouped_rmsnorm = [&](const float* in, const TensorView* w_tv, float* out, uint32_t m_cnt) {
        const auto* gw = static_cast<const float*>(w_tv->data);
        for (uint32_t m = 0; m < m_cnt; ++m) {
            for (uint32_t s = 0; s < hc; ++s) {
                backend_->rmsnorm(in + (size_t(m) * hc + s) * h, gw + size_t(s) * h,
                                  out + (size_t(m) * hc + s) * h, 1, h, eps);
            }
        }
    };
    auto run_hc_mix = [&](const float* in_hc, uint32_t m_cnt,
                          const TensorView* w_norm, const TensorView* w_down,
                          const TensorView* w_up, const TensorView* w_inj,
                          const TensorView* w_down_inj, float* out_mixed, float* out_inj) {
        grouped_rmsnorm(in_hc, w_norm, hc_xn, m_cnt);
        if (w_down_inj) {
            const uint32_t total_out = hc_lr + hc;
            linear(w_down_inj, hc_xn, hc_lo, m_cnt, total_out, hc_dim);
            for (uint32_t m = 0; m < m_cnt; ++m) {
                const float* src = hc_lo + size_t(m) * total_out;
                if (out_inj) {
                    float* di = out_inj + size_t(m) * hc;
                    for (uint32_t s = 0; s < hc; ++s) di[s] = src[hc_lr + s] * inv_hc;
                }
                float* dl = hc_lo + size_t(m) * hc_lr;
                for (uint32_t i = 0; i < hc_lr; ++i) {
                    const float v = src[i] * inv_hc;
                    dl[i] = v / (1.0f + std::exp(-v));
                }
            }
        } else {
            linear(w_down, hc_xn, hc_lo, m_cnt, hc_lr, hc_dim);
            for (size_t i = 0; i < size_t(m_cnt) * hc_lr; ++i) {
                const float v = hc_lo[i] * inv_hc;
                hc_lo[i] = v / (1.0f + std::exp(-v));
            }
            if (out_inj && w_inj) {
                linear(w_inj, hc_xn, out_inj, m_cnt, hc, hc_dim);
                for (size_t i = 0; i < size_t(m_cnt) * hc; ++i) out_inj[i] *= inv_hc;
            }
        }
        linear(w_up, hc_lo, hc_gate, m_cnt, hc_dim, hc_lr);
        for (uint32_t m = 0; m < m_cnt; ++m) {
            float* om = out_mixed + size_t(m) * h;
            std::memset(om, 0, size_t(h) * sizeof(float));
            for (uint32_t s = 0; s < hc; ++s) {
                const float* xs = hc_xn   + (size_t(m) * hc + s) * h;
                const float* gs = hc_gate + (size_t(m) * hc + s) * h;
                for (uint32_t d = 0; d < h; ++d) om[d] += xs[d] / (1.0f + std::exp(-gs[d]));
            }
            for (uint32_t d = 0; d < h; ++d) om[d] *= inv_hc;
        }
    };
    auto run_hc_combine = [&](float* dst_hc, const float* block_out, const float* inj, uint32_t m_cnt) {
        for (uint32_t m = 0; m < m_cnt; ++m) {
            const float* bm = block_out + size_t(m) * h;
            const float* im = inj + size_t(m) * hc;
            for (uint32_t s = 0; s < hc; ++s) {
                const float w = 2.0f / (1.0f + std::exp(-im[s]));
                vec_add_scaled_inplace(dst_hc + (size_t(m) * hc + s) * h, bm, w, h);
            }
        }
    };

    // 1. RMSNorm(tok_embeds) [M, h] + RMSNorm(h_in) [M, hc*h] -> concat -> eh_proj -> res_hc
    backend_->rmsnorm(tok_embeds, static_cast<const float*>(mw.enorm->data), e_norm, M, h,      eps);
    backend_->rmsnorm(h_in,       static_cast<const float*>(mw.hnorm->data), h_norm, M, hc_dim, eps);
    for (uint32_t m = 0; m < M; ++m) {
        const float* em = e_norm + size_t(m) * h;
        for (uint32_t s = 0; s < hc; ++s) {
            float* dst = eh_in + (size_t(m) * hc + s) * (2u * h);
            std::memcpy(dst,     em,                                 size_t(h) * sizeof(float));
            std::memcpy(dst + h, h_norm + (size_t(m) * hc + s) * h,  size_t(h) * sizeof(float));
        }
    }
    linear(mw.eh_proj, eh_in, res_hc, M * hc, h, 2u * h);

    // 2. Full Attention (KV slot hp_.mtp_kv_slot + optional QSA)
    for (uint32_t i = 0; i < half_rot; ++i) {
        inv_freq[i] = rope_inv_freq(i, rope_dims, hp_.rope_theta,
                                    hp_.rope_scaling_type, hp_.rope_scaling_factor, hp_.rope_orig_ctx);
    }
    run_hc_mix(res_hc, M, lw.hc_attn_norm, lw.hc_attn_down, lw.hc_attn_up, lw.hc_attn_inject, lw.hc_attn_down_inject, cur, inject);
    linear(lw.wq, cur, big, M, 2u * q_dim, h);
    linear(lw.wk, cur, kbuf, M, kv_dim, h);
    linear(lw.wv, cur, vbuf, M, kv_dim, h);
    for (uint32_t t = 0; t < M; ++t) {
        for (uint32_t hh = 0; hh < nh; ++hh) {
            const float* src = big + size_t(t) * 2u * q_dim + size_t(hh) * 2u * hd;
            std::memcpy(core + size_t(t) * q_dim + size_t(hh) * hd, src,      hd * sizeof(float));
            std::memcpy(zbuf + size_t(t) * q_dim + size_t(hh) * hd, src + hd, hd * sizeof(float));
        }
    }
    backend_->rmsnorm(core, static_cast<const float*>(lw.q_norm->data), core, M * nh,  hd, eps);
    backend_->rmsnorm(kbuf, static_cast<const float*>(lw.k_norm->data), kbuf, M * nkv, hd, eps);
    auto rope_1d = [&](float* buf, uint32_t n_hr) {
        for (uint32_t t = 0; t < M; ++t) {
            const float pos = static_cast<float>(start_pos + t);
            for (uint32_t hh = 0; hh < n_hr; ++hh) {
                float* v = buf + (size_t(t) * n_hr + hh) * hd;
                for (uint32_t i = 0; i < half_rot; ++i) {
                    const float ang = pos * inv_freq[i];
                    const float c = std::cos(ang), sn = std::sin(ang);
                    const float x0 = v[i], x1 = v[i + half_rot];
                    v[i]            = x0 * c - x1 * sn;
                    v[i + half_rot] = x0 * sn + x1 * c;
                }
            }
        }
    };
    rope_1d(core, nh);
    rope_1d(kbuf, nkv);
    float* attn_out = big;
    run_qsa_gqa_cpu(*backend_, hp_, lw, hp_.mtp_kv_slot, cur, core, kbuf, vbuf, attn_out,
                    M, start_pos, start_pos, inv_freq, kv, arena);
    backend_->mul_sigmoid_inplace(attn_out, zbuf, M * q_dim);
    linear(lw.wo, attn_out, proj, M, h, q_dim);
    run_hc_combine(res_hc, proj, inject, M);

    // 3. FFN (Sparse MoE + Gated Shared Expert, or Dense SwiGLU)
    run_hc_mix(res_hc, M, lw.hc_ffn_norm, lw.hc_ffn_down, lw.hc_ffn_up, lw.hc_ffn_inject, lw.hc_ffn_down_inject, cur, inject);
    if (hp_.is_moe && lw.ffn_gate_inp) {
        run_moe_ffn(-1, lw, cur, proj, M, arena);
    } else {
        StaticArena::Scope ffn_sc(arena);
        float* gbuf = arena.alloc_array<float>(size_t(M) * hp_.ffn_dim);
        float* ubuf = arena.alloc_array<float>(size_t(M) * hp_.ffn_dim);
        float* abuf = arena.alloc_array<float>(size_t(M) * hp_.ffn_dim);
        if (!gbuf || !ubuf || !abuf) return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
        linear(lw.w_gate, cur, gbuf, M, hp_.ffn_dim, h);
        linear(lw.w_up,   cur, ubuf, M, hp_.ffn_dim, h);
        backend_->swiglu(gbuf, ubuf, abuf, M * hp_.ffn_dim);
        linear(lw.w_down, abuf, proj, M, h, hp_.ffn_dim);
    }
    run_hc_combine(res_hc, proj, inject, M);

    if (out_h_nextn) {
        std::memcpy(out_h_nextn, res_hc, size_t(M) * hc_dim * sizeof(float));
    }

    // 4. Optional MTP Head Mixer -> shared output_weight_ -> draft argmax / logits
    if (compute_last_argmax || out_last_logits) {
        const float* last_hc = res_hc + size_t(M - 1u) * hc_dim;
        run_hc_mix(last_hc, 1u, mw.hc_head_norm, mw.hc_head_down, mw.hc_head_up, nullptr, nullptr, cur, nullptr);
        float* ldst = out_last_logits ? out_last_logits : arena.alloc_array<float>(hp_.vocab_size);
        if (!ldst) return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
        backend_->matvec(output_weight_->type, output_weight_->data, cur, ldst, hp_.vocab_size, h, arena);
        if (compute_last_argmax && out_argmax_token) {
            *out_argmax_token = static_cast<uint32_t>(std::max_element(ldst, ldst + hp_.vocab_size) - ldst);
        }
    }
    return PRT_OK;
}


} // namespace pocketrt
