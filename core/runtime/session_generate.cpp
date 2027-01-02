#include "runtime_helpers.hpp"
#include "lastkv_ops.hpp"
#include "../../backends/arm_neon_cpu/arm_neon_cpu_dotprod.hpp"

#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <algorithm>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <queue>

#if defined(__APPLE__)
#  include <Accelerate/Accelerate.h>
#  include <sys/sysctl.h>
#  include <sys/mman.h>
#  include <sys/stat.h>
#  include <unistd.h>
#elif defined(__ANDROID__)
#  include <sys/system_properties.h>
#  include <sys/mman.h>
#  include <sys/stat.h>
#  include <unistd.h>
#elif defined(__linux__)
#  include <sys/mman.h>
#  include <sys/stat.h>
#  include <unistd.h>
#endif

namespace pocketrt {

namespace {
inline uint32_t canvas_scale_coord(uint32_t idx, uint32_t n, uint32_t span) noexcept {
    if (n <= 1 || span <= 1) return 0;
    const double v = static_cast<double>(idx) * static_cast<double>(span - 1) / static_cast<double>(n - 1);
    return std::min(static_cast<uint32_t>(round_half_to_even_i(v)), span - 1);
}

} // namespace

// Computes exact MiniCPM-V 4.7 MTMD_POS_TYPE_CANVAS 4D positions (mapped via ZYXT or TYXZ)
// and returns the logical RoPE position advance `n_pos` for subsequent text tokens.
uint32_t build_minicpmv47_canvas_positions(
    const VisualCanvasInfo& canvas,
    uint32_t pos_0,
    bool section_order_zyxt,
    std::vector<int32_t>& out_pos_4d
) {
    const uint32_t origin = (pos_0 > 0) ? (pos_0 - 1) : 0;
    const uint32_t nx = canvas.ref_nx;
    const uint32_t ny = canvas.ref_ny;
    const bool tiled = (canvas.grid_x > 0 && canvas.grid_y > 0);
    const uint32_t canvas_w = tiled ? (canvas.grid_x * nx) : nx;
    const uint32_t canvas_h = tiled ? (canvas.grid_y * ny) : ny;
    const uint32_t n_col = canvas.grid_x;

    auto coord = [&](size_t entry, uint32_t row, uint32_t col) -> std::pair<uint32_t, uint32_t> {
        if (entry == 0) {
            const uint32_t gw = canvas.tiles[0].tok_w;
            const uint32_t gh = canvas.tiles[0].tok_h;
            return {canvas_scale_coord(row, gh, canvas_h), canvas_scale_coord(col, gw, canvas_w)};
        }
        const uint32_t crop = static_cast<uint32_t>(entry - 1);
        return {(crop / n_col) * ny + row, (crop % n_col) * nx + col};
    };

    uint32_t t = pos_0;
    bool seen = false;
    uint32_t prev_h = 0, prev_w = 0;
    auto advance = [&](uint32_t h, uint32_t w) {
        if (seen && (h < prev_h || (h == prev_h && w <= prev_w))) ++t;
        seen = true;
        prev_h = h;
        prev_w = w;
    };

    auto push_pos = [&](uint32_t h, uint32_t w) {
        const int32_t pt = static_cast<int32_t>(t);
        const int32_t py = static_cast<int32_t>(origin + h);
        const int32_t px = static_cast<int32_t>(origin + w);
        const int32_t pz = static_cast<int32_t>(origin);
        if (section_order_zyxt) {
            out_pos_4d.push_back(pz);
            out_pos_4d.push_back(py);
            out_pos_4d.push_back(px);
            out_pos_4d.push_back(pt);
        } else {
            out_pos_4d.push_back(pt);
            out_pos_4d.push_back(py);
            out_pos_4d.push_back(px);
            out_pos_4d.push_back(pz);
        }
    };

    for (size_t entry = 0; entry < canvas.tiles.size(); ++entry) {
        const auto& tm = canvas.tiles[entry];
        const auto [h0, w0] = coord(entry, 0, 0);
        const auto [h1, w1] = coord(entry, tm.tok_h - 1, tm.tok_w - 1);
        advance(h0, w0);
        for (uint32_t r = 0; r < tm.tok_h; ++r) {
            for (uint32_t c = 0; c < tm.tok_w; ++c) {
                const auto [h, w] = coord(entry, r, c);
                push_pos(h, w);
            }
        }
        prev_h = h1;
        prev_w = w1;
        for (uint32_t j = 0; j < tm.n_suffix; ++j) {
            const uint8_t m = tm.suffix_rows[j];
            uint32_t sh = 0, sw = 0;
            if (m == 0) {
                sh = canvas_h; sw = canvas_w;
            } else if (m == 1) {
                sh = (static_cast<uint32_t>(entry) / n_col) * ny;
                sw = (static_cast<uint32_t>(entry) % n_col) * nx;
            } else if (m == 2) {
                auto p = coord(entry, tm.tok_h - 1, tm.tok_w - 1);
                sh = p.first; sw = p.second;
            } else if (m == 3) {
                sh = ((static_cast<uint32_t>(entry) - 1) / n_col + 1) * ny - 1;
                sw = n_col * nx;
            }
            advance(sh, sw);
            push_pos(sh, sw);
        }
    }

    const uint32_t n_canvas = std::max(canvas_w, canvas_h);
    const uint32_t n_kv = (t - pos_0) + 1;
    return std::max(n_canvas, n_kv);
}


prt_status_t SessionImpl::generate_with_preencoded_vision(
    const char* prompt_utf8,
    const float* optional_visual_embeds,
    uint32_t num_visual_tokens,
    const prt_generation_options_t& opts,
    bool is_tool_catalog_schema,
    prt_token_callback_fn callback,
    void* user_data,
    std::string& out_text,
    prt_perf_metrics_t& metrics,
    const VisualCanvasInfo* optional_canvas
) {
    out_text.clear();
    const auto& hp = engine_.hparams();
    const auto& tok = engine_.tokenizer();
    const std::string prompt_str = prompt_utf8 ? std::string(prompt_utf8) : std::string();

    // Automatic Longest-Common-Prefix (LCP) KV Cache Reuse for full-prompt calls (e.g. OpenAI /v1/chat/completions,
    // Coding Agents with long System Prompts, edited-message retries, and restored .kvsnap sessions).
    // - Pure attention Transformers: O(1) KV rewind to ANY common prefix length `lcp`.
    // - Hybrid recurrent models (DeltaNet/ShortConv/PLE): exact-continuation reuse when `lcp == cached_tokens_.size()`.
    bool lcp_reused = false;
    std::vector<uint32_t> lcp_suffix_toks;
    if (!opts.continue_conversation) {
        const bool is_hybrid_rec = (hp.hybrid_qwen35 || hp.hybrid_lfm2 || hp.has_ple);
        const bool can_try_lcp =
            (num_visual_tokens == 0) &&
            (kv_cache_.pinned_len() == 0 || !is_hybrid_rec) &&
            (!gpu_only_kv_active_ || engine_.backend().has_active_llm_graph_session(&kv_cache_)) &&
            !cached_tokens_.empty() &&
            (cached_tokens_.size() == kv_cache_.current_len()) &&
            (kv_cache_.current_rope_pos() == kv_cache_.current_len()) &&
            (kv_cache_.total_evicted_tokens() == 0);
        if (can_try_lcp) {
            std::vector<uint32_t> full_toks = tok.encode(prompt_str, tok.should_add_bos());
            if (full_toks.empty()) full_toks.push_back(tok.bos_id());
            size_t lcp = 0;
            const size_t max_lcp = std::min(cached_tokens_.size(), full_toks.size() > 1 ? full_toks.size() - 1 : 0);
            while (lcp < max_lcp && cached_tokens_[lcp] != kVisualTokenSentinel && cached_tokens_[lcp] == full_toks[lcp]) {
                ++lcp;
            }
            if (!is_hybrid_rec && lcp > 0 && lcp >= kv_cache_.pinned_len()) {
                lcp = kv_cache_.clamp_safe_lcp_rewind(static_cast<uint32_t>(lcp));
                if (lcp > 0 && lcp >= kv_cache_.pinned_len()) {
                    if (lcp < kv_cache_.current_len()) {
                        kv_cache_.rewind_to(static_cast<uint32_t>(lcp), static_cast<uint32_t>(lcp));
                        engine_.backend().notify_host_kv_mutated(&kv_cache_);
                    }
                    cached_tokens_.resize(lcp);
                    has_pending_unfed_token_ = false;
                    lcp_suffix_toks.assign(full_toks.begin() + static_cast<ptrdiff_t>(lcp), full_toks.end());
                    lcp_reused = true;
                }
            } else if (is_hybrid_rec && lcp == cached_tokens_.size() && lcp > 0) {
                has_pending_unfed_token_ = false;
                lcp_suffix_toks.assign(full_toks.begin() + static_cast<ptrdiff_t>(lcp), full_toks.end());
                lcp_reused = true;
            }
        }
        if (!lcp_reused) {
            kv_cache_.clear(true); // rewind to pinned prefix if present!
            if (kv_cache_.pinned_len() == 0) {
                cached_tokens_.clear();
                gpu_only_kv_active_ = false;
                engine_.backend().invalidate_llm_graph(&kv_cache_);
            } else if (cached_tokens_.size() > kv_cache_.pinned_len()) {
                cached_tokens_.resize(kv_cache_.pinned_len());
                engine_.backend().notify_host_kv_mutated(&kv_cache_);
            }
            has_pending_unfed_token_ = false;
        }
    }

    const bool add_bos = tok.should_add_bos() && (kv_cache_.current_len() == 0);
    const VisionProjectorType vproj = (optional_canvas && num_visual_tokens > 0 && optional_visual_embeds != nullptr)
        ? optional_canvas->projector
        : VisionProjectorType::None;
    const bool is_mcpm47_vlm  = (vproj == VisionProjectorType::MiniCPMV47) ||
                                (optional_canvas && optional_canvas->is_minicpmv47_canvas && num_visual_tokens > 0 && optional_visual_embeds != nullptr);
    const bool is_qwen3vl_vlm = (vproj == VisionProjectorType::Qwen3VL);
    const bool is_lfm2_vlm    = (vproj == VisionProjectorType::LFM2);
    const bool is_idefics3_vlm= (vproj == VisionProjectorType::Idefics3);

    auto split_media_placeholder = [](const std::string& s, std::string& pre, std::string& suf) -> bool {
        for (const char* marker : {"<|image_pad|>", "<__media__>", "<image>"}) {
            const size_t pos = s.find(marker);
            if (pos != std::string::npos) {
                pre = s.substr(0, pos);
                suf = s.substr(pos + std::strlen(marker));
                return true;
            }
        }
        return false;
    };

    std::vector<uint32_t> prefix_toks;
    std::vector<uint32_t> suffix_toks;
    if (is_mcpm47_vlm) {
        std::string pre_s, suf_s;
        if (split_media_placeholder(prompt_str, pre_s, suf_s)) {
            if (pre_s.size() >= 11 && pre_s.compare(pre_s.size() - 11, 11, "</image_id>") == 0) {
                pre_s += "<image>";
            } else if (pre_s.size() < 7 || pre_s.compare(pre_s.size() - 7, 7, "<image>") != 0) {
                pre_s += "<image_id>0</image_id><image>";
            }
        } else {
            const std::string user_hdr = "<|im_start|>user\n";
            const size_t u_pos = prompt_str.find(user_hdr);
            if (u_pos != std::string::npos) {
                const size_t after = u_pos + user_hdr.size();
                pre_s = prompt_str.substr(0, after) + "<image_id>0</image_id><image>";
                suf_s = "\n" + prompt_str.substr(after);
            } else {
                pre_s = "<|im_start|>user\n<image_id>0</image_id><image>";
                suf_s = "\n" + prompt_str + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
            }
        }
        prefix_toks = tok.encode(pre_s, add_bos);
        suffix_toks = tok.encode(suf_s, false);
    } else if (is_qwen3vl_vlm) {
        std::string pre_s, suf_s;
        if (split_media_placeholder(prompt_str, pre_s, suf_s)) {
            if (pre_s.find("<|vision_start|>") == std::string::npos) pre_s += "<|vision_start|>";
            if (suf_s.find("<|vision_end|>") == std::string::npos)   suf_s = "<|vision_end|>" + suf_s;
        } else {
            const std::string user_hdr = "<|im_start|>user\n";
            const size_t u_pos = prompt_str.find(user_hdr);
            if (u_pos != std::string::npos) {
                const size_t after = u_pos + user_hdr.size();
                pre_s = prompt_str.substr(0, after) + "<|vision_start|>";
                suf_s = "<|vision_end|>" + prompt_str.substr(after);
            } else {
                pre_s = "<|im_start|>user\n<|vision_start|>";
                suf_s = "<|vision_end|>" + prompt_str + "<|im_end|>\n<|im_start|>assistant\n";
            }
        }
        prefix_toks = tok.encode(pre_s, add_bos);
        suffix_toks = tok.encode(suf_s, false);
    } else if (is_lfm2_vlm) {
        std::string pre_s, suf_s;
        if (split_media_placeholder(prompt_str, pre_s, suf_s)) {
            if (pre_s.find("<|image_start|>") == std::string::npos) pre_s += "<|image_start|>";
            if (suf_s.find("<|image_end|>") == std::string::npos)   suf_s = "<|image_end|>" + suf_s;
        } else {
            const std::string user_hdr = "<|im_start|>user\n";
            const size_t u_pos = prompt_str.find(user_hdr);
            if (u_pos != std::string::npos) {
                const size_t after = u_pos + user_hdr.size();
                pre_s = prompt_str.substr(0, after) + "<|image_start|>";
                suf_s = "<|image_end|>" + prompt_str.substr(after);
            } else {
                pre_s = "<|im_start|>user\n<|image_start|>";
                suf_s = "<|image_end|>" + prompt_str + "<|im_end|>\n<|im_start|>assistant\n";
            }
        }
        prefix_toks = tok.encode(pre_s, add_bos);
        suffix_toks = tok.encode(suf_s, false);
    } else if (is_idefics3_vlm) {
        std::string pre_s, suf_s;
        if (split_media_placeholder(prompt_str, pre_s, suf_s)) {
            if (pre_s.find("<global-img>") == std::string::npos) pre_s += "<fake_token_around_image><global-img>";
            if (suf_s.find("<fake_token_around_image>") == std::string::npos) suf_s = "<fake_token_around_image>" + suf_s;
        } else if (prompt_str.find("User:") != std::string::npos) {
            const size_t u_pos = prompt_str.find("User:");
            const size_t after = u_pos + 5;
            pre_s = prompt_str.substr(0, after) + "<fake_token_around_image><global-img>";
            suf_s = "<fake_token_around_image>" + prompt_str.substr(after);
        } else {
            pre_s = "User:<fake_token_around_image><global-img>";
            suf_s = "<fake_token_around_image>" + prompt_str + "<end_of_utterance>\nAssistant:";
        }
        // SmolVLM2 BOS token (id=1) is `<|im_start|>`: avoid doubling if caller already prefixed `<|im_start|>`.
        const bool smol_bos = add_bos && (pre_s.compare(0, 12, "<|im_start|>") != 0);
        prefix_toks = tok.encode(pre_s, smol_bos);
        suffix_toks = tok.encode(suf_s, false);
    } else if (num_visual_tokens > 0 && optional_visual_embeds != nullptr) {
        std::string pre_s, suf_s;
        if (split_media_placeholder(prompt_str, pre_s, suf_s)) {
            if (!pre_s.empty()) {
                prefix_toks = tok.encode(pre_s, add_bos);
                suffix_toks = tok.encode(suf_s, false);
            } else {
                suffix_toks = tok.encode(suf_s, add_bos);
            }
        } else {
            suffix_toks = tok.encode(prompt_str, add_bos);
        }
    } else if (lcp_reused) {
        suffix_toks = std::move(lcp_suffix_toks);
    } else {
        suffix_toks = tok.encode(prompt_str, add_bos);
        if (suffix_toks.empty() && num_visual_tokens == 0) {
            suffix_toks.push_back(tok.bos_id());
        }
    }

    // Automatic dynamic `<tools>...</tools>` span pinning (R01): keeps mid-thread tool schemas
    // immune from sliding-window eviction and in exact FP16 under PRT_KV_QUANT_TURBO3_2ZONE!
    if (engine_.config().enable_prefix_kv_pinning && num_visual_tokens == 0 &&
        prompt_str.find("<tools>") != std::string::npos) {
        const uint32_t span_base = (opts.continue_conversation || !lcp_reused)
            ? (lcp_reused ? 0u : kv_cache_.current_len())
            : 0u;
        const bool span_bos = tok.should_add_bos() && (span_base == 0u);
        size_t search_pos = 0;
        while (true) {
            const size_t ts = prompt_str.find("<tools>", search_pos);
            if (ts == std::string::npos) break;
            const size_t te_tag = prompt_str.find("</tools>", ts + 7u);
            if (te_tag == std::string::npos) break;
            const size_t te = te_tag + 8u;
            const uint32_t tok_s = span_base + static_cast<uint32_t>(tok.encode(prompt_str.substr(0, ts), span_bos).size());
            const uint32_t tok_e = span_base + static_cast<uint32_t>(tok.encode(prompt_str.substr(0, te), span_bos).size());
            if (tok_e > tok_s) {
                engine_.backend().sync_llm_graph_to_host_kv(&kv_cache_);
                kv_cache_.add_pinned_span(tok_s, tok_e);
                engine_.backend().notify_host_kv_mutated(&kv_cache_);
            }
            search_pos = te;
        }
    }

    const uint32_t new_prompt_toks = static_cast<uint32_t>(prefix_toks.size() + suffix_toks.size());
    if (opts.continue_conversation && has_pending_unfed_token_) {
        prefix_toks.insert(prefix_toks.begin(), pending_unfed_token_);
        has_pending_unfed_token_ = false;
    }
    const uint32_t total_prompt_toks = static_cast<uint32_t>(prefix_toks.size() + suffix_toks.size());
    const uint32_t total_prefill = num_visual_tokens + total_prompt_toks;
    metrics.prompt_tokens = new_prompt_toks;
    metrics.visual_tokens = num_visual_tokens;

    if (kv_cache_.current_len() + total_prefill >= kv_cache_.max_seq_len() &&
        engine_.config().sliding_window_sink_tokens == 0) {
        return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
    }

    const bool constrained = (opts.json_schema != nullptr && opts.json_schema[0] != '\0');
    if (constrained) {
        bool ok = is_tool_catalog_schema
            ? json_fsm_.compile_tool_catalog(opts.json_schema, tok)
            : json_fsm_.compile_json_schema(opts.json_schema, tok);
        if (!ok) return PRT_ERR_SCHEMA_INVALID;
    }

    StaticArena::Scope gen_scope(arena_);
    float* logits = arena_.alloc_array<float>(hp.vocab_size);
    if (!logits) return PRT_ERR_MEMORY_BUDGET_EXCEEDED;

    // 1. Prefill visual embeddings + text prompt embeddings (with chunked prefill & exact 4D IMRoPE)
    const bool has_repeat_penalty = (!constrained && std::isfinite(opts.repeat_penalty) &&
                                     opts.repeat_penalty > 1.0001f && opts.penalty_last_n > 0u);
    const bool greedy_unconstrained = (!constrained && opts.temperature <= 1e-5f && !has_repeat_penalty);
    const bool use_qwen4_mtp = (!constrained && opts.enable_speculative_decode &&
                                hp.is_qwen4 && hp.has_mtp &&
                                (!hp.hybrid_qwen35 || rec_verify_save_mmap_ != nullptr) &&
                                (!hp.has_ple || ple_verify_save_mmap_ != nullptr));
    const uint32_t q4_hc_dim = hp.is_qwen4 ? (hp.hc_mult * hp.hidden_dim) : 0u;
    if (!opts.continue_conversation) {
        mtp_kv_synced_ = false;
    }
    if (use_qwen4_mtp && kv_cache_.current_len() == 0) {
        mtp_pending_h_.assign(q4_hc_dim, 0.0f);
        kv_cache_.set_mtp_kv_len(0);
        mtp_kv_synced_ = true;
    }
    bool pre_argmax_ok = false;
    uint32_t pre_argmax_id = 0;

    auto t_pre0 = Clock::now();
    {
        // If constrained & jump-ahead has an initial deterministic prefix (e.g. `{"merchant":"`),
        // fuse the initial jump-ahead tokens RIGHT into the prefill batch for 0 extra forward steps!
        std::vector<uint32_t> init_fast;
        if (constrained) {
            init_fast = json_fsm_.pop_jump_ahead_tokens(opts.enable_jump_ahead_fsm);
            if (kv_cache_.current_len() + total_prefill + init_fast.size() >= kv_cache_.max_seq_len()) {
                init_fast.clear();
            }
        }

        const uint32_t full_len = total_prefill + static_cast<uint32_t>(init_fast.size());
        std::vector<float> full_embeds(static_cast<size_t>(full_len) * hp.hidden_dim);
        std::vector<uint32_t> full_tok_ids;
        if (hp.has_ple || hp.gemma4_ple_dim > 0u) {
            full_tok_ids.reserve(full_len);
            const uint32_t img_tid = static_cast<uint32_t>(hp.ple_image_token_id != 0 ? hp.ple_image_token_id : hp.ple_eos_token_id);
            full_tok_ids.insert(full_tok_ids.end(), prefix_toks.begin(), prefix_toks.end());
            full_tok_ids.insert(full_tok_ids.end(), num_visual_tokens, img_tid);
            full_tok_ids.insert(full_tok_ids.end(), suffix_toks.begin(), suffix_toks.end());
            full_tok_ids.insert(full_tok_ids.end(), init_fast.begin(), init_fast.end());
        }
        std::vector<int32_t> full_pos_4d;
        uint32_t final_rope_pos = kv_cache_.current_rope_pos();
        const uint32_t vis_start_in_full = static_cast<uint32_t>(prefix_toks.size());

        if (is_mcpm47_vlm || is_qwen3vl_vlm) {
            full_pos_4d.reserve(static_cast<size_t>(full_len) * 4);
            size_t cur = 0;
            // (a) Prefix text tokens
            if (!prefix_toks.empty()) {
                engine_.embed_tokens(prefix_toks.data(), static_cast<uint32_t>(prefix_toks.size()),
                                     full_embeds.data() + cur * hp.hidden_dim);
                for (size_t i = 0; i < prefix_toks.size(); ++i) {
                    const int32_t p = static_cast<int32_t>(final_rope_pos++);
                    full_pos_4d.push_back(p); full_pos_4d.push_back(p);
                    full_pos_4d.push_back(p); full_pos_4d.push_back(0);
                }
                cur += prefix_toks.size();
            }
            // (b) Visual tokens with model-native 3D/4D IMRoPE coordinates
            std::memcpy(full_embeds.data() + cur * hp.hidden_dim,
                        optional_visual_embeds,
                        static_cast<size_t>(num_visual_tokens) * hp.hidden_dim * sizeof(float));
            if (is_mcpm47_vlm) {
                const uint32_t canvas_n_pos = build_minicpmv47_canvas_positions(
                    *optional_canvas, final_rope_pos, hp.rope_section_order_zyxt, full_pos_4d
                );
                final_rope_pos += canvas_n_pos;
            } else {
                // Qwen3-VL 3D TYXZ IMRoPE: (pos_0, pos_0 + r, pos_0 + c, 0), advance by max(tok_w, tok_h)
                const uint32_t tw = optional_canvas->ref_nx;
                const uint32_t th = optional_canvas->ref_ny;
                const int32_t p0 = static_cast<int32_t>(final_rope_pos);
                for (uint32_t r = 0; r < th; ++r) {
                    for (uint32_t c = 0; c < tw; ++c) {
                        full_pos_4d.push_back(p0);
                        full_pos_4d.push_back(p0 + static_cast<int32_t>(r));
                        full_pos_4d.push_back(p0 + static_cast<int32_t>(c));
                        full_pos_4d.push_back(0);
                    }
                }
                final_rope_pos += std::max(tw, th);
            }
            cur += num_visual_tokens;
            // (c) Suffix text tokens + fused initial JSON jump-ahead tokens
            if (!suffix_toks.empty()) {
                engine_.embed_tokens(suffix_toks.data(), static_cast<uint32_t>(suffix_toks.size()),
                                     full_embeds.data() + cur * hp.hidden_dim);
                for (size_t i = 0; i < suffix_toks.size(); ++i) {
                    const int32_t p = static_cast<int32_t>(final_rope_pos++);
                    full_pos_4d.push_back(p); full_pos_4d.push_back(p);
                    full_pos_4d.push_back(p); full_pos_4d.push_back(0);
                }
                cur += suffix_toks.size();
            }
            if (!init_fast.empty()) {
                engine_.embed_tokens(init_fast.data(), static_cast<uint32_t>(init_fast.size()),
                                     full_embeds.data() + cur * hp.hidden_dim);
                for (size_t i = 0; i < init_fast.size(); ++i) {
                    const int32_t p = static_cast<int32_t>(final_rope_pos++);
                    full_pos_4d.push_back(p); full_pos_4d.push_back(p);
                    full_pos_4d.push_back(p); full_pos_4d.push_back(0);
                }
                cur += init_fast.size();
            }
        } else {
            size_t cur = 0;
            if (!prefix_toks.empty()) {
                engine_.embed_tokens(prefix_toks.data(), static_cast<uint32_t>(prefix_toks.size()),
                                     full_embeds.data() + cur * hp.hidden_dim);
                cur += prefix_toks.size();
            }
            if (num_visual_tokens > 0 && optional_visual_embeds) {
                std::memcpy(full_embeds.data() + cur * hp.hidden_dim, optional_visual_embeds,
                            static_cast<size_t>(num_visual_tokens) * hp.hidden_dim * sizeof(float));
                cur += num_visual_tokens;
            }
            if (!suffix_toks.empty()) {
                engine_.embed_tokens(suffix_toks.data(), static_cast<uint32_t>(suffix_toks.size()),
                                     full_embeds.data() + cur * hp.hidden_dim);
                cur += suffix_toks.size();
            }
            if (!init_fast.empty()) {
                engine_.embed_tokens(init_fast.data(), static_cast<uint32_t>(init_fast.size()),
                                     full_embeds.data() + cur * hp.hidden_dim);
                cur += init_fast.size();
            }
            final_rope_pos += full_len;
        }

        // Chunked prefill keeps StaticArena compact (<48 MB) even for multi-slice HD images!
        const bool has_ds = (is_qwen3vl_vlm && optional_canvas && optional_canvas->n_deepstack_layers > 0 &&
                             !optional_canvas->deepstack_embeds.empty());
        const uint32_t* pre_sparse_ids = nullptr;
        uint32_t pre_sparse_cnt = 0;
        if (constrained) json_fsm_.sparse_candidate_tokens(pre_sparse_ids, pre_sparse_cnt);
        uint32_t chunk_lim = std::max(1u, prefill_chunk_limit_);
        if (engine_.config().sliding_window_sink_tokens > 0) {
            const uint32_t keep_pfx = std::max(kv_cache_.pinned_len(), engine_.config().sliding_window_sink_tokens);
            if (kv_cache_.max_seq_len() <= keep_pfx + 1u) return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
            chunk_lim = std::min<uint32_t>(chunk_lim, kv_cache_.max_seq_len() - keep_pfx);
        }
        std::vector<float> prefill_h_chunk;
        std::vector<float> mtp_h_chunk;
        for (uint32_t off = 0; off < full_len; off += chunk_lim) {
            if (is_cancelled()) {
                reset(true);
                return PRT_ERR_CANCELLED;
            }
            const uint32_t cnt = std::min(chunk_lim, full_len - off);
            if (kv_cache_.current_len() + cnt > kv_cache_.max_seq_len() &&
                !maybe_evict_sliding_window(cnt)) {
                return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
            }
            const bool is_last = (off + cnt == full_len);
            const uint32_t chunk_start = kv_cache_.current_len();
            const bool want_mtp_chunk = (use_qwen4_mtp && mtp_kv_synced_ && chunk_start == kv_cache_.mtp_kv_len() &&
                                         mtp_pending_h_.size() == q4_hc_dim);
            if (want_mtp_chunk) {
                prefill_h_chunk.resize(static_cast<size_t>(cnt) * q4_hc_dim);
            }
            const int32_t* pos_ptr = full_pos_4d.empty() ? nullptr : (full_pos_4d.data() + static_cast<size_t>(off) * 4);
            DeepStackBatchView ds_view {};
            const DeepStackBatchView* ds_ptr = nullptr;
            if (has_ds) {
                const uint32_t ov_lo = std::max(off, vis_start_in_full);
                const uint32_t ov_hi = std::min(off + cnt, vis_start_in_full + num_visual_tokens);
                if (ov_lo < ov_hi) {
                    const uint32_t vis_idx = ov_lo - vis_start_in_full;
                    ds_view.data = optional_canvas->deepstack_embeds.data() +
                                   static_cast<size_t>(vis_idx) * optional_canvas->n_deepstack_layers * hp.hidden_dim;
                    ds_view.batch_offset = ov_lo - off;
                    ds_view.count = ov_hi - ov_lo;
                    ds_view.n_layers = optional_canvas->n_deepstack_layers;
                    ds_ptr = &ds_view;
                }
            }
            prt_status_t st = engine_.forward_llm_embeddings(
                full_embeds.data() + static_cast<size_t>(off) * hp.hidden_dim,
                cnt,
                chunk_start,
                kv_cache_,
                arena_,
                is_last ? logits : nullptr,
                pos_ptr,
                is_last ? pre_sparse_ids : nullptr,
                is_last ? pre_sparse_cnt : 0u,
                ds_ptr,
                false,
                nullptr,
                (is_last && greedy_unconstrained) ? &pre_argmax_id : nullptr,
                (is_last && greedy_unconstrained) ? &pre_argmax_ok : nullptr,
                full_tok_ids.empty() ? nullptr : (full_tok_ids.data() + off),
                want_mtp_chunk ? prefill_h_chunk.data() : nullptr
            );
            if (st != PRT_OK) return st;

            if (want_mtp_chunk) {
                mtp_h_chunk.resize(static_cast<size_t>(cnt) * q4_hc_dim);
                std::memcpy(mtp_h_chunk.data(), mtp_pending_h_.data(), size_t(q4_hc_dim) * sizeof(float));
                if (cnt > 1u) {
                    std::memcpy(mtp_h_chunk.data() + q4_hc_dim, prefill_h_chunk.data(),
                                size_t(cnt - 1u) * q4_hc_dim * sizeof(float));
                }
                prt_status_t mst = engine_.forward_qwen4_mtp(
                    full_embeds.data() + static_cast<size_t>(off) * hp.hidden_dim,
                    mtp_h_chunk.data(), cnt, chunk_start, kv_cache_, arena_, nullptr, false, nullptr
                );
                if (mst == PRT_OK) {
                    kv_cache_.set_mtp_kv_len(chunk_start + cnt);
                    std::memcpy(mtp_pending_h_.data(),
                                prefill_h_chunk.data() + size_t(cnt - 1u) * q4_hc_dim,
                                size_t(q4_hc_dim) * sizeof(float));
                } else {
                    mtp_kv_synced_ = false;
                }
            } else if (use_qwen4_mtp) {
                mtp_kv_synced_ = false;
            }
        }
        kv_cache_.set_rope_pos(final_rope_pos);
        engine_.backend().sync_llm_graph_to_host_kv(&kv_cache_);
        kv_cache_.commit_prompt_tail(kv_cache_.current_len());

        // Record newly materialized prefill token IDs for O(1) LCP prefix reuse on future requests.
        if (kv_cache_.total_evicted_tokens() == 0 &&
            kv_cache_.current_rope_pos() == kv_cache_.current_len() &&
            cached_tokens_.size() + full_len == kv_cache_.current_len() &&
            cached_tokens_.size() + full_len <= cached_tokens_.capacity()) {
            cached_tokens_.insert(cached_tokens_.end(), prefix_toks.begin(), prefix_toks.end());
            cached_tokens_.insert(cached_tokens_.end(), num_visual_tokens, kVisualTokenSentinel);
            cached_tokens_.insert(cached_tokens_.end(), suffix_toks.begin(), suffix_toks.end());
            cached_tokens_.insert(cached_tokens_.end(), init_fast.begin(), init_fast.end());
        } else {
            cached_tokens_.clear();
        }

        for (uint32_t fid : init_fast) {
            const std::string& piece = tok.decode_token(fid);
            out_text += piece;
            ++metrics.generated_tokens_total;
            if (opts.enable_jump_ahead_fsm) ++metrics.jump_ahead_tokens_fast;
            if (callback && !callback(piece.c_str(), fid, true, user_data)) return PRT_ERR_CANCELLED;
        }
    }
    auto t_pre1 = Clock::now();
    metrics.prefill_ms = elapsed_ms(t_pre0, t_pre1);

    auto sync_cached_tokens = [&](const uint32_t* ids, size_t n) {
        if (n == 0) return;
        if (kv_cache_.total_evicted_tokens() == 0 &&
            kv_cache_.current_rope_pos() == kv_cache_.current_len() &&
            cached_tokens_.size() + n == kv_cache_.current_len() &&
            cached_tokens_.size() + n <= cached_tokens_.capacity()) {
            cached_tokens_.insert(cached_tokens_.end(), ids, ids + n);
        } else {
            cached_tokens_.clear();
        }
    };

    // 2. Autoregressive Decode + Jump-Ahead Micro-Prefill + Lossless Speculative Verify Loop
    const uint32_t max_new = opts.max_new_tokens > 0 ? opts.max_new_tokens : 256u;
    const bool backend_spec_ok = !engine_.backend().has_active_llm_graph_session(&kv_cache_) ||
                                 (engine_.backend().type() == PRT_BACKEND_METAL);
    const bool use_spec = (opts.enable_speculative_decode &&
                           !hp.is_qwen4 &&
                           backend_spec_ok &&
                           (!constrained || opts.temperature <= 1e-5f) &&
                           (!hp.hybrid_qwen35 || rec_verify_save_mmap_ != nullptr));
    const uint32_t spec_max_k = std::min<uint32_t>(
        3u, opts.speculative_draft_tokens > 0 ? opts.speculative_draft_tokens : 3u
    );
    if (use_spec) {
        if (!opts.continue_conversation) draft_provider_.reset();
        if (!prefix_toks.empty()) draft_provider_.observe_tokens(prefix_toks.data(), prefix_toks.size());
        if (!suffix_toks.empty()) draft_provider_.observe_tokens(suffix_toks.data(), suffix_toks.size());
    }

    struct SampleCand {
        float score;
        uint32_t id;
    };
    SampleCand* sample_cands = (!constrained && opts.temperature > 1e-5f)
        ? arena_.alloc_array<SampleCand>(hp.vocab_size)
        : nullptr;

    // Zero-malloc fixed-capacity ring buffer for recent prompt + output tokens (`repeat_penalty`).
    const uint32_t pen_cap = has_repeat_penalty ? std::min<uint32_t>(opts.penalty_last_n, 256u) : 0u;
    uint32_t penalty_ring[256] = {};
    uint32_t penalty_len = 0u;
    uint32_t penalty_head = 0u;
    auto record_penalty_tok = [&](uint32_t tid) noexcept {
        if (pen_cap == 0u || tid >= hp.vocab_size) return;
        if (penalty_len < pen_cap) {
            penalty_ring[penalty_len++] = tid;
        } else {
            penalty_ring[penalty_head] = tid;
            penalty_head = (penalty_head + 1u) % pen_cap;
        }
    };
    if (pen_cap > 0u) {
        if (!cached_tokens_.empty()) {
            uint32_t tmp_hist[256];
            uint32_t n_hist = 0u;
            for (size_t idx = cached_tokens_.size(); idx > 0 && n_hist < pen_cap; --idx) {
                const uint32_t tid = cached_tokens_[idx - 1u];
                if (tid < hp.vocab_size) tmp_hist[n_hist++] = tid;
            }
            for (uint32_t k = n_hist; k > 0; --k) {
                record_penalty_tok(tmp_hist[k - 1u]);
            }
        } else {
            for (uint32_t tid : prefix_toks) record_penalty_tok(tid);
            for (uint32_t tid : suffix_toks) record_penalty_tok(tid);
        }
    }

    auto apply_repeat_penalty_scoped = [&](float* mut_row,
                                           const uint32_t* extra_recent,
                                           uint32_t n_extra,
                                           uint32_t (&uniq_ids)[256],
                                           float (&saved_vals)[256]) noexcept -> uint32_t {
        if (!has_repeat_penalty || pen_cap == 0u) return 0u;
        uint32_t n_uniq = 0u;
        const uint32_t take_extra = std::min<uint32_t>(pen_cap, n_extra);
        const uint32_t take_ring  = std::min<uint32_t>(penalty_len, pen_cap - take_extra);
        auto push_uniq = [&](uint32_t tid) noexcept {
            if (tid >= hp.vocab_size) return;
            for (uint32_t u = 0; u < n_uniq; ++u) {
                if (uniq_ids[u] == tid) return;
            }
            uniq_ids[n_uniq] = tid;
            saved_vals[n_uniq] = mut_row[tid];
            const float lv = mut_row[tid];
            mut_row[tid] = (lv < 0.0f) ? (lv * opts.repeat_penalty) : (lv / opts.repeat_penalty);
            ++n_uniq;
        };
        const uint32_t ring_skip = penalty_len - take_ring;
        for (uint32_t r = 0; r < take_ring; ++r) {
            const uint32_t idx = (penalty_len < pen_cap)
                ? (ring_skip + r)
                : ((penalty_head + ring_skip + r) % pen_cap);
            push_uniq(penalty_ring[idx]);
        }
        for (uint32_t e = n_extra - take_extra; e < n_extra; ++e) {
            push_uniq(extra_recent[e]);
        }
        return n_uniq;
    };

    auto restore_repeat_penalty_scoped = [](float* mut_row,
                                            const uint32_t (&uniq_ids)[256],
                                            const float (&saved_vals)[256],
                                            uint32_t n_uniq) noexcept {
        for (uint32_t u = 0; u < n_uniq; ++u) {
            mut_row[uniq_ids[u]] = saved_vals[u];
        }
    };

    // Builds filtered target distribution over `sample_cands[0..out_n-1]` applying:
    // repeat_penalty -> min_p (log-domain threshold) -> top_k (O(N) nth_element) -> temperature softmax -> top_p nucleus.
    auto build_filtered_dist = [&](float* mut_row,
                                   const uint32_t* extra_recent,
                                   uint32_t n_extra,
                                   uint32_t& out_best_id,
                                   uint32_t& out_n_cands) noexcept -> float {
        uint32_t uniq_ids[256];
        float saved_vals[256];
        const uint32_t n_uniq = apply_repeat_penalty_scoped(mut_row, extra_recent, n_extra, uniq_ids, saved_vals);

        uint32_t best_id = 0u;
        float max_l = -INFINITY;
        for (uint32_t v = 0u; v < hp.vocab_size; ++v) {
            const float lv = mut_row[v];
            if (std::isfinite(lv) && lv > max_l) {
                max_l = lv;
                best_id = v;
            }
        }
        out_best_id = best_id;
        out_n_cands = 0u;

        if (!std::isfinite(max_l) || opts.temperature <= 1e-5f || !sample_cands || opts.top_k == 1u) {
            restore_repeat_penalty_scoped(mut_row, uniq_ids, saved_vals, n_uniq);
            if (sample_cands) {
                sample_cands[0] = {1.0f, best_id};
                out_n_cands = 1u;
            }
            return 1.0f;
        }

        const float eff_min_p = (opts.min_p > 0.0f && opts.min_p < 1.0f) ? opts.min_p : 0.0f;
        const float min_logit = (eff_min_p > 0.0f)
            ? (max_l + std::log(eff_min_p) * opts.temperature)
            : -1e30f;

        uint32_t n_cands = 0u;
        for (uint32_t v = 0u; v < hp.vocab_size; ++v) {
            const float lv = mut_row[v];
            if (std::isfinite(lv) && lv >= min_logit) {
                sample_cands[n_cands++] = {lv, v};
            }
        }
        restore_repeat_penalty_scoped(mut_row, uniq_ids, saved_vals, n_uniq);

        if (n_cands == 0u) {
            sample_cands[0] = {1.0f, best_id};
            out_n_cands = 1u;
            return 1.0f;
        }

        const bool did_top_k = (opts.top_k > 0u && n_cands > opts.top_k);
        if (did_top_k) {
            std::nth_element(
                sample_cands, sample_cands + opts.top_k, sample_cands + n_cands,
                [](const SampleCand& a, const SampleCand& b) {
                    return (a.score != b.score) ? (a.score > b.score) : (a.id < b.id);
                }
            );
            n_cands = opts.top_k;
        }

        const bool need_top_p = (opts.top_p > 0.0f && opts.top_p < 1.0f && n_cands > 1u);
        if (need_top_p) {
            std::sort(
                sample_cands, sample_cands + n_cands,
                [](const SampleCand& a, const SampleCand& b) {
                    return (a.score != b.score) ? (a.score > b.score) : (a.id < b.id);
                }
            );
        }

        const float inv_temp = 1.0f / opts.temperature;
        float sum = 0.0f;
        for (uint32_t k = 0u; k < n_cands; ++k) {
            const float p = std::exp((sample_cands[k].score - max_l) * inv_temp);
            sample_cands[k].score = p;
            sum += p;
        }

        if (need_top_p && sum > 0.0f) {
            const float target_mass = opts.top_p * sum;
            float cum = 0.0f;
            for (uint32_t k = 0u; k < n_cands; ++k) {
                cum += sample_cands[k].score;
                if (cum >= target_mass) {
                    n_cands = k + 1u;
                    sum = cum;
                    break;
                }
            }
        }

        // Restore canonical ascending token-ID CDF order for cross-backend (Ref/NEON/Metal/Vulkan) reproducibility.
        if ((did_top_k || need_top_p) && n_cands > 1u) {
            std::sort(
                sample_cands, sample_cands + n_cands,
                [](const SampleCand& a, const SampleCand& b) { return a.id < b.id; }
            );
        }

        out_n_cands = n_cands;
        return sum;
    };

    auto sample_logits_row = [&](float* row, uint32_t tok_step,
                                 const uint32_t* extra_recent = nullptr,
                                 uint32_t n_extra = 0u) -> uint32_t {
        uint32_t best_id = 0u;
        uint32_t n_cands = 0u;
        const float sum = build_filtered_dist(row, extra_recent, n_extra, best_id, n_cands);
        if (opts.temperature <= 1e-5f || n_cands <= 1u || !(sum > 0.0f) || !std::isfinite(sum)) {
            return (n_cands == 1u && sample_cands) ? sample_cands[0].id : best_id;
        }
        uint32_t x = (tok_step + static_cast<uint32_t>(opts.seed) + 1u) * 2654435761u;
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        const float r = (static_cast<float>(x & 0xFFFFFFu) / static_cast<float>(0x1000000u)) * sum;
        float acc = 0.0f;
        for (uint32_t k = 0u; k < n_cands; ++k) {
            acc += sample_cands[k].score;
            if (r <= acc) return sample_cands[k].id;
        }
        return sample_cands[n_cands - 1u].id;
    };

    // Lossless speculative verification for deterministic draft q(d) = 1:
    // Sampling directly from filtered target distribution p at `tok_step` achieves optimal acceptance
    // Pr(X = d) = p(d) = min(1, p(d)/1) & exact conditional residual Pr(X = v | X != d) = p(v)/(1 - p(d)),
    // while keeping M=1 standard and M=4 / MTP speculative decode 100% bit-exact at ALL temperatures!
    auto verify_draft_token = [&](float* row, uint32_t draft_id, uint32_t tok_step,
                                  uint32_t& out_target,
                                  const uint32_t* extra_recent = nullptr,
                                  uint32_t n_extra = 0u) -> bool {
        out_target = sample_logits_row(row, tok_step, extra_recent, n_extra);
        return out_target == draft_id;
    };

    bool has_pending_token = pre_argmax_ok;
    uint32_t pending_token = pre_argmax_id;
    uint32_t spec_backoff = 0;

    // Pre-allocated arena buffers for Qwen4 Native blk.40 MTP speculative decode (0 decode heap allocs!)
    const bool q4_mtp_active = (use_qwen4_mtp && mtp_kv_synced_ && mtp_pending_h_.size() == q4_hc_dim);
    uint32_t mtp_cu_ids[4] = {};
    uint32_t mtp_cu_cnt = 0;
    uint32_t mtp_cu_start_pos = 0;
    float* mtp_cu_h      = q4_mtp_active ? arena_.alloc_array<float>(4ULL * q4_hc_dim) : nullptr;
    float* mtp_h_cur     = q4_mtp_active ? arena_.alloc_array<float>(q4_hc_dim)        : nullptr;
    float* mtp_verify_h  = q4_mtp_active ? arena_.alloc_array<float>(4ULL * q4_hc_dim) : nullptr;
    float* mtp_chain_h   = q4_mtp_active ? arena_.alloc_array<float>(q4_hc_dim)        : nullptr;
    float* mtp_chain_nxt = q4_mtp_active ? arena_.alloc_array<float>(q4_hc_dim)        : nullptr;
    const bool q4_mtp_ready = (q4_mtp_active && mtp_cu_h && mtp_h_cur && mtp_verify_h && mtp_chain_h && mtp_chain_nxt);
    if (q4_mtp_ready) {
        std::memcpy(mtp_h_cur, mtp_pending_h_.data(), size_t(q4_hc_dim) * sizeof(float));
    }
    if (engine_.backend().type() == PRT_BACKEND_VULKAN &&
        engine_.backend().has_active_llm_graph_session(&kv_cache_)) {
        gpu_only_kv_active_ = true;
    }
    out_text.reserve(static_cast<size_t>(max_new) * 6u);
    std::vector<uint32_t> step_batch;
    step_batch.reserve(64);

    auto t_dec0 = Clock::now();

    while (metrics.generated_tokens_total < max_new) {
        if (kv_cache_.current_len() >= kv_cache_.max_seq_len() && !maybe_evict_sliding_window(1u)) {
            break;
        }
        if (is_cancelled()) {
            reset(true);
            return PRT_ERR_CANCELLED;
        }
        if (!has_pending_token && constrained && json_fsm_.is_finished()) break;

        uint32_t next_id = 0;
        if (has_pending_token) {
            next_id = pending_token;
            has_pending_token = false;
            if (!constrained && tok.is_eos(next_id)) break;
        } else if (constrained) {
            // First drain any pending deterministic jump-ahead tokens
            auto fast_toks = json_fsm_.pop_jump_ahead_tokens(opts.enable_jump_ahead_fsm);
            if (!fast_toks.empty()) {
                const uint32_t want_k = static_cast<uint32_t>(fast_toks.size());
                if (kv_cache_.current_len() + want_k > kv_cache_.max_seq_len()) {
                    maybe_evict_sliding_window(want_k);
                }
                const uint32_t k = std::min<uint32_t>(
                    want_k,
                    kv_cache_.max_seq_len() - kv_cache_.current_len()
                );
                StaticArena::Scope step_scope(arena_);
                DecodeNoMallocGuard nomalloc;
                float* fast_embeds = arena_.alloc_array<float>(static_cast<size_t>(k) * hp.hidden_dim);
                if (!fast_embeds) return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
                engine_.embed_tokens(fast_toks.data(), k, fast_embeds);

                const uint32_t* sparse_ids = nullptr;
                uint32_t sparse_cnt = 0;
                if (constrained) json_fsm_.sparse_candidate_tokens(sparse_ids, sparse_cnt);
                prt_status_t st = engine_.forward_llm_embeddings(
                    fast_embeds, k, kv_cache_.current_len(), kv_cache_, arena_, logits,
                    nullptr, sparse_ids, sparse_cnt, nullptr, false, nullptr, nullptr, nullptr,
                    fast_toks.data()
                );
                if (st != PRT_OK) return st;
                ++metrics.model_forward_steps;
                sync_cached_tokens(fast_toks.data(), k);
                if (use_spec) draft_provider_.observe_tokens(fast_toks.data(), k);

                for (uint32_t i = 0; i < k; ++i) {
                    const std::string& piece = tok.decode_token(fast_toks[i]);
                    out_text += piece;
                    ++metrics.generated_tokens_total;
                    if (opts.enable_jump_ahead_fsm) ++metrics.jump_ahead_tokens_fast;
                    if (callback && !callback(piece.c_str(), fast_toks[i], opts.enable_jump_ahead_fsm, user_data)) {
                        return PRT_ERR_CANCELLED;
                    }
                }
                continue;
            }

            if (json_fsm_.is_finished()) break;

            if (!json_fsm_.select_next_value_token(
                    logits, hp.vocab_size, opts.temperature,
                    metrics.generated_tokens_total + static_cast<uint32_t>(opts.seed), next_id)) {
                break;
            }
        } else {
            next_id = sample_logits_row(logits, metrics.generated_tokens_total);
            if (tok.is_eos(next_id)) break;
        }

        const std::string& piece = tok.decode_token(next_id);
        out_text += piece;
        ++metrics.generated_tokens_total;
        has_pending_unfed_token_ = true;
        pending_unfed_token_ = next_id;
        record_penalty_tok(next_id);
        if (callback && !callback(piece.c_str(), next_id, false, user_data)) {
            return PRT_ERR_CANCELLED;
        }
        if (use_spec) {
            draft_provider_.observe_tokens(&next_id, 1);
        }

        if (constrained && json_fsm_.is_finished()) break;
        if (metrics.generated_tokens_total >= max_new) break;

        // Qwen4 Native blk.40 MTP Lossless Speculative Decode (fused catch-up + draft -> M=K+1 verify -> O(1) rollback!)
        if (q4_mtp_ready && mtp_kv_synced_) {
            const uint32_t rem_gen = max_new - metrics.generated_tokens_total;
            const uint32_t mtp_k_cfg = (opts.speculative_draft_tokens > 0)
                ? std::min<uint32_t>(3u, opts.speculative_draft_tokens)
                : 1u;
            uint32_t k_lim = std::min<uint32_t>(mtp_k_cfg, rem_gen);
            if (kv_cache_.current_len() + 1u < kv_cache_.max_seq_len()) {
                k_lim = std::min<uint32_t>(k_lim, kv_cache_.max_seq_len() - kv_cache_.current_len() - 1u);
            } else {
                k_lim = 0u;
            }
            if (k_lim > 0) {
                const uint32_t saved_len  = kv_cache_.current_len();
                const uint32_t saved_rope = kv_cache_.current_rope_pos();
                const uint32_t base_gen   = metrics.generated_tokens_total;
                uint32_t draft_ids[4]     = {};
                uint32_t k_draft          = 0;
                uint32_t accepted         = 0;
                uint32_t next_after_verify = 0;
                prt_status_t vst          = PRT_OK;
                {
                    StaticArena::Scope step_scope(arena_);
                    DecodeNoMallocGuard nomalloc;

                    // 1. Draft 0 fused with any accepted catch-up tokens from previous round
                    const uint32_t m_d0 = mtp_cu_cnt + 1u;
                    const uint32_t d0_start = (mtp_cu_cnt > 0) ? mtp_cu_start_pos : saved_len;
                    uint32_t d0_toks[4] = {};
                    for (uint32_t i = 0; i < mtp_cu_cnt; ++i) d0_toks[i] = mtp_cu_ids[i];
                    d0_toks[mtp_cu_cnt] = next_id;

                    float* d0_embeds = arena_.alloc_array<float>(size_t(m_d0) * hp.hidden_dim);
                    float* d0_h_in   = arena_.alloc_array<float>(size_t(m_d0) * q4_hc_dim);
                    float* d0_h_out  = arena_.alloc_array<float>(size_t(m_d0) * q4_hc_dim);
                    if (!d0_embeds || !d0_h_in || !d0_h_out) return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
                    engine_.embed_tokens(d0_toks, m_d0, d0_embeds);
                    if (mtp_cu_cnt > 0) {
                        std::memcpy(d0_h_in, mtp_cu_h, size_t(mtp_cu_cnt) * q4_hc_dim * sizeof(float));
                    }
                    std::memcpy(d0_h_in + size_t(mtp_cu_cnt) * q4_hc_dim, mtp_h_cur, size_t(q4_hc_dim) * sizeof(float));

                    vst = engine_.forward_qwen4_mtp(
                        d0_embeds, d0_h_in, m_d0, d0_start, kv_cache_, arena_,
                        d0_h_out, /*compute_last_argmax=*/true, &draft_ids[0]
                    );
                    if (vst == PRT_OK) {
                        kv_cache_.set_mtp_kv_len(d0_start + m_d0);
                        mtp_cu_cnt = 0;
                        k_draft = 1u;
                        std::memcpy(mtp_chain_h, d0_h_out + size_t(m_d0 - 1u) * q4_hc_dim, size_t(q4_hc_dim) * sizeof(float));

                        // Optional multi-step chaining (j = 1 .. k_lim - 1)
                        float* dj_embed = (k_lim > 1u) ? arena_.alloc_array<float>(hp.hidden_dim) : nullptr;
                        for (uint32_t j = 1u; j < k_lim && dj_embed; ++j) {
                            if (tok.is_eos(draft_ids[j - 1u])) break;
                            engine_.embed_tokens(&draft_ids[j - 1u], 1u, dj_embed);
                            vst = engine_.forward_qwen4_mtp(
                                dj_embed, mtp_chain_h, 1u, saved_len + j, kv_cache_, arena_,
                                mtp_chain_nxt, /*compute_last_argmax=*/true, &draft_ids[j]
                            );
                            if (vst != PRT_OK) break;
                            std::memcpy(mtp_chain_h, mtp_chain_nxt, size_t(q4_hc_dim) * sizeof(float));
                            ++k_draft;
                        }
                    }

                    // 2. Trunk Verify M = k_draft + 1 with step-0 DeltaNet + PLE snapshots!
                    if (vst == PRT_OK && k_draft > 0) {
                        const uint32_t vm = k_draft + 1u;
                        uint32_t verify_ids[5] = {};
                        verify_ids[0] = next_id;
                        for (uint32_t i = 0; i < k_draft; ++i) verify_ids[i + 1u] = draft_ids[i];

                        int32_t ple_prev_before[4] = {-1, -1, -1, -1};
                        if (hp.has_ple) {
                            std::memcpy(ple_prev_before, kv_cache_.ple_prev_tokens(), sizeof(ple_prev_before));
                        }

                        float* verify_embeds = arena_.alloc_array<float>(size_t(vm) * hp.hidden_dim);
                        float* verify_logits = arena_.alloc_array<float>(size_t(vm) * hp.vocab_size);
                        if (!verify_embeds || !verify_logits) return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
                        engine_.embed_tokens(verify_ids, vm, verify_embeds);

                        uint32_t verify_argmax[4] = {};
                        bool verify_am_ok = false;
                        const bool greedy_v = (opts.temperature <= 1e-5f && !has_repeat_penalty);
                        vst = engine_.forward_llm_embeddings(
                            verify_embeds, vm, saved_len, kv_cache_, arena_, verify_logits,
                            nullptr, nullptr, 0, nullptr, /*compute_all_logits=*/true, nullptr,
                            greedy_v ? verify_argmax : nullptr,
                            greedy_v ? &verify_am_ok : nullptr,
                            verify_ids,
                            mtp_verify_h,
                            greedy_v,
                            rec_verify_save_mmap_,
                            ple_verify_save_mmap_
                        );
                        if (vst == PRT_OK) {
                            ++metrics.model_forward_steps;
                            metrics.speculative_tokens_drafted += k_draft;

                            bool all_ok = true;
                            for (uint32_t i = 0; i < k_draft; ++i) {
                                uint32_t target_id = 0;
                                bool matched = false;
                                if (verify_am_ok) {
                                    target_id = verify_argmax[i];
                                    matched = (target_id == draft_ids[i]);
                                } else {
                                    float* row = verify_logits + size_t(i) * hp.vocab_size;
                                    matched = verify_draft_token(row, draft_ids[i], base_gen + i, target_id, draft_ids, i);
                                }
                                if (matched) {
                                    if (tok.is_eos(draft_ids[i])) {
                                        all_ok = false;
                                        next_after_verify = draft_ids[i];
                                        break;
                                    }
                                    ++accepted;
                                } else {
                                    all_ok = false;
                                    next_after_verify = target_id;
                                    break;
                                }
                            }
                            if (all_ok) {
                                next_after_verify = verify_am_ok
                                    ? verify_argmax[k_draft]
                                    : sample_logits_row(verify_logits + size_t(k_draft) * hp.vocab_size, base_gen + k_draft, draft_ids, k_draft);
                            }

                            // 3. O(1) zero-replay rollback on accepted == 0 (or minimal replay if 0 < accepted < k_draft)
                            if (accepted < k_draft) {
                                if (rec_verify_save_mmap_ && kv_cache_.recurrent_bytes() > 0) {
                                    std::memcpy(kv_cache_.recurrent_data(), rec_verify_save_mmap_, kv_cache_.recurrent_bytes());
                                }
                                if (hp.has_ple) {
                                    if (ple_verify_save_mmap_ && kv_cache_.ple_conv_floats() > 0) {
                                        std::memcpy(kv_cache_.ple_conv_state(), ple_verify_save_mmap_,
                                                    kv_cache_.ple_conv_floats() * sizeof(float));
                                    }
                                    int32_t* pprev = kv_cache_.ple_prev_tokens();
                                    std::memcpy(pprev, ple_prev_before, sizeof(ple_prev_before));
                                    const uint32_t n_prev = kv_cache_.ple_n_prev();
                                    if (n_prev > 0) {
                                        for (uint32_t k = 0; k + 1u < n_prev; ++k) pprev[k] = pprev[k + 1u];
                                        pprev[n_prev - 1u] = static_cast<int32_t>(verify_ids[0]);
                                    }
                                }
                                kv_cache_.rewind_to(saved_len + 1u, saved_rope + 1u);
                                if (accepted > 0) {
                                    vst = engine_.forward_llm_embeddings(
                                        verify_embeds + hp.hidden_dim, accepted, saved_len + 1u,
                                        kv_cache_, arena_, nullptr, nullptr, nullptr, 0, nullptr,
                                        false, nullptr, nullptr, nullptr, verify_ids + 1u
                                    );
                                }
                            }

                            // 4. Stage next-round MTP catch-up & carryover h_tgt
                            mtp_cu_cnt = accepted;
                            mtp_cu_start_pos = saved_len + 1u;
                            for (uint32_t i = 0; i < accepted; ++i) {
                                mtp_cu_ids[i] = draft_ids[i];
                                std::memcpy(mtp_cu_h + size_t(i) * q4_hc_dim,
                                            mtp_verify_h + size_t(i) * q4_hc_dim,
                                            size_t(q4_hc_dim) * sizeof(float));
                            }
                            std::memcpy(mtp_h_cur,
                                        mtp_verify_h + size_t(accepted) * q4_hc_dim,
                                        size_t(q4_hc_dim) * sizeof(float));
                        }
                    }
                }
                if (vst != PRT_OK) return vst;
                has_pending_unfed_token_ = false;
                {
                    uint32_t committed_mtp[5];
                    committed_mtp[0] = next_id;
                    for (uint32_t i = 0; i < accepted; ++i) committed_mtp[i + 1u] = draft_ids[i];
                    sync_cached_tokens(committed_mtp, accepted + 1u);
                }

                bool hit_eos = false;
                for (uint32_t i = 0; i < accepted; ++i) {
                    if (metrics.generated_tokens_total >= max_new) break;
                    const uint32_t did = draft_ids[i];
                    if (tok.is_eos(did)) { hit_eos = true; break; }
                    const std::string& dpiece = tok.decode_token(did);
                    out_text += dpiece;
                    ++metrics.generated_tokens_total;
                    ++metrics.speculative_tokens_accepted;
                    record_penalty_tok(did);
                    if (callback && !callback(dpiece.c_str(), did, true, user_data)) {
                        mtp_kv_synced_ = false;
                        return PRT_ERR_CANCELLED;
                    }
                }
                if (hit_eos || metrics.generated_tokens_total >= max_new) {
                    if (mtp_cu_cnt > 0) mtp_kv_synced_ = false;
                    else if (mtp_pending_h_.size() == q4_hc_dim) {
                        std::memcpy(mtp_pending_h_.data(), mtp_h_cur, size_t(q4_hc_dim) * sizeof(float));
                    }
                    break;
                }
                has_pending_token = true;
                pending_token = next_after_verify;
                continue;
            }
        }

        // Lossless M=4 Speculative Verify fast path (Prompt-Lookup / N-gram Draft -> Metal Graph / 4-M SDOT GEMM)
        if (use_spec && !(constrained && json_fsm_.has_pending_jump_ahead())) {
            if (spec_backoff > 0) {
                --spec_backoff;
            } else {
                const uint32_t rem_gen = max_new - metrics.generated_tokens_total;
                uint32_t k_lim = std::min<uint32_t>(spec_max_k, rem_gen);
                if (kv_cache_.current_len() + k_lim + 1u > kv_cache_.max_seq_len()) {
                    maybe_evict_sliding_window(k_lim + 1u);
                }
                if (kv_cache_.current_len() + 1u < kv_cache_.max_seq_len()) {
                    k_lim = std::min<uint32_t>(k_lim, kv_cache_.max_seq_len() - kv_cache_.current_len() - 1u);
                } else {
                    k_lim = 0u;
                }

                uint32_t draft_ids[4] = {};
                const uint32_t k_draft = (k_lim > 0)
                    ? draft_provider_.propose(draft_ids, k_lim, tok.eos_id(), false)
                    : 0u;

                if (k_draft > 0) {
                    uint32_t verify_ids[5];
                    verify_ids[0] = next_id;
                    for (uint32_t i = 0; i < k_draft; ++i) verify_ids[i + 1u] = draft_ids[i];
                    const uint32_t vm = k_draft + 1u;
                    const uint32_t saved_len = kv_cache_.current_len();
                    const uint32_t saved_rope = kv_cache_.current_rope_pos();
                    const uint32_t base_gen = metrics.generated_tokens_total;

                    uint32_t accepted = 0;
                    uint32_t next_after_verify = 0;
                    bool stop_gen = false;
                    bool fsm_jumped = false;
                    prt_status_t vst = PRT_OK;
                    {
                        StaticArena::Scope step_scope(arena_);
                        DecodeNoMallocGuard nomalloc;
                        float* verify_embeds = arena_.alloc_array<float>(static_cast<size_t>(vm) * hp.hidden_dim);
                        float* verify_logits = arena_.alloc_array<float>(static_cast<size_t>(vm) * hp.vocab_size);
                        float* lfm2_snaps = (hp.hybrid_lfm2 && kv_cache_.recurrent_floats() > 0)
                            ? arena_.alloc_array<float>(static_cast<size_t>(vm) * kv_cache_.recurrent_floats())
                            : nullptr;
                        if (!verify_embeds || !verify_logits) {
                            return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
                        }
                        if (hp.hybrid_qwen35 && rec_verify_save_mmap_ && kv_cache_.recurrent_bytes() > 0) {
                            std::memcpy(rec_verify_save_mmap_, kv_cache_.recurrent_data(), kv_cache_.recurrent_bytes());
                        }
                        engine_.embed_tokens(verify_ids, vm, verify_embeds);

                        uint32_t verify_argmax[4] = {};
                        bool verify_am_ok = false;
                        const bool greedy_v = (!constrained && opts.temperature <= 1e-5f && !has_repeat_penalty &&
                                               !hp.hybrid_qwen35 && !hp.hybrid_lfm2);
                        vst = engine_.forward_llm_embeddings(
                            verify_embeds, vm, saved_len, kv_cache_, arena_, verify_logits,
                            nullptr, nullptr, 0, nullptr, /*compute_all_logits=*/true, lfm2_snaps,
                            greedy_v ? verify_argmax : nullptr,
                            greedy_v ? &verify_am_ok : nullptr,
                            verify_ids,
                            nullptr,
                            greedy_v
                        );
                        if (vst == PRT_OK) {
                            ++metrics.model_forward_steps;
                            metrics.speculative_tokens_drafted += k_draft;

                            bool all_ok = true;
                            for (uint32_t i = 0; i < k_draft; ++i) {
                                uint32_t target_id = 0;
                                bool matched = false;
                                if (constrained) {
                                    float* row = verify_logits + static_cast<size_t>(i) * hp.vocab_size;
                                    if (!json_fsm_.select_next_value_token(row, hp.vocab_size, 0.0f, 0u, target_id)) {
                                        all_ok = false;
                                        stop_gen = true;
                                        break;
                                    }
                                    matched = (target_id == draft_ids[i]);
                                } else if (verify_am_ok) {
                                    target_id = verify_argmax[i];
                                    matched = (target_id == draft_ids[i]);
                                } else {
                                    float* row = verify_logits + static_cast<size_t>(i) * hp.vocab_size;
                                    matched = verify_draft_token(row, draft_ids[i], base_gen + i, target_id, draft_ids, i);
                                }
                                if (matched) {
                                    if (!constrained && tok.is_eos(draft_ids[i])) {
                                        all_ok = false;
                                        next_after_verify = draft_ids[i];
                                        break;
                                    }
                                    ++accepted;
                                    if (constrained && json_fsm_.is_finished()) {
                                        all_ok = false;
                                        stop_gen = true;
                                        break;
                                    }
                                    if (constrained && json_fsm_.has_pending_jump_ahead()) {
                                        all_ok = false;
                                        fsm_jumped = true;
                                        break;
                                    }
                                } else {
                                    all_ok = false;
                                    next_after_verify = target_id;
                                    break;
                                }
                            }
                            if (all_ok) {
                                if (constrained) {
                                    if (!json_fsm_.select_next_value_token(
                                            verify_logits + static_cast<size_t>(k_draft) * hp.vocab_size,
                                            hp.vocab_size, 0.0f, 0u, next_after_verify)) {
                                        stop_gen = true;
                                    }
                                } else {
                                    next_after_verify = verify_am_ok
                                        ? verify_argmax[k_draft]
                                        : sample_logits_row(verify_logits + static_cast<size_t>(k_draft) * hp.vocab_size,
                                                            base_gen + k_draft, draft_ids, k_draft);
                                }
                            }

                            // Rewind rejected KV & recurrent states cleanly to exact position `saved_len + accepted + 1`
                            if (accepted < k_draft) {
                                if (hp.hybrid_lfm2 && lfm2_snaps && kv_cache_.recurrent_bytes() > 0) {
                                    std::memcpy(
                                        kv_cache_.recurrent_data(),
                                        lfm2_snaps + static_cast<size_t>(accepted) * kv_cache_.recurrent_floats(),
                                        kv_cache_.recurrent_bytes()
                                    );
                                    kv_cache_.rewind_to(saved_len + accepted + 1u, saved_rope + accepted + 1u);
                                } else if (hp.hybrid_qwen35 && rec_verify_save_mmap_ && kv_cache_.recurrent_bytes() > 0) {
                                    std::memcpy(kv_cache_.recurrent_data(), rec_verify_save_mmap_, kv_cache_.recurrent_bytes());
                                    kv_cache_.rewind_to(saved_len, saved_rope);
                                    vst = engine_.forward_llm_embeddings(
                                        verify_embeds, accepted + 1u, saved_len, kv_cache_, arena_, nullptr,
                                        nullptr, nullptr, 0, nullptr, false, nullptr, nullptr, nullptr, verify_ids
                                    );
                                } else {
                                    kv_cache_.rewind_to(saved_len + accepted + 1u, saved_rope + accepted + 1u);
                                }
                            }
                        }
                    }
                    if (vst != PRT_OK) return vst;
                    has_pending_unfed_token_ = false;
                    {
                        uint32_t committed_spec[5];
                        committed_spec[0] = next_id;
                        for (uint32_t i = 0; i < accepted; ++i) committed_spec[i + 1u] = draft_ids[i];
                        sync_cached_tokens(committed_spec, accepted + 1u);
                    }

                    bool hit_eos = false;
                    for (uint32_t i = 0; i < accepted; ++i) {
                        if (metrics.generated_tokens_total >= max_new) break;
                        const uint32_t did = draft_ids[i];
                        if (!constrained && tok.is_eos(did)) { hit_eos = true; break; }
                        const std::string& dpiece = tok.decode_token(did);
                        out_text += dpiece;
                        ++metrics.generated_tokens_total;
                        ++metrics.speculative_tokens_accepted;
                        record_penalty_tok(did);
                        draft_provider_.observe_tokens(&did, 1);
                        if (callback && !callback(dpiece.c_str(), did, true, user_data)) {
                            return PRT_ERR_CANCELLED;
                        }
                    }
                    if (hit_eos || stop_gen || metrics.generated_tokens_total >= max_new) break;
                    if (accepted == 0) {
                        spec_backoff = hp.hybrid_qwen35 ? 2u : 1u;
                    }
                    if (!fsm_jumped) {
                        has_pending_token = true;
                        pending_token = next_after_verify;
                    }
                    continue;
                }
            }
        }

        // If selecting `next_id` triggered a deterministic jump-ahead span (e.g. closing `"` -> `,"total":`),
        // fuse `next_id` + all jump-ahead tokens into ONE single batched micro-prefill pass!
        step_batch.clear();
        step_batch.push_back(next_id);
        if (constrained) {
            auto follow_fast = json_fsm_.pop_jump_ahead_tokens(opts.enable_jump_ahead_fsm);
            for (uint32_t fid : follow_fast) {
                if (metrics.generated_tokens_total >= max_new) break;
                step_batch.push_back(fid);
                const std::string& fpiece = tok.decode_token(fid);
                out_text += fpiece;
                ++metrics.generated_tokens_total;
                if (opts.enable_jump_ahead_fsm) ++metrics.jump_ahead_tokens_fast;
                if (use_spec) draft_provider_.observe_tokens(&fid, 1);
                if (callback && !callback(fpiece.c_str(), fid, opts.enable_jump_ahead_fsm, user_data)) {
                    return PRT_ERR_CANCELLED;
                }
            }
        }

        if (constrained && json_fsm_.is_finished()) break;
        const uint32_t bm_need = static_cast<uint32_t>(step_batch.size());
        if (kv_cache_.current_len() + bm_need > kv_cache_.max_seq_len() &&
            !maybe_evict_sliding_window(bm_need)) {
            break;
        }

        {
            StaticArena::Scope step_scope(arena_);
            DecodeNoMallocGuard nomalloc;
            const uint32_t bm = static_cast<uint32_t>(step_batch.size());
            float* step_embeds = arena_.alloc_array<float>(static_cast<size_t>(bm) * hp.hidden_dim);
            if (!step_embeds) return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
            engine_.embed_tokens(step_batch.data(), bm, step_embeds);

            const uint32_t* sparse_ids = nullptr;
            uint32_t sparse_cnt = 0;
            if (constrained) json_fsm_.sparse_candidate_tokens(sparse_ids, sparse_cnt);
            uint32_t step_argmax_id = 0;
            bool step_argmax_ok = false;
            const bool want_step_argmax = (greedy_unconstrained && bm == 1u);
            prt_status_t st = engine_.forward_llm_embeddings(
                step_embeds, bm, kv_cache_.current_len(), kv_cache_, arena_, logits,
                nullptr, sparse_ids, sparse_cnt, nullptr, false, nullptr,
                want_step_argmax ? &step_argmax_id : nullptr,
                want_step_argmax ? &step_argmax_ok : nullptr,
                step_batch.data()
            );
            if (st != PRT_OK) return st;
            if (step_argmax_ok) {
                has_pending_token = true;
                pending_token = step_argmax_id;
            }
            has_pending_unfed_token_ = false;
            ++metrics.model_forward_steps;
        }
        sync_cached_tokens(step_batch.data(), step_batch.size());
    }

    auto t_dec1 = Clock::now();
    metrics.decode_ms = std::max(0.001, elapsed_ms(t_dec0, t_dec1));
    const double dec_s = metrics.decode_ms / 1000.0;
    metrics.effective_tokens_per_sec = static_cast<double>(metrics.generated_tokens_total) / dec_s;
    metrics.single_step_tokens_per_sec = static_cast<double>(metrics.model_forward_steps) / dec_s;
    const double weight_gb = static_cast<double>(engine_.weight_bytes()) / (1024.0 * 1024.0 * 1024.0);
    metrics.effective_bandwidth_gbps = static_cast<double>(std::max(1u, metrics.model_forward_steps)) * weight_gb / dec_s;

    if (constrained) {
        JsonNode final_ast;
        if (!json_fsm_.is_finished() || !parse_json_strict(out_text, final_ast)) {
            return PRT_ERR_JSON_INCOMPLETE;
        }
    }

    return PRT_OK;
}


} // namespace pocketrt
