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

// ── SessionImpl ─────────────────────────────────────────────────────────────

SessionImpl::SessionImpl(EngineImpl& engine) : engine_(engine) {
    engine_.register_session_kv(&kv_cache_);
}

SessionImpl::~SessionImpl() {
    engine_.unregister_session_kv(&kv_cache_);
    if (rec_verify_save_mmap_ && rec_verify_save_bytes_ > 0) {
#if defined(__APPLE__) || defined(__linux__) || defined(__ANDROID__)
        ::munmap(rec_verify_save_mmap_, rec_verify_save_bytes_);
#else
        std::free(rec_verify_save_mmap_);
#endif
        rec_verify_save_mmap_ = nullptr;
        rec_verify_save_bytes_ = 0;
    }
    if (ple_verify_save_mmap_ && ple_verify_save_bytes_ > 0) {
#if defined(__APPLE__) || defined(__linux__) || defined(__ANDROID__)
        ::munmap(ple_verify_save_mmap_, ple_verify_save_bytes_);
#else
        std::free(ple_verify_save_mmap_);
#endif
        ple_verify_save_mmap_ = nullptr;
        ple_verify_save_bytes_ = 0;
    }
}

prt_status_t SessionImpl::init() {
    const auto& hp = engine_.hparams();
    const auto& pol = engine_.memory_policy();

    const uint32_t kv_layers = hp.has_lastkv
        ? (1u + (hp.has_mtp ? 1u : 0u))
        : (hp.gemma4_kv_owned_layers > 0u ? hp.gemma4_kv_owned_layers
        : ((hp.hybrid_qwen35 || hp.hybrid_lfm2)
            ? (std::max(1u, hp.n_attn_layers) + (hp.has_mtp ? 1u : 0u))
            : hp.n_layers));
    const prt_kv_quant_t kv_quant = engine_.resolved_kv_quant();
    const uint32_t ctx_tokens = engine_.resolved_max_context_tokens();
    if (!kv_cache_.init(kv_layers, ctx_tokens, hp.n_kv_heads, hp.head_dim, kv_quant)) {
        return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
    }
    if (hp.has_lastkv) {
        const uint32_t pin_cap = std::min<uint32_t>(ctx_tokens, (pol.tier == PRT_MEM_TIER_4GB_STRICT) ? 256u : 512u);
        if (!kv_cache_.init_lastkv_consumers(hp.lastkv_num_consumers, hp.lastkv_chunk_size, hp.lastkv_sink_tokens, pin_cap)) {
            return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
        }
    }
    if (hp.is_qwen4 && hp.indexer_kpool > 1u && hp.indexer_head_size > 0) {
        if (!kv_cache_.init_qsa_indexer(kv_layers, ctx_tokens, hp.indexer_head_size, hp.indexer_kpool)) {
            return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
        }
    }
    if (hp.hybrid_qwen35) {
        const size_t ssm_elems = static_cast<size_t>(hp.ssm_n_v_heads) * hp.ssm_head_v_dim * hp.ssm_head_k_dim;
        if (!kv_cache_.init_recurrent(hp.n_rec_layers, hp.ssm_conv_kernel - 1, hp.ssm_conv_channels(), ssm_elems)) {
            return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
        }
        // Reserve demand-paged anonymous mmap for zero-malloc DeltaNet rollback (0 physical RAM until first spec hit!)
        if (kv_cache_.recurrent_bytes() > 0 && !rec_verify_save_mmap_) {
            const size_t aligned_sz = (kv_cache_.recurrent_bytes() + 16383ULL) & ~16383ULL;
#if defined(__APPLE__) || defined(__linux__) || defined(__ANDROID__)
            void* p = ::mmap(nullptr, aligned_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
            if (p != MAP_FAILED && p) {
                rec_verify_save_mmap_ = static_cast<float*>(p);
                rec_verify_save_bytes_ = aligned_sz;
            }
#endif
        }
    } else if (hp.hybrid_lfm2) {
        if (!kv_cache_.init_recurrent(hp.n_rec_layers, hp.ssm_conv_kernel - 1, hp.hidden_dim, 0)) {
            return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
        }
    }
    if (hp.has_ple) {
        const uint32_t ple_hist = (hp.ple_conv_kernel > 0 ? (hp.ple_conv_kernel - 1u) : 0u) * hp.ple_ngram_size;
        kv_cache_.init_ple(ple_hist, hp.hc_mult * hp.hidden_dim, hp.ple_ngram_size);
        if (kv_cache_.ple_conv_mmap_bytes() > 0 && !ple_verify_save_mmap_) {
            const size_t aligned_sz = kv_cache_.ple_conv_mmap_bytes();
#if defined(__APPLE__) || defined(__linux__) || defined(__ANDROID__)
            void* p = ::mmap(nullptr, aligned_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
            if (p != MAP_FAILED && p) {
                ple_verify_save_mmap_ = static_cast<float*>(p);
                ple_verify_save_bytes_ = aligned_sz;
            }
#endif
        }
    }

    const uint32_t max_chunk = (pol.tier == PRT_MEM_TIER_4GB_STRICT) ? 128u : 256u;
    prefill_chunk_limit_ = std::min<uint32_t>(ctx_tokens, max_chunk);
    const size_t arena_cap = engine_.recommended_session_arena_bytes(prefill_chunk_limit_);
    // Auto-sized context must fit worst-case reservation + arena inside max_dirty_ram_bytes.
    // Explicit long-context requests (up to 128K) with auto memory budget rely on demand-paged
    // anonymous mmap (0 physical RAM until pages are faulted, reclaimed via madvise on reset),
    // while always keeping the working arena strictly within max_dirty_ram_bytes.
    if (arena_cap > pol.max_dirty_ram_bytes) {
        return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
    }
    const bool explicit_ctx_auto_budget = (engine_.config().max_context_tokens > 0 &&
                                           engine_.config().max_dirty_ram_bytes == 0);
    const uint64_t virtual_cap = explicit_ctx_auto_budget
        ? std::max<uint64_t>(pol.max_dirty_ram_bytes,
                             std::min<uint64_t>(8192ULL * 1024ULL * 1024ULL, query_total_physical_ram_bytes() / 2ULL))
        : pol.max_dirty_ram_bytes;
    if (kv_cache_.reserved_bytes() + arena_cap > virtual_cap) {
        return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
    }
    if (!arena_.init(arena_cap)) {
        return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
    }
    cached_tokens_.clear();
    cached_tokens_.reserve(ctx_tokens);
    engine_.record_session_mem_telemetry(kv_cache_.committed_bytes(), arena_.peak_used(), arena_.capacity());
    return PRT_OK;
}

bool SessionImpl::maybe_evict_sliding_window(uint32_t needed_slots) noexcept {
    const uint32_t sink = engine_.config().sliding_window_sink_tokens;
    if (sink == 0 || needed_slots == 0) return false;
    if (kv_cache_.current_len() + needed_slots <= kv_cache_.max_seq_len()) return true;
    const uint32_t keep_prefix = std::max(kv_cache_.pinned_len(), sink);
    if (keep_prefix + needed_slots > kv_cache_.max_seq_len()) return false;
    const uint32_t window = kv_cache_.max_seq_len() - keep_prefix;
    const uint32_t min_drop = (kv_cache_.current_len() + needed_slots) - kv_cache_.max_seq_len();
    const uint32_t batch_drop = std::max<uint32_t>(min_drop, std::max<uint32_t>(1u, window / 4u));
    const uint32_t max_droppable = (kv_cache_.current_len() > keep_prefix)
        ? (kv_cache_.current_len() - keep_prefix) : 0u;
    if (max_droppable < min_drop) return false;
    const uint32_t drop = std::min(batch_drop, max_droppable);
    const bool ok = kv_cache_.evict_middle(keep_prefix, drop);
    if (ok) cached_tokens_.clear();
    return ok;
}

void SessionImpl::reset(bool keep_pinned_prefix) noexcept {
    kv_cache_.clear(keep_pinned_prefix);
    has_pending_unfed_token_ = false;
    mtp_kv_synced_ = false;
    if (keep_pinned_prefix) {
        if (cached_tokens_.size() > kv_cache_.pinned_len()) {
            cached_tokens_.resize(kv_cache_.pinned_len());
        }
        if (kv_cache_.pinned_len() == 0) {
            gpu_only_kv_active_ = false;
            engine_.backend().invalidate_llm_graph(&kv_cache_);
        }
    } else {
        gpu_only_kv_active_ = false;
        cached_tokens_.clear();
        engine_.backend().invalidate_llm_graph(&kv_cache_);
        draft_provider_.reset();
        mtp_pending_h_.clear();
        if (rec_verify_save_mmap_ && rec_verify_save_bytes_ > 0) {
#if defined(__APPLE__) && defined(MADV_FREE_REUSABLE)
            ::madvise(rec_verify_save_mmap_, rec_verify_save_bytes_, MADV_FREE_REUSABLE);
#elif defined(__linux__) || defined(__ANDROID__)
            ::madvise(rec_verify_save_mmap_, rec_verify_save_bytes_, MADV_DONTNEED);
#endif
        }
        if (ple_verify_save_mmap_ && ple_verify_save_bytes_ > 0) {
#if defined(__APPLE__) && defined(MADV_FREE_REUSABLE)
            ::madvise(ple_verify_save_mmap_, ple_verify_save_bytes_, MADV_FREE_REUSABLE);
#elif defined(__linux__) || defined(__ANDROID__)
            ::madvise(ple_verify_save_mmap_, ple_verify_save_bytes_, MADV_DONTNEED);
#endif
        }
    }
    arena_.reset();
    engine_.record_session_mem_telemetry(kv_cache_.committed_bytes(), arena_.peak_used());
}

prt_status_t SessionImpl::pin_system_prefix(const char* system_prompt_utf8) {
    if (!system_prompt_utf8) return PRT_ERR_INVALID_ARGUMENT;
    kv_cache_.clear(false);
    has_pending_unfed_token_ = false;
    arena_.reset();

    auto toks = engine_.tokenizer().encode(system_prompt_utf8, true);
    if (toks.empty()) return PRT_OK;
    if (toks.size() >= kv_cache_.max_seq_len()) return PRT_ERR_MEMORY_BUDGET_EXCEEDED;

    StaticArena::Scope scope(arena_);
    float* embeds = arena_.alloc_array<float>(toks.size() * engine_.hparams().hidden_dim);
    if (!embeds) return PRT_ERR_MEMORY_BUDGET_EXCEEDED;

    engine_.embed_tokens(toks.data(), static_cast<uint32_t>(toks.size()), embeds);
    prt_status_t st = engine_.forward_llm_embeddings(
        embeds, static_cast<uint32_t>(toks.size()), 0, kv_cache_, arena_, nullptr,
        nullptr, nullptr, 0, nullptr, false, nullptr, nullptr, nullptr, toks.data()
    );
    if (st == PRT_OK) {
        engine_.backend().sync_llm_graph_to_host_kv(&kv_cache_);
        kv_cache_.pin_current_as_prefix();
        engine_.backend().notify_host_kv_mutated(&kv_cache_);
        cached_tokens_ = toks;
    }
    return st;
}

void SessionImpl::ensure_compaction_headroom(uint32_t needed_tokens) noexcept {
    const uint32_t max_seq = kv_cache_.max_seq_len();
    const uint32_t cur_len = kv_cache_.current_len();
    const uint32_t eff_need = needed_tokens + (has_pending_unfed_token_ ? 1u : 0u);
    if (max_seq == 0 || cur_len + eff_need <= max_seq) return;
    if (engine_.backend().has_active_llm_graph_session(&kv_cache_) || kv_cache_.qsa_num_layers() > 0) return;
    const uint32_t keep_prefix = std::max(4u, kv_cache_.pinned_len());
    if (cur_len <= keep_prefix + 8u) return;
    const uint32_t excess = (cur_len + eff_need) - max_seq;
    const uint32_t max_drop = cur_len - keep_prefix - 8u;
    const uint32_t drop = std::min(excess, max_drop);
    if (drop > 0 && kv_cache_.evict_middle(keep_prefix, drop)) {
        cached_tokens_.clear();
        has_pending_unfed_token_ = false;
        mtp_kv_synced_ = false;
    }
}

prt_status_t SessionImpl::prefill_context_suffix(const char* text_utf8) {
    if (!text_utf8 || text_utf8[0] == '\0') return PRT_OK;
    has_pending_unfed_token_ = false;
    mtp_kv_synced_ = false;
    if (kv_cache_.current_len() == 0) {
        engine_.backend().invalidate_llm_graph(&kv_cache_);
    }

    const uint32_t base_pos = kv_cache_.current_len();
    const bool add_bos = engine_.tokenizer().should_add_bos() && (base_pos == 0);
    auto toks = engine_.tokenizer().encode(text_utf8, add_bos);
    if (toks.empty()) return PRT_OK;
    if (base_pos + toks.size() >= kv_cache_.max_seq_len()) return PRT_ERR_MEMORY_BUDGET_EXCEEDED;

    constexpr size_t kChunk = 128;
    const uint32_t hdim = engine_.hparams().hidden_dim;
    size_t offset = 0;
    while (offset < toks.size()) {
        const uint32_t chunk_m = static_cast<uint32_t>(std::min(kChunk, toks.size() - offset));
        const uint32_t cur_pos = kv_cache_.current_len();
        StaticArena::Scope scope(arena_);
        float* embeds = arena_.alloc_array<float>(static_cast<size_t>(chunk_m) * hdim);
        if (!embeds) return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
        engine_.embed_tokens(toks.data() + offset, chunk_m, embeds);
        prt_status_t st = engine_.forward_llm_embeddings(
            embeds, chunk_m, cur_pos, kv_cache_, arena_, nullptr,
            nullptr, nullptr, 0, nullptr, false, nullptr, nullptr, nullptr, toks.data() + offset
        );
        if (st != PRT_OK) return st;
        offset += chunk_m;
    }
    if (kv_cache_.total_evicted_tokens() == 0 &&
        kv_cache_.current_rope_pos() == kv_cache_.current_len() &&
        cached_tokens_.size() + toks.size() == kv_cache_.current_len() &&
        cached_tokens_.size() + toks.size() <= cached_tokens_.capacity()) {
        cached_tokens_.insert(cached_tokens_.end(), toks.begin(), toks.end());
    } else {
        cached_tokens_.clear();
    }
    return PRT_OK;
}


prt_status_t SessionImpl::generate(
    const char* prompt_utf8,
    const prt_image_view_t* optional_image,
    const prt_generation_options_t& opts,
    bool is_tool_catalog_schema,
    prt_token_callback_fn callback,
    void* user_data,
    std::string& out_text,
    prt_perf_metrics_t& out_metrics
) {
    std::memset(&out_metrics, 0, sizeof(out_metrics));
    if (is_cancelled()) return PRT_ERR_CANCELLED;
    std::vector<float> vis_embeds;
    VisualCanvasInfo canvas;
    uint32_t n_vis_toks = 0;

    if (optional_image) {
        prt_status_t vst = engine_.encode_image(
            *optional_image,
            arena_,
            vis_embeds,
            n_vis_toks,
            out_metrics.visual_patches_total,
            out_metrics.visual_patches_cached,
            out_metrics.vision_preprocess_ms,
            out_metrics.vision_encode_ms,
            &canvas
        );
        if (vst != PRT_OK) return vst;
        if (is_cancelled()) return PRT_ERR_CANCELLED;
    }

    const prt_status_t st = generate_with_preencoded_vision(
        prompt_utf8,
        n_vis_toks > 0 ? vis_embeds.data() : nullptr,
        n_vis_toks,
        opts,
        is_tool_catalog_schema,
        callback,
        user_data,
        out_text,
        out_metrics,
        (canvas.projector != VisionProjectorType::None || canvas.is_minicpmv47_canvas) ? &canvas : nullptr
    );
    engine_.record_session_mem_telemetry(kv_cache_.committed_bytes(), arena_.peak_used(), arena_.capacity());
    return st;
}

prt_status_t SessionImpl::generate_images(
    const char* prompt_utf8,
    const prt_image_view_t* images,
    size_t num_images,
    const prt_generation_options_t& opts,
    bool is_tool_catalog_schema,
    prt_token_callback_fn callback,
    void* user_data,
    std::string& out_text,
    prt_perf_metrics_t& out_metrics
) {
    if (num_images > 0 && !images) return PRT_ERR_INVALID_ARGUMENT;
    if (num_images <= 1) {
        return generate(
            prompt_utf8,
            num_images == 1 ? &images[0] : nullptr,
            opts,
            is_tool_catalog_schema,
            callback,
            user_data,
            out_text,
            out_metrics
        );
    }

    std::memset(&out_metrics, 0, sizeof(out_metrics));
    if (is_cancelled()) return PRT_ERR_CANCELLED;
    const auto& hp = engine_.hparams();
    if (!hp.has_vision) return PRT_ERR_INVALID_ARGUMENT;

    struct EncodedImg {
        std::vector<float> embeds;
        VisualCanvasInfo canvas;
        uint32_t n_toks = 0;
    };
    std::vector<EncodedImg> enc(num_images);
    for (size_t i = 0; i < num_images; ++i) {
        uint32_t pt = 0, pc = 0;
        double pp_ms = 0.0, enc_ms = 0.0;
        prt_status_t vst = engine_.encode_image(
            images[i], arena_, enc[i].embeds, enc[i].n_toks, pt, pc, pp_ms, enc_ms, &enc[i].canvas
        );
        if (vst != PRT_OK) return vst;
        if (is_cancelled()) return PRT_ERR_CANCELLED;
        out_metrics.visual_patches_total += pt;
        out_metrics.visual_patches_cached += pc;
        out_metrics.vision_preprocess_ms += pp_ms;
        out_metrics.vision_encode_ms += enc_ms;
    }

    if (!opts.continue_conversation) {
        reset(true);
    }

    // Split prompt along `<|image_pad|>`, `<__media__>`, or `<image>` markers; if fewer markers exist
    // than `num_images`, synthesize sequential `<image>` slots at the user turn start.
    std::string raw_prompt = prompt_utf8 ? prompt_utf8 : "";
    std::vector<std::string> segs;
    {
        size_t pos = 0;
        while (segs.size() < num_images) {
            size_t best_p = std::string::npos;
            size_t best_l = 0;
            for (const char* marker : {"<|image_pad|>", "<__media__>", "<image>"}) {
                const size_t mp = raw_prompt.find(marker, pos);
                if (mp != std::string::npos && (best_p == std::string::npos || mp < best_p)) {
                    best_p = mp;
                    best_l = std::strlen(marker);
                }
            }
            if (best_p == std::string::npos) break;
            segs.push_back(raw_prompt.substr(pos, best_p - pos));
            pos = best_p + best_l;
        }
        segs.push_back(raw_prompt.substr(pos));
    }
    if (segs.size() < num_images + 1) {
        // Insert missing image slots right after user header (or at start of prompt)
        const std::string tail = segs.back();
        segs.pop_back();
        if (segs.empty()) {
            const std::string uhdr = "<|im_start|>user\n";
            const size_t up = tail.find(uhdr);
            if (up != std::string::npos) {
                segs.push_back(tail.substr(0, up + uhdr.size()));
                while (segs.size() < num_images) segs.emplace_back("\n");
                segs.push_back("\n" + tail.substr(up + uhdr.size()));
            } else {
                segs.emplace_back("");
                while (segs.size() < num_images) segs.emplace_back("\n");
                segs.push_back(tail);
            }
        } else {
            while (segs.size() < num_images) segs.emplace_back("\n");
            segs.push_back(tail);
        }
    }

    const auto& tok = engine_.tokenizer();
    const VisionProjectorType vproj = enc[0].canvas.projector;
    const bool is_mcpm47  = (vproj == VisionProjectorType::MiniCPMV47) || enc[0].canvas.is_minicpmv47_canvas;
    const bool is_qwen3vl = (vproj == VisionProjectorType::Qwen3VL);
    const bool is_lfm2    = (vproj == VisionProjectorType::LFM2);
    const bool is_idefics = (vproj == VisionProjectorType::Idefics3);

    uint32_t acc_prompt_toks = 0;
    uint32_t acc_vis_toks = 0;
    double acc_prefill_ms = 0.0;

    // Prefill images 0 .. num_images - 2 sequentially into KV cache with exact model-native tags & IMRoPE
    for (size_t i = 0; i + 1 < num_images; ++i) {
        auto t0 = Clock::now();
        const bool first_seg = (i == 0) && (kv_cache_.current_len() == 0);
        std::string pre = segs[i];
        std::string post;
        if (is_mcpm47) {
            pre += "<image_id>" + std::to_string(i) + "</image_id><image>";
        } else if (is_qwen3vl) {
            if (pre.find("<|vision_start|>") == std::string::npos) pre += "<|vision_start|>";
            post = "<|vision_end|>";
        } else if (is_lfm2) {
            if (pre.find("<|image_start|>") == std::string::npos) pre += "<|image_start|>";
            post = "<|image_end|>";
        } else if (is_idefics) {
            if (i == 0 && raw_prompt.find("User:") == std::string::npos && pre.find("User:") == std::string::npos) {
                pre = "User:" + pre;
            }
            pre += "<fake_token_around_image><global-img>";
            post = "<fake_token_around_image>";
        }

        const bool add_bos = tok.should_add_bos() && first_seg &&
                             !(is_idefics && pre.compare(0, 12, "<|im_start|>") == 0);
        std::vector<uint32_t> pre_toks = pre.empty() && !add_bos ? std::vector<uint32_t>{} : tok.encode(pre, add_bos);
        std::vector<uint32_t> post_toks = post.empty() ? std::vector<uint32_t>{} : tok.encode(post, false);

        const uint32_t n_vis = enc[i].n_toks;
        const uint32_t span_len = static_cast<uint32_t>(pre_toks.size()) + n_vis + static_cast<uint32_t>(post_toks.size());
        if (kv_cache_.current_len() + span_len >= kv_cache_.max_seq_len() &&
            engine_.config().sliding_window_sink_tokens == 0) {
            return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
        }

        std::vector<float> span_embeds(static_cast<size_t>(span_len) * hp.hidden_dim);
        std::vector<int32_t> span_pos_4d;
        uint32_t rope_pos = kv_cache_.current_rope_pos();
        const uint32_t vis_off_in_span = static_cast<uint32_t>(pre_toks.size());

        size_t cur = 0;
        if (!pre_toks.empty()) {
            engine_.embed_tokens(pre_toks.data(), static_cast<uint32_t>(pre_toks.size()), span_embeds.data());
            cur += pre_toks.size();
        }
        if (n_vis > 0) {
            std::memcpy(span_embeds.data() + cur * hp.hidden_dim, enc[i].embeds.data(),
                        static_cast<size_t>(n_vis) * hp.hidden_dim * sizeof(float));
            cur += n_vis;
        }
        if (!post_toks.empty()) {
            engine_.embed_tokens(post_toks.data(), static_cast<uint32_t>(post_toks.size()),
                                 span_embeds.data() + cur * hp.hidden_dim);
            cur += post_toks.size();
        }

        if (is_mcpm47 || is_qwen3vl) {
            span_pos_4d.reserve(static_cast<size_t>(span_len) * 4);
            for (size_t t = 0; t < pre_toks.size(); ++t) {
                const int32_t p = static_cast<int32_t>(rope_pos++);
                span_pos_4d.insert(span_pos_4d.end(), {p, p, p, 0});
            }
            if (is_mcpm47) {
                rope_pos += build_minicpmv47_canvas_positions(
                    enc[i].canvas, rope_pos, hp.rope_section_order_zyxt, span_pos_4d
                );
            } else {
                const uint32_t tw = enc[i].canvas.ref_nx, th = enc[i].canvas.ref_ny;
                const int32_t p0 = static_cast<int32_t>(rope_pos);
                for (uint32_t r = 0; r < th; ++r) {
                    for (uint32_t c = 0; c < tw; ++c) {
                        span_pos_4d.insert(span_pos_4d.end(), {p0, p0 + static_cast<int32_t>(r), p0 + static_cast<int32_t>(c), 0});
                    }
                }
                rope_pos += std::max(tw, th);
            }
            for (size_t t = 0; t < post_toks.size(); ++t) {
                const int32_t p = static_cast<int32_t>(rope_pos++);
                span_pos_4d.insert(span_pos_4d.end(), {p, p, p, 0});
            }
        } else {
            rope_pos += span_len;
        }

        const bool has_ds = (is_qwen3vl && enc[i].canvas.n_deepstack_layers > 0 && !enc[i].canvas.deepstack_embeds.empty());
        const uint32_t chunk_lim = std::max(1u, prefill_chunk_limit_);
        for (uint32_t off = 0; off < span_len; off += chunk_lim) {
            if (is_cancelled()) return PRT_ERR_CANCELLED;
            const uint32_t cnt = std::min(chunk_lim, span_len - off);
            if (kv_cache_.current_len() + cnt > kv_cache_.max_seq_len() && !maybe_evict_sliding_window(cnt)) {
                return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
            }
            const int32_t* pos_ptr = span_pos_4d.empty() ? nullptr : (span_pos_4d.data() + static_cast<size_t>(off) * 4);
            DeepStackBatchView ds_view {};
            const DeepStackBatchView* ds_ptr = nullptr;
            if (has_ds) {
                const uint32_t ov_lo = std::max(off, vis_off_in_span);
                const uint32_t ov_hi = std::min(off + cnt, vis_off_in_span + n_vis);
                if (ov_lo < ov_hi) {
                    const uint32_t vidx = ov_lo - vis_off_in_span;
                    ds_view.data = enc[i].canvas.deepstack_embeds.data() +
                                   static_cast<size_t>(vidx) * enc[i].canvas.n_deepstack_layers * hp.hidden_dim;
                    ds_view.batch_offset = ov_lo - off;
                    ds_view.count = ov_hi - ov_lo;
                    ds_view.n_layers = enc[i].canvas.n_deepstack_layers;
                    ds_ptr = &ds_view;
                }
            }
            prt_status_t fst = engine_.forward_llm_embeddings(
                span_embeds.data() + static_cast<size_t>(off) * hp.hidden_dim,
                cnt, kv_cache_.current_len(), kv_cache_, arena_, /*out_last_logits=*/nullptr,
                pos_ptr, nullptr, 0u, ds_ptr
            );
            if (fst != PRT_OK) return fst;
        }
        kv_cache_.set_rope_pos(rope_pos);
        cached_tokens_.clear();
        acc_prompt_toks += static_cast<uint32_t>(pre_toks.size() + post_toks.size());
        acc_vis_toks += n_vis;
        acc_prefill_ms += elapsed_ms(t0, Clock::now());
    }

    // Hand the final image (N - 1) and remaining prompt tail into generate_with_preencoded_vision
    const size_t last_idx = num_images - 1;
    std::string final_seg = segs[last_idx];
    if (is_mcpm47) {
        final_seg += "<image_id>" + std::to_string(last_idx) + "</image_id><image>" + segs[num_images];
    } else {
        final_seg += "<image>" + segs[num_images];
    }
    if (is_idefics && segs[num_images].find("Assistant:") == std::string::npos &&
        raw_prompt.find("Assistant:") == std::string::npos) {
        final_seg += "<end_of_utterance>\nAssistant:";
    }

    prt_generation_options_t cont_opts = opts;
    cont_opts.continue_conversation = true;
    const prt_status_t st = generate_with_preencoded_vision(
        final_seg.c_str(),
        enc[last_idx].n_toks > 0 ? enc[last_idx].embeds.data() : nullptr,
        enc[last_idx].n_toks,
        cont_opts,
        is_tool_catalog_schema,
        callback,
        user_data,
        out_text,
        out_metrics,
        (enc[last_idx].canvas.projector != VisionProjectorType::None || enc[last_idx].canvas.is_minicpmv47_canvas)
            ? &enc[last_idx].canvas
            : nullptr
    );
    out_metrics.prompt_tokens += acc_prompt_toks;
    out_metrics.visual_tokens += acc_vis_toks;
    out_metrics.prefill_ms += acc_prefill_ms;
    engine_.record_session_mem_telemetry(kv_cache_.committed_bytes(), arena_.peak_used(), arena_.capacity());
    return st;
}

prt_status_t SessionImpl::embed_text(
    const char* text_utf8,
    prt_pooling_type_t pooling,
    bool l2_normalize,
    float* out_embedding,
    size_t out_embedding_cap,
    uint32_t* out_prompt_tokens
) {
    if (out_prompt_tokens) *out_prompt_tokens = 0;
    const auto& hp = engine_.hparams();
    const uint32_t h = hp.hidden_dim;
    if (!text_utf8 || !out_embedding || h == 0 || out_embedding_cap < h) {
        return PRT_ERR_INVALID_ARGUMENT;
    }
    if (is_cancelled()) return PRT_ERR_CANCELLED;

    prt_pooling_type_t eff_pool = pooling;
    if (eff_pool == PRT_POOLING_AUTO) {
        if (hp.default_pooling_type == 2u) eff_pool = PRT_POOLING_CLS;
        else if (hp.default_pooling_type == 3u) eff_pool = PRT_POOLING_LAST;
        else eff_pool = PRT_POOLING_MEAN;
    }
    if (eff_pool < PRT_POOLING_MEAN || eff_pool > PRT_POOLING_LAST) {
        return PRT_ERR_INVALID_ARGUMENT;
    }

    const auto& tok = engine_.tokenizer();
    std::vector<uint32_t> toks = tok.encode(std::string(text_utf8), tok.should_add_bos());
    if (toks.empty()) {
        toks.push_back(tok.bos_id() < tok.vocab_size() ? tok.bos_id() : 0u);
    }
    if (toks.size() > kv_cache_.max_seq_len()) {
        toks.resize(kv_cache_.max_seq_len());
    }
    const uint32_t n_toks = static_cast<uint32_t>(toks.size());
    if (out_prompt_tokens) *out_prompt_tokens = n_toks;

    // Isolate embedding forward pass from multi-turn chat state so embeddings are strictly context-independent.
    reset(false);
    std::memset(out_embedding, 0, static_cast<size_t>(h) * sizeof(float));

    const uint32_t chunk_lim = std::max(1u, prefill_chunk_limit_);
    const float inv_n = 1.0f / static_cast<float>(n_toks);

    for (uint32_t off = 0; off < n_toks; off += chunk_lim) {
        if (is_cancelled()) {
            reset(false);
            return PRT_ERR_CANCELLED;
        }
        const uint32_t cnt = std::min(chunk_lim, n_toks - off);
        StaticArena::Scope chunk_scope(arena_);
        DecodeNoMallocGuard nomalloc;
        float* chunk_embeds = arena_.alloc_array<float>(static_cast<size_t>(cnt) * h);
        float* chunk_normed = arena_.alloc_array<float>(static_cast<size_t>(cnt) * h);
        if (!chunk_embeds || !chunk_normed) {
            reset(false);
            return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
        }
        engine_.embed_tokens(toks.data() + off, cnt, chunk_embeds);
        prt_status_t st = engine_.forward_llm_embeddings(
            chunk_embeds, cnt, off, kv_cache_, arena_, /*out_last_logits=*/nullptr,
            nullptr, nullptr, 0u, nullptr, false, nullptr, nullptr, nullptr,
            toks.data() + off, nullptr, false, nullptr, nullptr,
            /*out_normed_hidden=*/chunk_normed
        );
        if (st != PRT_OK) {
            reset(false);
            return st;
        }

        if (eff_pool == PRT_POOLING_CLS) {
            if (off == 0) {
                std::memcpy(out_embedding, chunk_normed, static_cast<size_t>(h) * sizeof(float));
                break; // Causal token-0 hidden state does not depend on future tokens!
            }
        } else if (eff_pool == PRT_POOLING_LAST) {
            if (off + cnt == n_toks) {
                std::memcpy(out_embedding, chunk_normed + static_cast<size_t>(cnt - 1u) * h,
                            static_cast<size_t>(h) * sizeof(float));
            }
        } else {
            for (uint32_t t = 0; t < cnt; ++t) {
                vec_add_scaled_inplace(out_embedding, chunk_normed + static_cast<size_t>(t) * h, inv_n, h);
            }
        }
    }

    engine_.record_session_mem_telemetry(kv_cache_.committed_bytes(), arena_.peak_used(), arena_.capacity());
    reset(false);

    if (l2_normalize) {
        double ss = 0.0;
        for (uint32_t d = 0; d < h; ++d) {
            ss += static_cast<double>(out_embedding[d]) * out_embedding[d];
        }
        if (ss > 0.0) {
            const float inv_norm = static_cast<float>(1.0 / std::sqrt(ss));
            for (uint32_t d = 0; d < h; ++d) out_embedding[d] *= inv_norm;
        }
    }
    return PRT_OK;
}

} // namespace pocketrt
