#include "runtime_helpers.hpp"
#include "../../backends/kleidiai_cpu/kleidiai_cpu_dotprod.hpp"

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

// ── Shared Multi-VLM Vision & Hybrid-LLM Helpers (Idefics3 / LFM2 / Qwen3-VL) ──


// Interleaved 3D/4D M-RoPE (shared by Qwen3.5 / MiniCPM-V 4.7 and Qwen3-VL)
void apply_interleaved_mrope(
    float* buf,
    uint32_t M,
    uint32_t n_heads,
    uint32_t head_dim,
    uint32_t rope_dims,
    float rope_theta,
    const int32_t mrope_sections[4],
    const int32_t* pos_4d,
    uint32_t rope_base,
    uint32_t rope_scaling_type = 0,
    float rope_scaling_factor = 1.0f,
    uint32_t rope_orig_ctx = 0
) noexcept {
    const uint32_t rdims = rope_dims ? rope_dims : head_dim;
    const uint32_t half_rot = rdims / 2;
    float inv_freq[128];
    for (uint32_t i = 0; i < half_rot; ++i) {
        inv_freq[i] = rope_inv_freq(i, rdims, rope_theta, rope_scaling_type, rope_scaling_factor, rope_orig_ctx);
    }
    const int32_t sec0 = mrope_sections[0];
    const int32_t sec1 = mrope_sections[1];
    const int32_t sec2 = mrope_sections[2];
    const int32_t sect_dims = std::max<int32_t>(1, sec0 + sec1 + sec2 + mrope_sections[3]);

    for (uint32_t t = 0; t < M; ++t) {
        const float p0 = pos_4d ? static_cast<float>(pos_4d[static_cast<size_t>(t) * 4 + 0]) : static_cast<float>(rope_base + t);
        const float p1 = pos_4d ? static_cast<float>(pos_4d[static_cast<size_t>(t) * 4 + 1]) : static_cast<float>(rope_base + t);
        const float p2 = pos_4d ? static_cast<float>(pos_4d[static_cast<size_t>(t) * 4 + 2]) : static_cast<float>(rope_base + t);
        const float p3 = pos_4d ? static_cast<float>(pos_4d[static_cast<size_t>(t) * 4 + 3]) : 0.0f;
        for (uint32_t hh = 0; hh < n_heads; ++hh) {
            float* v = buf + (static_cast<size_t>(t) * n_heads + hh) * head_dim;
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
}

// LiquidAI LFM2 causal depthwise ShortConv step (exact mirror of llama.cpp build_lfm_shortconv, 0 mallocs):
// bcx = [B(H) | C(H) | x(H)], cw = [H][Kc] (ggml layout [Kc, H]), cs = [Kc-1][H] (oldest first).
void lfm2_shortconv_step(
    const float* __restrict bcx,
    const float* __restrict cw,
    float* __restrict cs,
    float* __restrict y_out,
    uint32_t H,
    uint32_t Kc
) noexcept {
    const float* B = bcx;
    const float* C = bcx + H;
    const float* X = bcx + static_cast<size_t>(2) * H;
    const uint32_t d_conv = Kc - 1;
    for (uint32_t c = 0; c < H; ++c) {
        const float bx = B[c] * X[c];
        const float* w = cw + static_cast<size_t>(c) * Kc;
        float acc = w[d_conv] * bx;
        for (uint32_t k = 0; k < d_conv; ++k) {
            acc += w[k] * cs[static_cast<size_t>(k) * H + c];
        }
        for (uint32_t k = 0; k + 1 < d_conv; ++k) {
            cs[static_cast<size_t>(k) * H + c] = cs[static_cast<size_t>(k + 1) * H + c];
        }
        if (d_conv > 0) cs[static_cast<size_t>(d_conv - 1) * H + c] = bx;
        y_out[c] = C[c] * acc;
    }
}

} // namespace

prt_status_t EngineImpl::init(const char* gguf_path, const prt_engine_config_t& cfg) {
    config_ = cfg;
    mem_policy_ = resolve_memory_policy(
        cfg.memory_tier,
        cfg.max_dirty_ram_bytes,
        cfg.max_context_tokens,
        cfg.max_image_slices
    );

    prt_status_t st = gguf_.open_mmap(gguf_path);
    if (st != PRT_OK) return st;

    tokenizer_.load_from_gguf(gguf_);
    gguf_.release_tokenizer_metadata(); // Reclaim ~30-40 MB duplicate string arrays on 4GB phones!

    st = parse_hyperparams_and_bind_weights();
    if (st != PRT_OK) return st;

    // Enable Flash-Streaming MoE (madvise WILLNEED expert prefetch) when MoE mmap exceeds 65% of RAM
    flash_streaming_moe_ = hp_.is_moe &&
        (gguf_.mmap_size() > (query_total_physical_ram_bytes() * 65ULL) / 100ULL);

    // Optional external vision mmproj GGUF (e.g. openbmb/MiniCPM-V-4.7-1B mmproj-model-f16.gguf)
    if (cfg.mmproj_gguf_path && cfg.mmproj_gguf_path[0] != '\0') {
        st = mmproj_gguf_.open_mmap(cfg.mmproj_gguf_path);
        if (st != PRT_OK) return st;
        st = bind_external_mmproj();
        if (st != PRT_OK) return st;
    }

    // Always instantiate KleidiAI-pattern Arm64/SIMD CPU fallback first
    cpu_fallback_ = create_kleidiai_cpu_backend(cfg.num_threads);

    switch (cfg.backend) {
        case PRT_BACKEND_CPU_REF:
            backend_ = create_cpu_ref_backend();
            break;
        case PRT_BACKEND_KLEIDIAI_CPU:
            backend_ = create_kleidiai_cpu_backend(cfg.num_threads);
            break;
        case PRT_BACKEND_METAL:
#if defined(__APPLE__)
            backend_ = create_metal_backend(cpu_fallback_.get());
#endif
            if (!backend_) return PRT_ERR_BACKEND_UNAVAILABLE;
            break;
        case PRT_BACKEND_VULKAN:
            backend_ = create_vulkan_backend(cpu_fallback_.get());
            if (!backend_) return PRT_ERR_BACKEND_UNAVAILABLE;
            break;
        case PRT_BACKEND_AUTO:
        default:
#if defined(__APPLE__)
            backend_ = create_metal_backend(cpu_fallback_.get());
#elif defined(__ANDROID__) || defined(__linux__)
            backend_ = create_vulkan_backend(cpu_fallback_.get());
#endif
            if (!backend_) {
                backend_ = create_kleidiai_cpu_backend(cfg.num_threads);
            }
            break;
    }

    backend_->register_mmap_weights(gguf_.mmap_base(), gguf_.mmap_size());
    if (mmproj_gguf_.mmap_base() && mmproj_gguf_.mmap_size() > 0) {
        backend_->register_mmap_weights(mmproj_gguf_.mmap_base(), mmproj_gguf_.mmap_size());
    }

    // Resolve KV cache quantization + model-aware adaptive context window (up to 128K / 131,072 tokens).
    // Because QuantizedKVCache uses demand-paged anonymous mmap with 16KB per-layer alignment,
    // hybrid models with few attention layers safely reserve up to 128K context while faulting only
    // the physical pages actually touched, and reclaiming unused tail pages via madvise().
    {
        const uint32_t kv_layers = (hp_.hybrid_qwen35 || hp_.hybrid_lfm2)
            ? std::max(1u, hp_.n_attn_layers) : hp_.n_layers;
        const size_t q8_bytes_per_tok = static_cast<size_t>(kv_layers) * hp_.n_kv_heads *
            (hp_.head_dim / QK8_0) * sizeof(BlockQ8_0) * 2ULL;
        const size_t q4_bytes_per_tok = static_cast<size_t>(kv_layers) * hp_.n_kv_heads *
            (hp_.head_dim / QK8_0) * sizeof(BlockQ4_0) * 2ULL;
        const size_t t3_bytes_per_tok = static_cast<size_t>(kv_layers) * hp_.n_kv_heads *
            (hp_.head_dim / QK_TURBO3) * sizeof(BlockTurbo3) * 2ULL;
        const size_t k8v3_bytes_per_tok = static_cast<size_t>(kv_layers) * hp_.n_kv_heads *
            (hp_.head_dim / QK8_0) * (sizeof(BlockQ8_0) + sizeof(BlockTurbo3));
        const bool is_hybrid_arch = (hp_.hybrid_qwen35 || hp_.hybrid_lfm2);

        const uint64_t phys_ram = query_total_physical_ram_bytes();
        size_t kv_budget = 136ULL * 1024ULL * 1024ULL;
        if (mem_policy_.tier == PRT_MEM_TIER_6GB_BALANCED) {
            kv_budget = 256ULL * 1024ULL * 1024ULL;
        } else if (mem_policy_.tier == PRT_MEM_TIER_8GB_PRO) {
            kv_budget = std::max<size_t>(
                512ULL * 1024ULL * 1024ULL,
                static_cast<size_t>(std::min<uint64_t>(2048ULL * 1024ULL * 1024ULL, phys_ram / 4ULL))
            );
        }
        if (mem_policy_.max_dirty_ram_bytes > 0) {
            kv_budget = std::min<size_t>(kv_budget, static_cast<size_t>(mem_policy_.max_dirty_ram_bytes / 2ULL));
        }

        if (cfg.kv_quant == PRT_KV_QUANT_K8V3) {
            resolved_kv_quant_ = PRT_KV_QUANT_K8V3;
        } else if (cfg.kv_quant == PRT_KV_QUANT_TURBO3) {
            resolved_kv_quant_ = PRT_KV_QUANT_TURBO3;
        } else if (cfg.kv_quant == PRT_KV_QUANT_Q4_0) {
            resolved_kv_quant_ = PRT_KV_QUANT_Q4_0;
        } else if (cfg.kv_quant == PRT_KV_QUANT_Q8_0) {
            resolved_kv_quant_ = PRT_KV_QUANT_Q8_0;
        } else if (cfg.max_context_tokens >= 65536u ||
                   (cfg.max_context_tokens > 0u && q8_bytes_per_tok * cfg.max_context_tokens > kv_budget)) {
            // Architecture-aware Auto-KV compression:
            // - Hybrid models (6-10 attn layers: MiniCPM-V-4.7, LFM2.5, Qwen4-35B) tolerate symmetric Turbo3 (3.5 bpe, -59% RAM) up to 128K.
            // - Dense 24-28L models (Qwen3/Qwen2.5/Qwen3-VL) have large Key channel outliers (|K| up to 518) that amplify in softmax;
            //   asymmetric K8V3 (K=Q8_0 + V=Turbo3, 6.0 bpe, -29% vs Q8_0, -63% vs FP16) preserves exact softmax fidelity!
            resolved_kv_quant_ = is_hybrid_arch ? PRT_KV_QUANT_TURBO3 : PRT_KV_QUANT_K8V3;
        } else if (mem_policy_.tier == PRT_MEM_TIER_4GB_STRICT &&
                   q8_bytes_per_tok * 4096ULL > kv_budget) {
            resolved_kv_quant_ = is_hybrid_arch ? PRT_KV_QUANT_Q4_0 : PRT_KV_QUANT_K8V3;
        } else {
            resolved_kv_quant_ = PRT_KV_QUANT_Q8_0;
        }

        const size_t bytes_per_tok = std::max<size_t>(1ULL,
            (resolved_kv_quant_ == PRT_KV_QUANT_K8V3)   ? k8v3_bytes_per_tok :
            (resolved_kv_quant_ == PRT_KV_QUANT_TURBO3) ? t3_bytes_per_tok :
            (resolved_kv_quant_ == PRT_KV_QUANT_Q4_0)   ? q4_bytes_per_tok : q8_bytes_per_tok);

        if (cfg.max_context_tokens > 0) {
            resolved_max_context_tokens_ = cfg.max_context_tokens;
        } else if (hp_.n_ctx_train == 0) {
            // Synthetic test fixture without GGUF context_length: keep compact tier default.
            uint32_t ctx = mem_policy_.default_context_tokens;
            if (bytes_per_tok * ctx > kv_budget && ctx > 1024u) {
                ctx = std::max<uint32_t>(1024u, static_cast<uint32_t>(kv_budget / bytes_per_tok));
            }
            resolved_max_context_tokens_ = ctx;
        } else {
            uint32_t tier_cap = 32768u;
            if (mem_policy_.tier == PRT_MEM_TIER_4GB_STRICT) {
                tier_cap = (resolved_kv_quant_ == PRT_KV_QUANT_TURBO3) ? 131072u
                         : (resolved_kv_quant_ == PRT_KV_QUANT_Q4_0)   ? 65536u : 32768u;
            } else if (mem_policy_.tier == PRT_MEM_TIER_6GB_BALANCED) {
                tier_cap = (resolved_kv_quant_ == PRT_KV_QUANT_Q8_0) ? 65536u : 131072u;
            } else {
                tier_cap = 131072u;
            }
            const uint32_t hard_cap = std::min<uint32_t>(tier_cap, hp_.n_ctx_train);
            const uint32_t max_fit = static_cast<uint32_t>(std::min<size_t>(hard_cap, kv_budget / bytes_per_tok));
            // Round down to clean power-of-two (1K .. 128K) for predictable paging.
            uint32_t pow2 = 1024u;
            while (pow2 * 2u <= max_fit) pow2 *= 2u;
            resolved_max_context_tokens_ = (hard_cap < 1024u) ? hard_cap : std::min(pow2, hard_cap);
            // Qwen4 supports full QSA up to 128K sparse attention (dense <= 2048, sparse top-512 pools above 2048).
            if (hp_.is_qwen4 && resolved_max_context_tokens_ > 131072u) {
                resolved_max_context_tokens_ = 131072u;
            }
        }

        // Auto-engage YaRN NTK-by-parts context extension when resolved context exceeds native training length
        // and the GGUF did not already specify explicit RoPE scaling.
        if (hp_.rope_scaling_type == 0u && hp_.n_ctx_train > 0u &&
            resolved_max_context_tokens_ > hp_.n_ctx_train) {
            hp_.rope_scaling_type     = 2u;
            hp_.rope_scaling_factor   = static_cast<float>(resolved_max_context_tokens_) /
                                        static_cast<float>(hp_.n_ctx_train);
            hp_.rope_orig_ctx         = hp_.n_ctx_train;
            hp_.rope_yarn_attn_factor = rope_yarn_mscale(2u, hp_.rope_scaling_factor);
        }
    }

    // Whole-model single-command-buffer fused GPU execution:
    // - Apple Metal: ALL 4 architectures (Dense, Qwen3-VL IMRoPE+DeepStack, LFM2 ShortConv, Qwen3.5 DeltaNet)
    // - Android Vulkan: Dense, Qwen3-VL (Q4_K/Q6_K + Q4_0 KV + 3D IMRoPE + DeepStack), & LFM2 ShortConv Hybrid!
    //   In PRT_BACKEND_AUTO on modern Android SoCs with Arm64 DotProd/BFMMLA and no VK_EXT_external_memory_host,
    //   keep Vulkan for fused 1.24ms GPU image preprocessing while executing LLM/VLM on zero-copy mmap KleidiAI-NEON
    //   (2-3x faster decode/prefill & 4-11x lower Dirty RAM!). Explicit PRT_BACKEND_VULKAN always enables GPU Graph.
    prt_capabilities_t hw_caps {};
    prt_probe_capabilities(&hw_caps);
    const bool has_out_norm = hp_.is_qwen4
        ? (hc_head_norm_ && hc_head_down_ && hc_head_up_)
        : (output_norm_ != nullptr);
    const bool enable_metal_graph = (backend_->type() == PRT_BACKEND_METAL &&
                                     has_out_norm && output_weight_ && !llm_layers_.empty());
    const bool prefer_vk_graph = (cfg.backend == PRT_BACKEND_VULKAN) ||
                                 backend_->supports_zero_copy_weights() ||
                                 !hw_caps.has_arm_dotprod;
    const bool enable_vulkan_graph = (!hp_.hybrid_qwen35 && !hp_.is_moe && !hp_.is_qwen4 &&
                                      resolved_kv_quant_ != PRT_KV_QUANT_TURBO3 &&
                                      resolved_kv_quant_ != PRT_KV_QUANT_K8V3 &&
                                      hp_.rope_scaling_type == 0u &&
                                      cfg.sliding_window_sink_tokens == 0 &&
                                      backend_->type() == PRT_BACKEND_VULKAN &&
                                      prefer_vk_graph &&
                                      output_norm_ && output_weight_ && !llm_layers_.empty());
    if (enable_metal_graph || enable_vulkan_graph) {
        std::vector<LlmLayerGraphDesc> gl(hp_.n_layers);
        for (uint32_t l = 0; l < hp_.n_layers; ++l) {
            const auto& lw = llm_layers_[l];
            auto ref = [](const TensorView* tv) -> GraphTensorRef {
                return tv ? GraphTensorRef{tv->type, tv->data} : GraphTensorRef{};
            };
            gl[l].is_recurrent   = (l < hp_.is_recurrent.size()) ? hp_.is_recurrent[l] : 0;
            gl[l].slot           = (l < hp_.layer_slot.size()) ? hp_.layer_slot[l] : l;
            gl[l].attn_norm      = ref(lw.attn_norm);
            gl[l].wq             = ref(lw.wq);
            gl[l].wk             = ref(lw.wk);
            gl[l].wv             = ref(lw.wv);
            gl[l].bq             = ref(lw.bq);
            gl[l].bk             = ref(lw.bk);
            gl[l].bv             = ref(lw.bv);
            gl[l].q_norm         = ref(lw.q_norm);
            gl[l].k_norm         = ref(lw.k_norm);
            gl[l].wo             = ref(lw.wo);
            gl[l].ffn_norm       = ref(lw.ffn_norm);
            gl[l].w_gate         = ref(lw.w_gate);
            gl[l].w_up           = ref(lw.w_up);
            gl[l].w_down         = ref(lw.w_down);
            gl[l].post_attn_norm = ref(lw.post_attn_norm);
            gl[l].ssm_qkv        = ref(lw.ssm_qkv);
            gl[l].ssm_z          = ref(lw.ssm_z);
            gl[l].ssm_qkv_gate   = ref(lw.ssm_qkv_gate);
            gl[l].ssm_alpha      = ref(lw.ssm_alpha);
            gl[l].ssm_beta       = ref(lw.ssm_beta);
            gl[l].ssm_beta_alpha = ref(lw.ssm_beta_alpha);
            gl[l].ssm_a          = ref(lw.ssm_a);
            gl[l].ssm_dt_bias    = ref(lw.ssm_dt_bias);
            gl[l].ssm_conv1d     = ref(lw.ssm_conv1d);
            gl[l].ssm_norm       = ref(lw.ssm_norm);
            gl[l].ssm_out        = ref(lw.ssm_out);
            gl[l].ffn_gate_inp       = ref(lw.ffn_gate_inp);
            gl[l].ffn_gate_exps      = ref(lw.ffn_gate_exps);
            gl[l].ffn_up_exps        = ref(lw.ffn_up_exps);
            gl[l].ffn_gate_up_exps   = ref(lw.ffn_gate_up_exps);
            gl[l].ffn_down_exps      = ref(lw.ffn_down_exps);
            gl[l].ffn_gate_inp_shexp = ref(lw.ffn_gate_inp_shexp);
            gl[l].ffn_gate_shexp     = ref(lw.ffn_gate_shexp);
            gl[l].ffn_up_shexp       = ref(lw.ffn_up_shexp);
            gl[l].ffn_down_shexp     = ref(lw.ffn_down_shexp);
            gl[l].hc_attn_norm        = ref(lw.hc_attn_norm);
            gl[l].hc_attn_down        = ref(lw.hc_attn_down);
            gl[l].hc_attn_up          = ref(lw.hc_attn_up);
            gl[l].hc_attn_inject      = ref(lw.hc_attn_inject);
            gl[l].hc_attn_down_inject = ref(lw.hc_attn_down_inject);
            gl[l].hc_ffn_norm         = ref(lw.hc_ffn_norm);
            gl[l].hc_ffn_down         = ref(lw.hc_ffn_down);
            gl[l].hc_ffn_up           = ref(lw.hc_ffn_up);
            gl[l].hc_ffn_inject       = ref(lw.hc_ffn_inject);
            gl[l].hc_ffn_down_inject  = ref(lw.hc_ffn_down_inject);
            gl[l].ple_key             = ref(lw.ple_key);
            gl[l].ple_value           = ref(lw.ple_value);
            gl[l].ple_norm_key        = ref(lw.ple_norm_key);
            gl[l].ple_norm_query      = ref(lw.ple_norm_query);
            gl[l].ple_norm_conv       = ref(lw.ple_norm_conv);
            gl[l].ple_conv1d          = ref(lw.ple_conv1d);
            gl[l].index_q_proj        = ref(lw.index_q_proj);
            gl[l].index_k_proj        = ref(lw.index_k_proj);
            gl[l].index_q_norm        = ref(lw.index_q_norm);
            gl[l].index_k_norm        = ref(lw.index_k_norm);
            gl[l].sc_conv        = ref(lw.sc_conv);
            gl[l].sc_in_proj     = ref(lw.sc_in_proj);
            gl[l].sc_out_proj    = ref(lw.sc_out_proj);
        }
        LlmModelGraphDesc gd {};
        gd.n_layers           = hp_.n_layers;
        gd.hidden_dim         = hp_.hidden_dim;
        gd.ffn_dim            = hp_.ffn_dim;
        gd.n_heads            = hp_.n_heads;
        gd.n_kv_heads         = hp_.n_kv_heads;
        gd.head_dim           = hp_.head_dim;
        gd.vocab_size         = hp_.vocab_size;
        gd.rms_eps               = hp_.rms_eps;
        gd.rope_theta            = hp_.rope_theta;
        gd.rope_neox             = hp_.rope_neox;
        gd.rope_dims             = hp_.rope_dims;
        gd.rope_scaling_type     = hp_.rope_scaling_type;
        gd.rope_scaling_factor   = hp_.rope_scaling_factor;
        gd.rope_orig_ctx         = hp_.rope_orig_ctx;
        gd.rope_yarn_attn_factor = hp_.rope_yarn_attn_factor;
        gd.use_imrope            = hp_.use_imrope;
        for (int k = 0; k < 4; ++k) gd.mrope_sections[k] = hp_.mrope_sections[k];
        gd.scale_depth_factor = hp_.scale_depth_factor;
        gd.logit_scale        = hp_.logit_scale;
        gd.hybrid_qwen35      = hp_.hybrid_qwen35;
        gd.hybrid_lfm2        = hp_.hybrid_lfm2;
        gd.is_moe             = hp_.is_moe;
        gd.is_qwen4           = hp_.is_qwen4;
        gd.kv_is_q4           = (resolved_kv_quant_ == PRT_KV_QUANT_Q4_0);
        gd.kv_quant           = resolved_kv_quant_;
        gd.n_deepstack_layers = hp_.n_deepstack_layers;
        gd.ssm_conv_kernel    = hp_.ssm_conv_kernel;
        gd.ssm_head_k_dim     = hp_.ssm_head_k_dim;
        gd.ssm_n_k_heads      = hp_.ssm_n_k_heads;
        gd.ssm_n_v_heads      = hp_.ssm_n_v_heads;
        gd.ssm_head_v_dim     = hp_.ssm_head_v_dim;
        gd.n_experts            = hp_.n_experts;
        gd.n_experts_used       = hp_.n_experts_used;
        gd.expert_ffn_dim       = hp_.expert_ffn_dim;
        gd.shared_ffn_dim       = hp_.shared_ffn_dim;
        gd.expert_weights_scale = hp_.expert_weights_scale;
        gd.hc_mult              = hp_.hc_mult;
        gd.hc_low_rank          = hp_.hc_low_rank;
        gd.has_ple              = hp_.has_ple;
        gd.ple_layer            = hp_.ple_layer;
        gd.ple_ngram_size       = hp_.ple_ngram_size;
        gd.ple_conv_kernel      = hp_.ple_conv_kernel;
        gd.ple_dim              = hp_.has_ple ? (hp_.ple_n_heads * hp_.ple_head_dim) : 0u;
        gd.indexer_n_head       = hp_.indexer_n_head;
        gd.indexer_head_size    = hp_.indexer_head_size;
        gd.indexer_top_k        = hp_.indexer_top_k;
        gd.indexer_kpool        = hp_.indexer_kpool;
        gd.layers             = gl.data();
        if (output_norm_)  gd.output_norm   = {output_norm_->type, output_norm_->data};
        gd.output_weight                    = {output_weight_->type, output_weight_->data};
        if (hc_head_norm_) gd.hc_head_norm  = {hc_head_norm_->type, hc_head_norm_->data};
        if (hc_head_down_) gd.hc_head_down  = {hc_head_down_->type, hc_head_down_->data};
        if (hc_head_up_)   gd.hc_head_up    = {hc_head_up_->type, hc_head_up_->data};
        if (hp_.is_qwen4 && hp_.has_mtp) {
            auto ref = [](const TensorView* tv) -> GraphTensorRef {
                return tv ? GraphTensorRef{tv->type, tv->data} : GraphTensorRef{};
            };
            gd.has_mtp           = true;
            gd.mtp_kv_slot       = hp_.mtp_kv_slot;
            gd.mtp_enorm         = ref(mtp_weights_.enorm);
            gd.mtp_hnorm         = ref(mtp_weights_.hnorm);
            gd.mtp_eh_proj       = ref(mtp_weights_.eh_proj);
            gd.mtp_hc_head_norm  = ref(mtp_weights_.hc_head_norm);
            gd.mtp_hc_head_down  = ref(mtp_weights_.hc_head_down);
            gd.mtp_hc_head_up    = ref(mtp_weights_.hc_head_up);
            const auto& ml = mtp_weights_.layer;
            gd.mtp_layer.is_recurrent        = 0;
            gd.mtp_layer.slot                = hp_.mtp_kv_slot;
            gd.mtp_layer.wq                  = ref(ml.wq);
            gd.mtp_layer.wk                  = ref(ml.wk);
            gd.mtp_layer.wv                  = ref(ml.wv);
            gd.mtp_layer.q_norm              = ref(ml.q_norm);
            gd.mtp_layer.k_norm              = ref(ml.k_norm);
            gd.mtp_layer.wo                  = ref(ml.wo);
            gd.mtp_layer.w_gate              = ref(ml.w_gate);
            gd.mtp_layer.w_up                = ref(ml.w_up);
            gd.mtp_layer.w_down              = ref(ml.w_down);
            gd.mtp_layer.ffn_gate_inp        = ref(ml.ffn_gate_inp);
            gd.mtp_layer.ffn_gate_exps       = ref(ml.ffn_gate_exps);
            gd.mtp_layer.ffn_up_exps         = ref(ml.ffn_up_exps);
            gd.mtp_layer.ffn_gate_up_exps    = ref(ml.ffn_gate_up_exps);
            gd.mtp_layer.ffn_down_exps       = ref(ml.ffn_down_exps);
            gd.mtp_layer.ffn_gate_inp_shexp  = ref(ml.ffn_gate_inp_shexp);
            gd.mtp_layer.ffn_gate_shexp      = ref(ml.ffn_gate_shexp);
            gd.mtp_layer.ffn_up_shexp        = ref(ml.ffn_up_shexp);
            gd.mtp_layer.ffn_down_shexp      = ref(ml.ffn_down_shexp);
            gd.mtp_layer.hc_attn_norm        = ref(ml.hc_attn_norm);
            gd.mtp_layer.hc_attn_down        = ref(ml.hc_attn_down);
            gd.mtp_layer.hc_attn_up          = ref(ml.hc_attn_up);
            gd.mtp_layer.hc_attn_inject      = ref(ml.hc_attn_inject);
            gd.mtp_layer.hc_attn_down_inject = ref(ml.hc_attn_down_inject);
            gd.mtp_layer.hc_ffn_norm         = ref(ml.hc_ffn_norm);
            gd.mtp_layer.hc_ffn_down         = ref(ml.hc_ffn_down);
            gd.mtp_layer.hc_ffn_up           = ref(ml.hc_ffn_up);
            gd.mtp_layer.hc_ffn_inject       = ref(ml.hc_ffn_inject);
            gd.mtp_layer.hc_ffn_down_inject  = ref(ml.hc_ffn_down_inject);
            gd.mtp_layer.index_q_proj        = ref(ml.index_q_proj);
            gd.mtp_layer.index_k_proj        = ref(ml.index_k_proj);
            gd.mtp_layer.index_q_norm        = ref(ml.index_q_norm);
            gd.mtp_layer.index_k_norm        = ref(ml.index_k_norm);
        }

        const uint32_t max_chunk = (mem_policy_.tier == PRT_MEM_TIER_4GB_STRICT) ? 128u : 256u;
        const uint32_t graph_batch = enable_metal_graph
            ? std::min<uint32_t>(resolved_max_context_tokens_, max_chunk)
            : 64u;
        const uint64_t gpu_budget = (mem_policy_.tier == PRT_MEM_TIER_4GB_STRICT)
            ? (175ULL * 1024ULL * 1024ULL)
            : (mem_policy_.tier == PRT_MEM_TIER_8GB_PRO
                ? std::min<uint64_t>(1400ULL * 1024ULL * 1024ULL, query_total_physical_ram_bytes() / 6ULL)
                : (mem_policy_.max_dirty_ram_bytes / 2ULL));
        backend_->prepare_llm_graph(gd, resolved_max_context_tokens_, graph_batch, gpu_budget);
    }

    // Optional NPU Vision Offload (CoreML ANE on iOS/macOS, Qualcomm QNN HTP plugin on Snapdragon)
    if (hp_.has_vision) {
        if (cfg.vision_accel == PRT_VISION_ACCEL_COREML_ANE ||
            (cfg.vision_accel == PRT_VISION_ACCEL_AUTO && cfg.coreml_vit_bundle_path)) {
#if defined(__APPLE__)
            auto ane = create_coreml_ane_accelerator(cfg.coreml_vit_bundle_path);
            if (ane && ane->is_available()) vision_accel_ = std::move(ane);
#endif
        } else if (cfg.vision_accel == PRT_VISION_ACCEL_QNN_HTP ||
                   (cfg.vision_accel == PRT_VISION_ACCEL_AUTO && cfg.qnn_plugin_lib_path)) {
            auto qnn = create_qnn_htp_plugin_accelerator(cfg.qnn_plugin_lib_path);
            if (qnn && qnn->is_available()) vision_accel_ = std::move(qnn);
        }
    }

    return PRT_OK;
}


size_t EngineImpl::recommended_session_arena_bytes(uint32_t max_batch_tokens) const noexcept {
    const size_t h = hp_.hidden_dim;
    const size_t ffn = hp_.ffn_dim;
    const size_t q_dim = static_cast<size_t>(hp_.n_heads) * hp_.head_dim;
    size_t per_tok_floats = h * 4 + q_dim * 3 + ffn * 3 + 256;
    if (hp_.hybrid_qwen35) {
        const size_t value_dim = static_cast<size_t>(hp_.ssm_n_v_heads) * hp_.ssm_head_v_dim;
        per_tok_floats += q_dim * 3 + static_cast<size_t>(hp_.ssm_conv_channels()) * 2 + value_dim * 2 + 64;
    } else if (hp_.hybrid_lfm2) {
        per_tok_floats += h * 4 + 64;
    }
    if (hp_.is_moe) {
        per_tok_floats += static_cast<size_t>(hp_.n_experts) + static_cast<size_t>(hp_.ffn_dim) * 4 + h * 3 + 128;
    }
    if (hp_.is_qwen4) {
        const size_t hc_dim = static_cast<size_t>(hp_.hc_mult) * h;
        per_tok_floats += hc_dim * 8 + static_cast<size_t>(hp_.hc_low_rank) * 2 +
                          static_cast<size_t>(hp_.ple_n_heads) * hp_.ple_head_dim +
                          static_cast<size_t>(hp_.indexer_n_head + 1u) * hp_.indexer_head_size + 256;
    }
    size_t llm_bytes = static_cast<size_t>(max_batch_tokens) * per_tok_floats * sizeof(float)
                       + static_cast<size_t>(hp_.vocab_size) * sizeof(float) * 6
                       + static_cast<size_t>(resolved_max_context_tokens_) * sizeof(float) * 2ULL
                       + 6 * 1024 * 1024; // includes 4 MB AMX strip-dequant tile + M=4 verify logits + 128K attn score scratch
    if (hp_.hybrid_lfm2) {
        // Reserve 4 per-step ShortConv snapshots (~320 KB) for zero-replay O(1) speculative rollback
        llm_bytes += 4ULL * static_cast<size_t>(hp_.n_rec_layers) *
                     static_cast<size_t>(std::max<uint32_t>(1u, hp_.ssm_conv_kernel - 1u)) * h * sizeof(float);
    }
    if (hp_.vis_projector == VisionProjectorType::MiniCPMV47) {
        const size_t np = std::max<size_t>(hp_.total_patches_per_slice(), 1280ULL);
        const size_t vh = hp_.vis_hidden_dim;
        const size_t vff = hp_.vis_ffn_dim;
        const size_t scoped_attn = np * (vh * 6) + np * np;
        const size_t scoped_ffn  = np * (vh * 3 + vff);
        const size_t scoped_ds   = (np / 4) * (vh * 10 + vff * 4);
        const size_t vis_bytes   = (3ULL * 560ULL * 560ULL
                                    + std::max({scoped_attn, scoped_ffn, scoped_ds})) * sizeof(float)
                                    + 22ULL * 1024ULL * 1024ULL;
        llm_bytes = std::max(llm_bytes, vis_bytes);
    } else if (hp_.vis_projector == VisionProjectorType::Idefics3 ||
               hp_.vis_projector == VisionProjectorType::LFM2 ||
               hp_.vis_projector == VisionProjectorType::Qwen3VL) {
        const size_t np = 1024ULL; // covers 512x512 (32x32=1024) & Qwen3-VL 448x448 (28x28=784)
        const size_t vh = hp_.vis_hidden_dim;
        const size_t vff = hp_.vis_ffn_dim;
        const size_t scoped_attn = np * (vh * 7) + np * np;
        const size_t scoped_ffn  = np * (vh * 3 + vff);
        const size_t vis_bytes   = (3ULL * 512ULL * 512ULL + std::max(scoped_attn, scoped_ffn)) * sizeof(float)
                                   + 22ULL * 1024ULL * 1024ULL;
        llm_bytes = std::max(llm_bytes, vis_bytes);
    } else if (hp_.has_vision) {
        const size_t np = hp_.total_patches_per_slice();
        const size_t vh = hp_.vis_hidden_dim;
        const size_t vff = hp_.vis_ffn_dim;
        const size_t vis_bytes = (3ULL * hp_.vis_image_size * hp_.vis_image_size
                                 + np * (vh * 8 + vff * 2 + np)) * sizeof(float)
                                 + 2 * 1024 * 1024;
        llm_bytes = std::max(llm_bytes, vis_bytes + 8 * 1024 * 1024);
    }
    return llm_bytes;
}

void EngineImpl::embed_tokens(const uint32_t* token_ids, uint32_t n_tokens, float* dst_embeds) const {
    for (uint32_t i = 0; i < n_tokens; ++i) {
        const uint32_t tid = token_ids[i] < hp_.vocab_size ? token_ids[i] : 0u;
        float* row = dst_embeds + static_cast<size_t>(i) * hp_.hidden_dim;
        read_tensor_row_to_f32(*tok_embd_, tid, hp_.hidden_dim, row);
        if (hp_.scale_emb != 1.0f) {
            for (uint32_t d = 0; d < hp_.hidden_dim; ++d) row[d] *= hp_.scale_emb;
        }
    }
}


prt_status_t EngineImpl::forward_llm_embeddings(
    const float* input_embeds,
    uint32_t batch_m,
    uint32_t start_pos,
    QuantizedKVCache& kv_cache,
    StaticArena& arena,
    float* out_last_logits,
    const int32_t* pos_4d,
    const uint32_t* active_logit_rows,
    uint32_t num_active_logit_rows,
    const DeepStackBatchView* deepstack,
    bool compute_all_logits,
    float* out_rec_step_snapshots,
    uint32_t* out_argmax_token,
    bool* out_argmax_computed,
    const uint32_t* batch_token_ids,
    float* out_h_nextn,
    bool out_argmax_all_m,
    float* rec_step0_snap_buf,
    float* ple_step0_snap_buf
) {
    if (out_argmax_computed) *out_argmax_computed = false;
    if (batch_m == 0) return PRT_ERR_INVALID_ARGUMENT;
    if (start_pos + batch_m > kv_cache.max_seq_len()) return PRT_ERR_MEMORY_BUDGET_EXCEEDED;

    // Fast path 1: Unified zero-copy single-MTLCommandBuffer Apple Metal GPU graph
    // (supports Dense Causal, Qwen3-VL 3D IMRoPE + DeepStack, LFM2 ShortConv, Qwen3.5 DeltaNet,
    // Sparse MoE, Qwen4 Hyper-Connections + PLE Engram + QSA 32K + MTP, Q8_0/Q4_0 KV, Sparse FSM, GPU argmax!).
    {
        StaticArena::Scope ple_graph_scope(arena);
        int32_t saved_ple_prev[4] = {-1, -1, -1, -1};
        float* ple_tmp = nullptr;
        if (hp_.has_ple && per_layer_tok_embd_) {
            const uint32_t ple_dim = hp_.ple_n_heads * hp_.ple_head_dim;
            ple_tmp = arena.alloc_array<float>(static_cast<size_t>(batch_m) * ple_dim);
            if (ple_tmp) {
                std::memcpy(saved_ple_prev, kv_cache.ple_prev_tokens(), sizeof(saved_ple_prev));
                gather_ple_embeddings(batch_token_ids, batch_m, kv_cache, ple_tmp);
            }
        }
        LlmGraphRunParams grp {};
        grp.kv_cache              = &kv_cache;
        grp.input_embeds          = input_embeds;
        grp.ple_emb               = ple_tmp;
        grp.batch_m               = batch_m;
        grp.start_pos             = start_pos;
        grp.rope_base             = kv_cache.current_rope_pos();
        grp.pos_4d                = pos_4d;
        if (deepstack && deepstack->data && deepstack->count > 0) {
            grp.deepstack_data     = deepstack->data;
            grp.deepstack_offset   = deepstack->batch_offset;
            grp.deepstack_count    = deepstack->count;
            grp.deepstack_n_layers = deepstack->n_layers;
        }
        if (active_logit_rows && num_active_logit_rows > 0 && tokenizer_.vocab_size() <= hp_.vocab_size) {
            grp.active_logit_rows     = active_logit_rows;
            grp.num_active_logit_rows = num_active_logit_rows;
        }
        grp.compute_all_logits     = compute_all_logits;
        grp.out_logits             = out_last_logits;
        grp.out_argmax_token       = out_argmax_token;
        grp.out_argmax_computed    = out_argmax_computed;
        grp.out_argmax_all_m       = out_argmax_all_m;
        grp.out_rec_step_snapshots = out_rec_step_snapshots;
        grp.out_h_nextn            = out_h_nextn;
        grp.rec_step0_snap_buf     = rec_step0_snap_buf;
        grp.ple_step0_snap_buf     = ple_step0_snap_buf;
        if (backend_->forward_llm_unified_graph(grp)) {
            kv_cache.advance_seq_len(start_pos + batch_m);
            if (!pos_4d) kv_cache.advance_rope_pos(batch_m);
            return PRT_OK;
        }
        if (ple_tmp) {
            std::memcpy(kv_cache.ple_prev_tokens(), saved_ple_prev, sizeof(saved_ple_prev));
        }
    }

    if (hp_.is_qwen4) {
        return forward_qwen4_moe(
            input_embeds, batch_m, start_pos, kv_cache, arena, out_last_logits,
            pos_4d, active_logit_rows, num_active_logit_rows, compute_all_logits,
            batch_token_ids, out_h_nextn, rec_step0_snap_buf, ple_step0_snap_buf
        );
    }
    if (hp_.hybrid_qwen35) {
        return forward_qwen35_hybrid(
            input_embeds, batch_m, start_pos, kv_cache, arena, out_last_logits,
            pos_4d, active_logit_rows, num_active_logit_rows, compute_all_logits
        );
    }
    if (hp_.hybrid_lfm2) {
        return forward_lfm2_hybrid(
            input_embeds, batch_m, start_pos, kv_cache, arena, out_last_logits,
            active_logit_rows, num_active_logit_rows, compute_all_logits, out_rec_step_snapshots
        );
    }

    StaticArena::Scope scope(arena);
    const uint32_t h = hp_.hidden_dim;
    const uint32_t q_dim = hp_.n_heads * hp_.head_dim;
    const uint32_t kv_dim = hp_.n_kv_heads * hp_.head_dim;
    const uint32_t ffn = hp_.ffn_dim;

    float* x        = arena.alloc_array<float>(static_cast<size_t>(batch_m) * h);
    float* x_norm   = arena.alloc_array<float>(static_cast<size_t>(batch_m) * h);
    float* q_buf    = arena.alloc_array<float>(static_cast<size_t>(batch_m) * q_dim);
    float* k_buf    = arena.alloc_array<float>(static_cast<size_t>(batch_m) * kv_dim);
    float* v_buf    = arena.alloc_array<float>(static_cast<size_t>(batch_m) * kv_dim);
    float* attn_out = arena.alloc_array<float>(static_cast<size_t>(batch_m) * q_dim);
    float* proj_out = arena.alloc_array<float>(static_cast<size_t>(batch_m) * h);
    float* gate_buf = arena.alloc_array<float>(static_cast<size_t>(batch_m) * ffn);
    float* up_buf   = arena.alloc_array<float>(static_cast<size_t>(batch_m) * ffn);
    float* act_buf  = arena.alloc_array<float>(static_cast<size_t>(batch_m) * ffn);
    uint32_t* pos_ids = arena.alloc_array<uint32_t>(batch_m);

    if (!x || !x_norm || !q_buf || !k_buf || !v_buf || !attn_out || !proj_out ||
        !gate_buf || !up_buf || !act_buf || !pos_ids) {
        return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
    }

    std::memcpy(x, input_embeds, static_cast<size_t>(batch_m) * h * sizeof(float));
    const uint32_t rope_base = kv_cache.current_rope_pos();
    for (uint32_t m = 0; m < batch_m; ++m) {
        pos_ids[m] = pos_4d ? static_cast<uint32_t>(pos_4d[static_cast<size_t>(m) * 4]) : (rope_base + m);
    }

    // Fast path: whole-model single-VkCommandBuffer fused GPU execution (0 per-layer fences!)
    const bool use_sparse_head = (out_last_logits && active_logit_rows && num_active_logit_rows > 0 &&
                                  num_active_logit_rows * 8u < hp_.vocab_size &&
                                  tokenizer_.vocab_size() <= hp_.vocab_size);
    const bool graph_eligible = (!pos_4d && !deepstack && !compute_all_logits);
    if (graph_eligible) {
        bool graph_ok = false;
        if (use_sparse_head) {
            if (backend_->forward_llm_graph(&kv_cache, input_embeds, batch_m, start_pos, pos_ids, nullptr, x_norm)) {
                backend_->matvec_rows(output_weight_->type, output_weight_->data, x_norm, out_last_logits,
                                      active_logit_rows, num_active_logit_rows, h, arena);
                if (hp_.logit_scale != 1.0f) {
                    for (uint32_t k = 0; k < num_active_logit_rows; ++k) {
                        const uint32_t v = active_logit_rows[k];
                        if (v < hp_.vocab_size) out_last_logits[v] *= hp_.logit_scale;
                    }
                }
                graph_ok = true;
            }
        } else {
            graph_ok = backend_->forward_llm_graph(&kv_cache, input_embeds, batch_m, start_pos, pos_ids, out_last_logits, nullptr);
        }
        if (graph_ok) {
            kv_cache.advance_seq_len(start_pos + batch_m);
            kv_cache.advance_rope_pos(batch_m);
            return PRT_OK;
        }
    }
    // Never silently fall back to an empty CPU KV cache if this session already populated
    // GPU-resident KV history at [0..start_pos) (e.g. interrupted by backgrounding or DEVICE_LOST).
    if (start_pos > 0 && backend_->has_active_llm_graph_session(&kv_cache)) {
        backend_->invalidate_llm_graph(&kv_cache);
        return PRT_ERR_BACKEND_UNAVAILABLE;
    }

    const float attn_scale = (hp_.rope_yarn_attn_factor * hp_.rope_yarn_attn_factor) /
                             std::sqrt(static_cast<float>(hp_.head_dim));

    auto linear_op = [&](const TensorView* w, const float* in, float* out, uint32_t out_d, uint32_t in_d) {
        if (batch_m == 1) {
            backend_->matvec(w->type, w->data, in, out, out_d, in_d, arena);
        } else {
            backend_->matmul(w->type, w->data, in, out, batch_m, out_d, in_d, arena);
        }
    };
    auto linear_pair_op = [&](const TensorView* wa, const TensorView* wb, const float* in,
                              float* oa, float* ob, uint32_t da, uint32_t db, uint32_t in_d) {
        if (batch_m == 1 && wa->type == wb->type) {
            backend_->matvec_pair(wa->type, wa->data, wb->data, in, oa, ob, da, db, in_d, arena);
        } else {
            linear_op(wa, in, oa, da, in_d);
            linear_op(wb, in, ob, db, in_d);
        }
    };

    for (uint32_t l = 0; l < hp_.n_layers; ++l) {
        const auto& lw = llm_layers_[l];

        backend_->rmsnorm(x, static_cast<const float*>(lw.attn_norm->data), x_norm, batch_m, h, hp_.rms_eps);
        linear_op(lw.wq, x_norm, q_buf, q_dim, h);
        linear_pair_op(lw.wk, lw.wv, x_norm, k_buf, v_buf, kv_dim, kv_dim, h);

        // Optional Qwen2/Qwen2.5 QKV biases
        if (lw.bq && lw.bq->type == TensorType::F32) {
            const auto* b = static_cast<const float*>(lw.bq->data);
            for (uint32_t m = 0; m < batch_m; ++m) vec_add_scaled_inplace(q_buf + size_t(m) * q_dim, b, 1.0f, q_dim);
        }
        if (lw.bk && lw.bk->type == TensorType::F32) {
            const auto* b = static_cast<const float*>(lw.bk->data);
            for (uint32_t m = 0; m < batch_m; ++m) vec_add_scaled_inplace(k_buf + size_t(m) * kv_dim, b, 1.0f, kv_dim);
        }
        if (lw.bv && lw.bv->type == TensorType::F32) {
            const auto* b = static_cast<const float*>(lw.bv->data);
            for (uint32_t m = 0; m < batch_m; ++m) vec_add_scaled_inplace(v_buf + size_t(m) * kv_dim, b, 1.0f, kv_dim);
        }

        // Optional Qwen3 per-head QK RMSNorm (applied per head before RoPE)
        if (lw.q_norm && lw.q_norm->type == TensorType::F32) {
            backend_->rmsnorm(q_buf, static_cast<const float*>(lw.q_norm->data), q_buf, batch_m * hp_.n_heads, hp_.head_dim, hp_.rms_eps);
        }
        if (lw.k_norm && lw.k_norm->type == TensorType::F32) {
            backend_->rmsnorm(k_buf, static_cast<const float*>(lw.k_norm->data), k_buf, batch_m * hp_.n_kv_heads, hp_.head_dim, hp_.rms_eps);
        }

        if (hp_.use_imrope && pos_4d) {
            apply_interleaved_mrope(q_buf, batch_m, hp_.n_heads, hp_.head_dim, hp_.rope_dims,
                                    hp_.rope_theta, hp_.mrope_sections, pos_4d, rope_base,
                                    hp_.rope_scaling_type, hp_.rope_scaling_factor, hp_.rope_orig_ctx);
            apply_interleaved_mrope(k_buf, batch_m, hp_.n_kv_heads, hp_.head_dim, hp_.rope_dims,
                                    hp_.rope_theta, hp_.mrope_sections, pos_4d, rope_base,
                                    hp_.rope_scaling_type, hp_.rope_scaling_factor, hp_.rope_orig_ctx);
        } else {
            backend_->rope_inplace(q_buf, batch_m, hp_.n_heads, hp_.head_dim, pos_ids, hp_.rope_theta, hp_.rope_neox,
                                   hp_.rope_scaling_type, hp_.rope_scaling_factor, hp_.rope_orig_ctx);
            backend_->rope_inplace(k_buf, batch_m, hp_.n_kv_heads, hp_.head_dim, pos_ids, hp_.rope_theta, hp_.rope_neox,
                                   hp_.rope_scaling_type, hp_.rope_scaling_factor, hp_.rope_orig_ctx);
        }

        backend_->gqa_attention_q8kv(
            l, q_buf, k_buf, v_buf, attn_out,
            batch_m, start_pos, hp_.n_heads, hp_.n_kv_heads, hp_.head_dim,
            attn_scale, kv_cache, arena
        );

        linear_op(lw.wo, attn_out, proj_out, h, q_dim);
        vec_add_scaled_inplace(x, proj_out, hp_.scale_depth_factor, static_cast<size_t>(batch_m) * h);

        backend_->rmsnorm(x, static_cast<const float*>(lw.ffn_norm->data), x_norm, batch_m, h, hp_.rms_eps);
        linear_pair_op(lw.w_gate, lw.w_up, x_norm, gate_buf, up_buf, ffn, ffn, h);
        backend_->swiglu(gate_buf, up_buf, act_buf, batch_m * ffn);
        linear_op(lw.w_down, act_buf, proj_out, h, ffn);
        vec_add_scaled_inplace(x, proj_out, hp_.scale_depth_factor, static_cast<size_t>(batch_m) * h);

        // Qwen3-VL DeepStack visual injection into early LLM layers (l = 0..n_deepstack_layers-1)
        if (deepstack && deepstack->data && l < deepstack->n_layers) {
            for (uint32_t k = 0; k < deepstack->count; ++k) {
                const uint32_t m_idx = deepstack->batch_offset + k;
                if (m_idx < batch_m) {
                    const float* ds_vec = deepstack->data + (static_cast<size_t>(k) * deepstack->n_layers + l) * h;
                    vec_add_scaled_inplace(x + static_cast<size_t>(m_idx) * h, ds_vec, 1.0f, h);
                }
            }
        }
    }

    kv_cache.advance_seq_len(start_pos + batch_m);
    if (!pos_4d) kv_cache.advance_rope_pos(batch_m);

    if (out_last_logits) {
        if (compute_all_logits && batch_m > 1u) {
            backend_->rmsnorm(x, static_cast<const float*>(output_norm_->data), x_norm, batch_m, h, hp_.rms_eps);
            backend_->matmul(output_weight_->type, output_weight_->data, x_norm, out_last_logits,
                             batch_m, hp_.vocab_size, h, arena);
            if (hp_.logit_scale != 1.0f) {
                const size_t total_v = static_cast<size_t>(batch_m) * hp_.vocab_size;
                for (size_t i = 0; i < total_v; ++i) out_last_logits[i] *= hp_.logit_scale;
            }
        } else {
            const float* last_hidden = x + static_cast<size_t>(batch_m - 1) * h;
            float* last_norm = x_norm;
            backend_->rmsnorm(last_hidden, static_cast<const float*>(output_norm_->data), last_norm, 1, h, hp_.rms_eps);
            if (active_logit_rows && num_active_logit_rows > 0 && num_active_logit_rows * 8u < hp_.vocab_size &&
                tokenizer_.vocab_size() <= hp_.vocab_size) {
                backend_->matvec_rows(output_weight_->type, output_weight_->data, last_norm, out_last_logits,
                                      active_logit_rows, num_active_logit_rows, h, arena);
                if (hp_.logit_scale != 1.0f) {
                    for (uint32_t k = 0; k < num_active_logit_rows; ++k) {
                        const uint32_t v = active_logit_rows[k];
                        if (v < hp_.vocab_size) out_last_logits[v] *= hp_.logit_scale;
                    }
                }
            } else {
                backend_->matvec(output_weight_->type, output_weight_->data, last_norm, out_last_logits, hp_.vocab_size, h, arena);
                if (hp_.logit_scale != 1.0f) {
                    for (uint32_t v = 0; v < hp_.vocab_size; ++v) out_last_logits[v] *= hp_.logit_scale;
                }
            }
        }
    }

    return PRT_OK;
}

// ── Qwen3.5 / MiniCPM-V 4.7 hybrid forward ─────────────────────────────────
// Mirrors llama.cpp src/models/qwen35.cpp + ggml CPU kernels (ssm_conv, gated_delta_net, IMROPE):
//   linear layers: qkv/z/alpha/beta proj -> causal depthwise conv(K)+SiLU -> L2Norm(q,k)
//                  -> gated delta rule (decay = exp(softplus(alpha+dt_bias) * -exp(A_log)))
//                  -> RMSNorm(out) * SiLU(z) -> out proj
//   attention layers: q|gate per head -> QK-RMSNorm -> partial NEOX RoPE (rope_dims) -> GQA
//                  -> out * sigmoid(gate) -> out proj
//   every layer: x += mixer(RMSNorm(x)); x += SwiGLU(RMSNorm_post(x))
prt_status_t EngineImpl::forward_qwen35_hybrid(
    const float* input_embeds,
    uint32_t M,
    uint32_t start_pos,
    QuantizedKVCache& kv,
    StaticArena& arena,
    float* out_last_logits,
    const int32_t* pos_4d,
    const uint32_t* active_logit_rows,
    uint32_t num_active_logit_rows,
    bool compute_all_logits
) {
    if (M == 0) return PRT_ERR_INVALID_ARGUMENT;
    if (start_pos + M > kv.max_seq_len()) return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
    if (kv.num_recurrent_layers() != hp_.n_rec_layers) return PRT_ERR_INVALID_ARGUMENT;

    StaticArena::Scope scope(arena);
    const uint32_t h = hp_.hidden_dim;
    const uint32_t ffn = hp_.ffn_dim;
    const uint32_t hd = hp_.head_dim;
    const uint32_t nh = hp_.n_heads;
    const uint32_t nkv = hp_.n_kv_heads;
    const uint32_t q_dim = nh * hd;
    const uint32_t kv_dim = nkv * hd;
    const uint32_t Sk = hp_.ssm_head_k_dim;
    const uint32_t Hk = hp_.ssm_n_k_heads;
    const uint32_t Hv = hp_.ssm_n_v_heads;
    const uint32_t Sv = hp_.ssm_head_v_dim;
    const uint32_t key_dim = Hk * Sk;
    const uint32_t value_dim = Hv * Sv;
    const uint32_t conv_ch = hp_.ssm_conv_channels();
    const uint32_t Kc = hp_.ssm_conv_kernel;
    const uint32_t rope_dims = hp_.rope_dims ? hp_.rope_dims : hd;
    const uint32_t half_rot = rope_dims / 2;
    const float eps = hp_.rms_eps;

    const size_t big_w = std::max<size_t>(conv_ch, 2ull * q_dim);
    const size_t mid_w = std::max<size_t>(value_dim, q_dim);
    float* x        = arena.alloc_array<float>(size_t(M) * h);
    float* xn       = arena.alloc_array<float>(size_t(M) * h);
    float* proj     = arena.alloc_array<float>(size_t(M) * h);
    float* big      = arena.alloc_array<float>(size_t(M) * big_w);
    float* conv_out = arena.alloc_array<float>(size_t(M) * conv_ch);
    float* zbuf     = arena.alloc_array<float>(size_t(M) * mid_w);
    float* core     = arena.alloc_array<float>(size_t(M) * mid_w);
    float* kbuf     = arena.alloc_array<float>(size_t(M) * kv_dim);
    float* vbuf     = arena.alloc_array<float>(size_t(M) * kv_dim);
    float* alpha    = arena.alloc_array<float>(size_t(M) * Hv);
    float* beta     = arena.alloc_array<float>(size_t(M) * Hv);
    float* gate_buf = arena.alloc_array<float>(size_t(M) * ffn);
    float* up_buf   = arena.alloc_array<float>(size_t(M) * ffn);
    float* act_buf  = arena.alloc_array<float>(size_t(M) * ffn);
    float* inv_freq = arena.alloc_array<float>(half_rot);
    if (!x || !xn || !proj || !big || !conv_out || !zbuf || !core || !kbuf || !vbuf ||
        !alpha || !beta || !gate_buf || !up_buf || !act_buf || !inv_freq) {
        return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
    }
    std::memcpy(x, input_embeds, size_t(M) * h * sizeof(float));
    // Interleaved MRoPE (IMROPE): sections [11, 11, 10, 0], section_order = zyxt for MiniCPM-V 4.7
    for (uint32_t i = 0; i < half_rot; ++i) {
        inv_freq[i] = rope_inv_freq(i, rope_dims, hp_.rope_theta,
                                    hp_.rope_scaling_type, hp_.rope_scaling_factor, hp_.rope_orig_ctx);
    }

    const uint32_t rope_base = kv.current_rope_pos();
    const int32_t sec0 = hp_.mrope_sections[0];
    const int32_t sec1 = hp_.mrope_sections[1];
    const int32_t sec2 = hp_.mrope_sections[2];
    const int32_t sect_dims = std::max<int32_t>(1, sec0 + sec1 + sec2 + hp_.mrope_sections[3]);

    auto linear = [&](const TensorView* w, const float* in, float* out, uint32_t out_d, uint32_t in_d) {
        if (M == 1) backend_->matvec(w->type, w->data, in, out, out_d, in_d, arena);
        else        backend_->matmul(w->type, w->data, in, out, M, out_d, in_d, arena);
    };
    auto linear_pair = [&](const TensorView* wa, const TensorView* wb, const float* in,
                           float* oa, float* ob, uint32_t da, uint32_t db, uint32_t in_d) {
        if (M == 1 && wa->type == wb->type) {
            backend_->matvec_pair(wa->type, wa->data, wb->data, in, oa, ob, da, db, in_d, arena);
        } else {
            linear(wa, in, oa, da, in_d);
            linear(wb, in, ob, db, in_d);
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
    const float out_scale = 1.0f / std::sqrt(float(Sv));

    for (uint32_t l = 0; l < hp_.n_layers; ++l) {
        const auto& lw = llm_layers_[l];
        const uint32_t slot = hp_.layer_slot[l];
        backend_->rmsnorm(x, static_cast<const float*>(lw.attn_norm->data), xn, M, h, eps);

        if (hp_.is_recurrent[l]) {
            if (lw.ssm_qkv_gate) {
                StaticArena::Scope qkv_sc(arena);
                const uint32_t total_qkvz = conv_ch + value_dim;
                float* qkvz_tmp = arena.alloc_array<float>(size_t(M) * total_qkvz);
                if (!qkvz_tmp) return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
                linear(lw.ssm_qkv_gate, xn, qkvz_tmp, total_qkvz, h);
                for (uint32_t t = 0; t < M; ++t) {
                    const float* row = qkvz_tmp + size_t(t) * total_qkvz;
                    std::memcpy(big  + size_t(t) * conv_ch,   row,           conv_ch   * sizeof(float));
                    std::memcpy(zbuf + size_t(t) * value_dim, row + conv_ch, value_dim * sizeof(float));
                }
            } else {
                linear_pair(lw.ssm_qkv, lw.ssm_z, xn, big, zbuf, conv_ch, value_dim, h);
            }
            if (lw.ssm_beta_alpha) {
                StaticArena::Scope ba_sc(arena);
                float* ba_tmp = arena.alloc_array<float>(size_t(M) * 2 * Hv);
                if (!ba_tmp) return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
                linear(lw.ssm_beta_alpha, xn, ba_tmp, 2 * Hv, h);
                for (uint32_t t = 0; t < M; ++t) {
                    const float* row = ba_tmp + size_t(t) * 2 * Hv;
                    std::memcpy(beta  + size_t(t) * Hv, row,      Hv * sizeof(float));
                    std::memcpy(alpha + size_t(t) * Hv, row + Hv, Hv * sizeof(float));
                }
            } else {
                linear_pair(lw.ssm_beta, lw.ssm_alpha, xn, beta, alpha, Hv, Hv, h);
            }
            const float* dt_b  = static_cast<const float*>(lw.ssm_dt_bias->data);
            const float* a_neg = static_cast<const float*>(lw.ssm_a->data);
            const float* cw    = static_cast<const float*>(lw.ssm_conv1d->data); // [conv_ch][Kc]
            const float* nw    = static_cast<const float*>(lw.ssm_norm->data);
            float* cs = kv.conv_state(slot);  // [Kc-1][conv_ch], oldest first
            float* S  = kv.ssm_state(slot);   // [Hv][Sv(j)][Sk(i)] (transposed state, ggml layout)

            for (uint32_t t = 0; t < M; ++t) {
                const float* xt = big + size_t(t) * conv_ch;
                float* co = conv_out + size_t(t) * conv_ch;
                // 1. -O3 NEON causal depthwise conv over [state(Kc-1) | x_t] + SiLU + state roll
                backend_->ssm_conv1d_silu_step(xt, cw, cs, co, conv_ch, Kc);

                // 2. L2-normalize q and k per head: x / sqrt(sum(x^2) + eps)
                float* q = co;
                float* k = co + key_dim;
                const float* v = co + 2 * key_dim;
                for (uint32_t hk = 0; hk < Hk; ++hk) {
                    float* qh = q + size_t(hk) * Sk;
                    float* kh = k + size_t(hk) * Sk;
#if defined(__aarch64__) || defined(_M_ARM64)
                    float32x4_t sqv = vdupq_n_f32(0.0f), skv = vdupq_n_f32(0.0f);
                    uint32_t i = 0;
                    for (; i + 3 < Sk; i += 4) {
                        const float32x4_t qv = vld1q_f32(qh + i);
                        const float32x4_t kv_ = vld1q_f32(kh + i);
                        sqv = vfmaq_f32(sqv, qv, qv);
                        skv = vfmaq_f32(skv, kv_, kv_);
                    }
                    float sq = vaddvq_f32(sqv), sk = vaddvq_f32(skv);
                    for (; i < Sk; ++i) { sq += qh[i] * qh[i]; sk += kh[i] * kh[i]; }
                    const float iq = 1.0f / std::sqrt(sq + eps);
                    const float ik = 1.0f / std::sqrt(sk + eps);
                    const float32x4_t viq = vdupq_n_f32(iq), vik = vdupq_n_f32(ik);
                    i = 0;
                    for (; i + 3 < Sk; i += 4) {
                        vst1q_f32(qh + i, vmulq_f32(vld1q_f32(qh + i), viq));
                        vst1q_f32(kh + i, vmulq_f32(vld1q_f32(kh + i), vik));
                    }
                    for (; i < Sk; ++i) { qh[i] *= iq; kh[i] *= ik; }
#else
                    float sq = 0.0f, sk = 0.0f;
                    for (uint32_t i = 0; i < Sk; ++i) { sq += qh[i] * qh[i]; sk += kh[i] * kh[i]; }
                    const float iq = 1.0f / std::sqrt(sq + eps);
                    const float ik = 1.0f / std::sqrt(sk + eps);
                    for (uint32_t i = 0; i < Sk; ++i) { qh[i] *= iq; kh[i] *= ik; }
#endif
                }

                // 3. parallel Arm64 NEON gated delta rule across all Hv value heads (0 mallocs)
                backend_->gated_delta_net_step(
                    q, k, v,
                    alpha + size_t(t) * Hv, beta + size_t(t) * Hv,
                    dt_b, a_neg, S,
                    core + size_t(t) * value_dim,
                    Hk, Hv, Sk, Sv, out_scale
                );

                // 4. -O3 NEON gated RMSNorm per head: RMSNorm(o) * w * SiLU(z)
                backend_->gated_rmsnorm_silu(
                    core + size_t(t) * value_dim,
                    zbuf + size_t(t) * value_dim,
                    nw, Hv, Sv, eps
                );
            }
            linear(lw.ssm_out, core, proj, h, value_dim);
        } else {
            linear(lw.wq, xn, big,  2 * q_dim, h);
            linear_pair(lw.wk, lw.wv, xn, kbuf, vbuf, kv_dim, kv_dim, h);
            // split interleaved [q | gate] per head
            for (uint32_t t = 0; t < M; ++t) {
                for (uint32_t hh = 0; hh < nh; ++hh) {
                    const float* src = big + size_t(t) * 2 * q_dim + size_t(hh) * 2 * hd;
                    std::memcpy(core + size_t(t) * q_dim + size_t(hh) * hd, src,      hd * sizeof(float));
                    std::memcpy(zbuf + size_t(t) * q_dim + size_t(hh) * hd, src + hd, hd * sizeof(float));
                }
            }
            backend_->rmsnorm(core, static_cast<const float*>(lw.q_norm->data), core, M * nh,  hd, eps);
            backend_->rmsnorm(kbuf, static_cast<const float*>(lw.k_norm->data), kbuf, M * nkv, hd, eps);
            rope_rows(core, nh);
            rope_rows(kbuf, nkv);
            float* attn_out = big; // q_full is consumed
            const float q35_attn_scale = (hp_.rope_yarn_attn_factor * hp_.rope_yarn_attn_factor) / std::sqrt(float(hd));
            backend_->gqa_attention_q8kv(slot, core, kbuf, vbuf, attn_out, M, start_pos, nh, nkv, hd,
                                         q35_attn_scale, kv, arena);
            backend_->mul_sigmoid_inplace(attn_out, zbuf, M * q_dim);
            linear(lw.wo, attn_out, proj, h, q_dim);
        }
        vec_add_scaled_inplace(x, proj, 1.0f, size_t(M) * h);

        backend_->rmsnorm(x, static_cast<const float*>(lw.post_attn_norm->data), xn, M, h, eps);
        if (hp_.is_moe && lw.ffn_gate_inp) {
            run_moe_ffn(lw, xn, proj, M, arena);
        } else {
            linear_pair(lw.w_gate, lw.w_up, xn, gate_buf, up_buf, ffn, ffn, h);
            backend_->swiglu(gate_buf, up_buf, act_buf, M * ffn);
            linear(lw.w_down, act_buf, proj, h, ffn);
        }
        vec_add_scaled_inplace(x, proj, 1.0f, size_t(M) * h);
    }

    kv.advance_seq_len(start_pos + M);
    if (!pos_4d) kv.advance_rope_pos(M);

    if (out_last_logits) {
        if (compute_all_logits && M > 1u) {
            backend_->rmsnorm(x, static_cast<const float*>(output_norm_->data), xn, M, h, eps);
            backend_->matmul(output_weight_->type, output_weight_->data, xn, out_last_logits, M, hp_.vocab_size, h, arena);
        } else {
            const float* last_hidden = x + size_t(M - 1) * h;
            backend_->rmsnorm(last_hidden, static_cast<const float*>(output_norm_->data), xn, 1, h, eps);
            if (active_logit_rows && num_active_logit_rows > 0 && num_active_logit_rows * 8u < hp_.vocab_size &&
                tokenizer_.vocab_size() <= hp_.vocab_size) {
                backend_->matvec_rows(output_weight_->type, output_weight_->data, xn, out_last_logits,
                                      active_logit_rows, num_active_logit_rows, h, arena);
            } else {
                backend_->matvec(output_weight_->type, output_weight_->data, xn, out_last_logits, hp_.vocab_size, h, arena);
            }
        }
    }
    return PRT_OK;
}

// ── Sparse MoE + Gated Shared Expert FFN (Qwen3.5-35B-A3B / Qwen4-35B-A3B) ─
// Zero-malloc (StaticArena only) + optional Flash-Streaming madvise WILLNEED prefetch.
void EngineImpl::run_moe_ffn(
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
    const uint32_t e_ffn  = hp_.expert_ffn_dim;
    const uint32_t s_ffn  = hp_.shared_ffn_dim;
    const uint32_t max_ff = std::max(e_ffn, s_ffn);

    float* router_logits = arena.alloc_array<float>(static_cast<size_t>(M) * n_exp);
    float* gate_tmp      = arena.alloc_array<float>(static_cast<size_t>(max_ff) * 2u);
    float* up_tmp        = gate_tmp + max_ff;
    float* act_tmp       = arena.alloc_array<float>(max_ff);
    float* exp_out       = arena.alloc_array<float>(h);
    uint32_t* sel_ids    = arena.alloc_array<uint32_t>(top_k);
    float* sel_w         = arena.alloc_array<float>(top_k);
    if (!router_logits || !gate_tmp || !act_tmp || !exp_out || !sel_ids || !sel_w) return;

    if (M == 1) {
        backend_->matvec(lw.ffn_gate_inp->type, lw.ffn_gate_inp->data, x_in, router_logits, n_exp, h, arena);
    } else {
        backend_->matmul(lw.ffn_gate_inp->type, lw.ffn_gate_inp->data, x_in, router_logits, M, n_exp, h, arena);
    }

    const size_t gate_exp_stride = lw.ffn_gate_exps
        ? static_cast<size_t>(e_ffn) * tensor_row_bytes(lw.ffn_gate_exps->type, h) : 0ULL;
    const size_t up_exp_stride   = lw.ffn_up_exps
        ? static_cast<size_t>(e_ffn) * tensor_row_bytes(lw.ffn_up_exps->type, h) : 0ULL;
    const size_t gu_exp_stride   = lw.ffn_gate_up_exps
        ? static_cast<size_t>(2u * e_ffn) * tensor_row_bytes(lw.ffn_gate_up_exps->type, h) : 0ULL;
    const size_t down_exp_stride = static_cast<size_t>(h) * tensor_row_bytes(lw.ffn_down_exps->type, e_ffn);

    auto prefetch_expert = [&](uint32_t eid) noexcept {
        if (!flash_streaming_moe_) return;
#if defined(__APPLE__) || defined(__linux__) || defined(__ANDROID__)
        auto adv = [](const void* p, size_t len) noexcept {
            const uintptr_t a = reinterpret_cast<uintptr_t>(p) & ~static_cast<uintptr_t>(4095);
            const size_t adj = (reinterpret_cast<uintptr_t>(p) - a) + len;
            ::madvise(reinterpret_cast<void*>(a), adj, MADV_WILLNEED);
        };
        if (lw.ffn_gate_exps) adv(static_cast<const uint8_t*>(lw.ffn_gate_exps->data) + size_t(eid) * gate_exp_stride, gate_exp_stride);
        if (lw.ffn_up_exps)   adv(static_cast<const uint8_t*>(lw.ffn_up_exps->data)   + size_t(eid) * up_exp_stride,   up_exp_stride);
        if (lw.ffn_gate_up_exps) adv(static_cast<const uint8_t*>(lw.ffn_gate_up_exps->data) + size_t(eid) * gu_exp_stride, gu_exp_stride);
        adv(static_cast<const uint8_t*>(lw.ffn_down_exps->data) + size_t(eid) * down_exp_stride, down_exp_stride);
#else
        (void)eid;
#endif
    };

    for (uint32_t m = 0; m < M; ++m) {
        const float* xm = x_in + static_cast<size_t>(m) * h;
        float* om       = out_ffn + static_cast<size_t>(m) * h;
        float* rl       = router_logits + static_cast<size_t>(m) * n_exp;
        std::memset(om, 0, static_cast<size_t>(h) * sizeof(float));

        // 1. Softmax over router logits
        float max_l = rl[0];
        for (uint32_t e = 1; e < n_exp; ++e) if (rl[e] > max_l) max_l = rl[e];
        float sum_e = 0.0f;
        for (uint32_t e = 0; e < n_exp; ++e) {
            rl[e] = std::exp(rl[e] - max_l);
            sum_e += rl[e];
        }
        const float inv_sum = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
        for (uint32_t e = 0; e < n_exp; ++e) rl[e] *= inv_sum;

        // 2. Exact Top-K selection (highest prob, tie-break by lower index)
        for (uint32_t k = 0; k < top_k; ++k) {
            sel_ids[k] = 0;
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

        // 3. Renormalize top-K weights (clamped at F16 min normal 6.103515625e-5f as in llama.cpp)
        float w_sum = 0.0f;
        for (uint32_t k = 0; k < top_k; ++k) w_sum += sel_w[k];
        const float inv_w = hp_.expert_weights_scale / std::max(w_sum, 6.103515625e-5f);
        for (uint32_t k = 0; k < top_k; ++k) sel_w[k] *= inv_w;

        // 4. Execute selected routed experts (parallel upfront Flash-Streaming prefetch + batched multi-expert CPU MoE!)
        for (uint32_t k = 0; k < top_k; ++k) prefetch_expert(sel_ids[k]);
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

        // 5. Gated Shared Expert (Qwen3.5-MoE & Qwen4)
        if (lw.ffn_up_shexp && lw.ffn_gate_shexp && lw.ffn_down_shexp) {
            float sh_scale = 1.0f;
            if (lw.ffn_gate_inp_shexp) {
                float sg = 0.0f;
                backend_->matvec(lw.ffn_gate_inp_shexp->type, lw.ffn_gate_inp_shexp->data, xm, &sg, 1, h, arena);
                sh_scale = 1.0f / (1.0f + std::exp(-sg));
            }
            if (lw.ffn_gate_shexp->type == lw.ffn_up_shexp->type) {
                backend_->matvec_pair(lw.ffn_gate_shexp->type, lw.ffn_gate_shexp->data, lw.ffn_up_shexp->data,
                                      xm, gate_tmp, up_tmp, s_ffn, s_ffn, h, arena);
            } else {
                backend_->matvec(lw.ffn_gate_shexp->type, lw.ffn_gate_shexp->data, xm, gate_tmp, s_ffn, h, arena);
                backend_->matvec(lw.ffn_up_shexp->type,   lw.ffn_up_shexp->data,   xm, up_tmp,   s_ffn, h, arena);
            }
            backend_->swiglu(gate_tmp, up_tmp, act_tmp, s_ffn);
            backend_->matvec(lw.ffn_down_shexp->type, lw.ffn_down_shexp->data, act_tmp, exp_out, h, s_ffn, arena);
            vec_add_scaled_inplace(om, exp_out, sh_scale, h);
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
    for (uint32_t m = 0; m < M; ++m) {
        std::memcpy(kv.qsa_k_raw(slot, start_pos + m), k_raw + size_t(m) * idx_d, size_t(idx_d) * sizeof(float));
    }

    const uint32_t p_first = start_pos / kpool;
    const uint32_t p_end   = (start_pos + M) / kpool;
    const float inv_kp     = 1.0f / static_cast<float>(kpool);
    const auto* knw        = static_cast<const float*>(lw.index_k_norm->data);
    for (uint32_t pid = p_first; pid < p_end; ++pid) {
        float* kp = kv.qsa_k_pool(slot, pid);
        std::memset(kp, 0, size_t(idx_d) * sizeof(float));
        for (uint32_t k = 0; k < kpool; ++k) {
            const float* kr = kv.qsa_k_raw(slot, pid * kpool + k);
            for (uint32_t i = 0; i < idx_d; ++i) kp[i] += kr[i];
        }
        float ss = 0.0f;
        for (uint32_t i = 0; i < idx_d; ++i) { kp[i] *= inv_kp; ss += kp[i] * kp[i]; }
        const float inv = 1.0f / std::sqrt(ss / static_cast<float>(idx_d) + hp.rms_eps);
        for (uint32_t i = 0; i < idx_d; ++i) kp[i] *= inv * knw[i];
        const float pos = static_cast<float>(static_cast<int32_t>(pid * kpool) + rope_delta);
        for (uint32_t i = 0; i < half_rot; ++i) {
            const float ang = pos * inv_freq[i];
            const float c = std::cos(ang), sn = std::sin(ang);
            const float x0 = kp[i], x1 = kp[i + half_rot];
            kp[i]            = x0 * c - x1 * sn;
            kp[i + half_rot] = x0 * sn + x1 * c;
        }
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
    const bool is_turbo3     = kv.is_turbo3_kv();
    const bool is_k8v3       = kv.is_k8v3_kv();
    const bool v_turbo3      = is_turbo3 || is_k8v3;
    float* q_rot_buf         = is_turbo3 ? arena.alloc_array<float>(hd) : nullptr;

    for (uint32_t m = 0; m < M; ++m) {
        const uint32_t causal_len = start_pos + m + 1u;
        const uint32_t n_pool     = causal_len / kpool;
        uint32_t n_cells          = 0;
        const bool sparse_m       = (n_pool > n_top_pool);
        if (sparse_m) {
            const float* qm = q_idx + size_t(m) * idx_h * idx_d;
            for (uint32_t pid = 0; pid < n_pool; ++pid) {
                const float* kp = kv.qsa_k_pool(slot, pid);
                float sc = 0.0f;
                for (uint32_t ih = 0; ih < idx_h; ++ih) {
                    const float* qh = qm + size_t(ih) * idx_d;
                    float dp = 0.0f;
                    for (uint32_t i = 0; i < idx_d; ++i) dp += qh[i] * kp[i];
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
            const float* qh = q_buf + (size_t(m) * nh + hh) * hd;
            if (is_turbo3 && q_rot_buf) {
                std::memcpy(q_rot_buf, qh, size_t(hd) * sizeof(float));
                turbo3_rht_forward_inplace(q_rot_buf, hd);
                qh = q_rot_buf;
            }
            float* oh       = attn_out + (size_t(m) * nh + hh) * hd;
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
    float* ple_step0_snap_buf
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
            run_qsa_gqa_cpu(*backend_, hp_, lw, slot, cur, core, kbuf, vbuf, attn_out,
                            M, start_pos, rope_base, inv_freq, kv, arena);
            backend_->mul_sigmoid_inplace(attn_out, zbuf, M * q_dim);
            linear(lw.wo, attn_out, proj, M, h, q_dim);
        }
        run_hc_combine(res_hc, proj, inject, M);

        // Pre-FFN Hyper-Connection mixer + Sparse MoE FFN
        run_hc_mix(res_hc, M, lw.hc_ffn_norm, lw.hc_ffn_down, lw.hc_ffn_up,
                   lw.hc_ffn_inject, lw.hc_ffn_down_inject, cur, inject);
        if (hp_.is_moe && lw.ffn_gate_inp) {
            run_moe_ffn(lw, cur, proj, M, arena);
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
        run_moe_ffn(lw, cur, proj, M, arena);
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

// ── LiquidAI LFM2 / LFM2.5-VL Hybrid Forward (Gated ShortConv + Sparse GQA) ──
prt_status_t EngineImpl::forward_lfm2_hybrid(
    const float* input_embeds,
    uint32_t M,
    uint32_t start_pos,
    QuantizedKVCache& kv,
    StaticArena& arena,
    float* out_last_logits,
    const uint32_t* active_logit_rows,
    uint32_t num_active_logit_rows,
    bool compute_all_logits,
    float* out_rec_step_snapshots
) {
    if (M == 0) return PRT_ERR_INVALID_ARGUMENT;
    if (start_pos + M > kv.max_seq_len()) return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
    if (kv.num_recurrent_layers() != hp_.n_rec_layers) return PRT_ERR_INVALID_ARGUMENT;

    StaticArena::Scope scope(arena);
    const uint32_t h = hp_.hidden_dim;
    const uint32_t ffn = hp_.ffn_dim;
    const uint32_t nh = hp_.n_heads;
    const uint32_t nkv = hp_.n_kv_heads;
    const uint32_t hd = hp_.head_dim;
    const uint32_t q_dim = nh * hd;
    const uint32_t kv_dim = nkv * hd;
    const uint32_t Kc = hp_.ssm_conv_kernel;
    const float eps = hp_.rms_eps;
    const float attn_scale = (hp_.rope_yarn_attn_factor * hp_.rope_yarn_attn_factor) /
                             std::sqrt(static_cast<float>(hd));

    float* x        = arena.alloc_array<float>(static_cast<size_t>(M) * h);
    float* xn       = arena.alloc_array<float>(static_cast<size_t>(M) * h);
    float* proj     = arena.alloc_array<float>(static_cast<size_t>(M) * h);
    float* bcx      = arena.alloc_array<float>(static_cast<size_t>(M) * 3 * h);
    float* conv_y   = arena.alloc_array<float>(static_cast<size_t>(M) * h);
    float* q_buf    = arena.alloc_array<float>(static_cast<size_t>(M) * q_dim);
    float* k_buf    = arena.alloc_array<float>(static_cast<size_t>(M) * kv_dim);
    float* v_buf    = arena.alloc_array<float>(static_cast<size_t>(M) * kv_dim);
    float* attn_out = arena.alloc_array<float>(static_cast<size_t>(M) * q_dim);
    float* gate_buf = arena.alloc_array<float>(static_cast<size_t>(M) * ffn);
    float* up_buf   = arena.alloc_array<float>(static_cast<size_t>(M) * ffn);
    float* act_buf  = arena.alloc_array<float>(static_cast<size_t>(M) * ffn);
    uint32_t* pos_ids = arena.alloc_array<uint32_t>(M);
    if (!x || !xn || !proj || !bcx || !conv_y || !q_buf || !k_buf || !v_buf ||
        !attn_out || !gate_buf || !up_buf || !act_buf || !pos_ids) {
        return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
    }

    std::memcpy(x, input_embeds, static_cast<size_t>(M) * h * sizeof(float));
    const uint32_t rope_base = kv.current_rope_pos();
    for (uint32_t m = 0; m < M; ++m) pos_ids[m] = rope_base + m;

    auto linear = [&](const TensorView* w, const float* in, float* out, uint32_t out_d, uint32_t in_d) {
        if (M == 1) backend_->matvec(w->type, w->data, in, out, out_d, in_d, arena);
        else        backend_->matmul(w->type, w->data, in, out, M, out_d, in_d, arena);
    };
    auto linear_pair = [&](const TensorView* wa, const TensorView* wb, const float* in,
                           float* oa, float* ob, uint32_t da, uint32_t db, uint32_t in_d) {
        if (M == 1 && wa->type == wb->type) {
            backend_->matvec_pair(wa->type, wa->data, wb->data, in, oa, ob, da, db, in_d, arena);
        } else {
            linear(wa, in, oa, da, in_d);
            linear(wb, in, ob, db, in_d);
        }
    };

    for (uint32_t l = 0; l < hp_.n_layers; ++l) {
        const auto& lw = llm_layers_[l];
        const uint32_t slot = hp_.layer_slot[l];
        backend_->rmsnorm(x, static_cast<const float*>(lw.attn_norm->data), xn, M, h, eps);

        if (hp_.is_recurrent[l]) {
            linear(lw.sc_in_proj, xn, bcx, 3 * h, h);
            const float* cw = static_cast<const float*>(lw.sc_conv->data);
            float* cs = kv.conv_state(slot);
            const size_t conv_stride = static_cast<size_t>(Kc > 0 ? (Kc - 1u) : 0u) * h;
            const size_t snap_stride = kv.recurrent_floats();
            for (uint32_t t = 0; t < M; ++t) {
                lfm2_shortconv_step(bcx + static_cast<size_t>(t) * 3 * h, cw, cs,
                                    conv_y + static_cast<size_t>(t) * h, h, Kc);
                if (out_rec_step_snapshots && conv_stride > 0 && snap_stride > 0) {
                    std::memcpy(
                        out_rec_step_snapshots + static_cast<size_t>(t) * snap_stride + static_cast<size_t>(slot) * conv_stride,
                        cs,
                        conv_stride * sizeof(float)
                    );
                }
            }
            linear(lw.sc_out_proj, conv_y, proj, h, h);
        } else {
            linear(lw.wq, xn, q_buf, q_dim, h);
            linear_pair(lw.wk, lw.wv, xn, k_buf, v_buf, kv_dim, kv_dim, h);
            backend_->rmsnorm(q_buf, static_cast<const float*>(lw.q_norm->data), q_buf, M * nh, hd, eps);
            backend_->rmsnorm(k_buf, static_cast<const float*>(lw.k_norm->data), k_buf, M * nkv, hd, eps);
            backend_->rope_inplace(q_buf, M, nh, hd, pos_ids, hp_.rope_theta, true,
                                   hp_.rope_scaling_type, hp_.rope_scaling_factor, hp_.rope_orig_ctx);
            backend_->rope_inplace(k_buf, M, nkv, hd, pos_ids, hp_.rope_theta, true,
                                   hp_.rope_scaling_type, hp_.rope_scaling_factor, hp_.rope_orig_ctx);
            backend_->gqa_attention_q8kv(slot, q_buf, k_buf, v_buf, attn_out,
                                         M, start_pos, nh, nkv, hd, attn_scale, kv, arena);
            linear(lw.wo, attn_out, proj, h, q_dim);
        }
        vec_add_scaled_inplace(x, proj, 1.0f, static_cast<size_t>(M) * h);

        backend_->rmsnorm(x, static_cast<const float*>(lw.ffn_norm->data), xn, M, h, eps);
        linear_pair(lw.w_gate, lw.w_up, xn, gate_buf, up_buf, ffn, ffn, h);
        backend_->swiglu(gate_buf, up_buf, act_buf, M * ffn);
        linear(lw.w_down, act_buf, proj, h, ffn);
        vec_add_scaled_inplace(x, proj, 1.0f, static_cast<size_t>(M) * h);
    }

    kv.advance_seq_len(start_pos + M);
    kv.advance_rope_pos(M);

    if (out_last_logits) {
        if (compute_all_logits && M > 1u) {
            backend_->rmsnorm(x, static_cast<const float*>(output_norm_->data), xn, M, h, eps);
            backend_->matmul(output_weight_->type, output_weight_->data, xn, out_last_logits, M, hp_.vocab_size, h, arena);
        } else {
            const float* last_hidden = x + static_cast<size_t>(M - 1) * h;
            backend_->rmsnorm(last_hidden, static_cast<const float*>(output_norm_->data), xn, 1, h, eps);
            if (active_logit_rows && num_active_logit_rows > 0 && num_active_logit_rows * 8u < hp_.vocab_size &&
                tokenizer_.vocab_size() <= hp_.vocab_size) {
                backend_->matvec_rows(output_weight_->type, output_weight_->data, xn, out_last_logits,
                                      active_logit_rows, num_active_logit_rows, h, arena);
            } else {
                backend_->matvec(output_weight_->type, output_weight_->data, xn, out_last_logits, hp_.vocab_size, h, arena);
            }
        }
    }
    return PRT_OK;
}

// ── SessionImpl ─────────────────────────────────────────────────────────────

SessionImpl::SessionImpl(EngineImpl& engine) : engine_(engine) {}

SessionImpl::~SessionImpl() {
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

    const uint32_t kv_layers = (hp.hybrid_qwen35 || hp.hybrid_lfm2)
        ? (std::max(1u, hp.n_attn_layers) + (hp.has_mtp ? 1u : 0u))
        : hp.n_layers;
    const prt_kv_quant_t kv_quant = engine_.resolved_kv_quant();
    const uint32_t ctx_tokens = engine_.resolved_max_context_tokens();
    if (!kv_cache_.init(kv_layers, ctx_tokens, hp.n_kv_heads, hp.head_dim, kv_quant)) {
        return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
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
    engine_.record_session_mem_telemetry(kv_cache_.committed_bytes(), arena_.peak_used());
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
    } else {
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

namespace {

constexpr uint32_t kKvSnapMagic   = 0x53564B50u; // "PKVS"
constexpr uint32_t kKvSnapVersion = 2u;
constexpr uint32_t kVisualTokenSentinel = UINT32_MAX;

#pragma pack(push, 1)
struct KvSnapHeader {
    uint32_t magic;
    uint32_t version;
    uint64_t model_fingerprint;
    uint32_t kv_quant;
    uint32_t num_layers;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t token_row_bytes;
    uint32_t cur_len;
    uint32_t pinned_len;
    uint32_t rope_pos;
    uint32_t pinned_rope_pos;
    uint32_t mtp_kv_len;
    uint64_t total_evicted_tokens;
    uint32_t has_pending_unfed_token;
    uint32_t pending_unfed_token;
    uint32_t mtp_kv_synced;
    uint32_t mtp_pending_h_floats;
    uint32_t cached_tokens_count;
    uint64_t rec_floats;
    uint64_t rec_snap_floats;
    uint64_t ple_floats;
    uint64_t ple_snap_floats;
    int32_t  ple_prev_tokens[4];
    int32_t  ple_prev_snapshot[4];
    uint32_t qsa_num_layers;
    uint32_t qsa_idx_dim;
    uint32_t qsa_kpool;
    uint32_t qsa_raw_tokens;
    uint32_t qsa_pool_count;
    uint64_t payload_bytes;
    uint64_t payload_fnv64;
};
#pragma pack(pop)

inline uint64_t fnv1a_update(uint64_t h, const void* data, size_t len) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

inline uint64_t compute_engine_fingerprint(const EngineImpl& eng) noexcept {
    const auto& hp = eng.hparams();
    uint64_t h = 14695981039346656037ULL;
    const uint64_t fields[] = {
        static_cast<uint64_t>(hp.family),
        static_cast<uint64_t>(hp.n_layers),
        static_cast<uint64_t>(hp.hidden_dim),
        static_cast<uint64_t>(hp.ffn_dim),
        static_cast<uint64_t>(hp.n_heads),
        static_cast<uint64_t>(hp.n_kv_heads),
        static_cast<uint64_t>(hp.head_dim),
        static_cast<uint64_t>(hp.vocab_size),
        static_cast<uint64_t>(hp.n_attn_layers),
        static_cast<uint64_t>(hp.n_rec_layers),
        static_cast<uint64_t>(hp.hc_mult),
        static_cast<uint64_t>(hp.has_ple ? 1u : 0u),
        static_cast<uint64_t>(hp.indexer_kpool),
        static_cast<uint64_t>(hp.is_moe ? hp.n_experts : 0u),
        eng.weight_bytes()
    };
    return fnv1a_update(h, fields, sizeof(fields));
}

inline bool safe_mul_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a != 0 && b > UINT64_MAX / a) return false;
    out = a * b;
    return true;
}

inline bool safe_add_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (b > UINT64_MAX - a) return false;
    out = a + b;
    return true;
}

} // namespace

prt_status_t SessionImpl::save_kv_snapshot(const char* snapshot_path) const {
    if (!snapshot_path || snapshot_path[0] == '\0') return PRT_ERR_INVALID_ARGUMENT;
    const uint8_t* k_base = kv_cache_.raw_kv_mmap_base();
    const uint8_t* v_base = kv_cache_.raw_v_mmap_base();
    if (!k_base || !v_base) return PRT_ERR_INTERNAL;

    KvSnapHeader hdr {};
    hdr.magic                   = kKvSnapMagic;
    hdr.version                 = kKvSnapVersion;
    hdr.model_fingerprint       = compute_engine_fingerprint(engine_);
    hdr.kv_quant                = static_cast<uint32_t>(kv_cache_.kv_quant());
    hdr.num_layers              = kv_cache_.num_layers();
    hdr.num_kv_heads            = kv_cache_.num_kv_heads();
    hdr.head_dim                = kv_cache_.head_dim();
    hdr.token_row_bytes         = static_cast<uint32_t>(kv_cache_.raw_kv_token_row_bytes());
    hdr.cur_len                 = kv_cache_.current_len();
    hdr.pinned_len              = kv_cache_.pinned_len();
    hdr.rope_pos                = kv_cache_.current_rope_pos();
    hdr.pinned_rope_pos         = kv_cache_.pinned_rope_pos();
    hdr.mtp_kv_len              = kv_cache_.mtp_kv_len();
    hdr.total_evicted_tokens    = kv_cache_.total_evicted_tokens();
    hdr.has_pending_unfed_token = has_pending_unfed_token_ ? 1u : 0u;
    hdr.pending_unfed_token     = pending_unfed_token_;
    hdr.mtp_kv_synced           = mtp_kv_synced_ ? 1u : 0u;
    hdr.mtp_pending_h_floats    = static_cast<uint32_t>(mtp_pending_h_.size());
    hdr.cached_tokens_count     = (cached_tokens_.size() == hdr.cur_len) ? static_cast<uint32_t>(cached_tokens_.size()) : 0u;
    hdr.rec_floats              = kv_cache_.recurrent_floats();
    hdr.rec_snap_floats         = kv_cache_.rec_snapshot().size();
    hdr.ple_floats              = kv_cache_.ple_conv_floats();
    hdr.ple_snap_floats         = kv_cache_.ple_conv_snapshot().size();
    for (int i = 0; i < 4; ++i) {
        hdr.ple_prev_tokens[i]   = kv_cache_.ple_prev_tokens()[i];
        hdr.ple_prev_snapshot[i] = kv_cache_.ple_prev_snapshot()[i];
    }
    hdr.qsa_num_layers = kv_cache_.qsa_num_layers();
    hdr.qsa_idx_dim    = kv_cache_.qsa_idx_dim();
    hdr.qsa_kpool      = kv_cache_.qsa_kpool();
    hdr.qsa_raw_tokens = (hdr.qsa_num_layers > 0) ? hdr.cur_len : 0u;
    hdr.qsa_pool_count = (hdr.qsa_num_layers > 0 && hdr.qsa_kpool > 0) ? (hdr.cur_len / hdr.qsa_kpool) : 0u;

    const size_t k_layer_stride = kv_cache_.raw_kv_layer_stride_bytes();
    const size_t v_layer_stride = kv_cache_.raw_v_layer_stride_bytes();
    const size_t active_k_row   = static_cast<size_t>(hdr.cur_len) * kv_cache_.raw_kv_token_row_bytes();
    const size_t active_v_row   = static_cast<size_t>(hdr.cur_len) * kv_cache_.raw_v_token_row_bytes();
    const size_t qsa_raw_bytes  = static_cast<size_t>(hdr.qsa_raw_tokens) * hdr.qsa_idx_dim * sizeof(float);
    const size_t qsa_pl_bytes   = static_cast<size_t>(hdr.qsa_pool_count) * hdr.qsa_idx_dim * sizeof(float);

    uint64_t fnv = 14695981039346656037ULL;
    uint64_t total_payload = 0;
    auto hash_chunk = [&](const void* ptr, size_t n) {
        if (n == 0) return;
        fnv = fnv1a_update(fnv, ptr, n);
        total_payload += static_cast<uint64_t>(n);
    };

    for (uint32_t l = 0; l < hdr.num_layers; ++l) {
        hash_chunk(k_base + static_cast<size_t>(l) * k_layer_stride, active_k_row);
        hash_chunk(v_base + static_cast<size_t>(l) * v_layer_stride, active_v_row);
    }
    if (hdr.rec_floats > 0 && kv_cache_.recurrent_data()) {
        hash_chunk(kv_cache_.recurrent_data(), static_cast<size_t>(hdr.rec_floats) * sizeof(float));
    }
    if (hdr.rec_snap_floats > 0) {
        hash_chunk(kv_cache_.rec_snapshot().data(), static_cast<size_t>(hdr.rec_snap_floats) * sizeof(float));
    }
    if (hdr.ple_floats > 0 && kv_cache_.ple_conv_state()) {
        hash_chunk(kv_cache_.ple_conv_state(), static_cast<size_t>(hdr.ple_floats) * sizeof(float));
    }
    if (hdr.ple_snap_floats > 0) {
        hash_chunk(kv_cache_.ple_conv_snapshot().data(), static_cast<size_t>(hdr.ple_snap_floats) * sizeof(float));
    }
    if (hdr.qsa_num_layers > 0 && kv_cache_.raw_qsa_mmap_base()) {
        const uint8_t* qb = kv_cache_.raw_qsa_mmap_base();
        const size_t raw_st  = kv_cache_.raw_qsa_raw_layer_stride_bytes();
        const size_t pl_base = kv_cache_.raw_qsa_pool_base_offset_bytes();
        const size_t pl_st   = kv_cache_.raw_qsa_pool_layer_stride_bytes();
        for (uint32_t l = 0; l < hdr.qsa_num_layers; ++l) {
            hash_chunk(qb + static_cast<size_t>(l) * raw_st, qsa_raw_bytes);
            hash_chunk(qb + pl_base + static_cast<size_t>(l) * pl_st, qsa_pl_bytes);
        }
    }
    if (hdr.mtp_pending_h_floats > 0) {
        hash_chunk(mtp_pending_h_.data(), static_cast<size_t>(hdr.mtp_pending_h_floats) * sizeof(float));
    }
    if (hdr.cached_tokens_count > 0) {
        hash_chunk(cached_tokens_.data(), static_cast<size_t>(hdr.cached_tokens_count) * sizeof(uint32_t));
    }
    hdr.payload_bytes = total_payload;
    hdr.payload_fnv64 = fnv;

    const std::string tmp_path = std::string(snapshot_path) + ".tmp";
    FILE* fp = std::fopen(tmp_path.c_str(), "wb");
    if (!fp) return PRT_ERR_IO_MMAP_FAILED;

    bool ok = (std::fwrite(&hdr, sizeof(hdr), 1, fp) == 1);
    auto write_chunk = [&](const void* ptr, size_t n) {
        if (!ok || n == 0) return;
        ok = (std::fwrite(ptr, 1, n, fp) == n);
    };

    for (uint32_t l = 0; l < hdr.num_layers && ok; ++l) {
        write_chunk(k_base + static_cast<size_t>(l) * k_layer_stride, active_k_row);
        write_chunk(v_base + static_cast<size_t>(l) * v_layer_stride, active_v_row);
    }
    if (hdr.rec_floats > 0 && kv_cache_.recurrent_data()) {
        write_chunk(kv_cache_.recurrent_data(), static_cast<size_t>(hdr.rec_floats) * sizeof(float));
    }
    if (hdr.rec_snap_floats > 0) {
        write_chunk(kv_cache_.rec_snapshot().data(), static_cast<size_t>(hdr.rec_snap_floats) * sizeof(float));
    }
    if (hdr.ple_floats > 0 && kv_cache_.ple_conv_state()) {
        write_chunk(kv_cache_.ple_conv_state(), static_cast<size_t>(hdr.ple_floats) * sizeof(float));
    }
    if (hdr.ple_snap_floats > 0) {
        write_chunk(kv_cache_.ple_conv_snapshot().data(), static_cast<size_t>(hdr.ple_snap_floats) * sizeof(float));
    }
    if (hdr.qsa_num_layers > 0 && kv_cache_.raw_qsa_mmap_base()) {
        const uint8_t* qb = kv_cache_.raw_qsa_mmap_base();
        const size_t raw_st  = kv_cache_.raw_qsa_raw_layer_stride_bytes();
        const size_t pl_base = kv_cache_.raw_qsa_pool_base_offset_bytes();
        const size_t pl_st   = kv_cache_.raw_qsa_pool_layer_stride_bytes();
        for (uint32_t l = 0; l < hdr.qsa_num_layers && ok; ++l) {
            write_chunk(qb + static_cast<size_t>(l) * raw_st, qsa_raw_bytes);
            write_chunk(qb + pl_base + static_cast<size_t>(l) * pl_st, qsa_pl_bytes);
        }
    }
    if (hdr.mtp_pending_h_floats > 0) {
        write_chunk(mtp_pending_h_.data(), static_cast<size_t>(hdr.mtp_pending_h_floats) * sizeof(float));
    }
    if (hdr.cached_tokens_count > 0) {
        write_chunk(cached_tokens_.data(), static_cast<size_t>(hdr.cached_tokens_count) * sizeof(uint32_t));
    }

    if (ok) ok = (std::fflush(fp) == 0);
#if defined(__APPLE__) || defined(__linux__) || defined(__ANDROID__)
    if (ok) ::fsync(fileno(fp));
#endif
    if (std::fclose(fp) != 0) ok = false;

    if (!ok) {
        std::remove(tmp_path.c_str());
        return PRT_ERR_IO_MMAP_FAILED;
    }
    if (std::rename(tmp_path.c_str(), snapshot_path) != 0) {
        std::remove(tmp_path.c_str());
        return PRT_ERR_IO_MMAP_FAILED;
    }
    return PRT_OK;
}

prt_status_t SessionImpl::load_kv_snapshot(const char* snapshot_path) {
    if (!snapshot_path || snapshot_path[0] == '\0') return PRT_ERR_INVALID_ARGUMENT;
    uint8_t* k_base = kv_cache_.raw_kv_mmap_base();
    uint8_t* v_base = kv_cache_.raw_v_mmap_base();
    if (!k_base || !v_base) return PRT_ERR_INTERNAL;

    FILE* fp = std::fopen(snapshot_path, "rb");
    if (!fp) return PRT_ERR_IO_MMAP_FAILED;

    uint64_t file_size = 0;
#if defined(__APPLE__) || defined(__linux__) || defined(__ANDROID__)
    struct stat st {};
    if (::fstat(fileno(fp), &st) != 0 || st.st_size < static_cast<off_t>(sizeof(KvSnapHeader))) {
        std::fclose(fp);
        return PRT_ERR_CORRUPT_GGUF;
    }
    file_size = static_cast<uint64_t>(st.st_size);
#else
    if (std::fseek(fp, 0, SEEK_END) != 0) { std::fclose(fp); return PRT_ERR_CORRUPT_GGUF; }
    long sz = std::ftell(fp);
    if (sz < static_cast<long>(sizeof(KvSnapHeader))) { std::fclose(fp); return PRT_ERR_CORRUPT_GGUF; }
    file_size = static_cast<uint64_t>(sz);
    std::rewind(fp);
#endif

    KvSnapHeader hdr {};
    if (std::fread(&hdr, sizeof(hdr), 1, fp) != 1) {
        std::fclose(fp);
        return PRT_ERR_CORRUPT_GGUF;
    }

    const uint64_t expected_fp = compute_engine_fingerprint(engine_);
    const bool header_ok =
        hdr.magic == kKvSnapMagic &&
        hdr.version == kKvSnapVersion &&
        hdr.model_fingerprint == expected_fp &&
        hdr.kv_quant == static_cast<uint32_t>(kv_cache_.kv_quant()) &&
        hdr.num_layers == kv_cache_.num_layers() &&
        hdr.num_kv_heads == kv_cache_.num_kv_heads() &&
        hdr.head_dim == kv_cache_.head_dim() &&
        hdr.token_row_bytes == kv_cache_.raw_kv_token_row_bytes() &&
        hdr.cur_len <= kv_cache_.max_seq_len() &&
        hdr.pinned_len <= hdr.cur_len &&
        hdr.mtp_kv_len <= kv_cache_.max_seq_len() &&
        hdr.rec_floats == kv_cache_.recurrent_floats() &&
        (hdr.rec_snap_floats == 0 || hdr.rec_snap_floats == hdr.rec_floats) &&
        hdr.ple_floats == kv_cache_.ple_conv_floats() &&
        (hdr.ple_snap_floats == 0 || hdr.ple_snap_floats == hdr.ple_floats) &&
        hdr.qsa_num_layers == kv_cache_.qsa_num_layers() &&
        hdr.qsa_idx_dim == kv_cache_.qsa_idx_dim() &&
        hdr.qsa_kpool == kv_cache_.qsa_kpool() &&
        hdr.qsa_raw_tokens == ((hdr.qsa_num_layers > 0) ? hdr.cur_len : 0u) &&
        hdr.qsa_pool_count == ((hdr.qsa_num_layers > 0 && hdr.qsa_kpool > 0) ? (hdr.cur_len / hdr.qsa_kpool) : 0u) &&
        hdr.mtp_pending_h_floats <= static_cast<uint32_t>(std::max<uint32_t>(1u, engine_.hparams().hc_mult) * engine_.hparams().hidden_dim) &&
        (hdr.cached_tokens_count == 0u || hdr.cached_tokens_count == hdr.cur_len);

    if (!header_ok) {
        std::fclose(fp);
        return PRT_ERR_CORRUPT_GGUF;
    }

    uint64_t expected_payload = 0, tmp1 = 0, tmp2 = 0;
    const uint64_t active_k_row = static_cast<uint64_t>(hdr.cur_len) * kv_cache_.raw_kv_token_row_bytes();
    const uint64_t active_v_row = static_cast<uint64_t>(hdr.cur_len) * kv_cache_.raw_v_token_row_bytes();
    if (!safe_add_u64(active_k_row, active_v_row, tmp2) ||
        !safe_mul_u64(tmp2, hdr.num_layers, tmp1) ||
        !safe_add_u64(expected_payload, tmp1, expected_payload) ||
        !safe_mul_u64(hdr.rec_floats, sizeof(float), tmp1) ||
        !safe_add_u64(expected_payload, tmp1, expected_payload) ||
        !safe_mul_u64(hdr.rec_snap_floats, sizeof(float), tmp1) ||
        !safe_add_u64(expected_payload, tmp1, expected_payload) ||
        !safe_mul_u64(hdr.ple_floats, sizeof(float), tmp1) ||
        !safe_add_u64(expected_payload, tmp1, expected_payload) ||
        !safe_mul_u64(hdr.ple_snap_floats, sizeof(float), tmp1) ||
        !safe_add_u64(expected_payload, tmp1, expected_payload)) {
        std::fclose(fp);
        return PRT_ERR_CORRUPT_GGUF;
    }
    const uint64_t qsa_raw_bytes = static_cast<uint64_t>(hdr.qsa_raw_tokens) * hdr.qsa_idx_dim * sizeof(float);
    const uint64_t qsa_pl_bytes  = static_cast<uint64_t>(hdr.qsa_pool_count) * hdr.qsa_idx_dim * sizeof(float);
    if (!safe_add_u64(qsa_raw_bytes, qsa_pl_bytes, tmp1) ||
        !safe_mul_u64(tmp1, hdr.qsa_num_layers, tmp2) ||
        !safe_add_u64(expected_payload, tmp2, expected_payload) ||
        !safe_mul_u64(hdr.mtp_pending_h_floats, sizeof(float), tmp1) ||
        !safe_add_u64(expected_payload, tmp1, expected_payload) ||
        !safe_mul_u64(hdr.cached_tokens_count, sizeof(uint32_t), tmp1) ||
        !safe_add_u64(expected_payload, tmp1, expected_payload)) {
        std::fclose(fp);
        return PRT_ERR_CORRUPT_GGUF;
    }
    if (expected_payload != hdr.payload_bytes ||
        sizeof(KvSnapHeader) + expected_payload != file_size) {
        std::fclose(fp);
        return PRT_ERR_CORRUPT_GGUF;
    }

    // Stream-verify FNV-1a checksum before mutating live session KV.
    {
        uint64_t check_fnv = 14695981039346656037ULL;
        uint8_t buf[16384];
        uint64_t rem = expected_payload;
        while (rem > 0) {
            const size_t chunk = static_cast<size_t>(std::min<uint64_t>(rem, sizeof(buf)));
            if (std::fread(buf, 1, chunk, fp) != chunk) {
                std::fclose(fp);
                return PRT_ERR_CORRUPT_GGUF;
            }
            check_fnv = fnv1a_update(check_fnv, buf, chunk);
            rem -= chunk;
        }
        if (check_fnv != hdr.payload_fnv64) {
            std::fclose(fp);
            return PRT_ERR_CORRUPT_GGUF;
        }
        if (std::fseek(fp, static_cast<long>(sizeof(KvSnapHeader)), SEEK_SET) != 0) {
            std::fclose(fp);
            return PRT_ERR_IO_MMAP_FAILED;
        }
    }

    bool ok = true;
    auto read_chunk = [&](void* ptr, size_t n) {
        if (!ok || n == 0) return;
        ok = (std::fread(ptr, 1, n, fp) == n);
    };

    const size_t k_layer_stride = kv_cache_.raw_kv_layer_stride_bytes();
    const size_t v_layer_stride = kv_cache_.raw_v_layer_stride_bytes();
    for (uint32_t l = 0; l < hdr.num_layers && ok; ++l) {
        read_chunk(k_base + static_cast<size_t>(l) * k_layer_stride, static_cast<size_t>(active_k_row));
        read_chunk(v_base + static_cast<size_t>(l) * v_layer_stride, static_cast<size_t>(active_v_row));
    }
    if (hdr.rec_floats > 0 && kv_cache_.recurrent_data()) {
        read_chunk(kv_cache_.recurrent_data(), static_cast<size_t>(hdr.rec_floats) * sizeof(float));
    }
    kv_cache_.rec_snapshot_mut().resize(static_cast<size_t>(hdr.rec_snap_floats));
    if (hdr.rec_snap_floats > 0) {
        read_chunk(kv_cache_.rec_snapshot_mut().data(), static_cast<size_t>(hdr.rec_snap_floats) * sizeof(float));
    }
    if (hdr.ple_floats > 0 && kv_cache_.ple_conv_state()) {
        read_chunk(kv_cache_.ple_conv_state(), static_cast<size_t>(hdr.ple_floats) * sizeof(float));
    }
    kv_cache_.ple_conv_snapshot_mut().resize(static_cast<size_t>(hdr.ple_snap_floats));
    if (hdr.ple_snap_floats > 0) {
        read_chunk(kv_cache_.ple_conv_snapshot_mut().data(), static_cast<size_t>(hdr.ple_snap_floats) * sizeof(float));
    }
    if (hdr.qsa_num_layers > 0 && kv_cache_.raw_qsa_mmap_base()) {
        uint8_t* qb = kv_cache_.raw_qsa_mmap_base();
        const size_t raw_st  = kv_cache_.raw_qsa_raw_layer_stride_bytes();
        const size_t pl_base = kv_cache_.raw_qsa_pool_base_offset_bytes();
        const size_t pl_st   = kv_cache_.raw_qsa_pool_layer_stride_bytes();
        for (uint32_t l = 0; l < hdr.qsa_num_layers && ok; ++l) {
            read_chunk(qb + static_cast<size_t>(l) * raw_st, static_cast<size_t>(qsa_raw_bytes));
            read_chunk(qb + pl_base + static_cast<size_t>(l) * pl_st, static_cast<size_t>(qsa_pl_bytes));
        }
    }
    mtp_pending_h_.resize(hdr.mtp_pending_h_floats);
    if (hdr.mtp_pending_h_floats > 0) {
        read_chunk(mtp_pending_h_.data(), static_cast<size_t>(hdr.mtp_pending_h_floats) * sizeof(float));
    }
    cached_tokens_.resize(hdr.cached_tokens_count);
    if (hdr.cached_tokens_count > 0) {
        read_chunk(cached_tokens_.data(), static_cast<size_t>(hdr.cached_tokens_count) * sizeof(uint32_t));
    }
    std::fclose(fp);

    if (!ok) {
        reset(false);
        return PRT_ERR_IO_MMAP_FAILED;
    }

    for (int i = 0; i < 4; ++i) {
        kv_cache_.ple_prev_tokens()[i]       = hdr.ple_prev_tokens[i];
        kv_cache_.ple_prev_snapshot_mut()[i] = hdr.ple_prev_snapshot[i];
    }
    kv_cache_.restore_snapshot_cursors(
        hdr.cur_len, hdr.pinned_len, hdr.rope_pos,
        hdr.pinned_rope_pos, hdr.mtp_kv_len, hdr.total_evicted_tokens
    );
    has_pending_unfed_token_ = (hdr.has_pending_unfed_token != 0u);
    pending_unfed_token_     = hdr.pending_unfed_token;
    mtp_kv_synced_           = (hdr.mtp_kv_synced != 0u);
    draft_provider_.reset();
    engine_.backend().invalidate_llm_graph(&kv_cache_);
    kv_cache_.trim_unused_pages();
    engine_.record_session_mem_telemetry(kv_cache_.committed_bytes(), arena_.peak_used());
    return PRT_OK;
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
        kv_cache_.pin_current_as_prefix();
        cached_tokens_ = toks;
    }
    return st;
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
        const bool can_try_lcp =
            (num_visual_tokens == 0) &&
            (kv_cache_.pinned_len() == 0) &&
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
            const bool is_hybrid_rec = (hp.hybrid_qwen35 || hp.hybrid_lfm2 || hp.has_ple);
            if (!is_hybrid_rec && lcp > 0) {
                if (lcp < kv_cache_.current_len()) {
                    kv_cache_.rewind_to(static_cast<uint32_t>(lcp), static_cast<uint32_t>(lcp));
                    engine_.backend().invalidate_llm_graph(&kv_cache_);
                }
                cached_tokens_.resize(lcp);
                has_pending_unfed_token_ = false;
                lcp_suffix_toks.assign(full_toks.begin() + static_cast<ptrdiff_t>(lcp), full_toks.end());
                lcp_reused = true;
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
            } else if (cached_tokens_.size() > kv_cache_.pinned_len()) {
                cached_tokens_.resize(kv_cache_.pinned_len());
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
            if (pre_s.size() < 7 || pre_s.compare(pre_s.size() - 7, 7, "<image>") != 0) {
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
    } else if (lcp_reused) {
        suffix_toks = std::move(lcp_suffix_toks);
    } else {
        suffix_toks = tok.encode(prompt_str, add_bos);
        if (suffix_toks.empty() && num_visual_tokens == 0) {
            suffix_toks.push_back(tok.bos_id());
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
    const bool greedy_unconstrained = (!constrained && opts.temperature <= 1e-5f);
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
        if (hp.has_ple) {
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
    const bool use_spec = (!constrained && opts.enable_speculative_decode &&
                           !hp.is_qwen4 &&
                           !engine_.backend().has_active_llm_graph_session(&kv_cache_) &&
                           (!hp.hybrid_qwen35 || rec_verify_save_mmap_ != nullptr));
    const uint32_t spec_max_k = std::min<uint32_t>(
        3u, opts.speculative_draft_tokens > 0 ? opts.speculative_draft_tokens : 3u
    );
    if (use_spec) {
        if (!opts.continue_conversation) draft_provider_.reset();
        if (!prefix_toks.empty()) draft_provider_.observe_tokens(prefix_toks.data(), prefix_toks.size());
        if (!suffix_toks.empty()) draft_provider_.observe_tokens(suffix_toks.data(), suffix_toks.size());
    }

    auto sample_logits_row = [&](const float* row, uint32_t tok_step) -> uint32_t {
        if (opts.temperature <= 1e-5f) {
            return static_cast<uint32_t>(std::max_element(row, row + hp.vocab_size) - row);
        }
        const float max_l = *std::max_element(row, row + hp.vocab_size);
        StaticArena::Scope s_scope(arena_);
        float* probs = arena_.alloc_array<float>(hp.vocab_size);
        if (!probs) return static_cast<uint32_t>(std::max_element(row, row + hp.vocab_size) - row);
        float sum = 0.0f;
        for (uint32_t v = 0; v < hp.vocab_size; ++v) {
            probs[v] = std::exp((row[v] - max_l) / opts.temperature);
            sum += probs[v];
        }
        uint32_t x = (tok_step + static_cast<uint32_t>(opts.seed) + 1u) * 2654435761u;
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        const float r = (static_cast<float>(x & 0xFFFFFFu) / static_cast<float>(0x1000000u)) * sum;
        float acc = 0.0f;
        for (uint32_t v = 0; v < hp.vocab_size; ++v) {
            acc += probs[v];
            if (r <= acc) return v;
        }
        return hp.vocab_size - 1u;
    };

    // Lossless speculative rejection verify for deterministic draft q(d) = 1:
    // Greedy: accept iff argmax(row) == draft_id.
    // Stochastic: accept with prob p(draft_id), else resample from residual (p - q)_+ -> exact target distribution!
    auto verify_draft_token = [&](const float* row, uint32_t draft_id, uint32_t tok_step, uint32_t& out_target) -> bool {
        if (opts.temperature <= 1e-5f) {
            out_target = static_cast<uint32_t>(std::max_element(row, row + hp.vocab_size) - row);
            return out_target == draft_id;
        }
        const float max_l = *std::max_element(row, row + hp.vocab_size);
        StaticArena::Scope s_scope(arena_);
        float* probs = arena_.alloc_array<float>(hp.vocab_size);
        if (!probs) {
            out_target = static_cast<uint32_t>(std::max_element(row, row + hp.vocab_size) - row);
            return out_target == draft_id;
        }
        float sum = 0.0f;
        for (uint32_t v = 0; v < hp.vocab_size; ++v) {
            probs[v] = std::exp((row[v] - max_l) / opts.temperature);
            sum += probs[v];
        }
        const float p_draft = (draft_id < hp.vocab_size && sum > 0.0f) ? (probs[draft_id] / sum) : 0.0f;
        uint32_t x = (tok_step + static_cast<uint32_t>(opts.seed) + 1u) * 2654435761u;
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        const float u = static_cast<float>(x & 0xFFFFFFu) / static_cast<float>(0x1000000u);
        if (u < p_draft) {
            out_target = draft_id;
            return true;
        }
        // Sample residual distribution with draft_id zeroed out
        const float rem_sum = sum - ((draft_id < hp.vocab_size) ? probs[draft_id] : 0.0f);
        if (rem_sum <= 1e-7f) {
            out_target = draft_id;
            return true;
        }
        x = (x + 0x9e3779b9u) * 2246822519u;
        x ^= x >> 15;
        const float r = (static_cast<float>(x & 0xFFFFFFu) / static_cast<float>(0x1000000u)) * rem_sum;
        float acc = 0.0f;
        out_target = hp.vocab_size - 1u;
        for (uint32_t v = 0; v < hp.vocab_size; ++v) {
            if (v == draft_id) continue;
            acc += probs[v];
            if (r <= acc) { out_target = v; break; }
        }
        return false;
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

    auto t_dec0 = Clock::now();

    while (metrics.generated_tokens_total < max_new) {
        if (kv_cache_.current_len() >= kv_cache_.max_seq_len() && !maybe_evict_sliding_window(1u)) {
            break;
        }
        if (is_cancelled()) {
            reset(true);
            return PRT_ERR_CANCELLED;
        }
        if (constrained && json_fsm_.is_finished()) break;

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
                        const bool greedy_v = (opts.temperature <= 1e-5f);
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
                                    const float* row = verify_logits + size_t(i) * hp.vocab_size;
                                    matched = verify_draft_token(row, draft_ids[i], base_gen + i, target_id);
                                }
                                if (matched) {
                                    ++accepted;
                                    if (tok.is_eos(draft_ids[i])) {
                                        all_ok = false;
                                        next_after_verify = tok.eos_id();
                                        break;
                                    }
                                } else {
                                    all_ok = false;
                                    next_after_verify = target_id;
                                    break;
                                }
                            }
                            if (all_ok) {
                                next_after_verify = verify_am_ok
                                    ? verify_argmax[k_draft]
                                    : sample_logits_row(verify_logits + size_t(k_draft) * hp.vocab_size, base_gen + k_draft);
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

        // Lossless M=4 Speculative Verify fast path (Prompt-Lookup / N-gram Draft -> 4-M SDOT GEMM)
        if (use_spec) {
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

                        vst = engine_.forward_llm_embeddings(
                            verify_embeds, vm, saved_len, kv_cache_, arena_, verify_logits,
                            nullptr, nullptr, 0, nullptr, /*compute_all_logits=*/true, lfm2_snaps
                        );
                        if (vst == PRT_OK) {
                            ++metrics.model_forward_steps;
                            metrics.speculative_tokens_drafted += k_draft;

                            bool all_ok = true;
                            for (uint32_t i = 0; i < k_draft; ++i) {
                                const float* row = verify_logits + static_cast<size_t>(i) * hp.vocab_size;
                                uint32_t target_id = 0;
                                if (verify_draft_token(row, draft_ids[i], base_gen + i, target_id)) {
                                    ++accepted;
                                    if (tok.is_eos(draft_ids[i])) {
                                        all_ok = false;
                                        next_after_verify = tok.eos_id();
                                        break;
                                    }
                                } else {
                                    all_ok = false;
                                    next_after_verify = target_id;
                                    break;
                                }
                            }
                            if (all_ok) {
                                const float* bonus_row = verify_logits + static_cast<size_t>(k_draft) * hp.vocab_size;
                                next_after_verify = sample_logits_row(bonus_row, base_gen + k_draft);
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
                                        verify_embeds, accepted + 1u, saved_len, kv_cache_, arena_, nullptr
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
                        if (tok.is_eos(did)) { hit_eos = true; break; }
                        const std::string& dpiece = tok.decode_token(did);
                        out_text += dpiece;
                        ++metrics.generated_tokens_total;
                        ++metrics.speculative_tokens_accepted;
                        draft_provider_.observe_tokens(&did, 1);
                        if (callback && !callback(dpiece.c_str(), did, true, user_data)) {
                            return PRT_ERR_CANCELLED;
                        }
                    }
                    if (hit_eos || metrics.generated_tokens_total >= max_new) break;
                    if (accepted == 0) {
                        spec_backoff = hp.hybrid_qwen35 ? 2u : 1u;
                    }
                    has_pending_token = true;
                    pending_token = next_after_verify;
                    continue;
                }
            }
        }

        // If selecting `next_id` triggered a deterministic jump-ahead span (e.g. closing `"` -> `,"total":`),
        // fuse `next_id` + all jump-ahead tokens into ONE single batched micro-prefill pass!
        std::vector<uint32_t> step_batch;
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
    engine_.record_session_mem_telemetry(kv_cache_.committed_bytes(), arena_.peak_used());
    return st;
}

} // namespace pocketrt

// ── C ABI Implementation (`pocket_rt.h`) ────────────────────────────────────

struct prt_engine_s {
    pocketrt::EngineImpl impl;
};

struct prt_session_s {
    std::unique_ptr<pocketrt::SessionImpl> impl;
};

extern "C" {

const char* prt_version_string(void) {
    return "0.2.0";
}

const char* prt_status_message(prt_status_t status) {
    switch (status) {
        case PRT_OK: return "OK";
        case PRT_ERR_INVALID_ARGUMENT: return "Invalid argument";
        case PRT_ERR_IO_MMAP_FAILED: return "Failed to open or mmap GGUF model file";
        case PRT_ERR_CORRUPT_GGUF: return "Corrupt or incomplete GGUF file";
        case PRT_ERR_UNSUPPORTED_ARCH: return "Unsupported model architecture in slim build";
        case PRT_ERR_UNSUPPORTED_QUANT: return "Unsupported tensor quantization format";
        case PRT_ERR_MEMORY_BUDGET_EXCEEDED: return "Operation exceeds configured dirty RAM budget";
        case PRT_ERR_BACKEND_UNAVAILABLE: return "Requested hardware backend is unavailable";
        case PRT_ERR_SCHEMA_INVALID: return "Invalid JSON Schema or tool catalog JSON";
        case PRT_ERR_CANCELLED: return "Generation cancelled by caller callback";
        default: return "Internal runtime error";
    }
}

prt_status_t prt_probe_capabilities(prt_capabilities_t* out_caps) {
    if (!out_caps) return PRT_ERR_INVALID_ARGUMENT;
    std::memset(out_caps, 0, sizeof(*out_caps));

    out_caps->total_physical_ram_bytes = pocketrt::query_total_physical_ram_bytes();
    out_caps->recommended_tier = pocketrt::recommend_memory_tier(out_caps->total_physical_ram_bytes);
    out_caps->cpu_logical_cores = pocketrt::query_logical_cpu_cores();

#if defined(__aarch64__) || defined(_M_ARM64)
    out_caps->has_arm_neon = true;
    out_caps->has_arm_dotprod = pocketrt::has_runtime_arm_dotprod();
    out_caps->has_arm_i8mm = pocketrt::has_runtime_arm_i8mm();
#endif

#if defined(__APPLE__)
    out_caps->has_apple_metal = true;
    out_caps->has_apple_coreml_ane = true;
    size_t len = sizeof(out_caps->device_name) - 1;
    if (::sysctlbyname("machdep.cpu.brand_string", out_caps->device_name, &len, nullptr, 0) != 0 ||
        out_caps->device_name[0] == '\0') {
        len = sizeof(out_caps->device_name) - 1;
        ::sysctlbyname("hw.machine", out_caps->device_name, &len, nullptr, 0);
    }
#else
    auto vk = pocketrt::create_vulkan_backend(nullptr);
    out_caps->has_vulkan_compute = (vk != nullptr);
    auto qnn = pocketrt::create_qnn_htp_plugin_accelerator(nullptr);
    out_caps->has_qualcomm_qnn_plugin = (qnn && qnn->is_available());
#  if defined(__ANDROID__)
    char model[PROP_VALUE_MAX] = {0}, soc[PROP_VALUE_MAX] = {0};
    __system_property_get("ro.product.model", model);
    __system_property_get("ro.soc.model", soc);
    if (soc[0] == '\0') __system_property_get("ro.hardware", soc);
    if (model[0] != '\0' && soc[0] != '\0' && vk) {
        std::snprintf(out_caps->device_name, sizeof(out_caps->device_name), "%s (%s) / %s", model, soc, vk->name());
    } else if (model[0] != '\0' && soc[0] != '\0') {
        std::snprintf(out_caps->device_name, sizeof(out_caps->device_name), "%s (%s)", model, soc);
    } else if (vk) {
        std::snprintf(out_caps->device_name, sizeof(out_caps->device_name), "%s", vk->name());
    } else if (model[0] != '\0') {
        std::snprintf(out_caps->device_name, sizeof(out_caps->device_name), "%s", model);
    } else {
        std::snprintf(out_caps->device_name, sizeof(out_caps->device_name), "Android Arm64 Device");
    }
#  else
    if (vk) {
        std::snprintf(out_caps->device_name, sizeof(out_caps->device_name), "%s", vk->name());
    } else {
        std::snprintf(out_caps->device_name, sizeof(out_caps->device_name), "Linux Arm64 Host");
    }
#  endif
#endif
    return PRT_OK;
}

prt_engine_config_t prt_default_engine_config(void) {
    prt_engine_config_t cfg {};
    cfg.backend = PRT_BACKEND_AUTO;
    cfg.vision_accel = PRT_VISION_ACCEL_AUTO;
    cfg.memory_tier = PRT_MEM_TIER_AUTO;
    cfg.max_context_tokens = 0;
    cfg.max_image_slices = 0;
    cfg.num_threads = 0;
    cfg.max_dirty_ram_bytes = 0;
    cfg.coreml_vit_bundle_path = nullptr;
    cfg.qnn_plugin_lib_path = nullptr;
    cfg.enable_template_patch_cache = true;
    cfg.enable_prefix_kv_pinning = true;
    cfg.mmproj_gguf_path = nullptr;
    cfg.kv_quant = PRT_KV_QUANT_AUTO;
    cfg.sliding_window_sink_tokens = 0;
    return cfg;
}

prt_generation_options_t prt_default_generation_options(void) {
    prt_generation_options_t opts {};
    opts.max_new_tokens = 256;
    opts.temperature = 0.0f;
    opts.seed = 42;
    opts.json_schema = nullptr;
    opts.enable_jump_ahead_fsm = true;
    opts.enable_speculative_decode = true;
    opts.speculative_draft_tokens = 0; // auto: K=1 for Qwen4 single-layer MTP, K=3 for N-gram Prompt-Lookup
    opts.continue_conversation = false;
    return opts;
}

prt_status_t prt_engine_create(
    const char* gguf_model_path,
    const prt_engine_config_t* config,
    prt_engine_t** out_engine
) {
    if (!gguf_model_path || !out_engine) return PRT_ERR_INVALID_ARGUMENT;
    *out_engine = nullptr;

    prt_engine_config_t cfg = config ? *config : prt_default_engine_config();
    auto holder = std::make_unique<prt_engine_s>();
    prt_status_t st = holder->impl.init(gguf_model_path, cfg);
    if (st != PRT_OK) return st;

    *out_engine = holder.release();
    return PRT_OK;
}

void prt_engine_destroy(prt_engine_t* engine) {
    delete engine;
}

prt_model_family_t prt_engine_model_family(const prt_engine_t* engine) {
    return engine ? engine->impl.hparams().family : PRT_FAMILY_UNKNOWN;
}

prt_backend_type_t prt_engine_active_backend(const prt_engine_t* engine) {
    return engine ? engine->impl.backend().type() : PRT_BACKEND_CPU_REF;
}

uint64_t prt_engine_weight_bytes(const prt_engine_t* engine) {
    return engine ? engine->impl.weight_bytes() : 0;
}

prt_status_t prt_engine_get_memory_stats(
    const prt_engine_t* engine,
    prt_memory_stats_t* out_stats
) {
    if (!engine || !out_stats) return PRT_ERR_INVALID_ARGUMENT;
    std::memset(out_stats, 0, sizeof(*out_stats));
    out_stats->mmap_clean_weight_bytes = engine->impl.total_mmap_weight_bytes();
    out_stats->kv_cache_allocated_bytes = engine->impl.last_kv_committed_bytes();
    out_stats->arena_peak_used_bytes = engine->impl.last_arena_peak_bytes();
    out_stats->os_phys_footprint_bytes = pocketrt::query_os_phys_footprint_bytes();
    out_stats->budget_limit_bytes = engine->impl.memory_policy().max_dirty_ram_bytes;
    out_stats->decode_heap_alloc_count = pocketrt::DecodeAllocationTracker::violation_count();
    return PRT_OK;
}

void prt_engine_notify_app_foreground(prt_engine_t* engine, bool is_foreground) {
    if (engine) engine->impl.notify_app_foreground(is_foreground);
}

prt_status_t prt_session_create(prt_engine_t* engine, prt_session_t** out_session) {
    if (!engine || !out_session) return PRT_ERR_INVALID_ARGUMENT;
    *out_session = nullptr;

    auto s = std::make_unique<prt_session_s>();
    s->impl = std::make_unique<pocketrt::SessionImpl>(engine->impl);
    prt_status_t st = s->impl->init();
    if (st != PRT_OK) return st;

    *out_session = s.release();
    return PRT_OK;
}

void prt_session_reset(prt_session_t* session, bool keep_pinned_prefix) {
    if (session && session->impl) session->impl->reset(keep_pinned_prefix);
}

void prt_session_destroy(prt_session_t* session) {
    delete session;
}

void prt_session_cancel(prt_session_t* session) {
    if (session && session->impl) session->impl->cancel();
}

void prt_session_clear_cancel(prt_session_t* session) {
    if (session && session->impl) session->impl->clear_cancel();
}

uint32_t prt_session_max_context_tokens(const prt_session_t* session) {
    return (session && session->impl) ? session->impl->kv_cache().max_seq_len() : 0u;
}

uint32_t prt_session_current_context_tokens(const prt_session_t* session) {
    return (session && session->impl) ? session->impl->kv_cache().current_len() : 0u;
}

prt_kv_quant_t prt_session_kv_quant(const prt_session_t* session) {
    return (session && session->impl) ? session->impl->kv_cache().kv_quant() : PRT_KV_QUANT_Q8_0;
}

void prt_session_trim_unused_kv(prt_session_t* session) {
    if (session && session->impl) session->impl->trim_unused_kv();
}

prt_status_t prt_session_pin_system_prefix(
    prt_session_t* session,
    const char* system_prompt_utf8
) {
    if (!session || !session->impl) return PRT_ERR_INVALID_ARGUMENT;
    return session->impl->pin_system_prefix(system_prompt_utf8);
}

prt_status_t prt_session_save_kv_snapshot(
    const prt_session_t* session,
    const char* snapshot_path
) {
    if (!session || !session->impl) return PRT_ERR_INVALID_ARGUMENT;
    return session->impl->save_kv_snapshot(snapshot_path);
}

prt_status_t prt_session_load_kv_snapshot(
    prt_session_t* session,
    const char* snapshot_path
) {
    if (!session || !session->impl) return PRT_ERR_INVALID_ARGUMENT;
    return session->impl->load_kv_snapshot(snapshot_path);
}

static prt_status_t copy_output_string(
    const std::string& src,
    char* dst,
    size_t cap,
    size_t* out_len
) {
    if (out_len) *out_len = src.size();
    if (dst && cap > 0) {
        const size_t n = std::min(src.size(), cap - 1);
        std::memcpy(dst, src.data(), n);
        dst[n] = '\0';
    }
    return PRT_OK;
}

prt_status_t prt_session_generate(
    prt_session_t* session,
    const char* prompt_utf8,
    const prt_image_view_t* optional_image,
    const prt_generation_options_t* options,
    prt_token_callback_fn callback,
    void* callback_user_data,
    char* out_text_buf,
    size_t out_text_buf_cap,
    size_t* out_text_len,
    prt_perf_metrics_t* out_metrics
) {
    if (!session || !session->impl) return PRT_ERR_INVALID_ARGUMENT;
    prt_generation_options_t opts = options ? *options : prt_default_generation_options();
    prt_perf_metrics_t m {};
    std::string result;
    prt_status_t st = session->impl->generate(
        prompt_utf8, optional_image, opts, false, callback, callback_user_data, result, m
    );
    if (out_metrics) *out_metrics = m;
    if (st != PRT_OK) return st;
    return copy_output_string(result, out_text_buf, out_text_buf_cap, out_text_len);
}

prt_status_t prt_extract_json(
    prt_session_t* session,
    const prt_image_view_t* image,
    const char* instruction_utf8,
    const char* json_schema_utf8,
    char* out_json_buf,
    size_t out_json_buf_cap,
    size_t* out_json_len,
    prt_perf_metrics_t* out_metrics
) {
    if (!session || !session->impl || !json_schema_utf8) return PRT_ERR_INVALID_ARGUMENT;
    prt_generation_options_t opts = prt_default_generation_options();
    opts.json_schema = json_schema_utf8;
    opts.enable_jump_ahead_fsm = true;
    opts.temperature = 0.0f;

    prt_perf_metrics_t m {};
    std::string result;
    prt_status_t st = session->impl->generate(
        instruction_utf8 ? instruction_utf8 : "Extract structured JSON.",
        image, opts, false, nullptr, nullptr, result, m
    );
    if (out_metrics) *out_metrics = m;
    if (st != PRT_OK) return st;
    return copy_output_string(result, out_json_buf, out_json_buf_cap, out_json_len);
}

prt_status_t prt_route_tool_call(
    prt_session_t* session,
    const char* user_query_utf8,
    const prt_image_view_t* optional_image,
    const char* tools_json_utf8,
    char* out_tool_call_json_buf,
    size_t out_tool_call_json_cap,
    size_t* out_tool_call_len,
    prt_perf_metrics_t* out_metrics
) {
    if (!session || !session->impl || !user_query_utf8 || !tools_json_utf8) {
        return PRT_ERR_INVALID_ARGUMENT;
    }
    prt_generation_options_t opts = prt_default_generation_options();
    opts.json_schema = tools_json_utf8;
    opts.enable_jump_ahead_fsm = true;
    opts.temperature = 0.0f;

    prt_perf_metrics_t m {};
    std::string result;
    prt_status_t st = session->impl->generate(
        user_query_utf8, optional_image, opts, true, nullptr, nullptr, result, m
    );
    if (out_metrics) *out_metrics = m;
    if (st != PRT_OK) return st;
    return copy_output_string(result, out_tool_call_json_buf, out_tool_call_json_cap, out_tool_call_len);
}

// Asynchronous Dual-Queue NPU/Vision + GPU/LLM Overlapped Batch Pipeline:
// Producer thread encodes image N+1 while Consumer thread runs Jump-Ahead JSON LLM decode on image N.
prt_status_t prt_extract_json_batch_pipelined(
    prt_engine_t* engine,
    const prt_image_view_t* images,
    size_t num_images,
    const char* instruction_utf8,
    const char* json_schema_utf8,
    prt_batch_item_callback_fn item_callback,
    void* user_data,
    prt_perf_metrics_t* out_aggregate_metrics
) {
    if (!engine || (!images && num_images > 0) || !json_schema_utf8) {
        return PRT_ERR_INVALID_ARGUMENT;
    }
    if (out_aggregate_metrics) std::memset(out_aggregate_metrics, 0, sizeof(*out_aggregate_metrics));
    if (num_images == 0) return PRT_OK;

    pocketrt::SessionImpl llm_session(engine->impl);
    prt_status_t sst = llm_session.init();
    if (sst != PRT_OK) return sst;

    if (instruction_utf8 && instruction_utf8[0] != '\0') {
        llm_session.pin_system_prefix(instruction_utf8);
    }

    pocketrt::StaticArena producer_vision_arena;
    if (!producer_vision_arena.init(engine->impl.recommended_session_arena_bytes(64))) {
        return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
    }

    struct EncodedItem {
        size_t index = 0;
        prt_status_t status = PRT_OK;
        std::vector<float> visual_embeds;
        pocketrt::VisualCanvasInfo canvas;
        uint32_t num_visual_tokens = 0;
        uint32_t patches_total = 0;
        uint32_t patches_cached = 0;
        double preprocess_ms = 0.0;
        double encode_ms = 0.0;
    };

    std::mutex q_mu;
    std::condition_variable cv_not_empty;
    std::condition_variable cv_not_full;
    std::queue<EncodedItem> ready_q;
    constexpr size_t kMaxInFlight = 2; // Bounded 2-slot double-buffer keeps RAM strictly within 4GB budget!
    bool producer_done = false;

    auto t_wall0 = pocketrt::Clock::now();

    std::thread vision_producer([&]() {
        for (size_t i = 0; i < num_images; ++i) {
            EncodedItem item;
            item.index = i;
            producer_vision_arena.reset();
            item.status = engine->impl.encode_image(
                images[i],
                producer_vision_arena,
                item.visual_embeds,
                item.num_visual_tokens,
                item.patches_total,
                item.patches_cached,
                item.preprocess_ms,
                item.encode_ms,
                &item.canvas
            );

            std::unique_lock<std::mutex> lk(q_mu);
            cv_not_full.wait(lk, [&]() { return ready_q.size() < kMaxInFlight; });
            ready_q.push(std::move(item));
            lk.unlock();
            cv_not_empty.notify_one();
        }
        std::lock_guard<std::mutex> lk(q_mu);
        producer_done = true;
        cv_not_empty.notify_all();
    });

    prt_generation_options_t opts = prt_default_generation_options();
    opts.json_schema = json_schema_utf8;
    opts.enable_jump_ahead_fsm = true;
    opts.temperature = 0.0f;

    prt_perf_metrics_t agg {};
    prt_status_t first_err = PRT_OK;

    while (true) {
        EncodedItem item;
        {
            std::unique_lock<std::mutex> lk(q_mu);
            cv_not_empty.wait(lk, [&]() { return !ready_q.empty() || producer_done; });
            if (ready_q.empty() && producer_done) break;
            item = std::move(ready_q.front());
            ready_q.pop();
        }
        cv_not_full.notify_one();

        prt_perf_metrics_t im {};
        im.vision_preprocess_ms = item.preprocess_ms;
        im.vision_encode_ms = item.encode_ms;
        im.visual_patches_total = item.patches_total;
        im.visual_patches_cached = item.patches_cached;

        std::string json_out;
        prt_status_t st = item.status;
        if (st == PRT_OK) {
            st = llm_session.generate_with_preencoded_vision(
                "",
                item.num_visual_tokens > 0 ? item.visual_embeds.data() : nullptr,
                item.num_visual_tokens,
                opts,
                false,
                nullptr,
                nullptr,
                json_out,
                im,
                (item.canvas.projector != pocketrt::VisionProjectorType::None || item.canvas.is_minicpmv47_canvas) ? &item.canvas : nullptr
            );
        }
        if (st != PRT_OK && first_err == PRT_OK) first_err = st;

        agg.vision_preprocess_ms += im.vision_preprocess_ms;
        agg.vision_encode_ms += im.vision_encode_ms;
        agg.prefill_ms += im.prefill_ms;
        agg.decode_ms += im.decode_ms;
        agg.visual_tokens += im.visual_tokens;
        agg.visual_patches_total += im.visual_patches_total;
        agg.visual_patches_cached += im.visual_patches_cached;
        agg.generated_tokens_total += im.generated_tokens_total;
        agg.jump_ahead_tokens_fast += im.jump_ahead_tokens_fast;
        agg.model_forward_steps += im.model_forward_steps;

        if (item_callback) {
            item_callback(item.index, st, json_out.c_str(), &im, user_data);
        }
    }

    vision_producer.join();
    auto t_wall1 = pocketrt::Clock::now();
    const double wall_s = std::max(1e-6, pocketrt::elapsed_ms(t_wall0, t_wall1) / 1000.0);
    agg.effective_tokens_per_sec = static_cast<double>(agg.generated_tokens_total) / wall_s;
    agg.single_step_tokens_per_sec = static_cast<double>(agg.model_forward_steps) / wall_s;

    if (out_aggregate_metrics) *out_aggregate_metrics = agg;
    return first_err;
}

} // extern "C"
