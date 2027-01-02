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
    const uint32_t rdims = std::min<uint32_t>(rope_dims ? rope_dims : head_dim, 256u);
    const uint32_t half_rot = std::min<uint32_t>(rdims / 2u, 128u);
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

    // Enable Flash-Streaming MoE (async lock-free LES cross-layer lookahead + global unpartitioned LRU)
    // when MoE mmap exceeds 55% of physical RAM or strict/balanced low-RAM tiers load a multi-GB MoE GGUF.
    const uint64_t phys_ram_all = query_total_physical_ram_bytes();
    const bool tight_tier_moe =
        (mem_policy_.tier == PRT_MEM_TIER_4GB_STRICT   && gguf_.mmap_size() > 1600ULL * 1024ULL * 1024ULL) ||
        (mem_policy_.tier == PRT_MEM_TIER_6GB_BALANCED && gguf_.mmap_size() > 2800ULL * 1024ULL * 1024ULL);
    const bool want_flash_moe = hp_.is_moe &&
        (gguf_.mmap_size() > (phys_ram_all * 55ULL) / 100ULL || tight_tier_moe);
    if (want_flash_moe) {
        configure_moe_flash_streaming(true, 0u);
    }

    // Optional external vision mmproj GGUF (e.g. openbmb/MiniCPM-V-4.7-1B mmproj-model-f16.gguf)
    if (cfg.mmproj_gguf_path && cfg.mmproj_gguf_path[0] != '\0') {
        st = mmproj_gguf_.open_mmap(cfg.mmproj_gguf_path);
        if (st != PRT_OK) return st;
        st = bind_external_mmproj();
        if (st != PRT_OK) return st;
    }

    // Always instantiate Clean-room Arm64 NEON Arm64/SIMD CPU fallback first
    cpu_fallback_ = create_arm_neon_cpu_backend(cfg.num_threads);

    switch (cfg.backend) {
        case PRT_BACKEND_CPU_REF:
            backend_ = create_cpu_ref_backend();
            break;
        case PRT_BACKEND_ARM_NEON:
            backend_ = create_arm_neon_cpu_backend(cfg.num_threads);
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
                backend_ = create_arm_neon_cpu_backend(cfg.num_threads);
            }
            break;
    }

    // Optional Qualcomm QNN Hexagon HTP LLM & Sparse MoE Offload Decorator (`libpocketrt_qnn.so` v2 ABI):
    // Activated when `cfg.qnn_plugin_lib_path` is supplied (or automatically probed on Android in AUTO/CPU mode).
    if (backend_ && cfg.backend != PRT_BACKEND_CPU_REF &&
        backend_->type() != PRT_BACKEND_METAL) {
        const bool probe_qnn_llm = (cfg.qnn_plugin_lib_path != nullptr && cfg.qnn_plugin_lib_path[0] != '\0')
#if defined(__ANDROID__)
            || (cfg.backend == PRT_BACKEND_AUTO || cfg.backend == PRT_BACKEND_ARM_NEON)
#endif
        ;
        if (probe_qnn_llm && backend_->type() == PRT_BACKEND_ARM_NEON) {
            backend_ = maybe_wrap_qnn_htp_llm_backend(std::move(backend_), cfg.qnn_plugin_lib_path);
        }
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
        const uint32_t kv_layers = hp_.has_lastkv
            ? (1u + (hp_.has_mtp ? 1u : 0u))
            : (hp_.gemma4_kv_owned_layers > 0u ? hp_.gemma4_kv_owned_layers
            : ((hp_.hybrid_qwen35 || hp_.hybrid_lfm2) ? std::max(1u, hp_.n_attn_layers) : hp_.n_layers));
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

        if (cfg.kv_quant == PRT_KV_QUANT_TURBO3_2ZONE) {
            resolved_kv_quant_ = PRT_KV_QUANT_TURBO3_2ZONE;
        } else if (cfg.kv_quant == PRT_KV_QUANT_K8V3) {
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

        const bool is_any_t3 = (resolved_kv_quant_ == PRT_KV_QUANT_TURBO3 ||
                                resolved_kv_quant_ == PRT_KV_QUANT_TURBO3_2ZONE);
        size_t aux_ring_bytes = (resolved_kv_quant_ == PRT_KV_QUANT_TURBO3_2ZONE) ? (24ULL * 1024ULL * 1024ULL) : 0ULL;
        if (hp_.has_lastkv && hp_.lastkv_num_consumers > 0) {
            const size_t cons_slots = static_cast<size_t>(hp_.lastkv_sink_tokens) +
                                      3ULL * hp_.lastkv_chunk_size + 256ULL;
            aux_ring_bytes += static_cast<size_t>(hp_.lastkv_num_consumers) * cons_slots *
                              hp_.n_kv_heads * hp_.head_dim * sizeof(uint16_t) * 2ULL;
        }
        const size_t eff_kv_budget = (aux_ring_bytes > 0 && kv_budget > aux_ring_bytes + 8ULL * 1024ULL * 1024ULL)
            ? (kv_budget - aux_ring_bytes)
            : (aux_ring_bytes > 0 ? kv_budget / 2ULL : kv_budget);
        const size_t bytes_per_tok = std::max<size_t>(1ULL,
            (resolved_kv_quant_ == PRT_KV_QUANT_K8V3) ? k8v3_bytes_per_tok :
            is_any_t3                                 ? t3_bytes_per_tok :
            (resolved_kv_quant_ == PRT_KV_QUANT_Q4_0) ? q4_bytes_per_tok : q8_bytes_per_tok);

        if (cfg.max_context_tokens > 0) {
            resolved_max_context_tokens_ = cfg.max_context_tokens;
        } else if (hp_.n_ctx_train == 0) {
            // Synthetic test fixture without GGUF context_length: keep compact tier default.
            uint32_t ctx = mem_policy_.default_context_tokens;
            if (bytes_per_tok * ctx > eff_kv_budget && ctx > 1024u) {
                ctx = std::max<uint32_t>(1024u, static_cast<uint32_t>(eff_kv_budget / bytes_per_tok));
            }
            resolved_max_context_tokens_ = ctx;
        } else {
            uint32_t tier_cap = 32768u;
            if (mem_policy_.tier == PRT_MEM_TIER_4GB_STRICT) {
                tier_cap = is_any_t3 ? 131072u
                         : (resolved_kv_quant_ == PRT_KV_QUANT_Q4_0) ? 65536u : 32768u;
            } else if (mem_policy_.tier == PRT_MEM_TIER_6GB_BALANCED) {
                tier_cap = (resolved_kv_quant_ == PRT_KV_QUANT_Q8_0) ? 65536u : 131072u;
            } else {
                tier_cap = 131072u;
            }
            const uint32_t hard_cap = std::min<uint32_t>(tier_cap, hp_.n_ctx_train);
            const uint32_t max_fit = static_cast<uint32_t>(std::min<size_t>(hard_cap, eff_kv_budget / bytes_per_tok));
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
    //   keep Vulkan for fused 1.24ms GPU image preprocessing while executing LLM/VLM on zero-copy mmap Arm64-NEON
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
    const bool enable_vulkan_graph = (!hp_.is_gemma4 &&
                                      cfg.sliding_window_sink_tokens == 0 &&
                                      backend_->type() == PRT_BACKEND_VULKAN &&
                                      prefer_vk_graph &&
                                      has_out_norm && output_weight_ && !llm_layers_.empty());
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
            gl[l].post_ffn_norm  = ref(lw.post_ffn_norm);
            gl[l].rope_theta     = lw.rope_theta;
            gl[l].sliding_window = lw.sliding_window;
            gl[l].head_dim       = lw.head_dim;
            gl[l].ffn_dim        = lw.ffn_dim;
            gl[l].rope_dims      = lw.rope_dims;
            gl[l].kv_source_slot = lw.kv_source_slot;
            gl[l].ple_inp_gate       = ref(lw.ple_inp_gate);
            gl[l].ple_proj           = ref(lw.ple_proj);
            gl[l].ple_post_norm      = ref(lw.ple_post_norm);
            gl[l].layer_output_scale = ref(lw.layer_output_scale);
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
            gl[l].moe_expert_stride  = lw.moe_expert_stride;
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
            gl[l].lkv_consumer_slot = (hp_.has_lastkv && l < hp_.lastkv_consumer_slot.size())
                ? hp_.lastkv_consumer_slot[l] : -1;
            gl[l].lkv_xhdual     = lw.lkv_xhdual;
            gl[l].lkv_mk_rope_a  = ref(lw.lkv_mk_rope_a);
            gl[l].lkv_mk_rope_b  = ref(lw.lkv_mk_rope_b);
            gl[l].lkv_mk_nope    = ref(lw.lkv_mk_nope);
            gl[l].lkv_mv         = ref(lw.lkv_mv);
            gl[l].lkv_dynq_w1    = ref(lw.lkv_dynq_w1);
            gl[l].lkv_dynq_w2    = ref(lw.lkv_dynq_w2);
            gl[l].lkv_dynq_w3    = ref(lw.lkv_dynq_w3);
            gl[l].lkv_dyno_w1    = ref(lw.lkv_dyno_w1);
            gl[l].lkv_dyno_wq    = ref(lw.lkv_dyno_wq);
            gl[l].lkv_dyno_w2    = ref(lw.lkv_dyno_w2);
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
        gd.attn_scale_override= hp_.attn_scale_override;
        gd.attn_temp_scale    = hp_.attn_temp_scale;
        gd.final_logit_softcap= hp_.final_logit_softcap;
        gd.ffn_gelu           = hp_.ffn_gelu;
        gd.hybrid_qwen35      = hp_.hybrid_qwen35;
        gd.hybrid_lfm2        = hp_.hybrid_lfm2;
        gd.is_moe             = hp_.is_moe;
        gd.is_qwen4           = hp_.is_qwen4;
        gd.is_gemma4          = hp_.is_gemma4;
        gd.gemma4_ple_dim     = hp_.gemma4_ple_dim;
        gd.gemma4_kv_owned_layers = hp_.gemma4_kv_owned_layers;
        if (gemma4_ple_model_proj_) gd.gemma4_ple_model_proj = {gemma4_ple_model_proj_->type, gemma4_ple_model_proj_->data};
        if (gemma4_ple_proj_norm_)  gd.gemma4_ple_proj_norm  = {gemma4_ple_proj_norm_->type, gemma4_ple_proj_norm_->data};
        if (gemma4_rope_freqs_)     gd.gemma4_rope_freqs     = {gemma4_rope_freqs_->type, gemma4_rope_freqs_->data};
        gd.has_lastkv         = hp_.has_lastkv;
        gd.lastkv_donor_slot  = hp_.lastkv_donor_slot;
        gd.lastkv_rotary_dim  = hp_.lastkv_rotary_dim;
        gd.lastkv_dyn_rank    = hp_.lastkv_dyn_rank;
        gd.lastkv_chunk_size  = hp_.lastkv_chunk_size;
        gd.lastkv_sink_tokens = hp_.lastkv_sink_tokens;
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
            gd.mtp_layer.moe_expert_stride   = ml.moe_expert_stride;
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

        const uint32_t max_chunk = recommended_prefill_chunk_limit();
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

void EngineImpl::register_session_kv(QuantizedKVCache* kv) noexcept {
    if (!kv) return;
    std::lock_guard<std::mutex> lk(sessions_mu_);
    active_session_kvs_.push_back(kv);
}

void EngineImpl::unregister_session_kv(QuantizedKVCache* kv) noexcept {
    if (!kv) return;
    std::lock_guard<std::mutex> lk(sessions_mu_);
    active_session_kvs_.erase(
        std::remove(active_session_kvs_.begin(), active_session_kvs_.end(), kv),
        active_session_kvs_.end()
    );
}

void EngineImpl::notify_app_foreground(bool fg) noexcept {
    const bool prev = is_foreground_.exchange(fg, std::memory_order_relaxed);
    if (backend_) backend_->set_app_foreground(fg);
    if (!fg) {
        std::lock_guard<std::mutex> lk(sessions_mu_);
        for (QuantizedKVCache* kv : active_session_kvs_) {
            if (kv) kv->trim_unused_pages();
        }
    } else if (!prev) {
        // mzCache-style async warm-up on foreground resume: fault back active KV & hot dense weights
        // before the user finishes typing their next prompt (skipped on giant flash-streamed MoE!).
#if (defined(__APPLE__) || defined(__linux__) || defined(__ANDROID__)) && defined(MADV_WILLNEED)
        if (!hp_.is_moe && gguf_.is_open() && gguf_.tensor_data_base() && gguf_.tensor_data_bytes() > 0) {
            const size_t cap = (mem_policy_.tier == PRT_MEM_TIER_4GB_STRICT)
                ? (512ULL * 1024ULL * 1024ULL)
                : (2560ULL * 1024ULL * 1024ULL);
            const size_t warm_bytes = std::min(gguf_.tensor_data_bytes(), cap);
            ::madvise(const_cast<void*>(gguf_.tensor_data_base()), warm_bytes, MADV_WILLNEED);
        }
#endif
        std::lock_guard<std::mutex> lk(sessions_mu_);
        for (QuantizedKVCache* kv : active_session_kvs_) {
            if (kv) kv->prefetch_active_pages();
        }
    }
}


uint32_t EngineImpl::recommended_prefill_chunk_limit() const noexcept {
    // Keep 4GB mobile strict tier & large-PLE Gemma-4 at 128 to protect Jetsam phys_footprint;
    // scale 8GB+ / desktop Apple Silicon dense/hybrid models up to 512 to halve long-prefill submits!
    if (hp_.gemma4_ple_dim > 0u || mem_policy_.tier == PRT_MEM_TIER_4GB_STRICT) {
        return 128u;
    }
    uint32_t chunk = (mem_policy_.tier == PRT_MEM_TIER_8GB_PRO &&
                      !hp_.is_qwen4 && !hp_.is_moe &&
                      query_total_physical_ram_bytes() >= (8ULL * 1024ULL * 1024ULL * 1024ULL))
        ? 512u
        : 256u;
    while (chunk > 128u && recommended_session_arena_bytes(chunk) > (mem_policy_.max_dirty_ram_bytes / 4ULL)) {
        chunk /= 2u;
    }
    return chunk;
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
    if (hp_.is_gemma4 && hp_.gemma4_ple_dim > 0) {
        per_tok_floats += static_cast<size_t>(hp_.n_layers) * hp_.gemma4_ple_dim * 2ULL +
                          static_cast<size_t>(hp_.gemma4_ple_dim) * 2ULL + q_dim * 4ULL + 128ULL;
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
                       + static_cast<size_t>(hp_.vocab_size) * sizeof(float) * 8
                       + static_cast<size_t>(resolved_max_context_tokens_) * sizeof(float) * 2ULL
                       + (hp_.is_qwen4 ? (12ULL * static_cast<size_t>(hp_.hc_mult) * h * sizeof(float)) : 0ULL)
                       + (hp_.is_moe ? (32ULL * (static_cast<size_t>(hp_.n_experts_used + 2u) * h +
                                                 3ULL * static_cast<size_t>(hp_.expert_ffn_dim)) * sizeof(float)) : 0ULL)
                       + 6 * 1024 * 1024; // includes 4 MB AMX strip-dequant tile + M=4 verify logits + SampleCand + 128K attn score scratch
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
    float* ple_step0_snap_buf,
    float* out_normed_hidden
) {
    if (out_argmax_computed) *out_argmax_computed = false;
    if (batch_m == 0) return PRT_ERR_INVALID_ARGUMENT;
    if (start_pos + batch_m > kv_cache.max_seq_len()) return PRT_ERR_MEMORY_BUDGET_EXCEEDED;

    // Split-DAG Causality Guard for LastKV (`N -> 1L` Shared Donor):
    // When `batch_m > C`, auto-subchunking into causal slices `sub_m <= C` guarantees that
    // earlier consumer layers (`l < donor_layer`) only ever query Donor positions `k <= q - C < chunk_start`,
    // which `donor_layer` already computed and committed in the preceding chunk!
    const uint32_t metal_chunk_cap = (mem_policy_.tier == PRT_MEM_TIER_4GB_STRICT) ? 128u : 256u;
    const uint32_t eff_lastkv_c = hp_.has_lastkv
        ? ((backend_->type() == PRT_BACKEND_METAL)
            ? std::min<uint32_t>(hp_.lastkv_chunk_size, metal_chunk_cap)
            : hp_.lastkv_chunk_size)
        : (hp_.gemma4_ple_dim > 0u ? 128u : 0u);
    if (eff_lastkv_c > 0 && batch_m > eff_lastkv_c) {
        const uint32_t C = eff_lastkv_c;
        const uint32_t hc_dim = hp_.is_qwen4 ? (hp_.hc_mult * hp_.hidden_dim) : 0u;
        for (uint32_t off = 0; off < batch_m; off += C) {
            const uint32_t sub_m = std::min(C, batch_m - off);
            const bool is_last = (off + sub_m == batch_m);
            float* sub_logits = nullptr;
            if (out_last_logits) {
                if (compute_all_logits) sub_logits = out_last_logits + static_cast<size_t>(off) * hp_.vocab_size;
                else if (is_last)       sub_logits = out_last_logits;
            }
            const int32_t* sub_pos4d = pos_4d ? (pos_4d + static_cast<size_t>(off) * 4ULL) : nullptr;
            DeepStackBatchView sub_ds {};
            const DeepStackBatchView* sub_ds_ptr = nullptr;
            if (deepstack && deepstack->data && deepstack->count > 0) {
                const uint32_t ov_lo = std::max(off, deepstack->batch_offset);
                const uint32_t ov_hi = std::min(off + sub_m, deepstack->batch_offset + deepstack->count);
                if (ov_lo < ov_hi) {
                    sub_ds.data = deepstack->data +
                                  static_cast<size_t>(ov_lo - deepstack->batch_offset) * deepstack->n_layers * hp_.hidden_dim;
                    sub_ds.batch_offset = ov_lo - off;
                    sub_ds.count = ov_hi - ov_lo;
                    sub_ds.n_layers = deepstack->n_layers;
                    sub_ds_ptr = &sub_ds;
                }
            }
            float* sub_rec_snaps = (out_rec_step_snapshots && kv_cache.recurrent_floats() > 0)
                ? (out_rec_step_snapshots + static_cast<size_t>(off) * kv_cache.recurrent_floats()) : nullptr;
            uint32_t* sub_argmax = nullptr;
            bool* sub_argmax_ok = nullptr;
            if (out_argmax_token) {
                if (out_argmax_all_m) { sub_argmax = out_argmax_token + off; sub_argmax_ok = is_last ? out_argmax_computed : nullptr; }
                else if (is_last)     { sub_argmax = out_argmax_token;       sub_argmax_ok = out_argmax_computed; }
            }
            const uint32_t* sub_toks = batch_token_ids ? (batch_token_ids + off) : nullptr;
            float* sub_h_nextn = (out_h_nextn && hc_dim > 0) ? (out_h_nextn + static_cast<size_t>(off) * hc_dim) : nullptr;
            float* sub_norm_h = out_normed_hidden ? (out_normed_hidden + static_cast<size_t>(off) * hp_.hidden_dim) : nullptr;

            prt_status_t st = forward_llm_embeddings(
                input_embeds + static_cast<size_t>(off) * hp_.hidden_dim,
                sub_m,
                start_pos + off,
                kv_cache,
                arena,
                sub_logits,
                sub_pos4d,
                (is_last && !compute_all_logits) ? active_logit_rows : nullptr,
                (is_last && !compute_all_logits) ? num_active_logit_rows : 0u,
                sub_ds_ptr,
                compute_all_logits,
                sub_rec_snaps,
                sub_argmax,
                sub_argmax_ok,
                sub_toks,
                sub_h_nextn,
                out_argmax_all_m,
                (off == 0u) ? rec_step0_snap_buf : nullptr,
                (off == 0u) ? ple_step0_snap_buf : nullptr,
                sub_norm_h
            );
            if (st != PRT_OK) return st;
        }
        return PRT_OK;
    }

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
        } else if (hp_.is_gemma4 && hp_.gemma4_ple_dim > 0u && per_layer_tok_embd_) {
            const uint32_t ple_all = hp_.n_layers * hp_.gemma4_ple_dim;
            ple_tmp = arena.alloc_array<float>(static_cast<size_t>(batch_m) * ple_all);
            if (ple_tmp) {
                for (uint32_t m = 0; m < batch_m; ++m) {
                    const uint32_t tid = (batch_token_ids && batch_token_ids[m] < hp_.vocab_size) ? batch_token_ids[m] : 0u;
                    read_tensor_row_to_f32(*per_layer_tok_embd_, tid, ple_all, ple_tmp + static_cast<size_t>(m) * ple_all);
                }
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
        grp.out_normed_hidden      = out_normed_hidden;
        grp.rec_step0_snap_buf     = rec_step0_snap_buf;
        grp.ple_step0_snap_buf     = ple_step0_snap_buf;
        if (backend_->forward_llm_unified_graph(grp)) {
            kv_cache.advance_seq_len(start_pos + batch_m);
            if (!pos_4d) kv_cache.advance_rope_pos(batch_m);
            return PRT_OK;
        }
        if (ple_tmp && hp_.has_ple) {
            std::memcpy(kv_cache.ple_prev_tokens(), saved_ple_prev, sizeof(saved_ple_prev));
        }
    }
    if (start_pos > 0 && backend_->has_active_llm_graph_session(&kv_cache)) {
        backend_->invalidate_llm_graph(&kv_cache);
        return PRT_ERR_BACKEND_UNAVAILABLE;
    }

    if (hp_.is_qwen4) {
        return forward_qwen4_moe(
            input_embeds, batch_m, start_pos, kv_cache, arena, out_last_logits,
            pos_4d, active_logit_rows, num_active_logit_rows, compute_all_logits,
            batch_token_ids, out_h_nextn, rec_step0_snap_buf, ple_step0_snap_buf,
            out_normed_hidden
        );
    }
    if (hp_.hybrid_qwen35) {
        return forward_qwen35_hybrid(
            input_embeds, batch_m, start_pos, kv_cache, arena, out_last_logits,
            pos_4d, active_logit_rows, num_active_logit_rows, compute_all_logits,
            out_normed_hidden
        );
    }
    if (hp_.hybrid_lfm2) {
        return forward_lfm2_hybrid(
            input_embeds, batch_m, start_pos, kv_cache, arena, out_last_logits,
            active_logit_rows, num_active_logit_rows, compute_all_logits, out_rec_step_snapshots,
            out_normed_hidden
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
    const bool graph_eligible = (!hp_.is_gemma4 && !hp_.has_lastkv && !pos_4d && !deepstack && !compute_all_logits && !out_normed_hidden);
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

    const float base_attn_scale = (hp_.attn_scale_override > 0.0f)
        ? hp_.attn_scale_override
        : (1.0f / std::sqrt(static_cast<float>(hp_.head_dim)));
    const float attn_scale = (hp_.rope_yarn_attn_factor * hp_.rope_yarn_attn_factor) * base_attn_scale;

    auto linear_op = [&](const TensorView* w, const float* in, float* out, uint32_t out_d, uint32_t in_d) {
        if (batch_m == 1) {
            backend_->matvec(w->type, w->data, in, out, out_d, in_d, arena);
        } else {
            backend_->matmul(w->type, w->data, in, out, batch_m, out_d, in_d, arena);
        }
    };
    auto linear_pair_op = [&](const TensorView* wa, const TensorView* wb, const float* in,
                              float* oa, float* ob, uint32_t da, uint32_t db, uint32_t in_d) {
        if (wa->type == wb->type) {
            if (batch_m == 1) {
                backend_->matvec_pair(wa->type, wa->data, wb->data, in, oa, ob, da, db, in_d, arena);
            } else {
                backend_->matmul_pair(wa->type, wa->data, wb->data, in, oa, ob, batch_m, da, db, in_d, arena);
            }
        } else {
            linear_op(wa, in, oa, da, in_d);
            linear_op(wb, in, ob, db, in_d);
        }
    };

    // Gemma-4 Per-Layer Embeddings (PLE): precompute [batch_m, n_layers, ple_d] once before layer 0.
    // Math mirrors ggml-org/llama.cpp src/models/gemma4.cpp (MIT).
    const uint32_t g4_ple_d = (hp_.is_gemma4 && hp_.gemma4_ple_dim > 0 && per_layer_tok_embd_ &&
                               gemma4_ple_model_proj_ && gemma4_ple_proj_norm_) ? hp_.gemma4_ple_dim : 0u;
    float* g4_ple_in = nullptr;
    float* g4_ple_g  = nullptr;
    float* g4_q_pad  = nullptr;
    float* g4_k_pad  = nullptr;
    float* g4_v_pad  = nullptr;
    float* g4_o_pad  = nullptr;
    if (hp_.is_gemma4) {
        g4_q_pad = arena.alloc_array<float>(static_cast<size_t>(batch_m) * q_dim);
        g4_k_pad = arena.alloc_array<float>(static_cast<size_t>(batch_m) * kv_dim);
        g4_v_pad = arena.alloc_array<float>(static_cast<size_t>(batch_m) * kv_dim);
        g4_o_pad = arena.alloc_array<float>(static_cast<size_t>(batch_m) * q_dim);
        if (!g4_q_pad || !g4_k_pad || !g4_v_pad || !g4_o_pad) return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
    }
    if (g4_ple_d > 0u) {
        const uint32_t ple_all = hp_.n_layers * g4_ple_d;
        g4_ple_in = arena.alloc_array<float>(static_cast<size_t>(batch_m) * ple_all);
        float* g4_ple_proj = arena.alloc_array<float>(static_cast<size_t>(batch_m) * ple_all);
        g4_ple_g = arena.alloc_array<float>(static_cast<size_t>(batch_m) * g4_ple_d);
        if (!g4_ple_in || !g4_ple_proj || !g4_ple_g) return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
        linear_op(gemma4_ple_model_proj_, x, g4_ple_proj, ple_all, h);
        const float tok_sc = std::sqrt(static_cast<float>(g4_ple_d)) * 0.7071067811865475244f;
        const float prj_sc = 0.7071067811865475244f;
        const float prj_eps = hp_.rms_eps * static_cast<float>(h);
        const float* pnw = static_cast<const float*>(gemma4_ple_proj_norm_->data);
        for (uint32_t m = 0; m < batch_m; ++m) {
            const uint32_t tid = (batch_token_ids && batch_token_ids[m] < hp_.vocab_size) ? batch_token_ids[m] : 0u;
            float* dst_tok = g4_ple_in + static_cast<size_t>(m) * ple_all;
            read_tensor_row_to_f32(*per_layer_tok_embd_, tid, ple_all, dst_tok);
            const float* prj_tok = g4_ple_proj + static_cast<size_t>(m) * ple_all;
            for (uint32_t ll = 0; ll < hp_.n_layers; ++ll) {
                float* dt = dst_tok + static_cast<size_t>(ll) * g4_ple_d;
                const float* pt = prj_tok + static_cast<size_t>(ll) * g4_ple_d;
                float ss = 0.0f;
                for (uint32_t d = 0; d < g4_ple_d; ++d) ss += pt[d] * pt[d];
                const float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(g4_ple_d) + prj_eps);
                for (uint32_t d = 0; d < g4_ple_d; ++d) {
                    dt[d] = dt[d] * tok_sc + pt[d] * inv_rms * pnw[d] * prj_sc;
                }
            }
        }
    }

    for (uint32_t l = 0; l < hp_.n_layers; ++l) {
        const auto& lw = llm_layers_[l];
        const uint32_t l_hd     = lw.head_dim ? lw.head_dim : hp_.head_dim;
        const uint32_t l_q_dim  = hp_.n_heads * l_hd;
        const uint32_t l_kv_dim = hp_.n_kv_heads * l_hd;
        const uint32_t l_ffn    = lw.ffn_dim ? lw.ffn_dim : ffn;
        const uint32_t l_rdims  = lw.rope_dims ? lw.rope_dims : hp_.rope_dims;
        const bool share_kv     = (lw.kv_source_slot >= 0);

        backend_->rmsnorm(x, static_cast<const float*>(lw.attn_norm->data), x_norm, batch_m, h, hp_.rms_eps);
        linear_op(lw.wq, x_norm, q_buf, l_q_dim, h);
        if (!share_kv) {
            linear_pair_op(lw.wk, lw.wv, x_norm, k_buf, v_buf, l_kv_dim, l_kv_dim, h);
        }

        // Optional Qwen2/Qwen2.5 QKV biases
        if (lw.bq && lw.bq->type == TensorType::F32) {
            const auto* b = static_cast<const float*>(lw.bq->data);
            for (uint32_t m = 0; m < batch_m; ++m) vec_add_scaled_inplace(q_buf + size_t(m) * l_q_dim, b, 1.0f, l_q_dim);
        }
        if (!share_kv && lw.bk && lw.bk->type == TensorType::F32) {
            const auto* b = static_cast<const float*>(lw.bk->data);
            for (uint32_t m = 0; m < batch_m; ++m) vec_add_scaled_inplace(k_buf + size_t(m) * l_kv_dim, b, 1.0f, l_kv_dim);
        }
        if (!share_kv && lw.bv && lw.bv->type == TensorType::F32) {
            const auto* b = static_cast<const float*>(lw.bv->data);
            for (uint32_t m = 0; m < batch_m; ++m) vec_add_scaled_inplace(v_buf + size_t(m) * l_kv_dim, b, 1.0f, l_kv_dim);
        }

        // Optional Qwen3 / Gemma-3/4 per-head QK RMSNorm (and scale-free V RMSNorm on Gemma-4)
        if (lw.q_norm && lw.q_norm->type == TensorType::F32) {
            backend_->rmsnorm(q_buf, static_cast<const float*>(lw.q_norm->data), q_buf, batch_m * hp_.n_heads, l_hd, hp_.rms_eps);
        }
        if (!share_kv && lw.k_norm && lw.k_norm->type == TensorType::F32) {
            backend_->rmsnorm(k_buf, static_cast<const float*>(lw.k_norm->data), k_buf, batch_m * hp_.n_kv_heads, l_hd, hp_.rms_eps);
        }
        if (hp_.is_gemma4 && !share_kv) {
            for (uint32_t row = 0; row < batch_m * hp_.n_kv_heads; ++row) {
                float* vr = v_buf + static_cast<size_t>(row) * l_hd;
                float ss = 0.0f;
                for (uint32_t d = 0; d < l_hd; ++d) ss += vr[d] * vr[d];
                const float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(l_hd) + hp_.rms_eps);
                for (uint32_t d = 0; d < l_hd; ++d) vr[d] *= inv_rms;
            }
        }

        const float layer_theta = (lw.rope_theta > 0.0f) ? lw.rope_theta : hp_.rope_theta;
        if (hp_.is_gemma4 && l_hd == hp_.head_dim && gemma4_rope_freqs_ && gemma4_rope_freqs_->type == TensorType::F32) {
            // Gemma-4 global proportional RoPE (p-RoPE): inv_freq uses full head_dim & rope_freqs.weight
            const uint32_t half_d = l_hd / 2u;
            const float* rf = static_cast<const float*>(gemma4_rope_freqs_->data);
            const uint32_t rf_n = static_cast<uint32_t>(std::min<uint64_t>(half_d, gemma4_rope_freqs_->dims[0]));
            auto apply_g4_prope = [&](float* buf, uint32_t nh_l) {
                for (uint32_t m = 0; m < batch_m; ++m) {
                    const float pos = static_cast<float>(pos_ids[m]);
                    for (uint32_t hh = 0; hh < nh_l; ++hh) {
                        float* v = buf + (static_cast<size_t>(m) * nh_l + hh) * l_hd;
                        for (uint32_t i = 0; i < rf_n; ++i) {
                            if (rf[i] >= 1e20f) continue;
                            const float inv_f = 1.0f / (std::pow(layer_theta, static_cast<float>(2u * i) / static_cast<float>(l_hd)) * rf[i]);
                            const float ang = pos * inv_f;
                            const float c = std::cos(ang), sn = std::sin(ang);
                            const float x0 = v[i], x1 = v[i + half_d];
                            v[i]          = x0 * c - x1 * sn;
                            v[i + half_d] = x0 * sn + x1 * c;
                        }
                    }
                }
            };
            apply_g4_prope(q_buf, hp_.n_heads);
            if (!share_kv) apply_g4_prope(k_buf, hp_.n_kv_heads);
        } else if (hp_.use_imrope && pos_4d) {
            apply_interleaved_mrope(q_buf, batch_m, hp_.n_heads, l_hd, l_rdims,
                                    layer_theta, hp_.mrope_sections, pos_4d, rope_base,
                                    hp_.rope_scaling_type, hp_.rope_scaling_factor, hp_.rope_orig_ctx);
            if (!share_kv) {
                apply_interleaved_mrope(k_buf, batch_m, hp_.n_kv_heads, l_hd, l_rdims,
                                        layer_theta, hp_.mrope_sections, pos_4d, rope_base,
                                        hp_.rope_scaling_type, hp_.rope_scaling_factor, hp_.rope_orig_ctx);
            }
        } else {
            backend_->rope_inplace(q_buf, batch_m, hp_.n_heads, l_hd, pos_ids, layer_theta, hp_.rope_neox,
                                   hp_.rope_scaling_type, hp_.rope_scaling_factor, hp_.rope_orig_ctx, l_rdims);
            if (!share_kv) {
                backend_->rope_inplace(k_buf, batch_m, hp_.n_kv_heads, l_hd, pos_ids, layer_theta, hp_.rope_neox,
                                       hp_.rope_scaling_type, hp_.rope_scaling_factor, hp_.rope_orig_ctx, l_rdims);
            }
        }

        if (hp_.attn_temp_scale > 0.0f && hp_.rope_orig_ctx > 0u) {
            const float inv_orig = 1.0f / static_cast<float>(hp_.rope_orig_ctx);
            const size_t q_row_elems = static_cast<size_t>(hp_.n_heads) * l_hd;
            for (uint32_t m = 0; m < batch_m; ++m) {
                const float ts = 1.0f + hp_.attn_temp_scale * std::log(1.0f + std::floor(static_cast<float>(pos_ids[m]) * inv_orig));
                if (ts != 1.0f) {
                    float* qm = q_buf + static_cast<size_t>(m) * q_row_elems;
                    for (size_t d = 0; d < q_row_elems; ++d) qm[d] *= ts;
                }
            }
        }
        if (hp_.has_lastkv && l < hp_.lastkv_consumer_slot.size() && hp_.lastkv_consumer_slot[l] >= 0) {
            LastKVAdapterViews ad {
                lw.lkv_mk_rope_a, lw.lkv_mk_rope_b, lw.lkv_mk_nope, lw.lkv_mv,
                lw.lkv_dynq_w1, lw.lkv_dynq_w2, lw.lkv_dynq_w3,
                lw.lkv_dyno_w1, lw.lkv_dyno_wq, lw.lkv_dyno_w2,
                hp_.lastkv_rotary_dim, hp_.lastkv_dyn_rank, lw.lkv_xhdual
            };
            lastkv_consumer_gqa_attention(
                static_cast<uint32_t>(hp_.lastkv_consumer_slot[l]), hp_.lastkv_donor_slot, ad,
                q_buf, k_buf, v_buf, attn_out,
                batch_m, start_pos, hp_.n_heads, hp_.n_kv_heads, hp_.head_dim,
                attn_scale, kv_cache, arena
            );
        } else {
            const uint32_t kv_slot = share_kv ? static_cast<uint32_t>(lw.kv_source_slot)
                                              : (hp_.has_lastkv ? hp_.lastkv_donor_slot : l);
            const float* q_att = q_buf;
            const float* k_att = k_buf;
            const float* v_att = v_buf;
            float* o_att = attn_out;
            if (hp_.is_gemma4 && l_hd < hp_.head_dim) {
                const uint32_t pad = hp_.head_dim - l_hd;
                for (uint32_t row = 0; row < batch_m * hp_.n_heads; ++row) {
                    float* dst = g4_q_pad + static_cast<size_t>(row) * hp_.head_dim;
                    std::memcpy(dst, q_buf + static_cast<size_t>(row) * l_hd, l_hd * sizeof(float));
                    std::memset(dst + l_hd, 0, pad * sizeof(float));
                }
                q_att = g4_q_pad;
                o_att = g4_o_pad;
                if (!share_kv) {
                    for (uint32_t row = 0; row < batch_m * hp_.n_kv_heads; ++row) {
                        float* dk = g4_k_pad + static_cast<size_t>(row) * hp_.head_dim;
                        float* dv = g4_v_pad + static_cast<size_t>(row) * hp_.head_dim;
                        std::memcpy(dk, k_buf + static_cast<size_t>(row) * l_hd, l_hd * sizeof(float));
                        std::memset(dk + l_hd, 0, pad * sizeof(float));
                        std::memcpy(dv, v_buf + static_cast<size_t>(row) * l_hd, l_hd * sizeof(float));
                        std::memset(dv + l_hd, 0, pad * sizeof(float));
                    }
                    k_att = g4_k_pad;
                    v_att = g4_v_pad;
                }
            }
            backend_->set_attention_sliding_window(lw.sliding_window);
            backend_->set_attention_skip_kv_write(share_kv);
            backend_->gqa_attention_q8kv(
                kv_slot, q_att, k_att, v_att, o_att,
                batch_m, start_pos, hp_.n_heads, hp_.n_kv_heads, hp_.head_dim,
                attn_scale, kv_cache, arena
            );
            backend_->set_attention_skip_kv_write(false);
            backend_->set_attention_sliding_window(0u);
            if (hp_.is_gemma4 && l_hd < hp_.head_dim) {
                for (uint32_t row = 0; row < batch_m * hp_.n_heads; ++row) {
                    std::memcpy(attn_out + static_cast<size_t>(row) * l_hd,
                                g4_o_pad + static_cast<size_t>(row) * hp_.head_dim,
                                l_hd * sizeof(float));
                }
            }
        }

        linear_op(lw.wo, attn_out, proj_out, h, l_q_dim);
        if (lw.post_attn_norm && lw.post_attn_norm->type == TensorType::F32) {
            backend_->rmsnorm(proj_out, static_cast<const float*>(lw.post_attn_norm->data), proj_out, batch_m, h, hp_.rms_eps);
        }
        vec_add_scaled_inplace(x, proj_out, hp_.scale_depth_factor, static_cast<size_t>(batch_m) * h);

        backend_->rmsnorm(x, static_cast<const float*>(lw.ffn_norm->data), x_norm, batch_m, h, hp_.rms_eps);
        linear_pair_op(lw.w_gate, lw.w_up, x_norm, gate_buf, up_buf, l_ffn, l_ffn, h);
        if (hp_.ffn_gelu) {
            backend_->geglu(gate_buf, up_buf, act_buf, batch_m * l_ffn);
        } else {
            backend_->swiglu(gate_buf, up_buf, act_buf, batch_m * l_ffn);
        }
        linear_op(lw.w_down, act_buf, proj_out, h, l_ffn);
        if (lw.post_ffn_norm && lw.post_ffn_norm->type == TensorType::F32) {
            backend_->rmsnorm(proj_out, static_cast<const float*>(lw.post_ffn_norm->data), proj_out, batch_m, h, hp_.rms_eps);
        }
        vec_add_scaled_inplace(x, proj_out, hp_.scale_depth_factor, static_cast<size_t>(batch_m) * h);

        // Gemma-4 per-layer input (PLE) gated injection + per-layer output scalar
        if (g4_ple_in && g4_ple_g && lw.ple_inp_gate && lw.ple_proj && lw.ple_post_norm &&
            lw.ple_post_norm->type == TensorType::F32) {
            linear_op(lw.ple_inp_gate, x, g4_ple_g, g4_ple_d, h);
            constexpr float kSqrt2OverPi = 0.7978845608028654f;
            for (uint32_t m = 0; m < batch_m; ++m) {
                float* gm = g4_ple_g + static_cast<size_t>(m) * g4_ple_d;
                const float* pm = g4_ple_in + (static_cast<size_t>(m) * hp_.n_layers + l) * g4_ple_d;
                for (uint32_t d = 0; d < g4_ple_d; ++d) {
                    const float v = gm[d];
                    const float gel = 0.5f * v * (1.0f + std::tanh(kSqrt2OverPi * (v + 0.044715f * v * v * v)));
                    gm[d] = gel * pm[d];
                }
            }
            linear_op(lw.ple_proj, g4_ple_g, proj_out, h, g4_ple_d);
            backend_->rmsnorm(proj_out, static_cast<const float*>(lw.ple_post_norm->data), proj_out, batch_m, h, hp_.rms_eps);
            vec_add_scaled_inplace(x, proj_out, 1.0f, static_cast<size_t>(batch_m) * h);
        }
        if (lw.layer_output_scale && lw.layer_output_scale->type == TensorType::F32) {
            const float ls = *static_cast<const float*>(lw.layer_output_scale->data);
            const size_t n_el = static_cast<size_t>(batch_m) * h;
            for (size_t i = 0; i < n_el; ++i) x[i] *= ls;
        }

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

    if (out_normed_hidden) {
        backend_->rmsnorm(x, static_cast<const float*>(output_norm_->data), out_normed_hidden, batch_m, h, hp_.rms_eps);
    }

    if (out_last_logits) {
        const float softcap = hp_.final_logit_softcap;
        const float inv_softcap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
        if (compute_all_logits && batch_m > 1u) {
            backend_->rmsnorm(x, static_cast<const float*>(output_norm_->data), x_norm, batch_m, h, hp_.rms_eps);
            backend_->matmul(output_weight_->type, output_weight_->data, x_norm, out_last_logits,
                             batch_m, hp_.vocab_size, h, arena);
            if (hp_.logit_scale != 1.0f) {
                const size_t total_v = static_cast<size_t>(batch_m) * hp_.vocab_size;
                for (size_t i = 0; i < total_v; ++i) out_last_logits[i] *= hp_.logit_scale;
            }
            if (softcap > 0.0f) {
                const size_t total_v = static_cast<size_t>(batch_m) * hp_.vocab_size;
                for (size_t i = 0; i < total_v; ++i) out_last_logits[i] = softcap * std::tanh(out_last_logits[i] * inv_softcap);
            }
        } else {
            const float* last_hidden = x + static_cast<size_t>(batch_m - 1) * h;
            float* last_norm = x_norm;
            backend_->rmsnorm(last_hidden, static_cast<const float*>(output_norm_->data), last_norm, 1, h, hp_.rms_eps);
            if (active_logit_rows && num_active_logit_rows > 0 && num_active_logit_rows * 8u < hp_.vocab_size &&
                tokenizer_.vocab_size() <= hp_.vocab_size) {
                backend_->matvec_rows(output_weight_->type, output_weight_->data, last_norm, out_last_logits,
                                      active_logit_rows, num_active_logit_rows, h, arena);
                if (hp_.logit_scale != 1.0f || softcap > 0.0f) {
                    for (uint32_t k = 0; k < num_active_logit_rows; ++k) {
                        const uint32_t v = active_logit_rows[k];
                        if (v < hp_.vocab_size) {
                            float lv = out_last_logits[v] * hp_.logit_scale;
                            if (softcap > 0.0f) lv = softcap * std::tanh(lv * inv_softcap);
                            out_last_logits[v] = lv;
                        }
                    }
                }
            } else {
                backend_->matvec(output_weight_->type, output_weight_->data, last_norm, out_last_logits, hp_.vocab_size, h, arena);
                if (hp_.logit_scale != 1.0f) {
                    for (uint32_t v = 0; v < hp_.vocab_size; ++v) out_last_logits[v] *= hp_.logit_scale;
                }
                if (softcap > 0.0f) {
                    for (uint32_t v = 0; v < hp_.vocab_size; ++v) {
                        out_last_logits[v] = softcap * std::tanh(out_last_logits[v] * inv_softcap);
                    }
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
    bool compute_all_logits,
    float* out_normed_hidden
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
        if (wa->type == wb->type) {
            if (M == 1) {
                backend_->matvec_pair(wa->type, wa->data, wb->data, in, oa, ob, da, db, in_d, arena);
            } else {
                backend_->matmul_pair(wa->type, wa->data, wb->data, in, oa, ob, M, da, db, in_d, arena);
            }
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
        if (l == 0u && flash_streaming_moe_ && hp_.is_moe && lw.ffn_gate_inp) {
            // Overlap Layer 0 MoE paging with Layer 0 Attention/GDN compute!
            predict_and_submit_moe_lookahead(0u, xn, M, arena);
        }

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
            if (hp_.has_lastkv && l < hp_.lastkv_consumer_slot.size() && hp_.lastkv_consumer_slot[l] >= 0) {
                LastKVAdapterViews ad {
                    lw.lkv_mk_rope_a, lw.lkv_mk_rope_b, lw.lkv_mk_nope, lw.lkv_mv,
                    lw.lkv_dynq_w1, lw.lkv_dynq_w2, lw.lkv_dynq_w3,
                    lw.lkv_dyno_w1, lw.lkv_dyno_wq, lw.lkv_dyno_w2,
                    hp_.lastkv_rotary_dim, hp_.lastkv_dyn_rank, lw.lkv_xhdual
                };
                lastkv_consumer_gqa_attention(
                    static_cast<uint32_t>(hp_.lastkv_consumer_slot[l]), hp_.lastkv_donor_slot, ad,
                    core, kbuf, vbuf, attn_out, M, start_pos, nh, nkv, hd,
                    q35_attn_scale, kv, arena
                );
            } else {
                backend_->gqa_attention_q8kv(slot, core, kbuf, vbuf, attn_out, M, start_pos, nh, nkv, hd,
                                             q35_attn_scale, kv, arena);
            }
            backend_->mul_sigmoid_inplace(attn_out, zbuf, M * q_dim);
            linear(lw.wo, attn_out, proj, h, q_dim);
        }
        vec_add_scaled_inplace(x, proj, 1.0f, size_t(M) * h);

        backend_->rmsnorm(x, static_cast<const float*>(lw.post_attn_norm->data), xn, M, h, eps);
        if (hp_.is_moe && lw.ffn_gate_inp) {
            run_moe_ffn(static_cast<int32_t>(l), lw, xn, proj, M, arena);
        } else {
            linear_pair(lw.w_gate, lw.w_up, xn, gate_buf, up_buf, ffn, ffn, h);
            backend_->swiglu(gate_buf, up_buf, act_buf, M * ffn);
            linear(lw.w_down, act_buf, proj, h, ffn);
        }
        vec_add_scaled_inplace(x, proj, 1.0f, size_t(M) * h);
    }

    kv.advance_seq_len(start_pos + M);
    if (!pos_4d) kv.advance_rope_pos(M);

    if (out_normed_hidden) {
        backend_->rmsnorm(x, static_cast<const float*>(output_norm_->data), out_normed_hidden, M, h, eps);
    }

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
    float* out_rec_step_snapshots,
    float* out_normed_hidden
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
        if (wa->type == wb->type) {
            if (M == 1) {
                backend_->matvec_pair(wa->type, wa->data, wb->data, in, oa, ob, da, db, in_d, arena);
            } else {
                backend_->matmul_pair(wa->type, wa->data, wb->data, in, oa, ob, M, da, db, in_d, arena);
            }
        } else {
            linear(wa, in, oa, da, in_d);
            linear(wb, in, ob, db, in_d);
        }
    };

    for (uint32_t l = 0; l < hp_.n_layers; ++l) {
        const auto& lw = llm_layers_[l];
        const uint32_t slot = hp_.layer_slot[l];
        backend_->rmsnorm(x, static_cast<const float*>(lw.attn_norm->data), xn, M, h, eps);
        if (l == 0u && flash_streaming_moe_ && hp_.is_moe && lw.ffn_gate_inp) {
            // Overlap Layer 0 MoE paging with Layer 0 Attention/GDN compute!
            predict_and_submit_moe_lookahead(0u, xn, M, arena);
        }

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
            if (hp_.has_lastkv && l < hp_.lastkv_consumer_slot.size() && hp_.lastkv_consumer_slot[l] >= 0) {
                LastKVAdapterViews ad {
                    lw.lkv_mk_rope_a, lw.lkv_mk_rope_b, lw.lkv_mk_nope, lw.lkv_mv,
                    lw.lkv_dynq_w1, lw.lkv_dynq_w2, lw.lkv_dynq_w3,
                    lw.lkv_dyno_w1, lw.lkv_dyno_wq, lw.lkv_dyno_w2,
                    hp_.lastkv_rotary_dim, hp_.lastkv_dyn_rank, lw.lkv_xhdual
                };
                lastkv_consumer_gqa_attention(
                    static_cast<uint32_t>(hp_.lastkv_consumer_slot[l]), hp_.lastkv_donor_slot, ad,
                    q_buf, k_buf, v_buf, attn_out,
                    M, start_pos, nh, nkv, hd, attn_scale, kv, arena
                );
            } else {
                backend_->gqa_attention_q8kv(slot, q_buf, k_buf, v_buf, attn_out,
                                             M, start_pos, nh, nkv, hd, attn_scale, kv, arena);
            }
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

    if (out_normed_hidden) {
        backend_->rmsnorm(x, static_cast<const float*>(output_norm_->data), out_normed_hidden, M, h, eps);
    }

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


} // namespace pocketrt
