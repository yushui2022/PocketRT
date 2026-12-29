#pragma once

#include "../include/pocket_rt.h"
#include "../internal/backend_iface.hpp"
#include "gguf_loader.hpp"
#include "memory_budget.hpp"
#include "tokenizer.hpp"
#include "../structured/json_schema_fsm.hpp"
#include "../vision/image_pipeline.hpp"

#include <memory>
#include <string>
#include <vector>
#include <atomic>

namespace pocketrt {

struct VisualTileMeta {
    uint32_t tok_w = 0;         // output visual token columns for this tile
    uint32_t tok_h = 0;         // output visual token rows for this tile
    uint32_t n_suffix = 0;      // trailing separator rows appended from v.tok_embd_sep (0..3)
    uint8_t  suffix_rows[3] = {0, 0, 0}; // 0=</image>, 1=<slice>, 2=</slice>, 3=\n
};

struct VisualCanvasInfo {
    bool is_minicpmv47_canvas = false;
    uint32_t grid_x = 0;        // 0 when overview-only
    uint32_t grid_y = 0;        // 0 when overview-only
    uint32_t ref_nx = 0;        // token columns of last slice (or overview if untiled)
    uint32_t ref_ny = 0;        // token rows of last slice (or overview if untiled)
    std::vector<VisualTileMeta> tiles; // tiles[0] = overview, tiles[1..] = row-major slices
};

struct ModelHyperparams {
    prt_model_family_t family = PRT_FAMILY_UNKNOWN;
    std::string arch_name;

    // LLM Backbone
    uint32_t vocab_size = 0;
    uint32_t hidden_dim = 0;
    uint32_t ffn_dim = 0;
    uint32_t n_layers = 0;
    uint32_t n_heads = 0;
    uint32_t n_kv_heads = 0;
    uint32_t head_dim = 0;
    float rms_eps = 1e-5f;
    float rope_theta = 10000.0f;
    bool rope_neox = true;
    float scale_emb = 1.0f;
    float scale_depth_factor = 1.0f; // MiniCPM muP residual scale: scale_depth / sqrt(n_layers)
    float logit_scale = 1.0f;        // MiniCPM muP output scale: 1 / (hidden_dim / dim_model_base)
    uint32_t rope_dims = 0;          // partial rotary dims (0 = full head_dim)
    int32_t mrope_sections[4] = {11, 11, 10, 0}; // IMRoPE / MRoPE dimension sections
    bool rope_section_order_zyxt = false;        // MiniCPM-V 4.7 sets "zyxt" (time last)

    // Qwen3.5 / MiniCPM-V 4.7 hybrid stack: Gated DeltaNet linear-attention layers + gated full-attention layers
    bool hybrid_qwen35 = false;
    std::vector<uint8_t> is_recurrent;   // per layer: 1 = Gated DeltaNet, 0 = gated full attention
    std::vector<uint32_t> layer_slot;    // per layer: index into recurrent state (if recurrent) or KV cache (if attention)
    uint32_t n_rec_layers = 0;
    uint32_t n_attn_layers = 0;
    uint32_t ssm_conv_kernel = 4;
    uint32_t ssm_head_k_dim = 128;       // ssm.state_size
    uint32_t ssm_n_k_heads = 16;         // ssm.group_count
    uint32_t ssm_n_v_heads = 16;         // ssm.time_step_rank
    uint32_t ssm_head_v_dim = 128;       // ssm.inner_size / n_v_heads
    uint32_t ssm_conv_channels() const noexcept { return 2 * ssm_n_k_heads * ssm_head_k_dim + ssm_n_v_heads * ssm_head_v_dim; }

    // Vision Tower + Projector (optional; embedded or loaded from external mmproj_gguf_path)
    bool has_vision = false;
    bool vis_minicpmv47 = false;         // SigLIP + intra-ViT merger + DownsampleMLP + tok_embd_sep
    uint32_t vis_image_size = 224;
    uint32_t vis_patch_size = 14;
    uint32_t vis_hidden_dim = 0;
    uint32_t vis_ffn_dim = 0;
    uint32_t vis_n_layers = 0;
    uint32_t vis_n_heads = 0;
    uint32_t vis_spatial_merge = 2;      // 2 for 4x mode, 4 for MiniCPM-V 4.7 16x mode
    uint32_t vis_insert_layer_id = 6;    // wa_layer_indexes[0]: vit_merger insertion layer
    uint32_t vis_max_slice_nums = 9;
    float vis_ln_eps = 1e-6f;
    float image_mean[3] = {0.5f, 0.5f, 0.5f};
    float image_inv_std[3] = {2.0f, 2.0f, 2.0f};

    uint32_t patches_per_side() const noexcept { return vis_image_size / vis_patch_size; }
    uint32_t total_patches_per_slice() const noexcept {
        uint32_t s = patches_per_side();
        return s * s;
    }
    uint32_t visual_tokens_per_slice() const noexcept {
        uint32_t m = vis_spatial_merge > 0 ? vis_spatial_merge : 1;
        return total_patches_per_slice() / (m * m);
    }
};

struct LLMLayerWeights {
    const TensorView* attn_norm = nullptr;
    const TensorView* wq = nullptr;
    const TensorView* wk = nullptr;
    const TensorView* wv = nullptr;
    const TensorView* bq = nullptr;      // Optional Qwen2/Qwen2.5 Q bias
    const TensorView* bk = nullptr;      // Optional Qwen2/Qwen2.5 K bias
    const TensorView* bv = nullptr;      // Optional Qwen2/Qwen2.5 V bias
    const TensorView* q_norm = nullptr;  // Optional Qwen3 per-head Q RMSNorm
    const TensorView* k_norm = nullptr;  // Optional Qwen3 per-head K RMSNorm
    const TensorView* wo = nullptr;
    const TensorView* ffn_norm = nullptr;
    const TensorView* w_gate = nullptr;
    const TensorView* w_up = nullptr;
    const TensorView* w_down = nullptr;

    // Qwen3.5 hybrid extras
    const TensorView* post_attn_norm = nullptr; // pre-FFN RMSNorm ("post_attention_norm")
    const TensorView* ssm_qkv = nullptr;        // attn_qkv  [n_embd -> 2*key_dim + value_dim]
    const TensorView* ssm_z = nullptr;          // attn_gate [n_embd -> value_dim]
    const TensorView* ssm_alpha = nullptr;      // [n_embd -> n_v_heads]
    const TensorView* ssm_beta = nullptr;       // [n_embd -> n_v_heads]
    const TensorView* ssm_a = nullptr;          // [n_v_heads] = -exp(A_log)
    const TensorView* ssm_dt_bias = nullptr;    // [n_v_heads]
    const TensorView* ssm_conv1d = nullptr;     // [conv_channels x conv_kernel] F32
    const TensorView* ssm_norm = nullptr;       // [head_v_dim] gated RMSNorm weight
    const TensorView* ssm_out = nullptr;        // [value_dim -> n_embd]
};

struct VisionLayerWeights {
    const TensorView* ln1_w = nullptr;
    const TensorView* ln1_b = nullptr;
    const TensorView* wq = nullptr;
    const TensorView* qb = nullptr;
    const TensorView* wk = nullptr;
    const TensorView* kb = nullptr;
    const TensorView* wv = nullptr;
    const TensorView* vb = nullptr;
    const TensorView* wo = nullptr;
    const TensorView* ob = nullptr;
    const TensorView* ln2_w = nullptr;
    const TensorView* ln2_b = nullptr;
    const TensorView* fc1_w = nullptr;
    const TensorView* fc1_b = nullptr;
    const TensorView* fc2_w = nullptr;
    const TensorView* fc2_b = nullptr;
};

struct ViTMergerWeights {
    const TensorView* ln1_w = nullptr;
    const TensorView* ln1_b = nullptr;
    const TensorView* wq = nullptr;
    const TensorView* qb = nullptr;
    const TensorView* wk = nullptr;
    const TensorView* kb = nullptr;
    const TensorView* wv = nullptr;
    const TensorView* vb = nullptr;
    const TensorView* wo = nullptr;
    const TensorView* ob = nullptr;
    const TensorView* ds_ln_w = nullptr;
    const TensorView* ds_ln_b = nullptr;
    const TensorView* ds_up_w = nullptr;
    const TensorView* ds_up_b = nullptr;
    const TensorView* ds_down_w = nullptr;
    const TensorView* ds_down_b = nullptr;
};

class EngineImpl {
public:
    EngineImpl() = default;
    ~EngineImpl() = default;

    prt_status_t init(const char* gguf_path, const prt_engine_config_t& cfg);

    const ModelHyperparams& hparams() const noexcept { return hp_; }
    const Tokenizer& tokenizer() const noexcept { return tokenizer_; }
    const ResolvedMemoryPolicy& memory_policy() const noexcept { return mem_policy_; }
    ComputeBackend& backend() noexcept { return *backend_; }
    const ComputeBackend& backend() const noexcept { return *backend_; }
    VisionAccelerator* vision_accel() noexcept { return vision_accel_.get(); }
    SharedTemplatePatchCache& patch_cache() noexcept { return patch_cache_; }

    uint64_t weight_bytes() const noexcept { return gguf_.tensor_data_bytes(); }
    uint64_t total_mmap_weight_bytes() const noexcept {
        return gguf_.tensor_data_bytes() + mmproj_gguf_.tensor_data_bytes();
    }
    size_t recommended_session_arena_bytes(uint32_t max_batch_tokens) const noexcept;

    void notify_app_foreground(bool fg) noexcept {
        is_foreground_.store(fg, std::memory_order_relaxed);
        if (backend_) backend_->set_app_foreground(fg);
    }

    // Encode an image into [total_visual_tokens, hp_.hidden_dim] float embeddings.
    // Thread-safe when given a caller-owned scratch arena (enables NPU/Vision + GPU/LLM overlap!).
    prt_status_t encode_image(
        const prt_image_view_t& img,
        StaticArena& vision_arena,
        std::vector<float>& out_visual_embeds,
        uint32_t& out_num_visual_tokens,
        uint32_t& out_patches_total,
        uint32_t& out_patches_cached,
        double& out_preprocess_ms,
        double& out_encode_ms,
        VisualCanvasInfo* out_canvas = nullptr
    );

    // Lookup token embeddings into dst [n_tokens, hidden_dim]
    void embed_tokens(const uint32_t* token_ids, uint32_t n_tokens, float* dst_embeds) const;

    // Run Transformer LLM backbone on [batch_m, hidden_dim] input embeddings,
    // updating `kv_cache` at `start_pos..start_pos + batch_m - 1`, and writing
    // next-token logits [vocab_size] for the final position (`batch_m - 1`).
    // Optional `pos_4d` supplies [batch_m, 4] section-mapped IMRoPE positions; if nullptr,
    // scalar positions `kv_cache.current_rope_pos() + t` are used.
    prt_status_t forward_llm_embeddings(
        const float* input_embeds,
        uint32_t batch_m,
        uint32_t start_pos,
        QuantizedKVCache& kv_cache,
        StaticArena& arena,
        float* out_last_logits,
        const int32_t* pos_4d = nullptr,
        const uint32_t* active_logit_rows = nullptr,
        uint32_t num_active_logit_rows = 0
    );

private:
    prt_status_t forward_qwen35_hybrid(
        const float* input_embeds,
        uint32_t batch_m,
        uint32_t start_pos,
        QuantizedKVCache& kv_cache,
        StaticArena& arena,
        float* out_last_logits,
        const int32_t* pos_4d = nullptr,
        const uint32_t* active_logit_rows = nullptr,
        uint32_t num_active_logit_rows = 0
    );
    prt_status_t bind_qwen35_hybrid_layers();
    prt_status_t bind_external_mmproj();
    prt_status_t parse_hyperparams_and_bind_weights();
    void encode_single_slice_vit(
        const float* chw_rgb,
        const uint64_t* patch_hashes,
        StaticArena& arena,
        float* out_slice_embeds,
        uint32_t& inout_cached_count
    );
    prt_status_t encode_image_minicpmv47(
        const prt_image_view_t& img,
        StaticArena& vision_arena,
        std::vector<float>& out_visual_embeds,
        uint32_t& out_num_visual_tokens,
        uint32_t& out_patches_total,
        uint32_t& out_patches_cached,
        double& out_preprocess_ms,
        double& out_encode_ms,
        VisualCanvasInfo* out_canvas
    );
    prt_status_t encode_minicpmv47_tile(
        const float* chw_rgb,
        uint32_t tile_w,
        uint32_t tile_h,
        const VisualTileMeta& meta,
        StaticArena& arena,
        float* out_tile_embeds
    );

    prt_engine_config_t config_{};
    ResolvedMemoryPolicy mem_policy_{};
    GGUFModelFile gguf_;
    GGUFModelFile mmproj_gguf_;
    Tokenizer tokenizer_;
    ModelHyperparams hp_{};

    // Bound LLM tensors
    const TensorView* tok_embd_ = nullptr;
    const TensorView* output_norm_ = nullptr;
    const TensorView* output_weight_ = nullptr;
    std::vector<LLMLayerWeights> llm_layers_;

    // Bound Vision tensors (either embedded in gguf_ or external mmproj_gguf_)
    const TensorView* vis_patch_w_ = nullptr;
    const TensorView* vis_patch_b_ = nullptr;
    const TensorView* vis_pos_embd_ = nullptr;
    std::vector<VisionLayerWeights> vis_layers_;
    const TensorView* mm_proj_w_ = nullptr;

    // MiniCPM-V 4.7 mmproj tensors
    ViTMergerWeights vit_merger_{};
    const TensorView* vis_post_ln_w_ = nullptr;
    const TensorView* vis_post_ln_b_ = nullptr;
    const TensorView* mm_input_norm_w_ = nullptr;
    const TensorView* mm_input_norm_b_ = nullptr;
    const TensorView* mm_up_w_ = nullptr;
    const TensorView* mm_up_b_ = nullptr;
    const TensorView* mm_down_w_ = nullptr;
    const TensorView* mm_down_b_ = nullptr;
    const TensorView* vis_tok_embd_sep_ = nullptr;

    std::unique_ptr<ComputeBackend> cpu_fallback_;
    std::unique_ptr<ComputeBackend> backend_;
    std::unique_ptr<VisionAccelerator> vision_accel_;
    SharedTemplatePatchCache patch_cache_{2048};
    std::atomic<bool> is_foreground_{true};
};

class SessionImpl {
public:
    explicit SessionImpl(EngineImpl& engine);

    prt_status_t init();
    void reset(bool keep_pinned_prefix) noexcept;
    EngineImpl& engine() noexcept { return engine_; }
    const QuantizedKVCache& kv_cache() const noexcept { return kv_cache_; }
    const StaticArena& arena() const noexcept { return arena_; }

    prt_status_t pin_system_prefix(const char* system_prompt_utf8);

    prt_status_t generate_with_preencoded_vision(
        const char* prompt_utf8,
        const float* optional_visual_embeds,
        uint32_t num_visual_tokens,
        const prt_generation_options_t& opts,
        bool is_tool_catalog_schema,
        prt_token_callback_fn callback,
        void* user_data,
        std::string& out_text,
        prt_perf_metrics_t& inout_metrics,
        const VisualCanvasInfo* optional_canvas = nullptr
    );

    prt_status_t generate(
        const char* prompt_utf8,
        const prt_image_view_t* optional_image,
        const prt_generation_options_t& opts,
        bool is_tool_catalog_schema,
        prt_token_callback_fn callback,
        void* user_data,
        std::string& out_text,
        prt_perf_metrics_t& out_metrics
    );

private:
    EngineImpl& engine_;
    QuantizedKVCache kv_cache_;
    StaticArena arena_;
    JumpAheadJsonDecoder json_fsm_;
    uint32_t prefill_chunk_limit_ = 128;
};

} // namespace pocketrt
