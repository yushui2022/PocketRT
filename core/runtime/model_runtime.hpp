#pragma once

#include "../include/pocket_rt.h"
#include "../internal/backend_iface.hpp"
#include "gguf_loader.hpp"
#include "memory_budget.hpp"
#include "moe_prefetcher.hpp"
#include "speculative_decoder.hpp"
#include "tokenizer.hpp"
#include "../structured/json_schema_fsm.hpp"
#include "../vision/image_pipeline.hpp"

#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <vector>
#include <atomic>

namespace pocketrt {

enum class VisionProjectorType : uint8_t {
    None = 0,
    EmbeddedLegacy = 1,
    MiniCPMV47 = 2,   // openbmb/MiniCPM-V-4.7 / 4.6 / MiniCPM-OCR (SigLIP + intra-ViT merger + 4D ZYXT canvas)
    Idefics3 = 3,     // HuggingFaceTB/SmolVLM2-500M (SigLIP + 4x4 PixelShuffle + mm.model.fc)
    LFM2 = 4,         // LiquidAI/LFM2.5-VL-450M / 1.6B (SigLIP2 + 2x2 PixelUnshuffle + mm.1/mm.2)
    Qwen3VL = 5,      // Qwen/Qwen3-VL-2B / 4B / 8B (2D-RoPE ViT + DeepStack + 3D TYXZ IMRoPE)
};

struct VisualTileMeta {
    uint32_t tok_w = 0;         // output visual token columns for this tile
    uint32_t tok_h = 0;         // output visual token rows for this tile
    uint32_t n_suffix = 0;      // trailing separator rows appended from v.tok_embd_sep (0..3)
    uint8_t  suffix_rows[3] = {0, 0, 0}; // 0=</image>, 1=<slice>, 2=</slice>, 3=\n
};

struct VisualCanvasInfo {
    VisionProjectorType projector = VisionProjectorType::None;
    bool is_minicpmv47_canvas = false;
    uint32_t grid_x = 0;        // 0 when overview-only
    uint32_t grid_y = 0;        // 0 when overview-only
    uint32_t ref_nx = 0;        // token columns of last slice (or overview if untiled)
    uint32_t ref_ny = 0;        // token rows of last slice (or overview if untiled)
    std::vector<VisualTileMeta> tiles; // tiles[0] = overview, tiles[1..] = row-major slices

    // Qwen3-VL DeepStack visual features: [num_visual_tokens * n_deepstack_layers * hidden_dim]
    // Layout: for visual token `v` and deepstack layer `l` (0..n_ds-1), offset is `(v * n_ds + l) * hidden_dim`.
    uint32_t n_deepstack_layers = 0;
    std::vector<float> deepstack_embeds;
};

struct DeepStackBatchView {
    const float* data = nullptr;       // [count * n_layers * hidden_dim]
    uint32_t batch_offset = 0;         // first index inside current `batch_m` carrying visual tokens
    uint32_t count = 0;                // number of visual tokens in current `batch_m`
    uint32_t n_layers = 0;             // number of DeepStack layers (3 for Qwen3-VL)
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
    uint32_t n_ctx_train = 0;        // GGUF `<arch>.context_length` (0 if synthetic fixture)
    float rms_eps = 1e-5f;
    float rope_theta = 10000.0f;
    bool rope_neox = true;
    uint32_t rope_scaling_type = 0;  // 0 = none, 1 = linear, 2 = yarn
    float rope_scaling_factor = 1.0f;
    uint32_t rope_orig_ctx = 0;
    float rope_yarn_attn_factor = 1.0f;
    float scale_emb = 1.0f;
    float scale_depth_factor = 1.0f; // MiniCPM muP residual scale: scale_depth / sqrt(n_layers)
    float logit_scale = 1.0f;        // MiniCPM muP output scale: 1 / (hidden_dim / dim_model_base)
    float attn_scale_override = 0.0f;// Optional explicit `<arch>.attention.scale`
    float attn_temp_scale = 0.0f;    // Optional Mistral 3 `<arch>.attention.temperature_scale` (> orig_ctx)
    float final_logit_softcap = 0.0f;// Gemma-2 final logit tanh softcap (`cap * tanh(x / cap)`)
    bool is_gemma = false;           // Google Gemma / Gemma-2 / Gemma-3 / Gemma-4
    bool is_gemma4 = false;          // Google Gemma-4 (dual head_dim, shared KV, PLE, v_norm)
    bool ffn_gelu = false;           // GeGLU (`gelu_tanh(gate) * up`) vs SwiGLU (`silu(gate) * up`)
    uint32_t gemma4_ple_dim = 0;     // Per-layer input embedding width (e.g. 256 on E2B/E4B)
    uint32_t gemma4_kv_owned_layers = 0; // First N layers owning KV (remaining share KV)
    uint32_t default_pooling_type = 0; // GGUF `<arch>.pooling_type` (0=unset->MEAN, 1=MEAN, 2=CLS, 3=LAST)
    uint32_t rope_dims = 0;          // partial rotary dims (0 = full head_dim)
    int32_t mrope_sections[4] = {11, 11, 10, 0}; // IMRoPE / MRoPE dimension sections
    bool rope_section_order_zyxt = false;        // MiniCPM-V 4.7 sets "zyxt" (time last)
    bool use_imrope = false;                     // Qwen3-VL / Qwen3.5 interleaved 3D M-RoPE
    uint32_t n_deepstack_layers = 0;             // Qwen3-VL DeepStack visual injection layers (3)

    // Hybrid stack flags (Qwen3.5 Gated DeltaNet OR LiquidAI LFM2 ShortConv + GQA)
    bool hybrid_qwen35 = false;
    bool hybrid_lfm2 = false;
    bool is_moe = false;
    bool is_qwen4 = false;               // Qwen4-35B-A3B (`qwen4exp`: HC + PLE Engram + DeltaNet/QSA + MoE)
    uint32_t n_experts = 0;
    uint32_t n_experts_used = 0;
    uint32_t expert_ffn_dim = 0;
    uint32_t shared_ffn_dim = 0;
    float expert_weights_scale = 1.0f;

    // Qwen4 Hyper-Connections (hc parallel residual streams)
    uint32_t hc_mult = 1;
    uint32_t hc_low_rank = 0;

    // Qwen4 PLE (Per-Layer N-gram Hash Embeddings / Engram)
    bool has_ple = false;
    uint32_t ple_layer = 0;
    uint32_t ple_ngram_size = 0;
    uint32_t ple_heads_per_ngram = 0;
    uint32_t ple_n_heads = 0;
    uint32_t ple_head_dim = 0;
    uint32_t ple_conv_kernel = 0;
    int32_t ple_eos_token_id = 0;
    int32_t ple_image_token_id = 0;
    uint64_t ple_multipliers[4] = {0, 0, 0, 0};
    uint32_t ple_head_offsets[32] = {};
    uint32_t ple_head_vocab_sizes[32] = {};

    // Qwen4 QSA sparse attention indexer metadata
    uint32_t indexer_n_head = 0;
    uint32_t indexer_head_size = 0;
    uint32_t indexer_top_k = 0;
    uint32_t indexer_kpool = 0;
    // Qwen4 native blk.40 MTP (Multi-Token Prediction) speculative draft block
    bool has_mtp = false;
    uint32_t mtp_layer_idx = 0;
    uint32_t mtp_kv_slot = 0;

    // LastKV (`N -> 1L` Depth-Shared Global KV Cache + Bounded O(1) Consumer Ring)
    bool has_lastkv = false;
    uint32_t lastkv_donor_layer = UINT32_MAX;
    uint32_t lastkv_donor_slot = 0;
    uint32_t lastkv_num_consumers = 0;
    uint32_t lastkv_chunk_size = 2048;
    uint32_t lastkv_sink_tokens = 256;
    uint32_t lastkv_rotary_dim = 0;
    uint32_t lastkv_dyn_rank = 0;
    bool lastkv_xhdual = false;
    std::vector<int32_t> lastkv_consumer_slot; // [n_layers]: consumer slot 0..N-2, or -1 for donor / recurrent
    std::vector<uint8_t> is_recurrent;   // per layer: 1 = DeltaNet/ShortConv, 0 = full GQA attention
    std::vector<uint32_t> layer_slot;    // per layer: index into recurrent state or KV cache
    uint32_t n_rec_layers = 0;
    uint32_t n_attn_layers = 0;
    uint32_t ssm_conv_kernel = 4;        // Qwen3.5 conv_kernel (4) or LFM2 shortconv.l_cache (3)
    uint32_t ssm_head_k_dim = 128;       // ssm.state_size
    uint32_t ssm_n_k_heads = 16;         // ssm.group_count
    uint32_t ssm_n_v_heads = 16;         // ssm.time_step_rank
    uint32_t ssm_head_v_dim = 128;       // ssm.inner_size / n_v_heads
    uint32_t ssm_conv_channels() const noexcept {
        return hybrid_lfm2 ? hidden_dim : (2 * ssm_n_k_heads * ssm_head_k_dim + ssm_n_v_heads * ssm_head_v_dim);
    }

    // Vision Tower + Projector (optional; embedded or loaded from external mmproj_gguf_path)
    bool has_vision = false;
    VisionProjectorType vis_projector = VisionProjectorType::None;
    bool vis_minicpmv47 = false;         // legacy alias: true iff vis_projector == MiniCPMV47
    uint32_t vis_image_size = 224;
    uint32_t vis_patch_size = 14;
    uint32_t vis_hidden_dim = 0;
    uint32_t vis_ffn_dim = 0;
    uint32_t vis_n_layers = 0;
    uint32_t vis_n_heads = 0;
    uint32_t vis_spatial_merge = 2;      // 2 for Qwen3-VL/LFM2, 4 for MiniCPM-V 4.7 16x & SmolVLM2 Idefics3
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

    // Qwen3.5 / Qwen4 hybrid & Gemma-2/3 4-Norm extras
    const TensorView* post_attn_norm = nullptr; // post-attention (Gemma-2/3) or pre-FFN (Qwen3.5) RMSNorm
    const TensorView* post_ffn_norm = nullptr;  // Gemma-2/3 post-FFN RMSNorm ("post_ffw_norm")
    float rope_theta = 0.0f;                    // optional per-layer RoPE freq_base (Gemma-3/4 local/global)
    uint32_t sliding_window = 0;                // optional per-layer local causal window (0 = full causal)
    uint32_t head_dim = 0;                      // optional per-layer head_dim override (Gemma-4: 256 vs 512)
    uint32_t ffn_dim = 0;                       // optional per-layer FFN width override (Gemma-4: 6144 vs 12288)
    uint32_t rope_dims = 0;                     // optional per-layer rotary width override
    int32_t kv_source_slot = -1;                // >=0 reuses another layer's KV slot (Gemma-4 shared_kv_layers)
    const TensorView* ple_inp_gate = nullptr;       // Gemma-4 blk.l.inp_gate.weight [h -> ple_d]
    const TensorView* ple_proj = nullptr;           // Gemma-4 blk.l.proj.weight [ple_d -> h]
    const TensorView* ple_post_norm = nullptr;      // Gemma-4 blk.l.post_norm.weight [h]
    const TensorView* layer_output_scale = nullptr; // Gemma-4 blk.l.layer_output_scale.weight [1]
    const TensorView* ssm_qkv = nullptr;        // attn_qkv  [n_embd -> 2*key_dim + value_dim]
    const TensorView* ssm_z = nullptr;          // attn_gate [n_embd -> value_dim]
    const TensorView* ssm_qkv_gate = nullptr;   // merged attn_qkv_gate [n_embd -> 2*key_dim + 2*value_dim]
    const TensorView* ssm_alpha = nullptr;      // [n_embd -> n_v_heads]
    const TensorView* ssm_beta = nullptr;       // [n_embd -> n_v_heads]
    const TensorView* ssm_beta_alpha = nullptr; // merged ssm_beta_alpha [n_embd -> 2*n_v_heads]
    const TensorView* ssm_a = nullptr;          // [n_v_heads] = -exp(A_log)
    const TensorView* ssm_dt_bias = nullptr;    // [n_v_heads]
    const TensorView* ssm_conv1d = nullptr;     // [conv_channels x conv_kernel] F32
    const TensorView* ssm_norm = nullptr;       // [head_v_dim] gated RMSNorm weight
    const TensorView* ssm_out = nullptr;        // [value_dim -> n_embd]

    // Sparse MoE + Gated Shared Expert (Qwen3.5-35B-A3B / Qwen4-35B-A3B)
    const TensorView* ffn_gate_inp = nullptr;       // [n_embd, n_experts]
    const TensorView* ffn_gate_exps = nullptr;      // [n_embd, expert_ffn, n_experts]
    const TensorView* ffn_up_exps = nullptr;        // [n_embd, expert_ffn, n_experts]
    const TensorView* ffn_gate_up_exps = nullptr;   // optional merged [n_embd, 2*expert_ffn, n_experts]
    const TensorView* ffn_down_exps = nullptr;      // [expert_ffn, n_embd, n_experts]
    size_t moe_expert_stride = 0;                   // >0 for zero-copy `les.moe.layout` expert-major packed carriers
    const TensorView* ffn_gate_inp_shexp = nullptr; // [n_embd]
    const TensorView* ffn_gate_shexp = nullptr;     // [n_embd, shared_ffn]
    const TensorView* ffn_up_shexp = nullptr;       // [n_embd, shared_ffn]
    const TensorView* ffn_down_shexp = nullptr;     // [shared_ffn, n_embd]

    // Qwen4 Hyper-Connections (pre-attn & pre-FFN mixers)
    const TensorView* hc_attn_norm = nullptr;        // [hc * n_embd] F32
    const TensorView* hc_attn_down = nullptr;        // [hc * n_embd, hc_lr]
    const TensorView* hc_attn_up = nullptr;          // [hc_lr, hc * n_embd]
    const TensorView* hc_attn_inject = nullptr;      // [hc * n_embd, hc]
    const TensorView* hc_attn_down_inject = nullptr; // merged [hc * n_embd, hc_lr + hc]
    const TensorView* hc_ffn_norm = nullptr;         // [hc * n_embd] F32
    const TensorView* hc_ffn_down = nullptr;         // [hc * n_embd, hc_lr]
    const TensorView* hc_ffn_up = nullptr;           // [hc_lr, hc * n_embd]
    const TensorView* hc_ffn_inject = nullptr;       // [hc * n_embd, hc]
    const TensorView* hc_ffn_down_inject = nullptr;  // merged [hc * n_embd, hc_lr + hc]

    // Qwen4 PLE (layer 1 Engram mixer)
    const TensorView* ple_key = nullptr;             // [ple_dim, hc * n_embd]
    const TensorView* ple_value = nullptr;           // [ple_dim, n_embd]
    const TensorView* ple_norm_key = nullptr;        // [hc * n_embd] F32
    const TensorView* ple_norm_query = nullptr;      // [hc * n_embd] F32
    const TensorView* ple_norm_conv = nullptr;       // [hc * n_embd] F32
    const TensorView* ple_conv1d = nullptr;          // [ple_kern, hc * n_embd] F16/F32

    // Qwen4 QSA Indexer (full attention layers)
    const TensorView* index_q_proj = nullptr;        // [n_embd, idx_n_head * idx_dim]
    const TensorView* index_k_proj = nullptr;        // [n_embd, idx_dim]
    const TensorView* index_q_norm = nullptr;        // [idx_dim] F32
    const TensorView* index_k_norm = nullptr;        // [idx_dim] F32

    // LiquidAI LFM2 ShortConv extras
    const TensorView* sc_conv = nullptr;        // shortconv.conv.weight [l_cache, n_embd] F32
    const TensorView* sc_in_proj = nullptr;     // shortconv.in_proj.weight [n_embd, 3*n_embd]
    const TensorView* sc_out_proj = nullptr;    // shortconv.out_proj.weight [n_embd, n_embd]

    // Optional LastKV DualSubspaceAdapter / PartialRoPE / Cross-Head `xhdual` tensors (`blk.<il>.lastkv.*`)
    const TensorView* lkv_mk_rope_a = nullptr;
    const TensorView* lkv_mk_rope_b = nullptr;
    const TensorView* lkv_mk_nope   = nullptr;
    const TensorView* lkv_mv        = nullptr;
    const TensorView* lkv_dynq_w1   = nullptr;
    const TensorView* lkv_dynq_w2   = nullptr;
    const TensorView* lkv_dynq_w3   = nullptr;
    const TensorView* lkv_dyno_w1   = nullptr;
    const TensorView* lkv_dyno_wq   = nullptr;
    const TensorView* lkv_dyno_w2   = nullptr;
    bool lkv_xhdual = false;
};

struct Qwen4MtpWeights {
    const TensorView* enorm = nullptr;         // blk.40.nextn.enorm.weight [n_embd] F32
    const TensorView* hnorm = nullptr;         // blk.40.nextn.hnorm.weight [hc * n_embd] F32
    const TensorView* eh_proj = nullptr;       // blk.40.nextn.eh_proj.weight [2*n_embd, n_embd]
    const TensorView* hc_head_norm = nullptr;  // blk.40.nextn.hc_head_norm.weight [hc * n_embd] F32
    const TensorView* hc_head_down = nullptr;  // blk.40.nextn.hc_head_down.weight [hc * n_embd, hc_lr]
    const TensorView* hc_head_up = nullptr;    // blk.40.nextn.hc_head_up.weight [hc_lr, hc * n_embd]
    LLMLayerWeights layer {};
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
    const TensorView* wqkv = nullptr;           // Qwen3-VL fused QKV weight [vh, 3*vh]
    const TensorView* qkvb = nullptr;           // Qwen3-VL fused QKV bias [3*vh]
    const TensorView* wo = nullptr;
    const TensorView* ob = nullptr;
    const TensorView* ln2_w = nullptr;
    const TensorView* ln2_b = nullptr;
    const TensorView* fc1_w = nullptr;
    const TensorView* fc1_b = nullptr;
    const TensorView* fc2_w = nullptr;
    const TensorView* fc2_b = nullptr;

    // Optional Qwen3-VL DeepStack visual branch at selected ViT layers (5, 11, 17)
    const TensorView* ds_norm_w = nullptr;
    const TensorView* ds_norm_b = nullptr;
    const TensorView* ds_fc1_w = nullptr;
    const TensorView* ds_fc1_b = nullptr;
    const TensorView* ds_fc2_w = nullptr;
    const TensorView* ds_fc2_b = nullptr;
    bool has_deepstack() const noexcept { return ds_norm_w && ds_fc1_w && ds_fc2_w; }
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
    const prt_engine_config_t& config() const noexcept { return config_; }
    const Tokenizer& tokenizer() const noexcept { return tokenizer_; }
    const ResolvedMemoryPolicy& memory_policy() const noexcept { return mem_policy_; }
    prt_kv_quant_t resolved_kv_quant() const noexcept { return resolved_kv_quant_; }
    uint32_t resolved_max_context_tokens() const noexcept { return resolved_max_context_tokens_; }
    ComputeBackend& backend() noexcept { return *backend_; }
    const ComputeBackend& backend() const noexcept { return *backend_; }
    VisionAccelerator* vision_accel() noexcept { return vision_accel_.get(); }
    SharedTemplatePatchCache& patch_cache() noexcept { return patch_cache_; }

    uint64_t weight_bytes() const noexcept { return gguf_.tensor_data_bytes(); }
    uint64_t total_mmap_weight_bytes() const noexcept {
        return gguf_.tensor_data_bytes() + mmproj_gguf_.tensor_data_bytes();
    }
    size_t recommended_session_arena_bytes(uint32_t max_batch_tokens) const noexcept;
    uint32_t recommended_prefill_chunk_limit() const noexcept;

    void notify_app_foreground(bool fg) noexcept;
    void register_session_kv(QuantizedKVCache* kv) noexcept;
    void unregister_session_kv(QuantizedKVCache* kv) noexcept;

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
    // next-token logits [vocab_size] for the final position (`batch_m - 1`), OR
    // when `compute_all_logits == true`, all `[batch_m, vocab_size]` logits in one
    // batched 4-M weight sweep for lossless speculative decoding verification!
    // Optional `out_rec_step_snapshots` ([batch_m, kv.recurrent_floats()]) captures
    // per-token LFM2 ShortConv states for O(1) zero-replay speculative rollback.
    prt_status_t forward_llm_embeddings(
        const float* input_embeds,
        uint32_t batch_m,
        uint32_t start_pos,
        QuantizedKVCache& kv_cache,
        StaticArena& arena,
        float* out_last_logits,
        const int32_t* pos_4d = nullptr,
        const uint32_t* active_logit_rows = nullptr,
        uint32_t num_active_logit_rows = 0,
        const DeepStackBatchView* deepstack = nullptr,
        bool compute_all_logits = false,
        float* out_rec_step_snapshots = nullptr,
        uint32_t* out_argmax_token = nullptr,
        bool* out_argmax_computed = nullptr,
        const uint32_t* batch_token_ids = nullptr,
        float* out_h_nextn = nullptr,
        bool out_argmax_all_m = false,
        float* rec_step0_snap_buf = nullptr,
        float* ple_step0_snap_buf = nullptr,
        float* out_normed_hidden = nullptr
    );

    // Run Qwen4 native blk.40 MTP (Multi-Token Prediction) 1-layer draft / KV catch-up pass.
    prt_status_t forward_qwen4_mtp(
        const float* tok_embeds,
        const float* h_in,
        uint32_t batch_m,
        uint32_t start_pos,
        QuantizedKVCache& kv_cache,
        StaticArena& arena,
        float* out_h_nextn,
        bool compute_last_argmax,
        uint32_t* out_argmax_token,
        float* out_last_logits = nullptr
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
        uint32_t num_active_logit_rows = 0,
        bool compute_all_logits = false,
        float* out_normed_hidden = nullptr
    );
    prt_status_t forward_qwen4_moe(
        const float* input_embeds,
        uint32_t batch_m,
        uint32_t start_pos,
        QuantizedKVCache& kv_cache,
        StaticArena& arena,
        float* out_last_logits,
        const int32_t* pos_4d = nullptr,
        const uint32_t* active_logit_rows = nullptr,
        uint32_t num_active_logit_rows = 0,
        bool compute_all_logits = false,
        const uint32_t* batch_token_ids = nullptr,
        float* out_h_nextn = nullptr,
        float* rec_step0_snap_buf = nullptr,
        float* ple_step0_snap_buf = nullptr,
        float* out_normed_hidden = nullptr
    );
    void run_moe_ffn(
        int32_t layer_idx,
        const LLMLayerWeights& lw,
        const float* x_in,
        float* out_ffn,
        uint32_t batch_m,
        StaticArena& arena
    );
    void predict_and_submit_moe_lookahead(
        uint32_t target_layer,
        const float* approx_normed_x,
        uint32_t batch_m,
        StaticArena& arena
    ) noexcept;
    void gather_ple_embeddings(
        const uint32_t* batch_token_ids,
        uint32_t batch_m,
        QuantizedKVCache& kv_cache,
        float* out_ple_emb
    ) const noexcept;
    prt_status_t forward_lfm2_hybrid(
        const float* input_embeds,
        uint32_t batch_m,
        uint32_t start_pos,
        QuantizedKVCache& kv_cache,
        StaticArena& arena,
        float* out_last_logits,
        const uint32_t* active_logit_rows = nullptr,
        uint32_t num_active_logit_rows = 0,
        bool compute_all_logits = false,
        float* out_rec_step_snapshots = nullptr,
        float* out_normed_hidden = nullptr
    );
    prt_status_t bind_qwen35_hybrid_layers(const std::string& arch_prefix, bool is_moe);
    prt_status_t bind_qwen4_moe_layers();
    prt_status_t bind_les_moe_packed_layers();
    prt_status_t bind_lfm2_hybrid_layers();
    prt_status_t bind_lastkv_metadata_and_adapters(const std::string& arch_prefix);
    prt_status_t bind_external_mmproj();
    prt_status_t parse_hyperparams_and_bind_weights();
    const TensorView* slice_tensor_rows(const TensorView* src, uint32_t row_offset, uint32_t row_count);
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
    prt_status_t encode_image_siglip_projector(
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
    prt_status_t encode_image_qwen3vl(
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

    prt_engine_config_t config_{};
    ResolvedMemoryPolicy mem_policy_{};
    prt_kv_quant_t resolved_kv_quant_ = PRT_KV_QUANT_Q8_0;
    uint32_t resolved_max_context_tokens_ = 2048;
    GGUFModelFile gguf_;
    GGUFModelFile mmproj_gguf_;
    Tokenizer tokenizer_;
    ModelHyperparams hp_{};

    // Bound LLM tensors
    const TensorView* tok_embd_ = nullptr;
    const TensorView* output_norm_ = nullptr;
    const TensorView* output_weight_ = nullptr;
    const TensorView* hc_head_norm_ = nullptr;
    const TensorView* hc_head_down_ = nullptr;
    const TensorView* hc_head_up_ = nullptr;
    const TensorView* per_layer_tok_embd_ = nullptr;
    const TensorView* gemma4_ple_model_proj_ = nullptr;
    const TensorView* gemma4_ple_proj_norm_ = nullptr;
    const TensorView* gemma4_rope_freqs_ = nullptr;
    float per_layer_tok_embd_scale_ = 1.0f;
    std::vector<float> ple_conv1d_f32_; // pre-decoded F32 copy of 32 KB F16 ple_conv1d.weight
    std::deque<TensorView> synthetic_views_; // zero-copy row slices for fused QKV / Gate-Up weights (Phi-3/4)
    bool flash_streaming_moe_ = false;  // enable madvise WILLNEED/DONTNEED expert paging on tight RAM
    MoeAsyncPrefetcher moe_prefetcher_;
    std::vector<LLMLayerWeights> llm_layers_;
    Qwen4MtpWeights mtp_weights_{};

    // Bound Vision tensors (either embedded in gguf_ or external mmproj_gguf_)
    const TensorView* vis_patch_w_ = nullptr;
    const TensorView* vis_patch_w1_ = nullptr;  // Qwen3-VL temporal conv2d pair (v.patch_embd.weight.1)
    const TensorView* vis_patch_b_ = nullptr;
    const TensorView* vis_pos_embd_ = nullptr;
    std::vector<VisionLayerWeights> vis_layers_;
    const TensorView* mm_proj_w_ = nullptr;

    // External mmproj projector tensors (MiniCPM-V 4.7 / Idefics3 / LFM2 / Qwen3-VL)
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
    std::mutex sessions_mu_;
    std::vector<QuantizedKVCache*> active_session_kvs_;
    std::atomic<uint64_t> last_kv_committed_bytes_{0};
    std::atomic<uint64_t> last_arena_peak_bytes_{0};
    std::atomic<uint64_t> last_arena_capacity_bytes_{0};
public:
    prt_chat_template_t detected_chat_template() const noexcept;
    void configure_moe_flash_streaming(bool enable, uint32_t resident_expert_cap = 0);
    bool is_flash_streaming_moe() const noexcept { return flash_streaming_moe_; }
    MoeAsyncPrefetcher& moe_prefetcher() noexcept { return moe_prefetcher_; }
    const MoeAsyncPrefetcher& moe_prefetcher() const noexcept { return moe_prefetcher_; }
    void record_session_mem_telemetry(uint64_t kv_committed, uint64_t arena_peak, uint64_t arena_cap = 0) noexcept {
        last_kv_committed_bytes_.store(kv_committed, std::memory_order_relaxed);
        last_arena_peak_bytes_.store(arena_peak, std::memory_order_relaxed);
        if (arena_cap > 0) last_arena_capacity_bytes_.store(arena_cap, std::memory_order_relaxed);
    }
    uint64_t last_kv_committed_bytes() const noexcept {
        return last_kv_committed_bytes_.load(std::memory_order_relaxed);
    }
    uint64_t last_arena_peak_bytes() const noexcept {
        return last_arena_peak_bytes_.load(std::memory_order_relaxed);
    }
    uint64_t last_arena_capacity_bytes() const noexcept {
        return last_arena_capacity_bytes_.load(std::memory_order_relaxed);
    }
};

class SessionImpl {
public:
    explicit SessionImpl(EngineImpl& engine);
    ~SessionImpl();

    SessionImpl(const SessionImpl&) = delete;
    SessionImpl& operator=(const SessionImpl&) = delete;

    prt_status_t init();
    void reset(bool keep_pinned_prefix) noexcept;
    void trim_unused_kv() noexcept {
        kv_cache_.trim_unused_pages();
        engine_.record_session_mem_telemetry(kv_cache_.resident_bytes(), arena_.peak_used(), arena_.capacity());
    }
    void cancel() noexcept { cancel_requested_.store(true, std::memory_order_release); }
    void clear_cancel() noexcept { cancel_requested_.store(false, std::memory_order_release); }
    bool is_cancelled() const noexcept { return cancel_requested_.load(std::memory_order_acquire); }
    EngineImpl& engine() noexcept { return engine_; }
    const QuantizedKVCache& kv_cache() const noexcept { return kv_cache_; }
    const StaticArena& arena() const noexcept { return arena_; }

    prt_status_t pin_system_prefix(const char* system_prompt_utf8);
    prt_status_t pin_span(uint32_t start_token, uint32_t end_token) noexcept {
        engine_.backend().sync_llm_graph_to_host_kv(&kv_cache_);
        const bool ok = kv_cache_.add_pinned_span(start_token, end_token);
        if (ok) engine_.backend().notify_host_kv_mutated(&kv_cache_);
        return ok ? PRT_OK : PRT_ERR_INVALID_ARGUMENT;
    }
    void clear_pinned_spans() noexcept {
        engine_.backend().sync_llm_graph_to_host_kv(&kv_cache_);
        kv_cache_.clear_pinned_spans();
        engine_.backend().notify_host_kv_mutated(&kv_cache_);
    }
    uint32_t pinned_span_count() const noexcept { return kv_cache_.pinned_span_count(); }
    void set_quest_page_budget(uint32_t max_far_pages) noexcept {
        kv_cache_.set_quest_far_page_budget(max_far_pages);
    }
    uint32_t quest_page_budget() const noexcept { return kv_cache_.quest_far_page_budget(); }
    QuantizedKVCache& kv_cache_mut() noexcept { return kv_cache_; }
    prt_status_t prefill_context_suffix(const char* text_utf8);
    void ensure_compaction_headroom(uint32_t needed_tokens) noexcept;
    prt_status_t save_kv_snapshot(const char* snapshot_path) const;
    prt_status_t load_kv_snapshot(const char* snapshot_path);
    prt_status_t embed_text(
        const char* text_utf8,
        prt_pooling_type_t pooling,
        bool l2_normalize,
        float* out_embedding,
        size_t out_embedding_cap,
        uint32_t* out_prompt_tokens
    );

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

    prt_status_t generate_images(
        const char* prompt_utf8,
        const prt_image_view_t* images,
        size_t num_images,
        const prt_generation_options_t& opts,
        bool is_tool_catalog_schema,
        prt_token_callback_fn callback,
        void* user_data,
        std::string& out_text,
        prt_perf_metrics_t& out_metrics
    );

private:
    bool maybe_evict_sliding_window(uint32_t needed_slots) noexcept;

    EngineImpl& engine_;
    QuantizedKVCache kv_cache_;
    StaticArena arena_;
    JumpAheadJsonDecoder json_fsm_;
    PromptLookupDraftProvider draft_provider_;
    float* rec_verify_save_mmap_ = nullptr; // demand-paged anonymous mmap for qwen35/qwen4 DeltaNet rollback
    size_t rec_verify_save_bytes_ = 0;
    float* ple_verify_save_mmap_ = nullptr; // step-0 PLE conv snapshot for Qwen4 MTP O(1) rollback
    size_t ple_verify_save_bytes_ = 0;
    std::vector<float> mtp_pending_h_;      // [hc * hidden_dim] carryover hidden state for Qwen4 blk.40 MTP
    bool mtp_kv_synced_ = false;
    uint32_t prefill_chunk_limit_ = 128;
    bool has_pending_unfed_token_ = false;
    uint32_t pending_unfed_token_ = 0;
    bool gpu_only_kv_active_ = false;
    std::vector<uint32_t> cached_tokens_;   // Exact token IDs resident in kv_cache_[0..cur_len-1] for O(1) LCP reuse
    std::atomic<bool> cancel_requested_{false};
};

} // namespace pocketrt
