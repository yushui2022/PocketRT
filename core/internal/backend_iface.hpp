#pragma once

#include "../include/pocket_rt.h"
#include "quant_types.hpp"
#include <cmath>
#include <cstdint>
#include <cstddef>
#include <memory>

namespace pocketrt {

class QuantizedKVCache;
class StaticArena;

struct GraphTensorRef {
    TensorType type = TensorType::F32;
    const void* data = nullptr;
};

struct LlmLayerGraphDesc {
    uint8_t is_recurrent = 0;
    uint32_t slot = 0;
    GraphTensorRef attn_norm;
    GraphTensorRef wq;
    GraphTensorRef wk;
    GraphTensorRef wv;
    GraphTensorRef bq;
    GraphTensorRef bk;
    GraphTensorRef bv;
    GraphTensorRef q_norm;
    GraphTensorRef k_norm;
    GraphTensorRef wo;
    GraphTensorRef ffn_norm;
    GraphTensorRef w_gate;
    GraphTensorRef w_up;
    GraphTensorRef w_down;

    // Optional Qwen3.5 / Qwen4 Gated DeltaNet hybrid & Gemma-2/3 4-Norm tensors
    GraphTensorRef post_attn_norm;
    GraphTensorRef post_ffn_norm;
    float rope_theta = 0.0f; // optional per-layer RoPE theta override (Gemma-3 local/global layers)
    uint32_t sliding_window = 0; // optional per-layer local causal window (0 = full causal; >0 = Gemma-2/3/4, Mistral)
    uint32_t head_dim = 0;       // optional per-layer head_dim override (Gemma-4: 256 vs 512)
    uint32_t ffn_dim = 0;        // optional per-layer FFN width override (Gemma-4: 6144 vs 12288)
    uint32_t rope_dims = 0;      // optional per-layer rotary width override
    int32_t kv_source_slot = -1; // >=0 reuses another layer's KV slot (Gemma-4 shared_kv_layers)
    GraphTensorRef ple_inp_gate;       // Gemma-4 blk.l.inp_gate.weight
    GraphTensorRef ple_proj;           // Gemma-4 blk.l.proj.weight
    GraphTensorRef ple_post_norm;      // Gemma-4 blk.l.post_norm.weight
    GraphTensorRef layer_output_scale; // Gemma-4 blk.l.layer_output_scale.weight
    GraphTensorRef ssm_qkv;
    GraphTensorRef ssm_z;
    GraphTensorRef ssm_qkv_gate;
    GraphTensorRef ssm_alpha;
    GraphTensorRef ssm_beta;
    GraphTensorRef ssm_beta_alpha;
    GraphTensorRef ssm_a;
    GraphTensorRef ssm_dt_bias;
    GraphTensorRef ssm_conv1d;
    GraphTensorRef ssm_norm;
    GraphTensorRef ssm_out;

    // Optional Sparse MoE + Gated Shared Expert (Qwen3.5-MoE / Qwen4-35B-A3B)
    GraphTensorRef ffn_gate_inp;
    GraphTensorRef ffn_gate_exps;
    GraphTensorRef ffn_up_exps;
    GraphTensorRef ffn_gate_up_exps;
    GraphTensorRef ffn_down_exps;
    size_t moe_expert_stride = 0; // >0 for zero-copy OpenBMB `les.moe.layout` expert-major packed carriers
    GraphTensorRef ffn_gate_inp_shexp;
    GraphTensorRef ffn_gate_shexp;
    GraphTensorRef ffn_up_shexp;
    GraphTensorRef ffn_down_shexp;

    // Optional Qwen4 Hyper-Connections & PLE Engram tensors
    GraphTensorRef hc_attn_norm;
    GraphTensorRef hc_attn_down;
    GraphTensorRef hc_attn_up;
    GraphTensorRef hc_attn_inject;
    GraphTensorRef hc_attn_down_inject;
    GraphTensorRef hc_ffn_norm;
    GraphTensorRef hc_ffn_down;
    GraphTensorRef hc_ffn_up;
    GraphTensorRef hc_ffn_inject;
    GraphTensorRef hc_ffn_down_inject;
    GraphTensorRef ple_key;
    GraphTensorRef ple_value;
    GraphTensorRef ple_norm_key;
    GraphTensorRef ple_norm_query;
    GraphTensorRef ple_norm_conv;
    GraphTensorRef ple_conv1d;

    // Optional Qwen4 QSA Sparse Attention Indexer tensors (full-attention layers)
    GraphTensorRef index_q_proj;
    GraphTensorRef index_k_proj;
    GraphTensorRef index_q_norm;
    GraphTensorRef index_k_norm;

    // Optional LiquidAI LFM2 ShortConv hybrid tensors
    GraphTensorRef sc_conv;
    GraphTensorRef sc_in_proj;
    GraphTensorRef sc_out_proj;

    // Optional LastKV (`N -> 1L`) DualSubspaceAdapter / PartialRoPE / Cross-Head `xhdual` tensors
    int32_t lkv_consumer_slot = -1; // -1 = Donor / standard / recurrent; >= 0 = consumer slot
    bool lkv_xhdual = false;
    GraphTensorRef lkv_mk_rope_a;
    GraphTensorRef lkv_mk_rope_b;
    GraphTensorRef lkv_mk_nope;
    GraphTensorRef lkv_mv;
    GraphTensorRef lkv_dynq_w1;
    GraphTensorRef lkv_dynq_w2;
    GraphTensorRef lkv_dynq_w3;
    GraphTensorRef lkv_dyno_w1;
    GraphTensorRef lkv_dyno_wq;
    GraphTensorRef lkv_dyno_w2;
};

struct LlmModelGraphDesc {
    uint32_t n_layers = 0;
    uint32_t hidden_dim = 0;
    uint32_t ffn_dim = 0;
    uint32_t n_heads = 0;
    uint32_t n_kv_heads = 0;
    uint32_t head_dim = 0;
    uint32_t vocab_size = 0;
    float rms_eps = 1e-5f;
    float rope_theta = 10000.0f;
    bool rope_neox = true;
    uint32_t rope_dims = 0;
    uint32_t rope_scaling_type = 0;      // 0 = none, 1 = linear, 2 = yarn
    float rope_scaling_factor = 1.0f;
    uint32_t rope_orig_ctx = 0;
    float rope_yarn_attn_factor = 1.0f;  // mscale (attn_scale *= mscale^2)
    bool use_imrope = false;
    int32_t mrope_sections[4] = {11, 11, 10, 0};
    float scale_depth_factor = 1.0f;
    float logit_scale = 1.0f;
    float attn_scale_override = 0.0f;
    float attn_temp_scale = 0.0f;
    float final_logit_softcap = 0.0f;
    bool ffn_gelu = false;
    bool hybrid_qwen35 = false;
    bool hybrid_lfm2 = false;
    bool is_moe = false;
    bool is_qwen4 = false;
    bool is_gemma4 = false;
    uint32_t gemma4_ple_dim = 0;
    uint32_t gemma4_kv_owned_layers = 0;
    GraphTensorRef gemma4_ple_model_proj;
    GraphTensorRef gemma4_ple_proj_norm;
    GraphTensorRef gemma4_rope_freqs;
    bool has_lastkv = false;
    uint32_t lastkv_donor_slot = 0;
    uint32_t lastkv_rotary_dim = 0;
    uint32_t lastkv_dyn_rank = 0;
    uint32_t lastkv_chunk_size = 0;
    uint32_t lastkv_sink_tokens = 0;
    bool kv_is_q4 = false;
    prt_kv_quant_t kv_quant = PRT_KV_QUANT_Q8_0;
    uint32_t n_deepstack_layers = 0;
    uint32_t ssm_conv_kernel = 4;
    uint32_t ssm_head_k_dim = 128;
    uint32_t ssm_n_k_heads = 16;
    uint32_t ssm_n_v_heads = 16;
    uint32_t ssm_head_v_dim = 128;
    uint32_t n_experts = 0;
    uint32_t n_experts_used = 0;
    uint32_t expert_ffn_dim = 0;
    uint32_t shared_ffn_dim = 0;
    float expert_weights_scale = 1.0f;
    uint32_t hc_mult = 1;
    uint32_t hc_low_rank = 0;
    bool has_ple = false;
    uint32_t ple_layer = 0;
    uint32_t ple_ngram_size = 0;
    uint32_t ple_conv_kernel = 0;
    uint32_t ple_dim = 0;
    uint32_t indexer_n_head = 0;
    uint32_t indexer_head_size = 0;
    uint32_t indexer_top_k = 0;
    uint32_t indexer_kpool = 0;
    const LlmLayerGraphDesc* layers = nullptr;
    GraphTensorRef output_norm;
    GraphTensorRef output_weight;
    GraphTensorRef hc_head_norm;
    GraphTensorRef hc_head_down;
    GraphTensorRef hc_head_up;
    // Optional Qwen4 native blk.40 MTP (Multi-Token Prediction) draft block
    bool has_mtp = false;
    uint32_t mtp_kv_slot = 0;
    LlmLayerGraphDesc mtp_layer {};
    GraphTensorRef mtp_enorm;
    GraphTensorRef mtp_hnorm;
    GraphTensorRef mtp_eh_proj;
    GraphTensorRef mtp_hc_head_norm;
    GraphTensorRef mtp_hc_head_down;
    GraphTensorRef mtp_hc_head_up;
};

struct LlmGraphRunParams {
    QuantizedKVCache* kv_cache = nullptr;
    const float* input_embeds = nullptr;
    const float* ple_emb = nullptr;
    uint32_t batch_m = 0;
    uint32_t start_pos = 0;
    uint32_t rope_base = 0;
    const int32_t* pos_4d = nullptr;
    const float* deepstack_data = nullptr;
    uint32_t deepstack_offset = 0;
    uint32_t deepstack_count = 0;
    uint32_t deepstack_n_layers = 0;
    const uint32_t* active_logit_rows = nullptr;
    uint32_t num_active_logit_rows = 0;
    bool compute_all_logits = false;
    float* out_logits = nullptr;
    // Optional on-GPU greedy argmax: skips 600KB-1MB logit memcpy + CPU scan!
    // When `out_argmax_all_m == true`, writes ALL `batch_m` greedy argmax IDs to `out_argmax_token[0..batch_m-1]`
    // while reading output.weight ONCE across all M tokens!
    uint32_t* out_argmax_token = nullptr;
    bool* out_argmax_computed = nullptr;
    bool out_argmax_all_m = false;
    float* out_rec_step_snapshots = nullptr;
    // Optional Qwen4 MTP outputs & O(1) zero-replay step-0 DeltaNet/PLE snapshots
    float* out_h_nextn = nullptr;          // [batch_m, hc * hidden_dim] pre-head-mixer res_hc
    float* out_normed_hidden = nullptr;    // [batch_m, hidden_dim] pre-LM-head normalized hidden states
    float* rec_step0_snap_buf = nullptr;   // [kv.recurrent_floats()] step-0 DeltaNet snapshot
    float* ple_step0_snap_buf = nullptr;   // [kv.ple_conv_floats()]  step-0 PLE conv snapshot
};

struct Qwen4MtpRunParams {
    QuantizedKVCache* kv_cache = nullptr;
    const float* tok_embeds = nullptr;     // [batch_m, hidden_dim]
    const float* h_in = nullptr;           // [batch_m, hc * hidden_dim]
    uint32_t batch_m = 0;
    uint32_t start_pos = 0;
    uint32_t rope_base = 0;
    float* out_h_nextn = nullptr;          // [batch_m, hc * hidden_dim] (optional)
    bool compute_last_argmax = false;
    uint32_t* out_argmax_token = nullptr;  // single predicted next draft token ID
    float* out_last_logits = nullptr;      // optional [vocab_size] if non-greedy
};

struct VitLayerGraphDesc {
    GraphTensorRef ln1_w, ln1_b;
    GraphTensorRef wq, qb, wk, kb, wv, vb;
    GraphTensorRef wqkv, qkvb;             // Optional fused QKV (Qwen3-VL)
    GraphTensorRef wo, ob;
    GraphTensorRef ln2_w, ln2_b;
    GraphTensorRef fc1_w, fc1_b;
    GraphTensorRef fc2_w, fc2_b;
    // Optional Qwen3-VL DeepStack branch
    GraphTensorRef ds_norm_w, ds_norm_b;
    GraphTensorRef ds_fc1_w, ds_fc1_b;
    GraphTensorRef ds_fc2_w, ds_fc2_b;
    uint32_t ds_fc1_dim = 0;
};

struct VitWinMergerGraphDesc {
    GraphTensorRef ln1_w, ln1_b;
    GraphTensorRef wq, qb, wk, kb, wv, vb;
    GraphTensorRef wo, ob;
    GraphTensorRef ds_ln_w, ds_ln_b;
    GraphTensorRef ds_up_w, ds_up_b;
    GraphTensorRef ds_down_w, ds_down_b;
    uint32_t ds_ffn_dim = 0;
};

struct VitBlockGraphParams {
    const VitLayerGraphDesc* layers = nullptr;
    uint32_t n_layers = 0;
    uint32_t n_tok = 0;
    uint32_t hidden_dim = 0;
    uint32_t ffn_dim = 0;
    uint32_t n_heads = 0;
    float ln_eps = 1e-6f;
    // Optional Qwen3-VL 2D Vision RoPE
    bool use_rope_2d = false;
    uint32_t pos_w = 0;
    uint32_t pos_h = 0;
    uint32_t spatial_merge = 2;
    // Optional trailing post-LayerNorm
    GraphTensorRef post_ln_w, post_ln_b;
    // Input/Output [n_tok, hidden_dim] updated in-place (optional when patch_cols + out_projected are both used)
    float* x_inout = nullptr;
    // Optional DeepStack outputs [n_out, n_ds, llm_hidden_dim] (token-interleaved)
    uint32_t n_deepstack_layers = 0;
    uint32_t llm_hidden_dim = 0;
    float* out_deepstack = nullptr;
    // Optional dirty-RAM upload budget (0 = explicit GPU mode / unbounded; >0 = enforce non-zero-copy ceiling)
    uint64_t gpu_budget_bytes = 0;
    // Optional fused Head Patch Projection (eliminates separate patch GEMM + pos_embd + window-reorder syncs)
    const float* patch_cols = nullptr;      // [n_tok, patch_in_dim]
    const float* pos_embd_host = nullptr;   // optional pre-evaluated [n_tok, hidden_dim] position embedding
    uint32_t patch_in_dim = 0;
    uint32_t patch_reorder_merge = 1;       // >1 (e.g. 2 for Qwen3-VL) permutes patch output into window-major order
    GraphTensorRef patch_w, patch_w1, patch_b;
    // Optional MiniCPM-V 4.7 Intra-ViT 2x2 Window Attention + 4->1 Spatial Downsample Merger
    bool has_win_merger = false;
    uint32_t win_merger_after_layer = 0;
    VitWinMergerGraphDesc win_merger {};
    // Optional fused Trailing Spatial-Merge Multimodal Projector -> out_projected [n_proj_out, llm_hidden_dim]
    uint32_t proj_merge = 0;
    bool proj_pre_merged = false;           // true when tokens are already in (proj_merge x proj_merge) window order
    float proj_ln_eps = 1e-6f;
    GraphTensorRef proj_ln_w, proj_ln_b;
    GraphTensorRef proj_linear_w, proj_linear_b;
    GraphTensorRef proj_up_w, proj_up_b;
    GraphTensorRef proj_down_w, proj_down_b;
    uint32_t proj_up_dim = 0;
    bool proj_gelu_erf = false;
    float* out_projected = nullptr;
    bool writeback_x_inout = false;
};

// Pluggable Hardware Execution Interface (Metal / Vulkan / Clean-Room Arm64 NEON / FP32 Reference)
class ComputeBackend {
public:
    virtual ~ComputeBackend() = default;

    virtual prt_backend_type_t type() const noexcept = 0;
    virtual const char* name() const noexcept = 0;

    // Optional zero-copy registration for page-aligned mmap GGUF weight region
    // (e.g., Metal newBufferWithBytesNoCopy on Unified Memory).
    virtual void register_mmap_weights(const void* base_ptr, size_t byte_len) {
        (void)base_ptr;
        (void)byte_len;
    }

    // True when GPU/compute can read mmap weights directly without copying into anonymous dirty RAM.
    virtual bool supports_zero_copy_weights() const noexcept { return false; }

    // Notify foreground/background state (iOS GPU guard)
    virtual void set_app_foreground(bool is_foreground) noexcept {
        (void)is_foreground;
    }

    // M = 1 decode matrix-vector multiply: y[out_dim] = W[out_dim, in_dim] * x[in_dim]
    virtual void matvec(
        TensorType w_type,
        const void* w_data,
        const float* x,
        float* y,
        uint32_t out_dim,
        uint32_t in_dim,
        StaticArena& scratch
    ) = 0;

    // Fused dual-output M = 1 decode matvec sharing one input vector `x` (single activation quant + single sync barrier):
    // y_a[out_a] = W_a[out_a, in_dim] * x, y_b[out_b] = W_b[out_b, in_dim] * x (same w_type).
    virtual void matvec_pair(
        TensorType w_type,
        const void* w_a,
        const void* w_b,
        const float* x,
        float* y_a,
        float* y_b,
        uint32_t out_a,
        uint32_t out_b,
        uint32_t in_dim,
        StaticArena& scratch
    ) {
        matvec(w_type, w_a, x, y_a, out_a, in_dim, scratch);
        matvec(w_type, w_b, x, y_b, out_b, in_dim, scratch);
    }

    // Fused dual-output batched prefill matmul sharing one activation matrix `x[batch_m, in_dim]`
    // (cuts FastRPC roundtrips in half on Qualcomm QNN HTP for Gate+Up and K+V projections).
    virtual void matmul_pair(
        TensorType w_type,
        const void* w_a,
        const void* w_b,
        const float* x,
        float* y_a,
        float* y_b,
        uint32_t batch_m,
        uint32_t out_a,
        uint32_t out_b,
        uint32_t in_dim,
        StaticArena& scratch
    ) {
        matmul(w_type, w_a, x, y_a, batch_m, out_a, in_dim, scratch);
        matmul(w_type, w_b, x, y_b, batch_m, out_b, in_dim, scratch);
    }

    // Sparse row-subset M = 1 matvec for FSM-constrained LM Head:
    // computes y_sparse_by_id[row_ids[k]] = W[row_ids[k], :] * x ONLY for k in [0, num_rows).
    virtual void matvec_rows(
        TensorType w_type,
        const void* w_data,
        const float* x,
        float* y_sparse_by_id,
        const uint32_t* row_ids,
        uint32_t num_rows,
        uint32_t in_dim,
        StaticArena& scratch
    ) {
        const size_t row_bytes = tensor_row_bytes(w_type, in_dim);
        const auto* base = static_cast<const uint8_t*>(w_data);
        for (uint32_t k = 0; k < num_rows; ++k) {
            const uint32_t rid = row_ids[k];
            matvec(w_type, base + static_cast<size_t>(rid) * row_bytes, x, y_sparse_by_id + rid, 1, in_dim, scratch);
        }
    }

    // Batched multi-expert M = 1 Sparse MoE FFN (fuses all top_k experts' gate/up+SwiGLU and down+accumulate
    // into 2 thread-pool dispatches with single input activation quantization, eliminating 14 barriers/layer!).
    // Returns true if executed natively, false to fall back to per-expert loop.
    struct MoeRoutedDesc {
        TensorType gate_type = TensorType::F32;
        const void* gate_data = nullptr;
        size_t gate_exp_stride = 0;
        TensorType up_type = TensorType::F32;
        const void* up_data = nullptr;
        size_t up_exp_stride = 0;
        TensorType gate_up_type = TensorType::F32;
        const void* gate_up_data = nullptr;
        size_t gate_up_exp_stride = 0;
        TensorType down_type = TensorType::F32;
        const void* down_data = nullptr;
        size_t down_exp_stride = 0;
        uint32_t top_k = 0;
        const uint32_t* expert_ids = nullptr;
        const float* expert_weights = nullptr;
        uint32_t e_ffn = 0;
        uint32_t hidden_dim = 0;
    };

    virtual bool matvec_moe_routed(
        const MoeRoutedDesc& desc,
        const float* x,
        float* y_out,
        StaticArena& scratch
    ) {
        (void)desc; (void)x; (void)y_out; (void)scratch;
        return false;
    }

    // Optional single-call batched multi-token (`batch_m >= 2`) routed MoE FFN offload
    // (e.g., Qualcomm Hexagon HTP single-FastRPC grouped expert dispatch).
    virtual bool matmul_moe_routed_batch(
        const MoeRoutedDesc& desc,
        uint32_t batch_m,
        const float* x_in,
        float* y_accum,
        StaticArena& scratch
    ) {
        (void)desc; (void)batch_m; (void)x_in; (void)y_accum; (void)scratch;
        return false;
    }

    // M >= 1 batched matrix multiply (Prefill, ViT, & Jump-Ahead Micro-Prefill):
    // Y[batch_m, out_dim] = X[batch_m, in_dim] * W^T[in_dim, out_dim]
    virtual void matmul(
        TensorType w_type,
        const void* w_data,
        const float* x,
        float* y,
        uint32_t batch_m,
        uint32_t out_dim,
        uint32_t in_dim,
        StaticArena& scratch
    ) = 0;

    virtual void rmsnorm(
        const float* x,
        const float* weight,
        float* y,
        uint32_t batch_m,
        uint32_t dim,
        float eps
    ) = 0;

    virtual void layernorm(
        const float* x,
        const float* weight,
        const float* bias,
        float* y,
        uint32_t batch_m,
        uint32_t dim,
        float eps
    ) = 0;

    virtual void rope_inplace(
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
    ) = 0;

    // out[i] = silu(gate[i]) * up[i]
    virtual void swiglu(
        const float* gate,
        const float* up,
        float* out,
        uint32_t n
    ) = 0;

    // out[i] = gelu_tanh(gate[i]) * up[i] (Gemma / Gemma-2 / Gemma-3 GeGLU)
    virtual void geglu(
        const float* gate,
        const float* up,
        float* out,
        uint32_t n
    ) {
        if (out != gate) std::memcpy(out, gate, static_cast<size_t>(n) * sizeof(float));
        gelu_inplace(out, n);
        for (uint32_t i = 0; i < n; ++i) out[i] *= up[i];
    }

    virtual void gelu_inplace(
        float* x,
        uint32_t n
    ) = 0;

    // Exact erf-based GELU: 0.5 * x * (1 + erf(x / sqrt(2))) (used by MiniCPM-V 4.7 final projector)
    virtual void gelu_erf_inplace(
        float* x,
        uint32_t n
    ) {
        constexpr float kInvSqrt2 = 0.7071067811865475244f;
        for (uint32_t i = 0; i < n; ++i) {
            const float v = x[i];
            x[i] = 0.5f * v * (1.0f + std::erff(v * kInvSqrt2));
        }
    }

    // Gated DeltaNet recurrent step across Hv value heads (parallelizable & SIMD-friendly, 0 heap allocs).
    // S layout: [Hv][Sv][Sk] (ggml transposed state). Updates S in-place and writes out [Hv * Sv].
    virtual void gated_delta_net_step(
        const float* q,
        const float* k,
        const float* v,
        const float* alpha,
        const float* beta,
        const float* dt_bias,
        const float* a_neg,
        float* S,
        float* out,
        uint32_t Hk,
        uint32_t Hv,
        uint32_t Sk,
        uint32_t Sv,
        float out_scale
    ) {
        for (uint32_t hv = 0; hv < Hv; ++hv) {
            const float bta = 1.0f / (1.0f + std::exp(-beta[hv]));
            const float ab = alpha[hv] + dt_bias[hv];
            const float softplus = (ab > 20.0f) ? ab : std::log1p(std::exp(ab));
            const float decay = std::exp(softplus * a_neg[hv]);
            const float* qd = q + static_cast<size_t>(hv % Hk) * Sk;
            const float* kd = k + static_cast<size_t>(hv % Hk) * Sk;
            const float* vd = v + static_cast<size_t>(hv) * Sv;
            float* Mh = S + static_cast<size_t>(hv) * Sv * Sk;
            float* od = out + static_cast<size_t>(hv) * Sv;
            for (uint32_t j = 0; j < Sv; ++j) {
                float* row = Mh + static_cast<size_t>(j) * Sk;
                float raw_dk = 0.0f;
                for (uint32_t i = 0; i < Sk; ++i) raw_dk += row[i] * kd[i];
                const float delta = (vd[j] - raw_dk * decay) * bta;
                float dq = 0.0f;
                for (uint32_t i = 0; i < Sk; ++i) {
                    const float nv = row[i] * decay + delta * kd[i];
                    row[i] = nv;
                    dq += nv * qd[i];
                }
                od[j] = dq * out_scale;
            }
        }
    }

    // Causal depthwise Conv1D (kernel Kc) + SiLU + state roll for Gated DeltaNet recurrent layers.
    // conv_state: [(Kc-1) * conv_ch] oldest first; cw: [conv_ch * Kc].
    virtual void ssm_conv1d_silu_step(
        const float* xt,
        const float* cw,
        float* conv_state,
        float* out,
        uint32_t conv_ch,
        uint32_t Kc
    ) {
        for (uint32_t c = 0; c < conv_ch; ++c) {
            const float* wc = cw + static_cast<size_t>(c) * Kc;
            float sum = xt[c] * wc[Kc - 1];
            for (uint32_t i = 0; i + 1 < Kc; ++i) sum += conv_state[static_cast<size_t>(i) * conv_ch + c] * wc[i];
            out[c] = sum / (1.0f + std::exp(-sum));
        }
        if (Kc > 2) std::memmove(conv_state, conv_state + conv_ch, static_cast<size_t>(Kc - 2) * conv_ch * sizeof(float));
        if (Kc > 1) std::memcpy(conv_state + static_cast<size_t>(Kc - 2) * conv_ch, xt, static_cast<size_t>(conv_ch) * sizeof(float));
    }

    // Per-head gated RMSNorm: out[h, j] = RMSNorm(out[h, :]) * weight[j] * SiLU(z[h, j])
    virtual void gated_rmsnorm_silu(
        float* inout,
        const float* z,
        const float* weight,
        uint32_t n_heads,
        uint32_t head_dim,
        float eps
    ) {
        for (uint32_t h = 0; h < n_heads; ++h) {
            float* od = inout + static_cast<size_t>(h) * head_dim;
            const float* zd = z + static_cast<size_t>(h) * head_dim;
            float ss = 0.0f;
            for (uint32_t j = 0; j < head_dim; ++j) ss += od[j] * od[j];
            const float inv = 1.0f / std::sqrt(ss / static_cast<float>(head_dim) + eps);
            for (uint32_t j = 0; j < head_dim; ++j) {
                const float zv = zd[j];
                od[j] = od[j] * inv * weight[j] * (zv / (1.0f + std::exp(-zv)));
            }
        }
    }

    // In-place sigmoid gate: y[i] *= sigmoid(gate[i])
    virtual void mul_sigmoid_inplace(
        float* y,
        const float* gate,
        uint32_t n
    ) {
        for (uint32_t i = 0; i < n; ++i) {
            y[i] *= 1.0f / (1.0f + std::exp(-gate[i]));
        }
    }

    // Exact 4x4 per-window multi-head self-attention for MiniCPM-V 4.7 ViT merger (n_win * 4 tokens).
    virtual void vit_window_attn_4x4(
        const float* q,
        const float* k,
        const float* v,
        float* out,
        uint32_t n_win,
        uint32_t n_heads,
        uint32_t head_dim,
        float scale
    ) {
        const uint32_t vh = n_heads * head_dim;
        for (uint32_t w = 0; w < n_win; ++w) {
            const size_t base_t = static_cast<size_t>(w) * 4;
            for (uint32_t h = 0; h < n_heads; ++h) {
                const uint32_t hoff = h * head_dim;
                for (uint32_t i = 0; i < 4; ++i) {
                    const float* qi = q + (base_t + i) * vh + hoff;
                    float s[4];
                    float max_s = -1e30f;
                    for (uint32_t j = 0; j < 4; ++j) {
                        const float* kj = k + (base_t + j) * vh + hoff;
                        float dot = 0.0f;
                        for (uint32_t d = 0; d < head_dim; ++d) dot += qi[d] * kj[d];
                        s[j] = dot * scale;
                        if (s[j] > max_s) max_s = s[j];
                    }
                    float sum = 0.0f;
                    for (uint32_t j = 0; j < 4; ++j) { s[j] = std::exp(s[j] - max_s); sum += s[j]; }
                    const float inv = 1.0f / sum;
                    float* oi = out + (base_t + i) * vh + hoff;
                    for (uint32_t d = 0; d < head_dim; ++d) oi[d] = 0.0f;
                    for (uint32_t j = 0; j < 4; ++j) {
                        const float wj = s[j] * inv;
                        const float* vj = v + (base_t + j) * vh + hoff;
                        for (uint32_t d = 0; d < head_dim; ++d) oi[d] += wj * vj[d];
                    }
                }
            }
        }
    }

    // Bidirectional multi-head self-attention for ViT layers: Q,K,V,Out [n_tok, n_heads * head_dim].
    virtual void vit_bidirectional_attn(
        const float* q,
        const float* k,
        const float* v,
        float* out,
        uint32_t n_tok,
        uint32_t n_heads,
        uint32_t head_dim,
        float scale,
        StaticArena& scratch
    );

    // Optional per-layer local causal sliding-window override (0 = full causal; >0 = Gemma-2/3 / Mistral SWA)
    uint32_t attn_sliding_window_ = 0;
    bool attn_skip_kv_write_ = false;
    void set_attention_sliding_window(uint32_t window) noexcept { attn_sliding_window_ = window; }
    void set_attention_skip_kv_write(bool skip) noexcept { attn_skip_kv_write_ = skip; }

    // Causal Grouped-Query Attention reading directly from Q8_0 QuantizedKVCache.
    // Appends the new [batch_m, n_kv_heads, head_dim] K/V slices at start_pos..start_pos+batch_m-1.
    virtual void gqa_attention_q8kv(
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
    ) = 0;

    // Fused zero-copy image preprocessing:
    // Converts RGBA/BGRA/RGB/NV12 -> resized [target_h, target_w, 3] RGB normalized float tensor
    // and computes 64-bit patch hashes for each (patch_size x patch_size) patch for template caching.
    virtual void preprocess_image_fused(
        const prt_image_view_t& src,
        uint32_t target_w,
        uint32_t target_h,
        uint32_t patch_size,
        const float mean_rgb[3],
        const float inv_std_rgb[3],
        float* out_chw_rgb,
        uint64_t* out_patch_hashes
    ) = 0;

    // Benchmark N back-to-back Q4_0 GEMV dispatches per step (on GPU backends, encodes
    // `layers_per_step` dispatches into a single command buffer to measure true multi-layer
    // pipelined throughput and hardware GPU kernel timestamp). Returns wall-clock ms/op.
    virtual double benchmark_pipelined_q4_0_gemv(
        const void* w_data,
        const float* x,
        float* y,
        uint32_t out_dim,
        uint32_t in_dim,
        uint32_t layers_per_step,
        uint32_t steps,
        StaticArena& scratch,
        double* out_pure_device_ms_per_op = nullptr
    ) {
        for (uint32_t s = 0; s < steps; ++s) {
            for (uint32_t l = 0; l < layers_per_step; ++l) {
                matvec(TensorType::Q4_0, w_data, x, y, out_dim, in_dim, scratch);
            }
        }
        if (out_pure_device_ms_per_op) *out_pure_device_ms_per_op = 0.0;
        return 0.0;
    }

    // Optional whole-model single-command-buffer fused execution (e.g. Vulkan resident weight graph).
    virtual bool prepare_llm_graph(
        const LlmModelGraphDesc&,
        uint32_t,
        uint32_t,
        uint64_t
    ) {
        return false;
    }

    virtual bool forward_llm_graph(
        const void*,
        const float*,
        uint32_t,
        uint32_t,
        const uint32_t*,
        float*,
        float* = nullptr
    ) {
        return false;
    }

    virtual bool forward_llm_unified_graph(const LlmGraphRunParams&) {
        return false;
    }

    virtual bool forward_qwen4_mtp_graph(const Qwen4MtpRunParams&) {
        return false;
    }

    virtual bool forward_vit_block_graph(const VitBlockGraphParams&) {
        return false;
    }

    virtual void invalidate_llm_graph(const void*) noexcept {}

    virtual bool has_active_llm_graph_session(const void*) const noexcept {
        return false;
    }

    virtual void sync_llm_graph_to_host_kv(QuantizedKVCache*) noexcept {}

    virtual void notify_host_kv_mutated(const QuantizedKVCache*) noexcept {}
};

// Optional Fixed-Shape NPU Vision Offload Interface (Apple CoreML ANE / Qualcomm QNN HTP Plugin)
class VisionAccelerator {
public:
    virtual ~VisionAccelerator() = default;
    virtual prt_vision_accel_t type() const noexcept = 0;
    virtual const char* name() const noexcept = 0;
    virtual bool is_available() const noexcept = 0;

    // Encode a preprocessed [3, image_size, image_size] CHW normalized image slice
    // directly into [num_visual_tokens, llm_hidden_dim] projected visual embeddings on NPU.
    virtual bool encode_fixed_slice(
        const float* chw_rgb,
        uint32_t image_size,
        float* out_visual_embeds,
        uint32_t num_visual_tokens,
        uint32_t llm_hidden_dim
    ) = 0;
};

// Factory declarations
std::unique_ptr<ComputeBackend> create_cpu_ref_backend();
std::unique_ptr<ComputeBackend> create_arm_neon_cpu_backend(uint32_t num_threads = 0);
inline std::unique_ptr<ComputeBackend> create_kleidiai_cpu_backend(uint32_t num_threads = 0) {
    return create_arm_neon_cpu_backend(num_threads);
}
std::unique_ptr<ComputeBackend> create_metal_backend(ComputeBackend* cpu_fallback);
std::unique_ptr<ComputeBackend> create_vulkan_backend(ComputeBackend* cpu_fallback);

std::unique_ptr<VisionAccelerator> create_coreml_ane_accelerator(const char* mlmodelc_path);
std::unique_ptr<VisionAccelerator> create_qnn_htp_plugin_accelerator(const char* plugin_so_path);
std::unique_ptr<ComputeBackend> maybe_wrap_qnn_htp_llm_backend(
    std::unique_ptr<ComputeBackend> cpu_inner,
    const char* plugin_spec
);
void register_qnn_htp_inproc_callbacks_for_test(
    int (*init_fn)(const char*),
    int (*encode_fn)(const float*, uint32_t, float*, uint32_t, uint32_t),
    void (*shutdown_fn)(void)
) noexcept;

} // namespace pocketrt
