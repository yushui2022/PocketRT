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
    float scale_depth_factor = 1.0f;
    float logit_scale = 1.0f;
    const LlmLayerGraphDesc* layers = nullptr;
    GraphTensorRef output_norm;
    GraphTensorRef output_weight;
};

// Pluggable Hardware Execution Interface (Metal / Vulkan / Arm KleidiAI-NEON / FP32 Reference)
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
        bool neox_style
    ) = 0;

    // out[i] = silu(gate[i]) * up[i]
    virtual void swiglu(
        const float* gate,
        const float* up,
        float* out,
        uint32_t n
    ) = 0;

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
        float*
    ) {
        return false;
    }

    virtual void invalidate_llm_graph(const void*) noexcept {}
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
std::unique_ptr<ComputeBackend> create_kleidiai_cpu_backend(uint32_t num_threads = 0);
std::unique_ptr<ComputeBackend> create_metal_backend(ComputeBackend* cpu_fallback);
std::unique_ptr<ComputeBackend> create_vulkan_backend(ComputeBackend* cpu_fallback);

std::unique_ptr<VisionAccelerator> create_coreml_ane_accelerator(const char* mlmodelc_path);
std::unique_ptr<VisionAccelerator> create_qnn_htp_plugin_accelerator(const char* plugin_so_path);

} // namespace pocketrt
