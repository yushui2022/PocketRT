#include "../../core/internal/backend_iface.hpp"
#include "../../core/runtime/memory_budget.hpp"

#if defined(__APPLE__)
#include <TargetConditionals.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <CoreVideo/CoreVideo.h>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <mutex>
#include <string>
#include <vector>
#include <zlib.h>

namespace pocketrt {

namespace {

#include "metal_kernels_packed.inc"

// Host mirrors of MSL constant parameter structs
struct MvParamsHost {
    uint64_t w_off, b_off, rms_off;
    uint32_t batch_m, out_dim, in_dim, mode;
    float scale, rms_eps;
};
struct GateUpParamsHost {
    uint64_t wg_off, wu_off, rms_off;
    uint32_t batch_m, out_dim, in_dim;
    float rms_eps;
};
struct SparseMvParamsHost {
    uint64_t w_off;
    uint32_t num_rows, in_dim;
    float scale;
};
struct LmArgmaxParamsHost {
    uint64_t w_off, rms_off;
    uint32_t vocab_size, in_dim, row_stride, batch_m;
    float scale;
};
struct RmsParamsHost { uint64_t w_off; uint32_t batch_m, dim; float eps; uint32_t add_res; float res_scale; };
struct QkRopeKvParamsHost {
    uint64_t qn_off, kn_off, k_layer_off, v_layer_off;
    uint32_t batch_m, start_pos, nh, nkv, hd, rope_dims, rope_base, flags;
    int32_t sec0, sec1, sec2, sect_dims;
    float theta, eps;
    uint32_t rope_scaling_type, rope_orig_ctx;
    float rope_scaling_factor;
    float attn_temp_scale;
};
struct GqaParamsHost {
    uint64_t k_layer_off, v_layer_off;
    uint32_t batch_m, start_pos, n_heads, n_kv_heads, head_dim, is_q4;
    float scale;
};
struct G4PleCombineParamsHost {
    uint64_t norm_off;
    uint32_t batch_m, n_layers, ple_d;
    float prj_eps, tok_sc, prj_sc;
};
struct G4PleGateParamsHost { uint32_t batch_m, n_layers, layer_idx, ple_d; };
struct G4ScaleParamsHost { uint64_t scale_off; uint32_t n_el; };
struct G4QkParamsHost {
    uint64_t qn_off, kn_off, rf_off, k_layer_off, v_layer_off;
    uint32_t batch_m, start_pos, nh, nkv, l_hd, slot_hd, rope_dims, rf_n, flags;
    float theta, eps;
};
struct G4GqaParamsHost {
    uint64_t k_layer_off, v_layer_off;
    uint32_t batch_m, start_pos, n_heads, n_kv_heads, l_hd, slot_hd, kv_mode;
    float scale;
};
struct TwoZoneWriteParamsHost {
    uint64_t k_layer_off, hot_k_layer_off, hot_v_layer_off, pin_k_layer_off, pin_v_layer_off, pos_to_pin_off, quest_layer_off;
    uint32_t batch_m, start_pos, n_kv_heads, head_dim, hot_ring_cap, first_page, num_pages;
};
struct Gqa2ZoneParamsHost {
    uint64_t k_layer_off, v_layer_off, hot_k_layer_off, hot_v_layer_off, pin_k_layer_off, pin_v_layer_off, pos_to_pin_off, quest_layer_off;
    uint32_t batch_m, start_pos, n_heads, n_kv_heads, head_dim, hot_window, hot_ring_cap, hot_valid_floor, hot_max_written_end, quest_far_page_budget;
    float scale;
    uint32_t _pad0;
};
struct LastKvGqaParamsHost {
    uint64_t donor_k_off, donor_v_off;
    uint64_t cons_k_sink_off, cons_v_sink_off;
    uint64_t cons_k_ring_off, cons_v_ring_off;
    uint64_t cons_k_pin_off,  cons_v_pin_off;
    uint64_t cons_pin_map_off;
    uint64_t hot_k_off, hot_v_off, pin_k_off, pin_v_off, hot_pin_map_off;
    uint64_t mk_rope_a_off, mk_rope_b_off, mk_nope_off, mv_off;
    uint64_t dynq_w1_off, dynq_w2_off, dynq_w3_off;
    uint64_t dyno_w1_off, dyno_wq_off, dyno_w2_off;
    uint32_t batch_m, start_pos, n_heads, n_kv_heads, head_dim;
    uint32_t kv_mode, is_2zone, xhdual;
    uint32_t chunk_size, sink_tokens, cons_ring_cap, cons_valid_floor, cons_max_written_end;
    uint32_t pinned_len, max_seq_len, rotary_dim, dyn_rank, ad_types;
    uint32_t hot_window, hot_ring_cap, hot_valid_floor, hot_max_written_end;
    uint32_t use_donor_qsa, kpool, n_top_pool;
    float    scale;
};
struct LastKvStoreParamsHost {
    uint64_t cons_k_sink_off, cons_v_sink_off;
    uint64_t cons_k_ring_off, cons_v_ring_off;
    uint64_t cons_k_pin_off,  cons_v_pin_off;
    uint64_t cons_pin_map_off;
    uint32_t batch_m, start_pos, n_kv_heads, head_dim, sink_tokens, cons_ring_cap, _pad0, _pad1;
};
struct MulSigGateParamsHost { uint32_t batch_m, nh, hd; };
struct DeepStackParamsHost { uint32_t batch_offset, count, n_layers, layer_idx, hidden_dim; };
struct Lfm2ConvParamsHost {
    uint64_t cw_off, cs_off;
    uint32_t batch_m, H, Kc, save_snap;
    uint64_t snap_layer_off, snap_step_stride;
};
struct Q35ConvL2ParamsHost {
    uint64_t cw_off, cs_off;
    uint32_t batch_m, conv_ch, Kc, Hk, Hv, Sk, Sv, src_stride, save_step0;
    float eps;
};
struct Q35DeltaFusedParamsHost {
    uint64_t s_off, dt_off, a_off, nw_off;
    uint32_t batch_m, conv_ch, Hk, Hv, Sk, Sv, ab_stride, alpha_col_off, save_step0;
    float out_scale, eps;
};
struct Q35GatedNormParamsHost {
    uint64_t nw_off;
    uint32_t batch_m, Hv, Sv, z_stride, z_col_off, use_sigmoid;
    float eps;
};
struct MoeTopkParamsHost { uint32_t batch_m, n_exp, top_k; float weight_scale; };
struct MoeGateUpParamsHost {
    uint64_t wg_off, wu_off, wg_exp_stride, wu_exp_stride, wg_row_stride, wu_row_stride;
    uint32_t batch_m, top_k, e_ffn, h;
};
struct MoeDownParamsHost {
    uint64_t wd_off, wd_exp_stride, wd_row_stride;
    uint32_t batch_m, top_k, e_ffn, h, has_shared, has_shared_gate, add_residual;
    float res_scale;
};
struct HcInitParamsHost { uint32_t batch_m, hc, h; };
struct HcNormParamsHost { uint64_t w_off; uint32_t batch_m, hc, h; float eps; };
struct HcSplitSiluParamsHost { uint32_t batch_m, hc_lr, hc, has_inj; };
struct HcGateCollapseParamsHost { uint32_t batch_m, hc, h; float inv_hc; };
struct HcCombineParamsHost { uint32_t batch_m, hc, h, inj_stride, inj_col_off; };
struct HcUpCollapseParamsHost { uint64_t wu_off; uint32_t batch_m, hc, h, hc_lr, raw_stride; float inv_hc; };
struct PleGateParamsHost { uint32_t batch_m, hc, h; float inv_sqrt_h; };
struct PleConvParamsHost { uint64_t cw_off; uint32_t batch_m, hc_dim, kern, dil, hist, cw_is_f16, save_step0; };
struct QsaKrawParamsHost { uint64_t raw_layer_off; uint32_t batch_m, start_pos, idx_dim; };
struct QsaKpoolParamsHost {
    uint64_t raw_layer_off, pool_layer_off, kn_off;
    uint32_t p_first, n_new, kpool, idx_dim, rope_dims;
    int32_t  rope_delta;
    float theta, eps;
    uint32_t rope_scaling_type, rope_orig_ctx;
    float rope_scaling_factor;
    uint32_t _pad0;
};
struct QsaQnormParamsHost {
    uint64_t qn_off;
    uint32_t batch_m, idx_nh, idx_dim, rope_dims, rope_base;
    float theta, eps;
    uint32_t rope_scaling_type, rope_orig_ctx;
    float rope_scaling_factor;
};
struct QsaTopkParamsHost {
    uint64_t pool_layer_off;
    uint32_t batch_m, start_pos, idx_nh, idx_dim, kpool, n_top_pool, max_pools;
    float inv_sqrt_dim;
};
struct GqaQsaParamsHost {
    uint64_t k_layer_off, v_layer_off;
    uint32_t batch_m, start_pos, n_heads, n_kv_heads, head_dim, is_q4, kpool, n_top_pool;
    float scale;
};
struct MtpEhParamsHost { uint64_t enorm_off, hnorm_off; uint32_t batch_m, hc, h; float eps; };
struct LayerNormParamsHost { uint64_t w_off, b_off; uint32_t batch_m, dim; float eps; };
struct VitQkvRope2DParamsHost { uint32_t n_tok, n_heads, head_dim, pos_w, merge, use_rope_2d; };
struct VitAttnParamsHost { uint32_t n_tok, n_heads, head_dim; float scale; };
struct VitSpatialParamsHost { uint32_t op, n_elems, vh, pos_w, scale; };

static constexpr uint32_t kNumSpecTypes = 15u;
static int tensor_type_to_slot(TensorType t) noexcept {
    switch (t) {
        case TensorType::F32:    return 0;
        case TensorType::F16:    return 1;
        case TensorType::Q4_0:   return 2;
        case TensorType::Q8_0:   return 3;
        case TensorType::Q4_K:   return 4;
        case TensorType::Q6_K:   return 5;
        case TensorType::BF16:   return 6;
        case TensorType::Q4_1:   return 7;
        case TensorType::Q5_0:   return 8;
        case TensorType::Q5_K:   return 9;
        case TensorType::Q2_K:   return 10;
        case TensorType::Q3_K:   return 11;
        case TensorType::IQ4_NL: return 12;
        case TensorType::IQ4_XS: return 13;
        case TensorType::Q5_1:   return 14;
        case TensorType::I8:     return -1;
    }
    return -1;
}
static uint32_t slot_to_wt_code(int slot) noexcept {
    static constexpr uint32_t kCodes[kNumSpecTypes] = { 0u, 1u, 2u, 8u, 12u, 14u, 30u, 3u, 6u, 13u, 10u, 11u, 20u, 23u, 7u };
    return (slot >= 0 && slot < int(kNumSpecTypes)) ? kCodes[slot] : 0u;
}

} // namespace

class MetalBackend final : public ComputeBackend {
public:
    explicit MetalBackend(ComputeBackend* fallback)
        : fallback_(fallback),
          hybrid_dispatch_(fallback != nullptr) {
        if (!fallback_) {
            owned_fallback_ = create_cpu_ref_backend();
            fallback_ = owned_fallback_.get();
        }
    }

    bool init() {
        @autoreleasepool {
            device_ = MTLCreateSystemDefaultDevice();
            if (!device_) return false;
            queue_ = [device_ newCommandQueue];
            if (!queue_) return false;

            NSError* err = nil;
            MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
#if (defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000) || \
    (defined(__IPHONE_OS_VERSION_MAX_ALLOWED) && __IPHONE_OS_VERSION_MAX_ALLOWED >= 180000)
            if (@available(macOS 15.0, iOS 18.0, *)) {
                opts.mathMode = MTLMathModeFast;
            }
#else
            opts.fastMathEnabled = YES;
#endif
            std::string msl_src(kMetalSourceUncompressedLen, '\0');
            uLongf dst_len = static_cast<uLongf>(kMetalSourceUncompressedLen);
            if (uncompress(reinterpret_cast<Bytef*>(msl_src.data()), &dst_len,
                           kMetalSourceZlib, static_cast<uLong>(kMetalSourceCompressedLen)) != Z_OK) {
                return false;
            }
            NSString* src = [[NSString alloc] initWithBytes:msl_src.data()
                                                     length:dst_len
                                                   encoding:NSUTF8StringEncoding];
            library_ = [device_ newLibraryWithSource:src options:opts error:&err];
            if (!library_) return false;

            // Only compile tiny core non-specialized PSOs eagerly; specialize GEMM/Sparse/LMHead/GQA/RMS-Fused LAZILY
            // per model during prepare_llm_graph() -> fast load_ms & minimal shader compiler footprint!
            pso_q4_0_mv_[0]  = make_pso_rms(@"prt_q4_0_mv4", false);
            pso_q4_0_gu_[0]  = make_pso_rms(@"prt_q4_0_gate_up_swiglu", false);
            pso_q8_0_mv_[0]  = make_pso_rms(@"prt_q8_0_mv4", false);
            pso_q8_0_gu_[0]  = make_pso_rms(@"prt_q8_0_gate_up_swiglu", false);
            pso_q4_k_mv_[0]  = make_pso_rms(@"prt_q4_k_mv2", false);
            pso_q4_k_gu_[0]  = make_pso_rms(@"prt_q4_k_gate_up_swiglu", false);
            pso_q6_k_mv_[0]  = make_pso_rms(@"prt_q6_k_mv2", false);
            pso_rmsnorm_     = make_pso(@"prt_rmsnorm");
            pso_qk_rope_kv_  = make_pso(@"prt_qk_norm_rope_kv");
            pso_swiglu_      = make_pso(@"prt_swiglu");
            pso_mul_sig_ig_  = make_pso(@"prt_mul_sigmoid_interleaved");
            pso_ds_add_      = make_pso(@"prt_deepstack_add");
            pso_lfm2_conv_   = make_pso(@"prt_lfm2_shortconv");
            pso_q35_convl2_  = make_pso(@"prt_q35_conv_silu_l2norm");
            pso_q35_dmulti_  = make_pso(@"prt_q35_delta_net_multi");
            pso_q35_gnorm_   = make_pso(@"prt_q35_gated_rmsnorm_silu");
            pso_argmax_s2_   = make_pso(@"prt_argmax_s2_256");
            pso_img_         = make_pso(@"prt_preprocess_image_fused");

            if (!pso_q4_0_mv_[0] || !pso_q8_0_mv_[0] || !pso_q4_k_mv_[0] || !pso_q6_k_mv_[0] ||
                !pso_rmsnorm_ || !pso_qk_rope_kv_ || !pso_argmax_s2_ || !pso_img_) {
                return false;
            }
            return true;
        }
    }

    prt_backend_type_t type() const noexcept override { return PRT_BACKEND_METAL; }
    const char* name() const noexcept override { return "Apple-Metal-UnifiedMemory-Simdgroup"; }
    bool supports_zero_copy_weights() const noexcept override { return !mmap_regions_.empty(); }

    void set_app_foreground(bool fg) noexcept override {
        is_foreground_.store(fg, std::memory_order_relaxed);
        if (!fg) {
            std::lock_guard<std::mutex> lk(gpu_mu_);
            vit_scratch_buf_ = nil;
            vit_scratch_cap_ = 0;
        }
    }

    void register_mmap_weights(const void* base_ptr, size_t byte_len) override {
        @autoreleasepool {
            if (!base_ptr || byte_len == 0 || !device_) return;
            const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(base_ptr);
            const size_t page_sz = 16384;
            const uintptr_t aligned_addr = raw_addr & ~(static_cast<uintptr_t>(page_sz - 1));
            const size_t prefix = static_cast<size_t>(raw_addr - aligned_addr);
            const size_t aligned_len = (byte_len + prefix + page_sz - 1) & ~(page_sz - 1);
            if (aligned_len > static_cast<size_t>([device_ maxBufferLength])) {
                return;
            }

            for (auto& reg : mmap_regions_) {
                if (reg.base == reinterpret_cast<const uint8_t*>(aligned_addr) && reg.len == aligned_len) return;
            }
            id<MTLBuffer> buf = [device_ newBufferWithBytesNoCopy:reinterpret_cast<void*>(aligned_addr)
                                                           length:aligned_len
                                                          options:(MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked)
                                                      deallocator:nil];
            if (buf) {
                mmap_regions_.push_back({reinterpret_cast<const uint8_t*>(aligned_addr), aligned_len, buf});
            }
        }
    }

    // ========================================================================
    // Whole-Model Concurrent Single-MTLCommandBuffer Fused Unified Graph
    // ========================================================================
    bool prepare_llm_graph(
        const LlmModelGraphDesc& desc,
        uint32_t max_context_tokens,
        uint32_t max_batch_tokens,
        uint64_t /*max_gpu_budget_bytes*/
    ) override {
        const bool has_out_norm = desc.is_qwen4
            ? (desc.hc_head_norm.data && desc.hc_head_down.data && desc.hc_head_up.data)
            : (desc.output_norm.data != nullptr);
        if (!device_ || desc.n_layers == 0 || !desc.layers || !has_out_norm || !desc.output_weight.data) {
            return false;
        }
        id<MTLBuffer> main_wbuf = nil;
        uint64_t dummy_off = 0;
        if (!resolve_weight_ptr(desc.output_weight.data, 16, main_wbuf, dummy_off) || !main_wbuf) {
            return false;
        }
        auto check_ref = [&](const GraphTensorRef& r, bool required) -> bool {
            if (!r.data) return !required;
            id<MTLBuffer> b = nil;
            uint64_t off = 0;
            if (!resolve_weight_ptr(r.data, 4, b, off) || b != main_wbuf) return false;
            return true;
        };
        auto check_linear = [&](const GraphTensorRef& r, uint32_t in_d, bool required) -> bool {
            if (!check_ref(r, required)) return false;
            if (!r.data) return true;
            return linear_supported(r.type, in_d);
        };

        const uint32_t h   = desc.hidden_dim;
        const uint32_t ffn = std::max({desc.ffn_dim, desc.expert_ffn_dim, desc.shared_ffn_dim});
        const uint32_t hd  = desc.head_dim;
        const uint32_t nh  = desc.n_heads;
        const uint32_t nkv = desc.n_kv_heads;
        const uint32_t q_dim = nh * hd;
        const uint32_t kv_dim = nkv * hd;
        const uint32_t hc = desc.is_qwen4 ? desc.hc_mult : 1u;
        const uint32_t hc_dim = hc * h;
        const uint32_t hc_lr = desc.hc_low_rank;
        if ((hd % 32u) != 0 || hd > (desc.is_gemma4 ? 512u : 256u)) return false;
        if (desc.is_gemma4 && (desc.has_lastkv || desc.kv_quant == PRT_KV_QUANT_TURBO3_2ZONE)) return false;
        if (desc.is_gemma4 && desc.gemma4_ple_dim > 0u) {
            if (!check_linear(desc.gemma4_ple_model_proj, h, true) ||
                !check_ref(desc.gemma4_ple_proj_norm, true)) return false;
        }
        if (desc.is_gemma4 && desc.gemma4_rope_freqs.data && !check_ref(desc.gemma4_rope_freqs, false)) return false;
        if (!check_linear(desc.output_weight, h, true)) return false;
        if (desc.is_qwen4) {
            if (hc == 0 || hc > 8u || hc_lr == 0) return false;
            if (!check_ref(desc.hc_head_norm, true) ||
                !check_linear(desc.hc_head_down, hc_dim, true) ||
                !check_linear(desc.hc_head_up, hc_lr, true)) return false;
        } else {
            if (!check_ref(desc.output_norm, true)) return false;
        }

        const uint32_t conv_ch = desc.hybrid_lfm2
            ? h : (2u * desc.ssm_n_k_heads * desc.ssm_head_k_dim + desc.ssm_n_v_heads * desc.ssm_head_v_dim);
        const uint32_t value_dim = desc.ssm_n_v_heads * desc.ssm_head_v_dim;
        if ((desc.hybrid_qwen35 || desc.is_qwen4) &&
            ((desc.ssm_head_k_dim % 32u) != 0 || desc.ssm_head_k_dim > 256u ||
             (desc.ssm_head_v_dim % 32u) != 0 || desc.ssm_head_v_dim > 256u ||
             desc.ssm_conv_kernel > 7u)) {
            return false;
        }
        if (desc.hybrid_lfm2 && desc.ssm_conv_kernel > 5u) return false;
        if (desc.has_lastkv && desc.lastkv_dyn_rank > 128u) return false;
        auto check_lkv_ad = [&](const GraphTensorRef& r) -> bool {
            if (!r.data) return true;
            if (r.type != TensorType::F32 && r.type != TensorType::F16 && r.type != TensorType::BF16) return false;
            return check_ref(r, false);
        };
        if (desc.is_moe && (desc.n_experts == 0 || desc.n_experts > 512u || desc.n_experts_used == 0 || desc.n_experts_used > 16u)) {
            return false;
        }
        if (desc.has_ple) {
            const uint32_t hist = (desc.ple_conv_kernel > 0 ? (desc.ple_conv_kernel - 1u) : 0u) * desc.ple_ngram_size;
            if (desc.ple_conv_kernel == 0 || desc.ple_conv_kernel > 8u || hist > 16u) return false;
        }

        bool used_types[kNumSpecTypes] = { false };
        bool used_moe_gu[kNumSpecTypes][kNumSpecTypes] = { { false } };
        bool used_moe_dn[kNumSpecTypes] = { false };
        auto mark_type = [&](const GraphTensorRef& r) {
            if (!r.data) return;
            int sl = tensor_type_to_slot(r.type);
            if (sl >= 0) used_types[sl] = true;
        };

        std::vector<LlmLayerGraphDesc> layers_copy(desc.layers, desc.layers + desc.n_layers);
        mark_type(desc.output_weight);
        if (desc.is_qwen4) { mark_type(desc.hc_head_down); mark_type(desc.hc_head_up); }
        if (desc.is_gemma4 && desc.gemma4_ple_dim > 0u) mark_type(desc.gemma4_ple_model_proj);
        bool any_merged_qkvz = false;
        for (uint32_t l = 0; l < desc.n_layers; ++l) {
            const auto& lw = layers_copy[l];
            if (desc.is_qwen4) {
                if (desc.has_ple && l == desc.ple_layer) {
                    if (!check_linear(lw.ple_key, desc.ple_dim, true) ||
                        !check_linear(lw.ple_value, desc.ple_dim, true) ||
                        !check_ref(lw.ple_norm_key, true) || !check_ref(lw.ple_norm_query, true) ||
                        !check_ref(lw.ple_norm_conv, true) || !check_ref(lw.ple_conv1d, true)) return false;
                    mark_type(lw.ple_key); mark_type(lw.ple_value);
                }
                auto check_hc_pair = [&](const GraphTensorRef& hn, const GraphTensorRef& hd_w,
                                         const GraphTensorRef& hu, const GraphTensorRef& hi,
                                         const GraphTensorRef& hdi) -> bool {
                    if (!check_ref(hn, true) || !check_linear(hu, hc_lr, true)) return false;
                    if (hdi.data) {
                        if (!check_linear(hdi, hc_dim, true)) return false;
                        mark_type(hdi);
                    } else {
                        if (!check_linear(hd_w, hc_dim, true) || !check_linear(hi, hc_dim, true)) return false;
                        mark_type(hd_w); mark_type(hi);
                    }
                    mark_type(hu);
                    return true;
                };
                if (!check_hc_pair(lw.hc_attn_norm, lw.hc_attn_down, lw.hc_attn_up, lw.hc_attn_inject, lw.hc_attn_down_inject)) return false;
                if (!check_hc_pair(lw.hc_ffn_norm,  lw.hc_ffn_down,  lw.hc_ffn_up,  lw.hc_ffn_inject,  lw.hc_ffn_down_inject))  return false;
            } else {
                if (!check_ref(lw.attn_norm, true)) return false;
            }

            if (desc.hybrid_qwen35 || desc.is_qwen4) {
                if (!desc.is_qwen4 && !check_ref(lw.post_attn_norm, true)) return false;
                if (lw.is_recurrent) {
                    if (lw.ssm_qkv_gate.data) {
                        if (!check_linear(lw.ssm_qkv_gate, h, true)) return false;
                        mark_type(lw.ssm_qkv_gate);
                        any_merged_qkvz = true;
                    } else {
                        if (!check_linear(lw.ssm_qkv, h, true) || !check_linear(lw.ssm_z, h, true)) return false;
                        mark_type(lw.ssm_qkv); mark_type(lw.ssm_z);
                    }
                    if (lw.ssm_beta_alpha.data) {
                        if (!check_linear(lw.ssm_beta_alpha, h, true)) return false;
                        mark_type(lw.ssm_beta_alpha);
                    } else {
                        if (!check_linear(lw.ssm_alpha, h, true) || !check_linear(lw.ssm_beta, h, true)) return false;
                        mark_type(lw.ssm_alpha); mark_type(lw.ssm_beta);
                    }
                    if (!check_ref(lw.ssm_a, true) || !check_ref(lw.ssm_dt_bias, true) ||
                        !check_ref(lw.ssm_conv1d, true) || !check_ref(lw.ssm_norm, true) ||
                        !check_linear(lw.ssm_out, value_dim, true)) return false;
                    mark_type(lw.ssm_out);
                } else {
                    if (!check_linear(lw.wq, h, true) || !check_linear(lw.wk, h, true) || !check_linear(lw.wv, h, true) ||
                        !check_ref(lw.q_norm, true) || !check_ref(lw.k_norm, true) ||
                        !check_linear(lw.wo, q_dim, true)) return false;
                    mark_type(lw.wq); mark_type(lw.wk); mark_type(lw.wv); mark_type(lw.wo);
                    if (desc.is_qwen4 && lw.index_k_proj.data && lw.index_q_proj.data) {
                        if (!check_linear(lw.index_k_proj, h, true) || !check_linear(lw.index_q_proj, h, true) ||
                            !check_ref(lw.index_k_norm, true) || !check_ref(lw.index_q_norm, true)) return false;
                        mark_type(lw.index_k_proj); mark_type(lw.index_q_proj);
                    }
                }
            } else if (desc.hybrid_lfm2) {
                if (!check_ref(lw.ffn_norm, true)) return false;
                if (lw.is_recurrent) {
                    if (!check_linear(lw.sc_in_proj, h, true) || !check_ref(lw.sc_conv, true) ||
                        !check_linear(lw.sc_out_proj, h, true)) return false;
                    mark_type(lw.sc_in_proj); mark_type(lw.sc_out_proj);
                } else {
                    if (!check_linear(lw.wq, h, true) || !check_linear(lw.wk, h, true) || !check_linear(lw.wv, h, true) ||
                        !check_ref(lw.q_norm, true) || !check_ref(lw.k_norm, true) ||
                        !check_linear(lw.wo, q_dim, true)) return false;
                    mark_type(lw.wq); mark_type(lw.wk); mark_type(lw.wv); mark_type(lw.wo);
                    if (desc.is_qwen4 && lw.index_k_proj.data && lw.index_q_proj.data) {
                        if (!check_linear(lw.index_k_proj, h, true) || !check_linear(lw.index_q_proj, h, true) ||
                            !check_ref(lw.index_k_norm, true) || !check_ref(lw.index_q_norm, true)) return false;
                        mark_type(lw.index_k_proj); mark_type(lw.index_q_proj);
                    }
                }
            } else if (desc.is_gemma4) {
                const uint32_t l_hd = lw.head_dim ? lw.head_dim : hd;
                const uint32_t l_q_dim = nh * l_hd;
                const uint32_t l_ffn = lw.ffn_dim ? lw.ffn_dim : ffn;
                const bool need_kv = (lw.kv_source_slot < 0);
                if ((l_hd % 32u) != 0 || l_hd > hd || l_ffn > ffn) return false;
                if (!check_ref(lw.ffn_norm, true) ||
                    !check_ref(lw.post_attn_norm, false) || !check_ref(lw.post_ffn_norm, false) ||
                    !check_linear(lw.wq, h, true) ||
                    (need_kv && (!check_linear(lw.wk, h, true) || !check_linear(lw.wv, h, true))) ||
                    !check_ref(lw.q_norm, false) || (need_kv && !check_ref(lw.k_norm, false)) ||
                    !check_linear(lw.wo, l_q_dim, true)) return false;
                mark_type(lw.wq); if (need_kv) { mark_type(lw.wk); mark_type(lw.wv); } mark_type(lw.wo);
                if (desc.gemma4_ple_dim > 0u) {
                    if (!check_linear(lw.ple_inp_gate, h, false) ||
                        !check_linear(lw.ple_proj, desc.gemma4_ple_dim, false) ||
                        !check_ref(lw.ple_post_norm, false)) return false;
                    mark_type(lw.ple_inp_gate); mark_type(lw.ple_proj);
                }
                if (!check_ref(lw.layer_output_scale, false)) return false;
            } else {
                if (!check_ref(lw.ffn_norm, true) ||
                    !check_ref(lw.post_attn_norm, false) || !check_ref(lw.post_ffn_norm, false) ||
                    !check_linear(lw.wq, h, true) || !check_linear(lw.wk, h, true) || !check_linear(lw.wv, h, true) ||
                    !check_ref(lw.bq, false) || !check_ref(lw.bk, false) || !check_ref(lw.bv, false) ||
                    !check_ref(lw.q_norm, false) || !check_ref(lw.k_norm, false) ||
                    !check_linear(lw.wo, q_dim, true)) return false;
                mark_type(lw.wq); mark_type(lw.wk); mark_type(lw.wv); mark_type(lw.wo);
            }

            if (desc.has_lastkv && lw.lkv_consumer_slot >= 0) {
                if (lw.lkv_xhdual && nkv != 2u) return false;
                if (!check_lkv_ad(lw.lkv_mk_rope_a) || !check_lkv_ad(lw.lkv_mk_rope_b) ||
                    !check_lkv_ad(lw.lkv_mk_nope)   || !check_lkv_ad(lw.lkv_mv) ||
                    !check_lkv_ad(lw.lkv_dynq_w1)   || !check_lkv_ad(lw.lkv_dynq_w2) || !check_lkv_ad(lw.lkv_dynq_w3) ||
                    !check_lkv_ad(lw.lkv_dyno_w1)   || !check_lkv_ad(lw.lkv_dyno_wq) || !check_lkv_ad(lw.lkv_dyno_w2)) {
                    return false;
                }
            }

            if (desc.is_moe && lw.ffn_gate_inp.data) {
                if (!check_linear(lw.ffn_gate_inp, h, true) ||
                    !check_linear(lw.ffn_down_exps, desc.expert_ffn_dim, true)) return false;
                mark_type(lw.ffn_gate_inp);
                int sg = -1, su = -1;
                if (lw.ffn_gate_up_exps.data) {
                    if (!check_linear(lw.ffn_gate_up_exps, h, true)) return false;
                    sg = su = tensor_type_to_slot(lw.ffn_gate_up_exps.type);
                } else {
                    if (!check_linear(lw.ffn_gate_exps, h, true) || !check_linear(lw.ffn_up_exps, h, true)) return false;
                    sg = tensor_type_to_slot(lw.ffn_gate_exps.type);
                    su = tensor_type_to_slot(lw.ffn_up_exps.type);
                }
                int sd = tensor_type_to_slot(lw.ffn_down_exps.type);
                if (sg < 0 || su < 0 || sd < 0) return false;
                used_moe_gu[sg][su] = true;
                used_moe_dn[sd] = true;
                if (lw.ffn_gate_shexp.data && lw.ffn_up_shexp.data && lw.ffn_down_shexp.data) {
                    if (!check_linear(lw.ffn_gate_shexp, h, true) ||
                        !check_linear(lw.ffn_up_shexp, h, true) ||
                        !check_linear(lw.ffn_down_shexp, desc.shared_ffn_dim, true) ||
                        !check_linear(lw.ffn_gate_inp_shexp, h, false)) return false;
                    mark_type(lw.ffn_gate_shexp); mark_type(lw.ffn_up_shexp);
                    mark_type(lw.ffn_down_shexp); mark_type(lw.ffn_gate_inp_shexp);
                }
            } else {
                if (!check_linear(lw.w_gate, h, true) || !check_linear(lw.w_up, h, true) || !check_linear(lw.w_down, ffn, true)) {
                    return false;
                }
                mark_type(lw.w_gate); mark_type(lw.w_up); mark_type(lw.w_down);
            }
        }

        // Validate optional Qwen4 native blk.40 MTP draft block
        bool mtp_ready = false;
        if (desc.is_qwen4 && desc.has_mtp) {
            const auto& ml = desc.mtp_layer;
            auto check_hc_m = [&](const GraphTensorRef& hn, const GraphTensorRef& hd_w,
                                  const GraphTensorRef& hu, const GraphTensorRef& hi,
                                  const GraphTensorRef& hdi) -> bool {
                if (!check_ref(hn, true) || !check_linear(hu, hc_lr, true)) return false;
                if (hdi.data) { if (!check_linear(hdi, hc_dim, true)) return false; mark_type(hdi); }
                else          { if (!check_linear(hd_w, hc_dim, true) || !check_linear(hi, hc_dim, true)) return false; mark_type(hd_w); mark_type(hi); }
                mark_type(hu);
                return true;
            };
            bool ok = check_ref(desc.mtp_enorm, true) && check_ref(desc.mtp_hnorm, true) &&
                      check_linear(desc.mtp_eh_proj, 2u * h, true) &&
                      check_ref(desc.mtp_hc_head_norm, true) &&
                      check_linear(desc.mtp_hc_head_down, hc_dim, true) &&
                      check_linear(desc.mtp_hc_head_up, hc_lr, true) &&
                      check_hc_m(ml.hc_attn_norm, ml.hc_attn_down, ml.hc_attn_up, ml.hc_attn_inject, ml.hc_attn_down_inject) &&
                      check_hc_m(ml.hc_ffn_norm,  ml.hc_ffn_down,  ml.hc_ffn_up,  ml.hc_ffn_inject,  ml.hc_ffn_down_inject) &&
                      check_linear(ml.wq, h, true) && check_linear(ml.wk, h, true) && check_linear(ml.wv, h, true) &&
                      check_ref(ml.q_norm, true) && check_ref(ml.k_norm, true) && check_linear(ml.wo, q_dim, true);
            if (ok) {
                mark_type(desc.mtp_eh_proj); mark_type(desc.mtp_hc_head_down); mark_type(desc.mtp_hc_head_up);
                mark_type(ml.wq); mark_type(ml.wk); mark_type(ml.wv); mark_type(ml.wo);
                if (ml.index_k_proj.data && ml.index_q_proj.data) {
                    ok = check_linear(ml.index_k_proj, h, true) && check_linear(ml.index_q_proj, h, true) &&
                         check_ref(ml.index_k_norm, true) && check_ref(ml.index_q_norm, true);
                    if (ok) { mark_type(ml.index_k_proj); mark_type(ml.index_q_proj); }
                }
            }
            if (ok) {
                if (desc.is_moe && ml.ffn_gate_inp.data) {
                    ok = check_linear(ml.ffn_gate_inp, h, true) && check_linear(ml.ffn_down_exps, desc.expert_ffn_dim, true);
                    int sg = -1, su = -1;
                    if (ok && ml.ffn_gate_up_exps.data) {
                        ok = check_linear(ml.ffn_gate_up_exps, h, true);
                        sg = su = tensor_type_to_slot(ml.ffn_gate_up_exps.type);
                    } else if (ok) {
                        ok = check_linear(ml.ffn_gate_exps, h, true) && check_linear(ml.ffn_up_exps, h, true);
                        sg = tensor_type_to_slot(ml.ffn_gate_exps.type);
                        su = tensor_type_to_slot(ml.ffn_up_exps.type);
                    }
                    int sd = tensor_type_to_slot(ml.ffn_down_exps.type);
                    if (ok && sg >= 0 && su >= 0 && sd >= 0) {
                        mark_type(ml.ffn_gate_inp);
                        used_moe_gu[sg][su] = true;
                        used_moe_dn[sd] = true;
                        if (ml.ffn_gate_shexp.data && ml.ffn_up_shexp.data && ml.ffn_down_shexp.data) {
                            ok = check_linear(ml.ffn_gate_shexp, h, true) && check_linear(ml.ffn_up_shexp, h, true) &&
                                 check_linear(ml.ffn_down_shexp, desc.shared_ffn_dim, true) &&
                                 check_linear(ml.ffn_gate_inp_shexp, h, false);
                            if (ok) {
                                mark_type(ml.ffn_gate_shexp); mark_type(ml.ffn_up_shexp);
                                mark_type(ml.ffn_down_shexp); mark_type(ml.ffn_gate_inp_shexp);
                            }
                        }
                    } else { ok = false; }
                } else {
                    ok = check_linear(ml.w_gate, h, true) && check_linear(ml.w_up, h, true) && check_linear(ml.w_down, ffn, true);
                    if (ok) { mark_type(ml.w_gate); mark_type(ml.w_up); mark_type(ml.w_down); }
                }
            }
            mtp_ready = ok;
        }

        // Pre-warm ONLY the specialized PSOs actually needed by this model (0 allocs during decode!)
        {
            std::lock_guard<std::mutex> lk(gpu_mu_);
            if (!desc.is_gemma4 && !get_gqa_pso(hd)) return false;
            if (!desc.is_gemma4 && (hd == 64u || hd == 128u || hd == 256u)) get_gqa_flash_pso(hd);
            if (desc.is_gemma4) {
                if (!pso_g4_qk_512_)      pso_g4_qk_512_      = make_pso(@"prt_g4_qk_norm_rope_kv_512");
                if (!pso_g4_gqa_512_)     pso_g4_gqa_512_     = make_pso(@"prt_g4_gqa_attn_512");
                if (!pso_g4_ple_combine_) pso_g4_ple_combine_ = make_pso(@"prt_g4_ple_combine");
                if (!pso_g4_ple_gate_)    pso_g4_ple_gate_    = make_pso(@"prt_g4_ple_gate_mul");
                if (!pso_g4_scale_)       pso_g4_scale_       = make_pso(@"prt_scale_inplace");
                if (!pso_g4_qk_512_ || !pso_g4_gqa_512_ || !pso_g4_ple_combine_ || !pso_g4_ple_gate_ || !pso_g4_scale_) {
                    return false;
                }
            }
            if (desc.kv_quant == PRT_KV_QUANT_TURBO3_2ZONE) {
                if (!pso_2zone_store_) pso_2zone_store_ = make_pso(@"prt_2zone_hot_fp16_store");
                if (!pso_quest_upd_)   pso_quest_upd_   = make_pso(@"prt_quest_update_pages");
                if (!pso_2zone_store_ || !pso_quest_upd_ || !get_gqa_2zone_pso(hd)) return false;
            }
            if (desc.has_lastkv) {
                if (!pso_lkv_gqa_)   pso_lkv_gqa_   = make_pso(@"prt_lastkv_consumer_gqa");
                if (!pso_lkv_store_) pso_lkv_store_ = make_pso(@"prt_lastkv_consumer_store");
                if (!pso_lkv_gqa_ || !pso_lkv_store_) return false;
            }
            for (int sl = 0; sl < int(kNumSpecTypes); ++sl) {
                if (!used_types[sl]) continue;
                if (!get_gemm8x32_pso(sl) || !get_gemm32x32_pso(sl) || !get_gemm64x32_pso(sl)) return false;
                if (sl == 2) { get_q4_0_mv_rms(); get_q4_0_gu_rms(); }
                else if (sl == 3) { get_q8_0_mv_rms(); get_q8_0_gu_rms(); }
                else if (sl == 4) { get_q4_k_mv_rms(); get_q4_k_gu_rms(); }
                else if (sl == 5) { get_q6_k_mv_rms(); }
                else if (sl == 7) { if (!get_q4_1_mv_pso(false) || !get_q4_1_mv_pso(true)) return false; }
                else if (sl == 8) { if (!get_q5_0_mv_pso(false) || !get_q5_0_mv_pso(true)) return false; }
                else if (sl == 14) { if (!get_q5_1_mv_pso(false) || !get_q5_1_mv_pso(true)) return false; }
                else if (sl == 9) { if (!get_q5_k_mv_pso(false) || !get_q5_k_mv_pso(true)) return false; }
                else if (sl == 10) { if (!get_q2_k_mv_pso(false) || !get_q2_k_mv_pso(true)) return false; }
                else if (sl == 11) { if (!get_q3_k_mv_pso(false) || !get_q3_k_mv_pso(true)) return false; }
                else if (sl == 12) { if (!get_iq4_nl_mv_pso(false) || !get_iq4_nl_mv_pso(true)) return false; }
                else if (sl == 13) { if (!get_iq4_xs_mv_pso(false) || !get_iq4_xs_mv_pso(true)) return false; }
                else if (sl == 0 || sl == 1 || sl == 6) {
                    if (!get_float_mv_pso(sl, false) || !get_float_mv_pso(sl, true)) return false;
                }
            }
            if (desc.ffn_gelu) {
                if (!pso_geglu_) pso_geglu_ = make_pso(@"prt_geglu");
                if (!pso_geglu_) return false;
            }
            if (desc.is_moe) {
                if (!pso_moe_topk_) pso_moe_topk_ = make_pso(@"prt_moe_topk_softmax");
                if (!pso_moe_topk_) return false;
                for (int sg = 0; sg < int(kNumSpecTypes); ++sg) {
                    for (int su = 0; su < int(kNumSpecTypes); ++su) {
                        if (used_moe_gu[sg][su] && !get_moe_gu_pso(sg, su)) return false;
                    }
                    if (used_moe_dn[sg] && !get_moe_down_pso(sg)) return false;
                }
            }
            if (desc.is_qwen4) {
                if (!pso_hc_init_)          pso_hc_init_          = make_pso(@"prt_hc_init");
                if (!pso_hc_norm_)          pso_hc_norm_          = make_pso(@"prt_hc_norm");
                if (!pso_hc_split_silu_)    pso_hc_split_silu_    = make_pso(@"prt_hc_split_silu");
                if (!pso_hc_gate_collapse_) pso_hc_gate_collapse_ = make_pso(@"prt_hc_gate_collapse");
                if (!pso_hc_combine_)       pso_hc_combine_       = make_pso(@"prt_hc_combine");
                if (!pso_hc_up_collapse_q4_) pso_hc_up_collapse_q4_ = make_pso(@"prt_hc_silu_up_collapse_q4_0");
                if (!pso_hc_init_ || !pso_hc_norm_ || !pso_hc_split_silu_ || !pso_hc_gate_collapse_ || !pso_hc_combine_) return false;
                if (desc.has_ple) {
                    if (!pso_ple_gate_) pso_ple_gate_ = make_pso(@"prt_ple_gate");
                    if (!pso_ple_conv_) pso_ple_conv_ = make_pso(@"prt_ple_dilated_conv_add");
                    if (!pso_ple_gate_ || !pso_ple_conv_) return false;
                }
                if (desc.indexer_kpool > 1u && desc.indexer_head_size > 0 && desc.indexer_n_head > 0) {
                    if (!pso_qsa_kraw_)  pso_qsa_kraw_  = make_pso(@"prt_qsa_kraw_store");
                    if (!pso_qsa_kpool_) pso_qsa_kpool_ = make_pso(@"prt_qsa_kpool_build");
                    if (!pso_qsa_qnorm_) pso_qsa_qnorm_ = make_pso(@"prt_qsa_qnorm_rope");
                    if (!pso_qsa_topk_)  pso_qsa_topk_  = make_pso(@"prt_qsa_score_topk");
                    if (!pso_qsa_kraw_ || !pso_qsa_kpool_ || !pso_qsa_qnorm_ || !pso_qsa_topk_ || !get_gqa_qsa_pso(hd)) return false;
                }
                if (mtp_ready) {
                    if (!pso_mtp_eh_concat_) pso_mtp_eh_concat_ = make_pso(@"prt_mtp_enorm_hnorm_concat");
                    if (!pso_mtp_eh_concat_) mtp_ready = false;
                }
            }
            int out_sl = tensor_type_to_slot(desc.output_weight.type);
            if (out_sl >= 0) {
                get_lm_argmax_pso(out_sl, !desc.is_qwen4);
                get_lm_argmax_m_pso(out_sl, false);
                get_sparse_pso(out_sl);
            }
        }

        const uint32_t max_m = std::max<uint32_t>(max_batch_tokens, 64u);
        auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
        size_t off = 0;
        auto reserve = [&](size_t bytes) -> size_t {
            size_t r = off;
            off += align256(std::max<size_t>(bytes, 256ULL));
            return r;
        };

        const size_t qkv_w = any_merged_qkvz ? (size_t(conv_ch) + value_dim) : size_t(conv_ch);
        size_t big_w = (desc.hybrid_qwen35 || desc.is_qwen4)
            ? std::max<size_t>(qkv_w, 2ULL * q_dim)
            : (desc.hybrid_lfm2 ? std::max<size_t>(3ULL * h, q_dim) : q_dim);
        if (desc.is_qwen4) big_w = std::max<size_t>(big_w, hc_dim);
        const size_t mid_w = (desc.hybrid_qwen35 || desc.is_qwen4) ? std::max<size_t>(value_dim, q_dim) : q_dim;

        GraphScratchLayout lay {};
        lay.x        = reserve(size_t(max_m) * h * sizeof(float));
        lay.xn       = reserve(size_t(max_m) * h * sizeof(float));
        lay.big      = reserve(size_t(max_m) * big_w * sizeof(float));
        lay.mid1     = reserve(size_t(max_m) * mid_w * sizeof(float));
        lay.mid2     = reserve(size_t(max_m) * mid_w * sizeof(float));
        lay.kbuf     = reserve(size_t(max_m) * kv_dim * sizeof(float));
        lay.vbuf     = reserve(size_t(max_m) * kv_dim * sizeof(float));
        lay.gate     = reserve(size_t(max_m) * ffn * sizeof(float));
        lay.up       = reserve(size_t(max_m) * ffn * sizeof(float));
        lay.act      = reserve(size_t(max_m) * ffn * sizeof(float));
        if (desc.hybrid_qwen35 || desc.is_qwen4) {
            lay.conv_out = reserve(size_t(max_m) * conv_ch * sizeof(float));
            lay.alpha    = reserve(size_t(max_m) * desc.ssm_n_v_heads * sizeof(float));
            lay.beta     = reserve(size_t(max_m) * 2ULL * desc.ssm_n_v_heads * sizeof(float));
        }
        if (desc.is_moe) {
            lay.moe_logits  = reserve(size_t(max_m) * desc.n_experts * sizeof(float));
            lay.moe_ids     = reserve(size_t(max_m) * desc.n_experts_used * sizeof(uint32_t));
            lay.moe_w       = reserve(size_t(max_m) * desc.n_experts_used * sizeof(float));
            lay.moe_act     = reserve(size_t(max_m) * desc.n_experts_used * desc.expert_ffn_dim * sizeof(float));
            lay.moe_sh_out  = reserve(size_t(max_m) * h * sizeof(float));
            lay.moe_sh_gate = reserve(size_t(max_m) * sizeof(float));
        }
        if (desc.is_qwen4) {
            lay.res_hc    = reserve(size_t(max_m) * hc_dim * sizeof(float));
            lay.hc_xn     = reserve(size_t(max_m) * hc_dim * sizeof(float));
            lay.hc_gate   = reserve(size_t(max_m) * hc_dim * sizeof(float));
            lay.hc_lo_raw = reserve(size_t(max_m) * (hc_lr + hc) * sizeof(float));
            lay.hc_lo     = reserve(size_t(max_m) * hc_lr * sizeof(float));
            lay.hc_inj    = reserve(size_t(max_m) * hc * sizeof(float));
            if (desc.has_ple) {
                lay.ple_emb = reserve(size_t(max_m) * desc.ple_dim * sizeof(float));
            }
            if (desc.indexer_kpool > 1u && desc.indexer_head_size > 0 && desc.indexer_n_head > 0) {
                const uint32_t max_pools  = std::max<uint32_t>(1u, max_context_tokens / desc.indexer_kpool);
                const uint32_t n_top_pool = std::max<uint32_t>(1u, desc.indexer_top_k / desc.indexer_kpool);
                lay.qsa_kraw      = reserve(size_t(max_m) * desc.indexer_head_size * sizeof(float));
                lay.qsa_q         = reserve(size_t(max_m) * desc.indexer_n_head * desc.indexer_head_size * sizeof(float));
                lay.qsa_scores    = reserve(size_t(max_m) * max_pools * sizeof(uint32_t));
                lay.qsa_sel_pools = reserve(size_t(max_m) * n_top_pool * sizeof(uint32_t));
                lay.qsa_sel_cnt   = reserve(size_t(max_m) * sizeof(uint32_t));
            }
            if (mtp_ready) {
                lay.mtp_h_in  = reserve(size_t(max_m) * hc_dim * sizeof(float));
                lay.mtp_eh_in = reserve(size_t(max_m) * hc * 2ULL * h * sizeof(float));
            }
        }
        if (desc.is_gemma4 && desc.gemma4_ple_dim > 0u) {
            const size_t ple_all = size_t(desc.n_layers) * desc.gemma4_ple_dim;
            lay.g4_ple_in   = reserve(size_t(max_m) * ple_all * sizeof(float));
            lay.g4_ple_proj = reserve(size_t(max_m) * ple_all * sizeof(float));
            lay.g4_ple_g    = reserve(size_t(max_m) * desc.gemma4_ple_dim * sizeof(float));
        }
        lay.pos4d    = reserve(desc.use_imrope ? (size_t(max_m) * 4ULL * sizeof(int32_t)) : 256ULL);
        lay.ds_buf   = reserve(desc.use_imrope ? (size_t(max_m) * 3ULL * h * sizeof(float)) : 256ULL);
        lay.row_ids  = reserve(size_t(desc.vocab_size) * sizeof(uint32_t));
        lay.logits   = reserve(4ULL * desc.vocab_size * sizeof(float));
        lay.am_part  = reserve(4ULL * 2048ULL * 8ULL);
        lay.am_out   = reserve(256ULL);
        if (desc.hybrid_lfm2) {
            const uint32_t n_rec = [&]() { uint32_t c = 0; for (auto& lw : layers_copy) if (lw.is_recurrent) ++c; return c; }();
            const size_t snap_bytes = 4ULL * n_rec * (desc.ssm_conv_kernel > 0 ? desc.ssm_conv_kernel - 1u : 1u) * h * sizeof(float);
            lay.rec_snap = reserve(snap_bytes);
        } else {
            lay.rec_snap = reserve(256ULL);
        }

        @autoreleasepool {
            id<MTLBuffer> sbuf = [device_ newBufferWithLength:off
                                                      options:(MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked)];
            if (!sbuf) return false;
            std::lock_guard<std::mutex> lk(gpu_mu_);
            graph_desc_ = desc;
            graph_desc_.has_mtp = mtp_ready;
            graph_layers_ = std::move(layers_copy);
            graph_desc_.layers = graph_layers_.data();
            graph_wbuf_ = main_wbuf;
            graph_wbase_ = find_region_base(main_wbuf);
            graph_scratch_ = sbuf;
            graph_layout_ = lay;
            graph_max_m_ = max_m;
            graph_max_ctx_ = max_context_tokens;
            graph_ready_ = true;
            return true;
        }
    }

#include "metal_llm_graph_forward.hpp"
#include "metal_mtp_and_vit_graphs.hpp"

    void invalidate_llm_graph(const void* /*session_key*/) noexcept override {}

    void matvec(
        TensorType w_type,
        const void* w_data,
        const float* x,
        float* y,
        uint32_t out_dim,
        uint32_t in_dim,
        StaticArena& scratch
    ) override {
        if (hybrid_dispatch_ || !is_foreground_.load(std::memory_order_relaxed)) {
            fallback_->matvec(w_type, w_data, x, y, out_dim, in_dim, scratch);
            return;
        }
        matmul(w_type, w_data, x, y, 1, out_dim, in_dim, scratch);
    }

    void matvec_pair(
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
    ) override {
        if (hybrid_dispatch_ || !is_foreground_.load(std::memory_order_relaxed)) {
            fallback_->matvec_pair(w_type, w_a, w_b, x, y_a, y_b, out_a, out_b, in_dim, scratch);
            return;
        }
        ComputeBackend::matvec_pair(w_type, w_a, w_b, x, y_a, y_b, out_a, out_b, in_dim, scratch);
    }

    void matvec_rows(
        TensorType w_type,
        const void* w_data,
        const float* x,
        float* y_sparse_by_id,
        const uint32_t* row_ids,
        uint32_t num_rows,
        uint32_t in_dim,
        StaticArena& scratch
    ) override {
        fallback_->matvec_rows(w_type, w_data, x, y_sparse_by_id, row_ids, num_rows, in_dim, scratch);
    }

    // Batched MatMul (powers fast coalesced simdgroup Metal ViT for F16/BF16/F32 with ANY in_dim!)
    void matmul(
        TensorType w_type,
        const void* w_data,
        const float* x,
        float* y,
        uint32_t batch_m,
        uint32_t out_dim,
        uint32_t in_dim,
        StaticArena& scratch
    ) override {
        if (!is_foreground_.load(std::memory_order_relaxed)) {
            fallback_->matmul(w_type, w_data, x, y, batch_m, out_dim, in_dim, scratch);
            return;
        }

        const size_t work_elements = static_cast<size_t>(batch_m) * out_dim * in_dim;
        const bool is_float_t = (w_type == TensorType::F16 || w_type == TensorType::BF16 || w_type == TensorType::F32);
#if TARGET_OS_IPHONE
        // On iOS (34.1 GB/s LPDDR4X), single-op matmul memcpy across CPU<->GPU is slower than
        // zero-copy Apple AMX (Accelerate) and allocates 32 MB IO staging buffers; keep iOS ViT fallback
        // on zero-copy AMX while 16-Core ANE warms up and Metal runs the full LLM graph!
        const bool is_heavy_gemm = false;
#else
        const bool is_heavy_gemm = (batch_m >= 32u && work_elements >= 33554432ULL && is_float_t);
#endif
        if (hybrid_dispatch_ && !is_heavy_gemm) {
            fallback_->matmul(w_type, w_data, x, y, batch_m, out_dim, in_dim, scratch);
            return;
        }
        if (!linear_supported(w_type, in_dim)) {
            fallback_->matmul(w_type, w_data, x, y, batch_m, out_dim, in_dim, scratch);
            return;
        }

        const size_t w_total_bytes = static_cast<size_t>(out_dim) * tensor_row_bytes(w_type, in_dim);
        const size_t x_bytes = static_cast<size_t>(batch_m) * in_dim * sizeof(float);
        const size_t y_bytes = static_cast<size_t>(batch_m) * out_dim * sizeof(float);
        const size_t max_io  = std::max(x_bytes, y_bytes);
        if (max_io > 32ULL * 1024ULL * 1024ULL) {
            fallback_->matmul(w_type, w_data, x, y, batch_m, out_dim, in_dim, scratch);
            return;
        }

        std::lock_guard<std::mutex> lk(gpu_mu_);
        id<MTLBuffer> w_buf = nil;
        uint64_t w_off = 0;
        const bool in_zc = resolve_weight_ptr(w_data, w_total_bytes, w_buf, w_off);
        if (!in_zc && (hybrid_dispatch_ || DecodeAllocationTracker::is_in_decode_scope())) {
            fallback_->matmul(w_type, w_data, x, y, batch_m, out_dim, in_dim, scratch);
            return;
        }
        if (!ensure_io_buffers(max_io)) {
            fallback_->matmul(w_type, w_data, x, y, batch_m, out_dim, in_dim, scratch);
            return;
        }

        const int slot = tensor_type_to_slot(w_type);
        if (slot < 0) {
            fallback_->matmul(w_type, w_data, x, y, batch_m, out_dim, in_dim, scratch);
            return;
        }

        @autoreleasepool {
            if (!in_zc) {
                w_buf = [device_ newBufferWithBytes:w_data length:w_total_bytes options:MTLResourceStorageModeShared];
                w_off = 0;
                if (!w_buf) {
                    fallback_->matmul(w_type, w_data, x, y, batch_m, out_dim, in_dim, scratch);
                    return;
                }
            }
            std::memcpy([in_buf_ contents], x, x_bytes);
            MvParamsHost mp { w_off, 0ULL, 0ULL, batch_m, out_dim, in_dim, 0u, 1.0f, 1e-6f };

            id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            if (batch_m >= 8u && (is_float_t || (in_dim % 32u == 0))) {
                if (batch_m <= 32u) {
                    id<MTLComputePipelineState> gp = get_gemm8x32_pso(slot);
                    if (!gp) { fallback_->matmul(w_type, w_data, x, y, batch_m, out_dim, in_dim, scratch); return; }
                    [enc setComputePipelineState:gp];
                    [enc setBuffer:w_buf    offset:0 atIndex:0];
                    [enc setBuffer:in_buf_  offset:0 atIndex:1];
                    [enc setBuffer:out_buf_ offset:0 atIndex:2];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((out_dim + 31u) / 32u, (batch_m + 7u) / 8u, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                } else if (batch_m >= 64u) {
                    id<MTLComputePipelineState> gp = get_gemm64x32_pso(slot);
                    if (!gp) { fallback_->matmul(w_type, w_data, x, y, batch_m, out_dim, in_dim, scratch); return; }
                    [enc setComputePipelineState:gp];
                    [enc setBuffer:w_buf    offset:0 atIndex:0];
                    [enc setBuffer:in_buf_  offset:0 atIndex:1];
                    [enc setBuffer:out_buf_ offset:0 atIndex:2];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((out_dim + 31u) / 32u, (batch_m + 63u) / 64u, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    id<MTLComputePipelineState> gp = get_gemm32x32_pso(slot);
                    if (!gp) { fallback_->matmul(w_type, w_data, x, y, batch_m, out_dim, in_dim, scratch); return; }
                    [enc setComputePipelineState:gp];
                    [enc setBuffer:w_buf    offset:0 atIndex:0];
                    [enc setBuffer:in_buf_  offset:0 atIndex:1];
                    [enc setBuffer:out_buf_ offset:0 atIndex:2];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((out_dim + 31u) / 32u, (batch_m + 31u) / 32u, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
            } else {
                id<MTLComputePipelineState> pso = nil;
                const uint32_t rows_per_tg = 2u;
                if      (w_type == TensorType::Q4_0) pso = pso_q4_0_mv_[0];
                else if (w_type == TensorType::Q4_1) pso = get_q4_1_mv_pso(false);
                else if (w_type == TensorType::Q5_0) pso = get_q5_0_mv_pso(false);
                else if (w_type == TensorType::Q5_1) pso = get_q5_1_mv_pso(false);
                else if (w_type == TensorType::Q8_0) pso = pso_q8_0_mv_[0];
                else if (w_type == TensorType::Q2_K) pso = get_q2_k_mv_pso(false);
                else if (w_type == TensorType::Q3_K) pso = get_q3_k_mv_pso(false);
                else if (w_type == TensorType::Q4_K)   pso = pso_q4_k_mv_[0];
                else if (w_type == TensorType::Q5_K)   pso = get_q5_k_mv_pso(false);
                else if (w_type == TensorType::Q6_K)   pso = pso_q6_k_mv_[0];
                else if (w_type == TensorType::IQ4_NL) pso = get_iq4_nl_mv_pso(false);
                else if (w_type == TensorType::IQ4_XS) pso = get_iq4_xs_mv_pso(false);
                else                                   pso = get_float_mv_pso(slot, false);
                if (!pso) { fallback_->matmul(w_type, w_data, x, y, batch_m, out_dim, in_dim, scratch); return; }
                [enc setComputePipelineState:pso];
                [enc setBuffer:w_buf    offset:0 atIndex:0];
                [enc setBuffer:in_buf_  offset:0 atIndex:1];
                [enc setBuffer:out_buf_ offset:0 atIndex:2];
                [enc setBytes:&mp length:sizeof(mp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((out_dim + rows_per_tg - 1u) / rows_per_tg, batch_m, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted) {
                fallback_->matmul(w_type, w_data, x, y, batch_m, out_dim, in_dim, scratch);
                return;
            }
            std::memcpy(y, [out_buf_ contents], y_bytes);
        }
    }

    double benchmark_pipelined_q4_0_gemv(
        const void* w_data,
        const float* x,
        float* y,
        uint32_t out_dim,
        uint32_t in_dim,
        uint32_t layers_per_step,
        uint32_t steps,
        StaticArena& scratch,
        double* out_pure_device_ms_per_op
    ) override {
        if (!is_foreground_.load(std::memory_order_relaxed) || !pso_q4_0_mv_[0] || (in_dim % 32 != 0)) {
            auto t0 = std::chrono::steady_clock::now();
            ComputeBackend::benchmark_pipelined_q4_0_gemv(w_data, x, y, out_dim, in_dim, layers_per_step, steps, scratch, out_pure_device_ms_per_op);
            double total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return total_ms / std::max(1u, layers_per_step * steps);
        }

        std::lock_guard<std::mutex> lk(gpu_mu_);
        const size_t w_total_bytes = static_cast<size_t>(out_dim) * tensor_row_bytes(TensorType::Q4_0, in_dim);
        const size_t x_bytes = static_cast<size_t>(in_dim) * sizeof(float);
        const size_t y_bytes = static_cast<size_t>(out_dim) * sizeof(float);
        if (!ensure_io_buffers(std::max(x_bytes, y_bytes))) return 0.0;

        @autoreleasepool {
            id<MTLBuffer> w_buf = nil;
            uint64_t w_off = 0;
            if (!resolve_weight_ptr(w_data, w_total_bytes, w_buf, w_off)) {
                w_buf = [device_ newBufferWithBytes:w_data length:w_total_bytes options:MTLResourceStorageModeShared];
                w_off = 0;
            }
            std::memcpy([in_buf_ contents], x, x_bytes);
            MvParamsHost mp { w_off, 0ULL, 0ULL, 1u, out_dim, in_dim, 0u, 1.0f, 1e-6f };
            MTLSize tg_size = MTLSizeMake(32, 1, 1);
            MTLSize grid_groups = MTLSizeMake((out_dim + 1u) / 2u, 1, 1);

            auto encode_step = [&]() -> id<MTLCommandBuffer> {
                id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                [enc setComputePipelineState:pso_q4_0_mv_[0]];
                [enc setBuffer:w_buf    offset:0 atIndex:0];
                [enc setBuffer:in_buf_  offset:0 atIndex:1];
                [enc setBuffer:out_buf_ offset:0 atIndex:2];
                [enc setBytes:&mp length:sizeof(mp) atIndex:3];
                for (uint32_t l = 0; l < layers_per_step; ++l) {
                    [enc dispatchThreadgroups:grid_groups threadsPerThreadgroup:tg_size];
                }
                [enc endEncoding];
                [cmd commit];
                return cmd;
            };

            for (int w = 0; w < 2; ++w) {
                id<MTLCommandBuffer> wc = encode_step();
                [wc waitUntilCompleted];
            }

            double gpu_hw_ms_total = 0.0;
            auto t0 = std::chrono::steady_clock::now();
            for (uint32_t s = 0; s < steps; ++s) {
                id<MTLCommandBuffer> cmd = encode_step();
                [cmd waitUntilCompleted];
                if (cmd.GPUEndTime > cmd.GPUStartTime) {
                    gpu_hw_ms_total += (cmd.GPUEndTime - cmd.GPUStartTime) * 1000.0;
                }
            }
            double wall_ms_total = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            std::memcpy(y, [out_buf_ contents], y_bytes);

            const double total_ops = static_cast<double>(std::max(1u, layers_per_step * steps));
            if (out_pure_device_ms_per_op) {
                *out_pure_device_ms_per_op = (gpu_hw_ms_total > 0.0) ? (gpu_hw_ms_total / total_ops) : (wall_ms_total / total_ops);
            }
            return wall_ms_total / total_ops;
        }
    }

    void rmsnorm(const float* x, const float* weight, float* y, uint32_t batch_m, uint32_t dim, float eps) override {
        fallback_->rmsnorm(x, weight, y, batch_m, dim, eps);
    }
    void layernorm(const float* x, const float* weight, const float* bias, float* y, uint32_t batch_m, uint32_t dim, float eps) override {
        fallback_->layernorm(x, weight, bias, y, batch_m, dim, eps);
    }
    void rope_inplace(float* qk, uint32_t batch_m, uint32_t num_heads, uint32_t head_dim, const uint32_t* pos_ids, float rope_theta, bool neox_style,
                      uint32_t rope_scaling_type = 0, float rope_scaling_factor = 1.0f, uint32_t rope_orig_ctx = 0,
                      uint32_t rope_dims = 0) override {
        fallback_->rope_inplace(qk, batch_m, num_heads, head_dim, pos_ids, rope_theta, neox_style,
                                rope_scaling_type, rope_scaling_factor, rope_orig_ctx, rope_dims);
    }
    void swiglu(const float* gate, const float* up, float* out, uint32_t n) override {
        fallback_->swiglu(gate, up, out, n);
    }
    void gelu_inplace(float* x, uint32_t n) override { fallback_->gelu_inplace(x, n); }
    void gelu_erf_inplace(float* x, uint32_t n) override { fallback_->gelu_erf_inplace(x, n); }
    void gated_delta_net_step(const float* q, const float* k, const float* v, const float* alpha, const float* beta,
                              const float* dt_bias, const float* a_neg, float* S, float* out,
                              uint32_t Hk, uint32_t Hv, uint32_t Sk, uint32_t Sv, float out_scale) override {
        fallback_->gated_delta_net_step(q, k, v, alpha, beta, dt_bias, a_neg, S, out, Hk, Hv, Sk, Sv, out_scale);
    }
    void ssm_conv1d_silu_step(const float* xt, const float* cw, float* conv_state, float* out, uint32_t conv_ch, uint32_t Kc) override {
        fallback_->ssm_conv1d_silu_step(xt, cw, conv_state, out, conv_ch, Kc);
    }
    void gated_rmsnorm_silu(float* inout, const float* z, const float* weight, uint32_t n_heads, uint32_t head_dim, float eps) override {
        fallback_->gated_rmsnorm_silu(inout, z, weight, n_heads, head_dim, eps);
    }
    void mul_sigmoid_inplace(float* y, const float* gate, uint32_t n) override { fallback_->mul_sigmoid_inplace(y, gate, n); }
    void vit_window_attn_4x4(const float* q, const float* k, const float* v, float* out, uint32_t n_win, uint32_t n_heads, uint32_t head_dim, float scale) override {
        fallback_->vit_window_attn_4x4(q, k, v, out, n_win, n_heads, head_dim, scale);
    }
    void vit_bidirectional_attn(const float* q, const float* k, const float* v, float* out, uint32_t n_tok, uint32_t n_heads, uint32_t head_dim, float scale, StaticArena& scratch) override {
        fallback_->vit_bidirectional_attn(q, k, v, out, n_tok, n_heads, head_dim, scale, scratch);
    }
    void gqa_attention_q8kv(uint32_t layer_idx, const float* q, const float* k_new, const float* v_new, float* attn_out,
                            uint32_t batch_m, uint32_t start_pos, uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
                            float scale, QuantizedKVCache& kv_cache, StaticArena& scratch) override {
        fallback_->set_attention_sliding_window(attn_sliding_window_);
        fallback_->set_attention_skip_kv_write(attn_skip_kv_write_);
        fallback_->gqa_attention_q8kv(layer_idx, q, k_new, v_new, attn_out, batch_m, start_pos, n_heads, n_kv_heads, head_dim, scale, kv_cache, scratch);
        fallback_->set_attention_skip_kv_write(false);
        fallback_->set_attention_sliding_window(0u);
    }

    void preprocess_image_fused(
        const prt_image_view_t& src,
        uint32_t target_w,
        uint32_t target_h,
        uint32_t patch_size,
        const float mean_rgb[3],
        const float inv_std_rgb[3],
        float* out_chw_rgb,
        uint64_t* out_patch_hashes
    ) override {
        prt_image_view_t resolved = src;
        CVPixelBufferRef cv_buf = nullptr;
        if (!resolved.plane0_data && resolved.platform_native_handle) {
            cv_buf = reinterpret_cast<CVPixelBufferRef>(resolved.platform_native_handle);
            if (CVPixelBufferLockBaseAddress(cv_buf, kCVPixelBufferLock_ReadOnly) == kCVReturnSuccess) {
                resolved.width = static_cast<uint32_t>(CVPixelBufferGetWidth(cv_buf));
                resolved.height = static_cast<uint32_t>(CVPixelBufferGetHeight(cv_buf));
                if (CVPixelBufferIsPlanar(cv_buf) && CVPixelBufferGetPlaneCount(cv_buf) >= 2) {
                    resolved.format = PRT_PIXEL_NV12;
                    resolved.plane0_data = static_cast<const uint8_t*>(CVPixelBufferGetBaseAddressOfPlane(cv_buf, 0));
                    resolved.stride_bytes = static_cast<uint32_t>(CVPixelBufferGetBytesPerRowOfPlane(cv_buf, 0));
                    resolved.plane1_data = static_cast<const uint8_t*>(CVPixelBufferGetBaseAddressOfPlane(cv_buf, 1));
                    resolved.plane1_stride_bytes = static_cast<uint32_t>(CVPixelBufferGetBytesPerRowOfPlane(cv_buf, 1));
                } else {
                    resolved.format = PRT_PIXEL_BGRA8888;
                    resolved.plane0_data = static_cast<const uint8_t*>(CVPixelBufferGetBaseAddress(cv_buf));
                    resolved.stride_bytes = static_cast<uint32_t>(CVPixelBufferGetBytesPerRow(cv_buf));
                }
            } else {
                cv_buf = nullptr;
            }
        }

        if (!is_foreground_.load(std::memory_order_relaxed) || !pso_img_ || !resolved.plane0_data) {
            fallback_->preprocess_image_fused(resolved, target_w, target_h, patch_size, mean_rgb, inv_std_rgb, out_chw_rgb, out_patch_hashes);
            if (cv_buf) CVPixelBufferUnlockBaseAddress(cv_buf, kCVPixelBufferLock_ReadOnly);
            return;
        }

        struct PreprocessParamsHost {
            uint32_t src_w, src_h, src_stride, uv_stride;
            uint32_t dst_w, dst_h, format;
            float mean_r, mean_g, mean_b;
            float inv_std_r, inv_std_g, inv_std_b;
        } params {};

        const uint32_t bpp = (resolved.format == PRT_PIXEL_NV12) ? 1u : ((resolved.format == PRT_PIXEL_RGB888) ? 3u : 4u);
        params.src_w = resolved.width;
        params.src_h = resolved.height;
        params.src_stride = resolved.stride_bytes > 0 ? resolved.stride_bytes : (resolved.width * bpp);
        params.uv_stride = resolved.plane1_stride_bytes > 0 ? resolved.plane1_stride_bytes : resolved.width;
        params.dst_w = target_w;
        params.dst_h = target_h;
        params.format = static_cast<uint32_t>(resolved.format);
        params.mean_r = mean_rgb[0]; params.mean_g = mean_rgb[1]; params.mean_b = mean_rgb[2];
        params.inv_std_r = inv_std_rgb[0]; params.inv_std_g = inv_std_rgb[1]; params.inv_std_b = inv_std_rgb[2];

        const size_t p0_bytes = static_cast<size_t>(params.src_stride) * params.src_h;
        const size_t p0_copy_bytes = (params.src_h > 0 && params.src_w > 0)
            ? (static_cast<size_t>(params.src_h - 1u) * params.src_stride + static_cast<size_t>(params.src_w) * bpp)
            : 0ULL;
        const bool has_p1 = (resolved.format == PRT_PIXEL_NV12 && resolved.plane1_data != nullptr);
        const uint32_t uv_h = (params.src_h + 1u) / 2u;
        const size_t p1_bytes = has_p1
            ? static_cast<size_t>(params.uv_stride) * uv_h
            : 16ULL;
        const size_t p1_copy_bytes = (has_p1 && uv_h > 0 && params.src_w > 0)
            ? (static_cast<size_t>(uv_h - 1u) * params.uv_stride + static_cast<size_t>((params.src_w + 1u) & ~1u))
            : 0ULL;
        const size_t out_bytes = 3ULL * target_w * target_h * sizeof(float);

        bool gpu_ok = false;
        {
            std::lock_guard<std::mutex> lk(gpu_mu_);
            if (out_bytes <= 32ULL * 1024ULL * 1024ULL && p0_copy_bytes <= p0_bytes && p1_copy_bytes <= p1_bytes && ensure_io_buffers(out_bytes)) {
                @autoreleasepool {
                    id<MTLBuffer> b0 = [device_ newBufferWithLength:std::max<size_t>(p0_bytes, 16ULL) options:MTLResourceStorageModeShared];
                    if (b0 && p0_copy_bytes > 0) {
                        std::memcpy([b0 contents], resolved.plane0_data, p0_copy_bytes);
                    }
                    id<MTLBuffer> b1 = b0;
                    if (has_p1) {
                        b1 = [device_ newBufferWithLength:std::max<size_t>(p1_bytes, 16ULL) options:MTLResourceStorageModeShared];
                        if (b1 && p1_copy_bytes > 0) {
                            std::memcpy([b1 contents], resolved.plane1_data, p1_copy_bytes);
                        }
                    }
                    if (b0 && b1) {
                        id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                        [enc setComputePipelineState:pso_img_];
                        [enc setBuffer:b0 offset:0 atIndex:0];
                        [enc setBuffer:b1 offset:0 atIndex:1];
                        [enc setBytes:&params length:sizeof(params) atIndex:2];
                        [enc setBuffer:out_buf_ offset:0 atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((target_w + 15) / 16, (target_h + 15) / 16, 1)
                            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                        [enc endEncoding];
                        [cmd commit];
                        [cmd waitUntilCompleted];
                        if (cmd.status == MTLCommandBufferStatusCompleted) {
                            std::memcpy(out_chw_rgb, [out_buf_ contents], out_bytes);
                            gpu_ok = true;
                        }
                    }
                }
            }
        }
        if (cv_buf) CVPixelBufferUnlockBaseAddress(cv_buf, kCVPixelBufferLock_ReadOnly);

        if (!gpu_ok) {
            fallback_->preprocess_image_fused(src, target_w, target_h, patch_size, mean_rgb, inv_std_rgb, out_chw_rgb, out_patch_hashes);
            return;
        }
        if (out_patch_hashes && patch_size > 0) {
            const size_t plane = static_cast<size_t>(target_w) * target_h;
            const float* rp = out_chw_rgb;
            const float* gp = out_chw_rgb + plane;
            const float* bp = out_chw_rgb + 2 * plane;
            const uint32_t gx = target_w / patch_size;
            const uint32_t gy = target_h / patch_size;
            for (uint32_t py = 0; py < gy; ++py) {
                for (uint32_t px = 0; px < gx; ++px) {
                    uint64_t h = 14695981039346656037ULL;
                    for (uint32_t dy = 0; dy < patch_size; dy += 7) {
                        for (uint32_t dx = 0; dx < patch_size; dx += 7) {
                            float mr = 0.0f, mg = 0.0f, mb = 0.0f;
                            for (uint32_t sy = 0; sy < 4 && (dy + sy) < patch_size; ++sy) {
                                for (uint32_t sx = 0; sx < 4 && (dx + sx) < patch_size; ++sx) {
                                    const size_t idx = static_cast<size_t>(py * patch_size + dy + sy) * target_w + (px * patch_size + dx + sx);
                                    mr += rp[idx]; mg += gp[idx]; mb += bp[idx];
                                }
                            }
                            const uint8_t qr = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround((mr * 0.0625f + 2.0f) * 8.0f)), 0, 31));
                            const uint8_t qg = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround((mg * 0.0625f + 2.0f) * 8.0f)), 0, 31));
                            const uint8_t qb = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround((mb * 0.0625f + 2.0f) * 8.0f)), 0, 31));
                            h = (h ^ qr) * 1099511628211ULL;
                            h = (h ^ qg) * 1099511628211ULL;
                            h = (h ^ qb) * 1099511628211ULL;
                        }
                    }
                    out_patch_hashes[py * gx + px] = h;
                }
            }
        }
    }

private:
    struct MmapRegion {
        const uint8_t* base = nullptr;
        size_t len = 0;
        id<MTLBuffer> buf = nil;
    };
    struct NocopyEntry {
        void* ptr = nullptr;
        size_t len = 0;
        id<MTLBuffer> buf = nil;
    };
    struct GraphScratchLayout {
        size_t x = 0, xn = 0, big = 0, mid1 = 0, mid2 = 0;
        size_t kbuf = 0, vbuf = 0, gate = 0, up = 0, act = 0;
        size_t conv_out = 0, alpha = 0, beta = 0;
        size_t moe_logits = 0, moe_ids = 0, moe_w = 0, moe_act = 0, moe_sh_out = 0, moe_sh_gate = 0;
        size_t res_hc = 0, hc_xn = 0, hc_gate = 0, hc_lo_raw = 0, hc_lo = 0, hc_inj = 0, ple_emb = 0;
        size_t g4_ple_in = 0, g4_ple_proj = 0, g4_ple_g = 0;
        size_t qsa_kraw = 0, qsa_q = 0, qsa_scores = 0, qsa_sel_pools = 0, qsa_sel_cnt = 0;
        size_t mtp_h_in = 0, mtp_eh_in = 0;
        size_t pos4d = 0, ds_buf = 0, row_ids = 0, logits = 0;
        size_t am_part = 0, am_out = 0, rec_snap = 0;
    };

    id<MTLComputePipelineState> make_pso(NSString* fn_name) {
        id<MTLFunction> fn = [library_ newFunctionWithName:fn_name];
        if (!fn) return nil;
        NSError* err = nil;
        return [device_ newComputePipelineStateWithFunction:fn error:&err];
    }

    id<MTLComputePipelineState> make_pso_fc(NSString* fn_name, uint32_t fc_val, NSUInteger fc_idx) {
        MTLFunctionConstantValues* cv = [[MTLFunctionConstantValues alloc] init];
        [cv setConstantValue:&fc_val type:MTLDataTypeUInt atIndex:fc_idx];
        NSError* err = nil;
        id<MTLFunction> fn = [library_ newFunctionWithName:fn_name constantValues:cv error:&err];
        if (!fn) return nil;
        return [device_ newComputePipelineStateWithFunction:fn error:&err];
    }

    id<MTLComputePipelineState> make_pso_rms(NSString* fn_name, bool rms_fused) {
        MTLFunctionConstantValues* cv = [[MTLFunctionConstantValues alloc] init];
        [cv setConstantValue:&rms_fused type:MTLDataTypeBool atIndex:2];
        NSError* err = nil;
        id<MTLFunction> fn = [library_ newFunctionWithName:fn_name constantValues:cv error:&err];
        if (!fn) return nil;
        return [device_ newComputePipelineStateWithFunction:fn error:&err];
    }

    id<MTLComputePipelineState> make_pso_wt_rms(NSString* fn_name, uint32_t wt_code, bool rms_fused) {
        MTLFunctionConstantValues* cv = [[MTLFunctionConstantValues alloc] init];
        [cv setConstantValue:&wt_code   type:MTLDataTypeUInt atIndex:0];
        [cv setConstantValue:&rms_fused type:MTLDataTypeBool atIndex:2];
        NSError* err = nil;
        id<MTLFunction> fn = [library_ newFunctionWithName:fn_name constantValues:cv error:&err];
        if (!fn) return nil;
        return [device_ newComputePipelineStateWithFunction:fn error:&err];
    }

    id<MTLComputePipelineState> get_q4_0_mv_rms() { if (!pso_q4_0_mv_[1]) pso_q4_0_mv_[1] = make_pso_rms(@"prt_q4_0_mv4", true); return pso_q4_0_mv_[1]; }
    id<MTLComputePipelineState> get_q4_0_gu_rms() { if (!pso_q4_0_gu_[1]) pso_q4_0_gu_[1] = make_pso_rms(@"prt_q4_0_gate_up_swiglu", true); return pso_q4_0_gu_[1]; }
    id<MTLComputePipelineState> get_q4_1_mv_pso(bool rms) { int i = rms ? 1 : 0; if (!pso_q4_1_mv_[i]) pso_q4_1_mv_[i] = make_pso_rms(@"prt_q4_1_mv2", rms); return pso_q4_1_mv_[i]; }
    id<MTLComputePipelineState> get_q5_0_mv_pso(bool rms) { int i = rms ? 1 : 0; if (!pso_q5_0_mv_[i]) pso_q5_0_mv_[i] = make_pso_rms(@"prt_q5_0_mv2", rms); return pso_q5_0_mv_[i]; }
    id<MTLComputePipelineState> get_q5_1_mv_pso(bool rms) { int i = rms ? 1 : 0; if (!pso_q5_1_mv_[i]) pso_q5_1_mv_[i] = make_pso_rms(@"prt_q5_1_mv2", rms); return pso_q5_1_mv_[i]; }
    id<MTLComputePipelineState> get_q8_0_mv_rms() { if (!pso_q8_0_mv_[1]) pso_q8_0_mv_[1] = make_pso_rms(@"prt_q8_0_mv4", true); return pso_q8_0_mv_[1]; }
    id<MTLComputePipelineState> get_q8_0_gu_rms() { if (!pso_q8_0_gu_[1]) pso_q8_0_gu_[1] = make_pso_rms(@"prt_q8_0_gate_up_swiglu", true); return pso_q8_0_gu_[1]; }
    id<MTLComputePipelineState> get_q2_k_mv_pso(bool rms) { int i = rms ? 1 : 0; if (!pso_q2_k_mv_[i]) pso_q2_k_mv_[i] = make_pso_rms(@"prt_q2_k_mv2", rms); return pso_q2_k_mv_[i]; }
    id<MTLComputePipelineState> get_q3_k_mv_pso(bool rms) { int i = rms ? 1 : 0; if (!pso_q3_k_mv_[i]) pso_q3_k_mv_[i] = make_pso_rms(@"prt_q3_k_mv2", rms); return pso_q3_k_mv_[i]; }
    id<MTLComputePipelineState> get_iq4_nl_mv_pso(bool rms) { int i = rms ? 1 : 0; if (!pso_iq4_nl_mv_[i]) pso_iq4_nl_mv_[i] = make_pso_rms(@"prt_iq4_nl_mv2", rms); return pso_iq4_nl_mv_[i]; }
    id<MTLComputePipelineState> get_iq4_xs_mv_pso(bool rms) { int i = rms ? 1 : 0; if (!pso_iq4_xs_mv_[i]) pso_iq4_xs_mv_[i] = make_pso_rms(@"prt_iq4_xs_mv2", rms); return pso_iq4_xs_mv_[i]; }
    id<MTLComputePipelineState> get_q4_k_mv_rms() { if (!pso_q4_k_mv_[1]) pso_q4_k_mv_[1] = make_pso_rms(@"prt_q4_k_mv2", true); return pso_q4_k_mv_[1]; }
    id<MTLComputePipelineState> get_q4_k_gu_rms() { if (!pso_q4_k_gu_[1]) pso_q4_k_gu_[1] = make_pso_rms(@"prt_q4_k_gate_up_swiglu", true); return pso_q4_k_gu_[1]; }
    id<MTLComputePipelineState> get_q5_k_mv_pso(bool rms) { int i = rms ? 1 : 0; if (!pso_q5_k_mv_[i]) pso_q5_k_mv_[i] = make_pso_rms(@"prt_q5_k_mv2", rms); return pso_q5_k_mv_[i]; }
    id<MTLComputePipelineState> get_q6_k_mv_rms() { if (!pso_q6_k_mv_[1]) pso_q6_k_mv_[1] = make_pso_rms(@"prt_q6_k_mv2", true); return pso_q6_k_mv_[1]; }
    id<MTLComputePipelineState> get_moe_gu_pso(int sg, int su) {
        if (sg < 0 || sg >= int(kNumSpecTypes) || su < 0 || su >= int(kNumSpecTypes)) return nil;
        if (!pso_moe_gu_[sg][su]) {
            MTLFunctionConstantValues* cv = [[MTLFunctionConstantValues alloc] init];
            uint32_t cg = slot_to_wt_code(sg), cu = slot_to_wt_code(su);
            [cv setConstantValue:&cg type:MTLDataTypeUInt atIndex:0];
            [cv setConstantValue:&cu type:MTLDataTypeUInt atIndex:3];
            NSError* err = nil;
            id<MTLFunction> fn = [library_ newFunctionWithName:@"prt_moe_gate_up_swiglu" constantValues:cv error:&err];
            if (fn) pso_moe_gu_[sg][su] = [device_ newComputePipelineStateWithFunction:fn error:&err];
        }
        return pso_moe_gu_[sg][su];
    }
    id<MTLComputePipelineState> get_moe_down_pso(int sd) {
        if (sd < 0 || sd >= int(kNumSpecTypes)) return nil;
        if (!pso_moe_down_[sd]) pso_moe_down_[sd] = make_pso_fc(@"prt_moe_down_accum", slot_to_wt_code(sd), 0);
        return pso_moe_down_[sd];
    }

    id<MTLComputePipelineState> get_gemm8x32_pso(int slot) {
        if (slot < 0 || slot >= int(kNumSpecTypes)) return nil;
        if (!pso_gemm8x32_[slot]) pso_gemm8x32_[slot] = make_pso_fc(@"prt_gemm_sg8x32", slot_to_wt_code(slot), 0);
        return pso_gemm8x32_[slot];
    }
    id<MTLComputePipelineState> get_gemm32x32_pso(int slot) {
        if (slot < 0 || slot >= int(kNumSpecTypes)) return nil;
        if (!pso_gemm32x32_[slot]) pso_gemm32x32_[slot] = make_pso_fc(@"prt_gemm_sg32x32", slot_to_wt_code(slot), 0);
        return pso_gemm32x32_[slot];
    }
    id<MTLComputePipelineState> get_gemm64x32_pso(int slot) {
        if (slot < 0 || slot >= int(kNumSpecTypes)) return nil;
        if (!pso_gemm64x32_[slot]) pso_gemm64x32_[slot] = make_pso_fc(@"prt_gemm_sg64x32", slot_to_wt_code(slot), 0);
        return pso_gemm64x32_[slot];
    }
    id<MTLComputePipelineState> get_float_mv_pso(int slot, bool rms) {
        if (slot < 0 || slot >= int(kNumSpecTypes)) return nil;
        int ri = rms ? 1 : 0;
        if (!pso_float_mv_[ri][slot]) pso_float_mv_[ri][slot] = make_pso_wt_rms(@"prt_float_mv", slot_to_wt_code(slot), rms);
        return pso_float_mv_[ri][slot];
    }
    id<MTLComputePipelineState> get_sparse_pso(int slot) {
        if (slot < 0 || slot >= int(kNumSpecTypes)) return nil;
        if (!pso_sparse_spec_[slot]) pso_sparse_spec_[slot] = make_pso_fc(@"prt_sparse_mv_rows", slot_to_wt_code(slot), 0);
        return pso_sparse_spec_[slot];
    }
    id<MTLComputePipelineState> get_lm_argmax_pso(int slot, bool rms) {
        if (slot != 0 && slot != 2 && slot != 3 && slot != 4 && slot != 5) return nil;
        int ri = rms ? 1 : 0;
        if (!pso_lm_argmax_[ri][slot]) pso_lm_argmax_[ri][slot] = make_pso_wt_rms(@"prt_lmhead_argmax_s1", slot_to_wt_code(slot), rms);
        return pso_lm_argmax_[ri][slot];
    }
    id<MTLComputePipelineState> get_lm_argmax_m_pso(int slot, bool rms) {
        if (slot < 0 || slot >= int(kNumSpecTypes)) return nil;
        int ri = rms ? 1 : 0;
        if (!pso_lm_argmax_m_[ri][slot]) pso_lm_argmax_m_[ri][slot] = make_pso_wt_rms(@"prt_lmhead_argmax_m_s1", slot_to_wt_code(slot), rms);
        return pso_lm_argmax_m_[ri][slot];
    }
    id<MTLComputePipelineState> get_gqa_pso(uint32_t hd) {
        int s = (hd == 64u) ? 0 : ((hd == 128u) ? 1 : ((hd == 256u) ? 2 : 3));
        uint32_t fc_hd = (s < 3) ? hd : 0u;
        if (!pso_gqa_spec_[s]) pso_gqa_spec_[s] = make_pso_fc(@"prt_gqa_attn", fc_hd, 1);
        return pso_gqa_spec_[s];
    }
    id<MTLComputePipelineState> get_gqa_qsa_pso(uint32_t hd) {
        int s = (hd == 64u) ? 0 : ((hd == 128u) ? 1 : ((hd == 256u) ? 2 : 3));
        uint32_t fc_hd = (s < 3) ? hd : 0u;
        if (!pso_gqa_qsa_spec_[s]) pso_gqa_qsa_spec_[s] = make_pso_fc(@"prt_gqa_attn_qsa", fc_hd, 1);
        return pso_gqa_qsa_spec_[s];
    }
    id<MTLComputePipelineState> get_gqa_flash_pso(uint32_t hd) {
        int s = (hd == 64u) ? 0 : ((hd == 128u) ? 1 : ((hd == 256u) ? 2 : -1));
        if (s < 0) return nil;
        if (!pso_gqa_flash_[s]) pso_gqa_flash_[s] = make_pso_fc(@"prt_gqa_flash_prefill", hd, 1);
        return pso_gqa_flash_[s];
    }
    id<MTLComputePipelineState> get_gqa_2zone_pso(uint32_t hd) {
        int s = (hd == 64u) ? 0 : ((hd == 128u) ? 1 : ((hd == 256u) ? 2 : 3));
        uint32_t fc_hd = (s < 3) ? hd : 0u;
        if (!pso_gqa_2zone_spec_[s]) pso_gqa_2zone_spec_[s] = make_pso_fc(@"prt_gqa_2zone_attn", fc_hd, 1);
        return pso_gqa_2zone_spec_[s];
    }
    id<MTLComputePipelineState> get_vit_attn_mma_pso(uint32_t hd) {
        if (hd == 0u || hd > 128u || (hd & 7u) != 0u) return nil;
        const uint32_t b = hd >> 3;
        if (!pso_vit_bidir_attn_mma_[b]) pso_vit_bidir_attn_mma_[b] = make_pso_fc(@"prt_vit_bidir_attn_mma", hd, 1);
        return pso_vit_bidir_attn_mma_[b];
    }

    bool ensure_io_buffers(size_t req_bytes) {
        if (req_bytes <= io_cap_bytes_ && in_buf_ && out_buf_) return true;
        if (DecodeAllocationTracker::is_in_decode_scope()) return false;
        const size_t new_cap = std::max<size_t>(4ULL * 1024ULL * 1024ULL,
            std::min<size_t>(32ULL * 1024ULL * 1024ULL, (req_bytes + 1048575ULL) & ~1048575ULL));
        if (new_cap < req_bytes) return false;
        @autoreleasepool {
            id<MTLBuffer> nb_in  = [device_ newBufferWithLength:new_cap options:MTLResourceStorageModeShared];
            id<MTLBuffer> nb_out = [device_ newBufferWithLength:new_cap options:MTLResourceStorageModeShared];
            if (!nb_in || !nb_out) return false;
            in_buf_ = nb_in;
            out_buf_ = nb_out;
            io_cap_bytes_ = new_cap;
            return true;
        }
    }

    static bool linear_supported(TensorType t, uint32_t in_dim) noexcept {
        switch (t) {
            case TensorType::Q4_0:
            case TensorType::Q4_1:
            case TensorType::Q5_0:
            case TensorType::Q5_1:
            case TensorType::Q8_0:
            case TensorType::IQ4_NL: return (in_dim % 32u == 0);
            case TensorType::Q2_K:
            case TensorType::Q3_K:
            case TensorType::Q4_K:
            case TensorType::Q5_K:
            case TensorType::Q6_K:
            case TensorType::IQ4_XS: return (in_dim % 256u == 0);
            case TensorType::F16:
            case TensorType::BF16:
            case TensorType::F32:  return true;
            case TensorType::I8:   return false;
        }
        return false;
    }

    bool resolve_weight_ptr(const void* ptr, size_t len, id<MTLBuffer> __strong& out_buf, uint64_t& out_off) const noexcept {
        const auto* u8 = static_cast<const uint8_t*>(ptr);
        for (const auto& reg : mmap_regions_) {
            if (reg.buf && u8 >= reg.base && u8 + len <= reg.base + reg.len) {
                out_buf = reg.buf;
                out_off = static_cast<uint64_t>(u8 - reg.base);
                return true;
            }
        }
        return false;
    }

    const uint8_t* find_region_base(id<MTLBuffer> buf) const noexcept {
        for (const auto& reg : mmap_regions_) {
            if (reg.buf == buf) return reg.base;
        }
        return nullptr;
    }

    id<MTLBuffer> bind_nocopy_cached(void* ptr, size_t byte_len) {
        if (!ptr || byte_len == 0 || !device_) return nil;
        if (byte_len > static_cast<size_t>([device_ maxBufferLength])) return nil;
        for (const auto& e : nocopy_cache_) {
            if (e.ptr == ptr && e.len == byte_len) return e.buf;
        }
        const size_t page_sz = 16384;
        if ((reinterpret_cast<uintptr_t>(ptr) & (page_sz - 1)) != 0 || (byte_len & (page_sz - 1)) != 0) {
            return nil;
        }
        @autoreleasepool {
            id<MTLBuffer> buf = [device_ newBufferWithBytesNoCopy:ptr
                                                           length:byte_len
                                                          options:(MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked)
                                                      deallocator:nil];
            if (!buf) return nil;
            if (nocopy_cache_.size() >= 32) nocopy_cache_.erase(nocopy_cache_.begin());
            nocopy_cache_.push_back({ptr, byte_len, buf});
            return buf;
        }
    }

    ComputeBackend* fallback_ = nullptr;
    std::unique_ptr<ComputeBackend> owned_fallback_;
    bool hybrid_dispatch_ = true;
    std::atomic<bool> is_foreground_{true};
    std::mutex gpu_mu_;

    id<MTLDevice> device_ = nil;
    id<MTLCommandQueue> queue_ = nil;
    id<MTLLibrary> library_ = nil;

    id<MTLComputePipelineState> pso_q4_0_mv_[2]  = { nil };
    id<MTLComputePipelineState> pso_q4_0_gu_[2]  = { nil };
    id<MTLComputePipelineState> pso_q4_1_mv_[2]  = { nil };
    id<MTLComputePipelineState> pso_q5_0_mv_[2]  = { nil };
    id<MTLComputePipelineState> pso_q5_1_mv_[2]  = { nil };
    id<MTLComputePipelineState> pso_q8_0_mv_[2]  = { nil };
    id<MTLComputePipelineState> pso_q8_0_gu_[2]  = { nil };
    id<MTLComputePipelineState> pso_q2_k_mv_[2]   = { nil };
    id<MTLComputePipelineState> pso_q3_k_mv_[2]   = { nil };
    id<MTLComputePipelineState> pso_iq4_nl_mv_[2] = { nil };
    id<MTLComputePipelineState> pso_iq4_xs_mv_[2] = { nil };
    id<MTLComputePipelineState> pso_q4_k_mv_[2]  = { nil };
    id<MTLComputePipelineState> pso_q4_k_gu_[2]  = { nil };
    id<MTLComputePipelineState> pso_q5_k_mv_[2]  = { nil };
    id<MTLComputePipelineState> pso_q6_k_mv_[2]  = { nil };
    id<MTLComputePipelineState> pso_float_mv_[2][kNumSpecTypes]   = { { nil } };
    id<MTLComputePipelineState> pso_gemm8x32_[kNumSpecTypes]      = { nil };
    id<MTLComputePipelineState> pso_gemm32x32_[kNumSpecTypes]     = { nil };
    id<MTLComputePipelineState> pso_gemm64x32_[kNumSpecTypes]     = { nil };
    id<MTLComputePipelineState> pso_sparse_spec_[kNumSpecTypes]   = { nil };
    id<MTLComputePipelineState> pso_lm_argmax_[2][kNumSpecTypes]   = { { nil } };
    id<MTLComputePipelineState> pso_lm_argmax_m_[2][kNumSpecTypes] = { { nil } };
    id<MTLComputePipelineState> pso_moe_gu_[kNumSpecTypes][kNumSpecTypes] = { { nil } };
    id<MTLComputePipelineState> pso_moe_down_[kNumSpecTypes]      = { nil };
    id<MTLComputePipelineState> pso_gqa_spec_[4]                  = { nil };
    id<MTLComputePipelineState> pso_gqa_qsa_spec_[4]              = { nil };
    id<MTLComputePipelineState> pso_gqa_2zone_spec_[4]            = { nil };
    id<MTLComputePipelineState> pso_gqa_flash_[3]                 = { nil };
    id<MTLComputePipelineState> pso_2zone_store_      = nil;
    id<MTLComputePipelineState> pso_quest_upd_        = nil;
    id<MTLComputePipelineState> pso_lkv_gqa_          = nil;
    id<MTLComputePipelineState> pso_lkv_store_        = nil;
    id<MTLComputePipelineState> pso_rmsnorm_          = nil;
    id<MTLComputePipelineState> pso_qk_rope_kv_       = nil;
    id<MTLComputePipelineState> pso_swiglu_           = nil;
    id<MTLComputePipelineState> pso_geglu_            = nil;
    id<MTLComputePipelineState> pso_mul_sig_ig_       = nil;
    id<MTLComputePipelineState> pso_ds_add_           = nil;
    id<MTLComputePipelineState> pso_lfm2_conv_        = nil;
    id<MTLComputePipelineState> pso_q35_convl2_       = nil;
    id<MTLComputePipelineState> pso_q35_dmulti_       = nil;
    id<MTLComputePipelineState> pso_q35_gnorm_        = nil;
    id<MTLComputePipelineState> pso_moe_topk_         = nil;
    id<MTLComputePipelineState> pso_hc_init_          = nil;
    id<MTLComputePipelineState> pso_hc_norm_          = nil;
    id<MTLComputePipelineState> pso_hc_split_silu_    = nil;
    id<MTLComputePipelineState> pso_hc_gate_collapse_ = nil;
    id<MTLComputePipelineState> pso_hc_combine_       = nil;
    id<MTLComputePipelineState> pso_hc_up_collapse_q4_ = nil;
    id<MTLComputePipelineState> pso_ple_gate_         = nil;
    id<MTLComputePipelineState> pso_ple_conv_         = nil;
    id<MTLComputePipelineState> pso_g4_ple_combine_   = nil;
    id<MTLComputePipelineState> pso_g4_ple_gate_      = nil;
    id<MTLComputePipelineState> pso_g4_scale_         = nil;
    id<MTLComputePipelineState> pso_g4_qk_512_        = nil;
    id<MTLComputePipelineState> pso_g4_gqa_512_       = nil;
    id<MTLComputePipelineState> pso_qsa_kraw_         = nil;
    id<MTLComputePipelineState> pso_qsa_kpool_        = nil;
    id<MTLComputePipelineState> pso_qsa_qnorm_        = nil;
    id<MTLComputePipelineState> pso_qsa_topk_         = nil;
    id<MTLComputePipelineState> pso_mtp_eh_concat_    = nil;
    id<MTLComputePipelineState> pso_layernorm_        = nil;
    id<MTLComputePipelineState> pso_vit_qkv_rope2d_   = nil;
    id<MTLComputePipelineState> pso_vit_bidir_attn_   = nil;
    id<MTLComputePipelineState> pso_vit_bidir_attn_mma_[17] = { nil };
    id<MTLComputePipelineState> pso_vit_spatial_      = nil;
    id<MTLComputePipelineState> pso_vit_win_attn_4x4_ = nil;
    id<MTLComputePipelineState> pso_argmax_s2_        = nil;
    id<MTLComputePipelineState> pso_img_              = nil;

    size_t vit_scratch_cap_ = 0;
    id<MTLBuffer> vit_scratch_buf_ = nil;

    size_t io_cap_bytes_ = 0;
    id<MTLBuffer> in_buf_  = nil;
    id<MTLBuffer> out_buf_ = nil;
    std::vector<MmapRegion> mmap_regions_;
    std::vector<NocopyEntry> nocopy_cache_;

    bool graph_ready_ = false;
    LlmModelGraphDesc graph_desc_ {};
    std::vector<LlmLayerGraphDesc> graph_layers_;
    id<MTLBuffer> graph_wbuf_ = nil;
    const uint8_t* graph_wbase_ = nullptr;
    id<MTLBuffer> graph_scratch_ = nil;
    GraphScratchLayout graph_layout_ {};
    uint32_t graph_max_m_ = 0;
    uint32_t graph_max_ctx_ = 0;
};

std::unique_ptr<ComputeBackend> create_metal_backend(ComputeBackend* cpu_fallback) {
    auto b = std::make_unique<MetalBackend>(cpu_fallback);
    if (!b->init()) return nullptr;
    return b;
}

} // namespace pocketrt

#else

namespace pocketrt {
std::unique_ptr<ComputeBackend> create_metal_backend(ComputeBackend*) {
    return nullptr;
}
} // namespace pocketrt

#endif
