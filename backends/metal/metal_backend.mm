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

    bool forward_llm_unified_graph(const LlmGraphRunParams& rp) override {
        if (!graph_ready_ || !is_foreground_.load(std::memory_order_relaxed)) return false;
        if (!rp.kv_cache || !rp.input_embeds || rp.batch_m == 0 || rp.batch_m > graph_max_m_) return false;
        if (rp.kv_cache->is_lastkv_mode() != graph_desc_.has_lastkv) return false;
        if (graph_desc_.has_lastkv && rp.kv_cache->lastkv_chunk_size() > 0 && rp.batch_m > rp.kv_cache->lastkv_chunk_size()) return false;
        const bool is_2zone = rp.kv_cache->is_turbo3_2zone_kv() && rp.kv_cache->has_hot_ring();
        if ((rp.kv_cache->is_turbo3_2zone_kv() || rp.kv_cache->has_hot_ring()) && !is_2zone) return false;
        if (rp.compute_all_logits && rp.batch_m > 4u) return false;

        std::lock_guard<std::mutex> lk(gpu_mu_);

        id<MTLBuffer> kv_buf = bind_nocopy_cached(rp.kv_cache->raw_kv_mmap_base(), rp.kv_cache->raw_kv_total_bytes());
        if (!kv_buf) return false;

        const uint32_t pre_hot_floor  = (rp.start_pos > rp.kv_cache->hot_max_written_end()) ? rp.start_pos : rp.kv_cache->hot_valid_floor();
        const uint32_t pre_hot_end    = rp.kv_cache->hot_max_written_end();
        id<MTLBuffer> hot_buf   = nil;
        id<MTLBuffer> quest_buf = nil;
        if (is_2zone) {
            if (!pso_2zone_store_) pso_2zone_store_ = make_pso(@"prt_2zone_hot_fp16_store");
            if (!pso_quest_upd_)   pso_quest_upd_   = make_pso(@"prt_quest_update_pages");
            if (!pso_2zone_store_ || !pso_quest_upd_) return false;
            hot_buf = bind_nocopy_cached(rp.kv_cache->raw_hot_mmap_base(), rp.kv_cache->raw_hot_mmap_bytes());
            if (!hot_buf) return false;
            if (rp.kv_cache->has_quest_bounds()) {
                quest_buf = bind_nocopy_cached(rp.kv_cache->raw_quest_mmap_base(), rp.kv_cache->raw_quest_mmap_bytes());
                if (!quest_buf) return false;
            }
            rp.kv_cache->prepare_hot_ring_gpu_write(rp.start_pos, rp.batch_m);
        }

        const uint32_t pre_cons_floor = (rp.start_pos > rp.kv_cache->lastkv_max_written_end()) ? rp.start_pos : rp.kv_cache->lastkv_valid_floor();
        const uint32_t pre_cons_end   = rp.kv_cache->lastkv_max_written_end();
        id<MTLBuffer> cons_buf = nil;
        if (graph_desc_.has_lastkv && rp.kv_cache->lastkv_num_consumers() > 0u) {
            if (!pso_lkv_gqa_ || !pso_lkv_store_) return false;
            cons_buf = bind_nocopy_cached(rp.kv_cache->raw_cons_mmap_base(), rp.kv_cache->raw_cons_mmap_bytes());
            if (!cons_buf) return false;
            rp.kv_cache->prepare_lastkv_consumer_gpu_write(rp.start_pos, rp.batch_m);
        }

        id<MTLBuffer> rec_buf = nil;
        if (graph_desc_.hybrid_qwen35 || graph_desc_.hybrid_lfm2 || graph_desc_.is_qwen4) {
            rec_buf = bind_nocopy_cached(rp.kv_cache->recurrent_data(), rp.kv_cache->recurrent_mmap_bytes());
            if (!rec_buf) return false;
        }
        id<MTLBuffer> ple_buf = nil;
        if (graph_desc_.is_qwen4 && graph_desc_.has_ple && rp.ple_emb) {
            ple_buf = bind_nocopy_cached(rp.kv_cache->ple_conv_state(), rp.kv_cache->ple_conv_mmap_bytes());
            if (!ple_buf) return false;
        }
        id<MTLBuffer> qsa_buf = nil;
        if (graph_desc_.is_qwen4 && graph_desc_.indexer_kpool > 1u && rp.kv_cache->raw_qsa_mmap_base()) {
            qsa_buf = bind_nocopy_cached(rp.kv_cache->raw_qsa_mmap_base(), rp.kv_cache->raw_qsa_total_bytes());
            if (!qsa_buf) return false;
        }
        id<MTLBuffer> rec_snap_buf = nil;
        if (rp.rec_step0_snap_buf && rp.kv_cache->recurrent_mmap_bytes() > 0) {
            rec_snap_buf = bind_nocopy_cached(rp.rec_step0_snap_buf, rp.kv_cache->recurrent_mmap_bytes());
            if (!rec_snap_buf) return false;
        }
        id<MTLBuffer> ple_snap_buf = nil;
        if (rp.ple_step0_snap_buf && rp.kv_cache->ple_conv_mmap_bytes() > 0) {
            ple_snap_buf = bind_nocopy_cached(rp.ple_step0_snap_buf, rp.kv_cache->ple_conv_mmap_bytes());
            if (!ple_snap_buf) return false;
        }

        const auto& gd = graph_desc_;
        const auto& L  = graph_layout_;
        const uint32_t M   = rp.batch_m;
        const uint32_t h   = gd.hidden_dim;
        const uint32_t ffn = gd.ffn_dim;
        const uint32_t nh  = gd.n_heads;
        const uint32_t nkv = gd.n_kv_heads;
        const uint32_t hd  = gd.head_dim;
        const uint32_t q_dim  = nh * hd;
        const uint32_t kv_dim = nkv * hd;
        const uint32_t hc     = gd.is_qwen4 ? gd.hc_mult : 1u;
        const uint32_t hc_dim = hc * h;
        const uint32_t hc_lr  = gd.hc_low_rank;
        const uint32_t kv_mode = rp.kv_cache->is_k8v3_kv() ? 3u
                               : ((rp.kv_cache->is_turbo3_kv() || is_2zone) ? 2u : (rp.kv_cache->is_q4_kv() ? 1u : 0u));
        const uint64_t kv_layer_stride   = rp.kv_cache->raw_kv_layer_stride_bytes();
        const uint64_t kv_v_layer_stride = rp.kv_cache->raw_v_layer_stride_bytes();
        const uint64_t kv_half_bytes     = rp.kv_cache->raw_kv_half_bytes();
        const float base_attn_scale = (gd.attn_scale_override > 0.0f)
            ? gd.attn_scale_override
            : (1.0f / std::sqrt(static_cast<float>(hd)));
        const float attn_scale = (gd.rope_yarn_attn_factor * gd.rope_yarn_attn_factor) * base_attn_scale;

        auto* sb_bytes = static_cast<uint8_t*>([graph_scratch_ contents]);
        std::memcpy(sb_bytes + L.x, rp.input_embeds, size_t(M) * h * sizeof(float));
        if (gd.is_qwen4 && gd.has_ple && rp.ple_emb) {
            std::memcpy(sb_bytes + L.ple_emb, rp.ple_emb, size_t(M) * gd.ple_dim * sizeof(float));
        }
        const bool has_g4_ple = (gd.is_gemma4 && gd.gemma4_ple_dim > 0u && rp.ple_emb &&
                                 gd.gemma4_ple_model_proj.data && gd.gemma4_ple_proj_norm.data);
        if (has_g4_ple) {
            std::memcpy(sb_bytes + L.g4_ple_in, rp.ple_emb,
                        size_t(M) * size_t(gd.n_layers) * gd.gemma4_ple_dim * sizeof(float));
        }
        if (rp.pos_4d && gd.use_imrope) {
            std::memcpy(sb_bytes + L.pos4d, rp.pos_4d, size_t(M) * 4ULL * sizeof(int32_t));
        }
        const bool has_ds = (gd.use_imrope && rp.deepstack_data && rp.deepstack_count > 0 &&
                             rp.deepstack_n_layers > 0 && rp.deepstack_n_layers <= 3u);
        if (has_ds) {
            std::memcpy(sb_bytes + L.ds_buf, rp.deepstack_data,
                        size_t(rp.deepstack_count) * rp.deepstack_n_layers * h * sizeof(float));
        }
        const int out_slot = tensor_type_to_slot(gd.output_weight.type);
        const bool use_sparse = (rp.out_logits && !rp.compute_all_logits &&
                                 rp.active_logit_rows && rp.num_active_logit_rows > 0 &&
                                 rp.num_active_logit_rows * 8u < gd.vocab_size &&
                                 out_slot >= 0 && pso_sparse_spec_[out_slot] != nil);
        if (use_sparse) {
            std::memcpy(sb_bytes + L.row_ids, rp.active_logit_rows, size_t(rp.num_active_logit_rows) * sizeof(uint32_t));
        }
        const int lm_rms_idx = gd.is_qwen4 ? 0 : 1;
        const bool do_gpu_argmax = (rp.out_argmax_token && rp.out_argmax_computed &&
                                    gd.final_logit_softcap <= 0.0f &&
                                    (!rp.compute_all_logits || rp.out_argmax_all_m) && !use_sparse &&
                                    out_slot >= 0 &&
                                    (rp.out_argmax_all_m && M > 1u
                                        ? (M <= 4u && pso_lm_argmax_m_[0][out_slot] != nil)
                                        : (pso_lm_argmax_[lm_rms_idx][out_slot] != nil)));
        const bool need_logits = (rp.out_logits != nullptr) || do_gpu_argmax;

        id<MTLComputePipelineState> gqa_pso = gd.is_gemma4 ? nil : get_gqa_pso(hd);
        id<MTLComputePipelineState> gqa_flash_pso = (!gd.is_gemma4 && (hd == 64u || hd == 128u || hd == 256u)) ? get_gqa_flash_pso(hd) : nil;
        id<MTLComputePipelineState> gqa_qsa_pso = (qsa_buf != nil) ? get_gqa_qsa_pso(hd) : nil;
        id<MTLComputePipelineState> gqa_2zone_pso = is_2zone ? get_gqa_2zone_pso(hd) : nil;
        if ((!gd.is_gemma4 && !gqa_pso) || (gd.is_gemma4 && (!pso_g4_qk_512_ || !pso_g4_gqa_512_)) || (is_2zone && !gqa_2zone_pso)) return false;

        auto woff = [&](const GraphTensorRef& ref) -> uint64_t {
            return ref.data ? static_cast<uint64_t>(static_cast<const uint8_t*>(ref.data) - graph_wbase_) : 0ULL;
        };

        @autoreleasepool {
            id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

            id<MTLResource> res_scratch = graph_scratch_;
            id<MTLResource> res_s_kv[5] = { graph_scratch_, kv_buf, nil, nil, nil };
            NSUInteger n_res_kv = 2u;
            if (hot_buf)   res_s_kv[n_res_kv++] = hot_buf;
            if (quest_buf) res_s_kv[n_res_kv++] = quest_buf;
            if (cons_buf)  res_s_kv[n_res_kv++] = cons_buf;
            id<MTLResource> res_s_rec[3] = { graph_scratch_, rec_buf, rec_snap_buf ? rec_snap_buf : rec_buf };
            id<MTLResource> res_s_ple[3] = { graph_scratch_, ple_buf, ple_snap_buf ? ple_snap_buf : ple_buf };
            id<MTLResource> res_s_qsa[2] = { graph_scratch_, qsa_buf };
            auto barrier = [&]() {
                [enc memoryBarrierWithResources:&res_scratch count:1];
            };
            auto barrier_kv = [&]() {
                [enc memoryBarrierWithResources:res_s_kv count:n_res_kv];
            };
            auto barrier_rec = [&]() {
                [enc memoryBarrierWithResources:res_s_rec count:(rec_snap_buf ? 3 : 2)];
            };
            auto barrier_ple = [&]() {
                [enc memoryBarrierWithResources:res_s_ple count:(ple_snap_buf ? 3 : 2)];
            };
            auto barrier_qsa = [&]() {
                [enc memoryBarrierWithResources:res_s_qsa count:2];
            };

            auto enc_rmsnorm = [&](size_t x_off, const GraphTensorRef& w, size_t y_off, uint32_t rows, uint32_t dim,
                                   uint32_t add_res = 0u, float res_scale = 1.0f) {
                RmsParamsHost rp_h { woff(w), rows, dim, gd.rms_eps, add_res, res_scale };
                [enc setComputePipelineState:pso_rmsnorm_];
                [enc setBuffer:graph_scratch_ offset:x_off atIndex:0];
                [enc setBuffer:graph_wbuf_    offset:0     atIndex:1];
                [enc setBuffer:graph_scratch_ offset:y_off atIndex:2];
                [enc setBytes:&rp_h length:sizeof(rp_h) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            };

            auto enc_linear = [&](const GraphTensorRef& w, size_t x_off, size_t y_off,
                                  uint32_t m_cnt, uint32_t out_d, uint32_t in_d,
                                  uint32_t mode, float scale, const GraphTensorRef& bias = {},
                                  const GraphTensorRef& rms_w = {}) {
                const bool use_rms = (rms_w.data != nullptr && m_cnt < 8u);
                MvParamsHost mp { woff(w), woff(bias), use_rms ? woff(rms_w) : 0ULL, m_cnt, out_d, in_d, mode, scale, gd.rms_eps };
                const bool is_float_t = (w.type == TensorType::F16 || w.type == TensorType::BF16 || w.type == TensorType::F32);
                const int slot = tensor_type_to_slot(w.type);
                if (m_cnt >= 8u && slot >= 0 && (is_float_t || (in_d % 32u == 0))) {
                    if (m_cnt <= 10u) {
                        [enc setComputePipelineState:pso_gemm8x32_[slot]];
                        [enc setBuffer:graph_wbuf_    offset:0     atIndex:0];
                        [enc setBuffer:graph_scratch_ offset:x_off atIndex:1];
                        [enc setBuffer:graph_scratch_ offset:y_off atIndex:2];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((out_d + 31u) / 32u, (m_cnt + 7u) / 8u, 1)
                            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    } else if (m_cnt >= 64u && pso_gemm64x32_[slot] != nil) {
                        [enc setComputePipelineState:pso_gemm64x32_[slot]];
                        [enc setBuffer:graph_wbuf_    offset:0     atIndex:0];
                        [enc setBuffer:graph_scratch_ offset:x_off atIndex:1];
                        [enc setBuffer:graph_scratch_ offset:y_off atIndex:2];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((out_d + 31u) / 32u, (m_cnt + 63u) / 64u, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        [enc setComputePipelineState:pso_gemm32x32_[slot]];
                        [enc setBuffer:graph_wbuf_    offset:0     atIndex:0];
                        [enc setBuffer:graph_scratch_ offset:x_off atIndex:1];
                        [enc setBuffer:graph_scratch_ offset:y_off atIndex:2];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((out_d + 31u) / 32u, (m_cnt + 31u) / 32u, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                } else {
                    const int ri = use_rms ? 1 : 0;
                    id<MTLComputePipelineState> pso = nil;
                    const uint32_t rows_per_tg = 2u;
                    if      (w.type == TensorType::Q4_0) pso = pso_q4_0_mv_[ri];
                    else if (w.type == TensorType::Q4_1) pso = pso_q4_1_mv_[ri];
                    else if (w.type == TensorType::Q5_0) pso = pso_q5_0_mv_[ri];
                    else if (w.type == TensorType::Q5_1) pso = pso_q5_1_mv_[ri];
                    else if (w.type == TensorType::Q8_0) pso = pso_q8_0_mv_[ri];
                    else if (w.type == TensorType::Q2_K) pso = pso_q2_k_mv_[ri];
                    else if (w.type == TensorType::Q3_K) pso = pso_q3_k_mv_[ri];
                    else if (w.type == TensorType::Q4_K)   pso = pso_q4_k_mv_[ri];
                    else if (w.type == TensorType::Q5_K)   pso = pso_q5_k_mv_[ri];
                    else if (w.type == TensorType::Q6_K)   pso = pso_q6_k_mv_[ri];
                    else if (w.type == TensorType::IQ4_NL) pso = pso_iq4_nl_mv_[ri];
                    else if (w.type == TensorType::IQ4_XS) pso = pso_iq4_xs_mv_[ri];
                    else                                   pso = pso_float_mv_[ri][slot];
                    [enc setComputePipelineState:pso];
                    [enc setBuffer:graph_wbuf_    offset:0     atIndex:0];
                    [enc setBuffer:graph_scratch_ offset:x_off atIndex:1];
                    [enc setBuffer:graph_scratch_ offset:y_off atIndex:2];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((out_d + rows_per_tg - 1u) / rows_per_tg, m_cnt, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
            };

            const bool fuse_rms_decode = (M < 8u);

            auto enc_ffn = [&](const LlmLayerGraphDesc& lw, const GraphTensorRef& norm_w, float res_scale, uint32_t layer_ffn = 0u) {
                const uint32_t eff_ffn = layer_ffn ? layer_ffn : ffn;
                const size_t ffn_in = fuse_rms_decode ? L.x : L.xn;
                const GraphTensorRef ffn_rms = fuse_rms_decode ? norm_w : GraphTensorRef{};
                if (!fuse_rms_decode) {
                    enc_rmsnorm(L.x, norm_w, L.xn, M, h);
                    barrier();
                }
                const bool fused_gu = (!gd.ffn_gelu && M < 8u && lw.w_gate.type == lw.w_up.type &&
                    (lw.w_gate.type == TensorType::Q4_0 || lw.w_gate.type == TensorType::Q8_0 || lw.w_gate.type == TensorType::Q4_K));
                if (fused_gu) {
                    const int ri = fuse_rms_decode ? 1 : 0;
                    GateUpParamsHost gp { woff(lw.w_gate), woff(lw.w_up), fuse_rms_decode ? woff(norm_w) : 0ULL, M, eff_ffn, h, gd.rms_eps };
                    id<MTLComputePipelineState> pso = (lw.w_gate.type == TensorType::Q4_0) ? pso_q4_0_gu_[ri]
                        : ((lw.w_gate.type == TensorType::Q8_0) ? pso_q8_0_gu_[ri] : pso_q4_k_gu_[ri]);
                    [enc setComputePipelineState:pso];
                    [enc setBuffer:graph_wbuf_    offset:0      atIndex:0];
                    [enc setBuffer:graph_scratch_ offset:ffn_in atIndex:1];
                    [enc setBuffer:graph_scratch_ offset:L.act  atIndex:2];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(eff_ffn, M, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    barrier();
                } else {
                    enc_linear(lw.w_gate, ffn_in, L.gate, M, eff_ffn, h, 0u, 1.0f, {}, ffn_rms);
                    enc_linear(lw.w_up,   ffn_in, L.up,   M, eff_ffn, h, 0u, 1.0f, {}, ffn_rms);
                    barrier();
                    uint32_t n_el = M * eff_ffn;
                    [enc setComputePipelineState:(gd.ffn_gelu ? pso_geglu_ : pso_swiglu_)];
                    [enc setBuffer:graph_scratch_ offset:L.gate atIndex:0];
                    [enc setBuffer:graph_scratch_ offset:L.up   atIndex:1];
                    [enc setBuffer:graph_scratch_ offset:L.act  atIndex:2];
                    [enc setBytes:&n_el length:sizeof(n_el) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((n_el + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barrier();
                }
                if (lw.post_ffn_norm.data) {
                    enc_linear(lw.w_down, L.act, L.xn, M, h, eff_ffn, 0u, 1.0f);
                    barrier();
                    enc_rmsnorm(L.xn, lw.post_ffn_norm, L.x, M, h, 1u, res_scale);
                    barrier();
                } else {
                    enc_linear(lw.w_down, L.act, L.x, M, h, eff_ffn, 1u, res_scale);
                    barrier();
                }
            };

            auto enc_moe_ffn = [&](const LlmLayerGraphDesc& lw, size_t x_in_off, size_t out_off,
                                   bool add_residual, float res_scale) {
                const uint32_t n_exp = gd.n_experts;
                const uint32_t top_k = gd.n_experts_used;
                const uint32_t e_ffn = gd.expert_ffn_dim;
                const uint32_t s_ffn = gd.shared_ffn_dim;
                const bool has_sh = (lw.ffn_gate_shexp.data && lw.ffn_up_shexp.data && lw.ffn_down_shexp.data);
                const bool has_sh_gate = has_sh && (lw.ffn_gate_inp_shexp.data != nullptr);

                // Step 1: Router + Shared Expert (fused gate+up+swiglu when M<8!) CONCURRENTLY!
                const bool fused_sh_gu = (has_sh && M < 8u && lw.ffn_gate_shexp.type == lw.ffn_up_shexp.type &&
                    (lw.ffn_gate_shexp.type == TensorType::Q4_0 || lw.ffn_gate_shexp.type == TensorType::Q8_0 ||
                     lw.ffn_gate_shexp.type == TensorType::Q4_K));
                enc_linear(lw.ffn_gate_inp, x_in_off, L.moe_logits, M, n_exp, h, 0u, 1.0f);
                if (has_sh) {
                    if (has_sh_gate) enc_linear(lw.ffn_gate_inp_shexp, x_in_off, L.moe_sh_gate, M, 1u, h, 0u, 1.0f);
                    if (fused_sh_gu) {
                        GateUpParamsHost gp { woff(lw.ffn_gate_shexp), woff(lw.ffn_up_shexp), 0ULL, M, s_ffn, h, gd.rms_eps };
                        id<MTLComputePipelineState> pso = (lw.ffn_gate_shexp.type == TensorType::Q4_0) ? pso_q4_0_gu_[0]
                            : ((lw.ffn_gate_shexp.type == TensorType::Q8_0) ? pso_q8_0_gu_[0] : pso_q4_k_gu_[0]);
                        [enc setComputePipelineState:pso];
                        [enc setBuffer:graph_wbuf_    offset:0        atIndex:0];
                        [enc setBuffer:graph_scratch_ offset:x_in_off atIndex:1];
                        [enc setBuffer:graph_scratch_ offset:L.act    atIndex:2];
                        [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(s_ffn, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    } else {
                        enc_linear(lw.ffn_gate_shexp, x_in_off, L.gate, M, s_ffn, h, 0u, 1.0f);
                        enc_linear(lw.ffn_up_shexp,   x_in_off, L.up,   M, s_ffn, h, 0u, 1.0f);
                    }
                }
                barrier();

                // Step 2: Top-K Softmax + Shared Expert (Down if fused_sh_gu, else SwiGLU) CONCURRENTLY!
                MoeTopkParamsHost tp { M, n_exp, top_k, gd.expert_weights_scale };
                [enc setComputePipelineState:pso_moe_topk_];
                [enc setBuffer:graph_scratch_ offset:L.moe_logits atIndex:0];
                [enc setBuffer:graph_scratch_ offset:L.moe_ids    atIndex:1];
                [enc setBuffer:graph_scratch_ offset:L.moe_w      atIndex:2];
                [enc setBytes:&tp length:sizeof(tp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                if (has_sh) {
                    if (fused_sh_gu) {
                        enc_linear(lw.ffn_down_shexp, L.act, L.moe_sh_out, M, h, s_ffn, 0u, 1.0f);
                    } else {
                        uint32_t n_el = M * s_ffn;
                        [enc setComputePipelineState:pso_swiglu_];
                        [enc setBuffer:graph_scratch_ offset:L.gate atIndex:0];
                        [enc setBuffer:graph_scratch_ offset:L.up   atIndex:1];
                        [enc setBuffer:graph_scratch_ offset:L.act  atIndex:2];
                        [enc setBytes:&n_el length:sizeof(n_el) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((n_el + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                }
                barrier();

                // Step 3: Routed Experts Gate+Up+SwiGLU (NR=2!) + Shared Expert Down (if not already done) CONCURRENTLY!
                const bool merged_gu = (lw.ffn_gate_up_exps.data != nullptr);
                const TensorType tg = merged_gu ? lw.ffn_gate_up_exps.type : lw.ffn_gate_exps.type;
                const TensorType tu = merged_gu ? lw.ffn_gate_up_exps.type : lw.ffn_up_exps.type;
                const uint64_t rsg = tensor_row_bytes(tg, h);
                const uint64_t rsu = tensor_row_bytes(tu, h);
                const uint64_t wg_off = merged_gu ? woff(lw.ffn_gate_up_exps) : woff(lw.ffn_gate_exps);
                const uint64_t wu_off = merged_gu ? (woff(lw.ffn_gate_up_exps) + uint64_t(e_ffn) * rsg) : woff(lw.ffn_up_exps);
                const uint64_t eg_str = lw.moe_expert_stride
                    ? static_cast<uint64_t>(lw.moe_expert_stride)
                    : (uint64_t(merged_gu ? (2u * e_ffn) : e_ffn) * rsg);
                const uint64_t eu_str = lw.moe_expert_stride
                    ? static_cast<uint64_t>(lw.moe_expert_stride)
                    : (uint64_t(merged_gu ? (2u * e_ffn) : e_ffn) * rsu);
                MoeGateUpParamsHost gup { wg_off, wu_off, eg_str, eu_str, rsg, rsu, M, top_k, e_ffn, h };
                [enc setComputePipelineState:pso_moe_gu_[tensor_type_to_slot(tg)][tensor_type_to_slot(tu)]];
                [enc setBuffer:graph_wbuf_    offset:0         atIndex:0];
                [enc setBuffer:graph_scratch_ offset:x_in_off  atIndex:1];
                [enc setBuffer:graph_scratch_ offset:L.moe_ids atIndex:2];
                [enc setBuffer:graph_scratch_ offset:L.moe_act atIndex:3];
                [enc setBytes:&gup length:sizeof(gup) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((e_ffn + 1u) / 2u, top_k, M) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                if (has_sh && !fused_sh_gu) {
                    enc_linear(lw.ffn_down_shexp, L.act, L.moe_sh_out, M, h, s_ffn, 0u, 1.0f);
                }
                barrier();

                // Step 4: Routed Experts Down (NR=2!) + Fused Weighted Accum + Shared Expert Gate + Residual Add!
                const uint64_t rsd = tensor_row_bytes(lw.ffn_down_exps.type, e_ffn);
                const uint64_t ed_str = lw.moe_expert_stride
                    ? static_cast<uint64_t>(lw.moe_expert_stride)
                    : (uint64_t(h) * rsd);
                MoeDownParamsHost mdp {
                    woff(lw.ffn_down_exps), ed_str, rsd,
                    M, top_k, e_ffn, h,
                    has_sh ? 1u : 0u, has_sh_gate ? 1u : 0u, add_residual ? 1u : 0u, res_scale
                };
                [enc setComputePipelineState:pso_moe_down_[tensor_type_to_slot(lw.ffn_down_exps.type)]];
                [enc setBuffer:graph_wbuf_    offset:0             atIndex:0];
                [enc setBuffer:graph_scratch_ offset:L.moe_act     atIndex:1];
                [enc setBuffer:graph_scratch_ offset:L.moe_ids     atIndex:2];
                [enc setBuffer:graph_scratch_ offset:L.moe_w       atIndex:3];
                [enc setBuffer:graph_scratch_ offset:L.moe_sh_out  atIndex:4];
                [enc setBuffer:graph_scratch_ offset:L.moe_sh_gate atIndex:5];
                [enc setBuffer:graph_scratch_ offset:out_off       atIndex:6];
                [enc setBytes:&mdp length:sizeof(mdp) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake((h + 1u) / 2u, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                barrier();
            };

            auto enc_hc_norm = [&](size_t in_off, const GraphTensorRef& w, size_t out_off, uint32_t m_cnt) {
                HcNormParamsHost np { woff(w), m_cnt, hc, h, gd.rms_eps };
                [enc setComputePipelineState:pso_hc_norm_];
                [enc setBuffer:graph_scratch_ offset:in_off  atIndex:0];
                [enc setBuffer:graph_wbuf_    offset:0       atIndex:1];
                [enc setBuffer:graph_scratch_ offset:out_off atIndex:2];
                [enc setBytes:&np length:sizeof(np) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(hc, m_cnt, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            };

            // Returns true if inject scalars are stored inline at L.hc_lo_raw[m*(hc_lr+hc) + hc_lr..+hc-1]
            auto enc_hc_mix = [&](size_t in_hc_off, uint32_t m_cnt,
                                  const GraphTensorRef& w_norm, const GraphTensorRef& w_down,
                                  const GraphTensorRef& w_up, const GraphTensorRef& w_inj,
                                  const GraphTensorRef& w_down_inj, size_t out_mixed_off, size_t out_inj_off) -> bool {
                const float inv_hc = 1.0f / static_cast<float>(hc);
                enc_hc_norm(in_hc_off, w_norm, L.hc_xn, m_cnt);
                barrier();
                const bool merged_di = (w_down_inj.data != nullptr);
                if (merged_di) {
                    enc_linear(w_down_inj, L.hc_xn, L.hc_lo_raw, m_cnt, hc_lr + hc, hc_dim, 0u, inv_hc);
                    barrier();
                    if (m_cnt < 8u && w_up.type == TensorType::Q4_0 && (hc_lr % 32u) == 0 && pso_hc_up_collapse_q4_ != nil) {
                        HcUpCollapseParamsHost ucp { woff(w_up), m_cnt, hc, h, hc_lr, hc_lr + hc, inv_hc };
                        [enc setComputePipelineState:pso_hc_up_collapse_q4_];
                        [enc setBuffer:graph_wbuf_    offset:0             atIndex:0];
                        [enc setBuffer:graph_scratch_ offset:L.hc_lo_raw   atIndex:1];
                        [enc setBuffer:graph_scratch_ offset:L.hc_xn       atIndex:2];
                        [enc setBuffer:graph_scratch_ offset:out_mixed_off atIndex:3];
                        [enc setBytes:&ucp length:sizeof(ucp) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(h, m_cnt, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        barrier();
                        return true;
                    }
                    HcSplitSiluParamsHost sp { m_cnt, hc_lr, hc, out_inj_off ? 1u : 0u };
                    const uint32_t tot = m_cnt * (hc_lr + (out_inj_off ? hc : 0u));
                    [enc setComputePipelineState:pso_hc_split_silu_];
                    [enc setBuffer:graph_scratch_ offset:L.hc_lo_raw  atIndex:0];
                    [enc setBuffer:graph_scratch_ offset:L.hc_lo      atIndex:1];
                    [enc setBuffer:graph_scratch_ offset:out_inj_off  atIndex:2];
                    [enc setBytes:&sp length:sizeof(sp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((tot + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barrier();
                } else {
                    enc_linear(w_down, L.hc_xn, L.hc_lo_raw, m_cnt, hc_lr, hc_dim, 0u, inv_hc);
                    if (out_inj_off && w_inj.data) {
                        enc_linear(w_inj, L.hc_xn, out_inj_off, m_cnt, hc, hc_dim, 0u, inv_hc);
                    }
                    barrier();
                    if (m_cnt < 8u && w_up.type == TensorType::Q4_0 && (hc_lr % 32u) == 0 && pso_hc_up_collapse_q4_ != nil) {
                        HcUpCollapseParamsHost ucp { woff(w_up), m_cnt, hc, h, hc_lr, hc_lr, inv_hc };
                        [enc setComputePipelineState:pso_hc_up_collapse_q4_];
                        [enc setBuffer:graph_wbuf_    offset:0             atIndex:0];
                        [enc setBuffer:graph_scratch_ offset:L.hc_lo_raw   atIndex:1];
                        [enc setBuffer:graph_scratch_ offset:L.hc_xn       atIndex:2];
                        [enc setBuffer:graph_scratch_ offset:out_mixed_off atIndex:3];
                        [enc setBytes:&ucp length:sizeof(ucp) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(h, m_cnt, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        barrier();
                        return false;
                    }
                    HcSplitSiluParamsHost sp { m_cnt, hc_lr, hc, 0u };
                    const uint32_t tot = m_cnt * hc_lr;
                    [enc setComputePipelineState:pso_hc_split_silu_];
                    [enc setBuffer:graph_scratch_ offset:L.hc_lo_raw atIndex:0];
                    [enc setBuffer:graph_scratch_ offset:L.hc_lo     atIndex:1];
                    [enc setBuffer:graph_scratch_ offset:L.hc_inj    atIndex:2];
                    [enc setBytes:&sp length:sizeof(sp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((tot + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barrier();
                }
                enc_linear(w_up, L.hc_lo, L.hc_gate, m_cnt, hc_dim, hc_lr, 0u, 1.0f);
                barrier();
                HcGateCollapseParamsHost gcp { m_cnt, hc, h, inv_hc };
                [enc setComputePipelineState:pso_hc_gate_collapse_];
                [enc setBuffer:graph_scratch_ offset:L.hc_xn       atIndex:0];
                [enc setBuffer:graph_scratch_ offset:L.hc_gate     atIndex:1];
                [enc setBuffer:graph_scratch_ offset:out_mixed_off atIndex:2];
                [enc setBytes:&gcp length:sizeof(gcp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((m_cnt * h + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();
                return false;
            };

            auto enc_hc_combine = [&](size_t blk_out_off, uint32_t m_cnt, bool inj_inline_in_raw) {
                HcCombineParamsHost cp {
                    m_cnt, hc, h,
                    inj_inline_in_raw ? (hc_lr + hc) : hc,
                    inj_inline_in_raw ? hc_lr : 0u
                };
                [enc setComputePipelineState:pso_hc_combine_];
                [enc setBuffer:graph_scratch_ offset:L.res_hc                                atIndex:0];
                [enc setBuffer:graph_scratch_ offset:blk_out_off                           atIndex:1];
                [enc setBuffer:graph_scratch_ offset:(inj_inline_in_raw ? L.hc_lo_raw : L.hc_inj) atIndex:2];
                [enc setBytes:&cp length:sizeof(cp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((m_cnt * hc_dim + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();
            };

            auto lkv_dt_code = [](const GraphTensorRef& r) -> uint32_t {
                if (!r.data) return 0u;
                if (r.type == TensorType::F32) return 1u;
                if (r.type == TensorType::F16) return 2u;
                return (r.type == TensorType::BF16) ? 3u : 0u;
            };

            auto enc_qk_rope_kv_and_gqa = [&](uint32_t kv_slot,
                                              size_t q_src_off, size_t q_dst_off,
                                              size_t k_off, size_t v_off, size_t attn_out_off,
                                              const GraphTensorRef& qn, const GraphTensorRef& kn,
                                              bool q_interleaved_gate,
                                              const LlmLayerGraphDesc* qsa_lw = nullptr,
                                              bool qsa_need_sparse = false,
                                              float layer_rope_theta = 0.0f,
                                              const LlmLayerGraphDesc* lkv_lw = nullptr,
                                              bool lkv_donor_qsa = false,
                                              uint32_t swa_window = 0u) {
                const bool is_lkv_cons = (lkv_lw != nullptr && lkv_lw->lkv_consumer_slot >= 0);
                const uint64_t kl_off = uint64_t(kv_slot) * kv_layer_stride;
                const uint64_t vl_off = kv_half_bytes + uint64_t(kv_slot) * kv_v_layer_stride;
                const uint32_t rdims = gd.rope_dims ? gd.rope_dims : hd;
                const float eff_theta = (layer_rope_theta > 0.0f) ? layer_rope_theta : gd.rope_theta;
                const int32_t sect_d = std::max<int32_t>(1, gd.mrope_sections[0] + gd.mrope_sections[1] + gd.mrope_sections[2] + gd.mrope_sections[3]);
                uint32_t flg = 0u;
                if (gd.rope_neox || rp.pos_4d != nullptr) flg |= 1u;
                if (rp.pos_4d != nullptr && gd.use_imrope) flg |= 2u;
                if (qn.data) flg |= 4u;
                if (kn.data) flg |= 8u;
                if (kv_mode == 1u) flg |= 16u;
                else if (kv_mode == 2u) flg |= 64u;
                else if (kv_mode == 3u) flg |= 128u;
                if (q_interleaved_gate) flg |= 32u;
                if (is_2zone && !is_lkv_cons) flg |= 256u;
                if (is_lkv_cons) flg |= 512u;

                const uint64_t hot_row_f16 = uint64_t(nkv) * uint64_t(hd) * sizeof(uint16_t);
                const uint64_t hot_ring_lstride = uint64_t(rp.kv_cache->hot_ring_capacity()) * hot_row_f16;
                const uint64_t pin_lstride      = uint64_t(rp.kv_cache->pinned_fp16_capacity()) * hot_row_f16;
                const uint32_t eff_hot_slot     = is_lkv_cons ? gd.lastkv_donor_slot : kv_slot;
                const uint64_t hot_k_loff  = is_2zone ? (rp.kv_cache->raw_hot_k_ring_offset_bytes() + uint64_t(eff_hot_slot) * hot_ring_lstride) : 0ULL;
                const uint64_t hot_v_loff  = is_2zone ? (rp.kv_cache->raw_hot_v_ring_offset_bytes() + uint64_t(eff_hot_slot) * hot_ring_lstride) : 0ULL;
                const uint64_t pin_k_loff  = is_2zone ? (rp.kv_cache->raw_pin_k_offset_bytes()      + uint64_t(eff_hot_slot) * pin_lstride)      : 0ULL;
                const uint64_t pin_v_loff  = is_2zone ? (rp.kv_cache->raw_pin_v_offset_bytes()      + uint64_t(eff_hot_slot) * pin_lstride)      : 0ULL;
                const uint64_t pin_map_off = is_2zone ? rp.kv_cache->raw_pos_to_pin_offset_bytes() : 0ULL;
                const uint64_t quest_loff  = (is_2zone && !is_lkv_cons && quest_buf != nil) ? (uint64_t(kv_slot) * rp.kv_cache->raw_quest_layer_stride_bytes()) : 0ULL;

                QkRopeKvParamsHost qkp {
                    woff(qn), woff(kn), kl_off, vl_off,
                    M, rp.start_pos, nh, nkv, hd, rdims, rp.rope_base, flg,
                    gd.mrope_sections[0], gd.mrope_sections[1], gd.mrope_sections[2], sect_d,
                    eff_theta, gd.rms_eps,
                    gd.rope_scaling_type, gd.rope_orig_ctx, gd.rope_scaling_factor, gd.attn_temp_scale
                };
                [enc setComputePipelineState:pso_qk_rope_kv_];
                [enc setBuffer:graph_scratch_ offset:q_src_off atIndex:0];
                [enc setBuffer:graph_scratch_ offset:q_dst_off atIndex:1];
                [enc setBuffer:graph_scratch_ offset:k_off     atIndex:2];
                [enc setBuffer:graph_scratch_ offset:v_off     atIndex:3];
                [enc setBuffer:graph_wbuf_    offset:0         atIndex:4];
                [enc setBuffer:graph_scratch_ offset:L.pos4d   atIndex:5];
                [enc setBuffer:kv_buf         offset:0         atIndex:6];
                [enc setBytes:&qkp length:sizeof(qkp) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(is_lkv_cons ? (nh + nkv) : (nh + 2u * nkv), M, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                if (is_lkv_cons) {
                    const uint32_t cslot = static_cast<uint32_t>(lkv_lw->lkv_consumer_slot);
                    const uint32_t dslot = gd.lastkv_donor_slot;
                    if (lkv_donor_qsa && qsa_buf != nil && rp.start_pos > 0u) {
                        QsaQnormParamsHost qnp {
                            woff(lkv_lw->index_q_norm), 1u, gd.indexer_n_head, gd.indexer_head_size,
                            rdims, rp.rope_base, gd.rope_theta, gd.rms_eps,
                            gd.rope_scaling_type, gd.rope_orig_ctx, gd.rope_scaling_factor
                        };
                        [enc setComputePipelineState:pso_qsa_qnorm_];
                        [enc setBuffer:graph_scratch_ offset:L.qsa_q atIndex:0];
                        [enc setBuffer:graph_wbuf_    offset:0       atIndex:1];
                        [enc setBytes:&qnp length:sizeof(qnp) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(gd.indexer_n_head, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        barrier();
                        const uint32_t n_top_p   = std::max<uint32_t>(1u, gd.indexer_top_k / gd.indexer_kpool);
                        const uint32_t max_pools = std::max<uint32_t>(1u, graph_max_ctx_ / gd.indexer_kpool);
                        const uint64_t d_pool_off = rp.kv_cache->raw_qsa_pool_base_offset_bytes() +
                                                    uint64_t(dslot) * rp.kv_cache->raw_qsa_pool_layer_stride_bytes();
                        QsaTopkParamsHost tkp {
                            d_pool_off, 1u, rp.start_pos - 1u, gd.indexer_n_head, gd.indexer_head_size,
                            gd.indexer_kpool, n_top_p, max_pools,
                            1.0f / std::sqrt(static_cast<float>(gd.indexer_head_size))
                        };
                        [enc setComputePipelineState:pso_qsa_topk_];
                        [enc setBuffer:graph_scratch_ offset:L.qsa_q         atIndex:0];
                        [enc setBuffer:qsa_buf        offset:0               atIndex:1];
                        [enc setBuffer:graph_scratch_ offset:L.qsa_scores    atIndex:2];
                        [enc setBuffer:graph_scratch_ offset:L.qsa_sel_pools atIndex:3];
                        [enc setBuffer:graph_scratch_ offset:L.qsa_sel_cnt   atIndex:4];
                        [enc setBytes:&tkp length:sizeof(tkp) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    barrier_kv();

                    const uint32_t ad_types =
                        (lkv_dt_code(lkv_lw->lkv_mk_rope_a) <<  0) |
                        (lkv_dt_code(lkv_lw->lkv_mk_rope_b) <<  2) |
                        (lkv_dt_code(lkv_lw->lkv_mk_nope)   <<  4) |
                        (lkv_dt_code(lkv_lw->lkv_mv)        <<  6) |
                        (lkv_dt_code(lkv_lw->lkv_dynq_w1)   <<  8) |
                        (lkv_dt_code(lkv_lw->lkv_dynq_w2)   << 10) |
                        (lkv_dt_code(lkv_lw->lkv_dynq_w3)   << 12) |
                        (lkv_dt_code(lkv_lw->lkv_dyno_w1)   << 14) |
                        (lkv_dt_code(lkv_lw->lkv_dyno_wq)   << 16) |
                        (lkv_dt_code(lkv_lw->lkv_dyno_w2)   << 18);
                    const uint32_t n_top_p = (gd.indexer_kpool > 0u) ? std::max<uint32_t>(1u, gd.indexer_top_k / gd.indexer_kpool) : 0u;
                    LastKvGqaParamsHost lkp {
                        uint64_t(dslot) * kv_layer_stride,
                        kv_half_bytes + uint64_t(dslot) * kv_v_layer_stride,
                        rp.kv_cache->raw_cons_k_sink_off(cslot), rp.kv_cache->raw_cons_v_sink_off(cslot),
                        rp.kv_cache->raw_cons_k_ring_off(cslot), rp.kv_cache->raw_cons_v_ring_off(cslot),
                        rp.kv_cache->raw_cons_k_pin_off(cslot),  rp.kv_cache->raw_cons_v_pin_off(cslot),
                        rp.kv_cache->raw_cons_pos_to_pin_off(),
                        hot_k_loff, hot_v_loff, pin_k_loff, pin_v_loff, pin_map_off,
                        woff(lkv_lw->lkv_mk_rope_a), woff(lkv_lw->lkv_mk_rope_b),
                        woff(lkv_lw->lkv_mk_nope),   woff(lkv_lw->lkv_mv),
                        woff(lkv_lw->lkv_dynq_w1),   woff(lkv_lw->lkv_dynq_w2), woff(lkv_lw->lkv_dynq_w3),
                        woff(lkv_lw->lkv_dyno_w1),   woff(lkv_lw->lkv_dyno_wq), woff(lkv_lw->lkv_dyno_w2),
                        M, rp.start_pos, nh, nkv, hd,
                        kv_mode, is_2zone ? 1u : 0u, lkv_lw->lkv_xhdual ? 1u : 0u,
                        rp.kv_cache->lastkv_chunk_size(), rp.kv_cache->lastkv_sink_tokens(),
                        rp.kv_cache->lastkv_ring_capacity(), pre_cons_floor, pre_cons_end,
                        rp.kv_cache->pinned_len(), rp.kv_cache->max_seq_len(),
                        gd.lastkv_rotary_dim, gd.lastkv_dyn_rank, ad_types,
                        is_2zone ? rp.kv_cache->hot_window_tokens() : 0u,
                        is_2zone ? rp.kv_cache->hot_ring_capacity() : 0u,
                        pre_hot_floor, pre_hot_end,
                        lkv_donor_qsa ? 1u : 0u, gd.indexer_kpool, n_top_p,
                        attn_scale
                    };
                    [enc setComputePipelineState:pso_lkv_gqa_];
                    [enc setBuffer:graph_scratch_ offset:q_dst_off atIndex:0];
                    [enc setBuffer:graph_scratch_ offset:k_off     atIndex:1];
                    [enc setBuffer:graph_scratch_ offset:v_off     atIndex:2];
                    [enc setBuffer:kv_buf         offset:0         atIndex:3];
                    [enc setBuffer:cons_buf       offset:0         atIndex:4];
                    [enc setBuffer:graph_wbuf_    offset:0         atIndex:5];
                    [enc setBuffer:(hot_buf ? hot_buf : cons_buf) offset:0 atIndex:6];
                    [enc setBuffer:graph_scratch_ offset:(lkv_donor_qsa ? L.qsa_sel_pools : 0) atIndex:7];
                    [enc setBuffer:graph_scratch_ offset:(lkv_donor_qsa ? L.qsa_sel_cnt   : 0) atIndex:8];
                    [enc setBuffer:graph_scratch_ offset:attn_out_off atIndex:9];
                    [enc setBytes:&lkp length:sizeof(lkp) atIndex:10];
                    [enc setThreadgroupMemoryLength:(8u * hd * sizeof(float)) atIndex:0];
                    [enc dispatchThreadgroups:MTLSizeMake(nh, M, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barrier_kv();

                    LastKvStoreParamsHost lsp {
                        rp.kv_cache->raw_cons_k_sink_off(cslot), rp.kv_cache->raw_cons_v_sink_off(cslot),
                        rp.kv_cache->raw_cons_k_ring_off(cslot), rp.kv_cache->raw_cons_v_ring_off(cslot),
                        rp.kv_cache->raw_cons_k_pin_off(cslot),  rp.kv_cache->raw_cons_v_pin_off(cslot),
                        rp.kv_cache->raw_cons_pos_to_pin_off(),
                        M, rp.start_pos, nkv, hd,
                        rp.kv_cache->lastkv_sink_tokens(), rp.kv_cache->lastkv_ring_capacity(), 0u, 0u
                    };
                    [enc setComputePipelineState:pso_lkv_store_];
                    [enc setBuffer:graph_scratch_ offset:k_off atIndex:0];
                    [enc setBuffer:graph_scratch_ offset:v_off atIndex:1];
                    [enc setBuffer:cons_buf       offset:0     atIndex:2];
                    [enc setBytes:&lsp length:sizeof(lsp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(nkv, M, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    barrier_kv();
                    return;
                }

                if (is_2zone) {
                    barrier_kv();
                    const uint32_t p_first = rp.start_pos / QuantizedKVCache::kQuestPageSize;
                    const uint32_t p_last  = (rp.start_pos + M - 1u) / QuantizedKVCache::kQuestPageSize;
                    TwoZoneWriteParamsHost twp {
                        kl_off, hot_k_loff, hot_v_loff, pin_k_loff, pin_v_loff, pin_map_off, quest_loff,
                        M, rp.start_pos, nkv, hd, rp.kv_cache->hot_ring_capacity(), p_first, p_last - p_first + 1u
                    };
                    [enc setComputePipelineState:pso_2zone_store_];
                    [enc setBuffer:graph_scratch_ offset:k_off atIndex:0];
                    [enc setBuffer:graph_scratch_ offset:v_off atIndex:1];
                    [enc setBuffer:hot_buf        offset:0     atIndex:2];
                    [enc setBytes:&twp length:sizeof(twp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(nkv, M, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    if (quest_buf != nil) {
                        [enc setComputePipelineState:pso_quest_upd_];
                        [enc setBuffer:kv_buf    offset:0 atIndex:0];
                        [enc setBuffer:quest_buf offset:0 atIndex:1];
                        [enc setBytes:&twp length:sizeof(twp) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(p_last - p_first + 1u, nkv, 1)
                            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    }
                }

                const bool do_qsa_k = (qsa_lw && qsa_buf != nil && qsa_lw->index_k_proj.data &&
                                       gd.indexer_kpool > 1u && kv_slot < rp.kv_cache->qsa_num_layers());
                const uint64_t qsa_raw_off  = do_qsa_k ? (uint64_t(kv_slot) * rp.kv_cache->raw_qsa_raw_layer_stride_bytes()) : 0ULL;
                const uint64_t qsa_pool_off = do_qsa_k ? (rp.kv_cache->raw_qsa_pool_base_offset_bytes() + uint64_t(kv_slot) * rp.kv_cache->raw_qsa_pool_layer_stride_bytes()) : 0ULL;
                if (do_qsa_k) {
                    QsaKrawParamsHost krp { qsa_raw_off, M, rp.start_pos, gd.indexer_head_size };
                    [enc setComputePipelineState:pso_qsa_kraw_];
                    [enc setBuffer:graph_scratch_ offset:L.qsa_kraw atIndex:0];
                    [enc setBuffer:qsa_buf        offset:0          atIndex:1];
                    [enc setBytes:&krp length:sizeof(krp) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake((M * gd.indexer_head_size + 255u) / 256u, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    if (qsa_need_sparse) {
                        QsaQnormParamsHost qnp {
                            woff(qsa_lw->index_q_norm), M, gd.indexer_n_head, gd.indexer_head_size,
                            rdims, rp.rope_base, gd.rope_theta, gd.rms_eps,
                            gd.rope_scaling_type, gd.rope_orig_ctx, gd.rope_scaling_factor
                        };
                        [enc setComputePipelineState:pso_qsa_qnorm_];
                        [enc setBuffer:graph_scratch_ offset:L.qsa_q atIndex:0];
                        [enc setBuffer:graph_wbuf_    offset:0       atIndex:1];
                        [enc setBytes:&qnp length:sizeof(qnp) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(gd.indexer_n_head, M, 1)
                            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    }
                    barrier_qsa();
                    const uint32_t p_first = rp.start_pos / gd.indexer_kpool;
                    const uint32_t p_end   = (rp.start_pos + M) / gd.indexer_kpool;
                    if (p_end > p_first) {
                        const int32_t rope_delta = static_cast<int32_t>(rp.rope_base) - static_cast<int32_t>(rp.start_pos);
                        QsaKpoolParamsHost kpp {
                            qsa_raw_off, qsa_pool_off, woff(qsa_lw->index_k_norm),
                            p_first, p_end - p_first, gd.indexer_kpool, gd.indexer_head_size,
                            rdims, rope_delta, gd.rope_theta, gd.rms_eps,
                            gd.rope_scaling_type, gd.rope_orig_ctx, gd.rope_scaling_factor, 0u
                        };
                        [enc setComputePipelineState:pso_qsa_kpool_];
                        [enc setBuffer:qsa_buf     offset:0 atIndex:0];
                        [enc setBuffer:graph_wbuf_ offset:0 atIndex:1];
                        [enc setBytes:&kpp length:sizeof(kpp) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(p_end - p_first, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        barrier_qsa();
                    }
                }
                barrier_kv();

                if (do_qsa_k && qsa_need_sparse && gqa_qsa_pso != nil) {
                    const uint32_t n_top_pool = std::max<uint32_t>(1u, gd.indexer_top_k / gd.indexer_kpool);
                    const uint32_t max_pools  = std::max<uint32_t>(1u, graph_max_ctx_ / gd.indexer_kpool);
                    QsaTopkParamsHost tkp {
                        qsa_pool_off, M, rp.start_pos, gd.indexer_n_head, gd.indexer_head_size,
                        gd.indexer_kpool, n_top_pool, max_pools,
                        1.0f / std::sqrt(static_cast<float>(gd.indexer_head_size))
                    };
                    [enc setComputePipelineState:pso_qsa_topk_];
                    [enc setBuffer:graph_scratch_ offset:L.qsa_q         atIndex:0];
                    [enc setBuffer:qsa_buf        offset:0               atIndex:1];
                    [enc setBuffer:graph_scratch_ offset:L.qsa_scores    atIndex:2];
                    [enc setBuffer:graph_scratch_ offset:L.qsa_sel_pools atIndex:3];
                    [enc setBuffer:graph_scratch_ offset:L.qsa_sel_cnt   atIndex:4];
                    [enc setBytes:&tkp length:sizeof(tkp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barrier();

                    GqaQsaParamsHost gqp {
                        kl_off, vl_off, M, rp.start_pos, nh, nkv, hd, kv_mode,
                        gd.indexer_kpool, n_top_pool, attn_scale
                    };
                    [enc setComputePipelineState:gqa_qsa_pso];
                    [enc setBuffer:graph_scratch_ offset:q_dst_off       atIndex:0];
                    [enc setBuffer:kv_buf         offset:0               atIndex:1];
                    [enc setBuffer:graph_scratch_ offset:L.qsa_sel_pools atIndex:2];
                    [enc setBuffer:graph_scratch_ offset:L.qsa_sel_cnt   atIndex:3];
                    [enc setBuffer:graph_scratch_ offset:attn_out_off    atIndex:4];
                    [enc setBytes:&gqp length:sizeof(gqp) atIndex:5];
                    [enc setThreadgroupMemoryLength:(8u * hd * sizeof(float)) atIndex:0];
                    [enc dispatchThreadgroups:MTLSizeMake(nh, M, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else if (is_2zone && gqa_2zone_pso != nil) {
                    Gqa2ZoneParamsHost g2p {
                        kl_off, vl_off, hot_k_loff, hot_v_loff, pin_k_loff, pin_v_loff, pin_map_off, quest_loff,
                        M, rp.start_pos, nh, nkv, hd,
                        rp.kv_cache->hot_window_tokens(), rp.kv_cache->hot_ring_capacity(),
                        rp.kv_cache->hot_valid_floor(), rp.kv_cache->hot_max_written_end(),
                        (quest_buf != nil) ? rp.kv_cache->quest_far_page_budget() : 0u,
                        attn_scale, 0u
                    };
                    [enc setComputePipelineState:gqa_2zone_pso];
                    [enc setBuffer:graph_scratch_ offset:q_dst_off                 atIndex:0];
                    [enc setBuffer:kv_buf         offset:0                         atIndex:1];
                    [enc setBuffer:hot_buf        offset:0                         atIndex:2];
                    [enc setBuffer:(quest_buf ? quest_buf : hot_buf) offset:0      atIndex:3];
                    [enc setBuffer:graph_scratch_ offset:attn_out_off              atIndex:4];
                    [enc setBytes:&g2p length:sizeof(g2p) atIndex:5];
                    [enc setThreadgroupMemoryLength:(8u * hd * sizeof(float)) atIndex:0];
                    [enc dispatchThreadgroups:MTLSizeMake(nh, M, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    const uint32_t kv_mode_packed = kv_mode | (swa_window << 8);
                    GqaParamsHost gqp { kl_off, vl_off, M, rp.start_pos, nh, nkv, hd, kv_mode_packed, attn_scale };
                    if (M >= 16u && gqa_flash_pso != nil) {
                        [enc setComputePipelineState:gqa_flash_pso];
                        [enc setBuffer:graph_scratch_ offset:q_dst_off    atIndex:0];
                        [enc setBuffer:kv_buf         offset:0            atIndex:1];
                        [enc setBuffer:graph_scratch_ offset:attn_out_off atIndex:2];
                        [enc setBytes:&gqp length:sizeof(gqp) atIndex:3];
                        [enc setThreadgroupMemoryLength:(16u * hd * sizeof(float)) atIndex:0];
                        [enc dispatchThreadgroups:MTLSizeMake(nh, (M + 15u) / 16u, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else {
                        [enc setComputePipelineState:gqa_pso];
                        [enc setBuffer:graph_scratch_ offset:q_dst_off    atIndex:0];
                        [enc setBuffer:kv_buf         offset:0            atIndex:1];
                        [enc setBuffer:graph_scratch_ offset:attn_out_off atIndex:2];
                        [enc setBytes:&gqp length:sizeof(gqp) atIndex:3];
                        [enc setThreadgroupMemoryLength:(8u * hd * sizeof(float)) atIndex:0];
                        [enc dispatchThreadgroups:MTLSizeMake(nh, M, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                }
                barrier();
            };

            const uint32_t conv_ch = gd.hybrid_lfm2
                ? h : (2u * gd.ssm_n_k_heads * gd.ssm_head_k_dim + gd.ssm_n_v_heads * gd.ssm_head_v_dim);
            const uint32_t value_dim = gd.ssm_n_v_heads * gd.ssm_head_v_dim;
            const size_t rec_stride = rp.kv_cache->recurrent_layer_stride();
            const size_t rec_conv_elems = rp.kv_cache->recurrent_conv_elems();

            auto enc_deltanet_layer = [&](const LlmLayerGraphDesc& lw, size_t att_in, const GraphTensorRef& att_rms,
                                          size_t out_dst, uint32_t out_mode, bool use_sigmoid_gate) {
                const bool merged_qkvz = (lw.ssm_qkv_gate.data != nullptr);
                const bool merged_ba   = (lw.ssm_beta_alpha.data != nullptr);
                if (merged_qkvz) {
                    enc_linear(lw.ssm_qkv_gate, att_in, L.big, M, conv_ch + value_dim, h, 0u, 1.0f, {}, att_rms);
                } else {
                    enc_linear(lw.ssm_qkv, att_in, L.big,  M, conv_ch,   h, 0u, 1.0f, {}, att_rms);
                    enc_linear(lw.ssm_z,   att_in, L.mid1, M, value_dim, h, 0u, 1.0f, {}, att_rms);
                }
                if (merged_ba) {
                    enc_linear(lw.ssm_beta_alpha, att_in, L.beta, M, 2u * gd.ssm_n_v_heads, h, 0u, 1.0f, {}, att_rms);
                } else {
                    enc_linear(lw.ssm_beta,  att_in, L.beta,  M, gd.ssm_n_v_heads, h, 0u, 1.0f, {}, att_rms);
                    enc_linear(lw.ssm_alpha, att_in, L.alpha, M, gd.ssm_n_v_heads, h, 0u, 1.0f, {}, att_rms);
                }
                barrier();

                const uint64_t cs_off = uint64_t(lw.slot) * rec_stride;
                const uint64_t s_off  = cs_off + rec_conv_elems;
                const uint32_t save_s0 = (rec_snap_buf != nil) ? 1u : 0u;
                Q35ConvL2ParamsHost cl2 {
                    woff(lw.ssm_conv1d), cs_off, M, conv_ch, gd.ssm_conv_kernel,
                    gd.ssm_n_k_heads, gd.ssm_n_v_heads, gd.ssm_head_k_dim, gd.ssm_head_v_dim,
                    merged_qkvz ? (conv_ch + value_dim) : conv_ch, save_s0, gd.rms_eps
                };
                [enc setComputePipelineState:pso_q35_convl2_];
                [enc setBuffer:graph_scratch_ offset:L.big      atIndex:0];
                [enc setBuffer:graph_wbuf_    offset:0          atIndex:1];
                [enc setBuffer:rec_buf        offset:0          atIndex:2];
                [enc setBuffer:graph_scratch_ offset:L.conv_out atIndex:3];
                [enc setBytes:&cl2 length:sizeof(cl2) atIndex:4];
                [enc setBuffer:(rec_snap_buf ? rec_snap_buf : rec_buf) offset:0 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(2u * gd.ssm_n_k_heads + gd.ssm_n_v_heads, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                barrier_rec();

                Q35DeltaFusedParamsHost dp {
                    s_off, woff(lw.ssm_dt_bias), woff(lw.ssm_a), woff(lw.ssm_norm),
                    M, conv_ch, gd.ssm_n_k_heads, gd.ssm_n_v_heads, gd.ssm_head_k_dim, gd.ssm_head_v_dim,
                    merged_ba ? (2u * gd.ssm_n_v_heads) : gd.ssm_n_v_heads,
                    merged_ba ? gd.ssm_n_v_heads : 0u, save_s0,
                    1.0f / std::sqrt(static_cast<float>(gd.ssm_head_v_dim)), gd.rms_eps
                };
                [enc setComputePipelineState:pso_q35_dmulti_];
                [enc setBuffer:graph_scratch_ offset:L.conv_out                    atIndex:0];
                [enc setBuffer:graph_scratch_ offset:(merged_ba ? L.beta : L.alpha) atIndex:1];
                [enc setBuffer:graph_scratch_ offset:L.beta                        atIndex:2];
                [enc setBuffer:graph_wbuf_    offset:0                             atIndex:3];
                [enc setBuffer:rec_buf        offset:0                             atIndex:4];
                [enc setBuffer:graph_scratch_ offset:L.mid2                        atIndex:5];
                [enc setBytes:&dp length:sizeof(dp) atIndex:6];
                [enc setBuffer:(rec_snap_buf ? rec_snap_buf : rec_buf) offset:0    atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(gd.ssm_n_v_heads * gd.ssm_head_v_dim, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                barrier_rec();

                Q35GatedNormParamsHost gnp {
                    woff(lw.ssm_norm), M, gd.ssm_n_v_heads, gd.ssm_head_v_dim,
                    merged_qkvz ? (conv_ch + value_dim) : value_dim,
                    merged_qkvz ? conv_ch : 0u,
                    use_sigmoid_gate ? 1u : 0u, gd.rms_eps
                };
                [enc setComputePipelineState:pso_q35_gnorm_];
                [enc setBuffer:graph_scratch_ offset:L.mid2                        atIndex:0];
                [enc setBuffer:graph_scratch_ offset:(merged_qkvz ? L.big : L.mid1) atIndex:1];
                [enc setBuffer:graph_wbuf_    offset:0                             atIndex:2];
                [enc setBytes:&gnp length:sizeof(gnp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(M * gd.ssm_n_v_heads, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                barrier();

                enc_linear(lw.ssm_out, L.mid2, out_dst, M, h, value_dim, out_mode, 1.0f);
                barrier();
            };

            if (gd.is_qwen4) {
                HcInitParamsHost hip { M, hc, h };
                [enc setComputePipelineState:pso_hc_init_];
                [enc setBuffer:graph_scratch_ offset:L.x      atIndex:0];
                [enc setBuffer:graph_scratch_ offset:L.res_hc atIndex:1];
                [enc setBytes:&hip length:sizeof(hip) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((M * hc_dim + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();

                for (uint32_t l = 0; l < gd.n_layers; ++l) {
                    const auto& lw = graph_layers_[l];

                    // Optional PLE Engram residual injection at layer 1
                    if (gd.has_ple && l == gd.ple_layer && rp.ple_emb && ple_buf != nil) {
                        enc_linear(lw.ple_key,   L.ple_emb, L.big, M, hc_dim, gd.ple_dim, 0u, 1.0f);
                        enc_linear(lw.ple_value, L.ple_emb, L.x,   M, h,      gd.ple_dim, 0u, 1.0f);
                        enc_hc_norm(L.res_hc, lw.ple_norm_query, L.hc_gate, M);
                        barrier();
                        enc_hc_norm(L.big, lw.ple_norm_key, L.hc_xn, M);
                        barrier();
                        PleGateParamsHost pgp { M, hc, h, 1.0f / std::sqrt(static_cast<float>(h)) };
                        [enc setComputePipelineState:pso_ple_gate_];
                        [enc setBuffer:graph_scratch_ offset:L.hc_xn   atIndex:0];
                        [enc setBuffer:graph_scratch_ offset:L.hc_gate atIndex:1];
                        [enc setBuffer:graph_scratch_ offset:L.x       atIndex:2];
                        [enc setBuffer:graph_scratch_ offset:L.big     atIndex:3];
                        [enc setBytes:&pgp length:sizeof(pgp) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(hc, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        barrier();
                        enc_hc_norm(L.big, lw.ple_norm_conv, L.hc_xn, M);
                        barrier();
                        const uint32_t hist = (gd.ple_conv_kernel - 1u) * gd.ple_ngram_size;
                        PleConvParamsHost pcp {
                            woff(lw.ple_conv1d), M, hc_dim, gd.ple_conv_kernel, gd.ple_ngram_size, hist,
                            (lw.ple_conv1d.type == TensorType::F16) ? 1u : 0u,
                            (ple_snap_buf != nil) ? 1u : 0u
                        };
                        [enc setComputePipelineState:pso_ple_conv_];
                        [enc setBuffer:graph_scratch_ offset:L.hc_xn  atIndex:0];
                        [enc setBuffer:graph_scratch_ offset:L.big    atIndex:1];
                        [enc setBuffer:graph_wbuf_    offset:0        atIndex:2];
                        [enc setBuffer:ple_buf        offset:0        atIndex:3];
                        [enc setBuffer:graph_scratch_ offset:L.res_hc atIndex:4];
                        [enc setBytes:&pcp length:sizeof(pcp) atIndex:5];
                        [enc setBuffer:(ple_snap_buf ? ple_snap_buf : ple_buf) offset:0 atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake((hc_dim + 127u) / 128u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        barrier_ple();
                    }

                    // Pre-attention HC mixer -> L.x [M, h] + inject
                    const bool att_inj_raw = enc_hc_mix(L.res_hc, M, lw.hc_attn_norm, lw.hc_attn_down, lw.hc_attn_up,
                                                        lw.hc_attn_inject, lw.hc_attn_down_inject, L.x, L.hc_inj);

                    if (lw.is_recurrent) {
                        enc_deltanet_layer(lw, L.x, GraphTensorRef{}, L.xn, 0u, /*use_sigmoid_gate=*/true);
                    } else {
                        const bool is_lkv_c = (gd.has_lastkv && lw.lkv_consumer_slot >= 0);
                        const bool has_qsa = (!is_lkv_c && qsa_buf != nil && lw.index_k_proj.data && lw.index_q_proj.data &&
                                              gd.indexer_kpool > 1u && lw.slot < rp.kv_cache->qsa_num_layers());
                        const uint32_t n_top_pool = (gd.indexer_kpool > 0) ? std::max<uint32_t>(1u, gd.indexer_top_k / gd.indexer_kpool) : 0u;
                        const bool need_qsa_sparse = has_qsa && ((rp.start_pos + M) / gd.indexer_kpool > n_top_pool);
                        const bool need_lkv_dqsa = (is_lkv_c && M == 1u && qsa_buf != nil &&
                                                    lw.index_q_proj.data && lw.index_q_norm.data &&
                                                    gd.indexer_kpool > 1u && rp.kv_cache->qsa_num_layers() > 0u &&
                                                    (rp.start_pos / gd.indexer_kpool) > n_top_pool);
                        enc_linear(lw.wq, L.x, L.big,  M, 2u * q_dim, h, 0u, 1.0f);
                        enc_linear(lw.wk, L.x, L.kbuf, M, kv_dim,     h, 0u, 1.0f);
                        enc_linear(lw.wv, L.x, L.vbuf, M, kv_dim,     h, 0u, 1.0f);
                        if (has_qsa) {
                            enc_linear(lw.index_k_proj, L.x, L.qsa_kraw, M, gd.indexer_head_size, h, 0u, 1.0f);
                            if (need_qsa_sparse) {
                                enc_linear(lw.index_q_proj, L.x, L.qsa_q, M, gd.indexer_n_head * gd.indexer_head_size, h, 0u, 1.0f);
                            }
                        } else if (need_lkv_dqsa) {
                            enc_linear(lw.index_q_proj, L.x, L.qsa_q, 1u, gd.indexer_n_head * gd.indexer_head_size, h, 0u, 1.0f);
                        }
                        barrier();
                        enc_qk_rope_kv_and_gqa(lw.slot, L.big, L.mid2, L.kbuf, L.vbuf, L.mid1,
                                               lw.q_norm, lw.k_norm, /*q_interleaved_gate=*/true,
                                               has_qsa ? &lw : nullptr, need_qsa_sparse, 0.0f,
                                               is_lkv_c ? &lw : nullptr, need_lkv_dqsa);
                        MulSigGateParamsHost msg { M, nh, hd };
                        [enc setComputePipelineState:pso_mul_sig_ig_];
                        [enc setBuffer:graph_scratch_ offset:L.mid1 atIndex:0];
                        [enc setBuffer:graph_scratch_ offset:L.big  atIndex:1];
                        [enc setBytes:&msg length:sizeof(msg) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake((hd + 31u) / 32u, nh, M)
                            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        barrier();
                        enc_linear(lw.wo, L.mid1, L.xn, M, h, q_dim, 0u, 1.0f);
                        barrier();
                    }
                    enc_hc_combine(L.xn, M, att_inj_raw);

                    // Pre-FFN HC mixer -> L.x [M, h] + inject
                    const bool ffn_inj_raw = enc_hc_mix(L.res_hc, M, lw.hc_ffn_norm, lw.hc_ffn_down, lw.hc_ffn_up,
                                                        lw.hc_ffn_inject, lw.hc_ffn_down_inject, L.x, L.hc_inj);
                    if (gd.is_moe && lw.ffn_gate_inp.data) {
                        enc_moe_ffn(lw, L.x, L.xn, /*add_residual=*/false, 1.0f);
                    } else {
                        enc_linear(lw.w_gate, L.x, L.gate, M, ffn, h, 0u, 1.0f);
                        enc_linear(lw.w_up,   L.x, L.up,   M, ffn, h, 0u, 1.0f);
                        barrier();
                        uint32_t n_el = M * ffn;
                        [enc setComputePipelineState:pso_swiglu_];
                        [enc setBuffer:graph_scratch_ offset:L.gate atIndex:0];
                        [enc setBuffer:graph_scratch_ offset:L.up   atIndex:1];
                        [enc setBuffer:graph_scratch_ offset:L.act  atIndex:2];
                        [enc setBytes:&n_el length:sizeof(n_el) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((n_el + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        barrier();
                        enc_linear(lw.w_down, L.act, L.xn, M, h, ffn, 0u, 1.0f);
                        barrier();
                    }
                    enc_hc_combine(L.xn, M, ffn_inj_raw);
                }
            } else if (gd.is_gemma4) {
                if (has_g4_ple) {
                    const uint32_t ple_d = gd.gemma4_ple_dim;
                    const uint32_t ple_all = gd.n_layers * ple_d;
                    enc_linear(gd.gemma4_ple_model_proj, L.x, L.g4_ple_proj, M, ple_all, h, 0u, 1.0f);
                    barrier();
                    G4PleCombineParamsHost pcp {
                        woff(gd.gemma4_ple_proj_norm), M, gd.n_layers, ple_d,
                        gd.rms_eps * float(h),
                        std::sqrt(float(ple_d)) * 0.7071067811865475244f,
                        0.7071067811865475244f
                    };
                    [enc setComputePipelineState:pso_g4_ple_combine_];
                    [enc setBuffer:graph_scratch_ offset:L.g4_ple_in   atIndex:0];
                    [enc setBuffer:graph_scratch_ offset:L.g4_ple_proj atIndex:1];
                    [enc setBuffer:graph_wbuf_    offset:0             atIndex:2];
                    [enc setBytes:&pcp length:sizeof(pcp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(gd.n_layers, M, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    barrier();
                }
                for (uint32_t l = 0; l < gd.n_layers; ++l) {
                    const auto& lw = graph_layers_[l];
                    const uint32_t l_hd     = lw.head_dim ? lw.head_dim : hd;
                    const uint32_t l_q_dim  = nh * l_hd;
                    const uint32_t l_kv_dim = nkv * l_hd;
                    const uint32_t l_ffn    = lw.ffn_dim ? lw.ffn_dim : ffn;
                    const uint32_t l_rdims  = lw.rope_dims ? lw.rope_dims : (gd.rope_dims ? gd.rope_dims : l_hd);
                    const bool share_kv     = (lw.kv_source_slot >= 0);
                    const uint32_t kv_slot  = share_kv ? uint32_t(lw.kv_source_slot) : l;
                    const float l_theta     = (lw.rope_theta > 0.0f) ? lw.rope_theta : gd.rope_theta;
                    const size_t att_in     = fuse_rms_decode ? L.x : L.xn;
                    const GraphTensorRef att_rms = fuse_rms_decode ? lw.attn_norm : GraphTensorRef{};
                    if (!fuse_rms_decode) {
                        enc_rmsnorm(L.x, lw.attn_norm, L.xn, M, h);
                        barrier();
                    }
                    enc_linear(lw.wq, att_in, L.big, M, l_q_dim, h, 0u, 1.0f, {}, att_rms);
                    if (!share_kv) {
                        enc_linear(lw.wk, att_in, L.kbuf, M, l_kv_dim, h, 0u, 1.0f, {}, att_rms);
                        enc_linear(lw.wv, att_in, L.vbuf, M, l_kv_dim, h, 0u, 1.0f, {}, att_rms);
                    }
                    barrier();

                    const bool use_rf = (l_hd == hd && gd.gemma4_rope_freqs.data != nullptr);
                    uint32_t flg = 1u | 4096u;
                    if (lw.q_norm.data) flg |= 4u;
                    if (!share_kv && lw.k_norm.data) flg |= 8u;
                    if (kv_mode == 1u) flg |= 16u;
                    else if (kv_mode == 2u) flg |= 64u;
                    else if (kv_mode == 3u) flg |= 128u;
                    if (use_rf) flg |= 1024u;
                    if (share_kv) flg |= 2048u;

                    const uint64_t kl_off = uint64_t(kv_slot) * kv_layer_stride;
                    const uint64_t vl_off = kv_half_bytes + uint64_t(kv_slot) * kv_v_layer_stride;
                    G4QkParamsHost qkp {
                        woff(lw.q_norm), woff(lw.k_norm), woff(gd.gemma4_rope_freqs),
                        kl_off, vl_off, M, rp.start_pos, nh, nkv, l_hd, hd, l_rdims, l_hd >> 1, flg, l_theta, gd.rms_eps
                    };
                    [enc setComputePipelineState:pso_g4_qk_512_];
                    [enc setBuffer:graph_scratch_ offset:L.big  atIndex:0];
                    [enc setBuffer:graph_scratch_ offset:L.big  atIndex:1];
                    [enc setBuffer:graph_scratch_ offset:L.kbuf atIndex:2];
                    [enc setBuffer:graph_scratch_ offset:L.vbuf atIndex:3];
                    [enc setBuffer:graph_wbuf_    offset:0      atIndex:4];
                    [enc setBuffer:kv_buf         offset:0      atIndex:5];
                    [enc setBytes:&qkp length:sizeof(qkp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(share_kv ? nh : (nh + 2u * nkv), M, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    barrier_kv();

                    const uint32_t out_hd_g4 = (kv_mode == 2u || kv_mode == 3u) ? hd : l_hd;
                    G4GqaParamsHost gqp {
                        kl_off, vl_off, M, rp.start_pos, nh, nkv, l_hd, hd,
                        kv_mode | (lw.sliding_window << 8), attn_scale
                    };
                    [enc setComputePipelineState:pso_g4_gqa_512_];
                    [enc setBuffer:graph_scratch_ offset:L.big  atIndex:0];
                    [enc setBuffer:kv_buf         offset:0      atIndex:1];
                    [enc setBuffer:graph_scratch_ offset:L.mid1 atIndex:2];
                    [enc setBytes:&gqp length:sizeof(gqp) atIndex:3];
                    [enc setThreadgroupMemoryLength:(8u * out_hd_g4 * sizeof(float)) atIndex:0];
                    [enc dispatchThreadgroups:MTLSizeMake(nh, M, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barrier();

                    if (lw.post_attn_norm.data) {
                        enc_linear(lw.wo, L.mid1, L.xn, M, h, l_q_dim, 0u, 1.0f);
                        barrier();
                        enc_rmsnorm(L.xn, lw.post_attn_norm, L.x, M, h, 1u, gd.scale_depth_factor);
                        barrier();
                    } else {
                        enc_linear(lw.wo, L.mid1, L.x, M, h, l_q_dim, 1u, gd.scale_depth_factor);
                        barrier();
                    }
                    enc_ffn(lw, lw.ffn_norm, gd.scale_depth_factor, l_ffn);

                    if (has_g4_ple && lw.ple_inp_gate.data && lw.ple_proj.data && lw.ple_post_norm.data) {
                        const uint32_t ple_d = gd.gemma4_ple_dim;
                        enc_linear(lw.ple_inp_gate, L.x, L.g4_ple_g, M, ple_d, h, 0u, 1.0f);
                        barrier();
                        G4PleGateParamsHost pgp { M, gd.n_layers, l, ple_d };
                        [enc setComputePipelineState:pso_g4_ple_gate_];
                        [enc setBuffer:graph_scratch_ offset:L.g4_ple_g  atIndex:0];
                        [enc setBuffer:graph_scratch_ offset:L.g4_ple_in atIndex:1];
                        [enc setBytes:&pgp length:sizeof(pgp) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake((M * ple_d + 255u) / 256u, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        barrier();
                        enc_linear(lw.ple_proj, L.g4_ple_g, L.xn, M, h, ple_d, 0u, 1.0f);
                        barrier();
                        enc_rmsnorm(L.xn, lw.ple_post_norm, L.x, M, h, 1u, 1.0f);
                        barrier();
                    }
                    if (lw.layer_output_scale.data) {
                        const uint32_t n_el = M * h;
                        G4ScaleParamsHost sp { woff(lw.layer_output_scale), n_el };
                        [enc setComputePipelineState:pso_g4_scale_];
                        [enc setBuffer:graph_scratch_ offset:L.x atIndex:0];
                        [enc setBuffer:graph_wbuf_    offset:0   atIndex:1];
                        [enc setBytes:&sp length:sizeof(sp) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake((n_el + 255u) / 256u, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        barrier();
                    }
                }
            } else for (uint32_t l = 0; l < gd.n_layers; ++l) {
                const auto& lw = graph_layers_[l];
                const size_t att_in = fuse_rms_decode ? L.x : L.xn;
                const GraphTensorRef att_rms = fuse_rms_decode ? lw.attn_norm : GraphTensorRef{};
                if (!fuse_rms_decode) {
                    enc_rmsnorm(L.x, lw.attn_norm, L.xn, M, h);
                    barrier();
                }

                if (gd.hybrid_qwen35) {
                    if (lw.is_recurrent) {
                        enc_deltanet_layer(lw, att_in, att_rms, L.x, 1u, /*use_sigmoid_gate=*/false);
                    } else {
                        enc_linear(lw.wq, att_in, L.big,  M, 2u * q_dim, h, 0u, 1.0f, {}, att_rms);
                        enc_linear(lw.wk, att_in, L.kbuf, M, kv_dim,     h, 0u, 1.0f, {}, att_rms);
                        enc_linear(lw.wv, att_in, L.vbuf, M, kv_dim,     h, 0u, 1.0f, {}, att_rms);
                        barrier();

                        enc_qk_rope_kv_and_gqa(lw.slot, L.big, L.mid2, L.kbuf, L.vbuf, L.mid1,
                                               lw.q_norm, lw.k_norm, /*q_interleaved_gate=*/true,
                                               nullptr, false, 0.0f,
                                               (gd.has_lastkv && lw.lkv_consumer_slot >= 0) ? &lw : nullptr);

                        MulSigGateParamsHost msg { M, nh, hd };
                        [enc setComputePipelineState:pso_mul_sig_ig_];
                        [enc setBuffer:graph_scratch_ offset:L.mid1 atIndex:0];
                        [enc setBuffer:graph_scratch_ offset:L.big  atIndex:1];
                        [enc setBytes:&msg length:sizeof(msg) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake((hd + 31u) / 32u, nh, M)
                            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        barrier();

                        enc_linear(lw.wo, L.mid1, L.x, M, h, q_dim, 1u, 1.0f);
                        barrier();
                    }
                    if (gd.is_moe && lw.ffn_gate_inp.data) {
                        enc_rmsnorm(L.x, lw.post_attn_norm, L.xn, M, h);
                        barrier();
                        enc_moe_ffn(lw, L.xn, L.x, /*add_residual=*/true, 1.0f);
                    } else {
                        enc_ffn(lw, lw.post_attn_norm, 1.0f);
                    }
                } else if (gd.hybrid_lfm2) {
                    if (lw.is_recurrent) {
                        enc_linear(lw.sc_in_proj, att_in, L.big, M, 3u * h, h, 0u, 1.0f, {}, att_rms);
                        barrier();
                        const uint64_t cs_off = uint64_t(lw.slot) * rec_stride;
                        const uint64_t snap_l_off = uint64_t(lw.slot) * rec_conv_elems;
                        Lfm2ConvParamsHost lp {
                            woff(lw.sc_conv), cs_off, M, h, gd.ssm_conv_kernel,
                            (rp.out_rec_step_snapshots != nullptr) ? 1u : 0u,
                            snap_l_off, rp.kv_cache->recurrent_floats()
                        };
                        [enc setComputePipelineState:pso_lfm2_conv_];
                        [enc setBuffer:graph_scratch_ offset:L.big      atIndex:0];
                        [enc setBuffer:graph_wbuf_    offset:0          atIndex:1];
                        [enc setBuffer:rec_buf        offset:0          atIndex:2];
                        [enc setBuffer:graph_scratch_ offset:L.mid1     atIndex:3];
                        [enc setBuffer:graph_scratch_ offset:L.rec_snap atIndex:4];
                        [enc setBytes:&lp length:sizeof(lp) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake((h + 127u) / 128u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        barrier_rec();

                        enc_linear(lw.sc_out_proj, L.mid1, L.x, M, h, h, 1u, 1.0f);
                        barrier();
                    } else {
                        enc_linear(lw.wq, att_in, L.big,  M, q_dim,  h, 0u, 1.0f, {}, att_rms);
                        enc_linear(lw.wk, att_in, L.kbuf, M, kv_dim, h, 0u, 1.0f, {}, att_rms);
                        enc_linear(lw.wv, att_in, L.vbuf, M, kv_dim, h, 0u, 1.0f, {}, att_rms);
                        barrier();
                        enc_qk_rope_kv_and_gqa(lw.slot, L.big, L.big, L.kbuf, L.vbuf, L.mid1,
                                               lw.q_norm, lw.k_norm, false, nullptr, false, 0.0f,
                                               (gd.has_lastkv && lw.lkv_consumer_slot >= 0) ? &lw : nullptr);
                        enc_linear(lw.wo, L.mid1, L.x, M, h, q_dim, 1u, 1.0f);
                        barrier();
                    }
                    enc_ffn(lw, lw.ffn_norm, 1.0f);
                } else {
                    enc_linear(lw.wq, att_in, L.big,  M, q_dim,  h, lw.bq.data ? 2u : 0u, 1.0f, lw.bq, att_rms);
                    enc_linear(lw.wk, att_in, L.kbuf, M, kv_dim, h, lw.bk.data ? 2u : 0u, 1.0f, lw.bk, att_rms);
                    enc_linear(lw.wv, att_in, L.vbuf, M, kv_dim, h, lw.bv.data ? 2u : 0u, 1.0f, lw.bv, att_rms);
                    barrier();

                    enc_qk_rope_kv_and_gqa(lw.slot, L.big, L.big, L.kbuf, L.vbuf, L.mid1,
                                           lw.q_norm, lw.k_norm, false, nullptr, false, lw.rope_theta,
                                           (gd.has_lastkv && lw.lkv_consumer_slot >= 0) ? &lw : nullptr,
                                           false, lw.sliding_window);

                    if (lw.post_attn_norm.data) {
                        enc_linear(lw.wo, L.mid1, L.xn, M, h, q_dim, 0u, 1.0f);
                        barrier();
                        enc_rmsnorm(L.xn, lw.post_attn_norm, L.x, M, h, 1u, gd.scale_depth_factor);
                        barrier();
                    } else {
                        enc_linear(lw.wo, L.mid1, L.x, M, h, q_dim, 1u, gd.scale_depth_factor);
                        barrier();
                    }
                    enc_ffn(lw, lw.ffn_norm, gd.scale_depth_factor);

                    if (has_ds && l < rp.deepstack_n_layers) {
                        DeepStackParamsHost dsp { rp.deepstack_offset, rp.deepstack_count, rp.deepstack_n_layers, l, h };
                        [enc setComputePipelineState:pso_ds_add_];
                        [enc setBuffer:graph_scratch_ offset:L.x      atIndex:0];
                        [enc setBuffer:graph_scratch_ offset:L.ds_buf atIndex:1];
                        [enc setBytes:&dsp length:sizeof(dsp) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake((h + 63u) / 64u, rp.deepstack_count, 1)
                            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        barrier();
                    }
                }
            }

            // Output Norm / Qwen4 HC Head Mixer + LM Head
            if (need_logits) {
                if (gd.is_qwen4) {
                    if (rp.out_argmax_all_m && do_gpu_argmax && M > 1u && M <= 4u) {
                        enc_hc_mix(L.res_hc, M, gd.hc_head_norm, gd.hc_head_down, gd.hc_head_up, {}, {}, L.x, 0);
                        const uint32_t lm_tgs = std::clamp<uint32_t>((gd.vocab_size + 7u) / 8u, 1u, 2048u);
                        LmArgmaxParamsHost lap { woff(gd.output_weight), 0ULL, gd.vocab_size, h, lm_tgs * 8u, M, gd.logit_scale };
                        [enc setComputePipelineState:pso_lm_argmax_m_[0][out_slot]];
                        [enc setBuffer:graph_wbuf_    offset:0         atIndex:0];
                        [enc setBuffer:graph_scratch_ offset:L.x       atIndex:1];
                        [enc setBuffer:graph_scratch_ offset:L.am_part atIndex:2];
                        [enc setBytes:&lap length:sizeof(lap) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(lm_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        barrier();
                        [enc setComputePipelineState:pso_argmax_s2_];
                        [enc setBuffer:graph_scratch_ offset:L.am_part atIndex:0];
                        [enc setBuffer:graph_scratch_ offset:L.am_out  atIndex:1];
                        [enc setBytes:&lm_tgs length:sizeof(lm_tgs) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(1, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else if (rp.compute_all_logits && M > 1u) {
                        enc_hc_mix(L.res_hc, M, gd.hc_head_norm, gd.hc_head_down, gd.hc_head_up, {}, {}, L.x, 0);
                        enc_linear(gd.output_weight, L.x, L.logits, M, gd.vocab_size, h, 0u, gd.logit_scale);
                    } else {
                        const size_t last_hc_off = L.res_hc + size_t(M - 1u) * hc_dim * sizeof(float);
                        enc_hc_mix(last_hc_off, 1u, gd.hc_head_norm, gd.hc_head_down, gd.hc_head_up, {}, {}, L.xn, 0);
                        if (do_gpu_argmax) {
                            const uint32_t lm_tgs = std::clamp<uint32_t>((gd.vocab_size + 15u) / 16u, 1u, 2048u);
                            LmArgmaxParamsHost lap { woff(gd.output_weight), 0ULL, gd.vocab_size, h, lm_tgs * 16u, 1u, gd.logit_scale };
                            [enc setComputePipelineState:pso_lm_argmax_[0][out_slot]];
                            [enc setBuffer:graph_wbuf_    offset:0         atIndex:0];
                            [enc setBuffer:graph_scratch_ offset:L.xn      atIndex:1];
                            [enc setBuffer:graph_scratch_ offset:L.am_part atIndex:2];
                            [enc setBytes:&lap length:sizeof(lap) atIndex:3];
                            [enc dispatchThreadgroups:MTLSizeMake(lm_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            barrier();
                            [enc setComputePipelineState:pso_argmax_s2_];
                            [enc setBuffer:graph_scratch_ offset:L.am_part atIndex:0];
                            [enc setBuffer:graph_scratch_ offset:L.am_out  atIndex:1];
                            [enc setBytes:&lm_tgs length:sizeof(lm_tgs) atIndex:2];
                            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        } else if (use_sparse) {
                            SparseMvParamsHost sp { woff(gd.output_weight), rp.num_active_logit_rows, h, gd.logit_scale };
                            [enc setComputePipelineState:pso_sparse_spec_[out_slot]];
                            [enc setBuffer:graph_wbuf_    offset:0         atIndex:0];
                            [enc setBuffer:graph_scratch_ offset:L.xn      atIndex:1];
                            [enc setBuffer:graph_scratch_ offset:L.row_ids atIndex:2];
                            [enc setBuffer:graph_scratch_ offset:L.logits  atIndex:3];
                            [enc setBytes:&sp length:sizeof(sp) atIndex:4];
                            [enc dispatchThreadgroups:MTLSizeMake(rp.num_active_logit_rows, 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        } else {
                            enc_linear(gd.output_weight, L.xn, L.logits, 1u, gd.vocab_size, h, 0u, gd.logit_scale);
                        }
                    }
                } else if (rp.out_argmax_all_m && do_gpu_argmax && M > 1u && M <= 4u) {
                    enc_rmsnorm(L.x, gd.output_norm, L.xn, M, h);
                    barrier();
                    const uint32_t lm_tgs = std::clamp<uint32_t>((gd.vocab_size + 7u) / 8u, 1u, 2048u);
                    LmArgmaxParamsHost lap { woff(gd.output_weight), 0ULL, gd.vocab_size, h, lm_tgs * 8u, M, gd.logit_scale };
                    [enc setComputePipelineState:pso_lm_argmax_m_[0][out_slot]];
                    [enc setBuffer:graph_wbuf_    offset:0         atIndex:0];
                    [enc setBuffer:graph_scratch_ offset:L.xn      atIndex:1];
                    [enc setBuffer:graph_scratch_ offset:L.am_part atIndex:2];
                    [enc setBytes:&lap length:sizeof(lap) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(lm_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barrier();
                    [enc setComputePipelineState:pso_argmax_s2_];
                    [enc setBuffer:graph_scratch_ offset:L.am_part atIndex:0];
                    [enc setBuffer:graph_scratch_ offset:L.am_out  atIndex:1];
                    [enc setBytes:&lm_tgs length:sizeof(lm_tgs) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(1, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else if (rp.compute_all_logits && M > 1u) {
                    enc_rmsnorm(L.x, gd.output_norm, L.xn, M, h);
                    barrier();
                    enc_linear(gd.output_weight, L.xn, L.logits, M, gd.vocab_size, h, 0u, gd.logit_scale);
                } else {
                    const size_t last_x_off = L.x + size_t(M - 1u) * h * sizeof(float);
                    if (do_gpu_argmax) {
                        const uint32_t lm_tgs = std::clamp<uint32_t>((gd.vocab_size + 15u) / 16u, 1u, 2048u);
                        LmArgmaxParamsHost lap { woff(gd.output_weight), woff(gd.output_norm), gd.vocab_size, h, lm_tgs * 16u, 1u, gd.logit_scale };
                        [enc setComputePipelineState:pso_lm_argmax_[1][out_slot]];
                        [enc setBuffer:graph_wbuf_    offset:0          atIndex:0];
                        [enc setBuffer:graph_scratch_ offset:last_x_off atIndex:1];
                        [enc setBuffer:graph_scratch_ offset:L.am_part  atIndex:2];
                        [enc setBytes:&lap length:sizeof(lap) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(lm_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        barrier();
                        [enc setComputePipelineState:pso_argmax_s2_];
                        [enc setBuffer:graph_scratch_ offset:L.am_part atIndex:0];
                        [enc setBuffer:graph_scratch_ offset:L.am_out  atIndex:1];
                        [enc setBytes:&lm_tgs length:sizeof(lm_tgs) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else if (use_sparse) {
                        enc_rmsnorm(last_x_off, gd.output_norm, L.xn, 1u, h);
                        barrier();
                        SparseMvParamsHost sp { woff(gd.output_weight), rp.num_active_logit_rows, h, gd.logit_scale };
                        [enc setComputePipelineState:pso_sparse_spec_[out_slot]];
                        [enc setBuffer:graph_wbuf_    offset:0         atIndex:0];
                        [enc setBuffer:graph_scratch_ offset:L.xn      atIndex:1];
                        [enc setBuffer:graph_scratch_ offset:L.row_ids atIndex:2];
                        [enc setBuffer:graph_scratch_ offset:L.logits  atIndex:3];
                        [enc setBytes:&sp length:sizeof(sp) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(rp.num_active_logit_rows, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    } else {
                        enc_linear(gd.output_weight, last_x_off, L.logits, 1u, gd.vocab_size, h, 0u, gd.logit_scale, {}, gd.output_norm);
                    }
                }
            }

            if (rp.out_normed_hidden) {
                if (need_logits) barrier();
                if (gd.is_qwen4) {
                    enc_hc_mix(L.res_hc, M, gd.hc_head_norm, gd.hc_head_down, gd.hc_head_up, {}, {}, L.xn, 0);
                } else {
                    enc_rmsnorm(L.x, gd.output_norm, L.xn, M, h);
                }
            }

            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted) return false;

            if (rp.out_normed_hidden) {
                std::memcpy(rp.out_normed_hidden, sb_bytes + L.xn, size_t(M) * h * sizeof(float));
            }

            if (rp.out_h_nextn && gd.is_qwen4) {
                std::memcpy(rp.out_h_nextn, sb_bytes + L.res_hc, size_t(M) * hc_dim * sizeof(float));
            }
            if (rp.out_rec_step_snapshots && gd.hybrid_lfm2 && rp.kv_cache->recurrent_floats() > 0) {
                std::memcpy(rp.out_rec_step_snapshots, sb_bytes + L.rec_snap,
                            size_t(M) * rp.kv_cache->recurrent_floats() * sizeof(float));
            }
            if (do_gpu_argmax) {
                const uint32_t n_am = (rp.out_argmax_all_m && M > 1u) ? M : 1u;
                std::memcpy(rp.out_argmax_token, sb_bytes + L.am_out, size_t(n_am) * sizeof(uint32_t));
                *rp.out_argmax_computed = true;
            } else if (rp.out_logits) {
                const auto* gpu_logits = reinterpret_cast<const float*>(sb_bytes + L.logits);
                const float softcap = gd.final_logit_softcap;
                const float inv_sc  = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
                if (rp.compute_all_logits && M > 1u) {
                    const size_t tot = size_t(M) * gd.vocab_size;
                    std::memcpy(rp.out_logits, gpu_logits, tot * sizeof(float));
                    if (softcap > 0.0f) {
                        for (size_t i = 0; i < tot; ++i) rp.out_logits[i] = softcap * std::tanh(rp.out_logits[i] * inv_sc);
                    }
                } else if (use_sparse) {
                    for (uint32_t k = 0; k < rp.num_active_logit_rows; ++k) {
                        const uint32_t rid = rp.active_logit_rows[k];
                        if (rid < gd.vocab_size) {
                            float lv = gpu_logits[rid];
                            if (softcap > 0.0f) lv = softcap * std::tanh(lv * inv_sc);
                            rp.out_logits[rid] = lv;
                        }
                    }
                } else {
                    std::memcpy(rp.out_logits, gpu_logits, size_t(gd.vocab_size) * sizeof(float));
                    if (softcap > 0.0f) {
                        for (uint32_t i = 0; i < gd.vocab_size; ++i) {
                            rp.out_logits[i] = softcap * std::tanh(rp.out_logits[i] * inv_sc);
                        }
                    }
                }
            }
            return true;
        }
    }

    // Qwen4 Native blk.40 MTP (Multi-Token Prediction) Single-Command-Buffer GPU Pass
    bool forward_qwen4_mtp_graph(const Qwen4MtpRunParams& mp) override {
        if (!graph_ready_ || !graph_desc_.is_qwen4 || !graph_desc_.has_mtp || !is_foreground_.load(std::memory_order_relaxed)) {
            return false;
        }
        if (!mp.kv_cache || !mp.tok_embeds || !mp.h_in || mp.batch_m == 0 || mp.batch_m > graph_max_m_) {
            return false;
        }
        if (mp.kv_cache->is_turbo3_2zone_kv() || mp.kv_cache->has_hot_ring() || mp.kv_cache->is_lastkv_mode()) return false;
        std::lock_guard<std::mutex> lk(gpu_mu_);
        id<MTLBuffer> kv_buf = bind_nocopy_cached(mp.kv_cache->raw_kv_mmap_base(), mp.kv_cache->raw_kv_total_bytes());
        if (!kv_buf) return false;
        id<MTLBuffer> qsa_buf = nil;
        if (graph_desc_.indexer_kpool > 1u && mp.kv_cache->raw_qsa_mmap_base()) {
            qsa_buf = bind_nocopy_cached(mp.kv_cache->raw_qsa_mmap_base(), mp.kv_cache->raw_qsa_total_bytes());
            if (!qsa_buf) return false;
        }

        const auto& gd = graph_desc_;
        const auto& L  = graph_layout_;
        const auto& ml = gd.mtp_layer;
        const uint32_t M      = mp.batch_m;
        const uint32_t h      = gd.hidden_dim;
        const uint32_t hc     = gd.hc_mult;
        const uint32_t hc_dim = hc * h;
        const uint32_t hc_lr  = gd.hc_low_rank;
        const uint32_t nh     = gd.n_heads;
        const uint32_t nkv    = gd.n_kv_heads;
        const uint32_t hd     = gd.head_dim;
        const uint32_t q_dim  = nh * hd;
        const uint32_t kv_dim = nkv * hd;
        const uint32_t ffn    = gd.ffn_dim;
        const uint32_t kv_mode = mp.kv_cache->is_k8v3_kv() ? 3u
                               : (mp.kv_cache->is_turbo3_kv() ? 2u : (mp.kv_cache->is_q4_kv() ? 1u : 0u));
        const uint64_t kv_layer_stride   = mp.kv_cache->raw_kv_layer_stride_bytes();
        const uint64_t kv_v_layer_stride = mp.kv_cache->raw_v_layer_stride_bytes();
        const uint64_t kv_half_bytes     = mp.kv_cache->raw_kv_half_bytes();
        const float base_attn_scale = (gd.attn_scale_override > 0.0f)
            ? gd.attn_scale_override
            : (1.0f / std::sqrt(static_cast<float>(hd)));
        const float attn_scale = (gd.rope_yarn_attn_factor * gd.rope_yarn_attn_factor) * base_attn_scale;
        const int out_slot = tensor_type_to_slot(gd.output_weight.type);

        id<MTLComputePipelineState> gqa_pso       = get_gqa_pso(hd);
        id<MTLComputePipelineState> gqa_flash_pso = (hd == 64u || hd == 128u || hd == 256u) ? get_gqa_flash_pso(hd) : nil;
        id<MTLComputePipelineState> gqa_qsa_pso   = (qsa_buf != nil) ? get_gqa_qsa_pso(hd) : nil;
        if (!gqa_pso || !pso_mtp_eh_concat_) return false;

        auto* sb_bytes = static_cast<uint8_t*>([graph_scratch_ contents]);
        std::memcpy(sb_bytes + L.x,        mp.tok_embeds, size_t(M) * h * sizeof(float));
        std::memcpy(sb_bytes + L.mtp_h_in, mp.h_in,       size_t(M) * hc_dim * sizeof(float));

        auto woff = [&](const GraphTensorRef& ref) -> uint64_t {
            return ref.data ? static_cast<uint64_t>(static_cast<const uint8_t*>(ref.data) - graph_wbase_) : 0ULL;
        };

        @autoreleasepool {
            id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

            id<MTLResource> res_s = graph_scratch_;
            id<MTLResource> res_kv[2]  = { graph_scratch_, kv_buf };
            id<MTLResource> res_qsa[2] = { graph_scratch_, qsa_buf };
            auto barrier     = [&]() { [enc memoryBarrierWithResources:&res_s  count:1]; };
            auto barrier_kv  = [&]() { [enc memoryBarrierWithResources:res_kv  count:2]; };
            auto barrier_qsa = [&]() { [enc memoryBarrierWithResources:res_qsa count:2]; };

            auto enc_linear = [&](const GraphTensorRef& w, size_t x_off, size_t y_off,
                                  uint32_t m_cnt, uint32_t out_d, uint32_t in_d,
                                  uint32_t mode, float scale) {
                MvParamsHost mp_h { woff(w), 0ULL, 0ULL, m_cnt, out_d, in_d, mode, scale, gd.rms_eps };
                const bool is_float_t = (w.type == TensorType::F16 || w.type == TensorType::BF16 || w.type == TensorType::F32);
                const int slot = tensor_type_to_slot(w.type);
                if (m_cnt >= 8u && slot >= 0 && (is_float_t || (in_d % 32u == 0))) {
                    id<MTLComputePipelineState> gp = (m_cnt <= 10u) ? pso_gemm8x32_[slot] : pso_gemm32x32_[slot];
                    [enc setComputePipelineState:gp];
                    [enc setBuffer:graph_wbuf_    offset:0     atIndex:0];
                    [enc setBuffer:graph_scratch_ offset:x_off atIndex:1];
                    [enc setBuffer:graph_scratch_ offset:y_off atIndex:2];
                    [enc setBytes:&mp_h length:sizeof(mp_h) atIndex:3];
                    if (m_cnt <= 10u) {
                        [enc dispatchThreadgroups:MTLSizeMake((out_d + 31u) / 32u, (m_cnt + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    } else {
                        [enc dispatchThreadgroups:MTLSizeMake((out_d + 31u) / 32u, (m_cnt + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                } else {
                    id<MTLComputePipelineState> pso = nil;
                    if      (w.type == TensorType::Q4_0) pso = pso_q4_0_mv_[0];
                    else if (w.type == TensorType::Q4_1) pso = pso_q4_1_mv_[0];
                    else if (w.type == TensorType::Q5_0) pso = pso_q5_0_mv_[0];
                    else if (w.type == TensorType::Q5_1) pso = pso_q5_1_mv_[0];
                    else if (w.type == TensorType::Q8_0) pso = pso_q8_0_mv_[0];
                    else if (w.type == TensorType::Q2_K) pso = pso_q2_k_mv_[0];
                    else if (w.type == TensorType::Q3_K) pso = pso_q3_k_mv_[0];
                    else if (w.type == TensorType::Q4_K)   pso = pso_q4_k_mv_[0];
                    else if (w.type == TensorType::Q5_K)   pso = pso_q5_k_mv_[0];
                    else if (w.type == TensorType::Q6_K)   pso = pso_q6_k_mv_[0];
                    else if (w.type == TensorType::IQ4_NL) pso = pso_iq4_nl_mv_[0];
                    else if (w.type == TensorType::IQ4_XS) pso = pso_iq4_xs_mv_[0];
                    else                                   pso = pso_float_mv_[0][slot];
                    [enc setComputePipelineState:pso];
                    [enc setBuffer:graph_wbuf_    offset:0     atIndex:0];
                    [enc setBuffer:graph_scratch_ offset:x_off atIndex:1];
                    [enc setBuffer:graph_scratch_ offset:y_off atIndex:2];
                    [enc setBytes:&mp_h length:sizeof(mp_h) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((out_d + 1u) / 2u, m_cnt, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
            };

            auto enc_hc_mix = [&](size_t in_hc_off, uint32_t m_cnt,
                                  const GraphTensorRef& w_norm, const GraphTensorRef& w_down,
                                  const GraphTensorRef& w_up, const GraphTensorRef& w_inj,
                                  const GraphTensorRef& w_down_inj, size_t out_mixed_off, size_t out_inj_off) -> bool {
                const float inv_hc = 1.0f / static_cast<float>(hc);
                HcNormParamsHost np { woff(w_norm), m_cnt, hc, h, gd.rms_eps };
                [enc setComputePipelineState:pso_hc_norm_];
                [enc setBuffer:graph_scratch_ offset:in_hc_off atIndex:0];
                [enc setBuffer:graph_wbuf_    offset:0         atIndex:1];
                [enc setBuffer:graph_scratch_ offset:L.hc_xn   atIndex:2];
                [enc setBytes:&np length:sizeof(np) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(hc, m_cnt, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier();
                const bool merged_di = (w_down_inj.data != nullptr);
                if (merged_di) {
                    enc_linear(w_down_inj, L.hc_xn, L.hc_lo_raw, m_cnt, hc_lr + hc, hc_dim, 0u, inv_hc);
                    barrier();
                    if (m_cnt < 8u && w_up.type == TensorType::Q4_0 && (hc_lr % 32u) == 0 && pso_hc_up_collapse_q4_ != nil) {
                        HcUpCollapseParamsHost ucp { woff(w_up), m_cnt, hc, h, hc_lr, hc_lr + hc, inv_hc };
                        [enc setComputePipelineState:pso_hc_up_collapse_q4_];
                        [enc setBuffer:graph_wbuf_    offset:0             atIndex:0];
                        [enc setBuffer:graph_scratch_ offset:L.hc_lo_raw   atIndex:1];
                        [enc setBuffer:graph_scratch_ offset:L.hc_xn       atIndex:2];
                        [enc setBuffer:graph_scratch_ offset:out_mixed_off atIndex:3];
                        [enc setBytes:&ucp length:sizeof(ucp) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(h, m_cnt, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        barrier();
                        return true;
                    }
                    HcSplitSiluParamsHost sp { m_cnt, hc_lr, hc, out_inj_off ? 1u : 0u };
                    const uint32_t tot = m_cnt * (hc_lr + (out_inj_off ? hc : 0u));
                    [enc setComputePipelineState:pso_hc_split_silu_];
                    [enc setBuffer:graph_scratch_ offset:L.hc_lo_raw atIndex:0];
                    [enc setBuffer:graph_scratch_ offset:L.hc_lo     atIndex:1];
                    [enc setBuffer:graph_scratch_ offset:out_inj_off atIndex:2];
                    [enc setBytes:&sp length:sizeof(sp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((tot + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barrier();
                } else {
                    enc_linear(w_down, L.hc_xn, L.hc_lo_raw, m_cnt, hc_lr, hc_dim, 0u, inv_hc);
                    if (out_inj_off && w_inj.data) enc_linear(w_inj, L.hc_xn, out_inj_off, m_cnt, hc, hc_dim, 0u, inv_hc);
                    barrier();
                    if (m_cnt < 8u && w_up.type == TensorType::Q4_0 && (hc_lr % 32u) == 0 && pso_hc_up_collapse_q4_ != nil) {
                        HcUpCollapseParamsHost ucp { woff(w_up), m_cnt, hc, h, hc_lr, hc_lr, inv_hc };
                        [enc setComputePipelineState:pso_hc_up_collapse_q4_];
                        [enc setBuffer:graph_wbuf_    offset:0             atIndex:0];
                        [enc setBuffer:graph_scratch_ offset:L.hc_lo_raw   atIndex:1];
                        [enc setBuffer:graph_scratch_ offset:L.hc_xn       atIndex:2];
                        [enc setBuffer:graph_scratch_ offset:out_mixed_off atIndex:3];
                        [enc setBytes:&ucp length:sizeof(ucp) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(h, m_cnt, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        barrier();
                        return false;
                    }
                    HcSplitSiluParamsHost sp { m_cnt, hc_lr, hc, 0u };
                    const uint32_t tot = m_cnt * hc_lr;
                    [enc setComputePipelineState:pso_hc_split_silu_];
                    [enc setBuffer:graph_scratch_ offset:L.hc_lo_raw atIndex:0];
                    [enc setBuffer:graph_scratch_ offset:L.hc_lo     atIndex:1];
                    [enc setBuffer:graph_scratch_ offset:L.hc_inj    atIndex:2];
                    [enc setBytes:&sp length:sizeof(sp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((tot + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barrier();
                }
                enc_linear(w_up, L.hc_lo, L.hc_gate, m_cnt, hc_dim, hc_lr, 0u, 1.0f);
                barrier();
                HcGateCollapseParamsHost gcp { m_cnt, hc, h, inv_hc };
                [enc setComputePipelineState:pso_hc_gate_collapse_];
                [enc setBuffer:graph_scratch_ offset:L.hc_xn       atIndex:0];
                [enc setBuffer:graph_scratch_ offset:L.hc_gate     atIndex:1];
                [enc setBuffer:graph_scratch_ offset:out_mixed_off atIndex:2];
                [enc setBytes:&gcp length:sizeof(gcp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((m_cnt * h + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();
                return false;
            };

            auto enc_hc_combine = [&](size_t blk_out_off, uint32_t m_cnt, bool inj_inline) {
                HcCombineParamsHost cp { m_cnt, hc, h, inj_inline ? (hc_lr + hc) : hc, inj_inline ? hc_lr : 0u };
                [enc setComputePipelineState:pso_hc_combine_];
                [enc setBuffer:graph_scratch_ offset:L.res_hc                             atIndex:0];
                [enc setBuffer:graph_scratch_ offset:blk_out_off                        atIndex:1];
                [enc setBuffer:graph_scratch_ offset:(inj_inline ? L.hc_lo_raw : L.hc_inj) atIndex:2];
                [enc setBytes:&cp length:sizeof(cp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((m_cnt * hc_dim + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();
            };

            // 1. RMSNorm(tok_embeds) + RMSNorm(h_in) -> concat [e_norm ; h_norm] -> eh_proj -> res_hc [M, hc, h]
            MtpEhParamsHost ehp { woff(gd.mtp_enorm), woff(gd.mtp_hnorm), M, hc, h, gd.rms_eps };
            [enc setComputePipelineState:pso_mtp_eh_concat_];
            [enc setBuffer:graph_scratch_ offset:L.x         atIndex:0];
            [enc setBuffer:graph_scratch_ offset:L.mtp_h_in  atIndex:1];
            [enc setBuffer:graph_wbuf_    offset:0           atIndex:2];
            [enc setBuffer:graph_scratch_ offset:L.mtp_eh_in atIndex:3];
            [enc setBytes:&ehp length:sizeof(ehp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
            enc_linear(gd.mtp_eh_proj, L.mtp_eh_in, L.res_hc, M * hc, h, 2u * h, 0u, 1.0f);
            barrier();

            // 2. Full Attention (KV slot gd.mtp_kv_slot + optional QSA sparse indexer)
            const bool att_inj_raw = enc_hc_mix(L.res_hc, M, ml.hc_attn_norm, ml.hc_attn_down, ml.hc_attn_up,
                                                ml.hc_attn_inject, ml.hc_attn_down_inject, L.x, L.hc_inj);
            const uint32_t kv_slot = gd.mtp_kv_slot;
            const bool has_qsa = (qsa_buf != nil && ml.index_k_proj.data && ml.index_q_proj.data &&
                                  gd.indexer_kpool > 1u && kv_slot < mp.kv_cache->qsa_num_layers());
            const uint32_t n_top_pool = (gd.indexer_kpool > 0) ? std::max<uint32_t>(1u, gd.indexer_top_k / gd.indexer_kpool) : 0u;
            const bool need_qsa_sparse = has_qsa && ((mp.start_pos + M) / gd.indexer_kpool > n_top_pool);

            enc_linear(ml.wq, L.x, L.big,  M, 2u * q_dim, h, 0u, 1.0f);
            enc_linear(ml.wk, L.x, L.kbuf, M, kv_dim,     h, 0u, 1.0f);
            enc_linear(ml.wv, L.x, L.vbuf, M, kv_dim,     h, 0u, 1.0f);
            if (has_qsa) {
                enc_linear(ml.index_k_proj, L.x, L.qsa_kraw, M, gd.indexer_head_size, h, 0u, 1.0f);
                if (need_qsa_sparse) {
                    enc_linear(ml.index_q_proj, L.x, L.qsa_q, M, gd.indexer_n_head * gd.indexer_head_size, h, 0u, 1.0f);
                }
            }
            barrier();

            const uint64_t kl_off = uint64_t(kv_slot) * kv_layer_stride;
            const uint64_t vl_off = kv_half_bytes + uint64_t(kv_slot) * kv_v_layer_stride;
            const uint32_t rdims  = gd.rope_dims ? gd.rope_dims : hd;
            const uint32_t flg    = (gd.rope_neox ? 1u : 0u) | 4u | 8u |
                                    (kv_mode == 1u ? 16u : (kv_mode == 2u ? 64u : (kv_mode == 3u ? 128u : 0u))) | 32u;
            QkRopeKvParamsHost qkp {
                woff(ml.q_norm), woff(ml.k_norm), kl_off, vl_off,
                M, mp.start_pos, nh, nkv, hd, rdims, mp.rope_base, flg,
                gd.mrope_sections[0], gd.mrope_sections[1], gd.mrope_sections[2], 32,
                gd.rope_theta, gd.rms_eps,
                gd.rope_scaling_type, gd.rope_orig_ctx, gd.rope_scaling_factor, 0u
            };
            [enc setComputePipelineState:pso_qk_rope_kv_];
            [enc setBuffer:graph_scratch_ offset:L.big   atIndex:0];
            [enc setBuffer:graph_scratch_ offset:L.mid2  atIndex:1];
            [enc setBuffer:graph_scratch_ offset:L.kbuf  atIndex:2];
            [enc setBuffer:graph_scratch_ offset:L.vbuf  atIndex:3];
            [enc setBuffer:graph_wbuf_    offset:0       atIndex:4];
            [enc setBuffer:graph_scratch_ offset:L.pos4d atIndex:5];
            [enc setBuffer:kv_buf         offset:0       atIndex:6];
            [enc setBytes:&qkp length:sizeof(qkp) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(nh + 2u * nkv, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            const uint64_t qsa_raw_off  = has_qsa ? (uint64_t(kv_slot) * mp.kv_cache->raw_qsa_raw_layer_stride_bytes()) : 0ULL;
            const uint64_t qsa_pool_off = has_qsa ? (mp.kv_cache->raw_qsa_pool_base_offset_bytes() + uint64_t(kv_slot) * mp.kv_cache->raw_qsa_pool_layer_stride_bytes()) : 0ULL;
            if (has_qsa) {
                QsaKrawParamsHost krp { qsa_raw_off, M, mp.start_pos, gd.indexer_head_size };
                [enc setComputePipelineState:pso_qsa_kraw_];
                [enc setBuffer:graph_scratch_ offset:L.qsa_kraw atIndex:0];
                [enc setBuffer:qsa_buf        offset:0          atIndex:1];
                [enc setBytes:&krp length:sizeof(krp) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((M * gd.indexer_head_size + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                if (need_qsa_sparse) {
                    QsaQnormParamsHost qnp {
                        woff(ml.index_q_norm), M, gd.indexer_n_head, gd.indexer_head_size,
                        rdims, mp.rope_base, gd.rope_theta, gd.rms_eps,
                        gd.rope_scaling_type, gd.rope_orig_ctx, gd.rope_scaling_factor
                    };
                    [enc setComputePipelineState:pso_qsa_qnorm_];
                    [enc setBuffer:graph_scratch_ offset:L.qsa_q atIndex:0];
                    [enc setBuffer:graph_wbuf_    offset:0       atIndex:1];
                    [enc setBytes:&qnp length:sizeof(qnp) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(gd.indexer_n_head, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
                barrier_qsa();
                const uint32_t p_first = mp.start_pos / gd.indexer_kpool;
                const uint32_t p_end   = (mp.start_pos + M) / gd.indexer_kpool;
                if (p_end > p_first) {
                    QsaKpoolParamsHost kpp {
                        qsa_raw_off, qsa_pool_off, woff(ml.index_k_norm),
                        p_first, p_end - p_first, gd.indexer_kpool, gd.indexer_head_size,
                        rdims, static_cast<int32_t>(mp.rope_base) - static_cast<int32_t>(mp.start_pos),
                        gd.rope_theta, gd.rms_eps,
                        gd.rope_scaling_type, gd.rope_orig_ctx, gd.rope_scaling_factor, 0u
                    };
                    [enc setComputePipelineState:pso_qsa_kpool_];
                    [enc setBuffer:qsa_buf     offset:0 atIndex:0];
                    [enc setBuffer:graph_wbuf_ offset:0 atIndex:1];
                    [enc setBytes:&kpp length:sizeof(kpp) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(p_end - p_first, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    barrier_qsa();
                }
            }
            barrier_kv();

            if (need_qsa_sparse && gqa_qsa_pso != nil) {
                const uint32_t max_pools = std::max<uint32_t>(1u, graph_max_ctx_ / gd.indexer_kpool);
                QsaTopkParamsHost tkp {
                    qsa_pool_off, M, mp.start_pos, gd.indexer_n_head, gd.indexer_head_size,
                    gd.indexer_kpool, n_top_pool, max_pools, 1.0f / std::sqrt(static_cast<float>(gd.indexer_head_size))
                };
                [enc setComputePipelineState:pso_qsa_topk_];
                [enc setBuffer:graph_scratch_ offset:L.qsa_q         atIndex:0];
                [enc setBuffer:qsa_buf        offset:0               atIndex:1];
                [enc setBuffer:graph_scratch_ offset:L.qsa_scores    atIndex:2];
                [enc setBuffer:graph_scratch_ offset:L.qsa_sel_pools atIndex:3];
                [enc setBuffer:graph_scratch_ offset:L.qsa_sel_cnt   atIndex:4];
                [enc setBytes:&tkp length:sizeof(tkp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();
                GqaQsaParamsHost gqp { kl_off, vl_off, M, mp.start_pos, nh, nkv, hd, kv_mode, gd.indexer_kpool, n_top_pool, attn_scale };
                [enc setComputePipelineState:gqa_qsa_pso];
                [enc setBuffer:graph_scratch_ offset:L.mid2          atIndex:0];
                [enc setBuffer:kv_buf         offset:0               atIndex:1];
                [enc setBuffer:graph_scratch_ offset:L.qsa_sel_pools atIndex:2];
                [enc setBuffer:graph_scratch_ offset:L.qsa_sel_cnt   atIndex:3];
                [enc setBuffer:graph_scratch_ offset:L.mid1          atIndex:4];
                [enc setBytes:&gqp length:sizeof(gqp) atIndex:5];
                [enc setThreadgroupMemoryLength:(8u * hd * sizeof(float)) atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(nh, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                GqaParamsHost gqp { kl_off, vl_off, M, mp.start_pos, nh, nkv, hd, kv_mode, attn_scale };
                if (M >= 16u && gqa_flash_pso != nil) {
                    [enc setComputePipelineState:gqa_flash_pso];
                    [enc setBuffer:graph_scratch_ offset:L.mid2 atIndex:0];
                    [enc setBuffer:kv_buf         offset:0      atIndex:1];
                    [enc setBuffer:graph_scratch_ offset:L.mid1 atIndex:2];
                    [enc setBytes:&gqp length:sizeof(gqp) atIndex:3];
                    [enc setThreadgroupMemoryLength:(16u * hd * sizeof(float)) atIndex:0];
                    [enc dispatchThreadgroups:MTLSizeMake(nh, (M + 15u) / 16u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    [enc setComputePipelineState:gqa_pso];
                    [enc setBuffer:graph_scratch_ offset:L.mid2 atIndex:0];
                    [enc setBuffer:kv_buf         offset:0      atIndex:1];
                    [enc setBuffer:graph_scratch_ offset:L.mid1 atIndex:2];
                    [enc setBytes:&gqp length:sizeof(gqp) atIndex:3];
                    [enc setThreadgroupMemoryLength:(8u * hd * sizeof(float)) atIndex:0];
                    [enc dispatchThreadgroups:MTLSizeMake(nh, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }
            barrier();

            MulSigGateParamsHost msg { M, nh, hd };
            [enc setComputePipelineState:pso_mul_sig_ig_];
            [enc setBuffer:graph_scratch_ offset:L.mid1 atIndex:0];
            [enc setBuffer:graph_scratch_ offset:L.big  atIndex:1];
            [enc setBytes:&msg length:sizeof(msg) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((hd + 31u) / 32u, nh, M) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            barrier();
            enc_linear(ml.wo, L.mid1, L.xn, M, h, q_dim, 0u, 1.0f);
            barrier();
            enc_hc_combine(L.xn, M, att_inj_raw);

            // 3. FFN (Sparse MoE + Gated Shared Expert, or Dense SwiGLU)
            const bool ffn_inj_raw = enc_hc_mix(L.res_hc, M, ml.hc_ffn_norm, ml.hc_ffn_down, ml.hc_ffn_up,
                                                ml.hc_ffn_inject, ml.hc_ffn_down_inject, L.x, L.hc_inj);
            if (gd.is_moe && ml.ffn_gate_inp.data) {
                const uint32_t n_exp = gd.n_experts, top_k = gd.n_experts_used;
                const uint32_t e_ffn = gd.expert_ffn_dim, s_ffn = gd.shared_ffn_dim;
                const bool has_sh = (ml.ffn_gate_shexp.data && ml.ffn_up_shexp.data && ml.ffn_down_shexp.data);
                const bool has_sh_gate = has_sh && (ml.ffn_gate_inp_shexp.data != nullptr);
                const bool fused_sh_gu = (has_sh && M < 8u && ml.ffn_gate_shexp.type == ml.ffn_up_shexp.type &&
                    (ml.ffn_gate_shexp.type == TensorType::Q4_0 || ml.ffn_gate_shexp.type == TensorType::Q8_0 || ml.ffn_gate_shexp.type == TensorType::Q4_K));
                enc_linear(ml.ffn_gate_inp, L.x, L.moe_logits, M, n_exp, h, 0u, 1.0f);
                if (has_sh) {
                    if (has_sh_gate) enc_linear(ml.ffn_gate_inp_shexp, L.x, L.moe_sh_gate, M, 1u, h, 0u, 1.0f);
                    if (fused_sh_gu) {
                        GateUpParamsHost gp { woff(ml.ffn_gate_shexp), woff(ml.ffn_up_shexp), 0ULL, M, s_ffn, h, gd.rms_eps };
                        id<MTLComputePipelineState> pso = (ml.ffn_gate_shexp.type == TensorType::Q4_0) ? pso_q4_0_gu_[0]
                            : ((ml.ffn_gate_shexp.type == TensorType::Q8_0) ? pso_q8_0_gu_[0] : pso_q4_k_gu_[0]);
                        [enc setComputePipelineState:pso];
                        [enc setBuffer:graph_wbuf_    offset:0     atIndex:0];
                        [enc setBuffer:graph_scratch_ offset:L.x   atIndex:1];
                        [enc setBuffer:graph_scratch_ offset:L.act atIndex:2];
                        [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(s_ffn, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    } else {
                        enc_linear(ml.ffn_gate_shexp, L.x, L.gate, M, s_ffn, h, 0u, 1.0f);
                        enc_linear(ml.ffn_up_shexp,   L.x, L.up,   M, s_ffn, h, 0u, 1.0f);
                    }
                }
                barrier();
                MoeTopkParamsHost tp { M, n_exp, top_k, gd.expert_weights_scale };
                [enc setComputePipelineState:pso_moe_topk_];
                [enc setBuffer:graph_scratch_ offset:L.moe_logits atIndex:0];
                [enc setBuffer:graph_scratch_ offset:L.moe_ids    atIndex:1];
                [enc setBuffer:graph_scratch_ offset:L.moe_w      atIndex:2];
                [enc setBytes:&tp length:sizeof(tp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                if (has_sh) {
                    if (fused_sh_gu) {
                        enc_linear(ml.ffn_down_shexp, L.act, L.moe_sh_out, M, h, s_ffn, 0u, 1.0f);
                    } else {
                        uint32_t n_el = M * s_ffn;
                        [enc setComputePipelineState:pso_swiglu_];
                        [enc setBuffer:graph_scratch_ offset:L.gate atIndex:0];
                        [enc setBuffer:graph_scratch_ offset:L.up   atIndex:1];
                        [enc setBuffer:graph_scratch_ offset:L.act  atIndex:2];
                        [enc setBytes:&n_el length:sizeof(n_el) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((n_el + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                }
                barrier();
                const bool merged_gu = (ml.ffn_gate_up_exps.data != nullptr);
                const TensorType tg = merged_gu ? ml.ffn_gate_up_exps.type : ml.ffn_gate_exps.type;
                const TensorType tu = merged_gu ? ml.ffn_gate_up_exps.type : ml.ffn_up_exps.type;
                const uint64_t rsg = tensor_row_bytes(tg, h), rsu = tensor_row_bytes(tu, h);
                const uint64_t wg_off = merged_gu ? woff(ml.ffn_gate_up_exps) : woff(ml.ffn_gate_exps);
                const uint64_t wu_off = merged_gu ? (woff(ml.ffn_gate_up_exps) + uint64_t(e_ffn) * rsg) : woff(ml.ffn_up_exps);
                const uint64_t eg_str = ml.moe_expert_stride
                    ? static_cast<uint64_t>(ml.moe_expert_stride)
                    : (uint64_t(merged_gu ? (2u * e_ffn) : e_ffn) * rsg);
                const uint64_t eu_str = ml.moe_expert_stride
                    ? static_cast<uint64_t>(ml.moe_expert_stride)
                    : (uint64_t(merged_gu ? (2u * e_ffn) : e_ffn) * rsu);
                MoeGateUpParamsHost gup { wg_off, wu_off, eg_str, eu_str, rsg, rsu, M, top_k, e_ffn, h };
                [enc setComputePipelineState:pso_moe_gu_[tensor_type_to_slot(tg)][tensor_type_to_slot(tu)]];
                [enc setBuffer:graph_wbuf_    offset:0         atIndex:0];
                [enc setBuffer:graph_scratch_ offset:L.x       atIndex:1];
                [enc setBuffer:graph_scratch_ offset:L.moe_ids atIndex:2];
                [enc setBuffer:graph_scratch_ offset:L.moe_act atIndex:3];
                [enc setBytes:&gup length:sizeof(gup) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((e_ffn + 1u) / 2u, top_k, M) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                if (has_sh && !fused_sh_gu) enc_linear(ml.ffn_down_shexp, L.act, L.moe_sh_out, M, h, s_ffn, 0u, 1.0f);
                barrier();
                const uint64_t rsd = tensor_row_bytes(ml.ffn_down_exps.type, e_ffn);
                const uint64_t ed_str = ml.moe_expert_stride
                    ? static_cast<uint64_t>(ml.moe_expert_stride)
                    : (uint64_t(h) * rsd);
                MoeDownParamsHost mdp { woff(ml.ffn_down_exps), ed_str, rsd, M, top_k, e_ffn, h, has_sh ? 1u : 0u, has_sh_gate ? 1u : 0u, 0u, 1.0f };
                [enc setComputePipelineState:pso_moe_down_[tensor_type_to_slot(ml.ffn_down_exps.type)]];
                [enc setBuffer:graph_wbuf_    offset:0             atIndex:0];
                [enc setBuffer:graph_scratch_ offset:L.moe_act     atIndex:1];
                [enc setBuffer:graph_scratch_ offset:L.moe_ids     atIndex:2];
                [enc setBuffer:graph_scratch_ offset:L.moe_w       atIndex:3];
                [enc setBuffer:graph_scratch_ offset:L.moe_sh_out  atIndex:4];
                [enc setBuffer:graph_scratch_ offset:L.moe_sh_gate atIndex:5];
                [enc setBuffer:graph_scratch_ offset:L.xn          atIndex:6];
                [enc setBytes:&mdp length:sizeof(mdp) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake((h + 1u) / 2u, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                barrier();
            } else {
                enc_linear(ml.w_gate, L.x, L.gate, M, ffn, h, 0u, 1.0f);
                enc_linear(ml.w_up,   L.x, L.up,   M, ffn, h, 0u, 1.0f);
                barrier();
                uint32_t n_el = M * ffn;
                [enc setComputePipelineState:pso_swiglu_];
                [enc setBuffer:graph_scratch_ offset:L.gate atIndex:0];
                [enc setBuffer:graph_scratch_ offset:L.up   atIndex:1];
                [enc setBuffer:graph_scratch_ offset:L.act  atIndex:2];
                [enc setBytes:&n_el length:sizeof(n_el) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((n_el + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();
                enc_linear(ml.w_down, L.act, L.xn, M, h, ffn, 0u, 1.0f);
                barrier();
            }
            enc_hc_combine(L.xn, M, ffn_inj_raw);

            // 4. Optional MTP Head Mixer -> Shared output.weight -> Draft Argmax / Logits
            const bool do_am = (mp.compute_last_argmax && mp.out_argmax_token && out_slot >= 0 && pso_lm_argmax_[0][out_slot] != nil);
            if (do_am || mp.out_last_logits) {
                const size_t last_hc_off = L.res_hc + size_t(M - 1u) * hc_dim * sizeof(float);
                enc_hc_mix(last_hc_off, 1u, gd.mtp_hc_head_norm, gd.mtp_hc_head_down, gd.mtp_hc_head_up, {}, {}, L.xn, 0);
                if (do_am) {
                    const uint32_t lm_tgs = std::clamp<uint32_t>((gd.vocab_size + 15u) / 16u, 1u, 2048u);
                    LmArgmaxParamsHost lap { woff(gd.output_weight), 0ULL, gd.vocab_size, h, lm_tgs * 16u, 1u, gd.logit_scale };
                    [enc setComputePipelineState:pso_lm_argmax_[0][out_slot]];
                    [enc setBuffer:graph_wbuf_    offset:0         atIndex:0];
                    [enc setBuffer:graph_scratch_ offset:L.xn      atIndex:1];
                    [enc setBuffer:graph_scratch_ offset:L.am_part atIndex:2];
                    [enc setBytes:&lap length:sizeof(lap) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(lm_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barrier();
                    [enc setComputePipelineState:pso_argmax_s2_];
                    [enc setBuffer:graph_scratch_ offset:L.am_part atIndex:0];
                    [enc setBuffer:graph_scratch_ offset:L.am_out  atIndex:1];
                    [enc setBytes:&lm_tgs length:sizeof(lm_tgs) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    enc_linear(gd.output_weight, L.xn, L.logits, 1u, gd.vocab_size, h, 0u, gd.logit_scale);
                }
            }

            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted) return false;

            if (mp.out_h_nextn) {
                std::memcpy(mp.out_h_nextn, sb_bytes + L.res_hc, size_t(M) * hc_dim * sizeof(float));
            }
            if (do_am) {
                *mp.out_argmax_token = *reinterpret_cast<const uint32_t*>(sb_bytes + L.am_out);
            } else if (mp.out_last_logits) {
                std::memcpy(mp.out_last_logits, sb_bytes + L.logits, size_t(gd.vocab_size) * sizeof(float));
                if (mp.compute_last_argmax && mp.out_argmax_token) {
                    *mp.out_argmax_token = static_cast<uint32_t>(
                        std::max_element(mp.out_last_logits, mp.out_last_logits + gd.vocab_size) - mp.out_last_logits
                    );
                }
            }
            return true;
        }
    }

    bool forward_vit_block_graph(const VitBlockGraphParams& vp) override {
        if (!is_foreground_.load(std::memory_order_relaxed) || !device_ || !queue_ || !library_) {
            return false;
        }
        const bool has_patch = (vp.patch_cols != nullptr && vp.patch_w.data != nullptr && vp.patch_in_dim > 0u);
        const bool has_proj  = (vp.proj_merge > 0u && vp.out_projected != nullptr && vp.llm_hidden_dim > 0u);
        if (!vp.layers || vp.n_layers == 0 || vp.n_tok == 0 || vp.hidden_dim == 0 ||
            vp.ffn_dim == 0 || vp.n_heads == 0 || (!has_patch && !vp.x_inout) || (!has_proj && !vp.x_inout)) {
            return false;
        }
        const uint32_t N   = vp.n_tok;
        const uint32_t vh  = vp.hidden_dim;
        const uint32_t vff = vp.ffn_dim;
        const uint32_t nh  = vp.n_heads;
        const uint32_t hd  = vh / nh;
        if (nh * hd != vh || hd == 0 || hd > 128u) return false;
        if (vp.use_rope_2d && (hd % 4u != 0 || vp.spatial_merge == 0 || vp.pos_w == 0 ||
                               (vp.pos_w % vp.spatial_merge) != 0)) {
            return false;
        }
        if (has_patch && vp.patch_reorder_merge > 1u &&
            (vp.pos_w == 0u || vp.pos_h == 0u || vp.pos_w * vp.pos_h != N ||
             (vp.pos_w % vp.patch_reorder_merge) != 0u || (vp.pos_h % vp.patch_reorder_merge) != 0u)) {
            return false;
        }
        if (vp.has_win_merger) {
            if (vp.win_merger_after_layer >= vp.n_layers || vp.pos_w < 2u || vp.pos_h < 2u ||
                (vp.pos_w & 1u) != 0u || (vp.pos_h & 1u) != 0u || vp.pos_w * vp.pos_h != N ||
                vp.win_merger.ds_ffn_dim == 0u) {
                return false;
            }
        }
        const uint32_t end_N = vp.has_win_merger ? (N / 4u) : N;
        const uint32_t end_w = vp.has_win_merger ? (vp.pos_w / 2u) : vp.pos_w;
        const uint32_t end_h = vp.has_win_merger ? (vp.pos_h / 2u) : vp.pos_h;
        const uint32_t m2_p  = has_proj ? (vp.proj_merge * vp.proj_merge) : 1u;
        const uint32_t n_proj_out = (has_proj && (end_N % m2_p) == 0u) ? (end_N / m2_p) : 0u;
        const uint32_t proj_cat_dim = vh * m2_p;
        if (has_proj) {
            if (n_proj_out == 0u) return false;
            if (!vp.proj_pre_merged && vp.proj_merge > 1u &&
                (end_w == 0u || end_h == 0u || end_w * end_h != end_N ||
                 (end_w % vp.proj_merge) != 0u || (end_h % vp.proj_merge) != 0u)) {
                return false;
            }
        }

        std::lock_guard<std::mutex> lk(gpu_mu_);
        id<MTLBuffer> wbuf = nil;
        uint64_t dummy_off = 0;
        if (!vp.layers[0].ln1_w.data || !resolve_weight_ptr(vp.layers[0].ln1_w.data, 4, wbuf, dummy_off) || !wbuf) {
            return false;
        }
        const uint8_t* wbase = find_region_base(wbuf);
        if (!wbase) return false;

        auto chk_buf = [&](const GraphTensorRef& r, size_t bytes) -> bool {
            if (!r.data) return true;
            id<MTLBuffer> b = nil;
            uint64_t off = 0;
            return resolve_weight_ptr(r.data, std::max<size_t>(4, bytes), b, off) && b == wbuf;
        };
        auto get_mv_pso_for = [&](TensorType t) -> id<MTLComputePipelineState> {
            switch (t) {
                case TensorType::Q4_0: return pso_q4_0_mv_[0];
                case TensorType::Q4_1: return get_q4_1_mv_pso(false);
                case TensorType::Q5_0: return get_q5_0_mv_pso(false);
                case TensorType::Q5_1: return get_q5_1_mv_pso(false);
                case TensorType::Q8_0: return pso_q8_0_mv_[0];
                case TensorType::Q2_K: return get_q2_k_mv_pso(false);
                case TensorType::Q3_K: return get_q3_k_mv_pso(false);
                case TensorType::Q4_K:   return pso_q4_k_mv_[0];
                case TensorType::Q5_K:   return get_q5_k_mv_pso(false);
                case TensorType::Q6_K:   return pso_q6_k_mv_[0];
                case TensorType::IQ4_NL: return get_iq4_nl_mv_pso(false);
                case TensorType::IQ4_XS: return get_iq4_xs_mv_pso(false);
                case TensorType::F16:
                case TensorType::BF16:
                case TensorType::F32:  return get_float_mv_pso(tensor_type_to_slot(t), false);
                case TensorType::I8:   return nil;
            }
            return nil;
        };
        auto chk_lin = [&](const GraphTensorRef& r, uint32_t out_d, uint32_t in_d, uint32_t m_cnt) -> bool {
            if (!r.data || !linear_supported(r.type, in_d)) return false;
            const size_t bytes = tensor_row_bytes(r.type, in_d) * size_t(out_d);
            if (!chk_buf(r, bytes)) return false;
            const int slot = tensor_type_to_slot(r.type);
            if (slot < 0) return false;
            const bool is_float_t = (r.type == TensorType::F16 || r.type == TensorType::BF16 || r.type == TensorType::F32);
            if (m_cnt >= 8u && (is_float_t || (in_d % 32u == 0))) {
                return (m_cnt <= 10u) ? (get_gemm8x32_pso(slot) != nil)
                                      : ((m_cnt >= 64u) ? (get_gemm64x32_pso(slot) != nil) : (get_gemm32x32_pso(slot) != nil));
            }
            return get_mv_pso_for(r.type) != nil;
        };

        if (has_patch) {
            if (!chk_lin(vp.patch_w, vh, vp.patch_in_dim, N) || !chk_buf(vp.patch_b, size_t(vh) * 4)) return false;
            if (vp.patch_w1.data && !chk_lin(vp.patch_w1, vh, vp.patch_in_dim, N)) return false;
        }
        if (vp.has_win_merger) {
            const auto& wm = vp.win_merger;
            const uint32_t n_ds_w = N / 4u;
            const uint32_t cat_d  = vh * 4u;
            if (!wm.ln1_w.data || wm.ln1_w.type != TensorType::F32 ||
                !chk_buf(wm.ln1_w, size_t(vh) * 4) || !chk_buf(wm.ln1_b, size_t(vh) * 4) ||
                !chk_lin(wm.wq, vh, vh, N) || !chk_buf(wm.qb, size_t(vh) * 4) ||
                !chk_lin(wm.wk, vh, vh, N) || !chk_buf(wm.kb, size_t(vh) * 4) ||
                !chk_lin(wm.wv, vh, vh, N) || !chk_buf(wm.vb, size_t(vh) * 4) ||
                !chk_lin(wm.wo, vh, vh, N) || !chk_buf(wm.ob, size_t(vh) * 4) ||
                !wm.ds_ln_w.data || wm.ds_ln_w.type != TensorType::F32 ||
                !chk_buf(wm.ds_ln_w, size_t(cat_d) * 4) || !chk_buf(wm.ds_ln_b, size_t(cat_d) * 4) ||
                !chk_lin(wm.ds_up_w, wm.ds_ffn_dim, cat_d, n_ds_w) || !chk_buf(wm.ds_up_b, size_t(wm.ds_ffn_dim) * 4) ||
                !chk_lin(wm.ds_down_w, vh, wm.ds_ffn_dim, n_ds_w) || !chk_buf(wm.ds_down_b, size_t(vh) * 4)) {
                return false;
            }
        }

        bool has_fused_qkv = false;
        uint32_t n_ds_actual = 0;
        const uint32_t merge = std::max(1u, vp.spatial_merge);
        const uint32_t m2    = merge * merge;
        const uint32_t n_out = (N % m2 == 0) ? (N / m2) : 0u;
        const uint32_t m_dim = vh * m2;
        size_t max_ds_mid_elems = 0;

        for (uint32_t l = 0; l < vp.n_layers; ++l) {
            const auto& d = vp.layers[l];
            const uint32_t lN = (vp.has_win_merger && l > vp.win_merger_after_layer) ? end_N : N;
            if (!d.ln1_w.data || d.ln1_w.type != TensorType::F32 || !chk_buf(d.ln1_w, size_t(vh) * 4) ||
                !chk_buf(d.ln1_b, size_t(vh) * 4) ||
                !d.ln2_w.data || d.ln2_w.type != TensorType::F32 || !chk_buf(d.ln2_w, size_t(vh) * 4) ||
                !chk_buf(d.ln2_b, size_t(vh) * 4)) {
                return false;
            }
            if (d.wqkv.data) {
                has_fused_qkv = true;
                if (!chk_lin(d.wqkv, 3u * vh, vh, lN) || !chk_buf(d.qkvb, size_t(3u * vh) * 4)) return false;
            } else {
                if (!chk_lin(d.wq, vh, vh, lN) || !chk_buf(d.qb, size_t(vh) * 4) ||
                    !chk_lin(d.wk, vh, vh, lN) || !chk_buf(d.kb, size_t(vh) * 4) ||
                    !chk_lin(d.wv, vh, vh, lN) || !chk_buf(d.vb, size_t(vh) * 4)) {
                    return false;
                }
            }
            if (!chk_lin(d.wo, vh, vh, lN) || !chk_buf(d.ob, size_t(vh) * 4) ||
                !chk_lin(d.fc1_w, vff, vh, lN) || !chk_buf(d.fc1_b, size_t(vff) * 4) ||
                !chk_lin(d.fc2_w, vh, vff, lN) || !chk_buf(d.fc2_b, size_t(vh) * 4)) {
                return false;
            }
            if (d.ds_fc1_w.data && vp.out_deepstack && n_ds_actual < vp.n_deepstack_layers) {
                if (n_out == 0 || vp.llm_hidden_dim == 0 || d.ds_fc1_dim == 0 ||
                    !d.ds_norm_w.data || d.ds_norm_w.type != TensorType::F32 ||
                    !chk_buf(d.ds_norm_w, size_t(m_dim) * 4) || !chk_buf(d.ds_norm_b, size_t(m_dim) * 4) ||
                    !chk_lin(d.ds_fc1_w, d.ds_fc1_dim, m_dim, n_out) || !chk_buf(d.ds_fc1_b, size_t(d.ds_fc1_dim) * 4) ||
                    !chk_lin(d.ds_fc2_w, vp.llm_hidden_dim, d.ds_fc1_dim, n_out) ||
                    !chk_buf(d.ds_fc2_b, size_t(vp.llm_hidden_dim) * 4)) {
                    return false;
                }
                max_ds_mid_elems = std::max(max_ds_mid_elems, size_t(n_out) * d.ds_fc1_dim);
                ++n_ds_actual;
            }
        }
        if (vp.post_ln_w.data) {
            if (vp.post_ln_w.type != TensorType::F32 || !chk_buf(vp.post_ln_w, size_t(vh) * 4) ||
                !chk_buf(vp.post_ln_b, size_t(vh) * 4)) {
                return false;
            }
        }
        if (has_proj) {
            if (vp.proj_ln_w.data) {
                if (vp.proj_ln_w.type != TensorType::F32 ||
                    !chk_buf(vp.proj_ln_w, size_t(proj_cat_dim) * 4) ||
                    !chk_buf(vp.proj_ln_b, size_t(proj_cat_dim) * 4)) {
                    return false;
                }
            }
            if (vp.proj_linear_w.data) {
                if (!chk_lin(vp.proj_linear_w, vp.llm_hidden_dim, proj_cat_dim, n_proj_out) ||
                    !chk_buf(vp.proj_linear_b, size_t(vp.llm_hidden_dim) * 4)) {
                    return false;
                }
            } else {
                if (!vp.proj_up_w.data || !vp.proj_down_w.data || vp.proj_up_dim == 0u ||
                    !chk_lin(vp.proj_up_w, vp.proj_up_dim, proj_cat_dim, n_proj_out) ||
                    !chk_buf(vp.proj_up_b, size_t(vp.proj_up_dim) * 4) ||
                    !chk_lin(vp.proj_down_w, vp.llm_hidden_dim, vp.proj_up_dim, n_proj_out) ||
                    !chk_buf(vp.proj_down_b, size_t(vp.llm_hidden_dim) * 4)) {
                    return false;
                }
            }
        }

        const bool need_spatial = (has_patch && vp.patch_reorder_merge > 1u) ||
                                  vp.has_win_merger ||
                                  (has_proj && !vp.proj_pre_merged && vp.proj_merge > 1u);
        if (!pso_layernorm_) pso_layernorm_ = make_pso(@"prt_layernorm");
        id<MTLComputePipelineState> pso_attn_mma = (N >= 16u && (hd & 7u) == 0u && hd <= 128u) ? get_vit_attn_mma_pso(hd) : nil;
        if ((!pso_attn_mma || end_N < 16u) && !pso_vit_bidir_attn_) pso_vit_bidir_attn_ = make_pso(@"prt_vit_bidir_attn");
        if (has_fused_qkv && !pso_vit_qkv_rope2d_) pso_vit_qkv_rope2d_ = make_pso(@"prt_vit_qkv_split_rope2d");
        if (need_spatial && !pso_vit_spatial_) pso_vit_spatial_ = make_pso(@"prt_vit_spatial_ops");
        if (vp.has_win_merger && !pso_vit_win_attn_4x4_) pso_vit_win_attn_4x4_ = make_pso(@"prt_vit_win_attn_4x4");
        if (!pso_layernorm_ || (!pso_attn_mma && !pso_vit_bidir_attn_) ||
            (end_N < 16u && !pso_vit_bidir_attn_) ||
            (has_fused_qkv && !pso_vit_qkv_rope2d_) ||
            (need_spatial && !pso_vit_spatial_) ||
            (vp.has_win_merger && !pso_vit_win_attn_4x4_)) {
            return false;
        }

        auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
        const size_t tok_bytes = align256(size_t(N) * vh * sizeof(float));
        const size_t work_elems = std::max<size_t>({
            size_t(N) * vff,
            has_fused_qkv ? size_t(N) * 3u * vh : size_t(0),
            max_ds_mid_elems,
            has_patch ? size_t(N) * vp.patch_in_dim : size_t(0),
            vp.has_win_merger ? size_t(N / 4u) * vp.win_merger.ds_ffn_dim : size_t(0),
            (has_proj && vp.proj_up_dim > 0u) ? size_t(n_proj_out) * vp.proj_up_dim : size_t(0)
        });
        const size_t work_bytes = std::max<size_t>(align256(work_elems * sizeof(float)),
                                                   has_fused_qkv ? size_t(0) : (3ULL * tok_bytes));
        const size_t ds_one_bytes = (n_ds_actual > 0) ? align256(size_t(n_out) * vp.llm_hidden_dim * sizeof(float)) : 0ULL;
        const size_t proj_out_bytes = has_proj ? align256(size_t(n_proj_out) * vp.llm_hidden_dim * sizeof(float)) : 0ULL;

        size_t off = 0;
        const size_t off_x    = off; off += tok_bytes;
        const size_t off_norm = off; off += tok_bytes;
        size_t off_q = 0, off_k = 0, off_v = 0, off_work = 0;
        if (has_fused_qkv) {
            off_q = off; off += tok_bytes;
            off_k = off; off += tok_bytes;
            off_v = off; off += tok_bytes;
            off_work = off; off += work_bytes;
        } else {
            off_work = off; off += work_bytes;
            off_q = off_work;
            off_k = off_work + tok_bytes;
            off_v = off_work + 2ULL * tok_bytes;
        }
        const size_t off_ds_all = off;
        off += ds_one_bytes * n_ds_actual;
        const size_t off_proj = off;
        off += proj_out_bytes;
        if (off == 0 || off > 128ULL * 1024ULL * 1024ULL) return false;

        auto woff = [&](const GraphTensorRef& ref) -> uint64_t {
            return ref.data ? static_cast<uint64_t>(static_cast<const uint8_t*>(ref.data) - wbase) : ~0ULL;
        };
        auto boff_f32 = [&](const GraphTensorRef& ref) -> uint64_t {
            return (ref.data && ref.type == TensorType::F32)
                ? static_cast<uint64_t>(static_cast<const uint8_t*>(ref.data) - wbase)
                : ~0ULL;
        };

        @autoreleasepool {
            // Reusable ViT scratch buffer across multi-slice tiles (freed on iOS backgrounding or teardown!)
            if (!vit_scratch_buf_ || vit_scratch_cap_ < off) {
                const size_t alloc_cap = (off + 65535ULL) & ~65535ULL;
                id<MTLBuffer> nb = [device_ newBufferWithLength:alloc_cap options:MTLResourceStorageModeShared];
                if (!nb) return false;
                std::memset([nb contents], 0, alloc_cap);
                vit_scratch_buf_ = nb;
                vit_scratch_cap_ = alloc_cap;
            }
            id<MTLBuffer> scratch = vit_scratch_buf_;
            auto* sb = static_cast<uint8_t*>([scratch contents]);
            if (has_patch) {
                std::memcpy(sb + off_work, vp.patch_cols, size_t(N) * vp.patch_in_dim * sizeof(float));
                if (vp.pos_embd_host) {
                    const size_t pos_dst = (vp.patch_reorder_merge > 1u) ? off_norm : off_x;
                    std::memcpy(sb + pos_dst, vp.pos_embd_host, size_t(N) * vh * sizeof(float));
                }
            } else {
                std::memcpy(sb + off_x, vp.x_inout, size_t(N) * vh * sizeof(float));
            }

            id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            auto barrier = [&]() {};

            auto enc_ln_eps = [&](const GraphTensorRef& w, const GraphTensorRef& b,
                                  size_t x_off, size_t y_off, uint32_t m_cnt, uint32_t dim, float eps_v) {
                LayerNormParamsHost lp { woff(w), boff_f32(b), m_cnt, dim, eps_v };
                [enc setComputePipelineState:pso_layernorm_];
                [enc setBuffer:scratch offset:x_off atIndex:0];
                [enc setBuffer:wbuf    offset:0     atIndex:1];
                [enc setBuffer:scratch offset:y_off atIndex:2];
                [enc setBytes:&lp length:sizeof(lp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(m_cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            };
            auto enc_ln = [&](const GraphTensorRef& w, const GraphTensorRef& b,
                              size_t x_off, size_t y_off, uint32_t m_cnt, uint32_t dim) {
                enc_ln_eps(w, b, x_off, y_off, m_cnt, dim, vp.ln_eps);
            };
            auto enc_spatial = [&](uint32_t op, size_t src_off, size_t dst_off,
                                   uint32_t n_elems, uint32_t pw, uint32_t sc) {
                VitSpatialParamsHost sp { op, n_elems, vh, pw, sc };
                [enc setComputePipelineState:pso_vit_spatial_];
                [enc setBuffer:scratch offset:src_off atIndex:0];
                [enc setBuffer:scratch offset:dst_off atIndex:1];
                [enc setBytes:&sp length:sizeof(sp) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((n_elems + 255u) / 256u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            };

            auto enc_lin = [&](const GraphTensorRef& w, const GraphTensorRef& bias,
                               size_t x_off, size_t y_off, uint32_t m_cnt, uint32_t out_d, uint32_t in_d,
                               uint32_t mode) {
                const uint64_t b_off = boff_f32(bias);
                uint32_t eff_mode = mode;
                if (eff_mode == 2u && b_off == ~0ULL) eff_mode = 0u;
                MvParamsHost mp_h { woff(w), b_off, 0ULL, m_cnt, out_d, in_d, eff_mode, 1.0f, 0.0f };
                const int slot = tensor_type_to_slot(w.type);
                const bool is_float_t = (w.type == TensorType::F16 || w.type == TensorType::BF16 || w.type == TensorType::F32);
                if (m_cnt >= 8u && slot >= 0 && (is_float_t || (in_d % 32u == 0))) {
                    id<MTLComputePipelineState> gp = (m_cnt <= 10u) ? pso_gemm8x32_[slot]
                        : ((m_cnt >= 64u && pso_gemm64x32_[slot] != nil) ? pso_gemm64x32_[slot] : pso_gemm32x32_[slot]);
                    [enc setComputePipelineState:gp];
                    [enc setBuffer:wbuf    offset:0     atIndex:0];
                    [enc setBuffer:scratch offset:x_off atIndex:1];
                    [enc setBuffer:scratch offset:y_off atIndex:2];
                    [enc setBytes:&mp_h length:sizeof(mp_h) atIndex:3];
                    if (m_cnt <= 10u) {
                        [enc dispatchThreadgroups:MTLSizeMake((out_d + 31u) / 32u, (m_cnt + 7u) / 8u, 1)
                            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    } else if (m_cnt >= 64u && pso_gemm64x32_[slot] != nil) {
                        [enc dispatchThreadgroups:MTLSizeMake((out_d + 31u) / 32u, (m_cnt + 63u) / 64u, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        [enc dispatchThreadgroups:MTLSizeMake((out_d + 31u) / 32u, (m_cnt + 31u) / 32u, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                } else {
                    id<MTLComputePipelineState> pso = get_mv_pso_for(w.type);
                    [enc setComputePipelineState:pso];
                    [enc setBuffer:wbuf    offset:0     atIndex:0];
                    [enc setBuffer:scratch offset:x_off atIndex:1];
                    [enc setBuffer:scratch offset:y_off atIndex:2];
                    [enc setBytes:&mp_h length:sizeof(mp_h) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((out_d + 1u) / 2u, m_cnt, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
            };

            // 0. Optional Fused Head Patch Projection (+ temporal pair + pos_embd + 2x2 window reorder)
            if (has_patch) {
                const size_t patch_dst = (vp.patch_reorder_merge > 1u) ? off_norm : off_x;
                enc_lin(vp.patch_w, vp.patch_b, off_work, patch_dst, N, vh, vp.patch_in_dim,
                        vp.pos_embd_host ? 3u : 2u);
                barrier();
                if (vp.patch_w1.data) {
                    enc_lin(vp.patch_w1, {}, off_work, patch_dst, N, vh, vp.patch_in_dim, 1u);
                    barrier();
                }
                if (vp.patch_reorder_merge > 1u) {
                    enc_spatial(0u, off_norm, off_x, N * vh, vp.pos_w, vp.patch_reorder_merge);
                    barrier();
                }
            }

            const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));
            uint32_t ds_idx = 0;
            uint32_t cur_N  = N;
            uint32_t cur_w  = vp.pos_w;

            for (uint32_t l = 0; l < vp.n_layers; ++l) {
                const auto& d = vp.layers[l];

                // 1. Pre-Attn LayerNorm
                enc_ln(d.ln1_w, d.ln1_b, off_x, off_norm, cur_N, vh);
                barrier();

                // 2. QKV Projections (+ optional 2D Vision RoPE for Qwen3-VL)
                if (d.wqkv.data) {
                    enc_lin(d.wqkv, d.qkvb, off_norm, off_work, cur_N, 3u * vh, vh, 2u);
                    barrier();
                    VitQkvRope2DParamsHost rp { cur_N, nh, hd, cur_w, merge, vp.use_rope_2d ? 1u : 0u };
                    [enc setComputePipelineState:pso_vit_qkv_rope2d_];
                    [enc setBuffer:scratch offset:off_work atIndex:0];
                    [enc setBuffer:scratch offset:off_q    atIndex:1];
                    [enc setBuffer:scratch offset:off_k    atIndex:2];
                    [enc setBuffer:scratch offset:off_v    atIndex:3];
                    [enc setBytes:&rp length:sizeof(rp) atIndex:4];
                    const uint32_t tpg = ((hd / 2u) <= 32u) ? 32u : 64u;
                    [enc dispatchThreadgroups:MTLSizeMake(nh, cur_N, 1) threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
                    barrier();
                } else {
                    enc_lin(d.wq, d.qb, off_norm, off_q, cur_N, vh, vh, 2u);
                    enc_lin(d.wk, d.kb, off_norm, off_k, cur_N, vh, vh, 2u);
                    enc_lin(d.wv, d.vb, off_norm, off_v, cur_N, vh, vh, 2u);
                    barrier();
                }

                // 3. Tiled Bidirectional FlashAttention -> off_norm
                VitAttnParamsHost ap { cur_N, nh, hd, attn_scale };
                if (pso_attn_mma && cur_N >= 16u) {
                    [enc setComputePipelineState:pso_attn_mma];
                    [enc setBuffer:scratch offset:off_q    atIndex:0];
                    [enc setBuffer:scratch offset:off_k    atIndex:1];
                    [enc setBuffer:scratch offset:off_v    atIndex:2];
                    [enc setBuffer:scratch offset:off_norm atIndex:3];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(nh, (cur_N + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [enc setComputePipelineState:pso_vit_bidir_attn_];
                    [enc setBuffer:scratch offset:off_q    atIndex:0];
                    [enc setBuffer:scratch offset:off_k    atIndex:1];
                    [enc setBuffer:scratch offset:off_v    atIndex:2];
                    [enc setBuffer:scratch offset:off_norm atIndex:3];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(nh, (cur_N + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                barrier();

                // 4. Output Projection + Fused Bias + Residual Add directly into off_x
                enc_lin(d.wo, d.ob, off_norm, off_x, cur_N, vh, vh, 3u);
                barrier();

                // 5. Pre-FFN LayerNorm -> FC1+Bias+GELU -> FC2+Bias+Residual Add into off_x
                enc_ln(d.ln2_w, d.ln2_b, off_x, off_norm, cur_N, vh);
                barrier();
                enc_lin(d.fc1_w, d.fc1_b, off_norm, off_work, cur_N, vff, vh, 4u);
                barrier();
                enc_lin(d.fc2_w, d.fc2_b, off_work, off_x, cur_N, vh, vff, 3u);
                barrier();

                // 6. Optional Qwen3-VL DeepStack Merger Branch
                if (d.ds_fc1_w.data && vp.out_deepstack && ds_idx < n_ds_actual) {
                    enc_ln(d.ds_norm_w, d.ds_norm_b, off_x, off_norm, n_out, m_dim);
                    barrier();
                    enc_lin(d.ds_fc1_w, d.ds_fc1_b, off_norm, off_work, n_out, d.ds_fc1_dim, m_dim, 4u);
                    barrier();
                    enc_lin(d.ds_fc2_w, d.ds_fc2_b, off_work, off_ds_all + ds_idx * ds_one_bytes,
                            n_out, vp.llm_hidden_dim, d.ds_fc1_dim, 2u);
                    barrier();
                    ++ds_idx;
                }

                // 7. Optional MiniCPM-V 4.7 Intra-ViT 2x2 Window Attention + 4->1 Downsample Merger
                if (vp.has_win_merger && l == vp.win_merger_after_layer) {
                    const auto& wm = vp.win_merger;
                    const uint32_t n_ds_w = cur_N / 4u;
                    const uint32_t cat_d  = vh * 4u;
                    enc_spatial(0u, off_x, off_norm, cur_N * vh, cur_w, 2u);
                    barrier();
                    enc_ln(wm.ln1_w, wm.ln1_b, off_norm, off_x, cur_N, vh);
                    barrier();
                    enc_lin(wm.wq, wm.qb, off_x, off_q, cur_N, vh, vh, 2u);
                    enc_lin(wm.wk, wm.kb, off_x, off_k, cur_N, vh, vh, 2u);
                    enc_lin(wm.wv, wm.vb, off_x, off_v, cur_N, vh, vh, 2u);
                    barrier();
                    VitAttnParamsHost wap { n_ds_w, nh, hd, attn_scale };
                    [enc setComputePipelineState:pso_vit_win_attn_4x4_];
                    [enc setBuffer:scratch offset:off_q atIndex:0];
                    [enc setBuffer:scratch offset:off_k atIndex:1];
                    [enc setBuffer:scratch offset:off_v atIndex:2];
                    [enc setBuffer:scratch offset:off_x atIndex:3];
                    [enc setBytes:&wap length:sizeof(wap) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(nh, n_ds_w, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    barrier();
                    enc_lin(wm.wo, wm.ob, off_x, off_norm, cur_N, vh, vh, 3u);
                    barrier();
                    enc_spatial(1u, off_norm, off_x, n_ds_w * vh, 0u, 2u);
                    barrier();
                    enc_ln(wm.ds_ln_w, wm.ds_ln_b, off_norm, off_norm, n_ds_w, cat_d);
                    barrier();
                    enc_lin(wm.ds_up_w, wm.ds_up_b, off_norm, off_work, n_ds_w, wm.ds_ffn_dim, cat_d, 4u);
                    barrier();
                    enc_lin(wm.ds_down_w, wm.ds_down_b, off_work, off_x, n_ds_w, vh, wm.ds_ffn_dim, 3u);
                    barrier();
                    cur_N = n_ds_w;
                    cur_w /= 2u;
                }
            }

            if (vp.post_ln_w.data) {
                enc_ln(vp.post_ln_w, vp.post_ln_b, off_x, off_x, cur_N, vh);
                if (has_proj) barrier();
            }

            // 8. Optional Trailing Spatial-Merge Multimodal Projector -> off_proj
            if (has_proj) {
                size_t cat_off = off_x;
                if (!vp.proj_pre_merged && vp.proj_merge > 1u) {
                    enc_spatial(0u, off_x, off_norm, cur_N * vh, cur_w, vp.proj_merge);
                    barrier();
                    cat_off = off_norm;
                }
                if (vp.proj_ln_w.data) {
                    enc_ln_eps(vp.proj_ln_w, vp.proj_ln_b, cat_off, cat_off, n_proj_out, proj_cat_dim, vp.proj_ln_eps);
                    barrier();
                }
                if (vp.proj_linear_w.data) {
                    enc_lin(vp.proj_linear_w, vp.proj_linear_b, cat_off, off_proj,
                            n_proj_out, vp.llm_hidden_dim, proj_cat_dim, vp.proj_linear_b.data ? 2u : 0u);
                } else {
                    enc_lin(vp.proj_up_w, vp.proj_up_b, cat_off, off_work,
                            n_proj_out, vp.proj_up_dim, proj_cat_dim, vp.proj_gelu_erf ? 5u : 4u);
                    barrier();
                    enc_lin(vp.proj_down_w, vp.proj_down_b, off_work, off_proj,
                            n_proj_out, vp.llm_hidden_dim, vp.proj_up_dim, 2u);
                }
            }

            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted) return false;

            if (vp.x_inout && (!has_proj || vp.writeback_x_inout)) {
                std::memcpy(vp.x_inout, sb + off_x, size_t(cur_N) * vh * sizeof(float));
            }
            if (has_proj) {
                std::memcpy(vp.out_projected, sb + off_proj, size_t(n_proj_out) * vp.llm_hidden_dim * sizeof(float));
            }
            if (n_ds_actual > 0 && vp.out_deepstack) {
                const size_t h = vp.llm_hidden_dim;
                for (uint32_t di = 0; di < n_ds_actual; ++di) {
                    const auto* ds_src = reinterpret_cast<const float*>(sb + off_ds_all + di * ds_one_bytes);
                    for (uint32_t t = 0; t < n_out; ++t) {
                        std::memcpy(vp.out_deepstack + (size_t(t) * vp.n_deepstack_layers + di) * h,
                                    ds_src + size_t(t) * h, h * sizeof(float));
                    }
                }
            }
            return true;
        }
    }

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
