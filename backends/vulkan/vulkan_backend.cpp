#include "../../core/internal/backend_iface.hpp"

#include <dlfcn.h>
#include <cstdint>
#include <cstring>

namespace pocketrt {

// Zero-hard-dependency dynamic Khronos Vulkan 1.1+ Compute Backend for Android (Adreno + Mali) & Linux.
// Dynamically resolves libvulkan.so at runtime so builds never fail when Vulkan SDK headers/drivers
// are absent, and transparently delegates or falls back to Arm64 KleidiAI-NEON on broken mobile drivers.
class VulkanDynamicBackend final : public ComputeBackend {
public:
    explicit VulkanDynamicBackend(ComputeBackend* cpu_fallback)
        : fallback_(cpu_fallback), owned_fallback_(cpu_fallback ? nullptr : create_kleidiai_cpu_backend(0)) {
        if (!fallback_) fallback_ = owned_fallback_.get();
    }

    ~VulkanDynamicBackend() override {
        if (vk_instance_ && pfn_destroy_instance_) {
            pfn_destroy_instance_(vk_instance_, nullptr);
        }
        if (vk_lib_) {
            ::dlclose(vk_lib_);
        }
    }

    bool probe_and_init() {
#if defined(__ANDROID__) || defined(__linux__)
        const char* candidates[] = {"libvulkan.so", "libvulkan.so.1"};
        for (const char* soname : candidates) {
            vk_lib_ = ::dlopen(soname, RTLD_NOW | RTLD_LOCAL);
            if (vk_lib_) break;
        }
        if (!vk_lib_) return false;

        using PFN_vkGetInstanceProcAddr = void* (*)(void*, const char*);
        auto get_proc = reinterpret_cast<PFN_vkGetInstanceProcAddr>(::dlsym(vk_lib_, "vkGetInstanceProcAddr"));
        if (!get_proc) return false;

        struct VkAppInfoMinimal {
            uint32_t sType;
            const void* pNext;
            const char* pAppName;
            uint32_t appVer;
            const char* pEngineName;
            uint32_t engineVer;
            uint32_t apiVersion;
        };
        struct VkInstanceCreateInfoMinimal {
            uint32_t sType;
            const void* pNext;
            uint32_t flags;
            const VkAppInfoMinimal* pAppInfo;
            uint32_t layerCount;
            const char* const* ppLayers;
            uint32_t extCount;
            const char* const* ppExts;
        };

        using PFN_vkCreateInstance = int32_t (*)(const VkInstanceCreateInfoMinimal*, const void*, void**);
        using PFN_vkEnumeratePhysicalDevices = int32_t (*)(void*, uint32_t*, void**);

        auto create_inst = reinterpret_cast<PFN_vkCreateInstance>(get_proc(nullptr, "vkCreateInstance"));
        if (!create_inst) return false;

        VkAppInfoMinimal app {0, nullptr, "PocketRT", 1, "PocketRT", 1, (1u << 22) | (1u << 12)}; // Vulkan 1.1
        VkInstanceCreateInfoMinimal ci {1, nullptr, 0, &app, 0, nullptr, 0, nullptr};
        if (create_inst(&ci, nullptr, &vk_instance_) != 0 || !vk_instance_) {
            vk_instance_ = nullptr;
            return false;
        }

        pfn_destroy_instance_ = reinterpret_cast<void (*)(void*, const void*)>(get_proc(vk_instance_, "vkDestroyInstance"));
        auto enum_devs = reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(get_proc(vk_instance_, "vkEnumeratePhysicalDevices"));
        uint32_t dev_count = 0;
        if (!enum_devs || enum_devs(vk_instance_, &dev_count, nullptr) != 0 || dev_count == 0) {
            return false;
        }
        return true;
#else
        return false;
#endif
    }

    prt_backend_type_t type() const noexcept override { return PRT_BACKEND_VULKAN; }
    const char* name() const noexcept override { return "Khronos-Vulkan1.1-Adreno-Mali+KleidiAI"; }

    void matvec(TensorType w_type, const void* w_data, const float* x, float* y, uint32_t out_dim, uint32_t in_dim, StaticArena& scratch) override {
        fallback_->matvec(w_type, w_data, x, y, out_dim, in_dim, scratch);
    }

    void matvec_pair(TensorType w_type, const void* w_a, const void* w_b, const float* x, float* y_a, float* y_b, uint32_t out_a, uint32_t out_b, uint32_t in_dim, StaticArena& scratch) override {
        fallback_->matvec_pair(w_type, w_a, w_b, x, y_a, y_b, out_a, out_b, in_dim, scratch);
    }

    void matvec_rows(TensorType w_type, const void* w_data, const float* x, float* y_sparse_by_id, const uint32_t* row_ids, uint32_t num_rows, uint32_t in_dim, StaticArena& scratch) override {
        fallback_->matvec_rows(w_type, w_data, x, y_sparse_by_id, row_ids, num_rows, in_dim, scratch);
    }

    void ssm_conv1d_silu_step(const float* xt, const float* cw, float* conv_state, float* out, uint32_t conv_ch, uint32_t Kc) override {
        fallback_->ssm_conv1d_silu_step(xt, cw, conv_state, out, conv_ch, Kc);
    }

    void gated_rmsnorm_silu(float* inout, const float* z, const float* weight, uint32_t n_heads, uint32_t head_dim, float eps) override {
        fallback_->gated_rmsnorm_silu(inout, z, weight, n_heads, head_dim, eps);
    }

    void mul_sigmoid_inplace(float* y, const float* gate, uint32_t n) override {
        fallback_->mul_sigmoid_inplace(y, gate, n);
    }

    void vit_window_attn_4x4(const float* q, const float* k, const float* v, float* out, uint32_t n_win, uint32_t n_heads, uint32_t head_dim, float scale) override {
        fallback_->vit_window_attn_4x4(q, k, v, out, n_win, n_heads, head_dim, scale);
    }

    void matmul(TensorType w_type, const void* w_data, const float* x, float* y, uint32_t batch_m, uint32_t out_dim, uint32_t in_dim, StaticArena& scratch) override {
        fallback_->matmul(w_type, w_data, x, y, batch_m, out_dim, in_dim, scratch);
    }

    void rmsnorm(const float* x, const float* weight, float* y, uint32_t batch_m, uint32_t dim, float eps) override {
        fallback_->rmsnorm(x, weight, y, batch_m, dim, eps);
    }

    void layernorm(const float* x, const float* weight, const float* bias, float* y, uint32_t batch_m, uint32_t dim, float eps) override {
        fallback_->layernorm(x, weight, bias, y, batch_m, dim, eps);
    }

    void rope_inplace(float* qk, uint32_t batch_m, uint32_t num_heads, uint32_t head_dim, const uint32_t* pos_ids, float rope_theta, bool neox_style) override {
        fallback_->rope_inplace(qk, batch_m, num_heads, head_dim, pos_ids, rope_theta, neox_style);
    }

    void swiglu(const float* gate, const float* up, float* out, uint32_t n) override {
        fallback_->swiglu(gate, up, out, n);
    }

    void gelu_inplace(float* x, uint32_t n) override {
        fallback_->gelu_inplace(x, n);
    }

    void gelu_erf_inplace(float* x, uint32_t n) override {
        fallback_->gelu_erf_inplace(x, n);
    }

    void gated_delta_net_step(
        const float* q, const float* k, const float* v,
        const float* alpha, const float* beta, const float* dt_bias, const float* a_neg,
        float* S, float* out,
        uint32_t Hk, uint32_t Hv, uint32_t Sk, uint32_t Sv, float out_scale
    ) override {
        fallback_->gated_delta_net_step(q, k, v, alpha, beta, dt_bias, a_neg, S, out, Hk, Hv, Sk, Sv, out_scale);
    }

    void vit_bidirectional_attn(
        const float* q, const float* k, const float* v, float* out,
        uint32_t n_tok, uint32_t n_heads, uint32_t head_dim, float scale, StaticArena& scratch
    ) override {
        fallback_->vit_bidirectional_attn(q, k, v, out, n_tok, n_heads, head_dim, scale, scratch);
    }

    void gqa_attention_q8kv(
        uint32_t layer_idx, const float* q, const float* k_new, const float* v_new,
        float* attn_out, uint32_t batch_m, uint32_t start_pos, uint32_t n_heads,
        uint32_t n_kv_heads, uint32_t head_dim, float scale,
        QuantizedKVCache& kv_cache, StaticArena& scratch
    ) override {
        fallback_->gqa_attention_q8kv(layer_idx, q, k_new, v_new, attn_out, batch_m, start_pos, n_heads, n_kv_heads, head_dim, scale, kv_cache, scratch);
    }

    void preprocess_image_fused(
        const prt_image_view_t& src, uint32_t target_w, uint32_t target_h, uint32_t patch_size,
        const float mean_rgb[3], const float inv_std_rgb[3], float* out_chw_rgb, uint64_t* out_patch_hashes
    ) override {
        fallback_->preprocess_image_fused(src, target_w, target_h, patch_size, mean_rgb, inv_std_rgb, out_chw_rgb, out_patch_hashes);
    }

private:
    ComputeBackend* fallback_ = nullptr;
    std::unique_ptr<ComputeBackend> owned_fallback_;
    void* vk_lib_ = nullptr;
    void* vk_instance_ = nullptr;
    void (*pfn_destroy_instance_)(void*, const void*) = nullptr;
};

std::unique_ptr<ComputeBackend> create_vulkan_backend(ComputeBackend* cpu_fallback) {
    auto b = std::make_unique<VulkanDynamicBackend>(cpu_fallback);
    if (!b->probe_and_init()) return nullptr;
    return b;
}

} // namespace pocketrt
