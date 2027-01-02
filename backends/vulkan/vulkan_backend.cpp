#include "../../core/internal/backend_iface.hpp"
#include "../../core/runtime/memory_budget.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

#if (defined(__ANDROID__) || defined(__linux__)) && __has_include(<vulkan/vulkan.h>)
#  define POCKETRT_HAS_VULKAN_HEADERS 1
#  define VK_NO_PROTOTYPES 1
#  include <vulkan/vulkan.h>
#  include <dlfcn.h>
#  include <unistd.h>
#  include "../../core/shaders/vulkan/generated_spirv.hpp"
#else
#  define POCKETRT_HAS_VULKAN_HEADERS 0
#endif

namespace pocketrt {

#if POCKETRT_HAS_VULKAN_HEADERS

#include "vulkan_types.hpp"

namespace {

class VulkanDynamicBackend final : public ComputeBackend {
public:
    explicit VulkanDynamicBackend(ComputeBackend* cpu_fallback)
        : fallback_(cpu_fallback),
          owned_fallback_(cpu_fallback ? nullptr : create_arm_neon_cpu_backend(0)),
          hybrid_dispatch_(cpu_fallback != nullptr) {
        if (!fallback_) fallback_ = owned_fallback_.get();
        std::snprintf(display_name_, sizeof(display_name_), "Khronos-Vulkan1.1");
    }

    ~VulkanDynamicBackend() override {
        cleanup();
    }

    #include "vulkan_ops_dispatch.hpp"
    #include "vulkan_llm_graph.hpp"
    #include "vulkan_vit_graph.hpp"
    #include "vulkan_vit_streaming.hpp"

private:
    #include "vulkan_device_pipelines.hpp"
    ComputeBackend* fallback_ = nullptr;
    std::unique_ptr<ComputeBackend> owned_fallback_;
    bool hybrid_dispatch_ = true;
    std::atomic<bool> is_foreground_{true};
    std::atomic<bool> device_lost_{false};
    mutable std::mutex gpu_mu_;
    char display_name_[128] {};

    void* vk_lib_ = nullptr;
    VkFnTable fn_ {};
    VkInstance instance_ = VK_NULL_HANDLE;
    VkPhysicalDevice phys_dev_ = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mem_props_ {};
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    uint32_t queue_family_ = 0;
    uint32_t timestamp_valid_bits_ = 0;
    float timestamp_period_ns_ = 0.0f;
    VkDeviceSize min_storage_align_ = kMinStorageAlignFallback;
    VkDeviceSize non_coherent_atom_ = 64;
    uint32_t phys_api_version_ = VK_API_VERSION_1_0;
    bool has_subgroup_arith_ = false;
    bool has_subgroup_shuffle_ = false;
    bool has_int_dot_prod_ = false;
    bool has_shader_fp16_ = false;
    bool is_software_icd_ = false;
    uint32_t subgroup_size_ = 0;
    VkDeviceSize max_storage_buffer_range_ = 128ULL * 1024ULL * 1024ULL;
    uint32_t max_wg_count_[3] = {65535u, 65535u, 65535u};
    bool has_ext_host_mem_ = false;
    VkDeviceSize host_import_align_ = 0;

    VkCommandPool cmd_pool_ = VK_NULL_HANDLE;
    VkCommandBuffer cmd_buf_ = VK_NULL_HANDLE;
    VkFence fence_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout ds_layout_ = VK_NULL_HANDLE;
    VkDescriptorPool desc_pool_ = VK_NULL_HANDLE;
    VkDescriptorSet desc_sets_[kNumDescSets] {};
    VkPipelineLayout pipe_layout_ = VK_NULL_HANDLE;
    VkQueryPool query_pool_ = VK_NULL_HANDLE;

    VkPipeline pipe_q4_0_ = VK_NULL_HANDLE;
    VkPipeline pipe_q4_0_sg_ = VK_NULL_HANDLE;
    VkPipeline pipe_q4_0_fp16_ = VK_NULL_HANDLE;
    VkPipeline pipe_q4_0_dp4a_ = VK_NULL_HANDLE;
    VkPipeline pipe_q4_0_gemm_sg_ = VK_NULL_HANDLE;
    VkPipeline pipe_q8_0_ = VK_NULL_HANDLE;
    VkPipeline pipe_q8_0_sg_ = VK_NULL_HANDLE;
    VkPipeline pipe_q8_0_fp16_ = VK_NULL_HANDLE;
    VkPipeline pipe_q8_0_dp4a_ = VK_NULL_HANDLE;
    VkPipeline pipe_q8_0_gemm_sg_ = VK_NULL_HANDLE;
    VkPipeline pipe_q4_k_ = VK_NULL_HANDLE;
    VkPipeline pipe_q4_k_sg_ = VK_NULL_HANDLE;
    VkPipeline pipe_q4_k_fp16_ = VK_NULL_HANDLE;
    VkPipeline pipe_q4_k_gemm_sg_ = VK_NULL_HANDLE;
    VkPipeline pipe_q6_k_ = VK_NULL_HANDLE;
    VkPipeline pipe_q6_k_fp16_ = VK_NULL_HANDLE;
    VkPipeline pipe_iq4_nl_ = VK_NULL_HANDLE;
    VkPipeline pipe_quant_x_q8_ = VK_NULL_HANDLE;
    VkPipeline pipe_f32_ = VK_NULL_HANDLE;
    VkPipeline pipe_img_ = VK_NULL_HANDLE;
    VkPipeline pipe_hash_ = VK_NULL_HANDLE;
    VkPipeline pipe_rmsnorm_ = VK_NULL_HANDLE;
    VkPipeline pipe_rmsnorm_sg_ = VK_NULL_HANDLE;
    VkPipeline pipe_rms_q8_sg_ = VK_NULL_HANDLE;
    VkPipeline pipe_add_rms_sg_ = VK_NULL_HANDLE;
    VkPipeline pipe_add_rms_q8_sg_ = VK_NULL_HANDLE;
    VkPipeline pipe_layernorm_ = VK_NULL_HANDLE;
    VkPipeline pipe_rope_ = VK_NULL_HANDLE;
    VkPipeline pipe_imrope_ = VK_NULL_HANDLE;
    VkPipeline pipe_elem_ = VK_NULL_HANDLE;
    VkPipeline pipe_swiglu_q8_ = VK_NULL_HANDLE;
    VkPipeline pipe_gqa_ = VK_NULL_HANDLE;
    VkPipeline pipe_gqa_sg_ = VK_NULL_HANDLE;
    VkPipeline pipe_add_ = VK_NULL_HANDLE;
    VkPipeline pipe_kv_write_ = VK_NULL_HANDLE;
    VkPipeline pipe_kv_write_q4_ = VK_NULL_HANDLE;
    VkPipeline pipe_kv_write_t3_ = VK_NULL_HANDLE;
    VkPipeline pipe_kv_2zone_quest_ = VK_NULL_HANDLE;
    VkPipeline pipe_gqa_2zone_ = VK_NULL_HANDLE;
    VkPipeline pipe_rope_k_kv_w_ = VK_NULL_HANDLE;
    VkPipeline pipe_lfm2_shortconv_ = VK_NULL_HANDLE;
    VkPipeline pipe_q35_convl2_ = VK_NULL_HANDLE;
    VkPipeline pipe_q35_dmulti_ = VK_NULL_HANDLE;
    VkPipeline pipe_q35_gnorm_ = VK_NULL_HANDLE;
    VkPipeline pipe_mul_sig_ig_ = VK_NULL_HANDLE;
    VkPipeline pipe_f16_bf16_gemm_ = VK_NULL_HANDLE;
    VkPipeline pipe_vit_qkv_rope2d_ = VK_NULL_HANDLE;
    VkPipeline pipe_vit_bidir_attn_ = VK_NULL_HANDLE;
    VkPipeline pipe_vit_spatial_win_ = VK_NULL_HANDLE;
    VkPipeline pipe_argmax_ = VK_NULL_HANDLE;
    VkPipeline pipe_lkv_store_ = VK_NULL_HANDLE;
    VkPipeline pipe_lkv_gqa_ = VK_NULL_HANDLE;
    VkPipeline pipe_q_extra_32_ = VK_NULL_HANDLE;
    VkPipeline pipe_q_extra_256_ = VK_NULL_HANDLE;
    VkPipeline pipe_moe_routed_ = VK_NULL_HANDLE;
    VkPipeline pipe_hc_ple_ = VK_NULL_HANDLE;
    VkPipeline pipe_qsa_ = VK_NULL_HANDLE;
    VkPipeline pipe_qsa_gqa_ = VK_NULL_HANDLE;

    GpuBuffer in_buf_ {};
    GpuBuffer in2_buf_ {};
    GpuBuffer aux_buf_ {};
    GpuBuffer out_buf_ {};
    GpuBuffer xq_buf_ {};
    GpuBuffer xm_buf_ {};
    GpuBuffer weight_stage_buf_ {};
    GpuBuffer dummy_buf_ {};
    std::vector<MappedHostRegion> mmap_regions_;
    VitGraphSlot vit_slots_[2] {};
    uint64_t vit_touch_clock_ = 0;

    // Resident single-command-buffer LLM graph state
    bool compute_pipes_ready_ = false;
    bool graph_ready_ = false;
    LlmModelGraphDesc gd_ {};
    uint32_t graph_max_seq_ = 0;
    uint32_t graph_max_batch_ = 0;
    VkDeviceSize graph_ds_layer_bytes_ = 0;
    VkDeviceSize graph_sc_total_bytes_ = 0;
    const void* graph_kv_owner_ = nullptr;
    std::vector<GpuBuffer> weight_slabs_;
    std::vector<GraphLayerState> graph_layers_;
    SlabSlice g_out_norm_ {};
    std::vector<OutWeightChunk> g_out_chunks_;
    VkDescriptorPool graph_desc_pool_ = VK_NULL_HANDLE;
    VkDescriptorSet g_ds_out_norm_ = VK_NULL_HANDLE;
    VkDescriptorSet g_ds_out_norm_q8_ = VK_NULL_HANDLE;
    VkDescriptorSet g_ds_argmax_ = VK_NULL_HANDLE;
    bool g_dp4a_ready_ = false;
    uint32_t graph_logit_rows_cap_ = 1;
    uint32_t g_xq_meta_word_off_ = 0;
    VkDeviceSize g_xq_off_ = 0, g_xm_off_ = 0, g_xq_total_sz_ = 0;
    GpuBuffer graph_act_buf_ {};
    GpuBuffer graph_kv_k_buf_ {};
    GpuBuffer graph_kv_v_buf_ {};
    GpuBuffer graph_2zone_buf_ {};
    GpuBuffer graph_lkv_cons_buf_ {};
    GpuBuffer graph_sc_state_buf_ {};
    GpuBuffer graph_ds_buf_ {};
    GpuBuffer graph_ple_state_buf_ {};
    GpuBuffer graph_qsa_raw_buf_ {};
    GpuBuffer graph_qsa_pool_buf_ {};
    SlabSlice g_hc_head_norm_ {}, g_hc_head_down_ {}, g_hc_head_up_ {};
    VkDescriptorSet g_ds_hc_init_ = VK_NULL_HANDLE;
    VkDescriptorSet g_ds_hc_h_norm_ = VK_NULL_HANDLE, g_ds_hc_h_down_ = VK_NULL_HANDLE;
    VkDescriptorSet g_ds_hc_h_silu_ = VK_NULL_HANDLE, g_ds_hc_h_up_ = VK_NULL_HANDLE;
    VkDescriptorSet g_ds_hc_h_col_ = VK_NULL_HANDLE;
    VkDeviceSize g_moe_logits_off_ = 0, g_moe_meta_off_ = 0, g_moe_gate_off_ = 0, g_moe_up_off_ = 0, g_moe_act_off_ = 0;
    VkDeviceSize g_moe_sh_g_off_ = 0, g_moe_sh_u_off_ = 0, g_moe_sh_a_off_ = 0, g_moe_sh_o_off_ = 0, g_moe_sh_sg_off_ = 0;
    uint32_t g_moe_w_meta_word_off_ = 0;
    VkDeviceSize g_res_hc_off_ = 0, g_hc_xn_off_ = 0, g_hc_gate_off_ = 0, g_hc_raw_off_ = 0, g_hc_lo_off_ = 0, g_hc_inj_off_ = 0;
    VkDeviceSize g_ple_emb_off_ = 0, g_ple_k_off_ = 0, g_ple_q_off_ = 0, g_ple_v_off_ = 0, g_ple_gv_off_ = 0, g_ple_cn_off_ = 0;
    VkDeviceSize g_qsa_kraw_off_ = 0, g_qsa_qidx_off_ = 0, g_qsa_scores_off_ = 0, g_qsa_sel_off_ = 0;
    VkDeviceSize graph_ple_state_bytes_ = 0, graph_qsa_raw_layer_bytes_ = 0, graph_qsa_pool_layer_bytes_ = 0;
    uint32_t g_qsa_sel_word_off_ = 0, graph_qsa_max_pools_ = 0, graph_qsa_top_pools_ = 0;
    VkDeviceSize g_x_off_ = 0, g_x_norm_off_ = 0, g_q_off_ = 0, g_q_pre_off_ = 0, g_k_off_ = 0, g_k_pre_off_ = 0, g_v_off_ = 0;
    VkDeviceSize g_attn_out_off_ = 0, g_pin_map_off_ = 0, g_cons_pin_map_off_ = 0, g_proj_out_off_ = 0, g_post_norm_off_ = 0, g_gate_off_ = 0, g_up_off_ = 0, g_act_off_ = 0;
    VkDeviceSize g_pos_off_ = 0, g_logits_off_ = 0, g_am_val_off_ = 0, g_am_idx_off_ = 0, g_am_out_off_ = 0, g_bcx_off_ = 0, g_conv_y_off_ = 0;
    VkDeviceSize g_q35_qgate_off_ = 0, g_q35_z_off_ = 0, g_beta_off_ = 0, g_alpha_off_ = 0, g_q35_core_off_ = 0;
    VkDeviceSize g_lkv_donor_v_off_ = 0, g_lkv_donor_z1_off_ = 0, graph_lkv_cons_layer_bytes_ = 0;
    uint32_t graph_lkv_num_consumers_ = 0, graph_lkv_sink_cap_ = 0, graph_lkv_ring_cap_ = 0, graph_lkv_pin_cap_ = 0;
    uint32_t graph_n_attn_layers_ = 0;
    uint32_t graph_n_rec_layers_ = 0;
    VkDeviceSize graph_q35_conv_bytes_ = 0;
    VkDeviceSize graph_q35_ssm_bytes_ = 0;
    uint32_t graph_hot_ring_cap_ = 0;
    uint32_t graph_pin_fp16_cap_ = 0;
    uint32_t graph_quest_pages_ = 0;
    VkDeviceSize graph_kv_k_layer_bytes_ = 0;
    VkDeviceSize graph_kv_v_layer_bytes_ = 0;
    VkDeviceSize graph_zone2_layer_bytes_ = 0;
    bool graph_host_kv_dirty_ = false;
    std::vector<float> sparse_norm_buf_;
    StaticArena sparse_arena_;

    const uint8_t* cached_w_ptr_ = nullptr;
    VkDeviceSize cached_w_bytes_ = 0;
};

} // namespace

std::unique_ptr<ComputeBackend> create_vulkan_backend(ComputeBackend* cpu_fallback) {
    auto b = std::make_unique<VulkanDynamicBackend>(cpu_fallback);
    if (!b->probe_and_init()) return nullptr;
    return b;
}

#else // !POCKETRT_HAS_VULKAN_HEADERS

std::unique_ptr<ComputeBackend> create_vulkan_backend(ComputeBackend*) {
    return nullptr;
}

#endif

} // namespace pocketrt
