namespace {

inline bool is_extra_quant_type(TensorType t) noexcept {
    return t == TensorType::Q4_1 || t == TensorType::Q5_0 || t == TensorType::Q5_1 ||
           t == TensorType::Q2_K || t == TensorType::Q3_K || t == TensorType::Q5_K ||
           t == TensorType::IQ4_XS;
}

constexpr uint32_t kNumDescSets = 4;
constexpr VkDeviceSize kPushConstBytes = 64;
constexpr VkDeviceSize kMinStorageAlignFallback = 256;

struct GpuBuffer {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    void* mapped = nullptr;
    VkDeviceSize size = 0;
    VkDeviceSize alloc_size = 0;
    bool coherent = true;
    bool imported_host = false;
};

struct VkFnTable {
    PFN_vkGetInstanceProcAddr get_instance_proc_addr = nullptr;
    PFN_vkEnumerateInstanceVersion enum_instance_version = nullptr;
    PFN_vkCreateInstance create_instance = nullptr;
    PFN_vkDestroyInstance destroy_instance = nullptr;
    PFN_vkEnumeratePhysicalDevices enum_phys_devs = nullptr;
    PFN_vkGetPhysicalDeviceProperties get_phys_props = nullptr;
    PFN_vkGetPhysicalDeviceProperties2 get_phys_props2 = nullptr;
    PFN_vkGetPhysicalDeviceFeatures2 get_phys_feats2 = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties get_phys_mem_props = nullptr;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties get_queue_fam_props = nullptr;
    PFN_vkEnumerateDeviceExtensionProperties enum_dev_exts = nullptr;
    PFN_vkCreateDevice create_device = nullptr;
    PFN_vkGetDeviceProcAddr get_device_proc_addr = nullptr;

    // Device-level
    PFN_vkDestroyDevice destroy_device = nullptr;
    PFN_vkDeviceWaitIdle device_wait_idle = nullptr;
    PFN_vkGetDeviceQueue get_device_queue = nullptr;
    PFN_vkCreateCommandPool create_cmd_pool = nullptr;
    PFN_vkDestroyCommandPool destroy_cmd_pool = nullptr;
    PFN_vkAllocateCommandBuffers alloc_cmd_bufs = nullptr;
    PFN_vkBeginCommandBuffer begin_cmd_buf = nullptr;
    PFN_vkEndCommandBuffer end_cmd_buf = nullptr;
    PFN_vkResetCommandBuffer reset_cmd_buf = nullptr;
    PFN_vkCreateFence create_fence = nullptr;
    PFN_vkDestroyFence destroy_fence = nullptr;
    PFN_vkResetFences reset_fences = nullptr;
    PFN_vkWaitForFences wait_for_fences = nullptr;
    PFN_vkQueueSubmit queue_submit = nullptr;
    PFN_vkCreateBuffer create_buffer = nullptr;
    PFN_vkDestroyBuffer destroy_buffer = nullptr;
    PFN_vkGetBufferMemoryRequirements get_buf_mem_reqs = nullptr;
    PFN_vkAllocateMemory alloc_memory = nullptr;
    PFN_vkFreeMemory free_memory = nullptr;
    PFN_vkBindBufferMemory bind_buf_mem = nullptr;
    PFN_vkMapMemory map_memory = nullptr;
    PFN_vkUnmapMemory unmap_memory = nullptr;
    PFN_vkFlushMappedMemoryRanges flush_mem_ranges = nullptr;
    PFN_vkInvalidateMappedMemoryRanges invalidate_mem_ranges = nullptr;
    PFN_vkCreateShaderModule create_shader = nullptr;
    PFN_vkDestroyShaderModule destroy_shader = nullptr;
    PFN_vkCreateDescriptorSetLayout create_ds_layout = nullptr;
    PFN_vkDestroyDescriptorSetLayout destroy_ds_layout = nullptr;
    PFN_vkCreateDescriptorPool create_desc_pool = nullptr;
    PFN_vkDestroyDescriptorPool destroy_desc_pool = nullptr;
    PFN_vkAllocateDescriptorSets alloc_desc_sets = nullptr;
    PFN_vkUpdateDescriptorSets update_desc_sets = nullptr;
    PFN_vkCreatePipelineLayout create_pipe_layout = nullptr;
    PFN_vkDestroyPipelineLayout destroy_pipe_layout = nullptr;
    PFN_vkCreateComputePipelines create_compute_pipes = nullptr;
    PFN_vkDestroyPipeline destroy_pipeline = nullptr;
    PFN_vkCmdBindPipeline cmd_bind_pipe = nullptr;
    PFN_vkCmdBindDescriptorSets cmd_bind_ds = nullptr;
    PFN_vkCmdPushConstants cmd_push_consts = nullptr;
    PFN_vkCmdDispatch cmd_dispatch = nullptr;
    PFN_vkCmdPipelineBarrier cmd_barrier = nullptr;
    PFN_vkCreateQueryPool create_query_pool = nullptr;
    PFN_vkDestroyQueryPool destroy_query_pool = nullptr;
    PFN_vkCmdResetQueryPool cmd_reset_query_pool = nullptr;
    PFN_vkCmdWriteTimestamp cmd_write_ts = nullptr;
    PFN_vkGetQueryPoolResults get_query_results = nullptr;
};

struct MatmulPushHost {
    uint32_t w_byte_off;
    uint32_t batch_m;
    uint32_t out_dim;
    uint32_t in_dim;
    uint32_t x_elem_off;
    uint32_t y_elem_off;
};

struct QuantExtraPushHost {
    uint32_t w_byte_off;
    uint32_t batch_m;
    uint32_t out_dim;
    uint32_t in_dim;
    uint32_t x_elem_off;
    uint32_t y_elem_off;
    uint32_t w_type;
};
static_assert(sizeof(QuantExtraPushHost) <= kPushConstBytes, "QuantExtraPushHost > 64B");

struct MoePushHost {
    uint32_t mode;
    uint32_t w_byte_off;
    uint32_t exp_stride;
    uint32_t row_stride;
    uint32_t w_type;
    uint32_t batch_m;
    uint32_t dim_a;
    uint32_t dim_b;
    uint32_t top_k;
    uint32_t meta_w_off;
    uint32_t y_elem_off;
    uint32_t src_row_off;
    float    scale;
};
static_assert(sizeof(MoePushHost) <= kPushConstBytes, "MoePushHost > 64B");

struct HcPlePushHost {
    uint32_t op;
    uint32_t batch_m;
    uint32_t hc;
    uint32_t h;
    uint32_t hc_lr;
    uint32_t extra0;
    uint32_t extra1;
    float    scale;
};
static_assert(sizeof(HcPlePushHost) <= kPushConstBytes, "HcPlePushHost > 64B");

struct QsaPushHost {
    uint32_t op;
    uint32_t batch_m;
    uint32_t start_pos;
    uint32_t idx_nh;
    uint32_t idx_dim;
    uint32_t rope_dims;
    uint32_t extra0;
    uint32_t extra1;
    uint32_t sel_off;
    float    theta;
    float    eps;
    uint32_t scaling_type;
    float    scaling_factor;
    uint32_t orig_ctx;
};
static_assert(sizeof(QsaPushHost) <= kPushConstBytes, "QsaPushHost > 64B");

struct QsaGqaPushHost {
    uint32_t batch_m;
    uint32_t start_pos;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t blocks_per_head;
    uint32_t kv_mode;
    uint32_t kpool;
    uint32_t n_top_pool;
    uint32_t sel_off;
    uint32_t out_float_off;
    float    scale;
};
static_assert(sizeof(QsaGqaPushHost) <= kPushConstBytes, "QsaGqaPushHost > 64B");

struct NormPushHost {
    uint32_t batch_m;
    uint32_t dim;
    float eps;
    uint32_t has_bias;
};

struct RopePushHost {
    uint32_t batch_m;
    uint32_t num_heads;
    uint32_t head_dim;
    float rope_theta;
    uint32_t neox_style;
    uint32_t rope_dims;
    uint32_t scaling_type;
    float scaling_factor;
    uint32_t orig_ctx;
};

struct ImRopePushHost {
    uint32_t batch_m;
    uint32_t num_heads;
    uint32_t head_dim;
    uint32_t rope_dims;
    float rope_theta;
    uint32_t has_pos4d;
    uint32_t rope_base;
    int32_t sec0;
    int32_t sec1;
    int32_t sec2;
    int32_t sec3;
    uint32_t scaling_type;
    float scaling_factor;
    uint32_t orig_ctx;
};

struct ShortConvPushHost {
    uint32_t batch_m;
    uint32_t H;
    uint32_t Kc;
    uint32_t pad0;
};

struct ElemPushHost {
    uint32_t n;
    uint32_t mode;
};

struct AttnPushHost {
    uint32_t batch_m;
    uint32_t start_pos;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t blocks_per_head;
    float scale;
    uint32_t kv_mode; // 0: Q8_0, 1: Q4_0, 2: Turbo3, 3: K8V3
};

struct PreprocessPushHost {
    uint32_t src_w, src_h, src_stride, uv_stride;
    uint32_t dst_w, dst_h, format;
    float mean_r, mean_g, mean_b;
    float inv_std_r, inv_std_g, inv_std_b;
};

struct HashPushHost {
    uint32_t target_w, target_h, patch_size, grid_x, grid_y;
};

struct AddPushHost {
    uint32_t total_elems;
    uint32_t src_mod;
    float scale;
};

struct KvWritePushHost {
    uint32_t batch_m;
    uint32_t start_pos;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t blocks_per_head;
    uint32_t kv_mode;
};

struct QuantXPushHost {
    uint32_t batch_m;
    uint32_t in_dim;
    uint32_t x_elem_off;
    uint32_t pad0;
};

struct AddNormPushHost {
    uint32_t batch_m;
    uint32_t dim;
    float eps;
    float scale;
};

struct RopeKvPushHost {
    uint32_t batch_m;
    uint32_t start_pos;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t blocks_per_head;
    float rope_theta;
    uint32_t neox_style;
    uint32_t rope_dims;
    uint32_t scaling_type;
    float scaling_factor;
    uint32_t orig_ctx;
};

struct NormQ8PushHost {
    uint32_t batch_m;
    uint32_t dim;
    float eps;
    float scale;
    uint32_t meta_word_off;
    uint32_t pad0;
};

struct SwigluQ8PushHost {
    uint32_t batch_m;
    uint32_t ffn_dim;
    uint32_t meta_word_off;
    uint32_t pad0;
};

struct TwoZoneWritePushHost {
    uint32_t mode;
    uint32_t batch_m;
    uint32_t start_pos;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t hot_ring_cap;
    uint32_t pinned_fp16_cap;
    uint32_t first_page;
    uint32_t num_pages;
    uint32_t pad0;
};

struct Gqa2ZonePushHost {
    uint32_t batch_m;
    uint32_t start_pos;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t hot_window;
    uint32_t hot_ring_cap;
    uint32_t pinned_fp16_cap;
    uint32_t hot_valid_floor;
    uint32_t hot_max_written_end;
    uint32_t quest_far_page_budget;
    uint32_t out_float_off;
    uint32_t pin_map_word_off;
    float    scale;
};

struct Q35ConvL2PushHost {
    uint32_t batch_m;
    uint32_t conv_ch;
    uint32_t Kc;
    uint32_t Hk;
    uint32_t Hv;
    uint32_t Sk;
    uint32_t Sv;
    uint32_t src_stride;
    float    eps;
};

struct Q35DeltaPushHost {
    uint32_t batch_m;
    uint32_t conv_ch;
    uint32_t Hk;
    uint32_t Hv;
    uint32_t Sk;
    uint32_t Sv;
    uint32_t ab_stride;
    uint32_t alpha_word_off;
    uint32_t core_word_off;
    float    out_scale;
};

struct Q35GatedNormPushHost {
    uint32_t batch_m;
    uint32_t Hv;
    uint32_t Sv;
    uint32_t z_stride;
    uint32_t z_col_off;
    uint32_t use_sigmoid;
    float    eps;
};

struct MulSigInterleavedPushHost {
    uint32_t batch_m;
    uint32_t nh;
    uint32_t hd;
    uint32_t mode;
};

struct SlabSlice {
    uint32_t slab_idx = UINT32_MAX;
    VkDeviceSize offset = 0;
    VkDeviceSize range = 0;
    TensorType type = TensorType::F32;
    bool valid() const noexcept { return slab_idx != UINT32_MAX; }
};

struct OutWeightChunk {
    SlabSlice slice {};
    uint32_t row_start = 0;
    uint32_t row_count = 0;
    VkDescriptorSet ds = VK_NULL_HANDLE;
    VkDescriptorSet ds_dp4a = VK_NULL_HANDLE;
};

struct GraphLayerState {
    uint8_t is_recurrent = 0;
    uint32_t slot = 0;
    float rope_theta = 0.0f;
    SlabSlice attn_norm, wq, wk, wv, bq, bk, bv, q_norm, k_norm, wo, post_attn_norm;
    SlabSlice sc_in_proj, sc_conv, sc_out_proj;
    SlabSlice ssm_qkv, ssm_z, ssm_qkv_gate, ssm_beta, ssm_alpha, ssm_beta_alpha, ssm_dt_a, ssm_conv1d, ssm_norm, ssm_out;
    SlabSlice ffn_norm, w_gate, w_up, w_down, post_ffn_norm;
    // Sparse MoE + Gated Shared Expert
    bool has_moe = false;
    bool moe_merged_gu = false;
    bool moe_has_shared = false;
    uint32_t moe_gate_rel_off = 0, moe_up_rel_off = 0, moe_down_rel_off = 0;
    uint32_t moe_gate_exp_stride = 0, moe_up_exp_stride = 0, moe_down_exp_stride = 0;
    uint32_t moe_gate_row_stride = 0, moe_up_row_stride = 0, moe_down_row_stride = 0;
    TensorType moe_gate_type = TensorType::F32, moe_up_type = TensorType::F32, moe_down_type = TensorType::F32;
    SlabSlice moe_router, moe_gate_exps, moe_up_exps, moe_down_exps;
    SlabSlice moe_sh_gate_inp, moe_sh_gate, moe_sh_up, moe_sh_down;
    // Qwen4 Hyper-Connections, PLE Engram, & QSA Sparse Indexer
    bool hc_attn_merged = false, hc_ffn_merged = false;
    SlabSlice hc_attn_norm, hc_attn_down, hc_attn_up, hc_attn_inj;
    SlabSlice hc_ffn_norm, hc_ffn_down, hc_ffn_up, hc_ffn_inj;
    bool has_ple = false;
    SlabSlice ple_key, ple_value, ple_norm_key, ple_norm_query, ple_norm_conv, ple_conv_f32;
    bool has_qsa = false;
    SlabSlice idx_k_proj, idx_q_proj, idx_k_norm, idx_q_norm;
    VkDeviceSize qsa_raw_off = 0, qsa_raw_range = 0;
    VkDeviceSize qsa_pool_off = 0, qsa_pool_range = 0;
    VkDeviceSize kv_layer_off = 0;
    VkDeviceSize kv_layer_range = 0;
    VkDeviceSize kv_v_layer_off = 0;
    VkDeviceSize kv_v_layer_range = 0;
    VkDeviceSize zone2_layer_off = 0;
    VkDeviceSize zone2_layer_range = 0;
    VkDeviceSize sc_state_off = 0;
    VkDeviceSize sc_state_range = 0;
    VkDeviceSize ssm_state_off = 0;
    VkDeviceSize ssm_state_range = 0;
    bool q35_merged_qkvz = false;
    bool q35_merged_ba = false;
    int32_t lkv_consumer_slot = -1;
    bool lkv_xhdual = false;
    SlabSlice lkv_adapter_blob {};
    VkDeviceSize cons_layer_off = 0;
    VkDeviceSize cons_layer_range = 0;

    VkDescriptorSet ds_attn_norm = VK_NULL_HANDLE;
    VkDescriptorSet ds_lkv_gqa = VK_NULL_HANDLE;
    VkDescriptorSet ds_lkv_store = VK_NULL_HANDLE;
    VkDescriptorSet ds_wq = VK_NULL_HANDLE;
    VkDescriptorSet ds_wk = VK_NULL_HANDLE;
    VkDescriptorSet ds_wv = VK_NULL_HANDLE;
    VkDescriptorSet ds_bq = VK_NULL_HANDLE;
    VkDescriptorSet ds_bk = VK_NULL_HANDLE;
    VkDescriptorSet ds_bv = VK_NULL_HANDLE;
    VkDescriptorSet ds_q_norm = VK_NULL_HANDLE;
    VkDescriptorSet ds_k_norm = VK_NULL_HANDLE;
    VkDescriptorSet ds_rope_q = VK_NULL_HANDLE;
    VkDescriptorSet ds_rope_k = VK_NULL_HANDLE;
    VkDescriptorSet ds_kv_write = VK_NULL_HANDLE;
    VkDescriptorSet ds_rope_k_kv_w = VK_NULL_HANDLE;
    VkDescriptorSet ds_gqa = VK_NULL_HANDLE;
    VkDescriptorSet ds_2zone_store = VK_NULL_HANDLE;
    VkDescriptorSet ds_quest_upd = VK_NULL_HANDLE;
    VkDescriptorSet ds_gqa_2zone = VK_NULL_HANDLE;
    VkDescriptorSet ds_wo = VK_NULL_HANDLE;
    VkDescriptorSet ds_post_attn_norm = VK_NULL_HANDLE;
    VkDescriptorSet ds_sc_in = VK_NULL_HANDLE;
    VkDescriptorSet ds_sc_conv = VK_NULL_HANDLE;
    VkDescriptorSet ds_sc_out = VK_NULL_HANDLE;
    VkDescriptorSet ds_q35_qkv = VK_NULL_HANDLE;
    VkDescriptorSet ds_q35_z = VK_NULL_HANDLE;
    VkDescriptorSet ds_q35_beta = VK_NULL_HANDLE;
    VkDescriptorSet ds_q35_alpha = VK_NULL_HANDLE;
    VkDescriptorSet ds_q35_convl2 = VK_NULL_HANDLE;
    VkDescriptorSet ds_q35_dmulti = VK_NULL_HANDLE;
    VkDescriptorSet ds_q35_gnorm = VK_NULL_HANDLE;
    VkDescriptorSet ds_q35_out = VK_NULL_HANDLE;
    VkDescriptorSet ds_q35_deint_q = VK_NULL_HANDLE;
    VkDescriptorSet ds_q35_mul_sig = VK_NULL_HANDLE;
    VkDescriptorSet ds_res1 = VK_NULL_HANDLE;
    VkDescriptorSet ds_ffn_norm = VK_NULL_HANDLE;
    VkDescriptorSet ds_res1_rms2 = VK_NULL_HANDLE;
    VkDescriptorSet ds_w_gate = VK_NULL_HANDLE;
    VkDescriptorSet ds_w_up = VK_NULL_HANDLE;
    VkDescriptorSet ds_swiglu = VK_NULL_HANDLE;
    VkDescriptorSet ds_w_down = VK_NULL_HANDLE;
    VkDescriptorSet ds_post_ffn_norm = VK_NULL_HANDLE;
    VkDescriptorSet ds_res2 = VK_NULL_HANDLE;
    VkDescriptorSet ds_res2_next_rms = VK_NULL_HANDLE;
    VkDescriptorSet ds_deepstack = VK_NULL_HANDLE;

    bool use_dp4a_qkv = false;
    bool use_dp4a_gu = false;
    bool use_dp4a_down = false;
    VkDescriptorSet ds_attn_norm_q8 = VK_NULL_HANDLE;
    VkDescriptorSet ds_wq_dp4a = VK_NULL_HANDLE;
    VkDescriptorSet ds_wk_dp4a = VK_NULL_HANDLE;
    VkDescriptorSet ds_wv_dp4a = VK_NULL_HANDLE;
    VkDescriptorSet ds_res1_rms2_q8 = VK_NULL_HANDLE;
    VkDescriptorSet ds_w_gate_dp4a = VK_NULL_HANDLE;
    VkDescriptorSet ds_w_up_dp4a = VK_NULL_HANDLE;
    VkDescriptorSet ds_swiglu_q8 = VK_NULL_HANDLE;
    VkDescriptorSet ds_w_down_dp4a = VK_NULL_HANDLE;
    VkDescriptorSet ds_res2_next_rms_q8 = VK_NULL_HANDLE;
    // MoE descriptor sets
    VkDescriptorSet ds_moe_router = VK_NULL_HANDLE;
    VkDescriptorSet ds_moe_topk = VK_NULL_HANDLE;
    VkDescriptorSet ds_moe_gate = VK_NULL_HANDLE;
    VkDescriptorSet ds_moe_up = VK_NULL_HANDLE;
    VkDescriptorSet ds_moe_swiglu = VK_NULL_HANDLE;
    VkDescriptorSet ds_moe_down = VK_NULL_HANDLE;
    VkDescriptorSet ds_moe_sh_ginp = VK_NULL_HANDLE;
    VkDescriptorSet ds_moe_sh_gate = VK_NULL_HANDLE;
    VkDescriptorSet ds_moe_sh_up = VK_NULL_HANDLE;
    VkDescriptorSet ds_moe_sh_swiglu = VK_NULL_HANDLE;
    VkDescriptorSet ds_moe_sh_down = VK_NULL_HANDLE;
    VkDescriptorSet ds_moe_sh_add = VK_NULL_HANDLE;
    // Qwen4 HC / PLE / QSA descriptor sets
    VkDescriptorSet ds_hc_a_norm = VK_NULL_HANDLE, ds_hc_a_down = VK_NULL_HANDLE;
    VkDescriptorSet ds_hc_a_split = VK_NULL_HANDLE, ds_hc_a_inj = VK_NULL_HANDLE;
    VkDescriptorSet ds_hc_a_up = VK_NULL_HANDLE, ds_hc_a_col = VK_NULL_HANDLE;
    VkDescriptorSet ds_hc_a_comb = VK_NULL_HANDLE;
    VkDescriptorSet ds_hc_f_norm = VK_NULL_HANDLE, ds_hc_f_down = VK_NULL_HANDLE;
    VkDescriptorSet ds_hc_f_split = VK_NULL_HANDLE, ds_hc_f_inj = VK_NULL_HANDLE;
    VkDescriptorSet ds_hc_f_up = VK_NULL_HANDLE, ds_hc_f_col = VK_NULL_HANDLE;
    VkDescriptorSet ds_hc_f_comb = VK_NULL_HANDLE;
    VkDescriptorSet ds_ple_k = VK_NULL_HANDLE, ds_ple_v = VK_NULL_HANDLE;
    VkDescriptorSet ds_ple_nk = VK_NULL_HANDLE, ds_ple_nq = VK_NULL_HANDLE;
    VkDescriptorSet ds_ple_gate = VK_NULL_HANDLE, ds_ple_nc = VK_NULL_HANDLE;
    VkDescriptorSet ds_ple_gv_add = VK_NULL_HANDLE, ds_ple_conv = VK_NULL_HANDLE;
    VkDescriptorSet ds_qsa_kproj = VK_NULL_HANDLE, ds_qsa_kstore = VK_NULL_HANDLE;
    VkDescriptorSet ds_qsa_kpool = VK_NULL_HANDLE, ds_qsa_qproj = VK_NULL_HANDLE;
    VkDescriptorSet ds_qsa_qnr = VK_NULL_HANDLE, ds_qsa_topk = VK_NULL_HANDLE;
    VkDescriptorSet ds_qsa_gqa = VK_NULL_HANDLE;
};

struct MappedHostRegion {
    GpuBuffer buf {};
    const uint8_t* aligned_base = nullptr;
    const uint8_t* aligned_end = nullptr;
};

struct FloatGemmPushHost {
    uint32_t w_byte_off;
    uint32_t batch_m;
    uint32_t out_dim;
    uint32_t in_dim;
    uint32_t x_elem_off;
    uint32_t y_elem_off;
    uint32_t b_elem_off;
    uint32_t dtype_mode;
    uint32_t epilogue_mode;
};

struct VitQkvRope2DPushHost {
    uint32_t n_tok;
    uint32_t n_heads;
    uint32_t head_dim;
    uint32_t pos_w;
    uint32_t merge;
    uint32_t use_rope_2d;
};

struct VitAttnPushHost {
    uint32_t n_tok;
    uint32_t n_heads;
    uint32_t head_dim;
    float    scale;
};

struct VitSpatialWinPushHost {
    uint32_t op;
    uint32_t n_items;
    uint32_t vh_or_nh;
    uint32_t pos_w_or_hd;
    uint32_t scale_or_bits;
};

struct ArgmaxPushHost {
    uint32_t stage;
    uint32_t n_elems;
    uint32_t n_groups;
    uint32_t out_slot;
    float    logit_scale;
    float    softcap;
};

struct LastKvStorePushHost {
    uint32_t batch_m;
    uint32_t start_pos;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t sink_tokens;
    uint32_t cons_ring_cap;
    uint32_t pin_stride_cap;
    uint32_t max_seq_len;
};

struct LastKvGqaPushHost {
    uint32_t batch_m;
    uint32_t start_pos;
    uint32_t cons_valid_floor;
    uint32_t cons_max_written_end;
    uint32_t chunk_size;
    uint32_t sink_tokens;
    uint32_t cons_ring_cap;
    uint32_t cons_pin_stride_cap;
    uint32_t pinned_len;
    uint32_t max_seq_len;
    uint32_t hot_window;
    uint32_t hot_ring_cap;
    uint32_t hot_pin_cap;
    uint32_t hot_valid_floor;
    uint32_t hot_max_written_end;
    float    scale;
};
static_assert(sizeof(LastKvGqaPushHost) <= kPushConstBytes, "LastKvGqaPushHost exceeds 64B push constant budget");

struct VitBoundWeight {
    VkBuffer     buf       = VK_NULL_HANDLE;
    VkDeviceSize bind_off  = 0;
    VkDeviceSize range     = 0;
    uint32_t     inner_off = 0;
    TensorType   type      = TensorType::F32;
    bool         valid     = false;
};

struct VitLinearOp {
    VitBoundWeight  w {};
    VitBoundWeight  b {};
    uint32_t        out_dim = 0;
    uint32_t        in_dim  = 0;
    VkDescriptorSet ds_main = VK_NULL_HANDLE;
    VkDescriptorSet ds_bias = VK_NULL_HANDLE;
    VkDescriptorSet ds_gelu = VK_NULL_HANDLE;
    VkDescriptorSet ds_res  = VK_NULL_HANDLE;
};

struct VitLayerGraphState {
    bool            has_wqkv   = false;
    bool            has_ds     = false;
    uint32_t        ds_fc1_dim = 0;
    VitBoundWeight  ln1_w {}, ln1_b {}, ln2_w {}, ln2_b {};
    VitBoundWeight  ds_norm_w {}, ds_norm_b {};
    VitLinearOp     wqkv {}, wq {}, wk {}, wv {}, wo {}, fc1 {}, fc2 {};
    VitLinearOp     ds_fc1 {}, ds_fc2 {};
    VkDescriptorSet ds_ln1       = VK_NULL_HANDLE;
    VkDescriptorSet ds_qkv_split = VK_NULL_HANDLE;
    VkDescriptorSet ds_attn      = VK_NULL_HANDLE;
    VkDescriptorSet ds_ln2       = VK_NULL_HANDLE;
    VkDescriptorSet ds_merger_ln = VK_NULL_HANDLE;
};

struct VitGraphSlot {
    bool                            valid            = false;
    uint64_t                        last_touch       = 0;
    const void*                     first_ln1_ptr    = nullptr;
    const void*                     post_ln_ptr      = nullptr;
    const void*                     patch_w_ptr      = nullptr;
    const void*                     proj_w_ptr       = nullptr;
    uint32_t                        n_layers         = 0;
    uint32_t                        vh               = 0;
    uint32_t                        vff              = 0;
    uint32_t                        nh               = 0;
    uint32_t                        n_ds             = 0;
    uint32_t                        n_ds_actual      = 0;
    uint32_t                        llm_h            = 0;
    uint32_t                        max_ds_fc1_dim   = 0;
    uint32_t                        cap_n_tok        = 0;
    bool                            has_fused_qkv    = false;
    bool                            has_quant_linear = false;
    bool                            has_patch        = false;
    bool                            has_patch_w1     = false;
    bool                            has_pos_embd     = false;
    uint32_t                        patch_in_dim     = 0;
    uint32_t                        patch_reorder    = 1;
    bool                            has_win_merger   = false;
    uint32_t                        win_after_layer  = 0;
    uint32_t                        wm_ds_ffn_dim    = 0;
    bool                            has_proj         = false;
    bool                            proj_is_linear   = false;
    bool                            proj_pre_merged  = false;
    bool                            proj_gelu_erf    = false;
    uint32_t                        proj_merge       = 0;
    uint32_t                        proj_up_dim      = 0;
    std::vector<GpuBuffer>          weight_slabs;
    std::vector<VitLayerGraphState> layers;
    VitLinearOp                     patch_w {}, patch_w1 {};
    VkDescriptorSet                 ds_patch_perm    = VK_NULL_HANDLE;
    VitBoundWeight                  wm_ln1_w {}, wm_ln1_b {}, wm_ds_ln_w {}, wm_ds_ln_b {};
    VitLinearOp                     wm_wq {}, wm_wk {}, wm_wv {}, wm_wo {}, wm_ds_up {}, wm_ds_down {};
    VkDescriptorSet                 ds_win_perm      = VK_NULL_HANDLE;
    VkDescriptorSet                 ds_win_ln1       = VK_NULL_HANDLE;
    VkDescriptorSet                 ds_win_attn      = VK_NULL_HANDLE;
    VkDescriptorSet                 ds_win_mean      = VK_NULL_HANDLE;
    VkDescriptorSet                 ds_win_dsln      = VK_NULL_HANDLE;
    VitBoundWeight                  post_ln_w {}, post_ln_b {};
    VkDescriptorSet                 ds_post_ln       = VK_NULL_HANDLE;
    VitBoundWeight                  proj_ln_w {}, proj_ln_b {};
    VitLinearOp                     proj_lin {}, proj_up {}, proj_down {};
    VkDescriptorSet                 ds_proj_perm     = VK_NULL_HANDLE;
    VkDescriptorSet                 ds_proj_ln       = VK_NULL_HANDLE;
    VkDescriptorPool                desc_pool        = VK_NULL_HANDLE;
    GpuBuffer                       act_buf {};
    VkDeviceSize                    off_x = 0, off_norm = 0, off_q = 0, off_k = 0, off_v = 0;
    VkDeviceSize                    off_work = 0, off_tmp = 0, off_ds = 0, off_proj = 0;
    VkDeviceSize                    tok_bytes = 0, work_bytes = 0, tmp_bytes = 0, ds_one_bytes = 0, proj_bytes = 0;
};

} // namespace

// Zero-hard-dependency dynamic Khronos Vulkan 1.1+ Compute Backend for Android (Adreno + Mali) & Linux.
// - Loads libvulkan.so via dlopen at runtime (0 bytes of linked Vulkan SDK).
// - Executes pure Vulkan 1.0/1.1 subgroup-agnostic SPIR-V compute shaders (~64 KB embedded).
// - Pre-allocates persistent coherent unified-memory I/O buffers for 0 decode-loop heap allocs.
// - Runs a mini Q4_0 self-test at init and falls back cleanly to Arm64 NEON on broken drivers,
//   VK_ERROR_DEVICE_LOST, or backgrounded app states.
