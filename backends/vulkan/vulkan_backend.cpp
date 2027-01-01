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

namespace {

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
    uint32_t kv_is_q4;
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
    uint32_t pad0;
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
    SlabSlice ffn_norm, w_gate, w_up, w_down, post_ffn_norm;
    VkDeviceSize kv_layer_off = 0;
    VkDeviceSize kv_layer_range = 0;
    VkDeviceSize sc_state_off = 0;
    VkDeviceSize sc_state_range = 0;

    VkDescriptorSet ds_attn_norm = VK_NULL_HANDLE;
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
    VkDescriptorSet ds_wo = VK_NULL_HANDLE;
    VkDescriptorSet ds_post_attn_norm = VK_NULL_HANDLE;
    VkDescriptorSet ds_sc_in = VK_NULL_HANDLE;
    VkDescriptorSet ds_sc_conv = VK_NULL_HANDLE;
    VkDescriptorSet ds_sc_out = VK_NULL_HANDLE;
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
};

} // namespace

// Zero-hard-dependency dynamic Khronos Vulkan 1.1+ Compute Backend for Android (Adreno + Mali) & Linux.
// - Loads libvulkan.so via dlopen at runtime (0 bytes of linked Vulkan SDK).
// - Executes pure Vulkan 1.0/1.1 subgroup-agnostic SPIR-V compute shaders (~64 KB embedded).
// - Pre-allocates persistent coherent unified-memory I/O buffers for 0 decode-loop heap allocs.
// - Runs a mini Q4_0 self-test at init and falls back cleanly to Arm64 NEON on broken drivers,
//   VK_ERROR_DEVICE_LOST, or backgrounded app states.
class VulkanDynamicBackend final : public ComputeBackend {
public:
    explicit VulkanDynamicBackend(ComputeBackend* cpu_fallback)
        : fallback_(cpu_fallback),
          owned_fallback_(cpu_fallback ? nullptr : create_kleidiai_cpu_backend(0)),
          hybrid_dispatch_(cpu_fallback != nullptr) {
        if (!fallback_) fallback_ = owned_fallback_.get();
        std::snprintf(display_name_, sizeof(display_name_), "Khronos-Vulkan1.1");
    }

    ~VulkanDynamicBackend() override {
        cleanup();
    }

    bool probe_and_init() {
        const char* candidates[] = {"libvulkan.so", "libvulkan.so.1"};
        for (const char* soname : candidates) {
            vk_lib_ = ::dlopen(soname, RTLD_NOW | RTLD_LOCAL);
            if (vk_lib_) break;
        }
        if (!vk_lib_) return false;

        fn_.get_instance_proc_addr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
            ::dlsym(vk_lib_, "vkGetInstanceProcAddr"));
        if (!fn_.get_instance_proc_addr) return false;

        fn_.enum_instance_version = reinterpret_cast<PFN_vkEnumerateInstanceVersion>(
            fn_.get_instance_proc_addr(VK_NULL_HANDLE, "vkEnumerateInstanceVersion"));
        fn_.create_instance = reinterpret_cast<PFN_vkCreateInstance>(
            fn_.get_instance_proc_addr(VK_NULL_HANDLE, "vkCreateInstance"));
        if (!fn_.create_instance) return false;

        uint32_t loader_api = VK_API_VERSION_1_0;
        if (fn_.enum_instance_version) {
            uint32_t ver = 0;
            if (fn_.enum_instance_version(&ver) == VK_SUCCESS) {
                if (ver >= VK_API_VERSION_1_2) loader_api = VK_API_VERSION_1_2;
                else if (ver >= VK_API_VERSION_1_1) loader_api = VK_API_VERSION_1_1;
            }
        }

        VkApplicationInfo app {};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.pApplicationName = "PocketRT";
        app.applicationVersion = VK_MAKE_VERSION(0, 1, 0);
        app.pEngineName = "PocketRT";
        app.engineVersion = VK_MAKE_VERSION(0, 1, 0);
        app.apiVersion = loader_api;

        VkInstanceCreateInfo ci {};
        ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ci.pApplicationInfo = &app;

        if (fn_.create_instance(&ci, nullptr, &instance_) != VK_SUCCESS || instance_ == VK_NULL_HANDLE) {
            instance_ = VK_NULL_HANDLE;
            return false;
        }

        auto load_inst = [&](auto& ptr, const char* sym) {
            ptr = reinterpret_cast<std::remove_reference_t<decltype(ptr)>>(
                fn_.get_instance_proc_addr(instance_, sym));
            return ptr != nullptr;
        };

        if (!load_inst(fn_.destroy_instance, "vkDestroyInstance") ||
            !load_inst(fn_.enum_phys_devs, "vkEnumeratePhysicalDevices") ||
            !load_inst(fn_.get_phys_props, "vkGetPhysicalDeviceProperties") ||
            !load_inst(fn_.get_phys_mem_props, "vkGetPhysicalDeviceMemoryProperties") ||
            !load_inst(fn_.get_queue_fam_props, "vkGetPhysicalDeviceQueueFamilyProperties") ||
            !load_inst(fn_.enum_dev_exts, "vkEnumerateDeviceExtensionProperties") ||
            !load_inst(fn_.create_device, "vkCreateDevice") ||
            !load_inst(fn_.get_device_proc_addr, "vkGetDeviceProcAddr")) {
            return false;
        }
        load_inst(fn_.get_phys_props2, "vkGetPhysicalDeviceProperties2");
        load_inst(fn_.get_phys_feats2, "vkGetPhysicalDeviceFeatures2");

        if (!select_physical_device()) return false;
        if (!create_logical_device()) return false;
        if (!create_resources_and_pipelines()) return false;
        if (!run_startup_self_test()) return false;

        return true;
    }

    prt_backend_type_t type() const noexcept override { return PRT_BACKEND_VULKAN; }
    const char* name() const noexcept override { return display_name_; }
    bool supports_zero_copy_weights() const noexcept override { return mmap_weight_buf_.buf != VK_NULL_HANDLE; }

    void set_app_foreground(bool fg) noexcept override {
        is_foreground_.store(fg, std::memory_order_relaxed);
    }

    void register_mmap_weights(const void* base_ptr, size_t byte_len) override {
        if (!base_ptr || byte_len == 0 || !has_ext_host_mem_ || device_lost_.load(std::memory_order_relaxed)) {
            return;
        }
        const long sys_page = ::sysconf(_SC_PAGESIZE);
        const VkDeviceSize page_sz = sys_page > 0 ? static_cast<VkDeviceSize>(sys_page) : 4096;
        const VkDeviceSize import_align = std::max<VkDeviceSize>(host_import_align_, page_sz);
        // Only import zero-copy if alignment <= OS page size so rounding never reads past mmap end.
        if (host_import_align_ > page_sz || import_align == 0) return;

        const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(base_ptr);
        const uintptr_t aligned_addr = raw_addr & ~(static_cast<uintptr_t>(import_align - 1));
        const size_t prefix = static_cast<size_t>(raw_addr - aligned_addr);
        const VkDeviceSize aligned_len =
            (static_cast<VkDeviceSize>(byte_len) + prefix + import_align - 1) & ~(import_align - 1);

        std::lock_guard<std::mutex> lk(gpu_mu_);
        destroy_buffer(mmap_weight_buf_);
        mmap_aligned_base_ = nullptr;
        mmap_aligned_end_ = nullptr;

        VkExternalMemoryBufferCreateInfo ext_buf_ci {};
        ext_buf_ci.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
        ext_buf_ci.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;

        VkBufferCreateInfo bci {};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.pNext = &ext_buf_ci;
        bci.size = aligned_len;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        if (fn_.create_buffer(device_, &bci, nullptr, &mmap_weight_buf_.buf) != VK_SUCCESS) {
            mmap_weight_buf_.buf = VK_NULL_HANDLE;
            return;
        }

        VkMemoryRequirements mr {};
        fn_.get_buf_mem_reqs(device_, mmap_weight_buf_.buf, &mr);

        uint32_t mem_idx = find_memory_type(
            mr.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (mem_idx == UINT32_MAX) {
            destroy_buffer(mmap_weight_buf_);
            return;
        }

        VkImportMemoryHostPointerInfoEXT imp {};
        imp.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT;
        imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
        imp.pHostPointer = reinterpret_cast<void*>(aligned_addr);

        VkMemoryAllocateInfo mai {};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.pNext = &imp;
        mai.allocationSize = std::max(mr.size, aligned_len);
        mai.memoryTypeIndex = mem_idx;

        if (fn_.alloc_memory(device_, &mai, nullptr, &mmap_weight_buf_.mem) != VK_SUCCESS ||
            fn_.bind_buf_mem(device_, mmap_weight_buf_.buf, mmap_weight_buf_.mem, 0) != VK_SUCCESS) {
            destroy_buffer(mmap_weight_buf_);
            return;
        }

        mmap_weight_buf_.size = aligned_len;
        mmap_weight_buf_.imported_host = true;
        mmap_aligned_base_ = reinterpret_cast<const uint8_t*>(aligned_addr);
        mmap_aligned_end_ = mmap_aligned_base_ + aligned_len;
    }

    void matvec(
        TensorType w_type,
        const void* w_data,
        const float* x,
        float* y,
        uint32_t out_dim,
        uint32_t in_dim,
        StaticArena& scratch
    ) override {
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
        fallback_->matvec_pair(w_type, w_a, w_b, x, y_a, y_b, out_a, out_b, in_dim, scratch);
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
        if (!gpu_usable() || out_dim == 0 || in_dim == 0 || batch_m == 0) {
            fallback_->matmul(w_type, w_data, x, y, batch_m, out_dim, in_dim, scratch);
            return;
        }

        // In hybrid production mode, skip standalone per-op CPU<->GPU sync round-trips unless zero-copy
        // VK_EXT_external_memory_host mmap weights are active (whole-model GPU graph handles fused inference!).
        if (hybrid_dispatch_) {
            const size_t work_elements = static_cast<size_t>(batch_m) * out_dim * in_dim;
            constexpr size_t kHybridGpuMinWorkElements = 33554432ULL;
            if (mmap_weight_buf_.buf == VK_NULL_HANDLE || work_elements < kHybridGpuMinWorkElements) {
                fallback_->matmul(w_type, w_data, x, y, batch_m, out_dim, in_dim, scratch);
                return;
            }
        }

        const auto* w_u8 = static_cast<const uint8_t*>(w_data);
        const VkDeviceSize w_bytes = static_cast<VkDeviceSize>(out_dim) * tensor_row_bytes(w_type, in_dim);
        const VkDeviceSize x_bytes = static_cast<VkDeviceSize>(batch_m) * in_dim * sizeof(float);
        const VkDeviceSize y_bytes = static_cast<VkDeviceSize>(batch_m) * out_dim * sizeof(float);

        std::lock_guard<std::mutex> lk(gpu_mu_);
        if (!ensure_compute_pipelines_locked() ||
            device_lost_.load(std::memory_order_relaxed) || x_bytes > in_buf_.size || y_bytes > out_buf_.size) {
            fallback_->matmul(w_type, w_data, x, y, batch_m, out_dim, in_dim, scratch);
            return;
        }

        VkPipeline pipe = select_matmul_pipeline(w_type, in_dim, w_byte_off_hint(w_data));
        if (pipe == VK_NULL_HANDLE) {
            fallback_->matmul(w_type, w_data, x, y, batch_m, out_dim, in_dim, scratch);
            return;
        }

        VkBuffer w_buf = VK_NULL_HANDLE;
        VkDeviceSize bind_off = 0;
        VkDeviceSize bind_range = 0;
        uint32_t w_byte_off = 0;

        if (!resolve_weight_binding(w_u8, w_bytes, w_buf, bind_off, bind_range, w_byte_off)) {
            fallback_->matmul(w_type, w_data, x, y, batch_m, out_dim, in_dim, scratch);
            return;
        }

        uint32_t rows_per_wg = 4u;
        uint32_t gy = batch_m;
        const bool aligned_w = (w_byte_off & 3u) == 0u;
        const bool use_dp4a = (batch_m < 3u && has_int_dot_prod_ && pipe_quant_x_q8_ != VK_NULL_HANDLE &&
                               aligned_w && (in_dim & 63u) == 0u &&
                               ((w_type == TensorType::Q4_0 && pipe_q4_0_dp4a_ != VK_NULL_HANDLE) ||
                                (w_type == TensorType::Q8_0 && pipe_q8_0_dp4a_ != VK_NULL_HANDLE)));
        const VkDeviceSize xq_bytes = static_cast<VkDeviceSize>(batch_m) * in_dim;
        const VkDeviceSize xm_bytes = static_cast<VkDeviceSize>(batch_m) * (in_dim >> 5) * sizeof(float) * 2u;

        if (use_dp4a && xq_bytes <= xq_buf_.size && xm_bytes <= xm_buf_.size) {
            pipe = (w_type == TensorType::Q4_0) ? pipe_q4_0_dp4a_ : pipe_q8_0_dp4a_;
            rows_per_wg = 8u;
            const uint32_t gx = (out_dim + rows_per_wg - 1u) / rows_per_wg;
            const uint32_t qgx = ((in_dim >> 5) + 63u) / 64u;
            if (gx > max_wg_count_[0] || gy > max_wg_count_[1] || qgx > max_wg_count_[0]) {
                fallback_->matmul(w_type, w_data, x, y, batch_m, out_dim, in_dim, scratch);
                return;
            }
            std::memcpy(in_buf_.mapped, x, static_cast<size_t>(x_bytes));
            flush_buffer(in_buf_, 0, x_bytes);

            update_desc_set(1,
                in_buf_.buf, 0, align4_up(x_bytes),
                xq_buf_.buf, 0, align4_up(xq_bytes),
                xm_buf_.buf, 0, align4_up(xm_bytes),
                dummy_buf_.buf, 0, dummy_buf_.size);
            update_desc_set(0,
                w_buf, bind_off, bind_range,
                xq_buf_.buf, 0, align4_up(xq_bytes),
                out_buf_.buf, 0, align4_up(y_bytes),
                xm_buf_.buf, 0, align4_up(xm_bytes));

            QuantXPushHost qpc {batch_m, in_dim, 0u, 0u};
            MatmulPushHost pc {w_byte_off, batch_m, out_dim, in_dim, 0u, 0u};
            fn_.reset_cmd_buf(cmd_buf_, 0);
            VkCommandBufferBeginInfo bi {};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            bool ok = (fn_.begin_cmd_buf(cmd_buf_, &bi) == VK_SUCCESS);
            if (ok) {
                fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_quant_x_q8_);
                fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &desc_sets_[1], 0, nullptr);
                fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(qpc), &qpc);
                fn_.cmd_dispatch(cmd_buf_, qgx, batch_m, 1);

                VkMemoryBarrier bar {VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                     VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT};
                fn_.cmd_barrier(cmd_buf_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                0, 1, &bar, 0, nullptr, 0, nullptr);

                fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
                fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &desc_sets_[0], 0, nullptr);
                fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                fn_.cmd_dispatch(cmd_buf_, gx, gy, 1);
                emit_host_read_barrier();
                ok = (fn_.end_cmd_buf(cmd_buf_) == VK_SUCCESS) && submit_and_wait();
            }
            if (!ok) {
                fallback_->matmul(w_type, w_data, x, y, batch_m, out_dim, in_dim, scratch);
                return;
            }
            invalidate_buffer(out_buf_, 0, y_bytes);
            std::memcpy(y, out_buf_.mapped, static_cast<size_t>(y_bytes));
            return;
        }

        if (batch_m >= 3u && subgroup_size_ >= 32u && aligned_w &&
            w_type == TensorType::Q4_0 && pipe_q4_0_gemm_sg_ != VK_NULL_HANDLE && (in_dim & 63u) == 0u) {
            pipe = pipe_q4_0_gemm_sg_;
            rows_per_wg = 8u;
            gy = (batch_m + 3u) / 4u;
        } else if (batch_m >= 3u && subgroup_size_ >= 32u && aligned_w &&
                   w_type == TensorType::Q8_0 && pipe_q8_0_gemm_sg_ != VK_NULL_HANDLE && (in_dim & 63u) == 0u) {
            pipe = pipe_q8_0_gemm_sg_;
            rows_per_wg = 8u;
            gy = (batch_m + 3u) / 4u;
        } else if (batch_m >= 3u && subgroup_size_ >= 32u && aligned_w &&
                   w_type == TensorType::Q4_K && pipe_q4_k_gemm_sg_ != VK_NULL_HANDLE && (in_dim % 256u) == 0u) {
            pipe = pipe_q4_k_gemm_sg_;
            rows_per_wg = 8u;
            gy = (batch_m + 3u) / 4u;
        } else {
            // In standalone Oracle mode (!hybrid_dispatch_), use exact FP32-activation pipelines so max_err < 1e-4.
            choose_matmul_pipe_and_rows(w_type, in_dim, w_byte_off, 0u, /*allow_fp16=*/hybrid_dispatch_, pipe, rows_per_wg);
        }
        if (pipe == VK_NULL_HANDLE) {
            fallback_->matmul(w_type, w_data, x, y, batch_m, out_dim, in_dim, scratch);
            return;
        }
        const uint32_t gx = (out_dim + rows_per_wg - 1u) / rows_per_wg;
        if (gx > max_wg_count_[0] || gy > max_wg_count_[1]) {
            fallback_->matmul(w_type, w_data, x, y, batch_m, out_dim, in_dim, scratch);
            return;
        }

        std::memcpy(in_buf_.mapped, x, static_cast<size_t>(x_bytes));
        flush_buffer(in_buf_, 0, x_bytes);

        MatmulPushHost pc {w_byte_off, batch_m, out_dim, in_dim, 0u, 0u};
        update_desc_set(0,
            w_buf, bind_off, bind_range,
            in_buf_.buf, 0, align4_up(x_bytes),
            out_buf_.buf, 0, align4_up(y_bytes),
            dummy_buf_.buf, 0, dummy_buf_.size);

        if (!submit_single(pipe, 0, &pc, sizeof(pc), gx, gy, 1)) {
            fallback_->matmul(w_type, w_data, x, y, batch_m, out_dim, in_dim, scratch);
            return;
        }

        invalidate_buffer(out_buf_, 0, y_bytes);
        std::memcpy(y, out_buf_.mapped, static_cast<size_t>(y_bytes));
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
        if (!gpu_usable() || pipe_q4_0_ == VK_NULL_HANDLE || (in_dim % 32u != 0u) || out_dim == 0) {
            auto t0 = std::chrono::steady_clock::now();
            ComputeBackend::benchmark_pipelined_q4_0_gemv(
                w_data, x, y, out_dim, in_dim, layers_per_step, steps, scratch, out_pure_device_ms_per_op);
            double total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return total_ms / std::max(1u, layers_per_step * steps);
        }

        std::lock_guard<std::mutex> lk(gpu_mu_);
        ensure_compute_pipelines_locked();
        const VkDeviceSize w_bytes = static_cast<VkDeviceSize>(out_dim) * tensor_row_bytes(TensorType::Q4_0, in_dim);
        const VkDeviceSize x_bytes = static_cast<VkDeviceSize>(in_dim) * sizeof(float);
        const VkDeviceSize y_bytes = static_cast<VkDeviceSize>(out_dim) * sizeof(float);

        VkBuffer w_buf = VK_NULL_HANDLE;
        VkDeviceSize bind_off = 0, bind_range = 0;
        uint32_t w_byte_off = 0;
        if (x_bytes > in_buf_.size || y_bytes > out_buf_.size ||
            !resolve_weight_binding(static_cast<const uint8_t*>(w_data), w_bytes, w_buf, bind_off, bind_range, w_byte_off)) {
            auto t0 = std::chrono::steady_clock::now();
            ComputeBackend::benchmark_pipelined_q4_0_gemv(
                w_data, x, y, out_dim, in_dim, layers_per_step, steps, scratch, out_pure_device_ms_per_op);
            double total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return total_ms / std::max(1u, layers_per_step * steps);
        }

        std::memcpy(in_buf_.mapped, x, static_cast<size_t>(x_bytes));
        flush_buffer(in_buf_, 0, x_bytes);

        uint32_t rows_per_wg = 8u;
        const bool use_dp4a = (has_int_dot_prod_ && pipe_quant_x_q8_ != VK_NULL_HANDLE &&
                               pipe_q4_0_dp4a_ != VK_NULL_HANDLE &&
                               (in_dim & 63u) == 0u && (w_byte_off & 3u) == 0u);
        const VkDeviceSize xq_bytes = static_cast<VkDeviceSize>(in_dim);
        const VkDeviceSize xm_bytes = static_cast<VkDeviceSize>(in_dim >> 5) * sizeof(float) * 2u;
        const bool dp4a_active = use_dp4a && xq_bytes <= xq_buf_.size && xm_bytes <= xm_buf_.size;

        VkPipeline q4_pipe = pipe_q4_0_;
        if (dp4a_active) {
            q4_pipe = pipe_q4_0_dp4a_;
            rows_per_wg = 8u;
            update_desc_set(1,
                in_buf_.buf, 0, align4_up(x_bytes),
                xq_buf_.buf, 0, align4_up(xq_bytes),
                xm_buf_.buf, 0, align4_up(xm_bytes),
                dummy_buf_.buf, 0, dummy_buf_.size);
            update_desc_set(0,
                w_buf, bind_off, bind_range,
                xq_buf_.buf, 0, align4_up(xq_bytes),
                out_buf_.buf, 0, align4_up(y_bytes),
                xm_buf_.buf, 0, align4_up(xm_bytes));
        } else {
            update_desc_set(0,
                w_buf, bind_off, bind_range,
                in_buf_.buf, 0, align4_up(x_bytes),
                out_buf_.buf, 0, align4_up(y_bytes),
                dummy_buf_.buf, 0, dummy_buf_.size);
            choose_matmul_pipe_and_rows(TensorType::Q4_0, in_dim, w_byte_off, 0u, /*allow_fp16=*/true, q4_pipe, rows_per_wg);
        }
        const uint32_t gx = (out_dim + rows_per_wg - 1u) / rows_per_wg;
        MatmulPushHost pc {w_byte_off, 1u, out_dim, in_dim, 0u, 0u};
        QuantXPushHost qpc {1u, in_dim, 0u, 0u};
        const uint32_t qgx = ((in_dim >> 5) + 63u) / 64u;

        const bool use_ts = (query_pool_ != VK_NULL_HANDLE && timestamp_period_ns_ > 0.0f);
        auto run_step = [&](double& out_gpu_ms) -> bool {
            fn_.reset_cmd_buf(cmd_buf_, 0);
            VkCommandBufferBeginInfo bi {};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            if (fn_.begin_cmd_buf(cmd_buf_, &bi) != VK_SUCCESS) return false;

            if (use_ts) fn_.cmd_reset_query_pool(cmd_buf_, query_pool_, 0, 2);
            if (dp4a_active) {
                fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_quant_x_q8_);
                fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &desc_sets_[1], 0, nullptr);
                fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(qpc), &qpc);
                fn_.cmd_dispatch(cmd_buf_, qgx, 1, 1);
                VkMemoryBarrier bar {VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                     VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT};
                fn_.cmd_barrier(cmd_buf_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                0, 1, &bar, 0, nullptr, 0, nullptr);
            }
            fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, q4_pipe);
            fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &desc_sets_[0], 0, nullptr);
            fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            if (use_ts) fn_.cmd_write_ts(cmd_buf_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, query_pool_, 0);

            for (uint32_t l = 0; l < layers_per_step; ++l) {
                fn_.cmd_dispatch(cmd_buf_, gx, 1, 1);
            }
            if (use_ts) fn_.cmd_write_ts(cmd_buf_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, query_pool_, 1);
            emit_host_read_barrier();
            if (fn_.end_cmd_buf(cmd_buf_) != VK_SUCCESS) return false;

            if (!submit_and_wait()) return false;
            out_gpu_ms = 0.0;
            if (use_ts) {
                uint64_t ts[2] = {0, 0};
                if (fn_.get_query_results(device_, query_pool_, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                                          VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS &&
                    ts[1] > ts[0]) {
                    out_gpu_ms = static_cast<double>(ts[1] - ts[0]) * static_cast<double>(timestamp_period_ns_) * 1e-6;
                }
            }
            return true;
        };

        double dummy_ms = 0.0;
        // Brief GPU clock warmup on multi-dispatch pipelines so mobile KGSL/Mali DVFS reflects sustained speed.
        const int warm_iters = (layers_per_step >= 8u) ? 6 : 2;
        for (int w = 0; w < warm_iters; ++w) {
            if (!run_step(dummy_ms)) break;
        }

        double gpu_hw_ms_total = 0.0;
        auto t0 = std::chrono::steady_clock::now();
        for (uint32_t s = 0; s < steps; ++s) {
            double step_gpu_ms = 0.0;
            if (!run_step(step_gpu_ms)) {
                auto tf = std::chrono::steady_clock::now();
                ComputeBackend::benchmark_pipelined_q4_0_gemv(
                    w_data, x, y, out_dim, in_dim, layers_per_step, steps, scratch, out_pure_device_ms_per_op);
                double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tf).count();
                return ms / std::max(1u, layers_per_step * steps);
            }
            gpu_hw_ms_total += step_gpu_ms;
        }
        double wall_ms_total = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        invalidate_buffer(out_buf_, 0, y_bytes);
        std::memcpy(y, out_buf_.mapped, static_cast<size_t>(y_bytes));

        const double total_ops = static_cast<double>(std::max(1u, layers_per_step * steps));
        if (out_pure_device_ms_per_op) {
            *out_pure_device_ms_per_op = (gpu_hw_ms_total > 0.0) ? (gpu_hw_ms_total / total_ops) : (wall_ms_total / total_ops);
        }
        return wall_ms_total / total_ops;
    }

    void rmsnorm(const float* x, const float* weight, float* y, uint32_t batch_m, uint32_t dim, float eps) override {
        const VkDeviceSize xy_bytes = static_cast<VkDeviceSize>(batch_m) * dim * sizeof(float);
        const VkDeviceSize w_bytes = static_cast<VkDeviceSize>(dim) * sizeof(float);
        if (hybrid_dispatch_ || !gpu_usable() || pipe_rmsnorm_ == VK_NULL_HANDLE || batch_m == 0 || dim == 0) {
            fallback_->rmsnorm(x, weight, y, batch_m, dim, eps);
            return;
        }
        std::lock_guard<std::mutex> lk(gpu_mu_);
        if (xy_bytes > in_buf_.size || w_bytes > in2_buf_.size || xy_bytes > out_buf_.size || batch_m > max_wg_count_[0]) {
            fallback_->rmsnorm(x, weight, y, batch_m, dim, eps);
            return;
        }
        std::memcpy(in_buf_.mapped, x, static_cast<size_t>(xy_bytes));
        std::memcpy(in2_buf_.mapped, weight, static_cast<size_t>(w_bytes));
        flush_buffer(in_buf_, 0, xy_bytes);
        flush_buffer(in2_buf_, 0, w_bytes);
        update_desc_set(0,
            in_buf_.buf, 0, align4_up(xy_bytes),
            in2_buf_.buf, 0, align4_up(w_bytes),
            dummy_buf_.buf, 0, dummy_buf_.size,
            out_buf_.buf, 0, align4_up(xy_bytes));
        NormPushHost pc {batch_m, dim, eps, 0u};
        VkPipeline rms_pipe = (pipe_rmsnorm_sg_ != VK_NULL_HANDLE) ? pipe_rmsnorm_sg_ : pipe_rmsnorm_;
        if (!submit_single(rms_pipe, 0, &pc, sizeof(pc), batch_m, 1, 1)) {
            fallback_->rmsnorm(x, weight, y, batch_m, dim, eps);
            return;
        }
        invalidate_buffer(out_buf_, 0, xy_bytes);
        std::memcpy(y, out_buf_.mapped, static_cast<size_t>(xy_bytes));
    }

    void layernorm(const float* x, const float* weight, const float* bias, float* y, uint32_t batch_m, uint32_t dim, float eps) override {
        const VkDeviceSize xy_bytes = static_cast<VkDeviceSize>(batch_m) * dim * sizeof(float);
        const VkDeviceSize w_bytes = static_cast<VkDeviceSize>(dim) * sizeof(float);
        if (hybrid_dispatch_ || !gpu_usable() || pipe_layernorm_ == VK_NULL_HANDLE || batch_m == 0 || dim == 0) {
            fallback_->layernorm(x, weight, bias, y, batch_m, dim, eps);
            return;
        }
        std::lock_guard<std::mutex> lk(gpu_mu_);
        if (xy_bytes > in_buf_.size || w_bytes > in2_buf_.size || w_bytes > aux_buf_.size ||
            xy_bytes > out_buf_.size || batch_m > max_wg_count_[0]) {
            fallback_->layernorm(x, weight, bias, y, batch_m, dim, eps);
            return;
        }
        std::memcpy(in_buf_.mapped, x, static_cast<size_t>(xy_bytes));
        std::memcpy(in2_buf_.mapped, weight, static_cast<size_t>(w_bytes));
        flush_buffer(in_buf_, 0, xy_bytes);
        flush_buffer(in2_buf_, 0, w_bytes);
        if (bias) {
            std::memcpy(aux_buf_.mapped, bias, static_cast<size_t>(w_bytes));
            flush_buffer(aux_buf_, 0, w_bytes);
        }
        update_desc_set(0,
            in_buf_.buf, 0, align4_up(xy_bytes),
            in2_buf_.buf, 0, align4_up(w_bytes),
            bias ? aux_buf_.buf : dummy_buf_.buf, 0, bias ? align4_up(w_bytes) : dummy_buf_.size,
            out_buf_.buf, 0, align4_up(xy_bytes));
        NormPushHost pc {batch_m, dim, eps, bias ? 1u : 0u};
        if (!submit_single(pipe_layernorm_, 0, &pc, sizeof(pc), batch_m, 1, 1)) {
            fallback_->layernorm(x, weight, bias, y, batch_m, dim, eps);
            return;
        }
        invalidate_buffer(out_buf_, 0, xy_bytes);
        std::memcpy(y, out_buf_.mapped, static_cast<size_t>(xy_bytes));
    }

    void rope_inplace(float* qk, uint32_t batch_m, uint32_t num_heads, uint32_t head_dim,
                      const uint32_t* pos_ids, float rope_theta, bool neox_style,
                      uint32_t rope_scaling_type = 0, float rope_scaling_factor = 1.0f, uint32_t rope_orig_ctx = 0,
                      uint32_t rope_dims = 0) override {
        const uint32_t rdims = (rope_dims > 0u && rope_dims <= head_dim) ? (rope_dims & ~1u) : head_dim;
        const uint32_t half = rdims >> 1;
        const size_t total_pairs = static_cast<size_t>(batch_m) * num_heads * half;
        const VkDeviceSize qk_bytes = static_cast<VkDeviceSize>(batch_m) * num_heads * head_dim * sizeof(float);
        const VkDeviceSize pos_bytes = static_cast<VkDeviceSize>(batch_m) * sizeof(uint32_t);
        if (hybrid_dispatch_ || !gpu_usable() || pipe_rope_ == VK_NULL_HANDLE || total_pairs == 0 ||
            (head_dim & 1u) != 0u || (rope_dims > head_dim) || (rope_dims & 1u) != 0u) {
            fallback_->rope_inplace(qk, batch_m, num_heads, head_dim, pos_ids, rope_theta, neox_style,
                                    rope_scaling_type, rope_scaling_factor, rope_orig_ctx, rope_dims);
            return;
        }
        std::lock_guard<std::mutex> lk(gpu_mu_);
        const uint32_t gx = static_cast<uint32_t>((total_pairs + 127u) / 128u);
        if (qk_bytes > out_buf_.size || pos_bytes > aux_buf_.size || gx > max_wg_count_[0]) {
            fallback_->rope_inplace(qk, batch_m, num_heads, head_dim, pos_ids, rope_theta, neox_style,
                                    rope_scaling_type, rope_scaling_factor, rope_orig_ctx, rope_dims);
            return;
        }
        std::memcpy(aux_buf_.mapped, pos_ids, static_cast<size_t>(pos_bytes));
        std::memcpy(out_buf_.mapped, qk, static_cast<size_t>(qk_bytes));
        flush_buffer(aux_buf_, 0, pos_bytes);
        flush_buffer(out_buf_, 0, qk_bytes);
        update_desc_set(0,
            dummy_buf_.buf, 0, dummy_buf_.size,
            dummy_buf_.buf, 0, dummy_buf_.size,
            aux_buf_.buf, 0, align4_up(pos_bytes),
            out_buf_.buf, 0, align4_up(qk_bytes));
        RopePushHost pc {batch_m, num_heads, head_dim, rope_theta, neox_style ? 1u : 0u,
                         rdims, rope_scaling_type, rope_scaling_factor, rope_orig_ctx};
        if (!submit_single(pipe_rope_, 0, &pc, sizeof(pc), gx, 1, 1)) {
            fallback_->rope_inplace(qk, batch_m, num_heads, head_dim, pos_ids, rope_theta, neox_style,
                                    rope_scaling_type, rope_scaling_factor, rope_orig_ctx, rope_dims);
            return;
        }
        invalidate_buffer(out_buf_, 0, qk_bytes);
        std::memcpy(qk, out_buf_.mapped, static_cast<size_t>(qk_bytes));
    }

    void swiglu(const float* gate, const float* up, float* out, uint32_t n) override {
        dispatch_elementwise(gate, up, out, n, 0u);
    }

    void geglu(const float* gate, const float* up, float* out, uint32_t n) override {
        dispatch_elementwise(gate, up, out, n, 3u);
    }

    void gelu_inplace(float* x, uint32_t n) override {
        dispatch_elementwise(x, nullptr, x, n, 1u);
    }

    void gelu_erf_inplace(float* x, uint32_t n) override {
        dispatch_elementwise(x, nullptr, x, n, 2u);
    }

    void gated_delta_net_step(
        const float* q, const float* k, const float* v,
        const float* alpha, const float* beta, const float* dt_bias, const float* a_neg,
        float* S, float* out,
        uint32_t Hk, uint32_t Hv, uint32_t Sk, uint32_t Sv, float out_scale
    ) override {
        fallback_->gated_delta_net_step(q, k, v, alpha, beta, dt_bias, a_neg, S, out, Hk, Hv, Sk, Sv, out_scale);
    }

    void ssm_conv1d_silu_step(
        const float* xt, const float* cw, float* conv_state, float* out,
        uint32_t conv_ch, uint32_t Kc
    ) override {
        fallback_->ssm_conv1d_silu_step(xt, cw, conv_state, out, conv_ch, Kc);
    }

    void gated_rmsnorm_silu(
        float* inout, const float* z, const float* weight,
        uint32_t n_heads, uint32_t head_dim, float eps
    ) override {
        fallback_->gated_rmsnorm_silu(inout, z, weight, n_heads, head_dim, eps);
    }

    void mul_sigmoid_inplace(float* y, const float* gate, uint32_t n) override {
        fallback_->mul_sigmoid_inplace(y, gate, n);
    }

    void vit_window_attn_4x4(
        const float* q, const float* k, const float* v, float* out,
        uint32_t n_win, uint32_t n_heads, uint32_t head_dim, float scale
    ) override {
        fallback_->vit_window_attn_4x4(q, k, v, out, n_win, n_heads, head_dim, scale);
    }

    void vit_bidirectional_attn(
        const float* q, const float* k, const float* v, float* out,
        uint32_t n_tok, uint32_t n_heads, uint32_t head_dim, float scale, StaticArena& scratch
    ) override {
        fallback_->vit_bidirectional_attn(q, k, v, out, n_tok, n_heads, head_dim, scale, scratch);
    }

    void gqa_attention_q8kv(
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
    ) override {
        // In hybrid mode, never do a per-layer synchronous CPU->GPU KV memcpy + vkWaitForFences round-trip!
        // (Whole-model forward_llm_unified_graph runs GQA natively on GPU with zero copies!)
        if (hybrid_dispatch_ || kv_cache.is_q4_kv() || kv_cache.is_turbo3_kv() || kv_cache.is_k8v3_kv() || !gpu_usable() || pipe_gqa_ == VK_NULL_HANDLE || batch_m == 0 ||
            n_heads == 0 || n_kv_heads == 0 || head_dim == 0 || head_dim > 512 || (head_dim % 32u) != 0) {
            fallback_->gqa_attention_q8kv(
                layer_idx, q, k_new, v_new, attn_out, batch_m, start_pos,
                n_heads, n_kv_heads, head_dim, scale, kv_cache, scratch);
            return;
        }

        // Keep QuantizedKVCache authoritative in host memory (matching MetalBackend/CpuRefBackend contract).
        kv_cache.write_kv_batch(layer_idx, start_pos, batch_m, k_new, v_new);

        const uint32_t causal_len = start_pos + batch_m;
        const VkDeviceSize kv_bytes = static_cast<VkDeviceSize>(causal_len) * n_kv_heads *
                                      kv_cache.blocks_per_head() * sizeof(BlockQ8_0);
        const VkDeviceSize q_bytes = static_cast<VkDeviceSize>(batch_m) * n_heads * head_dim * sizeof(float);

        std::lock_guard<std::mutex> lk(gpu_mu_);
        if (kv_bytes > in_buf_.size || kv_bytes > in2_buf_.size ||
            q_bytes > aux_buf_.size || q_bytes > out_buf_.size ||
            n_heads > max_wg_count_[0] || batch_m > max_wg_count_[1]) {
            // KV already written above; finish attention on CPU fallback without double-writing.
            run_gqa_cpu_without_write(layer_idx, q, attn_out, batch_m, start_pos,
                                      n_heads, n_kv_heads, head_dim, scale, kv_cache, scratch);
            return;
        }

        std::memcpy(in_buf_.mapped, kv_cache.k_blocks(layer_idx, 0, 0), static_cast<size_t>(kv_bytes));
        std::memcpy(in2_buf_.mapped, kv_cache.v_blocks(layer_idx, 0, 0), static_cast<size_t>(kv_bytes));
        std::memcpy(aux_buf_.mapped, q, static_cast<size_t>(q_bytes));
        flush_buffer(in_buf_, 0, kv_bytes);
        flush_buffer(in2_buf_, 0, kv_bytes);
        flush_buffer(aux_buf_, 0, q_bytes);

        update_desc_set(0,
            in_buf_.buf, 0, align4_up(kv_bytes),
            in2_buf_.buf, 0, align4_up(kv_bytes),
            aux_buf_.buf, 0, align4_up(q_bytes),
            out_buf_.buf, 0, align4_up(q_bytes));

        AttnPushHost pc {batch_m, start_pos, n_heads, n_kv_heads, head_dim, kv_cache.blocks_per_head(), scale, 0u};
        VkPipeline gqa_p = (pipe_gqa_sg_ != VK_NULL_HANDLE && head_dim <= 256u) ? pipe_gqa_sg_ : pipe_gqa_;
        if (!submit_single(gqa_p, 0, &pc, sizeof(pc), n_heads, batch_m, 1)) {
            run_gqa_cpu_without_write(layer_idx, q, attn_out, batch_m, start_pos,
                                      n_heads, n_kv_heads, head_dim, scale, kv_cache, scratch);
            return;
        }
        invalidate_buffer(out_buf_, 0, q_bytes);
        std::memcpy(attn_out, out_buf_.mapped, static_cast<size_t>(q_bytes));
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
        if (!gpu_usable() || pipe_img_ == VK_NULL_HANDLE || !src.plane0_data ||
            src.width == 0 || src.height == 0 || target_w == 0 || target_h == 0) {
            fallback_->preprocess_image_fused(src, target_w, target_h, patch_size, mean_rgb, inv_std_rgb, out_chw_rgb, out_patch_hashes);
            return;
        }

        const uint32_t bpp = (src.format == PRT_PIXEL_NV12) ? 1u : ((src.format == PRT_PIXEL_RGB888) ? 3u : 4u);
        PreprocessPushHost pc {};
        pc.src_w = src.width;
        pc.src_h = src.height;
        pc.src_stride = src.stride_bytes > 0 ? src.stride_bytes : (src.width * bpp);
        pc.uv_stride = src.plane1_stride_bytes > 0 ? src.plane1_stride_bytes : src.width;
        pc.dst_w = target_w;
        pc.dst_h = target_h;
        pc.format = static_cast<uint32_t>(src.format);
        pc.mean_r = mean_rgb[0]; pc.mean_g = mean_rgb[1]; pc.mean_b = mean_rgb[2];
        pc.inv_std_r = inv_std_rgb[0]; pc.inv_std_g = inv_std_rgb[1]; pc.inv_std_b = inv_std_rgb[2];

        const bool has_p1 = (src.format == PRT_PIXEL_NV12 && src.plane1_data != nullptr);
        const VkDeviceSize p0_bytes = static_cast<VkDeviceSize>(pc.src_stride) * pc.src_h;
        const VkDeviceSize p1_bytes = has_p1 ? static_cast<VkDeviceSize>(pc.uv_stride) * ((pc.src_h + 1u) / 2u) : 16;
        const VkDeviceSize out_bytes = 3ULL * target_w * target_h * sizeof(float);
        const bool do_hash = (out_patch_hashes != nullptr && patch_size > 0 && pipe_hash_ != VK_NULL_HANDLE);
        const uint32_t gx = do_hash ? (target_w / patch_size) : 0u;
        const uint32_t gy = do_hash ? (target_h / patch_size) : 0u;
        const VkDeviceSize hash_bytes = static_cast<VkDeviceSize>(gx) * gy * sizeof(uint64_t);

        bool gpu_ok = false;
        {
            std::lock_guard<std::mutex> lk(gpu_mu_);
            // Allow staging buffer growth outside decode loop (e.g. 1080p RGBA8888 = 8.29 MB).
            if (!DecodeAllocationTracker::is_in_decode_scope()) {
                if (align4_up(p0_bytes) > in_buf_.size && align4_up(p0_bytes) <= max_storage_buffer_range_) {
                    grow_buffer(in_buf_, align4_up(p0_bytes));
                }
                if (align4_up(p1_bytes) > in2_buf_.size && align4_up(p1_bytes) <= max_storage_buffer_range_) {
                    grow_buffer(in2_buf_, align4_up(p1_bytes));
                }
                if (align4_up(out_bytes) > out_buf_.size && align4_up(out_bytes) <= max_storage_buffer_range_) {
                    grow_buffer(out_buf_, align4_up(out_bytes));
                }
            }

            if (align4_up(p0_bytes) <= in_buf_.size &&
                (!has_p1 || align4_up(p1_bytes) <= in2_buf_.size) &&
                align4_up(out_bytes) <= out_buf_.size &&
                (!do_hash || hash_bytes <= aux_buf_.size)) {

                std::memcpy(in_buf_.mapped, src.plane0_data, static_cast<size_t>(p0_bytes));
                flush_buffer(in_buf_, 0, p0_bytes);
                if (has_p1) {
                    std::memcpy(in2_buf_.mapped, src.plane1_data, static_cast<size_t>(p1_bytes));
                    flush_buffer(in2_buf_, 0, p1_bytes);
                }

                // Pass 1: image_preprocess (binding 0=p0, 1=p1, 2=out_chw)
                update_desc_set(0,
                    in_buf_.buf, 0, align4_up(p0_bytes),
                    has_p1 ? in2_buf_.buf : dummy_buf_.buf, 0, has_p1 ? align4_up(p1_bytes) : dummy_buf_.size,
                    out_buf_.buf, 0, align4_up(out_bytes),
                    dummy_buf_.buf, 0, dummy_buf_.size);

                // Pass 2: patch_hash (binding 0=out_chw, 1=out_hashes)
                if (do_hash && gx > 0 && gy > 0) {
                    update_desc_set(1,
                        out_buf_.buf, 0, align4_up(out_bytes),
                        aux_buf_.buf, 0, align4_up(hash_bytes),
                        dummy_buf_.buf, 0, dummy_buf_.size,
                        dummy_buf_.buf, 0, dummy_buf_.size);
                }

                fn_.reset_cmd_buf(cmd_buf_, 0);
                VkCommandBufferBeginInfo bi {};
                bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;

                if (fn_.begin_cmd_buf(cmd_buf_, &bi) == VK_SUCCESS) {
                    fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_img_);
                    fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &desc_sets_[0], 0, nullptr);
                    fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                    fn_.cmd_dispatch(cmd_buf_, (target_w + 15u) / 16u, (target_h + 15u) / 16u, 1);

                    if (do_hash && gx > 0 && gy > 0) {
                        VkMemoryBarrier bar {};
                        bar.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
                        bar.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                        bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                        fn_.cmd_barrier(cmd_buf_,
                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            0, 1, &bar, 0, nullptr, 0, nullptr);

                        HashPushHost hpc {target_w, target_h, patch_size, gx, gy};
                        fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_hash_);
                        fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &desc_sets_[1], 0, nullptr);
                        fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(hpc), &hpc);
                        fn_.cmd_dispatch(cmd_buf_, (gx * gy + 63u) / 64u, 1, 1);
                    }

                    emit_host_read_barrier();
                    if (fn_.end_cmd_buf(cmd_buf_) == VK_SUCCESS && submit_and_wait()) {
                        invalidate_buffer(out_buf_, 0, out_bytes);
                        std::memcpy(out_chw_rgb, out_buf_.mapped, static_cast<size_t>(out_bytes));
                        if (do_hash && gx > 0 && gy > 0) {
                            invalidate_buffer(aux_buf_, 0, hash_bytes);
                            std::memcpy(out_patch_hashes, aux_buf_.mapped, static_cast<size_t>(hash_bytes));
                        }
                        gpu_ok = true;
                    }
                }
            }
        }

        if (!gpu_ok) {
            fallback_->preprocess_image_fused(src, target_w, target_h, patch_size, mean_rgb, inv_std_rgb, out_chw_rgb, out_patch_hashes);
        }
    }

    // ── Whole-Model Resident Single-VkCommandBuffer Layer-Fused Graph ───────

    bool prepare_llm_graph(
        const LlmModelGraphDesc& desc,
        uint32_t max_seq_len,
        uint32_t max_batch_m,
        uint64_t gpu_budget_bytes
    ) override {
        std::lock_guard<std::mutex> lk(gpu_mu_);
        destroy_llm_graph();
        if (!gpu_usable() || !ensure_compute_pipelines_locked() || !desc.layers || desc.n_layers == 0 || desc.hybrid_qwen35 ||
            desc.hidden_dim == 0 || desc.ffn_dim == 0 || desc.vocab_size == 0 ||
            desc.n_heads == 0 || desc.n_kv_heads == 0 || desc.head_dim == 0 ||
            desc.head_dim > 512 || (desc.head_dim % 32u) != 0u ||
            pipe_add_ == VK_NULL_HANDLE || pipe_kv_write_ == VK_NULL_HANDLE) {
            return false;
        }
        if (desc.kv_quant == PRT_KV_QUANT_TURBO3 || desc.kv_quant == PRT_KV_QUANT_K8V3 ||
            desc.kv_quant == PRT_KV_QUANT_TURBO3_2ZONE || desc.has_lastkv) return false;
        if (desc.rope_dims > desc.head_dim || (desc.rope_dims & 1u) != 0u) return false;
        if (desc.kv_is_q4 && (pipe_kv_write_q4_ == VK_NULL_HANDLE || pipe_gqa_sg_ == VK_NULL_HANDLE || desc.head_dim > 256u)) {
            return false;
        }
        if (desc.use_imrope && pipe_imrope_ == VK_NULL_HANDLE) return false;
        if (desc.hybrid_lfm2 && pipe_lfm2_shortconv_ == VK_NULL_HANDLE) return false;

        const uint32_t blocks_per_head = desc.head_dim / 32u;
        // kv_write_q8 / kv_write_q4 write disjoint pairs -> requires even blocks_per_pos.
        if (((desc.n_kv_heads * blocks_per_head) & 1u) != 0u) return false;

        const VkDeviceSize align = std::max<VkDeviceSize>(min_storage_align_, 64);
        auto aup = [align](VkDeviceSize n) -> VkDeviceSize {
            return (n + align - 1u) & ~(align - 1u);
        };
        auto supported_w = [this](const GraphTensorRef& t) -> bool {
            if (!t.data) return false;
            return t.type == TensorType::F32 || t.type == TensorType::Q4_0 ||
                   t.type == TensorType::Q8_0 || t.type == TensorType::Q4_K ||
                   t.type == TensorType::Q6_K ||
                   (t.type == TensorType::IQ4_NL && pipe_iq4_nl_ != VK_NULL_HANDLE);
        };

        const uint32_t h = desc.hidden_dim;
        const uint32_t q_dim = desc.n_heads * desc.head_dim;
        const uint32_t kv_dim = desc.n_kv_heads * desc.head_dim;
        const uint32_t ffn = desc.ffn_dim;

        auto tensor_bytes = [](const GraphTensorRef& t, uint32_t out_d, uint32_t in_d) -> VkDeviceSize {
            return static_cast<VkDeviceSize>(out_d) * tensor_row_bytes(t.type, in_d);
        };
        if (!desc.output_norm.data || desc.output_norm.type != TensorType::F32 ||
            !supported_w(desc.output_weight)) {
            return false;
        }
        VkDeviceSize total_w = aup(tensor_bytes(desc.output_norm, 1, h)) + aup(tensor_bytes(desc.output_weight, desc.vocab_size, h));
        uint32_t n_attn_layers = 0;
        uint32_t n_rec_layers = 0;
        bool has_any_post_norm = false;
        bool has_any_q_norm = false;
        bool has_any_k_norm = false;
        for (uint32_t l = 0; l < desc.n_layers; ++l) {
            const auto& lw = desc.layers[l];
            if ((lw.post_attn_norm.data && lw.post_attn_norm.type != TensorType::F32) ||
                (lw.post_ffn_norm.data && lw.post_ffn_norm.type != TensorType::F32)) {
                return false;
            }
            if (!lw.attn_norm.data || lw.attn_norm.type != TensorType::F32 ||
                !lw.ffn_norm.data || lw.ffn_norm.type != TensorType::F32 ||
                !supported_w(lw.w_gate) || !supported_w(lw.w_up) || !supported_w(lw.w_down)) {
                return false;
            }
            total_w += aup(tensor_bytes(lw.attn_norm, 1, h)) + aup(tensor_bytes(lw.ffn_norm, 1, h)) +
                       aup(tensor_bytes(lw.w_gate, ffn, h)) + aup(tensor_bytes(lw.w_up, ffn, h)) +
                       aup(tensor_bytes(lw.w_down, h, ffn));
            if (lw.post_attn_norm.data) { total_w += aup(tensor_bytes(lw.post_attn_norm, 1, h)); has_any_post_norm = true; }
            if (lw.post_ffn_norm.data)  { total_w += aup(tensor_bytes(lw.post_ffn_norm, 1, h));  has_any_post_norm = true; }
            if (desc.hybrid_lfm2 && lw.is_recurrent) {
                if (!supported_w(lw.sc_in_proj) || !supported_w(lw.sc_out_proj) ||
                    !lw.sc_conv.data || lw.sc_conv.type != TensorType::F32 || desc.ssm_conv_kernel < 1u || desc.ssm_conv_kernel > 8u) {
                    return false;
                }
                total_w += aup(tensor_bytes(lw.sc_in_proj, 3u * h, h)) +
                           aup(tensor_bytes(lw.sc_conv, h, desc.ssm_conv_kernel)) +
                           aup(tensor_bytes(lw.sc_out_proj, h, h));
                n_rec_layers = std::max(n_rec_layers, lw.slot + 1u);
            } else {
                if (!supported_w(lw.wq) || !supported_w(lw.wk) || !supported_w(lw.wv) || !supported_w(lw.wo)) {
                    return false;
                }
                if ((lw.bq.data && lw.bq.type != TensorType::F32) ||
                    (lw.bk.data && lw.bk.type != TensorType::F32) ||
                    (lw.bv.data && lw.bv.type != TensorType::F32) ||
                    (lw.q_norm.data && lw.q_norm.type != TensorType::F32) ||
                    (lw.k_norm.data && lw.k_norm.type != TensorType::F32)) {
                    return false;
                }
                total_w += aup(tensor_bytes(lw.wq, q_dim, h)) + aup(tensor_bytes(lw.wk, kv_dim, h)) +
                           aup(tensor_bytes(lw.wv, kv_dim, h)) + aup(tensor_bytes(lw.wo, h, q_dim));
                if (lw.bq.data) total_w += aup(tensor_bytes(lw.bq, 1, q_dim));
                if (lw.bk.data) total_w += aup(tensor_bytes(lw.bk, 1, kv_dim));
                if (lw.bv.data) total_w += aup(tensor_bytes(lw.bv, 1, kv_dim));
                if (lw.q_norm.data) { total_w += aup(tensor_bytes(lw.q_norm, 1, desc.head_dim)); has_any_q_norm = true; }
                if (lw.k_norm.data) { total_w += aup(tensor_bytes(lw.k_norm, 1, desc.head_dim)); has_any_k_norm = true; }
                n_attn_layers = std::max(n_attn_layers, (desc.hybrid_lfm2 ? lw.slot : l) + 1u);
            }
        }
        if (n_attn_layers == 0) n_attn_layers = 1u;

        // Pre-compute activation arena layout (aligned slices for zero-update descriptor sets)
        const VkDeviceSize bm = std::clamp<uint32_t>(max_batch_m, 1u, 256u);
        VkDeviceSize act_cursor = 0;
        auto alloc_act = [&](VkDeviceSize bytes) -> VkDeviceSize {
            const VkDeviceSize off = act_cursor;
            act_cursor += aup(std::max<VkDeviceSize>(bytes, 16));
            return off;
        };
        g_x_off_        = alloc_act(bm * h * sizeof(float));
        g_x_norm_off_   = alloc_act(bm * h * sizeof(float));
        g_q_off_        = alloc_act(bm * q_dim * sizeof(float));
        g_q_pre_off_    = has_any_q_norm ? alloc_act(bm * q_dim * sizeof(float)) : g_q_off_;
        g_k_off_        = alloc_act(bm * kv_dim * sizeof(float));
        g_k_pre_off_    = has_any_k_norm ? alloc_act(bm * kv_dim * sizeof(float)) : g_k_off_;
        g_v_off_        = alloc_act(bm * kv_dim * sizeof(float));
        g_attn_out_off_ = alloc_act(bm * q_dim * sizeof(float));
        g_proj_out_off_ = alloc_act(bm * h * sizeof(float));
        g_post_norm_off_= has_any_post_norm ? alloc_act(bm * h * sizeof(float)) : g_proj_out_off_;
        g_gate_off_     = alloc_act(bm * ffn * sizeof(float));
        g_up_off_       = alloc_act(bm * ffn * sizeof(float));
        g_act_off_      = alloc_act(bm * ffn * sizeof(float));
        g_pos_off_      = alloc_act(bm * 4u * sizeof(int32_t)); // fits both 1D pos_ids and 4D IMRoPE pos_4d!
        g_logits_off_   = alloc_act(static_cast<VkDeviceSize>(desc.vocab_size) * sizeof(float));
        if (desc.hybrid_lfm2) {
            g_bcx_off_    = alloc_act(bm * 3u * h * sizeof(float));
            g_conv_y_off_ = alloc_act(bm * h * sizeof(float));
        }

        g_dp4a_ready_ = (has_int_dot_prod_ &&
                         pipe_rms_q8_sg_ != VK_NULL_HANDLE &&
                         pipe_add_rms_q8_sg_ != VK_NULL_HANDLE &&
                         pipe_swiglu_q8_ != VK_NULL_HANDLE &&
                         (pipe_q4_0_dp4a_ != VK_NULL_HANDLE || pipe_q8_0_dp4a_ != VK_NULL_HANDLE) &&
                         (h & 63u) == 0u && (ffn & 63u) == 0u);
        g_xq_off_ = g_xm_off_ = g_xq_total_sz_ = 0;
        g_xq_meta_word_off_ = 0;
        if (g_dp4a_ready_) {
            const VkDeviceSize max_qd = std::max<uint32_t>(h, ffn);
            g_xq_off_ = alloc_act(bm * max_qd);
            g_xm_off_ = alloc_act(bm * (max_qd >> 5) * sizeof(float) * 2u);
            g_xq_meta_word_off_ = static_cast<uint32_t>((g_xm_off_ - g_xq_off_) >> 2);
            g_xq_total_sz_ = (g_xm_off_ - g_xq_off_) + aup(bm * (max_qd >> 5) * sizeof(float) * 2u);
        }

        const VkDeviceSize kv_blk_sz = desc.kv_is_q4 ? sizeof(BlockQ4_0) : sizeof(BlockQ8_0);
        const VkDeviceSize kv_layer_bytes = aup(
            static_cast<VkDeviceSize>(max_seq_len) * desc.n_kv_heads * blocks_per_head * kv_blk_sz);
        const VkDeviceSize kv_total_bytes = kv_layer_bytes * n_attn_layers;

        const VkDeviceSize sc_layer_bytes = desc.hybrid_lfm2
            ? aup(static_cast<VkDeviceSize>(std::max(1u, desc.ssm_conv_kernel - 1u)) * h * sizeof(float)) : 0;
        const VkDeviceSize sc_total_bytes = sc_layer_bytes * n_rec_layers;

        const VkDeviceSize ds_layer_bytes = (desc.n_deepstack_layers > 0) ? aup(bm * h * sizeof(float)) : 0;
        const VkDeviceSize ds_total_bytes = ds_layer_bytes * desc.n_deepstack_layers;

        if (act_cursor > max_storage_buffer_range_ || kv_total_bytes > max_storage_buffer_range_ ||
            sc_total_bytes > max_storage_buffer_range_ || ds_total_bytes > max_storage_buffer_range_) {
            return false;
        }
        if (gpu_budget_bytes > 0 &&
            ((2 * kv_total_bytes) > (gpu_budget_bytes / 2ULL) ||
             (total_w + act_cursor + 2 * kv_total_bytes + sc_total_bytes + ds_total_bytes) > gpu_budget_bytes)) {
            return false;
        }

        // Respect device maxStorageBufferRange up to 128 MB/slab & maxComputeWorkGroupCount[0] (supports 152K Qwen3 & 262K Gemma-3 on Mali 65535 WG limit!)
        const VkDeviceSize max_slab = std::min<VkDeviceSize>(max_storage_buffer_range_, 128ULL * 1024ULL * 1024ULL);
        const VkDeviceSize out_chunk_cap = std::min<VkDeviceSize>(max_slab, 112ULL * 1024ULL * 1024ULL);
        const size_t out_row_b = tensor_row_bytes(desc.output_weight.type, h);
        const uint64_t wg_row_cap = static_cast<uint64_t>(std::max<uint32_t>(64u, max_wg_count_[0])) * 2ULL;
        const uint64_t byte_row_cap = static_cast<uint64_t>(out_chunk_cap) / std::max<size_t>(1, out_row_b);
        const uint32_t max_out_rows = std::max<uint32_t>(
            64u, static_cast<uint32_t>(std::min<uint64_t>(byte_row_cap, wg_row_cap) & ~uint64_t{63}));
        const uint32_t num_out_chunks = (desc.vocab_size + max_out_rows - 1u) / max_out_rows;

        VkDeviceSize slab_cursor = 0;
        auto upload_raw = [&](const void* src, VkDeviceSize raw_bytes, TensorType t, SlabSlice& out_sl) -> bool {
            const VkDeviceSize padded = aup(std::max<VkDeviceSize>(raw_bytes, 16));
            if (padded > max_slab) return false;
            if (weight_slabs_.empty() || slab_cursor + padded > weight_slabs_.back().size) {
                const VkDeviceSize new_sz = std::max(padded, std::min(max_slab, total_w > 0 ? total_w : padded));
                GpuBuffer nb {};
                if (!create_host_buffer(nb, std::min(new_sz, max_slab))) return false;
                weight_slabs_.push_back(nb);
                slab_cursor = 0;
            }
            GpuBuffer& sb = weight_slabs_.back();
            std::memcpy(static_cast<uint8_t*>(sb.mapped) + slab_cursor, src, static_cast<size_t>(raw_bytes));
            flush_buffer(sb, slab_cursor, raw_bytes);
            out_sl.slab_idx = static_cast<uint32_t>(weight_slabs_.size() - 1);
            out_sl.offset = slab_cursor;
            out_sl.range = padded;
            out_sl.type = t;
            slab_cursor += padded;
            return true;
        };
        auto upload_tensor = [&](const GraphTensorRef& ref, uint32_t out_d, uint32_t in_d, SlabSlice& out_sl) -> bool {
            return upload_raw(ref.data, tensor_bytes(ref, out_d, in_d), ref.type, out_sl);
        };

        if (!create_host_buffer(graph_act_buf_, act_cursor) ||
            !create_host_buffer(graph_kv_k_buf_, kv_total_bytes) ||
            !create_host_buffer(graph_kv_v_buf_, kv_total_bytes)) {
            destroy_llm_graph();
            return false;
        }
        if (sc_total_bytes > 0 && !create_host_buffer(graph_sc_state_buf_, sc_total_bytes)) {
            destroy_llm_graph();
            return false;
        }
        if (ds_total_bytes > 0 && !create_host_buffer(graph_ds_buf_, ds_total_bytes)) {
            destroy_llm_graph();
            return false;
        }

        // Pre-allocate descriptor pool for ALL layer ops + chunked LM head (+ optional fused dp4a sets) -> 0 updates during decode!
        const uint32_t sets_per_layer = g_dp4a_ready_ ? 38u : 28u;
        const uint32_t total_sets = desc.n_layers * sets_per_layer + num_out_chunks * (g_dp4a_ready_ ? 2u : 1u) + 4u;
        VkDescriptorPoolSize psz {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, total_sets * 4u};
        VkDescriptorPoolCreateInfo dpci {};
        dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets = total_sets;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes = &psz;
        if (fn_.create_desc_pool(device_, &dpci, nullptr, &graph_desc_pool_) != VK_SUCCESS) {
            destroy_llm_graph();
            return false;
        }
        std::vector<VkDescriptorSetLayout> ds_layouts(total_sets, ds_layout_);
        std::vector<VkDescriptorSet> alloc_sets(total_sets, VK_NULL_HANDLE);
        VkDescriptorSetAllocateInfo dsai {};
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = graph_desc_pool_;
        dsai.descriptorSetCount = total_sets;
        dsai.pSetLayouts = ds_layouts.data();
        if (fn_.alloc_desc_sets(device_, &dsai, alloc_sets.data()) != VK_SUCCESS) {
            destroy_llm_graph();
            return false;
        }

        uint32_t set_cursor = 0;
        bool ds_overflow = false;
        auto next_ds = [&]() -> VkDescriptorSet {
            if (set_cursor >= alloc_sets.size()) {
                ds_overflow = true;
                return alloc_sets.back();
            }
            return alloc_sets[set_cursor++];
        };
        auto write_ds = [&](VkDescriptorSet ds,
                            VkBuffer b0, VkDeviceSize o0, VkDeviceSize r0,
                            VkBuffer b1, VkDeviceSize o1, VkDeviceSize r1,
                            VkBuffer b2, VkDeviceSize o2, VkDeviceSize r2,
                            VkBuffer b3, VkDeviceSize o3, VkDeviceSize r3) {
            VkDescriptorBufferInfo bi[4] = {{b0, o0, r0}, {b1, o1, r1}, {b2, o2, r2}, {b3, o3, r3}};
            VkWriteDescriptorSet w[4] {};
            for (uint32_t i = 0; i < 4; ++i) {
                w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                w[i].dstSet = ds;
                w[i].dstBinding = i;
                w[i].descriptorCount = 1;
                w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                w[i].pBufferInfo = &bi[i];
            }
            fn_.update_desc_sets(device_, 4, w, 0, nullptr);
        };
        auto slab_buf = [&](const SlabSlice& s) -> VkBuffer { return weight_slabs_[s.slab_idx].buf; };

        const VkDeviceSize x_sz = aup(bm * h * sizeof(float));
        const VkDeviceSize q_sz = aup(bm * q_dim * sizeof(float));
        const VkDeviceSize kv_sz = aup(bm * kv_dim * sizeof(float));
        const VkDeviceSize ffn_sz = aup(bm * ffn * sizeof(float));
        const VkDeviceSize pos_sz = aup(bm * 4u * sizeof(int32_t));
        const VkDeviceSize logit_sz = aup(static_cast<VkDeviceSize>(desc.vocab_size) * sizeof(float));
        const VkDeviceSize bcx_sz = desc.hybrid_lfm2 ? aup(bm * 3u * h * sizeof(float)) : 0;
        const VkBuffer ab = graph_act_buf_.buf;
        const VkBuffer db = dummy_buf_.buf;
        const VkDeviceSize ds_sz = dummy_buf_.size;

        if (!upload_tensor(desc.output_norm, 1, h, g_out_norm_)) {
            destroy_llm_graph();
            return false;
        }
        g_ds_out_norm_ = next_ds();
        write_ds(g_ds_out_norm_, ab, g_x_off_, x_sz, slab_buf(g_out_norm_), g_out_norm_.offset, g_out_norm_.range,
                 db, 0, ds_sz, ab, g_x_norm_off_, x_sz);
        auto dp4a_pipe_for = [&](TensorType t) -> VkPipeline {
            if (!g_dp4a_ready_) return VK_NULL_HANDLE;
            if (t == TensorType::Q4_0) return pipe_q4_0_dp4a_;
            if (t == TensorType::Q8_0) return pipe_q8_0_dp4a_;
            return VK_NULL_HANDLE;
        };
        const VkDeviceSize xq_h_sz = aup(bm * h);
        const VkDeviceSize xm_h_sz = aup(bm * (h >> 5) * sizeof(float) * 2u);
        const VkDeviceSize xq_f_sz = aup(bm * ffn);
        const VkDeviceSize xm_f_sz = aup(bm * (ffn >> 5) * sizeof(float) * 2u);
        g_ds_out_norm_q8_ = VK_NULL_HANDLE;
        if (g_dp4a_ready_) {
            g_ds_out_norm_q8_ = next_ds();
            write_ds(g_ds_out_norm_q8_, ab, g_x_off_, x_sz, slab_buf(g_out_norm_), g_out_norm_.offset, g_out_norm_.range,
                     db, 0, ds_sz, ab, g_xq_off_, g_xq_total_sz_);
        }

        g_out_chunks_.clear();
        g_out_chunks_.reserve(num_out_chunks);
        const auto* out_w_bytes = static_cast<const uint8_t*>(desc.output_weight.data);
        for (uint32_t r0 = 0; r0 < desc.vocab_size; r0 += max_out_rows) {
            const uint32_t cnt = std::min(max_out_rows, desc.vocab_size - r0);
            OutWeightChunk ch {};
            ch.row_start = r0;
            ch.row_count = cnt;
            if (!upload_raw(out_w_bytes + static_cast<size_t>(r0) * out_row_b,
                            static_cast<VkDeviceSize>(cnt) * out_row_b,
                            desc.output_weight.type, ch.slice)) {
                destroy_llm_graph();
                return false;
            }
            ch.ds = next_ds();
            write_ds(ch.ds, slab_buf(ch.slice), ch.slice.offset, ch.slice.range,
                     ab, g_x_norm_off_, x_sz, ab, g_logits_off_, logit_sz, db, 0, ds_sz);
            if (g_dp4a_ready_) {
                ch.ds_dp4a = next_ds();
                write_ds(ch.ds_dp4a, slab_buf(ch.slice), ch.slice.offset, ch.slice.range,
                         ab, g_xq_off_, xq_h_sz, ab, g_logits_off_, logit_sz, ab, g_xm_off_, xm_h_sz);
            }
            g_out_chunks_.push_back(ch);
        }

        graph_layers_.resize(desc.n_layers);
        for (uint32_t l = 0; l < desc.n_layers; ++l) {
            const auto& lw = desc.layers[l];
            auto& gl = graph_layers_[l];
            gl.is_recurrent = (desc.hybrid_lfm2 && lw.is_recurrent) ? 1u : 0u;
            gl.slot = desc.hybrid_lfm2 ? lw.slot : l;
            gl.rope_theta = lw.rope_theta;

            if (!upload_tensor(lw.attn_norm, 1, h, gl.attn_norm) ||
                !upload_tensor(lw.ffn_norm, 1, h, gl.ffn_norm) ||
                !upload_tensor(lw.w_gate, ffn, h, gl.w_gate) ||
                !upload_tensor(lw.w_up, ffn, h, gl.w_up) ||
                !upload_tensor(lw.w_down, h, ffn, gl.w_down)) {
                destroy_llm_graph();
                return false;
            }
            if (lw.post_attn_norm.data && !upload_tensor(lw.post_attn_norm, 1, h, gl.post_attn_norm)) {
                destroy_llm_graph();
                return false;
            }
            if (lw.post_ffn_norm.data && !upload_tensor(lw.post_ffn_norm, 1, h, gl.post_ffn_norm)) {
                destroy_llm_graph();
                return false;
            }
            gl.ds_attn_norm = next_ds();
            write_ds(gl.ds_attn_norm, ab, g_x_off_, x_sz, slab_buf(gl.attn_norm), gl.attn_norm.offset, gl.attn_norm.range,
                     db, 0, ds_sz, ab, g_x_norm_off_, x_sz);

            if (gl.is_recurrent) {
                gl.sc_state_off = sc_layer_bytes * gl.slot;
                gl.sc_state_range = sc_layer_bytes;
                if (!upload_tensor(lw.sc_in_proj, 3u * h, h, gl.sc_in_proj) ||
                    !upload_tensor(lw.sc_conv, h, desc.ssm_conv_kernel, gl.sc_conv) ||
                    !upload_tensor(lw.sc_out_proj, h, h, gl.sc_out_proj)) {
                    destroy_llm_graph();
                    return false;
                }
                gl.ds_sc_in = next_ds();
                write_ds(gl.ds_sc_in, slab_buf(gl.sc_in_proj), gl.sc_in_proj.offset, gl.sc_in_proj.range,
                         ab, g_x_norm_off_, x_sz, ab, g_bcx_off_, bcx_sz, db, 0, ds_sz);
                gl.ds_sc_conv = next_ds();
                write_ds(gl.ds_sc_conv, ab, g_bcx_off_, bcx_sz,
                         slab_buf(gl.sc_conv), gl.sc_conv.offset, gl.sc_conv.range,
                         graph_sc_state_buf_.buf, gl.sc_state_off, gl.sc_state_range,
                         ab, g_conv_y_off_, x_sz);
                gl.ds_sc_out = next_ds();
                write_ds(gl.ds_sc_out, slab_buf(gl.sc_out_proj), gl.sc_out_proj.offset, gl.sc_out_proj.range,
                         ab, g_conv_y_off_, x_sz, ab, g_proj_out_off_, x_sz, db, 0, ds_sz);
            } else {
                gl.kv_layer_off = kv_layer_bytes * gl.slot;
                gl.kv_layer_range = kv_layer_bytes;
                if (!upload_tensor(lw.wq, q_dim, h, gl.wq) ||
                    !upload_tensor(lw.wk, kv_dim, h, gl.wk) ||
                    !upload_tensor(lw.wv, kv_dim, h, gl.wv) ||
                    !upload_tensor(lw.wo, h, q_dim, gl.wo)) {
                    destroy_llm_graph();
                    return false;
                }
                if (lw.bq.data && !upload_tensor(lw.bq, 1, q_dim, gl.bq)) { destroy_llm_graph(); return false; }
                if (lw.bk.data && !upload_tensor(lw.bk, 1, kv_dim, gl.bk)) { destroy_llm_graph(); return false; }
                if (lw.bv.data && !upload_tensor(lw.bv, 1, kv_dim, gl.bv)) { destroy_llm_graph(); return false; }
                if (lw.q_norm.data && !upload_tensor(lw.q_norm, 1, desc.head_dim, gl.q_norm)) { destroy_llm_graph(); return false; }
                if (lw.k_norm.data && !upload_tensor(lw.k_norm, 1, desc.head_dim, gl.k_norm)) { destroy_llm_graph(); return false; }

                const VkDeviceSize q_dst_off = gl.q_norm.valid() ? g_q_pre_off_ : g_q_off_;
                const VkDeviceSize k_dst_off = gl.k_norm.valid() ? g_k_pre_off_ : g_k_off_;
                gl.ds_wq = next_ds();
                write_ds(gl.ds_wq, slab_buf(gl.wq), gl.wq.offset, gl.wq.range, ab, g_x_norm_off_, x_sz, ab, q_dst_off, q_sz, db, 0, ds_sz);
                gl.ds_wk = next_ds();
                write_ds(gl.ds_wk, slab_buf(gl.wk), gl.wk.offset, gl.wk.range, ab, g_x_norm_off_, x_sz, ab, k_dst_off, kv_sz, db, 0, ds_sz);
                gl.ds_wv = next_ds();
                write_ds(gl.ds_wv, slab_buf(gl.wv), gl.wv.offset, gl.wv.range, ab, g_x_norm_off_, x_sz, ab, g_v_off_, kv_sz, db, 0, ds_sz);
                if (gl.bq.valid()) {
                    gl.ds_bq = next_ds();
                    write_ds(gl.ds_bq, slab_buf(gl.bq), gl.bq.offset, gl.bq.range, db, 0, ds_sz, db, 0, ds_sz, ab, q_dst_off, q_sz);
                }
                if (gl.bk.valid()) {
                    gl.ds_bk = next_ds();
                    write_ds(gl.ds_bk, slab_buf(gl.bk), gl.bk.offset, gl.bk.range, db, 0, ds_sz, db, 0, ds_sz, ab, k_dst_off, kv_sz);
                }
                if (gl.bv.valid()) {
                    gl.ds_bv = next_ds();
                    write_ds(gl.ds_bv, slab_buf(gl.bv), gl.bv.offset, gl.bv.range, db, 0, ds_sz, db, 0, ds_sz, ab, g_v_off_, kv_sz);
                }
                if (gl.q_norm.valid()) {
                    gl.ds_q_norm = next_ds();
                    write_ds(gl.ds_q_norm, ab, g_q_pre_off_, q_sz, slab_buf(gl.q_norm), gl.q_norm.offset, gl.q_norm.range,
                             db, 0, ds_sz, ab, g_q_off_, q_sz);
                }
                if (gl.k_norm.valid()) {
                    gl.ds_k_norm = next_ds();
                    write_ds(gl.ds_k_norm, ab, g_k_pre_off_, kv_sz, slab_buf(gl.k_norm), gl.k_norm.offset, gl.k_norm.range,
                             db, 0, ds_sz, ab, g_k_off_, kv_sz);
                }
                gl.ds_rope_q = next_ds();
                write_ds(gl.ds_rope_q, db, 0, ds_sz, db, 0, ds_sz, ab, g_pos_off_, pos_sz, ab, g_q_off_, q_sz);
                gl.ds_rope_k = next_ds();
                write_ds(gl.ds_rope_k, db, 0, ds_sz, db, 0, ds_sz, ab, g_pos_off_, pos_sz, ab, g_k_off_, kv_sz);
                gl.ds_kv_write = next_ds();
                write_ds(gl.ds_kv_write, ab, g_k_off_, kv_sz, ab, g_v_off_, kv_sz,
                         graph_kv_k_buf_.buf, gl.kv_layer_off, gl.kv_layer_range,
                         graph_kv_v_buf_.buf, gl.kv_layer_off, gl.kv_layer_range);
                gl.ds_rope_k_kv_w = next_ds();
                write_ds(gl.ds_rope_k_kv_w, ab, g_k_off_, kv_sz, ab, g_v_off_, kv_sz,
                         graph_kv_k_buf_.buf, gl.kv_layer_off, gl.kv_layer_range,
                         graph_kv_v_buf_.buf, gl.kv_layer_off, gl.kv_layer_range);
                gl.ds_gqa = next_ds();
                write_ds(gl.ds_gqa, graph_kv_k_buf_.buf, gl.kv_layer_off, gl.kv_layer_range,
                         graph_kv_v_buf_.buf, gl.kv_layer_off, gl.kv_layer_range,
                         ab, g_q_off_, q_sz, ab, g_attn_out_off_, q_sz);
                gl.ds_wo = next_ds();
                write_ds(gl.ds_wo, slab_buf(gl.wo), gl.wo.offset, gl.wo.range, ab, g_attn_out_off_, q_sz, ab, g_proj_out_off_, x_sz, db, 0, ds_sz);
            }
            if (gl.post_attn_norm.valid()) {
                gl.ds_post_attn_norm = next_ds();
                write_ds(gl.ds_post_attn_norm, ab, g_proj_out_off_, x_sz,
                         slab_buf(gl.post_attn_norm), gl.post_attn_norm.offset, gl.post_attn_norm.range,
                         db, 0, ds_sz, ab, g_post_norm_off_, x_sz);
            }
            const VkDeviceSize res1_src_off = gl.post_attn_norm.valid() ? g_post_norm_off_ : g_proj_out_off_;
            gl.ds_res1 = next_ds();
            write_ds(gl.ds_res1, ab, res1_src_off, x_sz, db, 0, ds_sz, db, 0, ds_sz, ab, g_x_off_, x_sz);
            gl.ds_ffn_norm = next_ds();
            write_ds(gl.ds_ffn_norm, ab, g_x_off_, x_sz, slab_buf(gl.ffn_norm), gl.ffn_norm.offset, gl.ffn_norm.range,
                     db, 0, ds_sz, ab, g_x_norm_off_, x_sz);
            gl.ds_res1_rms2 = next_ds();
            write_ds(gl.ds_res1_rms2, ab, res1_src_off, x_sz, slab_buf(gl.ffn_norm), gl.ffn_norm.offset, gl.ffn_norm.range,
                     ab, g_x_off_, x_sz, ab, g_x_norm_off_, x_sz);
            gl.ds_w_gate = next_ds();
            write_ds(gl.ds_w_gate, slab_buf(gl.w_gate), gl.w_gate.offset, gl.w_gate.range, ab, g_x_norm_off_, x_sz, ab, g_gate_off_, ffn_sz, db, 0, ds_sz);
            gl.ds_w_up = next_ds();
            write_ds(gl.ds_w_up, slab_buf(gl.w_up), gl.w_up.offset, gl.w_up.range, ab, g_x_norm_off_, x_sz, ab, g_up_off_, ffn_sz, db, 0, ds_sz);
            gl.ds_swiglu = next_ds();
            write_ds(gl.ds_swiglu, ab, g_gate_off_, ffn_sz, ab, g_up_off_, ffn_sz, db, 0, ds_sz, ab, g_act_off_, ffn_sz);
            gl.ds_w_down = next_ds();
            write_ds(gl.ds_w_down, slab_buf(gl.w_down), gl.w_down.offset, gl.w_down.range, ab, g_act_off_, ffn_sz, ab, g_proj_out_off_, x_sz, db, 0, ds_sz);
            if (gl.post_ffn_norm.valid()) {
                gl.ds_post_ffn_norm = next_ds();
                write_ds(gl.ds_post_ffn_norm, ab, g_proj_out_off_, x_sz,
                         slab_buf(gl.post_ffn_norm), gl.post_ffn_norm.offset, gl.post_ffn_norm.range,
                         db, 0, ds_sz, ab, g_post_norm_off_, x_sz);
            }
            const VkDeviceSize res2_src_off = gl.post_ffn_norm.valid() ? g_post_norm_off_ : g_proj_out_off_;
            gl.ds_res2 = next_ds();
            write_ds(gl.ds_res2, ab, res2_src_off, x_sz, db, 0, ds_sz, db, 0, ds_sz, ab, g_x_off_, x_sz);
            gl.ds_res2_next_rms = next_ds();
            if (l < desc.n_deepstack_layers && graph_ds_buf_.buf != VK_NULL_HANDLE) {
                gl.ds_deepstack = next_ds();
                write_ds(gl.ds_deepstack, graph_ds_buf_.buf, ds_layer_bytes * l, ds_layer_bytes,
                         db, 0, ds_sz, db, 0, ds_sz, ab, g_x_off_, x_sz);
            }

            if (g_dp4a_ready_) {
                if (!gl.is_recurrent) {
                    gl.use_dp4a_qkv = (dp4a_pipe_for(gl.wq.type) != VK_NULL_HANDLE &&
                                       dp4a_pipe_for(gl.wk.type) != VK_NULL_HANDLE &&
                                       dp4a_pipe_for(gl.wv.type) != VK_NULL_HANDLE);
                    gl.ds_attn_norm_q8 = next_ds();
                    write_ds(gl.ds_attn_norm_q8, ab, g_x_off_, x_sz, slab_buf(gl.attn_norm), gl.attn_norm.offset, gl.attn_norm.range,
                             db, 0, ds_sz, ab, g_xq_off_, g_xq_total_sz_);
                    const VkDeviceSize q_dp4a_dst = gl.q_norm.valid() ? g_q_pre_off_ : g_q_off_;
                    const VkDeviceSize k_dp4a_dst = gl.k_norm.valid() ? g_k_pre_off_ : g_k_off_;
                    gl.ds_wq_dp4a = next_ds();
                    write_ds(gl.ds_wq_dp4a, slab_buf(gl.wq), gl.wq.offset, gl.wq.range, ab, g_xq_off_, xq_h_sz, ab, q_dp4a_dst, q_sz, ab, g_xm_off_, xm_h_sz);
                    gl.ds_wk_dp4a = next_ds();
                    write_ds(gl.ds_wk_dp4a, slab_buf(gl.wk), gl.wk.offset, gl.wk.range, ab, g_xq_off_, xq_h_sz, ab, k_dp4a_dst, kv_sz, ab, g_xm_off_, xm_h_sz);
                    gl.ds_wv_dp4a = next_ds();
                    write_ds(gl.ds_wv_dp4a, slab_buf(gl.wv), gl.wv.offset, gl.wv.range, ab, g_xq_off_, xq_h_sz, ab, g_v_off_, kv_sz, ab, g_xm_off_, xm_h_sz);
                }
                gl.use_dp4a_gu = (dp4a_pipe_for(gl.w_gate.type) != VK_NULL_HANDLE &&
                                  dp4a_pipe_for(gl.w_up.type) != VK_NULL_HANDLE);
                gl.use_dp4a_down = (!desc.ffn_gelu && dp4a_pipe_for(gl.w_down.type) != VK_NULL_HANDLE);

                gl.ds_res1_rms2_q8 = next_ds();
                write_ds(gl.ds_res1_rms2_q8, ab, res1_src_off, x_sz, slab_buf(gl.ffn_norm), gl.ffn_norm.offset, gl.ffn_norm.range,
                         ab, g_x_off_, x_sz, ab, g_xq_off_, g_xq_total_sz_);
                gl.ds_w_gate_dp4a = next_ds();
                write_ds(gl.ds_w_gate_dp4a, slab_buf(gl.w_gate), gl.w_gate.offset, gl.w_gate.range, ab, g_xq_off_, xq_h_sz, ab, g_gate_off_, ffn_sz, ab, g_xm_off_, xm_h_sz);
                gl.ds_w_up_dp4a = next_ds();
                write_ds(gl.ds_w_up_dp4a, slab_buf(gl.w_up), gl.w_up.offset, gl.w_up.range, ab, g_xq_off_, xq_h_sz, ab, g_up_off_, ffn_sz, ab, g_xm_off_, xm_h_sz);
                gl.ds_swiglu_q8 = next_ds();
                write_ds(gl.ds_swiglu_q8, ab, g_gate_off_, ffn_sz, ab, g_up_off_, ffn_sz, db, 0, ds_sz, ab, g_xq_off_, g_xq_total_sz_);
                gl.ds_w_down_dp4a = next_ds();
                write_ds(gl.ds_w_down_dp4a, slab_buf(gl.w_down), gl.w_down.offset, gl.w_down.range, ab, g_xq_off_, xq_f_sz, ab, g_proj_out_off_, x_sz, ab, g_xm_off_, xm_f_sz);
                gl.ds_res2_next_rms_q8 = next_ds();
            }
        }
        // Wire each layer's fused res2 + next layer's attn_norm (or output_norm for final layer).
        for (uint32_t l = 0; l < desc.n_layers; ++l) {
            auto& gl = graph_layers_[l];
            const VkDeviceSize res2_src_off = gl.post_ffn_norm.valid() ? g_post_norm_off_ : g_proj_out_off_;
            const SlabSlice& next_norm = (l + 1u < desc.n_layers) ? graph_layers_[l + 1u].attn_norm : g_out_norm_;
            write_ds(gl.ds_res2_next_rms, ab, res2_src_off, x_sz,
                     slab_buf(next_norm), next_norm.offset, next_norm.range,
                     ab, g_x_off_, x_sz, ab, g_x_norm_off_, x_sz);
            if (g_dp4a_ready_) {
                write_ds(gl.ds_res2_next_rms_q8, ab, res2_src_off, x_sz,
                         slab_buf(next_norm), next_norm.offset, next_norm.range,
                         ab, g_x_off_, x_sz, ab, g_xq_off_, g_xq_total_sz_);
            }
        }

        if (ds_overflow) {
            destroy_llm_graph();
            return false;
        }

        // Pre-allocate zero-malloc sparse LM-Head CPU fallback scratch for JSON FSM decoding!
        sparse_norm_buf_.assign(h, 0.0f);
        sparse_arena_.init(256ULL * 1024ULL);

        gd_ = desc;
        gd_.layers = nullptr; // never hold dangling pointer
        graph_max_seq_ = max_seq_len;
        graph_max_batch_ = static_cast<uint32_t>(bm);
        graph_ds_layer_bytes_ = ds_layer_bytes;
        graph_sc_total_bytes_ = sc_total_bytes;
        graph_kv_owner_ = nullptr;
        graph_ready_ = true;
        return true;
    }

    bool forward_llm_unified_graph(const LlmGraphRunParams& grp) override {
        if (!graph_ready_ || !gpu_usable() || !grp.kv_cache || !grp.input_embeds ||
            grp.batch_m == 0 || grp.compute_all_logits || grp.out_rec_step_snapshots != nullptr ||
            grp.out_normed_hidden != nullptr ||
            grp.kv_cache->kv_quant() != gd_.kv_quant ||
            grp.start_pos + grp.batch_m > graph_max_seq_) {
            return false;
        }
        std::lock_guard<std::mutex> lk(gpu_mu_);
        if (!graph_ready_ || !gpu_usable()) return false;

        if (grp.start_pos == 0) {
            graph_kv_owner_ = grp.kv_cache;
            if (gd_.hybrid_lfm2 && graph_sc_state_buf_.mapped && graph_sc_total_bytes_ > 0) {
                std::memset(graph_sc_state_buf_.mapped, 0, static_cast<size_t>(graph_sc_total_bytes_));
                flush_buffer(graph_sc_state_buf_, 0, graph_sc_total_bytes_);
            }
        } else if (graph_kv_owner_ != grp.kv_cache) {
            return false;
        }

        const bool use_sparse_head = (grp.out_logits && grp.active_logit_rows && grp.num_active_logit_rows > 0 &&
                                      grp.num_active_logit_rows * 8u < gd_.vocab_size);
        for (uint32_t off = 0; off < grp.batch_m; off += graph_max_batch_) {
            const uint32_t chunk_m = std::min(graph_max_batch_, grp.batch_m - off);
            const bool is_last = (off + chunk_m == grp.batch_m);
            uint32_t local_pos[256];
            if (!gd_.use_imrope) {
                for (uint32_t i = 0; i < chunk_m; ++i) {
                    local_pos[i] = grp.pos_4d
                        ? static_cast<uint32_t>(grp.pos_4d[static_cast<size_t>(off + i) * 4u])
                        : (grp.rope_base + off + i);
                }
            }
            const int32_t* chunk_pos4d = grp.pos_4d ? (grp.pos_4d + static_cast<size_t>(off) * 4u) : nullptr;
            uint32_t chunk_ds_layers = 0u;
            if (grp.deepstack_data && grp.deepstack_count > 0 && grp.deepstack_n_layers > 0 &&
                graph_ds_buf_.mapped && gd_.n_deepstack_layers > 0) {
                const uint32_t ds_lo = std::max(off, grp.deepstack_offset);
                const uint32_t ds_hi = std::min(off + chunk_m, grp.deepstack_offset + grp.deepstack_count);
                if (ds_lo < ds_hi) {
                    const uint32_t n_ds = std::min(gd_.n_deepstack_layers, grp.deepstack_n_layers);
                    chunk_ds_layers = n_ds;
                    auto* ds_base = static_cast<uint8_t*>(graph_ds_buf_.mapped);
                    for (uint32_t l = 0; l < n_ds; ++l) {
                        auto* dst_l = reinterpret_cast<float*>(ds_base + graph_ds_layer_bytes_ * l);
                        std::memset(dst_l, 0, static_cast<size_t>(chunk_m) * gd_.hidden_dim * sizeof(float));
                        for (uint32_t m_abs = ds_lo; m_abs < ds_hi; ++m_abs) {
                            const uint32_t k = m_abs - grp.deepstack_offset;
                            const uint32_t m_loc = m_abs - off;
                            const float* src_v = grp.deepstack_data + (static_cast<size_t>(k) * grp.deepstack_n_layers + l) * gd_.hidden_dim;
                            std::memcpy(dst_l + static_cast<size_t>(m_loc) * gd_.hidden_dim, src_v, gd_.hidden_dim * sizeof(float));
                        }
                        flush_buffer(graph_ds_buf_, graph_ds_layer_bytes_ * l, static_cast<VkDeviceSize>(chunk_m) * gd_.hidden_dim * sizeof(float));
                    }
                }
            }

            if (!forward_llm_graph_chunk_locked(
                    grp.input_embeds + static_cast<size_t>(off) * gd_.hidden_dim,
                    chunk_m,
                    grp.start_pos + off,
                    gd_.use_imrope ? nullptr : local_pos,
                    chunk_pos4d,
                    grp.rope_base + off,
                    chunk_ds_layers,
                    (is_last && !use_sparse_head) ? grp.out_logits : nullptr,
                    (is_last && use_sparse_head) ? sparse_norm_buf_.data() : nullptr)) {
                graph_kv_owner_ = nullptr;
                return false;
            }
        }

        if (use_sparse_head) {
            fallback_->matvec_rows(
                gd_.output_weight.type, gd_.output_weight.data,
                sparse_norm_buf_.data(), grp.out_logits,
                grp.active_logit_rows, grp.num_active_logit_rows,
                gd_.hidden_dim, sparse_arena_);
            if (gd_.logit_scale != 1.0f || gd_.final_logit_softcap > 0.0f) {
                const float cap = gd_.final_logit_softcap;
                const float inv_cap = (cap > 0.0f) ? (1.0f / cap) : 0.0f;
                for (uint32_t k = 0; k < grp.num_active_logit_rows; ++k) {
                    const uint32_t v = grp.active_logit_rows[k];
                    if (v < gd_.vocab_size) {
                        float lv = grp.out_logits[v] * gd_.logit_scale;
                        if (cap > 0.0f) lv = cap * std::tanh(lv * inv_cap);
                        grp.out_logits[v] = lv;
                    }
                }
            }
        }
        return true;
    }

    bool forward_llm_graph(
        const void* session_tag,
        const float* input_embeds,
        uint32_t batch_m,
        uint32_t start_pos,
        const uint32_t* pos_ids,
        float* out_last_logits,
        float* out_last_norm = nullptr
    ) override {
        if (!graph_ready_ || !gpu_usable() || !input_embeds || !pos_ids || batch_m == 0 ||
            gd_.hybrid_lfm2 || gd_.use_imrope ||
            graph_max_batch_ == 0 || start_pos + batch_m > graph_max_seq_) {
            return false;
        }
        std::lock_guard<std::mutex> lk(gpu_mu_);
        if (!graph_ready_ || !gpu_usable()) return false;

        if (start_pos == 0) {
            graph_kv_owner_ = session_tag;
        } else if (graph_kv_owner_ != session_tag) {
            return false;
        }

        for (uint32_t off = 0; off < batch_m; off += graph_max_batch_) {
            const uint32_t chunk_m = std::min(graph_max_batch_, batch_m - off);
            const bool is_last = (off + chunk_m == batch_m);
            if (!forward_llm_graph_chunk_locked(
                    input_embeds + static_cast<size_t>(off) * gd_.hidden_dim,
                    chunk_m,
                    start_pos + off,
                    pos_ids + off,
                    nullptr,
                    pos_ids[off],
                    0u,
                    is_last ? out_last_logits : nullptr,
                    is_last ? out_last_norm : nullptr)) {
                graph_kv_owner_ = nullptr;
                return false;
            }
        }
        return true;
    }

    bool forward_llm_graph_chunk_locked(
        const float* input_embeds,
        uint32_t batch_m,
        uint32_t start_pos,
        const uint32_t* pos_ids,
        const int32_t* pos_4d,
        uint32_t rope_base,
        uint32_t active_ds_layers,
        float* out_last_logits,
        float* out_last_norm
    ) {
        if (!gpu_usable()) return false;

        const uint32_t h = gd_.hidden_dim;
        const uint32_t q_dim = gd_.n_heads * gd_.head_dim;
        const uint32_t kv_dim = gd_.n_kv_heads * gd_.head_dim;
        const uint32_t ffn = gd_.ffn_dim;
        const uint32_t bph = gd_.head_dim / 32u;
        const float base_attn_scale = (gd_.attn_scale_override > 0.0f)
            ? gd_.attn_scale_override
            : (1.0f / std::sqrt(static_cast<float>(gd_.head_dim)));
        const float attn_scale = (gd_.rope_yarn_attn_factor * gd_.rope_yarn_attn_factor) * base_attn_scale;

        const VkDeviceSize x_bytes = static_cast<VkDeviceSize>(batch_m) * h * sizeof(float);
        auto* act_base = static_cast<uint8_t*>(graph_act_buf_.mapped);
        std::memcpy(act_base + g_x_off_, input_embeds, static_cast<size_t>(x_bytes));
        flush_buffer(graph_act_buf_, g_x_off_, x_bytes);
        if (gd_.use_imrope && pos_4d) {
            const VkDeviceSize p4_bytes = static_cast<VkDeviceSize>(batch_m) * 4u * sizeof(int32_t);
            std::memcpy(act_base + g_pos_off_, pos_4d, static_cast<size_t>(p4_bytes));
            flush_buffer(graph_act_buf_, g_pos_off_, p4_bytes);
        } else if (pos_ids) {
            const VkDeviceSize pos_bytes = static_cast<VkDeviceSize>(batch_m) * sizeof(uint32_t);
            std::memcpy(act_base + g_pos_off_, pos_ids, static_cast<size_t>(pos_bytes));
            flush_buffer(graph_act_buf_, g_pos_off_, pos_bytes);
        }

        fn_.reset_cmd_buf(cmd_buf_, 0);
        VkCommandBufferBeginInfo bi {};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (fn_.begin_cmd_buf(cmd_buf_, &bi) != VK_SUCCESS) return false;

        VkMemoryBarrier bar {};
        bar.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        bar.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        auto emit_bar = [&]() {
            fn_.cmd_barrier(cmd_buf_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            0, 1, &bar, 0, nullptr, 0, nullptr);
        };
        auto emit_lin = [&](VkDescriptorSet ds, TensorType t, uint32_t eff_m,
                            uint32_t out_d, uint32_t in_d, uint32_t x_off_e, uint32_t y_off_e = 0u) {
            uint32_t rows_wg = 4u;
            uint32_t gy = eff_m;
            VkPipeline p = VK_NULL_HANDLE;
            const bool aligned_x = (x_off_e & 3u) == 0u;
            if (eff_m >= 3u && subgroup_size_ >= 32u && aligned_x && (in_d & 63u) == 0u &&
                t == TensorType::Q4_0 && pipe_q4_0_gemm_sg_ != VK_NULL_HANDLE) {
                p = pipe_q4_0_gemm_sg_;
                rows_wg = 8u;
                gy = (eff_m + 3u) / 4u;
            } else if (eff_m >= 3u && subgroup_size_ >= 32u && aligned_x && (in_d & 63u) == 0u &&
                       t == TensorType::Q8_0 && pipe_q8_0_gemm_sg_ != VK_NULL_HANDLE) {
                p = pipe_q8_0_gemm_sg_;
                rows_wg = 8u;
                gy = (eff_m + 3u) / 4u;
            } else if (eff_m >= 3u && subgroup_size_ >= 32u && aligned_x && (in_d % 256u) == 0u &&
                       t == TensorType::Q4_K && pipe_q4_k_gemm_sg_ != VK_NULL_HANDLE) {
                p = pipe_q4_k_gemm_sg_;
                rows_wg = 8u;
                gy = (eff_m + 3u) / 4u;
            } else {
                choose_matmul_pipe_and_rows(t, in_d, 0u, x_off_e, /*allow_fp16=*/true, p, rows_wg);
            }
            MatmulPushHost pc {0u, eff_m, out_d, in_d, x_off_e, y_off_e};
            fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, p);
            fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &ds, 0, nullptr);
            fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            fn_.cmd_dispatch(cmd_buf_, (out_d + rows_wg - 1u) / rows_wg, gy, 1);
        };
        auto emit_add_rms = [&](VkDescriptorSet ds, uint32_t rows, uint32_t dim, float scale) {
            AddNormPushHost pc {rows, dim, gd_.rms_eps, scale};
            fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_add_rms_sg_);
            fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &ds, 0, nullptr);
            fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            fn_.cmd_dispatch(cmd_buf_, rows, 1, 1);
        };
        auto emit_rms_q8 = [&](VkDescriptorSet ds, uint32_t rows, uint32_t dim) {
            NormQ8PushHost pc {rows, dim, gd_.rms_eps, 0.0f, g_xq_meta_word_off_, 0u};
            fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_rms_q8_sg_);
            fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &ds, 0, nullptr);
            fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            fn_.cmd_dispatch(cmd_buf_, rows, 1, 1);
        };
        auto emit_add_rms_q8 = [&](VkDescriptorSet ds, uint32_t rows, uint32_t dim, float scale) {
            NormQ8PushHost pc {rows, dim, gd_.rms_eps, scale, g_xq_meta_word_off_, 0u};
            fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_add_rms_q8_sg_);
            fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &ds, 0, nullptr);
            fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            fn_.cmd_dispatch(cmd_buf_, rows, 1, 1);
        };
        auto emit_lin_dp4a = [&](VkDescriptorSet ds, TensorType t, uint32_t eff_m,
                                 uint32_t out_d, uint32_t in_d, uint32_t x_off_e, uint32_t y_off_e = 0u) {
            VkPipeline p = (t == TensorType::Q4_0) ? pipe_q4_0_dp4a_ : pipe_q8_0_dp4a_;
            MatmulPushHost pc {0u, eff_m, out_d, in_d, x_off_e, y_off_e};
            fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, p);
            fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &ds, 0, nullptr);
            fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            fn_.cmd_dispatch(cmd_buf_, (out_d + 7u) / 8u, eff_m, 1);
        };
        auto emit_rms = [&](VkDescriptorSet ds, uint32_t rows, uint32_t dim) {
            NormPushHost pc {rows, dim, gd_.rms_eps, 0u};
            VkPipeline rp = (pipe_rmsnorm_sg_ != VK_NULL_HANDLE) ? pipe_rmsnorm_sg_ : pipe_rmsnorm_;
            fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, rp);
            fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &ds, 0, nullptr);
            fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            fn_.cmd_dispatch(cmd_buf_, rows, 1, 1);
        };
        auto emit_add = [&](VkDescriptorSet ds, uint32_t total, uint32_t mod, float scale) {
            AddPushHost pc {total, mod, scale};
            fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_add_);
            fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &ds, 0, nullptr);
            fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            fn_.cmd_dispatch(cmd_buf_, (total + 127u) / 128u, 1, 1);
        };
        auto emit_rope = [&](VkDescriptorSet ds, uint32_t n_heads_r, float layer_theta) {
            if (gd_.use_imrope) {
                const uint32_t rdims = gd_.rope_dims > 0u ? gd_.rope_dims : gd_.head_dim;
                const uint32_t pairs = batch_m * n_heads_r * (rdims >> 1);
                ImRopePushHost pc {batch_m, n_heads_r, gd_.head_dim, rdims, layer_theta,
                                   pos_4d ? 1u : 0u, rope_base,
                                   gd_.mrope_sections[0], gd_.mrope_sections[1],
                                   gd_.mrope_sections[2], gd_.mrope_sections[3]};
                fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_imrope_);
                fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &ds, 0, nullptr);
                fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                fn_.cmd_dispatch(cmd_buf_, (pairs + 127u) / 128u, 1, 1);
            } else {
                const uint32_t rdims = (gd_.rope_dims > 0u && gd_.rope_dims <= gd_.head_dim)
                    ? (gd_.rope_dims & ~1u) : gd_.head_dim;
                const uint32_t pairs = batch_m * n_heads_r * (rdims >> 1);
                RopePushHost pc {batch_m, n_heads_r, gd_.head_dim, layer_theta, gd_.rope_neox ? 1u : 0u,
                                 rdims, gd_.rope_scaling_type, gd_.rope_scaling_factor, gd_.rope_orig_ctx};
                fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_rope_);
                fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &ds, 0, nullptr);
                fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                fn_.cmd_dispatch(cmd_buf_, (pairs + 127u) / 128u, 1, 1);
            }
        };

        VkPipeline kv_wr_pipe = gd_.kv_is_q4 ? pipe_kv_write_q4_ : pipe_kv_write_;
        VkPipeline gqa_pipe   = (pipe_gqa_sg_ != VK_NULL_HANDLE && gd_.head_dim <= 256u) ? pipe_gqa_sg_ : pipe_gqa_;

        bool contiguous_pos = (!gd_.use_imrope && pos_ids != nullptr);
        if (contiguous_pos) {
            for (uint32_t i = 0; i < batch_m; ++i) {
                if (pos_ids[i] != start_pos + i) { contiguous_pos = false; break; }
            }
        }
        const bool can_fuse_rope_kv = (contiguous_pos && !gd_.kv_is_q4 && pipe_rope_k_kv_w_ != VK_NULL_HANDLE &&
                                       gd_.head_dim <= 256u && (bph & 1u) == 0u &&
                                       (gd_.rope_dims == 0u || gd_.rope_dims == gd_.head_dim) &&
                                       (gd_.rope_scaling_type == 0u || gd_.rope_scaling_factor <= 1.0f));
        const bool can_fuse_add_rms = (pipe_add_rms_sg_ != VK_NULL_HANDLE);
        const bool can_dp4a_m = (g_dp4a_ready_ && batch_m < 3u);
        const bool out_wants_dp4a = (can_dp4a_m && out_last_logits != nullptr && !out_last_norm &&
                                     !g_out_chunks_.empty() &&
                                     ((gd_.output_weight.type == TensorType::Q4_0 && pipe_q4_0_dp4a_ != VK_NULL_HANDLE) ||
                                      (gd_.output_weight.type == TensorType::Q8_0 && pipe_q8_0_dp4a_ != VK_NULL_HANDLE)));
        bool norm_ready = false;
        bool norm_q8_ready = false;

        for (uint32_t l = 0; l < gd_.n_layers; ++l) {
            const auto& gl = graph_layers_[l];
            const bool layer_dp4a_qkv = (!gl.is_recurrent && can_dp4a_m && gl.use_dp4a_qkv);
            if (!norm_ready && !norm_q8_ready) {
                if (layer_dp4a_qkv) {
                    emit_rms_q8(gl.ds_attn_norm_q8, batch_m, h);
                    norm_q8_ready = true;
                } else {
                    emit_rms(gl.ds_attn_norm, batch_m, h);
                    norm_ready = true;
                }
                emit_bar();
            }

            if (gl.is_recurrent) {
                norm_ready = false;
                norm_q8_ready = false;
                emit_lin(gl.ds_sc_in, gl.sc_in_proj.type, batch_m, 3u * h, h, 0u);
                emit_bar();
                {
                    ShortConvPushHost scp {batch_m, h, gd_.ssm_conv_kernel, 0u};
                    fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_lfm2_shortconv_);
                    fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &gl.ds_sc_conv, 0, nullptr);
                    fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(scp), &scp);
                    fn_.cmd_dispatch(cmd_buf_, (h + 127u) / 128u, 1, 1);
                }
                emit_bar();
                emit_lin(gl.ds_sc_out, gl.sc_out_proj.type, batch_m, h, h, 0u);
                emit_bar();
            } else {
                if (layer_dp4a_qkv && norm_q8_ready) {
                    emit_lin_dp4a(gl.ds_wq_dp4a, gl.wq.type, batch_m, q_dim, h, 0u);
                    emit_lin_dp4a(gl.ds_wk_dp4a, gl.wk.type, batch_m, kv_dim, h, 0u);
                    emit_lin_dp4a(gl.ds_wv_dp4a, gl.wv.type, batch_m, kv_dim, h, 0u);
                } else {
                    emit_lin(gl.ds_wq, gl.wq.type, batch_m, q_dim, h, 0u);
                    emit_lin(gl.ds_wk, gl.wk.type, batch_m, kv_dim, h, 0u);
                    emit_lin(gl.ds_wv, gl.wv.type, batch_m, kv_dim, h, 0u);
                }
                norm_ready = false;
                norm_q8_ready = false;
                emit_bar();

                if (gl.bq.valid() || gl.bk.valid() || gl.bv.valid()) {
                    if (gl.bq.valid()) emit_add(gl.ds_bq, batch_m * q_dim, q_dim, 1.0f);
                    if (gl.bk.valid()) emit_add(gl.ds_bk, batch_m * kv_dim, kv_dim, 1.0f);
                    if (gl.bv.valid()) emit_add(gl.ds_bv, batch_m * kv_dim, kv_dim, 1.0f);
                    emit_bar();
                }
                if (gl.q_norm.valid() || gl.k_norm.valid()) {
                    if (gl.q_norm.valid()) emit_rms(gl.ds_q_norm, batch_m * gd_.n_heads, gd_.head_dim);
                    if (gl.k_norm.valid()) emit_rms(gl.ds_k_norm, batch_m * gd_.n_kv_heads, gd_.head_dim);
                    emit_bar();
                }

                const float layer_theta = (gl.rope_theta > 0.0f) ? gl.rope_theta : gd_.rope_theta;
                if (can_fuse_rope_kv) {
                    emit_rope(gl.ds_rope_q, gd_.n_heads, layer_theta);
                    RopeKvPushHost rkp {batch_m, start_pos, gd_.n_kv_heads, gd_.head_dim, bph,
                                        layer_theta, gd_.rope_neox ? 1u : 0u, 0u};
                    fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_rope_k_kv_w_);
                    fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &gl.ds_rope_k_kv_w, 0, nullptr);
                    fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(rkp), &rkp);
                    fn_.cmd_dispatch(cmd_buf_, gd_.n_kv_heads, batch_m, 1);
                    emit_bar();
                } else {
                    emit_rope(gl.ds_rope_q, gd_.n_heads, layer_theta);
                    emit_rope(gl.ds_rope_k, gd_.n_kv_heads, layer_theta);
                    emit_bar();

                    {
                        const uint32_t pairs = batch_m * ((gd_.n_kv_heads * bph) >> 1);
                        KvWritePushHost kwp {batch_m, start_pos, gd_.n_kv_heads, gd_.head_dim, bph};
                        fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, kv_wr_pipe);
                        fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &gl.ds_kv_write, 0, nullptr);
                        fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(kwp), &kwp);
                        fn_.cmd_dispatch(cmd_buf_, (pairs + 63u) / 64u, 1, 1);
                    }
                    emit_bar();
                }

                {
                    AttnPushHost ap {batch_m, start_pos, gd_.n_heads, gd_.n_kv_heads, gd_.head_dim, bph, attn_scale, gd_.kv_is_q4 ? 1u : 0u};
                    fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, gqa_pipe);
                    fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &gl.ds_gqa, 0, nullptr);
                    fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ap), &ap);
                    fn_.cmd_dispatch(cmd_buf_, gd_.n_heads, batch_m, 1);
                }
                emit_bar();

                emit_lin(gl.ds_wo, gl.wo.type, batch_m, h, q_dim, 0u);
                emit_bar();
            }

            if (gl.post_attn_norm.valid()) {
                emit_rms(gl.ds_post_attn_norm, batch_m, h);
                emit_bar();
            }

            const bool layer_dp4a_gu = (can_dp4a_m && gl.use_dp4a_gu);
            if (layer_dp4a_gu) {
                emit_add_rms_q8(gl.ds_res1_rms2_q8, batch_m, h, gd_.scale_depth_factor);
                emit_bar();
                emit_lin_dp4a(gl.ds_w_gate_dp4a, gl.w_gate.type, batch_m, ffn, h, 0u);
                emit_lin_dp4a(gl.ds_w_up_dp4a, gl.w_up.type, batch_m, ffn, h, 0u);
                emit_bar();
            } else {
                if (can_fuse_add_rms) {
                    emit_add_rms(gl.ds_res1_rms2, batch_m, h, gd_.scale_depth_factor);
                    emit_bar();
                } else {
                    emit_add(gl.ds_res1, batch_m * h, batch_m * h, gd_.scale_depth_factor);
                    emit_bar();
                    emit_rms(gl.ds_ffn_norm, batch_m, h);
                    emit_bar();
                }
                emit_lin(gl.ds_w_gate, gl.w_gate.type, batch_m, ffn, h, 0u);
                emit_lin(gl.ds_w_up, gl.w_up.type, batch_m, ffn, h, 0u);
                emit_bar();
            }

            const bool layer_dp4a_down = (can_dp4a_m && gl.use_dp4a_down);
            if (layer_dp4a_down) {
                SwigluQ8PushHost sp {batch_m, ffn, g_xq_meta_word_off_, 0u};
                fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_swiglu_q8_);
                fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &gl.ds_swiglu_q8, 0, nullptr);
                fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(sp), &sp);
                fn_.cmd_dispatch(cmd_buf_, ffn >> 6, batch_m, 1);
                emit_bar();
                emit_lin_dp4a(gl.ds_w_down_dp4a, gl.w_down.type, batch_m, h, ffn, 0u);
                emit_bar();
            } else {
                {
                    ElemPushHost ep {batch_m * ffn, gd_.ffn_gelu ? 3u : 0u};
                    fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_elem_);
                    fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &gl.ds_swiglu, 0, nullptr);
                    fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ep), &ep);
                    fn_.cmd_dispatch(cmd_buf_, (batch_m * ffn + 127u) / 128u, 1, 1);
                }
                emit_bar();
                emit_lin(gl.ds_w_down, gl.w_down.type, batch_m, h, ffn, 0u);
                emit_bar();
            }

            if (gl.post_ffn_norm.valid()) {
                emit_rms(gl.ds_post_ffn_norm, batch_m, h);
                emit_bar();
            }

            const bool layer_has_ds = (l < active_ds_layers && gl.ds_deepstack != VK_NULL_HANDLE);
            const bool need_next_norm = (l + 1u < gd_.n_layers) || (out_last_norm != nullptr) || (out_last_logits != nullptr);
            const bool next_wants_q8 = !layer_has_ds && ((l + 1u < gd_.n_layers)
                ? (can_dp4a_m && !graph_layers_[l + 1u].is_recurrent && graph_layers_[l + 1u].use_dp4a_qkv)
                : out_wants_dp4a);
            if (next_wants_q8) {
                emit_add_rms_q8(gl.ds_res2_next_rms_q8, batch_m, h, gd_.scale_depth_factor);
                norm_q8_ready = true;
                norm_ready = false;
                emit_bar();
            } else if (!layer_has_ds && can_fuse_add_rms && need_next_norm) {
                emit_add_rms(gl.ds_res2_next_rms, batch_m, h, gd_.scale_depth_factor);
                norm_ready = true;
                norm_q8_ready = false;
                if ((l + 1u < gd_.n_layers) || (out_last_logits != nullptr && !out_last_norm)) {
                    emit_bar();
                }
            } else {
                emit_add(gl.ds_res2, batch_m * h, batch_m * h, gd_.scale_depth_factor);
                norm_ready = false;
                norm_q8_ready = false;
                if (layer_has_ds) {
                    emit_bar();
                    emit_add(gl.ds_deepstack, batch_m * h, batch_m * h, 1.0f);
                }
                if (need_next_norm) emit_bar();
            }
        }

        if (out_last_norm) {
            if (!norm_ready) emit_rms(g_ds_out_norm_, batch_m, h);
        } else if (out_last_logits) {
            if (out_wants_dp4a) {
                if (!norm_q8_ready) {
                    emit_rms_q8(g_ds_out_norm_q8_, batch_m, h);
                    emit_bar();
                }
                for (const auto& ch : g_out_chunks_) {
                    emit_lin_dp4a(ch.ds_dp4a, ch.slice.type, 1u, ch.row_count, h, (batch_m - 1u) * h, ch.row_start);
                }
            } else {
                if (!norm_ready) {
                    emit_rms(g_ds_out_norm_, batch_m, h);
                    emit_bar();
                }
                for (const auto& ch : g_out_chunks_) {
                    emit_lin(ch.ds, ch.slice.type, 1u, ch.row_count, h, (batch_m - 1u) * h, ch.row_start);
                }
            }
        }

        if (out_last_norm || out_last_logits) {
            emit_host_read_barrier();
        }

        if (fn_.end_cmd_buf(cmd_buf_) != VK_SUCCESS || !submit_and_wait()) {
            graph_kv_owner_ = nullptr;
            return false;
        }

        if (out_last_norm) {
            const VkDeviceSize row_bytes = static_cast<VkDeviceSize>(h) * sizeof(float);
            const VkDeviceSize norm_off = g_x_norm_off_ + static_cast<VkDeviceSize>(batch_m - 1u) * row_bytes;
            invalidate_buffer(graph_act_buf_, norm_off, row_bytes);
            std::memcpy(out_last_norm, act_base + norm_off, static_cast<size_t>(row_bytes));
        } else if (out_last_logits) {
            const VkDeviceSize l_bytes = static_cast<VkDeviceSize>(gd_.vocab_size) * sizeof(float);
            invalidate_buffer(graph_act_buf_, g_logits_off_, l_bytes);
            std::memcpy(out_last_logits, act_base + g_logits_off_, static_cast<size_t>(l_bytes));
            if (gd_.logit_scale != 1.0f) {
                for (uint32_t v = 0; v < gd_.vocab_size; ++v) out_last_logits[v] *= gd_.logit_scale;
            }
            if (gd_.final_logit_softcap > 0.0f) {
                const float cap = gd_.final_logit_softcap;
                const float inv_cap = 1.0f / cap;
                for (uint32_t v = 0; v < gd_.vocab_size; ++v) {
                    out_last_logits[v] = cap * std::tanh(out_last_logits[v] * inv_cap);
                }
            }
        }
        return true;
    }

    void invalidate_llm_graph(const void* session_tag) noexcept override {
        std::lock_guard<std::mutex> lk(gpu_mu_);
        if (graph_kv_owner_ == session_tag) graph_kv_owner_ = nullptr;
    }

    bool has_active_llm_graph_session(const void* session_tag) const noexcept override {
        std::lock_guard<std::mutex> lk(gpu_mu_);
        return graph_ready_ && graph_kv_owner_ == session_tag;
    }

private:
    static VkDeviceSize align4_up(VkDeviceSize n) noexcept {
        return std::max<VkDeviceSize>(4, (n + 3u) & ~VkDeviceSize{3});
    }

    bool gpu_usable() const noexcept {
        return device_ != VK_NULL_HANDLE &&
               is_foreground_.load(std::memory_order_relaxed) &&
               !device_lost_.load(std::memory_order_relaxed);
    }

    void dispatch_elementwise(const float* a, const float* b, float* out, uint32_t n, uint32_t mode) {
        if (hybrid_dispatch_ || !gpu_usable() || pipe_elem_ == VK_NULL_HANDLE || n == 0) {
            if (mode == 0u) fallback_->swiglu(a, b, out, n);
            else if (mode == 3u) fallback_->geglu(a, b, out, n);
            else if (mode == 1u) fallback_->gelu_inplace(out, n);
            else fallback_->gelu_erf_inplace(out, n);
            return;
        }
        const VkDeviceSize bytes = static_cast<VkDeviceSize>(n) * sizeof(float);
        const uint32_t gx = (n + 127u) / 128u;
        std::lock_guard<std::mutex> lk(gpu_mu_);
        if (bytes > in_buf_.size || (b && bytes > in2_buf_.size) || bytes > out_buf_.size || gx > max_wg_count_[0]) {
            if (mode == 0u) fallback_->swiglu(a, b, out, n);
            else if (mode == 3u) fallback_->geglu(a, b, out, n);
            else if (mode == 1u) fallback_->gelu_inplace(out, n);
            else fallback_->gelu_erf_inplace(out, n);
            return;
        }
        std::memcpy(in_buf_.mapped, a, static_cast<size_t>(bytes));
        flush_buffer(in_buf_, 0, bytes);
        if (b) {
            std::memcpy(in2_buf_.mapped, b, static_cast<size_t>(bytes));
            flush_buffer(in2_buf_, 0, bytes);
        }
        update_desc_set(0,
            in_buf_.buf, 0, align4_up(bytes),
            b ? in2_buf_.buf : dummy_buf_.buf, 0, b ? align4_up(bytes) : dummy_buf_.size,
            dummy_buf_.buf, 0, dummy_buf_.size,
            out_buf_.buf, 0, align4_up(bytes));
        ElemPushHost pc {n, mode};
        if (!submit_single(pipe_elem_, 0, &pc, sizeof(pc), gx, 1, 1)) {
            if (mode == 0u) fallback_->swiglu(a, b, out, n);
            else if (mode == 3u) fallback_->geglu(a, b, out, n);
            else if (mode == 1u) fallback_->gelu_inplace(out, n);
            else fallback_->gelu_erf_inplace(out, n);
            return;
        }
        invalidate_buffer(out_buf_, 0, bytes);
        std::memcpy(out, out_buf_.mapped, static_cast<size_t>(bytes));
    }

    void run_gqa_cpu_without_write(
        uint32_t layer_idx, const float* q, float* attn_out,
        uint32_t batch_m, uint32_t start_pos,
        uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
        float scale, QuantizedKVCache& kv_cache, StaticArena& scratch
    ) {
        StaticArena::Scope scope(scratch);
        const uint32_t max_seq = start_pos + batch_m;
        float* scores = scratch.alloc_array<float>(max_seq);
        float* kv_tmp = scratch.alloc_array<float>(head_dim);
        if (!scores || !kv_tmp) return;
        const uint32_t group_ratio = n_heads / n_kv_heads;
        for (uint32_t m = 0; m < batch_m; ++m) {
            const uint32_t causal_len = start_pos + m + 1;
            for (uint32_t h = 0; h < n_heads; ++h) {
                const uint32_t kvh = h / group_ratio;
                const float* qh = q + (static_cast<size_t>(m) * n_heads + h) * head_dim;
                float max_s = -1e30f;
                for (uint32_t t = 0; t < causal_len; ++t) {
                    dequantize_row_q8_0(kv_cache.k_blocks(layer_idx, t, kvh), kv_tmp, head_dim);
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < head_dim; ++d) dot += qh[d] * kv_tmp[d];
                    scores[t] = dot * scale;
                    if (scores[t] > max_s) max_s = scores[t];
                }
                float sum = 0.0f;
                for (uint32_t t = 0; t < causal_len; ++t) {
                    scores[t] = std::exp(scores[t] - max_s);
                    sum += scores[t];
                }
                const float inv_sum = 1.0f / sum;
                float* oh = attn_out + (static_cast<size_t>(m) * n_heads + h) * head_dim;
                std::memset(oh, 0, head_dim * sizeof(float));
                for (uint32_t t = 0; t < causal_len; ++t) {
                    const float w = scores[t] * inv_sum;
                    dequantize_row_q8_0(kv_cache.v_blocks(layer_idx, t, kvh), kv_tmp, head_dim);
                    for (uint32_t d = 0; d < head_dim; ++d) oh[d] += w * kv_tmp[d];
                }
            }
        }
    }

    static uint32_t w_byte_off_hint(const void*) noexcept { return 0u; }

    void flush_buffer(const GpuBuffer& b, VkDeviceSize offset, VkDeviceSize size) noexcept {
        if (b.coherent || !fn_.flush_mem_ranges) return;
        const VkDeviceSize atom = std::max<VkDeviceSize>(non_coherent_atom_, 1);
        const VkDeviceSize aligned_off = (offset / atom) * atom;
        const VkDeviceSize end = std::min(b.alloc_size, ((offset + size + atom - 1) / atom) * atom);
        VkMappedMemoryRange rng {VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, nullptr, b.mem, aligned_off, end - aligned_off};
        fn_.flush_mem_ranges(device_, 1, &rng);
    }

    void invalidate_buffer(const GpuBuffer& b, VkDeviceSize offset, VkDeviceSize size) noexcept {
        if (b.coherent || !fn_.invalidate_mem_ranges) return;
        const VkDeviceSize atom = std::max<VkDeviceSize>(non_coherent_atom_, 1);
        const VkDeviceSize aligned_off = (offset / atom) * atom;
        const VkDeviceSize end = std::min(b.alloc_size, ((offset + size + atom - 1) / atom) * atom);
        VkMappedMemoryRange rng {VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, nullptr, b.mem, aligned_off, end - aligned_off};
        fn_.invalidate_mem_ranges(device_, 1, &rng);
    }

    VkPipeline select_matmul_pipeline(TensorType t, uint32_t in_dim, uint32_t) const noexcept {
        switch (t) {
            case TensorType::Q4_0:   return (in_dim % 32u == 0u)  ? pipe_q4_0_   : VK_NULL_HANDLE;
            case TensorType::IQ4_NL: return (in_dim % 32u == 0u)  ? pipe_iq4_nl_ : VK_NULL_HANDLE;
            case TensorType::Q8_0:   return (in_dim % 32u == 0u)  ? pipe_q8_0_   : VK_NULL_HANDLE;
            case TensorType::Q4_K:   return (in_dim % 256u == 0u) ? pipe_q4_k_   : VK_NULL_HANDLE;
            case TensorType::Q6_K:   return (in_dim % 256u == 0u) ? pipe_q6_k_   : VK_NULL_HANDLE;
            case TensorType::F32:    return pipe_f32_;
            default: return VK_NULL_HANDLE;
        }
    }

    void choose_matmul_pipe_and_rows(
        TensorType t, uint32_t in_dim, uint32_t w_byte_off, uint32_t x_elem_off,
        bool allow_fp16, VkPipeline& out_pipe, uint32_t& out_rows_per_wg
    ) const noexcept {
        const bool aligned_io = ((w_byte_off & 3u) == 0u) && ((x_elem_off & 3u) == 0u);
        const uint32_t sg_per_wg = (subgroup_size_ > 0u) ? (64u / subgroup_size_) : 1u;
        if (t == TensorType::Q4_0) {
            if (allow_fp16 && pipe_q4_0_fp16_ != VK_NULL_HANDLE && aligned_io && (in_dim & 63u) == 0u) {
                out_pipe = pipe_q4_0_fp16_;
                out_rows_per_wg = 8u;
                return;
            }
            if (pipe_q4_0_sg_ != VK_NULL_HANDLE && aligned_io && (in_dim & 63u) == 0u) {
                out_pipe = pipe_q4_0_sg_;
                out_rows_per_wg = 4u;
                return;
            }
            out_pipe = (in_dim % 32u == 0u) ? pipe_q4_0_ : VK_NULL_HANDLE;
            out_rows_per_wg = 8u;
            return;
        }
        if (t == TensorType::Q8_0) {
            if (allow_fp16 && pipe_q8_0_fp16_ != VK_NULL_HANDLE && aligned_io && (in_dim & 63u) == 0u) {
                out_pipe = pipe_q8_0_fp16_;
                out_rows_per_wg = 4u;
                return;
            }
            if (pipe_q8_0_sg_ != VK_NULL_HANDLE && aligned_io && (in_dim & 63u) == 0u) {
                out_pipe = pipe_q8_0_sg_;
                out_rows_per_wg = sg_per_wg * 4u;
                return;
            }
            out_pipe = (in_dim % 32u == 0u) ? pipe_q8_0_ : VK_NULL_HANDLE;
            out_rows_per_wg = 4u;
            return;
        }
        if (t == TensorType::Q4_K) {
            if (allow_fp16 && pipe_q4_k_fp16_ != VK_NULL_HANDLE && aligned_io && (in_dim % 256u) == 0u) {
                out_pipe = pipe_q4_k_fp16_;
                out_rows_per_wg = 4u;
                return;
            }
            if (pipe_q4_k_sg_ != VK_NULL_HANDLE && aligned_io && (in_dim % 256u) == 0u) {
                out_pipe = pipe_q4_k_sg_;
                out_rows_per_wg = sg_per_wg * 2u;
                return;
            }
            out_pipe = (in_dim % 256u == 0u) ? pipe_q4_k_ : VK_NULL_HANDLE;
            out_rows_per_wg = 4u;
            return;
        }
        if (t == TensorType::Q6_K) {
            if (allow_fp16 && pipe_q6_k_fp16_ != VK_NULL_HANDLE && aligned_io && (in_dim % 256u) == 0u) {
                out_pipe = pipe_q6_k_fp16_;
                out_rows_per_wg = 4u;
                return;
            }
            out_pipe = (in_dim % 256u == 0u) ? pipe_q6_k_ : VK_NULL_HANDLE;
            out_rows_per_wg = 4u;
            return;
        }
        if (t == TensorType::IQ4_NL) {
            out_pipe = (in_dim % 32u == 0u) ? pipe_iq4_nl_ : VK_NULL_HANDLE;
            out_rows_per_wg = 8u;
            return;
        }
        out_pipe = select_matmul_pipeline(t, in_dim, w_byte_off);
        out_rows_per_wg = 4u;
    }

    bool resolve_weight_binding(
        const uint8_t* w_u8,
        VkDeviceSize w_bytes,
        VkBuffer& out_buf,
        VkDeviceSize& out_bind_off,
        VkDeviceSize& out_bind_range,
        uint32_t& out_w_byte_off
    ) {
        const VkDeviceSize align = std::max<VkDeviceSize>(min_storage_align_, 4);
        if (mmap_weight_buf_.buf != VK_NULL_HANDLE &&
            w_u8 >= mmap_aligned_base_ &&
            w_u8 + w_bytes <= mmap_aligned_end_) {
            const VkDeviceSize raw_off = static_cast<VkDeviceSize>(w_u8 - mmap_aligned_base_);
            const VkDeviceSize b_off = (raw_off / align) * align;
            const VkDeviceSize rem = raw_off - b_off;
            const VkDeviceSize range = align4_up(rem + w_bytes);
            if (range <= max_storage_buffer_range_ && b_off + range <= mmap_weight_buf_.size) {
                out_buf = mmap_weight_buf_.buf;
                out_bind_off = b_off;
                out_bind_range = range;
                out_w_byte_off = static_cast<uint32_t>(rem);
                return true;
            }
            return false;
        }

        // In hybrid production mode, never copy unmapped weights into GPU RAM during decode!
        if (hybrid_dispatch_ || DecodeAllocationTracker::is_in_decode_scope()) {
            return false;
        }

        const VkDeviceSize needed = align4_up(w_bytes);
        if (needed > max_storage_buffer_range_) return false;
        if (needed > weight_stage_buf_.size) {
            if (!grow_buffer(weight_stage_buf_, needed)) return false;
            cached_w_ptr_ = nullptr;
            cached_w_bytes_ = 0;
        }
        if (cached_w_ptr_ != w_u8 || cached_w_bytes_ != w_bytes) {
            std::memcpy(weight_stage_buf_.mapped, w_u8, static_cast<size_t>(w_bytes));
            flush_buffer(weight_stage_buf_, 0, w_bytes);
            cached_w_ptr_ = w_u8;
            cached_w_bytes_ = w_bytes;
        }
        out_buf = weight_stage_buf_.buf;
        out_bind_off = 0;
        out_bind_range = needed;
        out_w_byte_off = 0;
        return true;
    }

    uint32_t find_memory_type(
        uint32_t type_bits,
        VkMemoryPropertyFlags required,
        VkMemoryPropertyFlags preferred
    ) const noexcept {
        uint32_t fallback_idx = UINT32_MAX;
        for (uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
            if ((type_bits & (1u << i)) == 0) continue;
            const VkMemoryPropertyFlags flags = mem_props_.memoryTypes[i].propertyFlags;
            if ((flags & required) == required) {
                if ((flags & preferred) == preferred) return i;
                if (fallback_idx == UINT32_MAX) fallback_idx = i;
            }
        }
        return fallback_idx;
    }

    bool create_host_buffer(GpuBuffer& out, VkDeviceSize bytes) {
        out = {};
        VkBufferCreateInfo bci {};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = std::max<VkDeviceSize>(bytes, 16);
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (fn_.create_buffer(device_, &bci, nullptr, &out.buf) != VK_SUCCESS) {
            out.buf = VK_NULL_HANDLE;
            return false;
        }
        VkMemoryRequirements mr {};
        fn_.get_buf_mem_reqs(device_, out.buf, &mr);
        const VkMemoryPropertyFlags DL = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        const VkMemoryPropertyFlags HV = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
        const VkMemoryPropertyFlags HC = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        const VkMemoryPropertyFlags HCA = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        // Prefer CPU-cached unified RAM (huge speedup on Adreno 740 memType[6]=0xf & Mali-G52 memType[1]=0xb!)
        uint32_t mem_idx = find_memory_type(mr.memoryTypeBits, DL | HV | HC | HCA, 0);
        if (mem_idx == UINT32_MAX && fn_.flush_mem_ranges && fn_.invalidate_mem_ranges) {
            mem_idx = find_memory_type(mr.memoryTypeBits, DL | HV | HCA, 0);
        }
        if (mem_idx == UINT32_MAX) {
            mem_idx = find_memory_type(mr.memoryTypeBits, DL | HV | HC, 0);
        }
        if (mem_idx == UINT32_MAX) {
            mem_idx = find_memory_type(mr.memoryTypeBits, HV | HC, 0);
        }
        if (mem_idx == UINT32_MAX) {
            destroy_buffer(out);
            return false;
        }
        out.coherent = (mem_props_.memoryTypes[mem_idx].propertyFlags & HC) != 0;
        VkMemoryAllocateInfo mai {};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = mem_idx;
        if (fn_.alloc_memory(device_, &mai, nullptr, &out.mem) != VK_SUCCESS ||
            fn_.bind_buf_mem(device_, out.buf, out.mem, 0) != VK_SUCCESS ||
            fn_.map_memory(device_, out.mem, 0, mr.size, 0, &out.mapped) != VK_SUCCESS) {
            destroy_buffer(out);
            return false;
        }
        out.size = bci.size;
        out.alloc_size = mr.size;
        return true;
    }

    bool grow_buffer(GpuBuffer& buf, VkDeviceSize min_bytes) {
        GpuBuffer next {};
        if (!create_host_buffer(next, min_bytes)) return false;
        destroy_buffer(buf);
        buf = next;
        return true;
    }

    void destroy_buffer(GpuBuffer& b) noexcept {
        if (!device_) { b = {}; return; }
        if (b.mapped && !b.imported_host) fn_.unmap_memory(device_, b.mem);
        if (b.buf) fn_.destroy_buffer(device_, b.buf, nullptr);
        if (b.mem) fn_.free_memory(device_, b.mem, nullptr);
        b = {};
    }

    void update_desc_set(
        uint32_t set_idx,
        VkBuffer b0, VkDeviceSize o0, VkDeviceSize r0,
        VkBuffer b1, VkDeviceSize o1, VkDeviceSize r1,
        VkBuffer b2, VkDeviceSize o2, VkDeviceSize r2,
        VkBuffer b3, VkDeviceSize o3, VkDeviceSize r3
    ) {
        VkDescriptorBufferInfo bi[4] = {
            {b0, o0, r0}, {b1, o1, r1}, {b2, o2, r2}, {b3, o3, r3}
        };
        VkWriteDescriptorSet w[4] {};
        for (uint32_t i = 0; i < 4; ++i) {
            w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w[i].dstSet = desc_sets_[set_idx];
            w[i].dstBinding = i;
            w[i].descriptorCount = 1;
            w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            w[i].pBufferInfo = &bi[i];
        }
        fn_.update_desc_sets(device_, 4, w, 0, nullptr);
    }

    void emit_host_read_barrier() noexcept {
        VkMemoryBarrier hbar {};
        hbar.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        hbar.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        hbar.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        fn_.cmd_barrier(cmd_buf_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                        0, 1, &hbar, 0, nullptr, 0, nullptr);
    }

    bool submit_and_wait() {
        fn_.reset_fences(device_, 1, &fence_);
        VkSubmitInfo si {};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd_buf_;
        VkResult sr = fn_.queue_submit(queue_, 1, &si, fence_);
        if (sr != VK_SUCCESS) {
            if (sr == VK_ERROR_DEVICE_LOST) device_lost_.store(true, std::memory_order_relaxed);
            return false;
        }
        VkResult wr = fn_.wait_for_fences(device_, 1, &fence_, VK_TRUE, 5000000000ULL);
        if (wr != VK_SUCCESS) {
            if (wr == VK_ERROR_DEVICE_LOST) device_lost_.store(true, std::memory_order_relaxed);
            return false;
        }
        return true;
    }

    bool submit_single(
        VkPipeline pipe,
        uint32_t set_idx,
        const void* push_data,
        uint32_t push_bytes,
        uint32_t gx, uint32_t gy, uint32_t gz
    ) {
        fn_.reset_cmd_buf(cmd_buf_, 0);
        VkCommandBufferBeginInfo bi {};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (fn_.begin_cmd_buf(cmd_buf_, &bi) != VK_SUCCESS) return false;
        fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &desc_sets_[set_idx], 0, nullptr);
        if (push_data && push_bytes > 0) {
            fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes, push_data);
        }
        fn_.cmd_dispatch(cmd_buf_, gx, gy, gz);
        emit_host_read_barrier();
        if (fn_.end_cmd_buf(cmd_buf_) != VK_SUCCESS) return false;
        return submit_and_wait();
    }

    bool select_physical_device() {
        uint32_t count = 0;
        if (fn_.enum_phys_devs(instance_, &count, nullptr) != VK_SUCCESS || count == 0) return false;
        std::vector<VkPhysicalDevice> devs(count);
        if (fn_.enum_phys_devs(instance_, &count, devs.data()) != VK_SUCCESS) return false;

        int best_score = -1;
        for (VkPhysicalDevice d : devs) {
            VkPhysicalDeviceProperties props {};
            fn_.get_phys_props(d, &props);

            uint32_t qcount = 0;
            fn_.get_queue_fam_props(d, &qcount, nullptr);
            if (qcount == 0) continue;
            std::vector<VkQueueFamilyProperties> qprops(qcount);
            fn_.get_queue_fam_props(d, &qcount, qprops.data());

            uint32_t chosen_qf = UINT32_MAX;
            for (uint32_t i = 0; i < qcount; ++i) {
                if ((qprops[i].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0) {
                    chosen_qf = i;
                    // Prefer dedicated compute queue only if it also supports timestamps, else take first compute.
                    if (qprops[i].timestampValidBits > 0) break;
                }
            }
            if (chosen_qf == UINT32_MAX) continue;

            int score = 1;
            if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) score = 100;
            else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) score = 80;
            else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU) score = 40;
            else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) score = 10;

            if (score > best_score) {
                best_score = score;
                phys_dev_ = d;
                queue_family_ = chosen_qf;
                timestamp_valid_bits_ = qprops[chosen_qf].timestampValidBits;
                timestamp_period_ns_ = props.limits.timestampPeriod;
                min_storage_align_ = std::max<VkDeviceSize>(props.limits.minStorageBufferOffsetAlignment, 4);
                non_coherent_atom_ = std::max<VkDeviceSize>(props.limits.nonCoherentAtomSize, 1);
                phys_api_version_ = props.apiVersion;
                max_storage_buffer_range_ = props.limits.maxStorageBufferRange;
                max_wg_count_[0] = props.limits.maxComputeWorkGroupCount[0];
                max_wg_count_[1] = props.limits.maxComputeWorkGroupCount[1];
                max_wg_count_[2] = props.limits.maxComputeWorkGroupCount[2];
                std::snprintf(display_name_, sizeof(display_name_), "Vulkan (%.96s)", props.deviceName);
            }
        }
        if (phys_dev_ == VK_NULL_HANDLE) return false;
        fn_.get_phys_mem_props(phys_dev_, &mem_props_);
        if (fn_.get_phys_props2 && phys_api_version_ >= VK_API_VERSION_1_1) {
            VkPhysicalDeviceSubgroupProperties sg {};
            sg.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
            VkPhysicalDeviceProperties2 p2 {};
            p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
            p2.pNext = &sg;
            fn_.get_phys_props2(phys_dev_, &p2);
            const VkSubgroupFeatureFlags req_ops =
                VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
            const char* disable_sg = std::getenv("POCKETRT_DISABLE_VK_SG");
            const bool sg_disabled = (disable_sg && disable_sg[0] == '1');
            if (!sg_disabled &&
                (sg.supportedOperations & req_ops) == req_ops &&
                (sg.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0 &&
                sg.subgroupSize >= 8u && sg.subgroupSize <= 64u &&
                (64u % sg.subgroupSize) == 0u) {
                has_subgroup_arith_ = true;
                subgroup_size_ = sg.subgroupSize;
                has_subgroup_shuffle_ = (sg.supportedOperations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT) != 0;
            }
        }
        return true;
    }

    bool create_logical_device() {
        bool has_fp16_ext = false;
        uint32_t ext_count = 0;
        bool dev_has_dp4a_ext = false;
        if (fn_.enum_dev_exts(phys_dev_, nullptr, &ext_count, nullptr) == VK_SUCCESS && ext_count > 0) {
            std::vector<VkExtensionProperties> exts(ext_count);
            if (fn_.enum_dev_exts(phys_dev_, nullptr, &ext_count, exts.data()) == VK_SUCCESS) {
                for (const auto& e : exts) {
                    if (std::strcmp(e.extensionName, VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME) == 0) {
                        has_ext_host_mem_ = true;
                    } else if (std::strcmp(e.extensionName, VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME) == 0) {
                        dev_has_dp4a_ext = true;
                    } else if (std::strcmp(e.extensionName, VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME) == 0) {
                        has_fp16_ext = true;
                    }
                }
            }
        }

        const char* disable_dp4a = std::getenv("POCKETRT_DISABLE_VK_DP4A");
        const bool dp4a_disabled = (disable_dp4a && disable_dp4a[0] == '1');
        bool enable_dp4a_ext = false;
        if (!dp4a_disabled && has_subgroup_arith_ && fn_.get_phys_props2 && fn_.get_phys_feats2 &&
            (dev_has_dp4a_ext || phys_api_version_ >= VK_API_VERSION_1_3)) {
            VkPhysicalDeviceShaderIntegerDotProductFeaturesKHR dpf {};
            dpf.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES_KHR;
            VkPhysicalDeviceFeatures2 f2 {};
            f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            f2.pNext = &dpf;
            fn_.get_phys_feats2(phys_dev_, &f2);

            VkPhysicalDeviceShaderIntegerDotProductPropertiesKHR dpp {};
            dpp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES_KHR;
            VkPhysicalDeviceProperties2 p2 {};
            p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
            p2.pNext = &dpp;
            fn_.get_phys_props2(phys_dev_, &p2);

            if (dpf.shaderIntegerDotProduct == VK_TRUE &&
                dpp.integerDotProduct4x8BitPackedSignedAccelerated == VK_TRUE) {
                has_int_dot_prod_ = true;
                enable_dp4a_ext = dev_has_dp4a_ext;
            }
        }

        if (has_ext_host_mem_ && fn_.get_phys_props2) {
            VkPhysicalDeviceExternalMemoryHostPropertiesEXT host_props {};
            host_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT;
            VkPhysicalDeviceProperties2 p2 {};
            p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
            p2.pNext = &host_props;
            fn_.get_phys_props2(phys_dev_, &p2);
            host_import_align_ = host_props.minImportedHostPointerAlignment;
        } else {
            has_ext_host_mem_ = false;
        }

        if ((has_fp16_ext || phys_api_version_ >= VK_API_VERSION_1_2) && fn_.get_phys_feats2 &&
            phys_api_version_ >= VK_API_VERSION_1_1) {
            VkPhysicalDeviceShaderFloat16Int8Features f16_query {};
            f16_query.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
            VkPhysicalDeviceFeatures2 f2 {};
            f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            f2.pNext = &f16_query;
            fn_.get_phys_feats2(phys_dev_, &f2);
            if (f16_query.shaderFloat16 == VK_TRUE) {
                has_shader_fp16_ = true;
            }
        }

        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci {};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = queue_family_;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;

        const char* enabled_exts[3] {};
        uint32_t n_exts = 0;
        if (has_ext_host_mem_) enabled_exts[n_exts++] = VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME;
        if (has_shader_fp16_ && has_fp16_ext) enabled_exts[n_exts++] = VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME;
        if (enable_dp4a_ext) enabled_exts[n_exts++] = VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME;

        VkPhysicalDeviceShaderIntegerDotProductFeaturesKHR dp_enable {};
        dp_enable.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES_KHR;
        dp_enable.shaderIntegerDotProduct = VK_TRUE;

        VkPhysicalDeviceShaderFloat16Int8Features f16_en {};
        f16_en.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
        f16_en.shaderFloat16 = VK_TRUE;
        f16_en.pNext = has_int_dot_prod_ ? &dp_enable : nullptr;

        VkDeviceCreateInfo dci {};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.pNext = has_shader_fp16_
            ? static_cast<void*>(&f16_en)
            : (has_int_dot_prod_ ? static_cast<void*>(&dp_enable) : nullptr);
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = n_exts;
        dci.ppEnabledExtensionNames = n_exts ? enabled_exts : nullptr;

        if (fn_.create_device(phys_dev_, &dci, nullptr, &device_) != VK_SUCCESS || device_ == VK_NULL_HANDLE) {
            has_ext_host_mem_ = false;
            has_shader_fp16_ = false;
            has_int_dot_prod_ = false;
            dci.pNext = nullptr;
            dci.enabledExtensionCount = 0;
            dci.ppEnabledExtensionNames = nullptr;
            if (fn_.create_device(phys_dev_, &dci, nullptr, &device_) != VK_SUCCESS) return false;
        }

        auto load_dev = [&](auto& ptr, const char* sym) {
            ptr = reinterpret_cast<std::remove_reference_t<decltype(ptr)>>(
                fn_.get_device_proc_addr(device_, sym));
            return ptr != nullptr;
        };

        if (!load_dev(fn_.destroy_device, "vkDestroyDevice") ||
            !load_dev(fn_.get_device_queue, "vkGetDeviceQueue") ||
            !load_dev(fn_.create_cmd_pool, "vkCreateCommandPool") ||
            !load_dev(fn_.destroy_cmd_pool, "vkDestroyCommandPool") ||
            !load_dev(fn_.alloc_cmd_bufs, "vkAllocateCommandBuffers") ||
            !load_dev(fn_.begin_cmd_buf, "vkBeginCommandBuffer") ||
            !load_dev(fn_.end_cmd_buf, "vkEndCommandBuffer") ||
            !load_dev(fn_.reset_cmd_buf, "vkResetCommandBuffer") ||
            !load_dev(fn_.create_fence, "vkCreateFence") ||
            !load_dev(fn_.destroy_fence, "vkDestroyFence") ||
            !load_dev(fn_.reset_fences, "vkResetFences") ||
            !load_dev(fn_.wait_for_fences, "vkWaitForFences") ||
            !load_dev(fn_.queue_submit, "vkQueueSubmit") ||
            !load_dev(fn_.create_buffer, "vkCreateBuffer") ||
            !load_dev(fn_.destroy_buffer, "vkDestroyBuffer") ||
            !load_dev(fn_.get_buf_mem_reqs, "vkGetBufferMemoryRequirements") ||
            !load_dev(fn_.alloc_memory, "vkAllocateMemory") ||
            !load_dev(fn_.free_memory, "vkFreeMemory") ||
            !load_dev(fn_.bind_buf_mem, "vkBindBufferMemory") ||
            !load_dev(fn_.map_memory, "vkMapMemory") ||
            !load_dev(fn_.unmap_memory, "vkUnmapMemory") ||
            !load_dev(fn_.create_shader, "vkCreateShaderModule") ||
            !load_dev(fn_.destroy_shader, "vkDestroyShaderModule") ||
            !load_dev(fn_.create_ds_layout, "vkCreateDescriptorSetLayout") ||
            !load_dev(fn_.destroy_ds_layout, "vkDestroyDescriptorSetLayout") ||
            !load_dev(fn_.create_desc_pool, "vkCreateDescriptorPool") ||
            !load_dev(fn_.destroy_desc_pool, "vkDestroyDescriptorPool") ||
            !load_dev(fn_.alloc_desc_sets, "vkAllocateDescriptorSets") ||
            !load_dev(fn_.update_desc_sets, "vkUpdateDescriptorSets") ||
            !load_dev(fn_.create_pipe_layout, "vkCreatePipelineLayout") ||
            !load_dev(fn_.destroy_pipe_layout, "vkDestroyPipelineLayout") ||
            !load_dev(fn_.create_compute_pipes, "vkCreateComputePipelines") ||
            !load_dev(fn_.destroy_pipeline, "vkDestroyPipeline") ||
            !load_dev(fn_.cmd_bind_pipe, "vkCmdBindPipeline") ||
            !load_dev(fn_.cmd_bind_ds, "vkCmdBindDescriptorSets") ||
            !load_dev(fn_.cmd_push_consts, "vkCmdPushConstants") ||
            !load_dev(fn_.cmd_dispatch, "vkCmdDispatch") ||
            !load_dev(fn_.cmd_barrier, "vkCmdPipelineBarrier")) {
            return false;
        }
        load_dev(fn_.flush_mem_ranges, "vkFlushMappedMemoryRanges");
        load_dev(fn_.invalidate_mem_ranges, "vkInvalidateMappedMemoryRanges");
        load_dev(fn_.create_query_pool, "vkCreateQueryPool");
        load_dev(fn_.destroy_query_pool, "vkDestroyQueryPool");
        load_dev(fn_.cmd_reset_query_pool, "vkCmdResetQueryPool");
        load_dev(fn_.cmd_write_ts, "vkCmdWriteTimestamp");
        load_dev(fn_.get_query_results, "vkGetQueryPoolResults");

        fn_.get_device_queue(device_, queue_family_, 0, &queue_);
        return queue_ != VK_NULL_HANDLE;
    }

    VkPipeline make_pipeline(const uint32_t* spv_words, size_t word_count) {
        VkShaderModuleCreateInfo smci {};
        smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smci.codeSize = word_count * sizeof(uint32_t);
        smci.pCode = spv_words;
        VkShaderModule mod = VK_NULL_HANDLE;
        if (fn_.create_shader(device_, &smci, nullptr, &mod) != VK_SUCCESS) return VK_NULL_HANDLE;

        VkComputePipelineCreateInfo pci {};
        pci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        pci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        pci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        pci.stage.module = mod;
        pci.stage.pName = "main";
        pci.layout = pipe_layout_;

        VkPipeline pipe = VK_NULL_HANDLE;
        VkResult r = fn_.create_compute_pipes(device_, VK_NULL_HANDLE, 1, &pci, nullptr, &pipe);
        fn_.destroy_shader(device_, mod, nullptr);
        return (r == VK_SUCCESS) ? pipe : VK_NULL_HANDLE;
    }

    bool create_resources_and_pipelines() {
        VkCommandPoolCreateInfo cpci {};
        cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cpci.queueFamilyIndex = queue_family_;
        if (fn_.create_cmd_pool(device_, &cpci, nullptr, &cmd_pool_) != VK_SUCCESS) return false;

        VkCommandBufferAllocateInfo cbai {};
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = cmd_pool_;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        if (fn_.alloc_cmd_bufs(device_, &cbai, &cmd_buf_) != VK_SUCCESS) return false;

        VkFenceCreateInfo fci {};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        if (fn_.create_fence(device_, &fci, nullptr, &fence_) != VK_SUCCESS) return false;

        // Shared 4-binding storage buffer layout + single 64-byte push constant range
        VkDescriptorSetLayoutBinding bindings[4] {};
        for (uint32_t i = 0; i < 4; ++i) {
            bindings[i].binding = i;
            bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[i].descriptorCount = 1;
            bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo dslci {};
        dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = 4;
        dslci.pBindings = bindings;
        if (fn_.create_ds_layout(device_, &dslci, nullptr, &ds_layout_) != VK_SUCCESS) return false;

        VkDescriptorPoolSize pool_sz {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kNumDescSets * 4u};
        VkDescriptorPoolCreateInfo dpci {};
        dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets = kNumDescSets;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes = &pool_sz;
        if (fn_.create_desc_pool(device_, &dpci, nullptr, &desc_pool_) != VK_SUCCESS) return false;

        VkDescriptorSetLayout layouts[kNumDescSets];
        for (uint32_t i = 0; i < kNumDescSets; ++i) layouts[i] = ds_layout_;
        VkDescriptorSetAllocateInfo dsai {};
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = desc_pool_;
        dsai.descriptorSetCount = kNumDescSets;
        dsai.pSetLayouts = layouts;
        if (fn_.alloc_desc_sets(device_, &dsai, desc_sets_) != VK_SUCCESS) return false;

        VkPushConstantRange pcr {VK_SHADER_STAGE_COMPUTE_BIT, 0, static_cast<uint32_t>(kPushConstBytes)};
        VkPipelineLayoutCreateInfo plci {};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &ds_layout_;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pcr;
        if (fn_.create_pipe_layout(device_, &plci, nullptr, &pipe_layout_) != VK_SUCCESS) return false;

        // Always build the 3 startup-critical pipelines (~40 ms): Q4_0 self-test + NV12/RGBA GPU preprocess + patch hash.
        // Remaining 21 LLM graph/compute pipelines compile on demand (ensure_compute_pipelines_locked), saving ~900 ms
        // on every Android cold launch when AUTO mode runs zero-copy Arm64 SDOT/BFMMLA!
        #define BUILD_PIPE(dst, arr) \
            dst = make_pipeline(vk_spv::arr, sizeof(vk_spv::arr) / sizeof(uint32_t)); \
            if ((dst) == VK_NULL_HANDLE) return false;

        BUILD_PIPE(pipe_q4_0_,          k_q4_0_matmul)
        BUILD_PIPE(pipe_img_,           k_image_preprocess)
        BUILD_PIPE(pipe_hash_,          k_patch_hash)
        #undef BUILD_PIPE

        // Optional GPU timestamp query pool for pure HW kernel profiling
        if (timestamp_valid_bits_ > 0 && fn_.create_query_pool && fn_.cmd_reset_query_pool &&
            fn_.cmd_write_ts && fn_.get_query_results) {
            VkQueryPoolCreateInfo qpci {};
            qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
            qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
            qpci.queryCount = 2;
            fn_.create_query_pool(device_, &qpci, nullptr, &query_pool_);
        }

        // Pre-allocate persistent coherent buffers (sized respectfully for 4GB devices)
        const uint64_t ram = query_total_physical_ram_bytes();
        const VkDeviceSize io_sz = (ram <= (5ULL * 1024ULL * 1024ULL * 1024ULL))
            ? (4ULL * 1024ULL * 1024ULL)
            : (8ULL * 1024ULL * 1024ULL);
        const VkDeviceSize stage_sz = hybrid_dispatch_ ? 8192u : (8ULL * 1024ULL * 1024ULL);

        if (!create_host_buffer(in_buf_, io_sz) ||
            !create_host_buffer(in2_buf_, io_sz) ||
            !create_host_buffer(aux_buf_, 2ULL * 1024ULL * 1024ULL) ||
            !create_host_buffer(out_buf_, io_sz) ||
            !create_host_buffer(weight_stage_buf_, stage_sz) ||
            !create_host_buffer(dummy_buf_, 256)) {
            return false;
        }
        if (has_int_dot_prod_) {
            if (!create_host_buffer(xq_buf_, 1024ULL * 1024ULL) ||
                !create_host_buffer(xm_buf_, 256ULL * 1024ULL)) {
                has_int_dot_prod_ = false;
            }
        }
        if (!hybrid_dispatch_ && !ensure_compute_pipelines_locked()) {
            return false;
        }
        return true;
    }

    bool ensure_compute_pipelines_locked() {
        if (compute_pipes_ready_) return true;
        #define BUILD_PIPE(dst, arr) \
            if ((dst) == VK_NULL_HANDLE) { \
                dst = make_pipeline(vk_spv::arr, sizeof(vk_spv::arr) / sizeof(uint32_t)); \
                if ((dst) == VK_NULL_HANDLE) return false; \
            }
        BUILD_PIPE(pipe_q8_0_,          k_q8_0_matmul)
        BUILD_PIPE(pipe_q4_k_,          k_q4_k_matmul)
        BUILD_PIPE(pipe_q6_k_,          k_q6_k_matmul)
        BUILD_PIPE(pipe_iq4_nl_,        k_iq4_nl_matmul)
        BUILD_PIPE(pipe_f32_,           k_f32_matmul)
        BUILD_PIPE(pipe_rmsnorm_,       k_rmsnorm)
        BUILD_PIPE(pipe_layernorm_,     k_layernorm)
        BUILD_PIPE(pipe_rope_,          k_rope)
        BUILD_PIPE(pipe_imrope_,        k_imrope)
        BUILD_PIPE(pipe_elem_,          k_elementwise)
        BUILD_PIPE(pipe_gqa_,           k_gqa_attention_q8kv)
        BUILD_PIPE(pipe_add_,           k_vec_add_bias)
        BUILD_PIPE(pipe_kv_write_,      k_kv_write_q8)
        BUILD_PIPE(pipe_kv_write_q4_,   k_kv_write_q4)
        BUILD_PIPE(pipe_lfm2_shortconv_,k_lfm2_shortconv)
        #undef BUILD_PIPE

        if (!pipe_rope_k_kv_w_) {
            pipe_rope_k_kv_w_ = make_pipeline(vk_spv::k_rope_k_kv_write_q8,
                                              sizeof(vk_spv::k_rope_k_kv_write_q8) / sizeof(uint32_t));
        }
        if (has_subgroup_arith_) {
            if (!pipe_q4_0_sg_)    pipe_q4_0_sg_    = make_pipeline(vk_spv::k_q4_0_matmul_sg,   sizeof(vk_spv::k_q4_0_matmul_sg) / sizeof(uint32_t));
            if (!pipe_q8_0_sg_)    pipe_q8_0_sg_    = make_pipeline(vk_spv::k_q8_0_matmul_sg,   sizeof(vk_spv::k_q8_0_matmul_sg) / sizeof(uint32_t));
            if (!pipe_q4_k_sg_)    pipe_q4_k_sg_    = make_pipeline(vk_spv::k_q4_k_matmul_sg,   sizeof(vk_spv::k_q4_k_matmul_sg) / sizeof(uint32_t));
            if (!pipe_rmsnorm_sg_) pipe_rmsnorm_sg_ = make_pipeline(vk_spv::k_rmsnorm_sg,       sizeof(vk_spv::k_rmsnorm_sg) / sizeof(uint32_t));
            if (!pipe_add_rms_sg_) pipe_add_rms_sg_ = make_pipeline(vk_spv::k_add_rmsnorm_sg,   sizeof(vk_spv::k_add_rmsnorm_sg) / sizeof(uint32_t));
            if (!pipe_gqa_sg_)     pipe_gqa_sg_     = make_pipeline(vk_spv::k_gqa_attention_sg, sizeof(vk_spv::k_gqa_attention_sg) / sizeof(uint32_t));
            if (has_subgroup_shuffle_ && subgroup_size_ >= 32u) {
                if (!pipe_q4_0_gemm_sg_) pipe_q4_0_gemm_sg_ = make_pipeline(vk_spv::k_q4_0_gemm_sg, sizeof(vk_spv::k_q4_0_gemm_sg) / sizeof(uint32_t));
                if (!pipe_q8_0_gemm_sg_) pipe_q8_0_gemm_sg_ = make_pipeline(vk_spv::k_q8_0_gemm_sg, sizeof(vk_spv::k_q8_0_gemm_sg) / sizeof(uint32_t));
                if (!pipe_q4_k_gemm_sg_) pipe_q4_k_gemm_sg_ = make_pipeline(vk_spv::k_q4_k_gemm_sg, sizeof(vk_spv::k_q4_k_gemm_sg) / sizeof(uint32_t));
            }
            if (has_shader_fp16_) {
                if (!pipe_q4_0_fp16_) pipe_q4_0_fp16_ = make_pipeline(vk_spv::k_q4_0_matmul_fp16, sizeof(vk_spv::k_q4_0_matmul_fp16) / sizeof(uint32_t));
                if (!pipe_q8_0_fp16_) pipe_q8_0_fp16_ = make_pipeline(vk_spv::k_q8_0_matmul_fp16, sizeof(vk_spv::k_q8_0_matmul_fp16) / sizeof(uint32_t));
                if (!pipe_q4_k_fp16_) pipe_q4_k_fp16_ = make_pipeline(vk_spv::k_q4_k_matmul_fp16, sizeof(vk_spv::k_q4_k_matmul_fp16) / sizeof(uint32_t));
                if (!pipe_q6_k_fp16_) pipe_q6_k_fp16_ = make_pipeline(vk_spv::k_q6_k_matmul_fp16, sizeof(vk_spv::k_q6_k_matmul_fp16) / sizeof(uint32_t));
            }
            if (has_int_dot_prod_ && has_subgroup_shuffle_ && subgroup_size_ >= 64u) {
                if (!pipe_quant_x_q8_)    pipe_quant_x_q8_    = make_pipeline(vk_spv::k_quantize_x_q8,     sizeof(vk_spv::k_quantize_x_q8) / sizeof(uint32_t));
                if (!pipe_q4_0_dp4a_)     pipe_q4_0_dp4a_     = make_pipeline(vk_spv::k_q4_0_matmul_dp4a,  sizeof(vk_spv::k_q4_0_matmul_dp4a) / sizeof(uint32_t));
                if (!pipe_q8_0_dp4a_)     pipe_q8_0_dp4a_     = make_pipeline(vk_spv::k_q8_0_matmul_dp4a,  sizeof(vk_spv::k_q8_0_matmul_dp4a) / sizeof(uint32_t));
                if (!pipe_rms_q8_sg_)     pipe_rms_q8_sg_     = make_pipeline(vk_spv::k_rmsnorm_q8_sg,     sizeof(vk_spv::k_rmsnorm_q8_sg) / sizeof(uint32_t));
                if (!pipe_add_rms_q8_sg_) pipe_add_rms_q8_sg_ = make_pipeline(vk_spv::k_add_rmsnorm_q8_sg, sizeof(vk_spv::k_add_rmsnorm_q8_sg) / sizeof(uint32_t));
                if (!pipe_swiglu_q8_)     pipe_swiglu_q8_     = make_pipeline(vk_spv::k_swiglu_q8,         sizeof(vk_spv::k_swiglu_q8) / sizeof(uint32_t));
            }
        }
        validate_subgroup_pipelines_locked();
        compute_pipes_ready_ = true;
        return true;
    }

    void validate_subgroup_pipelines_locked() {
        StaticArena dummy_arena;
        // Validate subgroup-accelerated Q4_0 pipeline (if enabled) with in_dim = 64.
        if (pipe_q4_0_sg_ != VK_NULL_HANDLE && weight_stage_buf_.size >= 8 * sizeof(BlockQ4_0)) {
            alignas(4) float w64[256];
            alignas(4) float x64[64];
            for (int i = 0; i < 256; ++i) w64[i] = static_cast<float>((i % 17) - 8) * 0.1f;
            for (int i = 0; i < 64; ++i) x64[i] = static_cast<float>((i % 9) - 4) * 0.2f;
            BlockQ4_0 q64[8];
            for (int r = 0; r < 4; ++r) quantize_row_q4_0(w64 + r * 64, q64 + r * 2, 64);
            float ry[4] = {0}, gy[4] = {0};
            fallback_->matvec(TensorType::Q4_0, q64, x64, ry, 4, 64, dummy_arena);
            std::memcpy(weight_stage_buf_.mapped, q64, sizeof(q64));
            std::memcpy(in_buf_.mapped, x64, sizeof(x64));
            flush_buffer(weight_stage_buf_, 0, sizeof(q64));
            flush_buffer(in_buf_, 0, sizeof(x64));
            update_desc_set(0,
                weight_stage_buf_.buf, 0, align4_up(sizeof(q64)),
                in_buf_.buf, 0, sizeof(x64),
                out_buf_.buf, 0, sizeof(ry),
                dummy_buf_.buf, 0, dummy_buf_.size);
            MatmulPushHost pc64 {0u, 1u, 4u, 64u, 0u, 0u};
            if (submit_single(pipe_q4_0_sg_, 0, &pc64, sizeof(pc64), 1, 1, 1)) {
                invalidate_buffer(out_buf_, 0, sizeof(ry));
                std::memcpy(gy, out_buf_.mapped, sizeof(ry));
                for (int i = 0; i < 4; ++i) {
                    if (!std::isfinite(gy[i]) || std::fabs(gy[i] - ry[i]) > 1e-2f) {
                        fn_.destroy_pipeline(device_, pipe_q4_0_sg_, nullptr);
                        pipe_q4_0_sg_ = VK_NULL_HANDLE;
                        break;
                    }
                }
            } else {
                fn_.destroy_pipeline(device_, pipe_q4_0_sg_, nullptr);
                pipe_q4_0_sg_ = VK_NULL_HANDLE;
            }
        }

        // Validate FP16-ALU Q4_0 pipeline across 2 workgroups (16 rows x 64) to catch subgroup/row driver bugs!
        if (pipe_q4_0_fp16_ != VK_NULL_HANDLE && weight_stage_buf_.size >= 32 * sizeof(BlockQ4_0)) {
            alignas(4) float w16[16 * 64];
            alignas(4) float x64[64];
            for (int i = 0; i < 16 * 64; ++i) w16[i] = static_cast<float>((i % 17) - 8) * 0.1f;
            for (int i = 0; i < 64; ++i) x64[i] = static_cast<float>((i % 9) - 4) * 0.2f;
            BlockQ4_0 q16[32];
            for (int r = 0; r < 16; ++r) quantize_row_q4_0(w16 + r * 64, q16 + r * 2, 64);
            float ry[16] = {0}, gy[16] = {0};
            fallback_->matvec(TensorType::Q4_0, q16, x64, ry, 16, 64, dummy_arena);
            std::memcpy(weight_stage_buf_.mapped, q16, sizeof(q16));
            std::memcpy(in_buf_.mapped, x64, sizeof(x64));
            flush_buffer(weight_stage_buf_, 0, sizeof(q16));
            flush_buffer(in_buf_, 0, sizeof(x64));
            update_desc_set(0,
                weight_stage_buf_.buf, 0, align4_up(sizeof(q16)),
                in_buf_.buf, 0, sizeof(x64),
                out_buf_.buf, 0, sizeof(ry),
                dummy_buf_.buf, 0, dummy_buf_.size);
            MatmulPushHost pc16 {0u, 1u, 16u, 64u, 0u, 0u};
            bool ok_fp16 = false;
            if (submit_single(pipe_q4_0_fp16_, 0, &pc16, sizeof(pc16), 2, 1, 1)) {
                invalidate_buffer(out_buf_, 0, sizeof(ry));
                std::memcpy(gy, out_buf_.mapped, sizeof(ry));
                ok_fp16 = true;
                for (int i = 0; i < 16; ++i) {
                    if (!std::isfinite(gy[i]) || std::fabs(gy[i] - ry[i]) > 2e-2f) { ok_fp16 = false; break; }
                }
            }
            if (!ok_fp16) {
                auto drop = [&](VkPipeline& p) { if (p) { fn_.destroy_pipeline(device_, p, nullptr); p = VK_NULL_HANDLE; } };
                drop(pipe_q4_0_fp16_); drop(pipe_q8_0_fp16_); drop(pipe_q4_k_fp16_); drop(pipe_q6_k_fp16_);
            }
        }

        auto drop_pipe = [&](VkPipeline& p) {
            if (p != VK_NULL_HANDLE) {
                fn_.destroy_pipeline(device_, p, nullptr);
                p = VK_NULL_HANDLE;
            }
        };
        const uint32_t sg_per_wg = (subgroup_size_ > 0u) ? (64u / subgroup_size_) : 1u;

        if (pipe_q4_0_gemm_sg_ != VK_NULL_HANDLE && weight_stage_buf_.size >= 20 * sizeof(BlockQ4_0)) {
            const uint32_t rows = 10u, bm = 10u, dim = 64u;
            std::vector<float> wf(rows * dim), xf(bm * dim), ry(bm * rows), gy(bm * rows);
            for (uint32_t i = 0; i < rows * dim; ++i) wf[i] = static_cast<float>((static_cast<int>(i) % 17) - 8) * 0.1f;
            for (uint32_t i = 0; i < bm * dim; ++i) xf[i] = static_cast<float>((static_cast<int>(i) % 11) - 5) * 0.15f;
            std::vector<BlockQ4_0> wq(rows * (dim / 32u));
            for (uint32_t r = 0; r < rows; ++r) quantize_row_q4_0(wf.data() + r * dim, wq.data() + r * 2u, dim);
            fallback_->matmul(TensorType::Q4_0, wq.data(), xf.data(), ry.data(), bm, rows, dim, dummy_arena);
            const VkDeviceSize wb = wq.size() * sizeof(BlockQ4_0);
            const VkDeviceSize xb = xf.size() * sizeof(float);
            const VkDeviceSize yb = ry.size() * sizeof(float);
            std::memcpy(weight_stage_buf_.mapped, wq.data(), static_cast<size_t>(wb));
            std::memcpy(in_buf_.mapped, xf.data(), static_cast<size_t>(xb));
            flush_buffer(weight_stage_buf_, 0, wb);
            flush_buffer(in_buf_, 0, xb);
            update_desc_set(0,
                weight_stage_buf_.buf, 0, align4_up(wb),
                in_buf_.buf, 0, align4_up(xb),
                out_buf_.buf, 0, align4_up(yb),
                dummy_buf_.buf, 0, dummy_buf_.size);
            MatmulPushHost pc_g {0u, bm, rows, dim, 0u, 0u};
            bool ok = submit_single(pipe_q4_0_gemm_sg_, 0, &pc_g, sizeof(pc_g), (rows + 7u) / 8u, (bm + 3u) / 4u, 1);
            if (ok) {
                invalidate_buffer(out_buf_, 0, yb);
                std::memcpy(gy.data(), out_buf_.mapped, static_cast<size_t>(yb));
                for (size_t i = 0; i < gy.size(); ++i) {
                    if (!std::isfinite(gy[i]) || std::fabs(gy[i] - ry[i]) > 1e-2f) { ok = false; break; }
                }
            }
            if (!ok) drop_pipe(pipe_q4_0_gemm_sg_);
        }

        if (pipe_q8_0_sg_ != VK_NULL_HANDLE && weight_stage_buf_.size >= sg_per_wg * 16u * sizeof(BlockQ8_0)) {
            const uint32_t rows = sg_per_wg * 8u;
            const uint32_t dim = 64u;
            std::vector<float> wf(rows * dim), xf(dim), ry(rows), gy(rows);
            for (uint32_t i = 0; i < rows * dim; ++i) wf[i] = static_cast<float>((static_cast<int>(i) % 19) - 9) * 0.08f;
            for (uint32_t i = 0; i < dim; ++i) xf[i] = static_cast<float>((static_cast<int>(i) % 11) - 5) * 0.15f;
            std::vector<BlockQ8_0> wq(rows * (dim / 32u));
            for (uint32_t r = 0; r < rows; ++r) quantize_row_q8_0(wf.data() + r * dim, wq.data() + r * 2u, dim);
            fallback_->matvec(TensorType::Q8_0, wq.data(), xf.data(), ry.data(), rows, dim, dummy_arena);
            const VkDeviceSize wb = wq.size() * sizeof(BlockQ8_0);
            const VkDeviceSize xb = dim * sizeof(float);
            const VkDeviceSize yb = rows * sizeof(float);
            std::memcpy(weight_stage_buf_.mapped, wq.data(), static_cast<size_t>(wb));
            std::memcpy(in_buf_.mapped, xf.data(), static_cast<size_t>(xb));
            flush_buffer(weight_stage_buf_, 0, wb);
            flush_buffer(in_buf_, 0, xb);
            update_desc_set(0,
                weight_stage_buf_.buf, 0, align4_up(wb),
                in_buf_.buf, 0, align4_up(xb),
                out_buf_.buf, 0, align4_up(yb),
                dummy_buf_.buf, 0, dummy_buf_.size);
            MatmulPushHost pc_sg {0u, 1u, rows, dim, 0u, 0u};
            bool ok = submit_single(pipe_q8_0_sg_, 0, &pc_sg, sizeof(pc_sg), 2, 1, 1);
            if (ok) {
                invalidate_buffer(out_buf_, 0, yb);
                std::memcpy(gy.data(), out_buf_.mapped, static_cast<size_t>(yb));
                for (uint32_t i = 0; i < rows; ++i) {
                    if (!std::isfinite(gy[i]) || std::fabs(gy[i] - ry[i]) > 1e-2f) { ok = false; break; }
                }
            }
            if (!ok) drop_pipe(pipe_q8_0_sg_);
        }

        if (pipe_q4_k_sg_ != VK_NULL_HANDLE && weight_stage_buf_.size >= sg_per_wg * 4u * sizeof(BlockQ4_K)) {
            const uint32_t rows = sg_per_wg * 4u;
            const uint32_t dim = 256u;
            std::vector<float> wf(rows * dim), xf(dim), ry(rows), gy(rows);
            for (uint32_t i = 0; i < rows * dim; ++i) wf[i] = static_cast<float>((static_cast<int>(i) % 23) - 11) * 0.05f;
            for (uint32_t i = 0; i < dim; ++i) xf[i] = static_cast<float>((static_cast<int>(i) % 13) - 6) * 0.12f;
            std::vector<BlockQ4_K> wq(rows);
            for (uint32_t r = 0; r < rows; ++r) quantize_row_q4_K(wf.data() + r * dim, wq.data() + r, dim);
            fallback_->matvec(TensorType::Q4_K, wq.data(), xf.data(), ry.data(), rows, dim, dummy_arena);
            const VkDeviceSize wb = wq.size() * sizeof(BlockQ4_K);
            const VkDeviceSize xb = dim * sizeof(float);
            const VkDeviceSize yb = rows * sizeof(float);
            std::memcpy(weight_stage_buf_.mapped, wq.data(), static_cast<size_t>(wb));
            std::memcpy(in_buf_.mapped, xf.data(), static_cast<size_t>(xb));
            flush_buffer(weight_stage_buf_, 0, wb);
            flush_buffer(in_buf_, 0, xb);
            update_desc_set(0,
                weight_stage_buf_.buf, 0, align4_up(wb),
                in_buf_.buf, 0, align4_up(xb),
                out_buf_.buf, 0, align4_up(yb),
                dummy_buf_.buf, 0, dummy_buf_.size);
            MatmulPushHost pc_sg {0u, 1u, rows, dim, 0u, 0u};
            bool ok = submit_single(pipe_q4_k_sg_, 0, &pc_sg, sizeof(pc_sg), 2, 1, 1);
            if (ok) {
                invalidate_buffer(out_buf_, 0, yb);
                std::memcpy(gy.data(), out_buf_.mapped, static_cast<size_t>(yb));
                for (uint32_t i = 0; i < rows; ++i) {
                    if (!std::isfinite(gy[i]) || std::fabs(gy[i] - ry[i]) > 1e-2f) { ok = false; break; }
                }
            }
            if (!ok) drop_pipe(pipe_q4_k_sg_);
        }

        if (pipe_rmsnorm_sg_ != VK_NULL_HANDLE) {
            const uint32_t bm = 2u, dim = 128u;
            std::vector<float> xf(bm * dim), wf(dim), ry(bm * dim), gy(bm * dim);
            for (uint32_t i = 0; i < bm * dim; ++i) xf[i] = std::sin(static_cast<float>(i) * 0.13f);
            for (uint32_t i = 0; i < dim; ++i) wf[i] = 0.5f + std::cos(static_cast<float>(i) * 0.07f) * 0.3f;
            fallback_->rmsnorm(xf.data(), wf.data(), ry.data(), bm, dim, 1e-5f);
            const VkDeviceSize xb = xf.size() * sizeof(float);
            const VkDeviceSize wb = wf.size() * sizeof(float);
            std::memcpy(in_buf_.mapped, xf.data(), static_cast<size_t>(xb));
            std::memcpy(in2_buf_.mapped, wf.data(), static_cast<size_t>(wb));
            flush_buffer(in_buf_, 0, xb);
            flush_buffer(in2_buf_, 0, wb);
            update_desc_set(0,
                in_buf_.buf, 0, align4_up(xb),
                in2_buf_.buf, 0, align4_up(wb),
                dummy_buf_.buf, 0, dummy_buf_.size,
                out_buf_.buf, 0, align4_up(xb));
            NormPushHost pc_rms {bm, dim, 1e-5f, 0u};
            bool ok = submit_single(pipe_rmsnorm_sg_, 0, &pc_rms, sizeof(pc_rms), bm, 1, 1);
            if (ok) {
                invalidate_buffer(out_buf_, 0, xb);
                std::memcpy(gy.data(), out_buf_.mapped, static_cast<size_t>(xb));
                for (uint32_t i = 0; i < bm * dim; ++i) {
                    if (!std::isfinite(gy[i]) || std::fabs(gy[i] - ry[i]) > 1e-3f) { ok = false; break; }
                }
            }
            if (!ok) drop_pipe(pipe_rmsnorm_sg_);
        }

        if (pipe_gqa_sg_ != VK_NULL_HANDLE) {
            const uint32_t bm = 2u, sp = 4u, nh = 2u, nkvh = 1u, hd = 64u, bph = hd / 32u;
            const uint32_t total_t = sp + bm;
            std::vector<float> kf(total_t * nkvh * hd), vf(total_t * nkvh * hd), qf(bm * nh * hd);
            for (size_t i = 0; i < kf.size(); ++i) kf[i] = std::sin(static_cast<float>(i) * 0.17f) * 0.5f;
            for (size_t i = 0; i < vf.size(); ++i) vf[i] = std::cos(static_cast<float>(i) * 0.19f) * 0.5f;
            for (size_t i = 0; i < qf.size(); ++i) qf[i] = std::sin(static_cast<float>(i) * 0.23f) * 0.6f;
            std::vector<BlockQ8_0> kq(total_t * nkvh * bph), vq(total_t * nkvh * bph);
            for (uint32_t r = 0; r < total_t * nkvh; ++r) {
                quantize_row_q8_0(kf.data() + r * hd, kq.data() + r * bph, hd);
                quantize_row_q8_0(vf.data() + r * hd, vq.data() + r * bph, hd);
            }
            std::vector<float> ry(bm * nh * hd, 0.0f), gy(bm * nh * hd, 0.0f);
            const float ascale = 1.0f / std::sqrt(static_cast<float>(hd));
            std::vector<float> tmp(hd), sc(total_t);
            for (uint32_t m = 0; m < bm; ++m) {
                const uint32_t cl = sp + m + 1u;
                for (uint32_t h = 0; h < nh; ++h) {
                    const float* qh = qf.data() + (m * nh + h) * hd;
                    float ms = -1e30f;
                    for (uint32_t t = 0; t < cl; ++t) {
                        dequantize_row_q8_0(kq.data() + t * bph, tmp.data(), hd);
                        float d = 0.0f; for (uint32_t k = 0; k < hd; ++k) d += qh[k] * tmp[k];
                        sc[t] = d * ascale; ms = std::max(ms, sc[t]);
                    }
                    float sm = 0.0f;
                    for (uint32_t t = 0; t < cl; ++t) { sc[t] = std::exp(sc[t] - ms); sm += sc[t]; }
                    float* oh = ry.data() + (m * nh + h) * hd;
                    for (uint32_t t = 0; t < cl; ++t) {
                        const float wt = sc[t] / sm;
                        dequantize_row_q8_0(vq.data() + t * bph, tmp.data(), hd);
                        for (uint32_t k = 0; k < hd; ++k) oh[k] += wt * tmp[k];
                    }
                }
            }
            const VkDeviceSize kvb = kq.size() * sizeof(BlockQ8_0);
            const VkDeviceSize qb = qf.size() * sizeof(float);
            std::memcpy(in_buf_.mapped, kq.data(), static_cast<size_t>(kvb));
            std::memcpy(in2_buf_.mapped, vq.data(), static_cast<size_t>(kvb));
            std::memcpy(aux_buf_.mapped, qf.data(), static_cast<size_t>(qb));
            flush_buffer(in_buf_, 0, kvb);
            flush_buffer(in2_buf_, 0, kvb);
            flush_buffer(aux_buf_, 0, qb);
            update_desc_set(0,
                in_buf_.buf, 0, align4_up(kvb),
                in2_buf_.buf, 0, align4_up(kvb),
                aux_buf_.buf, 0, align4_up(qb),
                out_buf_.buf, 0, align4_up(qb));
            AttnPushHost pc_a {bm, sp, nh, nkvh, hd, bph, ascale, 0u};
            bool ok = submit_single(pipe_gqa_sg_, 0, &pc_a, sizeof(pc_a), nh, bm, 1);
            if (ok) {
                invalidate_buffer(out_buf_, 0, qb);
                std::memcpy(gy.data(), out_buf_.mapped, static_cast<size_t>(qb));
                for (size_t i = 0; i < gy.size(); ++i) {
                    if (!std::isfinite(gy[i]) || std::fabs(gy[i] - ry[i]) > 1e-3f) { ok = false; break; }
                }
            }
            if (!ok) drop_pipe(pipe_gqa_sg_);
        }

        if (pipe_q8_0_gemm_sg_ != VK_NULL_HANDLE && weight_stage_buf_.size >= 20 * sizeof(BlockQ8_0)) {
            const uint32_t rows = 10u, bm = 10u, dim = 64u;
            std::vector<float> wf(rows * dim), xf(bm * dim), ry(bm * rows), gy(bm * rows);
            for (uint32_t i = 0; i < rows * dim; ++i) wf[i] = static_cast<float>((static_cast<int>(i) % 19) - 9) * 0.08f;
            for (uint32_t i = 0; i < bm * dim; ++i) xf[i] = static_cast<float>((static_cast<int>(i) % 11) - 5) * 0.15f;
            std::vector<BlockQ8_0> wq(rows * (dim / 32u));
            for (uint32_t r = 0; r < rows; ++r) quantize_row_q8_0(wf.data() + r * dim, wq.data() + r * 2u, dim);
            fallback_->matmul(TensorType::Q8_0, wq.data(), xf.data(), ry.data(), bm, rows, dim, dummy_arena);
            const VkDeviceSize wb = wq.size() * sizeof(BlockQ8_0), xb = xf.size() * sizeof(float), yb = ry.size() * sizeof(float);
            std::memcpy(weight_stage_buf_.mapped, wq.data(), static_cast<size_t>(wb));
            std::memcpy(in_buf_.mapped, xf.data(), static_cast<size_t>(xb));
            flush_buffer(weight_stage_buf_, 0, wb); flush_buffer(in_buf_, 0, xb);
            update_desc_set(0, weight_stage_buf_.buf, 0, align4_up(wb), in_buf_.buf, 0, align4_up(xb),
                            out_buf_.buf, 0, align4_up(yb), dummy_buf_.buf, 0, dummy_buf_.size);
            MatmulPushHost pc_g {0u, bm, rows, dim, 0u, 0u};
            bool ok = submit_single(pipe_q8_0_gemm_sg_, 0, &pc_g, sizeof(pc_g), (rows + 7u) / 8u, (bm + 3u) / 4u, 1);
            if (ok) {
                invalidate_buffer(out_buf_, 0, yb);
                std::memcpy(gy.data(), out_buf_.mapped, static_cast<size_t>(yb));
                for (size_t i = 0; i < gy.size(); ++i) {
                    if (!std::isfinite(gy[i]) || std::fabs(gy[i] - ry[i]) > 1e-2f) { ok = false; break; }
                }
            }
            if (!ok) drop_pipe(pipe_q8_0_gemm_sg_);
        }

        if (pipe_q4_k_gemm_sg_ != VK_NULL_HANDLE && weight_stage_buf_.size >= 10 * sizeof(BlockQ4_K)) {
            const uint32_t rows = 10u, bm = 10u, dim = 256u;
            std::vector<float> wf(rows * dim), xf(bm * dim), ry(bm * rows), gy(bm * rows);
            for (uint32_t i = 0; i < rows * dim; ++i) wf[i] = static_cast<float>((static_cast<int>(i) % 23) - 11) * 0.05f;
            for (uint32_t i = 0; i < bm * dim; ++i) xf[i] = static_cast<float>((static_cast<int>(i) % 13) - 6) * 0.12f;
            std::vector<BlockQ4_K> wq(rows);
            for (uint32_t r = 0; r < rows; ++r) quantize_row_q4_K(wf.data() + r * dim, wq.data() + r, dim);
            fallback_->matmul(TensorType::Q4_K, wq.data(), xf.data(), ry.data(), bm, rows, dim, dummy_arena);
            const VkDeviceSize wb = wq.size() * sizeof(BlockQ4_K), xb = xf.size() * sizeof(float), yb = ry.size() * sizeof(float);
            std::memcpy(weight_stage_buf_.mapped, wq.data(), static_cast<size_t>(wb));
            std::memcpy(in_buf_.mapped, xf.data(), static_cast<size_t>(xb));
            flush_buffer(weight_stage_buf_, 0, wb); flush_buffer(in_buf_, 0, xb);
            update_desc_set(0, weight_stage_buf_.buf, 0, align4_up(wb), in_buf_.buf, 0, align4_up(xb),
                            out_buf_.buf, 0, align4_up(yb), dummy_buf_.buf, 0, dummy_buf_.size);
            MatmulPushHost pc_g {0u, bm, rows, dim, 0u, 0u};
            bool ok = submit_single(pipe_q4_k_gemm_sg_, 0, &pc_g, sizeof(pc_g), (rows + 7u) / 8u, (bm + 3u) / 4u, 1);
            if (ok) {
                invalidate_buffer(out_buf_, 0, yb);
                std::memcpy(gy.data(), out_buf_.mapped, static_cast<size_t>(yb));
                for (size_t i = 0; i < gy.size(); ++i) {
                    if (!std::isfinite(gy[i]) || std::fabs(gy[i] - ry[i]) > 1e-2f) { ok = false; break; }
                }
            }
            if (!ok) drop_pipe(pipe_q4_k_gemm_sg_);
        }

        if (pipe_add_rms_sg_ != VK_NULL_HANDLE) {
            const uint32_t bm = 2u, dim = 128u;
            const float sc = 0.7f, eps = 1e-5f;
            std::vector<float> proj(bm * dim), xf(bm * dim), wf(dim), rx(bm * dim), ry(bm * dim), gx(bm * dim), gy(bm * dim);
            for (uint32_t i = 0; i < bm * dim; ++i) {
                proj[i] = std::sin(static_cast<float>(i) * 0.11f);
                xf[i] = std::cos(static_cast<float>(i) * 0.17f);
                rx[i] = xf[i] + sc * proj[i];
            }
            for (uint32_t i = 0; i < dim; ++i) wf[i] = 0.5f + std::sin(static_cast<float>(i) * 0.05f) * 0.3f;
            fallback_->rmsnorm(rx.data(), wf.data(), ry.data(), bm, eps > 0 ? dim : dim, eps);
            const VkDeviceSize xb = xf.size() * sizeof(float), wb = wf.size() * sizeof(float);
            std::memcpy(in_buf_.mapped, proj.data(), static_cast<size_t>(xb));
            std::memcpy(in2_buf_.mapped, wf.data(), static_cast<size_t>(wb));
            std::memcpy(aux_buf_.mapped, xf.data(), static_cast<size_t>(xb));
            flush_buffer(in_buf_, 0, xb); flush_buffer(in2_buf_, 0, wb); flush_buffer(aux_buf_, 0, xb);
            update_desc_set(0, in_buf_.buf, 0, align4_up(xb), in2_buf_.buf, 0, align4_up(wb),
                            aux_buf_.buf, 0, align4_up(xb), out_buf_.buf, 0, align4_up(xb));
            AddNormPushHost pc_an {bm, dim, eps, sc};
            bool ok = submit_single(pipe_add_rms_sg_, 0, &pc_an, sizeof(pc_an), bm, 1, 1);
            if (ok) {
                invalidate_buffer(aux_buf_, 0, xb); invalidate_buffer(out_buf_, 0, xb);
                std::memcpy(gx.data(), aux_buf_.mapped, static_cast<size_t>(xb));
                std::memcpy(gy.data(), out_buf_.mapped, static_cast<size_t>(xb));
                for (size_t i = 0; i < gx.size(); ++i) {
                    if (!std::isfinite(gx[i]) || !std::isfinite(gy[i]) ||
                        std::fabs(gx[i] - rx[i]) > 1e-4f || std::fabs(gy[i] - ry[i]) > 1e-3f) { ok = false; break; }
                }
            }
            if (!ok) drop_pipe(pipe_add_rms_sg_);
        }

        if (pipe_rope_k_kv_w_ != VK_NULL_HANDLE) {
            const uint32_t bm = 2u, sp = 5u, nkvh = 2u, hd = 64u, bph = hd / 32u;
            const uint32_t total_t = sp + bm;
            std::vector<float> kf(bm * nkvh * hd), vf(bm * nkvh * hd);
            for (size_t i = 0; i < kf.size(); ++i) {
                kf[i] = std::sin(static_cast<float>(i) * 0.13f) * 0.8f;
                vf[i] = std::cos(static_cast<float>(i) * 0.19f) * 0.8f;
            }
            std::vector<float> k_ref = kf;
            uint32_t pids[2] = {sp, sp + 1u};
            fallback_->rope_inplace(k_ref.data(), bm, nkvh, hd, pids, 10000.0f, true);
            std::vector<BlockQ8_0> kr(total_t * nkvh * bph), vr(total_t * nkvh * bph);
            std::memset(kr.data(), 0, kr.size() * sizeof(BlockQ8_0));
            std::memset(vr.data(), 0, vr.size() * sizeof(BlockQ8_0));
            for (uint32_t m = 0; m < bm; ++m) {
                for (uint32_t kh = 0; kh < nkvh; ++kh) {
                    const size_t src = (m * nkvh + kh) * hd;
                    const size_t dst = ((sp + m) * nkvh + kh) * bph;
                    quantize_row_q8_0(k_ref.data() + src, kr.data() + dst, hd);
                    quantize_row_q8_0(vf.data() + src, vr.data() + dst, hd);
                }
            }
            const VkDeviceSize fb = kf.size() * sizeof(float);
            const VkDeviceSize kvb = kr.size() * sizeof(BlockQ8_0);
            std::memcpy(in_buf_.mapped, kf.data(), static_cast<size_t>(fb));
            std::memcpy(in2_buf_.mapped, vf.data(), static_cast<size_t>(fb));
            flush_buffer(in_buf_, 0, fb); flush_buffer(in2_buf_, 0, fb);
            update_desc_set(0, in_buf_.buf, 0, align4_up(fb), in2_buf_.buf, 0, align4_up(fb),
                            aux_buf_.buf, 0, align4_up(kvb), out_buf_.buf, 0, align4_up(kvb));
            RopeKvPushHost pc_rk {bm, sp, nkvh, hd, bph, 10000.0f, 1u, 0u};
            bool ok = submit_single(pipe_rope_k_kv_w_, 0, &pc_rk, sizeof(pc_rk), nkvh, bm, 1);
            if (ok) {
                invalidate_buffer(aux_buf_, 0, kvb); invalidate_buffer(out_buf_, 0, kvb);
                std::vector<BlockQ8_0> kg(kr.size()), vg(vr.size());
                std::memcpy(kg.data(), aux_buf_.mapped, static_cast<size_t>(kvb));
                std::memcpy(vg.data(), out_buf_.mapped, static_cast<size_t>(kvb));
                std::vector<float> dr(hd), dg(hd);
                for (uint32_t m = 0; m < bm && ok; ++m) {
                    for (uint32_t kh = 0; kh < nkvh && ok; ++kh) {
                        const size_t idx = ((sp + m) * nkvh + kh) * bph;
                        dequantize_row_q8_0(kr.data() + idx, dr.data(), hd);
                        dequantize_row_q8_0(kg.data() + idx, dg.data(), hd);
                        for (uint32_t d = 0; d < hd; ++d) {
                            if (!std::isfinite(dg[d]) || std::fabs(dg[d] - dr[d]) > 0.02f) { ok = false; break; }
                        }
                        dequantize_row_q8_0(vr.data() + idx, dr.data(), hd);
                        dequantize_row_q8_0(vg.data() + idx, dg.data(), hd);
                        for (uint32_t d = 0; d < hd; ++d) {
                            if (!std::isfinite(dg[d]) || std::fabs(dg[d] - dr[d]) > 0.02f) { ok = false; break; }
                        }
                    }
                }
            }
            if (!ok) drop_pipe(pipe_rope_k_kv_w_);
        }

        if (has_int_dot_prod_ && pipe_quant_x_q8_ != VK_NULL_HANDLE && weight_stage_buf_.size >= 24 * sizeof(BlockQ8_0)) {
            auto test_dp4a = [&](VkPipeline pipe, TensorType t) -> bool {
                if (pipe == VK_NULL_HANDLE) return false;
                const uint32_t rows = 12u, dim = 64u;
                std::vector<float> wf(rows * dim), xf(dim), ry(rows), gy(rows);
                for (uint32_t i = 0; i < rows * dim; ++i) wf[i] = static_cast<float>((static_cast<int>(i) % 17) - 8) * 0.1f;
                for (uint32_t i = 0; i < dim; ++i) xf[i] = static_cast<float>((static_cast<int>(i) % 11) - 5) * 0.2f;
                const VkDeviceSize xb = dim * sizeof(float), yb = rows * sizeof(float);
                const VkDeviceSize xqb = dim, xmb = (dim >> 5) * 8u;
                VkDeviceSize wb = 0;
                if (t == TensorType::Q4_0) {
                    std::vector<BlockQ4_0> wq(rows * (dim / 32u));
                    for (uint32_t r = 0; r < rows; ++r) quantize_row_q4_0(wf.data() + r * dim, wq.data() + r * 2u, dim);
                    fallback_->matvec(t, wq.data(), xf.data(), ry.data(), rows, dim, dummy_arena);
                    wb = wq.size() * sizeof(BlockQ4_0);
                    std::memcpy(weight_stage_buf_.mapped, wq.data(), static_cast<size_t>(wb));
                } else {
                    std::vector<BlockQ8_0> wq(rows * (dim / 32u));
                    for (uint32_t r = 0; r < rows; ++r) quantize_row_q8_0(wf.data() + r * dim, wq.data() + r * 2u, dim);
                    fallback_->matvec(t, wq.data(), xf.data(), ry.data(), rows, dim, dummy_arena);
                    wb = wq.size() * sizeof(BlockQ8_0);
                    std::memcpy(weight_stage_buf_.mapped, wq.data(), static_cast<size_t>(wb));
                }
                std::memcpy(in_buf_.mapped, xf.data(), static_cast<size_t>(xb));
                std::memset(out_buf_.mapped, 0xFF, static_cast<size_t>(yb));
                flush_buffer(weight_stage_buf_, 0, wb); flush_buffer(in_buf_, 0, xb); flush_buffer(out_buf_, 0, yb);
                update_desc_set(1, in_buf_.buf, 0, align4_up(xb), xq_buf_.buf, 0, align4_up(xqb),
                                xm_buf_.buf, 0, align4_up(xmb), dummy_buf_.buf, 0, dummy_buf_.size);
                update_desc_set(0, weight_stage_buf_.buf, 0, align4_up(wb), xq_buf_.buf, 0, align4_up(xqb),
                                out_buf_.buf, 0, align4_up(yb), xm_buf_.buf, 0, align4_up(xmb));
                QuantXPushHost qpc {1u, dim, 0u, 0u};
                MatmulPushHost mpc {0u, 1u, rows, dim, 0u, 0u};
                fn_.reset_cmd_buf(cmd_buf_, 0);
                VkCommandBufferBeginInfo bi {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                                             VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
                if (fn_.begin_cmd_buf(cmd_buf_, &bi) != VK_SUCCESS) return false;
                fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_quant_x_q8_);
                fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &desc_sets_[1], 0, nullptr);
                fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(qpc), &qpc);
                fn_.cmd_dispatch(cmd_buf_, 1, 1, 1);
                VkMemoryBarrier bar {VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                     VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT};
                fn_.cmd_barrier(cmd_buf_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                0, 1, &bar, 0, nullptr, 0, nullptr);
                fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
                fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &desc_sets_[0], 0, nullptr);
                fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(mpc), &mpc);
                fn_.cmd_dispatch(cmd_buf_, (rows + 7u) / 8u, 1, 1);
                emit_host_read_barrier();
                if (fn_.end_cmd_buf(cmd_buf_) != VK_SUCCESS || !submit_and_wait()) return false;
                invalidate_buffer(out_buf_, 0, yb);
                std::memcpy(gy.data(), out_buf_.mapped, static_cast<size_t>(yb));
                double dot = 0.0, na = 0.0, nb = 0.0;
                for (uint32_t i = 0; i < rows; ++i) {
                    if (!std::isfinite(gy[i]) || std::fabs(gy[i] - ry[i]) > 0.1f) return false;
                    dot += static_cast<double>(gy[i]) * ry[i];
                    na += static_cast<double>(gy[i]) * gy[i];
                    nb += static_cast<double>(ry[i]) * ry[i];
                }
                const double cos_s = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
                return cos_s > 0.999;
            };
            if (!test_dp4a(pipe_q4_0_dp4a_, TensorType::Q4_0)) drop_pipe(pipe_q4_0_dp4a_);
            if (!test_dp4a(pipe_q8_0_dp4a_, TensorType::Q8_0)) drop_pipe(pipe_q8_0_dp4a_);
            if (pipe_q4_0_dp4a_ == VK_NULL_HANDLE && pipe_q8_0_dp4a_ == VK_NULL_HANDLE) {
                has_int_dot_prod_ = false;
            }

            auto check_packed_q8 = [&](const float* ref_v, uint32_t bm, uint32_t dim, uint32_t meta_w_off, const uint32_t* packed) -> bool {
                const uint32_t nb = dim >> 5;
                for (uint32_t m = 0; m < bm; ++m) {
                    for (uint32_t b = 0; b < nb; ++b) {
                        const uint32_t mb = m * nb + b;
                        float dx = 0.0f, neg8 = 0.0f;
                        std::memcpy(&dx, packed + meta_w_off + (mb << 1) + 0u, 4);
                        std::memcpy(&neg8, packed + meta_w_off + (mb << 1) + 1u, 4);
                        if (!std::isfinite(dx) || !std::isfinite(neg8)) return false;
                        int qsum = 0;
                        const int8_t* qs = reinterpret_cast<const int8_t*>(packed + (mb << 3));
                        for (uint32_t j = 0; j < 32u; ++j) {
                            qsum += qs[j];
                            const float dv = static_cast<float>(qs[j]) * dx;
                            const float rv = ref_v[mb * 32u + j];
                            if (!std::isfinite(dv) || std::fabs(dv - rv) > 0.05f) return false;
                        }
                        if (std::fabs(neg8 - (-8.0f * dx * static_cast<float>(qsum))) > 1e-3f) return false;
                    }
                }
                return true;
            };

            const uint32_t qbm = 2u, qdim = 128u;
            const uint32_t qnb = qdim >> 5;
            const uint32_t qmeta_w = (qbm * qdim) >> 2;
            const VkDeviceSize q_pack_b = static_cast<VkDeviceSize>(qmeta_w + qbm * qnb * 2u) * 4u;
            const VkDeviceSize qfb = qbm * qdim * sizeof(float);
            const VkDeviceSize qwb = qdim * sizeof(float);

            if (pipe_rms_q8_sg_ != VK_NULL_HANDLE) {
                std::vector<float> xf(qbm * qdim), wf(qdim), ry(qbm * qdim);
                for (uint32_t i = 0; i < qbm * qdim; ++i) xf[i] = std::sin(static_cast<float>(i) * 0.13f) * 1.2f;
                for (uint32_t i = 0; i < qdim; ++i) wf[i] = 0.6f + std::cos(static_cast<float>(i) * 0.07f) * 0.3f;
                fallback_->rmsnorm(xf.data(), wf.data(), ry.data(), qbm, qdim, 1e-5f);
                std::memcpy(in_buf_.mapped, xf.data(), static_cast<size_t>(qfb));
                std::memcpy(in2_buf_.mapped, wf.data(), static_cast<size_t>(qwb));
                std::memset(out_buf_.mapped, 0xFF, static_cast<size_t>(q_pack_b));
                flush_buffer(in_buf_, 0, qfb); flush_buffer(in2_buf_, 0, qwb); flush_buffer(out_buf_, 0, q_pack_b);
                update_desc_set(0, in_buf_.buf, 0, align4_up(qfb), in2_buf_.buf, 0, align4_up(qwb),
                                dummy_buf_.buf, 0, dummy_buf_.size, out_buf_.buf, 0, align4_up(q_pack_b));
                NormQ8PushHost pc_rq {qbm, qdim, 1e-5f, 0.0f, qmeta_w, 0u};
                bool ok = submit_single(pipe_rms_q8_sg_, 0, &pc_rq, sizeof(pc_rq), qbm, 1, 1);
                if (ok) {
                    invalidate_buffer(out_buf_, 0, q_pack_b);
                    std::vector<uint32_t> pkt(q_pack_b / 4u);
                    std::memcpy(pkt.data(), out_buf_.mapped, static_cast<size_t>(q_pack_b));
                    ok = check_packed_q8(ry.data(), qbm, qdim, qmeta_w, pkt.data());
                }
                if (!ok) drop_pipe(pipe_rms_q8_sg_);
            }

            if (pipe_add_rms_q8_sg_ != VK_NULL_HANDLE) {
                const float sc = 0.7f;
                std::vector<float> proj(qbm * qdim), xf(qbm * qdim), wf(qdim), rx(qbm * qdim), ry(qbm * qdim);
                for (uint32_t i = 0; i < qbm * qdim; ++i) {
                    proj[i] = std::sin(static_cast<float>(i) * 0.11f);
                    xf[i] = std::cos(static_cast<float>(i) * 0.17f);
                    rx[i] = xf[i] + sc * proj[i];
                }
                for (uint32_t i = 0; i < qdim; ++i) wf[i] = 0.5f + std::sin(static_cast<float>(i) * 0.05f) * 0.3f;
                fallback_->rmsnorm(rx.data(), wf.data(), ry.data(), qbm, qdim, 1e-5f);
                std::memcpy(in_buf_.mapped, proj.data(), static_cast<size_t>(qfb));
                std::memcpy(in2_buf_.mapped, wf.data(), static_cast<size_t>(qwb));
                std::memcpy(aux_buf_.mapped, xf.data(), static_cast<size_t>(qfb));
                std::memset(out_buf_.mapped, 0xFF, static_cast<size_t>(q_pack_b));
                flush_buffer(in_buf_, 0, qfb); flush_buffer(in2_buf_, 0, qwb); flush_buffer(aux_buf_, 0, qfb); flush_buffer(out_buf_, 0, q_pack_b);
                update_desc_set(0, in_buf_.buf, 0, align4_up(qfb), in2_buf_.buf, 0, align4_up(qwb),
                                aux_buf_.buf, 0, align4_up(qfb), out_buf_.buf, 0, align4_up(q_pack_b));
                NormQ8PushHost pc_arq {qbm, qdim, 1e-5f, sc, qmeta_w, 0u};
                bool ok = submit_single(pipe_add_rms_q8_sg_, 0, &pc_arq, sizeof(pc_arq), qbm, 1, 1);
                if (ok) {
                    invalidate_buffer(aux_buf_, 0, qfb); invalidate_buffer(out_buf_, 0, q_pack_b);
                    std::vector<float> gx(qbm * qdim);
                    std::vector<uint32_t> pkt(q_pack_b / 4u);
                    std::memcpy(gx.data(), aux_buf_.mapped, static_cast<size_t>(qfb));
                    std::memcpy(pkt.data(), out_buf_.mapped, static_cast<size_t>(q_pack_b));
                    for (size_t i = 0; i < gx.size(); ++i) {
                        if (!std::isfinite(gx[i]) || std::fabs(gx[i] - rx[i]) > 1e-4f) { ok = false; break; }
                    }
                    if (ok) ok = check_packed_q8(ry.data(), qbm, qdim, qmeta_w, pkt.data());
                }
                if (!ok) drop_pipe(pipe_add_rms_q8_sg_);
            }

            if (pipe_swiglu_q8_ != VK_NULL_HANDLE) {
                std::vector<float> gf(qbm * qdim), uf(qbm * qdim), ry(qbm * qdim);
                for (uint32_t i = 0; i < qbm * qdim; ++i) {
                    gf[i] = std::sin(static_cast<float>(i) * 0.15f) * 2.0f;
                    uf[i] = std::cos(static_cast<float>(i) * 0.09f) * 1.5f;
                }
                fallback_->swiglu(gf.data(), uf.data(), ry.data(), qbm * qdim);
                std::memcpy(in_buf_.mapped, gf.data(), static_cast<size_t>(qfb));
                std::memcpy(in2_buf_.mapped, uf.data(), static_cast<size_t>(qfb));
                std::memset(out_buf_.mapped, 0xFF, static_cast<size_t>(q_pack_b));
                flush_buffer(in_buf_, 0, qfb); flush_buffer(in2_buf_, 0, qfb); flush_buffer(out_buf_, 0, q_pack_b);
                update_desc_set(0, in_buf_.buf, 0, align4_up(qfb), in2_buf_.buf, 0, align4_up(qfb),
                                dummy_buf_.buf, 0, dummy_buf_.size, out_buf_.buf, 0, align4_up(q_pack_b));
                SwigluQ8PushHost pc_sq {qbm, qdim, qmeta_w, 0u};
                bool ok = submit_single(pipe_swiglu_q8_, 0, &pc_sq, sizeof(pc_sq), qdim >> 6, qbm, 1);
                if (ok) {
                    invalidate_buffer(out_buf_, 0, q_pack_b);
                    std::vector<uint32_t> pkt(q_pack_b / 4u);
                    std::memcpy(pkt.data(), out_buf_.mapped, static_cast<size_t>(q_pack_b));
                    ok = check_packed_q8(ry.data(), qbm, qdim, qmeta_w, pkt.data());
                }
                if (!ok) drop_pipe(pipe_swiglu_q8_);
            }
        }
        cached_w_ptr_ = nullptr;
        cached_w_bytes_ = 0;
    }

    bool run_startup_self_test() {
        // Tiny 2x32 Q4_0 GEMV sanity oracle to reject broken/corrupt mobile Vulkan drivers at init.
        alignas(4) float w_src[64];
        alignas(4) float x_src[32];
        for (int i = 0; i < 64; ++i) w_src[i] = static_cast<float>((i % 13) - 6) * 0.125f;
        for (int i = 0; i < 32; ++i) x_src[i] = static_cast<float>((i % 7) - 3) * 0.25f;
        BlockQ4_0 w_q4[2];
        quantize_row_q4_0(w_src,      &w_q4[0], 32);
        quantize_row_q4_0(w_src + 32, &w_q4[1], 32);

        float ref_y[2] = {0.0f, 0.0f};
        StaticArena dummy_arena;
        fallback_->matvec(TensorType::Q4_0, w_q4, x_src, ref_y, 2, 32, dummy_arena);

        std::memcpy(weight_stage_buf_.mapped, w_q4, sizeof(w_q4));
        std::memcpy(in_buf_.mapped, x_src, sizeof(x_src));
        flush_buffer(weight_stage_buf_, 0, sizeof(w_q4));
        flush_buffer(in_buf_, 0, sizeof(x_src));
        update_desc_set(0,
            weight_stage_buf_.buf, 0, align4_up(sizeof(w_q4)),
            in_buf_.buf, 0, align4_up(sizeof(x_src)),
            out_buf_.buf, 0, align4_up(sizeof(ref_y)),
            dummy_buf_.buf, 0, dummy_buf_.size);

        MatmulPushHost pc {0u, 1u, 2u, 32u, 0u, 0u};
        if (!submit_single(pipe_q4_0_, 0, &pc, sizeof(pc), 1, 1, 1)) return false;

        invalidate_buffer(out_buf_, 0, sizeof(ref_y));
        float gpu_y[2] = {0.0f, 0.0f};
        std::memcpy(gpu_y, out_buf_.mapped, sizeof(gpu_y));
        for (int i = 0; i < 2; ++i) {
            if (!std::isfinite(gpu_y[i]) || std::fabs(gpu_y[i] - ref_y[i]) > 1e-2f) {
                return false;
            }
        }
        cached_w_ptr_ = nullptr;
        cached_w_bytes_ = 0;
        return true;
    }

    void destroy_llm_graph() noexcept {
        graph_ready_ = false;
        graph_kv_owner_ = nullptr;
        graph_layers_.clear();
        g_out_chunks_.clear();
        if (device_) {
            if (graph_desc_pool_) {
                fn_.destroy_desc_pool(device_, graph_desc_pool_, nullptr);
                graph_desc_pool_ = VK_NULL_HANDLE;
            }
            destroy_buffer(graph_ds_buf_);
            destroy_buffer(graph_sc_state_buf_);
            destroy_buffer(graph_kv_v_buf_);
            destroy_buffer(graph_kv_k_buf_);
            destroy_buffer(graph_act_buf_);
            for (auto& sb : weight_slabs_) destroy_buffer(sb);
            weight_slabs_.clear();
        }
    }

    void cleanup() noexcept {
        if (device_) {
            destroy_llm_graph();
            destroy_buffer(xm_buf_);
            destroy_buffer(xq_buf_);
            destroy_buffer(dummy_buf_);
            destroy_buffer(weight_stage_buf_);
            destroy_buffer(mmap_weight_buf_);
            destroy_buffer(out_buf_);
            destroy_buffer(aux_buf_);
            destroy_buffer(in2_buf_);
            destroy_buffer(in_buf_);
            if (query_pool_ && fn_.destroy_query_pool) fn_.destroy_query_pool(device_, query_pool_, nullptr);
            auto kill_pipe = [&](VkPipeline& p) {
                if (p) { fn_.destroy_pipeline(device_, p, nullptr); p = VK_NULL_HANDLE; }
            };
            kill_pipe(pipe_q4_0_);
            kill_pipe(pipe_q4_0_sg_);
            kill_pipe(pipe_q4_0_fp16_);
            kill_pipe(pipe_q4_0_dp4a_);
            kill_pipe(pipe_q4_0_gemm_sg_);
            kill_pipe(pipe_q8_0_);
            kill_pipe(pipe_q8_0_sg_);
            kill_pipe(pipe_q8_0_fp16_);
            kill_pipe(pipe_q8_0_dp4a_);
            kill_pipe(pipe_q8_0_gemm_sg_);
            kill_pipe(pipe_q4_k_);
            kill_pipe(pipe_q4_k_sg_);
            kill_pipe(pipe_q4_k_fp16_);
            kill_pipe(pipe_q4_k_gemm_sg_);
            kill_pipe(pipe_q6_k_);
            kill_pipe(pipe_q6_k_fp16_);
            kill_pipe(pipe_iq4_nl_);
            kill_pipe(pipe_quant_x_q8_);
            kill_pipe(pipe_f32_);
            kill_pipe(pipe_img_);
            kill_pipe(pipe_hash_);
            kill_pipe(pipe_rmsnorm_);
            kill_pipe(pipe_rmsnorm_sg_);
            kill_pipe(pipe_rms_q8_sg_);
            kill_pipe(pipe_add_rms_sg_);
            kill_pipe(pipe_add_rms_q8_sg_);
            kill_pipe(pipe_layernorm_);
            kill_pipe(pipe_rope_);
            kill_pipe(pipe_imrope_);
            kill_pipe(pipe_elem_);
            kill_pipe(pipe_swiglu_q8_);
            kill_pipe(pipe_gqa_);
            kill_pipe(pipe_gqa_sg_);
            kill_pipe(pipe_add_);
            kill_pipe(pipe_kv_write_);
            kill_pipe(pipe_kv_write_q4_);
            kill_pipe(pipe_rope_k_kv_w_);
            kill_pipe(pipe_lfm2_shortconv_);
            if (pipe_layout_) fn_.destroy_pipe_layout(device_, pipe_layout_, nullptr);
            if (desc_pool_) fn_.destroy_desc_pool(device_, desc_pool_, nullptr);
            if (ds_layout_) fn_.destroy_ds_layout(device_, ds_layout_, nullptr);
            if (fence_) fn_.destroy_fence(device_, fence_, nullptr);
            if (cmd_pool_) fn_.destroy_cmd_pool(device_, cmd_pool_, nullptr);
            fn_.destroy_device(device_, nullptr);
            device_ = VK_NULL_HANDLE;
        }
        if (instance_ && fn_.destroy_instance) {
            fn_.destroy_instance(instance_, nullptr);
            instance_ = VK_NULL_HANDLE;
        }
        if (vk_lib_) {
            ::dlclose(vk_lib_);
            vk_lib_ = nullptr;
        }
    }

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
    VkPipeline pipe_rope_k_kv_w_ = VK_NULL_HANDLE;
    VkPipeline pipe_lfm2_shortconv_ = VK_NULL_HANDLE;

    GpuBuffer in_buf_ {};
    GpuBuffer in2_buf_ {};
    GpuBuffer aux_buf_ {};
    GpuBuffer out_buf_ {};
    GpuBuffer xq_buf_ {};
    GpuBuffer xm_buf_ {};
    GpuBuffer weight_stage_buf_ {};
    GpuBuffer mmap_weight_buf_ {};
    GpuBuffer dummy_buf_ {};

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
    bool g_dp4a_ready_ = false;
    uint32_t g_xq_meta_word_off_ = 0;
    VkDeviceSize g_xq_off_ = 0, g_xm_off_ = 0, g_xq_total_sz_ = 0;
    GpuBuffer graph_act_buf_ {};
    GpuBuffer graph_kv_k_buf_ {};
    GpuBuffer graph_kv_v_buf_ {};
    GpuBuffer graph_sc_state_buf_ {};
    GpuBuffer graph_ds_buf_ {};
    VkDeviceSize g_x_off_ = 0, g_x_norm_off_ = 0, g_q_off_ = 0, g_q_pre_off_ = 0, g_k_off_ = 0, g_k_pre_off_ = 0, g_v_off_ = 0;
    VkDeviceSize g_attn_out_off_ = 0, g_proj_out_off_ = 0, g_post_norm_off_ = 0, g_gate_off_ = 0, g_up_off_ = 0, g_act_off_ = 0;
    VkDeviceSize g_pos_off_ = 0, g_logits_off_ = 0, g_bcx_off_ = 0, g_conv_y_off_ = 0;
    std::vector<float> sparse_norm_buf_;
    StaticArena sparse_arena_;

    const uint8_t* mmap_aligned_base_ = nullptr;
    const uint8_t* mmap_aligned_end_ = nullptr;
    const uint8_t* cached_w_ptr_ = nullptr;
    VkDeviceSize cached_w_bytes_ = 0;
};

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
