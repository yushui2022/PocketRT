#include "../../core/internal/backend_iface.hpp"
#include "../../core/runtime/memory_budget.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>

#if (defined(__ANDROID__) || defined(__linux__)) && __has_include(<vulkan/vulkan.h>)
#  define POCKETRT_HAS_VULKAN_HEADERS 1
#  define VK_NO_PROTOTYPES 1
#  include <vulkan/vulkan.h>
#  include <dlfcn.h>
#  include "vulkan_shaders_spv.hpp"
#else
#  define POCKETRT_HAS_VULKAN_HEADERS 0
#endif

namespace pocketrt {

#if POCKETRT_HAS_VULKAN_HEADERS

namespace {

struct GpuBuffer {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    void* mapped = nullptr;
    VkDeviceSize size = 0;
};

struct MatmulPushConsts {
    uint32_t batch_m;
    uint32_t out_dim;
    uint32_t in_dim;
    uint32_t w_byte_off;
};

struct PreprocessPushConsts {
    uint32_t src_w, src_h, src_stride, uv_stride;
    uint32_t dst_w, dst_h, format;
    float mean_r, mean_g, mean_b;
    float inv_std_r, inv_std_g, inv_std_b;
};

} // namespace

// Zero-hard-dependency dynamic Khronos Vulkan 1.1+ Compute Backend for Android (Adreno + Mali) & Linux.
// Loads `libvulkan.so` via dlopen (VK_NO_PROTOTYPES), executes embedded SPIR-V 1.3 compute shaders
// (`Q4_0`, `Q8_0`, `F32` MatMul + Fused NV12/RGBA/BGRA/RGB Image Preprocess), and automatically falls
// back to Arm64 KleidiAI-NEON when drivers are absent or for low-latency M=1 hybrid decode.
class VulkanDynamicBackend final : public ComputeBackend {
public:
    explicit VulkanDynamicBackend(ComputeBackend* cpu_fallback)
        : fallback_(cpu_fallback),
          owned_fallback_(cpu_fallback ? nullptr : create_kleidiai_cpu_backend(0)),
          hybrid_dispatch_(cpu_fallback != nullptr) {
        if (!fallback_) fallback_ = owned_fallback_.get();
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

        vkGetInstanceProcAddr_ = reinterpret_cast<PFN_vkGetInstanceProcAddr>(::dlsym(vk_lib_, "vkGetInstanceProcAddr"));
        if (!vkGetInstanceProcAddr_) return false;

        auto create_inst = reinterpret_cast<PFN_vkCreateInstance>(vkGetInstanceProcAddr_(nullptr, "vkCreateInstance"));
        if (!create_inst) return false;

        VkApplicationInfo app {};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.pApplicationName = "PocketRT";
        app.applicationVersion = VK_MAKE_VERSION(0, 1, 0);
        app.pEngineName = "PocketRT";
        app.engineVersion = VK_MAKE_VERSION(0, 1, 0);
        app.apiVersion = VK_API_VERSION_1_1;

        VkInstanceCreateInfo ci {};
        ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ci.pApplicationInfo = &app;
        if (create_inst(&ci, nullptr, &instance_) != VK_SUCCESS || instance_ == VK_NULL_HANDLE) {
            instance_ = VK_NULL_HANDLE;
            return false;
        }

#define LOAD_INST(fn) fn##_ = reinterpret_cast<PFN_##fn>(vkGetInstanceProcAddr_(instance_, #fn)); if (!fn##_) return false
        LOAD_INST(vkDestroyInstance);
        LOAD_INST(vkEnumeratePhysicalDevices);
        LOAD_INST(vkGetPhysicalDeviceProperties);
        LOAD_INST(vkGetPhysicalDeviceMemoryProperties);
        LOAD_INST(vkGetPhysicalDeviceQueueFamilyProperties);
        LOAD_INST(vkCreateDevice);
        LOAD_INST(vkGetDeviceProcAddr);
#undef LOAD_INST

        uint32_t dev_count = 0;
        if (vkEnumeratePhysicalDevices_(instance_, &dev_count, nullptr) != VK_SUCCESS || dev_count == 0) return false;
        VkPhysicalDevice devs[16];
        dev_count = std::min(dev_count, 16u);
        if (vkEnumeratePhysicalDevices_(instance_, &dev_count, devs) != VK_SUCCESS) return false;

        // Prefer INTEGRATED_GPU (Adreno/Mali) or DISCRETE_GPU; accept VIRTUAL_GPU/CPU on emulators
        int best_score = -1;
        for (uint32_t i = 0; i < dev_count; ++i) {
            uint32_t qf_count = 0;
            vkGetPhysicalDeviceQueueFamilyProperties_(devs[i], &qf_count, nullptr);
            if (qf_count == 0) continue;
            VkQueueFamilyProperties qfs[32];
            qf_count = std::min(qf_count, 32u);
            vkGetPhysicalDeviceQueueFamilyProperties_(devs[i], &qf_count, qfs);
            int comp_qf = -1;
            for (uint32_t q = 0; q < qf_count; ++q) {
                if (qfs[q].queueFlags & VK_QUEUE_COMPUTE_BIT) { comp_qf = static_cast<int>(q); break; }
            }
            if (comp_qf < 0) continue;

            VkPhysicalDeviceProperties props {};
            vkGetPhysicalDeviceProperties_(devs[i], &props);
            int score = 1;
            if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) score = 4;
            else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) score = 3;
            else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU) score = 2;
            if (score > best_score) {
                best_score = score;
                phys_dev_ = devs[i];
                queue_family_ = static_cast<uint32_t>(comp_qf);
                std::snprintf(device_name_, sizeof(device_name_), "Vulkan1.1-%s", props.deviceName);
            }
        }
        if (phys_dev_ == VK_NULL_HANDLE) return false;

        vkGetPhysicalDeviceMemoryProperties_(phys_dev_, &mem_props_);

        float q_prio = 1.0f;
        VkDeviceQueueCreateInfo qci {};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = queue_family_;
        qci.queueCount = 1;
        qci.pQueuePriorities = &q_prio;

        VkDeviceCreateInfo dci {};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        if (vkCreateDevice_(phys_dev_, &dci, nullptr, &device_) != VK_SUCCESS || device_ == VK_NULL_HANDLE) {
            return false;
        }

#define LOAD_DEV(fn) fn##_ = reinterpret_cast<PFN_##fn>(vkGetDeviceProcAddr_(device_, #fn)); if (!fn##_) return false
        LOAD_DEV(vkDestroyDevice);
        LOAD_DEV(vkGetDeviceQueue);
        LOAD_DEV(vkCreateBuffer);
        LOAD_DEV(vkDestroyBuffer);
        LOAD_DEV(vkGetBufferMemoryRequirements);
        LOAD_DEV(vkAllocateMemory);
        LOAD_DEV(vkFreeMemory);
        LOAD_DEV(vkBindBufferMemory);
        LOAD_DEV(vkMapMemory);
        LOAD_DEV(vkUnmapMemory);
        LOAD_DEV(vkCreateShaderModule);
        LOAD_DEV(vkDestroyShaderModule);
        LOAD_DEV(vkCreateDescriptorSetLayout);
        LOAD_DEV(vkDestroyDescriptorSetLayout);
        LOAD_DEV(vkCreatePipelineLayout);
        LOAD_DEV(vkDestroyPipelineLayout);
        LOAD_DEV(vkCreateComputePipelines);
        LOAD_DEV(vkDestroyPipeline);
        LOAD_DEV(vkCreateDescriptorPool);
        LOAD_DEV(vkDestroyDescriptorPool);
        LOAD_DEV(vkAllocateDescriptorSets);
        LOAD_DEV(vkUpdateDescriptorSets);
        LOAD_DEV(vkCreateCommandPool);
        LOAD_DEV(vkDestroyCommandPool);
        LOAD_DEV(vkAllocateCommandBuffers);
        LOAD_DEV(vkResetCommandBuffer);
        LOAD_DEV(vkBeginCommandBuffer);
        LOAD_DEV(vkEndCommandBuffer);
        LOAD_DEV(vkCmdBindPipeline);
        LOAD_DEV(vkCmdBindDescriptorSets);
        LOAD_DEV(vkCmdPushConstants);
        LOAD_DEV(vkCmdDispatch);
        LOAD_DEV(vkCreateFence);
        LOAD_DEV(vkDestroyFence);
        LOAD_DEV(vkWaitForFences);
        LOAD_DEV(vkResetFences);
        LOAD_DEV(vkQueueSubmit);
        LOAD_DEV(vkQueueWaitIdle);
#undef LOAD_DEV

        vkGetDeviceQueue_(device_, queue_family_, 0, &queue_);

        // Descriptor set layout: 3 storage buffers (binding 0, 1, 2)
        VkDescriptorSetLayoutBinding bindings[3] {};
        for (uint32_t b = 0; b < 3; ++b) {
            bindings[b].binding = b;
            bindings[b].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[b].descriptorCount = 1;
            bindings[b].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo dsl_ci {};
        dsl_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dsl_ci.bindingCount = 3;
        dsl_ci.pBindings = bindings;
        if (vkCreateDescriptorSetLayout_(device_, &dsl_ci, nullptr, &ds_layout_) != VK_SUCCESS) return false;

        auto make_layout = [&](uint32_t pc_size, VkPipelineLayout& out_pl) -> bool {
            VkPushConstantRange pcr {};
            pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            pcr.offset = 0;
            pcr.size = pc_size;
            VkPipelineLayoutCreateInfo pl_ci {};
            pl_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            pl_ci.setLayoutCount = 1;
            pl_ci.pSetLayouts = &ds_layout_;
            pl_ci.pushConstantRangeCount = 1;
            pl_ci.pPushConstantRanges = &pcr;
            return vkCreatePipelineLayout_(device_, &pl_ci, nullptr, &out_pl) == VK_SUCCESS;
        };
        if (!make_layout(sizeof(MatmulPushConsts), pl_matmul_) ||
            !make_layout(sizeof(PreprocessPushConsts), pl_preproc_)) {
            return false;
        }

        if (!create_compute_pipeline(vk_spv::kSpv_q4_0_matmul, sizeof(vk_spv::kSpv_q4_0_matmul), pl_matmul_, pipe_q4_0_) ||
            !create_compute_pipeline(vk_spv::kSpv_q8_0_matmul, sizeof(vk_spv::kSpv_q8_0_matmul), pl_matmul_, pipe_q8_0_) ||
            !create_compute_pipeline(vk_spv::kSpv_f32_matmul,  sizeof(vk_spv::kSpv_f32_matmul),  pl_matmul_, pipe_f32_) ||
            !create_compute_pipeline(vk_spv::kSpv_preprocess_image, sizeof(vk_spv::kSpv_preprocess_image), pl_preproc_, pipe_preproc_)) {
            return false;
        }

        // Descriptor pool & reusable descriptor set (0 runtime descriptor allocs!)
        VkDescriptorPoolSize pool_sz {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 6};
        VkDescriptorPoolCreateInfo dp_ci {};
        dp_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dp_ci.maxSets = 2;
        dp_ci.poolSizeCount = 1;
        dp_ci.pPoolSizes = &pool_sz;
        if (vkCreateDescriptorPool_(device_, &dp_ci, nullptr, &ds_pool_) != VK_SUCCESS) return false;

        VkDescriptorSetAllocateInfo dsa {};
        dsa.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsa.descriptorPool = ds_pool_;
        dsa.descriptorSetCount = 1;
        dsa.pSetLayouts = &ds_layout_;
        if (vkAllocateDescriptorSets_(device_, &dsa, &ds_matmul_) != VK_SUCCESS) return false;
        if (vkAllocateDescriptorSets_(device_, &dsa, &ds_preproc_) != VK_SUCCESS) return false;

        // Command pool, reusable command buffer, and fence
        VkCommandPoolCreateInfo cp_ci {};
        cp_ci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cp_ci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cp_ci.queueFamilyIndex = queue_family_;
        if (vkCreateCommandPool_(device_, &cp_ci, nullptr, &cmd_pool_) != VK_SUCCESS) return false;

        VkCommandBufferAllocateInfo cba {};
        cba.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cba.commandPool = cmd_pool_;
        cba.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cba.commandBufferCount = 1;
        if (vkAllocateCommandBuffers_(device_, &cba, &cmd_buf_) != VK_SUCCESS) return false;

        VkFenceCreateInfo fci {};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        if (vkCreateFence_(device_, &fci, nullptr, &fence_) != VK_SUCCESS) return false;

        // Pre-allocate reusable unified-memory buffers (kept compact for 4GB phones: 8MB W + 4MB X + 4MB Y = 16MB!)
        if (!create_host_ssbo(8ULL * 1024 * 1024, buf_w_) ||
            !create_host_ssbo(4ULL * 1024 * 1024, buf_x_) ||
            !create_host_ssbo(4ULL * 1024 * 1024, buf_y_)) {
            return false;
        }
        bind_ssbo_triplet(ds_matmul_, buf_w_.buf, buf_x_.buf, buf_y_.buf);
        bind_ssbo_triplet(ds_preproc_, buf_w_.buf, buf_x_.buf, buf_y_.buf);

        ready_ = true;
        return true;
    }

    prt_backend_type_t type() const noexcept override { return PRT_BACKEND_VULKAN; }
    const char* name() const noexcept override { return device_name_; }

    void matvec(TensorType w_type, const void* w_data, const float* x, float* y, uint32_t out_dim, uint32_t in_dim, StaticArena& scratch) override {
        if (hybrid_dispatch_) {
            fallback_->matvec(w_type, w_data, x, y, out_dim, in_dim, scratch);
            return;
        }
        matmul(w_type, w_data, x, y, 1, out_dim, in_dim, scratch);
    }

    void matvec_pair(TensorType w_type, const void* w_a, const void* w_b, const float* x, float* y_a, float* y_b, uint32_t out_a, uint32_t out_b, uint32_t in_dim, StaticArena& scratch) override {
        fallback_->matvec_pair(w_type, w_a, w_b, x, y_a, y_b, out_a, out_b, in_dim, scratch);
    }

    void matvec_rows(TensorType w_type, const void* w_data, const float* x, float* y_sparse_by_id, const uint32_t* row_ids, uint32_t num_rows, uint32_t in_dim, StaticArena& scratch) override {
        fallback_->matvec_rows(w_type, w_data, x, y_sparse_by_id, row_ids, num_rows, in_dim, scratch);
    }

    void matmul(TensorType w_type, const void* w_data, const float* x, float* y, uint32_t batch_m, uint32_t out_dim, uint32_t in_dim, StaticArena& scratch) override {
        if (!ready_) {
            fallback_->matmul(w_type, w_data, x, y, batch_m, out_dim, in_dim, scratch);
            return;
        }
        // In hybrid production mode (`PRT_BACKEND_AUTO`), keep low-latency M=1 / small ops on zero-fence
        // Arm64 KleidiAI-NEON and offload large batched GEMM within staging capacity to Vulkan GPU.
        const size_t work_elems = static_cast<size_t>(batch_m) * out_dim * in_dim;
        if (hybrid_dispatch_ && (batch_m < 8u || work_elems < 33554432ULL || DecodeAllocationTracker::is_in_decode_scope())) {
            fallback_->matmul(w_type, w_data, x, y, batch_m, out_dim, in_dim, scratch);
            return;
        }

        VkPipeline pipe = select_pipeline(w_type, in_dim);
        const size_t w_bytes = static_cast<size_t>(out_dim) * tensor_row_bytes(w_type, in_dim);
        const size_t x_bytes = static_cast<size_t>(batch_m) * in_dim * sizeof(float);
        const size_t y_bytes = static_cast<size_t>(batch_m) * out_dim * sizeof(float);
        if (pipe == VK_NULL_HANDLE || w_bytes > buf_w_.size || x_bytes > buf_x_.size || y_bytes > buf_y_.size) {
            fallback_->matmul(w_type, w_data, x, y, batch_m, out_dim, in_dim, scratch);
            return;
        }

        std::lock_guard<std::mutex> lk(gpu_mu_);
        // Skip re-copying W if identical pointer & size as previous dispatch (hot GEMV loop optimization!)
        if (w_data != cached_w_ptr_ || w_bytes != cached_w_bytes_) {
            std::memcpy(buf_w_.mapped, w_data, w_bytes);
            cached_w_ptr_ = w_data;
            cached_w_bytes_ = w_bytes;
        }
        std::memcpy(buf_x_.mapped, x, x_bytes);

        MatmulPushConsts pc {batch_m, out_dim, in_dim, 0u};
        const uint32_t gx = (out_dim + 3u) / 4u;
        const uint32_t gy = batch_m;
        if (!dispatch_sync(pipe, pl_matmul_, ds_matmul_, &pc, sizeof(pc), gx, gy, 1, 1)) {
            fallback_->matmul(w_type, w_data, x, y, batch_m, out_dim, in_dim, scratch);
            return;
        }
        std::memcpy(y, buf_y_.mapped, y_bytes);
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
        const size_t w_bytes = static_cast<size_t>(out_dim) * tensor_row_bytes(TensorType::Q4_0, in_dim);
        const size_t x_bytes = static_cast<size_t>(in_dim) * sizeof(float);
        const size_t y_bytes = static_cast<size_t>(out_dim) * sizeof(float);
        if (!ready_ || pipe_q4_0_ == VK_NULL_HANDLE || (in_dim % 32u) != 0 ||
            w_bytes > buf_w_.size || x_bytes > buf_x_.size || y_bytes > buf_y_.size) {
            auto t0 = std::chrono::steady_clock::now();
            ComputeBackend::benchmark_pipelined_q4_0_gemv(w_data, x, y, out_dim, in_dim, layers_per_step, steps, scratch, out_pure_device_ms_per_op);
            double total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return total_ms / std::max(1u, layers_per_step * steps);
        }

        std::lock_guard<std::mutex> lk(gpu_mu_);
        std::memcpy(buf_w_.mapped, w_data, w_bytes);
        cached_w_ptr_ = w_data;
        cached_w_bytes_ = w_bytes;
        std::memcpy(buf_x_.mapped, x, x_bytes);

        MatmulPushConsts pc {1u, out_dim, in_dim, 0u};
        const uint32_t gx = (out_dim + 3u) / 4u;
        // Warmup
        dispatch_sync(pipe_q4_0_, pl_matmul_, ds_matmul_, &pc, sizeof(pc), gx, 1, 1, layers_per_step);

        auto t0 = std::chrono::steady_clock::now();
        for (uint32_t s = 0; s < steps; ++s) {
            dispatch_sync(pipe_q4_0_, pl_matmul_, ds_matmul_, &pc, sizeof(pc), gx, 1, 1, layers_per_step);
        }
        const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::memcpy(y, buf_y_.mapped, y_bytes);
        const double per_op = wall_ms / static_cast<double>(std::max(1u, layers_per_step * steps));
        if (out_pure_device_ms_per_op) *out_pure_device_ms_per_op = per_op;
        return per_op;
    }

    void preprocess_image_fused(
        const prt_image_view_t& src, uint32_t target_w, uint32_t target_h, uint32_t patch_size,
        const float mean_rgb[3], const float inv_std_rgb[3], float* out_chw_rgb, uint64_t* out_patch_hashes
    ) override {
        if (!ready_ || !src.plane0_data) {
            fallback_->preprocess_image_fused(src, target_w, target_h, patch_size, mean_rgb, inv_std_rgb, out_chw_rgb, out_patch_hashes);
            return;
        }
        const uint32_t bpp = (src.format == PRT_PIXEL_NV12) ? 1u : ((src.format == PRT_PIXEL_RGB888) ? 3u : 4u);
        PreprocessPushConsts pc {};
        pc.src_w = src.width;
        pc.src_h = src.height;
        pc.src_stride = src.stride_bytes > 0 ? src.stride_bytes : (src.width * bpp);
        pc.uv_stride = src.plane1_stride_bytes > 0 ? src.plane1_stride_bytes : src.width;
        pc.dst_w = target_w;
        pc.dst_h = target_h;
        pc.format = static_cast<uint32_t>(src.format);
        pc.mean_r = mean_rgb[0]; pc.mean_g = mean_rgb[1]; pc.mean_b = mean_rgb[2];
        pc.inv_std_r = inv_std_rgb[0]; pc.inv_std_g = inv_std_rgb[1]; pc.inv_std_b = inv_std_rgb[2];

        const size_t p0_bytes = static_cast<size_t>(pc.src_stride) * pc.src_h;
        const size_t p1_bytes = (src.format == PRT_PIXEL_NV12 && src.plane1_data)
            ? static_cast<size_t>(pc.uv_stride) * ((pc.src_h + 1) / 2)
            : 16;
        const size_t out_bytes = 3ULL * target_w * target_h * sizeof(float);

        bool gpu_ok = false;
        if (p0_bytes <= buf_w_.size && p1_bytes <= buf_x_.size && out_bytes <= buf_y_.size) {
            std::lock_guard<std::mutex> lk(gpu_mu_);
            cached_w_ptr_ = nullptr; // buf_w_ reused for plane0
            std::memcpy(buf_w_.mapped, src.plane0_data, p0_bytes);
            if (src.format == PRT_PIXEL_NV12 && src.plane1_data) {
                std::memcpy(buf_x_.mapped, src.plane1_data, p1_bytes);
            }
            const uint32_t gx = (target_w + 15u) / 16u;
            const uint32_t gy = (target_h + 15u) / 16u;
            if (dispatch_sync(pipe_preproc_, pl_preproc_, ds_preproc_, &pc, sizeof(pc), gx, gy, 1, 1)) {
                std::memcpy(out_chw_rgb, buf_y_.mapped, out_bytes);
                gpu_ok = true;
            }
        }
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
        float* S, float* out, uint32_t Hk, uint32_t Hv, uint32_t Sk, uint32_t Sv, float out_scale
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

private:
    VkPipeline select_pipeline(TensorType t, uint32_t in_dim) const noexcept {
        switch (t) {
            case TensorType::Q4_0: return (in_dim % 32u == 0) ? pipe_q4_0_ : VK_NULL_HANDLE;
            case TensorType::Q8_0: return (in_dim % 32u == 0) ? pipe_q8_0_ : VK_NULL_HANDLE;
            case TensorType::F32:  return pipe_f32_;
            default: return VK_NULL_HANDLE;
        }
    }

    int find_memory_type(uint32_t type_bits, VkMemoryPropertyFlags req) const noexcept {
        for (uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
            if ((type_bits & (1u << i)) && ((mem_props_.memoryTypes[i].propertyFlags & req) == req)) {
                return static_cast<int>(i);
            }
        }
        return -1;
    }

    bool create_host_ssbo(VkDeviceSize sz, GpuBuffer& out) {
        VkBufferCreateInfo bci {};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = sz;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer_(device_, &bci, nullptr, &out.buf) != VK_SUCCESS) return false;

        VkMemoryRequirements mr {};
        vkGetBufferMemoryRequirements_(device_, out.buf, &mr);
        int mt = find_memory_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (mt < 0) return false;

        VkMemoryAllocateInfo mai {};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = static_cast<uint32_t>(mt);
        if (vkAllocateMemory_(device_, &mai, nullptr, &out.mem) != VK_SUCCESS) return false;
        if (vkBindBufferMemory_(device_, out.buf, out.mem, 0) != VK_SUCCESS) return false;
        if (vkMapMemory_(device_, out.mem, 0, sz, 0, &out.mapped) != VK_SUCCESS) return false;
        out.size = sz;
        return true;
    }

    void destroy_ssbo(GpuBuffer& b) {
        if (b.mapped && b.mem != VK_NULL_HANDLE && vkUnmapMemory_) {
            vkUnmapMemory_(device_, b.mem);
            b.mapped = nullptr;
        }
        if (b.buf != VK_NULL_HANDLE && vkDestroyBuffer_) {
            vkDestroyBuffer_(device_, b.buf, nullptr);
            b.buf = VK_NULL_HANDLE;
        }
        if (b.mem != VK_NULL_HANDLE && vkFreeMemory_) {
            vkFreeMemory_(device_, b.mem, nullptr);
            b.mem = VK_NULL_HANDLE;
        }
        b.size = 0;
    }

    void bind_ssbo_triplet(VkDescriptorSet ds, VkBuffer b0, VkBuffer b1, VkBuffer b2) {
        VkDescriptorBufferInfo bi[3] {
            {b0, 0, VK_WHOLE_SIZE},
            {b1, 0, VK_WHOLE_SIZE},
            {b2, 0, VK_WHOLE_SIZE},
        };
        VkWriteDescriptorSet writes[3] {};
        for (uint32_t i = 0; i < 3; ++i) {
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = ds;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &bi[i];
        }
        vkUpdateDescriptorSets_(device_, 3, writes, 0, nullptr);
    }

    bool create_compute_pipeline(const uint32_t* spv, size_t spv_bytes, VkPipelineLayout layout, VkPipeline& out_pipe) {
        VkShaderModuleCreateInfo sm_ci {};
        sm_ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        sm_ci.codeSize = spv_bytes;
        sm_ci.pCode = spv;
        VkShaderModule sm = VK_NULL_HANDLE;
        if (vkCreateShaderModule_(device_, &sm_ci, nullptr, &sm) != VK_SUCCESS) return false;

        VkComputePipelineCreateInfo cp_ci {};
        cp_ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cp_ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cp_ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cp_ci.stage.module = sm;
        cp_ci.stage.pName = "main";
        cp_ci.layout = layout;
        VkResult r = vkCreateComputePipelines_(device_, VK_NULL_HANDLE, 1, &cp_ci, nullptr, &out_pipe);
        vkDestroyShaderModule_(device_, sm, nullptr);
        return (r == VK_SUCCESS && out_pipe != VK_NULL_HANDLE);
    }

    bool dispatch_sync(
        VkPipeline pipe, VkPipelineLayout pl, VkDescriptorSet ds,
        const void* pc, uint32_t pc_size,
        uint32_t gx, uint32_t gy, uint32_t gz, uint32_t repeat_count
    ) {
        if (vkResetFences_(device_, 1, &fence_) != VK_SUCCESS) return false;
        if (vkResetCommandBuffer_(cmd_buf_, 0) != VK_SUCCESS) return false;

        VkCommandBufferBeginInfo bi {};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (vkBeginCommandBuffer_(cmd_buf_, &bi) != VK_SUCCESS) return false;

        vkCmdBindPipeline_(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets_(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, nullptr);
        vkCmdPushConstants_(cmd_buf_, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_size, pc);
        for (uint32_t r = 0; r < repeat_count; ++r) {
            vkCmdDispatch_(cmd_buf_, gx, gy, gz);
        }
        if (vkEndCommandBuffer_(cmd_buf_) != VK_SUCCESS) return false;

        VkSubmitInfo si {};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd_buf_;
        if (vkQueueSubmit_(queue_, 1, &si, fence_) != VK_SUCCESS) return false;
        return vkWaitForFences_(device_, 1, &fence_, VK_TRUE, 10000000000ULL) == VK_SUCCESS;
    }

    void cleanup() {
        if (device_ != VK_NULL_HANDLE) {
            if (vkQueueWaitIdle_ && queue_ != VK_NULL_HANDLE) vkQueueWaitIdle_(queue_);
            destroy_ssbo(buf_w_);
            destroy_ssbo(buf_x_);
            destroy_ssbo(buf_y_);
            if (fence_ != VK_NULL_HANDLE && vkDestroyFence_) vkDestroyFence_(device_, fence_, nullptr);
            if (cmd_pool_ != VK_NULL_HANDLE && vkDestroyCommandPool_) vkDestroyCommandPool_(device_, cmd_pool_, nullptr);
            if (ds_pool_ != VK_NULL_HANDLE && vkDestroyDescriptorPool_) vkDestroyDescriptorPool_(device_, ds_pool_, nullptr);
            if (pipe_q4_0_ != VK_NULL_HANDLE && vkDestroyPipeline_) vkDestroyPipeline_(device_, pipe_q4_0_, nullptr);
            if (pipe_q8_0_ != VK_NULL_HANDLE && vkDestroyPipeline_) vkDestroyPipeline_(device_, pipe_q8_0_, nullptr);
            if (pipe_f32_ != VK_NULL_HANDLE && vkDestroyPipeline_) vkDestroyPipeline_(device_, pipe_f32_, nullptr);
            if (pipe_preproc_ != VK_NULL_HANDLE && vkDestroyPipeline_) vkDestroyPipeline_(device_, pipe_preproc_, nullptr);
            if (pl_matmul_ != VK_NULL_HANDLE && vkDestroyPipelineLayout_) vkDestroyPipelineLayout_(device_, pl_matmul_, nullptr);
            if (pl_preproc_ != VK_NULL_HANDLE && vkDestroyPipelineLayout_) vkDestroyPipelineLayout_(device_, pl_preproc_, nullptr);
            if (ds_layout_ != VK_NULL_HANDLE && vkDestroyDescriptorSetLayout_) vkDestroyDescriptorSetLayout_(device_, ds_layout_, nullptr);
            if (vkDestroyDevice_) vkDestroyDevice_(device_, nullptr);
            device_ = VK_NULL_HANDLE;
        }
        if (instance_ != VK_NULL_HANDLE && vkDestroyInstance_) {
            vkDestroyInstance_(instance_, nullptr);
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
    bool ready_ = false;
    char device_name_[160] = "Khronos-Vulkan1.1-Adreno-Mali+KleidiAI";
    std::mutex gpu_mu_;

    void* vk_lib_ = nullptr;
    VkInstance instance_ = VK_NULL_HANDLE;
    VkPhysicalDevice phys_dev_ = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mem_props_ {};
    uint32_t queue_family_ = 0;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout ds_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout pl_matmul_ = VK_NULL_HANDLE;
    VkPipelineLayout pl_preproc_ = VK_NULL_HANDLE;
    VkPipeline pipe_q4_0_ = VK_NULL_HANDLE;
    VkPipeline pipe_q8_0_ = VK_NULL_HANDLE;
    VkPipeline pipe_f32_ = VK_NULL_HANDLE;
    VkPipeline pipe_preproc_ = VK_NULL_HANDLE;
    VkDescriptorPool ds_pool_ = VK_NULL_HANDLE;
    VkDescriptorSet ds_matmul_ = VK_NULL_HANDLE;
    VkDescriptorSet ds_preproc_ = VK_NULL_HANDLE;
    VkCommandPool cmd_pool_ = VK_NULL_HANDLE;
    VkCommandBuffer cmd_buf_ = VK_NULL_HANDLE;
    VkFence fence_ = VK_NULL_HANDLE;

    GpuBuffer buf_w_ {};
    GpuBuffer buf_x_ {};
    GpuBuffer buf_y_ {};
    const void* cached_w_ptr_ = nullptr;
    size_t cached_w_bytes_ = 0;

    // Dynamically resolved Vulkan 1.1 function pointers
    PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr_ = nullptr;
    PFN_vkDestroyInstance vkDestroyInstance_ = nullptr;
    PFN_vkEnumeratePhysicalDevices vkEnumeratePhysicalDevices_ = nullptr;
    PFN_vkGetPhysicalDeviceProperties vkGetPhysicalDeviceProperties_ = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties vkGetPhysicalDeviceMemoryProperties_ = nullptr;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties vkGetPhysicalDeviceQueueFamilyProperties_ = nullptr;
    PFN_vkCreateDevice vkCreateDevice_ = nullptr;
    PFN_vkGetDeviceProcAddr vkGetDeviceProcAddr_ = nullptr;
    PFN_vkDestroyDevice vkDestroyDevice_ = nullptr;
    PFN_vkGetDeviceQueue vkGetDeviceQueue_ = nullptr;
    PFN_vkCreateBuffer vkCreateBuffer_ = nullptr;
    PFN_vkDestroyBuffer vkDestroyBuffer_ = nullptr;
    PFN_vkGetBufferMemoryRequirements vkGetBufferMemoryRequirements_ = nullptr;
    PFN_vkAllocateMemory vkAllocateMemory_ = nullptr;
    PFN_vkFreeMemory vkFreeMemory_ = nullptr;
    PFN_vkBindBufferMemory vkBindBufferMemory_ = nullptr;
    PFN_vkMapMemory vkMapMemory_ = nullptr;
    PFN_vkUnmapMemory vkUnmapMemory_ = nullptr;
    PFN_vkCreateShaderModule vkCreateShaderModule_ = nullptr;
    PFN_vkDestroyShaderModule vkDestroyShaderModule_ = nullptr;
    PFN_vkCreateDescriptorSetLayout vkCreateDescriptorSetLayout_ = nullptr;
    PFN_vkDestroyDescriptorSetLayout vkDestroyDescriptorSetLayout_ = nullptr;
    PFN_vkCreatePipelineLayout vkCreatePipelineLayout_ = nullptr;
    PFN_vkDestroyPipelineLayout vkDestroyPipelineLayout_ = nullptr;
    PFN_vkCreateComputePipelines vkCreateComputePipelines_ = nullptr;
    PFN_vkDestroyPipeline vkDestroyPipeline_ = nullptr;
    PFN_vkCreateDescriptorPool vkCreateDescriptorPool_ = nullptr;
    PFN_vkDestroyDescriptorPool vkDestroyDescriptorPool_ = nullptr;
    PFN_vkAllocateDescriptorSets vkAllocateDescriptorSets_ = nullptr;
    PFN_vkUpdateDescriptorSets vkUpdateDescriptorSets_ = nullptr;
    PFN_vkCreateCommandPool vkCreateCommandPool_ = nullptr;
    PFN_vkDestroyCommandPool vkDestroyCommandPool_ = nullptr;
    PFN_vkAllocateCommandBuffers vkAllocateCommandBuffers_ = nullptr;
    PFN_vkResetCommandBuffer vkResetCommandBuffer_ = nullptr;
    PFN_vkBeginCommandBuffer vkBeginCommandBuffer_ = nullptr;
    PFN_vkEndCommandBuffer vkEndCommandBuffer_ = nullptr;
    PFN_vkCmdBindPipeline vkCmdBindPipeline_ = nullptr;
    PFN_vkCmdBindDescriptorSets vkCmdBindDescriptorSets_ = nullptr;
    PFN_vkCmdPushConstants vkCmdPushConstants_ = nullptr;
    PFN_vkCmdDispatch vkCmdDispatch_ = nullptr;
    PFN_vkCreateFence vkCreateFence_ = nullptr;
    PFN_vkDestroyFence vkDestroyFence_ = nullptr;
    PFN_vkWaitForFences vkWaitForFences_ = nullptr;
    PFN_vkResetFences vkResetFences_ = nullptr;
    PFN_vkQueueSubmit vkQueueSubmit_ = nullptr;
    PFN_vkQueueWaitIdle vkQueueWaitIdle_ = nullptr;
};

std::unique_ptr<ComputeBackend> create_vulkan_backend(ComputeBackend* cpu_fallback) {
    auto b = std::make_unique<VulkanDynamicBackend>(cpu_fallback);
    if (!b->probe_and_init()) return nullptr;
    return b;
}

#else // macOS / iOS (uses Apple Metal — keep 0 bytes of Vulkan code in Apple XCFramework!)

std::unique_ptr<ComputeBackend> create_vulkan_backend(ComputeBackend*) {
    return nullptr;
}

#endif

} // namespace pocketrt
