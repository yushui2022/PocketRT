    bool probe_and_init() {
        const char* candidates[] = {"libvulkan.so", "libvulkan.so.1"};
        // Keep the Vulkan loader/ICD mapped for the process lifetime when supported:
        // repeated dlopen/dlclose cycles on Mesa Lavapipe (libvulkan_lvp + LLVM) can
        // trigger intermittent SIGSEGV during driver/LLVM teardown.
        int dl_flags = RTLD_NOW | RTLD_LOCAL;
#ifdef RTLD_NODELETE
        dl_flags |= RTLD_NODELETE;
#endif
        for (const char* soname : candidates) {
            vk_lib_ = ::dlopen(soname, dl_flags);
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
    bool supports_zero_copy_weights() const noexcept override { return !mmap_regions_.empty(); }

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
        const auto* a_base = reinterpret_cast<const uint8_t*>(aligned_addr);
        const auto* a_end  = a_base + aligned_len;

        std::lock_guard<std::mutex> lk(gpu_mu_);
        for (const auto& reg : mmap_regions_) {
            if (reg.buf.buf != VK_NULL_HANDLE && a_base >= reg.aligned_base && a_end <= reg.aligned_end) {
                return;
            }
        }
        if (mmap_regions_.size() >= 8u) {
            destroy_buffer(mmap_regions_.front().buf);
            mmap_regions_.erase(mmap_regions_.begin());
        }

        MappedHostRegion reg {};
        VkExternalMemoryBufferCreateInfo ext_buf_ci {};
        ext_buf_ci.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
        ext_buf_ci.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;

        VkBufferCreateInfo bci {};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.pNext = &ext_buf_ci;
        bci.size = aligned_len;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        if (fn_.create_buffer(device_, &bci, nullptr, &reg.buf.buf) != VK_SUCCESS) {
            return;
        }

        VkMemoryRequirements mr {};
        fn_.get_buf_mem_reqs(device_, reg.buf.buf, &mr);

        uint32_t mem_idx = find_memory_type(
            mr.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (mem_idx == UINT32_MAX) {
            destroy_buffer(reg.buf);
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

        if (fn_.alloc_memory(device_, &mai, nullptr, &reg.buf.mem) != VK_SUCCESS ||
            fn_.bind_buf_mem(device_, reg.buf.buf, reg.buf.mem, 0) != VK_SUCCESS) {
            destroy_buffer(reg.buf);
            return;
        }

        reg.buf.size = aligned_len;
        reg.buf.imported_host = true;
        reg.aligned_base = a_base;
        reg.aligned_end = a_end;
        mmap_regions_.push_back(reg);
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
            if (mmap_regions_.empty() || work_elements < kHybridGpuMinWorkElements) {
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

        if (w_type == TensorType::F16 || w_type == TensorType::BF16) {
            if (pipe_f16_bf16_gemm_ == VK_NULL_HANDLE || (w_byte_off & 1u) != 0u) {
                fallback_->matmul(w_type, w_data, x, y, batch_m, out_dim, in_dim, scratch);
                return;
            }
            const uint32_t fgx = (out_dim + 31u) / 32u;
            const uint32_t fgy = (batch_m + 31u) / 32u;
            if (fgx > max_wg_count_[0] || fgy > max_wg_count_[1]) {
                fallback_->matmul(w_type, w_data, x, y, batch_m, out_dim, in_dim, scratch);
                return;
            }
            std::memcpy(in_buf_.mapped, x, static_cast<size_t>(x_bytes));
            flush_buffer(in_buf_, 0, x_bytes);
            update_desc_set(0,
                w_buf, bind_off, bind_range,
                in_buf_.buf, 0, align4_up(x_bytes),
                out_buf_.buf, 0, align4_up(y_bytes),
                dummy_buf_.buf, 0, dummy_buf_.size);
            FloatGemmPushHost fpc {w_byte_off, batch_m, out_dim, in_dim, 0u, 0u, 0u,
                                   (w_type == TensorType::F16) ? 0u : 1u, 0u};
            if (!submit_single(pipe_f16_bf16_gemm_, 0, &fpc, sizeof(fpc), fgx, fgy, 1)) {
                fallback_->matmul(w_type, w_data, x, y, batch_m, out_dim, in_dim, scratch);
                return;
            }
            invalidate_buffer(out_buf_, 0, y_bytes);
            std::memcpy(y, out_buf_.mapped, static_cast<size_t>(y_bytes));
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
        QuantExtraPushHost xpc {w_byte_off, batch_m, out_dim, in_dim, 0u, 0u, static_cast<uint32_t>(w_type)};
        update_desc_set(0,
            w_buf, bind_off, bind_range,
            in_buf_.buf, 0, align4_up(x_bytes),
            out_buf_.buf, 0, align4_up(y_bytes),
            dummy_buf_.buf, 0, dummy_buf_.size);

        const bool is_extra_q = is_extra_quant_type(w_type);
        const bool ok_sub = is_extra_q
            ? submit_single(pipe, 0, &xpc, sizeof(xpc), gx, gy, 1)
            : submit_single(pipe, 0, &pc, sizeof(pc), gx, gy, 1);
        if (!ok_sub) {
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
            fallback_->set_attention_sliding_window(attn_sliding_window_);
            fallback_->set_attention_skip_kv_write(attn_skip_kv_write_);
            fallback_->gqa_attention_q8kv(
                layer_idx, q, k_new, v_new, attn_out, batch_m, start_pos,
                n_heads, n_kv_heads, head_dim, scale, kv_cache, scratch);
            fallback_->set_attention_skip_kv_write(false);
            fallback_->set_attention_sliding_window(0u);
            return;
        }

        // Keep QuantizedKVCache authoritative in host memory (matching MetalBackend/CpuRefBackend contract).
        if (!attn_skip_kv_write_) {
            kv_cache.write_kv_batch(layer_idx, start_pos, batch_m, k_new, v_new);
        }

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
        const uint32_t uv_h = (pc.src_h + 1u) / 2u;
        const VkDeviceSize p0_bytes = static_cast<VkDeviceSize>(pc.src_stride) * pc.src_h;
        const size_t p0_copy_bytes = (pc.src_h > 0 && pc.src_w > 0)
            ? (static_cast<size_t>(pc.src_h - 1u) * pc.src_stride + static_cast<size_t>(pc.src_w) * bpp)
            : 0ULL;
        const VkDeviceSize p1_bytes = has_p1 ? static_cast<VkDeviceSize>(pc.uv_stride) * uv_h : 16;
        const size_t p1_copy_bytes = (has_p1 && uv_h > 0 && pc.src_w > 0)
            ? (static_cast<size_t>(uv_h - 1u) * pc.uv_stride + static_cast<size_t>((pc.src_w + 1u) & ~1u))
            : 0ULL;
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

            if (p0_copy_bytes <= static_cast<size_t>(p0_bytes) &&
                p1_copy_bytes <= static_cast<size_t>(p1_bytes) &&
                align4_up(p0_bytes) <= in_buf_.size &&
                (!has_p1 || align4_up(p1_bytes) <= in2_buf_.size) &&
                align4_up(out_bytes) <= out_buf_.size &&
                (!do_hash || hash_bytes <= aux_buf_.size)) {

                if (p0_copy_bytes > 0) {
                    std::memcpy(in_buf_.mapped, src.plane0_data, p0_copy_bytes);
                }
                flush_buffer(in_buf_, 0, p0_bytes);
                if (has_p1) {
                    if (p1_copy_bytes > 0) {
                        std::memcpy(in2_buf_.mapped, src.plane1_data, p1_copy_bytes);
                    }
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

