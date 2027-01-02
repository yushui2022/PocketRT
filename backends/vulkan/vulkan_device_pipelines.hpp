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
                is_software_icd_ = (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU);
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
        load_dev(fn_.device_wait_idle, "vkDeviceWaitIdle");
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
        BUILD_PIPE(pipe_kv_write_,        k_kv_write_q8)
        BUILD_PIPE(pipe_kv_write_q4_,     k_kv_write_q4)
        BUILD_PIPE(pipe_kv_write_t3_,     k_kv_write_turbo3)
        BUILD_PIPE(pipe_kv_2zone_quest_,  k_kv_2zone_quest_write)
        BUILD_PIPE(pipe_gqa_2zone_,       k_gqa_2zone_quest)
        BUILD_PIPE(pipe_lfm2_shortconv_,  k_lfm2_shortconv)
        BUILD_PIPE(pipe_q35_convl2_,      k_q35_conv_silu_l2norm)
        BUILD_PIPE(pipe_q35_dmulti_,      k_q35_delta_net_multi)
        BUILD_PIPE(pipe_q35_gnorm_,       k_q35_gated_rmsnorm_silu)
        BUILD_PIPE(pipe_mul_sig_ig_,      k_mul_sigmoid_interleaved)
        BUILD_PIPE(pipe_f16_bf16_gemm_,   k_f16_bf16_gemm)
        BUILD_PIPE(pipe_vit_qkv_rope2d_,  k_vit_qkv_split_rope2d)
        BUILD_PIPE(pipe_vit_bidir_attn_,  k_vit_bidir_attn)
        BUILD_PIPE(pipe_vit_spatial_win_, k_vit_spatial_win)
        BUILD_PIPE(pipe_argmax_,          k_argmax_f32)
        BUILD_PIPE(pipe_lkv_store_,       k_lastkv_consumer_store)
        BUILD_PIPE(pipe_lkv_gqa_,         k_lastkv_consumer_gqa)
        BUILD_PIPE(pipe_q_extra_32_,      k_q_extra_32_matmul)
        BUILD_PIPE(pipe_q_extra_256_,     k_q_extra_256_matmul)
        BUILD_PIPE(pipe_moe_routed_,      k_moe_routed)
        BUILD_PIPE(pipe_hc_ple_,          k_hc_ple_ops)
        BUILD_PIPE(pipe_qsa_,             k_qsa_ops)
        BUILD_PIPE(pipe_qsa_gqa_,         k_qsa_gqa_attn)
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
            RopeKvPushHost pc_rk {bm, sp, nkvh, hd, bph, 10000.0f, 1u, hd, 0u, 1.0f, 0u};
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
        // Validate wave-agnostic ViT F16 GEMM (unaligned K=36 + bias + GELU) & Bidirectional FlashAttn (hd=72)
        if (pipe_f16_bf16_gemm_ != VK_NULL_HANDLE && weight_stage_buf_.size >= 1024) {
            const uint32_t rows = 6u, bm = 5u, dim = 36u;
            std::vector<float> wf(rows * dim), xf(bm * dim), bf(rows), ry(bm * rows), gy(bm * rows, 0.0f);
            std::vector<uint16_t> wh(rows * dim);
            for (uint32_t i = 0; i < rows * dim; ++i) {
                wf[i] = static_cast<float>((static_cast<int>(i) % 13) - 6) * 0.125f;
                wh[i] = fp32_to_fp16(wf[i]);
            }
            for (uint32_t i = 0; i < bm * dim; ++i) xf[i] = static_cast<float>((static_cast<int>(i) % 9) - 4) * 0.25f;
            for (uint32_t r = 0; r < rows; ++r) bf[r] = 0.1f * static_cast<float>(r + 1u);
            fallback_->matmul(TensorType::F16, wh.data(), xf.data(), ry.data(), bm, rows, dim, dummy_arena);
            for (uint32_t m = 0; m < bm; ++m)
                for (uint32_t r = 0; r < rows; ++r) ry[m * rows + r] += bf[r];
            fallback_->gelu_inplace(ry.data(), bm * rows);
            const VkDeviceSize wb = wh.size() * sizeof(uint16_t), xb = xf.size() * sizeof(float);
            const VkDeviceSize bb = bf.size() * sizeof(float), yb = ry.size() * sizeof(float);
            std::memcpy(weight_stage_buf_.mapped, wh.data(), static_cast<size_t>(wb));
            std::memcpy(in_buf_.mapped, xf.data(), static_cast<size_t>(xb));
            std::memcpy(in2_buf_.mapped, bf.data(), static_cast<size_t>(bb));
            flush_buffer(weight_stage_buf_, 0, wb); flush_buffer(in_buf_, 0, xb); flush_buffer(in2_buf_, 0, bb);
            update_desc_set(0, weight_stage_buf_.buf, 0, align4_up(wb), in_buf_.buf, 0, align4_up(xb),
                            out_buf_.buf, 0, align4_up(yb), in2_buf_.buf, 0, align4_up(bb));
            FloatGemmPushHost fpc {0u, bm, rows, dim, 0u, 0u, 0u, 0u, 3u | 8u};
            bool ok = submit_single(pipe_f16_bf16_gemm_, 0, &fpc, sizeof(fpc), (rows + 31u) / 32u, (bm + 31u) / 32u, 1);
            if (ok) {
                invalidate_buffer(out_buf_, 0, yb);
                std::memcpy(gy.data(), out_buf_.mapped, static_cast<size_t>(yb));
                for (size_t i = 0; i < gy.size(); ++i) {
                    if (!std::isfinite(gy[i]) || std::fabs(gy[i] - ry[i]) > 1e-3f) { ok = false; break; }
                }
            }
            if (!ok) {
                fn_.destroy_pipeline(device_, pipe_f16_bf16_gemm_, nullptr);
                pipe_f16_bf16_gemm_ = VK_NULL_HANDLE;
            }
        }
        if (pipe_vit_bidir_attn_ != VK_NULL_HANDLE) {
            const uint32_t nt = 11u, nh = 2u, hd = 72u, vh = nh * hd;
            const float asc = 1.0f / std::sqrt(static_cast<float>(hd));
            std::vector<float> qf(nt * vh), kf(nt * vh), vf(nt * vh), ry(nt * vh, 0.0f), gy(nt * vh, 0.0f);
            for (size_t i = 0; i < qf.size(); ++i) {
                qf[i] = std::sin(static_cast<float>(i) * 0.13f) * 0.4f;
                kf[i] = std::cos(static_cast<float>(i) * 0.17f) * 0.4f;
                vf[i] = std::sin(static_cast<float>(i) * 0.21f) * 0.5f;
            }
            StaticArena tmp_ar;
            if (!tmp_ar.init(64 * 1024)) {
                fn_.destroy_pipeline(device_, pipe_vit_bidir_attn_, nullptr);
                pipe_vit_bidir_attn_ = VK_NULL_HANDLE;
                cached_w_ptr_ = nullptr;
                cached_w_bytes_ = 0;
                return;
            }
            fallback_->vit_bidirectional_attn(qf.data(), kf.data(), vf.data(), ry.data(), nt, nh, hd, asc, tmp_ar);
            const VkDeviceSize bsz = qf.size() * sizeof(float);
            std::memcpy(in_buf_.mapped, qf.data(), static_cast<size_t>(bsz));
            std::memcpy(in2_buf_.mapped, kf.data(), static_cast<size_t>(bsz));
            std::memcpy(aux_buf_.mapped, vf.data(), static_cast<size_t>(bsz));
            flush_buffer(in_buf_, 0, bsz); flush_buffer(in2_buf_, 0, bsz); flush_buffer(aux_buf_, 0, bsz);
            update_desc_set(0, in_buf_.buf, 0, align4_up(bsz), in2_buf_.buf, 0, align4_up(bsz),
                            aux_buf_.buf, 0, align4_up(bsz), out_buf_.buf, 0, align4_up(bsz));
            VitAttnPushHost apc {nt, nh, hd, asc};
            bool ok = submit_single(pipe_vit_bidir_attn_, 0, &apc, sizeof(apc), nh, (nt + 7u) / 8u, 1);
            if (ok) {
                invalidate_buffer(out_buf_, 0, bsz);
                std::memcpy(gy.data(), out_buf_.mapped, static_cast<size_t>(bsz));
                for (size_t i = 0; i < gy.size(); ++i) {
                    if (!std::isfinite(gy[i]) || std::fabs(gy[i] - ry[i]) > 1e-4f) { ok = false; break; }
                }
            }
            if (!ok) {
                fn_.destroy_pipeline(device_, pipe_vit_bidir_attn_, nullptr);
                pipe_vit_bidir_attn_ = VK_NULL_HANDLE;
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
            if (fn_.device_wait_idle) fn_.device_wait_idle(device_);
            if (graph_desc_pool_) {
                fn_.destroy_desc_pool(device_, graph_desc_pool_, nullptr);
                graph_desc_pool_ = VK_NULL_HANDLE;
            }
            destroy_buffer(graph_ds_buf_);
            destroy_buffer(graph_qsa_pool_buf_);
            destroy_buffer(graph_qsa_raw_buf_);
            destroy_buffer(graph_ple_state_buf_);
            destroy_buffer(graph_sc_state_buf_);
            destroy_buffer(graph_lkv_cons_buf_);
            destroy_buffer(graph_2zone_buf_);
            destroy_buffer(graph_kv_v_buf_);
            destroy_buffer(graph_kv_k_buf_);
            destroy_buffer(graph_act_buf_);
            for (auto& sb : weight_slabs_) destroy_buffer(sb);
            weight_slabs_.clear();
        }
    }

    void cleanup() noexcept {
        std::lock_guard<std::mutex> lk(gpu_mu_);
        if (device_) {
            if (fn_.device_wait_idle) fn_.device_wait_idle(device_);
            destroy_vit_graphs();
            destroy_llm_graph();
            destroy_buffer(xm_buf_);
            destroy_buffer(xq_buf_);
            destroy_buffer(dummy_buf_);
            destroy_buffer(weight_stage_buf_);
            for (auto& reg : mmap_regions_) destroy_buffer(reg.buf);
            mmap_regions_.clear();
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
            kill_pipe(pipe_kv_write_t3_);
            kill_pipe(pipe_kv_2zone_quest_);
            kill_pipe(pipe_gqa_2zone_);
            kill_pipe(pipe_rope_k_kv_w_);
            kill_pipe(pipe_lfm2_shortconv_);
            kill_pipe(pipe_q35_convl2_);
            kill_pipe(pipe_q35_dmulti_);
            kill_pipe(pipe_q35_gnorm_);
            kill_pipe(pipe_mul_sig_ig_);
            kill_pipe(pipe_f16_bf16_gemm_);
            kill_pipe(pipe_vit_qkv_rope2d_);
            kill_pipe(pipe_vit_bidir_attn_);
            kill_pipe(pipe_vit_spatial_win_);
            kill_pipe(pipe_argmax_);
            kill_pipe(pipe_lkv_store_);
            kill_pipe(pipe_lkv_gqa_);
            kill_pipe(pipe_q_extra_32_);
            kill_pipe(pipe_q_extra_256_);
            kill_pipe(pipe_moe_routed_);
            kill_pipe(pipe_hc_ple_);
            kill_pipe(pipe_qsa_);
            kill_pipe(pipe_qsa_gqa_);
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
#if !defined(RTLD_NODELETE)
            ::dlclose(vk_lib_);
#endif
            vk_lib_ = nullptr;
        }
    }

