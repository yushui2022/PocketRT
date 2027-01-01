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
        if (desc.kv_quant == PRT_KV_QUANT_TURBO3_2ZONE || desc.has_lastkv) return false;
        if (desc.rope_dims > desc.head_dim || (desc.rope_dims & 1u) != 0u) return false;
        if (desc.kv_is_q4 && pipe_kv_write_q4_ == VK_NULL_HANDLE) {
            return false;
        }
        if ((desc.kv_quant == PRT_KV_QUANT_TURBO3 || desc.kv_quant == PRT_KV_QUANT_K8V3) &&
            pipe_kv_write_t3_ == VK_NULL_HANDLE) {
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

        const bool k_is_t3 = (desc.kv_quant == PRT_KV_QUANT_TURBO3);
        const bool v_is_t3 = (k_is_t3 || desc.kv_quant == PRT_KV_QUANT_K8V3);
        const VkDeviceSize k_blk_sz = k_is_t3 ? sizeof(BlockTurbo3) : (desc.kv_is_q4 ? sizeof(BlockQ4_0) : sizeof(BlockQ8_0));
        const VkDeviceSize v_blk_sz = v_is_t3 ? sizeof(BlockTurbo3) : (desc.kv_is_q4 ? sizeof(BlockQ4_0) : sizeof(BlockQ8_0));
        const VkDeviceSize kv_k_layer_bytes = aup(
            static_cast<VkDeviceSize>(max_seq_len) * desc.n_kv_heads * blocks_per_head * k_blk_sz);
        const VkDeviceSize kv_v_layer_bytes = aup(
            static_cast<VkDeviceSize>(max_seq_len) * desc.n_kv_heads * blocks_per_head * v_blk_sz);
        const VkDeviceSize kv_k_total_bytes = kv_k_layer_bytes * n_attn_layers;
        const VkDeviceSize kv_v_total_bytes = kv_v_layer_bytes * n_attn_layers;

        const VkDeviceSize sc_layer_bytes = desc.hybrid_lfm2
            ? aup(static_cast<VkDeviceSize>(std::max(1u, desc.ssm_conv_kernel - 1u)) * h * sizeof(float)) : 0;
        const VkDeviceSize sc_total_bytes = sc_layer_bytes * n_rec_layers;

        const VkDeviceSize ds_layer_bytes = (desc.n_deepstack_layers > 0) ? aup(bm * h * sizeof(float)) : 0;
        const VkDeviceSize ds_total_bytes = ds_layer_bytes * desc.n_deepstack_layers;

        if (act_cursor > max_storage_buffer_range_ ||
            kv_k_total_bytes > max_storage_buffer_range_ || kv_v_total_bytes > max_storage_buffer_range_ ||
            sc_total_bytes > max_storage_buffer_range_ || ds_total_bytes > max_storage_buffer_range_) {
            return false;
        }
        if (gpu_budget_bytes > 0 &&
            ((kv_k_total_bytes + kv_v_total_bytes) > (gpu_budget_bytes / 2ULL) ||
             (total_w + act_cursor + kv_k_total_bytes + kv_v_total_bytes + sc_total_bytes + ds_total_bytes) > gpu_budget_bytes)) {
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
            !create_host_buffer(graph_kv_k_buf_, kv_k_total_bytes) ||
            !create_host_buffer(graph_kv_v_buf_, kv_v_total_bytes)) {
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
                gl.kv_layer_off     = kv_k_layer_bytes * gl.slot;
                gl.kv_layer_range   = kv_k_layer_bytes;
                gl.kv_v_layer_off   = kv_v_layer_bytes * gl.slot;
                gl.kv_v_layer_range = kv_v_layer_bytes;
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
                         graph_kv_v_buf_.buf, gl.kv_v_layer_off, gl.kv_v_layer_range);
                gl.ds_rope_k_kv_w = next_ds();
                write_ds(gl.ds_rope_k_kv_w, ab, g_k_off_, kv_sz, ab, g_v_off_, kv_sz,
                         graph_kv_k_buf_.buf, gl.kv_layer_off, gl.kv_layer_range,
                         graph_kv_v_buf_.buf, gl.kv_v_layer_off, gl.kv_v_layer_range);
                gl.ds_gqa = next_ds();
                write_ds(gl.ds_gqa, graph_kv_k_buf_.buf, gl.kv_layer_off, gl.kv_layer_range,
                         graph_kv_v_buf_.buf, gl.kv_v_layer_off, gl.kv_v_layer_range,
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

        const uint32_t kv_mode = (gd_.kv_quant == PRT_KV_QUANT_K8V3) ? 3u
                               : ((gd_.kv_quant == PRT_KV_QUANT_TURBO3) ? 2u : (gd_.kv_is_q4 ? 1u : 0u));
        VkPipeline kv_wr_pipe = (kv_mode >= 2u) ? pipe_kv_write_t3_ : (gd_.kv_is_q4 ? pipe_kv_write_q4_ : pipe_kv_write_);
        VkPipeline gqa_pipe   = (pipe_gqa_sg_ != VK_NULL_HANDLE && gd_.head_dim <= 256u) ? pipe_gqa_sg_ : pipe_gqa_;

        bool contiguous_pos = (!gd_.use_imrope && pos_ids != nullptr);
        if (contiguous_pos) {
            for (uint32_t i = 0; i < batch_m; ++i) {
                if (pos_ids[i] != start_pos + i) { contiguous_pos = false; break; }
            }
        }
        const bool can_fuse_rope_kv = (contiguous_pos && kv_mode == 0u && pipe_rope_k_kv_w_ != VK_NULL_HANDLE &&
                                       gd_.head_dim <= 256u && (bph & 1u) == 0u);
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
                    const uint32_t rdims = (gd_.rope_dims > 0u && gd_.rope_dims <= gd_.head_dim)
                        ? (gd_.rope_dims & ~1u) : gd_.head_dim;
                    RopeKvPushHost rkp {batch_m, start_pos, gd_.n_kv_heads, gd_.head_dim, bph,
                                        layer_theta, gd_.rope_neox ? 1u : 0u, rdims,
                                        gd_.rope_scaling_type, gd_.rope_scaling_factor, gd_.rope_orig_ctx};
                    fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_rope_k_kv_w_);
                    fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &gl.ds_rope_k_kv_w, 0, nullptr);
                    fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(rkp), &rkp);
                    fn_.cmd_dispatch(cmd_buf_, gd_.n_kv_heads, batch_m, 1);
                    emit_bar();
                } else {
                    emit_rope(gl.ds_rope_q, gd_.n_heads, layer_theta);
                    emit_rope(gl.ds_rope_k, gd_.n_kv_heads, layer_theta);
                    emit_bar();

                    if (kv_mode >= 2u) {
                        KvWritePushHost kwp {batch_m, start_pos, gd_.n_kv_heads, gd_.head_dim, bph, kv_mode};
                        fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, kv_wr_pipe);
                        fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &gl.ds_kv_write, 0, nullptr);
                        fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(kwp), &kwp);
                        fn_.cmd_dispatch(cmd_buf_, gd_.n_kv_heads, batch_m, 1);
                    } else {
                        const uint32_t pairs = batch_m * ((gd_.n_kv_heads * bph) >> 1);
                        KvWritePushHost kwp {batch_m, start_pos, gd_.n_kv_heads, gd_.head_dim, bph, kv_mode};
                        fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, kv_wr_pipe);
                        fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &gl.ds_kv_write, 0, nullptr);
                        fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(kwp), &kwp);
                        fn_.cmd_dispatch(cmd_buf_, (pairs + 63u) / 64u, 1, 1);
                    }
                    emit_bar();
                }

                {
                    AttnPushHost ap {batch_m, start_pos, gd_.n_heads, gd_.n_kv_heads, gd_.head_dim, bph, attn_scale, kv_mode};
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

