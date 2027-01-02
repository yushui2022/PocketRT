    bool run_vit_streaming_layers_locked(
        const VitBlockGraphParams& vp,
        uint32_t N, uint32_t vh, uint32_t vff, uint32_t nh, uint32_t hd,
        uint32_t merge, uint32_t m2, uint32_t n_out, uint32_t m_dim,
        bool has_fused_qkv, bool has_quant_linear, uint32_t n_ds_actual, uint32_t max_ds_fc1,
        bool has_patch, bool has_pos, bool has_proj,
        uint32_t end_N, uint32_t n_proj_out, uint32_t proj_cat_dim
    ) {
        const VkDeviceSize w_align = std::max<VkDeviceSize>(min_storage_align_, 16);
        const VkDeviceSize a_align = std::max<VkDeviceSize>(min_storage_align_, 256);
        auto wup = [&](VkDeviceSize v) -> VkDeviceSize {
            const VkDeviceSize x = std::max<VkDeviceSize>(v, 16);
            return ((x + w_align - 1) / w_align) * w_align;
        };
        auto aup = [&](VkDeviceSize v) -> VkDeviceSize {
            const VkDeviceSize x = std::max<VkDeviceSize>(v, 16);
            return ((x + a_align - 1) / a_align) * a_align;
        };
        auto lin_slab_bytes = [&](const GraphTensorRef& w, const GraphTensorRef& b,
                                  uint32_t out_d, uint32_t in_d) -> VkDeviceSize {
            if (!w.data) return 0;
            VkDeviceSize s = wup(static_cast<VkDeviceSize>(out_d) * tensor_row_bytes(w.type, in_d));
            if (b.data) s += wup(static_cast<VkDeviceSize>(out_d) * sizeof(float));
            return s;
        };

        // Compute worst-case single-stage weight footprint (typically 32-80 MB vs 815-1058 MB monolithic!)
        VkDeviceSize max_layer_bytes = 0;
        if (has_patch) {
            VkDeviceSize pb = lin_slab_bytes(vp.patch_w, vp.patch_b, vh, vp.patch_in_dim);
            if (vp.patch_w1.data) pb += lin_slab_bytes(vp.patch_w1, {}, vh, vp.patch_in_dim);
            max_layer_bytes = std::max(max_layer_bytes, pb);
        }
        if (vp.has_win_merger) {
            const auto& wm = vp.win_merger;
            const uint32_t cat_d = vh * 4u;
            VkDeviceSize mb = wup(static_cast<VkDeviceSize>(vh) * sizeof(float)) * 2u +
                              wup(static_cast<VkDeviceSize>(cat_d) * sizeof(float)) * 2u +
                              lin_slab_bytes(wm.wq, wm.qb, vh, vh) +
                              lin_slab_bytes(wm.wk, wm.kb, vh, vh) +
                              lin_slab_bytes(wm.wv, wm.vb, vh, vh) +
                              lin_slab_bytes(wm.wo, wm.ob, vh, vh) +
                              lin_slab_bytes(wm.ds_up_w, wm.ds_up_b, wm.ds_ffn_dim, cat_d) +
                              lin_slab_bytes(wm.ds_down_w, wm.ds_down_b, vh, wm.ds_ffn_dim);
            max_layer_bytes = std::max(max_layer_bytes, mb);
        }
        uint32_t ds_cnt_chk = 0;
        for (uint32_t l = 0; l < vp.n_layers; ++l) {
            const auto& d = vp.layers[l];
            VkDeviceSize lb = wup(static_cast<VkDeviceSize>(vh) * sizeof(float)) * 4u;
            if (d.wqkv.data) {
                lb += lin_slab_bytes(d.wqkv, d.qkvb, 3u * vh, vh);
            } else {
                lb += lin_slab_bytes(d.wq, d.qb, vh, vh) +
                      lin_slab_bytes(d.wk, d.kb, vh, vh) +
                      lin_slab_bytes(d.wv, d.vb, vh, vh);
            }
            lb += lin_slab_bytes(d.wo, d.ob, vh, vh) +
                  lin_slab_bytes(d.fc1_w, d.fc1_b, vff, vh) +
                  lin_slab_bytes(d.fc2_w, d.fc2_b, vh, vff);
            if (d.ds_fc1_w.data && ds_cnt_chk < n_ds_actual) {
                lb += wup(static_cast<VkDeviceSize>(m_dim) * sizeof(float)) * 2u +
                      lin_slab_bytes(d.ds_fc1_w, d.ds_fc1_b, d.ds_fc1_dim, m_dim) +
                      lin_slab_bytes(d.ds_fc2_w, d.ds_fc2_b, vp.llm_hidden_dim, d.ds_fc1_dim);
                ++ds_cnt_chk;
            }
            max_layer_bytes = std::max(max_layer_bytes, lb);
        }
        if (vp.post_ln_w.data) {
            max_layer_bytes = std::max(max_layer_bytes, wup(static_cast<VkDeviceSize>(vh) * sizeof(float)) * 2u);
        }
        if (has_proj) {
            VkDeviceSize prb = 0;
            if (vp.proj_ln_w.data) prb += wup(static_cast<VkDeviceSize>(proj_cat_dim) * sizeof(float)) * 2u;
            if (vp.proj_linear_w.data) {
                prb += lin_slab_bytes(vp.proj_linear_w, vp.proj_linear_b, vp.llm_hidden_dim, proj_cat_dim);
            } else {
                prb += lin_slab_bytes(vp.proj_up_w, vp.proj_up_b, vp.proj_up_dim, proj_cat_dim) +
                       lin_slab_bytes(vp.proj_down_w, vp.proj_down_b, vp.llm_hidden_dim, vp.proj_up_dim);
            }
            max_layer_bytes = std::max(max_layer_bytes, prb);
        }
        if (max_layer_bytes == 0 || max_layer_bytes > max_storage_buffer_range_ || max_layer_bytes > 128ULL * 1024ULL * 1024ULL) {
            return false;
        }

        // Compute GPU-resident activation buffer (kept on GPU across head, all 24-27 layers, merger & projector!)
        const VkDeviceSize tok_bytes  = aup(static_cast<VkDeviceSize>(N) * vh * sizeof(float));
        const VkDeviceSize norm_bytes = aup(static_cast<VkDeviceSize>(std::max<size_t>({
            static_cast<size_t>(N) * vh,
            vp.has_win_merger ? (static_cast<size_t>(end_N) * vh * 4ULL) : size_t(0),
            has_proj ? (static_cast<size_t>(n_proj_out) * proj_cat_dim) : size_t(0)
        })) * sizeof(float));
        const size_t work_elems = std::max<size_t>({
            static_cast<size_t>(N) * vff,
            has_fused_qkv ? (static_cast<size_t>(N) * 3ULL * vh) : size_t(0),
            static_cast<size_t>(n_out) * max_ds_fc1,
            static_cast<size_t>(n_out) * vh * m2,
            has_patch ? (static_cast<size_t>(N) * vp.patch_in_dim) : size_t(0),
            vp.has_win_merger ? (static_cast<size_t>(end_N) * vp.win_merger.ds_ffn_dim) : size_t(0),
            (has_proj && vp.proj_up_dim > 0u) ? (static_cast<size_t>(n_proj_out) * vp.proj_up_dim) : size_t(0)
        });
        const VkDeviceSize work_bytes = aup(static_cast<VkDeviceSize>(work_elems) * sizeof(float));
        const size_t tmp_elems = std::max<size_t>({
            static_cast<size_t>(N) * std::max(vh, vff),
            static_cast<size_t>(n_out) * std::max(vp.llm_hidden_dim, max_ds_fc1),
            vp.has_win_merger ? (static_cast<size_t>(end_N) * vp.win_merger.ds_ffn_dim) : size_t(0),
            has_proj ? (static_cast<size_t>(n_proj_out) * std::max(vp.llm_hidden_dim, vp.proj_up_dim)) : size_t(0)
        });
        const VkDeviceSize tmp_bytes    = has_quant_linear ? aup(static_cast<VkDeviceSize>(tmp_elems) * sizeof(float)) : 0;
        const VkDeviceSize ds_one_bytes = (n_ds_actual > 0 && vp.llm_hidden_dim > 0)
            ? aup(static_cast<VkDeviceSize>(n_out) * vp.llm_hidden_dim * sizeof(float))
            : 0;
        const VkDeviceSize proj_bytes   = (has_proj && vp.llm_hidden_dim > 0)
            ? aup(static_cast<VkDeviceSize>(n_proj_out) * vp.llm_hidden_dim * sizeof(float))
            : 0;

        VkDeviceSize off = 0;
        const VkDeviceSize off_x    = off; off += tok_bytes;
        const VkDeviceSize off_norm = off; off += norm_bytes;
        const VkDeviceSize off_q    = off; off += tok_bytes;
        const VkDeviceSize off_k    = off; off += tok_bytes;
        const VkDeviceSize off_v    = off; off += tok_bytes;
        const VkDeviceSize off_work = off; off += work_bytes;
        const VkDeviceSize off_tmp  = off; off += tmp_bytes;
        const VkDeviceSize off_ds   = off; off += ds_one_bytes * n_ds_actual;
        const VkDeviceSize off_proj = off; off += proj_bytes;
        if (off == 0 || off > max_storage_buffer_range_ || off > 128ULL * 1024ULL * 1024ULL) {
            return false;
        }

        GpuBuffer layer_slab {};
        GpuBuffer act_buf {};
        VkDescriptorPool pool = VK_NULL_HANDLE;
        auto cleanup_stream = [&]() noexcept {
            if (pool) { fn_.destroy_desc_pool(device_, pool, nullptr); pool = VK_NULL_HANDLE; }
            destroy_buffer(act_buf);
            destroy_buffer(layer_slab);
        };

        if (!create_host_buffer(layer_slab, max_layer_bytes) || !create_host_buffer(act_buf, off)) {
            cleanup_stream();
            return false;
        }

        constexpr uint32_t kMaxLayerSets = 48u;
        VkDescriptorPoolSize psz {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kMaxLayerSets * 4u};
        VkDescriptorPoolCreateInfo dpci {};
        dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets = kMaxLayerSets;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes = &psz;
        if (fn_.create_desc_pool(device_, &dpci, nullptr, &pool) != VK_SUCCESS) {
            cleanup_stream();
            return false;
        }
        std::vector<VkDescriptorSetLayout> layouts(kMaxLayerSets, ds_layout_);
        std::vector<VkDescriptorSet> sets(kMaxLayerSets, VK_NULL_HANDLE);
        VkDescriptorSetAllocateInfo dsai {};
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = pool;
        dsai.descriptorSetCount = kMaxLayerSets;
        dsai.pSetLayouts = layouts.data();
        if (fn_.alloc_desc_sets(device_, &dsai, sets.data()) != VK_SUCCESS) {
            cleanup_stream();
            return false;
        }

        auto* act_base = static_cast<uint8_t*>(act_buf.mapped);
        auto* slab_base = static_cast<uint8_t*>(layer_slab.mapped);
        if (has_patch) {
            const size_t patch_in_b = static_cast<size_t>(N) * vp.patch_in_dim * sizeof(float);
            std::memcpy(act_base + off_work, vp.patch_cols, patch_in_b);
            flush_buffer(act_buf, off_work, patch_in_b);
            if (has_pos) {
                const VkDeviceSize pdst = (vp.patch_reorder_merge > 1u) ? off_norm : off_x;
                const size_t pos_b = static_cast<size_t>(N) * vh * sizeof(float);
                std::memcpy(act_base + pdst, vp.pos_embd_host, pos_b);
                flush_buffer(act_buf, pdst, pos_b);
            }
        } else {
            const size_t x_in_bytes = static_cast<size_t>(N) * vh * sizeof(float);
            std::memcpy(act_base + off_x, vp.x_inout, x_in_bytes);
            flush_buffer(act_buf, off_x, x_in_bytes);
        }

        const VkBuffer ab = act_buf.buf;
        const VkBuffer db = dummy_buf_.buf;
        const VkDeviceSize dsz = dummy_buf_.size;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));
        uint32_t scale_bits = 0;
        std::memcpy(&scale_bits, &attn_scale, sizeof(uint32_t));

        VkMemoryBarrier bar {};
        bar.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        bar.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        auto emit_bar = [&]() noexcept {
            fn_.cmd_barrier(cmd_buf_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &bar, 0, nullptr, 0, nullptr);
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

        auto emit_ln_eps = [&](VkDescriptorSet ds, const VitBoundWeight& b, uint32_t m_cnt, uint32_t dim, float eps) -> bool {
            if (!ds) return false;
            NormPushHost npc { m_cnt, dim, eps, b.valid ? 1u : 0u };
            fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layernorm_);
            fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &ds, 0, nullptr);
            fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(npc), &npc);
            fn_.cmd_dispatch(cmd_buf_, m_cnt, 1, 1);
            return true;
        };
        auto emit_ln = [&](VkDescriptorSet ds, const VitBoundWeight& b, uint32_t m_cnt, uint32_t dim) -> bool {
            return emit_ln_eps(ds, b, m_cnt, dim, vp.ln_eps);
        };
        auto emit_spatial = [&](VkDescriptorSet ds, uint32_t op, uint32_t n_elems, uint32_t pw, uint32_t sc) -> bool {
            if (!ds || !pipe_vit_spatial_win_) return false;
            const uint32_t wg = (n_elems + 127u) / 128u;
            if (wg > max_wg_count_[0]) return false;
            VitSpatialWinPushHost spc { op, n_elems, vh, pw, sc };
            fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_vit_spatial_win_);
            fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &ds, 0, nullptr);
            fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(spc), &spc);
            fn_.cmd_dispatch(cmd_buf_, wg, 1, 1);
            return true;
        };

        auto emit_lin = [&](const VitLinearOp& op, uint32_t m_cnt, uint32_t epilogue) -> bool {
            if (is_float_vit_type(op.w.type)) {
                uint32_t eff_ep = epilogue;
                if (eff_ep == 1u && !op.b.valid) eff_ep = 0u;
                const uint32_t packed_ep = (eff_ep & 7u) | (op.b.valid ? 8u : 0u);
                FloatGemmPushHost fpc {
                    0u, m_cnt, op.out_dim, op.in_dim, 0u, 0u, 0u,
                    float_vit_dtype_mode(op.w.type), packed_ep
                };
                const uint32_t gx = (op.out_dim + 31u) / 32u;
                const uint32_t gy = (m_cnt + 31u) / 32u;
                if (gx > max_wg_count_[0] || gy > max_wg_count_[1]) return false;
                fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_f16_bf16_gemm_);
                fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &op.ds_main, 0, nullptr);
                fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(fpc), &fpc);
                fn_.cmd_dispatch(cmd_buf_, gx, gy, 1);
                return true;
            }
            VkPipeline pipe = VK_NULL_HANDLE;
            uint32_t rows_per_wg = 4u;
            uint32_t gy = m_cnt;
            if (m_cnt >= 3u && subgroup_size_ >= 32u && op.w.type == TensorType::Q4_0 && pipe_q4_0_gemm_sg_ != VK_NULL_HANDLE && (op.in_dim & 63u) == 0u) {
                pipe = pipe_q4_0_gemm_sg_; rows_per_wg = 8u; gy = (m_cnt + 3u) / 4u;
            } else if (m_cnt >= 3u && subgroup_size_ >= 32u && op.w.type == TensorType::Q8_0 && pipe_q8_0_gemm_sg_ != VK_NULL_HANDLE && (op.in_dim & 63u) == 0u) {
                pipe = pipe_q8_0_gemm_sg_; rows_per_wg = 8u; gy = (m_cnt + 3u) / 4u;
            } else if (m_cnt >= 3u && subgroup_size_ >= 32u && op.w.type == TensorType::Q4_K && pipe_q4_k_gemm_sg_ != VK_NULL_HANDLE && (op.in_dim % 256u) == 0u) {
                pipe = pipe_q4_k_gemm_sg_; rows_per_wg = 8u; gy = (m_cnt + 3u) / 4u;
            } else {
                choose_matmul_pipe_and_rows(op.w.type, op.in_dim, 0u, 0u, /*allow_fp16=*/false, pipe, rows_per_wg);
            }
            if (pipe == VK_NULL_HANDLE) return false;
            const uint32_t gx = (op.out_dim + rows_per_wg - 1u) / rows_per_wg;
            if (gx > max_wg_count_[0] || gy > max_wg_count_[1]) return false;
            if (is_extra_quant_type(op.w.type)) {
                QuantExtraPushHost xpc { 0u, m_cnt, op.out_dim, op.in_dim, 0u, 0u, static_cast<uint32_t>(op.w.type) };
                fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
                fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &op.ds_main, 0, nullptr);
                fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(xpc), &xpc);
            } else {
                MatmulPushHost mpc { 0u, m_cnt, op.out_dim, op.in_dim, 0u, 0u };
                fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
                fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &op.ds_main, 0, nullptr);
                fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(mpc), &mpc);
            }
            fn_.cmd_dispatch(cmd_buf_, gx, gy, 1);
            const uint32_t tot = m_cnt * op.out_dim;
            const uint32_t wg1d = (tot + 127u) / 128u;
            if (wg1d > max_wg_count_[0]) return false;
            if (op.b.valid && op.ds_bias) {
                emit_bar();
                AddPushHost apc { tot, op.out_dim, 1.0f };
                fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_add_);
                fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &op.ds_bias, 0, nullptr);
                fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(apc), &apc);
                fn_.cmd_dispatch(cmd_buf_, wg1d, 1, 1);
            }
            if ((epilogue == 3u || epilogue == 4u) && op.ds_gelu) {
                emit_bar();
                ElemPushHost epc { tot, (epilogue == 4u) ? 2u : 1u };
                fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_elem_);
                fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &op.ds_gelu, 0, nullptr);
                fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(epc), &epc);
                fn_.cmd_dispatch(cmd_buf_, wg1d, 1, 1);
            }
            if (epilogue == 2u && op.ds_res) {
                emit_bar();
                AddPushHost rpc { tot, tot, 1.0f };
                fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_add_);
                fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &op.ds_res, 0, nullptr);
                fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(rpc), &rpc);
                fn_.cmd_dispatch(cmd_buf_, wg1d, 1, 1);
            }
            return true;
        };

        VkCommandBufferBeginInfo bi {};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;

        VkDeviceSize w_cur = 0;
        uint32_t s_cur = 0;
        auto next_ds = [&]() -> VkDescriptorSet { return sets[s_cur++]; };
        auto stage = [&](const void* src, VkDeviceSize raw_bytes, TensorType t, VitBoundWeight& out_w) -> bool {
            out_w = {};
            if (!src || raw_bytes == 0) return true;
            const VkDeviceSize pad = wup(raw_bytes);
            if (w_cur + pad > layer_slab.size) return false;
            std::memcpy(slab_base + w_cur, src, static_cast<size_t>(raw_bytes));
            out_w = { layer_slab.buf, w_cur, pad, 0u, t, true };
            w_cur += pad;
            return true;
        };
        auto stage_vec = [&](const GraphTensorRef& r, uint32_t dim, VitBoundWeight& out_w) -> bool {
            if (!r.data) { out_w = {}; return true; }
            return stage(r.data, static_cast<VkDeviceSize>(dim) * sizeof(float), r.type, out_w);
        };
        auto stage_lin = [&](const GraphTensorRef& w, const GraphTensorRef& b,
                             uint32_t out_d, uint32_t in_d, VitLinearOp& op) -> bool {
            op = {};
            op.out_dim = out_d;
            op.in_dim  = in_d;
            const VkDeviceSize wb = static_cast<VkDeviceSize>(out_d) * tensor_row_bytes(w.type, in_d);
            return stage(w.data, wb, w.type, op.w) && stage_vec(b, out_d, op.b);
        };
        auto bind_ln = [&](const VitBoundWeight& w, const VitBoundWeight& b,
                           VkDeviceSize x_off, VkDeviceSize x_rng,
                           VkDeviceSize y_off, VkDeviceSize y_rng) -> VkDescriptorSet {
            VkDescriptorSet ds = next_ds();
            write_ds(ds, ab, x_off, x_rng, w.buf, w.bind_off, w.range,
                     b.valid ? b.buf : db, b.valid ? b.bind_off : 0, b.valid ? b.range : dsz,
                     ab, y_off, y_rng);
            return ds;
        };
        auto bind_lin = [&](VitLinearOp& op, VkDeviceSize x_off, VkDeviceSize x_rng,
                            VkDeviceSize y_off, VkDeviceSize y_rng, bool need_res, bool need_gelu) {
            if (is_float_vit_type(op.w.type)) {
                op.ds_main = next_ds();
                write_ds(op.ds_main, op.w.buf, op.w.bind_off, op.w.range,
                         ab, x_off, x_rng, ab, y_off, y_rng,
                         op.b.valid ? op.b.buf : db, op.b.valid ? op.b.bind_off : 0, op.b.valid ? op.b.range : dsz);
            } else {
                const VkDeviceSize mid_off = need_res ? off_tmp : y_off;
                const VkDeviceSize mid_rng = need_res ? tmp_bytes : y_rng;
                op.ds_main = next_ds();
                write_ds(op.ds_main, op.w.buf, op.w.bind_off, op.w.range,
                         ab, x_off, x_rng, ab, mid_off, mid_rng, db, 0, dsz);
                if (op.b.valid) {
                    op.ds_bias = next_ds();
                    write_ds(op.ds_bias, op.b.buf, op.b.bind_off, op.b.range,
                             db, 0, dsz, db, 0, dsz, ab, mid_off, mid_rng);
                }
                if (need_gelu) {
                    op.ds_gelu = next_ds();
                    write_ds(op.ds_gelu, ab, mid_off, mid_rng, db, 0, dsz, db, 0, dsz, ab, mid_off, mid_rng);
                }
                if (need_res) {
                    op.ds_res = next_ds();
                    write_ds(op.ds_res, ab, mid_off, mid_rng, db, 0, dsz, db, 0, dsz, ab, y_off, y_rng);
                }
            }
        };

        // 0. Optional Fused Head Patch Projection Stage
        if (has_patch) {
            w_cur = 0; s_cur = 0;
            VitLinearOp pw0 {}, pw1 {};
            if (!stage_lin(vp.patch_w, vp.patch_b, vh, vp.patch_in_dim, pw0) ||
                (vp.patch_w1.data && !stage_lin(vp.patch_w1, {}, vh, vp.patch_in_dim, pw1))) {
                cleanup_stream(); return false;
            }
            flush_buffer(layer_slab, 0, w_cur);
            const VkDeviceSize pdst = (vp.patch_reorder_merge > 1u) ? off_norm : off_x;
            const VkDeviceSize prng = (vp.patch_reorder_merge > 1u) ? norm_bytes : tok_bytes;
            bind_lin(pw0, off_work, work_bytes, pdst, prng, has_pos, false);
            if (vp.patch_w1.data) {
                bind_lin(pw1, off_work, work_bytes, pdst, prng, true, false);
            }
            VkDescriptorSet ds_perm = VK_NULL_HANDLE;
            if (vp.patch_reorder_merge > 1u) {
                ds_perm = next_ds();
                write_ds(ds_perm, ab, off_norm, norm_bytes, db, 0, dsz, db, 0, dsz, ab, off_x, tok_bytes);
            }
            fn_.reset_cmd_buf(cmd_buf_, 0);
            if (fn_.begin_cmd_buf(cmd_buf_, &bi) != VK_SUCCESS) { cleanup_stream(); return false; }
            bool ok0 = emit_lin(pw0, N, has_pos ? 2u : 1u);
            if (ok0 && vp.patch_w1.data) { emit_bar(); ok0 = emit_lin(pw1, N, 2u); }
            if (ok0 && vp.patch_reorder_merge > 1u) {
                emit_bar();
                ok0 = emit_spatial(ds_perm, 0u, N * vh, vp.pos_w, vp.patch_reorder_merge);
            }
            if (!ok0 || fn_.end_cmd_buf(cmd_buf_) != VK_SUCCESS || !submit_and_wait()) {
                cleanup_stream(); return false;
            }
        }

        uint32_t ds_idx = 0;
        uint32_t cur_N = N;
        uint32_t cur_w = vp.pos_w;
        for (uint32_t l = 0; l < vp.n_layers; ++l) {
            const auto& d = vp.layers[l];
            w_cur = 0; s_cur = 0;
            VitLayerGraphState gl {};
            bool ok = stage_vec(d.ln1_w, vh, gl.ln1_w) && stage_vec(d.ln1_b, vh, gl.ln1_b) &&
                      stage_vec(d.ln2_w, vh, gl.ln2_w) && stage_vec(d.ln2_b, vh, gl.ln2_b);
            if (ok) {
                if (d.wqkv.data) {
                    gl.has_wqkv = true;
                    ok = stage_lin(d.wqkv, d.qkvb, 3u * vh, vh, gl.wqkv);
                } else {
                    ok = stage_lin(d.wq, d.qb, vh, vh, gl.wq) &&
                         stage_lin(d.wk, d.kb, vh, vh, gl.wk) &&
                         stage_lin(d.wv, d.vb, vh, vh, gl.wv);
                }
            }
            if (ok) {
                ok = stage_lin(d.wo, d.ob, vh, vh, gl.wo) &&
                     stage_lin(d.fc1_w, d.fc1_b, vff, vh, gl.fc1) &&
                     stage_lin(d.fc2_w, d.fc2_b, vh, vff, gl.fc2);
            }
            if (ok && d.ds_fc1_w.data && ds_idx < n_ds_actual) {
                gl.has_ds = true;
                gl.ds_fc1_dim = d.ds_fc1_dim;
                ok = stage_vec(d.ds_norm_w, m_dim, gl.ds_norm_w) &&
                     stage_vec(d.ds_norm_b, m_dim, gl.ds_norm_b) &&
                     stage_lin(d.ds_fc1_w, d.ds_fc1_b, d.ds_fc1_dim, m_dim, gl.ds_fc1) &&
                     stage_lin(d.ds_fc2_w, d.ds_fc2_b, vp.llm_hidden_dim, d.ds_fc1_dim, gl.ds_fc2);
            }
            if (!ok) { cleanup_stream(); return false; }
            flush_buffer(layer_slab, 0, w_cur);

            gl.ds_ln1 = bind_ln(gl.ln1_w, gl.ln1_b, off_x, tok_bytes, off_norm, norm_bytes);
            if (gl.has_wqkv) {
                bind_lin(gl.wqkv, off_norm, norm_bytes, off_work, work_bytes, false, false);
                gl.ds_qkv_split = next_ds();
                write_ds(gl.ds_qkv_split, ab, off_work, work_bytes, ab, off_q, tok_bytes,
                         ab, off_k, tok_bytes, ab, off_v, tok_bytes);
            } else {
                bind_lin(gl.wq, off_norm, norm_bytes, off_q, tok_bytes, false, false);
                bind_lin(gl.wk, off_norm, norm_bytes, off_k, tok_bytes, false, false);
                bind_lin(gl.wv, off_norm, norm_bytes, off_v, tok_bytes, false, false);
            }
            gl.ds_attn = next_ds();
            write_ds(gl.ds_attn, ab, off_q, tok_bytes, ab, off_k, tok_bytes,
                     ab, off_v, tok_bytes, ab, off_norm, norm_bytes);
            bind_lin(gl.wo, off_norm, norm_bytes, off_x, tok_bytes, true, false);
            gl.ds_ln2 = bind_ln(gl.ln2_w, gl.ln2_b, off_x, tok_bytes, off_norm, norm_bytes);
            bind_lin(gl.fc1, off_norm, norm_bytes, off_work, work_bytes, false, true);
            bind_lin(gl.fc2, off_work, work_bytes, off_x, tok_bytes, true, false);
            if (gl.has_ds) {
                const VkDeviceSize dst_ds_off = off_ds + static_cast<VkDeviceSize>(ds_idx) * ds_one_bytes;
                const VkDeviceSize ds_mid_req = aup(static_cast<VkDeviceSize>(n_out) * gl.ds_fc1_dim * sizeof(float));
                const VkDeviceSize qkv_span = 3ULL * tok_bytes;
                if (ds_mid_req > qkv_span) { cleanup_stream(); return false; }
                gl.ds_merger_ln = bind_ln(gl.ds_norm_w, gl.ds_norm_b, off_x, tok_bytes, off_work, work_bytes);
                bind_lin(gl.ds_fc1, off_work, work_bytes, off_q, qkv_span, false, true);
                bind_lin(gl.ds_fc2, off_q, qkv_span, dst_ds_off, ds_one_bytes, false, false);
                ++ds_idx;
            }

            fn_.reset_cmd_buf(cmd_buf_, 0);
            if (fn_.begin_cmd_buf(cmd_buf_, &bi) != VK_SUCCESS) { cleanup_stream(); return false; }
            bool rec_ok = emit_ln(gl.ds_ln1, gl.ln1_b, cur_N, vh);
            if (rec_ok) {
                emit_bar();
                if (gl.has_wqkv) {
                    rec_ok = emit_lin(gl.wqkv, cur_N, 1u);
                    if (rec_ok) {
                        emit_bar();
                        VitQkvRope2DPushHost qpc { cur_N, nh, hd, cur_w, merge, vp.use_rope_2d ? 1u : 0u };
                        fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_vit_qkv_rope2d_);
                        fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &gl.ds_qkv_split, 0, nullptr);
                        fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(qpc), &qpc);
                        fn_.cmd_dispatch(cmd_buf_, nh, cur_N, 1);
                        emit_bar();
                    }
                } else {
                    rec_ok = emit_lin(gl.wq, cur_N, 1u) && emit_lin(gl.wk, cur_N, 1u) && emit_lin(gl.wv, cur_N, 1u);
                    if (rec_ok) emit_bar();
                }
            }
            if (rec_ok) {
                VitAttnPushHost apc { cur_N, nh, hd, attn_scale };
                fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_vit_bidir_attn_);
                fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &gl.ds_attn, 0, nullptr);
                fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(apc), &apc);
                fn_.cmd_dispatch(cmd_buf_, nh, (cur_N + 7u) / 8u, 1);
                emit_bar();
                rec_ok = emit_lin(gl.wo, cur_N, 2u);
            }
            if (rec_ok) { emit_bar(); rec_ok = emit_ln(gl.ds_ln2, gl.ln2_b, cur_N, vh); }
            if (rec_ok) { emit_bar(); rec_ok = emit_lin(gl.fc1, cur_N, 3u); }
            if (rec_ok) { emit_bar(); rec_ok = emit_lin(gl.fc2, cur_N, 2u); }
            if (rec_ok && gl.has_ds) {
                emit_bar();
                rec_ok = emit_ln(gl.ds_merger_ln, gl.ds_norm_b, n_out, m_dim);
                if (rec_ok) { emit_bar(); rec_ok = emit_lin(gl.ds_fc1, n_out, 3u); }
                if (rec_ok) { emit_bar(); rec_ok = emit_lin(gl.ds_fc2, n_out, 1u); }
            }
            const bool is_final_gpu_step = (l + 1u == vp.n_layers) &&
                                           !(vp.has_win_merger && l == vp.win_merger_after_layer) &&
                                           !vp.post_ln_w.data && !has_proj;
            if (rec_ok && is_final_gpu_step) {
                emit_host_read_barrier();
            }
            if (!rec_ok || fn_.end_cmd_buf(cmd_buf_) != VK_SUCCESS || !submit_and_wait()) {
                cleanup_stream();
                return false;
            }

            // Optional MiniCPM-V 4.7 Intra-ViT 2x2 Window Attention + 4->1 Downsample Merger Stage
            if (vp.has_win_merger && l == vp.win_merger_after_layer) {
                const auto& wm = vp.win_merger;
                const uint32_t n_ds_w = cur_N / 4u;
                const uint32_t cat_d  = vh * 4u;
                w_cur = 0; s_cur = 0;
                VitBoundWeight ln1w{}, ln1b{}, dslnw{}, dslnb{};
                VitLinearOp wq{}, wk{}, wv{}, wo{}, dsup{}, dsdn{};
                if (!stage_vec(wm.ln1_w, vh, ln1w) || !stage_vec(wm.ln1_b, vh, ln1b) ||
                    !stage_lin(wm.wq, wm.qb, vh, vh, wq) || !stage_lin(wm.wk, wm.kb, vh, vh, wk) ||
                    !stage_lin(wm.wv, wm.vb, vh, vh, wv) || !stage_lin(wm.wo, wm.ob, vh, vh, wo) ||
                    !stage_vec(wm.ds_ln_w, cat_d, dslnw) || !stage_vec(wm.ds_ln_b, cat_d, dslnb) ||
                    !stage_lin(wm.ds_up_w, wm.ds_up_b, wm.ds_ffn_dim, cat_d, dsup) ||
                    !stage_lin(wm.ds_down_w, wm.ds_down_b, vh, wm.ds_ffn_dim, dsdn)) {
                    cleanup_stream(); return false;
                }
                flush_buffer(layer_slab, 0, w_cur);
                VkDescriptorSet ds_perm = next_ds();
                write_ds(ds_perm, ab, off_x, tok_bytes, db, 0, dsz, db, 0, dsz, ab, off_norm, norm_bytes);
                VkDescriptorSet ds_ln1 = bind_ln(ln1w, ln1b, off_norm, norm_bytes, off_x, tok_bytes);
                bind_lin(wq, off_x, tok_bytes, off_q, tok_bytes, false, false);
                bind_lin(wk, off_x, tok_bytes, off_k, tok_bytes, false, false);
                bind_lin(wv, off_x, tok_bytes, off_v, tok_bytes, false, false);
                VkDescriptorSet ds_wattn = next_ds();
                write_ds(ds_wattn, ab, off_q, tok_bytes, ab, off_k, tok_bytes, ab, off_v, tok_bytes, ab, off_x, tok_bytes);
                bind_lin(wo, off_x, tok_bytes, off_norm, norm_bytes, true, false);
                VkDescriptorSet ds_mean = next_ds();
                write_ds(ds_mean, ab, off_norm, norm_bytes, db, 0, dsz, db, 0, dsz, ab, off_x, tok_bytes);
                VkDescriptorSet ds_dsln = bind_ln(dslnw, dslnb, off_norm, norm_bytes, off_q, tok_bytes);
                bind_lin(dsup, off_q, tok_bytes, off_work, work_bytes, false, true);
                bind_lin(dsdn, off_work, work_bytes, off_x, tok_bytes, true, false);

                fn_.reset_cmd_buf(cmd_buf_, 0);
                if (fn_.begin_cmd_buf(cmd_buf_, &bi) != VK_SUCCESS) { cleanup_stream(); return false; }
                bool wok = emit_spatial(ds_perm, 0u, cur_N * vh, cur_w, 2u);
                if (wok) { emit_bar(); wok = emit_ln(ds_ln1, ln1b, cur_N, vh); }
                if (wok) { emit_bar(); wok = emit_lin(wq, cur_N, 1u) && emit_lin(wk, cur_N, 1u) && emit_lin(wv, cur_N, 1u); }
                if (wok) {
                    emit_bar();
                    VitSpatialWinPushHost wpc { 2u, n_ds_w, nh, hd, scale_bits };
                    fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_vit_spatial_win_);
                    fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &ds_wattn, 0, nullptr);
                    fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(wpc), &wpc);
                    fn_.cmd_dispatch(cmd_buf_, nh, n_ds_w, 1);
                    emit_bar();
                    wok = emit_lin(wo, cur_N, 2u);
                }
                if (wok) { emit_bar(); wok = emit_spatial(ds_mean, 1u, n_ds_w * vh, 0u, 2u) && emit_ln(ds_dsln, dslnb, n_ds_w, cat_d); }
                if (wok) { emit_bar(); wok = emit_lin(dsup, n_ds_w, 3u); }
                if (wok) { emit_bar(); wok = emit_lin(dsdn, n_ds_w, 2u); }
                if (wok && (l + 1u == vp.n_layers) && !vp.post_ln_w.data && !has_proj) emit_host_read_barrier();
                if (!wok || fn_.end_cmd_buf(cmd_buf_) != VK_SUCCESS || !submit_and_wait()) {
                    cleanup_stream(); return false;
                }
                cur_N = n_ds_w;
                cur_w /= 2u;
            }
        }

        if (vp.post_ln_w.data) {
            w_cur = 0; s_cur = 0;
            VitBoundWeight pw {}, pb {};
            if (!stage_vec(vp.post_ln_w, vh, pw) || !stage_vec(vp.post_ln_b, vh, pb)) {
                cleanup_stream(); return false;
            }
            flush_buffer(layer_slab, 0, w_cur);
            VkDescriptorSet ds_pln = bind_ln(pw, pb, off_x, tok_bytes, off_x, tok_bytes);
            fn_.reset_cmd_buf(cmd_buf_, 0);
            if (fn_.begin_cmd_buf(cmd_buf_, &bi) != VK_SUCCESS || !emit_ln(ds_pln, pb, cur_N, vh)) {
                cleanup_stream(); return false;
            }
            if (!has_proj) emit_host_read_barrier();
            if (fn_.end_cmd_buf(cmd_buf_) != VK_SUCCESS || !submit_and_wait()) {
                cleanup_stream(); return false;
            }
        }

        if (has_proj) {
            w_cur = 0; s_cur = 0;
            VitBoundWeight plnw {}, plnb {};
            VitLinearOp plin {}, pup {}, pdn {};
            if (!stage_vec(vp.proj_ln_w, proj_cat_dim, plnw) || !stage_vec(vp.proj_ln_b, proj_cat_dim, plnb)) {
                cleanup_stream(); return false;
            }
            if (vp.proj_linear_w.data) {
                if (!stage_lin(vp.proj_linear_w, vp.proj_linear_b, vp.llm_hidden_dim, proj_cat_dim, plin)) {
                    cleanup_stream(); return false;
                }
            } else {
                if (!stage_lin(vp.proj_up_w, vp.proj_up_b, vp.proj_up_dim, proj_cat_dim, pup) ||
                    !stage_lin(vp.proj_down_w, vp.proj_down_b, vp.llm_hidden_dim, vp.proj_up_dim, pdn)) {
                    cleanup_stream(); return false;
                }
            }
            flush_buffer(layer_slab, 0, w_cur);
            const bool need_perm = (!vp.proj_pre_merged && vp.proj_merge > 1u);
            const VkDeviceSize cat_off = need_perm ? off_norm : off_x;
            const VkDeviceSize cat_rng = need_perm ? norm_bytes : tok_bytes;
            VkDescriptorSet ds_pperm = VK_NULL_HANDLE;
            if (need_perm) {
                ds_pperm = next_ds();
                write_ds(ds_pperm, ab, off_x, tok_bytes, db, 0, dsz, db, 0, dsz, ab, off_norm, norm_bytes);
            }
            const VkDeviceSize ln_out_off = plnw.valid ? off_q : cat_off;
            const VkDeviceSize ln_out_rng = plnw.valid ? tok_bytes : cat_rng;
            VkDescriptorSet ds_pln = plnw.valid ? bind_ln(plnw, plnb, cat_off, cat_rng, off_q, tok_bytes) : VK_NULL_HANDLE;
            if (vp.proj_linear_w.data) {
                bind_lin(plin, ln_out_off, ln_out_rng, off_proj, proj_bytes, false, false);
            } else {
                bind_lin(pup, ln_out_off, ln_out_rng, off_work, work_bytes, false, true);
                bind_lin(pdn, off_work, work_bytes, off_proj, proj_bytes, false, false);
            }

            fn_.reset_cmd_buf(cmd_buf_, 0);
            if (fn_.begin_cmd_buf(cmd_buf_, &bi) != VK_SUCCESS) { cleanup_stream(); return false; }
            bool pok = true;
            if (need_perm) { pok = emit_spatial(ds_pperm, 0u, cur_N * vh, cur_w, vp.proj_merge); if (pok) emit_bar(); }
            if (pok && plnw.valid) { pok = emit_ln_eps(ds_pln, plnb, n_proj_out, proj_cat_dim, vp.proj_ln_eps); if (pok) emit_bar(); }
            if (pok) {
                if (vp.proj_linear_w.data) {
                    pok = emit_lin(plin, n_proj_out, plin.b.valid ? 1u : 0u);
                } else {
                    pok = emit_lin(pup, n_proj_out, vp.proj_gelu_erf ? 4u : 3u);
                    if (pok) { emit_bar(); pok = emit_lin(pdn, n_proj_out, 1u); }
                }
            }
            if (pok) emit_host_read_barrier();
            if (!pok || fn_.end_cmd_buf(cmd_buf_) != VK_SUCCESS || !submit_and_wait()) {
                cleanup_stream(); return false;
            }
        }

        if (vp.x_inout && (!has_proj || vp.writeback_x_inout)) {
            const size_t x_out_b = static_cast<size_t>(cur_N) * vh * sizeof(float);
            invalidate_buffer(act_buf, off_x, x_out_b);
            std::memcpy(vp.x_inout, act_base + off_x, x_out_b);
        }
        if (has_proj) {
            const size_t proj_out_b = static_cast<size_t>(n_proj_out) * vp.llm_hidden_dim * sizeof(float);
            invalidate_buffer(act_buf, off_proj, proj_out_b);
            std::memcpy(vp.out_projected, act_base + off_proj, proj_out_b);
        }
        if (n_ds_actual > 0 && vp.out_deepstack) {
            const size_t h = vp.llm_hidden_dim;
            const size_t ds_valid_bytes = static_cast<size_t>(n_out) * h * sizeof(float);
            for (uint32_t di = 0; di < n_ds_actual; ++di) {
                const VkDeviceSize doff = off_ds + static_cast<VkDeviceSize>(di) * ds_one_bytes;
                invalidate_buffer(act_buf, doff, ds_valid_bytes);
                const auto* ds_src = reinterpret_cast<const float*>(act_base + doff);
                for (uint32_t t = 0; t < n_out; ++t) {
                    std::memcpy(vp.out_deepstack + (static_cast<size_t>(t) * vp.n_deepstack_layers + di) * h,
                                ds_src + static_cast<size_t>(t) * h, h * sizeof(float));
                }
            }
        }

        cleanup_stream();
        return true;
    }
