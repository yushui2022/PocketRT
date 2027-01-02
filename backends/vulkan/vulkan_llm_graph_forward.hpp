// Internal `VulkanDynamicBackend` unified LLM graph execution included via `vulkan_llm_graph.hpp`.
    bool forward_llm_unified_graph(const LlmGraphRunParams& grp) override {
        if (!graph_ready_ || !gpu_usable() || !grp.kv_cache || !grp.input_embeds ||
            grp.batch_m == 0 || grp.out_rec_step_snapshots != nullptr ||
            grp.out_normed_hidden != nullptr || grp.out_h_nextn != nullptr ||
            (gd_.is_qwen4 && gd_.has_ple && !grp.ple_emb) ||
            grp.kv_cache->kv_quant() != gd_.kv_quant ||
            grp.start_pos + grp.batch_m > graph_max_seq_) {
            return false;
        }
        const bool use_sparse_head = (grp.out_logits && !grp.compute_all_logits &&
                                      grp.active_logit_rows && grp.num_active_logit_rows > 0 &&
                                      grp.num_active_logit_rows * 8u < gd_.vocab_size);
        const bool want_all_m_argmax = (grp.out_argmax_all_m &&
                                        grp.out_argmax_token != nullptr &&
                                        grp.out_argmax_computed != nullptr &&
                                        !use_sparse_head &&
                                        grp.batch_m <= 4u &&
                                        grp.batch_m <= graph_max_batch_ &&
                                        !gd_.hybrid_lfm2 && !gd_.hybrid_qwen35 && !gd_.is_qwen4 &&
                                        pipe_argmax_ != VK_NULL_HANDLE);
        if (grp.compute_all_logits && !want_all_m_argmax) {
            return false;
        }
        const bool do_gpu_argmax = (pipe_argmax_ != VK_NULL_HANDLE &&
                                    grp.out_argmax_token != nullptr &&
                                    grp.out_argmax_computed != nullptr &&
                                    !use_sparse_head &&
                                    (!grp.compute_all_logits || want_all_m_argmax));
        if (grp.kv_cache->is_lastkv_mode() != gd_.has_lastkv) {
            return false;
        }
        if (gd_.has_lastkv && (grp.kv_cache->lastkv_num_consumers() != graph_lkv_num_consumers_ ||
                               grp.kv_cache->lastkv_sink_tokens() != graph_lkv_sink_cap_ ||
                               grp.kv_cache->lastkv_ring_capacity() != graph_lkv_ring_cap_ ||
                               grp.kv_cache->lastkv_pin_capacity() > graph_lkv_pin_cap_)) {
            return false;
        }
        const bool is_2zone = (gd_.kv_quant == PRT_KV_QUANT_TURBO3_2ZONE);
        if (is_2zone && (!grp.kv_cache->has_hot_ring() ||
                         grp.kv_cache->hot_ring_capacity() > graph_hot_ring_cap_ ||
                         grp.kv_cache->pinned_fp16_capacity() > graph_pin_fp16_cap_)) {
            return false;
        }
        std::lock_guard<std::mutex> lk(gpu_mu_);
        if (!graph_ready_ || !gpu_usable()) return false;

        if (grp.start_pos == 0) {
            graph_kv_owner_ = grp.kv_cache;
            graph_host_kv_dirty_ = false;
            if ((gd_.hybrid_lfm2 || gd_.hybrid_qwen35 || gd_.is_qwen4) && graph_sc_state_buf_.mapped && graph_sc_total_bytes_ > 0) {
                std::memset(graph_sc_state_buf_.mapped, 0, static_cast<size_t>(graph_sc_total_bytes_));
                flush_buffer(graph_sc_state_buf_, 0, graph_sc_total_bytes_);
            }
            if (gd_.is_qwen4 && graph_ple_state_buf_.mapped && graph_ple_state_bytes_ > 0) {
                std::memset(graph_ple_state_buf_.mapped, 0, static_cast<size_t>(graph_ple_state_bytes_));
                flush_buffer(graph_ple_state_buf_, 0, graph_ple_state_bytes_);
            }
            if (graph_qsa_raw_buf_.mapped && graph_qsa_raw_buf_.size > 0) {
                std::memset(graph_qsa_raw_buf_.mapped, 0, static_cast<size_t>(graph_qsa_raw_buf_.size));
                flush_buffer(graph_qsa_raw_buf_, 0, graph_qsa_raw_buf_.size);
            }
            if (graph_qsa_pool_buf_.mapped && graph_qsa_pool_buf_.size > 0) {
                std::memset(graph_qsa_pool_buf_.mapped, 0, static_cast<size_t>(graph_qsa_pool_buf_.size));
                flush_buffer(graph_qsa_pool_buf_, 0, graph_qsa_pool_buf_.size);
            }
            if (is_2zone && graph_act_buf_.mapped && grp.kv_cache->raw_pos_to_pin()) {
                const VkDeviceSize pmap_b = static_cast<VkDeviceSize>(
                    std::min<uint32_t>(graph_max_seq_, grp.kv_cache->max_seq_len())) * sizeof(int16_t);
                std::memcpy(static_cast<uint8_t*>(graph_act_buf_.mapped) + g_pin_map_off_,
                            grp.kv_cache->raw_pos_to_pin(), static_cast<size_t>(pmap_b));
                flush_buffer(graph_act_buf_, g_pin_map_off_, pmap_b);
            }
            if (gd_.has_lastkv && graph_act_buf_.mapped && grp.kv_cache->raw_cons_pos_to_pin()) {
                const VkDeviceSize cmap_b = static_cast<VkDeviceSize>(
                    std::min<uint32_t>(graph_max_seq_, grp.kv_cache->max_seq_len())) * sizeof(int16_t);
                std::memcpy(static_cast<uint8_t*>(graph_act_buf_.mapped) + g_cons_pin_map_off_,
                            grp.kv_cache->raw_cons_pos_to_pin(), static_cast<size_t>(cmap_b));
                flush_buffer(graph_act_buf_, g_cons_pin_map_off_, cmap_b);
            }
        } else if (graph_kv_owner_ != grp.kv_cache || graph_host_kv_dirty_) {
            upload_host_kv_to_gpu_locked(*grp.kv_cache, grp.start_pos);
            graph_kv_owner_ = grp.kv_cache;
            graph_host_kv_dirty_ = false;
        }

        const uint32_t eff_max_batch = (gd_.has_lastkv && grp.kv_cache->lastkv_chunk_size() > 0u)
            ? std::min(graph_max_batch_, grp.kv_cache->lastkv_chunk_size())
            : graph_max_batch_;
        for (uint32_t off = 0; off < grp.batch_m; off += eff_max_batch) {
            const uint32_t chunk_m = std::min(eff_max_batch, grp.batch_m - off);
            const uint32_t c_start = grp.start_pos + off;
            const bool is_last = (off + chunk_m == grp.batch_m);
            const bool chunk_use_imrope = gd_.use_imrope || (grp.pos_4d != nullptr);
            uint32_t local_pos[256];
            if (!chunk_use_imrope) {
                for (uint32_t i = 0; i < chunk_m; ++i) {
                    local_pos[i] = grp.pos_4d
                        ? static_cast<uint32_t>(grp.pos_4d[static_cast<size_t>(off + i) * 4u])
                        : (grp.rope_base + off + i);
                }
            }
            const uint32_t pre_hot_floor = is_2zone
                ? ((c_start > grp.kv_cache->hot_max_written_end()) ? c_start : grp.kv_cache->hot_valid_floor())
                : 0u;
            const uint32_t pre_hot_end = is_2zone ? grp.kv_cache->hot_max_written_end() : 0u;
            if (is_2zone) {
                grp.kv_cache->prepare_hot_ring_gpu_write(c_start, chunk_m);
                if (graph_act_buf_.mapped && grp.kv_cache->raw_pos_to_pin()) {
                    const VkDeviceSize p_off = g_pin_map_off_ + static_cast<VkDeviceSize>(c_start) * sizeof(int16_t);
                    const VkDeviceSize p_len = static_cast<VkDeviceSize>(chunk_m) * sizeof(int16_t);
                    std::memcpy(static_cast<uint8_t*>(graph_act_buf_.mapped) + p_off,
                                grp.kv_cache->raw_pos_to_pin() + c_start, static_cast<size_t>(p_len));
                    flush_buffer(graph_act_buf_, p_off, p_len);
                }
            }
            const uint32_t pre_cons_floor = gd_.has_lastkv
                ? ((c_start > grp.kv_cache->lastkv_max_written_end()) ? c_start : grp.kv_cache->lastkv_valid_floor())
                : 0u;
            const uint32_t pre_cons_end = gd_.has_lastkv ? grp.kv_cache->lastkv_max_written_end() : 0u;
            if (gd_.has_lastkv && graph_lkv_num_consumers_ > 0u) {
                grp.kv_cache->prepare_lastkv_consumer_gpu_write(c_start, chunk_m);
                if (graph_act_buf_.mapped && grp.kv_cache->raw_cons_pos_to_pin()) {
                    const VkDeviceSize p_off = g_cons_pin_map_off_ + static_cast<VkDeviceSize>(c_start) * sizeof(int16_t);
                    const VkDeviceSize p_len = static_cast<VkDeviceSize>(chunk_m) * sizeof(int16_t);
                    std::memcpy(static_cast<uint8_t*>(graph_act_buf_.mapped) + p_off,
                                grp.kv_cache->raw_cons_pos_to_pin() + c_start, static_cast<size_t>(p_len));
                    flush_buffer(graph_act_buf_, p_off, p_len);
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

            const bool chunk_do_am = is_last && do_gpu_argmax;
            if (!forward_llm_graph_chunk_locked(
                    grp.input_embeds + static_cast<size_t>(off) * gd_.hidden_dim,
                    chunk_m,
                    c_start,
                    chunk_use_imrope ? nullptr : local_pos,
                    chunk_pos4d,
                    grp.rope_base + off,
                    chunk_ds_layers,
                    (is_last && !use_sparse_head && !chunk_do_am) ? grp.out_logits : nullptr,
                    (is_last && use_sparse_head) ? sparse_norm_buf_.data() : nullptr,
                    grp.kv_cache,
                    chunk_do_am ? grp.out_argmax_token : nullptr,
                    chunk_do_am && want_all_m_argmax,
                    pre_cons_floor, pre_cons_end, pre_hot_floor, pre_hot_end,
                    (gd_.is_qwen4 && gd_.has_ple && grp.ple_emb) ? (grp.ple_emb + static_cast<size_t>(off) * gd_.ple_dim) : nullptr)) {
                graph_kv_owner_ = nullptr;
                return false;
            }
            if (chunk_do_am) {
                *grp.out_argmax_computed = true;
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
            gd_.hybrid_lfm2 || gd_.hybrid_qwen35 || gd_.is_qwen4 || gd_.is_moe || gd_.use_imrope ||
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
                    is_last ? out_last_norm : nullptr,
                    nullptr)) {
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
        float* out_last_norm,
        const QuantizedKVCache* kv_cache_2z = nullptr,
        uint32_t* out_argmax_ids = nullptr,
        bool argmax_all_m = false,
        uint32_t pre_cons_floor = 0u,
        uint32_t pre_cons_end = 0u,
        uint32_t pre_hot_floor = 0u,
        uint32_t pre_hot_end = 0u,
        const float* ple_emb_chunk = nullptr
    ) {
        if (!gpu_usable()) return false;

        const bool use_q35_ops = gd_.hybrid_qwen35 || gd_.is_qwen4;
        const uint32_t hc = gd_.is_qwen4 ? gd_.hc_mult : 1u;
        const uint32_t hc_dim = hc * gd_.hidden_dim;
        const uint32_t hc_lr = gd_.hc_low_rank;
        const float inv_hc = 1.0f / static_cast<float>(hc);
        const uint32_t h = gd_.hidden_dim;
        const uint32_t q_dim = gd_.n_heads * gd_.head_dim;
        const uint32_t kv_dim = gd_.n_kv_heads * gd_.head_dim;
        const uint32_t ffn = std::max({gd_.ffn_dim, gd_.expert_ffn_dim, gd_.shared_ffn_dim});
        const uint32_t bph = gd_.head_dim / 32u;
        const float base_attn_scale = (gd_.attn_scale_override > 0.0f)
            ? gd_.attn_scale_override
            : (1.0f / std::sqrt(static_cast<float>(gd_.head_dim)));
        const float attn_scale = (gd_.rope_yarn_attn_factor * gd_.rope_yarn_attn_factor) * base_attn_scale;

        const VkDeviceSize x_bytes = static_cast<VkDeviceSize>(batch_m) * h * sizeof(float);
        auto* act_base = static_cast<uint8_t*>(graph_act_buf_.mapped);
        std::memcpy(act_base + g_x_off_, input_embeds, static_cast<size_t>(x_bytes));
        flush_buffer(graph_act_buf_, g_x_off_, x_bytes);
        if (gd_.is_qwen4 && gd_.has_ple && ple_emb_chunk) {
            const VkDeviceSize pe_b = static_cast<VkDeviceSize>(batch_m) * gd_.ple_dim * sizeof(float);
            std::memcpy(act_base + g_ple_emb_off_, ple_emb_chunk, static_cast<size_t>(pe_b));
            flush_buffer(graph_act_buf_, g_ple_emb_off_, pe_b);
        }
        const bool use_imrope_chunk = (gd_.use_imrope || pos_4d != nullptr) && (pipe_imrope_ != VK_NULL_HANDLE);
        if (use_imrope_chunk && pos_4d) {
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
            if ((t == TensorType::F16 || t == TensorType::BF16) && pipe_f16_bf16_gemm_ != VK_NULL_HANDLE) {
                FloatGemmPushHost fpc {
                    0u, eff_m, out_d, in_d, x_off_e, y_off_e, 0u,
                    (t == TensorType::F16) ? 0u : 1u, 0u
                };
                fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_f16_bf16_gemm_);
                fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &ds, 0, nullptr);
                fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(fpc), &fpc);
                fn_.cmd_dispatch(cmd_buf_, (out_d + 31u) / 32u, (eff_m + 31u) / 32u, 1);
                return;
            }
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
            if (is_extra_quant_type(t)) {
                QuantExtraPushHost xpc {0u, eff_m, out_d, in_d, x_off_e, y_off_e, static_cast<uint32_t>(t)};
                fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, p);
                fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &ds, 0, nullptr);
                fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(xpc), &xpc);
            } else {
                MatmulPushHost pc {0u, eff_m, out_d, in_d, x_off_e, y_off_e};
                fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, p);
                fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &ds, 0, nullptr);
                fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            }
            fn_.cmd_dispatch(cmd_buf_, (out_d + rows_wg - 1u) / rows_wg, gy, 1);
        };
        auto emit_hc = [&](VkDescriptorSet ds, uint32_t op, uint32_t extra0, uint32_t extra1, float sc, uint32_t gx, uint32_t gy = 1u) {
            HcPlePushHost hp {op, batch_m, hc, h, hc_lr, extra0, extra1, sc};
            fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_hc_ple_);
            fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &ds, 0, nullptr);
            fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(hp), &hp);
            fn_.cmd_dispatch(cmd_buf_, gx, gy, 1);
        };
        auto emit_hc_mix = [&](VkDescriptorSet d_norm, VkDescriptorSet d_down, VkDescriptorSet d_split,
                               VkDescriptorSet d_inj, VkDescriptorSet d_up, VkDescriptorSet d_col,
                               bool merged, bool want_inj, TensorType t_down, TensorType t_inj, TensorType t_up) {
            emit_hc(d_norm, 1u, 0u, 0u, gd_.rms_eps, hc, batch_m);
            emit_bar();
            if (merged) {
                emit_lin(d_down, t_down, batch_m, hc_lr + hc, hc_dim, 0u);
                emit_bar();
                const uint32_t tot = batch_m * (hc_lr + hc);
                emit_hc(d_split, 2u, want_inj ? 1u : 0u, 0u, inv_hc, (tot + 127u) / 128u);
            } else {
                emit_lin(d_down, t_down, batch_m, hc_lr, hc_dim, 0u);
                if (want_inj && d_inj != VK_NULL_HANDLE) {
                    emit_lin(d_inj, t_inj, batch_m, hc, hc_dim, 0u);
                }
                emit_bar();
                emit_hc(d_split, 5u, 0u, 0u, inv_hc, (batch_m * hc_lr + 127u) / 128u);
            }
            emit_bar();
            emit_lin(d_up, t_up, batch_m, hc_dim, hc_lr, 0u);
            emit_bar();
            emit_hc(d_col, 3u, 0u, 0u, inv_hc, (batch_m * h + 127u) / 128u);
            emit_bar();
        };
        auto emit_moe = [&](const GraphLayerState& gl) {
            const uint32_t n_exp = gd_.n_experts;
            const uint32_t top_k = gd_.n_experts_used;
            const uint32_t e_ffn = gd_.expert_ffn_dim;
            const uint32_t s_ffn = gd_.shared_ffn_dim;
            emit_lin(gl.ds_moe_router, gl.moe_router.type, batch_m, n_exp, h, 0u);
            emit_bar();
            {
                MoePushHost mp {0u, 0u, 0u, 0u, 0u, batch_m, n_exp, top_k, top_k, 0u, 0u, 0u, gd_.expert_weights_scale};
                fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_moe_routed_);
                fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &gl.ds_moe_topk, 0, nullptr);
                fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(mp), &mp);
                fn_.cmd_dispatch(cmd_buf_, batch_m, 1, 1);
            }
            emit_bar();
            {
                const uint32_t gxe = (e_ffn + 3u) / 4u;
                MoePushHost mg {1u, gl.moe_gate_rel_off, gl.moe_gate_exp_stride, gl.moe_gate_row_stride,
                                static_cast<uint32_t>(gl.moe_gate_type), batch_m, e_ffn, h, top_k, 0u, 0u, 0u, 1.0f};
                fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_moe_routed_);
                fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &gl.ds_moe_gate, 0, nullptr);
                fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(mg), &mg);
                fn_.cmd_dispatch(cmd_buf_, gxe, top_k, batch_m);

                MoePushHost mu {1u, gl.moe_up_rel_off, gl.moe_up_exp_stride, gl.moe_up_row_stride,
                                static_cast<uint32_t>(gl.moe_up_type), batch_m, e_ffn, h, top_k, 0u, 0u,
                                gl.moe_merged_gu ? e_ffn : 0u, 1.0f};
                fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &gl.ds_moe_up, 0, nullptr);
                fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(mu), &mu);
                fn_.cmd_dispatch(cmd_buf_, gxe, top_k, batch_m);
            }
            emit_bar();
            {
                ElemPushHost ep {batch_m * top_k * e_ffn, 0u};
                fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_elem_);
                fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &gl.ds_moe_swiglu, 0, nullptr);
                fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ep), &ep);
                fn_.cmd_dispatch(cmd_buf_, (batch_m * top_k * e_ffn + 127u) / 128u, 1, 1);
            }
            emit_bar();
            {
                MoePushHost md {2u, gl.moe_down_rel_off, gl.moe_down_exp_stride, gl.moe_down_row_stride,
                                static_cast<uint32_t>(gl.moe_down_type), batch_m, h, e_ffn, top_k,
                                g_moe_w_meta_word_off_, 0u, 0u, 1.0f};
                fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_moe_routed_);
                fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &gl.ds_moe_down, 0, nullptr);
                fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(md), &md);
                fn_.cmd_dispatch(cmd_buf_, (h + 3u) / 4u, batch_m, 1);
            }
            emit_bar();
            if (gl.moe_has_shared) {
                if (gl.moe_sh_gate_inp.valid()) emit_lin(gl.ds_moe_sh_ginp, gl.moe_sh_gate_inp.type, batch_m, 1u, h, 0u);
                emit_lin(gl.ds_moe_sh_gate, gl.moe_sh_gate.type, batch_m, s_ffn, h, 0u);
                emit_lin(gl.ds_moe_sh_up,   gl.moe_sh_up.type,   batch_m, s_ffn, h, 0u);
                emit_bar();
                {
                    ElemPushHost ep {batch_m * s_ffn, 0u};
                    fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_elem_);
                    fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &gl.ds_moe_sh_swiglu, 0, nullptr);
                    fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ep), &ep);
                    fn_.cmd_dispatch(cmd_buf_, (batch_m * s_ffn + 127u) / 128u, 1, 1);
                }
                emit_bar();
                emit_lin(gl.ds_moe_sh_down, gl.moe_sh_down.type, batch_m, h, s_ffn, 0u);
                emit_bar();
                emit_hc(gl.ds_moe_sh_add, 8u, gl.moe_sh_gate_inp.valid() ? 1u : 0u, 0u, 1.0f, (batch_m * h + 127u) / 128u);
                emit_bar();
            }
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
            if (use_imrope_chunk) {
                const uint32_t rdims = gd_.rope_dims > 0u ? gd_.rope_dims : gd_.head_dim;
                const uint32_t pairs = batch_m * n_heads_r * (rdims >> 1);
                ImRopePushHost pc {batch_m, n_heads_r, gd_.head_dim, rdims, layer_theta,
                                   pos_4d ? 1u : 0u, rope_base,
                                   gd_.mrope_sections[0], gd_.mrope_sections[1],
                                   gd_.mrope_sections[2], gd_.mrope_sections[3],
                                   gd_.rope_scaling_type, gd_.rope_scaling_factor, gd_.rope_orig_ctx};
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

        const bool is_2zone = (gd_.kv_quant == PRT_KV_QUANT_TURBO3_2ZONE);
        const uint32_t kv_mode = (gd_.kv_quant == PRT_KV_QUANT_K8V3) ? 3u
                               : ((gd_.kv_quant == PRT_KV_QUANT_TURBO3 || is_2zone) ? 2u : (gd_.kv_is_q4 ? 1u : 0u));
        VkPipeline kv_wr_pipe = (kv_mode >= 2u) ? pipe_kv_write_t3_ : (gd_.kv_is_q4 ? pipe_kv_write_q4_ : pipe_kv_write_);
        VkPipeline gqa_pipe   = (pipe_gqa_sg_ != VK_NULL_HANDLE && gd_.head_dim <= 256u) ? pipe_gqa_sg_ : pipe_gqa_;

        bool contiguous_pos = (!use_imrope_chunk && pos_ids != nullptr);
        if (contiguous_pos) {
            for (uint32_t i = 0; i < batch_m; ++i) {
                if (pos_ids[i] != start_pos + i) { contiguous_pos = false; break; }
            }
        }
        const bool can_fuse_rope_kv = (contiguous_pos && kv_mode == 0u && pipe_rope_k_kv_w_ != VK_NULL_HANDLE &&
                                       gd_.head_dim <= 256u && (bph & 1u) == 0u);
        const bool need_lm_head = (out_last_logits != nullptr) || (out_argmax_ids != nullptr);
        const bool can_fuse_add_rms = (pipe_add_rms_sg_ != VK_NULL_HANDLE);
        const bool can_dp4a_m = (g_dp4a_ready_ && batch_m < 3u);
        const bool out_wants_dp4a = (can_dp4a_m && need_lm_head && !out_last_norm && !argmax_all_m &&
                                     !g_out_chunks_.empty() &&
                                     ((gd_.output_weight.type == TensorType::Q4_0 && pipe_q4_0_dp4a_ != VK_NULL_HANDLE) ||
                                      (gd_.output_weight.type == TensorType::Q8_0 && pipe_q8_0_dp4a_ != VK_NULL_HANDLE)));
        if (gd_.is_qwen4) {
            emit_hc(g_ds_hc_init_, 0u, 0u, 0u, 1.0f, (batch_m * hc_dim + 127u) / 128u);
            emit_bar();
        }
        bool norm_ready = false;
        bool norm_q8_ready = false;
        uint32_t cur_donor_hot_floor = pre_hot_floor;
        uint32_t cur_donor_hot_end   = pre_hot_end;

        for (uint32_t l = 0; l < gd_.n_layers; ++l) {
            const auto& gl = graph_layers_[l];
            if (gd_.is_qwen4) {
                if (gl.has_ple && ple_emb_chunk) {
                    emit_lin(gl.ds_ple_k, gl.ple_key.type, batch_m, hc_dim, gd_.ple_dim, 0u);
                    emit_lin(gl.ds_ple_v, gl.ple_value.type, batch_m, h, gd_.ple_dim, 0u);
                    emit_bar();
                    emit_hc(gl.ds_ple_nk, 1u, 0u, 0u, gd_.rms_eps, hc, batch_m);
                    emit_hc(gl.ds_ple_nq, 1u, 0u, 0u, gd_.rms_eps, hc, batch_m);
                    emit_bar();
                    emit_hc(gl.ds_ple_gate, 6u, 0u, 0u, 1.0f / std::sqrt(static_cast<float>(h)), hc, batch_m);
                    emit_bar();
                    emit_hc(gl.ds_ple_nc, 1u, 0u, 0u, gd_.rms_eps, hc, batch_m);
                    emit_add(gl.ds_ple_gv_add, batch_m * hc_dim, batch_m * hc_dim, 1.0f);
                    emit_bar();
                    const uint32_t hist = (gd_.ple_conv_kernel - 1u) * gd_.ple_ngram_size;
                    HcPlePushHost cp {7u, batch_m, hc, h, gd_.ple_conv_kernel, gd_.ple_ngram_size, hist, 1.0f};
                    fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_hc_ple_);
                    fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &gl.ds_ple_conv, 0, nullptr);
                    fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(cp), &cp);
                    fn_.cmd_dispatch(cmd_buf_, (hc_dim + 127u) / 128u, 1, 1);
                    emit_bar();
                }
                emit_hc_mix(gl.ds_hc_a_norm, gl.ds_hc_a_down, gl.ds_hc_a_split, gl.ds_hc_a_inj, gl.ds_hc_a_up, gl.ds_hc_a_col,
                            gl.hc_attn_merged, true, gl.hc_attn_down.type, gl.hc_attn_inj.type, gl.hc_attn_up.type);
            }
            const bool layer_dp4a_qkv = (!gd_.is_qwen4 && !gl.is_recurrent && can_dp4a_m && gl.use_dp4a_qkv);
            if (!gd_.is_qwen4 && !norm_ready && !norm_q8_ready) {
                if (layer_dp4a_qkv) {
                    emit_rms_q8(gl.ds_attn_norm_q8, batch_m, h);
                    norm_q8_ready = true;
                } else {
                    emit_rms(gl.ds_attn_norm, batch_m, h);
                    norm_ready = true;
                }
                emit_bar();
            }

            if (use_q35_ops && gl.is_recurrent) {
                norm_ready = false;
                norm_q8_ready = false;
                const uint32_t Hk = gd_.ssm_n_k_heads;
                const uint32_t Hv = gd_.ssm_n_v_heads;
                const uint32_t Sk = gd_.ssm_head_k_dim;
                const uint32_t Sv = gd_.ssm_head_v_dim;
                const uint32_t conv_ch = 2u * Hk * Sk + Hv * Sv;
                const uint32_t val_dim = Hv * Sv;

                if (gl.q35_merged_qkvz) {
                    emit_lin(gl.ds_q35_qkv, gl.ssm_qkv_gate.type, batch_m, conv_ch + val_dim, h, 0u);
                } else {
                    emit_lin(gl.ds_q35_qkv, gl.ssm_qkv.type, batch_m, conv_ch, h, 0u);
                    emit_lin(gl.ds_q35_z,   gl.ssm_z.type,   batch_m, val_dim, h, 0u);
                }
                if (gl.q35_merged_ba) {
                    emit_lin(gl.ds_q35_beta, gl.ssm_beta_alpha.type, batch_m, 2u * Hv, h, 0u);
                } else {
                    emit_lin(gl.ds_q35_beta,  gl.ssm_beta.type,  batch_m, Hv, h, 0u);
                    emit_lin(gl.ds_q35_alpha, gl.ssm_alpha.type, batch_m, Hv, h, 0u);
                }
                emit_bar();

                {
                    Q35ConvL2PushHost cl2 {
                        batch_m, conv_ch, gd_.ssm_conv_kernel, Hk, Hv, Sk, Sv,
                        gl.q35_merged_qkvz ? (conv_ch + val_dim) : conv_ch, gd_.rms_eps
                    };
                    fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_q35_convl2_);
                    fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &gl.ds_q35_convl2, 0, nullptr);
                    fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(cl2), &cl2);
                    fn_.cmd_dispatch(cmd_buf_, 2u * Hk + Hv, 1, 1);
                }
                emit_bar();

                {
                    const uint32_t alpha_w_off = gl.q35_merged_ba
                        ? Hv
                        : static_cast<uint32_t>((g_alpha_off_ - g_beta_off_) >> 2);
                    const uint32_t core_w_off  = static_cast<uint32_t>((g_q35_core_off_ - g_beta_off_) >> 2);
                    Q35DeltaPushHost dp {
                        batch_m, conv_ch, Hk, Hv, Sk, Sv,
                        gl.q35_merged_ba ? (2u * Hv) : Hv,
                        alpha_w_off, core_w_off,
                        1.0f / std::sqrt(static_cast<float>(Sv))
                    };
                    fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_q35_dmulti_);
                    fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &gl.ds_q35_dmulti, 0, nullptr);
                    fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(dp), &dp);
                    fn_.cmd_dispatch(cmd_buf_, val_dim, 1, 1);
                }
                emit_bar();

                {
                    Q35GatedNormPushHost gnp {
                        batch_m, Hv, Sv,
                        gl.q35_merged_qkvz ? (conv_ch + val_dim) : val_dim,
                        gl.q35_merged_qkvz ? conv_ch : 0u,
                        gd_.is_qwen4 ? 1u : 0u, gd_.rms_eps
                    };
                    fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_q35_gnorm_);
                    fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &gl.ds_q35_gnorm, 0, nullptr);
                    fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(gnp), &gnp);
                    fn_.cmd_dispatch(cmd_buf_, batch_m * Hv, 1, 1);
                }
                emit_bar();

                emit_lin(gl.ds_q35_out, gl.ssm_out.type, batch_m, h, val_dim, 0u);
                emit_bar();
            } else if (gl.is_recurrent) {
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
                const uint32_t wq_out_d = use_q35_ops ? (2u * q_dim) : q_dim;
                if (layer_dp4a_qkv && norm_q8_ready) {
                    emit_lin_dp4a(gl.ds_wq_dp4a, gl.wq.type, batch_m, wq_out_d, h, 0u);
                    emit_lin_dp4a(gl.ds_wk_dp4a, gl.wk.type, batch_m, kv_dim, h, 0u);
                    emit_lin_dp4a(gl.ds_wv_dp4a, gl.wv.type, batch_m, kv_dim, h, 0u);
                } else {
                    emit_lin(gl.ds_wq, gl.wq.type, batch_m, wq_out_d, h, 0u);
                    emit_lin(gl.ds_wk, gl.wk.type, batch_m, kv_dim, h, 0u);
                    emit_lin(gl.ds_wv, gl.wv.type, batch_m, kv_dim, h, 0u);
                }
                norm_ready = false;
                norm_q8_ready = false;
                emit_bar();

                if (gl.bq.valid() || gl.bk.valid() || gl.bv.valid()) {
                    if (gl.bq.valid()) emit_add(gl.ds_bq, batch_m * wq_out_d, wq_out_d, 1.0f);
                    if (gl.bk.valid()) emit_add(gl.ds_bk, batch_m * kv_dim, kv_dim, 1.0f);
                    if (gl.bv.valid()) emit_add(gl.ds_bv, batch_m * kv_dim, kv_dim, 1.0f);
                    emit_bar();
                }
                if (use_q35_ops) {
                    MulSigInterleavedPushHost mp0 {batch_m, gd_.n_heads, gd_.head_dim, 0u};
                    fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_mul_sig_ig_);
                    fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &gl.ds_q35_deint_q, 0, nullptr);
                    fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(mp0), &mp0);
                    fn_.cmd_dispatch(cmd_buf_, (batch_m * q_dim + 63u) / 64u, 1, 1);
                    emit_bar();
                }
                if (gl.q_norm.valid() || gl.k_norm.valid()) {
                    if (gl.q_norm.valid()) emit_rms(gl.ds_q_norm, batch_m * gd_.n_heads, gd_.head_dim);
                    if (gl.k_norm.valid()) emit_rms(gl.ds_k_norm, batch_m * gd_.n_kv_heads, gd_.head_dim);
                    emit_bar();
                }

                const float layer_theta = (gl.rope_theta > 0.0f) ? gl.rope_theta : gd_.rope_theta;
                if (gd_.has_lastkv && gl.lkv_consumer_slot >= 0 && kv_cache_2z) {
                    emit_rope(gl.ds_rope_q, gd_.n_heads, layer_theta);
                    emit_rope(gl.ds_rope_k, gd_.n_kv_heads, layer_theta);
                    emit_bar();

                    LastKvGqaPushHost lkp {
                        batch_m, start_pos, pre_cons_floor, pre_cons_end,
                        kv_cache_2z->lastkv_chunk_size(), kv_cache_2z->lastkv_sink_tokens(),
                        kv_cache_2z->lastkv_ring_capacity(), graph_lkv_pin_cap_,
                        kv_cache_2z->pinned_len(), kv_cache_2z->max_seq_len(),
                        is_2zone ? kv_cache_2z->hot_window_tokens() : 0u,
                        is_2zone ? kv_cache_2z->hot_ring_capacity() : 0u,
                        is_2zone ? kv_cache_2z->pinned_fp16_capacity() : 0u,
                        cur_donor_hot_floor, cur_donor_hot_end,
                        attn_scale
                    };
                    fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_lkv_gqa_);
                    fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &gl.ds_lkv_gqa, 0, nullptr);
                    fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(lkp), &lkp);
                    fn_.cmd_dispatch(cmd_buf_, gd_.n_heads, batch_m, 1);
                    emit_bar();

                    LastKvStorePushHost lsp {
                        batch_m, start_pos, gd_.n_kv_heads, gd_.head_dim,
                        kv_cache_2z->lastkv_sink_tokens(), kv_cache_2z->lastkv_ring_capacity(),
                        graph_lkv_pin_cap_, kv_cache_2z->max_seq_len()
                    };
                    fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_lkv_store_);
                    fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &gl.ds_lkv_store, 0, nullptr);
                    fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(lsp), &lsp);
                    fn_.cmd_dispatch(cmd_buf_, gd_.n_kv_heads, batch_m, 1);
                    emit_bar();
                } else {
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

                        if (is_2zone && kv_cache_2z) {
                            const uint32_t p_first = start_pos >> 4;
                            const uint32_t p_last  = (start_pos + batch_m - 1u) >> 4;
                            const uint32_t n_pages = p_last - p_first + 1u;
                            TwoZoneWritePushHost tw0 {
                                0u, batch_m, start_pos, gd_.n_kv_heads, gd_.head_dim,
                                kv_cache_2z->hot_ring_capacity(), kv_cache_2z->pinned_fp16_capacity(),
                                p_first, n_pages, 0u
                            };
                            fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_kv_2zone_quest_);
                            fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &gl.ds_2zone_store, 0, nullptr);
                            fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(tw0), &tw0);
                            fn_.cmd_dispatch(cmd_buf_, gd_.n_kv_heads, batch_m, 1);

                            TwoZoneWritePushHost tw1 = tw0;
                            tw1.mode = 1u;
                            fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &gl.ds_quest_upd, 0, nullptr);
                            fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(tw1), &tw1);
                            fn_.cmd_dispatch(cmd_buf_, n_pages, gd_.n_kv_heads, 1);
                            emit_bar();
                            cur_donor_hot_floor = kv_cache_2z->hot_valid_floor();
                            cur_donor_hot_end   = kv_cache_2z->hot_max_written_end();
                        }
                    }

                    bool did_qsa = false;
                    if (gl.has_qsa && !is_2zone) {
                        const uint32_t kp = gd_.indexer_kpool;
                        const uint32_t ih = gd_.indexer_n_head;
                        const uint32_t id = gd_.indexer_head_size;
                        const uint32_t rdims = gd_.rope_dims > 0u ? gd_.rope_dims : gd_.head_dim;
                        const int32_t rdelta = static_cast<int32_t>(rope_base) - static_cast<int32_t>(start_pos);
                        emit_lin(gl.ds_qsa_kproj, gl.idx_k_proj.type, batch_m, id, h, 0u);
                        emit_bar();
                        {
                            QsaPushHost qp0 {0u, batch_m, start_pos, ih, id, rdims, 0u, 0u, 0u, layer_theta, gd_.rms_eps, gd_.rope_scaling_type, gd_.rope_scaling_factor, gd_.rope_orig_ctx};
                            fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_qsa_);
                            fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &gl.ds_qsa_kstore, 0, nullptr);
                            fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(qp0), &qp0);
                            fn_.cmd_dispatch(cmd_buf_, (batch_m * id + 127u) / 128u, 1, 1);
                        }
                        emit_bar();
                        const uint32_t pf = start_pos / kp;
                        const uint32_t pe = (start_pos + batch_m) / kp;
                        if (pe > pf) {
                            QsaPushHost qp1 {1u, batch_m, pf, kp, id, rdims, static_cast<uint32_t>(rdelta), 0u, 0u, layer_theta, gd_.rms_eps, gd_.rope_scaling_type, gd_.rope_scaling_factor, gd_.rope_orig_ctx};
                            fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_qsa_);
                            fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &gl.ds_qsa_kpool, 0, nullptr);
                            fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(qp1), &qp1);
                            fn_.cmd_dispatch(cmd_buf_, pe - pf, 1, 1);
                            emit_bar();
                        }
                        if (pe > graph_qsa_top_pools_) {
                            emit_lin(gl.ds_qsa_qproj, gl.idx_q_proj.type, batch_m, ih * id, h, 0u);
                            emit_bar();
                            {
                                QsaPushHost qp2 {2u, batch_m, rope_base, ih, id, rdims, 0u, 0u, 0u, layer_theta, gd_.rms_eps, gd_.rope_scaling_type, gd_.rope_scaling_factor, gd_.rope_orig_ctx};
                                fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_qsa_);
                                fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &gl.ds_qsa_qnr, 0, nullptr);
                                fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(qp2), &qp2);
                                fn_.cmd_dispatch(cmd_buf_, ih, batch_m, 1);
                            }
                            emit_bar();
                            {
                                QsaPushHost qp3 {3u, batch_m, start_pos, ih, id, graph_qsa_top_pools_,
                                                 graph_qsa_max_pools_, kp, g_qsa_sel_word_off_,
                                                 1.0f / std::sqrt(static_cast<float>(id)), gd_.rms_eps, 0u, 1.0f, 0u};
                                fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_qsa_);
                                fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &gl.ds_qsa_topk, 0, nullptr);
                                fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(qp3), &qp3);
                                fn_.cmd_dispatch(cmd_buf_, batch_m, 1, 1);
                            }
                            emit_bar();
                            {
                                QsaGqaPushHost qgp {batch_m, start_pos, gd_.n_heads, gd_.n_kv_heads, gd_.head_dim, bph,
                                                    kv_mode, kp, graph_qsa_top_pools_, g_qsa_sel_word_off_,
                                                    static_cast<uint32_t>((g_attn_out_off_ - g_q_off_) >> 2), attn_scale};
                                fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_qsa_gqa_);
                                fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &gl.ds_qsa_gqa, 0, nullptr);
                                fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(qgp), &qgp);
                                fn_.cmd_dispatch(cmd_buf_, gd_.n_heads, batch_m, 1);
                            }
                            did_qsa = true;
                        }
                    }
                    if (!did_qsa && is_2zone && kv_cache_2z) {
                        Gqa2ZonePushHost g2p {
                            batch_m, start_pos, gd_.n_heads, gd_.n_kv_heads, gd_.head_dim,
                            kv_cache_2z->hot_window_tokens(),
                            kv_cache_2z->hot_ring_capacity(),
                            kv_cache_2z->pinned_fp16_capacity(),
                            kv_cache_2z->hot_valid_floor(),
                            kv_cache_2z->hot_max_written_end(),
                            kv_cache_2z->has_quest_bounds() ? kv_cache_2z->quest_far_page_budget() : 0u,
                            static_cast<uint32_t>((g_attn_out_off_ - g_q_off_) >> 2),
                            static_cast<uint32_t>((g_pin_map_off_ - g_q_off_) >> 2),
                            attn_scale
                        };
                        fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_gqa_2zone_);
                        fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &gl.ds_gqa_2zone, 0, nullptr);
                        fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(g2p), &g2p);
                        fn_.cmd_dispatch(cmd_buf_, gd_.n_heads, batch_m, 1);
                    } else if (!did_qsa) {
                        AttnPushHost ap {batch_m, start_pos, gd_.n_heads, gd_.n_kv_heads, gd_.head_dim, bph, attn_scale, kv_mode};
                        fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, gqa_pipe);
                        fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &gl.ds_gqa, 0, nullptr);
                        fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ap), &ap);
                        fn_.cmd_dispatch(cmd_buf_, gd_.n_heads, batch_m, 1);
                    }
                    emit_bar();
                }

                if (use_q35_ops) {
                    MulSigInterleavedPushHost mp1 {batch_m, gd_.n_heads, gd_.head_dim, 1u};
                    fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_mul_sig_ig_);
                    fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &gl.ds_q35_mul_sig, 0, nullptr);
                    fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(mp1), &mp1);
                    fn_.cmd_dispatch(cmd_buf_, (batch_m * q_dim + 63u) / 64u, 1, 1);
                    emit_bar();
                }

                emit_lin(gl.ds_wo, gl.wo.type, batch_m, h, q_dim, 0u);
                emit_bar();
            }

            if (gd_.is_qwen4) {
                emit_hc(gl.ds_hc_a_comb, 4u, hc, 0u, 1.0f, (batch_m * hc_dim + 127u) / 128u);
                emit_bar();
                emit_hc_mix(gl.ds_hc_f_norm, gl.ds_hc_f_down, gl.ds_hc_f_split, gl.ds_hc_f_inj, gl.ds_hc_f_up, gl.ds_hc_f_col,
                            gl.hc_ffn_merged, true, gl.hc_ffn_down.type, gl.hc_ffn_inj.type, gl.hc_ffn_up.type);
                if (gl.has_moe) {
                    emit_moe(gl);
                } else {
                    const uint32_t d_ffn = (gd_.ffn_dim > 0u) ? gd_.ffn_dim : ffn;
                    emit_lin(gl.ds_w_gate, gl.w_gate.type, batch_m, d_ffn, h, 0u);
                    emit_lin(gl.ds_w_up, gl.w_up.type, batch_m, d_ffn, h, 0u);
                    emit_bar();
                    ElemPushHost ep {batch_m * d_ffn, gd_.ffn_gelu ? 3u : 0u};
                    fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_elem_);
                    fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &gl.ds_swiglu, 0, nullptr);
                    fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ep), &ep);
                    fn_.cmd_dispatch(cmd_buf_, (batch_m * d_ffn + 127u) / 128u, 1, 1);
                    emit_bar();
                    emit_lin(gl.ds_w_down, gl.w_down.type, batch_m, h, d_ffn, 0u);
                    emit_bar();
                }
                emit_hc(gl.ds_hc_f_comb, 4u, hc, 0u, 1.0f, (batch_m * hc_dim + 127u) / 128u);
                emit_bar();
                norm_ready = false;
                norm_q8_ready = false;
                continue;
            }

            if (gl.post_attn_norm.valid()) {
                emit_rms(gl.ds_post_attn_norm, batch_m, h);
                emit_bar();
            }

            if (gl.has_moe) {
                if (can_fuse_add_rms) {
                    emit_add_rms(gl.ds_res1_rms2, batch_m, h, gd_.scale_depth_factor);
                    emit_bar();
                } else {
                    emit_add(gl.ds_res1, batch_m * h, batch_m * h, gd_.scale_depth_factor);
                    emit_bar();
                    emit_rms(gl.ds_ffn_norm, batch_m, h);
                    emit_bar();
                }
                emit_moe(gl);
            } else {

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
            } // !gl.has_moe

            if (gl.post_ffn_norm.valid()) {
                emit_rms(gl.ds_post_ffn_norm, batch_m, h);
                emit_bar();
            }

            const bool layer_has_ds = (l < active_ds_layers && gl.ds_deepstack != VK_NULL_HANDLE);
            const bool need_next_norm = (l + 1u < gd_.n_layers) || (out_last_norm != nullptr) || need_lm_head;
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
                if ((l + 1u < gd_.n_layers) || (need_lm_head && !out_last_norm)) {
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

        const uint32_t am_n_groups = std::clamp<uint32_t>((gd_.vocab_size + 255u) / 256u, 1u, 256u);
        auto emit_argmax_2stage = [&](uint32_t m_rows, uint32_t out_slot) {
            emit_bar();
            ArgmaxPushHost ap0 { 0u, gd_.vocab_size, am_n_groups, out_slot, gd_.logit_scale, gd_.final_logit_softcap };
            fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_argmax_);
            fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &g_ds_argmax_, 0, nullptr);
            fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ap0), &ap0);
            fn_.cmd_dispatch(cmd_buf_, am_n_groups, m_rows, 1);
            emit_bar();
            ArgmaxPushHost ap1 { 1u, am_n_groups, am_n_groups, out_slot, gd_.logit_scale, gd_.final_logit_softcap };
            fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_argmax_);
            fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &g_ds_argmax_, 0, nullptr);
            fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ap1), &ap1);
            fn_.cmd_dispatch(cmd_buf_, 1, m_rows, 1);
        };

        auto emit_head_norm = [&]() {
            if (gd_.is_qwen4) {
                emit_hc_mix(g_ds_hc_h_norm_, g_ds_hc_h_down_, g_ds_hc_h_silu_, VK_NULL_HANDLE, g_ds_hc_h_up_, g_ds_hc_h_col_,
                            false, false, g_hc_head_down_.type, TensorType::F32, g_hc_head_up_.type);
            } else {
                emit_rms(g_ds_out_norm_, batch_m, h);
            }
        };
        if (out_last_norm) {
            if (!norm_ready) emit_head_norm();
        } else if (out_argmax_ids) {
            if (argmax_all_m && batch_m > 1u) {
                if (!norm_ready) {
                    emit_head_norm();
                    if (!gd_.is_qwen4) emit_bar();
                }
                if (g_out_chunks_.size() == 1u && batch_m <= graph_logit_rows_cap_) {
                    const auto& ch = g_out_chunks_[0];
                    emit_lin(ch.ds, ch.slice.type, batch_m, ch.row_count, h, 0u, 0u);
                    emit_argmax_2stage(batch_m, 0u);
                } else {
                    for (uint32_t mi = 0; mi < batch_m; ++mi) {
                        if (mi > 0u) emit_bar();
                        for (const auto& ch : g_out_chunks_) {
                            emit_lin(ch.ds, ch.slice.type, 1u, ch.row_count, h, mi * h, ch.row_start);
                        }
                        emit_argmax_2stage(1u, mi);
                    }
                }
            } else {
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
                        emit_head_norm();
                        if (!gd_.is_qwen4) emit_bar();
                    }
                    for (const auto& ch : g_out_chunks_) {
                        emit_lin(ch.ds, ch.slice.type, 1u, ch.row_count, h, (batch_m - 1u) * h, ch.row_start);
                    }
                }
                emit_argmax_2stage(1u, 0u);
            }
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
                    emit_head_norm();
                    if (!gd_.is_qwen4) emit_bar();
                }
                for (const auto& ch : g_out_chunks_) {
                    emit_lin(ch.ds, ch.slice.type, 1u, ch.row_count, h, (batch_m - 1u) * h, ch.row_start);
                }
            }
        }

        if (out_last_norm || need_lm_head) {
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
        } else if (out_argmax_ids) {
            const uint32_t n_am = (argmax_all_m && batch_m > 1u) ? batch_m : 1u;
            const VkDeviceSize am_bytes = static_cast<VkDeviceSize>(n_am) * sizeof(uint32_t);
            invalidate_buffer(graph_act_buf_, g_am_out_off_, am_bytes);
            std::memcpy(out_argmax_ids, act_base + g_am_out_off_, static_cast<size_t>(am_bytes));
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

