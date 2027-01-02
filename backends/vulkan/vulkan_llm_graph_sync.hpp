// Internal `VulkanDynamicBackend` KV sync/upload, pipeline dispatch & buffer helpers.
    void invalidate_llm_graph(const void* session_tag) noexcept override {
        std::lock_guard<std::mutex> lk(gpu_mu_);
        if (graph_kv_owner_ == session_tag) {
            graph_kv_owner_ = nullptr;
            graph_host_kv_dirty_ = false;
        }
    }

    bool has_active_llm_graph_session(const void* session_tag) const noexcept override {
        std::lock_guard<std::mutex> lk(gpu_mu_);
        return graph_ready_ && graph_kv_owner_ == session_tag;
    }

    void notify_host_kv_mutated(const QuantizedKVCache* kv_cache) noexcept override {
        std::lock_guard<std::mutex> lk(gpu_mu_);
        if (graph_ready_ && graph_kv_owner_ == kv_cache) {
            graph_host_kv_dirty_ = true;
        }
    }

    void sync_llm_graph_to_host_kv(QuantizedKVCache* kv_cache) noexcept override {
        if (!kv_cache) return;
        std::lock_guard<std::mutex> lk(gpu_mu_);
        if (!graph_ready_ || graph_kv_owner_ != kv_cache) return;

        const uint32_t cur_len = std::min(kv_cache->current_len(), graph_max_seq_);
        const size_t k_row_b = kv_cache->raw_kv_token_row_bytes();
        const size_t v_row_b = kv_cache->raw_v_token_row_bytes();
        const size_t k_st    = kv_cache->raw_kv_layer_stride_bytes();
        const size_t v_st    = kv_cache->raw_v_layer_stride_bytes();
        const uint32_t n_att = std::min(kv_cache->num_layers(), graph_n_attn_layers_);
        GpuBuffer& eff_v_buf = gd_.has_lastkv ? graph_kv_k_buf_ : graph_kv_v_buf_;
        const VkDeviceSize eff_v_base = gd_.has_lastkv ? g_lkv_donor_v_off_ : 0;
        if (cur_len > 0 && graph_kv_k_buf_.mapped && eff_v_buf.mapped) {
            for (uint32_t s = 0; s < n_att; ++s) {
                const VkDeviceSize ko = graph_kv_k_layer_bytes_ * s;
                const VkDeviceSize vo = eff_v_base + graph_kv_v_layer_bytes_ * s;
                const size_t kb = static_cast<size_t>(cur_len) * k_row_b;
                const size_t vb = static_cast<size_t>(cur_len) * v_row_b;
                invalidate_buffer(graph_kv_k_buf_, ko, kb);
                invalidate_buffer(eff_v_buf, vo, vb);
                std::memcpy(kv_cache->raw_kv_mmap_base() + static_cast<size_t>(s) * k_st,
                            static_cast<const uint8_t*>(graph_kv_k_buf_.mapped) + ko, kb);
                std::memcpy(kv_cache->raw_v_mmap_base() + static_cast<size_t>(s) * v_st,
                            static_cast<const uint8_t*>(eff_v_buf.mapped) + vo, vb);
            }
        }
        if ((gd_.hybrid_lfm2 || gd_.hybrid_qwen35 || gd_.is_qwen4) && graph_sc_state_buf_.mapped && kv_cache->recurrent_data() && graph_sc_total_bytes_ > 0) {
            invalidate_buffer(graph_sc_state_buf_, 0, graph_sc_total_bytes_);
            const uint32_t n_rec = std::min(kv_cache->num_recurrent_layers(), graph_n_rec_layers_);
            if (gd_.hybrid_qwen35 || gd_.is_qwen4) {
                const VkDeviceSize rec_l_b = graph_q35_conv_bytes_ + graph_q35_ssm_bytes_;
                const size_t conv_b = kv_cache->recurrent_conv_elems() * sizeof(float);
                const size_t ssm_b  = (kv_cache->recurrent_layer_stride() - kv_cache->recurrent_conv_elems()) * sizeof(float);
                for (uint32_t r = 0; r < n_rec; ++r) {
                    const auto* src_r = static_cast<const uint8_t*>(graph_sc_state_buf_.mapped) + rec_l_b * r;
                    std::memcpy(kv_cache->conv_state(r), src_r, conv_b);
                    std::memcpy(kv_cache->ssm_state(r),  src_r + graph_q35_conv_bytes_, ssm_b);
                }
            } else {
                const VkDeviceSize sc_l_b = aup_align(static_cast<VkDeviceSize>(
                    std::max(1u, gd_.ssm_conv_kernel - 1u)) * gd_.hidden_dim * sizeof(float));
                const size_t conv_b = kv_cache->recurrent_conv_elems() * sizeof(float);
                for (uint32_t r = 0; r < n_rec; ++r) {
                    std::memcpy(kv_cache->conv_state(r),
                                static_cast<const uint8_t*>(graph_sc_state_buf_.mapped) + sc_l_b * r, conv_b);
                }
            }
        }
        GpuBuffer& eff_2z_buf = gd_.has_lastkv ? graph_kv_k_buf_ : graph_2zone_buf_;
        const VkDeviceSize eff_2z_base = gd_.has_lastkv ? g_lkv_donor_z1_off_ : 0;
        if (gd_.kv_quant == PRT_KV_QUANT_TURBO3_2ZONE && eff_2z_buf.mapped && kv_cache->has_hot_ring()) {
            const size_t row_f16_b = static_cast<size_t>(gd_.n_kv_heads) * gd_.head_dim * sizeof(uint16_t);
            const size_t hot_b     = static_cast<size_t>(kv_cache->hot_ring_capacity()) * row_f16_b;
            const size_t pin_b     = static_cast<size_t>(kv_cache->pinned_fp16_capacity()) * row_f16_b;
            const uint32_t q_pages = (cur_len + 15u) >> 4;
            const size_t quest_b   = static_cast<size_t>(q_pages) * 2ULL * row_f16_b;
            for (uint32_t s = 0; s < n_att; ++s) {
                const VkDeviceSize zo = eff_2z_base + graph_zone2_layer_bytes_ * s;
                invalidate_buffer(eff_2z_buf, zo, 2ULL * (hot_b + pin_b) + quest_b);
                const auto* zb = static_cast<const uint8_t*>(eff_2z_buf.mapped) + zo;
                std::memcpy(kv_cache->raw_hot_k_ring_layer(s), zb, hot_b);
                std::memcpy(kv_cache->raw_hot_v_ring_layer(s), zb + hot_b, hot_b);
                if (pin_b > 0) {
                    std::memcpy(kv_cache->raw_pin_k_layer(s), zb + 2ULL * hot_b, pin_b);
                    std::memcpy(kv_cache->raw_pin_v_layer(s), zb + 2ULL * hot_b + pin_b, pin_b);
                }
                if (quest_b > 0 && kv_cache->has_quest_bounds()) {
                    std::memcpy(kv_cache->raw_quest_mmap_base() + static_cast<size_t>(s) * kv_cache->raw_quest_layer_stride_bytes(),
                                zb + 2ULL * (hot_b + pin_b), quest_b);
                }
            }
        }
        if (gd_.has_lastkv && graph_lkv_cons_buf_.mapped && kv_cache->is_lastkv_mode() && graph_lkv_num_consumers_ > 0u) {
            const size_t row_f16_b = static_cast<size_t>(gd_.n_kv_heads) * gd_.head_dim * sizeof(uint16_t);
            const size_t sink_b    = static_cast<size_t>(graph_lkv_sink_cap_) * row_f16_b;
            const size_t ring_b    = static_cast<size_t>(graph_lkv_ring_cap_) * row_f16_b;
            const size_t pin_st_b  = static_cast<size_t>(graph_lkv_pin_cap_)  * row_f16_b;
            const size_t pin_cp_b  = static_cast<size_t>(std::min(kv_cache->lastkv_pin_capacity(), graph_lkv_pin_cap_)) * row_f16_b;
            const uint32_t n_cons  = std::min(kv_cache->lastkv_num_consumers(), graph_lkv_num_consumers_);
            for (uint32_t c = 0; c < n_cons; ++c) {
                const VkDeviceSize co = graph_lkv_cons_layer_bytes_ * c;
                invalidate_buffer(graph_lkv_cons_buf_, co, graph_lkv_cons_layer_bytes_);
                const auto* cb = static_cast<const uint8_t*>(graph_lkv_cons_buf_.mapped) + co;
                if (sink_b > 0) {
                    std::memcpy(kv_cache->raw_cons_k_sink(c), cb, sink_b);
                    std::memcpy(kv_cache->raw_cons_v_sink(c), cb + sink_b, sink_b);
                }
                if (ring_b > 0) {
                    std::memcpy(kv_cache->raw_cons_k_ring(c), cb + 2ULL * sink_b, ring_b);
                    std::memcpy(kv_cache->raw_cons_v_ring(c), cb + 2ULL * sink_b + ring_b, ring_b);
                }
                if (pin_cp_b > 0) {
                    std::memcpy(kv_cache->raw_cons_k_pin(c), cb + 2ULL * (sink_b + ring_b), pin_cp_b);
                    std::memcpy(kv_cache->raw_cons_v_pin(c), cb + 2ULL * (sink_b + ring_b) + pin_st_b, pin_cp_b);
                }
            }
        }
        if (gd_.is_qwen4 && graph_ple_state_buf_.mapped && kv_cache->ple_conv_state() && graph_ple_state_bytes_ > 0) {
            const size_t cp_b = std::min<size_t>(kv_cache->ple_conv_floats() * sizeof(float), static_cast<size_t>(graph_ple_state_bytes_));
            invalidate_buffer(graph_ple_state_buf_, 0, cp_b);
            std::memcpy(kv_cache->ple_conv_state(), graph_ple_state_buf_.mapped, cp_b);
        }
        if (gd_.is_qwen4 && kv_cache->raw_qsa_mmap_base() && graph_qsa_raw_buf_.mapped && graph_qsa_pool_buf_.mapped) {
            const uint32_t n_qsa = std::min(kv_cache->qsa_num_layers(), graph_n_attn_layers_);
            const size_t raw_b = 512ULL * gd_.indexer_head_size * sizeof(float);
            const size_t pool_b = static_cast<size_t>(cur_len / std::max(1u, gd_.indexer_kpool)) * gd_.indexer_head_size * sizeof(uint16_t);
            for (uint32_t s = 0; s < n_qsa; ++s) {
                invalidate_buffer(graph_qsa_raw_buf_, graph_qsa_raw_layer_bytes_ * s, raw_b);
                std::memcpy(kv_cache->qsa_k_raw(s, 0), static_cast<const uint8_t*>(graph_qsa_raw_buf_.mapped) + graph_qsa_raw_layer_bytes_ * s, raw_b);
                if (pool_b > 0) {
                    invalidate_buffer(graph_qsa_pool_buf_, graph_qsa_pool_layer_bytes_ * s, pool_b);
                    std::memcpy(kv_cache->qsa_k_pool_f16(s, 0), static_cast<const uint8_t*>(graph_qsa_pool_buf_.mapped) + graph_qsa_pool_layer_bytes_ * s, pool_b);
                }
            }
        }
    }

    VkDeviceSize aup_align(VkDeviceSize n) const noexcept {
        const VkDeviceSize align = std::max<VkDeviceSize>(min_storage_align_, 64);
        return (n + align - 1u) & ~(align - 1u);
    }

    void upload_host_kv_to_gpu_locked(const QuantizedKVCache& kv, uint32_t upto_len) noexcept {
        const uint32_t copy_len = std::min({upto_len, kv.current_len(), graph_max_seq_});
        const size_t k_row_b = kv.raw_kv_token_row_bytes();
        const size_t v_row_b = kv.raw_v_token_row_bytes();
        const size_t k_st    = kv.raw_kv_layer_stride_bytes();
        const size_t v_st    = kv.raw_v_layer_stride_bytes();
        const uint32_t n_att = std::min(kv.num_layers(), graph_n_attn_layers_);
        GpuBuffer& up_v_buf = gd_.has_lastkv ? graph_kv_k_buf_ : graph_kv_v_buf_;
        const VkDeviceSize up_v_base = gd_.has_lastkv ? g_lkv_donor_v_off_ : 0;
        if (copy_len > 0 && graph_kv_k_buf_.mapped && up_v_buf.mapped) {
            for (uint32_t s = 0; s < n_att; ++s) {
                const VkDeviceSize ko = graph_kv_k_layer_bytes_ * s;
                const VkDeviceSize vo = up_v_base + graph_kv_v_layer_bytes_ * s;
                const size_t kb = static_cast<size_t>(copy_len) * k_row_b;
                const size_t vb = static_cast<size_t>(copy_len) * v_row_b;
                std::memcpy(static_cast<uint8_t*>(graph_kv_k_buf_.mapped) + ko,
                            kv.raw_kv_mmap_base() + static_cast<size_t>(s) * k_st, kb);
                std::memcpy(static_cast<uint8_t*>(up_v_buf.mapped) + vo,
                            kv.raw_v_mmap_base() + static_cast<size_t>(s) * v_st, vb);
                flush_buffer(graph_kv_k_buf_, ko, kb);
                flush_buffer(up_v_buf, vo, vb);
            }
        }
        if ((gd_.hybrid_lfm2 || gd_.hybrid_qwen35 || gd_.is_qwen4) && graph_sc_state_buf_.mapped && kv.recurrent_data() && graph_sc_total_bytes_ > 0) {
            const uint32_t n_rec = std::min(kv.num_recurrent_layers(), graph_n_rec_layers_);
            if (gd_.hybrid_qwen35 || gd_.is_qwen4) {
                const VkDeviceSize rec_l_b = graph_q35_conv_bytes_ + graph_q35_ssm_bytes_;
                const size_t conv_b = kv.recurrent_conv_elems() * sizeof(float);
                const size_t ssm_b  = (kv.recurrent_layer_stride() - kv.recurrent_conv_elems()) * sizeof(float);
                for (uint32_t r = 0; r < n_rec; ++r) {
                    auto* dst_r = static_cast<uint8_t*>(graph_sc_state_buf_.mapped) + rec_l_b * r;
                    const float* src_c = kv.recurrent_data() + static_cast<size_t>(r) * kv.recurrent_layer_stride();
                    std::memcpy(dst_r,                         src_c, conv_b);
                    std::memcpy(dst_r + graph_q35_conv_bytes_, src_c + kv.recurrent_conv_elems(), ssm_b);
                }
            } else {
                const VkDeviceSize sc_l_b = aup_align(static_cast<VkDeviceSize>(
                    std::max(1u, gd_.ssm_conv_kernel - 1u)) * gd_.hidden_dim * sizeof(float));
                const size_t conv_b = kv.recurrent_conv_elems() * sizeof(float);
                for (uint32_t r = 0; r < n_rec; ++r) {
                    std::memcpy(static_cast<uint8_t*>(graph_sc_state_buf_.mapped) + sc_l_b * r,
                                kv.recurrent_data() + static_cast<size_t>(r) * kv.recurrent_layer_stride(), conv_b);
                }
            }
            flush_buffer(graph_sc_state_buf_, 0, graph_sc_total_bytes_);
        }
        GpuBuffer& up_2z_buf = gd_.has_lastkv ? graph_kv_k_buf_ : graph_2zone_buf_;
        const VkDeviceSize up_2z_base = gd_.has_lastkv ? g_lkv_donor_z1_off_ : 0;
        if (gd_.kv_quant == PRT_KV_QUANT_TURBO3_2ZONE && up_2z_buf.mapped && kv.has_hot_ring()) {
            const size_t row_f16_b = static_cast<size_t>(gd_.n_kv_heads) * gd_.head_dim * sizeof(uint16_t);
            const size_t hot_b     = static_cast<size_t>(kv.hot_ring_capacity()) * row_f16_b;
            const size_t pin_b     = static_cast<size_t>(kv.pinned_fp16_capacity()) * row_f16_b;
            const uint32_t q_pages = (copy_len + 15u) >> 4;
            const size_t quest_b   = static_cast<size_t>(q_pages) * 2ULL * row_f16_b;
            for (uint32_t s = 0; s < n_att; ++s) {
                const VkDeviceSize zo = up_2z_base + graph_zone2_layer_bytes_ * s;
                auto* zb = static_cast<uint8_t*>(up_2z_buf.mapped) + zo;
                std::memcpy(zb, kv.raw_hot_k_ring_layer(s), hot_b);
                std::memcpy(zb + hot_b, kv.raw_hot_v_ring_layer(s), hot_b);
                if (pin_b > 0) {
                    std::memcpy(zb + 2ULL * hot_b, kv.raw_pin_k_layer(s), pin_b);
                    std::memcpy(zb + 2ULL * hot_b + pin_b, kv.raw_pin_v_layer(s), pin_b);
                }
                if (quest_b > 0 && kv.has_quest_bounds()) {
                    std::memcpy(zb + 2ULL * (hot_b + pin_b),
                                kv.raw_quest_mmap_base() + static_cast<size_t>(s) * kv.raw_quest_layer_stride_bytes(), quest_b);
                }
                flush_buffer(up_2z_buf, zo, 2ULL * (hot_b + pin_b) + quest_b);
            }
            if (graph_act_buf_.mapped && kv.raw_pos_to_pin()) {
                const VkDeviceSize pmap_b = static_cast<VkDeviceSize>(
                    std::min<uint32_t>(graph_max_seq_, kv.max_seq_len())) * sizeof(int16_t);
                std::memcpy(static_cast<uint8_t*>(graph_act_buf_.mapped) + g_pin_map_off_,
                            kv.raw_pos_to_pin(), static_cast<size_t>(pmap_b));
                flush_buffer(graph_act_buf_, g_pin_map_off_, pmap_b);
            }
        }
        if (gd_.has_lastkv && graph_lkv_cons_buf_.mapped && kv.is_lastkv_mode() && graph_lkv_num_consumers_ > 0u) {
            const size_t row_f16_b = static_cast<size_t>(gd_.n_kv_heads) * gd_.head_dim * sizeof(uint16_t);
            const size_t sink_b    = static_cast<size_t>(graph_lkv_sink_cap_) * row_f16_b;
            const size_t ring_b    = static_cast<size_t>(graph_lkv_ring_cap_) * row_f16_b;
            const size_t pin_st_b  = static_cast<size_t>(graph_lkv_pin_cap_)  * row_f16_b;
            const size_t pin_cp_b  = static_cast<size_t>(std::min(kv.lastkv_pin_capacity(), graph_lkv_pin_cap_)) * row_f16_b;
            const uint32_t n_cons  = std::min(kv.lastkv_num_consumers(), graph_lkv_num_consumers_);
            for (uint32_t c = 0; c < n_cons; ++c) {
                const VkDeviceSize co = graph_lkv_cons_layer_bytes_ * c;
                auto* cb = static_cast<uint8_t*>(graph_lkv_cons_buf_.mapped) + co;
                if (sink_b > 0) {
                    std::memcpy(cb,          kv.raw_cons_k_sink(c), sink_b);
                    std::memcpy(cb + sink_b, kv.raw_cons_v_sink(c), sink_b);
                }
                if (ring_b > 0) {
                    std::memcpy(cb + 2ULL * sink_b,          kv.raw_cons_k_ring(c), ring_b);
                    std::memcpy(cb + 2ULL * sink_b + ring_b, kv.raw_cons_v_ring(c), ring_b);
                }
                if (pin_cp_b > 0) {
                    std::memcpy(cb + 2ULL * (sink_b + ring_b),            kv.raw_cons_k_pin(c), pin_cp_b);
                    std::memcpy(cb + 2ULL * (sink_b + ring_b) + pin_st_b, kv.raw_cons_v_pin(c), pin_cp_b);
                }
                flush_buffer(graph_lkv_cons_buf_, co, graph_lkv_cons_layer_bytes_);
            }
            if (graph_act_buf_.mapped && kv.raw_cons_pos_to_pin()) {
                const VkDeviceSize cmap_b = static_cast<VkDeviceSize>(
                    std::min<uint32_t>(graph_max_seq_, kv.max_seq_len())) * sizeof(int16_t);
                std::memcpy(static_cast<uint8_t*>(graph_act_buf_.mapped) + g_cons_pin_map_off_,
                            kv.raw_cons_pos_to_pin(), static_cast<size_t>(cmap_b));
                flush_buffer(graph_act_buf_, g_cons_pin_map_off_, cmap_b);
            }
        }
        if (gd_.is_qwen4 && graph_ple_state_buf_.mapped && kv.ple_conv_state() && graph_ple_state_bytes_ > 0) {
            const size_t cp_b = std::min<size_t>(kv.ple_conv_floats() * sizeof(float), static_cast<size_t>(graph_ple_state_bytes_));
            std::memcpy(graph_ple_state_buf_.mapped, kv.ple_conv_state(), cp_b);
            flush_buffer(graph_ple_state_buf_, 0, cp_b);
        }
        if (gd_.is_qwen4 && kv.raw_qsa_mmap_base() && graph_qsa_raw_buf_.mapped && graph_qsa_pool_buf_.mapped) {
            const uint32_t n_qsa = std::min(kv.qsa_num_layers(), graph_n_attn_layers_);
            const size_t raw_b = 512ULL * gd_.indexer_head_size * sizeof(float);
            const size_t pool_b = static_cast<size_t>(copy_len / std::max(1u, gd_.indexer_kpool)) * gd_.indexer_head_size * sizeof(uint16_t);
            for (uint32_t s = 0; s < n_qsa; ++s) {
                std::memcpy(static_cast<uint8_t*>(graph_qsa_raw_buf_.mapped) + graph_qsa_raw_layer_bytes_ * s, kv.qsa_k_raw(s, 0), raw_b);
                flush_buffer(graph_qsa_raw_buf_, graph_qsa_raw_layer_bytes_ * s, raw_b);
                if (pool_b > 0) {
                    std::memcpy(static_cast<uint8_t*>(graph_qsa_pool_buf_.mapped) + graph_qsa_pool_layer_bytes_ * s, kv.qsa_k_pool_f16(s, 0), pool_b);
                    flush_buffer(graph_qsa_pool_buf_, graph_qsa_pool_layer_bytes_ * s, pool_b);
                }
            }
        }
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
            case TensorType::Q4_0:   return (in_dim % 32u == 0u)  ? pipe_q4_0_        : VK_NULL_HANDLE;
            case TensorType::Q4_1:
            case TensorType::Q5_0:
            case TensorType::Q5_1:   return (in_dim % 32u == 0u)  ? pipe_q_extra_32_  : VK_NULL_HANDLE;
            case TensorType::IQ4_NL: return (in_dim % 32u == 0u)  ? pipe_iq4_nl_      : VK_NULL_HANDLE;
            case TensorType::Q8_0:   return (in_dim % 32u == 0u)  ? pipe_q8_0_        : VK_NULL_HANDLE;
            case TensorType::Q2_K:
            case TensorType::Q3_K:
            case TensorType::Q5_K:
            case TensorType::IQ4_XS: return (in_dim % 256u == 0u) ? pipe_q_extra_256_ : VK_NULL_HANDLE;
            case TensorType::Q4_K:   return (in_dim % 256u == 0u) ? pipe_q4_k_        : VK_NULL_HANDLE;
            case TensorType::Q6_K:   return (in_dim % 256u == 0u) ? pipe_q6_k_        : VK_NULL_HANDLE;
            case TensorType::F16:
            case TensorType::BF16:   return (in_dim > 0u) ? pipe_f16_bf16_gemm_  : VK_NULL_HANDLE;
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
            // Avoid float16_t accumulator overflow on real-world SwiGLU activation outliers (e.g. Qwen3-VL-2B FFN):
            // prefer exact FP32 subgroup Q4_K kernel (`pipe_q4_k_sg_`) over `pipe_q4_k_fp16_`.
            if (pipe_q4_k_sg_ != VK_NULL_HANDLE && aligned_io && (in_dim % 256u) == 0u) {
                out_pipe = pipe_q4_k_sg_;
                out_rows_per_wg = sg_per_wg * 2u;
                return;
            }
            if (allow_fp16 && pipe_q4_k_fp16_ != VK_NULL_HANDLE && aligned_io && (in_dim % 256u) == 0u) {
                out_pipe = pipe_q4_k_fp16_;
                out_rows_per_wg = 4u;
                return;
            }
            out_pipe = (in_dim % 256u == 0u) ? pipe_q4_k_ : VK_NULL_HANDLE;
            out_rows_per_wg = 4u;
            return;
        }
        if (t == TensorType::Q6_K) {
            // Avoid float16_t accumulator overflow ([-32..31] * activation outliers > 65504) on real LLMs:
            // prefer exact FP32 `pipe_q6_k_` over `pipe_q6_k_fp16_`.
            if (pipe_q6_k_ != VK_NULL_HANDLE && (in_dim % 256u) == 0u) {
                out_pipe = pipe_q6_k_;
                out_rows_per_wg = 4u;
                return;
            }
            if (allow_fp16 && pipe_q6_k_fp16_ != VK_NULL_HANDLE && aligned_io && (in_dim % 256u) == 0u) {
                out_pipe = pipe_q6_k_fp16_;
                out_rows_per_wg = 4u;
                return;
            }
            out_pipe = VK_NULL_HANDLE;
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
        for (const auto& reg : mmap_regions_) {
            if (reg.buf.buf != VK_NULL_HANDLE &&
                w_u8 >= reg.aligned_base &&
                w_u8 + w_bytes <= reg.aligned_end) {
                const VkDeviceSize raw_off = static_cast<VkDeviceSize>(w_u8 - reg.aligned_base);
                const VkDeviceSize b_off = (raw_off / align) * align;
                const VkDeviceSize rem = raw_off - b_off;
                const VkDeviceSize range = align4_up(rem + w_bytes);
                if (range <= max_storage_buffer_range_ && b_off + range <= reg.buf.size) {
                    out_buf = reg.buf.buf;
                    out_bind_off = b_off;
                    out_bind_range = range;
                    out_w_byte_off = static_cast<uint32_t>(rem);
                    return true;
                }
            }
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
        // Software Vulkan ICDs (e.g., Mesa Lavapipe / SwiftShader) can exceed 5 s on a single
        // 30-layer TURBO3_2ZONE prefill submit; hardware GPUs can also exceed 5 s on large
        // prefill/ViT chunks or cold pipeline compilation. Never return while cmd_buf_ is still
        // in flight without quarantining the GPU and draining the queue, or subsequent
        // vkResetCommandBuffer / cleanup() violates VUID-vkResetCommandBuffer-commandBuffer-00045.
        const uint64_t timeout_ns = is_software_icd_ ? 120000000000ULL : 30000000000ULL;
        VkResult wr = fn_.wait_for_fences(device_, 1, &fence_, VK_TRUE, timeout_ns);
        if (wr != VK_SUCCESS) {
            device_lost_.store(true, std::memory_order_relaxed);
            if (wr == VK_TIMEOUT && fn_.device_wait_idle) {
                fn_.device_wait_idle(device_);
            }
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

