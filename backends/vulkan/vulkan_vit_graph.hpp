    // ── Whole-Graph Resident Single-VkCommandBuffer ViT Vision Encoder ─────
    // Executes all 24-27 ViT Transformer blocks (Pre-LN -> QKV / 2D Vision RoPE ->
    // Tiled Bidirectional FlashAttention -> OutProj+Residual -> Pre-FFN LN ->
    // FC1+GELU -> FC2+Residual + optional Qwen3-VL DeepStack mergers + Post-LN)
    // in a SINGLE `VkCommandBuffer` submission with zero per-layer CPU-GPU sync!

    void destroy_vit_graph_slot(VitGraphSlot& s) noexcept {
        s.valid = false;
        s.first_ln1_ptr = nullptr;
        s.post_ln_ptr   = nullptr;
        s.n_layers = s.vh = s.vff = s.nh = s.n_ds = s.llm_h = s.cap_n_tok = 0;
        s.layers.clear();
        if (device_) {
            if (s.desc_pool) {
                fn_.destroy_desc_pool(device_, s.desc_pool, nullptr);
                s.desc_pool = VK_NULL_HANDLE;
            }
            destroy_buffer(s.act_buf);
            for (auto& sb : s.weight_slabs) destroy_buffer(sb);
            s.weight_slabs.clear();
        }
    }

    void destroy_vit_graphs() noexcept {
        for (auto& s : vit_slots_) destroy_vit_graph_slot(s);
    }

    bool vit_linear_type_supported(TensorType t, uint32_t in_dim) const noexcept {
        switch (t) {
            case TensorType::F16:
            case TensorType::BF16:
            case TensorType::F32:
                return (pipe_f16_bf16_gemm_ != VK_NULL_HANDLE && in_dim > 0u);
            case TensorType::Q4_0:
                return (pipe_q4_0_ != VK_NULL_HANDLE && (in_dim % 32u) == 0u);
            case TensorType::Q8_0:
                return (pipe_q8_0_ != VK_NULL_HANDLE && (in_dim % 32u) == 0u);
            case TensorType::Q4_K:
                return (pipe_q4_k_ != VK_NULL_HANDLE && (in_dim % 256u) == 0u);
            case TensorType::Q6_K:
                return (pipe_q6_k_ != VK_NULL_HANDLE && (in_dim % 256u) == 0u);
            case TensorType::IQ4_NL:
                return (pipe_iq4_nl_ != VK_NULL_HANDLE && (in_dim % 32u) == 0u);
            default:
                return false;
        }
    }

    static bool is_float_vit_type(TensorType t) noexcept {
        return (t == TensorType::F16 || t == TensorType::BF16 || t == TensorType::F32);
    }

    static uint32_t float_vit_dtype_mode(TensorType t) noexcept {
        return (t == TensorType::F16) ? 0u : ((t == TensorType::BF16) ? 1u : 2u);
    }

    bool can_bind_vit_weight_zerocopy(
        const void* src,
        VkDeviceSize raw_bytes,
        bool require_zero_inner_off
    ) const noexcept {
        if (!src || raw_bytes == 0) return true;
        const auto* w_u8 = static_cast<const uint8_t*>(src);
        const VkDeviceSize align = std::max<VkDeviceSize>(min_storage_align_, 16);
        for (const auto& reg : mmap_regions_) {
            if (reg.buf.buf != VK_NULL_HANDLE &&
                w_u8 >= reg.aligned_base &&
                w_u8 + raw_bytes <= reg.aligned_end) {
                const VkDeviceSize raw_off = static_cast<VkDeviceSize>(w_u8 - reg.aligned_base);
                const VkDeviceSize b_off   = (raw_off / align) * align;
                const VkDeviceSize rem     = raw_off - b_off;
                const VkDeviceSize range   = align4_up(rem + raw_bytes);
                if (range <= max_storage_buffer_range_ && b_off + range <= reg.buf.size &&
                    (rem & 1u) == 0u && (!require_zero_inner_off || rem == 0u)) {
                    return true;
                }
            }
        }
        return false;
    }

    static VkDeviceSize slot_dirty_bytes(const VitGraphSlot& s) noexcept {
        VkDeviceSize sum = s.act_buf.size;
        for (const auto& sb : s.weight_slabs) sum += sb.size;
        return sum;
    }

    bool bind_or_upload_vit_weight(
        VitGraphSlot& s,
        const void* src,
        VkDeviceSize raw_bytes,
        TensorType t,
        VkDeviceSize max_slab,
        VkDeviceSize total_hint,
        VkDeviceSize& slab_cursor,
        VitBoundWeight& out_w,
        bool require_zero_inner_off = false
    ) {
        out_w = {};
        if (!src || raw_bytes == 0) return true;

        const auto* w_u8 = static_cast<const uint8_t*>(src);
        const VkDeviceSize align = std::max<VkDeviceSize>(min_storage_align_, 16);

        // Zero-copy fast path when `mmproj_gguf_` is host-imported via `VK_EXT_external_memory_host`!
        for (const auto& reg : mmap_regions_) {
            if (reg.buf.buf != VK_NULL_HANDLE &&
                w_u8 >= reg.aligned_base &&
                w_u8 + raw_bytes <= reg.aligned_end) {
                const VkDeviceSize raw_off = static_cast<VkDeviceSize>(w_u8 - reg.aligned_base);
                const VkDeviceSize b_off   = (raw_off / align) * align;
                const VkDeviceSize rem     = raw_off - b_off;
                const VkDeviceSize range   = align4_up(rem + raw_bytes);
                if (range <= max_storage_buffer_range_ && b_off + range <= reg.buf.size &&
                    (rem & 1u) == 0u && (!require_zero_inner_off || rem == 0u)) {
                    out_w.buf       = reg.buf.buf;
                    out_w.bind_off  = b_off;
                    out_w.range     = range;
                    out_w.inner_off = static_cast<uint32_t>(rem);
                    out_w.type      = t;
                    out_w.valid     = true;
                    return true;
                }
            }
        }

        // Cached slab upload path (executed ONCE per model lifetime, reused across all slices & turns!)
        const VkDeviceSize padded = ((std::max<VkDeviceSize>(raw_bytes, 16) + align - 1) / align) * align;
        if (padded > max_slab) return false;
        if (s.weight_slabs.empty() || slab_cursor + padded > s.weight_slabs.back().size) {
            const VkDeviceSize new_sz = std::max(padded, std::min(max_slab, total_hint > 0 ? total_hint : padded));
            GpuBuffer nb {};
            if (!create_host_buffer(nb, std::min(new_sz, max_slab))) return false;
            s.weight_slabs.push_back(nb);
            slab_cursor = 0;
        }
        GpuBuffer& sb = s.weight_slabs.back();
        std::memcpy(static_cast<uint8_t*>(sb.mapped) + slab_cursor, src, static_cast<size_t>(raw_bytes));
        flush_buffer(sb, slab_cursor, raw_bytes);
        out_w.buf       = sb.buf;
        out_w.bind_off  = slab_cursor;
        out_w.range     = padded;
        out_w.inner_off = 0u;
        out_w.type      = t;
        out_w.valid     = true;
        slab_cursor += padded;
        return true;
    }

    bool rebuild_vit_slot_descriptors(VitGraphSlot& s, uint32_t req_n_tok, uint32_t merge) {
        if (s.desc_pool) {
            fn_.destroy_desc_pool(device_, s.desc_pool, nullptr);
            s.desc_pool = VK_NULL_HANDLE;
        }
        destroy_buffer(s.act_buf);

        const uint32_t cap_n = std::max<uint32_t>(req_n_tok, 64u);
        const uint32_t m2    = std::max<uint32_t>(1u, merge * merge);
        const uint32_t cap_n_out = (cap_n + m2 - 1u) / m2;
        const VkDeviceSize align = std::max<VkDeviceSize>(min_storage_align_, 256);
        auto aup = [&](VkDeviceSize v) -> VkDeviceSize {
            const VkDeviceSize x = std::max<VkDeviceSize>(v, 16);
            return ((x + align - 1) / align) * align;
        };

        const VkDeviceSize tok_bytes = aup(static_cast<VkDeviceSize>(cap_n) * s.vh * sizeof(float));
        const size_t work_elems = std::max<size_t>({
            static_cast<size_t>(cap_n) * s.vff,
            s.has_fused_qkv ? (static_cast<size_t>(cap_n) * 3ULL * s.vh) : size_t(0),
            static_cast<size_t>(cap_n_out) * s.max_ds_fc1_dim,
            static_cast<size_t>(cap_n_out) * s.vh * m2
        });
        const VkDeviceSize work_bytes   = aup(static_cast<VkDeviceSize>(work_elems) * sizeof(float));
        const VkDeviceSize tmp_bytes    = s.has_quant_linear
            ? aup(static_cast<VkDeviceSize>(std::max<size_t>(static_cast<size_t>(cap_n) * std::max(s.vh, s.vff),
                                                             static_cast<size_t>(cap_n_out) * std::max(s.llm_h, s.max_ds_fc1_dim))) * sizeof(float))
            : 0;
        const VkDeviceSize ds_one_bytes = (s.n_ds_actual > 0 && s.llm_h > 0)
            ? aup(static_cast<VkDeviceSize>(cap_n_out) * s.llm_h * sizeof(float))
            : 0;

        VkDeviceSize off = 0;
        s.off_x    = off; off += tok_bytes;
        s.off_norm = off; off += tok_bytes;
        s.off_q    = off; off += tok_bytes;
        s.off_k    = off; off += tok_bytes;
        s.off_v    = off; off += tok_bytes;
        s.off_work = off; off += work_bytes;
        s.off_tmp  = off; off += tmp_bytes;
        s.off_ds   = off; off += ds_one_bytes * s.n_ds_actual;
        s.tok_bytes    = tok_bytes;
        s.work_bytes   = work_bytes;
        s.tmp_bytes    = tmp_bytes;
        s.ds_one_bytes = ds_one_bytes;

        if (off == 0 || off > max_storage_buffer_range_ || off > 128ULL * 1024ULL * 1024ULL) {
            return false;
        }
        if (!create_host_buffer(s.act_buf, off)) return false;

        // Upper-bound descriptor set count per layer: 26 sets/layer + 4 global
        const uint32_t max_sets = s.n_layers * 26u + 8u;
        VkDescriptorPoolSize psz {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, max_sets * 4u};
        VkDescriptorPoolCreateInfo dpci {};
        dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets = max_sets;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes = &psz;
        if (fn_.create_desc_pool(device_, &dpci, nullptr, &s.desc_pool) != VK_SUCCESS) {
            destroy_buffer(s.act_buf);
            return false;
        }
        std::vector<VkDescriptorSetLayout> layouts(max_sets, ds_layout_);
        std::vector<VkDescriptorSet> sets(max_sets, VK_NULL_HANDLE);
        VkDescriptorSetAllocateInfo dsai {};
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = s.desc_pool;
        dsai.descriptorSetCount = max_sets;
        dsai.pSetLayouts = layouts.data();
        if (fn_.alloc_desc_sets(device_, &dsai, sets.data()) != VK_SUCCESS) {
            fn_.destroy_desc_pool(device_, s.desc_pool, nullptr);
            s.desc_pool = VK_NULL_HANDLE;
            destroy_buffer(s.act_buf);
            return false;
        }

        uint32_t cur = 0;
        auto next_ds = [&]() -> VkDescriptorSet { return sets[cur++]; };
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

        const VkBuffer ab = s.act_buf.buf;
        const VkBuffer db = dummy_buf_.buf;
        const VkDeviceSize dsz = dummy_buf_.size;

        auto bind_ln = [&](const VitBoundWeight& w, const VitBoundWeight& b,
                           VkDeviceSize x_off, VkDeviceSize x_rng,
                           VkDeviceSize y_off, VkDeviceSize y_rng) -> VkDescriptorSet {
            VkDescriptorSet ds = next_ds();
            write_ds(ds,
                     ab, x_off, x_rng,
                     w.buf, w.bind_off, w.range,
                     b.valid ? b.buf : db, b.valid ? b.bind_off : 0, b.valid ? b.range : dsz,
                     ab, y_off, y_rng);
            return ds;
        };

        auto bind_lin = [&](VitLinearOp& op,
                            VkDeviceSize x_off, VkDeviceSize x_rng,
                            VkDeviceSize y_off, VkDeviceSize y_rng,
                            bool need_residual, bool need_gelu) {
            if (is_float_vit_type(op.w.type)) {
                op.ds_main = next_ds();
                write_ds(op.ds_main,
                         op.w.buf, op.w.bind_off, op.w.range,
                         ab, x_off, x_rng,
                         ab, y_off, y_rng,
                         op.b.valid ? op.b.buf : db, op.b.valid ? op.b.bind_off : 0, op.b.valid ? op.b.range : dsz);
            } else {
                const VkDeviceSize mid_off = need_residual ? s.off_tmp : y_off;
                const VkDeviceSize mid_rng = need_residual ? s.tmp_bytes : y_rng;
                op.ds_main = next_ds();
                write_ds(op.ds_main,
                         op.w.buf, op.w.bind_off, op.w.range,
                         ab, x_off, x_rng,
                         ab, mid_off, mid_rng,
                         db, 0, dsz);
                if (op.b.valid) {
                    op.ds_bias = next_ds();
                    write_ds(op.ds_bias,
                             op.b.buf, op.b.bind_off, op.b.range,
                             db, 0, dsz, db, 0, dsz,
                             ab, mid_off, mid_rng);
                }
                if (need_gelu) {
                    op.ds_gelu = next_ds();
                    write_ds(op.ds_gelu,
                             ab, mid_off, mid_rng,
                             db, 0, dsz, db, 0, dsz,
                             ab, mid_off, mid_rng);
                }
                if (need_residual) {
                    op.ds_res = next_ds();
                    write_ds(op.ds_res,
                             ab, mid_off, mid_rng,
                             db, 0, dsz, db, 0, dsz,
                             ab, y_off, y_rng);
                }
            }
        };

        uint32_t ds_idx = 0;
        for (uint32_t l = 0; l < s.n_layers; ++l) {
            auto& gl = s.layers[l];
            gl.ds_ln1 = bind_ln(gl.ln1_w, gl.ln1_b, s.off_x, tok_bytes, s.off_norm, tok_bytes);
            if (gl.has_wqkv) {
                bind_lin(gl.wqkv, s.off_norm, tok_bytes, s.off_work, work_bytes, false, false);
                gl.ds_qkv_split = next_ds();
                write_ds(gl.ds_qkv_split,
                         ab, s.off_work, work_bytes,
                         ab, s.off_q, tok_bytes,
                         ab, s.off_k, tok_bytes,
                         ab, s.off_v, tok_bytes);
            } else {
                bind_lin(gl.wq, s.off_norm, tok_bytes, s.off_q, tok_bytes, false, false);
                bind_lin(gl.wk, s.off_norm, tok_bytes, s.off_k, tok_bytes, false, false);
                bind_lin(gl.wv, s.off_norm, tok_bytes, s.off_v, tok_bytes, false, false);
            }
            gl.ds_attn = next_ds();
            write_ds(gl.ds_attn,
                     ab, s.off_q, tok_bytes,
                     ab, s.off_k, tok_bytes,
                     ab, s.off_v, tok_bytes,
                     ab, s.off_norm, tok_bytes);

            bind_lin(gl.wo,  s.off_norm, tok_bytes, s.off_x,    tok_bytes,  /*res=*/true,  /*gelu=*/false);
            gl.ds_ln2 = bind_ln(gl.ln2_w, gl.ln2_b, s.off_x, tok_bytes, s.off_norm, tok_bytes);
            bind_lin(gl.fc1, s.off_norm, tok_bytes, s.off_work, work_bytes, /*res=*/false, /*gelu=*/true);
            bind_lin(gl.fc2, s.off_work, work_bytes, s.off_x,   tok_bytes,  /*res=*/true,  /*gelu=*/false);

            if (gl.has_ds && ds_idx < s.n_ds_actual) {
                const VkDeviceSize dst_ds_off = s.off_ds + static_cast<VkDeviceSize>(ds_idx) * ds_one_bytes;
                // NOTE: `off_x` holds `[N, vh]` contiguous in spatial-merge order -> `[N / m2, vh * m2]`!
                gl.ds_merger_ln = bind_ln(gl.ds_norm_w, gl.ds_norm_b, s.off_x, tok_bytes, s.off_work, work_bytes);
                // Careful: `ds_fc1` reads `s.off_work` and must NOT overwrite `s.off_work` while reading it!
                // Write `ds_fc1` into `s.off_q`..`s.off_v` (`3 * tok_bytes`) if it fits, or allocate sufficient `off_norm`?
                // Wait: let's check sizes! `n_out * ds_fc1_dim`: for Qwen3-VL `n_out = N / 4`, `ds_fc1_dim = 4096 = 4 * vh`,
                // so `n_out * ds_fc1_dim == (N / 4) * (4 * vh) == N * vh == tok_bytes`!
                // Let's make sure `ds_mid` uses `s.off_norm` when `n_out * ds_fc1_dim <= tok_bytes`, or `s.off_q` (`3 * tok_bytes` contiguous `[off_q .. off_q + 3*tok_bytes)`)!
                const VkDeviceSize ds_mid_req = aup(static_cast<VkDeviceSize>(cap_n_out) * gl.ds_fc1_dim * sizeof(float));
                const VkDeviceSize qkv_span   = 3ULL * tok_bytes;
                if (ds_mid_req > qkv_span) {
                    return false;
                }
                bind_lin(gl.ds_fc1, s.off_work, work_bytes, s.off_q, qkv_span, /*res=*/false, /*gelu=*/true);
                bind_lin(gl.ds_fc2, s.off_q, qkv_span, dst_ds_off, ds_one_bytes, /*res=*/false, /*gelu=*/false);
                ++ds_idx;
            }
        }
        if (s.post_ln_w.valid) {
            s.ds_post_ln = bind_ln(s.post_ln_w, s.post_ln_b, s.off_x, tok_bytes, s.off_x, tok_bytes);
        }

        s.cap_n_tok = cap_n;
        return true;
    }

    bool forward_vit_block_graph(const VitBlockGraphParams& vp) override {
        if (!gpu_usable() || !vp.layers || vp.n_layers == 0 || vp.n_tok == 0 ||
            vp.hidden_dim == 0 || vp.ffn_dim == 0 || vp.n_heads == 0 || !vp.x_inout) {
            return false;
        }
        const uint32_t N   = vp.n_tok;
        const uint32_t vh  = vp.hidden_dim;
        const uint32_t vff = vp.ffn_dim;
        const uint32_t nh  = vp.n_heads;
        const uint32_t hd  = vh / nh;
        if (nh * hd != vh || hd == 0 || hd > 128u || (hd & 1u) != 0u) return false;
        if (N > max_wg_count_[0] || N > max_wg_count_[1]) return false;
        if (vp.use_rope_2d && (hd % 4u != 0u || vp.spatial_merge == 0u || vp.pos_w == 0u ||
                               (vp.pos_w % vp.spatial_merge) != 0u)) {
            return false;
        }

        std::lock_guard<std::mutex> lk(gpu_mu_);
        if (!ensure_compute_pipelines_locked() || device_lost_.load(std::memory_order_relaxed)) {
            return false;
        }
        if (!pipe_layernorm_ || !pipe_vit_bidir_attn_ || !pipe_f16_bf16_gemm_) {
            return false;
        }

        const uint32_t merge = std::max(1u, vp.spatial_merge);
        const uint32_t m2    = merge * merge;
        const uint32_t n_out = (N % m2 == 0u) ? (N / m2) : 0u;
        const uint32_t m_dim = vh * m2;
        const uint32_t req_ds = (vp.out_deepstack != nullptr) ? vp.n_deepstack_layers : 0u;

        // Validate layer descriptors & compute total weight size
        bool has_fused_qkv    = false;
        bool has_quant_linear = false;
        uint32_t n_ds_actual  = 0;
        uint32_t max_ds_fc1   = 0;
        VkDeviceSize total_w  = 0;
        VkDeviceSize dirty_upload_w = 0;
        const VkDeviceSize w_align = std::max<VkDeviceSize>(min_storage_align_, 16);
        auto pad_w = [w_align](VkDeviceSize raw_b) -> VkDeviceSize {
            return ((std::max<VkDeviceSize>(raw_b, 16) + w_align - 1) / w_align) * w_align;
        };

        auto chk_f32_vec = [&](const GraphTensorRef& r, uint32_t dim, bool required, bool req_zero_off = true) -> bool {
            if (!r.data) return !required;
            if (r.type != TensorType::F32) return false;
            const VkDeviceSize rb = static_cast<VkDeviceSize>(dim) * sizeof(float);
            total_w += rb;
            if (!can_bind_vit_weight_zerocopy(r.data, rb, req_zero_off)) {
                dirty_upload_w += pad_w(rb);
            }
            return true;
        };
        auto chk_lin_ref = [&](const GraphTensorRef& w, const GraphTensorRef& b, uint32_t out_d, uint32_t in_d) -> bool {
            if (!w.data || !vit_linear_type_supported(w.type, in_d)) return false;
            if (!is_float_vit_type(w.type)) {
                has_quant_linear = true;
                if (!pipe_add_ || !pipe_elem_) return false;
            }
            const bool bias_req_zero = !is_float_vit_type(w.type);
            if (!chk_f32_vec(b, out_d, false, bias_req_zero)) return false;
            const VkDeviceSize wb = static_cast<VkDeviceSize>(out_d) * tensor_row_bytes(w.type, in_d);
            total_w += wb;
            if (!can_bind_vit_weight_zerocopy(w.data, wb, /*require_zero_inner_off=*/false)) {
                dirty_upload_w += pad_w(wb);
            }
            return true;
        };

        for (uint32_t l = 0; l < vp.n_layers; ++l) {
            const auto& d = vp.layers[l];
            if (!chk_f32_vec(d.ln1_w, vh, true) || !chk_f32_vec(d.ln1_b, vh, false) ||
                !chk_f32_vec(d.ln2_w, vh, true) || !chk_f32_vec(d.ln2_b, vh, false)) {
                return false;
            }
            if (d.wqkv.data) {
                has_fused_qkv = true;
                if (!pipe_vit_qkv_rope2d_ || !chk_lin_ref(d.wqkv, d.qkvb, 3u * vh, vh)) return false;
            } else {
                if (vp.use_rope_2d) return false;
                if (!chk_lin_ref(d.wq, d.qb, vh, vh) ||
                    !chk_lin_ref(d.wk, d.kb, vh, vh) ||
                    !chk_lin_ref(d.wv, d.vb, vh, vh)) {
                    return false;
                }
            }
            if (!chk_lin_ref(d.wo, d.ob, vh, vh) ||
                !chk_lin_ref(d.fc1_w, d.fc1_b, vff, vh) ||
                !chk_lin_ref(d.fc2_w, d.fc2_b, vh, vff)) {
                return false;
            }
            if (d.ds_fc1_w.data && req_ds > 0u && n_ds_actual < req_ds) {
                if (n_out == 0u || vp.llm_hidden_dim == 0u || d.ds_fc1_dim == 0u ||
                    (static_cast<uint64_t>(n_out) * d.ds_fc1_dim > 3ULL * N * vh) ||
                    !chk_f32_vec(d.ds_norm_w, m_dim, true) ||
                    !chk_f32_vec(d.ds_norm_b, m_dim, false) ||
                    !chk_lin_ref(d.ds_fc1_w, d.ds_fc1_b, d.ds_fc1_dim, m_dim) ||
                    !chk_lin_ref(d.ds_fc2_w, d.ds_fc2_b, vp.llm_hidden_dim, d.ds_fc1_dim)) {
                    return false;
                }
                max_ds_fc1 = std::max(max_ds_fc1, d.ds_fc1_dim);
                ++n_ds_actual;
            }
        }
        if (vp.post_ln_w.data) {
            if (!chk_f32_vec(vp.post_ln_w, vh, true) || !chk_f32_vec(vp.post_ln_b, vh, false)) {
                return false;
            }
        }

        // On non-zero-copy mobile GPUs (e.g. Adreno without VK_EXT_external_memory_host), copying an
        // oversized (> 256 MB) 24-27L F16 mmproj (e.g. 781 MB Qwen3-VL / 1,058 MB MiniCPM-V-4.7) into
        // monolithic GPU slabs bloats Dirty RAM by +800 MB and triggers OS page-cache eviction.
        // Instead, stream one layer at a time (~32-80 MB reusable slab) while keeping all ViT
        // activations & DeepStack outputs 100% GPU-resident across all layers -> +0 MB persistent RAM!
        if (mmap_regions_.empty() && total_w > 256ULL * 1024ULL * 1024ULL) {
            return run_vit_streaming_layers_locked(
                vp, N, vh, vff, nh, hd, merge, m2, n_out, m_dim,
                has_fused_qkv, has_quant_linear, n_ds_actual, max_ds_fc1);
        }

        // Lookup or populate 2-slot LRU ViT graph cache (handles LFM2.5 pre/post-merger 2-stage ViT w/ 0 thrashing!)
        const void* key_ln1  = vp.layers[0].ln1_w.data;
        const void* key_post = vp.post_ln_w.data;
        VitGraphSlot* slot = nullptr;
        for (auto& cand : vit_slots_) {
            if (cand.valid &&
                cand.first_ln1_ptr == key_ln1 &&
                cand.post_ln_ptr   == key_post &&
                cand.n_layers      == vp.n_layers &&
                cand.vh            == vh &&
                cand.vff           == vff &&
                cand.nh            == nh &&
                cand.n_ds          == n_ds_actual &&
                cand.llm_h         == (n_ds_actual > 0 ? vp.llm_hidden_dim : 0u)) {
                slot = &cand;
                break;
            }
        }

        auto estimate_vit_act_bytes = [&](uint32_t req_n) -> VkDeviceSize {
            const uint32_t cap_n = std::max<uint32_t>(req_n, 64u);
            const uint32_t cap_n_out = (cap_n + m2 - 1u) / m2;
            const VkDeviceSize a_align = std::max<VkDeviceSize>(min_storage_align_, 256);
            auto aup = [a_align](VkDeviceSize v) -> VkDeviceSize {
                const VkDeviceSize x = std::max<VkDeviceSize>(v, 16);
                return ((x + a_align - 1) / a_align) * a_align;
            };
            const VkDeviceSize tok_b = aup(static_cast<VkDeviceSize>(cap_n) * vh * sizeof(float));
            const size_t w_el = std::max<size_t>({
                static_cast<size_t>(cap_n) * vff,
                has_fused_qkv ? (static_cast<size_t>(cap_n) * 3ULL * vh) : size_t(0),
                static_cast<size_t>(cap_n_out) * max_ds_fc1,
                static_cast<size_t>(cap_n_out) * vh * m2
            });
            const VkDeviceSize work_b = aup(static_cast<VkDeviceSize>(w_el) * sizeof(float));
            const VkDeviceSize tmp_b = has_quant_linear
                ? aup(static_cast<VkDeviceSize>(std::max<size_t>(static_cast<size_t>(cap_n) * std::max(vh, vff),
                                                                 static_cast<size_t>(cap_n_out) * std::max(vp.llm_hidden_dim, max_ds_fc1))) * sizeof(float))
                : 0;
            const VkDeviceSize ds_b = (n_ds_actual > 0 && vp.llm_hidden_dim > 0)
                ? aup(static_cast<VkDeviceSize>(cap_n_out) * vp.llm_hidden_dim * sizeof(float)) * n_ds_actual
                : 0;
            return 5ULL * tok_b + work_b + tmp_b + ds_b;
        };

        if (!slot) {
            const VkDeviceSize est_slot_dirty = dirty_upload_w + estimate_vit_act_bytes(N);
            if (vp.gpu_budget_bytes > 0 && est_slot_dirty > vp.gpu_budget_bytes) {
                // Non-zero-copy slab upload would exceed 4GB_STRICT / 6GB_BALANCED dirty-RAM ceiling -> fall back cleanly!
                return false;
            }
            uint32_t victim = (vit_slots_[0].last_touch <= vit_slots_[1].last_touch) ? 0u : 1u;
            for (uint32_t i = 0; i < 2u; ++i) {
                if (!vit_slots_[i].valid) { victim = i; break; }
            }
            const uint32_t other_idx = 1u - victim;
            if (vp.gpu_budget_bytes > 0 && vit_slots_[other_idx].valid &&
                (slot_dirty_bytes(vit_slots_[other_idx]) + est_slot_dirty > vp.gpu_budget_bytes)) {
                destroy_vit_graph_slot(vit_slots_[other_idx]);
            }
            slot = &vit_slots_[victim];
            destroy_vit_graph_slot(*slot);

            const VkDeviceSize max_slab = std::min<VkDeviceSize>(max_storage_buffer_range_, 128ULL * 1024ULL * 1024ULL);
            VkDeviceSize slab_cursor = 0;
            auto up_vec = [&](const GraphTensorRef& r, uint32_t dim, VitBoundWeight& out, bool req_zero_off = true) -> bool {
                if (!r.data) { out = {}; return true; }
                return bind_or_upload_vit_weight(*slot, r.data, static_cast<VkDeviceSize>(dim) * sizeof(float),
                                                 r.type, max_slab, dirty_upload_w, slab_cursor, out, req_zero_off);
            };
            auto up_lin = [&](const GraphTensorRef& w, const GraphTensorRef& b,
                              uint32_t out_d, uint32_t in_d, VitLinearOp& op) -> bool {
                op = {};
                op.out_dim = out_d;
                op.in_dim  = in_d;
                const VkDeviceSize wb = static_cast<VkDeviceSize>(out_d) * tensor_row_bytes(w.type, in_d);
                if (!bind_or_upload_vit_weight(*slot, w.data, wb, w.type, max_slab, dirty_upload_w, slab_cursor,
                                               op.w, /*require_zero_inner_off=*/false)) {
                    return false;
                }
                const bool bias_req_zero = !is_float_vit_type(w.type);
                if (!up_vec(b, out_d, op.b, bias_req_zero)) return false;
                if (op.b.valid && (op.b.inner_off & 3u) != 0u) return false;
                return true;
            };

            slot->n_layers         = vp.n_layers;
            slot->vh               = vh;
            slot->vff              = vff;
            slot->nh               = nh;
            slot->n_ds             = n_ds_actual;
            slot->n_ds_actual      = n_ds_actual;
            slot->llm_h            = (n_ds_actual > 0) ? vp.llm_hidden_dim : 0u;
            slot->max_ds_fc1_dim   = max_ds_fc1;
            slot->has_fused_qkv    = has_fused_qkv;
            slot->has_quant_linear = has_quant_linear;
            slot->layers.resize(vp.n_layers);

            uint32_t ds_seen = 0;
            bool ok = true;
            for (uint32_t l = 0; l < vp.n_layers && ok; ++l) {
                const auto& d = vp.layers[l];
                auto& gl = slot->layers[l];
                ok = up_vec(d.ln1_w, vh, gl.ln1_w) &&
                     up_vec(d.ln1_b, vh, gl.ln1_b) &&
                     up_vec(d.ln2_w, vh, gl.ln2_w) &&
                     up_vec(d.ln2_b, vh, gl.ln2_b);
                if (!ok) break;
                if (d.wqkv.data) {
                    gl.has_wqkv = true;
                    ok = up_lin(d.wqkv, d.qkvb, 3u * vh, vh, gl.wqkv);
                } else {
                    ok = up_lin(d.wq, d.qb, vh, vh, gl.wq) &&
                         up_lin(d.wk, d.kb, vh, vh, gl.wk) &&
                         up_lin(d.wv, d.vb, vh, vh, gl.wv);
                }
                if (!ok) break;
                ok = up_lin(d.wo, d.ob, vh, vh, gl.wo) &&
                     up_lin(d.fc1_w, d.fc1_b, vff, vh, gl.fc1) &&
                     up_lin(d.fc2_w, d.fc2_b, vh, vff, gl.fc2);
                if (ok && d.ds_fc1_w.data && ds_seen < n_ds_actual) {
                    gl.has_ds     = true;
                    gl.ds_fc1_dim = d.ds_fc1_dim;
                    ok = up_vec(d.ds_norm_w, m_dim, gl.ds_norm_w) &&
                         up_vec(d.ds_norm_b, m_dim, gl.ds_norm_b) &&
                         up_lin(d.ds_fc1_w, d.ds_fc1_b, d.ds_fc1_dim, m_dim, gl.ds_fc1) &&
                         up_lin(d.ds_fc2_w, d.ds_fc2_b, vp.llm_hidden_dim, d.ds_fc1_dim, gl.ds_fc2);
                    ++ds_seen;
                }
            }
            if (ok && vp.post_ln_w.data) {
                ok = up_vec(vp.post_ln_w, vh, slot->post_ln_w) &&
                     up_vec(vp.post_ln_b, vh, slot->post_ln_b);
            }
            if (!ok || !rebuild_vit_slot_descriptors(*slot, N, merge)) {
                destroy_vit_graph_slot(*slot);
                return false;
            }
            slot->first_ln1_ptr = key_ln1;
            slot->post_ln_ptr   = key_post;
            slot->valid         = true;
        } else if (N > slot->cap_n_tok) {
            if (vp.gpu_budget_bytes > 0) {
                VkDeviceSize slabs_b = 0;
                for (const auto& sb : slot->weight_slabs) slabs_b += sb.size;
                if (slabs_b + estimate_vit_act_bytes(N) > vp.gpu_budget_bytes) {
                    return false;
                }
            }
            if (!rebuild_vit_slot_descriptors(*slot, N, merge)) {
                return false;
            }
        }
        slot->last_touch = ++vit_touch_clock_;

        // Copy input patch tokens `[N, vh]` into `act_buf + off_x`
        auto* act_base = static_cast<uint8_t*>(slot->act_buf.mapped);
        const size_t x_in_bytes = static_cast<size_t>(N) * vh * sizeof(float);
        std::memcpy(act_base + slot->off_x, vp.x_inout, x_in_bytes);
        flush_buffer(slot->act_buf, slot->off_x, x_in_bytes);

        fn_.reset_cmd_buf(cmd_buf_, 0);
        VkCommandBufferBeginInfo bi {};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (fn_.begin_cmd_buf(cmd_buf_, &bi) != VK_SUCCESS) return false;

        VkMemoryBarrier bar {};
        bar.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        bar.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        auto emit_bar = [&]() noexcept {
            fn_.cmd_barrier(cmd_buf_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &bar, 0, nullptr, 0, nullptr);
        };

        auto emit_ln = [&](VkDescriptorSet ds, const VitBoundWeight& b, uint32_t m_cnt, uint32_t dim) -> bool {
            // Note: `layernorm.comp` indexes `w_data[i]` & `b_data[i]` from descriptor offset -> requires inner_off == 0.
            if (!ds) return false;
            NormPushHost npc { m_cnt, dim, vp.ln_eps, b.valid ? 1u : 0u };
            fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layernorm_);
            fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &ds, 0, nullptr);
            fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(npc), &npc);
            fn_.cmd_dispatch(cmd_buf_, m_cnt, 1, 1);
            return true;
        };

        auto emit_lin = [&](const VitLinearOp& op, uint32_t m_cnt, uint32_t epilogue) -> bool {
            // `epilogue`: 0 = raw, 1 = +bias, 2 = +bias+residual, 3 = +bias+GELU_TANH
            if (is_float_vit_type(op.w.type)) {
                uint32_t eff_ep = epilogue;
                if (eff_ep == 1u && !op.b.valid) eff_ep = 0u;
                // Wait: what if `eff_ep == 2u` or `3u` and `!op.b.valid`?
                // In `f16_bf16_gemm.comp`, when `!op.b.valid`, `dummy_buf_` is zero-initialized (`create_host_buffer` -> let's ensure `dummy_buf_` is zeroed!), so `b_data[0] == 0.0f` when `b_elem_off == 0` AND `dummy_buf_` is >= `out_dim * 4` OR let's pass a dedicated flag `(epilogue | (op.b.valid ? 0u : 16u))` in `epilogue_mode`?
                // Even cleaner: if `!op.b.valid` and `eff_ep >= 2u`, let's check `f16_bf16_gemm.comp`! Wait: in `f16_bf16_gemm.comp` line 117: `float bias = (pc.epilogue_mode != 0u) ? b_data[pc.b_elem_off + row] : 0.0;`! If `!op.b.valid`, `dummy_buf_` is only `256` bytes (`64` floats), so `b_data[row]` for `row >= 64` would read out of bounds of `dummy_buf_`!!
                // THANK GOODNESS WE CAUGHT THAT RIGHT NOW!! We will encode bit 3 (`8u`) = `has_bias` in `f16_bf16_gemm.comp` (`bool has_b = (pc.epilogue_mode & 8u) != 0u; uint ep = pc.epilogue_mode & 7u;`) and recompile `f16_bf16_gemm.comp`!
                const uint32_t packed_ep = (eff_ep & 7u) | (op.b.valid ? 8u : 0u);
                FloatGemmPushHost fpc {
                    op.w.inner_off,
                    m_cnt,
                    op.out_dim,
                    op.in_dim,
                    0u,
                    0u,
                    op.b.valid ? (op.b.inner_off >> 2) : 0u,
                    float_vit_dtype_mode(op.w.type),
                    packed_ep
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

            // Quantized ViT linear path (`Q4_0`, `Q8_0`, `Q4_K`, `Q6_K`, `IQ4_NL`)
            VkPipeline pipe = VK_NULL_HANDLE;
            uint32_t rows_per_wg = 4u;
            uint32_t gy = m_cnt;
            const bool aligned_w = (op.w.inner_off & 3u) == 0u;
            if (m_cnt >= 3u && subgroup_size_ >= 32u && aligned_w &&
                op.w.type == TensorType::Q4_0 && pipe_q4_0_gemm_sg_ != VK_NULL_HANDLE && (op.in_dim & 63u) == 0u) {
                pipe = pipe_q4_0_gemm_sg_; rows_per_wg = 8u; gy = (m_cnt + 3u) / 4u;
            } else if (m_cnt >= 3u && subgroup_size_ >= 32u && aligned_w &&
                       op.w.type == TensorType::Q8_0 && pipe_q8_0_gemm_sg_ != VK_NULL_HANDLE && (op.in_dim & 63u) == 0u) {
                pipe = pipe_q8_0_gemm_sg_; rows_per_wg = 8u; gy = (m_cnt + 3u) / 4u;
            } else if (m_cnt >= 3u && subgroup_size_ >= 32u && aligned_w &&
                       op.w.type == TensorType::Q4_K && pipe_q4_k_gemm_sg_ != VK_NULL_HANDLE && (op.in_dim % 256u) == 0u) {
                pipe = pipe_q4_k_gemm_sg_; rows_per_wg = 8u; gy = (m_cnt + 3u) / 4u;
            } else {
                choose_matmul_pipe_and_rows(op.w.type, op.in_dim, op.w.inner_off, 0u, /*allow_fp16=*/false, pipe, rows_per_wg);
            }
            if (pipe == VK_NULL_HANDLE) return false;
            const uint32_t gx = (op.out_dim + rows_per_wg - 1u) / rows_per_wg;
            if (gx > max_wg_count_[0] || gy > max_wg_count_[1]) return false;

            MatmulPushHost mpc { op.w.inner_off, m_cnt, op.out_dim, op.in_dim, 0u, 0u };
            fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
            fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &op.ds_main, 0, nullptr);
            fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(mpc), &mpc);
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
            if (epilogue == 3u && op.ds_gelu) {
                emit_bar();
                ElemPushHost epc { tot, 1u };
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

        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));
        bool rec_ok = true;
        for (uint32_t l = 0; l < slot->n_layers && rec_ok; ++l) {
            const auto& gl = slot->layers[l];
            // Note: `layernorm.comp` requires 0 inner offset on `ln_w`/`ln_b`; check alignment
            if (gl.ln1_w.inner_off != 0u || (gl.ln1_b.valid && gl.ln1_b.inner_off != 0u) ||
                gl.ln2_w.inner_off != 0u || (gl.ln2_b.valid && gl.ln2_b.inner_off != 0u)) {
                rec_ok = false;
                break;
            }

            // 1. Pre-Attn LayerNorm
            rec_ok = emit_ln(gl.ds_ln1, gl.ln1_b, N, vh);
            if (!rec_ok) break;
            emit_bar();

            // 2. QKV Projections (+ optional 2D Vision RoPE)
            if (gl.has_wqkv) {
                rec_ok = emit_lin(gl.wqkv, N, 1u);
                if (!rec_ok) break;
                emit_bar();
                VitQkvRope2DPushHost qpc { N, nh, hd, vp.pos_w, merge, vp.use_rope_2d ? 1u : 0u };
                fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_vit_qkv_rope2d_);
                fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &gl.ds_qkv_split, 0, nullptr);
                fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(qpc), &qpc);
                fn_.cmd_dispatch(cmd_buf_, nh, N, 1);
                emit_bar();
            } else {
                rec_ok = emit_lin(gl.wq, N, 1u) &&
                         emit_lin(gl.wk, N, 1u) &&
                         emit_lin(gl.wv, N, 1u);
                if (!rec_ok) break;
                emit_bar();
            }

            // 3. Tiled Bidirectional FlashAttention -> `off_norm`
            VitAttnPushHost apc { N, nh, hd, attn_scale };
            fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_vit_bidir_attn_);
            fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &gl.ds_attn, 0, nullptr);
            fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(apc), &apc);
            fn_.cmd_dispatch(cmd_buf_, nh, (N + 7u) / 8u, 1);
            emit_bar();

            // 4. Attention Output Projection + Bias + Residual Add -> `off_x`
            rec_ok = emit_lin(gl.wo, N, 2u);
            if (!rec_ok) break;
            emit_bar();

            // 5. Pre-FFN LayerNorm -> FC1+Bias+GELU -> FC2+Bias+Residual Add -> `off_x`
            rec_ok = emit_ln(gl.ds_ln2, gl.ln2_b, N, vh);
            if (!rec_ok) break;
            emit_bar();
            rec_ok = emit_lin(gl.fc1, N, 3u);
            if (!rec_ok) break;
            emit_bar();
            rec_ok = emit_lin(gl.fc2, N, 2u);
            if (!rec_ok) break;
            emit_bar();

            // 6. Optional Qwen3-VL DeepStack Merger Branch
            if (gl.has_ds) {
                if (gl.ds_norm_w.inner_off != 0u || (gl.ds_norm_b.valid && gl.ds_norm_b.inner_off != 0u)) {
                    rec_ok = false;
                    break;
                }
                rec_ok = emit_ln(gl.ds_merger_ln, gl.ds_norm_b, n_out, m_dim);
                if (!rec_ok) break;
                emit_bar();
                rec_ok = emit_lin(gl.ds_fc1, n_out, 3u);
                if (!rec_ok) break;
                emit_bar();
                rec_ok = emit_lin(gl.ds_fc2, n_out, 1u);
                if (!rec_ok) break;
                emit_bar();
            }

            // Flush intermediate command buffer every 8 layers on deep 24-27L ViTs so mobile KGSL/Mali
            // GPU watchdogs never trigger VK_ERROR_DEVICE_LOST / timeout on high-resolution images (0 host copies).
            if (slot->n_layers > 12u && ((l + 1u) % 8u == 0u) && (l + 1u) < slot->n_layers) {
                if (fn_.end_cmd_buf(cmd_buf_) != VK_SUCCESS || !submit_and_wait()) {
                    return false;
                }
                fn_.reset_cmd_buf(cmd_buf_, 0);
                if (fn_.begin_cmd_buf(cmd_buf_, &bi) != VK_SUCCESS) {
                    return false;
                }
            }
        }

        if (rec_ok && slot->post_ln_w.valid) {
            if (slot->post_ln_w.inner_off != 0u || (slot->post_ln_b.valid && slot->post_ln_b.inner_off != 0u)) {
                rec_ok = false;
            } else {
                rec_ok = emit_ln(slot->ds_post_ln, slot->post_ln_b, N, vh);
            }
        }

        if (!rec_ok) {
            fn_.end_cmd_buf(cmd_buf_);
            return false;
        }

        emit_host_read_barrier();
        if (fn_.end_cmd_buf(cmd_buf_) != VK_SUCCESS || !submit_and_wait()) {
            return false;
        }

        invalidate_buffer(slot->act_buf, slot->off_x, x_in_bytes);
        std::memcpy(vp.x_inout, act_base + slot->off_x, x_in_bytes);

        if (slot->n_ds_actual > 0 && vp.out_deepstack) {
            const size_t h = vp.llm_hidden_dim;
            const size_t ds_valid_bytes = static_cast<size_t>(n_out) * h * sizeof(float);
            for (uint32_t di = 0; di < slot->n_ds_actual; ++di) {
                const VkDeviceSize doff = slot->off_ds + static_cast<VkDeviceSize>(di) * slot->ds_one_bytes;
                invalidate_buffer(slot->act_buf, doff, ds_valid_bytes);
                const auto* ds_src = reinterpret_cast<const float*>(act_base + doff);
                for (uint32_t t = 0; t < n_out; ++t) {
                    std::memcpy(vp.out_deepstack + (static_cast<size_t>(t) * vp.n_deepstack_layers + di) * h,
                                ds_src + static_cast<size_t>(t) * h,
                                h * sizeof(float));
                }
            }
        }
        return true;
    }

    bool run_vit_streaming_layers_locked(
        const VitBlockGraphParams& vp,
        uint32_t N, uint32_t vh, uint32_t vff, uint32_t nh, uint32_t hd,
        uint32_t merge, uint32_t m2, uint32_t n_out, uint32_t m_dim,
        bool has_fused_qkv, bool has_quant_linear, uint32_t n_ds_actual, uint32_t max_ds_fc1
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

        // Compute worst-case single-layer weight footprint (typically 32-80 MB vs 815 MB monolithic!)
        VkDeviceSize max_layer_bytes = 0;
        uint32_t ds_cnt_chk = 0;
        for (uint32_t l = 0; l < vp.n_layers; ++l) {
            const auto& d = vp.layers[l];
            VkDeviceSize lb = wup(static_cast<VkDeviceSize>(vh) * sizeof(float)) * 4u; // ln1_w/b, ln2_w/b
            if (d.wqkv.data) {
                lb += wup(static_cast<VkDeviceSize>(3u * vh) * tensor_row_bytes(d.wqkv.type, vh));
                if (d.qkvb.data) lb += wup(static_cast<VkDeviceSize>(3u * vh) * sizeof(float));
            } else {
                lb += wup(static_cast<VkDeviceSize>(vh) * tensor_row_bytes(d.wq.type, vh));
                lb += wup(static_cast<VkDeviceSize>(vh) * tensor_row_bytes(d.wk.type, vh));
                lb += wup(static_cast<VkDeviceSize>(vh) * tensor_row_bytes(d.wv.type, vh));
                if (d.qb.data) lb += wup(static_cast<VkDeviceSize>(vh) * sizeof(float));
                if (d.kb.data) lb += wup(static_cast<VkDeviceSize>(vh) * sizeof(float));
                if (d.vb.data) lb += wup(static_cast<VkDeviceSize>(vh) * sizeof(float));
            }
            lb += wup(static_cast<VkDeviceSize>(vh) * tensor_row_bytes(d.wo.type, vh));
            if (d.ob.data) lb += wup(static_cast<VkDeviceSize>(vh) * sizeof(float));
            lb += wup(static_cast<VkDeviceSize>(vff) * tensor_row_bytes(d.fc1_w.type, vh));
            if (d.fc1_b.data) lb += wup(static_cast<VkDeviceSize>(vff) * sizeof(float));
            lb += wup(static_cast<VkDeviceSize>(vh) * tensor_row_bytes(d.fc2_w.type, vff));
            if (d.fc2_b.data) lb += wup(static_cast<VkDeviceSize>(vh) * sizeof(float));
            if (d.ds_fc1_w.data && ds_cnt_chk < n_ds_actual) {
                lb += wup(static_cast<VkDeviceSize>(m_dim) * sizeof(float)) * 2u;
                lb += wup(static_cast<VkDeviceSize>(d.ds_fc1_dim) * tensor_row_bytes(d.ds_fc1_w.type, m_dim));
                if (d.ds_fc1_b.data) lb += wup(static_cast<VkDeviceSize>(d.ds_fc1_dim) * sizeof(float));
                lb += wup(static_cast<VkDeviceSize>(vp.llm_hidden_dim) * tensor_row_bytes(d.ds_fc2_w.type, d.ds_fc1_dim));
                if (d.ds_fc2_b.data) lb += wup(static_cast<VkDeviceSize>(vp.llm_hidden_dim) * sizeof(float));
                ++ds_cnt_chk;
            }
            if (lb > max_layer_bytes) max_layer_bytes = lb;
        }
        if (max_layer_bytes == 0 || max_layer_bytes > max_storage_buffer_range_ || max_layer_bytes > 128ULL * 1024ULL * 1024ULL) {
            return false;
        }

        // Compute GPU-resident activation buffer (kept on GPU across all 24-27 layers!)
        const VkDeviceSize tok_bytes = aup(static_cast<VkDeviceSize>(N) * vh * sizeof(float));
        const size_t work_elems = std::max<size_t>({
            static_cast<size_t>(N) * vff,
            has_fused_qkv ? (static_cast<size_t>(N) * 3ULL * vh) : size_t(0),
            static_cast<size_t>(n_out) * max_ds_fc1,
            static_cast<size_t>(n_out) * vh * m2
        });
        const VkDeviceSize work_bytes   = aup(static_cast<VkDeviceSize>(work_elems) * sizeof(float));
        const VkDeviceSize tmp_bytes    = has_quant_linear
            ? aup(static_cast<VkDeviceSize>(std::max<size_t>(static_cast<size_t>(N) * std::max(vh, vff),
                                                             static_cast<size_t>(n_out) * std::max(vp.llm_hidden_dim, max_ds_fc1))) * sizeof(float))
            : 0;
        const VkDeviceSize ds_one_bytes = (n_ds_actual > 0 && vp.llm_hidden_dim > 0)
            ? aup(static_cast<VkDeviceSize>(n_out) * vp.llm_hidden_dim * sizeof(float))
            : 0;

        VkDeviceSize off = 0;
        const VkDeviceSize off_x    = off; off += tok_bytes;
        const VkDeviceSize off_norm = off; off += tok_bytes;
        const VkDeviceSize off_q    = off; off += tok_bytes;
        const VkDeviceSize off_k    = off; off += tok_bytes;
        const VkDeviceSize off_v    = off; off += tok_bytes;
        const VkDeviceSize off_work = off; off += work_bytes;
        const VkDeviceSize off_tmp  = off; off += tmp_bytes;
        const VkDeviceSize off_ds   = off; off += ds_one_bytes * n_ds_actual;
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

        constexpr uint32_t kMaxLayerSets = 32u;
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
        const size_t x_in_bytes = static_cast<size_t>(N) * vh * sizeof(float);
        std::memcpy(act_base + off_x, vp.x_inout, x_in_bytes);
        flush_buffer(act_buf, off_x, x_in_bytes);

        const VkBuffer ab = act_buf.buf;
        const VkBuffer db = dummy_buf_.buf;
        const VkDeviceSize dsz = dummy_buf_.size;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));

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

        auto emit_ln = [&](VkDescriptorSet ds, const VitBoundWeight& b, uint32_t m_cnt, uint32_t dim) -> bool {
            if (!ds) return false;
            NormPushHost npc { m_cnt, dim, vp.ln_eps, b.valid ? 1u : 0u };
            fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layernorm_);
            fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &ds, 0, nullptr);
            fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(npc), &npc);
            fn_.cmd_dispatch(cmd_buf_, m_cnt, 1, 1);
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
            MatmulPushHost mpc { 0u, m_cnt, op.out_dim, op.in_dim, 0u, 0u };
            fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
            fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &op.ds_main, 0, nullptr);
            fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(mpc), &mpc);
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
            if (epilogue == 3u && op.ds_gelu) {
                emit_bar();
                ElemPushHost epc { tot, 1u };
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

        uint32_t ds_idx = 0;
        for (uint32_t l = 0; l < vp.n_layers; ++l) {
            const auto& d = vp.layers[l];
            VkDeviceSize w_cur = 0;
            uint32_t s_cur = 0;
            auto next_ds = [&]() -> VkDescriptorSet { return sets[s_cur++]; };
            auto stage = [&](const void* src, VkDeviceSize raw_bytes, TensorType t, VitBoundWeight& out_w) -> bool {
                out_w = {};
                if (!src || raw_bytes == 0) return true;
                const VkDeviceSize pad = wup(raw_bytes);
                if (w_cur + pad > layer_slab.size) return false;
                std::memcpy(slab_base + w_cur, src, static_cast<size_t>(raw_bytes));
                out_w.buf = layer_slab.buf;
                out_w.bind_off = w_cur;
                out_w.range = pad;
                out_w.inner_off = 0u;
                out_w.type = t;
                out_w.valid = true;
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

            gl.ds_ln1 = bind_ln(gl.ln1_w, gl.ln1_b, off_x, tok_bytes, off_norm, tok_bytes);
            if (gl.has_wqkv) {
                bind_lin(gl.wqkv, off_norm, tok_bytes, off_work, work_bytes, false, false);
                gl.ds_qkv_split = next_ds();
                write_ds(gl.ds_qkv_split, ab, off_work, work_bytes, ab, off_q, tok_bytes,
                         ab, off_k, tok_bytes, ab, off_v, tok_bytes);
            } else {
                bind_lin(gl.wq, off_norm, tok_bytes, off_q, tok_bytes, false, false);
                bind_lin(gl.wk, off_norm, tok_bytes, off_k, tok_bytes, false, false);
                bind_lin(gl.wv, off_norm, tok_bytes, off_v, tok_bytes, false, false);
            }
            gl.ds_attn = next_ds();
            write_ds(gl.ds_attn, ab, off_q, tok_bytes, ab, off_k, tok_bytes,
                     ab, off_v, tok_bytes, ab, off_norm, tok_bytes);
            bind_lin(gl.wo, off_norm, tok_bytes, off_x, tok_bytes, true, false);
            gl.ds_ln2 = bind_ln(gl.ln2_w, gl.ln2_b, off_x, tok_bytes, off_norm, tok_bytes);
            bind_lin(gl.fc1, off_norm, tok_bytes, off_work, work_bytes, false, true);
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
            bool rec_ok = emit_ln(gl.ds_ln1, gl.ln1_b, N, vh);
            if (rec_ok) {
                emit_bar();
                if (gl.has_wqkv) {
                    rec_ok = emit_lin(gl.wqkv, N, 1u);
                    if (rec_ok) {
                        emit_bar();
                        VitQkvRope2DPushHost qpc { N, nh, hd, vp.pos_w, merge, vp.use_rope_2d ? 1u : 0u };
                        fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_vit_qkv_rope2d_);
                        fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &gl.ds_qkv_split, 0, nullptr);
                        fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(qpc), &qpc);
                        fn_.cmd_dispatch(cmd_buf_, nh, N, 1);
                        emit_bar();
                    }
                } else {
                    rec_ok = emit_lin(gl.wq, N, 1u) && emit_lin(gl.wk, N, 1u) && emit_lin(gl.wv, N, 1u);
                    if (rec_ok) emit_bar();
                }
            }
            if (rec_ok) {
                VitAttnPushHost apc { N, nh, hd, attn_scale };
                fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_vit_bidir_attn_);
                fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &gl.ds_attn, 0, nullptr);
                fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(apc), &apc);
                fn_.cmd_dispatch(cmd_buf_, nh, (N + 7u) / 8u, 1);
                emit_bar();
                rec_ok = emit_lin(gl.wo, N, 2u);
            }
            if (rec_ok) { emit_bar(); rec_ok = emit_ln(gl.ds_ln2, gl.ln2_b, N, vh); }
            if (rec_ok) { emit_bar(); rec_ok = emit_lin(gl.fc1, N, 3u); }
            if (rec_ok) { emit_bar(); rec_ok = emit_lin(gl.fc2, N, 2u); }
            if (rec_ok && gl.has_ds) {
                emit_bar();
                rec_ok = emit_ln(gl.ds_merger_ln, gl.ds_norm_b, n_out, m_dim);
                if (rec_ok) { emit_bar(); rec_ok = emit_lin(gl.ds_fc1, n_out, 3u); }
                if (rec_ok) { emit_bar(); rec_ok = emit_lin(gl.ds_fc2, n_out, 1u); }
            }
            if (rec_ok && l + 1u == vp.n_layers && !vp.post_ln_w.data) {
                emit_host_read_barrier();
            }
            if (!rec_ok || fn_.end_cmd_buf(cmd_buf_) != VK_SUCCESS || !submit_and_wait()) {
                cleanup_stream();
                return false;
            }
        }

        if (vp.post_ln_w.data) {
            VkDeviceSize w_cur = 0;
            VitBoundWeight pw {}, pb {};
            const VkDeviceSize wb = static_cast<VkDeviceSize>(vh) * sizeof(float);
            const VkDeviceSize wpad = wup(wb);
            std::memcpy(slab_base + w_cur, vp.post_ln_w.data, static_cast<size_t>(wb));
            pw = { layer_slab.buf, w_cur, wpad, 0u, TensorType::F32, true };
            w_cur += wpad;
            if (vp.post_ln_b.data) {
                std::memcpy(slab_base + w_cur, vp.post_ln_b.data, static_cast<size_t>(wb));
                pb = { layer_slab.buf, w_cur, wpad, 0u, TensorType::F32, true };
                w_cur += wpad;
            }
            flush_buffer(layer_slab, 0, w_cur);
            write_ds(sets[0], ab, off_x, tok_bytes, pw.buf, pw.bind_off, pw.range,
                     pb.valid ? pb.buf : db, pb.valid ? pb.bind_off : 0, pb.valid ? pb.range : dsz,
                     ab, off_x, tok_bytes);
            fn_.reset_cmd_buf(cmd_buf_, 0);
            if (fn_.begin_cmd_buf(cmd_buf_, &bi) != VK_SUCCESS ||
                !emit_ln(sets[0], pb, N, vh)) {
                cleanup_stream();
                return false;
            }
            emit_host_read_barrier();
            if (fn_.end_cmd_buf(cmd_buf_) != VK_SUCCESS || !submit_and_wait()) {
                cleanup_stream();
                return false;
            }
        }

        invalidate_buffer(act_buf, off_x, x_in_bytes);
        std::memcpy(vp.x_inout, act_base + off_x, x_in_bytes);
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
