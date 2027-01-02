    // ── Whole-Graph Resident Single-VkCommandBuffer ViT Vision Encoder ─────
    // Executes optional Head Patch Projection -> all 12-27 ViT Transformer blocks
    // (+ optional MiniCPM-V 4.7 Intra-ViT 2x2 Window Merger + optional Qwen3-VL DeepStack
    // mergers) -> Post-LN -> optional Trailing Spatial-Merge Multimodal Projector
    // in a SINGLE `VkCommandBuffer` submission with zero intermediate CPU-GPU sync!

    void destroy_vit_graph_slot(VitGraphSlot& s) noexcept {
        std::vector<GpuBuffer> old_slabs = std::move(s.weight_slabs);
        GpuBuffer old_act = s.act_buf;
        VkDescriptorPool old_pool = s.desc_pool;
        s = VitGraphSlot{};
        if (device_) {
            if (fn_.device_wait_idle) fn_.device_wait_idle(device_);
            if (old_pool) fn_.destroy_desc_pool(device_, old_pool, nullptr);
            destroy_buffer(old_act);
            for (auto& sb : old_slabs) destroy_buffer(sb);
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
            case TensorType::Q4_1:
            case TensorType::Q5_0:
            case TensorType::Q5_1:
                return (pipe_q_extra_32_ != VK_NULL_HANDLE && (in_dim % 32u) == 0u);
            case TensorType::Q2_K:
            case TensorType::Q3_K:
            case TensorType::Q5_K:
            case TensorType::IQ4_XS:
                return (pipe_q_extra_256_ != VK_NULL_HANDLE && (in_dim % 256u) == 0u);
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
        const uint32_t cap_end_n = s.has_win_merger ? ((cap_n + 3u) / 4u) : cap_n;
        const uint32_t m2_p      = s.has_proj ? std::max<uint32_t>(1u, s.proj_merge * s.proj_merge) : 1u;
        const uint32_t cap_proj_out = s.has_proj ? ((cap_end_n + m2_p - 1u) / m2_p) : 0u;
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
            static_cast<size_t>(cap_n_out) * s.vh * m2,
            s.has_patch ? (static_cast<size_t>(cap_n) * s.patch_in_dim) : size_t(0),
            s.has_win_merger ? (static_cast<size_t>(cap_end_n) * s.wm_ds_ffn_dim) : size_t(0),
            (s.has_proj && s.proj_up_dim > 0u) ? (static_cast<size_t>(cap_proj_out) * s.proj_up_dim) : size_t(0)
        });
        const VkDeviceSize work_bytes = aup(static_cast<VkDeviceSize>(work_elems) * sizeof(float));
        const size_t tmp_elems = std::max<size_t>({
            static_cast<size_t>(cap_n) * std::max(s.vh, s.vff),
            static_cast<size_t>(cap_n_out) * std::max(s.llm_h, s.max_ds_fc1_dim),
            static_cast<size_t>(cap_end_n) * s.wm_ds_ffn_dim,
            static_cast<size_t>(cap_proj_out) * std::max(s.llm_h, s.proj_up_dim)
        });
        const VkDeviceSize tmp_bytes    = s.has_quant_linear ? aup(static_cast<VkDeviceSize>(tmp_elems) * sizeof(float)) : 0;
        const VkDeviceSize ds_one_bytes = (s.n_ds_actual > 0 && s.llm_h > 0)
            ? aup(static_cast<VkDeviceSize>(cap_n_out) * s.llm_h * sizeof(float))
            : 0;
        const VkDeviceSize proj_bytes   = (s.has_proj && s.llm_h > 0)
            ? aup(static_cast<VkDeviceSize>(cap_proj_out) * s.llm_h * sizeof(float))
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
        s.off_proj = off; off += proj_bytes;
        s.tok_bytes    = tok_bytes;
        s.work_bytes   = work_bytes;
        s.tmp_bytes    = tmp_bytes;
        s.ds_one_bytes = ds_one_bytes;
        s.proj_bytes   = proj_bytes;

        if (off == 0 || off > max_storage_buffer_range_ || off > 128ULL * 1024ULL * 1024ULL) {
            return false;
        }
        if (!create_host_buffer(s.act_buf, off)) return false;

        const uint32_t max_sets = s.n_layers * 26u + 64u;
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

        auto bind_spatial = [&](VkDeviceSize src_off, VkDeviceSize src_rng,
                                VkDeviceSize dst_off, VkDeviceSize dst_rng) -> VkDescriptorSet {
            VkDescriptorSet ds = next_ds();
            write_ds(ds, ab, src_off, src_rng, db, 0, dsz, db, 0, dsz, ab, dst_off, dst_rng);
            return ds;
        };

        auto bind_lin = [&](VitLinearOp& op,
                            VkDeviceSize x_off, VkDeviceSize x_rng,
                            VkDeviceSize y_off, VkDeviceSize y_rng,
                            bool need_residual, bool need_act) {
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
                if (need_act) {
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

        if (s.has_patch) {
            const VkDeviceSize patch_dst = (s.patch_reorder > 1u) ? s.off_norm : s.off_x;
            bind_lin(s.patch_w, s.off_work, work_bytes, patch_dst, tok_bytes, /*res=*/s.has_pos_embd, false);
            if (s.has_patch_w1) {
                bind_lin(s.patch_w1, s.off_work, work_bytes, patch_dst, tok_bytes, /*res=*/true, false);
            }
            if (s.patch_reorder > 1u) {
                s.ds_patch_perm = bind_spatial(s.off_norm, tok_bytes, s.off_x, tok_bytes);
            }
        }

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

            bind_lin(gl.wo,  s.off_norm, tok_bytes, s.off_x,    tok_bytes,  /*res=*/true,  /*act=*/false);
            gl.ds_ln2 = bind_ln(gl.ln2_w, gl.ln2_b, s.off_x, tok_bytes, s.off_norm, tok_bytes);
            bind_lin(gl.fc1, s.off_norm, tok_bytes, s.off_work, work_bytes, /*res=*/false, /*act=*/true);
            bind_lin(gl.fc2, s.off_work, work_bytes, s.off_x,   tok_bytes,  /*res=*/true,  /*act=*/false);

            if (gl.has_ds && ds_idx < s.n_ds_actual) {
                const VkDeviceSize dst_ds_off = s.off_ds + static_cast<VkDeviceSize>(ds_idx) * ds_one_bytes;
                gl.ds_merger_ln = bind_ln(gl.ds_norm_w, gl.ds_norm_b, s.off_x, tok_bytes, s.off_work, work_bytes);
                const VkDeviceSize ds_mid_req = aup(static_cast<VkDeviceSize>(cap_n_out) * gl.ds_fc1_dim * sizeof(float));
                const VkDeviceSize qkv_span   = 3ULL * tok_bytes;
                if (ds_mid_req > qkv_span) return false;
                bind_lin(gl.ds_fc1, s.off_work, work_bytes, s.off_q, qkv_span, /*res=*/false, /*act=*/true);
                bind_lin(gl.ds_fc2, s.off_q, qkv_span, dst_ds_off, ds_one_bytes, /*res=*/false, /*act=*/false);
                ++ds_idx;
            }
        }
        if (s.has_win_merger) {
            s.ds_win_perm = bind_spatial(s.off_x, tok_bytes, s.off_norm, tok_bytes);
            s.ds_win_ln1  = bind_ln(s.wm_ln1_w, s.wm_ln1_b, s.off_norm, tok_bytes, s.off_x, tok_bytes);
            bind_lin(s.wm_wq, s.off_x, tok_bytes, s.off_q, tok_bytes, false, false);
            bind_lin(s.wm_wk, s.off_x, tok_bytes, s.off_k, tok_bytes, false, false);
            bind_lin(s.wm_wv, s.off_x, tok_bytes, s.off_v, tok_bytes, false, false);
            s.ds_win_attn = next_ds();
            write_ds(s.ds_win_attn, ab, s.off_q, tok_bytes, ab, s.off_k, tok_bytes,
                     ab, s.off_v, tok_bytes, ab, s.off_x, tok_bytes);
            bind_lin(s.wm_wo, s.off_x, tok_bytes, s.off_norm, tok_bytes, /*res=*/true, false);
            s.ds_win_mean = bind_spatial(s.off_norm, tok_bytes, s.off_x, tok_bytes);
            s.ds_win_dsln = bind_ln(s.wm_ds_ln_w, s.wm_ds_ln_b, s.off_norm, tok_bytes, s.off_q, tok_bytes);
            bind_lin(s.wm_ds_up, s.off_q, tok_bytes, s.off_work, work_bytes, false, /*act=*/true);
            bind_lin(s.wm_ds_down, s.off_work, work_bytes, s.off_x, tok_bytes, /*res=*/true, false);
        }
        if (s.post_ln_w.valid) {
            s.ds_post_ln = bind_ln(s.post_ln_w, s.post_ln_b, s.off_x, tok_bytes, s.off_x, tok_bytes);
        }
        if (s.has_proj) {
            VkDeviceSize cat_off = s.off_x;
            if (!s.proj_pre_merged && s.proj_merge > 1u) {
                s.ds_proj_perm = bind_spatial(s.off_x, tok_bytes, s.off_norm, tok_bytes);
                cat_off = s.off_norm;
            }
            VkDeviceSize ln_out = cat_off;
            if (s.proj_ln_w.valid) {
                s.ds_proj_ln = bind_ln(s.proj_ln_w, s.proj_ln_b, cat_off, tok_bytes, s.off_q, tok_bytes);
                ln_out = s.off_q;
            }
            if (s.proj_is_linear) {
                bind_lin(s.proj_lin, ln_out, tok_bytes, s.off_proj, proj_bytes, false, false);
            } else {
                bind_lin(s.proj_up, ln_out, tok_bytes, s.off_work, work_bytes, false, /*act=*/true);
                bind_lin(s.proj_down, s.off_work, work_bytes, s.off_proj, proj_bytes, false, false);
            }
        }

        s.cap_n_tok = cap_n;
        return true;
    }

    bool forward_vit_block_graph(const VitBlockGraphParams& vp) override {
        const bool has_patch = (vp.patch_cols != nullptr && vp.patch_w.data != nullptr && vp.patch_in_dim > 0u);
        const bool has_proj  = (vp.proj_merge > 0u && vp.out_projected != nullptr && vp.llm_hidden_dim > 0u);
        if (!gpu_usable() || !vp.layers || vp.n_layers == 0 || vp.n_tok == 0 ||
            vp.hidden_dim == 0 || vp.ffn_dim == 0 || vp.n_heads == 0 ||
            (!has_patch && !vp.x_inout) || (!has_proj && !vp.x_inout)) {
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
        if (has_patch && vp.patch_reorder_merge > 1u &&
            (vp.pos_w == 0u || vp.pos_h == 0u || vp.pos_w * vp.pos_h != N ||
             (vp.pos_w % vp.patch_reorder_merge) != 0u || (vp.pos_h % vp.patch_reorder_merge) != 0u)) {
            return false;
        }
        if (vp.has_win_merger) {
            if (vp.win_merger_after_layer >= vp.n_layers || vp.pos_w < 2u || vp.pos_h < 2u ||
                (vp.pos_w & 1u) != 0u || (vp.pos_h & 1u) != 0u || vp.pos_w * vp.pos_h != N ||
                vp.win_merger.ds_ffn_dim == 0u) {
                return false;
            }
        }
        const uint32_t end_N = vp.has_win_merger ? (N / 4u) : N;
        const uint32_t end_w = vp.has_win_merger ? (vp.pos_w / 2u) : vp.pos_w;
        const uint32_t end_h = vp.has_win_merger ? (vp.pos_h / 2u) : vp.pos_h;
        const uint32_t m2_p  = has_proj ? (vp.proj_merge * vp.proj_merge) : 1u;
        const uint32_t n_proj_out = (has_proj && (end_N % m2_p) == 0u) ? (end_N / m2_p) : 0u;
        const uint32_t proj_cat_dim = vh * m2_p;
        if (has_proj) {
            if (n_proj_out == 0u) return false;
            if (!vp.proj_pre_merged && vp.proj_merge > 1u &&
                (end_w == 0u || end_h == 0u || end_w * end_h != end_N ||
                 (end_w % vp.proj_merge) != 0u || (end_h % vp.proj_merge) != 0u)) {
                return false;
            }
        }

        std::lock_guard<std::mutex> lk(gpu_mu_);
        if (!ensure_compute_pipelines_locked() || device_lost_.load(std::memory_order_relaxed)) {
            return false;
        }
        const bool need_spatial_win = (has_patch && vp.patch_reorder_merge > 1u) ||
                                      vp.has_win_merger ||
                                      (has_proj && !vp.proj_pre_merged && vp.proj_merge > 1u);
        if (!pipe_layernorm_ || !pipe_vit_bidir_attn_ || !pipe_f16_bf16_gemm_ ||
            (need_spatial_win && !pipe_vit_spatial_win_)) {
            return false;
        }

        const uint32_t merge = std::max(1u, vp.spatial_merge);
        const uint32_t m2    = merge * merge;
        const uint32_t n_out = (N % m2 == 0u) ? (N / m2) : 0u;
        const uint32_t m_dim = vh * m2;
        const uint32_t req_ds = (vp.out_deepstack != nullptr) ? vp.n_deepstack_layers : 0u;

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

        if (has_patch) {
            if (!chk_lin_ref(vp.patch_w, vp.patch_b, vh, vp.patch_in_dim)) return false;
            if (vp.patch_w1.data && !chk_lin_ref(vp.patch_w1, {}, vh, vp.patch_in_dim)) return false;
        }
        if (vp.has_win_merger) {
            const auto& wm = vp.win_merger;
            const uint32_t cat_d = vh * 4u;
            if (!chk_f32_vec(wm.ln1_w, vh, true) || !chk_f32_vec(wm.ln1_b, vh, false) ||
                !chk_lin_ref(wm.wq, wm.qb, vh, vh) ||
                !chk_lin_ref(wm.wk, wm.kb, vh, vh) ||
                !chk_lin_ref(wm.wv, wm.vb, vh, vh) ||
                !chk_lin_ref(wm.wo, wm.ob, vh, vh) ||
                !chk_f32_vec(wm.ds_ln_w, cat_d, true) || !chk_f32_vec(wm.ds_ln_b, cat_d, false) ||
                !chk_lin_ref(wm.ds_up_w, wm.ds_up_b, wm.ds_ffn_dim, cat_d) ||
                !chk_lin_ref(wm.ds_down_w, wm.ds_down_b, vh, wm.ds_ffn_dim)) {
                return false;
            }
        }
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
        if (has_proj) {
            if (vp.proj_ln_w.data) {
                if (!chk_f32_vec(vp.proj_ln_w, proj_cat_dim, true) ||
                    !chk_f32_vec(vp.proj_ln_b, proj_cat_dim, false)) {
                    return false;
                }
            }
            if (vp.proj_linear_w.data) {
                if (!chk_lin_ref(vp.proj_linear_w, vp.proj_linear_b, vp.llm_hidden_dim, proj_cat_dim)) return false;
            } else {
                if (!vp.proj_up_w.data || !vp.proj_down_w.data || vp.proj_up_dim == 0u ||
                    !chk_lin_ref(vp.proj_up_w, vp.proj_up_b, vp.proj_up_dim, proj_cat_dim) ||
                    !chk_lin_ref(vp.proj_down_w, vp.proj_down_b, vp.llm_hidden_dim, vp.proj_up_dim)) {
                    return false;
                }
            }
        }

        const void* key_ln1   = vp.layers[0].ln1_w.data;
        const void* key_post  = vp.post_ln_w.data;
        const void* key_patch = has_patch ? vp.patch_w.data : nullptr;
        const void* key_proj  = has_proj ? (vp.proj_linear_w.data ? vp.proj_linear_w.data : vp.proj_down_w.data) : nullptr;
        const uint32_t eff_llm_h = (n_ds_actual > 0 || has_proj) ? vp.llm_hidden_dim : 0u;
        const bool has_pos = (has_patch && vp.pos_embd_host != nullptr);

        // On non-zero-copy mobile GPUs (e.g. Adreno without VK_EXT_external_memory_host), copying an
        // oversized (> 256 MB) 24-27L F16 mmproj (e.g. 781 MB Qwen3-VL / 1,058 MB MiniCPM-V-4.7) into
        // monolithic GPU slabs bloats Dirty RAM by +800 MB and triggers OS page-cache eviction.
        // Instead, stream one stage/layer at a time (~32-80 MB reusable slab) while keeping all ViT
        // activations, merger, projector & DeepStack outputs 100% GPU-resident -> +0 MB persistent RAM!
        if (mmap_regions_.empty() && total_w > 256ULL * 1024ULL * 1024ULL) {
            return run_vit_streaming_layers_locked(
                vp, N, vh, vff, nh, hd, merge, m2, n_out, m_dim,
                has_fused_qkv, has_quant_linear, n_ds_actual, max_ds_fc1,
                has_patch, has_pos, has_proj, end_N, n_proj_out, proj_cat_dim);
        }

        // Lookup or populate 2-slot LRU ViT graph cache (handles LFM2.5 pre/post-merger 2-stage ViT w/ 0 thrashing!)
        VitGraphSlot* slot = nullptr;
        for (auto& cand : vit_slots_) {
            if (cand.valid &&
                cand.first_ln1_ptr   == key_ln1 &&
                cand.post_ln_ptr    == key_post &&
                cand.patch_w_ptr     == key_patch &&
                cand.proj_w_ptr      == key_proj &&
                cand.n_layers        == vp.n_layers &&
                cand.vh              == vh &&
                cand.vff             == vff &&
                cand.nh              == nh &&
                cand.n_ds            == n_ds_actual &&
                cand.llm_h           == eff_llm_h &&
                cand.has_patch       == has_patch &&
                cand.has_pos_embd    == has_pos &&
                cand.patch_reorder   == (has_patch ? vp.patch_reorder_merge : 1u) &&
                cand.has_win_merger  == vp.has_win_merger &&
                cand.win_after_layer == (vp.has_win_merger ? vp.win_merger_after_layer : 0u) &&
                cand.has_proj        == has_proj &&
                cand.proj_merge      == (has_proj ? vp.proj_merge : 0u) &&
                cand.proj_pre_merged == (has_proj && vp.proj_pre_merged)) {
                slot = &cand;
                break;
            }
        }

        auto estimate_vit_act_bytes = [&](uint32_t req_n) -> VkDeviceSize {
            const uint32_t cap_n = std::max<uint32_t>(req_n, 64u);
            const uint32_t cap_n_out = (cap_n + m2 - 1u) / m2;
            const uint32_t cap_end_n = vp.has_win_merger ? ((cap_n + 3u) / 4u) : cap_n;
            const uint32_t cap_proj_out = has_proj ? ((cap_end_n + m2_p - 1u) / m2_p) : 0u;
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
                static_cast<size_t>(cap_n_out) * vh * m2,
                has_patch ? (static_cast<size_t>(cap_n) * vp.patch_in_dim) : size_t(0),
                vp.has_win_merger ? (static_cast<size_t>(cap_end_n) * vp.win_merger.ds_ffn_dim) : size_t(0),
                (has_proj && vp.proj_up_dim > 0u) ? (static_cast<size_t>(cap_proj_out) * vp.proj_up_dim) : size_t(0)
            });
            const VkDeviceSize work_b = aup(static_cast<VkDeviceSize>(w_el) * sizeof(float));
            const size_t tmp_el = std::max<size_t>({
                static_cast<size_t>(cap_n) * std::max(vh, vff),
                static_cast<size_t>(cap_n_out) * std::max(eff_llm_h, max_ds_fc1),
                static_cast<size_t>(cap_end_n) * (vp.has_win_merger ? vp.win_merger.ds_ffn_dim : 0u),
                static_cast<size_t>(cap_proj_out) * std::max(eff_llm_h, vp.proj_up_dim)
            });
            const VkDeviceSize tmp_b = has_quant_linear ? aup(static_cast<VkDeviceSize>(tmp_el) * sizeof(float)) : 0;
            const VkDeviceSize ds_b = (n_ds_actual > 0 && eff_llm_h > 0)
                ? aup(static_cast<VkDeviceSize>(cap_n_out) * eff_llm_h * sizeof(float)) * n_ds_actual
                : 0;
            const VkDeviceSize pr_b = (has_proj && eff_llm_h > 0)
                ? aup(static_cast<VkDeviceSize>(cap_proj_out) * eff_llm_h * sizeof(float))
                : 0;
            return 5ULL * tok_b + work_b + tmp_b + ds_b + pr_b;
        };

        if (!slot) {
            const VkDeviceSize est_slot_dirty = dirty_upload_w + estimate_vit_act_bytes(N);
            if (vp.gpu_budget_bytes > 0 && est_slot_dirty > vp.gpu_budget_bytes) {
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
            slot->llm_h            = eff_llm_h;
            slot->max_ds_fc1_dim   = max_ds_fc1;
            slot->has_fused_qkv    = has_fused_qkv;
            slot->has_quant_linear = has_quant_linear;
            slot->has_patch        = has_patch;
            slot->has_patch_w1     = has_patch && (vp.patch_w1.data != nullptr);
            slot->has_pos_embd     = has_pos;
            slot->patch_in_dim     = has_patch ? vp.patch_in_dim : 0u;
            slot->patch_reorder    = has_patch ? vp.patch_reorder_merge : 1u;
            slot->has_win_merger   = vp.has_win_merger;
            slot->win_after_layer  = vp.has_win_merger ? vp.win_merger_after_layer : 0u;
            slot->wm_ds_ffn_dim    = vp.has_win_merger ? vp.win_merger.ds_ffn_dim : 0u;
            slot->has_proj         = has_proj;
            slot->proj_is_linear   = has_proj && (vp.proj_linear_w.data != nullptr);
            slot->proj_pre_merged  = has_proj && vp.proj_pre_merged;
            slot->proj_gelu_erf    = has_proj && vp.proj_gelu_erf;
            slot->proj_merge       = has_proj ? vp.proj_merge : 0u;
            slot->proj_up_dim      = (has_proj && !slot->proj_is_linear) ? vp.proj_up_dim : 0u;
            slot->layers.resize(vp.n_layers);

            bool ok = true;
            if (has_patch) {
                ok = up_lin(vp.patch_w, vp.patch_b, vh, vp.patch_in_dim, slot->patch_w);
                if (ok && slot->has_patch_w1) {
                    ok = up_lin(vp.patch_w1, {}, vh, vp.patch_in_dim, slot->patch_w1);
                }
            }
            if (ok && vp.has_win_merger) {
                const auto& wm = vp.win_merger;
                const uint32_t cat_d = vh * 4u;
                ok = up_vec(wm.ln1_w, vh, slot->wm_ln1_w) &&
                     up_vec(wm.ln1_b, vh, slot->wm_ln1_b) &&
                     up_lin(wm.wq, wm.qb, vh, vh, slot->wm_wq) &&
                     up_lin(wm.wk, wm.kb, vh, vh, slot->wm_wk) &&
                     up_lin(wm.wv, wm.vb, vh, vh, slot->wm_wv) &&
                     up_lin(wm.wo, wm.ob, vh, vh, slot->wm_wo) &&
                     up_vec(wm.ds_ln_w, cat_d, slot->wm_ds_ln_w) &&
                     up_vec(wm.ds_ln_b, cat_d, slot->wm_ds_ln_b) &&
                     up_lin(wm.ds_up_w, wm.ds_up_b, wm.ds_ffn_dim, cat_d, slot->wm_ds_up) &&
                     up_lin(wm.ds_down_w, wm.ds_down_b, vh, wm.ds_ffn_dim, slot->wm_ds_down);
            }
            uint32_t ds_seen = 0;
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
            if (ok && has_proj) {
                if (vp.proj_ln_w.data) {
                    ok = up_vec(vp.proj_ln_w, proj_cat_dim, slot->proj_ln_w) &&
                         up_vec(vp.proj_ln_b, proj_cat_dim, slot->proj_ln_b);
                }
                if (ok) {
                    if (slot->proj_is_linear) {
                        ok = up_lin(vp.proj_linear_w, vp.proj_linear_b, vp.llm_hidden_dim, proj_cat_dim, slot->proj_lin);
                    } else {
                        ok = up_lin(vp.proj_up_w, vp.proj_up_b, vp.proj_up_dim, proj_cat_dim, slot->proj_up) &&
                             up_lin(vp.proj_down_w, vp.proj_down_b, vp.llm_hidden_dim, vp.proj_up_dim, slot->proj_down);
                    }
                }
            }
            if (!ok || !rebuild_vit_slot_descriptors(*slot, N, merge)) {
                destroy_vit_graph_slot(*slot);
                return false;
            }
            slot->first_ln1_ptr = key_ln1;
            slot->post_ln_ptr   = key_post;
            slot->patch_w_ptr   = key_patch;
            slot->proj_w_ptr    = key_proj;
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

        auto* act_base = static_cast<uint8_t*>(slot->act_buf.mapped);
        if (has_patch) {
            const size_t cols_bytes = static_cast<size_t>(N) * vp.patch_in_dim * sizeof(float);
            std::memcpy(act_base + slot->off_work, vp.patch_cols, cols_bytes);
            flush_buffer(slot->act_buf, slot->off_work, cols_bytes);
            if (vp.pos_embd_host) {
                const VkDeviceSize pos_dst = (vp.patch_reorder_merge > 1u) ? slot->off_norm : slot->off_x;
                const size_t pos_bytes = static_cast<size_t>(N) * vh * sizeof(float);
                std::memcpy(act_base + pos_dst, vp.pos_embd_host, pos_bytes);
                flush_buffer(slot->act_buf, pos_dst, pos_bytes);
            }
        } else {
            const size_t x_in_bytes = static_cast<size_t>(N) * vh * sizeof(float);
            std::memcpy(act_base + slot->off_x, vp.x_inout, x_in_bytes);
            flush_buffer(slot->act_buf, slot->off_x, x_in_bytes);
        }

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

        auto emit_ln_eps = [&](VkDescriptorSet ds, const VitBoundWeight& w, const VitBoundWeight& b,
                               uint32_t m_cnt, uint32_t dim, float eps_v) -> bool {
            if (!ds || w.inner_off != 0u || (b.valid && b.inner_off != 0u)) return false;
            NormPushHost npc { m_cnt, dim, eps_v, b.valid ? 1u : 0u };
            fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layernorm_);
            fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &ds, 0, nullptr);
            fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(npc), &npc);
            fn_.cmd_dispatch(cmd_buf_, m_cnt, 1, 1);
            return true;
        };
        auto emit_ln = [&](VkDescriptorSet ds, const VitBoundWeight& w, const VitBoundWeight& b,
                           uint32_t m_cnt, uint32_t dim) -> bool {
            return emit_ln_eps(ds, w, b, m_cnt, dim, vp.ln_eps);
        };

        auto emit_spatial = [&](VkDescriptorSet ds, uint32_t op, uint32_t n_elems,
                                uint32_t pw, uint32_t sc) -> bool {
            if (!ds) return false;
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
            // `epilogue`: 0 = raw, 1 = +bias, 2 = (+bias)+residual, 3 = +bias+GELU_TANH, 4 = +bias+GELU_ERF
            if (is_float_vit_type(op.w.type)) {
                uint32_t eff_ep = epilogue;
                if (eff_ep == 1u && !op.b.valid) eff_ep = 0u;
                const uint32_t packed_ep = (eff_ep & 7u) | (op.b.valid ? 8u : 0u);
                FloatGemmPushHost fpc {
                    op.w.inner_off, m_cnt, op.out_dim, op.in_dim,
                    0u, 0u, op.b.valid ? (op.b.inner_off >> 2) : 0u,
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

            if (is_extra_quant_type(op.w.type)) {
                QuantExtraPushHost xpc { op.w.inner_off, m_cnt, op.out_dim, op.in_dim, 0u, 0u, static_cast<uint32_t>(op.w.type) };
                fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
                fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &op.ds_main, 0, nullptr);
                fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(xpc), &xpc);
            } else {
                MatmulPushHost mpc { op.w.inner_off, m_cnt, op.out_dim, op.in_dim, 0u, 0u };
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

        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));
        uint32_t scale_bits = 0;
        std::memcpy(&scale_bits, &attn_scale, sizeof(uint32_t));
        bool rec_ok = true;

        // 0. Optional Fused Head Patch Projection
        if (slot->has_patch) {
            rec_ok = emit_lin(slot->patch_w, N, slot->has_pos_embd ? 2u : 1u);
            emit_bar();
            if (rec_ok && slot->has_patch_w1) {
                rec_ok = emit_lin(slot->patch_w1, N, 2u);
                emit_bar();
            }
            if (rec_ok && slot->patch_reorder > 1u) {
                rec_ok = emit_spatial(slot->ds_patch_perm, 0u, N * vh, vp.pos_w, slot->patch_reorder);
                emit_bar();
            }
        }

        uint32_t cur_N = N;
        uint32_t cur_w = vp.pos_w;
        for (uint32_t l = 0; l < slot->n_layers && rec_ok; ++l) {
            const auto& gl = slot->layers[l];

            rec_ok = emit_ln(gl.ds_ln1, gl.ln1_w, gl.ln1_b, cur_N, vh);
            if (!rec_ok) break;
            emit_bar();

            if (gl.has_wqkv) {
                rec_ok = emit_lin(gl.wqkv, cur_N, 1u);
                if (!rec_ok) break;
                emit_bar();
                VitQkvRope2DPushHost qpc { cur_N, nh, hd, cur_w, merge, vp.use_rope_2d ? 1u : 0u };
                fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_vit_qkv_rope2d_);
                fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &gl.ds_qkv_split, 0, nullptr);
                fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(qpc), &qpc);
                fn_.cmd_dispatch(cmd_buf_, nh, cur_N, 1);
                emit_bar();
            } else {
                rec_ok = emit_lin(gl.wq, cur_N, 1u) &&
                         emit_lin(gl.wk, cur_N, 1u) &&
                         emit_lin(gl.wv, cur_N, 1u);
                if (!rec_ok) break;
                emit_bar();
            }

            VitAttnPushHost apc { cur_N, nh, hd, attn_scale };
            fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_vit_bidir_attn_);
            fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &gl.ds_attn, 0, nullptr);
            fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(apc), &apc);
            fn_.cmd_dispatch(cmd_buf_, nh, (cur_N + 7u) / 8u, 1);
            emit_bar();

            rec_ok = emit_lin(gl.wo, cur_N, 2u);
            if (!rec_ok) break;
            emit_bar();

            rec_ok = emit_ln(gl.ds_ln2, gl.ln2_w, gl.ln2_b, cur_N, vh);
            if (!rec_ok) break;
            emit_bar();
            rec_ok = emit_lin(gl.fc1, cur_N, 3u);
            if (!rec_ok) break;
            emit_bar();
            rec_ok = emit_lin(gl.fc2, cur_N, 2u);
            if (!rec_ok) break;
            emit_bar();

            if (gl.has_ds) {
                rec_ok = emit_ln(gl.ds_merger_ln, gl.ds_norm_w, gl.ds_norm_b, n_out, m_dim);
                if (!rec_ok) break;
                emit_bar();
                rec_ok = emit_lin(gl.ds_fc1, n_out, 3u);
                if (!rec_ok) break;
                emit_bar();
                rec_ok = emit_lin(gl.ds_fc2, n_out, 1u);
                if (!rec_ok) break;
                emit_bar();
            }

            if (slot->has_win_merger && l == slot->win_after_layer) {
                const uint32_t n_ds_w = cur_N / 4u;
                const uint32_t cat_d  = vh * 4u;
                rec_ok = emit_spatial(slot->ds_win_perm, 0u, cur_N * vh, cur_w, 2u);
                if (!rec_ok) break;
                emit_bar();
                rec_ok = emit_ln(slot->ds_win_ln1, slot->wm_ln1_w, slot->wm_ln1_b, cur_N, vh);
                if (!rec_ok) break;
                emit_bar();
                rec_ok = emit_lin(slot->wm_wq, cur_N, 1u) &&
                         emit_lin(slot->wm_wk, cur_N, 1u) &&
                         emit_lin(slot->wm_wv, cur_N, 1u);
                if (!rec_ok) break;
                emit_bar();
                VitSpatialWinPushHost wpc { 2u, n_ds_w, nh, hd, scale_bits };
                fn_.cmd_bind_pipe(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_vit_spatial_win_);
                fn_.cmd_bind_ds(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &slot->ds_win_attn, 0, nullptr);
                fn_.cmd_push_consts(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(wpc), &wpc);
                fn_.cmd_dispatch(cmd_buf_, nh, n_ds_w, 1);
                emit_bar();
                rec_ok = emit_lin(slot->wm_wo, cur_N, 2u);
                if (!rec_ok) break;
                emit_bar();
                rec_ok = emit_spatial(slot->ds_win_mean, 1u, n_ds_w * vh, 0u, 2u) &&
                         emit_ln(slot->ds_win_dsln, slot->wm_ds_ln_w, slot->wm_ds_ln_b, n_ds_w, cat_d);
                if (!rec_ok) break;
                emit_bar();
                rec_ok = emit_lin(slot->wm_ds_up, n_ds_w, 3u);
                if (!rec_ok) break;
                emit_bar();
                rec_ok = emit_lin(slot->wm_ds_down, n_ds_w, 2u);
                if (!rec_ok) break;
                emit_bar();
                cur_N = n_ds_w;
                cur_w /= 2u;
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
            rec_ok = emit_ln(slot->ds_post_ln, slot->post_ln_w, slot->post_ln_b, cur_N, vh);
            if (rec_ok && slot->has_proj) emit_bar();
        }

        if (rec_ok && slot->has_proj) {
            if (!slot->proj_pre_merged && slot->proj_merge > 1u) {
                rec_ok = emit_spatial(slot->ds_proj_perm, 0u, cur_N * vh, cur_w, slot->proj_merge);
                if (rec_ok) emit_bar();
            }
            if (rec_ok && slot->proj_ln_w.valid) {
                rec_ok = emit_ln_eps(slot->ds_proj_ln, slot->proj_ln_w, slot->proj_ln_b,
                                     n_proj_out, proj_cat_dim, vp.proj_ln_eps);
                if (rec_ok) emit_bar();
            }
            if (rec_ok) {
                if (slot->proj_is_linear) {
                    rec_ok = emit_lin(slot->proj_lin, n_proj_out, slot->proj_lin.b.valid ? 1u : 0u);
                } else {
                    rec_ok = emit_lin(slot->proj_up, n_proj_out, slot->proj_gelu_erf ? 4u : 3u);
                    if (rec_ok) {
                        emit_bar();
                        rec_ok = emit_lin(slot->proj_down, n_proj_out, 1u);
                    }
                }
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

        if (vp.x_inout && (!has_proj || vp.writeback_x_inout)) {
            const size_t x_out_bytes = static_cast<size_t>(cur_N) * vh * sizeof(float);
            invalidate_buffer(slot->act_buf, slot->off_x, x_out_bytes);
            std::memcpy(vp.x_inout, act_base + slot->off_x, x_out_bytes);
        }
        if (has_proj) {
            const size_t proj_out_b = static_cast<size_t>(n_proj_out) * vp.llm_hidden_dim * sizeof(float);
            invalidate_buffer(slot->act_buf, slot->off_proj, proj_out_b);
            std::memcpy(vp.out_projected, act_base + slot->off_proj, proj_out_b);
        }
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
