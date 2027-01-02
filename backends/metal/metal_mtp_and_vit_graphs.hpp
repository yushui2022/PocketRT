// Internal `MetalBackend` Qwen4 MTP & Whole-Graph ViT passes included inside `metal_backend.mm`.
    // Qwen4 Native blk.40 MTP (Multi-Token Prediction) Single-Command-Buffer GPU Pass
    bool forward_qwen4_mtp_graph(const Qwen4MtpRunParams& mp) override {
        if (!graph_ready_ || !graph_desc_.is_qwen4 || !graph_desc_.has_mtp || !is_foreground_.load(std::memory_order_relaxed)) {
            return false;
        }
        if (!mp.kv_cache || !mp.tok_embeds || !mp.h_in || mp.batch_m == 0 || mp.batch_m > graph_max_m_) {
            return false;
        }
        if (mp.kv_cache->is_turbo3_2zone_kv() || mp.kv_cache->has_hot_ring() || mp.kv_cache->is_lastkv_mode()) return false;
        std::lock_guard<std::mutex> lk(gpu_mu_);
        id<MTLBuffer> kv_buf = bind_nocopy_cached(mp.kv_cache->raw_kv_mmap_base(), mp.kv_cache->raw_kv_total_bytes());
        if (!kv_buf) return false;
        id<MTLBuffer> qsa_buf = nil;
        if (graph_desc_.indexer_kpool > 1u && mp.kv_cache->raw_qsa_mmap_base()) {
            qsa_buf = bind_nocopy_cached(mp.kv_cache->raw_qsa_mmap_base(), mp.kv_cache->raw_qsa_total_bytes());
            if (!qsa_buf) return false;
        }

        const auto& gd = graph_desc_;
        const auto& L  = graph_layout_;
        const auto& ml = gd.mtp_layer;
        const uint32_t M      = mp.batch_m;
        const uint32_t h      = gd.hidden_dim;
        const uint32_t hc     = gd.hc_mult;
        const uint32_t hc_dim = hc * h;
        const uint32_t hc_lr  = gd.hc_low_rank;
        const uint32_t nh     = gd.n_heads;
        const uint32_t nkv    = gd.n_kv_heads;
        const uint32_t hd     = gd.head_dim;
        const uint32_t q_dim  = nh * hd;
        const uint32_t kv_dim = nkv * hd;
        const uint32_t ffn    = gd.ffn_dim;
        const uint32_t kv_mode = mp.kv_cache->is_k8v3_kv() ? 3u
                               : (mp.kv_cache->is_turbo3_kv() ? 2u : (mp.kv_cache->is_q4_kv() ? 1u : 0u));
        const uint64_t kv_layer_stride   = mp.kv_cache->raw_kv_layer_stride_bytes();
        const uint64_t kv_v_layer_stride = mp.kv_cache->raw_v_layer_stride_bytes();
        const uint64_t kv_half_bytes     = mp.kv_cache->raw_kv_half_bytes();
        const float base_attn_scale = (gd.attn_scale_override > 0.0f)
            ? gd.attn_scale_override
            : (1.0f / std::sqrt(static_cast<float>(hd)));
        const float attn_scale = (gd.rope_yarn_attn_factor * gd.rope_yarn_attn_factor) * base_attn_scale;
        const int out_slot = tensor_type_to_slot(gd.output_weight.type);

        id<MTLComputePipelineState> gqa_pso       = get_gqa_pso(hd);
        id<MTLComputePipelineState> gqa_flash_pso = (hd == 64u || hd == 128u || hd == 256u) ? get_gqa_flash_pso(hd) : nil;
        id<MTLComputePipelineState> gqa_qsa_pso   = (qsa_buf != nil) ? get_gqa_qsa_pso(hd) : nil;
        if (!gqa_pso || !pso_mtp_eh_concat_) return false;

        auto* sb_bytes = static_cast<uint8_t*>([graph_scratch_ contents]);
        std::memcpy(sb_bytes + L.x,        mp.tok_embeds, size_t(M) * h * sizeof(float));
        std::memcpy(sb_bytes + L.mtp_h_in, mp.h_in,       size_t(M) * hc_dim * sizeof(float));

        auto woff = [&](const GraphTensorRef& ref) -> uint64_t {
            return ref.data ? static_cast<uint64_t>(static_cast<const uint8_t*>(ref.data) - graph_wbase_) : 0ULL;
        };

        @autoreleasepool {
            id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

            id<MTLResource> res_s = graph_scratch_;
            id<MTLResource> res_kv[2]  = { graph_scratch_, kv_buf };
            id<MTLResource> res_qsa[2] = { graph_scratch_, qsa_buf };
            auto barrier     = [&]() { [enc memoryBarrierWithResources:&res_s  count:1]; };
            auto barrier_kv  = [&]() { [enc memoryBarrierWithResources:res_kv  count:2]; };
            auto barrier_qsa = [&]() { [enc memoryBarrierWithResources:res_qsa count:2]; };

            auto enc_linear = [&](const GraphTensorRef& w, size_t x_off, size_t y_off,
                                  uint32_t m_cnt, uint32_t out_d, uint32_t in_d,
                                  uint32_t mode, float scale) {
                MvParamsHost mp_h { woff(w), 0ULL, 0ULL, m_cnt, out_d, in_d, mode, scale, gd.rms_eps };
                const bool is_float_t = (w.type == TensorType::F16 || w.type == TensorType::BF16 || w.type == TensorType::F32);
                const int slot = tensor_type_to_slot(w.type);
                if (m_cnt >= 8u && slot >= 0 && (is_float_t || (in_d % 32u == 0))) {
                    id<MTLComputePipelineState> gp = (m_cnt <= 10u) ? pso_gemm8x32_[slot] : pso_gemm32x32_[slot];
                    [enc setComputePipelineState:gp];
                    [enc setBuffer:graph_wbuf_    offset:0     atIndex:0];
                    [enc setBuffer:graph_scratch_ offset:x_off atIndex:1];
                    [enc setBuffer:graph_scratch_ offset:y_off atIndex:2];
                    [enc setBytes:&mp_h length:sizeof(mp_h) atIndex:3];
                    if (m_cnt <= 10u) {
                        [enc dispatchThreadgroups:MTLSizeMake((out_d + 31u) / 32u, (m_cnt + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    } else {
                        [enc dispatchThreadgroups:MTLSizeMake((out_d + 31u) / 32u, (m_cnt + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                } else {
                    id<MTLComputePipelineState> pso = nil;
                    if      (w.type == TensorType::Q4_0) pso = pso_q4_0_mv_[0];
                    else if (w.type == TensorType::Q4_1) pso = pso_q4_1_mv_[0];
                    else if (w.type == TensorType::Q5_0) pso = pso_q5_0_mv_[0];
                    else if (w.type == TensorType::Q5_1) pso = pso_q5_1_mv_[0];
                    else if (w.type == TensorType::Q8_0) pso = pso_q8_0_mv_[0];
                    else if (w.type == TensorType::Q2_K) pso = pso_q2_k_mv_[0];
                    else if (w.type == TensorType::Q3_K) pso = pso_q3_k_mv_[0];
                    else if (w.type == TensorType::Q4_K)   pso = pso_q4_k_mv_[0];
                    else if (w.type == TensorType::Q5_K)   pso = pso_q5_k_mv_[0];
                    else if (w.type == TensorType::Q6_K)   pso = pso_q6_k_mv_[0];
                    else if (w.type == TensorType::IQ4_NL) pso = pso_iq4_nl_mv_[0];
                    else if (w.type == TensorType::IQ4_XS) pso = pso_iq4_xs_mv_[0];
                    else                                   pso = pso_float_mv_[0][slot];
                    [enc setComputePipelineState:pso];
                    [enc setBuffer:graph_wbuf_    offset:0     atIndex:0];
                    [enc setBuffer:graph_scratch_ offset:x_off atIndex:1];
                    [enc setBuffer:graph_scratch_ offset:y_off atIndex:2];
                    [enc setBytes:&mp_h length:sizeof(mp_h) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((out_d + 1u) / 2u, m_cnt, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
            };

            auto enc_hc_mix = [&](size_t in_hc_off, uint32_t m_cnt,
                                  const GraphTensorRef& w_norm, const GraphTensorRef& w_down,
                                  const GraphTensorRef& w_up, const GraphTensorRef& w_inj,
                                  const GraphTensorRef& w_down_inj, size_t out_mixed_off, size_t out_inj_off) -> bool {
                const float inv_hc = 1.0f / static_cast<float>(hc);
                HcNormParamsHost np { woff(w_norm), m_cnt, hc, h, gd.rms_eps };
                [enc setComputePipelineState:pso_hc_norm_];
                [enc setBuffer:graph_scratch_ offset:in_hc_off atIndex:0];
                [enc setBuffer:graph_wbuf_    offset:0         atIndex:1];
                [enc setBuffer:graph_scratch_ offset:L.hc_xn   atIndex:2];
                [enc setBytes:&np length:sizeof(np) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(hc, m_cnt, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier();
                const bool merged_di = (w_down_inj.data != nullptr);
                if (merged_di) {
                    enc_linear(w_down_inj, L.hc_xn, L.hc_lo_raw, m_cnt, hc_lr + hc, hc_dim, 0u, inv_hc);
                    barrier();
                    if (m_cnt < 8u && w_up.type == TensorType::Q4_0 && (hc_lr % 32u) == 0 && pso_hc_up_collapse_q4_ != nil) {
                        HcUpCollapseParamsHost ucp { woff(w_up), m_cnt, hc, h, hc_lr, hc_lr + hc, inv_hc };
                        [enc setComputePipelineState:pso_hc_up_collapse_q4_];
                        [enc setBuffer:graph_wbuf_    offset:0             atIndex:0];
                        [enc setBuffer:graph_scratch_ offset:L.hc_lo_raw   atIndex:1];
                        [enc setBuffer:graph_scratch_ offset:L.hc_xn       atIndex:2];
                        [enc setBuffer:graph_scratch_ offset:out_mixed_off atIndex:3];
                        [enc setBytes:&ucp length:sizeof(ucp) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(h, m_cnt, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        barrier();
                        return true;
                    }
                    HcSplitSiluParamsHost sp { m_cnt, hc_lr, hc, out_inj_off ? 1u : 0u };
                    const uint32_t tot = m_cnt * (hc_lr + (out_inj_off ? hc : 0u));
                    [enc setComputePipelineState:pso_hc_split_silu_];
                    [enc setBuffer:graph_scratch_ offset:L.hc_lo_raw atIndex:0];
                    [enc setBuffer:graph_scratch_ offset:L.hc_lo     atIndex:1];
                    [enc setBuffer:graph_scratch_ offset:out_inj_off atIndex:2];
                    [enc setBytes:&sp length:sizeof(sp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((tot + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barrier();
                } else {
                    enc_linear(w_down, L.hc_xn, L.hc_lo_raw, m_cnt, hc_lr, hc_dim, 0u, inv_hc);
                    if (out_inj_off && w_inj.data) enc_linear(w_inj, L.hc_xn, out_inj_off, m_cnt, hc, hc_dim, 0u, inv_hc);
                    barrier();
                    if (m_cnt < 8u && w_up.type == TensorType::Q4_0 && (hc_lr % 32u) == 0 && pso_hc_up_collapse_q4_ != nil) {
                        HcUpCollapseParamsHost ucp { woff(w_up), m_cnt, hc, h, hc_lr, hc_lr, inv_hc };
                        [enc setComputePipelineState:pso_hc_up_collapse_q4_];
                        [enc setBuffer:graph_wbuf_    offset:0             atIndex:0];
                        [enc setBuffer:graph_scratch_ offset:L.hc_lo_raw   atIndex:1];
                        [enc setBuffer:graph_scratch_ offset:L.hc_xn       atIndex:2];
                        [enc setBuffer:graph_scratch_ offset:out_mixed_off atIndex:3];
                        [enc setBytes:&ucp length:sizeof(ucp) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(h, m_cnt, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        barrier();
                        return false;
                    }
                    HcSplitSiluParamsHost sp { m_cnt, hc_lr, hc, 0u };
                    const uint32_t tot = m_cnt * hc_lr;
                    [enc setComputePipelineState:pso_hc_split_silu_];
                    [enc setBuffer:graph_scratch_ offset:L.hc_lo_raw atIndex:0];
                    [enc setBuffer:graph_scratch_ offset:L.hc_lo     atIndex:1];
                    [enc setBuffer:graph_scratch_ offset:L.hc_inj    atIndex:2];
                    [enc setBytes:&sp length:sizeof(sp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((tot + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barrier();
                }
                enc_linear(w_up, L.hc_lo, L.hc_gate, m_cnt, hc_dim, hc_lr, 0u, 1.0f);
                barrier();
                HcGateCollapseParamsHost gcp { m_cnt, hc, h, inv_hc };
                [enc setComputePipelineState:pso_hc_gate_collapse_];
                [enc setBuffer:graph_scratch_ offset:L.hc_xn       atIndex:0];
                [enc setBuffer:graph_scratch_ offset:L.hc_gate     atIndex:1];
                [enc setBuffer:graph_scratch_ offset:out_mixed_off atIndex:2];
                [enc setBytes:&gcp length:sizeof(gcp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((m_cnt * h + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();
                return false;
            };

            auto enc_hc_combine = [&](size_t blk_out_off, uint32_t m_cnt, bool inj_inline) {
                HcCombineParamsHost cp { m_cnt, hc, h, inj_inline ? (hc_lr + hc) : hc, inj_inline ? hc_lr : 0u };
                [enc setComputePipelineState:pso_hc_combine_];
                [enc setBuffer:graph_scratch_ offset:L.res_hc                             atIndex:0];
                [enc setBuffer:graph_scratch_ offset:blk_out_off                        atIndex:1];
                [enc setBuffer:graph_scratch_ offset:(inj_inline ? L.hc_lo_raw : L.hc_inj) atIndex:2];
                [enc setBytes:&cp length:sizeof(cp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((m_cnt * hc_dim + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();
            };

            // 1. RMSNorm(tok_embeds) + RMSNorm(h_in) -> concat [e_norm ; h_norm] -> eh_proj -> res_hc [M, hc, h]
            MtpEhParamsHost ehp { woff(gd.mtp_enorm), woff(gd.mtp_hnorm), M, hc, h, gd.rms_eps };
            [enc setComputePipelineState:pso_mtp_eh_concat_];
            [enc setBuffer:graph_scratch_ offset:L.x         atIndex:0];
            [enc setBuffer:graph_scratch_ offset:L.mtp_h_in  atIndex:1];
            [enc setBuffer:graph_wbuf_    offset:0           atIndex:2];
            [enc setBuffer:graph_scratch_ offset:L.mtp_eh_in atIndex:3];
            [enc setBytes:&ehp length:sizeof(ehp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
            enc_linear(gd.mtp_eh_proj, L.mtp_eh_in, L.res_hc, M * hc, h, 2u * h, 0u, 1.0f);
            barrier();

            // 2. Full Attention (KV slot gd.mtp_kv_slot + optional QSA sparse indexer)
            const bool att_inj_raw = enc_hc_mix(L.res_hc, M, ml.hc_attn_norm, ml.hc_attn_down, ml.hc_attn_up,
                                                ml.hc_attn_inject, ml.hc_attn_down_inject, L.x, L.hc_inj);
            const uint32_t kv_slot = gd.mtp_kv_slot;
            const bool has_qsa = (qsa_buf != nil && ml.index_k_proj.data && ml.index_q_proj.data &&
                                  gd.indexer_kpool > 1u && kv_slot < mp.kv_cache->qsa_num_layers());
            const uint32_t n_top_pool = (gd.indexer_kpool > 0) ? std::max<uint32_t>(1u, gd.indexer_top_k / gd.indexer_kpool) : 0u;
            const bool need_qsa_sparse = has_qsa && ((mp.start_pos + M) / gd.indexer_kpool > n_top_pool);

            enc_linear(ml.wq, L.x, L.big,  M, 2u * q_dim, h, 0u, 1.0f);
            enc_linear(ml.wk, L.x, L.kbuf, M, kv_dim,     h, 0u, 1.0f);
            enc_linear(ml.wv, L.x, L.vbuf, M, kv_dim,     h, 0u, 1.0f);
            if (has_qsa) {
                enc_linear(ml.index_k_proj, L.x, L.qsa_kraw, M, gd.indexer_head_size, h, 0u, 1.0f);
                if (need_qsa_sparse) {
                    enc_linear(ml.index_q_proj, L.x, L.qsa_q, M, gd.indexer_n_head * gd.indexer_head_size, h, 0u, 1.0f);
                }
            }
            barrier();

            const uint64_t kl_off = uint64_t(kv_slot) * kv_layer_stride;
            const uint64_t vl_off = kv_half_bytes + uint64_t(kv_slot) * kv_v_layer_stride;
            const uint32_t rdims  = gd.rope_dims ? gd.rope_dims : hd;
            const uint32_t flg    = (gd.rope_neox ? 1u : 0u) | 4u | 8u |
                                    (kv_mode == 1u ? 16u : (kv_mode == 2u ? 64u : (kv_mode == 3u ? 128u : 0u))) | 32u;
            QkRopeKvParamsHost qkp {
                woff(ml.q_norm), woff(ml.k_norm), kl_off, vl_off,
                M, mp.start_pos, nh, nkv, hd, rdims, mp.rope_base, flg,
                gd.mrope_sections[0], gd.mrope_sections[1], gd.mrope_sections[2], 32,
                gd.rope_theta, gd.rms_eps,
                gd.rope_scaling_type, gd.rope_orig_ctx, gd.rope_scaling_factor, 0u
            };
            [enc setComputePipelineState:pso_qk_rope_kv_];
            [enc setBuffer:graph_scratch_ offset:L.big   atIndex:0];
            [enc setBuffer:graph_scratch_ offset:L.mid2  atIndex:1];
            [enc setBuffer:graph_scratch_ offset:L.kbuf  atIndex:2];
            [enc setBuffer:graph_scratch_ offset:L.vbuf  atIndex:3];
            [enc setBuffer:graph_wbuf_    offset:0       atIndex:4];
            [enc setBuffer:graph_scratch_ offset:L.pos4d atIndex:5];
            [enc setBuffer:kv_buf         offset:0       atIndex:6];
            [enc setBytes:&qkp length:sizeof(qkp) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(nh + 2u * nkv, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            const uint64_t qsa_raw_off  = has_qsa ? (uint64_t(kv_slot) * mp.kv_cache->raw_qsa_raw_layer_stride_bytes()) : 0ULL;
            const uint64_t qsa_pool_off = has_qsa ? (mp.kv_cache->raw_qsa_pool_base_offset_bytes() + uint64_t(kv_slot) * mp.kv_cache->raw_qsa_pool_layer_stride_bytes()) : 0ULL;
            if (has_qsa) {
                QsaKrawParamsHost krp { qsa_raw_off, M, mp.start_pos, gd.indexer_head_size };
                [enc setComputePipelineState:pso_qsa_kraw_];
                [enc setBuffer:graph_scratch_ offset:L.qsa_kraw atIndex:0];
                [enc setBuffer:qsa_buf        offset:0          atIndex:1];
                [enc setBytes:&krp length:sizeof(krp) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((M * gd.indexer_head_size + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                if (need_qsa_sparse) {
                    QsaQnormParamsHost qnp {
                        woff(ml.index_q_norm), M, gd.indexer_n_head, gd.indexer_head_size,
                        rdims, mp.rope_base, gd.rope_theta, gd.rms_eps,
                        gd.rope_scaling_type, gd.rope_orig_ctx, gd.rope_scaling_factor
                    };
                    [enc setComputePipelineState:pso_qsa_qnorm_];
                    [enc setBuffer:graph_scratch_ offset:L.qsa_q atIndex:0];
                    [enc setBuffer:graph_wbuf_    offset:0       atIndex:1];
                    [enc setBytes:&qnp length:sizeof(qnp) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(gd.indexer_n_head, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
                barrier_qsa();
                const uint32_t p_first = mp.start_pos / gd.indexer_kpool;
                const uint32_t p_end   = (mp.start_pos + M) / gd.indexer_kpool;
                if (p_end > p_first) {
                    QsaKpoolParamsHost kpp {
                        qsa_raw_off, qsa_pool_off, woff(ml.index_k_norm),
                        p_first, p_end - p_first, gd.indexer_kpool, gd.indexer_head_size,
                        rdims, static_cast<int32_t>(mp.rope_base) - static_cast<int32_t>(mp.start_pos),
                        gd.rope_theta, gd.rms_eps,
                        gd.rope_scaling_type, gd.rope_orig_ctx, gd.rope_scaling_factor, 0u
                    };
                    [enc setComputePipelineState:pso_qsa_kpool_];
                    [enc setBuffer:qsa_buf     offset:0 atIndex:0];
                    [enc setBuffer:graph_wbuf_ offset:0 atIndex:1];
                    [enc setBytes:&kpp length:sizeof(kpp) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(p_end - p_first, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    barrier_qsa();
                }
            }
            barrier_kv();

            if (need_qsa_sparse && gqa_qsa_pso != nil) {
                const uint32_t max_pools = std::max<uint32_t>(1u, graph_max_ctx_ / gd.indexer_kpool);
                QsaTopkParamsHost tkp {
                    qsa_pool_off, M, mp.start_pos, gd.indexer_n_head, gd.indexer_head_size,
                    gd.indexer_kpool, n_top_pool, max_pools, 1.0f / std::sqrt(static_cast<float>(gd.indexer_head_size))
                };
                [enc setComputePipelineState:pso_qsa_topk_];
                [enc setBuffer:graph_scratch_ offset:L.qsa_q         atIndex:0];
                [enc setBuffer:qsa_buf        offset:0               atIndex:1];
                [enc setBuffer:graph_scratch_ offset:L.qsa_scores    atIndex:2];
                [enc setBuffer:graph_scratch_ offset:L.qsa_sel_pools atIndex:3];
                [enc setBuffer:graph_scratch_ offset:L.qsa_sel_cnt   atIndex:4];
                [enc setBytes:&tkp length:sizeof(tkp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();
                GqaQsaParamsHost gqp { kl_off, vl_off, M, mp.start_pos, nh, nkv, hd, kv_mode, gd.indexer_kpool, n_top_pool, attn_scale };
                [enc setComputePipelineState:gqa_qsa_pso];
                [enc setBuffer:graph_scratch_ offset:L.mid2          atIndex:0];
                [enc setBuffer:kv_buf         offset:0               atIndex:1];
                [enc setBuffer:graph_scratch_ offset:L.qsa_sel_pools atIndex:2];
                [enc setBuffer:graph_scratch_ offset:L.qsa_sel_cnt   atIndex:3];
                [enc setBuffer:graph_scratch_ offset:L.mid1          atIndex:4];
                [enc setBytes:&gqp length:sizeof(gqp) atIndex:5];
                [enc setThreadgroupMemoryLength:(8u * hd * sizeof(float)) atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(nh, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                GqaParamsHost gqp { kl_off, vl_off, M, mp.start_pos, nh, nkv, hd, kv_mode, attn_scale };
                if (M >= 16u && gqa_flash_pso != nil) {
                    [enc setComputePipelineState:gqa_flash_pso];
                    [enc setBuffer:graph_scratch_ offset:L.mid2 atIndex:0];
                    [enc setBuffer:kv_buf         offset:0      atIndex:1];
                    [enc setBuffer:graph_scratch_ offset:L.mid1 atIndex:2];
                    [enc setBytes:&gqp length:sizeof(gqp) atIndex:3];
                    [enc setThreadgroupMemoryLength:(16u * hd * sizeof(float)) atIndex:0];
                    [enc dispatchThreadgroups:MTLSizeMake(nh, (M + 15u) / 16u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    [enc setComputePipelineState:gqa_pso];
                    [enc setBuffer:graph_scratch_ offset:L.mid2 atIndex:0];
                    [enc setBuffer:kv_buf         offset:0      atIndex:1];
                    [enc setBuffer:graph_scratch_ offset:L.mid1 atIndex:2];
                    [enc setBytes:&gqp length:sizeof(gqp) atIndex:3];
                    [enc setThreadgroupMemoryLength:(8u * hd * sizeof(float)) atIndex:0];
                    [enc dispatchThreadgroups:MTLSizeMake(nh, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }
            barrier();

            MulSigGateParamsHost msg { M, nh, hd };
            [enc setComputePipelineState:pso_mul_sig_ig_];
            [enc setBuffer:graph_scratch_ offset:L.mid1 atIndex:0];
            [enc setBuffer:graph_scratch_ offset:L.big  atIndex:1];
            [enc setBytes:&msg length:sizeof(msg) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((hd + 31u) / 32u, nh, M) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            barrier();
            enc_linear(ml.wo, L.mid1, L.xn, M, h, q_dim, 0u, 1.0f);
            barrier();
            enc_hc_combine(L.xn, M, att_inj_raw);

            // 3. FFN (Sparse MoE + Gated Shared Expert, or Dense SwiGLU)
            const bool ffn_inj_raw = enc_hc_mix(L.res_hc, M, ml.hc_ffn_norm, ml.hc_ffn_down, ml.hc_ffn_up,
                                                ml.hc_ffn_inject, ml.hc_ffn_down_inject, L.x, L.hc_inj);
            if (gd.is_moe && ml.ffn_gate_inp.data) {
                const uint32_t n_exp = gd.n_experts, top_k = gd.n_experts_used;
                const uint32_t e_ffn = gd.expert_ffn_dim, s_ffn = gd.shared_ffn_dim;
                const bool has_sh = (ml.ffn_gate_shexp.data && ml.ffn_up_shexp.data && ml.ffn_down_shexp.data);
                const bool has_sh_gate = has_sh && (ml.ffn_gate_inp_shexp.data != nullptr);
                const bool fused_sh_gu = (has_sh && M < 8u && ml.ffn_gate_shexp.type == ml.ffn_up_shexp.type &&
                    (ml.ffn_gate_shexp.type == TensorType::Q4_0 || ml.ffn_gate_shexp.type == TensorType::Q8_0 || ml.ffn_gate_shexp.type == TensorType::Q4_K));
                enc_linear(ml.ffn_gate_inp, L.x, L.moe_logits, M, n_exp, h, 0u, 1.0f);
                if (has_sh) {
                    if (has_sh_gate) enc_linear(ml.ffn_gate_inp_shexp, L.x, L.moe_sh_gate, M, 1u, h, 0u, 1.0f);
                    if (fused_sh_gu) {
                        GateUpParamsHost gp { woff(ml.ffn_gate_shexp), woff(ml.ffn_up_shexp), 0ULL, M, s_ffn, h, gd.rms_eps };
                        id<MTLComputePipelineState> pso = (ml.ffn_gate_shexp.type == TensorType::Q4_0) ? pso_q4_0_gu_[0]
                            : ((ml.ffn_gate_shexp.type == TensorType::Q8_0) ? pso_q8_0_gu_[0] : pso_q4_k_gu_[0]);
                        [enc setComputePipelineState:pso];
                        [enc setBuffer:graph_wbuf_    offset:0     atIndex:0];
                        [enc setBuffer:graph_scratch_ offset:L.x   atIndex:1];
                        [enc setBuffer:graph_scratch_ offset:L.act atIndex:2];
                        [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(s_ffn, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    } else {
                        enc_linear(ml.ffn_gate_shexp, L.x, L.gate, M, s_ffn, h, 0u, 1.0f);
                        enc_linear(ml.ffn_up_shexp,   L.x, L.up,   M, s_ffn, h, 0u, 1.0f);
                    }
                }
                barrier();
                MoeTopkParamsHost tp { M, n_exp, top_k, gd.expert_weights_scale };
                [enc setComputePipelineState:pso_moe_topk_];
                [enc setBuffer:graph_scratch_ offset:L.moe_logits atIndex:0];
                [enc setBuffer:graph_scratch_ offset:L.moe_ids    atIndex:1];
                [enc setBuffer:graph_scratch_ offset:L.moe_w      atIndex:2];
                [enc setBytes:&tp length:sizeof(tp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                if (has_sh) {
                    if (fused_sh_gu) {
                        enc_linear(ml.ffn_down_shexp, L.act, L.moe_sh_out, M, h, s_ffn, 0u, 1.0f);
                    } else {
                        uint32_t n_el = M * s_ffn;
                        [enc setComputePipelineState:pso_swiglu_];
                        [enc setBuffer:graph_scratch_ offset:L.gate atIndex:0];
                        [enc setBuffer:graph_scratch_ offset:L.up   atIndex:1];
                        [enc setBuffer:graph_scratch_ offset:L.act  atIndex:2];
                        [enc setBytes:&n_el length:sizeof(n_el) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((n_el + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                }
                barrier();
                const bool merged_gu = (ml.ffn_gate_up_exps.data != nullptr);
                const TensorType tg = merged_gu ? ml.ffn_gate_up_exps.type : ml.ffn_gate_exps.type;
                const TensorType tu = merged_gu ? ml.ffn_gate_up_exps.type : ml.ffn_up_exps.type;
                const uint64_t rsg = tensor_row_bytes(tg, h), rsu = tensor_row_bytes(tu, h);
                const uint64_t wg_off = merged_gu ? woff(ml.ffn_gate_up_exps) : woff(ml.ffn_gate_exps);
                const uint64_t wu_off = merged_gu ? (woff(ml.ffn_gate_up_exps) + uint64_t(e_ffn) * rsg) : woff(ml.ffn_up_exps);
                const uint64_t eg_str = ml.moe_expert_stride
                    ? static_cast<uint64_t>(ml.moe_expert_stride)
                    : (uint64_t(merged_gu ? (2u * e_ffn) : e_ffn) * rsg);
                const uint64_t eu_str = ml.moe_expert_stride
                    ? static_cast<uint64_t>(ml.moe_expert_stride)
                    : (uint64_t(merged_gu ? (2u * e_ffn) : e_ffn) * rsu);
                MoeGateUpParamsHost gup { wg_off, wu_off, eg_str, eu_str, rsg, rsu, M, top_k, e_ffn, h };
                [enc setComputePipelineState:pso_moe_gu_[tensor_type_to_slot(tg)][tensor_type_to_slot(tu)]];
                [enc setBuffer:graph_wbuf_    offset:0         atIndex:0];
                [enc setBuffer:graph_scratch_ offset:L.x       atIndex:1];
                [enc setBuffer:graph_scratch_ offset:L.moe_ids atIndex:2];
                [enc setBuffer:graph_scratch_ offset:L.moe_act atIndex:3];
                [enc setBytes:&gup length:sizeof(gup) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((e_ffn + 1u) / 2u, top_k, M) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                if (has_sh && !fused_sh_gu) enc_linear(ml.ffn_down_shexp, L.act, L.moe_sh_out, M, h, s_ffn, 0u, 1.0f);
                barrier();
                const uint64_t rsd = tensor_row_bytes(ml.ffn_down_exps.type, e_ffn);
                const uint64_t ed_str = ml.moe_expert_stride
                    ? static_cast<uint64_t>(ml.moe_expert_stride)
                    : (uint64_t(h) * rsd);
                MoeDownParamsHost mdp { woff(ml.ffn_down_exps), ed_str, rsd, M, top_k, e_ffn, h, has_sh ? 1u : 0u, has_sh_gate ? 1u : 0u, 0u, 1.0f };
                [enc setComputePipelineState:pso_moe_down_[tensor_type_to_slot(ml.ffn_down_exps.type)]];
                [enc setBuffer:graph_wbuf_    offset:0             atIndex:0];
                [enc setBuffer:graph_scratch_ offset:L.moe_act     atIndex:1];
                [enc setBuffer:graph_scratch_ offset:L.moe_ids     atIndex:2];
                [enc setBuffer:graph_scratch_ offset:L.moe_w       atIndex:3];
                [enc setBuffer:graph_scratch_ offset:L.moe_sh_out  atIndex:4];
                [enc setBuffer:graph_scratch_ offset:L.moe_sh_gate atIndex:5];
                [enc setBuffer:graph_scratch_ offset:L.xn          atIndex:6];
                [enc setBytes:&mdp length:sizeof(mdp) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake((h + 1u) / 2u, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                barrier();
            } else {
                enc_linear(ml.w_gate, L.x, L.gate, M, ffn, h, 0u, 1.0f);
                enc_linear(ml.w_up,   L.x, L.up,   M, ffn, h, 0u, 1.0f);
                barrier();
                uint32_t n_el = M * ffn;
                [enc setComputePipelineState:pso_swiglu_];
                [enc setBuffer:graph_scratch_ offset:L.gate atIndex:0];
                [enc setBuffer:graph_scratch_ offset:L.up   atIndex:1];
                [enc setBuffer:graph_scratch_ offset:L.act  atIndex:2];
                [enc setBytes:&n_el length:sizeof(n_el) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((n_el + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();
                enc_linear(ml.w_down, L.act, L.xn, M, h, ffn, 0u, 1.0f);
                barrier();
            }
            enc_hc_combine(L.xn, M, ffn_inj_raw);

            // 4. Optional MTP Head Mixer -> Shared output.weight -> Draft Argmax / Logits
            const bool do_am = (mp.compute_last_argmax && mp.out_argmax_token && out_slot >= 0 && pso_lm_argmax_[0][out_slot] != nil);
            if (do_am || mp.out_last_logits) {
                const size_t last_hc_off = L.res_hc + size_t(M - 1u) * hc_dim * sizeof(float);
                enc_hc_mix(last_hc_off, 1u, gd.mtp_hc_head_norm, gd.mtp_hc_head_down, gd.mtp_hc_head_up, {}, {}, L.xn, 0);
                if (do_am) {
                    const uint32_t lm_tgs = std::clamp<uint32_t>((gd.vocab_size + 15u) / 16u, 1u, 2048u);
                    LmArgmaxParamsHost lap { woff(gd.output_weight), 0ULL, gd.vocab_size, h, lm_tgs * 16u, 1u, gd.logit_scale };
                    [enc setComputePipelineState:pso_lm_argmax_[0][out_slot]];
                    [enc setBuffer:graph_wbuf_    offset:0         atIndex:0];
                    [enc setBuffer:graph_scratch_ offset:L.xn      atIndex:1];
                    [enc setBuffer:graph_scratch_ offset:L.am_part atIndex:2];
                    [enc setBytes:&lap length:sizeof(lap) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(lm_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barrier();
                    [enc setComputePipelineState:pso_argmax_s2_];
                    [enc setBuffer:graph_scratch_ offset:L.am_part atIndex:0];
                    [enc setBuffer:graph_scratch_ offset:L.am_out  atIndex:1];
                    [enc setBytes:&lm_tgs length:sizeof(lm_tgs) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    enc_linear(gd.output_weight, L.xn, L.logits, 1u, gd.vocab_size, h, 0u, gd.logit_scale);
                }
            }

            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted) return false;

            if (mp.out_h_nextn) {
                std::memcpy(mp.out_h_nextn, sb_bytes + L.res_hc, size_t(M) * hc_dim * sizeof(float));
            }
            if (do_am) {
                *mp.out_argmax_token = *reinterpret_cast<const uint32_t*>(sb_bytes + L.am_out);
            } else if (mp.out_last_logits) {
                std::memcpy(mp.out_last_logits, sb_bytes + L.logits, size_t(gd.vocab_size) * sizeof(float));
                if (mp.compute_last_argmax && mp.out_argmax_token) {
                    *mp.out_argmax_token = static_cast<uint32_t>(
                        std::max_element(mp.out_last_logits, mp.out_last_logits + gd.vocab_size) - mp.out_last_logits
                    );
                }
            }
            return true;
        }
    }

    bool forward_vit_block_graph(const VitBlockGraphParams& vp) override {
        if (!is_foreground_.load(std::memory_order_relaxed) || !device_ || !queue_ || !library_) {
            return false;
        }
        const bool has_patch = (vp.patch_cols != nullptr && vp.patch_w.data != nullptr && vp.patch_in_dim > 0u);
        const bool has_proj  = (vp.proj_merge > 0u && vp.out_projected != nullptr && vp.llm_hidden_dim > 0u);
        if (!vp.layers || vp.n_layers == 0 || vp.n_tok == 0 || vp.hidden_dim == 0 ||
            vp.ffn_dim == 0 || vp.n_heads == 0 || (!has_patch && !vp.x_inout) || (!has_proj && !vp.x_inout)) {
            return false;
        }
        const uint32_t N   = vp.n_tok;
        const uint32_t vh  = vp.hidden_dim;
        const uint32_t vff = vp.ffn_dim;
        const uint32_t nh  = vp.n_heads;
        const uint32_t hd  = vh / nh;
        if (nh * hd != vh || hd == 0 || hd > 128u) return false;
        if (vp.use_rope_2d && (hd % 4u != 0 || vp.spatial_merge == 0 || vp.pos_w == 0 ||
                               (vp.pos_w % vp.spatial_merge) != 0)) {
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
        id<MTLBuffer> wbuf = nil;
        uint64_t dummy_off = 0;
        if (!vp.layers[0].ln1_w.data || !resolve_weight_ptr(vp.layers[0].ln1_w.data, 4, wbuf, dummy_off) || !wbuf) {
            return false;
        }
        const uint8_t* wbase = find_region_base(wbuf);
        if (!wbase) return false;

        auto chk_buf = [&](const GraphTensorRef& r, size_t bytes) -> bool {
            if (!r.data) return true;
            id<MTLBuffer> b = nil;
            uint64_t off = 0;
            return resolve_weight_ptr(r.data, std::max<size_t>(4, bytes), b, off) && b == wbuf;
        };
        auto get_mv_pso_for = [&](TensorType t) -> id<MTLComputePipelineState> {
            switch (t) {
                case TensorType::Q4_0: return pso_q4_0_mv_[0];
                case TensorType::Q4_1: return get_q4_1_mv_pso(false);
                case TensorType::Q5_0: return get_q5_0_mv_pso(false);
                case TensorType::Q5_1: return get_q5_1_mv_pso(false);
                case TensorType::Q8_0: return pso_q8_0_mv_[0];
                case TensorType::Q2_K: return get_q2_k_mv_pso(false);
                case TensorType::Q3_K: return get_q3_k_mv_pso(false);
                case TensorType::Q4_K:   return pso_q4_k_mv_[0];
                case TensorType::Q5_K:   return get_q5_k_mv_pso(false);
                case TensorType::Q6_K:   return pso_q6_k_mv_[0];
                case TensorType::IQ4_NL: return get_iq4_nl_mv_pso(false);
                case TensorType::IQ4_XS: return get_iq4_xs_mv_pso(false);
                case TensorType::F16:
                case TensorType::BF16:
                case TensorType::F32:  return get_float_mv_pso(tensor_type_to_slot(t), false);
                case TensorType::I8:   return nil;
            }
            return nil;
        };
        auto chk_lin = [&](const GraphTensorRef& r, uint32_t out_d, uint32_t in_d, uint32_t m_cnt) -> bool {
            if (!r.data || !linear_supported(r.type, in_d)) return false;
            const size_t bytes = tensor_row_bytes(r.type, in_d) * size_t(out_d);
            if (!chk_buf(r, bytes)) return false;
            const int slot = tensor_type_to_slot(r.type);
            if (slot < 0) return false;
            const bool is_float_t = (r.type == TensorType::F16 || r.type == TensorType::BF16 || r.type == TensorType::F32);
            if (m_cnt >= 8u && (is_float_t || (in_d % 32u == 0))) {
                return (m_cnt <= 10u) ? (get_gemm8x32_pso(slot) != nil)
                                      : ((m_cnt >= 64u) ? (get_gemm64x32_pso(slot) != nil) : (get_gemm32x32_pso(slot) != nil));
            }
            return get_mv_pso_for(r.type) != nil;
        };

        if (has_patch) {
            if (!chk_lin(vp.patch_w, vh, vp.patch_in_dim, N) || !chk_buf(vp.patch_b, size_t(vh) * 4)) return false;
            if (vp.patch_w1.data && !chk_lin(vp.patch_w1, vh, vp.patch_in_dim, N)) return false;
        }
        if (vp.has_win_merger) {
            const auto& wm = vp.win_merger;
            const uint32_t n_ds_w = N / 4u;
            const uint32_t cat_d  = vh * 4u;
            if (!wm.ln1_w.data || wm.ln1_w.type != TensorType::F32 ||
                !chk_buf(wm.ln1_w, size_t(vh) * 4) || !chk_buf(wm.ln1_b, size_t(vh) * 4) ||
                !chk_lin(wm.wq, vh, vh, N) || !chk_buf(wm.qb, size_t(vh) * 4) ||
                !chk_lin(wm.wk, vh, vh, N) || !chk_buf(wm.kb, size_t(vh) * 4) ||
                !chk_lin(wm.wv, vh, vh, N) || !chk_buf(wm.vb, size_t(vh) * 4) ||
                !chk_lin(wm.wo, vh, vh, N) || !chk_buf(wm.ob, size_t(vh) * 4) ||
                !wm.ds_ln_w.data || wm.ds_ln_w.type != TensorType::F32 ||
                !chk_buf(wm.ds_ln_w, size_t(cat_d) * 4) || !chk_buf(wm.ds_ln_b, size_t(cat_d) * 4) ||
                !chk_lin(wm.ds_up_w, wm.ds_ffn_dim, cat_d, n_ds_w) || !chk_buf(wm.ds_up_b, size_t(wm.ds_ffn_dim) * 4) ||
                !chk_lin(wm.ds_down_w, vh, wm.ds_ffn_dim, n_ds_w) || !chk_buf(wm.ds_down_b, size_t(vh) * 4)) {
                return false;
            }
        }

        bool has_fused_qkv = false;
        uint32_t n_ds_actual = 0;
        const uint32_t merge = std::max(1u, vp.spatial_merge);
        const uint32_t m2    = merge * merge;
        const uint32_t n_out = (N % m2 == 0) ? (N / m2) : 0u;
        const uint32_t m_dim = vh * m2;
        size_t max_ds_mid_elems = 0;

        for (uint32_t l = 0; l < vp.n_layers; ++l) {
            const auto& d = vp.layers[l];
            const uint32_t lN = (vp.has_win_merger && l > vp.win_merger_after_layer) ? end_N : N;
            if (!d.ln1_w.data || d.ln1_w.type != TensorType::F32 || !chk_buf(d.ln1_w, size_t(vh) * 4) ||
                !chk_buf(d.ln1_b, size_t(vh) * 4) ||
                !d.ln2_w.data || d.ln2_w.type != TensorType::F32 || !chk_buf(d.ln2_w, size_t(vh) * 4) ||
                !chk_buf(d.ln2_b, size_t(vh) * 4)) {
                return false;
            }
            if (d.wqkv.data) {
                has_fused_qkv = true;
                if (!chk_lin(d.wqkv, 3u * vh, vh, lN) || !chk_buf(d.qkvb, size_t(3u * vh) * 4)) return false;
            } else {
                if (!chk_lin(d.wq, vh, vh, lN) || !chk_buf(d.qb, size_t(vh) * 4) ||
                    !chk_lin(d.wk, vh, vh, lN) || !chk_buf(d.kb, size_t(vh) * 4) ||
                    !chk_lin(d.wv, vh, vh, lN) || !chk_buf(d.vb, size_t(vh) * 4)) {
                    return false;
                }
            }
            if (!chk_lin(d.wo, vh, vh, lN) || !chk_buf(d.ob, size_t(vh) * 4) ||
                !chk_lin(d.fc1_w, vff, vh, lN) || !chk_buf(d.fc1_b, size_t(vff) * 4) ||
                !chk_lin(d.fc2_w, vh, vff, lN) || !chk_buf(d.fc2_b, size_t(vh) * 4)) {
                return false;
            }
            if (d.ds_fc1_w.data && vp.out_deepstack && n_ds_actual < vp.n_deepstack_layers) {
                if (n_out == 0 || vp.llm_hidden_dim == 0 || d.ds_fc1_dim == 0 ||
                    !d.ds_norm_w.data || d.ds_norm_w.type != TensorType::F32 ||
                    !chk_buf(d.ds_norm_w, size_t(m_dim) * 4) || !chk_buf(d.ds_norm_b, size_t(m_dim) * 4) ||
                    !chk_lin(d.ds_fc1_w, d.ds_fc1_dim, m_dim, n_out) || !chk_buf(d.ds_fc1_b, size_t(d.ds_fc1_dim) * 4) ||
                    !chk_lin(d.ds_fc2_w, vp.llm_hidden_dim, d.ds_fc1_dim, n_out) ||
                    !chk_buf(d.ds_fc2_b, size_t(vp.llm_hidden_dim) * 4)) {
                    return false;
                }
                max_ds_mid_elems = std::max(max_ds_mid_elems, size_t(n_out) * d.ds_fc1_dim);
                ++n_ds_actual;
            }
        }
        if (vp.post_ln_w.data) {
            if (vp.post_ln_w.type != TensorType::F32 || !chk_buf(vp.post_ln_w, size_t(vh) * 4) ||
                !chk_buf(vp.post_ln_b, size_t(vh) * 4)) {
                return false;
            }
        }
        if (has_proj) {
            if (vp.proj_ln_w.data) {
                if (vp.proj_ln_w.type != TensorType::F32 ||
                    !chk_buf(vp.proj_ln_w, size_t(proj_cat_dim) * 4) ||
                    !chk_buf(vp.proj_ln_b, size_t(proj_cat_dim) * 4)) {
                    return false;
                }
            }
            if (vp.proj_linear_w.data) {
                if (!chk_lin(vp.proj_linear_w, vp.llm_hidden_dim, proj_cat_dim, n_proj_out) ||
                    !chk_buf(vp.proj_linear_b, size_t(vp.llm_hidden_dim) * 4)) {
                    return false;
                }
            } else {
                if (!vp.proj_up_w.data || !vp.proj_down_w.data || vp.proj_up_dim == 0u ||
                    !chk_lin(vp.proj_up_w, vp.proj_up_dim, proj_cat_dim, n_proj_out) ||
                    !chk_buf(vp.proj_up_b, size_t(vp.proj_up_dim) * 4) ||
                    !chk_lin(vp.proj_down_w, vp.llm_hidden_dim, vp.proj_up_dim, n_proj_out) ||
                    !chk_buf(vp.proj_down_b, size_t(vp.llm_hidden_dim) * 4)) {
                    return false;
                }
            }
        }

        const bool need_spatial = (has_patch && vp.patch_reorder_merge > 1u) ||
                                  vp.has_win_merger ||
                                  (has_proj && !vp.proj_pre_merged && vp.proj_merge > 1u);
        if (!pso_layernorm_) pso_layernorm_ = make_pso(@"prt_layernorm");
        id<MTLComputePipelineState> pso_attn_mma = (N >= 16u && (hd & 7u) == 0u && hd <= 128u) ? get_vit_attn_mma_pso(hd) : nil;
        if ((!pso_attn_mma || end_N < 16u) && !pso_vit_bidir_attn_) pso_vit_bidir_attn_ = make_pso(@"prt_vit_bidir_attn");
        if (has_fused_qkv && !pso_vit_qkv_rope2d_) pso_vit_qkv_rope2d_ = make_pso(@"prt_vit_qkv_split_rope2d");
        if (need_spatial && !pso_vit_spatial_) pso_vit_spatial_ = make_pso(@"prt_vit_spatial_ops");
        if (vp.has_win_merger && !pso_vit_win_attn_4x4_) pso_vit_win_attn_4x4_ = make_pso(@"prt_vit_win_attn_4x4");
        if (!pso_layernorm_ || (!pso_attn_mma && !pso_vit_bidir_attn_) ||
            (end_N < 16u && !pso_vit_bidir_attn_) ||
            (has_fused_qkv && !pso_vit_qkv_rope2d_) ||
            (need_spatial && !pso_vit_spatial_) ||
            (vp.has_win_merger && !pso_vit_win_attn_4x4_)) {
            return false;
        }

        auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
        const size_t tok_bytes = align256(size_t(N) * vh * sizeof(float));
        const size_t work_elems = std::max<size_t>({
            size_t(N) * vff,
            has_fused_qkv ? size_t(N) * 3u * vh : size_t(0),
            max_ds_mid_elems,
            has_patch ? size_t(N) * vp.patch_in_dim : size_t(0),
            vp.has_win_merger ? size_t(N / 4u) * vp.win_merger.ds_ffn_dim : size_t(0),
            (has_proj && vp.proj_up_dim > 0u) ? size_t(n_proj_out) * vp.proj_up_dim : size_t(0)
        });
        const size_t work_bytes = std::max<size_t>(align256(work_elems * sizeof(float)),
                                                   has_fused_qkv ? size_t(0) : (3ULL * tok_bytes));
        const size_t ds_one_bytes = (n_ds_actual > 0) ? align256(size_t(n_out) * vp.llm_hidden_dim * sizeof(float)) : 0ULL;
        const size_t proj_out_bytes = has_proj ? align256(size_t(n_proj_out) * vp.llm_hidden_dim * sizeof(float)) : 0ULL;

        size_t off = 0;
        const size_t off_x    = off; off += tok_bytes;
        const size_t off_norm = off; off += tok_bytes;
        size_t off_q = 0, off_k = 0, off_v = 0, off_work = 0;
        if (has_fused_qkv) {
            off_q = off; off += tok_bytes;
            off_k = off; off += tok_bytes;
            off_v = off; off += tok_bytes;
            off_work = off; off += work_bytes;
        } else {
            off_work = off; off += work_bytes;
            off_q = off_work;
            off_k = off_work + tok_bytes;
            off_v = off_work + 2ULL * tok_bytes;
        }
        const size_t off_ds_all = off;
        off += ds_one_bytes * n_ds_actual;
        const size_t off_proj = off;
        off += proj_out_bytes;
        if (off == 0 || off > 128ULL * 1024ULL * 1024ULL) return false;

        auto woff = [&](const GraphTensorRef& ref) -> uint64_t {
            return ref.data ? static_cast<uint64_t>(static_cast<const uint8_t*>(ref.data) - wbase) : ~0ULL;
        };
        auto boff_f32 = [&](const GraphTensorRef& ref) -> uint64_t {
            return (ref.data && ref.type == TensorType::F32)
                ? static_cast<uint64_t>(static_cast<const uint8_t*>(ref.data) - wbase)
                : ~0ULL;
        };

        @autoreleasepool {
            // Reusable ViT scratch buffer across multi-slice tiles (freed on iOS backgrounding or teardown!)
            if (!vit_scratch_buf_ || vit_scratch_cap_ < off) {
                const size_t alloc_cap = (off + 65535ULL) & ~65535ULL;
                id<MTLBuffer> nb = [device_ newBufferWithLength:alloc_cap options:MTLResourceStorageModeShared];
                if (!nb) return false;
                std::memset([nb contents], 0, alloc_cap);
                vit_scratch_buf_ = nb;
                vit_scratch_cap_ = alloc_cap;
            }
            id<MTLBuffer> scratch = vit_scratch_buf_;
            auto* sb = static_cast<uint8_t*>([scratch contents]);
            if (has_patch) {
                std::memcpy(sb + off_work, vp.patch_cols, size_t(N) * vp.patch_in_dim * sizeof(float));
                if (vp.pos_embd_host) {
                    const size_t pos_dst = (vp.patch_reorder_merge > 1u) ? off_norm : off_x;
                    std::memcpy(sb + pos_dst, vp.pos_embd_host, size_t(N) * vh * sizeof(float));
                }
            } else {
                std::memcpy(sb + off_x, vp.x_inout, size_t(N) * vh * sizeof(float));
            }

            id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            auto barrier = [&]() {};

            auto enc_ln_eps = [&](const GraphTensorRef& w, const GraphTensorRef& b,
                                  size_t x_off, size_t y_off, uint32_t m_cnt, uint32_t dim, float eps_v) {
                LayerNormParamsHost lp { woff(w), boff_f32(b), m_cnt, dim, eps_v };
                [enc setComputePipelineState:pso_layernorm_];
                [enc setBuffer:scratch offset:x_off atIndex:0];
                [enc setBuffer:wbuf    offset:0     atIndex:1];
                [enc setBuffer:scratch offset:y_off atIndex:2];
                [enc setBytes:&lp length:sizeof(lp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(m_cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            };
            auto enc_ln = [&](const GraphTensorRef& w, const GraphTensorRef& b,
                              size_t x_off, size_t y_off, uint32_t m_cnt, uint32_t dim) {
                enc_ln_eps(w, b, x_off, y_off, m_cnt, dim, vp.ln_eps);
            };
            auto enc_spatial = [&](uint32_t op, size_t src_off, size_t dst_off,
                                   uint32_t n_elems, uint32_t pw, uint32_t sc) {
                VitSpatialParamsHost sp { op, n_elems, vh, pw, sc };
                [enc setComputePipelineState:pso_vit_spatial_];
                [enc setBuffer:scratch offset:src_off atIndex:0];
                [enc setBuffer:scratch offset:dst_off atIndex:1];
                [enc setBytes:&sp length:sizeof(sp) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((n_elems + 255u) / 256u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            };

            auto enc_lin = [&](const GraphTensorRef& w, const GraphTensorRef& bias,
                               size_t x_off, size_t y_off, uint32_t m_cnt, uint32_t out_d, uint32_t in_d,
                               uint32_t mode) {
                const uint64_t b_off = boff_f32(bias);
                uint32_t eff_mode = mode;
                if (eff_mode == 2u && b_off == ~0ULL) eff_mode = 0u;
                MvParamsHost mp_h { woff(w), b_off, 0ULL, m_cnt, out_d, in_d, eff_mode, 1.0f, 0.0f };
                const int slot = tensor_type_to_slot(w.type);
                const bool is_float_t = (w.type == TensorType::F16 || w.type == TensorType::BF16 || w.type == TensorType::F32);
                if (m_cnt >= 8u && slot >= 0 && (is_float_t || (in_d % 32u == 0))) {
                    id<MTLComputePipelineState> gp = (m_cnt <= 10u) ? pso_gemm8x32_[slot]
                        : ((m_cnt >= 64u && pso_gemm64x32_[slot] != nil) ? pso_gemm64x32_[slot] : pso_gemm32x32_[slot]);
                    [enc setComputePipelineState:gp];
                    [enc setBuffer:wbuf    offset:0     atIndex:0];
                    [enc setBuffer:scratch offset:x_off atIndex:1];
                    [enc setBuffer:scratch offset:y_off atIndex:2];
                    [enc setBytes:&mp_h length:sizeof(mp_h) atIndex:3];
                    if (m_cnt <= 10u) {
                        [enc dispatchThreadgroups:MTLSizeMake((out_d + 31u) / 32u, (m_cnt + 7u) / 8u, 1)
                            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    } else if (m_cnt >= 64u && pso_gemm64x32_[slot] != nil) {
                        [enc dispatchThreadgroups:MTLSizeMake((out_d + 31u) / 32u, (m_cnt + 63u) / 64u, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        [enc dispatchThreadgroups:MTLSizeMake((out_d + 31u) / 32u, (m_cnt + 31u) / 32u, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                } else {
                    id<MTLComputePipelineState> pso = get_mv_pso_for(w.type);
                    [enc setComputePipelineState:pso];
                    [enc setBuffer:wbuf    offset:0     atIndex:0];
                    [enc setBuffer:scratch offset:x_off atIndex:1];
                    [enc setBuffer:scratch offset:y_off atIndex:2];
                    [enc setBytes:&mp_h length:sizeof(mp_h) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((out_d + 1u) / 2u, m_cnt, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
            };

            // 0. Optional Fused Head Patch Projection (+ temporal pair + pos_embd + 2x2 window reorder)
            if (has_patch) {
                const size_t patch_dst = (vp.patch_reorder_merge > 1u) ? off_norm : off_x;
                enc_lin(vp.patch_w, vp.patch_b, off_work, patch_dst, N, vh, vp.patch_in_dim,
                        vp.pos_embd_host ? 3u : 2u);
                barrier();
                if (vp.patch_w1.data) {
                    enc_lin(vp.patch_w1, {}, off_work, patch_dst, N, vh, vp.patch_in_dim, 1u);
                    barrier();
                }
                if (vp.patch_reorder_merge > 1u) {
                    enc_spatial(0u, off_norm, off_x, N * vh, vp.pos_w, vp.patch_reorder_merge);
                    barrier();
                }
            }

            const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));
            uint32_t ds_idx = 0;
            uint32_t cur_N  = N;
            uint32_t cur_w  = vp.pos_w;

            for (uint32_t l = 0; l < vp.n_layers; ++l) {
                const auto& d = vp.layers[l];

                // 1. Pre-Attn LayerNorm
                enc_ln(d.ln1_w, d.ln1_b, off_x, off_norm, cur_N, vh);
                barrier();

                // 2. QKV Projections (+ optional 2D Vision RoPE for Qwen3-VL)
                if (d.wqkv.data) {
                    enc_lin(d.wqkv, d.qkvb, off_norm, off_work, cur_N, 3u * vh, vh, 2u);
                    barrier();
                    VitQkvRope2DParamsHost rp { cur_N, nh, hd, cur_w, merge, vp.use_rope_2d ? 1u : 0u };
                    [enc setComputePipelineState:pso_vit_qkv_rope2d_];
                    [enc setBuffer:scratch offset:off_work atIndex:0];
                    [enc setBuffer:scratch offset:off_q    atIndex:1];
                    [enc setBuffer:scratch offset:off_k    atIndex:2];
                    [enc setBuffer:scratch offset:off_v    atIndex:3];
                    [enc setBytes:&rp length:sizeof(rp) atIndex:4];
                    const uint32_t tpg = ((hd / 2u) <= 32u) ? 32u : 64u;
                    [enc dispatchThreadgroups:MTLSizeMake(nh, cur_N, 1) threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
                    barrier();
                } else {
                    enc_lin(d.wq, d.qb, off_norm, off_q, cur_N, vh, vh, 2u);
                    enc_lin(d.wk, d.kb, off_norm, off_k, cur_N, vh, vh, 2u);
                    enc_lin(d.wv, d.vb, off_norm, off_v, cur_N, vh, vh, 2u);
                    barrier();
                }

                // 3. Tiled Bidirectional FlashAttention -> off_norm
                VitAttnParamsHost ap { cur_N, nh, hd, attn_scale };
                if (pso_attn_mma && cur_N >= 16u) {
                    [enc setComputePipelineState:pso_attn_mma];
                    [enc setBuffer:scratch offset:off_q    atIndex:0];
                    [enc setBuffer:scratch offset:off_k    atIndex:1];
                    [enc setBuffer:scratch offset:off_v    atIndex:2];
                    [enc setBuffer:scratch offset:off_norm atIndex:3];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(nh, (cur_N + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [enc setComputePipelineState:pso_vit_bidir_attn_];
                    [enc setBuffer:scratch offset:off_q    atIndex:0];
                    [enc setBuffer:scratch offset:off_k    atIndex:1];
                    [enc setBuffer:scratch offset:off_v    atIndex:2];
                    [enc setBuffer:scratch offset:off_norm atIndex:3];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(nh, (cur_N + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                barrier();

                // 4. Output Projection + Fused Bias + Residual Add directly into off_x
                enc_lin(d.wo, d.ob, off_norm, off_x, cur_N, vh, vh, 3u);
                barrier();

                // 5. Pre-FFN LayerNorm -> FC1+Bias+GELU -> FC2+Bias+Residual Add into off_x
                enc_ln(d.ln2_w, d.ln2_b, off_x, off_norm, cur_N, vh);
                barrier();
                enc_lin(d.fc1_w, d.fc1_b, off_norm, off_work, cur_N, vff, vh, 4u);
                barrier();
                enc_lin(d.fc2_w, d.fc2_b, off_work, off_x, cur_N, vh, vff, 3u);
                barrier();

                // 6. Optional Qwen3-VL DeepStack Merger Branch
                if (d.ds_fc1_w.data && vp.out_deepstack && ds_idx < n_ds_actual) {
                    enc_ln(d.ds_norm_w, d.ds_norm_b, off_x, off_norm, n_out, m_dim);
                    barrier();
                    enc_lin(d.ds_fc1_w, d.ds_fc1_b, off_norm, off_work, n_out, d.ds_fc1_dim, m_dim, 4u);
                    barrier();
                    enc_lin(d.ds_fc2_w, d.ds_fc2_b, off_work, off_ds_all + ds_idx * ds_one_bytes,
                            n_out, vp.llm_hidden_dim, d.ds_fc1_dim, 2u);
                    barrier();
                    ++ds_idx;
                }

                // 7. Optional MiniCPM-V 4.7 Intra-ViT 2x2 Window Attention + 4->1 Downsample Merger
                if (vp.has_win_merger && l == vp.win_merger_after_layer) {
                    const auto& wm = vp.win_merger;
                    const uint32_t n_ds_w = cur_N / 4u;
                    const uint32_t cat_d  = vh * 4u;
                    enc_spatial(0u, off_x, off_norm, cur_N * vh, cur_w, 2u);
                    barrier();
                    enc_ln(wm.ln1_w, wm.ln1_b, off_norm, off_x, cur_N, vh);
                    barrier();
                    enc_lin(wm.wq, wm.qb, off_x, off_q, cur_N, vh, vh, 2u);
                    enc_lin(wm.wk, wm.kb, off_x, off_k, cur_N, vh, vh, 2u);
                    enc_lin(wm.wv, wm.vb, off_x, off_v, cur_N, vh, vh, 2u);
                    barrier();
                    VitAttnParamsHost wap { n_ds_w, nh, hd, attn_scale };
                    [enc setComputePipelineState:pso_vit_win_attn_4x4_];
                    [enc setBuffer:scratch offset:off_q atIndex:0];
                    [enc setBuffer:scratch offset:off_k atIndex:1];
                    [enc setBuffer:scratch offset:off_v atIndex:2];
                    [enc setBuffer:scratch offset:off_x atIndex:3];
                    [enc setBytes:&wap length:sizeof(wap) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(nh, n_ds_w, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    barrier();
                    enc_lin(wm.wo, wm.ob, off_x, off_norm, cur_N, vh, vh, 3u);
                    barrier();
                    enc_spatial(1u, off_norm, off_x, n_ds_w * vh, 0u, 2u);
                    barrier();
                    enc_ln(wm.ds_ln_w, wm.ds_ln_b, off_norm, off_norm, n_ds_w, cat_d);
                    barrier();
                    enc_lin(wm.ds_up_w, wm.ds_up_b, off_norm, off_work, n_ds_w, wm.ds_ffn_dim, cat_d, 4u);
                    barrier();
                    enc_lin(wm.ds_down_w, wm.ds_down_b, off_work, off_x, n_ds_w, vh, wm.ds_ffn_dim, 3u);
                    barrier();
                    cur_N = n_ds_w;
                    cur_w /= 2u;
                }
            }

            if (vp.post_ln_w.data) {
                enc_ln(vp.post_ln_w, vp.post_ln_b, off_x, off_x, cur_N, vh);
                if (has_proj) barrier();
            }

            // 8. Optional Trailing Spatial-Merge Multimodal Projector -> off_proj
            if (has_proj) {
                size_t cat_off = off_x;
                if (!vp.proj_pre_merged && vp.proj_merge > 1u) {
                    enc_spatial(0u, off_x, off_norm, cur_N * vh, cur_w, vp.proj_merge);
                    barrier();
                    cat_off = off_norm;
                }
                if (vp.proj_ln_w.data) {
                    enc_ln_eps(vp.proj_ln_w, vp.proj_ln_b, cat_off, cat_off, n_proj_out, proj_cat_dim, vp.proj_ln_eps);
                    barrier();
                }
                if (vp.proj_linear_w.data) {
                    enc_lin(vp.proj_linear_w, vp.proj_linear_b, cat_off, off_proj,
                            n_proj_out, vp.llm_hidden_dim, proj_cat_dim, vp.proj_linear_b.data ? 2u : 0u);
                } else {
                    enc_lin(vp.proj_up_w, vp.proj_up_b, cat_off, off_work,
                            n_proj_out, vp.proj_up_dim, proj_cat_dim, vp.proj_gelu_erf ? 5u : 4u);
                    barrier();
                    enc_lin(vp.proj_down_w, vp.proj_down_b, off_work, off_proj,
                            n_proj_out, vp.llm_hidden_dim, vp.proj_up_dim, 2u);
                }
            }

            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted) return false;

            if (vp.x_inout && (!has_proj || vp.writeback_x_inout)) {
                std::memcpy(vp.x_inout, sb + off_x, size_t(cur_N) * vh * sizeof(float));
            }
            if (has_proj) {
                std::memcpy(vp.out_projected, sb + off_proj, size_t(n_proj_out) * vp.llm_hidden_dim * sizeof(float));
            }
            if (n_ds_actual > 0 && vp.out_deepstack) {
                const size_t h = vp.llm_hidden_dim;
                for (uint32_t di = 0; di < n_ds_actual; ++di) {
                    const auto* ds_src = reinterpret_cast<const float*>(sb + off_ds_all + di * ds_one_bytes);
                    for (uint32_t t = 0; t < n_out; ++t) {
                        std::memcpy(vp.out_deepstack + (size_t(t) * vp.n_deepstack_layers + di) * h,
                                    ds_src + size_t(t) * h, h * sizeof(float));
                    }
                }
            }
            return true;
        }
    }

