// Internal `MetalBackend::forward_llm_unified_graph` included inside `metal_backend.mm`.
    bool forward_llm_unified_graph(const LlmGraphRunParams& rp) override {
        if (!graph_ready_ || !is_foreground_.load(std::memory_order_relaxed)) return false;
        if (!rp.kv_cache || !rp.input_embeds || rp.batch_m == 0 || rp.batch_m > graph_max_m_) return false;
        if (rp.kv_cache->is_lastkv_mode() != graph_desc_.has_lastkv) return false;
        if (graph_desc_.has_lastkv && rp.kv_cache->lastkv_chunk_size() > 0 && rp.batch_m > rp.kv_cache->lastkv_chunk_size()) return false;
        const bool is_2zone = rp.kv_cache->is_turbo3_2zone_kv() && rp.kv_cache->has_hot_ring();
        if ((rp.kv_cache->is_turbo3_2zone_kv() || rp.kv_cache->has_hot_ring()) && !is_2zone) return false;
        if (rp.compute_all_logits && rp.batch_m > 4u) return false;

        std::lock_guard<std::mutex> lk(gpu_mu_);

        id<MTLBuffer> kv_buf = bind_nocopy_cached(rp.kv_cache->raw_kv_mmap_base(), rp.kv_cache->raw_kv_total_bytes());
        if (!kv_buf) return false;

        const uint32_t pre_hot_floor  = (rp.start_pos > rp.kv_cache->hot_max_written_end()) ? rp.start_pos : rp.kv_cache->hot_valid_floor();
        const uint32_t pre_hot_end    = rp.kv_cache->hot_max_written_end();
        id<MTLBuffer> hot_buf   = nil;
        id<MTLBuffer> quest_buf = nil;
        if (is_2zone) {
            if (!pso_2zone_store_) pso_2zone_store_ = make_pso(@"prt_2zone_hot_fp16_store");
            if (!pso_quest_upd_)   pso_quest_upd_   = make_pso(@"prt_quest_update_pages");
            if (!pso_2zone_store_ || !pso_quest_upd_) return false;
            hot_buf = bind_nocopy_cached(rp.kv_cache->raw_hot_mmap_base(), rp.kv_cache->raw_hot_mmap_bytes());
            if (!hot_buf) return false;
            if (rp.kv_cache->has_quest_bounds()) {
                quest_buf = bind_nocopy_cached(rp.kv_cache->raw_quest_mmap_base(), rp.kv_cache->raw_quest_mmap_bytes());
                if (!quest_buf) return false;
            }
            rp.kv_cache->prepare_hot_ring_gpu_write(rp.start_pos, rp.batch_m);
        }

        const uint32_t pre_cons_floor = (rp.start_pos > rp.kv_cache->lastkv_max_written_end()) ? rp.start_pos : rp.kv_cache->lastkv_valid_floor();
        const uint32_t pre_cons_end   = rp.kv_cache->lastkv_max_written_end();
        id<MTLBuffer> cons_buf = nil;
        if (graph_desc_.has_lastkv && rp.kv_cache->lastkv_num_consumers() > 0u) {
            if (!pso_lkv_gqa_ || !pso_lkv_store_) return false;
            cons_buf = bind_nocopy_cached(rp.kv_cache->raw_cons_mmap_base(), rp.kv_cache->raw_cons_mmap_bytes());
            if (!cons_buf) return false;
            rp.kv_cache->prepare_lastkv_consumer_gpu_write(rp.start_pos, rp.batch_m);
        }

        id<MTLBuffer> rec_buf = nil;
        if (graph_desc_.hybrid_qwen35 || graph_desc_.hybrid_lfm2 || graph_desc_.is_qwen4) {
            rec_buf = bind_nocopy_cached(rp.kv_cache->recurrent_data(), rp.kv_cache->recurrent_mmap_bytes());
            if (!rec_buf) return false;
        }
        id<MTLBuffer> ple_buf = nil;
        if (graph_desc_.is_qwen4 && graph_desc_.has_ple && rp.ple_emb) {
            ple_buf = bind_nocopy_cached(rp.kv_cache->ple_conv_state(), rp.kv_cache->ple_conv_mmap_bytes());
            if (!ple_buf) return false;
        }
        id<MTLBuffer> qsa_buf = nil;
        if (graph_desc_.is_qwen4 && graph_desc_.indexer_kpool > 1u && rp.kv_cache->raw_qsa_mmap_base()) {
            qsa_buf = bind_nocopy_cached(rp.kv_cache->raw_qsa_mmap_base(), rp.kv_cache->raw_qsa_total_bytes());
            if (!qsa_buf) return false;
        }
        id<MTLBuffer> rec_snap_buf = nil;
        if (rp.rec_step0_snap_buf && rp.kv_cache->recurrent_mmap_bytes() > 0) {
            rec_snap_buf = bind_nocopy_cached(rp.rec_step0_snap_buf, rp.kv_cache->recurrent_mmap_bytes());
            if (!rec_snap_buf) return false;
        }
        id<MTLBuffer> ple_snap_buf = nil;
        if (rp.ple_step0_snap_buf && rp.kv_cache->ple_conv_mmap_bytes() > 0) {
            ple_snap_buf = bind_nocopy_cached(rp.ple_step0_snap_buf, rp.kv_cache->ple_conv_mmap_bytes());
            if (!ple_snap_buf) return false;
        }

        const auto& gd = graph_desc_;
        const auto& L  = graph_layout_;
        const uint32_t M   = rp.batch_m;
        const uint32_t h   = gd.hidden_dim;
        const uint32_t ffn = gd.ffn_dim;
        const uint32_t nh  = gd.n_heads;
        const uint32_t nkv = gd.n_kv_heads;
        const uint32_t hd  = gd.head_dim;
        const uint32_t q_dim  = nh * hd;
        const uint32_t kv_dim = nkv * hd;
        const uint32_t hc     = gd.is_qwen4 ? gd.hc_mult : 1u;
        const uint32_t hc_dim = hc * h;
        const uint32_t hc_lr  = gd.hc_low_rank;
        const uint32_t kv_mode = rp.kv_cache->is_k8v3_kv() ? 3u
                               : ((rp.kv_cache->is_turbo3_kv() || is_2zone) ? 2u : (rp.kv_cache->is_q4_kv() ? 1u : 0u));
        const uint64_t kv_layer_stride   = rp.kv_cache->raw_kv_layer_stride_bytes();
        const uint64_t kv_v_layer_stride = rp.kv_cache->raw_v_layer_stride_bytes();
        const uint64_t kv_half_bytes     = rp.kv_cache->raw_kv_half_bytes();
        const float base_attn_scale = (gd.attn_scale_override > 0.0f)
            ? gd.attn_scale_override
            : (1.0f / std::sqrt(static_cast<float>(hd)));
        const float attn_scale = (gd.rope_yarn_attn_factor * gd.rope_yarn_attn_factor) * base_attn_scale;

        auto* sb_bytes = static_cast<uint8_t*>([graph_scratch_ contents]);
        std::memcpy(sb_bytes + L.x, rp.input_embeds, size_t(M) * h * sizeof(float));
        if (gd.is_qwen4 && gd.has_ple && rp.ple_emb) {
            std::memcpy(sb_bytes + L.ple_emb, rp.ple_emb, size_t(M) * gd.ple_dim * sizeof(float));
        }
        const bool has_g4_ple = (gd.is_gemma4 && gd.gemma4_ple_dim > 0u && rp.ple_emb &&
                                 gd.gemma4_ple_model_proj.data && gd.gemma4_ple_proj_norm.data);
        if (has_g4_ple) {
            std::memcpy(sb_bytes + L.g4_ple_in, rp.ple_emb,
                        size_t(M) * size_t(gd.n_layers) * gd.gemma4_ple_dim * sizeof(float));
        }
        if (rp.pos_4d && gd.use_imrope) {
            std::memcpy(sb_bytes + L.pos4d, rp.pos_4d, size_t(M) * 4ULL * sizeof(int32_t));
        }
        const bool has_ds = (gd.use_imrope && rp.deepstack_data && rp.deepstack_count > 0 &&
                             rp.deepstack_n_layers > 0 && rp.deepstack_n_layers <= 3u);
        if (has_ds) {
            std::memcpy(sb_bytes + L.ds_buf, rp.deepstack_data,
                        size_t(rp.deepstack_count) * rp.deepstack_n_layers * h * sizeof(float));
        }
        const int out_slot = tensor_type_to_slot(gd.output_weight.type);
        const bool use_sparse = (rp.out_logits && !rp.compute_all_logits &&
                                 rp.active_logit_rows && rp.num_active_logit_rows > 0 &&
                                 rp.num_active_logit_rows * 8u < gd.vocab_size &&
                                 out_slot >= 0 && pso_sparse_spec_[out_slot] != nil);
        if (use_sparse) {
            std::memcpy(sb_bytes + L.row_ids, rp.active_logit_rows, size_t(rp.num_active_logit_rows) * sizeof(uint32_t));
        }
        const int lm_rms_idx = gd.is_qwen4 ? 0 : 1;
        const bool do_gpu_argmax = (rp.out_argmax_token && rp.out_argmax_computed &&
                                    gd.final_logit_softcap <= 0.0f &&
                                    (!rp.compute_all_logits || rp.out_argmax_all_m) && !use_sparse &&
                                    out_slot >= 0 &&
                                    (rp.out_argmax_all_m && M > 1u
                                        ? (M <= 4u && pso_lm_argmax_m_[0][out_slot] != nil)
                                        : (pso_lm_argmax_[lm_rms_idx][out_slot] != nil)));
        const bool need_logits = (rp.out_logits != nullptr) || do_gpu_argmax;

        id<MTLComputePipelineState> gqa_pso = gd.is_gemma4 ? nil : get_gqa_pso(hd);
        id<MTLComputePipelineState> gqa_flash_pso = (!gd.is_gemma4 && (hd == 64u || hd == 128u || hd == 256u)) ? get_gqa_flash_pso(hd) : nil;
        id<MTLComputePipelineState> gqa_qsa_pso = (qsa_buf != nil) ? get_gqa_qsa_pso(hd) : nil;
        id<MTLComputePipelineState> gqa_2zone_pso = is_2zone ? get_gqa_2zone_pso(hd) : nil;
        if ((!gd.is_gemma4 && !gqa_pso) || (gd.is_gemma4 && (!pso_g4_qk_512_ || !pso_g4_gqa_512_)) || (is_2zone && !gqa_2zone_pso)) return false;

        auto woff = [&](const GraphTensorRef& ref) -> uint64_t {
            return ref.data ? static_cast<uint64_t>(static_cast<const uint8_t*>(ref.data) - graph_wbase_) : 0ULL;
        };

        @autoreleasepool {
            id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

            id<MTLResource> res_scratch = graph_scratch_;
            id<MTLResource> res_s_kv[5] = { graph_scratch_, kv_buf, nil, nil, nil };
            NSUInteger n_res_kv = 2u;
            if (hot_buf)   res_s_kv[n_res_kv++] = hot_buf;
            if (quest_buf) res_s_kv[n_res_kv++] = quest_buf;
            if (cons_buf)  res_s_kv[n_res_kv++] = cons_buf;
            id<MTLResource> res_s_rec[3] = { graph_scratch_, rec_buf, rec_snap_buf ? rec_snap_buf : rec_buf };
            id<MTLResource> res_s_ple[3] = { graph_scratch_, ple_buf, ple_snap_buf ? ple_snap_buf : ple_buf };
            id<MTLResource> res_s_qsa[2] = { graph_scratch_, qsa_buf };
            auto barrier = [&]() {
                [enc memoryBarrierWithResources:&res_scratch count:1];
            };
            auto barrier_kv = [&]() {
                [enc memoryBarrierWithResources:res_s_kv count:n_res_kv];
            };
            auto barrier_rec = [&]() {
                [enc memoryBarrierWithResources:res_s_rec count:(rec_snap_buf ? 3 : 2)];
            };
            auto barrier_ple = [&]() {
                [enc memoryBarrierWithResources:res_s_ple count:(ple_snap_buf ? 3 : 2)];
            };
            auto barrier_qsa = [&]() {
                [enc memoryBarrierWithResources:res_s_qsa count:2];
            };

            auto enc_rmsnorm = [&](size_t x_off, const GraphTensorRef& w, size_t y_off, uint32_t rows, uint32_t dim,
                                   uint32_t add_res = 0u, float res_scale = 1.0f) {
                RmsParamsHost rp_h { woff(w), rows, dim, gd.rms_eps, add_res, res_scale };
                [enc setComputePipelineState:pso_rmsnorm_];
                [enc setBuffer:graph_scratch_ offset:x_off atIndex:0];
                [enc setBuffer:graph_wbuf_    offset:0     atIndex:1];
                [enc setBuffer:graph_scratch_ offset:y_off atIndex:2];
                [enc setBytes:&rp_h length:sizeof(rp_h) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            };

            auto enc_linear = [&](const GraphTensorRef& w, size_t x_off, size_t y_off,
                                  uint32_t m_cnt, uint32_t out_d, uint32_t in_d,
                                  uint32_t mode, float scale, const GraphTensorRef& bias = {},
                                  const GraphTensorRef& rms_w = {}) {
                const bool use_rms = (rms_w.data != nullptr && m_cnt < 8u);
                MvParamsHost mp { woff(w), woff(bias), use_rms ? woff(rms_w) : 0ULL, m_cnt, out_d, in_d, mode, scale, gd.rms_eps };
                const bool is_float_t = (w.type == TensorType::F16 || w.type == TensorType::BF16 || w.type == TensorType::F32);
                const int slot = tensor_type_to_slot(w.type);
                if (m_cnt >= 8u && slot >= 0 && (is_float_t || (in_d % 32u == 0))) {
                    if (m_cnt <= 10u) {
                        [enc setComputePipelineState:pso_gemm8x32_[slot]];
                        [enc setBuffer:graph_wbuf_    offset:0     atIndex:0];
                        [enc setBuffer:graph_scratch_ offset:x_off atIndex:1];
                        [enc setBuffer:graph_scratch_ offset:y_off atIndex:2];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((out_d + 31u) / 32u, (m_cnt + 7u) / 8u, 1)
                            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    } else if (m_cnt >= 64u && pso_gemm64x32_[slot] != nil) {
                        [enc setComputePipelineState:pso_gemm64x32_[slot]];
                        [enc setBuffer:graph_wbuf_    offset:0     atIndex:0];
                        [enc setBuffer:graph_scratch_ offset:x_off atIndex:1];
                        [enc setBuffer:graph_scratch_ offset:y_off atIndex:2];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((out_d + 31u) / 32u, (m_cnt + 63u) / 64u, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        [enc setComputePipelineState:pso_gemm32x32_[slot]];
                        [enc setBuffer:graph_wbuf_    offset:0     atIndex:0];
                        [enc setBuffer:graph_scratch_ offset:x_off atIndex:1];
                        [enc setBuffer:graph_scratch_ offset:y_off atIndex:2];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((out_d + 31u) / 32u, (m_cnt + 31u) / 32u, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                } else {
                    const int ri = use_rms ? 1 : 0;
                    id<MTLComputePipelineState> pso = nil;
                    const uint32_t rows_per_tg = 2u;
                    if      (w.type == TensorType::Q4_0) pso = pso_q4_0_mv_[ri];
                    else if (w.type == TensorType::Q4_1) pso = pso_q4_1_mv_[ri];
                    else if (w.type == TensorType::Q5_0) pso = pso_q5_0_mv_[ri];
                    else if (w.type == TensorType::Q5_1) pso = pso_q5_1_mv_[ri];
                    else if (w.type == TensorType::Q8_0) pso = pso_q8_0_mv_[ri];
                    else if (w.type == TensorType::Q2_K) pso = pso_q2_k_mv_[ri];
                    else if (w.type == TensorType::Q3_K) pso = pso_q3_k_mv_[ri];
                    else if (w.type == TensorType::Q4_K)   pso = pso_q4_k_mv_[ri];
                    else if (w.type == TensorType::Q5_K)   pso = pso_q5_k_mv_[ri];
                    else if (w.type == TensorType::Q6_K)   pso = pso_q6_k_mv_[ri];
                    else if (w.type == TensorType::IQ4_NL) pso = pso_iq4_nl_mv_[ri];
                    else if (w.type == TensorType::IQ4_XS) pso = pso_iq4_xs_mv_[ri];
                    else                                   pso = pso_float_mv_[ri][slot];
                    [enc setComputePipelineState:pso];
                    [enc setBuffer:graph_wbuf_    offset:0     atIndex:0];
                    [enc setBuffer:graph_scratch_ offset:x_off atIndex:1];
                    [enc setBuffer:graph_scratch_ offset:y_off atIndex:2];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((out_d + rows_per_tg - 1u) / rows_per_tg, m_cnt, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
            };

            const bool fuse_rms_decode = (M < 8u);

            auto enc_ffn = [&](const LlmLayerGraphDesc& lw, const GraphTensorRef& norm_w, float res_scale, uint32_t layer_ffn = 0u) {
                const uint32_t eff_ffn = layer_ffn ? layer_ffn : ffn;
                const size_t ffn_in = fuse_rms_decode ? L.x : L.xn;
                const GraphTensorRef ffn_rms = fuse_rms_decode ? norm_w : GraphTensorRef{};
                if (!fuse_rms_decode) {
                    enc_rmsnorm(L.x, norm_w, L.xn, M, h);
                    barrier();
                }
                const bool fused_gu = (!gd.ffn_gelu && M < 8u && lw.w_gate.type == lw.w_up.type &&
                    (lw.w_gate.type == TensorType::Q4_0 || lw.w_gate.type == TensorType::Q8_0 || lw.w_gate.type == TensorType::Q4_K));
                if (fused_gu) {
                    const int ri = fuse_rms_decode ? 1 : 0;
                    GateUpParamsHost gp { woff(lw.w_gate), woff(lw.w_up), fuse_rms_decode ? woff(norm_w) : 0ULL, M, eff_ffn, h, gd.rms_eps };
                    id<MTLComputePipelineState> pso = (lw.w_gate.type == TensorType::Q4_0) ? pso_q4_0_gu_[ri]
                        : ((lw.w_gate.type == TensorType::Q8_0) ? pso_q8_0_gu_[ri] : pso_q4_k_gu_[ri]);
                    [enc setComputePipelineState:pso];
                    [enc setBuffer:graph_wbuf_    offset:0      atIndex:0];
                    [enc setBuffer:graph_scratch_ offset:ffn_in atIndex:1];
                    [enc setBuffer:graph_scratch_ offset:L.act  atIndex:2];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(eff_ffn, M, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    barrier();
                } else {
                    enc_linear(lw.w_gate, ffn_in, L.gate, M, eff_ffn, h, 0u, 1.0f, {}, ffn_rms);
                    enc_linear(lw.w_up,   ffn_in, L.up,   M, eff_ffn, h, 0u, 1.0f, {}, ffn_rms);
                    barrier();
                    uint32_t n_el = M * eff_ffn;
                    [enc setComputePipelineState:(gd.ffn_gelu ? pso_geglu_ : pso_swiglu_)];
                    [enc setBuffer:graph_scratch_ offset:L.gate atIndex:0];
                    [enc setBuffer:graph_scratch_ offset:L.up   atIndex:1];
                    [enc setBuffer:graph_scratch_ offset:L.act  atIndex:2];
                    [enc setBytes:&n_el length:sizeof(n_el) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((n_el + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barrier();
                }
                if (lw.post_ffn_norm.data) {
                    enc_linear(lw.w_down, L.act, L.xn, M, h, eff_ffn, 0u, 1.0f);
                    barrier();
                    enc_rmsnorm(L.xn, lw.post_ffn_norm, L.x, M, h, 1u, res_scale);
                    barrier();
                } else {
                    enc_linear(lw.w_down, L.act, L.x, M, h, eff_ffn, 1u, res_scale);
                    barrier();
                }
            };

            auto enc_moe_ffn = [&](const LlmLayerGraphDesc& lw, size_t x_in_off, size_t out_off,
                                   bool add_residual, float res_scale) {
                const uint32_t n_exp = gd.n_experts;
                const uint32_t top_k = gd.n_experts_used;
                const uint32_t e_ffn = gd.expert_ffn_dim;
                const uint32_t s_ffn = gd.shared_ffn_dim;
                const bool has_sh = (lw.ffn_gate_shexp.data && lw.ffn_up_shexp.data && lw.ffn_down_shexp.data);
                const bool has_sh_gate = has_sh && (lw.ffn_gate_inp_shexp.data != nullptr);

                // Step 1: Router + Shared Expert (fused gate+up+swiglu when M<8!) CONCURRENTLY!
                const bool fused_sh_gu = (has_sh && M < 8u && lw.ffn_gate_shexp.type == lw.ffn_up_shexp.type &&
                    (lw.ffn_gate_shexp.type == TensorType::Q4_0 || lw.ffn_gate_shexp.type == TensorType::Q8_0 ||
                     lw.ffn_gate_shexp.type == TensorType::Q4_K));
                enc_linear(lw.ffn_gate_inp, x_in_off, L.moe_logits, M, n_exp, h, 0u, 1.0f);
                if (has_sh) {
                    if (has_sh_gate) enc_linear(lw.ffn_gate_inp_shexp, x_in_off, L.moe_sh_gate, M, 1u, h, 0u, 1.0f);
                    if (fused_sh_gu) {
                        GateUpParamsHost gp { woff(lw.ffn_gate_shexp), woff(lw.ffn_up_shexp), 0ULL, M, s_ffn, h, gd.rms_eps };
                        id<MTLComputePipelineState> pso = (lw.ffn_gate_shexp.type == TensorType::Q4_0) ? pso_q4_0_gu_[0]
                            : ((lw.ffn_gate_shexp.type == TensorType::Q8_0) ? pso_q8_0_gu_[0] : pso_q4_k_gu_[0]);
                        [enc setComputePipelineState:pso];
                        [enc setBuffer:graph_wbuf_    offset:0        atIndex:0];
                        [enc setBuffer:graph_scratch_ offset:x_in_off atIndex:1];
                        [enc setBuffer:graph_scratch_ offset:L.act    atIndex:2];
                        [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(s_ffn, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    } else {
                        enc_linear(lw.ffn_gate_shexp, x_in_off, L.gate, M, s_ffn, h, 0u, 1.0f);
                        enc_linear(lw.ffn_up_shexp,   x_in_off, L.up,   M, s_ffn, h, 0u, 1.0f);
                    }
                }
                barrier();

                // Step 2: Top-K Softmax + Shared Expert (Down if fused_sh_gu, else SwiGLU) CONCURRENTLY!
                MoeTopkParamsHost tp { M, n_exp, top_k, gd.expert_weights_scale };
                [enc setComputePipelineState:pso_moe_topk_];
                [enc setBuffer:graph_scratch_ offset:L.moe_logits atIndex:0];
                [enc setBuffer:graph_scratch_ offset:L.moe_ids    atIndex:1];
                [enc setBuffer:graph_scratch_ offset:L.moe_w      atIndex:2];
                [enc setBytes:&tp length:sizeof(tp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                if (has_sh) {
                    if (fused_sh_gu) {
                        enc_linear(lw.ffn_down_shexp, L.act, L.moe_sh_out, M, h, s_ffn, 0u, 1.0f);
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

                // Step 3: Routed Experts Gate+Up+SwiGLU (NR=2!) + Shared Expert Down (if not already done) CONCURRENTLY!
                const bool merged_gu = (lw.ffn_gate_up_exps.data != nullptr);
                const TensorType tg = merged_gu ? lw.ffn_gate_up_exps.type : lw.ffn_gate_exps.type;
                const TensorType tu = merged_gu ? lw.ffn_gate_up_exps.type : lw.ffn_up_exps.type;
                const uint64_t rsg = tensor_row_bytes(tg, h);
                const uint64_t rsu = tensor_row_bytes(tu, h);
                const uint64_t wg_off = merged_gu ? woff(lw.ffn_gate_up_exps) : woff(lw.ffn_gate_exps);
                const uint64_t wu_off = merged_gu ? (woff(lw.ffn_gate_up_exps) + uint64_t(e_ffn) * rsg) : woff(lw.ffn_up_exps);
                const uint64_t eg_str = lw.moe_expert_stride
                    ? static_cast<uint64_t>(lw.moe_expert_stride)
                    : (uint64_t(merged_gu ? (2u * e_ffn) : e_ffn) * rsg);
                const uint64_t eu_str = lw.moe_expert_stride
                    ? static_cast<uint64_t>(lw.moe_expert_stride)
                    : (uint64_t(merged_gu ? (2u * e_ffn) : e_ffn) * rsu);
                MoeGateUpParamsHost gup { wg_off, wu_off, eg_str, eu_str, rsg, rsu, M, top_k, e_ffn, h };
                [enc setComputePipelineState:pso_moe_gu_[tensor_type_to_slot(tg)][tensor_type_to_slot(tu)]];
                [enc setBuffer:graph_wbuf_    offset:0         atIndex:0];
                [enc setBuffer:graph_scratch_ offset:x_in_off  atIndex:1];
                [enc setBuffer:graph_scratch_ offset:L.moe_ids atIndex:2];
                [enc setBuffer:graph_scratch_ offset:L.moe_act atIndex:3];
                [enc setBytes:&gup length:sizeof(gup) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((e_ffn + 1u) / 2u, top_k, M) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                if (has_sh && !fused_sh_gu) {
                    enc_linear(lw.ffn_down_shexp, L.act, L.moe_sh_out, M, h, s_ffn, 0u, 1.0f);
                }
                barrier();

                // Step 4: Routed Experts Down (NR=2!) + Fused Weighted Accum + Shared Expert Gate + Residual Add!
                const uint64_t rsd = tensor_row_bytes(lw.ffn_down_exps.type, e_ffn);
                const uint64_t ed_str = lw.moe_expert_stride
                    ? static_cast<uint64_t>(lw.moe_expert_stride)
                    : (uint64_t(h) * rsd);
                MoeDownParamsHost mdp {
                    woff(lw.ffn_down_exps), ed_str, rsd,
                    M, top_k, e_ffn, h,
                    has_sh ? 1u : 0u, has_sh_gate ? 1u : 0u, add_residual ? 1u : 0u, res_scale
                };
                [enc setComputePipelineState:pso_moe_down_[tensor_type_to_slot(lw.ffn_down_exps.type)]];
                [enc setBuffer:graph_wbuf_    offset:0             atIndex:0];
                [enc setBuffer:graph_scratch_ offset:L.moe_act     atIndex:1];
                [enc setBuffer:graph_scratch_ offset:L.moe_ids     atIndex:2];
                [enc setBuffer:graph_scratch_ offset:L.moe_w       atIndex:3];
                [enc setBuffer:graph_scratch_ offset:L.moe_sh_out  atIndex:4];
                [enc setBuffer:graph_scratch_ offset:L.moe_sh_gate atIndex:5];
                [enc setBuffer:graph_scratch_ offset:out_off       atIndex:6];
                [enc setBytes:&mdp length:sizeof(mdp) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake((h + 1u) / 2u, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                barrier();
            };

            auto enc_hc_norm = [&](size_t in_off, const GraphTensorRef& w, size_t out_off, uint32_t m_cnt) {
                HcNormParamsHost np { woff(w), m_cnt, hc, h, gd.rms_eps };
                [enc setComputePipelineState:pso_hc_norm_];
                [enc setBuffer:graph_scratch_ offset:in_off  atIndex:0];
                [enc setBuffer:graph_wbuf_    offset:0       atIndex:1];
                [enc setBuffer:graph_scratch_ offset:out_off atIndex:2];
                [enc setBytes:&np length:sizeof(np) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(hc, m_cnt, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            };

            // Returns true if inject scalars are stored inline at L.hc_lo_raw[m*(hc_lr+hc) + hc_lr..+hc-1]
            auto enc_hc_mix = [&](size_t in_hc_off, uint32_t m_cnt,
                                  const GraphTensorRef& w_norm, const GraphTensorRef& w_down,
                                  const GraphTensorRef& w_up, const GraphTensorRef& w_inj,
                                  const GraphTensorRef& w_down_inj, size_t out_mixed_off, size_t out_inj_off) -> bool {
                const float inv_hc = 1.0f / static_cast<float>(hc);
                enc_hc_norm(in_hc_off, w_norm, L.hc_xn, m_cnt);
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
                    [enc setBuffer:graph_scratch_ offset:L.hc_lo_raw  atIndex:0];
                    [enc setBuffer:graph_scratch_ offset:L.hc_lo      atIndex:1];
                    [enc setBuffer:graph_scratch_ offset:out_inj_off  atIndex:2];
                    [enc setBytes:&sp length:sizeof(sp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((tot + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barrier();
                } else {
                    enc_linear(w_down, L.hc_xn, L.hc_lo_raw, m_cnt, hc_lr, hc_dim, 0u, inv_hc);
                    if (out_inj_off && w_inj.data) {
                        enc_linear(w_inj, L.hc_xn, out_inj_off, m_cnt, hc, hc_dim, 0u, inv_hc);
                    }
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

            auto enc_hc_combine = [&](size_t blk_out_off, uint32_t m_cnt, bool inj_inline_in_raw) {
                HcCombineParamsHost cp {
                    m_cnt, hc, h,
                    inj_inline_in_raw ? (hc_lr + hc) : hc,
                    inj_inline_in_raw ? hc_lr : 0u
                };
                [enc setComputePipelineState:pso_hc_combine_];
                [enc setBuffer:graph_scratch_ offset:L.res_hc                                atIndex:0];
                [enc setBuffer:graph_scratch_ offset:blk_out_off                           atIndex:1];
                [enc setBuffer:graph_scratch_ offset:(inj_inline_in_raw ? L.hc_lo_raw : L.hc_inj) atIndex:2];
                [enc setBytes:&cp length:sizeof(cp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((m_cnt * hc_dim + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();
            };

            auto lkv_dt_code = [](const GraphTensorRef& r) -> uint32_t {
                if (!r.data) return 0u;
                if (r.type == TensorType::F32) return 1u;
                if (r.type == TensorType::F16) return 2u;
                return (r.type == TensorType::BF16) ? 3u : 0u;
            };

            auto enc_qk_rope_kv_and_gqa = [&](uint32_t kv_slot,
                                              size_t q_src_off, size_t q_dst_off,
                                              size_t k_off, size_t v_off, size_t attn_out_off,
                                              const GraphTensorRef& qn, const GraphTensorRef& kn,
                                              bool q_interleaved_gate,
                                              const LlmLayerGraphDesc* qsa_lw = nullptr,
                                              bool qsa_need_sparse = false,
                                              float layer_rope_theta = 0.0f,
                                              const LlmLayerGraphDesc* lkv_lw = nullptr,
                                              bool lkv_donor_qsa = false,
                                              uint32_t swa_window = 0u) {
                const bool is_lkv_cons = (lkv_lw != nullptr && lkv_lw->lkv_consumer_slot >= 0);
                const uint64_t kl_off = uint64_t(kv_slot) * kv_layer_stride;
                const uint64_t vl_off = kv_half_bytes + uint64_t(kv_slot) * kv_v_layer_stride;
                const uint32_t rdims = gd.rope_dims ? gd.rope_dims : hd;
                const float eff_theta = (layer_rope_theta > 0.0f) ? layer_rope_theta : gd.rope_theta;
                const int32_t sect_d = std::max<int32_t>(1, gd.mrope_sections[0] + gd.mrope_sections[1] + gd.mrope_sections[2] + gd.mrope_sections[3]);
                uint32_t flg = 0u;
                if (gd.rope_neox || rp.pos_4d != nullptr) flg |= 1u;
                if (rp.pos_4d != nullptr && gd.use_imrope) flg |= 2u;
                if (qn.data) flg |= 4u;
                if (kn.data) flg |= 8u;
                if (kv_mode == 1u) flg |= 16u;
                else if (kv_mode == 2u) flg |= 64u;
                else if (kv_mode == 3u) flg |= 128u;
                if (q_interleaved_gate) flg |= 32u;
                if (is_2zone && !is_lkv_cons) flg |= 256u;
                if (is_lkv_cons) flg |= 512u;

                const uint64_t hot_row_f16 = uint64_t(nkv) * uint64_t(hd) * sizeof(uint16_t);
                const uint64_t hot_ring_lstride = uint64_t(rp.kv_cache->hot_ring_capacity()) * hot_row_f16;
                const uint64_t pin_lstride      = uint64_t(rp.kv_cache->pinned_fp16_capacity()) * hot_row_f16;
                const uint32_t eff_hot_slot     = is_lkv_cons ? gd.lastkv_donor_slot : kv_slot;
                const uint64_t hot_k_loff  = is_2zone ? (rp.kv_cache->raw_hot_k_ring_offset_bytes() + uint64_t(eff_hot_slot) * hot_ring_lstride) : 0ULL;
                const uint64_t hot_v_loff  = is_2zone ? (rp.kv_cache->raw_hot_v_ring_offset_bytes() + uint64_t(eff_hot_slot) * hot_ring_lstride) : 0ULL;
                const uint64_t pin_k_loff  = is_2zone ? (rp.kv_cache->raw_pin_k_offset_bytes()      + uint64_t(eff_hot_slot) * pin_lstride)      : 0ULL;
                const uint64_t pin_v_loff  = is_2zone ? (rp.kv_cache->raw_pin_v_offset_bytes()      + uint64_t(eff_hot_slot) * pin_lstride)      : 0ULL;
                const uint64_t pin_map_off = is_2zone ? rp.kv_cache->raw_pos_to_pin_offset_bytes() : 0ULL;
                const uint64_t quest_loff  = (is_2zone && !is_lkv_cons && quest_buf != nil) ? (uint64_t(kv_slot) * rp.kv_cache->raw_quest_layer_stride_bytes()) : 0ULL;

                QkRopeKvParamsHost qkp {
                    woff(qn), woff(kn), kl_off, vl_off,
                    M, rp.start_pos, nh, nkv, hd, rdims, rp.rope_base, flg,
                    gd.mrope_sections[0], gd.mrope_sections[1], gd.mrope_sections[2], sect_d,
                    eff_theta, gd.rms_eps,
                    gd.rope_scaling_type, gd.rope_orig_ctx, gd.rope_scaling_factor, gd.attn_temp_scale
                };
                [enc setComputePipelineState:pso_qk_rope_kv_];
                [enc setBuffer:graph_scratch_ offset:q_src_off atIndex:0];
                [enc setBuffer:graph_scratch_ offset:q_dst_off atIndex:1];
                [enc setBuffer:graph_scratch_ offset:k_off     atIndex:2];
                [enc setBuffer:graph_scratch_ offset:v_off     atIndex:3];
                [enc setBuffer:graph_wbuf_    offset:0         atIndex:4];
                [enc setBuffer:graph_scratch_ offset:L.pos4d   atIndex:5];
                [enc setBuffer:kv_buf         offset:0         atIndex:6];
                [enc setBytes:&qkp length:sizeof(qkp) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(is_lkv_cons ? (nh + nkv) : (nh + 2u * nkv), M, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                if (is_lkv_cons) {
                    const uint32_t cslot = static_cast<uint32_t>(lkv_lw->lkv_consumer_slot);
                    const uint32_t dslot = gd.lastkv_donor_slot;
                    if (lkv_donor_qsa && qsa_buf != nil && rp.start_pos > 0u) {
                        QsaQnormParamsHost qnp {
                            woff(lkv_lw->index_q_norm), 1u, gd.indexer_n_head, gd.indexer_head_size,
                            rdims, rp.rope_base, gd.rope_theta, gd.rms_eps,
                            gd.rope_scaling_type, gd.rope_orig_ctx, gd.rope_scaling_factor
                        };
                        [enc setComputePipelineState:pso_qsa_qnorm_];
                        [enc setBuffer:graph_scratch_ offset:L.qsa_q atIndex:0];
                        [enc setBuffer:graph_wbuf_    offset:0       atIndex:1];
                        [enc setBytes:&qnp length:sizeof(qnp) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(gd.indexer_n_head, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        barrier();
                        const uint32_t n_top_p   = std::max<uint32_t>(1u, gd.indexer_top_k / gd.indexer_kpool);
                        const uint32_t max_pools = std::max<uint32_t>(1u, graph_max_ctx_ / gd.indexer_kpool);
                        const uint64_t d_pool_off = rp.kv_cache->raw_qsa_pool_base_offset_bytes() +
                                                    uint64_t(dslot) * rp.kv_cache->raw_qsa_pool_layer_stride_bytes();
                        QsaTopkParamsHost tkp {
                            d_pool_off, 1u, rp.start_pos - 1u, gd.indexer_n_head, gd.indexer_head_size,
                            gd.indexer_kpool, n_top_p, max_pools,
                            1.0f / std::sqrt(static_cast<float>(gd.indexer_head_size))
                        };
                        [enc setComputePipelineState:pso_qsa_topk_];
                        [enc setBuffer:graph_scratch_ offset:L.qsa_q         atIndex:0];
                        [enc setBuffer:qsa_buf        offset:0               atIndex:1];
                        [enc setBuffer:graph_scratch_ offset:L.qsa_scores    atIndex:2];
                        [enc setBuffer:graph_scratch_ offset:L.qsa_sel_pools atIndex:3];
                        [enc setBuffer:graph_scratch_ offset:L.qsa_sel_cnt   atIndex:4];
                        [enc setBytes:&tkp length:sizeof(tkp) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    barrier_kv();

                    const uint32_t ad_types =
                        (lkv_dt_code(lkv_lw->lkv_mk_rope_a) <<  0) |
                        (lkv_dt_code(lkv_lw->lkv_mk_rope_b) <<  2) |
                        (lkv_dt_code(lkv_lw->lkv_mk_nope)   <<  4) |
                        (lkv_dt_code(lkv_lw->lkv_mv)        <<  6) |
                        (lkv_dt_code(lkv_lw->lkv_dynq_w1)   <<  8) |
                        (lkv_dt_code(lkv_lw->lkv_dynq_w2)   << 10) |
                        (lkv_dt_code(lkv_lw->lkv_dynq_w3)   << 12) |
                        (lkv_dt_code(lkv_lw->lkv_dyno_w1)   << 14) |
                        (lkv_dt_code(lkv_lw->lkv_dyno_wq)   << 16) |
                        (lkv_dt_code(lkv_lw->lkv_dyno_w2)   << 18);
                    const uint32_t n_top_p = (gd.indexer_kpool > 0u) ? std::max<uint32_t>(1u, gd.indexer_top_k / gd.indexer_kpool) : 0u;
                    LastKvGqaParamsHost lkp {
                        uint64_t(dslot) * kv_layer_stride,
                        kv_half_bytes + uint64_t(dslot) * kv_v_layer_stride,
                        rp.kv_cache->raw_cons_k_sink_off(cslot), rp.kv_cache->raw_cons_v_sink_off(cslot),
                        rp.kv_cache->raw_cons_k_ring_off(cslot), rp.kv_cache->raw_cons_v_ring_off(cslot),
                        rp.kv_cache->raw_cons_k_pin_off(cslot),  rp.kv_cache->raw_cons_v_pin_off(cslot),
                        rp.kv_cache->raw_cons_pos_to_pin_off(),
                        hot_k_loff, hot_v_loff, pin_k_loff, pin_v_loff, pin_map_off,
                        woff(lkv_lw->lkv_mk_rope_a), woff(lkv_lw->lkv_mk_rope_b),
                        woff(lkv_lw->lkv_mk_nope),   woff(lkv_lw->lkv_mv),
                        woff(lkv_lw->lkv_dynq_w1),   woff(lkv_lw->lkv_dynq_w2), woff(lkv_lw->lkv_dynq_w3),
                        woff(lkv_lw->lkv_dyno_w1),   woff(lkv_lw->lkv_dyno_wq), woff(lkv_lw->lkv_dyno_w2),
                        M, rp.start_pos, nh, nkv, hd,
                        kv_mode, is_2zone ? 1u : 0u, lkv_lw->lkv_xhdual ? 1u : 0u,
                        rp.kv_cache->lastkv_chunk_size(), rp.kv_cache->lastkv_sink_tokens(),
                        rp.kv_cache->lastkv_ring_capacity(), pre_cons_floor, pre_cons_end,
                        rp.kv_cache->pinned_len(), rp.kv_cache->max_seq_len(),
                        gd.lastkv_rotary_dim, gd.lastkv_dyn_rank, ad_types,
                        is_2zone ? rp.kv_cache->hot_window_tokens() : 0u,
                        is_2zone ? rp.kv_cache->hot_ring_capacity() : 0u,
                        pre_hot_floor, pre_hot_end,
                        lkv_donor_qsa ? 1u : 0u, gd.indexer_kpool, n_top_p,
                        attn_scale
                    };
                    [enc setComputePipelineState:pso_lkv_gqa_];
                    [enc setBuffer:graph_scratch_ offset:q_dst_off atIndex:0];
                    [enc setBuffer:graph_scratch_ offset:k_off     atIndex:1];
                    [enc setBuffer:graph_scratch_ offset:v_off     atIndex:2];
                    [enc setBuffer:kv_buf         offset:0         atIndex:3];
                    [enc setBuffer:cons_buf       offset:0         atIndex:4];
                    [enc setBuffer:graph_wbuf_    offset:0         atIndex:5];
                    [enc setBuffer:(hot_buf ? hot_buf : cons_buf) offset:0 atIndex:6];
                    [enc setBuffer:graph_scratch_ offset:(lkv_donor_qsa ? L.qsa_sel_pools : 0) atIndex:7];
                    [enc setBuffer:graph_scratch_ offset:(lkv_donor_qsa ? L.qsa_sel_cnt   : 0) atIndex:8];
                    [enc setBuffer:graph_scratch_ offset:attn_out_off atIndex:9];
                    [enc setBytes:&lkp length:sizeof(lkp) atIndex:10];
                    [enc setThreadgroupMemoryLength:(8u * hd * sizeof(float)) atIndex:0];
                    [enc dispatchThreadgroups:MTLSizeMake(nh, M, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barrier_kv();

                    LastKvStoreParamsHost lsp {
                        rp.kv_cache->raw_cons_k_sink_off(cslot), rp.kv_cache->raw_cons_v_sink_off(cslot),
                        rp.kv_cache->raw_cons_k_ring_off(cslot), rp.kv_cache->raw_cons_v_ring_off(cslot),
                        rp.kv_cache->raw_cons_k_pin_off(cslot),  rp.kv_cache->raw_cons_v_pin_off(cslot),
                        rp.kv_cache->raw_cons_pos_to_pin_off(),
                        M, rp.start_pos, nkv, hd,
                        rp.kv_cache->lastkv_sink_tokens(), rp.kv_cache->lastkv_ring_capacity(), 0u, 0u
                    };
                    [enc setComputePipelineState:pso_lkv_store_];
                    [enc setBuffer:graph_scratch_ offset:k_off atIndex:0];
                    [enc setBuffer:graph_scratch_ offset:v_off atIndex:1];
                    [enc setBuffer:cons_buf       offset:0     atIndex:2];
                    [enc setBytes:&lsp length:sizeof(lsp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(nkv, M, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    barrier_kv();
                    return;
                }

                if (is_2zone) {
                    barrier_kv();
                    const uint32_t p_first = rp.start_pos / QuantizedKVCache::kQuestPageSize;
                    const uint32_t p_last  = (rp.start_pos + M - 1u) / QuantizedKVCache::kQuestPageSize;
                    TwoZoneWriteParamsHost twp {
                        kl_off, hot_k_loff, hot_v_loff, pin_k_loff, pin_v_loff, pin_map_off, quest_loff,
                        M, rp.start_pos, nkv, hd, rp.kv_cache->hot_ring_capacity(), p_first, p_last - p_first + 1u
                    };
                    [enc setComputePipelineState:pso_2zone_store_];
                    [enc setBuffer:graph_scratch_ offset:k_off atIndex:0];
                    [enc setBuffer:graph_scratch_ offset:v_off atIndex:1];
                    [enc setBuffer:hot_buf        offset:0     atIndex:2];
                    [enc setBytes:&twp length:sizeof(twp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(nkv, M, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    if (quest_buf != nil) {
                        [enc setComputePipelineState:pso_quest_upd_];
                        [enc setBuffer:kv_buf    offset:0 atIndex:0];
                        [enc setBuffer:quest_buf offset:0 atIndex:1];
                        [enc setBytes:&twp length:sizeof(twp) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(p_last - p_first + 1u, nkv, 1)
                            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    }
                }

                const bool do_qsa_k = (qsa_lw && qsa_buf != nil && qsa_lw->index_k_proj.data &&
                                       gd.indexer_kpool > 1u && kv_slot < rp.kv_cache->qsa_num_layers());
                const uint64_t qsa_raw_off  = do_qsa_k ? (uint64_t(kv_slot) * rp.kv_cache->raw_qsa_raw_layer_stride_bytes()) : 0ULL;
                const uint64_t qsa_pool_off = do_qsa_k ? (rp.kv_cache->raw_qsa_pool_base_offset_bytes() + uint64_t(kv_slot) * rp.kv_cache->raw_qsa_pool_layer_stride_bytes()) : 0ULL;
                if (do_qsa_k) {
                    QsaKrawParamsHost krp { qsa_raw_off, M, rp.start_pos, gd.indexer_head_size };
                    [enc setComputePipelineState:pso_qsa_kraw_];
                    [enc setBuffer:graph_scratch_ offset:L.qsa_kraw atIndex:0];
                    [enc setBuffer:qsa_buf        offset:0          atIndex:1];
                    [enc setBytes:&krp length:sizeof(krp) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake((M * gd.indexer_head_size + 255u) / 256u, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    if (qsa_need_sparse) {
                        QsaQnormParamsHost qnp {
                            woff(qsa_lw->index_q_norm), M, gd.indexer_n_head, gd.indexer_head_size,
                            rdims, rp.rope_base, gd.rope_theta, gd.rms_eps,
                            gd.rope_scaling_type, gd.rope_orig_ctx, gd.rope_scaling_factor
                        };
                        [enc setComputePipelineState:pso_qsa_qnorm_];
                        [enc setBuffer:graph_scratch_ offset:L.qsa_q atIndex:0];
                        [enc setBuffer:graph_wbuf_    offset:0       atIndex:1];
                        [enc setBytes:&qnp length:sizeof(qnp) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(gd.indexer_n_head, M, 1)
                            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    }
                    barrier_qsa();
                    const uint32_t p_first = rp.start_pos / gd.indexer_kpool;
                    const uint32_t p_end   = (rp.start_pos + M) / gd.indexer_kpool;
                    if (p_end > p_first) {
                        const int32_t rope_delta = static_cast<int32_t>(rp.rope_base) - static_cast<int32_t>(rp.start_pos);
                        QsaKpoolParamsHost kpp {
                            qsa_raw_off, qsa_pool_off, woff(qsa_lw->index_k_norm),
                            p_first, p_end - p_first, gd.indexer_kpool, gd.indexer_head_size,
                            rdims, rope_delta, gd.rope_theta, gd.rms_eps,
                            gd.rope_scaling_type, gd.rope_orig_ctx, gd.rope_scaling_factor, 0u
                        };
                        [enc setComputePipelineState:pso_qsa_kpool_];
                        [enc setBuffer:qsa_buf     offset:0 atIndex:0];
                        [enc setBuffer:graph_wbuf_ offset:0 atIndex:1];
                        [enc setBytes:&kpp length:sizeof(kpp) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(p_end - p_first, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        barrier_qsa();
                    }
                }
                barrier_kv();

                if (do_qsa_k && qsa_need_sparse && gqa_qsa_pso != nil) {
                    const uint32_t n_top_pool = std::max<uint32_t>(1u, gd.indexer_top_k / gd.indexer_kpool);
                    const uint32_t max_pools  = std::max<uint32_t>(1u, graph_max_ctx_ / gd.indexer_kpool);
                    QsaTopkParamsHost tkp {
                        qsa_pool_off, M, rp.start_pos, gd.indexer_n_head, gd.indexer_head_size,
                        gd.indexer_kpool, n_top_pool, max_pools,
                        1.0f / std::sqrt(static_cast<float>(gd.indexer_head_size))
                    };
                    [enc setComputePipelineState:pso_qsa_topk_];
                    [enc setBuffer:graph_scratch_ offset:L.qsa_q         atIndex:0];
                    [enc setBuffer:qsa_buf        offset:0               atIndex:1];
                    [enc setBuffer:graph_scratch_ offset:L.qsa_scores    atIndex:2];
                    [enc setBuffer:graph_scratch_ offset:L.qsa_sel_pools atIndex:3];
                    [enc setBuffer:graph_scratch_ offset:L.qsa_sel_cnt   atIndex:4];
                    [enc setBytes:&tkp length:sizeof(tkp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barrier();

                    GqaQsaParamsHost gqp {
                        kl_off, vl_off, M, rp.start_pos, nh, nkv, hd, kv_mode,
                        gd.indexer_kpool, n_top_pool, attn_scale
                    };
                    [enc setComputePipelineState:gqa_qsa_pso];
                    [enc setBuffer:graph_scratch_ offset:q_dst_off       atIndex:0];
                    [enc setBuffer:kv_buf         offset:0               atIndex:1];
                    [enc setBuffer:graph_scratch_ offset:L.qsa_sel_pools atIndex:2];
                    [enc setBuffer:graph_scratch_ offset:L.qsa_sel_cnt   atIndex:3];
                    [enc setBuffer:graph_scratch_ offset:attn_out_off    atIndex:4];
                    [enc setBytes:&gqp length:sizeof(gqp) atIndex:5];
                    [enc setThreadgroupMemoryLength:(8u * hd * sizeof(float)) atIndex:0];
                    [enc dispatchThreadgroups:MTLSizeMake(nh, M, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else if (is_2zone && gqa_2zone_pso != nil) {
                    Gqa2ZoneParamsHost g2p {
                        kl_off, vl_off, hot_k_loff, hot_v_loff, pin_k_loff, pin_v_loff, pin_map_off, quest_loff,
                        M, rp.start_pos, nh, nkv, hd,
                        rp.kv_cache->hot_window_tokens(), rp.kv_cache->hot_ring_capacity(),
                        rp.kv_cache->hot_valid_floor(), rp.kv_cache->hot_max_written_end(),
                        (quest_buf != nil) ? rp.kv_cache->quest_far_page_budget() : 0u,
                        attn_scale, 0u
                    };
                    [enc setComputePipelineState:gqa_2zone_pso];
                    [enc setBuffer:graph_scratch_ offset:q_dst_off                 atIndex:0];
                    [enc setBuffer:kv_buf         offset:0                         atIndex:1];
                    [enc setBuffer:hot_buf        offset:0                         atIndex:2];
                    [enc setBuffer:(quest_buf ? quest_buf : hot_buf) offset:0      atIndex:3];
                    [enc setBuffer:graph_scratch_ offset:attn_out_off              atIndex:4];
                    [enc setBytes:&g2p length:sizeof(g2p) atIndex:5];
                    [enc setThreadgroupMemoryLength:(8u * hd * sizeof(float)) atIndex:0];
                    [enc dispatchThreadgroups:MTLSizeMake(nh, M, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    const uint32_t kv_mode_packed = kv_mode | (swa_window << 8);
                    GqaParamsHost gqp { kl_off, vl_off, M, rp.start_pos, nh, nkv, hd, kv_mode_packed, attn_scale };
                    if (M >= 16u && gqa_flash_pso != nil) {
                        [enc setComputePipelineState:gqa_flash_pso];
                        [enc setBuffer:graph_scratch_ offset:q_dst_off    atIndex:0];
                        [enc setBuffer:kv_buf         offset:0            atIndex:1];
                        [enc setBuffer:graph_scratch_ offset:attn_out_off atIndex:2];
                        [enc setBytes:&gqp length:sizeof(gqp) atIndex:3];
                        [enc setThreadgroupMemoryLength:(16u * hd * sizeof(float)) atIndex:0];
                        [enc dispatchThreadgroups:MTLSizeMake(nh, (M + 15u) / 16u, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else {
                        [enc setComputePipelineState:gqa_pso];
                        [enc setBuffer:graph_scratch_ offset:q_dst_off    atIndex:0];
                        [enc setBuffer:kv_buf         offset:0            atIndex:1];
                        [enc setBuffer:graph_scratch_ offset:attn_out_off atIndex:2];
                        [enc setBytes:&gqp length:sizeof(gqp) atIndex:3];
                        [enc setThreadgroupMemoryLength:(8u * hd * sizeof(float)) atIndex:0];
                        [enc dispatchThreadgroups:MTLSizeMake(nh, M, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                }
                barrier();
            };

            const uint32_t conv_ch = gd.hybrid_lfm2
                ? h : (2u * gd.ssm_n_k_heads * gd.ssm_head_k_dim + gd.ssm_n_v_heads * gd.ssm_head_v_dim);
            const uint32_t value_dim = gd.ssm_n_v_heads * gd.ssm_head_v_dim;
            const size_t rec_stride = rp.kv_cache->recurrent_layer_stride();
            const size_t rec_conv_elems = rp.kv_cache->recurrent_conv_elems();

            auto enc_deltanet_layer = [&](const LlmLayerGraphDesc& lw, size_t att_in, const GraphTensorRef& att_rms,
                                          size_t out_dst, uint32_t out_mode, bool use_sigmoid_gate) {
                const bool merged_qkvz = (lw.ssm_qkv_gate.data != nullptr);
                const bool merged_ba   = (lw.ssm_beta_alpha.data != nullptr);
                if (merged_qkvz) {
                    enc_linear(lw.ssm_qkv_gate, att_in, L.big, M, conv_ch + value_dim, h, 0u, 1.0f, {}, att_rms);
                } else {
                    enc_linear(lw.ssm_qkv, att_in, L.big,  M, conv_ch,   h, 0u, 1.0f, {}, att_rms);
                    enc_linear(lw.ssm_z,   att_in, L.mid1, M, value_dim, h, 0u, 1.0f, {}, att_rms);
                }
                if (merged_ba) {
                    enc_linear(lw.ssm_beta_alpha, att_in, L.beta, M, 2u * gd.ssm_n_v_heads, h, 0u, 1.0f, {}, att_rms);
                } else {
                    enc_linear(lw.ssm_beta,  att_in, L.beta,  M, gd.ssm_n_v_heads, h, 0u, 1.0f, {}, att_rms);
                    enc_linear(lw.ssm_alpha, att_in, L.alpha, M, gd.ssm_n_v_heads, h, 0u, 1.0f, {}, att_rms);
                }
                barrier();

                const uint64_t cs_off = uint64_t(lw.slot) * rec_stride;
                const uint64_t s_off  = cs_off + rec_conv_elems;
                const uint32_t save_s0 = (rec_snap_buf != nil) ? 1u : 0u;
                Q35ConvL2ParamsHost cl2 {
                    woff(lw.ssm_conv1d), cs_off, M, conv_ch, gd.ssm_conv_kernel,
                    gd.ssm_n_k_heads, gd.ssm_n_v_heads, gd.ssm_head_k_dim, gd.ssm_head_v_dim,
                    merged_qkvz ? (conv_ch + value_dim) : conv_ch, save_s0, gd.rms_eps
                };
                [enc setComputePipelineState:pso_q35_convl2_];
                [enc setBuffer:graph_scratch_ offset:L.big      atIndex:0];
                [enc setBuffer:graph_wbuf_    offset:0          atIndex:1];
                [enc setBuffer:rec_buf        offset:0          atIndex:2];
                [enc setBuffer:graph_scratch_ offset:L.conv_out atIndex:3];
                [enc setBytes:&cl2 length:sizeof(cl2) atIndex:4];
                [enc setBuffer:(rec_snap_buf ? rec_snap_buf : rec_buf) offset:0 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(2u * gd.ssm_n_k_heads + gd.ssm_n_v_heads, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                barrier_rec();

                Q35DeltaFusedParamsHost dp {
                    s_off, woff(lw.ssm_dt_bias), woff(lw.ssm_a), woff(lw.ssm_norm),
                    M, conv_ch, gd.ssm_n_k_heads, gd.ssm_n_v_heads, gd.ssm_head_k_dim, gd.ssm_head_v_dim,
                    merged_ba ? (2u * gd.ssm_n_v_heads) : gd.ssm_n_v_heads,
                    merged_ba ? gd.ssm_n_v_heads : 0u, save_s0,
                    1.0f / std::sqrt(static_cast<float>(gd.ssm_head_v_dim)), gd.rms_eps
                };
                [enc setComputePipelineState:pso_q35_dmulti_];
                [enc setBuffer:graph_scratch_ offset:L.conv_out                    atIndex:0];
                [enc setBuffer:graph_scratch_ offset:(merged_ba ? L.beta : L.alpha) atIndex:1];
                [enc setBuffer:graph_scratch_ offset:L.beta                        atIndex:2];
                [enc setBuffer:graph_wbuf_    offset:0                             atIndex:3];
                [enc setBuffer:rec_buf        offset:0                             atIndex:4];
                [enc setBuffer:graph_scratch_ offset:L.mid2                        atIndex:5];
                [enc setBytes:&dp length:sizeof(dp) atIndex:6];
                [enc setBuffer:(rec_snap_buf ? rec_snap_buf : rec_buf) offset:0    atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(gd.ssm_n_v_heads * gd.ssm_head_v_dim, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                barrier_rec();

                Q35GatedNormParamsHost gnp {
                    woff(lw.ssm_norm), M, gd.ssm_n_v_heads, gd.ssm_head_v_dim,
                    merged_qkvz ? (conv_ch + value_dim) : value_dim,
                    merged_qkvz ? conv_ch : 0u,
                    use_sigmoid_gate ? 1u : 0u, gd.rms_eps
                };
                [enc setComputePipelineState:pso_q35_gnorm_];
                [enc setBuffer:graph_scratch_ offset:L.mid2                        atIndex:0];
                [enc setBuffer:graph_scratch_ offset:(merged_qkvz ? L.big : L.mid1) atIndex:1];
                [enc setBuffer:graph_wbuf_    offset:0                             atIndex:2];
                [enc setBytes:&gnp length:sizeof(gnp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(M * gd.ssm_n_v_heads, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                barrier();

                enc_linear(lw.ssm_out, L.mid2, out_dst, M, h, value_dim, out_mode, 1.0f);
                barrier();
            };

            if (gd.is_qwen4) {
                HcInitParamsHost hip { M, hc, h };
                [enc setComputePipelineState:pso_hc_init_];
                [enc setBuffer:graph_scratch_ offset:L.x      atIndex:0];
                [enc setBuffer:graph_scratch_ offset:L.res_hc atIndex:1];
                [enc setBytes:&hip length:sizeof(hip) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((M * hc_dim + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();

                for (uint32_t l = 0; l < gd.n_layers; ++l) {
                    const auto& lw = graph_layers_[l];

                    // Optional PLE Engram residual injection at layer 1
                    if (gd.has_ple && l == gd.ple_layer && rp.ple_emb && ple_buf != nil) {
                        enc_linear(lw.ple_key,   L.ple_emb, L.big, M, hc_dim, gd.ple_dim, 0u, 1.0f);
                        enc_linear(lw.ple_value, L.ple_emb, L.x,   M, h,      gd.ple_dim, 0u, 1.0f);
                        enc_hc_norm(L.res_hc, lw.ple_norm_query, L.hc_gate, M);
                        barrier();
                        enc_hc_norm(L.big, lw.ple_norm_key, L.hc_xn, M);
                        barrier();
                        PleGateParamsHost pgp { M, hc, h, 1.0f / std::sqrt(static_cast<float>(h)) };
                        [enc setComputePipelineState:pso_ple_gate_];
                        [enc setBuffer:graph_scratch_ offset:L.hc_xn   atIndex:0];
                        [enc setBuffer:graph_scratch_ offset:L.hc_gate atIndex:1];
                        [enc setBuffer:graph_scratch_ offset:L.x       atIndex:2];
                        [enc setBuffer:graph_scratch_ offset:L.big     atIndex:3];
                        [enc setBytes:&pgp length:sizeof(pgp) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(hc, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        barrier();
                        enc_hc_norm(L.big, lw.ple_norm_conv, L.hc_xn, M);
                        barrier();
                        const uint32_t hist = (gd.ple_conv_kernel - 1u) * gd.ple_ngram_size;
                        PleConvParamsHost pcp {
                            woff(lw.ple_conv1d), M, hc_dim, gd.ple_conv_kernel, gd.ple_ngram_size, hist,
                            (lw.ple_conv1d.type == TensorType::F16) ? 1u : 0u,
                            (ple_snap_buf != nil) ? 1u : 0u
                        };
                        [enc setComputePipelineState:pso_ple_conv_];
                        [enc setBuffer:graph_scratch_ offset:L.hc_xn  atIndex:0];
                        [enc setBuffer:graph_scratch_ offset:L.big    atIndex:1];
                        [enc setBuffer:graph_wbuf_    offset:0        atIndex:2];
                        [enc setBuffer:ple_buf        offset:0        atIndex:3];
                        [enc setBuffer:graph_scratch_ offset:L.res_hc atIndex:4];
                        [enc setBytes:&pcp length:sizeof(pcp) atIndex:5];
                        [enc setBuffer:(ple_snap_buf ? ple_snap_buf : ple_buf) offset:0 atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake((hc_dim + 127u) / 128u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        barrier_ple();
                    }

                    // Pre-attention HC mixer -> L.x [M, h] + inject
                    const bool att_inj_raw = enc_hc_mix(L.res_hc, M, lw.hc_attn_norm, lw.hc_attn_down, lw.hc_attn_up,
                                                        lw.hc_attn_inject, lw.hc_attn_down_inject, L.x, L.hc_inj);

                    if (lw.is_recurrent) {
                        enc_deltanet_layer(lw, L.x, GraphTensorRef{}, L.xn, 0u, /*use_sigmoid_gate=*/true);
                    } else {
                        const bool is_lkv_c = (gd.has_lastkv && lw.lkv_consumer_slot >= 0);
                        const bool has_qsa = (!is_lkv_c && qsa_buf != nil && lw.index_k_proj.data && lw.index_q_proj.data &&
                                              gd.indexer_kpool > 1u && lw.slot < rp.kv_cache->qsa_num_layers());
                        const uint32_t n_top_pool = (gd.indexer_kpool > 0) ? std::max<uint32_t>(1u, gd.indexer_top_k / gd.indexer_kpool) : 0u;
                        const bool need_qsa_sparse = has_qsa && ((rp.start_pos + M) / gd.indexer_kpool > n_top_pool);
                        const bool need_lkv_dqsa = (is_lkv_c && M == 1u && qsa_buf != nil &&
                                                    lw.index_q_proj.data && lw.index_q_norm.data &&
                                                    gd.indexer_kpool > 1u && rp.kv_cache->qsa_num_layers() > 0u &&
                                                    (rp.start_pos / gd.indexer_kpool) > n_top_pool);
                        enc_linear(lw.wq, L.x, L.big,  M, 2u * q_dim, h, 0u, 1.0f);
                        enc_linear(lw.wk, L.x, L.kbuf, M, kv_dim,     h, 0u, 1.0f);
                        enc_linear(lw.wv, L.x, L.vbuf, M, kv_dim,     h, 0u, 1.0f);
                        if (has_qsa) {
                            enc_linear(lw.index_k_proj, L.x, L.qsa_kraw, M, gd.indexer_head_size, h, 0u, 1.0f);
                            if (need_qsa_sparse) {
                                enc_linear(lw.index_q_proj, L.x, L.qsa_q, M, gd.indexer_n_head * gd.indexer_head_size, h, 0u, 1.0f);
                            }
                        } else if (need_lkv_dqsa) {
                            enc_linear(lw.index_q_proj, L.x, L.qsa_q, 1u, gd.indexer_n_head * gd.indexer_head_size, h, 0u, 1.0f);
                        }
                        barrier();
                        enc_qk_rope_kv_and_gqa(lw.slot, L.big, L.mid2, L.kbuf, L.vbuf, L.mid1,
                                               lw.q_norm, lw.k_norm, /*q_interleaved_gate=*/true,
                                               has_qsa ? &lw : nullptr, need_qsa_sparse, 0.0f,
                                               is_lkv_c ? &lw : nullptr, need_lkv_dqsa);
                        MulSigGateParamsHost msg { M, nh, hd };
                        [enc setComputePipelineState:pso_mul_sig_ig_];
                        [enc setBuffer:graph_scratch_ offset:L.mid1 atIndex:0];
                        [enc setBuffer:graph_scratch_ offset:L.big  atIndex:1];
                        [enc setBytes:&msg length:sizeof(msg) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake((hd + 31u) / 32u, nh, M)
                            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        barrier();
                        enc_linear(lw.wo, L.mid1, L.xn, M, h, q_dim, 0u, 1.0f);
                        barrier();
                    }
                    enc_hc_combine(L.xn, M, att_inj_raw);

                    // Pre-FFN HC mixer -> L.x [M, h] + inject
                    const bool ffn_inj_raw = enc_hc_mix(L.res_hc, M, lw.hc_ffn_norm, lw.hc_ffn_down, lw.hc_ffn_up,
                                                        lw.hc_ffn_inject, lw.hc_ffn_down_inject, L.x, L.hc_inj);
                    if (gd.is_moe && lw.ffn_gate_inp.data) {
                        enc_moe_ffn(lw, L.x, L.xn, /*add_residual=*/false, 1.0f);
                    } else {
                        enc_linear(lw.w_gate, L.x, L.gate, M, ffn, h, 0u, 1.0f);
                        enc_linear(lw.w_up,   L.x, L.up,   M, ffn, h, 0u, 1.0f);
                        barrier();
                        uint32_t n_el = M * ffn;
                        [enc setComputePipelineState:pso_swiglu_];
                        [enc setBuffer:graph_scratch_ offset:L.gate atIndex:0];
                        [enc setBuffer:graph_scratch_ offset:L.up   atIndex:1];
                        [enc setBuffer:graph_scratch_ offset:L.act  atIndex:2];
                        [enc setBytes:&n_el length:sizeof(n_el) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((n_el + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        barrier();
                        enc_linear(lw.w_down, L.act, L.xn, M, h, ffn, 0u, 1.0f);
                        barrier();
                    }
                    enc_hc_combine(L.xn, M, ffn_inj_raw);
                }
            } else if (gd.is_gemma4) {
                if (has_g4_ple) {
                    const uint32_t ple_d = gd.gemma4_ple_dim;
                    const uint32_t ple_all = gd.n_layers * ple_d;
                    enc_linear(gd.gemma4_ple_model_proj, L.x, L.g4_ple_proj, M, ple_all, h, 0u, 1.0f);
                    barrier();
                    G4PleCombineParamsHost pcp {
                        woff(gd.gemma4_ple_proj_norm), M, gd.n_layers, ple_d,
                        gd.rms_eps * float(h),
                        std::sqrt(float(ple_d)) * 0.7071067811865475244f,
                        0.7071067811865475244f
                    };
                    [enc setComputePipelineState:pso_g4_ple_combine_];
                    [enc setBuffer:graph_scratch_ offset:L.g4_ple_in   atIndex:0];
                    [enc setBuffer:graph_scratch_ offset:L.g4_ple_proj atIndex:1];
                    [enc setBuffer:graph_wbuf_    offset:0             atIndex:2];
                    [enc setBytes:&pcp length:sizeof(pcp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(gd.n_layers, M, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    barrier();
                }
                for (uint32_t l = 0; l < gd.n_layers; ++l) {
                    const auto& lw = graph_layers_[l];
                    const uint32_t l_hd     = lw.head_dim ? lw.head_dim : hd;
                    const uint32_t l_q_dim  = nh * l_hd;
                    const uint32_t l_kv_dim = nkv * l_hd;
                    const uint32_t l_ffn    = lw.ffn_dim ? lw.ffn_dim : ffn;
                    const uint32_t l_rdims  = lw.rope_dims ? lw.rope_dims : (gd.rope_dims ? gd.rope_dims : l_hd);
                    const bool share_kv     = (lw.kv_source_slot >= 0);
                    const uint32_t kv_slot  = share_kv ? uint32_t(lw.kv_source_slot) : l;
                    const float l_theta     = (lw.rope_theta > 0.0f) ? lw.rope_theta : gd.rope_theta;
                    const size_t att_in     = fuse_rms_decode ? L.x : L.xn;
                    const GraphTensorRef att_rms = fuse_rms_decode ? lw.attn_norm : GraphTensorRef{};
                    if (!fuse_rms_decode) {
                        enc_rmsnorm(L.x, lw.attn_norm, L.xn, M, h);
                        barrier();
                    }
                    enc_linear(lw.wq, att_in, L.big, M, l_q_dim, h, 0u, 1.0f, {}, att_rms);
                    if (!share_kv) {
                        enc_linear(lw.wk, att_in, L.kbuf, M, l_kv_dim, h, 0u, 1.0f, {}, att_rms);
                        enc_linear(lw.wv, att_in, L.vbuf, M, l_kv_dim, h, 0u, 1.0f, {}, att_rms);
                    }
                    barrier();

                    const bool use_rf = (l_hd == hd && gd.gemma4_rope_freqs.data != nullptr);
                    uint32_t flg = 1u | 4096u;
                    if (lw.q_norm.data) flg |= 4u;
                    if (!share_kv && lw.k_norm.data) flg |= 8u;
                    if (kv_mode == 1u) flg |= 16u;
                    else if (kv_mode == 2u) flg |= 64u;
                    else if (kv_mode == 3u) flg |= 128u;
                    if (use_rf) flg |= 1024u;
                    if (share_kv) flg |= 2048u;

                    const uint64_t kl_off = uint64_t(kv_slot) * kv_layer_stride;
                    const uint64_t vl_off = kv_half_bytes + uint64_t(kv_slot) * kv_v_layer_stride;
                    G4QkParamsHost qkp {
                        woff(lw.q_norm), woff(lw.k_norm), woff(gd.gemma4_rope_freqs),
                        kl_off, vl_off, M, rp.start_pos, nh, nkv, l_hd, hd, l_rdims, l_hd >> 1, flg, l_theta, gd.rms_eps
                    };
                    [enc setComputePipelineState:pso_g4_qk_512_];
                    [enc setBuffer:graph_scratch_ offset:L.big  atIndex:0];
                    [enc setBuffer:graph_scratch_ offset:L.big  atIndex:1];
                    [enc setBuffer:graph_scratch_ offset:L.kbuf atIndex:2];
                    [enc setBuffer:graph_scratch_ offset:L.vbuf atIndex:3];
                    [enc setBuffer:graph_wbuf_    offset:0      atIndex:4];
                    [enc setBuffer:kv_buf         offset:0      atIndex:5];
                    [enc setBytes:&qkp length:sizeof(qkp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(share_kv ? nh : (nh + 2u * nkv), M, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    barrier_kv();

                    const uint32_t out_hd_g4 = (kv_mode == 2u || kv_mode == 3u) ? hd : l_hd;
                    G4GqaParamsHost gqp {
                        kl_off, vl_off, M, rp.start_pos, nh, nkv, l_hd, hd,
                        kv_mode | (lw.sliding_window << 8), attn_scale
                    };
                    [enc setComputePipelineState:pso_g4_gqa_512_];
                    [enc setBuffer:graph_scratch_ offset:L.big  atIndex:0];
                    [enc setBuffer:kv_buf         offset:0      atIndex:1];
                    [enc setBuffer:graph_scratch_ offset:L.mid1 atIndex:2];
                    [enc setBytes:&gqp length:sizeof(gqp) atIndex:3];
                    [enc setThreadgroupMemoryLength:(8u * out_hd_g4 * sizeof(float)) atIndex:0];
                    [enc dispatchThreadgroups:MTLSizeMake(nh, M, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barrier();

                    if (lw.post_attn_norm.data) {
                        enc_linear(lw.wo, L.mid1, L.xn, M, h, l_q_dim, 0u, 1.0f);
                        barrier();
                        enc_rmsnorm(L.xn, lw.post_attn_norm, L.x, M, h, 1u, gd.scale_depth_factor);
                        barrier();
                    } else {
                        enc_linear(lw.wo, L.mid1, L.x, M, h, l_q_dim, 1u, gd.scale_depth_factor);
                        barrier();
                    }
                    enc_ffn(lw, lw.ffn_norm, gd.scale_depth_factor, l_ffn);

                    if (has_g4_ple && lw.ple_inp_gate.data && lw.ple_proj.data && lw.ple_post_norm.data) {
                        const uint32_t ple_d = gd.gemma4_ple_dim;
                        enc_linear(lw.ple_inp_gate, L.x, L.g4_ple_g, M, ple_d, h, 0u, 1.0f);
                        barrier();
                        G4PleGateParamsHost pgp { M, gd.n_layers, l, ple_d };
                        [enc setComputePipelineState:pso_g4_ple_gate_];
                        [enc setBuffer:graph_scratch_ offset:L.g4_ple_g  atIndex:0];
                        [enc setBuffer:graph_scratch_ offset:L.g4_ple_in atIndex:1];
                        [enc setBytes:&pgp length:sizeof(pgp) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake((M * ple_d + 255u) / 256u, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        barrier();
                        enc_linear(lw.ple_proj, L.g4_ple_g, L.xn, M, h, ple_d, 0u, 1.0f);
                        barrier();
                        enc_rmsnorm(L.xn, lw.ple_post_norm, L.x, M, h, 1u, 1.0f);
                        barrier();
                    }
                    if (lw.layer_output_scale.data) {
                        const uint32_t n_el = M * h;
                        G4ScaleParamsHost sp { woff(lw.layer_output_scale), n_el };
                        [enc setComputePipelineState:pso_g4_scale_];
                        [enc setBuffer:graph_scratch_ offset:L.x atIndex:0];
                        [enc setBuffer:graph_wbuf_    offset:0   atIndex:1];
                        [enc setBytes:&sp length:sizeof(sp) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake((n_el + 255u) / 256u, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        barrier();
                    }
                }
            } else for (uint32_t l = 0; l < gd.n_layers; ++l) {
                const auto& lw = graph_layers_[l];
                const size_t att_in = fuse_rms_decode ? L.x : L.xn;
                const GraphTensorRef att_rms = fuse_rms_decode ? lw.attn_norm : GraphTensorRef{};
                if (!fuse_rms_decode) {
                    enc_rmsnorm(L.x, lw.attn_norm, L.xn, M, h);
                    barrier();
                }

                if (gd.hybrid_qwen35) {
                    if (lw.is_recurrent) {
                        enc_deltanet_layer(lw, att_in, att_rms, L.x, 1u, /*use_sigmoid_gate=*/false);
                    } else {
                        enc_linear(lw.wq, att_in, L.big,  M, 2u * q_dim, h, 0u, 1.0f, {}, att_rms);
                        enc_linear(lw.wk, att_in, L.kbuf, M, kv_dim,     h, 0u, 1.0f, {}, att_rms);
                        enc_linear(lw.wv, att_in, L.vbuf, M, kv_dim,     h, 0u, 1.0f, {}, att_rms);
                        barrier();

                        enc_qk_rope_kv_and_gqa(lw.slot, L.big, L.mid2, L.kbuf, L.vbuf, L.mid1,
                                               lw.q_norm, lw.k_norm, /*q_interleaved_gate=*/true,
                                               nullptr, false, 0.0f,
                                               (gd.has_lastkv && lw.lkv_consumer_slot >= 0) ? &lw : nullptr);

                        MulSigGateParamsHost msg { M, nh, hd };
                        [enc setComputePipelineState:pso_mul_sig_ig_];
                        [enc setBuffer:graph_scratch_ offset:L.mid1 atIndex:0];
                        [enc setBuffer:graph_scratch_ offset:L.big  atIndex:1];
                        [enc setBytes:&msg length:sizeof(msg) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake((hd + 31u) / 32u, nh, M)
                            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        barrier();

                        enc_linear(lw.wo, L.mid1, L.x, M, h, q_dim, 1u, 1.0f);
                        barrier();
                    }
                    if (gd.is_moe && lw.ffn_gate_inp.data) {
                        enc_rmsnorm(L.x, lw.post_attn_norm, L.xn, M, h);
                        barrier();
                        enc_moe_ffn(lw, L.xn, L.x, /*add_residual=*/true, 1.0f);
                    } else {
                        enc_ffn(lw, lw.post_attn_norm, 1.0f);
                    }
                } else if (gd.hybrid_lfm2) {
                    if (lw.is_recurrent) {
                        enc_linear(lw.sc_in_proj, att_in, L.big, M, 3u * h, h, 0u, 1.0f, {}, att_rms);
                        barrier();
                        const uint64_t cs_off = uint64_t(lw.slot) * rec_stride;
                        const uint64_t snap_l_off = uint64_t(lw.slot) * rec_conv_elems;
                        Lfm2ConvParamsHost lp {
                            woff(lw.sc_conv), cs_off, M, h, gd.ssm_conv_kernel,
                            (rp.out_rec_step_snapshots != nullptr) ? 1u : 0u,
                            snap_l_off, rp.kv_cache->recurrent_floats()
                        };
                        [enc setComputePipelineState:pso_lfm2_conv_];
                        [enc setBuffer:graph_scratch_ offset:L.big      atIndex:0];
                        [enc setBuffer:graph_wbuf_    offset:0          atIndex:1];
                        [enc setBuffer:rec_buf        offset:0          atIndex:2];
                        [enc setBuffer:graph_scratch_ offset:L.mid1     atIndex:3];
                        [enc setBuffer:graph_scratch_ offset:L.rec_snap atIndex:4];
                        [enc setBytes:&lp length:sizeof(lp) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake((h + 127u) / 128u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        barrier_rec();

                        enc_linear(lw.sc_out_proj, L.mid1, L.x, M, h, h, 1u, 1.0f);
                        barrier();
                    } else {
                        enc_linear(lw.wq, att_in, L.big,  M, q_dim,  h, 0u, 1.0f, {}, att_rms);
                        enc_linear(lw.wk, att_in, L.kbuf, M, kv_dim, h, 0u, 1.0f, {}, att_rms);
                        enc_linear(lw.wv, att_in, L.vbuf, M, kv_dim, h, 0u, 1.0f, {}, att_rms);
                        barrier();
                        enc_qk_rope_kv_and_gqa(lw.slot, L.big, L.big, L.kbuf, L.vbuf, L.mid1,
                                               lw.q_norm, lw.k_norm, false, nullptr, false, 0.0f,
                                               (gd.has_lastkv && lw.lkv_consumer_slot >= 0) ? &lw : nullptr);
                        enc_linear(lw.wo, L.mid1, L.x, M, h, q_dim, 1u, 1.0f);
                        barrier();
                    }
                    enc_ffn(lw, lw.ffn_norm, 1.0f);
                } else {
                    enc_linear(lw.wq, att_in, L.big,  M, q_dim,  h, lw.bq.data ? 2u : 0u, 1.0f, lw.bq, att_rms);
                    enc_linear(lw.wk, att_in, L.kbuf, M, kv_dim, h, lw.bk.data ? 2u : 0u, 1.0f, lw.bk, att_rms);
                    enc_linear(lw.wv, att_in, L.vbuf, M, kv_dim, h, lw.bv.data ? 2u : 0u, 1.0f, lw.bv, att_rms);
                    barrier();

                    enc_qk_rope_kv_and_gqa(lw.slot, L.big, L.big, L.kbuf, L.vbuf, L.mid1,
                                           lw.q_norm, lw.k_norm, false, nullptr, false, lw.rope_theta,
                                           (gd.has_lastkv && lw.lkv_consumer_slot >= 0) ? &lw : nullptr,
                                           false, lw.sliding_window);

                    if (lw.post_attn_norm.data) {
                        enc_linear(lw.wo, L.mid1, L.xn, M, h, q_dim, 0u, 1.0f);
                        barrier();
                        enc_rmsnorm(L.xn, lw.post_attn_norm, L.x, M, h, 1u, gd.scale_depth_factor);
                        barrier();
                    } else {
                        enc_linear(lw.wo, L.mid1, L.x, M, h, q_dim, 1u, gd.scale_depth_factor);
                        barrier();
                    }
                    enc_ffn(lw, lw.ffn_norm, gd.scale_depth_factor);

                    if (has_ds && l < rp.deepstack_n_layers) {
                        DeepStackParamsHost dsp { rp.deepstack_offset, rp.deepstack_count, rp.deepstack_n_layers, l, h };
                        [enc setComputePipelineState:pso_ds_add_];
                        [enc setBuffer:graph_scratch_ offset:L.x      atIndex:0];
                        [enc setBuffer:graph_scratch_ offset:L.ds_buf atIndex:1];
                        [enc setBytes:&dsp length:sizeof(dsp) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake((h + 63u) / 64u, rp.deepstack_count, 1)
                            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        barrier();
                    }
                }
            }

            // Output Norm / Qwen4 HC Head Mixer + LM Head
            if (need_logits) {
                if (gd.is_qwen4) {
                    if (rp.out_argmax_all_m && do_gpu_argmax && M > 1u && M <= 4u) {
                        enc_hc_mix(L.res_hc, M, gd.hc_head_norm, gd.hc_head_down, gd.hc_head_up, {}, {}, L.x, 0);
                        const uint32_t lm_tgs = std::clamp<uint32_t>((gd.vocab_size + 7u) / 8u, 1u, 2048u);
                        LmArgmaxParamsHost lap { woff(gd.output_weight), 0ULL, gd.vocab_size, h, lm_tgs * 8u, M, gd.logit_scale };
                        [enc setComputePipelineState:pso_lm_argmax_m_[0][out_slot]];
                        [enc setBuffer:graph_wbuf_    offset:0         atIndex:0];
                        [enc setBuffer:graph_scratch_ offset:L.x       atIndex:1];
                        [enc setBuffer:graph_scratch_ offset:L.am_part atIndex:2];
                        [enc setBytes:&lap length:sizeof(lap) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(lm_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        barrier();
                        [enc setComputePipelineState:pso_argmax_s2_];
                        [enc setBuffer:graph_scratch_ offset:L.am_part atIndex:0];
                        [enc setBuffer:graph_scratch_ offset:L.am_out  atIndex:1];
                        [enc setBytes:&lm_tgs length:sizeof(lm_tgs) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(1, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else if (rp.compute_all_logits && M > 1u) {
                        enc_hc_mix(L.res_hc, M, gd.hc_head_norm, gd.hc_head_down, gd.hc_head_up, {}, {}, L.x, 0);
                        enc_linear(gd.output_weight, L.x, L.logits, M, gd.vocab_size, h, 0u, gd.logit_scale);
                    } else {
                        const size_t last_hc_off = L.res_hc + size_t(M - 1u) * hc_dim * sizeof(float);
                        enc_hc_mix(last_hc_off, 1u, gd.hc_head_norm, gd.hc_head_down, gd.hc_head_up, {}, {}, L.xn, 0);
                        if (do_gpu_argmax) {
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
                        } else if (use_sparse) {
                            SparseMvParamsHost sp { woff(gd.output_weight), rp.num_active_logit_rows, h, gd.logit_scale };
                            [enc setComputePipelineState:pso_sparse_spec_[out_slot]];
                            [enc setBuffer:graph_wbuf_    offset:0         atIndex:0];
                            [enc setBuffer:graph_scratch_ offset:L.xn      atIndex:1];
                            [enc setBuffer:graph_scratch_ offset:L.row_ids atIndex:2];
                            [enc setBuffer:graph_scratch_ offset:L.logits  atIndex:3];
                            [enc setBytes:&sp length:sizeof(sp) atIndex:4];
                            [enc dispatchThreadgroups:MTLSizeMake(rp.num_active_logit_rows, 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        } else {
                            enc_linear(gd.output_weight, L.xn, L.logits, 1u, gd.vocab_size, h, 0u, gd.logit_scale);
                        }
                    }
                } else if (rp.out_argmax_all_m && do_gpu_argmax && M > 1u && M <= 4u) {
                    enc_rmsnorm(L.x, gd.output_norm, L.xn, M, h);
                    barrier();
                    const uint32_t lm_tgs = std::clamp<uint32_t>((gd.vocab_size + 7u) / 8u, 1u, 2048u);
                    LmArgmaxParamsHost lap { woff(gd.output_weight), 0ULL, gd.vocab_size, h, lm_tgs * 8u, M, gd.logit_scale };
                    [enc setComputePipelineState:pso_lm_argmax_m_[0][out_slot]];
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
                    [enc dispatchThreadgroups:MTLSizeMake(1, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else if (rp.compute_all_logits && M > 1u) {
                    enc_rmsnorm(L.x, gd.output_norm, L.xn, M, h);
                    barrier();
                    enc_linear(gd.output_weight, L.xn, L.logits, M, gd.vocab_size, h, 0u, gd.logit_scale);
                } else {
                    const size_t last_x_off = L.x + size_t(M - 1u) * h * sizeof(float);
                    if (do_gpu_argmax) {
                        const uint32_t lm_tgs = std::clamp<uint32_t>((gd.vocab_size + 15u) / 16u, 1u, 2048u);
                        LmArgmaxParamsHost lap { woff(gd.output_weight), woff(gd.output_norm), gd.vocab_size, h, lm_tgs * 16u, 1u, gd.logit_scale };
                        [enc setComputePipelineState:pso_lm_argmax_[1][out_slot]];
                        [enc setBuffer:graph_wbuf_    offset:0          atIndex:0];
                        [enc setBuffer:graph_scratch_ offset:last_x_off atIndex:1];
                        [enc setBuffer:graph_scratch_ offset:L.am_part  atIndex:2];
                        [enc setBytes:&lap length:sizeof(lap) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(lm_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        barrier();
                        [enc setComputePipelineState:pso_argmax_s2_];
                        [enc setBuffer:graph_scratch_ offset:L.am_part atIndex:0];
                        [enc setBuffer:graph_scratch_ offset:L.am_out  atIndex:1];
                        [enc setBytes:&lm_tgs length:sizeof(lm_tgs) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else if (use_sparse) {
                        enc_rmsnorm(last_x_off, gd.output_norm, L.xn, 1u, h);
                        barrier();
                        SparseMvParamsHost sp { woff(gd.output_weight), rp.num_active_logit_rows, h, gd.logit_scale };
                        [enc setComputePipelineState:pso_sparse_spec_[out_slot]];
                        [enc setBuffer:graph_wbuf_    offset:0         atIndex:0];
                        [enc setBuffer:graph_scratch_ offset:L.xn      atIndex:1];
                        [enc setBuffer:graph_scratch_ offset:L.row_ids atIndex:2];
                        [enc setBuffer:graph_scratch_ offset:L.logits  atIndex:3];
                        [enc setBytes:&sp length:sizeof(sp) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(rp.num_active_logit_rows, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    } else {
                        enc_linear(gd.output_weight, last_x_off, L.logits, 1u, gd.vocab_size, h, 0u, gd.logit_scale, {}, gd.output_norm);
                    }
                }
            }

            if (rp.out_normed_hidden) {
                if (need_logits) barrier();
                if (gd.is_qwen4) {
                    enc_hc_mix(L.res_hc, M, gd.hc_head_norm, gd.hc_head_down, gd.hc_head_up, {}, {}, L.xn, 0);
                } else {
                    enc_rmsnorm(L.x, gd.output_norm, L.xn, M, h);
                }
            }

            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted) return false;

            if (rp.out_normed_hidden) {
                std::memcpy(rp.out_normed_hidden, sb_bytes + L.xn, size_t(M) * h * sizeof(float));
            }

            if (rp.out_h_nextn && gd.is_qwen4) {
                std::memcpy(rp.out_h_nextn, sb_bytes + L.res_hc, size_t(M) * hc_dim * sizeof(float));
            }
            if (rp.out_rec_step_snapshots && gd.hybrid_lfm2 && rp.kv_cache->recurrent_floats() > 0) {
                std::memcpy(rp.out_rec_step_snapshots, sb_bytes + L.rec_snap,
                            size_t(M) * rp.kv_cache->recurrent_floats() * sizeof(float));
            }
            if (do_gpu_argmax) {
                const uint32_t n_am = (rp.out_argmax_all_m && M > 1u) ? M : 1u;
                std::memcpy(rp.out_argmax_token, sb_bytes + L.am_out, size_t(n_am) * sizeof(uint32_t));
                *rp.out_argmax_computed = true;
            } else if (rp.out_logits) {
                const auto* gpu_logits = reinterpret_cast<const float*>(sb_bytes + L.logits);
                const float softcap = gd.final_logit_softcap;
                const float inv_sc  = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
                if (rp.compute_all_logits && M > 1u) {
                    const size_t tot = size_t(M) * gd.vocab_size;
                    std::memcpy(rp.out_logits, gpu_logits, tot * sizeof(float));
                    if (softcap > 0.0f) {
                        for (size_t i = 0; i < tot; ++i) rp.out_logits[i] = softcap * std::tanh(rp.out_logits[i] * inv_sc);
                    }
                } else if (use_sparse) {
                    for (uint32_t k = 0; k < rp.num_active_logit_rows; ++k) {
                        const uint32_t rid = rp.active_logit_rows[k];
                        if (rid < gd.vocab_size) {
                            float lv = gpu_logits[rid];
                            if (softcap > 0.0f) lv = softcap * std::tanh(lv * inv_sc);
                            rp.out_logits[rid] = lv;
                        }
                    }
                } else {
                    std::memcpy(rp.out_logits, gpu_logits, size_t(gd.vocab_size) * sizeof(float));
                    if (softcap > 0.0f) {
                        for (uint32_t i = 0; i < gd.vocab_size; ++i) {
                            rp.out_logits[i] = softcap * std::tanh(rp.out_logits[i] * inv_sc);
                        }
                    }
                }
            }
            return true;
        }
    }

