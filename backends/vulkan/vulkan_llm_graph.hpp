    bool prepare_llm_graph(
        const LlmModelGraphDesc& desc,
        uint32_t max_seq_len,
        uint32_t max_batch_m,
        uint64_t gpu_budget_bytes
    ) override {
        std::lock_guard<std::mutex> lk(gpu_mu_);
        destroy_llm_graph();
        const bool has_out_norm = desc.is_qwen4
            ? (desc.hc_head_norm.data && desc.hc_head_down.data && desc.hc_head_up.data)
            : (desc.output_norm.data != nullptr);
        if (!gpu_usable() || !ensure_compute_pipelines_locked() || !desc.layers || desc.n_layers == 0 ||
            !has_out_norm || !desc.output_weight.data ||
            desc.hidden_dim == 0 || desc.vocab_size == 0 ||
            desc.n_heads == 0 || desc.n_kv_heads == 0 || desc.head_dim == 0 ||
            desc.head_dim > 512 || (desc.head_dim % 32u) != 0u ||
            pipe_add_ == VK_NULL_HANDLE || pipe_kv_write_ == VK_NULL_HANDLE) {
            return false;
        }
        if (desc.is_qwen4 && desc.has_lastkv) return false;
        const bool use_q35_ops = desc.hybrid_qwen35 || desc.is_qwen4;
        const uint32_t hc = desc.is_qwen4 ? desc.hc_mult : 1u;
        const uint32_t hc_dim = hc * desc.hidden_dim;
        const uint32_t hc_lr = desc.hc_low_rank;
        if (desc.is_qwen4) {
            if (hc == 0u || hc > 8u || hc_lr == 0u || pipe_hc_ple_ == VK_NULL_HANDLE ||
                desc.hc_head_norm.type != TensorType::F32 ||
                pipe_mul_sig_ig_ == VK_NULL_HANDLE || pipe_imrope_ == VK_NULL_HANDLE) {
                return false;
            }
            if (desc.has_ple) {
                const uint32_t ple_hist = (desc.ple_conv_kernel > 0u ? (desc.ple_conv_kernel - 1u) : 0u) * desc.ple_ngram_size;
                if (desc.ple_conv_kernel == 0u || desc.ple_conv_kernel > 8u || ple_hist > 16u || desc.ple_dim == 0u) {
                    return false;
                }
            }
        }
        if (desc.is_moe) {
            if (desc.n_experts == 0u || desc.n_experts > 512u ||
                desc.n_experts_used == 0u || desc.n_experts_used > 16u ||
                desc.n_experts_used > desc.n_experts ||
                desc.expert_ffn_dim == 0u || pipe_moe_routed_ == VK_NULL_HANDLE ||
                (desc.shared_ffn_dim > 0u && pipe_hc_ple_ == VK_NULL_HANDLE)) {
                return false;
            }
        }
        const uint32_t qsa_kpool = (desc.is_qwen4 && desc.indexer_kpool > 1u) ? desc.indexer_kpool : 0u;
        const uint32_t qsa_idx_h = desc.indexer_n_head;
        const uint32_t qsa_idx_d = desc.indexer_head_size;
        const bool want_qsa = (qsa_kpool > 1u && qsa_idx_h > 0u && qsa_idx_d > 0u);
        if (want_qsa) {
            if (qsa_idx_d > 256u || (qsa_idx_d & 1u) != 0u ||
                qsa_idx_h * qsa_idx_d > 1024u ||
                pipe_qsa_ == VK_NULL_HANDLE || pipe_qsa_gqa_ == VK_NULL_HANDLE) {
                return false;
            }
        }
        if (!desc.is_moe && desc.ffn_dim == 0u) return false;
        if (desc.has_lastkv) {
            if (desc.head_dim > 256u || desc.lastkv_dyn_rank > 128u ||
                (std::min(desc.lastkv_rotary_dim, desc.head_dim) & 1u) != 0u ||
                desc.lastkv_donor_slot != 0u ||
                pipe_lkv_store_ == VK_NULL_HANDLE || pipe_lkv_gqa_ == VK_NULL_HANDLE) {
                return false;
            }
        }
        if (desc.rope_dims > desc.head_dim || (desc.rope_dims & 1u) != 0u) return false;
        if (desc.kv_is_q4 && pipe_kv_write_q4_ == VK_NULL_HANDLE) {
            return false;
        }
        const bool is_2zone = (desc.kv_quant == PRT_KV_QUANT_TURBO3_2ZONE);
        if ((desc.kv_quant == PRT_KV_QUANT_TURBO3 || is_2zone || desc.kv_quant == PRT_KV_QUANT_K8V3) &&
            pipe_kv_write_t3_ == VK_NULL_HANDLE) {
            return false;
        }
        if (is_2zone && (pipe_kv_2zone_quest_ == VK_NULL_HANDLE || pipe_gqa_2zone_ == VK_NULL_HANDLE)) {
            return false;
        }
        if ((desc.use_imrope || use_q35_ops) && pipe_imrope_ == VK_NULL_HANDLE) return false;
        if (desc.hybrid_lfm2 && pipe_lfm2_shortconv_ == VK_NULL_HANDLE) return false;
        if (use_q35_ops &&
            (pipe_q35_convl2_ == VK_NULL_HANDLE || pipe_q35_dmulti_ == VK_NULL_HANDLE ||
             pipe_q35_gnorm_ == VK_NULL_HANDLE || pipe_mul_sig_ig_ == VK_NULL_HANDLE ||
             desc.ssm_n_k_heads == 0 || desc.ssm_n_v_heads == 0 ||
             desc.ssm_head_k_dim == 0 || desc.ssm_head_k_dim > 256u ||
             desc.ssm_head_v_dim == 0 || desc.ssm_head_v_dim > 256u ||
             desc.ssm_conv_kernel < 1u || desc.ssm_conv_kernel > 8u)) {
            return false;
        }

        const uint32_t blocks_per_head = desc.head_dim / 32u;
        // kv_write_q8 / kv_write_q4 write disjoint pairs -> requires even blocks_per_pos.
        if (((desc.n_kv_heads * blocks_per_head) & 1u) != 0u) return false;

        const VkDeviceSize align = std::max<VkDeviceSize>(min_storage_align_, 64);
        auto aup = [align](VkDeviceSize n) -> VkDeviceSize {
            return (n + align - 1u) & ~(align - 1u);
        };
        auto supported_w = [this](const GraphTensorRef& t) -> bool {
            if (!t.data) return false;
            switch (t.type) {
                case TensorType::F32:
                case TensorType::Q4_0:
                case TensorType::Q8_0:
                case TensorType::Q4_K:
                case TensorType::Q6_K: return true;
                case TensorType::F16:
                case TensorType::BF16: return pipe_f16_bf16_gemm_ != VK_NULL_HANDLE;
                case TensorType::IQ4_NL: return pipe_iq4_nl_ != VK_NULL_HANDLE;
                case TensorType::Q4_1:
                case TensorType::Q5_0:
                case TensorType::Q5_1: return pipe_q_extra_32_ != VK_NULL_HANDLE;
                case TensorType::Q2_K:
                case TensorType::Q3_K:
                case TensorType::Q5_K:
                case TensorType::IQ4_XS: return pipe_q_extra_256_ != VK_NULL_HANDLE;
                default: return false;
            }
        };

        const uint32_t h = desc.hidden_dim;
        const uint32_t q_dim = desc.n_heads * desc.head_dim;
        const uint32_t kv_dim = desc.n_kv_heads * desc.head_dim;
        const uint32_t ffn = std::max({desc.ffn_dim, desc.expert_ffn_dim, desc.shared_ffn_dim});
        const uint32_t e_ffn = desc.expert_ffn_dim;
        const uint32_t s_ffn = desc.shared_ffn_dim;
        const uint32_t q35_Hk = desc.ssm_n_k_heads;
        const uint32_t q35_Hv = desc.ssm_n_v_heads;
        const uint32_t q35_Sk = desc.ssm_head_k_dim;
        const uint32_t q35_Sv = desc.ssm_head_v_dim;
        const uint32_t q35_conv_ch = use_q35_ops ? (2u * q35_Hk * q35_Sk + q35_Hv * q35_Sv) : 0u;
        const uint32_t q35_val_dim = use_q35_ops ? (q35_Hv * q35_Sv) : 0u;
        const uint32_t wq_out_dim  = use_q35_ops ? (2u * q_dim) : q_dim;

        auto tensor_bytes = [](const GraphTensorRef& t, uint32_t out_d, uint32_t in_d) -> VkDeviceSize {
            return static_cast<VkDeviceSize>(out_d) * tensor_row_bytes(t.type, in_d);
        };
        if (!supported_w(desc.output_weight)) return false;
        if (desc.is_qwen4) {
            if (!supported_w(desc.hc_head_down) || !supported_w(desc.hc_head_up)) return false;
        } else {
            if (!desc.output_norm.data || desc.output_norm.type != TensorType::F32) return false;
        }
        VkDeviceSize total_w = aup(tensor_bytes(desc.output_weight, desc.vocab_size, h)) +
            (desc.is_qwen4
                ? (aup(tensor_bytes(desc.hc_head_norm, hc, h)) +
                   aup(tensor_bytes(desc.hc_head_down, hc_lr, hc_dim)) +
                   aup(tensor_bytes(desc.hc_head_up, hc_dim, hc_lr)))
                : aup(tensor_bytes(desc.output_norm, 1, h)));
        auto check_lkv_ad = [](const GraphTensorRef& r) -> bool {
            return !r.data || r.type == TensorType::F32 || r.type == TensorType::F16 || r.type == TensorType::BF16;
        };
        const uint32_t lkv_rot_d  = std::min(desc.lastkv_rotary_dim, desc.head_dim);
        const uint32_t lkv_half_r = lkv_rot_d >> 1;
        const uint32_t lkv_nope_d = desc.head_dim - lkv_rot_d;
        const uint32_t lkv_R      = desc.lastkv_dyn_rank;
        const uint32_t lkv_qin_d  = (lkv_nope_d > 0u) ? lkv_nope_d : desc.head_dim;
        uint32_t lkv_num_consumers = 0u;
        bool lkv_found_donor = false;
        uint32_t n_attn_layers = 0;
        uint32_t n_rec_layers = 0;
        bool has_any_post_norm = false;
        bool has_any_q_norm = false;
        bool has_any_k_norm = false;
        bool any_qsa = false;
        const VkDeviceSize max_slab_check = std::min<VkDeviceSize>(max_storage_buffer_range_, 128ULL * 1024ULL * 1024ULL);
        for (uint32_t l = 0; l < desc.n_layers; ++l) {
            const auto& lw = desc.layers[l];
            const bool layer_moe = desc.is_moe && (lw.ffn_gate_inp.data != nullptr);
            if (desc.is_qwen4) {
                if (!lw.hc_attn_norm.data || lw.hc_attn_norm.type != TensorType::F32 ||
                    !supported_w(lw.hc_attn_up) ||
                    !lw.hc_ffn_norm.data || lw.hc_ffn_norm.type != TensorType::F32 ||
                    !supported_w(lw.hc_ffn_up)) {
                    return false;
                }
                const bool am = (lw.hc_attn_down_inject.data != nullptr);
                const bool fm = (lw.hc_ffn_down_inject.data != nullptr);
                if (am ? !supported_w(lw.hc_attn_down_inject)
                       : (!supported_w(lw.hc_attn_down) || !supported_w(lw.hc_attn_inject))) return false;
                if (fm ? !supported_w(lw.hc_ffn_down_inject)
                       : (!supported_w(lw.hc_ffn_down) || !supported_w(lw.hc_ffn_inject))) return false;
                total_w += aup(tensor_bytes(lw.hc_attn_norm, hc, h)) + aup(tensor_bytes(lw.hc_attn_up, hc_dim, hc_lr)) +
                           aup(am ? tensor_bytes(lw.hc_attn_down_inject, hc_lr + hc, hc_dim)
                                  : (tensor_bytes(lw.hc_attn_down, hc_lr, hc_dim) + tensor_bytes(lw.hc_attn_inject, hc, hc_dim))) +
                           aup(tensor_bytes(lw.hc_ffn_norm, hc, h)) + aup(tensor_bytes(lw.hc_ffn_up, hc_dim, hc_lr)) +
                           aup(fm ? tensor_bytes(lw.hc_ffn_down_inject, hc_lr + hc, hc_dim)
                                  : (tensor_bytes(lw.hc_ffn_down, hc_lr, hc_dim) + tensor_bytes(lw.hc_ffn_inject, hc, hc_dim)));
                if (desc.has_ple && l == desc.ple_layer) {
                    if (!supported_w(lw.ple_key) || !supported_w(lw.ple_value) ||
                        !lw.ple_norm_key.data || lw.ple_norm_key.type != TensorType::F32 ||
                        !lw.ple_norm_query.data || lw.ple_norm_query.type != TensorType::F32 ||
                        !lw.ple_norm_conv.data || lw.ple_norm_conv.type != TensorType::F32 ||
                        !lw.ple_conv1d.data ||
                        (lw.ple_conv1d.type != TensorType::F32 && lw.ple_conv1d.type != TensorType::F16)) {
                        return false;
                    }
                    total_w += aup(tensor_bytes(lw.ple_key, hc_dim, desc.ple_dim)) +
                               aup(tensor_bytes(lw.ple_value, h, desc.ple_dim)) +
                               2ULL * aup(tensor_bytes(lw.ple_norm_key, hc, h)) +
                               aup(tensor_bytes(lw.ple_norm_conv, hc, h)) +
                               aup(uint64_t(hc_dim) * desc.ple_conv_kernel * sizeof(float));
                }
            } else {
                const GraphTensorRef& eff_ffn_norm = use_q35_ops ? lw.post_attn_norm : lw.ffn_norm;
                const bool has_gemma_post_attn = (!use_q35_ops && lw.post_attn_norm.data != nullptr);
                if ((has_gemma_post_attn && lw.post_attn_norm.type != TensorType::F32) ||
                    (lw.post_ffn_norm.data && lw.post_ffn_norm.type != TensorType::F32)) {
                    return false;
                }
                if (!lw.attn_norm.data || lw.attn_norm.type != TensorType::F32 ||
                    !eff_ffn_norm.data || eff_ffn_norm.type != TensorType::F32) {
                    return false;
                }
                total_w += aup(tensor_bytes(lw.attn_norm, 1, h)) + aup(tensor_bytes(eff_ffn_norm, 1, h));
                if (has_gemma_post_attn)   { total_w += aup(tensor_bytes(lw.post_attn_norm, 1, h)); has_any_post_norm = true; }
                if (lw.post_ffn_norm.data) { total_w += aup(tensor_bytes(lw.post_ffn_norm, 1, h));  has_any_post_norm = true; }
            }
            if (layer_moe) {
                if (!supported_w(lw.ffn_gate_inp) || !supported_w(lw.ffn_down_exps)) return false;
                const bool merged_gu = (lw.ffn_gate_up_exps.data != nullptr);
                if (merged_gu ? !supported_w(lw.ffn_gate_up_exps)
                              : (!supported_w(lw.ffn_gate_exps) || !supported_w(lw.ffn_up_exps))) return false;
                if (lw.moe_expert_stride > 0) {
                    if (lw.moe_expert_stride > UINT32_MAX ||
                        uint64_t(desc.n_experts) * lw.moe_expert_stride > max_slab_check) return false;
                    total_w += aup(uint64_t(desc.n_experts) * lw.moe_expert_stride);
                } else {
                    const VkDeviceSize dn_b = uint64_t(desc.n_experts) * tensor_bytes(lw.ffn_down_exps, h, e_ffn);
                    const VkDeviceSize gu_b = merged_gu
                        ? uint64_t(desc.n_experts) * tensor_bytes(lw.ffn_gate_up_exps, 2u * e_ffn, h)
                        : (uint64_t(desc.n_experts) * tensor_bytes(lw.ffn_gate_exps, e_ffn, h) +
                           uint64_t(desc.n_experts) * tensor_bytes(lw.ffn_up_exps, e_ffn, h));
                    if (dn_b > max_slab_check || gu_b > max_slab_check) return false;
                    total_w += aup(dn_b) + aup(gu_b);
                }
                total_w += aup(tensor_bytes(lw.ffn_gate_inp, desc.n_experts, h));
                if (lw.ffn_gate_shexp.data && lw.ffn_up_shexp.data && lw.ffn_down_shexp.data) {
                    if (!supported_w(lw.ffn_gate_shexp) || !supported_w(lw.ffn_up_shexp) ||
                        !supported_w(lw.ffn_down_shexp) ||
                        (lw.ffn_gate_inp_shexp.data && !supported_w(lw.ffn_gate_inp_shexp))) return false;
                    total_w += aup(tensor_bytes(lw.ffn_gate_shexp, s_ffn, h)) +
                               aup(tensor_bytes(lw.ffn_up_shexp, s_ffn, h)) +
                               aup(tensor_bytes(lw.ffn_down_shexp, h, s_ffn)) +
                               (lw.ffn_gate_inp_shexp.data ? aup(tensor_bytes(lw.ffn_gate_inp_shexp, 1u, h)) : 0);
                }
            } else {
                const uint32_t d_ffn = (desc.ffn_dim > 0u) ? desc.ffn_dim : ffn;
                if (!supported_w(lw.w_gate) || !supported_w(lw.w_up) || !supported_w(lw.w_down)) return false;
                total_w += aup(tensor_bytes(lw.w_gate, d_ffn, h)) + aup(tensor_bytes(lw.w_up, d_ffn, h)) +
                           aup(tensor_bytes(lw.w_down, h, d_ffn));
            }
            if (use_q35_ops && lw.is_recurrent) {
                const bool merged_qkvz = (lw.ssm_qkv_gate.data != nullptr);
                const bool merged_ba   = (lw.ssm_beta_alpha.data != nullptr);
                if (merged_qkvz) {
                    if (!supported_w(lw.ssm_qkv_gate)) return false;
                    total_w += aup(tensor_bytes(lw.ssm_qkv_gate, q35_conv_ch + q35_val_dim, h));
                } else {
                    if (!supported_w(lw.ssm_qkv) || !supported_w(lw.ssm_z)) return false;
                    total_w += aup(tensor_bytes(lw.ssm_qkv, q35_conv_ch, h)) +
                               aup(tensor_bytes(lw.ssm_z, q35_val_dim, h));
                }
                if (merged_ba) {
                    if (!supported_w(lw.ssm_beta_alpha)) return false;
                    total_w += aup(tensor_bytes(lw.ssm_beta_alpha, 2u * q35_Hv, h));
                } else {
                    if (!supported_w(lw.ssm_beta) || !supported_w(lw.ssm_alpha)) return false;
                    total_w += aup(tensor_bytes(lw.ssm_beta, q35_Hv, h)) +
                               aup(tensor_bytes(lw.ssm_alpha, q35_Hv, h));
                }
                if (!lw.ssm_dt_bias.data || lw.ssm_dt_bias.type != TensorType::F32 ||
                    !lw.ssm_a.data || lw.ssm_a.type != TensorType::F32 ||
                    !lw.ssm_conv1d.data || lw.ssm_conv1d.type != TensorType::F32 ||
                    !lw.ssm_norm.data || lw.ssm_norm.type != TensorType::F32 ||
                    !supported_w(lw.ssm_out)) {
                    return false;
                }
                total_w += aup(2ULL * q35_Hv * sizeof(float)) +
                           aup(tensor_bytes(lw.ssm_conv1d, q35_conv_ch, desc.ssm_conv_kernel)) +
                           aup(tensor_bytes(lw.ssm_norm, 1, q35_Sv)) +
                           aup(tensor_bytes(lw.ssm_out, h, q35_val_dim));
                n_rec_layers = std::max(n_rec_layers, lw.slot + 1u);
            } else if (desc.hybrid_lfm2 && lw.is_recurrent) {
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
                total_w += aup(tensor_bytes(lw.wq, wq_out_dim, h)) + aup(tensor_bytes(lw.wk, kv_dim, h)) +
                           aup(tensor_bytes(lw.wv, kv_dim, h)) + aup(tensor_bytes(lw.wo, h, q_dim));
                if (lw.bq.data) total_w += aup(tensor_bytes(lw.bq, 1, wq_out_dim));
                if (lw.bk.data) total_w += aup(tensor_bytes(lw.bk, 1, kv_dim));
                if (lw.bv.data) total_w += aup(tensor_bytes(lw.bv, 1, kv_dim));
                if (lw.q_norm.data) { total_w += aup(tensor_bytes(lw.q_norm, 1, desc.head_dim)); has_any_q_norm = true; }
                if (lw.k_norm.data) { total_w += aup(tensor_bytes(lw.k_norm, 1, desc.head_dim)); has_any_k_norm = true; }
                if (desc.has_lastkv && lw.lkv_consumer_slot >= 0) {
                    if (lw.lkv_xhdual && desc.n_kv_heads != 2u) return false;
                    if (!check_lkv_ad(lw.lkv_mk_rope_a) || !check_lkv_ad(lw.lkv_mk_rope_b) ||
                        !check_lkv_ad(lw.lkv_mk_nope)   || !check_lkv_ad(lw.lkv_mv) ||
                        !check_lkv_ad(lw.lkv_dynq_w1)   || !check_lkv_ad(lw.lkv_dynq_w2) || !check_lkv_ad(lw.lkv_dynq_w3) ||
                        !check_lkv_ad(lw.lkv_dyno_w1)   || !check_lkv_ad(lw.lkv_dyno_wq) || !check_lkv_ad(lw.lkv_dyno_w2)) {
                        return false;
                    }
                    const uint32_t mh = lw.lkv_xhdual ? 4u : desc.n_kv_heads;
                    const uint64_t ad_floats = 32ULL +
                        uint64_t(mh) * (2ULL * lkv_half_r + uint64_t(lkv_nope_d) * lkv_nope_d + uint64_t(desc.head_dim) * desc.head_dim) +
                        uint64_t(desc.n_heads) * lkv_R * (uint64_t(lw.lkv_xhdual ? 4u : 3u) * lkv_nope_d +
                                                          uint64_t(lw.lkv_xhdual ? 3u : 2u) * desc.head_dim + lkv_qin_d);
                    total_w += aup(ad_floats * sizeof(float));
                    lkv_num_consumers = std::max<uint32_t>(lkv_num_consumers, static_cast<uint32_t>(lw.lkv_consumer_slot) + 1u);
                } else {
                    if (desc.has_lastkv) lkv_found_donor = true;
                    const uint32_t eff_slot = (desc.hybrid_lfm2 || use_q35_ops || desc.has_lastkv) ? lw.slot : l;
                    n_attn_layers = std::max(n_attn_layers, eff_slot + 1u);
                }
                if (want_qsa && lw.index_k_proj.data && lw.index_q_proj.data &&
                    lw.index_k_norm.data && lw.index_q_norm.data) {
                    if (!supported_w(lw.index_k_proj) || !supported_w(lw.index_q_proj) ||
                        lw.index_k_norm.type != TensorType::F32 || lw.index_q_norm.type != TensorType::F32) {
                        return false;
                    }
                    total_w += aup(tensor_bytes(lw.index_k_proj, qsa_idx_d, h)) +
                               aup(tensor_bytes(lw.index_q_proj, qsa_idx_h * qsa_idx_d, h)) +
                               2ULL * aup(tensor_bytes(lw.index_k_norm, 1u, qsa_idx_d));
                    any_qsa = true;
                }
            }
        }
        if (desc.has_lastkv && !lkv_found_donor) return false;
        if (n_attn_layers == 0) n_attn_layers = 1u;

        // Respect device maxStorageBufferRange up to 128 MB/slab & maxComputeWorkGroupCount[0] (supports 152K Qwen3 & 262K Gemma-3 on Mali 65535 WG limit!)
        const VkDeviceSize max_slab = std::min<VkDeviceSize>(max_storage_buffer_range_, 128ULL * 1024ULL * 1024ULL);
        const VkDeviceSize out_chunk_cap = std::min<VkDeviceSize>(max_slab, 112ULL * 1024ULL * 1024ULL);
        const size_t out_row_b = tensor_row_bytes(desc.output_weight.type, h);
        const uint64_t wg_row_cap = static_cast<uint64_t>(std::max<uint32_t>(64u, max_wg_count_[0])) * 2ULL;
        const uint64_t byte_row_cap = static_cast<uint64_t>(out_chunk_cap) / std::max<size_t>(1, out_row_b);
        const uint32_t max_out_rows = std::max<uint32_t>(
            64u, static_cast<uint32_t>(std::min<uint64_t>(byte_row_cap, wg_row_cap) & ~uint64_t{63}));
        const uint32_t num_out_chunks = (desc.vocab_size + max_out_rows - 1u) / max_out_rows;

        // Pre-compute activation arena layout (aligned slices for zero-update descriptor sets)
        const VkDeviceSize bm = std::clamp<uint32_t>(max_batch_m, 1u, 256u);
        const uint32_t logit_rows_cap = (num_out_chunks == 1u && bm >= 2u &&
                                         (gpu_budget_bytes == 0ULL ||
                                          static_cast<VkDeviceSize>(desc.vocab_size) * 16ULL <= (gpu_budget_bytes / 16ULL)))
            ? std::min<uint32_t>(static_cast<uint32_t>(bm), 4u)
            : 1u;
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
        g_attn_out_off_     = alloc_act(bm * q_dim * sizeof(float));
        g_pin_map_off_      = is_2zone ? alloc_act(static_cast<VkDeviceSize>(max_seq_len) * sizeof(int16_t)) : g_attn_out_off_;
        g_cons_pin_map_off_ = desc.has_lastkv
            ? alloc_act(static_cast<VkDeviceSize>(max_seq_len) * sizeof(int16_t))
            : g_pin_map_off_;
        g_proj_out_off_ = alloc_act(bm * h * sizeof(float));
        g_post_norm_off_= has_any_post_norm ? alloc_act(bm * h * sizeof(float)) : g_proj_out_off_;
        g_gate_off_     = alloc_act(bm * ffn * sizeof(float));
        g_up_off_       = alloc_act(bm * ffn * sizeof(float));
        g_act_off_      = alloc_act(bm * ffn * sizeof(float));
        g_pos_off_      = alloc_act(bm * 4u * sizeof(int32_t)); // fits both 1D pos_ids and 4D IMRoPE pos_4d!
        g_logits_off_   = alloc_act(static_cast<VkDeviceSize>(logit_rows_cap) * desc.vocab_size * sizeof(float));
        g_am_val_off_   = alloc_act(4ULL * 256ULL * sizeof(float));
        g_am_idx_off_   = alloc_act(4ULL * 256ULL * sizeof(uint32_t));
        g_am_out_off_   = alloc_act(4ULL * sizeof(uint32_t));
        if (desc.hybrid_lfm2) {
            g_bcx_off_    = alloc_act(bm * 3u * h * sizeof(float));
            g_conv_y_off_ = alloc_act(bm * h * sizeof(float));
        } else if (use_q35_ops) {
            g_q35_qgate_off_ = alloc_act(bm * 2u * q_dim * sizeof(float));
            g_bcx_off_       = alloc_act(bm * (q35_conv_ch + q35_val_dim) * sizeof(float));
            g_q35_z_off_     = alloc_act(bm * q35_val_dim * sizeof(float));
            g_conv_y_off_    = alloc_act(bm * q35_conv_ch * sizeof(float));
            g_beta_off_      = alloc_act(bm * 2u * q35_Hv * sizeof(float));
            g_alpha_off_     = alloc_act(bm * q35_Hv * sizeof(float));
            g_q35_core_off_  = alloc_act(bm * q35_val_dim * sizeof(float));
        }
        g_moe_logits_off_ = g_moe_meta_off_ = g_moe_gate_off_ = g_moe_up_off_ = g_moe_act_off_ = 0;
        g_moe_sh_g_off_ = g_moe_sh_u_off_ = g_moe_sh_a_off_ = g_moe_sh_o_off_ = g_moe_sh_sg_off_ = 0;
        g_moe_w_meta_word_off_ = 0;
        if (desc.is_moe) {
            const VkDeviceSize n_tk = bm * desc.n_experts_used;
            g_moe_logits_off_ = alloc_act(bm * desc.n_experts * sizeof(float));
            g_moe_meta_off_   = alloc_act(n_tk * sizeof(uint32_t));
            const VkDeviceSize moe_w_off = alloc_act(n_tk * sizeof(float));
            g_moe_w_meta_word_off_ = static_cast<uint32_t>((moe_w_off - g_moe_meta_off_) >> 2);
            g_moe_gate_off_   = alloc_act(n_tk * e_ffn * sizeof(float));
            g_moe_up_off_     = alloc_act(n_tk * e_ffn * sizeof(float));
            g_moe_act_off_    = alloc_act(n_tk * e_ffn * sizeof(float));
            if (s_ffn > 0u) {
                g_moe_sh_g_off_  = alloc_act(bm * s_ffn * sizeof(float));
                g_moe_sh_u_off_  = alloc_act(bm * s_ffn * sizeof(float));
                g_moe_sh_a_off_  = alloc_act(bm * s_ffn * sizeof(float));
                g_moe_sh_o_off_  = alloc_act(bm * h * sizeof(float));
                g_moe_sh_sg_off_ = alloc_act(bm * sizeof(float));
            }
        }
        g_res_hc_off_ = g_hc_xn_off_ = g_hc_gate_off_ = g_hc_raw_off_ = g_hc_lo_off_ = g_hc_inj_off_ = 0;
        g_ple_emb_off_ = g_ple_k_off_ = g_ple_q_off_ = g_ple_v_off_ = g_ple_gv_off_ = g_ple_cn_off_ = 0;
        if (desc.is_qwen4) {
            g_res_hc_off_  = alloc_act(bm * hc_dim * sizeof(float));
            g_hc_xn_off_   = alloc_act(bm * hc_dim * sizeof(float));
            g_hc_gate_off_ = alloc_act(bm * hc_dim * sizeof(float));
            g_hc_raw_off_  = alloc_act(bm * (hc_lr + hc) * sizeof(float));
            g_hc_lo_off_   = alloc_act(bm * hc_lr * sizeof(float));
            g_hc_inj_off_  = alloc_act(bm * hc * sizeof(float));
            if (desc.has_ple) {
                g_ple_emb_off_ = alloc_act(bm * desc.ple_dim * sizeof(float));
                g_ple_k_off_   = alloc_act(bm * hc_dim * sizeof(float));
                g_ple_q_off_   = alloc_act(bm * hc_dim * sizeof(float));
                g_ple_v_off_   = alloc_act(bm * h * sizeof(float));
                g_ple_gv_off_  = alloc_act(bm * hc_dim * sizeof(float));
                g_ple_cn_off_  = alloc_act(bm * hc_dim * sizeof(float));
            }
        }
        g_qsa_kraw_off_ = g_qsa_qidx_off_ = g_qsa_scores_off_ = g_qsa_sel_off_ = 0;
        g_qsa_sel_word_off_ = 0;
        const uint32_t qsa_max_pools = any_qsa ? (max_seq_len / qsa_kpool) : 0u;
        const uint32_t qsa_top_pools = any_qsa ? std::max<uint32_t>(1u, desc.indexer_top_k / qsa_kpool) : 0u;
        if (any_qsa) {
            g_qsa_kraw_off_   = alloc_act(bm * qsa_idx_d * sizeof(float));
            g_qsa_qidx_off_   = alloc_act(bm * qsa_idx_h * qsa_idx_d * sizeof(float));
            g_qsa_scores_off_ = alloc_act(bm * std::max<uint32_t>(1u, qsa_max_pools) * sizeof(uint32_t));
            g_qsa_sel_off_    = alloc_act(bm * sizeof(uint32_t));
            const VkDeviceSize sp_off = alloc_act(bm * qsa_top_pools * sizeof(uint32_t));
            g_qsa_sel_word_off_ = static_cast<uint32_t>((sp_off - g_qsa_sel_off_) >> 2);
        }

        g_dp4a_ready_ = (!desc.is_moe && !desc.is_qwen4 &&
                         has_int_dot_prod_ &&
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

        const bool k_is_t3 = (desc.kv_quant == PRT_KV_QUANT_TURBO3 || is_2zone);
        const bool v_is_t3 = (k_is_t3 || desc.kv_quant == PRT_KV_QUANT_K8V3);
        const VkDeviceSize k_blk_sz = k_is_t3 ? sizeof(BlockTurbo3) : (desc.kv_is_q4 ? sizeof(BlockQ4_0) : sizeof(BlockQ8_0));
        const VkDeviceSize v_blk_sz = v_is_t3 ? sizeof(BlockTurbo3) : (desc.kv_is_q4 ? sizeof(BlockQ4_0) : sizeof(BlockQ8_0));
        const VkDeviceSize kv_k_layer_bytes = aup(
            static_cast<VkDeviceSize>(max_seq_len) * desc.n_kv_heads * blocks_per_head * k_blk_sz);
        const VkDeviceSize kv_v_layer_bytes = aup(
            static_cast<VkDeviceSize>(max_seq_len) * desc.n_kv_heads * blocks_per_head * v_blk_sz);
        const VkDeviceSize kv_k_total_bytes = kv_k_layer_bytes * n_attn_layers;
        const VkDeviceSize kv_v_total_bytes = kv_v_layer_bytes * n_attn_layers;

        const uint32_t max_hot_ring = is_2zone ? std::min<uint32_t>(1024u, 2u * max_seq_len) : 0u;
        const uint32_t max_pin_cap  = is_2zone ? std::min<uint32_t>(512u, max_seq_len) : 0u;
        const uint32_t quest_pages  = is_2zone ? ((max_seq_len + 15u) / 16u) : 0u;
        const VkDeviceSize row_f16_bytes = static_cast<VkDeviceSize>(desc.n_kv_heads) * desc.head_dim * sizeof(uint16_t);
        const VkDeviceSize zone2_layer_bytes = is_2zone
            ? aup((2ULL * (max_hot_ring + max_pin_cap) + 2ULL * quest_pages) * row_f16_bytes)
            : 0;
        const VkDeviceSize zone2_total_bytes = zone2_layer_bytes * n_attn_layers;

        const uint32_t lkv_sink_cap = desc.has_lastkv
            ? std::min<uint32_t>(desc.lastkv_sink_tokens, max_seq_len) : 0u;
        const uint32_t lkv_ring_cap = desc.has_lastkv
            ? (2u * std::min<uint32_t>(desc.lastkv_chunk_size > 0u ? desc.lastkv_chunk_size : 2048u, max_seq_len)) : 0u;
        const uint32_t lkv_pin_cap  = desc.has_lastkv
            ? std::min<uint32_t>(512u, max_seq_len) : 0u;
        const VkDeviceSize lkv_cons_layer_bytes = (desc.has_lastkv && lkv_num_consumers > 0u)
            ? aup(2ULL * static_cast<VkDeviceSize>(lkv_sink_cap + lkv_ring_cap + lkv_pin_cap) * row_f16_bytes)
            : 0;
        const VkDeviceSize lkv_cons_total_bytes = lkv_cons_layer_bytes * lkv_num_consumers;
        const VkDeviceSize donor_packed_bytes   = desc.has_lastkv
            ? (kv_k_total_bytes + kv_v_total_bytes + zone2_total_bytes) : 0;

        const VkDeviceSize q35_conv_bytes = use_q35_ops
            ? aup(static_cast<VkDeviceSize>(std::max(1u, desc.ssm_conv_kernel - 1u)) * q35_conv_ch * sizeof(float)) : 0;
        const VkDeviceSize q35_ssm_bytes = use_q35_ops
            ? aup(static_cast<VkDeviceSize>(q35_Hv) * q35_Sv * q35_Sk * sizeof(float)) : 0;
        const VkDeviceSize sc_layer_bytes = desc.hybrid_lfm2
            ? aup(static_cast<VkDeviceSize>(std::max(1u, desc.ssm_conv_kernel - 1u)) * h * sizeof(float))
            : (q35_conv_bytes + q35_ssm_bytes);
        const VkDeviceSize sc_total_bytes = sc_layer_bytes * n_rec_layers;
        const uint32_t ple_hist = (desc.is_qwen4 && desc.has_ple && desc.ple_conv_kernel > 0u)
            ? ((desc.ple_conv_kernel - 1u) * desc.ple_ngram_size) : 0u;
        const VkDeviceSize ple_state_bytes = (ple_hist > 0u)
            ? aup(static_cast<VkDeviceSize>(ple_hist) * hc_dim * sizeof(float)) : 0;
        const VkDeviceSize qsa_raw_layer_bytes = any_qsa
            ? aup(512ULL * qsa_idx_d * sizeof(float)) : 0;
        const VkDeviceSize qsa_pool_layer_bytes = (any_qsa && qsa_max_pools > 0u)
            ? aup(static_cast<VkDeviceSize>(qsa_max_pools) * qsa_idx_d * sizeof(uint16_t)) : 0;
        const VkDeviceSize qsa_raw_total_bytes  = qsa_raw_layer_bytes * n_attn_layers;
        const VkDeviceSize qsa_pool_total_bytes = qsa_pool_layer_bytes * n_attn_layers;

        const VkDeviceSize ds_layer_bytes = (desc.n_deepstack_layers > 0) ? aup(bm * h * sizeof(float)) : 0;
        const VkDeviceSize ds_total_bytes = ds_layer_bytes * desc.n_deepstack_layers;

        if (act_cursor > max_storage_buffer_range_ ||
            kv_k_layer_bytes > max_storage_buffer_range_ || kv_v_layer_bytes > max_storage_buffer_range_ ||
            zone2_layer_bytes > max_storage_buffer_range_ ||
            donor_packed_bytes > max_storage_buffer_range_ ||
            lkv_cons_layer_bytes > max_storage_buffer_range_ ||
            sc_total_bytes > max_storage_buffer_range_ || ds_total_bytes > max_storage_buffer_range_ ||
            ple_state_bytes > max_storage_buffer_range_ ||
            qsa_raw_layer_bytes > max_storage_buffer_range_ || qsa_pool_layer_bytes > max_storage_buffer_range_) {
            return false;
        }
        const VkDeviceSize total_kv_gpu_b = kv_k_total_bytes + kv_v_total_bytes + zone2_total_bytes +
                                            lkv_cons_total_bytes + qsa_raw_total_bytes + qsa_pool_total_bytes;
        if (gpu_budget_bytes > 0 &&
            (total_kv_gpu_b > (gpu_budget_bytes / 2ULL) ||
             (total_w + act_cursor + total_kv_gpu_b + sc_total_bytes + ple_state_bytes + ds_total_bytes) > gpu_budget_bytes)) {
            return false;
        }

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

        if (!create_host_buffer(graph_act_buf_, act_cursor)) {
            destroy_llm_graph();
            return false;
        }
        if (desc.has_lastkv) {
            g_lkv_donor_v_off_  = kv_k_total_bytes;
            g_lkv_donor_z1_off_ = kv_k_total_bytes + kv_v_total_bytes;
            if (!create_host_buffer(graph_kv_k_buf_, donor_packed_bytes)) {
                destroy_llm_graph();
                return false;
            }
            if (lkv_cons_total_bytes > 0 && !create_host_buffer(graph_lkv_cons_buf_, lkv_cons_total_bytes)) {
                destroy_llm_graph();
                return false;
            }
        } else {
            g_lkv_donor_v_off_  = 0;
            g_lkv_donor_z1_off_ = 0;
            if (!create_host_buffer(graph_kv_k_buf_, kv_k_total_bytes) ||
                !create_host_buffer(graph_kv_v_buf_, kv_v_total_bytes)) {
                destroy_llm_graph();
                return false;
            }
            if (zone2_total_bytes > 0 && !create_host_buffer(graph_2zone_buf_, zone2_total_bytes)) {
                destroy_llm_graph();
                return false;
            }
        }
        if (sc_total_bytes > 0 && !create_host_buffer(graph_sc_state_buf_, sc_total_bytes)) {
            destroy_llm_graph();
            return false;
        }
        if (ds_total_bytes > 0 && !create_host_buffer(graph_ds_buf_, ds_total_bytes)) {
            destroy_llm_graph();
            return false;
        }
        if (ple_state_bytes > 0 && !create_host_buffer(graph_ple_state_buf_, ple_state_bytes)) {
            destroy_llm_graph();
            return false;
        }
        if (qsa_raw_total_bytes > 0 && !create_host_buffer(graph_qsa_raw_buf_, qsa_raw_total_bytes)) {
            destroy_llm_graph();
            return false;
        }
        if (qsa_pool_total_bytes > 0 && !create_host_buffer(graph_qsa_pool_buf_, qsa_pool_total_bytes)) {
            destroy_llm_graph();
            return false;
        }

        // Pre-allocate descriptor pool for ALL layer ops + chunked LM head (+ optional fused dp4a / MoE / Qwen4 sets) -> 0 updates during decode!
        const uint32_t sets_per_layer = (g_dp4a_ready_ ? 38u : 28u) + (is_2zone ? 3u : 0u) +
                                        (use_q35_ops ? 10u : 0u) + (desc.has_lastkv ? 3u : 0u) +
                                        (desc.is_moe ? 14u : 0u) + (desc.is_qwen4 ? 24u : 0u) +
                                        (any_qsa ? 8u : 0u);
        const uint32_t total_sets = desc.n_layers * sets_per_layer + num_out_chunks * (g_dp4a_ready_ ? 2u : 1u) +
                                    (desc.is_qwen4 ? 12u : 4u);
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
        const VkDeviceSize pin_map_sz = is_2zone ? aup(static_cast<VkDeviceSize>(max_seq_len) * sizeof(int16_t)) : 0;
        const VkDeviceSize cons_pin_map_sz = desc.has_lastkv ? aup(static_cast<VkDeviceSize>(max_seq_len) * sizeof(int16_t)) : 0;
        const VkDeviceSize act_q_to_pin_sz = is_2zone ? ((g_pin_map_off_ - g_q_off_) + pin_map_sz) : 0;
        const VkDeviceSize act_q_to_cpin_sz = desc.has_lastkv ? ((g_cons_pin_map_off_ - g_q_off_) + cons_pin_map_sz) : 0;
        const VkDeviceSize ffn_sz = aup(bm * ffn * sizeof(float));
        const VkDeviceSize pos_sz = aup(bm * 4u * sizeof(int32_t));
        const VkDeviceSize logit_sz = aup(static_cast<VkDeviceSize>(logit_rows_cap) * desc.vocab_size * sizeof(float));
        const VkDeviceSize am_part_sz = aup(4ULL * 256ULL * sizeof(float));
        const VkDeviceSize am_out_sz  = aup(4ULL * sizeof(uint32_t));
        const VkDeviceSize bcx_sz = desc.hybrid_lfm2 ? aup(bm * 3u * h * sizeof(float)) : 0;
        const VkDeviceSize q35_qgate_sz = use_q35_ops ? aup(bm * 2u * q_dim * sizeof(float)) : 0;
        const VkDeviceSize q35_big_sz   = use_q35_ops ? aup(bm * (q35_conv_ch + q35_val_dim) * sizeof(float)) : 0;
        const VkDeviceSize q35_z_sz     = use_q35_ops ? aup(bm * q35_val_dim * sizeof(float)) : 0;
        const VkDeviceSize q35_conv_sz  = use_q35_ops ? aup(bm * q35_conv_ch * sizeof(float)) : 0;
        const VkDeviceSize q35_beta_sz  = use_q35_ops ? aup(bm * 2u * q35_Hv * sizeof(float)) : 0;
        const VkDeviceSize q35_alpha_sz = use_q35_ops ? aup(bm * q35_Hv * sizeof(float)) : 0;
        const VkDeviceSize q35_core_sz  = use_q35_ops ? aup(bm * q35_val_dim * sizeof(float)) : 0;
        const VkDeviceSize q35_bac_sz   = use_q35_ops ? ((g_q35_core_off_ - g_beta_off_) + q35_core_sz) : 0;
        const VkDeviceSize hc_x_sz      = desc.is_qwen4 ? aup(bm * hc_dim * sizeof(float)) : 0;
        const VkDeviceSize hc_raw_sz    = desc.is_qwen4 ? aup(bm * (hc_lr + hc) * sizeof(float)) : 0;
        const VkDeviceSize hc_lo_sz     = desc.is_qwen4 ? aup(bm * hc_lr * sizeof(float)) : 0;
        const VkDeviceSize hc_inj_sz    = desc.is_qwen4 ? aup(bm * hc * sizeof(float)) : 0;
        const VkDeviceSize ple_emb_sz   = (desc.is_qwen4 && desc.has_ple) ? aup(bm * desc.ple_dim * sizeof(float)) : 0;
        const VkDeviceSize moe_log_sz   = desc.is_moe ? aup(bm * desc.n_experts * sizeof(float)) : 0;
        const VkDeviceSize moe_ids_sz   = desc.is_moe ? aup(bm * desc.n_experts_used * sizeof(uint32_t)) : 0;
        const VkDeviceSize moe_meta_sz  = desc.is_moe ? (static_cast<VkDeviceSize>(g_moe_w_meta_word_off_) * 4u + aup(bm * desc.n_experts_used * sizeof(float))) : 0;
        const VkDeviceSize moe_ef_sz    = desc.is_moe ? aup(bm * desc.n_experts_used * e_ffn * sizeof(float)) : 0;
        const VkDeviceSize moe_sh_f_sz  = (desc.is_moe && s_ffn > 0u) ? aup(bm * s_ffn * sizeof(float)) : 0;
        const VkDeviceSize moe_sh_g_sz  = (desc.is_moe && s_ffn > 0u) ? aup(bm * sizeof(float)) : 0;
        const VkDeviceSize qsa_kr_sz    = any_qsa ? aup(bm * qsa_idx_d * sizeof(float)) : 0;
        const VkDeviceSize qsa_qi_sz    = any_qsa ? aup(bm * qsa_idx_h * qsa_idx_d * sizeof(float)) : 0;
        const VkDeviceSize qsa_sc_sz    = any_qsa ? aup(bm * std::max<uint32_t>(1u, qsa_max_pools) * sizeof(uint32_t)) : 0;
        const VkDeviceSize qsa_sel_sz   = any_qsa ? (static_cast<VkDeviceSize>(g_qsa_sel_word_off_) * 4u + aup(bm * qsa_top_pools * sizeof(uint32_t))) : 0;
        const VkDeviceSize qsa_qo_sz    = any_qsa ? ((g_attn_out_off_ - g_q_off_) + q_sz) : 0;
        const VkBuffer ab = graph_act_buf_.buf;
        const VkBuffer db = dummy_buf_.buf;
        const VkDeviceSize ds_sz = dummy_buf_.size;

        g_hc_head_norm_ = {}; g_hc_head_down_ = {}; g_hc_head_up_ = {};
        g_ds_hc_init_ = g_ds_hc_h_norm_ = g_ds_hc_h_down_ = g_ds_hc_h_silu_ = g_ds_hc_h_up_ = g_ds_hc_h_col_ = VK_NULL_HANDLE;
        g_ds_out_norm_ = VK_NULL_HANDLE;
        if (desc.is_qwen4) {
            if (!upload_tensor(desc.hc_head_norm, hc, h, g_hc_head_norm_) ||
                !upload_tensor(desc.hc_head_down, hc_lr, hc_dim, g_hc_head_down_) ||
                !upload_tensor(desc.hc_head_up, hc_dim, hc_lr, g_hc_head_up_)) {
                destroy_llm_graph();
                return false;
            }
            g_ds_hc_init_ = next_ds();
            write_ds(g_ds_hc_init_, ab, g_x_off_, x_sz, db, 0, ds_sz, db, 0, ds_sz, ab, g_res_hc_off_, hc_x_sz);
            g_ds_hc_h_norm_ = next_ds();
            write_ds(g_ds_hc_h_norm_, ab, g_res_hc_off_, hc_x_sz, slab_buf(g_hc_head_norm_), g_hc_head_norm_.offset, g_hc_head_norm_.range, db, 0, ds_sz, ab, g_hc_xn_off_, hc_x_sz);
            g_ds_hc_h_down_ = next_ds();
            write_ds(g_ds_hc_h_down_, slab_buf(g_hc_head_down_), g_hc_head_down_.offset, g_hc_head_down_.range, ab, g_hc_xn_off_, hc_x_sz, ab, g_hc_lo_off_, hc_lo_sz, db, 0, ds_sz);
            g_ds_hc_h_silu_ = next_ds();
            write_ds(g_ds_hc_h_silu_, ab, g_hc_lo_off_, hc_lo_sz, db, 0, ds_sz, db, 0, ds_sz, ab, g_hc_lo_off_, hc_lo_sz);
            g_ds_hc_h_up_ = next_ds();
            write_ds(g_ds_hc_h_up_, slab_buf(g_hc_head_up_), g_hc_head_up_.offset, g_hc_head_up_.range, ab, g_hc_lo_off_, hc_lo_sz, ab, g_hc_gate_off_, hc_x_sz, db, 0, ds_sz);
            g_ds_hc_h_col_ = next_ds();
            write_ds(g_ds_hc_h_col_, ab, g_hc_xn_off_, hc_x_sz, ab, g_hc_gate_off_, hc_x_sz, db, 0, ds_sz, ab, g_x_norm_off_, x_sz);
        } else {
            if (!upload_tensor(desc.output_norm, 1, h, g_out_norm_)) {
                destroy_llm_graph();
                return false;
            }
            g_ds_out_norm_ = next_ds();
            write_ds(g_ds_out_norm_, ab, g_x_off_, x_sz, slab_buf(g_out_norm_), g_out_norm_.offset, g_out_norm_.range,
                     db, 0, ds_sz, ab, g_x_norm_off_, x_sz);
        }
        g_ds_argmax_ = next_ds();
        write_ds(g_ds_argmax_, ab, g_logits_off_, logit_sz,
                 ab, g_am_val_off_, am_part_sz,
                 ab, g_am_idx_off_, am_part_sz,
                 ab, g_am_out_off_, am_out_sz);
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
            const bool is_hybrid = (desc.hybrid_lfm2 || use_q35_ops);
            gl.is_recurrent = (is_hybrid && lw.is_recurrent) ? 1u : 0u;
            gl.slot = (is_hybrid || desc.has_lastkv) ? lw.slot : l;
            gl.lkv_consumer_slot = desc.has_lastkv ? lw.lkv_consumer_slot : -1;
            gl.lkv_xhdual = desc.has_lastkv && lw.lkv_xhdual;
            gl.rope_theta = lw.rope_theta;
            gl.has_moe = desc.is_moe && (lw.ffn_gate_inp.data != nullptr);

            const VkDeviceSize layer_in_off = desc.is_qwen4 ? g_x_off_ : g_x_norm_off_;

            if (desc.is_qwen4) {
                gl.hc_attn_merged = (lw.hc_attn_down_inject.data != nullptr);
                gl.hc_ffn_merged  = (lw.hc_ffn_down_inject.data != nullptr);
                if (!upload_tensor(lw.hc_attn_norm, hc, h, gl.hc_attn_norm) ||
                    !upload_tensor(lw.hc_attn_up, hc_dim, hc_lr, gl.hc_attn_up) ||
                    !upload_tensor(lw.hc_ffn_norm, hc, h, gl.hc_ffn_norm) ||
                    !upload_tensor(lw.hc_ffn_up, hc_dim, hc_lr, gl.hc_ffn_up)) {
                    destroy_llm_graph();
                    return false;
                }
                if (gl.hc_attn_merged) {
                    if (!upload_tensor(lw.hc_attn_down_inject, hc_lr + hc, hc_dim, gl.hc_attn_down)) { destroy_llm_graph(); return false; }
                } else {
                    if (!upload_tensor(lw.hc_attn_down, hc_lr, hc_dim, gl.hc_attn_down) ||
                        !upload_tensor(lw.hc_attn_inject, hc, hc_dim, gl.hc_attn_inj)) { destroy_llm_graph(); return false; }
                }
                if (gl.hc_ffn_merged) {
                    if (!upload_tensor(lw.hc_ffn_down_inject, hc_lr + hc, hc_dim, gl.hc_ffn_down)) { destroy_llm_graph(); return false; }
                } else {
                    if (!upload_tensor(lw.hc_ffn_down, hc_lr, hc_dim, gl.hc_ffn_down) ||
                        !upload_tensor(lw.hc_ffn_inject, hc, hc_dim, gl.hc_ffn_inj)) { destroy_llm_graph(); return false; }
                }
                auto wire_hc = [&](VkDescriptorSet& d_norm, VkDescriptorSet& d_down, VkDescriptorSet& d_split,
                                   VkDescriptorSet& d_inj, VkDescriptorSet& d_up, VkDescriptorSet& d_col, VkDescriptorSet& d_comb,
                                   bool merged, const SlabSlice& sn, const SlabSlice& sd, const SlabSlice& si, const SlabSlice& su) {
                    d_norm = next_ds();
                    write_ds(d_norm, ab, g_res_hc_off_, hc_x_sz, slab_buf(sn), sn.offset, sn.range, db, 0, ds_sz, ab, g_hc_xn_off_, hc_x_sz);
                    d_down = next_ds();
                    write_ds(d_down, slab_buf(sd), sd.offset, sd.range, ab, g_hc_xn_off_, hc_x_sz,
                             ab, merged ? g_hc_raw_off_ : g_hc_lo_off_, merged ? hc_raw_sz : hc_lo_sz, db, 0, ds_sz);
                    d_split = next_ds();
                    if (merged) {
                        write_ds(d_split, ab, g_hc_raw_off_, hc_raw_sz, db, 0, ds_sz, ab, g_hc_lo_off_, hc_lo_sz, ab, g_hc_inj_off_, hc_inj_sz);
                    } else {
                        write_ds(d_split, ab, g_hc_lo_off_, hc_lo_sz, db, 0, ds_sz, db, 0, ds_sz, ab, g_hc_lo_off_, hc_lo_sz);
                        d_inj = next_ds();
                        write_ds(d_inj, slab_buf(si), si.offset, si.range, ab, g_hc_xn_off_, hc_x_sz, ab, g_hc_inj_off_, hc_inj_sz, db, 0, ds_sz);
                    }
                    d_up = next_ds();
                    write_ds(d_up, slab_buf(su), su.offset, su.range, ab, g_hc_lo_off_, hc_lo_sz, ab, g_hc_gate_off_, hc_x_sz, db, 0, ds_sz);
                    d_col = next_ds();
                    write_ds(d_col, ab, g_hc_xn_off_, hc_x_sz, ab, g_hc_gate_off_, hc_x_sz, db, 0, ds_sz, ab, g_x_off_, x_sz);
                    d_comb = next_ds();
                    write_ds(d_comb, ab, g_proj_out_off_, x_sz, ab, g_hc_inj_off_, hc_inj_sz, db, 0, ds_sz, ab, g_res_hc_off_, hc_x_sz);
                };
                wire_hc(gl.ds_hc_a_norm, gl.ds_hc_a_down, gl.ds_hc_a_split, gl.ds_hc_a_inj, gl.ds_hc_a_up, gl.ds_hc_a_col, gl.ds_hc_a_comb,
                        gl.hc_attn_merged, gl.hc_attn_norm, gl.hc_attn_down, gl.hc_attn_inj, gl.hc_attn_up);
                wire_hc(gl.ds_hc_f_norm, gl.ds_hc_f_down, gl.ds_hc_f_split, gl.ds_hc_f_inj, gl.ds_hc_f_up, gl.ds_hc_f_col, gl.ds_hc_f_comb,
                        gl.hc_ffn_merged, gl.hc_ffn_norm, gl.hc_ffn_down, gl.hc_ffn_inj, gl.hc_ffn_up);
                if (desc.has_ple && l == desc.ple_layer) {
                    gl.has_ple = true;
                    const uint32_t cn = hc_dim * desc.ple_conv_kernel;
                    std::vector<float> cw_f32(cn);
                    if (lw.ple_conv1d.type == TensorType::F16) {
                        const auto* sp = static_cast<const uint16_t*>(lw.ple_conv1d.data);
                        for (uint32_t i = 0; i < cn; ++i) cw_f32[i] = fp16_to_fp32(sp[i]);
                    } else {
                        std::memcpy(cw_f32.data(), lw.ple_conv1d.data, size_t(cn) * sizeof(float));
                    }
                    if (!upload_tensor(lw.ple_key, hc_dim, desc.ple_dim, gl.ple_key) ||
                        !upload_tensor(lw.ple_value, h, desc.ple_dim, gl.ple_value) ||
                        !upload_tensor(lw.ple_norm_key, hc, h, gl.ple_norm_key) ||
                        !upload_tensor(lw.ple_norm_query, hc, h, gl.ple_norm_query) ||
                        !upload_tensor(lw.ple_norm_conv, hc, h, gl.ple_norm_conv) ||
                        !upload_raw(cw_f32.data(), size_t(cn) * sizeof(float), TensorType::F32, gl.ple_conv_f32)) {
                        destroy_llm_graph();
                        return false;
                    }
                    gl.ds_ple_k = next_ds();
                    write_ds(gl.ds_ple_k, slab_buf(gl.ple_key), gl.ple_key.offset, gl.ple_key.range, ab, g_ple_emb_off_, ple_emb_sz, ab, g_ple_k_off_, hc_x_sz, db, 0, ds_sz);
                    gl.ds_ple_v = next_ds();
                    write_ds(gl.ds_ple_v, slab_buf(gl.ple_value), gl.ple_value.offset, gl.ple_value.range, ab, g_ple_emb_off_, ple_emb_sz, ab, g_ple_v_off_, x_sz, db, 0, ds_sz);
                    gl.ds_ple_nk = next_ds();
                    write_ds(gl.ds_ple_nk, ab, g_ple_k_off_, hc_x_sz, slab_buf(gl.ple_norm_key), gl.ple_norm_key.offset, gl.ple_norm_key.range, db, 0, ds_sz, ab, g_ple_k_off_, hc_x_sz);
                    gl.ds_ple_nq = next_ds();
                    write_ds(gl.ds_ple_nq, ab, g_res_hc_off_, hc_x_sz, slab_buf(gl.ple_norm_query), gl.ple_norm_query.offset, gl.ple_norm_query.range, db, 0, ds_sz, ab, g_ple_q_off_, hc_x_sz);
                    gl.ds_ple_gate = next_ds();
                    write_ds(gl.ds_ple_gate, ab, g_ple_k_off_, hc_x_sz, ab, g_ple_q_off_, hc_x_sz, ab, g_ple_v_off_, x_sz, ab, g_ple_gv_off_, hc_x_sz);
                    gl.ds_ple_nc = next_ds();
                    write_ds(gl.ds_ple_nc, ab, g_ple_gv_off_, hc_x_sz, slab_buf(gl.ple_norm_conv), gl.ple_norm_conv.offset, gl.ple_norm_conv.range, db, 0, ds_sz, ab, g_ple_cn_off_, hc_x_sz);
                    gl.ds_ple_gv_add = next_ds();
                    write_ds(gl.ds_ple_gv_add, ab, g_ple_gv_off_, hc_x_sz, db, 0, ds_sz, db, 0, ds_sz, ab, g_res_hc_off_, hc_x_sz);
                    gl.ds_ple_conv = next_ds();
                    write_ds(gl.ds_ple_conv, ab, g_ple_cn_off_, hc_x_sz, slab_buf(gl.ple_conv_f32), gl.ple_conv_f32.offset, gl.ple_conv_f32.range,
                             graph_ple_state_buf_.buf, 0, ple_state_bytes, ab, g_res_hc_off_, hc_x_sz);
                }
            } else {
                const GraphTensorRef& eff_ffn_norm = use_q35_ops ? lw.post_attn_norm : lw.ffn_norm;
                const bool has_gemma_post_attn = (!use_q35_ops && lw.post_attn_norm.data != nullptr);
                if (!upload_tensor(lw.attn_norm, 1, h, gl.attn_norm) ||
                    !upload_tensor(eff_ffn_norm, 1, h, gl.ffn_norm)) {
                    destroy_llm_graph();
                    return false;
                }
                if (has_gemma_post_attn && !upload_tensor(lw.post_attn_norm, 1, h, gl.post_attn_norm)) {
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
            }

            if (gl.has_moe) {
                gl.moe_merged_gu = (lw.ffn_gate_up_exps.data != nullptr);
                if (!upload_tensor(lw.ffn_gate_inp, desc.n_experts, h, gl.moe_router)) { destroy_llm_graph(); return false; }
                if (lw.moe_expert_stride > 0) {
                    const auto* pg = static_cast<const uint8_t*>(gl.moe_merged_gu ? lw.ffn_gate_up_exps.data : lw.ffn_gate_exps.data);
                    const auto* pu = static_cast<const uint8_t*>(gl.moe_merged_gu ? lw.ffn_gate_up_exps.data : lw.ffn_up_exps.data);
                    const auto* pd = static_cast<const uint8_t*>(lw.ffn_down_exps.data);
                    const uint8_t* pmin = std::min({pg, pu, pd});
                    if (!upload_raw(pmin, uint64_t(desc.n_experts) * lw.moe_expert_stride,
                                    gl.moe_merged_gu ? lw.ffn_gate_up_exps.type : lw.ffn_gate_exps.type, gl.moe_gate_exps)) {
                        destroy_llm_graph();
                        return false;
                    }
                    gl.moe_up_exps = gl.moe_down_exps = gl.moe_gate_exps;
                    gl.moe_gate_rel_off = static_cast<uint32_t>(pg - pmin);
                    gl.moe_up_rel_off   = static_cast<uint32_t>(pu - pmin);
                    gl.moe_down_rel_off = static_cast<uint32_t>(pd - pmin);
                    gl.moe_gate_exp_stride = gl.moe_up_exp_stride = gl.moe_down_exp_stride = static_cast<uint32_t>(lw.moe_expert_stride);
                } else {
                    const VkDeviceSize dn_b = uint64_t(desc.n_experts) * tensor_bytes(lw.ffn_down_exps, h, e_ffn);
                    if (!upload_raw(lw.ffn_down_exps.data, dn_b, lw.ffn_down_exps.type, gl.moe_down_exps)) { destroy_llm_graph(); return false; }
                    gl.moe_down_exp_stride = static_cast<uint32_t>(tensor_bytes(lw.ffn_down_exps, h, e_ffn));
                    if (gl.moe_merged_gu) {
                        const VkDeviceSize gu_b = uint64_t(desc.n_experts) * tensor_bytes(lw.ffn_gate_up_exps, 2u * e_ffn, h);
                        if (!upload_raw(lw.ffn_gate_up_exps.data, gu_b, lw.ffn_gate_up_exps.type, gl.moe_gate_exps)) { destroy_llm_graph(); return false; }
                        gl.moe_up_exps = gl.moe_gate_exps;
                        gl.moe_gate_exp_stride = gl.moe_up_exp_stride = static_cast<uint32_t>(tensor_bytes(lw.ffn_gate_up_exps, 2u * e_ffn, h));
                    } else {
                        const VkDeviceSize gb = uint64_t(desc.n_experts) * tensor_bytes(lw.ffn_gate_exps, e_ffn, h);
                        const VkDeviceSize ub = uint64_t(desc.n_experts) * tensor_bytes(lw.ffn_up_exps, e_ffn, h);
                        if (!upload_raw(lw.ffn_gate_exps.data, gb, lw.ffn_gate_exps.type, gl.moe_gate_exps) ||
                            !upload_raw(lw.ffn_up_exps.data, ub, lw.ffn_up_exps.type, gl.moe_up_exps)) { destroy_llm_graph(); return false; }
                        gl.moe_gate_exp_stride = static_cast<uint32_t>(tensor_bytes(lw.ffn_gate_exps, e_ffn, h));
                        gl.moe_up_exp_stride   = static_cast<uint32_t>(tensor_bytes(lw.ffn_up_exps, e_ffn, h));
                    }
                }
                gl.moe_gate_type = gl.moe_merged_gu ? lw.ffn_gate_up_exps.type : lw.ffn_gate_exps.type;
                gl.moe_up_type   = gl.moe_merged_gu ? lw.ffn_gate_up_exps.type : lw.ffn_up_exps.type;
                gl.moe_down_type = lw.ffn_down_exps.type;
                gl.moe_gate_row_stride = static_cast<uint32_t>(tensor_row_bytes(gl.moe_gate_type, h));
                gl.moe_up_row_stride   = static_cast<uint32_t>(tensor_row_bytes(gl.moe_up_type, h));
                gl.moe_down_row_stride = static_cast<uint32_t>(tensor_row_bytes(gl.moe_down_type, e_ffn));

                gl.ds_moe_router = next_ds();
                write_ds(gl.ds_moe_router, slab_buf(gl.moe_router), gl.moe_router.offset, gl.moe_router.range,
                         ab, layer_in_off, x_sz, ab, g_moe_logits_off_, moe_log_sz, db, 0, ds_sz);
                gl.ds_moe_topk = next_ds();
                write_ds(gl.ds_moe_topk, ab, g_moe_logits_off_, moe_log_sz,
                         ab, g_moe_meta_off_, moe_ids_sz,
                         ab, g_moe_meta_off_ + static_cast<VkDeviceSize>(g_moe_w_meta_word_off_) * 4u, moe_ids_sz,
                         db, 0, ds_sz);
                gl.ds_moe_gate = next_ds();
                write_ds(gl.ds_moe_gate, slab_buf(gl.moe_gate_exps), gl.moe_gate_exps.offset, gl.moe_gate_exps.range,
                         ab, layer_in_off, x_sz, ab, g_moe_meta_off_, moe_ids_sz, ab, g_moe_gate_off_, moe_ef_sz);
                gl.ds_moe_up = next_ds();
                write_ds(gl.ds_moe_up, slab_buf(gl.moe_up_exps), gl.moe_up_exps.offset, gl.moe_up_exps.range,
                         ab, layer_in_off, x_sz, ab, g_moe_meta_off_, moe_ids_sz, ab, g_moe_up_off_, moe_ef_sz);
                gl.ds_moe_swiglu = next_ds();
                write_ds(gl.ds_moe_swiglu, ab, g_moe_gate_off_, moe_ef_sz, ab, g_moe_up_off_, moe_ef_sz, db, 0, ds_sz, ab, g_moe_act_off_, moe_ef_sz);
                gl.ds_moe_down = next_ds();
                write_ds(gl.ds_moe_down, slab_buf(gl.moe_down_exps), gl.moe_down_exps.offset, gl.moe_down_exps.range,
                         ab, g_moe_act_off_, moe_ef_sz, ab, g_moe_meta_off_, moe_meta_sz, ab, g_proj_out_off_, x_sz);
                if (lw.ffn_gate_shexp.data && lw.ffn_up_shexp.data && lw.ffn_down_shexp.data && s_ffn > 0u) {
                    gl.moe_has_shared = true;
                    if (!upload_tensor(lw.ffn_gate_shexp, s_ffn, h, gl.moe_sh_gate) ||
                        !upload_tensor(lw.ffn_up_shexp, s_ffn, h, gl.moe_sh_up) ||
                        !upload_tensor(lw.ffn_down_shexp, h, s_ffn, gl.moe_sh_down) ||
                        (lw.ffn_gate_inp_shexp.data && !upload_tensor(lw.ffn_gate_inp_shexp, 1u, h, gl.moe_sh_gate_inp))) {
                        destroy_llm_graph();
                        return false;
                    }
                    if (gl.moe_sh_gate_inp.valid()) {
                        gl.ds_moe_sh_ginp = next_ds();
                        write_ds(gl.ds_moe_sh_ginp, slab_buf(gl.moe_sh_gate_inp), gl.moe_sh_gate_inp.offset, gl.moe_sh_gate_inp.range,
                                 ab, layer_in_off, x_sz, ab, g_moe_sh_sg_off_, moe_sh_g_sz, db, 0, ds_sz);
                    }
                    gl.ds_moe_sh_gate = next_ds();
                    write_ds(gl.ds_moe_sh_gate, slab_buf(gl.moe_sh_gate), gl.moe_sh_gate.offset, gl.moe_sh_gate.range,
                             ab, layer_in_off, x_sz, ab, g_moe_sh_g_off_, moe_sh_f_sz, db, 0, ds_sz);
                    gl.ds_moe_sh_up = next_ds();
                    write_ds(gl.ds_moe_sh_up, slab_buf(gl.moe_sh_up), gl.moe_sh_up.offset, gl.moe_sh_up.range,
                             ab, layer_in_off, x_sz, ab, g_moe_sh_u_off_, moe_sh_f_sz, db, 0, ds_sz);
                    gl.ds_moe_sh_swiglu = next_ds();
                    write_ds(gl.ds_moe_sh_swiglu, ab, g_moe_sh_g_off_, moe_sh_f_sz, ab, g_moe_sh_u_off_, moe_sh_f_sz, db, 0, ds_sz, ab, g_moe_sh_a_off_, moe_sh_f_sz);
                    gl.ds_moe_sh_down = next_ds();
                    write_ds(gl.ds_moe_sh_down, slab_buf(gl.moe_sh_down), gl.moe_sh_down.offset, gl.moe_sh_down.range,
                             ab, g_moe_sh_a_off_, moe_sh_f_sz, ab, g_moe_sh_o_off_, x_sz, db, 0, ds_sz);
                    gl.ds_moe_sh_add = next_ds();
                    write_ds(gl.ds_moe_sh_add, ab, g_moe_sh_o_off_, x_sz, ab, g_moe_sh_sg_off_, moe_sh_g_sz, db, 0, ds_sz, ab, g_proj_out_off_, x_sz);
                }
            } else {
                const uint32_t d_ffn = (desc.ffn_dim > 0u) ? desc.ffn_dim : ffn;
                if (!upload_tensor(lw.w_gate, d_ffn, h, gl.w_gate) ||
                    !upload_tensor(lw.w_up, d_ffn, h, gl.w_up) ||
                    !upload_tensor(lw.w_down, h, d_ffn, gl.w_down)) {
                    destroy_llm_graph();
                    return false;
                }
            }

            if (use_q35_ops && gl.is_recurrent) {
                gl.sc_state_off    = sc_layer_bytes * gl.slot;
                gl.sc_state_range  = q35_conv_bytes;
                gl.ssm_state_off   = gl.sc_state_off + q35_conv_bytes;
                gl.ssm_state_range = q35_ssm_bytes;
                gl.q35_merged_qkvz = (lw.ssm_qkv_gate.data != nullptr);
                gl.q35_merged_ba   = (lw.ssm_beta_alpha.data != nullptr);

                if (gl.q35_merged_qkvz) {
                    if (!upload_tensor(lw.ssm_qkv_gate, q35_conv_ch + q35_val_dim, h, gl.ssm_qkv_gate)) { destroy_llm_graph(); return false; }
                    gl.ds_q35_qkv = next_ds();
                    write_ds(gl.ds_q35_qkv, slab_buf(gl.ssm_qkv_gate), gl.ssm_qkv_gate.offset, gl.ssm_qkv_gate.range,
                             ab, layer_in_off, x_sz, ab, g_bcx_off_, q35_big_sz, db, 0, ds_sz);
                } else {
                    if (!upload_tensor(lw.ssm_qkv, q35_conv_ch, h, gl.ssm_qkv) ||
                        !upload_tensor(lw.ssm_z, q35_val_dim, h, gl.ssm_z)) {
                        destroy_llm_graph();
                        return false;
                    }
                    gl.ds_q35_qkv = next_ds();
                    write_ds(gl.ds_q35_qkv, slab_buf(gl.ssm_qkv), gl.ssm_qkv.offset, gl.ssm_qkv.range,
                             ab, layer_in_off, x_sz, ab, g_bcx_off_, q35_big_sz, db, 0, ds_sz);
                    gl.ds_q35_z = next_ds();
                    write_ds(gl.ds_q35_z, slab_buf(gl.ssm_z), gl.ssm_z.offset, gl.ssm_z.range,
                             ab, layer_in_off, x_sz, ab, g_q35_z_off_, q35_z_sz, db, 0, ds_sz);
                }

                if (gl.q35_merged_ba) {
                    if (!upload_tensor(lw.ssm_beta_alpha, 2u * q35_Hv, h, gl.ssm_beta_alpha)) { destroy_llm_graph(); return false; }
                    gl.ds_q35_beta = next_ds();
                    write_ds(gl.ds_q35_beta, slab_buf(gl.ssm_beta_alpha), gl.ssm_beta_alpha.offset, gl.ssm_beta_alpha.range,
                             ab, layer_in_off, x_sz, ab, g_beta_off_, q35_beta_sz, db, 0, ds_sz);
                } else {
                    if (!upload_tensor(lw.ssm_beta, q35_Hv, h, gl.ssm_beta) ||
                        !upload_tensor(lw.ssm_alpha, q35_Hv, h, gl.ssm_alpha)) {
                        destroy_llm_graph();
                        return false;
                    }
                    gl.ds_q35_beta = next_ds();
                    write_ds(gl.ds_q35_beta, slab_buf(gl.ssm_beta), gl.ssm_beta.offset, gl.ssm_beta.range,
                             ab, layer_in_off, x_sz, ab, g_beta_off_, q35_beta_sz, db, 0, ds_sz);
                    gl.ds_q35_alpha = next_ds();
                    write_ds(gl.ds_q35_alpha, slab_buf(gl.ssm_alpha), gl.ssm_alpha.offset, gl.ssm_alpha.range,
                             ab, layer_in_off, x_sz, ab, g_alpha_off_, q35_alpha_sz, db, 0, ds_sz);
                }

                std::vector<float> dt_a_concat(2u * q35_Hv);
                std::memcpy(dt_a_concat.data(),          lw.ssm_dt_bias.data, q35_Hv * sizeof(float));
                std::memcpy(dt_a_concat.data() + q35_Hv, lw.ssm_a.data,       q35_Hv * sizeof(float));
                if (!upload_raw(dt_a_concat.data(), 2ULL * q35_Hv * sizeof(float), TensorType::F32, gl.ssm_dt_a) ||
                    !upload_tensor(lw.ssm_conv1d, q35_conv_ch, desc.ssm_conv_kernel, gl.ssm_conv1d) ||
                    !upload_tensor(lw.ssm_norm, 1, q35_Sv, gl.ssm_norm) ||
                    !upload_tensor(lw.ssm_out, h, q35_val_dim, gl.ssm_out)) {
                    destroy_llm_graph();
                    return false;
                }

                gl.ds_q35_convl2 = next_ds();
                write_ds(gl.ds_q35_convl2, ab, g_bcx_off_, q35_big_sz,
                         slab_buf(gl.ssm_conv1d), gl.ssm_conv1d.offset, gl.ssm_conv1d.range,
                         graph_sc_state_buf_.buf, gl.sc_state_off, gl.sc_state_range,
                         ab, g_conv_y_off_, q35_conv_sz);

                gl.ds_q35_dmulti = next_ds();
                write_ds(gl.ds_q35_dmulti, ab, g_conv_y_off_, q35_conv_sz,
                         ab, g_beta_off_, q35_bac_sz,
                         slab_buf(gl.ssm_dt_a), gl.ssm_dt_a.offset, gl.ssm_dt_a.range,
                         graph_sc_state_buf_.buf, gl.ssm_state_off, gl.ssm_state_range);

                gl.ds_q35_gnorm = next_ds();
                write_ds(gl.ds_q35_gnorm, ab, g_q35_core_off_, q35_core_sz,
                         ab, gl.q35_merged_qkvz ? g_bcx_off_ : g_q35_z_off_, gl.q35_merged_qkvz ? q35_big_sz : q35_z_sz,
                         slab_buf(gl.ssm_norm), gl.ssm_norm.offset, gl.ssm_norm.range,
                         db, 0, ds_sz);

                gl.ds_q35_out = next_ds();
                write_ds(gl.ds_q35_out, slab_buf(gl.ssm_out), gl.ssm_out.offset, gl.ssm_out.range,
                         ab, g_q35_core_off_, q35_core_sz, ab, g_proj_out_off_, x_sz, db, 0, ds_sz);
            } else if (gl.is_recurrent) {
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
                if (!upload_tensor(lw.wq, wq_out_dim, h, gl.wq) ||
                    !upload_tensor(lw.wk, kv_dim, h, gl.wk) ||
                    !upload_tensor(lw.wv, kv_dim, h, gl.wv) ||
                    !upload_tensor(lw.wo, h, q_dim, gl.wo)) {
                    destroy_llm_graph();
                    return false;
                }
                if (lw.bq.data && !upload_tensor(lw.bq, 1, wq_out_dim, gl.bq)) { destroy_llm_graph(); return false; }
                if (lw.bk.data && !upload_tensor(lw.bk, 1, kv_dim, gl.bk)) { destroy_llm_graph(); return false; }
                if (lw.bv.data && !upload_tensor(lw.bv, 1, kv_dim, gl.bv)) { destroy_llm_graph(); return false; }
                if (lw.q_norm.data && !upload_tensor(lw.q_norm, 1, desc.head_dim, gl.q_norm)) { destroy_llm_graph(); return false; }
                if (lw.k_norm.data && !upload_tensor(lw.k_norm, 1, desc.head_dim, gl.k_norm)) { destroy_llm_graph(); return false; }

                const VkDeviceSize q_dst_off = gl.q_norm.valid() ? g_q_pre_off_ : g_q_off_;
                const VkDeviceSize k_dst_off = gl.k_norm.valid() ? g_k_pre_off_ : g_k_off_;
                const VkDeviceSize wq_dst_off = use_q35_ops ? g_q35_qgate_off_ : q_dst_off;
                const VkDeviceSize wq_dst_sz  = use_q35_ops ? q35_qgate_sz     : q_sz;
                gl.ds_wq = next_ds();
                write_ds(gl.ds_wq, slab_buf(gl.wq), gl.wq.offset, gl.wq.range, ab, layer_in_off, x_sz, ab, wq_dst_off, wq_dst_sz, db, 0, ds_sz);
                gl.ds_wk = next_ds();
                write_ds(gl.ds_wk, slab_buf(gl.wk), gl.wk.offset, gl.wk.range, ab, layer_in_off, x_sz, ab, k_dst_off, kv_sz, db, 0, ds_sz);
                gl.ds_wv = next_ds();
                write_ds(gl.ds_wv, slab_buf(gl.wv), gl.wv.offset, gl.wv.range, ab, layer_in_off, x_sz, ab, g_v_off_, kv_sz, db, 0, ds_sz);
                if (gl.bq.valid()) {
                    gl.ds_bq = next_ds();
                    write_ds(gl.ds_bq, slab_buf(gl.bq), gl.bq.offset, gl.bq.range, db, 0, ds_sz, db, 0, ds_sz, ab, wq_dst_off, wq_dst_sz);
                }
                if (use_q35_ops) {
                    gl.ds_q35_deint_q = next_ds();
                    write_ds(gl.ds_q35_deint_q, ab, g_q35_qgate_off_, q35_qgate_sz, db, 0, ds_sz, db, 0, ds_sz, ab, q_dst_off, q_sz);
                    gl.ds_q35_mul_sig = next_ds();
                    write_ds(gl.ds_q35_mul_sig, ab, g_q35_qgate_off_, q35_qgate_sz, db, 0, ds_sz, db, 0, ds_sz, ab, g_attn_out_off_, q_sz);
                }
                if (want_qsa && lw.index_k_proj.data && lw.index_q_proj.data && lw.index_k_norm.data && lw.index_q_norm.data) {
                    gl.has_qsa = true;
                    gl.qsa_raw_off    = qsa_raw_layer_bytes * gl.slot;
                    gl.qsa_raw_range  = qsa_raw_layer_bytes;
                    gl.qsa_pool_off   = qsa_pool_layer_bytes * gl.slot;
                    gl.qsa_pool_range = qsa_pool_layer_bytes;
                    if (!upload_tensor(lw.index_k_proj, qsa_idx_d, h, gl.idx_k_proj) ||
                        !upload_tensor(lw.index_q_proj, qsa_idx_h * qsa_idx_d, h, gl.idx_q_proj) ||
                        !upload_tensor(lw.index_k_norm, 1u, qsa_idx_d, gl.idx_k_norm) ||
                        !upload_tensor(lw.index_q_norm, 1u, qsa_idx_d, gl.idx_q_norm)) {
                        destroy_llm_graph();
                        return false;
                    }
                    gl.ds_qsa_kproj = next_ds();
                    write_ds(gl.ds_qsa_kproj, slab_buf(gl.idx_k_proj), gl.idx_k_proj.offset, gl.idx_k_proj.range, ab, layer_in_off, x_sz, ab, g_qsa_kraw_off_, qsa_kr_sz, db, 0, ds_sz);
                    gl.ds_qsa_kstore = next_ds();
                    write_ds(gl.ds_qsa_kstore, ab, g_qsa_kraw_off_, qsa_kr_sz, db, 0, ds_sz, db, 0, ds_sz, graph_qsa_raw_buf_.buf, gl.qsa_raw_off, gl.qsa_raw_range);
                    gl.ds_qsa_kpool = next_ds();
                    write_ds(gl.ds_qsa_kpool, graph_qsa_raw_buf_.buf, gl.qsa_raw_off, gl.qsa_raw_range,
                             slab_buf(gl.idx_k_norm), gl.idx_k_norm.offset, gl.idx_k_norm.range,
                             db, 0, ds_sz, graph_qsa_pool_buf_.buf, gl.qsa_pool_off, gl.qsa_pool_range);
                    gl.ds_qsa_qproj = next_ds();
                    write_ds(gl.ds_qsa_qproj, slab_buf(gl.idx_q_proj), gl.idx_q_proj.offset, gl.idx_q_proj.range, ab, layer_in_off, x_sz, ab, g_qsa_qidx_off_, qsa_qi_sz, db, 0, ds_sz);
                    gl.ds_qsa_qnr = next_ds();
                    write_ds(gl.ds_qsa_qnr, db, 0, ds_sz, slab_buf(gl.idx_q_norm), gl.idx_q_norm.offset, gl.idx_q_norm.range, db, 0, ds_sz, ab, g_qsa_qidx_off_, qsa_qi_sz);
                    gl.ds_qsa_topk = next_ds();
                    write_ds(gl.ds_qsa_topk, ab, g_qsa_qidx_off_, qsa_qi_sz,
                             graph_qsa_pool_buf_.buf, gl.qsa_pool_off, gl.qsa_pool_range,
                             ab, g_qsa_scores_off_, qsa_sc_sz,
                             ab, g_qsa_sel_off_, qsa_sel_sz);
                    gl.ds_qsa_gqa = next_ds();
                    write_ds(gl.ds_qsa_gqa, graph_kv_k_buf_.buf, gl.kv_layer_off, gl.kv_layer_range,
                             graph_kv_v_buf_.buf, gl.kv_v_layer_off, gl.kv_v_layer_range,
                             ab, g_qsa_sel_off_, qsa_sel_sz,
                             ab, g_q_off_, qsa_qo_sz);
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
                if (desc.has_lastkv && gl.lkv_consumer_slot >= 0) {
                    const uint32_t cslot = static_cast<uint32_t>(gl.lkv_consumer_slot);
                    gl.cons_layer_off   = lkv_cons_layer_bytes * cslot;
                    gl.cons_layer_range = lkv_cons_layer_bytes;

                    const uint32_t kv_mode_id = (desc.kv_quant == PRT_KV_QUANT_K8V3) ? 3u
                        : ((desc.kv_quant == PRT_KV_QUANT_TURBO3 || is_2zone) ? 2u : (desc.kv_is_q4 ? 1u : 0u));
                    std::vector<uint32_t> ad_blob(32u, 0u);
                    auto append_ad = [&](const GraphTensorRef& r, size_t count) -> uint32_t {
                        if (!r.data || count == 0) return 0u;
                        const uint32_t start_w = static_cast<uint32_t>(ad_blob.size());
                        ad_blob.resize(start_w + count);
                        if (r.type == TensorType::F32) {
                            std::memcpy(ad_blob.data() + start_w, r.data, count * sizeof(uint32_t));
                        } else if (r.type == TensorType::F16) {
                            const auto* sp = static_cast<const uint16_t*>(r.data);
                            for (size_t i = 0; i < count; ++i) {
                                const float fv = fp16_to_fp32(sp[i]);
                                std::memcpy(&ad_blob[start_w + i], &fv, sizeof(uint32_t));
                            }
                        } else {
                            const auto* sp = static_cast<const uint16_t*>(r.data);
                            for (size_t i = 0; i < count; ++i) {
                                const float fv = bf16_to_fp32(sp[i]);
                                std::memcpy(&ad_blob[start_w + i], &fv, sizeof(uint32_t));
                            }
                        }
                        return start_w;
                    };
                    const uint32_t mh = gl.lkv_xhdual ? 4u : desc.n_kv_heads;
                    const bool has_rab  = (lw.lkv_mk_rope_a.data && lw.lkv_mk_rope_b.data && lkv_half_r > 0u);
                    const bool has_mn   = (lw.lkv_mk_nope.data && lkv_nope_d > 0u);
                    const bool has_mv   = (lw.lkv_mv.data != nullptr);
                    const bool has_dynq = (lkv_nope_d > 0u && lkv_R > 0u &&
                                           lw.lkv_dynq_w1.data && lw.lkv_dynq_w2.data && lw.lkv_dynq_w3.data);
                    const bool has_dyno = (lkv_R > 0u &&
                                           lw.lkv_dyno_w1.data && lw.lkv_dyno_wq.data && lw.lkv_dyno_w2.data);
                    ad_blob[0]  = desc.n_heads;
                    ad_blob[1]  = desc.n_kv_heads;
                    ad_blob[2]  = desc.head_dim;
                    ad_blob[3]  = kv_mode_id;
                    ad_blob[4]  = is_2zone ? 1u : 0u;
                    ad_blob[5]  = gl.lkv_xhdual ? 1u : 0u;
                    ad_blob[6]  = lkv_rot_d;
                    ad_blob[7]  = lkv_R;
                    ad_blob[8]  = static_cast<uint32_t>(g_lkv_donor_v_off_);
                    ad_blob[9]  = static_cast<uint32_t>(g_lkv_donor_z1_off_ >> 2);
                    ad_blob[10] = static_cast<uint32_t>((g_k_off_ - g_q_off_) >> 2);
                    ad_blob[11] = static_cast<uint32_t>((g_v_off_ - g_q_off_) >> 2);
                    ad_blob[12] = static_cast<uint32_t>((g_attn_out_off_ - g_q_off_) >> 2);
                    ad_blob[13] = is_2zone ? static_cast<uint32_t>((g_pin_map_off_ - g_q_off_) >> 2) : 0u;
                    ad_blob[14] = static_cast<uint32_t>((g_cons_pin_map_off_ - g_q_off_) >> 2);
                    ad_blob[15] = (has_rab ? 1u : 0u) | (has_mn ? 2u : 0u) | (has_mv ? 4u : 0u) |
                                  (has_dynq ? 8u : 0u) | (has_dyno ? 16u : 0u);
                    ad_blob[16] = has_rab  ? append_ad(lw.lkv_mk_rope_a, size_t(mh) * lkv_half_r) : 0u;
                    ad_blob[17] = has_rab  ? append_ad(lw.lkv_mk_rope_b, size_t(mh) * lkv_half_r) : 0u;
                    ad_blob[18] = has_mn   ? append_ad(lw.lkv_mk_nope,   size_t(mh) * lkv_nope_d * lkv_nope_d) : 0u;
                    ad_blob[19] = has_mv   ? append_ad(lw.lkv_mv,        size_t(mh) * desc.head_dim * desc.head_dim) : 0u;
                    ad_blob[20] = has_dynq ? append_ad(lw.lkv_dynq_w1,   size_t(desc.n_heads) * lkv_nope_d * lkv_R) : 0u;
                    ad_blob[21] = has_dynq ? append_ad(lw.lkv_dynq_w2,   size_t(desc.n_heads) * lkv_R * (gl.lkv_xhdual ? (2u * lkv_nope_d) : lkv_nope_d)) : 0u;
                    ad_blob[22] = has_dynq ? append_ad(lw.lkv_dynq_w3,   size_t(desc.n_heads) * lkv_nope_d * lkv_R) : 0u;
                    ad_blob[23] = has_dyno ? append_ad(lw.lkv_dyno_w1,   size_t(desc.n_heads) * (gl.lkv_xhdual ? (2u * desc.head_dim) : desc.head_dim) * lkv_R) : 0u;
                    ad_blob[24] = has_dyno ? append_ad(lw.lkv_dyno_wq,   size_t(desc.n_heads) * lkv_qin_d * lkv_R) : 0u;
                    ad_blob[25] = has_dyno ? append_ad(lw.lkv_dyno_w2,   size_t(desc.n_heads) * lkv_R * desc.head_dim) : 0u;

                    if (!upload_raw(ad_blob.data(), ad_blob.size() * sizeof(uint32_t), TensorType::F32, gl.lkv_adapter_blob)) {
                        destroy_llm_graph();
                        return false;
                    }
                    gl.ds_lkv_gqa = next_ds();
                    write_ds(gl.ds_lkv_gqa,
                             graph_kv_k_buf_.buf, 0, donor_packed_bytes,
                             graph_lkv_cons_buf_.buf, gl.cons_layer_off, gl.cons_layer_range,
                             slab_buf(gl.lkv_adapter_blob), gl.lkv_adapter_blob.offset, gl.lkv_adapter_blob.range,
                             ab, g_q_off_, act_q_to_cpin_sz);
                    gl.ds_lkv_store = next_ds();
                    write_ds(gl.ds_lkv_store,
                             ab, g_k_off_, kv_sz,
                             ab, g_v_off_, kv_sz,
                             ab, g_cons_pin_map_off_, cons_pin_map_sz,
                             graph_lkv_cons_buf_.buf, gl.cons_layer_off, gl.cons_layer_range);
                } else {
                    const VkBuffer v_buf_b = desc.has_lastkv ? graph_kv_k_buf_.buf : graph_kv_v_buf_.buf;
                    const VkDeviceSize eff_v_off = (desc.has_lastkv ? g_lkv_donor_v_off_ : 0) + gl.kv_v_layer_off;
                    gl.ds_kv_write = next_ds();
                    write_ds(gl.ds_kv_write, ab, g_k_off_, kv_sz, ab, g_v_off_, kv_sz,
                             graph_kv_k_buf_.buf, gl.kv_layer_off, gl.kv_layer_range,
                             v_buf_b, eff_v_off, gl.kv_v_layer_range);
                    gl.ds_rope_k_kv_w = next_ds();
                    write_ds(gl.ds_rope_k_kv_w, ab, g_k_off_, kv_sz, ab, g_v_off_, kv_sz,
                             graph_kv_k_buf_.buf, gl.kv_layer_off, gl.kv_layer_range,
                             v_buf_b, eff_v_off, gl.kv_v_layer_range);
                    gl.ds_gqa = next_ds();
                    write_ds(gl.ds_gqa, graph_kv_k_buf_.buf, gl.kv_layer_off, gl.kv_layer_range,
                             v_buf_b, eff_v_off, gl.kv_v_layer_range,
                             ab, g_q_off_, q_sz, ab, g_attn_out_off_, q_sz);
                    if (is_2zone) {
                        const VkBuffer z2_buf_b = desc.has_lastkv ? graph_kv_k_buf_.buf : graph_2zone_buf_.buf;
                        gl.zone2_layer_off   = (desc.has_lastkv ? g_lkv_donor_z1_off_ : 0) + zone2_layer_bytes * gl.slot;
                        gl.zone2_layer_range = zone2_layer_bytes;
                        gl.ds_2zone_store = next_ds();
                        write_ds(gl.ds_2zone_store, ab, g_k_off_, kv_sz, ab, g_v_off_, kv_sz,
                                 ab, g_pin_map_off_, pin_map_sz,
                                 z2_buf_b, gl.zone2_layer_off, gl.zone2_layer_range);
                        gl.ds_quest_upd = next_ds();
                        write_ds(gl.ds_quest_upd, graph_kv_k_buf_.buf, gl.kv_layer_off, gl.kv_layer_range,
                                 db, 0, ds_sz, db, 0, ds_sz,
                                 z2_buf_b, gl.zone2_layer_off, gl.zone2_layer_range);
                        gl.ds_gqa_2zone = next_ds();
                        write_ds(gl.ds_gqa_2zone, graph_kv_k_buf_.buf, gl.kv_layer_off, gl.kv_layer_range,
                                 v_buf_b, eff_v_off, gl.kv_v_layer_range,
                                 z2_buf_b, gl.zone2_layer_off, gl.zone2_layer_range,
                                 ab, g_q_off_, act_q_to_pin_sz);
                    }
                }
                gl.ds_wo = next_ds();
                write_ds(gl.ds_wo, slab_buf(gl.wo), gl.wo.offset, gl.wo.range, ab, g_attn_out_off_, q_sz, ab, g_proj_out_off_, x_sz, db, 0, ds_sz);
            }
            if (!desc.is_qwen4) {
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
            }
            if (!gl.has_moe) {
                gl.ds_w_gate = next_ds();
                write_ds(gl.ds_w_gate, slab_buf(gl.w_gate), gl.w_gate.offset, gl.w_gate.range, ab, layer_in_off, x_sz, ab, g_gate_off_, ffn_sz, db, 0, ds_sz);
                gl.ds_w_up = next_ds();
                write_ds(gl.ds_w_up, slab_buf(gl.w_up), gl.w_up.offset, gl.w_up.range, ab, layer_in_off, x_sz, ab, g_up_off_, ffn_sz, db, 0, ds_sz);
                gl.ds_swiglu = next_ds();
                write_ds(gl.ds_swiglu, ab, g_gate_off_, ffn_sz, ab, g_up_off_, ffn_sz, db, 0, ds_sz, ab, g_act_off_, ffn_sz);
                gl.ds_w_down = next_ds();
                write_ds(gl.ds_w_down, slab_buf(gl.w_down), gl.w_down.offset, gl.w_down.range, ab, g_act_off_, ffn_sz, ab, g_proj_out_off_, x_sz, db, 0, ds_sz);
            }
            if (!desc.is_qwen4) {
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
            }

            if (g_dp4a_ready_) {
                const VkDeviceSize res1_src_off = gl.post_attn_norm.valid() ? g_post_norm_off_ : g_proj_out_off_;
                if (!gl.is_recurrent) {
                    gl.use_dp4a_qkv = (dp4a_pipe_for(gl.wq.type) != VK_NULL_HANDLE &&
                                       dp4a_pipe_for(gl.wk.type) != VK_NULL_HANDLE &&
                                       dp4a_pipe_for(gl.wv.type) != VK_NULL_HANDLE);
                    gl.ds_attn_norm_q8 = next_ds();
                    write_ds(gl.ds_attn_norm_q8, ab, g_x_off_, x_sz, slab_buf(gl.attn_norm), gl.attn_norm.offset, gl.attn_norm.range,
                             db, 0, ds_sz, ab, g_xq_off_, g_xq_total_sz_);
                    const VkDeviceSize q_dp4a_dst  = gl.q_norm.valid() ? g_q_pre_off_ : g_q_off_;
                    const VkDeviceSize k_dp4a_dst  = gl.k_norm.valid() ? g_k_pre_off_ : g_k_off_;
                    const VkDeviceSize wq_dp4a_dst = desc.hybrid_qwen35 ? g_q35_qgate_off_ : q_dp4a_dst;
                    const VkDeviceSize wq_dp4a_sz  = desc.hybrid_qwen35 ? q35_qgate_sz     : q_sz;
                    gl.ds_wq_dp4a = next_ds();
                    write_ds(gl.ds_wq_dp4a, slab_buf(gl.wq), gl.wq.offset, gl.wq.range, ab, g_xq_off_, xq_h_sz, ab, wq_dp4a_dst, wq_dp4a_sz, ab, g_xm_off_, xm_h_sz);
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
        if (!desc.is_qwen4) {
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
        graph_logit_rows_cap_ = logit_rows_cap;
        graph_ds_layer_bytes_ = ds_layer_bytes;
        graph_sc_total_bytes_ = sc_total_bytes;
        graph_n_attn_layers_ = n_attn_layers;
        graph_n_rec_layers_ = n_rec_layers;
        graph_q35_conv_bytes_ = q35_conv_bytes;
        graph_q35_ssm_bytes_ = q35_ssm_bytes;
        graph_hot_ring_cap_ = max_hot_ring;
        graph_pin_fp16_cap_ = max_pin_cap;
        graph_quest_pages_ = quest_pages;
        graph_kv_k_layer_bytes_ = kv_k_layer_bytes;
        graph_kv_v_layer_bytes_ = kv_v_layer_bytes;
        graph_zone2_layer_bytes_ = zone2_layer_bytes;
        graph_lkv_cons_layer_bytes_ = lkv_cons_layer_bytes;
        graph_lkv_num_consumers_ = lkv_num_consumers;
        graph_lkv_sink_cap_ = lkv_sink_cap;
        graph_lkv_ring_cap_ = lkv_ring_cap;
        graph_lkv_pin_cap_  = lkv_pin_cap;
        graph_ple_state_bytes_ = ple_state_bytes;
        graph_qsa_raw_layer_bytes_ = qsa_raw_layer_bytes;
        graph_qsa_pool_layer_bytes_ = qsa_pool_layer_bytes;
        graph_qsa_max_pools_ = qsa_max_pools;
        graph_qsa_top_pools_ = qsa_top_pools;
        graph_host_kv_dirty_ = false;
        graph_kv_owner_ = nullptr;
        graph_ready_ = true;
        return true;
    }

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

