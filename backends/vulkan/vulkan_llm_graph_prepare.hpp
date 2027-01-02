// Internal `VulkanDynamicBackend::prepare_llm_graph` included via `vulkan_llm_graph.hpp`.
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

