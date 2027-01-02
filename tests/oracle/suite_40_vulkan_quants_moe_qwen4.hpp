#pragma once

// ── 40. Vulkan 1.0 Extra 7 Quants (Q4_1/Q5_0/Q5_1/Q2_K/Q3_K/Q5_K/IQ4_XS) + MoE & Qwen4 (HC/PLE/QSA) Unified Graph ──
void test_vulkan_extra_quants_moe_and_qwen4_oracle() {
    std::printf("\n[Suite 40/40] Vulkan 58-Shader SPIR-V Audit + 7 Extra Quants + MoE/Qwen4 (HC/PLE/QSA) Graph...\n");

    // 40A. Static SPIR-V magic & size audit for the 6 new Vulkan 1.0 compute shaders (52 -> 58 total)
    static_assert(vk_spv::k_q_extra_32_matmul[0]  == 0x07230203u, "Invalid SPIR-V magic on k_q_extra_32_matmul");
    static_assert(vk_spv::k_q_extra_256_matmul[0] == 0x07230203u, "Invalid SPIR-V magic on k_q_extra_256_matmul");
    static_assert(vk_spv::k_moe_routed[0]         == 0x07230203u, "Invalid SPIR-V magic on k_moe_routed");
    static_assert(vk_spv::k_hc_ple_ops[0]         == 0x07230203u, "Invalid SPIR-V magic on k_hc_ple_ops");
    static_assert(vk_spv::k_qsa_ops[0]            == 0x07230203u, "Invalid SPIR-V magic on k_qsa_ops");
    static_assert(vk_spv::k_qsa_gqa_attn[0]       == 0x07230203u, "Invalid SPIR-V magic on k_qsa_gqa_attn");
    static_assert(sizeof(vk_spv::k_q_extra_32_matmul)  > 64u, "Empty k_q_extra_32_matmul SPIR-V");
    static_assert(sizeof(vk_spv::k_q_extra_256_matmul) > 64u, "Empty k_q_extra_256_matmul SPIR-V");
    static_assert(sizeof(vk_spv::k_moe_routed)         > 64u, "Empty k_moe_routed SPIR-V");
    static_assert(sizeof(vk_spv::k_hc_ple_ops)         > 64u, "Empty k_hc_ple_ops SPIR-V");
    static_assert(sizeof(vk_spv::k_qsa_ops)            > 64u, "Empty k_qsa_ops SPIR-V");
    static_assert(sizeof(vk_spv::k_qsa_gqa_attn)       > 64u, "Empty k_qsa_gqa_attn SPIR-V");

    // 40B. Live Vulkan parity (runs on Linux Mesa Lavapipe CI & Android devices with Vulkan ICD; skips cleanly on macOS)
#if defined(__linux__) || defined(__ANDROID__)
    auto vk_be = create_vulkan_backend(nullptr);
    if (!vk_be) {
        std::printf("  PASS SPIR-V 58/58 static audit | SKIP Vulkan-Live (no Vulkan ICD on host)\n");
        return;
    }
    auto ref_be = create_cpu_ref_backend();
    StaticArena scratch;
    CHECK(scratch.init(1024 * 1024), "s40 scratch init");

    // 40B-1. Verify all 7 newly added quantization formats (M=1 GEMV & M=3 MatMul) match CPU_REF
    {
        constexpr uint32_t OUT_D = 16u, IN_D = 256u, M_B = 3u;
        auto wf = make_det_floats(size_t(OUT_D) * IN_D, 0.35f, 4001);
        auto xf = make_det_floats(size_t(M_B) * IN_D,   0.45f, 4002);

        auto check_mat = [&](TensorType t, const void* w_ptr, const char* lbl) {
            for (uint32_t m : {1u, M_B}) {
                std::vector<float> y_ref(size_t(m) * OUT_D, 0.0f);
                std::vector<float> y_vk(size_t(m) * OUT_D,  0.0f);
                ref_be->matmul(t, w_ptr, xf.data(), y_ref.data(), m, OUT_D, IN_D, scratch);
                vk_be->matmul(t, w_ptr, xf.data(), y_vk.data(),  m, OUT_D, IN_D, scratch);
                double dot = 0.0, na = 0.0, nb = 0.0, max_err = 0.0;
                for (size_t i = 0; i < y_ref.size(); ++i) {
                    CHECK(std::isfinite(y_vk[i]), "s40 %s m=%u non-finite at %zu", lbl, m, i);
                    dot += double(y_ref[i]) * y_vk[i];
                    na  += double(y_ref[i]) * y_ref[i];
                    nb  += double(y_vk[i])  * y_vk[i];
                    max_err = std::max(max_err, std::fabs(double(y_ref[i]) - double(y_vk[i])));
                }
                const double cos_s = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
                CHECK(cos_s > 0.9999 && max_err < 1e-2,
                      "s40 Vulkan %s m=%u mismatch: cos=%.6f max_err=%.6f", lbl, m, cos_s, max_err);
            }
        };

        std::vector<BlockQ4_1>  wq41(OUT_D * (IN_D / QK4_1));
        std::vector<BlockQ5_0>  wq50(OUT_D * (IN_D / QK5_0));
        std::vector<BlockQ5_1>  wq51(OUT_D * (IN_D / QK5_1));
        std::vector<BlockQ2_K>  wq2k(OUT_D * (IN_D / QK_K));
        std::vector<BlockQ3_K>  wq3k(OUT_D * (IN_D / QK_K));
        std::vector<BlockQ5_K>  wq5k(OUT_D * (IN_D / QK_K));
        std::vector<BlockIQ4_XS> wiq4(OUT_D * (IN_D / QK_K));
        for (uint32_t r = 0; r < OUT_D; ++r) {
            const float* wr = wf.data() + size_t(r) * IN_D;
            quantize_row_q4_1(wr, wq41.data() + r * (IN_D / QK4_1), IN_D);
            quantize_row_q5_0(wr, wq50.data() + r * (IN_D / QK5_0), IN_D);
            quantize_row_q5_1(wr, wq51.data() + r * (IN_D / QK5_1), IN_D);
            quantize_row_q2_K(wr, wq2k.data() + r, IN_D);
            quantize_row_q3_K(wr, wq3k.data() + r, IN_D);
            quantize_row_iq4_xs(wr, wiq4.data() + r, IN_D);
            auto& b5 = wq5k[r];
            b5.d    = fp32_to_fp16(0.05f + 0.005f * float(r % 5));
            b5.dmin = fp32_to_fp16(0.02f + 0.002f * float(r % 3));
            for (int i = 0; i < K_SCALE_SIZE; ++i) b5.scales[i] = static_cast<uint8_t>((r * 13 + i * 7 + 19) & 0xFFu);
            for (int i = 0; i < QK_K / 8; ++i)     b5.qh[i]     = static_cast<uint8_t>((r * 29 + i * 11 + 5) & 0xFFu);
            for (int i = 0; i < QK_K / 2; ++i)     b5.qs[i]     = static_cast<uint8_t>((r * 37 + i * 17 + 3) & 0xFFu);
        }
        check_mat(TensorType::Q4_1,   wq41.data(), "Q4_1");
        check_mat(TensorType::Q5_0,   wq50.data(), "Q5_0");
        check_mat(TensorType::Q5_1,   wq51.data(), "Q5_1");
        check_mat(TensorType::Q2_K,   wq2k.data(), "Q2_K");
        check_mat(TensorType::Q3_K,   wq3k.data(), "Q3_K");
        check_mat(TensorType::Q5_K,   wq5k.data(), "Q5_K");
        check_mat(TensorType::IQ4_XS, wiq4.data(), "IQ4_XS");
        std::printf("  PASS Vulkan 7-quant parity (Q4_1, Q5_0, Q5_1, Q2_K, Q3_K, Q5_K, IQ4_XS; M=1 & M=3)\n");
    }

    // 40B-2. End-to-End Vulkan Unified Graph: Sparse MoE (`qwen35moe` with Q4_1/Q2_K/Q5_0 + shared expert)
    //        AND `qwen4exp` (HC=4 + PLE F16 conv1d + GDN sigmoid + QSA kpool=4 sparse attention across > 16 tokens!)
    auto make_vocab_s40 = []() {
        return std::vector<std::string>{
            "<|endoftext|>", "<|im_start|>", "<|im_end|>",
            "H", "e", "l", "o", " ", "W", "r", "d", "!",
            "A", "B", "C", "D", "E", "F", "0", "1", "2", "3",
            "user", "assistant", "\n", ":", ".", ","
        };
    };
    auto add_q4_0_mat = [](GGUFBuilder& b, const std::string& nm, uint32_t out_d, uint32_t in_d, float sc, int sd) {
        auto f = make_det_floats(size_t(out_d) * in_d, sc, sd);
        std::vector<BlockQ4_0> q(size_t(out_d) * (in_d / QK4_0));
        for (uint32_t r = 0; r < out_d; ++r) quantize_row_q4_0(f.data() + size_t(r) * in_d, q.data() + size_t(r) * (in_d / QK4_0), in_d);
        b.add_tensor(nm, TensorType::Q4_0, {in_d, out_d}, q.data(), q.size() * sizeof(BlockQ4_0));
    };
    auto add_q4_1_mat = [](GGUFBuilder& b, const std::string& nm, uint32_t out_d, uint32_t in_d, float sc, int sd) {
        auto f = make_det_floats(size_t(out_d) * in_d, sc, sd);
        std::vector<BlockQ4_1> q(size_t(out_d) * (in_d / QK4_1));
        for (uint32_t r = 0; r < out_d; ++r) quantize_row_q4_1(f.data() + size_t(r) * in_d, q.data() + size_t(r) * (in_d / QK4_1), in_d);
        b.add_tensor(nm, TensorType::Q4_1, {in_d, out_d}, q.data(), q.size() * sizeof(BlockQ4_1));
    };
    auto add_q5_0_mat = [](GGUFBuilder& b, const std::string& nm, uint32_t out_d, uint32_t in_d, float sc, int sd) {
        auto f = make_det_floats(size_t(out_d) * in_d, sc, sd);
        std::vector<BlockQ5_0> q(size_t(out_d) * (in_d / QK5_0));
        for (uint32_t r = 0; r < out_d; ++r) quantize_row_q5_0(f.data() + size_t(r) * in_d, q.data() + size_t(r) * (in_d / QK5_0), in_d);
        b.add_tensor(nm, TensorType::Q5_0, {in_d, out_d}, q.data(), q.size() * sizeof(BlockQ5_0));
    };
    auto add_q5_1_mat = [](GGUFBuilder& b, const std::string& nm, uint32_t out_d, uint32_t in_d, float sc, int sd) {
        auto f = make_det_floats(size_t(out_d) * in_d, sc, sd);
        std::vector<BlockQ5_1> q(size_t(out_d) * (in_d / QK5_1));
        for (uint32_t r = 0; r < out_d; ++r) quantize_row_q5_1(f.data() + size_t(r) * in_d, q.data() + size_t(r) * (in_d / QK5_1), in_d);
        b.add_tensor(nm, TensorType::Q5_1, {in_d, out_d}, q.data(), q.size() * sizeof(BlockQ5_1));
    };
    auto add_bf16_mat = [](GGUFBuilder& b, const std::string& nm, uint32_t out_d, uint32_t in_d, float sc, int sd) {
        auto f = make_det_floats(size_t(out_d) * in_d, sc, sd);
        std::vector<uint16_t> w(f.size());
        for (size_t i = 0; i < f.size(); ++i) { uint32_t u; std::memcpy(&u, &f[i], 4); w[i] = static_cast<uint16_t>(u >> 16); }
        b.add_tensor(nm, TensorType::BF16, {in_d, out_d}, w.data(), w.size() * sizeof(uint16_t));
    };
    auto add_f32_mat = [](GGUFBuilder& b, const std::string& nm, const std::vector<uint64_t>& dims, float sc, int sd) {
        size_t n = 1; for (auto d : dims) n *= size_t(d);
        auto f = make_det_floats(n, sc, sd);
        b.add_tensor(nm, TensorType::F32, dims, f.data(), f.size() * sizeof(float));
    };
    auto add_f32_const = [](GGUFBuilder& b, const std::string& nm, const std::vector<uint64_t>& dims, float v) {
        size_t n = 1; for (auto d : dims) n *= size_t(d);
        std::vector<float> f(n, v);
        b.add_tensor(nm, TensorType::F32, dims, f.data(), f.size() * sizeof(float));
    };

    // 40B-2a: qwen35moe Vulkan unified graph vs CPU_REF
    {
        const std::string p = get_tmp_path("pocketrt_s40_vk_moe.gguf");
        GGUFBuilder b;
        auto vocab = make_vocab_s40();
        const uint32_t h = 64, hd = 64, nh = 2, nkv = 1, n_exp = 6, top_k = 2, e_ffn = 64, s_ffn = 64;
        const uint32_t Sk = 32, Sv = 32, Hk = 2, Hv = 4, Kc = 4, conv_ch = 2 * Hk * Sk + Hv * Sv, v_dim = Hv * Sv;
        b.add_string("general.architecture", "qwen35moe");
        b.add_string("tokenizer.ggml.model", "spm");
        b.add_string_array("tokenizer.ggml.tokens", vocab);
        b.add_u32("qwen35moe.embedding_length", h);
        b.add_u32("qwen35moe.block_count", 2);
        b.add_u32("qwen35moe.attention.head_count", nh);
        b.add_u32("qwen35moe.attention.head_count_kv", nkv);
        b.add_u32("qwen35moe.attention.key_length", hd);
        b.add_f32("qwen35moe.attention.layer_norm_rms_epsilon", 1e-6f);
        b.add_f32("qwen35moe.rope.freq_base", 10000.0f);
        b.add_bool_array("qwen35moe.attention.recurrent_layers", {true, false});
        b.add_u32("qwen35moe.ssm.conv_kernel", Kc);
        b.add_u32("qwen35moe.ssm.state_size", Sk);
        b.add_u32("qwen35moe.ssm.group_count", Hk);
        b.add_u32("qwen35moe.ssm.time_step_rank", Hv);
        b.add_u32("qwen35moe.ssm.inner_size", v_dim);
        b.add_u32("qwen35moe.expert_count", n_exp);
        b.add_u32("qwen35moe.expert_used_count", top_k);
        b.add_u32("qwen35moe.expert_feed_forward_length", e_ffn);
        b.add_u32("qwen35moe.expert_shared_feed_forward_length", s_ffn);
        add_q4_0_mat(b, "token_embd.weight", uint32_t(vocab.size()), h, 0.12f, 4101);
        add_f32_const(b, "output_norm.weight", {h}, 1.0f);
        add_q5_1_mat(b, "output.weight", uint32_t(vocab.size()), h, 0.08f, 4102);
        for (uint32_t l = 0; l < 2; ++l) {
            const std::string pre = "blk." + std::to_string(l) + ".";
            add_f32_const(b, pre + "attn_norm.weight", {h}, 1.0f);
            add_f32_const(b, pre + "post_attention_norm.weight", {h}, 1.0f);
            if (l == 0) {
                add_q4_0_mat(b, pre + "attn_qkv.weight", conv_ch, h, 0.06f, 4110);
                add_q4_0_mat(b, pre + "attn_gate.weight", v_dim, h, 0.06f, 4111);
                add_f32_mat(b, pre + "ssm_beta.weight", {h, Hv}, 0.06f, 4112);
                add_f32_mat(b, pre + "ssm_alpha.weight", {h, Hv}, 0.06f, 4113);
                add_f32_const(b, pre + "ssm_a", {Hv}, -0.3f);
                add_f32_const(b, pre + "ssm_dt.bias", {Hv}, 0.08f);
                add_f32_mat(b, pre + "ssm_conv1d.weight", {Kc, conv_ch}, 0.2f, 4114);
                add_f32_const(b, pre + "ssm_norm.weight", {Sv}, 1.0f);
                add_q4_0_mat(b, pre + "ssm_out.weight", h, v_dim, 0.06f, 4115);
            } else {
                add_q4_0_mat(b, pre + "attn_q.weight", 2u * nh * hd, h, 0.06f, 4120);
                add_q4_0_mat(b, pre + "attn_k.weight", nkv * hd, h, 0.06f, 4121);
                add_q4_0_mat(b, pre + "attn_v.weight", nkv * hd, h, 0.06f, 4122);
                add_f32_const(b, pre + "attn_q_norm.weight", {hd}, 1.0f);
                add_f32_const(b, pre + "attn_k_norm.weight", {hd}, 1.0f);
                add_q4_0_mat(b, pre + "attn_output.weight", h, nh * hd, 0.06f, 4123);
            }
            add_f32_mat(b, pre + "ffn_gate_inp.weight", {h, n_exp}, 0.22f, 4130 + int(l) * 10);
            auto fg = make_det_floats(size_t(n_exp) * e_ffn * h, 0.06f, 4131 + int(l) * 10);
            auto fu = make_det_floats(size_t(n_exp) * e_ffn * h, 0.06f, 4132 + int(l) * 10);
            auto fd = make_det_floats(size_t(n_exp) * h * e_ffn, 0.06f, 4133 + int(l) * 10);
            std::vector<BlockQ4_1> qg(size_t(n_exp) * e_ffn * (h / QK4_1));
            std::vector<BlockQ5_0> qu(size_t(n_exp) * e_ffn * (h / QK5_0));
            std::vector<BlockQ5_1> qd(size_t(n_exp) * h * (e_ffn / QK5_1));
            for (size_t r = 0; r < size_t(n_exp) * e_ffn; ++r) {
                quantize_row_q4_1(fg.data() + r * h, qg.data() + r * (h / QK4_1), h);
                quantize_row_q5_0(fu.data() + r * h, qu.data() + r * (h / QK5_0), h);
            }
            for (size_t r = 0; r < size_t(n_exp) * h; ++r) {
                quantize_row_q5_1(fd.data() + r * e_ffn, qd.data() + r * (e_ffn / QK5_1), e_ffn);
            }
            b.add_tensor(pre + "ffn_gate_exps.weight", TensorType::Q4_1, {h, e_ffn, n_exp}, qg.data(), qg.size() * sizeof(BlockQ4_1));
            b.add_tensor(pre + "ffn_up_exps.weight",   TensorType::Q5_0, {h, e_ffn, n_exp}, qu.data(), qu.size() * sizeof(BlockQ5_0));
            b.add_tensor(pre + "ffn_down_exps.weight", TensorType::Q5_1, {e_ffn, h, n_exp}, qd.data(), qd.size() * sizeof(BlockQ5_1));
            add_f32_mat(b, pre + "ffn_gate_inp_shexp.weight", {h}, 0.1f, 4134 + int(l) * 10);
            add_q4_0_mat(b, pre + "ffn_gate_shexp.weight", s_ffn, h, 0.05f, 4135 + int(l) * 10);
            add_q4_0_mat(b, pre + "ffn_up_shexp.weight",   s_ffn, h, 0.05f, 4136 + int(l) * 10);
            add_q4_0_mat(b, pre + "ffn_down_shexp.weight", h, s_ffn, 0.05f, 4137 + int(l) * 10);
        }
        CHECK(b.write_to_file(p, 16384), "s40 write qwen35moe gguf");

        auto run_gen = [&](prt_backend_type_t bt, uint64_t* allocs) -> std::string {
            prt_engine_config_t cfg = prt_default_engine_config();
            cfg.backend = bt;
            cfg.max_context_tokens = 128;
            prt_engine_t* e = nullptr;
            prt_session_t* s = nullptr;
            CHECK(prt_engine_create(p.c_str(), &cfg, &e) == PRT_OK, "s40 moe eng create");
            CHECK(prt_session_create(e, &s) == PRT_OK, "s40 moe sess create");
            DecodeAllocationTracker::reset_violations();
            prt_generation_options_t o = prt_default_generation_options();
            o.max_new_tokens = 10; o.temperature = 0.0f; o.enable_speculative_decode = false;
            char buf[256] = {0};
            prt_perf_metrics_t pm {};
            CHECK(prt_session_generate(s, "Hello World ABC", nullptr, &o, nullptr, nullptr, buf, sizeof(buf), nullptr, &pm) == PRT_OK,
                  "s40 moe gen");
            if (allocs) *allocs = DecodeAllocationTracker::violation_count();
            prt_session_destroy(s); prt_engine_destroy(e);
            return std::string(buf);
        };
        uint64_t vk_allocs = 999;
        const std::string sr = run_gen(PRT_BACKEND_CPU_REF, nullptr);
        const std::string sv = run_gen(PRT_BACKEND_VULKAN, &vk_allocs);
        CHECK(!sr.empty() && sr == sv && vk_allocs == 0,
              "s40 Vulkan MoE mismatch: ref=[%s] vk=[%s] alloc=%llu",
              sr.c_str(), sv.c_str(), static_cast<unsigned long long>(vk_allocs));
        std::printf("  PASS Vulkan qwen35moe Unified Graph (Q4_1/Q5_0/Q5_1 + shexp) | Ref==Vulkan | Allocs=0\n");
        ::unlink(p.c_str());
    }

    // 40B-2b: qwen4exp Vulkan unified graph (HC=4, PLE F16 conv1d, GDN sigmoid, QSA kpool=4 sparse across >16 tok)
    {
        const std::string p = get_tmp_path("pocketrt_s40_vk_qwen4.gguf");
        GGUFBuilder b;
        auto vocab = make_vocab_s40();
        const uint32_t h = 64, hc = 4, hc_dim = hc * h, hc_lr = 32;
        const uint32_t hd = 64, nh = 2, nkv = 1, Sk = 32, Sv = 32, Hk = 2, Hv = 4, Kc = 4;
        const uint32_t conv_ch = 2 * Hk * Sk + Hv * Sv, v_dim = Hv * Sv;
        const uint32_t n_exp = 6, top_k = 2, e_ffn = 64, s_ffn = 64;
        const uint32_t ple_ng = 3, ple_hpg = 2, ple_nh = 4, ple_hd = 32, ple_dim = ple_nh * ple_hd, ple_k = 4;
        b.add_string("general.architecture", "qwen4exp");
        b.add_string("tokenizer.ggml.model", "spm");
        b.add_string("tokenizer.ggml.pre", "qwen4");
        b.add_string_array("tokenizer.ggml.tokens", vocab);
        b.add_u32("qwen4exp.embedding_length", h);
        b.add_u32("qwen4exp.block_count", 2);
        b.add_u32("qwen4exp.attention.head_count", nh);
        b.add_u32("qwen4exp.attention.head_count_kv", nkv);
        b.add_u32("qwen4exp.attention.key_length", hd);
        b.add_u32("qwen4exp.rope.dimension_count", 32);
        b.add_u32("qwen4exp.attention.indexer.head_count", 2);
        b.add_u32("qwen4exp.attention.indexer.key_length", 32);
        b.add_u32("qwen4exp.attention.indexer.top_k", 8);   // kpool=4 -> n_top_pool=2 (sparse triggers at 12+ tok!)
        b.add_u32("qwen4exp.attention.indexer.kpool", 4);
        b.add_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
        b.add_f32("qwen4exp.rope.freq_base", 10000000.0f);
        b.add_bool_array("qwen4exp.attention.recurrent_layers", {false, true});
        b.add_u32("qwen4exp.ssm.conv_kernel", Kc);
        b.add_u32("qwen4exp.ssm.state_size", Sk);
        b.add_u32("qwen4exp.ssm.group_count", Hk);
        b.add_u32("qwen4exp.ssm.time_step_rank", Hv);
        b.add_u32("qwen4exp.ssm.inner_size", v_dim);
        b.add_u32("qwen4exp.hyper_connection.count", hc);
        b.add_u32("qwen4exp.hyper_connection.low_rank", hc_lr);
        b.add_u32("qwen4exp.expert_count", n_exp);
        b.add_u32("qwen4exp.expert_used_count", top_k);
        b.add_u32("qwen4exp.expert_feed_forward_length", e_ffn);
        b.add_u32("qwen4exp.expert_shared_feed_forward_length", s_ffn);
        b.add_i32_array("qwen4exp.ple.layers", {1});
        b.add_u32("qwen4exp.ple.ngram_size", ple_ng);
        b.add_u32("qwen4exp.ple.heads_per_ngram", ple_hpg);
        b.add_u32("qwen4exp.ple.conv_kernel", ple_k);
        b.add_u32("qwen4exp.ple.eos_token_id", 0);
        b.add_u32("qwen4exp.ple.image_token_id", 0);
        b.add_u32("qwen4exp.embedding_length_per_layer_input", ple_hd);
        b.add_u64_array("qwen4exp.ple.layer_multipliers", {1315423911ULL, 2654435761ULL, 2246822519ULL});
        b.add_i32_array("qwen4exp.ple.head_offsets", {0, 17, 36, 59});
        b.add_i32_array("qwen4exp.ple.head_vocab_sizes", {17, 19, 23, 29});
        add_q4_0_mat(b, "token_embd.weight", uint32_t(vocab.size()), h, 0.12f, 4201);
        add_q4_0_mat(b, "per_layer_token_embd.weight", 88, ple_hd, 0.10f, 4202);
        add_f32_const(b, "per_layer_token_embd.scale", {1}, 0.85f);
        add_f32_const(b, "output_hc_norm.weight", {h, hc}, 1.0f);
        add_bf16_mat(b, "output_hc_down.weight", hc_lr, hc_dim, 0.05f, 4203);
        add_bf16_mat(b, "output_hc_up.weight", hc_dim, hc_lr, 0.05f, 4204);
        add_q4_0_mat(b, "output.weight", uint32_t(vocab.size()), h, 0.08f, 4205);
        for (uint32_t l = 0; l < 2; ++l) {
            const std::string pre = "blk." + std::to_string(l) + ".";
            add_f32_const(b, pre + "hc_attn_norm.weight", {h, hc}, 1.0f);
            add_q4_1_mat(b, pre + "hc_attn_down_inject.weight", hc_lr + hc, hc_dim, 0.05f, 4210 + int(l) * 30);
            add_q4_0_mat(b, pre + "hc_attn_up.weight", hc_dim, hc_lr, 0.05f, 4211 + int(l) * 30);
            add_f32_const(b, pre + "hc_ffn_norm.weight", {h, hc}, 1.0f);
            add_bf16_mat(b, pre + "hc_ffn_down.weight", hc_lr, hc_dim, 0.05f, 4212 + int(l) * 30);
            add_f32_mat(b, pre + "hc_ffn_inject.weight", {hc_dim, hc}, 0.05f, 4213 + int(l) * 30);
            add_q4_0_mat(b, pre + "hc_ffn_up.weight", hc_dim, hc_lr, 0.05f, 4214 + int(l) * 30);
            if (l == 0) {
                add_q4_0_mat(b, pre + "attn_q.weight", 2u * nh * hd, h, 0.06f, 4220);
                add_q4_0_mat(b, pre + "attn_k.weight", nkv * hd, h, 0.06f, 4221);
                add_q4_0_mat(b, pre + "attn_v.weight", nkv * hd, h, 0.06f, 4222);
                add_f32_const(b, pre + "attn_q_norm.weight", {hd}, 1.0f);
                add_f32_const(b, pre + "attn_k_norm.weight", {hd}, 1.0f);
                add_q4_0_mat(b, pre + "attn_output.weight", h, nh * hd, 0.06f, 4223);
                add_bf16_mat(b, pre + "indexer.q_proj.weight", 2u * 32u, h, 0.08f, 4224);
                add_bf16_mat(b, pre + "indexer.k_proj.weight", 32u, h, 0.08f, 4225);
                add_f32_const(b, pre + "indexer.q_norm.weight", {32}, 1.0f);
                add_f32_const(b, pre + "indexer.k_norm.weight", {32}, 1.0f);
            } else {
                add_q4_0_mat(b, pre + "ple_key.weight", hc_dim, ple_dim, 0.06f, 4250);
                add_q4_0_mat(b, pre + "ple_value.weight", h, ple_dim, 0.06f, 4251);
                add_f32_const(b, pre + "ple_norm_key.weight", {h, hc}, 1.0f);
                add_f32_const(b, pre + "ple_norm_query.weight", {h, hc}, 1.0f);
                add_f32_const(b, pre + "ple_norm_conv.weight", {h, hc}, 1.0f);
                auto fcw = make_det_floats(size_t(hc_dim) * ple_k, 0.25f, 4252);
                std::vector<uint16_t> hcw(fcw.size());
                for (size_t i = 0; i < fcw.size(); ++i) hcw[i] = fp32_to_fp16(fcw[i]);
                b.add_tensor(pre + "ple_conv1d.weight", TensorType::F16, {ple_k, hc_dim}, hcw.data(), hcw.size() * sizeof(uint16_t));
                add_q4_0_mat(b, pre + "attn_qkv_gate.weight", conv_ch + v_dim, h, 0.06f, 4255);
                add_f32_mat(b, pre + "ssm_beta_alpha.weight", {h, 2u * Hv}, 0.05f, 4256);
                add_f32_const(b, pre + "ssm_a", {Hv}, -0.3f);
                add_f32_const(b, pre + "ssm_dt.bias", {Hv}, 0.08f);
                add_f32_mat(b, pre + "ssm_conv1d.weight", {Kc, conv_ch}, 0.22f, 4257);
                add_f32_const(b, pre + "ssm_norm.weight", {Sv}, 1.0f);
                add_q4_0_mat(b, pre + "ssm_out.weight", h, v_dim, 0.06f, 4258);
            }
            add_f32_mat(b, pre + "ffn_gate_inp.weight", {h, n_exp}, 0.22f, 4260 + int(l) * 10);
            auto fg = make_det_floats(size_t(n_exp) * e_ffn * h, 0.06f, 4261 + int(l) * 10);
            auto fu = make_det_floats(size_t(n_exp) * e_ffn * h, 0.06f, 4262 + int(l) * 10);
            auto fd = make_det_floats(size_t(n_exp) * h * e_ffn, 0.06f, 4263 + int(l) * 10);
            std::vector<BlockQ4_0> qg(size_t(n_exp) * e_ffn * (h / QK4_0)), qu(qg.size());
            std::vector<BlockQ4_1> qd(size_t(n_exp) * h * (e_ffn / QK4_1));
            for (size_t r = 0; r < size_t(n_exp) * e_ffn; ++r) {
                quantize_row_q4_0(fg.data() + r * h, qg.data() + r * (h / QK4_0), h);
                quantize_row_q4_0(fu.data() + r * h, qu.data() + r * (h / QK4_0), h);
            }
            for (size_t r = 0; r < size_t(n_exp) * h; ++r) quantize_row_q4_1(fd.data() + r * e_ffn, qd.data() + r * (e_ffn / QK4_1), e_ffn);
            b.add_tensor(pre + "ffn_gate_exps.weight", TensorType::Q4_0, {h, e_ffn, n_exp}, qg.data(), qg.size() * sizeof(BlockQ4_0));
            b.add_tensor(pre + "ffn_up_exps.weight",   TensorType::Q4_0, {h, e_ffn, n_exp}, qu.data(), qu.size() * sizeof(BlockQ4_0));
            b.add_tensor(pre + "ffn_down_exps.weight", TensorType::Q4_1, {e_ffn, h, n_exp}, qd.data(), qd.size() * sizeof(BlockQ4_1));
            add_f32_mat(b, pre + "ffn_gate_inp_shexp.weight", {h}, 0.1f, 4264 + int(l) * 10);
            add_q5_0_mat(b, pre + "ffn_gate_shexp.weight", s_ffn, h, 0.05f, 4265 + int(l) * 10);
            add_q5_0_mat(b, pre + "ffn_up_shexp.weight",   s_ffn, h, 0.05f, 4266 + int(l) * 10);
            add_q5_0_mat(b, pre + "ffn_down_shexp.weight", h, s_ffn, 0.05f, 4267 + int(l) * 10);
        }
        CHECK(b.write_to_file(p, 16384), "s40 write qwen4exp gguf");

        const uint32_t V_q4 = static_cast<uint32_t>(vocab.size());
        auto run_q4_logits = [&](prt_backend_type_t bt, std::vector<float>& out_pre, std::vector<float>& out_dec, uint64_t* allocs) {
            EngineImpl eng;
            prt_engine_config_t cfg = prt_default_engine_config();
            cfg.backend = bt;
            cfg.max_context_tokens = 128;
            cfg.kv_quant = PRT_KV_QUANT_Q8_0;
            CHECK(eng.init(p.c_str(), cfg) == PRT_OK, "s40 q4 eng init");
            const auto& hp = eng.hparams();
            const uint32_t kv_layers = hp.n_attn_layers ? hp.n_attn_layers : hp.n_layers;
            QuantizedKVCache kv;
            CHECK(kv.init(kv_layers, 128, nkv, hd, PRT_KV_QUANT_Q8_0), "s40 q4 kv init");
            CHECK(kv.init_qsa_indexer(kv_layers, 128, hp.indexer_head_size, hp.indexer_kpool), "s40 q4 qsa init");
            CHECK(kv.init_recurrent(hp.n_rec_layers, hp.ssm_conv_kernel - 1u, hp.ssm_conv_channels(),
                                    static_cast<size_t>(hp.ssm_n_v_heads) * hp.ssm_head_v_dim * hp.ssm_head_k_dim),
                  "s40 q4 rec init");
            const uint32_t ple_hist = (hp.ple_conv_kernel > 0u ? (hp.ple_conv_kernel - 1u) : 0u) * hp.ple_ngram_size;
            CHECK(kv.init_ple(ple_hist, hp.hc_mult * hp.hidden_dim, hp.ple_ngram_size), "s40 q4 ple init");
            StaticArena arena;
            CHECK(arena.init(eng.recommended_session_arena_bytes(32)), "s40 q4 arena init");
            // 13-token prefill + 4 decode steps => pos 16 crosses kpool=4 top-2-pool QSA sparsity threshold!
            const uint32_t pre_ids[13] = {3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16};
            std::vector<float> pre_emb(13u * h);
            eng.embed_tokens(pre_ids, 13u, pre_emb.data());
            out_pre.assign(V_q4, 0.0f);
            CHECK(eng.forward_llm_embeddings(pre_emb.data(), 13u, 0u, kv, arena, out_pre.data(),
                                             nullptr, nullptr, 0, nullptr, false, nullptr, nullptr, nullptr, pre_ids) == PRT_OK,
                  "s40 q4 prefill");
            out_dec.assign(V_q4, 0.0f);
            uint64_t a_tot = 0;
            for (uint32_t step = 0; step < 4u; ++step) {
                const uint32_t tid = 17u + step;
                std::vector<float> emb(h);
                eng.embed_tokens(&tid, 1u, emb.data());
                const uint64_t a0 = DecodeAllocationTracker::violation_count();
                {
                    DecodeNoMallocGuard g;
                    CHECK(eng.forward_llm_embeddings(emb.data(), 1u, 13u + step, kv, arena, out_dec.data(),
                                                     nullptr, nullptr, 0, nullptr, false, nullptr, nullptr, nullptr, &tid) == PRT_OK,
                          "s40 q4 decode");
                }
                a_tot += (DecodeAllocationTracker::violation_count() - a0);
            }
            if (allocs) *allocs = a_tot;
        };
        std::vector<float> r_pre, r_dec, v_pre, v_dec;
        uint64_t vk_allocs = 999;
        run_q4_logits(PRT_BACKEND_CPU_REF, r_pre, r_dec, nullptr);
        run_q4_logits(PRT_BACKEND_VULKAN,  v_pre, v_dec, &vk_allocs);
        const double cp = cosine_similarity(r_pre.data(), v_pre.data(), V_q4);
        const double cd = cosine_similarity(r_dec.data(), v_dec.data(), V_q4);
        CHECK(std::isfinite(cp) && std::isfinite(cd) && cp >= 0.999 && cd >= 0.999 && vk_allocs == 0,
              "s40 Vulkan Qwen4 mismatch: pre=%.6f dec=%.6f alloc=%llu",
              cp, cd, static_cast<unsigned long long>(vk_allocs));
        std::printf("  PASS Vulkan qwen4exp Unified Graph (HC=4, PLE-F16, GDN-Sig, QSA sparse) | pre=%.6f dec=%.6f | Allocs=0\n",
                    cp, cd);

        // Guardrail check: tiny gpu_budget_bytes MUST reject Vulkan graph upload cleanly without OOM
        LlmModelGraphDesc tiny_d {};
        tiny_d.n_layers = 1; tiny_d.hidden_dim = 64; tiny_d.ffn_dim = 64; tiny_d.vocab_size = 32;
        tiny_d.n_heads = 2; tiny_d.n_kv_heads = 1; tiny_d.head_dim = 64; tiny_d.is_moe = true;
        tiny_d.n_experts = 512; tiny_d.n_experts_used = 8; tiny_d.expert_ffn_dim = 512;
        CHECK(!vk_be->prepare_llm_graph(tiny_d, 128, 32, 1024ULL), "s40 oversized MoE MUST reject safely");
        ::unlink(p.c_str());
    }
#else
    std::printf("  PASS SPIR-V 58/58 static audit | SKIP Vulkan-Live (macOS host has no Vulkan ICD; verified on Linux Lavapipe CI)\n");
#endif
}
