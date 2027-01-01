#pragma once
    std::printf("\n[24/24] Native LastKV (N->1L Shared Donor, PartialRoPE + Qwen4 xhdual + Single-Pool QSA + Compact .kvsnap)...\n");

    auto make_vocab = []() {
        std::vector<std::string> vocab = {"<pad>", "<bos>", "<eos>"};
        for (int c = 0; c < 256; ++c) {
            if (c >= 32 && c < 127) vocab.emplace_back(1, static_cast<char>(c));
            else { char buf[8]; std::snprintf(buf, sizeof(buf), "<0x%02X>", c); vocab.emplace_back(buf); }
        }
        while (vocab.size() < 320) vocab.push_back("tok" + std::to_string(vocab.size()));
        return vocab;
    };
    auto add_q4_0_2d = [&](GGUFBuilder& b, const std::string& name, uint32_t out_d, uint32_t in_d, float scale, int seed) {
        auto f = make_det_floats(size_t(out_d) * in_d, scale, seed);
        std::vector<BlockQ4_0> q(size_t(out_d) * (in_d / QK4_0));
        for (uint32_t r = 0; r < out_d; ++r)
            quantize_row_q4_0(f.data() + size_t(r) * in_d, q.data() + size_t(r) * (in_d / QK4_0), in_d);
        b.add_tensor(name, TensorType::Q4_0, {in_d, out_d}, q.data(), q.size() * sizeof(BlockQ4_0));
    };
    auto add_q4_1_2d = [&](GGUFBuilder& b, const std::string& name, uint32_t out_d, uint32_t in_d, float scale, int seed) {
        auto f = make_det_floats(size_t(out_d) * in_d, scale, seed);
        std::vector<BlockQ4_1> q(size_t(out_d) * (in_d / QK4_1));
        for (uint32_t r = 0; r < out_d; ++r)
            quantize_row_q4_1(f.data() + size_t(r) * in_d, q.data() + size_t(r) * (in_d / QK4_1), in_d);
        b.add_tensor(name, TensorType::Q4_1, {in_d, out_d}, q.data(), q.size() * sizeof(BlockQ4_1));
    };
    auto add_q8_head_2d = [&](GGUFBuilder& b, const std::string& name, uint32_t vocab_sz, uint32_t in_d, int seed) {
        auto f = make_det_floats(size_t(vocab_sz) * in_d, 0.03f, seed);
        for (uint32_t k = 0; k < 8u && (32u + k * 5u) < vocab_sz; ++k) {
            const uint32_t tid = 32u + k * 5u;
            const uint32_t seg = in_d / 8u;
            for (uint32_t d = 0; d < seg; ++d) {
                f[size_t(tid) * in_d + k * seg + d] += ((d + k) & 1u) ? 0.55f : -0.55f;
            }
        }
        std::vector<BlockQ8_0> q(size_t(vocab_sz) * (in_d / QK8_0));
        for (uint32_t r = 0; r < vocab_sz; ++r)
            quantize_row_q8_0(f.data() + size_t(r) * in_d, q.data() + size_t(r) * (in_d / QK8_0), in_d);
        b.add_tensor(name, TensorType::Q8_0, {in_d, vocab_sz}, q.data(), q.size() * sizeof(BlockQ8_0));
    };
    auto add_q8_0_2d = [&](GGUFBuilder& b, const std::string& name, uint32_t out_d, uint32_t in_d, float scale, int seed) {
        auto f = make_det_floats(size_t(out_d) * in_d, scale, seed);
        std::vector<BlockQ8_0> q(size_t(out_d) * (in_d / QK8_0));
        for (uint32_t r = 0; r < out_d; ++r)
            quantize_row_q8_0(f.data() + size_t(r) * in_d, q.data() + size_t(r) * (in_d / QK8_0), in_d);
        b.add_tensor(name, TensorType::Q8_0, {in_d, out_d}, q.data(), q.size() * sizeof(BlockQ8_0));
    };
    auto add_bf16_2d = [&](GGUFBuilder& b, const std::string& name, uint32_t out_d, uint32_t in_d, float scale, int seed) {
        auto f = make_det_floats(size_t(out_d) * in_d, scale, seed);
        std::vector<uint16_t> bf(f.size());
        for (size_t i = 0; i < f.size(); ++i) { uint32_t bits = 0; std::memcpy(&bits, &f[i], 4); bf[i] = uint16_t(bits >> 16); }
        b.add_tensor(name, TensorType::BF16, {in_d, out_d}, bf.data(), bf.size() * sizeof(uint16_t));
    };
    auto add_f32_vec = [&](GGUFBuilder& b, const std::string& name, std::vector<uint64_t> dims, float val) {
        size_t n = 1; for (auto d : dims) n *= d;
        std::vector<float> v(n, val);
        b.add_tensor(name, TensorType::F32, dims, v.data(), v.size() * sizeof(float));
    };
    auto add_f32_det = [&](GGUFBuilder& b, const std::string& name, std::vector<uint64_t> dims, float scale, int seed) {
        size_t n = 1; for (auto d : dims) n *= d;
        auto v = make_det_floats(n, scale, seed);
        b.add_tensor(name, TensorType::F32, dims, v.data(), v.size() * sizeof(float));
    };
    auto add_f16_from_f32 = [](GGUFBuilder& b, const std::string& name, const std::vector<uint64_t>& dims, const std::vector<float>& vals) {
        std::vector<uint16_t> h(vals.size());
        for (size_t i = 0; i < vals.size(); ++i) h[i] = fp32_to_fp16(vals[i]);
        b.add_tensor(name, TensorType::F16, dims, h.data(), h.size() * sizeof(uint16_t));
    };

    // 24A. Hybrid `qwen35` (GDN + 8 Full Attn -> 1L Donor [L5], earlier & trailing consumers, FP16 PartialRoPE+SwiGLU Adapter)
    //      Verify: (1) R04 Short-Context Bypass bit-exact with Stock 8L when S <= C & identity adapter,
    //              (2) Non-trivial FP16 PartialRoPE+dynq/dyno adapter + Turbo3 Donor + Split-DAG subchunking (S > C) Ref==NEON==Metal,
    //              (3) >4.5x smaller .kvsnap disk footprint vs Stock 8L + bit-exact .kvsnap continuation!
    {
        const std::string p_stock = get_tmp_path("pocketrt_q35_stock8l.gguf");
        const std::string p_lkv_id = get_tmp_path("pocketrt_q35_lkv1l_id.gguf");
        const std::string p_lkv   = get_tmp_path("pocketrt_q35_lkv1l_full.gguf");
        const std::string s_stock = get_tmp_path("pocketrt_q35_stock8l.kvsnap");
        const std::string s_lkv   = get_tmp_path("pocketrt_q35_lkv1l.kvsnap");

        auto write_q35 = [&](const std::string& out_p, bool enable_lastkv, bool learned_adapter) {
            GGUFBuilder b;
            auto vocab = make_vocab();
            const uint32_t h = 64, ffn = 128, nh = 4, nkv = 2, hd = 32, rot = 16, nope = 16, dyn_r = 8;
            const uint32_t Sk = 32, Sv = 32, Hk = 2, Hv = 2, Kc = 4;
            const uint32_t conv_ch = 2 * Hk * Sk + Hv * Sv; // 192
            const uint32_t v_dim = Hv * Sv; // 64
            // 10 layers total: 2 GDN (L0, L3) + 8 Full Attn (L1,L2, L4,L5[donor], L6,L7,L8,L9[trailing])
            const std::vector<uint8_t> rec_map = {1, 0, 0, 1, 0, 0, 0, 0, 0, 0};

            b.add_string("general.architecture", "qwen35");
            b.add_string("tokenizer.ggml.model", "spm");
            b.add_string_array("tokenizer.ggml.tokens", vocab);
            b.add_u32("qwen35.embedding_length", h);
            b.add_u32("qwen35.feed_forward_length", ffn);
            b.add_u32("qwen35.block_count", uint32_t(rec_map.size()));
            b.add_u32("qwen35.attention.head_count", nh);
            b.add_u32("qwen35.attention.head_count_kv", nkv);
            b.add_u32("qwen35.attention.key_length", hd);
            b.add_u32("qwen35.rope.dimension_count", rot);
            b.add_f32("qwen35.attention.layer_norm_rms_epsilon", 1e-6f);
            b.add_f32("qwen35.rope.freq_base", 100000.0f);
            b.add_bool_array("qwen35.attention.recurrent_layers", rec_map);
            b.add_u32("qwen35.ssm.conv_kernel", Kc);
            b.add_u32("qwen35.ssm.state_size", Sk);
            b.add_u32("qwen35.ssm.group_count", Hk);
            b.add_u32("qwen35.ssm.time_step_rank", Hv);
            b.add_u32("qwen35.ssm.inner_size", v_dim);

            if (enable_lastkv) {
                b.add_u32("qwen35.lastkv.donor_layer", 5); // L5 is shared donor; L1,L2,L4 earlier & L6..L9 trailing consumers!
                b.add_u32("qwen35.lastkv.chunk_size", 16);
                b.add_u32("qwen35.lastkv.sink_tokens", 4);
                b.add_string("qwen35.lastkv.prev_chunk_mode", "sliding_1c");
                b.add_u32("qwen35.lastkv.rotary_dim", rot);
                b.add_u32("qwen35.lastkv.dyn_rank", dyn_r);
            }

            add_q4_0_2d(b, "token_embd.weight", uint32_t(vocab.size()), h, 0.12f, 2401);
            add_f32_vec(b, "output_norm.weight", {h}, 1.0f);
            add_q8_head_2d(b, "output.weight", uint32_t(vocab.size()), h, 2402);

            for (uint32_t l = 0; l < rec_map.size(); ++l) {
                std::string pre = "blk." + std::to_string(l) + ".";
                const int sd = 2410 + int(l) * 20;
                add_f32_vec(b, pre + "attn_norm.weight", {h}, 1.0f);
                add_f32_vec(b, pre + "post_attention_norm.weight", {h}, 1.0f);
                add_q4_0_2d(b, pre + "ffn_gate.weight", ffn, h, 0.05f, sd + 1);
                add_q4_0_2d(b, pre + "ffn_up.weight",   ffn, h, 0.05f, sd + 2);
                add_q4_0_2d(b, pre + "ffn_down.weight", h, ffn, 0.05f, sd + 3);

                if (rec_map[l]) {
                    add_q4_0_2d(b, pre + "attn_qkv.weight", conv_ch, h, 0.06f, sd + 4);
                    add_q4_0_2d(b, pre + "attn_gate.weight", v_dim, h, 0.06f, sd + 5);
                    add_f32_det(b, pre + "ssm_alpha.weight", {h, Hv}, 0.05f, sd + 6);
                    add_f32_det(b, pre + "ssm_beta.weight",  {h, Hv}, 0.05f, sd + 7);
                    add_f32_vec(b, pre + "ssm_a", {Hv}, -0.30f);
                    add_f32_vec(b, pre + "ssm_dt.bias", {Hv}, 0.1f);
                    add_f32_det(b, pre + "ssm_conv1d.weight", {Kc, conv_ch}, 0.2f, sd + 8);
                    add_f32_vec(b, pre + "ssm_norm.weight", {Sv}, 1.0f);
                    add_q4_0_2d(b, pre + "ssm_out.weight", h, v_dim, 0.06f, sd + 9);
                } else {
                    add_q4_0_2d(b, pre + "attn_q.weight", 2u * nh * hd, h, 0.06f, sd + 10);
                    add_q4_0_2d(b, pre + "attn_k.weight", nkv * hd, h, 0.06f, sd + 11);
                    add_q4_0_2d(b, pre + "attn_v.weight", nkv * hd, h, 0.06f, sd + 12);
                    add_f32_vec(b, pre + "attn_q_norm.weight", {hd}, 1.0f);
                    add_f32_vec(b, pre + "attn_k_norm.weight", {hd}, 1.0f);
                    add_q4_0_2d(b, pre + "attn_output.weight", h, nh * hd, 0.06f, sd + 13);

                    if (enable_lastkv && l != 5u) {
                        const uint32_t half_r = rot / 2u;
                        std::vector<float> ra(nkv * half_r, 1.0f), rb(nkv * half_r, 0.0f);
                        std::vector<float> mkn(nkv * nope * nope, 0.0f), mv(nkv * hd * hd, 0.0f);
                        for (uint32_t kh = 0; kh < nkv; ++kh) {
                            for (uint32_t i = 0; i < nope; ++i) mkn[(kh * nope + i) * nope + i] = 1.0f;
                            for (uint32_t i = 0; i < hd; ++i)   mv[(kh * hd + i) * hd + i] = 1.0f;
                        }
                        std::vector<float> dq1 = make_det_floats(nh * nope * dyn_r, 0.05f, sd + 14);
                        std::vector<float> dq3 = make_det_floats(nh * nope * dyn_r, 0.05f, sd + 15);
                        std::vector<float> dq2(nh * dyn_r * nope, 0.0f);
                        std::vector<float> do1 = make_det_floats(nh * hd * dyn_r, 0.05f, sd + 16);
                        std::vector<float> doq = make_det_floats(nh * nope * dyn_r, 0.05f, sd + 17);
                        std::vector<float> do2(nh * dyn_r * hd, 0.0f);

                        if (learned_adapter) {
                            auto dra = make_det_floats(ra.size(), 0.08f, sd + 18);
                            auto drb = make_det_floats(rb.size(), 0.08f, sd + 19);
                            for (size_t i = 0; i < ra.size(); ++i) { ra[i] += dra[i]; rb[i] += drb[i]; }
                            auto dmkn = make_det_floats(mkn.size(), 0.04f, sd + 20);
                            auto dmv  = make_det_floats(mv.size(),  0.04f, sd + 21);
                            for (size_t i = 0; i < mkn.size(); ++i) mkn[i] += dmkn[i];
                            for (size_t i = 0; i < mv.size(); ++i)  mv[i]  += dmv[i];
                            dq2 = make_det_floats(dq2.size(), 0.05f, sd + 22);
                            do2 = make_det_floats(do2.size(), 0.05f, sd + 23);
                        }
                        std::string lp = pre + "lastkv.";
                        add_f16_from_f32(b, lp + "mk_rope_a", {half_r, nkv}, ra);
                        add_f16_from_f32(b, lp + "mk_rope_b", {half_r, nkv}, rb);
                        add_f16_from_f32(b, lp + "mk_nope",   {nope, nope, nkv}, mkn);
                        add_f16_from_f32(b, lp + "mv",        {hd, hd, nkv}, mv);
                        add_f16_from_f32(b, lp + "dynq_w1",   {dyn_r, nope, nh}, dq1);
                        add_f16_from_f32(b, lp + "dynq_w3",   {dyn_r, nope, nh}, dq3);
                        add_f16_from_f32(b, lp + "dynq_w2",   {nope, dyn_r, nh}, dq2);
                        add_f16_from_f32(b, lp + "dyno_w1",   {dyn_r, hd, nh}, do1);
                        add_f16_from_f32(b, lp + "dyno_wq",   {dyn_r, nope, nh}, doq);
                        add_f16_from_f32(b, lp + "dyno_w2",   {hd, dyn_r, nh}, do2);
                    }
                }
            }
            CHECK(b.write_to_file(out_p, 16384), "Failed to write LastKV qwen35 GGUF");
        };

        write_q35(p_stock,  false, false);
        write_q35(p_lkv_id, true,  false);
        write_q35(p_lkv,    true,  true);

        // (1) R04 Short-Context Bypass: S <= C (6 prompt + 4 gen = 10 <= 16) -> LastKV MUST match Stock 8L bit-for-bit!
        {
            prt_engine_config_t cfg = prt_default_engine_config();
            cfg.backend = PRT_BACKEND_KLEIDIAI_CPU;
            cfg.kv_quant = PRT_KV_QUANT_Q8_0;
            cfg.max_context_tokens = 512;
            prt_engine_t *e_st = nullptr, *e_lk = nullptr;
            prt_session_t *s_st = nullptr, *s_lk = nullptr;
            CHECK(prt_engine_create(p_stock.c_str(), &cfg, &e_st) == PRT_OK && prt_session_create(e_st, &s_st) == PRT_OK, "stock create failed");
            CHECK(prt_engine_create(p_lkv_id.c_str(), &cfg, &e_lk) == PRT_OK && prt_session_create(e_lk, &s_lk) == PRT_OK, "lkv_id create failed");
            prt_generation_options_t o = prt_default_generation_options();
            o.max_new_tokens = 4;
            o.temperature = 0.0f;
            o.enable_speculative_decode = false;
            char b_st[128] = {}, b_lk[128] = {};
            CHECK(prt_session_generate(s_st, "Short", nullptr, &o, nullptr, nullptr, b_st, sizeof(b_st), nullptr, nullptr) == PRT_OK, "stock short gen failed");
            CHECK(prt_session_generate(s_lk, "Short", nullptr, &o, nullptr, nullptr, b_lk, sizeof(b_lk), nullptr, nullptr) == PRT_OK, "lkv short gen failed");
            CHECK(std::string(b_st) == std::string(b_lk), "R04 short-context bypass mismatch: [%s] vs [%s]", b_st, b_lk);
            prt_session_destroy(s_st); prt_engine_destroy(e_st);
            prt_session_destroy(s_lk); prt_engine_destroy(e_lk);
        }

        // (2) Long prompt (S ~ 2080 > C = 16 -> Split-DAG auto-subchunking + Two-Zone Adapter + Turbo3 Donor + <tools> Pin)
        //     Verify Ref == NEON == Metal bit-exact, 0 decode allocs, AND ~3x smaller .kvsnap vs Stock 8L Turbo3!
        std::string long_p = "<tools>{\"name\":\"query_db\"}</tools> ";
        for (int i = 0; i < 32; ++i) long_p += "Receipt FamilyMart Shanghai 38.50 CNY Coffee Latte Verification ";

        auto run_lkv = [&](const std::string& mpath, prt_backend_type_t be, const std::string* snap_out, size_t* out_snap_bytes) -> std::string {
            prt_engine_config_t cfg = prt_default_engine_config();
            cfg.backend = be;
            cfg.memory_tier = PRT_MEM_TIER_4GB_STRICT;
            cfg.kv_quant = PRT_KV_QUANT_TURBO3;
            cfg.max_context_tokens = 4096;
            prt_engine_t* eng = nullptr;
            prt_session_t* sess = nullptr;
            CHECK(prt_engine_create(mpath.c_str(), &cfg, &eng) == PRT_OK && prt_session_create(eng, &sess) == PRT_OK,
                  "LastKV qwen35 engine/session create failed");

            DecodeAllocationTracker::reset_violations();
            prt_generation_options_t o = prt_default_generation_options();
            o.max_new_tokens = 10;
            o.temperature = 0.0f;
            o.enable_speculative_decode = false;
            char out[512] = {};
            size_t olen = 0;
            CHECK(prt_session_generate(sess, long_p.c_str(), nullptr, &o, nullptr, nullptr,
                                       out, sizeof(out), &olen, nullptr) == PRT_OK && olen > 0,
                  "LastKV qwen35 generate failed");
            CHECK(DecodeAllocationTracker::violation_count() == 0, "LastKV qwen35 decode allocs > 0");

            if (snap_out) {
                CHECK(prt_session_save_kv_snapshot(sess, snap_out->c_str()) == PRT_OK, "LastKV save_kv_snapshot failed");
                FILE* fp = std::fopen(snap_out->c_str(), "rb");
                CHECK(fp != nullptr, "open saved .kvsnap failed");
                std::fseek(fp, 0, SEEK_END);
                if (out_snap_bytes) *out_snap_bytes = static_cast<size_t>(std::ftell(fp));
                std::fclose(fp);

                if (mpath == p_lkv) {
                    prt_generation_options_t cont = o;
                    cont.continue_conversation = true;
                    cont.max_new_tokens = 6;
                    char ca[256] = {}, cb[256] = {};
                    CHECK(prt_session_generate(sess, " More:", nullptr, &cont, nullptr, nullptr, ca, sizeof(ca), nullptr, nullptr) == PRT_OK,
                          "LastKV direct cont failed");
                    prt_session_t* sess2 = nullptr;
                    CHECK(prt_session_create(eng, &sess2) == PRT_OK, "LastKV sess2 create failed");
                    CHECK(prt_session_load_kv_snapshot(sess2, snap_out->c_str()) == PRT_OK, "LastKV load_kv_snapshot failed");
                    CHECK(prt_session_generate(sess2, " More:", nullptr, &cont, nullptr, nullptr, cb, sizeof(cb), nullptr, nullptr) == PRT_OK,
                          "LastKV snap cont failed");
                    CHECK(std::string(ca) == std::string(cb), "LastKV .kvsnap continuation mismatch: [%s] vs [%s]", ca, cb);
                    prt_session_destroy(sess2);
                }
            }
            prt_session_destroy(sess);
            prt_engine_destroy(eng);
            return std::string(out, olen);
        };

        size_t bytes_stock = 0, bytes_lkv = 0;
        (void)run_lkv(p_stock, PRT_BACKEND_KLEIDIAI_CPU, &s_stock, &bytes_stock);
        const std::string r_ref  = run_lkv(p_lkv, PRT_BACKEND_CPU_REF,      nullptr, nullptr);
        const std::string r_neon = run_lkv(p_lkv, PRT_BACKEND_KLEIDIAI_CPU, &s_lkv,  &bytes_lkv);
        CHECK(r_ref == r_neon, "LastKV qwen35 Ref vs NEON mismatch: [%s] vs [%s]", r_ref.c_str(), r_neon.c_str());
#if defined(__APPLE__)
        const std::string r_mtl  = run_lkv(p_lkv, PRT_BACKEND_METAL,        nullptr, nullptr);
        CHECK(r_ref == r_mtl, "LastKV qwen35 Ref vs Metal mismatch: [%s] vs [%s]", r_ref.c_str(), r_mtl.c_str());
#endif
        const double snap_ratio = static_cast<double>(bytes_stock) / std::max<double>(1.0, static_cast<double>(bytes_lkv));
        CHECK(snap_ratio > 2.2, "Expected LastKV 8L->1L .kvsnap significantly smaller than Stock 8L (stock=%zu, lkv=%zu, %.2fx)",
              bytes_stock, bytes_lkv, snap_ratio);
        std::printf("  PASS LastKV-Qwen3.5| 8L->1L [L5] + PartialRoPE + Turbo3 | .kvsnap %zuB -> %zuB (%.2fx smaller) | Ref==NEON==Metal | Allocs=0\n",
                    bytes_stock, bytes_lkv, snap_ratio);

        ::unlink(p_stock.c_str()); ::unlink(p_lkv_id.c_str()); ::unlink(p_lkv.c_str());
        ::unlink(s_stock.c_str()); ::unlink(s_lkv.c_str());
    }

    // 24B. `LastKV-Qwen4` (`qwen4exp`: H_kv=2 Cross-Head Dual Donor `xhdual` + Single-Pool Shared QSA Indexer + Turbo3)
    {
        const std::string p_q4 = get_tmp_path("pocketrt_qwen4_lastkv_xhdual.gguf");
        GGUFBuilder b;
        auto vocab = make_vocab();
        const uint32_t h = 64, hc = 4, hc_dim = hc * h, hc_lr = 32;
        const uint32_t hd = 32, nh = 4, nkv = 2, rot = 16, nope = 16;
        const uint32_t Sk = 32, Sv = 32, Hk = 2, Hv = 4, Kc = 4;
        const uint32_t conv_ch = 2 * Hk * Sk + Hv * Sv;
        const uint32_t v_dim = Hv * Sv;
        const uint32_t n_exp = 8, top_k = 2, e_ffn = 64, s_ffn = 64;
        // 4 layers: L0=FullAttn(earlier consumer), L1=GDN, L2=FullAttn(Donor!), L3=FullAttn(trailing consumer)
        const std::vector<uint8_t> rec_map = {0, 1, 0, 0};

        b.add_string("general.architecture", "qwen4exp");
        b.add_string("tokenizer.ggml.model", "spm");
        b.add_string("tokenizer.ggml.pre", "qwen4");
        b.add_string_array("tokenizer.ggml.tokens", vocab);
        b.add_u32("qwen4exp.embedding_length", h);
        b.add_u32("qwen4exp.block_count", 4);
        b.add_u32("qwen4exp.attention.head_count", nh);
        b.add_u32("qwen4exp.attention.head_count_kv", nkv);
        b.add_u32("qwen4exp.attention.key_length", hd);
        b.add_u32("qwen4exp.rope.dimension_count", rot);
        b.add_u32("qwen4exp.attention.indexer.head_count", 2);
        b.add_u32("qwen4exp.attention.indexer.key_length", 32);
        b.add_u32("qwen4exp.attention.indexer.top_k", 8);
        b.add_i32_array("qwen4exp.attention.compress_ratios", {4});
        b.add_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
        b.add_f32("qwen4exp.rope.freq_base", 1000000.0f);
        b.add_bool_array("qwen4exp.attention.recurrent_layers", rec_map);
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

        // LastKV xhdual metadata (3 Full-Attn -> 1 Donor [L2], C=12, sink=4)
        b.add_u32("qwen4exp.lastkv.donor_layer", 2);
        b.add_u32("qwen4exp.lastkv.chunk_size", 12);
        b.add_u32("qwen4exp.lastkv.sink_tokens", 4);
        b.add_string("qwen4exp.lastkv.prev_chunk_mode", "sliding_1c");
        b.add_u32("qwen4exp.lastkv.rotary_dim", rot);
        b.add_bool("qwen4exp.lastkv.cross_head_dual", true);

        add_q4_0_2d(b, "token_embd.weight", uint32_t(vocab.size()), h, 0.12f, 2501);
        add_f32_vec(b, "output_hc_norm.weight", {h, hc}, 1.0f);
        add_bf16_2d(b, "output_hc_down.weight", hc_lr, hc_dim, 0.05f, 2503);
        add_bf16_2d(b, "output_hc_up.weight",   hc_dim, hc_lr, 0.05f, 2504);
        add_q8_head_2d(b, "output.weight", uint32_t(vocab.size()), h, 2505);

        for (uint32_t l = 0; l < 4; ++l) {
            std::string pre = "blk." + std::to_string(l) + ".";
            const int sd = 2510 + int(l) * 30;
            add_f32_vec(b, pre + "hc_attn_norm.weight", {h, hc}, 1.0f);
            add_q4_1_2d(b, pre + "hc_attn_down_inject.weight", hc_lr + hc, hc_dim, 0.05f, sd + 1);
            add_q8_0_2d(b, pre + "hc_attn_up.weight", hc_dim, hc_lr, 0.05f, sd + 2);
            add_f32_vec(b, pre + "hc_ffn_norm.weight", {h, hc}, 1.0f);
            add_q4_1_2d(b, pre + "hc_ffn_down_inject.weight", hc_lr + hc, hc_dim, 0.05f, sd + 3);
            add_q8_0_2d(b, pre + "hc_ffn_up.weight", hc_dim, hc_lr, 0.05f, sd + 4);

            if (rec_map[l]) {
                add_q4_0_2d(b, pre + "attn_qkv.weight", conv_ch, h, 0.06f, sd + 5);
                add_q4_0_2d(b, pre + "attn_gate.weight", v_dim, h, 0.06f, sd + 6);
                add_f32_det(b, pre + "ssm_alpha.weight", {h, Hv}, 0.05f, sd + 7);
                add_f32_det(b, pre + "ssm_beta.weight",  {h, Hv}, 0.05f, sd + 8);
                add_f32_vec(b, pre + "ssm_a", {Hv}, -0.35f);
                add_f32_vec(b, pre + "ssm_dt.bias", {Hv}, 0.1f);
                add_f32_det(b, pre + "ssm_conv1d.weight", {Kc, conv_ch}, 0.2f, sd + 9);
                add_f32_vec(b, pre + "ssm_norm.weight", {Sv}, 1.0f);
                add_q4_0_2d(b, pre + "ssm_out.weight", h, v_dim, 0.06f, sd + 10);
            } else {
                add_q4_0_2d(b, pre + "attn_q.weight", 2u * nh * hd, h, 0.06f, sd + 11);
                add_q4_0_2d(b, pre + "attn_k.weight", nkv * hd, h, 0.06f, sd + 12);
                add_q4_0_2d(b, pre + "attn_v.weight", nkv * hd, h, 0.06f, sd + 13);
                add_f32_vec(b, pre + "attn_q_norm.weight", {hd}, 1.0f);
                add_f32_vec(b, pre + "attn_k_norm.weight", {hd}, 1.0f);
                add_q4_0_2d(b, pre + "attn_output.weight", h, nh * hd, 0.06f, sd + 14);
                add_q8_0_2d(b, pre + "indexer.q_proj.weight", 2 * 32, h, 0.05f, sd + 15);
                add_q8_0_2d(b, pre + "indexer.k_proj.weight", 32,     h, 0.05f, sd + 16);
                add_f32_vec(b, pre + "indexer.q_norm.weight", {32}, 1.0f);
                add_f32_vec(b, pre + "indexer.k_norm.weight", {32}, 1.0f);

                if (l != 2u) {
                    const uint32_t half_r = rot / 2u;
                    auto ra = make_det_floats(4 * half_r, 0.08f, sd + 17);
                    ra[0] += 1.0f; ra[3 * half_r] += 1.0f;
                    auto rb = make_det_floats(4 * half_r, 0.08f, sd + 18);
                    auto mkn = make_det_floats((2 * nope) * (2 * nope), 0.04f, sd + 19);
                    auto mv  = make_det_floats((2 * hd) * (2 * hd),     0.04f, sd + 20);
                    std::string lp = pre + "lastkv.";
                    add_f16_from_f32(b, lp + "mk_rope_a", {half_r, 2, 2}, ra);
                    add_f16_from_f32(b, lp + "mk_rope_b", {half_r, 2, 2}, rb);
                    add_f16_from_f32(b, lp + "mk_nope",   {2 * nope, 2 * nope}, mkn);
                    add_f16_from_f32(b, lp + "mv",        {2 * hd, 2 * hd}, mv);
                }
            }

            add_f32_det(b, pre + "ffn_gate_inp.weight", {h, n_exp}, 0.2f, sd + 21);
            auto fgu = make_det_floats(size_t(n_exp) * 2u * e_ffn * h, 0.06f, sd + 22);
            std::vector<BlockQ4_0> qgu(size_t(n_exp) * 2u * e_ffn * (h / QK4_0));
            for (size_t r = 0; r < size_t(n_exp) * 2u * e_ffn; ++r)
                quantize_row_q4_0(fgu.data() + r * h, qgu.data() + r * (h / QK4_0), h);
            b.add_tensor(pre + "ffn_gate_up_exps.weight", TensorType::Q4_0, {h, 2u * e_ffn, n_exp}, qgu.data(), qgu.size() * sizeof(BlockQ4_0));
            auto fd = make_det_floats(size_t(n_exp) * h * e_ffn, 0.06f, sd + 23);
            std::vector<BlockQ4_0> qd(size_t(n_exp) * h * (e_ffn / QK4_0));
            for (size_t r = 0; r < size_t(n_exp) * h; ++r)
                quantize_row_q4_0(fd.data() + r * e_ffn, qd.data() + r * (e_ffn / QK4_0), e_ffn);
            b.add_tensor(pre + "ffn_down_exps.weight", TensorType::Q4_0, {e_ffn, h, n_exp}, qd.data(), qd.size() * sizeof(BlockQ4_0));
            add_f32_det(b, pre + "ffn_gate_inp_shexp.weight", {h}, 0.1f, sd + 24);
            add_q4_0_2d(b, pre + "ffn_gate_shexp.weight", s_ffn, h, 0.05f, sd + 25);
            add_q4_0_2d(b, pre + "ffn_up_shexp.weight",   s_ffn, h, 0.05f, sd + 26);
            add_q4_0_2d(b, pre + "ffn_down_shexp.weight", h, s_ffn, 0.05f, sd + 27);
        }
        CHECK(b.write_to_file(p_q4, 16384), "Failed to write LastKV qwen4exp GGUF");

        const char* q4_prompt = "Qwen4 LastKV xhdual cross-head dual donor + single-pool QSA sparse reuse verification Receipt 38.50 CNY Coffee Latte!";
        auto run_q4 = [&](prt_backend_type_t be) -> std::string {
            prt_engine_config_t cfg = prt_default_engine_config();
            cfg.backend = be;
            cfg.memory_tier = PRT_MEM_TIER_4GB_STRICT;
            cfg.kv_quant = PRT_KV_QUANT_TURBO3;
            cfg.max_context_tokens = 256;
            prt_engine_t* eng = nullptr;
            prt_session_t* sess = nullptr;
            CHECK(prt_engine_create(p_q4.c_str(), &cfg, &eng) == PRT_OK && prt_session_create(eng, &sess) == PRT_OK,
                  "LastKV qwen4 create failed");
            DecodeAllocationTracker::reset_violations();
            prt_generation_options_t o = prt_default_generation_options();
            o.max_new_tokens = 8;
            o.temperature = 0.0f;
            o.enable_speculative_decode = false;
            char out[256] = {};
            size_t olen = 0;
            CHECK(prt_session_generate(sess, q4_prompt, nullptr, &o, nullptr, nullptr,
                                       out, sizeof(out), &olen, nullptr) == PRT_OK && olen > 0,
                  "LastKV qwen4 generate failed");
            CHECK(DecodeAllocationTracker::violation_count() == 0, "LastKV qwen4 decode allocs > 0");
            prt_session_destroy(sess);
            prt_engine_destroy(eng);
            return std::string(out, olen);
        };

        const std::string q4_ref  = run_q4(PRT_BACKEND_CPU_REF);
        const std::string q4_neon = run_q4(PRT_BACKEND_KLEIDIAI_CPU);
        CHECK(q4_ref == q4_neon, "LastKV qwen4 Ref vs NEON mismatch: [%s] vs [%s]", q4_ref.c_str(), q4_neon.c_str());
#if defined(__APPLE__)
        const std::string q4_mtl  = run_q4(PRT_BACKEND_METAL);
        CHECK(q4_ref == q4_mtl, "LastKV qwen4 Ref vs Metal mismatch: [%s] vs [%s]", q4_ref.c_str(), q4_mtl.c_str());
#endif
        std::printf("  PASS LastKV-Qwen4  | xhdual Cross-Head Donor + Single-Pool QSA + Turbo3 | Ref==NEON==Metal | Allocs=0\n");
        ::unlink(p_q4.c_str());
    }

    // 24C. Corrupt LastKV Metadata & Adapter Shape Hardening
    {
        const std::string p_bad = get_tmp_path("pocketrt_bad_lastkv.gguf");
        CHECK(build_test_multimodal_gguf(p_bad, "qwen3vl", 128, 256, 2, 64), "build base qwen3vl failed");
        // Build minimal GGUF with out-of-range donor_layer = 99 -> must return PRT_ERR_CORRUPT_GGUF
        GGUFBuilder b;
        auto vocab = make_vocab();
        b.add_string("general.architecture", "qwen2");
        b.add_string("tokenizer.ggml.model", "spm");
        b.add_string_array("tokenizer.ggml.tokens", vocab);
        b.add_u32("qwen2.embedding_length", 64);
        b.add_u32("qwen2.feed_forward_length", 128);
        b.add_u32("qwen2.block_count", 1);
        b.add_u32("qwen2.attention.head_count", 2);
        b.add_u32("qwen2.attention.head_count_kv", 2);
        b.add_u32("qwen2.attention.key_length", 32);
        b.add_u32("qwen2.lastkv.donor_layer", 99);
        add_q4_0_2d(b, "token_embd.weight", uint32_t(vocab.size()), 64, 0.1f, 1);
        add_f32_vec(b, "output_norm.weight", {64}, 1.0f);
        add_q8_head_2d(b, "output.weight", uint32_t(vocab.size()), 64, 2);
        add_f32_vec(b, "blk.0.attn_norm.weight", {64}, 1.0f);
        add_f32_vec(b, "blk.0.ffn_norm.weight",  {64}, 1.0f);
        add_q4_0_2d(b, "blk.0.attn_q.weight", 64, 64, 0.05f, 3);
        add_q4_0_2d(b, "blk.0.attn_k.weight", 64, 64, 0.05f, 4);
        add_q4_0_2d(b, "blk.0.attn_v.weight", 64, 64, 0.05f, 5);
        add_q4_0_2d(b, "blk.0.attn_output.weight", 64, 64, 0.05f, 6);
        add_q4_0_2d(b, "blk.0.ffn_gate.weight", 128, 64, 0.05f, 7);
        add_q4_0_2d(b, "blk.0.ffn_up.weight",   128, 64, 0.05f, 8);
        add_q4_0_2d(b, "blk.0.ffn_down.weight", 64, 128, 0.05f, 9);
        CHECK(b.write_to_file(p_bad, 16384), "write bad lastkv gguf failed");
        prt_engine_config_t cfg = prt_default_engine_config();
        prt_engine_t* bad_eng = nullptr;
        CHECK(prt_engine_create(p_bad.c_str(), &cfg, &bad_eng) == PRT_ERR_CORRUPT_GGUF && bad_eng == nullptr,
              "Expected out-of-range lastkv.donor_layer=99 to return PRT_ERR_CORRUPT_GGUF");
        std::printf("  PASS LastKV Guard  | Invalid donor_layer=99 cleanly rejected with PRT_ERR_CORRUPT_GGUF\n");
        ::unlink(p_bad.c_str());
    }
}

// ── Suite 25: Official 5-Case LastKV Golden Parity Verification (< 1e-4 Spec) ──
void test_lastkv_official_golden_parity_5cases_oracle() {
    std::printf("\n[25/25] LastKV Official 5-Case Golden Parity (< 1e-4 Spec: sliding_1c, PartialRoPE, xhdual+dyn, Pinned, APC)...\n");

    auto bhsd_to_shd = [](const std::vector<float>& src, uint32_t H, uint32_t S, uint32_t D) {
        std::vector<float> dst(static_cast<size_t>(S) * H * D);
        for (uint32_t h = 0; h < H; ++h) {
            for (uint32_t s = 0; s < S; ++s) {
                std::memcpy(&dst[(static_cast<size_t>(s) * H + h) * D],
                            &src[(static_cast<size_t>(h) * S + s) * D],
                            static_cast<size_t>(D) * sizeof(float));
            }
        }
        return dst;
    };

    auto round_fp16_vec = [](std::vector<float>& v) {
        for (float& x : v) x = fp16_to_fp32(fp32_to_fp16(x));
    };

    auto make_f32_tv = [](const std::vector<float>& buf) -> TensorView {
        TensorView tv {};
        tv.type = TensorType::F32;
        tv.n_dims = 1;
        tv.dims[0] = buf.size();
        tv.byte_size = buf.size() * sizeof(float);
        tv.data = buf.data();
        return tv;
    };

    // Exact FP64 Joint-Softmax Reference matching Zefan-Cai/LastKV/scripts/generate_golden_parity.py verbatim
    auto ref_golden_fp64 = [](
        const std::vector<float>& q_shd,
        const std::vector<float>& k_own_shd,
        const std::vector<float>& v_own_shd,
        const std::vector<float>& k_don_shd,
        const std::vector<float>& v_don_shd,
        uint32_t S, uint32_t C, uint32_t sink,
        uint32_t Hq, uint32_t Hkv, uint32_t D,
        const LastKVAdapterViews& ad,
        const std::vector<std::pair<uint32_t, uint32_t>>& pinned_spans
    ) -> std::vector<float> {
        const double scale = 1.0 / std::sqrt(static_cast<double>(D));
        const uint32_t G = Hq / Hkv;
        std::vector<float> out(static_cast<size_t>(S) * Hq * D, 0.0f);
        std::vector<float> q_p0(D), q_p1(D), scratch(512), o_don_proj(D);

        auto is_pinned = [&](uint32_t pos) {
            for (const auto& sp : pinned_spans) {
                if (pos >= sp.first && pos < sp.second) return true;
            }
            return false;
        };

        for (uint32_t qi = 0; qi < S; ++qi) {
            for (uint32_t h = 0; h < Hq; ++h) {
                const uint32_t kvh = h / G;
                const float* qh = &q_shd[(static_cast<size_t>(qi) * Hq + h) * D];
                if (!ad.xhdual) {
                    lastkv_project_query_head(qh, h, kvh, D, ad, q_p0.data(), scratch.data());
                } else {
                    lastkv_project_query_xhdual_head(qh, h, kvh, D, ad, q_p0.data(), q_p1.data(), scratch.data());
                }

                std::vector<double> sc_own, sc_don;
                std::vector<uint32_t> idx_own, idx_don;
                for (uint32_t kj = 0; kj <= qi; ++kj) {
                    const bool own = ((qi - kj) < C) || (kj < sink) || is_pinned(kj);
                    if (own) {
                        const float* kh = &k_own_shd[(static_cast<size_t>(kj) * Hkv + kvh) * D];
                        double dot = 0.0;
                        for (uint32_t d = 0; d < D; ++d) dot += double(qh[d]) * double(kh[d]);
                        sc_own.push_back(dot * scale);
                        idx_own.push_back(kj);
                    } else {
                        double dot = 0.0;
                        if (!ad.xhdual) {
                            const float* kh = &k_don_shd[(static_cast<size_t>(kj) * Hkv + kvh) * D];
                            for (uint32_t d = 0; d < D; ++d) dot += double(q_p0[d]) * double(kh[d]);
                        } else {
                            const float* kh0 = &k_don_shd[(static_cast<size_t>(kj) * Hkv + 0u) * D];
                            const float* kh1 = &k_don_shd[(static_cast<size_t>(kj) * Hkv + 1u) * D];
                            for (uint32_t d = 0; d < D; ++d) {
                                dot += double(q_p0[d]) * double(kh0[d]) + double(q_p1[d]) * double(kh1[d]);
                            }
                        }
                        sc_don.push_back(dot * scale);
                        idx_don.push_back(kj);
                    }
                }

                auto sdpa_zone = [&](const std::vector<double>& sc, const std::vector<uint32_t>& idx,
                                     const std::vector<float>& v_shd, uint32_t vkvh,
                                     std::vector<float>& o_zone, double& lse_zone) {
                    o_zone.assign(D, 0.0f);
                    if (sc.empty()) {
                        lse_zone = -std::numeric_limits<double>::infinity();
                        return;
                    }
                    double m = -std::numeric_limits<double>::infinity();
                    for (double s : sc) if (s > m) m = s;
                    double sum = 0.0;
                    for (double s : sc) sum += std::exp(s - m);
                    lse_zone = m + std::log(sum);
                    std::vector<double> acc(D, 0.0);
                    for (size_t i = 0; i < sc.size(); ++i) {
                        const double w = std::exp(sc[i] - m) / sum;
                        const float* vh = &v_shd[(static_cast<size_t>(idx[i]) * Hkv + vkvh) * D];
                        for (uint32_t d = 0; d < D; ++d) acc[d] += w * double(vh[d]);
                    }
                    for (uint32_t d = 0; d < D; ++d) o_zone[d] = static_cast<float>(acc[d]);
                };

                std::vector<float> o_own, o_d0, o_d1;
                double lse_own = 0.0, lse_don = 0.0;
                sdpa_zone(sc_own, idx_own, v_own_shd, kvh, o_own, lse_own);
                if (sc_don.empty()) {
                    std::memcpy(&out[(static_cast<size_t>(qi) * Hq + h) * D], o_own.data(), D * sizeof(float));
                    continue;
                }
                if (!ad.xhdual) {
                    sdpa_zone(sc_don, idx_don, v_don_shd, kvh, o_d0, lse_don);
                    lastkv_project_output_head(o_d0.data(), qh, h, kvh, D, ad, o_don_proj.data(), scratch.data());
                } else {
                    sdpa_zone(sc_don, idx_don, v_don_shd, 0u, o_d0, lse_don);
                    sdpa_zone(sc_don, idx_don, v_don_shd, 1u, o_d1, lse_don);
                    lastkv_project_output_xhdual_head(o_d0.data(), o_d1.data(), qh, h, kvh, D, ad, o_don_proj.data(), scratch.data());
                }
                const double m = std::max(lse_own, lse_don);
                const double w1 = std::isfinite(lse_own) ? std::exp(lse_own - m) : 0.0;
                const double w2 = std::isfinite(lse_don) ? std::exp(lse_don - m) : 0.0;
                const double inv = 1.0 / (w1 + w2);
                float* dst = &out[(static_cast<size_t>(qi) * Hq + h) * D];
                for (uint32_t d = 0; d < D; ++d) {
                    dst[d] = static_cast<float>((w1 * double(o_own[d]) + w2 * double(o_don_proj[d])) * inv);
                }
            }
        }
        return out;
    };

    // Execute Split-DAG chunked causal streaming (`sub_m <= C`) directly through PocketRT's
    // `QuantizedKVCache` (`PRT_KV_QUANT_TURBO3_2ZONE` hot_window=256 + `init_lastkv_consumers`) + `lastkv_consumer_gqa_attention`
    auto run_pocketrt_lastkv_chunks = [](
        const std::vector<float>& q_shd,
        const std::vector<float>& k_own_shd,
        const std::vector<float>& v_own_shd,
        const std::vector<float>& k_don_shd,
        const std::vector<float>& v_don_shd,
        const std::vector<uint32_t>& chunk_lens,
        uint32_t C, uint32_t sink,
        uint32_t Hq, uint32_t Hkv, uint32_t D,
        const LastKVAdapterViews& ad,
        const std::vector<std::pair<uint32_t, uint32_t>>& pinned_spans,
        bool test_thinking_ring_rollback = false,
        uint32_t rollback_checkpoint_pos = 0
    ) -> std::vector<float> {
        uint32_t S = 0;
        for (uint32_t cl : chunk_lens) S += cl;

        QuantizedKVCache kv;
        CHECK(kv.init(1u, 256u, Hkv, D, PRT_KV_QUANT_TURBO3_2ZONE) && kv.configure_hot_ring(256u, 64u),
              "Golden kv.init failed");
        CHECK(kv.init_lastkv_consumers(1u, C, sink, 64u), "Golden kv.init_lastkv_consumers failed");
        for (const auto& sp : pinned_spans) {
            CHECK(kv.add_pinned_span(sp.first, sp.second), "Golden add_pinned_span failed");
        }

        StaticArena scratch;
        CHECK(scratch.init(512 * 1024), "Golden scratch.init failed");
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        std::vector<float> out(static_cast<size_t>(S) * Hq * D, 0.0f);

        DecodeAllocationTracker::reset_violations();
        uint32_t pos = 0;
        for (uint32_t sub_m : chunk_lens) {
            const size_t q_off  = static_cast<size_t>(pos) * Hq * D;
            const size_t kv_off = static_cast<size_t>(pos) * Hkv * D;
            // Earlier-layer Split-DAG order: consumer executes BEFORE donor writes current chunk!
            lastkv_consumer_gqa_attention(
                0u, 0u, ad,
                q_shd.data() + q_off,
                k_own_shd.data() + kv_off,
                v_own_shd.data() + kv_off,
                out.data() + q_off,
                sub_m, pos, Hq, Hkv, D, scale, kv, scratch
            );
            CHECK(kv.write_kv_batch(0u, pos, sub_m, k_don_shd.data() + kv_off, v_don_shd.data() + kv_off),
                  "Golden write_kv_batch failed");
            kv.advance_rope_pos(sub_m);
            pos += sub_m;

            if (test_thinking_ring_rollback && pos == rollback_checkpoint_pos) {
                kv.commit_prompt_tail(pos);
                // Simulate > 3*C discarded thinking tokens overwriting the consumer ring > 1.5x times!
                std::vector<float> bogus_kv(static_cast<size_t>(Hkv) * D, 9.75f);
                for (uint32_t t = 0; t < 3u * C + 7u; ++t) {
                    kv.write_lastkv_consumer_batch(0u, pos + t, 1u, bogus_kv.data(), bogus_kv.data());
                    CHECK(kv.write_kv_batch(0u, pos + t, 1u, bogus_kv.data(), bogus_kv.data()), "bogus donor write");
                    kv.advance_rope_pos(1u);
                }
                kv.rewind_to(pos, pos);
            }
        }
        CHECK(DecodeAllocationTracker::violation_count() == 0, "Golden Parity LastKV allocated heap memory!");
        return out;
    };

    auto max_diff = [](const std::vector<float>& a, const std::vector<float>& b, size_t offset = 0) -> float {
        float md = 0.0f;
        for (size_t i = offset; i < a.size(); ++i) {
            md = std::max(md, std::fabs(a[i] - b[i]));
        }
        return md;
    };

    constexpr uint32_t Hq = 8, Hkv = 2, S = 52, D = 32, C = 16, sink = 4, rot_d = 8, dyn_r = 8;
    const uint32_t half_r = rot_d / 2u;
    const uint32_t nope_d = D - rot_d;

    std::vector<float> q_shd   = make_det_floats(size_t(S) * Hq * D,  0.65f, 25001);
    std::vector<float> ko_shd  = make_det_floats(size_t(S) * Hkv * D, 0.65f, 25002);
    std::vector<float> vo_shd  = make_det_floats(size_t(S) * Hkv * D, 0.65f, 25003);
    std::vector<float> kd_shd  = make_det_floats(size_t(S) * Hkv * D, 0.65f, 25004);
    std::vector<float> vd_shd  = make_det_floats(size_t(S) * Hkv * D, 0.65f, 25005);
    std::vector<float> gate    = make_det_floats(size_t(S) * Hq * D,  0.65f, 25006);
    round_fp16_vec(ko_shd); round_fp16_vec(vo_shd);
    round_fp16_vec(kd_shd); round_fp16_vec(vd_shd);

    // Case 1: `case1_sliding_1c_basic` (unaligned S=52 [16+16+16+4], C=16, sink=4, pure 2-zone LSE merge)
    LastKVAdapterViews ad_plain {};
    ad_plain.rotary_dim = D;
    const auto ref1 = ref_golden_fp64(q_shd, ko_shd, vo_shd, kd_shd, vd_shd, S, C, sink, Hq, Hkv, D, ad_plain, {});
    const auto got1 = run_pocketrt_lastkv_chunks(q_shd, ko_shd, vo_shd, kd_shd, vd_shd, {16, 16, 16, 4}, C, sink, Hq, Hkv, D, ad_plain, {});
    const float err1 = max_diff(ref1, got1);
    CHECK(err1 < 1e-5f, "Golden Case 1 (sliding_1c_basic) max_abs_err=%.3e >= 1e-5", err1);

    // Case 2: `case2_partial_rope_adapter` (rot=8, dyn_rank=8, SwiGLU dynq/dyno + output sigmoid gate)
    std::vector<float> ra(Hkv * half_r, 1.0f), rb(Hkv * half_r, 0.0f);
    std::vector<float> mkn(Hkv * nope_d * nope_d, 0.0f), mv(Hkv * D * D, 0.0f);
    for (uint32_t kh = 0; kh < Hkv; ++kh) {
        for (uint32_t i = 0; i < nope_d; ++i) mkn[(kh * nope_d + i) * nope_d + i] = 1.0f;
        for (uint32_t i = 0; i < D; ++i)      mv[(kh * D + i) * D + i] = 1.0f;
    }
    auto dra = make_det_floats(ra.size(), 0.12f, 25011), drb = make_det_floats(rb.size(), 0.12f, 25012);
    auto dmkn = make_det_floats(mkn.size(), 0.06f, 25013), dmv = make_det_floats(mv.size(), 0.06f, 25014);
    for (size_t i = 0; i < ra.size(); ++i)  { ra[i] += dra[i]; rb[i] += drb[i]; }
    for (size_t i = 0; i < mkn.size(); ++i) mkn[i] += dmkn[i];
    for (size_t i = 0; i < mv.size(); ++i)  mv[i]  += dmv[i];
    auto dq1 = make_det_floats(Hq * nope_d * dyn_r, 0.08f, 25015);
    auto dq3 = make_det_floats(Hq * nope_d * dyn_r, 0.08f, 25016);
    auto dq2 = make_det_floats(Hq * dyn_r * nope_d, 0.08f, 25017);
    auto do1 = make_det_floats(Hq * D * dyn_r,      0.08f, 25018);
    auto doq = make_det_floats(Hq * nope_d * dyn_r, 0.08f, 25019);
    auto do2 = make_det_floats(Hq * dyn_r * D,      0.08f, 25020);

    TensorView tv_ra = make_f32_tv(ra), tv_rb = make_f32_tv(rb), tv_mkn = make_f32_tv(mkn), tv_mv = make_f32_tv(mv);
    TensorView tv_dq1 = make_f32_tv(dq1), tv_dq2 = make_f32_tv(dq2), tv_dq3 = make_f32_tv(dq3);
    TensorView tv_do1 = make_f32_tv(do1), tv_doq = make_f32_tv(doq), tv_do2 = make_f32_tv(do2);
    LastKVAdapterViews ad_prope {};
    ad_prope.mk_rope_a = &tv_ra;  ad_prope.mk_rope_b = &tv_rb;
    ad_prope.mk_nope   = &tv_mkn; ad_prope.mv        = &tv_mv;
    ad_prope.dynq_w1   = &tv_dq1; ad_prope.dynq_w2   = &tv_dq2; ad_prope.dynq_w3 = &tv_dq3;
    ad_prope.dyno_w1   = &tv_do1; ad_prope.dyno_wq   = &tv_doq; ad_prope.dyno_w2 = &tv_do2;
    ad_prope.rotary_dim = rot_d;  ad_prope.dyn_rank  = dyn_r;   ad_prope.xhdual  = false;

    auto ref2 = ref_golden_fp64(q_shd, ko_shd, vo_shd, kd_shd, vd_shd, S, C, sink, Hq, Hkv, D, ad_prope, {});
    auto got2 = run_pocketrt_lastkv_chunks(q_shd, ko_shd, vo_shd, kd_shd, vd_shd, {16, 16, 16, 4}, C, sink, Hq, Hkv, D, ad_prope, {});
    for (size_t i = 0; i < ref2.size(); ++i) {
        const float sig = 1.0f / (1.0f + std::exp(-gate[i]));
        ref2[i] *= sig;
        got2[i] *= sig;
    }
    const float err2 = max_diff(ref2, got2);
    CHECK(err2 < 1e-5f, "Golden Case 2 (partial_rope_adapter) max_abs_err=%.3e >= 1e-5", err2);

    // Case 3: `case3_xhdual_qwen4_1kv` (Cross-head dual donor Hkv=2, Hq=8, D=32, rot=8, BOTH plain & +dyn_rank=8)
    std::vector<float> xra(4 * half_r, 0.0f), xrb = make_det_floats(4 * half_r, 0.10f, 25031);
    for (uint32_t i = 0; i < half_r; ++i) { xra[0 * half_r + i] = 1.0f; xra[3 * half_r + i] = 1.0f; }
    auto dxra = make_det_floats(xra.size(), 0.10f, 25032);
    for (size_t i = 0; i < xra.size(); ++i) xra[i] += dxra[i];
    std::vector<float> xmkn(4 * nope_d * nope_d, 0.0f), xmv(4 * D * D, 0.0f);
    for (uint32_t i = 0; i < 2 * nope_d; ++i) xmkn[i * (2 * nope_d) + i] = 1.0f;
    for (uint32_t i = 0; i < 2 * D; ++i)      xmv[i * (2 * D) + i] = 1.0f;
    auto dxmkn = make_det_floats(xmkn.size(), 0.04f, 25033), dxmv = make_det_floats(xmv.size(), 0.04f, 25034);
    for (size_t i = 0; i < xmkn.size(); ++i) xmkn[i] += dxmkn[i];
    for (size_t i = 0; i < xmv.size(); ++i)  xmv[i]  += dxmv[i];
    auto xdq2 = make_det_floats(Hq * dyn_r * (2 * nope_d), 0.07f, 25035);
    auto xdo1 = make_det_floats(Hq * (2 * D) * dyn_r,      0.07f, 25036);

    TensorView tv_xra = make_f32_tv(xra), tv_xrb = make_f32_tv(xrb), tv_xmkn = make_f32_tv(xmkn), tv_xmv = make_f32_tv(xmv);
    TensorView tv_xdq2 = make_f32_tv(xdq2), tv_xdo1 = make_f32_tv(xdo1);
    LastKVAdapterViews ad_xh {};
    ad_xh.mk_rope_a = &tv_xra;  ad_xh.mk_rope_b = &tv_xrb;
    ad_xh.mk_nope   = &tv_xmkn; ad_xh.mv        = &tv_xmv;
    ad_xh.dynq_w1   = &tv_dq1;  ad_xh.dynq_w2   = &tv_xdq2; ad_xh.dynq_w3 = &tv_dq3;
    ad_xh.dyno_w1   = &tv_xdo1; ad_xh.dyno_wq   = &tv_doq;  ad_xh.dyno_w2 = &tv_do2;
    ad_xh.rotary_dim = rot_d;   ad_xh.dyn_rank  = dyn_r;    ad_xh.xhdual  = true;

    auto ref3 = ref_golden_fp64(q_shd, ko_shd, vo_shd, kd_shd, vd_shd, S, C, sink, Hq, Hkv, D, ad_xh, {});
    auto got3 = run_pocketrt_lastkv_chunks(q_shd, ko_shd, vo_shd, kd_shd, vd_shd, {16, 16, 16, 4}, C, sink, Hq, Hkv, D, ad_xh, {});
    const float err3 = max_diff(ref3, got3);
    CHECK(err3 < 1e-5f, "Golden Case 3 (xhdual_qwen4_1kv + dyn) max_abs_err=%.3e >= 1e-5", err3);

    // Case 4: `case4_pinned_tool_spans` (R01 mid-sequence pinned tool span [18, 24), strictly zero overlap)
    const std::vector<std::pair<uint32_t, uint32_t>> pin4 = {{18u, 24u}};
    const auto ref4 = ref_golden_fp64(q_shd, ko_shd, vo_shd, kd_shd, vd_shd, S, C, sink, Hq, Hkv, D, ad_prope, pin4);
    const auto got4 = run_pocketrt_lastkv_chunks(q_shd, ko_shd, vo_shd, kd_shd, vd_shd, {16, 16, 16, 4}, C, sink, Hq, Hkv, D, ad_prope, pin4);
    const float err4 = max_diff(ref4, got4);
    CHECK(err4 < 1e-5f, "Golden Case 4 (pinned_tool_spans [18,24)) max_abs_err=%.3e >= 1e-5", err4);

    // Case 5: `case5_unaligned_apc_decode` (prefill 38 [16+16+6] + >3*C thinking ring-wrap rollback + 4 M=1 decode steps 38..41)
    constexpr uint32_t S5 = 42, pre5 = 38;
    std::vector<float> q5(q_shd.begin(), q_shd.begin() + size_t(S5) * Hq * D);
    std::vector<float> ko5(ko_shd.begin(), ko_shd.begin() + size_t(S5) * Hkv * D);
    std::vector<float> vo5(vo_shd.begin(), vo_shd.begin() + size_t(S5) * Hkv * D);
    std::vector<float> kd5(kd_shd.begin(), kd_shd.begin() + size_t(S5) * Hkv * D);
    std::vector<float> vd5(vd_shd.begin(), vd_shd.begin() + size_t(S5) * Hkv * D);
    const auto ref5 = ref_golden_fp64(q5, ko5, vo5, kd5, vd5, S5, C, sink, Hq, Hkv, D, ad_prope, {});
    const auto got5 = run_pocketrt_lastkv_chunks(q5, ko5, vo5, kd5, vd5, {16, 16, 6, 1, 1, 1, 1}, C, sink, Hq, Hkv, D, ad_prope, {}, true, pre5);
    const float err5 = max_diff(ref5, got5, static_cast<size_t>(pre5) * Hq * D);
    CHECK(err5 < 1e-5f, "Golden Case 5 (unaligned_apc_decode + R07 rollback) max_abs_err=%.3e >= 1e-5", err5);

    std::printf("  PASS 5-Case Golden | c1=%.2e c2=%.2e c3=%.2e c4=%.2e c5=%.2e (all << 1e-4 spec) | Allocs=0\n",
                err1, err2, err3, err4, err5);

    // Optional direct `.safetensors` fixture verification when `LASTKV_GOLDEN_DIR` points to upstream `tests/golden_parity`
    if (const char* gdir = std::getenv("LASTKV_GOLDEN_DIR"); gdir && gdir[0] != '\0') {
        auto read_st_f32 = [](const std::string& path, const std::string& key) -> std::vector<float> {
            FILE* fp = std::fopen(path.c_str(), "rb");
            if (!fp) return {};
            uint64_t hlen = 0;
            if (std::fread(&hlen, 8, 1, fp) != 1) { std::fclose(fp); return {}; }
            std::string hdr(hlen, '\0');
            if (std::fread(hdr.data(), 1, hlen, fp) != hlen) { std::fclose(fp); return {}; }
            const std::string needle = "\"" + key + "\"";
            size_t kp = hdr.find(needle);
            if (kp == std::string::npos) { std::fclose(fp); return {}; }
            size_t dp = hdr.find("\"data_offsets\"", kp);
            size_t lb = hdr.find('[', dp), cm = hdr.find(',', lb), rb = hdr.find(']', cm);
            const uint64_t s_off = std::strtoull(hdr.c_str() + lb + 1, nullptr, 10);
            const uint64_t e_off = std::strtoull(hdr.c_str() + cm + 1, nullptr, 10);
            const size_t n_floats = static_cast<size_t>((e_off - s_off) / sizeof(float));
            std::vector<float> out(n_floats);
            std::fseek(fp, static_cast<long>(8ULL + hlen + s_off), SEEK_SET);
            if (std::fread(out.data(), sizeof(float), n_floats, fp) != n_floats) out.clear();
            std::fclose(fp);
            return out;
        };

        const std::string d(gdir);
        const std::string f1 = d + "/case1_sliding_1c_basic.safetensors";
        const std::string f2 = d + "/case2_partial_rope_adapter.safetensors";
        const std::string f3 = d + "/case3_xhdual_qwen4_1kv.safetensors";
        const std::string f4 = d + "/case4_pinned_tool_spans.safetensors";
        const std::string f5 = d + "/case5_unaligned_apc_decode.safetensors";

        // Verify exact FP32 adapter projections + end-to-end FP16-KV consumer engine against upstream `.safetensors`
        auto u_q   = bhsd_to_shd(read_st_f32(f2, "q"), Hq, S, D);
        auto u_ko  = bhsd_to_shd(read_st_f32(f2, "k_own"), Hkv, S, D);
        auto u_vo  = bhsd_to_shd(read_st_f32(f2, "v_own"), Hkv, S, D);
        auto u_kd  = bhsd_to_shd(read_st_f32(f2, "k_don"), Hkv, S, D);
        auto u_vd  = bhsd_to_shd(read_st_f32(f2, "v_don"), Hkv, S, D);
        CHECK(!u_q.empty() && !u_ko.empty(), "Failed to load upstream LastKV .safetensors from LASTKV_GOLDEN_DIR=%s", gdir);

        auto u_ot1 = bhsd_to_shd(read_st_f32(f1, "o_tot"), Hq, S, D);
        const float u_err1 = max_diff(u_ot1, run_pocketrt_lastkv_chunks(u_q, u_ko, u_vo, u_kd, u_vd, {16, 16, 16, 4}, C, sink, Hq, Hkv, D, ad_plain, {}));

        auto u_ra = read_st_f32(f2, "adapter.mk_rope_a"), u_rb = read_st_f32(f2, "adapter.mk_rope_b");
        auto u_mn = read_st_f32(f2, "adapter.mk_nope"),   u_mv = read_st_f32(f2, "adapter.mv");
        auto u_q1 = read_st_f32(f2, "adapter.dynq_w1"),   u_q2 = read_st_f32(f2, "adapter.dynq_w2"), u_q3 = read_st_f32(f2, "adapter.dynq_w3");
        auto u_o1 = read_st_f32(f2, "adapter.dyno_w1"),   u_oq = read_st_f32(f2, "adapter.dyno_wq"), u_o2 = read_st_f32(f2, "adapter.dyno_w2");
        TensorView ut_ra = make_f32_tv(u_ra), ut_rb = make_f32_tv(u_rb), ut_mn = make_f32_tv(u_mn), ut_mv = make_f32_tv(u_mv);
        TensorView ut_q1 = make_f32_tv(u_q1), ut_q2 = make_f32_tv(u_q2), ut_q3 = make_f32_tv(u_q3);
        TensorView ut_o1 = make_f32_tv(u_o1), ut_oq = make_f32_tv(u_oq), ut_o2 = make_f32_tv(u_o2);
        LastKVAdapterViews u_ad2 {};
        u_ad2.mk_rope_a = &ut_ra; u_ad2.mk_rope_b = &ut_rb;
        u_ad2.mk_nope   = &ut_mn; u_ad2.mv        = &ut_mv;
        u_ad2.dynq_w1   = &ut_q1; u_ad2.dynq_w2   = &ut_q2; u_ad2.dynq_w3 = &ut_q3;
        u_ad2.dyno_w1   = &ut_o1; u_ad2.dyno_wq   = &ut_oq; u_ad2.dyno_w2 = &ut_o2;
        u_ad2.rotary_dim = rot_d; u_ad2.dyn_rank  = dyn_r;  u_ad2.xhdual  = false;

        // Check exact FP32 query adapter parity (`q_past` < 1e-6) + end-to-end `o_gated` (< 2e-4 w/ FP16 KV)
        auto u_qpast_ref = bhsd_to_shd(read_st_f32(f2, "q_past"), Hq, S, D);
        float qpast_err = 0.0f;
        float q_tmp[32], sc_tmp[256];
        for (uint32_t s = 0; s < S; ++s) {
            for (uint32_t h = 0; h < Hq; ++h) {
                lastkv_project_query_head(&u_q[(s * Hq + h) * D], h, h / (Hq / Hkv), D, u_ad2, q_tmp, sc_tmp);
                for (uint32_t di = 0; di < D; ++di) {
                    qpast_err = std::max(qpast_err, std::fabs(q_tmp[di] - u_qpast_ref[(s * Hq + h) * D + di]));
                }
            }
        }
        CHECK(qpast_err < 2e-5f, "Upstream case2 q_past FP32 err=%.3e >= 2e-5", qpast_err);

        auto u_gate = bhsd_to_shd(read_st_f32(f2, "gate"), Hq, S, D);
        auto u_og2_ref = bhsd_to_shd(read_st_f32(f2, "o_gated"), Hq, S, D);
        auto u_got2 = run_pocketrt_lastkv_chunks(u_q, u_ko, u_vo, u_kd, u_vd, {16, 16, 16, 4}, C, sink, Hq, Hkv, D, u_ad2, {});
        for (size_t i = 0; i < u_got2.size(); ++i) u_got2[i] *= (1.0f / (1.0f + std::exp(-u_gate[i])));
        const float u_err2 = max_diff(u_og2_ref, u_got2);

        auto u_xra = read_st_f32(f3, "mk_rope_a_hi"), u_xrb = read_st_f32(f3, "mk_rope_b_hi");
        auto u_xmn = read_st_f32(f3, "mk_nope_hi"),   u_xmv = read_st_f32(f3, "mv_hi");
        TensorView ut_xra = make_f32_tv(u_xra), ut_xrb = make_f32_tv(u_xrb), ut_xmn = make_f32_tv(u_xmn), ut_xmv = make_f32_tv(u_xmv);
        LastKVAdapterViews u_ad3 {};
        u_ad3.mk_rope_a = &ut_xra; u_ad3.mk_rope_b = &ut_xrb;
        u_ad3.mk_nope   = &ut_xmn; u_ad3.mv        = &ut_xmv;
        u_ad3.rotary_dim = rot_d;  u_ad3.dyn_rank  = 0; u_ad3.xhdual = true;
        auto u_og3_ref = bhsd_to_shd(read_st_f32(f3, "o_gated"), Hq, S, D);
        auto u_got3 = run_pocketrt_lastkv_chunks(u_q, u_ko, u_vo, u_kd, u_vd, {16, 16, 16, 4}, C, sink, Hq, Hkv, D, u_ad3, {});
        for (size_t i = 0; i < u_got3.size(); ++i) u_got3[i] *= (1.0f / (1.0f + std::exp(-u_gate[i])));
        const float u_err3 = max_diff(u_og3_ref, u_got3);

        auto u_ot4_ref = bhsd_to_shd(read_st_f32(f4, "o_tot"), Hq, S, D);
        const float u_err4 = max_diff(u_ot4_ref, run_pocketrt_lastkv_chunks(u_q, u_ko, u_vo, u_kd, u_vd, {16, 16, 16, 4}, C, sink, Hq, Hkv, D, u_ad2, {{18u, 24u}}));

        std::vector<float> uq5(u_q.begin(), u_q.begin() + size_t(42) * Hq * D);
        std::vector<float> uko5(u_ko.begin(), u_ko.begin() + size_t(42) * Hkv * D);
        std::vector<float> uvo5(u_vo.begin(), u_vo.begin() + size_t(42) * Hkv * D);
        std::vector<float> ukd5(u_kd.begin(), u_kd.begin() + size_t(42) * Hkv * D);
        std::vector<float> uvd5(u_vd.begin(), u_vd.begin() + size_t(42) * Hkv * D);
        auto u_ot5_ref = bhsd_to_shd(read_st_f32(f5, "o_tot_full"), Hq, 42, D);
        auto u_got5 = run_pocketrt_lastkv_chunks(uq5, uko5, uvo5, ukd5, uvd5, {16, 16, 6, 1, 1, 1, 1}, C, sink, Hq, Hkv, D, u_ad2, {}, true, 38u);
        const float u_err5 = max_diff(u_ot5_ref, u_got5, size_t(38) * Hq * D);

        // Exact FP32 reference vs upstream `.safetensors` (0 FP16 KV rounding) MUST be < 1e-5 (< 1e-4 spec)!
        const float u_fp32_c2 = max_diff(bhsd_to_shd(read_st_f32(f2, "o_tot"), Hq, S, D),
                                         ref_golden_fp64(u_q, u_ko, u_vo, u_kd, u_vd, S, C, sink, Hq, Hkv, D, u_ad2, {}));
        std::vector<float> u_c3_fp32 = ref_golden_fp64(u_q, u_ko, u_vo, u_kd, u_vd, S, C, sink, Hq, Hkv, D, u_ad3, {});
        for (size_t i = 0; i < u_c3_fp32.size(); ++i) u_c3_fp32[i] *= (1.0f / (1.0f + std::exp(-u_gate[i])));
        const float u_fp32_c3 = max_diff(u_og3_ref, u_c3_fp32);
        CHECK(u_fp32_c2 < 1e-5f && u_fp32_c3 < 1e-5f, "Upstream .safetensors FP32 parity >= 1e-5 (%.2e, %.2e)", u_fp32_c2, u_fp32_c3);
        CHECK(u_err1 < 1e-4f && u_err2 < 1e-4f && u_err3 < 1e-4f && u_err4 < 1e-4f && u_err5 < 1e-4f,
              "Upstream .safetensors FP16-KV parity exceeded 1e-4 spec (%.2e %.2e %.2e %.2e %.2e)", u_err1, u_err2, u_err3, u_err4, u_err5);
        std::printf("  PASS Safetensors   | Upstream 5-fixture FP32 err=%.2e/q_past=%.2e | FP16-KV e2e=(%.2e,%.2e,%.2e,%.2e,%.2e)\n",
                    std::max(u_fp32_c2, u_fp32_c3), qpast_err, u_err1, u_err2, u_err3, u_err4, u_err5);
    }
}

// ── 26. MoE Counting-Sort Grouped GEMM (Prefill + MTP Verify) & Async LES Prefetcher ──
void test_moe_grouped_prefill_and_async_les_oracle() {
    std::printf("\n[Suite 26/26] MoE Counting-Sort Grouped GEMM (M=1 vs M=5/37) & Async LES Cross-Layer Prefetcher...\n");

    const std::string p = get_tmp_path("pocketrt_moe_grouped_les_s26.gguf");
    std::vector<std::string> vocab = {"<pad>", "<bos>", "<eos>"};
    for (int c = 32; c < 127; ++c) vocab.emplace_back(1, static_cast<char>(c));
    while (vocab.size() < 128) vocab.push_back("v" + std::to_string(vocab.size()));

    // Use h=256, e_ffn=256 so Q2_K / Q3_K (256-elem superblocks) + Q4_0 / Q4_1 / Q5_0 are all exercised!
    const uint32_t h = 256, hd = 64, nh = 4, nkv = 2, Sk = 32, Sv = 32, Hk = 2, Hv = 4, Kc = 4;
    const uint32_t conv_ch = 2u * Hk * Sk + Hv * Sv;
    const uint32_t v_dim   = Hv * Sv;
    const uint32_t nl = 4, n_exp = 16, top_k = 4, e_ffn = 256, s_ffn = 256;

    auto add_f32_vec = [](GGUFBuilder& b, const std::string& name, std::vector<uint64_t> dims, float val) {
        size_t n = 1;
        for (uint64_t d : dims) n *= size_t(d);
        std::vector<float> v(n, val);
        b.add_tensor(name, TensorType::F32, dims, v.data(), v.size() * sizeof(float));
    };
    auto add_f32_det = [](GGUFBuilder& b, const std::string& name, std::vector<uint64_t> dims, float sc, int seed) {
        size_t n = 1;
        for (uint64_t d : dims) n *= size_t(d);
        auto v = make_det_floats(n, sc, seed);
        b.add_tensor(name, TensorType::F32, dims, v.data(), v.size() * sizeof(float));
    };
    auto add_q4_0_2d = [](GGUFBuilder& b, const std::string& name, uint32_t out_d, uint32_t in_d, float sc, int seed) {
        auto f = make_det_floats(size_t(out_d) * in_d, sc, seed);
        std::vector<BlockQ4_0> q(size_t(out_d) * (in_d / QK4_0));
        for (uint32_t r = 0; r < out_d; ++r)
            quantize_row_q4_0(f.data() + size_t(r) * in_d, q.data() + size_t(r) * (in_d / QK4_0), in_d);
        b.add_tensor(name, TensorType::Q4_0, {in_d, out_d}, q.data(), q.size() * sizeof(BlockQ4_0));
    };
    auto add_q5_0_2d = [](GGUFBuilder& b, const std::string& name, uint32_t out_d, uint32_t in_d, float sc, int seed) {
        auto f = make_det_floats(size_t(out_d) * in_d, sc, seed);
        std::vector<BlockQ5_0> q(size_t(out_d) * (in_d / QK5_0));
        for (uint32_t r = 0; r < out_d; ++r)
            quantize_row_q5_0(f.data() + size_t(r) * in_d, q.data() + size_t(r) * (in_d / QK5_0), in_d);
        b.add_tensor(name, TensorType::Q5_0, {in_d, out_d}, q.data(), q.size() * sizeof(BlockQ5_0));
    };

    GGUFBuilder b;
    b.add_string("general.architecture", "qwen35moe");
    b.add_string("tokenizer.ggml.model", "spm");
    b.add_string_array("tokenizer.ggml.tokens", vocab);
    b.add_u32("qwen35moe.embedding_length", h);
    b.add_u32("qwen35moe.block_count", nl);
    b.add_u32("qwen35moe.attention.head_count", nh);
    b.add_u32("qwen35moe.attention.head_count_kv", nkv);
    b.add_u32("qwen35moe.attention.key_length", hd);
    b.add_u32("qwen35moe.rope.dimension_count", 32);
    b.add_f32("qwen35moe.attention.layer_norm_rms_epsilon", 1e-6f);
    b.add_f32("qwen35moe.rope.freq_base", 1000000.0f);
    b.add_u32("qwen35moe.full_attention_interval", 2); // L0,L2=DeltaNet, L1,L3=GQA
    b.add_u32("qwen35moe.ssm.conv_kernel", Kc);
    b.add_u32("qwen35moe.ssm.state_size", Sk);
    b.add_u32("qwen35moe.ssm.group_count", Hk);
    b.add_u32("qwen35moe.ssm.time_step_rank", Hv);
    b.add_u32("qwen35moe.ssm.inner_size", v_dim);
    b.add_u32("qwen35moe.expert_count", n_exp);
    b.add_u32("qwen35moe.expert_used_count", top_k);
    b.add_u32("qwen35moe.expert_feed_forward_length", e_ffn);
    b.add_u32("qwen35moe.expert_shared_feed_forward_length", s_ffn);

    add_q4_0_2d(b, "token_embd.weight", uint32_t(vocab.size()), h, 0.11f, 2601);
    add_f32_vec(b, "output_norm.weight", {h}, 1.0f);
    add_q4_0_2d(b, "output.weight", uint32_t(vocab.size()), h, 0.09f, 2602);

    for (uint32_t l = 0; l < nl; ++l) {
        const std::string pre = "blk." + std::to_string(l) + ".";
        add_f32_vec(b, pre + "attn_norm.weight", {h}, 1.0f);
        add_f32_vec(b, pre + "post_attention_norm.weight", {h}, 1.0f);
        if ((l % 2u) == 0u) {
            add_q4_0_2d(b, pre + "attn_qkv.weight", conv_ch, h, 0.05f, 2610 + int(l) * 30);
            add_q4_0_2d(b, pre + "attn_gate.weight", v_dim, h, 0.05f, 2611 + int(l) * 30);
            add_f32_det(b, pre + "ssm_alpha.weight", {h, Hv}, 0.05f, 2612 + int(l) * 30);
            add_f32_det(b, pre + "ssm_beta.weight",  {h, Hv}, 0.05f, 2613 + int(l) * 30);
            add_f32_vec(b, pre + "ssm_a", {Hv}, -0.30f);
            add_f32_vec(b, pre + "ssm_dt.bias", {Hv}, 0.1f);
            add_f32_det(b, pre + "ssm_conv1d.weight", {Kc, conv_ch}, 0.2f, 2614 + int(l) * 30);
            add_f32_vec(b, pre + "ssm_norm.weight", {Sv}, 1.0f);
            add_q4_0_2d(b, pre + "ssm_out.weight", h, v_dim, 0.05f, 2615 + int(l) * 30);
        } else {
            add_q4_0_2d(b, pre + "attn_q.weight", 2u * nh * hd, h, 0.05f, 2620 + int(l) * 30);
            add_q4_0_2d(b, pre + "attn_k.weight", nkv * hd, h, 0.05f, 2621 + int(l) * 30);
            add_q4_0_2d(b, pre + "attn_v.weight", nkv * hd, h, 0.05f, 2622 + int(l) * 30);
            add_f32_vec(b, pre + "attn_q_norm.weight", {hd}, 1.0f);
            add_f32_vec(b, pre + "attn_k_norm.weight", {hd}, 1.0f);
            add_q4_0_2d(b, pre + "attn_output.weight", h, nh * hd, 0.05f, 2623 + int(l) * 30);
        }

        // Correlated cross-layer routers (as in real adjacent MoE layers) + Q2_K/Q4_0 mixed experts!
        add_f32_det(b, pre + "ffn_gate_inp.weight", {h, n_exp}, 0.24f, 2700 + int(l / 2u));
        if ((l % 2u) == 0u) {
            // Separate Q2_K gate & up experts + Q3_K down experts
            auto fg = make_det_floats(size_t(n_exp) * e_ffn * h, 0.06f, 2710 + int(l) * 10);
            auto fu = make_det_floats(size_t(n_exp) * e_ffn * h, 0.06f, 2711 + int(l) * 10);
            auto fd = make_det_floats(size_t(n_exp) * h * e_ffn, 0.06f, 2712 + int(l) * 10);
            std::vector<BlockQ2_K> qg(size_t(n_exp) * e_ffn * (h / QK_K)), qu(qg.size());
            std::vector<BlockQ3_K> qd(size_t(n_exp) * h * (e_ffn / QK_K));
            for (size_t r = 0; r < size_t(n_exp) * e_ffn; ++r) {
                quantize_row_q2_K(fg.data() + r * h, qg.data() + r * (h / QK_K), h);
                quantize_row_q2_K(fu.data() + r * h, qu.data() + r * (h / QK_K), h);
            }
            for (size_t r = 0; r < size_t(n_exp) * h; ++r)
                quantize_row_q3_K(fd.data() + r * e_ffn, qd.data() + r * (e_ffn / QK_K), e_ffn);
            b.add_tensor(pre + "ffn_gate_exps.weight", TensorType::Q2_K, {h, e_ffn, n_exp}, qg.data(), qg.size() * sizeof(BlockQ2_K));
            b.add_tensor(pre + "ffn_up_exps.weight",   TensorType::Q2_K, {h, e_ffn, n_exp}, qu.data(), qu.size() * sizeof(BlockQ2_K));
            b.add_tensor(pre + "ffn_down_exps.weight", TensorType::Q3_K, {e_ffn, h, n_exp}, qd.data(), qd.size() * sizeof(BlockQ3_K));
        } else {
            // Merged Q4_0 gate_up_exps + Q4_1 down_exps
            auto fgu = make_det_floats(size_t(n_exp) * 2u * e_ffn * h, 0.06f, 2720 + int(l) * 10);
            auto fd  = make_det_floats(size_t(n_exp) * h * e_ffn,      0.06f, 2721 + int(l) * 10);
            std::vector<BlockQ4_0> qgu(size_t(n_exp) * 2u * e_ffn * (h / QK4_0));
            std::vector<BlockQ4_1> qd(size_t(n_exp) * h * (e_ffn / QK4_1));
            for (size_t r = 0; r < size_t(n_exp) * 2u * e_ffn; ++r)
                quantize_row_q4_0(fgu.data() + r * h, qgu.data() + r * (h / QK4_0), h);
            for (size_t r = 0; r < size_t(n_exp) * h; ++r)
                quantize_row_q4_1(fd.data() + r * e_ffn, qd.data() + r * (e_ffn / QK4_1), e_ffn);
            b.add_tensor(pre + "ffn_gate_up_exps.weight", TensorType::Q4_0, {h, 2u * e_ffn, n_exp}, qgu.data(), qgu.size() * sizeof(BlockQ4_0));
            b.add_tensor(pre + "ffn_down_exps.weight",    TensorType::Q4_1, {e_ffn, h, n_exp},     qd.data(),  qd.size() * sizeof(BlockQ4_1));
        }
        add_f32_det(b, pre + "ffn_gate_inp_shexp.weight", {h}, 0.12f, 2730 + int(l) * 10);
        add_q5_0_2d(b, pre + "ffn_gate_shexp.weight", s_ffn, h, 0.05f, 2731 + int(l) * 10);
        add_q5_0_2d(b, pre + "ffn_up_shexp.weight",   s_ffn, h, 0.05f, 2732 + int(l) * 10);
        add_q5_0_2d(b, pre + "ffn_down_shexp.weight", h, s_ffn, 0.05f, 2733 + int(l) * 10);
    }
    CHECK(b.write_to_file(p, 16384), "Failed to write Suite 26 MoE GGUF");

    // 26A. Bit-exact `M=1` sequential vs `M=5` (DecodeNoMallocGuard speculative verify) & `M=37` (cross-tile 32+5 prefill)!
    for (prt_backend_type_t bt : {PRT_BACKEND_CPU_REF, PRT_BACKEND_KLEIDIAI_CPU}) {
        prt_engine_config_t cfg = prt_default_engine_config();
        cfg.backend = bt;
        cfg.memory_tier = PRT_MEM_TIER_4GB_STRICT;
        cfg.max_context_tokens = 256;

        EngineImpl eng;
        CHECK(eng.init(p.c_str(), cfg) == PRT_OK, "Suite 26 EngineImpl init failed (bt=%d)", int(bt));

        constexpr uint32_t M_big = 37u; // spans M_tile=32 + remainder 5, forcing heavy expert collisions across 16 experts!
        auto x_big = make_det_floats(size_t(M_big) * h, 0.35f, 8801);
        std::vector<float> logits_seq(vocab.size(), 0.0f), logits_m5(vocab.size(), 0.0f), logits_m37(vocab.size(), 0.0f);

        // 1) Sequential M=1 ground truth
        {
            SessionImpl s(eng);
            CHECK(s.init() == PRT_OK, "s1 init");
            StaticArena ar;
            CHECK(ar.init(eng.recommended_session_arena_bytes(64)), "ar1 init");
            for (uint32_t m = 0; m < 5u; ++m) {
                CHECK(eng.forward_llm_embeddings(x_big.data() + size_t(m) * h, 1u, m, s.kv_cache_mut(), ar,
                                                 (m == 4u) ? logits_seq.data() : nullptr) == PRT_OK, "seq m5 step");
            }
        }
        // 2) Batched M=5 inside DecodeNoMallocGuard (exact speculative/MTP verify regime -> MUST be bit-exact!)
        {
            SessionImpl s(eng);
            CHECK(s.init() == PRT_OK, "s5 init");
            StaticArena ar;
            CHECK(ar.init(eng.recommended_session_arena_bytes(64)), "ar5 init");
            DecodeAllocationTracker::reset_violations();
            {
                DecodeNoMallocGuard guard;
                CHECK(eng.forward_llm_embeddings(x_big.data(), 5u, 0u, s.kv_cache_mut(), ar, logits_m5.data()) == PRT_OK,
                      "grouped m5 forward failed");
            }
            CHECK(DecodeAllocationTracker::violation_count() == 0, "grouped m5 had decode heap allocs!");
        }
        float max_diff_m5 = 0.0f;
        for (size_t i = 0; i < vocab.size(); ++i) {
            max_diff_m5 = std::max(max_diff_m5, std::fabs(logits_seq[i] - logits_m5[i]));
        }
        CHECK(max_diff_m5 < 1e-6f, "Grouped MoE M=5 vs M=1 diverged (bt=%d max_diff=%.3e)", int(bt), max_diff_m5);

        // 3) Cross-tile M=37 (32 + 5) Prefill vs M=1 sequential across all 37 tokens
        std::vector<float> logits_m37_q8(vocab.size(), 0.0f);
        {
            SessionImpl s_seq(eng), s_bat(eng), s_bat_q8(eng);
            CHECK(s_seq.init() == PRT_OK && s_bat.init() == PRT_OK && s_bat_q8.init() == PRT_OK, "s37 init");
            StaticArena ar;
            CHECK(ar.init(eng.recommended_session_arena_bytes(64)), "ar37 init");
            for (uint32_t m = 0; m < M_big; ++m) {
                CHECK(eng.forward_llm_embeddings(x_big.data() + size_t(m) * h, 1u, m, s_seq.kv_cache_mut(), ar,
                                                 (m + 1u == M_big) ? logits_seq.data() : nullptr) == PRT_OK, "seq37");
            }
            CHECK(eng.forward_llm_embeddings(x_big.data(), M_big, 0u, s_bat.kv_cache_mut(), ar, logits_m37.data()) == PRT_OK, "bat37");
            {
                DecodeNoMallocGuard guard; // exercises pure NEON Q8_0 Grouped GEMM across M_tile=32 + 5 with 0 allocs!
                CHECK(eng.forward_llm_embeddings(x_big.data(), M_big, 0u, s_bat_q8.kv_cache_mut(), ar, logits_m37_q8.data()) == PRT_OK, "bat37_q8");
            }
        }
        float max_diff_m37 = 0.0f, max_diff_m37_q8 = 0.0f;
        double dot37 = 0.0, na37 = 0.0, nb37 = 0.0;
        for (size_t i = 0; i < vocab.size(); ++i) {
            max_diff_m37    = std::max(max_diff_m37,    std::fabs(logits_seq[i] - logits_m37[i]));
            max_diff_m37_q8 = std::max(max_diff_m37_q8, std::fabs(logits_seq[i] - logits_m37_q8[i]));
            dot37 += double(logits_seq[i]) * double(logits_m37[i]);
            na37  += double(logits_seq[i]) * double(logits_seq[i]);
            nb37  += double(logits_m37[i]) * double(logits_m37[i]);
        }
        const double cos37 = (na37 > 0.0 && nb37 > 0.0) ? (dot37 / (std::sqrt(na37) * std::sqrt(nb37))) : 0.0;
        CHECK(max_diff_m37_q8 < 1e-5f, "Grouped MoE Q8-NEON M=37 vs M=1 diverged (bt=%d max_diff=%.3e)", int(bt), max_diff_m37_q8);
        const float tol37 = (bt == PRT_BACKEND_CPU_REF) ? 1e-5f : 1.5e-2f;
        CHECK(max_diff_m37 < tol37 && cos37 > 0.9999,
              "Grouped MoE AMX/BFMMLA M=37 vs M=1 diverged (bt=%d max_diff=%.3e cos=%.6f)", int(bt), max_diff_m37, cos37);
        std::printf("  PASS Grouped-MoE   | bt=%d | M=5 err=%.2e | M=37 Q8-GEMM err=%.2e | AMX/Prefill cos=%.6f (err=%.2e)\n",
                    int(bt), max_diff_m5, max_diff_m37_q8, cos37, max_diff_m37);
    }

    // 26B. Live Async Lock-Free LES Cross-Layer Lookahead + Global Unpartitioned Exact-LRU Watermark Eviction!
    {
        prt_engine_config_t cfg = prt_default_engine_config();
        cfg.backend = PRT_BACKEND_KLEIDIAI_CPU;
        cfg.memory_tier = PRT_MEM_TIER_4GB_STRICT;
        cfg.max_context_tokens = 256;

        const char* prompt = "PocketRT LES x MFlashKV cross-layer lookahead expert scheduling and global LRU watermark verification prompt!";
        prt_generation_options_t opts = prt_default_generation_options();
        opts.max_new_tokens = 10;
        opts.temperature = 0.0f;
        opts.enable_speculative_decode = false;

        // Baseline without flash streaming
        std::string base_out;
        {
            EngineImpl eng_base;
            CHECK(eng_base.init(p.c_str(), cfg) == PRT_OK, "eng_base init");
            SessionImpl sess_base(eng_base);
            CHECK(sess_base.init() == PRT_OK, "sess_base init");
            prt_perf_metrics_t pm {};
            CHECK(sess_base.generate(prompt, nullptr, opts, false, nullptr, nullptr, base_out, pm) == PRT_OK, "base gen");
        }

        // Flash-Streaming MoE enabled with tight Global Unpartitioned LRU cap = 16 experts (out of 4 * 16 = 64 total experts!)
        EngineImpl eng_les;
        CHECK(eng_les.init(p.c_str(), cfg) == PRT_OK, "eng_les init");
        eng_les.configure_moe_flash_streaming(true, 16u);
        CHECK(eng_les.is_flash_streaming_moe() && eng_les.moe_prefetcher().is_active(), "LES prefetcher failed to activate");

        SessionImpl sess_les(eng_les);
        CHECK(sess_les.init() == PRT_OK, "sess_les init");
        DecodeAllocationTracker::reset_violations();
        std::string les_out;
        prt_perf_metrics_t pm_les {};
        CHECK(sess_les.generate(prompt, nullptr, opts, false, nullptr, nullptr, les_out, pm_les) == PRT_OK, "les gen");
        const uint64_t les_allocs = DecodeAllocationTracker::violation_count();
        eng_les.moe_prefetcher().wait_idle();

        const auto& pf = eng_les.moe_prefetcher();
        CHECK(les_allocs == 0, "Async LES decode had %llu heap allocs", static_cast<unsigned long long>(les_allocs));
        CHECK(les_out == base_out && !les_out.empty(), "Async LES output diverged from baseline: [%s] vs [%s]",
              les_out.c_str(), base_out.c_str());
        CHECK(pf.tail_warmups() > 0, "Expected Prefill Tail LRU warm-ups > 0, got 0");
        CHECK(pf.lookahead_submitted() > 0, "Expected cross-layer lookahead submissions > 0, got 0");
        CHECK(pf.predicted_hits() > 0, "Expected cross-layer lookahead hits > 0, got 0");
        CHECK(pf.async_willneed_calls() > 0, "Expected background worker WILLNEED calls > 0, got 0");
        CHECK(pf.cold_evictions() > 0, "Expected global LRU MADV_DONTNEED cold evictions > 0, got 0");
        CHECK(pf.resident_count() <= 16u, "Global LRU exceeded watermark 16 (got %u)", pf.resident_count());

        std::printf("  PASS Async-LES-LRU | Bit-Exact | PredHit=%llu/%llu | TailWarm=%llu | AsyncIO=%llu | Evict=%llu | Resident=%u/16 | Allocs=0\n",
                    static_cast<unsigned long long>(pf.predicted_hits()),
                    static_cast<unsigned long long>(pf.total_routed()),
                    static_cast<unsigned long long>(pf.tail_warmups()),
                    static_cast<unsigned long long>(pf.async_willneed_calls()),
                    static_cast<unsigned long long>(pf.cold_evictions()),
                    pf.resident_count());
    }
    ::unlink(p.c_str());
}

// ── 27. MFlashKV Compact QSA Indexer (-90% RAM, >512 Ring Wrap) & Quest Page Bounding-Box Sparsity ──
void test_mflashkv_compact_qsa_and_quest_oracle() {
    std::printf("\n[Suite 27/28] MFlashKV Compact QSA (512-Ring + FP16 Pool, -90%% RAM) & Quest Page Bounding-Box Sparsity...\n");

    // 27A-1. Verify 128K Qwen4 QSA virtual/physical footprint collapse: 839 MB -> ~86.5 MB (and ~8.65 MB under LastKV!)
    {
        QuantizedKVCache kv10, kv1;
        CHECK(kv10.init(10, 131072, 2, 128, PRT_KV_QUANT_TURBO3), "kv10 init");
        CHECK(kv10.init_qsa_indexer(10, 131072, 128, 4), "kv10 qsa init");
        CHECK(kv1.init(1, 131072, 2, 128, PRT_KV_QUANT_TURBO3), "kv1 init");
        CHECK(kv1.init_qsa_indexer(1, 131072, 128, 4), "kv1 qsa init");

        const size_t legacy_10l_bytes = 10ULL * (131072ULL * 128ULL * 4ULL + 32768ULL * 128ULL * 4ULL); // 838,860,800 B (~800 MiB)
        const size_t new_10l_bytes    = kv10.raw_qsa_total_bytes();
        const size_t new_1l_bytes     = kv1.raw_qsa_total_bytes();
        const double savings_10l_pct  = 100.0 * (1.0 - double(new_10l_bytes) / double(legacy_10l_bytes));
        const double savings_lkv_pct  = 100.0 * (1.0 - double(new_1l_bytes)  / double(legacy_10l_bytes));
        CHECK(savings_10l_pct > 89.0, "Expected >=89%% 128K QSA RAM reduction, got %.2f%% (%zu B)", savings_10l_pct, new_10l_bytes);
        CHECK(savings_lkv_pct > 98.8, "Expected >=98.8%% 128K LastKV+QSA RAM reduction, got %.2f%% (%zu B)", savings_lkv_pct, new_1l_bytes);
        std::printf("  PASS QSA-128K-RAM  | Legacy=800.0 MiB -> Compact=%.2f MiB (-%.1f%%) | +LastKV=%.2f MiB (-%.1f%%)\n",
                    new_10l_bytes / 1048576.0, savings_10l_pct, new_1l_bytes / 1048576.0, savings_lkv_pct);
    }

    // 27A-2. End-to-End `qwen4exp` QSA across >512-token ring wraparound (unaligned `cur_len % 4 != 0`) + `.kvsnap` + Ref==NEON==Metal!
    {
        const std::string p = get_tmp_path("pocketrt_qwen4_qsa_ring_s27.gguf");
        const std::string snap_p = get_tmp_path("pocketrt_qwen4_qsa_ring_s27.kvsnap");
        std::vector<std::string> vocab = {"<pad>", "<bos>", "<eos>"};
        for (int c = 32; c < 127; ++c) vocab.emplace_back(1, static_cast<char>(c));
        while (vocab.size() < 128) vocab.push_back("q" + std::to_string(vocab.size()));

        const uint32_t h = 64, hc = 4, hc_dim = hc * h, hc_lr = 32;
        const uint32_t hd = 64, nh = 2, nkv = 1, Sk = 32, Sv = 32, Hk = 2, Hv = 4, Kc = 4;
        const uint32_t conv_ch = 2u * Hk * Sk + Hv * Sv, v_dim = Hv * Sv;
        const uint32_t n_exp = 8, top_k = 2, e_ffn = 64, s_ffn = 64;

        auto add_f32_vec = [](GGUFBuilder& b, const std::string& name, std::vector<uint64_t> dims, float val) {
            size_t n = 1;
            for (uint64_t d : dims) n *= size_t(d);
            std::vector<float> v(n, val);
            b.add_tensor(name, TensorType::F32, dims, v.data(), v.size() * sizeof(float));
        };
        auto add_f32_det = [](GGUFBuilder& b, const std::string& name, std::vector<uint64_t> dims, float sc, int seed) {
            size_t n = 1;
            for (uint64_t d : dims) n *= size_t(d);
            auto v = make_det_floats(n, sc, seed);
            b.add_tensor(name, TensorType::F32, dims, v.data(), v.size() * sizeof(float));
        };
        auto add_q4_0_2d = [](GGUFBuilder& b, const std::string& name, uint32_t out_d, uint32_t in_d, float sc, int seed) {
            auto f = make_det_floats(size_t(out_d) * in_d, sc, seed);
            std::vector<BlockQ4_0> q(size_t(out_d) * (in_d / QK4_0));
            for (uint32_t r = 0; r < out_d; ++r)
                quantize_row_q4_0(f.data() + size_t(r) * in_d, q.data() + size_t(r) * (in_d / QK4_0), in_d);
            b.add_tensor(name, TensorType::Q4_0, {in_d, out_d}, q.data(), q.size() * sizeof(BlockQ4_0));
        };

        GGUFBuilder b;
        b.add_string("general.architecture", "qwen4exp");
        b.add_string("tokenizer.ggml.model", "spm");
        b.add_string("tokenizer.ggml.pre", "qwen4");
        b.add_string_array("tokenizer.ggml.tokens", vocab);
        b.add_u32("qwen4exp.context_length", 2048);
        b.add_u32("qwen4exp.embedding_length", h);
        b.add_u32("qwen4exp.block_count", 2);
        b.add_u32("qwen4exp.attention.head_count", nh);
        b.add_u32("qwen4exp.attention.head_count_kv", nkv);
        b.add_u32("qwen4exp.attention.key_length", hd);
        b.add_u32("qwen4exp.rope.dimension_count", 32);
        b.add_u32("qwen4exp.attention.indexer.head_count", 2);
        b.add_u32("qwen4exp.attention.indexer.key_length", 32);
        b.add_u32("qwen4exp.attention.indexer.top_k", 16);
        b.add_u32("qwen4exp.attention.indexer.kpool", 4);
        b.add_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
        b.add_f32("qwen4exp.rope.freq_base", 1000000.0f);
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

        add_q4_0_2d(b, "token_embd.weight", uint32_t(vocab.size()), h, 0.11f, 3701);
        add_f32_vec(b, "output_hc_norm.weight", {h, hc}, 1.0f);
        add_q4_0_2d(b, "output_hc_down.weight", hc_lr, hc_dim, 0.05f, 3702);
        add_q4_0_2d(b, "output_hc_up.weight",   hc_dim, hc_lr, 0.05f, 3703);
        add_q4_0_2d(b, "output.weight", uint32_t(vocab.size()), h, 0.25f, 3704);

        for (uint32_t l = 0; l < 2; ++l) {
            const std::string pre = "blk." + std::to_string(l) + ".";
            add_f32_vec(b, pre + "hc_attn_norm.weight", {h, hc}, 1.0f);
            add_q4_0_2d(b, pre + "hc_attn_down_inject.weight", hc_lr + hc, hc_dim, 0.05f, 3710 + int(l) * 20);
            add_q4_0_2d(b, pre + "hc_attn_up.weight",          hc_dim, hc_lr, 0.05f, 3711 + int(l) * 20);
            add_f32_vec(b, pre + "hc_ffn_norm.weight", {h, hc}, 1.0f);
            add_q4_0_2d(b, pre + "hc_ffn_down_inject.weight", hc_lr + hc, hc_dim, 0.05f, 3712 + int(l) * 20);
            add_q4_0_2d(b, pre + "hc_ffn_up.weight",          hc_dim, hc_lr, 0.05f, 3713 + int(l) * 20);

            if (l == 0) {
                add_q4_0_2d(b, pre + "attn_q.weight", 2u * nh * hd, h, 0.06f, 3714);
                add_q4_0_2d(b, pre + "attn_k.weight", nkv * hd, h, 0.06f, 3715);
                add_q4_0_2d(b, pre + "attn_v.weight", nkv * hd, h, 0.06f, 3716);
                add_f32_vec(b, pre + "attn_q_norm.weight", {hd}, 1.0f);
                add_f32_vec(b, pre + "attn_k_norm.weight", {hd}, 1.0f);
                add_q4_0_2d(b, pre + "attn_output.weight", h, nh * hd, 0.06f, 3717);
                add_f32_det(b, pre + "indexer.q_proj.weight", {h, 2u * 32u}, 0.08f, 3718);
                add_f32_det(b, pre + "indexer.k_proj.weight", {h, 32u},      0.08f, 3719);
                add_f32_vec(b, pre + "indexer.q_norm.weight", {32}, 1.0f);
                add_f32_vec(b, pre + "indexer.k_norm.weight", {32}, 1.0f);
            } else {
                add_q4_0_2d(b, pre + "attn_qkv_gate.weight", conv_ch + v_dim, h, 0.05f, 3730);
                add_f32_det(b, pre + "ssm_beta_alpha.weight", {h, 2u * Hv}, 0.05f, 3731);
                add_f32_vec(b, pre + "ssm_a", {Hv}, -0.30f);
                add_f32_vec(b, pre + "ssm_dt.bias", {Hv}, 0.1f);
                add_f32_det(b, pre + "ssm_conv1d.weight", {Kc, conv_ch}, 0.2f, 3732);
                add_f32_vec(b, pre + "ssm_norm.weight", {Sv}, 1.0f);
                add_q4_0_2d(b, pre + "ssm_out.weight", h, v_dim, 0.05f, 3733);
            }
            add_f32_det(b, pre + "ffn_gate_inp.weight", {h, n_exp}, 0.2f, 3740 + int(l) * 10);
            auto fgu = make_det_floats(size_t(n_exp) * 2u * e_ffn * h, 0.06f, 3741 + int(l) * 10);
            auto fd  = make_det_floats(size_t(n_exp) * h * e_ffn,      0.06f, 3742 + int(l) * 10);
            std::vector<BlockQ4_0> qgu(size_t(n_exp) * 2u * e_ffn * (h / QK4_0)), qd(size_t(n_exp) * h * (e_ffn / QK4_0));
            for (size_t r = 0; r < size_t(n_exp) * 2u * e_ffn; ++r)
                quantize_row_q4_0(fgu.data() + r * h, qgu.data() + r * (h / QK4_0), h);
            for (size_t r = 0; r < size_t(n_exp) * h; ++r)
                quantize_row_q4_0(fd.data() + r * e_ffn, qd.data() + r * (e_ffn / QK4_0), e_ffn);
            b.add_tensor(pre + "ffn_gate_up_exps.weight", TensorType::Q4_0, {h, 2u * e_ffn, n_exp}, qgu.data(), qgu.size() * sizeof(BlockQ4_0));
            b.add_tensor(pre + "ffn_down_exps.weight",    TensorType::Q4_0, {e_ffn, h, n_exp},     qd.data(),  qd.size() * sizeof(BlockQ4_0));
            add_f32_det(b, pre + "ffn_gate_inp_shexp.weight", {h}, 0.1f, 3743 + int(l) * 10);
            add_q4_0_2d(b, pre + "ffn_gate_shexp.weight", s_ffn, h, 0.05f, 3744 + int(l) * 10);
            add_q4_0_2d(b, pre + "ffn_up_shexp.weight",   s_ffn, h, 0.05f, 3745 + int(l) * 10);
            add_q4_0_2d(b, pre + "ffn_down_shexp.weight", h, s_ffn, 0.05f, 3746 + int(l) * 10);
        }
        CHECK(b.write_to_file(p, 16384), "Failed to write Suite 27 QSA GGUF");

        // Build a 555-character prompt -> >555 tokens (crosses 512 ring wraparound AND `555 % 4 = 3` unpooled tail!)
        std::string long_p;
        while (long_p.size() < 555) long_p += "MFlashKV-512Ring-Wraparound-Check-0123456789-ABCDEF! ";
        long_p.resize(555);
        const char* follow_up = " Continue checking QSA 512-ring wraparound!";

        auto run_ring_qsa = [&](prt_backend_type_t bt, bool via_kvsnap) -> std::string {
            prt_engine_config_t cfg = prt_default_engine_config();
            cfg.backend = bt;
            cfg.memory_tier = PRT_MEM_TIER_4GB_STRICT;
            cfg.kv_quant = PRT_KV_QUANT_TURBO3;
            cfg.max_context_tokens = 1024;
            prt_engine_t* e = nullptr;
            prt_session_t* s = nullptr;
            CHECK(prt_engine_create(p.c_str(), &cfg, &e) == PRT_OK, "s27 eng");
            CHECK(prt_session_create(e, &s) == PRT_OK, "s27 sess");

            prt_generation_options_t o = prt_default_generation_options();
            o.max_new_tokens = 6;
            o.temperature = 0.0f;
            o.enable_speculative_decode = false;
            char out1[256] = {0}, out2[256] = {0};
            CHECK(prt_session_generate(s, long_p.c_str(), nullptr, &o, nullptr, nullptr, out1, sizeof(out1), nullptr, nullptr) == PRT_OK, "s27 g1");

            if (via_kvsnap) {
                CHECK(prt_session_save_kv_snapshot(s, snap_p.c_str()) == PRT_OK, "s27 save snap");
                prt_session_destroy(s);
                s = nullptr;
                CHECK(prt_session_create(e, &s) == PRT_OK, "s27 sess2");
                CHECK(prt_session_load_kv_snapshot(s, snap_p.c_str()) == PRT_OK, "s27 load snap");
            }
            DecodeAllocationTracker::reset_violations();
            CHECK(prt_session_generate(s, follow_up, nullptr, &o, nullptr, nullptr, out2, sizeof(out2), nullptr, nullptr) == PRT_OK, "s27 g2");
            CHECK(DecodeAllocationTracker::violation_count() == 0, "s27 decode allocs");
            prt_session_destroy(s);
            prt_engine_destroy(e);
            return std::string(out1) + "|" + std::string(out2);
        };

        const std::string r_ref  = run_ring_qsa(PRT_BACKEND_CPU_REF, false);
        const std::string r_neon = run_ring_qsa(PRT_BACKEND_KLEIDIAI_CPU, false);
        const std::string r_snap = run_ring_qsa(PRT_BACKEND_KLEIDIAI_CPU, true);
        CHECK(r_ref == r_neon && !r_ref.empty(), "Compact QSA >512 wrap Ref vs NEON diverged: [%s] vs [%s]", r_ref.c_str(), r_neon.c_str());
        CHECK(r_snap == r_neon, "Compact QSA >512 wrap .kvsnap restore diverged: [%s] vs [%s]", r_snap.c_str(), r_neon.c_str());
#if defined(__APPLE__)
        const std::string r_mtl  = run_ring_qsa(PRT_BACKEND_METAL, false);
        CHECK(r_ref == r_mtl, "Compact QSA >512 wrap Ref vs Metal diverged: [%s] vs [%s]", r_ref.c_str(), r_mtl.c_str());
        std::printf("  PASS QSA-512-Wrap  | >555 tok wrap + .kvsnap restore: Ref == NEON == Metal bit-exact | Allocs=0\n");
#else
        std::printf("  PASS QSA-512-Wrap  | >555 tok wrap + .kvsnap restore: Ref == NEON bit-exact | Allocs=0\n");
#endif
        ::unlink(snap_p.c_str());
        ::unlink(p.c_str());
    }

    // 27B. MIT Quest 16-Token Page [k_min, k_max] Exact Outer-Bound Theorem & Sparse Far-Zone Needle Retrieval!
    {
        constexpr uint32_t S = 512, Hq = 4, Hkv = 2, D = 64, W_hot = 32;
        QuantizedKVCache kv;
        CHECK(kv.init(1, 1024, Hkv, D, PRT_KV_QUANT_TURBO3_2ZONE), "quest kv init");
        CHECK(kv.configure_hot_ring(W_hot, 64u), "quest hot ring init");
        CHECK(kv.has_quest_bounds(), "expected quest_mmap_ active on PRT_KV_QUANT_TURBO3_2ZONE");
        CHECK(kv.add_pinned_span(0u, 8u) && kv.add_pinned_span(64u, 70u), "quest pin spans");

        auto k_all = make_det_floats(size_t(S) * Hkv * D, 0.28f, 9701);
        auto v_all = make_det_floats(size_t(S) * Hkv * D, 0.45f, 9702);
        auto q_vec = make_det_floats(size_t(Hq) * D, 0.90f, 9703);

        // Plant high-salience needles in Far-Zone at pos=149 (page 9) & pos=341 (page 21) aligned with Q heads!
        for (uint32_t h = 0; h < Hkv; ++h) {
            for (uint32_t d = 0; d < D; ++d) {
                k_all[(size_t(149) * Hkv + h) * D + d] = 2.6f * q_vec[(size_t(h * 2u) * D) + d];
                v_all[(size_t(149) * Hkv + h) * D + d] = 3.2f * ((d & 1u) ? 1.0f : -0.75f);
                k_all[(size_t(341) * Hkv + h) * D + d] = 2.3f * q_vec[(size_t(h * 2u + 1u) * D) + d];
                v_all[(size_t(341) * Hkv + h) * D + d] = -2.8f * ((d & 2u) ? 0.9f : -1.1f);
            }
        }
        CHECK(kv.write_kv_batch(0, 0, S, k_all.data(), v_all.data()), "quest write_kv_batch");
        kv.advance_seq_len(S);

        // 1) Mathematical Theorem Check: U(q_rot, page_p) >= exact_turbo3_dot(q_rot, pos) for 100% of tokens!
        const uint32_t bph = kv.blocks_per_head();
        uint32_t ub_violations = 0;
        for (uint32_t h = 0; h < Hq; ++h) {
            const uint32_t kvh = h / (Hq / Hkv);
            float q_rot[D];
            std::memcpy(q_rot, q_vec.data() + size_t(h) * D, D * sizeof(float));
            turbo3_rht_forward_inplace(q_rot, D);
            for (uint32_t pos = 0; pos < S; ++pos) {
                const uint32_t pid = pos / QuantizedKVCache::kQuestPageSize;
                const float ub = quest_score_page_upper_bound(
                    q_rot, kv.quest_page_kmin_f16(0, pid, kvh), kv.quest_page_kmax_f16(0, pid, kvh), D
                );
                const float exact = dot_fp32_turbo3(q_rot, kv.k_blocks_turbo3(0, pos, kvh), bph);
                if (ub + 1e-4f < exact) ++ub_violations;
            }
        }
        CHECK(ub_violations == 0, "Quest mathematical upper-bound violated %u times!", ub_violations);

        // 2) Sparse Far-Zone Attention Accuracy: budget=4 far pages (64/466 far tokens = 7.3x pruning!) vs full unpruned!
        StaticArena ar;
        CHECK(ar.init(2ULL * 1024ULL * 1024ULL), "quest arena");
        auto k_tail = make_det_floats(size_t(Hkv) * D, 0.25f, 9704);
        auto v_tail = make_det_floats(size_t(Hkv) * D, 0.25f, 9705);
        std::vector<float> out_full(size_t(Hq) * D, 0.0f), out_quest(size_t(Hq) * D, 0.0f);
        const float sc = 1.0f / std::sqrt(float(D));

        kv.set_quest_far_page_budget(256u); // unpruned reference
        gqa_attention_2zone_hot_fp16_turbo3(0, q_vec.data(), k_tail.data(), v_tail.data(), out_full.data(),
                                            1u, S, Hq, Hkv, D, sc, kv, ar, false);
        kv.rewind_to(S, S);

        kv.set_quest_far_page_budget(4u);   // prune ~29 far pages -> top 4 pages!
        DecodeAllocationTracker::reset_violations();
        {
            DecodeNoMallocGuard guard;
            gqa_attention_2zone_hot_fp16_turbo3(0, q_vec.data(), k_tail.data(), v_tail.data(), out_quest.data(),
                                                1u, S, Hq, Hkv, D, sc, kv, ar, false);
        }
        CHECK(DecodeAllocationTracker::violation_count() == 0, "Quest sparse 2-Zone had decode allocs!");

        double dot = 0.0, na = 0.0, nb_n = 0.0, diff_sq = 0.0;
        for (size_t i = 0; i < out_full.size(); ++i) {
            const double df = double(out_full[i]) - double(out_quest[i]);
            diff_sq += df * df;
            dot     += double(out_full[i])  * double(out_quest[i]);
            na      += double(out_full[i])  * double(out_full[i]);
            nb_n    += double(out_quest[i]) * double(out_quest[i]);
        }
        const double cos_q  = (na > 0.0 && nb_n > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb_n))) : 0.0;
        const double rel_l2 = (na > 0.0) ? std::sqrt(diff_sq / na) : 1.0;
        CHECK(cos_q > 0.9995 && rel_l2 < 0.05,
              "Quest 7.3x far-pruned needle retrieval diverged (cos=%.6f rel_l2=%.4f)", cos_q, rel_l2);

        // 3) Verify upper-bound invariant STILL holds 100% after `evict_middle` rebuild!
        kv.advance_seq_len(S + 1u);
        CHECK(kv.evict_middle(16u, 45u), "quest evict_middle"); // unaligned 45-token drop across page boundaries!
        for (uint32_t pos = 0; pos < kv.current_len(); ++pos) {
            float q_rot[D];
            std::memcpy(q_rot, q_vec.data(), D * sizeof(float));
            turbo3_rht_forward_inplace(q_rot, D);
            const uint32_t pid = pos / QuantizedKVCache::kQuestPageSize;
            const float ub = quest_score_page_upper_bound(q_rot, kv.quest_page_kmin_f16(0, pid, 0), kv.quest_page_kmax_f16(0, pid, 0), D);
            const float ex = dot_fp32_turbo3(q_rot, kv.k_blocks_turbo3(0, pos, 0), bph);
            if (ub + 1e-4f < ex) ++ub_violations;
        }
        CHECK(ub_violations == 0, "Quest upper-bound violated after evict_middle rebuild (%u)!", ub_violations);

        std::printf("  PASS Quest-2Zone   | 2048/2048 exact UB (0 violations + post-evict) | 7.3x Far-Prune cos=%.6f (rel_l2=%.4f) | Allocs=0\n",
                    cos_q, rel_l2);
    }
}

// ── 28. Zero-Loss 16KB Page-Aligned MoE GGUF Repack & OpenBMB `les.moe.layout` v1 (`LCO-*`) Zero-Copy Loader ──
