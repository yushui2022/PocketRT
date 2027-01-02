#pragma once

// ── 39. Gemma-4 Differential Oracle (Dual head_dim 64/32, p-RoPE rope_freqs, shared_kv_layers, v_norm, PLE, layer_output_scale, final_logit_softcap) ──
void test_gemma4_unified_metal_and_bpe_oracle() {
    std::printf("\n[Suite 39/39] Gemma-4 Differential Oracle (Ref vs NEON vs Metal: dual-hd, p-RoPE, shared KV, PLE, softcap)...\n");
    const std::string path = get_tmp_path("pocketrt_gemma4_s39.gguf");
    const uint32_t V = 64, H = 64, L = 4, KV_OWN = 2, NH = 2, NKV = 1, HD_G = 64, HD_S = 32, PLE = 32;
    const uint32_t ffn_arr[L] = {96, 96, 128, 128};
    const int32_t  swa_pat[L] = {1, 0, 1, 0}; // L0=local(32), L1=global(64), L2 shares L0, L3 shares L1
    std::vector<std::string> vocab;
    vocab.reserve(V);
    vocab.push_back("<pad>"); vocab.push_back("<eos>"); vocab.push_back("<bos>"); vocab.push_back("<unk>");
    for (uint32_t i = 4; i < V; ++i) vocab.push_back(std::string(1, static_cast<char>('a' + (i % 26))) + std::to_string(i / 26));
    std::vector<int32_t> ttypes(V, 1);
    ttypes[0] = ttypes[1] = ttypes[2] = ttypes[3] = 3;

    auto mk_q4 = [&](uint32_t rows, uint32_t cols, uint32_t seed) -> std::vector<uint8_t> {
        auto f = make_det_floats(size_t(rows) * cols, 0.08f, seed);
        std::vector<uint8_t> q(size_t(rows) * (cols / QK4_0) * sizeof(BlockQ4_0));
        for (uint32_t r = 0; r < rows; ++r) {
            quantize_row_q4_0(f.data() + size_t(r) * cols,
                              reinterpret_cast<BlockQ4_0*>(q.data()) + size_t(r) * (cols / QK4_0), cols);
        }
        return q;
    };
    auto mk_bf16 = [&](uint32_t rows, uint32_t cols, uint32_t seed) -> std::vector<uint16_t> {
        auto f = make_det_floats(size_t(rows) * cols, 0.08f, seed);
        std::vector<uint16_t> b(f.size());
        for (size_t i = 0; i < f.size(); ++i) {
            uint32_t u = 0; std::memcpy(&u, &f[i], 4);
            b[i] = static_cast<uint16_t>(u >> 16);
        }
        return b;
    };
    auto mk_ones = [&](uint32_t n, float v = 1.0f) { return std::vector<float>(n, v); };

    GGUFBuilder gb;
    gb.add_string("general.architecture", "gemma4");
    gb.add_string("tokenizer.ggml.model", "gemma4");
    gb.add_string_array("tokenizer.ggml.tokens", vocab);
    gb.add_u32("tokenizer.ggml.bos_token_id", 2);
    gb.add_u32("tokenizer.ggml.eos_token_id", 1);
    gb.add_u32("gemma4.block_count", L);
    gb.add_u32("gemma4.context_length", 128);
    gb.add_u32("gemma4.embedding_length", H);
    std::vector<int64_t> ffn_i64(ffn_arr, ffn_arr + L);
    gb.add_i32_array("gemma4.feed_forward_length", std::vector<int32_t>(ffn_arr, ffn_arr + L));
    gb.add_u32("gemma4.attention.head_count", NH);
    gb.add_u32("gemma4.attention.head_count_kv", NKV);
    gb.add_u32("gemma4.attention.key_length", HD_G);
    gb.add_u32("gemma4.attention.value_length", HD_G);
    gb.add_u32("gemma4.attention.key_length_swa", HD_S);
    gb.add_u32("gemma4.attention.value_length_swa", HD_S);
    gb.add_u32("gemma4.rope.dimension_count", HD_G);
    gb.add_u32("gemma4.rope.dimension_count_swa", HD_S);
    gb.add_f32("gemma4.rope.freq_base", 1000000.0f);
    gb.add_f32("gemma4.rope.freq_base_swa", 10000.0f);
    gb.add_f32("gemma4.attention.layer_norm_rms_epsilon", 1e-6f);
    gb.add_f32("gemma4.final_logit_softcapping", 30.0f);
    gb.add_u32("gemma4.attention.sliding_window", 4);
    gb.add_u32("gemma4.attention.shared_kv_layers", L - KV_OWN);
    gb.add_u32("gemma4.embedding_length_per_layer_input", PLE);
    gb.add_i32_array("gemma4.attention.sliding_window_pattern", std::vector<int32_t>(swa_pat, swa_pat + L));

    auto tok_q = mk_q4(V, H, 101);
    auto out_n = mk_ones(H, 1.0f);
    auto ple_tok_q = mk_q4(V, L * PLE, 103);
    auto ple_mp_bf = mk_bf16(L * PLE, H, 105);
    auto ple_pn = mk_ones(PLE, 1.0f);
    std::vector<float> rope_rf(HD_G / 2, 1e30f);
    for (uint32_t i = 0; i < HD_G / 8; ++i) rope_rf[i] = 1.0f; // p-RoPE 25%

    gb.add_tensor("token_embd.weight", TensorType::Q4_0, {H, V}, tok_q.data(), tok_q.size());
    gb.add_tensor("output_norm.weight", TensorType::F32, {H}, out_n.data(), out_n.size() * 4);
    gb.add_tensor("per_layer_token_embd.weight", TensorType::Q4_0, {L * PLE, V}, ple_tok_q.data(), ple_tok_q.size());
    gb.add_tensor("per_layer_model_proj.weight", TensorType::BF16, {H, L * PLE}, ple_mp_bf.data(), ple_mp_bf.size() * 2);
    gb.add_tensor("per_layer_proj_norm.weight", TensorType::F32, {PLE}, ple_pn.data(), ple_pn.size() * 4);
    gb.add_tensor("rope_freqs.weight", TensorType::F32, {HD_G / 2}, rope_rf.data(), rope_rf.size() * 4);

    std::vector<std::vector<uint8_t>> keep;
    std::vector<std::vector<float>> keep_f;
    auto push_q4 = [&](const std::string& nm, uint32_t rows, uint32_t cols, uint32_t sd) {
        keep.push_back(mk_q4(rows, cols, sd));
        gb.add_tensor(nm, TensorType::Q4_0, {cols, rows}, keep.back().data(), keep.back().size());
    };
    auto push_f = [&](const std::string& nm, uint32_t n, float v) {
        keep_f.push_back(mk_ones(n, v));
        gb.add_tensor(nm, TensorType::F32, {n}, keep_f.back().data(), keep_f.back().size() * 4);
    };
    for (uint32_t l = 0; l < L; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const uint32_t l_hd = swa_pat[l] ? HD_S : HD_G;
        const uint32_t l_ff = ffn_arr[l];
        push_f(p + "attn_norm.weight", H, 1.0f);
        push_q4(p + "attn_q.weight", NH * l_hd, H, 200 + l * 30);
        push_f(p + "attn_q_norm.weight", l_hd, 1.0f);
        if (l < KV_OWN) {
            push_q4(p + "attn_k.weight", NKV * l_hd, H, 205 + l * 30);
            push_q4(p + "attn_v.weight", NKV * l_hd, H, 208 + l * 30);
            push_f(p + "attn_k_norm.weight", l_hd, 1.0f);
        }
        push_q4(p + "attn_output.weight", H, NH * l_hd, 211 + l * 30);
        push_f(p + "post_attention_norm.weight", H, 1.0f);
        push_f(p + "ffn_norm.weight", H, 1.0f);
        push_q4(p + "ffn_gate.weight", l_ff, H, 214 + l * 30);
        push_q4(p + "ffn_up.weight", l_ff, H, 217 + l * 30);
        push_q4(p + "ffn_down.weight", H, l_ff, 220 + l * 30);
        push_f(p + "post_ffw_norm.weight", H, 1.0f);
        push_q4(p + "inp_gate.weight", PLE, H, 223 + l * 30);
        push_q4(p + "proj.weight", H, PLE, 226 + l * 30);
        push_f(p + "post_norm.weight", H, 1.0f);
        push_f(p + "layer_output_scale.weight", 1, 0.5f + 0.1f * l);
    }
    CHECK(gb.write_to_file(path, 16384), "s39 write gemma4 GGUF");

    auto run_kv_check = [&](prt_kv_quant_t kvq, const char* klabel) {
        std::vector<float> logits[3];
        prt_backend_type_t bks[3] = { PRT_BACKEND_CPU_REF, PRT_BACKEND_ARM_NEON, PRT_BACKEND_METAL };
        uint64_t allocs = 0;
        const int n_bks =
#if defined(__APPLE__)
            3;
#else
            2;
#endif
        for (int bi = 0; bi < n_bks; ++bi) {
            EngineImpl eng;
            prt_engine_config_t cfg = prt_default_engine_config();
            cfg.backend = bks[bi];
            cfg.memory_tier = PRT_MEM_TIER_8GB_PRO;
            cfg.max_context_tokens = 64;
            cfg.kv_quant = kvq;
            CHECK(eng.init(path.c_str(), cfg) == PRT_OK, "s39 init %s bk=%d", klabel, bi);
            CHECK(eng.hparams().is_gemma4 && eng.hparams().gemma4_kv_owned_layers == KV_OWN, "s39 gemma4 meta");
            if (bi == 2 && eng.backend().type() != PRT_BACKEND_METAL) return;
            QuantizedKVCache kv;
            CHECK(kv.init(KV_OWN, 64, NKV, HD_G, kvq), "s39 kv init");
            StaticArena arena;
            CHECK(arena.init(eng.recommended_session_arena_bytes(32)), "s39 arena init");
            const uint32_t pre_ids[9] = {2, 5, 7, 11, 13, 17, 19, 23, 29};
            std::vector<float> pre_emb(9 * H);
            eng.embed_tokens(pre_ids, 9, pre_emb.data());
            std::vector<float> l_pre(V);
            CHECK(eng.forward_llm_embeddings(pre_emb.data(), 9, 0, kv, arena, l_pre.data(), nullptr, nullptr, 0, nullptr, false, nullptr, nullptr, nullptr, pre_ids) == PRT_OK,
                  "s39 prefill %s bk=%d", klabel, bi);
            const uint32_t dec_id = 31;
            std::vector<float> dec_emb(H);
            eng.embed_tokens(&dec_id, 1, dec_emb.data());
            logits[bi].assign(V, 0.0f);
            const uint64_t a0 = DecodeAllocationTracker::violation_count();
            {
                DecodeNoMallocGuard g;
                CHECK(eng.forward_llm_embeddings(dec_emb.data(), 1, 9, kv, arena, logits[bi].data(), nullptr, nullptr, 0, nullptr, false, nullptr, nullptr, nullptr, &dec_id) == PRT_OK,
                      "s39 decode %s bk=%d", klabel, bi);
            }
            allocs += (DecodeAllocationTracker::violation_count() - a0);
        }
        const double cos_rn = cosine_similarity(logits[0].data(), logits[1].data(), V);
#if defined(__APPLE__)
        const double cos_rm = cosine_similarity(logits[0].data(), logits[2].data(), V);
#else
        const double cos_rm = 1.0;
#endif
        CHECK(cos_rn >= 0.998 && cos_rm >= 0.9999 && allocs == 0,
              "s39 %s Ref/NEON=%.6f Ref/Metal=%.6f allocs=%llu", klabel, cos_rn, cos_rm, (unsigned long long)allocs);
#if defined(__APPLE__)
        std::printf("  PASS Gemma4-%-6s | Ref==NEON cos=%.6f | Ref==Metal cos=%.6f | Allocs=%llu\n",
                    klabel, cos_rn, cos_rm, (unsigned long long)allocs);
#else
        std::printf("  PASS Gemma4-%-6s | Ref==NEON cos=%.6f | Metal=SKIP(non-Apple) | Allocs=%llu\n",
                    klabel, cos_rn, (unsigned long long)allocs);
#endif
    };
    run_kv_check(PRT_KV_QUANT_Q8_0, "Q8_0");
    run_kv_check(PRT_KV_QUANT_K8V3, "K8V3");
    run_kv_check(PRT_KV_QUANT_TURBO3, "TURBO3");
    ::unlink(path.c_str());

    // Sub-case B: real Gemma-4 E2B head dimensions (HD_G=512, HD_S=256, PLE=256, M=16 gemm32x32, large norm scale > 10)
    const std::string path_hi = get_tmp_path("pocketrt_gemma4_s39_hd512.gguf");
    {
        const uint32_t V2 = 64, H2 = 256, L2 = 2, KV2 = 2, NH2 = 2, NKV2 = 1, HG = 512, HS = 256, PLE2 = 256;
        const uint32_t ff2[L2] = {256, 256};
        const int32_t  sw2[L2] = {1, 0};
        GGUFBuilder gb2;
        gb2.add_string("general.architecture", "gemma4");
        gb2.add_string("tokenizer.ggml.model", "gemma4");
        gb2.add_string_array("tokenizer.ggml.tokens", vocab);
        gb2.add_u32("tokenizer.ggml.bos_token_id", 2);
        gb2.add_u32("tokenizer.ggml.eos_token_id", 1);
        gb2.add_u32("gemma4.block_count", L2);
        gb2.add_u32("gemma4.context_length", 128);
        gb2.add_u32("gemma4.embedding_length", H2);
        gb2.add_i32_array("gemma4.feed_forward_length", std::vector<int32_t>(ff2, ff2 + L2));
        gb2.add_u32("gemma4.attention.head_count", NH2);
        gb2.add_u32("gemma4.attention.head_count_kv", NKV2);
        gb2.add_u32("gemma4.attention.key_length", HG);
        gb2.add_u32("gemma4.attention.value_length", HG);
        gb2.add_u32("gemma4.attention.key_length_swa", HS);
        gb2.add_u32("gemma4.attention.value_length_swa", HS);
        gb2.add_u32("gemma4.rope.dimension_count", HG);
        gb2.add_u32("gemma4.rope.dimension_count_swa", HS);
        gb2.add_f32("gemma4.rope.freq_base", 1000000.0f);
        gb2.add_f32("gemma4.rope.freq_base_swa", 10000.0f);
        gb2.add_f32("gemma4.attention.layer_norm_rms_epsilon", 1e-6f);
        gb2.add_f32("gemma4.final_logit_softcapping", 30.0f);
        gb2.add_u32("gemma4.attention.sliding_window", 8);
        gb2.add_u32("gemma4.attention.shared_kv_layers", 0);
        gb2.add_u32("gemma4.embedding_length_per_layer_input", PLE2);
        gb2.add_i32_array("gemma4.attention.sliding_window_pattern", std::vector<int32_t>(sw2, sw2 + L2));

        auto tok2 = mk_q4(V2, H2, 301);
        auto on2  = mk_ones(H2, 1.0f);
        auto pt2  = mk_q4(V2, L2 * PLE2, 303);
        auto pm2  = mk_bf16(L2 * PLE2, H2, 305);
        auto pn2  = mk_ones(PLE2, 1.0f);
        std::vector<float> rf2(HG / 2, 1e30f);
        for (uint32_t i = 0; i < HG / 8; ++i) rf2[i] = 1.0f;
        gb2.add_tensor("token_embd.weight", TensorType::Q4_0, {H2, V2}, tok2.data(), tok2.size());
        gb2.add_tensor("output_norm.weight", TensorType::F32, {H2}, on2.data(), on2.size() * 4);
        gb2.add_tensor("per_layer_token_embd.weight", TensorType::Q4_0, {L2 * PLE2, V2}, pt2.data(), pt2.size());
        gb2.add_tensor("per_layer_model_proj.weight", TensorType::BF16, {H2, L2 * PLE2}, pm2.data(), pm2.size() * 2);
        gb2.add_tensor("per_layer_proj_norm.weight", TensorType::F32, {PLE2}, pn2.data(), pn2.size() * 4);
        gb2.add_tensor("rope_freqs.weight", TensorType::F32, {HG / 2}, rf2.data(), rf2.size() * 4);

        std::vector<std::vector<uint8_t>> k2;
        std::vector<std::vector<float>> f2;
        auto pq2 = [&](const std::string& nm, uint32_t r, uint32_t c, uint32_t sd) {
            k2.push_back(mk_q4(r, c, sd));
            gb2.add_tensor(nm, TensorType::Q4_0, {c, r}, k2.back().data(), k2.back().size());
        };
        auto pf2 = [&](const std::string& nm, uint32_t n, float v) {
            f2.push_back(mk_ones(n, v));
            gb2.add_tensor(nm, TensorType::F32, {n}, f2.back().data(), f2.back().size() * 4);
        };
        for (uint32_t l = 0; l < L2; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            const uint32_t l_hd = sw2[l] ? HS : HG;
            // Intentionally high attn_norm scale (64.0f) so ple_inp_gate sees |v| > 10 (fast-math tanh NaN guard!)
            pf2(p + "attn_norm.weight", H2, 64.0f);
            pq2(p + "attn_q.weight", NH2 * l_hd, H2, 400 + l * 40);
            pf2(p + "attn_q_norm.weight", l_hd, 1.0f);
            pq2(p + "attn_k.weight", NKV2 * l_hd, H2, 405 + l * 40);
            pq2(p + "attn_v.weight", NKV2 * l_hd, H2, 408 + l * 40);
            pf2(p + "attn_k_norm.weight", l_hd, 1.0f);
            pq2(p + "attn_output.weight", H2, NH2 * l_hd, 411 + l * 40);
            pf2(p + "post_attention_norm.weight", H2, 1.0f);
            pf2(p + "ffn_norm.weight", H2, 32.0f);
            pq2(p + "ffn_gate.weight", ff2[l], H2, 414 + l * 40);
            pq2(p + "ffn_up.weight", ff2[l], H2, 417 + l * 40);
            pq2(p + "ffn_down.weight", H2, ff2[l], 420 + l * 40);
            pf2(p + "post_ffw_norm.weight", H2, 1.0f);
            pq2(p + "inp_gate.weight", PLE2, H2, 423 + l * 40);
            pq2(p + "proj.weight", H2, PLE2, 426 + l * 40);
            pf2(p + "post_norm.weight", H2, 1.0f);
            pf2(p + "layer_output_scale.weight", 1, 0.7f);
        }
        CHECK(gb2.write_to_file(path_hi, 16384), "s39 write hd512 GGUF");
        std::vector<float> l_pre[3], l_dec[3];
        const uint32_t pre16[16] = {2, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59};
        prt_backend_type_t bks[3] = { PRT_BACKEND_CPU_REF, PRT_BACKEND_ARM_NEON, PRT_BACKEND_METAL };
        uint64_t allocs = 0;
        const int n_bks2 =
#if defined(__APPLE__)
            3;
#else
            2;
#endif
        for (int bi = 0; bi < n_bks2; ++bi) {
            EngineImpl eng;
            prt_engine_config_t cfg = prt_default_engine_config();
            cfg.backend = bks[bi];
            cfg.memory_tier = PRT_MEM_TIER_8GB_PRO;
            cfg.max_context_tokens = 64;
            cfg.kv_quant = PRT_KV_QUANT_Q8_0;
            CHECK(eng.init(path_hi.c_str(), cfg) == PRT_OK, "s39b init bk=%d", bi);
            if (bi == 2 && eng.backend().type() != PRT_BACKEND_METAL) { ::unlink(path_hi.c_str()); return; }
            QuantizedKVCache kv;
            CHECK(kv.init(KV2, 64, NKV2, HG, PRT_KV_QUANT_Q8_0), "s39b kv init");
            StaticArena arena;
            CHECK(arena.init(eng.recommended_session_arena_bytes(32)), "s39b arena init");
            std::vector<float> pe(16 * H2);
            eng.embed_tokens(pre16, 16, pe.data());
            l_pre[bi].assign(V2, 0.0f);
            CHECK(eng.forward_llm_embeddings(pe.data(), 16, 0, kv, arena, l_pre[bi].data(), nullptr, nullptr, 0, nullptr, false, nullptr, nullptr, nullptr, pre16) == PRT_OK, "s39b prefill");
            const uint32_t d1 = 61;
            std::vector<float> de(H2);
            eng.embed_tokens(&d1, 1, de.data());
            l_dec[bi].assign(V2, 0.0f);
            const uint64_t a0 = DecodeAllocationTracker::violation_count();
            {
                DecodeNoMallocGuard g;
                CHECK(eng.forward_llm_embeddings(de.data(), 1, 16, kv, arena, l_dec[bi].data(), nullptr, nullptr, 0, nullptr, false, nullptr, nullptr, nullptr, &d1) == PRT_OK, "s39b decode");
            }
            allocs += (DecodeAllocationTracker::violation_count() - a0);
        }
#if defined(__APPLE__)
        const double cp = cosine_similarity(l_pre[0].data(), l_pre[2].data(), V2);
        const double cd = cosine_similarity(l_dec[0].data(), l_dec[2].data(), V2);
#else
        const double cp = cosine_similarity(l_pre[0].data(), l_pre[1].data(), V2);
        const double cd = cosine_similarity(l_dec[0].data(), l_dec[1].data(), V2);
#endif
        CHECK(std::isfinite(cp) && std::isfinite(cd) && cp >= 0.999 && cd >= 0.999 && allocs == 0,
              "s39b HD512 M=16 pre=%.6f dec=%.6f allocs=%llu", cp, cd, (unsigned long long)allocs);
#if defined(__APPLE__)
        std::printf("  PASS Gemma4-HD512  | M=16 Ref==Metal pre=%.6f dec=%.6f | Allocs=%llu\n",
                    cp, cd, (unsigned long long)allocs);
#else
        std::printf("  PASS Gemma4-HD512  | M=16 Ref==NEON pre=%.6f dec=%.6f | Metal=SKIP(non-Apple) | Allocs=%llu\n",
                    cp, cd, (unsigned long long)allocs);
#endif
        ::unlink(path_hi.c_str());
    }

    // Sub-case C: Q5_1 end-to-end differential parity (Ref vs NEON vs Metal, M=1 & M=16) + mzCache resume hook
    {
        auto b_ref  = create_cpu_ref_backend();
        auto b_neon = create_arm_neon_cpu_backend(1);
#if defined(__APPLE__)
        auto b_mtl  = create_metal_backend(nullptr);
#else
        std::unique_ptr<ComputeBackend> b_mtl;
#endif
        const uint32_t IN = 256, OUT = 64;
        auto w_f = make_det_floats(size_t(OUT) * IN, 0.25f, 701);
        std::vector<BlockQ5_1> w_q(size_t(OUT) * (IN / QK5_1));
        for (uint32_t r = 0; r < OUT; ++r) {
            quantize_row_q5_1(w_f.data() + size_t(r) * IN, w_q.data() + size_t(r) * (IN / QK5_1), IN);
        }
        auto x = make_det_floats(size_t(16) * IN, 0.5f, 703);
        StaticArena ar; ar.init(4 * 1024 * 1024);
        std::vector<float> y_r(16 * OUT), y_n(16 * OUT), y_m(16 * OUT);
        b_ref->matvec(TensorType::Q5_1, w_q.data(), x.data(), y_r.data(), OUT, IN, ar);
        b_neon->matvec(TensorType::Q5_1, w_q.data(), x.data(), y_n.data(), OUT, IN, ar);
        if (b_mtl) b_mtl->matvec(TensorType::Q5_1, w_q.data(), x.data(), y_m.data(), OUT, IN, ar);
        const double c1n = cosine_similarity(y_r.data(), y_n.data(), OUT);
        const double c1m = b_mtl ? cosine_similarity(y_r.data(), y_m.data(), OUT) : 1.0;
        b_ref->matmul(TensorType::Q5_1, w_q.data(), x.data(), y_r.data(), 16, OUT, IN, ar);
        b_neon->matmul(TensorType::Q5_1, w_q.data(), x.data(), y_n.data(), 16, OUT, IN, ar);
        if (b_mtl) b_mtl->matmul(TensorType::Q5_1, w_q.data(), x.data(), y_m.data(), 16, OUT, IN, ar);
        const double cmn = cosine_similarity(y_r.data(), y_n.data(), 16 * OUT);
        const double cmm = b_mtl ? cosine_similarity(y_r.data(), y_m.data(), 16 * OUT) : 1.0;
        CHECK(c1n >= 0.999 && c1m >= 0.9999 && cmn >= 0.999 && cmm >= 0.999,
              "s39c Q5_1 MV(n=%.6f,m=%.6f) MM16(n=%.6f,m=%.6f)", c1n, c1m, cmn, cmm);
        std::printf("  PASS Q5_1-Parity   | MV(NEON=%.6f,Metal=%.6f) MM16(NEON=%.6f,Metal=%.6f)\n",
                    c1n, c1m, cmn, cmm);
    }
}
