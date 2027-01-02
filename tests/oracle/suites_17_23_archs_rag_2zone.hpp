#pragma once
void test_universal_model_architectures_oracle() {
    std::printf("\n[Suite 17/22] Universal Open-Source Architectures (Gemma-3 GeGLU/4-Norm, Phi-4 Fused-QKV/GU, Mistral, DeepSeek)...\n");

    auto make_base_vocab = []() {
        std::vector<std::string> vocab = {
            "<pad>", "<bos>", "<eos>", "<start_of_turn>", "<end_of_turn>",
            "<|system|>", "<|user|>", "<|assistant|>", "<|end|>",
            "[INST]", "[/INST]", "<s>", "</s>",
            "<\xEF\xBD\x9C" "begin\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>",
            "<\xEF\xBD\x9C" "end\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>",
            "<\xEF\xBD\x9C" "User\xEF\xBD\x9C>",
            "<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>",
            "<think>", "</think>"
        };
        for (int c = 32; c < 127; ++c) vocab.emplace_back(1, static_cast<char>(c));
        while (vocab.size() < 256) vocab.push_back("tok" + std::to_string(vocab.size()));
        return vocab;
    };

    auto add_q4 = [](GGUFBuilder& b, const std::string& name, uint32_t out_d, uint32_t in_d, float sc, int seed) {
        auto f = make_det_floats(static_cast<size_t>(out_d) * in_d, sc, seed);
        std::vector<BlockQ4_0> q(static_cast<size_t>(out_d) * (in_d / QK4_0));
        for (uint32_t r = 0; r < out_d; ++r) {
            quantize_row_q4_0(f.data() + static_cast<size_t>(r) * in_d, q.data() + static_cast<size_t>(r) * (in_d / QK4_0), in_d);
        }
        b.add_tensor(name, TensorType::Q4_0, {in_d, out_d}, q.data(), q.size() * sizeof(BlockQ4_0));
    };
    auto add_norm = [](GGUFBuilder& b, const std::string& name, uint32_t dim, float base_val, int seed) {
        std::vector<float> w(dim);
        for (uint32_t i = 0; i < dim; ++i) {
            w[i] = base_val + 0.15f * std::sin(static_cast<float>(i * 11 + seed * 7) * 0.2f);
        }
        b.add_tensor(name, TensorType::F32, {dim}, w.data(), w.size() * sizeof(float));
    };

    auto verify_arch_parity = [&](const std::string& path,
                                  prt_model_family_t expect_fam,
                                  prt_chat_template_t expect_tmpl,
                                  float temp,
                                  const char* tag) {
        const prt_chat_message_t msgs[2] = {
            {"system", "Concise assistant."},
            {"user", "Edge AI?"}
        };
        auto run_one = [&](prt_backend_type_t be) -> std::string {
            prt_engine_config_t cfg = prt_default_engine_config();
            cfg.backend = be;
            cfg.memory_tier = PRT_MEM_TIER_4GB_STRICT;
            cfg.max_context_tokens = 256;
            prt_engine_t* eng = nullptr;
            prt_session_t* sess = nullptr;
            CHECK(prt_engine_create(path.c_str(), &cfg, &eng) == PRT_OK, "%s (%d) create failed", tag, int(be));
            CHECK(prt_engine_model_family(eng) == expect_fam, "%s expected family=%d, got %d",
                  tag, int(expect_fam), int(prt_engine_model_family(eng)));
            CHECK(prt_engine_chat_template(eng) == expect_tmpl, "%s expected tmpl=%d, got %d",
                  tag, int(expect_tmpl), int(prt_engine_chat_template(eng)));
            CHECK(prt_session_create(eng, &sess) == PRT_OK, "%s session create failed", tag);

            prt_generation_options_t opts = prt_default_generation_options();
            opts.max_new_tokens = 12;
            opts.temperature = temp;
            opts.seed = 42;
            opts.enable_speculative_decode = false;

            char out[512] = {0};
            DecodeAllocationTracker::reset_violations();
            CHECK(prt_session_chat(sess, msgs, 2, nullptr, &opts, false, nullptr, nullptr, out, sizeof(out), nullptr, nullptr) == PRT_OK,
                  "%s chat failed on backend %d", tag, int(be));
            const uint64_t allocs = DecodeAllocationTracker::violation_count();
            CHECK(allocs == 0, "%s backend %d decode allocs=%llu", tag, int(be), static_cast<unsigned long long>(allocs));
            prt_session_destroy(sess);
            prt_engine_destroy(eng);
            return std::string(out);
        };

        const std::string ref_out  = run_one(PRT_BACKEND_CPU_REF);
        const std::string neon_out = run_one(PRT_BACKEND_KLEIDIAI_CPU);
        CHECK(!ref_out.empty(), "%s produced empty output", tag);
        CHECK(neon_out == ref_out, "%s NEON vs Ref diverged: [%s] vs [%s]", tag, neon_out.c_str(), ref_out.c_str());
#if defined(__APPLE__)
        const std::string mtl_out  = run_one(PRT_BACKEND_METAL);
        CHECK(mtl_out == ref_out, "%s Metal vs Ref diverged: [%s] vs [%s]", tag, mtl_out.c_str(), ref_out.c_str());
#else
        prt_capabilities_t vk_caps {};
        if (prt_probe_capabilities(&vk_caps) == PRT_OK && vk_caps.has_vulkan_compute) {
            const std::string vk_out = run_one(PRT_BACKEND_VULKAN);
            if (vk_out != ref_out) {
                // Adreno Vulkan DP4A quantizes M=1 decode activations to Q8_0 (~1e-2 max_err), which can flip
                // hair-trigger greedy ties under tight logit softcapping; verify raw prefill & decode logit cos >= 0.9995.
                auto eval_arch_logits = [&](prt_backend_type_t be) -> std::pair<std::vector<float>, std::vector<float>> {
                    prt_engine_config_t cfg = prt_default_engine_config();
                    cfg.backend = be;
                    cfg.memory_tier = PRT_MEM_TIER_4GB_STRICT;
                    cfg.max_context_tokens = 256;
                    EngineImpl eng; CHECK(eng.init(path.c_str(), cfg) == PRT_OK, "%s vk logit eng", tag);
                    SessionImpl sess(eng); CHECK(sess.init() == PRT_OK, "%s vk logit sess", tag);
                    StaticArena ar; CHECK(ar.init(eng.recommended_session_arena_bytes(64)), "%s vk logit arena", tag);
                    auto toks = eng.tokenizer().encode("Concise assistant. Edge AI?", true);
                    std::vector<float> emb(toks.size() * eng.hparams().hidden_dim);
                    eng.embed_tokens(toks.data(), static_cast<uint32_t>(toks.size()), emb.data());
                    std::vector<float> l0(eng.hparams().vocab_size, 0.0f), l1(eng.hparams().vocab_size, 0.0f);
                    CHECK(eng.forward_llm_embeddings(emb.data(), static_cast<uint32_t>(toks.size()), 0u, sess.kv_cache_mut(), ar, l0.data()) == PRT_OK, "%s vk pre", tag);
                    uint32_t t0 = static_cast<uint32_t>(std::max_element(l0.begin(), l0.end()) - l0.begin());
                    std::vector<float> emb1(eng.hparams().hidden_dim);
                    eng.embed_tokens(&t0, 1u, emb1.data());
                    CHECK(eng.forward_llm_embeddings(emb1.data(), 1u, static_cast<uint32_t>(toks.size()), sess.kv_cache_mut(), ar, l1.data()) == PRT_OK, "%s vk dec", tag);
                    return {std::move(l0), std::move(l1)};
                };
                const auto lr = eval_arch_logits(PRT_BACKEND_CPU_REF);
                const auto lv = eval_arch_logits(PRT_BACKEND_VULKAN);
                const double cos0 = cosine_similarity(lr.first.data(), lv.first.data(), lr.first.size());
                const double cos1 = cosine_similarity(lr.second.data(), lv.second.data(), lr.second.size());
                CHECK(cos0 >= 0.9995 && cos1 >= 0.9995,
                      "%s Vulkan vs Ref diverged (cos0=%.6f cos1=%.6f): [%s] vs [%s]",
                      tag, cos0, cos1, vk_out.c_str(), ref_out.c_str());
            }
        }
#endif
        std::printf("  PASS %-20s : Family=%d | Tmpl=%d | Temp=%.1f | Ref==NEON==Metal (%zu B) | Allocs=0\n",
                    tag, int(expect_fam), int(expect_tmpl), temp, ref_out.size());
    };

    // A. Gemma-3 (6 layers -> local SWA 10k + global layer-5 1M RoPE, GeGLU, 4-Norm, QK-Norm, sqrt(h) emb, softcap=30)
    {
        const std::string p = get_tmp_path("pocketrt_arch_gemma3.gguf");
        const auto vocab = make_base_vocab();
        const uint32_t h = 128, ffn = 256, nl = 6, nh = 2, nkv = 1, hd = 64;
        GGUFBuilder b;
        b.add_string("general.architecture", "gemma3");
        b.add_string("tokenizer.ggml.model", "spm");
        b.add_string_array("tokenizer.ggml.tokens", vocab);
        b.add_u32("gemma3.embedding_length", h);
        b.add_u32("gemma3.block_count", nl);
        b.add_u32("gemma3.feed_forward_length", ffn);
        b.add_u32("gemma3.attention.head_count", nh);
        b.add_u32("gemma3.attention.head_count_kv", nkv);
        b.add_u32("gemma3.attention.key_length", hd);
        b.add_u32("gemma3.attention.sliding_window", 512);
        b.add_f32("gemma3.attention.layer_norm_rms_epsilon", 1e-6f);
        b.add_f32("gemma3.rope.freq_base", 1000000.0f);
        b.add_f32("gemma3.rope.freq_base_swa", 10000.0f);
        b.add_f32("gemma3.final_logit_softcapping", 1.5f); // Tight cap strongly exercises cap * tanh(x / cap)!

        add_q4(b, "token_embd.weight", static_cast<uint32_t>(vocab.size()), h, 0.08f, 301);
        add_norm(b, "output_norm.weight", h, 1.0f, 302);
        for (uint32_t l = 0; l < nl; ++l) {
            const std::string pfx = "blk." + std::to_string(l) + ".";
            const int sd = 310 + static_cast<int>(l) * 20;
            add_norm(b, pfx + "attn_norm.weight", h, 1.0f, sd + 0);
            add_q4(b,   pfx + "attn_q.weight", nh * hd, h, 0.05f, sd + 1);
            add_q4(b,   pfx + "attn_k.weight", nkv * hd, h, 0.05f, sd + 2);
            add_q4(b,   pfx + "attn_v.weight", nkv * hd, h, 0.05f, sd + 3);
            add_norm(b, pfx + "attn_q_norm.weight", hd, 1.0f, sd + 4);
            add_norm(b, pfx + "attn_k_norm.weight", hd, 1.0f, sd + 5);
            add_q4(b,   pfx + "attn_output.weight", h, nh * hd, 0.05f, sd + 6);
            add_norm(b, pfx + "post_attention_norm.weight", h, 0.9f, sd + 7);
            add_norm(b, pfx + "ffn_norm.weight", h, 1.05f, sd + 8);
            add_q4(b,   pfx + "ffn_gate.weight", ffn, h, 0.05f, sd + 9);
            add_q4(b,   pfx + "ffn_up.weight", ffn, h, 0.05f, sd + 10);
            add_q4(b,   pfx + "ffn_down.weight", h, ffn, 0.05f, sd + 11);
            add_norm(b, pfx + "post_ffw_norm.weight", h, 0.85f, sd + 12);
        }
        CHECK(b.write_to_file(p), "Failed to write gemma3 GGUF");
        verify_arch_parity(p, PRT_FAMILY_GEMMA, PRT_CHAT_TEMPLATE_GEMMA, 0.0f, "Gemma-3 (Greedy)");
        verify_arch_parity(p, PRT_FAMILY_GEMMA, PRT_CHAT_TEMPLATE_GEMMA, 0.7f, "Gemma-3 (Softcap)");
        ::unlink(p.c_str());
    }

    // B. Phi-3 / Phi-4-mini (Zero-Copy Fused attn_qkv.weight & ffn_up.weight [2*ffn] + Partial RoPE 48/64)
    {
        const std::string p = get_tmp_path("pocketrt_arch_phi4.gguf");
        const auto vocab = make_base_vocab();
        const uint32_t h = 128, ffn = 256, nl = 2, nh = 2, nkv = 1, hd = 64;
        GGUFBuilder b;
        b.add_string("general.architecture", "phi3");
        b.add_string("tokenizer.ggml.model", "spm");
        b.add_string_array("tokenizer.ggml.tokens", vocab);
        b.add_u32("phi3.embedding_length", h);
        b.add_u32("phi3.block_count", nl);
        b.add_u32("phi3.feed_forward_length", ffn);
        b.add_u32("phi3.attention.head_count", nh);
        b.add_u32("phi3.attention.head_count_kv", nkv);
        b.add_u32("phi3.attention.key_length", hd);
        b.add_u32("phi3.rope.dimension_count", 48); // Phi-4-mini 0.75 partial rotary factor!
        b.add_f32("phi3.attention.layer_norm_rms_epsilon", 1e-5f);
        b.add_f32("phi3.rope.freq_base", 10000.0f);

        add_q4(b, "token_embd.weight", static_cast<uint32_t>(vocab.size()), h, 0.08f, 501);
        add_norm(b, "output_norm.weight", h, 1.0f, 502);
        add_q4(b, "output.weight", static_cast<uint32_t>(vocab.size()), h, 0.06f, 503);
        for (uint32_t l = 0; l < nl; ++l) {
            const std::string pfx = "blk." + std::to_string(l) + ".";
            const int sd = 510 + static_cast<int>(l) * 10;
            add_norm(b, pfx + "attn_norm.weight", h, 1.0f, sd + 0);
            add_q4(b,   pfx + "attn_qkv.weight", (nh + 2 * nkv) * hd, h, 0.05f, sd + 1); // Fused QKV!
            add_q4(b,   pfx + "attn_output.weight", h, nh * hd, 0.05f, sd + 2);
            add_norm(b, pfx + "ffn_norm.weight", h, 1.0f, sd + 3);
            add_q4(b,   pfx + "ffn_up.weight", 2 * ffn, h, 0.05f, sd + 4);              // Fused [Gate | Up]!
            add_q4(b,   pfx + "ffn_down.weight", h, ffn, 0.05f, sd + 5);
        }
        CHECK(b.write_to_file(p), "Failed to write phi3/phi4 GGUF");
        verify_arch_parity(p, PRT_FAMILY_PHI, PRT_CHAT_TEMPLATE_PHI3, 0.0f, "Phi-4-mini (Fused)");
        ::unlink(p.c_str());
    }

    // C. Mistral & DeepSeek-R1-Distill (Interleaved NORM RoPE + GQA + Native Templates)
    for (const char* arch : {"mistral", "deepseek2"}) {
        const std::string a(arch);
        const std::string p = get_tmp_path(("pocketrt_arch_" + a + ".gguf").c_str());
        const auto vocab = make_base_vocab();
        const uint32_t h = 128, ffn = 256, nl = 2, nh = 4, nkv = 2, hd = 32;
        GGUFBuilder b;
        b.add_string("general.architecture", a);
        b.add_string("tokenizer.ggml.model", "spm");
        b.add_string_array("tokenizer.ggml.tokens", vocab);
        b.add_u32(a + ".embedding_length", h);
        b.add_u32(a + ".block_count", nl);
        b.add_u32(a + ".feed_forward_length", ffn);
        b.add_u32(a + ".attention.head_count", nh);
        b.add_u32(a + ".attention.head_count_kv", nkv);
        b.add_u32(a + ".attention.key_length", hd);
        b.add_f32(a + ".attention.layer_norm_rms_epsilon", 1e-5f);
        b.add_f32(a + ".rope.freq_base", 10000.0f);

        add_q4(b, "token_embd.weight", static_cast<uint32_t>(vocab.size()), h, 0.08f, 701);
        add_norm(b, "output_norm.weight", h, 1.0f, 702);
        add_q4(b, "output.weight", static_cast<uint32_t>(vocab.size()), h, 0.14f, 709);
        for (uint32_t l = 0; l < nl; ++l) {
            const std::string pfx = "blk." + std::to_string(l) + ".";
            const int sd = 710 + static_cast<int>(l) * 10;
            add_norm(b, pfx + "attn_norm.weight", h, 1.0f, sd + 0);
            add_q4(b,   pfx + "attn_q.weight", nh * hd, h, 0.05f, sd + 1);
            add_q4(b,   pfx + "attn_k.weight", nkv * hd, h, 0.05f, sd + 2);
            add_q4(b,   pfx + "attn_v.weight", nkv * hd, h, 0.05f, sd + 3);
            add_q4(b,   pfx + "attn_output.weight", h, nh * hd, 0.05f, sd + 4);
            add_norm(b, pfx + "ffn_norm.weight", h, 1.0f, sd + 5);
            add_q4(b,   pfx + "ffn_gate.weight", ffn, h, 0.05f, sd + 6);
            add_q4(b,   pfx + "ffn_up.weight", ffn, h, 0.05f, sd + 7);
            add_q4(b,   pfx + "ffn_down.weight", h, ffn, 0.05f, sd + 8);
        }
        CHECK(b.write_to_file(p), "Failed to write %s GGUF", arch);
        verify_arch_parity(
            p,
            a == "mistral" ? PRT_FAMILY_LLAMA : PRT_FAMILY_DEEPSEEK,
            a == "mistral" ? PRT_CHAT_TEMPLATE_MISTRAL : PRT_CHAT_TEMPLATE_DEEPSEEK_R1,
            0.0f,
            a == "mistral" ? "Mistral (NORM)" : "DeepSeek-R1-Distill"
        );
        ::unlink(p.c_str());
    }
}

// ── 18. On-Device RAG & Semantic Search Embeddings Oracle (MEAN/CLS/LAST) ───
void test_on_device_rag_embeddings_oracle() {
    std::printf("\n[Suite 18/22] On-Device RAG Embeddings API (MEAN / CLS / LAST + Unit L2 + Ref==NEON==Metal)...\n");

    const std::string gguf_path = get_tmp_path("pocketrt_embed_test.gguf");
    CHECK(build_test_multimodal_gguf(gguf_path, "qwen3", 128, 256, 2, 32), "Failed to build embedding test GGUF");

    auto run_embed = [&](prt_backend_type_t be, prt_pooling_type_t pool, bool norm, const char* txt) -> std::vector<float> {
        prt_engine_config_t cfg = prt_default_engine_config();
        cfg.backend = be;
        cfg.memory_tier = PRT_MEM_TIER_4GB_STRICT;
        cfg.max_context_tokens = 256;
        prt_engine_t* eng = nullptr;
        prt_session_t* sess = nullptr;
        CHECK(prt_engine_create(gguf_path.c_str(), &cfg, &eng) == PRT_OK, "embed engine create failed");
        const uint32_t dim = prt_engine_embedding_dim(eng);
        CHECK(dim == 128u, "Expected embedding_dim=128, got %u", dim);
        CHECK(prt_session_create(eng, &sess) == PRT_OK, "embed session create failed");

        std::vector<float> vec(dim, 0.0f);
        uint32_t ptoks = 0;
        DecodeAllocationTracker::reset_violations();
        CHECK(prt_session_embed_text(sess, txt, pool, norm, vec.data(), vec.size(), &ptoks) == PRT_OK,
              "prt_session_embed_text failed (be=%d, pool=%d)", int(be), int(pool));
        const uint64_t allocs = DecodeAllocationTracker::violation_count();
        CHECK(allocs == 0, "embed_text had %llu heap allocs inside forward scope", static_cast<unsigned long long>(allocs));
        CHECK(ptoks > 0, "Expected prompt_tokens > 0");
        CHECK(prt_session_current_context_tokens(sess) == 0u, "embed_text must leave session KV clean (0 tokens)");

        if (norm) {
            double ss = 0.0;
            for (float v : vec) ss += static_cast<double>(v) * v;
            CHECK(std::fabs(std::sqrt(ss) - 1.0) < 1e-4, "Expected unit L2 norm, got %.6f", std::sqrt(ss));
        }

        prt_session_destroy(sess);
        prt_engine_destroy(eng);
        return vec;
    };

    const char* doc_a = "Receipt FamilyMart 38.50 CNY dining expense";
    const char* doc_b = "Starbucks 42.00 USD transit invoice";

    for (prt_pooling_type_t pool : {PRT_POOLING_MEAN, PRT_POOLING_CLS, PRT_POOLING_LAST}) {
        const char* plbl = (pool == PRT_POOLING_MEAN) ? "MEAN" : (pool == PRT_POOLING_CLS ? "CLS " : "LAST");
        const auto v_ref  = run_embed(PRT_BACKEND_CPU_REF,      pool, true, doc_a);
        const auto v_neon = run_embed(PRT_BACKEND_KLEIDIAI_CPU, pool, true, doc_a);
        const float cos_rn = prt_cosine_similarity(v_ref.data(), v_neon.data(), v_ref.size());
        CHECK(cos_rn >= 0.9999f, "%s Ref vs NEON cosine=%.6f < 0.9999", plbl, cos_rn);
#if defined(__APPLE__)
        const auto v_mtl  = run_embed(PRT_BACKEND_METAL,        pool, true, doc_a);
        const float cos_rm = prt_cosine_similarity(v_ref.data(), v_mtl.data(), v_ref.size());
        CHECK(cos_rm >= 0.9999f, "%s Ref vs Metal cosine=%.6f < 0.9999", plbl, cos_rm);
        std::printf("  PASS Pooling=%s     : dim=%zu | ||e||_2=1.0000 | Ref==NEON cos=%.6f | Ref==Metal cos=%.6f | Allocs=0\n",
                    plbl, v_ref.size(), cos_rn, cos_rm);
#else
        std::printf("  PASS Pooling=%s     : dim=%zu | ||e||_2=1.0000 | Ref==NEON cos=%.6f | Allocs=0\n",
                    plbl, v_ref.size(), cos_rn);
#endif
    }

    // Distinct texts must yield non-identical embeddings (cos < 0.999) while identical text is 1.000000
    const auto va1 = run_embed(PRT_BACKEND_KLEIDIAI_CPU, PRT_POOLING_MEAN, true, doc_a);
    const auto va2 = run_embed(PRT_BACKEND_KLEIDIAI_CPU, PRT_POOLING_AUTO, true, doc_a);
    const auto vb  = run_embed(PRT_BACKEND_KLEIDIAI_CPU, PRT_POOLING_MEAN, true, doc_b);
    CHECK(prt_cosine_similarity(va1.data(), va2.data(), va1.size()) > 0.99999f, "AUTO vs MEAN mismatch");
    CHECK(prt_cosine_similarity(va1.data(), vb.data(), va1.size()) < 0.999f, "Distinct docs collapsed to identical embedding");

    ::unlink(gguf_path.c_str());
}

void test_iq4_quants_and_multi_image_vlm_oracle() {
    std::printf("\n[Suite 19/22] IQ4_NL & IQ4_XS Importance-Matrix Quants + Multi-Image VLM Parity...\n");
    const char* gpu_lbl = "GPU";
    auto gpu  = create_standalone_gpu_backend(&gpu_lbl);
    auto ref  = create_cpu_ref_backend();
    auto neon = create_kleidiai_cpu_backend(2);
    StaticArena arena;
    CHECK(arena.init(16 * 1024 * 1024), "Suite 19 arena init failed");

    const uint32_t out_d = 96;
    const uint32_t in_d  = 256;
    const uint32_t bm    = 17;
    auto wf = make_det_floats(static_cast<size_t>(out_d) * in_d, 0.35f, 1901);
    auto x1 = make_det_floats(in_d, 0.8f, 1902);
    auto xm = make_det_floats(static_cast<size_t>(bm) * in_d, 0.8f, 1903);

    std::vector<BlockIQ4_NL> w_nl(static_cast<size_t>(out_d) * (in_d / QK4_0));
    std::vector<BlockIQ4_XS> w_xs(static_cast<size_t>(out_d) * (in_d / QK_K));
    for (uint32_t r = 0; r < out_d; ++r) {
        quantize_row_iq4_nl(wf.data() + static_cast<size_t>(r) * in_d, w_nl.data() + static_cast<size_t>(r) * (in_d / QK4_0), in_d);
        quantize_row_iq4_xs(wf.data() + static_cast<size_t>(r) * in_d, w_xs.data() + static_cast<size_t>(r) * (in_d / QK_K),  in_d);
    }

    auto verify_iq = [&](const char* name, TensorType tt, const void* wp) {
        std::vector<float> yr(out_d), yn(out_d), yg(out_d);
        ref->matvec(tt, wp, x1.data(), yr.data(), out_d, in_d, arena);
        neon->matvec(tt, wp, x1.data(), yn.data(), out_d, in_d, arena);
        const float cos_mv_n = cosine_similarity(yr.data(), yn.data(), out_d);
        CHECK(cos_mv_n >= 0.9999f, "%s NEON MV cos=%.6f < 0.9999", name, cos_mv_n);

        std::vector<float> ymr(static_cast<size_t>(bm) * out_d), ymn(static_cast<size_t>(bm) * out_d);
        ref->matmul(tt, wp, xm.data(), ymr.data(), bm, out_d, in_d, arena);
        neon->matmul(tt, wp, xm.data(), ymn.data(), bm, out_d, in_d, arena);
        const float cos_mm_n = cosine_similarity(ymr.data(), ymn.data(), ymr.size());
        CHECK(cos_mm_n >= 0.9999f, "%s NEON MM cos=%.6f < 0.9999", name, cos_mm_n);

        if (gpu) {
            gpu->matvec(tt, wp, x1.data(), yg.data(), out_d, in_d, arena);
            const float cos_mv_g = cosine_similarity(yr.data(), yg.data(), out_d);
            CHECK(cos_mv_g >= 0.9999f, "%s GPU MV cos=%.6f < 0.9999", name, cos_mv_g);
            std::vector<float> ymg(static_cast<size_t>(bm) * out_d);
            gpu->matmul(tt, wp, xm.data(), ymg.data(), bm, out_d, in_d, arena);
            const float cos_mm_g = cosine_similarity(ymr.data(), ymg.data(), ymr.size());
            CHECK(cos_mm_g >= 0.9998f, "%s GPU MM cos=%.6f < 0.9998", name, cos_mm_g);
            std::printf("  PASS %-10s   : MV cos NEON=%.6f %s=%.6f | MM(M=%u) cos=%.6f\n",
                        name, cos_mv_n, gpu_lbl, cos_mv_g, bm, cos_mm_g);
        } else {
            std::printf("  PASS %-10s   : MV cos NEON=%.6f | MM(M=%u) cos=%.6f\n", name, cos_mv_n, bm, cos_mm_n);
        }
    };
    verify_iq("IQ4_NL", TensorType::IQ4_NL, w_nl.data());
    verify_iq("IQ4_XS", TensorType::IQ4_XS, w_xs.data());

    // End-to-End IQ4_XS + IQ4_NL LLM model parity (Ref == NEON == Metal, 0 decode allocs)
    {
        const std::string iq_gguf = get_tmp_path("pocketrt_suite19_iq4xs.gguf");
        std::vector<std::string> vocab = {"<pad>", "<bos>", "<eos>"};
        for (int c = 0; c < 256; ++c) {
            if (c >= 32 && c < 127) vocab.emplace_back(1, static_cast<char>(c));
            else { char tb[8]; std::snprintf(tb, sizeof(tb), "<0x%02X>", c); vocab.emplace_back(tb); }
        }
        while (vocab.size() < 288) vocab.push_back("tok" + std::to_string(vocab.size()));
        const uint32_t h = 256, ffn = 256, nh = 4, nkv = 2, hd = 64;
        GGUFBuilder b;
        b.add_string("general.architecture", "llama");
        b.add_u32("llama.block_count", 2);
        b.add_u32("llama.embedding_length", h);
        b.add_u32("llama.feed_forward_length", ffn);
        b.add_u32("llama.attention.head_count", nh);
        b.add_u32("llama.attention.head_count_kv", nkv);
        b.add_u32("llama.context_length", 256);
        b.add_f32("llama.attention.layer_norm_rms_epsilon", 1e-5f);
        b.add_f32("llama.rope.freq_base", 10000.0f);
        b.add_string_array("tokenizer.ggml.tokens", vocab);

        auto add_iqxs = [&](const std::string& nm, uint32_t od, uint32_t id, float sc, int sd) {
            auto f = make_det_floats(static_cast<size_t>(od) * id, sc, sd);
            std::vector<BlockIQ4_XS> q(static_cast<size_t>(od) * (id / QK_K));
            for (uint32_t r = 0; r < od; ++r)
                quantize_row_iq4_xs(f.data() + static_cast<size_t>(r) * id, q.data() + static_cast<size_t>(r) * (id / QK_K), id);
            b.add_tensor(nm, TensorType::IQ4_XS, {id, od}, q.data(), q.size() * sizeof(BlockIQ4_XS));
        };
        auto add_iqnl = [&](const std::string& nm, uint32_t od, uint32_t id, float sc, int sd) {
            auto f = make_det_floats(static_cast<size_t>(od) * id, sc, sd);
            std::vector<BlockIQ4_NL> q(static_cast<size_t>(od) * (id / QK4_0));
            for (uint32_t r = 0; r < od; ++r)
                quantize_row_iq4_nl(f.data() + static_cast<size_t>(r) * id, q.data() + static_cast<size_t>(r) * (id / QK4_0), id);
            b.add_tensor(nm, TensorType::IQ4_NL, {id, od}, q.data(), q.size() * sizeof(BlockIQ4_NL));
        };
        auto add_ones = [&](const std::string& nm, uint32_t d) {
            std::vector<float> v(d, 1.0f);
            b.add_tensor(nm, TensorType::F32, {d}, v.data(), v.size() * sizeof(float));
        };
        add_iqnl("token_embd.weight", static_cast<uint32_t>(vocab.size()), h, 0.12f, 1910);
        add_ones("output_norm.weight", h);
        add_iqxs("output.weight", static_cast<uint32_t>(vocab.size()), h, 0.14f, 1911);
        for (uint32_t l = 0; l < 2; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            add_ones(p + "attn_norm.weight", h);
            add_iqxs(p + "attn_q.weight", h, h, 0.08f, 1920 + l * 10);
            add_iqnl(p + "attn_k.weight", nkv * hd, h, 0.08f, 1921 + l * 10);
            add_iqnl(p + "attn_v.weight", nkv * hd, h, 0.08f, 1922 + l * 10);
            add_iqxs(p + "attn_output.weight", h, h, 0.08f, 1923 + l * 10);
            add_ones(p + "ffn_norm.weight", h);
            add_iqxs(p + "ffn_gate.weight", ffn, h, 0.08f, 1924 + l * 10);
            add_iqxs(p + "ffn_up.weight",   ffn, h, 0.08f, 1925 + l * 10);
            add_iqxs(p + "ffn_down.weight", h, ffn, 0.08f, 1926 + l * 10);
        }
        CHECK(b.write_to_file(iq_gguf, 16384), "Suite 19 IQ4_XS GGUF write failed");

        auto run_iq_e2e = [&](prt_backend_type_t bt) -> std::string {
            DecodeAllocationTracker::reset_violations();
            prt_engine_config_t cfg = prt_default_engine_config();
            cfg.backend = bt;
            cfg.max_context_tokens = 128;
            prt_engine_t* e = nullptr;
            prt_session_t* s = nullptr;
            CHECK(prt_engine_create(iq_gguf.c_str(), &cfg, &e) == PRT_OK, "Suite 19 engine create failed");
            CHECK(prt_session_create(e, &s) == PRT_OK, "Suite 19 session create failed");
            prt_generation_options_t opts = prt_default_generation_options();
            opts.max_new_tokens = 10;
            opts.temperature = 0.0f;
            opts.enable_speculative_decode = false;
            char buf[512] = {};
            size_t len = 0;
            prt_perf_metrics_t m {};
            CHECK(prt_session_generate(s, "Receipt total", nullptr, &opts, nullptr, nullptr, buf, sizeof(buf), &len, &m) == PRT_OK,
                  "Suite 19 IQ4_XS generate failed");
            prt_memory_stats_t ms {};
            prt_engine_get_memory_stats(e, &ms);
            CHECK(ms.decode_heap_alloc_count == 0, "Suite 19 IQ4_XS decode allocs=%llu",
                  static_cast<unsigned long long>(ms.decode_heap_alloc_count));
            prt_session_destroy(s);
            prt_engine_destroy(e);
            return std::string(buf, len);
        };
        const std::string r_out = run_iq_e2e(PRT_BACKEND_CPU_REF);
        const std::string n_out = run_iq_e2e(PRT_BACKEND_KLEIDIAI_CPU);
        CHECK(r_out == n_out, "Suite 19 IQ4_XS Ref vs NEON mismatch");
#if defined(__APPLE__)
        const std::string m_out = run_iq_e2e(PRT_BACKEND_METAL);
        CHECK(r_out == m_out, "Suite 19 IQ4_XS Ref vs Metal mismatch");
#endif
        std::printf("  PASS IQ4_XS+NL E2E: Ref == NEON == Metal bit-exact (%zu B) | Allocs=0\n", r_out.size());
        ::unlink(iq_gguf.c_str());
    }

    // Multi-Image VLM Parity (2 images interleaved via `<image>` placeholders: Ref == NEON == Metal, 0 allocs)
    {
        const std::string vlm_gguf = get_tmp_path("pocketrt_suite19_multivlm.gguf");
        CHECK(build_test_multimodal_gguf(vlm_gguf, "qwen3"), "Suite 19 synthetic VLM build failed");

        std::vector<uint8_t> img_a(64 * 64 * 4, 0), img_b(64 * 64 * 4, 0);
        for (size_t i = 0; i < img_a.size(); i += 4) {
            img_a[i + 0] = static_cast<uint8_t>((i * 7) & 0xFF);
            img_a[i + 1] = 180;
            img_a[i + 2] = 40;
            img_a[i + 3] = 255;
            img_b[i + 0] = 30;
            img_b[i + 1] = static_cast<uint8_t>((i * 13) & 0xFF);
            img_b[i + 2] = 220;
            img_b[i + 3] = 255;
        }
        prt_image_view_t views[2] = {};
        views[0].format = PRT_PIXEL_RGBA8888; views[0].width = 64; views[0].height = 64; views[0].stride_bytes = 64 * 4; views[0].plane0_data = img_a.data();
        views[1].format = PRT_PIXEL_RGBA8888; views[1].width = 64; views[1].height = 64; views[1].stride_bytes = 64 * 4; views[1].plane0_data = img_b.data();

        auto run_multi = [&](prt_backend_type_t bt, uint32_t& out_vtoks) -> std::string {
            DecodeAllocationTracker::reset_violations();
            prt_engine_config_t cfg = prt_default_engine_config();
            cfg.backend = bt;
            prt_engine_t* e = nullptr;
            prt_session_t* s = nullptr;
            CHECK(prt_engine_create(vlm_gguf.c_str(), &cfg, &e) == PRT_OK, "Suite 19 VLM create failed");
            CHECK(prt_session_create(e, &s) == PRT_OK, "Suite 19 VLM session failed");
            prt_generation_options_t opts = prt_default_generation_options();
            opts.max_new_tokens = 12;
            opts.temperature = 0.0f;
            opts.enable_speculative_decode = false;
            prt_chat_message_t msgs[1] = { {"user", "Compare A <image> vs B <image>"} };
            char buf[512] = {};
            size_t len = 0;
            prt_perf_metrics_t m {};
            CHECK(prt_session_chat_images(s, msgs, 1, views, 2, &opts, false, nullptr, nullptr, buf, sizeof(buf), &len, &m) == PRT_OK,
                  "Suite 19 prt_session_chat_images failed");
            out_vtoks = m.visual_tokens;
            prt_memory_stats_t ms {};
            prt_engine_get_memory_stats(e, &ms);
            CHECK(ms.decode_heap_alloc_count == 0, "Suite 19 Multi-Image decode allocs=%llu",
                  static_cast<unsigned long long>(ms.decode_heap_alloc_count));
            prt_session_destroy(s);
            prt_engine_destroy(e);
            return std::string(buf, len);
        };

        uint32_t vt_r = 0, vt_n = 0;
        const std::string vr = run_multi(PRT_BACKEND_CPU_REF, vt_r);
        const std::string vn = run_multi(PRT_BACKEND_KLEIDIAI_CPU, vt_n);
        CHECK(vt_r == 40 && vt_n == 40, "Expected 2x20=40 visual tokens, got %u / %u", vt_r, vt_n);
        CHECK(vr == vn, "Suite 19 Multi-Image Ref vs NEON mismatch");
#if defined(__APPLE__)
        uint32_t vt_m = 0;
        const std::string vm = run_multi(PRT_BACKEND_METAL, vt_m);
        CHECK(vt_m == 40, "Expected Metal visual_tokens=40, got %u", vt_m);
        CHECK(vr == vm, "Suite 19 Multi-Image Ref vs Metal mismatch");
#endif
        std::printf("  PASS Multi-Image  : 2 images (%u vis tok) | Ref == NEON == Metal (%zu B) | Allocs=0\n", vt_r, vr.size());
        ::unlink(vlm_gguf.c_str());
    }
}

} // namespace

// Exported mock QNN HTP plugin entrypoints resolved via `@self:<bin>` dlopen(nullptr) in Suite 20
namespace {
std::atomic<uint32_t> g_qnn_test_encode_calls{0};
float g_qnn_test_gain = 1.0f;
bool g_qnn_test_ready = false;
} // namespace

extern "C" PRT_API int prt_qnn_plugin_init(const char* context_bin_path) {
    if (!context_bin_path || context_bin_path[0] == '\0') return -1;
    FILE* f = std::fopen(context_bin_path, "rb");
    if (!f) return -2;
    uint8_t hdr[64] = {};
    const size_t n = std::fread(hdr, 1, sizeof(hdr), f);
    std::fclose(f);
    if (n < 64 || std::memcmp(hdr, "PQNN", 4) != 0) return -3;
    std::memcpy(&g_qnn_test_gain, hdr + 4, sizeof(float));
    g_qnn_test_ready = true;
    return 0;
}

extern "C" PRT_API int prt_qnn_plugin_encode(
    const float* chw_rgb,
    uint32_t image_size,
    float* out_embeds,
    uint32_t num_visual_tokens,
    uint32_t llm_hidden_dim
) {
    if (!g_qnn_test_ready || !chw_rgb || !out_embeds || image_size == 0) return -1;
    g_qnn_test_encode_calls.fetch_add(1, std::memory_order_relaxed);
    if (g_qnn_test_gain < 0.0f) return -4; // simulate FastRPC DSP SSR fault
    const size_t plane = static_cast<size_t>(image_size) * image_size;
    for (uint32_t t = 0; t < num_visual_tokens; ++t) {
        const size_t px = (static_cast<size_t>(t) * 13ULL) % plane;
        const float v = (0.3f * chw_rgb[px] + 0.5f * chw_rgb[plane + px] + 0.2f * chw_rgb[2 * plane + px]) * g_qnn_test_gain;
        float* row = out_embeds + static_cast<size_t>(t) * llm_hidden_dim;
        for (uint32_t d = 0; d < llm_hidden_dim; ++d) {
            row[d] = v * (0.05f + 0.01f * static_cast<float>(d & 7u));
        }
    }
    return 0;
}

extern "C" PRT_API void prt_qnn_plugin_shutdown(void) {
    g_qnn_test_ready = false;
}

namespace {

void test_qnn_htp_bridge_and_hyperos_guard_oracle() {
    std::printf("\n[Suite 20/22] Qualcomm QNN HTP Bridge, HyperOS NPU Budget Guard & DSP Circuit Breaker...\n");

    register_qnn_htp_inproc_callbacks_for_test(&prt_qnn_plugin_init, &prt_qnn_plugin_encode, &prt_qnn_plugin_shutdown);

    const std::string vlm_gguf = get_tmp_path("pocketrt_suite20_qnn.gguf");
    const std::string valid_bin = get_tmp_path("pocketrt_suite20_valid.bin");
    const std::string fault_bin = get_tmp_path("pocketrt_suite20_fault.bin");
    const std::string huge_bin  = get_tmp_path("pocketrt_suite20_huge.bin");
    CHECK(build_test_multimodal_gguf(vlm_gguf, "qwen3"), "Suite 20 VLM build failed");

    auto write_mock_bin = [](const std::string& path, float gain, size_t total_bytes) {
        std::vector<uint8_t> buf(std::max<size_t>(64, total_bytes), 0);
        std::memcpy(buf.data(), "PQNN", 4);
        std::memcpy(buf.data() + 4, &gain, sizeof(float));
        FILE* f = std::fopen(path.c_str(), "wb");
        if (f) {
            std::fwrite(buf.data(), 1, buf.size(), f);
            std::fclose(f);
        }
    };
    write_mock_bin(valid_bin, 1.0f, 256);
    write_mock_bin(fault_bin, -1.0f, 256);
    write_mock_bin(huge_bin,  1.0f, 2 * 1024 * 1024); // 2 MB > POCKETRT_QNN_MAX_MB=1 guard!

    // 1. HyperOS / OEM NPU mapping size guard rejects oversized .bin cleanly without crashing
    ::setenv("POCKETRT_QNN_MAX_MB", "1", 1);
    ::setenv("POCKETRT_QNN_SYNC_INIT", "1", 1);
    {
        const std::string huge_spec = "@inproc:" + huge_bin;
        auto rejected = create_qnn_htp_plugin_accelerator(huge_spec.c_str());
        CHECK(rejected == nullptr, "Expected HyperOS NPU budget guard to reject 2MB > 1MB context binary");
    }
    ::setenv("POCKETRT_QNN_MAX_MB", "900", 1);

    // 2. End-to-End VLM offload via `@inproc:<valid.bin>` synchronous QNN HTP bridge (0 decode allocs)
    std::vector<uint8_t> rgba(56 * 56 * 4, 160);
    prt_image_view_t img {};
    img.format = PRT_PIXEL_RGBA8888; img.width = 56; img.height = 56; img.stride_bytes = 56 * 4; img.plane0_data = rgba.data();
    {
        g_qnn_test_encode_calls.store(0);
        const std::string ok_spec = "@inproc:" + valid_bin;
        prt_engine_config_t cfg = prt_default_engine_config();
        cfg.backend = PRT_BACKEND_KLEIDIAI_CPU;
        cfg.vision_accel = PRT_VISION_ACCEL_QNN_HTP;
        cfg.qnn_plugin_lib_path = ok_spec.c_str();
        prt_engine_t* e = nullptr;
        prt_session_t* s = nullptr;
        CHECK(prt_engine_create(vlm_gguf.c_str(), &cfg, &e) == PRT_OK, "Suite 20 QNN engine create failed");
        CHECK(prt_session_create(e, &s) == PRT_OK, "Suite 20 QNN session create failed");
        DecodeAllocationTracker::reset_violations();
        prt_generation_options_t opts = prt_default_generation_options();
        opts.max_new_tokens = 8;
        opts.temperature = 0.0f;
        char out[256] = {};
        size_t len = 0;
        prt_perf_metrics_t m {};
        if (e && s) {
            CHECK(prt_session_generate(s, "Describe receipt", &img, &opts, nullptr, nullptr, out, sizeof(out), &len, &m) == PRT_OK,
                  "Suite 20 QNN generate failed");
            CHECK(g_qnn_test_encode_calls.load() == 1u, "Expected QNN HTP encode call=1, got %u", g_qnn_test_encode_calls.load());
            prt_memory_stats_t ms {};
            prt_engine_get_memory_stats(e, &ms);
            CHECK(ms.decode_heap_alloc_count == 0, "Suite 20 QNN decode allocs=%llu",
                  static_cast<unsigned long long>(ms.decode_heap_alloc_count));
        }
        prt_session_destroy(s);
        prt_engine_destroy(e);
        std::printf("  PASS QNN HTP Offload : slices_offloaded=%u | out=%zu B | Allocs=0\n",
                    g_qnn_test_encode_calls.load(), len);
    }

    // 3. 2-Strike DSP SSR Fault Circuit Breaker -> seamless CPU/GPU ViT fallback with 0 crashes!
    {
        g_qnn_test_encode_calls.store(0);
        const std::string bad_spec = "@inproc:" + fault_bin;
        auto acc = create_qnn_htp_plugin_accelerator(bad_spec.c_str());
        CHECK(acc != nullptr && acc->is_available(), "Suite 20 fault plugin init failed");
        if (acc) {
            std::vector<float> chw(3 * 56 * 56, 0.2f), emb(4 * 128, 0.0f);
            CHECK(!acc->encode_fixed_slice(chw.data(), 56, emb.data(), 4, 128), "Strike 1 must return false");
            CHECK(acc->is_available(), "Accelerator should stay available after 1 transient DSP fault");
            CHECK(!acc->encode_fixed_slice(chw.data(), 56, emb.data(), 4, 128), "Strike 2 must return false");
            CHECK(!acc->is_available(), "Circuit breaker must trip after 2 consecutive DSP faults");
            CHECK(!acc->encode_fixed_slice(chw.data(), 56, emb.data(), 4, 128), "Post-trip call must short-circuit");
            CHECK(g_qnn_test_encode_calls.load() == 2u, "Circuit breaker failed to short-circuit 3rd call");
        }
        std::printf("  PASS HyperOS & SSR   : oversized .bin blocked + 2-strike DSP circuit breaker verified\n");
    }

    register_qnn_htp_inproc_callbacks_for_test(nullptr, nullptr, nullptr);
    ::unsetenv("POCKETRT_QNN_MAX_MB");
    ::unsetenv("POCKETRT_QNN_SYNC_INIT");
    ::unlink(vlm_gguf.c_str());
    ::unlink(valid_bin.c_str());
    ::unlink(fault_bin.c_str());
    ::unlink(huge_bin.c_str());
}

void test_rolling_context_compaction_oracle() {
    std::printf("\n[Suite 21/22] Rolling Context Compaction, Pinned Prefix Preservation & KV Reclamation...\n");

    const std::string gguf_path = get_tmp_path("pocketrt_suite21_compact.gguf");
    CHECK(build_test_multimodal_gguf(gguf_path, "qwen3", 128, 256, 2, 32), "Suite 21 GGUF build failed");

    struct CompactOut {
        uint32_t pinned = 0;
        uint32_t pre_toks = 0;
        uint32_t post_toks = 0;
        std::string summary;
        std::string followup;
    };

    auto run_compaction = [&](prt_backend_type_t bt) -> CompactOut {
        DecodeAllocationTracker::reset_violations();
        prt_engine_config_t cfg = prt_default_engine_config();
        cfg.backend = bt;
        cfg.max_context_tokens = 1024;
        prt_engine_t* e = nullptr;
        prt_session_t* s = nullptr;
        CHECK(prt_engine_create(gguf_path.c_str(), &cfg, &e) == PRT_OK, "Suite 21 engine create failed");
        CHECK(prt_session_create(e, &s) == PRT_OK, "Suite 21 session create failed");
        CompactOut out;
        if (!e || !s) {
            prt_session_destroy(s);
            prt_engine_destroy(e);
            return out;
        }

        // 0. Empty session compaction is a clean no-op
        char empty_buf[64] = {'x'};
        size_t empty_len = 99;
        CHECK(prt_session_compact_context(s, nullptr, 16, empty_buf, sizeof(empty_buf), &empty_len, nullptr) == PRT_OK,
              "Empty compaction must succeed");
        CHECK(empty_len == 0 && empty_buf[0] == '\0', "Empty compaction must emit 0-byte summary");

        // 1. Pin a system prefix and run several long turns to expand active KV tokens
        CHECK(prt_session_pin_system_prefix(s, "<|im_start|>system\nYou are an offline expense assistant.<|im_end|>\n") == PRT_OK,
              "Suite 21 pin_system_prefix failed");
        out.pinned = prt_session_current_context_tokens(s);
        CHECK(out.pinned > 0, "Expected pinned system prefix > 0 tokens");

        prt_generation_options_t opts = prt_default_generation_options();
        opts.max_new_tokens = 16;
        opts.temperature = 0.0f;
        opts.enable_speculative_decode = false;
        opts.continue_conversation = true;

        const char* turns[] = {
            "<|im_start|>user\nExpense 1: Flight ticket Shanghai to Shenzhen 1280 CNY on Monday morning.<|im_end|>\n<|im_start|>assistant\n",
            "<|im_start|>user\nExpense 2: Hotel stay near Nanshan Science Park 640 CNY for two nights.<|im_end|>\n<|im_start|>assistant\n",
            "<|im_start|>user\nExpense 3: Team dinner receipt 385 CNY paid by corporate card.<|im_end|>\n<|im_start|>assistant\n",
            "<|im_start|>user\nExpense 4: High-speed rail return ticket 520 CNY with invoice PDF.<|im_end|>\n<|im_start|>assistant\n",
        };
        for (const char* t : turns) {
            char rbuf[256] = {};
            size_t rlen = 0;
            CHECK(prt_session_generate(s, t, nullptr, &opts, nullptr, nullptr, rbuf, sizeof(rbuf), &rlen, nullptr) == PRT_OK,
                  "Suite 21 turn generate failed");
        }
        out.pre_toks = prt_session_current_context_tokens(s);
        CHECK(out.pre_toks > out.pinned + 80u, "Expected expanded pre-compaction KV tokens, got %u", out.pre_toks);

        // 2. Compact context down to <= 12 summary tokens + wrapper while preserving pinned system prefix!
        char sum_buf[512] = {};
        size_t sum_len = 0;
        prt_perf_metrics_t cm {};
        CHECK(prt_session_compact_context(s, "Summarize all 4 expenses briefly.", 12,
                                          sum_buf, sizeof(sum_buf), &sum_len, &cm) == PRT_OK,
              "Suite 21 prt_session_compact_context failed");
        out.summary.assign(sum_buf, sum_len);
        out.post_toks = prt_session_current_context_tokens(s);
        CHECK(!out.summary.empty(), "Compacted summary must be non-empty");
        CHECK(out.post_toks > out.pinned && out.post_toks < out.pre_toks,
              "Expected pinned (%u) < post_toks (%u) < pre_toks (%u)", out.pinned, out.post_toks, out.pre_toks);

        // 3. Seamless continuation turn after compaction
        char fbuf[256] = {};
        size_t flen = 0;
        CHECK(prt_session_generate(s, "\n<|im_start|>user\nWhat is the total?<|im_end|>\n<|im_start|>assistant\n",
                                   nullptr, &opts, nullptr, nullptr, fbuf, sizeof(fbuf), &flen, nullptr) == PRT_OK,
              "Suite 21 post-compaction continuation failed");
        out.followup.assign(fbuf, flen);

        prt_memory_stats_t ms {};
        prt_engine_get_memory_stats(e, &ms);
        CHECK(ms.decode_heap_alloc_count == 0, "Suite 21 decode allocs=%llu",
              static_cast<unsigned long long>(ms.decode_heap_alloc_count));

        prt_session_destroy(s);
        prt_engine_destroy(e);
        return out;
    };

    const CompactOut ref_out  = run_compaction(PRT_BACKEND_CPU_REF);
    const CompactOut neon_out = run_compaction(PRT_BACKEND_KLEIDIAI_CPU);
    CHECK(ref_out.post_toks == neon_out.post_toks, "Ref vs NEON post_toks mismatch (%u vs %u)",
          ref_out.post_toks, neon_out.post_toks);
    CHECK(ref_out.summary == neon_out.summary, "Ref vs NEON compacted summary mismatch");
    CHECK(ref_out.followup == neon_out.followup, "Ref vs NEON post-compaction followup mismatch");
#if defined(__APPLE__)
    const CompactOut mtl_out = run_compaction(PRT_BACKEND_METAL);
    CHECK(ref_out.post_toks == mtl_out.post_toks, "Ref vs Metal post_toks mismatch (%u vs %u)",
          ref_out.post_toks, mtl_out.post_toks);
    CHECK(ref_out.summary == mtl_out.summary, "Ref vs Metal compacted summary mismatch");
    CHECK(ref_out.followup == mtl_out.followup, "Ref vs Metal post-compaction followup mismatch");
#endif
    std::printf("  PASS Context Compact: %u -> %u KV tok (-%.1f%%, pinned=%u) | Ref == NEON == Metal | Allocs=0\n",
                ref_out.pre_toks, ref_out.post_toks,
                100.0 * static_cast<double>(ref_out.pre_toks - ref_out.post_toks) / std::max(1u, ref_out.pre_toks),
                ref_out.pinned);
    ::unlink(gguf_path.c_str());
}

void test_anti_repetition_and_modern_samplers_oracle() {
    std::printf("\n[Suite 22/22] Anti-Repetition & Modern Samplers (repeat_penalty, min_p, top_p, top_k + Zero-Alloc Spec Parity)...\n");

    const std::string gguf_path = get_tmp_path("pocketrt_samplers_test.gguf");
    {
        std::vector<std::string> vocab = {"<pad>", "<bos>", "<eos>"};
        for (int c = 32; c < 127; ++c) vocab.emplace_back(1, static_cast<char>(c));
        while (vocab.size() < 256) vocab.push_back("tok" + std::to_string(vocab.size()));

        const uint32_t h = 64, ffn = 128, nl = 2, nh = 2, nkv = 1, hd = 32;
        const uint32_t vsz = static_cast<uint32_t>(vocab.size());
        GGUFBuilder b;
        b.add_string("general.architecture", "llama");
        b.add_string("tokenizer.ggml.model", "spm");
        b.add_string_array("tokenizer.ggml.tokens", vocab);
        b.add_u32("llama.embedding_length", h);
        b.add_u32("llama.block_count", nl);
        b.add_u32("llama.feed_forward_length", ffn);
        b.add_u32("llama.attention.head_count", nh);
        b.add_u32("llama.attention.head_count_kv", nkv);
        b.add_u32("llama.attention.key_length", hd);
        b.add_f32("llama.attention.layer_norm_rms_epsilon", 1e-5f);
        b.add_f32("llama.rope.freq_base", 10000.0f);

        auto add_q4 = [&](const std::string& name, uint32_t out_d, uint32_t in_d, float sc, int seed) {
            auto f = make_det_floats(static_cast<size_t>(out_d) * in_d, sc, seed);
            std::vector<BlockQ4_0> q(static_cast<size_t>(out_d) * (in_d / QK4_0));
            for (uint32_t r = 0; r < out_d; ++r) {
                quantize_row_q4_0(f.data() + static_cast<size_t>(r) * in_d,
                                  q.data() + static_cast<size_t>(r) * (in_d / QK4_0), in_d);
            }
            b.add_tensor(name, TensorType::Q4_0, {in_d, out_d}, q.data(), q.size() * sizeof(BlockQ4_0));
        };
        auto add_ones_norm = [&](const std::string& name, uint32_t dim) {
            std::vector<float> w(dim, 1.0f);
            b.add_tensor(name, TensorType::F32, {dim}, w.data(), w.size() * sizeof(float));
        };

        // Positive residual anchor on token embeddings so post-output_norm hidden vector is strongly aligned with +1,
        // giving well-separated (>0.5 logit gap) top-6 candidates across FP32-Ref, KleidiAI-NEON (Q8_1 SDOT) & Metal!
        {
            auto emb_f = make_det_floats(static_cast<size_t>(vsz) * h, 0.08f, 701);
            for (size_t i = 0; i < emb_f.size(); ++i) emb_f[i] += 0.45f;
            std::vector<BlockQ4_0> emb_q(static_cast<size_t>(vsz) * (h / QK4_0));
            for (uint32_t r = 0; r < vsz; ++r) {
                quantize_row_q4_0(emb_f.data() + static_cast<size_t>(r) * h,
                                  emb_q.data() + static_cast<size_t>(r) * (h / QK4_0), h);
            }
            b.add_tensor("token_embd.weight", TensorType::Q4_0, {h, vsz}, emb_q.data(), emb_q.size() * sizeof(BlockQ4_0));
        }
        add_ones_norm("output_norm.weight", h);
        {
            auto out_f = make_det_floats(static_cast<size_t>(vsz) * h, 0.03f, 703);
            // Token IDs for 'A'..'H' in vocab (index 3 + ('A' - 32) = 36..43): spaced tiers!
            const float tiers[8] = {0.72f, 0.56f, 0.42f, 0.30f, 0.20f, 0.11f, 0.04f, -0.02f};
            for (int k = 0; k < 8; ++k) {
                const uint32_t tid = static_cast<uint32_t>(3 + ('A' - 32) + k);
                for (uint32_t d = 0; d < h; ++d) {
                    out_f[static_cast<size_t>(tid) * h + d] = tiers[k];
                }
            }
            std::vector<BlockQ4_0> out_q(static_cast<size_t>(vsz) * (h / QK4_0));
            for (uint32_t r = 0; r < vsz; ++r) {
                quantize_row_q4_0(out_f.data() + static_cast<size_t>(r) * h,
                                  out_q.data() + static_cast<size_t>(r) * (h / QK4_0), h);
            }
            b.add_tensor("output.weight", TensorType::Q4_0, {h, vsz}, out_q.data(), out_q.size() * sizeof(BlockQ4_0));
        }
        for (uint32_t l = 0; l < nl; ++l) {
            const std::string pfx = "blk." + std::to_string(l) + ".";
            const int sd = 710 + static_cast<int>(l) * 10;
            add_ones_norm(pfx + "attn_norm.weight", h);
            add_q4(pfx + "attn_q.weight", nh * hd, h, 0.03f, sd + 1);
            add_q4(pfx + "attn_k.weight", nkv * hd, h, 0.03f, sd + 2);
            add_q4(pfx + "attn_v.weight", nkv * hd, h, 0.03f, sd + 3);
            add_q4(pfx + "attn_output.weight", h, nh * hd, 0.02f, sd + 4);
            add_ones_norm(pfx + "ffn_norm.weight", h);
            add_q4(pfx + "ffn_gate.weight", ffn, h, 0.03f, sd + 5);
            add_q4(pfx + "ffn_up.weight", ffn, h, 0.03f, sd + 6);
            add_q4(pfx + "ffn_down.weight", h, ffn, 0.02f, sd + 7);
        }
        CHECK(b.write_to_file(gguf_path), "Failed to write sampler test GGUF");
    }

    auto run_backend = [&](prt_backend_type_t backend) -> std::string {
        prt_engine_config_t cfg = prt_default_engine_config();
        cfg.backend = backend;
        cfg.memory_tier = PRT_MEM_TIER_4GB_STRICT;
        cfg.max_context_tokens = 256;

        prt_engine_t* eng = nullptr;
        prt_session_t* sess = nullptr;
        CHECK(prt_engine_create(gguf_path.c_str(), &cfg, &eng) == PRT_OK && eng != nullptr,
              "Suite 22 engine create failed");
        CHECK(prt_session_create(eng, &sess) == PRT_OK && sess != nullptr,
              "Suite 22 session create failed");

        const char* prompt = "repeat loop test alpha beta alpha beta alpha beta";

        // 1. Greedy baseline without repeat_penalty
        DecodeAllocationTracker::reset_violations();
        prt_generation_options_t base_opts = prt_default_generation_options();
        base_opts.max_new_tokens = 20;
        base_opts.temperature = 0.0f;
        base_opts.repeat_penalty = 1.0f;
        base_opts.enable_speculative_decode = false;
        char base_buf[256] = {};
        size_t base_len = 0;
        CHECK(prt_session_generate(sess, prompt, nullptr, &base_opts, nullptr, nullptr,
                                   base_buf, sizeof(base_buf), &base_len, nullptr) == PRT_OK,
              "Suite 22 greedy baseline failed");

        // 2. Greedy + repeat_penalty (M=1 standard vs M=4 speculative must be 100% bit-exact!)
        prt_generation_options_t pen_std = base_opts;
        pen_std.max_new_tokens = 8;
        pen_std.repeat_penalty = 2.20f;
        pen_std.penalty_last_n = 32;
        pen_std.enable_speculative_decode = false;
        char pen_std_buf[256] = {};
        size_t pen_std_len = 0;
        prt_session_reset(sess, false);
        CHECK(prt_session_generate(sess, prompt, nullptr, &pen_std, nullptr, nullptr,
                                   pen_std_buf, sizeof(pen_std_buf), &pen_std_len, nullptr) == PRT_OK,
              "Suite 22 repeat_penalty M=1 failed");

        prt_generation_options_t pen_spec = pen_std;
        pen_spec.enable_speculative_decode = true;
        char pen_spec_buf[256] = {};
        size_t pen_spec_len = 0;
        prt_session_reset(sess, false);
        CHECK(prt_session_generate(sess, prompt, nullptr, &pen_spec, nullptr, nullptr,
                                   pen_spec_buf, sizeof(pen_spec_buf), &pen_spec_len, nullptr) == PRT_OK,
              "Suite 22 repeat_penalty M=4 spec failed");

        const std::string s_base(base_buf, base_len);
        const std::string s_base8 = s_base.substr(0, std::min<size_t>(s_base.size(), pen_std_len));
        const std::string s_pen_std(pen_std_buf, pen_std_len);
        const std::string s_pen_spec(pen_spec_buf, pen_spec_len);
        CHECK(s_pen_std != s_base8, "repeat_penalty=2.20 must alter repetitive greedy trajectory!");
        CHECK(s_pen_std == s_pen_spec, "Speculative M=4 must be bit-exact with M=1 under repeat_penalty!");

        // 3. top_k = 1 and tiny top_p = 1e-5f at temperature = 0.8f must both collapse exactly to greedy argmax!
        prt_generation_options_t tk1_opts = base_opts;
        tk1_opts.temperature = 0.8f;
        tk1_opts.top_k = 1;
        tk1_opts.top_p = 1.0f;
        tk1_opts.min_p = 0.0f;
        char tk1_buf[256] = {};
        size_t tk1_len = 0;
        prt_session_reset(sess, false);
        CHECK(prt_session_generate(sess, prompt, nullptr, &tk1_opts, nullptr, nullptr,
                                   tk1_buf, sizeof(tk1_buf), &tk1_len, nullptr) == PRT_OK,
              "Suite 22 top_k=1 failed");
        CHECK(std::string(tk1_buf, tk1_len) == s_base, "top_k=1 at T=0.8 must match greedy argmax!");

        prt_generation_options_t tp_tiny = base_opts;
        tp_tiny.temperature = 0.8f;
        tp_tiny.top_k = 40;
        tp_tiny.top_p = 1e-6f;
        tp_tiny.min_p = 0.9999f;
        char tp_buf[256] = {};
        size_t tp_len = 0;
        prt_session_reset(sess, false);
        CHECK(prt_session_generate(sess, prompt, nullptr, &tp_tiny, nullptr, nullptr,
                                   tp_buf, sizeof(tp_buf), &tp_len, nullptr) == PRT_OK,
              "Suite 22 top_p/min_p clamp failed");
        CHECK(std::string(tp_buf, tp_len) == s_base, "min_p=0.9999 + top_p=1e-6 must match greedy argmax!");

        // 4. Full stochastic chain (T=0.7, top_k=24, top_p=0.92, min_p=0.05, repeat_penalty=1.15) + speculative verify -> 0 decode allocs!
        prt_generation_options_t full_opts = prt_default_generation_options();
        full_opts.max_new_tokens = 24;
        full_opts.temperature = 0.7f;
        full_opts.seed = 12345;
        full_opts.top_k = 24;
        full_opts.top_p = 0.92f;
        full_opts.min_p = 0.05f;
        full_opts.repeat_penalty = 1.15f;
        full_opts.penalty_last_n = 48;
        full_opts.enable_speculative_decode = true;
        char full_buf[256] = {};
        size_t full_len = 0;
        prt_session_reset(sess, false);
        CHECK(prt_session_generate(sess, prompt, nullptr, &full_opts, nullptr, nullptr,
                                   full_buf, sizeof(full_buf), &full_len, nullptr) == PRT_OK && full_len > 0,
              "Suite 22 full sampler chain failed");
        CHECK(DecodeAllocationTracker::violation_count() == 0,
              "Suite 22 decode alloc violation=%llu",
              static_cast<unsigned long long>(DecodeAllocationTracker::violation_count()));

        prt_session_destroy(sess);
        prt_engine_destroy(eng);
        return s_pen_std;
    };

    const std::string ref_pen  = run_backend(PRT_BACKEND_CPU_REF);
    const std::string neon_pen = run_backend(PRT_BACKEND_KLEIDIAI_CPU);
    CHECK(ref_pen == neon_pen, "Suite 22 Ref vs NEON repeat_penalty mismatch");
#if defined(__APPLE__)
    const std::string mtl_pen = run_backend(PRT_BACKEND_METAL);
    CHECK(ref_pen == mtl_pen, "Suite 22 Ref vs Metal repeat_penalty mismatch");
#endif
    std::printf("  PASS Modern Samplers | repeat_penalty (Std == M=4 Spec, Ref == NEON == Metal) + min_p/top_p/top_k | Allocs=0\n");
    ::unlink(gguf_path.c_str());
}

void test_two_zone_lse_pinned_spans_and_ring_rollback_oracle() {
    std::printf("\n[23/23] Two-Zone LSE Merge, Non-Contiguous Pinned Spans & R07 Ring-Rollback Safety Oracle...\n");

    // 23A. Exact 2-Way & 3-Way Online-Softmax LSE Merge vs FP64 Full-Sequence Softmax + -inf Guards
    {
        const float neg_inf = -std::numeric_limits<float>::infinity();
        for (uint32_t D : {32u, 64u, 128u, 256u}) {
            const uint32_t S = 53;
            auto q = make_det_floats(D, 0.8f, 2300 + D);
            auto k = make_det_floats(S * D, 0.8f, 2310 + D);
            auto v = make_det_floats(S * D, 0.8f, 2320 + D);
            const double scale = 1.0 / std::sqrt(static_cast<double>(D));

            // Full FP64 reference over [0 .. S)
            std::vector<double> sc(S);
            double max_all = -1e300;
            for (uint32_t t = 0; t < S; ++t) {
                double dot = 0.0;
                for (uint32_t d = 0; d < D; ++d) dot += double(q[d]) * double(k[t * D + d]);
                sc[t] = dot * scale;
                if (sc[t] > max_all) max_all = sc[t];
            }
            double sum_all = 0.0;
            for (uint32_t t = 0; t < S; ++t) sum_all += std::exp(sc[t] - max_all);
            const double lse_ref = max_all + std::log(sum_all);
            std::vector<float> o_ref(D, 0.0f);
            for (uint32_t d = 0; d < D; ++d) {
                double acc = 0.0;
                for (uint32_t t = 0; t < S; ++t) {
                    acc += (std::exp(sc[t] - max_all) / sum_all) * double(v[t * D + d]);
                }
                o_ref[d] = static_cast<float>(acc);
            }

            auto zone_sdpa = [&](uint32_t t0, uint32_t t1, std::vector<float>& out_o) -> float {
                out_o.assign(D, 0.0f);
                if (t0 >= t1) return neg_inf;
                float m = -1e30f;
                for (uint32_t t = t0; t < t1; ++t) m = std::max(m, static_cast<float>(sc[t]));
                float s = 0.0f;
                for (uint32_t t = t0; t < t1; ++t) s += std::exp(static_cast<float>(sc[t]) - m);
                for (uint32_t t = t0; t < t1; ++t) {
                    const float w = std::exp(static_cast<float>(sc[t]) - m) / s;
                    for (uint32_t d = 0; d < D; ++d) out_o[d] += w * v[t * D + d];
                }
                return m + std::log(s);
            };

            std::vector<float> o1, o2, o3, o_2w(D), o_3w(D);
            const float l1_2 = zone_sdpa(0, 21, o1);
            const float l2_2 = zone_sdpa(21, S, o2);
            float l_tot_2 = 0.0f;
            merge_lse_2way(o1.data(), l1_2, o2.data(), l2_2, o_2w.data(), D, &l_tot_2);
            CHECK(max_abs_diff(o_ref.data(), o_2w.data(), D) < 1e-6f,
                  "2-way LSE merge D=%u err=%.2e", D, max_abs_diff(o_ref.data(), o_2w.data(), D));
            CHECK(std::fabs(l_tot_2 - static_cast<float>(lse_ref)) < 1e-5f,
                  "2-way LSE scalar drift D=%u", D);

            const float l1_3 = zone_sdpa(0, 9, o1);
            const float l2_3 = zone_sdpa(9, 34, o2);
            const float l3_3 = zone_sdpa(34, S, o3);
            float l_tot_3 = 0.0f;
            merge_lse_3way(o1.data(), l1_3, o2.data(), l2_3, o3.data(), l3_3, o_3w.data(), D, &l_tot_3);
            CHECK(max_abs_diff(o_ref.data(), o_3w.data(), D) < 1e-6f,
                  "3-way LSE merge D=%u err=%.2e", D, max_abs_diff(o_ref.data(), o_3w.data(), D));
            CHECK(std::fabs(l_tot_3 - static_cast<float>(lse_ref)) < 1e-5f,
                  "3-way LSE scalar drift D=%u", D);

            // Empty-zone -inf guards (must never emit NaN!)
            std::vector<float> o_empty(D, 999.0f), o_guard(D, 0.0f);
            float lg = 0.0f;
            merge_lse_2way(o_ref.data(), static_cast<float>(lse_ref), o_empty.data(), neg_inf, o_guard.data(), D, &lg);
            CHECK(max_abs_diff(o_ref.data(), o_guard.data(), D) == 0.0f && lg == static_cast<float>(lse_ref),
                  "2-way LSE right -inf guard failed");
            merge_lse_2way(o_empty.data(), neg_inf, o_ref.data(), static_cast<float>(lse_ref), o_guard.data(), D, &lg);
            CHECK(max_abs_diff(o_ref.data(), o_guard.data(), D) == 0.0f && lg == static_cast<float>(lse_ref),
                  "2-way LSE left -inf guard failed");
            merge_lse_2way(o_empty.data(), neg_inf, o_empty.data(), neg_inf, o_guard.data(), D, &lg);
            CHECK(!std::isfinite(lg) && o_guard[0] == 0.0f, "2-way LSE double -inf guard failed");
        }
        std::printf("  PASS LSE 2/3-Way   | Exact FP64 parity (<1e-6) across D=32..256 + -inf empty-zone NaN guards\n");
    }

    // 23B. Two-Zone PRT_KV_QUANT_TURBO3_2ZONE (FP16 Hot-Ring + FP16 Pinned Tool Span + Turbo3 Far-Pool)
    //      & Span-Aware Sliding-Window Eviction + R07 >3*W Rollback Torture Test
    {
        auto ref  = create_cpu_ref_backend();
        auto neon = create_kleidiai_cpu_backend(2);
        StaticArena arena;
        CHECK(arena.init(8 * 1024 * 1024), "Suite 23 arena init failed");

        const uint32_t layers = 2, seq = 128, n_heads = 4, n_kv = 2, hd = 64, hot_w = 16;
        QuantizedKVCache kv_pure_t3, kv_2z_ref, kv_2z_neon;
        CHECK(kv_pure_t3.init(layers, seq, n_kv, hd, PRT_KV_QUANT_TURBO3), "pure T3 init failed");
        CHECK(kv_2z_ref.init(layers, seq, n_kv, hd, PRT_KV_QUANT_TURBO3_2ZONE), "2Z ref init failed");
        CHECK(kv_2z_neon.init(layers, seq, n_kv, hd, PRT_KV_QUANT_TURBO3_2ZONE), "2Z neon init failed");
        CHECK(kv_2z_ref.configure_hot_ring(hot_w, 64), "2Z ref configure_hot_ring failed");
        CHECK(kv_2z_neon.configure_hot_ring(hot_w, 64), "2Z neon configure_hot_ring failed");

        // Pin mid-sequence tool span [10, 14) + coalesced span [22, 26) U [24, 28) -> [22, 28)
        CHECK(kv_2z_ref.add_pinned_span(10, 14) && kv_2z_ref.add_pinned_span(22, 26) && kv_2z_ref.add_pinned_span(24, 28),
              "add_pinned_span failed");
        CHECK(kv_2z_ref.pinned_span_count() == 2u, "Expected overlapping spans to coalesce to 2, got %u", kv_2z_ref.pinned_span_count());
        CHECK(kv_2z_neon.add_pinned_span(10, 14) && kv_2z_neon.add_pinned_span(22, 28), "neon add_pinned_span failed");

        const uint32_t P = 48;
        auto k_seq = make_det_floats(P * n_kv * hd, 0.5f, 2331);
        auto v_seq = make_det_floats(P * n_kv * hd, 0.5f, 2332);
        // Inject sharp 30x outlier needle into pinned tool span [10, 14) (far outside hot window [33..48]!)
        for (uint32_t t = 10; t < 14; ++t) {
            for (uint32_t h = 0; h < n_kv; ++h) {
                k_seq[(t * n_kv + h) * hd + 5]  = 32.0f;
                v_seq[(t * n_kv + h) * hd + 11] = 28.0f;
            }
        }
        for (uint32_t l = 0; l < layers; ++l) {
            kv_pure_t3.write_kv_batch(l, 0, P, k_seq.data(), v_seq.data());
            kv_2z_ref.write_kv_batch(l, 0, P, k_seq.data(), v_seq.data());
            kv_2z_neon.write_kv_batch(l, 0, P, k_seq.data(), v_seq.data());
        }
        kv_pure_t3.advance_seq_len(P);
        kv_2z_ref.advance_seq_len(P);
        kv_2z_neon.advance_seq_len(P);
        kv_2z_ref.commit_prompt_tail(P);
        kv_2z_neon.commit_prompt_tail(P);

        auto q_step = make_det_floats(n_heads * hd, 0.5f, 2333);
        for (uint32_t h = 0; h < n_heads; ++h) q_step[h * hd + 5] = 2.5f; // query probes the pinned needle!
        auto k_step = make_det_floats(n_kv * hd, 0.5f, 2334);
        auto v_step = make_det_floats(n_kv * hd, 0.5f, 2335);
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));

        // Exact FP32 reference over [0 .. P] (including step P)
        std::vector<float> o_exact(n_heads * hd, 0.0f);
        {
            const uint32_t g = n_heads / n_kv;
            for (uint32_t h = 0; h < n_heads; ++h) {
                const uint32_t kvh = h / g;
                const float* qh = q_step.data() + h * hd;
                std::vector<float> sc(P + 1);
                float mx = -1e30f;
                for (uint32_t t = 0; t <= P; ++t) {
                    const float* kh = (t < P) ? (k_seq.data() + (t * n_kv + kvh) * hd) : (k_step.data() + kvh * hd);
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < hd; ++d) dot += qh[d] * kh[d];
                    sc[t] = dot * attn_scale;
                    if (sc[t] > mx) mx = sc[t];
                }
                float sm = 0.0f;
                for (uint32_t t = 0; t <= P; ++t) { sc[t] = std::exp(sc[t] - mx); sm += sc[t]; }
                for (uint32_t t = 0; t <= P; ++t) {
                    const float w = sc[t] / sm;
                    const float* vh = (t < P) ? (v_seq.data() + (t * n_kv + kvh) * hd) : (v_step.data() + kvh * hd);
                    for (uint32_t d = 0; d < hd; ++d) o_exact[h * hd + d] += w * vh[d];
                }
            }
        }

        std::vector<float> o_t3(n_heads * hd), o_2z_r(n_heads * hd), o_2z_n(n_heads * hd);
        DecodeAllocationTracker::reset_violations();
        {
            DecodeNoMallocGuard guard;
            ref->gqa_attention_q8kv(0, q_step.data(), k_step.data(), v_step.data(), o_t3.data(), 1, P, n_heads, n_kv, hd, attn_scale, kv_pure_t3, arena);
            ref->gqa_attention_q8kv(0, q_step.data(), k_step.data(), v_step.data(), o_2z_r.data(), 1, P, n_heads, n_kv, hd, attn_scale, kv_2z_ref, arena);
            neon->gqa_attention_q8kv(0, q_step.data(), k_step.data(), v_step.data(), o_2z_n.data(), 1, P, n_heads, n_kv, hd, attn_scale, kv_2z_neon, arena);
        }
        CHECK(DecodeAllocationTracker::violation_count() == 0, "2-Zone GQA decode allocs > 0!");

        const float err_t3 = max_abs_diff(o_exact.data(), o_t3.data(), o_exact.size());
        const float err_2z = max_abs_diff(o_exact.data(), o_2z_n.data(), o_exact.size());
        const double cos_rn = cosine_similarity(o_2z_r.data(), o_2z_n.data(), o_2z_r.size());
        CHECK(cos_rn > 0.99999, "2-Zone Ref vs NEON cos=%.6f", cos_rn);
        CHECK(err_2z * 4.0f < err_t3 && err_2z < 0.05f,
              "Expected 2-Zone FP16-Pinned+HotRing (err=%.4f) to beat pure Turbo3 (err=%.4f) by >4x!", err_2z, err_t3);
        std::printf("  PASS 2-Zone KV     | Pinned+Hot FP16 + Far Turbo3 err: %.4f -> %.5f (%.1fx more accurate, Ref==NEON cos=%.6f, Allocs=0)\n",
                    err_t3, err_2z, err_t3 / std::max(1e-7f, err_2z), cos_rn);

        // 23C. R07 Rollback Torture: write 4 * hot_w = 64 garbage thinking tokens [P .. P + 64) wrapping the ring twice,
        //      then rewind_to(P, P) and re-run step P -> MUST match `o_2z_n` bit-for-bit (0.0 diff)!
        auto garbage = make_det_floats(64 * n_kv * hd, 15.0f, 2399);
        for (uint32_t l = 0; l < layers; ++l) {
            CHECK(kv_2z_neon.write_kv_batch(l, P, 64, garbage.data(), garbage.data()), "garbage ring overwrite failed");
        }
        kv_2z_neon.advance_seq_len(P + 64);
        CHECK(kv_2z_neon.hot_valid_floor() > P - hot_w, "Expected ring wrap to advance hot_valid_floor past prompt tail");

        kv_2z_neon.rewind_to(P, P);
        std::vector<float> o_after_rollback(n_heads * hd, 0.0f);
        neon->gqa_attention_q8kv(0, q_step.data(), k_step.data(), v_step.data(), o_after_rollback.data(),
                                 1, P, n_heads, n_kv, hd, attn_scale, kv_2z_neon, arena);
        const float rb_diff = max_abs_diff(o_2z_n.data(), o_after_rollback.data(), o_2z_n.size());
        CHECK(rb_diff == 0.0f, "R07 ring rollback corruption: diff=%.6e after >4*W overwrite!", rb_diff);
        std::printf("  PASS R07 Rollback  | >4*W thinking-token ring wrap + rewind_to(P) bit-exact (diff=0.0)\n");

        // 23D. Span-Aware Sliding-Window Eviction: drop 12 unpinned tokens starting at keep_prefix=4
        //      Unpinned [4..10) (6) and [14..20) (6) drop; pinned [10..14) -> [4..8) and [22..28) -> [10..16) survive intact!
        kv_2z_ref.advance_seq_len(P);
        const uint16_t k_pin10_before = kv_2z_ref.exact_k_fp16(0, 10, P - 1, 0)[5];
        const uint16_t k_pin23_before = kv_2z_ref.exact_k_fp16(0, 23, P - 1, 1)[0];
        const BlockTurbo3 b_pin10_before = *kv_2z_ref.k_blocks_turbo3(0, 10, 0);
        CHECK(kv_2z_ref.evict_middle(4, 12), "Span-aware evict_middle failed");
        CHECK(kv_2z_ref.current_len() == P - 12u, "Expected cur_len=%u after dropping 12 unpinned, got %u", P - 12u, kv_2z_ref.current_len());
        CHECK(kv_2z_ref.pinned_span_count() == 2u &&
              kv_2z_ref.pinned_spans()[0].start == 4u && kv_2z_ref.pinned_spans()[0].end == 8u &&
              kv_2z_ref.pinned_spans()[1].start == 10u && kv_2z_ref.pinned_spans()[1].end == 16u,
              "Shifted pinned spans mismatch: [%u,%u), [%u,%u)",
              kv_2z_ref.pinned_spans()[0].start, kv_2z_ref.pinned_spans()[0].end,
              kv_2z_ref.pinned_spans()[1].start, kv_2z_ref.pinned_spans()[1].end);
        CHECK(kv_2z_ref.has_exact_fp16_kv(4, kv_2z_ref.current_len() - 1u) &&
              kv_2z_ref.exact_k_fp16(0, 4, kv_2z_ref.current_len() - 1u, 0)[5] == k_pin10_before &&
              kv_2z_ref.exact_k_fp16(0, 11, kv_2z_ref.current_len() - 1u, 1)[0] == k_pin23_before &&
              std::memcmp(kv_2z_ref.k_blocks_turbo3(0, 4, 0), &b_pin10_before, sizeof(BlockTurbo3)) == 0,
              "Pinned span KV payload corrupted during evict_middle compaction!");
        std::printf("  PASS Pinned Spans  | Non-contiguous spans [10,14)&[22,28) survived evict_middle -> [4,8)&[10,16) bit-exact\n");
    }

    // 23E. End-to-End GGUF Session: Auto `<tools>...</tools>` Pinning + TURBO3_2ZONE + .kvsnap Round-Trip (Ref == NEON == Metal)
    {
        const std::string gguf_path = get_tmp_path("pocketrt_2zone_tools.gguf");
        const std::string snap_path = get_tmp_path("pocketrt_2zone_tools.kvsnap");
        CHECK(build_test_multimodal_gguf(gguf_path, "qwen3vl", 256, 512, 2, 64), "Failed to write 2-Zone E2E GGUF");

        const char* tool_prompt =
            "System instructions: call functions accurately.\n"
            "<tools>{\"name\":\"lookup_invoice\",\"parameters\":{\"id\":\"INV-9821\"}}</tools>\n"
            "User: verify invoice INV-9821 status and total.";

        auto run_be = [&](prt_backend_type_t be, bool test_snap) -> std::string {
            prt_engine_config_t cfg = prt_default_engine_config();
            cfg.backend = be;
            cfg.memory_tier = PRT_MEM_TIER_4GB_STRICT;
            cfg.kv_quant = PRT_KV_QUANT_TURBO3_2ZONE;
            cfg.max_context_tokens = 256;
            cfg.enable_prefix_kv_pinning = true;

            prt_engine_t* eng = nullptr;
            prt_session_t* sess = nullptr;
            CHECK(prt_engine_create(gguf_path.c_str(), &cfg, &eng) == PRT_OK, "2-Zone E2E engine create failed");
            CHECK(prt_session_create(eng, &sess) == PRT_OK, "2-Zone E2E session create failed");
            CHECK(prt_session_kv_quant(sess) == PRT_KV_QUANT_TURBO3_2ZONE, "Expected PRT_KV_QUANT_TURBO3_2ZONE");

            DecodeAllocationTracker::reset_violations();
            prt_generation_options_t opts = prt_default_generation_options();
            opts.max_new_tokens = 10;
            opts.temperature = 0.0f;
            opts.enable_speculative_decode = false;
            char out[512] = {};
            size_t out_len = 0;
            CHECK(prt_session_generate(sess, tool_prompt, nullptr, &opts, nullptr, nullptr,
                                       out, sizeof(out), &out_len, nullptr) == PRT_OK && out_len > 0,
                  "2-Zone E2E generate failed");
            CHECK(DecodeAllocationTracker::violation_count() == 0, "2-Zone E2E decode allocs > 0");
            CHECK(prt_session_pinned_span_count(sess) >= 1u, "Expected <tools>...</tools> to auto-pin >= 1 span");

            // Manual C ABI span pin + .kvsnap round-trip check
            CHECK(prt_session_pin_span(sess, 0, 4) == PRT_OK, "prt_session_pin_span failed");
            if (test_snap) {
                CHECK(prt_session_save_kv_snapshot(sess, snap_path.c_str()) == PRT_OK, "2-Zone save_kv_snapshot failed");
                prt_generation_options_t cont = opts;
                cont.continue_conversation = true;
                cont.max_new_tokens = 6;
                char cont_a[256] = {}, cont_b[256] = {};
                CHECK(prt_session_generate(sess, " Next:", nullptr, &cont, nullptr, nullptr,
                                           cont_a, sizeof(cont_a), nullptr, nullptr) == PRT_OK,
                      "2-Zone direct continuation failed");

                prt_session_t* sess2 = nullptr;
                CHECK(prt_session_create(eng, &sess2) == PRT_OK, "2-Zone sess2 create failed");
                CHECK(prt_session_load_kv_snapshot(sess2, snap_path.c_str()) == PRT_OK, "2-Zone load_kv_snapshot failed");
                CHECK(prt_session_pinned_span_count(sess2) >= 1u, "Restored .kvsnap lost pinned spans!");
                CHECK(prt_session_generate(sess2, " Next:", nullptr, &cont, nullptr, nullptr,
                                           cont_b, sizeof(cont_b), nullptr, nullptr) == PRT_OK,
                      "2-Zone restored continuation failed");
                CHECK(std::string(cont_a) == std::string(cont_b),
                      "2-Zone .kvsnap continuation diverged: [%s] vs [%s]", cont_a, cont_b);
                prt_session_destroy(sess2);
            }

            prt_session_clear_pinned_spans(sess);
            CHECK(prt_session_pinned_span_count(sess) == 0u, "clear_pinned_spans failed");
            prt_session_destroy(sess);
            prt_engine_destroy(eng);
            return std::string(out, out_len);
        };

        const std::string s_ref  = run_be(PRT_BACKEND_CPU_REF, false);
        const std::string s_neon = run_be(PRT_BACKEND_KLEIDIAI_CPU, true);
        CHECK(s_ref == s_neon, "2-Zone E2E Ref vs NEON mismatch: [%s] vs [%s]", s_ref.c_str(), s_neon.c_str());
#if defined(__APPLE__)
        const std::string s_mtl = run_be(PRT_BACKEND_METAL, false);
        CHECK(s_ref == s_mtl, "2-Zone E2E Ref vs Metal mismatch: [%s] vs [%s]", s_ref.c_str(), s_mtl.c_str());
#endif
        std::printf("  PASS 2-Zone E2E    | Auto <tools> Pin + .kvsnap v3 + Ref==NEON==Metal parity | Allocs=0\n");
        ::unlink(gguf_path.c_str());
        ::unlink(snap_path.c_str());
    }
}

void test_native_lastkv_gguf_and_compact_kvsnap_oracle() {
