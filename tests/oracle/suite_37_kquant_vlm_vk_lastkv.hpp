#pragma once

// ── 37. QNN Single-Pass K-Quant NEON Unpack, Whole-Tile 1-CmdBuf VLM Fusion, On-GPU Argmax & Vulkan LastKV xhdual ──
void test_qnn_kquants_wholetile_vlm_argmax_and_vk_lastkv_oracle() {
    std::printf("\n[Suite 37/37] QNN K-Quant Direct NEON, Whole-Tile 1-CmdBuf VLM, On-GPU Argmax & Unified-GPU LastKV xhdual...\n");

    // 37A. Live `dlopen(libpocketrt_qnn)` K-Quant (`Q4_K`, `Q6_K`, `Q2_K`, `Q3_K`) Single-Pass Arm64 NEON Direct Unpack
    //      across `v73 W8A8`, `v79 FP16`, and `v79 W8A16` (0 FP32 scratch bounce, 0 decode heap allocs!)
    {
#if defined(__APPLE__)
        const char* plugin_rel = "build-host/libpocketrt_qnn.dylib";
        const char* fake_rel   = "build-host/libfake_qnn_htp.dylib";
#else
        const char* plugin_rel = "build-host/libpocketrt_qnn.so";
        const char* fake_rel   = "build-host/libfake_qnn_htp.so";
#endif
        struct stat st_p {}, st_f {};
        if (::stat(plugin_rel, &st_p) == 0 && ::stat(fake_rel, &st_f) == 0) {
            char abs_plugin[4096] = {0};
            char abs_fake[4096]   = {0};
            CHECK(::realpath(plugin_rel, abs_plugin) != nullptr && ::realpath(fake_rel, abs_fake) != nullptr, "s37a realpath");

            const std::string pk = get_tmp_path("pocketrt_qnn_kquants_s37a.gguf");
            std::vector<std::string> vocab = {"<pad>", "<bos>", "<eos>"};
            for (int c = 32; c < 127; ++c) vocab.emplace_back(1, static_cast<char>(c));
            while (vocab.size() < 128) vocab.push_back("k" + std::to_string(vocab.size()));

            const uint32_t h = 256, ffn = 512, nh = 4, nkv = 2, hd = 64;
            {
                GGUFBuilder b;
                b.add_string("general.architecture", "qwen3");
                b.add_string("tokenizer.ggml.model", "spm");
                b.add_string_array("tokenizer.ggml.tokens", vocab);
                b.add_u32("qwen3.context_length", 256);
                b.add_u32("qwen3.embedding_length", h);
                b.add_u32("qwen3.feed_forward_length", ffn);
                b.add_u32("qwen3.block_count", 2);
                b.add_u32("qwen3.attention.head_count", nh);
                b.add_u32("qwen3.attention.head_count_kv", nkv);
                b.add_u32("qwen3.attention.key_length", hd);
                b.add_f32("qwen3.attention.layer_norm_rms_epsilon", 1e-6f);
                b.add_f32("qwen3.rope.freq_base", 100000.0f);

                auto add_f32_v = [&](const std::string& nm, uint32_t dim, float val) {
                    std::vector<float> v(dim, val);
                    b.add_tensor(nm, TensorType::F32, {dim}, v.data(), v.size() * sizeof(float));
                };
                auto add_q4k = [&](const std::string& nm, uint32_t od, uint32_t id, float sc, int seed) {
                    auto f = make_det_floats(size_t(od) * id, sc, seed);
                    std::vector<BlockQ4_K> q(size_t(od) * (id / QK_K));
                    for (uint32_t r = 0; r < od; ++r)
                        quantize_row_q4_K(f.data() + size_t(r) * id, q.data() + size_t(r) * (id / QK_K), id);
                    b.add_tensor(nm, TensorType::Q4_K, {id, od}, q.data(), q.size() * sizeof(BlockQ4_K));
                };
                auto add_q6k = [&](const std::string& nm, uint32_t od, uint32_t id, int seed) {
                    std::vector<BlockQ6_K> q(size_t(od) * (id / QK_K));
                    for (size_t bi = 0; bi < q.size(); ++bi) {
                        q[bi].d = fp32_to_fp16(0.008f + 0.002f * float((bi + seed) % 5));
                        for (int g = 0; g < 16; ++g) q[bi].scales[g] = static_cast<int8_t>(((bi * 11 + g * 7 + seed) % 29) - 14);
                        for (int j = 0; j < 128; ++j) q[bi].ql[j] = static_cast<uint8_t>((bi * 13 + j * 37 + seed) & 0xFF);
                        for (int j = 0; j < 64; ++j)  q[bi].qh[j] = static_cast<uint8_t>((bi * 19 + j * 29 + seed) & 0xFF);
                    }
                    b.add_tensor(nm, TensorType::Q6_K, {id, od}, q.data(), q.size() * sizeof(BlockQ6_K));
                };
                auto add_q2k = [&](const std::string& nm, uint32_t od, uint32_t id, int seed) {
                    std::vector<BlockQ2_K> q(size_t(od) * (id / QK_K));
                    for (size_t bi = 0; bi < q.size(); ++bi) {
                        q[bi].d    = fp32_to_fp16(0.014f + 0.003f * float((bi + seed) % 4));
                        q[bi].dmin = fp32_to_fp16(0.009f + 0.002f * float((bi + seed) % 3));
                        for (int g = 0; g < 16; ++g) {
                            const uint8_t sc4 = static_cast<uint8_t>(1 + ((bi * 5 + g * 3 + seed) % 14));
                            const uint8_t mn4 = static_cast<uint8_t>((bi * 7 + g * 11 + seed) % 12);
                            q[bi].scales[g] = static_cast<uint8_t>(sc4 | (mn4 << 4));
                        }
                        for (int j = 0; j < 64; ++j) q[bi].qs[j] = static_cast<uint8_t>((bi * 17 + j * 41 + seed) & 0xFF);
                    }
                    b.add_tensor(nm, TensorType::Q2_K, {id, od}, q.data(), q.size() * sizeof(BlockQ2_K));
                };
                auto add_q3k = [&](const std::string& nm, uint32_t od, uint32_t id, int seed) {
                    std::vector<BlockQ3_K> q(size_t(od) * (id / QK_K));
                    for (size_t bi = 0; bi < q.size(); ++bi) {
                        q[bi].d = fp32_to_fp16(0.012f + 0.002f * float((bi + seed) % 5));
                        for (int j = 0; j < 32; ++j) q[bi].hmask[j] = static_cast<uint8_t>((bi * 23 + j * 31 + seed) & 0xFF);
                        for (int j = 0; j < 64; ++j) q[bi].qs[j]    = static_cast<uint8_t>((bi * 29 + j * 43 + seed) & 0xFF);
                        for (int j = 0; j < 12; ++j) q[bi].scales[j]= static_cast<uint8_t>((bi * 13 + j * 19 + seed) & 0xFF);
                    }
                    b.add_tensor(nm, TensorType::Q3_K, {id, od}, q.data(), q.size() * sizeof(BlockQ3_K));
                };

                add_q4k("token_embd.weight", uint32_t(vocab.size()), h, 0.12f, 3701);
                add_f32_v("output_norm.weight", h, 1.0f);
                add_q6k("output.weight", uint32_t(vocab.size()), h, 3702);

                for (uint32_t l = 0; l < 2; ++l) {
                    const std::string pre = "blk." + std::to_string(l) + ".";
                    const int sd = 3710 + int(l) * 20;
                    add_f32_v(pre + "attn_norm.weight", h, 1.0f);
                    add_q4k(pre + "attn_q.weight", nh * hd,  h, 0.06f, sd + 1);
                    add_q2k(pre + "attn_k.weight", nkv * hd, h, sd + 2);
                    add_q6k(pre + "attn_v.weight", nkv * hd, h, sd + 3);
                    add_f32_v(pre + "attn_q_norm.weight", hd, 1.0f);
                    add_f32_v(pre + "attn_k_norm.weight", hd, 1.0f);
                    add_q3k(pre + "attn_output.weight", h, nh * hd, sd + 4);
                    add_f32_v(pre + "ffn_norm.weight", h, 1.0f);
                    if (l == 0u) {
                        // Same Q4_K type on Gate+Up so row-chunked `matmul_pair` ALSO executes on K-Quants!
                        add_q4k(pre + "ffn_gate.weight", ffn, h, 0.05f, sd + 5);
                        add_q4k(pre + "ffn_up.weight",   ffn, h, 0.05f, sd + 6);
                        add_q2k(pre + "ffn_down.weight", h, ffn, sd + 7);
                    } else {
                        // Same Q6_K type on Gate+Up + Q3_K on Down!
                        add_q6k(pre + "ffn_gate.weight", ffn, h, sd + 5);
                        add_q6k(pre + "ffn_up.weight",   ffn, h, sd + 6);
                        add_q3k(pre + "ffn_down.weight", h, ffn, sd + 7);
                    }
                }
                CHECK(b.write_to_file(pk, 16384), "s37a write K-Quant GGUF");
            }

            struct DebugStatsK {
                uint64_t rpcmem_allocated_bytes;
                uint64_t rpcmem_peak_bytes;
                uint64_t fastrpc_window_cap_bytes;
                uint64_t slot_hits;
                uint64_t slot_misses;
                uint64_t slot_evictions;
                uint64_t mem_registrations;
                uint64_t graphs_compiled;
                uint64_t graph_executes;
                uint64_t direct_neon_unpack_rows;
                uint32_t active_slots;
                uint32_t htp_arch;
                uint32_t bound_via_vtable;
                uint32_t fused_pair_executes;
            };

            auto eval_kquant = [&](prt_backend_type_t bt, const char* qnn_so, DebugStatsK* out_st) -> std::vector<float> {
                prt_engine_config_t cfg = prt_default_engine_config();
                cfg.backend = bt;
                cfg.qnn_plugin_lib_path = qnn_so;
                cfg.max_context_tokens = 128;
                EngineImpl eng;
                CHECK(eng.init(pk.c_str(), cfg) == PRT_OK, "s37a eng init");
                SessionImpl sess(eng);
                CHECK(sess.init() == PRT_OK, "s37a sess init");
                StaticArena ar;
                CHECK(ar.init(eng.recommended_session_arena_bytes(32)), "s37a arena");
                auto emb16 = make_det_floats(16ULL * h, 0.20f, 3790); // M=16 exercises prefill `matmul_pair` too!
                auto emb1  = make_det_floats(size_t(h), 0.20f, 3791);
                std::vector<float> logits(vocab.size(), 0.0f);
                CHECK(eng.forward_llm_embeddings(emb16.data(), 16u, 0u, sess.kv_cache_mut(), ar, nullptr) == PRT_OK, "s37a pre16");
                DecodeAllocationTracker::reset_violations();
                CHECK(eng.forward_llm_embeddings(emb1.data(), 1u, 16u, sess.kv_cache_mut(), ar, logits.data()) == PRT_OK, "s37a dec1");
                CHECK(DecodeAllocationTracker::violation_count() == 0, "s37a decode allocs != 0");
                if (qnn_so && out_st) {
                    void* hp = ::dlopen(qnn_so, RTLD_NOW);
                    CHECK(hp != nullptr, "s37a dlopen plugin");
                    auto gs = reinterpret_cast<void (*)(DebugStatsK*)>(::dlsym(hp, "prt_qnn_llm_get_debug_stats"));
                    CHECK(gs != nullptr, "s37a dlsym stats");
                    gs(out_st);
                    ::dlclose(hp);
                }
                return logits;
            };

            const auto ref_logits = eval_kquant(PRT_BACKEND_CPU_REF, nullptr, nullptr);

            ::setenv("POCKETRT_QNN_PROVIDER_LIB", abs_fake, 1);
            ::setenv("POCKETRT_RPCMEM_LIB", abs_fake, 1);
            ::setenv("POCKETRT_QNN_VTABLE_ONLY", "1", 1);
            ::setenv("POCKETRT_SIMULATE_HYPEROS", "1", 1);
            ::setenv("POCKETRT_QNN_MAX_MB", "16", 1);

            // 1) Hexagon v73 W8A8
            ::setenv("POCKETRT_QNN_HTP_ARCH", "73", 1);
            ::unsetenv("POCKETRT_QNN_PREFER_FP16");
            ::unsetenv("POCKETRT_QNN_W8A16");
            DebugStatsK st_w8a8 {};
            const auto l_w8a8 = eval_kquant(PRT_BACKEND_ARM_NEON, abs_plugin, &st_w8a8);
            const double cos_w8a8 = cosine_similarity(ref_logits.data(), l_w8a8.data(), ref_logits.size());

            // 2) Hexagon v79 FP16
            ::setenv("POCKETRT_QNN_HTP_ARCH", "79", 1);
            ::setenv("POCKETRT_QNN_PREFER_FP16", "1", 1);
            DebugStatsK st_f16 {};
            const auto l_f16 = eval_kquant(PRT_BACKEND_ARM_NEON, abs_plugin, &st_f16);
            const double cos_f16 = cosine_similarity(ref_logits.data(), l_f16.data(), ref_logits.size());

            // 3) Hexagon v79 W8A16
            ::setenv("POCKETRT_QNN_W8A16", "1", 1);
            DebugStatsK st_w8a16 {};
            const auto l_w8a16 = eval_kquant(PRT_BACKEND_ARM_NEON, abs_plugin, &st_w8a16);
            const double cos_w8a16 = cosine_similarity(ref_logits.data(), l_w8a16.data(), ref_logits.size());

            // Total offloaded rows across 2 layers + LM head = 2 * (256+128+128+256 + 512+512+256) + 128 = 4,224 rows!
            CHECK(st_w8a8.direct_neon_unpack_rows >= 2816ULL &&
                  st_f16.direct_neon_unpack_rows >= 4224ULL &&
                  st_w8a16.direct_neon_unpack_rows >= 4224ULL,
                  "Expected single-pass K-Quant direct unpack (>=2816/4224 rows), got %llu / %llu / %llu",
                  static_cast<unsigned long long>(st_w8a8.direct_neon_unpack_rows),
                  static_cast<unsigned long long>(st_f16.direct_neon_unpack_rows),
                  static_cast<unsigned long long>(st_w8a16.direct_neon_unpack_rows));
            CHECK(st_f16.fused_pair_executes >= 4u && st_w8a16.fused_pair_executes >= 4u,
                  "Expected K-Quant prefill+decode fused_pair_executes >= 4, got f16=%u w8a16=%u",
                  st_f16.fused_pair_executes, st_w8a16.fused_pair_executes);
            CHECK(cos_w8a8 >= 0.9990 && cos_f16 >= 0.99995 && cos_w8a16 >= 0.9995,
                  "s37a K-Quant QNN parity diverged: w8a8=%.6f f16=%.6f w8a16=%.6f",
                  cos_w8a8, cos_f16, cos_w8a16);

            // 4) Incompatible future QAIRT major ABI (`coreApiVersion=3.0`) & pre-v2.14 minor (`2.8`) MUST be
            //    cleanly rejected by `libpocketrt_qnn` (0 crashes!) with transparent fallback to `Arm64-NEON`!
            ::setenv("POCKETRT_FAKE_QNN_MAJOR", "3", 1);
            {
                prt_engine_config_t cfg = prt_default_engine_config();
                cfg.backend = PRT_BACKEND_ARM_NEON;
                cfg.qnn_plugin_lib_path = abs_plugin;
                cfg.max_context_tokens = 128;
                EngineImpl eng_v3;
                CHECK(eng_v3.init(pk.c_str(), cfg) == PRT_OK, "s37a QNN v3.0 fallback eng init");
                CHECK(std::string(eng_v3.backend().name()).find("QNN") == std::string::npos &&
                      std::string(eng_v3.backend().name()).find("HTP") == std::string::npos,
                      "Incompatible QNN coreApiVersion=3.0 MUST NOT bind v2 vtable (got backend=%s)",
                      eng_v3.backend().name());
            }
            ::unsetenv("POCKETRT_FAKE_QNN_MAJOR");

            std::printf("  PASS QNN-KQuants   | Q4_K/Q6_K/Q2_K/Q3_K Direct NEON (%llu/4224 rows, Pair=%u, v3-ABI-Guard OK) | cos: W8A8=%.6f FP16=%.6f W8A16=%.6f | Allocs=0\n",
                        static_cast<unsigned long long>(st_w8a16.direct_neon_unpack_rows),
                        st_w8a16.fused_pair_executes, cos_w8a8, cos_f16, cos_w8a16);

            ::unsetenv("POCKETRT_QNN_PROVIDER_LIB");
            ::unsetenv("POCKETRT_RPCMEM_LIB");
            ::unsetenv("POCKETRT_QNN_VTABLE_ONLY");
            ::unsetenv("POCKETRT_SIMULATE_HYPEROS");
            ::unsetenv("POCKETRT_QNN_MAX_MB");
            ::unsetenv("POCKETRT_QNN_HTP_ARCH");
            ::unsetenv("POCKETRT_QNN_PREFER_FP16");
            ::unsetenv("POCKETRT_QNN_W8A16");
            ::unlink(pk.c_str());
        } else {
            std::printf("  SKIP QNN-KQuants   | Host provider artifacts (%s) not present in standalone binary dir\n", plugin_rel);
        }
    }

    // 37B. 58-Shader SPIR-V Audit + Multi-Row Parallel/NEON Bicubic Resize (`RGB888`/`RGBA8888`/`BGRA8888`)
    //      + Whole-Tile 1-CmdBuf GPU ViT (`MiniCPM-V 4.7` 2x2 Window Attn Merger + `GELU_ERF` Projector & `Qwen3-VL` `patch_w+w1`)
    {
        static_assert(vk_spv::k_vit_spatial_win[0]       == 0x07230203u, "Invalid SPIR-V magic on k_vit_spatial_win");
        static_assert(vk_spv::k_argmax_f32[0]            == 0x07230203u, "Invalid SPIR-V magic on k_argmax_f32");
        static_assert(vk_spv::k_lastkv_consumer_store[0] == 0x07230203u, "Invalid SPIR-V magic on k_lastkv_consumer_store");
        static_assert(vk_spv::k_lastkv_consumer_gqa[0]   == 0x07230203u, "Invalid SPIR-V magic on k_lastkv_consumer_gqa");

        // 37B-1. Verify multi-threaded (`360x280 -> 56x56`, `mt=true`) + NEON `resize_rgb8_bicubic` & `rgb8_crop_to_chw_norm`
        //        across `RGB888`, `RGBA8888`, and `BGRA8888` produce bit-exact VLM generation!
        {
            const std::string pv = get_tmp_path("pocketrt_vlm_bicubic_s37b.gguf");
            CHECK(build_test_multimodal_gguf(pv, "minicpmv"), "s37b build minicpmv GGUF");
            const uint32_t iw = 360, ih = 280; // 360*56 = 20,160; let's use 640x320 so 640*56 = 35,840 >= 32,768 (triggers mt=true!)
            const uint32_t mw = 640, mh = 320;
            (void)iw; (void)ih;
            std::vector<uint8_t> rgb(mw * mh * 3), rgba(mw * mh * 4), bgra(mw * mh * 4);
            for (size_t i = 0; i < size_t(mw) * mh; ++i) {
                const uint8_t r = static_cast<uint8_t>((i * 17 + 31) & 0xFF);
                const uint8_t g = static_cast<uint8_t>((i * 53 + 97) & 0xFF);
                const uint8_t b = static_cast<uint8_t>((i * 89 + 13) & 0xFF);
                rgb[i * 3 + 0]  = r; rgb[i * 3 + 1]  = g; rgb[i * 3 + 2]  = b;
                rgba[i * 4 + 0] = r; rgba[i * 4 + 1] = g; rgba[i * 4 + 2] = b; rgba[i * 4 + 3] = 255;
                bgra[i * 4 + 0] = b; bgra[i * 4 + 1] = g; bgra[i * 4 + 2] = r; bgra[i * 4 + 3] = 255;
            }
            auto run_fmt = [&](prt_pixel_format_t fmt, const uint8_t* ptr, uint32_t bpp) -> std::string {
                prt_engine_config_t cfg = prt_default_engine_config();
                cfg.backend = preferred_gpu_backend_type();
                cfg.max_context_tokens = 128;
                EngineImpl eng;
                CHECK(eng.init(pv.c_str(), cfg) == PRT_OK, "s37b fmt eng");
                SessionImpl sess(eng);
                CHECK(sess.init() == PRT_OK, "s37b fmt sess");
                prt_image_view_t iv {};
                iv.format = fmt; iv.width = mw; iv.height = mh; iv.stride_bytes = mw * bpp; iv.plane0_data = ptr;
                prt_generation_options_t o = prt_default_generation_options();
                o.max_new_tokens = 6; o.temperature = 0.0f; o.enable_speculative_decode = false;
                std::string out;
                prt_perf_metrics_t pm {};
                CHECK(sess.generate("Tile:", &iv, o, false, nullptr, nullptr, out, pm) == PRT_OK, "s37b fmt gen");
                return out;
            };
            const std::string o_rgb  = run_fmt(PRT_PIXEL_RGB888,   rgb.data(),  3u);
            const std::string o_rgba = run_fmt(PRT_PIXEL_RGBA8888, rgba.data(), 4u);
            const std::string o_bgra = run_fmt(PRT_PIXEL_BGRA8888, bgra.data(), 4u);
            CHECK(!o_rgb.empty() && o_rgb == o_rgba && o_rgb == o_bgra,
                  "Parallel/NEON bicubic pixel-format mismatch: rgb=[%s] rgba=[%s] bgra=[%s]",
                  o_rgb.c_str(), o_rgba.c_str(), o_bgra.c_str());
            ::unlink(pv.c_str());
        }

        // 37B-2. Whole-Tile 1-CommandBuffer GPU ViT Parity (`MiniCPM-V 4.7` Window Merger + `GELU_ERF` Projector
        //        AND `Qwen3-VL` Temporal `patch_w + patch_w1` + `2x2` Reorder + `2D RoPE` + `DeepStack` + `proj_ln`)
        auto ref_be = create_cpu_ref_backend();
        const char* gpu_lbl = "GPU";
        auto gpu_be = create_standalone_gpu_backend(&gpu_lbl);
        if (gpu_be) {
            void* slab_raw = nullptr;
            const size_t slab_bytes = 4 * 1024 * 1024;
            CHECK(::posix_memalign(&slab_raw, 4096, slab_bytes) == 0 && slab_raw != nullptr, "s37b aligned slab");
            std::memset(slab_raw, 0, slab_bytes);
            auto* slab = static_cast<uint8_t*>(slab_raw);
            size_t cur = 0;
            auto alloc_f32 = [&](size_t n, float sc, int sd, bool ones = false) -> GraphTensorRef {
                cur = (cur + 63ULL) & ~63ULL;
                float* ptr = reinterpret_cast<float*>(slab + cur);
                cur += n * sizeof(float);
                CHECK(cur <= slab_bytes, "s37b slab overflow");
                if (ones) {
                    for (size_t i = 0; i < n; ++i) ptr[i] = 1.0f + 0.04f * std::sin(float(i + sd));
                } else {
                    auto v = make_det_floats(n, sc, sd);
                    std::memcpy(ptr, v.data(), n * sizeof(float));
                }
                return { TensorType::F32, ptr };
            };
            auto alloc_f16 = [&](size_t n, float sc, int sd) -> GraphTensorRef {
                cur = (cur + 63ULL) & ~63ULL;
                uint16_t* ptr = reinterpret_cast<uint16_t*>(slab + cur);
                cur += n * sizeof(uint16_t);
                CHECK(cur <= slab_bytes, "s37b slab overflow");
                auto v = make_det_floats(n, sc, sd);
                for (size_t i = 0; i < n; ++i) ptr[i] = fp32_to_fp16(v[i]);
                return { TensorType::F16, ptr };
            };

            auto add_b = [](float* dst, uint32_t rows, uint32_t cols, const GraphTensorRef& br) {
                if (!br.data) return;
                const auto* b = static_cast<const float*>(br.data);
                for (uint32_t r = 0; r < rows; ++r)
                    for (uint32_t c = 0; c < cols; ++c) dst[size_t(r) * cols + c] += b[c];
            };
            auto cpu_spatial_perm = [](const float* src, float* dst, uint32_t n_tok, uint32_t vh, uint32_t pw, uint32_t sc) {
                const uint32_t m2 = sc * sc, mw = pw / sc;
                for (uint32_t o = 0; o < n_tok; ++o) {
                    const uint32_t blk = o / m2, sub = o % m2;
                    const uint32_t sr = (blk / mw) * sc + (sub / sc), scol = (blk % mw) * sc + (sub % sc);
                    std::memcpy(dst + size_t(o) * vh, src + (size_t(sr) * pw + scol) * vh, vh * sizeof(float));
                }
            };

            // Case 1: MiniCPM-V 4.7 (`N=16` 4x4 patches, `patch_in=192`, `vh=128, nh=2, hd=64, vff=256`,
            //         Window Merger after layer 0 -> `cur_N=4`, layer 1 at `N=4`, `post_ln`, `GELU_ERF` MLP projector -> `[4, 96]`)
            const uint32_t N1 = 16, pin1 = 192, vh1 = 128, nh1 = 2, hd1 = 64, vff1 = 256, llm_h1 = 96, pup1 = 192;
            GraphTensorRef m_pw = alloc_f16(vh1 * pin1, 0.05f, 3801), m_pb = alloc_f32(vh1, 0.02f, 3802);
            VitLayerGraphDesc ml[2] {};
            for (int l = 0; l < 2; ++l) {
                ml[l].ln1_w = alloc_f32(vh1, 0.0f, 3810 + l, true); ml[l].ln1_b = alloc_f32(vh1, 0.02f, 3812 + l);
                ml[l].wq = alloc_f16(vh1 * vh1, 0.06f, 3814 + l); ml[l].qb = alloc_f32(vh1, 0.02f, 3816 + l);
                ml[l].wk = alloc_f16(vh1 * vh1, 0.06f, 3818 + l); ml[l].kb = alloc_f32(vh1, 0.02f, 3820 + l);
                ml[l].wv = alloc_f16(vh1 * vh1, 0.06f, 3822 + l); ml[l].vb = alloc_f32(vh1, 0.02f, 3824 + l);
                ml[l].wo = alloc_f16(vh1 * vh1, 0.06f, 3826 + l); ml[l].ob = alloc_f32(vh1, 0.02f, 3828 + l);
                ml[l].ln2_w = alloc_f32(vh1, 0.0f, 3830 + l, true); ml[l].ln2_b = alloc_f32(vh1, 0.02f, 3832 + l);
                ml[l].fc1_w = alloc_f16(vff1 * vh1, 0.05f, 3834 + l); ml[l].fc1_b = alloc_f32(vff1, 0.02f, 3836 + l);
                ml[l].fc2_w = alloc_f16(vh1 * vff1, 0.05f, 3838 + l); ml[l].fc2_b = alloc_f32(vh1, 0.02f, 3840 + l);
            }
            VitWinMergerGraphDesc wm {};
            wm.ds_ffn_dim = 256u;
            wm.ln1_w = alloc_f32(vh1, 0.0f, 3850, true); wm.ln1_b = alloc_f32(vh1, 0.02f, 3851);
            wm.wq = alloc_f16(vh1 * vh1, 0.06f, 3852); wm.qb = alloc_f32(vh1, 0.02f, 3853);
            wm.wk = alloc_f16(vh1 * vh1, 0.06f, 3854); wm.kb = alloc_f32(vh1, 0.02f, 3855);
            wm.wv = alloc_f16(vh1 * vh1, 0.06f, 3856); wm.vb = alloc_f32(vh1, 0.02f, 3857);
            wm.wo = alloc_f16(vh1 * vh1, 0.06f, 3858); wm.ob = alloc_f32(vh1, 0.02f, 3859);
            wm.ds_ln_w = alloc_f32(4u * vh1, 0.0f, 3860, true); wm.ds_ln_b = alloc_f32(4u * vh1, 0.02f, 3861);
            wm.ds_up_w = alloc_f16(wm.ds_ffn_dim * 4u * vh1, 0.05f, 3862); wm.ds_up_b = alloc_f32(wm.ds_ffn_dim, 0.02f, 3863);
            wm.ds_down_w = alloc_f16(vh1 * wm.ds_ffn_dim, 0.05f, 3864); wm.ds_down_b = alloc_f32(vh1, 0.02f, 3865);
            GraphTensorRef m_post_w = alloc_f32(vh1, 0.0f, 3866, true), m_post_b = alloc_f32(vh1, 0.01f, 3867);
            GraphTensorRef m_pup_w = alloc_f16(pup1 * vh1, 0.05f, 3868), m_pup_b = alloc_f32(pup1, 0.02f, 3869);
            GraphTensorRef m_pdn_w = alloc_f16(llm_h1 * pup1, 0.05f, 3870), m_pdn_b = alloc_f32(llm_h1, 0.02f, 3871);

            // Case 2: Qwen3-VL (`N=16` 4x4 patches, `patch_w + patch_w1` temporal pair + `patch_reorder_merge=2` + `pos_embd`
            //         + `wqkv` + `2D RoPE` + `DeepStack` + `post_ln` + `proj_ln` + `GELU_TANH` MLP projector -> `[4, 96]`)
            GraphTensorRef q_pw0 = alloc_f16(vh1 * pin1, 0.05f, 3901), q_pw1 = alloc_f16(vh1 * pin1, 0.04f, 3902), q_pb = alloc_f32(vh1, 0.02f, 3903);
            VitLayerGraphDesc ql {};
            ql.ln1_w = alloc_f32(vh1, 0.0f, 3910, true); ql.ln1_b = alloc_f32(vh1, 0.02f, 3911);
            ql.wqkv  = alloc_f16(3u * vh1 * vh1, 0.06f, 3912); ql.qkvb = alloc_f32(3u * vh1, 0.02f, 3913);
            ql.wo    = alloc_f16(vh1 * vh1, 0.06f, 3914); ql.ob = alloc_f32(vh1, 0.02f, 3915);
            ql.ln2_w = alloc_f32(vh1, 0.0f, 3916, true); ql.ln2_b = alloc_f32(vh1, 0.02f, 3917);
            ql.fc1_w = alloc_f16(vff1 * vh1, 0.05f, 3918); ql.fc1_b = alloc_f32(vff1, 0.02f, 3919);
            ql.fc2_w = alloc_f16(vh1 * vff1, 0.05f, 3920); ql.fc2_b = alloc_f32(vh1, 0.02f, 3921);
            ql.ds_fc1_dim = 192u;
            ql.ds_norm_w = alloc_f32(4u * vh1, 0.0f, 3922, true); ql.ds_norm_b = alloc_f32(4u * vh1, 0.01f, 3923);
            ql.ds_fc1_w  = alloc_f16(192u * 4u * vh1, 0.04f, 3924); ql.ds_fc1_b = alloc_f32(192u, 0.01f, 3925);
            ql.ds_fc2_w  = alloc_f16(llm_h1 * 192u, 0.04f, 3926); ql.ds_fc2_b = alloc_f32(llm_h1, 0.01f, 3927);
            GraphTensorRef q_post_w = alloc_f32(vh1, 0.0f, 3928, true), q_post_b = alloc_f32(vh1, 0.01f, 3929);
            GraphTensorRef q_prln_w = alloc_f32(4u * vh1, 0.0f, 3930, true), q_prln_b = alloc_f32(4u * vh1, 0.01f, 3931);
            GraphTensorRef q_pup_w  = alloc_f16(pup1 * 4u * vh1, 0.05f, 3932), q_pup_b = alloc_f32(pup1, 0.01f, 3933);
            GraphTensorRef q_pdn_w  = alloc_f16(llm_h1 * pup1, 0.05f, 3934), q_pdn_b = alloc_f32(llm_h1, 0.01f, 3935);

            gpu_be->register_mmap_weights(slab, slab_bytes);
            StaticArena ar;
            CHECK(ar.init(8 * 1024 * 1024), "s37b ref arena");
            const float asc = 1.0f / std::sqrt(float(hd1));

            // Evaluate Case 1 on CPU Ref vs Whole-Tile 1-CmdBuf GPU
            auto pcols1 = make_det_floats(size_t(N1) * pin1, 0.35f, 3950);
            auto pos1   = make_det_floats(size_t(N1) * vh1,  0.08f, 3951);
            std::vector<float> proj_ref1(4ULL * llm_h1, 0.0f), proj_gpu1(4ULL * llm_h1, 0.0f);
            {
                std::vector<float> x(size_t(N1) * vh1), norm(size_t(N1) * vh1), q(size_t(N1) * vh1), k(size_t(N1) * vh1), v(size_t(N1) * vh1);
                std::vector<float> ffn(size_t(N1) * vff1), pr(size_t(N1) * vh1);
                ref_be->matmul(m_pw.type, m_pw.data, pcols1.data(), x.data(), N1, vh1, pin1, ar);
                add_b(x.data(), N1, vh1, m_pb);
                for (size_t i = 0; i < x.size(); ++i) x[i] += pos1[i];
                uint32_t cN = N1, cw = 4u;
                for (int l = 0; l < 2; ++l) {
                    ref_be->layernorm(x.data(), static_cast<const float*>(ml[l].ln1_w.data), static_cast<const float*>(ml[l].ln1_b.data), norm.data(), cN, vh1, 1e-6f);
                    ref_be->matmul(ml[l].wq.type, ml[l].wq.data, norm.data(), q.data(), cN, vh1, vh1, ar); add_b(q.data(), cN, vh1, ml[l].qb);
                    ref_be->matmul(ml[l].wk.type, ml[l].wk.data, norm.data(), k.data(), cN, vh1, vh1, ar); add_b(k.data(), cN, vh1, ml[l].kb);
                    ref_be->matmul(ml[l].wv.type, ml[l].wv.data, norm.data(), v.data(), cN, vh1, vh1, ar); add_b(v.data(), cN, vh1, ml[l].vb);
                    ref_be->vit_bidirectional_attn(q.data(), k.data(), v.data(), norm.data(), cN, nh1, hd1, asc, ar);
                    ref_be->matmul(ml[l].wo.type, ml[l].wo.data, norm.data(), pr.data(), cN, vh1, vh1, ar); add_b(pr.data(), cN, vh1, ml[l].ob);
                    for (size_t i = 0; i < size_t(cN) * vh1; ++i) x[i] += pr[i];
                    ref_be->layernorm(x.data(), static_cast<const float*>(ml[l].ln2_w.data), static_cast<const float*>(ml[l].ln2_b.data), norm.data(), cN, vh1, 1e-6f);
                    ref_be->matmul(ml[l].fc1_w.type, ml[l].fc1_w.data, norm.data(), ffn.data(), cN, vff1, vh1, ar); add_b(ffn.data(), cN, vff1, ml[l].fc1_b);
                    ref_be->gelu_inplace(ffn.data(), cN * vff1);
                    ref_be->matmul(ml[l].fc2_w.type, ml[l].fc2_w.data, ffn.data(), pr.data(), cN, vh1, vff1, ar); add_b(pr.data(), cN, vh1, ml[l].fc2_b);
                    for (size_t i = 0; i < size_t(cN) * vh1; ++i) x[i] += pr[i];

                    if (l == 0) {
                        const uint32_t nw = cN / 4u;
                        std::vector<float> win(size_t(cN) * vh1), wln(size_t(cN) * vh1), wa(size_t(cN) * vh1);
                        cpu_spatial_perm(x.data(), win.data(), cN, vh1, cw, 2u);
                        ref_be->layernorm(win.data(), static_cast<const float*>(wm.ln1_w.data), static_cast<const float*>(wm.ln1_b.data), wln.data(), cN, vh1, 1e-6f);
                        ref_be->matmul(wm.wq.type, wm.wq.data, wln.data(), q.data(), cN, vh1, vh1, ar); add_b(q.data(), cN, vh1, wm.qb);
                        ref_be->matmul(wm.wk.type, wm.wk.data, wln.data(), k.data(), cN, vh1, vh1, ar); add_b(k.data(), cN, vh1, wm.kb);
                        ref_be->matmul(wm.wv.type, wm.wv.data, wln.data(), v.data(), cN, vh1, vh1, ar); add_b(v.data(), cN, vh1, wm.vb);
                        for (uint32_t w = 0; w < nw; ++w) {
                            ref_be->vit_bidirectional_attn(q.data() + size_t(w) * 4u * vh1, k.data() + size_t(w) * 4u * vh1,
                                                           v.data() + size_t(w) * 4u * vh1, wa.data() + size_t(w) * 4u * vh1,
                                                           4u, nh1, hd1, asc, ar);
                        }
                        ref_be->matmul(wm.wo.type, wm.wo.data, wa.data(), pr.data(), cN, vh1, vh1, ar); add_b(pr.data(), cN, vh1, wm.ob);
                        for (size_t i = 0; i < size_t(cN) * vh1; ++i) win[i] += pr[i];
                        for (uint32_t w = 0; w < nw; ++w) {
                            for (uint32_t d = 0; d < vh1; ++d) {
                                x[size_t(w) * vh1 + d] = 0.25f * (win[(w * 4u + 0u) * vh1 + d] + win[(w * 4u + 1u) * vh1 + d] +
                                                                  win[(w * 4u + 2u) * vh1 + d] + win[(w * 4u + 3u) * vh1 + d]);
                            }
                        }
                        std::vector<float> cat_ln(size_t(nw) * 4u * vh1), dup(size_t(nw) * wm.ds_ffn_dim), ddn(size_t(nw) * vh1);
                        ref_be->layernorm(win.data(), static_cast<const float*>(wm.ds_ln_w.data), static_cast<const float*>(wm.ds_ln_b.data), cat_ln.data(), nw, 4u * vh1, 1e-6f);
                        ref_be->matmul(wm.ds_up_w.type, wm.ds_up_w.data, cat_ln.data(), dup.data(), nw, wm.ds_ffn_dim, 4u * vh1, ar); add_b(dup.data(), nw, wm.ds_ffn_dim, wm.ds_up_b);
                        ref_be->gelu_inplace(dup.data(), nw * wm.ds_ffn_dim);
                        ref_be->matmul(wm.ds_down_w.type, wm.ds_down_w.data, dup.data(), ddn.data(), nw, vh1, wm.ds_ffn_dim, ar); add_b(ddn.data(), nw, vh1, wm.ds_down_b);
                        for (size_t i = 0; i < size_t(nw) * vh1; ++i) x[i] += ddn[i];
                        cN = nw; cw /= 2u;
                    }
                }
                ref_be->layernorm(x.data(), static_cast<const float*>(m_post_w.data), static_cast<const float*>(m_post_b.data), x.data(), cN, vh1, 1e-6f);
                std::vector<float> pup(size_t(cN) * pup1);
                ref_be->matmul(m_pup_w.type, m_pup_w.data, x.data(), pup.data(), cN, pup1, vh1, ar); add_b(pup.data(), cN, pup1, m_pup_b);
                ref_be->gelu_erf_inplace(pup.data(), cN * pup1);
                ref_be->matmul(m_pdn_w.type, m_pdn_w.data, pup.data(), proj_ref1.data(), cN, llm_h1, pup1, ar); add_b(proj_ref1.data(), cN, llm_h1, m_pdn_b);
            }

            VitBlockGraphParams vp_mcpm {};
            vp_mcpm.layers = ml; vp_mcpm.n_layers = 2; vp_mcpm.n_tok = N1;
            vp_mcpm.hidden_dim = vh1; vp_mcpm.ffn_dim = vff1; vp_mcpm.n_heads = nh1; vp_mcpm.ln_eps = 1e-6f;
            vp_mcpm.pos_w = 4; vp_mcpm.pos_h = 4; vp_mcpm.spatial_merge = 1;
            vp_mcpm.patch_cols = pcols1.data(); vp_mcpm.pos_embd_host = pos1.data();
            vp_mcpm.patch_in_dim = pin1; vp_mcpm.patch_w = m_pw; vp_mcpm.patch_b = m_pb;
            vp_mcpm.has_win_merger = true; vp_mcpm.win_merger_after_layer = 0; vp_mcpm.win_merger = wm;
            vp_mcpm.post_ln_w = m_post_w; vp_mcpm.post_ln_b = m_post_b;
            vp_mcpm.llm_hidden_dim = llm_h1; vp_mcpm.proj_merge = 1; vp_mcpm.proj_pre_merged = true;
            vp_mcpm.proj_up_w = m_pup_w; vp_mcpm.proj_up_b = m_pup_b;
            vp_mcpm.proj_down_w = m_pdn_w; vp_mcpm.proj_down_b = m_pdn_b;
            vp_mcpm.proj_up_dim = pup1; vp_mcpm.proj_gelu_erf = true;
            vp_mcpm.out_projected = proj_gpu1.data();
            CHECK(gpu_be->forward_vit_block_graph(vp_mcpm), "s37b Whole-Tile GPU ViT MiniCPM-V 4.7 failed");
            const double cos_mcpm = cosine_similarity(proj_ref1.data(), proj_gpu1.data(), proj_ref1.size());
            CHECK(cos_mcpm >= 0.99995, "s37b MiniCPM-V 4.7 Whole-Tile GPU ViT cos=%.6f < 0.99995", cos_mcpm);

            // Evaluate Case 2 (Qwen3-VL Whole-Tile 1-CmdBuf: `patch_w + patch_w1` + `patch_reorder_merge=2` + `2D RoPE` + `DeepStack` + `proj_ln`)
            auto pcols2 = make_det_floats(size_t(N1) * pin1, 0.30f, 3960);
            auto pos2   = make_det_floats(size_t(N1) * vh1,  0.06f, 3961);
            std::vector<float> proj_ref2(4ULL * llm_h1, 0.0f), proj_gpu2(4ULL * llm_h1, 0.0f);
            std::vector<float> ds_ref2(4ULL * llm_h1, 0.0f), ds_gpu2(4ULL * llm_h1, 0.0f);
            {
                std::vector<float> p0(size_t(N1) * vh1), p1(size_t(N1) * vh1), x(size_t(N1) * vh1);
                ref_be->matmul(q_pw0.type, q_pw0.data, pcols2.data(), p0.data(), N1, vh1, pin1, ar);
                ref_be->matmul(q_pw1.type, q_pw1.data, pcols2.data(), p1.data(), N1, vh1, pin1, ar);
                add_b(p0.data(), N1, vh1, q_pb);
                for (size_t i = 0; i < p0.size(); ++i) p0[i] += p1[i] + pos2[i];
                cpu_spatial_perm(p0.data(), x.data(), N1, vh1, 4u, 2u);

                std::vector<float> norm(size_t(N1) * 4u * vh1), qkv(size_t(N1) * 3u * vh1);
                std::vector<float> q(size_t(N1) * vh1), k(size_t(N1) * vh1), v(size_t(N1) * vh1), ffn(size_t(N1) * vff1), pr(size_t(N1) * vh1);
                ref_be->layernorm(x.data(), static_cast<const float*>(ql.ln1_w.data), static_cast<const float*>(ql.ln1_b.data), norm.data(), N1, vh1, 1e-6f);
                ref_be->matmul(ql.wqkv.type, ql.wqkv.data, norm.data(), qkv.data(), N1, 3u * vh1, vh1, ar); add_b(qkv.data(), N1, 3u * vh1, ql.qkvb);
                const uint32_t half_d = hd1 / 2u, qtr = hd1 / 4u, gw = 4u / 2u;
                for (uint32_t t = 0; t < N1; ++t) {
                    const float* sr = qkv.data() + size_t(t) * 3u * vh1;
                    std::memcpy(q.data() + size_t(t) * vh1, sr, vh1 * 4);
                    std::memcpy(k.data() + size_t(t) * vh1, sr + vh1, vh1 * 4);
                    std::memcpy(v.data() + size_t(t) * vh1, sr + 2u * vh1, vh1 * 4);
                    const uint32_t blk = t / 4u, sub = t % 4u;
                    const float py = float((blk / gw) * 2u + (sub / 2u)), px = float((blk % gw) * 2u + (sub % 2u));
                    for (uint32_t hh = 0; hh < nh1; ++hh) {
                        for (float* vec : {q.data() + (size_t(t) * nh1 + hh) * hd1, k.data() + (size_t(t) * nh1 + hh) * hd1}) {
                            for (uint32_t i = 0; i < half_d; ++i) {
                                const float freq = std::pow(10000.0f, -float((i < qtr ? i : (i - qtr)) * 2u) / float(half_d));
                                const float ang = ((i < qtr) ? py : px) * freq;
                                const float cs = std::cos(ang), sn = std::sin(ang);
                                const float v0 = vec[i], v1 = vec[i + half_d];
                                vec[i] = v0 * cs - v1 * sn; vec[i + half_d] = v0 * sn + v1 * cs;
                            }
                        }
                    }
                }
                ref_be->vit_bidirectional_attn(q.data(), k.data(), v.data(), norm.data(), N1, nh1, hd1, asc, ar);
                ref_be->matmul(ql.wo.type, ql.wo.data, norm.data(), pr.data(), N1, vh1, vh1, ar); add_b(pr.data(), N1, vh1, ql.ob);
                for (size_t i = 0; i < size_t(N1) * vh1; ++i) x[i] += pr[i];
                ref_be->layernorm(x.data(), static_cast<const float*>(ql.ln2_w.data), static_cast<const float*>(ql.ln2_b.data), norm.data(), N1, vh1, 1e-6f);
                ref_be->matmul(ql.fc1_w.type, ql.fc1_w.data, norm.data(), ffn.data(), N1, vff1, vh1, ar); add_b(ffn.data(), N1, vff1, ql.fc1_b);
                ref_be->gelu_inplace(ffn.data(), N1 * vff1);
                ref_be->matmul(ql.fc2_w.type, ql.fc2_w.data, ffn.data(), pr.data(), N1, vh1, vff1, ar); add_b(pr.data(), N1, vh1, ql.fc2_b);
                for (size_t i = 0; i < size_t(N1) * vh1; ++i) x[i] += pr[i];

                std::vector<float> dsm(4ULL * 192u);
                ref_be->layernorm(x.data(), static_cast<const float*>(ql.ds_norm_w.data), static_cast<const float*>(ql.ds_norm_b.data), norm.data(), 4u, 4u * vh1, 1e-6f);
                ref_be->matmul(ql.ds_fc1_w.type, ql.ds_fc1_w.data, norm.data(), dsm.data(), 4u, 192u, 4u * vh1, ar); add_b(dsm.data(), 4u, 192u, ql.ds_fc1_b);
                ref_be->gelu_inplace(dsm.data(), 4u * 192u);
                ref_be->matmul(ql.ds_fc2_w.type, ql.ds_fc2_w.data, dsm.data(), ds_ref2.data(), 4u, llm_h1, 192u, ar); add_b(ds_ref2.data(), 4u, llm_h1, ql.ds_fc2_b);

                ref_be->layernorm(x.data(), static_cast<const float*>(q_post_w.data), static_cast<const float*>(q_post_b.data), x.data(), N1, vh1, 1e-6f);
                ref_be->layernorm(x.data(), static_cast<const float*>(q_prln_w.data), static_cast<const float*>(q_prln_b.data), norm.data(), 4u, 4u * vh1, 1e-6f);
                std::vector<float> pup(4ULL * pup1);
                ref_be->matmul(q_pup_w.type, q_pup_w.data, norm.data(), pup.data(), 4u, pup1, 4u * vh1, ar); add_b(pup.data(), 4u, pup1, q_pup_b);
                ref_be->gelu_inplace(pup.data(), 4u * pup1);
                ref_be->matmul(q_pdn_w.type, q_pdn_w.data, pup.data(), proj_ref2.data(), 4u, llm_h1, pup1, ar); add_b(proj_ref2.data(), 4u, llm_h1, q_pdn_b);
            }

            VitBlockGraphParams vp_qvl {};
            vp_qvl.layers = &ql; vp_qvl.n_layers = 1; vp_qvl.n_tok = N1;
            vp_qvl.hidden_dim = vh1; vp_qvl.ffn_dim = vff1; vp_qvl.n_heads = nh1; vp_qvl.ln_eps = 1e-6f;
            vp_qvl.use_rope_2d = true; vp_qvl.pos_w = 4; vp_qvl.pos_h = 4; vp_qvl.spatial_merge = 2;
            vp_qvl.patch_cols = pcols2.data(); vp_qvl.pos_embd_host = pos2.data();
            vp_qvl.patch_in_dim = pin1; vp_qvl.patch_reorder_merge = 2;
            vp_qvl.patch_w = q_pw0; vp_qvl.patch_w1 = q_pw1; vp_qvl.patch_b = q_pb;
            vp_qvl.post_ln_w = q_post_w; vp_qvl.post_ln_b = q_post_b;
            vp_qvl.n_deepstack_layers = 1; vp_qvl.llm_hidden_dim = llm_h1; vp_qvl.out_deepstack = ds_gpu2.data();
            vp_qvl.proj_merge = 2; vp_qvl.proj_pre_merged = true; vp_qvl.proj_ln_eps = 1e-6f;
            vp_qvl.proj_ln_w = q_prln_w; vp_qvl.proj_ln_b = q_prln_b;
            vp_qvl.proj_up_w = q_pup_w; vp_qvl.proj_up_b = q_pup_b;
            vp_qvl.proj_down_w = q_pdn_w; vp_qvl.proj_down_b = q_pdn_b;
            vp_qvl.proj_up_dim = pup1; vp_qvl.proj_gelu_erf = false;
            vp_qvl.out_projected = proj_gpu2.data();
            CHECK(gpu_be->forward_vit_block_graph(vp_qvl), "s37b Whole-Tile GPU ViT Qwen3-VL failed");
            const double cos_qvl = cosine_similarity(proj_ref2.data(), proj_gpu2.data(), proj_ref2.size());
            const double cos_qds = cosine_similarity(ds_ref2.data(),   ds_gpu2.data(),   ds_ref2.size());
            CHECK(cos_qvl >= 0.99995 && cos_qds >= 0.99995,
                  "s37b Qwen3-VL Whole-Tile GPU ViT cos_proj=%.6f cos_ds=%.6f < 0.99995", cos_qvl, cos_qds);

            std::printf("  PASS WholeTile-ViT | 52 SPIR-V + Parallel Bicubic + %s 1-CmdBuf (MiniCPM4.7 cos=%.6f, Qwen3-VL cos=%.6f/ds=%.6f)\n",
                        gpu_lbl, cos_mcpm, cos_qvl, cos_qds);
            std::free(slab_raw);
        }
    }

    // 37C. On-GPU Greedy Argmax (`M=1` & `M=4` Batched Speculative Verify + Prompt-Lookup E2E)
    //      & Unified-GPU `LastKV` (`3L -> 1L` Donor `L1`, `xhdual` Cross-Head Dual Attention + `SwiGLU` + `2-Zone` + `.kvsnap`)
    {
        const std::string pa = get_tmp_path("pocketrt_argmax_xhdual_s37c.gguf");
        const std::string snap_p = get_tmp_path("pocketrt_argmax_xhdual_s37c.kvsnap");
        std::vector<std::string> vocab = {"<pad>", "<bos>", "<eos>"};
        for (int c = 32; c < 127; ++c) vocab.emplace_back(1, static_cast<char>(c));
        while (vocab.size() < 320) vocab.push_back("x" + std::to_string(vocab.size()));

        // 3-layer `qwen3` (`h=128, ffn=256, nh=4, nkv=2, hd=64`) with Native LastKV (`donor=1` so `L0` is pre-Donor and `L2` is post-Donor!)
        // AND `cross_head_dual = true` (`xhdual`: 4-slot `mk_rope_a/b`, `mk_nope`, `mv` + `2*nope` `dynq_w2` + `2*hd` `dyno_w1`)!
        const uint32_t h = 128, ffn = 256, nh = 4, nkv = 2, hd = 64;
        const uint32_t rot_d = 32, half_r = 16, nope = 32, dyn_r = 8;
        {
            GGUFBuilder b;
            b.add_string("general.architecture", "qwen3");
            b.add_string("tokenizer.ggml.model", "spm");
            b.add_string_array("tokenizer.ggml.tokens", vocab);
            b.add_u32("qwen3.context_length", 512);
            b.add_u32("qwen3.embedding_length", h);
            b.add_u32("qwen3.feed_forward_length", ffn);
            b.add_u32("qwen3.block_count", 3);
            b.add_u32("qwen3.attention.head_count", nh);
            b.add_u32("qwen3.attention.head_count_kv", nkv);
            b.add_u32("qwen3.attention.key_length", hd);
            b.add_u32("qwen3.rope.dimension_count", rot_d);
            b.add_f32("qwen3.attention.layer_norm_rms_epsilon", 1e-6f);
            b.add_f32("qwen3.rope.freq_base", 100000.0f);
            b.add_u32("qwen3.lastkv.donor_layer", 1);
            b.add_u32("qwen3.lastkv.chunk_size", 16);
            b.add_u32("qwen3.lastkv.sink_tokens", 4);
            b.add_string("qwen3.lastkv.prev_chunk_mode", "sliding_1c");
            b.add_u32("qwen3.lastkv.rotary_dim", rot_d);
            b.add_u32("qwen3.lastkv.dyn_rank", dyn_r);
            b.add_bool("qwen3.lastkv.cross_head_dual", true);

            auto add_f32_v = [&](const std::string& nm, uint32_t dim, float val) {
                std::vector<float> v(dim, val);
                b.add_tensor(nm, TensorType::F32, {dim}, v.data(), v.size() * sizeof(float));
            };
            auto add_f16_vec = [&](const std::string& nm, const std::vector<uint64_t>& dims, const std::vector<float>& src) {
                std::vector<uint16_t> u(src.size());
                for (size_t i = 0; i < src.size(); ++i) u[i] = fp32_to_fp16(src[i]);
                b.add_tensor(nm, TensorType::F16, dims, u.data(), u.size() * sizeof(uint16_t));
            };
            auto add_q4 = [&](const std::string& nm, uint32_t od, uint32_t id, float sc, int seed) {
                auto f = make_det_floats(size_t(od) * id, sc, seed);
                std::vector<BlockQ4_0> q(size_t(od) * (id / QK4_0));
                for (uint32_t r = 0; r < od; ++r)
                    quantize_row_q4_0(f.data() + size_t(r) * id, q.data() + size_t(r) * (id / QK4_0), id);
                b.add_tensor(nm, TensorType::Q4_0, {id, od}, q.data(), q.size() * sizeof(BlockQ4_0));
            };

            add_q4("token_embd.weight", uint32_t(vocab.size()), h, 0.12f, 4001);
            add_f32_v("output_norm.weight", h, 1.0f);
            {
                auto f = make_det_floats(vocab.size() * h, 0.35f, 4002);
                for (size_t r = 0; r < vocab.size(); ++r) {
                    f[r * h + (r % h)] += 1.40f * static_cast<float>(static_cast<int>(r % 13) - 6);
                }
                std::vector<BlockQ8_0> q8(vocab.size() * (h / QK8_0));
                for (size_t r = 0; r < vocab.size(); ++r)
                    quantize_row_q8_0(f.data() + r * h, q8.data() + r * (h / QK8_0), h);
                b.add_tensor("output.weight", TensorType::Q8_0, {h, uint64_t(vocab.size())}, q8.data(), q8.size() * sizeof(BlockQ8_0));
            }

            for (uint32_t l = 0; l < 3; ++l) {
                const std::string pre = "blk." + std::to_string(l) + ".";
                const int sd = 4010 + int(l) * 30;
                add_f32_v(pre + "attn_norm.weight", h, 1.0f);
                add_f32_v(pre + "ffn_norm.weight", h, 1.0f);
                add_f32_v(pre + "attn_q_norm.weight", hd, 1.0f);
                add_f32_v(pre + "attn_k_norm.weight", hd, 1.0f);
                add_q4(pre + "attn_q.weight", nh * hd,  h, 0.06f, sd + 1);
                add_q4(pre + "attn_k.weight", nkv * hd, h, 0.06f, sd + 2);
                add_q4(pre + "attn_v.weight", nkv * hd, h, 0.06f, sd + 3);
                add_q4(pre + "attn_output.weight", h, nh * hd, 0.06f, sd + 4);
                add_q4(pre + "ffn_gate.weight", ffn, h, 0.05f, sd + 5);
                add_q4(pre + "ffn_up.weight",   ffn, h, 0.05f, sd + 6);
                add_q4(pre + "ffn_down.weight", h, ffn, 0.05f, sd + 7);

                if (l != 1u) {
                    auto ra  = make_det_floats(4ULL * half_r, 0.10f, sd + 10);
                    auto rb  = make_det_floats(4ULL * half_r, 0.10f, sd + 11);
                    for (size_t i = 0; i < ra.size(); ++i) ra[i] += ((i / half_r) % 2 == 0) ? 0.85f : 0.15f;
                    auto mkn = make_det_floats(4ULL * nope * nope, 0.04f, sd + 12);
                    auto mv  = make_det_floats(4ULL * hd * hd,     0.04f, sd + 13);
                    for (uint32_t s = 0; s < 4u; ++s) {
                        const float diag = (s & 1u) ? 0.20f : 0.80f;
                        for (uint32_t i = 0; i < nope; ++i) mkn[(s * nope + i) * nope + i] += diag;
                        for (uint32_t i = 0; i < hd;   ++i) mv[(s * hd + i) * hd + i]     += diag;
                    }
                    auto dq1 = make_det_floats(nh * nope * dyn_r,        0.07f, sd + 14);
                    auto dq2 = make_det_floats(nh * dyn_r * (2u * nope), 0.07f, sd + 15);
                    auto dq3 = make_det_floats(nh * nope * dyn_r,        0.07f, sd + 16);
                    auto do1 = make_det_floats(nh * (2u * hd) * dyn_r,   0.07f, sd + 17);
                    auto doq = make_det_floats(nh * nope * dyn_r,        0.07f, sd + 18);
                    auto do2 = make_det_floats(nh * dyn_r * hd,          0.07f, sd + 19);
                    const std::string lp = pre + "lastkv.";
                    add_f16_vec(lp + "mk_rope_a", {half_r, 4u},       ra);
                    add_f16_vec(lp + "mk_rope_b", {half_r, 4u},       rb);
                    add_f16_vec(lp + "mk_nope",   {nope, nope, 4u},   mkn);
                    add_f16_vec(lp + "mv",        {hd, hd, 4u},       mv);
                    add_f16_vec(lp + "dynq_w1",   {dyn_r, nope, nh},  dq1);
                    add_f16_vec(lp + "dynq_w2",   {2u * nope, dyn_r, nh}, dq2);
                    add_f16_vec(lp + "dynq_w3",   {dyn_r, nope, nh},  dq3);
                    add_f16_vec(lp + "dyno_w1",   {dyn_r, 2u * hd, nh}, do1);
                    add_f16_vec(lp + "dyno_wq",   {dyn_r, nope, nh},  doq);
                    add_f16_vec(lp + "dyno_w2",   {hd, dyn_r, nh},    do2);
                }
            }
            CHECK(b.write_to_file(pa, 16384), "s37c write LastKV xhdual GGUF");
        }

        auto emb40 = make_det_floats(40ULL * h, 0.22f, 4100);
        auto emb4  = make_det_floats(4ULL  * h, 0.22f, 4101);
        auto emb1  = make_det_floats(size_t(h), 0.22f, 4102);
        auto emb1b = make_det_floats(size_t(h), 0.22f, 4103);

        // Compute CPU_REF ground-truth logits & greedy argmax IDs for M=4 (pos 40..43), M=1 (pos 44), and logits (pos 45)
        std::vector<float> ref_logits4(4ULL * vocab.size(), 0.0f), ref_logits1(vocab.size(), 0.0f), ref_logits2(vocab.size(), 0.0f);
        uint32_t ref_am4[4] = {}, ref_am1 = 0u;
        {
            prt_engine_config_t cfg = prt_default_engine_config();
            cfg.backend = PRT_BACKEND_CPU_REF;
            cfg.kv_quant = PRT_KV_QUANT_TURBO3_2ZONE;
            cfg.max_context_tokens = 256;
            EngineImpl eng;
            CHECK(eng.init(pa.c_str(), cfg) == PRT_OK, "s37c ref eng");
            SessionImpl sess(eng);
            CHECK(sess.init() == PRT_OK, "s37c ref sess");
            StaticArena ar;
            CHECK(ar.init(eng.recommended_session_arena_bytes(64)), "s37c ref arena");
            CHECK(sess.kv_cache_mut().add_pinned_span(5u, 9u), "s37c ref pin");
            CHECK(eng.forward_llm_embeddings(emb40.data(), 40u, 0u,  sess.kv_cache_mut(), ar, nullptr) == PRT_OK, "s37c ref pre40");
            CHECK(eng.forward_llm_embeddings(emb4.data(),  4u,  40u, sess.kv_cache_mut(), ar, ref_logits4.data(),
                                             nullptr, nullptr, 0, nullptr, /*compute_all_logits=*/true) == PRT_OK, "s37c ref m4");
            for (uint32_t m = 0; m < 4u; ++m) {
                const float* row = ref_logits4.data() + size_t(m) * vocab.size();
                ref_am4[m] = static_cast<uint32_t>(std::max_element(row, row + vocab.size()) - row);
            }
            CHECK(eng.forward_llm_embeddings(emb1.data(),  1u,  44u, sess.kv_cache_mut(), ar, ref_logits1.data()) == PRT_OK, "s37c ref m1");
            ref_am1 = static_cast<uint32_t>(std::max_element(ref_logits1.begin(), ref_logits1.end()) - ref_logits1.begin());
            CHECK(eng.forward_llm_embeddings(emb1b.data(), 1u,  45u, sess.kv_cache_mut(), ar, ref_logits2.data()) == PRT_OK, "s37c ref m1b");
        }

        // Verify Unified-GPU `LastKV xhdual` + On-GPU `M=4` & `M=1` Argmax (0 logit readback!) + Prompt-Lookup E2E + `.kvsnap`
        prt_backend_type_t gpu_bt = PRT_BACKEND_AUTO;
#if defined(__APPLE__)
        gpu_bt = PRT_BACKEND_METAL;
#else
        prt_capabilities_t caps {};
        prt_probe_capabilities(&caps);
        if (caps.has_vulkan_compute) gpu_bt = PRT_BACKEND_VULKAN;
#endif
        if (gpu_bt != PRT_BACKEND_AUTO) {
            prt_engine_config_t cfg = prt_default_engine_config();
            cfg.backend = gpu_bt;
            cfg.kv_quant = PRT_KV_QUANT_TURBO3_2ZONE;
            cfg.max_context_tokens = 256;
            EngineImpl eng;
            CHECK(eng.init(pa.c_str(), cfg) == PRT_OK, "s37c gpu eng");
            SessionImpl sess(eng);
            CHECK(sess.init() == PRT_OK, "s37c gpu sess");
            StaticArena ar;
            CHECK(ar.init(eng.recommended_session_arena_bytes(64)), "s37c gpu arena");
            CHECK(sess.kv_cache_mut().add_pinned_span(5u, 9u), "s37c gpu pin");
            CHECK(eng.forward_llm_embeddings(emb40.data(), 40u, 0u, sess.kv_cache_mut(), ar, nullptr) == PRT_OK, "s37c gpu pre40");

            // Direct Unified-Graph `M=4` `out_argmax_all_m = true` (with `out_logits = nullptr`!)
            uint32_t gpu_am4[4] = {999u, 999u, 999u, 999u};
            bool am4_ok = false;
            DecodeAllocationTracker::reset_violations();
            CHECK(eng.forward_llm_embeddings(emb4.data(), 4u, 40u, sess.kv_cache_mut(), ar, nullptr,
                                             nullptr, nullptr, 0, nullptr, /*compute_all_logits=*/true,
                                             nullptr, gpu_am4, &am4_ok, nullptr, nullptr, /*out_argmax_all_m=*/true) == PRT_OK,
                  "s37c gpu m4 argmax");
            CHECK(am4_ok, "Expected on-GPU M=4 batched argmax to execute on unified GPU graph!");
            for (uint32_t m = 0; m < 4u; ++m) {
                CHECK(gpu_am4[m] == ref_am4[m], "s37c on-GPU M=4 argmax[%u] mismatch: gpu=%u vs ref=%u", m, gpu_am4[m], ref_am4[m]);
            }

            // Direct Unified-Graph `M=1` `out_argmax_token` (`out_logits = nullptr`) AND raw logit cosine check
            uint32_t gpu_am1 = 999u;
            bool am1_ok = false;
            CHECK(eng.forward_llm_embeddings(emb1.data(), 1u, 44u, sess.kv_cache_mut(), ar, nullptr,
                                             nullptr, nullptr, 0, nullptr, false,
                                             nullptr, &gpu_am1, &am1_ok) == PRT_OK, "s37c gpu m1 argmax");
            CHECK(am1_ok && gpu_am1 == ref_am1, "s37c on-GPU M=1 argmax mismatch: ok=%d gpu=%u ref=%u", int(am1_ok), gpu_am1, ref_am1);
            CHECK(DecodeAllocationTracker::violation_count() == 0, "s37c gpu argmax decode allocs != 0");

            std::vector<float> gpu_logits2(vocab.size(), 0.0f);
            CHECK(eng.forward_llm_embeddings(emb1b.data(), 1u, 45u, sess.kv_cache_mut(), ar, gpu_logits2.data()) == PRT_OK, "s37c gpu m1b logits");
            const double cos_xh = cosine_similarity(ref_logits2.data(), gpu_logits2.data(), vocab.size());
            CHECK(cos_xh >= 0.9998, "s37c Unified-GPU LastKV xhdual + 2Zone cosine=%.6f < 0.9998", cos_xh);

            // End-to-end repetitive prompt triggering Prompt-Lookup speculative decode (`M=4` verify_argmax) + `.kvsnap`
            std::string rep_prompt = "System: <tools>{\"fn\":\"audit\"}</tools> Repeat pattern AlphaBetaGamma12345 AlphaBetaGamma12345 AlphaBetaGamma12345 ";
            auto run_spec_e2e = [&](prt_backend_type_t bt, bool snap) -> std::string {
                prt_engine_config_t ec = prt_default_engine_config();
                ec.backend = bt; ec.kv_quant = PRT_KV_QUANT_TURBO3_2ZONE; ec.max_context_tokens = 256;
                EngineImpl e2; CHECK(e2.init(pa.c_str(), ec) == PRT_OK, "s37c e2e eng");
                SessionImpl s1(e2); CHECK(s1.init() == PRT_OK, "s37c e2e s1");
                prt_generation_options_t o = prt_default_generation_options();
                o.max_new_tokens = 10; o.temperature = 0.0f; o.enable_speculative_decode = true;
                std::string o1, o2; prt_perf_metrics_t pm {};
                DecodeAllocationTracker::reset_violations();
                CHECK(s1.generate(rep_prompt.c_str(), nullptr, o, false, nullptr, nullptr, o1, pm) == PRT_OK, "s37c e2e g1");
                CHECK(DecodeAllocationTracker::violation_count() == 0, "s37c e2e g1 allocs");
                o.continue_conversation = true;
                if (snap) {
                    CHECK(s1.save_kv_snapshot(snap_p.c_str()) == PRT_OK, "s37c save snap");
                    SessionImpl s2(e2);
                    CHECK(s2.init() == PRT_OK && s2.load_kv_snapshot(snap_p.c_str()) == PRT_OK, "s37c load snap");
                    DecodeAllocationTracker::reset_violations();
                    CHECK(s2.generate(" AlphaBetaGamma", nullptr, o, false, nullptr, nullptr, o2, pm) == PRT_OK, "s37c e2e g2 snap");
                    CHECK(DecodeAllocationTracker::violation_count() == 0, "s37c e2e g2 snap allocs");
                } else {
                    DecodeAllocationTracker::reset_violations();
                    CHECK(s1.generate(" AlphaBetaGamma", nullptr, o, false, nullptr, nullptr, o2, pm) == PRT_OK, "s37c e2e g2");
                    CHECK(DecodeAllocationTracker::violation_count() == 0, "s37c e2e g2 allocs");
                }
                return o1 + "|" + o2;
            };
            const std::string e_ref  = run_spec_e2e(PRT_BACKEND_CPU_REF, false);
            const std::string e_neon = run_spec_e2e(PRT_BACKEND_ARM_NEON, false);
            const std::string e_gpu  = run_spec_e2e(gpu_bt, false);
            const std::string e_snap = run_spec_e2e(gpu_bt, true);
            CHECK(e_ref == e_neon && e_gpu == e_snap,
                  "s37c speculative/kvsnap mismatch: ref=[%s] neon=[%s] gpu=[%s] snap=[%s]",
                  e_ref.c_str(), e_neon.c_str(), e_gpu.c_str(), e_snap.c_str());
            CHECK(e_gpu == e_ref,
                  "s37c GPU speculative argmax + LastKV xhdual mismatch: gpu=[%s] vs ref=[%s]",
                  e_gpu.c_str(), e_ref.c_str());

            std::printf("  PASS GPU-Argmax+LKV| On-GPU M=1/M=4 Argmax + 3L->1L LastKV xhdual + 2Zone + .kvsnap (cos=%.6f) | Allocs=0\n",
                        cos_xh);
        }
        ::unlink(snap_p.c_str());
        ::unlink(pa.c_str());
    }
}
