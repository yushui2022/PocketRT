#pragma once
    const char* gpu_label = "GPU";
    auto gpu = create_standalone_gpu_backend(&gpu_label); // standalone GPU mode (zero size-based CPU fallback)
    std::printf("[Suite 01] Differential Kernel Oracle (FP32-Ref vs KleidiAI-NEON vs %s)...\n", gpu_label);
    if (gpu) std::printf("  Active GPU: %s\n", gpu->name());
    auto ref = create_cpu_ref_backend();
    auto neon = create_kleidiai_cpu_backend(2);

    StaticArena arena;
    CHECK(arena.init(16 * 1024 * 1024), "Arena init failed");

    const uint32_t out_dim = 384;
    const uint32_t in_dim  = 512; // multiple of 256 for Q4_K, Q4_0, Q8_0
    const uint32_t batch_m = 4;

    auto w_f32 = make_det_floats(static_cast<size_t>(out_dim) * in_dim, 0.4f, 7);
    auto x_f32 = make_det_floats(static_cast<size_t>(batch_m) * in_dim, 0.8f, 19);

    std::vector<BlockQ8_0> w_q8(static_cast<size_t>(out_dim) * (in_dim / QK8_0));
    std::vector<BlockQ4_0> w_q4(static_cast<size_t>(out_dim) * (in_dim / QK4_0));
    std::vector<BlockQ4_K> w_qk(static_cast<size_t>(out_dim) * (in_dim / QK_K));
    for (uint32_t r = 0; r < out_dim; ++r) {
        quantize_row_q8_0(w_f32.data() + static_cast<size_t>(r) * in_dim, w_q8.data() + static_cast<size_t>(r) * (in_dim / QK8_0), in_dim);
        quantize_row_q4_0(w_f32.data() + static_cast<size_t>(r) * in_dim, w_q4.data() + static_cast<size_t>(r) * (in_dim / QK4_0), in_dim);
        quantize_row_q4_K(w_f32.data() + static_cast<size_t>(r) * in_dim, w_qk.data() + static_cast<size_t>(r) * (in_dim / QK_K), in_dim);
    }

    auto verify_type = [&](TensorType t, const void* w_ptr, const char* label) {
        std::vector<float> y_ref(static_cast<size_t>(batch_m) * out_dim);
        std::vector<float> y_neon(static_cast<size_t>(batch_m) * out_dim);
        ref->matmul(t, w_ptr, x_f32.data(), y_ref.data(), batch_m, out_dim, in_dim, arena);
        neon->matmul(t, w_ptr, x_f32.data(), y_neon.data(), batch_m, out_dim, in_dim, arena);

        const double cos_neon = cosine_similarity(y_ref.data(), y_neon.data(), y_ref.size());
        CHECK(cos_neon > 0.999, "%s KleidiAI-NEON cosine=%.6f < 0.999", label, cos_neon);

        if (gpu) {
            std::vector<float> y_gpu(static_cast<size_t>(batch_m) * out_dim);
            gpu->matmul(t, w_ptr, x_f32.data(), y_gpu.data(), batch_m, out_dim, in_dim, arena);
            const double cos_gpu = cosine_similarity(y_ref.data(), y_gpu.data(), y_ref.size());
            const float diff_gpu = max_abs_diff(y_ref.data(), y_gpu.data(), y_ref.size());
            CHECK(cos_gpu > 0.9999 && diff_gpu < 1e-3f, "%s %s cosine=%.6f max_diff=%.6f", label, gpu_label, cos_gpu, diff_gpu);
            std::printf("  PASS %-6s | NEON cos=%.6f | %s cos=%.6f (max_err=%.2e)\n", label, cos_neon, gpu_label, cos_gpu, diff_gpu);
        } else {
            std::printf("  PASS %-6s | NEON cos=%.6f\n", label, cos_neon);
        }
    };

    verify_type(TensorType::F32,  w_f32.data(), "F32");
    verify_type(TensorType::Q8_0, w_q8.data(),  "Q8_0");
    verify_type(TensorType::Q4_0, w_q4.data(),  "Q4_0");
    verify_type(TensorType::Q4_K, w_qk.data(),  "Q4_K");

    // Verify Q6_K, F16, BF16, and batched matrix-core GEMM (M=9 sg8x32, M=36 sg32x32, non-32-aligned F16 in_dim=588)
    {
        std::vector<BlockQ6_K> w_q6(static_cast<size_t>(out_dim) * (in_dim / QK_K));
        for (size_t bi = 0; bi < w_q6.size(); ++bi) {
            w_q6[bi].d = fp32_to_fp16(0.015f);
            for (int g = 0; g < 16; ++g) w_q6[bi].scales[g] = static_cast<int8_t>(((bi * 7 + g * 5) % 31) - 15);
            for (int j = 0; j < 128; ++j) w_q6[bi].ql[j] = static_cast<uint8_t>((bi * 13 + j * 37 + 11) & 0xFF);
            for (int j = 0; j < 64; ++j)  w_q6[bi].qh[j] = static_cast<uint8_t>((bi * 19 + j * 29 + 3) & 0xFF);
        }
        std::vector<uint16_t> w_f16(w_f32.size()), w_bf16(w_f32.size());
        for (size_t i = 0; i < w_f32.size(); ++i) {
            w_f16[i] = fp32_to_fp16(w_f32[i]);
            uint32_t bits = 0;
            std::memcpy(&bits, &w_f32[i], sizeof(bits));
            w_bf16[i] = static_cast<uint16_t>(bits >> 16);
        }
        verify_type(TensorType::Q6_K, w_q6.data(),   "Q6_K");
        verify_type(TensorType::F16,  w_f16.data(),  "F16");
        verify_type(TensorType::BF16, w_bf16.data(), "BF16");

        if (gpu) {
            auto verify_gemm = [&](TensorType t, const void* w_ptr, uint32_t bm, uint32_t od, uint32_t id, const char* lbl) {
                auto xm = make_det_floats(static_cast<size_t>(bm) * id, 0.5f, 77 + bm);
                std::vector<float> yr(static_cast<size_t>(bm) * od), yg(static_cast<size_t>(bm) * od);
                ref->matmul(t, w_ptr, xm.data(), yr.data(), bm, od, id, arena);
                gpu->matmul(t, w_ptr, xm.data(), yg.data(), bm, od, id, arena);
                const double cg = cosine_similarity(yr.data(), yg.data(), yr.size());
                CHECK(cg > 0.9999, "%s %s GEMM cosine=%.6f", lbl, gpu_label, cg);
                std::printf("  PASS %-14s | %s GEMM cos=%.6f\n", lbl, gpu_label, cg);
            };
            verify_gemm(TensorType::Q4_0, w_q4.data(),  9,  out_dim, in_dim, "Q4_0-M9-sg8");
            verify_gemm(TensorType::Q4_0, w_q4.data(),  36, out_dim, in_dim, "Q4_0-M36-sg32");
            verify_gemm(TensorType::Q4_K, w_qk.data(),  36, out_dim, in_dim, "Q4_K-M36-sg32");
            verify_gemm(TensorType::Q6_K, w_q6.data(),  36, out_dim, in_dim, "Q6_K-M36-sg32");
            // Non-32-aligned ViT patch-embed shape (in_dim=588, out_dim=115, F16)
            const uint32_t vit_in = 588, vit_out = 115;
            auto wf_vit = make_det_floats(static_cast<size_t>(vit_out) * vit_in, 0.3f, 91);
            std::vector<uint16_t> wh_vit(wf_vit.size());
            for (size_t i = 0; i < wf_vit.size(); ++i) wh_vit[i] = fp32_to_fp16(wf_vit[i]);
            verify_gemm(TensorType::F16, wh_vit.data(), 36, vit_out, vit_in, "F16-588-sg32");
        }
    }

    if (gpu) {
        // Also exercise M=1 decode path (dp4a Q4_0/Q8_0 on Adreno, FP32 SG elsewhere).
        auto check_m1 = [&](TensorType t, const void* wp, const char* lbl) {
            std::vector<float> yr(out_dim), yg(out_dim);
            ref->matvec(t, wp, x_f32.data(), yr.data(), out_dim, in_dim, arena);
            gpu->matvec(t, wp, x_f32.data(), yg.data(), out_dim, in_dim, arena);
            const double cs = cosine_similarity(yr.data(), yg.data(), out_dim);
            const float err = max_abs_diff(yr.data(), yg.data(), out_dim);
            CHECK(cs > 0.999 && err < 0.1f, "%s M=1 %s cosine=%.6f max_err=%.2e", lbl, gpu_label, cs, err);
            std::printf("  PASS %-6s M=1 | %s cos=%.6f (max_err=%.2e)\n", lbl, gpu_label, cs, err);
        };
        check_m1(TensorType::Q4_0, w_q4.data(), "Q4_0");
        check_m1(TensorType::Q8_0, w_q8.data(), "Q8_0");
    }

    if (gpu) {
        // Verify non-matmul compute shaders: RMSNorm, LayerNorm, RoPE (NeoX + pair), SwiGLU, GELU, GELU-erf, GQA Q8-KV
        const uint32_t m_op = 4, dim = 256, n_heads = 4, n_kv_heads = 2, hd = 64;
        auto op_x = make_det_floats(m_op * dim, 1.2f, 31);
        auto op_w = make_det_floats(dim, 0.8f, 33);
        auto op_b = make_det_floats(dim, 0.2f, 35);
        std::vector<float> ref_o(m_op * dim), gpu_o(m_op * dim);

        ref->rmsnorm(op_x.data(), op_w.data(), ref_o.data(), m_op, dim, 1e-5f);
        gpu->rmsnorm(op_x.data(), op_w.data(), gpu_o.data(), m_op, dim, 1e-5f);
        float err = max_abs_diff(ref_o.data(), gpu_o.data(), ref_o.size());
        CHECK(err < 1e-3f && cosine_similarity(ref_o.data(), gpu_o.data(), ref_o.size()) > 0.9999, "rmsnorm max_err=%.2e", err);
        std::printf("  PASS rmsnorm   | %s max_err=%.2e\n", gpu_label, err);

        ref->layernorm(op_x.data(), op_w.data(), op_b.data(), ref_o.data(), m_op, dim, 1e-5f);
        gpu->layernorm(op_x.data(), op_w.data(), op_b.data(), gpu_o.data(), m_op, dim, 1e-5f);
        err = max_abs_diff(ref_o.data(), gpu_o.data(), ref_o.size());
        CHECK(err < 1e-3f && cosine_similarity(ref_o.data(), gpu_o.data(), ref_o.size()) > 0.9999, "layernorm max_err=%.2e", err);
        std::printf("  PASS layernorm | %s max_err=%.2e\n", gpu_label, err);

        uint32_t pos_ids[4] = {0, 3, 17, 42};
        for (bool neox : {true, false}) {
            std::vector<float> qk_ref = op_x, qk_gpu = op_x;
            ref->rope_inplace(qk_ref.data(), m_op, n_heads, hd, pos_ids, 10000.0f, neox);
            gpu->rope_inplace(qk_gpu.data(), m_op, n_heads, hd, pos_ids, 10000.0f, neox);
            err = max_abs_diff(qk_ref.data(), qk_gpu.data(), qk_ref.size());
            CHECK(err < 1e-3f, "rope(neox=%d) max_err=%.2e", neox ? 1 : 0, err);
            std::printf("  PASS rope(%d)   | %s max_err=%.2e\n", neox ? 1 : 0, gpu_label, err);
        }

        auto op_up = make_det_floats(m_op * dim, 0.9f, 41);
        ref->swiglu(op_x.data(), op_up.data(), ref_o.data(), m_op * dim);
        gpu->swiglu(op_x.data(), op_up.data(), gpu_o.data(), m_op * dim);
        err = max_abs_diff(ref_o.data(), gpu_o.data(), ref_o.size());
        CHECK(err < 1e-3f, "swiglu max_err=%.2e", err);
        std::printf("  PASS swiglu    | %s max_err=%.2e\n", gpu_label, err);

        ref_o = op_x; gpu_o = op_x;
        ref->gelu_inplace(ref_o.data(), m_op * dim);
        gpu->gelu_inplace(gpu_o.data(), m_op * dim);
        err = max_abs_diff(ref_o.data(), gpu_o.data(), ref_o.size());
        CHECK(err < 1e-3f, "gelu max_err=%.2e", err);
        std::printf("  PASS gelu      | %s max_err=%.2e\n", gpu_label, err);

        ref_o = op_x; gpu_o = op_x;
        ref->gelu_erf_inplace(ref_o.data(), m_op * dim);
        gpu->gelu_erf_inplace(gpu_o.data(), m_op * dim);
        err = max_abs_diff(ref_o.data(), gpu_o.data(), ref_o.size());
        CHECK(err < 1e-3f, "gelu_erf max_err=%.2e", err);
        std::printf("  PASS gelu_erf  | %s max_err=%.2e\n", gpu_label, err);

        QuantizedKVCache kv_ref, kv_gpu;
        CHECK(kv_ref.init(1, 64, n_kv_heads, hd) && kv_gpu.init(1, 64, n_kv_heads, hd), "KV init failed");
        auto k_pre = make_det_floats(16 * n_kv_heads * hd, 0.5f, 51);
        auto v_pre = make_det_floats(16 * n_kv_heads * hd, 0.5f, 52);
        kv_ref.write_kv_batch(0, 0, 16, k_pre.data(), v_pre.data());
        kv_gpu.write_kv_batch(0, 0, 16, k_pre.data(), v_pre.data());
        auto q_new = make_det_floats(m_op * n_heads * hd, 0.6f, 53);
        auto k_new = make_det_floats(m_op * n_kv_heads * hd, 0.6f, 54);
        auto v_new = make_det_floats(m_op * n_kv_heads * hd, 0.6f, 55);
        std::vector<float> a_ref(m_op * n_heads * hd), a_gpu(m_op * n_heads * hd);
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));
        ref->gqa_attention_q8kv(0, q_new.data(), k_new.data(), v_new.data(), a_ref.data(), m_op, 16, n_heads, n_kv_heads, hd, attn_scale, kv_ref, arena);
        gpu->gqa_attention_q8kv(0, q_new.data(), k_new.data(), v_new.data(), a_gpu.data(), m_op, 16, n_heads, n_kv_heads, hd, attn_scale, kv_gpu, arena);
        err = max_abs_diff(a_ref.data(), a_gpu.data(), a_ref.size());
        const double cos_a = cosine_similarity(a_ref.data(), a_gpu.data(), a_ref.size());
        CHECK(err < 1e-3f && cos_a > 0.9999, "gqa_attention_q8kv cos=%.6f max_err=%.2e", cos_a, err);
        std::printf("  PASS gqa_q8kv  | %s cos=%.6f (max_err=%.2e)\n", gpu_label, cos_a, err);

        // Also verify GQA Q8-KV at head_dim=256 (covers all 4 register slots in gqa_attention_q8kv_sg)
        const uint32_t hd256 = 256, nh2 = 2, nkvh2 = 1;
        QuantizedKVCache kv_r2, kv_g2;
        CHECK(kv_r2.init(1, 32, nkvh2, hd256) && kv_g2.init(1, 32, nkvh2, hd256), "KV256 init failed");
        auto k2 = make_det_floats(8 * nkvh2 * hd256, 0.4f, 61);
        auto v2 = make_det_floats(8 * nkvh2 * hd256, 0.4f, 62);
        kv_r2.write_kv_batch(0, 0, 8, k2.data(), v2.data());
        kv_g2.write_kv_batch(0, 0, 8, k2.data(), v2.data());
        auto q2 = make_det_floats(2 * nh2 * hd256, 0.5f, 63);
        auto kn2 = make_det_floats(2 * nkvh2 * hd256, 0.5f, 64);
        auto vn2 = make_det_floats(2 * nkvh2 * hd256, 0.5f, 65);
        std::vector<float> ar2(2 * nh2 * hd256), ag2(2 * nh2 * hd256);
        const float sc2 = 1.0f / std::sqrt(static_cast<float>(hd256));
        ref->gqa_attention_q8kv(0, q2.data(), kn2.data(), vn2.data(), ar2.data(), 2, 8, nh2, nkvh2, hd256, sc2, kv_r2, arena);
        gpu->gqa_attention_q8kv(0, q2.data(), kn2.data(), vn2.data(), ag2.data(), 2, 8, nh2, nkvh2, hd256, sc2, kv_g2, arena);
        err = max_abs_diff(ar2.data(), ag2.data(), ar2.size());
        CHECK(err < 1e-3f && cosine_similarity(ar2.data(), ag2.data(), ar2.size()) > 0.9999, "gqa_q8kv(hd=256) max_err=%.2e", err);
        std::printf("  PASS gqa_d256  | %s max_err=%.2e\n", gpu_label, err);

        // Verify Vulkan matvec_pair / matvec_rows forwarding matches reference
        std::vector<float> gp_a(out_dim), gp_b(out_dim), rp_a(out_dim), rp_b(out_dim);
        ref->matvec_pair(TensorType::Q4_0, w_q4.data(), w_q4.data(), x_f32.data(), rp_a.data(), rp_b.data(), out_dim, out_dim, in_dim, arena);
        gpu->matvec_pair(TensorType::Q4_0, w_q4.data(), w_q4.data(), x_f32.data(), gp_a.data(), gp_b.data(), out_dim, out_dim, in_dim, arena);
        CHECK(cosine_similarity(rp_a.data(), gp_a.data(), out_dim) > 0.999 &&
              cosine_similarity(rp_b.data(), gp_b.data(), out_dim) > 0.999, "GPU matvec_pair mismatch");
        std::vector<uint32_t> sp_ids = {1, 5, 19, 128, 383};
        std::vector<float> sr_ref(out_dim, -999.0f), sr_gpu(out_dim, -999.0f);
        ref->matvec_rows(TensorType::Q8_0, w_q8.data(), x_f32.data(), sr_ref.data(), sp_ids.data(), static_cast<uint32_t>(sp_ids.size()), in_dim, arena);
        gpu->matvec_rows(TensorType::Q8_0, w_q8.data(), x_f32.data(), sr_gpu.data(), sp_ids.data(), static_cast<uint32_t>(sp_ids.size()), in_dim, arena);
        for (uint32_t rid : sp_ids) {
            CHECK(std::fabs(sr_ref[rid] - sr_gpu[rid]) < 0.05f, "GPU matvec_rows mismatch at %u", rid);
        }
    }

    // Verify fused matvec_pair + sparse matvec_rows (Q4_0, Q4_K, Q8_0) + DeltaNet & ViT attention NEON kernels
    {
        std::vector<float> ra(out_dim), rb(out_dim), na(out_dim), nb_(out_dim);
        ref->matvec_pair(TensorType::Q4_0, w_q4.data(), w_q4.data(), x_f32.data(), ra.data(), rb.data(), out_dim, out_dim, in_dim, arena);
        neon->matvec_pair(TensorType::Q4_0, w_q4.data(), w_q4.data(), x_f32.data(), na.data(), nb_.data(), out_dim, out_dim, in_dim, arena);
        CHECK(cosine_similarity(ra.data(), na.data(), out_dim) > 0.999 &&
              cosine_similarity(rb.data(), nb_.data(), out_dim) > 0.999, "Q4_0 matvec_pair mismatch");

        ref->matvec_pair(TensorType::Q4_K, w_qk.data(), w_qk.data(), x_f32.data(), ra.data(), rb.data(), out_dim, out_dim, in_dim, arena);
        neon->matvec_pair(TensorType::Q4_K, w_qk.data(), w_qk.data(), x_f32.data(), na.data(), nb_.data(), out_dim, out_dim, in_dim, arena);
        CHECK(cosine_similarity(ra.data(), na.data(), out_dim) > 0.999 &&
              cosine_similarity(rb.data(), nb_.data(), out_dim) > 0.999, "Q4_K matvec_pair mismatch");

        std::vector<uint32_t> subset = {0, 3, 7, 15, 64, 127, 255, 383};
        std::vector<float> y_sp_ref(out_dim, -999.0f), y_sp_neon(out_dim, -999.0f);
        ref->matvec_rows(TensorType::Q8_0, w_q8.data(), x_f32.data(), y_sp_ref.data(), subset.data(), static_cast<uint32_t>(subset.size()), in_dim, arena);
        neon->matvec_rows(TensorType::Q8_0, w_q8.data(), x_f32.data(), y_sp_neon.data(), subset.data(), static_cast<uint32_t>(subset.size()), in_dim, arena);
        std::vector<float> sr(subset.size()), sn(subset.size());
        for (size_t i = 0; i < subset.size(); ++i) { sr[i] = y_sp_ref[subset[i]]; sn[i] = y_sp_neon[subset[i]]; }
        CHECK(cosine_similarity(sr.data(), sn.data(), sr.size()) > 0.999, "Q8_0 sparse matvec_rows mismatch");

        // ssm_conv1d_silu_step + gated_rmsnorm_silu + mul_sigmoid_inplace
        const uint32_t cch = 256, Kc = 4;
        auto xt = make_det_floats(cch, 0.7f, 101);
        auto cw = make_det_floats(cch * Kc, 0.5f, 102);
        auto cs_r = make_det_floats((Kc - 1) * cch, 0.6f, 103);
        auto cs_n = cs_r;
        std::vector<float> co_r(cch), co_n(cch);
        ref->ssm_conv1d_silu_step(xt.data(), cw.data(), cs_r.data(), co_r.data(), cch, Kc);
        neon->ssm_conv1d_silu_step(xt.data(), cw.data(), cs_n.data(), co_n.data(), cch, Kc);
        CHECK(max_abs_diff(co_r.data(), co_n.data(), cch) < 1e-5f, "ssm_conv1d_silu_step mismatch");

        auto gr_r = make_det_floats(cch, 0.8f, 104);
        auto gr_n = gr_r;
        auto gz   = make_det_floats(cch, 1.5f, 105);
        auto gw   = make_det_floats(32, 0.9f, 106);
        ref->gated_rmsnorm_silu(gr_r.data(), gz.data(), gw.data(), 8, 32, 1e-6f);
        neon->gated_rmsnorm_silu(gr_n.data(), gz.data(), gw.data(), 8, 32, 1e-6f);
        CHECK(max_abs_diff(gr_r.data(), gr_n.data(), cch) < 1e-5f, "gated_rmsnorm_silu mismatch");

        ref->mul_sigmoid_inplace(gr_r.data(), gz.data(), cch);
        neon->mul_sigmoid_inplace(gr_n.data(), gz.data(), cch);
        CHECK(max_abs_diff(gr_r.data(), gr_n.data(), cch) < 1e-5f, "mul_sigmoid_inplace mismatch");

        // ViT bidirectional attn & 4x4 window attn
        const uint32_t nt = 64, nh = 4, hd = 32;
        auto vq = make_det_floats(nt * nh * hd, 0.3f, 201);
        auto vk = make_det_floats(nt * nh * hd, 0.3f, 202);
        auto vv = make_det_floats(nt * nh * hd, 0.3f, 203);
        std::vector<float> vo_r(nt * nh * hd), vo_n(nt * nh * hd);
        ref->vit_bidirectional_attn(vq.data(), vk.data(), vv.data(), vo_r.data(), nt, nh, hd, 0.1767767f, arena);
        neon->vit_bidirectional_attn(vq.data(), vk.data(), vv.data(), vo_n.data(), nt, nh, hd, 0.1767767f, arena);
        CHECK(max_abs_diff(vo_r.data(), vo_n.data(), vo_r.size()) < 1e-5f, "vit_bidirectional_attn mismatch");

        ref->vit_window_attn_4x4(vq.data(), vk.data(), vv.data(), vo_r.data(), nt / 4, nh, hd, 0.1767767f);
        neon->vit_window_attn_4x4(vq.data(), vk.data(), vv.data(), vo_n.data(), nt / 4, nh, hd, 0.1767767f);
        CHECK(max_abs_diff(vo_r.data(), vo_n.data(), vo_r.size()) < 1e-5f, "vit_window_attn_4x4 mismatch");
        std::printf("  PASS Fused/Sparse/DeltaNet/ViT-Attn Oracles (matvec_pair, matvec_rows, conv1d, gated_rmsnorm, vit_attn)\n");
    }
}

void test_fused_image_preprocess_oracle() {
    std::printf("[Suite 02] Fused Image Preprocess Shader Oracle (RGBA & NV12 Bi-Planar YUV)...\n");
    const char* gpu_label = "GPU";
    auto ref = create_cpu_ref_backend();
    auto gpu = create_standalone_gpu_backend(&gpu_label);
    if (!gpu) {
        std::printf("  SKIP (no standalone GPU backend available)\n");
        return;
    }

    const uint32_t src_w = 160, src_h = 120, dst_sz = 56, ps = 14;
    std::vector<uint8_t> y_plane(src_w * src_h);
    std::vector<uint8_t> uv_plane(src_w * (src_h / 2));
    for (size_t i = 0; i < y_plane.size(); ++i) y_plane[i] = static_cast<uint8_t>((i * 13 + 40) % 220);
    for (size_t i = 0; i < uv_plane.size(); ++i) uv_plane[i] = static_cast<uint8_t>(96 + (i * 7) % 64);

    prt_image_view_t nv12 {};
    nv12.format = PRT_PIXEL_NV12;
    nv12.width = src_w;
    nv12.height = src_h;
    nv12.stride_bytes = src_w;
    nv12.plane0_data = y_plane.data();
    nv12.plane1_data = uv_plane.data();
    nv12.plane1_stride_bytes = src_w;

    const float mean[3] = {0.5f, 0.5f, 0.5f};
    const float istd[3] = {2.0f, 2.0f, 2.0f};
    std::vector<float> chw_ref(3 * dst_sz * dst_sz), chw_gpu(3 * dst_sz * dst_sz);
    std::vector<uint64_t> hash_ref(16), hash_gpu(16);

    ref->preprocess_image_fused(nv12, dst_sz, dst_sz, ps, mean, istd, chw_ref.data(), hash_ref.data());
    gpu->preprocess_image_fused(nv12, dst_sz, dst_sz, ps, mean, istd, chw_gpu.data(), hash_gpu.data());

    const float err = max_abs_diff(chw_ref.data(), chw_gpu.data(), chw_ref.size());
    CHECK(err < 5e-3f, "NV12 %s vs Ref preprocess max_err=%.6f >= 5e-3", gpu_label, err);
    size_t exact_hashes = 0;
    for (size_t i = 0; i < hash_ref.size(); ++i) {
        if (hash_ref[i] == hash_gpu[i]) ++exact_hashes;
        else CHECK(false, "Patch hash mismatch at patch %zu (ref=0x%llx gpu=0x%llx)",
                   i, static_cast<unsigned long long>(hash_ref[i]), static_cast<unsigned long long>(hash_gpu[i]));
    }
    std::printf("  PASS NV12 160x120 -> 56x56 %s Fused Shader | max_err=%.2e | %zu/16 patch hashes exact\n",
                gpu_label, err, exact_hashes);
}

void test_end_to_end_backends_and_memory_budget() {
    std::printf("[Suite 03] End-to-End Multimodal GGUF mmap Parity & 4GB Strict Memory Gate...\n");
    const std::string gguf_path = get_tmp_path("pocketrt_oracle_vlm.gguf");
    CHECK(build_test_multimodal_gguf(gguf_path, "minicpmv"), "Failed to write test GGUF");

    // Verify neutral multi-model family detection across Qwen3-VL & LFM2.5-VL too
    const std::string qwen_path = get_tmp_path("pocketrt_oracle_qwen.gguf");
    CHECK(build_test_multimodal_gguf(qwen_path, "qwen3vl", 64, 128, 1), "Failed to write Qwen GGUF");
    {
        prt_engine_t* qe = nullptr;
        CHECK(prt_engine_create(qwen_path.c_str(), nullptr, &qe) == PRT_OK, "Qwen engine load failed");
        CHECK(prt_engine_model_family(qe) == PRT_FAMILY_QWEN3_VL, "Expected PRT_FAMILY_QWEN3_VL");
        prt_engine_destroy(qe);
        ::unlink(qwen_path.c_str());
    }

    std::vector<uint8_t> img_rgba(80 * 80 * 4, 200);
    for (size_t i = 0; i < img_rgba.size(); i += 4) {
        img_rgba[i + 0] = static_cast<uint8_t>((i * 3) & 0xFF);
        img_rgba[i + 1] = static_cast<uint8_t>((i * 7) & 0xFF);
    }
    prt_image_view_t img {};
    img.format = PRT_PIXEL_RGBA8888;
    img.width = 80;
    img.height = 80;
    img.stride_bytes = 80 * 4;
    img.plane0_data = img_rgba.data();

    auto run_on_backend = [&](prt_backend_type_t btype, std::string& out_txt, prt_memory_stats_t& mstats) {
        DecodeAllocationTracker::reset_violations();
        prt_engine_config_t cfg = prt_default_engine_config();
        cfg.backend = btype;
        cfg.memory_tier = PRT_MEM_TIER_4GB_STRICT;
        cfg.max_context_tokens = 256;

        prt_engine_t* eng = nullptr;
        CHECK(prt_engine_create(gguf_path.c_str(), &cfg, &eng) == PRT_OK, "Engine create failed");
        prt_session_t* sess = nullptr;
        CHECK(prt_session_create(eng, &sess) == PRT_OK, "Session create failed");

        prt_generation_options_t opts = prt_default_generation_options();
        opts.max_new_tokens = 12;
        opts.temperature = 0.0f;

        char buf[1024] = {0};
        size_t len = 0;
        prt_perf_metrics_t pm {};
        CHECK(prt_session_generate(sess, "Receipt:", &img, &opts, nullptr, nullptr, buf, sizeof(buf), &len, &pm) == PRT_OK, "Generate failed");
        out_txt = buf;

        CHECK(prt_engine_get_memory_stats(eng, &mstats) == PRT_OK, "Get memory stats failed");
        prt_session_destroy(sess);
        prt_engine_destroy(eng);
    };

    std::string out_ref, out_neon, out_gpu;
    prt_memory_stats_t st_ref{}, st_neon{}, st_gpu{};
    run_on_backend(PRT_BACKEND_CPU_REF, out_ref, st_ref);
    run_on_backend(PRT_BACKEND_KLEIDIAI_CPU, out_neon, st_neon);
    run_on_backend(preferred_gpu_backend_type(), out_gpu, st_gpu);

    CHECK(out_ref == out_gpu, "Greedy decode parity mismatch between CPU_REF and GPU!");
    CHECK(st_gpu.decode_heap_alloc_count == 0, "Decode loop performed heap allocations!");
#if defined(__SANITIZE_ADDRESS__)
#define PRT_UNDER_ASAN 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define PRT_UNDER_ASAN 1
#endif
#endif
#if !defined(PRT_UNDER_ASAN)
    CHECK(st_gpu.os_phys_footprint_bytes < st_gpu.budget_limit_bytes,
          "Dirty RAM %.1f MB exceeded 4GB Strict budget %.1f MB",
          st_gpu.os_phys_footprint_bytes / (1024.0 * 1024.0),
          st_gpu.budget_limit_bytes / (1024.0 * 1024.0));
#endif

    std::printf("  PASS Greedy Parity (Ref == GPU) | Dirty RAM = %.1f MB / 350.0 MB | Decode Heap Allocs = %llu\n",
                st_gpu.os_phys_footprint_bytes / (1024.0 * 1024.0),
                static_cast<unsigned long long>(st_gpu.decode_heap_alloc_count));

    ::unlink(gguf_path.c_str());
}

void test_jump_ahead_json_and_tool_calling() {
    std::printf("[Suite 04] Jump-Ahead Compressed FSM JSON Extraction & Offline Function Calling...\n");
    const std::string gguf_path = get_tmp_path("pocketrt_fsm_test.gguf");
    CHECK(build_test_multimodal_gguf(gguf_path, "minicpmv"), "Failed to write test GGUF");

    prt_engine_config_t cfg = prt_default_engine_config();
    cfg.backend = preferred_gpu_backend_type();
    cfg.memory_tier = PRT_MEM_TIER_4GB_STRICT;

    prt_engine_t* eng = nullptr;
    CHECK(prt_engine_create(gguf_path.c_str(), &cfg, &eng) == PRT_OK, "Engine create failed");
    prt_session_t* sess = nullptr;
    CHECK(prt_session_create(eng, &sess) == PRT_OK, "Session create failed");

    const char* receipt_schema = R"({
        "type": "object",
        "properties": {
            "merchant_name": {"type": "string", "maxLength": 16},
            "total_amount": {"type": "number"},
            "item_count": {"type": "integer"},
            "currency": {"enum": ["CNY", "USD"]},
            "is_verified": {"type": "boolean"}
        }
    })";

    // Compare Jump-Ahead ON vs OFF on exact same schema!
    prt_generation_options_t opts_no_jump = prt_default_generation_options();
    opts_no_jump.json_schema = receipt_schema;
    opts_no_jump.enable_jump_ahead_fsm = false;

    prt_generation_options_t opts_jump = prt_default_generation_options();
    opts_jump.json_schema = receipt_schema;
    opts_jump.enable_jump_ahead_fsm = true;

    char json_slow[2048] = {0}, json_fast[2048] = {0};
    prt_perf_metrics_t m_slow{}, m_fast{};
    CHECK(prt_session_generate(sess, "Parse receipt", nullptr, &opts_no_jump, nullptr, nullptr, json_slow, sizeof(json_slow), nullptr, &m_slow) == PRT_OK, "Slow FSM failed");
    CHECK(prt_session_generate(sess, "Parse receipt", nullptr, &opts_jump, nullptr, nullptr, json_fast, sizeof(json_fast), nullptr, &m_fast) == PRT_OK, "Jump-Ahead FSM failed");

    JsonNode parsed_fast, parsed_slow;
    CHECK(parse_json_strict(json_fast, parsed_fast), "Jump-Ahead emitted invalid JSON: %s", json_fast);
    CHECK(parse_json_strict(json_slow, parsed_slow), "Standard FSM emitted invalid JSON: %s", json_slow);
    CHECK(parsed_fast.find("merchant_name") != nullptr && parsed_fast.find("total_amount") != nullptr &&
          parsed_fast.find("currency") != nullptr && parsed_fast.find("is_verified") != nullptr,
          "Missing required schema keys in: %s", json_fast);
    CHECK(m_fast.model_forward_steps * 2 < m_slow.model_forward_steps,
          "Expected >2x forward step reduction (fast=%u vs slow=%u)",
          m_fast.model_forward_steps, m_slow.model_forward_steps);

    std::printf("  PASS Schema JSON: %s\n", json_fast);
    std::printf("  PASS Jump-Ahead Forward Steps: %u -> %u (%.2fx fewer weight reads, %u tokens fast-forwarded)\n",
                m_slow.model_forward_steps, m_fast.model_forward_steps,
                static_cast<double>(m_slow.model_forward_steps) / std::max(1u, m_fast.model_forward_steps),
                m_fast.jump_ahead_tokens_fast);

    // Offline Multi-Tool Function Calling Router
    const char* tools_catalog = R"([
        {
            "name": "add_expense",
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {"enum": ["dining", "transit"]},
                    "amount": {"type": "number"}
                }
            }
        },
        {
            "name": "set_alarm",
            "parameters": {
                "type": "object",
                "properties": {
                    "hour": {"type": "integer", "minimum": 0, "maximum": 23}
                }
            }
        }
    ])";

    char tool_out[2048] = {0};
    prt_perf_metrics_t m_tool{};
    CHECK(prt_route_tool_call(sess, "Lunch 38.5 CNY", nullptr, tools_catalog, tool_out, sizeof(tool_out), nullptr, &m_tool) == PRT_OK, "Tool routing failed");
    JsonNode parsed_tool;
    CHECK(parse_json_strict(tool_out, parsed_tool), "Invalid tool call JSON: %s", tool_out);
    CHECK(parsed_tool.find("tool") != nullptr && parsed_tool.find("arguments") != nullptr, "Malformed tool JSON: %s", tool_out);
    std::printf("  PASS Offline Tool Call: %s\n", tool_out);

    // Regression check: clean numeric fractional zeros (blocks .500000, allows .50) & BPE closing tokens (", \n, \n})
    {
        const std::string tok_path = get_tmp_path("pocketrt_fsm_polish_tok.gguf");
        GGUFBuilder tb;
        tb.add_string("general.architecture", "llama");
        tb.add_string("tokenizer.ggml.model", "spm");
        std::vector<std::string> tv = {"<pad>", "<bos>", "<eos>"};
        for (int c = 32; c < 127; ++c) tv.emplace_back(1, static_cast<char>(c));
        const uint32_t id_fm     = static_cast<uint32_t>(tv.size()); tv.push_back("FamilyMart");
        const uint32_t id_qcnl   = static_cast<uint32_t>(tv.size()); tv.push_back("\",\n");
        const uint32_t id_425    = static_cast<uint32_t>(tv.size()); tv.push_back("42.5");
        const uint32_t id_zero   = static_cast<uint32_t>(tv.size()); tv.push_back("0");
        const uint32_t id_cnl    = static_cast<uint32_t>(tv.size()); tv.push_back(",\n");
        const uint32_t id_three  = static_cast<uint32_t>(tv.size()); tv.push_back("3");
        const uint32_t id_nlb    = static_cast<uint32_t>(tv.size()); tv.push_back("\n}");
        tb.add_string_array("tokenizer.ggml.tokens", tv);
        CHECK(tb.write_to_file(tok_path), "Failed to write polish vocab GGUF");

        GGUFModelFile gf;
        CHECK(gf.open_mmap(tok_path.c_str()) == PRT_OK, "Failed to mmap polish vocab GGUF");
        Tokenizer tok;
        CHECK(tok.load_from_gguf(gf), "Failed to load polish vocab");
        JumpAheadJsonDecoder dec;
        const char* pschema = R"({"type":"object","properties":{"merchant":{"type":"string"},"total":{"type":"number"},"count":{"type":"integer"}}})";
        CHECK(dec.compile_json_schema(pschema, tok), "Failed to compile polish schema");
        const uint32_t V = tok.vocab_size();

        // 1) Merchant: Jump-ahead -> "FamilyMart" -> multi-char BPE closing token "\",\n"
        (void)dec.pop_jump_ahead_tokens(true);
        std::vector<float> lg(V, -10.0f);
        uint32_t picked = 0;
        lg[id_fm] = 10.0f;
        CHECK(dec.select_next_value_token(lg.data(), V, 0.0f, 0, picked) && picked == id_fm, "Expected FamilyMart");
        std::fill(lg.begin(), lg.end(), -10.0f);
        lg[id_qcnl] = 10.0f;
        CHECK(dec.select_next_value_token(lg.data(), V, 0.0f, 1, picked) && picked == id_qcnl, "Expected BPE closing \",\\n");

        // 2) Total: Jump-ahead -> "42.5" -> "0" (.50 allowed) -> bias "0" highest vs ",\n" -> MUST reject .500 & pick ",\n"!
        (void)dec.pop_jump_ahead_tokens(true);
        std::fill(lg.begin(), lg.end(), -10.0f);
        lg[id_425] = 10.0f;
        CHECK(dec.select_next_value_token(lg.data(), V, 0.0f, 2, picked) && picked == id_425, "Expected 42.5");
        std::fill(lg.begin(), lg.end(), -10.0f);
        lg[id_zero] = 10.0f; lg[id_cnl] = 5.0f;
        CHECK(dec.select_next_value_token(lg.data(), V, 0.0f, 3, picked) && picked == id_zero, "Expected .50 allowed");
        std::fill(lg.begin(), lg.end(), -10.0f);
        lg[id_zero] = 10.0f; lg[id_cnl] = 5.0f; // .500 MUST be blocked so ",\n" wins!
        CHECK(dec.select_next_value_token(lg.data(), V, 0.0f, 4, picked) && picked == id_cnl, "Expected .500 blocked -> ,\\n");

        // 3) Count: Jump-ahead -> "3" -> "\n}" -> finished!
        (void)dec.pop_jump_ahead_tokens(true);
        std::fill(lg.begin(), lg.end(), -10.0f);
        lg[id_three] = 10.0f;
        CHECK(dec.select_next_value_token(lg.data(), V, 0.0f, 5, picked) && picked == id_three, "Expected 3");
        std::fill(lg.begin(), lg.end(), -10.0f);
        lg[id_nlb] = 10.0f;
        CHECK(dec.select_next_value_token(lg.data(), V, 0.0f, 6, picked) && picked == id_nlb, "Expected \\n}");
        (void)dec.pop_jump_ahead_tokens(true);
        CHECK(dec.is_finished(), "Polish JSON FSM did not finish: %s", dec.accumulated_json().c_str());
        JsonNode pnode;
        CHECK(parse_json_strict(dec.accumulated_json(), pnode),
              "Polish JSON invalid: %s", dec.accumulated_json().c_str());
        CHECK(pnode.get_str("merchant") == "FamilyMart" &&
              pnode.find("total") && std::fabs(pnode.find("total")->num_val - 42.5) < 1e-6 &&
              pnode.get_int("count") == 3 &&
              dec.accumulated_json().find("42.500") == std::string::npos,
              "Unexpected polished JSON: %s", dec.accumulated_json().c_str());
        std::printf("  PASS FSM Polish    : clean 42.50 (.500 blocked) & BPE closing tokens valid\n");
        ::unlink(tok_path.c_str());
    }

    prt_session_destroy(sess);
    prt_engine_destroy(eng);
    ::unlink(gguf_path.c_str());
}

void test_pipelined_album_batch_and_patch_cache() {
    std::printf("[Suite 05] Async NPU+GPU Overlapped Album Batch Pipeline & Template Patch Cache...\n");
    const std::string gguf_path = get_tmp_path("pocketrt_batch_test.gguf");
    CHECK(build_test_multimodal_gguf(gguf_path, "minicpmv"), "Failed to write test GGUF");

    prt_engine_config_t cfg = prt_default_engine_config();
    cfg.backend = preferred_gpu_backend_type();
    cfg.memory_tier = PRT_MEM_TIER_4GB_STRICT;
    cfg.enable_template_patch_cache = true;

    prt_engine_t* eng = nullptr;
    CHECK(prt_engine_create(gguf_path.c_str(), &cfg, &eng) == PRT_OK, "Engine create failed");

    // 10 album screenshots sharing top UI header (top 50% identical, bottom 50% varies per receipt)
    constexpr size_t kBatch = 10;
    std::vector<std::vector<uint8_t>> buffers(kBatch, std::vector<uint8_t>(56 * 56 * 4, 180));
    std::vector<prt_image_view_t> views(kBatch);
    for (size_t b = 0; b < kBatch; ++b) {
        // Vary bottom half only
        for (size_t y = 28; y < 56; ++y) {
            for (size_t x = 0; x < 56; ++x) {
                buffers[b][(y * 56 + x) * 4 + 0] = static_cast<uint8_t>((b * 23 + x) & 0xFF);
            }
        }
        views[b].format = PRT_PIXEL_RGBA8888;
        views[b].width = 56;
        views[b].height = 56;
        views[b].stride_bytes = 56 * 4;
        views[b].plane0_data = buffers[b].data();
    }

    const char* schema = R"({"type":"object","properties":{"total":{"type":"integer"},"currency":{"enum":["CNY"]}}})";
    size_t ok_count = 0;
    auto cb = [](size_t, prt_status_t st, const char* json_utf8, const prt_perf_metrics_t*, void* ud) {
        JsonNode n;
        if (st == PRT_OK && json_utf8 && parse_json_strict(json_utf8, n)) {
            ++(*static_cast<size_t*>(ud));
        }
    };

    prt_perf_metrics_t agg {};
    CHECK(prt_extract_json_batch_pipelined(eng, views.data(), kBatch, "Batch extract:", schema, cb, &ok_count, &agg) == PRT_OK, "Batch pipeline failed");
    CHECK(ok_count == kBatch, "Expected %zu valid JSON items, got %zu", kBatch, ok_count);
    CHECK(agg.visual_patches_cached > 0, "Expected SharedTemplatePatchCache hits > 0, got %u", agg.visual_patches_cached);

    std::printf("  PASS %zu/%zu Batch Receipts Valid | Template Patch Cache Hits: %u / %u patches (%.1f%% reused)\n",
                ok_count, kBatch, agg.visual_patches_cached, agg.visual_patches_total,
                100.0 * agg.visual_patches_cached / std::max(1u, agg.visual_patches_total));

    prt_engine_destroy(eng);
    ::unlink(gguf_path.c_str());
}

void test_production_hardening_q4kv_cancel_oversized_isolation() {
    std::printf("[Suite 06] Production Hardening (Q4_0 4-bit KV, Atomic Cancel, Oversized 4096x3072 Clamp, 20-Turn Isolation)...\n");

    // 6A. Q4_0 4-bit KV Cache GQA differential parity & 47% RAM reduction
    {
        auto ref = create_cpu_ref_backend();
        auto neon = create_kleidiai_cpu_backend(2);
        StaticArena arena;
        CHECK(arena.init(8 * 1024 * 1024), "Arena init failed");

        const uint32_t layers = 4, seq = 2048, n_heads = 4, n_kv = 2, hd = 64, m_op = 4;
        QuantizedKVCache kv_q8_ref, kv_q4_ref, kv_q4_neon;
        CHECK(kv_q8_ref.init(layers, seq, n_kv, hd, PRT_KV_QUANT_Q8_0), "Q8 KV init failed");
        CHECK(kv_q4_ref.init(layers, seq, n_kv, hd, PRT_KV_QUANT_Q4_0), "Q4 ref KV init failed");
        CHECK(kv_q4_neon.init(layers, seq, n_kv, hd, PRT_KV_QUANT_Q4_0), "Q4 neon KV init failed");

        const double kv_ratio = static_cast<double>(kv_q4_ref.reserved_bytes()) / static_cast<double>(kv_q8_ref.reserved_bytes());
        CHECK(kv_ratio < 0.55, "Expected Q4_0 KV to cut RAM by ~47%%, got ratio=%.3f", kv_ratio);

        auto k_pre = make_det_floats(24 * n_kv * hd, 0.5f, 71);
        auto v_pre = make_det_floats(24 * n_kv * hd, 0.5f, 72);
        kv_q8_ref.write_kv_batch(0, 0, 24, k_pre.data(), v_pre.data());
        kv_q4_ref.write_kv_batch(0, 0, 24, k_pre.data(), v_pre.data());
        kv_q4_neon.write_kv_batch(0, 0, 24, k_pre.data(), v_pre.data());

        auto q_new = make_det_floats(m_op * n_heads * hd, 0.6f, 73);
        auto k_new = make_det_floats(m_op * n_kv * hd, 0.6f, 74);
        auto v_new = make_det_floats(m_op * n_kv * hd, 0.6f, 75);
        std::vector<float> o_q8(m_op * n_heads * hd), o_q4_ref(m_op * n_heads * hd), o_q4_neon(m_op * n_heads * hd);
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));

        ref->gqa_attention_q8kv(0, q_new.data(), k_new.data(), v_new.data(), o_q8.data(), m_op, 24, n_heads, n_kv, hd, attn_scale, kv_q8_ref, arena);
        ref->gqa_attention_q8kv(0, q_new.data(), k_new.data(), v_new.data(), o_q4_ref.data(), m_op, 24, n_heads, n_kv, hd, attn_scale, kv_q4_ref, arena);
        neon->gqa_attention_q8kv(0, q_new.data(), k_new.data(), v_new.data(), o_q4_neon.data(), m_op, 24, n_heads, n_kv, hd, attn_scale, kv_q4_neon, arena);

        const double cos_ref_neon = cosine_similarity(o_q4_ref.data(), o_q4_neon.data(), o_q4_ref.size());
        const double cos_q4_vs_q8 = cosine_similarity(o_q8.data(), o_q4_neon.data(), o_q8.size());
        CHECK(cos_ref_neon > 0.999, "Q4_0 KV Ref vs NEON cos=%.6f < 0.999", cos_ref_neon);
        CHECK(cos_q4_vs_q8 > 0.99,  "Q4_0 KV vs Q8_0 KV cos=%.6f < 0.99", cos_q4_vs_q8);
        std::printf("  PASS Q4_0 4-bit KV   | RAM %.1f%% of Q8_0 (-%.1f%%) | Ref==NEON cos=%.6f | vs Q8 cos=%.6f\n",
                    kv_ratio * 100.0, (1.0 - kv_ratio) * 100.0, cos_ref_neon, cos_q4_vs_q8);
    }

    const std::string gguf_path = get_tmp_path("pocketrt_harden_test.gguf");
    CHECK(build_test_multimodal_gguf(gguf_path, "minicpmv"), "Failed to write hardening test GGUF");

    prt_engine_config_t cfg = prt_default_engine_config();
    cfg.backend = PRT_BACKEND_KLEIDIAI_CPU;
    cfg.memory_tier = PRT_MEM_TIER_4GB_STRICT;
    cfg.kv_quant = PRT_KV_QUANT_Q4_0;
    cfg.max_context_tokens = 256;

    prt_engine_t* eng = nullptr;
    CHECK(prt_engine_create(gguf_path.c_str(), &cfg, &eng) == PRT_OK, "Q4_0 KV engine create failed");
    prt_session_t* sess = nullptr;
    CHECK(prt_session_create(eng, &sess) == PRT_OK, "Q4_0 KV session create failed");

    // 6B. Atomic prt_session_cancel() mid-generation + clean recovery
    {
        struct CancelCtx { prt_session_t* sess; uint32_t seen; } cctx {sess, 0};
        auto cancel_cb = [](const char*, uint32_t, bool, void* ud) -> bool {
            auto* c = static_cast<CancelCtx*>(ud);
            if (++c->seen >= 2) prt_session_cancel(c->sess);
            return true;
        };
        prt_generation_options_t opts = prt_default_generation_options();
        opts.max_new_tokens = 24;
        char buf[1024] = {0};
        size_t len = 0;
        prt_perf_metrics_t pm {};
        prt_status_t st = prt_session_generate(sess, "Cancel test:", nullptr, &opts, cancel_cb, &cctx, buf, sizeof(buf), &len, &pm);
        CHECK(st == PRT_ERR_CANCELLED, "Expected PRT_ERR_CANCELLED on atomic cancel, got %d", static_cast<int>(st));

        // Clear cancel and verify clean subsequent generation with zero corruption
        prt_session_clear_cancel(sess);
        prt_session_reset(sess, false);
        opts.max_new_tokens = 8;
        st = prt_session_generate(sess, "Recovery test:", nullptr, &opts, nullptr, nullptr, buf, sizeof(buf), &len, &pm);
        CHECK(st == PRT_OK && len > 0, "Recovery generation after cancel failed (st=%d, len=%zu)", static_cast<int>(st), len);
        std::printf("  PASS Atomic Cancel   | Aborted cleanly after %u tokens -> recovered (len=%zu)\n", cctx.seen, len);
    }

    // 6C. Oversized 4096x3072 camera image clamp guard (zero OOM / zero hang)
    {
        std::vector<uint8_t> big_img(4096u * 3072u * 4u, 140u);
        prt_image_view_t big_view {};
        big_view.format = PRT_PIXEL_RGBA8888;
        big_view.width = 4096;
        big_view.height = 3072;
        big_view.stride_bytes = 4096 * 4;
        big_view.plane0_data = big_img.data();

        prt_session_reset(sess, false);
        char jbuf[1024] = {0};
        size_t jlen = 0;
        prt_perf_metrics_t jpm {};
        const char* schema = R"({"type":"object","properties":{"ok":{"type":"boolean"}}})";
        prt_status_t st = prt_extract_json(sess, &big_view, "Check:", schema, jbuf, sizeof(jbuf), &jlen, &jpm);
        JsonNode parsed;
        CHECK(st == PRT_OK && parse_json_strict(jbuf, parsed), "Oversized 4096x3072 image extract failed: st=%d out=%s", static_cast<int>(st), jbuf);

        // Also verify invalid zero/excessive dimensions fail gracefully without crashing
        prt_image_view_t bad_view = big_view;
        bad_view.width = 32768;
        CHECK(prt_extract_json(sess, &bad_view, "Check:", schema, jbuf, sizeof(jbuf), &jlen, &jpm) == PRT_ERR_INVALID_ARGUMENT,
              "Expected PRT_ERR_INVALID_ARGUMENT for 32768px image");
        std::printf("  PASS Oversized Clamp | 4096x3072 RGBA safely clamped -> valid JSON=%s\n", jbuf);
    }

    // 6D. 20-Turn Sequential Session Isolation (zero cross-session KV pollution & 0 decode allocs)
    {
        DecodeAllocationTracker::reset_violations();
        prt_session_reset(sess, false);
        CHECK(prt_session_pin_system_prefix(sess, "System: receipt extractor.") == PRT_OK, "Prefix pin failed");
        prt_generation_options_t opts = prt_default_generation_options();
        opts.max_new_tokens = 10;
        opts.temperature = 0.0f;

        std::string baseline;
        for (int turn = 0; turn < 20; ++turn) {
            prt_session_reset(sess, true); // keep pinned prefix, clear turn KV
            char buf[512] = {0};
            size_t len = 0;
            prt_perf_metrics_t pm {};
            CHECK(prt_session_generate(sess, "Item A 12 CNY", nullptr, &opts, nullptr, nullptr, buf, sizeof(buf), &len, &pm) == PRT_OK,
                  "Turn %d generate failed", turn);
            if (turn == 0) baseline = buf;
            else CHECK(baseline == std::string(buf), "KV contamination detected on turn %d!", turn);
        }
        CHECK(DecodeAllocationTracker::violation_count() == 0, "Decode alloc violation during 20-turn isolation test!");
        std::printf("  PASS 20-Turn Isolation| 20/20 bit-identical deterministic turns | Decode Allocs = 0\n");
    }

    prt_session_destroy(sess);
    prt_engine_destroy(eng);
    ::unlink(gguf_path.c_str());
}

void test_long_context_demand_paged_kv_and_sliding_sink() {
    std::printf("\n[Suite 07] Long-Context Demand-Paged KV, Adaptive Sizing & Sliding-Window Sink Test\n");

    // 7A. Demand-paged anonymous mmap KV: reserve 32,768 tokens (6 Attn layers, Q4_0 = ~108 MB virtual)
    //     Touch only 64 tokens -> committed_bytes() stays tiny (<1 MB), then trim_unused_pages() drops tail cleanly.
    {
        QuantizedKVCache kv;
        CHECK(kv.init(6, 32768, 2, 256, PRT_KV_QUANT_Q4_0), "32K Q4_0 KV init failed");
        const size_t res_mb = kv.reserved_bytes() / (1024 * 1024);
        CHECK(kv.reserved_bytes() > 100ULL * 1024ULL * 1024ULL, "Expected >100 MB virtual reservation for 32K");
        CHECK(kv.committed_bytes() == 0, "Expected 0 committed bytes before touching any tokens");

        std::vector<float> kf(64 * 2 * 256, 0.25f), vf(64 * 2 * 256, -0.15f);
        for (uint32_t l = 0; l < 6; ++l) {
            CHECK(kv.write_kv_batch(l, 0, 64, kf.data(), vf.data()), "Write 64 tokens failed");
        }
        kv.advance_seq_len(64);
        const size_t comm_64 = kv.committed_bytes();
        CHECK(comm_64 > 0 && comm_64 < 4ULL * 1024ULL * 1024ULL,
              "Expected <4 MB committed for 64/32768 tokens, got %zu", comm_64);

        // Simulate high-water spike to 2048 tokens then clear & trim -> committed drops back to 0!
        for (uint32_t l = 0; l < 6; ++l) {
            CHECK(kv.write_kv_batch(l, 1984, 64, kf.data(), vf.data()), "Write at 1984 failed");
        }
        kv.advance_seq_len(2048);
        const size_t comm_2k = kv.committed_bytes();
        CHECK(comm_2k > comm_64 * 4, "Expected committed bytes to grow with high-water length");
        kv.clear(false);
        CHECK(kv.committed_bytes() == 0, "Expected trim_unused_pages() to drop committed bytes to 0");
        std::printf("  PASS Demand-Paged KV | 32K reserved=%zu MB | 64-tok committed=%.2f MB | post-trim=0 MB\n",
                    res_mb, static_cast<double>(comm_64) / 1048576.0);
    }

    // 7B. Controlled Attention Sink + Sliding-Window KV Eviction:
    //     Configure tight 48-token KV cap with sink=8, generate 40 tokens past cap (0 decode allocs, deterministic!).
    {
        const std::string gguf_path = get_tmp_path("pocketrt_sink_test.gguf");
        CHECK(build_test_multimodal_gguf(gguf_path, "minicpmv"), "Failed to write sink test GGUF");

        // Strict mode (sink = 0): must reject overlong prompt with PRT_ERR_MEMORY_BUDGET_EXCEEDED
        prt_engine_config_t strict_cfg = prt_default_engine_config();
        strict_cfg.backend = PRT_BACKEND_KLEIDIAI_CPU;
        strict_cfg.memory_tier = PRT_MEM_TIER_4GB_STRICT;
        strict_cfg.max_context_tokens = 48;
        strict_cfg.sliding_window_sink_tokens = 0;

        prt_engine_t* strict_eng = nullptr;
        prt_session_t* strict_sess = nullptr;
        CHECK(prt_engine_create(gguf_path.c_str(), &strict_cfg, &strict_eng) == PRT_OK, "Strict engine failed");
        CHECK(prt_session_create(strict_eng, &strict_sess) == PRT_OK, "Strict session failed");
        CHECK(prt_session_max_context_tokens(strict_sess) == 48, "Expected max_context=48");

        std::string long_prompt;
        for (int i = 0; i < 60; ++i) long_prompt += "A ";
        prt_generation_options_t opts = prt_default_generation_options();
        opts.max_new_tokens = 12;
        char buf[1024] = {0};
        size_t len = 0;
        prt_perf_metrics_t pm {};
        CHECK(prt_session_generate(strict_sess, long_prompt.c_str(), nullptr, &opts, nullptr, nullptr, buf, sizeof(buf), &len, &pm)
              == PRT_ERR_MEMORY_BUDGET_EXCEEDED, "Expected strict cap to reject overlong prompt");
        prt_session_destroy(strict_sess);
        prt_engine_destroy(strict_eng);

        // Sliding-window sink mode (sink = 8): ingests >48-token prompt + generates 36 tokens cleanly with 0 decode allocs!
        prt_engine_config_t sink_cfg = strict_cfg;
        sink_cfg.sliding_window_sink_tokens = 8;
        prt_engine_t* sink_eng = nullptr;
        prt_session_t* sink_sess = nullptr;
        CHECK(prt_engine_create(gguf_path.c_str(), &sink_cfg, &sink_eng) == PRT_OK, "Sink engine failed");
        CHECK(prt_session_create(sink_eng, &sink_sess) == PRT_OK, "Sink session failed");

        DecodeAllocationTracker::reset_violations();
        opts.max_new_tokens = 36;
        prt_status_t st = prt_session_generate(sink_sess, long_prompt.c_str(), nullptr, &opts, nullptr, nullptr, buf, sizeof(buf), &len, &pm);
        CHECK(st == PRT_OK && pm.generated_tokens_total == 36,
              "Sliding-window sink generation failed (st=%d, gen=%u)", static_cast<int>(st), pm.generated_tokens_total);
        CHECK(prt_session_current_context_tokens(sink_sess) <= 48, "Active KV exceeded max_seq_len");
        CHECK(DecodeAllocationTracker::violation_count() == 0, "Decode alloc violation during sliding-window eviction!");
        prt_session_trim_unused_kv(sink_sess);
        std::printf("  PASS Sliding Sink    | Prompt=%u tok + Gen=%u tok inside 48-tok window (sink=8) | Active=%u | Decode Allocs=0\n",
                    pm.prompt_tokens, pm.generated_tokens_total, prt_session_current_context_tokens(sink_sess));

        prt_session_destroy(sink_sess);
        prt_engine_destroy(sink_eng);
        ::unlink(gguf_path.c_str());
    }
}

void test_lossless_speculative_decoding() {
    std::printf("\n[Suite 08] Lossless Speculative Decoding (M=4 Verify + Prompt-Lookup N-gram Draft)...\n");

    const std::string gguf_path = get_tmp_path("pocketrt_spec_test.gguf");
    CHECK(build_test_multimodal_gguf(gguf_path, "minicpmv"), "Failed to write speculative test GGUF");

    prt_engine_config_t cfg = prt_default_engine_config();
    cfg.backend = PRT_BACKEND_KLEIDIAI_CPU;
    cfg.memory_tier = PRT_MEM_TIER_4GB_STRICT;
    cfg.max_context_tokens = 256;

    prt_engine_t* eng = nullptr;
    prt_session_t* sess = nullptr;
    CHECK(prt_engine_create(gguf_path.c_str(), &cfg, &eng) == PRT_OK, "Spec engine create failed");
    CHECK(prt_session_create(eng, &sess) == PRT_OK, "Spec session create failed");

    // 8A. Greedy exact bit-for-bit parity: Standard M=1 vs Speculative M=4
    //     Because our synthetic model deterministically repeats high-logit tokens, N-gram drafts
    //     match and must yield 100% identical text with far fewer forward steps and 0 decode allocs!
    const char* prompt = "FamilyMart FamilyMart FamilyMart FamilyMart: ";
    char std_buf[1024] = {0}, spec_buf[1024] = {0};
    size_t std_len = 0, spec_len = 0;
    prt_perf_metrics_t std_m {}, spec_m {};

    prt_generation_options_t std_opts = prt_default_generation_options();
    std_opts.max_new_tokens = 32;
    std_opts.temperature = 0.0f;
    std_opts.enable_speculative_decode = false;
    prt_session_reset(sess, false);
    CHECK(prt_session_generate(sess, prompt, nullptr, &std_opts, nullptr, nullptr, std_buf, sizeof(std_buf), &std_len, &std_m) == PRT_OK,
          "Standard decode failed");

    DecodeAllocationTracker::reset_violations();
    prt_generation_options_t spec_opts = std_opts;
    spec_opts.enable_speculative_decode = true;
    spec_opts.speculative_draft_tokens = 3;
    prt_session_reset(sess, false);
    CHECK(prt_session_generate(sess, prompt, nullptr, &spec_opts, nullptr, nullptr, spec_buf, sizeof(spec_buf), &spec_len, &spec_m) == PRT_OK,
          "Speculative decode failed");

    CHECK(std::string(std_buf) == std::string(spec_buf),
          "Greedy speculative output diverged!\n  Std : [%s]\n  Spec: [%s]", std_buf, spec_buf);
    CHECK(spec_m.speculative_tokens_accepted > 0,
          "Expected speculative_tokens_accepted > 0, got %u (drafted=%u)",
          spec_m.speculative_tokens_accepted, spec_m.speculative_tokens_drafted);
    CHECK(spec_m.model_forward_steps < std_m.model_forward_steps,
          "Expected fewer forward steps (%u vs std %u)", spec_m.model_forward_steps, std_m.model_forward_steps);
    CHECK(DecodeAllocationTracker::violation_count() == 0,
          "Decode alloc violation during speculative verify!");

    std::printf("  PASS Greedy Parity   | Exact Bit-Match (%u tok) | Steps: %u -> %u (%.2fx fewer) | Accepted: %u/%u | Allocs=0\n",
                spec_m.generated_tokens_total, std_m.model_forward_steps, spec_m.model_forward_steps,
                static_cast<double>(std_m.model_forward_steps) / std::max(1u, spec_m.model_forward_steps),
                spec_m.speculative_tokens_accepted, spec_m.speculative_tokens_drafted);

    // 8B. Stochastic speculative rejection sampling (temperature = 0.7f, 0 decode allocs)
    DecodeAllocationTracker::reset_violations();
    prt_generation_options_t stoch_opts = spec_opts;
    stoch_opts.temperature = 0.7f;
    stoch_opts.max_new_tokens = 24;
    char stoch_buf[1024] = {0};
    size_t stoch_len = 0;
    prt_perf_metrics_t stoch_m {};
    prt_session_reset(sess, false);
    CHECK(prt_session_generate(sess, prompt, nullptr, &stoch_opts, nullptr, nullptr, stoch_buf, sizeof(stoch_buf), &stoch_len, &stoch_m) == PRT_OK
          && stoch_len > 0, "Stochastic speculative decode failed");
    CHECK(DecodeAllocationTracker::violation_count() == 0, "Decode alloc violation during stochastic spec decode!");
    std::printf("  PASS Stochastic Spec | Temp=0.7f | Gen=%u tok | Drafted=%u Accepted=%u | Allocs=0\n",
                stoch_m.generated_tokens_total, stoch_m.speculative_tokens_drafted, stoch_m.speculative_tokens_accepted);

    prt_session_destroy(sess);
    prt_engine_destroy(eng);
    ::unlink(gguf_path.c_str());
}

void test_incremental_multiturn_conversation() {
    std::printf("\n[Suite 09] Incremental Multi-Turn Conversation (KV Continuity & Bit-Exact Parity)...\n");

    const std::string gguf_path = get_tmp_path("pocketrt_multiturn_test.gguf");
    CHECK(build_test_multimodal_gguf(gguf_path, "minicpmv"), "Failed to write multiturn test GGUF");

    prt_engine_config_t cfg = prt_default_engine_config();
    cfg.backend = PRT_BACKEND_KLEIDIAI_CPU;
    cfg.memory_tier = PRT_MEM_TIER_4GB_STRICT;
    cfg.max_context_tokens = 256;

    prt_engine_t* eng = nullptr;
    prt_session_t* s_inc = nullptr;
    prt_session_t* s_ref = nullptr;
    CHECK(prt_engine_create(gguf_path.c_str(), &cfg, &eng) == PRT_OK, "Multiturn engine create failed");
    CHECK(prt_session_create(eng, &s_inc) == PRT_OK && prt_session_create(eng, &s_ref) == PRT_OK,
          "Multiturn session create failed");

    // Turn 1 (fresh) + Turn 2 (incremental continue_conversation = true)
    const char* p1 = "User: Receipt FamilyMart 38.5 CNY\nAssistant: ";
    const char* p2 = "\nUser: Currency?\nAssistant: ";
    char t1_out[1024] = {0}, t2_inc[1024] = {0}, t2_ref[1024] = {0};
    prt_perf_metrics_t m1 {}, m2_inc {}, m2_ref {};

    prt_generation_options_t o1 = prt_default_generation_options();
    o1.max_new_tokens = 12;
    o1.temperature = 0.0f;
    o1.enable_speculative_decode = true;
    o1.continue_conversation = false;
    CHECK(prt_session_generate(s_inc, p1, nullptr, &o1, nullptr, nullptr, t1_out, sizeof(t1_out), nullptr, &m1) == PRT_OK,
          "Turn 1 failed");
    const uint32_t kv_after_t1 = prt_session_current_context_tokens(s_inc);

    DecodeAllocationTracker::reset_violations();
    prt_generation_options_t o2 = o1;
    o2.max_new_tokens = 12;
    o2.continue_conversation = true;
    CHECK(prt_session_generate(s_inc, p2, nullptr, &o2, nullptr, nullptr, t2_inc, sizeof(t2_inc), nullptr, &m2_inc) == PRT_OK,
          "Turn 2 incremental failed");
    const uint32_t kv_after_t2 = prt_session_current_context_tokens(s_inc);

    // Reference: single fresh prefill of `p1 + t1_out + p2` must produce the EXACT same Turn 2 tokens!
    std::string combined = std::string(p1) + std::string(t1_out) + std::string(p2);
    prt_generation_options_t o_ref = o1;
    o_ref.max_new_tokens = 12;
    o_ref.continue_conversation = false;
    CHECK(prt_session_generate(s_ref, combined.c_str(), nullptr, &o_ref, nullptr, nullptr, t2_ref, sizeof(t2_ref), nullptr, &m2_ref) == PRT_OK,
          "Reference combined turn failed");

    CHECK(kv_after_t2 > kv_after_t1, "Expected incremental KV length to grow (%u -> %u)", kv_after_t1, kv_after_t2);
    CHECK(m2_inc.prompt_tokens < m2_ref.prompt_tokens,
          "Expected incremental prefill (%u tok) < full re-prefill (%u tok)", m2_inc.prompt_tokens, m2_ref.prompt_tokens);
    CHECK(std::string(t2_inc) == std::string(t2_ref),
          "Incremental Turn 2 diverged from full re-prefill!\n  Inc: [%s]\n  Ref: [%s]", t2_inc, t2_ref);
    CHECK(DecodeAllocationTracker::violation_count() == 0, "Decode alloc violation during incremental Turn 2!");

    std::printf("  PASS Multi-Turn KV   | Turn 2 Bit-Exact vs Full Re-Prefill | Prefill: %u vs %u tok | KV: %u -> %u | Allocs=0\n",
                m2_inc.prompt_tokens, m2_ref.prompt_tokens, kv_after_t1, kv_after_t2);

    prt_session_destroy(s_inc);
    prt_session_destroy(s_ref);
    prt_engine_destroy(eng);
    ::unlink(gguf_path.c_str());
}

void test_sparse_moe_and_qwen4_oracle() {
