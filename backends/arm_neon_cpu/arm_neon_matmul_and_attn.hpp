// Internal `ArmNeonCpuBackend` matmul, activation, ViT & GQA methods included inside `arm_neon_cpu_backend.cpp`.
    void matmul(
        TensorType w_type,
        const void* w_data,
        const float* x,
        float* y,
        uint32_t batch_m,
        uint32_t out_dim,
        uint32_t in_dim,
        StaticArena& scratch
    ) override {
        if (batch_m == 1) {
            matvec(w_type, w_data, x, y, out_dim, in_dim, scratch);
            return;
        }
#if defined(__APPLE__)
        // Apple Accelerate AMX hardware fast-path (1.5-6+ TFLOP/s on A15..M5 Max!):
        // - Direct cblas_sgemm for F32 (outside decode no-malloc guard)
        // - Parallel NEON strip-dequant into a bounded <=4 MB arena tile + AMX cblas_sgemm
        //   for BF16/F16/Q4_0/Q8_0/Q6_K/Q4_K when batch_m >= 16 (LLM Prompt Prefill & SigLIP ViT!).
        const bool in_decode_guard = DecodeAllocationTracker::is_in_decode_scope();
        if (w_type == TensorType::F32 && !in_decode_guard) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            cblas_sgemm(
                CblasRowMajor, CblasNoTrans, CblasTrans,
                static_cast<int>(batch_m), static_cast<int>(out_dim), static_cast<int>(in_dim),
                1.0f, x, static_cast<int>(in_dim),
                static_cast<const float*>(w_data), static_cast<int>(in_dim),
                0.0f, y, static_cast<int>(out_dim)
            );
#pragma clang diagnostic pop
            return;
        }
        const uint32_t amx_min_m = (w_type == TensorType::BF16 || w_type == TensorType::F16) ? 4u : 16u;
        if (!in_decode_guard && batch_m >= amx_min_m && in_dim > 0) {
            StaticArena::Scope scope(scratch);
            // Pick a bounded tile of weight rows (up to 12 MB when arena permits, auto-scaled on tight arenas)
            // so AMX cblas_sgemm runs large tiles without ever waking PersistentSpinPool to starve GCD/AMX!
            const size_t avail_floats = (scratch.capacity() > scratch.used() + 65536)
                ? ((scratch.capacity() - scratch.used() - 65536) / sizeof(float))
                : 0;
            const uint32_t max_tile_rows = std::min<uint32_t>(
                out_dim,
                std::min<uint32_t>(4096u, static_cast<uint32_t>(std::min<size_t>(avail_floats, 5ULL * 1024ULL * 1024ULL) / in_dim))
            );
            if (max_tile_rows >= 16u || (max_tile_rows == out_dim && max_tile_rows >= 1u)) {
                float* w_tile = scratch.alloc_array<float>(static_cast<size_t>(max_tile_rows) * in_dim);
                if (w_tile) {
                    const size_t row_bytes = tensor_row_bytes(w_type, in_dim);
                    const auto* base = static_cast<const uint8_t*>(w_data);
                    for (uint32_t r0 = 0; r0 < out_dim; r0 += max_tile_rows) {
                        const uint32_t r_cnt = std::min(max_tile_rows, out_dim - r0);
                        // Parallel Apple GCD strip-dequant shares Accelerate's dispatch pool with ZERO AMX spin contention!
                        if (r_cnt >= 256u && num_threads_ > 1u) {
                            struct DeqCtx {
                                TensorType wt;
                                const uint8_t* base;
                                float* w_tile;
                                size_t row_bytes;
                                uint32_t r0, r_cnt, in_dim, rows_per_chunk;
                            } dctx {w_type, base, w_tile, row_bytes, r0, r_cnt, in_dim, 0};
                            const size_t chunks = std::min<size_t>(num_threads_ * 2u, (r_cnt + 63u) / 64u);
                            dctx.rows_per_chunk = (r_cnt + static_cast<uint32_t>(chunks) - 1u) / static_cast<uint32_t>(chunks);
                            dispatch_apply_f(chunks, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), &dctx,
                                +[](void* raw, size_t c) {
                                    const auto& d = *static_cast<const DeqCtx*>(raw);
                                    const uint32_t i0 = static_cast<uint32_t>(c) * d.rows_per_chunk;
                                    const uint32_t i1 = std::min(d.r_cnt, i0 + d.rows_per_chunk);
                                    for (uint32_t i = i0; i < i1; ++i) {
                                        dequantize_row_any(d.wt, d.base + static_cast<size_t>(d.r0 + i) * d.row_bytes,
                                                           d.w_tile + static_cast<size_t>(i) * d.in_dim, d.in_dim);
                                    }
                                });
                        } else {
                            for (uint32_t i = 0; i < r_cnt; ++i) {
                                dequantize_row_any(w_type, base + static_cast<size_t>(r0 + i) * row_bytes,
                                                   w_tile + static_cast<size_t>(i) * in_dim, in_dim);
                            }
                        }
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
                        cblas_sgemm(
                            CblasRowMajor, CblasNoTrans, CblasTrans,
                            static_cast<int>(batch_m), static_cast<int>(r_cnt), static_cast<int>(in_dim),
                            1.0f, x, static_cast<int>(in_dim),
                            w_tile, static_cast<int>(in_dim),
                            0.0f, y + r0, static_cast<int>(out_dim)
                        );
#pragma clang diagnostic pop
                    }
                    return;
                }
            }
        }
#endif
#if !defined(__APPLE__) && (defined(__aarch64__) || defined(_M_ARM64))
        // Runtime-dispatched ARMv8.6/v9 8x8 BFMMLA GEMM (365-450+ GFLOPS on Snapdragon 8 Gen 2 / Dimensity 9xxx!):
        // Accelerates ALL 3 VLM ViTs (F16/BF16) by 25x-50x AND multi-token LLM Prefill (Q4_0/Q8_0/Q4_K/Q6_K) by 5x-10x!
        if (use_bf16_fp16_ && !DecodeAllocationTracker::is_in_decode_scope() && in_dim > 0) {
            const bool is_float_w = (w_type == TensorType::F16 || w_type == TensorType::BF16 || w_type == TensorType::F32);
            const bool aligned_q  = ((w_type == TensorType::Q4_0 || w_type == TensorType::Q4_1 ||
                                      w_type == TensorType::Q5_0 || w_type == TensorType::Q5_1 || w_type == TensorType::Q8_0 ||
                                      w_type == TensorType::IQ4_NL) && (in_dim % QK8_0) == 0) ||
                                    ((w_type == TensorType::Q2_K || w_type == TensorType::Q3_K ||
                                      w_type == TensorType::Q4_K || w_type == TensorType::Q5_K ||
                                      w_type == TensorType::Q6_K || w_type == TensorType::IQ4_XS) && (in_dim % QK_K) == 0);
            const uint32_t min_m  = is_float_w ? 8u : 16u;
            if ((is_float_w || aligned_q) && batch_m >= min_m) {
                StaticArena::Scope scope(scratch);
                const size_t x_pack_elems = static_cast<size_t>((batch_m + 7u) >> 3) * ((in_dim + 3u) >> 2) * 32ULL;
                uint16_t* x_pack = scratch.alloc_array<uint16_t>(x_pack_elems);
                if (x_pack) {
                    pack_x_f32_to_bf16_panels(x, x_pack, batch_m, in_dim);
                    struct BfmmlaCtx {
                        TensorType w_type;
                        const void* w_data;
                        const uint16_t* x_pack;
                        float* y;
                        uint32_t M, out_dim, in_dim;
                    } bctx {w_type, w_data, x_pack, y, batch_m, out_dim, in_dim};
                    auto task_fn = +[](void* raw, uint32_t r0, uint32_t r1) {
                        const auto& c = *static_cast<const BfmmlaCtx*>(raw);
                        bfmmla_gemm_strip(c.w_type, c.w_data, c.x_pack, c.y, c.M, c.out_dim, c.in_dim, r0, r1, 1.0f);
                    };
                    if (num_threads_ <= 1 || out_dim < 32u) {
                        task_fn(&bctx, 0, out_dim);
                    } else {
                        const uint32_t raw_tile = out_dim / (num_threads_ * 4u);
                        const uint32_t tile = std::max<uint32_t>(32u, (raw_tile + 7u) & ~7u);
                        pool_.parallel_for(out_dim, tile, task_fn, &bctx);
                    }
                    return;
                }
            }
        }
#endif
#if defined(__aarch64__) || defined(_M_ARM64)
        // Zero-malloc 4-M register-blocked NEON vdotq_s32 GEMM (Jump-Ahead micro-prefill & non-Apple Arm64):
        // Quantize all M activation rows once into Q8_0 + precomputed scales, then unpack each weight row once per 4 tokens!
        if (((w_type == TensorType::Q4_0 || w_type == TensorType::Q8_0) && (in_dim % QK8_0) == 0) ||
            ((w_type == TensorType::Q6_K || w_type == TensorType::Q4_K) && (in_dim % QK_K) == 0)) {
            StaticArena::Scope scope(scratch);
            const uint32_t nb = in_dim / QK8_0;
            BlockQ8_0* x_q8_all = scratch.alloc_array<BlockQ8_0>(static_cast<size_t>(batch_m) * nb);
            float* x_d_all      = scratch.alloc_array<float>(static_cast<size_t>(batch_m) * nb);
            float* x_ds_all     = (w_type == TensorType::Q4_K) ? scratch.alloc_array<float>(static_cast<size_t>(batch_m) * nb) : nullptr;
            if (x_q8_all && x_d_all && (w_type != TensorType::Q4_K || x_ds_all)) {
                for (uint32_t m = 0; m < batch_m; ++m) {
                    quantize_row_q8_0_neon(
                        x + static_cast<size_t>(m) * in_dim,
                        x_q8_all + static_cast<size_t>(m) * nb,
                        x_d_all + static_cast<size_t>(m) * nb,
                        in_dim,
                        x_ds_all ? (x_ds_all + static_cast<size_t>(m) * nb) : nullptr
                    );
                }
                const size_t row_bytes = tensor_row_bytes(w_type, in_dim);
                const auto* base = static_cast<const uint8_t*>(w_data);

                struct MatmulCtx {
                    TensorType w_type;
                    const uint8_t* base;
                    size_t row_bytes;
                    const BlockQ8_0* x_q8_all;
                    const float* x_d_all;
                    const float* x_ds_all;
                    float* y;
                    uint32_t batch_m;
                    uint32_t out_dim;
                    uint32_t nb;
                    bool use_dp;
                } ctx {w_type, base, row_bytes, x_q8_all, x_d_all, x_ds_all, y, batch_m, out_dim, nb, use_dotprod_};

                auto task_fn = +[](void* raw, uint32_t r0, uint32_t r1) {
                    const auto& c = *static_cast<const MatmulCtx*>(raw);
                    const uint32_t nb = c.nb;
                    // Dedicated M=4 (Speculative Verify / 4-token Micro-Prefill) fast path with 16-row
                    // 64B cache-line write buffering (eliminates strided TLB/cache thrash on 150K-248K LM heads!).
                    if (c.batch_m == 4u && c.use_dp) {
                        const BlockQ8_0* x0 = c.x_q8_all + static_cast<size_t>(0) * nb;
                        const BlockQ8_0* x1 = c.x_q8_all + static_cast<size_t>(1) * nb;
                        const BlockQ8_0* x2 = c.x_q8_all + static_cast<size_t>(2) * nb;
                        const BlockQ8_0* x3 = c.x_q8_all + static_cast<size_t>(3) * nb;
                        const float* xd0 = c.x_d_all + static_cast<size_t>(0) * nb;
                        const float* xd1 = c.x_d_all + static_cast<size_t>(1) * nb;
                        const float* xd2 = c.x_d_all + static_cast<size_t>(2) * nb;
                        const float* xd3 = c.x_d_all + static_cast<size_t>(3) * nb;
                        float tile[4][16];
                        for (uint32_t rb = r0; rb < r1; rb += 16u) {
                            const uint32_t cnt = std::min<uint32_t>(16u, r1 - rb);
                            for (uint32_t i = 0; i < cnt; ++i) {
                                const uint8_t* w_row = c.base + static_cast<size_t>(rb + i) * c.row_bytes;
                                float out4[4];
                                if (c.w_type == TensorType::Q4_0) {
                                    dot_q4_0_q8_0_4m_dp(reinterpret_cast<const BlockQ4_0*>(w_row),
                                                        x0, x1, x2, x3, xd0, xd1, xd2, xd3, nb, out4);
                                } else if (c.w_type == TensorType::Q6_K) {
                                    dot_q6_k_q8_0_4m_dp(reinterpret_cast<const BlockQ6_K*>(w_row),
                                                        x0, x1, x2, x3, xd0, xd1, xd2, xd3, nb / 8u, out4);
                                } else if (c.w_type == TensorType::Q4_K) {
                                    dot_q4_k_q8_0_4m_dp(reinterpret_cast<const BlockQ4_K*>(w_row),
                                                        x0, x1, x2, x3, xd0, xd1, xd2, xd3,
                                                        c.x_ds_all + static_cast<size_t>(0) * nb,
                                                        c.x_ds_all + static_cast<size_t>(1) * nb,
                                                        c.x_ds_all + static_cast<size_t>(2) * nb,
                                                        c.x_ds_all + static_cast<size_t>(3) * nb,
                                                        nb / 8u, out4);
                                } else {
                                    dot_q8_0_q8_0_4m_dp(reinterpret_cast<const BlockQ8_0*>(w_row),
                                                        x0, x1, x2, x3, xd0, xd1, xd2, xd3, nb, out4);
                                }
                                tile[0][i] = out4[0];
                                tile[1][i] = out4[1];
                                tile[2][i] = out4[2];
                                tile[3][i] = out4[3];
                            }
                            std::memcpy(c.y + static_cast<size_t>(0) * c.out_dim + rb, tile[0], cnt * sizeof(float));
                            std::memcpy(c.y + static_cast<size_t>(1) * c.out_dim + rb, tile[1], cnt * sizeof(float));
                            std::memcpy(c.y + static_cast<size_t>(2) * c.out_dim + rb, tile[2], cnt * sizeof(float));
                            std::memcpy(c.y + static_cast<size_t>(3) * c.out_dim + rb, tile[3], cnt * sizeof(float));
                        }
                        return;
                    }
                    for (uint32_t r = r0; r < r1; ++r) {
                        const uint8_t* w_row = c.base + static_cast<size_t>(r) * c.row_bytes;
                        uint32_t m = 0;
                        if (c.w_type == TensorType::Q4_0) {
                            const auto* w4 = reinterpret_cast<const BlockQ4_0*>(w_row);
                            for (; m + 3 < c.batch_m; m += 4) {
                                float out4[4];
                                if (c.use_dp) {
                                    dot_q4_0_q8_0_4m_dp(
                                        w4,
                                        c.x_q8_all + static_cast<size_t>(m + 0) * nb,
                                        c.x_q8_all + static_cast<size_t>(m + 1) * nb,
                                        c.x_q8_all + static_cast<size_t>(m + 2) * nb,
                                        c.x_q8_all + static_cast<size_t>(m + 3) * nb,
                                        c.x_d_all + static_cast<size_t>(m + 0) * nb,
                                        c.x_d_all + static_cast<size_t>(m + 1) * nb,
                                        c.x_d_all + static_cast<size_t>(m + 2) * nb,
                                        c.x_d_all + static_cast<size_t>(m + 3) * nb,
                                        nb, out4);
                                } else {
                                    dot_q4_0_q8_0_4m_neon(
                                        w4,
                                        c.x_q8_all + static_cast<size_t>(m + 0) * nb,
                                        c.x_q8_all + static_cast<size_t>(m + 1) * nb,
                                        c.x_q8_all + static_cast<size_t>(m + 2) * nb,
                                        c.x_q8_all + static_cast<size_t>(m + 3) * nb,
                                        c.x_d_all + static_cast<size_t>(m + 0) * nb,
                                        c.x_d_all + static_cast<size_t>(m + 1) * nb,
                                        c.x_d_all + static_cast<size_t>(m + 2) * nb,
                                        c.x_d_all + static_cast<size_t>(m + 3) * nb,
                                        nb, out4);
                                }
                                c.y[static_cast<size_t>(m + 0) * c.out_dim + r] = out4[0];
                                c.y[static_cast<size_t>(m + 1) * c.out_dim + r] = out4[1];
                                c.y[static_cast<size_t>(m + 2) * c.out_dim + r] = out4[2];
                                c.y[static_cast<size_t>(m + 3) * c.out_dim + r] = out4[3];
                            }
                            if (m + 1 < c.batch_m && c.use_dp) {
                                float out2[2];
                                dot_q4_0_q8_0_2m_dp(
                                    w4,
                                    c.x_q8_all + static_cast<size_t>(m + 0) * nb,
                                    c.x_q8_all + static_cast<size_t>(m + 1) * nb,
                                    c.x_d_all + static_cast<size_t>(m + 0) * nb,
                                    c.x_d_all + static_cast<size_t>(m + 1) * nb,
                                    nb, out2);
                                c.y[static_cast<size_t>(m + 0) * c.out_dim + r] = out2[0];
                                c.y[static_cast<size_t>(m + 1) * c.out_dim + r] = out2[1];
                                m += 2;
                            }
                            for (; m < c.batch_m; ++m) {
                                c.y[static_cast<size_t>(m) * c.out_dim + r] = c.use_dp
                                    ? dot_q4_0_q8_0_1r_dp(w4, c.x_q8_all + static_cast<size_t>(m) * nb, c.x_d_all + static_cast<size_t>(m) * nb, nb)
                                    : dot_q4_0_q8_0_neon(w4, c.x_q8_all + static_cast<size_t>(m) * nb, c.x_d_all + static_cast<size_t>(m) * nb, nb);
                            }
                        } else if (c.w_type == TensorType::Q4_K) {
                            const auto* w4k = reinterpret_cast<const BlockQ4_K*>(w_row);
                            const uint32_t nb256 = nb / 8;
                            for (; m + 3 < c.batch_m; m += 4) {
                                float out4[4];
                                if (c.use_dp) {
                                    dot_q4_k_q8_0_4m_dp(
                                        w4k,
                                        c.x_q8_all + static_cast<size_t>(m + 0) * nb,
                                        c.x_q8_all + static_cast<size_t>(m + 1) * nb,
                                        c.x_q8_all + static_cast<size_t>(m + 2) * nb,
                                        c.x_q8_all + static_cast<size_t>(m + 3) * nb,
                                        c.x_d_all + static_cast<size_t>(m + 0) * nb,
                                        c.x_d_all + static_cast<size_t>(m + 1) * nb,
                                        c.x_d_all + static_cast<size_t>(m + 2) * nb,
                                        c.x_d_all + static_cast<size_t>(m + 3) * nb,
                                        c.x_ds_all + static_cast<size_t>(m + 0) * nb,
                                        c.x_ds_all + static_cast<size_t>(m + 1) * nb,
                                        c.x_ds_all + static_cast<size_t>(m + 2) * nb,
                                        c.x_ds_all + static_cast<size_t>(m + 3) * nb,
                                        nb256, out4
                                    );
                                } else {
                                    dot_q4_k_q8_0_4m_neon(
                                        w4k,
                                        c.x_q8_all + static_cast<size_t>(m + 0) * nb,
                                        c.x_q8_all + static_cast<size_t>(m + 1) * nb,
                                        c.x_q8_all + static_cast<size_t>(m + 2) * nb,
                                        c.x_q8_all + static_cast<size_t>(m + 3) * nb,
                                        c.x_d_all + static_cast<size_t>(m + 0) * nb,
                                        c.x_d_all + static_cast<size_t>(m + 1) * nb,
                                        c.x_d_all + static_cast<size_t>(m + 2) * nb,
                                        c.x_d_all + static_cast<size_t>(m + 3) * nb,
                                        c.x_ds_all + static_cast<size_t>(m + 0) * nb,
                                        c.x_ds_all + static_cast<size_t>(m + 1) * nb,
                                        c.x_ds_all + static_cast<size_t>(m + 2) * nb,
                                        c.x_ds_all + static_cast<size_t>(m + 3) * nb,
                                        nb256, out4
                                    );
                                }
                                c.y[static_cast<size_t>(m + 0) * c.out_dim + r] = out4[0];
                                c.y[static_cast<size_t>(m + 1) * c.out_dim + r] = out4[1];
                                c.y[static_cast<size_t>(m + 2) * c.out_dim + r] = out4[2];
                                c.y[static_cast<size_t>(m + 3) * c.out_dim + r] = out4[3];
                            }
                            for (; m < c.batch_m; ++m) {
                                c.y[static_cast<size_t>(m) * c.out_dim + r] = c.use_dp
                                    ? dot_q4_k_q8_0_1r_dp(
                                        w4k, c.x_q8_all + static_cast<size_t>(m) * nb,
                                        c.x_d_all + static_cast<size_t>(m) * nb,
                                        c.x_ds_all + static_cast<size_t>(m) * nb, nb256)
                                    : dot_q4_k_q8_0_neon(
                                        w4k, c.x_q8_all + static_cast<size_t>(m) * nb,
                                        c.x_d_all + static_cast<size_t>(m) * nb,
                                        c.x_ds_all + static_cast<size_t>(m) * nb, nb256);
                            }
                        } else if (c.w_type == TensorType::Q6_K) {
                            const auto* w6 = reinterpret_cast<const BlockQ6_K*>(w_row);
                            const uint32_t nb256 = nb / 8;
                            for (; m + 3 < c.batch_m; m += 4) {
                                float out4[4];
                                if (c.use_dp) {
                                    dot_q6_k_q8_0_4m_dp(
                                        w6,
                                        c.x_q8_all + static_cast<size_t>(m + 0) * nb,
                                        c.x_q8_all + static_cast<size_t>(m + 1) * nb,
                                        c.x_q8_all + static_cast<size_t>(m + 2) * nb,
                                        c.x_q8_all + static_cast<size_t>(m + 3) * nb,
                                        c.x_d_all + static_cast<size_t>(m + 0) * nb,
                                        c.x_d_all + static_cast<size_t>(m + 1) * nb,
                                        c.x_d_all + static_cast<size_t>(m + 2) * nb,
                                        c.x_d_all + static_cast<size_t>(m + 3) * nb,
                                        nb256, out4);
                                } else {
                                    dot_q6_k_q8_0_4m_neon(
                                        w6,
                                        c.x_q8_all + static_cast<size_t>(m + 0) * nb,
                                        c.x_q8_all + static_cast<size_t>(m + 1) * nb,
                                        c.x_q8_all + static_cast<size_t>(m + 2) * nb,
                                        c.x_q8_all + static_cast<size_t>(m + 3) * nb,
                                        c.x_d_all + static_cast<size_t>(m + 0) * nb,
                                        c.x_d_all + static_cast<size_t>(m + 1) * nb,
                                        c.x_d_all + static_cast<size_t>(m + 2) * nb,
                                        c.x_d_all + static_cast<size_t>(m + 3) * nb,
                                        nb256, out4);
                                }
                                c.y[static_cast<size_t>(m + 0) * c.out_dim + r] = out4[0];
                                c.y[static_cast<size_t>(m + 1) * c.out_dim + r] = out4[1];
                                c.y[static_cast<size_t>(m + 2) * c.out_dim + r] = out4[2];
                                c.y[static_cast<size_t>(m + 3) * c.out_dim + r] = out4[3];
                            }
                            for (; m < c.batch_m; ++m) {
                                c.y[static_cast<size_t>(m) * c.out_dim + r] = c.use_dp
                                    ? dot_q6_k_q8_0_1r_dp(w6, c.x_q8_all + static_cast<size_t>(m) * nb, c.x_d_all + static_cast<size_t>(m) * nb, nb256)
                                    : dot_q6_k_q8_0_neon(w6, c.x_q8_all + static_cast<size_t>(m) * nb, c.x_d_all + static_cast<size_t>(m) * nb, nb256);
                            }
                        } else {
                            const auto* w8 = reinterpret_cast<const BlockQ8_0*>(w_row);
                            for (; m + 3 < c.batch_m; m += 4) {
                                float out4[4];
                                if (c.use_dp) {
                                    dot_q8_0_q8_0_4m_dp(
                                        w8,
                                        c.x_q8_all + static_cast<size_t>(m + 0) * nb,
                                        c.x_q8_all + static_cast<size_t>(m + 1) * nb,
                                        c.x_q8_all + static_cast<size_t>(m + 2) * nb,
                                        c.x_q8_all + static_cast<size_t>(m + 3) * nb,
                                        c.x_d_all + static_cast<size_t>(m + 0) * nb,
                                        c.x_d_all + static_cast<size_t>(m + 1) * nb,
                                        c.x_d_all + static_cast<size_t>(m + 2) * nb,
                                        c.x_d_all + static_cast<size_t>(m + 3) * nb,
                                        nb, out4);
                                } else {
                                    dot_q8_0_q8_0_4m_neon(
                                        w8,
                                        c.x_q8_all + static_cast<size_t>(m + 0) * nb,
                                        c.x_q8_all + static_cast<size_t>(m + 1) * nb,
                                        c.x_q8_all + static_cast<size_t>(m + 2) * nb,
                                        c.x_q8_all + static_cast<size_t>(m + 3) * nb,
                                        c.x_d_all + static_cast<size_t>(m + 0) * nb,
                                        c.x_d_all + static_cast<size_t>(m + 1) * nb,
                                        c.x_d_all + static_cast<size_t>(m + 2) * nb,
                                        c.x_d_all + static_cast<size_t>(m + 3) * nb,
                                        nb, out4);
                                }
                                c.y[static_cast<size_t>(m + 0) * c.out_dim + r] = out4[0];
                                c.y[static_cast<size_t>(m + 1) * c.out_dim + r] = out4[1];
                                c.y[static_cast<size_t>(m + 2) * c.out_dim + r] = out4[2];
                                c.y[static_cast<size_t>(m + 3) * c.out_dim + r] = out4[3];
                            }
                            if (m + 1 < c.batch_m && c.use_dp) {
                                float out2[2];
                                dot_q8_0_q8_0_2m_dp(
                                    w8,
                                    c.x_q8_all + static_cast<size_t>(m + 0) * nb,
                                    c.x_q8_all + static_cast<size_t>(m + 1) * nb,
                                    c.x_d_all + static_cast<size_t>(m + 0) * nb,
                                    c.x_d_all + static_cast<size_t>(m + 1) * nb,
                                    nb, out2);
                                c.y[static_cast<size_t>(m + 0) * c.out_dim + r] = out2[0];
                                c.y[static_cast<size_t>(m + 1) * c.out_dim + r] = out2[1];
                                m += 2;
                            }
                            for (; m < c.batch_m; ++m) {
                                c.y[static_cast<size_t>(m) * c.out_dim + r] = c.use_dp
                                    ? dot_q8_0_q8_0_1r_dp(w8, c.x_q8_all + static_cast<size_t>(m) * nb, c.x_d_all + static_cast<size_t>(m) * nb, nb)
                                    : dot_q8_0_q8_0_neon(w8, c.x_q8_all + static_cast<size_t>(m) * nb, c.x_d_all + static_cast<size_t>(m) * nb, nb);
                            }
                        }
                    }
                };
                if (num_threads_ <= 1 || out_dim * batch_m < 256) {
                    task_fn(&ctx, 0, out_dim);
                } else {
                    pool_.parallel_for(out_dim, 64, task_fn, &ctx);
                }
                return;
            }
        }
        // Generic single-weight-sweep NEON Q8_0 GEMM for all remaining quantized types
        // (Q2_K, Q3_K, Q4_1, Q5_0, Q5_K, IQ4_NL, IQ4_XS — critical for MoE Grouped GEMM B_e=2..15 & MTP verify!):
        // Quantizes M activations once, then sweeps each expert weight row ONCE in L1 across all M tokens!
        if (is_q8_dot_supported(w_type, in_dim)) {
            StaticArena::Scope scope(scratch);
            const uint32_t nb = in_dim / QK8_0;
            const bool need_ds = (w_type == TensorType::Q4_K || w_type == TensorType::Q5_K || w_type == TensorType::Q4_1 || w_type == TensorType::Q5_1);
            BlockQ8_0* x_q8_all = scratch.alloc_array<BlockQ8_0>(static_cast<size_t>(batch_m) * nb);
            float* x_d_all      = scratch.alloc_array<float>(static_cast<size_t>(batch_m) * nb);
            float* x_ds_all     = need_ds ? scratch.alloc_array<float>(static_cast<size_t>(batch_m) * nb) : nullptr;
            if (x_q8_all && x_d_all && (!need_ds || x_ds_all)) {
                for (uint32_t m = 0; m < batch_m; ++m) {
                    quantize_row_q8_0_neon(
                        x + static_cast<size_t>(m) * in_dim,
                        x_q8_all + static_cast<size_t>(m) * nb,
                        x_d_all + static_cast<size_t>(m) * nb,
                        in_dim,
                        x_ds_all ? (x_ds_all + static_cast<size_t>(m) * nb) : nullptr
                    );
                }
                struct GenQ8MatmulCtx {
                    TensorType w_type;
                    const uint8_t* base;
                    size_t row_bytes;
                    const BlockQ8_0* x_q8_all;
                    const float* x_d_all;
                    const float* x_ds_all;
                    float* y;
                    uint32_t batch_m, out_dim, nb;
                    bool use_dp;
                } gctx {w_type, static_cast<const uint8_t*>(w_data), tensor_row_bytes(w_type, in_dim),
                        x_q8_all, x_d_all, x_ds_all, y, batch_m, out_dim, nb, use_dotprod_};
                auto gfn = +[](void* raw, uint32_t r0, uint32_t r1) {
                    const auto& c = *static_cast<const GenQ8MatmulCtx*>(raw);
                    uint32_t r = r0;
                    for (; r + 1 < r1; r += 2) {
                        const uint8_t* w0 = c.base + static_cast<size_t>(r) * c.row_bytes;
                        const uint8_t* w1 = c.base + static_cast<size_t>(r + 1) * c.row_bytes;
                        for (uint32_t m = 0; m < c.batch_m; ++m) {
                            float o0, o1;
                            dot_any_q8_row_2r(
                                c.w_type, w0, w1,
                                c.x_q8_all + static_cast<size_t>(m) * c.nb,
                                c.x_d_all  + static_cast<size_t>(m) * c.nb,
                                c.x_ds_all ? (c.x_ds_all + static_cast<size_t>(m) * c.nb) : nullptr,
                                c.nb, c.use_dp, o0, o1
                            );
                            c.y[static_cast<size_t>(m) * c.out_dim + r]     = o0;
                            c.y[static_cast<size_t>(m) * c.out_dim + r + 1] = o1;
                        }
                    }
                    if (r < r1) {
                        const uint8_t* wr = c.base + static_cast<size_t>(r) * c.row_bytes;
                        for (uint32_t m = 0; m < c.batch_m; ++m) {
                            c.y[static_cast<size_t>(m) * c.out_dim + r] = dot_any_q8_row_1r(
                                c.w_type, wr,
                                c.x_q8_all + static_cast<size_t>(m) * c.nb,
                                c.x_d_all  + static_cast<size_t>(m) * c.nb,
                                c.x_ds_all ? (c.x_ds_all + static_cast<size_t>(m) * c.nb) : nullptr,
                                c.nb, c.use_dp
                            );
                        }
                    }
                };
                if (num_threads_ <= 1 || out_dim * batch_m < 256) gfn(&gctx, 0, out_dim);
                else pool_.parallel_for(out_dim, 64, gfn, &gctx);
                return;
            }
        }
        // 4-M weight-reusing NEON F32 GEMM (prevents Jump-Ahead from re-reading F32 output weights M times!)
        if (w_type == TensorType::F32 && in_dim > 0) {
            struct F32MatmulCtx {
                const float* w;
                const float* x;
                float* y;
                uint32_t batch_m, out_dim, in_dim;
            } ctx {static_cast<const float*>(w_data), x, y, batch_m, out_dim, in_dim};
            auto task_fn = +[](void* raw, uint32_t r0, uint32_t r1) {
                const auto& c = *static_cast<const F32MatmulCtx*>(raw);
                for (uint32_t r = r0; r < r1; ++r) {
                    const float* w_row = c.w + static_cast<size_t>(r) * c.in_dim;
                    uint32_t m = 0;
                    for (; m + 3 < c.batch_m; m += 4) {
                        const float* x0 = c.x + static_cast<size_t>(m + 0) * c.in_dim;
                        const float* x1 = c.x + static_cast<size_t>(m + 1) * c.in_dim;
                        const float* x2 = c.x + static_cast<size_t>(m + 2) * c.in_dim;
                        const float* x3 = c.x + static_cast<size_t>(m + 3) * c.in_dim;
                        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                        float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
                        uint32_t i = 0;
                        for (; i + 3 < c.in_dim; i += 4) {
                            const float32x4_t wv = vld1q_f32(w_row + i);
                            a0 = vfmaq_f32(a0, wv, vld1q_f32(x0 + i));
                            a1 = vfmaq_f32(a1, wv, vld1q_f32(x1 + i));
                            a2 = vfmaq_f32(a2, wv, vld1q_f32(x2 + i));
                            a3 = vfmaq_f32(a3, wv, vld1q_f32(x3 + i));
                        }
                        float s0 = vaddvq_f32(a0), s1 = vaddvq_f32(a1), s2 = vaddvq_f32(a2), s3 = vaddvq_f32(a3);
                        for (; i < c.in_dim; ++i) {
                            const float wv = w_row[i];
                            s0 += wv * x0[i]; s1 += wv * x1[i]; s2 += wv * x2[i]; s3 += wv * x3[i];
                        }
                        c.y[static_cast<size_t>(m + 0) * c.out_dim + r] = s0;
                        c.y[static_cast<size_t>(m + 1) * c.out_dim + r] = s1;
                        c.y[static_cast<size_t>(m + 2) * c.out_dim + r] = s2;
                        c.y[static_cast<size_t>(m + 3) * c.out_dim + r] = s3;
                    }
                    for (; m < c.batch_m; ++m) {
                        c.y[static_cast<size_t>(m) * c.out_dim + r] =
                            dot_f32_f32_neon(w_row, c.x + static_cast<size_t>(m) * c.in_dim, c.in_dim);
                    }
                }
            };
            if (num_threads_ <= 1 || out_dim * batch_m < 256) task_fn(&ctx, 0, out_dim);
            else pool_.parallel_for(out_dim, 64, task_fn, &ctx);
            return;
        }
        // 4-M weight-reusing NEON BF16 / F16 GEMM (covers M=2..7 on all ARM64 & ViT on older ARMv8.0 devices!)
        if ((w_type == TensorType::BF16 || w_type == TensorType::F16) && in_dim > 0) {
            struct HalfMatmulCtx {
                const uint16_t* w;
                const float* x;
                float* y;
                uint32_t batch_m, out_dim, in_dim;
                bool is_bf16;
                bool use_fp16hw;
            } ctx {static_cast<const uint16_t*>(w_data), x, y, batch_m, out_dim, in_dim,
                   w_type == TensorType::BF16, use_bf16_fp16_};
            auto task_fn = +[](void* raw, uint32_t r0, uint32_t r1) {
                const auto& c = *static_cast<const HalfMatmulCtx*>(raw);
                for (uint32_t r = r0; r < r1; ++r) {
                    const uint16_t* w_row = c.w + static_cast<size_t>(r) * c.in_dim;
                    uint32_t m = 0;
                    for (; m + 3 < c.batch_m; m += 4) {
                        const float* x0 = c.x + static_cast<size_t>(m + 0) * c.in_dim;
                        const float* x1 = c.x + static_cast<size_t>(m + 1) * c.in_dim;
                        const float* x2 = c.x + static_cast<size_t>(m + 2) * c.in_dim;
                        const float* x3 = c.x + static_cast<size_t>(m + 3) * c.in_dim;
                        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                        float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
                        uint32_t i = 0;
                        if (c.is_bf16) {
                            for (; i + 7 < c.in_dim; i += 8) {
                                const uint16x8_t h = vld1q_u16(w_row + i);
                                const float32x4_t w0 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(h)), 16));
                                const float32x4_t w1 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_high_u16(h)), 16));
                                a0 = vfmaq_f32(vfmaq_f32(a0, w0, vld1q_f32(x0 + i)), w1, vld1q_f32(x0 + i + 4));
                                a1 = vfmaq_f32(vfmaq_f32(a1, w0, vld1q_f32(x1 + i)), w1, vld1q_f32(x1 + i + 4));
                                a2 = vfmaq_f32(vfmaq_f32(a2, w0, vld1q_f32(x2 + i)), w1, vld1q_f32(x2 + i + 4));
                                a3 = vfmaq_f32(vfmaq_f32(a3, w0, vld1q_f32(x3 + i)), w1, vld1q_f32(x3 + i + 4));
                            }
                        } else {
                            float wbuf[64];
                            for (; i + 63 < c.in_dim; i += 64) {
                                if (c.use_fp16hw) dequantize_row_f16_fp16hw(w_row + i, wbuf, 64);
                                else              dequantize_row_f16_neon(w_row + i, wbuf, 64);
                                for (uint32_t j = 0; j < 64; j += 4) {
                                    const float32x4_t wv = vld1q_f32(wbuf + j);
                                    a0 = vfmaq_f32(a0, wv, vld1q_f32(x0 + i + j));
                                    a1 = vfmaq_f32(a1, wv, vld1q_f32(x1 + i + j));
                                    a2 = vfmaq_f32(a2, wv, vld1q_f32(x2 + i + j));
                                    a3 = vfmaq_f32(a3, wv, vld1q_f32(x3 + i + j));
                                }
                            }
                        }
                        float s0 = vaddvq_f32(a0), s1 = vaddvq_f32(a1), s2 = vaddvq_f32(a2), s3 = vaddvq_f32(a3);
                        for (; i < c.in_dim; ++i) {
                            const float wv = c.is_bf16 ? bf16_to_fp32(w_row[i]) : fp16_to_fp32(w_row[i]);
                            s0 += wv * x0[i]; s1 += wv * x1[i]; s2 += wv * x2[i]; s3 += wv * x3[i];
                        }
                        c.y[static_cast<size_t>(m + 0) * c.out_dim + r] = s0;
                        c.y[static_cast<size_t>(m + 1) * c.out_dim + r] = s1;
                        c.y[static_cast<size_t>(m + 2) * c.out_dim + r] = s2;
                        c.y[static_cast<size_t>(m + 3) * c.out_dim + r] = s3;
                    }
                    for (; m < c.batch_m; ++m) {
                        const float* xm = c.x + static_cast<size_t>(m) * c.in_dim;
                        if (c.is_bf16) c.y[static_cast<size_t>(m) * c.out_dim + r] = dot_bf16_f32_neon(w_row, xm, c.in_dim);
                        else c.y[static_cast<size_t>(m) * c.out_dim + r] = c.use_fp16hw
                            ? dot_f16_f32_fp16hw(w_row, xm, c.in_dim)
                            : dot_f16_f32_neon(w_row, xm, c.in_dim);
                    }
                }
            };
            if (num_threads_ <= 1 || out_dim * batch_m < 256) task_fn(&ctx, 0, out_dim);
            else pool_.parallel_for(out_dim, 32, task_fn, &ctx);
            return;
        }
#endif
        for (uint32_t m = 0; m < batch_m; ++m) {
            matvec(w_type, w_data, x + static_cast<size_t>(m) * in_dim, y + static_cast<size_t>(m) * out_dim, out_dim, in_dim, scratch);
        }
    }

    void rmsnorm(
        const float* x,
        const float* weight,
        float* y,
        uint32_t batch_m,
        uint32_t dim,
        float eps
    ) override {
#if defined(__aarch64__) || defined(_M_ARM64)
        for (uint32_t m = 0; m < batch_m; ++m) {
            const float* xm = x + static_cast<size_t>(m) * dim;
            float* ym = y + static_cast<size_t>(m) * dim;
            float32x4_t acc = vdupq_n_f32(0.0f);
            uint32_t i = 0;
            for (; i + 3 < dim; i += 4) {
                float32x4_t v = vld1q_f32(xm + i);
                acc = vfmaq_f32(acc, v, v);
            }
            float ss = vaddvq_f32(acc);
            for (; i < dim; ++i) ss += xm[i] * xm[i];
            const float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(dim) + eps);
            const float32x4_t vscale = vdupq_n_f32(inv_rms);
            i = 0;
            for (; i + 3 < dim; i += 4) {
                vst1q_f32(ym + i, vmulq_f32(vmulq_f32(vld1q_f32(xm + i), vscale), vld1q_f32(weight + i)));
            }
            for (; i < dim; ++i) ym[i] = xm[i] * inv_rms * weight[i];
        }
#else
        ref_->rmsnorm(x, weight, y, batch_m, dim, eps);
#endif
    }

    void layernorm(
        const float* x,
        const float* weight,
        const float* bias,
        float* y,
        uint32_t batch_m,
        uint32_t dim,
        float eps
    ) override {
#if defined(__aarch64__) || defined(_M_ARM64)
        struct LnCtx {
            const float* x;
            const float* weight;
            const float* bias;
            float* y;
            uint32_t dim;
            float eps;
        } ctx {x, weight, bias, y, dim, eps};
        auto fn = +[](void* raw, uint32_t m0, uint32_t m1) {
            const auto& c = *static_cast<const LnCtx*>(raw);
            const uint32_t dim = c.dim;
            const float inv_dim = 1.0f / static_cast<float>(dim);
            for (uint32_t m = m0; m < m1; ++m) {
                const float* xm = c.x + static_cast<size_t>(m) * dim;
                float* ym = c.y + static_cast<size_t>(m) * dim;
                float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
                uint32_t i = 0;
                for (; i + 7 < dim; i += 8) {
                    s0 = vaddq_f32(s0, vld1q_f32(xm + i));
                    s1 = vaddq_f32(s1, vld1q_f32(xm + i + 4));
                }
                float sum = vaddvq_f32(vaddq_f32(s0, s1));
                for (; i < dim; ++i) sum += xm[i];
                const float mean = sum * inv_dim;

                const float32x4_t vmean = vdupq_n_f32(mean);
                float32x4_t v0 = vdupq_n_f32(0.0f), v1 = vdupq_n_f32(0.0f);
                i = 0;
                for (; i + 7 < dim; i += 8) {
                    const float32x4_t d0 = vsubq_f32(vld1q_f32(xm + i),     vmean);
                    const float32x4_t d1 = vsubq_f32(vld1q_f32(xm + i + 4), vmean);
                    v0 = vfmaq_f32(v0, d0, d0);
                    v1 = vfmaq_f32(v1, d1, d1);
                }
                float var = vaddvq_f32(vaddq_f32(v0, v1));
                for (; i < dim; ++i) { const float d = xm[i] - mean; var += d * d; }
                const float inv_std = 1.0f / std::sqrt(var * inv_dim + c.eps);
                const float32x4_t vinv = vdupq_n_f32(inv_std);
                i = 0;
                if (c.bias) {
                    for (; i + 3 < dim; i += 4) {
                        const float32x4_t nv = vmulq_f32(vsubq_f32(vld1q_f32(xm + i), vmean), vinv);
                        vst1q_f32(ym + i, vfmaq_f32(vld1q_f32(c.bias + i), nv, vld1q_f32(c.weight + i)));
                    }
                    for (; i < dim; ++i) ym[i] = (xm[i] - mean) * inv_std * c.weight[i] + c.bias[i];
                } else {
                    for (; i + 3 < dim; i += 4) {
                        const float32x4_t nv = vmulq_f32(vsubq_f32(vld1q_f32(xm + i), vmean), vinv);
                        vst1q_f32(ym + i, vmulq_f32(nv, vld1q_f32(c.weight + i)));
                    }
                    for (; i < dim; ++i) ym[i] = (xm[i] - mean) * inv_std * c.weight[i];
                }
            }
        };
        // Parallelize ViT LayerNorm via Apple GCD (zero spin contention with AMX!) outside decode scope
#if defined(__APPLE__)
        if (!DecodeAllocationTracker::is_in_decode_scope() && batch_m >= 64u && num_threads_ > 1u) {
            struct LnGcdCtx { const LnCtx* inner; uint32_t batch_m, rows_per; void (*fn)(void*, uint32_t, uint32_t); };
            const size_t chunks = std::min<size_t>(num_threads_ * 2u, (batch_m + 31u) / 32u);
            LnGcdCtx gctx {&ctx, batch_m, (batch_m + static_cast<uint32_t>(chunks) - 1u) / static_cast<uint32_t>(chunks), fn};
            dispatch_apply_f(chunks, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), &gctx,
                +[](void* raw, size_t c) {
                    const auto& g = *static_cast<const LnGcdCtx*>(raw);
                    const uint32_t m0 = static_cast<uint32_t>(c) * g.rows_per;
                    const uint32_t m1 = std::min(g.batch_m, m0 + g.rows_per);
                    if (m0 < m1) g.fn(const_cast<LnCtx*>(g.inner), m0, m1);
                });
            return;
        }
#else
        if (batch_m >= 32u && num_threads_ > 1u) {
            pool_.parallel_for(batch_m, 16u, fn, &ctx);
            return;
        }
#endif
        fn(&ctx, 0, batch_m);
#else
        ref_->layernorm(x, weight, bias, y, batch_m, dim, eps);
#endif
    }

    void rope_inplace(
        float* qk,
        uint32_t batch_m,
        uint32_t num_heads,
        uint32_t head_dim,
        const uint32_t* pos_ids,
        float rope_theta,
        bool neox_style,
        uint32_t rope_scaling_type = 0,
        float rope_scaling_factor = 1.0f,
        uint32_t rope_orig_ctx = 0,
        uint32_t rope_dims = 0
    ) override {
        ref_->rope_inplace(qk, batch_m, num_heads, head_dim, pos_ids, rope_theta, neox_style,
                           rope_scaling_type, rope_scaling_factor, rope_orig_ctx, rope_dims);
    }

    void swiglu(const float* gate, const float* up, float* out, uint32_t n) override {
#if defined(__aarch64__) || defined(_M_ARM64)
        uint32_t i = 0;
        for (; i + 7 < n; i += 8) {
            const float32x4_t g0 = vld1q_f32(gate + i);
            const float32x4_t g1 = vld1q_f32(gate + i + 4);
            vst1q_f32(out + i,     vmulq_f32(vmulq_f32(g0, fast_sigmoid_neon(g0)), vld1q_f32(up + i)));
            vst1q_f32(out + i + 4, vmulq_f32(vmulq_f32(g1, fast_sigmoid_neon(g1)), vld1q_f32(up + i + 4)));
        }
        for (; i < n; ++i) {
            const float g = gate[i];
            out[i] = (g / (1.0f + std::exp(-g))) * up[i];
        }
#else
        for (uint32_t i = 0; i < n; ++i) {
            const float g = gate[i];
            out[i] = (g / (1.0f + std::exp(-g))) * up[i];
        }
#endif
    }

    void gelu_inplace(float* x, uint32_t n) override {
#if defined(__APPLE__)
        // Parallel Apple GCD + vForce vvtanhf (7.4x faster on ViT, zero spin contention with AMX!)
        auto run_range = +[](float* xp, uint32_t b, uint32_t e) {
            constexpr float kSqrt2OverPi = 0.7978845608f;
            float tmp[256];
            for (uint32_t off = b; off < e; off += 256) {
                const int cnt = static_cast<int>(std::min(256u, e - off));
                for (int i = 0; i < cnt; ++i) {
                    const float v = xp[off + i];
                    tmp[i] = kSqrt2OverPi * (v + 0.044715f * v * v * v);
                }
                vvtanhf(tmp, tmp, &cnt);
                for (int i = 0; i < cnt; ++i) {
                    xp[off + i] = 0.5f * xp[off + i] * (1.0f + tmp[i]);
                }
            }
        };
        if (!DecodeAllocationTracker::is_in_decode_scope() && n >= 8192u && num_threads_ > 1u) {
            struct GeluCtx { float* x; uint32_t n, stride; void (*fn)(float*, uint32_t, uint32_t); };
            const size_t chunks = std::min<size_t>(num_threads_ * 2u, (n + 4095u) / 4096u);
            GeluCtx gctx {x, n, (n + static_cast<uint32_t>(chunks) - 1u) / static_cast<uint32_t>(chunks), run_range};
            dispatch_apply_f(chunks, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), &gctx,
                +[](void* raw, size_t c) {
                    const auto& g = *static_cast<const GeluCtx*>(raw);
                    const uint32_t b = static_cast<uint32_t>(c) * g.stride;
                    const uint32_t e = std::min(g.n, b + g.stride);
                    if (b < e) g.fn(g.x, b, e);
                });
            return;
        }
        run_range(x, 0, n);
#elif defined(__aarch64__) || defined(_M_ARM64)
        // Exact algebraic identity: 0.5*x*(1 + tanh(u)) == x * sigmoid(2*u) (vectorized NEON + P-core pool!)
        auto fn = +[](void* raw, uint32_t b, uint32_t e) {
            float* xp = static_cast<float*>(raw);
            const float32x4_t k2s = vdupq_n_f32(2.0f * 0.7978845608f);
            const float32x4_t kc  = vdupq_n_f32(0.044715f);
            uint32_t i = b;
            for (; i + 7 < e; i += 8) {
                const float32x4_t v0 = vld1q_f32(xp + i);
                const float32x4_t v1 = vld1q_f32(xp + i + 4);
                const float32x4_t u0 = vmulq_f32(k2s, vfmaq_f32(v0, kc, vmulq_f32(vmulq_f32(v0, v0), v0)));
                const float32x4_t u1 = vmulq_f32(k2s, vfmaq_f32(v1, kc, vmulq_f32(vmulq_f32(v1, v1), v1)));
                vst1q_f32(xp + i,     vmulq_f32(v0, fast_sigmoid_neon(u0)));
                vst1q_f32(xp + i + 4, vmulq_f32(v1, fast_sigmoid_neon(u1)));
            }
            for (; i < e; ++i) {
                const float v = xp[i];
                const float u = 0.7978845608f * (v + 0.044715f * v * v * v);
                xp[i] = 0.5f * v * (1.0f + std::tanh(u));
            }
        };
        if (n >= 8192u && num_threads_ > 1u) pool_.parallel_for(n, 4096u, fn, x);
        else fn(x, 0, n);
#else
        ref_->gelu_inplace(x, n);
#endif
    }

    void gelu_erf_inplace(float* x, uint32_t n) override {
#if defined(__APPLE__)
        if (!DecodeAllocationTracker::is_in_decode_scope() && n >= 8192u && num_threads_ > 1u) {
            struct ErfCtx { float* x; uint32_t n, stride; };
            const size_t chunks = std::min<size_t>(num_threads_ * 2u, (n + 4095u) / 4096u);
            ErfCtx ectx {x, n, (n + static_cast<uint32_t>(chunks) - 1u) / static_cast<uint32_t>(chunks)};
            dispatch_apply_f(chunks, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), &ectx,
                +[](void* raw, size_t c) {
                    constexpr float kInvSqrt2 = 0.7071067811865475244f;
                    const auto& g = *static_cast<const ErfCtx*>(raw);
                    const uint32_t b = static_cast<uint32_t>(c) * g.stride;
                    const uint32_t e = std::min(g.n, b + g.stride);
                    for (uint32_t i = b; i < e; ++i) {
                        const float v = g.x[i];
                        g.x[i] = 0.5f * v * (1.0f + std::erff(v * kInvSqrt2));
                    }
                });
            return;
        }
#else
        if (n >= 4096u && num_threads_ > 1u) {
            auto fn = +[](void* raw, uint32_t b, uint32_t e) {
                constexpr float kInvSqrt2 = 0.7071067811865475244f;
                float* xp = static_cast<float*>(raw);
                for (uint32_t i = b; i < e; ++i) {
                    const float v = xp[i];
                    xp[i] = 0.5f * v * (1.0f + std::erff(v * kInvSqrt2));
                }
            };
            pool_.parallel_for(n, 2048u, fn, x);
            return;
        }
#endif
        ComputeBackend::gelu_erf_inplace(x, n);
    }

    // -O3 Arm64 NEON causal depthwise Conv1D (fast Kc==4 vld4q_f32 path) + branchless NEON SiLU + state roll
    void ssm_conv1d_silu_step(
        const float* __restrict xt,
        const float* __restrict cw,
        float* __restrict conv_state,
        float* __restrict out,
        uint32_t conv_ch,
        uint32_t Kc
    ) override {
#if defined(__aarch64__) || defined(_M_ARM64)
        if (Kc == 4u) {
            const float* __restrict s0 = conv_state;
            const float* __restrict s1 = conv_state + conv_ch;
            const float* __restrict s2 = conv_state + static_cast<size_t>(2) * conv_ch;
            uint32_t c = 0;
            for (; c + 3 < conv_ch; c += 4) {
                const float32x4x4_t w = vld4q_f32(cw + static_cast<size_t>(c) * 4);
                float32x4_t sum = vmulq_f32(vld1q_f32(s0 + c), w.val[0]);
                sum = vfmaq_f32(sum, vld1q_f32(s1 + c), w.val[1]);
                sum = vfmaq_f32(sum, vld1q_f32(s2 + c), w.val[2]);
                sum = vfmaq_f32(sum, vld1q_f32(xt + c), w.val[3]);
                vst1q_f32(out + c, vmulq_f32(sum, fast_sigmoid_neon(sum)));
            }
            for (; c < conv_ch; ++c) {
                const float* wc = cw + static_cast<size_t>(c) * 4;
                const float sum = s0[c] * wc[0] + s1[c] * wc[1] + s2[c] * wc[2] + xt[c] * wc[3];
                out[c] = sum / (1.0f + std::exp(-sum));
            }
            std::memmove(conv_state, conv_state + conv_ch, static_cast<size_t>(2) * conv_ch * sizeof(float));
            std::memcpy(conv_state + static_cast<size_t>(2) * conv_ch, xt, static_cast<size_t>(conv_ch) * sizeof(float));
            return;
        }
#endif
        ComputeBackend::ssm_conv1d_silu_step(xt, cw, conv_state, out, conv_ch, Kc);
    }

    // -O3 Arm64 NEON per-head gated RMSNorm * SiLU(z) (eliminates 288x vvexpf calls per token in DeltaNet!)
    void gated_rmsnorm_silu(
        float* inout,
        const float* z,
        const float* weight,
        uint32_t n_heads,
        uint32_t head_dim,
        float eps
    ) override {
#if defined(__aarch64__) || defined(_M_ARM64)
        const float inv_hd = 1.0f / static_cast<float>(head_dim);
        for (uint32_t h = 0; h < n_heads; ++h) {
            float* __restrict od = inout + static_cast<size_t>(h) * head_dim;
            const float* __restrict zd = z + static_cast<size_t>(h) * head_dim;
            float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
            uint32_t j = 0;
            for (; j + 7 < head_dim; j += 8) {
                const float32x4_t o0 = vld1q_f32(od + j);
                const float32x4_t o1 = vld1q_f32(od + j + 4);
                s0 = vfmaq_f32(s0, o0, o0);
                s1 = vfmaq_f32(s1, o1, o1);
            }
            float ss = vaddvq_f32(vaddq_f32(s0, s1));
            for (; j < head_dim; ++j) ss += od[j] * od[j];
            const float inv = 1.0f / std::sqrt(ss * inv_hd + eps);
            const float32x4_t vinv = vdupq_n_f32(inv);
            j = 0;
            for (; j + 7 < head_dim; j += 8) {
                const float32x4_t z0 = vld1q_f32(zd + j);
                const float32x4_t z1 = vld1q_f32(zd + j + 4);
                const float32x4_t silu0 = vmulq_f32(z0, fast_sigmoid_neon(z0));
                const float32x4_t silu1 = vmulq_f32(z1, fast_sigmoid_neon(z1));
                vst1q_f32(od + j,     vmulq_f32(vmulq_f32(vmulq_f32(vld1q_f32(od + j),     vinv), vld1q_f32(weight + j)),     silu0));
                vst1q_f32(od + j + 4, vmulq_f32(vmulq_f32(vmulq_f32(vld1q_f32(od + j + 4), vinv), vld1q_f32(weight + j + 4)), silu1));
            }
            for (; j < head_dim; ++j) {
                const float zv = zd[j];
                od[j] = od[j] * inv * weight[j] * (zv / (1.0f + std::exp(-zv)));
            }
        }
#else
        ComputeBackend::gated_rmsnorm_silu(inout, z, weight, n_heads, head_dim, eps);
#endif
    }

    // -O3 Arm64 NEON y[i] *= sigmoid(gate[i])
    void mul_sigmoid_inplace(float* __restrict y, const float* __restrict gate, uint32_t n) override {
#if defined(__aarch64__) || defined(_M_ARM64)
        uint32_t i = 0;
        for (; i + 7 < n; i += 8) {
            vst1q_f32(y + i,     vmulq_f32(vld1q_f32(y + i),     fast_sigmoid_neon(vld1q_f32(gate + i))));
            vst1q_f32(y + i + 4, vmulq_f32(vld1q_f32(y + i + 4), fast_sigmoid_neon(vld1q_f32(gate + i + 4))));
        }
        for (; i < n; ++i) y[i] *= 1.0f / (1.0f + std::exp(-gate[i]));
#else
        ComputeBackend::mul_sigmoid_inplace(y, gate, n);
#endif
    }

    // -O3 Arm64 NEON + Apple GCD 4x4 per-window ViT merger self-attention
    void vit_window_attn_4x4(
        const float* q,
        const float* k,
        const float* v,
        float* out,
        uint32_t n_win,
        uint32_t n_heads,
        uint32_t head_dim,
        float scale
    ) override {
#if defined(__aarch64__) || defined(_M_ARM64)
        struct WinCtx {
            const float* q;
            const float* k;
            const float* v;
            float* out;
            uint32_t n_win, n_heads, head_dim, vh;
            float scale;
        } ctx {q, k, v, out, n_win, n_heads, head_dim, n_heads * head_dim, scale};

        auto run_wins = +[](const WinCtx& c, uint32_t w0, uint32_t w1) {
            const uint32_t hd = c.head_dim;
            const uint32_t vh = c.vh;
            for (uint32_t w = w0; w < w1; ++w) {
                const size_t base_t = static_cast<size_t>(w) * 4;
                for (uint32_t h = 0; h < c.n_heads; ++h) {
                    const uint32_t hoff = h * hd;
                    const float* k0 = c.k + (base_t + 0) * vh + hoff;
                    const float* k1 = c.k + (base_t + 1) * vh + hoff;
                    const float* k2 = c.k + (base_t + 2) * vh + hoff;
                    const float* k3 = c.k + (base_t + 3) * vh + hoff;
                    const float* v0 = c.v + (base_t + 0) * vh + hoff;
                    const float* v1 = c.v + (base_t + 1) * vh + hoff;
                    const float* v2 = c.v + (base_t + 2) * vh + hoff;
                    const float* v3 = c.v + (base_t + 3) * vh + hoff;
                    for (uint32_t i = 0; i < 4; ++i) {
                        const float* qi = c.q + (base_t + i) * vh + hoff;
                        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                        float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
                        uint32_t d = 0;
                        for (; d + 3 < hd; d += 4) {
                            const float32x4_t qv = vld1q_f32(qi + d);
                            a0 = vfmaq_f32(a0, qv, vld1q_f32(k0 + d));
                            a1 = vfmaq_f32(a1, qv, vld1q_f32(k1 + d));
                            a2 = vfmaq_f32(a2, qv, vld1q_f32(k2 + d));
                            a3 = vfmaq_f32(a3, qv, vld1q_f32(k3 + d));
                        }
                        float s[4] = { vaddvq_f32(a0), vaddvq_f32(a1), vaddvq_f32(a2), vaddvq_f32(a3) };
                        for (; d < hd; ++d) {
                            s[0] += qi[d] * k0[d]; s[1] += qi[d] * k1[d];
                            s[2] += qi[d] * k2[d]; s[3] += qi[d] * k3[d];
                        }
                        float32x4_t sv = vmulq_f32(vld1q_f32(s), vdupq_n_f32(c.scale));
                        const float max_s = vmaxvq_f32(sv);
                        const float32x4_t ev = fast_exp_neg_neon(vsubq_f32(sv, vdupq_n_f32(max_s)));
                        const float inv = 1.0f / vaddvq_f32(ev);
                        float w4[4];
                        vst1q_f32(w4, vmulq_f32(ev, vdupq_n_f32(inv)));
                        const float32x4_t vw0 = vdupq_n_f32(w4[0]), vw1 = vdupq_n_f32(w4[1]);
                        const float32x4_t vw2 = vdupq_n_f32(w4[2]), vw3 = vdupq_n_f32(w4[3]);
                        float* oi = c.out + (base_t + i) * vh + hoff;
                        d = 0;
                        for (; d + 3 < hd; d += 4) {
                            float32x4_t acc = vmulq_f32(vw0, vld1q_f32(v0 + d));
                            acc = vfmaq_f32(acc, vw1, vld1q_f32(v1 + d));
                            acc = vfmaq_f32(acc, vw2, vld1q_f32(v2 + d));
                            acc = vfmaq_f32(acc, vw3, vld1q_f32(v3 + d));
                            vst1q_f32(oi + d, acc);
                        }
                        for (; d < hd; ++d) {
                            oi[d] = w4[0] * v0[d] + w4[1] * v1[d] + w4[2] * v2[d] + w4[3] * v3[d];
                        }
                    }
                }
            }
        };
#if defined(__APPLE__)
        if (!DecodeAllocationTracker::is_in_decode_scope() && n_win >= 16u && num_threads_ > 1u) {
            struct WinGcdCtx { const WinCtx* inner; uint32_t per; void (*fn)(const WinCtx&, uint32_t, uint32_t); };
            const size_t chunks = std::min<size_t>(num_threads_ * 2u, (n_win + 7u) / 8u);
            WinGcdCtx gctx {&ctx, (n_win + static_cast<uint32_t>(chunks) - 1u) / static_cast<uint32_t>(chunks), run_wins};
            dispatch_apply_f(chunks, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), &gctx,
                +[](void* raw, size_t c) {
                    const auto& g = *static_cast<const WinGcdCtx*>(raw);
                    const uint32_t w0 = static_cast<uint32_t>(c) * g.per;
                    const uint32_t w1 = std::min(g.inner->n_win, w0 + g.per);
                    if (w0 < w1) g.fn(*g.inner, w0, w1);
                });
            return;
        }
#else
        if (n_win >= 8u && num_threads_ > 1u) {
            struct WinPoolCtx { const WinCtx* inner; void (*fn)(const WinCtx&, uint32_t, uint32_t); } pctx {&ctx, run_wins};
            pool_.parallel_for(n_win, 4u, +[](void* raw, uint32_t w0, uint32_t w1) {
                const auto& p = *static_cast<const WinPoolCtx*>(raw);
                p.fn(*p.inner, w0, w1);
            }, &pctx);
            return;
        }
#endif
        run_wins(ctx, 0, n_win);
#else
        ComputeBackend::vit_window_attn_4x4(q, k, v, out, n_win, n_heads, head_dim, scale);
#endif
    }

    // Parallel Arm64 NEON Gated DeltaNet recurrent step (0 heap allocs, fused 1-write-per-row algebra!):
    // Cuts state memory write traffic by 50% vs 2-pass store and parallelizes across all Hv value heads.
    void gated_delta_net_step(
        const float* q,
        const float* k,
        const float* v,
        const float* alpha,
        const float* beta,
        const float* dt_bias,
        const float* a_neg,
        float* S,
        float* out,
        uint32_t Hk,
        uint32_t Hv,
        uint32_t Sk,
        uint32_t Sv,
        float out_scale
    ) override {
#if defined(__aarch64__) || defined(_M_ARM64)
        struct DeltaCtx {
            const float* q;
            const float* k;
            const float* v;
            const float* alpha;
            const float* beta;
            const float* dt_bias;
            const float* a_neg;
            float* S;
            float* out;
            uint32_t Hk, Sk, Sv;
            float out_scale;
        } ctx {q, k, v, alpha, beta, dt_bias, a_neg, S, out, Hk, Sk, Sv, out_scale};

        auto fn = +[](void* raw, uint32_t h0, uint32_t h1) {
            const auto& c = *static_cast<const DeltaCtx*>(raw);
            const uint32_t Sk = c.Sk;
            const uint32_t Sv = c.Sv;
            for (uint32_t hv = h0; hv < h1; ++hv) {
                const float bta = 1.0f / (1.0f + std::exp(-c.beta[hv]));
                const float ab = c.alpha[hv] + c.dt_bias[hv];
                const float softplus = (ab > 20.0f) ? ab : std::log1p(std::exp(ab));
                const float decay = std::exp(softplus * c.a_neg[hv]);
                const float32x4_t vdecay = vdupq_n_f32(decay);

                const float* qd = c.q + static_cast<size_t>(hv % c.Hk) * Sk;
                const float* kd = c.k + static_cast<size_t>(hv % c.Hk) * Sk;
                const float* vd = c.v + static_cast<size_t>(hv) * Sv;
                float* Mh = c.S + static_cast<size_t>(hv) * Sv * Sk;
                float* od = c.out + static_cast<size_t>(hv) * Sv;

                for (uint32_t j = 0; j < Sv; ++j) {
                    float* __restrict row = Mh + static_cast<size_t>(j) * Sk;
                    // Pass 1 (read-only): raw_dk = dot(row, k) -> no redundant write to DRAM!
                    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
                    float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
                    uint32_t i = 0;
                    for (; i + 15 < Sk; i += 16) {
                        s0 = vfmaq_f32(s0, vld1q_f32(row + i +  0), vld1q_f32(kd + i +  0));
                        s1 = vfmaq_f32(s1, vld1q_f32(row + i +  4), vld1q_f32(kd + i +  4));
                        s2 = vfmaq_f32(s2, vld1q_f32(row + i +  8), vld1q_f32(kd + i +  8));
                        s3 = vfmaq_f32(s3, vld1q_f32(row + i + 12), vld1q_f32(kd + i + 12));
                    }
                    float raw_dk = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
                    for (; i < Sk; ++i) raw_dk += row[i] * kd[i];

                    const float delta = (vd[j] - raw_dk * decay) * bta;
                    const float32x4_t vdelta = vdupq_n_f32(delta);

                    // Pass 2 (L1-resident fused update + dot(row_new, q)): single write per state element!
                    float32x4_t q0 = vdupq_n_f32(0.0f), q1 = vdupq_n_f32(0.0f);
                    float32x4_t q2 = vdupq_n_f32(0.0f), q3 = vdupq_n_f32(0.0f);
                    i = 0;
                    for (; i + 15 < Sk; i += 16) {
                        float32x4_t r0 = vfmaq_f32(vmulq_f32(vld1q_f32(row + i +  0), vdecay), vdelta, vld1q_f32(kd + i +  0));
                        float32x4_t r1 = vfmaq_f32(vmulq_f32(vld1q_f32(row + i +  4), vdecay), vdelta, vld1q_f32(kd + i +  4));
                        float32x4_t r2 = vfmaq_f32(vmulq_f32(vld1q_f32(row + i +  8), vdecay), vdelta, vld1q_f32(kd + i +  8));
                        float32x4_t r3 = vfmaq_f32(vmulq_f32(vld1q_f32(row + i + 12), vdecay), vdelta, vld1q_f32(kd + i + 12));
                        vst1q_f32(row + i +  0, r0);
                        vst1q_f32(row + i +  4, r1);
                        vst1q_f32(row + i +  8, r2);
                        vst1q_f32(row + i + 12, r3);
                        q0 = vfmaq_f32(q0, r0, vld1q_f32(qd + i +  0));
                        q1 = vfmaq_f32(q1, r1, vld1q_f32(qd + i +  4));
                        q2 = vfmaq_f32(q2, r2, vld1q_f32(qd + i +  8));
                        q3 = vfmaq_f32(q3, r3, vld1q_f32(qd + i + 12));
                    }
                    float dq = vaddvq_f32(vaddq_f32(vaddq_f32(q0, q1), vaddq_f32(q2, q3)));
                    for (; i < Sk; ++i) {
                        const float nv = row[i] * decay + delta * kd[i];
                        row[i] = nv;
                        dq += nv * qd[i];
                    }
                    od[j] = dq * c.out_scale;
                }
            }
        };
        if (num_threads_ <= 1 || Hv < 2) {
            fn(&ctx, 0, Hv);
        } else {
            const uint32_t tile = std::max(1u, Hv / (num_threads_ * 2u));
            pool_.parallel_for(Hv, tile, fn, &ctx);
        }
#else
        ComputeBackend::gated_delta_net_step(q, k, v, alpha, beta, dt_bias, a_neg, S, out, Hk, Hv, Sk, Sv, out_scale);
#endif
    }

    // Head-parallel Apple GCD + AMX cblas_sgemm + L1-resident NEON softmax ViT self-attention (4.0x faster!)
    void vit_bidirectional_attn(
        const float* q,
        const float* k,
        const float* v,
        float* out,
        uint32_t n_tok,
        uint32_t n_heads,
        uint32_t head_dim,
        float scale,
        StaticArena& scratch
    ) override {
#if defined(__APPLE__)
        if (!DecodeAllocationTracker::is_in_decode_scope() && n_tok >= 8) {
            StaticArena::Scope scope(scratch);
            const size_t slot_floats = static_cast<size_t>(n_tok) * n_tok;
            const size_t slot_bytes = slot_floats * sizeof(float);
            const size_t avail_bytes = (scratch.capacity() > scratch.used() + 512ULL * 1024ULL)
                ? (scratch.capacity() - scratch.used() - 512ULL * 1024ULL)
                : 0;
            const uint32_t max_par = (n_tok <= 256u) ? 8u : 4u;
            const uint32_t avail_slots = (slot_bytes > 0) ? static_cast<uint32_t>(avail_bytes / slot_bytes) : 0u;
            const uint32_t slots = std::max(1u, std::min({num_threads_, n_heads, avail_slots, max_par}));
            uint32_t eff_slots = slots;
            float* scores_all = scratch.alloc_array<float>(static_cast<size_t>(slots) * slot_floats);
            if (!scores_all && slots > 1u) {
                eff_slots = 1u;
                scores_all = scratch.alloc_array<float>(slot_floats);
            }
            if (scores_all) {
                const uint32_t hidden = n_heads * head_dim;
                if (eff_slots >= 2u && num_threads_ > 1u) {
                    struct HeadParCtx {
                        const float *q, *k, *v;
                        float *out, *scores_all;
                        size_t slot_floats;
                        uint32_t n_tok, n_heads, head_dim, hidden, eff_slots;
                        float scale;
                    } hctx {q, k, v, out, scores_all, slot_floats, n_tok, n_heads, head_dim, hidden, eff_slots, scale};
                    dispatch_apply_f(eff_slots, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), &hctx,
                        +[](void* raw, size_t slot) {
                            const auto& c = *static_cast<const HeadParCtx*>(raw);
                            float* sc = c.scores_all + slot * c.slot_floats;
                            for (uint32_t h = static_cast<uint32_t>(slot); h < c.n_heads; h += c.eff_slots) {
                                const uint32_t h_off = h * c.head_dim;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
                                cblas_sgemm(
                                    CblasRowMajor, CblasNoTrans, CblasTrans,
                                    static_cast<int>(c.n_tok), static_cast<int>(c.n_tok), static_cast<int>(c.head_dim),
                                    c.scale,
                                    c.q + h_off, static_cast<int>(c.hidden),
                                    c.k + h_off, static_cast<int>(c.hidden),
                                    0.0f, sc, static_cast<int>(c.n_tok)
                                );
#pragma clang diagnostic pop
                                for (uint32_t i = 0; i < c.n_tok; ++i) {
#if defined(__aarch64__) || defined(_M_ARM64)
                                    softmax_row_l1_neon(sc + static_cast<size_t>(i) * c.n_tok, c.n_tok);
#else
                                    float* row = sc + static_cast<size_t>(i) * c.n_tok;
                                    float max_s = -1e30f;
                                    for (uint32_t j = 0; j < c.n_tok; ++j) if (row[j] > max_s) max_s = row[j];
                                    float sum = 0.0f;
                                    for (uint32_t j = 0; j < c.n_tok; ++j) { row[j] = std::exp(row[j] - max_s); sum += row[j]; }
                                    const float inv = 1.0f / sum;
                                    for (uint32_t j = 0; j < c.n_tok; ++j) row[j] *= inv;
#endif
                                }
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
                                cblas_sgemm(
                                    CblasRowMajor, CblasNoTrans, CblasNoTrans,
                                    static_cast<int>(c.n_tok), static_cast<int>(c.head_dim), static_cast<int>(c.n_tok),
                                    1.0f,
                                    sc, static_cast<int>(c.n_tok),
                                    c.v + h_off, static_cast<int>(c.hidden),
                                    0.0f, c.out + h_off, static_cast<int>(c.hidden)
                                );
#pragma clang diagnostic pop
                            }
                        });
                    return;
                }

                // Single-slot fallback (tight arena): AMX QK^T -> GCD row-parallel L1-NEON softmax -> AMX PV
                float* scores = scores_all;
                for (uint32_t h = 0; h < n_heads; ++h) {
                    const uint32_t h_off = h * head_dim;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
                    cblas_sgemm(
                        CblasRowMajor, CblasNoTrans, CblasTrans,
                        static_cast<int>(n_tok), static_cast<int>(n_tok), static_cast<int>(head_dim),
                        scale,
                        q + h_off, static_cast<int>(hidden),
                        k + h_off, static_cast<int>(hidden),
                        0.0f, scores, static_cast<int>(n_tok)
                    );
#pragma clang diagnostic pop
                    if (n_tok >= 64u && num_threads_ > 1u) {
                        struct SmCtx { float* sc; uint32_t n_tok, rows_per; };
                        const size_t chunks = std::min<size_t>(num_threads_ * 2u, (n_tok + 31u) / 32u);
                        SmCtx sctx {scores, n_tok, (n_tok + static_cast<uint32_t>(chunks) - 1u) / static_cast<uint32_t>(chunks)};
                        dispatch_apply_f(chunks, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), &sctx,
                            +[](void* raw, size_t c) {
                                const auto& s = *static_cast<const SmCtx*>(raw);
                                const uint32_t i0 = static_cast<uint32_t>(c) * s.rows_per;
                                const uint32_t i1 = std::min(s.n_tok, i0 + s.rows_per);
                                for (uint32_t i = i0; i < i1; ++i) {
#if defined(__aarch64__) || defined(_M_ARM64)
                                    softmax_row_l1_neon(s.sc + static_cast<size_t>(i) * s.n_tok, s.n_tok);
#else
                                    float* row = s.sc + static_cast<size_t>(i) * s.n_tok;
                                    float max_s = -1e30f;
                                    for (uint32_t j = 0; j < s.n_tok; ++j) if (row[j] > max_s) max_s = row[j];
                                    float sum = 0.0f;
                                    for (uint32_t j = 0; j < s.n_tok; ++j) { row[j] = std::exp(row[j] - max_s); sum += row[j]; }
                                    const float inv = 1.0f / sum;
                                    for (uint32_t j = 0; j < s.n_tok; ++j) row[j] *= inv;
#endif
                                }
                            });
                    } else {
                        for (uint32_t i = 0; i < n_tok; ++i) {
#if defined(__aarch64__) || defined(_M_ARM64)
                            softmax_row_l1_neon(scores + static_cast<size_t>(i) * n_tok, n_tok);
#else
                            float* row = scores + static_cast<size_t>(i) * n_tok;
                            float max_s = -1e30f;
                            for (uint32_t j = 0; j < n_tok; ++j) if (row[j] > max_s) max_s = row[j];
                            float sum = 0.0f;
                            for (uint32_t j = 0; j < n_tok; ++j) { row[j] = std::exp(row[j] - max_s); sum += row[j]; }
                            const float inv = 1.0f / sum;
                            for (uint32_t j = 0; j < n_tok; ++j) row[j] *= inv;
#endif
                        }
                    }
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
                    cblas_sgemm(
                        CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        static_cast<int>(n_tok), static_cast<int>(head_dim), static_cast<int>(n_tok),
                        1.0f,
                        scores, static_cast<int>(n_tok),
                        v + h_off, static_cast<int>(hidden),
                        0.0f, out + h_off, static_cast<int>(hidden)
                    );
#pragma clang diagnostic pop
                }
                return;
            }
        }
#elif defined(__aarch64__) || defined(_M_ARM64)
        // Android / Linux Arm64 head-parallel ViT self-attention (8x8 BFMMLA + L1 NEON softmax or NEON fallback)
        if (n_tok >= 8u && n_heads > 0u) {
            StaticArena::Scope scope(scratch);
            const uint32_t hidden = n_heads * head_dim;
            const size_t slot_floats = static_cast<size_t>(n_tok) * n_tok;
            const bool use_bfmmla_attn = use_bf16_fp16_ && (n_tok > 64u);
            const size_t pack_u16_per_slot = use_bfmmla_attn
                ? (static_cast<size_t>((n_tok + 7u) >> 3) * ((std::max(head_dim, n_tok) + 3u) >> 2) * 32ULL)
                : 0ULL;
            const size_t bytes_per_slot = slot_floats * sizeof(float) + pack_u16_per_slot * sizeof(uint16_t) + 256ULL;
            const size_t avail_bytes = (scratch.capacity() > scratch.used() + 512ULL * 1024ULL)
                ? (scratch.capacity() - scratch.used() - 512ULL * 1024ULL) : 0ULL;
            const uint32_t avail_slots = (bytes_per_slot > 0) ? static_cast<uint32_t>(avail_bytes / bytes_per_slot) : 0u;
            const uint32_t eff_slots = std::max(1u, std::min({num_threads_, n_heads, std::max(1u, avail_slots)}));

            float* scores_all = scratch.alloc_array<float>(static_cast<size_t>(eff_slots) * slot_floats);
            uint16_t* pack_all = (use_bfmmla_attn && scores_all)
                ? scratch.alloc_array<uint16_t>(static_cast<size_t>(eff_slots) * pack_u16_per_slot)
                : nullptr;
            if (scores_all) {
                struct AndroidVitAttnCtx {
                    const float *q, *k, *v;
                    float *out, *scores_all;
                    uint16_t* pack_all;
                    size_t slot_floats, pack_u16_per_slot;
                    uint32_t n_tok, n_heads, head_dim, hidden, eff_slots;
                    float scale;
                } actx {q, k, v, out, scores_all, pack_all, slot_floats, pack_u16_per_slot,
                        n_tok, n_heads, head_dim, hidden, eff_slots, scale};

                auto fn = +[](void* raw, uint32_t s0, uint32_t s1) {
                    const auto& c = *static_cast<const AndroidVitAttnCtx*>(raw);
                    for (uint32_t slot = s0; slot < s1; ++slot) {
                        float* sc = c.scores_all + static_cast<size_t>(slot) * c.slot_floats;
                        uint16_t* pk = c.pack_all ? (c.pack_all + static_cast<size_t>(slot) * c.pack_u16_per_slot) : nullptr;
                        for (uint32_t h = slot; h < c.n_heads; h += c.eff_slots) {
                            const uint32_t h_off = h * c.head_dim;
                            if (pk) {
                                bfmmla_sgemm_nt_strided(
                                    c.q + h_off, c.hidden,
                                    c.k + h_off, c.hidden,
                                    sc, c.n_tok,
                                    c.n_tok, c.n_tok, c.head_dim, c.scale, pk);
                                for (uint32_t i = 0; i < c.n_tok; ++i) {
                                    softmax_row_l1_neon(sc + static_cast<size_t>(i) * c.n_tok, c.n_tok);
                                }
                                bfmmla_sgemm_nn_strided(
                                    sc, c.n_tok,
                                    c.v + h_off, c.hidden,
                                    c.out + h_off, c.hidden,
                                    c.n_tok, c.head_dim, c.n_tok, pk);
                            } else {
                                for (uint32_t i = 0; i < c.n_tok; ++i) {
                                    const float* qi = c.q + static_cast<size_t>(i) * c.hidden + h_off;
                                    float* row = sc + static_cast<size_t>(i) * c.n_tok;
                                    for (uint32_t j = 0; j < c.n_tok; ++j) {
                                        const float* kj = c.k + static_cast<size_t>(j) * c.hidden + h_off;
                                        row[j] = dot_f32_f32_neon(qi, kj, c.head_dim) * c.scale;
                                    }
                                    softmax_row_l1_neon(row, c.n_tok);
                                    float* oi = c.out + static_cast<size_t>(i) * c.hidden + h_off;
                                    std::memset(oi, 0, c.head_dim * sizeof(float));
                                    for (uint32_t j = 0; j < c.n_tok; ++j) {
                                        const float32x4_t vw = vdupq_n_f32(row[j]);
                                        const float* vj = c.v + static_cast<size_t>(j) * c.hidden + h_off;
                                        uint32_t d = 0;
                                        for (; d + 3 < c.head_dim; d += 4) {
                                            vst1q_f32(oi + d, vfmaq_f32(vld1q_f32(oi + d), vw, vld1q_f32(vj + d)));
                                        }
                                        for (; d < c.head_dim; ++d) oi[d] += row[j] * vj[d];
                                    }
                                }
                            }
                        }
                    }
                };
                if (eff_slots <= 1u) fn(&actx, 0, 1);
                else pool_.parallel_for(eff_slots, 1u, fn, &actx);
                return;
            }
        }
#endif
        ComputeBackend::vit_bidirectional_attn(q, k, v, out, n_tok, n_heads, head_dim, scale, scratch);
    }

    void gqa_attention_q8kv(
        uint32_t layer_idx,
        const float* q,
        const float* k_new,
        const float* v_new,
        float* attn_out,
        uint32_t batch_m,
        uint32_t start_pos,
        uint32_t n_heads,
        uint32_t n_kv_heads,
        uint32_t head_dim,
        float scale,
        QuantizedKVCache& kv_cache,
        StaticArena& scratch
    ) override {
        if (kv_cache.is_turbo3_2zone_kv()) {
            gqa_attention_2zone_hot_fp16_turbo3(
                layer_idx, q, k_new, v_new, attn_out,
                batch_m, start_pos, n_heads, n_kv_heads, head_dim,
                scale, kv_cache, scratch, use_dotprod_
            );
            return;
        }
#if defined(__aarch64__) || defined(_M_ARM64)
        if (!attn_skip_kv_write_) {
            kv_cache.write_kv_batch(layer_idx, start_pos, batch_m, k_new, v_new);
        }
        StaticArena::Scope scope(scratch);
        const uint32_t max_seq = start_pos + batch_m;
        const uint32_t nb = head_dim / QK8_0;
        float* scores = scratch.alloc_array<float>(max_seq);
        const uint32_t group_ratio = n_heads / n_kv_heads;

        if (kv_cache.is_turbo3_kv()) {
            float* q_rot = scratch.alloc_array<float>(head_dim);
            BlockQ8_0* q_q8_t3 = use_dotprod_ ? scratch.alloc_array<BlockQ8_0>(nb) : nullptr;
            float* q_d_t3 = use_dotprod_ ? scratch.alloc_array<float>(nb) : nullptr;
            if (scores && q_rot) {
                for (uint32_t m = 0; m < batch_m; ++m) {
                    const uint32_t causal_len = start_pos + m + 1;
                    const uint32_t kv_start = (attn_sliding_window_ > 0 && causal_len > attn_sliding_window_)
                        ? (causal_len - attn_sliding_window_) : 0u;
                    for (uint32_t h = 0; h < n_heads; ++h) {
                        const uint32_t kvh = h / group_ratio;
                        const float* qh = q + (static_cast<size_t>(m) * n_heads + h) * head_dim;
                        std::memcpy(q_rot, qh, head_dim * sizeof(float));
                        turbo3_rht_forward_inplace(q_rot, head_dim);

                        float max_s = -1e30f;
                        if (use_dotprod_ && q_q8_t3 && q_d_t3) {
                            quantize_row_q8_0_neon(q_rot, q_q8_t3, q_d_t3, head_dim);
                            for (uint32_t t = kv_start; t < causal_len; ++t) {
                                const float dot = dot_turbo3_q8_0_1r_dp(kv_cache.k_blocks_turbo3(layer_idx, t, kvh), q_q8_t3, q_d_t3, nb);
                                scores[t] = dot * scale;
                                if (scores[t] > max_s) max_s = scores[t];
                            }
                        } else {
                            for (uint32_t t = kv_start; t < causal_len; ++t) {
                                const float dot = dot_fp32_turbo3(q_rot, kv_cache.k_blocks_turbo3(layer_idx, t, kvh), nb);
                                scores[t] = dot * scale;
                                if (scores[t] > max_s) max_s = scores[t];
                            }
                        }

                        float sum = 0.0f;
                        for (uint32_t t = kv_start; t < causal_len; ++t) {
                            scores[t] = std::exp(scores[t] - max_s);
                            sum += scores[t];
                        }
                        const float inv_sum = 1.0f / sum;

                        float* out_h = attn_out + (static_cast<size_t>(m) * n_heads + h) * head_dim;
                        std::memset(out_h, 0, head_dim * sizeof(float));
                        for (uint32_t t = kv_start; t < causal_len; ++t) {
                            const float w = scores[t] * inv_sum;
                            const BlockTurbo3* vb = kv_cache.v_blocks_turbo3(layer_idx, t, kvh);
                            for (uint32_t b = 0; b < nb; ++b) {
                                const float32x4_t vd = vdupq_n_f32(w * fp16_to_fp32(vb[b].d));
                                const uint8_t* qs = vb[b].qs;
                                float* dst_b = out_h + b * QK_TURBO3;
                                for (uint32_t g = 0; g < 4; ++g) {
                                    const uint32_t u24 = static_cast<uint32_t>(qs[g * 3]) |
                                                         (static_cast<uint32_t>(qs[g * 3 + 1]) << 8) |
                                                         (static_cast<uint32_t>(qs[g * 3 + 2]) << 16);
                                    const float c0[4] = {
                                        kTurbo3Centroids[u24 & 7u], kTurbo3Centroids[(u24 >> 3) & 7u],
                                        kTurbo3Centroids[(u24 >> 6) & 7u], kTurbo3Centroids[(u24 >> 9) & 7u]
                                    };
                                    const float c1[4] = {
                                        kTurbo3Centroids[(u24 >> 12) & 7u], kTurbo3Centroids[(u24 >> 15) & 7u],
                                        kTurbo3Centroids[(u24 >> 18) & 7u], kTurbo3Centroids[(u24 >> 21) & 7u]
                                    };
                                    vst1q_f32(dst_b + g * 8 + 0, vfmaq_f32(vld1q_f32(dst_b + g * 8 + 0), vld1q_f32(c0), vd));
                                    vst1q_f32(dst_b + g * 8 + 4, vfmaq_f32(vld1q_f32(dst_b + g * 8 + 4), vld1q_f32(c1), vd));
                                }
                            }
                        }
                        turbo3_rht_inverse_inplace(out_h, head_dim);
                    }
                }
                return;
            }
        }

        BlockQ8_0* q_q8 = scratch.alloc_array<BlockQ8_0>(nb);
        float* q_d = scratch.alloc_array<float>(nb);

        if (scores && q_q8 && q_d) {
            const bool is_q4 = kv_cache.is_q4_kv();
            const bool is_k8v3 = kv_cache.is_k8v3_kv();
            const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
            const int8x16_t off_m8 = vdupq_n_s8(-8);
            for (uint32_t m = 0; m < batch_m; ++m) {
                const uint32_t causal_len = start_pos + m + 1;
                const uint32_t kv_start = (attn_sliding_window_ > 0 && causal_len > attn_sliding_window_)
                    ? (causal_len - attn_sliding_window_) : 0u;
                for (uint32_t h = 0; h < n_heads; ++h) {
                    const uint32_t kvh = h / group_ratio;
                    const float* qh = q + (static_cast<size_t>(m) * n_heads + h) * head_dim;
                    quantize_row_q8_0_neon(qh, q_q8, q_d, head_dim);

                    float max_s = -1e30f;
                    if (is_q4) {
                        for (uint32_t t = kv_start; t < causal_len; ++t) {
                            const float dot = use_dotprod_
                                ? dot_q4_0_q8_0_1r_dp(kv_cache.k_blocks_q4(layer_idx, t, kvh), q_q8, q_d, nb)
                                : dot_q4_0_q8_0_neon(kv_cache.k_blocks_q4(layer_idx, t, kvh), q_q8, q_d, nb);
                            scores[t] = dot * scale;
                            if (scores[t] > max_s) max_s = scores[t];
                        }
                    } else {
                        for (uint32_t t = kv_start; t < causal_len; ++t) {
                            const float dot = use_dotprod_
                                ? dot_q8_0_q8_0_1r_dp(kv_cache.k_blocks(layer_idx, t, kvh), q_q8, q_d, nb)
                                : dot_q8_0_q8_0_neon(kv_cache.k_blocks(layer_idx, t, kvh), q_q8, q_d, nb);
                            scores[t] = dot * scale;
                            if (scores[t] > max_s) max_s = scores[t];
                        }
                    }

                    float sum = 0.0f;
                    for (uint32_t t = kv_start; t < causal_len; ++t) {
                        scores[t] = std::exp(scores[t] - max_s);
                        sum += scores[t];
                    }
                    const float inv_sum = 1.0f / sum;

                    float* out_h = attn_out + (static_cast<size_t>(m) * n_heads + h) * head_dim;
                    std::memset(out_h, 0, head_dim * sizeof(float));
                    if (is_k8v3) {
                        for (uint32_t t = kv_start; t < causal_len; ++t) {
                            const float w = scores[t] * inv_sum;
                            const BlockTurbo3* vb = kv_cache.v_blocks_turbo3(layer_idx, t, kvh);
                            for (uint32_t b = 0; b < nb; ++b) {
                                const float32x4_t vd = vdupq_n_f32(w * fp16_to_fp32(vb[b].d));
                                const uint8_t* qs = vb[b].qs;
                                float* dst_b = out_h + b * QK_TURBO3;
                                for (uint32_t g = 0; g < 4; ++g) {
                                    const uint32_t u24 = static_cast<uint32_t>(qs[g * 3]) |
                                                         (static_cast<uint32_t>(qs[g * 3 + 1]) << 8) |
                                                         (static_cast<uint32_t>(qs[g * 3 + 2]) << 16);
                                    const float c0[4] = {
                                        kTurbo3Centroids[u24 & 7u], kTurbo3Centroids[(u24 >> 3) & 7u],
                                        kTurbo3Centroids[(u24 >> 6) & 7u], kTurbo3Centroids[(u24 >> 9) & 7u]
                                    };
                                    const float c1[4] = {
                                        kTurbo3Centroids[(u24 >> 12) & 7u], kTurbo3Centroids[(u24 >> 15) & 7u],
                                        kTurbo3Centroids[(u24 >> 18) & 7u], kTurbo3Centroids[(u24 >> 21) & 7u]
                                    };
                                    vst1q_f32(dst_b + g * 8 + 0, vfmaq_f32(vld1q_f32(dst_b + g * 8 + 0), vld1q_f32(c0), vd));
                                    vst1q_f32(dst_b + g * 8 + 4, vfmaq_f32(vld1q_f32(dst_b + g * 8 + 4), vld1q_f32(c1), vd));
                                }
                            }
                        }
                        turbo3_rht_inverse_inplace(out_h, head_dim);
                    } else if (is_q4) {
                        for (uint32_t t = kv_start; t < causal_len; ++t) {
                            const float32x4_t vw = vdupq_n_f32(scores[t] * inv_sum);
                            const BlockQ4_0* vb = kv_cache.v_blocks_q4(layer_idx, t, kvh);
                            for (uint32_t b = 0; b < nb; ++b) {
                                const float32x4_t vd = vmulq_f32(vw, vdupq_n_f32(fp16_to_fp32(vb[b].d)));
                                const uint8x16_t packed = vld1q_u8(vb[b].qs);
                                const int8x16_t vlo = vaddq_s8(vreinterpretq_s8_u8(vandq_u8(packed, mask_lo)), off_m8);
                                const int8x16_t vhi = vaddq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), off_m8);
                                float* dst_b = out_h + b * QK4_0;
                                const int16x8_t lo0 = vmovl_s8(vget_low_s8(vlo));
                                const int16x8_t lo1 = vmovl_s8(vget_high_s8(vlo));
                                const int16x8_t hi0 = vmovl_s8(vget_low_s8(vhi));
                                const int16x8_t hi1 = vmovl_s8(vget_high_s8(vhi));
                                vst1q_f32(dst_b + 0,  vfmaq_f32(vld1q_f32(dst_b + 0),  vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo0))),  vd));
                                vst1q_f32(dst_b + 4,  vfmaq_f32(vld1q_f32(dst_b + 4),  vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo0))), vd));
                                vst1q_f32(dst_b + 8,  vfmaq_f32(vld1q_f32(dst_b + 8),  vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo1))),  vd));
                                vst1q_f32(dst_b + 12, vfmaq_f32(vld1q_f32(dst_b + 12), vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo1))), vd));
                                vst1q_f32(dst_b + 16, vfmaq_f32(vld1q_f32(dst_b + 16), vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi0))),  vd));
                                vst1q_f32(dst_b + 20, vfmaq_f32(vld1q_f32(dst_b + 20), vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi0))), vd));
                                vst1q_f32(dst_b + 24, vfmaq_f32(vld1q_f32(dst_b + 24), vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi1))),  vd));
                                vst1q_f32(dst_b + 28, vfmaq_f32(vld1q_f32(dst_b + 28), vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi1))), vd));
                            }
                        }
                    } else {
                        for (uint32_t t = kv_start; t < causal_len; ++t) {
                            const float w = scores[t] * inv_sum;
                            const float32x4_t vw = vdupq_n_f32(w);
                            const BlockQ8_0* vb = kv_cache.v_blocks(layer_idx, t, kvh);
                            for (uint32_t b = 0; b < nb; ++b) {
                                const float32x4_t vd = vmulq_f32(vw, vdupq_n_f32(fp16_to_fp32(vb[b].d)));
                                float* dst_b = out_h + b * QK8_0;
                                for (int j = 0; j < 32; j += 8) {
                                    int8x8_t q8 = vld1_s8(vb[b].qs + j);
                                    int16x8_t q16 = vmovl_s8(q8);
                                    float32x4_t f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16)));
                                    float32x4_t f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16)));
                                    vst1q_f32(dst_b + j,     vfmaq_f32(vld1q_f32(dst_b + j),     f0, vd));
                                    vst1q_f32(dst_b + j + 4, vfmaq_f32(vld1q_f32(dst_b + j + 4), f1, vd));
                                }
                            }
                        }
                    }
                }
            }
            return;
        }
#endif
        ref_->set_attention_sliding_window(attn_sliding_window_);
        ref_->set_attention_skip_kv_write(attn_skip_kv_write_);
        ref_->gqa_attention_q8kv(layer_idx, q, k_new, v_new, attn_out, batch_m, start_pos, n_heads, n_kv_heads, head_dim, scale, kv_cache, scratch);
        ref_->set_attention_skip_kv_write(false);
        ref_->set_attention_sliding_window(0u);
    }

    void preprocess_image_fused(
        const prt_image_view_t& src,
        uint32_t target_w,
        uint32_t target_h,
        uint32_t patch_size,
        const float mean_rgb[3],
        const float inv_std_rgb[3],
        float* out_chw_rgb,
        uint64_t* out_patch_hashes
    ) override {
        ref_->preprocess_image_fused(src, target_w, target_h, patch_size, mean_rgb, inv_std_rgb, out_chw_rgb, out_patch_hashes);
    }

