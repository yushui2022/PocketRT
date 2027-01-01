#include "../../core/include/pocket_rt.h"
#include "../../core/internal/backend_iface.hpp"
#include "../../core/internal/quant_types.hpp"
#include "../../core/runtime/gguf_loader.hpp"
#include "../../core/runtime/memory_budget.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <string>
#include <vector>
#include <unistd.h>
#include <sys/mman.h>

using namespace pocketrt;
using Clock = std::chrono::steady_clock;

static double ms_between(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

int main() {
    prt_capabilities_t caps {};
    prt_probe_capabilities(&caps);

    std::printf("=== PocketRT v%s Hardware Roofline & Jump-Ahead Benchmark ===\n", prt_version_string());
    std::printf("Device       : %s (%u logical cores, %.1f GB RAM)\n",
                caps.device_name, caps.cpu_logical_cores,
                caps.total_physical_ram_bytes / (1024.0 * 1024.0 * 1024.0));
    std::printf("Capabilities : NEON=%d DotProd=%d I8MM=%d Metal=%d CoreML_ANE=%d Vulkan=%d\n\n",
                caps.has_arm_neon, caps.has_arm_dotprod, caps.has_arm_i8mm,
                caps.has_apple_metal, caps.has_apple_coreml_ane, caps.has_vulkan_compute);

    // 1. 1B-Scale FFN Matrix-Vector Bandwidth Roofline ([4096 x 2048] = 8.38M params)
    const uint32_t out_dim = 4096;
    const uint32_t in_dim  = 2048;
    const size_t n_elems   = static_cast<size_t>(out_dim) * in_dim;
    const size_t q4_bytes  = tensor_row_bytes(TensorType::Q4_0, n_elems);

    // Page-aligned mmap buffer for zero-copy Metal Unified Memory
    void* raw_q4 = ::mmap(nullptr, q4_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    auto* w_q4 = static_cast<BlockQ4_0*>(raw_q4);
    std::vector<float> tmp_row(in_dim);
    for (uint32_t i = 0; i < in_dim; ++i) tmp_row[i] = std::sin(i * 0.03f) * 0.2f;
    for (uint32_t r = 0; r < out_dim; ++r) {
        quantize_row_q4_0(tmp_row.data(), w_q4 + static_cast<size_t>(r) * (in_dim / QK4_0), in_dim);
    }

    std::vector<float> x(in_dim, 0.15f), y(out_dim, 0.0f);
    StaticArena arena;
    arena.init(16 * 1024 * 1024);

    auto ref_b   = create_cpu_ref_backend();
    auto neon_b  = create_kleidiai_cpu_backend(caps.cpu_logical_cores / 2);
#if defined(__APPLE__)
    auto gpu_b   = create_metal_backend(nullptr); // standalone GPU mode for direct shader roofline
#else
    auto gpu_b   = create_vulkan_backend(nullptr);
#endif
    if (gpu_b) gpu_b->register_mmap_weights(raw_q4, q4_bytes);

    auto bench_gemv = [&](ComputeBackend& b, int warmup, int iters) {
        for (int i = 0; i < warmup; ++i) b.matvec(TensorType::Q4_0, raw_q4, x.data(), y.data(), out_dim, in_dim, arena);
        auto t0 = Clock::now();
        for (int i = 0; i < iters; ++i) b.matvec(TensorType::Q4_0, raw_q4, x.data(), y.data(), out_dim, in_dim, arena);
        auto t1 = Clock::now();
        double avg_ms = ms_between(t0, t1) / iters;
        double gbps = (static_cast<double>(q4_bytes) / (1024.0 * 1024.0 * 1024.0)) / (avg_ms / 1000.0);
        std::printf("  %-38s : %7.3f ms/op | %7.2f GB/s effective weight BW\n", b.name(), avg_ms, gbps);
    };

    std::printf("[Bench 1] Q4_0 1B-FFN GEMV [4096 x 2048] (%.2f MB weights):\n", q4_bytes / (1024.0 * 1024.0));
    bench_gemv(*ref_b,  3, 15);
    bench_gemv(*neon_b, 10, 60);
    if (gpu_b) {
        bench_gemv(*gpu_b, 10, 60);
        double pure_gpu_ms = 0.0;
        double pipe_wall_ms = gpu_b->benchmark_pipelined_q4_0_gemv(
            raw_q4, x.data(), y.data(), out_dim, in_dim, 16, 10, arena, &pure_gpu_ms);
        double pipe_gbps = (static_cast<double>(q4_bytes) / (1024.0 * 1024.0 * 1024.0)) / (std::max(1e-6, pure_gpu_ms) / 1000.0);
        std::printf("  %-38s : %7.3f ms/op wall | %7.3f ms/op GPU HW | %7.2f GB/s HW BW\n",
                    "GPU 16-op Pipelined CmdBuf", pipe_wall_ms, pure_gpu_ms, pipe_gbps);
    }
    ::munmap(raw_q4, q4_bytes);

    // 1b. Q8_0, Q4_K, RMSNorm & GQA-Q8KV kernel benchmarks (SG vs baseline A/B via POCKETRT_DISABLE_VK_SG)
    if (gpu_b) {
        const size_t q8_bytes = tensor_row_bytes(TensorType::Q8_0, n_elems);
        const size_t qk_bytes = tensor_row_bytes(TensorType::Q4_K, n_elems);
        std::vector<BlockQ8_0> w_q8(n_elems / QK8_0);
        std::vector<BlockQ4_K> w_qk(n_elems / QK_K);
        for (uint32_t r = 0; r < out_dim; ++r) {
            quantize_row_q8_0(tmp_row.data(), w_q8.data() + static_cast<size_t>(r) * (in_dim / QK8_0), in_dim);
            quantize_row_q4_K(tmp_row.data(), w_qk.data() + static_cast<size_t>(r) * (in_dim / QK_K), in_dim);
        }
        auto bench_typed = [&](const char* label, TensorType t, const void* wp, size_t wb, int warm, int iters) {
            for (int i = 0; i < warm; ++i) gpu_b->matvec(t, wp, x.data(), y.data(), out_dim, in_dim, arena);
            auto t0 = Clock::now();
            for (int i = 0; i < iters; ++i) gpu_b->matvec(t, wp, x.data(), y.data(), out_dim, in_dim, arena);
            double ms = ms_between(t0, Clock::now()) / iters;
            double gbps = (static_cast<double>(wb) / (1024.0 * 1024.0 * 1024.0)) / (ms / 1000.0);
            std::printf("  %-38s : %7.3f ms/op | %7.2f GB/s effective BW\n", label, ms, gbps);
        };
        std::printf("\n[Bench 1b] Q8_0 / Q4_K [4096 x 2048], Prefill M=8, RMSNorm & GQA-Q8KV (GPU standalone):\n");
        bench_typed("Q8_0 GEMV (8.70 MB)", TensorType::Q8_0, w_q8.data(), q8_bytes, 5, 25);
        bench_typed("Q4_K GEMV (4.61 MB)", TensorType::Q4_K, w_qk.data(), qk_bytes, 5, 25);

        std::vector<float> x8(8u * in_dim, 0.15f), y8(8u * out_dim, 0.0f);
        auto bench_m8 = [&](const char* label, TensorType t, const void* wp, int warm, int iters) {
            for (int i = 0; i < warm; ++i) gpu_b->matmul(t, wp, x8.data(), y8.data(), 8u, out_dim, in_dim, arena);
            auto t0 = Clock::now();
            for (int i = 0; i < iters; ++i) gpu_b->matmul(t, wp, x8.data(), y8.data(), 8u, out_dim, in_dim, arena);
            double ms = ms_between(t0, Clock::now()) / iters;
            double gflops = (2.0 * 8.0 * out_dim * in_dim) / (ms * 1e6);
            std::printf("  %-38s : %7.3f ms/op | %7.1f GFLOP/s\n", label, ms, gflops);
        };
        bench_m8("Q8_0 GEMM [M=8, 4096x2048]", TensorType::Q8_0, w_q8.data(), 3, 15);
        bench_m8("Q4_K GEMM [M=8, 4096x2048]", TensorType::Q4_K, w_qk.data(), 3, 15);

        const uint32_t rm_m = 64, rm_d = 2048;
        std::vector<float> rx(rm_m * rm_d, 0.25f), rw(rm_d, 1.0f), ry(rm_m * rm_d, 0.0f);
        for (int i = 0; i < 5; ++i) gpu_b->rmsnorm(rx.data(), rw.data(), ry.data(), rm_m, rm_d, 1e-5f);
        auto tr0 = Clock::now();
        for (int i = 0; i < 30; ++i) gpu_b->rmsnorm(rx.data(), rw.data(), ry.data(), rm_m, rm_d, 1e-5f);
        double rm_ms = ms_between(tr0, Clock::now()) / 30.0;
        std::printf("  %-38s : %7.3f ms/op\n", "RMSNorm [64 x 2048]", rm_ms);

        QuantizedKVCache kv;
        const uint32_t ctx = 256, nh = 16, nkvh = 4, hd = 128;
        kv.init(1, ctx + 4, nkvh, hd);
        std::vector<float> kf(ctx * nkvh * hd, 0.1f), vf(ctx * nkvh * hd, 0.2f);
        kv.write_kv_batch(0, 0, ctx, kf.data(), vf.data());
        std::vector<float> q1(nh * hd, 0.15f), kn(nkvh * hd, 0.1f), vn(nkvh * hd, 0.2f), ao(nh * hd, 0.0f);
        const float sc = 1.0f / std::sqrt(static_cast<float>(hd));
        for (int i = 0; i < 3; ++i) gpu_b->gqa_attention_q8kv(0, q1.data(), kn.data(), vn.data(), ao.data(), 1, ctx - 1, nh, nkvh, hd, sc, kv, arena);
        auto tg0 = Clock::now();
        for (int i = 0; i < 20; ++i) gpu_b->gqa_attention_q8kv(0, q1.data(), kn.data(), vn.data(), ao.data(), 1, ctx - 1, nh, nkvh, hd, sc, kv, arena);
        double gqa_ms = ms_between(tg0, Clock::now()) / 20.0;
        std::printf("  %-38s : %7.3f ms/op\n", "GQA-Q8KV [M=1, ctx=256, 16h/4kv, d=128]", gqa_ms);
    }

    // 2. Fused 1080p NV12 -> 448x448 ViT Preprocess Benchmark
    if (gpu_b) {
        const uint32_t sw = 1920, sh = 1080, dw = 448, dh = 448;
        std::vector<uint8_t> yp(sw * sh, 128), uvp(sw * (sh / 2), 128);
        std::vector<float> out_chw(3 * dw * dh);
        std::vector<uint64_t> hashes((dw / 14) * (dh / 14));
        const float mean[3] = {0.5f, 0.5f, 0.5f}, istd[3] = {2.0f, 2.0f, 2.0f};
        prt_image_view_t v {PRT_PIXEL_NV12, sw, sh, sw, yp.data(), uvp.data(), sw, nullptr};

        for (int i = 0; i < 5; ++i) gpu_b->preprocess_image_fused(v, dw, dh, 14, mean, istd, out_chw.data(), hashes.data());
        auto t0 = Clock::now();
        constexpr int kImgIters = 20;
        for (int i = 0; i < kImgIters; ++i) gpu_b->preprocess_image_fused(v, dw, dh, 14, mean, istd, out_chw.data(), hashes.data());
        double avg_img_ms = ms_between(t0, Clock::now()) / kImgIters;
        std::printf("\n[Bench 2] 1080p NV12 -> 448x448 Fused GPU Preprocess + 1024 Patch Hashes: %.3f ms/frame\n", avg_img_ms);
    }

    // 3. Jump-Ahead Compressed FSM vs Standard Token-by-Token Constrained Decoding
#if defined(__ANDROID__)
    const std::string bench_gguf = std::getenv("PRT_TMP_DIR")
        ? (std::string(std::getenv("PRT_TMP_DIR")) + "/pocketrt_bench_llm.gguf")
        : "/data/local/tmp/pocketrt_bench_llm.gguf";
#else
    const std::string bench_gguf = "/tmp/pocketrt_bench_llm.gguf";
#endif
    {
        GGUFBuilder gb;
        gb.add_string("general.architecture", "minicpmv");
        gb.add_string("tokenizer.ggml.model", "spm");
        std::vector<std::string> vocab = {"<pad>", "<bos>", "<eos>"};
        for (int c = 0; c < 256; ++c) {
            if (c >= 32 && c < 127) vocab.emplace_back(1, static_cast<char>(c));
            else { char buf[8]; std::snprintf(buf, sizeof(buf), "<0x%02X>", c); vocab.emplace_back(buf); }
        }
        while (vocab.size() < 512) vocab.push_back("tok" + std::to_string(vocab.size()));
        gb.add_string_array("tokenizer.ggml.tokens", vocab);

        const uint32_t H = 512, FFN = 1536, L = 6;
        gb.add_u32("minicpmv.embedding_length", H);
        gb.add_u32("minicpmv.block_count", L);
        gb.add_u32("minicpmv.feed_forward_length", FFN);
        gb.add_u32("minicpmv.attention.head_count", 8);
        gb.add_u32("minicpmv.attention.head_count_kv", 2);
        gb.add_u32("minicpmv.attention.key_length", 64);

        auto add_q4 = [&](const std::string& name, uint32_t od, uint32_t id, float sc) {
            std::vector<float> f(static_cast<size_t>(od) * id);
            for (size_t i = 0; i < f.size(); ++i) f[i] = std::sin(i * 0.09f) * sc;
            std::vector<BlockQ4_0> q(static_cast<size_t>(od) * (id / QK4_0));
            for (uint32_t r = 0; r < od; ++r) quantize_row_q4_0(f.data() + static_cast<size_t>(r) * id, q.data() + static_cast<size_t>(r) * (id / QK4_0), id);
            gb.add_tensor(name, TensorType::Q4_0, {id, od}, q.data(), q.size() * sizeof(BlockQ4_0));
        };
        std::vector<float> ones(H, 1.0f);
        add_q4("token_embd.weight", static_cast<uint32_t>(vocab.size()), H, 0.05f);
        gb.add_tensor("output_norm.weight", TensorType::F32, {H}, ones.data(), H * sizeof(float));

        std::vector<float> out_f(vocab.size() * H, 0.01f);
        for (uint32_t d = 0; d < H; ++d) {
            out_f[(3 + '9') * H + d] = 0.25f;
            out_f[(3 + '"') * H + d] = 0.27f;
            out_f[(3 + ',') * H + d] = 0.28f;
            out_f[(3 + '}') * H + d] = 0.28f;
        }
        gb.add_tensor("output.weight", TensorType::F32, {H, vocab.size()}, out_f.data(), out_f.size() * sizeof(float));

        for (uint32_t l = 0; l < L; ++l) {
            std::string p = "blk." + std::to_string(l) + ".";
            gb.add_tensor(p + "attn_norm.weight", TensorType::F32, {H}, ones.data(), H * sizeof(float));
            add_q4(p + "attn_q.weight", H, H, 0.04f);
            add_q4(p + "attn_k.weight", 128, H, 0.04f);
            add_q4(p + "attn_v.weight", 128, H, 0.04f);
            add_q4(p + "attn_output.weight", H, H, 0.04f);
            gb.add_tensor(p + "ffn_norm.weight", TensorType::F32, {H}, ones.data(), H * sizeof(float));
            add_q4(p + "ffn_gate.weight", FFN, H, 0.04f);
            add_q4(p + "ffn_up.weight", FFN, H, 0.04f);
            add_q4(p + "ffn_down.weight", H, FFN, 0.04f);
        }
        gb.write_to_file(bench_gguf, 16384);
    }

    auto run_fsm_bench = [&](prt_backend_type_t btype, const char* label) {
        prt_engine_config_t ecfg = prt_default_engine_config();
        ecfg.backend = btype;
        ecfg.memory_tier = PRT_MEM_TIER_4GB_STRICT;
        prt_engine_t* eng = nullptr;
        prt_engine_create(bench_gguf.c_str(), &ecfg, &eng);
        prt_session_t* sess = nullptr;
        prt_session_create(eng, &sess);

        const char* invoice_schema = R"({
            "type": "object",
            "properties": {
                "merchant_title": {"type": "string", "maxLength": 16},
                "invoice_number": {"type": "integer"},
                "subtotal_amount": {"type": "number"},
                "tax_amount": {"type": "number"},
                "currency_code": {"enum": ["CNY", "USD"]},
                "reimbursable": {"type": "boolean"}
            }
        })";

        char out_buf[2048];
        prt_perf_metrics_t m_std{}, m_jump{};
        prt_generation_options_t o_std = prt_default_generation_options();
        o_std.json_schema = invoice_schema;
        o_std.enable_jump_ahead_fsm = false;

        prt_generation_options_t o_jump = prt_default_generation_options();
        o_jump.json_schema = invoice_schema;
        o_jump.enable_jump_ahead_fsm = true;

        prt_session_generate(sess, "Extract invoice:", nullptr, &o_jump, nullptr, nullptr, out_buf, sizeof(out_buf), nullptr, &m_jump);

        constexpr int kRuns = 10;
        double std_ms = 0.0, jump_ms = 0.0;
        for (int i = 0; i < kRuns; ++i) {
            auto t0 = Clock::now();
            prt_session_generate(sess, "Extract invoice:", nullptr, &o_std, nullptr, nullptr, out_buf, sizeof(out_buf), nullptr, &m_std);
            std_ms += ms_between(t0, Clock::now());

            auto t1 = Clock::now();
            prt_session_generate(sess, "Extract invoice:", nullptr, &o_jump, nullptr, nullptr, out_buf, sizeof(out_buf), nullptr, &m_jump);
            jump_ms += ms_between(t1, Clock::now());
        }
        std_ms /= kRuns;
        jump_ms /= kRuns;

        std::printf("\n[Bench 3 - %s] Structured JSON Extraction Ablation (6-Field Invoice Schema):\n", label);
        std::printf("  Standard Token-by-Token FSM : %6.2f ms | %2u forward steps | %7.1f effective tok/s\n",
                    std_ms, m_std.model_forward_steps, m_std.generated_tokens_total / (std_ms / 1000.0));
        std::printf("  PocketRT Jump-Ahead FSM     : %6.2f ms | %2u forward steps | %7.1f effective tok/s (%.2fx end-to-end speedup!)\n",
                    jump_ms, m_jump.model_forward_steps, m_jump.generated_tokens_total / (jump_ms / 1000.0),
                    std_ms / std::max(0.01, jump_ms));

        prt_session_destroy(sess);
        prt_engine_destroy(eng);
    };

#if defined(__APPLE__)
    run_fsm_bench(PRT_BACKEND_METAL, "Metal");
#else
    run_fsm_bench(PRT_BACKEND_KLEIDIAI_CPU, "Arm64-DotProd-NEON");
    if (caps.has_vulkan_compute) {
        run_fsm_bench(PRT_BACKEND_VULKAN, "Vulkan-LayerFused-1CmdBuf");
    }
#endif

    // 4. 4K-Context KV Cache Roofline (Route 1 + 4: Q8_0 vs Q4_0 vs Turbo3 Hadamard LSQ-3.5b)
    {
        const uint32_t layers = 6, ctx = 4096, n_heads = 8, n_kv = 2, hd = 128;
        std::vector<float> k_seq(size_t(ctx - 1u) * n_kv * hd);
        std::vector<float> v_seq(size_t(ctx - 1u) * n_kv * hd);
        for (size_t i = 0; i < k_seq.size(); ++i) {
            k_seq[i] = std::sin(float(i) * 0.13f) * 0.6f;
            v_seq[i] = std::cos(float(i) * 0.11f) * 0.5f;
        }
        // Realistic attention channel outliers on every token
        for (uint32_t t = 0; t < ctx - 1u; ++t) {
            for (uint32_t kh = 0; kh < n_kv; ++kh) {
                k_seq[(size_t(t) * n_kv + kh) * hd + 3]  = (t & 1u) ? 20.0f : -20.0f;
                k_seq[(size_t(t) * n_kv + kh) * hd + 67] = 16.0f;
            }
        }
        std::vector<float> q_step(n_heads * hd, 0.25f), k_step(n_kv * hd, 0.15f), v_step(n_kv * hd, -0.1f);
        std::vector<float> a_out(n_heads * hd, 0.0f);
        const float attn_scale = 1.0f / std::sqrt(float(hd));

        std::printf("\n[Bench 4] 4K-Context KV Cache Roofline (6 Attn Layers, 2 KV Heads, hd=128, Arm64 NEON):\n");
        struct KvBenchMode { prt_kv_quant_t q; const char* name; };
        const KvBenchMode modes[] = {
            {PRT_KV_QUANT_Q8_0,   "Q8_0   (8.50 bpe)"},
            {PRT_KV_QUANT_K8V3,   "K8V3   (6.00 bpe, K=Q8 V=T3)"},
            {PRT_KV_QUANT_Q4_0,   "Q4_0   (4.50 bpe)"},
            {PRT_KV_QUANT_TURBO3, "Turbo3 (3.50 bpe, RHT+LSQ)"}
        };
        double q8_mb = 1.0;
        for (const auto& bm : modes) {
            QuantizedKVCache kv;
            kv.init(layers, ctx, n_kv, hd, bm.q);
            kv.write_kv_batch(0, 0, ctx - 1u, k_seq.data(), v_seq.data());
            kv.advance_seq_len(ctx - 1u);
            const double mb = double(kv.reserved_bytes()) / (1024.0 * 1024.0);
            if (bm.q == PRT_KV_QUANT_Q8_0) q8_mb = mb;
            for (int i = 0; i < 3; ++i) {
                neon_b->gqa_attention_q8kv(0, q_step.data(), k_step.data(), v_step.data(),
                                           a_out.data(), 1, ctx - 1u, n_heads, n_kv, hd, attn_scale, kv, arena);
            }
            constexpr int kIters = 15;
            auto t0 = Clock::now();
            for (int i = 0; i < kIters; ++i) {
                neon_b->gqa_attention_q8kv(0, q_step.data(), k_step.data(), v_step.data(),
                                           a_out.data(), 1, ctx - 1u, n_heads, n_kv, hd, attn_scale, kv, arena);
            }
            const double ms = ms_between(t0, Clock::now()) / kIters;
            std::printf("  %-28s : %5.2f MB/4K | %5.1f MB/128K (%4.1f%%) | %6.3f ms/layer decode attn\n",
                        bm.name, mb, mb * 32.0, (mb / q8_mb) * 100.0, ms);
        }
    }

    // 5. Route 3: Auto-LCP Prefix Cache & .kvsnap Instant Resume Benchmark
    {
        prt_engine_config_t ecfg = prt_default_engine_config();
#if defined(__APPLE__)
        ecfg.backend = PRT_BACKEND_METAL;
#else
        ecfg.backend = PRT_BACKEND_KLEIDIAI_CPU;
#endif
        ecfg.memory_tier = PRT_MEM_TIER_4GB_STRICT;
        ecfg.kv_quant = PRT_KV_QUANT_TURBO3;
        ecfg.max_context_tokens = 2048;
        prt_engine_t* eng = nullptr;
        prt_session_t* sess = nullptr;
        if (prt_engine_create(bench_gguf.c_str(), &ecfg, &eng) == PRT_OK &&
            prt_session_create(eng, &sess) == PRT_OK) {
            std::string long_sys = "<|im_start|>system\n";
            for (int i = 0; i < 20; ++i) long_sys += "PocketRT on-device runtime contract rule block. ";
            long_sys += "<|im_end|>\n";
            const std::string p1 = long_sys + "<|im_start|>user\nQuestion one.<|im_end|>\n<|im_start|>assistant\n";
            const std::string p2 = long_sys + "<|im_start|>user\nQuestion two.<|im_end|>\n<|im_start|>assistant\n";

            prt_generation_options_t o = prt_default_generation_options();
            o.max_new_tokens = 1;
            o.temperature = 0.0f;
            o.enable_speculative_decode = false;
            char ob[256];
            prt_perf_metrics_t m_cold {}, m_lcp {};
            // Warmup + measure cold vs Auto-LCP hit
            prt_session_generate(sess, p1.c_str(), nullptr, &o, nullptr, nullptr, ob, sizeof(ob), nullptr, &m_cold);
            prt_session_reset(sess, false);
            prt_session_generate(sess, p1.c_str(), nullptr, &o, nullptr, nullptr, ob, sizeof(ob), nullptr, &m_cold);
            prt_session_generate(sess, p2.c_str(), nullptr, &o, nullptr, nullptr, ob, sizeof(ob), nullptr, &m_lcp);

            const std::string snap_p = bench_gguf + ".kvsnap";
            auto ts0 = Clock::now();
            prt_session_save_kv_snapshot(sess, snap_p.c_str());
            const double save_ms = ms_between(ts0, Clock::now());
            prt_session_reset(sess, false);
            auto tl0 = Clock::now();
            prt_session_load_kv_snapshot(sess, snap_p.c_str());
            const double load_ms = ms_between(tl0, Clock::now());
            ::unlink(snap_p.c_str());

            std::printf("\n[Bench 5] Route 3 Auto-LCP Prefix Reuse + .kvsnap (Turbo3, %u-tok prompt):\n", m_cold.prompt_tokens);
            std::printf("  Cold Prefill        : %6.2f ms (%u tok)\n", m_cold.prefill_ms, m_cold.prompt_tokens);
            std::printf("  Auto-LCP Prefix Hit : %6.2f ms (%u delta tok, %.2fx prefill speedup!)\n",
                        m_lcp.prefill_ms, m_lcp.prompt_tokens, m_cold.prefill_ms / std::max(0.01, m_lcp.prefill_ms));
            std::printf("  .kvsnap Disk I/O    : save %.2f ms | restore %.2f ms\n", save_ms, load_ms);
            prt_session_destroy(sess);
            prt_engine_destroy(eng);
        }
    }

    ::unlink(bench_gguf.c_str());
    return 0;
}
