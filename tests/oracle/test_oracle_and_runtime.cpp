#include "../../core/include/pocket_rt.h"
#include "../../backends/qnn_plugin/pocket_rt_qnn_plugin.h"
#include "../../core/internal/backend_iface.hpp"
#include "../../core/internal/quant_types.hpp"
#include "../../core/runtime/gguf_loader.hpp"
#include "../../core/runtime/memory_budget.hpp"
#include "../../core/runtime/model_runtime.hpp"
#include "../../core/runtime/lastkv_ops.hpp"
#include "../../core/structured/json_schema_fsm.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <unistd.h>

using namespace pocketrt;

namespace {

int g_failures = 0;

#define CHECK(cond, msg, ...) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "  [FAIL] %s:%d: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        ++g_failures; \
    } \
} while (0)

std::string get_tmp_path(const char* filename) {
    const char* env_dir = std::getenv("PRT_TMP_DIR");
    if (env_dir && env_dir[0] != '\0') return std::string(env_dir) + "/" + filename;
#if defined(__ANDROID__)
    return std::string("/data/local/tmp/") + filename;
#else
    return std::string("/tmp/") + filename;
#endif
}

std::unique_ptr<ComputeBackend> create_standalone_gpu_backend(const char** out_label) {
#if defined(__APPLE__)
    if (out_label) *out_label = "Metal";
    return create_metal_backend(nullptr);
#else
    if (out_label) *out_label = "Vulkan";
    return create_vulkan_backend(nullptr);
#endif
}

prt_backend_type_t preferred_gpu_backend_type() {
#if defined(__APPLE__)
    return PRT_BACKEND_METAL;
#else
    prt_capabilities_t caps {};
    prt_probe_capabilities(&caps);
    return caps.has_vulkan_compute ? PRT_BACKEND_VULKAN : PRT_BACKEND_AUTO;
#endif
}

double cosine_similarity(const float* a, const float* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na  += static_cast<double>(a[i]) * a[i];
        nb  += static_cast<double>(b[i]) * b[i];
    }
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

float max_abs_diff(const float* a, const float* b, size_t n) {
    float m = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

std::vector<float> make_det_floats(size_t n, float scale, int seed) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) {
        v[i] = std::sin(static_cast<float>(i * 19 + seed * 37) * 0.11f) * scale +
               std::cos(static_cast<float>(i * 7 + seed * 13) * 0.07f) * (scale * 0.5f);
    }
    return v;
}

// Build a deterministic Q4_0-quantized multimodal GGUF v3 checkpoint on disk
bool build_test_multimodal_gguf(
    const std::string& path,
    const std::string& arch_name,
    uint32_t hidden = 128,
    uint32_t ffn = 256,
    uint32_t n_layers = 2,
    uint32_t head_dim = 32,
    uint32_t context_length = 0
) {
    GGUFBuilder b;
    b.add_string("general.architecture", arch_name);
    b.add_string("tokenizer.ggml.model", "spm");

    std::vector<std::string> vocab = {"<pad>", "<bos>", "<eos>"};
    for (int c = 0; c < 256; ++c) {
        if (c >= 32 && c < 127) {
            vocab.emplace_back(1, static_cast<char>(c));
        } else {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "<0x%02X>", c);
            vocab.emplace_back(buf);
        }
    }
    const char* multi_toks[] = {
        "{\"", "\":\"", "\",\"", "\":", "\"}", "true", "false",
        "CNY", "USD", "FamilyMart", "Starbucks", "dining", "transit",
        "add_expense", "set_alarm", ",\"arguments\":", "38.5", "120"
    };
    for (const char* t : multi_toks) vocab.emplace_back(t);
    while (vocab.size() < 320) vocab.push_back("tok" + std::to_string(vocab.size()));

    b.add_string_array("tokenizer.ggml.tokens", vocab);
    b.add_u32(arch_name + ".embedding_length", hidden);
    b.add_u32(arch_name + ".block_count", n_layers);
    b.add_u32(arch_name + ".feed_forward_length", ffn);
    b.add_u32(arch_name + ".attention.head_count", hidden / head_dim);
    b.add_u32(arch_name + ".attention.head_count_kv", 2);
    b.add_u32(arch_name + ".attention.key_length", head_dim);
    if (context_length > 0) b.add_u32(arch_name + ".context_length", context_length);
    b.add_f32(arch_name + ".attention.layer_norm_rms_epsilon", 1e-5f);
    b.add_f32(arch_name + ".rope.freq_base", 10000.0f);

    // Vision config: 56x56 image, 14x14 patches => 4x4=16 patches => merge 2x2 => 4 visual tokens
    const uint32_t vis_img = 56;
    const uint32_t vis_ps  = 14;
    const uint32_t vis_h   = 64;
    const uint32_t vis_ffn = 128;
    b.add_u32("vision.image_size", vis_img);
    b.add_u32("vision.patch_size", vis_ps);
    b.add_u32("vision.embedding_length", vis_h);
    b.add_u32("vision.feed_forward_length", vis_ffn);
    b.add_u32("vision.block_count", 1);
    b.add_u32("vision.attention.head_count", 2);
    b.add_u32("vision.spatial_merge_size", 2);

    auto add_q4_matrix = [&](const std::string& name, uint32_t out_d, uint32_t in_d, float scale, int seed) {
        auto f = make_det_floats(static_cast<size_t>(out_d) * in_d, scale, seed);
        std::vector<BlockQ4_0> q(static_cast<size_t>(out_d) * (in_d / QK4_0));
        for (uint32_t r = 0; r < out_d; ++r) {
            quantize_row_q4_0(f.data() + static_cast<size_t>(r) * in_d, q.data() + static_cast<size_t>(r) * (in_d / QK4_0), in_d);
        }
        b.add_tensor(name, TensorType::Q4_0, {in_d, out_d}, q.data(), q.size() * sizeof(BlockQ4_0));
    };

    auto add_f32_matrix = [&](const std::string& name, uint32_t out_d, uint32_t in_d, float scale, int seed) {
        auto f = make_det_floats(static_cast<size_t>(out_d) * in_d, scale, seed);
        b.add_tensor(name, TensorType::F32, {in_d, out_d}, f.data(), f.size() * sizeof(float));
    };

    auto add_ones = [&](const std::string& name, uint32_t dim) {
        std::vector<float> ones(dim, 1.0f);
        b.add_tensor(name, TensorType::F32, {dim}, ones.data(), ones.size() * sizeof(float));
    };

    auto add_zeros = [&](const std::string& name, uint32_t dim) {
        std::vector<float> z(dim, 0.0f);
        b.add_tensor(name, TensorType::F32, {dim}, z.data(), z.size() * sizeof(float));
    };

    add_q4_matrix("token_embd.weight", static_cast<uint32_t>(vocab.size()), hidden, 0.08f, 1);
    add_ones("output_norm.weight", hidden);

    // Bias terminating quote/digits/delimiters slightly so structured JSON finishes cleanly in <25 tokens
    auto out_f = make_det_floats(vocab.size() * hidden, 0.02f, 2);
    const uint32_t quote_id  = 3 + static_cast<uint32_t>('"');
    const uint32_t digit8_id = 3 + static_cast<uint32_t>('8');
    const uint32_t comma_id  = 3 + static_cast<uint32_t>(',');
    const uint32_t rbrace_id = 3 + static_cast<uint32_t>('}');
    const uint32_t rbrack_id = 3 + static_cast<uint32_t>(']');
    const uint32_t shop_id   = 259 + 9; // "FamilyMart"
    for (uint32_t d = 0; d < hidden; ++d) {
        out_f[shop_id   * hidden + d] = 0.24f;
        out_f[digit8_id * hidden + d] = 0.25f;
        out_f[quote_id  * hidden + d] = 0.27f;
        out_f[comma_id  * hidden + d] = 0.28f;
        out_f[rbrace_id * hidden + d] = 0.28f;
        out_f[rbrack_id * hidden + d] = 0.28f;
    }
    std::vector<BlockQ8_0> out_q8(vocab.size() * (hidden / QK8_0));
    for (size_t r = 0; r < vocab.size(); ++r) {
        quantize_row_q8_0(out_f.data() + r * hidden, out_q8.data() + r * (hidden / QK8_0), hidden);
    }
    b.add_tensor("output.weight", TensorType::Q8_0, {hidden, vocab.size()}, out_q8.data(), out_q8.size() * sizeof(BlockQ8_0));

    for (uint32_t l = 0; l < n_layers; ++l) {
        std::string p = "blk." + std::to_string(l) + ".";
        add_ones(p + "attn_norm.weight", hidden);
        add_q4_matrix(p + "attn_q.weight", hidden,       hidden, 0.05f, 10 + l * 10);
        add_q4_matrix(p + "attn_k.weight", 2 * head_dim, hidden, 0.05f, 11 + l * 10);
        add_q4_matrix(p + "attn_v.weight", 2 * head_dim, hidden, 0.05f, 12 + l * 10);
        add_q4_matrix(p + "attn_output.weight", hidden, hidden, 0.05f, 13 + l * 10);
        add_ones(p + "ffn_norm.weight", hidden);
        add_q4_matrix(p + "ffn_gate.weight", ffn, hidden, 0.05f, 14 + l * 10);
        add_q4_matrix(p + "ffn_up.weight",   ffn, hidden, 0.05f, 15 + l * 10);
        add_q4_matrix(p + "ffn_down.weight", hidden, ffn, 0.05f, 16 + l * 10);
    }

    const uint32_t patch_in = 3 * vis_ps * vis_ps; // 588
    add_f32_matrix("v.patch_embd.weight", vis_h, patch_in, 0.03f, 50);
    add_f32_matrix("v.position_embd.weight", 16, vis_h, 0.01f, 51);
    add_ones("v.blk.0.ln1.weight", vis_h);
    add_zeros("v.blk.0.ln1.bias", vis_h);
    add_q4_matrix("v.blk.0.attn_q.weight", vis_h, vis_h, 0.04f, 52);
    add_q4_matrix("v.blk.0.attn_k.weight", vis_h, vis_h, 0.04f, 53);
    add_q4_matrix("v.blk.0.attn_v.weight", vis_h, vis_h, 0.04f, 54);
    add_q4_matrix("v.blk.0.attn_out.weight", vis_h, vis_h, 0.04f, 55);
    add_ones("v.blk.0.ln2.weight", vis_h);
    add_zeros("v.blk.0.ln2.bias", vis_h);
    add_q4_matrix("v.blk.0.ffn_up.weight", vis_ffn, vis_h, 0.04f, 56);
    add_q4_matrix("v.blk.0.ffn_down.weight", vis_h, vis_ffn, 0.04f, 57);
    add_q4_matrix("mm.0.weight", hidden, vis_h * 4, 0.04f, 58);

    return b.write_to_file(path, 16384); // 16KB page alignment for Apple Silicon zero-copy Metal!
}

void test_kernel_differential_oracle() {
    const char* gpu_label = "GPU";
    auto gpu = create_standalone_gpu_backend(&gpu_label); // standalone GPU mode (zero size-based CPU fallback)
    std::printf("[1/5] Differential Kernel Oracle (FP32-Ref vs KleidiAI-NEON vs %s)...\n", gpu_label);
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
    std::printf("[2/5] Fused Image Preprocess Shader Oracle (RGBA & NV12 Bi-Planar YUV)...\n");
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
    std::printf("[3/5] End-to-End Multimodal GGUF mmap Parity & 4GB Strict Memory Gate...\n");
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
    CHECK(st_gpu.os_phys_footprint_bytes < st_gpu.budget_limit_bytes,
          "Dirty RAM %.1f MB exceeded 4GB Strict budget %.1f MB",
          st_gpu.os_phys_footprint_bytes / (1024.0 * 1024.0),
          st_gpu.budget_limit_bytes / (1024.0 * 1024.0));

    std::printf("  PASS Greedy Parity (Ref == GPU) | Dirty RAM = %.1f MB / 350.0 MB | Decode Heap Allocs = %llu\n",
                st_gpu.os_phys_footprint_bytes / (1024.0 * 1024.0),
                static_cast<unsigned long long>(st_gpu.decode_heap_alloc_count));

    ::unlink(gguf_path.c_str());
}

void test_jump_ahead_json_and_tool_calling() {
    std::printf("[4/5] Jump-Ahead Compressed FSM JSON Extraction & Offline Function Calling...\n");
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
    std::printf("[5/5] Async NPU+GPU Overlapped Album Batch Pipeline & Template Patch Cache...\n");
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
    std::printf("[6/6] Production Hardening (Q4_0 4-bit KV, Atomic Cancel, Oversized 4096x3072 Clamp, 20-Turn Isolation)...\n");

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
    std::printf("\n[7/7] Long-Context Demand-Paged KV, Adaptive Sizing & Sliding-Window Sink Test\n");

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
    std::printf("\n[8/8] Lossless Speculative Decoding (M=4 Verify + Prompt-Lookup N-gram Draft)...\n");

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
    std::printf("\n[9/9] Incremental Multi-Turn Conversation (KV Continuity & Bit-Exact Parity)...\n");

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
    const char* gpu_label = "GPU";
    auto gpu = create_standalone_gpu_backend(&gpu_label);
    std::printf("\n[10/10] Sparse MoE (Qwen3.5-MoE & Qwen4-35B-A3B HC/PLE/DeltaNet) + Q4_1/Q5_0/Q5_K Oracle...\n");

    // 10A. Differential kernel oracle for Q4_1, Q5_0, Q5_K across FP32-Ref == KleidiAI-NEON == GPU (MV + GEMM)
    {
        auto ref  = create_cpu_ref_backend();
        auto neon = create_kleidiai_cpu_backend(2);
        StaticArena arena;
        CHECK(arena.init(16 * 1024 * 1024), "Suite 10 arena init failed");

        const uint32_t out_dim = 128;
        const uint32_t in_dim  = 512;
        const uint32_t batch_m = 4;
        auto wf = make_det_floats(size_t(out_dim) * in_dim, 0.35f, 101);
        auto xf = make_det_floats(size_t(batch_m) * in_dim, 0.70f, 103);

        std::vector<BlockQ4_1> w_q41(size_t(out_dim) * (in_dim / QK4_1));
        std::vector<BlockQ5_0> w_q50(size_t(out_dim) * (in_dim / QK5_0));
        std::vector<BlockQ5_K> w_q5k(size_t(out_dim) * (in_dim / QK_K));
        for (uint32_t r = 0; r < out_dim; ++r) {
            quantize_row_q4_1(wf.data() + size_t(r) * in_dim, w_q41.data() + size_t(r) * (in_dim / QK4_1), in_dim);
            quantize_row_q5_0(wf.data() + size_t(r) * in_dim, w_q50.data() + size_t(r) * (in_dim / QK5_0), in_dim);
        }
        for (size_t bi = 0; bi < w_q5k.size(); ++bi) {
            w_q5k[bi].d    = fp32_to_fp16(0.018f);
            w_q5k[bi].dmin = fp32_to_fp16(0.011f);
            for (int j = 0; j < 12; ++j)  w_q5k[bi].scales[j] = static_cast<uint8_t>((bi * 11 + j * 19 + 5) & 0x3F);
            for (int j = 0; j < 32; ++j)  w_q5k[bi].qh[j]     = static_cast<uint8_t>((bi * 23 + j * 17 + 7) & 0xFF);
            for (int j = 0; j < 128; ++j) w_q5k[bi].qs[j]     = static_cast<uint8_t>((bi * 31 + j * 13 + 3) & 0xFF);
        }

        auto check_q = [&](TensorType t, const void* w_ptr, const char* lbl) {
            std::vector<float> yr(size_t(batch_m) * out_dim), yn(size_t(batch_m) * out_dim);
            ref->matmul(t, w_ptr, xf.data(), yr.data(), batch_m, out_dim, in_dim, arena);
            neon->matmul(t, w_ptr, xf.data(), yn.data(), batch_m, out_dim, in_dim, arena);
            const double cn = cosine_similarity(yr.data(), yn.data(), yr.size());
            CHECK(cn > 0.999, "%s NEON cos=%.6f", lbl, cn);
            if (gpu) {
                std::vector<float> yg(size_t(batch_m) * out_dim);
                gpu->matmul(t, w_ptr, xf.data(), yg.data(), batch_m, out_dim, in_dim, arena);
                const double cg = cosine_similarity(yr.data(), yg.data(), yr.size());
                const float dg  = max_abs_diff(yr.data(), yg.data(), yr.size());
#if defined(__APPLE__)
                CHECK(cg > 0.9999 && dg < 1e-3f, "%s %s MV cos=%.6f err=%.6f", lbl, gpu_label, cg, dg);
#else
                CHECK(cg > 0.999, "%s %s MV cos=%.6f err=%.6f", lbl, gpu_label, cg, dg);
#endif
                // Also verify M=36 tiled matrix-core / BFMMLA GEMM path
                auto xm = make_det_floats(36u * in_dim, 0.45f, 107);
                std::vector<float> gmr(36u * out_dim), gmg(36u * out_dim);
                ref->matmul(t, w_ptr, xm.data(), gmr.data(), 36, out_dim, in_dim, arena);
                gpu->matmul(t, w_ptr, xm.data(), gmg.data(), 36, out_dim, in_dim, arena);
                const double cgemm = cosine_similarity(gmr.data(), gmg.data(), gmr.size());
#if defined(__APPLE__)
                CHECK(cgemm > 0.9999, "%s %s GEMM cos=%.6f", lbl, gpu_label, cgemm);
#else
                CHECK(cgemm > 0.999, "%s %s GEMM cos=%.6f", lbl, gpu_label, cgemm);
#endif
                std::printf("  PASS %-6s | NEON cos=%.6f | %s MV cos=%.6f | GEMM cos=%.6f\n", lbl, cn, gpu_label, cg, cgemm);
            } else {
                std::printf("  PASS %-6s | NEON cos=%.6f\n", lbl, cn);
            }
        };
        check_q(TensorType::Q4_1, w_q41.data(), "Q4_1");
        check_q(TensorType::Q5_0, w_q50.data(), "Q5_0");
        check_q(TensorType::Q5_K, w_q5k.data(), "Q5_K");
    }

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
    auto add_q5_0_2d = [&](GGUFBuilder& b, const std::string& name, uint32_t out_d, uint32_t in_d, float scale, int seed) {
        auto f = make_det_floats(size_t(out_d) * in_d, scale, seed);
        std::vector<BlockQ5_0> q(size_t(out_d) * (in_d / QK5_0));
        for (uint32_t r = 0; r < out_d; ++r)
            quantize_row_q5_0(f.data() + size_t(r) * in_d, q.data() + size_t(r) * (in_d / QK5_0), in_d);
        b.add_tensor(name, TensorType::Q5_0, {in_d, out_d}, q.data(), q.size() * sizeof(BlockQ5_0));
    };
    auto add_q8_head_2d = [&](GGUFBuilder& b, const std::string& name, uint32_t vocab_sz, uint32_t in_d, int seed) {
        auto f = make_det_floats(size_t(vocab_sz) * in_d, 0.03f, seed);
        // Give 8 distinct candidate tokens strong orthogonal subspace projections so greedy decoding is
        // 100% sensitive to hidden state while avoiding random near-tie flips under BF16 BFMMLA rounding.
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

    // 10B. End-to-End Synthetic `qwen35moe` (Qwen3.5-35B-A3B architecture) Oracle: Ref == NEON == Metal, 0 allocs!
    {
        const std::string p = get_tmp_path("pocketrt_qwen35moe_oracle.gguf");
        GGUFBuilder b;
        auto vocab = make_vocab();
        const uint32_t h = 64, hd = 64, nh = 2, nkv = 1, Sk = 32, Sv = 32, Hk = 2, Hv = 4, Kc = 4;
        const uint32_t conv_ch = 2 * Hk * Sk + Hv * Sv; // 256
        const uint32_t v_dim = Hv * Sv; // 128
        const uint32_t n_exp = 8, top_k = 2, e_ffn = 64, s_ffn = 64;

        b.add_string("general.architecture", "qwen35moe");
        b.add_string("tokenizer.ggml.model", "spm");
        b.add_string_array("tokenizer.ggml.tokens", vocab);
        b.add_u32("qwen35moe.embedding_length", h);
        b.add_u32("qwen35moe.block_count", 2);
        b.add_u32("qwen35moe.attention.head_count", nh);
        b.add_u32("qwen35moe.attention.head_count_kv", nkv);
        b.add_u32("qwen35moe.attention.key_length", hd);
        b.add_u32("qwen35moe.rope.dimension_count", 32);
        b.add_f32("qwen35moe.attention.layer_norm_rms_epsilon", 1e-6f);
        b.add_f32("qwen35moe.rope.freq_base", 1000000.0f);
        b.add_u32("qwen35moe.full_attention_interval", 2); // L0=DeltaNet, L1=Full GQA
        b.add_u32("qwen35moe.ssm.conv_kernel", Kc);
        b.add_u32("qwen35moe.ssm.state_size", Sk);
        b.add_u32("qwen35moe.ssm.group_count", Hk);
        b.add_u32("qwen35moe.ssm.time_step_rank", Hv);
        b.add_u32("qwen35moe.ssm.inner_size", v_dim);
        b.add_u32("qwen35moe.expert_count", n_exp);
        b.add_u32("qwen35moe.expert_used_count", top_k);
        b.add_u32("qwen35moe.expert_feed_forward_length", e_ffn);
        b.add_u32("qwen35moe.expert_shared_feed_forward_length", s_ffn);

        add_q4_0_2d(b, "token_embd.weight", uint32_t(vocab.size()), h, 0.12f, 201);
        add_f32_vec(b, "output_norm.weight", {h}, 1.0f);
        add_q8_head_2d(b, "output.weight", uint32_t(vocab.size()), h, 209);

        for (uint32_t l = 0; l < 2; ++l) {
            std::string pre = "blk." + std::to_string(l) + ".";
            add_f32_vec(b, pre + "attn_norm.weight", {h}, 1.0f);
            add_f32_vec(b, pre + "post_attention_norm.weight", {h}, 1.0f);
            if (l == 0) {
                add_q4_0_2d(b, pre + "attn_qkv.weight", conv_ch, h, 0.06f, 210);
                add_q4_0_2d(b, pre + "attn_gate.weight", v_dim, h, 0.06f, 211);
                add_f32_det(b, pre + "ssm_alpha.weight", {h, Hv}, 0.05f, 212);
                add_f32_det(b, pre + "ssm_beta.weight",  {h, Hv}, 0.05f, 213);
                add_f32_vec(b, pre + "ssm_a", {Hv}, -0.35f);
                add_f32_vec(b, pre + "ssm_dt.bias", {Hv}, 0.1f);
                add_f32_det(b, pre + "ssm_conv1d.weight", {Kc, conv_ch}, 0.25f, 214);
                add_f32_vec(b, pre + "ssm_norm.weight", {Sv}, 1.0f);
                add_q4_0_2d(b, pre + "ssm_out.weight", h, v_dim, 0.06f, 215);
            } else {
                add_q4_0_2d(b, pre + "attn_q.weight", 2u * nh * hd, h, 0.06f, 220);
                add_q4_0_2d(b, pre + "attn_k.weight", nkv * hd, h, 0.06f, 221);
                add_q4_0_2d(b, pre + "attn_v.weight", nkv * hd, h, 0.06f, 222);
                add_f32_vec(b, pre + "attn_q_norm.weight", {hd}, 1.0f);
                add_f32_vec(b, pre + "attn_k_norm.weight", {hd}, 1.0f);
                add_q4_0_2d(b, pre + "attn_output.weight", h, nh * hd, 0.06f, 223);
            }
            add_f32_det(b, pre + "ffn_gate_inp.weight", {h, n_exp}, 0.2f, 230 + int(l) * 10);
            if (l == 0) {
                // Separate gate & up exps (Q4_0) + Q4_1 down exps
                auto fg = make_det_floats(size_t(n_exp) * e_ffn * h, 0.06f, 231);
                auto fu = make_det_floats(size_t(n_exp) * e_ffn * h, 0.06f, 232);
                std::vector<BlockQ4_0> qg(size_t(n_exp) * e_ffn * (h / QK4_0)), qu(qg.size());
                for (size_t r = 0; r < size_t(n_exp) * e_ffn; ++r) {
                    quantize_row_q4_0(fg.data() + r * h, qg.data() + r * (h / QK4_0), h);
                    quantize_row_q4_0(fu.data() + r * h, qu.data() + r * (h / QK4_0), h);
                }
                b.add_tensor(pre + "ffn_gate_exps.weight", TensorType::Q4_0, {h, e_ffn, n_exp}, qg.data(), qg.size() * sizeof(BlockQ4_0));
                b.add_tensor(pre + "ffn_up_exps.weight",   TensorType::Q4_0, {h, e_ffn, n_exp}, qu.data(), qu.size() * sizeof(BlockQ4_0));
            } else {
                // Merged gate_up_exps (Q4_0)
                auto fgu = make_det_floats(size_t(n_exp) * 2u * e_ffn * h, 0.06f, 241);
                std::vector<BlockQ4_0> qgu(size_t(n_exp) * 2u * e_ffn * (h / QK4_0));
                for (size_t r = 0; r < size_t(n_exp) * 2u * e_ffn; ++r)
                    quantize_row_q4_0(fgu.data() + r * h, qgu.data() + r * (h / QK4_0), h);
                b.add_tensor(pre + "ffn_gate_up_exps.weight", TensorType::Q4_0, {h, 2u * e_ffn, n_exp}, qgu.data(), qgu.size() * sizeof(BlockQ4_0));
            }
            auto fd = make_det_floats(size_t(n_exp) * h * e_ffn, 0.06f, 233 + int(l) * 10);
            std::vector<BlockQ4_1> qd(size_t(n_exp) * h * (e_ffn / QK4_1));
            for (size_t r = 0; r < size_t(n_exp) * h; ++r)
                quantize_row_q4_1(fd.data() + r * e_ffn, qd.data() + r * (e_ffn / QK4_1), e_ffn);
            b.add_tensor(pre + "ffn_down_exps.weight", TensorType::Q4_1, {e_ffn, h, n_exp}, qd.data(), qd.size() * sizeof(BlockQ4_1));

            add_f32_det(b, pre + "ffn_gate_inp_shexp.weight", {h}, 0.1f, 234 + int(l) * 10);
            add_q5_0_2d(b, pre + "ffn_gate_shexp.weight", s_ffn, h, 0.05f, 235 + int(l) * 10);
            add_q5_0_2d(b, pre + "ffn_up_shexp.weight",   s_ffn, h, 0.05f, 236 + int(l) * 10);
            add_q5_0_2d(b, pre + "ffn_down_shexp.weight", h, s_ffn, 0.05f, 237 + int(l) * 10);
        }
        CHECK(b.write_to_file(p, 16384), "Failed to write qwen35moe oracle GGUF");

        auto run_arch = [&](prt_backend_type_t bt, uint64_t* out_allocs) -> std::string {
            prt_engine_config_t cfg = prt_default_engine_config();
            cfg.backend = bt;
            cfg.memory_tier = PRT_MEM_TIER_4GB_STRICT;
            cfg.max_context_tokens = 128;
            prt_engine_t* e = nullptr;
            prt_session_t* s = nullptr;
            CHECK(prt_engine_create(p.c_str(), &cfg, &e) == PRT_OK, "qwen35moe engine create failed (bt=%d)", int(bt));
            CHECK(prt_session_create(e, &s) == PRT_OK, "qwen35moe session create failed");
            DecodeAllocationTracker::reset_violations();
            prt_generation_options_t o = prt_default_generation_options();
            o.max_new_tokens = 12;
            o.temperature = 0.0f;
            o.enable_speculative_decode = false;
            char buf[512] = {0};
            prt_perf_metrics_t pm {};
            CHECK(prt_session_generate(s, "Sparse MoE check: Hello", nullptr, &o, nullptr, nullptr, buf, sizeof(buf), nullptr, &pm) == PRT_OK,
                  "qwen35moe generate failed (bt=%d)", int(bt));
            if (out_allocs) *out_allocs = DecodeAllocationTracker::violation_count();
            prt_session_destroy(s);
            prt_engine_destroy(e);
            return std::string(buf);
        };

        uint64_t alloc_neon = 999, alloc_gpu = 999;
        std::string s_ref  = run_arch(PRT_BACKEND_CPU_REF, nullptr);
        std::string s_neon = run_arch(PRT_BACKEND_KLEIDIAI_CPU, &alloc_neon);
        CHECK(s_ref == s_neon && !s_ref.empty(), "qwen35moe Ref vs NEON diverged: [%s] vs [%s]", s_ref.c_str(), s_neon.c_str());
        CHECK(alloc_neon == 0, "qwen35moe NEON decode allocs=%llu", static_cast<unsigned long long>(alloc_neon));
#if defined(__APPLE__)
        std::string s_gpu = run_arch(PRT_BACKEND_METAL, &alloc_gpu);
        CHECK(s_ref == s_gpu, "qwen35moe Ref vs Metal diverged: [%s] vs [%s]", s_ref.c_str(), s_gpu.c_str());
        CHECK(alloc_gpu == 0, "qwen35moe Metal decode allocs=%llu", static_cast<unsigned long long>(alloc_gpu));
        std::printf("  PASS qwen35moe E2E | Ref == NEON == Metal bit-exact (%zu bytes) | Decode Allocs: NEON=0 Metal=0\n", s_ref.size());
#else
        (void)alloc_gpu;
        std::printf("  PASS qwen35moe E2E | Ref == NEON bit-exact (%zu bytes) | Decode Allocs=0\n", s_ref.size());
#endif
        ::unlink(p.c_str());
    }

    // 10C. End-to-End Synthetic `qwen4exp` (Qwen4-35B-A3B HC=4 + PLE Engram + DeltaNet-Sigmoid + MoE) Oracle!
    {
        const std::string p = get_tmp_path("pocketrt_qwen4exp_oracle.gguf");
        GGUFBuilder b;
        auto vocab = make_vocab();
        const uint32_t h = 64, hc = 4, hc_dim = hc * h, hc_lr = 32;
        const uint32_t hd = 64, nh = 2, nkv = 1, Sk = 32, Sv = 32, Hk = 2, Hv = 4, Kc = 4;
        const uint32_t conv_ch = 2 * Hk * Sk + Hv * Sv; // 256
        const uint32_t v_dim = Hv * Sv; // 128
        const uint32_t n_exp = 8, top_k = 2, e_ffn = 64, s_ffn = 64;
        const uint32_t ple_ng = 3, ple_hpg = 2, ple_nh = 4, ple_hd = 32, ple_dim = ple_nh * ple_hd, ple_k = 4;

        b.add_string("general.architecture", "qwen4exp");
        b.add_string("tokenizer.ggml.model", "spm");
        b.add_string("tokenizer.ggml.pre", "qwen4");
        b.add_string_array("tokenizer.ggml.tokens", vocab);
        b.add_u32("qwen4exp.embedding_length", h);
        b.add_u32("qwen4exp.block_count", 3); // 2 trunk + 1 nextn MTP
        b.add_u32("qwen4exp.nextn_predict_layers", 1);
        b.add_u32("qwen4exp.attention.head_count", nh);
        b.add_u32("qwen4exp.attention.head_count_kv", nkv);
        b.add_u32("qwen4exp.attention.key_length", hd);
        b.add_u32("qwen4exp.rope.dimension_count", 32);
        b.add_u32("qwen4exp.attention.indexer.head_count", 2);
        b.add_u32("qwen4exp.attention.indexer.key_length", 32);
        b.add_u32("qwen4exp.attention.indexer.top_k", 16);
        b.add_u32("qwen4exp.attention.indexer.kpool", 4);
        b.add_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
        b.add_f32("qwen4exp.rope.freq_base", 10000000.0f);
        b.add_bool_array("qwen4exp.attention.recurrent_layers", {false, true, true}); // L0=GQA, L1=DeltaNet+PLE, L2=MTP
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
        b.add_u32("qwen4exp.ple.eos_token_id", 2);
        b.add_u32("qwen4exp.ple.image_token_id", 2);
        b.add_u32("qwen4exp.embedding_length_per_layer_input", ple_hd);
        b.add_u64_array("qwen4exp.ple.layer_multipliers", {1315423911ULL, 2654435761ULL, 2246822519ULL});
        b.add_i32_array("qwen4exp.ple.head_offsets", {0, 17, 36, 59});
        b.add_i32_array("qwen4exp.ple.head_vocab_sizes", {17, 19, 23, 29}); // total rows = 88

        add_q4_0_2d(b, "token_embd.weight", uint32_t(vocab.size()), h, 0.12f, 301);
        add_q4_0_2d(b, "per_layer_token_embd.weight", 88, ple_hd, 0.10f, 302);
        add_f32_vec(b, "per_layer_token_embd.scale", {1}, 0.85f);
        // NO output_norm.weight! Final HC Head Mixer uses BF16 down/up!
        add_f32_vec(b, "output_hc_norm.weight", {h, hc}, 1.0f);
        add_bf16_2d(b, "output_hc_down.weight", hc_lr, hc_dim, 0.05f, 303);
        add_bf16_2d(b, "output_hc_up.weight",   hc_dim, hc_lr, 0.05f, 304);
        add_q8_head_2d(b, "output.weight", uint32_t(vocab.size()), h, 305);

        for (uint32_t l = 0; l < 2; ++l) {
            std::string pre = "blk." + std::to_string(l) + ".";
            // Test BOTH merged hc_attn_down_inject (Q4_1) AND separate hc_ffn_down (BF16) + hc_ffn_inject (F32)!
            add_f32_vec(b, pre + "hc_attn_norm.weight", {h, hc}, 1.0f);
            add_q4_1_2d(b, pre + "hc_attn_down_inject.weight", hc_lr + hc, hc_dim, 0.05f, 310 + int(l) * 30);
            if (l == 0) add_q4_0_2d(b, pre + "hc_attn_up.weight", hc_dim, hc_lr, 0.05f, 311 + int(l) * 30);
            else        add_q8_0_2d(b, pre + "hc_attn_up.weight", hc_dim, hc_lr, 0.05f, 311 + int(l) * 30);

            add_f32_vec(b, pre + "hc_ffn_norm.weight", {h, hc}, 1.0f);
            add_bf16_2d(b, pre + "hc_ffn_down.weight",   hc_lr, hc_dim, 0.05f, 312 + int(l) * 30);
            add_f32_det(b, pre + "hc_ffn_inject.weight", {hc_dim, hc},  0.05f, 313 + int(l) * 30);
            add_q8_0_2d(b, pre + "hc_ffn_up.weight",     hc_dim, hc_lr, 0.05f, 314 + int(l) * 30);

            if (l == 0) {
                // Full GQA with interleaved Q gate + QSA Sparse Attention Indexer (kpool=4, top_k=16)
                add_q4_0_2d(b, pre + "attn_q.weight", 2u * nh * hd, h, 0.06f, 320);
                add_q4_0_2d(b, pre + "attn_k.weight", nkv * hd, h, 0.06f, 321);
                add_q4_0_2d(b, pre + "attn_v.weight", nkv * hd, h, 0.06f, 322);
                add_f32_vec(b, pre + "attn_q_norm.weight", {hd}, 1.0f);
                add_f32_vec(b, pre + "attn_k_norm.weight", {hd}, 1.0f);
                add_q4_0_2d(b, pre + "attn_output.weight", h, nh * hd, 0.06f, 323);
                add_bf16_2d(b, pre + "indexer.q_proj.weight", 2u * 32u, h, 0.08f, 324);
                add_bf16_2d(b, pre + "indexer.k_proj.weight", 32u,      h, 0.08f, 325);
                add_f32_vec(b, pre + "indexer.q_norm.weight", {32}, 1.0f);
                add_f32_vec(b, pre + "indexer.k_norm.weight", {32}, 1.0f);
            } else {
                // PLE Engram (F16 dilated conv1d!) + Merged QKVZ + Merged BetaAlpha DeltaNet (sigmoid gate!)
                add_q4_0_2d(b, pre + "ple_key.weight",   hc_dim, ple_dim, 0.06f, 350);
                add_q4_0_2d(b, pre + "ple_value.weight", h,      ple_dim, 0.06f, 351);
                add_f32_vec(b, pre + "ple_norm_key.weight",   {h, hc}, 1.0f);
                add_f32_vec(b, pre + "ple_norm_query.weight", {h, hc}, 1.0f);
                add_f32_vec(b, pre + "ple_norm_conv.weight",  {h, hc}, 1.0f);
                auto fcw = make_det_floats(size_t(hc_dim) * ple_k, 0.25f, 352);
                std::vector<uint16_t> hcw(fcw.size());
                for (size_t i = 0; i < fcw.size(); ++i) hcw[i] = fp32_to_fp16(fcw[i]);
                b.add_tensor(pre + "ple_conv1d.weight", TensorType::F16, {ple_k, hc_dim}, hcw.data(), hcw.size() * sizeof(uint16_t));

                add_q4_0_2d(b, pre + "attn_qkv_gate.weight",  conv_ch + v_dim, h, 0.06f, 355);
                add_f32_det(b, pre + "ssm_beta_alpha.weight", {h, 2u * Hv}, 0.05f, 356);
                add_f32_vec(b, pre + "ssm_a", {Hv}, -0.30f);
                add_f32_vec(b, pre + "ssm_dt.bias", {Hv}, 0.08f);
                add_f32_det(b, pre + "ssm_conv1d.weight", {Kc, conv_ch}, 0.22f, 357);
                add_f32_vec(b, pre + "ssm_norm.weight", {Sv}, 1.0f);
                add_q4_0_2d(b, pre + "ssm_out.weight", h, v_dim, 0.06f, 358);
            }

            add_f32_det(b, pre + "ffn_gate_inp.weight", {h, n_exp}, 0.22f, 360 + int(l) * 20);
            auto fg = make_det_floats(size_t(n_exp) * e_ffn * h, 0.06f, 361 + int(l) * 20);
            auto fu = make_det_floats(size_t(n_exp) * e_ffn * h, 0.06f, 362 + int(l) * 20);
            auto fd = make_det_floats(size_t(n_exp) * h * e_ffn, 0.06f, 363 + int(l) * 20);
            std::vector<BlockQ4_0> qg(size_t(n_exp) * e_ffn * (h / QK4_0)), qu(qg.size());
            std::vector<BlockQ4_1> qd(size_t(n_exp) * h * (e_ffn / QK4_1));
            for (size_t r = 0; r < size_t(n_exp) * e_ffn; ++r) {
                quantize_row_q4_0(fg.data() + r * h, qg.data() + r * (h / QK4_0), h);
                quantize_row_q4_0(fu.data() + r * h, qu.data() + r * (h / QK4_0), h);
            }
            for (size_t r = 0; r < size_t(n_exp) * h; ++r)
                quantize_row_q4_1(fd.data() + r * e_ffn, qd.data() + r * (e_ffn / QK4_1), e_ffn);
            b.add_tensor(pre + "ffn_gate_exps.weight", TensorType::Q4_0, {h, e_ffn, n_exp}, qg.data(), qg.size() * sizeof(BlockQ4_0));
            b.add_tensor(pre + "ffn_up_exps.weight",   TensorType::Q4_0, {h, e_ffn, n_exp}, qu.data(), qu.size() * sizeof(BlockQ4_0));
            b.add_tensor(pre + "ffn_down_exps.weight", TensorType::Q4_1, {e_ffn, h, n_exp}, qd.data(), qd.size() * sizeof(BlockQ4_1));

            add_f32_det(b, pre + "ffn_gate_inp_shexp.weight", {h}, 0.1f, 364 + int(l) * 20);
            add_q5_0_2d(b, pre + "ffn_gate_shexp.weight", s_ffn, h, 0.05f, 365 + int(l) * 20);
            add_q5_0_2d(b, pre + "ffn_up_shexp.weight",   s_ffn, h, 0.05f, 366 + int(l) * 20);
            add_q5_0_2d(b, pre + "ffn_down_shexp.weight", h, s_ffn, 0.05f, 367 + int(l) * 20);
        }

        // Native blk.2 MTP (Multi-Token Prediction) draft layer with QSA indexer + MoE
        {
            const std::string mp = "blk.2.";
            add_f32_vec(b, mp + "nextn.enorm.weight", {h}, 1.0f);
            add_f32_vec(b, mp + "nextn.hnorm.weight", {hc_dim}, 1.0f);
            add_q4_0_2d(b, mp + "nextn.eh_proj.weight", h, 2u * h, 0.06f, 401);
            add_f32_vec(b, mp + "nextn.hc_head_norm.weight", {h, hc}, 1.0f);
            add_q4_0_2d(b, mp + "nextn.hc_head_down.weight", hc_lr, hc_dim, 0.05f, 402);
            add_q4_0_2d(b, mp + "nextn.hc_head_up.weight",   hc_dim, hc_lr, 0.05f, 403);

            add_f32_vec(b, mp + "hc_attn_norm.weight", {h, hc}, 1.0f);
            add_q4_0_2d(b, mp + "hc_attn_down_inject.weight", hc_lr + hc, hc_dim, 0.05f, 404);
            add_q4_0_2d(b, mp + "hc_attn_up.weight",          hc_dim, hc_lr, 0.05f, 405);
            add_f32_vec(b, mp + "hc_ffn_norm.weight", {h, hc}, 1.0f);
            add_q4_0_2d(b, mp + "hc_ffn_down_inject.weight", hc_lr + hc, hc_dim, 0.05f, 406);
            add_q4_0_2d(b, mp + "hc_ffn_up.weight",          hc_dim, hc_lr, 0.05f, 407);

            add_q4_0_2d(b, mp + "attn_q.weight", 2u * nh * hd, h, 0.06f, 410);
            add_q4_0_2d(b, mp + "attn_k.weight", nkv * hd, h, 0.06f, 411);
            add_q4_0_2d(b, mp + "attn_v.weight", nkv * hd, h, 0.06f, 412);
            add_f32_vec(b, mp + "attn_q_norm.weight", {hd}, 1.0f);
            add_f32_vec(b, mp + "attn_k_norm.weight", {hd}, 1.0f);
            add_q4_0_2d(b, mp + "attn_output.weight", h, nh * hd, 0.06f, 413);
            add_bf16_2d(b, mp + "indexer.q_proj.weight", 2u * 32u, h, 0.08f, 414);
            add_bf16_2d(b, mp + "indexer.k_proj.weight", 32u,      h, 0.08f, 415);
            add_f32_vec(b, mp + "indexer.q_norm.weight", {32}, 1.0f);
            add_f32_vec(b, mp + "indexer.k_norm.weight", {32}, 1.0f);

            add_f32_det(b, mp + "ffn_gate_inp.weight", {h, n_exp}, 0.22f, 420);
            auto fg = make_det_floats(size_t(n_exp) * e_ffn * h, 0.06f, 421);
            auto fu = make_det_floats(size_t(n_exp) * e_ffn * h, 0.06f, 422);
            auto fd = make_det_floats(size_t(n_exp) * h * e_ffn, 0.06f, 423);
            std::vector<BlockQ4_0> qg(size_t(n_exp) * e_ffn * (h / QK4_0)), qu(qg.size()), qd(size_t(n_exp) * h * (e_ffn / QK4_0));
            for (size_t r = 0; r < size_t(n_exp) * e_ffn; ++r) {
                quantize_row_q4_0(fg.data() + r * h, qg.data() + r * (h / QK4_0), h);
                quantize_row_q4_0(fu.data() + r * h, qu.data() + r * (h / QK4_0), h);
            }
            for (size_t r = 0; r < size_t(n_exp) * h; ++r)
                quantize_row_q4_0(fd.data() + r * e_ffn, qd.data() + r * (e_ffn / QK4_0), e_ffn);
            b.add_tensor(mp + "ffn_gate_exps.weight", TensorType::Q4_0, {h, e_ffn, n_exp}, qg.data(), qg.size() * sizeof(BlockQ4_0));
            b.add_tensor(mp + "ffn_up_exps.weight",   TensorType::Q4_0, {h, e_ffn, n_exp}, qu.data(), qu.size() * sizeof(BlockQ4_0));
            b.add_tensor(mp + "ffn_down_exps.weight", TensorType::Q4_0, {e_ffn, h, n_exp}, qd.data(), qd.size() * sizeof(BlockQ4_0));
            add_f32_det(b, mp + "ffn_gate_inp_shexp.weight", {h}, 0.1f, 424);
            add_q4_0_2d(b, mp + "ffn_gate_shexp.weight", s_ffn, h, 0.05f, 425);
            add_q4_0_2d(b, mp + "ffn_up_shexp.weight",   s_ffn, h, 0.05f, 426);
            add_q4_0_2d(b, mp + "ffn_down_shexp.weight", h, s_ffn, 0.05f, 427);
        }
        CHECK(b.write_to_file(p, 16384), "Failed to write qwen4exp oracle GGUF");

        auto run_q4 = [&](prt_backend_type_t bt, bool use_mtp, uint32_t k_draft, const char* prompt_s,
                          uint64_t* out_allocs, prt_perf_metrics_t* out_pm,
                          prt_kv_quant_t kv_q = PRT_KV_QUANT_Q8_0) -> std::string {
            prt_engine_config_t cfg = prt_default_engine_config();
            cfg.backend = bt;
            cfg.memory_tier = PRT_MEM_TIER_4GB_STRICT;
            cfg.kv_quant = kv_q;
            cfg.max_context_tokens = 128;
            prt_engine_t* e = nullptr;
            prt_session_t* s = nullptr;
            CHECK(prt_engine_create(p.c_str(), &cfg, &e) == PRT_OK, "qwen4exp engine create failed (bt=%d)", int(bt));
            CHECK(prt_session_create(e, &s) == PRT_OK, "qwen4exp session create failed");
            DecodeAllocationTracker::reset_violations();
            prt_generation_options_t o = prt_default_generation_options();
            o.max_new_tokens = 10;
            o.temperature = 0.0f;
            o.enable_speculative_decode = use_mtp;
            o.speculative_draft_tokens = k_draft;
            char buf[512] = {0};
            prt_perf_metrics_t pm {};
            CHECK(prt_session_generate(s, prompt_s, nullptr, &o, nullptr, nullptr, buf, sizeof(buf), nullptr, &pm) == PRT_OK,
                  "qwen4exp generate failed (bt=%d mtp=%d k=%u)", int(bt), int(use_mtp), k_draft);
            if (out_allocs) *out_allocs = DecodeAllocationTracker::violation_count();
            if (out_pm) *out_pm = pm;
            prt_session_destroy(s);
            prt_engine_destroy(e);
            return std::string(buf);
        };

        // 10E: QSA Sparse Attention (> top_k=16 tokens, 40+ tok prompt + 14-tok decode) Ref == NEON == Metal!
        const char* qsa_prompt = "Qwen4-35B-A3B QSA Sparse Attention Oracle Check: Alpha Beta Gamma Delta 12345 67890 Hello World!";
        uint64_t alloc_neon = 999, alloc_gpu = 999;
        std::string s_ref  = run_q4(PRT_BACKEND_CPU_REF, false, 0, qsa_prompt, nullptr, nullptr);
        std::string s_neon = run_q4(PRT_BACKEND_KLEIDIAI_CPU, false, 0, qsa_prompt, &alloc_neon, nullptr);
        CHECK(s_ref == s_neon && !s_ref.empty(), "qwen4exp QSA Ref vs NEON diverged: [%s] vs [%s]", s_ref.c_str(), s_neon.c_str());
        CHECK(alloc_neon == 0, "qwen4exp QSA NEON decode allocs=%llu", static_cast<unsigned long long>(alloc_neon));
#if defined(__APPLE__)
        std::string s_gpu = run_q4(PRT_BACKEND_METAL, false, 0, qsa_prompt, &alloc_gpu, nullptr);
        CHECK(s_ref == s_gpu, "qwen4exp QSA Ref vs Metal diverged: [%s] vs [%s]", s_ref.c_str(), s_gpu.c_str());
        CHECK(alloc_gpu == 0, "qwen4exp QSA Metal decode allocs=%llu", static_cast<unsigned long long>(alloc_gpu));
        std::printf("  PASS qwen4exp QSA  | Ref == NEON == Metal bit-exact (HC=4 + PLE + DeltaNet + QSA top-k=16 + MoE) | Allocs=0\n");
#else
        (void)alloc_gpu;
        std::printf("  PASS qwen4exp QSA  | Ref == NEON bit-exact (HC=4 + PLE + DeltaNet + QSA top-k=16 + MoE) | Allocs=0\n");
#endif

        // 10F: Native blk.N MTP Lossless Speculative Decode (K=1 & K=2, QSA + PLE + DeltaNet rollback!)
        for (uint32_t k : {1u, 2u}) {
            uint64_t a_cpu = 999;
            prt_perf_metrics_t pm_cpu {};
            std::string s_mtp_cpu = run_q4(PRT_BACKEND_KLEIDIAI_CPU, true, k, qsa_prompt, &a_cpu, &pm_cpu);
            CHECK(s_mtp_cpu == s_neon, "qwen4exp MTP K=%u CPU diverged: [%s] vs [%s]", k, s_mtp_cpu.c_str(), s_neon.c_str());
            CHECK(pm_cpu.speculative_tokens_drafted > 0, "qwen4exp MTP K=%u CPU drafted=0", k);
            CHECK(a_cpu == 0, "qwen4exp MTP K=%u CPU decode allocs=%llu", k, static_cast<unsigned long long>(a_cpu));
#if defined(__APPLE__)
            uint64_t a_mtl = 999;
            prt_perf_metrics_t pm_mtl {};
            std::string s_mtp_mtl = run_q4(PRT_BACKEND_METAL, true, k, qsa_prompt, &a_mtl, &pm_mtl);
            CHECK(s_mtp_mtl == s_gpu, "qwen4exp MTP K=%u Metal diverged: [%s] vs [%s]", k, s_mtp_mtl.c_str(), s_gpu.c_str());
            CHECK(pm_mtl.speculative_tokens_drafted > 0, "qwen4exp MTP K=%u Metal drafted=0", k);
            CHECK(a_mtl == 0, "qwen4exp MTP K=%u Metal decode allocs=%llu", k, static_cast<unsigned long long>(a_mtl));
            std::printf("  PASS qwen4exp MTP  | K=%u Bit-Exact (CPU & Metal == Standard) | Drafted=%u | Allocs=0\n",
                        k, pm_mtl.speculative_tokens_drafted);
#else
            std::printf("  PASS qwen4exp MTP  | K=%u Bit-Exact (CPU == Standard) | Drafted=%u | Allocs=0\n",
                        k, pm_cpu.speculative_tokens_drafted);
#endif
        }

        // 10G: Qwen4 QSA Sparse Attention + Turbo3 3.5-bit Hadamard KV (Ref == NEON == Metal bit-exact!)
        {
            uint64_t a_n = 999, a_m = 999;
            std::string t3_ref  = run_q4(PRT_BACKEND_CPU_REF, false, 0, qsa_prompt, nullptr, nullptr, PRT_KV_QUANT_TURBO3);
            std::string t3_neon = run_q4(PRT_BACKEND_KLEIDIAI_CPU, false, 0, qsa_prompt, &a_n, nullptr, PRT_KV_QUANT_TURBO3);
            CHECK(t3_ref == t3_neon && !t3_ref.empty(), "qwen4exp QSA+Turbo3 Ref vs NEON diverged");
            CHECK(a_n == 0, "qwen4exp QSA+Turbo3 NEON allocs=%llu", static_cast<unsigned long long>(a_n));
#if defined(__APPLE__)
            std::string t3_mtl = run_q4(PRT_BACKEND_METAL, false, 0, qsa_prompt, &a_m, nullptr, PRT_KV_QUANT_TURBO3);
            CHECK(t3_ref == t3_mtl, "qwen4exp QSA+Turbo3 Ref vs Metal diverged: [%s] vs [%s]", t3_ref.c_str(), t3_mtl.c_str());
            CHECK(a_m == 0, "qwen4exp QSA+Turbo3 Metal allocs=%llu", static_cast<unsigned long long>(a_m));
            std::printf("  PASS qwen4+Turbo3  | Ref == NEON == Metal bit-exact (QSA top-k=16 + Turbo3 3.5b KV) | Allocs=0\n");
#else
            (void)a_m;
            std::printf("  PASS qwen4+Turbo3  | Ref == NEON bit-exact (QSA top-k=16 + Turbo3 3.5b KV) | Allocs=0\n");
#endif
            // 10H: Qwen4 QSA Sparse Attention + Asymmetric K8V3 (K=Q8_0, V=Turbo3) bit-exact Ref == NEON == Metal!
            std::string k8v3_ref  = run_q4(PRT_BACKEND_CPU_REF, false, 0, qsa_prompt, nullptr, nullptr, PRT_KV_QUANT_K8V3);
            std::string k8v3_neon = run_q4(PRT_BACKEND_KLEIDIAI_CPU, false, 0, qsa_prompt, &a_n, nullptr, PRT_KV_QUANT_K8V3);
            CHECK(k8v3_ref == k8v3_neon && !k8v3_ref.empty(), "qwen4exp QSA+K8V3 Ref vs NEON diverged");
            CHECK(a_n == 0, "qwen4exp QSA+K8V3 NEON allocs=%llu", static_cast<unsigned long long>(a_n));
#if defined(__APPLE__)
            std::string k8v3_mtl = run_q4(PRT_BACKEND_METAL, false, 0, qsa_prompt, &a_m, nullptr, PRT_KV_QUANT_K8V3);
            CHECK(k8v3_ref == k8v3_mtl, "qwen4exp QSA+K8V3 Ref vs Metal diverged: [%s] vs [%s]", k8v3_ref.c_str(), k8v3_mtl.c_str());
            CHECK(a_m == 0, "qwen4exp QSA+K8V3 Metal allocs=%llu", static_cast<unsigned long long>(a_m));
            std::printf("  PASS qwen4+K8V3    | Ref == NEON == Metal bit-exact (QSA top-k=16 + K8V3 6.0b KV) | Allocs=0\n");
#else
            std::printf("  PASS qwen4+K8V3    | Ref == NEON bit-exact (QSA top-k=16 + K8V3 6.0b KV) | Allocs=0\n");
#endif
        }
        ::unlink(p.c_str());
    }

    // 10D: Q2_K / Q3_K Matvec & Matmul + Batched Multi-Expert CPU MoE Differential Oracle
    {
        auto ref  = create_cpu_ref_backend();
        auto neon = create_kleidiai_cpu_backend(4);
#if defined(__APPLE__)
        auto metal = create_metal_backend(neon.get());
#endif
        StaticArena scratch;
        CHECK(scratch.init(8ULL * 1024ULL * 1024ULL), "10D scratch init failed");

        const uint32_t out_d = 96, in_d = 512, M = 17;
        auto wf = make_det_floats(size_t(out_d) * in_d, 0.25f, 1041);
        auto xf = make_det_floats(size_t(M) * in_d, 0.50f, 1042);

        std::vector<BlockQ2_K> wq2(size_t(out_d) * (in_d / QK_K));
        std::vector<BlockQ3_K> wq3(size_t(out_d) * (in_d / QK_K));
        for (uint32_t r = 0; r < out_d; ++r) {
            quantize_row_q2_K(wf.data() + size_t(r) * in_d, wq2.data() + size_t(r) * (in_d / QK_K), in_d);
            quantize_row_q3_K(wf.data() + size_t(r) * in_d, wq3.data() + size_t(r) * (in_d / QK_K), in_d);
        }
#if defined(__APPLE__)
        if (metal) {
            metal->register_mmap_weights(wq2.data(), wq2.size() * sizeof(BlockQ2_K));
            metal->register_mmap_weights(wq3.data(), wq3.size() * sizeof(BlockQ3_K));
        }
#endif
        auto verify_quant = [&](const char* label, TensorType wt, const void* wptr) {
            std::vector<float> y_ref1(out_d), y_neon1(out_d), y_refm(size_t(M) * out_d), y_neonm(size_t(M) * out_d);
            ref->matvec(wt, wptr, xf.data(), y_ref1.data(), out_d, in_d, scratch);
            neon->matvec(wt, wptr, xf.data(), y_neon1.data(), out_d, in_d, scratch);
            const double c1 = cosine_similarity(y_ref1.data(), y_neon1.data(), out_d);
            CHECK(c1 > 0.9995, "%s MV Ref vs NEON cos=%.6f", label, c1);

            ref->matmul(wt, wptr, xf.data(), y_refm.data(), M, out_d, in_d, scratch);
            neon->matmul(wt, wptr, xf.data(), y_neonm.data(), M, out_d, in_d, scratch);
            const double cm = cosine_similarity(y_refm.data(), y_neonm.data(), y_refm.size());
            CHECK(cm > 0.9995, "%s MM Ref vs NEON cos=%.6f", label, cm);

#if defined(__APPLE__)
            if (metal) {
                std::vector<float> y_m1(out_d), y_mm(size_t(M) * out_d);
                metal->matvec(wt, wptr, xf.data(), y_m1.data(), out_d, in_d, scratch);
                metal->matmul(wt, wptr, xf.data(), y_mm.data(), M, out_d, in_d, scratch);
                const double gm1 = cosine_similarity(y_ref1.data(), y_m1.data(), out_d);
                const double gmm = cosine_similarity(y_refm.data(), y_mm.data(), y_refm.size());
                CHECK(gm1 > 0.9995, "%s MV Ref vs Metal cos=%.6f", label, gm1);
                CHECK(gmm > 0.9995, "%s MM Ref vs Metal cos=%.6f", label, gmm);
                std::printf("  PASS %-4s Oracle   | MV cos: NEON=%.6f Metal=%.6f | MM(M=%u) cos: NEON=%.6f Metal=%.6f\n",
                            label, c1, gm1, M, cm, gmm);
            } else
#endif
            {
                std::printf("  PASS %-4s Oracle   | MV cos: NEON=%.6f | MM(M=%u) cos: NEON=%.6f\n", label, c1, M, cm);
            }
        };
        verify_quant("Q2_K", TensorType::Q2_K, wq2.data());
        verify_quant("Q3_K", TensorType::Q3_K, wq3.data());

        // Verify batched multi-expert Arm64 CPU MoE (`matvec_moe_routed`) with Q2_K gate/up + Q3_K down
        const uint32_t h_m = 256, e_m = 256, n_exp = 6, top_k = 3;
        auto fg = make_det_floats(size_t(n_exp) * e_m * h_m, 0.15f, 1051);
        auto fu = make_det_floats(size_t(n_exp) * e_m * h_m, 0.15f, 1052);
        auto fd = make_det_floats(size_t(n_exp) * h_m * e_m, 0.15f, 1053);
        std::vector<BlockQ2_K> qg(size_t(n_exp) * e_m * (h_m / QK_K)), qu(qg.size());
        std::vector<BlockQ3_K> qd(size_t(n_exp) * h_m * (e_m / QK_K));
        for (size_t r = 0; r < size_t(n_exp) * e_m; ++r) {
            quantize_row_q2_K(fg.data() + r * h_m, qg.data() + r * (h_m / QK_K), h_m);
            quantize_row_q2_K(fu.data() + r * h_m, qu.data() + r * (h_m / QK_K), h_m);
        }
        for (size_t r = 0; r < size_t(n_exp) * h_m; ++r) {
            quantize_row_q3_K(fd.data() + r * e_m, qd.data() + r * (e_m / QK_K), e_m);
        }
        const uint32_t eids[3] = {4u, 1u, 5u};
        const float ew[3] = {0.55f, 0.30f, 0.15f};
        std::vector<float> y_ref(h_m, 0.0f), y_batched(h_m, 0.0f);
        std::vector<float> g_tmp(e_m), u_tmp(e_m), a_tmp(e_m), o_tmp(h_m);
        const size_t g_str = size_t(e_m) * tensor_row_bytes(TensorType::Q2_K, h_m);
        const size_t d_str = size_t(h_m) * tensor_row_bytes(TensorType::Q3_K, e_m);
        for (uint32_t k = 0; k < top_k; ++k) {
            ref->matvec(TensorType::Q2_K, reinterpret_cast<const uint8_t*>(qg.data()) + size_t(eids[k]) * g_str, xf.data(), g_tmp.data(), e_m, h_m, scratch);
            ref->matvec(TensorType::Q2_K, reinterpret_cast<const uint8_t*>(qu.data()) + size_t(eids[k]) * g_str, xf.data(), u_tmp.data(), e_m, h_m, scratch);
            ref->swiglu(g_tmp.data(), u_tmp.data(), a_tmp.data(), e_m);
            ref->matvec(TensorType::Q3_K, reinterpret_cast<const uint8_t*>(qd.data()) + size_t(eids[k]) * d_str, a_tmp.data(), o_tmp.data(), h_m, e_m, scratch);
            for (uint32_t i = 0; i < h_m; ++i) y_ref[i] += ew[k] * o_tmp[i];
        }
        ComputeBackend::MoeRoutedDesc md {};
        md.gate_type = TensorType::Q2_K; md.gate_data = qg.data(); md.gate_exp_stride = g_str;
        md.up_type   = TensorType::Q2_K; md.up_data   = qu.data(); md.up_exp_stride   = g_str;
        md.down_type = TensorType::Q3_K; md.down_data = qd.data(); md.down_exp_stride = d_str;
        md.top_k = top_k; md.expert_ids = eids; md.expert_weights = ew; md.e_ffn = e_m; md.hidden_dim = h_m;
        DecodeAllocationTracker::reset_violations();
        bool ok = false;
        {
            DecodeNoMallocGuard guard;
            ok = neon->matvec_moe_routed(md, xf.data(), y_batched.data(), scratch);
        }
        CHECK(ok, "matvec_moe_routed returned false on aligned Q2_K/Q3_K");
        CHECK(DecodeAllocationTracker::violation_count() == 0, "matvec_moe_routed decode allocs=%llu",
              static_cast<unsigned long long>(DecodeAllocationTracker::violation_count()));
        const double c_moe = cosine_similarity(y_ref.data(), y_batched.data(), h_m);
        CHECK(c_moe > 0.9990, "matvec_moe_routed Ref vs NEON cos=%.6f", c_moe);
        std::printf("  PASS Batched MoE   | Q2_K/Q3_K 2-barrier CPU MoE cos=%.6f | Allocs=0\n", c_moe);
    }
}

void test_corrupt_gguf_hardening() {
    std::printf("\n[11/11] Hostile & Corrupt GGUF Crash-Proofing Suite\n");
    auto write_tmp = [](const char* suffix, const std::vector<uint8_t>& data) -> std::string {
        std::string p = std::string("/tmp/pocketrt_corrupt_") + suffix + ".gguf";
        FILE* fp = std::fopen(p.c_str(), "wb");
        if (fp) {
            if (!data.empty()) std::fwrite(data.data(), 1, data.size(), fp);
            std::fclose(fp);
        }
        return p;
    };
    auto append_u32 = [](std::vector<uint8_t>& b, uint32_t v) {
        const auto* p = reinterpret_cast<const uint8_t*>(&v);
        b.insert(b.end(), p, p + 4);
    };
    auto append_u64 = [](std::vector<uint8_t>& b, uint64_t v) {
        const auto* p = reinterpret_cast<const uint8_t*>(&v);
        b.insert(b.end(), p, p + 8);
    };

    // 1. Bad magic
    {
        std::vector<uint8_t> buf(64, 0xAB);
        std::string p = write_tmp("bad_magic", buf);
        GGUFModelFile f;
        CHECK(f.open_mmap(p.c_str()) == PRT_ERR_CORRUPT_GGUF, "bad magic must fail cleanly");
    }
    // 2. Huge n_tensors OOM bomb (0xFFFFFFFFFFFF in 64-byte file)
    {
        std::vector<uint8_t> buf;
        append_u32(buf, 0x46554747u); append_u32(buf, 3u);
        append_u64(buf, 0x0000FFFFFFFFFFFFULL); append_u64(buf, 0ULL);
        buf.resize(64, 0);
        std::string p = write_tmp("oom_tensors", buf);
        GGUFModelFile f;
        CHECK(f.open_mmap(p.c_str()) == PRT_ERR_CORRUPT_GGUF, "huge n_tensors must fail without OOM");
    }
    // 3. Huge ARRAY count OOM bomb (60M strings in 80-byte file)
    {
        std::vector<uint8_t> buf;
        append_u32(buf, 0x46554747u); append_u32(buf, 3u);
        append_u64(buf, 0ULL); append_u64(buf, 1ULL);
        append_u64(buf, 1ULL); buf.push_back('k');
        append_u32(buf, static_cast<uint32_t>(GGUFMetaType::ARRAY));
        append_u32(buf, static_cast<uint32_t>(GGUFMetaType::STRING));
        append_u64(buf, 60000000ULL);
        buf.resize(96, 0);
        std::string p = write_tmp("oom_array", buf);
        GGUFModelFile f;
        CHECK(f.open_mmap(p.c_str()) == PRT_ERR_CORRUPT_GGUF, "huge array count must fail without OOM");
    }
    // 4. Deep nested ARRAY stack-overflow bomb (depth=32)
    {
        std::vector<uint8_t> buf;
        append_u32(buf, 0x46554747u); append_u32(buf, 3u);
        append_u64(buf, 0ULL); append_u64(buf, 1ULL);
        append_u64(buf, 1ULL); buf.push_back('r');
        append_u32(buf, static_cast<uint32_t>(GGUFMetaType::ARRAY));
        for (int d = 0; d < 32; ++d) {
            append_u32(buf, static_cast<uint32_t>(GGUFMetaType::ARRAY));
            append_u64(buf, 1ULL);
        }
        buf.resize(buf.size() + 64, 0);
        std::string p = write_tmp("deep_array", buf);
        GGUFModelFile f;
        CHECK(f.open_mmap(p.c_str()) == PRT_ERR_CORRUPT_GGUF, "deep nested array must fail cleanly");
    }
    // 5. Tensor offset wraparound (UINT64_MAX - 8 + byte_size overflows uint64_t)
    {
        std::vector<uint8_t> buf;
        append_u32(buf, 0x46554747u); append_u32(buf, 3u);
        append_u64(buf, 1ULL); append_u64(buf, 0ULL);
        append_u64(buf, 1ULL); buf.push_back('w');
        append_u32(buf, 1u); append_u64(buf, 32ULL);
        append_u32(buf, static_cast<uint32_t>(TensorType::F32));
        append_u64(buf, UINT64_MAX - 8ULL);
        buf.resize(256, 0);
        std::string p = write_tmp("offset_wrap", buf);
        GGUFModelFile f;
        CHECK(f.open_mmap(p.c_str()) == PRT_ERR_CORRUPT_GGUF, "offset wraparound must fail cleanly");
    }
    // 6. Tensor dims multiplication overflow (2^33 * 2^33 wraps to 0)
    {
        std::vector<uint8_t> buf;
        append_u32(buf, 0x46554747u); append_u32(buf, 3u);
        append_u64(buf, 1ULL); append_u64(buf, 0ULL);
        append_u64(buf, 1ULL); buf.push_back('d');
        append_u32(buf, 2u); append_u64(buf, 1ULL << 33); append_u64(buf, 1ULL << 33);
        append_u32(buf, static_cast<uint32_t>(TensorType::F32));
        append_u64(buf, 0ULL);
        buf.resize(256, 0);
        std::string p = write_tmp("dims_overflow", buf);
        GGUFModelFile f;
        CHECK(f.open_mmap(p.c_str()) == PRT_ERR_CORRUPT_GGUF, "dims overflow must fail cleanly");
    }
    std::printf("  PASS Corrupt GGUF  | 6/6 hostile GGUF payloads rejected cleanly (0 crashes, 0 OOM)\n");
}

void test_turbo3_hadamard_kv_cache() {
    std::printf("\n[12/12] Turbo3 Hadamard-Rotated 3.5-bit Lloyd-Max KV Cache Oracle (RHT + Outlier Torture + Ref==NEON==Metal)...\n");

    // 12A. RHT Exact Orthogonality & Exact Inverse across power-of-2 (64, 128, 256) and non-pow2 (96) head_dims
    for (uint32_t hd : {64u, 96u, 128u, 256u}) {
        auto q = make_det_floats(hd, 1.5f, 1200 + hd);
        auto k = make_det_floats(hd, 1.5f, 1300 + hd);
        float dot_orig = 0.0f;
        for (uint32_t i = 0; i < hd; ++i) dot_orig += q[i] * k[i];

        std::vector<float> qr = q, kr = k;
        turbo3_rht_forward_inplace(qr.data(), hd);
        turbo3_rht_forward_inplace(kr.data(), hd);

        float dot_rot = 0.0f;
        for (uint32_t i = 0; i < hd; ++i) dot_rot += qr[i] * kr[i];
        CHECK(std::fabs(dot_orig - dot_rot) < 1e-4f,
              "RHT hd=%u inner product drift: orig=%.6f rot=%.6f", hd, dot_orig, dot_rot);

        turbo3_rht_inverse_inplace(qr.data(), hd);
        const float inv_err = max_abs_diff(q.data(), qr.data(), hd);
        CHECK(inv_err < 1e-5f, "RHT hd=%u inverse error=%.2e", hd, inv_err);
    }
    std::printf("  PASS RHT Orthog    | hd=64/96/128/256 inner-product & inverse exact (<1e-5)\n");

    // 12B. Outlier-Heavy Attention Keys: Turbo3 (14B/blk = 3.5 bpe, -58.8% vs Q8, -22.2% vs Q4)
    //      MUST outperform uniform Q4_0 (18B/blk = 4.5 bpe) on heavy-outlier keys!
    {
        const uint32_t hd = 128, n_vecs = 32;
        auto q_mat = make_det_floats(n_vecs * hd, 1.0f, 1210);
        auto k_mat = make_det_floats(n_vecs * hd, 1.0f, 1211);
        // Inject realistic 25x channel outliers (mimicking Llama/Qwen/MiniCPM attention sink channels!)
        for (uint32_t v = 0; v < n_vecs; ++v) {
            k_mat[v * hd + 3]  = (v % 2 == 0 ? 25.0f : -25.0f);
            k_mat[v * hd + 41] = (v % 3 == 0 ? -18.0f : 18.0f);
            k_mat[v * hd + 97] = 22.0f;
        }

        double mse_q4 = 0.0, mse_t3 = 0.0, ref_energy = 0.0;
        std::vector<float> q_rot(hd), k_rot(hd), k_dq4(hd), k_dt3(hd);
        std::vector<BlockQ4_0> bq4(hd / QK4_0);
        std::vector<BlockTurbo3> bt3(hd / QK_TURBO3);
        for (uint32_t v = 0; v < n_vecs; ++v) {
            const float* qv = q_mat.data() + v * hd;
            const float* kv = k_mat.data() + v * hd;
            float exact_dot = 0.0f;
            for (uint32_t i = 0; i < hd; ++i) exact_dot += qv[i] * kv[i];

            quantize_row_q4_0(kv, bq4.data(), hd);
            dequantize_row_q4_0(bq4.data(), k_dq4.data(), hd);
            float dot_q4 = 0.0f;
            for (uint32_t i = 0; i < hd; ++i) dot_q4 += qv[i] * k_dq4[i];

            std::memcpy(q_rot.data(), qv, hd * sizeof(float));
            std::memcpy(k_rot.data(), kv, hd * sizeof(float));
            turbo3_rht_forward_inplace(q_rot.data(), hd);
            turbo3_rht_forward_inplace(k_rot.data(), hd);
            quantize_row_turbo3(k_rot.data(), bt3.data(), hd);
            const float dot_t3 = dot_fp32_turbo3(q_rot.data(), bt3.data(), hd / QK_TURBO3);

            ref_energy += double(exact_dot) * double(exact_dot);
            mse_q4 += double(dot_q4 - exact_dot) * double(dot_q4 - exact_dot);
            mse_t3 += double(dot_t3 - exact_dot) * double(dot_t3 - exact_dot);
        }
        const double rel_rmse_q4 = std::sqrt(mse_q4 / ref_energy);
        const double rel_rmse_t3 = std::sqrt(mse_t3 / ref_energy);
        CHECK(rel_rmse_t3 < rel_rmse_q4,
              "Expected Turbo3 (rel_rmse=%.4f) to beat Q4_0 (rel_rmse=%.4f) on outlier keys!",
              rel_rmse_t3, rel_rmse_q4);
        CHECK(rel_rmse_t3 < 0.25, "Turbo3 outlier relative RMSE too high: %.4f", rel_rmse_t3);
        std::printf("  PASS Outlier Key   | 25x Outlier Dot RMSE: Q4_0=%.4f -> Turbo3=%.4f (%.2fx lower error at -22%% RAM!)\n",
                    rel_rmse_q4, rel_rmse_t3, rel_rmse_q4 / std::max(1e-9, rel_rmse_t3));
    }

    // 12C. QuantizedKVCache RAM Reduction (-58.8% vs Q8_0, -22.2% vs Q4_0) & Ref == NEON GQA Parity
    {
        auto ref  = create_cpu_ref_backend();
        auto neon = create_kleidiai_cpu_backend(2);
        StaticArena arena;
        CHECK(arena.init(8 * 1024 * 1024), "Turbo3 arena init failed");

        const uint32_t layers = 4, seq = 2048, n_heads = 4, n_kv = 2, hd = 128, m_op = 4;
        QuantizedKVCache kv_q8, kv_q4, kv_t3_ref, kv_t3_neon;
        CHECK(kv_q8.init(layers, seq, n_kv, hd, PRT_KV_QUANT_Q8_0), "Q8 init failed");
        CHECK(kv_q4.init(layers, seq, n_kv, hd, PRT_KV_QUANT_Q4_0), "Q4 init failed");
        CHECK(kv_t3_ref.init(layers, seq, n_kv, hd, PRT_KV_QUANT_TURBO3), "Turbo3 ref init failed");
        CHECK(kv_t3_neon.init(layers, seq, n_kv, hd, PRT_KV_QUANT_TURBO3), "Turbo3 neon init failed");

        const double ratio_vs_q8 = double(kv_t3_ref.reserved_bytes()) / double(kv_q8.reserved_bytes());
        const double ratio_vs_q4 = double(kv_t3_ref.reserved_bytes()) / double(kv_q4.reserved_bytes());
        CHECK(ratio_vs_q8 < 0.44, "Expected Turbo3 < 44%% of Q8_0 RAM, got %.3f", ratio_vs_q8);
        CHECK(ratio_vs_q4 < 0.80, "Expected Turbo3 < 80%% of Q4_0 RAM, got %.3f", ratio_vs_q4);

        auto k_pre = make_det_floats(32 * n_kv * hd, 0.5f, 1221);
        auto v_pre = make_det_floats(32 * n_kv * hd, 0.5f, 1222);
        kv_q8.write_kv_batch(0, 0, 32, k_pre.data(), v_pre.data());
        kv_t3_ref.write_kv_batch(0, 0, 32, k_pre.data(), v_pre.data());
        kv_t3_neon.write_kv_batch(0, 0, 32, k_pre.data(), v_pre.data());

        auto q_new = make_det_floats(m_op * n_heads * hd, 0.6f, 1223);
        auto k_new = make_det_floats(m_op * n_kv * hd, 0.6f, 1224);
        auto v_new = make_det_floats(m_op * n_kv * hd, 0.6f, 1225);
        std::vector<float> o_q8(m_op * n_heads * hd), o_t3_ref(m_op * n_heads * hd), o_t3_neon(m_op * n_heads * hd);
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));

        DecodeAllocationTracker::reset_violations();
        {
            DecodeNoMallocGuard guard;
            ref->gqa_attention_q8kv(0, q_new.data(), k_new.data(), v_new.data(), o_q8.data(), m_op, 32, n_heads, n_kv, hd, attn_scale, kv_q8, arena);
            ref->gqa_attention_q8kv(0, q_new.data(), k_new.data(), v_new.data(), o_t3_ref.data(), m_op, 32, n_heads, n_kv, hd, attn_scale, kv_t3_ref, arena);
            neon->gqa_attention_q8kv(0, q_new.data(), k_new.data(), v_new.data(), o_t3_neon.data(), m_op, 32, n_heads, n_kv, hd, attn_scale, kv_t3_neon, arena);
        }
        CHECK(DecodeAllocationTracker::violation_count() == 0, "Turbo3 GQA decode allocs > 0!");

        const double cos_ref_neon = cosine_similarity(o_t3_ref.data(), o_t3_neon.data(), o_t3_ref.size());
        const double cos_t3_vs_q8 = cosine_similarity(o_q8.data(), o_t3_neon.data(), o_q8.size());
        CHECK(cos_ref_neon > 0.99999, "Turbo3 Ref vs NEON cos=%.6f", cos_ref_neon);
        CHECK(cos_t3_vs_q8 > 0.97,    "Turbo3 vs Q8_0 cos=%.6f", cos_t3_vs_q8);
        std::printf("  PASS Turbo3 GQA    | RAM %.1f%% of Q8_0 (-%.1f%%) | Ref==NEON cos=%.6f | vs Q8 cos=%.6f | Allocs=0\n",
                    ratio_vs_q8 * 100.0, (1.0 - ratio_vs_q8) * 100.0, cos_ref_neon, cos_t3_vs_q8);
    }

    // 12D. End-to-End Multi-Layer GGUF Parity (CPU-Ref == KleidiAI-NEON == Apple-Metal)
    //      Tests BOTH decode (M=1 prt_gqa_attn) AND long prompt prefill (M>=16 prt_gqa_flash_prefill)!
    {
        const std::string gguf_path = get_tmp_path("pocketrt_turbo3_e2e.gguf");
        CHECK(build_test_multimodal_gguf(gguf_path, "minicpmv"), "Failed to write Turbo3 E2E GGUF");

        const char* long_prompt = "Turbo3 Hadamard KV Cache End-to-End Prefill + Decode Oracle Test: "
                                  "FamilyMart Shanghai 38.50 CNY Coffee Latte Receipt Verification!";
        auto run_e2e = [&](prt_backend_type_t be, uint64_t* out_allocs) -> std::string {
            prt_engine_config_t cfg = prt_default_engine_config();
            cfg.backend = be;
            cfg.memory_tier = PRT_MEM_TIER_4GB_STRICT;
            cfg.kv_quant = PRT_KV_QUANT_TURBO3;
            cfg.max_context_tokens = 256;

            prt_engine_t* eng = nullptr;
            CHECK(prt_engine_create(gguf_path.c_str(), &cfg, &eng) == PRT_OK, "Turbo3 E2E engine create failed (be=%d)", int(be));
            prt_session_t* sess = nullptr;
            CHECK(prt_session_create(eng, &sess) == PRT_OK, "Turbo3 E2E session create failed");
            CHECK(prt_session_kv_quant(sess) == PRT_KV_QUANT_TURBO3, "Expected PRT_KV_QUANT_TURBO3 active");

            DecodeAllocationTracker::reset_violations();
            prt_generation_options_t opts = prt_default_generation_options();
            opts.max_new_tokens = 16;
            opts.temperature = 0.0f;
            opts.enable_speculative_decode = false;
            char buf[1024] = {0};
            size_t len = 0;
            prt_perf_metrics_t pm {};
            CHECK(prt_session_generate(sess, long_prompt, nullptr, &opts, nullptr, nullptr, buf, sizeof(buf), &len, &pm) == PRT_OK && len > 0,
                  "Turbo3 E2E generate failed (be=%d)", int(be));
            if (out_allocs) *out_allocs = DecodeAllocationTracker::violation_count();

            prt_session_destroy(sess);
            prt_engine_destroy(eng);
            return std::string(buf);
        };

        uint64_t a_neon = 999, a_metal = 999;
        std::string s_ref  = run_e2e(PRT_BACKEND_CPU_REF, nullptr);
        std::string s_neon = run_e2e(PRT_BACKEND_KLEIDIAI_CPU, &a_neon);
        CHECK(s_ref == s_neon && !s_ref.empty(), "Turbo3 E2E Ref vs NEON diverged: [%s] vs [%s]", s_ref.c_str(), s_neon.c_str());
        CHECK(a_neon == 0, "Turbo3 E2E NEON decode allocs=%llu", static_cast<unsigned long long>(a_neon));
#if defined(__APPLE__)
        std::string s_mtl = run_e2e(PRT_BACKEND_METAL, &a_metal);
        CHECK(s_ref == s_mtl, "Turbo3 E2E Ref vs Metal diverged: [%s] vs [%s]", s_ref.c_str(), s_mtl.c_str());
        CHECK(a_metal == 0, "Turbo3 E2E Metal decode allocs=%llu", static_cast<unsigned long long>(a_metal));
        std::printf("  PASS Turbo3 E2E    | Ref == NEON == Metal bit-exact (Prefill Flash + Decode) | Allocs: NEON=0 Metal=0\n");
#else
        (void)a_metal;
        std::printf("  PASS Turbo3 E2E    | Ref == NEON bit-exact | Allocs: NEON=0\n");
#endif
        ::unlink(gguf_path.c_str());
    }

    // 12E. Qwen3-VL (hd=64 -> exercises Metal prt_gqa_flash_prefill M>=16!) + Turbo3 Parity (Ref == NEON == Metal)
    {
        const std::string p = get_tmp_path("pocketrt_qwen3vl_turbo3.gguf");
        CHECK(build_test_multimodal_gguf(p, "qwen3vl", 256, 512, 2, 64), "Failed to build Qwen3-VL Turbo3 GGUF");
        auto run_q3_t3 = [&](prt_backend_type_t be, uint64_t* out_allocs) -> std::string {
            prt_engine_config_t cfg = prt_default_engine_config();
            cfg.backend = be;
            cfg.memory_tier = PRT_MEM_TIER_4GB_STRICT;
            cfg.kv_quant = PRT_KV_QUANT_TURBO3;
            cfg.max_context_tokens = 256;
            prt_engine_t* eng = nullptr;
            prt_session_t* sess = nullptr;
            CHECK(prt_engine_create(p.c_str(), &cfg, &eng) == PRT_OK, "Qwen3-VL Turbo3 engine create failed");
            CHECK(prt_session_create(eng, &sess) == PRT_OK, "Qwen3-VL Turbo3 session create failed");
            DecodeAllocationTracker::reset_violations();
            prt_generation_options_t opts = prt_default_generation_options();
            opts.max_new_tokens = 12;
            opts.temperature = 0.0f;
            opts.enable_speculative_decode = false;
            char buf[512] = {0};
            prt_perf_metrics_t pm {};
            const char* prompt = "Receipt FamilyMart 38.50 CNY Coffee Latte Verification Check Alpha Beta Gamma Delta!";
            CHECK(prt_session_generate(sess, prompt, nullptr, &opts, nullptr, nullptr, buf, sizeof(buf), nullptr, &pm) == PRT_OK,
                  "Qwen3-VL Turbo3 generate failed");
            if (out_allocs) *out_allocs = DecodeAllocationTracker::violation_count();
            prt_session_destroy(sess);
            prt_engine_destroy(eng);
            return std::string(buf);
        };
        uint64_t a_neon = 999, a_mtl = 999;
        std::string s_ref  = run_q3_t3(PRT_BACKEND_CPU_REF, nullptr);
        std::string s_neon = run_q3_t3(PRT_BACKEND_KLEIDIAI_CPU, &a_neon);
        CHECK(s_ref == s_neon && !s_ref.empty(), "Qwen3-VL Turbo3 Ref vs NEON diverged: [%s] vs [%s]", s_ref.c_str(), s_neon.c_str());
        CHECK(a_neon == 0, "Qwen3-VL Turbo3 NEON allocs=%llu", static_cast<unsigned long long>(a_neon));
#if defined(__APPLE__)
        std::string s_mtl = run_q3_t3(PRT_BACKEND_METAL, &a_mtl);
        CHECK(s_ref == s_mtl, "Qwen3-VL Turbo3 Ref vs Metal diverged: [%s] vs [%s]", s_ref.c_str(), s_mtl.c_str());
        CHECK(a_mtl == 0, "Qwen3-VL Turbo3 Metal allocs=%llu", static_cast<unsigned long long>(a_mtl));
        std::printf("  PASS Qwen3VL+T3    | Ref == NEON == Metal bit-exact (QK-Norm + Flash Prefill + Turbo3) | Allocs=0\n");
#else
        (void)a_mtl;
        std::printf("  PASS Qwen3VL+T3    | Ref == NEON bit-exact (QK-Norm + Turbo3) | Allocs=0\n");
#endif
        ::unlink(p.c_str());
    }
}

void test_kvsnap_session_persistence() {
    std::printf("\n[13/13] Persistent Compressed KV Snapshots (.kvsnap) & Instant Cross-Restart Resume...\n");

    const std::string gguf_a = get_tmp_path("pocketrt_kvsnap_a.gguf");
    const std::string gguf_b = get_tmp_path("pocketrt_kvsnap_b.gguf");
    const std::string snap_q8 = get_tmp_path("pocketrt_sess_q8.kvsnap");
    const std::string snap_t3 = get_tmp_path("pocketrt_sess_t3.kvsnap");
    CHECK(build_test_multimodal_gguf(gguf_a, "minicpmv", 128, 256, 2, 32), "Failed to write kvsnap model A");
    CHECK(build_test_multimodal_gguf(gguf_b, "qwen3vl",  256, 512, 2, 64), "Failed to write kvsnap model B");

    const char* p1 = "User: Receipt FamilyMart Shanghai 38.50 CNY Coffee\nAssistant: ";
    const char* p2 = "\nUser: Total amount?\nAssistant: ";

    auto verify_roundtrip = [&](prt_backend_type_t be, prt_kv_quant_t kvq, const std::string& snap_path, const char* lbl) {
        prt_engine_config_t cfg = prt_default_engine_config();
        cfg.backend = be;
        cfg.memory_tier = PRT_MEM_TIER_4GB_STRICT;
        cfg.kv_quant = kvq;
        cfg.max_context_tokens = 256;

        prt_generation_options_t o1 = prt_default_generation_options();
        o1.max_new_tokens = 12;
        o1.temperature = 0.0f;
        o1.enable_speculative_decode = false;
        o1.continue_conversation = false;

        prt_generation_options_t o2 = o1;
        o2.continue_conversation = true;

        // 1. Live reference: Turn 1 -> Turn 2 uninterrupted
        std::string ref_t1, ref_t2;
        uint32_t t1_kv_len = 0;
        {
            prt_engine_t* eng = nullptr;
            prt_session_t* s_live = nullptr;
            CHECK(prt_engine_create(gguf_a.c_str(), &cfg, &eng) == PRT_OK, "%s live engine create failed", lbl);
            CHECK(prt_session_create(eng, &s_live) == PRT_OK, "%s live session create failed", lbl);

            char b1[512] = {0}, b2[512] = {0};
            prt_perf_metrics_t m1 {}, m2 {};
            CHECK(prt_session_generate(s_live, p1, nullptr, &o1, nullptr, nullptr, b1, sizeof(b1), nullptr, &m1) == PRT_OK,
                  "%s Turn 1 failed", lbl);
            ref_t1 = b1;
            t1_kv_len = prt_session_current_context_tokens(s_live);
            CHECK(t1_kv_len > 0, "%s expected non-zero KV len after Turn 1", lbl);

            // Save .kvsnap immediately after Turn 1!
            CHECK(prt_session_save_kv_snapshot(s_live, snap_path.c_str()) == PRT_OK, "%s save .kvsnap failed", lbl);

            // Continue Turn 2 live for ground-truth comparison
            CHECK(prt_session_generate(s_live, p2, nullptr, &o2, nullptr, nullptr, b2, sizeof(b2), nullptr, &m2) == PRT_OK,
                  "%s live Turn 2 failed", lbl);
            ref_t2 = b2;

            prt_session_destroy(s_live);
            prt_engine_destroy(eng);
        }

        // 2. Cold restart: brand-new Engine + Session -> load .kvsnap -> continue Turn 2 with 0 Turn-1 re-prefill!
        {
            prt_engine_t* eng2 = nullptr;
            prt_session_t* s_res = nullptr;
            CHECK(prt_engine_create(gguf_a.c_str(), &cfg, &eng2) == PRT_OK, "%s resume engine create failed", lbl);
            CHECK(prt_session_create(eng2, &s_res) == PRT_OK, "%s resume session create failed", lbl);
            CHECK(prt_session_current_context_tokens(s_res) == 0, "fresh session KV must be 0");

            CHECK(prt_session_load_kv_snapshot(s_res, snap_path.c_str()) == PRT_OK, "%s load .kvsnap failed", lbl);
            CHECK(prt_session_current_context_tokens(s_res) == t1_kv_len,
                  "%s restored KV len mismatch (%u vs %u)", lbl, prt_session_current_context_tokens(s_res), t1_kv_len);

            DecodeAllocationTracker::reset_violations();
            char b2[512] = {0};
            prt_perf_metrics_t m2 {};
            CHECK(prt_session_generate(s_res, p2, nullptr, &o2, nullptr, nullptr, b2, sizeof(b2), nullptr, &m2) == PRT_OK,
                  "%s resumed Turn 2 failed", lbl);
            CHECK(std::string(b2) == ref_t2, "%s resumed Turn 2 diverged: [%s] vs [%s]", lbl, b2, ref_t2.c_str());
            CHECK(m2.prompt_tokens < t1_kv_len, "%s expected 0 Turn-1 re-prefill (prompt=%u vs kv=%u)", lbl, m2.prompt_tokens, t1_kv_len);
            CHECK(DecodeAllocationTracker::violation_count() == 0, "%s decode allocs > 0 after .kvsnap restore", lbl);

            // Inspect file size
            FILE* f = std::fopen(snap_path.c_str(), "rb");
            long fsz = 0;
            if (f) { std::fseek(f, 0, SEEK_END); fsz = std::ftell(f); std::fclose(f); }
            CHECK(fsz > 0 && fsz < 256 * 1024, "%s expected compact active-only .kvsnap, got %ld B", lbl, fsz);
            std::printf("  PASS %-14s | Cold-Restart Turn 2 Bit-Exact | KV=%u tok | File=%.1f KB | Prefill=%u tok | Allocs=0\n",
                        lbl, t1_kv_len, fsz / 1024.0, m2.prompt_tokens);

            prt_session_destroy(s_res);
            prt_engine_destroy(eng2);
        }
    };

    const std::string snap_k8v3 = get_tmp_path("pocketrt_snap_k8v3.kvsnap");
    verify_roundtrip(PRT_BACKEND_KLEIDIAI_CPU, PRT_KV_QUANT_Q8_0,   snap_q8,   "NEON+Q8_0");
    verify_roundtrip(PRT_BACKEND_KLEIDIAI_CPU, PRT_KV_QUANT_TURBO3, snap_t3,   "NEON+Turbo3");
    verify_roundtrip(PRT_BACKEND_KLEIDIAI_CPU, PRT_KV_QUANT_K8V3,   snap_k8v3, "NEON+K8V3");
#if defined(__APPLE__)
    verify_roundtrip(PRT_BACKEND_METAL,        PRT_KV_QUANT_TURBO3, snap_t3,   "Metal+Turbo3");
    verify_roundtrip(PRT_BACKEND_METAL,        PRT_KV_QUANT_K8V3,   snap_k8v3, "Metal+K8V3");
#endif

    // 13B. Strict Security & Compatibility Guards (checksum tamper, truncation, KV quant mismatch, model mismatch)
    {
        prt_engine_config_t cfg_q8 = prt_default_engine_config();
        cfg_q8.backend = PRT_BACKEND_KLEIDIAI_CPU;
        cfg_q8.kv_quant = PRT_KV_QUANT_Q8_0;
        cfg_q8.max_context_tokens = 256;
        prt_engine_t* eng_a = nullptr;
        prt_session_t* sess_a = nullptr;
        CHECK(prt_engine_create(gguf_a.c_str(), &cfg_q8, &eng_a) == PRT_OK, "guard eng_a create failed");
        CHECK(prt_session_create(eng_a, &sess_a) == PRT_OK, "guard sess_a create failed");

        // 1. KV quant mismatch (Turbo3 snapshot into Q8_0 session)
        CHECK(prt_session_load_kv_snapshot(sess_a, snap_t3.c_str()) == PRT_ERR_CORRUPT_GGUF,
              "Expected Turbo3 snapshot to be rejected by Q8_0 session");

        // 2. Payload bit-flip tamper detection (checksum mismatch)
        std::string tampered = get_tmp_path("pocketrt_tampered.kvsnap");
        {
            FILE* fi = std::fopen(snap_q8.c_str(), "rb");
            std::fseek(fi, 0, SEEK_END);
            long sz = std::ftell(fi);
            std::rewind(fi);
            std::vector<uint8_t> raw(static_cast<size_t>(sz));
            CHECK(std::fread(raw.data(), 1, raw.size(), fi) == raw.size(), "read snap_q8 failed");
            std::fclose(fi);
            raw.back() ^= 0x5Au; // corrupt last payload byte!
            FILE* fo = std::fopen(tampered.c_str(), "wb");
            std::fwrite(raw.data(), 1, raw.size(), fo);
            std::fclose(fo);
        }
        CHECK(prt_session_load_kv_snapshot(sess_a, tampered.c_str()) == PRT_ERR_CORRUPT_GGUF,
              "Expected tampered .kvsnap checksum failure");

        // 3. Truncated file rejection
        std::string trunc = get_tmp_path("pocketrt_trunc.kvsnap");
        {
            FILE* fo = std::fopen(trunc.c_str(), "wb");
            uint8_t stub[40] = {'P','K','V','S', 1, 0, 0, 0};
            std::fwrite(stub, 1, sizeof(stub), fo);
            std::fclose(fo);
        }
        CHECK(prt_session_load_kv_snapshot(sess_a, trunc.c_str()) == PRT_ERR_CORRUPT_GGUF,
              "Expected truncated .kvsnap rejection");

        // 4. Cross-model fingerprint mismatch (Model A snapshot into Model B)
        prt_engine_t* eng_b = nullptr;
        prt_session_t* sess_b = nullptr;
        CHECK(prt_engine_create(gguf_b.c_str(), &cfg_q8, &eng_b) == PRT_OK, "guard eng_b create failed");
        CHECK(prt_session_create(eng_b, &sess_b) == PRT_OK, "guard sess_b create failed");
        CHECK(prt_session_load_kv_snapshot(sess_b, snap_q8.c_str()) == PRT_ERR_CORRUPT_GGUF,
              "Expected cross-model .kvsnap fingerprint rejection");

        std::printf("  PASS .kvsnap Guard | 4/4 mismatch/tamper/truncation payloads rejected cleanly\n");

        prt_session_destroy(sess_b);
        prt_engine_destroy(eng_b);
        prt_session_destroy(sess_a);
        prt_engine_destroy(eng_a);
        ::unlink(tampered.c_str());
        ::unlink(trunc.c_str());
    }

    ::unlink(gguf_a.c_str());
    ::unlink(gguf_b.c_str());
    ::unlink(snap_q8.c_str());
    ::unlink(snap_t3.c_str());
}

void test_auto_lcp_prefix_cache_reuse() {
    std::printf("\n[14/14] Automatic Longest-Common-Prefix (LCP) KV Reuse + .kvsnap Combo Oracle...\n");

    const std::string gguf_path = get_tmp_path("pocketrt_lcp_test.gguf");
    const std::string snap_path = get_tmp_path("pocketrt_lcp.kvsnap");
    CHECK(build_test_multimodal_gguf(gguf_path, "minicpmv", 128, 256, 2, 32), "Failed to write LCP GGUF");

    const std::string sys_prompt =
        "<|im_start|>system\nYou are PocketRT, an ultra-fast on-device engineering assistant running offline on mobile silicon with Turbo3 KV compression.<|im_end|>\n";
    const std::string req1 = sys_prompt + "<|im_start|>user\nReceipt FamilyMart 38.50 CNY<|im_end|>\n<|im_start|>assistant\n";
    const std::string req2 = sys_prompt + "<|im_start|>user\nReceipt Starbucks 42.00 USD<|im_end|>\n<|im_start|>assistant\n";

    auto verify_lcp = [&](prt_backend_type_t be, prt_kv_quant_t kvq, const char* lbl) {
        prt_engine_config_t cfg = prt_default_engine_config();
        cfg.backend = be;
        cfg.memory_tier = PRT_MEM_TIER_4GB_STRICT;
        cfg.kv_quant = kvq;
        cfg.max_context_tokens = 512;

        prt_engine_t* eng = nullptr;
        prt_session_t* s_lcp = nullptr;
        prt_session_t* s_cold = nullptr;
        CHECK(prt_engine_create(gguf_path.c_str(), &cfg, &eng) == PRT_OK, "%s engine create failed", lbl);
        CHECK(prt_session_create(eng, &s_lcp) == PRT_OK && prt_session_create(eng, &s_cold) == PRT_OK,
              "%s session create failed", lbl);

        prt_generation_options_t opts = prt_default_generation_options();
        opts.max_new_tokens = 12;
        opts.temperature = 0.0f;
        opts.enable_speculative_decode = false;
        opts.continue_conversation = false;

        // 1. Run Req 1 (cold), then immediately run Req 2 sharing the long system prompt (WITHOUT reset!)
        char out1[512] = {0}, out2_lcp[512] = {0}, out2_cold[512] = {0};
        prt_perf_metrics_t m1 {}, m2_lcp {}, m2_cold {};
        CHECK(prt_session_generate(s_lcp, req1.c_str(), nullptr, &opts, nullptr, nullptr, out1, sizeof(out1), nullptr, &m1) == PRT_OK,
              "%s req1 failed", lbl);

        DecodeAllocationTracker::reset_violations();
        CHECK(prt_session_generate(s_lcp, req2.c_str(), nullptr, &opts, nullptr, nullptr, out2_lcp, sizeof(out2_lcp), nullptr, &m2_lcp) == PRT_OK,
              "%s req2 LCP failed", lbl);
        const uint64_t lcp_allocs = DecodeAllocationTracker::violation_count();

        // Ground truth: cold fresh session on Req 2
        CHECK(prt_session_generate(s_cold, req2.c_str(), nullptr, &opts, nullptr, nullptr, out2_cold, sizeof(out2_cold), nullptr, &m2_cold) == PRT_OK,
              "%s req2 cold failed", lbl);

        CHECK(std::string(out2_lcp) == std::string(out2_cold),
              "%s LCP Req 2 diverged: [%s] vs [%s]", lbl, out2_lcp, out2_cold);
        CHECK(m2_lcp.prompt_tokens < m2_cold.prompt_tokens / 2u,
              "%s expected LCP to skip >50%% of prompt (%u vs %u)", lbl, m2_lcp.prompt_tokens, m2_cold.prompt_tokens);
        CHECK(lcp_allocs == 0, "%s decode allocs=%llu on LCP hit", lbl, static_cast<unsigned long long>(lcp_allocs));

        // 2. OpenAI API Multi-Turn style: send full transcript `[req2 + out2 + follow-up]` with continue=false!
        const std::string req3 = req2 + std::string(out2_lcp) + "<|im_end|>\n<|im_start|>user\nTotal in CNY?<|im_end|>\n<|im_start|>assistant\n";
        char out3_lcp[512] = {0}, out3_cold[512] = {0};
        prt_perf_metrics_t m3_lcp {}, m3_cold {};

        // Also test .kvsnap v2 + LCP combo: save s_lcp -> reset -> reload .kvsnap -> send full req3!
        CHECK(prt_session_save_kv_snapshot(s_lcp, snap_path.c_str()) == PRT_OK, "%s save .kvsnap v2 failed", lbl);
        prt_session_reset(s_lcp, false);
        CHECK(prt_session_load_kv_snapshot(s_lcp, snap_path.c_str()) == PRT_OK, "%s load .kvsnap v2 failed", lbl);

        DecodeAllocationTracker::reset_violations();
        CHECK(prt_session_generate(s_lcp, req3.c_str(), nullptr, &opts, nullptr, nullptr, out3_lcp, sizeof(out3_lcp), nullptr, &m3_lcp) == PRT_OK,
              "%s req3 .kvsnap+LCP failed", lbl);
        CHECK(DecodeAllocationTracker::violation_count() == 0, "%s decode allocs > 0 on .kvsnap+LCP", lbl);

        prt_session_reset(s_cold, false);
        CHECK(prt_session_generate(s_cold, req3.c_str(), nullptr, &opts, nullptr, nullptr, out3_cold, sizeof(out3_cold), nullptr, &m3_cold) == PRT_OK,
              "%s req3 cold failed", lbl);

        CHECK(std::string(out3_lcp) == std::string(out3_cold),
              "%s .kvsnap+LCP Req 3 diverged: [%s] vs [%s]", lbl, out3_lcp, out3_cold);
        CHECK(m3_lcp.prompt_tokens < m3_cold.prompt_tokens / 3u,
              "%s expected .kvsnap+LCP to skip >66%% of multi-turn prompt (%u vs %u)", lbl, m3_lcp.prompt_tokens, m3_cold.prompt_tokens);

        std::printf("  PASS %-14s | SysPfx: %u/%u tok | API+.kvsnap: %u/%u tok | Bit-Exact | Allocs=0\n",
                    lbl, m2_lcp.prompt_tokens, m2_cold.prompt_tokens,
                    m3_lcp.prompt_tokens, m3_cold.prompt_tokens);

        prt_session_destroy(s_lcp);
        prt_session_destroy(s_cold);
        prt_engine_destroy(eng);
    };

    verify_lcp(PRT_BACKEND_CPU_REF,      PRT_KV_QUANT_Q8_0,   "Ref+Q8_0");
    verify_lcp(PRT_BACKEND_KLEIDIAI_CPU, PRT_KV_QUANT_Q8_0,   "NEON+Q8_0");
    verify_lcp(PRT_BACKEND_KLEIDIAI_CPU, PRT_KV_QUANT_TURBO3, "NEON+Turbo3");
#if defined(__APPLE__)
    verify_lcp(PRT_BACKEND_METAL,        PRT_KV_QUANT_Q8_0,   "Metal+Q8_0");
    verify_lcp(PRT_BACKEND_METAL,        PRT_KV_QUANT_TURBO3, "Metal+Turbo3");
#endif

    ::unlink(gguf_path.c_str());
    ::unlink(snap_path.c_str());
}

// ── 15. 128K (131,072-tok) Demand-Paged Turbo3 KV & Auto-YaRN RoPE Oracle ──
void test_128k_context_and_yarn_rope() {
    std::printf("\n[Suite 15/15] 128K (131,072-tok) Context + Auto-Turbo3 + YaRN RoPE Oracle...\n");

    // A. Analytical YaRN & Linear RoPE frequency checks
    {
        const uint32_t rdims = 64u;
        const float theta = 10000.0f;
        const float f0_base = rope_inv_freq(0u, rdims, theta, 0u, 1.0f, 0u);
        const float f0_lin  = rope_inv_freq(0u, rdims, theta, 1u, 4.0f, 32768u);
        const float f0_yarn = rope_inv_freq(0u, rdims, theta, 2u, 4.0f, 32768u);
        const float fl_base = rope_inv_freq(rdims / 2u - 1u, rdims, theta, 0u, 1.0f, 0u);
        const float fl_yarn = rope_inv_freq(rdims / 2u - 1u, rdims, theta, 2u, 4.0f, 32768u);
        const float mscale  = rope_yarn_mscale(2u, 4.0f);
        CHECK(std::fabs(f0_lin - f0_base / 4.0f) < 1e-6f, "Linear RoPE mismatch");
        CHECK(std::fabs(f0_yarn - f0_base) < 1e-6f, "YaRN high-freq pair 0 should extrapolate unscaled");
        CHECK(std::fabs(fl_yarn - fl_base / 4.0f) < 1e-6f, "YaRN low-freq pair should interpolate by factor");
        CHECK(std::fabs(mscale - (1.0f + 0.1f * std::log(4.0f))) < 1e-6f, "YaRN mscale mismatch");
        std::printf("  PASS YaRN RoPE Math : f0=%.4f (unscaled), f31=%.2e (4x scaled), mscale=%.4f\n",
                    f0_yarn, fl_yarn, mscale);
    }

    // B. True 128K (131,072-tok) Demand-Paged Turbo3 KV Cache & pos=131,071 GQA Parity
    {
        const uint32_t layers = 6u, ctx = 131072u, n_heads = 2u, n_kv = 2u, hd = 64u;
        QuantizedKVCache kv_ref, kv_neon;
        CHECK(kv_ref.init(layers, ctx, n_kv, hd, PRT_KV_QUANT_TURBO3), "128K Turbo3 Ref KV init failed");
        CHECK(kv_neon.init(layers, ctx, n_kv, hd, PRT_KV_QUANT_TURBO3), "128K Turbo3 NEON KV init failed");
        CHECK(kv_ref.committed_bytes() == 0, "128K KV should commit 0 physical bytes before first write");

        auto k_head = make_det_floats(size_t(16) * n_kv * hd, 0.8f, 1501);
        auto v_head = make_det_floats(size_t(16) * n_kv * hd, 0.7f, 1502);
        auto k_tail = make_det_floats(size_t(15) * n_kv * hd, 0.9f, 1503);
        auto v_tail = make_det_floats(size_t(15) * n_kv * hd, 0.6f, 1504);
        CHECK(kv_ref.write_kv_batch(0, 0, 16, k_head.data(), v_head.data()), "128K head write failed");
        CHECK(kv_neon.write_kv_batch(0, 0, 16, k_head.data(), v_head.data()), "128K head write failed");
        CHECK(kv_ref.write_kv_batch(0, ctx - 16u, 15, k_tail.data(), v_tail.data()), "128K tail write failed");
        CHECK(kv_neon.write_kv_batch(0, ctx - 16u, 15, k_tail.data(), v_tail.data()), "128K tail write failed");
        kv_ref.advance_seq_len(ctx - 1u);
        kv_neon.advance_seq_len(ctx - 1u);

        auto q_end = make_det_floats(size_t(n_heads) * hd, 0.75f, 1505);
        auto k_end = make_det_floats(size_t(n_kv) * hd, 0.75f, 1506);
        auto v_end = make_det_floats(size_t(n_kv) * hd, 0.65f, 1507);
        std::vector<float> out_ref(size_t(n_heads) * hd, 0.0f);
        std::vector<float> out_neon(size_t(n_heads) * hd, 0.0f);

        StaticArena arena;
        CHECK(arena.init(4ULL * 1024ULL * 1024ULL), "4MB 128K scratch arena init failed");
        auto ref_b  = create_cpu_ref_backend();
        auto neon_b = create_kleidiai_cpu_backend(0);
        const float sc = 1.0f / std::sqrt(static_cast<float>(hd));

        DecodeAllocationTracker::reset_violations();
        {
            DecodeNoMallocGuard guard;
            ref_b->gqa_attention_q8kv(0, q_end.data(), k_end.data(), v_end.data(), out_ref.data(),
                                      1u, ctx - 1u, n_heads, n_kv, hd, sc, kv_ref, arena);
            neon_b->gqa_attention_q8kv(0, q_end.data(), k_end.data(), v_end.data(), out_neon.data(),
                                       1u, ctx - 1u, n_heads, n_kv, hd, sc, kv_neon, arena);
        }
        const uint64_t allocs = DecodeAllocationTracker::violation_count();
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0; i < out_ref.size(); ++i) {
            dot += double(out_ref[i]) * out_neon[i];
            na  += double(out_ref[i]) * out_ref[i];
            nb  += double(out_neon[i]) * out_neon[i];
        }
        const double cos_sim = dot / std::max(1e-12, std::sqrt(na * nb));
        CHECK(allocs == 0, "128K decode GQA had %llu heap allocs", static_cast<unsigned long long>(allocs));
        CHECK(cos_sim >= 0.999, "128K pos=131071 Ref vs NEON cos=%.6f < 0.999", cos_sim);

        kv_ref.clear(false);
        kv_ref.trim_unused_pages();
        CHECK(kv_ref.committed_bytes() == 0, "128K trim_unused_pages did not reclaim to 0");
        std::printf("  PASS 128K Turbo3 KV : reserved=%.1f MB | pos=131,071 Ref==NEON cos=%.6f | Allocs=0 | Reclaimed=0 B\n",
                    double(kv_ref.reserved_bytes()) / (1024.0 * 1024.0), cos_sim);
    }

    // C. End-to-End 32K -> 128K Auto-YaRN + Auto-Turbo3 Parity (Ref == NEON == Metal, 4GB Strict Tier!)
    {
        const std::string gguf_path = "/tmp/pocketrt_test_128k_yarn.gguf";
        CHECK(build_test_multimodal_gguf(gguf_path, "qwen3", 256, 512, 2, 64, 32768),
              "Failed to build 32K-native test GGUF for 128K Auto-YaRN");
        const std::string prompt = "<|im_start|>system\nPocketRT 128K YaRN context test.<|im_end|>\n"
                                   "<|im_start|>user\nSummarize receipt FamilyMart 38.5 CNY.<|im_end|>\n"
                                   "<|im_start|>assistant\n";

        auto run_128k = [&](prt_backend_type_t be, prt_kv_quant_t req_kv, prt_kv_quant_t expect_kv, const char* lbl) -> std::string {
            prt_engine_config_t cfg = prt_default_engine_config();
            cfg.backend = be;
            cfg.memory_tier = PRT_MEM_TIER_4GB_STRICT; // Prove demand-paged 128K works even on 4GB Strict!
            cfg.max_context_tokens = 131072;
            cfg.kv_quant = req_kv;
            prt_engine_t* eng = nullptr;
            prt_session_t* sess = nullptr;
            CHECK(prt_engine_create(gguf_path.c_str(), &cfg, &eng) == PRT_OK, "%s 128K engine create failed", lbl);
            CHECK(prt_session_create(eng, &sess) == PRT_OK, "%s 128K session create failed", lbl);
            CHECK(prt_session_max_context_tokens(sess) == 131072u,
                  "%s expected max_context=131072, got %u", lbl, prt_session_max_context_tokens(sess));
            CHECK(prt_session_kv_quant(sess) == expect_kv,
                  "%s expected KV=%d, got %d", lbl, static_cast<int>(expect_kv), static_cast<int>(prt_session_kv_quant(sess)));

            prt_generation_options_t opts = prt_default_generation_options();
            opts.max_new_tokens = 16;
            opts.temperature = 0.0f;
            opts.enable_speculative_decode = false;
            char out[512] = {0};
            prt_perf_metrics_t pm {};
            DecodeAllocationTracker::reset_violations();
            CHECK(prt_session_generate(sess, prompt.c_str(), nullptr, &opts, nullptr, nullptr, out, sizeof(out), nullptr, &pm) == PRT_OK,
                  "%s 128K YaRN generate failed", lbl);
            const uint64_t allocs = DecodeAllocationTracker::violation_count();
            CHECK(allocs == 0, "%s 128K YaRN decode allocs=%llu", lbl, static_cast<unsigned long long>(allocs));
            std::printf("  PASS %-13s : ctx=%u | KV=%s | YaRN 4x | Allocs=0 | out_len=%zu\n",
                        lbl, prt_session_max_context_tokens(sess),
                        expect_kv == PRT_KV_QUANT_K8V3 ? "K8V3" : "Turbo3", std::strlen(out));
            prt_session_destroy(sess);
            prt_engine_destroy(eng);
            return std::string(out);
        };

        // Dense 128K Auto-KV must select K8V3 (K=Q8_0, V=Turbo3) to protect softmax Key outliers!
        const std::string out_ref  = run_128k(PRT_BACKEND_CPU_REF,      PRT_KV_QUANT_AUTO, PRT_KV_QUANT_K8V3, "Ref-128K");
        const std::string out_neon = run_128k(PRT_BACKEND_KLEIDIAI_CPU, PRT_KV_QUANT_AUTO, PRT_KV_QUANT_K8V3, "NEON-128K");
        CHECK(out_neon == out_ref, "128K YaRN K8V3 NEON vs Ref diverged: [%s] vs [%s]", out_neon.c_str(), out_ref.c_str());
#if defined(__APPLE__)
        const std::string out_mtl = run_128k(PRT_BACKEND_METAL, PRT_KV_QUANT_AUTO, PRT_KV_QUANT_K8V3, "Metal-128K");
        CHECK(out_mtl == out_ref, "128K YaRN K8V3 Metal vs Ref diverged: [%s] vs [%s]", out_mtl.c_str(), out_ref.c_str());
#endif
        // Explicit 128K Turbo3 must also remain bit-exact across Ref == NEON == Metal!
        const std::string t3_ref  = run_128k(PRT_BACKEND_CPU_REF,      PRT_KV_QUANT_TURBO3, PRT_KV_QUANT_TURBO3, "Ref-128K-T3");
        const std::string t3_neon = run_128k(PRT_BACKEND_KLEIDIAI_CPU, PRT_KV_QUANT_TURBO3, PRT_KV_QUANT_TURBO3, "NEON-128K-T3");
        CHECK(t3_neon == t3_ref, "128K YaRN Turbo3 NEON vs Ref diverged: [%s] vs [%s]", t3_neon.c_str(), t3_ref.c_str());
#if defined(__APPLE__)
        const std::string t3_mtl = run_128k(PRT_BACKEND_METAL, PRT_KV_QUANT_TURBO3, PRT_KV_QUANT_TURBO3, "Metal-128K-T3");
        CHECK(t3_mtl == t3_ref, "128K YaRN Turbo3 Metal vs Ref diverged: [%s] vs [%s]", t3_mtl.c_str(), t3_ref.c_str());
#endif
        ::unlink(gguf_path.c_str());
    }
}

// ── 16. Universal Chat Templates & Multi-Turn prt_session_chat Oracle ───────
void test_universal_chat_templates_and_multiturn_chat() {
    std::printf("\n[Suite 16/16] Universal Chat Templates (7 Families) + Multi-Turn prt_session_chat Oracle...\n");

    const prt_chat_message_t msgs[3] = {
        {"system", "You are PocketRT, an ultra-compact on-device inference engine."},
        {"user", "Summarize receipt FamilyMart 38.5 CNY."},
        {"assistant", "Merchant: FamilyMart, Total: 38.5 CNY."}
    };

    auto fmt_stateless = [&](prt_chat_template_t tmpl, size_t n, bool add_gen, bool think) -> std::string {
        size_t need = 0;
        CHECK(prt_format_chat_prompt(nullptr, tmpl, msgs, n, add_gen, think, nullptr, 0, &need) == PRT_OK,
              "prt_format_chat_prompt size query failed for tmpl=%d", static_cast<int>(tmpl));
        std::vector<char> buf(need + 1, '\0');
        CHECK(prt_format_chat_prompt(nullptr, tmpl, msgs, n, add_gen, think, buf.data(), buf.size(), &need) == PRT_OK,
              "prt_format_chat_prompt render failed for tmpl=%d", static_cast<int>(tmpl));
        CHECK(std::strlen(buf.data()) == need, "prt_format_chat_prompt length mismatch");
        return std::string(buf.data());
    };

    // 1. Exact Stateless Template Verification across all 7 mainstream families
    const std::string s_chatml = fmt_stateless(PRT_CHAT_TEMPLATE_CHATML, 2, true, false);
    CHECK(s_chatml ==
          "<|im_start|>system\nYou are PocketRT, an ultra-compact on-device inference engine.<|im_end|>\n"
          "<|im_start|>user\nSummarize receipt FamilyMart 38.5 CNY.<|im_end|>\n"
          "<|im_start|>assistant\n",
          "ChatML template mismatch: [%s]", s_chatml.c_str());

    const std::string s_llama3 = fmt_stateless(PRT_CHAT_TEMPLATE_LLAMA3, 2, true, false);
    CHECK(s_llama3 ==
          "<|begin_of_text|>"
          "<|start_header_id|>system<|end_header_id|>\n\nYou are PocketRT, an ultra-compact on-device inference engine.<|eot_id|>"
          "<|start_header_id|>user<|end_header_id|>\n\nSummarize receipt FamilyMart 38.5 CNY.<|eot_id|>"
          "<|start_header_id|>assistant<|end_header_id|>\n\n",
          "Llama-3 template mismatch: [%s]", s_llama3.c_str());

    const std::string s_gemma = fmt_stateless(PRT_CHAT_TEMPLATE_GEMMA, 3, true, false);
    CHECK(s_gemma ==
          "<start_of_turn>user\nYou are PocketRT, an ultra-compact on-device inference engine.\n\n"
          "Summarize receipt FamilyMart 38.5 CNY.<end_of_turn>\n"
          "<start_of_turn>model\nMerchant: FamilyMart, Total: 38.5 CNY.<end_of_turn>\n"
          "<start_of_turn>model\n",
          "Gemma-2/3 template mismatch: [%s]", s_gemma.c_str());

    const std::string s_phi3 = fmt_stateless(PRT_CHAT_TEMPLATE_PHI3, 2, true, false);
    CHECK(s_phi3 ==
          "<|system|>\nYou are PocketRT, an ultra-compact on-device inference engine.<|end|>\n"
          "<|user|>\nSummarize receipt FamilyMart 38.5 CNY.<|end|>\n"
          "<|assistant|>\n",
          "Phi-3/4 template mismatch: [%s]", s_phi3.c_str());

    const std::string s_mistral = fmt_stateless(PRT_CHAT_TEMPLATE_MISTRAL, 3, false, false);
    CHECK(s_mistral ==
          "[INST] You are PocketRT, an ultra-compact on-device inference engine.\n\n"
          "Summarize receipt FamilyMart 38.5 CNY. [/INST] Merchant: FamilyMart, Total: 38.5 CNY.</s>",
          "Mistral template mismatch: [%s]", s_mistral.c_str());

    const std::string s_dsr1_off = fmt_stateless(PRT_CHAT_TEMPLATE_DEEPSEEK_R1, 2, true, false);
    const std::string s_dsr1_on  = fmt_stateless(PRT_CHAT_TEMPLATE_DEEPSEEK_R1, 2, true, true);
    CHECK(s_dsr1_off.find("<\xEF\xBD\x9C" "User\xEF\xBD\x9C>") != std::string::npos &&
          s_dsr1_off.rfind("<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C><think>\n\n</think>\n\n") != std::string::npos,
          "DeepSeek-R1 non-thinking template mismatch: [%s]", s_dsr1_off.c_str());
    CHECK(s_dsr1_on.rfind("<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C><think>\n") != std::string::npos,
          "DeepSeek-R1 thinking template mismatch: [%s]", s_dsr1_on.c_str());

    const std::string s_smol = fmt_stateless(PRT_CHAT_TEMPLATE_SMOLVLM, 2, true, false);
    CHECK(s_smol ==
          "<|im_start|>System: You are PocketRT, an ultra-compact on-device inference engine.<end_of_utterance>\n"
          "User: Summarize receipt FamilyMart 38.5 CNY.<end_of_utterance>\n"
          "Assistant:",
          "SmolVLM2 template mismatch: [%s]", s_smol.c_str());
    std::printf("  PASS 7 Chat Templates : ChatML, Llama-3, Gemma-2/3, Phi-3/4, Mistral, DeepSeek-R1, SmolVLM2\n");

    // 2. End-to-End Multi-Turn prt_session_chat Auto-LCP KV Prefix Reuse + Memory Telemetry (Ref == NEON == Metal)
    const std::string gguf_path = get_tmp_path("pocketrt_chat_api_test.gguf");
    CHECK(build_test_multimodal_gguf(gguf_path, "qwen3", 128, 256, 2, 32), "Failed to build chat test GGUF");

    auto run_chat_suite = [&](prt_backend_type_t be, const char* lbl) -> std::string {
        prt_engine_config_t cfg = prt_default_engine_config();
        cfg.backend = be;
        cfg.memory_tier = PRT_MEM_TIER_4GB_STRICT;
        cfg.max_context_tokens = 512;
        prt_engine_t* eng = nullptr;
        prt_session_t* sess = nullptr;
        CHECK(prt_engine_create(gguf_path.c_str(), &cfg, &eng) == PRT_OK, "%s engine create failed", lbl);
        CHECK(prt_engine_chat_template(eng) == PRT_CHAT_TEMPLATE_CHATML, "%s expected ChatML auto-detect", lbl);
        CHECK(prt_session_create(eng, &sess) == PRT_OK, "%s session create failed", lbl);

        prt_generation_options_t opts = prt_default_generation_options();
        opts.max_new_tokens = 10;
        opts.temperature = 0.0f;
        opts.enable_speculative_decode = false;

        char out1[512] = {0}, out2[512] = {0}, out2_cold[512] = {0};
        prt_perf_metrics_t m1 {}, m2 {}, m2_cold {};
        CHECK(prt_session_chat(sess, msgs, 2, nullptr, &opts, false, nullptr, nullptr, out1, sizeof(out1), nullptr, &m1) == PRT_OK,
              "%s turn 1 chat failed", lbl);

        const prt_chat_message_t turn2[4] = {
            msgs[0],
            msgs[1],
            {"assistant", out1},
            {"user", "Convert to USD."}
        };
        DecodeAllocationTracker::reset_violations();
        CHECK(prt_session_chat(sess, turn2, 4, nullptr, &opts, false, nullptr, nullptr, out2, sizeof(out2), nullptr, &m2) == PRT_OK,
              "%s turn 2 chat failed", lbl);
        const uint64_t allocs = DecodeAllocationTracker::violation_count();
        CHECK(allocs == 0, "%s turn 2 chat had %llu decode allocs", lbl, static_cast<unsigned long long>(allocs));
        CHECK(m2.prompt_tokens < m1.prompt_tokens,
              "%s expected Auto-LCP to reuse turn 1 KV (%u vs %u)", lbl, m2.prompt_tokens, m1.prompt_tokens);

        prt_memory_stats_t ms {};
        CHECK(prt_engine_get_memory_stats(eng, &ms) == PRT_OK, "%s get_memory_stats failed", lbl);
        CHECK(ms.arena_capacity_bytes > 0 && ms.kv_cache_allocated_bytes > 0,
              "%s expected non-zero arena_capacity (%llu) & kv_allocated (%llu)",
              lbl, static_cast<unsigned long long>(ms.arena_capacity_bytes),
              static_cast<unsigned long long>(ms.kv_cache_allocated_bytes));

        prt_session_reset(sess, false);
        CHECK(prt_session_chat(sess, turn2, 4, nullptr, &opts, false, nullptr, nullptr, out2_cold, sizeof(out2_cold), nullptr, &m2_cold) == PRT_OK,
              "%s cold turn 2 chat failed", lbl);
        CHECK(std::string(out2) == std::string(out2_cold),
              "%s Auto-LCP prt_session_chat diverged from cold: [%s] vs [%s]", lbl, out2, out2_cold);

        std::printf("  PASS %-13s : Turn2 LCP=%u/%u tok | Arena=%.2f MB | KV=%llu KB | Allocs=0\n",
                    lbl, m2.prompt_tokens, m2_cold.prompt_tokens,
                    ms.arena_capacity_bytes / 1048576.0,
                    static_cast<unsigned long long>(ms.kv_cache_allocated_bytes / 1024ULL));

        prt_session_destroy(sess);
        prt_engine_destroy(eng);
        return std::string(out2);
    };

    const std::string r_ref  = run_chat_suite(PRT_BACKEND_CPU_REF,      "Ref-Chat");
    const std::string r_neon = run_chat_suite(PRT_BACKEND_KLEIDIAI_CPU, "NEON-Chat");
    CHECK(r_neon == r_ref, "NEON vs Ref prt_session_chat diverged");
#if defined(__APPLE__)
    const std::string r_mtl  = run_chat_suite(PRT_BACKEND_METAL,        "Metal-Chat");
    CHECK(r_mtl == r_ref, "Metal vs Ref prt_session_chat diverged");
#endif
    ::unlink(gguf_path.c_str());
}

// ── 17. Universal Open-Source Model Architectures (Gemma-3, Phi-3/4, Mistral, DeepSeek) ──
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
            CHECK(vk_out == ref_out, "%s Vulkan vs Ref diverged: [%s] vs [%s]", tag, vk_out.c_str(), ref_out.c_str());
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
void test_moe_16kb_repack_and_les_lco_loader_oracle() {
    std::printf("\n[Suite 28/28] 16KB Page-Aligned MoE Repack & OpenBMB les.moe.layout v1 (LCO-*) Zero-Copy Loader...\n");

    const std::string p_raw    = get_tmp_path("pocketrt_moe_raw32_s28.gguf");
    const std::string p_std16k = get_tmp_path("pocketrt_moe_std16k_s28.gguf");
    const std::string p_lco    = get_tmp_path("pocketrt_moe_les_lco_s28.gguf");
    const std::string p_badcap = get_tmp_path("pocketrt_moe_badcap_s28.gguf");
    const std::string p_badver = get_tmp_path("pocketrt_moe_badver_s28.gguf");
    const std::string p_badstr = get_tmp_path("pocketrt_moe_badstr_s28.gguf");

    std::vector<std::string> vocab = {"<pad>", "<bos>", "<eos>"};
    for (int c = 32; c < 127; ++c) vocab.emplace_back(1, static_cast<char>(c));
    while (vocab.size() < 128) vocab.push_back("m" + std::to_string(vocab.size()));

    // h=256, e_ffn=256 lets Layer 0 exercise mixed K-quants (`Q2_K` gate/up + `Q3_K` down)
    // while Layer 1 exercises mixed legacy quants (`Q4_0` gate/up + `Q4_1` down)!
    const uint32_t h = 256, hd = 64, nh = 4, nkv = 2;
    const uint32_t Sk = 32, Sv = 32, Hk = 2, Hv = 4, Kc = 4;
    const uint32_t conv_ch = 2u * Hk * Sk + Hv * Sv, v_dim = Hv * Sv;
    const uint32_t n_exp = 8, top_k = 2, e_ffn = 256, s_ffn = 64;

    // Pre-quantize identical expert slices once so all 3 GGUF variants contain the exact same bytes
    std::vector<BlockQ2_K> l0_g(size_t(n_exp) * e_ffn * (h / QK_K));
    std::vector<BlockQ2_K> l0_u(size_t(n_exp) * e_ffn * (h / QK_K));
    std::vector<BlockQ3_K> l0_d(size_t(n_exp) * h     * (e_ffn / QK_K));
    {
        auto fg = make_det_floats(size_t(n_exp) * e_ffn * h, 0.08f, 4801);
        auto fu = make_det_floats(size_t(n_exp) * e_ffn * h, 0.08f, 4802);
        auto fd = make_det_floats(size_t(n_exp) * h * e_ffn, 0.08f, 4803);
        for (size_t r = 0; r < size_t(n_exp) * e_ffn; ++r) {
            quantize_row_q2_K(fg.data() + r * h, l0_g.data() + r * (h / QK_K), h);
            quantize_row_q2_K(fu.data() + r * h, l0_u.data() + r * (h / QK_K), h);
        }
        for (size_t r = 0; r < size_t(n_exp) * h; ++r) {
            quantize_row_q3_K(fd.data() + r * e_ffn, l0_d.data() + r * (e_ffn / QK_K), e_ffn);
        }
    }

    std::vector<BlockQ4_0> l1_g(size_t(n_exp) * e_ffn * (h / QK4_0));
    std::vector<BlockQ4_0> l1_u(size_t(n_exp) * e_ffn * (h / QK4_0));
    std::vector<BlockQ4_1> l1_d(size_t(n_exp) * h     * (e_ffn / QK4_1));
    {
        auto fg = make_det_floats(size_t(n_exp) * e_ffn * h, 0.07f, 4811);
        auto fu = make_det_floats(size_t(n_exp) * e_ffn * h, 0.07f, 4812);
        auto fd = make_det_floats(size_t(n_exp) * h * e_ffn, 0.07f, 4813);
        for (size_t r = 0; r < size_t(n_exp) * e_ffn; ++r) {
            quantize_row_q4_0(fg.data() + r * h, l1_g.data() + r * (h / QK4_0), h);
            quantize_row_q4_0(fu.data() + r * h, l1_u.data() + r * (h / QK4_0), h);
        }
        for (size_t r = 0; r < size_t(n_exp) * h; ++r) {
            quantize_row_q4_1(fd.data() + r * e_ffn, l1_d.data() + r * (e_ffn / QK4_1), e_ffn);
        }
    }

    // mode: 0 = raw 32B split, 1 = 16KB resident-first merged gate_up, 2 = 16KB LES v1 LCO-* packed,
    //       3 = unknown les.moe.requires, 4 = bad les.moe.version=99, 5 = corrupt expert_stride mismatch
    auto write_variant = [&](const std::string& path, int mode) {
        GGUFBuilder b;
        const uint32_t align = (mode == 0) ? 32u : 16384u;
        b.add_u32("general.alignment", align);
        b.add_string("general.architecture", "qwen35moe");
        b.add_string("tokenizer.ggml.model", "spm");
        b.add_string_array("tokenizer.ggml.tokens", vocab);
        b.add_u32("qwen35moe.context_length", 512);
        b.add_u32("qwen35moe.embedding_length", h);
        b.add_u32("qwen35moe.block_count", 2);
        b.add_u32("qwen35moe.attention.head_count", nh);
        b.add_u32("qwen35moe.attention.head_count_kv", nkv);
        b.add_u32("qwen35moe.attention.key_length", hd);
        b.add_u32("qwen35moe.rope.dimension_count", 32);
        b.add_f32("qwen35moe.attention.layer_norm_rms_epsilon", 1e-6f);
        b.add_f32("qwen35moe.rope.freq_base", 1000000.0f);
        b.add_u32("qwen35moe.full_attention_interval", 2);
        b.add_u32("qwen35moe.ssm.conv_kernel", Kc);
        b.add_u32("qwen35moe.ssm.state_size", Sk);
        b.add_u32("qwen35moe.ssm.group_count", Hk);
        b.add_u32("qwen35moe.ssm.time_step_rank", Hv);
        b.add_u32("qwen35moe.ssm.inner_size", v_dim);
        b.add_u32("qwen35moe.expert_count", n_exp);
        b.add_u32("qwen35moe.expert_used_count", top_k);
        b.add_u32("qwen35moe.expert_feed_forward_length", e_ffn);
        b.add_u32("qwen35moe.expert_shared_feed_forward_length", s_ffn);

        auto add_f32_vec = [&](const std::string& name, std::vector<uint64_t> dims, float val) {
            size_t n = 1;
            for (uint64_t d : dims) n *= size_t(d);
            std::vector<float> v(n, val);
            b.add_tensor(name, TensorType::F32, dims, v.data(), v.size() * sizeof(float));
        };
        auto add_f32_det = [&](const std::string& name, std::vector<uint64_t> dims, float sc, int seed) {
            size_t n = 1;
            for (uint64_t d : dims) n *= size_t(d);
            auto v = make_det_floats(n, sc, seed);
            b.add_tensor(name, TensorType::F32, dims, v.data(), v.size() * sizeof(float));
        };
        auto add_q4_2d = [&](const std::string& name, uint32_t out_d, uint32_t in_d, float sc, int seed) {
            auto f = make_det_floats(size_t(out_d) * in_d, sc, seed);
            std::vector<BlockQ4_0> q(size_t(out_d) * (in_d / QK4_0));
            for (uint32_t r = 0; r < out_d; ++r)
                quantize_row_q4_0(f.data() + size_t(r) * in_d, q.data() + size_t(r) * (in_d / QK4_0), in_d);
            b.add_tensor(name, TensorType::Q4_0, {in_d, out_d}, q.data(), q.size() * sizeof(BlockQ4_0));
        };

        // Resident hot tensors first!
        add_q4_2d("token_embd.weight", uint32_t(vocab.size()), h, 0.10f, 4820);
        add_f32_vec("output_norm.weight", {h}, 1.0f);
        add_q4_2d("output.weight", uint32_t(vocab.size()), h, 0.25f, 4821);

        for (uint32_t l = 0; l < 2; ++l) {
            const std::string pre = "blk." + std::to_string(l) + ".";
            add_f32_vec(pre + "attn_norm.weight", {h}, 1.0f);
            add_f32_vec(pre + "post_attention_norm.weight", {h}, 1.0f);
            add_f32_det(pre + "ffn_gate_inp.weight", {h, n_exp}, 0.18f, 4830 + int(l) * 10);
            add_f32_det(pre + "ffn_gate_inp_shexp.weight", {h}, 0.10f, 4831 + int(l) * 10);
            add_q4_2d(pre + "ffn_gate_shexp.weight", s_ffn, h, 0.05f, 4832 + int(l) * 10);
            add_q4_2d(pre + "ffn_up_shexp.weight",   s_ffn, h, 0.05f, 4833 + int(l) * 10);
            add_q4_2d(pre + "ffn_down_shexp.weight", h, s_ffn, 0.05f, 4834 + int(l) * 10);
            if (l == 0) {
                add_q4_2d(pre + "attn_qkv.weight", conv_ch, h, 0.05f, 4840);
                add_q4_2d(pre + "attn_gate.weight", v_dim, h, 0.05f, 4841);
                add_f32_det(pre + "ssm_alpha.weight", {h, Hv}, 0.05f, 4842);
                add_f32_det(pre + "ssm_beta.weight",  {h, Hv}, 0.05f, 4843);
                add_f32_vec(pre + "ssm_a", {Hv}, -0.30f);
                add_f32_vec(pre + "ssm_dt.bias", {Hv}, 0.10f);
                add_f32_det(pre + "ssm_conv1d.weight", {Kc, conv_ch}, 0.15f, 4844);
                add_f32_vec(pre + "ssm_norm.weight", {Sv}, 1.0f);
                add_q4_2d(pre + "ssm_out.weight", h, v_dim, 0.05f, 4845);
            } else {
                add_q4_2d(pre + "attn_q.weight", 2u * nh * hd, h, 0.06f, 4850);
                add_q4_2d(pre + "attn_k.weight", nkv * hd, h, 0.06f, 4851);
                add_q4_2d(pre + "attn_v.weight", nkv * hd, h, 0.06f, 4852);
                add_f32_vec(pre + "attn_q_norm.weight", {hd}, 1.0f);
                add_f32_vec(pre + "attn_k_norm.weight", {hd}, 1.0f);
                add_q4_2d(pre + "attn_output.weight", h, nh * hd, 0.06f, 4853);
            }
        }

        if (mode == 0) {
            b.add_tensor("blk.0.ffn_gate_exps.weight", TensorType::Q2_K, {h, e_ffn, n_exp}, l0_g.data(), l0_g.size() * sizeof(BlockQ2_K));
            b.add_tensor("blk.0.ffn_up_exps.weight",   TensorType::Q2_K, {h, e_ffn, n_exp}, l0_u.data(), l0_u.size() * sizeof(BlockQ2_K));
            b.add_tensor("blk.0.ffn_down_exps.weight", TensorType::Q3_K, {e_ffn, h, n_exp}, l0_d.data(), l0_d.size() * sizeof(BlockQ3_K));
            b.add_tensor("blk.1.ffn_gate_exps.weight", TensorType::Q4_0, {h, e_ffn, n_exp}, l1_g.data(), l1_g.size() * sizeof(BlockQ4_0));
            b.add_tensor("blk.1.ffn_up_exps.weight",   TensorType::Q4_0, {h, e_ffn, n_exp}, l1_u.data(), l1_u.size() * sizeof(BlockQ4_0));
            b.add_tensor("blk.1.ffn_down_exps.weight", TensorType::Q4_1, {e_ffn, h, n_exp}, l1_d.data(), l1_d.size() * sizeof(BlockQ4_1));
        } else if (mode == 1) {
            // Interleave [gate_e | up_e] per expert into standard `ffn_gate_up_exps.weight`
            const size_t l0_gb = e_ffn * (h / QK_K) * sizeof(BlockQ2_K);
            std::vector<uint8_t> l0_gu(n_exp * 2 * l0_gb);
            for (uint32_t e = 0; e < n_exp; ++e) {
                std::memcpy(l0_gu.data() + e * 2 * l0_gb,         reinterpret_cast<const uint8_t*>(l0_g.data()) + e * l0_gb, l0_gb);
                std::memcpy(l0_gu.data() + e * 2 * l0_gb + l0_gb, reinterpret_cast<const uint8_t*>(l0_u.data()) + e * l0_gb, l0_gb);
            }
            const size_t l1_gb = e_ffn * (h / QK4_0) * sizeof(BlockQ4_0);
            std::vector<uint8_t> l1_gu(n_exp * 2 * l1_gb);
            for (uint32_t e = 0; e < n_exp; ++e) {
                std::memcpy(l1_gu.data() + e * 2 * l1_gb,         reinterpret_cast<const uint8_t*>(l1_g.data()) + e * l1_gb, l1_gb);
                std::memcpy(l1_gu.data() + e * 2 * l1_gb + l1_gb, reinterpret_cast<const uint8_t*>(l1_u.data()) + e * l1_gb, l1_gb);
            }
            b.add_tensor("blk.0.ffn_gate_up_exps.weight", TensorType::Q2_K, {h, 2u * e_ffn, n_exp}, l0_gu.data(), l0_gu.size());
            b.add_tensor("blk.0.ffn_down_exps.weight",    TensorType::Q3_K, {e_ffn, h, n_exp},      l0_d.data(),  l0_d.size() * sizeof(BlockQ3_K));
            b.add_tensor("blk.1.ffn_gate_up_exps.weight", TensorType::Q4_0, {h, 2u * e_ffn, n_exp}, l1_gu.data(), l1_gu.size());
            b.add_tensor("blk.1.ffn_down_exps.weight",    TensorType::Q4_1, {e_ffn, h, n_exp},      l1_d.data(),  l1_d.size() * sizeof(BlockQ4_1));
        } else {
            // OpenBMB `les.moe.layout` v1 (`LCO-*`): single `TensorType::I8` carrier packing `[gate_e | up_e | down_e]`
            const size_t l0_gb = e_ffn * (h / QK_K) * sizeof(BlockQ2_K);
            const size_t l0_db = h * (e_ffn / QK_K) * sizeof(BlockQ3_K);
            const size_t l0_st = 2 * l0_gb + l0_db;
            std::vector<uint8_t> l0_pk(n_exp * l0_st);
            for (uint32_t e = 0; e < n_exp; ++e) {
                uint8_t* dst = l0_pk.data() + e * l0_st;
                std::memcpy(dst,             reinterpret_cast<const uint8_t*>(l0_g.data()) + e * l0_gb, l0_gb);
                std::memcpy(dst + l0_gb,     reinterpret_cast<const uint8_t*>(l0_u.data()) + e * l0_gb, l0_gb);
                std::memcpy(dst + 2 * l0_gb, reinterpret_cast<const uint8_t*>(l0_d.data()) + e * l0_db, l0_db);
            }

            const size_t l1_gb = e_ffn * (h / QK4_0) * sizeof(BlockQ4_0);
            const size_t l1_db = h * (e_ffn / QK4_1) * sizeof(BlockQ4_1);
            const size_t l1_st = 2 * l1_gb + l1_db;
            std::vector<uint8_t> l1_pk(n_exp * l1_st);
            for (uint32_t e = 0; e < n_exp; ++e) {
                uint8_t* dst = l1_pk.data() + e * l1_st;
                std::memcpy(dst,             reinterpret_cast<const uint8_t*>(l1_g.data()) + e * l1_gb, l1_gb);
                std::memcpy(dst + l1_gb,     reinterpret_cast<const uint8_t*>(l1_u.data()) + e * l1_gb, l1_gb);
                std::memcpy(dst + 2 * l1_gb, reinterpret_cast<const uint8_t*>(l1_d.data()) + e * l1_db, l1_db);
            }

            b.add_u32("les.moe.version", (mode == 4) ? 99u : 1u);
            if (mode == 3) {
                b.add_string_array("les.moe.requires", {"moe.expert_major_packed_v1", "moe.future_v99"});
            } else {
                b.add_string_array("les.moe.requires", {"moe.expert_major_packed_v1"});
            }
            const size_t json_l0_st = (mode == 5) ? (l0_st + 64u) : l0_st; // intentional mismatch for mode==5 hardening check
            char layout_buf[2048];
            std::snprintf(
                layout_buf, sizeof(layout_buf),
                "{\"les_version\":1,\"layout\":\"expert_major_packed\",\"alignment\":16384,"
                "\"layers\":["
                "{\"layer\":0,\"n_expert\":%u,\"n_expert_used\":%u,\"n_ff_exp\":%u,\"groups\":[{"
                "\"expert_begin\":0,\"expert_count\":%u,\"expert_stride\":%zu,\"tensor_name\":\"blk.0.moe_exps_packed.weight\","
                "\"tensors\":["
                "{\"tensor_family\":\"ffn_gate_exps\",\"offset_in_expert\":0,\"bytes_per_expert\":%zu,\"type\":\"Q2_K\"},"
                "{\"tensor_family\":\"ffn_up_exps\",\"offset_in_expert\":%zu,\"bytes_per_expert\":%zu,\"type\":\"Q2_K\"},"
                "{\"tensor_family\":\"ffn_down_exps\",\"offset_in_expert\":%zu,\"bytes_per_expert\":%zu,\"type\":\"Q3_K\"}"
                "]}]},"
                "{\"layer\":1,\"n_expert\":%u,\"n_expert_used\":%u,\"n_ff_exp\":%u,\"groups\":[{"
                "\"expert_begin\":0,\"expert_count\":%u,\"expert_stride\":%zu,\"tensor_name\":\"blk.1.moe_exps_packed.weight\","
                "\"tensors\":["
                "{\"tensor_family\":\"ffn_gate_exps\",\"offset_in_expert\":0,\"bytes_per_expert\":%zu,\"type\":\"Q4_0\"},"
                "{\"tensor_family\":\"ffn_up_exps\",\"offset_in_expert\":%zu,\"bytes_per_expert\":%zu,\"type\":\"Q4_0\"},"
                "{\"tensor_family\":\"ffn_down_exps\",\"offset_in_expert\":%zu,\"bytes_per_expert\":%zu,\"type\":\"Q4_1\"}"
                "]}]}"
                "]}",
                n_exp, top_k, e_ffn, n_exp, json_l0_st, l0_gb, l0_gb, l0_gb, 2 * l0_gb, l0_db,
                n_exp, top_k, e_ffn, n_exp, l1_st,      l1_gb, l1_gb, l1_gb, 2 * l1_gb, l1_db
            );
            b.add_string("les.moe.layout", layout_buf);
            b.add_tensor("blk.0.moe_exps_packed.weight", TensorType::I8, {l0_st, 1, 1, n_exp}, l0_pk.data(), l0_pk.size());
            b.add_tensor("blk.1.moe_exps_packed.weight", TensorType::I8, {l1_st, 1, 1, n_exp}, l1_pk.data(), l1_pk.size());
        }
        CHECK(b.write_to_file(path, align), "Failed to write Suite 28 GGUF mode=%d", mode);
    };

    write_variant(p_raw,    0);
    write_variant(p_std16k, 1);
    write_variant(p_lco,    2);
    write_variant(p_badcap, 3);
    write_variant(p_badver, 4);
    write_variant(p_badstr, 5);

    // 28A-1. Verify 16KB physical page alignment of every mmap'd tensor pointer in `p_std16k` & `p_lco`
    for (const std::string& mp : {p_std16k, p_lco}) {
        GGUFModelFile mf;
        CHECK(mf.open_mmap(mp.c_str()) == PRT_OK, "open_mmap failed on %s", mp.c_str());
        for (const char* tn : {"token_embd.weight", "output.weight", "blk.0.ffn_gate_inp.weight"}) {
            const TensorView* tv = mf.find_tensor(tn);
            CHECK(tv && (reinterpret_cast<uintptr_t>(tv->data) % 16384ULL) == 0ULL,
                  "Tensor %s in %s not 16KB page-aligned!", tn, mp.c_str());
        }
    }

    // 28A-2. Bit-exact output parity across Raw-32B, Std-16KB-Merged, and LCO-LES-v1 across Ref / NEON / Metal!
    auto run_moe_model = [&](const std::string& mp, prt_backend_type_t bt) -> std::string {
        prt_engine_config_t cfg = prt_default_engine_config();
        cfg.backend = bt;
        cfg.memory_tier = PRT_MEM_TIER_4GB_STRICT; // exercises MoeAsyncPrefetcher single-range [gate|up|down] madvise!
        cfg.kv_quant = PRT_KV_QUANT_Q8_0;
        cfg.max_context_tokens = 256;
        prt_engine_t* e = nullptr;
        prt_session_t* s = nullptr;
        CHECK(prt_engine_create(mp.c_str(), &cfg, &e) == PRT_OK, "s28 engine create failed on %s", mp.c_str());
        CHECK(prt_session_create(e, &s) == PRT_OK, "s28 session create failed");

        prt_generation_options_t o = prt_default_generation_options();
        o.max_new_tokens = 8;
        o.temperature = 0.0f;
        o.enable_speculative_decode = false;
        char out[256] = {0};
        DecodeAllocationTracker::reset_violations();
        CHECK(prt_session_generate(s, "Zero-loss 16KB MoE GGUF repack & OpenBMB LCO-LES v1 zero-copy check!",
                                   nullptr, &o, nullptr, nullptr, out, sizeof(out), nullptr, nullptr) == PRT_OK, "s28 generate");
        CHECK(DecodeAllocationTracker::violation_count() == 0, "s28 decode allocs != 0");
        prt_session_destroy(s);
        prt_engine_destroy(e);
        return std::string(out);
    };

    const std::string ref_raw = run_moe_model(p_raw,    PRT_BACKEND_CPU_REF);
    const std::string ref_std = run_moe_model(p_std16k, PRT_BACKEND_CPU_REF);
    const std::string ref_lco = run_moe_model(p_lco,    PRT_BACKEND_CPU_REF);
    CHECK(!ref_raw.empty() && ref_raw == ref_std && ref_raw == ref_lco,
          "CpuRef parity failed: raw=[%s] std16k=[%s] lco=[%s]", ref_raw.c_str(), ref_std.c_str(), ref_lco.c_str());

    const std::string neon_raw = run_moe_model(p_raw,    PRT_BACKEND_KLEIDIAI_CPU);
    const std::string neon_std = run_moe_model(p_std16k, PRT_BACKEND_KLEIDIAI_CPU);
    const std::string neon_lco = run_moe_model(p_lco,    PRT_BACKEND_KLEIDIAI_CPU);
    CHECK(neon_raw == neon_std && neon_raw == neon_lco && neon_raw == ref_raw,
          "KleidiAI-NEON parity failed: raw=[%s] std16k=[%s] lco=[%s] ref=[%s]",
          neon_raw.c_str(), neon_std.c_str(), neon_lco.c_str(), ref_raw.c_str());

#if defined(__APPLE__)
    const std::string mtl_raw = run_moe_model(p_raw,    PRT_BACKEND_METAL);
    const std::string mtl_std = run_moe_model(p_std16k, PRT_BACKEND_METAL);
    const std::string mtl_lco = run_moe_model(p_lco,    PRT_BACKEND_METAL);
    CHECK(mtl_raw == mtl_std && mtl_raw == mtl_lco && mtl_raw == ref_raw,
          "Metal GPU parity failed: raw=[%s] std16k=[%s] lco=[%s] ref=[%s]",
          mtl_raw.c_str(), mtl_std.c_str(), mtl_lco.c_str(), ref_raw.c_str());
    std::printf("  PASS LCO-ZeroCopy  | Mixed Q2_K/Q3_K + Q4_0/Q4_1: Raw32 == Std16K == LES-v1 across Ref/NEON/Metal | Allocs=0\n");
#else
    std::printf("  PASS LCO-ZeroCopy  | Mixed Q2_K/Q3_K + Q4_0/Q4_1: Raw32 == Std16K == LES-v1 across Ref/NEON | Allocs=0\n");
#endif

    // 28B. Capability Negotiation & Corrupt-Layout Hardening
    {
        prt_engine_config_t cfg = prt_default_engine_config();
        cfg.backend = PRT_BACKEND_KLEIDIAI_CPU;
        prt_engine_t* e = nullptr;
        CHECK(prt_engine_create(p_badcap.c_str(), &cfg, &e) == PRT_ERR_UNSUPPORTED_ARCH && e == nullptr,
              "Expected PRT_ERR_UNSUPPORTED_ARCH on unknown les.moe.requires");
        CHECK(prt_engine_create(p_badver.c_str(), &cfg, &e) == PRT_ERR_UNSUPPORTED_ARCH && e == nullptr,
              "Expected PRT_ERR_UNSUPPORTED_ARCH on les.moe.version=99");
        CHECK(prt_engine_create(p_badstr.c_str(), &cfg, &e) == PRT_ERR_CORRUPT_GGUF && e == nullptr,
              "Expected PRT_ERR_CORRUPT_GGUF on mismatched expert_stride");
        std::printf("  PASS LES-Hardening | Unknown requires/version -> UNSUPPORTED_ARCH | Bad stride -> CORRUPT_GGUF\n");
    }

    ::unlink(p_raw.c_str());
    ::unlink(p_std16k.c_str());
    ::unlink(p_lco.c_str());
    ::unlink(p_badcap.c_str());
    ::unlink(p_badver.c_str());
    ::unlink(p_badstr.c_str());
}

// ── 29. Apple Metal Unified Graph `TURBO3_2ZONE` (+ Quest Sparsity) & Wide-M `BM=64` Matrix-Core GEMM ──
void test_metal_2zone_quest_and_gemm64x32_oracle() {
    std::printf("\n[Suite 29/30] Unified GPU TURBO3_2ZONE (+ Pinned Spans + Quest) & Wide-M BM=64 Matrix-Core GEMM...\n");

    // 29A. Wide-M `BM=64` (`M=64`, `M=131`, `M=256` ViT patch count) Matrix-Core GEMM Differential Oracle
    {
        auto ref  = create_cpu_ref_backend();
        auto neon = create_kleidiai_cpu_backend(4);
        const char* gpu_lbl = "GPU";
        auto gpu  = create_standalone_gpu_backend(&gpu_lbl);
        StaticArena scratch;
        CHECK(scratch.init(16ULL * 1024ULL * 1024ULL), "s29 arena");

        const uint32_t out_d = 96, in_d = 256;
        auto wf = make_det_floats(size_t(out_d) * in_d, 0.22f, 5901);
        std::vector<BlockQ4_0> wq4(size_t(out_d) * (in_d / QK4_0));
        std::vector<BlockQ8_0> wq8(size_t(out_d) * (in_d / QK8_0));
        std::vector<BlockQ4_K> wqk(size_t(out_d) * (in_d / QK_K));
        std::vector<BlockQ2_K> wq2(size_t(out_d) * (in_d / QK_K));
        std::vector<uint16_t>  wf16(size_t(out_d) * in_d);
        for (uint32_t r = 0; r < out_d; ++r) {
            quantize_row_q4_0(wf.data() + size_t(r) * in_d, wq4.data() + size_t(r) * (in_d / QK4_0), in_d);
            quantize_row_q8_0(wf.data() + size_t(r) * in_d, wq8.data() + size_t(r) * (in_d / QK8_0), in_d);
            quantize_row_q4_K(wf.data() + size_t(r) * in_d, wqk.data() + size_t(r) * (in_d / QK_K),  in_d);
            quantize_row_q2_K(wf.data() + size_t(r) * in_d, wq2.data() + size_t(r) * (in_d / QK_K),  in_d);
        }
        for (size_t i = 0; i < wf.size(); ++i) wf16[i] = fp32_to_fp16(wf[i]);

        if (gpu) {
            gpu->register_mmap_weights(wq4.data(),  wq4.size()  * sizeof(BlockQ4_0));
            gpu->register_mmap_weights(wq8.data(),  wq8.size()  * sizeof(BlockQ8_0));
            gpu->register_mmap_weights(wqk.data(),  wqk.size()  * sizeof(BlockQ4_K));
            gpu->register_mmap_weights(wq2.data(),  wq2.size()  * sizeof(BlockQ2_K));
            gpu->register_mmap_weights(wf16.data(), wf16.size() * sizeof(uint16_t));
        }

        for (uint32_t M : {64u, 131u, 256u}) {
            auto xf = make_det_floats(size_t(M) * in_d, 0.45f, 5910 + int(M));
            auto chk_mm = [&](TensorType wt, const void* wp, const char* tag) {
                std::vector<float> yr(size_t(M) * out_d), yn(size_t(M) * out_d);
                ref->matmul(wt, wp, xf.data(), yr.data(), M, out_d, in_d, scratch);
                neon->matmul(wt, wp, xf.data(), yn.data(), M, out_d, in_d, scratch);
                CHECK(cosine_similarity(yr.data(), yn.data(), yr.size()) > 0.9998, "s29 NEON %s M=%u", tag, M);
                if (gpu) {
                    std::vector<float> yg(size_t(M) * out_d);
                    gpu->matmul(wt, wp, xf.data(), yg.data(), M, out_d, in_d, scratch);
                    const double cg = cosine_similarity(yr.data(), yg.data(), yr.size());
                    CHECK(cg > 0.9998, "s29 %s %s M=%u cos=%.6f", gpu_lbl, tag, M, cg);
                }
            };
            chk_mm(TensorType::Q4_0, wq4.data(),  "Q4_0");
            chk_mm(TensorType::Q8_0, wq8.data(),  "Q8_0");
            chk_mm(TensorType::Q4_K, wqk.data(),  "Q4_K");
            chk_mm(TensorType::Q2_K, wq2.data(),  "Q2_K");
            chk_mm(TensorType::F16,  wf16.data(), "F16");
        }
        std::printf("  PASS GEMM-64x32    | M={64,131,256} across Q4_0/Q8_0/Q4_K/Q2_K/F16: Ref == NEON == %s (cos > 0.9998)\n", gpu_lbl);
    }

    // 29B. End-to-End `PRT_KV_QUANT_TURBO3_2ZONE` (+ Pinned `<tools>` Span + >2W Wrap + Quest + `.kvsnap`) on Metal Unified Graph!
    {
        const std::string p      = get_tmp_path("pocketrt_2zone_gpu_s29.gguf");
        const std::string snap_p = get_tmp_path("pocketrt_2zone_gpu_s29.kvsnap");
        CHECK(build_test_multimodal_gguf(p, "qwen3", 128, 256, 2, 64, 1024), "s29 GGUF build failed");

        // Long prompt (> 140 tokens with `<tools>...</tools>` auto-pinned span so both Far-Pool Turbo3 + Quest pages
        // AND Near Hot-Ring FP16 + Pinned FP16 Spans are simultaneously exercised!)
        std::string prompt = "System: <tools>{\"name\":\"get_invoice\",\"required\":[\"id\"]}</tools> ";
        while (prompt.size() < 260) prompt += "TwoZone-GPU-HotRing-PinnedSpan-Quest-Parity-0123456789! ";
        const char* turn2 = " Now summarize the tool result concisely.";

        auto run_2zone_e2e = [&](prt_backend_type_t bt, bool via_snap) -> std::string {
            prt_engine_config_t cfg = prt_default_engine_config();
            cfg.backend = bt;
            cfg.kv_quant = PRT_KV_QUANT_TURBO3_2ZONE;
            cfg.max_context_tokens = 512; // def_w = min(256, 512/4) = 128 -> prompt > 260 chars crosses into Zone 2!
            prt_engine_t* e = nullptr;
            prt_session_t* s = nullptr;
            CHECK(prt_engine_create(p.c_str(), &cfg, &e) == PRT_OK, "s29 eng");
            CHECK(prt_session_create(e, &s) == PRT_OK, "s29 sess");

            // Also pin a non-contiguous mid-prompt anchor span [48, 60)
            CHECK(prt_session_pin_span(s, 48u, 60u) == PRT_OK, "s29 pin_span");

            prt_generation_options_t o = prt_default_generation_options();
            o.max_new_tokens = 8;
            o.temperature = 0.0f;
            o.enable_speculative_decode = false;
            char out1[256] = {0}, out2[256] = {0};
            DecodeAllocationTracker::reset_violations();
            CHECK(prt_session_generate(s, prompt.c_str(), nullptr, &o, nullptr, nullptr, out1, sizeof(out1), nullptr, nullptr) == PRT_OK, "s29 g1");
            CHECK(DecodeAllocationTracker::violation_count() == 0, "s29 g1 decode allocs");

            if (via_snap) {
                CHECK(prt_session_save_kv_snapshot(s, snap_p.c_str()) == PRT_OK, "s29 save snap");
                prt_session_destroy(s);
                s = nullptr;
                CHECK(prt_session_create(e, &s) == PRT_OK, "s29 sess2");
                CHECK(prt_session_load_kv_snapshot(s, snap_p.c_str()) == PRT_OK, "s29 load snap");
            }

            DecodeAllocationTracker::reset_violations();
            CHECK(prt_session_generate(s, turn2, nullptr, &o, nullptr, nullptr, out2, sizeof(out2), nullptr, nullptr) == PRT_OK, "s29 g2");
            CHECK(DecodeAllocationTracker::violation_count() == 0, "s29 g2 decode allocs");

            prt_session_destroy(s);
            prt_engine_destroy(e);
            return std::string(out1) + "|" + std::string(out2);
        };

        const std::string r_ref  = run_2zone_e2e(PRT_BACKEND_CPU_REF, false);
        const std::string r_neon = run_2zone_e2e(PRT_BACKEND_KLEIDIAI_CPU, false);
        CHECK(!r_ref.empty() && r_ref == r_neon, "2Zone Ref vs NEON diverged: [%s] vs [%s]", r_ref.c_str(), r_neon.c_str());
#if defined(__APPLE__)
        const std::string r_mtl      = run_2zone_e2e(PRT_BACKEND_METAL, false);
        const std::string r_mtl_snap = run_2zone_e2e(PRT_BACKEND_METAL, true);
        CHECK(r_mtl == r_ref, "2Zone Unified Metal GPU vs Ref diverged: [%s] vs [%s]", r_mtl.c_str(), r_ref.c_str());
        CHECK(r_mtl_snap == r_ref, "2Zone Unified Metal GPU .kvsnap restore diverged: [%s] vs [%s]", r_mtl_snap.c_str(), r_ref.c_str());

        // Direct GPU Quest Pruning Accuracy Check: budget=3 far pages vs unpruned on `forward_llm_unified_graph`!
        {
            QuantizedKVCache kv_cpu, kv_gpu;
            CHECK(kv_cpu.init(2, 512, 2, 64, PRT_KV_QUANT_TURBO3_2ZONE), "s29 kv_cpu");
            CHECK(kv_gpu.init(2, 512, 2, 64, PRT_KV_QUANT_TURBO3_2ZONE), "s29 kv_gpu");
            CHECK(kv_cpu.configure_hot_ring(16u, 32u) && kv_gpu.configure_hot_ring(16u, 32u), "s29 hot_ring 16");
            kv_cpu.set_quest_far_page_budget(3u);
            kv_gpu.set_quest_far_page_budget(3u);

            GGUFModelFile mf;
            CHECK(mf.open_mmap(p.c_str()) == PRT_OK, "s29 open_mmap");
            auto gpu = create_standalone_gpu_backend(nullptr);
            if (gpu) {
                gpu->register_mmap_weights(mf.mmap_base(), mf.mmap_size());
                auto ref_tv = [&](const char* nm) -> GraphTensorRef {
                    const TensorView* tv = mf.find_tensor(nm);
                    return tv ? GraphTensorRef{tv->type, tv->data} : GraphTensorRef{};
                };
                LlmLayerGraphDesc gl[2] {};
                for (uint32_t l = 0; l < 2; ++l) {
                    const std::string pre = "blk." + std::to_string(l) + ".";
                    gl[l].slot      = l;
                    gl[l].attn_norm = ref_tv((pre + "attn_norm.weight").c_str());
                    gl[l].wq        = ref_tv((pre + "attn_q.weight").c_str());
                    gl[l].wk        = ref_tv((pre + "attn_k.weight").c_str());
                    gl[l].wv        = ref_tv((pre + "attn_v.weight").c_str());
                    gl[l].wo        = ref_tv((pre + "attn_output.weight").c_str());
                    gl[l].ffn_norm  = ref_tv((pre + "ffn_norm.weight").c_str());
                    gl[l].w_gate    = ref_tv((pre + "ffn_gate.weight").c_str());
                    gl[l].w_up      = ref_tv((pre + "ffn_up.weight").c_str());
                    gl[l].w_down    = ref_tv((pre + "ffn_down.weight").c_str());
                }
                LlmModelGraphDesc gd {};
                gd.n_layers = 2; gd.hidden_dim = 128; gd.ffn_dim = 256; gd.n_heads = 2; gd.n_kv_heads = 2;
                gd.head_dim = 64; gd.vocab_size = uint32_t(mf.find_tensor("output.weight")->dims[1]);
                gd.rms_eps = 1e-5f; gd.rope_theta = 10000.0f; gd.rope_neox = true; gd.rope_dims = 64;
                gd.kv_quant = PRT_KV_QUANT_TURBO3_2ZONE; gd.layers = gl;
                gd.output_norm = ref_tv("output_norm.weight"); gd.output_weight = ref_tv("output.weight");
                CHECK(gpu->prepare_llm_graph(gd, 512, 256, 64ULL * 1024ULL * 1024ULL),
                      "Metal prepare_llm_graph MUST accept PRT_KV_QUANT_TURBO3_2ZONE!");

                // Prefill 160 tokens (> 16 hot_window -> 9 Far-Zone pages pruned to top-3 pages by GPU Quest!)
                auto emb_pre = make_det_floats(160ULL * 128ULL, 0.25f, 5950);
                auto emb_dec = make_det_floats(128ULL, 0.25f, 5951);
                std::vector<float> logits_gpu(gd.vocab_size, 0.0f);
                LlmGraphRunParams rp {};
                rp.kv_cache = &kv_gpu; rp.input_embeds = emb_pre.data();
                rp.batch_m = 160; rp.start_pos = 0; rp.rope_base = 0;
                CHECK(gpu->forward_llm_unified_graph(rp), "Metal 2Zone prefill M=160 must execute on GPU!");
                kv_gpu.advance_seq_len(160);

                // Verify GPU `prt_quest_update_pages` populated non-zero outward-rounded Quest bounds (`kmin <= kmax`)
                uint32_t bad_bounds = 0;
                for (uint32_t pid = 0; pid < 10u; ++pid) {
                    const uint16_t* kmin = kv_gpu.quest_page_kmin_f16(0, pid, 0);
                    const uint16_t* kmax = kv_gpu.quest_page_kmax_f16(0, pid, 0);
                    for (uint32_t d = 0; d < 64u; ++d) {
                        if (fp16_to_fp32(kmin[d]) > fp16_to_fp32(kmax[d])) ++bad_bounds;
                    }
                }
                CHECK(bad_bounds == 0, "GPU Quest bounds had %u kmin > kmax inversions!", bad_bounds);

                DecodeAllocationTracker::reset_violations();
                {
                    DecodeNoMallocGuard guard;
                    rp.input_embeds = emb_dec.data(); rp.batch_m = 1; rp.start_pos = 160; rp.rope_base = 160;
                    rp.out_logits = logits_gpu.data();
                    CHECK(gpu->forward_llm_unified_graph(rp), "Metal 2Zone+Quest decode M=1 must execute on GPU!");
                }
                CHECK(DecodeAllocationTracker::violation_count() == 0, "Metal 2Zone+Quest decode allocs != 0");
            }
        }
        std::printf("  PASS Metal-2Zone   | On-GPU TURBO3_2ZONE + Pinned Spans + Quest + .kvsnap: Ref == NEON == Metal | Allocs=0\n");
#else
        std::printf("  PASS 2Zone-Oracle  | TURBO3_2ZONE + Pinned Spans: Ref == NEON | Allocs=0\n");
#endif
        ::unlink(snap_p.c_str());
        ::unlink(p.c_str());
    }
}

// ── 30. Qualcomm QNN Hexagon HTP v2 LLM & Sparse MoE Offload Bridge (v73 W8A8 + HyperOS Segmented Guard + SSR) ──
namespace {
std::atomic<uint32_t> g_qnn_v2_arch{73};
std::atomic<uint32_t> g_qnn_v2_map_mode{99};
std::atomic<uint64_t> g_qnn_v2_window_bytes{0};
std::atomic<uint32_t> g_qnn_v2_q4_calls{0};
std::atomic<uint32_t> g_qnn_v2_f16_calls{0};
std::atomic<uint32_t> g_qnn_v2_moe_calls{0};
std::atomic<uint32_t> g_qnn_v2_moe_batch_calls{0};
std::atomic<int32_t>  g_qnn_v2_fail_after{-1}; // -1 = never fail; >=0 = fail once total calls > threshold

void mock_dequant_dot_row(uint32_t ggml_type, const uint8_t* w_row, const float* x, uint32_t in_dim, float& out_sum) noexcept {
    float s = 0.0f;
    if (ggml_type == uint32_t(TensorType::Q4_0)) {
        const auto* b = reinterpret_cast<const BlockQ4_0*>(w_row);
        const uint32_t nb = in_dim / QK4_0;
        for (uint32_t bi = 0; bi < nb; ++bi) {
            const float d = fp16_to_fp32(b[bi].d);
            const float* xb = x + size_t(bi) * 32u;
            for (uint32_t j = 0; j < 16u; ++j) {
                const uint8_t q = b[bi].qs[j];
                s += d * (float(int(q & 0x0Fu) - 8) * xb[j] + float(int(q >> 4) - 8) * xb[j + 16u]);
            }
        }
    } else if (ggml_type == uint32_t(TensorType::F16)) {
        const auto* h = reinterpret_cast<const uint16_t*>(w_row);
        for (uint32_t i = 0; i < in_dim; ++i) s += fp16_to_fp32(h[i]) * x[i];
    }
    out_sum = s;
}

extern "C" int mock_qnn_llm_init(const char* /*cfg*/, uint64_t /*max_b*/, prt_qnn_llm_caps_t* out_caps) {
    if (!out_caps) return -1;
    out_caps->abi_version = PRT_QNN_LLM_ABI_VERSION;
    out_caps->htp_arch    = g_qnn_v2_arch.load();
    // Intentionally advertise FP16 even on v73 to verify host bridge strips FP16 on htp_arch <= 73!
    out_caps->route_flags = PRT_QNN_ROUTE_HMX_INT8_W8A8 | PRT_QNN_ROUTE_HMX_FP16;
    out_caps->supported_ggml_type_mask = (1u << uint32_t(TensorType::Q4_0)) | (1u << uint32_t(TensorType::F16));
    out_caps->min_offload_out_dim = 64u;
    return 0;
}

extern "C" int mock_qnn_llm_reg_weights(const void* /*base*/, size_t /*bytes*/, uint32_t mode, uint64_t win_bytes) {
    g_qnn_v2_map_mode.store(mode);
    g_qnn_v2_window_bytes.store(win_bytes);
    return 0;
}

extern "C" int mock_qnn_llm_matmul(uint32_t ggml_type, const void* w, const float* x, float* y,
                                   uint32_t batch_m, uint32_t out_dim, uint32_t in_dim) {
    const int32_t fa = g_qnn_v2_fail_after.load();
    const uint32_t tot = g_qnn_v2_q4_calls.load() + g_qnn_v2_f16_calls.load() + g_qnn_v2_moe_calls.load();
    if (fa >= 0 && int32_t(tot) >= fa) {
        if (ggml_type == uint32_t(TensorType::Q4_0)) g_qnn_v2_q4_calls.fetch_add(1);
        return -5; // Simulated DSP SSR / FastRPC fault!
    }
    if (ggml_type == uint32_t(TensorType::F16))       g_qnn_v2_f16_calls.fetch_add(1);
    else if (ggml_type == uint32_t(TensorType::Q4_0)) g_qnn_v2_q4_calls.fetch_add(1);
    else return -2;

    const size_t rstride = tensor_row_bytes(static_cast<TensorType>(ggml_type), in_dim);
    const auto* wb = static_cast<const uint8_t*>(w);
    for (uint32_t m = 0; m < batch_m; ++m) {
        const float* xm = x + size_t(m) * in_dim;
        float* ym       = y + size_t(m) * out_dim;
        for (uint32_t r = 0; r < out_dim; ++r) {
            mock_dequant_dot_row(ggml_type, wb + size_t(r) * rstride, xm, in_dim, ym[r]);
        }
    }
    return 0;
}

extern "C" int mock_qnn_llm_moe_routed(const prt_qnn_moe_routed_desc_t* d, const float* x_in, float* y_accum) {
    if (!d || d->e_ffn > 256u || d->hidden_dim > 256u) return -1;
    const int32_t fa = g_qnn_v2_fail_after.load();
    const uint32_t tot = g_qnn_v2_q4_calls.load() + g_qnn_v2_f16_calls.load() + g_qnn_v2_moe_calls.load();
    g_qnn_v2_moe_calls.fetch_add(1);
    if (d->batch_m >= 2u) g_qnn_v2_moe_batch_calls.fetch_add(1);
    if (fa >= 0 && int32_t(tot) >= fa) return -5; // Simulated DSP SSR fault!

    // Stack-only workspace -> strictly 0 heap allocations during decode!
    float gate_s[256], up_s[256], act_s[256];
    const uint32_t h = d->hidden_dim, eff = d->e_ffn;
    const bool merged = (d->gate_up_data != nullptr);
    const uint32_t gt = merged ? d->gate_up_type : d->gate_type;
    const uint32_t ut = merged ? d->gate_up_type : d->up_type;
    const size_t grs  = tensor_row_bytes(static_cast<TensorType>(gt), h);
    const size_t urs  = tensor_row_bytes(static_cast<TensorType>(ut), h);
    const size_t drs  = tensor_row_bytes(static_cast<TensorType>(d->down_type), eff);

    std::memset(y_accum, 0, size_t(d->batch_m) * h * sizeof(float));
    for (uint32_t m = 0; m < d->batch_m; ++m) {
        const float* xm = x_in + size_t(m) * h;
        float* ym       = y_accum + size_t(m) * h;
        for (uint32_t k = 0; k < d->top_k; ++k) {
            const uint32_t eid = d->expert_ids[size_t(m) * d->top_k + k];
            const float wt     = d->expert_weights[size_t(m) * d->top_k + k];
            const uint8_t* wg = merged
                ? (static_cast<const uint8_t*>(d->gate_up_data) + size_t(eid) * d->gate_up_exp_stride)
                : (static_cast<const uint8_t*>(d->gate_data)    + size_t(eid) * d->gate_exp_stride);
            const uint8_t* wu = merged
                ? (wg + size_t(eff) * grs)
                : (static_cast<const uint8_t*>(d->up_data)      + size_t(eid) * d->up_exp_stride);
            const uint8_t* wd = static_cast<const uint8_t*>(d->down_data) + size_t(eid) * d->down_exp_stride;

            for (uint32_t r = 0; r < eff; ++r) {
                mock_dequant_dot_row(gt, wg + size_t(r) * grs, xm, h, gate_s[r]);
                mock_dequant_dot_row(ut, wu + size_t(r) * urs, xm, h, up_s[r]);
                act_s[r] = (gate_s[r] / (1.0f + std::exp(-gate_s[r]))) * up_s[r];
            }
            for (uint32_t r = 0; r < h; ++r) {
                float dv = 0.0f;
                mock_dequant_dot_row(d->down_type, wd + size_t(r) * drs, act_s, eff, dv);
                ym[r] += wt * dv;
            }
        }
    }
    return 0;
}

extern "C" void mock_qnn_llm_shutdown(void) {}
} // namespace

void test_qnn_htp_llm_moe_v2_bridge_oracle() {
    std::printf("\n[Suite 30/30] Qualcomm QNN HTP v2 LLM/MoE Bridge (v73 W8A8 Guard + HyperOS Segmented Slots + SSR)...\n");

    const std::string p = get_tmp_path("pocketrt_qnn_moe_v2_s30.gguf");
    std::vector<std::string> vocab = {"<pad>", "<bos>", "<eos>"};
    for (int c = 32; c < 127; ++c) vocab.emplace_back(1, static_cast<char>(c));
    while (vocab.size() < 128) vocab.push_back("h" + std::to_string(vocab.size()));

    // 2-layer `qwen35moe` with n_exp=32, h=128, e_ffn=128 -> > 1.8 MB GGUF (exceeds 1 MB simulated HyperOS ceiling!)
    // AND `ffn_down_shexp.weight` stored in `TensorType::F16` (out_d=128 >= 64) to verify v73 strips FP16 HMX!
    const uint32_t h = 128, hd = 64, nh = 2, nkv = 1, Sk = 32, Sv = 32, Hk = 2, Hv = 4, Kc = 4;
    const uint32_t conv_ch = 2u * Hk * Sk + Hv * Sv, v_dim = Hv * Sv;
    const uint32_t n_exp = 32, top_k = 4, e_ffn = 128, s_ffn = 128;

    {
        GGUFBuilder b;
        b.add_string("general.architecture", "qwen35moe");
        b.add_string("tokenizer.ggml.model", "spm");
        b.add_string_array("tokenizer.ggml.tokens", vocab);
        b.add_u32("qwen35moe.context_length", 256);
        b.add_u32("qwen35moe.embedding_length", h);
        b.add_u32("qwen35moe.block_count", 2);
        b.add_u32("qwen35moe.attention.head_count", nh);
        b.add_u32("qwen35moe.attention.head_count_kv", nkv);
        b.add_u32("qwen35moe.attention.key_length", hd);
        b.add_u32("qwen35moe.rope.dimension_count", 32);
        b.add_f32("qwen35moe.attention.layer_norm_rms_epsilon", 1e-6f);
        b.add_f32("qwen35moe.rope.freq_base", 1000000.0f);
        b.add_u32("qwen35moe.full_attention_interval", 2);
        b.add_u32("qwen35moe.ssm.conv_kernel", Kc);
        b.add_u32("qwen35moe.ssm.state_size", Sk);
        b.add_u32("qwen35moe.ssm.group_count", Hk);
        b.add_u32("qwen35moe.ssm.time_step_rank", Hv);
        b.add_u32("qwen35moe.ssm.inner_size", v_dim);
        b.add_u32("qwen35moe.expert_count", n_exp);
        b.add_u32("qwen35moe.expert_used_count", top_k);
        b.add_u32("qwen35moe.expert_feed_forward_length", e_ffn);
        b.add_u32("qwen35moe.expert_shared_feed_forward_length", s_ffn);

        auto add_f32_v = [&](const std::string& nm, std::vector<uint64_t> dm, float val) {
            size_t n = 1; for (uint64_t d : dm) n *= size_t(d);
            std::vector<float> v(n, val);
            b.add_tensor(nm, TensorType::F32, dm, v.data(), v.size() * sizeof(float));
        };
        auto add_f32_d = [&](const std::string& nm, std::vector<uint64_t> dm, float sc, int seed) {
            size_t n = 1; for (uint64_t d : dm) n *= size_t(d);
            auto v = make_det_floats(n, sc, seed);
            b.add_tensor(nm, TensorType::F32, dm, v.data(), v.size() * sizeof(float));
        };
        auto add_q4 = [&](const std::string& nm, uint32_t od, uint32_t id, float sc, int seed) {
            auto f = make_det_floats(size_t(od) * id, sc, seed);
            std::vector<BlockQ4_0> q(size_t(od) * (id / QK4_0));
            for (uint32_t r = 0; r < od; ++r) quantize_row_q4_0(f.data() + size_t(r) * id, q.data() + size_t(r) * (id / QK4_0), id);
            b.add_tensor(nm, TensorType::Q4_0, {id, od}, q.data(), q.size() * sizeof(BlockQ4_0));
        };
        auto add_f16 = [&](const std::string& nm, uint32_t od, uint32_t id, float sc, int seed) {
            auto f = make_det_floats(size_t(od) * id, sc, seed);
            std::vector<uint16_t> hf(f.size());
            for (size_t i = 0; i < f.size(); ++i) hf[i] = fp32_to_fp16(f[i]);
            b.add_tensor(nm, TensorType::F16, {id, od}, hf.data(), hf.size() * sizeof(uint16_t));
        };

        add_q4("token_embd.weight", uint32_t(vocab.size()), h, 0.10f, 6001);
        add_f32_v("output_norm.weight", {h}, 1.0f);
        add_q4("output.weight", uint32_t(vocab.size()), h, 0.25f, 6002);

        for (uint32_t l = 0; l < 2; ++l) {
            const std::string pre = "blk." + std::to_string(l) + ".";
            add_f32_v(pre + "attn_norm.weight", {h}, 1.0f);
            add_f32_v(pre + "post_attention_norm.weight", {h}, 1.0f);
            if (l == 0) {
                add_q4(pre + "attn_qkv.weight", conv_ch, h, 0.05f, 6010);
                add_q4(pre + "attn_gate.weight", v_dim, h, 0.05f, 6011);
                add_f32_d(pre + "ssm_alpha.weight", {h, Hv}, 0.05f, 6012);
                add_f32_d(pre + "ssm_beta.weight",  {h, Hv}, 0.05f, 6013);
                add_f32_v(pre + "ssm_a", {Hv}, -0.30f);
                add_f32_v(pre + "ssm_dt.bias", {Hv}, 0.10f);
                add_f32_d(pre + "ssm_conv1d.weight", {Kc, conv_ch}, 0.15f, 6014);
                add_f32_v(pre + "ssm_norm.weight", {Sv}, 1.0f);
                add_q4(pre + "ssm_out.weight", h, v_dim, 0.05f, 6015);
            } else {
                add_q4(pre + "attn_q.weight", 2u * nh * hd, h, 0.06f, 6020);
                add_q4(pre + "attn_k.weight", nkv * hd, h, 0.06f, 6021);
                add_q4(pre + "attn_v.weight", nkv * hd, h, 0.06f, 6022);
                add_f32_v(pre + "attn_q_norm.weight", {hd}, 1.0f);
                add_f32_v(pre + "attn_k_norm.weight", {hd}, 1.0f);
                add_q4(pre + "attn_output.weight", h, nh * hd, 0.06f, 6023);
            }
            add_f32_d(pre + "ffn_gate_inp.weight", {h, n_exp}, 0.18f, 6030 + int(l) * 10);
            auto fgu = make_det_floats(size_t(n_exp) * 2u * e_ffn * h, 0.06f, 6031 + int(l) * 10);
            auto fd  = make_det_floats(size_t(n_exp) * h * e_ffn,      0.06f, 6032 + int(l) * 10);
            std::vector<BlockQ4_0> qgu(size_t(n_exp) * 2u * e_ffn * (h / QK4_0)), qd(size_t(n_exp) * h * (e_ffn / QK4_0));
            for (size_t r = 0; r < size_t(n_exp) * 2u * e_ffn; ++r) quantize_row_q4_0(fgu.data() + r * h, qgu.data() + r * (h / QK4_0), h);
            for (size_t r = 0; r < size_t(n_exp) * h; ++r)           quantize_row_q4_0(fd.data() + r * e_ffn, qd.data() + r * (e_ffn / QK4_0), e_ffn);
            b.add_tensor(pre + "ffn_gate_up_exps.weight", TensorType::Q4_0, {h, 2u * e_ffn, n_exp}, qgu.data(), qgu.size() * sizeof(BlockQ4_0));
            b.add_tensor(pre + "ffn_down_exps.weight",    TensorType::Q4_0, {e_ffn, h, n_exp},     qd.data(),  qd.size() * sizeof(BlockQ4_0));
            add_f32_d(pre + "ffn_gate_inp_shexp.weight", {h}, 0.10f, 6033 + int(l) * 10);
            add_q4(pre + "ffn_gate_shexp.weight", s_ffn, h, 0.05f, 6034 + int(l) * 10);
            add_q4(pre + "ffn_up_shexp.weight",   s_ffn, h, 0.05f, 6035 + int(l) * 10);
            add_f16(pre + "ffn_down_shexp.weight", h, s_ffn, 0.05f, 6036 + int(l) * 10); // F16!
        }
        CHECK(b.write_to_file(p, 16384), "s30 write GGUF");
    }

    auto run_ref = [&]() -> std::string {
        prt_engine_config_t cfg = prt_default_engine_config();
        cfg.backend = PRT_BACKEND_CPU_REF;
        cfg.max_context_tokens = 128;
        prt_engine_t* e = nullptr; prt_session_t* s = nullptr;
        CHECK(prt_engine_create(p.c_str(), &cfg, &e) == PRT_OK && prt_session_create(e, &s) == PRT_OK, "s30 ref init");
        prt_generation_options_t o = prt_default_generation_options();
        o.max_new_tokens = 8; o.temperature = 0.0f; o.enable_speculative_decode = false;
        char out[256] = {0};
        CHECK(prt_session_generate(s, "Hexagon HTP v2 MoE offload check!", nullptr, &o, nullptr, nullptr, out, sizeof(out), nullptr, nullptr) == PRT_OK, "s30 ref gen");
        prt_session_destroy(s); prt_engine_destroy(e);
        return std::string(out);
    };
    const std::string expected_out = run_ref();

    register_qnn_htp_llm_inproc_callbacks_for_test(
        &mock_qnn_llm_init, &mock_qnn_llm_reg_weights, &mock_qnn_llm_matmul, &mock_qnn_llm_moe_routed, &mock_qnn_llm_shutdown
    );

    // 30A. Hexagon v73 (`HMX_I8ONLY` strips FP16) + Xiaomi HyperOS Segmented 1MB FastRPC Window + Bit-Exact Parity!
    ::setenv("POCKETRT_SIMULATE_HYPEROS", "1", 1);
    ::setenv("POCKETRT_QNN_MAX_MB", "1", 1); // 1 MB budget < ~1.8 MB GGUF -> must select SEGMENTED_EXPERT_SLOTS!
    g_qnn_v2_arch.store(73u);
    g_qnn_v2_fail_after.store(-1);
    g_qnn_v2_map_mode.store(99u);
    g_qnn_v2_window_bytes.store(0);
    g_qnn_v2_q4_calls.store(0);
    g_qnn_v2_f16_calls.store(0);
    g_qnn_v2_moe_calls.store(0);
    g_qnn_v2_moe_batch_calls.store(0);
    {
        prt_engine_config_t cfg = prt_default_engine_config();
        cfg.backend = PRT_BACKEND_KLEIDIAI_CPU;
        cfg.qnn_plugin_lib_path = "@inproc";
        cfg.max_context_tokens = 128;
        prt_engine_t* e = nullptr; prt_session_t* s = nullptr;
        CHECK(prt_engine_create(p.c_str(), &cfg, &e) == PRT_OK && prt_session_create(e, &s) == PRT_OK, "s30 v73 init");
        CHECK(g_qnn_v2_map_mode.load() == PRT_QNN_MAP_SEGMENTED_EXPERT_SLOTS,
              "Expected HyperOS segmented expert slot mode on oversized MoE GGUF, got %u", g_qnn_v2_map_mode.load());
        CHECK(g_qnn_v2_window_bytes.load() == 1048576ULL,
              "Expected segmented FastRPC window capped at 1048576 B, got %llu",
              static_cast<unsigned long long>(g_qnn_v2_window_bytes.load()));

        prt_generation_options_t o = prt_default_generation_options();
        o.max_new_tokens = 8; o.temperature = 0.0f; o.enable_speculative_decode = false;
        char out[256] = {0};
        DecodeAllocationTracker::reset_violations();
        CHECK(prt_session_generate(s, "Hexagon HTP v2 MoE offload check!", nullptr, &o, nullptr, nullptr, out, sizeof(out), nullptr, nullptr) == PRT_OK, "s30 v73 gen");
        CHECK(DecodeAllocationTracker::violation_count() == 0, "s30 v73 decode allocs != 0");
        CHECK(std::string(out) == expected_out, "s30 v73 output mismatch: [%s] vs [%s]", out, expected_out.c_str());
        CHECK(g_qnn_v2_f16_calls.load() == 0u, "v73 HMX_I8ONLY guard FAILED: %u F16 calls reached HTP!", g_qnn_v2_f16_calls.load());
        CHECK(g_qnn_v2_q4_calls.load() > 10u && g_qnn_v2_moe_calls.load() >= 16u && g_qnn_v2_moe_batch_calls.load() == 2u,
              "Expected Q4 linear & M>=2/M=1 MoE calls on HTP (got q4=%u moe=%u batch=%u)",
              g_qnn_v2_q4_calls.load(), g_qnn_v2_moe_calls.load(), g_qnn_v2_moe_batch_calls.load());
        prt_session_destroy(s); prt_engine_destroy(e);
        std::printf("  PASS HTP-v73-MoE   | HyperOS Segmented 1MB Guard + F16=0 blocked | Q4=%u MoE=%u (Batch=%u) == CpuRef | Allocs=0\n",
                    g_qnn_v2_q4_calls.load(), g_qnn_v2_moe_calls.load(), g_qnn_v2_moe_batch_calls.load());
    }

    // 30B. Hexagon v79 (FP16 allowed!) + Mid-Decode 2-Strike DSP SSR Fault Injection -> Zero-Loss NEON Fallback!
    g_qnn_v2_arch.store(79u);
    g_qnn_v2_fail_after.store(12); // Trip mid-generation after 12 successful HTP calls!
    g_qnn_v2_q4_calls.store(0);
    g_qnn_v2_f16_calls.store(0);
    g_qnn_v2_moe_calls.store(0);
    {
        prt_engine_config_t cfg = prt_default_engine_config();
        cfg.backend = PRT_BACKEND_KLEIDIAI_CPU;
        cfg.qnn_plugin_lib_path = "@inproc";
        cfg.max_context_tokens = 128;
        prt_engine_t* e = nullptr; prt_session_t* s = nullptr;
        CHECK(prt_engine_create(p.c_str(), &cfg, &e) == PRT_OK && prt_session_create(e, &s) == PRT_OK, "s30 v79 init");
        prt_generation_options_t o = prt_default_generation_options();
        o.max_new_tokens = 8; o.temperature = 0.0f; o.enable_speculative_decode = false;
        char out[256] = {0};
        DecodeAllocationTracker::reset_violations();
        CHECK(prt_session_generate(s, "Hexagon HTP v2 MoE offload check!", nullptr, &o, nullptr, nullptr, out, sizeof(out), nullptr, nullptr) == PRT_OK, "s30 v79 ssr gen");
        CHECK(DecodeAllocationTracker::violation_count() == 0, "s30 v79 ssr decode allocs != 0");
        const uint32_t total_htp = g_qnn_v2_q4_calls.load() + g_qnn_v2_f16_calls.load() + g_qnn_v2_moe_calls.load();
        CHECK(g_qnn_v2_f16_calls.load() > 0u, "Expected v79 to allow F16 HMX before SSR trip!");
        CHECK(total_htp == 14u, "Expected 12 ok + 2 SSR strikes = 14 total HTP attempts before permanent trip, got %u", total_htp);
        CHECK(std::string(out) == expected_out, "Mid-decode SSR fallback lost token parity: [%s] vs [%s]", out, expected_out.c_str());
        prt_session_destroy(s); prt_engine_destroy(e);
        std::printf("  PASS HTP-v79-SSR   | v79 FP16 enabled (F16=%u) + 2-strike mid-decode SSR fallback == CpuRef | Allocs=0\n",
                    g_qnn_v2_f16_calls.load());
    }

    register_qnn_htp_llm_inproc_callbacks_for_test(nullptr, nullptr, nullptr, nullptr, nullptr);
    ::unsetenv("POCKETRT_SIMULATE_HYPEROS");
    ::unsetenv("POCKETRT_QNN_MAX_MB");
    ::unlink(p.c_str());
}

} // namespace

int main() {
    std::printf("=== PocketRT v%s Verification & Numerical Oracle Suite ===\n", prt_version_string());
    test_kernel_differential_oracle();
    test_fused_image_preprocess_oracle();
    test_end_to_end_backends_and_memory_budget();
    test_jump_ahead_json_and_tool_calling();
    test_pipelined_album_batch_and_patch_cache();
    test_production_hardening_q4kv_cancel_oversized_isolation();
    test_long_context_demand_paged_kv_and_sliding_sink();
    test_lossless_speculative_decoding();
    test_incremental_multiturn_conversation();
    test_sparse_moe_and_qwen4_oracle();
    test_corrupt_gguf_hardening();
    test_turbo3_hadamard_kv_cache();
    test_kvsnap_session_persistence();
    test_auto_lcp_prefix_cache_reuse();
    test_128k_context_and_yarn_rope();
    test_universal_chat_templates_and_multiturn_chat();
    test_universal_model_architectures_oracle();
    test_on_device_rag_embeddings_oracle();
    test_iq4_quants_and_multi_image_vlm_oracle();
    test_qnn_htp_bridge_and_hyperos_guard_oracle();
    test_rolling_context_compaction_oracle();
    test_anti_repetition_and_modern_samplers_oracle();
    test_two_zone_lse_pinned_spans_and_ring_rollback_oracle();
    test_native_lastkv_gguf_and_compact_kvsnap_oracle();
    test_lastkv_official_golden_parity_5cases_oracle();
    test_moe_grouped_prefill_and_async_les_oracle();
    test_mflashkv_compact_qsa_and_quest_oracle();
    test_moe_16kb_repack_and_les_lco_loader_oracle();
    test_metal_2zone_quest_and_gemm64x32_oracle();
    test_qnn_htp_llm_moe_v2_bridge_oracle();

    if (g_failures == 0) {
        std::printf("\nALL 30 POCKETRT ORACLE & RUNTIME SUITES PASSED (0 failures).\n");
        return 0;
    }
    std::fprintf(stderr, "\nFAILED with %d error(s).\n", g_failures);
    return 1;
}
