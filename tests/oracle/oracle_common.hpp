#pragma once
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
#include <dlfcn.h>
#include <string>
#include <sys/stat.h>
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
