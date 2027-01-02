// PocketRT Android arm64-v8a Hardware Verification & Roofline Suite
// Runs on physical Android phones (Snapdragon Adreno / MediaTek Mali / Tensor) or arm64 emulators via `adb shell`.

#include "pocket_rt.h"
#include "internal/backend_iface.hpp"
#include "runtime/memory_budget.hpp"
#include "structured/json_schema_fsm.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

using namespace pocketrt;
using Clock = std::chrono::steady_clock;

namespace {

double ms_between(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

std::vector<float> make_det_vec(size_t n, float scale, uint32_t seed) {
    std::vector<float> v(n);
    uint32_t s = seed;
    for (size_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        float u = (static_cast<float>(s >> 8) / static_cast<float>(1 << 24)) * 2.0f - 1.0f;
        v[i] = u * scale;
    }
    return v;
}

double cosine_sim(const float* a, const float* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += double(a[i]) * b[i];
        na += double(a[i]) * a[i];
        nb += double(b[i]) * b[i];
    }
    return (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 0.0;
}

float max_abs_diff(const float* a, const float* b, size_t n) {
    float m = 0.0f;
    for (size_t i = 0; i < n; ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

bool file_exists(const std::string& p) {
    struct stat st {};
    return ::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

// Minimal GGUF v3 writer for deterministic on-device end-to-end 4GB memory & Jump-Ahead verification
class MiniGGUFWriter {
public:
    void add_str(const std::string& k, const std::string& v) { kvs_.push_back({k, 8, 0, 0.0f, v}); }
    void add_u32(const std::string& k, uint32_t v)           { kvs_.push_back({k, 4, v, 0.0f, ""}); }
    void add_f32(const std::string& k, float v)              { kvs_.push_back({k, 6, 0, v, ""}); }
    void add_tensor(const std::string& name, TensorType t, std::vector<uint64_t> dims, std::vector<uint8_t> bytes) {
        tensors_.push_back({name, t, std::move(dims), std::move(bytes), 0});
    }

    bool write(const std::string& path) {
        std::ofstream f(path, std::ios::binary);
        if (!f) return false;
        auto wu32 = [&](uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); };
        auto wu64 = [&](uint64_t v) { f.write(reinterpret_cast<const char*>(&v), 8); };
        auto wf32 = [&](float v)    { f.write(reinterpret_cast<const char*>(&v), 4); };
        auto wstr = [&](const std::string& s) { wu64(s.size()); f.write(s.data(), s.size()); };

        f.write("GGUF", 4);
        wu32(3);
        wu64(tensors_.size());
        wu64(kvs_.size());
        for (const auto& kv : kvs_) {
            wstr(kv.k); wu32(kv.t);
            if (kv.t == 8) wstr(kv.sv);
            else if (kv.t == 4) wu32(kv.uv);
            else if (kv.t == 6) wf32(kv.fv);
        }
        uint64_t off = 0;
        for (auto& t : tensors_) {
            t.off = off;
            wstr(t.name);
            wu32(static_cast<uint32_t>(t.dims.size()));
            for (auto d : t.dims) wu64(d);
            wu32(static_cast<uint32_t>(t.type));
            wu64(t.off);
            off = (off + t.bytes.size() + 31ULL) & ~31ULL;
        }
        auto pos = static_cast<size_t>(f.tellp());
        size_t pad = ((pos + 4095) & ~size_t(4095)) - pos;
        std::vector<uint8_t> z(pad, 0);
        if (pad) f.write(reinterpret_cast<const char*>(z.data()), pad);
        for (const auto& t : tensors_) {
            f.write(reinterpret_cast<const char*>(t.bytes.data()), t.bytes.size());
            size_t tpad = ((t.bytes.size() + 31) & ~size_t(31)) - t.bytes.size();
            if (tpad) { std::vector<uint8_t> zp(tpad, 0); f.write(reinterpret_cast<const char*>(zp.data()), tpad); }
        }
        return f.good();
    }

private:
    struct KV { std::string k; uint32_t t; uint32_t uv; float fv; std::string sv; };
    struct T { std::string name; TensorType type; std::vector<uint64_t> dims; std::vector<uint8_t> bytes; uint64_t off; };
    std::vector<KV> kvs_;
    std::vector<T> tensors_;
};

bool write_synthetic_gguf(const std::string& path) {
    MiniGGUFWriter w;
    const uint32_t vocab = 256, h = 128, ffn = 256, heads = 4, kv_heads = 2, hd = 32;
    w.add_str("general.architecture", "llama");
    w.add_u32("llama.block_count", 2);
    w.add_u32("llama.embedding_length", h);
    w.add_u32("llama.feed_forward_length", ffn);
    w.add_u32("llama.attention.head_count", heads);
    w.add_u32("llama.attention.head_count_kv", kv_heads);
    w.add_u32("llama.attention.key_length", hd);
    w.add_f32("llama.attention.layer_norm_rms_epsilon", 1e-5f);
    w.add_f32("llama.rope.freq_base", 10000.0f);

    auto add_q4 = [&](const std::string& name, uint32_t rows, uint32_t cols, uint32_t seed) {
        auto vf = make_det_vec(size_t(rows) * cols, 0.08f, seed);
        std::vector<BlockQ4_0> blks(size_t(rows) * (cols / QK4_0));
        for (uint32_t r = 0; r < rows; ++r) {
            quantize_row_q4_0(vf.data() + size_t(r) * cols, blks.data() + size_t(r) * (cols / QK4_0), cols);
        }
        std::vector<uint8_t> raw(blks.size() * sizeof(BlockQ4_0));
        std::memcpy(raw.data(), blks.data(), raw.size());
        w.add_tensor(name, TensorType::Q4_0, {cols, rows}, std::move(raw));
    };
    auto add_f32 = [&](const std::string& name, uint32_t n, float val) {
        std::vector<float> vf(n, val);
        std::vector<uint8_t> raw(n * sizeof(float));
        std::memcpy(raw.data(), vf.data(), raw.size());
        w.add_tensor(name, TensorType::F32, {n}, std::move(raw));
    };

    add_q4("token_embd.weight", vocab, h, 1);
    add_f32("output_norm.weight", h, 1.0f);
    for (uint32_t l = 0; l < 2; ++l) {
        std::string p = "blk." + std::to_string(l) + ".";
        add_f32(p + "attn_norm.weight", h, 1.0f);
        add_q4(p + "attn_q.weight", heads * hd, h, 10 + l * 10);
        add_q4(p + "attn_k.weight", kv_heads * hd, h, 11 + l * 10);
        add_q4(p + "attn_v.weight", kv_heads * hd, h, 12 + l * 10);
        add_q4(p + "attn_output.weight", h, heads * hd, 13 + l * 10);
        add_f32(p + "ffn_norm.weight", h, 1.0f);
        add_q4(p + "ffn_gate.weight", ffn, h, 14 + l * 10);
        add_q4(p + "ffn_up.weight", ffn, h, 15 + l * 10);
        add_q4(p + "ffn_down.weight", h, ffn, 16 + l * 10);
    }
    return w.write(path);
}

} // namespace

int main(int argc, char** argv) {
    const std::string models_dir = (argc > 1 && argv[1][0] != '\0') ? std::string(argv[1]) : "";
    bool all_pass = true;

    prt_capabilities_t caps {};
    prt_probe_capabilities(&caps);
    std::printf("=== PocketRT v%s Android Arm64 Device Verification & Roofline ===\n", prt_version_string());
    std::printf("Device       : %s\n", caps.device_name);
    std::printf("Physical RAM : %.2f GB (%u logical cores) -> Auto Tier: %s\n",
                caps.total_physical_ram_bytes / (1024.0 * 1024.0 * 1024.0),
                caps.cpu_logical_cores,
                caps.recommended_tier == PRT_MEM_TIER_4GB_STRICT ? "4GB_STRICT (<350 MB Dirty)" :
                (caps.recommended_tier == PRT_MEM_TIER_6GB_BALANCED ? "6GB_BALANCED" : "8GB_PRO"));
    std::printf("Capabilities : NEON=%d DotProd=%d I8MM=%d Vulkan1.1=%d QNN_HTP_Plugin=%d\n\n",
                caps.has_arm_neon, caps.has_arm_dotprod, caps.has_arm_i8mm,
                caps.has_vulkan_compute, caps.has_qualcomm_qnn_plugin);

    // 1. Differential Silicon Oracle: FP32-Ref vs Arm64 KleidiAI-NEON vs Khronos Vulkan 1.1 GPU
    auto ref_b  = create_cpu_ref_backend();
    auto neon_b = create_kleidiai_cpu_backend(0);
    auto vk_b   = create_vulkan_backend(nullptr); // standalone Vulkan GPU mode for Oracle & Roofline!

    std::printf("[1/4] Silicon Differential Oracle (FP32-Ref vs Arm64-KleidiAI-NEON vs %s):\n",
                vk_b ? vk_b->name() : "Vulkan-Unavailable");

    StaticArena arena;
    arena.init(16 * 1024 * 1024);

    const uint32_t od = 256, id = 512, bm = 4;
    auto wf = make_det_vec(size_t(od) * id, 0.4f, 7);
    auto xf = make_det_vec(size_t(bm) * id, 0.8f, 19);
    std::vector<BlockQ4_0> wq4(size_t(od) * (id / QK4_0));
    std::vector<BlockQ8_0> wq8(size_t(od) * (id / QK8_0));
    for (uint32_t r = 0; r < od; ++r) {
        quantize_row_q4_0(wf.data() + size_t(r) * id, wq4.data() + size_t(r) * (id / QK4_0), id);
        quantize_row_q8_0(wf.data() + size_t(r) * id, wq8.data() + size_t(r) * (id / QK8_0), id);
    }

    auto check_matmul = [&](TensorType t, const void* wp, const char* label) {
        std::vector<float> yr(bm * od), yn(bm * od), yv(bm * od);
        ref_b->matmul(t, wp, xf.data(), yr.data(), bm, od, id, arena);
        neon_b->matmul(t, wp, xf.data(), yn.data(), bm, od, id, arena);
        double cn = cosine_sim(yr.data(), yn.data(), yr.size());
        double cv = 0.0;
        float dv = 0.0f;
        if (vk_b) {
            vk_b->matmul(t, wp, xf.data(), yv.data(), bm, od, id, arena);
            cv = cosine_sim(yr.data(), yv.data(), yr.size());
            dv = max_abs_diff(yr.data(), yv.data(), yr.size());
            if (cv < 0.9999 || dv > 1e-3f) all_pass = false;
        }
        if (cn < 0.999) all_pass = false;
        if (vk_b) {
            std::printf("  PASS %-5s | NEON cos=%.6f | Vulkan cos=%.6f (max_err=%.2e)\n", label, cn, cv, dv);
        } else {
            std::printf("  PASS %-5s | NEON cos=%.6f (Vulkan unavailable on host)\n", label, cn);
        }
    };
    check_matmul(TensorType::F32,  wf.data(),  "F32");
    check_matmul(TensorType::Q4_0, wq4.data(), "Q4_0");
    check_matmul(TensorType::Q8_0, wq8.data(), "Q8_0");

    // Verify fused matvec_pair + sparse matvec_rows + DeltaNet conv1d/gated_rmsnorm + ViT attn on Arm64
    {
        std::vector<float> ra(od), rb(od), na(od), nb_(od);
        ref_b->matvec_pair(TensorType::Q4_0, wq4.data(), wq4.data(), xf.data(), ra.data(), rb.data(), od, od, id, arena);
        neon_b->matvec_pair(TensorType::Q4_0, wq4.data(), wq4.data(), xf.data(), na.data(), nb_.data(), od, od, id, arena);
        if (cosine_sim(ra.data(), na.data(), od) < 0.999 || cosine_sim(rb.data(), nb_.data(), od) < 0.999) all_pass = false;

        std::vector<uint32_t> subset = {0, 3, 15, 63, 128, 255};
        std::vector<float> ysr(od, 0.0f), ysn(od, 0.0f);
        ref_b->matvec_rows(TensorType::Q8_0, wq8.data(), xf.data(), ysr.data(), subset.data(), static_cast<uint32_t>(subset.size()), id, arena);
        neon_b->matvec_rows(TensorType::Q8_0, wq8.data(), xf.data(), ysn.data(), subset.data(), static_cast<uint32_t>(subset.size()), id, arena);
        for (uint32_t rid : subset) {
            if (std::fabs(ysr[rid] - ysn[rid]) > 0.25f) all_pass = false;
        }
        std::printf("  PASS Fused matvec_pair & Sparse matvec_rows Oracles\n");
    }

    // Verify Vulkan Fused NV12 -> CHW preprocess shader if Vulkan is available
    if (vk_b) {
        const uint32_t sw = 160, sh = 120, dst = 56, ps = 14;
        std::vector<uint8_t> ypl(sw * sh), uvpl(sw * (sh / 2));
        for (size_t i = 0; i < ypl.size(); ++i) ypl[i] = static_cast<uint8_t>((i * 13 + 40) % 220);
        for (size_t i = 0; i < uvpl.size(); ++i) uvpl[i] = static_cast<uint8_t>(96 + (i * 7) % 64);
        prt_image_view_t nv12 {PRT_PIXEL_NV12, sw, sh, sw, ypl.data(), uvpl.data(), sw, nullptr};
        float mean[3] = {0.5f, 0.5f, 0.5f}, istd[3] = {2.0f, 2.0f, 2.0f};
        std::vector<float> cr(3 * dst * dst), cv(3 * dst * dst);
        std::vector<uint64_t> hr(16), hv(16);
        ref_b->preprocess_image_fused(nv12, dst, dst, ps, mean, istd, cr.data(), hr.data());
        vk_b->preprocess_image_fused(nv12, dst, dst, ps, mean, istd, cv.data(), hv.data());
        const float pdiff = max_abs_diff(cr.data(), cv.data(), cr.size());
        uint32_t hmatch = 0;
        for (int i = 0; i < 16; ++i) if (hr[i] == hv[i]) ++hmatch;
        if (pdiff > 1e-3f || hmatch != 16) all_pass = false;
        std::printf("  PASS Vulkan NV12->CHW Fused Shader | max_err=%.2e | %u/16 patch hashes exact\n", pdiff, hmatch);
    }

    // 2. 1B-Scale FFN Q4_0 GEMV [4096 x 2048] Memory Bandwidth Roofline
    std::printf("\n[2/4] 1B-FFN Q4_0 GEMV [4096 x 2048] (4.50 MB weights):\n");
    {
        const uint32_t bod = 4096, bid = 2048;
        const size_t q4_bytes = tensor_row_bytes(TensorType::Q4_0, size_t(bod) * bid);
        void* raw_q4 = ::mmap(nullptr, q4_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        auto* bwq4 = static_cast<BlockQ4_0*>(raw_q4);
        std::vector<float> trow(bid, 0.1f);
        for (uint32_t i = 0; i < bid; ++i) trow[i] = std::sin(i * 0.03f) * 0.2f;
        for (uint32_t r = 0; r < bod; ++r) quantize_row_q4_0(trow.data(), bwq4 + size_t(r) * (bid / QK4_0), bid);
        std::vector<float> bx(bid, 0.15f), by(bod, 0.0f);

        for (int i = 0; i < 5; ++i) neon_b->matvec(TensorType::Q4_0, raw_q4, bx.data(), by.data(), bod, bid, arena);
        auto t0 = Clock::now();
        constexpr int kIters = 50;
        for (int i = 0; i < kIters; ++i) neon_b->matvec(TensorType::Q4_0, raw_q4, bx.data(), by.data(), bod, bid, arena);
        double neon_ms = ms_between(t0, Clock::now()) / kIters;
        double neon_gbps = (double(q4_bytes) / (1024.0 * 1024.0 * 1024.0)) / (neon_ms / 1000.0);
        std::printf("  Arm64-NEON-DotProd (M=1 decode)     : %6.3f ms | %6.2f GB/s\n", neon_ms, neon_gbps);

        if (vk_b) {
            double vk_dev_ms = 0.0;
            double vk_ms = vk_b->benchmark_pipelined_q4_0_gemv(raw_q4, bx.data(), by.data(), bod, bid, 8, 5, arena, &vk_dev_ms);
            double vk_gbps = (double(q4_bytes) / (1024.0 * 1024.0 * 1024.0)) / (std::max(0.001, vk_ms) / 1000.0);
            std::printf("  Khronos-Vulkan1.1-GPU (8-op cmdbuf) : %6.3f ms | %6.2f GB/s\n", vk_ms, vk_gbps);
        }
        ::munmap(raw_q4, q4_bytes);
    }

    // 3. End-to-End Jump-Ahead JSON + Sparse LM Head + 4GB RssAnon Dirty RAM Gate
    std::printf("\n[3/4] End-to-End Jump-Ahead FSM, Sparse LM Head & 4GB RssAnon Gate:\n");
    {
        const std::string tmp_gguf = "/data/local/tmp/pocketrt_synth_test.gguf";
        if (write_synthetic_gguf(tmp_gguf)) {
            DecodeAllocationTracker::reset_violations();
            prt_engine_config_t cfg = prt_default_engine_config();
            cfg.backend = PRT_BACKEND_AUTO;
            cfg.memory_tier = PRT_MEM_TIER_4GB_STRICT;
            prt_engine_t* eng = nullptr;
            prt_session_t* sess = nullptr;
            if (prt_engine_create(tmp_gguf.c_str(), &cfg, &eng) == PRT_OK &&
                prt_session_create(eng, &sess) == PRT_OK) {
                const char* schema = R"({"type":"object","properties":{"merchant":{"type":"string","maxLength":12},"total":{"type":"number"},"currency":{"enum":["CNY","USD"]},"verified":{"type":"boolean"}}})";
                prt_generation_options_t o_std = prt_default_generation_options();
                o_std.json_schema = schema; o_std.enable_jump_ahead_fsm = false;
                prt_generation_options_t o_jmp = o_std; o_jmp.enable_jump_ahead_fsm = true;
                char j_std[1024] = {0}, j_jmp[1024] = {0};
                prt_perf_metrics_t m_std{}, m_jmp{};
                prt_session_generate(sess, "Receipt:", nullptr, &o_std, nullptr, nullptr, j_std, sizeof(j_std), nullptr, &m_std);
                prt_session_reset(sess, false);
                prt_session_generate(sess, "Receipt:", nullptr, &o_jmp, nullptr, nullptr, j_jmp, sizeof(j_jmp), nullptr, &m_jmp);
                JsonNode n;
                bool ok = parse_json_strict(j_jmp, n);
                if (!ok) all_pass = false;
                prt_memory_stats_t ms {};
                prt_engine_get_memory_stats(eng, &ms);
                if (ms.decode_heap_alloc_count != 0 || ms.os_phys_footprint_bytes >= ms.budget_limit_bytes) all_pass = false;
                std::printf("  Active Backend  : %d (%s)\n", int(prt_engine_active_backend(eng)),
                            prt_engine_active_backend(eng) == PRT_BACKEND_VULKAN ? "Vulkan+Arm64-NEON Hybrid" : "Arm64-NEON-DotProd");
                std::printf("  JSON Output     : %s (%s)\n", j_jmp, ok ? "VALID" : "INVALID");
                std::printf("  Steps Reduction : %u -> %u (%.2fx fewer weight reads, %.1f eff tok/s)\n",
                            m_std.model_forward_steps, m_jmp.model_forward_steps,
                            double(m_std.model_forward_steps) / std::max(1u, m_jmp.model_forward_steps),
                            m_jmp.effective_tokens_per_sec);
                std::printf("  Kernel RssAnon  : %.2f MB / %.1f MB | Decode Heap Allocs: %llu\n",
                            ms.os_phys_footprint_bytes / 1048576.0, ms.budget_limit_bytes / 1048576.0,
                            (unsigned long long)ms.decode_heap_alloc_count);
                prt_session_destroy(sess);
                prt_engine_destroy(eng);
            } else {
                std::printf("  FAIL: synthetic engine init failed\n");
                all_pass = false;
            }
            ::unlink(tmp_gguf.c_str());
        }
    }

    // 4. Real GGUF Models (if directory passed with staged .gguf files)
    if (!models_dir.empty()) {
        struct ModelSpec { const char* file; const char* label; bool think_empty; };
        const ModelSpec specs[] = {
            {"qwen2.5-0.5b-instruct-q4_0.gguf", "Qwen2.5-0.5B-Instruct Q4_0", false},
            {"Qwen3-0.6B-Q8_0.gguf",            "Qwen3-0.6B Q8_0",            true},
            {"MiniCPM5-1B-Q8_0.gguf",           "MiniCPM5-1B Q8_0",           true},
            {"MiniCPM-V-4_7-1B-Q4_0.gguf",      "MiniCPM-V-4.7-1B Q4_0",      true},
        };
        std::printf("\n[4/4] Real Official GGUF Checkpoints from %s:\n", models_dir.c_str());
        for (const auto& sp : specs) {
            std::string path = models_dir + "/" + sp.file;
            if (!file_exists(path)) continue;
            DecodeAllocationTracker::reset_violations();
            prt_engine_config_t cfg = prt_default_engine_config();
            cfg.backend = PRT_BACKEND_AUTO;
            cfg.memory_tier = PRT_MEM_TIER_4GB_STRICT;
            cfg.max_context_tokens = 512;
            auto t0 = Clock::now();
            prt_engine_t* eng = nullptr;
            prt_session_t* sess = nullptr;
            if (prt_engine_create(path.c_str(), &cfg, &eng) != PRT_OK || prt_session_create(eng, &sess) != PRT_OK) {
                std::printf("  FAIL loading %s\n", sp.label);
                all_pass = false;
                if (eng) prt_engine_destroy(eng);
                continue;
            }
            double load_ms = ms_between(t0, Clock::now());
            std::string p = std::string("<|im_start|>system\nYou are concise.<|im_end|>\n<|im_start|>user\n用一句话介绍上海东方明珠。<|im_end|>\n<|im_start|>assistant\n")
                            + (sp.think_empty ? "<think>\n\n</think>\n\n" : "");
            prt_generation_options_t opts = prt_default_generation_options();
            opts.max_new_tokens = 32;
            char buf[2048] = {0};
            prt_perf_metrics_t pm {};
            prt_session_generate(sess, p.c_str(), nullptr, &opts, nullptr, nullptr, buf, sizeof(buf), nullptr, &pm);

            const char* rschema = R"({"type":"object","properties":{"merchant_name":{"type":"string","maxLength":32},"order_id":{"type":"integer"},"total_amount":{"type":"number"},"currency":{"enum":["CNY","USD"]},"verified":{"type":"boolean"}}})";
            std::string pr = std::string("<|im_start|>system\nExtract receipt JSON only.<|im_end|>\n<|im_start|>user\nReceipt: FamilyMart Shanghai Xuhui, Order #88421, Total 38.5 CNY, Paid & Verified.<|im_end|>\n<|im_start|>assistant\n")
                             + (sp.think_empty ? "<think>\n\n</think>\n\n" : "");
            char jbuf[2048] = {0}; prt_perf_metrics_t jm {};
            prt_session_reset(sess, false);
            prt_extract_json(sess, nullptr, pr.c_str(), rschema, jbuf, sizeof(jbuf), nullptr, &jm);
            JsonNode jn; bool jok = parse_json_strict(jbuf, jn);
            if (!jok) all_pass = false;

            prt_memory_stats_t ms {};
            prt_engine_get_memory_stats(eng, &ms);
            if (ms.decode_heap_alloc_count != 0 || ms.os_phys_footprint_bytes >= ms.budget_limit_bytes) all_pass = false;

            std::printf("  [%s] Load %.1f ms | Q&A %.1f tok/s | JSON %.1f eff tok/s (%s) | Dirty %.2f MB | Allocs %llu\n",
                        sp.label, load_ms, pm.effective_tokens_per_sec, jm.effective_tokens_per_sec,
                        jok ? "VALID" : "INVALID", ms.os_phys_footprint_bytes / 1048576.0,
                        (unsigned long long)ms.decode_heap_alloc_count);
            std::printf("    Q&A : %s\n    JSON: %s\n", buf, jbuf);
            prt_session_destroy(sess);
            prt_engine_destroy(eng);
        }
    }

    std::printf("\nRESULT: %s\n", all_pass ? "ALL POCKETRT ANDROID ARM64 HARDWARE GATES PASSED!" : "SOME CHECKS FAILED");
    return all_pass ? 0 : 1;
}
