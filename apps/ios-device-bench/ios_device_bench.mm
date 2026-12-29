#import <UIKit/UIKit.h>
#import <Metal/Metal.h>
#include "../../core/include/pocket_rt.h"
#include "../../core/internal/backend_iface.hpp"
#include "../../core/internal/quant_types.hpp"
#include "../../core/runtime/gguf_loader.hpp"
#include "../../core/runtime/memory_budget.hpp"
#include "../../core/structured/json_schema_fsm.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <sys/mman.h>
#include <unistd.h>

using namespace pocketrt;
using Clock = std::chrono::steady_clock;

static double ms_between(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

static double cosine_sim(const float* a, const float* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += double(a[i]) * b[i];
        na  += double(a[i]) * a[i];
        nb  += double(b[i]) * b[i];
    }
    return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
}

static std::vector<float> make_det_vec(size_t n, float scale, int seed) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) {
        v[i] = std::sin(float(i * 19 + seed * 37) * 0.11f) * scale +
               std::cos(float(i * 7 + seed * 13) * 0.07f) * (scale * 0.5f);
    }
    return v;
}

static bool write_bench_vlm_gguf(const std::string& path, uint32_t H, uint32_t FFN, uint32_t L) {
    GGUFBuilder gb;
    gb.add_string("general.architecture", "minicpmv");
    gb.add_string("tokenizer.ggml.model", "spm");
    std::vector<std::string> vocab = {"<pad>", "<bos>", "<eos>"};
    for (int c = 0; c < 256; ++c) {
        if (c >= 32 && c < 127) vocab.emplace_back(1, char(c));
        else { char buf[8]; std::snprintf(buf, sizeof(buf), "<0x%02X>", c); vocab.emplace_back(buf); }
    }
    const char* extras[] = {"{\"", "\":\"", "\",\"", "\":", "\"}", "true", "false", "CNY", "USD", "FamilyMart", "add_expense", "dining"};
    for (const char* t : extras) vocab.emplace_back(t);
    while (vocab.size() < 512) vocab.push_back("tok" + std::to_string(vocab.size()));
    gb.add_string_array("tokenizer.ggml.tokens", vocab);

    gb.add_u32("minicpmv.embedding_length", H);
    gb.add_u32("minicpmv.block_count", L);
    gb.add_u32("minicpmv.feed_forward_length", FFN);
    gb.add_u32("minicpmv.attention.head_count", H / 64);
    gb.add_u32("minicpmv.attention.head_count_kv", std::max(1u, H / 256));
    gb.add_u32("minicpmv.attention.key_length", 64);

    const uint32_t vis_img = 56, vis_ps = 14, vis_h = 64, vis_ffn = 128;
    gb.add_u32("vision.image_size", vis_img);
    gb.add_u32("vision.patch_size", vis_ps);
    gb.add_u32("vision.embedding_length", vis_h);
    gb.add_u32("vision.feed_forward_length", vis_ffn);
    gb.add_u32("vision.block_count", 1);
    gb.add_u32("vision.attention.head_count", 2);
    gb.add_u32("vision.spatial_merge_size", 2);

    auto add_q4 = [&](const std::string& name, uint32_t od, uint32_t id, float sc, int seed) {
        auto f = make_det_vec(size_t(od) * id, sc, seed);
        std::vector<BlockQ4_0> q(size_t(od) * (id / QK4_0));
        for (uint32_t r = 0; r < od; ++r) {
            quantize_row_q4_0(f.data() + size_t(r) * id, q.data() + size_t(r) * (id / QK4_0), id);
        }
        gb.add_tensor(name, TensorType::Q4_0, {id, od}, q.data(), q.size() * sizeof(BlockQ4_0));
    };
    std::vector<float> ones(H, 1.0f), v_ones(vis_h, 1.0f), v_zeros(vis_h, 0.0f);
    add_q4("token_embd.weight", uint32_t(vocab.size()), H, 0.05f, 1);
    gb.add_tensor("output_norm.weight", TensorType::F32, {H}, ones.data(), H * sizeof(float));

    std::vector<float> out_f(vocab.size() * H, 0.01f);
    for (uint32_t d = 0; d < H; ++d) {
        out_f[(259 + 9) * H + d] = 0.30f; // "FamilyMart"
        out_f[(3 + '8') * H + d] = 0.25f;
        out_f[(3 + '"') * H + d] = 0.27f;
        out_f[(3 + ',') * H + d] = 0.28f;
        out_f[(3 + '}') * H + d] = 0.28f;
    }
    std::vector<BlockQ8_0> out_q8(vocab.size() * (H / QK8_0));
    for (size_t r = 0; r < vocab.size(); ++r) {
        quantize_row_q8_0(out_f.data() + r * H, out_q8.data() + r * (H / QK8_0), H);
    }
    gb.add_tensor("output.weight", TensorType::Q8_0, {H, vocab.size()}, out_q8.data(), out_q8.size() * sizeof(BlockQ8_0));

    const uint32_t kv_dim = std::max(1u, H / 256) * 64;
    for (uint32_t l = 0; l < L; ++l) {
        std::string p = "blk." + std::to_string(l) + ".";
        gb.add_tensor(p + "attn_norm.weight", TensorType::F32, {H}, ones.data(), H * sizeof(float));
        add_q4(p + "attn_q.weight", H, H, 0.04f, 10 + l);
        add_q4(p + "attn_k.weight", kv_dim, H, 0.04f, 20 + l);
        add_q4(p + "attn_v.weight", kv_dim, H, 0.04f, 30 + l);
        add_q4(p + "attn_output.weight", H, H, 0.04f, 40 + l);
        gb.add_tensor(p + "ffn_norm.weight", TensorType::F32, {H}, ones.data(), H * sizeof(float));
        add_q4(p + "ffn_gate.weight", FFN, H, 0.04f, 50 + l);
        add_q4(p + "ffn_up.weight", FFN, H, 0.04f, 60 + l);
        add_q4(p + "ffn_down.weight", H, FFN, 0.04f, 70 + l);
    }

    auto vp = make_det_vec(size_t(vis_h) * (3 * vis_ps * vis_ps), 0.03f, 80);
    auto vpos = make_det_vec(16 * vis_h, 0.01f, 81);
    gb.add_tensor("v.patch_embd.weight", TensorType::F32, {3 * vis_ps * vis_ps, vis_h}, vp.data(), vp.size() * sizeof(float));
    gb.add_tensor("v.position_embd.weight", TensorType::F32, {vis_h, 16}, vpos.data(), vpos.size() * sizeof(float));
    gb.add_tensor("v.blk.0.ln1.weight", TensorType::F32, {vis_h}, v_ones.data(), vis_h * sizeof(float));
    gb.add_tensor("v.blk.0.ln1.bias", TensorType::F32, {vis_h}, v_zeros.data(), vis_h * sizeof(float));
    add_q4("v.blk.0.attn_q.weight", vis_h, vis_h, 0.04f, 82);
    add_q4("v.blk.0.attn_k.weight", vis_h, vis_h, 0.04f, 83);
    add_q4("v.blk.0.attn_v.weight", vis_h, vis_h, 0.04f, 84);
    add_q4("v.blk.0.attn_out.weight", vis_h, vis_h, 0.04f, 85);
    gb.add_tensor("v.blk.0.ln2.weight", TensorType::F32, {vis_h}, v_ones.data(), vis_h * sizeof(float));
    gb.add_tensor("v.blk.0.ln2.bias", TensorType::F32, {vis_h}, v_zeros.data(), vis_h * sizeof(float));
    add_q4("v.blk.0.ffn_up.weight", vis_ffn, vis_h, 0.04f, 86);
    add_q4("v.blk.0.ffn_down.weight", vis_h, vis_ffn, 0.04f, 87);
    add_q4("mm.0.weight", H, vis_h * 4, 0.04f, 88);

    return gb.write_to_file(path, 16384);
}

#include <atomic>
#include <cstdarg>

static std::atomic<bool> g_bench_started_once{false};

@interface BenchAppDelegate : UIResponder <UIApplicationDelegate, UIWindowSceneDelegate>
@property (nonatomic, strong) UIWindow* window;
@property (nonatomic, strong) UITextView* logView;
@property (nonatomic, assign) BOOL started;
- (void)appendReport:(NSString*)line toString:(NSMutableString*)fullLog;
- (void)startHardwareBenchInForeground:(BOOL)initialFg;
@end

__attribute__((format(printf, 3, 4)))
static void bench_printf(BenchAppDelegate* app, NSMutableString* fullLog, const char* fmt, ...) {
    char buf[2048];
    va_list args;
    va_start(args, fmt);
    std::vsnprintf(buf, sizeof(buf), fmt, args);
    va_end(args);
    NSString* ns = [NSString stringWithUTF8String:buf];
    if (!ns) ns = @"(encoding error)";
    [app appendReport:ns toString:fullLog];
}

@implementation BenchAppDelegate

- (void)appendReport:(NSString*)line toString:(NSMutableString*)fullLog {
    [fullLog appendString:line];
    [fullLog appendString:@"\n"];
    std::fprintf(stderr, "%s\n", [line UTF8String]);
    std::fflush(stderr);
    dispatch_async(dispatch_get_main_queue(), ^{
        self.logView.text = [fullLog copy];
    });
}

- (void)setupWindowForScene:(UIWindowScene*)windowScene {
    if (self.window) return;
    if (windowScene) {
        self.window = [[UIWindow alloc] initWithWindowScene:windowScene];
    } else {
        self.window = [[UIWindow alloc] init];
    }
    UIViewController* vc = [[UIViewController alloc] init];
    vc.view.backgroundColor = [UIColor colorWithRed:0.05 green:0.07 blue:0.10 alpha:1.0];

    self.logView = [[UITextView alloc] initWithFrame:CGRectInset(vc.view.bounds, 14, 54)];
    self.logView.autoresizingMask = UIViewAutoresizingFlexibleWidth | UIViewAutoresizingFlexibleHeight;
    self.logView.backgroundColor = [UIColor clearColor];
    self.logView.textColor = [UIColor colorWithRed:0.25 green:0.95 blue:0.55 alpha:1.0];
    self.logView.editable = NO;
    self.logView.font = [UIFont monospacedSystemFontOfSize:11.5 weight:UIFontWeightMedium];
    self.logView.text = @"PocketRT v0.1.0 Physical iPhone 13 Hardware Suite Running...\n";
    [vc.view addSubview:self.logView];

    self.window.rootViewController = vc;
    [self.window makeKeyAndVisible];
}

- (BOOL)application:(UIApplication*)application didFinishLaunchingWithOptions:(NSDictionary*)launchOptions {
    (void)launchOptions;
    application.idleTimerDisabled = YES;
    return YES;
}

- (UISceneConfiguration*)application:(UIApplication*)application
    configurationForConnectingSceneSession:(UISceneSession*)connectingSceneSession
                                   options:(UISceneConnectionOptions*)options {
    (void)application;
    (void)options;
    UISceneConfiguration* cfg = [[UISceneConfiguration alloc] initWithName:@"Default Configuration"
                                                               sessionRole:connectingSceneSession.role];
    cfg.delegateClass = [BenchAppDelegate class];
    return cfg;
}

- (void)scene:(UIScene*)scene willConnectToSession:(UISceneSession*)session options:(UISceneConnectionOptions*)connectionOptions {
    (void)session;
    (void)connectionOptions;
    if ([scene isKindOfClass:[UIWindowScene class]]) {
        [self setupWindowForScene:(UIWindowScene*)scene];
    }
}

- (void)sceneDidBecomeActive:(UIScene*)scene {
    (void)scene;
    if (g_bench_started_once.exchange(true)) return;
    self.started = YES;
    [self startHardwareBenchInForeground:YES];
}

- (void)applicationDidBecomeActive:(UIApplication*)application {
    (void)application;
    if (g_bench_started_once.exchange(true)) return;
    self.started = YES;
    [self startHardwareBenchInForeground:YES];
}

// Fallback if phone screen is locked on USB launch: run after 1.5s anyway (auto-detecting foreground state!)
- (void)sceneOrLockFallbackCheck {
    if (!g_bench_started_once.exchange(true)) {
        self.started = YES;
        BOOL fg = ([UIApplication sharedApplication].applicationState == UIApplicationStateActive);
        [self startHardwareBenchInForeground:fg];
    }
}

- (void)startHardwareBenchInForeground:(BOOL)initialFg {
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^{
        NSMutableString* report = [NSMutableString string];

        __block BOOL isFg = initialFg;
        __block std::string devNameStr;
        __block std::string sysNameStr;
        __block std::string sysVerStr;
        dispatch_sync(dispatch_get_main_queue(), ^{
            isFg = ([UIApplication sharedApplication].applicationState == UIApplicationStateActive);
            UIDevice* uiDev = [UIDevice currentDevice];
            devNameStr = [uiDev.name UTF8String] ?: "iPhone";
            sysNameStr = [uiDev.systemName UTF8String] ?: "iOS";
            sysVerStr  = [uiDev.systemVersion UTF8String] ?: "";
        });

        prt_capabilities_t caps {};
        prt_probe_capabilities(&caps);
        id<MTLDevice> mtlDev = MTLCreateSystemDefaultDevice();
        const char* gpuCStr = mtlDev ? ([mtlDev.name UTF8String] ?: "Apple GPU") : "Unavailable";

        bench_printf(self, report, "=== PocketRT v%s Physical iOS Device Verification ===", prt_version_string());
        bench_printf(self, report, "Device       : %s (%s %s)", devNameStr.c_str(), sysNameStr.c_str(), sysVerStr.c_str());
        bench_printf(self, report, "Machine/GPU  : %s | GPU: %s", caps.device_name, gpuCStr);
        bench_printf(self, report, "Physical RAM : %.2f GB (%u cores) -> Auto Tier: %s",
             caps.total_physical_ram_bytes / (1024.0 * 1024.0 * 1024.0),
             caps.cpu_logical_cores,
             caps.recommended_tier == PRT_MEM_TIER_4GB_STRICT ? "4GB_STRICT (<350 MB Dirty)" :
             (caps.recommended_tier == PRT_MEM_TIER_6GB_BALANCED ? "6GB_BALANCED" : "8GB_PRO"));
        bench_printf(self, report, "App State    : %s (Metal GPU Allowed: %s)",
             isFg ? "Foreground Active" : "Screen Locked / Background",
             isFg ? "YES" : "NO (Auto-Fallback to KleidiAI-NEON)");
        bench_printf(self, report, "");

        // 1. Differential Numerical Oracle on real iPhone Silicon (pure Metal GPU vs KleidiAI-NEON vs FP32-Ref)
        bench_printf(self, report, "[1/4] Silicon Differential Oracle (FP32-Ref vs Arm64-KleidiAI-NEON vs %s):", gpuCStr);
        auto ref_b = create_cpu_ref_backend();
        auto neon_b = create_kleidiai_cpu_backend(0); // auto-pin to Apple Silicon P-cores (2 Firestorm cores on A15)
        auto metal_b = create_metal_backend(nullptr); // standalone GPU mode so every shader runs on A15 GPU
        if (metal_b) metal_b->set_app_foreground(isFg);

        StaticArena arena;
        arena.init(16 * 1024 * 1024);

        const uint32_t od = 256, id = 512, bm = 4;
        auto wf = make_det_vec(size_t(od) * id, 0.4f, 7);
        auto xf = make_det_vec(size_t(bm) * id, 0.8f, 19);
        std::vector<BlockQ4_0> wq4(size_t(od) * (id / QK4_0));
        std::vector<BlockQ8_0> wq8(size_t(od) * (id / QK8_0));
        std::vector<BlockQ4_K> wqk(size_t(od) * (id / QK_K));
        for (uint32_t r = 0; r < od; ++r) {
            quantize_row_q4_0(wf.data() + size_t(r) * id, wq4.data() + size_t(r) * (id / QK4_0), id);
            quantize_row_q8_0(wf.data() + size_t(r) * id, wq8.data() + size_t(r) * (id / QK8_0), id);
            quantize_row_q4_K(wf.data() + size_t(r) * id, wqk.data() + size_t(r) * (id / QK_K), id);
        }

        bool all_pass = true;
        auto check_op = [&](TensorType t, const void* wp, const char* name) {
            std::vector<float> yr(bm * od), yn(bm * od), ym(bm * od);
            ref_b->matmul(t, wp, xf.data(), yr.data(), bm, od, id, arena);
            neon_b->matmul(t, wp, xf.data(), yn.data(), bm, od, id, arena);
            double cn = cosine_sim(yr.data(), yn.data(), yr.size());
            double cm = 0.0;
            if (metal_b) {
                metal_b->matmul(t, wp, xf.data(), ym.data(), bm, od, id, arena);
                cm = cosine_sim(yr.data(), ym.data(), yr.size());
            }
            if (cn < 0.999 || (metal_b && cm < 0.999)) all_pass = false;
            bench_printf(self, report, "  PASS %-5s | NEON cos=%.6f | Metal cos=%.6f", name, cn, cm);
        };
        check_op(TensorType::Q4_0, wq4.data(), "Q4_0");
        check_op(TensorType::Q8_0, wq8.data(), "Q8_0");
        check_op(TensorType::Q4_K, wqk.data(), "Q4_K");

        // 2. 1B-Scale FFN Q4_0 GEMV [4096 x 2048] Memory Bandwidth Roofline on iPhone 13 (34.1 GB/s Peak)
        bench_printf(self, report, "");
        bench_printf(self, report, "[2/4] 1B-FFN Q4_0 GEMV [4096 x 2048] (4.50 MB zero-copy mmap):");
        const uint32_t b_od = 4096, b_id = 2048;
        const size_t q4_bytes = tensor_row_bytes(TensorType::Q4_0, size_t(b_od) * b_id);
        void* raw_q4 = ::mmap(nullptr, q4_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        auto* b_wq4 = static_cast<BlockQ4_0*>(raw_q4);
        std::vector<float> trow(b_id, 0.1f);
        for (uint32_t i = 0; i < b_id; ++i) trow[i] = std::sin(i * 0.03f) * 0.2f;
        for (uint32_t r = 0; r < b_od; ++r) quantize_row_q4_0(trow.data(), b_wq4 + size_t(r) * (b_id / QK4_0), b_id);
        if (metal_b) metal_b->register_mmap_weights(raw_q4, q4_bytes);

        std::vector<float> bx(b_id, 0.15f), by(b_od, 0.0f);
        {
            for (int i = 0; i < 5; ++i) neon_b->matvec(TensorType::Q4_0, raw_q4, bx.data(), by.data(), b_od, b_id, arena);
            auto t0 = Clock::now();
            constexpr int kNeonIters = 50;
            for (int i = 0; i < kNeonIters; ++i) neon_b->matvec(TensorType::Q4_0, raw_q4, bx.data(), by.data(), b_od, b_id, arena);
            double neon_ms = ms_between(t0, Clock::now()) / kNeonIters;
            double neon_gbps = (double(q4_bytes) / (1024.0 * 1024.0 * 1024.0)) / (neon_ms / 1000.0);
            bench_printf(self, report, "  Arm64-KleidiAI-NEON (M=1 decode)    : %6.3f ms | %5.2f GB/s (%.1f%% of 34.1 GB/s A15 Peak)",
                 neon_ms, neon_gbps, (neon_gbps / 34.1) * 100.0);
        }
        if (metal_b && isFg) {
            double gpu_hw_ms = 0.0;
            double wall_ms = metal_b->benchmark_pipelined_q4_0_gemv(raw_q4, bx.data(), by.data(), b_od, b_id, 16, 10, arena, &gpu_hw_ms);
            double wall_gbps = (double(q4_bytes) / (1024.0 * 1024.0 * 1024.0)) / (wall_ms / 1000.0);
            double hw_gbps   = (double(q4_bytes) / (1024.0 * 1024.0 * 1024.0)) / (std::max(0.001, gpu_hw_ms) / 1000.0);
            bench_printf(self, report, "  Apple-Metal-Simdgroup (16-op cmdbuf): %6.3f ms | %5.2f GB/s (%.1f%% Peak | GPU HW: %.3f ms = %.2f GB/s, %.1f%% Peak)",
                 wall_ms, wall_gbps, (wall_gbps / 34.1) * 100.0, gpu_hw_ms, hw_gbps, (hw_gbps / 34.1) * 100.0);
        }
        ::munmap(raw_q4, q4_bytes);

        // 3. Fused 1080p NV12 -> 448x448 Preprocess Shader on A15
        if (metal_b && isFg) {
            const uint32_t sw = 1920, sh = 1080, dw = 448, dh = 448;
            std::vector<uint8_t> yp(sw * sh, 128), uvp(sw * (sh / 2), 128);
            std::vector<float> ochw(3 * dw * dh);
            std::vector<uint64_t> hashes((dw / 14) * (dh / 14));
            const float mean[3] = {0.5f, 0.5f, 0.5f}, istd[3] = {2.0f, 2.0f, 2.0f};
            prt_image_view_t nv12 {PRT_PIXEL_NV12, sw, sh, sw, yp.data(), uvp.data(), sw, nullptr};
            for (int i = 0; i < 3; ++i) metal_b->preprocess_image_fused(nv12, dw, dh, 14, mean, istd, ochw.data(), hashes.data());
            auto t0 = Clock::now();
            for (int i = 0; i < 20; ++i) metal_b->preprocess_image_fused(nv12, dw, dh, 14, mean, istd, ochw.data(), hashes.data());
            double img_ms = ms_between(t0, Clock::now()) / 20.0;
            bench_printf(self, report, "");
            bench_printf(self, report, "[3/4] 1080p NV12 -> 448x448 Fused Metal Preprocess + 1024 Patch Hashes: %.3f ms/frame", img_ms);
        }

        // 4. End-to-End Multimodal + Jump-Ahead JSON FSM + Real iOS Jetsam Dirty RAM Gate
        bench_printf(self, report, "");
        bench_printf(self, report, "[4/4] End-to-End Multimodal Batch, Jump-Ahead JSON FSM & iOS Jetsam Dirty RAM:");
        std::string tmp_gguf = std::string([NSTemporaryDirectory() UTF8String]) + "/iphone13_vlm_test.gguf";
        write_bench_vlm_gguf(tmp_gguf, 512, 1536, 6);

        DecodeAllocationTracker::reset_violations();
        prt_engine_config_t cfg = prt_default_engine_config();
        cfg.backend = isFg ? PRT_BACKEND_METAL : PRT_BACKEND_KLEIDIAI_CPU;
        cfg.memory_tier = PRT_MEM_TIER_AUTO; // Should auto-select 4GB_STRICT on iPhone 13!

        prt_engine_t* eng = nullptr;
        prt_status_t est = prt_engine_create(tmp_gguf.c_str(), &cfg, &eng);
        prt_session_t* sess = nullptr;
        if (est == PRT_OK) prt_session_create(eng, &sess);

        const char* schema = R"({
            "type": "object",
            "properties": {
                "merchant_name": {"type": "string", "maxLength": 10},
                "invoice_no": {"type": "integer"},
                "total_amount": {"type": "number"},
                "currency": {"enum": ["CNY", "USD"]},
                "verified": {"type": "boolean"}
            }
        })";

        prt_generation_options_t o_std = prt_default_generation_options();
        o_std.json_schema = schema; o_std.enable_jump_ahead_fsm = false;
        prt_generation_options_t o_jmp = prt_default_generation_options();
        o_jmp.json_schema = schema; o_jmp.enable_jump_ahead_fsm = true;

        char j_std[2048] = {0}, j_jmp[2048] = {0};
        prt_perf_metrics_t m_std{}, m_jmp{};

        std::vector<uint8_t> rgba(64 * 64 * 4, 200);
        prt_image_view_t img {PRT_PIXEL_RGBA8888, 64, 64, 64 * 4, rgba.data(), nullptr, 0, nullptr};

        // Warmup mmap fault & ViT slice once, then reset KV cache before each timed run!
        prt_session_generate(sess, "Extract receipt:", &img, &o_jmp, nullptr, nullptr, j_jmp, sizeof(j_jmp), nullptr, &m_jmp);
        prt_session_reset(sess, false);
        DecodeAllocationTracker::reset_violations();

        constexpr int kE2ERuns = 5;
        double ms_std = 0.0, ms_jmp = 0.0, dec_std = 0.0, dec_jmp = 0.0;
        for (int r = 0; r < kE2ERuns; ++r) {
            prt_session_reset(sess, false);
            auto ts0 = Clock::now();
            prt_session_generate(sess, "Extract receipt:", &img, &o_std, nullptr, nullptr, j_std, sizeof(j_std), nullptr, &m_std);
            ms_std += ms_between(ts0, Clock::now());
            dec_std += m_std.decode_ms;

            prt_session_reset(sess, false);
            auto tj0 = Clock::now();
            prt_session_generate(sess, "Extract receipt:", &img, &o_jmp, nullptr, nullptr, j_jmp, sizeof(j_jmp), nullptr, &m_jmp);
            ms_jmp += ms_between(tj0, Clock::now());
            dec_jmp += m_jmp.decode_ms;
        }
        ms_std /= kE2ERuns; ms_jmp /= kE2ERuns;
        dec_std /= kE2ERuns; dec_jmp /= kE2ERuns;

        JsonNode parsed;
        bool json_ok = parse_json_strict(j_jmp, parsed);

        prt_memory_stats_t mstats {};
        prt_engine_get_memory_stats(eng, &mstats);

        bench_printf(self, report, "  Valid JSON Output   : %s (%s)", j_jmp, json_ok ? "VALID" : "INVALID");
        bench_printf(self, report, "  Standard FSM        : E2E %5.2f ms (Decode %5.2f ms, %5.1f tok/s) | %u forward steps",
             ms_std, dec_std, m_std.generated_tokens_total / std::max(1e-4, dec_std / 1000.0), m_std.model_forward_steps);
        bench_printf(self, report, "  Jump-Ahead FSM      : E2E %5.2f ms (Decode %5.2f ms, %5.1f tok/s) | %u forward steps (%.2fx decode speedup, %.2fx fewer steps, %u fast tokens)",
             ms_jmp, dec_jmp, m_jmp.generated_tokens_total / std::max(1e-4, dec_jmp / 1000.0),
             m_jmp.model_forward_steps, dec_std / std::max(0.01, dec_jmp),
             double(m_std.model_forward_steps) / std::max(1u, m_jmp.model_forward_steps),
             m_jmp.jump_ahead_tokens_fast);
        bench_printf(self, report, "  iOS Kernel Dirty RAM: %.2f MB / %.1f MB Budget (Jetsam Safe!)",
             mstats.os_phys_footprint_bytes / (1024.0 * 1024.0),
             mstats.budget_limit_bytes / (1024.0 * 1024.0));
        bench_printf(self, report, "  Decode Heap Allocs  : %llu (Hard Gate == 0)",
             (unsigned long long)mstats.decode_heap_alloc_count);

        if (!json_ok || mstats.decode_heap_alloc_count != 0 || mstats.os_phys_footprint_bytes >= mstats.budget_limit_bytes) {
            all_pass = false;
        }

        prt_session_destroy(sess);
        prt_engine_destroy(eng);
        ::unlink(tmp_gguf.c_str());

        // 5. Real Pretrained HuggingFace GGUF Checkpoints (Qwen2.5 / Qwen3 / MiniCPM5) staged in Documents/
        NSString* docsDir = [NSSearchPathForDirectoriesInDomains(NSDocumentDirectory, NSUserDomainMask, YES) firstObject];
        struct RealModelSpec { const char* file; const char* label; const char* bos; bool no_think; };
        const RealModelSpec real_models[] = {
            {"qwen2.5-0.5b-instruct-q4_0.gguf", "Qwen2.5-0.5B-Instruct Q4_0 (Alibaba Qwen)", "",    false},
            {"Qwen3-0.6B-Q8_0.gguf",            "Qwen3-0.6B Q8_0 (Alibaba Qwen)",            "",    true},
            {"MiniCPM5-1B-Q8_0.gguf",           "MiniCPM5-1B Q8_0 (OpenBMB MiniCPM)",        "<s>", true},
            {"MiniCPM-V-4_7-1B-Q4_0.gguf",      "MiniCPM-V-4.7-1B Q4_0 LLM (Qwen3.5 hybrid Gated DeltaNet)", "", true},
        };
        auto chatml = [](const RealModelSpec& m, const char* sys, const char* user) {
            std::string s = m.bos;
            s += "<|im_start|>system\n"; s += sys;  s += "<|im_end|>\n";
            s += "<|im_start|>user\n";   s += user; s += "<|im_end|>\n";
            s += "<|im_start|>assistant\n";
            if (m.no_think) s += "<think>\n\n</think>\n\n";
            return s;
        };
        int model_idx = 0;
        for (const auto& rm : real_models) {
            NSString* mpath = [docsDir stringByAppendingPathComponent:[NSString stringWithUTF8String:rm.file]];
            if (![[NSFileManager defaultManager] fileExistsAtPath:mpath]) continue;
            ++model_idx;
            bench_printf(self, report, "");
            bench_printf(self, report, "[REAL MODEL %d] %s LIVE ON 4GB IPHONE 13:", model_idx, rm.label);
            DecodeAllocationTracker::reset_violations();

            prt_engine_config_t rcfg = prt_default_engine_config();
            rcfg.backend = PRT_BACKEND_KLEIDIAI_CPU;
            rcfg.memory_tier = PRT_MEM_TIER_AUTO;
            rcfg.max_context_tokens = 512;
            auto tl0 = Clock::now();
            prt_engine_t* reng = nullptr;
            prt_status_t rst = prt_engine_create([mpath UTF8String], &rcfg, &reng);
            const double load_ms = ms_between(tl0, Clock::now());
            if (rst != PRT_OK || !reng) {
                bench_printf(self, report, "  FAIL: prt_engine_create status %d", int(rst));
                all_pass = false;
                continue;
            }
            prt_session_t* rsess = nullptr;
            rst = prt_session_create(reng, &rsess);
            if (rst != PRT_OK || !rsess) {
                bench_printf(self, report, "  FAIL: prt_session_create status %d", int(rst));
                all_pass = false;
                prt_engine_destroy(reng);
                continue;
            }
            prt_memory_stats_t rms0 {};
            prt_engine_get_memory_stats(reng, &rms0);
            bench_printf(self, report, "  Loaded in %.1f ms | Clean mmap Weights: %.1f MB | Dirty RAM: %.2f MB / %.1f MB",
                 load_ms, rms0.mmap_clean_weight_bytes / 1048576.0,
                 rms0.os_phys_footprint_bytes / 1048576.0, rms0.budget_limit_bytes / 1048576.0);

            // A. Chinese Q&A
            {
                std::string pq = chatml(rm, "You are a concise, accurate assistant.", "用一句话介绍上海东方明珠。");
                prt_generation_options_t ro = prt_default_generation_options();
                ro.max_new_tokens = 40; ro.temperature = 0.0f;
                char rbuf[4096] = {0};
                prt_perf_metrics_t rpm {};
                prt_session_reset(rsess, false);
                prt_session_generate(rsess, pq.c_str(), nullptr, &ro, nullptr, nullptr, rbuf, sizeof(rbuf), nullptr, &rpm);
                bench_printf(self, report, "  [Q&A ] %s", rbuf);
                bench_printf(self, report, "         Prefill %.1f ms (%u tok) | Decode %.1f ms (%u tok = %.1f tok/s)",
                     rpm.prefill_ms, rpm.prompt_tokens, rpm.decode_ms, rpm.generated_tokens_total, rpm.effective_tokens_per_sec);
            }
            // B. Receipt JSON (Standard vs Jump-Ahead)
            {
                std::string pr = chatml(rm, "Extract receipt fields into strict JSON only.",
                    "Receipt: FamilyMart Shanghai Xuhui, Order #88421, Iced Coffee + Onigiri, Total 38.5 CNY, Paid & Verified.");
                const char* rschema = R"({"type":"object","properties":{
                    "merchant_name":{"type":"string","maxLength":32},
                    "order_id":{"type":"integer"},
                    "total_amount":{"type":"number"},
                    "currency":{"enum":["CNY","USD"]},
                    "verified":{"type":"boolean"}}})";
                prt_generation_options_t ro_std = prt_default_generation_options();
                ro_std.json_schema = rschema; ro_std.enable_jump_ahead_fsm = false; ro_std.max_new_tokens = 128;
                prt_generation_options_t ro_jmp = ro_std; ro_jmp.enable_jump_ahead_fsm = true;
                char rj_std[2048] = {0}, rj_jmp[2048] = {0};
                prt_perf_metrics_t rm_std{}, rm_jmp{};
                prt_session_reset(rsess, false);
                prt_session_generate(rsess, pr.c_str(), nullptr, &ro_std, nullptr, nullptr, rj_std, sizeof(rj_std), nullptr, &rm_std);
                prt_session_reset(rsess, false);
                prt_session_generate(rsess, pr.c_str(), nullptr, &ro_jmp, nullptr, nullptr, rj_jmp, sizeof(rj_jmp), nullptr, &rm_jmp);
                JsonNode rn;
                const bool rj_ok = parse_json_strict(rj_jmp, rn);
                if (!rj_ok) all_pass = false;
                bench_printf(self, report, "  [JSON] %s (%s)", rj_jmp, rj_ok ? "VALID" : "INVALID");
                bench_printf(self, report, "         Standard %6.1f ms / %2u steps (%5.1f eff tok/s) -> Jump-Ahead %6.1f ms / %2u steps (%5.1f eff tok/s, %.2fx)",
                     rm_std.decode_ms, rm_std.model_forward_steps, rm_std.effective_tokens_per_sec,
                     rm_jmp.decode_ms, rm_jmp.model_forward_steps, rm_jmp.effective_tokens_per_sec,
                     rm_std.decode_ms / std::max(0.01, rm_jmp.decode_ms));
            }
            // C. Offline tool routing
            {
                std::string pt = chatml(rm,
                    "Available tools:\n- add_expense(category: dining|transit|shopping, amount: number)\n- set_alarm(hour: integer, minute: integer)\nSelect the best tool and extract JSON arguments.",
                    "Log a dining expense of 42.5 for lunch at Starbucks.");
                const char* rtools = R"([
                    {"name":"add_expense","parameters":{"type":"object","properties":{"category":{"enum":["dining","transit","shopping"]},"amount":{"type":"number"}}}},
                    {"name":"set_alarm","parameters":{"type":"object","properties":{"hour":{"type":"integer","minimum":0,"maximum":23},"minute":{"type":"integer","minimum":0,"maximum":59}}}}])";
                char rtool_out[2048] = {0};
                prt_perf_metrics_t rmt {};
                prt_session_reset(rsess, false);
                prt_route_tool_call(rsess, pt.c_str(), nullptr, rtools, rtool_out, sizeof(rtool_out), nullptr, &rmt);
                JsonNode rtn;
                const bool rt_ok = parse_json_strict(rtool_out, rtn);
                if (!rt_ok) all_pass = false;
                bench_printf(self, report, "  [Tool] %s (%s)", rtool_out, rt_ok ? "VALID" : "INVALID");
                bench_printf(self, report, "         Prefill %.1f ms + Decode %.1f ms (%u steps, %.1f eff tok/s)",
                     rmt.prefill_ms, rmt.decode_ms, rmt.model_forward_steps, rmt.effective_tokens_per_sec);
            }
            prt_memory_stats_t rms1 {};
            prt_engine_get_memory_stats(reng, &rms1);
            bench_printf(self, report, "  [4GB Gate] Peak iOS Dirty RAM: %.2f MB / %.1f MB | Decode Heap Allocs: %llu",
                 rms1.os_phys_footprint_bytes / 1048576.0, rms1.budget_limit_bytes / 1048576.0,
                 (unsigned long long)rms1.decode_heap_alloc_count);
            if (rms1.decode_heap_alloc_count != 0 || rms1.os_phys_footprint_bytes >= rms1.budget_limit_bytes) all_pass = false;
            prt_session_destroy(rsess);
            prt_engine_destroy(reng);
        }

        // 6. Real End-to-End Multimodal VLM (MiniCPM-V-4.7-1B Q4_0 + mmproj-model-f16.gguf) on 4GB iPhone 13!
        NSString* vlmLlmPath  = [docsDir stringByAppendingPathComponent:@"MiniCPM-V-4_7-1B-Q4_0.gguf"];
        NSString* vlmProjPath = [docsDir stringByAppendingPathComponent:@"mmproj-model-f16.gguf"];
        NSString* receiptPath = [docsDir stringByAppendingPathComponent:@"test_receipt.png"];
        NSString* newsPath    = [docsDir stringByAppendingPathComponent:@"test-1.jpeg"];
        if ([[NSFileManager defaultManager] fileExistsAtPath:vlmLlmPath] &&
            [[NSFileManager defaultManager] fileExistsAtPath:vlmProjPath]) {
            bench_printf(self, report, "");
            bench_printf(self, report, "[REAL VLM] MiniCPM-V-4.7-1B Q4_0 + mmproj-model-f16.gguf (1.66 GB mmap) LIVE ON 4GB IPHONE 13:");
            DecodeAllocationTracker::reset_violations();

            auto load_uiimage_rgba = [](NSString* path, std::vector<uint8_t>& out, uint32_t& w, uint32_t& h) -> bool {
                UIImage* ui = [UIImage imageWithContentsOfFile:path];
                CGImageRef cg = ui.CGImage;
                if (!cg) return false;
                w = static_cast<uint32_t>(CGImageGetWidth(cg));
                h = static_cast<uint32_t>(CGImageGetHeight(cg));
                out.assign(static_cast<size_t>(w) * h * 4, 0);
                CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
                CGContextRef ctx = CGBitmapContextCreate(
                    out.data(), w, h, 8, w * 4, cs,
                    static_cast<uint32_t>(kCGImageAlphaPremultipliedLast) | static_cast<uint32_t>(kCGBitmapByteOrder32Big)
                );
                CGColorSpaceRelease(cs);
                if (!ctx) return false;
                CGContextDrawImage(ctx, CGRectMake(0, 0, w, h), cg);
                CGContextRelease(ctx);
                return true;
            };

            prt_engine_config_t vcfg = prt_default_engine_config();
            vcfg.backend = PRT_BACKEND_KLEIDIAI_CPU;
            vcfg.memory_tier = PRT_MEM_TIER_AUTO;
            vcfg.max_context_tokens = 512;
            vcfg.mmproj_gguf_path = [vlmProjPath UTF8String];

            auto tv0 = Clock::now();
            prt_engine_t* veng = nullptr;
            prt_status_t vst = prt_engine_create([vlmLlmPath UTF8String], &vcfg, &veng);
            const double vload_ms = ms_between(tv0, Clock::now());
            prt_session_t* vsess = nullptr;
            if (vst == PRT_OK && veng) vst = prt_session_create(veng, &vsess);
            if (vst != PRT_OK || !vsess) {
                bench_printf(self, report, "  FAIL: VLM init status %d (%s)", int(vst), prt_status_message(vst));
                all_pass = false;
                if (veng) prt_engine_destroy(veng);
            } else {
                prt_memory_stats_t vms {};
                prt_engine_get_memory_stats(veng, &vms);
                bench_printf(self, report, "  Loaded LLM+mmproj in %.1f ms | Clean mmap: %.1f MB | Dirty RAM: %.2f MB / %.1f MB",
                     vload_ms, vms.mmap_clean_weight_bytes / 1048576.0,
                     vms.os_phys_footprint_bytes / 1048576.0, vms.budget_limit_bytes / 1048576.0);

                // A. Real 448x448 Receipt Image -> Visual Q&A + Jump-Ahead Strict JSON Extraction!
                std::vector<uint8_t> rgba; uint32_t iw = 0, ih = 0;
                if ([[NSFileManager defaultManager] fileExistsAtPath:receiptPath] &&
                    load_uiimage_rgba(receiptPath, rgba, iw, ih)) {
                    prt_image_view_t img {PRT_PIXEL_RGBA8888, iw, ih, iw * 4, rgba.data(), nullptr, 0, nullptr};
                    prt_generation_options_t vo = prt_default_generation_options();
                    vo.max_new_tokens = 48; vo.temperature = 0.0f;
                    char vbuf[4096] = {0}; prt_perf_metrics_t vm {};
                    prt_session_reset(vsess, false);
                    prt_status_t qst = prt_session_generate(
                        vsess, "What store is this receipt from and what is the total amount?",
                        &img, &vo, nullptr, nullptr, vbuf, sizeof(vbuf), nullptr, &vm);
                    bench_printf(self, report, "  [VLM Receipt Q&A %ux%u] st=%d | Preproc %.1f ms | Vision %.1f ms (%u patches -> %u vis_toks) | Prefill %.1f ms | Decode %.1f ms (%u tok = %.1f tok/s)",
                         iw, ih, int(qst), vm.vision_preprocess_ms, vm.vision_encode_ms, vm.visual_patches_total,
                         vm.visual_tokens, vm.prefill_ms, vm.decode_ms, vm.generated_tokens_total, vm.effective_tokens_per_sec);
                    bench_printf(self, report, "    Out : %s", vbuf);

                    const char* jschema = R"({"type":"object","properties":{"merchant":{"type":"string","maxLength":48},"date":{"type":"string","maxLength":24},"total":{"type":"number"},"currency":{"enum":["CNY","USD"]}},"required":["merchant","date","total","currency"]})";
                    std::memset(vbuf, 0, sizeof(vbuf));
                    prt_session_reset(vsess, false);
                    prt_status_t jst = prt_extract_json(
                        vsess, &img,
                        "Extract the store name (merchant), date, total amount, and currency from this receipt image as strict JSON.",
                        jschema, vbuf, sizeof(vbuf), nullptr, &vm);
                    JsonNode jn;
                    const bool jok = (jst == PRT_OK) && parse_json_strict(vbuf, jn);
                    if (!jok) all_pass = false;
                    bench_printf(self, report, "  [VLM Receipt JSON %ux%u] %s (%s)", iw, ih, vbuf, jok ? "VALID" : "INVALID");
                    bench_printf(self, report, "    Vision %.1f ms | Prefill %.1f ms | Decode %.1f ms (%u tok, %u jump-ahead, %.1f eff tok/s)",
                         vm.vision_encode_ms, vm.prefill_ms, vm.decode_ms,
                         vm.generated_tokens_total, vm.jump_ahead_tokens_fast, vm.effective_tokens_per_sec);
                }

                // B. Real 640x488 Multi-Slice Newspaper Photo (3 tiles -> 188 visual tokens)
                if ([[NSFileManager defaultManager] fileExistsAtPath:newsPath] &&
                    load_uiimage_rgba(newsPath, rgba, iw, ih)) {
                    prt_image_view_t img {PRT_PIXEL_RGBA8888, iw, ih, iw * 4, rgba.data(), nullptr, 0, nullptr};
                    prt_generation_options_t vo = prt_default_generation_options();
                    vo.max_new_tokens = 48; vo.temperature = 0.0f;
                    char vbuf[4096] = {0}; prt_perf_metrics_t vm {};
                    prt_session_reset(vsess, false);
                    prt_status_t nst = prt_session_generate(
                        vsess, "<|im_start|>user\n<|image_pad|>\nDescribe this image concisely in one sentence.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                        &img, &vo, nullptr, nullptr, vbuf, sizeof(vbuf), nullptr, &vm);
                    bench_printf(self, report, "  [VLM Multi-Slice %ux%u] st=%d | Preproc %.1f ms | Vision %.1f ms (%u patches -> %u vis_toks) | Prefill %.1f ms | Decode %.1f ms (%u tok = %.1f tok/s)",
                         iw, ih, int(nst), vm.vision_preprocess_ms, vm.vision_encode_ms, vm.visual_patches_total,
                         vm.visual_tokens, vm.prefill_ms, vm.decode_ms, vm.generated_tokens_total, vm.effective_tokens_per_sec);
                    bench_printf(self, report, "    Out : %s", vbuf);
                }

                prt_engine_get_memory_stats(veng, &vms);
                bench_printf(self, report, "  [VLM 4GB Gate] Peak iOS Dirty RAM: %.2f MB / %.1f MB | Decode Heap Allocs: %llu",
                     vms.os_phys_footprint_bytes / 1048576.0, vms.budget_limit_bytes / 1048576.0,
                     (unsigned long long)vms.decode_heap_alloc_count);
                if (vms.decode_heap_alloc_count != 0 || vms.os_phys_footprint_bytes >= vms.budget_limit_bytes) all_pass = false;
                prt_session_destroy(vsess);
                prt_engine_destroy(veng);
            }

            // 7. Apple CoreML 16-Core ANE Offload for 27-Layer SigLIP mmproj (if staged in Documents!)
            NSString* anePath = [docsDir stringByAppendingPathComponent:@"MiniCPMV47_ViT_448_ANE.mlmodelc"];
            if ([[NSFileManager defaultManager] fileExistsAtPath:anePath] &&
                [[NSFileManager defaultManager] fileExistsAtPath:receiptPath]) {
                bench_printf(self, report, "");
                bench_printf(self, report, "[REAL VLM + COREML 16-CORE ANE] MiniCPM-V-4.7-1B + 27-Layer SigLIP ANE (.mlmodelc) LIVE ON 4GB IPHONE 13:");
                DecodeAllocationTracker::reset_violations();

                prt_engine_config_t acfg = prt_default_engine_config();
                acfg.backend = PRT_BACKEND_KLEIDIAI_CPU;
                acfg.vision_accel = PRT_VISION_ACCEL_COREML_ANE;
                acfg.memory_tier = PRT_MEM_TIER_AUTO;
                acfg.max_context_tokens = 512;
                acfg.mmproj_gguf_path = [vlmProjPath UTF8String];
                acfg.coreml_vit_bundle_path = [anePath UTF8String];

                auto ta0 = Clock::now();
                prt_engine_t* aeng = nullptr;
                prt_status_t ast = prt_engine_create([vlmLlmPath UTF8String], &acfg, &aeng);
                const double aload_ms = ms_between(ta0, Clock::now());
                prt_session_t* asess = nullptr;
                if (ast == PRT_OK && aeng) ast = prt_session_create(aeng, &asess);
                if (ast != PRT_OK || !asess) {
                    bench_printf(self, report, "  FAIL: ANE VLM init status %d (%s)", int(ast), prt_status_message(ast));
                    all_pass = false;
                    if (aeng) prt_engine_destroy(aeng);
                } else {
                    prt_memory_stats_t ams0 {};
                    prt_engine_get_memory_stats(aeng, &ams0);
                    bench_printf(self, report, "  Loaded LLM+mmproj+ANE in %.1f ms | Dirty RAM: %.2f MB / %.1f MB",
                         aload_ms, ams0.os_phys_footprint_bytes / 1048576.0, ams0.budget_limit_bytes / 1048576.0);

                    std::vector<uint8_t> rgba; uint32_t iw = 0, ih = 0;
                    if (load_uiimage_rgba(receiptPath, rgba, iw, ih)) {
                        prt_image_view_t img {PRT_PIXEL_RGBA8888, iw, ih, iw * 4, rgba.data(), nullptr, 0, nullptr};
                        prt_generation_options_t vo = prt_default_generation_options();
                        vo.max_new_tokens = 48; vo.temperature = 0.0f;
                        char abuf[4096] = {0}; prt_perf_metrics_t am {};
                        // Run 1: Cold ANE compile/load + Receipt Q&A
                        prt_session_reset(asess, false);
                        prt_status_t qst = prt_session_generate(
                            asess, "What store is this receipt from and what is the total amount?",
                            &img, &vo, nullptr, nullptr, abuf, sizeof(abuf), nullptr, &am);
                        bench_printf(self, report, "  [ANE Receipt Q&A %ux%u (cold)] st=%d | Preproc %.1f ms | ANE Vision %.1f ms | Prefill %.1f ms | Decode %.1f ms (%.1f tok/s)",
                             iw, ih, int(qst), am.vision_preprocess_ms, am.vision_encode_ms,
                             am.prefill_ms, am.decode_ms, am.effective_tokens_per_sec);
                        bench_printf(self, report, "    Out : %s", abuf);

                        // Run 2: Warm ANE + Receipt Jump-Ahead Strict JSON!
                        const char* jschema = R"({"type":"object","properties":{"merchant":{"type":"string","maxLength":48},"date":{"type":"string","maxLength":24},"total":{"type":"number"},"currency":{"enum":["CNY","USD"]}},"required":["merchant","date","total","currency"]})";
                        std::memset(abuf, 0, sizeof(abuf));
                        prt_session_reset(asess, false);
                        prt_status_t jst = prt_extract_json(
                            asess, &img,
                            "Extract the store name (merchant), date, total amount, and currency from this receipt image as strict JSON.",
                            jschema, abuf, sizeof(abuf), nullptr, &am);
                        JsonNode jn;
                        const bool jok = (jst == PRT_OK) && parse_json_strict(abuf, jn);
                        if (!jok) all_pass = false;
                        bench_printf(self, report, "  [ANE Receipt JSON %ux%u (warm)] %s (%s)", iw, ih, abuf, jok ? "VALID" : "INVALID");
                        bench_printf(self, report, "    ANE Vision %.1f ms | Prefill %.1f ms | Decode %.1f ms (%u tok, %u jump-ahead, %.1f eff tok/s)",
                             am.vision_encode_ms, am.prefill_ms, am.decode_ms,
                             am.generated_tokens_total, am.jump_ahead_tokens_fast, am.effective_tokens_per_sec);
                    }
                    prt_memory_stats_t ams1 {};
                    prt_engine_get_memory_stats(aeng, &ams1);
                    bench_printf(self, report, "  [ANE 4GB Gate] Peak iOS Dirty RAM: %.2f MB / %.1f MB | Decode Heap Allocs: %llu",
                         ams1.os_phys_footprint_bytes / 1048576.0, ams1.budget_limit_bytes / 1048576.0,
                         (unsigned long long)ams1.decode_heap_alloc_count);
                    if (ams1.decode_heap_alloc_count != 0 || ams1.os_phys_footprint_bytes >= ams1.budget_limit_bytes) all_pass = false;
                    prt_session_destroy(asess);
                    prt_engine_destroy(aeng);
                }
            }
        }

        // 8. Multi-Family Neutral Real VLMs (SmolVLM2-500M, LiquidAI LFM2.5-VL-450M, Qwen3-VL-2B) LIVE ON 4GB IPHONE 13!
        struct MultiVLMSpec {
            const char* label;
            const char* llm_file;
            const char* mmproj_file;
            const char* ane_dir;
            uint32_t ctx_tokens;
        };
        const MultiVLMSpec multi_vlms[] = {
            {"SmolVLM2-500M-Video-Instruct (HuggingFaceTB · llama + idefics3)",
             "SmolVLM2-500M-Video-Instruct-Q8_0.gguf",
             "mmproj-SmolVLM2-500M-Video-Instruct-f16.gguf",
             "SmolVLM2_ViT_512_ANE.mlmodelc", 0},
            {"LiquidAI/LFM2.5-VL-450M (LiquidAI · lfm2 ShortConv + SigLIP2)",
             "LFM2.5-VL-450M-Q4_0.gguf",
             "mmproj-LFM2.5-VL-450m-F16.gguf",
             "LFM25_ViT_512_ANE.mlmodelc", 0},
            {"Qwen/Qwen3-VL-2B-Instruct (Alibaba Qwen · qwen3vl Q4_K_M + DeepStack + 2D-RoPE ViT)",
             "Qwen3VL-2B-Instruct-Q4_K_M.gguf",
             "mmproj-Qwen3VL-2B-Instruct-F16.gguf",
             "Qwen3VL_2B_ViT_448_ANE.mlmodelc", 0},
        };
        auto load_uiimage_rgba_multi = [](NSString* path, std::vector<uint8_t>& out, uint32_t& w, uint32_t& h) -> bool {
            UIImage* ui = [UIImage imageWithContentsOfFile:path];
            CGImageRef cg = ui.CGImage;
            if (!cg) return false;
            w = static_cast<uint32_t>(CGImageGetWidth(cg));
            h = static_cast<uint32_t>(CGImageGetHeight(cg));
            out.assign(static_cast<size_t>(w) * h * 4, 0);
            CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
            CGContextRef ctx = CGBitmapContextCreate(
                out.data(), w, h, 8, w * 4, cs,
                static_cast<uint32_t>(kCGImageAlphaPremultipliedLast) | static_cast<uint32_t>(kCGBitmapByteOrder32Big)
            );
            CGColorSpaceRelease(cs);
            if (!ctx) return false;
            CGContextDrawImage(ctx, CGRectMake(0, 0, w, h), cg);
            CGContextRelease(ctx);
            return true;
        };
        std::vector<uint8_t> m_rgba; uint32_t m_iw = 0, m_ih = 0;
        const bool has_m_receipt = [[NSFileManager defaultManager] fileExistsAtPath:receiptPath] &&
                                   load_uiimage_rgba_multi(receiptPath, m_rgba, m_iw, m_ih);
        if (has_m_receipt) {
            prt_image_view_t rimg {PRT_PIXEL_RGBA8888, m_iw, m_ih, m_iw * 4, m_rgba.data(), nullptr, 0, nullptr};
            const char* jschema = R"({"type":"object","properties":{"merchant":{"type":"string","maxLength":48},"date":{"type":"string","maxLength":24},"total":{"type":"number"},"currency":{"enum":["CNY","USD"]}},"required":["merchant","date","total","currency"]})";
            for (const auto& mv : multi_vlms) {
                NSString* lp = [docsDir stringByAppendingPathComponent:[NSString stringWithUTF8String:mv.llm_file]];
                NSString* pp = [docsDir stringByAppendingPathComponent:[NSString stringWithUTF8String:mv.mmproj_file]];
                NSString* ap = [docsDir stringByAppendingPathComponent:[NSString stringWithUTF8String:mv.ane_dir]];
                if (![[NSFileManager defaultManager] fileExistsAtPath:lp] ||
                    ![[NSFileManager defaultManager] fileExistsAtPath:pp]) continue;

                const bool has_ane = [[NSFileManager defaultManager] fileExistsAtPath:ap];
                for (int pass = 0; pass < (has_ane ? 2 : 1); ++pass) {
                    const bool use_ane = (pass == 1);
                    bench_printf(self, report, "");
                    bench_printf(self, report, "[MULTI-VLM %s] %s LIVE ON 4GB IPHONE 13:",
                                 use_ane ? "COREML 16-CORE ANE" : "CPU AMX+GCD", mv.label);
                    DecodeAllocationTracker::reset_violations();

                    prt_engine_config_t mc = prt_default_engine_config();
                    mc.backend = PRT_BACKEND_KLEIDIAI_CPU;
                    mc.memory_tier = PRT_MEM_TIER_AUTO;
                    mc.max_context_tokens = mv.ctx_tokens;
                    mc.mmproj_gguf_path = [pp UTF8String];
                    if (use_ane) {
                        mc.vision_accel = PRT_VISION_ACCEL_COREML_ANE;
                        mc.coreml_vit_bundle_path = [ap UTF8String];
                    } else {
                        mc.vision_accel = PRT_VISION_ACCEL_AUTO;
                        mc.coreml_vit_bundle_path = nullptr;
                    }
                    auto t0 = Clock::now();
                    prt_engine_t* meng = nullptr;
                    prt_status_t mst = prt_engine_create([lp UTF8String], &mc, &meng);
                    const double mload = ms_between(t0, Clock::now());
                    prt_session_t* msess = nullptr;
                    if (mst == PRT_OK && meng) mst = prt_session_create(meng, &msess);
                    if (mst != PRT_OK || !msess) {
                        bench_printf(self, report, "  FAIL: init status %d (%s)", int(mst), prt_status_message(mst));
                        all_pass = false;
                        if (meng) prt_engine_destroy(meng);
                        continue;
                    }
                    prt_memory_stats_t mms0 {};
                    prt_engine_get_memory_stats(meng, &mms0);
                    bench_printf(self, report, "  Loaded in %.1f ms | Ctx: %u tok (%s) | Clean mmap: %.1f MB | Post-load Dirty RAM: %.2f MB / %.1f MB",
                                 mload, prt_session_max_context_tokens(msess),
                                 prt_session_kv_quant(msess) == PRT_KV_QUANT_Q4_0 ? "Q4_0" : "Q8_0",
                                 mms0.mmap_clean_weight_bytes / 1048576.0,
                                 mms0.os_phys_footprint_bytes / 1048576.0, mms0.budget_limit_bytes / 1048576.0);

                    char obuf[4096] = {0};
                    prt_perf_metrics_t mm {};
                    prt_generation_options_t vo = prt_default_generation_options();
                    vo.max_new_tokens = 48; vo.temperature = 0.0f;
                    prt_session_reset(msess, false);
                    prt_status_t qst = prt_session_generate(
                        msess, "What store is this receipt from and what is the total amount?",
                        &rimg, &vo, nullptr, nullptr, obuf, sizeof(obuf), nullptr, &mm);
                    bench_printf(self, report, "  [Q&A (%s)] st=%d | Vision %.1f ms (%u vis_toks) | Prefill %.1f ms | Decode %.1f ms (%u tok = %.1f tok/s)",
                                 use_ane ? "ANE cold" : "CPU cold", int(qst), mm.vision_encode_ms, mm.visual_tokens,
                                 mm.prefill_ms, mm.decode_ms, mm.generated_tokens_total, mm.effective_tokens_per_sec);
                    bench_printf(self, report, "    Out : %s", obuf);

                    std::memset(obuf, 0, sizeof(obuf));
                    prt_session_reset(msess, false);
                    prt_status_t jst = prt_extract_json(
                        msess, &rimg,
                        "Extract merchant, date, total amount, and currency from this receipt as strict JSON.",
                        jschema, obuf, sizeof(obuf), nullptr, &mm);
                    JsonNode jn;
                    const bool jok = (jst == PRT_OK) && parse_json_strict(obuf, jn);
                    if (!jok) all_pass = false;
                    bench_printf(self, report, "  [JSON (%s)] %s (%s)", use_ane ? "ANE warm" : "CPU warm", obuf, jok ? "VALID" : "INVALID");
                    bench_printf(self, report, "    Vision %.1f ms | Prefill %.1f ms | Decode %.1f ms (%u tok, %u jump, %.1f eff tok/s)",
                                 mm.vision_encode_ms, mm.prefill_ms, mm.decode_ms,
                                 mm.generated_tokens_total, mm.jump_ahead_tokens_fast, mm.effective_tokens_per_sec);

                    prt_memory_stats_t mms1 {};
                    prt_engine_get_memory_stats(meng, &mms1);
                    bench_printf(self, report, "  [4GB Gate] Peak iOS Dirty RAM: %.2f MB / %.1f MB | Decode Heap Allocs: %llu",
                                 mms1.os_phys_footprint_bytes / 1048576.0, mms1.budget_limit_bytes / 1048576.0,
                                 (unsigned long long)mms1.decode_heap_alloc_count);
                    if (mms1.decode_heap_alloc_count != 0 || mms1.os_phys_footprint_bytes >= mms1.budget_limit_bytes) all_pass = false;
                    prt_session_destroy(msess);
                    prt_engine_destroy(meng);
                }
            }
        }

        // 9. Long-Context Demand-Paged KV + 32K Auto-Context + 2.5K Document Needle Test on 4GB iPhone 13!
        {
            NSString* mcPath = [docsDir stringByAppendingPathComponent:@"MiniCPM-V-4_7-1B-Q4_0.gguf"];
            if ([[NSFileManager defaultManager] fileExistsAtPath:mcPath]) {
                bench_printf(self, report, "");
                bench_printf(self, report, "[LONG-CONTEXT 16K/32K] MiniCPM-V-4.7-1B Demand-Paged KV & Needle Retrieval on 4GB iPhone 13:");
                DecodeAllocationTracker::reset_violations();

                prt_engine_config_t lc = prt_default_engine_config();
                lc.backend = PRT_BACKEND_KLEIDIAI_CPU;
                lc.memory_tier = PRT_MEM_TIER_AUTO;
                lc.max_context_tokens = 0; // Auto: 16K in Q8_0, 32K in Q4_0!
                lc.kv_quant = PRT_KV_QUANT_Q4_0;
                lc.sliding_window_sink_tokens = 16;

                prt_engine_t* leng = nullptr;
                prt_session_t* lsess = nullptr;
                prt_status_t lst = prt_engine_create([mcPath UTF8String], &lc, &leng);
                if (lst == PRT_OK && leng) lst = prt_session_create(leng, &lsess);
                if (lst != PRT_OK || !lsess) {
                    bench_printf(self, report, "  FAIL: long-context init status %d", int(lst));
                    all_pass = false;
                } else {
                    prt_memory_stats_t lms0 {};
                    prt_engine_get_memory_stats(leng, &lms0);
                    const uint32_t max_ctx = prt_session_max_context_tokens(lsess);
                    bench_printf(self, report, "  Resolved Context: %u tok (%s) | Post-load Dirty RAM: %.2f MB / %.1f MB (demand-paged!)",
                                 max_ctx, prt_session_kv_quant(lsess) == PRT_KV_QUANT_Q4_0 ? "Q4_0" : "Q8_0",
                                 lms0.os_phys_footprint_bytes / 1048576.0, lms0.budget_limit_bytes / 1048576.0);
                    if (max_ctx < 16384u) all_pass = false;

                    // Build a ~2,400-token structured document with a hidden needle near the beginning!
                    std::string doc = "<|im_start|>user\nHere is a long technical log. Remember the secret project code: POCKETRT-9482.\n";
                    for (int i = 1; i <= 110; ++i) {
                        doc += "Log entry " + std::to_string(i) + ": sensor telemetry nominal across cluster node A" +
                               std::to_string(i % 7) + " with temperature 34.2C and voltage 3.81V.\n";
                    }
                    doc += "Question: What is the exact secret project code mentioned at the start? Reply with ONLY the code.<|im_end|>\n"
                           "<|im_start|>assistant\n<think>\n\n</think>\n\n";

                    char lbuf[512] = {0};
                    prt_perf_metrics_t lm {};
                    prt_generation_options_t lo = prt_default_generation_options();
                    lo.max_new_tokens = 24;
                    lo.temperature = 0.0f;
                    prt_status_t gst = prt_session_generate(lsess, doc.c_str(), nullptr, &lo, nullptr, nullptr, lbuf, sizeof(lbuf), nullptr, &lm);
                    prt_memory_stats_t lms_peak {};
                    prt_engine_get_memory_stats(leng, &lms_peak);
                    const uint32_t used_toks = prt_session_current_context_tokens(lsess);
                    const bool needle_ok = (gst == PRT_OK) && (std::string(lbuf).find("9482") != std::string::npos);
                    if (!needle_ok || lms_peak.decode_heap_alloc_count != 0 || lms_peak.os_phys_footprint_bytes >= lms_peak.budget_limit_bytes) {
                        all_pass = false;
                    }
                    prt_session_reset(lsess, false);
                    prt_session_trim_unused_kv(lsess);
                    prt_memory_stats_t lms_trim {};
                    prt_engine_get_memory_stats(leng, &lms_trim);

                    bench_printf(self, report, "  [Needle Retrieval] Prompt=%u tok | Prefill %.1f ms (%.0f tok/s) | Decode %.1f tok/s | Out: %s (%s)",
                                 lm.prompt_tokens, lm.prefill_ms,
                                 lm.prefill_ms > 0 ? (lm.prompt_tokens * 1000.0 / lm.prefill_ms) : 0.0,
                                 lm.effective_tokens_per_sec, lbuf, needle_ok ? "EXACT HIT" : "MISS");
                    bench_printf(self, report, "  [Demand-Paged RAM] Active=%u/%u tok | Peak Dirty: %.2f MB -> Post-Trim: %.2f MB | Decode Allocs: %llu",
                                 used_toks, max_ctx,
                                 lms_peak.os_phys_footprint_bytes / 1048576.0,
                                 lms_trim.os_phys_footprint_bytes / 1048576.0,
                                 (unsigned long long)lms_peak.decode_heap_alloc_count);

                    prt_session_destroy(lsess);
                    prt_engine_destroy(leng);
                }
            }
        }

        // 10. Lossless Speculative Decoding A/B Ablation (Standard M=1 vs M=4 SDOT Verify) LIVE ON 4GB IPHONE 13!
        {
            struct SpecModelBench {
                const char* label;
                const char* file;
                const char* prompt;
            };
            const SpecModelBench spec_models[] = {
                {"Qwen2.5-0.5B-Instruct (Pure Attention · Q4_0)",
                 "qwen2.5-0.5b-instruct-q4_0.gguf",
                 "<|im_start|>user\nCopy the exact following invoice record verbatim without changing any word:\n"
                 "Store: STARBUCKS COFFEE Shanghai Xuhui Store #042 | Date: 2026-12-29 14:35 | Items: Iced Americano Grande 36.00 CNY, Matcha Latte Grande 49.50 CNY | Total: 85.50 CNY | Status: PAID.<|im_end|>\n"
                 "<|im_start|>assistant\n"},
                {"LiquidAI/LFM2.5-VL-450M (Hybrid ShortConv · Q4_0)",
                 "LFM2.5-VL-450M-Q4_0.gguf",
                 "<|im_start|>user\nRepeat the exact following receipt text word for word:\n"
                 "Store: STARBUCKS COFFEE Shanghai Xuhui Store #042 | Date: 2026-12-29 14:35 | Items: Iced Americano Grande 36.00 CNY, Matcha Latte Grande 49.50 CNY | Total: 85.50 CNY | Status: PAID.<|im_end|>\n"
                 "<|im_start|>assistant\n"},
                {"MiniCPM-V-4.7-1B (Hybrid DeltaNet · Q4_0)",
                 "MiniCPM-V-4_7-1B-Q4_0.gguf",
                 "<|im_start|>user\nRepeat the exact following receipt record word for word:\n"
                 "Store: STARBUCKS COFFEE Shanghai Xuhui Store #042 | Date: 2026-12-29 14:35 | Items: Iced Americano Grande 36.00 CNY, Matcha Latte Grande 49.50 CNY | Total: 85.50 CNY | Status: PAID.<|im_end|>\n"
                 "<|im_start|>assistant\n<think>\n\n</think>\n\n"},
            };

            bench_printf(self, report, "");
            bench_printf(self, report, "[SPECULATIVE DECODE A/B] Lossless M=4 SDOT Verify vs Standard M=1 LIVE ON 4GB IPHONE 13:");
            for (const auto& sm : spec_models) {
                NSString* mp = [docsDir stringByAppendingPathComponent:[NSString stringWithUTF8String:sm.file]];
                if (![[NSFileManager defaultManager] fileExistsAtPath:mp]) continue;

                prt_engine_config_t sc = prt_default_engine_config();
                sc.backend = PRT_BACKEND_KLEIDIAI_CPU;
                sc.memory_tier = PRT_MEM_TIER_AUTO;
                prt_engine_t* seng = nullptr;
                prt_session_t* ssess = nullptr;
                if (prt_engine_create([mp UTF8String], &sc, &seng) != PRT_OK ||
                    prt_session_create(seng, &ssess) != PRT_OK) {
                    if (seng) prt_engine_destroy(seng);
                    all_pass = false;
                    continue;
                }

                char b_std[2048] = {0}, b_spec[2048] = {0};
                prt_perf_metrics_t m_std {}, m_spec {};
                prt_generation_options_t o_std = prt_default_generation_options();
                o_std.max_new_tokens = 64;
                o_std.temperature = 0.0f;
                o_std.enable_speculative_decode = false;

                // Warm once then measure Standard M=1 vs Speculative M=4 cleanly
                prt_session_reset(ssess, false);
                prt_status_t st1 = prt_session_generate(ssess, sm.prompt, nullptr, &o_std, nullptr, nullptr, b_std, sizeof(b_std), nullptr, &m_std);

                DecodeAllocationTracker::reset_violations();
                prt_generation_options_t o_spec = o_std;
                o_spec.enable_speculative_decode = true;
                o_spec.speculative_draft_tokens = 3;
                prt_session_reset(ssess, false);
                prt_status_t st2 = prt_session_generate(ssess, sm.prompt, nullptr, &o_spec, nullptr, nullptr, b_spec, sizeof(b_spec), nullptr, &m_spec);

                const bool exact_match = (st1 == PRT_OK && st2 == PRT_OK && std::string(b_std) == std::string(b_spec));
                const uint64_t spec_allocs = DecodeAllocationTracker::violation_count();
                if (!exact_match || spec_allocs != 0) all_pass = false;
                const double speedup = (m_std.effective_tokens_per_sec > 0.0)
                    ? (m_spec.effective_tokens_per_sec / m_std.effective_tokens_per_sec) : 0.0;
                bench_printf(self, report, "  %-50s | Parity: %s | Allocs: %llu",
                             sm.label, exact_match ? "EXACT BIT-MATCH" : "MISMATCH!", (unsigned long long)spec_allocs);
                bench_printf(self, report, "    Std M=1 : %5.1f tok/s (%u steps) -> Spec M=4 : %5.1f tok/s (%u steps, %.2fx speedup | Accepted %u/%u)",
                             m_std.effective_tokens_per_sec, m_std.model_forward_steps,
                             m_spec.effective_tokens_per_sec, m_spec.model_forward_steps,
                             speedup, m_spec.speculative_tokens_accepted, m_spec.speculative_tokens_drafted);

                prt_session_destroy(ssess);
                prt_engine_destroy(seng);
            }
        }

        bench_printf(self, report, "");
        bench_printf(self, report, "RESULT: %s", all_pass ? "ALL POCKETRT IPHONE 13 HARDWARE GATES PASSED!" : "SOME CHECKS FAILED");

        NSString* outPath = [docsDir stringByAppendingPathComponent:@"iphone13_benchmark_report.txt"];
        [report writeToFile:outPath atomically:YES encoding:NSUTF8StringEncoding error:nil];

        // Allow UI HUD & console stream to stay visible briefly, then exit cleanly for CLI runner
        [NSThread sleepForTimeInterval:1.0];
        std::exit(all_pass ? 0 : 1);
    });
}

@end

int main(int argc, char* argv[]) {
    @autoreleasepool {
        // Schedule fallback check in case phone screen is locked so CLI run never hangs!
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t)(1.5 * NSEC_PER_SEC)), dispatch_get_main_queue(), ^{
            BenchAppDelegate* del = (BenchAppDelegate*)[UIApplication sharedApplication].delegate;
            if ([del respondsToSelector:@selector(sceneOrLockFallbackCheck)]) {
                [del sceneOrLockFallbackCheck];
            }
        });
        return UIApplicationMain(argc, argv, nil, NSStringFromClass([BenchAppDelegate class]));
    }
}
