#!/usr/bin/env bash
#
# Reproducible Head-to-Head Benchmark: PocketRT vs. upstream llama.cpp (Metal + CPU)
#
# Measures identical GGUF checkpoints, identical prompts, and identical Mach `task_vm_info`
# kernel memory counters (`phys_footprint` = Jetsam dirty RAM, `resident_size` = total RSS,
# plus disk `mmap` file size) in fresh isolated processes on Apple Silicon macOS.
#
# Usage:
#   ./scripts/bench_vs_llamacpp.sh \
#       --llama-src /path/to/llama.cpp \
#       --llama-build /path/to/llama.cpp/build-metal \
#       --models-dir /path/to/gguf-models \
#       [--image /path/to/receipt.png]
#
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_SRC=""
LLAMA_BUILD=""
MODELS_DIR=""
IMAGE_PATH=""
THREADS="${POCKETRT_BENCH_THREADS:-10}"
CTX="${POCKETRT_BENCH_CTX:-2048}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --llama-src)   LLAMA_SRC="$2"; shift 2 ;;
        --llama-build) LLAMA_BUILD="$2"; shift 2 ;;
        --models-dir)  MODELS_DIR="$2"; shift 2 ;;
        --image)       IMAGE_PATH="$2"; shift 2 ;;
        --threads)     THREADS="$2"; shift 2 ;;
        --ctx)         CTX="$2"; shift 2 ;;
        -h|--help)
            sed -n '2,17p' "$0"; exit 0 ;;
        *) echo "Unknown arg: $1" >&2; exit 1 ;;
    esac
done

if [[ -z "${LLAMA_SRC}" || -z "${LLAMA_BUILD}" || -z "${MODELS_DIR}" ]]; then
    echo "Error: --llama-src, --llama-build, and --models-dir are required." >&2
    sed -n '2,17p' "$0" >&2
    exit 1
fi

if [[ ! -f "${ROOT_DIR}/build-host/libpocketrt.a" ]]; then
    "${ROOT_DIR}/scripts/run_tests_and_bench.sh"
fi

OUT_DIR="${ROOT_DIR}/build-host/h2h-bench"
mkdir -p "${OUT_DIR}"

cat > "${OUT_DIR}/h2h_llama.cpp" <<'EOF'
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <mach/mach.h>
#include <sys/stat.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;
static double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}
struct MemInfo { double phys_mb = 0; double rss_mb = 0; };
static MemInfo query_mem() {
    MemInfo m {};
    task_vm_info_data_t vm {};
    mach_msg_type_number_t cnt = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&vm), &cnt) == KERN_SUCCESS) {
        m.phys_mb = vm.phys_footprint / 1048576.0;
        m.rss_mb  = vm.resident_size  / 1048576.0;
    }
    return m;
}
static double file_mb(const char* p) {
    if (!p || !*p) return 0.0;
    struct stat st {};
    return stat(p, &st) == 0 ? st.st_size / 1048576.0 : 0.0;
}
static void silent_log(ggml_log_level, const char*, void*) {}

int main(int argc, char** argv) {
    if (argc < 5) return 1;
    const char* model_path = argv[1];
    const char* mmproj_path = (strcmp(argv[2], "-") == 0) ? nullptr : argv[2];
    const char* img_path = (strcmp(argv[3], "-") == 0) ? nullptr : argv[3];
    int ngl = atoi(argv[4]);
    int n_threads = argc > 5 ? atoi(argv[5]) : 10;
    int n_ctx = argc > 6 ? atoi(argv[6]) : 2048;
    int kv_mode = argc > 7 ? atoi(argv[7]) : 1;
    int use_json = argc > 8 ? atoi(argv[8]) : 0;

    llama_log_set(silent_log, nullptr);
    mtmd_helper_log_set(silent_log, nullptr);
    llama_backend_init();

    double mmap_mb = file_mb(model_path) + file_mb(mmproj_path);
    auto t0 = Clock::now();
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = ngl;
    llama_model* model = llama_model_load_from_file(model_path, mparams);
    if (!model) { fprintf(stderr, "ERR load model\n"); return 2; }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = n_ctx;
    cparams.n_batch = 512;
    cparams.n_threads = n_threads;
    cparams.n_threads_batch = n_threads;
    if (kv_mode == 1) { cparams.type_k = GGML_TYPE_Q8_0; cparams.type_v = GGML_TYPE_Q8_0; }
    else if (kv_mode == 2) { cparams.type_k = GGML_TYPE_Q4_0; cparams.type_v = GGML_TYPE_Q4_0; }
    llama_context* ctx = llama_init_from_model(model, cparams);
    if (!ctx) { fprintf(stderr, "ERR init ctx\n"); return 3; }

    mtmd_context* mctx = nullptr;
    if (mmproj_path) {
        mtmd_context_params mp = mtmd_context_params_default();
        mp.use_gpu = (ngl > 0);
        mp.n_threads = n_threads;
        mp.warmup = false;
        mctx = mtmd_init_from_file(mmproj_path, model, mp);
        if (!mctx) { fprintf(stderr, "ERR init mtmd\n"); return 4; }
    }
    double load_ms = ms_since(t0);

    const llama_vocab* vocab = llama_model_get_vocab(model);
    std::string prompt = use_json
        ? "<|im_start|>user\nExtract store name, date, total amount, and currency from: STARBUCKS COFFEE Shanghai Xuhui Store #042, 2026-12-29 14:35, Total 85.50 CNY. Return strict JSON.<|im_end|>\n<|im_start|>assistant\n"
        : "<|im_start|>user\nExplain in two short sentences what an on-device mobile neural engine does.<|im_end|>\n<|im_start|>assistant\n";
    const char* receipt_gbnf = R"(
root   ::= "{" ws "\"merchant\":" ws string "," ws "\"date\":" ws string "," ws "\"total\":" ws number "," ws "\"currency\":" ws ("\"CNY\"" | "\"USD\"") ws "}"
string ::= "\"" [^"\\\n]{1,48} "\""
number ::= [0-9]+ ("." [0-9]{1,2})?
ws     ::= [ ]?
)";

    auto run_once = [&](double& out_vis, double& out_pre, int& out_np, double& out_dec, int& out_ng, std::string& out_txt, MemInfo& peak) {
        llama_memory_clear(llama_get_memory(ctx), true);
        out_vis = 0; out_pre = 0; out_dec = 0; out_ng = 0;
        out_txt.clear();
        llama_pos n_past = 0;
        if (mctx && img_path) {
            auto opt = mtmd_helper_init_opt_default();
            auto bw = mtmd_helper_bitmap_init_from_file(mctx, img_path, false, opt);
            if (!bw.bitmap) exit(5);
            std::string vp = std::string("<|im_start|>user\n") + mtmd_default_marker() +
                "\nWhat store is this receipt from and what is the total amount?<|im_end|>\n<|im_start|>assistant\n";
            mtmd_input_text it { vp.c_str(), vp.size(), true, true };
            mtmd_input_chunks* chunks = mtmd_input_chunks_init();
            const mtmd_bitmap* bms[1] = { bw.bitmap };
            if (mtmd_tokenize(mctx, chunks, &it, bms, 1) != 0) exit(6);
            size_t nc = mtmd_input_chunks_size(chunks);
            int total_toks = 0;
            for (size_t i = 0; i < nc; ++i) {
                const mtmd_input_chunk* ch = mtmd_input_chunks_get(chunks, i);
                total_toks += (int)mtmd_input_chunk_get_n_tokens(ch);
                if (mtmd_input_chunk_get_type(ch) == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
                    auto tv0 = Clock::now();
                    if (mtmd_encode_chunk(mctx, ch) != 0) exit(7);
                    out_vis += ms_since(tv0);
                }
            }
            out_np = total_toks;
            auto ta0 = Clock::now();
            if (mtmd_helper_eval_chunks(mctx, ctx, chunks, 0, 0, 512, true, &n_past) != 0) exit(8);
            llama_synchronize(ctx);
            out_pre = std::max(0.1, ms_since(ta0) - out_vis);
            mtmd_input_chunks_free(chunks);
            mtmd_bitmap_free(bw.bitmap);
        } else {
            std::vector<llama_token> toks(prompt.size() + 16);
            int n = llama_tokenize(vocab, prompt.c_str(), (int)prompt.size(), toks.data(), (int)toks.size(), true, true);
            if (n < 0) { toks.resize(-n); n = llama_tokenize(vocab, prompt.c_str(), (int)prompt.size(), toks.data(), (int)toks.size(), true, true); }
            toks.resize(n);
            out_np = n;
            auto tp0 = Clock::now();
            llama_batch b = llama_batch_get_one(toks.data(), n);
            if (llama_decode(ctx, b) != 0) exit(9);
            llama_synchronize(ctx);
            out_pre = ms_since(tp0);
        }
        auto m1 = query_mem();
        peak.phys_mb = std::max(peak.phys_mb, m1.phys_mb);
        peak.rss_mb  = std::max(peak.rss_mb,  m1.rss_mb);

        llama_sampler* smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
        if (use_json) llama_sampler_chain_add(smpl, llama_sampler_init_grammar(vocab, receipt_gbnf, "root"));
        llama_sampler_chain_add(smpl, llama_sampler_init_greedy());
        auto td0 = Clock::now();
        for (int i = 0; i < 48; ++i) {
            llama_token id = llama_sampler_sample(smpl, ctx, -1);
            if (llama_vocab_is_eog(vocab, id)) break;
            char piece[256];
            int plen = llama_token_to_piece(vocab, id, piece, sizeof(piece), 0, false);
            if (plen > 0) out_txt.append(piece, (size_t)plen);
            llama_sampler_accept(smpl, id);
            ++out_ng;
            llama_batch b = llama_batch_get_one(&id, 1);
            if (llama_decode(ctx, b) != 0) break;
        }
        llama_synchronize(ctx);
        out_dec = ms_since(td0);
        llama_sampler_free(smpl);
        auto m2 = query_mem();
        peak.phys_mb = std::max(peak.phys_mb, m2.phys_mb);
        peak.rss_mb  = std::max(peak.rss_mb,  m2.rss_mb);
    };

    const int n_trials = std::max(1, argc > 9 ? atoi(argv[9]) : 5);
    const char* json_dump = argc > 10 ? argv[10] : nullptr;
    double v_w = 0, p_w = 0, d_w = 0; int np_w = 0, ng_w = 0; std::string txt_last; MemInfo peak {};
    run_once(v_w, p_w, np_w, d_w, ng_w, txt_last, peak); // warmup
    std::vector<double> e2e_samples, pre_samples, dec_samples, vis_samples;
    for (int t = 0; t < n_trials; ++t) {
        double vt = 0, pt = 0, dt = 0; int npt = 0, ngt = 0;
        run_once(vt, pt, npt, dt, ngt, txt_last, peak);
        vis_samples.push_back(vt);
        pre_samples.push_back(pt);
        dec_samples.push_back(dt);
        e2e_samples.push_back(vt + pt + dt);
        ng_w = ngt;
    }
    auto pct = [](std::vector<double> v, double q) {
        std::sort(v.begin(), v.end());
        size_t idx = std::min(v.size() - 1, (size_t)(q * (double)(v.size() - 1) + 0.5));
        return v[idx];
    };
    double v2 = pct(vis_samples, 0.50), p2 = pct(pre_samples, 0.50), d2 = pct(dec_samples, 0.50);
    double e2e_p50 = pct(e2e_samples, 0.50), e2e_p95 = pct(e2e_samples, 0.95);
    double dec_tps = (d2 > 0 && ng_w > 0) ? (ng_w * 1000.0 / d2) : 0.0;
    if (use_json && json_dump && *json_dump) {
        if (FILE* jf = fopen(json_dump, "wb")) {
            fwrite(txt_last.data(), 1, txt_last.size(), jf);
            fclose(jf);
        }
    }
    printf("llama.cpp | ngl=%2d kv=%d json=%d | mmap=%6.1fMB load=%6.1fms | vis=%6.1fms pre=%6.1fms dec=%6.1fms | e2e_p50=%6.1fms p95=%6.1fms | steps=%2d (%2dt, %5.1ft/s) | dirty=%6.1fMB rss=%6.1fMB\n",
           ngl, kv_mode, use_json, mmap_mb, load_ms, v2, p2, d2, e2e_p50, e2e_p95, ng_w, ng_w, dec_tps, peak.phys_mb, peak.rss_mb);
    if (mctx) mtmd_free(mctx);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
EOF

cat > "${OUT_DIR}/h2h_pocketrt.mm" <<'EOF'
#import <Foundation/Foundation.h>
#import <CoreGraphics/CoreGraphics.h>
#import <ImageIO/ImageIO.h>
#include "pocket_rt.h"

#include <mach/mach.h>
#include <sys/stat.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;
static double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}
struct MemInfo { double phys_mb = 0; double rss_mb = 0; };
static MemInfo query_mem() {
    MemInfo m {};
    task_vm_info_data_t vm {};
    mach_msg_type_number_t cnt = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&vm), &cnt) == KERN_SUCCESS) {
        m.phys_mb = vm.phys_footprint / 1048576.0;
        m.rss_mb  = vm.resident_size  / 1048576.0;
    }
    return m;
}
static double file_mb(const char* p) {
    if (!p || !*p) return 0.0;
    struct stat st {};
    return stat(p, &st) == 0 ? st.st_size / 1048576.0 : 0.0;
}
static bool load_rgba(const char* path, std::vector<uint8_t>& out, uint32_t& w, uint32_t& h) {
    @autoreleasepool {
        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];
        CGImageSourceRef src = CGImageSourceCreateWithURL((__bridge CFURLRef)url, nullptr);
        if (!src) return false;
        CGImageRef cg = CGImageSourceCreateImageAtIndex(src, 0, nullptr);
        CFRelease(src);
        if (!cg) return false;
        w = (uint32_t)CGImageGetWidth(cg);
        h = (uint32_t)CGImageGetHeight(cg);
        out.assign((size_t)w * h * 4, 0);
        CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
        CGContextRef ctx = CGBitmapContextCreate(out.data(), w, h, 8, w * 4, cs,
            (uint32_t)kCGImageAlphaPremultipliedLast | (uint32_t)kCGBitmapByteOrder32Big);
        CGColorSpaceRelease(cs);
        CGContextDrawImage(ctx, CGRectMake(0, 0, w, h), cg);
        CGContextRelease(ctx);
        CGImageRelease(cg);
        return true;
    }
}

int main(int argc, char** argv) {
    if (argc < 6) return 1;
    const char* model_path  = argv[1];
    const char* mmproj_path = (strcmp(argv[2], "-") == 0) ? nullptr : argv[2];
    const char* ane_path    = (strcmp(argv[3], "-") == 0) ? nullptr : argv[3];
    const char* img_path    = (strcmp(argv[4], "-") == 0) ? nullptr : argv[4];
    int json_mode           = atoi(argv[5]);
    uint32_t n_ctx          = argc > 6 ? (uint32_t)atoi(argv[6]) : 2048;
    uint32_t kv_mode        = argc > 7 ? (uint32_t)atoi(argv[7]) : 1;

    auto t0 = Clock::now();
    prt_engine_config_t cfg = prt_default_engine_config();
    cfg.backend = PRT_BACKEND_AUTO;
    cfg.memory_tier = PRT_MEM_TIER_AUTO;
    cfg.max_context_tokens = n_ctx;
    cfg.kv_quant = (prt_kv_quant_t)kv_mode;
    cfg.mmproj_gguf_path = mmproj_path;
    if (ane_path) {
        cfg.vision_accel = PRT_VISION_ACCEL_COREML_ANE;
        cfg.coreml_vit_bundle_path = ane_path;
    }
    prt_engine_t* eng = nullptr;
    if (prt_engine_create(model_path, &cfg, &eng) != PRT_OK || !eng) return 2;
    prt_session_t* sess = nullptr;
    if (prt_session_create(eng, &sess) != PRT_OK || !sess) { prt_engine_destroy(eng); return 3; }
    double load_ms = ms_since(t0);

    std::vector<uint8_t> rgba; uint32_t iw = 0, ih = 0;
    prt_image_view_t img {};
    const prt_image_view_t* img_ptr = nullptr;
    if (img_path && load_rgba(img_path, rgba, iw, ih)) {
        img = prt_image_view_t{PRT_PIXEL_RGBA8888, iw, ih, iw * 4, rgba.data(), nullptr, 0, nullptr};
        img_ptr = &img;
    }
    const char* jschema = R"({"type":"object","properties":{"merchant":{"type":"string","maxLength":48},"date":{"type":"string","maxLength":24},"total":{"type":"number"},"currency":{"enum":["CNY","USD"]}},"required":["merchant","date","total","currency"]})";
    char buf[4096] = {0};
    prt_perf_metrics_t pm {};
    MemInfo peak {};

    auto run_once = [&]() {
        prt_session_reset(sess, false);
        memset(buf, 0, sizeof(buf));
        memset(&pm, 0, sizeof(pm));
        if (json_mode) {
            const char* jp = img_ptr
                ? "Extract the store name (merchant), date, total amount, and currency from this receipt image as strict JSON."
                : "Extract store name, date, total amount, and currency from: STARBUCKS COFFEE Shanghai Xuhui Store #042, 2026-12-29 14:35, Total 85.50 CNY. Return strict JSON.";
            prt_extract_json(sess, img_ptr, jp, jschema, buf, sizeof(buf), nullptr, &pm);
        } else {
            prt_generation_options_t opt = prt_default_generation_options();
            opt.max_new_tokens = 48; opt.temperature = 0.0f;
            const char* tp = img_ptr
                ? "What store is this receipt from and what is the total amount?"
                : "<|im_start|>user\nExplain in two short sentences what an on-device mobile neural engine does.<|im_end|>\n<|im_start|>assistant\n";
            prt_session_generate(sess, tp, img_ptr, &opt, nullptr, nullptr, buf, sizeof(buf), nullptr, &pm);
        }
        auto m = query_mem();
        peak.phys_mb = std::max(peak.phys_mb, m.phys_mb);
        peak.rss_mb  = std::max(peak.rss_mb,  m.rss_mb);
    };
    run_once(); // warmup
    const int n_trials = std::max(1, argc > 8 ? atoi(argv[8]) : 5);
    const char* json_dump = argc > 9 ? argv[9] : nullptr;
    std::vector<double> e2e_samples, pre_samples, dec_samples, vis_samples;
    for (int t = 0; t < n_trials; ++t) {
        auto tw0 = Clock::now();
        run_once();
        double wall_ms = ms_since(tw0);
        vis_samples.push_back(pm.vision_encode_ms);
        pre_samples.push_back(pm.prefill_ms);
        dec_samples.push_back(pm.decode_ms);
        e2e_samples.push_back(wall_ms);
    }
    auto pct = [](std::vector<double> v, double q) {
        std::sort(v.begin(), v.end());
        size_t idx = std::min(v.size() - 1, (size_t)(q * (double)(v.size() - 1) + 0.5));
        return v[idx];
    };
    double v_p50 = pct(vis_samples, 0.50), p_p50 = pct(pre_samples, 0.50), d_p50 = pct(dec_samples, 0.50);
    double e2e_p50 = pct(e2e_samples, 0.50), e2e_p95 = pct(e2e_samples, 0.95);
    double eff_tps  = (d_p50 > 0) ? (pm.generated_tokens_total * 1000.0 / d_p50) : pm.effective_tokens_per_sec;
    double step_tps = (d_p50 > 0) ? (pm.model_forward_steps    * 1000.0 / d_p50) : pm.single_step_tokens_per_sec;
    if (json_mode && json_dump && *json_dump) {
        if (FILE* jf = fopen(json_dump, "wb")) {
            fwrite(buf, 1, strlen(buf), jf);
            fclose(jf);
        }
    }

    prt_memory_stats_t ms {};
    prt_engine_get_memory_stats(eng, &ms);
    printf("PocketRT  | ane=%d kv=%u json=%d | mmap=%6.1fMB load=%6.1fms | vis=%6.1fms pre=%6.1fms dec=%6.1fms | e2e_p50=%6.1fms p95=%6.1fms | steps=%2u (%2ut, step=%5.1ft/s eff=%5.1ft/s) | dirty=%6.1fMB rss=%6.1fMB allocs=%llu\n",
           ane_path ? 1 : 0, kv_mode, json_mode, file_mb(model_path) + file_mb(mmproj_path), load_ms,
           v_p50, p_p50, d_p50, e2e_p50, e2e_p95, pm.model_forward_steps, pm.generated_tokens_total,
           step_tps, eff_tps,
           peak.phys_mb, peak.rss_mb, (unsigned long long)ms.decode_heap_alloc_count);
    prt_session_destroy(sess);
    prt_engine_destroy(eng);
    return 0;
}
EOF

echo "==> Compiling head-to-head benchmark harnesses..."
xcrun clang++ -std=c++17 -O3 -Wno-deprecated-declarations \
    -I"${LLAMA_SRC}/include" -I"${LLAMA_SRC}/ggml/include" -I"${LLAMA_SRC}/tools/mtmd" \
    "${OUT_DIR}/h2h_llama.cpp" \
    "${LLAMA_BUILD}/tools/mtmd/libmtmd.a" \
    "${LLAMA_BUILD}/src/libllama.a" \
    "${LLAMA_BUILD}/ggml/src/libggml.a" \
    "${LLAMA_BUILD}/ggml/src/libggml-cpu.a" \
    "${LLAMA_BUILD}/ggml/src/ggml-metal/libggml-metal.a" \
    "${LLAMA_BUILD}/ggml/src/ggml-blas/libggml-blas.a" \
    "${LLAMA_BUILD}/ggml/src/libggml-base.a" \
    "${LLAMA_BUILD}/vendor/wuffs/libvendor-wuffs.a" \
    "${LLAMA_BUILD}/vendor/hash/libvendor-hash.a" \
    -framework Foundation -framework Metal -framework Accelerate \
    -o "${OUT_DIR}/h2h_llama"

xcrun clang++ -std=c++20 -O3 -fobjc-arc -I"${ROOT_DIR}/core/include" \
    "${OUT_DIR}/h2h_pocketrt.mm" "${ROOT_DIR}/build-host/libpocketrt.a" \
    -framework Foundation -framework CoreGraphics -framework ImageIO \
    -framework Metal -framework CoreML -framework CoreVideo -framework Accelerate -lz \
    -o "${OUT_DIR}/h2h_pocketrt"

TRIALS="${POCKETRT_BENCH_TRIALS:-5}"

run_text() {
    local name="$1" model="$2" kv="$3"
    [[ -f "${MODELS_DIR}/${model}" ]] || return 0
    echo ""
    echo "=== ${name} (Text Q&A + Strict JSON | ${TRIALS} warm trials P50/P95 + Semantic Equivalence Gate) ==="
    "${OUT_DIR}/h2h_llama"    "${MODELS_DIR}/${model}" - - 99 "${THREADS}" "${CTX}" "${kv}" 0 "${TRIALS}"
    "${OUT_DIR}/h2h_llama"    "${MODELS_DIR}/${model}" - - 0  "${THREADS}" "${CTX}" "${kv}" 0 "${TRIALS}"
    "${OUT_DIR}/h2h_pocketrt" "${MODELS_DIR}/${model}" - - - 0 "${CTX}" "${kv}" "${TRIALS}"
    "${OUT_DIR}/h2h_llama"    "${MODELS_DIR}/${model}" - - 99 "${THREADS}" "${CTX}" "${kv}" 1 "${TRIALS}" "${OUT_DIR}/llama_json.txt"
    "${OUT_DIR}/h2h_llama"    "${MODELS_DIR}/${model}" - - 0  "${THREADS}" "${CTX}" "${kv}" 1 "${TRIALS}"
    "${OUT_DIR}/h2h_pocketrt" "${MODELS_DIR}/${model}" - - - 1 "${CTX}" "${kv}" "${TRIALS}" "${OUT_DIR}/pocketrt_json.txt"
    python3 - "${OUT_DIR}/llama_json.txt" "${OUT_DIR}/pocketrt_json.txt" <<'PY'
import json, pathlib, sys
lj = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
pj = json.loads(pathlib.Path(sys.argv[2]).read_text(encoding="utf-8"))
for tag, obj in (("llama.cpp", lj), ("PocketRT", pj)):
    assert obj.get("currency") == "CNY", f"{tag} currency mismatch: {obj}"
    assert abs(float(obj.get("total", 0.0)) - 85.5) < 1e-2, f"{tag} total mismatch: {obj}"
    assert "starbucks" in str(obj.get("merchant", "")).lower(), f"{tag} merchant mismatch: {obj}"
    assert "2026-12-29" in str(obj.get("date", "")), f"{tag} date mismatch: {obj}"
print(f"  [JSON Semantic Equivalence PASS] llama.cpp={lj} == PocketRT={pj}")
PY
}

run_vlm() {
    local name="$1" model="$2" mmproj="$3" ane="$4" kv="$5"
    [[ -f "${MODELS_DIR}/${model}" && -f "${MODELS_DIR}/${mmproj}" && -n "${IMAGE_PATH}" && -f "${IMAGE_PATH}" ]] || return 0
    echo ""
    echo "=== ${name} (Multimodal Vision + Decode) ==="
    "${OUT_DIR}/h2h_llama"    "${MODELS_DIR}/${model}" "${MODELS_DIR}/${mmproj}" "${IMAGE_PATH}" 99 "${THREADS}" "${CTX}" "${kv}" 0
    "${OUT_DIR}/h2h_llama"    "${MODELS_DIR}/${model}" "${MODELS_DIR}/${mmproj}" "${IMAGE_PATH}" 0  "${THREADS}" "${CTX}" "${kv}" 0
    if [[ -d "${MODELS_DIR}/${ane}" ]]; then
        "${OUT_DIR}/h2h_pocketrt" "${MODELS_DIR}/${model}" "${MODELS_DIR}/${mmproj}" "${MODELS_DIR}/${ane}" "${IMAGE_PATH}" 0 "${CTX}" "${kv}"
    fi
    "${OUT_DIR}/h2h_pocketrt" "${MODELS_DIR}/${model}" "${MODELS_DIR}/${mmproj}" - "${IMAGE_PATH}" 0 "${CTX}" "${kv}"
}

run_text "Qwen2.5-0.5B-Instruct Q4_0" "qwen2.5-0.5b-instruct-q4_0.gguf" 1
run_vlm  "LiquidAI/LFM2.5-VL-450M"    "LFM2.5-VL-450M-Q4_0.gguf"        "mmproj-LFM2.5-VL-450m-F16.gguf"        "LFM25_ViT_512_ANE.mlmodelc"    1
run_vlm  "openbmb/MiniCPM-V-4.7-1B"   "MiniCPM-V-4_7-1B-Q4_0.gguf"      "mmproj-model-f16.gguf"                 "MiniCPMV47_ViT_448_ANE.mlmodelc" 1
run_vlm  "Qwen/Qwen3-VL-2B-Instruct"  "Qwen3VL-2B-Instruct-Q4_K_M.gguf" "mmproj-Qwen3VL-2B-Instruct-F16.gguf"   "Qwen3VL_2B_ViT_448_ANE.mlmodelc" 2
