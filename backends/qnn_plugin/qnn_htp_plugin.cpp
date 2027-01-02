#include "../../core/internal/backend_iface.hpp"
#include "pocket_rt_qnn_plugin.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <thread>

#if defined(__APPLE__)
#  include <TargetConditionals.h>
#endif

#if defined(__ANDROID__)
#  include <sys/system_properties.h>
#  include <unistd.h>
#endif

namespace pocketrt {

#if defined(__APPLE__) && defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE

// iOS devices use Apple Metal + 16-Core CoreML ANE (never Qualcomm Snapdragon FastRPC).
// Omitting the Android/Linux/macOS-CI QNN bridge on TARGET_OS_IPHONE saves ~14 KB of iOS Mach-O code!
std::unique_ptr<VisionAccelerator> create_qnn_htp_plugin_accelerator(const char*) { return nullptr; }
std::unique_ptr<ComputeBackend> maybe_wrap_qnn_htp_llm_backend(std::unique_ptr<ComputeBackend> cpu_inner, const char*) {
    return cpu_inner;
}
void register_qnn_htp_inproc_callbacks_for_test(
    int (*)(const char*), int (*)(const float*, uint32_t, float*, uint32_t, uint32_t), void (*)(void)) noexcept {}
void register_qnn_htp_llm_inproc_callbacks_for_test(
    prt_qnn_llm_init_fn, prt_qnn_llm_register_weights_fn, prt_qnn_llm_matmul_fn,
    prt_qnn_llm_moe_routed_fn, prt_qnn_llm_shutdown_fn) noexcept {}

#else // Android, Linux, and macOS Host CI Oracle

/*
 * Production Qualcomm Snapdragon QNN (Hexagon HTP NPU) Vision (v1) + LLM & Sparse MoE (v2) Bridge.
 *
 * Design highlights:
 *   1. Zero proprietary QAIRT SDK bytes inside `libpocketrt` / `libpocketrt_jni.so` (< 600 KB core!).
 *   2. Architecture-aware Hexagon HMX routing:
 *        - `htp_arch <= 73` (`v68`/`v73`, Snapdragon 8 Gen 2 / 8s Gen 4): host strictly strips
 *          `PRT_QNN_ROUTE_HMX_FP16` and blocks FP16/BF16/F32 tensors from hitting broken v73 FP16 HMX,
 *          routing ONLY W8A8-compatible integer block quants (`Q4_0`/`Q4_1`/`Q8_0`/`Q2_K`/`Q3_K`/`Q4_K`)
 *          to HTP while seamlessly executing unsupported tensors on Arm64 `BFMMLA`/`SDOT`!
 *        - `htp_arch >= 75` (`v75`/`v79`/`v81`, Snapdragon 8 Gen 3 / 8 Elite / 8 Gen 5): enables full
 *          `FP16` + `W8A8` HMX routes.
 *   3. Xiaomi HyperOS / OEM FastRPC Segmented Expert Window Budget Guard:
 *        - Rejects oversized single-blob `.bin` vision contexts (`> 900 MB` on HyperOS) before FastRPC faults.
 *        - For multi-GB LLM / 35B MoE GGUFs (`13.5 GB - 32 GB`), automatically switches `register_mmap_weights`
 *          from `PRT_QNN_MAP_FULL_MMAP` to `PRT_QNN_MAP_SEGMENTED_EXPERT_SLOTS` capped strictly at
 *          `max_safe_htp_context_bytes()`, pinning only the resident prefix + a bounded HTP expert DMA ring!
 *   4. Zero-alloc hot path & 2-strike DSP SSR circuit breaker:
 *        - On transient FastRPC / DSP Subsystem Restart faults, immediately completes the failed op on
 *          the wrapped Arm64 NEON CPU backend (0 dropped tokens, 0 heap allocs) and permanently trips
 *          to direct CPU execution after 2 consecutive DSP faults.
 */

namespace {

prt_qnn_plugin_init_fn          g_inproc_init_fn         = nullptr;
prt_qnn_plugin_encode_fn        g_inproc_encode_fn       = nullptr;
prt_qnn_plugin_shutdown_fn      g_inproc_shutdown_fn     = nullptr;

prt_qnn_llm_init_fn             g_inproc_llm_init_fn     = nullptr;
prt_qnn_llm_register_weights_fn g_inproc_llm_reg_fn      = nullptr;
prt_qnn_llm_matmul_fn           g_inproc_llm_matmul_fn   = nullptr;
prt_qnn_llm_moe_routed_fn       g_inproc_llm_moe_fn      = nullptr;
prt_qnn_llm_shutdown_fn         g_inproc_llm_shutdown_fn = nullptr;

// Integer block quant mask safe for Hexagon v68/v73 INT8 W8A8 HMX (`HMX_I8ONLY`):
// excludes F32 (0), F16 (1), BF16 (30), Q5_K (13), Q6_K (14), I8 (24).
constexpr uint32_t kV73W8A8SafeTypeMask =
    (1u << uint32_t(TensorType::Q4_0))   |
    (1u << uint32_t(TensorType::Q4_1))   |
    (1u << uint32_t(TensorType::Q5_0))   |
    (1u << uint32_t(TensorType::Q5_1))   |
    (1u << uint32_t(TensorType::Q8_0))   |
    (1u << uint32_t(TensorType::Q2_K))   |
    (1u << uint32_t(TensorType::Q3_K))   |
    (1u << uint32_t(TensorType::Q4_K))   |
    (1u << uint32_t(TensorType::IQ4_NL)) |
    (1u << uint32_t(TensorType::IQ4_XS));

bool is_xiaomi_hyperos() noexcept {
    if (const char* env_hy = std::getenv("POCKETRT_SIMULATE_HYPEROS")) {
        if (env_hy[0] == '1') return true;
    }
#if defined(__ANDROID__)
    char val[PROP_VALUE_MAX] = {0};
    if (__system_property_get("ro.mi.os.version.name", val) > 0 && val[0] != '\0') {
        return true;
    }
    if (__system_property_get("ro.miui.ui.version.name", val) > 0 && val[0] != '\0') {
        return true;
    }
#endif
    return false;
}

uint64_t max_safe_htp_context_bytes() noexcept {
    if (const char* env_mb = std::getenv("POCKETRT_QNN_MAX_MB")) {
        const long mb = std::strtol(env_mb, nullptr, 10);
        if (mb > 0 && mb <= 4096) {
            return static_cast<uint64_t>(mb) * 1024ULL * 1024ULL;
        }
    }
    // Xiaomi HyperOS enforces ~1.5 GB total NPU FastRPC mapping; cap HTP mapping budget at 900 MB
    // to leave safe headroom for HTP scratch / VTCM spill buffers.
    // On <= 12 GB Android devices, pinning 900-1200 MB of non-pageable ION rpcmem evicts the
    // mmap'd GGUF out of Linux page cache and stalls M=1 CPU decode; cap default pool at 384 MB
    // (override anytime via `POCKETRT_QNN_MAX_MB=<N>`).
    uint64_t cap_mb = is_xiaomi_hyperos() ? 900ULL : 1200ULL;
#if defined(__ANDROID__)
    const long pages = ::sysconf(_SC_PHYS_PAGES);
    const long psize = ::sysconf(_SC_PAGESIZE);
    if (pages > 0 && psize > 0) {
        const uint64_t phys_bytes = static_cast<uint64_t>(pages) * static_cast<uint64_t>(psize);
        if (phys_bytes <= 13ULL * 1024ULL * 1024ULL * 1024ULL) {
            cap_mb = std::min<uint64_t>(cap_mb, 384ULL);
        }
    }
#endif
    return cap_mb * 1024ULL * 1024ULL;
}

bool ends_with_icase(const std::string& s, const char* suffix) noexcept {
    const size_t sl = std::strlen(suffix);
    if (s.size() < sl) return false;
    for (size_t i = 0; i < sl; ++i) {
        char a = s[s.size() - sl + i];
        char b = suffix[i];
        if (a >= 'A' && a <= 'Z') a = static_cast<char>(a - 'A' + 'a');
        if (b >= 'A' && b <= 'Z') b = static_cast<char>(b - 'A' + 'a');
        if (a != b) return false;
    }
    return true;
}

std::string sibling_library_path(const char* lib_filename) {
    Dl_info info {};
    if (::dladdr(reinterpret_cast<const void*>(&sibling_library_path), &info) != 0 && info.dli_fname) {
        std::string cur(info.dli_fname);
        const size_t slash = cur.find_last_of('/');
        if (slash != std::string::npos) {
            return cur.substr(0, slash + 1) + lib_filename;
        }
    }
    return lib_filename;
}

void parse_qnn_spec(const char* raw_spec, std::string& out_so, std::string& out_bin) {
    out_so.clear();
    out_bin.clear();
    if (!raw_spec || raw_spec[0] == '\0') {
        out_so = "libpocketrt_qnn.so";
        return;
    }
    std::string spec(raw_spec);
    const size_t colon = spec.find(':');
    if (colon != std::string::npos && colon > 0) {
        out_so = spec.substr(0, colon);
        out_bin = spec.substr(colon + 1);
        return;
    }
    if (ends_with_icase(spec, ".bin") || ends_with_icase(spec, ".ctx") || ends_with_icase(spec, ".json")) {
        out_so = sibling_library_path("libpocketrt_qnn.so");
        out_bin = spec;
        return;
    }
    out_so = spec;
}

} // namespace

// ============================================================================
// 1. Fixed-Shape Multimodal ViT Offload Accelerator (v1)
// ============================================================================

class QualcommQnnPluginAccelerator final : public VisionAccelerator {
public:
    ~QualcommQnnPluginAccelerator() override {
        if (init_thread_.joinable()) {
            init_thread_.join();
        }
        std::lock_guard<std::mutex> lk(exec_mu_);
        if (ready_.load(std::memory_order_acquire) && fn_shutdown_) {
            fn_shutdown_();
        }
        if (handle_ && close_handle_) {
            ::dlclose(handle_);
        }
        handle_ = nullptr;
    }

    bool init(const char* plugin_spec) {
        const bool probe_only = (!plugin_spec || plugin_spec[0] == '\0');
        std::string so_path, bin_path;
        parse_qnn_spec(plugin_spec, so_path, bin_path);

        if (!bin_path.empty() && !ends_with_icase(bin_path, ".json")) {
            struct stat st {};
            if (::stat(bin_path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) {
                return false;
            }
            const uint64_t fbytes = static_cast<uint64_t>(st.st_size);
            if (fbytes < 64ULL || fbytes > max_safe_htp_context_bytes()) {
                return false;
            }
        }

        if (so_path == "@inproc") {
            fn_init_     = g_inproc_init_fn;
            fn_encode_   = g_inproc_encode_fn;
            fn_shutdown_ = g_inproc_shutdown_fn;
            close_handle_ = false;
            if (!fn_encode_) return false;
        } else {
            if (so_path == "@self") {
                handle_ = ::dlopen(nullptr, RTLD_NOW);
                close_handle_ = false;
            } else {
                handle_ = ::dlopen(so_path.c_str(), RTLD_NOW | RTLD_LOCAL);
                if (!handle_ && ends_with_icase(so_path, "libpocketrt_qnn.so") && so_path.find('/') != std::string::npos) {
                    handle_ = ::dlopen("libpocketrt_qnn.so", RTLD_NOW | RTLD_LOCAL);
                }
                close_handle_ = (handle_ != nullptr);
            }
            if (!handle_) return false;

            fn_init_     = reinterpret_cast<prt_qnn_plugin_init_fn>(::dlsym(handle_, "prt_qnn_plugin_init"));
            fn_encode_   = reinterpret_cast<prt_qnn_plugin_encode_fn>(::dlsym(handle_, "prt_qnn_plugin_encode"));
            fn_shutdown_ = reinterpret_cast<prt_qnn_plugin_shutdown_fn>(::dlsym(handle_, "prt_qnn_plugin_shutdown"));
            if (!fn_encode_) return false;
        }

        if (probe_only) {
            probe_verified_ = true;
            return true;
        }

        if (!fn_init_) {
            ready_.store(true, std::memory_order_release);
            return true;
        }

        const char* sync_env = std::getenv("POCKETRT_QNN_SYNC_INIT");
        const bool run_sync = bin_path.empty() || (sync_env && sync_env[0] == '1');
        if (run_sync) {
            if (fn_init_(bin_path.empty() ? nullptr : bin_path.c_str()) != 0) {
                failed_.store(true, std::memory_order_release);
                return false;
            }
            ready_.store(true, std::memory_order_release);
            return true;
        }

        const std::string bin_copy = bin_path;
        init_thread_ = std::thread([this, bin_copy]() {
            const int rc = fn_init_(bin_copy.c_str());
            if (rc == 0) {
                ready_.store(true, std::memory_order_release);
            } else {
                failed_.store(true, std::memory_order_release);
            }
        });
        return true;
    }

    prt_vision_accel_t type() const noexcept override { return PRT_VISION_ACCEL_QNN_HTP; }
    const char* name() const noexcept override { return "Qualcomm-QNN-Hexagon-HTP-Plugin"; }
    bool is_available() const noexcept override {
        if (failed_.load(std::memory_order_acquire)) return false;
        return probe_verified_ || ready_.load(std::memory_order_acquire) || init_thread_.joinable();
    }

    bool encode_fixed_slice(
        const float* chw_rgb,
        uint32_t image_size,
        float* out_visual_embeds,
        uint32_t num_visual_tokens,
        uint32_t llm_hidden_dim
    ) override {
        if (failed_.load(std::memory_order_acquire) ||
            !ready_.load(std::memory_order_acquire) ||
            !fn_encode_ || !chw_rgb || !out_visual_embeds ||
            image_size == 0 || num_visual_tokens == 0 || llm_hidden_dim == 0) {
            return false;
        }

        std::lock_guard<std::mutex> lk(exec_mu_);
        if (failed_.load(std::memory_order_relaxed)) return false;

        const int rc = fn_encode_(chw_rgb, image_size, out_visual_embeds, num_visual_tokens, llm_hidden_dim);
        if (rc == 0) {
            consecutive_failures_ = 0;
            return true;
        }
        if (++consecutive_failures_ >= 2u) {
            failed_.store(true, std::memory_order_release);
        }
        return false;
    }

private:
    void* handle_ = nullptr;
    bool close_handle_ = false;
    bool probe_verified_ = false;
    prt_qnn_plugin_init_fn fn_init_ = nullptr;
    prt_qnn_plugin_encode_fn fn_encode_ = nullptr;
    prt_qnn_plugin_shutdown_fn fn_shutdown_ = nullptr;
    std::thread init_thread_;
    std::mutex exec_mu_;
    uint32_t consecutive_failures_ = 0;
    std::atomic<bool> ready_{false};
    std::atomic<bool> failed_{false};
};

// ============================================================================
// 2. LLM Dense Linear & Sparse MoE Hexagon HTP Decorator Backend (v2)
// ============================================================================

class QualcommQnnHtpComputeBackend final : public ComputeBackend {
public:
    explicit QualcommQnnHtpComputeBackend(std::unique_ptr<ComputeBackend> inner)
        : inner_(std::move(inner)) {}

    std::unique_ptr<ComputeBackend> release_inner() noexcept { return std::move(inner_); }

    ~QualcommQnnHtpComputeBackend() override {
        if (fn_shutdown_) fn_shutdown_();
        if (handle_ && close_handle_) ::dlclose(handle_);
        handle_ = nullptr;
    }

    bool init(const char* plugin_spec) {
        if (!inner_) return false;
        std::string so_path, cfg_path;
        parse_qnn_spec(plugin_spec, so_path, cfg_path);

        if (so_path == "@inproc") {
            fn_init_     = g_inproc_llm_init_fn;
            fn_reg_      = g_inproc_llm_reg_fn;
            fn_matmul_   = g_inproc_llm_matmul_fn;
            fn_moe_      = g_inproc_llm_moe_fn;
            fn_shutdown_ = g_inproc_llm_shutdown_fn;
            close_handle_ = false;
        } else {
            if (so_path == "@self") {
                handle_ = ::dlopen(nullptr, RTLD_NOW);
                close_handle_ = false;
            } else {
                handle_ = ::dlopen(so_path.c_str(), RTLD_NOW | RTLD_LOCAL);
                if (!handle_ && ends_with_icase(so_path, "libpocketrt_qnn.so") && so_path.find('/') != std::string::npos) {
                    handle_ = ::dlopen("libpocketrt_qnn.so", RTLD_NOW | RTLD_LOCAL);
                }
                close_handle_ = (handle_ != nullptr);
            }
            if (!handle_) return false;
            fn_init_        = reinterpret_cast<prt_qnn_llm_init_fn>(::dlsym(handle_, "prt_qnn_llm_init"));
            fn_reg_         = reinterpret_cast<prt_qnn_llm_register_weights_fn>(::dlsym(handle_, "prt_qnn_llm_register_weights"));
            fn_matmul_      = reinterpret_cast<prt_qnn_llm_matmul_fn>(::dlsym(handle_, "prt_qnn_llm_matmul"));
            fn_matmul_pair_ = reinterpret_cast<prt_qnn_llm_matmul_pair_fn>(::dlsym(handle_, "prt_qnn_llm_matmul_pair"));
            fn_moe_         = reinterpret_cast<prt_qnn_llm_moe_routed_fn>(::dlsym(handle_, "prt_qnn_llm_moe_routed"));
            fn_shutdown_    = reinterpret_cast<prt_qnn_llm_shutdown_fn>(::dlsym(handle_, "prt_qnn_llm_shutdown"));
        }

        if (!fn_init_ || (!fn_matmul_ && !fn_moe_)) return false;

        fastrpc_budget_bytes_ = max_safe_htp_context_bytes();
        prt_qnn_llm_caps_t caps {};
        if (fn_init_(cfg_path.empty() ? nullptr : cfg_path.c_str(), fastrpc_budget_bytes_, &caps) != 0) {
            return false;
        }
        if (caps.abi_version != PRT_QNN_LLM_ABI_VERSION || caps.supported_ggml_type_mask == 0u) {
            if (fn_shutdown_) fn_shutdown_();
            fn_shutdown_ = nullptr;
            return false;
        }

        // Enforce Hexagon v68/v73 `HMX_I8ONLY` safety invariant on the host side:
        // strip FP16 HMX route and restrict offloaded types to W8A8-safe integer block quants!
        if (caps.htp_arch <= uint32_t(PRT_QNN_HTP_V73)) {
            caps.route_flags &= ~uint32_t(PRT_QNN_ROUTE_HMX_FP16);
        }
        if ((caps.route_flags & uint32_t(PRT_QNN_ROUTE_HMX_FP16)) == 0u) {
            caps.supported_ggml_type_mask &= kV73W8A8SafeTypeMask;
        }
        if (caps.route_flags == 0u || caps.supported_ggml_type_mask == 0u) {
            if (fn_shutdown_) fn_shutdown_();
            fn_shutdown_ = nullptr;
            return false;
        }
        if (caps.min_offload_out_dim == 0u) caps.min_offload_out_dim = 64u;
        caps_ = caps;
        return true;
    }

    prt_backend_type_t type() const noexcept override { return inner_->type(); }
    const char* name() const noexcept override {
        return (caps_.htp_arch <= uint32_t(PRT_QNN_HTP_V73))
            ? "Qualcomm-QNN-Hexagon-HTP-W8A8+Arm64-NEON"
            : "Qualcomm-QNN-Hexagon-HTP-HMX+Arm64-NEON";
    }

    void register_mmap_weights(const void* base_ptr, size_t byte_len) override {
        inner_->register_mmap_weights(base_ptr, byte_len);
        registered_model_bytes_ += byte_len;
        if (!fn_reg_ || !base_ptr || byte_len == 0 || tripped_.load(std::memory_order_acquire)) return;

        // Xiaomi HyperOS / OEM FastRPC Mapping Budget Guard:
        // Never map a multi-GB GGUF monolithically into FastRPC; enforce segmented expert DMA slots!
        // Size the rpcmem working-set window for dequantized weights (up to 4x 4-bit GGUF size, strictly
        // bounded by `fastrpc_budget_bytes_`) so registering a smaller `mmproj` never shrinks the pool!
        const uint32_t mode = (static_cast<uint64_t>(byte_len) <= fastrpc_budget_bytes_)
            ? uint32_t(PRT_QNN_MAP_FULL_MMAP)
            : uint32_t(PRT_QNN_MAP_SEGMENTED_EXPERT_SLOTS);
        const uint64_t expanded_est = (registered_model_bytes_ <= (UINT64_MAX / 4ULL))
            ? (static_cast<uint64_t>(registered_model_bytes_) * 4ULL)
            : fastrpc_budget_bytes_;
        const uint64_t win_bytes = std::min<uint64_t>(expanded_est, fastrpc_budget_bytes_);
        if (fn_reg_(base_ptr, byte_len, mode, win_bytes) != 0) {
            tripped_.store(true, std::memory_order_release);
        }
    }

    bool supports_zero_copy_weights() const noexcept override { return inner_->supports_zero_copy_weights(); }
    void set_app_foreground(bool fg) noexcept override { inner_->set_app_foreground(fg); }

    void matvec(
        TensorType w_type,
        const void* w_data,
        const float* x,
        float* y,
        uint32_t out_dim,
        uint32_t in_dim,
        StaticArena& scratch
    ) override {
        if (try_htp_matmul(w_type, w_data, x, y, 1u, out_dim, in_dim)) return;
        inner_->matvec(w_type, w_data, x, y, out_dim, in_dim, scratch);
    }

    void matvec_pair(
        TensorType w_type,
        const void* w_a,
        const void* w_b,
        const float* x,
        float* y_a,
        float* y_b,
        uint32_t out_a,
        uint32_t out_b,
        uint32_t in_dim,
        StaticArena& scratch
    ) override {
        if (fn_matmul_pair_ && try_htp_matmul_pair(w_type, w_a, w_b, x, y_a, y_b, 1u, out_a, out_b, in_dim)) {
            return;
        }
        if (can_offload_type(w_type, std::min(out_a, out_b), in_dim) && fn_matmul_) {
            if (try_htp_matmul(w_type, w_a, x, y_a, 1u, out_a, in_dim)) {
                if (!try_htp_matmul(w_type, w_b, x, y_b, 1u, out_b, in_dim)) {
                    inner_->matvec(w_type, w_b, x, y_b, out_b, in_dim, scratch);
                }
                return;
            }
        }
        inner_->matvec_pair(w_type, w_a, w_b, x, y_a, y_b, out_a, out_b, in_dim, scratch);
    }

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
        if (try_htp_matmul(w_type, w_data, x, y, batch_m, out_dim, in_dim)) return;
        inner_->matmul(w_type, w_data, x, y, batch_m, out_dim, in_dim, scratch);
    }

    void matmul_pair(
        TensorType w_type,
        const void* w_a,
        const void* w_b,
        const float* x,
        float* y_a,
        float* y_b,
        uint32_t batch_m,
        uint32_t out_a,
        uint32_t out_b,
        uint32_t in_dim,
        StaticArena& scratch
    ) override {
        if (fn_matmul_pair_ && try_htp_matmul_pair(w_type, w_a, w_b, x, y_a, y_b, batch_m, out_a, out_b, in_dim)) {
            return;
        }
        if (can_offload_type(w_type, std::min(out_a, out_b), in_dim) && fn_matmul_) {
            if (try_htp_matmul(w_type, w_a, x, y_a, batch_m, out_a, in_dim)) {
                if (!try_htp_matmul(w_type, w_b, x, y_b, batch_m, out_b, in_dim)) {
                    inner_->matmul(w_type, w_b, x, y_b, batch_m, out_b, in_dim, scratch);
                }
                return;
            }
        }
        inner_->matmul_pair(w_type, w_a, w_b, x, y_a, y_b, batch_m, out_a, out_b, in_dim, scratch);
    }

    bool matvec_moe_routed(
        const MoeRoutedDesc& desc,
        const float* x,
        float* y_out,
        StaticArena& scratch
    ) override {
        if (try_htp_moe_routed(desc, 1u, x, y_out)) return true;
        return inner_->matvec_moe_routed(desc, x, y_out, scratch);
    }

    bool matmul_moe_routed_batch(
        const MoeRoutedDesc& desc,
        uint32_t batch_m,
        const float* x_in,
        float* y_accum,
        StaticArena& scratch
    ) override {
        if (try_htp_moe_routed(desc, batch_m, x_in, y_accum)) return true;
        return inner_->matmul_moe_routed_batch(desc, batch_m, x_in, y_accum, scratch);
    }

    void rmsnorm(const float* x, const float* w, float* y, uint32_t m, uint32_t d, float eps) override {
        inner_->rmsnorm(x, w, y, m, d, eps);
    }
    void layernorm(const float* x, const float* w, const float* b, float* y, uint32_t m, uint32_t d, float eps) override {
        inner_->layernorm(x, w, b, y, m, d, eps);
    }
    void rope_inplace(float* qk, uint32_t m, uint32_t nh, uint32_t hd, const uint32_t* pos, float th, bool neox,
                      uint32_t st, float sf, uint32_t oc, uint32_t rd) override {
        inner_->rope_inplace(qk, m, nh, hd, pos, th, neox, st, sf, oc, rd);
    }
    void swiglu(const float* g, const float* u, float* o, uint32_t n) override { inner_->swiglu(g, u, o, n); }
    void geglu(const float* g, const float* u, float* o, uint32_t n) override { inner_->geglu(g, u, o, n); }
    void gelu_inplace(float* x, uint32_t n) override { inner_->gelu_inplace(x, n); }
    void gelu_erf_inplace(float* x, uint32_t n) override { inner_->gelu_erf_inplace(x, n); }
    void gated_delta_net_step(const float* q, const float* k, const float* v, const float* a, const float* b,
                              const float* dt, const float* an, float* S, float* o,
                              uint32_t hk, uint32_t hv, uint32_t sk, uint32_t sv, float sc) override {
        inner_->gated_delta_net_step(q, k, v, a, b, dt, an, S, o, hk, hv, sk, sv, sc);
    }
    void ssm_conv1d_silu_step(const float* xt, const float* cw, float* cs, float* o, uint32_t ch, uint32_t kc) override {
        inner_->ssm_conv1d_silu_step(xt, cw, cs, o, ch, kc);
    }
    void gated_rmsnorm_silu(float* io, const float* z, const float* w, uint32_t nh, uint32_t hd, float eps) override {
        inner_->gated_rmsnorm_silu(io, z, w, nh, hd, eps);
    }
    void mul_sigmoid_inplace(float* y, const float* g, uint32_t n) override { inner_->mul_sigmoid_inplace(y, g, n); }
    void vit_window_attn_4x4(const float* q, const float* k, const float* v, float* o,
                             uint32_t nw, uint32_t nh, uint32_t hd, float sc) override {
        inner_->vit_window_attn_4x4(q, k, v, o, nw, nh, hd, sc);
    }
    void vit_bidirectional_attn(const float* q, const float* k, const float* v, float* o,
                                uint32_t nt, uint32_t nh, uint32_t hd, float sc, StaticArena& s) override {
        inner_->vit_bidirectional_attn(q, k, v, o, nt, nh, hd, sc, s);
    }
    void gqa_attention_q8kv(uint32_t l, const float* q, const float* kn, const float* vn, float* o,
                            uint32_t m, uint32_t sp, uint32_t nh, uint32_t nkv, uint32_t hd, float sc,
                            QuantizedKVCache& kv, StaticArena& s) override {
        inner_->set_attention_sliding_window(attn_sliding_window_);
        inner_->set_attention_skip_kv_write(attn_skip_kv_write_);
        inner_->gqa_attention_q8kv(l, q, kn, vn, o, m, sp, nh, nkv, hd, sc, kv, s);
        inner_->set_attention_skip_kv_write(false);
        inner_->set_attention_sliding_window(0u);
    }
    void preprocess_image_fused(const prt_image_view_t& src, uint32_t tw, uint32_t th, uint32_t ps,
                                const float m[3], const float is[3], float* o, uint64_t* ph) override {
        inner_->preprocess_image_fused(src, tw, th, ps, m, is, o, ph);
    }
    bool forward_vit_block_graph(const VitBlockGraphParams& vp) override {
        return inner_->forward_vit_block_graph(vp);
    }

private:
    bool can_offload_type(TensorType t, uint32_t out_dim, uint32_t in_dim) const noexcept {
        if (tripped_.load(std::memory_order_acquire)) return false;
        const uint32_t code = static_cast<uint32_t>(t);
        if (code >= 32u || (caps_.supported_ggml_type_mask & (1u << code)) == 0u) return false;
        const bool is_float_w = (t == TensorType::F16 || t == TensorType::BF16 || t == TensorType::F32);
        const bool k_aligned  = is_float_w ? ((in_dim >= 2u) && ((in_dim & 1u) == 0u)) : ((in_dim % 32u) == 0u);
        if (out_dim < caps_.min_offload_out_dim || in_dim == 0u || !k_aligned) return false;
        return true;
    }

    void record_fault_locked() noexcept {
        if (++consecutive_failures_ >= 2u) {
            tripped_.store(true, std::memory_order_release);
        }
    }

    bool try_htp_matmul(
        TensorType w_type,
        const void* w_data,
        const float* x,
        float* y,
        uint32_t batch_m,
        uint32_t out_dim,
        uint32_t in_dim
    ) noexcept {
        if (!fn_matmul_ || !w_data || !x || !y || batch_m == 0u || !can_offload_type(w_type, out_dim, in_dim)) {
            return false;
        }
        // Real multi-hundred-MB LLMs exceed the bounded FastRPC rpcmem LRU window: offloading M=1 decode
        // would thrash every slot on every token, whereas compute-bound prefill / ViT (M >= 16) amortizes
        // weight unpack across the batch on Hexagon HTP HMX. Override via `POCKETRT_QNN_MIN_M=<N>`.
        if (registered_model_bytes_ > 64ULL * 1024ULL * 1024ULL) {
            static const uint32_t env_min_m = []() noexcept -> uint32_t {
                const char* e = std::getenv("POCKETRT_QNN_MIN_M");
                if (!e || e[0] == '\0') return 16u;
                long v = std::strtol(e, nullptr, 10);
                return (v >= 1 && v <= 256) ? static_cast<uint32_t>(v) : 16u;
            }();
            if (batch_m < env_min_m) return false;
        }
        std::lock_guard<std::mutex> lk(exec_mu_);
        if (tripped_.load(std::memory_order_relaxed)) return false;
        const int rc = fn_matmul_(static_cast<uint32_t>(w_type), w_data, x, y, batch_m, out_dim, in_dim);
        if (rc == 0) {
            consecutive_failures_ = 0;
            return true;
        }
        record_fault_locked();
        return false;
    }

    bool try_htp_matmul_pair(
        TensorType w_type,
        const void* w_a,
        const void* w_b,
        const float* x,
        float* y_a,
        float* y_b,
        uint32_t batch_m,
        uint32_t out_a,
        uint32_t out_b,
        uint32_t in_dim
    ) noexcept {
        if (!fn_matmul_pair_ || !w_a || !w_b || !x || !y_a || !y_b || batch_m == 0u ||
            !can_offload_type(w_type, std::min(out_a, out_b), in_dim)) {
            return false;
        }
        if (registered_model_bytes_ > 64ULL * 1024ULL * 1024ULL) {
            static const uint32_t env_min_m = []() noexcept -> uint32_t {
                const char* e = std::getenv("POCKETRT_QNN_MIN_M");
                if (!e || e[0] == '\0') return 16u;
                long v = std::strtol(e, nullptr, 10);
                return (v >= 1 && v <= 256) ? static_cast<uint32_t>(v) : 16u;
            }();
            if (batch_m < env_min_m) return false;
        }
        std::lock_guard<std::mutex> lk(exec_mu_);
        if (tripped_.load(std::memory_order_relaxed)) return false;
        const int rc = fn_matmul_pair_(static_cast<uint32_t>(w_type), w_a, w_b, x, y_a, y_b, batch_m, out_a, out_b, in_dim);
        if (rc == 0) {
            consecutive_failures_ = 0;
            return true;
        }
        record_fault_locked();
        return false;
    }

    bool try_htp_moe_routed(
        const MoeRoutedDesc& d,
        uint32_t batch_m,
        const float* x_in,
        float* y_accum
    ) noexcept {
        if (!fn_moe_ || !x_in || !y_accum || !d.down_data || !d.expert_ids || !d.expert_weights ||
            batch_m == 0u || d.top_k == 0u) {
            return false;
        }
        const bool merged_gu = (d.gate_up_data != nullptr);
        if (!merged_gu && (!d.gate_data || !d.up_data)) return false;
        const TensorType tg = merged_gu ? d.gate_up_type : d.gate_type;
        const TensorType tu = merged_gu ? d.gate_up_type : d.up_type;
        if (!can_offload_type(tg, d.e_ffn, d.hidden_dim) ||
            !can_offload_type(tu, d.e_ffn, d.hidden_dim) ||
            !can_offload_type(d.down_type, d.hidden_dim, d.e_ffn)) {
            return false;
        }

        prt_qnn_moe_routed_desc_t pd {};
        pd.gate_type          = static_cast<uint32_t>(d.gate_type);
        pd.gate_data          = d.gate_data;
        pd.gate_exp_stride    = d.gate_exp_stride;
        pd.up_type            = static_cast<uint32_t>(d.up_type);
        pd.up_data            = d.up_data;
        pd.up_exp_stride      = d.up_exp_stride;
        pd.gate_up_type       = static_cast<uint32_t>(d.gate_up_type);
        pd.gate_up_data       = d.gate_up_data;
        pd.gate_up_exp_stride = d.gate_up_exp_stride;
        pd.down_type          = static_cast<uint32_t>(d.down_type);
        pd.down_data          = d.down_data;
        pd.down_exp_stride    = d.down_exp_stride;
        pd.expert_ids         = d.expert_ids;
        pd.expert_weights     = d.expert_weights;
        pd.batch_m            = batch_m;
        pd.top_k              = d.top_k;
        pd.e_ffn              = d.e_ffn;
        pd.hidden_dim         = d.hidden_dim;

        std::lock_guard<std::mutex> lk(exec_mu_);
        if (tripped_.load(std::memory_order_relaxed)) return false;
        const int rc = fn_moe_(&pd, x_in, y_accum);
        if (rc == 0) {
            consecutive_failures_ = 0;
            return true;
        }
        record_fault_locked();
        return false;
    }

    std::unique_ptr<ComputeBackend> inner_;
    void* handle_ = nullptr;
    bool close_handle_ = false;
    uint64_t fastrpc_budget_bytes_ = 0;
    size_t   registered_model_bytes_ = 0;
    prt_qnn_llm_caps_t caps_ {};
    prt_qnn_llm_init_fn fn_init_ = nullptr;
    prt_qnn_llm_register_weights_fn fn_reg_ = nullptr;
    prt_qnn_llm_matmul_fn fn_matmul_ = nullptr;
    prt_qnn_llm_matmul_pair_fn fn_matmul_pair_ = nullptr;
    prt_qnn_llm_moe_routed_fn fn_moe_ = nullptr;
    prt_qnn_llm_shutdown_fn fn_shutdown_ = nullptr;
    std::mutex exec_mu_;
    uint32_t consecutive_failures_ = 0;
    std::atomic<bool> tripped_{false};
};

std::unique_ptr<VisionAccelerator> create_qnn_htp_plugin_accelerator(const char* plugin_so_path) {
    auto p = std::make_unique<QualcommQnnPluginAccelerator>();
    if (!p->init(plugin_so_path)) return nullptr;
    return p;
}

std::unique_ptr<ComputeBackend> maybe_wrap_qnn_htp_llm_backend(
    std::unique_ptr<ComputeBackend> cpu_inner,
    const char* plugin_spec
) {
    if (!cpu_inner) return nullptr;
    auto wrapper = std::make_unique<QualcommQnnHtpComputeBackend>(std::move(cpu_inner));
    // Wait: if `wrapper->init` returns false, we MUST return the original `cpu_inner` intact!
    if (wrapper->init(plugin_spec)) return wrapper;
    return wrapper->release_inner();
}

void register_qnn_htp_inproc_callbacks_for_test(
    int (*init_fn)(const char*),
    int (*encode_fn)(const float*, uint32_t, float*, uint32_t, uint32_t),
    void (*shutdown_fn)(void)
) noexcept {
    g_inproc_init_fn     = init_fn;
    g_inproc_encode_fn   = encode_fn;
    g_inproc_shutdown_fn = shutdown_fn;
}

void register_qnn_htp_llm_inproc_callbacks_for_test(
    prt_qnn_llm_init_fn init_fn,
    prt_qnn_llm_register_weights_fn reg_fn,
    prt_qnn_llm_matmul_fn matmul_fn,
    prt_qnn_llm_moe_routed_fn moe_fn,
    prt_qnn_llm_shutdown_fn shutdown_fn
) noexcept {
    g_inproc_llm_init_fn     = init_fn;
    g_inproc_llm_reg_fn      = reg_fn;
    g_inproc_llm_matmul_fn   = matmul_fn;
    g_inproc_llm_moe_fn      = moe_fn;
    g_inproc_llm_shutdown_fn = shutdown_fn;
}

#endif // !TARGET_OS_IPHONE

} // namespace pocketrt
