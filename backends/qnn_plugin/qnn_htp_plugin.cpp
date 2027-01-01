#include "../../core/internal/backend_iface.hpp"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <thread>

#if defined(__ANDROID__)
#  include <sys/system_properties.h>
#endif

namespace pocketrt {

/*
 * Production Qualcomm Snapdragon QNN (Hexagon HTP NPU) Fixed-Shape Vision Offload Bridge.
 *
 * Design highlights:
 *   1. Zero proprietary QAIRT SDK bytes inside `libpocketrt` / `libpocketrt_jni.so`.
 *   2. Flexible `qnn_plugin_lib_path` specification:
 *        - `nullptr` / `""`               -> probe `"libpocketrt_qnn.so"` in default linker path
 *        - `"libpocketrt_qnn.so"`         -> load plugin `.so` directly
 *        - `"<plugin.so>:<context.bin>"`  -> load `<plugin.so>` and bind `<context.bin>`
 *        - `"/path/to/vit_htp.bin"`       -> auto-discover sibling `libpocketrt_qnn.so` next to
 *                                            `libpocketrt_jni.so` (Android `nativeLibraryDir`)
 *        - `"@self:<context.bin>"`        -> resolve `prt_qnn_plugin_*` from current process image
 *   3. Xiaomi HyperOS / OEM FastRPC NPU Mapping Budget Guard:
 *        HyperOS enforces a hard ~1.5 GB per-process FastRPC NPU mapping limit that abruptly kills
 *        apps mapping oversized context binaries. We pre-audit `.bin` size (`<= 900 MB` on HyperOS,
 *        `<= 1,200 MB` elsewhere, overridable via `POCKETRT_QNN_MAX_MB`) and cleanly fall back to
 *        Arm64 `8x8 BFMMLA` / Vulkan GPU before FastRPC can fault.
 *   4. Non-blocking async DSP session warmup (frame 1 falls back to CPU/GPU while FastRPC opens;
 *      set `POCKETRT_QNN_SYNC_INIT=1` for deterministic synchronous unit tests) + 2-strike DSP SSR
 *      fault circuit breaker.
 */

extern "C" {
typedef int (*prt_qnn_plugin_init_fn)(const char* context_bin_path);
typedef int (*prt_qnn_plugin_encode_fn)(
    const float* chw_rgb,
    uint32_t image_size,
    float* out_embeds,
    uint32_t num_visual_tokens,
    uint32_t llm_hidden_dim
);
typedef void (*prt_qnn_plugin_shutdown_fn)(void);
}

namespace {

prt_qnn_plugin_init_fn     g_inproc_init_fn     = nullptr;
prt_qnn_plugin_encode_fn   g_inproc_encode_fn   = nullptr;
prt_qnn_plugin_shutdown_fn g_inproc_shutdown_fn = nullptr;

bool is_xiaomi_hyperos() noexcept {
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
    // Xiaomi HyperOS enforces ~1.5 GB total NPU FastRPC mapping; cap ViT context binary at 900 MB
    // to leave headroom for HTP scratch / VTCM spill buffers.
    return (is_xiaomi_hyperos() ? 900ULL : 1200ULL) * 1024ULL * 1024ULL;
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
    if (ends_with_icase(spec, ".bin") || ends_with_icase(spec, ".ctx")) {
        out_so = sibling_library_path("libpocketrt_qnn.so");
        out_bin = spec;
        return;
    }
    out_so = spec;
}

} // namespace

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

        if (!bin_path.empty()) {
            struct stat st {};
            if (::stat(bin_path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) {
                return false;
            }
            const uint64_t fbytes = static_cast<uint64_t>(st.st_size);
            if (fbytes < 64ULL || fbytes > max_safe_htp_context_bytes()) {
                // Reject corrupt or oversized context binary before FastRPC mapping can fault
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
            // Capability probe (`prt_probe_capabilities(nullptr)`): library & entrypoints verified without opening DSP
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

        // Async non-blocking HTP FastRPC session bring-up: Frame 1 falls back to Arm64 BFMMLA / Vulkan
        // while `cdsprpc` initializes the Hexagon HTP context in the background.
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
        // 2-strike DSP SSR / FastRPC error circuit breaker -> permanent clean fallback to CPU/Vulkan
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

std::unique_ptr<VisionAccelerator> create_qnn_htp_plugin_accelerator(const char* plugin_so_path) {
    auto p = std::make_unique<QualcommQnnPluginAccelerator>();
    if (!p->init(plugin_so_path)) return nullptr;
    return p;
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

} // namespace pocketrt
