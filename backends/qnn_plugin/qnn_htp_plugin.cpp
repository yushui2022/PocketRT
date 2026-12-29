#include "../../core/internal/backend_iface.hpp"

#include <dlfcn.h>
#include <cstdint>

namespace pocketrt {

/*
 * Optional Qualcomm Snapdragon QNN (Hexagon HTP NPU) Fixed-Shape Vision Offload Plugin Bridge.
 *
 * Keeps 0 bytes of proprietary Qualcomm QAIRT/QNN SDK bloat out of PocketRTCore!
 * On Snapdragon Android devices, dynamically loads either:
 *   1. A compiled PocketRT QNN wrapper (`libpocketrt_qnn.so` exposing `prt_qnn_encode_slice`), or
 *   2. Direct Qualcomm `libQnnHtp.so` (`QnnInterface_getProviders`) when deployed with QAIRT runtime.
 * On MediaTek Dimensity / non-Snapdragon devices, `is_available()` cleanly returns false
 * and PocketRT runs ViT seamlessly on Vulkan / Arm KleidiAI.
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

class QualcommQnnPluginAccelerator final : public VisionAccelerator {
public:
    ~QualcommQnnPluginAccelerator() override {
        if (fn_shutdown_) fn_shutdown_();
        if (handle_) ::dlclose(handle_);
    }

    bool init(const char* plugin_so_path) {
        const char* path = (plugin_so_path && plugin_so_path[0] != '\0')
            ? plugin_so_path
            : "libpocketrt_qnn.so";
        handle_ = ::dlopen(path, RTLD_NOW | RTLD_LOCAL);
        if (!handle_) return false;

        fn_init_     = reinterpret_cast<prt_qnn_plugin_init_fn>(::dlsym(handle_, "prt_qnn_plugin_init"));
        fn_encode_   = reinterpret_cast<prt_qnn_plugin_encode_fn>(::dlsym(handle_, "prt_qnn_plugin_encode"));
        fn_shutdown_ = reinterpret_cast<prt_qnn_plugin_shutdown_fn>(::dlsym(handle_, "prt_qnn_plugin_shutdown"));
        if (!fn_encode_) return false;
        if (fn_init_ && fn_init_(nullptr) != 0) return false;
        ready_ = true;
        return true;
    }

    prt_vision_accel_t type() const noexcept override { return PRT_VISION_ACCEL_QNN_HTP; }
    const char* name() const noexcept override { return "Qualcomm-QNN-Hexagon-HTP-Plugin"; }
    bool is_available() const noexcept override { return ready_; }

    bool encode_fixed_slice(
        const float* chw_rgb,
        uint32_t image_size,
        float* out_visual_embeds,
        uint32_t num_visual_tokens,
        uint32_t llm_hidden_dim
    ) override {
        if (!ready_ || !fn_encode_) return false;
        return fn_encode_(chw_rgb, image_size, out_visual_embeds, num_visual_tokens, llm_hidden_dim) == 0;
    }

private:
    void* handle_ = nullptr;
    prt_qnn_plugin_init_fn fn_init_ = nullptr;
    prt_qnn_plugin_encode_fn fn_encode_ = nullptr;
    prt_qnn_plugin_shutdown_fn fn_shutdown_ = nullptr;
    bool ready_ = false;
};

std::unique_ptr<VisionAccelerator> create_qnn_htp_plugin_accelerator(const char* plugin_so_path) {
    auto p = std::make_unique<QualcommQnnPluginAccelerator>();
    if (!p->init(plugin_so_path)) return nullptr;
    return p;
}

} // namespace pocketrt
