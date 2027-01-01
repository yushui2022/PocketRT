/*
 * Standalone `libpocketrt_qnn.so` plugin implementing PocketRT's fixed-shape Vision Offload ABI
 * on top of Qualcomm QAIRT / QNN Runtime (`libQnnHtp.so` + `libQnnSystem.so`).
 *
 * Build modes (via `scripts/build_qnn_plugin.sh`):
 *   1. Production Snapdragon Android (`-DPOCKETRT_WITH_QAIRT_SDK=1 -I$QNN_SDK_ROOT/include/QNN`):
 *      - Zero-copy read-only `mmap` of serialized Hexagon HTP context binary (`.bin`)
 *      - Auto-discovers graph name, input tensor (`FP32` / `FP16` / `UFIXED_POINT_8` / `SFIXED_POINT_8`),
 *        and output tensor (`FP32` / `FP16` / `UFIXED_POINT_8` / `SFIXED_POINT_8`) via
 *        `QnnSystemContext_getBinaryInfo`
 *      - Votes `QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_BURST` during ViT slice execution and releases
 *        power vote immediately afterward to preserve battery life.
 *   2. Deterministic Host / CI Verification (`-DPOCKETRT_QNN_MOCK_TEST=1`):
 *      - Zero external SDK headers required; verifies `.bin` magic header `"PQNN"` and produces a
 *        deterministic spatial-pooled projection for end-to-end plugin bridge testing.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <mutex>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#if defined(__aarch64__) || defined(_M_ARM64)
#  include <arm_neon.h>
#endif

#if defined(_WIN32)
#  define QNN_PLUGIN_EXPORT __declspec(dllexport)
#else
#  define QNN_PLUGIN_EXPORT __attribute__((visibility("default")))
#endif

namespace {

inline uint16_t f32_to_f16_scalar(float f) noexcept {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

inline float f16_to_f32_scalar(uint16_t h) noexcept {
#if defined(__ARM_FP16_FORMAT_IEEE)
    __fp16 fh;
    std::memcpy(&fh, &h, 2);
    return static_cast<float>(fh);
#else
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        bits = sign;
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, 4);
    return out;
#endif
}

} // namespace

#if defined(POCKETRT_WITH_QAIRT_SDK)

#include "QnnInterface.h"
#include "System/QnnSystemInterface.h"
#include "HTP/QnnHtpDevice.h"
#include "HTP/QnnHtpPerfInfrastructure.h"

namespace {

struct QnnHtpRuntimeState {
    void* htp_so = nullptr;
    void* sys_so = nullptr;
    const QNN_INTERFACE_VER_TYPE* qnn = nullptr;
    const QNN_SYSTEM_INTERFACE_VER_TYPE* sys = nullptr;

    Qnn_BackendHandle_t backend = nullptr;
    Qnn_DeviceHandle_t device = nullptr;
    Qnn_ContextHandle_t context = nullptr;
    Qnn_GraphHandle_t graph = nullptr;

    QnnHtpDevice_PerfInfrastructure_t perf_infra {};
    uint32_t power_cfg_id = 0;
    bool has_power_cfg = false;

    void* mmap_ptr = nullptr;
    size_t mmap_len = 0;

    Qnn_Tensor_t in_tensor {};
    Qnn_Tensor_t out_tensor {};
    float in_scale = 1.0f;
    int32_t in_offset = 0;
    float out_scale = 1.0f;
    int32_t out_offset = 0;

    std::vector<uint8_t> in_stage;
    std::vector<uint8_t> out_stage;
    bool initialized = false;

    void teardown() noexcept {
        if (qnn) {
            if (has_power_cfg && perf_infra.destroyPowerConfigId) {
                perf_infra.destroyPowerConfigId(power_cfg_id);
                has_power_cfg = false;
            }
            if (context && qnn->contextFree) qnn->contextFree(context, nullptr);
            if (device && qnn->deviceFree) qnn->deviceFree(device);
            if (backend && qnn->backendFree) qnn->backendFree(backend);
        }
        context = nullptr;
        graph = nullptr;
        device = nullptr;
        backend = nullptr;
        if (mmap_ptr && mmap_ptr != MAP_FAILED) {
            ::munmap(mmap_ptr, mmap_len);
        }
        mmap_ptr = nullptr;
        mmap_len = 0;
        if (sys_so) { ::dlclose(sys_so); sys_so = nullptr; }
        if (htp_so) { ::dlclose(htp_so); htp_so = nullptr; }
        initialized = false;
    }
};

QnnHtpRuntimeState g_qnn;
std::mutex g_qnn_mu;

size_t qnn_dtype_bytes(Qnn_DataType_t dt) noexcept {
    switch (dt) {
        case QNN_DATATYPE_FLOAT_32:       return 4;
        case QNN_DATATYPE_FLOAT_16:       return 2;
        case QNN_DATATYPE_UFIXED_POINT_8:
        case QNN_DATATYPE_SFIXED_POINT_8:
        case QNN_DATATYPE_UINT_8:
        case QNN_DATATYPE_INT_8:          return 1;
        case QNN_DATATYPE_UFIXED_POINT_16:
        case QNN_DATATYPE_SFIXED_POINT_16:return 2;
        default:                          return 4;
    }
}

} // namespace

extern "C" QNN_PLUGIN_EXPORT int prt_qnn_plugin_init(const char* context_bin_path) {
    std::lock_guard<std::mutex> lk(g_qnn_mu);
    g_qnn.teardown();
    if (!context_bin_path || context_bin_path[0] == '\0') return -1;

    const int fd = ::open(context_bin_path, O_RDONLY);
    if (fd < 0) return -2;
    struct stat st {};
    if (::fstat(fd, &st) != 0 || st.st_size < 64) {
        ::close(fd);
        return -3;
    }
    g_qnn.mmap_len = static_cast<size_t>(st.st_size);
    g_qnn.mmap_ptr = ::mmap(nullptr, g_qnn.mmap_len, PROT_READ, MAP_SHARED, fd, 0);
    ::close(fd);
    if (g_qnn.mmap_ptr == MAP_FAILED) {
        g_qnn.mmap_ptr = nullptr;
        return -4;
    }

    g_qnn.htp_so = ::dlopen("libQnnHtp.so", RTLD_NOW | RTLD_LOCAL);
    g_qnn.sys_so = ::dlopen("libQnnSystem.so", RTLD_NOW | RTLD_LOCAL);
    if (!g_qnn.htp_so || !g_qnn.sys_so) {
        g_qnn.teardown();
        return -5;
    }

    using GetProvidersFn = Qnn_ErrorHandle_t (*)(const QnnInterface_t***, uint32_t*);
    using GetSysProvidersFn = Qnn_ErrorHandle_t (*)(const QnnSystemInterface_t***, uint32_t*);
    auto get_prov = reinterpret_cast<GetProvidersFn>(::dlsym(g_qnn.htp_so, "QnnInterface_getProviders"));
    auto get_sys  = reinterpret_cast<GetSysProvidersFn>(::dlsym(g_qnn.sys_so, "QnnSystemInterface_getProviders"));
    if (!get_prov || !get_sys) {
        g_qnn.teardown();
        return -6;
    }

    const QnnInterface_t** provs = nullptr;
    uint32_t n_provs = 0;
    if (get_prov(&provs, &n_provs) != QNN_SUCCESS || n_provs == 0 || !provs[0]) {
        g_qnn.teardown();
        return -7;
    }
    g_qnn.qnn = &provs[0]->QNN_INTERFACE_VER_NAME;

    const QnnSystemInterface_t** sys_provs = nullptr;
    uint32_t n_sys = 0;
    if (get_sys(&sys_provs, &n_sys) != QNN_SUCCESS || n_sys == 0 || !sys_provs[0]) {
        g_qnn.teardown();
        return -8;
    }
    g_qnn.sys = &sys_provs[0]->QNN_SYSTEM_INTERFACE_VER_NAME;

    if (g_qnn.qnn->backendCreate(nullptr, nullptr, &g_qnn.backend) != QNN_SUCCESS) {
        g_qnn.teardown();
        return -9;
    }
    if (g_qnn.qnn->deviceCreate) {
        g_qnn.qnn->deviceCreate(nullptr, nullptr, &g_qnn.device);
    }

    // Inspect binary metadata to auto-bind graph name + input/output tensor descriptors
    QnnSystemContext_Handle_t sys_ctx = nullptr;
    if (g_qnn.sys->systemContextCreate(&sys_ctx) != QNN_SUCCESS) {
        g_qnn.teardown();
        return -10;
    }
    const QnnSystemContext_BinaryInfo_t* bin_info = nullptr;
    Qnn_ContextBinarySize_t bin_info_sz = 0;
    if (g_qnn.sys->systemContextGetBinaryInfo(sys_ctx, g_qnn.mmap_ptr, g_qnn.mmap_len, &bin_info, &bin_info_sz) != QNN_SUCCESS ||
        !bin_info) {
        g_qnn.sys->systemContextFree(sys_ctx);
        g_qnn.teardown();
        return -11;
    }

    const char* graph_name = nullptr;
    if (bin_info->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_1 &&
        bin_info->contextBinaryInfoV1.numGraphs > 0) {
        const auto& gi = bin_info->contextBinaryInfoV1.graphs[0].graphInfoV1;
        graph_name = gi.graphName;
        if (gi.numGraphInputs > 0 && gi.numGraphOutputs > 0) {
            g_qnn.in_tensor  = gi.graphInputs[0];
            g_qnn.out_tensor = gi.graphOutputs[0];
        }
    } else if (bin_info->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_2 &&
               bin_info->contextBinaryInfoV2.numGraphs > 0) {
        const auto& gi = bin_info->contextBinaryInfoV2.graphs[0].graphInfoV2;
        graph_name = gi.graphName;
        if (gi.numGraphInputs > 0 && gi.numGraphOutputs > 0) {
            g_qnn.in_tensor  = gi.graphInputs[0];
            g_qnn.out_tensor = gi.graphOutputs[0];
        }
    }

    if (!graph_name ||
        g_qnn.qnn->contextCreateFromBinary(
            g_qnn.backend, g_qnn.device, nullptr, g_qnn.mmap_ptr, g_qnn.mmap_len, &g_qnn.context, nullptr) != QNN_SUCCESS ||
        g_qnn.qnn->graphRetrieve(g_qnn.context, graph_name, &g_qnn.graph) != QNN_SUCCESS) {
        g_qnn.sys->systemContextFree(sys_ctx);
        g_qnn.teardown();
        return -12;
    }
    if (g_qnn.in_tensor.v1.quantizeParams.quantizationEncoding == QNN_QUANTIZATION_ENCODING_SCALE_OFFSET) {
        g_qnn.in_scale  = g_qnn.in_tensor.v1.quantizeParams.scaleOffsetEncoding.scale;
        g_qnn.in_offset = g_qnn.in_tensor.v1.quantizeParams.scaleOffsetEncoding.offset;
    }
    if (g_qnn.out_tensor.v1.quantizeParams.quantizationEncoding == QNN_QUANTIZATION_ENCODING_SCALE_OFFSET) {
        g_qnn.out_scale  = g_qnn.out_tensor.v1.quantizeParams.scaleOffsetEncoding.scale;
        g_qnn.out_offset = g_qnn.out_tensor.v1.quantizeParams.scaleOffsetEncoding.offset;
    }
    g_qnn.sys->systemContextFree(sys_ctx);

    // Optional Hexagon HTP DCVS BURST performance power config
    if (g_qnn.qnn->deviceGetInfrastructure) {
        QnnDevice_Infrastructure_t dev_infra = nullptr;
        if (g_qnn.qnn->deviceGetInfrastructure(&dev_infra) == QNN_SUCCESS && dev_infra) {
            auto* htp_infra = reinterpret_cast<QnnHtpDevice_Infrastructure_t*>(dev_infra);
            if (htp_infra->infraType == QNN_HTP_DEVICE_INFRASTRUCTURE_TYPE_PERF) {
                g_qnn.perf_infra = htp_infra->perfInfra;
                if (g_qnn.perf_infra.createPowerConfigId &&
                    g_qnn.perf_infra.createPowerConfigId(0, 0, &g_qnn.power_cfg_id) == QNN_SUCCESS) {
                    g_qnn.has_power_cfg = true;
                }
            }
        }
    }

    g_qnn.initialized = true;
    return 0;
}

extern "C" QNN_PLUGIN_EXPORT int prt_qnn_plugin_encode(
    const float* chw_rgb,
    uint32_t image_size,
    float* out_embeds,
    uint32_t num_visual_tokens,
    uint32_t llm_hidden_dim
) {
    std::lock_guard<std::mutex> lk(g_qnn_mu);
    if (!g_qnn.initialized || !chw_rgb || !out_embeds) return -1;

    const size_t n_in  = 3ULL * image_size * image_size;
    const size_t n_out = static_cast<size_t>(num_visual_tokens) * llm_hidden_dim;
    const Qnn_DataType_t in_dt  = g_qnn.in_tensor.v1.dataType;
    const Qnn_DataType_t out_dt = g_qnn.out_tensor.v1.dataType;

    g_qnn.in_stage.resize(n_in * qnn_dtype_bytes(in_dt));
    g_qnn.out_stage.resize(n_out * qnn_dtype_bytes(out_dt));

    if (in_dt == QNN_DATATYPE_FLOAT_32) {
        std::memcpy(g_qnn.in_stage.data(), chw_rgb, n_in * sizeof(float));
    } else if (in_dt == QNN_DATATYPE_FLOAT_16) {
        auto* dst = reinterpret_cast<uint16_t*>(g_qnn.in_stage.data());
        for (size_t i = 0; i < n_in; ++i) dst[i] = f32_to_f16_scalar(chw_rgb[i]);
    } else if (in_dt == QNN_DATATYPE_UFIXED_POINT_8) {
        const float inv_s = g_qnn.in_scale != 0.0f ? (1.0f / g_qnn.in_scale) : 1.0f;
        for (size_t i = 0; i < n_in; ++i) {
            const int q = static_cast<int>(std::round(chw_rgb[i] * inv_s)) - g_qnn.in_offset;
            g_qnn.in_stage[i] = static_cast<uint8_t>(std::clamp(q, 0, 255));
        }
    } else {
        const float inv_s = g_qnn.in_scale != 0.0f ? (1.0f / g_qnn.in_scale) : 1.0f;
        auto* dst = reinterpret_cast<int8_t*>(g_qnn.in_stage.data());
        for (size_t i = 0; i < n_in; ++i) {
            const int q = static_cast<int>(std::round(chw_rgb[i] * inv_s)) - g_qnn.in_offset;
            dst[i] = static_cast<int8_t>(std::clamp(q, -128, 127));
        }
    }

    Qnn_Tensor_t in_t  = g_qnn.in_tensor;
    Qnn_Tensor_t out_t = g_qnn.out_tensor;
    in_t.v1.memType = QNN_TENSORMEMTYPE_RAW;
    in_t.v1.clientBuf.data = g_qnn.in_stage.data();
    in_t.v1.clientBuf.dataSize = static_cast<uint32_t>(g_qnn.in_stage.size());
    out_t.v1.memType = QNN_TENSORMEMTYPE_RAW;
    out_t.v1.clientBuf.data = g_qnn.out_stage.data();
    out_t.v1.clientBuf.dataSize = static_cast<uint32_t>(g_qnn.out_stage.size());

    if (g_qnn.has_power_cfg && g_qnn.perf_infra.setPowerConfig) {
        QnnHtpPerfInfrastructure_PowerConfig_t pcfg {};
        pcfg.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_V3;
        pcfg.dcvsV3Config.contextId = g_qnn.power_cfg_id;
        pcfg.dcvsV3Config.setDcvsEnable = 1;
        pcfg.dcvsV3Config.dcvsEnable = 0;
        pcfg.dcvsV3Config.powerMode = QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_BURST;
        const QnnHtpPerfInfrastructure_PowerConfig_t* cfgs[] = { &pcfg, nullptr };
        g_qnn.perf_infra.setPowerConfig(g_qnn.power_cfg_id, cfgs);
    }

    const Qnn_ErrorHandle_t err = g_qnn.qnn->graphExecute(g_qnn.graph, &in_t, 1, &out_t, 1, nullptr, nullptr);

    if (g_qnn.has_power_cfg && g_qnn.perf_infra.setPowerConfig) {
        QnnHtpPerfInfrastructure_PowerConfig_t pcfg {};
        pcfg.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_V3;
        pcfg.dcvsV3Config.contextId = g_qnn.power_cfg_id;
        pcfg.dcvsV3Config.setDcvsEnable = 1;
        pcfg.dcvsV3Config.dcvsEnable = 1;
        pcfg.dcvsV3Config.powerMode = QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_POWER_SAVER_MODE;
        const QnnHtpPerfInfrastructure_PowerConfig_t* cfgs[] = { &pcfg, nullptr };
        g_qnn.perf_infra.setPowerConfig(g_qnn.power_cfg_id, cfgs);
    }

    if (err != QNN_SUCCESS) return -2;

    if (out_dt == QNN_DATATYPE_FLOAT_32) {
        std::memcpy(out_embeds, g_qnn.out_stage.data(), n_out * sizeof(float));
    } else if (out_dt == QNN_DATATYPE_FLOAT_16) {
        const auto* src = reinterpret_cast<const uint16_t*>(g_qnn.out_stage.data());
        for (size_t i = 0; i < n_out; ++i) out_embeds[i] = f16_to_f32_scalar(src[i]);
    } else if (out_dt == QNN_DATATYPE_UFIXED_POINT_8) {
        for (size_t i = 0; i < n_out; ++i) {
            out_embeds[i] = (static_cast<int>(g_qnn.out_stage[i]) + g_qnn.out_offset) * g_qnn.out_scale;
        }
    } else {
        const auto* src = reinterpret_cast<const int8_t*>(g_qnn.out_stage.data());
        for (size_t i = 0; i < n_out; ++i) {
            out_embeds[i] = (static_cast<int>(src[i]) + g_qnn.out_offset) * g_qnn.out_scale;
        }
    }
    return 0;
}

extern "C" QNN_PLUGIN_EXPORT void prt_qnn_plugin_shutdown(void) {
    std::lock_guard<std::mutex> lk(g_qnn_mu);
    g_qnn.teardown();
}

#else // Deterministic Host / CI Mock Build (-DPOCKETRT_QNN_MOCK_TEST=1)

namespace {
bool g_mock_ready = false;
float g_mock_gain = 1.0f;
}

extern "C" QNN_PLUGIN_EXPORT int prt_qnn_plugin_init(const char* context_bin_path) {
    if (!context_bin_path || context_bin_path[0] == '\0') {
        g_mock_ready = true;
        g_mock_gain = 1.0f;
        return 0;
    }
    const int fd = ::open(context_bin_path, O_RDONLY);
    if (fd < 0) return -1;
    uint8_t hdr[8] = {};
    const ssize_t n = ::read(fd, hdr, sizeof(hdr));
    ::close(fd);
    if (n < 8 || std::memcmp(hdr, "PQNN", 4) != 0) return -2;
    std::memcpy(&g_mock_gain, hdr + 4, sizeof(float));
    g_mock_ready = true;
    return 0;
}

extern "C" QNN_PLUGIN_EXPORT int prt_qnn_plugin_encode(
    const float* chw_rgb,
    uint32_t image_size,
    float* out_embeds,
    uint32_t num_visual_tokens,
    uint32_t llm_hidden_dim
) {
    if (!g_mock_ready || !chw_rgb || !out_embeds || image_size == 0) return -1;
    if (g_mock_gain < 0.0f) return -3; // simulated FastRPC DSP SSR error for circuit-breaker test
    const size_t plane = static_cast<size_t>(image_size) * image_size;
    for (uint32_t t = 0; t < num_visual_tokens; ++t) {
        const size_t px = (static_cast<size_t>(t) * 17ULL) % plane;
        const float r = chw_rgb[px];
        const float g = chw_rgb[plane + px];
        const float b = chw_rgb[2 * plane + px];
        const float base = (0.25f * r + 0.5f * g + 0.25f * b) * g_mock_gain;
        float* row = out_embeds + static_cast<size_t>(t) * llm_hidden_dim;
        for (uint32_t d = 0; d < llm_hidden_dim; ++d) {
            row[d] = base * (1.0f + 0.01f * static_cast<float>(d & 7u));
        }
    }
    return 0;
}

extern "C" QNN_PLUGIN_EXPORT void prt_qnn_plugin_shutdown(void) {
    g_mock_ready = false;
}

#endif
