/*
 * Standalone `libpocketrt_qnn.so` Dynamic Operator Module for Qualcomm Snapdragon Hexagon HTP NPU (MIT License)
 *
 * Implements BOTH PocketRT QNN C ABIs in a single 16KB-page-aligned plugin library:
 *   1. v1 Fixed-Shape Multimodal Vision Offload (`prt_qnn_plugin_init/encode/shutdown`)
 *      - Zero-copy `mmap` of serialized Hexagon HTP `.bin` context binaries
 *      - Auto-discovers graph & tensor quantization via `QnnSystemContext_getBinaryInfo`
 *      - DCVS v3 `BURST` -> `POWER_SAVER_MODE` power voting around ViT slices
 *   2. v2 Dynamic LLM Dense Linear & Sparse MoE Offload (`prt_qnn_llm_*`)
 *      - Compiles out-of-the-box with Android NDK alone (ZERO proprietary QAIRT SDK headers needed)
 *        via `backends/qnn_plugin/qnn_minimal_abi.h` (or with `-DPOCKETRT_WITH_QAIRT_SDK=1`)
 *      - Dynamically binds `libQnnHtp.so` + FastRPC ION/DMA-BUF `libcdsprpc.so` (`rpcmem_*`)
 *      - Architecture-aware Hexagon HMX routing (`v68`/`v73` `W8A8` `HMX_I8ONLY`; `v75`/`v79`/`v81` `FP16`+`W8A8`)
 *      - Bounded Segmented `rpcmem` ION DMA-BUF Exact-LRU Weight Slot Pool strictly `<= max_fastrpc_window_bytes`
 *        (protects 16GB-32GB 35B MoE GGUF models against Xiaomi HyperOS's 1.5 GB FastRPC ceiling!)
 *      - Shape-bucketed QNN HTP `qti.aisw::MatMul` graph cache + Counting-Sort MoE `Gate/Up + SwiGLU + Down`
 *        with strictly 0 heap allocations on the decode hot path.
 */

#include "../../backends/qnn_plugin/pocket_rt_qnn_plugin.h"
#include "../../core/internal/quant_types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <mutex>
#include <new>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#if defined(__ANDROID__)
#  include <sys/system_properties.h>
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
#  include <arm_neon.h>
#endif

#if defined(_WIN32)
#  define QNN_PLUGIN_EXPORT __declspec(dllexport)
#else
#  define QNN_PLUGIN_EXPORT __attribute__((visibility("default")))
#endif

#if defined(POCKETRT_QNN_MOCK_TEST)

// ============================================================================
// Deterministic Lightweight Mock Build (`./scripts/build_qnn_plugin.sh --mock`)
// ============================================================================
namespace {
bool  g_mock_ready = false;
float g_mock_gain  = 1.0f;
} // namespace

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
    if (g_mock_gain < 0.0f) return -3;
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

#else // Production Snapdragon QNN HTP + Host Provider-Driven Build

#if defined(POCKETRT_WITH_QAIRT_SDK)
#  include "QnnInterface.h"
#  include "System/QnnSystemInterface.h"
#  include "HTP/QnnHtpDevice.h"
#  include "HTP/QnnHtpPerfInfrastructure.h"
#  ifndef RPCMEM_HEAP_ID_SYSTEM
#    define RPCMEM_HEAP_ID_SYSTEM 25
#  endif
#  ifndef RPCMEM_DEFAULT_FLAGS
#    define RPCMEM_DEFAULT_FLAGS 1u
#  endif
typedef void  (*prt_rpcmem_init_fn)(void);
typedef void  (*prt_rpcmem_deinit_fn)(void);
typedef void* (*prt_rpcmem_alloc_fn)(int heapid, uint32_t flags, int size);
typedef void  (*prt_rpcmem_free_fn)(void* po);
typedef int   (*prt_rpcmem_to_fd_fn)(void* po);
#else
#  include "../../backends/qnn_plugin/qnn_minimal_abi.h"
#endif

namespace {

using pocketrt::TensorType;
using pocketrt::fp16_to_fp32;
using pocketrt::fp32_to_fp16;
using pocketrt::bf16_to_fp32;

// ── Exported Telemetry Struct for Oracle / Diagnostics ──────────────────────
struct PrtQnnLlmDebugStats {
    uint64_t rpcmem_allocated_bytes;
    uint64_t rpcmem_peak_bytes;
    uint64_t fastrpc_window_cap_bytes;
    uint64_t slot_hits;
    uint64_t slot_misses;
    uint64_t slot_evictions;
    uint64_t mem_registrations;
    uint64_t graphs_compiled;
    uint64_t graph_executes;
    uint64_t direct_neon_unpack_rows;
    uint32_t active_slots;
    uint32_t htp_arch;
    uint32_t bound_via_vtable;
    uint32_t fused_pair_executes;
};

// ── Dynamically Resolved QNN + FastRPC `rpcmem` Function Table ──────────────
struct QnnDynamicApi {
    void* htp_so = nullptr;
    void* sys_so = nullptr;
    void* rpc_so = nullptr;
    bool  close_htp = false;
    bool  close_sys = false;
    bool  close_rpc = false;

    QnnBackend_CreateFn_t              backendCreate              = nullptr;
    QnnBackend_FreeFn_t                backendFree                = nullptr;
    QnnDevice_CreateFn_t               deviceCreate               = nullptr;
    QnnDevice_FreeFn_t                 deviceFree                 = nullptr;
    QnnDevice_GetInfrastructureFn_t    deviceGetInfrastructure    = nullptr;
    QnnContext_CreateFn_t              contextCreate              = nullptr;
    QnnContext_CreateFromBinaryFn_t    contextCreateFromBinary    = nullptr;
    QnnContext_FreeFn_t                contextFree                = nullptr;
    QnnGraph_CreateFn_t                graphCreate                = nullptr;
    QnnGraph_AddNodeFn_t               graphAddNode               = nullptr;
    QnnGraph_FinalizeFn_t              graphFinalize              = nullptr;
    QnnGraph_RetrieveFn_t              graphRetrieve              = nullptr;
    QnnGraph_ExecuteFn_t               graphExecute               = nullptr;
    QnnTensor_CreateContextTensorFn_t  tensorCreateContextTensor  = nullptr;
    QnnTensor_CreateGraphTensorFn_t    tensorCreateGraphTensor    = nullptr;
    QnnMem_RegisterFn_t                memRegister                = nullptr;
    QnnMem_DeRegisterFn_t              memDeRegister              = nullptr;

    QnnSystemContext_CreateFn_t        systemContextCreate        = nullptr;
    QnnSystemContext_GetBinaryInfoFn_t systemContextGetBinaryInfo = nullptr;
    QnnSystemContext_FreeFn_t          systemContextFree          = nullptr;

    prt_rpcmem_init_fn                 rpcmem_init                = nullptr;
    prt_rpcmem_deinit_fn               rpcmem_deinit              = nullptr;
    prt_rpcmem_alloc_fn                rpcmem_alloc               = nullptr;
    prt_rpcmem_free_fn                 rpcmem_free                = nullptr;
    prt_rpcmem_to_fd_fn                rpcmem_to_fd               = nullptr;
    bool                               rpcmem_ready               = false;
    bool                               bound_via_vtable           = false;

    bool load_htp(bool need_system_so) noexcept {
        const char* htp_override = std::getenv("POCKETRT_QNN_PROVIDER_LIB");
        const char* htp_name = (htp_override && htp_override[0] != '\0') ? htp_override : "libQnnHtp.so";
        if (std::strcmp(htp_name, "@self") == 0) {
            htp_so = ::dlopen(nullptr, RTLD_NOW);
            close_htp = false;
        } else {
            htp_so = ::dlopen(htp_name, RTLD_NOW | RTLD_LOCAL);
            close_htp = (htp_so != nullptr);
        }
        if (!htp_so) return false;

        const char* force_vtable_env = std::getenv("POCKETRT_QNN_VTABLE_ONLY");
        const bool force_vtable = (force_vtable_env && force_vtable_env[0] == '1');

        // 1. Resolve direct flat C symbols when exported by libQnnHtp.so
        if (!force_vtable) {
            backendCreate             = reinterpret_cast<QnnBackend_CreateFn_t>(::dlsym(htp_so, "QnnBackend_create"));
            backendFree               = reinterpret_cast<QnnBackend_FreeFn_t>(::dlsym(htp_so, "QnnBackend_free"));
            deviceCreate              = reinterpret_cast<QnnDevice_CreateFn_t>(::dlsym(htp_so, "QnnDevice_create"));
            deviceFree                = reinterpret_cast<QnnDevice_FreeFn_t>(::dlsym(htp_so, "QnnDevice_free"));
            deviceGetInfrastructure   = reinterpret_cast<QnnDevice_GetInfrastructureFn_t>(::dlsym(htp_so, "QnnDevice_getInfrastructure"));
            contextCreate             = reinterpret_cast<QnnContext_CreateFn_t>(::dlsym(htp_so, "QnnContext_create"));
            contextCreateFromBinary   = reinterpret_cast<QnnContext_CreateFromBinaryFn_t>(::dlsym(htp_so, "QnnContext_createFromBinary"));
            contextFree               = reinterpret_cast<QnnContext_FreeFn_t>(::dlsym(htp_so, "QnnContext_free"));
            graphCreate               = reinterpret_cast<QnnGraph_CreateFn_t>(::dlsym(htp_so, "QnnGraph_create"));
            graphAddNode              = reinterpret_cast<QnnGraph_AddNodeFn_t>(::dlsym(htp_so, "QnnGraph_addNode"));
            graphFinalize             = reinterpret_cast<QnnGraph_FinalizeFn_t>(::dlsym(htp_so, "QnnGraph_finalize"));
            graphRetrieve             = reinterpret_cast<QnnGraph_RetrieveFn_t>(::dlsym(htp_so, "QnnGraph_retrieve"));
            graphExecute              = reinterpret_cast<QnnGraph_ExecuteFn_t>(::dlsym(htp_so, "QnnGraph_execute"));
            tensorCreateContextTensor = reinterpret_cast<QnnTensor_CreateContextTensorFn_t>(::dlsym(htp_so, "QnnTensor_createContextTensor"));
            tensorCreateGraphTensor   = reinterpret_cast<QnnTensor_CreateGraphTensorFn_t>(::dlsym(htp_so, "QnnTensor_createGraphTensor"));
            memRegister               = reinterpret_cast<QnnMem_RegisterFn_t>(::dlsym(htp_so, "QnnMem_register"));
            memDeRegister             = reinterpret_cast<QnnMem_DeRegisterFn_t>(::dlsym(htp_so, "QnnMem_deRegister"));
        }

        // 2. Fallback (or primary on `-fvisibility=hidden` Maven/OEM `libQnnHtp.so`) via `QnnInterface_getProviders`
        //    Works in BOTH clean-room zero-proprietary-header builds and `-DPOCKETRT_WITH_QAIRT_SDK=1` builds!
        if (!backendCreate || !graphExecute) {
            using GetProvidersFn = Qnn_ErrorHandle_t (*)(const QnnInterface_t***, uint32_t*);
            if (auto get_prov = reinterpret_cast<GetProvidersFn>(::dlsym(htp_so, "QnnInterface_getProviders"))) {
                const QnnInterface_t** provs = nullptr;
                uint32_t n_provs = 0;
                if (get_prov(&provs, &n_provs) == QNN_SUCCESS && provs && n_provs > 0) {
                    const char* allow_untested = std::getenv("POCKETRT_QNN_ALLOW_UNTESTED_MINOR");
                    const bool allow_any_minor = (allow_untested && allow_untested[0] == '1');
                    const QnnInterface_t* chosen = nullptr;
                    for (uint32_t i = 0; i < n_provs; ++i) {
                        const auto* p = provs[i];
                        if (!p) continue;
                        const uint32_t maj = p->apiVersion.coreApiVersion.major;
                        const uint32_t min = p->apiVersion.coreApiVersion.minor;
                        if (maj != PRT_QNN_CORE_API_MAJOR_SUPPORTED) continue;
                        if (min < PRT_QNN_MIN_CORE_API_MINOR) continue;
                        if (!allow_any_minor && min > PRT_QNN_MAX_TESTED_CORE_API_MINOR) continue;
                        if (!chosen || min > chosen->apiVersion.coreApiVersion.minor) {
                            chosen = p;
                        }
                    }
                    // Never fall back to an incompatible major/minor vtable (prevents cross-QAIRT ABI crashes)!
                    if (chosen) {
                        const auto& q = chosen->QNN_INTERFACE_VER_NAME;
                        if (!backendCreate)             backendCreate             = q.backendCreate;
                        if (!backendFree)               backendFree               = q.backendFree;
                        if (!deviceCreate)              deviceCreate              = q.deviceCreate;
                        if (!deviceFree)                deviceFree                = q.deviceFree;
                        if (!deviceGetInfrastructure)   deviceGetInfrastructure   = q.deviceGetInfrastructure;
                        if (!contextCreate)             contextCreate             = q.contextCreate;
                        if (!contextCreateFromBinary)   contextCreateFromBinary   = q.contextCreateFromBinary;
                        if (!contextFree)               contextFree               = q.contextFree;
                        if (!graphCreate)               graphCreate               = q.graphCreate;
                        if (!graphAddNode)              graphAddNode              = q.graphAddNode;
                        if (!graphFinalize)             graphFinalize             = q.graphFinalize;
                        if (!graphRetrieve)             graphRetrieve             = q.graphRetrieve;
                        if (!graphExecute)              graphExecute              = q.graphExecute;
                        if (!tensorCreateContextTensor) tensorCreateContextTensor = q.tensorCreateContextTensor;
                        if (!tensorCreateGraphTensor)   tensorCreateGraphTensor   = q.tensorCreateGraphTensor;
                        if (!memRegister)               memRegister               = q.memRegister;
                        if (!memDeRegister)             memDeRegister             = q.memDeRegister;
                        bound_via_vtable = (backendCreate != nullptr && backendFree != nullptr &&
                                            contextCreate != nullptr && contextFree != nullptr &&
                                            graphCreate != nullptr && graphAddNode != nullptr &&
                                            graphFinalize != nullptr && graphExecute != nullptr &&
                                            tensorCreateContextTensor != nullptr && tensorCreateGraphTensor != nullptr);
                    }
                }
            }
        }

        if (need_system_so) {
            const char* sys_override = std::getenv("POCKETRT_QNN_SYSTEM_LIB");
            const char* sys_name = (sys_override && sys_override[0] != '\0') ? sys_override : "libQnnSystem.so";
            if (std::strcmp(sys_name, "@self") == 0) {
                sys_so = ::dlopen(nullptr, RTLD_NOW);
                close_sys = false;
            } else {
                sys_so = ::dlopen(sys_name, RTLD_NOW | RTLD_LOCAL);
                if (!sys_so && htp_override && htp_override[0] != '\0') {
                    sys_so = (std::strcmp(htp_override, "@self") == 0)
                        ? ::dlopen(nullptr, RTLD_NOW)
                        : ::dlopen(htp_override, RTLD_NOW | RTLD_LOCAL);
                    close_sys = (sys_so != nullptr && std::strcmp(htp_override, "@self") != 0);
                } else {
                    close_sys = (sys_so != nullptr);
                }
            }
            if (!sys_so) return false;
            if (!force_vtable) {
                systemContextCreate        = reinterpret_cast<QnnSystemContext_CreateFn_t>(::dlsym(sys_so, "QnnSystemContext_create"));
                systemContextGetBinaryInfo = reinterpret_cast<QnnSystemContext_GetBinaryInfoFn_t>(::dlsym(sys_so, "QnnSystemContext_getBinaryInfo"));
                systemContextFree          = reinterpret_cast<QnnSystemContext_FreeFn_t>(::dlsym(sys_so, "QnnSystemContext_free"));
            }
            if (!systemContextCreate || !systemContextGetBinaryInfo || !systemContextFree) {
                using GetSysFn = Qnn_ErrorHandle_t (*)(const QnnSystemInterface_t***, uint32_t*);
                if (auto get_sys = reinterpret_cast<GetSysFn>(::dlsym(sys_so, "QnnSystemInterface_getProviders"))) {
                    const QnnSystemInterface_t** sp = nullptr;
                    uint32_t ns = 0;
                    if (get_sys(&sp, &ns) == QNN_SUCCESS && sp && ns > 0) {
                        const QnnSystemInterface_t* chosen_sys = nullptr;
                        for (uint32_t i = 0; i < ns; ++i) {
                            if (sp[i] && sp[i]->systemApiVersion.major == PRT_QNN_SYSTEM_API_MAJOR_SUPPORTED) {
                                chosen_sys = sp[i];
                                break;
                            }
                        }
                        if (chosen_sys) {
                            const auto& s = chosen_sys->QNN_SYSTEM_INTERFACE_VER_NAME;
                            if (!systemContextCreate)        systemContextCreate        = s.systemContextCreate;
                            if (!systemContextGetBinaryInfo) systemContextGetBinaryInfo = s.systemContextGetBinaryInfo;
                            if (!systemContextFree)          systemContextFree          = s.systemContextFree;
                        }
                    }
                }
            }
            if (!systemContextCreate || !systemContextGetBinaryInfo || !systemContextFree) return false;
        }

        // 2. Dynamically load FastRPC ION/DMA-BUF allocator (`libcdsprpc.so`) when available
        const char* rpc_override = std::getenv("POCKETRT_RPCMEM_LIB");
        if (rpc_override && rpc_override[0] != '\0') {
            if (std::strcmp(rpc_override, "@self") == 0) {
                rpc_so = ::dlopen(nullptr, RTLD_NOW);
                close_rpc = false;
            } else {
                rpc_so = ::dlopen(rpc_override, RTLD_NOW | RTLD_LOCAL);
                close_rpc = (rpc_so != nullptr);
            }
        } else {
            rpc_so = ::dlopen("libcdsprpc.so", RTLD_NOW | RTLD_LOCAL);
            if (!rpc_so) rpc_so = ::dlopen("/vendor/lib64/libcdsprpc.so", RTLD_NOW | RTLD_LOCAL);
            if (!rpc_so) rpc_so = ::dlopen("libadsprpc.so", RTLD_NOW | RTLD_LOCAL);
            close_rpc = (rpc_so != nullptr);
            if (!rpc_so && htp_override && htp_override[0] != '\0') {
                if (std::strcmp(htp_override, "@self") == 0) {
                    rpc_so = ::dlopen(nullptr, RTLD_NOW);
                    close_rpc = false;
                } else {
                    rpc_so = ::dlopen(htp_override, RTLD_NOW | RTLD_LOCAL);
                    close_rpc = (rpc_so != nullptr);
                }
            }
        }
        if (rpc_so) {
            rpcmem_init   = reinterpret_cast<prt_rpcmem_init_fn>(::dlsym(rpc_so, "rpcmem_init"));
            rpcmem_deinit = reinterpret_cast<prt_rpcmem_deinit_fn>(::dlsym(rpc_so, "rpcmem_deinit"));
            rpcmem_alloc  = reinterpret_cast<prt_rpcmem_alloc_fn>(::dlsym(rpc_so, "rpcmem_alloc"));
            rpcmem_free   = reinterpret_cast<prt_rpcmem_free_fn>(::dlsym(rpc_so, "rpcmem_free"));
            rpcmem_to_fd  = reinterpret_cast<prt_rpcmem_to_fd_fn>(::dlsym(rpc_so, "rpcmem_to_fd"));
            if (rpcmem_alloc && rpcmem_free) {
                if (rpcmem_init) rpcmem_init();
                rpcmem_ready = true;
            }
        }
        return (backendCreate != nullptr && backendFree != nullptr &&
                contextCreate != nullptr && contextFree != nullptr &&
                graphCreate != nullptr && graphAddNode != nullptr &&
                graphFinalize != nullptr && graphExecute != nullptr &&
                tensorCreateContextTensor != nullptr && tensorCreateGraphTensor != nullptr);
    }

    void unload() noexcept {
        if (rpcmem_ready && rpcmem_deinit) {
            rpcmem_deinit();
        }
        rpcmem_ready = false;
        if (rpc_so && close_rpc) ::dlclose(rpc_so);
        if (sys_so && close_sys) ::dlclose(sys_so);
        if (htp_so && close_htp) ::dlclose(htp_so);
        *this = QnnDynamicApi{};
    }
};

size_t qnn_dtype_bytes(Qnn_DataType_t dt) noexcept {
    switch (dt) {
        case QNN_DATATYPE_FLOAT_32:        return 4;
        case QNN_DATATYPE_FLOAT_16:        return 2;
        case QNN_DATATYPE_UFIXED_POINT_8:
        case QNN_DATATYPE_SFIXED_POINT_8:
        case QNN_DATATYPE_UINT_8:
        case QNN_DATATYPE_INT_8:           return 1;
        case QNN_DATATYPE_UFIXED_POINT_16:
        case QNN_DATATYPE_SFIXED_POINT_16: return 2;
        default:                           return 4;
    }
}

uint32_t detect_snapdragon_htp_arch(const char* hint_path) noexcept {
    if (const char* env_arch = std::getenv("POCKETRT_QNN_HTP_ARCH")) {
        const long v = std::strtol(env_arch, nullptr, 10);
        if (v == 68 || v == 73 || v == 75 || v == 79 || v == 81) return static_cast<uint32_t>(v);
    }
    if (hint_path && hint_path[0] != '\0') {
        if (std::strstr(hint_path, "v81")) return PRT_QNN_HTP_V81;
        if (std::strstr(hint_path, "v79")) return PRT_QNN_HTP_V79;
        if (std::strstr(hint_path, "v75")) return PRT_QNN_HTP_V75;
        if (std::strstr(hint_path, "v73")) return PRT_QNN_HTP_V73;
        if (std::strstr(hint_path, "v68")) return PRT_QNN_HTP_V68;
    }
#if defined(__ANDROID__)
    char soc[PROP_VALUE_MAX] = {0};
    char plat[PROP_VALUE_MAX] = {0};
    __system_property_get("ro.soc.model", soc);
    __system_property_get("ro.board.platform", plat);
    if (std::strstr(soc, "SM8850") || std::strstr(plat, "canoe")) return PRT_QNN_HTP_V81;
    if (std::strstr(soc, "SM8750") || std::strstr(plat, "sun"))   return PRT_QNN_HTP_V79;
    if (std::strstr(soc, "SM8650") || std::strstr(plat, "pineapple")) return PRT_QNN_HTP_V75;
    if (std::strstr(soc, "SM8550") || std::strstr(soc, "SM8635") || std::strstr(soc, "SM8735") ||
        std::strstr(plat, "kalama") || std::strstr(plat, "cliff")) {
        return PRT_QNN_HTP_V73;
    }
    if (std::strstr(soc, "SM8450") || std::strstr(soc, "SM8475") || std::strstr(soc, "SM8350") ||
        std::strstr(plat, "taro") || std::strstr(plat, "lahaina")) {
        return PRT_QNN_HTP_V68;
    }
#endif
    // Default conservatively to v73 (`W8A8` `HMX_I8ONLY`) if SoC string is unrecognized
    return PRT_QNN_HTP_V73;
}

// ============================================================================
// 1. v1 Fixed-Shape Multimodal ViT Offload Runtime (`prt_qnn_plugin_*`)
// ============================================================================

struct QnnViTRuntimeState {
    QnnDynamicApi api {};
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
        if (has_power_cfg && perf_infra.destroyPowerConfigId) {
            perf_infra.destroyPowerConfigId(power_cfg_id);
            has_power_cfg = false;
        }
        if (context && api.contextFree) api.contextFree(context, nullptr);
        if (device && api.deviceFree)   api.deviceFree(device);
        if (backend && api.backendFree) api.backendFree(backend);
        context = nullptr;
        graph   = nullptr;
        device  = nullptr;
        backend = nullptr;
        if (mmap_ptr && mmap_ptr != MAP_FAILED) {
            ::munmap(mmap_ptr, mmap_len);
        }
        mmap_ptr = nullptr;
        mmap_len = 0;
        api.unload();
        initialized = false;
    }
};

QnnViTRuntimeState g_qnn_vit;
std::mutex         g_qnn_vit_mu;

} // namespace

extern "C" QNN_PLUGIN_EXPORT int prt_qnn_plugin_init(const char* context_bin_path) {
    std::lock_guard<std::mutex> lk(g_qnn_vit_mu);
    g_qnn_vit.teardown();
    if (!context_bin_path || context_bin_path[0] == '\0') return -1;

    const int fd = ::open(context_bin_path, O_RDONLY);
    if (fd < 0) return -2;
    struct stat st {};
    if (::fstat(fd, &st) != 0 || st.st_size < 64) {
        ::close(fd);
        return -3;
    }
    g_qnn_vit.mmap_len = static_cast<size_t>(st.st_size);
    g_qnn_vit.mmap_ptr = ::mmap(nullptr, g_qnn_vit.mmap_len, PROT_READ, MAP_SHARED, fd, 0);
    ::close(fd);
    if (g_qnn_vit.mmap_ptr == MAP_FAILED) {
        g_qnn_vit.mmap_ptr = nullptr;
        return -4;
    }

    if (!g_qnn_vit.api.load_htp(true) || !g_qnn_vit.api.contextCreateFromBinary || !g_qnn_vit.api.graphRetrieve) {
        g_qnn_vit.teardown();
        return -5;
    }
    if (g_qnn_vit.api.backendCreate(nullptr, nullptr, &g_qnn_vit.backend) != QNN_SUCCESS) {
        g_qnn_vit.teardown();
        return -9;
    }
    if (g_qnn_vit.api.deviceCreate) {
        g_qnn_vit.api.deviceCreate(nullptr, nullptr, &g_qnn_vit.device);
    }

    QnnSystemContext_Handle_t sys_ctx = nullptr;
    if (g_qnn_vit.api.systemContextCreate(&sys_ctx) != QNN_SUCCESS) {
        g_qnn_vit.teardown();
        return -10;
    }
    const QnnSystemContext_BinaryInfo_t* bin_info = nullptr;
    Qnn_ContextBinarySize_t bin_info_sz = 0;
    if (g_qnn_vit.api.systemContextGetBinaryInfo(sys_ctx, g_qnn_vit.mmap_ptr, g_qnn_vit.mmap_len, &bin_info, &bin_info_sz) != QNN_SUCCESS ||
        !bin_info) {
        g_qnn_vit.api.systemContextFree(sys_ctx);
        g_qnn_vit.teardown();
        return -11;
    }

    const char* graph_name = nullptr;
    if ((bin_info->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_1 ||
         bin_info->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_2) &&
        bin_info->contextBinaryInfoV1.numGraphs > 0) {
        const auto& gi = bin_info->contextBinaryInfoV1.graphs[0].graphInfoV1;
        graph_name = gi.graphName;
        if (gi.numGraphInputs > 0 && gi.numGraphOutputs > 0) {
            g_qnn_vit.in_tensor  = gi.graphInputs[0];
            g_qnn_vit.out_tensor = gi.graphOutputs[0];
        }
    }

    if (!graph_name ||
        g_qnn_vit.api.contextCreateFromBinary(
            g_qnn_vit.backend, g_qnn_vit.device, nullptr, g_qnn_vit.mmap_ptr, g_qnn_vit.mmap_len, &g_qnn_vit.context, nullptr) != QNN_SUCCESS ||
        g_qnn_vit.api.graphRetrieve(g_qnn_vit.context, graph_name, &g_qnn_vit.graph) != QNN_SUCCESS) {
        g_qnn_vit.api.systemContextFree(sys_ctx);
        g_qnn_vit.teardown();
        return -12;
    }
    if (g_qnn_vit.in_tensor.v1.quantizeParams.quantizationEncoding == QNN_QUANTIZATION_ENCODING_SCALE_OFFSET) {
        g_qnn_vit.in_scale  = g_qnn_vit.in_tensor.v1.quantizeParams.scaleOffsetEncoding.scale;
        g_qnn_vit.in_offset = g_qnn_vit.in_tensor.v1.quantizeParams.scaleOffsetEncoding.offset;
    }
    if (g_qnn_vit.out_tensor.v1.quantizeParams.quantizationEncoding == QNN_QUANTIZATION_ENCODING_SCALE_OFFSET) {
        g_qnn_vit.out_scale  = g_qnn_vit.out_tensor.v1.quantizeParams.scaleOffsetEncoding.scale;
        g_qnn_vit.out_offset = g_qnn_vit.out_tensor.v1.quantizeParams.scaleOffsetEncoding.offset;
    }
    g_qnn_vit.api.systemContextFree(sys_ctx);

    if (g_qnn_vit.api.deviceGetInfrastructure) {
        QnnDevice_Infrastructure_t dev_infra = nullptr;
        if (g_qnn_vit.api.deviceGetInfrastructure(&dev_infra) == QNN_SUCCESS && dev_infra) {
            auto* htp_infra = reinterpret_cast<QnnHtpDevice_Infrastructure_t*>(dev_infra);
            if (htp_infra->infraType == QNN_HTP_DEVICE_INFRASTRUCTURE_TYPE_PERF) {
                g_qnn_vit.perf_infra = htp_infra->perfInfra;
                if (g_qnn_vit.perf_infra.createPowerConfigId &&
                    g_qnn_vit.perf_infra.createPowerConfigId(0, 0, &g_qnn_vit.power_cfg_id) == QNN_SUCCESS) {
                    g_qnn_vit.has_power_cfg = true;
                }
            }
        }
    }
    g_qnn_vit.initialized = true;
    return 0;
}

extern "C" QNN_PLUGIN_EXPORT int prt_qnn_plugin_encode(
    const float* chw_rgb,
    uint32_t image_size,
    float* out_embeds,
    uint32_t num_visual_tokens,
    uint32_t llm_hidden_dim
) {
    std::lock_guard<std::mutex> lk(g_qnn_vit_mu);
    if (!g_qnn_vit.initialized || !chw_rgb || !out_embeds) return -1;

    const size_t n_in  = 3ULL * image_size * image_size;
    const size_t n_out = static_cast<size_t>(num_visual_tokens) * llm_hidden_dim;
    const Qnn_DataType_t in_dt  = g_qnn_vit.in_tensor.v1.dataType;
    const Qnn_DataType_t out_dt = g_qnn_vit.out_tensor.v1.dataType;

    g_qnn_vit.in_stage.resize(n_in * qnn_dtype_bytes(in_dt));
    g_qnn_vit.out_stage.resize(n_out * qnn_dtype_bytes(out_dt));

    if (in_dt == QNN_DATATYPE_FLOAT_32) {
        std::memcpy(g_qnn_vit.in_stage.data(), chw_rgb, n_in * sizeof(float));
    } else if (in_dt == QNN_DATATYPE_FLOAT_16) {
        auto* dst = reinterpret_cast<uint16_t*>(g_qnn_vit.in_stage.data());
        for (size_t i = 0; i < n_in; ++i) dst[i] = fp32_to_fp16(chw_rgb[i]);
    } else if (in_dt == QNN_DATATYPE_UFIXED_POINT_8) {
        const float inv_s = g_qnn_vit.in_scale != 0.0f ? (1.0f / g_qnn_vit.in_scale) : 1.0f;
        for (size_t i = 0; i < n_in; ++i) {
            const int q = static_cast<int>(std::round(chw_rgb[i] * inv_s)) - g_qnn_vit.in_offset;
            g_qnn_vit.in_stage[i] = static_cast<uint8_t>(std::clamp(q, 0, 255));
        }
    } else {
        const float inv_s = g_qnn_vit.in_scale != 0.0f ? (1.0f / g_qnn_vit.in_scale) : 1.0f;
        auto* dst = reinterpret_cast<int8_t*>(g_qnn_vit.in_stage.data());
        for (size_t i = 0; i < n_in; ++i) {
            const int q = static_cast<int>(std::round(chw_rgb[i] * inv_s)) - g_qnn_vit.in_offset;
            dst[i] = static_cast<int8_t>(std::clamp(q, -128, 127));
        }
    }

    Qnn_Tensor_t in_t  = g_qnn_vit.in_tensor;
    Qnn_Tensor_t out_t = g_qnn_vit.out_tensor;
    in_t.v1.memType = QNN_TENSORMEMTYPE_RAW;
    in_t.v1.clientBuf.data = g_qnn_vit.in_stage.data();
    in_t.v1.clientBuf.dataSize = static_cast<uint32_t>(g_qnn_vit.in_stage.size());
    out_t.v1.memType = QNN_TENSORMEMTYPE_RAW;
    out_t.v1.clientBuf.data = g_qnn_vit.out_stage.data();
    out_t.v1.clientBuf.dataSize = static_cast<uint32_t>(g_qnn_vit.out_stage.size());

    if (g_qnn_vit.has_power_cfg && g_qnn_vit.perf_infra.setPowerConfig) {
        QnnHtpPerfInfrastructure_PowerConfig_t pcfg {};
        pcfg.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_V3;
        pcfg.dcvsV3Config.contextId = g_qnn_vit.power_cfg_id;
        pcfg.dcvsV3Config.setDcvsEnable = 1;
        pcfg.dcvsV3Config.dcvsEnable = 0;
        pcfg.dcvsV3Config.powerMode = QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_BURST;
        const QnnHtpPerfInfrastructure_PowerConfig_t* cfgs[] = { &pcfg, nullptr };
        g_qnn_vit.perf_infra.setPowerConfig(g_qnn_vit.power_cfg_id, cfgs);
    }

    const Qnn_ErrorHandle_t err = g_qnn_vit.api.graphExecute(g_qnn_vit.graph, &in_t, 1, &out_t, 1, nullptr, nullptr);

    if (g_qnn_vit.has_power_cfg && g_qnn_vit.perf_infra.setPowerConfig) {
        QnnHtpPerfInfrastructure_PowerConfig_t pcfg {};
        pcfg.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_V3;
        pcfg.dcvsV3Config.contextId = g_qnn_vit.power_cfg_id;
        pcfg.dcvsV3Config.setDcvsEnable = 1;
        pcfg.dcvsV3Config.dcvsEnable = 1;
        pcfg.dcvsV3Config.powerMode = QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_POWER_SAVER_MODE;
        const QnnHtpPerfInfrastructure_PowerConfig_t* cfgs[] = { &pcfg, nullptr };
        g_qnn_vit.perf_infra.setPowerConfig(g_qnn_vit.power_cfg_id, cfgs);
    }
    if (err != QNN_SUCCESS) return -2;

    if (out_dt == QNN_DATATYPE_FLOAT_32) {
        std::memcpy(out_embeds, g_qnn_vit.out_stage.data(), n_out * sizeof(float));
    } else if (out_dt == QNN_DATATYPE_FLOAT_16) {
        const auto* src = reinterpret_cast<const uint16_t*>(g_qnn_vit.out_stage.data());
        for (size_t i = 0; i < n_out; ++i) out_embeds[i] = fp16_to_fp32(src[i]);
    } else if (out_dt == QNN_DATATYPE_UFIXED_POINT_8) {
        for (size_t i = 0; i < n_out; ++i) {
            out_embeds[i] = (static_cast<int>(g_qnn_vit.out_stage[i]) + g_qnn_vit.out_offset) * g_qnn_vit.out_scale;
        }
    } else {
        const auto* src = reinterpret_cast<const int8_t*>(g_qnn_vit.out_stage.data());
        for (size_t i = 0; i < n_out; ++i) {
            out_embeds[i] = (static_cast<int>(src[i]) + g_qnn_vit.out_offset) * g_qnn_vit.out_scale;
        }
    }
    return 0;
}

extern "C" QNN_PLUGIN_EXPORT void prt_qnn_plugin_shutdown(void) {
    std::lock_guard<std::mutex> lk(g_qnn_vit_mu);
    g_qnn_vit.teardown();
}

// ============================================================================
// 2. v2 Dynamic LLM Dense Linear & Sparse MoE Hexagon HTP Engine (`prt_qnn_llm_*`)
// ============================================================================

namespace {

constexpr uint32_t kMaxWeightSlots  = 64u;
constexpr uint32_t kMaxCachedGraphs = 64u;
constexpr uint32_t kMaxDequantK     = 32768u;
constexpr uint32_t kMaxMoEPairs     = 512u;
constexpr uint32_t kMaxMoEExperts   = 256u;
constexpr float    kW8A8UnitScale   = 1.0f / 127.0f;

// Universal GGUF row dequantizer into pre-allocated `dst[in_dim]` (0 heap allocations!)
bool dequant_gguf_row_to_f32(uint32_t ggml_type, const void* row_ptr, float* dst, uint32_t in_dim) noexcept {
    switch (static_cast<TensorType>(ggml_type)) {
        case TensorType::F32:
            std::memcpy(dst, row_ptr, static_cast<size_t>(in_dim) * sizeof(float));
            return true;
        case TensorType::F16: {
            const auto* s = static_cast<const uint16_t*>(row_ptr);
            for (uint32_t i = 0; i < in_dim; ++i) dst[i] = fp16_to_fp32(s[i]);
            return true;
        }
        case TensorType::BF16: {
            const auto* s = static_cast<const uint16_t*>(row_ptr);
            for (uint32_t i = 0; i < in_dim; ++i) dst[i] = bf16_to_fp32(s[i]);
            return true;
        }
        case TensorType::Q4_0:
            if ((in_dim % pocketrt::QK4_0) != 0u) return false;
            pocketrt::dequantize_row_q4_0(static_cast<const pocketrt::BlockQ4_0*>(row_ptr), dst, in_dim);
            return true;
        case TensorType::Q4_1:
            if ((in_dim % pocketrt::QK4_1) != 0u) return false;
            pocketrt::dequantize_row_q4_1(static_cast<const pocketrt::BlockQ4_1*>(row_ptr), dst, in_dim);
            return true;
        case TensorType::Q5_0:
            if ((in_dim % pocketrt::QK5_0) != 0u) return false;
            pocketrt::dequantize_row_q5_0(static_cast<const pocketrt::BlockQ5_0*>(row_ptr), dst, in_dim);
            return true;
        case TensorType::Q8_0:
            if ((in_dim % pocketrt::QK8_0) != 0u) return false;
            pocketrt::dequantize_row_q8_0(static_cast<const pocketrt::BlockQ8_0*>(row_ptr), dst, in_dim);
            return true;
        case TensorType::Q2_K:
            if ((in_dim % pocketrt::QK_K) != 0u) return false;
            pocketrt::dequantize_row_q2_K(static_cast<const pocketrt::BlockQ2_K*>(row_ptr), dst, in_dim);
            return true;
        case TensorType::Q3_K:
            if ((in_dim % pocketrt::QK_K) != 0u) return false;
            pocketrt::dequantize_row_q3_K(static_cast<const pocketrt::BlockQ3_K*>(row_ptr), dst, in_dim);
            return true;
        case TensorType::Q4_K:
            if ((in_dim % pocketrt::QK_K) != 0u) return false;
            pocketrt::dequantize_row_q4_K(static_cast<const pocketrt::BlockQ4_K*>(row_ptr), dst, in_dim);
            return true;
        case TensorType::Q5_K:
            if ((in_dim % pocketrt::QK_K) != 0u) return false;
            pocketrt::dequantize_row_q5_K(static_cast<const pocketrt::BlockQ5_K*>(row_ptr), dst, in_dim);
            return true;
        case TensorType::Q6_K:
            if ((in_dim % pocketrt::QK_K) != 0u) return false;
            pocketrt::dequantize_row_q6_K(static_cast<const pocketrt::BlockQ6_K*>(row_ptr), dst, in_dim);
            return true;
        case TensorType::IQ4_NL:
            if ((in_dim % pocketrt::QK4_0) != 0u) return false;
            pocketrt::dequantize_row_iq4_nl(static_cast<const pocketrt::BlockIQ4_NL*>(row_ptr), dst, in_dim);
            return true;
        case TensorType::IQ4_XS:
            if ((in_dim % pocketrt::QK_K) != 0u) return false;
            pocketrt::dequantize_row_iq4_xs(static_cast<const pocketrt::BlockIQ4_XS*>(row_ptr), dst, in_dim);
            return true;
        default:
            return false;
    }
}

inline float quantize_f32_row_to_s8(const float* __restrict src, int8_t* __restrict dst, uint32_t n) noexcept {
    float amax = 0.0f;
#if defined(__aarch64__) || defined(_M_ARM64)
    float32x4_t vmax = vdupq_n_f32(0.0f);
    uint32_t i = 0;
    for (; i + 15u < n; i += 16u) {
        vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(src + i)));
        vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(src + i + 4u)));
        vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(src + i + 8u)));
        vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(src + i + 12u)));
    }
    amax = vmaxvq_f32(vmax);
    for (; i < n; ++i) amax = std::max(amax, std::fabs(src[i]));
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const float32x4_t vinv = vdupq_n_f32(inv);
    uint32_t j = 0;
    for (; j + 15u < n; j += 16u) {
        const int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src + j),       vinv));
        const int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src + j + 4u),  vinv));
        const int32x4_t q2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src + j + 8u),  vinv));
        const int32x4_t q3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src + j + 12u), vinv));
        const int16x8_t s01 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
        const int16x8_t s23 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
        int8x16_t b = vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23));
        b = vmaxq_s8(b, vdupq_n_s8(-127));
        vst1q_s8(dst + j, b);
    }
    for (; j < n; ++j) {
        const int v = static_cast<int>(std::round(src[j] * inv));
        dst[j] = static_cast<int8_t>(std::clamp(v, -127, 127));
    }
#else
    for (uint32_t i = 0; i < n; ++i) amax = std::max(amax, std::fabs(src[i]));
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    for (uint32_t j = 0; j < n; ++j) {
        const int v = static_cast<int>(std::round(src[j] * inv));
        dst[j] = static_cast<int8_t>(std::clamp(v, -127, 127));
    }
#endif
    return amax;
}

inline void convert_f32_row_to_fp16(const float* __restrict src, uint16_t* __restrict dst, uint32_t n) noexcept {
#if defined(__aarch64__) || defined(_M_ARM64)
    uint32_t k = 0;
    for (; k + 7u < n; k += 8u) {
        const float16x4_t h0 = vcvt_f16_f32(vld1q_f32(src + k));
        const float16x4_t h1 = vcvt_f16_f32(vld1q_f32(src + k + 4u));
        vst1q_u16(dst + k, vreinterpretq_u16_f16(vcombine_f16(h0, h1)));
    }
    for (; k < n; ++k) dst[k] = fp32_to_fp16(src[k]);
#else
    for (uint32_t k = 0; k < n; ++k) dst[k] = fp32_to_fp16(src[k]);
#endif
}

// Register-resident direct GGUF `BlockQ4_0` / `BlockQ8_0` -> `rpcmem` `FP16` & `W8A8` unpackers
// Eliminates the `4 * in_dim` intermediate `dequant_row_` FP32 staging buffer on cold-expert LRU misses!
inline void unpack_q4_0_row_to_fp16(
    const pocketrt::BlockQ4_0* __restrict blks,
    uint16_t* __restrict dst,
    uint32_t in_dim
) noexcept {
    const uint32_t nb = in_dim / pocketrt::QK4_0;
#if defined(__aarch64__) || defined(_M_ARM64)
    const uint8x16_t v0f = vdupq_n_u8(0x0Fu);
    const int8x16_t  v8  = vdupq_n_s8(8);
    for (uint32_t b = 0; b < nb; ++b) {
        const float32x4_t vd = vdupq_n_f32(fp16_to_fp32(blks[b].d));
        const uint8x16_t raw = vld1q_u8(blks[b].qs);
        const int8x16_t  lo  = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, v0f)), v8);
        const int8x16_t  hi  = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), v8);

        const int16x8_t lo_a = vmovl_s8(vget_low_s8(lo));
        const int16x8_t lo_b = vmovl_s8(vget_high_s8(lo));
        const float16x4_t h0 = vcvt_f16_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo_a))),  vd));
        const float16x4_t h1 = vcvt_f16_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo_a))), vd));
        const float16x4_t h2 = vcvt_f16_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo_b))),  vd));
        const float16x4_t h3 = vcvt_f16_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo_b))), vd));
        vst1q_u16(dst + b * 32u,      vreinterpretq_u16_f16(vcombine_f16(h0, h1)));
        vst1q_u16(dst + b * 32u + 8u, vreinterpretq_u16_f16(vcombine_f16(h2, h3)));

        const int16x8_t hi_a = vmovl_s8(vget_low_s8(hi));
        const int16x8_t hi_b = vmovl_s8(vget_high_s8(hi));
        const float16x4_t h4 = vcvt_f16_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi_a))),  vd));
        const float16x4_t h5 = vcvt_f16_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi_a))), vd));
        const float16x4_t h6 = vcvt_f16_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi_b))),  vd));
        const float16x4_t h7 = vcvt_f16_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi_b))), vd));
        vst1q_u16(dst + b * 32u + 16u, vreinterpretq_u16_f16(vcombine_f16(h4, h5)));
        vst1q_u16(dst + b * 32u + 24u, vreinterpretq_u16_f16(vcombine_f16(h6, h7)));
    }
#else
    for (uint32_t b = 0; b < nb; ++b) {
        const float d = fp16_to_fp32(blks[b].d);
        uint16_t* out = dst + b * 32u;
        for (uint32_t j = 0; j < 16u; ++j) {
            const int x0 = (blks[b].qs[j] & 0x0Fu) - 8;
            const int x1 = (blks[b].qs[j] >> 4)    - 8;
            out[j]       = fp32_to_fp16(static_cast<float>(x0) * d);
            out[j + 16u] = fp32_to_fp16(static_cast<float>(x1) * d);
        }
    }
#endif
}

inline void unpack_q8_0_row_to_fp16(
    const pocketrt::BlockQ8_0* __restrict blks,
    uint16_t* __restrict dst,
    uint32_t in_dim
) noexcept {
    const uint32_t nb = in_dim / pocketrt::QK8_0;
#if defined(__aarch64__) || defined(_M_ARM64)
    for (uint32_t b = 0; b < nb; ++b) {
        const float32x4_t vd = vdupq_n_f32(fp16_to_fp32(blks[b].d));
        const int8x16_t q0 = vld1q_s8(blks[b].qs);
        const int8x16_t q1 = vld1q_s8(blks[b].qs + 16u);

        const int16x8_t a0 = vmovl_s8(vget_low_s8(q0));
        const int16x8_t a1 = vmovl_s8(vget_high_s8(q0));
        const float16x4_t h0 = vcvt_f16_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a0))),  vd));
        const float16x4_t h1 = vcvt_f16_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(a0))), vd));
        const float16x4_t h2 = vcvt_f16_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a1))),  vd));
        const float16x4_t h3 = vcvt_f16_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(a1))), vd));
        vst1q_u16(dst + b * 32u,      vreinterpretq_u16_f16(vcombine_f16(h0, h1)));
        vst1q_u16(dst + b * 32u + 8u, vreinterpretq_u16_f16(vcombine_f16(h2, h3)));

        const int16x8_t b0 = vmovl_s8(vget_low_s8(q1));
        const int16x8_t b1 = vmovl_s8(vget_high_s8(q1));
        const float16x4_t h4 = vcvt_f16_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(b0))),  vd));
        const float16x4_t h5 = vcvt_f16_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(b0))), vd));
        const float16x4_t h6 = vcvt_f16_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(b1))),  vd));
        const float16x4_t h7 = vcvt_f16_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(b1))), vd));
        vst1q_u16(dst + b * 32u + 16u, vreinterpretq_u16_f16(vcombine_f16(h4, h5)));
        vst1q_u16(dst + b * 32u + 24u, vreinterpretq_u16_f16(vcombine_f16(h6, h7)));
    }
#else
    for (uint32_t b = 0; b < nb; ++b) {
        const float d = fp16_to_fp32(blks[b].d);
        uint16_t* out = dst + b * 32u;
        for (uint32_t j = 0; j < 32u; ++j) out[j] = fp32_to_fp16(static_cast<float>(blks[b].qs[j]) * d);
    }
#endif
}

inline float unpack_q4_0_row_to_w8a8(
    const pocketrt::BlockQ4_0* __restrict blks,
    int8_t* __restrict dst,
    uint32_t in_dim
) noexcept {
    const uint32_t nb = in_dim / pocketrt::QK4_0;
    float amax = 0.0f;
#if defined(__aarch64__) || defined(_M_ARM64)
    const uint8x16_t v0f   = vdupq_n_u8(0x0Fu);
    const int8x16_t  v8    = vdupq_n_s8(8);
    const int8x16_t  vn127 = vdupq_n_s8(-127);
    for (uint32_t b = 0; b < nb; ++b) {
        const float ad = std::fabs(fp16_to_fp32(blks[b].d));
        if (ad == 0.0f) continue;
        const uint8x16_t raw = vld1q_u8(blks[b].qs);
        const int8x16_t  lo  = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, v0f)), v8);
        const int8x16_t  hi  = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), v8);
        const uint8_t qmax = vmaxvq_u8(vreinterpretq_u8_s8(vmaxq_s8(vabsq_s8(lo), vabsq_s8(hi))));
        amax = std::max(amax, ad * static_cast<float>(qmax));
    }
    if (amax == 0.0f) {
        std::memset(dst, 0, in_dim);
        return 0.0f;
    }
    const float32x4_t vinv = vdupq_n_f32(127.0f / amax);
    for (uint32_t b = 0; b < nb; ++b) {
        const float32x4_t vd = vdupq_n_f32(fp16_to_fp32(blks[b].d));
        const uint8x16_t raw = vld1q_u8(blks[b].qs);
        const int8x16_t  lo  = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, v0f)), v8);
        const int8x16_t  hi  = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), v8);

        const int16x8_t lo_a = vmovl_s8(vget_low_s8(lo));
        const int16x8_t lo_b = vmovl_s8(vget_high_s8(lo));
        const int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo_a))),  vd), vinv));
        const int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo_a))), vd), vinv));
        const int32x4_t q2 = vcvtnq_s32_f32(vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo_b))),  vd), vinv));
        const int32x4_t q3 = vcvtnq_s32_f32(vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo_b))), vd), vinv));
        const int8x16_t b_lo = vmaxq_s8(
            vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1))),
                        vqmovn_s16(vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3)))),
            vn127);
        vst1q_s8(dst + b * 32u, b_lo);

        const int16x8_t hi_a = vmovl_s8(vget_low_s8(hi));
        const int16x8_t hi_b = vmovl_s8(vget_high_s8(hi));
        const int32x4_t q4 = vcvtnq_s32_f32(vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi_a))),  vd), vinv));
        const int32x4_t q5 = vcvtnq_s32_f32(vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi_a))), vd), vinv));
        const int32x4_t q6 = vcvtnq_s32_f32(vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi_b))),  vd), vinv));
        const int32x4_t q7 = vcvtnq_s32_f32(vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi_b))), vd), vinv));
        const int8x16_t b_hi = vmaxq_s8(
            vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(q4), vqmovn_s32(q5))),
                        vqmovn_s16(vcombine_s16(vqmovn_s32(q6), vqmovn_s32(q7)))),
            vn127);
        vst1q_s8(dst + b * 32u + 16u, b_hi);
    }
#else
    for (uint32_t b = 0; b < nb; ++b) {
        const float ad = std::fabs(fp16_to_fp32(blks[b].d));
        int qmax = 0;
        for (uint32_t j = 0; j < 16u; ++j) {
            qmax = std::max(qmax, std::abs(static_cast<int>(blks[b].qs[j] & 0x0Fu) - 8));
            qmax = std::max(qmax, std::abs(static_cast<int>(blks[b].qs[j] >> 4) - 8));
        }
        amax = std::max(amax, ad * static_cast<float>(qmax));
    }
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        const float d = fp16_to_fp32(blks[b].d);
        int8_t* out = dst + b * 32u;
        for (uint32_t j = 0; j < 16u; ++j) {
            const float f0 = (static_cast<float>(static_cast<int>(blks[b].qs[j] & 0x0Fu) - 8) * d) * inv;
            const float f1 = (static_cast<float>(static_cast<int>(blks[b].qs[j] >> 4) - 8) * d) * inv;
            out[j]       = static_cast<int8_t>(std::clamp(static_cast<int>(std::round(f0)), -127, 127));
            out[j + 16u] = static_cast<int8_t>(std::clamp(static_cast<int>(std::round(f1)), -127, 127));
        }
    }
#endif
    return amax;
}

inline float unpack_q8_0_row_to_w8a8(
    const pocketrt::BlockQ8_0* __restrict blks,
    int8_t* __restrict dst,
    uint32_t in_dim
) noexcept {
    const uint32_t nb = in_dim / pocketrt::QK8_0;
    float amax = 0.0f;
#if defined(__aarch64__) || defined(_M_ARM64)
    const int8x16_t vn127 = vdupq_n_s8(-127);
    for (uint32_t b = 0; b < nb; ++b) {
        const float ad = std::fabs(fp16_to_fp32(blks[b].d));
        if (ad == 0.0f) continue;
        const int8x16_t a0 = vqabsq_s8(vld1q_s8(blks[b].qs));
        const int8x16_t a1 = vqabsq_s8(vld1q_s8(blks[b].qs + 16u));
        const uint8_t qmax = vmaxvq_u8(vreinterpretq_u8_s8(vmaxq_s8(a0, a1)));
        amax = std::max(amax, ad * static_cast<float>(qmax));
    }
    if (amax == 0.0f) {
        std::memset(dst, 0, in_dim);
        return 0.0f;
    }
    const float32x4_t vinv = vdupq_n_f32(127.0f / amax);
    for (uint32_t b = 0; b < nb; ++b) {
        const float32x4_t vd = vdupq_n_f32(fp16_to_fp32(blks[b].d));
        const int8x16_t r0 = vld1q_s8(blks[b].qs);
        const int8x16_t r1 = vld1q_s8(blks[b].qs + 16u);

        const int16x8_t a0 = vmovl_s8(vget_low_s8(r0));
        const int16x8_t a1 = vmovl_s8(vget_high_s8(r0));
        const int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a0))),  vd), vinv));
        const int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(a0))), vd), vinv));
        const int32x4_t q2 = vcvtnq_s32_f32(vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a1))),  vd), vinv));
        const int32x4_t q3 = vcvtnq_s32_f32(vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(a1))), vd), vinv));
        const int8x16_t b0 = vmaxq_s8(
            vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1))),
                        vqmovn_s16(vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3)))),
            vn127);
        vst1q_s8(dst + b * 32u, b0);

        const int16x8_t c0 = vmovl_s8(vget_low_s8(r1));
        const int16x8_t c1 = vmovl_s8(vget_high_s8(r1));
        const int32x4_t q4 = vcvtnq_s32_f32(vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(c0))),  vd), vinv));
        const int32x4_t q5 = vcvtnq_s32_f32(vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(c0))), vd), vinv));
        const int32x4_t q6 = vcvtnq_s32_f32(vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(c1))),  vd), vinv));
        const int32x4_t q7 = vcvtnq_s32_f32(vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(c1))), vd), vinv));
        const int8x16_t b1 = vmaxq_s8(
            vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(q4), vqmovn_s32(q5))),
                        vqmovn_s16(vcombine_s16(vqmovn_s32(q6), vqmovn_s32(q7)))),
            vn127);
        vst1q_s8(dst + b * 32u + 16u, b1);
    }
#else
    for (uint32_t b = 0; b < nb; ++b) {
        const float ad = std::fabs(fp16_to_fp32(blks[b].d));
        int qmax = 0;
        for (uint32_t j = 0; j < 32u; ++j) qmax = std::max(qmax, std::abs(static_cast<int>(blks[b].qs[j])));
        amax = std::max(amax, ad * static_cast<float>(qmax));
    }
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        const float d = fp16_to_fp32(blks[b].d);
        int8_t* out = dst + b * 32u;
        for (uint32_t j = 0; j < 32u; ++j) {
            const float f = (static_cast<float>(blks[b].qs[j]) * d) * inv;
            out[j] = static_cast<int8_t>(std::clamp(static_cast<int>(std::round(f)), -127, 127));
        }
    }
#endif
    return amax;
}

#if defined(__aarch64__) || defined(_M_ARM64)
inline void neon_store_u8x16_affine_fp16(
    uint8x16_t uq,
    float dl,
    float neg_ml,
    uint16_t* __restrict dst16
) noexcept {
    const float32x4_t vdl  = vdupq_n_f32(dl);
    const float32x4_t vnml = vdupq_n_f32(neg_ml);
    const uint16x8_t lo16  = vmovl_u8(vget_low_u8(uq));
    const uint16x8_t hi16  = vmovl_u8(vget_high_u8(uq));
    const float16x4_t h0 = vcvt_f16_f32(vfmaq_f32(vnml, vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16))),  vdl));
    const float16x4_t h1 = vcvt_f16_f32(vfmaq_f32(vnml, vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo16))), vdl));
    const float16x4_t h2 = vcvt_f16_f32(vfmaq_f32(vnml, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16))),  vdl));
    const float16x4_t h3 = vcvt_f16_f32(vfmaq_f32(vnml, vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi16))), vdl));
    vst1q_u16(dst16,      vreinterpretq_u16_f16(vcombine_f16(h0, h1)));
    vst1q_u16(dst16 + 8u, vreinterpretq_u16_f16(vcombine_f16(h2, h3)));
}

inline float neon_amax_u8x16_affine(uint8x16_t uq, float dl, float neg_ml) noexcept {
    const float v0 = std::fabs(dl * static_cast<float>(vminvq_u8(uq)) + neg_ml);
    const float v1 = std::fabs(dl * static_cast<float>(vmaxvq_u8(uq)) + neg_ml);
    return std::max(v0, v1);
}

inline void neon_store_u8x16_affine_s8(
    uint8x16_t uq,
    float dl,
    float neg_ml,
    float32x4_t vinv,
    int8_t* __restrict dst8
) noexcept {
    const float32x4_t vdl  = vdupq_n_f32(dl);
    const float32x4_t vnml = vdupq_n_f32(neg_ml);
    const uint16x8_t lo16  = vmovl_u8(vget_low_u8(uq));
    const uint16x8_t hi16  = vmovl_u8(vget_high_u8(uq));
    const int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(vfmaq_f32(vnml, vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16))),  vdl), vinv));
    const int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(vfmaq_f32(vnml, vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo16))), vdl), vinv));
    const int32x4_t q2 = vcvtnq_s32_f32(vmulq_f32(vfmaq_f32(vnml, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16))),  vdl), vinv));
    const int32x4_t q3 = vcvtnq_s32_f32(vmulq_f32(vfmaq_f32(vnml, vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi16))), vdl), vinv));
    const int8x16_t b = vmaxq_s8(
        vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1))),
                    vqmovn_s16(vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3)))),
        vdupq_n_s8(-127));
    vst1q_s8(dst8, b);
}
#endif

// Single-pass register-resident K-Quant (`Q4_K`, `Q6_K`, `Q2_K`, `Q3_K`) -> `rpcmem` `FP16` & `W8A8/W8A16` unpackers
inline void unpack_q4_k_row_to_fp16(
    const pocketrt::BlockQ4_K* __restrict blks,
    uint16_t* __restrict dst,
    uint32_t in_dim
) noexcept {
    const uint32_t nb = in_dim / pocketrt::QK_K;
#if defined(__aarch64__) || defined(_M_ARM64)
    const uint8x16_t v0f = vdupq_n_u8(0x0Fu);
    for (uint32_t b = 0; b < nb; ++b) {
        const float d    = fp16_to_fp32(blks[b].d);
        const float dmin = fp16_to_fp32(blks[b].dmin);
        const uint8_t* q = blks[b].qs;
        uint16_t* y      = dst + static_cast<size_t>(b) * pocketrt::QK_K;
        for (int grp = 0; grp < 4; ++grp) {
            uint8_t sc0, m0, sc1, m1;
            pocketrt::unpack_q4_k_scale_min(grp * 2 + 0, blks[b].scales, sc0, m0);
            pocketrt::unpack_q4_k_scale_min(grp * 2 + 1, blks[b].scales, sc1, m1);
            const float d1 = d * sc0, nm1 = -dmin * m0;
            const float d2 = d * sc1, nm2 = -dmin * m1;
            const uint8x16_t r0 = vld1q_u8(q + grp * 32 + 0);
            const uint8x16_t r1 = vld1q_u8(q + grp * 32 + 16);
            neon_store_u8x16_affine_fp16(vandq_u8(r0, v0f), d1, nm1, y + grp * 64 + 0);
            neon_store_u8x16_affine_fp16(vandq_u8(r1, v0f), d1, nm1, y + grp * 64 + 16);
            neon_store_u8x16_affine_fp16(vshrq_n_u8(r0, 4), d2, nm2, y + grp * 64 + 32);
            neon_store_u8x16_affine_fp16(vshrq_n_u8(r1, 4), d2, nm2, y + grp * 64 + 48);
        }
    }
#else
    for (uint32_t b = 0; b < nb; ++b) {
        float tmp[pocketrt::QK_K];
        pocketrt::dequantize_row_q4_K(blks + b, tmp, pocketrt::QK_K);
        convert_f32_row_to_fp16(tmp, dst + static_cast<size_t>(b) * pocketrt::QK_K, pocketrt::QK_K);
    }
#endif
}

inline float unpack_q4_k_row_to_w8a8(
    const pocketrt::BlockQ4_K* __restrict blks,
    int8_t* __restrict dst,
    uint32_t in_dim
) noexcept {
    const uint32_t nb = in_dim / pocketrt::QK_K;
    float amax = 0.0f;
#if defined(__aarch64__) || defined(_M_ARM64)
    const uint8x16_t v0f = vdupq_n_u8(0x0Fu);
    for (uint32_t b = 0; b < nb; ++b) {
        const float d    = fp16_to_fp32(blks[b].d);
        const float dmin = fp16_to_fp32(blks[b].dmin);
        const uint8_t* q = blks[b].qs;
        for (int grp = 0; grp < 4; ++grp) {
            uint8_t sc0, m0, sc1, m1;
            pocketrt::unpack_q4_k_scale_min(grp * 2 + 0, blks[b].scales, sc0, m0);
            pocketrt::unpack_q4_k_scale_min(grp * 2 + 1, blks[b].scales, sc1, m1);
            const float d1 = d * sc0, nm1 = -dmin * m0;
            const float d2 = d * sc1, nm2 = -dmin * m1;
            const uint8x16_t r0 = vld1q_u8(q + grp * 32 + 0);
            const uint8x16_t r1 = vld1q_u8(q + grp * 32 + 16);
            amax = std::max(amax, neon_amax_u8x16_affine(vandq_u8(r0, v0f), d1, nm1));
            amax = std::max(amax, neon_amax_u8x16_affine(vandq_u8(r1, v0f), d1, nm1));
            amax = std::max(amax, neon_amax_u8x16_affine(vshrq_n_u8(r0, 4), d2, nm2));
            amax = std::max(amax, neon_amax_u8x16_affine(vshrq_n_u8(r1, 4), d2, nm2));
        }
    }
    if (amax == 0.0f) { std::memset(dst, 0, in_dim); return 0.0f; }
    const float32x4_t vinv = vdupq_n_f32(127.0f / amax);
    for (uint32_t b = 0; b < nb; ++b) {
        const float d    = fp16_to_fp32(blks[b].d);
        const float dmin = fp16_to_fp32(blks[b].dmin);
        const uint8_t* q = blks[b].qs;
        int8_t* y        = dst + static_cast<size_t>(b) * pocketrt::QK_K;
        for (int grp = 0; grp < 4; ++grp) {
            uint8_t sc0, m0, sc1, m1;
            pocketrt::unpack_q4_k_scale_min(grp * 2 + 0, blks[b].scales, sc0, m0);
            pocketrt::unpack_q4_k_scale_min(grp * 2 + 1, blks[b].scales, sc1, m1);
            const float d1 = d * sc0, nm1 = -dmin * m0;
            const float d2 = d * sc1, nm2 = -dmin * m1;
            const uint8x16_t r0 = vld1q_u8(q + grp * 32 + 0);
            const uint8x16_t r1 = vld1q_u8(q + grp * 32 + 16);
            neon_store_u8x16_affine_s8(vandq_u8(r0, v0f), d1, nm1, vinv, y + grp * 64 + 0);
            neon_store_u8x16_affine_s8(vandq_u8(r1, v0f), d1, nm1, vinv, y + grp * 64 + 16);
            neon_store_u8x16_affine_s8(vshrq_n_u8(r0, 4), d2, nm2, vinv, y + grp * 64 + 32);
            neon_store_u8x16_affine_s8(vshrq_n_u8(r1, 4), d2, nm2, vinv, y + grp * 64 + 48);
        }
    }
#else
    for (uint32_t b = 0; b < nb; ++b) {
        float tmp[pocketrt::QK_K];
        pocketrt::dequantize_row_q4_K(blks + b, tmp, pocketrt::QK_K);
        for (uint32_t j = 0; j < pocketrt::QK_K; ++j) amax = std::max(amax, std::fabs(tmp[j]));
    }
    if (amax == 0.0f) { std::memset(dst, 0, in_dim); return 0.0f; }
    const float inv = 127.0f / amax;
    for (uint32_t b = 0; b < nb; ++b) {
        float tmp[pocketrt::QK_K];
        pocketrt::dequantize_row_q4_K(blks + b, tmp, pocketrt::QK_K);
        int8_t* y = dst + static_cast<size_t>(b) * pocketrt::QK_K;
        for (uint32_t j = 0; j < pocketrt::QK_K; ++j) {
            y[j] = static_cast<int8_t>(std::clamp(static_cast<int>(std::round(tmp[j] * inv)), -127, 127));
        }
    }
#endif
    return amax;
}

inline void unpack_q6_k_row_to_fp16(
    const pocketrt::BlockQ6_K* __restrict blks,
    uint16_t* __restrict dst,
    uint32_t in_dim
) noexcept {
    const uint32_t nb = in_dim / pocketrt::QK_K;
#if defined(__aarch64__) || defined(_M_ARM64)
    const uint8x16_t v0f = vdupq_n_u8(0x0Fu);
    const uint8x16_t v30 = vdupq_n_u8(0x30u);
    for (uint32_t b = 0; b < nb; ++b) {
        const float d = fp16_to_fp32(blks[b].d);
        for (int hf = 0; hf < 2; ++hf) {
            const uint8_t* ql = blks[b].ql + hf * 64;
            const uint8_t* qh = blks[b].qh + hf * 32;
            const int8_t*  sc = blks[b].scales + hf * 8;
            uint16_t* y = dst + static_cast<size_t>(b) * pocketrt::QK_K + hf * 128;

            const uint8x16_t ql0 = vld1q_u8(ql + 0),  ql1 = vld1q_u8(ql + 16);
            const uint8x16_t ql2 = vld1q_u8(ql + 32), ql3 = vld1q_u8(ql + 48);
            const uint8x16_t qh0 = vld1q_u8(qh + 0),  qh1 = vld1q_u8(qh + 16);

            const uint8x16_t u0 = vorrq_u8(vandq_u8(ql0, v0f), vandq_u8(vshlq_n_u8(qh0, 4), v30));
            const uint8x16_t u1 = vorrq_u8(vandq_u8(ql1, v0f), vandq_u8(vshlq_n_u8(qh1, 4), v30));
            const uint8x16_t u2 = vorrq_u8(vandq_u8(ql2, v0f), vandq_u8(vshlq_n_u8(qh0, 2), v30));
            const uint8x16_t u3 = vorrq_u8(vandq_u8(ql3, v0f), vandq_u8(vshlq_n_u8(qh1, 2), v30));
            const uint8x16_t u4 = vorrq_u8(vshrq_n_u8(ql0, 4), vandq_u8(qh0, v30));
            const uint8x16_t u5 = vorrq_u8(vshrq_n_u8(ql1, 4), vandq_u8(qh1, v30));
            const uint8x16_t u6 = vorrq_u8(vshrq_n_u8(ql2, 4), vandq_u8(vshrq_n_u8(qh0, 2), v30));
            const uint8x16_t u7 = vorrq_u8(vshrq_n_u8(ql3, 4), vandq_u8(vshrq_n_u8(qh1, 2), v30));

            const uint8x16_t us[8] = { u0, u1, u2, u3, u4, u5, u6, u7 };
            for (int k = 0; k < 8; ++k) {
                const float dl = d * static_cast<float>(sc[k]);
                neon_store_u8x16_affine_fp16(us[k], dl, -32.0f * dl, y + k * 16);
            }
        }
    }
#else
    for (uint32_t b = 0; b < nb; ++b) {
        float tmp[pocketrt::QK_K];
        pocketrt::dequantize_row_q6_K(blks + b, tmp, pocketrt::QK_K);
        convert_f32_row_to_fp16(tmp, dst + static_cast<size_t>(b) * pocketrt::QK_K, pocketrt::QK_K);
    }
#endif
}

inline float unpack_q6_k_row_to_w8a8(
    const pocketrt::BlockQ6_K* __restrict blks,
    int8_t* __restrict dst,
    uint32_t in_dim
) noexcept {
    const uint32_t nb = in_dim / pocketrt::QK_K;
    float amax = 0.0f;
#if defined(__aarch64__) || defined(_M_ARM64)
    const uint8x16_t v0f = vdupq_n_u8(0x0Fu);
    const uint8x16_t v30 = vdupq_n_u8(0x30u);
    for (uint32_t b = 0; b < nb; ++b) {
        const float d = fp16_to_fp32(blks[b].d);
        for (int hf = 0; hf < 2; ++hf) {
            const uint8_t* ql = blks[b].ql + hf * 64;
            const uint8_t* qh = blks[b].qh + hf * 32;
            const int8_t*  sc = blks[b].scales + hf * 8;
            const uint8x16_t ql0 = vld1q_u8(ql + 0),  ql1 = vld1q_u8(ql + 16);
            const uint8x16_t ql2 = vld1q_u8(ql + 32), ql3 = vld1q_u8(ql + 48);
            const uint8x16_t qh0 = vld1q_u8(qh + 0),  qh1 = vld1q_u8(qh + 16);
            const uint8x16_t us[8] = {
                vorrq_u8(vandq_u8(ql0, v0f), vandq_u8(vshlq_n_u8(qh0, 4), v30)),
                vorrq_u8(vandq_u8(ql1, v0f), vandq_u8(vshlq_n_u8(qh1, 4), v30)),
                vorrq_u8(vandq_u8(ql2, v0f), vandq_u8(vshlq_n_u8(qh0, 2), v30)),
                vorrq_u8(vandq_u8(ql3, v0f), vandq_u8(vshlq_n_u8(qh1, 2), v30)),
                vorrq_u8(vshrq_n_u8(ql0, 4), vandq_u8(qh0, v30)),
                vorrq_u8(vshrq_n_u8(ql1, 4), vandq_u8(qh1, v30)),
                vorrq_u8(vshrq_n_u8(ql2, 4), vandq_u8(vshrq_n_u8(qh0, 2), v30)),
                vorrq_u8(vshrq_n_u8(ql3, 4), vandq_u8(vshrq_n_u8(qh1, 2), v30))
            };
            for (int k = 0; k < 8; ++k) {
                const float dl = d * static_cast<float>(sc[k]);
                amax = std::max(amax, neon_amax_u8x16_affine(us[k], dl, -32.0f * dl));
            }
        }
    }
    if (amax == 0.0f) { std::memset(dst, 0, in_dim); return 0.0f; }
    const float32x4_t vinv = vdupq_n_f32(127.0f / amax);
    for (uint32_t b = 0; b < nb; ++b) {
        const float d = fp16_to_fp32(blks[b].d);
        for (int hf = 0; hf < 2; ++hf) {
            const uint8_t* ql = blks[b].ql + hf * 64;
            const uint8_t* qh = blks[b].qh + hf * 32;
            const int8_t*  sc = blks[b].scales + hf * 8;
            int8_t* y = dst + static_cast<size_t>(b) * pocketrt::QK_K + hf * 128;
            const uint8x16_t ql0 = vld1q_u8(ql + 0),  ql1 = vld1q_u8(ql + 16);
            const uint8x16_t ql2 = vld1q_u8(ql + 32), ql3 = vld1q_u8(ql + 48);
            const uint8x16_t qh0 = vld1q_u8(qh + 0),  qh1 = vld1q_u8(qh + 16);
            const uint8x16_t us[8] = {
                vorrq_u8(vandq_u8(ql0, v0f), vandq_u8(vshlq_n_u8(qh0, 4), v30)),
                vorrq_u8(vandq_u8(ql1, v0f), vandq_u8(vshlq_n_u8(qh1, 4), v30)),
                vorrq_u8(vandq_u8(ql2, v0f), vandq_u8(vshlq_n_u8(qh0, 2), v30)),
                vorrq_u8(vandq_u8(ql3, v0f), vandq_u8(vshlq_n_u8(qh1, 2), v30)),
                vorrq_u8(vshrq_n_u8(ql0, 4), vandq_u8(qh0, v30)),
                vorrq_u8(vshrq_n_u8(ql1, 4), vandq_u8(qh1, v30)),
                vorrq_u8(vshrq_n_u8(ql2, 4), vandq_u8(vshrq_n_u8(qh0, 2), v30)),
                vorrq_u8(vshrq_n_u8(ql3, 4), vandq_u8(vshrq_n_u8(qh1, 2), v30))
            };
            for (int k = 0; k < 8; ++k) {
                const float dl = d * static_cast<float>(sc[k]);
                neon_store_u8x16_affine_s8(us[k], dl, -32.0f * dl, vinv, y + k * 16);
            }
        }
    }
#else
    for (uint32_t b = 0; b < nb; ++b) {
        float tmp[pocketrt::QK_K];
        pocketrt::dequantize_row_q6_K(blks + b, tmp, pocketrt::QK_K);
        for (uint32_t j = 0; j < pocketrt::QK_K; ++j) amax = std::max(amax, std::fabs(tmp[j]));
    }
    if (amax == 0.0f) { std::memset(dst, 0, in_dim); return 0.0f; }
    const float inv = 127.0f / amax;
    for (uint32_t b = 0; b < nb; ++b) {
        float tmp[pocketrt::QK_K];
        pocketrt::dequantize_row_q6_K(blks + b, tmp, pocketrt::QK_K);
        int8_t* y = dst + static_cast<size_t>(b) * pocketrt::QK_K;
        for (uint32_t j = 0; j < pocketrt::QK_K; ++j) {
            y[j] = static_cast<int8_t>(std::clamp(static_cast<int>(std::round(tmp[j] * inv)), -127, 127));
        }
    }
#endif
    return amax;
}

inline void unpack_q2_k_row_to_fp16(
    const pocketrt::BlockQ2_K* __restrict blks,
    uint16_t* __restrict dst,
    uint32_t in_dim
) noexcept {
    const uint32_t nb = in_dim / pocketrt::QK_K;
#if defined(__aarch64__) || defined(_M_ARM64)
    const uint8x16_t v03 = vdupq_n_u8(0x03u);
    for (uint32_t b = 0; b < nb; ++b) {
        const float d    = fp16_to_fp32(blks[b].d);
        const float dmin = fp16_to_fp32(blks[b].dmin);
        uint16_t* y      = dst + static_cast<size_t>(b) * pocketrt::QK_K;
        for (int hf = 0; hf < 2; ++hf) {
            const uint8x16_t q0 = vld1q_u8(blks[b].qs + hf * 32 + 0);
            const uint8x16_t q1 = vld1q_u8(blks[b].qs + hf * 32 + 16);
            const uint8x16_t u[8] = {
                vandq_u8(q0, v03), vandq_u8(q1, v03),
                vandq_u8(vshrq_n_u8(q0, 2), v03), vandq_u8(vshrq_n_u8(q1, 2), v03),
                vandq_u8(vshrq_n_u8(q0, 4), v03), vandq_u8(vshrq_n_u8(q1, 4), v03),
                vshrq_n_u8(q0, 6),                vshrq_n_u8(q1, 6)
            };
            for (int k = 0; k < 8; ++k) {
                const uint8_t sc = blks[b].scales[hf * 8 + k];
                neon_store_u8x16_affine_fp16(u[k], d * static_cast<float>(sc & 0x0Fu),
                                             -dmin * static_cast<float>(sc >> 4), y + hf * 128 + k * 16);
            }
        }
    }
#else
    for (uint32_t b = 0; b < nb; ++b) {
        float tmp[pocketrt::QK_K];
        pocketrt::dequantize_row_q2_K(blks + b, tmp, pocketrt::QK_K);
        convert_f32_row_to_fp16(tmp, dst + static_cast<size_t>(b) * pocketrt::QK_K, pocketrt::QK_K);
    }
#endif
}

inline float unpack_q2_k_row_to_w8a8(
    const pocketrt::BlockQ2_K* __restrict blks,
    int8_t* __restrict dst,
    uint32_t in_dim
) noexcept {
    const uint32_t nb = in_dim / pocketrt::QK_K;
    float amax = 0.0f;
#if defined(__aarch64__) || defined(_M_ARM64)
    const uint8x16_t v03 = vdupq_n_u8(0x03u);
    for (uint32_t b = 0; b < nb; ++b) {
        const float d    = fp16_to_fp32(blks[b].d);
        const float dmin = fp16_to_fp32(blks[b].dmin);
        for (int hf = 0; hf < 2; ++hf) {
            const uint8x16_t q0 = vld1q_u8(blks[b].qs + hf * 32 + 0);
            const uint8x16_t q1 = vld1q_u8(blks[b].qs + hf * 32 + 16);
            const uint8x16_t u[8] = {
                vandq_u8(q0, v03), vandq_u8(q1, v03),
                vandq_u8(vshrq_n_u8(q0, 2), v03), vandq_u8(vshrq_n_u8(q1, 2), v03),
                vandq_u8(vshrq_n_u8(q0, 4), v03), vandq_u8(vshrq_n_u8(q1, 4), v03),
                vshrq_n_u8(q0, 6),                vshrq_n_u8(q1, 6)
            };
            for (int k = 0; k < 8; ++k) {
                const uint8_t sc = blks[b].scales[hf * 8 + k];
                amax = std::max(amax, neon_amax_u8x16_affine(u[k], d * static_cast<float>(sc & 0x0Fu),
                                                             -dmin * static_cast<float>(sc >> 4)));
            }
        }
    }
    if (amax == 0.0f) { std::memset(dst, 0, in_dim); return 0.0f; }
    const float32x4_t vinv = vdupq_n_f32(127.0f / amax);
    for (uint32_t b = 0; b < nb; ++b) {
        const float d    = fp16_to_fp32(blks[b].d);
        const float dmin = fp16_to_fp32(blks[b].dmin);
        int8_t* y        = dst + static_cast<size_t>(b) * pocketrt::QK_K;
        for (int hf = 0; hf < 2; ++hf) {
            const uint8x16_t q0 = vld1q_u8(blks[b].qs + hf * 32 + 0);
            const uint8x16_t q1 = vld1q_u8(blks[b].qs + hf * 32 + 16);
            const uint8x16_t u[8] = {
                vandq_u8(q0, v03), vandq_u8(q1, v03),
                vandq_u8(vshrq_n_u8(q0, 2), v03), vandq_u8(vshrq_n_u8(q1, 2), v03),
                vandq_u8(vshrq_n_u8(q0, 4), v03), vandq_u8(vshrq_n_u8(q1, 4), v03),
                vshrq_n_u8(q0, 6),                vshrq_n_u8(q1, 6)
            };
            for (int k = 0; k < 8; ++k) {
                const uint8_t sc = blks[b].scales[hf * 8 + k];
                neon_store_u8x16_affine_s8(u[k], d * static_cast<float>(sc & 0x0Fu),
                                           -dmin * static_cast<float>(sc >> 4), vinv, y + hf * 128 + k * 16);
            }
        }
    }
#else
    for (uint32_t b = 0; b < nb; ++b) {
        float tmp[pocketrt::QK_K];
        pocketrt::dequantize_row_q2_K(blks + b, tmp, pocketrt::QK_K);
        for (uint32_t j = 0; j < pocketrt::QK_K; ++j) amax = std::max(amax, std::fabs(tmp[j]));
    }
    if (amax == 0.0f) { std::memset(dst, 0, in_dim); return 0.0f; }
    const float inv = 127.0f / amax;
    for (uint32_t b = 0; b < nb; ++b) {
        float tmp[pocketrt::QK_K];
        pocketrt::dequantize_row_q2_K(blks + b, tmp, pocketrt::QK_K);
        int8_t* y = dst + static_cast<size_t>(b) * pocketrt::QK_K;
        for (uint32_t j = 0; j < pocketrt::QK_K; ++j) {
            y[j] = static_cast<int8_t>(std::clamp(static_cast<int>(std::round(tmp[j] * inv)), -127, 127));
        }
    }
#endif
    return amax;
}

inline void unpack_q3_k_row_to_fp16(
    const pocketrt::BlockQ3_K* __restrict blks,
    uint16_t* __restrict dst,
    uint32_t in_dim
) noexcept {
    const uint32_t nb = in_dim / pocketrt::QK_K;
#if defined(__aarch64__) || defined(_M_ARM64)
    const uint8x16_t v03 = vdupq_n_u8(0x03u);
    const uint8x16_t v04 = vdupq_n_u8(0x04u);
    for (uint32_t b = 0; b < nb; ++b) {
        const float d = fp16_to_fp32(blks[b].d);
        int8_t sc[16];
        pocketrt::unpack_q3_k_scales(blks[b].scales, sc);
        const uint8x16_t hm0 = vld1q_u8(blks[b].hmask + 0);
        const uint8x16_t hm1 = vld1q_u8(blks[b].hmask + 16);
        uint16_t* y = dst + static_cast<size_t>(b) * pocketrt::QK_K;
        for (int hf = 0; hf < 2; ++hf) {
            const uint8x16_t q0 = vld1q_u8(blks[b].qs + hf * 32 + 0);
            const uint8x16_t q1 = vld1q_u8(blks[b].qs + hf * 32 + 16);
            const uint8x16_t lo[8] = {
                vandq_u8(q0, v03), vandq_u8(q1, v03),
                vandq_u8(vshrq_n_u8(q0, 2), v03), vandq_u8(vshrq_n_u8(q1, 2), v03),
                vandq_u8(vshrq_n_u8(q0, 4), v03), vandq_u8(vshrq_n_u8(q1, 4), v03),
                vshrq_n_u8(q0, 6),                vshrq_n_u8(q1, 6)
            };
            for (int k = 0; k < 8; ++k) {
                const uint8x16_t vm = vdupq_n_u8(static_cast<uint8_t>(1u << (hf * 4 + (k >> 1))));
                const uint8x16_t hbit = vandq_u8(vtstq_u8((k & 1) ? hm1 : hm0, vm), v04);
                const float dl = d * static_cast<float>(sc[hf * 8 + k]);
                neon_store_u8x16_affine_fp16(vorrq_u8(lo[k], hbit), dl, -4.0f * dl, y + hf * 128 + k * 16);
            }
        }
    }
#else
    for (uint32_t b = 0; b < nb; ++b) {
        float tmp[pocketrt::QK_K];
        pocketrt::dequantize_row_q3_K(blks + b, tmp, pocketrt::QK_K);
        convert_f32_row_to_fp16(tmp, dst + static_cast<size_t>(b) * pocketrt::QK_K, pocketrt::QK_K);
    }
#endif
}

inline float unpack_q3_k_row_to_w8a8(
    const pocketrt::BlockQ3_K* __restrict blks,
    int8_t* __restrict dst,
    uint32_t in_dim
) noexcept {
    const uint32_t nb = in_dim / pocketrt::QK_K;
    float amax = 0.0f;
#if defined(__aarch64__) || defined(_M_ARM64)
    const uint8x16_t v03 = vdupq_n_u8(0x03u);
    const uint8x16_t v04 = vdupq_n_u8(0x04u);
    for (uint32_t b = 0; b < nb; ++b) {
        const float d = fp16_to_fp32(blks[b].d);
        int8_t sc[16];
        pocketrt::unpack_q3_k_scales(blks[b].scales, sc);
        const uint8x16_t hm0 = vld1q_u8(blks[b].hmask + 0);
        const uint8x16_t hm1 = vld1q_u8(blks[b].hmask + 16);
        for (int hf = 0; hf < 2; ++hf) {
            const uint8x16_t q0 = vld1q_u8(blks[b].qs + hf * 32 + 0);
            const uint8x16_t q1 = vld1q_u8(blks[b].qs + hf * 32 + 16);
            const uint8x16_t lo[8] = {
                vandq_u8(q0, v03), vandq_u8(q1, v03),
                vandq_u8(vshrq_n_u8(q0, 2), v03), vandq_u8(vshrq_n_u8(q1, 2), v03),
                vandq_u8(vshrq_n_u8(q0, 4), v03), vandq_u8(vshrq_n_u8(q1, 4), v03),
                vshrq_n_u8(q0, 6),                vshrq_n_u8(q1, 6)
            };
            for (int k = 0; k < 8; ++k) {
                const uint8x16_t vm = vdupq_n_u8(static_cast<uint8_t>(1u << (hf * 4 + (k >> 1))));
                const uint8x16_t hbit = vandq_u8(vtstq_u8((k & 1) ? hm1 : hm0, vm), v04);
                const float dl = d * static_cast<float>(sc[hf * 8 + k]);
                amax = std::max(amax, neon_amax_u8x16_affine(vorrq_u8(lo[k], hbit), dl, -4.0f * dl));
            }
        }
    }
    if (amax == 0.0f) { std::memset(dst, 0, in_dim); return 0.0f; }
    const float32x4_t vinv = vdupq_n_f32(127.0f / amax);
    for (uint32_t b = 0; b < nb; ++b) {
        const float d = fp16_to_fp32(blks[b].d);
        int8_t sc[16];
        pocketrt::unpack_q3_k_scales(blks[b].scales, sc);
        const uint8x16_t hm0 = vld1q_u8(blks[b].hmask + 0);
        const uint8x16_t hm1 = vld1q_u8(blks[b].hmask + 16);
        int8_t* y = dst + static_cast<size_t>(b) * pocketrt::QK_K;
        for (int hf = 0; hf < 2; ++hf) {
            const uint8x16_t q0 = vld1q_u8(blks[b].qs + hf * 32 + 0);
            const uint8x16_t q1 = vld1q_u8(blks[b].qs + hf * 32 + 16);
            const uint8x16_t lo[8] = {
                vandq_u8(q0, v03), vandq_u8(q1, v03),
                vandq_u8(vshrq_n_u8(q0, 2), v03), vandq_u8(vshrq_n_u8(q1, 2), v03),
                vandq_u8(vshrq_n_u8(q0, 4), v03), vandq_u8(vshrq_n_u8(q1, 4), v03),
                vshrq_n_u8(q0, 6),                vshrq_n_u8(q1, 6)
            };
            for (int k = 0; k < 8; ++k) {
                const uint8x16_t vm = vdupq_n_u8(static_cast<uint8_t>(1u << (hf * 4 + (k >> 1))));
                const uint8x16_t hbit = vandq_u8(vtstq_u8((k & 1) ? hm1 : hm0, vm), v04);
                const float dl = d * static_cast<float>(sc[hf * 8 + k]);
                neon_store_u8x16_affine_s8(vorrq_u8(lo[k], hbit), dl, -4.0f * dl, vinv, y + hf * 128 + k * 16);
            }
        }
    }
#else
    for (uint32_t b = 0; b < nb; ++b) {
        float tmp[pocketrt::QK_K];
        pocketrt::dequantize_row_q3_K(blks + b, tmp, pocketrt::QK_K);
        for (uint32_t j = 0; j < pocketrt::QK_K; ++j) amax = std::max(amax, std::fabs(tmp[j]));
    }
    if (amax == 0.0f) { std::memset(dst, 0, in_dim); return 0.0f; }
    const float inv = 127.0f / amax;
    for (uint32_t b = 0; b < nb; ++b) {
        float tmp[pocketrt::QK_K];
        pocketrt::dequantize_row_q3_K(blks + b, tmp, pocketrt::QK_K);
        int8_t* y = dst + static_cast<size_t>(b) * pocketrt::QK_K;
        for (uint32_t j = 0; j < pocketrt::QK_K; ++j) {
            y[j] = static_cast<int8_t>(std::clamp(static_cast<int>(std::round(tmp[j] * inv)), -127, 127));
        }
    }
#endif
    return amax;
}

struct RpcDmaBuffer {
    void*    ptr        = nullptr;
    size_t   bytes      = 0;
    int      fd         = -1;
    bool     via_rpcmem = false;

    Qnn_MemHandle_t mem_handle = nullptr;
    uint32_t        reg_d0     = 0;
    uint32_t        reg_d1     = 0;
    Qnn_DataType_t  reg_dtype  = QNN_DATATYPE_UNDEFINED;
};

struct WeightLruSlot {
    RpcDmaBuffer dma {};
    const void*  key_ptr    = nullptr;
    uint32_t     key_n      = 0;
    uint32_t     key_k      = 0;
    uint32_t     key_type   = 0;
    bool         key_fp16   = false;
    uint64_t     last_touch = 0;
    float*       row_amax   = nullptr; // points into pre-allocated `row_amax_slab_`
};

enum class HtpExecMode : uint8_t {
    W8A8  = 0, // SFIXED_POINT_8 X & W -> FLOAT_16 Y (v68/v73 HMX_I8ONLY & v75+ fallback)
    FP16  = 1, // FLOAT_16 X & W       -> FLOAT_16 Y (v75/v79/v81 native FP16 HMX)
    W8A16 = 2  // FLOAT_16 X + SFIXED_POINT_8 W -> on-DSP qti.aisw::Dequantize -> FLOAT_16 HMX (2x rpcmem density!)
};

struct CachedMatMulGraph {
    bool              used     = false;
    uint32_t          m_bucket = 0;
    uint32_t          n_dim    = 0;
    uint32_t          k_dim    = 0;
    HtpExecMode       mode     = HtpExecMode::W8A8;
    Qnn_GraphHandle_t graph    = nullptr;
    uint32_t          dims_x[2] = {0, 0};
    uint32_t          dims_w[2] = {0, 0};
    uint32_t          dims_y[2] = {0, 0};
    char              g_name[56]  = {0};
    char              x_name[32]  = {0};
    char              w_name[32]  = {0};
    char              wd_name[32] = {0};
    char              y_name[32]  = {0};
    Qnn_Tensor_t      t_x {};
    Qnn_Tensor_t      t_w {};
    Qnn_Tensor_t      t_w_deq {};
    Qnn_Tensor_t      t_y {};
};

constexpr uint32_t kMaxCachedPairGraphs = 32u;

struct CachedPairMatMulGraph {
    bool              used     = false;
    uint32_t          m_bucket = 0;
    uint32_t          na_dim   = 0;
    uint32_t          nb_dim   = 0;
    uint32_t          k_dim    = 0;
    HtpExecMode       mode     = HtpExecMode::W8A8;
    Qnn_GraphHandle_t graph    = nullptr;
    uint32_t          dims_x[2]  = {0, 0};
    uint32_t          dims_wa[2] = {0, 0};
    uint32_t          dims_wb[2] = {0, 0};
    uint32_t          dims_ya[2] = {0, 0};
    uint32_t          dims_yb[2] = {0, 0};
    char              g_name[64]   = {0};
    char              x_name[32]   = {0};
    char              wa_name[32]  = {0};
    char              wb_name[32]  = {0};
    char              wad_name[32] = {0};
    char              wbd_name[32] = {0};
    char              ya_name[32]  = {0};
    char              yb_name[32]  = {0};
    Qnn_Tensor_t      t_x {};
    Qnn_Tensor_t      t_wa {};
    Qnn_Tensor_t      t_wb {};
    Qnn_Tensor_t      t_wa_deq {};
    Qnn_Tensor_t      t_wb_deq {};
    Qnn_Tensor_t      t_ya {};
    Qnn_Tensor_t      t_yb {};
};

class QnnHtpLlmOperatorEngine {
public:
    int init(const char* cfg_path, uint64_t max_fastrpc_bytes, prt_qnn_llm_caps_t* out_caps) noexcept {
        shutdown();
        if (!out_caps) return -1;
        if (!api_.load_htp(false) || !api_.contextCreate || !api_.graphCreate ||
            !api_.graphAddNode || !api_.graphFinalize || !api_.graphExecute ||
            (!api_.tensorCreateGraphTensor && !api_.tensorCreateContextTensor)) {
            shutdown();
            return -2;
        }
        if (api_.backendCreate(nullptr, nullptr, &backend_) != QNN_SUCCESS) {
            shutdown();
            return -3;
        }
        if (api_.deviceCreate) {
            api_.deviceCreate(nullptr, nullptr, &device_);
        }
        if (api_.contextCreate(backend_, device_, nullptr, &context_) != QNN_SUCCESS) {
            shutdown();
            return -4;
        }

        // Optional DCVS v3 power voting infrastructure
        if (api_.deviceGetInfrastructure) {
            QnnDevice_Infrastructure_t dev_infra = nullptr;
            if (api_.deviceGetInfrastructure(&dev_infra) == QNN_SUCCESS && dev_infra) {
                auto* htp_infra = reinterpret_cast<QnnHtpDevice_Infrastructure_t*>(dev_infra);
                if (htp_infra->infraType == QNN_HTP_DEVICE_INFRASTRUCTURE_TYPE_PERF) {
                    perf_infra_ = htp_infra->perfInfra;
                    if (perf_infra_.createPowerConfigId &&
                        perf_infra_.createPowerConfigId(0, 0, &power_cfg_id_) == QNN_SUCCESS) {
                        has_power_cfg_ = true;
                        vote_power_mode(QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_BURST, 0u);
                    }
                }
            }
        }

        htp_arch_ = detect_snapdragon_htp_arch(cfg_path);
        const bool allow_fp16 = (htp_arch_ >= PRT_QNN_HTP_V75);
        route_flags_ = PRT_QNN_ROUTE_HMX_INT8_W8A8 | (allow_fp16 ? PRT_QNN_ROUTE_HMX_FP16 : 0u);
        // On Hexagon v75/v79/v81, native FP16 HMX (`F16 x F16 -> F16`) runs >500x faster than mixed-dtype
        // fallback and avoids per-row int8 quantization noise; honor explicit `POCKETRT_QNN_PREFER_FP16=0/1`.
        prefer_fp16_ = allow_fp16;
        if (const char* pref = std::getenv("POCKETRT_QNN_PREFER_FP16")) {
            prefer_fp16_ = allow_fp16 && (pref[0] == '1');
        }
        w8a16_mode_ = false;
        if (allow_fp16) {
            if (const char* w816 = std::getenv("POCKETRT_QNN_W8A16")) {
                w8a16_mode_ = (w816[0] == '1');
            }
        }

        uint32_t mask =
            (1u << uint32_t(TensorType::Q4_0))   |
            (1u << uint32_t(TensorType::Q4_1))   |
            (1u << uint32_t(TensorType::Q5_0))   |
            (1u << uint32_t(TensorType::Q8_0))   |
            (1u << uint32_t(TensorType::Q2_K))   |
            (1u << uint32_t(TensorType::Q3_K))   |
            (1u << uint32_t(TensorType::Q4_K))   |
            (1u << uint32_t(TensorType::IQ4_NL)) |
            (1u << uint32_t(TensorType::IQ4_XS));
        if (allow_fp16) {
            mask |= (1u << uint32_t(TensorType::F16))  |
                    (1u << uint32_t(TensorType::BF16)) |
                    (1u << uint32_t(TensorType::F32))  |
                    (1u << uint32_t(TensorType::Q5_K)) |
                    (1u << uint32_t(TensorType::Q6_K));
        }

        window_cap_bytes_ = (max_fastrpc_bytes > 0) ? max_fastrpc_bytes : (900ULL * 1024ULL * 1024ULL);
        if (!allocate_dma_pools(window_cap_bytes_)) {
            shutdown();
            return -5;
        }

        out_caps->abi_version              = PRT_QNN_LLM_ABI_VERSION;
        out_caps->htp_arch                 = htp_arch_;
        out_caps->route_flags              = route_flags_;
        out_caps->supported_ggml_type_mask = mask;
        out_caps->min_offload_out_dim      = 64u;
        initialized_ = true;
        return 0;
    }

    int register_weights(const void* mmap_base, size_t mmap_bytes, uint32_t map_mode, uint64_t max_window_bytes) noexcept {
        if (!initialized_) return -1;
        (void)mmap_base;
        (void)mmap_bytes;
        (void)map_mode;
        if (max_window_bytes > 0 && max_window_bytes < window_cap_bytes_) {
            if (!allocate_dma_pools(max_window_bytes)) return -2;
        }
        return 0;
    }

    HtpExecMode select_exec_mode(TensorType tt) const noexcept {
        if ((route_flags_ & PRT_QNN_ROUTE_HMX_FP16) == 0u) return HtpExecMode::W8A8;
        const bool is_float_w = (tt == TensorType::F16 || tt == TensorType::BF16 || tt == TensorType::F32);
        if (is_float_w) return HtpExecMode::FP16;
        if (w8a16_mode_) return HtpExecMode::W8A16;
        return prefer_fp16_ ? HtpExecMode::FP16 : HtpExecMode::W8A8;
    }

    static void unpack_htp_out_rows(
        const uint16_t* htp_out16,
        float* y,
        uint32_t m_off,
        uint32_t m_run,
        uint32_t out_dim,
        uint32_t n_off,
        uint32_t n_tile,
        HtpExecMode mode,
        const float* act_amax,
        const float* w_scales
    ) noexcept {
        if (mode == HtpExecMode::FP16) {
            for (uint32_t m = 0; m < m_run; ++m) {
                const uint16_t* src_row = htp_out16 + static_cast<size_t>(m) * n_tile;
                float* dst_row = y + static_cast<size_t>(m_off + m) * out_dim + n_off;
                uint32_t j = 0;
#if (defined(__aarch64__) || defined(_M_ARM64)) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
                for (; j + 7u < n_tile; j += 8u) {
                    const float16x8_t h = vld1q_f16(reinterpret_cast<const __fp16*>(src_row + j));
                    vst1q_f32(dst_row + j,      vcvt_f32_f16(vget_low_f16(h)));
                    vst1q_f32(dst_row + j + 4u, vcvt_f32_f16(vget_high_f16(h)));
                }
#endif
                for (; j < n_tile; ++j) dst_row[j] = fp16_to_fp32(src_row[j]);
            }
        } else {
            for (uint32_t m = 0; m < m_run; ++m) {
                const float a_sc = (mode == HtpExecMode::W8A16) ? 1.0f : act_amax[m];
                const uint16_t* src_row = htp_out16 + static_cast<size_t>(m) * n_tile;
                float* dst_row = y + static_cast<size_t>(m_off + m) * out_dim + n_off;
                uint32_t j = 0;
#if (defined(__aarch64__) || defined(_M_ARM64)) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
                const float32x4_t va = vdupq_n_f32(a_sc);
                for (; j + 7u < n_tile; j += 8u) {
                    const float16x8_t h = vld1q_f16(reinterpret_cast<const __fp16*>(src_row + j));
                    vst1q_f32(dst_row + j,      vmulq_f32(vcvt_f32_f16(vget_low_f16(h)),  vmulq_f32(va, vld1q_f32(w_scales + j))));
                    vst1q_f32(dst_row + j + 4u, vmulq_f32(vcvt_f32_f16(vget_high_f16(h)), vmulq_f32(va, vld1q_f32(w_scales + j + 4u))));
                }
#endif
                for (; j < n_tile; ++j) dst_row[j] = fp16_to_fp32(src_row[j]) * (a_sc * w_scales[j]);
            }
        }
    }

    int matmul(
        uint32_t ggml_type,
        const void* w_data,
        const float* x,
        float* y,
        uint32_t batch_m,
        uint32_t out_dim,
        uint32_t in_dim
    ) noexcept {
        if (!initialized_ || !w_data || !x || !y || batch_m == 0 || out_dim == 0 || in_dim == 0) return -1;
        if (in_dim > kMaxDequantK) return -2;

        const TensorType tt = static_cast<TensorType>(ggml_type);
        HtpExecMode mode = select_exec_mode(tt);
        const size_t w_row_src_bytes = pocketrt::tensor_row_bytes(tt, in_dim);
        if (w_row_src_bytes == 0) return -3;

        auto run_with_mode = [&](HtpExecMode cur_mode) -> int {
            const bool x_fp16 = (cur_mode != HtpExecMode::W8A8);
            const bool w_fp16 = (cur_mode == HtpExecMode::FP16);
            const size_t x_elem_bytes = x_fp16 ? sizeof(uint16_t) : sizeof(int8_t);
            const size_t w_elem_bytes = w_fp16 ? sizeof(uint16_t) : sizeof(int8_t);

            const size_t row_w_dma_bytes = static_cast<size_t>(in_dim) * w_elem_bytes;
            const size_t row_x_dma_bytes = static_cast<size_t>(in_dim) * x_elem_bytes;
            if (row_w_dma_bytes > slot_bytes_ || row_x_dma_bytes > act_in_dma_.bytes) return -4;
            uint32_t max_slot_rows = static_cast<uint32_t>(std::min<size_t>(max_rows_per_slot_, slot_bytes_ / row_w_dma_bytes));
            if (max_slot_rows > 64u) max_slot_rows &= ~31u;
            if (max_slot_rows == 0u) return -4;
            const uint32_t n_step_cap = std::min<uint32_t>(out_dim, max_slot_rows);

            const Qnn_DataType_t x_dt   = x_fp16 ? QNN_DATATYPE_FLOAT_16 : QNN_DATATYPE_SFIXED_POINT_8;
            const Qnn_DataType_t w_dt   = w_fp16 ? QNN_DATATYPE_FLOAT_16 : QNN_DATATYPE_SFIXED_POINT_8;
            const Qnn_DataType_t out_dt = QNN_DATATYPE_FLOAT_16;
            const size_t out_elem_bytes = sizeof(uint16_t);

            const uint32_t max_m_in  = static_cast<uint32_t>(act_in_dma_.bytes / row_x_dma_bytes);
            const uint32_t max_m_out = static_cast<uint32_t>(act_out_dma_.bytes / (static_cast<size_t>(n_step_cap) * out_elem_bytes));
            const uint32_t max_m_cap = std::min<uint32_t>({64u, max_m_in, max_m_out});
            if (max_m_cap == 0u) return -5;

            for (uint32_t m_off = 0; m_off < batch_m; ) {
                const uint32_t m_rem = std::min<uint32_t>(batch_m - m_off, max_m_cap);
                const uint32_t m_bkt = select_m_bucket(m_rem, max_m_cap);
                const uint32_t m_run = std::min<uint32_t>(m_rem, m_bkt);

                if (x_fp16) {
                    auto* dst16 = static_cast<uint16_t*>(act_in_dma_.ptr);
                    for (uint32_t m = 0; m < m_run; ++m) {
                        convert_f32_row_to_fp16(x + static_cast<size_t>(m_off + m) * in_dim,
                                                dst16 + static_cast<size_t>(m) * in_dim, in_dim);
                    }
                    if (m_bkt > m_run) {
                        std::memset(dst16 + static_cast<size_t>(m_run) * in_dim, 0,
                                    static_cast<size_t>(m_bkt - m_run) * in_dim * sizeof(uint16_t));
                    }
                } else {
                    auto* dst8 = static_cast<int8_t*>(act_in_dma_.ptr);
                    for (uint32_t m = 0; m < m_run; ++m) {
                        act_amax_[m] = quantize_f32_row_to_s8(x + static_cast<size_t>(m_off + m) * in_dim,
                                                              dst8 + static_cast<size_t>(m) * in_dim, in_dim);
                    }
                    if (m_bkt > m_run) {
                        std::memset(dst8 + static_cast<size_t>(m_run) * in_dim, 0,
                                    static_cast<size_t>(m_bkt - m_run) * in_dim * sizeof(int8_t));
                    }
                }
                ensure_dma_mem_registered(act_in_dma_, m_bkt, in_dim, x_dt);

                for (uint32_t n_off = 0; n_off < out_dim; n_off += n_step_cap) {
                    const uint32_t n_tile = std::min<uint32_t>(n_step_cap, out_dim - n_off);
                    const void* tile_src = static_cast<const uint8_t*>(w_data) + static_cast<size_t>(n_off) * w_row_src_bytes;

                    WeightLruSlot* slot = acquire_weight_slot(ggml_type, tile_src, n_tile, in_dim, w_row_src_bytes, w_fp16);
                    if (!slot) return -6;

                    CachedMatMulGraph* cg = get_or_compile_matmul_graph(m_bkt, n_tile, in_dim, cur_mode);
                    if (!cg) return -77;

                    ensure_dma_mem_registered(slot->dma, n_tile, in_dim, w_dt);
                    ensure_dma_mem_registered(act_out_dma_, m_bkt, n_tile, out_dt);

                    Qnn_Tensor_t ins[2]  = { cg->t_x, cg->t_w };
                    Qnn_Tensor_t outs[1] = { cg->t_y };
                    bind_tensor_dma(ins[0],  act_in_dma_,  static_cast<size_t>(m_bkt) * in_dim * x_elem_bytes);
                    bind_tensor_dma(ins[1],  slot->dma,    static_cast<size_t>(n_tile) * in_dim * w_elem_bytes);
                    bind_tensor_dma(outs[0], act_out_dma_, static_cast<size_t>(m_bkt) * n_tile * out_elem_bytes);

                    if (api_.graphExecute(cg->graph, ins, 2u, outs, 1u, nullptr, nullptr) != QNN_SUCCESS) {
                        return -8;
                    }
                    ++stats_.graph_executes;

                    unpack_htp_out_rows(static_cast<const uint16_t*>(act_out_dma_.ptr),
                                        y, m_off, m_run, out_dim, n_off, n_tile,
                                        cur_mode, act_amax_, slot->row_amax);
                }
                m_off += m_run;
            }
            return 0;
        };

        int rc = run_with_mode(mode);
        if (rc == -77 && mode == HtpExecMode::W8A16) {
            w8a16_mode_ = false;
            rc = run_with_mode(HtpExecMode::FP16);
        }
        return rc;
    }

    int matmul_pair(
        uint32_t ggml_type,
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
        if (!initialized_ || !w_a || !w_b || !x || !y_a || !y_b ||
            batch_m == 0 || out_a == 0 || out_b == 0 || in_dim == 0) {
            return -1;
        }
        if (in_dim > kMaxDequantK) return -2;

        const TensorType tt = static_cast<TensorType>(ggml_type);
        HtpExecMode mode = select_exec_mode(tt);
        const bool w_fp16 = (mode == HtpExecMode::FP16);
        const bool x_fp16 = (mode != HtpExecMode::W8A8);
        const size_t w_elem_bytes = w_fp16 ? sizeof(uint16_t) : sizeof(int8_t);
        const size_t x_elem_bytes = x_fp16 ? sizeof(uint16_t) : sizeof(int8_t);
        const size_t w_row_src_bytes = pocketrt::tensor_row_bytes(tt, in_dim);
        if (w_row_src_bytes == 0) return -3;

        const size_t row_w_dma = static_cast<size_t>(in_dim) * w_elem_bytes;
        const size_t row_x_dma = static_cast<size_t>(in_dim) * x_elem_bytes;
        uint32_t max_slot_rows = (row_w_dma <= slot_bytes_ && row_w_dma > 0)
            ? static_cast<uint32_t>(std::min<size_t>(max_rows_per_slot_, slot_bytes_ / row_w_dma))
            : 0u;
        if (max_slot_rows > 64u) max_slot_rows &= ~31u;
        const bool symmetric_chunkable = (out_a == out_b) && (max_slot_rows > 0u);
        const bool asymmetric_fits     = (out_a != out_b) && (out_a <= max_slot_rows) && (out_b <= max_slot_rows);
        if (num_slots_ < 2u || act_out_b_dma_.ptr == nullptr || w_a == w_b ||
            (!symmetric_chunkable && !asymmetric_fits) || row_x_dma > act_in_dma_.bytes) {
            int r0 = matmul(ggml_type, w_a, x, y_a, batch_m, out_a, in_dim);
            if (r0 != 0) return r0;
            return matmul(ggml_type, w_b, x, y_b, batch_m, out_b, in_dim);
        }

        const Qnn_DataType_t x_dt   = x_fp16 ? QNN_DATATYPE_FLOAT_16 : QNN_DATATYPE_SFIXED_POINT_8;
        const Qnn_DataType_t w_dt   = w_fp16 ? QNN_DATATYPE_FLOAT_16 : QNN_DATATYPE_SFIXED_POINT_8;
        const Qnn_DataType_t out_dt = QNN_DATATYPE_FLOAT_16;
        const size_t out_elem_bytes = sizeof(uint16_t);

        const uint32_t n_step_a = symmetric_chunkable ? std::min<uint32_t>(out_a, max_slot_rows) : out_a;
        const uint32_t n_step_b = symmetric_chunkable ? n_step_a : out_b;
        const uint32_t max_m_in   = static_cast<uint32_t>(act_in_dma_.bytes / row_x_dma);
        const uint32_t max_m_outa = static_cast<uint32_t>(act_out_dma_.bytes / (static_cast<size_t>(n_step_a) * out_elem_bytes));
        const uint32_t max_m_outb = static_cast<uint32_t>(act_out_b_dma_.bytes / (static_cast<size_t>(n_step_b) * out_elem_bytes));
        const uint32_t max_m_cap  = std::min<uint32_t>({64u, max_m_in, max_m_outa, max_m_outb});
        if (max_m_cap == 0u) {
            int r0 = matmul(ggml_type, w_a, x, y_a, batch_m, out_a, in_dim);
            return (r0 != 0) ? r0 : matmul(ggml_type, w_b, x, y_b, batch_m, out_b, in_dim);
        }

        for (uint32_t m_off = 0; m_off < batch_m; ) {
            const uint32_t m_rem = std::min<uint32_t>(batch_m - m_off, max_m_cap);
            const uint32_t m_bkt = select_m_bucket(m_rem, max_m_cap);
            const uint32_t m_run = std::min<uint32_t>(m_rem, m_bkt);

            if (x_fp16) {
                auto* dst16 = static_cast<uint16_t*>(act_in_dma_.ptr);
                for (uint32_t m = 0; m < m_run; ++m) {
                    convert_f32_row_to_fp16(x + static_cast<size_t>(m_off + m) * in_dim,
                                            dst16 + static_cast<size_t>(m) * in_dim, in_dim);
                }
                if (m_bkt > m_run) {
                    std::memset(dst16 + static_cast<size_t>(m_run) * in_dim, 0,
                                static_cast<size_t>(m_bkt - m_run) * in_dim * sizeof(uint16_t));
                }
            } else {
                auto* dst8 = static_cast<int8_t*>(act_in_dma_.ptr);
                for (uint32_t m = 0; m < m_run; ++m) {
                    act_amax_[m] = quantize_f32_row_to_s8(x + static_cast<size_t>(m_off + m) * in_dim,
                                                          dst8 + static_cast<size_t>(m) * in_dim, in_dim);
                }
                if (m_bkt > m_run) {
                    std::memset(dst8 + static_cast<size_t>(m_run) * in_dim, 0,
                                static_cast<size_t>(m_bkt - m_run) * in_dim * sizeof(int8_t));
                }
            }
            ensure_dma_mem_registered(act_in_dma_, m_bkt, in_dim, x_dt);

            for (uint32_t n_off = 0; n_off < out_a; n_off += n_step_a) {
                const uint32_t tile_a = symmetric_chunkable ? std::min<uint32_t>(n_step_a, out_a - n_off) : out_a;
                const uint32_t tile_b = symmetric_chunkable ? tile_a : out_b;
                const void* wa_tile = static_cast<const uint8_t*>(w_a) + static_cast<size_t>(n_off) * w_row_src_bytes;
                const void* wb_tile = static_cast<const uint8_t*>(w_b) + static_cast<size_t>(n_off) * w_row_src_bytes;

                CachedPairMatMulGraph* cg = get_or_compile_pair_matmul_graph(m_bkt, tile_a, tile_b, in_dim, mode);
                if (!cg) {
                    if (mode == HtpExecMode::W8A16) w8a16_mode_ = false;
                    int r0 = matmul(ggml_type, w_a, x, y_a, batch_m, out_a, in_dim);
                    return (r0 != 0) ? r0 : matmul(ggml_type, w_b, x, y_b, batch_m, out_b, in_dim);
                }

                WeightLruSlot* slot_a = acquire_weight_slot(ggml_type, wa_tile, tile_a, in_dim, w_row_src_bytes, w_fp16);
                if (!slot_a) return -6;
                slot_a->last_touch = ~0ULL;
                WeightLruSlot* slot_b = acquire_weight_slot(ggml_type, wb_tile, tile_b, in_dim, w_row_src_bytes, w_fp16);
                slot_a->last_touch = ++touch_clock_;
                if (!slot_b || slot_b == slot_a) return -6;

                ensure_dma_mem_registered(slot_a->dma,    tile_a, in_dim, w_dt);
                ensure_dma_mem_registered(slot_b->dma,    tile_b, in_dim, w_dt);
                ensure_dma_mem_registered(act_out_dma_,   m_bkt,  tile_a, out_dt);
                ensure_dma_mem_registered(act_out_b_dma_, m_bkt,  tile_b, out_dt);

                Qnn_Tensor_t ins[3]  = { cg->t_x, cg->t_wa, cg->t_wb };
                Qnn_Tensor_t outs[2] = { cg->t_ya, cg->t_yb };
                bind_tensor_dma(ins[0],  act_in_dma_,    static_cast<size_t>(m_bkt) * in_dim * x_elem_bytes);
                bind_tensor_dma(ins[1],  slot_a->dma,    static_cast<size_t>(tile_a) * in_dim * w_elem_bytes);
                bind_tensor_dma(ins[2],  slot_b->dma,    static_cast<size_t>(tile_b) * in_dim * w_elem_bytes);
                bind_tensor_dma(outs[0], act_out_dma_,   static_cast<size_t>(m_bkt) * tile_a * out_elem_bytes);
                bind_tensor_dma(outs[1], act_out_b_dma_, static_cast<size_t>(m_bkt) * tile_b * out_elem_bytes);

                if (api_.graphExecute(cg->graph, ins, 3u, outs, 2u, nullptr, nullptr) != QNN_SUCCESS) {
                    return -8;
                }
                ++stats_.graph_executes;
                ++stats_.fused_pair_executes;

                unpack_htp_out_rows(static_cast<const uint16_t*>(act_out_dma_.ptr),
                                    y_a, m_off, m_run, out_a, n_off, tile_a,
                                    mode, act_amax_, slot_a->row_amax);
                unpack_htp_out_rows(static_cast<const uint16_t*>(act_out_b_dma_.ptr),
                                    y_b, m_off, m_run, out_b, n_off, tile_b,
                                    mode, act_amax_, slot_b->row_amax);
                if (!symmetric_chunkable) break;
            }
            m_off += m_run;
        }
        return 0;
    }

    int moe_routed(const prt_qnn_moe_routed_desc_t* d, const float* x_in, float* y_accum) noexcept {
        if (!initialized_ || !d || !x_in || !y_accum || d->batch_m == 0 || d->top_k == 0) return -1;
        const uint32_t total_pairs = d->batch_m * d->top_k;
        const uint32_t H = d->hidden_dim;
        const uint32_t E = d->e_ffn;
        if (total_pairs > kMaxMoEPairs || H > kMaxDequantK || (2u * E) > moe_inter_cap_elems_) return -2;

        // Zero-alloc Counting-Sort style bucketing by unique active `expert_id`
        uint32_t uniq_e[kMaxMoEExperts];
        uint32_t uniq_cnt[kMaxMoEExperts];
        uint32_t uniq_off[kMaxMoEExperts];
        uint32_t pair_tok[kMaxMoEPairs];
        float    pair_w[kMaxMoEPairs];
        uint32_t n_uniq = 0;

        for (uint32_t p = 0; p < total_pairs; ++p) {
            const uint32_t eid = d->expert_ids[p];
            uint32_t idx = n_uniq;
            for (uint32_t u = 0; u < n_uniq; ++u) {
                if (uniq_e[u] == eid) { idx = u; break; }
            }
            if (idx == n_uniq) {
                if (n_uniq >= kMaxMoEExperts) return -3;
                uniq_e[n_uniq]   = eid;
                uniq_cnt[n_uniq] = 0;
                ++n_uniq;
            }
            ++uniq_cnt[idx];
        }

        uint32_t running = 0;
        uint32_t cursor[kMaxMoEExperts];
        for (uint32_t u = 0; u < n_uniq; ++u) {
            uniq_off[u] = running;
            cursor[u]   = running;
            running    += uniq_cnt[u];
        }
        for (uint32_t m = 0; m < d->batch_m; ++m) {
            for (uint32_t k = 0; k < d->top_k; ++k) {
                const uint32_t p   = m * d->top_k + k;
                const uint32_t eid = d->expert_ids[p];
                for (uint32_t u = 0; u < n_uniq; ++u) {
                    if (uniq_e[u] == eid) {
                        const uint32_t pos = cursor[u]++;
                        pair_tok[pos] = m;
                        pair_w[pos]   = d->expert_weights[p];
                        break;
                    }
                }
            }
        }

        const bool merged_gu = (d->gate_up_data != nullptr);
        for (uint32_t u = 0; u < n_uniq; ++u) {
            const uint32_t eid = uniq_e[u];
            const uint32_t cnt = uniq_cnt[u];
            const uint32_t base_pos = uniq_off[u];

            // Process active expert in sub-batches fitting `moe_max_batch_` (`0` heap allocs!)
            for (uint32_t sub = 0; sub < cnt; sub += moe_max_batch_) {
                const uint32_t bm = std::min<uint32_t>(moe_max_batch_, cnt - sub);
                const float* x_batch = nullptr;
                if (bm == 1u) {
                    x_batch = x_in + static_cast<size_t>(pair_tok[base_pos + sub]) * H;
                } else {
                    for (uint32_t i = 0; i < bm; ++i) {
                        std::memcpy(moe_x_gather_ + static_cast<size_t>(i) * H,
                                    x_in + static_cast<size_t>(pair_tok[base_pos + sub + i]) * H,
                                    static_cast<size_t>(H) * sizeof(float));
                    }
                    x_batch = moe_x_gather_;
                }

                if (merged_gu) {
                    const void* w_gu = static_cast<const uint8_t*>(d->gate_up_data) + static_cast<size_t>(eid) * d->gate_up_exp_stride;
                    if (matmul(d->gate_up_type, w_gu, x_batch, moe_gu_buf_, bm, 2u * E, H) != 0) return -4;
                    for (uint32_t i = 0; i < bm; ++i) {
                        const float* gu = moe_gu_buf_ + static_cast<size_t>(i) * (2u * E);
                        float* act = moe_act_buf_ + static_cast<size_t>(i) * E;
                        for (uint32_t j = 0; j < E; ++j) {
                            const float g = gu[j];
                            act[j] = (g / (1.0f + std::exp(-g))) * gu[E + j];
                        }
                    }
                } else {
                    const void* w_g = static_cast<const uint8_t*>(d->gate_data) + static_cast<size_t>(eid) * d->gate_exp_stride;
                    const void* w_u = static_cast<const uint8_t*>(d->up_data)   + static_cast<size_t>(eid) * d->up_exp_stride;
                    float* g_dst = moe_gu_buf_;
                    float* u_dst = moe_gu_buf_ + static_cast<size_t>(bm) * E;
                    if (d->gate_type == d->up_type) {
                        if (matmul_pair(d->gate_type, w_g, w_u, x_batch, g_dst, u_dst, bm, E, E, H) != 0) return -5;
                    } else {
                        if (matmul(d->gate_type, w_g, x_batch, g_dst, bm, E, H) != 0) return -5;
                        if (matmul(d->up_type,   w_u, x_batch, u_dst, bm, E, H) != 0) return -6;
                    }
                    const uint32_t n_elem = bm * E;
                    for (uint32_t j = 0; j < n_elem; ++j) {
                        const float g = g_dst[j];
                        moe_act_buf_[j] = (g / (1.0f + std::exp(-g))) * u_dst[j];
                    }
                }

                const void* w_dn = static_cast<const uint8_t*>(d->down_data) + static_cast<size_t>(eid) * d->down_exp_stride;
                if (matmul(d->down_type, w_dn, moe_act_buf_, moe_down_buf_, bm, H, E) != 0) return -7;

                for (uint32_t i = 0; i < bm; ++i) {
                    const uint32_t tok = pair_tok[base_pos + sub + i];
                    const float    ew  = pair_w[base_pos + sub + i];
                    const float*   src = moe_down_buf_ + static_cast<size_t>(i) * H;
                    float*         dst = y_accum + static_cast<size_t>(tok) * H;
                    for (uint32_t j = 0; j < H; ++j) dst[j] += ew * src[j];
                }
            }
        }
        return 0;
    }

    void get_debug_stats(PrtQnnLlmDebugStats* out) const noexcept {
        if (!out) return;
        *out = stats_;
        out->fastrpc_window_cap_bytes = window_cap_bytes_;
        out->active_slots             = num_slots_;
        out->htp_arch                 = htp_arch_;
        out->bound_via_vtable         = api_.bound_via_vtable ? 1u : 0u;
    }

    void shutdown() noexcept {
        if (has_power_cfg_ && perf_infra_.destroyPowerConfigId) {
            vote_power_mode(QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_POWER_SAVER_MODE, 1u);
            perf_infra_.destroyPowerConfigId(power_cfg_id_);
            has_power_cfg_ = false;
        }
        release_dma_pools();
        for (uint32_t i = 0; i < kMaxCachedGraphs; ++i) {
            graphs_[i] = CachedMatMulGraph{};
        }
        for (uint32_t i = 0; i < kMaxCachedPairGraphs; ++i) {
            pair_graphs_[i] = CachedPairMatMulGraph{};
        }
        if (context_ && api_.contextFree) api_.contextFree(context_, nullptr);
        if (device_  && api_.deviceFree)  api_.deviceFree(device_);
        if (backend_ && api_.backendFree) api_.backendFree(backend_);
        context_ = nullptr;
        device_  = nullptr;
        backend_ = nullptr;
        api_.unload();
        std::free(dequant_row_);     dequant_row_     = nullptr;
        std::free(row_amax_slab_);   row_amax_slab_   = nullptr;
        std::free(moe_workspace_);   moe_workspace_   = nullptr;
        moe_x_gather_ = moe_gu_buf_ = moe_act_buf_ = moe_down_buf_ = nullptr;
        initialized_ = false;
        touch_clock_ = 0;
        stats_ = PrtQnnLlmDebugStats{};
    }

private:
    static uint32_t select_m_bucket(uint32_t m_rem, uint32_t max_cap) noexcept {
        static constexpr uint32_t kBuckets[] = {1u, 2u, 4u, 8u, 16u, 32u, 64u};
        for (uint32_t b : kBuckets) {
            if (b >= m_rem && b <= max_cap) return b;
        }
        return max_cap;
    }

    void vote_power_mode(QnnHtpPerfInfrastructure_PowerMode_t mode, uint32_t dcvs_enable) noexcept {
        if (!has_power_cfg_ || !perf_infra_.setPowerConfig) return;
        const bool is_burst = (mode == QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_BURST);
        QnnHtpPerfInfrastructure_PowerConfig_t pcfg {};
        pcfg.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_V3;
        pcfg.dcvsV3Config.contextId      = power_cfg_id_;
        pcfg.dcvsV3Config.setDcvsEnable  = 1u;
        pcfg.dcvsV3Config.dcvsEnable     = dcvs_enable;
        pcfg.dcvsV3Config.powerMode      = mode;
#if !defined(POCKETRT_WITH_QAIRT_SDK)
        if (is_burst) {
            pcfg.dcvsV3Config.setSleepLatency         = 1u;
            pcfg.dcvsV3Config.sleepLatency            = 40u;
            pcfg.dcvsV3Config.setSleepDisable         = 1u;
            pcfg.dcvsV3Config.sleepDisable            = 1u;
            pcfg.dcvsV3Config.setBusParams            = 1u;
            pcfg.dcvsV3Config.busVoltageCornerMin     = DCVS_VOLTAGE_VCORNER_TURBO;
            pcfg.dcvsV3Config.busVoltageCornerTarget  = DCVS_VOLTAGE_VCORNER_TURBO;
            pcfg.dcvsV3Config.busVoltageCornerMax     = DCVS_VOLTAGE_VCORNER_TURBO_PLUS;
            pcfg.dcvsV3Config.setCoreParams           = 1u;
            pcfg.dcvsV3Config.coreVoltageCornerMin    = DCVS_VOLTAGE_VCORNER_TURBO;
            pcfg.dcvsV3Config.coreVoltageCornerTarget = DCVS_VOLTAGE_VCORNER_TURBO;
            pcfg.dcvsV3Config.coreVoltageCornerMax    = DCVS_VOLTAGE_VCORNER_TURBO_PLUS;
        }
        QnnHtpPerfInfrastructure_PowerConfig_t rpc_lat {};
        rpc_lat.option                  = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_CONTROL_LATENCY;
        rpc_lat.rpcControlLatencyConfig = is_burst ? 100u : 0u;
        QnnHtpPerfInfrastructure_PowerConfig_t rpc_poll {};
        rpc_poll.option                 = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_POLLING_TIME;
        rpc_poll.rpcPollingTimeConfig   = is_burst ? 9999u : 0u;
        const QnnHtpPerfInfrastructure_PowerConfig_t* cfgs[] = {
            &pcfg,
            is_burst ? &rpc_lat : nullptr,
            is_burst ? &rpc_poll : nullptr,
            nullptr
        };
#else
        (void)is_burst;
        const QnnHtpPerfInfrastructure_PowerConfig_t* cfgs[] = { &pcfg, nullptr };
#endif
        perf_infra_.setPowerConfig(power_cfg_id_, cfgs);
    }

    bool alloc_one_dma(RpcDmaBuffer& buf, size_t bytes) noexcept {
        buf = RpcDmaBuffer{};
        if (bytes == 0) return false;
        if (api_.rpcmem_ready && api_.rpcmem_alloc) {
            void* p = api_.rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, static_cast<int>(bytes));
            if (p) {
                buf.ptr        = p;
                buf.bytes      = bytes;
                buf.fd         = api_.rpcmem_to_fd ? api_.rpcmem_to_fd(p) : -1;
                buf.via_rpcmem = true;
                stats_.rpcmem_allocated_bytes += bytes;
                if (stats_.rpcmem_allocated_bytes > stats_.rpcmem_peak_bytes) {
                    stats_.rpcmem_peak_bytes = stats_.rpcmem_allocated_bytes;
                }
                return true;
            }
        }
        void* raw = nullptr;
        if (::posix_memalign(&raw, 64, bytes) != 0 || !raw) return false;
        buf.ptr        = raw;
        buf.bytes      = bytes;
        buf.fd         = -1;
        buf.via_rpcmem = false;
        return true;
    }

    void free_one_dma(RpcDmaBuffer& buf) noexcept {
        if (buf.mem_handle && api_.memDeRegister) {
            api_.memDeRegister(&buf.mem_handle, 1u);
            buf.mem_handle = nullptr;
        }
        if (buf.ptr) {
            if (buf.via_rpcmem && api_.rpcmem_free) {
                api_.rpcmem_free(buf.ptr);
                if (stats_.rpcmem_allocated_bytes >= buf.bytes) {
                    stats_.rpcmem_allocated_bytes -= buf.bytes;
                } else {
                    stats_.rpcmem_allocated_bytes = 0;
                }
            } else {
                std::free(buf.ptr);
            }
        }
        buf = RpcDmaBuffer{};
    }

    void release_dma_pools() noexcept {
        free_one_dma(act_in_dma_);
        free_one_dma(act_out_dma_);
        free_one_dma(act_out_b_dma_);
        for (uint32_t i = 0; i < kMaxWeightSlots; ++i) {
            free_one_dma(slots_[i].dma);
            slots_[i] = WeightLruSlot{};
        }
        num_slots_ = 0;
        slot_bytes_ = 0;
    }

    bool allocate_dma_pools(uint64_t cap_bytes) noexcept {
        release_dma_pools();
        window_cap_bytes_ = std::max<uint64_t>(cap_bytes, 256ULL * 1024ULL);

        // Strictly cap total `rpcmem` ION allocation `<= window_cap_bytes_`!
        const size_t in_bytes  = static_cast<size_t>(std::min<uint64_t>(4ULL * 1024ULL * 1024ULL, (window_cap_bytes_ / 8ULL) & ~4095ULL));
        const size_t out_bytes = static_cast<size_t>(std::min<uint64_t>(8ULL * 1024ULL * 1024ULL, (window_cap_bytes_ / 8ULL) & ~4095ULL));
        const size_t eff_in    = std::max<size_t>(in_bytes,  32ULL * 1024ULL);
        const size_t eff_out   = std::max<size_t>(out_bytes, 32ULL * 1024ULL);
        if (eff_in + eff_out >= window_cap_bytes_) return false;

        const uint64_t rem_pool = window_cap_bytes_ - (eff_in + eff_out);
        uint32_t want_slots = (rem_pool >= 64ULL * 1024ULL * 1024ULL) ? 64u : 32u;
        while (want_slots > 4u && (rem_pool / want_slots) < 32ULL * 1024ULL) {
            want_slots -= 4u;
        }
        const size_t per_slot = static_cast<size_t>((rem_pool / want_slots) & ~4095ULL);
        if (per_slot < 16ULL * 1024ULL) return false;

        // Partition `eff_out` evenly into `act_out_dma_` + `act_out_b_dma_` so fused dual-MatMul
        // (`Gate + Up` / `K + V`) fits inside the exact same `<= window_cap_bytes_` ION ceiling!
        const size_t eff_out_a = (eff_out >= 32ULL * 1024ULL) ? ((eff_out / 2ULL) & ~4095ULL) : eff_out;
        const size_t eff_out_b = (eff_out > eff_out_a) ? (eff_out - eff_out_a) : 0ULL;

        if (!alloc_one_dma(act_in_dma_, eff_in) ||
            !alloc_one_dma(act_out_dma_, eff_out_a) ||
            (eff_out_b >= 16ULL * 1024ULL && !alloc_one_dma(act_out_b_dma_, eff_out_b))) {
            release_dma_pools();
            return false;
        }
        num_slots_  = want_slots;
        slot_bytes_ = per_slot;
        for (uint32_t i = 0; i < num_slots_; ++i) {
            if (!alloc_one_dma(slots_[i].dma, slot_bytes_)) {
                release_dma_pools();
                return false;
            }
        }

        // Pre-allocate host scratch once (`0` heap allocations during decode!)
        max_rows_per_slot_ = static_cast<uint32_t>(std::min<size_t>(32768ULL, std::max<size_t>(256ULL, slot_bytes_ / 32ULL)));
        std::free(dequant_row_);
        std::free(row_amax_slab_);
        std::free(moe_workspace_);
        dequant_row_   = static_cast<float*>(std::malloc(kMaxDequantK * sizeof(float)));
        row_amax_slab_ = static_cast<float*>(std::malloc(static_cast<size_t>(num_slots_) * max_rows_per_slot_ * sizeof(float)));

        moe_max_batch_       = 16u;
        moe_inter_cap_elems_ = 16384u; // supports `e_ffn` up to 8192 (`2 * e_ffn = 16384`)
        const size_t x_fl    = static_cast<size_t>(moe_max_batch_) * 8192ULL;
        const size_t gu_fl   = static_cast<size_t>(moe_max_batch_) * moe_inter_cap_elems_;
        const size_t act_fl  = static_cast<size_t>(moe_max_batch_) * (moe_inter_cap_elems_ / 2ULL);
        const size_t dn_fl   = static_cast<size_t>(moe_max_batch_) * 8192ULL;
        moe_workspace_       = static_cast<float*>(std::malloc((x_fl + gu_fl + act_fl + dn_fl) * sizeof(float)));
        if (!dequant_row_ || !row_amax_slab_ || !moe_workspace_) {
            release_dma_pools();
            return false;
        }
        moe_x_gather_ = moe_workspace_;
        moe_gu_buf_   = moe_x_gather_ + x_fl;
        moe_act_buf_  = moe_gu_buf_   + gu_fl;
        moe_down_buf_ = moe_act_buf_  + act_fl;

        for (uint32_t i = 0; i < num_slots_; ++i) {
            slots_[i].row_amax = row_amax_slab_ + static_cast<size_t>(i) * max_rows_per_slot_;
        }
        return true;
    }

    void ensure_dma_mem_registered(RpcDmaBuffer& buf, uint32_t d0, uint32_t d1, Qnn_DataType_t dt) noexcept {
        if (!buf.via_rpcmem || buf.fd < 0 || !api_.memRegister) return;
        if (buf.mem_handle && buf.reg_d0 == d0 && buf.reg_d1 == d1 && buf.reg_dtype == dt) return;
        if (buf.mem_handle && api_.memDeRegister) {
            api_.memDeRegister(&buf.mem_handle, 1u);
            buf.mem_handle = nullptr;
        }
        uint32_t dims[2] = { d0, d1 };
        Qnn_MemDescriptor_t desc {};
        desc.memShape.numDim      = 2u;
        desc.memShape.dimSize     = dims;
        desc.memShape.shapeConfig = nullptr;
        desc.dataType             = dt;
        desc.memType              = QNN_MEM_TYPE_ION;
        desc.ionInfo.fd           = buf.fd;
        Qnn_MemHandle_t mh = nullptr;
        if (api_.memRegister(context_, &desc, 1u, &mh) == QNN_SUCCESS && mh) {
            buf.mem_handle = mh;
            buf.reg_d0     = d0;
            buf.reg_d1     = d1;
            buf.reg_dtype  = dt;
            ++stats_.mem_registrations;
        }
    }

    static void bind_tensor_dma(Qnn_Tensor_t& t, const RpcDmaBuffer& buf, size_t byte_len) noexcept {
        if (buf.mem_handle) {
            t.v1.memType   = QNN_TENSORMEMTYPE_MEMHANDLE;
            t.v1.memHandle = buf.mem_handle;
        } else {
            t.v1.memType            = QNN_TENSORMEMTYPE_RAW;
            t.v1.clientBuf.data     = buf.ptr;
            t.v1.clientBuf.dataSize = static_cast<uint32_t>(byte_len);
        }
    }

    WeightLruSlot* acquire_weight_slot(
        uint32_t ggml_type,
        const void* tile_src,
        uint32_t n_tile,
        uint32_t in_dim,
        size_t w_row_src_bytes,
        bool use_fp16
    ) noexcept {
        // 1. O(N_slots <= 16) Fast Exact-LRU Hit Check (`0` weight unpacking on cache hit!)
        for (uint32_t i = 0; i < num_slots_; ++i) {
            auto& s = slots_[i];
            if (s.key_ptr == tile_src && s.key_n == n_tile && s.key_k == in_dim &&
                s.key_type == ggml_type && s.key_fp16 == use_fp16) {
                s.last_touch = ++touch_clock_;
                ++stats_.slot_hits;
                return &s;
            }
        }

        // 2. Select empty slot or victim with oldest `last_touch`
        uint32_t victim = 0u;
        for (uint32_t i = 0; i < num_slots_; ++i) {
            if (slots_[i].key_ptr == nullptr) {
                victim = i;
                break;
            }
            if (slots_[i].last_touch < slots_[victim].last_touch) {
                victim = i;
            }
        }
        auto& dst_slot = slots_[victim];
        if (dst_slot.key_ptr != nullptr) {
            ++stats_.slot_evictions;
        }
        ++stats_.slot_misses;

        // 3. Unpack GGUF rows directly into pre-allocated FastRPC `rpcmem` ION DMA buffer
        //    Fast single-pass register-resident Arm64 NEON unpackers handle `Q4_0` & `Q8_0`
        //    with ZERO intermediate `dequant_row_` FP32 staging traffic!
        const auto* base_u8 = static_cast<const uint8_t*>(tile_src);
        const TensorType tt = static_cast<TensorType>(ggml_type);
        if (use_fp16) {
            auto* out16 = static_cast<uint16_t*>(dst_slot.dma.ptr);
            if (tt == TensorType::F16) {
                std::memcpy(out16, base_u8, static_cast<size_t>(n_tile) * in_dim * sizeof(uint16_t));
            } else if (tt == TensorType::F32) {
                convert_f32_row_to_fp16(reinterpret_cast<const float*>(base_u8), out16, n_tile * in_dim);
                stats_.direct_neon_unpack_rows += n_tile;
            } else if (tt == TensorType::Q4_0 && (in_dim % pocketrt::QK4_0) == 0u) {
                for (uint32_t r = 0; r < n_tile; ++r) {
                    const auto* sblk = reinterpret_cast<const pocketrt::BlockQ4_0*>(base_u8 + static_cast<size_t>(r) * w_row_src_bytes);
                    unpack_q4_0_row_to_fp16(sblk, out16 + static_cast<size_t>(r) * in_dim, in_dim);
                }
                stats_.direct_neon_unpack_rows += n_tile;
            } else if (tt == TensorType::Q8_0 && (in_dim % pocketrt::QK8_0) == 0u) {
                for (uint32_t r = 0; r < n_tile; ++r) {
                    const auto* sblk = reinterpret_cast<const pocketrt::BlockQ8_0*>(base_u8 + static_cast<size_t>(r) * w_row_src_bytes);
                    unpack_q8_0_row_to_fp16(sblk, out16 + static_cast<size_t>(r) * in_dim, in_dim);
                }
                stats_.direct_neon_unpack_rows += n_tile;
            } else if (tt == TensorType::Q4_K && (in_dim % pocketrt::QK_K) == 0u) {
                for (uint32_t r = 0; r < n_tile; ++r) {
                    const auto* sblk = reinterpret_cast<const pocketrt::BlockQ4_K*>(base_u8 + static_cast<size_t>(r) * w_row_src_bytes);
                    unpack_q4_k_row_to_fp16(sblk, out16 + static_cast<size_t>(r) * in_dim, in_dim);
                }
                stats_.direct_neon_unpack_rows += n_tile;
            } else if (tt == TensorType::Q6_K && (in_dim % pocketrt::QK_K) == 0u) {
                for (uint32_t r = 0; r < n_tile; ++r) {
                    const auto* sblk = reinterpret_cast<const pocketrt::BlockQ6_K*>(base_u8 + static_cast<size_t>(r) * w_row_src_bytes);
                    unpack_q6_k_row_to_fp16(sblk, out16 + static_cast<size_t>(r) * in_dim, in_dim);
                }
                stats_.direct_neon_unpack_rows += n_tile;
            } else if (tt == TensorType::Q2_K && (in_dim % pocketrt::QK_K) == 0u) {
                for (uint32_t r = 0; r < n_tile; ++r) {
                    const auto* sblk = reinterpret_cast<const pocketrt::BlockQ2_K*>(base_u8 + static_cast<size_t>(r) * w_row_src_bytes);
                    unpack_q2_k_row_to_fp16(sblk, out16 + static_cast<size_t>(r) * in_dim, in_dim);
                }
                stats_.direct_neon_unpack_rows += n_tile;
            } else if (tt == TensorType::Q3_K && (in_dim % pocketrt::QK_K) == 0u) {
                for (uint32_t r = 0; r < n_tile; ++r) {
                    const auto* sblk = reinterpret_cast<const pocketrt::BlockQ3_K*>(base_u8 + static_cast<size_t>(r) * w_row_src_bytes);
                    unpack_q3_k_row_to_fp16(sblk, out16 + static_cast<size_t>(r) * in_dim, in_dim);
                }
                stats_.direct_neon_unpack_rows += n_tile;
            } else {
                for (uint32_t r = 0; r < n_tile; ++r) {
                    if (!dequant_gguf_row_to_f32(ggml_type, base_u8 + static_cast<size_t>(r) * w_row_src_bytes, dequant_row_, in_dim)) {
                        dst_slot.key_ptr = nullptr;
                        return nullptr;
                    }
                    convert_f32_row_to_fp16(dequant_row_, out16 + static_cast<size_t>(r) * in_dim, in_dim);
                }
            }
        } else {
            auto* out8 = static_cast<int8_t*>(dst_slot.dma.ptr);
            if (tt == TensorType::Q4_0 && (in_dim % pocketrt::QK4_0) == 0u) {
                for (uint32_t r = 0; r < n_tile; ++r) {
                    const auto* sblk = reinterpret_cast<const pocketrt::BlockQ4_0*>(base_u8 + static_cast<size_t>(r) * w_row_src_bytes);
                    dst_slot.row_amax[r] = unpack_q4_0_row_to_w8a8(sblk, out8 + static_cast<size_t>(r) * in_dim, in_dim);
                }
                stats_.direct_neon_unpack_rows += n_tile;
            } else if (tt == TensorType::Q8_0 && (in_dim % pocketrt::QK8_0) == 0u) {
                for (uint32_t r = 0; r < n_tile; ++r) {
                    const auto* sblk = reinterpret_cast<const pocketrt::BlockQ8_0*>(base_u8 + static_cast<size_t>(r) * w_row_src_bytes);
                    dst_slot.row_amax[r] = unpack_q8_0_row_to_w8a8(sblk, out8 + static_cast<size_t>(r) * in_dim, in_dim);
                }
                stats_.direct_neon_unpack_rows += n_tile;
            } else if (tt == TensorType::Q4_K && (in_dim % pocketrt::QK_K) == 0u) {
                for (uint32_t r = 0; r < n_tile; ++r) {
                    const auto* sblk = reinterpret_cast<const pocketrt::BlockQ4_K*>(base_u8 + static_cast<size_t>(r) * w_row_src_bytes);
                    dst_slot.row_amax[r] = unpack_q4_k_row_to_w8a8(sblk, out8 + static_cast<size_t>(r) * in_dim, in_dim);
                }
                stats_.direct_neon_unpack_rows += n_tile;
            } else if (tt == TensorType::Q6_K && (in_dim % pocketrt::QK_K) == 0u) {
                for (uint32_t r = 0; r < n_tile; ++r) {
                    const auto* sblk = reinterpret_cast<const pocketrt::BlockQ6_K*>(base_u8 + static_cast<size_t>(r) * w_row_src_bytes);
                    dst_slot.row_amax[r] = unpack_q6_k_row_to_w8a8(sblk, out8 + static_cast<size_t>(r) * in_dim, in_dim);
                }
                stats_.direct_neon_unpack_rows += n_tile;
            } else if (tt == TensorType::Q2_K && (in_dim % pocketrt::QK_K) == 0u) {
                for (uint32_t r = 0; r < n_tile; ++r) {
                    const auto* sblk = reinterpret_cast<const pocketrt::BlockQ2_K*>(base_u8 + static_cast<size_t>(r) * w_row_src_bytes);
                    dst_slot.row_amax[r] = unpack_q2_k_row_to_w8a8(sblk, out8 + static_cast<size_t>(r) * in_dim, in_dim);
                }
                stats_.direct_neon_unpack_rows += n_tile;
            } else if (tt == TensorType::Q3_K && (in_dim % pocketrt::QK_K) == 0u) {
                for (uint32_t r = 0; r < n_tile; ++r) {
                    const auto* sblk = reinterpret_cast<const pocketrt::BlockQ3_K*>(base_u8 + static_cast<size_t>(r) * w_row_src_bytes);
                    dst_slot.row_amax[r] = unpack_q3_k_row_to_w8a8(sblk, out8 + static_cast<size_t>(r) * in_dim, in_dim);
                }
                stats_.direct_neon_unpack_rows += n_tile;
            } else {
                for (uint32_t r = 0; r < n_tile; ++r) {
                    const uint8_t* srow = base_u8 + static_cast<size_t>(r) * w_row_src_bytes;
                    if (!dequant_gguf_row_to_f32(ggml_type, srow, dequant_row_, in_dim)) {
                        dst_slot.key_ptr = nullptr;
                        return nullptr;
                    }
                    dst_slot.row_amax[r] = quantize_f32_row_to_s8(
                        dequant_row_, out8 + static_cast<size_t>(r) * in_dim, in_dim);
                }
            }
        }

        dst_slot.key_ptr    = tile_src;
        dst_slot.key_n      = n_tile;
        dst_slot.key_k      = in_dim;
        dst_slot.key_type   = ggml_type;
        dst_slot.key_fp16   = use_fp16;
        dst_slot.last_touch = ++touch_clock_;
        return &dst_slot;
    }

    static Qnn_Tensor_t make_tensor_v1(
        uint32_t id,
        const char* name,
        Qnn_TensorType_t ttype,
        Qnn_DataType_t dtype,
        uint32_t* dims2,
        bool is_quant,
        float quant_scale = kW8A8UnitScale
    ) noexcept {
        Qnn_Tensor_t t {};
        t.version       = QNN_TENSOR_VERSION_1;
        t.v1.id         = id;
        t.v1.name       = name;
        t.v1.type       = ttype;
        t.v1.dataFormat = QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER;
        t.v1.dataType   = dtype;
        if (is_quant) {
            t.v1.quantizeParams.encodingDefinition               = QNN_DEFINITION_DEFINED;
            t.v1.quantizeParams.quantizationEncoding             = QNN_QUANTIZATION_ENCODING_SCALE_OFFSET;
            t.v1.quantizeParams.scaleOffsetEncoding.scale        = quant_scale;
            t.v1.quantizeParams.scaleOffsetEncoding.offset       = 0;
        } else {
            t.v1.quantizeParams.encodingDefinition               = QNN_DEFINITION_UNDEFINED;
            t.v1.quantizeParams.quantizationEncoding             = QNN_QUANTIZATION_ENCODING_UNDEFINED;
        }
        t.v1.rank       = 2u;
        t.v1.dimensions = dims2;
        t.v1.memType    = QNN_TENSORMEMTYPE_RAW;
        return t;
    }

    CachedMatMulGraph* get_or_compile_matmul_graph(uint32_t m_bkt, uint32_t n_dim, uint32_t k_dim, HtpExecMode mode) noexcept {
        for (uint32_t i = 0; i < kMaxCachedGraphs; ++i) {
            if (graphs_[i].used && graphs_[i].m_bucket == m_bkt &&
                graphs_[i].n_dim == n_dim && graphs_[i].k_dim == k_dim &&
                graphs_[i].mode == mode) {
                return &graphs_[i];
            }
        }
        uint32_t slot = kMaxCachedGraphs;
        for (uint32_t i = 0; i < kMaxCachedGraphs; ++i) {
            if (!graphs_[i].used) { slot = i; break; }
        }
        if (slot >= kMaxCachedGraphs) return nullptr;

        CachedMatMulGraph& cg = graphs_[slot];
        cg = CachedMatMulGraph{};
        cg.m_bucket  = m_bkt;
        cg.n_dim     = n_dim;
        cg.k_dim     = k_dim;
        cg.mode      = mode;
        cg.dims_x[0] = m_bkt; cg.dims_x[1] = k_dim;
        cg.dims_w[0] = n_dim; cg.dims_w[1] = k_dim;
        cg.dims_y[0] = m_bkt; cg.dims_y[1] = n_dim;

        const char* mtag = (mode == HtpExecMode::FP16) ? "f16" : ((mode == HtpExecMode::W8A16) ? "w8a16" : "w8a8");
        std::snprintf(cg.g_name,  sizeof(cg.g_name),  "prt_mm_%s_%ux%ux%u_%u", mtag, m_bkt, n_dim, k_dim, slot);
        std::snprintf(cg.x_name,  sizeof(cg.x_name),  "x_%u",  slot);
        std::snprintf(cg.w_name,  sizeof(cg.w_name),  "w_%u",  slot);
        std::snprintf(cg.wd_name, sizeof(cg.wd_name), "wd_%u", slot);
        std::snprintf(cg.y_name,  sizeof(cg.y_name),  "y_%u",  slot);

        const bool hmx_fp16 = (mode != HtpExecMode::W8A8);
#if !defined(POCKETRT_WITH_QAIRT_SDK)
        QnnHtpGraph_CustomConfig_t htp_prec {};
        htp_prec.option    = QNN_HTP_GRAPH_CONFIG_OPTION_PRECISION;
        htp_prec.precision = QNN_PRECISION_FLOAT16;
        QnnHtpGraph_CustomConfig_t htp_opt {};
        htp_opt.option                        = QNN_HTP_GRAPH_CONFIG_OPTION_OPTIMIZATION;
        htp_opt.optimizationOption.type       = 1u;
        htp_opt.optimizationOption.floatValue = 2.0f;
        QnnGraph_Config_t g_cfg_prec {};
        g_cfg_prec.option       = QNN_GRAPH_CONFIG_OPTION_CUSTOM;
        g_cfg_prec.customConfig = &htp_prec;
        QnnGraph_Config_t g_cfg_opt {};
        g_cfg_opt.option       = QNN_GRAPH_CONFIG_OPTION_CUSTOM;
        g_cfg_opt.customConfig = &htp_opt;
        const void* g_cfgs_f16[] = { &g_cfg_prec, &g_cfg_opt, nullptr };
        const void* g_cfgs_q8[]  = { &g_cfg_opt, nullptr };
        const void** g_cfgs = hmx_fp16 ? g_cfgs_f16 : g_cfgs_q8;
#else
        (void)hmx_fp16;
        const void** g_cfgs = nullptr;
#endif
        if (api_.graphCreate(context_, cg.g_name, g_cfgs, &cg.graph) != QNN_SUCCESS || !cg.graph) {
            if (api_.graphCreate(context_, cg.g_name, nullptr, &cg.graph) != QNN_SUCCESS || !cg.graph) {
                return nullptr;
            }
        }

        const Qnn_DataType_t x_dt   = (mode == HtpExecMode::W8A8) ? QNN_DATATYPE_SFIXED_POINT_8 : QNN_DATATYPE_FLOAT_16;
        const Qnn_DataType_t w_dt   = (mode == HtpExecMode::FP16) ? QNN_DATATYPE_FLOAT_16 : QNN_DATATYPE_SFIXED_POINT_8;
        const Qnn_DataType_t out_dt = QNN_DATATYPE_FLOAT_16;
        const uint32_t base_id = (slot + 1u) * 16u;
        cg.t_x = make_tensor_v1(base_id + 1u, cg.x_name, QNN_TENSOR_TYPE_APP_WRITE, x_dt,   cg.dims_x, (x_dt == QNN_DATATYPE_SFIXED_POINT_8), kW8A8UnitScale);
        cg.t_w = make_tensor_v1(base_id + 2u, cg.w_name, QNN_TENSOR_TYPE_APP_WRITE, w_dt,   cg.dims_w, (w_dt == QNN_DATATYPE_SFIXED_POINT_8), kW8A8UnitScale);
        cg.t_y = make_tensor_v1(base_id + 3u, cg.y_name, QNN_TENSOR_TYPE_APP_READ,  out_dt, cg.dims_y, false, 1.0f);

        auto create_gt = [&](Qnn_Tensor_t& t) -> bool {
            if (api_.tensorCreateGraphTensor) {
                return api_.tensorCreateGraphTensor(cg.graph, &t) == QNN_SUCCESS;
            }
            return api_.tensorCreateContextTensor(context_, &t) == QNN_SUCCESS;
        };
        if (!create_gt(cg.t_x) || !create_gt(cg.t_w) || !create_gt(cg.t_y)) {
            return nullptr;
        }

        Qnn_Tensor_t w_for_mm = cg.t_w;
        if (mode == HtpExecMode::W8A16) {
            cg.t_w_deq = make_tensor_v1(base_id + 4u, cg.wd_name, QNN_TENSOR_TYPE_NATIVE, QNN_DATATYPE_FLOAT_16, cg.dims_w, false, 1.0f);
            if (!create_gt(cg.t_w_deq)) return nullptr;
            Qnn_Tensor_t dq_in[1]  = { cg.t_w };
            Qnn_Tensor_t dq_out[1] = { cg.t_w_deq };
            Qnn_OpConfig_t dq_op {};
            dq_op.version          = QNN_OPCONFIG_VERSION_1;
            dq_op.v1.name          = "dq_w_node";
            dq_op.v1.packageName   = "qti.aisw";
            dq_op.v1.typeName      = "Dequantize";
            dq_op.v1.numOfParams   = 0u;
            dq_op.v1.params        = nullptr;
            dq_op.v1.numOfInputs   = 1u;
            dq_op.v1.inputTensors  = dq_in;
            dq_op.v1.numOfOutputs  = 1u;
            dq_op.v1.outputTensors = dq_out;
            if (api_.graphAddNode(cg.graph, dq_op) != QNN_SUCCESS) {
                return nullptr;
            }
            w_for_mm = cg.t_w_deq;
        }

        // Standard QNN `qti.aisw::MatMul` with `transpose_in0 = false, transpose_in1 = true` (`X @ W^T -> Y`)
        Qnn_Param_t params[2] {};
        params[0].paramType              = QNN_PARAMTYPE_SCALAR;
        params[0].name                   = "transpose_in0";
        params[0].scalarParam.dataType   = QNN_DATATYPE_BOOL_8;
        params[0].scalarParam.bool8Value = 0u;
        params[1].paramType              = QNN_PARAMTYPE_SCALAR;
        params[1].name                   = "transpose_in1";
        params[1].scalarParam.dataType   = QNN_DATATYPE_BOOL_8;
        params[1].scalarParam.bool8Value = 1u;

        Qnn_Tensor_t op_in[2]  = { cg.t_x, w_for_mm };
        Qnn_Tensor_t op_out[1] = { cg.t_y };

        Qnn_OpConfig_t op {};
        op.version           = QNN_OPCONFIG_VERSION_1;
        op.v1.name           = cg.g_name;
        op.v1.packageName    = "qti.aisw";
        op.v1.typeName       = "MatMul";
        op.v1.numOfParams    = 2u;
        op.v1.params         = params;
        op.v1.numOfInputs    = 2u;
        op.v1.inputTensors   = op_in;
        op.v1.numOfOutputs   = 1u;
        op.v1.outputTensors  = op_out;

        if (api_.graphAddNode(cg.graph, op) != QNN_SUCCESS ||
            api_.graphFinalize(cg.graph, nullptr, nullptr) != QNN_SUCCESS) {
            return nullptr;
        }
        cg.used = true;
        ++stats_.graphs_compiled;
        return &cg;
    }

    CachedPairMatMulGraph* get_or_compile_pair_matmul_graph(
        uint32_t m_bkt, uint32_t na_dim, uint32_t nb_dim, uint32_t k_dim, HtpExecMode mode
    ) noexcept {
        for (uint32_t i = 0; i < kMaxCachedPairGraphs; ++i) {
            const auto& g = pair_graphs_[i];
            if (g.used && g.m_bucket == m_bkt && g.na_dim == na_dim &&
                g.nb_dim == nb_dim && g.k_dim == k_dim && g.mode == mode) {
                return &pair_graphs_[i];
            }
        }
        uint32_t slot = kMaxCachedPairGraphs;
        for (uint32_t i = 0; i < kMaxCachedPairGraphs; ++i) {
            if (!pair_graphs_[i].used) { slot = i; break; }
        }
        if (slot >= kMaxCachedPairGraphs) return nullptr;

        CachedPairMatMulGraph& cg = pair_graphs_[slot];
        cg = CachedPairMatMulGraph{};
        cg.m_bucket   = m_bkt;
        cg.na_dim     = na_dim;
        cg.nb_dim     = nb_dim;
        cg.k_dim      = k_dim;
        cg.mode       = mode;
        cg.dims_x[0]  = m_bkt;  cg.dims_x[1]  = k_dim;
        cg.dims_wa[0] = na_dim; cg.dims_wa[1] = k_dim;
        cg.dims_wb[0] = nb_dim; cg.dims_wb[1] = k_dim;
        cg.dims_ya[0] = m_bkt;  cg.dims_ya[1] = na_dim;
        cg.dims_yb[0] = m_bkt;  cg.dims_yb[1] = nb_dim;

        const char* mtag = (mode == HtpExecMode::FP16) ? "f16" : ((mode == HtpExecMode::W8A16) ? "w8a16" : "w8a8");
        std::snprintf(cg.g_name,   sizeof(cg.g_name),   "prt_mmp_%s_%ux%u_%ux%u_%u", mtag, m_bkt, na_dim, nb_dim, k_dim, slot);
        std::snprintf(cg.x_name,   sizeof(cg.x_name),   "px_%u",   slot);
        std::snprintf(cg.wa_name,  sizeof(cg.wa_name),  "pwa_%u",  slot);
        std::snprintf(cg.wb_name,  sizeof(cg.wb_name),  "pwb_%u",  slot);
        std::snprintf(cg.wad_name, sizeof(cg.wad_name), "pwad_%u", slot);
        std::snprintf(cg.wbd_name, sizeof(cg.wbd_name), "pwbd_%u", slot);
        std::snprintf(cg.ya_name,  sizeof(cg.ya_name),  "pya_%u",  slot);
        std::snprintf(cg.yb_name,  sizeof(cg.yb_name),  "pyb_%u",  slot);

        const bool hmx_fp16 = (mode != HtpExecMode::W8A8);
#if !defined(POCKETRT_WITH_QAIRT_SDK)
        QnnHtpGraph_CustomConfig_t htp_prec {};
        htp_prec.option    = QNN_HTP_GRAPH_CONFIG_OPTION_PRECISION;
        htp_prec.precision = QNN_PRECISION_FLOAT16;
        QnnHtpGraph_CustomConfig_t htp_opt {};
        htp_opt.option                        = QNN_HTP_GRAPH_CONFIG_OPTION_OPTIMIZATION;
        htp_opt.optimizationOption.type       = 1u;
        htp_opt.optimizationOption.floatValue = 2.0f;
        QnnGraph_Config_t g_cfg_prec {};
        g_cfg_prec.option       = QNN_GRAPH_CONFIG_OPTION_CUSTOM;
        g_cfg_prec.customConfig = &htp_prec;
        QnnGraph_Config_t g_cfg_opt {};
        g_cfg_opt.option       = QNN_GRAPH_CONFIG_OPTION_CUSTOM;
        g_cfg_opt.customConfig = &htp_opt;
        const void* g_cfgs_f16[] = { &g_cfg_prec, &g_cfg_opt, nullptr };
        const void* g_cfgs_q8[]  = { &g_cfg_opt, nullptr };
        const void** g_cfgs = hmx_fp16 ? g_cfgs_f16 : g_cfgs_q8;
#else
        (void)hmx_fp16;
        const void** g_cfgs = nullptr;
#endif
        if (api_.graphCreate(context_, cg.g_name, g_cfgs, &cg.graph) != QNN_SUCCESS || !cg.graph) {
            if (api_.graphCreate(context_, cg.g_name, nullptr, &cg.graph) != QNN_SUCCESS || !cg.graph) {
                return nullptr;
            }
        }

        const Qnn_DataType_t x_dt   = (mode == HtpExecMode::W8A8) ? QNN_DATATYPE_SFIXED_POINT_8 : QNN_DATATYPE_FLOAT_16;
        const Qnn_DataType_t w_dt   = (mode == HtpExecMode::FP16) ? QNN_DATATYPE_FLOAT_16 : QNN_DATATYPE_SFIXED_POINT_8;
        const Qnn_DataType_t out_dt = QNN_DATATYPE_FLOAT_16;
        const uint32_t base_id = 4096u + (slot + 1u) * 16u;
        cg.t_x  = make_tensor_v1(base_id + 1u, cg.x_name,  QNN_TENSOR_TYPE_APP_WRITE, x_dt,   cg.dims_x,  (x_dt == QNN_DATATYPE_SFIXED_POINT_8), kW8A8UnitScale);
        cg.t_wa = make_tensor_v1(base_id + 2u, cg.wa_name, QNN_TENSOR_TYPE_APP_WRITE, w_dt,   cg.dims_wa, (w_dt == QNN_DATATYPE_SFIXED_POINT_8), kW8A8UnitScale);
        cg.t_wb = make_tensor_v1(base_id + 3u, cg.wb_name, QNN_TENSOR_TYPE_APP_WRITE, w_dt,   cg.dims_wb, (w_dt == QNN_DATATYPE_SFIXED_POINT_8), kW8A8UnitScale);
        cg.t_ya = make_tensor_v1(base_id + 4u, cg.ya_name, QNN_TENSOR_TYPE_APP_READ,  out_dt, cg.dims_ya, false, 1.0f);
        cg.t_yb = make_tensor_v1(base_id + 5u, cg.yb_name, QNN_TENSOR_TYPE_APP_READ,  out_dt, cg.dims_yb, false, 1.0f);

        auto create_gt = [&](Qnn_Tensor_t& t) -> bool {
            if (api_.tensorCreateGraphTensor) return api_.tensorCreateGraphTensor(cg.graph, &t) == QNN_SUCCESS;
            return api_.tensorCreateContextTensor(context_, &t) == QNN_SUCCESS;
        };
        if (!create_gt(cg.t_x) || !create_gt(cg.t_wa) || !create_gt(cg.t_wb) ||
            !create_gt(cg.t_ya) || !create_gt(cg.t_yb)) {
            return nullptr;
        }

        Qnn_Tensor_t wa_for_mm = cg.t_wa;
        Qnn_Tensor_t wb_for_mm = cg.t_wb;
        if (mode == HtpExecMode::W8A16) {
            cg.t_wa_deq = make_tensor_v1(base_id + 6u, cg.wad_name, QNN_TENSOR_TYPE_NATIVE, QNN_DATATYPE_FLOAT_16, cg.dims_wa, false, 1.0f);
            cg.t_wb_deq = make_tensor_v1(base_id + 7u, cg.wbd_name, QNN_TENSOR_TYPE_NATIVE, QNN_DATATYPE_FLOAT_16, cg.dims_wb, false, 1.0f);
            if (!create_gt(cg.t_wa_deq) || !create_gt(cg.t_wb_deq)) return nullptr;

            auto add_dq = [&](const char* nm, Qnn_Tensor_t& tin, Qnn_Tensor_t& tout) -> bool {
                Qnn_Tensor_t dqi[1] = { tin };
                Qnn_Tensor_t dqo[1] = { tout };
                Qnn_OpConfig_t dqo_cfg {};
                dqo_cfg.version          = QNN_OPCONFIG_VERSION_1;
                dqo_cfg.v1.name          = nm;
                dqo_cfg.v1.packageName   = "qti.aisw";
                dqo_cfg.v1.typeName      = "Dequantize";
                dqo_cfg.v1.numOfInputs   = 1u;
                dqo_cfg.v1.inputTensors  = dqi;
                dqo_cfg.v1.numOfOutputs  = 1u;
                dqo_cfg.v1.outputTensors = dqo;
                return api_.graphAddNode(cg.graph, dqo_cfg) == QNN_SUCCESS;
            };
            if (!add_dq("dq_wa_node", cg.t_wa, cg.t_wa_deq) ||
                !add_dq("dq_wb_node", cg.t_wb, cg.t_wb_deq)) {
                return nullptr;
            }
            wa_for_mm = cg.t_wa_deq;
            wb_for_mm = cg.t_wb_deq;
        }

        Qnn_Param_t params_a[2] {};
        params_a[0].paramType = QNN_PARAMTYPE_SCALAR; params_a[0].name = "transpose_in0";
        params_a[0].scalarParam.dataType = QNN_DATATYPE_BOOL_8; params_a[0].scalarParam.bool8Value = 0u;
        params_a[1].paramType = QNN_PARAMTYPE_SCALAR; params_a[1].name = "transpose_in1";
        params_a[1].scalarParam.dataType = QNN_DATATYPE_BOOL_8; params_a[1].scalarParam.bool8Value = 1u;

        Qnn_Param_t params_b[2] = { params_a[0], params_a[1] };

        Qnn_Tensor_t ina[2] = { cg.t_x, wa_for_mm };
        Qnn_Tensor_t outa[1] = { cg.t_ya };
        Qnn_OpConfig_t opa {};
        opa.version = QNN_OPCONFIG_VERSION_1;
        opa.v1.name = "mm_a_node"; opa.v1.packageName = "qti.aisw"; opa.v1.typeName = "MatMul";
        opa.v1.numOfParams = 2u; opa.v1.params = params_a;
        opa.v1.numOfInputs = 2u; opa.v1.inputTensors = ina;
        opa.v1.numOfOutputs = 1u; opa.v1.outputTensors = outa;

        Qnn_Tensor_t inb[2] = { cg.t_x, wb_for_mm };
        Qnn_Tensor_t outb[1] = { cg.t_yb };
        Qnn_OpConfig_t opb {};
        opb.version = QNN_OPCONFIG_VERSION_1;
        opb.v1.name = "mm_b_node"; opb.v1.packageName = "qti.aisw"; opb.v1.typeName = "MatMul";
        opb.v1.numOfParams = 2u; opb.v1.params = params_b;
        opb.v1.numOfInputs = 2u; opb.v1.inputTensors = inb;
        opb.v1.numOfOutputs = 1u; opb.v1.outputTensors = outb;

        if (api_.graphAddNode(cg.graph, opa) != QNN_SUCCESS ||
            api_.graphAddNode(cg.graph, opb) != QNN_SUCCESS ||
            api_.graphFinalize(cg.graph, nullptr, nullptr) != QNN_SUCCESS) {
            return nullptr;
        }
        cg.used = true;
        ++stats_.graphs_compiled;
        return &cg;
    }

    QnnDynamicApi                     api_ {};
    Qnn_BackendHandle_t               backend_       = nullptr;
    Qnn_DeviceHandle_t                device_        = nullptr;
    Qnn_ContextHandle_t               context_       = nullptr;
    QnnHtpDevice_PerfInfrastructure_t perf_infra_    {};
    uint32_t                          power_cfg_id_  = 0;
    bool                              has_power_cfg_ = false;
    bool                              initialized_   = false;
    bool                              prefer_fp16_   = false;
    bool                              w8a16_mode_    = false;
    uint32_t                          htp_arch_      = PRT_QNN_HTP_V73;
    uint32_t                          route_flags_   = 0;
    uint64_t                          window_cap_bytes_ = 0;

    RpcDmaBuffer                      act_in_dma_    {};
    RpcDmaBuffer                      act_out_dma_   {};
    RpcDmaBuffer                      act_out_b_dma_ {};
    WeightLruSlot                     slots_[kMaxWeightSlots] {};
    uint32_t                          num_slots_         = 0;
    size_t                            slot_bytes_        = 0;
    uint32_t                          max_rows_per_slot_ = 0;
    uint64_t                          touch_clock_       = 0;

    CachedMatMulGraph                 graphs_[kMaxCachedGraphs] {};
    CachedPairMatMulGraph             pair_graphs_[kMaxCachedPairGraphs] {};
    float                             act_amax_[64] = {0.0f};
    float*                            dequant_row_   = nullptr;
    float*                            row_amax_slab_ = nullptr;

    uint32_t                          moe_max_batch_       = 0;
    uint32_t                          moe_inter_cap_elems_ = 0;
    float*                            moe_workspace_       = nullptr;
    float*                            moe_x_gather_        = nullptr;
    float*                            moe_gu_buf_          = nullptr;
    float*                            moe_act_buf_         = nullptr;
    float*                            moe_down_buf_        = nullptr;

    PrtQnnLlmDebugStats               stats_ {};
};

QnnHtpLlmOperatorEngine g_qnn_llm;
std::mutex              g_qnn_llm_mu;

} // namespace

extern "C" QNN_PLUGIN_EXPORT int prt_qnn_llm_init(
    const char*         config_or_bin_path,
    uint64_t            max_fastrpc_bytes,
    prt_qnn_llm_caps_t* out_caps
) {
    std::lock_guard<std::mutex> lk(g_qnn_llm_mu);
    return g_qnn_llm.init(config_or_bin_path, max_fastrpc_bytes, out_caps);
}

extern "C" QNN_PLUGIN_EXPORT int prt_qnn_llm_register_weights(
    const void* mmap_base,
    size_t      mmap_bytes,
    uint32_t    map_mode,
    uint64_t    max_fastrpc_window_bytes
) {
    std::lock_guard<std::mutex> lk(g_qnn_llm_mu);
    return g_qnn_llm.register_weights(mmap_base, mmap_bytes, map_mode, max_fastrpc_window_bytes);
}

extern "C" QNN_PLUGIN_EXPORT int prt_qnn_llm_matmul(
    uint32_t    ggml_type,
    const void* w_data,
    const float* x,
    float*      y,
    uint32_t    batch_m,
    uint32_t    out_dim,
    uint32_t    in_dim
) {
    std::lock_guard<std::mutex> lk(g_qnn_llm_mu);
    return g_qnn_llm.matmul(ggml_type, w_data, x, y, batch_m, out_dim, in_dim);
}

extern "C" QNN_PLUGIN_EXPORT int prt_qnn_llm_matmul_pair(
    uint32_t     ggml_type,
    const void*  w_a,
    const void*  w_b,
    const float* x,
    float*       y_a,
    float*       y_b,
    uint32_t     batch_m,
    uint32_t     out_a,
    uint32_t     out_b,
    uint32_t     in_dim
) {
    std::lock_guard<std::mutex> lk(g_qnn_llm_mu);
    return g_qnn_llm.matmul_pair(ggml_type, w_a, w_b, x, y_a, y_b, batch_m, out_a, out_b, in_dim);
}

extern "C" QNN_PLUGIN_EXPORT int prt_qnn_llm_moe_routed(
    const prt_qnn_moe_routed_desc_t* desc,
    const float*                     x_in,
    float*                           y_accum
) {
    std::lock_guard<std::mutex> lk(g_qnn_llm_mu);
    return g_qnn_llm.moe_routed(desc, x_in, y_accum);
}

extern "C" QNN_PLUGIN_EXPORT void prt_qnn_llm_shutdown(void) {
    std::lock_guard<std::mutex> lk(g_qnn_llm_mu);
    g_qnn_llm.shutdown();
}

extern "C" QNN_PLUGIN_EXPORT void prt_qnn_llm_get_debug_stats(PrtQnnLlmDebugStats* out_stats) {
    std::lock_guard<std::mutex> lk(g_qnn_llm_mu);
    g_qnn_llm.get_debug_stats(out_stats);
}

#endif // POCKETRT_QNN_MOCK_TEST
