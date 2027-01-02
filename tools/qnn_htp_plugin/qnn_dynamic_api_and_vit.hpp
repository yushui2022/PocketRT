// Internal QNN dynamic loader & v1 ViT plugin entrypoints included by `pocketrt_qnn_htp_wrapper.cpp`.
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

