/*
 * Synthetic Qualcomm QNN HTP (`libQnnHtp.so`) + FastRPC ION (`libcdsprpc.so`) Provider for CI Verification
 *
 * Implements the clean-room `backends/qnn_plugin/qnn_minimal_abi.h` entrypoints so host CI can dynamically
 * load the real production `libpocketrt_qnn.{dylib,so}` operator module and verify:
 *   1. `rpcmem_alloc` / `rpcmem_to_fd` / `rpcmem_free` segmented DMA-BUF slot budget enforcement
 *   2. `QnnMem_register` (`QNN_MEM_TYPE_ION`) -> `QNN_TENSORMEMTYPE_MEMHANDLE` zero-copy binding
 *   3. `QnnGraph_addNode` (`qti.aisw::MatMul`, `transpose_in0=0, transpose_in1=1`) & DCVS v3 `BURST` vote
 *   4. True `SFIXED_POINT_8` (`W8A8`) & `FLOAT_16` (`FP16`) `QnnGraph_execute` numerical parity
 *   5. Strictly 0 heap allocations during `QnnMem_register` / `QnnGraph_execute` (for `DecodeAllocationTracker`).
 */

#include "../../backends/qnn_plugin/qnn_minimal_abi.h"
#include "../../core/internal/quant_types.hpp"

#include <cstdlib>
#include <cstring>

#if defined(_WIN32)
#  define FAKE_QNN_EXPORT __declspec(dllexport)
#else
#  define FAKE_QNN_EXPORT __attribute__((visibility("default")))
#endif

namespace {

struct FakeRpcBlock {
    bool   active = false;
    void*  ptr    = nullptr;
    size_t bytes  = 0;
    int    fd     = -1;
};

struct FakeMemReg {
    bool           active = false;
    void*          ptr    = nullptr;
    size_t         bytes  = 0;
    int            fd     = -1;
    uint32_t       d0     = 0;
    uint32_t       d1     = 0;
    Qnn_DataType_t dtype  = QNN_DATATYPE_UNDEFINED;
};

struct FakeDequantNode {
    uint32_t src_id    = 0;
    uint32_t dst_id    = 0;
    float    src_scale = 1.0f;
};

struct FakeMmNode {
    uint32_t       in0_id    = 0;
    uint32_t       in1_id    = 0;
    uint32_t       out_id    = 0;
    uint32_t       m         = 0;
    uint32_t       n         = 0;
    uint32_t       k         = 0;
    Qnn_DataType_t in0_dt    = QNN_DATATYPE_UNDEFINED;
    Qnn_DataType_t in1_dt    = QNN_DATATYPE_UNDEFINED;
    Qnn_DataType_t out_dt    = QNN_DATATYPE_FLOAT_32;
    float          in_scale  = 1.0f;
    float          out_scale = 1.0f;
};

struct FakeMatMulGraph {
    bool            used      = false;
    bool            finalized = false;
    uint32_t        num_dq    = 0;
    uint32_t        num_mm    = 0;
    FakeDequantNode dq[2]     {};
    FakeMmNode      mm[2]     {};

    void reset() noexcept {
        used      = false;
        finalized = false;
        num_dq    = 0;
        num_mm    = 0;
    }
};

constexpr uint32_t kMaxRpcBlocks = 128u;
constexpr uint32_t kMaxMemRegs   = 256u;
constexpr uint32_t kMaxGraphs    = 128u;

FakeRpcBlock    g_rpc[kMaxRpcBlocks] {};
FakeMemReg      g_mem[kMaxMemRegs] {};
FakeMatMulGraph g_graphs[kMaxGraphs] {};
uint32_t        g_dcvs_burst_votes = 0;
uint32_t        g_memhandle_execs  = 0;
uint32_t        g_provider_queries = 0;

Qnn_ErrorHandle_t fake_create_power_id(uint32_t, uint32_t, uint32_t* out_id) {
    if (!out_id) return 1;
    *out_id = 77u;
    return QNN_SUCCESS;
}

Qnn_ErrorHandle_t fake_destroy_power_id(uint32_t id) {
    return (id == 77u) ? QNN_SUCCESS : 1;
}

Qnn_ErrorHandle_t fake_set_power_cfg(uint32_t id, const QnnHtpPerfInfrastructure_PowerConfig_t** cfgs) {
    if (id != 77u || !cfgs || !cfgs[0]) return 1;
    if (cfgs[0]->option == QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_V3 &&
        cfgs[0]->dcvsV3Config.powerMode == QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_BURST) {
        ++g_dcvs_burst_votes;
    }
    return QNN_SUCCESS;
}

QnnHtpDevice_Infrastructure_t g_htp_infra = [] {
    QnnHtpDevice_Infrastructure_t inf {};
    inf.infraType = QNN_HTP_DEVICE_INFRASTRUCTURE_TYPE_PERF;
    inf.perfInfra.createPowerConfigId  = &fake_create_power_id;
    inf.perfInfra.destroyPowerConfigId = &fake_destroy_power_id;
    inf.perfInfra.setPowerConfig       = &fake_set_power_cfg;
    return inf;
}();

const void* resolve_tensor_ptr(const Qnn_Tensor_t& t, bool& used_memhandle) noexcept {
    if (t.v1.memType == QNN_TENSORMEMTYPE_MEMHANDLE && t.v1.memHandle) {
        auto* mr = static_cast<const FakeMemReg*>(t.v1.memHandle);
        if (mr->active && mr->ptr) {
            used_memhandle = true;
            return mr->ptr;
        }
        return nullptr;
    }
    if (t.v1.memType == QNN_TENSORMEMTYPE_RAW) {
        used_memhandle = false;
        return t.v1.clientBuf.data;
    }
    return nullptr;
}

} // namespace

extern "C" {

// ── FastRPC `rpcmem` Exports ────────────────────────────────────────────────
FAKE_QNN_EXPORT void rpcmem_init(void) {}
FAKE_QNN_EXPORT void rpcmem_deinit(void) {}

FAKE_QNN_EXPORT void* rpcmem_alloc(int heapid, uint32_t flags, int size) {
    (void)heapid;
    (void)flags;
    if (size <= 0) return nullptr;
    for (uint32_t i = 0; i < kMaxRpcBlocks; ++i) {
        if (!g_rpc[i].active) {
            void* p = nullptr;
            if (::posix_memalign(&p, 64, static_cast<size_t>(size)) != 0 || !p) return nullptr;
            std::memset(p, 0, static_cast<size_t>(size));
            g_rpc[i].active = true;
            g_rpc[i].ptr    = p;
            g_rpc[i].bytes  = static_cast<size_t>(size);
            g_rpc[i].fd     = 1000 + static_cast<int>(i);
            return p;
        }
    }
    return nullptr;
}

FAKE_QNN_EXPORT int rpcmem_to_fd(void* po) {
    if (!po) return -1;
    for (uint32_t i = 0; i < kMaxRpcBlocks; ++i) {
        if (g_rpc[i].active && g_rpc[i].ptr == po) return g_rpc[i].fd;
    }
    return -1;
}

FAKE_QNN_EXPORT void rpcmem_free(void* po) {
    if (!po) return;
    for (uint32_t i = 0; i < kMaxRpcBlocks; ++i) {
        if (g_rpc[i].active && g_rpc[i].ptr == po) {
            std::free(g_rpc[i].ptr);
            g_rpc[i] = FakeRpcBlock{};
            return;
        }
    }
}

// ── Core QNN HTP Exports ────────────────────────────────────────────────────
FAKE_QNN_EXPORT Qnn_ErrorHandle_t QnnBackend_create(Qnn_LogHandle_t, const void**, Qnn_BackendHandle_t* out) {
    if (!out) return 1;
    *out = reinterpret_cast<Qnn_BackendHandle_t>(0xB001ULL);
    g_dcvs_burst_votes = 0;
    g_memhandle_execs  = 0;
    for (auto& g : g_graphs) g.reset();
    for (auto& m : g_mem)    m = FakeMemReg{};
    return QNN_SUCCESS;
}

FAKE_QNN_EXPORT Qnn_ErrorHandle_t QnnBackend_free(Qnn_BackendHandle_t) { return QNN_SUCCESS; }

FAKE_QNN_EXPORT Qnn_ErrorHandle_t QnnDevice_create(Qnn_LogHandle_t, const void**, Qnn_DeviceHandle_t* out) {
    if (!out) return 1;
    *out = reinterpret_cast<Qnn_DeviceHandle_t>(0xD001ULL);
    return QNN_SUCCESS;
}

FAKE_QNN_EXPORT Qnn_ErrorHandle_t QnnDevice_free(Qnn_DeviceHandle_t) { return QNN_SUCCESS; }

FAKE_QNN_EXPORT Qnn_ErrorHandle_t QnnDevice_getInfrastructure(QnnDevice_Infrastructure_t* out) {
    if (!out) return 1;
    *out = reinterpret_cast<QnnDevice_Infrastructure_t>(&g_htp_infra);
    return QNN_SUCCESS;
}

FAKE_QNN_EXPORT Qnn_ErrorHandle_t QnnContext_create(Qnn_BackendHandle_t, Qnn_DeviceHandle_t, const void**, Qnn_ContextHandle_t* out) {
    if (!out) return 1;
    *out = reinterpret_cast<Qnn_ContextHandle_t>(0xC001ULL);
    return QNN_SUCCESS;
}

FAKE_QNN_EXPORT Qnn_ErrorHandle_t QnnContext_free(Qnn_ContextHandle_t, Qnn_ProfileHandle_t) {
    for (auto& g : g_graphs) g.reset();
    return QNN_SUCCESS;
}

FAKE_QNN_EXPORT Qnn_ErrorHandle_t QnnMem_register(
    Qnn_ContextHandle_t,
    const Qnn_MemDescriptor_t* descs,
    uint32_t num_descs,
    Qnn_MemHandle_t* out_handles
) {
    if (!descs || !out_handles || num_descs == 0) return 1;
    for (uint32_t d = 0; d < num_descs; ++d) {
        if (descs[d].memType != QNN_MEM_TYPE_ION || descs[d].memShape.numDim != 2u || !descs[d].memShape.dimSize) {
            return 2;
        }
        const int fd = descs[d].ionInfo.fd;
        const FakeRpcBlock* blk = nullptr;
        for (uint32_t i = 0; i < kMaxRpcBlocks; ++i) {
            if (g_rpc[i].active && g_rpc[i].fd == fd) { blk = &g_rpc[i]; break; }
        }
        if (!blk) return 3;

        FakeMemReg* slot = nullptr;
        for (uint32_t i = 0; i < kMaxMemRegs; ++i) {
            if (!g_mem[i].active) { slot = &g_mem[i]; break; }
        }
        if (!slot) return 4;
        slot->active = true;
        slot->ptr    = blk->ptr;
        slot->bytes  = blk->bytes;
        slot->fd     = fd;
        slot->d0     = descs[d].memShape.dimSize[0];
        slot->d1     = descs[d].memShape.dimSize[1];
        slot->dtype  = descs[d].dataType;
        out_handles[d] = reinterpret_cast<Qnn_MemHandle_t>(slot);
    }
    return QNN_SUCCESS;
}

FAKE_QNN_EXPORT Qnn_ErrorHandle_t QnnMem_deRegister(const Qnn_MemHandle_t* handles, uint32_t num_handles) {
    if (!handles) return 1;
    for (uint32_t i = 0; i < num_handles; ++i) {
        if (handles[i]) {
            auto* slot = static_cast<FakeMemReg*>(handles[i]);
            *slot = FakeMemReg{};
        }
    }
    return QNN_SUCCESS;
}

FAKE_QNN_EXPORT Qnn_ErrorHandle_t QnnGraph_create(Qnn_ContextHandle_t, const char*, const void**, Qnn_GraphHandle_t* out) {
    if (!out) return 1;
    for (uint32_t i = 0; i < kMaxGraphs; ++i) {
        if (!g_graphs[i].used) {
            g_graphs[i].reset();
            g_graphs[i].used = true;
            *out = reinterpret_cast<Qnn_GraphHandle_t>(&g_graphs[i]);
            return QNN_SUCCESS;
        }
    }
    return 2;
}

FAKE_QNN_EXPORT Qnn_ErrorHandle_t QnnTensor_createGraphTensor(Qnn_GraphHandle_t, Qnn_Tensor_t* t) {
    return (t && t->version == QNN_TENSOR_VERSION_1) ? QNN_SUCCESS : 1;
}

FAKE_QNN_EXPORT Qnn_ErrorHandle_t QnnTensor_createContextTensor(Qnn_ContextHandle_t, Qnn_Tensor_t* t) {
    return (t && t->version == QNN_TENSOR_VERSION_1) ? QNN_SUCCESS : 1;
}

FAKE_QNN_EXPORT Qnn_ErrorHandle_t QnnGraph_addNode(Qnn_GraphHandle_t gh, Qnn_OpConfig_t op) {
    auto* g = static_cast<FakeMatMulGraph*>(gh);
    if (!g || !g->used || op.version != QNN_OPCONFIG_VERSION_1) return 1;
    if (!op.v1.packageName || std::strcmp(op.v1.packageName, "qti.aisw") != 0) return 2;
    if (!op.v1.typeName) return 3;

    if (std::strcmp(op.v1.typeName, "Dequantize") == 0) {
        if (op.v1.numOfInputs != 1u || op.v1.numOfOutputs != 1u || g->num_dq >= 2u) return 4;
        const auto& tin  = op.v1.inputTensors[0].v1;
        const auto& tout = op.v1.outputTensors[0].v1;
        if (tin.dataType != QNN_DATATYPE_SFIXED_POINT_8 || tout.dataType != QNN_DATATYPE_FLOAT_16) return 5;
        auto& dq = g->dq[g->num_dq++];
        dq.src_id    = tin.id;
        dq.dst_id    = tout.id;
        dq.src_scale = tin.quantizeParams.scaleOffsetEncoding.scale;
        if (dq.src_scale <= 0.0f) dq.src_scale = 1.0f;
        return QNN_SUCCESS;
    }

    if (std::strcmp(op.v1.typeName, "MatMul") != 0) return 3;
    if (op.v1.numOfInputs != 2u || op.v1.numOfOutputs != 1u || op.v1.numOfParams != 2u || g->num_mm >= 2u) return 4;

    bool tr0 = true, tr1 = false;
    for (uint32_t p = 0; p < 2u; ++p) {
        if (std::strcmp(op.v1.params[p].name, "transpose_in0") == 0) tr0 = (op.v1.params[p].scalarParam.bool8Value != 0);
        if (std::strcmp(op.v1.params[p].name, "transpose_in1") == 0) tr1 = (op.v1.params[p].scalarParam.bool8Value != 0);
    }
    if (tr0 || !tr1) return 5;

    const auto& tx = op.v1.inputTensors[0].v1;
    const auto& tw = op.v1.inputTensors[1].v1;
    const auto& ty = op.v1.outputTensors[0].v1;
    if (tx.rank != 2u || tw.rank != 2u || ty.rank != 2u || tx.dataType != tw.dataType) return 6;
    if (tx.dimensions[1] != tw.dimensions[1] || ty.dimensions[0] != tx.dimensions[0] || ty.dimensions[1] != tw.dimensions[0]) {
        return 7;
    }
    auto& mn = g->mm[g->num_mm++];
    mn.in0_id = tx.id;
    mn.in1_id = tw.id;
    mn.out_id = ty.id;
    mn.m      = tx.dimensions[0];
    mn.n      = tw.dimensions[0];
    mn.k      = tx.dimensions[1];
    mn.in0_dt = tx.dataType;
    mn.in1_dt = tw.dataType;
    mn.out_dt = ty.dataType;
    if (tx.dataType == QNN_DATATYPE_SFIXED_POINT_8) {
        mn.in_scale = tx.quantizeParams.scaleOffsetEncoding.scale * tw.quantizeParams.scaleOffsetEncoding.scale;
    } else {
        mn.in_scale = 1.0f;
    }
    if (ty.dataType == QNN_DATATYPE_SFIXED_POINT_16 || ty.dataType == QNN_DATATYPE_SFIXED_POINT_8) {
        mn.out_scale = ty.quantizeParams.scaleOffsetEncoding.scale;
        if (mn.out_scale <= 0.0f) mn.out_scale = 1.0f;
    } else {
        mn.out_scale = 1.0f;
    }
    return QNN_SUCCESS;
}

FAKE_QNN_EXPORT Qnn_ErrorHandle_t QnnGraph_finalize(Qnn_GraphHandle_t gh, Qnn_ProfileHandle_t, Qnn_SignalHandle_t) {
    auto* g = static_cast<FakeMatMulGraph*>(gh);
    if (!g || !g->used || g->num_mm == 0u) return 1;
    g->finalized = true;
    return QNN_SUCCESS;
}

FAKE_QNN_EXPORT Qnn_ErrorHandle_t QnnGraph_execute(
    Qnn_GraphHandle_t gh,
    const Qnn_Tensor_t* inputs,
    uint32_t numInputs,
    Qnn_Tensor_t* outputs,
    uint32_t numOutputs,
    Qnn_ProfileHandle_t,
    Qnn_SignalHandle_t
) {
    const auto* g = static_cast<const FakeMatMulGraph*>(gh);
    if (!g || !g->finalized || numInputs < 2u || numOutputs < 1u || numOutputs != g->num_mm || !inputs || !outputs) {
        return 1;
    }

    auto find_in_by_id = [&](uint32_t tid, bool& mh_out) -> const void* {
        for (uint32_t i = 0; i < numInputs; ++i) {
            if (inputs[i].v1.id == tid) return resolve_tensor_ptr(inputs[i], mh_out);
        }
        return nullptr;
    };
    auto find_out_by_id = [&](uint32_t tid, bool& mh_out) -> void* {
        for (uint32_t i = 0; i < numOutputs; ++i) {
            if (outputs[i].v1.id == tid) return const_cast<void*>(resolve_tensor_ptr(outputs[i], mh_out));
        }
        return nullptr;
    };

    bool all_mh = true;
    for (uint32_t i = 0; i < numInputs; ++i) {
        bool mh = false;
        if (!resolve_tensor_ptr(inputs[i], mh)) return 2;
        all_mh = all_mh && mh;
    }
    for (uint32_t i = 0; i < numOutputs; ++i) {
        bool mh = false;
        if (!resolve_tensor_ptr(outputs[i], mh)) return 2;
        all_mh = all_mh && mh;
    }
    if (all_mh) ++g_memhandle_execs;

    for (uint32_t mi = 0; mi < g->num_mm; ++mi) {
        const auto& mn = g->mm[mi];
        bool dummy = false;
        const void* px = find_in_by_id(mn.in0_id, dummy);
        void*       py = find_out_by_id(mn.out_id, dummy);
        if (!px || !py) return 2;

        // Check if `mn.in1_id` comes directly from a graph input or from a `qti.aisw::Dequantize` node (`W8A16`)!
        const void* pw_direct = find_in_by_id(mn.in1_id, dummy);
        const void* pw_deq_s8 = nullptr;
        float       deq_scale = 1.0f;
        if (!pw_direct) {
            for (uint32_t di = 0; di < g->num_dq; ++di) {
                if (g->dq[di].dst_id == mn.in1_id) {
                    pw_deq_s8 = find_in_by_id(g->dq[di].src_id, dummy);
                    deq_scale = g->dq[di].src_scale;
                    break;
                }
            }
        }
        if (!pw_direct && !pw_deq_s8) return 2;

        auto write_out = [&](size_t idx, float val) noexcept {
            if (mn.out_dt == QNN_DATATYPE_FLOAT_16) {
                static_cast<uint16_t*>(py)[idx] = pocketrt::fp32_to_fp16(val);
            } else if (mn.out_dt == QNN_DATATYPE_SFIXED_POINT_16) {
                float q = val / mn.out_scale;
                if (q > 32767.0f) q = 32767.0f;
                if (q < -32767.0f) q = -32767.0f;
                int32_t qi = static_cast<int32_t>(q >= 0.0f ? (q + 0.5f) : (q - 0.5f));
                static_cast<int16_t*>(py)[idx] = static_cast<int16_t>(qi);
            } else {
                static_cast<float*>(py)[idx] = val;
            }
        };

        if (mn.in0_dt == QNN_DATATYPE_SFIXED_POINT_8 && pw_direct) {
            const auto* x8 = static_cast<const int8_t*>(px);
            const auto* w8 = static_cast<const int8_t*>(pw_direct);
            const float sc = mn.in_scale;
            for (uint32_t m = 0; m < mn.m; ++m) {
                const int8_t* xm = x8 + static_cast<size_t>(m) * mn.k;
                const size_t row_off = static_cast<size_t>(m) * mn.n;
                for (uint32_t n = 0; n < mn.n; ++n) {
                    const int8_t* wn = w8 + static_cast<size_t>(n) * mn.k;
                    int32_t acc = 0;
                    for (uint32_t k = 0; k < mn.k; ++k) {
                        acc += static_cast<int32_t>(xm[k]) * static_cast<int32_t>(wn[k]);
                    }
                    write_out(row_off + n, static_cast<float>(acc) * sc);
                }
            }
        } else if (mn.in0_dt == QNN_DATATYPE_FLOAT_16 && pw_direct) {
            const auto* x16 = static_cast<const uint16_t*>(px);
            const auto* w16 = static_cast<const uint16_t*>(pw_direct);
            for (uint32_t m = 0; m < mn.m; ++m) {
                const uint16_t* xm = x16 + static_cast<size_t>(m) * mn.k;
                const size_t row_off = static_cast<size_t>(m) * mn.n;
                for (uint32_t n = 0; n < mn.n; ++n) {
                    const uint16_t* wn = w16 + static_cast<size_t>(n) * mn.k;
                    float acc = 0.0f;
                    for (uint32_t k = 0; k < mn.k; ++k) {
                        acc += pocketrt::fp16_to_fp32(xm[k]) * pocketrt::fp16_to_fp32(wn[k]);
                    }
                    write_out(row_off + n, acc);
                }
            }
        } else if (mn.in0_dt == QNN_DATATYPE_FLOAT_16 && pw_deq_s8) {
            // `W8A16` on-DSP fused `Dequantize(S8 -> FP16) + MatMul(FP16)` execution!
            const auto* x16 = static_cast<const uint16_t*>(px);
            const auto* w8  = static_cast<const int8_t*>(pw_deq_s8);
            for (uint32_t m = 0; m < mn.m; ++m) {
                const uint16_t* xm = x16 + static_cast<size_t>(m) * mn.k;
                const size_t row_off = static_cast<size_t>(m) * mn.n;
                for (uint32_t n = 0; n < mn.n; ++n) {
                    const int8_t* wn = w8 + static_cast<size_t>(n) * mn.k;
                    float acc = 0.0f;
                    for (uint32_t k = 0; k < mn.k; ++k) {
                        const uint16_t w_h = pocketrt::fp32_to_fp16(static_cast<float>(wn[k]) * deq_scale);
                        acc += pocketrt::fp16_to_fp32(xm[k]) * pocketrt::fp16_to_fp32(w_h);
                    }
                    write_out(row_off + n, acc);
                }
            }
        } else {
            return 3;
        }
    }
    return QNN_SUCCESS;
}

FAKE_QNN_EXPORT uint32_t fake_qnn_get_memhandle_execs(void) { return g_memhandle_execs; }
FAKE_QNN_EXPORT uint32_t fake_qnn_get_dcvs_burst_votes(void) { return g_dcvs_burst_votes; }
FAKE_QNN_EXPORT uint32_t fake_qnn_get_provider_queries(void) { return g_provider_queries; }

FAKE_QNN_EXPORT Qnn_ErrorHandle_t QnnInterface_getProviders(
    const QnnInterface_t*** providerList,
    uint32_t* numProviders
) {
    if (!providerList || !numProviders) return 1;
    static QnnInterface_t s_fake_provider = [] {
        QnnInterface_t p {};
        p.backendId                        = 6u; // QNN_BACKEND_ID_HTP
        p.providerName                     = "HTP_QTI_AISW";
        p.apiVersion.coreApiVersion        = { 2u, 28u, 0u };
        p.apiVersion.backendApiVersion     = { 5u, 34u, 0u };
        p.v2.backendCreate                 = &QnnBackend_create;
        p.v2.backendFree                   = &QnnBackend_free;
        p.v2.contextCreate                 = &QnnContext_create;
        p.v2.contextFree                   = &QnnContext_free;
        p.v2.graphCreate                   = &QnnGraph_create;
        p.v2.graphAddNode                  = &QnnGraph_addNode;
        p.v2.graphFinalize                 = &QnnGraph_finalize;
        p.v2.graphExecute                  = &QnnGraph_execute;
        p.v2.tensorCreateContextTensor     = &QnnTensor_createContextTensor;
        p.v2.tensorCreateGraphTensor       = &QnnTensor_createGraphTensor;
        p.v2.memRegister                   = &QnnMem_register;
        p.v2.memDeRegister                 = &QnnMem_deRegister;
        p.v2.deviceGetInfrastructure       = &QnnDevice_getInfrastructure;
        p.v2.deviceCreate                  = &QnnDevice_create;
        p.v2.deviceFree                    = &QnnDevice_free;
        return p;
    }();
    uint32_t maj = 2u, min = 28u;
    if (const char* em = std::getenv("POCKETRT_FAKE_QNN_MAJOR")) maj = static_cast<uint32_t>(std::strtoul(em, nullptr, 10));
    if (const char* en = std::getenv("POCKETRT_FAKE_QNN_MINOR")) min = static_cast<uint32_t>(std::strtoul(en, nullptr, 10));
    s_fake_provider.apiVersion.coreApiVersion.major = maj;
    s_fake_provider.apiVersion.coreApiVersion.minor = min;
    static const QnnInterface_t* kProviderArray[1] = { &s_fake_provider };
    ++g_provider_queries;
    *providerList = kProviderArray;
    *numProviders = 1u;
    return QNN_SUCCESS;
}

} // extern "C"
