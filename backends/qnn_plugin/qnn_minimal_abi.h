/*
 * Clean-Room Minimal Qualcomm QNN v2.x & FastRPC `rpcmem` C ABI Declarations (MIT License)
 *
 * Enables compiling `libpocketrt_qnn.so` out-of-the-box using only the standard Android NDK
 * (or host Clang/GCC for CI provider verification) with ZERO proprietary SDK headers required.
 * At runtime on Snapdragon Android devices, `libpocketrt_qnn.so` dynamically resolves symbols
 * via `dlopen("libQnnHtp.so")`, `dlopen("libQnnSystem.so")`, and `dlopen("libcdsprpc.so")`.
 */
#ifndef POCKET_RT_QNN_MINIMAL_ABI_H
#define POCKET_RT_QNN_MINIMAL_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ── 1. FastRPC Shared ION / DMA-BUF Allocator (`libcdsprpc.so`) ─────────── */
#ifndef RPCMEM_HEAP_ID_SYSTEM
#  define RPCMEM_HEAP_ID_SYSTEM 25
#endif
#ifndef RPCMEM_DEFAULT_FLAGS
#  define RPCMEM_DEFAULT_FLAGS  1u
#endif

typedef void  (*prt_rpcmem_init_fn)(void);
typedef void  (*prt_rpcmem_deinit_fn)(void);
typedef void* (*prt_rpcmem_alloc_fn)(int heapid, uint32_t flags, int size);
typedef void  (*prt_rpcmem_free_fn)(void* po);
typedef int   (*prt_rpcmem_to_fd_fn)(void* po);

/* ── 2. Core QNN Handles & Status Codes ──────────────────────────────────── */
#define QNN_SUCCESS 0ULL

typedef uint64_t Qnn_ErrorHandle_t;
typedef uint64_t Qnn_ContextBinarySize_t;

typedef void* Qnn_BackendHandle_t;
typedef void* Qnn_DeviceHandle_t;
typedef void* Qnn_ContextHandle_t;
typedef void* Qnn_GraphHandle_t;
typedef void* Qnn_ProfileHandle_t;
typedef void* Qnn_SignalHandle_t;
typedef void* Qnn_LogHandle_t;
typedef void* Qnn_MemHandle_t;
typedef void* QnnDevice_Infrastructure_t;
typedef void* QnnSystemContext_Handle_t;

/* ── 3. QNN Data Types, Quantization & Tensor Descriptors ────────────────── */
typedef enum {
    QNN_DEFINITION_IMPL_GENERATED = 0,
    QNN_DEFINITION_DEFINED        = 1,
    QNN_DEFINITION_UNDEFINED      = 0x7FFFFFFF
} Qnn_Definition_t;

typedef enum {
    QNN_DATATYPE_INT_8           = 0x0008,
    QNN_DATATYPE_INT_16          = 0x0016,
    QNN_DATATYPE_INT_32          = 0x0032,
    QNN_DATATYPE_INT_64          = 0x0064,
    QNN_DATATYPE_UINT_8          = 0x0108,
    QNN_DATATYPE_UINT_16         = 0x0116,
    QNN_DATATYPE_UINT_32         = 0x0132,
    QNN_DATATYPE_UINT_64         = 0x0164,
    QNN_DATATYPE_FLOAT_16        = 0x0216,
    QNN_DATATYPE_FLOAT_32        = 0x0232,
    QNN_DATATYPE_SFIXED_POINT_8  = 0x0308,
    QNN_DATATYPE_SFIXED_POINT_16 = 0x0316,
    QNN_DATATYPE_SFIXED_POINT_32 = 0x0332,
    QNN_DATATYPE_UFIXED_POINT_8  = 0x0408,
    QNN_DATATYPE_UFIXED_POINT_16 = 0x0416,
    QNN_DATATYPE_UFIXED_POINT_32 = 0x0432,
    QNN_DATATYPE_BOOL_8          = 0x0508,
    QNN_DATATYPE_STRING          = 0x0608,
    QNN_DATATYPE_UNDEFINED       = 0x7FFFFFFF
} Qnn_DataType_t;

typedef enum {
    QNN_QUANTIZATION_ENCODING_SCALE_OFFSET      = 0,
    QNN_QUANTIZATION_ENCODING_AXIS_SCALE_OFFSET = 1,
    QNN_QUANTIZATION_ENCODING_UNDEFINED         = 0x7FFFFFFF
} Qnn_QuantizationEncoding_t;

typedef struct {
    float   scale;
    int32_t offset;
} Qnn_ScaleOffset_t;

typedef struct {
    int32_t            axis;
    uint32_t           numScaleOffsets;
    Qnn_ScaleOffset_t* scaleOffset;
} Qnn_AxisScaleOffset_t;

typedef struct {
    uint32_t bitwidth;
    int32_t  axis;
    uint32_t numElements;
    float*   scales;
    int32_t* offsets;
} Qnn_BwAxisScaleOffset_t;

typedef struct {
    Qnn_Definition_t           encodingDefinition;
    Qnn_QuantizationEncoding_t quantizationEncoding;
    union {
        Qnn_ScaleOffset_t       scaleOffsetEncoding;
        Qnn_AxisScaleOffset_t   axisScaleOffsetEncoding;
        Qnn_BwAxisScaleOffset_t bwAxisScaleOffsetEncoding; /* 32B largest member in QAIRT 2.x */
    };
} Qnn_QuantizeParams_t;

typedef enum {
    QNN_TENSOR_TYPE_APP_WRITE     = 0,
    QNN_TENSOR_TYPE_APP_READ      = 1,
    QNN_TENSOR_TYPE_APP_READWRITE = 2,
    QNN_TENSOR_TYPE_NATIVE        = 3,
    QNN_TENSOR_TYPE_STATIC        = 4,
    QNN_TENSOR_TYPE_NULL          = 5,
    QNN_TENSOR_TYPE_UNDEFINED     = 0x7FFFFFFF
} Qnn_TensorType_t;

typedef enum {
    QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER = 0,
    QNN_TENSOR_DATA_FORMAT_DENSE       = 0,
    QNN_TENSOR_DATA_FORMAT_UNDEFINED   = 0x7FFFFFFF
} Qnn_TensorDataFormat_t;

typedef enum {
    QNN_TENSORMEMTYPE_RAW       = 0,
    QNN_TENSORMEMTYPE_MEMHANDLE = 1,
    QNN_TENSORMEMTYPE_UNDEFINED = 0x7FFFFFFF
} Qnn_TensorMemType_t;

typedef struct {
    void*    data;
    uint32_t dataSize;
} Qnn_ClientBuffer_t;

typedef enum {
    QNN_TENSOR_VERSION_1         = 1,
    QNN_TENSOR_VERSION_2         = 2,
    QNN_TENSOR_VERSION_UNDEFINED = 0x7FFFFFFF
} Qnn_TensorVersion_t;

typedef struct {
    uint32_t               id;
    const char*            name;
    Qnn_TensorType_t       type;
    Qnn_TensorDataFormat_t dataFormat;
    Qnn_DataType_t         dataType;
    Qnn_QuantizeParams_t   quantizeParams;
    uint32_t               rank;
    uint32_t*              dimensions;
    Qnn_TensorMemType_t    memType;
    union {
        Qnn_ClientBuffer_t clientBuf;
        Qnn_MemHandle_t    memHandle;
    };
} Qnn_TensorV1_t;

typedef struct {
    uint32_t type;
    uint32_t numSpecifiedElements;
    uint32_t numSparseDimensions;
} Qnn_SparseParams_t;

typedef struct {
    uint32_t               id;
    const char*            name;
    Qnn_TensorType_t       type;
    Qnn_TensorDataFormat_t dataFormat;
    Qnn_DataType_t         dataType;
    Qnn_QuantizeParams_t   quantizeParams;
    uint32_t               rank;
    uint32_t*              dimensions;
    Qnn_TensorMemType_t    memType;
    union {
        Qnn_ClientBuffer_t clientBuf;
        Qnn_MemHandle_t    memHandle;
        void*              retrieveRaw;
    };
    uint8_t*               isDynamicDimensions;
    Qnn_SparseParams_t     sparseParams;
    uint8_t                isProduced;
} Qnn_TensorV2_t;

typedef struct {
    Qnn_TensorVersion_t version;
    union {
        Qnn_TensorV1_t v1;
        Qnn_TensorV2_t v2; /* ensures sizeof(Qnn_Tensor_t) == 144 matching QAIRT 2.x */
    };
} Qnn_Tensor_t;

/* ── 4. QNN Operator Node & Shared ION Memory Registration Descriptors ──── */
typedef enum {
    QNN_PARAMTYPE_SCALAR    = 0,
    QNN_PARAMTYPE_TENSOR    = 1,
    QNN_PARAMTYPE_UNDEFINED = 0x7FFFFFFF
} Qnn_ParamType_t;

typedef struct {
    Qnn_DataType_t dataType;
    union {
        float       floatValue;
        uint64_t    uint64Value;
        int64_t     int64Value;
        uint32_t    uint32Value;
        int32_t     int32Value;
        uint16_t    uint16Value;
        int16_t     int16Value;
        uint8_t     uint8Value;
        int8_t      int8Value;
        uint8_t     bool8Value;
        const char* stringValue;
    };
} Qnn_Scalar_t;

typedef struct {
    Qnn_ParamType_t paramType;
    const char*     name;
    union {
        Qnn_Scalar_t scalarParam;
        Qnn_Tensor_t tensorParam;
    };
} Qnn_Param_t;

typedef enum {
    QNN_OPCONFIG_VERSION_1         = 1,
    QNN_OPCONFIG_VERSION_UNDEFINED = 0x7FFFFFFF
} Qnn_OpConfigVersion_t;

typedef struct {
    const char*   name;
    const char*   packageName;
    const char*   typeName;
    uint32_t      numOfParams;
    Qnn_Param_t*  params;
    uint32_t      numOfInputs;
    Qnn_Tensor_t* inputTensors;
    uint32_t      numOfOutputs;
    Qnn_Tensor_t* outputTensors;
} Qnn_OpConfigV1_t;

typedef struct {
    Qnn_OpConfigVersion_t version;
    union {
        Qnn_OpConfigV1_t v1;
    };
} Qnn_OpConfig_t;

typedef enum {
    QNN_MEM_TYPE_ION       = 1,
    QNN_MEM_TYPE_CUSTOM    = 2,
    QNN_MEM_TYPE_DMA_BUF   = 3,
    QNN_MEM_TYPE_UNDEFINED = 0x7FFFFFFF
} Qnn_MemType_t;

typedef struct {
    uint32_t    numDim;
    uint32_t*   dimSize;
    const char* shapeConfig;
} Qnn_MemShape_t;

typedef struct {
    int32_t fd;
} Qnn_MemIonInfo_t;

typedef struct {
    int32_t fd;
    void*   data;
} Qnn_MemDmaBufInfo_t;

typedef struct {
    Qnn_MemShape_t memShape;
    Qnn_DataType_t dataType;
    Qnn_MemType_t  memType;
    union {
        Qnn_MemIonInfo_t    ionInfo;
        void*               customInfo;
        Qnn_MemDmaBufInfo_t dmaBufInfo; /* 16B largest member in QAIRT 2.x */
    };
} Qnn_MemDescriptor_t;

/* ── 5. Hexagon HTP DCVS v3 Power Voting Infrastructure ─────────────────── */
typedef enum {
    QNN_HTP_DEVICE_INFRASTRUCTURE_TYPE_PERF    = 0,
    QNN_HTP_DEVICE_INFRASTRUCTURE_TYPE_UNKNOWN = 0x7FFFFFFF
} QnnHtpDevice_InfrastructureType_t;

typedef enum {
    QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_V3             = 1,
    QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_CONTROL_LATENCY = 2,
    QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_POLLING_TIME    = 3,
    QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_UNKNOWN             = 0x7FFFFFFF
} QnnHtpPerfInfrastructure_PowerConfigOption_t;

typedef enum {
    DCVS_VOLTAGE_VCORNER_DISABLE            = 0x10,
    DCVS_VOLTAGE_VCORNER_MIN_VOLTAGE_CORNER = 0x20,
    DCVS_VOLTAGE_VCORNER_SVS2               = 0x30,
    DCVS_VOLTAGE_VCORNER_SVS                = 0x40,
    DCVS_VOLTAGE_VCORNER_SVS_PLUS           = 0x50,
    DCVS_VOLTAGE_VCORNER_NOM                = 0x60,
    DCVS_VOLTAGE_VCORNER_NOM_PLUS           = 0x70,
    DCVS_VOLTAGE_VCORNER_TURBO              = 0x80,
    DCVS_VOLTAGE_VCORNER_TURBO_PLUS         = 0x90,
    DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER = 0xA0
} QnnHtpPerfInfrastructure_VoltageCorner_t;

typedef enum {
    QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_ADJUST_UP_DOWN             = 1,
    QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_ADJUST_ONLY_UP             = 2,
    QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_POWER_SAVER_MODE           = 4,
    QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_POWER_SAVER_AGGRESSIVE_MODE= 8,
    QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_PERFORMANCE_MODE           = 16,
    QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_BURST                      = 16,
    QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_SUSTAINED_HIGH_PERFORMANCE = 16,
    QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_DUTY_CYCLE_MODE            = 32
} QnnHtpPerfInfrastructure_PowerMode_t;

typedef struct {
    uint32_t                                 contextId;
    uint32_t                                 setDcvsEnable;
    uint32_t                                 dcvsEnable;
    QnnHtpPerfInfrastructure_PowerMode_t     powerMode;
    uint32_t                                 setSleepLatency;
    uint32_t                                 sleepLatency;
    uint32_t                                 setSleepDisable;
    uint32_t                                 sleepDisable;
    uint32_t                                 setBusParams;
    QnnHtpPerfInfrastructure_VoltageCorner_t busVoltageCornerMin;
    QnnHtpPerfInfrastructure_VoltageCorner_t busVoltageCornerTarget;
    QnnHtpPerfInfrastructure_VoltageCorner_t busVoltageCornerMax;
    uint32_t                                 setCoreParams;
    QnnHtpPerfInfrastructure_VoltageCorner_t coreVoltageCornerMin;
    QnnHtpPerfInfrastructure_VoltageCorner_t coreVoltageCornerTarget;
    QnnHtpPerfInfrastructure_VoltageCorner_t coreVoltageCornerMax;
} QnnHtpPerfInfrastructure_DcvsV3_t;

typedef struct {
    QnnHtpPerfInfrastructure_PowerConfigOption_t option;
    union {
        QnnHtpPerfInfrastructure_DcvsV3_t dcvsV3Config;
        uint32_t                          rpcControlLatencyConfig;
        uint32_t                          rpcPollingTimeConfig;
    };
} QnnHtpPerfInfrastructure_PowerConfig_t;

typedef enum {
    QNN_PRECISION_FLOAT32   = 0,
    QNN_PRECISION_FLOAT16   = 1,
    QNN_PRECISION_UNDEFINED = 0x7FFFFFFF
} Qnn_Precision_t;

typedef enum {
    QNN_GRAPH_CONFIG_OPTION_CUSTOM    = 0,
    QNN_GRAPH_CONFIG_OPTION_UNDEFINED = 0x7FFFFFFF
} QnnGraph_ConfigOption_t;

typedef struct {
    QnnGraph_ConfigOption_t option;
    union {
        void*    customConfig;
        uint32_t priority;
        void*    profileHandle;
    };
} QnnGraph_Config_t;

typedef enum {
    QNN_HTP_GRAPH_CONFIG_OPTION_OPTIMIZATION = 1,
    QNN_HTP_GRAPH_CONFIG_OPTION_PRECISION    = 2,
    QNN_HTP_GRAPH_CONFIG_OPTION_VTCM_SIZE    = 3,
    QNN_HTP_GRAPH_CONFIG_OPTION_UNKNOWN      = 0x7FFFFFFF
} QnnHtpGraph_ConfigOption_t;

typedef struct {
    uint32_t type;       /* 1 = QNN_HTP_GRAPH_OPTIMIZATION_TYPE_FINALIZE_OPTIMIZATION_FLAG */
    float    floatValue; /* 1.0f..3.0f (O1..O3) */
} QnnHtpGraph_OptimizationOption_t;

typedef struct {
    QnnHtpGraph_ConfigOption_t option;
    union {
        QnnHtpGraph_OptimizationOption_t optimizationOption;
        Qnn_Precision_t                  precision;
        uint32_t                         vtcmSizeInMB;
        uint64_t                         numHvxThreads;
    };
} QnnHtpGraph_CustomConfig_t;

typedef Qnn_ErrorHandle_t (*QnnHtpPerfInfrastructure_CreatePowerConfigIdFn_t)(
    uint32_t deviceId, uint32_t coreId, uint32_t* powerConfigId);
typedef Qnn_ErrorHandle_t (*QnnHtpPerfInfrastructure_DestroyPowerConfigIdFn_t)(uint32_t powerConfigId);
typedef Qnn_ErrorHandle_t (*QnnHtpPerfInfrastructure_SetPowerConfigFn_t)(
    uint32_t powerConfigId, const QnnHtpPerfInfrastructure_PowerConfig_t** config);

typedef struct {
    QnnHtpPerfInfrastructure_CreatePowerConfigIdFn_t  createPowerConfigId;
    QnnHtpPerfInfrastructure_DestroyPowerConfigIdFn_t destroyPowerConfigId;
    QnnHtpPerfInfrastructure_SetPowerConfigFn_t       setPowerConfig;
    void*                                             setMemoryConfig;
} QnnHtpDevice_PerfInfrastructure_t;

typedef struct {
    QnnHtpDevice_InfrastructureType_t infraType;
    union {
        QnnHtpDevice_PerfInfrastructure_t perfInfra;
    };
} QnnHtpDevice_Infrastructure_t;

/* ── 6. QNN System Binary Introspection (`libQnnSystem.so`) ─────────────── */
typedef enum {
    QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_1 = 1,
    QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_2 = 2
} QnnSystemContext_BinaryInfoVersion_t;

typedef struct {
    const char*   graphName;
    uint32_t      numGraphInputs;
    Qnn_Tensor_t* graphInputs;
    uint32_t      numGraphOutputs;
    Qnn_Tensor_t* graphOutputs;
} QnnSystemContext_GraphInfoV1_t;

typedef struct {
    uint32_t version;
    union {
        QnnSystemContext_GraphInfoV1_t graphInfoV1;
        QnnSystemContext_GraphInfoV1_t graphInfoV2;
    };
} QnnSystemContext_GraphInfo_t;

typedef struct {
    uint32_t                      backendId;
    const char*                   buildId;
    uint32_t                      coreApiVersion[3];
    uint32_t                      backendApiVersion[3];
    const char*                   socVersion;
    uint32_t                      hwInfoBlobSize;
    void*                         hwInfoBlob;
    uint64_t                      contextBlobSize;
    uint32_t                      numContextTensors;
    Qnn_Tensor_t*                 contextTensors;
    uint32_t                      numGraphs;
    QnnSystemContext_GraphInfo_t* graphs;
} QnnSystemContext_BinaryInfoV1_t;

typedef struct {
    QnnSystemContext_BinaryInfoVersion_t version;
    union {
        QnnSystemContext_BinaryInfoV1_t contextBinaryInfoV1;
        QnnSystemContext_BinaryInfoV1_t contextBinaryInfoV2;
    };
} QnnSystemContext_BinaryInfo_t;

/* ── 7. Core Function Pointer Signatures (`dlsym` & `QnnInterface_t`) ────── */
typedef Qnn_ErrorHandle_t (*QnnBackend_CreateFn_t)(
    Qnn_LogHandle_t logger, const void** config, Qnn_BackendHandle_t* backend);
typedef Qnn_ErrorHandle_t (*QnnBackend_FreeFn_t)(Qnn_BackendHandle_t backend);

typedef Qnn_ErrorHandle_t (*QnnDevice_CreateFn_t)(
    Qnn_LogHandle_t logger, const void** config, Qnn_DeviceHandle_t* device);
typedef Qnn_ErrorHandle_t (*QnnDevice_FreeFn_t)(Qnn_DeviceHandle_t device);
typedef Qnn_ErrorHandle_t (*QnnDevice_GetInfrastructureFn_t)(QnnDevice_Infrastructure_t* infra);

typedef Qnn_ErrorHandle_t (*QnnContext_CreateFn_t)(
    Qnn_BackendHandle_t backend, Qnn_DeviceHandle_t device, const void** config, Qnn_ContextHandle_t* context);
typedef Qnn_ErrorHandle_t (*QnnContext_CreateFromBinaryFn_t)(
    Qnn_BackendHandle_t backend, Qnn_DeviceHandle_t device, const void** config,
    const void* binaryBuffer, Qnn_ContextBinarySize_t binaryBufferSize,
    Qnn_ContextHandle_t* context, Qnn_ProfileHandle_t profile);
typedef Qnn_ErrorHandle_t (*QnnContext_FreeFn_t)(Qnn_ContextHandle_t context, Qnn_ProfileHandle_t profile);

typedef Qnn_ErrorHandle_t (*QnnGraph_CreateFn_t)(
    Qnn_ContextHandle_t contextHandle, const char* graphName, const void** config, Qnn_GraphHandle_t* graphHandle);
typedef Qnn_ErrorHandle_t (*QnnGraph_AddNodeFn_t)(Qnn_GraphHandle_t graphHandle, Qnn_OpConfig_t opConfig);
typedef Qnn_ErrorHandle_t (*QnnGraph_FinalizeFn_t)(
    Qnn_GraphHandle_t graphHandle, Qnn_ProfileHandle_t profileHandle, Qnn_SignalHandle_t signalHandle);
typedef Qnn_ErrorHandle_t (*QnnGraph_RetrieveFn_t)(
    Qnn_ContextHandle_t contextHandle, const char* graphName, Qnn_GraphHandle_t* graphHandle);
typedef Qnn_ErrorHandle_t (*QnnGraph_ExecuteFn_t)(
    Qnn_GraphHandle_t graphHandle, const Qnn_Tensor_t* inputs, uint32_t numInputs,
    Qnn_Tensor_t* outputs, uint32_t numOutputs,
    Qnn_ProfileHandle_t profileHandle, Qnn_SignalHandle_t signalHandle);

typedef Qnn_ErrorHandle_t (*QnnTensor_CreateContextTensorFn_t)(Qnn_ContextHandle_t context, Qnn_Tensor_t* tensor);
typedef Qnn_ErrorHandle_t (*QnnTensor_CreateGraphTensorFn_t)(Qnn_GraphHandle_t graph, Qnn_Tensor_t* tensor);

typedef Qnn_ErrorHandle_t (*QnnMem_RegisterFn_t)(
    Qnn_ContextHandle_t context, const Qnn_MemDescriptor_t* memDescriptors,
    uint32_t numDescriptors, Qnn_MemHandle_t* memHandles);
typedef Qnn_ErrorHandle_t (*QnnMem_DeRegisterFn_t)(const Qnn_MemHandle_t* memHandles, uint32_t numHandles);

typedef Qnn_ErrorHandle_t (*QnnSystemContext_CreateFn_t)(QnnSystemContext_Handle_t* sysCtxHandle);
typedef Qnn_ErrorHandle_t (*QnnSystemContext_GetBinaryInfoFn_t)(
    QnnSystemContext_Handle_t sysCtxHandle, void* binaryBuffer, uint64_t binaryBufferSize,
    const QnnSystemContext_BinaryInfo_t** binaryInfo, Qnn_ContextBinarySize_t* binaryInfoSize);
typedef Qnn_ErrorHandle_t (*QnnSystemContext_FreeFn_t)(QnnSystemContext_Handle_t sysCtxHandle);

/* ── 8. Clean-Room Provider Dispatch Tables (`QnnInterface_getProviders`) ─── */
/*
 * Maven Central (`com.qualcomm.qti:qnn-runtime`) and OEM vendor `libQnnHtp.so`
 * builds compiled with `-fvisibility=hidden` export `QnnInterface_getProviders`
 * (and `libQnnSystem.so` exports `QnnSystemInterface_getProviders`) rather than
 * flat C symbols. All QNN v2.x minor releases >= 2.14 append exclusively after
 * slot 44 (`deviceFree`), preserving prefix compatibility across QAIRT 2.14–2.45.
 * Incompatible major versions (e.g. v1.x or future v3.x) MUST be rejected cleanly
 * at runtime so PocketRT falls back to Arm64 NEON / Vulkan without ABI faults.
 */
#define PRT_QNN_CORE_API_MAJOR_SUPPORTED   2u
#define PRT_QNN_MIN_CORE_API_MINOR         14u
#define PRT_QNN_MAX_TESTED_CORE_API_MINOR  45u
#define PRT_QNN_SYSTEM_API_MAJOR_SUPPORTED 1u
typedef struct {
    uint32_t major;
    uint32_t minor;
    uint32_t patch;
} Qnn_Version_t;

typedef struct {
    Qnn_Version_t coreApiVersion;
    Qnn_Version_t backendApiVersion;
} Qnn_ApiVersion_t;

typedef struct {
    /*  1 */ void*                             propertyHasCapability;
    /*  2 */ QnnBackend_CreateFn_t             backendCreate;
    /*  3 */ void*                             backendSetConfig;
    /*  4 */ void*                             backendGetApiVersion;
    /*  5 */ void*                             backendGetBuildId;
    /*  6 */ void*                             backendRegisterOpPackage;
    /*  7 */ void*                             backendGetSupportedOperations;
    /*  8 */ void*                             backendValidateOpConfig;
    /*  9 */ QnnBackend_FreeFn_t               backendFree;
    /* 10 */ QnnContext_CreateFn_t             contextCreate;
    /* 11 */ void*                             contextSetConfig;
    /* 12 */ void*                             contextGetBinarySize;
    /* 13 */ void*                             contextGetBinary;
    /* 14 */ QnnContext_CreateFromBinaryFn_t   contextCreateFromBinary;
    /* 15 */ QnnContext_FreeFn_t               contextFree;
    /* 16 */ QnnGraph_CreateFn_t               graphCreate;
    /* 17 */ void*                             graphCreateSubgraph;
    /* 18 */ void*                             graphSetConfig;
    /* 19 */ QnnGraph_AddNodeFn_t              graphAddNode;
    /* 20 */ QnnGraph_FinalizeFn_t             graphFinalize;
    /* 21 */ QnnGraph_RetrieveFn_t             graphRetrieve;
    /* 22 */ QnnGraph_ExecuteFn_t              graphExecute;
    /* 23 */ void*                             graphExecuteAsync;
    /* 24 */ QnnTensor_CreateContextTensorFn_t tensorCreateContextTensor;
    /* 25 */ QnnTensor_CreateGraphTensorFn_t   tensorCreateGraphTensor;
    /* 26 */ void*                             logCreate;
    /* 27 */ void*                             logSetLogLevel;
    /* 28 */ void*                             logFree;
    /* 29 */ void*                             profileCreate;
    /* 30 */ void*                             profileSetConfig;
    /* 31 */ void*                             profileGetEvents;
    /* 32 */ void*                             profileGetSubEvents;
    /* 33 */ void*                             profileGetEventData;
    /* 34 */ void*                             profileGetExtendedEventData;
    /* 35 */ void*                             profileFree;
    /* 36 */ QnnMem_RegisterFn_t               memRegister;
    /* 37 */ QnnMem_DeRegisterFn_t             memDeRegister;
    /* 38 */ void*                             deviceGetPlatformInfo;
    /* 39 */ void*                             deviceFreePlatformInfo;
    /* 40 */ QnnDevice_GetInfrastructureFn_t   deviceGetInfrastructure;
    /* 41 */ QnnDevice_CreateFn_t              deviceCreate;
    /* 42 */ void*                             deviceSetConfig;
    /* 43 */ void*                             deviceGetInfo;
    /* 44 */ QnnDevice_FreeFn_t                deviceFree;
    /* 45 */ void*                             signalCreate;
    /* 46 */ void*                             signalSetConfig;
    /* 47 */ void*                             signalTrigger;
    /* 48 */ void*                             signalFree;
} QnnInterface_ImplementationV2_t;

#ifndef QNN_INTERFACE_VER_NAME
#  define QNN_INTERFACE_VER_NAME v2
#endif

typedef struct {
    uint32_t         backendId;
    const char*      providerName;
    Qnn_ApiVersion_t apiVersion;
    union {
        QnnInterface_ImplementationV2_t v2;
    };
} QnnInterface_t;

typedef Qnn_ErrorHandle_t (*QnnInterface_GetProvidersFn_t)(
    const QnnInterface_t*** providerList, uint32_t* numProviders);

typedef struct {
    /*  1 */ QnnSystemContext_CreateFn_t        systemContextCreate;
    /*  2 */ QnnSystemContext_GetBinaryInfoFn_t systemContextGetBinaryInfo;
    /*  3 */ void*                              systemContextGetMetaData;
    /*  4 */ QnnSystemContext_FreeFn_t          systemContextFree;
    /*  5 */ void*                              systemTensorGetMemoryFootprint;
    /*  6 */ void*                              systemLogCreate;
    /*  7 */ void*                              systemLogSetLogLevel;
    /*  8 */ void*                              systemLogFree;
    /*  9 */ void*                              systemDlcCreateFromFile;
    /* 10 */ void*                              systemDlcCreateFromBinary;
    /* 11 */ void*                              systemDlcComposeGraphs;
    /* 12 */ void*                              systemDlcGetOpMappings;
    /* 13 */ void*                              systemDlcFree;
    /* 14 */ void*                              systemProfileCreateSerializationTarget;
    /* 15 */ void*                              systemProfileSerializeEventData;
    /* 16 */ void*                              systemProfileFreeSerializationTarget;
} QnnSystemInterface_ImplementationV1_t;

#ifndef QNN_SYSTEM_INTERFACE_VER_NAME
#  define QNN_SYSTEM_INTERFACE_VER_NAME v1
#endif

typedef struct {
    int32_t       backendId;
    const char*   providerName;
    Qnn_Version_t systemApiVersion;
    union {
        QnnSystemInterface_ImplementationV1_t v1;
    };
} QnnSystemInterface_t;

typedef Qnn_ErrorHandle_t (*QnnSystemInterface_GetProvidersFn_t)(
    const QnnSystemInterface_t*** providerList, uint32_t* numProviders);

#ifdef __cplusplus
}

#if INTPTR_MAX == INT64_MAX
static_assert(sizeof(Qnn_Tensor_t) == 144, "QAIRT 2.x Qnn_Tensor_t union must be 144 bytes on 64-bit");
static_assert(offsetof(QnnInterface_ImplementationV2_t, backendCreate) == 1 * sizeof(void*), "QNN v2 slot 2 offset");
static_assert(offsetof(QnnInterface_ImplementationV2_t, graphExecute)  == 21 * sizeof(void*), "QNN v2 slot 22 offset");
static_assert(offsetof(QnnInterface_ImplementationV2_t, memRegister)   == 35 * sizeof(void*), "QNN v2 slot 36 offset");
static_assert(offsetof(QnnInterface_ImplementationV2_t, deviceFree)    == 43 * sizeof(void*), "QNN v2 slot 44 offset");
#endif

#endif

#endif /* POCKET_RT_QNN_MINIMAL_ABI_H */
