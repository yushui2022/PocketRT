/*
 * PocketRT Qualcomm QNN / Hexagon HTP External Plugin C ABI (MIT License)
 *
 * Allows an external dynamically-loaded `libpocketrt_qnn.so` compiled against the
 * Qualcomm AI Engine Direct (QAIRT / QNN) SDK to accelerate BOTH:
 *   1. Fixed-shape Multimodal Vision Encoders (v1 `prt_qnn_plugin_*`)
 *   2. LLM Dense Linear & Sparse MoE Routed-Expert FFN Operators (v2 `prt_qnn_llm_*`)
 * while keeping core `libpocketrt` 100% pure MIT, zero-proprietary-binary, and < 600 KB.
 */
#ifndef POCKET_RT_QNN_PLUGIN_H
#define POCKET_RT_QNN_PLUGIN_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PRT_QNN_LLM_ABI_VERSION 2u

typedef enum prt_qnn_htp_arch_e {
    PRT_QNN_HTP_V68 = 68, /* Snapdragon 888 / 8 Gen 1                   */
    PRT_QNN_HTP_V73 = 73, /* Snapdragon 8 Gen 2 / 8s Gen 3 / 8s Gen 4   */
    PRT_QNN_HTP_V75 = 75, /* Snapdragon 8 Gen 3                         */
    PRT_QNN_HTP_V79 = 79, /* Snapdragon 8 Elite                         */
    PRT_QNN_HTP_V81 = 81  /* Snapdragon 8 Elite Gen 5+                  */
} prt_qnn_htp_arch_t;

typedef enum prt_qnn_route_flags_e {
    /* INT8 / W4A8 / W8A8 HMX route (valid across v68, v73, v75, v79, v81) */
    PRT_QNN_ROUTE_HMX_INT8_W8A8 = (1u << 0),
    /* FP16 / W8A16 HMX route (valid ONLY on v75+; host strips on <= v73!) */
    PRT_QNN_ROUTE_HMX_FP16      = (1u << 1)
} prt_qnn_route_flags_t;

typedef enum prt_qnn_map_mode_e {
    /* Whole GGUF fits safely inside OEM FastRPC mapping budget            */
    PRT_QNN_MAP_FULL_MMAP              = 0u,
    /* Oversized MoE GGUF: pin resident prefix + bounded HTP expert DMA ring
     * strictly <= `max_fastrpc_window_bytes` (Xiaomi HyperOS 900 MB guard!) */
    PRT_QNN_MAP_SEGMENTED_EXPERT_SLOTS = 1u
} prt_qnn_map_mode_t;

typedef struct prt_qnn_llm_caps_s {
    uint32_t abi_version;              /* Must be set to PRT_QNN_LLM_ABI_VERSION (2) */
    uint32_t htp_arch;                 /* Detected Hexagon DSP arch (e.g. 73 or 79)  */
    uint32_t route_flags;              /* Bitmask of prt_qnn_route_flags_t           */
    uint32_t supported_ggml_type_mask; /* Bitmask `(1u << ggml_type)` supported      */
    uint32_t min_offload_out_dim;      /* Skip tiny routers `< min_offload_out_dim`  */
} prt_qnn_llm_caps_t;

typedef struct prt_qnn_moe_routed_desc_s {
    uint32_t        gate_type;
    const void*     gate_data;
    size_t          gate_exp_stride;
    uint32_t        up_type;
    const void*     up_data;
    size_t          up_exp_stride;
    uint32_t        gate_up_type;
    const void*     gate_up_data;      /* Non-null when [gate|up] are merged         */
    size_t          gate_up_exp_stride;
    uint32_t        down_type;
    const void*     down_data;
    size_t          down_exp_stride;
    const uint32_t* expert_ids;        /* [batch_m * top_k] selected expert IDs      */
    const float*    expert_weights;    /* [batch_m * top_k] normalized gate weights  */
    uint32_t        batch_m;
    uint32_t        top_k;
    uint32_t        e_ffn;
    uint32_t        hidden_dim;
} prt_qnn_moe_routed_desc_t;

/* ── v1 Fixed-Shape Vision Offload Entrypoints ──────────────────────────── */
typedef int  (*prt_qnn_plugin_init_fn)(const char* context_bin_path);
typedef int  (*prt_qnn_plugin_encode_fn)(
    const float* chw_rgb,
    uint32_t     image_size,
    float*       out_embeds,
    uint32_t     num_visual_tokens,
    uint32_t     llm_hidden_dim
);
typedef void (*prt_qnn_plugin_shutdown_fn)(void);

/* ── v2 LLM Dense Linear & Sparse MoE Offload Entrypoints ───────────────── */
typedef int  (*prt_qnn_llm_init_fn)(
    const char*         config_or_bin_path,
    uint64_t            max_fastrpc_bytes,
    prt_qnn_llm_caps_t* out_caps
);
typedef int  (*prt_qnn_llm_register_weights_fn)(
    const void* mmap_base,
    size_t      mmap_bytes,
    uint32_t    map_mode,
    uint64_t    max_fastrpc_window_bytes
);
typedef int  (*prt_qnn_llm_matmul_fn)(
    uint32_t    ggml_type,
    const void* w_data,
    const float* x,
    float*      y,
    uint32_t    batch_m,
    uint32_t    out_dim,
    uint32_t    in_dim
);
/* Optional v2.1 Fused Dual-Projection Entrypoint (1 FastRPC call for Gate+Up / K+V) */
typedef int  (*prt_qnn_llm_matmul_pair_fn)(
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
);
typedef int  (*prt_qnn_llm_moe_routed_fn)(
    const prt_qnn_moe_routed_desc_t* desc,
    const float*                     x_in,
    float*                           y_accum
);
typedef void (*prt_qnn_llm_shutdown_fn)(void);

#ifdef __cplusplus
}

namespace pocketrt {
void register_qnn_htp_llm_inproc_callbacks_for_test(
    prt_qnn_llm_init_fn init_fn,
    prt_qnn_llm_register_weights_fn reg_fn,
    prt_qnn_llm_matmul_fn matmul_fn,
    prt_qnn_llm_moe_routed_fn moe_fn,
    prt_qnn_llm_shutdown_fn shutdown_fn
) noexcept;
} // namespace pocketrt
#endif

#endif /* POCKET_RT_QNN_PLUGIN_H */
