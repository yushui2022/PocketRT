#ifndef POCKET_RT_H
#define POCKET_RT_H

/*
 * PocketRT — Ultra-Lightweight Cross-Platform Heterogeneous Multimodal Runtime
 * Single-Header C ABI (iOS / Android / macOS / Linux)
 *
 * ABI Compatibility Policy:
 *   - While PRT_ABI_VERSION_MAJOR == 0 (pre-1.0 preview series), source compatibility is
 *     preserved across minor releases when callers initialize structs via
 *     `prt_default_engine_config()` / `prt_default_generation_options()`.
 *   - Public option structs carry `struct_size` as their first field so the runtime can
 *     safely negotiate truncated older structs or reject malformed layouts. For dynamic
 *     library linking on 0.x, verify `(prt_abi_version() >> 8) == (PRT_ABI_VERSION_CURRENT >> 8)`
 *     or deploy matching header + library versions together until the 1.0.0 ABI freeze.
 *
 * License: MIT
 */

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#  define PRT_API __declspec(dllexport)
#elif defined(__GNUC__) || defined(__clang__)
#  define PRT_API __attribute__((visibility("default")))
#else
#  define PRT_API
#endif

#define PRT_ABI_VERSION_MAJOR 0
#define PRT_ABI_VERSION_MINOR 3
#define PRT_ABI_VERSION_PATCH 2

#define PRT_ABI_VERSION_PACK(maj, min, pat) \
    ((((uint32_t)(maj)) << 16) | (((uint32_t)(min)) << 8) | ((uint32_t)(pat)))
#define PRT_ABI_VERSION_CURRENT \
    PRT_ABI_VERSION_PACK(PRT_ABI_VERSION_MAJOR, PRT_ABI_VERSION_MINOR, PRT_ABI_VERSION_PATCH)

/* ── Status Codes ─────────────────────────────────────────────────────── */

typedef enum prt_status_e {
    PRT_OK                        = 0,
    PRT_ERR_INVALID_ARGUMENT      = -1,
    PRT_ERR_IO_MMAP_FAILED        = -2,
    PRT_ERR_CORRUPT_GGUF          = -3,
    PRT_ERR_UNSUPPORTED_ARCH      = -4,
    PRT_ERR_UNSUPPORTED_QUANT     = -5,
    PRT_ERR_MEMORY_BUDGET_EXCEEDED= -6,
    PRT_ERR_BACKEND_UNAVAILABLE   = -7,
    PRT_ERR_SCHEMA_INVALID        = -8,
    PRT_ERR_CANCELLED             = -9,
    PRT_ERR_BUFFER_TOO_SMALL      = -10, /* Caller output buffer < required length + 1 (out_len holds full size) */
    PRT_ERR_JSON_INCOMPLETE       = -11, /* Constrained JSON stopped before schema completion (e.g. max_new_tokens) */
    PRT_ERR_INTERNAL              = -100
} prt_status_t;

/* ── Hardware Backends & Memory Tiers ─────────────────────────────────── */

typedef enum prt_backend_type_e {
    PRT_BACKEND_AUTO         = 0, /* Metal on Apple, Vulkan->Arm64 NEON on Android */
    PRT_BACKEND_CPU_REF      = 1, /* Unoptimized FP32 scalar reference (Oracle)    */
    PRT_BACKEND_ARM_NEON     = 2, /* Clean-room MIT Arm64 NEON/SDOT/BFMMLA + Accelerate SIMD */
    PRT_BACKEND_KLEIDIAI_CPU = 2, /* Deprecated legacy alias for PRT_BACKEND_ARM_NEON (does not link Arm KleidiAI) */
    PRT_BACKEND_METAL        = 3, /* Apple Metal GPU (A15-A20 / M-Series)          */
    PRT_BACKEND_VULKAN       = 4  /* Android / Linux Khronos Vulkan 1.1+ Compute   */
} prt_backend_type_t;

typedef enum prt_vision_accel_e {
    PRT_VISION_ACCEL_AUTO       = 0, /* CoreML ANE (iOS) / QNN HTP (Snapdragon) / GPU */
    PRT_VISION_ACCEL_GPU_SHARED = 1, /* Same GPU backend as LLM decoder               */
    PRT_VISION_ACCEL_COREML_ANE = 2, /* Apple Neural Engine fixed-shape CoreML ViT    */
    PRT_VISION_ACCEL_QNN_HTP    = 3  /* Qualcomm QNN Hexagon HTP dynamic plugin       */
} prt_vision_accel_t;

typedef enum prt_memory_tier_e {
    PRT_MEM_TIER_AUTO          = 0, /* Auto-detect device physical RAM            */
    PRT_MEM_TIER_4GB_STRICT    = 1, /* <350MB dirty RAM, Q8_0/Q4_0 KV, <=4 slices */
    PRT_MEM_TIER_6GB_BALANCED  = 2, /* <600MB dirty RAM, Q8_0 KV, <=6 HD slices   */
    PRT_MEM_TIER_8GB_PRO       = 3  /* <1200MB dirty RAM, Q8_0/FP16 KV, <=9 slices*/
} prt_memory_tier_t;

typedef enum prt_kv_quant_e {
    PRT_KV_QUANT_AUTO          = 0, /* Auto: Turbo3 (hybrid) or K8V3 (dense) at >=64K/overflow, else Q8_0 */
    PRT_KV_QUANT_Q8_0          = 1, /* 8-bit symmetric KV cache (34B / 32 elems, 8.50 bpe) */
    PRT_KV_QUANT_Q4_0          = 2, /* 4-bit symmetric KV cache (18B / 32 elems, 4.50 bpe, -47% RAM) */
    PRT_KV_QUANT_TURBO3        = 3, /* Symmetric Hadamard 3-bit Lloyd-Max KV (14B / 32 elems, 3.50 bpe, -59% RAM) */
    PRT_KV_QUANT_K8V3          = 4, /* Asymmetric K=Q8_0 (34B) + V=Turbo3 (14B), 6.00 bpe (-29% vs Q8_0, zero K outlier collapse) */
    PRT_KV_QUANT_TURBO3_2ZONE  = 5  /* Two-Zone FP16 Hot-Ring + Pinned Spans + Turbo3 Far-Pool via exact LSE merge */
} prt_kv_quant_t;

typedef enum prt_pixel_format_e {
    PRT_PIXEL_RGBA8888 = 0, /* 4 bytes/px interleaved R,G,B,A                */
    PRT_PIXEL_BGRA8888 = 1, /* iOS CVPixelBuffer / CGImage default B,G,R,A   */
    PRT_PIXEL_RGB888   = 2, /* 3 bytes/px interleaved R,G,B                  */
    PRT_PIXEL_NV12     = 3  /* Bi-planar YUV 4:2:0 (Y plane + interleaved UV)*/
} prt_pixel_format_t;

typedef enum prt_model_family_e {
    PRT_FAMILY_UNKNOWN    = 0,
    PRT_FAMILY_MINICPM_V  = 1, /* MiniCPM-V 4.7 1B / MiniCPM-OCR 1.0 / MiniCPM5 */
    PRT_FAMILY_QWEN3_VL   = 2, /* Qwen2 / Qwen2.5 / Qwen3 / Qwen3-VL 0.6B - 8B  */
    PRT_FAMILY_LFM2_VL    = 3, /* LiquidAI LFM2 / LFM2.5-VL 450M - 1.6B         */
    PRT_FAMILY_SMOLVLM2   = 4, /* HuggingFace SmolVLM / SmolVLM2 256M - 2.2B    */
    PRT_FAMILY_QWEN4_MOE  = 5, /* Qwen4-35B-A3B / Qwen3.5-35B-A3B Sparse MoE    */
    PRT_FAMILY_LLAMA      = 6, /* Llama-2/3/3.1/3.2 / Mistral / Ministral / Yi  */
    PRT_FAMILY_GEMMA      = 7, /* Google Gemma / Gemma-2 / Gemma-3 (1B - 12B)   */
    PRT_FAMILY_PHI        = 8, /* Microsoft Phi-3 / Phi-3.5 / Phi-4-mini        */
    PRT_FAMILY_DEEPSEEK   = 9  /* DeepSeek-R1-Distill / DeepSeek dense family   */
} prt_model_family_t;

typedef enum prt_chat_template_e {
    PRT_CHAT_TEMPLATE_AUTO        = 0, /* Auto-detect from GGUF tokenizer.chat_template & arch */
    PRT_CHAT_TEMPLATE_CHATML      = 1, /* Qwen2.5/3/3.5/4, MiniCPM, LFM2.5, Yi (<|im_start|>)  */
    PRT_CHAT_TEMPLATE_LLAMA3      = 2, /* Llama-3 / 3.1 / 3.2 / 3.3 (<|start_header_id|>)      */
    PRT_CHAT_TEMPLATE_GEMMA       = 3, /* Gemma-2 / Gemma-3 (<start_of_turn>user / model)      */
    PRT_CHAT_TEMPLATE_PHI3        = 4, /* Phi-3 / Phi-3.5 / Phi-4-mini (<|user|> ... <|end|>)  */
    PRT_CHAT_TEMPLATE_MISTRAL     = 5, /* Mistral / Ministral / Mixtral ([INST] ... [/INST])   */
    PRT_CHAT_TEMPLATE_DEEPSEEK_R1 = 6, /* DeepSeek-R1 / R1-Distill (<｜User｜><｜Assistant｜>)  */
    PRT_CHAT_TEMPLATE_SMOLVLM     = 7  /* SmolVLM / SmolVLM2 / Idefics3 (<end_of_utterance>)   */
} prt_chat_template_t;

typedef enum prt_pooling_type_e {
    PRT_POOLING_AUTO = 0, /* Auto from GGUF `<arch>.pooling_type` (MEAN fallback if unset) */
    PRT_POOLING_MEAN = 1, /* Mean pooling across all encoded input tokens                  */
    PRT_POOLING_CLS  = 2, /* First token (index 0 / [CLS] / <bos>) hidden state            */
    PRT_POOLING_LAST = 3  /* Final token (index M-1 / EOS) hidden state (Qwen3-Embedding)  */
} prt_pooling_type_t;

typedef struct prt_chat_message_s {
    const char* role;     /* "system", "user", "assistant", or "tool" */
    const char* content;  /* NUL-terminated UTF-8 message content     */
} prt_chat_message_t;

/* ── Capability & Telemetry Structs ───────────────────────────────────── */

typedef struct prt_capabilities_s {
    uint64_t total_physical_ram_bytes;
    prt_memory_tier_t recommended_tier;
    uint32_t cpu_logical_cores;
    bool has_arm_neon;
    bool has_arm_dotprod;
    bool has_arm_i8mm;
    bool has_apple_metal;
    bool has_apple_coreml_ane;
    bool has_vulkan_compute;
    bool has_qualcomm_qnn_plugin;
    char device_name[128];
} prt_capabilities_t;

typedef struct prt_memory_stats_s {
    uint64_t mmap_clean_weight_bytes;   /* Clean read-only mapped GGUF pages      */
    uint64_t arena_capacity_bytes;      /* Static activation scratchpad capacity  */
    uint64_t arena_peak_used_bytes;     /* Peak scratchpad watermark              */
    uint64_t kv_cache_allocated_bytes;  /* OS-resident KV pages (mincore, 0 allocs); note: Metal IOGPU marks full no-copy MTLBuffer INCORE while phys_footprint stays compressed */
    uint64_t os_phys_footprint_bytes;   /* Kernel dirty RAM (iOS Jetsam metric!)  */
    uint64_t budget_limit_bytes;        /* Enforced dirty RAM ceiling             */
    uint64_t decode_heap_alloc_count;   /* StaticArena overflow count inside DecodeNoMallocGuard (not global malloc hook) */
} prt_memory_stats_t;

typedef struct prt_perf_metrics_s {
    double vision_preprocess_ms;
    double vision_encode_ms;
    double prefill_ms;
    double decode_ms;
    uint32_t prompt_tokens;
    uint32_t visual_tokens;
    uint32_t visual_patches_total;
    uint32_t visual_patches_cached;     /* Patches skipped via template cache     */
    uint32_t generated_tokens_total;    /* Total tokens in output                 */
    uint32_t jump_ahead_tokens_fast;    /* Deterministic JSON tokens fast-forwarded*/
    uint32_t model_forward_steps;       /* Actual serial decode weight-read steps */
    double effective_tokens_per_sec;    /* generated_tokens_total / (decode_ms/1e3)*/
    double single_step_tokens_per_sec;  /* model_forward_steps / (decode_ms/1e3)  */
    double effective_bandwidth_gbps;    /* Measured DRAM weight read throughput   */
    uint32_t speculative_tokens_drafted;/* Draft tokens proposed by spec decoder  */
    uint32_t speculative_tokens_accepted;/* Losslessly verified accepted drafts   */
} prt_perf_metrics_t;

/* ── Configuration & Image Views ──────────────────────────────────────── */

typedef struct prt_engine_config_s {
    size_t struct_size;                 /* sizeof(prt_engine_config_t) (set by prt_default_engine_config) */
    prt_backend_type_t backend;
    prt_vision_accel_t vision_accel;
    prt_memory_tier_t memory_tier;
    uint32_t max_context_tokens;        /* 0 = auto from memory_tier (e.g. 2048)  */
    uint32_t max_image_slices;          /* 0 = auto (4 on 4GB, 9 on 8GB+)         */
    uint32_t num_threads;               /* 0 = auto optimal performance cores     */
    uint64_t max_dirty_ram_bytes;       /* 0 = auto from tier (350MB for 4GB)     */
    const char* coreml_vit_bundle_path; /* Optional .mlmodelc path for Apple ANE  */
    const char* qnn_plugin_lib_path;    /* Optional libpocketrt_qnn.so path       */
    bool enable_template_patch_cache;   /* Reuse shared screenshot header patches */
    bool enable_prefix_kv_pinning;      /* Lock system/schema KV prefix across runs*/
    const char* mmproj_gguf_path;       /* Optional external vision mmproj .gguf  */
    prt_kv_quant_t kv_quant;            /* KV cache quantization (AUTO/Q8_0/Q4_0/TURBO3/K8V3/TURBO3_2ZONE) */
    uint32_t sliding_window_sink_tokens;/* 0 = strict cap; >0 = Attention Sink + sliding eviction */
} prt_engine_config_t;

typedef struct prt_image_view_s {
    prt_pixel_format_t format;
    uint32_t width;
    uint32_t height;
    uint32_t stride_bytes;              /* Row bytes for plane 0 (0 = tight)      */
    const uint8_t* plane0_data;         /* RGBA/BGRA/RGB pixels or NV12 Y plane   */
    const uint8_t* plane1_data;         /* NV12 interleaved UV plane (optional)   */
    uint32_t plane1_stride_bytes;
    void* platform_native_handle;       /* Optional CVPixelBufferRef / AHardwareBuffer* */
} prt_image_view_t;

typedef struct prt_generation_options_s {
    size_t struct_size;                 /* sizeof(prt_generation_options_t) (set by prt_default_generation_options) */
    uint32_t max_new_tokens;            /* Default 256                            */
    float temperature;                  /* 0.0f = deterministic greedy            */
    int32_t seed;                       /* RNG seed when temperature > 0          */
    const char* json_schema;            /* Optional JSON Schema -> Jump-Ahead FSM */
    bool enable_jump_ahead_fsm;         /* Default true when json_schema != NULL  */
    bool enable_speculative_decode;     /* Default true: lossless N-gram verify   */
    uint32_t speculative_draft_tokens;  /* 0 = auto (3 drafts -> M=4 SDOT GEMM)   */
    bool continue_conversation;         /* Default false: reset KV to prefix; true: incremental multi-turn */
    uint32_t top_k;                     /* 0 = disabled (default); >0 keeps top-K candidates when temperature > 0 */
    float top_p;                        /* <=0 or >=1 = disabled (default 1.0f); (0,1) enables nucleus sampling */
    float min_p;                        /* <=0 or >=1 = disabled (default 0.0f); (0,1) keeps p_i >= min_p * p_max */
    float repeat_penalty;               /* <=1.0f = disabled (default 1.0f); >1.0f (e.g. 1.10f) penalizes recent tokens */
    uint32_t penalty_last_n;            /* Recent prompt+output window for repeat_penalty (default 64, max 256; 0 = off) */
} prt_generation_options_t;

/* Return false from callback to abort generation early. */
typedef bool (*prt_token_callback_fn)(
    const char* token_utf8,
    uint32_t token_id,
    bool is_jump_ahead_fast_token,
    void* user_data
);

/* Opaque Handles */
typedef struct prt_engine_s prt_engine_t;
typedef struct prt_session_s prt_session_t;

/* ── Lifecycle & Probing API ──────────────────────────────────────────── */

PRT_API const char* prt_version_string(void);
PRT_API uint32_t prt_abi_version(void);
PRT_API const char* prt_status_message(prt_status_t status);
PRT_API prt_status_t prt_probe_capabilities(prt_capabilities_t* out_caps);
PRT_API prt_engine_config_t prt_default_engine_config(void);
PRT_API prt_generation_options_t prt_default_generation_options(void);

/* Load GGUF model via read-only mmap and initialize hardware backend + static arena. */
PRT_API prt_status_t prt_engine_create(
    const char* gguf_model_path,
    const prt_engine_config_t* config,
    prt_engine_t** out_engine
);

PRT_API void prt_engine_destroy(prt_engine_t* engine);

PRT_API prt_model_family_t prt_engine_model_family(const prt_engine_t* engine);
PRT_API prt_chat_template_t prt_engine_chat_template(const prt_engine_t* engine);
PRT_API uint32_t prt_engine_embedding_dim(const prt_engine_t* engine);
PRT_API prt_backend_type_t prt_engine_active_backend(const prt_engine_t* engine);
PRT_API uint64_t prt_engine_weight_bytes(const prt_engine_t* engine);
PRT_API prt_status_t prt_engine_get_memory_stats(
    const prt_engine_t* engine,
    prt_memory_stats_t* out_stats
);

/* Set background/foreground state explicitly on iOS to guard Metal command submission. */
PRT_API void prt_engine_notify_app_foreground(prt_engine_t* engine, bool is_foreground);

/* ── Session & High-Level Structured Multimodal APIs ──────────────────── */

PRT_API prt_status_t prt_session_create(
    prt_engine_t* engine,
    prt_session_t** out_session
);

PRT_API void prt_session_reset(prt_session_t* session, bool keep_pinned_prefix);
PRT_API void prt_session_destroy(prt_session_t* session);

/*
 * Thread-safe atomic cancellation for an active generation / vision encode call.
 * Safe to invoke from UI/main thread while another thread is inside prt_session_generate().
 */
PRT_API void prt_session_cancel(prt_session_t* session);
PRT_API void prt_session_clear_cancel(prt_session_t* session);

/* Query resolved context capacity / active KV length / KV quantization, and release unused KV RAM pages. */
PRT_API uint32_t prt_session_max_context_tokens(const prt_session_t* session);
PRT_API uint32_t prt_session_current_context_tokens(const prt_session_t* session);
PRT_API prt_kv_quant_t prt_session_kv_quant(const prt_session_t* session);
PRT_API void prt_session_trim_unused_kv(prt_session_t* session);

/* Pin a system prompt / schema prefix into the quantized KV cache for 0-cost reuse. */
PRT_API prt_status_t prt_session_pin_system_prefix(
    prt_session_t* session,
    const char* system_prompt_utf8
);

/*
 * Non-contiguous Pinned KV Spans `[start_token, end_token)` (e.g. dynamically injected
 * `<tools>...</tools>` schemas, strict negative rubric clauses, or exact entity IDs):
 * - Protected from sliding-window eviction (`evict_middle` compacts unpinned tokens around them).
 * - Under `PRT_KV_QUANT_TURBO3_2ZONE` (and `LastKV` models), kept in exact full/FP16 precision.
 */
PRT_API prt_status_t prt_session_pin_span(
    prt_session_t* session,
    uint32_t start_token,
    uint32_t end_token
);
PRT_API void prt_session_clear_pinned_spans(prt_session_t* session);
PRT_API uint32_t prt_session_pinned_span_count(const prt_session_t* session);

/*
 * Configure MIT Quest training-free 16-token page bounding-box pruning budget under
 * `PRT_KV_QUANT_TURBO3_2ZONE` (default `256` pages = `4,096` Far-Zone tokens; `0` disables
 * pruning for exact full scan; `> 0` evaluates only the top-`max_far_pages` pages per head).
 */
PRT_API prt_status_t prt_session_set_quest_page_budget(
    prt_session_t* session,
    uint32_t max_far_pages
);
PRT_API uint32_t prt_session_quest_page_budget(const prt_session_t* session);

/*
 * Rolling Context Compaction for Long / Infinite On-Device Multi-Turn Sessions:
 * Summarizes the active resident KV context incrementally (0 re-prefill of prior turns),
 * rewinds the session while preserving any pinned system prefix, re-prefills the compacted
 * memory exchange in the model's native chat template, and reclaims freed physical KV RAM
 * pages via OS `madvise` — typically shrinking active KV tokens by 70%-95%.
 * - summary_instruction_utf8: optional custom summary directive (NULL = default factual summary).
 * - max_summary_tokens: summary token budget (0 = auto 128 tokens).
 */
PRT_API prt_status_t prt_session_compact_context(
    prt_session_t* session,
    const char* summary_instruction_utf8,
    uint32_t max_summary_tokens,
    char* out_summary_buf,
    size_t out_summary_cap,
    size_t* out_summary_len,
    prt_perf_metrics_t* out_metrics
);

/*
 * Save / restore active quantized KV cache & recurrent/PLE/QSA state to a compact .kvsnap file
 * for instant cross-session switching and app relaunch resume (~50ms TTFT, 0 re-prefill).
 * Validates model fingerprint, KV quantization mode, dimensions, and payload checksum on load.
 */
PRT_API prt_status_t prt_session_save_kv_snapshot(
    const prt_session_t* session,
    const char* snapshot_path
);

PRT_API prt_status_t prt_session_load_kv_snapshot(
    prt_session_t* session,
    const char* snapshot_path
);

/*
 * Format an OpenAI-style array of chat messages into the model's exact prompt string.
 * - optional_engine: used when tmpl == PRT_CHAT_TEMPLATE_AUTO and to resolve model-specific
 *   BOS / <think> tags (e.g. Qwen3/4, MiniCPM-V 4.7/5, DeepSeek-R1); may be NULL when tmpl != AUTO.
 * - If out_prompt_buf == NULL or out_prompt_buf_cap == 0, writes required UTF-8 byte length
 *   (excluding NUL) to *out_prompt_len and returns PRT_OK.
 */
PRT_API prt_status_t prt_format_chat_prompt(
    const prt_engine_t* optional_engine,
    prt_chat_template_t tmpl,
    const prt_chat_message_t* messages,
    size_t num_messages,
    bool add_generation_prompt,
    bool enable_thinking,
    char* out_prompt_buf,
    size_t out_prompt_buf_cap,
    size_t* out_prompt_len
);

/*
 * High-level multi-turn chat generation with automatic GGUF chat template formatting
 * and O(1) Longest-Common-Prefix (LCP) KV cache reuse across turns.
 */
PRT_API prt_status_t prt_session_chat(
    prt_session_t* session,
    const prt_chat_message_t* messages,
    size_t num_messages,
    const prt_image_view_t* optional_image,
    const prt_generation_options_t* options,
    bool enable_thinking,
    prt_token_callback_fn callback,
    void* callback_user_data,
    char* out_text_buf,
    size_t out_text_buf_cap,
    size_t* out_text_len,
    prt_perf_metrics_t* out_metrics
);

/*
 * General multimodal / text generation (supports optional JSON Schema constraint).
 * Writes NUL-terminated UTF-8 output into out_text_buf.
 */
PRT_API prt_status_t prt_session_generate(
    prt_session_t* session,
    const char* prompt_utf8,
    const prt_image_view_t* optional_image,
    const prt_generation_options_t* options,
    prt_token_callback_fn callback,
    void* callback_user_data,
    char* out_text_buf,
    size_t out_text_buf_cap,
    size_t* out_text_len,
    prt_perf_metrics_t* out_metrics
);

/*
 * Multi-Image Multimodal Generation & Multi-Turn Chat:
 * Encodes `num_images` images (`0..N`) and interleaves them at `<image>` / `<|image_pad|>` / `<__media__>`
 * placeholders (or sequentially at the start of the user turn when placeholders are omitted).
 */
PRT_API prt_status_t prt_session_generate_images(
    prt_session_t* session,
    const char* prompt_utf8,
    const prt_image_view_t* images,
    size_t num_images,
    const prt_generation_options_t* options,
    prt_token_callback_fn callback,
    void* callback_user_data,
    char* out_text_buf,
    size_t out_text_buf_cap,
    size_t* out_text_len,
    prt_perf_metrics_t* out_metrics
);

PRT_API prt_status_t prt_session_chat_images(
    prt_session_t* session,
    const prt_chat_message_t* messages,
    size_t num_messages,
    const prt_image_view_t* images,
    size_t num_images,
    const prt_generation_options_t* options,
    bool enable_thinking,
    prt_token_callback_fn callback,
    void* callback_user_data,
    char* out_text_buf,
    size_t out_text_buf_cap,
    size_t* out_text_len,
    prt_perf_metrics_t* out_metrics
);

/*
 * Scenario 1: Offline Receipt / Document / Screenshot -> Strictly Valid Typed JSON.
 * Uses Compressed FSM Jump-Ahead Decoding to fast-forward deterministic JSON keys.
 */
PRT_API prt_status_t prt_extract_json(
    prt_session_t* session,
    const prt_image_view_t* image,
    const char* instruction_utf8,
    const char* json_schema_utf8,
    char* out_json_buf,
    size_t out_json_buf_cap,
    size_t* out_json_len,
    prt_perf_metrics_t* out_metrics
);

/*
 * Scenario 2: In-App Offline Function Calling & Multimodal Intent Router.
 * tools_json_utf8 accepts an array of tool definitions:
 *   [{"name":"add_expense","description":"...","parameters":{...JSON Schema...}}]
 * Outputs strictly valid JSON: {"tool":"<name>","arguments":{...}}
 */
PRT_API prt_status_t prt_route_tool_call(
    prt_session_t* session,
    const char* user_query_utf8,
    const prt_image_view_t* optional_image,
    const char* tools_json_utf8,
    char* out_tool_call_json_buf,
    size_t out_tool_call_json_cap,
    size_t* out_tool_call_len,
    prt_perf_metrics_t* out_metrics
);

/*
 * Scenario 1B: Asynchronous NPU + GPU Overlapped Album / Document Batch Pipeline.
 * Encodes image N+1 on Vision queue while decoding JSON for image N on LLM queue.
 */
typedef void (*prt_batch_item_callback_fn)(
    size_t item_index,
    prt_status_t item_status,
    const char* json_utf8,
    const prt_perf_metrics_t* item_metrics,
    void* user_data
);

PRT_API prt_status_t prt_extract_json_batch_pipelined(
    prt_engine_t* engine,
    const prt_image_view_t* images,
    size_t num_images,
    const char* instruction_utf8,
    const char* json_schema_utf8,
    prt_batch_item_callback_fn item_callback,
    void* user_data,
    prt_perf_metrics_t* out_aggregate_metrics
);

/*
 * Scenario 3: On-Device RAG, Semantic Search & Deduplication Embeddings.
 * Extracts pre-LM-head normalized hidden states (skipping the vocab_size LM head!),
 * pools across tokens (AUTO / MEAN / CLS / LAST), and optionally L2-normalizes to unit length.
 */
PRT_API prt_status_t prt_session_embed_text(
    prt_session_t* session,
    const char* text_utf8,
    prt_pooling_type_t pooling,
    bool l2_normalize,
    float* out_embedding,
    size_t out_embedding_cap,
    uint32_t* out_prompt_tokens
);

/* SIMD-accelerated cosine similarity between two float vectors of length dim. */
PRT_API float prt_cosine_similarity(
    const float* vec_a,
    const float* vec_b,
    size_t dim
);

#ifdef __cplusplus
}
#endif

#endif /* POCKET_RT_H */
