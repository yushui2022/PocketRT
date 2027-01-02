#include "runtime_helpers.hpp"
#include "../../backends/arm_neon_cpu/arm_neon_cpu_dotprod.hpp"

#include <algorithm>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <queue>
#include <string>
#include <thread>
#include <vector>

#if defined(__APPLE__)
#  include <sys/sysctl.h>
#elif defined(__ANDROID__)
#  include <sys/system_properties.h>
#endif

// ── C ABI Implementation (`pocket_rt.h`) ────────────────────────────────────

namespace pocketrt {

prt_chat_template_t EngineImpl::detected_chat_template() const noexcept {
    const std::string& ct = tokenizer_.raw_chat_template();
    if (!ct.empty()) {
        if (ct.find("<|im_start|>") != std::string::npos) {
            return (ct.find("<end_of_utterance>") != std::string::npos)
                ? PRT_CHAT_TEMPLATE_SMOLVLM
                : PRT_CHAT_TEMPLATE_CHATML;
        }
        if (ct.find("<|start_header_id|>") != std::string::npos &&
            ct.find("<|end_header_id|>") != std::string::npos) {
            return PRT_CHAT_TEMPLATE_LLAMA3;
        }
        if (ct.find("<start_of_turn>") != std::string::npos || ct.find("<|turn>") != std::string::npos) {
            return PRT_CHAT_TEMPLATE_GEMMA;
        }
        if (ct.find("<|end|>") != std::string::npos &&
            (ct.find("<|user|>") != std::string::npos ||
             ct.find("<|assistant|>") != std::string::npos ||
             ct.find("'<|' +") != std::string::npos)) {
            return PRT_CHAT_TEMPLATE_PHI3;
        }
        if (ct.find("<\xEF\xBD\x9C" "User\xEF\xBD\x9C>") != std::string::npos ||
            ct.find("<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>") != std::string::npos) {
            return PRT_CHAT_TEMPLATE_DEEPSEEK_R1;
        }
        if (ct.find("[INST]") != std::string::npos) {
            return PRT_CHAT_TEMPLATE_MISTRAL;
        }
        if (ct.find("<end_of_utterance>") != std::string::npos) {
            return PRT_CHAT_TEMPLATE_SMOLVLM;
        }
    }

    const std::string& arch = hp_.arch_name;
    if (arch == "gemma" || arch == "gemma2" || arch == "gemma3" || arch == "gemma4") return PRT_CHAT_TEMPLATE_GEMMA;
    if (arch == "phi2" || arch == "phi3") return PRT_CHAT_TEMPLATE_PHI3;
    if (arch == "mistral" || arch == "ministral" || arch == "mistral3") return PRT_CHAT_TEMPLATE_MISTRAL;
    if (arch == "deepseek" || arch == "deepseek2") return PRT_CHAT_TEMPLATE_DEEPSEEK_R1;
    if (arch == "smolvlm" || hp_.family == PRT_FAMILY_SMOLVLM2) return PRT_CHAT_TEMPLATE_SMOLVLM;
    if (arch == "llama") {
        if (tokenizer_.has_special_token("<|start_header_id|>")) return PRT_CHAT_TEMPLATE_LLAMA3;
        if (tokenizer_.has_special_token("[INST]")) return PRT_CHAT_TEMPLATE_MISTRAL;
    }
    return PRT_CHAT_TEMPLATE_CHATML;
}

namespace {

prt_status_t format_chat_messages_str(
    const EngineImpl* opt_eng,
    prt_chat_template_t tmpl,
    const prt_chat_message_t* messages,
    size_t num_messages,
    bool add_gen_prompt,
    bool enable_thinking,
    std::string& out
) {
    if (num_messages > 0 && !messages) return PRT_ERR_INVALID_ARGUMENT;
    if (tmpl == PRT_CHAT_TEMPLATE_AUTO) {
        tmpl = opt_eng ? opt_eng->detected_chat_template() : PRT_CHAT_TEMPLATE_CHATML;
    }
    if (tmpl < PRT_CHAT_TEMPLATE_CHATML || tmpl > PRT_CHAT_TEMPLATE_SMOLVLM) {
        return PRT_ERR_INVALID_ARGUMENT;
    }

    out.clear();
    out.reserve(num_messages * 96 + 64);

    auto safe_role = [](const char* r) -> const char* { return (r && r[0] != '\0') ? r : "user"; };
    auto safe_str  = [](const char* s) -> const char* { return s ? s : ""; };

    switch (tmpl) {
        case PRT_CHAT_TEMPLATE_CHATML: {
            if (opt_eng) {
                const auto& tok = opt_eng->tokenizer();
                const std::string& rct = tok.raw_chat_template();
                if (!tok.should_add_bos() && !tok.bos_token_raw().empty() &&
                    rct.size() >= 12 && rct.substr(0, 24).find("bos_token") != std::string::npos) {
                    out += tok.bos_token_raw();
                }
            }
            for (size_t i = 0; i < num_messages; ++i) {
                out += "<|im_start|>";
                out += safe_role(messages[i].role);
                out += '\n';
                out += safe_str(messages[i].content);
                out += "<|im_end|>\n";
            }
            if (add_gen_prompt) {
                out += "<|im_start|>assistant\n";
                if (opt_eng) {
                    const auto& tok = opt_eng->tokenizer();
                    const std::string& rct = tok.raw_chat_template();
                    const bool is_qwen4_effort = opt_eng->hparams().is_qwen4 ||
                                                 (rct.find("effort == 'off'") != std::string::npos);
                    if (is_qwen4_effort) {
                        out += enable_thinking ? "<think>" : "<think></think>";
                    } else if (tok.has_think_token() &&
                               (rct.empty() || rct.find("enable_thinking") != std::string::npos ||
                                rct.find("<think>") != std::string::npos)) {
                        out += enable_thinking ? "<think>\n" : "<think>\n\n</think>\n\n";
                    }
                }
            }
            break;
        }

        case PRT_CHAT_TEMPLATE_LLAMA3: {
            if (!opt_eng || opt_eng->tokenizer().has_special_token("<|begin_of_text|>")) {
                out += "<|begin_of_text|>";
            }
            for (size_t i = 0; i < num_messages; ++i) {
                out += "<|start_header_id|>";
                out += safe_role(messages[i].role);
                out += "<|end_header_id|>\n\n";
                out += safe_str(messages[i].content);
                out += "<|eot_id|>";
            }
            if (add_gen_prompt) {
                out += "<|start_header_id|>assistant<|end_header_id|>\n\n";
            }
            break;
        }

        case PRT_CHAT_TEMPLATE_GEMMA: {
            const bool is_g4 = opt_eng && (opt_eng->hparams().arch_name == "gemma4" ||
                opt_eng->tokenizer().raw_chat_template().find("<|turn>") != std::string::npos);
            const char* t_open  = is_g4 ? "<|turn>" : "<start_of_turn>";
            const char* t_close = is_g4 ? "<turn|>\n" : "<end_of_turn>\n";
            std::string sys_prefix;
            for (size_t i = 0; i < num_messages; ++i) {
                const char* role = safe_role(messages[i].role);
                const char* content = safe_str(messages[i].content);
                if (std::strcmp(role, "system") == 0) {
                    if (!sys_prefix.empty()) sys_prefix += "\n\n";
                    sys_prefix += content;
                    continue;
                }
                if (is_g4 && !sys_prefix.empty()) {
                    out += t_open; out += "system\n";
                    if (enable_thinking) out += "<|think|>\n";
                    out += sys_prefix; out += t_close;
                    sys_prefix.clear();
                }
                const char* g_role = (std::strcmp(role, "assistant") == 0 || std::strcmp(role, "model") == 0)
                    ? "model" : "user";
                out += t_open; out += g_role; out += '\n';
                if (!sys_prefix.empty() && std::strcmp(g_role, "user") == 0) {
                    out += sys_prefix;
                    if (content[0] != '\0') { out += "\n\n"; out += content; }
                    sys_prefix.clear();
                } else {
                    out += content;
                }
                out += t_close;
            }
            if (!sys_prefix.empty()) {
                out += t_open; out += is_g4 ? "system\n" : "user\n";
                if (is_g4 && enable_thinking) out += "<|think|>\n";
                out += sys_prefix; out += t_close;
            }
            if (is_g4 && enable_thinking && (num_messages == 0 || std::strcmp(safe_role(messages[0].role), "system") != 0)) {
                out += t_open; out += "system\n<|think|>\n"; out += t_close;
            }
            if (add_gen_prompt) { out += t_open; out += "model\n"; }
            break;
        }

        case PRT_CHAT_TEMPLATE_PHI3: {
            for (size_t i = 0; i < num_messages; ++i) {
                out += "<|";
                out += safe_role(messages[i].role);
                out += "|>\n";
                out += safe_str(messages[i].content);
                out += "<|end|>\n";
            }
            if (add_gen_prompt) {
                out += "<|assistant|>\n";
            }
            break;
        }

        case PRT_CHAT_TEMPLATE_MISTRAL: {
            const bool has_sys_tag = opt_eng && opt_eng->tokenizer().has_special_token("[SYSTEM_PROMPT]");
            std::string sys_prefix;
            for (size_t i = 0; i < num_messages; ++i) {
                const char* role = safe_role(messages[i].role);
                const char* content = safe_str(messages[i].content);
                if (std::strcmp(role, "system") == 0) {
                    if (!sys_prefix.empty()) sys_prefix += "\n\n";
                    sys_prefix += content;
                    continue;
                }
                if (has_sys_tag && !sys_prefix.empty()) {
                    out += "[SYSTEM_PROMPT]"; out += sys_prefix; out += "[/SYSTEM_PROMPT]";
                    sys_prefix.clear();
                }
                if (std::strcmp(role, "assistant") == 0) {
                    if (!has_sys_tag) out += ' ';
                    out += content;
                    out += "</s>";
                } else {
                    out += has_sys_tag ? "[INST]" : "[INST] ";
                    if (!sys_prefix.empty()) {
                        out += sys_prefix;
                        if (content[0] != '\0') { out += "\n\n"; out += content; }
                        sys_prefix.clear();
                    } else {
                        out += content;
                    }
                    out += has_sys_tag ? "[/INST]" : " [/INST]";
                }
            }
            if (!sys_prefix.empty()) {
                out += has_sys_tag ? "[SYSTEM_PROMPT]" : "[INST] ";
                out += sys_prefix;
                out += has_sys_tag ? "[/SYSTEM_PROMPT]" : " [/INST]";
            }
            break;
        }

        case PRT_CHAT_TEMPLATE_DEEPSEEK_R1: {
            static constexpr const char* kDsBos  = "<\xEF\xBD\x9C" "begin\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>";
            static constexpr const char* kDsEos  = "<\xEF\xBD\x9C" "end\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>";
            static constexpr const char* kDsUser = "<\xEF\xBD\x9C" "User\xEF\xBD\x9C>";
            static constexpr const char* kDsAsst = "<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>";
            if (!opt_eng || opt_eng->tokenizer().has_special_token(kDsBos)) {
                out += kDsBos;
            }
            for (size_t i = 0; i < num_messages; ++i) {
                const char* role = safe_role(messages[i].role);
                const char* content = safe_str(messages[i].content);
                if (std::strcmp(role, "system") == 0) {
                    out += content;
                } else if (std::strcmp(role, "assistant") == 0) {
                    out += kDsAsst;
                    out += content;
                    out += kDsEos;
                } else {
                    out += kDsUser;
                    out += content;
                }
            }
            if (add_gen_prompt) {
                out += kDsAsst;
                out += enable_thinking ? "<think>\n" : "<think>\n\n</think>\n\n";
            }
            break;
        }

        case PRT_CHAT_TEMPLATE_SMOLVLM: {
            out += "<|im_start|>";
            for (size_t i = 0; i < num_messages; ++i) {
                std::string cap = safe_role(messages[i].role);
                if (!cap.empty() && cap[0] >= 'a' && cap[0] <= 'z') cap[0] = static_cast<char>(cap[0] - 32);
                out += cap;
                out += ": ";
                out += safe_str(messages[i].content);
                out += "<end_of_utterance>\n";
            }
            if (add_gen_prompt) {
                out += "Assistant:";
            }
            break;
        }

        default:
            return PRT_ERR_INVALID_ARGUMENT;
    }
    return PRT_OK;
}

} // namespace
} // namespace pocketrt

struct prt_engine_s {
    pocketrt::EngineImpl impl;
};

struct prt_session_s {
    std::unique_ptr<pocketrt::SessionImpl> impl;
};

extern "C" {

#define PRT_CAPI_TRY try {
#define PRT_CAPI_CATCH_STATUS \
    } catch (const std::bad_alloc&) { \
        return PRT_ERR_MEMORY_BUDGET_EXCEEDED; \
    } catch (...) { \
        return PRT_ERR_INTERNAL; \
    }
#define PRT_CAPI_CATCH_VOID \
    } catch (...) {}

const char* prt_version_string(void) {
    return "0.3.2";
}

uint32_t prt_abi_version(void) {
    return PRT_ABI_VERSION_CURRENT;
}

const char* prt_status_message(prt_status_t status) {
    switch (status) {
        case PRT_OK: return "OK";
        case PRT_ERR_INVALID_ARGUMENT: return "Invalid argument";
        case PRT_ERR_IO_MMAP_FAILED: return "Failed to open or mmap GGUF model file";
        case PRT_ERR_CORRUPT_GGUF: return "Corrupt or incomplete GGUF file";
        case PRT_ERR_UNSUPPORTED_ARCH: return "Unsupported model architecture in slim build";
        case PRT_ERR_UNSUPPORTED_QUANT: return "Unsupported tensor quantization format";
        case PRT_ERR_MEMORY_BUDGET_EXCEEDED: return "Operation exceeds configured dirty RAM budget";
        case PRT_ERR_BACKEND_UNAVAILABLE: return "Requested hardware backend is unavailable";
        case PRT_ERR_SCHEMA_INVALID: return "Invalid JSON Schema or tool catalog JSON";
        case PRT_ERR_CANCELLED: return "Generation cancelled by caller callback";
        case PRT_ERR_BUFFER_TOO_SMALL: return "Output buffer capacity is smaller than generated string + NUL";
        case PRT_ERR_JSON_INCOMPLETE: return "Structured JSON generation stopped before schema completion";
        default: return "Internal runtime error";
    }
}

prt_status_t prt_probe_capabilities(prt_capabilities_t* out_caps) {
    if (!out_caps) return PRT_ERR_INVALID_ARGUMENT;
    std::memset(out_caps, 0, sizeof(*out_caps));
    PRT_CAPI_TRY
    out_caps->total_physical_ram_bytes = pocketrt::query_total_physical_ram_bytes();
    out_caps->recommended_tier = pocketrt::recommend_memory_tier(out_caps->total_physical_ram_bytes);
    out_caps->cpu_logical_cores = pocketrt::query_logical_cpu_cores();

#if defined(__aarch64__) || defined(_M_ARM64)
    out_caps->has_arm_neon = true;
    out_caps->has_arm_dotprod = pocketrt::has_runtime_arm_dotprod();
    out_caps->has_arm_i8mm = pocketrt::has_runtime_arm_i8mm();
#endif

#if defined(__APPLE__)
    out_caps->has_apple_metal = true;
    out_caps->has_apple_coreml_ane = true;
    size_t len = sizeof(out_caps->device_name) - 1;
    if (::sysctlbyname("machdep.cpu.brand_string", out_caps->device_name, &len, nullptr, 0) != 0 ||
        out_caps->device_name[0] == '\0') {
        len = sizeof(out_caps->device_name) - 1;
        ::sysctlbyname("hw.machine", out_caps->device_name, &len, nullptr, 0);
    }
#else
    auto vk = pocketrt::create_vulkan_backend(nullptr);
    out_caps->has_vulkan_compute = (vk != nullptr);
    auto qnn = pocketrt::create_qnn_htp_plugin_accelerator(nullptr);
    out_caps->has_qualcomm_qnn_plugin = (qnn && qnn->is_available());
#  if defined(__ANDROID__)
    char model[PROP_VALUE_MAX] = {0}, soc[PROP_VALUE_MAX] = {0};
    __system_property_get("ro.product.model", model);
    __system_property_get("ro.soc.model", soc);
    if (soc[0] == '\0') __system_property_get("ro.hardware", soc);
    if (model[0] != '\0' && soc[0] != '\0' && vk) {
        std::snprintf(out_caps->device_name, sizeof(out_caps->device_name), "%s (%s) / %s", model, soc, vk->name());
    } else if (model[0] != '\0' && soc[0] != '\0') {
        std::snprintf(out_caps->device_name, sizeof(out_caps->device_name), "%s (%s)", model, soc);
    } else if (vk) {
        std::snprintf(out_caps->device_name, sizeof(out_caps->device_name), "%s", vk->name());
    } else if (model[0] != '\0') {
        std::snprintf(out_caps->device_name, sizeof(out_caps->device_name), "%s", model);
    } else {
        std::snprintf(out_caps->device_name, sizeof(out_caps->device_name), "Android Arm64 Device");
    }
#  else
    if (vk) {
        std::snprintf(out_caps->device_name, sizeof(out_caps->device_name), "%s", vk->name());
    } else {
        std::snprintf(out_caps->device_name, sizeof(out_caps->device_name), "Linux Arm64 Host");
    }
#  endif
#endif
    return PRT_OK;
    PRT_CAPI_CATCH_STATUS
}

prt_engine_config_t prt_default_engine_config(void) {
    prt_engine_config_t cfg {};
    cfg.struct_size = sizeof(prt_engine_config_t);
    cfg.backend = PRT_BACKEND_AUTO;
    cfg.vision_accel = PRT_VISION_ACCEL_AUTO;
    cfg.memory_tier = PRT_MEM_TIER_AUTO;
    cfg.max_context_tokens = 0;
    cfg.max_image_slices = 0;
    cfg.num_threads = 0;
    cfg.max_dirty_ram_bytes = 0;
    cfg.coreml_vit_bundle_path = nullptr;
    cfg.qnn_plugin_lib_path = nullptr;
    cfg.enable_template_patch_cache = true;
    cfg.enable_prefix_kv_pinning = true;
    cfg.mmproj_gguf_path = nullptr;
    cfg.kv_quant = PRT_KV_QUANT_AUTO;
    cfg.sliding_window_sink_tokens = 0;
    return cfg;
}

prt_generation_options_t prt_default_generation_options(void) {
    prt_generation_options_t opts {};
    opts.struct_size = sizeof(prt_generation_options_t);
    opts.max_new_tokens = 256;
    opts.temperature = 0.0f;
    opts.seed = 42;
    opts.json_schema = nullptr;
    opts.enable_jump_ahead_fsm = true;
    opts.enable_speculative_decode = true;
    opts.speculative_draft_tokens = 0; // auto: K=1 for Qwen4 single-layer MTP, K=3 for N-gram Prompt-Lookup
    opts.continue_conversation = false;
    opts.top_k = 0;
    opts.top_p = 1.0f;
    opts.min_p = 0.0f;
    opts.repeat_penalty = 1.0f;
    opts.penalty_last_n = 64;
    return opts;
}

static prt_status_t normalize_engine_config_abi(
    const prt_engine_config_t* src,
    prt_engine_config_t& dst
) noexcept {
    dst = prt_default_engine_config();
    if (!src) return PRT_OK;
    if (src->struct_size == 0) {
        dst = *src;
        dst.struct_size = sizeof(prt_engine_config_t);
        return PRT_OK;
    }
    if (src->struct_size < sizeof(size_t) + sizeof(prt_backend_type_t) || src->struct_size > 4096u) {
        return PRT_ERR_INVALID_ARGUMENT;
    }
    std::memcpy(&dst, src, std::min(src->struct_size, sizeof(prt_engine_config_t)));
    dst.struct_size = sizeof(prt_engine_config_t);
    return PRT_OK;
}

static prt_status_t normalize_generation_options_abi(
    const prt_generation_options_t* src,
    prt_generation_options_t& dst
) noexcept {
    dst = prt_default_generation_options();
    if (!src) return PRT_OK;
    if (src->struct_size == 0) {
        dst = *src;
        dst.struct_size = sizeof(prt_generation_options_t);
        return PRT_OK;
    }
    if (src->struct_size < sizeof(size_t) + sizeof(uint32_t) || src->struct_size > 4096u) {
        return PRT_ERR_INVALID_ARGUMENT;
    }
    std::memcpy(&dst, src, std::min(src->struct_size, sizeof(prt_generation_options_t)));
    dst.struct_size = sizeof(prt_generation_options_t);
    return PRT_OK;
}

prt_status_t prt_engine_create(
    const char* gguf_model_path,
    const prt_engine_config_t* config,
    prt_engine_t** out_engine
) {
    if (!gguf_model_path || !out_engine) return PRT_ERR_INVALID_ARGUMENT;
    *out_engine = nullptr;

    PRT_CAPI_TRY
    prt_engine_config_t cfg {};
    prt_status_t cst = normalize_engine_config_abi(config, cfg);
    if (cst != PRT_OK) return cst;
    auto holder = std::make_unique<prt_engine_s>();
    prt_status_t st = holder->impl.init(gguf_model_path, cfg);
    if (st != PRT_OK) return st;

    *out_engine = holder.release();
    return PRT_OK;
    PRT_CAPI_CATCH_STATUS
}

void prt_engine_destroy(prt_engine_t* engine) {
    PRT_CAPI_TRY
    delete engine;
    PRT_CAPI_CATCH_VOID
}

prt_model_family_t prt_engine_model_family(const prt_engine_t* engine) {
    return engine ? engine->impl.hparams().family : PRT_FAMILY_UNKNOWN;
}

prt_chat_template_t prt_engine_chat_template(const prt_engine_t* engine) {
    return engine ? engine->impl.detected_chat_template() : PRT_CHAT_TEMPLATE_CHATML;
}

uint32_t prt_engine_embedding_dim(const prt_engine_t* engine) {
    return engine ? engine->impl.hparams().hidden_dim : 0u;
}

prt_backend_type_t prt_engine_active_backend(const prt_engine_t* engine) {
    return engine ? engine->impl.backend().type() : PRT_BACKEND_CPU_REF;
}

uint64_t prt_engine_weight_bytes(const prt_engine_t* engine) {
    return engine ? engine->impl.weight_bytes() : 0;
}

prt_status_t prt_engine_get_memory_stats(
    const prt_engine_t* engine,
    prt_memory_stats_t* out_stats
) {
    if (!engine || !out_stats) return PRT_ERR_INVALID_ARGUMENT;
    std::memset(out_stats, 0, sizeof(*out_stats));
    out_stats->mmap_clean_weight_bytes = engine->impl.total_mmap_weight_bytes();
    out_stats->arena_capacity_bytes = engine->impl.last_arena_capacity_bytes();
    out_stats->kv_cache_allocated_bytes = engine->impl.last_kv_committed_bytes();
    out_stats->arena_peak_used_bytes = engine->impl.last_arena_peak_bytes();
    out_stats->os_phys_footprint_bytes = pocketrt::query_os_phys_footprint_bytes();
    out_stats->budget_limit_bytes = engine->impl.memory_policy().max_dirty_ram_bytes;
    out_stats->decode_heap_alloc_count = pocketrt::DecodeAllocationTracker::violation_count();
    return PRT_OK;
}

void prt_engine_notify_app_foreground(prt_engine_t* engine, bool is_foreground) {
    if (engine) engine->impl.notify_app_foreground(is_foreground);
}

prt_status_t prt_session_create(prt_engine_t* engine, prt_session_t** out_session) {
    if (!engine || !out_session) return PRT_ERR_INVALID_ARGUMENT;
    *out_session = nullptr;

    PRT_CAPI_TRY
    auto s = std::make_unique<prt_session_s>();
    s->impl = std::make_unique<pocketrt::SessionImpl>(engine->impl);
    prt_status_t st = s->impl->init();
    if (st != PRT_OK) return st;

    *out_session = s.release();
    return PRT_OK;
    PRT_CAPI_CATCH_STATUS
}

void prt_session_reset(prt_session_t* session, bool keep_pinned_prefix) {
    PRT_CAPI_TRY
    if (session && session->impl) session->impl->reset(keep_pinned_prefix);
    PRT_CAPI_CATCH_VOID
}

void prt_session_destroy(prt_session_t* session) {
    PRT_CAPI_TRY
    delete session;
    PRT_CAPI_CATCH_VOID
}

void prt_session_cancel(prt_session_t* session) {
    if (session && session->impl) session->impl->cancel();
}

void prt_session_clear_cancel(prt_session_t* session) {
    if (session && session->impl) session->impl->clear_cancel();
}

uint32_t prt_session_max_context_tokens(const prt_session_t* session) {
    return (session && session->impl) ? session->impl->kv_cache().max_seq_len() : 0u;
}

uint32_t prt_session_current_context_tokens(const prt_session_t* session) {
    return (session && session->impl) ? session->impl->kv_cache().current_len() : 0u;
}

prt_kv_quant_t prt_session_kv_quant(const prt_session_t* session) {
    return (session && session->impl) ? session->impl->kv_cache().kv_quant() : PRT_KV_QUANT_Q8_0;
}

void prt_session_trim_unused_kv(prt_session_t* session) {
    if (session && session->impl) session->impl->trim_unused_kv();
}

prt_status_t prt_session_pin_system_prefix(
    prt_session_t* session,
    const char* system_prompt_utf8
) {
    if (!session || !session->impl) return PRT_ERR_INVALID_ARGUMENT;
    PRT_CAPI_TRY
    return session->impl->pin_system_prefix(system_prompt_utf8);
    PRT_CAPI_CATCH_STATUS
}

prt_status_t prt_session_pin_span(
    prt_session_t* session,
    uint32_t start_token,
    uint32_t end_token
) {
    if (!session || !session->impl) return PRT_ERR_INVALID_ARGUMENT;
    return session->impl->pin_span(start_token, end_token);
}

void prt_session_clear_pinned_spans(prt_session_t* session) {
    if (session && session->impl) session->impl->clear_pinned_spans();
}

uint32_t prt_session_pinned_span_count(const prt_session_t* session) {
    return (session && session->impl) ? session->impl->pinned_span_count() : 0u;
}

prt_status_t prt_session_set_quest_page_budget(
    prt_session_t* session,
    uint32_t max_far_pages
) {
    if (!session || !session->impl) return PRT_ERR_INVALID_ARGUMENT;
    session->impl->set_quest_page_budget(max_far_pages);
    return PRT_OK;
}

uint32_t prt_session_quest_page_budget(const prt_session_t* session) {
    return (session && session->impl) ? session->impl->quest_page_budget() : 0u;
}

prt_status_t prt_session_save_kv_snapshot(
    const prt_session_t* session,
    const char* snapshot_path
) {
    if (!session || !session->impl) return PRT_ERR_INVALID_ARGUMENT;
    PRT_CAPI_TRY
    return session->impl->save_kv_snapshot(snapshot_path);
    PRT_CAPI_CATCH_STATUS
}

prt_status_t prt_session_load_kv_snapshot(
    prt_session_t* session,
    const char* snapshot_path
) {
    if (!session || !session->impl) return PRT_ERR_INVALID_ARGUMENT;
    PRT_CAPI_TRY
    return session->impl->load_kv_snapshot(snapshot_path);
    PRT_CAPI_CATCH_STATUS
}

static prt_status_t copy_output_string(
    const std::string& src,
    char* dst,
    size_t cap,
    size_t* out_len
) {
    if (out_len) *out_len = src.size();
    if (!dst && cap == 0) {
        return PRT_OK;
    }
    if (!dst) {
        return PRT_ERR_INVALID_ARGUMENT;
    }
    if (cap > 0) {
        const size_t n = std::min(src.size(), cap - 1);
        if (n > 0) std::memcpy(dst, src.data(), n);
        dst[n] = '\0';
    }
    if (src.size() + 1 > cap) {
        return PRT_ERR_BUFFER_TOO_SMALL;
    }
    return PRT_OK;
}

static void strip_leading_bos_markers(std::string& s, const char* dyn_bos = nullptr) {
    if (dyn_bos && dyn_bos[0] != '\0') {
        const size_t blen = std::strlen(dyn_bos);
        // Only strip dynamic BOS if it is not ChatML's `<|im_start|>` followed by lowercase role `user`/`system`
        if (s.size() >= blen && s.compare(0, blen, dyn_bos) == 0 &&
            !(blen == 12 && std::strcmp(dyn_bos, "<|im_start|>") == 0 &&
              s.size() > 12 && s[12] >= 'a' && s[12] <= 'z')) {
            s.erase(0, blen);
        }
    }
    static constexpr const char* kMarkers[] = {
        "<|begin_of_text|>",
        "<\xEF\xBD\x9C" "begin\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>",
    };
    for (const char* mk : kMarkers) {
        const size_t len = std::strlen(mk);
        if (s.size() >= len && s.compare(0, len, mk) == 0) {
            s.erase(0, len);
        }
    }
    if (s.compare(0, 17, "<|im_start|>User:") == 0) {
        s.erase(0, 12);
    }
}

static std::string clean_summary_output(const std::string& raw) {
    std::string s = raw;
    const size_t think_open = s.find("<think>");
    if (think_open != std::string::npos) {
        const size_t think_close = s.find("</think>", think_open + 7);
        if (think_close != std::string::npos) {
            s.erase(think_open, (think_close + 8) - think_open);
        } else if (think_open > 0) {
            s.erase(think_open);
        } else {
            s.erase(0, 7);
        }
    }
    size_t a = 0;
    while (a < s.size() && (s[a] == ' ' || s[a] == '\n' || s[a] == '\r' || s[a] == '\t')) ++a;
    size_t b = s.size();
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\n' || s[b - 1] == '\r' || s[b - 1] == '\t')) --b;
    return s.substr(a, b - a);
}

prt_status_t prt_session_compact_context(
    prt_session_t* session,
    const char* summary_instruction_utf8,
    uint32_t max_summary_tokens,
    char* out_summary_buf,
    size_t out_summary_cap,
    size_t* out_summary_len,
    prt_perf_metrics_t* out_metrics
) {
    if (!session || !session->impl) return PRT_ERR_INVALID_ARGUMENT;

    PRT_CAPI_TRY
    prt_perf_metrics_t m {};
    const uint32_t pre_toks = session->impl->kv_cache().current_len();
    const uint32_t pinned_toks = session->impl->kv_cache().pinned_len();
    if (pre_toks == 0 || pre_toks <= pinned_toks) {
        if (out_metrics) *out_metrics = m;
        return copy_output_string("", out_summary_buf, out_summary_cap, out_summary_len);
    }

    const uint32_t max_seq = session->impl->kv_cache().max_seq_len();
    if (max_seq <= pinned_toks + 24u) {
        return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
    }
    const uint32_t avail = max_seq - pinned_toks - 16u;
    uint32_t max_sum = max_summary_tokens > 0 ? max_summary_tokens : 128u;
    max_sum = std::min<uint32_t>(max_sum, std::max<uint32_t>(8u, avail / 2u));

    const char* inst = (summary_instruction_utf8 && summary_instruction_utf8[0] != '\0')
        ? summary_instruction_utf8
        : "Summarize key facts, entities, numbers, and decisions from our conversation above concisely.";
    prt_chat_message_t req_msg{"user", inst};
    std::string turn_prompt;
    prt_status_t fst = pocketrt::format_chat_messages_str(
        &session->impl->engine(),
        PRT_CHAT_TEMPLATE_AUTO,
        &req_msg,
        1,
        /*add_gen_prompt=*/true,
        /*enable_thinking=*/false,
        turn_prompt
    );
    if (fst != PRT_OK) return fst;
    const std::string& bos_raw = session->impl->engine().tokenizer().bos_token_raw();
    strip_leading_bos_markers(turn_prompt, bos_raw.c_str());
    turn_prompt.insert(0, "\n");

    const uint32_t est_prompt_toks = static_cast<uint32_t>(
        session->impl->engine().tokenizer().encode(turn_prompt, false).size()
    );
    session->impl->ensure_compaction_headroom(est_prompt_toks + max_sum + 8u);

    prt_generation_options_t opts = prt_default_generation_options();
    opts.max_new_tokens = max_sum;
    opts.temperature = 0.0f;
    opts.enable_speculative_decode = false;
    opts.continue_conversation = true;

    std::string raw_summary;
    prt_status_t gst = session->impl->generate(
        turn_prompt.c_str(), nullptr, opts, false, nullptr, nullptr, raw_summary, m
    );
    if (out_metrics) *out_metrics = m;
    if (gst != PRT_OK) return gst;

    std::string summary = clean_summary_output(raw_summary);
    if (summary.empty()) summary = "(Compacted session)";

    prt_chat_message_t mem_msgs[2] = {
        {"user", "Memory:"},
        {"assistant", summary.c_str()}
    };
    std::string seed_text;
    prt_status_t sst = pocketrt::format_chat_messages_str(
        &session->impl->engine(),
        PRT_CHAT_TEMPLATE_AUTO,
        mem_msgs,
        2,
        /*add_gen_prompt=*/false,
        /*enable_thinking=*/false,
        seed_text
    );
    if (sst != PRT_OK) return sst;
    if (pinned_toks > 0) {
        strip_leading_bos_markers(seed_text, bos_raw.c_str());
    }
    // Verify seed_text fits inside [pinned_toks .. max_seq - 1) BEFORE resetting resident KV!
    const size_t seed_tok_cnt = session->impl->engine().tokenizer().encode(
        seed_text, session->impl->engine().tokenizer().should_add_bos() && (pinned_toks == 0)
    ).size();
    if (pinned_toks + seed_tok_cnt >= max_seq) {
        return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
    }

    session->impl->reset(/*keep_pinned_prefix=*/true);

    prt_status_t pst = session->impl->prefill_context_suffix(seed_text.c_str());
    if (pst != PRT_OK) return pst;

    session->impl->trim_unused_kv();
    return copy_output_string(summary, out_summary_buf, out_summary_cap, out_summary_len);
    PRT_CAPI_CATCH_STATUS
}

prt_status_t prt_format_chat_prompt(
    const prt_engine_t* optional_engine,
    prt_chat_template_t tmpl,
    const prt_chat_message_t* messages,
    size_t num_messages,
    bool add_generation_prompt,
    bool enable_thinking,
    char* out_prompt_buf,
    size_t out_prompt_buf_cap,
    size_t* out_prompt_len
) {
    PRT_CAPI_TRY
    std::string formatted;
    prt_status_t st = pocketrt::format_chat_messages_str(
        optional_engine ? &optional_engine->impl : nullptr,
        tmpl,
        messages,
        num_messages,
        add_generation_prompt,
        enable_thinking,
        formatted
    );
    if (st != PRT_OK) return st;
    return copy_output_string(formatted, out_prompt_buf, out_prompt_buf_cap, out_prompt_len);
    PRT_CAPI_CATCH_STATUS
}

prt_status_t prt_session_chat(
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
) {
    if (!session || !session->impl || (!messages && num_messages > 0)) {
        return PRT_ERR_INVALID_ARGUMENT;
    }
    PRT_CAPI_TRY
    std::string formatted;
    prt_status_t fst = pocketrt::format_chat_messages_str(
        &session->impl->engine(),
        PRT_CHAT_TEMPLATE_AUTO,
        messages,
        num_messages,
        /*add_gen_prompt=*/true,
        enable_thinking,
        formatted
    );
    if (fst != PRT_OK) return fst;

    prt_generation_options_t opts {};
    prt_status_t ost = normalize_generation_options_abi(options, opts);
    if (ost != PRT_OK) return ost;
    prt_perf_metrics_t m {};
    std::string result;
    prt_status_t st = session->impl->generate(
        formatted.c_str(), optional_image, opts, false, callback, callback_user_data, result, m
    );
    if (out_metrics) *out_metrics = m;
    if (st != PRT_OK) return st;
    return copy_output_string(result, out_text_buf, out_text_buf_cap, out_text_len);
    PRT_CAPI_CATCH_STATUS
}

prt_status_t prt_session_generate(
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
) {
    return prt_session_generate_images(
        session,
        prompt_utf8,
        optional_image,
        optional_image ? 1 : 0,
        options,
        callback,
        callback_user_data,
        out_text_buf,
        out_text_buf_cap,
        out_text_len,
        out_metrics
    );
}

prt_status_t prt_session_generate_images(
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
) {
    if (!session || !session->impl || (num_images > 0 && !images)) return PRT_ERR_INVALID_ARGUMENT;
    PRT_CAPI_TRY
    prt_generation_options_t opts {};
    prt_status_t ost = normalize_generation_options_abi(options, opts);
    if (ost != PRT_OK) return ost;
    prt_perf_metrics_t m {};
    std::string result;
    prt_status_t st = session->impl->generate_images(
        prompt_utf8, images, num_images, opts, false, callback, callback_user_data, result, m
    );
    if (out_metrics) *out_metrics = m;
    if (st != PRT_OK) return st;
    return copy_output_string(result, out_text_buf, out_text_buf_cap, out_text_len);
    PRT_CAPI_CATCH_STATUS
}

prt_status_t prt_session_chat_images(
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
) {
    if (!session || !session->impl || (num_messages > 0 && !messages) || (num_images > 0 && !images)) {
        return PRT_ERR_INVALID_ARGUMENT;
    }
    PRT_CAPI_TRY
    std::string formatted;
    prt_status_t fst = pocketrt::format_chat_messages_str(
        &session->impl->engine(),
        PRT_CHAT_TEMPLATE_AUTO,
        messages,
        num_messages,
        /*add_gen_prompt=*/true,
        enable_thinking,
        formatted
    );
    if (fst != PRT_OK) return fst;
    return prt_session_generate_images(
        session,
        formatted.c_str(),
        images,
        num_images,
        options,
        callback,
        callback_user_data,
        out_text_buf,
        out_text_buf_cap,
        out_text_len,
        out_metrics
    );
    PRT_CAPI_CATCH_STATUS
}

static bool has_explicit_chat_template_markers(const char* s) noexcept {
    if (!s) return false;
    return std::strstr(s, "<|im_start|>") != nullptr ||
           std::strstr(s, "<|start_header_id|>") != nullptr ||
           std::strstr(s, "<start_of_turn>") != nullptr ||
           std::strstr(s, "<|user|>") != nullptr ||
           std::strstr(s, "[INST]") != nullptr ||
           std::strstr(s, "<\xEF\xBD\x9C" "User\xEF\xBD\x9C>") != nullptr ||
           std::strncmp(s, "User:", 5) == 0;
}

prt_status_t prt_extract_json(
    prt_session_t* session,
    const prt_image_view_t* image,
    const char* instruction_utf8,
    const char* json_schema_utf8,
    char* out_json_buf,
    size_t out_json_buf_cap,
    size_t* out_json_len,
    prt_perf_metrics_t* out_metrics
) {
    if (!session || !session->impl || !json_schema_utf8) return PRT_ERR_INVALID_ARGUMENT;
    PRT_CAPI_TRY
    prt_generation_options_t opts = prt_default_generation_options();
    opts.json_schema = json_schema_utf8;
    opts.enable_jump_ahead_fsm = true;
    opts.temperature = 0.0f;

    const char* raw_inst = instruction_utf8 ? instruction_utf8 : "Extract structured JSON.";
    std::string formatted_prompt;
    const char* prompt_to_use = raw_inst;
    if (!image &&
        session->impl->kv_cache().pinned_len() == 0 &&
        session->impl->engine().tokenizer().vocab_size() > 1024u &&
        !has_explicit_chat_template_markers(raw_inst)) {
        prt_chat_message_t msgs[2] = {
            {"system", "Extract the requested fields accurately as strict JSON."},
            {"user", raw_inst}
        };
        if (pocketrt::format_chat_messages_str(
                &session->impl->engine(), PRT_CHAT_TEMPLATE_AUTO, msgs, 2,
                /*add_gen_prompt=*/true, /*enable_thinking=*/false, formatted_prompt) == PRT_OK &&
            session->impl->engine().tokenizer().encode(formatted_prompt, true).size() + 32u <
                session->impl->kv_cache().max_seq_len()) {
            prompt_to_use = formatted_prompt.c_str();
        }
    }

    prt_perf_metrics_t m {};
    std::string result;
    prt_status_t st = session->impl->generate(
        prompt_to_use, image, opts, false, nullptr, nullptr, result, m
    );
    if (out_metrics) *out_metrics = m;
    if (st != PRT_OK) return st;
    pocketrt::JsonNode verify_ast;
    if (!pocketrt::parse_json_strict(result, verify_ast)) {
        return PRT_ERR_JSON_INCOMPLETE;
    }
    return copy_output_string(result, out_json_buf, out_json_buf_cap, out_json_len);
    PRT_CAPI_CATCH_STATUS
}

prt_status_t prt_route_tool_call(
    prt_session_t* session,
    const char* user_query_utf8,
    const prt_image_view_t* optional_image,
    const char* tools_json_utf8,
    char* out_tool_call_json_buf,
    size_t out_tool_call_json_cap,
    size_t* out_tool_call_len,
    prt_perf_metrics_t* out_metrics
) {
    if (!session || !session->impl || !user_query_utf8 || !tools_json_utf8) {
        return PRT_ERR_INVALID_ARGUMENT;
    }
    PRT_CAPI_TRY
    prt_generation_options_t opts = prt_default_generation_options();
    opts.json_schema = tools_json_utf8;
    opts.enable_jump_ahead_fsm = true;
    opts.temperature = 0.0f;

    std::string formatted_prompt;
    const char* prompt_to_use = user_query_utf8;
    if (!optional_image &&
        session->impl->kv_cache().pinned_len() == 0 &&
        session->impl->engine().tokenizer().vocab_size() > 1024u &&
        !has_explicit_chat_template_markers(user_query_utf8)) {
        std::string sys_tools = "Available tools:\n<tools>";
        sys_tools += tools_json_utf8;
        sys_tools += "</tools>\nSelect the best matching tool for the user's request and output JSON {\"tool\":...,\"arguments\":...}.";
        prt_chat_message_t msgs[2] = {
            {"system", sys_tools.c_str()},
            {"user", user_query_utf8}
        };
        if (pocketrt::format_chat_messages_str(
                &session->impl->engine(), PRT_CHAT_TEMPLATE_AUTO, msgs, 2,
                /*add_gen_prompt=*/true, /*enable_thinking=*/false, formatted_prompt) == PRT_OK &&
            session->impl->engine().tokenizer().encode(formatted_prompt, true).size() + 32u <
                session->impl->kv_cache().max_seq_len()) {
            prompt_to_use = formatted_prompt.c_str();
        }
    }

    prt_perf_metrics_t m {};
    std::string result;
    prt_status_t st = session->impl->generate(
        prompt_to_use, optional_image, opts, true, nullptr, nullptr, result, m
    );
    if (out_metrics) *out_metrics = m;
    if (st != PRT_OK) return st;
    pocketrt::JsonNode verify_ast;
    if (!pocketrt::parse_json_strict(result, verify_ast)) {
        return PRT_ERR_JSON_INCOMPLETE;
    }
    return copy_output_string(result, out_tool_call_json_buf, out_tool_call_json_cap, out_tool_call_len);
    PRT_CAPI_CATCH_STATUS
}

// Asynchronous Dual-Queue NPU/Vision + GPU/LLM Overlapped Batch Pipeline:
// Producer thread encodes image N+1 while Consumer thread runs Jump-Ahead JSON LLM decode on image N.
prt_status_t prt_extract_json_batch_pipelined(
    prt_engine_t* engine,
    const prt_image_view_t* images,
    size_t num_images,
    const char* instruction_utf8,
    const char* json_schema_utf8,
    prt_batch_item_callback_fn item_callback,
    void* user_data,
    prt_perf_metrics_t* out_aggregate_metrics
) {
    if (!engine || (!images && num_images > 0) || !json_schema_utf8) {
        return PRT_ERR_INVALID_ARGUMENT;
    }
    if (out_aggregate_metrics) std::memset(out_aggregate_metrics, 0, sizeof(*out_aggregate_metrics));
    if (num_images == 0) return PRT_OK;

    PRT_CAPI_TRY
    pocketrt::SessionImpl llm_session(engine->impl);
    prt_status_t sst = llm_session.init();
    if (sst != PRT_OK) return sst;

    if (instruction_utf8 && instruction_utf8[0] != '\0') {
        llm_session.pin_system_prefix(instruction_utf8);
    }

    pocketrt::StaticArena producer_vision_arena;
    if (!producer_vision_arena.init(engine->impl.recommended_session_arena_bytes(64))) {
        return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
    }

    struct EncodedItem {
        size_t index = 0;
        prt_status_t status = PRT_OK;
        std::vector<float> visual_embeds;
        pocketrt::VisualCanvasInfo canvas;
        uint32_t num_visual_tokens = 0;
        uint32_t patches_total = 0;
        uint32_t patches_cached = 0;
        double preprocess_ms = 0.0;
        double encode_ms = 0.0;
    };

    std::mutex q_mu;
    std::condition_variable cv_not_empty;
    std::condition_variable cv_not_full;
    std::queue<EncodedItem> ready_q;
    constexpr size_t kMaxInFlight = 2; // Bounded 2-slot double-buffer keeps RAM strictly within 4GB budget!
    bool producer_done = false;

    auto t_wall0 = pocketrt::Clock::now();

    std::thread vision_producer([&]() {
        for (size_t i = 0; i < num_images; ++i) {
            EncodedItem item;
            item.index = i;
            producer_vision_arena.reset();
            item.status = engine->impl.encode_image(
                images[i],
                producer_vision_arena,
                item.visual_embeds,
                item.num_visual_tokens,
                item.patches_total,
                item.patches_cached,
                item.preprocess_ms,
                item.encode_ms,
                &item.canvas
            );

            std::unique_lock<std::mutex> lk(q_mu);
            cv_not_full.wait(lk, [&]() { return ready_q.size() < kMaxInFlight; });
            ready_q.push(std::move(item));
            lk.unlock();
            cv_not_empty.notify_one();
        }
        std::lock_guard<std::mutex> lk(q_mu);
        producer_done = true;
        cv_not_empty.notify_all();
    });

    prt_generation_options_t opts = prt_default_generation_options();
    opts.json_schema = json_schema_utf8;
    opts.enable_jump_ahead_fsm = true;
    opts.temperature = 0.0f;

    prt_perf_metrics_t agg {};
    prt_status_t first_err = PRT_OK;

    while (true) {
        EncodedItem item;
        {
            std::unique_lock<std::mutex> lk(q_mu);
            cv_not_empty.wait(lk, [&]() { return !ready_q.empty() || producer_done; });
            if (ready_q.empty() && producer_done) break;
            item = std::move(ready_q.front());
            ready_q.pop();
        }
        cv_not_full.notify_one();

        prt_perf_metrics_t im {};
        im.vision_preprocess_ms = item.preprocess_ms;
        im.vision_encode_ms = item.encode_ms;
        im.visual_patches_total = item.patches_total;
        im.visual_patches_cached = item.patches_cached;

        std::string json_out;
        prt_status_t st = item.status;
        if (st == PRT_OK) {
            st = llm_session.generate_with_preencoded_vision(
                "",
                item.num_visual_tokens > 0 ? item.visual_embeds.data() : nullptr,
                item.num_visual_tokens,
                opts,
                false,
                nullptr,
                nullptr,
                json_out,
                im,
                (item.canvas.projector != pocketrt::VisionProjectorType::None || item.canvas.is_minicpmv47_canvas) ? &item.canvas : nullptr
            );
        }
        if (st != PRT_OK && first_err == PRT_OK) first_err = st;

        agg.vision_preprocess_ms += im.vision_preprocess_ms;
        agg.vision_encode_ms += im.vision_encode_ms;
        agg.prefill_ms += im.prefill_ms;
        agg.decode_ms += im.decode_ms;
        agg.prompt_tokens += im.prompt_tokens;
        agg.visual_tokens += im.visual_tokens;
        agg.visual_patches_total += im.visual_patches_total;
        agg.visual_patches_cached += im.visual_patches_cached;
        agg.generated_tokens_total += im.generated_tokens_total;
        agg.jump_ahead_tokens_fast += im.jump_ahead_tokens_fast;
        agg.model_forward_steps += im.model_forward_steps;

        if (item_callback) {
            item_callback(item.index, st, json_out.c_str(), &im, user_data);
        }
    }

    vision_producer.join();
    auto t_wall1 = pocketrt::Clock::now();
    const double wall_s = std::max(1e-6, pocketrt::elapsed_ms(t_wall0, t_wall1) / 1000.0);
    agg.effective_tokens_per_sec = static_cast<double>(agg.generated_tokens_total) / wall_s;
    agg.single_step_tokens_per_sec = static_cast<double>(agg.model_forward_steps) / wall_s;

    if (out_aggregate_metrics) *out_aggregate_metrics = agg;
    return first_err;
    PRT_CAPI_CATCH_STATUS
}

prt_status_t prt_session_embed_text(
    prt_session_t* session,
    const char* text_utf8,
    prt_pooling_type_t pooling,
    bool l2_normalize,
    float* out_embedding,
    size_t out_embedding_cap,
    uint32_t* out_prompt_tokens
) {
    if (!session || !session->impl) return PRT_ERR_INVALID_ARGUMENT;
    PRT_CAPI_TRY
    return session->impl->embed_text(
        text_utf8, pooling, l2_normalize, out_embedding, out_embedding_cap, out_prompt_tokens
    );
    PRT_CAPI_CATCH_STATUS
}

float prt_cosine_similarity(
    const float* vec_a,
    const float* vec_b,
    size_t dim
) {
    if (!vec_a || !vec_b || dim == 0) return 0.0f;
    double dot = 0.0, na = 0.0, nb = 0.0;
#if defined(__aarch64__) || defined(_M_ARM64)
    float32x4_t vdot = vdupq_n_f32(0.0f);
    float32x4_t vna  = vdupq_n_f32(0.0f);
    float32x4_t vnb  = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 3 < dim; i += 4) {
        const float32x4_t a = vld1q_f32(vec_a + i);
        const float32x4_t b = vld1q_f32(vec_b + i);
        vdot = vfmaq_f32(vdot, a, b);
        vna  = vfmaq_f32(vna, a, a);
        vnb  = vfmaq_f32(vnb, b, b);
    }
    dot = static_cast<double>(vaddvq_f32(vdot));
    na  = static_cast<double>(vaddvq_f32(vna));
    nb  = static_cast<double>(vaddvq_f32(vnb));
    for (; i < dim; ++i) {
        dot += static_cast<double>(vec_a[i]) * vec_b[i];
        na  += static_cast<double>(vec_a[i]) * vec_a[i];
        nb  += static_cast<double>(vec_b[i]) * vec_b[i];
    }
#else
    for (size_t i = 0; i < dim; ++i) {
        dot += static_cast<double>(vec_a[i]) * vec_b[i];
        na  += static_cast<double>(vec_a[i]) * vec_a[i];
        nb  += static_cast<double>(vec_b[i]) * vec_b[i];
    }
#endif
    if (na <= 0.0 || nb <= 0.0) return 0.0f;
    return static_cast<float>(dot / std::sqrt(na * nb));
}

} // extern "C"
