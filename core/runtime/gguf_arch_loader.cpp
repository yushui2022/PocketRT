#include "runtime_helpers.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace pocketrt {

namespace {

bool parse_ggml_type_name(const std::string& s, TensorType& out) noexcept {
    if      (s == "F32")    { out = TensorType::F32;    return true; }
    else if (s == "F16")    { out = TensorType::F16;    return true; }
    else if (s == "BF16")   { out = TensorType::BF16;   return true; }
    else if (s == "Q4_0")   { out = TensorType::Q4_0;   return true; }
    else if (s == "Q4_1")   { out = TensorType::Q4_1;   return true; }
    else if (s == "Q5_0")   { out = TensorType::Q5_0;   return true; }
    else if (s == "Q5_1")   { out = TensorType::Q5_1;   return true; }
    else if (s == "Q8_0")   { out = TensorType::Q8_0;   return true; }
    else if (s == "Q2_K")   { out = TensorType::Q2_K;   return true; }
    else if (s == "Q3_K")   { out = TensorType::Q3_K;   return true; }
    else if (s == "Q4_K")   { out = TensorType::Q4_K;   return true; }
    else if (s == "Q5_K")   { out = TensorType::Q5_K;   return true; }
    else if (s == "Q6_K")   { out = TensorType::Q6_K;   return true; }
    else if (s == "IQ4_NL") { out = TensorType::IQ4_NL; return true; }
    else if (s == "IQ4_XS") { out = TensorType::IQ4_XS; return true; }
    else if (s == "I8")     { out = TensorType::I8;     return true; }
    return false;
}

// Compact zero-dependency JSON value parser for `les.moe.layout` metadata (<1.8 KB under -Oz).
struct LesJsonVal {
    enum Kind : uint8_t { kNull = 0, kInt, kStr, kArr, kObj } kind = kNull;
    int64_t ival = 0;
    std::string sval;
    std::vector<LesJsonVal> arr;
    std::vector<std::pair<std::string, LesJsonVal>> obj;

    const LesJsonVal* find(const char* key) const noexcept {
        if (kind != kObj) return nullptr;
        for (const auto& kv : obj) if (kv.first == key) return &kv.second;
        return nullptr;
    }
    int64_t get_i64(const char* key, int64_t def = -1) const noexcept {
        const auto* v = find(key);
        return (v && v->kind == kInt) ? v->ival : def;
    }
    std::string get_str(const char* key, const char* def = "") const {
        const auto* v = find(key);
        return (v && v->kind == kStr) ? v->sval : std::string(def);
    }
};

struct LesJsonParser {
    const char* p = nullptr;
    const char* end = nullptr;

    void skip_ws() noexcept {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) ++p;
    }
    bool parse_str(std::string& out) {
        skip_ws();
        if (p >= end || *p != '"') return false;
        ++p;
        out.clear();
        while (p < end) {
            const char c = *p++;
            if (c == '"') return true;
            if (c == '\\') {
                if (p >= end) return false;
                const char e = *p++;
                if      (e == '"' || e == '\\' || e == '/') out.push_back(e);
                else if (e == 'n') out.push_back('\n');
                else if (e == 't') out.push_back('\t');
                else if (e == 'r') out.push_back('\r');
                else return false;
            } else {
                out.push_back(c);
            }
        }
        return false;
    }
    bool parse_val(LesJsonVal& out, int depth = 0) {
        if (depth > 12) return false;
        skip_ws();
        if (p >= end) return false;
        if (*p == '"') {
            out.kind = LesJsonVal::kStr;
            return parse_str(out.sval);
        }
        if (*p == '{') {
            ++p;
            out.kind = LesJsonVal::kObj;
            out.obj.clear();
            skip_ws();
            if (p < end && *p == '}') { ++p; return true; }
            while (p < end) {
                std::string k;
                if (!parse_str(k)) return false;
                skip_ws();
                if (p >= end || *p != ':') return false;
                ++p;
                LesJsonVal v;
                if (!parse_val(v, depth + 1)) return false;
                out.obj.emplace_back(std::move(k), std::move(v));
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == '}') { ++p; return true; }
                return false;
            }
            return false;
        }
        if (*p == '[') {
            ++p;
            out.kind = LesJsonVal::kArr;
            out.arr.clear();
            skip_ws();
            if (p < end && *p == ']') { ++p; return true; }
            while (p < end) {
                LesJsonVal v;
                if (!parse_val(v, depth + 1)) return false;
                out.arr.push_back(std::move(v));
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == ']') { ++p; return true; }
                return false;
            }
            return false;
        }
        if (*p == '-' || (*p >= '0' && *p <= '9')) {
            char* next = nullptr;
            const long long v = std::strtoll(p, &next, 10);
            if (next == p) return false;
            p = next;
            if (p < end && (*p == '.' || *p == 'e' || *p == 'E')) {
                (void)std::strtod(p, &next);
                p = next;
            }
            out.kind = LesJsonVal::kInt;
            out.ival = static_cast<int64_t>(v);
            return true;
        }
        if (end - p >= 4 && std::strncmp(p, "true", 4) == 0)  { p += 4; out.kind = LesJsonVal::kInt; out.ival = 1; return true; }
        if (end - p >= 5 && std::strncmp(p, "false", 5) == 0) { p += 5; out.kind = LesJsonVal::kInt; out.ival = 0; return true; }
        if (end - p >= 4 && std::strncmp(p, "null", 4) == 0)  { p += 4; out.kind = LesJsonVal::kNull; return true; }
        return false;
    }
};

} // namespace

const TensorView* EngineImpl::slice_tensor_rows(const TensorView* src, uint32_t row_offset, uint32_t row_count) {
    if (!src || !src->data || row_count == 0) return nullptr;
    TensorView sub = *src;
    size_t off_bytes = 0;
    size_t sub_bytes = 0;
    if (src->n_dims == 2) {
        if (static_cast<uint64_t>(row_offset) + row_count > src->dims[1]) return nullptr;
        const size_t rb = tensor_row_bytes(src->type, static_cast<uint32_t>(src->dims[0]));
        if (rb == 0) return nullptr;
        off_bytes = static_cast<size_t>(row_offset) * rb;
        sub_bytes = static_cast<size_t>(row_count) * rb;
        sub.dims[1] = row_count;
    } else if (src->n_dims == 1 && src->type == TensorType::F32) {
        if (static_cast<uint64_t>(row_offset) + row_count > src->dims[0]) return nullptr;
        off_bytes = static_cast<size_t>(row_offset) * sizeof(float);
        sub_bytes = static_cast<size_t>(row_count) * sizeof(float);
        sub.dims[0] = row_count;
    } else {
        return nullptr;
    }
    if (off_bytes + sub_bytes > src->byte_size) return nullptr;
    sub.offset_from_data += off_bytes;
    sub.byte_size = sub_bytes;
    sub.data = static_cast<const uint8_t*>(src->data) + off_bytes;
    synthetic_views_.push_back(std::move(sub));
    return &synthetic_views_.back();
}

prt_status_t EngineImpl::parse_hyperparams_and_bind_weights() {
    hp_ = ModelHyperparams{};
    synthetic_views_.clear();
    const std::string arch = gguf_.get_string("general.architecture", "llama");
    hp_.arch_name = arch;

    if (arch.find("minicpm") != std::string::npos || arch == "pocketrt_vlm") {
        hp_.family = PRT_FAMILY_MINICPM_V;
    } else if (arch == "qwen4exp" || arch == "qwen35moe" || arch == "qwen3moe") {
        hp_.family = PRT_FAMILY_QWEN4_MOE;
    } else if (arch.find("qwen") != std::string::npos) {
        hp_.family = PRT_FAMILY_QWEN3_VL;
    } else if (arch.find("lfm") != std::string::npos) {
        hp_.family = PRT_FAMILY_LFM2_VL;
    } else if (arch.find("smolvlm") != std::string::npos) {
        hp_.family = PRT_FAMILY_SMOLVLM2;
    } else if (arch == "gemma" || arch == "gemma2" || arch == "gemma3" || arch == "gemma3n" || arch == "gemma4") {
        hp_.family    = PRT_FAMILY_GEMMA;
        hp_.is_gemma  = true;
        hp_.is_gemma4 = (arch == "gemma4");
        hp_.ffn_gelu  = true;
    } else if (arch == "phi2" || arch == "phi3" || arch == "phi4") {
        hp_.family = PRT_FAMILY_PHI;
    } else if (arch == "deepseek" || arch == "deepseek2") {
        hp_.family = PRT_FAMILY_DEEPSEEK;
    } else if (arch == "llama" || arch == "mistral" || arch == "ministral" || arch == "mistral3" ||
               arch == "internlm2" || arch == "starcoder2" || arch == "yi" ||
               arch == "baichuan" || arch == "granite") {
        hp_.family = PRT_FAMILY_LLAMA;
    } else {
        return PRT_ERR_UNSUPPORTED_ARCH;
    }

    auto key = [&](const std::string& suffix) { return arch + "." + suffix; };

    tok_embd_ = gguf_.find_tensor("token_embd.weight");
    output_norm_ = gguf_.find_tensor("output_norm.weight");
    if (!output_norm_) output_norm_ = gguf_.find_tensor("token_embd_norm.weight"); // LiquidAI LFM2
    output_weight_ = gguf_.find_tensor("output.weight");
    if (!output_weight_) output_weight_ = tok_embd_; // tied embeddings (MiniCPM / Qwen / LFM2 / SmolVLM)

    if (arch == "qwen4exp") {
        hc_head_norm_ = gguf_.find_tensor("output_hc_norm.weight");
        hc_head_down_ = gguf_.find_tensor("output_hc_down.weight");
        hc_head_up_   = gguf_.find_tensor("output_hc_up.weight");
        if (!tok_embd_ || !hc_head_norm_ || !hc_head_down_ || !hc_head_up_ || !output_weight_) {
            return PRT_ERR_CORRUPT_GGUF;
        }
    } else {
        if (!tok_embd_ || !output_norm_ || !output_weight_) {
            return PRT_ERR_CORRUPT_GGUF;
        }
    }

    hp_.hidden_dim = static_cast<uint32_t>(gguf_.get_u64(key("embedding_length"), tok_embd_->dims[0]));
    hp_.vocab_size = static_cast<uint32_t>(tok_embd_->dims[1]);
    const uint32_t n_blocks_all = static_cast<uint32_t>(gguf_.get_u64(key("block_count"), 0));
    const uint32_t n_nextn      = static_cast<uint32_t>(gguf_.get_u64(key("nextn_predict_layers"), 0));
    hp_.n_layers   = (n_blocks_all > n_nextn) ? (n_blocks_all - n_nextn) : n_blocks_all;
    hp_.ffn_dim    = static_cast<uint32_t>(gguf_.get_u64(key("feed_forward_length"),
        gguf_.get_u64(key("expert_feed_forward_length"), hp_.hidden_dim * 4)));
    const auto* ffn_arr = gguf_.get_int_array(key("feed_forward_length"));
    if (ffn_arr && !ffn_arr->empty()) {
        uint32_t max_ffn = 0;
        for (int64_t v : *ffn_arr) if (v > 0) max_ffn = std::max(max_ffn, static_cast<uint32_t>(v));
        if (max_ffn > 0) hp_.ffn_dim = max_ffn;
    }
    hp_.n_heads    = static_cast<uint32_t>(gguf_.get_u64(key("attention.head_count"), 1));
    hp_.n_kv_heads = static_cast<uint32_t>(gguf_.get_u64(key("attention.head_count_kv"), hp_.n_heads));
    if (const auto* kv_arr = gguf_.get_int_array(key("attention.head_count_kv")); kv_arr && !kv_arr->empty()) {
        uint32_t max_kv = 0;
        for (int64_t v : *kv_arr) if (v > 0) max_kv = std::max(max_kv, static_cast<uint32_t>(v));
        if (max_kv > 0) hp_.n_kv_heads = max_kv;
    }
    hp_.head_dim   = static_cast<uint32_t>(gguf_.get_u64(key("attention.key_length"), hp_.hidden_dim / std::max(1u, hp_.n_heads)));
    hp_.n_ctx_train = static_cast<uint32_t>(gguf_.get_u64(key("context_length"), 0));
    hp_.rms_eps    = gguf_.get_f32(key("attention.layer_norm_rms_epsilon"), 1e-5f);
    hp_.rope_theta = gguf_.get_f32(key("rope.freq_base"), 10000.0f);
    const uint32_t max_hd = hp_.is_gemma4 ? 512u : 256u;
    if (hp_.hidden_dim == 0 || hp_.hidden_dim > 32768u ||
        hp_.vocab_size == 0 || hp_.vocab_size > 524288u ||
        hp_.n_layers == 0 || hp_.n_layers > 256u ||
        hp_.ffn_dim == 0 || hp_.ffn_dim > 262144u ||
        hp_.n_heads == 0 || hp_.n_heads > 256u ||
        hp_.n_kv_heads == 0 || hp_.n_kv_heads > hp_.n_heads ||
        (hp_.n_heads % hp_.n_kv_heads) != 0u ||
        hp_.head_dim == 0 || hp_.head_dim > max_hd || (hp_.head_dim & 1u) != 0u) {
        return PRT_ERR_CORRUPT_GGUF;
    }
    hp_.rope_dims  = static_cast<uint32_t>(gguf_.get_u64(key("rope.dimension_count"), hp_.head_dim));
    if (hp_.rope_dims == 0 || hp_.rope_dims > hp_.head_dim || (hp_.rope_dims & 1u) != 0u) {
        return PRT_ERR_CORRUPT_GGUF;
    }
    if (gguf_.has_meta(key("embedding_scale"))) {
        hp_.scale_emb = gguf_.get_f32(key("embedding_scale"), 1.0f);
    } else if (hp_.is_gemma) {
        hp_.scale_emb = std::sqrt(static_cast<float>(hp_.hidden_dim));
    } else {
        hp_.scale_emb = 1.0f;
    }
    hp_.attn_scale_override = hp_.is_gemma4 ? 1.0f : gguf_.get_f32(key("attention.scale"), 0.0f);
    hp_.attn_temp_scale = gguf_.get_f32(key("attention.temperature_scale"), 0.0f);
    hp_.final_logit_softcap = gguf_.get_f32(key("final_logit_softcapping"), 0.0f);
    hp_.default_pooling_type = static_cast<uint32_t>(gguf_.get_u64(key("pooling_type"), 0));
    if (gguf_.get_string(key("Activation"), "") == "gelu" ||
        gguf_.get_bool(key("use_gelu"), false)) {
        hp_.ffn_gelu = true;
    }

    // Optional native GGUF RoPE context-scaling metadata (Linear PI / YaRN NTK-by-parts)
    {
        const std::string rs_type = gguf_.get_string(key("rope.scaling.type"), "");
        const float rs_factor     = gguf_.get_f32(key("rope.scaling.factor"), 1.0f);
        const uint32_t rs_orig    = static_cast<uint32_t>(gguf_.get_u64(key("rope.scaling.original_context_length"), 0));
        const float rs_attn       = gguf_.get_f32(key("rope.scaling.attn_factor"), 0.0f);
        if (rs_factor > 1.0f) {
            if (rs_type == "yarn") {
                hp_.rope_scaling_type     = 2u;
                hp_.rope_scaling_factor   = rs_factor;
                hp_.rope_orig_ctx         = (rs_orig > 0u) ? rs_orig : hp_.n_ctx_train;
                hp_.rope_yarn_attn_factor = (rs_attn > 0.0f) ? rs_attn : rope_yarn_mscale(2u, rs_factor);
            } else if (rs_type == "linear") {
                hp_.rope_scaling_type     = 1u;
                hp_.rope_scaling_factor   = rs_factor;
                hp_.rope_orig_ctx         = (rs_orig > 0u) ? rs_orig : hp_.n_ctx_train;
                hp_.rope_yarn_attn_factor = 1.0f;
            }
        }
    }

    // llama.cpp converters permute Q/K for LLaMA/Mistral/DeepSeek/MiniCPM/InternLM2/Granite -> interleaved (NORM) RoPE;
    // Qwen* / Gemma* / Phi* / LFM2 / StarCoder2 keep split-half (NEOX) RoPE.
    hp_.rope_neox = !(arch == "llama" || arch == "minicpm" || arch == "minicpm3" || arch == "pocketrt_vlm" ||
                      arch == "mistral" || arch == "ministral" || arch == "mistral3" || arch == "deepseek" || arch == "deepseek2" ||
                      arch == "internlm2" || arch == "baichuan" || arch == "granite");

    // Qwen3-VL 3D IMRoPE + DeepStack visual injection metadata
    if (arch == "qwen3vl") {
        hp_.use_imrope = true;
        hp_.rope_section_order_zyxt = false;
        hp_.n_deepstack_layers = static_cast<uint32_t>(gguf_.get_u64(key("n_deepstack_layers"), 0));
        if (const auto* secs = gguf_.get_int_array(key("rope.dimension_sections")); secs && secs->size() >= 3) {
            for (size_t i = 0; i < 4; ++i) hp_.mrope_sections[i] = (i < secs->size()) ? static_cast<int32_t>((*secs)[i]) : 0;
        } else {
            hp_.mrope_sections[0] = 24; hp_.mrope_sections[1] = 20; hp_.mrope_sections[2] = 20; hp_.mrope_sections[3] = 0;
        }
    }

    // GGUF `residual_scale` already equals scale_depth / sqrt(n_layers) (see llama.cpp convert_hf_to_gguf MiniCPM)
    const float residual_scale = gguf_.get_f32(key("residual_scale"), 0.0f);
    if (residual_scale > 0.0f) {
        hp_.scale_depth_factor = residual_scale;
    }
    // GGUF `logit_scale` = hidden_size / dim_model_base; logits are multiplied by its reciprocal
    const float gguf_logit_scale = gguf_.get_f32(key("logit_scale"), 0.0f);
    const float dim_model_base = gguf_.get_f32(key("dim_model_base"), 0.0f);
    if (gguf_logit_scale > 0.0f) {
        hp_.logit_scale = 1.0f / gguf_logit_scale;
    } else if (dim_model_base > 0.0f && hp_.hidden_dim > 0) {
        hp_.logit_scale = 1.0f / (static_cast<float>(hp_.hidden_dim) / dim_model_base);
    }

    if (hp_.n_layers == 0 || hp_.hidden_dim == 0 || (hp_.head_dim % QK8_0) != 0) {
        return PRT_ERR_CORRUPT_GGUF;
    }

    if (arch == "qwen35") {
        prt_status_t hst = bind_qwen35_hybrid_layers("qwen35.", false);
        if (hst != PRT_OK) return hst;
    } else if (arch == "qwen35moe") {
        prt_status_t hst = bind_qwen35_hybrid_layers("qwen35moe.", true);
        if (hst != PRT_OK) return hst;
    } else if (arch == "qwen4exp") {
        prt_status_t hst = bind_qwen4_moe_layers();
        if (hst != PRT_OK) return hst;
    } else if (arch == "lfm2") {
        prt_status_t hst = bind_lfm2_hybrid_layers();
        if (hst != PRT_OK) return hst;
    } else {
    const uint32_t q_dim  = hp_.n_heads * hp_.head_dim;
    const uint32_t kv_dim = hp_.n_kv_heads * hp_.head_dim;
    const uint32_t swa_window_meta = static_cast<uint32_t>(gguf_.get_u64(key("attention.sliding_window"), 0));
    const bool gemma3_swa = (arch == "gemma3") &&
                            (swa_window_meta > 0 ||
                             gguf_.has_meta(key("rope.freq_base_swa")));
    const bool gemma2_swa = (arch == "gemma2") && (swa_window_meta > 0);
    const bool full_swa = (arch == "mistral" || arch == "ministral" || arch == "llama") &&
                          (swa_window_meta > 0 && (hp_.n_ctx_train == 0 || swa_window_meta < hp_.n_ctx_train));
    const float gemma3_swa_theta = gguf_.get_f32(key("rope.freq_base_swa"), 10000.0f);
    const auto* g4_swa_pat = hp_.is_gemma4 ? gguf_.get_int_array(key("attention.sliding_window_pattern")) : nullptr;
    const uint32_t g4_hd_swa = hp_.is_gemma4 ? static_cast<uint32_t>(gguf_.get_u64(key("attention.key_length_swa"), hp_.head_dim)) : hp_.head_dim;
    const uint32_t g4_rd_swa = hp_.is_gemma4 ? static_cast<uint32_t>(gguf_.get_u64(key("rope.dimension_count_swa"), g4_hd_swa)) : hp_.rope_dims;
    const uint32_t g4_shared = hp_.is_gemma4 ? static_cast<uint32_t>(gguf_.get_u64(key("attention.shared_kv_layers"), 0)) : 0u;
    if (hp_.is_gemma4) {
        if (g4_shared >= hp_.n_layers || g4_hd_swa == 0 || g4_hd_swa > hp_.head_dim || (g4_hd_swa % QK8_0) != 0) {
            return PRT_ERR_CORRUPT_GGUF;
        }
        hp_.gemma4_kv_owned_layers = hp_.n_layers - g4_shared;
        hp_.gemma4_ple_dim = static_cast<uint32_t>(gguf_.get_u64(key("embedding_length_per_layer_input"), 0));
        gemma4_rope_freqs_ = gguf_.find_tensor("rope_freqs.weight");
        if (hp_.gemma4_ple_dim > 0) {
            per_layer_tok_embd_    = gguf_.find_tensor("per_layer_token_embd.weight");
            gemma4_ple_model_proj_ = gguf_.find_tensor("per_layer_model_proj.weight");
            gemma4_ple_proj_norm_  = gguf_.find_tensor("per_layer_proj_norm.weight");
            if (!per_layer_tok_embd_ || !gemma4_ple_model_proj_ || !gemma4_ple_proj_norm_) {
                return PRT_ERR_CORRUPT_GGUF;
            }
        }
    }

    llm_layers_.resize(hp_.n_layers);
    for (uint32_t l = 0; l < hp_.n_layers; ++l) {
        char pfx[32];
        std::snprintf(pfx, sizeof(pfx), "blk.%u.", l);
        std::string p(pfx);
        auto& lw = llm_layers_[l];
        lw.attn_norm = gguf_.find_tensor(p + "attn_norm.weight");
        lw.wq        = gguf_.find_tensor(p + "attn_q.weight");
        lw.wk        = gguf_.find_tensor(p + "attn_k.weight");
        lw.wv        = gguf_.find_tensor(p + "attn_v.weight");
        lw.bq        = gguf_.find_tensor(p + "attn_q.bias");
        lw.bk        = gguf_.find_tensor(p + "attn_k.bias");
        lw.bv        = gguf_.find_tensor(p + "attn_v.bias");

        // Zero-copy sub-tensor slicing for fused attn_qkv.weight / .bias (Phi-3 / Phi-3.5 / Phi-4-mini / InternLM2)
        if (!lw.wq && !lw.wk && !lw.wv) {
            if (const TensorView* qkv = gguf_.find_tensor(p + "attn_qkv.weight")) {
                lw.wq = slice_tensor_rows(qkv, 0u, q_dim);
                lw.wk = slice_tensor_rows(qkv, q_dim, kv_dim);
                lw.wv = slice_tensor_rows(qkv, q_dim + kv_dim, kv_dim);
            }
            if (const TensorView* qkv_b = gguf_.find_tensor(p + "attn_qkv.bias")) {
                lw.bq = slice_tensor_rows(qkv_b, 0u, q_dim);
                lw.bk = slice_tensor_rows(qkv_b, q_dim, kv_dim);
                lw.bv = slice_tensor_rows(qkv_b, q_dim + kv_dim, kv_dim);
            }
        }

        lw.q_norm    = gguf_.find_tensor(p + "attn_q_norm.weight");
        lw.k_norm    = gguf_.find_tensor(p + "attn_k_norm.weight");
        lw.wo        = gguf_.find_tensor(p + "attn_output.weight");
        lw.post_attn_norm = gguf_.find_tensor(p + "post_attention_norm.weight");
        lw.ffn_norm  = gguf_.find_tensor(p + "ffn_norm.weight");
        if (!lw.ffn_norm && lw.post_attn_norm) {
            lw.ffn_norm = lw.post_attn_norm;
            lw.post_attn_norm = nullptr;
        }
        lw.post_ffn_norm = gguf_.find_tensor(p + "post_ffw_norm.weight");
        if (!lw.post_ffn_norm) lw.post_ffn_norm = gguf_.find_tensor(p + "post_ffn_norm.weight");

        lw.w_gate    = gguf_.find_tensor(p + "ffn_gate.weight");
        lw.w_up      = gguf_.find_tensor(p + "ffn_up.weight");
        // Zero-copy sub-tensor slicing for fused [gate | up] ffn_up.weight (Phi-3 / Phi-3.5 / Phi-4-mini)
        if (!lw.w_gate && lw.w_up && lw.w_up->n_dims == 2 && lw.w_up->dims[1] == 2ULL * hp_.ffn_dim) {
            const TensorView* fused_gu = lw.w_up;
            lw.w_gate = slice_tensor_rows(fused_gu, 0u, hp_.ffn_dim);
            lw.w_up   = slice_tensor_rows(fused_gu, hp_.ffn_dim, hp_.ffn_dim);
        }
        lw.w_down    = gguf_.find_tensor(p + "ffn_down.weight");

        if (hp_.is_gemma4) {
            const bool is_swa = (g4_swa_pat && l < g4_swa_pat->size()) ? ((*g4_swa_pat)[l] != 0) : (((l + 1u) % 5u) != 0u);
            lw.head_dim       = is_swa ? g4_hd_swa : hp_.head_dim;
            lw.rope_dims      = is_swa ? g4_rd_swa : hp_.rope_dims;
            lw.rope_theta     = is_swa ? gemma3_swa_theta : hp_.rope_theta;
            lw.sliding_window = is_swa ? swa_window_meta : 0u;
            lw.ffn_dim        = (ffn_arr && l < ffn_arr->size() && (*ffn_arr)[l] > 0) ? static_cast<uint32_t>((*ffn_arr)[l]) : hp_.ffn_dim;
            if (l >= hp_.gemma4_kv_owned_layers) {
                int32_t src = static_cast<int32_t>(hp_.gemma4_kv_owned_layers) - 1;
                for (int32_t k = src; k >= 0; --k) {
                    const bool k_swa = (g4_swa_pat && static_cast<size_t>(k) < g4_swa_pat->size())
                        ? ((*g4_swa_pat)[k] != 0) : (((k + 1) % 5) != 0);
                    if (k_swa == is_swa) { src = k; break; }
                }
                lw.kv_source_slot = src;
            }
            if (hp_.gemma4_ple_dim > 0) {
                lw.ple_inp_gate  = gguf_.find_tensor(p + "inp_gate.weight");
                lw.ple_proj      = gguf_.find_tensor(p + "proj.weight");
                lw.ple_post_norm = gguf_.find_tensor(p + "post_norm.weight");
            }
            lw.layer_output_scale = gguf_.find_tensor(p + "layer_output_scale.weight");
        } else if (gemma3_swa) {
            const bool is_global = (((l + 1u) % 6u) == 0u);
            lw.rope_theta = is_global ? hp_.rope_theta : gemma3_swa_theta;
            lw.sliding_window = is_global ? 0u : swa_window_meta;
        } else if (gemma2_swa) {
            lw.sliding_window = ((l % 2u) == 1u) ? 0u : swa_window_meta;
        } else if (full_swa) {
            lw.sliding_window = swa_window_meta;
        }

        const bool need_kv = (lw.kv_source_slot < 0);
        if (!lw.attn_norm || !lw.wq || (need_kv && (!lw.wk || !lw.wv)) || !lw.wo ||
            !lw.ffn_norm || !lw.w_gate || !lw.w_up || !lw.w_down) {
            return PRT_ERR_CORRUPT_GGUF;
        }
        if ((lw.post_attn_norm && lw.post_attn_norm->type != TensorType::F32) ||
            (lw.post_ffn_norm && lw.post_ffn_norm->type != TensorType::F32)) {
            return PRT_ERR_CORRUPT_GGUF;
        }
    }
    } // non-hybrid

    // Bind optional canonical LastKV (`N -> 1L` shared donor KV + DualSubspaceAdapter) metadata & tensors
    {
        prt_status_t lst = bind_lastkv_metadata_and_adapters(arch + ".");
        if (lst != PRT_OK) return lst;
    }

    // Bind optional embedded Vision Tower + Spatial Merge Projector
    vis_patch_w_  = gguf_.find_tensor("v.patch_embd.weight");
    vis_pos_embd_ = gguf_.find_tensor("v.position_embd.weight");
    mm_proj_w_    = gguf_.find_tensor("mm.0.weight");
    if (vis_patch_w_ && mm_proj_w_) {
        hp_.has_vision       = true;
        hp_.vis_projector    = VisionProjectorType::EmbeddedLegacy;
        hp_.vis_image_size   = static_cast<uint32_t>(gguf_.get_u64("vision.image_size", 224));
        hp_.vis_patch_size   = static_cast<uint32_t>(gguf_.get_u64("vision.patch_size", 14));
        hp_.vis_hidden_dim   = static_cast<uint32_t>(gguf_.get_u64("vision.embedding_length", vis_patch_w_->dims[1]));
        hp_.vis_ffn_dim      = static_cast<uint32_t>(gguf_.get_u64("vision.feed_forward_length", hp_.vis_hidden_dim * 4));
        hp_.vis_n_layers     = static_cast<uint32_t>(gguf_.get_u64("vision.block_count", 0));
        hp_.vis_n_heads      = static_cast<uint32_t>(gguf_.get_u64("vision.attention.head_count", 4));
        hp_.vis_spatial_merge= static_cast<uint32_t>(gguf_.get_u64("vision.spatial_merge_size", 2));
        hp_.vis_ln_eps       = gguf_.get_f32("vision.layer_norm_epsilon", 1e-6f);

        if (const auto* m = gguf_.get_float_array("vision.image_mean"); m && m->size() == 3) {
            for (int c = 0; c < 3; ++c) hp_.image_mean[c] = (*m)[c];
        }
        if (const auto* s = gguf_.get_float_array("vision.image_std"); s && s->size() == 3) {
            for (int c = 0; c < 3; ++c) hp_.image_inv_std[c] = (*s)[c] > 0.0f ? (1.0f / (*s)[c]) : 1.0f;
        }

        vis_layers_.resize(hp_.vis_n_layers);
        for (uint32_t l = 0; l < hp_.vis_n_layers; ++l) {
            char pfx[32];
            std::snprintf(pfx, sizeof(pfx), "v.blk.%u.", l);
            std::string p(pfx);
            auto& vw = vis_layers_[l];
            vw.ln1_w = gguf_.find_tensor(p + "ln1.weight");
            vw.ln1_b = gguf_.find_tensor(p + "ln1.bias");
            vw.wq    = gguf_.find_tensor(p + "attn_q.weight");
            vw.wk    = gguf_.find_tensor(p + "attn_k.weight");
            vw.wv    = gguf_.find_tensor(p + "attn_v.weight");
            vw.wo    = gguf_.find_tensor(p + "attn_out.weight");
            vw.ln2_w = gguf_.find_tensor(p + "ln2.weight");
            vw.ln2_b = gguf_.find_tensor(p + "ln2.bias");
            vw.fc1_w = gguf_.find_tensor(p + "ffn_up.weight");
            vw.fc2_w = gguf_.find_tensor(p + "ffn_down.weight");
            if (!vw.ln1_w || !vw.wq || !vw.wk || !vw.wv || !vw.wo || !vw.ln2_w || !vw.fc1_w || !vw.fc2_w) {
                return PRT_ERR_CORRUPT_GGUF;
            }
        }
    }

    return PRT_OK;
}

prt_status_t EngineImpl::bind_qwen35_hybrid_layers(const std::string& a, bool is_moe) {
    hp_.hybrid_qwen35   = true;
    hp_.is_moe          = is_moe;
    hp_.rope_neox       = true;
    hp_.rope_dims       = static_cast<uint32_t>(gguf_.get_u64(a + "rope.dimension_count", hp_.head_dim));
    if (const auto* secs = gguf_.get_int_array(a + "rope.dimension_sections"); secs && secs->size() >= 3) {
        for (size_t i = 0; i < 4; ++i) hp_.mrope_sections[i] = (i < secs->size()) ? static_cast<int32_t>((*secs)[i]) : 0;
    }
    hp_.rope_section_order_zyxt = (gguf_.get_string(a + "rope.section_order", "tyxz") == "zyxt");
    hp_.ssm_conv_kernel = static_cast<uint32_t>(gguf_.get_u64(a + "ssm.conv_kernel", 4));
    hp_.ssm_head_k_dim  = static_cast<uint32_t>(gguf_.get_u64(a + "ssm.state_size", 128));
    hp_.ssm_n_k_heads   = static_cast<uint32_t>(gguf_.get_u64(a + "ssm.group_count", 16));
    hp_.ssm_n_v_heads   = static_cast<uint32_t>(gguf_.get_u64(a + "ssm.time_step_rank", 16));
    const uint32_t inner = static_cast<uint32_t>(gguf_.get_u64(a + "ssm.inner_size", hp_.ssm_n_v_heads * hp_.ssm_head_k_dim));
    hp_.ssm_head_v_dim  = inner / std::max(1u, hp_.ssm_n_v_heads);
    if (hp_.ssm_head_v_dim != hp_.ssm_head_k_dim || (hp_.ssm_n_v_heads % hp_.ssm_n_k_heads) != 0 ||
        (hp_.rope_dims % 2) != 0 || hp_.rope_dims > hp_.head_dim) {
        return PRT_ERR_UNSUPPORTED_ARCH;
    }

    if (is_moe) {
        hp_.n_experts            = static_cast<uint32_t>(gguf_.get_u64(a + "expert_count", 0));
        hp_.n_experts_used       = static_cast<uint32_t>(gguf_.get_u64(a + "expert_used_count", 8));
        hp_.expert_ffn_dim       = static_cast<uint32_t>(gguf_.get_u64(a + "expert_feed_forward_length", hp_.ffn_dim));
        hp_.shared_ffn_dim       = static_cast<uint32_t>(gguf_.get_u64(a + "expert_shared_feed_forward_length", hp_.expert_ffn_dim));
        hp_.expert_weights_scale = gguf_.get_f32(a + "expert_weights_scale", 1.0f);
        if (hp_.expert_weights_scale == 0.0f) hp_.expert_weights_scale = 1.0f;
        hp_.ffn_dim              = std::max(hp_.expert_ffn_dim, hp_.shared_ffn_dim);
        if (hp_.n_experts == 0 || hp_.n_experts_used == 0 || hp_.n_experts_used > hp_.n_experts) {
            return PRT_ERR_CORRUPT_GGUF;
        }
    }

    // Recurrent layer map: explicit bool array, else every `full_attention_interval`-th layer is full attention
    hp_.is_recurrent.assign(hp_.n_layers, 0);
    const auto* rec = gguf_.get_int_array(a + "attention.recurrent_layers");
    const uint32_t interval = static_cast<uint32_t>(gguf_.get_u64(a + "full_attention_interval", 4));
    for (uint32_t l = 0; l < hp_.n_layers; ++l) {
        hp_.is_recurrent[l] = (rec && l < rec->size()) ? ((*rec)[l] != 0) : (((l + 1) % interval) != 0);
    }
    hp_.layer_slot.assign(hp_.n_layers, 0);
    hp_.n_rec_layers = hp_.n_attn_layers = 0;
    for (uint32_t l = 0; l < hp_.n_layers; ++l) {
        hp_.layer_slot[l] = hp_.is_recurrent[l] ? hp_.n_rec_layers++ : hp_.n_attn_layers++;
    }

    llm_layers_.assign(hp_.n_layers, LLMLayerWeights{});
    for (uint32_t l = 0; l < hp_.n_layers; ++l) {
        char pfx[32];
        std::snprintf(pfx, sizeof(pfx), "blk.%u.", l);
        const std::string p(pfx);
        auto& lw = llm_layers_[l];
        lw.attn_norm      = gguf_.find_tensor(p + "attn_norm.weight");
        lw.post_attn_norm = gguf_.find_tensor(p + "post_attention_norm.weight");
        if (!lw.attn_norm || !lw.post_attn_norm) return PRT_ERR_CORRUPT_GGUF;

        if (is_moe) {
            lw.ffn_gate_inp      = gguf_.find_tensor(p + "ffn_gate_inp.weight");
            lw.ffn_gate_exps     = gguf_.find_tensor(p + "ffn_gate_exps.weight");
            lw.ffn_up_exps       = gguf_.find_tensor(p + "ffn_up_exps.weight");
            lw.ffn_gate_up_exps  = gguf_.find_tensor(p + "ffn_gate_up_exps.weight");
            lw.ffn_down_exps     = gguf_.find_tensor(p + "ffn_down_exps.weight");
            lw.ffn_gate_inp_shexp= gguf_.find_tensor(p + "ffn_gate_inp_shexp.weight");
            lw.ffn_gate_shexp    = gguf_.find_tensor(p + "ffn_gate_shexp.weight");
            lw.ffn_up_shexp      = gguf_.find_tensor(p + "ffn_up_shexp.weight");
            lw.ffn_down_shexp    = gguf_.find_tensor(p + "ffn_down_shexp.weight");
        } else {
            lw.w_gate = gguf_.find_tensor(p + "ffn_gate.weight");
            lw.w_up   = gguf_.find_tensor(p + "ffn_up.weight");
            lw.w_down = gguf_.find_tensor(p + "ffn_down.weight");
            if (!lw.w_gate || !lw.w_up || !lw.w_down) return PRT_ERR_CORRUPT_GGUF;
        }

        if (hp_.is_recurrent[l]) {
            lw.ssm_qkv_gate = gguf_.find_tensor(p + "attn_qkv_gate.weight");
            lw.ssm_qkv      = gguf_.find_tensor(p + "attn_qkv.weight");
            lw.ssm_z        = gguf_.find_tensor(p + "attn_gate.weight");
            lw.ssm_beta_alpha = gguf_.find_tensor(p + "ssm_beta_alpha.weight");
            lw.ssm_alpha    = gguf_.find_tensor(p + "ssm_alpha.weight");
            lw.ssm_beta     = gguf_.find_tensor(p + "ssm_beta.weight");
            lw.ssm_a        = gguf_.find_tensor(p + "ssm_a");
            lw.ssm_dt_bias  = gguf_.find_tensor(p + "ssm_dt.bias");
            lw.ssm_conv1d   = gguf_.find_tensor(p + "ssm_conv1d.weight");
            lw.ssm_norm     = gguf_.find_tensor(p + "ssm_norm.weight");
            lw.ssm_out      = gguf_.find_tensor(p + "ssm_out.weight");
            const bool has_qkvz = (lw.ssm_qkv_gate != nullptr) || (lw.ssm_qkv && lw.ssm_z);
            const bool has_ba   = (lw.ssm_beta_alpha != nullptr) || (lw.ssm_alpha && lw.ssm_beta);
            if (!has_qkvz || !has_ba || !lw.ssm_a || !lw.ssm_dt_bias ||
                !lw.ssm_conv1d || !lw.ssm_norm || !lw.ssm_out ||
                lw.ssm_a->type != TensorType::F32 || lw.ssm_dt_bias->type != TensorType::F32 ||
                lw.ssm_conv1d->type != TensorType::F32 || lw.ssm_norm->type != TensorType::F32) {
                return PRT_ERR_CORRUPT_GGUF;
            }
        } else {
            lw.wq     = gguf_.find_tensor(p + "attn_q.weight");
            lw.wk     = gguf_.find_tensor(p + "attn_k.weight");
            lw.wv     = gguf_.find_tensor(p + "attn_v.weight");
            lw.wo     = gguf_.find_tensor(p + "attn_output.weight");
            lw.q_norm = gguf_.find_tensor(p + "attn_q_norm.weight");
            lw.k_norm = gguf_.find_tensor(p + "attn_k_norm.weight");
            if (!lw.wq || !lw.wk || !lw.wv || !lw.wo || !lw.q_norm || !lw.k_norm) return PRT_ERR_CORRUPT_GGUF;
        }
    }
    if (is_moe) {
        prt_status_t lst = bind_les_moe_packed_layers();
        if (lst != PRT_OK) return lst;
        for (uint32_t l = 0; l < hp_.n_layers; ++l) {
            const auto& lw = llm_layers_[l];
            const bool has_gu = (lw.ffn_gate_up_exps != nullptr) || (lw.ffn_gate_exps && lw.ffn_up_exps);
            if (!lw.ffn_gate_inp || !has_gu || !lw.ffn_down_exps) return PRT_ERR_CORRUPT_GGUF;
        }
    }
    return PRT_OK;
}

prt_status_t EngineImpl::bind_qwen4_moe_layers() {
    const std::string a = "qwen4exp.";
    hp_.hybrid_qwen35   = true;
    hp_.is_qwen4        = true;
    hp_.rope_neox       = true;
    hp_.rope_dims       = static_cast<uint32_t>(gguf_.get_u64(a + "rope.dimension_count", hp_.head_dim));
    if (const auto* secs = gguf_.get_int_array(a + "rope.dimension_sections"); secs && secs->size() >= 3) {
        for (size_t i = 0; i < 4; ++i) hp_.mrope_sections[i] = (i < secs->size()) ? static_cast<int32_t>((*secs)[i]) : 0;
    }
    hp_.ssm_conv_kernel = static_cast<uint32_t>(gguf_.get_u64(a + "ssm.conv_kernel", 4));
    hp_.ssm_head_k_dim  = static_cast<uint32_t>(gguf_.get_u64(a + "ssm.state_size", 128));
    hp_.ssm_n_k_heads   = static_cast<uint32_t>(gguf_.get_u64(a + "ssm.group_count", 16));
    hp_.ssm_n_v_heads   = static_cast<uint32_t>(gguf_.get_u64(a + "ssm.time_step_rank", 32));
    const uint32_t inner = static_cast<uint32_t>(gguf_.get_u64(a + "ssm.inner_size", hp_.ssm_n_v_heads * hp_.ssm_head_k_dim));
    hp_.ssm_head_v_dim  = inner / std::max(1u, hp_.ssm_n_v_heads);

    hp_.hc_mult     = static_cast<uint32_t>(gguf_.get_u64(a + "hyper_connection.count", 4));
    hp_.hc_low_rank = static_cast<uint32_t>(gguf_.get_u64(a + "hyper_connection.low_rank", 256));
    if (hp_.hc_mult <= 1 || hp_.hc_low_rank == 0 ||
        hp_.ssm_head_v_dim != hp_.ssm_head_k_dim || (hp_.ssm_n_v_heads % hp_.ssm_n_k_heads) != 0 ||
        (hp_.rope_dims % 2) != 0 || hp_.rope_dims > hp_.head_dim) {
        return PRT_ERR_UNSUPPORTED_ARCH;
    }

    hp_.n_experts            = static_cast<uint32_t>(gguf_.get_u64(a + "expert_count", 0));
    hp_.n_experts_used       = static_cast<uint32_t>(gguf_.get_u64(a + "expert_used_count", 8));
    hp_.is_moe               = (hp_.n_experts > 0);
    if (hp_.is_moe && (hp_.n_experts_used == 0 || hp_.n_experts_used > hp_.n_experts)) {
        return PRT_ERR_CORRUPT_GGUF;
    }
    hp_.expert_ffn_dim       = static_cast<uint32_t>(gguf_.get_u64(a + "expert_feed_forward_length", hp_.ffn_dim));
    hp_.shared_ffn_dim       = static_cast<uint32_t>(gguf_.get_u64(a + "expert_shared_feed_forward_length", hp_.expert_ffn_dim));
    hp_.expert_weights_scale = gguf_.get_f32(a + "expert_weights_scale", 1.0f);
    if (hp_.expert_weights_scale == 0.0f) hp_.expert_weights_scale = 1.0f;
    if (hp_.is_moe) hp_.ffn_dim = std::max(hp_.expert_ffn_dim, hp_.shared_ffn_dim);

    hp_.indexer_n_head    = static_cast<uint32_t>(gguf_.get_u64(a + "attention.indexer.head_count", 0));
    hp_.indexer_head_size = static_cast<uint32_t>(gguf_.get_u64(a + "attention.indexer.key_length", 0));
    hp_.indexer_top_k     = static_cast<uint32_t>(gguf_.get_u64(a + "attention.indexer.top_k", 2048));
    if (const auto* cr = gguf_.get_int_array(a + "attention.compress_ratios"); cr) {
        for (int64_t r : *cr) {
            if (r > 0) { hp_.indexer_kpool = static_cast<uint32_t>(r); break; }
        }
    }

    // PLE n-gram hash table metadata (Engram at layer 1)
    if (const auto* ple_layers = gguf_.get_int_array(a + "ple.layers"); ple_layers && !ple_layers->empty()) {
        hp_.has_ple             = true;
        hp_.ple_layer           = static_cast<uint32_t>((*ple_layers)[0]);
        hp_.ple_ngram_size      = static_cast<uint32_t>(gguf_.get_u64(a + "ple.ngram_size", 3));
        hp_.ple_heads_per_ngram = static_cast<uint32_t>(gguf_.get_u64(a + "ple.heads_per_ngram", 8));
        hp_.ple_conv_kernel     = static_cast<uint32_t>(gguf_.get_u64(a + "ple.conv_kernel", 4));
        hp_.ple_eos_token_id    = static_cast<int32_t>(gguf_.get_i64(a + "ple.eos_token_id", 248044));
        hp_.ple_image_token_id  = static_cast<int32_t>(gguf_.get_i64(a + "ple.image_token_id", hp_.ple_eos_token_id));
        hp_.ple_head_dim        = static_cast<uint32_t>(gguf_.get_u64(a + "embedding_length_per_layer_input", 128));
        hp_.ple_n_heads         = (hp_.ple_ngram_size >= 2u) ? (hp_.ple_ngram_size - 1u) * hp_.ple_heads_per_ngram : 0u;
        if (hp_.ple_ngram_size < 2u || hp_.ple_ngram_size > 4u || hp_.ple_n_heads == 0 || hp_.ple_n_heads > 32u) {
            return PRT_ERR_UNSUPPORTED_ARCH;
        }
        const auto* mults   = gguf_.get_int_array(a + "ple.layer_multipliers");
        const auto* offsets = gguf_.get_int_array(a + "ple.head_offsets");
        const auto* vsizes  = gguf_.get_int_array(a + "ple.head_vocab_sizes");
        if (!mults || mults->size() < hp_.ple_ngram_size ||
            !offsets || offsets->size() < hp_.ple_n_heads ||
            !vsizes || vsizes->size() < hp_.ple_n_heads) {
            return PRT_ERR_CORRUPT_GGUF;
        }
        for (uint32_t i = 0; i < hp_.ple_ngram_size; ++i) hp_.ple_multipliers[i] = static_cast<uint64_t>((*mults)[i]);
        for (uint32_t h = 0; h < hp_.ple_n_heads; ++h) {
            hp_.ple_head_offsets[h]     = static_cast<uint32_t>((*offsets)[h]);
            hp_.ple_head_vocab_sizes[h] = static_cast<uint32_t>((*vsizes)[h]);
        }
        per_layer_tok_embd_ = gguf_.find_tensor("per_layer_token_embd.weight");
        if (!per_layer_tok_embd_) return PRT_ERR_CORRUPT_GGUF;
        if (const TensorView* sc = gguf_.find_tensor("per_layer_token_embd.scale"); sc && sc->type == TensorType::F32) {
            per_layer_tok_embd_scale_ = *static_cast<const float*>(sc->data);
        } else {
            per_layer_tok_embd_scale_ = 1.0f;
        }
    }

    hp_.is_recurrent.assign(hp_.n_layers, 0);
    const auto* rec = gguf_.get_int_array(a + "attention.recurrent_layers");
    const uint32_t interval = static_cast<uint32_t>(gguf_.get_u64(a + "full_attention_interval", 4));
    for (uint32_t l = 0; l < hp_.n_layers; ++l) {
        hp_.is_recurrent[l] = (rec && l < rec->size()) ? ((*rec)[l] != 0) : (((l + 1) % interval) != 0);
    }
    hp_.layer_slot.assign(hp_.n_layers, 0);
    hp_.n_rec_layers = hp_.n_attn_layers = 0;
    for (uint32_t l = 0; l < hp_.n_layers; ++l) {
        hp_.layer_slot[l] = hp_.is_recurrent[l] ? hp_.n_rec_layers++ : hp_.n_attn_layers++;
    }

    ple_conv1d_f32_.clear();
    llm_layers_.assign(hp_.n_layers, LLMLayerWeights{});
    for (uint32_t l = 0; l < hp_.n_layers; ++l) {
        char pfx[32];
        std::snprintf(pfx, sizeof(pfx), "blk.%u.", l);
        const std::string p(pfx);
        auto& lw = llm_layers_[l];

        lw.hc_attn_norm        = gguf_.find_tensor(p + "hc_attn_norm.weight");
        lw.hc_attn_up          = gguf_.find_tensor(p + "hc_attn_up.weight");
        lw.hc_attn_down_inject = gguf_.find_tensor(p + "hc_attn_down_inject.weight");
        lw.hc_attn_down        = gguf_.find_tensor(p + "hc_attn_down.weight");
        lw.hc_attn_inject      = gguf_.find_tensor(p + "hc_attn_inject.weight");
        lw.hc_ffn_norm         = gguf_.find_tensor(p + "hc_ffn_norm.weight");
        lw.hc_ffn_up           = gguf_.find_tensor(p + "hc_ffn_up.weight");
        lw.hc_ffn_down_inject  = gguf_.find_tensor(p + "hc_ffn_down_inject.weight");
        lw.hc_ffn_down         = gguf_.find_tensor(p + "hc_ffn_down.weight");
        lw.hc_ffn_inject       = gguf_.find_tensor(p + "hc_ffn_inject.weight");
        const bool ok_hc_a = lw.hc_attn_norm && lw.hc_attn_up && (lw.hc_attn_down_inject || (lw.hc_attn_down && lw.hc_attn_inject));
        const bool ok_hc_f = lw.hc_ffn_norm  && lw.hc_ffn_up  && (lw.hc_ffn_down_inject  || (lw.hc_ffn_down  && lw.hc_ffn_inject));
        if (!ok_hc_a || !ok_hc_f) return PRT_ERR_CORRUPT_GGUF;

        if (hp_.is_recurrent[l]) {
            lw.ssm_qkv_gate   = gguf_.find_tensor(p + "attn_qkv_gate.weight");
            lw.ssm_qkv        = gguf_.find_tensor(p + "attn_qkv.weight");
            lw.ssm_z          = gguf_.find_tensor(p + "attn_gate.weight");
            lw.ssm_beta_alpha = gguf_.find_tensor(p + "ssm_beta_alpha.weight");
            lw.ssm_alpha      = gguf_.find_tensor(p + "ssm_alpha.weight");
            lw.ssm_beta       = gguf_.find_tensor(p + "ssm_beta.weight");
            lw.ssm_a          = gguf_.find_tensor(p + "ssm_a");
            lw.ssm_dt_bias    = gguf_.find_tensor(p + "ssm_dt.bias");
            lw.ssm_conv1d     = gguf_.find_tensor(p + "ssm_conv1d.weight");
            lw.ssm_norm       = gguf_.find_tensor(p + "ssm_norm.weight");
            lw.ssm_out        = gguf_.find_tensor(p + "ssm_out.weight");
            const bool has_qkvz = (lw.ssm_qkv_gate != nullptr) || (lw.ssm_qkv && lw.ssm_z);
            const bool has_ba   = (lw.ssm_beta_alpha != nullptr) || (lw.ssm_alpha && lw.ssm_beta);
            if (!has_qkvz || !has_ba || !lw.ssm_a || !lw.ssm_dt_bias ||
                !lw.ssm_conv1d || !lw.ssm_norm || !lw.ssm_out) {
                return PRT_ERR_CORRUPT_GGUF;
            }
        } else {
            lw.wq           = gguf_.find_tensor(p + "attn_q.weight");
            lw.wk           = gguf_.find_tensor(p + "attn_k.weight");
            lw.wv           = gguf_.find_tensor(p + "attn_v.weight");
            lw.wo           = gguf_.find_tensor(p + "attn_output.weight");
            lw.q_norm       = gguf_.find_tensor(p + "attn_q_norm.weight");
            lw.k_norm       = gguf_.find_tensor(p + "attn_k_norm.weight");
            lw.index_q_proj = gguf_.find_tensor(p + "indexer.q_proj.weight");
            lw.index_k_proj = gguf_.find_tensor(p + "indexer.k_proj.weight");
            lw.index_q_norm = gguf_.find_tensor(p + "indexer.q_norm.weight");
            lw.index_k_norm = gguf_.find_tensor(p + "indexer.k_norm.weight");
            if (!lw.wq || !lw.wk || !lw.wv || !lw.wo || !lw.q_norm || !lw.k_norm) return PRT_ERR_CORRUPT_GGUF;
        }

        if (hp_.has_ple && l == hp_.ple_layer) {
            lw.ple_key        = gguf_.find_tensor(p + "ple_key.weight");
            lw.ple_value      = gguf_.find_tensor(p + "ple_value.weight");
            lw.ple_norm_key   = gguf_.find_tensor(p + "ple_norm_key.weight");
            lw.ple_norm_query = gguf_.find_tensor(p + "ple_norm_query.weight");
            lw.ple_norm_conv  = gguf_.find_tensor(p + "ple_norm_conv.weight");
            lw.ple_conv1d     = gguf_.find_tensor(p + "ple_conv1d.weight");
            if (!lw.ple_key || !lw.ple_value || !lw.ple_norm_key || !lw.ple_norm_query ||
                !lw.ple_norm_conv || !lw.ple_conv1d) {
                return PRT_ERR_CORRUPT_GGUF;
            }
            const size_t n_cw = static_cast<size_t>(hp_.hc_mult) * hp_.hidden_dim * hp_.ple_conv_kernel;
            ple_conv1d_f32_.resize(n_cw);
            if (lw.ple_conv1d->type == TensorType::F32) {
                std::memcpy(ple_conv1d_f32_.data(), lw.ple_conv1d->data, n_cw * sizeof(float));
            } else if (lw.ple_conv1d->type == TensorType::F16) {
                const auto* src = static_cast<const uint16_t*>(lw.ple_conv1d->data);
                for (size_t i = 0; i < n_cw; ++i) ple_conv1d_f32_[i] = fp16_to_fp32(src[i]);
            } else if (lw.ple_conv1d->type == TensorType::BF16) {
                const auto* src = static_cast<const uint16_t*>(lw.ple_conv1d->data);
                for (size_t i = 0; i < n_cw; ++i) ple_conv1d_f32_[i] = bf16_to_fp32(src[i]);
            } else {
                return PRT_ERR_UNSUPPORTED_QUANT;
            }
        }

        if (hp_.is_moe) {
            lw.ffn_gate_inp       = gguf_.find_tensor(p + "ffn_gate_inp.weight");
            lw.ffn_gate_exps      = gguf_.find_tensor(p + "ffn_gate_exps.weight");
            lw.ffn_up_exps        = gguf_.find_tensor(p + "ffn_up_exps.weight");
            lw.ffn_gate_up_exps   = gguf_.find_tensor(p + "ffn_gate_up_exps.weight");
            lw.ffn_down_exps      = gguf_.find_tensor(p + "ffn_down_exps.weight");
            lw.ffn_gate_inp_shexp = gguf_.find_tensor(p + "ffn_gate_inp_shexp.weight");
            lw.ffn_gate_shexp     = gguf_.find_tensor(p + "ffn_gate_shexp.weight");
            lw.ffn_up_shexp       = gguf_.find_tensor(p + "ffn_up_shexp.weight");
            lw.ffn_down_shexp     = gguf_.find_tensor(p + "ffn_down_shexp.weight");
        } else {
            lw.w_gate = gguf_.find_tensor(p + "ffn_gate.weight");
            lw.w_up   = gguf_.find_tensor(p + "ffn_up.weight");
            lw.w_down = gguf_.find_tensor(p + "ffn_down.weight");
            if (!lw.w_gate || !lw.w_up || !lw.w_down) return PRT_ERR_CORRUPT_GGUF;
        }
    }

    // Optional Qwen4 native blk.40 MTP (Multi-Token Prediction, nextn_predict_layers >= 1)
    hp_.has_mtp = false;
    mtp_weights_ = Qwen4MtpWeights{};
    const uint32_t n_nextn = static_cast<uint32_t>(gguf_.get_u64(a + "nextn_predict_layers", 0));
    if (n_nextn >= 1u) {
        char mpfx[32];
        std::snprintf(mpfx, sizeof(mpfx), "blk.%u.", hp_.n_layers);
        const std::string mp(mpfx);
        auto& mw = mtp_weights_;
        mw.enorm        = gguf_.find_tensor(mp + "nextn.enorm.weight");
        mw.hnorm        = gguf_.find_tensor(mp + "nextn.hnorm.weight");
        mw.eh_proj      = gguf_.find_tensor(mp + "nextn.eh_proj.weight");
        mw.hc_head_norm = gguf_.find_tensor(mp + "nextn.hc_head_norm.weight");
        mw.hc_head_down = gguf_.find_tensor(mp + "nextn.hc_head_down.weight");
        mw.hc_head_up   = gguf_.find_tensor(mp + "nextn.hc_head_up.weight");

        auto& ml = mw.layer;
        ml.hc_attn_norm        = gguf_.find_tensor(mp + "hc_attn_norm.weight");
        ml.hc_attn_up          = gguf_.find_tensor(mp + "hc_attn_up.weight");
        ml.hc_attn_down_inject = gguf_.find_tensor(mp + "hc_attn_down_inject.weight");
        ml.hc_attn_down        = gguf_.find_tensor(mp + "hc_attn_down.weight");
        ml.hc_attn_inject      = gguf_.find_tensor(mp + "hc_attn_inject.weight");
        ml.hc_ffn_norm         = gguf_.find_tensor(mp + "hc_ffn_norm.weight");
        ml.hc_ffn_up           = gguf_.find_tensor(mp + "hc_ffn_up.weight");
        ml.hc_ffn_down_inject  = gguf_.find_tensor(mp + "hc_ffn_down_inject.weight");
        ml.hc_ffn_down         = gguf_.find_tensor(mp + "hc_ffn_down.weight");
        ml.hc_ffn_inject       = gguf_.find_tensor(mp + "hc_ffn_inject.weight");
        ml.wq                  = gguf_.find_tensor(mp + "attn_q.weight");
        ml.wk                  = gguf_.find_tensor(mp + "attn_k.weight");
        ml.wv                  = gguf_.find_tensor(mp + "attn_v.weight");
        ml.wo                  = gguf_.find_tensor(mp + "attn_output.weight");
        ml.q_norm              = gguf_.find_tensor(mp + "attn_q_norm.weight");
        ml.k_norm              = gguf_.find_tensor(mp + "attn_k_norm.weight");
        ml.index_q_proj        = gguf_.find_tensor(mp + "indexer.q_proj.weight");
        ml.index_k_proj        = gguf_.find_tensor(mp + "indexer.k_proj.weight");
        ml.index_q_norm        = gguf_.find_tensor(mp + "indexer.q_norm.weight");
        ml.index_k_norm        = gguf_.find_tensor(mp + "indexer.k_norm.weight");
        ml.ffn_gate_inp        = gguf_.find_tensor(mp + "ffn_gate_inp.weight");
        ml.ffn_gate_exps       = gguf_.find_tensor(mp + "ffn_gate_exps.weight");
        ml.ffn_up_exps         = gguf_.find_tensor(mp + "ffn_up_exps.weight");
        ml.ffn_gate_up_exps    = gguf_.find_tensor(mp + "ffn_gate_up_exps.weight");
        ml.ffn_down_exps       = gguf_.find_tensor(mp + "ffn_down_exps.weight");
        ml.ffn_gate_inp_shexp  = gguf_.find_tensor(mp + "ffn_gate_inp_shexp.weight");
        ml.ffn_gate_shexp      = gguf_.find_tensor(mp + "ffn_gate_shexp.weight");
        ml.ffn_up_shexp        = gguf_.find_tensor(mp + "ffn_up_shexp.weight");
        ml.ffn_down_shexp      = gguf_.find_tensor(mp + "ffn_down_shexp.weight");
        ml.w_gate              = gguf_.find_tensor(mp + "ffn_gate.weight");
        ml.w_up                = gguf_.find_tensor(mp + "ffn_up.weight");
        ml.w_down              = gguf_.find_tensor(mp + "ffn_down.weight");
    }

    if (hp_.is_moe) {
        prt_status_t lst = bind_les_moe_packed_layers();
        if (lst != PRT_OK) return lst;
        for (uint32_t l = 0; l < hp_.n_layers; ++l) {
            const auto& lw = llm_layers_[l];
            const bool has_gu = (lw.ffn_gate_up_exps != nullptr) || (lw.ffn_gate_exps && lw.ffn_up_exps);
            if (!lw.ffn_gate_inp || !has_gu || !lw.ffn_down_exps) return PRT_ERR_CORRUPT_GGUF;
        }
    }

    if (n_nextn >= 1u) {
        const auto& mw = mtp_weights_;
        const auto& ml = mw.layer;
        const bool ok_hc  = ml.hc_attn_norm && ml.hc_attn_up && (ml.hc_attn_down_inject || (ml.hc_attn_down && ml.hc_attn_inject)) &&
                            ml.hc_ffn_norm  && ml.hc_ffn_up  && (ml.hc_ffn_down_inject  || (ml.hc_ffn_down  && ml.hc_ffn_inject));
        const bool ok_att = ml.wq && ml.wk && ml.wv && ml.wo && ml.q_norm && ml.k_norm;
        const bool ok_ffn = hp_.is_moe
            ? (ml.ffn_gate_inp && (ml.ffn_gate_up_exps || (ml.ffn_gate_exps && ml.ffn_up_exps)) && ml.ffn_down_exps)
            : (ml.w_gate && ml.w_up && ml.w_down);
        if (mw.enorm && mw.hnorm && mw.eh_proj && mw.hc_head_norm && mw.hc_head_down && mw.hc_head_up &&
            ok_hc && ok_att && ok_ffn) {
            hp_.has_mtp       = true;
            hp_.mtp_layer_idx = hp_.n_layers;
            hp_.mtp_kv_slot   = hp_.n_attn_layers;
        }
    }
    return PRT_OK;
}

// ── Zero-Copy OpenBMB `les.moe.layout` v1 (`LCO-*` Packed Expert-Major GGUF) Reader ──
prt_status_t EngineImpl::bind_les_moe_packed_layers() {
    if (gguf_.has_meta("les.moe.version") && gguf_.get_u64("les.moe.version", 0) != 1u) {
        return PRT_ERR_UNSUPPORTED_ARCH;
    }
    if (const auto* reqs = gguf_.get_string_array("les.moe.requires")) {
        for (const std::string& cap : *reqs) {
            if (cap != "moe.expert_major_packed_v1") return PRT_ERR_UNSUPPORTED_ARCH;
        }
    }
    if (!gguf_.has_meta("les.moe.layout")) return PRT_OK;

    const std::string layout_json = gguf_.get_string("les.moe.layout", "");
    if (layout_json.empty()) return PRT_ERR_CORRUPT_GGUF;

    LesJsonParser jp { layout_json.data(), layout_json.data() + layout_json.size() };
    LesJsonVal root;
    if (!jp.parse_val(root) || root.kind != LesJsonVal::kObj) return PRT_ERR_CORRUPT_GGUF;
    if (root.get_i64("les_version", 0) != 1 || root.get_str("layout") != "expert_major_packed") {
        return PRT_ERR_UNSUPPORTED_ARCH;
    }
    const int64_t align_v = root.get_i64("alignment", 0);
    if (align_v < 2048 || (align_v & (align_v - 1)) != 0) return PRT_ERR_CORRUPT_GGUF;

    const LesJsonVal* layers_v = root.find("layers");
    if (!layers_v || layers_v->kind != LesJsonVal::kArr) return PRT_ERR_CORRUPT_GGUF;

    const uint32_t h     = hp_.hidden_dim;
    const uint32_t e_ffn = hp_.expert_ffn_dim;
    const uint32_t n_exp = hp_.n_experts;

    for (const auto& lv : layers_v->arr) {
        if (lv.kind != LesJsonVal::kObj) return PRT_ERR_CORRUPT_GGUF;
        const int64_t l_idx = lv.get_i64("layer", -1);
        if (l_idx < 0) return PRT_ERR_CORRUPT_GGUF;
        LLMLayerWeights* target_lw = nullptr;
        if (static_cast<uint64_t>(l_idx) < llm_layers_.size()) {
            target_lw = &llm_layers_[static_cast<size_t>(l_idx)];
        } else if (static_cast<uint64_t>(l_idx) == llm_layers_.size()) {
            target_lw = &mtp_weights_.layer;
        } else {
            return PRT_ERR_CORRUPT_GGUF;
        }

        if (lv.get_i64("n_expert", -1) != static_cast<int64_t>(n_exp) ||
            lv.get_i64("n_ff_exp", -1) != static_cast<int64_t>(e_ffn)) {
            return PRT_ERR_CORRUPT_GGUF;
        }
        const LesJsonVal* groups_v = lv.find("groups");
        if (!groups_v || groups_v->kind != LesJsonVal::kArr || groups_v->arr.size() != 1u) {
            return PRT_ERR_UNSUPPORTED_ARCH;
        }
        const LesJsonVal& gv = groups_v->arr[0];
        if (gv.get_i64("expert_begin", -1) != 0 ||
            gv.get_i64("expert_count", -1) != static_cast<int64_t>(n_exp)) {
            return PRT_ERR_CORRUPT_GGUF;
        }
        const int64_t exp_stride_i = gv.get_i64("expert_stride", 0);
        if (exp_stride_i <= 0 || (exp_stride_i % 32) != 0) return PRT_ERR_CORRUPT_GGUF;
        const size_t exp_stride = static_cast<size_t>(exp_stride_i);

        const std::string carrier_name = gv.get_str("tensor_name");
        const TensorView* carrier = gguf_.find_tensor(carrier_name);
        if (!carrier || carrier->type != TensorType::I8 || !carrier->data ||
            carrier->byte_size != exp_stride * static_cast<size_t>(n_exp)) {
            return PRT_ERR_CORRUPT_GGUF;
        }

        const LesJsonVal* tens_v = gv.find("tensors");
        if (!tens_v || tens_v->kind != LesJsonVal::kArr || tens_v->arr.size() < 3u) {
            return PRT_ERR_CORRUPT_GGUF;
        }

        const TensorView* gate_tv = nullptr;
        const TensorView* up_tv   = nullptr;
        const TensorView* down_tv = nullptr;
        for (const auto& tv_j : tens_v->arr) {
            const std::string fam   = tv_j.get_str("tensor_family");
            const std::string tname = tv_j.get_str("type");
            const int64_t off_i     = tv_j.get_i64("offset_in_expert", -1);
            const int64_t bpe_i     = tv_j.get_i64("bytes_per_expert", -1);
            TensorType qt = TensorType::F32;
            if (off_i < 0 || bpe_i <= 0 || (off_i % 32) != 0 || (bpe_i % 32) != 0 ||
                static_cast<size_t>(off_i) + static_cast<size_t>(bpe_i) > exp_stride ||
                !parse_ggml_type_name(tname, qt) || qt == TensorType::I8) {
                return PRT_ERR_CORRUPT_GGUF;
            }

            const bool is_down = (fam == "ffn_down_exps");
            const bool is_gate = (fam == "ffn_gate_exps");
            const bool is_up   = (fam == "ffn_up_exps");
            if (!is_down && !is_gate && !is_up) continue;

            const uint32_t in_d  = is_down ? e_ffn : h;
            const uint32_t out_d = is_down ? h     : e_ffn;
            const size_t expect_bpe = static_cast<size_t>(out_d) * tensor_row_bytes(qt, in_d);
            if (static_cast<size_t>(bpe_i) != expect_bpe) return PRT_ERR_CORRUPT_GGUF;

            TensorView sv {};
            sv.name   = carrier_name + ":" + fam;
            sv.type   = qt;
            sv.n_dims = 3u;
            sv.dims[0] = in_d;
            sv.dims[1] = out_d;
            sv.dims[2] = n_exp;
            sv.dims[3] = 1u;
            sv.offset_from_data = carrier->offset_from_data + static_cast<uint64_t>(off_i);
            sv.byte_size = carrier->byte_size - static_cast<size_t>(off_i);
            sv.data = static_cast<const uint8_t*>(carrier->data) + static_cast<size_t>(off_i);
            synthetic_views_.push_back(std::move(sv));
            const TensorView* ptr = &synthetic_views_.back();
            if (is_gate)      { if (gate_tv) return PRT_ERR_CORRUPT_GGUF; gate_tv = ptr; }
            else if (is_up)   { if (up_tv)   return PRT_ERR_CORRUPT_GGUF; up_tv   = ptr; }
            else if (is_down) { if (down_tv) return PRT_ERR_CORRUPT_GGUF; down_tv = ptr; }
        }

        if (!gate_tv || !up_tv || !down_tv) return PRT_ERR_CORRUPT_GGUF;
        target_lw->ffn_gate_exps     = gate_tv;
        target_lw->ffn_up_exps       = up_tv;
        target_lw->ffn_gate_up_exps  = nullptr;
        target_lw->ffn_down_exps     = down_tv;
        target_lw->moe_expert_stride = exp_stride;
    }
    return PRT_OK;
}

prt_status_t EngineImpl::bind_lfm2_hybrid_layers() {
    const std::string a = "lfm2.";
    hp_.hybrid_lfm2    = true;
    hp_.rope_neox      = true;
    hp_.ssm_conv_kernel = static_cast<uint32_t>(gguf_.get_u64(a + "shortconv.l_cache", 3));
    if (hp_.ssm_conv_kernel < 2) return PRT_ERR_UNSUPPORTED_ARCH;

    const auto* kv_arr = gguf_.get_int_array(a + "attention.head_count_kv");
    hp_.is_recurrent.assign(hp_.n_layers, 0);
    hp_.layer_slot.assign(hp_.n_layers, 0);
    hp_.n_rec_layers = 0;
    hp_.n_attn_layers = 0;
    for (uint32_t l = 0; l < hp_.n_layers; ++l) {
        const bool is_sc = (kv_arr && l < kv_arr->size()) ? ((*kv_arr)[l] == 0) : false;
        hp_.is_recurrent[l] = is_sc ? 1 : 0;
        hp_.layer_slot[l] = is_sc ? hp_.n_rec_layers++ : hp_.n_attn_layers++;
    }

    llm_layers_.assign(hp_.n_layers, LLMLayerWeights{});
    for (uint32_t l = 0; l < hp_.n_layers; ++l) {
        char pfx[32];
        std::snprintf(pfx, sizeof(pfx), "blk.%u.", l);
        const std::string p(pfx);
        auto& lw = llm_layers_[l];
        lw.attn_norm = gguf_.find_tensor(p + "attn_norm.weight");
        lw.ffn_norm  = gguf_.find_tensor(p + "ffn_norm.weight");
        lw.w_gate    = gguf_.find_tensor(p + "ffn_gate.weight");
        lw.w_up      = gguf_.find_tensor(p + "ffn_up.weight");
        lw.w_down    = gguf_.find_tensor(p + "ffn_down.weight");
        if (!lw.attn_norm || !lw.ffn_norm || !lw.w_gate || !lw.w_up || !lw.w_down) return PRT_ERR_CORRUPT_GGUF;
        if (hp_.is_recurrent[l]) {
            lw.sc_conv     = gguf_.find_tensor(p + "shortconv.conv.weight");
            lw.sc_in_proj  = gguf_.find_tensor(p + "shortconv.in_proj.weight");
            lw.sc_out_proj = gguf_.find_tensor(p + "shortconv.out_proj.weight");
            if (!lw.sc_conv || !lw.sc_in_proj || !lw.sc_out_proj || lw.sc_conv->type != TensorType::F32) {
                return PRT_ERR_CORRUPT_GGUF;
            }
        } else {
            lw.wq     = gguf_.find_tensor(p + "attn_q.weight");
            lw.wk     = gguf_.find_tensor(p + "attn_k.weight");
            lw.wv     = gguf_.find_tensor(p + "attn_v.weight");
            lw.wo     = gguf_.find_tensor(p + "attn_output.weight");
            lw.q_norm = gguf_.find_tensor(p + "attn_q_norm.weight");
            lw.k_norm = gguf_.find_tensor(p + "attn_k_norm.weight");
            if (!lw.wq || !lw.wk || !lw.wv || !lw.wo || !lw.q_norm || !lw.k_norm) {
                return PRT_ERR_CORRUPT_GGUF;
            }
        }
    }
    return PRT_OK;
}

prt_status_t EngineImpl::bind_external_mmproj() {
    const std::string proj_type = mmproj_gguf_.get_string("clip.projector_type", "");
    if (proj_type == "minicpmv4_7" || proj_type == "minicpmv4_6" || proj_type == "minicpm_ocr_1_0") {
        hp_.vis_projector = VisionProjectorType::MiniCPMV47;
        hp_.family = PRT_FAMILY_MINICPM_V;
    } else if (proj_type == "idefics3") {
        hp_.vis_projector = VisionProjectorType::Idefics3;
        hp_.family = PRT_FAMILY_SMOLVLM2;
    } else if (proj_type == "lfm2") {
        hp_.vis_projector = VisionProjectorType::LFM2;
        hp_.family = PRT_FAMILY_LFM2_VL;
    } else if (proj_type == "qwen3vl_merger") {
        hp_.vis_projector = VisionProjectorType::Qwen3VL;
        hp_.family = PRT_FAMILY_QWEN3_VL;
    } else {
        return PRT_ERR_UNSUPPORTED_ARCH;
    }

    hp_.has_vision        = true;
    hp_.vis_minicpmv47    = (hp_.vis_projector == VisionProjectorType::MiniCPMV47);
    hp_.vis_image_size    = static_cast<uint32_t>(mmproj_gguf_.get_u64("clip.vision.image_size", 448));
    hp_.vis_patch_size    = static_cast<uint32_t>(mmproj_gguf_.get_u64("clip.vision.patch_size", 14));
    hp_.vis_hidden_dim    = static_cast<uint32_t>(mmproj_gguf_.get_u64("clip.vision.embedding_length", 1152));
    hp_.vis_ffn_dim       = static_cast<uint32_t>(mmproj_gguf_.get_u64("clip.vision.feed_forward_length", 4304));
    hp_.vis_n_layers      = static_cast<uint32_t>(mmproj_gguf_.get_u64("clip.vision.block_count", 27));
    hp_.vis_n_heads       = static_cast<uint32_t>(mmproj_gguf_.get_u64("clip.vision.attention.head_count", 16));
    const uint64_t def_merge = (hp_.vis_projector == VisionProjectorType::Qwen3VL || hp_.vis_projector == VisionProjectorType::LFM2) ? 2 : 4;
    hp_.vis_spatial_merge = static_cast<uint32_t>(mmproj_gguf_.get_u64("clip.vision.projector.scale_factor",
        mmproj_gguf_.get_u64("clip.vision.spatial_merge_size", def_merge)));
    hp_.vis_max_slice_nums= static_cast<uint32_t>(mmproj_gguf_.get_u64("clip.vision.max_slice_nums", 9));
    hp_.vis_ln_eps        = mmproj_gguf_.get_f32("clip.vision.attention.layer_norm_epsilon", 1e-6f);

    if (const auto* wa = mmproj_gguf_.get_int_array("clip.vision.wa_layer_indexes"); wa && !wa->empty()) {
        hp_.vis_insert_layer_id = static_cast<uint32_t>((*wa)[0]);
    } else {
        hp_.vis_insert_layer_id = 6;
    }
    if (const auto* m = mmproj_gguf_.get_float_array("clip.vision.image_mean"); m && m->size() >= 3) {
        for (int c = 0; c < 3; ++c) hp_.image_mean[c] = (*m)[c];
    }
    if (const auto* s = mmproj_gguf_.get_float_array("clip.vision.image_std"); s && s->size() >= 3) {
        for (int c = 0; c < 3; ++c) hp_.image_inv_std[c] = (*s)[c] > 0.0f ? (1.0f / (*s)[c]) : 1.0f;
    }

    const uint32_t proj_dim = static_cast<uint32_t>(mmproj_gguf_.get_u64("clip.vision.projection_dim", hp_.hidden_dim));
    if (proj_dim != hp_.hidden_dim || hp_.vis_n_layers == 0 || hp_.vis_hidden_dim == 0) {
        return PRT_ERR_CORRUPT_GGUF;
    }

    vis_patch_w_   = mmproj_gguf_.find_tensor("v.patch_embd.weight");
    vis_patch_w1_  = mmproj_gguf_.find_tensor("v.patch_embd.weight.1");
    vis_patch_b_   = mmproj_gguf_.find_tensor("v.patch_embd.bias");
    vis_pos_embd_  = mmproj_gguf_.find_tensor("v.position_embd.weight");
    vis_post_ln_w_ = mmproj_gguf_.find_tensor("v.post_ln.weight");
    vis_post_ln_b_ = mmproj_gguf_.find_tensor("v.post_ln.bias");
    if (!vis_patch_w_ || !vis_pos_embd_) return PRT_ERR_CORRUPT_GGUF;

    // Bind per-layer vision transformer blocks (handles separate Q/K/V, fused QKV, and legacy swapped ffn_up/down)
    vis_layers_.assign(hp_.vis_n_layers, VisionLayerWeights{});
    uint32_t ds_found = 0;
    for (uint32_t l = 0; l < hp_.vis_n_layers; ++l) {
        char pfx[32];
        std::snprintf(pfx, sizeof(pfx), "v.blk.%u.", l);
        const std::string p(pfx);
        auto& vw = vis_layers_[l];
        vw.ln1_w = mmproj_gguf_.find_tensor(p + "ln1.weight");
        vw.ln1_b = mmproj_gguf_.find_tensor(p + "ln1.bias");
        vw.wq    = mmproj_gguf_.find_tensor(p + "attn_q.weight");
        vw.qb    = mmproj_gguf_.find_tensor(p + "attn_q.bias");
        vw.wk    = mmproj_gguf_.find_tensor(p + "attn_k.weight");
        vw.kb    = mmproj_gguf_.find_tensor(p + "attn_k.bias");
        vw.wv    = mmproj_gguf_.find_tensor(p + "attn_v.weight");
        vw.vb    = mmproj_gguf_.find_tensor(p + "attn_v.bias");
        vw.wqkv  = mmproj_gguf_.find_tensor(p + "attn_qkv.weight");
        vw.qkvb  = mmproj_gguf_.find_tensor(p + "attn_qkv.bias");
        vw.wo    = mmproj_gguf_.find_tensor(p + "attn_out.weight");
        vw.ob    = mmproj_gguf_.find_tensor(p + "attn_out.bias");
        vw.ln2_w = mmproj_gguf_.find_tensor(p + "ln2.weight");
        vw.ln2_b = mmproj_gguf_.find_tensor(p + "ln2.bias");
        const TensorView* f_up_w = mmproj_gguf_.find_tensor(p + "ffn_up.weight");
        const TensorView* f_up_b = mmproj_gguf_.find_tensor(p + "ffn_up.bias");
        const TensorView* f_dn_w = mmproj_gguf_.find_tensor(p + "ffn_down.weight");
        const TensorView* f_dn_b = mmproj_gguf_.find_tensor(p + "ffn_down.bias");
        // Auto-detect swapped legacy clip-converter naming (e.g. SmolVLM2 idefics3): fc1 must map vh -> vff!
        if (f_up_w && f_dn_w && f_up_w->dims[0] != hp_.vis_hidden_dim && f_dn_w->dims[0] == hp_.vis_hidden_dim) {
            vw.fc1_w = f_dn_w; vw.fc1_b = f_dn_b;
            vw.fc2_w = f_up_w; vw.fc2_b = f_up_b;
        } else {
            vw.fc1_w = f_up_w; vw.fc1_b = f_up_b;
            vw.fc2_w = f_dn_w; vw.fc2_b = f_dn_b;
        }
        const bool has_qkv = (vw.wqkv != nullptr) || (vw.wq && vw.wk && vw.wv);
        if (!vw.ln1_w || !has_qkv || !vw.wo || !vw.ln2_w || !vw.fc1_w || !vw.fc2_w) {
            return PRT_ERR_CORRUPT_GGUF;
        }
        if (hp_.vis_projector == VisionProjectorType::Qwen3VL) {
            char dsp[32];
            std::snprintf(dsp, sizeof(dsp), "v.deepstack.%u.", l);
            const std::string ds(dsp);
            vw.ds_norm_w = mmproj_gguf_.find_tensor(ds + "norm.weight");
            vw.ds_norm_b = mmproj_gguf_.find_tensor(ds + "norm.bias");
            vw.ds_fc1_w  = mmproj_gguf_.find_tensor(ds + "fc1.weight");
            vw.ds_fc1_b  = mmproj_gguf_.find_tensor(ds + "fc1.bias");
            vw.ds_fc2_w  = mmproj_gguf_.find_tensor(ds + "fc2.weight");
            vw.ds_fc2_b  = mmproj_gguf_.find_tensor(ds + "fc2.bias");
            if (vw.has_deepstack()) ++ds_found;
        }
    }

    // Bind projector-specific merger weights
    if (hp_.vis_projector == VisionProjectorType::MiniCPMV47) {
        if (hp_.vis_spatial_merge != 2 && hp_.vis_spatial_merge != 4) return PRT_ERR_CORRUPT_GGUF;
        mm_input_norm_w_ = mmproj_gguf_.find_tensor("mm.input_norm.weight");
        mm_input_norm_b_ = mmproj_gguf_.find_tensor("mm.input_norm.bias");
        mm_up_w_         = mmproj_gguf_.find_tensor("mm.up.weight");
        mm_up_b_         = mmproj_gguf_.find_tensor("mm.up.bias");
        mm_down_w_       = mmproj_gguf_.find_tensor("mm.down.weight");
        mm_down_b_       = mmproj_gguf_.find_tensor("mm.down.bias");
        vis_tok_embd_sep_= mmproj_gguf_.find_tensor("v.tok_embd_sep");
        if (!mm_input_norm_w_ || !mm_up_w_ || !mm_down_w_) return PRT_ERR_CORRUPT_GGUF;

        if (hp_.vis_spatial_merge == 4) {
            auto& vm = vit_merger_;
            vm.ln1_w     = mmproj_gguf_.find_tensor("v.vit_merger.ln1.weight");
            vm.ln1_b     = mmproj_gguf_.find_tensor("v.vit_merger.ln1.bias");
            vm.wq        = mmproj_gguf_.find_tensor("v.vit_merger.attn_q.weight");
            vm.qb        = mmproj_gguf_.find_tensor("v.vit_merger.attn_q.bias");
            vm.wk        = mmproj_gguf_.find_tensor("v.vit_merger.attn_k.weight");
            vm.kb        = mmproj_gguf_.find_tensor("v.vit_merger.attn_k.bias");
            vm.wv        = mmproj_gguf_.find_tensor("v.vit_merger.attn_v.weight");
            vm.vb        = mmproj_gguf_.find_tensor("v.vit_merger.attn_v.bias");
            vm.wo        = mmproj_gguf_.find_tensor("v.vit_merger.attn_out.weight");
            vm.ob        = mmproj_gguf_.find_tensor("v.vit_merger.attn_out.bias");
            vm.ds_ln_w   = mmproj_gguf_.find_tensor("v.vit_merger.ds_ln.weight");
            vm.ds_ln_b   = mmproj_gguf_.find_tensor("v.vit_merger.ds_ln.bias");
            vm.ds_up_w   = mmproj_gguf_.find_tensor("v.vit_merger.ds_ffn_up.weight");
            vm.ds_up_b   = mmproj_gguf_.find_tensor("v.vit_merger.ds_ffn_up.bias");
            vm.ds_down_w = mmproj_gguf_.find_tensor("v.vit_merger.ds_ffn_down.weight");
            vm.ds_down_b = mmproj_gguf_.find_tensor("v.vit_merger.ds_ffn_down.bias");
            if (!vm.ln1_w || !vm.wq || !vm.wk || !vm.wv || !vm.wo || !vm.ds_ln_w || !vm.ds_up_w || !vm.ds_down_w) {
                return PRT_ERR_CORRUPT_GGUF;
            }
        }
    } else if (hp_.vis_projector == VisionProjectorType::Idefics3) {
        mm_proj_w_ = mmproj_gguf_.find_tensor("mm.model.fc.weight");
        if (!mm_proj_w_) return PRT_ERR_CORRUPT_GGUF;
    } else if (hp_.vis_projector == VisionProjectorType::LFM2) {
        mm_input_norm_w_ = mmproj_gguf_.find_tensor("mm.input_norm.weight");
        mm_input_norm_b_ = mmproj_gguf_.find_tensor("mm.input_norm.bias");
        mm_up_w_         = mmproj_gguf_.find_tensor("mm.1.weight");
        mm_up_b_         = mmproj_gguf_.find_tensor("mm.1.bias");
        mm_down_w_       = mmproj_gguf_.find_tensor("mm.2.weight");
        mm_down_b_       = mmproj_gguf_.find_tensor("mm.2.bias");
        if (!mm_up_w_ || !mm_down_w_) return PRT_ERR_CORRUPT_GGUF;
    } else if (hp_.vis_projector == VisionProjectorType::Qwen3VL) {
        mm_up_w_   = mmproj_gguf_.find_tensor("mm.0.weight");
        mm_up_b_   = mmproj_gguf_.find_tensor("mm.0.bias");
        mm_down_w_ = mmproj_gguf_.find_tensor("mm.2.weight");
        mm_down_b_ = mmproj_gguf_.find_tensor("mm.2.bias");
        if (!mm_up_w_ || !mm_down_w_) return PRT_ERR_CORRUPT_GGUF;
        if (hp_.n_deepstack_layers == 0) hp_.n_deepstack_layers = ds_found;
    }

    return PRT_OK;
}

prt_status_t EngineImpl::bind_lastkv_metadata_and_adapters(const std::string& a) {
    if (!gguf_.has_meta(a + "lastkv.donor_layer")) {
        return PRT_OK;
    }
    if (hp_.n_kv_heads == 0 || (hp_.n_heads % hp_.n_kv_heads) != 0) {
        return PRT_ERR_CORRUPT_GGUF;
    }

    const uint32_t donor = static_cast<uint32_t>(gguf_.get_u64(a + "lastkv.donor_layer", UINT32_MAX));
    const uint32_t chunk = static_cast<uint32_t>(gguf_.get_u64(a + "lastkv.chunk_size", 2048));
    const uint32_t sink  = static_cast<uint32_t>(gguf_.get_u64(a + "lastkv.sink_tokens", 256));
    const std::string mode = gguf_.get_string(a + "lastkv.prev_chunk_mode", "sliding_1c");
    const uint32_t rot_d = static_cast<uint32_t>(gguf_.get_u64(a + "lastkv.rotary_dim", hp_.rope_dims));
    const uint32_t dyn_r = static_cast<uint32_t>(gguf_.get_u64(a + "lastkv.dyn_rank", 0));
    const bool xhdual_meta = gguf_.get_bool(a + "lastkv.cross_head_dual", false);

    if (donor >= hp_.n_layers || chunk == 0 || rot_d > hp_.head_dim || (rot_d & 1u) != 0u) {
        return PRT_ERR_CORRUPT_GGUF;
    }
    if (mode != "sliding_1c" && mode != "sliding_1c_blend_1c" && mode != "blend") {
        return PRT_ERR_UNSUPPORTED_ARCH;
    }

    if (hp_.is_recurrent.empty()) {
        hp_.is_recurrent.assign(hp_.n_layers, 0);
        hp_.layer_slot.assign(hp_.n_layers, 0);
        hp_.n_rec_layers = 0;
        hp_.n_attn_layers = hp_.n_layers;
    }
    if (hp_.is_recurrent[donor]) {
        return PRT_ERR_CORRUPT_GGUF;
    }

    hp_.has_lastkv = true;
    hp_.lastkv_donor_layer = donor;
    hp_.lastkv_donor_slot  = 0;
    hp_.lastkv_chunk_size  = chunk;
    hp_.lastkv_sink_tokens = sink;
    hp_.lastkv_rotary_dim  = rot_d;
    hp_.lastkv_dyn_rank    = dyn_r;
    hp_.lastkv_xhdual      = xhdual_meta;
    hp_.lastkv_num_consumers = 0;
    hp_.lastkv_consumer_slot.assign(hp_.n_layers, -1);

    for (uint32_t l = 0; l < hp_.n_layers; ++l) {
        if (hp_.is_recurrent[l]) continue;
        if (l == donor) {
            hp_.layer_slot[l] = 0u;
            hp_.lastkv_consumer_slot[l] = -1;
        } else {
            hp_.layer_slot[l] = 0u;
            hp_.lastkv_consumer_slot[l] = static_cast<int32_t>(hp_.lastkv_num_consumers++);
        }
    }
    if (hp_.has_mtp) {
        hp_.mtp_kv_slot = 1u;
    }

    auto find_lkv = [&](const std::string& pfx, const char* name) -> const TensorView* {
        if (const TensorView* t = gguf_.find_tensor(pfx + name)) return t;
        return gguf_.find_tensor(pfx + name + ".weight");
    };
    auto elem_cnt = [](const TensorView* tv) -> uint64_t {
        if (!tv || tv->n_dims == 0) return 0;
        uint64_t n = 1;
        for (uint32_t i = 0; i < tv->n_dims; ++i) n *= tv->dims[i];
        return n;
    };
    auto valid_float_tv = [&](const TensorView* tv, uint64_t expected_elems) -> bool {
        if (!tv) return true;
        if (tv->type != TensorType::F32 && tv->type != TensorType::F16 && tv->type != TensorType::BF16) {
            return false;
        }
        return elem_cnt(tv) == expected_elems;
    };

    const uint64_t hd     = hp_.head_dim;
    const uint64_t nh     = hp_.n_heads;
    const uint64_t nkv    = hp_.n_kv_heads;
    const uint64_t half_r = rot_d / 2u;
    const uint64_t nope_d = hd - rot_d;
    const uint64_t q_in_d = (nope_d > 0) ? nope_d : hd;

    for (uint32_t l = 0; l < hp_.n_layers; ++l) {
        if (hp_.lastkv_consumer_slot[l] < 0) continue;
        char pfx[32];
        std::snprintf(pfx, sizeof(pfx), "blk.%u.lastkv.", l);
        const std::string p(pfx);
        auto& lw = llm_layers_[l];

        lw.lkv_mk_rope_a = find_lkv(p, "mk_rope_a");
        lw.lkv_mk_rope_b = find_lkv(p, "mk_rope_b");
        lw.lkv_mk_nope   = find_lkv(p, "mk_nope");
        lw.lkv_mv        = find_lkv(p, "mv");
        lw.lkv_dynq_w1   = find_lkv(p, "dynq_w1");
        lw.lkv_dynq_w2   = find_lkv(p, "dynq_w2");
        lw.lkv_dynq_w3   = find_lkv(p, "dynq_w3");
        lw.lkv_dyno_w1   = find_lkv(p, "dyno_w1");
        lw.lkv_dyno_wq   = find_lkv(p, "dyno_wq");
        lw.lkv_dyno_w2   = find_lkv(p, "dyno_w2");

        bool layer_xh = xhdual_meta;
        if (!layer_xh && nkv == 2u) {
            if ((lw.lkv_mv && elem_cnt(lw.lkv_mv) == 4ULL * hd * hd) ||
                (half_r > 0 && lw.lkv_mk_rope_a && elem_cnt(lw.lkv_mk_rope_a) == 4ULL * half_r)) {
                layer_xh = true;
            }
        }
        lw.lkv_xhdual = layer_xh;
        if (layer_xh) {
            if (nkv != 2u) return PRT_ERR_CORRUPT_GGUF;
            hp_.lastkv_xhdual = true;
            if (!valid_float_tv(lw.lkv_mk_rope_a, 4ULL * half_r) ||
                !valid_float_tv(lw.lkv_mk_rope_b, 4ULL * half_r) ||
                !valid_float_tv(lw.lkv_mk_nope,   4ULL * nope_d * nope_d) ||
                !valid_float_tv(lw.lkv_mv,        4ULL * hd * hd)) {
                return PRT_ERR_CORRUPT_GGUF;
            }
        } else {
            if (!valid_float_tv(lw.lkv_mk_rope_a, nkv * half_r) ||
                !valid_float_tv(lw.lkv_mk_rope_b, nkv * half_r) ||
                !valid_float_tv(lw.lkv_mk_nope,   nkv * nope_d * nope_d) ||
                !valid_float_tv(lw.lkv_mv,        nkv * hd * hd)) {
                return PRT_ERR_CORRUPT_GGUF;
            }
        }

        if ((lw.lkv_mk_rope_a != nullptr) != (lw.lkv_mk_rope_b != nullptr)) {
            return PRT_ERR_CORRUPT_GGUF;
        }
        if (dyn_r > 0) {
            const uint64_t dq2_out = layer_xh ? (2ULL * nope_d) : nope_d;
            const uint64_t do1_in  = layer_xh ? (2ULL * hd)     : hd;
            if (!valid_float_tv(lw.lkv_dynq_w1, nh * nope_d * dyn_r) ||
                !valid_float_tv(lw.lkv_dynq_w3, nh * nope_d * dyn_r) ||
                !valid_float_tv(lw.lkv_dynq_w2, nh * dyn_r * dq2_out) ||
                !valid_float_tv(lw.lkv_dyno_w1, nh * do1_in * dyn_r) ||
                !valid_float_tv(lw.lkv_dyno_wq, nh * q_in_d * dyn_r) ||
                !valid_float_tv(lw.lkv_dyno_w2, nh * dyn_r * hd)) {
                return PRT_ERR_CORRUPT_GGUF;
            }
        }
    }

    return PRT_OK;
}


} // namespace pocketrt
