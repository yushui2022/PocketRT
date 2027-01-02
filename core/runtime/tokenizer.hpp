#pragma once

#include "gguf_loader.hpp"
#include <cstdint>
#include <string>
#include <vector>
#include <unordered_map>

namespace pocketrt {

class Tokenizer {
public:
    bool load_from_gguf(const GGUFModelFile& gguf);
    void init_fallback_ascii_vocab();

    uint32_t vocab_size() const noexcept { return static_cast<uint32_t>(id_to_decoded_.size()); }
    uint32_t bos_id() const noexcept { return bos_id_; }
    uint32_t eos_id() const noexcept { return eos_id_; }
    bool should_add_bos() const noexcept { return should_add_bos_; }
    bool is_eos(uint32_t id) const noexcept;
    bool has_think_token() const noexcept { return has_think_token_; }
    bool has_special_token(const char* literal) const noexcept;
    const std::string& raw_chat_template() const noexcept { return raw_chat_template_; }
    const std::string& bos_token_raw() const noexcept { return bos_token_raw_; }

    // Encode UTF-8 string into token IDs
    std::vector<uint32_t> encode(const std::string& text, bool add_bos = false) const;

    // Decoded UTF-8 piece for a single token ID (empty for control/EOS tokens)
    const std::string& decode_token(uint32_t id) const noexcept;
    std::string decode(const std::vector<uint32_t>& ids) const;

private:
    enum class Style {
        RAW_UTF8,
        SENTENCEPIECE,
        GPT2_BYTE_BPE,
        GEMMA4_SP_BPE
    };

    void encode_bpe_segment(const std::string& seg, std::vector<uint32_t>& out) const;
    void encode_greedy_segment(const std::string& seg, std::vector<uint32_t>& out) const;

    Style style_ = Style::RAW_UTF8;
    uint32_t bos_id_ = 1;
    uint32_t eos_id_ = 2;
    bool should_add_bos_ = true;
    bool has_think_token_ = false;
    bool ignore_merges_ = false; // Qwen4 exact-piece short-circuit before BPE merges
    uint32_t max_digit_group_ = 1; // Qwen2 pre-tokenizer: \p{N}; Llama-3 / llama-bpe: \p{N}{1,3}
    std::string raw_chat_template_;
    std::string bos_token_raw_;
    std::vector<uint32_t> extra_eos_ids_;

    std::vector<std::string> id_to_decoded_;
    std::vector<bool> is_special_;
    std::vector<std::pair<std::string, uint32_t>> special_tokens_; // sorted by descending length
    uint32_t byte_to_id_[256] = {};
    bool has_byte_to_id_[256] = {};
    std::unordered_map<std::string, uint32_t> decoded_to_id_;
    // Compact packed (left_id << 32 | right_id) -> (rank, merged_id) for true GPT-2/Qwen BPE merges
    std::unordered_map<uint64_t, uint64_t> bpe_merges_;
    size_t max_piece_bytes_ = 1;
};

} // namespace pocketrt
