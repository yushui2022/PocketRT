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

    uint32_t vocab_size() const noexcept { return static_cast<uint32_t>(id_to_raw_.size()); }
    uint32_t bos_id() const noexcept { return bos_id_; }
    uint32_t eos_id() const noexcept { return eos_id_; }
    bool is_eos(uint32_t id) const noexcept;

    // Encode UTF-8 string into token IDs
    std::vector<uint32_t> encode(const std::string& text, bool add_bos = false) const;

    // Decoded UTF-8 piece for a single token ID (empty for control/EOS tokens)
    const std::string& decode_token(uint32_t id) const noexcept;
    std::string decode(const std::vector<uint32_t>& ids) const;

private:
    enum class Style {
        RAW_UTF8,
        SENTENCEPIECE,
        GPT2_BYTE_BPE
    };

    Style style_ = Style::RAW_UTF8;
    uint32_t bos_id_ = 1;
    uint32_t eos_id_ = 2;
    std::vector<uint32_t> extra_eos_ids_;

    std::vector<std::string> id_to_raw_;
    std::vector<std::string> id_to_decoded_;
    std::vector<bool> is_special_;
    std::unordered_map<std::string, uint32_t> decoded_to_id_;
    std::unordered_map<std::string, int32_t> merge_ranks_;
    size_t max_piece_bytes_ = 1;
};

} // namespace pocketrt
