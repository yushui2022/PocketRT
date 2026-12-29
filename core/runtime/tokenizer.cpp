#include "tokenizer.hpp"
#include <algorithm>
#include <cstdio>

namespace pocketrt {

namespace {

// Decode GPT-2 / Qwen2 byte-level BPE unicode mapping (Ġ -> ' ', Ċ -> '\n', etc.)
std::string decode_gpt2_piece(const std::string& raw) {
    // Build static reverse table on first call matching OpenAI bytes_to_unicode()
    static const auto rev_map = []() {
        std::unordered_map<uint32_t, uint8_t> m;
        std::vector<int> bs;
        for (int b = '!'; b <= '~'; ++b) bs.push_back(b);
        for (int b = 0xA1; b <= 0xAC; ++b) bs.push_back(b);
        for (int b = 0xAE; b <= 0xFF; ++b) bs.push_back(b);
        std::vector<int> cs = bs;
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
                bs.push_back(b);
                cs.push_back(256 + n);
                ++n;
            }
        }
        for (size_t i = 0; i < bs.size(); ++i) {
            m[static_cast<uint32_t>(cs[i])] = static_cast<uint8_t>(bs[i]);
        }
        return m;
    }();

    std::string out;
    out.reserve(raw.size());
    size_t i = 0;
    while (i < raw.size()) {
        uint8_t c = static_cast<uint8_t>(raw[i]);
        uint32_t cp = 0;
        size_t len = 1;
        if ((c & 0x80u) == 0) {
            cp = c;
            len = 1;
        } else if ((c & 0xE0u) == 0xC0u && i + 1 < raw.size()) {
            cp = ((c & 0x1Fu) << 6) | (static_cast<uint8_t>(raw[i + 1]) & 0x3Fu);
            len = 2;
        } else if ((c & 0xF0u) == 0xE0u && i + 2 < raw.size()) {
            cp = ((c & 0x0Fu) << 12) |
                 ((static_cast<uint8_t>(raw[i + 1]) & 0x3Fu) << 6) |
                 (static_cast<uint8_t>(raw[i + 2]) & 0x3Fu);
            len = 3;
        } else if ((c & 0xF8u) == 0xF0u && i + 3 < raw.size()) {
            cp = ((c & 0x07u) << 18) |
                 ((static_cast<uint8_t>(raw[i + 1]) & 0x3Fu) << 12) |
                 ((static_cast<uint8_t>(raw[i + 2]) & 0x3Fu) << 6) |
                 (static_cast<uint8_t>(raw[i + 3]) & 0x3Fu);
            len = 4;
        } else {
            out.push_back(static_cast<char>(c));
            ++i;
            continue;
        }
        auto it = rev_map.find(cp);
        if (it != rev_map.end()) {
            out.push_back(static_cast<char>(it->second));
        } else {
            out.append(raw, i, len);
        }
        i += len;
    }
    return out;
}

std::string decode_sp_piece(const std::string& raw) {
    // Handle <0xXX> byte fallback tokens
    if (raw.size() == 6 && raw[0] == '<' && raw[1] == '0' && raw[2] == 'x' && raw[5] == '>') {
        unsigned int byte_val = 0;
        if (std::sscanf(raw.c_str(), "<0x%02X>", &byte_val) == 1 ||
            std::sscanf(raw.c_str(), "<0x%02x>", &byte_val) == 1) {
            return std::string(1, static_cast<char>(byte_val & 0xFFu));
        }
    }
    // Replace UTF-8 '▁' (\xE2\x96\x81) with space
    std::string out;
    out.reserve(raw.size());
    for (size_t i = 0; i < raw.size();) {
        if (i + 2 < raw.size() &&
            static_cast<uint8_t>(raw[i]) == 0xE2 &&
            static_cast<uint8_t>(raw[i + 1]) == 0x96 &&
            static_cast<uint8_t>(raw[i + 2]) == 0x81) {
            out.push_back(' ');
            i += 3;
        } else {
            out.push_back(raw[i]);
            ++i;
        }
    }
    return out;
}

bool looks_like_control_token(const std::string& raw) {
    if (raw.size() >= 3 && raw.front() == '<' && raw.back() == '>') {
        if (raw.rfind("<0x", 0) == 0 && raw.size() == 6) return false;
        if (raw.find('|') != std::string::npos || raw == "<s>" || raw == "</s>" ||
            raw == "<unk>" || raw == "<pad>" || raw == "<bos>" || raw == "<eos>") {
            return true;
        }
    }
    return false;
}

} // namespace

bool Tokenizer::load_from_gguf(const GGUFModelFile& gguf) {
    const auto* tokens = gguf.get_string_array("tokenizer.ggml.tokens");
    if (!tokens || tokens->empty()) {
        init_fallback_ascii_vocab();
        return false;
    }

    const std::string model_kind = gguf.get_string("tokenizer.ggml.model", "gpt2");
    if (model_kind == "llama" || model_kind == "spm") {
        style_ = Style::SENTENCEPIECE;
    } else if (model_kind == "gpt2" || model_kind == "qwen2" || model_kind == "bpe") {
        style_ = Style::GPT2_BYTE_BPE;
    } else {
        style_ = Style::RAW_UTF8;
    }

    bos_id_ = static_cast<uint32_t>(gguf.get_u64("tokenizer.ggml.bos_token_id", 1));
    eos_id_ = static_cast<uint32_t>(gguf.get_u64("tokenizer.ggml.eos_token_id", 2));
    extra_eos_ids_.clear();

    id_to_raw_ = *tokens;
    id_to_decoded_.resize(id_to_raw_.size());
    is_special_.assign(id_to_raw_.size(), false);
    decoded_to_id_.clear();
    max_piece_bytes_ = 1;

    for (size_t i = 0; i < id_to_raw_.size(); ++i) {
        const std::string& raw = id_to_raw_[i];
        if (raw == "<|im_end|>" || raw == "<|endoftext|>" || raw == "<|eot_id|>" || raw == "</s>") {
            extra_eos_ids_.push_back(static_cast<uint32_t>(i));
            is_special_[i] = true;
            id_to_decoded_[i].clear();
            decoded_to_id_[raw] = static_cast<uint32_t>(i);
            max_piece_bytes_ = std::max(max_piece_bytes_, raw.size());
            continue;
        }
        if (looks_like_control_token(raw) || i == bos_id_ || i == eos_id_) {
            is_special_[i] = true;
            id_to_decoded_[i].clear();
            decoded_to_id_[raw] = static_cast<uint32_t>(i);
            max_piece_bytes_ = std::max(max_piece_bytes_, raw.size());
            continue;
        }

        std::string dec;
        if (style_ == Style::GPT2_BYTE_BPE) dec = decode_gpt2_piece(raw);
        else if (style_ == Style::SENTENCEPIECE) dec = decode_sp_piece(raw);
        else dec = raw;

        id_to_decoded_[i] = dec;
        if (!dec.empty()) {
            // Keep lowest ID for duplicate pieces unless shorter raw
            if (decoded_to_id_.find(dec) == decoded_to_id_.end()) {
                decoded_to_id_[dec] = static_cast<uint32_t>(i);
            }
            max_piece_bytes_ = std::max(max_piece_bytes_, dec.size());
        }
    }

    merge_ranks_.clear();
    if (const auto* merges = gguf.get_string_array("tokenizer.ggml.merges")) {
        for (size_t r = 0; r < merges->size(); ++r) {
            merge_ranks_.emplace((*merges)[r], static_cast<int32_t>(r));
        }
    }
    return true;
}

void Tokenizer::init_fallback_ascii_vocab() {
    style_ = Style::RAW_UTF8;
    bos_id_ = 1;
    eos_id_ = 2;
    extra_eos_ids_.clear();
    id_to_raw_.clear();
    id_to_decoded_.clear();
    is_special_.clear();
    decoded_to_id_.clear();

    // 0: <pad>, 1: <bos>, 2: <eos>, 3..258: single bytes 0..255, 259+: common JSON & word tokens
    const char* specials[3] = {"<pad>", "<bos>", "<eos>"};
    for (int i = 0; i < 3; ++i) {
        id_to_raw_.push_back(specials[i]);
        id_to_decoded_.emplace_back("");
        is_special_.push_back(true);
    }
    for (int b = 0; b < 256; ++b) {
        std::string s(1, static_cast<char>(b));
        id_to_raw_.push_back(s);
        id_to_decoded_.push_back(s);
        is_special_.push_back(false);
        decoded_to_id_[s] = static_cast<uint32_t>(3 + b);
    }
    const char* common_pieces[] = {
        "{\"", "\":\"", "\",\"", "\":", "\"}", "true", "false", "null",
        "merchant", "amount", "total", "currency", "CNY", "USD", "date",
        "items", "tool", "arguments", "2026-", "12-", ".50", ".00", "100"
    };
    for (const char* p : common_pieces) {
        std::string s(p);
        uint32_t id = static_cast<uint32_t>(id_to_raw_.size());
        id_to_raw_.push_back(s);
        id_to_decoded_.push_back(s);
        is_special_.push_back(false);
        decoded_to_id_[s] = id;
        max_piece_bytes_ = std::max(max_piece_bytes_, s.size());
    }
}

bool Tokenizer::is_eos(uint32_t id) const noexcept {
    if (id == eos_id_) return true;
    for (uint32_t e : extra_eos_ids_) {
        if (id == e) return true;
    }
    return false;
}

std::vector<uint32_t> Tokenizer::encode(const std::string& text, bool add_bos) const {
    std::vector<uint32_t> out;
    if (add_bos) out.push_back(bos_id_);
    if (text.empty()) return out;

    // Greedy longest-match over decoded_to_id_ with single-byte guaranteed fallback
    size_t pos = 0;
    while (pos < text.size()) {
        const size_t max_len = std::min(max_piece_bytes_, text.size() - pos);
        bool matched = false;
        for (size_t len = max_len; len >= 1; --len) {
            auto it = decoded_to_id_.find(text.substr(pos, len));
            if (it != decoded_to_id_.end()) {
                out.push_back(it->second);
                pos += len;
                matched = true;
                break;
            }
            if (len == 1) break;
        }
        if (!matched) {
            // Fallback: hex byte token <0xXX> if present
            char hex_tok[8];
            std::snprintf(hex_tok, sizeof(hex_tok), "<0x%02X>", static_cast<uint8_t>(text[pos]));
            auto it = decoded_to_id_.find(hex_tok);
            if (it != decoded_to_id_.end()) out.push_back(it->second);
            ++pos;
        }
    }
    return out;
}

const std::string& Tokenizer::decode_token(uint32_t id) const noexcept {
    static const std::string kEmpty;
    if (id >= id_to_decoded_.size() || is_special_[id]) return kEmpty;
    return id_to_decoded_[id];
}

std::string Tokenizer::decode(const std::vector<uint32_t>& ids) const {
    std::string out;
    for (uint32_t id : ids) {
        out += decode_token(id);
    }
    return out;
}

} // namespace pocketrt
