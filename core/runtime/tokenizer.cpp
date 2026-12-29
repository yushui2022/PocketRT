#include "tokenizer.hpp"
#include <algorithm>
#include <cstdio>
#include <cstring>

namespace pocketrt {

namespace {

// Decode GPT-2 / Qwen2 byte-level BPE unicode mapping (Ġ -> ' ', Ċ -> '\n', etc.)
std::string decode_gpt2_piece(const std::string& raw) {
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
    if (raw.size() == 6 && raw[0] == '<' && raw[1] == '0' && raw[2] == 'x' && raw[5] == '>') {
        unsigned int byte_val = 0;
        if (std::sscanf(raw.c_str(), "<0x%02X>", &byte_val) == 1 ||
            std::sscanf(raw.c_str(), "<0x%02x>", &byte_val) == 1) {
            return std::string(1, static_cast<char>(byte_val & 0xFFu));
        }
    }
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

inline bool is_ascii_letter(uint8_t c) noexcept {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}
inline bool is_ascii_digit(uint8_t c) noexcept {
    return (c >= '0' && c <= '9');
}
inline bool is_ascii_space(uint8_t c) noexcept {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

// Qwen2 / GPT-4 style zero-regex pre-tokenizer splitting chunks cleanly before BPE merges
std::vector<std::string> pretokenize_qwen2(const std::string& text) {
    std::vector<std::string> chunks;
    const size_t n = text.size();
    size_t i = 0;
    while (i < n) {
        const uint8_t c = static_cast<uint8_t>(text[i]);

        // 1. Newlines (with optional leading spaces)
        if (c == '\r' || c == '\n') {
            size_t j = i;
            while (j < n && (text[j] == '\r' || text[j] == '\n')) ++j;
            chunks.push_back(text.substr(i, j - i));
            i = j;
            continue;
        }

        // 2. Single ASCII digit (Qwen2 splits digits individually: [0-9])
        if (is_ascii_digit(c)) {
            chunks.push_back(text.substr(i, 1));
            ++i;
            continue;
        }

        // 3. Optional single leading space + ASCII letters OR non-ASCII UTF-8 (Chinese/CJK runs)
        if (c == ' ' && i + 1 < n) {
            const uint8_t nx = static_cast<uint8_t>(text[i + 1]);
            if (is_ascii_letter(nx)) {
                size_t j = i + 1;
                while (j < n && is_ascii_letter(static_cast<uint8_t>(text[j]))) ++j;
                chunks.push_back(text.substr(i, j - i));
                i = j;
                continue;
            }
            if (nx >= 0x80u) {
                size_t j = i + 1;
                while (j < n && static_cast<uint8_t>(text[j]) >= 0x80u) ++j;
                chunks.push_back(text.substr(i, j - i));
                i = j;
                continue;
            }
            if (!is_ascii_space(nx) && !is_ascii_digit(nx)) {
                size_t j = i + 1;
                while (j < n) {
                    const uint8_t u = static_cast<uint8_t>(text[j]);
                    if (is_ascii_space(u) || is_ascii_letter(u) || is_ascii_digit(u) || u >= 0x80u) break;
                    ++j;
                }
                chunks.push_back(text.substr(i, j - i));
                i = j;
                continue;
            }
        }

        // 4. ASCII word
        if (is_ascii_letter(c)) {
            size_t j = i + 1;
            while (j < n && is_ascii_letter(static_cast<uint8_t>(text[j]))) ++j;
            chunks.push_back(text.substr(i, j - i));
            i = j;
            continue;
        }

        // 5. Multibyte UTF-8 run (Chinese, Japanese, Korean, emoji, etc.)
        if (c >= 0x80u) {
            size_t j = i + 1;
            while (j < n && static_cast<uint8_t>(text[j]) >= 0x80u) ++j;
            chunks.push_back(text.substr(i, j - i));
            i = j;
            continue;
        }

        // 6. Whitespace run (leave last space attached to next word if followed by non-space)
        if (c == ' ' || c == '\t') {
            size_t j = i;
            while (j < n && (text[j] == ' ' || text[j] == '\t')) ++j;
            if (j - i > 1 && j < n && text[j] != '\r' && text[j] != '\n' && text[j - 1] == ' ') {
                --j;
            }
            chunks.push_back(text.substr(i, j - i));
            i = j;
            continue;
        }

        // 7. Punctuation / symbols run (e.g., `{"`, `":`, `,"`)
        size_t j = i + 1;
        while (j < n) {
            const uint8_t u = static_cast<uint8_t>(text[j]);
            if (is_ascii_space(u) || is_ascii_letter(u) || is_ascii_digit(u) || u >= 0x80u) break;
            ++j;
        }
        chunks.push_back(text.substr(i, j - i));
        i = j;
    }
    return chunks;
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
    should_add_bos_ = gguf.get_bool("tokenizer.ggml.add_bos_token", style_ == Style::SENTENCEPIECE);
    extra_eos_ids_.clear();
    special_tokens_.clear();
    std::memset(has_byte_to_id_, 0, sizeof(has_byte_to_id_));

    const size_t n_vocab = tokens->size();
    id_to_decoded_.clear();
    id_to_decoded_.resize(n_vocab);
    is_special_.assign(n_vocab, false);
    decoded_to_id_.clear();
    bpe_merges_.clear();
    max_piece_bytes_ = 1;

    // Temporary map raw BPE token -> id (only kept during merge table compilation, then freed!)
    std::unordered_map<std::string, uint32_t> raw_to_id;
    if (style_ == Style::GPT2_BYTE_BPE) {
        raw_to_id.reserve(n_vocab);
    }

    for (size_t i = 0; i < n_vocab; ++i) {
        const std::string& raw = (*tokens)[i];
        const uint32_t id = static_cast<uint32_t>(i);
        if (style_ == Style::GPT2_BYTE_BPE) {
            raw_to_id.emplace(raw, id);
        }

        if (raw == "<|im_end|>" || raw == "<|endoftext|>" || raw == "<|eot_id|>" || raw == "</s>") {
            extra_eos_ids_.push_back(id);
            is_special_[i] = true;
            special_tokens_.emplace_back(raw, id);
            continue;
        }
        if (looks_like_control_token(raw) || i == bos_id_ || i == eos_id_) {
            is_special_[i] = true;
            if (!raw.empty()) special_tokens_.emplace_back(raw, id);
            continue;
        }

        std::string dec;
        if (style_ == Style::GPT2_BYTE_BPE) dec = decode_gpt2_piece(raw);
        else if (style_ == Style::SENTENCEPIECE) dec = decode_sp_piece(raw);
        else dec = raw;

        if (dec.size() == 1) {
            const uint8_t b = static_cast<uint8_t>(dec[0]);
            if (!has_byte_to_id_[b]) {
                byte_to_id_[b] = id;
                has_byte_to_id_[b] = true;
            }
        }

        if (!dec.empty()) {
            if (decoded_to_id_.find(dec) == decoded_to_id_.end()) {
                decoded_to_id_.emplace(dec, id);
            }
            max_piece_bytes_ = std::max(max_piece_bytes_, dec.size());
        }
        id_to_decoded_[i] = std::move(dec);
    }

    // Sort special tokens by descending length for unambiguous verbatim matching
    std::sort(special_tokens_.begin(), special_tokens_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

    // Compile compact uint64_t BPE merge lookup: (left_id << 32 | right_id) -> (rank << 32 | merged_id)
    if (style_ == Style::GPT2_BYTE_BPE) {
        if (const auto* merges = gguf.get_string_array("tokenizer.ggml.merges")) {
            bpe_merges_.reserve(merges->size());
            for (size_t r = 0; r < merges->size(); ++r) {
                const std::string& m = (*merges)[r];
                const size_t sp = m.find(' ');
                if (sp == std::string::npos || sp == 0 || sp + 1 >= m.size()) continue;
                auto it_a = raw_to_id.find(m.substr(0, sp));
                auto it_b = raw_to_id.find(m.substr(sp + 1));
                if (it_a == raw_to_id.end() || it_b == raw_to_id.end()) continue;
                std::string merged = m.substr(0, sp) + m.substr(sp + 1);
                auto it_ab = raw_to_id.find(merged);
                if (it_ab == raw_to_id.end()) continue;
                const uint64_t key = (static_cast<uint64_t>(it_a->second) << 32) | it_b->second;
                const uint64_t val = (static_cast<uint64_t>(r) << 32) | it_ab->second;
                bpe_merges_.emplace(key, val);
            }
        }
    }

    // When true BPE merges are available, drop the redundant 151k-entry string hash map to save ~18 MB Dirty RAM!
    if (!bpe_merges_.empty()) {
        std::unordered_map<std::string, uint32_t>().swap(decoded_to_id_);
    }
    return true;
}

void Tokenizer::init_fallback_ascii_vocab() {
    style_ = Style::RAW_UTF8;
    bos_id_ = 1;
    eos_id_ = 2;
    should_add_bos_ = true;
    extra_eos_ids_.clear();
    special_tokens_.clear();
    id_to_decoded_.clear();
    is_special_.clear();
    decoded_to_id_.clear();
    bpe_merges_.clear();
    std::memset(has_byte_to_id_, 0, sizeof(has_byte_to_id_));

    const char* specials[3] = {"<pad>", "<bos>", "<eos>"};
    for (int i = 0; i < 3; ++i) {
        id_to_decoded_.emplace_back("");
        is_special_.push_back(true);
        special_tokens_.emplace_back(specials[i], static_cast<uint32_t>(i));
    }
    for (int b = 0; b < 256; ++b) {
        std::string s(1, static_cast<char>(b));
        uint32_t id = static_cast<uint32_t>(3 + b);
        id_to_decoded_.push_back(s);
        is_special_.push_back(false);
        decoded_to_id_[s] = id;
        byte_to_id_[b] = id;
        has_byte_to_id_[b] = true;
    }
    const char* common_pieces[] = {
        "{\"", "\":\"", "\",\"", "\":", "\"}", "true", "false", "null",
        "merchant", "amount", "total", "currency", "CNY", "USD", "date",
        "items", "tool", "arguments", "2026-", "12-", ".50", ".00", "100"
    };
    for (const char* p : common_pieces) {
        std::string s(p);
        uint32_t id = static_cast<uint32_t>(id_to_decoded_.size());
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

void Tokenizer::encode_bpe_segment(const std::string& seg, std::vector<uint32_t>& out) const {
    auto chunks = pretokenize_qwen2(seg);
    std::vector<uint32_t> syms;
    for (const auto& chunk : chunks) {
        syms.clear();
        syms.reserve(chunk.size());
        for (unsigned char ch : chunk) {
            if (has_byte_to_id_[ch]) {
                syms.push_back(byte_to_id_[ch]);
            }
        }
        // Standard iterative lowest-rank BPE pair merging
        while (syms.size() >= 2) {
            uint32_t best_rank = 0xFFFFFFFFu;
            uint32_t best_merged = 0;
            size_t best_pos = syms.size();
            for (size_t i = 0; i + 1 < syms.size(); ++i) {
                const uint64_t key = (static_cast<uint64_t>(syms[i]) << 32) | syms[i + 1];
                auto it = bpe_merges_.find(key);
                if (it != bpe_merges_.end()) {
                    const uint32_t rank = static_cast<uint32_t>(it->second >> 32);
                    if (rank < best_rank) {
                        best_rank = rank;
                        best_merged = static_cast<uint32_t>(it->second & 0xFFFFFFFFu);
                        best_pos = i;
                    }
                }
            }
            if (best_pos == syms.size()) break;
            syms[best_pos] = best_merged;
            syms.erase(syms.begin() + static_cast<ptrdiff_t>(best_pos + 1));
        }
        out.insert(out.end(), syms.begin(), syms.end());
    }
}

void Tokenizer::encode_greedy_segment(const std::string& seg, std::vector<uint32_t>& out) const {
    size_t pos = 0;
    while (pos < seg.size()) {
        const size_t max_len = std::min(max_piece_bytes_, seg.size() - pos);
        bool matched = false;
        for (size_t len = max_len; len >= 1; --len) {
            auto it = decoded_to_id_.find(seg.substr(pos, len));
            if (it != decoded_to_id_.end()) {
                out.push_back(it->second);
                pos += len;
                matched = true;
                break;
            }
            if (len == 1) break;
        }
        if (!matched) {
            const uint8_t b = static_cast<uint8_t>(seg[pos]);
            if (has_byte_to_id_[b]) {
                out.push_back(byte_to_id_[b]);
            }
            ++pos;
        }
    }
}

std::vector<uint32_t> Tokenizer::encode(const std::string& text, bool add_bos) const {
    std::vector<uint32_t> out;
    if (add_bos) out.push_back(bos_id_);
    if (text.empty()) return out;

    // Split on special tokens verbatim first (e.g. <|im_start|>, <|im_end|>)
    size_t pos = 0;
    size_t plain_start = 0;
    auto flush_plain = [&](size_t end_pos) {
        if (end_pos <= plain_start) return;
        std::string seg = text.substr(plain_start, end_pos - plain_start);
        if (!bpe_merges_.empty()) encode_bpe_segment(seg, out);
        else encode_greedy_segment(seg, out);
    };

    while (pos < text.size()) {
        bool hit_special = false;
        if (text[pos] == '<') {
            for (const auto& sp : special_tokens_) {
                if (pos + sp.first.size() <= text.size() &&
                    text.compare(pos, sp.first.size(), sp.first) == 0) {
                    flush_plain(pos);
                    out.push_back(sp.second);
                    pos += sp.first.size();
                    plain_start = pos;
                    hit_special = true;
                    break;
                }
            }
        }
        if (!hit_special) ++pos;
    }
    flush_plain(text.size());
    return out;
}

const std::string& Tokenizer::decode_token(uint32_t id) const noexcept {
    static const std::string kEmpty;
    if (id >= id_to_decoded_.size()) return kEmpty;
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
