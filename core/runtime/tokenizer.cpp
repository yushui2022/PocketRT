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
        if (raw.find('|') != std::string::npos ||
            raw.find("\xEF\xBD\x9C") != std::string::npos || // DeepSeek fullwidth '｜'
            raw == "<s>" || raw == "</s>" ||
            raw == "<unk>" || raw == "<pad>" || raw == "<bos>" || raw == "<eos>" ||
            raw == "<start_of_turn>" || raw == "<end_of_turn>" ||
            raw == "<end_of_utterance>") {
            return true;
        }
    }
    return false;
}

struct CodePoint {
    uint32_t cp;
    uint32_t len;
};

inline CodePoint decode_utf8_at(const std::string& s, size_t i) noexcept {
    const uint8_t c = static_cast<uint8_t>(s[i]);
    if (c < 0x80u) return {c, 1};
    if ((c & 0xE0u) == 0xC0u && i + 1 < s.size()) {
        return {((c & 0x1Fu) << 6) | (static_cast<uint8_t>(s[i + 1]) & 0x3Fu), 2};
    }
    if ((c & 0xF0u) == 0xE0u && i + 2 < s.size()) {
        return {((c & 0x0Fu) << 12) | ((static_cast<uint8_t>(s[i + 1]) & 0x3Fu) << 6) |
                (static_cast<uint8_t>(s[i + 2]) & 0x3Fu), 3};
    }
    if ((c & 0xF8u) == 0xF0u && i + 3 < s.size()) {
        return {((c & 0x07u) << 18) | ((static_cast<uint8_t>(s[i + 1]) & 0x3Fu) << 12) |
                ((static_cast<uint8_t>(s[i + 2]) & 0x3Fu) << 6) | (static_cast<uint8_t>(s[i + 3]) & 0x3Fu), 4};
    }
    return {c, 1};
}

// Unicode approximations of PCRE \s, \p{N}, \p{L} sufficient for Qwen2 / Llama-3 BPE pre-tokenization
inline bool cp_is_space(uint32_t cp) noexcept {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == 0x0B || cp == 0x0C ||
           cp == 0x85 || cp == 0xA0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) ||
           cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000;
}
inline bool cp_is_digit(uint32_t cp) noexcept {
    return (cp >= '0' && cp <= '9') || (cp >= 0xFF10 && cp <= 0xFF19) ||
           (cp >= 0x0660 && cp <= 0x0669) || (cp >= 0x2460 && cp <= 0x249B) ||
           cp == 0x00B2 || cp == 0x00B3 || cp == 0x00B9 || (cp >= 0x00BC && cp <= 0x00BE);
}
inline bool cp_is_letter(uint32_t cp) noexcept {
    if (cp < 0x80) return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z');
    if (cp_is_space(cp) || cp_is_digit(cp)) return false;
    if (cp < 0xC0) return cp == 0xAA || cp == 0xB5 || cp == 0xBA;
    if (cp == 0xD7 || cp == 0xF7) return false;
    if (cp >= 0x2000 && cp <= 0x2BFF) return false;   // general punctuation, symbols, arrows, math, box drawing
    if (cp >= 0x3000 && cp <= 0x3004) return false;   // CJK symbols & punctuation 、。〃〄
    if (cp >= 0x3008 && cp <= 0x3020) return false;   // CJK brackets 「」『』【】〒〓
    if (cp == 0x3030 || cp == 0x303D || cp == 0x30FB) return false;
    if (cp >= 0xFE10 && cp <= 0xFE6F) return false;   // vertical / small form punctuation
    if (cp >= 0xFF01 && cp <= 0xFF0F) return false;   // fullwidth ！＂＃％＆（），－．／
    if (cp >= 0xFF1A && cp <= 0xFF20) return false;   // fullwidth ：；＜＝＞？＠
    if (cp >= 0xFF3B && cp <= 0xFF40) return false;
    if (cp >= 0xFF5B && cp <= 0xFF65) return false;
    if (cp >= 0x1F000 && cp <= 0x1FAFF) return false; // emoji & pictographs
    if (cp >= 0xE000 && cp <= 0xF8FF) return false;   // private use
    return true;                                       // Latin-ext, Greek, Cyrillic, CJK ideographs, Kana, Hangul...
}
inline bool cp_is_newline(uint32_t cp) noexcept { return cp == '\n' || cp == '\r'; }

// Regex-faithful (no std::regex) implementation of the Qwen2 / Llama-3 BPE pre-tokenizer:
//   (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?\p{L}+ | \p{N}{1,G} | ?[^\s\p{L}\p{N}]+[\r\n]* |
//   \s*[\r\n]+ | \s+(?!\S) | \s+
std::vector<std::string> pretokenize_bpe(const std::string& text, uint32_t max_digit_group) {
    std::vector<CodePoint> cps;
    std::vector<size_t> offs;
    cps.reserve(text.size());
    offs.reserve(text.size() + 1);
    for (size_t i = 0; i < text.size();) {
        CodePoint c = decode_utf8_at(text, i);
        cps.push_back(c);
        offs.push_back(i);
        i += c.len;
    }
    offs.push_back(text.size());
    const size_t n = cps.size();
    auto cp_at = [&](size_t k) -> uint32_t { return k < n ? cps[k].cp : 0xFFFFFFFFu; };
    auto lower = [](uint32_t c) -> uint32_t { return (c >= 'A' && c <= 'Z') ? c + 32 : c; };
    auto is_other = [&](uint32_t c) { return c != 0xFFFFFFFFu && !cp_is_space(c) && !cp_is_letter(c) && !cp_is_digit(c); };

    std::vector<std::string> chunks;
    size_t i = 0;
    auto emit = [&](size_t a, size_t b) { chunks.push_back(text.substr(offs[a], offs[b] - offs[a])); };

    while (i < n) {
        const uint32_t c = cps[i].cp;

        // 1. English contractions
        if (c == '\'' && i + 1 < n) {
            const uint32_t c1 = lower(cp_at(i + 1));
            const uint32_t c2 = lower(cp_at(i + 2));
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') { emit(i, i + 2); i += 2; continue; }
            if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                emit(i, i + 3); i += 3; continue;
            }
        }

        // 2. [^\r\n\p{L}\p{N}]?\p{L}+
        {
            size_t j = i;
            if (!cp_is_newline(c) && !cp_is_letter(c) && !cp_is_digit(c) && cp_is_letter(cp_at(i + 1))) j = i + 1;
            if (cp_is_letter(cp_at(j))) {
                size_t k = j;
                while (k < n && cp_is_letter(cps[k].cp)) ++k;
                emit(i, k); i = k; continue;
            }
        }

        // 3. \p{N}{1,G}
        if (cp_is_digit(c)) {
            size_t k = i;
            while (k < n && k - i < max_digit_group && cp_is_digit(cps[k].cp)) ++k;
            emit(i, k); i = k; continue;
        }

        // 4. " ?[^\s\p{L}\p{N}]+[\r\n]*"
        {
            size_t j = i;
            if (c == ' ' && is_other(cp_at(i + 1))) j = i + 1;
            if (is_other(cp_at(j))) {
                size_t k = j;
                while (k < n && is_other(cps[k].cp)) ++k;
                while (k < n && cp_is_newline(cps[k].cp)) ++k;
                emit(i, k); i = k; continue;
            }
        }

        // 5-7. Whitespace runs
        size_t k = i;
        while (k < n && cp_is_space(cps[k].cp)) ++k;
        if (k > i) {
            // 5. \s*[\r\n]+ : end right after the last newline inside the whitespace run
            size_t last_nl = n;
            for (size_t t = i; t < k; ++t) if (cp_is_newline(cps[t].cp)) last_nl = t;
            if (last_nl != n) { emit(i, last_nl + 1); i = last_nl + 1; continue; }
            // 6. \s+(?!\S) : leave the final space to prefix the following word
            if (k == n) { emit(i, k); i = k; continue; }
            if (k - i >= 2) { emit(i, k - 1); i = k - 1; continue; }
            // 7. \s+
            emit(i, k); i = k; continue;
        }

        // Fallback: single code point
        emit(i, i + 1);
        ++i;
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
    } else if (model_kind == "gemma4") {
        style_ = Style::GEMMA4_SP_BPE;
    } else if (model_kind == "gpt2" || model_kind == "qwen2" || model_kind == "bpe") {
        style_ = Style::GPT2_BYTE_BPE;
    } else {
        style_ = Style::RAW_UTF8;
    }

    const bool has_bos = gguf.has_meta("tokenizer.ggml.bos_token_id");
    const bool has_eos = gguf.has_meta("tokenizer.ggml.eos_token_id");
    bos_id_ = has_bos
        ? static_cast<uint32_t>(gguf.get_u64("tokenizer.ggml.bos_token_id", UINT32_MAX))
        : (style_ == Style::SENTENCEPIECE ? 1u : UINT32_MAX);
    eos_id_ = has_eos
        ? static_cast<uint32_t>(gguf.get_u64("tokenizer.ggml.eos_token_id", UINT32_MAX))
        : (style_ == Style::SENTENCEPIECE ? 2u : UINT32_MAX);
    should_add_bos_ = gguf.get_bool("tokenizer.ggml.add_bos_token",
                                    style_ == Style::SENTENCEPIECE && bos_id_ != UINT32_MAX);
    raw_chat_template_ = gguf.get_string("tokenizer.chat_template", "");
    bos_token_raw_ = (bos_id_ < tokens->size()) ? (*tokens)[bos_id_] : std::string();
    has_think_token_ = false;
    {
        const std::string pre = gguf.get_string("tokenizer.ggml.pre", "");
        // Qwen2/Qwen3.5/Qwen4-family splits every digit; Llama-3 / llama-bpe / MiniCPM5 groups up to 3 digits
        max_digit_group_ = (pre.rfind("qwen", 0) == 0 || pre == "deepseek-llm") ? 1u : 3u;
        ignore_merges_   = (pre == "qwen4");
    }
    // GGUF llama_token_type: 1=NORMAL 2=UNKNOWN 3=CONTROL 4=USER_DEFINED 5=UNUSED 6=BYTE
    const auto* token_types = gguf.get_int_array("tokenizer.ggml.token_type");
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
    const bool has_merges_style = (style_ == Style::GPT2_BYTE_BPE || style_ == Style::GEMMA4_SP_BPE);
    std::unordered_map<std::string, uint32_t> raw_to_id;
    if (has_merges_style) {
        raw_to_id.reserve(n_vocab);
    }

    for (size_t i = 0; i < n_vocab; ++i) {
        const std::string& raw = (*tokens)[i];
        const uint32_t id = static_cast<uint32_t>(i);
        if (has_merges_style) {
            raw_to_id.emplace(raw, id);
        }

        if (raw == "<think>") has_think_token_ = true;

        if (raw == "<|im_end|>" || raw == "<|endoftext|>" || raw == "<|eot_id|>" || raw == "</s>" ||
            raw == "<end_of_turn>" || raw == "<turn|>" || raw == "<|end|>" || raw == "<end_of_utterance>" ||
            raw == "<\xEF\xBD\x9C" "end\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>") {
            extra_eos_ids_.push_back(id);
            is_special_[i] = true;
            special_tokens_.emplace_back(raw, id);
            continue;
        }
        const int64_t ttype = (token_types && i < token_types->size()) ? (*token_types)[i] : 1;
        if (raw == "<think>" || raw == "</think>" || raw == "<tool_call>" || raw == "</tool_call>") {
            special_tokens_.emplace_back(raw, id);
            id_to_decoded_[i] = raw;
            continue;
        }
        if (ttype == 3 || looks_like_control_token(raw) ||
            (bos_id_ != UINT32_MAX && i == bos_id_) ||
            (eos_id_ != UINT32_MAX && i == eos_id_)) {
            is_special_[i] = true;
            if (!raw.empty()) special_tokens_.emplace_back(raw, id);
            continue;
        }
        if (ttype == 4 && !raw.empty()) {
            // User-defined added tokens (e.g. <think>, </think>, <tool_call>) are matched verbatim on encode
            // and decode to their literal text. Non-'<' USER_DEFINED tokens (e.g. Gemma-3 '\n', '\n\n') must
            // fall through to decoded_to_id_ / byte_to_id_ because encode() only scans special_tokens_ at '<'.
            if (raw.front() == '<') {
                special_tokens_.emplace_back(raw, id);
                id_to_decoded_[i] = raw;
                continue;
            }
        }

        std::string dec;
        if (style_ == Style::GPT2_BYTE_BPE) dec = decode_gpt2_piece(raw);
        else if (style_ == Style::SENTENCEPIECE || style_ == Style::GEMMA4_SP_BPE) dec = decode_sp_piece(raw);
        else dec = raw;

        if (dec.size() == 1) {
            const uint8_t b = static_cast<uint8_t>(dec[0]);
            if (!has_byte_to_id_[b]) {
                byte_to_id_[b] = id;
                has_byte_to_id_[b] = true;
            }
        }

        if (!dec.empty()) {
            // Never let SentencePiece BYTE fallback tokens (ttype == 6, e.g. <0x31> for '1')
            // shadow real trained NORMAL tokens (ttype == 1, e.g. id=236770 '1' in Gemma-3)!
            if (ttype != 6) {
                auto it = decoded_to_id_.find(dec);
                if (it == decoded_to_id_.end()) {
                    decoded_to_id_.emplace(dec, id);
                }
            } else if (style_ != Style::SENTENCEPIECE && style_ != Style::GEMMA4_SP_BPE &&
                       decoded_to_id_.find(dec) == decoded_to_id_.end()) {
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
    if (has_merges_style) {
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

    // When true GPT-2 BPE merges are available (and ignore_merges is false), drop the redundant 151k-entry
    // string hash map to save ~18 MB Dirty RAM on 4GB devices!
    if (!bpe_merges_.empty() && !ignore_merges_ && style_ == Style::GPT2_BYTE_BPE) {
        std::unordered_map<std::string, uint32_t>().swap(decoded_to_id_);
    }
    return true;
}

void Tokenizer::init_fallback_ascii_vocab() {
    style_ = Style::RAW_UTF8;
    bos_id_ = 1;
    eos_id_ = 2;
    should_add_bos_ = true;
    has_think_token_ = false;
    raw_chat_template_.clear();
    bos_token_raw_ = "<bos>";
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

bool Tokenizer::has_special_token(const char* literal) const noexcept {
    if (!literal || literal[0] == '\0') return false;
    const size_t n = std::strlen(literal);
    for (const auto& sp : special_tokens_) {
        if (sp.first.size() == n && std::memcmp(sp.first.data(), literal, n) == 0) {
            return true;
        }
    }
    return false;
}

void Tokenizer::encode_bpe_segment(const std::string& seg, std::vector<uint32_t>& out) const {
    if (style_ == Style::GEMMA4_SP_BPE) {
        std::vector<uint32_t> syms;
        for (size_t c0 = 0; c0 < seg.size();) {
            size_t c1 = c0;
            if (seg[c1] == ' ') ++c1;
            while (c1 < seg.size() && seg[c1] != ' ' && seg[c1] != '\n') ++c1;
            if (c1 == c0 && seg[c1] == '\n') {
                while (c1 < seg.size() && seg[c1] == '\n') ++c1;
            }
            syms.clear();
            for (size_t i = c0; i < c1;) {
                const CodePoint cp = decode_utf8_at(seg, i);
                auto it = decoded_to_id_.find(seg.substr(i, cp.len));
                if (it != decoded_to_id_.end()) {
                    syms.push_back(it->second);
                } else {
                    for (uint32_t k = 0; k < cp.len; ++k) {
                        const uint8_t b = static_cast<uint8_t>(seg[i + k]);
                        if (has_byte_to_id_[b]) syms.push_back(byte_to_id_[b]);
                    }
                }
                i += cp.len;
            }
            while (syms.size() >= 2) {
                uint32_t best_rank = 0xFFFFFFFFu, best_merged = 0;
                size_t best_pos = syms.size();
                for (size_t i = 0; i + 1 < syms.size(); ++i) {
                    auto it = bpe_merges_.find((static_cast<uint64_t>(syms[i]) << 32) | syms[i + 1]);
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
            c0 = c1;
        }
        return;
    }
    auto chunks = pretokenize_bpe(seg, max_digit_group_);
    std::vector<uint32_t> syms;
    for (const auto& chunk : chunks) {
        if (ignore_merges_) {
            auto exact_it = decoded_to_id_.find(chunk);
            if (exact_it != decoded_to_id_.end()) {
                out.push_back(exact_it->second);
                continue;
            }
        }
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
    if (text.empty()) {
        if (add_bos && bos_id_ < id_to_decoded_.size()) out.push_back(bos_id_);
        return out;
    }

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
        if (text[pos] == '<' || text[pos] == '[') {
            for (const auto& sp : special_tokens_) {
                if (sp.first[0] == text[pos] &&
                    pos + sp.first.size() <= text.size() &&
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

    // Prepend BOS if requested and not already present at token 0 (prevents duplicate BOS on pre-templated prompts)
    if (add_bos && bos_id_ < id_to_decoded_.size() && (out.empty() || out[0] != bos_id_)) {
        out.insert(out.begin(), bos_id_);
    }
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
