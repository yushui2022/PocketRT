#pragma once

#include "../runtime/tokenizer.hpp"
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>
#include <memory>

namespace pocketrt {

// Minimal zero-dependency JSON AST for parsing JSON Schema & Tool Catalog definitions
struct JsonNode {
    enum class Kind { NUL, BOOL, NUMBER, STRING, ARRAY, OBJECT };
    Kind kind = Kind::NUL;
    bool bool_val = false;
    double num_val = 0.0;
    std::string str_val;
    std::vector<JsonNode> arr_items;
    std::vector<std::pair<std::string, JsonNode>> obj_fields; // preserves insertion order!

    const JsonNode* find(const std::string& key) const;
    std::string get_str(const std::string& key, const std::string& def = "") const;
    int64_t get_int(const std::string& key, int64_t def = -1) const;
};

bool parse_json_strict(const std::string& src, JsonNode& out_root);

// Compiled Schema Field Descriptor
struct SchemaValueSpec {
    enum class Kind { STRING, ENUM_STRING, INTEGER, NUMBER, BOOLEAN, OBJECT, ARRAY };
    Kind kind = Kind::STRING;
    uint32_t max_length = 64;
    uint32_t max_items = 8;
    bool has_min = false;
    bool has_max = false;
    double min_val = 0.0;
    double max_val = 0.0;
    std::vector<std::string> enum_values;
    std::vector<uint32_t> allowed_token_ids; // precomputed vocab subset for ENUM_STRING sparse LM head
    std::vector<std::pair<std::string, std::shared_ptr<SchemaValueSpec>>> fields;
    std::vector<std::string> field_key_literals; // precomputed `"key":` literals (0 allocs during decode)
    std::shared_ptr<SchemaValueSpec> array_item;
};

// Jump-Ahead Compressed FSM Constrained Decoder:
// 1. Collapses deterministic JSON boilerplate (keys, colons, quotes, commas, braces)
//    into multi-token jump-ahead sequences executed via single batched micro-prefill!
// 2. Validates dynamic value tokens against the supported JSON Schema subset
//    (unsupported keywords fail closed at compile time with false / PRT_ERR_SCHEMA_INVALID).
class JumpAheadJsonDecoder {
public:
    bool compile_json_schema(const std::string& schema_json, const Tokenizer& tokenizer);
    bool compile_tool_catalog(const std::string& tools_json, const Tokenizer& tokenizer);

    void reset();
    bool is_finished() const noexcept { return finished_; }
    bool has_pending_jump_ahead() const noexcept { return pending_tok_cursor_ < pending_literal_tokens_.size(); }
    const std::string& accumulated_json() const noexcept { return emitted_json_; }

    // If the grammar is currently at a deterministic literal span (e.g. `{"merchant":"`),
    // returns all tokens for that span at once and advances FSM state immediately!
    // When `enable_jump_ahead == false`, emits only 1 token at a time (for ablation benchmarks).
    std::vector<uint32_t> pop_jump_ahead_tokens(bool enable_jump_ahead = true);

    // When the current FSM state restricts legal next tokens to a small precomputed vocab subset
    // (enum, boolean, integer, number, tool selector, array delimiter), returns that exact superset
    // so the runtime can run Sparse LM Head (`matvec_rows`) instead of evaluating all 152k-248k rows!
    // Guaranteed 0 heap allocations and 100% bit-exact logits for every legal token.
    bool sparse_candidate_tokens(const uint32_t*& out_ids, uint32_t& out_count) const noexcept;

    // Select the highest-scoring (or temperature-sampled) vocabulary token whose UTF-8 piece
    // legally advances the current dynamic value state.
    bool select_next_value_token(
        const float* logits,
        uint32_t vocab_size,
        float temperature,
        uint32_t rng_step,
        uint32_t& out_token_id
    );

private:
    template <size_t Cap>
    struct FixedStr {
        char buf[Cap + 1] {};
        uint16_t len = 0;

        void clear() noexcept { len = 0; buf[0] = '\0'; }
        bool empty() const noexcept { return len == 0; }
        size_t size() const noexcept { return len; }
        char back() const noexcept { return len > 0 ? buf[len - 1] : '\0'; }
        char operator[](size_t i) const noexcept { return buf[i]; }
        const char* c_str() const noexcept { return buf; }
        std::string_view view() const noexcept { return std::string_view(buf, len); }
        bool push_back(char c) noexcept {
            if (len >= Cap) return false;
            buf[len++] = c;
            buf[len] = '\0';
            return true;
        }
        void append(std::string_view sv) noexcept {
            const size_t n = (sv.size() < Cap - len) ? sv.size() : (Cap - len);
            if (n > 0) {
                std::memcpy(buf + len, sv.data(), n);
                len = static_cast<uint16_t>(len + n);
                buf[len] = '\0';
            }
        }
    };

    struct Frame {
        const SchemaValueSpec* spec = nullptr;
        enum class Phase {
            ENTER,
            OBJ_FIELD_PREFIX,
            OBJ_FIELD_VALUE,
            OBJ_AFTER_FIELD,
            ARR_ELEM_VALUE,
            ARR_AFTER_ELEM,
            PRIMITIVE_ACTIVE,
            TOOL_SELECT_NAME,
            TOOL_ARGS_VALUE,
            DONE
        } phase = Phase::ENTER;

        size_t field_idx = 0;
        size_t elem_count = 0;

        // Inline trivially-copyable character buffer (max_length <= 256 -> 0 heap allocs)
        FixedStr<264> prim_buf {};
        bool str_escaped = false;
        bool num_has_dot = false;
        bool num_has_digit = false;
    };

    struct FrameStack {
        static constexpr size_t kMaxDepth = 64;
        Frame items[kMaxDepth] {};
        uint8_t count = 0;

        void clear() noexcept { count = 0; }
        bool empty() const noexcept { return count == 0; }
        size_t size() const noexcept { return count; }
        Frame& back() noexcept { return items[count - 1]; }
        const Frame& back() const noexcept { return items[count - 1]; }
        Frame& operator[](size_t i) noexcept { return items[i]; }
        const Frame& operator[](size_t i) const noexcept { return items[i]; }
        bool push_back(const Frame& f) noexcept {
            if (count >= kMaxDepth) return false;
            items[count++] = f;
            return true;
        }
        void pop_back() noexcept {
            if (count > 0) --count;
        }
        void copy_from(const FrameStack& other) noexcept {
            count = other.count;
            if (count > 0) {
                std::memcpy(items, other.items, static_cast<size_t>(count) * sizeof(Frame));
            }
        }
    };

    struct ToolEntry {
        std::string name;
        std::string quoted_name; // precomputed `"name"` for zero-alloc prefix checks
        std::shared_ptr<SchemaValueSpec> params_spec;
    };

    const Tokenizer* tokenizer_ = nullptr;
    std::shared_ptr<SchemaValueSpec> root_spec_;
    std::vector<ToolEntry> tools_;
    bool is_tool_mode_ = false;

    FrameStack stack_;
    FrameStack probe_stack_;
    FixedStr<64> probe_suffix_;
    std::string pending_literal_;
    std::vector<uint32_t> pending_literal_tokens_;
    size_t pending_tok_cursor_ = 0;

    std::string emitted_json_;
    bool finished_ = false;

    // Precomputed zero-malloc vocab buckets built once at schema compile time for Sparse LM Head
    std::vector<uint32_t> numeric_token_ids_;
    std::vector<uint32_t> bool_token_ids_;
    std::vector<uint32_t> arr_delim_token_ids_;
    std::vector<uint32_t> tool_name_token_ids_;

    static std::shared_ptr<SchemaValueSpec> build_spec_from_node(const JsonNode& node);
    void build_sparse_token_subsets();
    void collect_enum_subsets(SchemaValueSpec& spec);
    void advance_deterministic_transitions();
    void enqueue_literal(std::string_view lit);

    // Pure zero-alloc dry-run validator: checks whether appending `piece` to `st` is legal
    bool try_apply_piece(FrameStack& st, FixedStr<64>& out_auto_suffix, const std::string& piece) const noexcept;
    bool try_apply_char(FrameStack& st, FixedStr<64>& out_auto_suffix, char c) const noexcept;
};

} // namespace pocketrt
