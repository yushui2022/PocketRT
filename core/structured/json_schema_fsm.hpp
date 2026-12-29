#pragma once

#include "../runtime/tokenizer.hpp"
#include <cstdint>
#include <string>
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
    std::vector<std::string> enum_values;
    std::vector<std::pair<std::string, std::shared_ptr<SchemaValueSpec>>> fields;
    std::shared_ptr<SchemaValueSpec> array_item;
};

// Jump-Ahead Compressed FSM Constrained Decoder:
// 1. Collapses deterministic JSON boilerplate (keys, colons, quotes, commas, braces)
//    into multi-token jump-ahead sequences executed via single batched micro-prefill!
// 2. Validates dynamic value tokens against incremental character-level grammar rules
//    so 100% of emitted JSON matches the schema on the first pass.
class JumpAheadJsonDecoder {
public:
    bool compile_json_schema(const std::string& schema_json, const Tokenizer& tokenizer);
    bool compile_tool_catalog(const std::string& tools_json, const Tokenizer& tokenizer);

    void reset();
    bool is_finished() const noexcept { return finished_; }
    const std::string& accumulated_json() const noexcept { return emitted_json_; }

    // If the grammar is currently at a deterministic literal span (e.g. `{"merchant":"`),
    // returns all tokens for that span at once and advances FSM state immediately!
    // When `enable_jump_ahead == false`, emits only 1 token at a time (for ablation benchmarks).
    std::vector<uint32_t> pop_jump_ahead_tokens(bool enable_jump_ahead = true);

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

        // Incremental character state for PRIMITIVE_ACTIVE
        std::string prim_buf;
        bool str_escaped = false;
        bool num_has_dot = false;
        bool num_has_digit = false;
    };

    struct ToolEntry {
        std::string name;
        std::shared_ptr<SchemaValueSpec> params_spec;
    };

    const Tokenizer* tokenizer_ = nullptr;
    std::shared_ptr<SchemaValueSpec> root_spec_;
    std::vector<ToolEntry> tools_;
    bool is_tool_mode_ = false;

    std::vector<Frame> stack_;
    std::string pending_literal_;
    std::vector<uint32_t> pending_literal_tokens_;
    size_t pending_tok_cursor_ = 0;

    std::string emitted_json_;
    bool finished_ = false;

    static std::shared_ptr<SchemaValueSpec> build_spec_from_node(const JsonNode& node);
    void advance_deterministic_transitions();
    void enqueue_literal(const std::string& lit);

    // Pure dry-run validator: checks whether appending `piece` to a copy of `stack_` is legal
    bool try_apply_piece(std::vector<Frame>& st, std::string& out_auto_suffix, const std::string& piece) const;
    bool try_apply_char(std::vector<Frame>& st, std::string& out_auto_suffix, char c) const;
};

} // namespace pocketrt
