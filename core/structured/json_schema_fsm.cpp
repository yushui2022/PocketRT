#include "json_schema_fsm.hpp"
#include <cctype>
#include <cstdlib>
#include <cmath>
#include <algorithm>
#include <numeric>

namespace pocketrt {

// ── Minimal Strict JSON Parser ──────────────────────────────────────────────

namespace {

struct JsonParser {
    const std::string& s;
    size_t p = 0;

    void skip_ws() {
        while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\r' || s[p] == '\n')) ++p;
    }

    bool parse_string(std::string& out) {
        skip_ws();
        if (p >= s.size() || s[p] != '"') return false;
        ++p;
        out.clear();
        while (p < s.size()) {
            char c = s[p++];
            if (c == '"') return true;
            if (c == '\\') {
                if (p >= s.size()) return false;
                char esc = s[p++];
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (p + 4 > s.size()) return false;
                        unsigned int cp = 0;
                        for (int k = 0; k < 4; ++k) {
                            char h = s[p++];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= static_cast<unsigned>(h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= static_cast<unsigned>(h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp |= static_cast<unsigned>(h - 'A' + 10);
                            else return false;
                        }
                        if (cp < 0x80) {
                            out.push_back(static_cast<char>(cp));
                        } else if (cp < 0x800) {
                            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        } else {
                            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        }
                        break;
                    }
                    default: return false;
                }
            } else {
                if (static_cast<uint8_t>(c) < 0x20) return false;
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_value(JsonNode& node, int depth = 0) {
        if (depth > 48) return false;
        skip_ws();
        if (p >= s.size()) return false;
        char c = s[p];
        if (c == '"') {
            node.kind = JsonNode::Kind::STRING;
            return parse_string(node.str_val);
        }
        if (c == '{') {
            ++p;
            node.kind = JsonNode::Kind::OBJECT;
            node.obj_fields.clear();
            skip_ws();
            if (p < s.size() && s[p] == '}') {
                ++p;
                return true;
            }
            while (p < s.size()) {
                std::string key;
                if (!parse_string(key)) return false;
                skip_ws();
                if (p >= s.size() || s[p] != ':') return false;
                ++p;
                JsonNode val;
                if (!parse_value(val, depth + 1)) return false;
                node.obj_fields.emplace_back(std::move(key), std::move(val));
                skip_ws();
                if (p < s.size() && s[p] == ',') {
                    ++p;
                    continue;
                }
                if (p < s.size() && s[p] == '}') {
                    ++p;
                    return true;
                }
                return false;
            }
            return false;
        }
        if (c == '[') {
            ++p;
            node.kind = JsonNode::Kind::ARRAY;
            node.arr_items.clear();
            skip_ws();
            if (p < s.size() && s[p] == ']') {
                ++p;
                return true;
            }
            while (p < s.size()) {
                JsonNode item;
                if (!parse_value(item, depth + 1)) return false;
                node.arr_items.push_back(std::move(item));
                skip_ws();
                if (p < s.size() && s[p] == ',') {
                    ++p;
                    continue;
                }
                if (p < s.size() && s[p] == ']') {
                    ++p;
                    return true;
                }
                return false;
            }
            return false;
        }
        if (s.compare(p, 4, "true") == 0) {
            node.kind = JsonNode::Kind::BOOL;
            node.bool_val = true;
            p += 4;
            return true;
        }
        if (s.compare(p, 5, "false") == 0) {
            node.kind = JsonNode::Kind::BOOL;
            node.bool_val = false;
            p += 5;
            return true;
        }
        if (s.compare(p, 4, "null") == 0) {
            node.kind = JsonNode::Kind::NUL;
            p += 4;
            return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            const char* start = s.c_str() + p;
            char* endptr = nullptr;
            double v = std::strtod(start, &endptr);
            if (endptr == start) return false;
            node.kind = JsonNode::Kind::NUMBER;
            node.num_val = v;
            p = static_cast<size_t>(endptr - s.c_str());
            return true;
        }
        return false;
    }
};

std::string escape_json_key(const std::string& k) {
    std::string out;
    out.reserve(k.size() + 2);
    for (char c : k) {
        if (c == '"' || c == '\\') out.push_back('\\');
        out.push_back(c);
    }
    return out;
}

} // namespace

const JsonNode* JsonNode::find(const std::string& key) const {
    if (kind != Kind::OBJECT) return nullptr;
    for (const auto& kv : obj_fields) {
        if (kv.first == key) return &kv.second;
    }
    return nullptr;
}

std::string JsonNode::get_str(const std::string& key, const std::string& def) const {
    const JsonNode* n = find(key);
    return (n && n->kind == Kind::STRING) ? n->str_val : def;
}

int64_t JsonNode::get_int(const std::string& key, int64_t def) const {
    const JsonNode* n = find(key);
    return (n && n->kind == Kind::NUMBER) ? static_cast<int64_t>(n->num_val) : def;
}

bool parse_json_strict(const std::string& src, JsonNode& out_root) {
    JsonParser parser{src, 0};
    if (!parser.parse_value(out_root)) return false;
    parser.skip_ws();
    return parser.p == src.size();
}

// ── JumpAheadJsonDecoder ────────────────────────────────────────────────────

namespace {

bool is_supported_schema_keyword(const std::string& k) noexcept {
    return k == "type" || k == "properties" || k == "items" ||
           k == "maxItems" || k == "maxLength" || k == "minimum" || k == "maximum" ||
           k == "enum" || k == "required" || k == "additionalProperties" ||
           k == "minItems" || k == "minLength" ||
           k == "title" || k == "description" || k == "$schema" ||
           k == "default" || k == "examples";
}

bool node_has_property(const JsonNode& node, const std::string& key) {
    const JsonNode* props = node.find("properties");
    return props && props->kind == JsonNode::Kind::OBJECT && props->find(key) != nullptr;
}

} // namespace

std::shared_ptr<SchemaValueSpec> JumpAheadJsonDecoder::build_spec_from_node(const JsonNode& node) {
    if (node.kind != JsonNode::Kind::OBJECT) return nullptr;

    // Fail closed on any unsupported JSON Schema keyword rather than silently ignoring constraints.
    for (const auto& kv : node.obj_fields) {
        if (!is_supported_schema_keyword(kv.first)) return nullptr;
    }
    if (const JsonNode* ap = node.find("additionalProperties")) {
        if (!(ap->kind == JsonNode::Kind::BOOL && ap->bool_val == false)) return nullptr;
    }
    if (const JsonNode* mi = node.find("minItems")) {
        if (mi->kind != JsonNode::Kind::NUMBER || mi->num_val != 0.0) return nullptr;
    }
    if (const JsonNode* ml = node.find("minLength")) {
        if (ml->kind != JsonNode::Kind::NUMBER || ml->num_val != 0.0) return nullptr;
    }

    auto spec = std::make_shared<SchemaValueSpec>();
    if (const JsonNode* en = node.find("enum")) {
        if (en->kind != JsonNode::Kind::ARRAY || en->arr_items.empty()) return nullptr;
        spec->kind = SchemaValueSpec::Kind::ENUM_STRING;
        for (const auto& it : en->arr_items) {
            if (it.kind != JsonNode::Kind::STRING) return nullptr;
            spec->enum_values.push_back("\"" + escape_json_key(it.str_val) + "\"");
        }
        return spec;
    }

    const JsonNode* type_node = node.find("type");
    std::string t;
    if (type_node) {
        if (type_node->kind != JsonNode::Kind::STRING) return nullptr; // reject union types like ["string","null"]
        t = type_node->str_val;
    } else if (node.find("properties") != nullptr) {
        t = "object";
    } else {
        return nullptr;
    }

    if (t == "object") {
        spec->kind = SchemaValueSpec::Kind::OBJECT;
        if (const JsonNode* props = node.find("properties")) {
            if (props->kind != JsonNode::Kind::OBJECT) return nullptr;
            for (const auto& kv : props->obj_fields) {
                auto child = build_spec_from_node(kv.second);
                if (!child) return nullptr;
                spec->field_key_literals.push_back("\"" + escape_json_key(kv.first) + "\":");
                spec->fields.emplace_back(kv.first, std::move(child));
            }
        }
        if (const JsonNode* req = node.find("required")) {
            if (req->kind != JsonNode::Kind::ARRAY) return nullptr;
            for (const auto& r : req->arr_items) {
                if (r.kind != JsonNode::Kind::STRING || !node_has_property(node, r.str_val)) return nullptr;
            }
        }
    } else if (t == "array") {
        spec->kind = SchemaValueSpec::Kind::ARRAY;
        if (const JsonNode* mx = node.find("maxItems")) {
            if (mx->kind != JsonNode::Kind::NUMBER || mx->num_val < 0.0 || mx->num_val > 16.0 ||
                mx->num_val != static_cast<double>(static_cast<int64_t>(mx->num_val))) {
                return nullptr;
            }
            spec->max_items = static_cast<uint32_t>(mx->num_val);
        } else {
            spec->max_items = 4u;
        }
        if (const JsonNode* items = node.find("items")) {
            auto item_spec = build_spec_from_node(*items);
            if (!item_spec) return nullptr;
            spec->array_item = std::move(item_spec);
        } else {
            auto s = std::make_shared<SchemaValueSpec>();
            s->kind = SchemaValueSpec::Kind::STRING;
            spec->array_item = s;
        }
    } else if (t == "integer" || t == "number") {
        spec->kind = (t == "integer") ? SchemaValueSpec::Kind::INTEGER : SchemaValueSpec::Kind::NUMBER;
        if (const JsonNode* mn = node.find("minimum")) {
            if (mn->kind != JsonNode::Kind::NUMBER) return nullptr;
            spec->has_min = true; spec->min_val = mn->num_val;
        }
        if (const JsonNode* mx = node.find("maximum")) {
            if (mx->kind != JsonNode::Kind::NUMBER) return nullptr;
            spec->has_max = true; spec->max_val = mx->num_val;
        }
    } else if (t == "boolean") {
        spec->kind = SchemaValueSpec::Kind::BOOLEAN;
    } else if (t == "string") {
        spec->kind = SchemaValueSpec::Kind::STRING;
        if (const JsonNode* ml = node.find("maxLength")) {
            if (ml->kind != JsonNode::Kind::NUMBER || ml->num_val < 1.0 || ml->num_val > 256.0 ||
                ml->num_val != static_cast<double>(static_cast<int64_t>(ml->num_val))) {
                return nullptr;
            }
            spec->max_length = static_cast<uint32_t>(ml->num_val);
        } else {
            spec->max_length = 48u;
        }
    } else {
        return nullptr; // reject "null" or unknown types
    }
    return spec;
}

bool JumpAheadJsonDecoder::compile_json_schema(const std::string& schema_json, const Tokenizer& tokenizer) {
    JsonNode root;
    if (!parse_json_strict(schema_json, root) || root.kind != JsonNode::Kind::OBJECT) {
        return false;
    }
    auto compiled = build_spec_from_node(root);
    if (!compiled) return false;
    tokenizer_ = &tokenizer;
    is_tool_mode_ = false;
    tools_.clear();
    root_spec_ = std::move(compiled);
    build_sparse_token_subsets();
    reset();
    return true;
}

bool JumpAheadJsonDecoder::compile_tool_catalog(const std::string& tools_json, const Tokenizer& tokenizer) {
    JsonNode root;
    if (!parse_json_strict(tools_json, root) || root.kind != JsonNode::Kind::ARRAY || root.arr_items.empty()) {
        return false;
    }
    std::vector<ToolEntry> compiled_tools;
    for (const auto& item : root.arr_items) {
        if (item.kind != JsonNode::Kind::OBJECT) return false;
        const JsonNode* fn = item.find("function") ? item.find("function") : &item;
        if (!fn || fn->kind != JsonNode::Kind::OBJECT) return false;
        std::string name = fn->get_str("name");
        if (name.empty()) continue;
        ToolEntry te;
        te.name = name;
        te.quoted_name = "\"" + escape_json_key(name) + "\"";
        if (const JsonNode* params = fn->find("parameters")) {
            auto pspec = build_spec_from_node(*params);
            if (!pspec) return false;
            te.params_spec = std::move(pspec);
        } else {
            te.params_spec = std::make_shared<SchemaValueSpec>();
            te.params_spec->kind = SchemaValueSpec::Kind::OBJECT;
        }
        compiled_tools.push_back(std::move(te));
    }
    if (compiled_tools.empty()) return false;
    tokenizer_ = &tokenizer;
    is_tool_mode_ = true;
    tools_ = std::move(compiled_tools);
    root_spec_.reset();
    build_sparse_token_subsets();
    reset();
    return true;
}

void JumpAheadJsonDecoder::collect_enum_subsets(SchemaValueSpec& spec) {
    if (spec.kind == SchemaValueSpec::Kind::ENUM_STRING && tokenizer_) {
        spec.allowed_token_ids.clear();
        const uint32_t vs = tokenizer_->vocab_size();
        for (uint32_t id = 0; id < vs; ++id) {
            const std::string& p = tokenizer_->decode_token(id);
            if (p.empty()) continue;
            for (const auto& ev : spec.enum_values) {
                if (ev.find(p) != std::string::npos) {
                    spec.allowed_token_ids.push_back(id);
                    break;
                }
            }
        }
    }
    for (auto& kv : spec.fields) {
        if (kv.second) collect_enum_subsets(*kv.second);
    }
    if (spec.array_item) collect_enum_subsets(*spec.array_item);
}

void JumpAheadJsonDecoder::build_sparse_token_subsets() {
    numeric_token_ids_.clear();
    bool_token_ids_.clear();
    arr_delim_token_ids_.clear();
    tool_name_token_ids_.clear();
    if (!tokenizer_) return;

    const uint32_t vs = tokenizer_->vocab_size();
    std::vector<std::string> quoted_tools;
    if (is_tool_mode_ && tools_.size() > 1) {
        quoted_tools.reserve(tools_.size());
        for (const auto& te : tools_) {
            quoted_tools.push_back("\"" + escape_json_key(te.name) + "\"");
        }
    }

    const std::string kTrue = "true", kFalse = "false";
    for (uint32_t id = 0; id < vs; ++id) {
        const std::string& p = tokenizer_->decode_token(id);
        if (p.empty()) continue;

        if (p == "," || p == "]") {
            arr_delim_token_ids_.push_back(id);
        }
        if (p.size() <= 5 && (kTrue.find(p) != std::string::npos || kFalse.find(p) != std::string::npos)) {
            bool_token_ids_.push_back(id);
        }
        bool all_num = (p.size() <= 18);
        bool has_sig = false;
        bool seen_delim = false;
        for (size_t i = 0; all_num && i < p.size(); ++i) {
            const char ch = p[i];
            if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') {
                // Allow whitespace before/after a structural delimiter (e.g. `,\n`, `, `, `\n}`)
                continue;
            }
            if (ch == ',' || ch == '}' || ch == ']') {
                seen_delim = true;
                has_sig = true;
                continue;
            }
            if (!seen_delim && ((ch >= '0' && ch <= '9') || ch == '-' || ch == '.')) {
                has_sig = true;
                continue;
            }
            all_num = false;
        }
        if (all_num && has_sig) {
            numeric_token_ids_.push_back(id);
        }
        if (!quoted_tools.empty()) {
            for (const auto& qt : quoted_tools) {
                if (qt.find(p) != std::string::npos) {
                    tool_name_token_ids_.push_back(id);
                    break;
                }
            }
        }
    }

    if (root_spec_) collect_enum_subsets(*root_spec_);
    for (auto& te : tools_) {
        if (te.params_spec) collect_enum_subsets(*te.params_spec);
    }
}

bool JumpAheadJsonDecoder::sparse_candidate_tokens(const uint32_t*& out_ids, uint32_t& out_count) const noexcept {
    out_ids = nullptr;
    out_count = 0;
    if (finished_ || stack_.empty() || pending_tok_cursor_ < pending_literal_tokens_.size()) {
        return false;
    }
    const Frame& top = stack_.back();
    if (top.phase == Frame::Phase::TOOL_SELECT_NAME && !tool_name_token_ids_.empty()) {
        out_ids = tool_name_token_ids_.data();
        out_count = static_cast<uint32_t>(tool_name_token_ids_.size());
        return true;
    }
    if (top.phase == Frame::Phase::ARR_AFTER_ELEM && !arr_delim_token_ids_.empty()) {
        out_ids = arr_delim_token_ids_.data();
        out_count = static_cast<uint32_t>(arr_delim_token_ids_.size());
        return true;
    }
    if (top.phase == Frame::Phase::PRIMITIVE_ACTIVE && top.spec) {
        const SchemaValueSpec& sp = *top.spec;
        if (sp.kind == SchemaValueSpec::Kind::ENUM_STRING && !sp.allowed_token_ids.empty()) {
            out_ids = sp.allowed_token_ids.data();
            out_count = static_cast<uint32_t>(sp.allowed_token_ids.size());
            return true;
        }
        if (sp.kind == SchemaValueSpec::Kind::BOOLEAN && !bool_token_ids_.empty()) {
            out_ids = bool_token_ids_.data();
            out_count = static_cast<uint32_t>(bool_token_ids_.size());
            return true;
        }
        if ((sp.kind == SchemaValueSpec::Kind::INTEGER || sp.kind == SchemaValueSpec::Kind::NUMBER) &&
            !numeric_token_ids_.empty()) {
            out_ids = numeric_token_ids_.data();
            out_count = static_cast<uint32_t>(numeric_token_ids_.size());
            return true;
        }
    }
    return false;
}

void JumpAheadJsonDecoder::reset() {
    stack_.clear();
    probe_stack_.clear();
    probe_suffix_.clear();
    pending_literal_.clear();
    pending_literal_.reserve(512);
    pending_literal_tokens_.clear();
    pending_literal_tokens_.reserve(256);
    pending_tok_cursor_ = 0;
    emitted_json_.clear();
    emitted_json_.reserve(4096);
    finished_ = false;

    if (is_tool_mode_) {
        Frame f;
        f.phase = Frame::Phase::TOOL_SELECT_NAME;
        stack_.push_back(f);
        if (tools_.size() == 1) {
            // Single tool in catalog -> even the tool name is 100% deterministic jump-ahead!
            enqueue_literal("{\"tool\":\"" + escape_json_key(tools_[0].name) + "\",\"arguments\":");
            stack_.back().phase = Frame::Phase::TOOL_ARGS_VALUE;
            Frame arg_f;
            arg_f.spec = tools_[0].params_spec.get();
            arg_f.phase = Frame::Phase::ENTER;
            stack_.push_back(arg_f);
        } else {
            enqueue_literal("{\"tool\":");
        }
    } else if (root_spec_) {
        Frame f;
        f.spec = root_spec_.get();
        f.phase = Frame::Phase::ENTER;
        stack_.push_back(f);
    }
    advance_deterministic_transitions();
}

void JumpAheadJsonDecoder::enqueue_literal(std::string_view lit) {
    pending_literal_.append(lit.data(), lit.size());
}

void JumpAheadJsonDecoder::advance_deterministic_transitions() {
    while (!stack_.empty()) {
        Frame& top = stack_.back();
        if (top.phase == Frame::Phase::TOOL_SELECT_NAME) {
            // Needs model choice among tools_[0..N-1]
            break;
        }
        if (top.phase == Frame::Phase::TOOL_ARGS_VALUE) {
            enqueue_literal("}");
            stack_.pop_back();
            continue;
        }
        if (!top.spec) {
            stack_.pop_back();
            continue;
        }
        const SchemaValueSpec& sp = *top.spec;
        if (top.phase == Frame::Phase::ENTER) {
            if (sp.kind == SchemaValueSpec::Kind::OBJECT) {
                if (sp.fields.empty()) {
                    enqueue_literal("{}");
                    stack_.pop_back();
                    continue;
                }
                enqueue_literal("{");
                top.field_idx = 0;
                top.phase = Frame::Phase::OBJ_FIELD_PREFIX;
                continue;
            }
            if (sp.kind == SchemaValueSpec::Kind::ARRAY) {
                if (sp.max_items == 0u) {
                    enqueue_literal("[]");
                    stack_.pop_back();
                    continue;
                }
                enqueue_literal("[");
                top.elem_count = 0;
                top.phase = Frame::Phase::ARR_ELEM_VALUE;
                Frame child;
                child.spec = sp.array_item.get();
                child.phase = Frame::Phase::ENTER;
                stack_.push_back(child);
                continue;
            }
            if (sp.kind == SchemaValueSpec::Kind::STRING) {
                enqueue_literal("\"");
                top.prim_buf.clear();
                top.str_escaped = false;
                top.phase = Frame::Phase::PRIMITIVE_ACTIVE;
                break;
            }
            if (sp.kind == SchemaValueSpec::Kind::ENUM_STRING && sp.enum_values.size() == 1) {
                enqueue_literal(sp.enum_values[0]);
                stack_.pop_back();
                continue;
            }
            top.prim_buf.clear();
            top.num_has_dot = false;
            top.num_has_digit = false;
            top.phase = Frame::Phase::PRIMITIVE_ACTIVE;
            break;
        }
        if (top.phase == Frame::Phase::OBJ_FIELD_PREFIX) {
            const auto& fld = sp.fields[top.field_idx];
            if (top.field_idx < sp.field_key_literals.size()) {
                enqueue_literal(sp.field_key_literals[top.field_idx]);
            } else {
                enqueue_literal("\"" + escape_json_key(fld.first) + "\":");
            }
            top.phase = Frame::Phase::OBJ_AFTER_FIELD;
            Frame child;
            child.spec = fld.second.get();
            child.phase = Frame::Phase::ENTER;
            stack_.push_back(child);
            continue;
        }
        if (top.phase == Frame::Phase::OBJ_AFTER_FIELD) {
            ++top.field_idx;
            if (top.field_idx < sp.fields.size()) {
                enqueue_literal(",");
                top.phase = Frame::Phase::OBJ_FIELD_PREFIX;
            } else {
                enqueue_literal("}");
                stack_.pop_back();
            }
            continue;
        }
        if (top.phase == Frame::Phase::ARR_ELEM_VALUE) {
            // Child value just popped! Move to ARR_AFTER_ELEM choice (',' or ']')
            ++top.elem_count;
            if (top.elem_count >= sp.max_items) {
                enqueue_literal("]");
                stack_.pop_back();
                continue;
            }
            top.phase = Frame::Phase::ARR_AFTER_ELEM;
            break;
        }
        if (top.phase == Frame::Phase::ARR_AFTER_ELEM || top.phase == Frame::Phase::PRIMITIVE_ACTIVE) {
            break;
        }
        break;
    }

    if (!pending_literal_.empty() && pending_tok_cursor_ == pending_literal_tokens_.size()) {
        pending_literal_tokens_ = tokenizer_->encode(pending_literal_, false);
        pending_tok_cursor_ = 0;
        pending_literal_.clear();
    }
    if (stack_.empty() && pending_tok_cursor_ >= pending_literal_tokens_.size()) {
        finished_ = true;
    }
}

std::vector<uint32_t> JumpAheadJsonDecoder::pop_jump_ahead_tokens(bool enable_jump_ahead) {
    std::vector<uint32_t> out;
    if (pending_tok_cursor_ >= pending_literal_tokens_.size()) {
        return out;
    }
    if (enable_jump_ahead) {
        out.assign(pending_literal_tokens_.begin() + static_cast<ptrdiff_t>(pending_tok_cursor_),
                   pending_literal_tokens_.end());
        pending_tok_cursor_ = pending_literal_tokens_.size();
    } else {
        out.push_back(pending_literal_tokens_[pending_tok_cursor_++]);
    }
    for (uint32_t id : out) {
        emitted_json_ += tokenizer_->decode_token(id);
    }
    if (pending_tok_cursor_ >= pending_literal_tokens_.size()) {
        pending_literal_tokens_.clear();
        pending_tok_cursor_ = 0;
        if (stack_.empty()) finished_ = true;
    }
    return out;
}

bool JumpAheadJsonDecoder::try_apply_char(
    FrameStack& st,
    FixedStr<64>& out_auto_suffix,
    char c
) const noexcept {
    if (st.empty()) return false;
    Frame& top = st.back();

    // Multi-tool name selection: matches `"<tool_name>"`
    if (top.phase == Frame::Phase::TOOL_SELECT_NAME) {
        if (!top.prim_buf.push_back(c)) return false;
        const std::string_view pv = top.prim_buf.view();
        bool any_prefix = false;
        for (const auto& te : tools_) {
            if (te.quoted_name.size() >= pv.size() &&
                std::memcmp(te.quoted_name.data(), pv.data(), pv.size()) == 0) {
                any_prefix = true;
                if (pv.size() == te.quoted_name.size()) {
                    top.phase = Frame::Phase::TOOL_ARGS_VALUE;
                    out_auto_suffix.append(",\"arguments\":");
                    Frame arg_f;
                    arg_f.spec = te.params_spec.get();
                    arg_f.phase = Frame::Phase::ENTER;
                    return st.push_back(arg_f);
                }
            }
        }
        return any_prefix;
    }

    // Array continuation choice: ',' or ']'
    if (top.phase == Frame::Phase::ARR_AFTER_ELEM) {
        if (c == ']') {
            st.pop_back();
            return true;
        }
        if (c == ',') {
            top.phase = Frame::Phase::ARR_ELEM_VALUE;
            Frame child;
            child.spec = top.spec->array_item.get();
            child.phase = Frame::Phase::ENTER;
            return st.push_back(child);
        }
        return false;
    }

    if (top.phase != Frame::Phase::PRIMITIVE_ACTIVE || !top.spec) return false;
    const SchemaValueSpec& sp = *top.spec;

    switch (sp.kind) {
        case SchemaValueSpec::Kind::STRING: {
            const uint8_t uc = static_cast<uint8_t>(c);
            if (uc < 0x20) return false; // JSON strings forbid raw control chars (\n, \t, etc.)
            if (top.str_escaped) {
                if (c != '"' && c != '\\' && c != '/' && c != 'n' && c != 't' && c != 'r') return false;
                top.str_escaped = false;
                if (!top.prim_buf.push_back(c)) return false;
                return top.prim_buf.size() <= sp.max_length;
            }
            if (c == '\\') {
                if (top.prim_buf.size() + 2 > sp.max_length) return false;
                top.str_escaped = true;
                return true;
            }
            if (c == '"') {
                st.pop_back();
                return true;
            }
            if (top.prim_buf.size() >= sp.max_length) return false;
            return top.prim_buf.push_back(c);
        }
        case SchemaValueSpec::Kind::ENUM_STRING: {
            if (!top.prim_buf.push_back(c)) return false;
            const std::string_view pv = top.prim_buf.view();
            bool any_prefix = false;
            for (const auto& ev : sp.enum_values) {
                if (ev.size() >= pv.size() && std::memcmp(ev.data(), pv.data(), pv.size()) == 0) {
                    any_prefix = true;
                    if (pv.size() == ev.size()) {
                        st.pop_back();
                        return true;
                    }
                }
            }
            return any_prefix;
        }
        case SchemaValueSpec::Kind::BOOLEAN: {
            if (!top.prim_buf.push_back(c)) return false;
            const std::string_view pv = top.prim_buf.view();
            constexpr std::string_view kTrue = "true", kFalse = "false";
            if (kTrue.size() >= pv.size() && kTrue.substr(0, pv.size()) == pv) {
                if (pv.size() == kTrue.size()) st.pop_back();
                return true;
            }
            if (kFalse.size() >= pv.size() && kFalse.substr(0, pv.size()) == pv) {
                if (pv.size() == kFalse.size()) st.pop_back();
                return true;
            }
            return false;
        }
        case SchemaValueSpec::Kind::INTEGER:
        case SchemaValueSpec::Kind::NUMBER: {
            // Delimiter terminates a valid number and must match the enclosing container's next delimiter!
            if (c == ',' || c == '}' || c == ']') {
                if (!top.num_has_digit || top.prim_buf.back() == '.' || top.prim_buf.back() == '-') return false;
                if (sp.has_min || sp.has_max) {
                    const double val = std::strtod(top.prim_buf.c_str(), nullptr);
                    if (sp.has_min && val < sp.min_val) return false;
                    if (sp.has_max && val > sp.max_val) return false;
                }
                // Check enclosing container expects this delimiter
                if (st.size() < 2) return false;
                const Frame& parent = st[st.size() - 2];
                if (parent.phase == Frame::Phase::OBJ_AFTER_FIELD) {
                    const bool has_more = (parent.field_idx + 1 < parent.spec->fields.size());
                    if (has_more && c == ',') {
                        st.pop_back(); // pop primitive
                        // Consume ',' directly on parent so next deterministic key queues cleanly!
                        Frame& p_mut = st.back();
                        ++p_mut.field_idx;
                        p_mut.phase = Frame::Phase::OBJ_FIELD_PREFIX;
                        return true;
                    }
                    if (!has_more && c == '}') {
                        st.pop_back(); // pop primitive
                        st.pop_back(); // pop finished object!
                        return true;
                    }
                    return false;
                }
                if (parent.phase == Frame::Phase::ARR_ELEM_VALUE) {
                    if (c == ']') {
                        st.pop_back();
                        st.pop_back();
                        return true;
                    }
                    if (c == ',' && (parent.elem_count + 1 < parent.spec->max_items)) {
                        st.pop_back();
                        Frame& p_mut = st.back();
                        ++p_mut.elem_count;
                        Frame child;
                        child.spec = p_mut.spec->array_item.get();
                        child.phase = Frame::Phase::ENTER;
                        return st.push_back(child);
                    }
                    return false;
                }
                return false;
            }

            const size_t max_chars = (sp.kind == SchemaValueSpec::Kind::INTEGER && !sp.has_max && !sp.has_min) ? 10u : 16u;
            if (top.prim_buf.size() >= max_chars) return false;
            if (c == '-') {
                if (!top.prim_buf.empty()) return false;
                if (sp.has_min && sp.min_val >= 0.0) return false;
                return top.prim_buf.push_back(c);
            }
            if (c == '.') {
                if (sp.kind == SchemaValueSpec::Kind::INTEGER || top.num_has_dot || !top.num_has_digit) return false;
                top.num_has_dot = true;
                return top.prim_buf.push_back(c);
            }
            if (c >= '0' && c <= '9') {
                // Disallow leading zeros like `01`
                const std::string_view pv = top.prim_buf.view();
                if (pv == "0" || pv == "-0") return false;
                // Cap fractional precision at 6 digits & prevent runaway trailing zeros like `42.500000`
                // (still permits `.05`, `.005`, `.50` currency decimals while forbidding `.500+`).
                if (top.num_has_dot) {
                    const size_t dot = pv.find('.');
                    if (dot != std::string_view::npos) {
                        const size_t frac_len = pv.size() - dot - 1;
                        if (frac_len >= 6) return false;
                        if (c == '0' && frac_len >= 2 && top.prim_buf.back() == '0') {
                            bool has_nz = false;
                            for (size_t k = dot + 1; k < pv.size(); ++k) {
                                if (pv[k] != '0') { has_nz = true; break; }
                            }
                            if (has_nz) return false;
                        }
                    }
                }
                top.num_has_digit = true;
                if (!top.prim_buf.push_back(c)) return false;
                // Prune non-negative prefixes that already exceed schema maximum immediately!
                if (sp.has_max && !top.prim_buf.empty() && top.prim_buf[0] != '-' && !top.num_has_dot) {
                    const double cur = std::strtod(top.prim_buf.c_str(), nullptr);
                    if (cur > sp.max_val) return false;
                }
                return true;
            }
            return false;
        }
        default:
            return false;
    }
}

bool JumpAheadJsonDecoder::try_apply_piece(
    FrameStack& st,
    FixedStr<64>& out_auto_suffix,
    const std::string& piece
) const noexcept {
    if (piece.empty()) return false;
    // Reject malformed/partial raw UTF-8 byte tokens inside JSON strings so output is 100% valid UTF-8
    for (size_t u = 0; u < piece.size();) {
        const uint8_t b0 = static_cast<uint8_t>(piece[u]);
        if (b0 < 0x80u) {
            ++u;
        } else if ((b0 & 0xE0u) == 0xC0u && b0 >= 0xC2u && u + 1 < piece.size() &&
                   (static_cast<uint8_t>(piece[u + 1]) & 0xC0u) == 0x80u) {
            u += 2;
        } else if ((b0 & 0xF0u) == 0xE0u && u + 2 < piece.size() &&
                   (static_cast<uint8_t>(piece[u + 1]) & 0xC0u) == 0x80u &&
                   (static_cast<uint8_t>(piece[u + 2]) & 0xC0u) == 0x80u) {
            u += 3;
        } else if ((b0 & 0xF8u) == 0xF0u && b0 <= 0xF4u && u + 3 < piece.size() &&
                   (static_cast<uint8_t>(piece[u + 1]) & 0xC0u) == 0x80u &&
                   (static_cast<uint8_t>(piece[u + 2]) & 0xC0u) == 0x80u &&
                   (static_cast<uint8_t>(piece[u + 3]) & 0xC0u) == 0x80u) {
            u += 4;
        } else {
            return false;
        }
    }

    // Inside JSON string values, reject Unicode smart/curly double quotes U+201C/U+201D (\xE2\x80\x9C / \xE2\x80\x9D)
    // so bilingual VLMs emit a clean ASCII closing `"` instead of `...”, "`!
    if (!st.empty() && st.back().phase == Frame::Phase::PRIMITIVE_ACTIVE &&
        st.back().spec && st.back().spec->kind == SchemaValueSpec::Kind::STRING) {
        for (size_t u = 0; u + 2 < piece.size(); ++u) {
            if (static_cast<uint8_t>(piece[u]) == 0xE2u && static_cast<uint8_t>(piece[u + 1]) == 0x80u &&
                (static_cast<uint8_t>(piece[u + 2]) == 0x9Cu || static_cast<uint8_t>(piece[u + 2]) == 0x9Du)) {
                return false;
            }
        }
    }

    auto is_json_ws = [](char ch) noexcept {
        return ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n';
    };

    // Consume trailing optional JSON whitespace + matching container delimiter(s) after a value finishes
    // (allows BPE models to emit natural single tokens like `",`, `",\n`, `"}`, `,\n`, `\n}` cleanly!).
    auto consume_post_value_tail = [&](size_t start_idx, bool delim_already_consumed) -> bool {
        bool need_delim = !delim_already_consumed;
        for (size_t j = start_idx; j < piece.size(); ++j) {
            const char ch = piece[j];
            if (is_json_ws(ch)) continue;
            if (!need_delim) {
                // Allow cascading closing braces `}}` if parent is also finished (e.g. tool call end)
                if (ch == '}' && !st.empty() && st.back().phase == Frame::Phase::TOOL_ARGS_VALUE) {
                    st.pop_back();
                    continue;
                }
                if (ch == '}' && !st.empty() && st.back().phase == Frame::Phase::OBJ_AFTER_FIELD &&
                    st.back().field_idx + 1 >= st.back().spec->fields.size()) {
                    st.pop_back();
                    continue;
                }
                return false;
            }
            if (st.empty()) return false;
            Frame& par = st.back();
            if (par.phase == Frame::Phase::OBJ_AFTER_FIELD) {
                const bool has_more = (par.field_idx + 1 < par.spec->fields.size());
                if (has_more && ch == ',') {
                    ++par.field_idx;
                    par.phase = Frame::Phase::OBJ_FIELD_PREFIX;
                    need_delim = false;
                    continue;
                }
                if (!has_more && ch == '}') {
                    st.pop_back();
                    need_delim = false;
                    continue;
                }
                return false;
            }
            if (par.phase == Frame::Phase::ARR_ELEM_VALUE) {
                if (ch == ']') {
                    st.pop_back();
                    need_delim = false;
                    continue;
                }
                if (ch == ',' && (par.elem_count + 1 < par.spec->max_items)) {
                    ++par.elem_count;
                    Frame child;
                    child.spec = par.spec->array_item.get();
                    child.phase = Frame::Phase::ENTER;
                    st.push_back(child);
                    need_delim = false;
                    continue;
                }
                return false;
            }
            if (par.phase == Frame::Phase::TOOL_ARGS_VALUE && ch == '}') {
                st.pop_back();
                need_delim = false;
                continue;
            }
            return false;
        }
        return true;
    };

    for (size_t i = 0; i < piece.size(); ++i) {
        // Allow leading JSON whitespace right before a closing delimiter on NUMBER/INTEGER (e.g. ` ,`, `\n}`)
        if (is_json_ws(piece[i]) && !st.empty() &&
            st.back().phase == Frame::Phase::PRIMITIVE_ACTIVE && st.back().spec &&
            (st.back().spec->kind == SchemaValueSpec::Kind::NUMBER || st.back().spec->kind == SchemaValueSpec::Kind::INTEGER) &&
            st.back().num_has_digit && st.back().prim_buf.back() != '.' && st.back().prim_buf.back() != '-') {
            // Only valid if followed by the required closing delimiter inside the same token!
            bool has_delim_ahead = false;
            for (size_t k = i + 1; k < piece.size(); ++k) {
                if (!is_json_ws(piece[k])) {
                    has_delim_ahead = (piece[k] == ',' || piece[k] == '}' || piece[k] == ']');
                    break;
                }
            }
            if (has_delim_ahead) continue;
        }

        const bool was_num_prim = (!st.empty() && st.back().phase == Frame::Phase::PRIMITIVE_ACTIVE &&
                                   st.back().spec &&
                                   (st.back().spec->kind == SchemaValueSpec::Kind::NUMBER ||
                                    st.back().spec->kind == SchemaValueSpec::Kind::INTEGER));
        if (!try_apply_char(st, out_auto_suffix, piece[i])) return false;

        if (i + 1 < piece.size() && (st.empty() || st.back().phase == Frame::Phase::ENTER ||
                                      st.back().phase == Frame::Phase::OBJ_FIELD_PREFIX ||
                                      st.back().phase == Frame::Phase::OBJ_AFTER_FIELD ||
                                      st.back().phase == Frame::Phase::ARR_ELEM_VALUE ||
                                      st.back().phase == Frame::Phase::TOOL_ARGS_VALUE)) {
            const bool delim_done = was_num_prim && (piece[i] == ',' || piece[i] == '}' || piece[i] == ']');
            return consume_post_value_tail(i + 1, delim_done);
        }
    }
    return true;
}

bool JumpAheadJsonDecoder::select_next_value_token(
    const float* logits,
    uint32_t vocab_size,
    float temperature,
    uint32_t rng_step,
    uint32_t& out_token_id
) {
    if (finished_ || !tokenizer_ || vocab_size == 0) return false;

    struct CandScore {
        uint32_t id;
        float logit;
    };
    constexpr size_t kMaxCands = 16;
    const size_t need_k = (temperature <= 1e-5f) ? 1 : kMaxCands;
    CandScore valid[kMaxCands + 1];
    size_t valid_n = 0;

    auto insert_valid = [&](uint32_t id, float lv) noexcept {
        size_t pos = valid_n;
        while (pos > 0 && valid[pos - 1].logit < lv) {
            if (pos < kMaxCands + 1) valid[pos] = valid[pos - 1];
            --pos;
        }
        if (pos < need_k) {
            valid[pos] = CandScore{id, lv};
            if (valid_n < need_k) ++valid_n;
        }
    };

    // Fast Sparse Candidate Path: when the current FSM state has a precomputed vocab subset
    // (enum, boolean, integer, number, tool name, array delimiter), ONLY inspect those K IDs!
    // Matches the Sparse LM Head (`matvec_rows`) bit-for-bit with 0 heap allocations.
    const uint32_t* sparse_ids = nullptr;
    uint32_t sparse_cnt = 0;
    if (sparse_candidate_tokens(sparse_ids, sparse_cnt)) {
        for (uint32_t k = 0; k < sparse_cnt; ++k) {
            const uint32_t id = sparse_ids[k];
            if (id >= vocab_size) continue;
            const float lv = logits[id];
            if (valid_n >= need_k && lv <= valid[valid_n - 1].logit) continue;
            const std::string& piece = tokenizer_->decode_token(id);
            if (piece.empty()) continue;
            probe_stack_.copy_from(stack_);
            probe_suffix_.clear();
            if (try_apply_piece(probe_stack_, probe_suffix_, piece)) {
                insert_valid(id, lv);
            }
        }
    } else {
        // Fast O(V) Top-64 scan first (200x faster than full O(V log V) sort on 151k-248k vocabs!)
        constexpr size_t kFastTopK = 64;
        std::pair<float, uint32_t> top_buf[kFastTopK];
        size_t top_n = 0;
        float min_top = -1e38f;
        size_t min_idx = 0;
        for (uint32_t id = 0; id < vocab_size; ++id) {
            const float lv = logits[id];
            if (top_n < kFastTopK) {
                top_buf[top_n] = {lv, id};
                if (lv < min_top || top_n == 0) { min_top = lv; min_idx = top_n; }
                ++top_n;
            } else if (lv > min_top) {
                top_buf[min_idx] = {lv, id};
                min_top = top_buf[0].first;
                min_idx = 0;
                for (size_t j = 1; j < kFastTopK; ++j) {
                    if (top_buf[j].first < min_top) { min_top = top_buf[j].first; min_idx = j; }
                }
            }
        }
        std::sort(top_buf, top_buf + top_n, [](const auto& a, const auto& b) { return a.first > b.first; });

        for (size_t i = 0; i < top_n; ++i) {
            const uint32_t id = top_buf[i].second;
            const std::string& piece = tokenizer_->decode_token(id);
            if (piece.empty()) continue;
            probe_stack_.copy_from(stack_);
            probe_suffix_.clear();
            if (try_apply_piece(probe_stack_, probe_suffix_, piece)) {
                valid[valid_n++] = CandScore{id, top_buf[i].first};
                if (valid_n >= need_k) break;
            }
        }

        // Fallback linear O(V) scan only if top-64 didn't satisfy need_k (no full vocab sort!)
        if (valid_n < need_k) {
            valid_n = 0;
            for (uint32_t id = 0; id < vocab_size; ++id) {
                const float lv = logits[id];
                if (valid_n >= need_k && lv <= valid[valid_n - 1].logit) continue;
                const std::string& piece = tokenizer_->decode_token(id);
                if (piece.empty()) continue;
                probe_stack_.copy_from(stack_);
                probe_suffix_.clear();
                if (try_apply_piece(probe_stack_, probe_suffix_, piece)) {
                    insert_valid(id, lv);
                }
            }
        }
    }

    if (valid_n == 0) return false;

    size_t chosen = 0;
    if (temperature > 1e-5f && valid_n > 1) {
        float max_l = valid[0].logit;
        float sum = 0.0f;
        float probs[kMaxCands];
        for (size_t i = 0; i < valid_n; ++i) {
            probs[i] = std::exp((valid[i].logit - max_l) / temperature);
            sum += probs[i];
        }
        // Deterministic xorshift from rng_step
        uint32_t x = rng_step * 2654435761u + 1013904223u;
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        const float r = (static_cast<float>(x & 0xFFFFFFu) / static_cast<float>(0x1000000u)) * sum;
        float acc = 0.0f;
        for (size_t i = 0; i < valid_n; ++i) {
            acc += probs[i];
            if (r <= acc) { chosen = i; break; }
        }
    }

    out_token_id = valid[chosen].id;
    const std::string& chosen_piece = tokenizer_->decode_token(out_token_id);
    probe_suffix_.clear();
    if (!try_apply_piece(stack_, probe_suffix_, chosen_piece)) return false;
    emitted_json_ += chosen_piece;
    if (!probe_suffix_.empty()) {
        enqueue_literal(probe_suffix_.view());
    }
    advance_deterministic_transitions();
    return true;
}

} // namespace pocketrt
