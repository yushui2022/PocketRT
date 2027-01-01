// PocketRT Optional Standalone Local OpenAI-Compatible Server (tools/pocketrt-serve.cpp)
//
// Strictly outside core/ and backends/ so PocketRTCore, PocketRT.xcframework, and
// PocketRT-arm64-v8a.aar remain 100% zero-network & offline-first.
//
// Zero external dependencies: pure POSIX sockets + PocketRT C ABI + core JSON AST parser.
// Supports:
//   GET  /health
//   GET  /v1/models
//   POST /v1/chat/completions  (streaming SSE `stream: true`, non-streaming JSON,
//                               `response_format.json_schema` -> Jump-Ahead FSM,
//                               `--no-think` / `enable_thinking: false`)

#include "pocket_rt.h"
#include "../core/structured/json_schema_fsm.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

std::atomic<bool> g_running{true};
int g_listen_fd = -1;

void on_signal(int) {
    g_running.store(false, std::memory_order_relaxed);
    if (g_listen_fd >= 0) {
        ::shutdown(g_listen_fd, SHUT_RDWR);
        ::close(g_listen_fd);
        g_listen_fd = -1;
    }
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

std::string serialize_json_node(const pocketrt::JsonNode& n) {
    using K = pocketrt::JsonNode::Kind;
    switch (n.kind) {
        case K::NUL:  return "null";
        case K::BOOL: return n.bool_val ? "true" : "false";
        case K::NUMBER: {
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%.12g", n.num_val);
            return buf;
        }
        case K::STRING: return "\"" + json_escape(n.str_val) + "\"";
        case K::ARRAY: {
            std::string r = "[";
            for (size_t i = 0; i < n.arr_items.size(); ++i) {
                if (i) r += ",";
                r += serialize_json_node(n.arr_items[i]);
            }
            r += "]";
            return r;
        }
        case K::OBJECT: {
            std::string r = "{";
            for (size_t i = 0; i < n.obj_fields.size(); ++i) {
                if (i) r += ",";
                r += "\"" + json_escape(n.obj_fields[i].first) + "\":" +
                     serialize_json_node(n.obj_fields[i].second);
            }
            r += "}";
            return r;
        }
    }
    return "null";
}

bool send_all(int fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, data + sent, len - sent, 0);
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool send_all(int fd, const std::string& s) {
    return send_all(fd, s.data(), s.size());
}

void send_http_json(int fd, int status, const char* reason, const std::string& body) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status << " " << reason << "\r\n"
        << "Content-Type: application/json; charset=utf-8\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        << "Connection: close\r\n\r\n"
        << body;
    send_all(fd, oss.str());
}

void send_sse_headers(int fd) {
    static const char kHdr[] =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        "Connection: close\r\n\r\n";
    send_all(fd, kHdr, sizeof(kHdr) - 1);
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::string body;
};

bool read_http_request(int fd, HttpRequest& req) {
    std::string raw;
    raw.reserve(4096);
    char buf[4096];
    size_t hdr_end = std::string::npos;
    size_t content_len = 0;

    while (hdr_end == std::string::npos) {
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) return false;
        raw.append(buf, static_cast<size_t>(n));
        if (raw.size() > 64 * 1024) return false;
        hdr_end = raw.find("\r\n\r\n");
    }

    const std::string hdrs = raw.substr(0, hdr_end);
    const size_t line_end = hdrs.find("\r\n");
    const std::string req_line = hdrs.substr(0, line_end);
    std::istringstream rl(req_line);
    if (!(rl >> req.method >> req.path)) return false;

    // Parse Content-Length (case-insensitive)
    size_t pos = (line_end == std::string::npos) ? hdrs.size() : (line_end + 2);
    while (pos < hdrs.size()) {
        size_t next = hdrs.find("\r\n", pos);
        std::string line = hdrs.substr(pos, next == std::string::npos ? std::string::npos : next - pos);
        std::string low = line;
        for (char& c : low) if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        if (low.rfind("content-length:", 0) == 0) {
            content_len = static_cast<size_t>(std::strtoull(line.c_str() + 15, nullptr, 10));
        }
        if (next == std::string::npos) break;
        pos = next + 2;
    }

    if (content_len > 8 * 1024 * 1024) return false;
    req.body = raw.substr(hdr_end + 4);
    while (req.body.size() < content_len) {
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        req.body.append(buf, static_cast<size_t>(n));
    }
    if (req.body.size() > content_len) req.body.resize(content_len);
    return true;
}

std::string basename_of(const std::string& p) {
    const size_t slash = p.find_last_of("/\\");
    return (slash == std::string::npos) ? p : p.substr(slash + 1);
}

struct ServerState {
    prt_engine_t* engine = nullptr;
    prt_session_t* session = nullptr;
    std::string model_id;
    bool default_no_think = false;
    bool enable_spec = true;
    std::mutex infer_mu;
    std::atomic<uint64_t> req_seq{1};
};

struct StreamCtx {
    int fd = -1;
    std::string req_id;
    std::string model_id;
    int64_t created = 0;
    bool ok = true;
};

bool sse_token_cb(const char* tok_utf8, uint32_t, bool, void* ud) {
    auto* ctx = static_cast<StreamCtx*>(ud);
    if (!ctx || !ctx->ok || !tok_utf8 || tok_utf8[0] == '\0') return true;
    std::ostringstream chunk;
    chunk << "data: {\"id\":\"" << ctx->req_id
          << "\",\"object\":\"chat.completion.chunk\",\"created\":" << ctx->created
          << ",\"model\":\"" << json_escape(ctx->model_id)
          << "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\""
          << json_escape(tok_utf8) << "\"},\"finish_reason\":null}]}\n\n";
    if (!send_all(ctx->fd, chunk.str())) {
        ctx->ok = false;
        return false; // Client disconnected -> atomically cancel generation!
    }
    return true;
}

std::string format_messages_auto(const prt_engine_t* engine, const pocketrt::JsonNode& msgs, bool no_think) {
    std::vector<std::string> roles;
    std::vector<std::string> contents;
    roles.reserve(msgs.arr_items.size());
    contents.reserve(msgs.arr_items.size());
    for (const auto& m : msgs.arr_items) {
        if (m.kind != pocketrt::JsonNode::Kind::OBJECT) continue;
        std::string content;
        if (const auto* cn = m.find("content")) {
            if (cn->kind == pocketrt::JsonNode::Kind::STRING) {
                content = cn->str_val;
            } else if (cn->kind == pocketrt::JsonNode::Kind::ARRAY) {
                for (const auto& part : cn->arr_items) {
                    if (part.kind == pocketrt::JsonNode::Kind::OBJECT &&
                        part.get_str("type") == "text") {
                        if (!content.empty()) content += "\n";
                        content += part.get_str("text");
                    }
                }
            }
        }
        roles.push_back(m.get_str("role", "user"));
        contents.push_back(std::move(content));
    }
    std::vector<prt_chat_message_t> c_msgs(roles.size());
    for (size_t i = 0; i < roles.size(); ++i) {
        c_msgs[i].role = roles[i].c_str();
        c_msgs[i].content = contents[i].c_str();
    }
    size_t need = 0;
    if (prt_format_chat_prompt(
            engine, PRT_CHAT_TEMPLATE_AUTO,
            c_msgs.empty() ? nullptr : c_msgs.data(), c_msgs.size(),
            /*add_generation_prompt=*/true, /*enable_thinking=*/!no_think,
            nullptr, 0, &need) != PRT_OK) {
        return std::string();
    }
    std::string out(need, '\0');
    (void)prt_format_chat_prompt(
        engine, PRT_CHAT_TEMPLATE_AUTO,
        c_msgs.empty() ? nullptr : c_msgs.data(), c_msgs.size(),
        /*add_generation_prompt=*/true, /*enable_thinking=*/!no_think,
        out.empty() ? nullptr : &out[0], out.size() + 1, &need
    );
    return out;
}

void handle_client(int fd, ServerState& st) {
    HttpRequest req;
    if (!read_http_request(fd, req)) {
        ::close(fd);
        return;
    }
    if (req.method == "OPTIONS") {
        send_http_json(fd, 200, "OK", "{}");
        ::close(fd);
        return;
    }

    if (req.method == "GET" && (req.path == "/health" || req.path == "/")) {
        prt_memory_stats_t ms {};
        prt_engine_get_memory_stats(st.engine, &ms);
        const uint32_t max_ctx = prt_session_max_context_tokens(st.session);
        const prt_kv_quant_t kvq = prt_session_kv_quant(st.session);
        const char* kv_str = (kvq == PRT_KV_QUANT_K8V3)   ? "K8V3"
                           : (kvq == PRT_KV_QUANT_TURBO3) ? "Turbo3"
                           : (kvq == PRT_KV_QUANT_Q4_0)   ? "Q4_0" : "Q8_0";
        char body[512];
        std::snprintf(
            body, sizeof(body),
            "{\"status\":\"ok\",\"engine\":\"PocketRT\",\"version\":\"%s\",\"model\":\"%s\","
            "\"max_context\":%u,\"kv_quant\":\"%s\",\"dirty_ram_mb\":%.1f,\"mmap_weight_mb\":%.1f}",
            prt_version_string(), json_escape(st.model_id).c_str(), max_ctx, kv_str,
            ms.os_phys_footprint_bytes / (1024.0 * 1024.0),
            ms.mmap_clean_weight_bytes / (1024.0 * 1024.0)
        );
        send_http_json(fd, 200, "OK", body);
        ::close(fd);
        return;
    }

    if (req.method == "GET" && req.path == "/v1/models") {
        const int64_t now = static_cast<int64_t>(std::time(nullptr));
        std::ostringstream oss;
        oss << "{\"object\":\"list\",\"data\":[{\"id\":\"" << json_escape(st.model_id)
            << "\",\"object\":\"model\",\"created\":" << now
            << ",\"owned_by\":\"pocketrt\"}]}";
        send_http_json(fd, 200, "OK", oss.str());
        ::close(fd);
        return;
    }

    if (req.method == "POST" && req.path == "/v1/chat/completions") {
        pocketrt::JsonNode body_json;
        if (!pocketrt::parse_json_strict(req.body, body_json) ||
            body_json.kind != pocketrt::JsonNode::Kind::OBJECT) {
            send_http_json(fd, 400, "Bad Request", "{\"error\":{\"message\":\"Invalid JSON body\"}}");
            ::close(fd);
            return;
        }
        const auto* msgs = body_json.find("messages");
        if (!msgs || msgs->kind != pocketrt::JsonNode::Kind::ARRAY || msgs->arr_items.empty()) {
            send_http_json(fd, 400, "Bad Request", "{\"error\":{\"message\":\"Missing messages array\"}}");
            ::close(fd);
            return;
        }

        const bool stream = body_json.find("stream") && body_json.find("stream")->bool_val;
        const uint32_t max_toks = static_cast<uint32_t>(
            std::max<int64_t>(1, std::min<int64_t>(4096, body_json.get_int("max_tokens", 256)))
        );
        float temp = 0.0f;
        if (const auto* tn = body_json.find("temperature"); tn && tn->kind == pocketrt::JsonNode::Kind::NUMBER) {
            temp = static_cast<float>(tn->num_val);
        }
        int32_t seed = static_cast<int32_t>(body_json.get_int("seed", 42));
        bool no_think = st.default_no_think;
        if (const auto* et = body_json.find("enable_thinking"); et && et->kind == pocketrt::JsonNode::Kind::BOOL) {
            no_think = !et->bool_val;
        }

        std::string schema_str;
        if (const auto* rf = body_json.find("response_format"); rf && rf->kind == pocketrt::JsonNode::Kind::OBJECT) {
            const std::string rtype = rf->get_str("type");
            if (rtype == "json_schema") {
                if (const auto* js = rf->find("json_schema"); js && js->kind == pocketrt::JsonNode::Kind::OBJECT) {
                    if (const auto* sc = js->find("schema")) {
                        schema_str = serialize_json_node(*sc);
                    }
                }
            }
        }

        const std::string prompt = format_messages_auto(st.engine, *msgs, no_think);
        const std::string req_id = "chatcmpl-prt-" + std::to_string(st.req_seq.fetch_add(1));
        const int64_t created = static_cast<int64_t>(std::time(nullptr));

        std::lock_guard<std::mutex> lk(st.infer_mu);
        // Do not force-reset KV cache here: SessionImpl automatically reuses the Longest Common Prefix (LCP)
        // across multi-turn / shared-system-prompt OpenAI requests, and resets cleanly when prompts diverge.
        prt_session_clear_cancel(st.session);

        prt_generation_options_t opts = prt_default_generation_options();
        opts.max_new_tokens = max_toks;
        opts.temperature = temp;
        opts.seed = seed;
        if (const auto* tk = body_json.find("top_k"); tk && tk->kind == pocketrt::JsonNode::Kind::NUMBER) {
            opts.top_k = static_cast<uint32_t>(std::max<int64_t>(0, static_cast<int64_t>(tk->num_val)));
        }
        if (const auto* tp = body_json.find("top_p"); tp && tp->kind == pocketrt::JsonNode::Kind::NUMBER) {
            opts.top_p = static_cast<float>(tp->num_val);
        }
        if (const auto* mp = body_json.find("min_p"); mp && mp->kind == pocketrt::JsonNode::Kind::NUMBER) {
            opts.min_p = static_cast<float>(mp->num_val);
        }
        if (const auto* rp = body_json.find("repetition_penalty"); rp && rp->kind == pocketrt::JsonNode::Kind::NUMBER) {
            opts.repeat_penalty = static_cast<float>(rp->num_val);
        } else if (const auto* rp2 = body_json.find("repeat_penalty"); rp2 && rp2->kind == pocketrt::JsonNode::Kind::NUMBER) {
            opts.repeat_penalty = static_cast<float>(rp2->num_val);
        }
        if (const auto* rn = body_json.find("penalty_last_n"); rn && rn->kind == pocketrt::JsonNode::Kind::NUMBER) {
            opts.penalty_last_n = static_cast<uint32_t>(std::max<int64_t>(0, static_cast<int64_t>(rn->num_val)));
        } else if (const auto* rn2 = body_json.find("repeat_last_n"); rn2 && rn2->kind == pocketrt::JsonNode::Kind::NUMBER) {
            opts.penalty_last_n = static_cast<uint32_t>(std::max<int64_t>(0, static_cast<int64_t>(rn2->num_val)));
        }
        opts.enable_speculative_decode = st.enable_spec && schema_str.empty();
        if (!schema_str.empty()) {
            opts.json_schema = schema_str.c_str();
            opts.enable_jump_ahead_fsm = true;
        }

        std::vector<char> out_buf(65536, '\0');
        size_t out_len = 0;
        prt_perf_metrics_t pm {};

        if (stream) {
            send_sse_headers(fd);
            StreamCtx sctx { fd, req_id, st.model_id, created, true };
            // Initial role delta
            std::ostringstream init;
            init << "data: {\"id\":\"" << req_id
                 << "\",\"object\":\"chat.completion.chunk\",\"created\":" << created
                 << ",\"model\":\"" << json_escape(st.model_id)
                 << "\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n";
            sctx.ok = send_all(fd, init.str());

            (void)prt_session_generate(
                st.session, prompt.c_str(), nullptr, &opts,
                sse_token_cb, &sctx, out_buf.data(), out_buf.size(), &out_len, &pm
            );

            if (sctx.ok) {
                std::ostringstream fin;
                fin << "data: {\"id\":\"" << req_id
                    << "\",\"object\":\"chat.completion.chunk\",\"created\":" << created
                    << ",\"model\":\"" << json_escape(st.model_id)
                    << "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n"
                    << "data: [DONE]\n\n";
                send_all(fd, fin.str());
            }
            ::close(fd);
            return;
        }

        const prt_status_t gst = prt_session_generate(
            st.session, prompt.c_str(), nullptr, &opts,
            nullptr, nullptr, out_buf.data(), out_buf.size(), &out_len, &pm
        );
        if (gst != PRT_OK) {
            send_http_json(fd, 500, "Internal Server Error",
                           std::string("{\"error\":{\"message\":\"") + prt_status_message(gst) + "\"}}");
            ::close(fd);
            return;
        }

        prt_memory_stats_t ms {};
        prt_engine_get_memory_stats(st.engine, &ms);
        const std::string reply(out_buf.data(), out_len);

        std::ostringstream resp;
        resp << "{\"id\":\"" << req_id
             << "\",\"object\":\"chat.completion\",\"created\":" << created
             << ",\"model\":\"" << json_escape(st.model_id)
             << "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\""
             << json_escape(reply) << "\"},\"finish_reason\":\"stop\"}],"
             << "\"usage\":{\"prompt_tokens\":" << pm.prompt_tokens
             << ",\"completion_tokens\":" << pm.generated_tokens_total
             << ",\"total_tokens\":" << (pm.prompt_tokens + pm.generated_tokens_total) << "},"
             << "\"timings\":{\"prefill_ms\":" << pm.prefill_ms
             << ",\"decode_ms\":" << pm.decode_ms
             << ",\"effective_tokens_per_sec\":" << pm.effective_tokens_per_sec
             << ",\"jump_ahead_tokens\":" << pm.jump_ahead_tokens_fast
             << ",\"speculative_accepted\":" << pm.speculative_tokens_accepted
             << ",\"dirty_ram_mb\":" << (ms.os_phys_footprint_bytes / (1024.0 * 1024.0))
             << ",\"decode_heap_alloc_count\":" << ms.decode_heap_alloc_count << "}}";
        send_http_json(fd, 200, "OK", resp.str());
        ::close(fd);
        return;
    }

    if (req.method == "POST" && req.path == "/v1/embeddings") {
        pocketrt::JsonNode body_json;
        if (!pocketrt::parse_json_strict(req.body, body_json) ||
            body_json.kind != pocketrt::JsonNode::Kind::OBJECT) {
            send_http_json(fd, 400, "Bad Request", "{\"error\":{\"message\":\"Invalid JSON body\"}}");
            ::close(fd);
            return;
        }
        const auto* inp = body_json.find("input");
        std::vector<std::string> texts;
        if (inp && inp->kind == pocketrt::JsonNode::Kind::STRING) {
            texts.push_back(inp->str_val);
        } else if (inp && inp->kind == pocketrt::JsonNode::Kind::ARRAY) {
            for (const auto& item : inp->arr_items) {
                if (item.kind != pocketrt::JsonNode::Kind::STRING) {
                    send_http_json(fd, 400, "Bad Request", "{\"error\":{\"message\":\"input array items must be strings\"}}");
                    ::close(fd);
                    return;
                }
                texts.push_back(item.str_val);
            }
        }
        if (texts.empty()) {
            send_http_json(fd, 400, "Bad Request", "{\"error\":{\"message\":\"Missing or empty input\"}}");
            ::close(fd);
            return;
        }

        prt_pooling_type_t pool = PRT_POOLING_AUTO;
        const std::string pool_str = body_json.get_str("pooling", "auto");
        if (pool_str == "mean") pool = PRT_POOLING_MEAN;
        else if (pool_str == "cls") pool = PRT_POOLING_CLS;
        else if (pool_str == "last") pool = PRT_POOLING_LAST;

        const uint32_t dim = prt_engine_embedding_dim(st.engine);
        std::vector<float> emb(dim, 0.0f);
        uint32_t total_toks = 0;

        std::lock_guard<std::mutex> lk(st.infer_mu);
        prt_session_clear_cancel(st.session);

        std::ostringstream resp;
        resp << "{\"object\":\"list\",\"data\":[";
        for (size_t idx = 0; idx < texts.size(); ++idx) {
            uint32_t ptoks = 0;
            const prt_status_t est = prt_session_embed_text(
                st.session, texts[idx].c_str(), pool, /*l2_normalize=*/true,
                emb.data(), emb.size(), &ptoks
            );
            if (est != PRT_OK) {
                send_http_json(fd, 500, "Internal Server Error",
                               std::string("{\"error\":{\"message\":\"") + prt_status_message(est) + "\"}}");
                ::close(fd);
                return;
            }
            total_toks += ptoks;
            if (idx > 0) resp << ',';
            resp << "{\"object\":\"embedding\",\"index\":" << idx << ",\"embedding\":[";
            char num_buf[32];
            for (uint32_t d = 0; d < dim; ++d) {
                if (d > 0) resp << ',';
                std::snprintf(num_buf, sizeof(num_buf), "%.7g", emb[d]);
                resp << num_buf;
            }
            resp << "]}";
        }
        resp << "],\"model\":\"" << json_escape(st.model_id)
             << "\",\"usage\":{\"prompt_tokens\":" << total_toks
             << ",\"total_tokens\":" << total_toks << "}}";
        send_http_json(fd, 200, "OK", resp.str());
        ::close(fd);
        return;
    }

    send_http_json(fd, 404, "Not Found", "{\"error\":{\"message\":\"Endpoint not found\"}}");
    ::close(fd);
}

void print_usage(const char* argv0) {
    std::printf(
        "PocketRT Local OpenAI-Compatible Server v%s (zero-dependency standalone CLI)\n"
        "Usage: %s --model <model.gguf> [options]\n\n"
        "Options:\n"
        "  --model <path>       Path to local GGUF model (required)\n"
        "  --mmproj <path>      Optional vision mmproj GGUF path\n"
        "  --host <ip>          Bind address (default: 127.0.0.1)\n"
        "  --port <port>        Listen port (default: 8080)\n"
        "  --ctx <tokens>       Context window up to 131072 / 128K (default: 0 = auto)\n"
        "  --kv <auto|q8|q4|t3|k8v3> KV cache quant: auto, q8, q4, turbo3/t3, k8v3 (default: auto)\n"
        "  --backend <mode>     auto | metal | cpu | vulkan (default: auto)\n"
        "  --threads <n>        CPU thread count (default: 0 = auto)\n"
        "  --no-think           Default to skipping <think> reasoning tags\n"
        "  --no-spec            Disable lossless speculative decoding\n"
        "  --version            Print PocketRT version\n",
        prt_version_string(), argv0
    );
}

} // namespace

int main(int argc, char** argv) {
    std::string model_path;
    std::string mmproj_path;
    std::string host = "127.0.0.1";
    int port = 8080;
    uint32_t ctx = 0;
    uint32_t threads = 0;
    prt_kv_quant_t kv_quant = PRT_KV_QUANT_AUTO;
    prt_backend_type_t backend = PRT_BACKEND_AUTO;
    bool no_think = false;
    bool enable_spec = true;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next_arg = [&](std::string& dst) -> bool {
            if (i + 1 >= argc) return false;
            dst = argv[++i];
            return true;
        };
        if (a == "--help" || a == "-h") { print_usage(argv[0]); return 0; }
        if (a == "--version") { std::printf("pocketrt-serve %s\n", prt_version_string()); return 0; }
        if (a == "--model" || a == "-m") { if (!next_arg(model_path)) return 1; }
        else if (a == "--mmproj") { if (!next_arg(mmproj_path)) return 1; }
        else if (a == "--host") { if (!next_arg(host)) return 1; }
        else if (a == "--port" || a == "-p") { std::string v; if (!next_arg(v)) return 1; port = std::atoi(v.c_str()); }
        else if (a == "--ctx" || a == "-c") { std::string v; if (!next_arg(v)) return 1; ctx = static_cast<uint32_t>(std::strtoul(v.c_str(), nullptr, 10)); }
        else if (a == "--threads" || a == "-t") { std::string v; if (!next_arg(v)) return 1; threads = static_cast<uint32_t>(std::strtoul(v.c_str(), nullptr, 10)); }
        else if (a == "--kv") {
            std::string v; if (!next_arg(v)) return 1;
            if (v == "q8" || v == "Q8_0") kv_quant = PRT_KV_QUANT_Q8_0;
            else if (v == "q4" || v == "Q4_0") kv_quant = PRT_KV_QUANT_Q4_0;
            else if (v == "t3" || v == "T3" || v == "turbo3" || v == "TURBO3") kv_quant = PRT_KV_QUANT_TURBO3;
            else if (v == "k8v3" || v == "K8V3") kv_quant = PRT_KV_QUANT_K8V3;
            else kv_quant = PRT_KV_QUANT_AUTO;
        } else if (a == "--backend") {
            std::string v; if (!next_arg(v)) return 1;
            if (v == "metal") backend = PRT_BACKEND_METAL;
            else if (v == "cpu" || v == "neon") backend = PRT_BACKEND_KLEIDIAI_CPU;
            else if (v == "vulkan") backend = PRT_BACKEND_VULKAN;
            else backend = PRT_BACKEND_AUTO;
        } else if (a == "--no-think") { no_think = true; }
        else if (a == "--no-spec") { enable_spec = false; }
        else {
            std::fprintf(stderr, "Unknown argument: %s\n", a.c_str());
            return 1;
        }
    }

    if (model_path.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    prt_engine_config_t cfg = prt_default_engine_config();
    cfg.backend = backend;
    cfg.max_context_tokens = ctx;
    cfg.num_threads = threads;
    cfg.kv_quant = kv_quant;
    if (!mmproj_path.empty()) cfg.mmproj_gguf_path = mmproj_path.c_str();

    std::printf("==> Loading %s ...\n", model_path.c_str());
    auto t0 = std::chrono::steady_clock::now();
    ServerState st;
    st.model_id = basename_of(model_path);
    st.default_no_think = no_think;
    st.enable_spec = enable_spec;

    prt_status_t cr = prt_engine_create(model_path.c_str(), &cfg, &st.engine);
    if (cr != PRT_OK || !st.engine) {
        std::fprintf(stderr, "ERROR: prt_engine_create failed (%d: %s)\n", (int)cr, prt_status_message(cr));
        return 1;
    }
    cr = prt_session_create(st.engine, &st.session);
    if (cr != PRT_OK || !st.session) {
        std::fprintf(stderr, "ERROR: prt_session_create failed (%d)\n", (int)cr);
        prt_engine_destroy(st.engine);
        return 1;
    }
    const double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    prt_memory_stats_t ms {};
    prt_engine_get_memory_stats(st.engine, &ms);

    int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (lfd < 0) {
        std::perror("socket");
        return 1;
    }
    int yes = 1;
    ::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));

    sockaddr_in addr {};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
        std::fprintf(stderr, "ERROR: Invalid host IP '%s'\n", host.c_str());
        ::close(lfd);
        return 1;
    }
    if (::bind(lfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        std::perror("bind");
        ::close(lfd);
        return 1;
    }
    if (::listen(lfd, 16) < 0) {
        std::perror("listen");
        ::close(lfd);
        return 1;
    }

    g_listen_fd = lfd;
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
    std::signal(SIGPIPE, SIG_IGN);

    const prt_kv_quant_t active_kv = prt_session_kv_quant(st.session);
    const char* kv_name = (active_kv == PRT_KV_QUANT_K8V3)   ? "K8V3"
                        : (active_kv == PRT_KV_QUANT_TURBO3) ? "Turbo3"
                        : (active_kv == PRT_KV_QUANT_Q4_0)   ? "Q4_0" : "Q8_0";
    std::printf(
        "PocketRT Serve v%s listening on http://%s:%d\n"
        "  Model   : %s (loaded in %.0f ms | mmap %.1f MB | Dirty %.1f MB)\n"
        "  Context : %u tokens | KV=%s | Backend=%d | Spec=%s | NoThink=%s | Auto-LCP=ON\n"
        "  Routes  : GET /health, GET /v1/models, POST /v1/chat/completions (SSE + JSON Schema FSM)\n",
        prt_version_string(), host.c_str(), port, st.model_id.c_str(), load_ms,
        ms.mmap_clean_weight_bytes / (1024.0 * 1024.0),
        ms.os_phys_footprint_bytes / (1024.0 * 1024.0),
        prt_session_max_context_tokens(st.session),
        kv_name,
        static_cast<int>(prt_engine_active_backend(st.engine)),
        enable_spec ? "ON" : "OFF",
        no_think ? "ON" : "OFF"
    );
    std::fflush(stdout);

    while (g_running.load(std::memory_order_relaxed)) {
        sockaddr_in cli {};
        socklen_t clen = sizeof(cli);
        int cfd = ::accept(lfd, reinterpret_cast<sockaddr*>(&cli), &clen);
        if (cfd < 0) continue;
        std::thread([cfd, &st]() { handle_client(cfd, st); }).detach();
    }

    prt_session_destroy(st.session);
    prt_engine_destroy(st.engine);
    return 0;
}
