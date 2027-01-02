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
#include <sys/time.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <CoreGraphics/CoreGraphics.h>
#include <ImageIO/ImageIO.h>
#endif

#include <atomic>
#include <chrono>
#include <condition_variable>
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
prt_session_t* g_active_session = nullptr;

void on_signal(int) {
    g_running.store(false, std::memory_order_relaxed);
    if (g_active_session) {
        prt_session_cancel(g_active_session);
    }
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

bool is_loopback_origin(const std::string& origin) {
    return origin.rfind("http://127.0.0.1", 0) == 0 ||
           origin.rfind("http://localhost", 0) == 0 ||
           origin.rfind("http://[::1]", 0) == 0;
}

std::string resolve_cors_header(const std::string& req_origin, const std::string& allowed_origin) {
    if (req_origin.empty()) return "";
    if (!allowed_origin.empty() && (allowed_origin == "*" || req_origin == allowed_origin)) {
        return "Access-Control-Allow-Origin: " + (allowed_origin == "*" ? std::string("*") : req_origin) + "\r\nVary: Origin\r\n";
    }
    if (allowed_origin.empty() && is_loopback_origin(req_origin)) {
        return "Access-Control-Allow-Origin: " + req_origin + "\r\nVary: Origin\r\n";
    }
    return "";
}

bool constant_time_eq(const std::string& a, const std::string& b) noexcept {
    if (a.size() != b.size()) return false;
    unsigned char diff = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        diff |= static_cast<unsigned char>(a[i]) ^ static_cast<unsigned char>(b[i]);
    }
    return diff == 0;
}

void send_http_json(
    int fd,
    int status,
    const char* reason,
    const std::string& body,
    const std::string& cors_hdr = ""
) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status << " " << reason << "\r\n"
        << "Content-Type: application/json; charset=utf-8\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << cors_hdr
        << "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        << "Connection: close\r\n\r\n"
        << body;
    send_all(fd, oss.str());
}

void send_sse_headers(int fd, const std::string& cors_hdr = "") {
    std::string hdr =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n" +
        cors_hdr +
        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        "Connection: close\r\n\r\n";
    send_all(fd, hdr);
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::string auth_bearer;
    std::string origin;
    std::string body;
};

enum class HttpReadStatus {
    OK,
    TOO_LARGE,
    BAD_REQUEST
};

HttpReadStatus read_http_request(int fd, HttpRequest& req) {
    std::string raw;
    raw.reserve(4096);
    char buf[4096];
    size_t hdr_end = std::string::npos;
    size_t content_len = 0;

    while (hdr_end == std::string::npos) {
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) return HttpReadStatus::BAD_REQUEST;
        raw.append(buf, static_cast<size_t>(n));
        if (raw.size() > 64 * 1024) return HttpReadStatus::TOO_LARGE;
        hdr_end = raw.find("\r\n\r\n");
    }

    const std::string hdrs = raw.substr(0, hdr_end);
    const size_t line_end = hdrs.find("\r\n");
    const std::string req_line = hdrs.substr(0, line_end);
    std::istringstream rl(req_line);
    if (!(rl >> req.method >> req.path)) return HttpReadStatus::BAD_REQUEST;

    // Parse Content-Length (case-insensitive, rejecting negative/malformed values)
    size_t pos = (line_end == std::string::npos) ? hdrs.size() : (line_end + 2);
    while (pos < hdrs.size()) {
        size_t next = hdrs.find("\r\n", pos);
        std::string line = hdrs.substr(pos, next == std::string::npos ? std::string::npos : next - pos);
        std::string low = line;
        for (char& c : low) if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        if (low.rfind("content-length:", 0) == 0) {
            const char* p = line.c_str() + 15;
            while (*p == ' ' || *p == '\t') ++p;
            if (*p == '-' || *p < '0' || *p > '9') return HttpReadStatus::BAD_REQUEST;
            char* endp = nullptr;
            unsigned long long parsed = std::strtoull(p, &endp, 10);
            if (endp == p) return HttpReadStatus::BAD_REQUEST;
            if (parsed > 16ULL * 1024ULL * 1024ULL) return HttpReadStatus::TOO_LARGE;
            content_len = static_cast<size_t>(parsed);
        } else if (low.rfind("authorization:", 0) == 0) {
            std::string val = line.substr(14);
            size_t b = 0;
            while (b < val.size() && (val[b] == ' ' || val[b] == '\t')) ++b;
            val.erase(0, b);
            if (val.size() >= 7 && (val.rfind("Bearer ", 0) == 0 || val.rfind("bearer ", 0) == 0)) {
                req.auth_bearer = val.substr(7);
                while (!req.auth_bearer.empty() &&
                       (req.auth_bearer.back() == ' ' || req.auth_bearer.back() == '\t')) {
                    req.auth_bearer.pop_back();
                }
            }
        } else if (low.rfind("origin:", 0) == 0) {
            std::string val = line.substr(7);
            size_t b = 0;
            while (b < val.size() && (val[b] == ' ' || val[b] == '\t')) ++b;
            req.origin = val.substr(b);
        }
        if (next == std::string::npos) break;
        pos = next + 2;
    }

    req.body = raw.substr(hdr_end + 4);
    req.body.reserve(content_len);
    while (req.body.size() < content_len) {
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) return HttpReadStatus::BAD_REQUEST;
        req.body.append(buf, static_cast<size_t>(n));
    }
    if (req.body.size() > content_len) req.body.resize(content_len);
    return HttpReadStatus::OK;
}

std::string basename_of(const std::string& p) {
    const size_t slash = p.find_last_of("/\\");
    return (slash == std::string::npos) ? p : p.substr(slash + 1);
}

struct ServerState {
    prt_engine_t* engine = nullptr;
    prt_session_t* session = nullptr;
    std::string model_id;
    std::string api_key;
    std::string cors_origin;
    size_t max_clients = 8;
    bool has_vision = false;
    bool default_no_think = false;
    bool enable_spec = true;
    std::mutex infer_mu;
    std::atomic<uint64_t> req_seq{1};
    std::mutex clients_mu;
    std::condition_variable clients_cv;
    size_t active_clients = 0;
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

struct DecodedRgbaImage {
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<uint8_t> rgba;
};

bool base64_decode_bytes(const std::string& b64, std::vector<uint8_t>& out) {
    static const int8_t kLut[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };
    out.clear();
    out.reserve((b64.size() * 3) / 4);
    uint32_t val = 0;
    int valb = -8;
    for (unsigned char c : b64) {
        if (c == ' ' || c == '\n' || c == '\r' || c == '\t') continue;
        int8_t d = kLut[c];
        if (d == -2) break;
        if (d < 0) return false;
        val = (val << 6) | static_cast<uint32_t>(d);
        valb += 6;
        if (valb >= 0) {
            out.push_back(static_cast<uint8_t>((val >> valb) & 0xFFu));
            valb -= 8;
        }
    }
    return !out.empty();
}

bool decode_image_bytes_rgba(const std::vector<uint8_t>& bytes, DecodedRgbaImage& out) {
    if (bytes.size() < 16) return false;
#if defined(__APPLE__)
    CFDataRef cf_data = CFDataCreate(kCFAllocatorDefault, bytes.data(), static_cast<CFIndex>(bytes.size()));
    if (cf_data) {
        CGImageSourceRef src = CGImageSourceCreateWithData(cf_data, nullptr);
        CFRelease(cf_data);
        if (src) {
            CGImageRef cg = CGImageSourceCreateImageAtIndex(src, 0, nullptr);
            CFRelease(src);
            if (cg) {
                const size_t w = CGImageGetWidth(cg);
                const size_t h = CGImageGetHeight(cg);
                if (w > 0 && h > 0 && w <= 4096 && h <= 4096 && (w * h) <= 16777216ULL) {
                    out.width = static_cast<uint32_t>(w);
                    out.height = static_cast<uint32_t>(h);
                    out.rgba.assign(w * h * 4, 0);
                    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
                    CGContextRef ctx = CGBitmapContextCreate(
                        out.rgba.data(), w, h, 8, w * 4, cs,
                        static_cast<uint32_t>(kCGImageAlphaPremultipliedLast) | static_cast<uint32_t>(kCGBitmapByteOrder32Big)
                    );
                    CGColorSpaceRelease(cs);
                    if (ctx) {
                        CGContextDrawImage(ctx, CGRectMake(0, 0, static_cast<CGFloat>(w), static_cast<CGFloat>(h)), cg);
                        CGContextRelease(ctx);
                        CGImageRelease(cg);
                        return true;
                    }
                }
                CGImageRelease(cg);
            }
        }
    }
#endif
    // Zero-dependency uncompressed 24/32-bit BMP & binary P6 PPM fallback (Linux / portable)
    if (bytes.size() >= 54 && bytes[0] == 'B' && bytes[1] == 'M') {
        auto rd32 = [&](size_t o) -> uint32_t {
            return static_cast<uint32_t>(bytes[o]) | (static_cast<uint32_t>(bytes[o + 1]) << 8) |
                   (static_cast<uint32_t>(bytes[o + 2]) << 16) | (static_cast<uint32_t>(bytes[o + 3]) << 24);
        };
        const uint32_t off = rd32(10);
        const int64_t w = static_cast<int32_t>(rd32(18));
        const int64_t raw_h = static_cast<int32_t>(rd32(22));
        const uint16_t bpp = static_cast<uint16_t>(bytes[28] | (bytes[29] << 8));
        const uint32_t comp = rd32(30);
        const bool top_down = raw_h < 0;
        const int64_t h = top_down ? -raw_h : raw_h;
        const bool comp_ok = (comp == 0u) || (comp == 3u && bpp == 32u);
        if (w > 0 && h > 0 && w <= 8192 && h <= 8192 && comp_ok && (bpp == 24 || bpp == 32)) {
            const size_t row_bytes = ((static_cast<size_t>(w) * (bpp / 8) + 3u) & ~size_t(3u));
            if (off <= bytes.size() && row_bytes * static_cast<size_t>(h) <= bytes.size() - off) {
                out.width = static_cast<uint32_t>(w);
                out.height = static_cast<uint32_t>(h);
                out.rgba.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 4u);
                for (int64_t y = 0; y < h; ++y) {
                    const int64_t sy = top_down ? y : (h - 1 - y);
                    const uint8_t* srow = bytes.data() + off + static_cast<size_t>(sy) * row_bytes;
                    uint8_t* drow = out.rgba.data() + static_cast<size_t>(y) * static_cast<size_t>(w) * 4u;
                    for (int64_t x = 0; x < w; ++x) {
                        const uint8_t* px = srow + static_cast<size_t>(x) * (bpp / 8);
                        drow[x * 4 + 0] = px[2];
                        drow[x * 4 + 1] = px[1];
                        drow[x * 4 + 2] = px[0];
                        drow[x * 4 + 3] = (bpp == 32) ? px[3] : 255u;
                    }
                }
                return true;
            }
        }
    }
    if (bytes[0] == 'P' && bytes[1] == '6') {
        size_t p = 2;
        auto next_tok = [&]() -> int {
            while (p < bytes.size()) {
                if (bytes[p] == '#') { while (p < bytes.size() && bytes[p] != '\n') ++p; }
                else if (bytes[p] <= ' ') { ++p; }
                else break;
            }
            if (p >= bytes.size() || bytes[p] < '0' || bytes[p] > '9') return -1;
            int v = 0;
            while (p < bytes.size() && bytes[p] >= '0' && bytes[p] <= '9') {
                v = v * 10 + (bytes[p++] - '0');
                if (v > 65535) return -1;
            }
            return v;
        };
        const int w = next_tok();
        const int h = next_tok();
        const int mv = next_tok();
        if (w > 0 && h > 0 && w <= 8192 && h <= 8192 && mv == 255 && p < bytes.size() && bytes[p] <= ' ') {
            if (bytes[p] == '\r' && p + 1 < bytes.size() && bytes[p + 1] == '\n') p += 2;
            else ++p;
            const size_t rgb_len = static_cast<size_t>(w) * static_cast<size_t>(h) * 3u;
            if (p <= bytes.size() && rgb_len <= bytes.size() - p) {
                out.width = static_cast<uint32_t>(w);
                out.height = static_cast<uint32_t>(h);
                out.rgba.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 4u);
                const uint8_t* src = bytes.data() + p;
                for (size_t i = 0, n = static_cast<size_t>(w) * static_cast<size_t>(h); i < n; ++i) {
                    out.rgba[i * 4 + 0] = src[i * 3 + 0];
                    out.rgba[i * 4 + 1] = src[i * 3 + 1];
                    out.rgba[i * 4 + 2] = src[i * 3 + 2];
                    out.rgba[i * 4 + 3] = 255u;
                }
                return true;
            }
        }
    }
    return false;
}

bool decode_data_url_image(const std::string& url, DecodedRgbaImage& out) {
    if (url.size() < 20) return false;
    std::string pfx = url.substr(0, 11);
    for (char& c : pfx) if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    if (pfx != "data:image/") return false;
    const size_t comma = url.find(',');
    if (comma == std::string::npos || comma + 1 >= url.size()) return false;
    std::vector<uint8_t> raw;
    if (!base64_decode_bytes(url.substr(comma + 1), raw)) return false;
    return decode_image_bytes_rgba(raw, out);
}

std::string format_messages_auto(
    const prt_engine_t* engine,
    const pocketrt::JsonNode& msgs,
    bool no_think,
    std::vector<DecodedRgbaImage>& out_images,
    std::string& out_error
) {
    out_error.clear();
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
                    if (part.kind != pocketrt::JsonNode::Kind::OBJECT) continue;
                    const std::string ptype = part.get_str("type");
                    if (ptype == "text") {
                        if (!content.empty()) content += "\n";
                        content += part.get_str("text");
                    } else if (ptype == "image_url") {
                        std::string url_str;
                        if (const auto* iu = part.find("image_url")) {
                            if (iu->kind == pocketrt::JsonNode::Kind::OBJECT) {
                                url_str = iu->get_str("url");
                            } else if (iu->kind == pocketrt::JsonNode::Kind::STRING) {
                                url_str = iu->str_val;
                            }
                        }
                        DecodedRgbaImage img;
                        if (url_str.empty() || !decode_data_url_image(url_str, img)) {
                            out_error = "Invalid or unsupported image_url (expected data:image/...;base64,...)";
                            return std::string();
                        }
                        out_images.push_back(std::move(img));
                        if (!content.empty()) content += "\n";
                        content += "<image>";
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
    timeval tv {};
    tv.tv_sec = 60;
    tv.tv_usec = 0;
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

    HttpRequest req;
    const HttpReadStatus rstat = read_http_request(fd, req);
    if (rstat != HttpReadStatus::OK) {
        if (rstat == HttpReadStatus::TOO_LARGE) {
            send_http_json(fd, 413, "Payload Too Large", "{\"error\":{\"message\":\"Payload too large (max 16 MB)\"}}");
        }
        ::close(fd);
        return;
    }
    const std::string cors_hdr = resolve_cors_header(req.origin, st.cors_origin);
    if (req.method == "OPTIONS") {
        send_http_json(fd, 200, "OK", "{}", cors_hdr);
        ::close(fd);
        return;
    }
    if (!st.api_key.empty() && !constant_time_eq(req.auth_bearer, st.api_key)) {
        send_http_json(fd, 401, "Unauthorized",
                       "{\"error\":{\"message\":\"Missing or invalid Authorization: Bearer token\"}}",
                       cors_hdr);
        ::close(fd);
        return;
    }

    if (req.method == "GET" && (req.path == "/health" || req.path == "/")) {
        prt_memory_stats_t ms {};
        uint32_t max_ctx = 0;
        prt_kv_quant_t kvq = PRT_KV_QUANT_Q8_0;
        {
            std::lock_guard<std::mutex> lk(st.infer_mu);
            prt_engine_get_memory_stats(st.engine, &ms);
            max_ctx = prt_session_max_context_tokens(st.session);
            kvq = prt_session_kv_quant(st.session);
        }
        const char* kv_str = (kvq == PRT_KV_QUANT_TURBO3_2ZONE) ? "Turbo3_2Zone"
                           : (kvq == PRT_KV_QUANT_K8V3)         ? "K8V3"
                           : (kvq == PRT_KV_QUANT_TURBO3)       ? "Turbo3"
                           : (kvq == PRT_KV_QUANT_Q4_0)         ? "Q4_0" : "Q8_0";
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

        std::vector<DecodedRgbaImage> decoded_images;
        std::string img_err;
        const std::string prompt = format_messages_auto(st.engine, *msgs, no_think, decoded_images, img_err);
        if (!img_err.empty()) {
            send_http_json(fd, 400, "Bad Request",
                           std::string("{\"error\":{\"message\":\"") + json_escape(img_err) + "\"}}");
            ::close(fd);
            return;
        }
        if (decoded_images.size() > 4) {
            send_http_json(fd, 400, "Bad Request",
                           "{\"error\":{\"message\":\"At most 4 images per request are allowed\"}}",
                           cors_hdr);
            ::close(fd);
            return;
        }
        if (!decoded_images.empty() && !st.has_vision) {
            send_http_json(fd, 400, "Bad Request",
                           "{\"error\":{\"message\":\"Model loaded without --mmproj cannot process image_url\"}}");
            ::close(fd);
            return;
        }
        std::vector<prt_image_view_t> img_views;
        img_views.reserve(decoded_images.size());
        for (const auto& im : decoded_images) {
            prt_image_view_t v {};
            v.format = PRT_PIXEL_RGBA8888;
            v.width = im.width;
            v.height = im.height;
            v.stride_bytes = im.width * 4u;
            v.plane0_data = im.rgba.data();
            img_views.push_back(v);
        }
        const std::string req_id = "chatcmpl-prt-" + std::to_string(st.req_seq.fetch_add(1));
        const int64_t created = static_cast<int64_t>(std::time(nullptr));

        std::lock_guard<std::mutex> lk(st.infer_mu);
        if (!img_views.empty()) {
            prt_session_reset(st.session, false);
        }
        // Do not force-reset KV cache on text turns: SessionImpl automatically reuses the Longest Common Prefix (LCP)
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

        std::vector<char> out_buf(std::max<size_t>(65536, static_cast<size_t>(max_toks) * 16u), '\0');
        size_t out_len = 0;
        prt_perf_metrics_t pm {};

        if (stream) {
            send_sse_headers(fd, cors_hdr);
            StreamCtx sctx { fd, req_id, st.model_id, created, true };
            // Initial role delta
            std::ostringstream init;
            init << "data: {\"id\":\"" << req_id
                 << "\",\"object\":\"chat.completion.chunk\",\"created\":" << created
                 << ",\"model\":\"" << json_escape(st.model_id)
                 << "\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n";
            sctx.ok = send_all(fd, init.str());

            if (!img_views.empty()) {
                (void)prt_session_generate_images(
                    st.session, prompt.c_str(), img_views.data(), img_views.size(), &opts,
                    sse_token_cb, &sctx, out_buf.data(), out_buf.size(), &out_len, &pm
                );
            } else {
                (void)prt_session_generate(
                    st.session, prompt.c_str(), nullptr, &opts,
                    sse_token_cb, &sctx, out_buf.data(), out_buf.size(), &out_len, &pm
                );
            }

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

        const prt_status_t gst = !img_views.empty()
            ? prt_session_generate_images(
                  st.session, prompt.c_str(), img_views.data(), img_views.size(), &opts,
                  nullptr, nullptr, out_buf.data(), out_buf.size(), &out_len, &pm)
            : prt_session_generate(
                  st.session, prompt.c_str(), nullptr, &opts,
                  nullptr, nullptr, out_buf.data(), out_buf.size(), &out_len, &pm);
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
        send_http_json(fd, 200, "OK", resp.str(), cors_hdr);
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
        send_http_json(fd, 200, "OK", resp.str(), cors_hdr);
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
        "  --api-key <token>    Require Authorization: Bearer <token> (or set POCKETRT_API_KEY; required for LAN --host)\n"
        "  --cors-origin <url>  Allowed CORS origin (default: loopback only; no wildcard '*')\n"
        "  --max-clients <n>    Max concurrent HTTP client sockets (default: 8)\n"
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
    bool unsafe_no_auth_lan = false;
    std::string api_key = std::getenv("POCKETRT_API_KEY") ? std::getenv("POCKETRT_API_KEY") : "";
    std::string cors_origin;
    size_t max_clients = 8;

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
            else if (v == "t3_2z" || v == "turbo3_2zone" || v == "TURBO3_2ZONE") kv_quant = PRT_KV_QUANT_TURBO3_2ZONE;
            else if (v == "k8v3" || v == "K8V3") kv_quant = PRT_KV_QUANT_K8V3;
            else kv_quant = PRT_KV_QUANT_AUTO;
        } else if (a == "--backend") {
            std::string v; if (!next_arg(v)) return 1;
            if (v == "metal") backend = PRT_BACKEND_METAL;
            else if (v == "cpu" || v == "neon") backend = PRT_BACKEND_ARM_NEON;
            else if (v == "vulkan") backend = PRT_BACKEND_VULKAN;
            else backend = PRT_BACKEND_AUTO;
        } else if (a == "--no-think") { no_think = true; }
        else if (a == "--no-spec") { enable_spec = false; }
        else if (a == "--api-key") { if (!next_arg(api_key)) return 1; }
        else if (a == "--cors-origin") { if (!next_arg(cors_origin)) return 1; }
        else if (a == "--max-clients") {
            std::string v; if (!next_arg(v)) return 1;
            max_clients = std::clamp<size_t>(std::strtoull(v.c_str(), nullptr, 10), 1u, 64u);
        } else if (a == "--unsafe-no-auth-lan") { unsafe_no_auth_lan = true; }
        else {
            std::fprintf(stderr, "Unknown argument: %s\n", a.c_str());
            return 1;
        }
    }

    if (model_path.empty()) {
        print_usage(argv[0]);
        return 1;
    }
    const bool is_loopback_host = (host == "127.0.0.1" || host == "localhost");
    if (!is_loopback_host && api_key.empty() && !unsafe_no_auth_lan) {
        std::fprintf(
            stderr,
            "ERROR: Refusing to bind non-loopback host '%s' without authentication.\n"
            "       Pass --api-key <secret> (or POCKETRT_API_KEY=<secret>) to protect LAN inference.\n",
            host.c_str()
        );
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
    st.api_key = api_key;
    st.cors_origin = cors_origin;
    st.max_clients = max_clients;
    st.has_vision = !mmproj_path.empty();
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
    g_active_session = st.session;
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
    const char* kv_name = (active_kv == PRT_KV_QUANT_TURBO3_2ZONE) ? "Turbo3_2Zone"
                        : (active_kv == PRT_KV_QUANT_K8V3)         ? "K8V3"
                        : (active_kv == PRT_KV_QUANT_TURBO3)       ? "Turbo3"
                        : (active_kv == PRT_KV_QUANT_Q4_0)         ? "Q4_0" : "Q8_0";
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
        bool reject_busy = false;
        {
            std::lock_guard<std::mutex> lk(st.clients_mu);
            if (st.active_clients >= st.max_clients) {
                reject_busy = true;
            } else {
                ++st.active_clients;
            }
        }
        if (reject_busy) {
            send_http_json(cfd, 503, "Service Unavailable",
                           "{\"error\":{\"message\":\"Server connection limit reached\"}}");
            ::close(cfd);
            continue;
        }
        std::thread([cfd, &st]() {
            handle_client(cfd, st);
            std::lock_guard<std::mutex> lk(st.clients_mu);
            if (--st.active_clients == 0) {
                st.clients_cv.notify_all();
            }
        }).detach();
    }

    prt_session_cancel(st.session);
    {
        std::unique_lock<std::mutex> lk(st.clients_mu);
        st.clients_cv.wait(lk, [&]() { return st.active_clients == 0; });
    }
    g_active_session = nullptr;
    prt_session_destroy(st.session);
    prt_engine_destroy(st.engine);
    return 0;
}
