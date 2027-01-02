// PocketRT Parser & Preprocessor Fuzz Harness (libFuzzer-compatible + standalone deterministic CI smoke mode)
//
// Build with libFuzzer + ASan/UBSan:
//   clang++ -std=c++20 -O1 -g -fsanitize=fuzzer,address,undefined \
//     -I. -Icore/include -Icore/internal tests/fuzz/fuzz_pocketrt_parsers.cpp \
//     core/runtime/gguf_loader.cpp core/runtime/tokenizer.cpp \
//     core/structured/json_schema_fsm.cpp core/vision/image_pipeline.cpp \
//     -o fuzz_pocketrt_parsers
//
// Build standalone smoke runner (no libFuzzer required):
//   clang++ -std=c++20 -O1 -g -DPRT_FUZZ_STANDALONE=1 -fsanitize=address,undefined ...

#include "core/runtime/gguf_loader.hpp"
#include "core/runtime/tokenizer.hpp"
#include "core/structured/json_schema_fsm.hpp"
#include "core/vision/image_pipeline.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unistd.h>
#include <vector>

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    if (!data || size == 0 || size > (1u << 20)) return 0;
    const uint8_t selector = data[0] & 3u;
    const uint8_t* body = data + 1;
    const size_t body_len = size - 1;
    const std::string payload(reinterpret_cast<const char*>(body), body_len);

    if (selector == 0u) {
        // 1. Strict JSON AST + Jump-Ahead JSON Schema compiler + FSM decode stepping
        pocketrt::JsonNode root;
        (void)pocketrt::parse_json_strict(payload, root);
        pocketrt::Tokenizer tok;
        tok.init_fallback_ascii_vocab();
        pocketrt::JumpAheadJsonDecoder fsm;
        if (fsm.compile_json_schema(payload, tok)) {
            (void)fsm.pop_jump_ahead_tokens(true);
            std::vector<float> logits(tok.vocab_size(), 0.0f);
            for (size_t i = 0; i < logits.size() && i < body_len; ++i) {
                logits[i] = static_cast<float>(static_cast<int8_t>(body[i])) * 0.1f;
            }
            for (int step = 0; step < 8 && !fsm.is_finished(); ++step) {
                uint32_t picked = 0;
                if (!fsm.select_next_value_token(logits.data(), tok.vocab_size(), 0.0f, static_cast<uint32_t>(step), picked)) break;
                if (fsm.has_pending_jump_ahead()) (void)fsm.pop_jump_ahead_tokens(true);
            }
        }
        (void)fsm.compile_tool_catalog(payload, tok);
    } else if (selector == 1u) {
        // 2. Hostile GGUF file parser (mmap + metadata + bounds + quant checks)
        char tmpl[] = "/tmp/prt_fuzz_XXXXXX";
        const int fd = ::mkstemp(tmpl);
        if (fd >= 0) {
            const ssize_t wr = ::write(fd, body, body_len);
            ::close(fd);
            if (wr == static_cast<ssize_t>(body_len)) {
                pocketrt::GGUFModelFile gf;
                (void)gf.open_mmap(tmpl);
                gf.close();
            }
            ::unlink(tmpl);
        }
    } else if (selector == 2u) {
        // 3. Tokenizer encode/decode on arbitrary UTF-8 / control-token bytes
        pocketrt::Tokenizer tok;
        tok.init_fallback_ascii_vocab();
        auto ids = tok.encode(payload, true);
        if (!ids.empty()) (void)tok.decode_token(ids[0]);
        (void)tok.decode(ids);
    } else {
        // 4. Hostile image view dimensions, strides & HD slice planner
        if (body_len >= 8) {
            const uint32_t w = (static_cast<uint32_t>(body[0]) | (static_cast<uint32_t>(body[1]) << 8)) % 64u;
            const uint32_t h = (static_cast<uint32_t>(body[2]) | (static_cast<uint32_t>(body[3]) << 8)) % 64u;
            const uint32_t fmt = body[4] % 4u;
            const uint32_t max_side = 8u + (body[5] % 56u);
            const uint32_t max_slices = 1u + (body[6] % 9u);
            (void)pocketrt::plan_dynamic_hd_slices(w, h, 14u, max_slices);
            if (w > 0 && h > 0) {
                const uint32_t bpp = (fmt == PRT_PIXEL_RGB888) ? 3u : ((fmt == PRT_PIXEL_NV12) ? 1u : 4u);
                const size_t need = static_cast<size_t>(w) * h * bpp;
                std::vector<uint8_t> pix(need, body[7]);
                std::vector<uint8_t> uv((fmt == PRT_PIXEL_NV12) ? (static_cast<size_t>((h + 1u) / 2u) * ((w + 1u) & ~1u)) : 0u, body[7]);
                prt_image_view_t view {};
                view.format = static_cast<prt_pixel_format_t>(fmt);
                view.width = w;
                view.height = h;
                view.stride_bytes = w * bpp;
                view.plane0_data = pix.data();
                view.plane1_data = uv.empty() ? nullptr : uv.data();
                view.plane1_stride_bytes = (w + 1u) & ~1u;
                std::vector<uint8_t> owned;
                prt_image_view_t out_v {};
                (void)pocketrt::sanitize_and_clamp_image(view, max_side, owned, out_v);
            }
        }
    }
    return 0;
}

#if defined(PRT_FUZZ_STANDALONE)
int main() {
    uint64_t rng = 0x9E3779B97F4A7C15ULL;
    auto next_u8 = [&]() -> uint8_t {
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        return static_cast<uint8_t>((rng * 2685821657736338717ULL) >> 56);
    };
    std::vector<uint8_t> buf;
    // 1,600 random hostile payloads across all 4 targets
    for (int i = 0; i < 1600; ++i) {
        const size_t len = 1u + (next_u8() % 220u);
        buf.resize(len);
        buf[0] = static_cast<uint8_t>(i & 3);
        for (size_t j = 1; j < len; ++j) buf[j] = next_u8();
        LLVMFuzzerTestOneInput(buf.data(), buf.size());
    }
    // 400 magic-seeded GGUF header & KV mutation fuzz inputs
    for (int i = 0; i < 400; ++i) {
        const size_t len = 25u + (next_u8() % 180u);
        buf.assign(len, 0);
        buf[0] = 1u;
        buf[1] = 'G'; buf[2] = 'G'; buf[3] = 'U'; buf[4] = 'F';
        buf[5] = static_cast<uint8_t>(2 + (i % 3)); // v2/v3/v4
        for (size_t j = 9; j < len; ++j) buf[j] = next_u8();
        LLVMFuzzerTestOneInput(buf.data(), buf.size());
    }
    auto mk = []<size_t N>(const char (&a)[N]) { return std::string(a, N - 1); };
    const std::string seeds[] = {
        mk("\x00{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"array\",\"items\":{\"type\":\"object\",\"properties\":{\"x\":{\"type\":\"number\",\"minimum\":0,\"maximum\":99}}}}}}"),
        mk("\x00{\"type\":\"array\",\"items\":{\"type\":\"string\",\"maxLength\":4},\"maxItems\":0}"),
        mk("\x00{\"type\":\"object\",\"properties\":{\"opt\":{\"type\":[\"string\",\"null\"],\"maxLength\":16},\"req\":{\"type\":[\"number\",\"null\"]},\"flag\":{\"type\":[\"boolean\",\"null\"]}},\"required\":[\"req\"]}"),
        mk("\x00{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"string\"},\"b\":{\"type\":\"integer\"}},\"required\":[]}"),
        mk("\x00{\"type\":[\"string\",\"number\"],\"$ref\":\"#/$defs/x\",\"anyOf\":[{\"type\":\"string\"}]}"),
        mk("\x00[{\"name\":\"pay\",\"parameters\":{\"type\":\"object\",\"properties\":{\"amt\":{\"type\":\"integer\"},\"memo\":{\"type\":[\"string\",\"null\"]}},\"required\":[\"amt\"]}}]"),
        std::string("\x00", 1) + std::string(80, '[') + std::string(80, ']'),
        mk("\x01GGUF\x03\x00\x00\x00\xff\xff\xff\xff\x01\x00\x00\x00\xff\xff\xff\xff\x01\x00\x00\x00"),
        mk("\x02<|im_start|>user\n[INST]hello\x00\xff\xfe\xE9\xBE\x8D\xF0\x9F\x8E\x89[/INST]"),
        mk("\x03\x10\x00\x10\x00\x03\x08\x04\x7f"),
    };
    for (const auto& s : seeds) {
        LLVMFuzzerTestOneInput(reinterpret_cast<const uint8_t*>(s.data()), s.size());
    }
    std::puts("PASS standalone fuzz smoke (2010 hostile inputs across JSON/FSM, GGUF, Tokenizer & Image, 0 crashes).");
    return 0;
}
#endif
