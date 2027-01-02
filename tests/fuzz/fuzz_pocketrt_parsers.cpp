// PocketRT Parser Fuzz Harness (libFuzzer-compatible + standalone deterministic CI smoke mode)
//
// Build with libFuzzer + ASan/UBSan:
//   clang++ -std=c++20 -O1 -g -fsanitize=fuzzer,address,undefined \
//     -I. -Icore/include -Icore/internal tests/fuzz/fuzz_pocketrt_parsers.cpp \
//     core/runtime/gguf_loader.cpp core/runtime/tokenizer.cpp core/structured/json_schema_fsm.cpp \
//     -o fuzz_pocketrt_parsers
//
// Build standalone smoke runner (no libFuzzer required):
//   clang++ -std=c++20 -O1 -g -DPRT_FUZZ_STANDALONE=1 -fsanitize=address,undefined ...

#include "core/runtime/gguf_loader.hpp"
#include "core/runtime/tokenizer.hpp"
#include "core/structured/json_schema_fsm.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unistd.h>
#include <vector>

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    if (!data || size == 0 || size > (1u << 20)) return 0;
    const uint8_t selector = data[0] % 3u;
    const std::string payload(reinterpret_cast<const char*>(data + 1), size - 1);

    if (selector == 0u) {
        // 1. Strict JSON AST + Jump-Ahead JSON Schema compiler
        pocketrt::JsonNode root;
        (void)pocketrt::parse_json_strict(payload, root);
        pocketrt::Tokenizer tok;
        pocketrt::JumpAheadJsonDecoder fsm;
        (void)fsm.compile_json_schema(payload, tok);
        (void)fsm.compile_tool_catalog(payload, tok);
    } else if (selector == 1u) {
        // 2. Hostile GGUF file parser (mmap + metadata + bounds + quant checks)
        char tmpl[] = "/tmp/prt_fuzz_XXXXXX";
        const int fd = ::mkstemp(tmpl);
        if (fd >= 0) {
            const ssize_t wr = ::write(fd, data + 1, size - 1);
            ::close(fd);
            if (wr == static_cast<ssize_t>(size - 1)) {
                pocketrt::GGUFModelFile gf;
                (void)gf.open_mmap(tmpl);
                gf.close();
            }
            ::unlink(tmpl);
        }
    } else {
        // 3. Tokenizer encode/decode on arbitrary UTF-8 / control-token bytes
        pocketrt::Tokenizer tok;
        auto ids = tok.encode(payload, true);
        if (!ids.empty()) (void)tok.decode_token(ids[0]);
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
    for (int i = 0; i < 600; ++i) {
        const size_t len = 1u + (next_u8() % 200u);
        buf.resize(len);
        buf[0] = static_cast<uint8_t>(i % 3);
        for (size_t j = 1; j < len; ++j) buf[j] = next_u8();
        LLVMFuzzerTestOneInput(buf.data(), buf.size());
    }
    auto mk = []<size_t N>(const char (&a)[N]) { return std::string(a, N - 1); };
    const std::string seeds[] = {
        mk("\x00{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"array\",\"items\":{\"type\":\"object\",\"properties\":{\"x\":{\"type\":\"number\"}}}}}}"),
        std::string("\x00", 1) + std::string(80, '[') + std::string(80, ']'),
        mk("\x01GGUF\x03\x00\x00\x00\xff\xff\xff\xff\x01\x00\x00\x00\xff\xff\xff\xff\x01\x00\x00\x00"),
        mk("\x02<|im_start|>user\n[INST]hello\x00\xff\xfe[/INST]"),
    };
    for (const auto& s : seeds) {
        LLVMFuzzerTestOneInput(reinterpret_cast<const uint8_t*>(s.data()), s.size());
    }
    std::puts("PASS standalone fuzz smoke (604 hostile inputs, 0 crashes).");
    return 0;
}
#endif
