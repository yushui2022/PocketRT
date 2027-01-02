#pragma once

// ── 38. External Security & Production Audit Hardening (JSON Completion/Truncation, Hostile head_dim=512, KV Auxiliary Accounting) ──
void test_external_audit_security_and_json_contract_oracle() {
    std::printf("\n[Suite 38] JSON Incomplete/Buffer-Too-Small Contracts, Hostile head_dim=512 GGUF & Auxiliary KV Accounting...\n");

    // 38A. `PRT_ERR_JSON_INCOMPLETE` (-11) on premature `max_new_tokens` cutoff & `PRT_ERR_BUFFER_TOO_SMALL` (-10) on output truncation
    {
        const std::string p = get_tmp_path("pocketrt_json_contract_s38a.gguf");
        CHECK(build_test_multimodal_gguf(p, "qwen3", 64, 128, 2, 32, 256), "s38a build GGUF");

        prt_engine_config_t cfg = prt_default_engine_config();
        cfg.backend = PRT_BACKEND_ARM_NEON;
        cfg.max_context_tokens = 128;
        prt_engine_t* eng = nullptr;
        CHECK(prt_engine_create(p.c_str(), &cfg, &eng) == PRT_OK && eng != nullptr, "s38a engine create");
        prt_session_t* sess = nullptr;
        CHECK(prt_session_create(eng, &sess) == PRT_OK && sess != nullptr, "s38a session create");

        const char* schema = R"({"type":"object","properties":{"merchant":{"type":"string","maxLength":16},"total":{"type":"number"},"currency":{"enum":["CNY","USD"]}},"required":["merchant","total","currency"]})";

        // 1) Constrained JSON generation hitting `max_new_tokens = 2` mid-object MUST return `PRT_ERR_JSON_INCOMPLETE` (never `PRT_OK`!)
        prt_generation_options_t trunc_opts = prt_default_generation_options();
        trunc_opts.max_new_tokens = 2;
        trunc_opts.temperature = 0.0f;
        trunc_opts.json_schema = schema;
        trunc_opts.enable_jump_ahead_fsm = false;
        char jbuf[512] = {0};
        size_t jlen = 0;
        prt_status_t st_inc = prt_session_generate(sess, "Receipt:", nullptr, &trunc_opts, nullptr, nullptr, jbuf, sizeof(jbuf), &jlen, nullptr);
        CHECK(st_inc == PRT_ERR_JSON_INCOMPLETE,
              "Expected PRT_ERR_JSON_INCOMPLETE (-11) on max_new_tokens=2 JSON cutoff, got %d (%s) text=[%s]",
              int(st_inc), prt_status_message(st_inc), jbuf);

        // 2) Full extraction into a too-small 6-byte buffer MUST return `PRT_ERR_BUFFER_TOO_SMALL` (-10), NUL-terminate, and report full required length!
        prt_session_reset(sess, false);
        char tiny_buf[6];
        std::memset(tiny_buf, 'X', sizeof(tiny_buf));
        size_t required_len = 0;
        prt_status_t st_small = prt_extract_json(sess, nullptr, "Receipt:", schema, tiny_buf, sizeof(tiny_buf), &required_len, nullptr);
        CHECK(st_small == PRT_ERR_BUFFER_TOO_SMALL && tiny_buf[5] == '\0' && required_len > sizeof(tiny_buf),
              "Expected PRT_ERR_BUFFER_TOO_SMALL (-10) with required_len > 6, got st=%d len=%zu",
              int(st_small), required_len);

        // 3) 2-pass size probe (`dst = nullptr, cap = 0`) MUST succeed (`PRT_OK`) and report exact byte length!
        prt_chat_message_t msg {"user", "Hello PocketRT buffer contract"};
        size_t probe_len = 0;
        CHECK(prt_format_chat_prompt(eng, PRT_CHAT_TEMPLATE_CHATML, &msg, 1, true, false, nullptr, 0, &probe_len) == PRT_OK &&
              probe_len > 20, "Expected 2-pass nullptr/0 size probe to return PRT_OK");
        char tiny_prompt[8] = {0};
        size_t prompt_len2 = 0;
        CHECK(prt_format_chat_prompt(eng, PRT_CHAT_TEMPLATE_CHATML, &msg, 1, true, false, tiny_prompt, sizeof(tiny_prompt), &prompt_len2) == PRT_ERR_BUFFER_TOO_SMALL &&
              prompt_len2 == probe_len && tiny_prompt[7] == '\0',
              "Expected prt_format_chat_prompt to return PRT_ERR_BUFFER_TOO_SMALL on 8-byte buffer");

        // 4) Deeply nested hostile JSON Schema (> 48 levels) MUST be safely rejected (`PRT_ERR_SCHEMA_INVALID`, 0 stack overflow)
        std::string deep_schema;
        for (int d = 0; d < 64; ++d) deep_schema += "{\"type\":\"object\",\"properties\":{\"x\":";
        deep_schema += "{\"type\":\"number\"}";
        for (int d = 0; d < 64; ++d) deep_schema += "}}";
        prt_session_reset(sess, false);
        prt_status_t st_deep = prt_extract_json(sess, nullptr, "Hi", deep_schema.c_str(), jbuf, sizeof(jbuf), &jlen, nullptr);
        CHECK(st_deep == PRT_ERR_SCHEMA_INVALID, "Expected PRT_ERR_SCHEMA_INVALID on 64-deep schema, got %d", int(st_deep));

        prt_session_destroy(sess);
        prt_engine_destroy(eng);
        ::unlink(p.c_str());
        std::printf("  PASS JSON-Contracts| PRT_ERR_JSON_INCOMPLETE (-11) + PRT_ERR_BUFFER_TOO_SMALL (-10, req=%zu B) + 64-Deep Guard OK\n",
                    required_len);
    }

    // 38B. Hostile GGUF `head_dim = 512` (`apply_interleaved_mrope` `inv_freq[128]` stack guard) & Invalid GQA Ratio Guard
    {
        const std::string p_bad = get_tmp_path("pocketrt_hostile_headdim512_s38b.gguf");
        std::vector<std::string> vocab = {"<pad>", "<bos>", "<eos>", "a"};
        {
            GGUFBuilder b;
            b.add_string("general.architecture", "qwen3vl");
            b.add_string("tokenizer.ggml.model", "spm");
            b.add_string_array("tokenizer.ggml.tokens", vocab);
            b.add_u32("qwen3vl.context_length", 128);
            b.add_u32("qwen3vl.embedding_length", 512);
            b.add_u32("qwen3vl.feed_forward_length", 1024);
            b.add_u32("qwen3vl.block_count", 1);
            b.add_u32("qwen3vl.attention.head_count", 1);
            b.add_u32("qwen3vl.attention.head_count_kv", 1);
            b.add_u32("qwen3vl.attention.key_length", 512); // > 256 limit!
            b.add_u32("qwen3vl.rope.dimension_count", 512); // half_rot = 256 > inv_freq[128]!
            std::vector<float> dummy(512 * 4, 0.1f);
            b.add_tensor("token_embd.weight", TensorType::F32, {512, 4}, dummy.data(), dummy.size() * 4);
            b.add_tensor("output_norm.weight", TensorType::F32, {512}, dummy.data(), 512 * 4);
            b.add_tensor("output.weight", TensorType::F32, {512, 4}, dummy.data(), dummy.size() * 4);
            CHECK(b.write_to_file(p_bad, 4096), "s38b write hostile head_dim=512 GGUF");
        }
        prt_engine_t* bad_eng = nullptr;
        prt_status_t st = prt_engine_create(p_bad.c_str(), nullptr, &bad_eng);
        CHECK(st == PRT_ERR_CORRUPT_GGUF && bad_eng == nullptr,
              "Hostile head_dim=512 GGUF MUST fail cleanly with PRT_ERR_CORRUPT_GGUF, got %d", int(st));
        ::unlink(p_bad.c_str());
        std::printf("  PASS Hostile-GGUF  | head_dim=512 / rope_dims=512 cleanly rejected (PRT_ERR_CORRUPT_GGUF, 0 stack overflow)\n");
    }

    // 38C. Auxiliary KV Pool (`Hot-Ring` + `Quest` + `QSA` + `PLE`) `reserved_bytes()` & `committed_bytes()` Accounting
    {
        QuantizedKVCache kv_plain;
        CHECK(kv_plain.init(4, 1024, 2, 64, PRT_KV_QUANT_TURBO3), "s38c kv_plain init");
        const size_t base_res = kv_plain.reserved_bytes();

        QuantizedKVCache kv;
        CHECK(kv.init(4, 1024, 2, 64, PRT_KV_QUANT_TURBO3_2ZONE), "s38c kv 2zone init");
        CHECK(kv.configure_hot_ring(64, 64), "s38c hot ring");
        const size_t after_hot_quest = kv.reserved_bytes();
        CHECK(after_hot_quest == base_res + kv.raw_hot_mmap_bytes() + kv.raw_quest_mmap_bytes() &&
              after_hot_quest > base_res,
              "Expected reserved_bytes() (%zu) == base (%zu) + Hot (%zu) + Quest (%zu)",
              after_hot_quest, base_res, kv.raw_hot_mmap_bytes(), kv.raw_quest_mmap_bytes());
        CHECK(kv.init_qsa_indexer(2, 1024, 64, 64), "s38c qsa");
        const size_t after_qsa = kv.reserved_bytes();
        CHECK(after_qsa == after_hot_quest + kv.raw_qsa_total_bytes() && after_qsa > after_hot_quest,
              "Expected reserved_bytes() to include exact QSA index slab");
        CHECK(kv.init_ple(3, 128, 3), "s38c ple");
        const size_t after_ple = kv.reserved_bytes();
        CHECK(after_ple == after_qsa + kv.ple_conv_mmap_bytes() && after_ple > after_qsa,
              "Expected reserved_bytes() to include exact PLE state slab");

        std::vector<float> k_in(64ULL * 2 * 64, 0.25f), v_in(64ULL * 2 * 64, -0.15f);
        CHECK(kv.write_kv_batch(0, 0, 64, k_in.data(), v_in.data()), "s38c write kv");
        kv.advance_seq_len(64);
        CHECK(kv.committed_bytes() > 0 && kv.committed_bytes() <= kv.reserved_bytes(),
              "Expected 0 < committed_bytes (%zu) <= reserved_bytes (%zu)",
              kv.committed_bytes(), kv.reserved_bytes());
        std::printf("  PASS KV-Accounting | base=%zu KB -> +Hot/Quest=%zu KB -> +QSA=%zu KB -> +PLE=%zu KB (committed=%zu KB)\n",
                    base_res / 1024, after_hot_quest / 1024, after_qsa / 1024, after_ple / 1024, kv.committed_bytes() / 1024);
    }

    // 38D. Fail-Closed JSON Schema Subset (`PRT_ERR_SCHEMA_INVALID`), `maxItems: 0` & Real `operator new` Probe
    {
        const std::string p = get_tmp_path("pocketrt_schema_heap_s38d.gguf");
        CHECK(build_test_multimodal_gguf(p, "qwen3", 64, 128, 2, 32, 256), "s38d build GGUF");
        EngineImpl eng;
        prt_engine_config_t cfg = prt_default_engine_config();
        cfg.backend = PRT_BACKEND_ARM_NEON;
        cfg.max_context_tokens = 128;
        CHECK(eng.init(p.c_str(), cfg) == PRT_OK, "s38d eng init");

        // 1) Unsupported JSON Schema constructs MUST fail closed (never silently compile to `{}` or drop rules!)
        const char* bad_schemas[] = {
            R"({"type":["string","number"]})",
            R"({"type":["object","null"],"properties":{"a":{"type":"string"}}})",
            R"({"type":"null"})",
            R"({"$ref":"#/$defs/foo","$defs":{"foo":{"type":"string"}}})",
            R"({"anyOf":[{"type":"string"},{"type":"integer"}]})",
            R"({"oneOf":[{"type":"string"},{"type":"boolean"}]})",
            R"({"allOf":[{"type":"object","properties":{"a":{"type":"string"}}}]})",
            R"({"type":"string","pattern":"^[a-z]+$"})",
            R"({"type":"string","maxLength":2048})",
            R"({"type":"array","items":{"type":"string"},"uniqueItems":true})",
            R"({"type":"array","items":{"type":"string"},"minItems":1})",
            R"({"type":"array","items":{"type":"string"},"maxItems":64})",
            R"({"type":"object","properties":{"a":{"type":"string"}},"additionalProperties":true})",
            R"({"type":"object","properties":{"a":{"type":"string"}},"required":["missing"]})",
            R"({"enum":[1,2,3]})",
        };
        JumpAheadJsonDecoder dec;
        for (const char* bs : bad_schemas) {
            CHECK(!dec.compile_json_schema(bs, eng.tokenizer()), "Unsupported schema MUST fail closed: %s", bs);
        }

        // 2) `maxItems: 0` MUST emit exact empty array `[]` (not force `["`!)
        CHECK(dec.compile_json_schema(R"({"type":"array","items":{"type":"string"},"maxItems":0})", eng.tokenizer()),
              "maxItems:0 schema should compile");
        auto empty_arr_toks = dec.pop_jump_ahead_tokens(true);
        CHECK(!empty_arr_toks.empty() && dec.is_finished() && dec.accumulated_json() == "[]",
              "Expected maxItems:0 to emit '[]', got [%s]", dec.accumulated_json().c_str());

        // 3) Decoupled caps: `maxLength: 512` (up to 1024 codepoints) and `maxItems: 32` MUST compile cleanly
        CHECK(dec.compile_json_schema(R"({"type":"array","items":{"type":"string","maxLength":512},"maxItems":32})", eng.tokenizer()),
              "maxLength:512 + maxItems:32 schema should compile");

        // 4) Nullable primitive unions (`["string","null"]`, `["number","null"]`, `["boolean","null"]`, nullable enum),
        //    genuine optional object fields (`required` subset, leading optional, all-optional), AND
        //    cross-BPE-token streaming RFC 3629 UTF-8 + codepoint `maxLength` + split smart-quote rejection!
        {
            const std::string p_u8 = get_tmp_path("pocketrt_utf8_fsm_s38d.gguf");
            // Build a small GGUF with split UTF-8 fragments (龍 = E9 BE 8D, 🎉 = F0 9F 8E 89,
            // invalid UTF-16 surrogate ED A0 80, split smart quote E2 80 9C) plus JSON grammar pieces.
            std::vector<std::string> u8_vocab = {
                "<pad>", "<bos>", "<eos>",
                "{", "}", "[", "]", ":", ",", "\"", " ",
                "n", "u", "l", "null", "true", "false", "0", "1", "2", "5", ".",
                "a", "b", "c", "d", "e", "i", "m", "o", "p", "q", "r", "s", "t", "_",
                "merchant", "total", "note", "opt_a", "req_b", "ok", "CNY", "USD",
                std::string("\xE9\xBE", 2),         // 44: first 2 bytes of 龍 (U+9F8D)
                std::string("\x8D", 1),             // 45: final continuation byte of 龍
                std::string("\xF0\x9F", 2),         // 46: first 2 bytes of 🎉 (U+1F389)
                std::string("\x8E\x89", 2),         // 47: last 2 bytes of 🎉
                std::string("\xED\xA0\x80", 3),     // 48: illegal UTF-16 surrogate U+D800
                std::string("\xE2\x80", 2),         // 49: prefix of U+201C smart quote
                std::string("\x9C", 1),             // 50: final byte completing U+201C “
                std::string("\x94", 1),             // 51: final byte completing U+2014 — (valid em-dash!)
            };
            {
                GGUFBuilder b;
                b.add_string("general.architecture", "qwen3");
                b.add_string("tokenizer.ggml.model", "gpt2");
                b.add_string_array("tokenizer.ggml.tokens", u8_vocab);
                b.add_u32("tokenizer.ggml.bos_token_id", 1);
                b.add_u32("tokenizer.ggml.eos_token_id", 2);
                CHECK(b.write_to_file(p_u8, 4096), "s38d write utf8 vocab GGUF");
            }
            GGUFModelFile u8_gf;
            CHECK(u8_gf.open_mmap(p_u8.c_str()) == PRT_OK, "s38d open utf8 GGUF");
            Tokenizer u8_tok;
            CHECK(u8_tok.load_from_gguf(u8_gf), "s38d load utf8 tokenizer");
            const uint32_t V_u8 = u8_tok.vocab_size();
            auto find_tok = [&](const std::string& piece) -> uint32_t {
                for (uint32_t i = 0; i < V_u8; ++i) {
                    if (u8_tok.decode_token(i) == piece) return i;
                }
                return UINT32_MAX;
            };
            const uint32_t id_quote = find_tok("\"");
            const uint32_t id_comma = find_tok(",");
            const uint32_t id_rbrace = find_tok("}");
            const uint32_t id_null = find_tok("null");
            const uint32_t id_ok = find_tok("ok");
            const uint32_t id_r = find_tok("r");
            const uint32_t id_n = find_tok("n");
            const uint32_t id_a = find_tok("a");
            const uint32_t id_5 = find_tok("5");
            const uint32_t id_dragon0 = 44u, id_dragon1 = 45u;
            const uint32_t id_party0 = 46u, id_party1 = 47u;
            const uint32_t id_surr = 48u, id_sq0 = 49u, id_sq_bad = 50u, id_emdash = 51u;
            CHECK(id_quote != UINT32_MAX && id_comma != UINT32_MAX && id_rbrace != UINT32_MAX && id_null != UINT32_MAX,
                  "s38d utf8 vocab token lookup");

            auto pick_prefer = [&](JumpAheadJsonDecoder& d, std::initializer_list<uint32_t> prefs, uint32_t& out_id) -> bool {
                std::vector<float> lg(V_u8, -10.0f);
                float score = 20.0f;
                for (uint32_t tid : prefs) {
                    if (tid < V_u8) { lg[tid] = score; score -= 2.0f; }
                }
                bool ok = d.select_next_value_token(lg.data(), V_u8, 0.0f, 0u, out_id);
                if (ok && d.has_pending_jump_ahead()) (void)d.pop_jump_ahead_tokens(true);
                return ok;
            };

            // 4a. Streaming cross-BPE UTF-8: `龍🎉` (7 bytes, 2 codepoints) fits `maxLength: 2`;
            //     premature `"` mid-char, surrogate U+D800, 3rd codepoint, and split smart quote U+201C are all rejected!
            JumpAheadJsonDecoder u8_dec;
            CHECK(u8_dec.compile_json_schema(R"({"type":"string","maxLength":2})", u8_tok), "s38d utf8 schema compile");
            (void)u8_dec.pop_jump_ahead_tokens(true);
            uint32_t got = 0;
            // Surrogate must be rejected even with highest logit -> falls back to dragon0
            CHECK(pick_prefer(u8_dec, {id_surr, id_dragon0}, got) && got == id_dragon0,
                  "Expected surrogate rejected & split 龍 prefix accepted, got %u", got);
            // Mid-UTF-8 closing quote `"` MUST be rejected -> falls back to dragon1
            CHECK(pick_prefer(u8_dec, {id_quote, id_a, id_dragon1}, got) && got == id_dragon1,
                  "Expected mid-UTF-8 quote rejected & 龍 suffix accepted, got %u", got);
            // 2nd codepoint: 4-byte 🎉 split across 2 tokens
            CHECK(pick_prefer(u8_dec, {id_party0}, got) && got == id_party0, "Expected 🎉 prefix accepted");
            CHECK(pick_prefer(u8_dec, {id_quote, id_party1}, got) && got == id_party1, "Expected 🎉 suffix accepted");
            // Now at 2/2 codepoints: 3rd codepoint `a` MUST be rejected -> forced to close with `"`
            CHECK(pick_prefer(u8_dec, {id_a, id_quote}, got) && got == id_quote && u8_dec.is_finished(),
                  "Expected maxLength:2 codepoint cap to block 3rd char and close, got json=[%s]",
                  u8_dec.accumulated_json().c_str());
            CHECK(u8_dec.accumulated_json() == "\"\xE9\xBE\x8D\xF0\x9F\x8E\x89\"",
                  "Expected exact '\"龍🎉\"', got [%s]", u8_dec.accumulated_json().c_str());

            // Split smart quote U+201C (\xE2\x80 + \x9C) MUST be rejected while valid em-dash U+2014 (\xE2\x80 + \x94) passes!
            u8_dec.reset();
            (void)u8_dec.pop_jump_ahead_tokens(true);
            CHECK(pick_prefer(u8_dec, {id_sq0}, got) && got == id_sq0, "Expected E2 80 prefix accepted");
            CHECK(pick_prefer(u8_dec, {id_sq_bad, id_emdash}, got) && got == id_emdash,
                  "Expected split U+201C smart quote rejected and U+2014 em-dash accepted, got %u", got);
            CHECK(pick_prefer(u8_dec, {id_quote}, got) && u8_dec.is_finished(), "Expected em-dash string to close cleanly");

            // 4b. Nullable primitive unions (`["string","null"]`, `["number","null"]`, `["boolean","null"]`, nullable enum)
            const char* null_schema = R"({"type":"object","properties":{"s":{"type":["string","null"],"maxLength":8},"n":{"type":["number","null"]},"b":{"type":["null","boolean"]},"c":{"type":["string","null"],"enum":["CNY","USD"]}},"required":["s","n","b","c"]})";
            CHECK(u8_dec.compile_json_schema(null_schema, u8_tok), "s38d nullable object compile");
            (void)u8_dec.pop_jump_ahead_tokens(true);
            CHECK(pick_prefer(u8_dec, {id_null}, got) && got == id_null, "Expected nullable string -> null");
            CHECK(pick_prefer(u8_dec, {id_null}, got) && got == id_null, "Expected nullable number -> null");
            CHECK(pick_prefer(u8_dec, {id_null}, got) && got == id_null, "Expected nullable bool -> null");
            CHECK(pick_prefer(u8_dec, {id_null}, got) && got == id_null && u8_dec.is_finished(),
                  "Expected nullable enum -> null, got [%s]", u8_dec.accumulated_json().c_str());
            JsonNode parsed_null;
            CHECK(parse_json_strict(u8_dec.accumulated_json(), parsed_null) &&
                  u8_dec.accumulated_json() == R"({"s":null,"n":null,"b":null,"c":null})",
                  "Unexpected nullable JSON: [%s]", u8_dec.accumulated_json().c_str());

            // 4c. Genuine optional object fields: omit trailing optional, include trailing optional, skip leading optional, all-optional `{}`
            const char* opt_tail_schema = R"({"type":"object","properties":{"merchant":{"type":"string","maxLength":8},"total":{"type":"number"},"note":{"type":["string","null"],"maxLength":8}},"required":["merchant","total"]})";
            CHECK(u8_dec.compile_json_schema(opt_tail_schema, u8_tok), "s38d optional tail schema compile");
            (void)u8_dec.pop_jump_ahead_tokens(true);
            CHECK(pick_prefer(u8_dec, {id_ok}, got), "s38d opt merchant");
            CHECK(pick_prefer(u8_dec, {id_quote}, got), "s38d opt merchant close");
            CHECK(pick_prefer(u8_dec, {id_5}, got), "s38d opt total digit");
            // Close with `}` immediately to OMIT optional `note`!
            CHECK(pick_prefer(u8_dec, {id_rbrace}, got) && u8_dec.is_finished() &&
                  u8_dec.accumulated_json() == R"({"merchant":"ok","total":5})",
                  "Expected omitted optional field JSON, got [%s]", u8_dec.accumulated_json().c_str());

            // Reset and INCLUDE optional `note` via `,` -> auto jump-aheads `"note":`!
            u8_dec.reset();
            (void)u8_dec.pop_jump_ahead_tokens(true);
            CHECK(pick_prefer(u8_dec, {id_ok}, got), "s38d opt2 merchant");
            CHECK(pick_prefer(u8_dec, {id_quote}, got), "s38d opt2 merchant close");
            CHECK(pick_prefer(u8_dec, {id_5}, got), "s38d opt2 total digit");
            CHECK(pick_prefer(u8_dec, {id_comma}, got), "s38d opt2 include comma");
            CHECK(pick_prefer(u8_dec, {id_null}, got) && u8_dec.is_finished() &&
                  u8_dec.accumulated_json() == R"({"merchant":"ok","total":5,"note":null})",
                  "Expected included optional nullable field JSON, got [%s]", u8_dec.accumulated_json().c_str());

            // Leading optional `opt_a` before required `req_b`: skip `opt_a` cleanly!
            const char* opt_lead_schema = R"({"type":"object","properties":{"opt_a":{"type":"string"},"req_b":{"type":"string"}},"required":["req_b"]})";
            CHECK(u8_dec.compile_json_schema(opt_lead_schema, u8_tok), "s38d leading optional compile");
            (void)u8_dec.pop_jump_ahead_tokens(true);
            CHECK(pick_prefer(u8_dec, {id_quote}, got), "s38d lead opt quote");
            CHECK(pick_prefer(u8_dec, {id_r}, got), "s38d lead opt pick req_b");
            CHECK(pick_prefer(u8_dec, {id_ok}, got), "s38d lead opt req_b val");
            CHECK(pick_prefer(u8_dec, {id_quote}, got) && u8_dec.is_finished() &&
                  u8_dec.accumulated_json() == R"({"req_b":"ok"})",
                  "Expected skipped leading optional JSON, got [%s]", u8_dec.accumulated_json().c_str());

            // All-optional object (`required: []`) -> empty `{}`!
            const char* opt_all_schema = R"({"type":"object","properties":{"note":{"type":"string"}},"required":[]})";
            CHECK(u8_dec.compile_json_schema(opt_all_schema, u8_tok), "s38d all-optional compile");
            (void)u8_dec.pop_jump_ahead_tokens(true);
            CHECK(pick_prefer(u8_dec, {id_rbrace}, got) && u8_dec.is_finished() &&
                  u8_dec.accumulated_json() == "{}",
                  "Expected all-optional empty object '{}', got [%s]", u8_dec.accumulated_json().c_str());
            (void)id_n;
            u8_gf.close();
            ::unlink(p_u8.c_str());
        }

        // 5) Real global operator new probe: forward decode step vs JSON FSM candidate selection
        const auto& hp = eng.hparams();
        const uint32_t H_d = hp.hidden_dim;
        const uint32_t V_d = hp.vocab_size;
        QuantizedKVCache kv;
        CHECK(kv.init(hp.n_layers, 128, hp.n_kv_heads, hp.head_dim, PRT_KV_QUANT_Q8_0), "s38d kv init");
        StaticArena arena;
        CHECK(arena.init(eng.recommended_session_arena_bytes(32)), "s38d arena init");
        const uint32_t pre_id = 1u, dec_id = 2u;
        std::vector<float> emb(H_d), logits(V_d);
        eng.embed_tokens(&pre_id, 1, emb.data());
        CHECK(eng.forward_llm_embeddings(emb.data(), 1, 0, kv, arena, logits.data(), nullptr, nullptr, 0, nullptr, false, nullptr, nullptr, nullptr, &pre_id) == PRT_OK, "s38d prefill");
        eng.embed_tokens(&dec_id, 1, emb.data());

        CHECK(dec.compile_json_schema(R"({"type":"object","properties":{"merchant":{"type":["string","null"],"maxLength":8},"note":{"type":"string","maxLength":8}},"required":["merchant"]})", eng.tokenizer()),
              "s38d fsm compile");
        (void)dec.pop_jump_ahead_tokens(true);
        uint32_t picked = 0;

#if defined(PRT_HAS_REAL_HEAP_PROBE)
        prt_heap_probe::new_calls = 0;
        prt_heap_probe::enabled = true;
        {
            DecodeNoMallocGuard g;
            CHECK(eng.forward_llm_embeddings(emb.data(), 1, 1, kv, arena, logits.data(), nullptr, nullptr, 0, nullptr, false, nullptr, nullptr, nullptr, &dec_id) == PRT_OK, "s38d decode");
        }
        prt_heap_probe::enabled = false;
        const uint64_t fwd_new = prt_heap_probe::new_calls;
        CHECK(fwd_new == 0, "Expected 0 real operator new calls during forward decode step, got %llu", (unsigned long long)fwd_new);

        prt_heap_probe::new_calls = 0;
        prt_heap_probe::enabled = true;
        (void)dec.select_next_value_token(logits.data(), V_d, 0.0f, 0u, picked);
        prt_heap_probe::enabled = false;
        const uint64_t fsm_new = prt_heap_probe::new_calls;
        CHECK(fsm_new == 0, "Expected 0 real operator new calls during JSON FSM select_next_value_token, got %llu", (unsigned long long)fsm_new);
        std::printf("  PASS Schema+Heap   | 15 unsupported rejected | nullable+optional+UTF-8 split OK | real op new: fwd=%llu, fsm_select=%llu (verified)\n",
                    (unsigned long long)fwd_new, (unsigned long long)fsm_new);
#else
        std::printf("  PASS Schema+Heap   | 15 unsupported rejected | nullable+optional+UTF-8 split OK | real op new probe SKIP (ASan)\n");
#endif
        ::unlink(p.c_str());
    }
}
