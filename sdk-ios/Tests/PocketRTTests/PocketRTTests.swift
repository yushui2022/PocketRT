import XCTest
import CoreGraphics
@testable import PocketRT
import PocketRTCore

struct SampleReceipt: Codable, Equatable {
    let merchant: String
    let total: Double
    let currency: String
    let paid: Bool
}

final class PocketRTTests: XCTestCase {

    func testCapabilitiesProbeAndVersion() {
        XCTAssertEqual(PocketEngine.version, "0.3.0")
        XCTAssertEqual(PocketEngine.abiVersion, UInt32((0 << 16) | (3 << 8) | 0))
        XCTAssertEqual(PocketBackend.armNeon, .kleidiAICPU)
        var caps = prt_capabilities_t()
        XCTAssertEqual(prt_probe_capabilities(&caps), PRT_OK)
        XCTAssertGreaterThan(caps.total_physical_ram_bytes, 0)
        XCTAssertTrue(caps.has_apple_metal)
    }

    func testEndToEndSwiftCodableExtractionAndToolRouting() async throws {
        // Generate a compact, deterministic multimodal GGUF v3 fixture in temp directory
        let tmpPath = FileManager.default.temporaryDirectory
            .appendingPathComponent("pocketrt_swift_test_\(UUID().uuidString).gguf")
        defer { try? FileManager.default.removeItem(at: tmpPath) }

        try Self.writeCompactMultimodalGGUF(to: tmpPath)

        let engine = try PocketEngine(
            modelURL: tmpPath,
            backend: .metal,
            memoryTier: .strict4GB,
            maxContextTokens: 256
        )

        let statsBefore = try engine.memoryStats()
        XCTAssertEqual(statsBefore.budgetLimitBytes, 350 * 1024 * 1024)
        XCTAssertLessThan(statsBefore.osPhysFootprintBytes, statsBefore.budgetLimitBytes)

        // Create a synthetic 64x64 CGImage receipt
        let cgImage = try Self.makeSyntheticCGImage(width: 64, height: 64)
        let schema = """
        {
          "type": "object",
          "properties": {
            "merchant": {"type": "string", "maxLength": 12},
            "total": {"type": "number"},
            "currency": {"enum": ["CNY", "USD"]},
            "paid": {"type": "boolean"}
          }
        }
        """

        let (receipt, rawJSON, metrics) = try await engine.extract(
            cgImage,
            as: SampleReceipt.self,
            jsonSchema: schema
        )

        XCTAssertFalse(rawJSON.isEmpty)
        XCTAssertTrue(["CNY", "USD"].contains(receipt.currency))
        XCTAssertGreaterThan(metrics.jumpAheadTokensFast, 0, "Jump-Ahead FSM must fast-forward JSON keys!")
        XCTAssertGreaterThan(metrics.visualTokens, 0, "Multimodal ViT pipeline must produce visual tokens!")

        // Scenario 2: In-App Offline Function Calling
        let tools = """
        [
          {
            "name": "add_expense",
            "parameters": {
              "type": "object",
              "properties": {
                "category": {"enum": ["dining", "transit"]},
                "amount": {"type": "integer"}
              }
            }
          }
        ]
        """
        let (callJSON, toolMetrics) = try await engine.routeToolCall(
            query: "Lunch 38 CNY",
            toolsJSON: tools
        )
        XCTAssertTrue(callJSON.contains("\"tool\":\"add_expense\""))
        XCTAssertGreaterThan(toolMetrics.jumpAheadTokensFast, 0)

        let statsAfter = try engine.memoryStats()
        XCTAssertEqual(statsAfter.decodeHeapAllocCount, 0, "Zero dynamic heap allocations allowed inside decode loop!")
    }

    func testUniversalChatTemplatesAndStreamingChat() async throws {
        let tmpPath = FileManager.default.temporaryDirectory
            .appendingPathComponent("pocketrt_swift_chat_\(UUID().uuidString).gguf")
        defer { try? FileManager.default.removeItem(at: tmpPath) }

        try Self.writeCompactMultimodalGGUF(to: tmpPath)

        let engine = try PocketEngine(
            modelURL: tmpPath,
            backend: .metal,
            memoryTier: .strict4GB,
            maxContextTokens: 512,
            kvQuant: .k8v3
        )
        XCTAssertEqual(engine.maxContextTokens, 512)
        XCTAssertEqual(engine.activeKVQuant, .k8v3)

        let msgs: [PocketChatMessage] = [
            .system("You are PocketRT, an offline mobile AI runtime."),
            .user("Hello")
        ]

        let chatML = try engine.formatChatPrompt(messages: msgs, template: .chatML)
        XCTAssertTrue(chatML.contains("<|im_start|>system\nYou are PocketRT"))
        XCTAssertTrue(chatML.hasSuffix("<|im_start|>assistant\n"))

        let gemma = try engine.formatChatPrompt(messages: msgs, template: .gemma)
        XCTAssertTrue(gemma.contains("<start_of_turn>user\nYou are PocketRT"))
        XCTAssertTrue(gemma.hasSuffix("<start_of_turn>model\n"))

        let phi3 = try engine.formatChatPrompt(messages: msgs, template: .phi3)
        XCTAssertTrue(phi3.contains("<|system|>\n"))
        XCTAssertTrue(phi3.hasSuffix("<|assistant|>\n"))

        // Multi-turn chat with Auto-LCP KV reuse + streaming
        let (reply1, m1) = try await engine.chat(messages: msgs, maxNewTokens: 8)
        XCTAssertGreaterThan(m1.promptTokens, 10)
        XCTAssertGreaterThan(engine.currentContextTokens, 0)

        var turn2 = msgs
        turn2.append(.assistant(reply1))
        turn2.append(.user("Hi"))
        var streamed = ""
        for try await piece in engine.chatStream(messages: turn2, maxNewTokens: 8) {
            streamed += piece
        }
        engine.resetConversation()
        let (cold, _) = try await engine.chat(messages: turn2, maxNewTokens: 8)
        XCTAssertEqual(streamed, cold)

        // Anti-repetition & modern sampler parameters (topK=1 at T=0.7 matches greedy; repeatPenalty > 1.0 runs 0-alloc)
        engine.resetConversation()
        let (tk1Reply, _) = try await engine.chat(
            messages: turn2, maxNewTokens: 8, temperature: 0.7, topK: 1, topP: 1.0, minP: 0.0, repeatPenalty: 1.0
        )
        XCTAssertEqual(tk1Reply, cold)
        engine.resetConversation()
        let (penReply, _) = try await engine.chat(
            messages: turn2, maxNewTokens: 8, temperature: 0.6, topK: 32, topP: 0.92, minP: 0.05, repeatPenalty: 1.15
        )
        XCTAssertFalse(penReply.isEmpty)

        let mem = try engine.memoryStats()
        XCTAssertGreaterThan(mem.arenaCapacityBytes, 0)
        XCTAssertGreaterThan(mem.kvCacheAllocatedBytes, 0)
        XCTAssertEqual(mem.decodeHeapAllocCount, 0)

        // Scenario 3: On-Device RAG Embeddings
        XCTAssertEqual(engine.embeddingDimension, 64)
        let e1 = try await engine.embed("Offline mobile invoice OCR", pooling: .mean)
        let e2 = try await engine.embed("Offline mobile invoice OCR", pooling: .mean)
        let e3 = try await engine.embed("Quantum chromodynamics lattice gauge", pooling: .last)
        XCTAssertEqual(e1.count, 64)
        XCTAssertEqual(e3.count, 64)
        XCTAssertGreaterThan(PocketEngine.cosineSimilarity(e1, e2), 0.9999)
        let normSq = e1.reduce(Float(0)) { $0 + $1 * $1 }
        XCTAssertEqual(normSq, 1.0, accuracy: 1e-4)
        XCTAssertEqual(try engine.memoryStats().decodeHeapAllocCount, 0)

        // Two-Zone TURBO3_2ZONE + Pinned Span + Quest Page Budget API parity
        let twoZoneEngine = try PocketEngine(
            modelURL: tmpPath,
            backend: .armNeon,
            memoryTier: .strict4GB,
            maxContextTokens: 256,
            kvQuant: .turbo3TwoZone
        )
        XCTAssertEqual(twoZoneEngine.activeKVQuant, .turbo3TwoZone)
        try await twoZoneEngine.setQuestPageBudget(4)
        XCTAssertEqual(twoZoneEngine.questPageBudget, 4)
        let (tzOut, _) = try await twoZoneEngine.generate(prompt: "<tools>{\"name\":\"ping\"}</tools>\nHello", maxNewTokens: 4)
        XCTAssertFalse(tzOut.isEmpty)
        XCTAssertGreaterThanOrEqual(twoZoneEngine.pinnedSpanCount, 1)
        try await twoZoneEngine.pinSpan(startToken: 0, endToken: 2)
        twoZoneEngine.clearPinnedSpans()
        XCTAssertEqual(twoZoneEngine.pinnedSpanCount, 0)
    }

    // MARK: - Minimal Pure-Swift GGUF v3 Fixture Writer (Zero External Dependencies)

    private static func makeSyntheticCGImage(width: Int, height: Int) throws -> CGImage {
        var pixels = [UInt8](repeating: 220, count: width * height * 4)
        for y in 0..<height {
            for x in 0..<width {
                let i = (y * width + x) * 4
                pixels[i + 0] = UInt8((x * 4) & 0xFF)
                pixels[i + 1] = UInt8((y * 4) & 0xFF)
                pixels[i + 2] = 180
                pixels[i + 3] = 255
            }
        }
        let cs = CGColorSpaceCreateDeviceRGB()
        let ctx = CGContext(
            data: &pixels, width: width, height: height,
            bitsPerComponent: 8, bytesPerRow: width * 4, space: cs,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        )!
        return ctx.makeImage()!
    }

    private static func writeCompactMultimodalGGUF(to url: URL) throws {
        // Minimal valid GGUF v3 with 1 ViT layer + 1 GQA LLM layer (hidden=64, head_dim=32, vis_image=28, patch=14)
        var data = Data()
        func putU32(_ v: UInt32) { var x = v.littleEndian; data.append(Data(bytes: &x, count: 4)) }
        func putU64(_ v: UInt64) { var x = v.littleEndian; data.append(Data(bytes: &x, count: 8)) }
        func putF32(_ v: Float)  { var x = v.bitPattern.littleEndian; data.append(Data(bytes: &x, count: 4)) }
        func putStr(_ s: String) {
            let utf8 = Array(s.utf8)
            putU64(UInt64(utf8.count))
            data.append(contentsOf: utf8)
        }

        // Vocab (320 tokens: 0..2 special, 3..258 single ASCII bytes, 259..319 JSON pieces)
        var vocab: [String] = ["<pad>", "<bos>", "<eos>"]
        for b in 0..<256 {
            if b >= 32 && b < 127 {
                vocab.append(String(UnicodeScalar(b)!))
            } else {
                vocab.append(String(format: "<0x%02X>", b))
            }
        }
        let extras = ["{\"", "\":\"", "\",\"", "\":", "\"}", "true", "false", "CNY", "USD", "dining", "transit", "Cafe", "38", ",\"arguments\":"]
        vocab.append(contentsOf: extras)
        while vocab.count < 320 { vocab.append("tok\(vocab.count)") }

        let hidden: Int = 64
        let ffn: Int = 128
        let vHidden: Int = 32
        let vFfn: Int = 64
        let imgSize: Int = 28
        let patchSize: Int = 14 // 2x2 = 4 patches -> spatial_merge=2 -> 1 visual token!

        struct TSpec { let name: String; let dims: [UInt64]; let values: [Float] }
        func makeDetWeights(_ count: Int, scale: Float = 0.04, seed: Int = 1) -> [Float] {
            var arr = [Float](repeating: 0, count: count)
            for i in 0..<count {
                let v = sin(Float(i * 17 + seed * 31) * 0.13) * scale
                arr[i] = v
            }
            return arr
        }
        func makeOnes(_ count: Int) -> [Float] { [Float](repeating: 1.0, count: count) }
        func makeZeros(_ count: Int) -> [Float] { [Float](repeating: 0.0, count: count) }

        var outputW = makeDetWeights(hidden * vocab.count, scale: 0.02, seed: 99)
        // Bias digit '5' and closing '"' slightly so short valid JSON values terminate swiftly in unit tests
        let quoteId = 3 + Int(Character("\"").asciiValue!)
        let digit5Id = 3 + Int(Character("5").asciiValue!)
        let commaId = 3 + Int(Character(",").asciiValue!)
        let rbraceId = 3 + Int(Character("}").asciiValue!)
        for d in 0..<hidden {
            outputW[quoteId * hidden + d] = 0.25
            outputW[digit5Id * hidden + d] = 0.28
            outputW[commaId * hidden + d] = 0.24
            outputW[rbraceId * hidden + d] = 0.24
        }

        let tensors: [TSpec] = [
            TSpec(name: "token_embd.weight", dims: [UInt64(hidden), UInt64(vocab.count)], values: makeDetWeights(hidden * vocab.count, scale: 0.1, seed: 2)),
            TSpec(name: "output_norm.weight", dims: [UInt64(hidden)], values: makeOnes(hidden)),
            TSpec(name: "output.weight", dims: [UInt64(hidden), UInt64(vocab.count)], values: outputW),
            TSpec(name: "blk.0.attn_norm.weight", dims: [UInt64(hidden)], values: makeOnes(hidden)),
            TSpec(name: "blk.0.attn_q.weight", dims: [UInt64(hidden), UInt64(hidden)], values: makeDetWeights(hidden * hidden, scale: 0.05, seed: 3)),
            TSpec(name: "blk.0.attn_k.weight", dims: [UInt64(hidden), UInt64(32)], values: makeDetWeights(hidden * 32, scale: 0.05, seed: 4)),
            TSpec(name: "blk.0.attn_v.weight", dims: [UInt64(hidden), UInt64(32)], values: makeDetWeights(hidden * 32, scale: 0.05, seed: 5)),
            TSpec(name: "blk.0.attn_output.weight", dims: [UInt64(hidden), UInt64(hidden)], values: makeDetWeights(hidden * hidden, scale: 0.05, seed: 6)),
            TSpec(name: "blk.0.ffn_norm.weight", dims: [UInt64(hidden)], values: makeOnes(hidden)),
            TSpec(name: "blk.0.ffn_gate.weight", dims: [UInt64(hidden), UInt64(ffn)], values: makeDetWeights(hidden * ffn, scale: 0.05, seed: 7)),
            TSpec(name: "blk.0.ffn_up.weight", dims: [UInt64(hidden), UInt64(ffn)], values: makeDetWeights(hidden * ffn, scale: 0.05, seed: 8)),
            TSpec(name: "blk.0.ffn_down.weight", dims: [UInt64(ffn), UInt64(hidden)], values: makeDetWeights(ffn * hidden, scale: 0.05, seed: 9)),
            // Vision Tower
            TSpec(name: "v.patch_embd.weight", dims: [UInt64(3 * patchSize * patchSize), UInt64(vHidden)], values: makeDetWeights(3 * patchSize * patchSize * vHidden, scale: 0.03, seed: 10)),
            TSpec(name: "v.position_embd.weight", dims: [UInt64(vHidden), 4], values: makeZeros(vHidden * 4)),
            TSpec(name: "v.blk.0.ln1.weight", dims: [UInt64(vHidden)], values: makeOnes(vHidden)),
            TSpec(name: "v.blk.0.ln1.bias", dims: [UInt64(vHidden)], values: makeZeros(vHidden)),
            TSpec(name: "v.blk.0.attn_q.weight", dims: [UInt64(vHidden), UInt64(vHidden)], values: makeDetWeights(vHidden * vHidden, scale: 0.04, seed: 11)),
            TSpec(name: "v.blk.0.attn_k.weight", dims: [UInt64(vHidden), UInt64(vHidden)], values: makeDetWeights(vHidden * vHidden, scale: 0.04, seed: 12)),
            TSpec(name: "v.blk.0.attn_v.weight", dims: [UInt64(vHidden), UInt64(vHidden)], values: makeDetWeights(vHidden * vHidden, scale: 0.04, seed: 13)),
            TSpec(name: "v.blk.0.attn_out.weight", dims: [UInt64(vHidden), UInt64(vHidden)], values: makeDetWeights(vHidden * vHidden, scale: 0.04, seed: 14)),
            TSpec(name: "v.blk.0.ln2.weight", dims: [UInt64(vHidden)], values: makeOnes(vHidden)),
            TSpec(name: "v.blk.0.ln2.bias", dims: [UInt64(vHidden)], values: makeZeros(vHidden)),
            TSpec(name: "v.blk.0.ffn_up.weight", dims: [UInt64(vHidden), UInt64(vFfn)], values: makeDetWeights(vHidden * vFfn, scale: 0.04, seed: 15)),
            TSpec(name: "v.blk.0.ffn_down.weight", dims: [UInt64(vFfn), UInt64(vHidden)], values: makeDetWeights(vFfn * vHidden, scale: 0.04, seed: 16)),
            TSpec(name: "mm.0.weight", dims: [UInt64(vHidden * 4), UInt64(hidden)], values: makeDetWeights(vHidden * 4 * hidden, scale: 0.04, seed: 17))
        ]

        let alignment: UInt64 = 4096
        putU32(0x46554747) // "GGUF"
        putU32(3)          // v3
        putU64(UInt64(tensors.count))
        putU64(18)         // kv count

        putStr("general.alignment"); putU32(10); putU64(alignment)
        putStr("general.architecture"); putU32(8); putStr("minicpmv")
        putStr("tokenizer.ggml.model"); putU32(8); putStr("spm")
        putStr("tokenizer.ggml.tokens"); putU32(9); putU32(8); putU64(UInt64(vocab.count))
        for tok in vocab { putStr(tok) }

        func kvU32(_ k: String, _ v: UInt32) { putStr(k); putU32(4); putU32(v) }
        func kvF32(_ k: String, _ v: Float)  { putStr(k); putU32(6); putF32(v) }

        kvU32("minicpmv.embedding_length", UInt32(hidden))
        kvU32("minicpmv.block_count", 1)
        kvU32("minicpmv.feed_forward_length", UInt32(ffn))
        kvU32("minicpmv.attention.head_count", 2)
        kvU32("minicpmv.attention.head_count_kv", 1)
        kvU32("minicpmv.attention.key_length", 32)
        kvF32("minicpmv.attention.layer_norm_rms_epsilon", 1e-5)
        kvU32("vision.image_size", UInt32(imgSize))
        kvU32("vision.patch_size", UInt32(patchSize))
        kvU32("vision.embedding_length", UInt32(vHidden))
        kvU32("vision.feed_forward_length", UInt32(vFfn))
        kvU32("vision.block_count", 1)
        kvU32("vision.attention.head_count", 2)
        kvU32("vision.spatial_merge_size", 2)

        var offsets: [UInt64] = []
        var curOff: UInt64 = 0
        for t in tensors {
            curOff = (curOff + 63) & ~63
            offsets.append(curOff)
            curOff += UInt64(t.values.count * 4)
        }

        for (i, t) in tensors.enumerated() {
            putStr(t.name)
            putU32(UInt32(t.dims.count))
            for d in t.dims { putU64(d) }
            putU32(0) // F32
            putU64(offsets[i])
        }

        let rem = UInt64(data.count) % alignment
        if rem != 0 {
            data.append(Data(repeating: 0, count: Int(alignment - rem)))
        }

        var written: UInt64 = 0
        for (i, t) in tensors.enumerated() {
            if offsets[i] > written {
                data.append(Data(repeating: 0, count: Int(offsets[i] - written)))
                written = offsets[i]
            }
            t.values.withUnsafeBytes { raw in
                data.append(contentsOf: raw)
            }
            written += UInt64(t.values.count * 4)
        }

        try data.write(to: url)
    }
}
