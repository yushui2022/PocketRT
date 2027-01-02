import Foundation
import CoreGraphics
import CoreVideo
import PocketRTCore

public enum PocketRTError: Error, LocalizedError {
    case status(prt_status_t, String)
    case utf8DecodingFailed
    case jsonDecodingFailed(Error, rawJSON: String)
    case invalidCGImage

    public var errorDescription: String? {
        switch self {
        case let .status(code, msg):
            return "PocketRT error (\(code.rawValue)): \(msg)"
        case .utf8DecodingFailed:
            return "PocketRT output was not valid UTF-8"
        case let .jsonDecodingFailed(err, raw):
            return "PocketRT Codable decode failed: \(err.localizedDescription) (raw: \(raw))"
        case .invalidCGImage:
            return "Failed to extract RGBA pixel buffer from CGImage"
        }
    }
}

public enum PocketBackend: UInt32, Sendable {
    case auto    = 0
    case cpuRef  = 1
    /// PocketRT's clean-room MIT Arm64 NEON/SDOT/BFMMLA + Accelerate SIMD backend (does not link Arm KleidiAI).
    case armNeon = 2
    case metal   = 3
    case vulkan  = 4

    /// Deprecated source-compatibility alias for `.armNeon`.
    public static let kleidiAICPU: PocketBackend = .armNeon
}

public enum PocketMemoryTier: UInt32, Sendable {
    case auto        = 0
    case strict4GB   = 1 // <350MB dirty RAM (iPhone 13 safe)
    case balanced6GB = 2
    case pro8GB      = 3
}

public enum PocketKVQuant: UInt32, Sendable {
    case auto          = 0 // Auto: Turbo3 (hybrid) or K8V3 (dense) at >=64K/overflow, else Q8_0
    case q8_0          = 1
    case q4_0          = 2
    case turbo3        = 3 // Hadamard-rotated 3.5-bit Lloyd-Max KV (-59% RAM vs Q8_0)
    case k8v3          = 4 // Asymmetric K=Q8_0 + V=Turbo3 (6.00 bpe, zero Key outlier collapse)
    case turbo3TwoZone = 5 // Lossless FP16 Hot-Ring + Pinned Spans + Turbo3 Far-Pool w/ MIT Quest page sparsity
}

public enum PocketChatTemplate: UInt32, Sendable {
    case auto       = 0
    case chatML     = 1
    case llama3     = 2
    case gemma      = 3
    case phi3       = 4
    case mistral    = 5
    case deepSeekR1 = 6
    case smolVLM    = 7
}

public enum PocketPoolingType: UInt32, Sendable {
    case auto = 0
    case mean = 1
    case cls  = 2
    case last = 3
}

public struct PocketChatMessage: Codable, Sendable, Equatable {
    public let role: String
    public let content: String

    public init(role: String, content: String) {
        self.role = role
        self.content = content
    }

    public static func system(_ content: String) -> PocketChatMessage {
        PocketChatMessage(role: "system", content: content)
    }

    public static func user(_ content: String) -> PocketChatMessage {
        PocketChatMessage(role: "user", content: content)
    }

    public static func assistant(_ content: String) -> PocketChatMessage {
        PocketChatMessage(role: "assistant", content: content)
    }

    public static func tool(_ content: String) -> PocketChatMessage {
        PocketChatMessage(role: "tool", content: content)
    }
}

public struct PocketMemoryStats: Sendable {
    public let mmapCleanWeightBytes: UInt64
    public let arenaCapacityBytes: UInt64
    public let arenaPeakUsedBytes: UInt64
    public let kvCacheAllocatedBytes: UInt64
    public let osPhysFootprintBytes: UInt64
    public let budgetLimitBytes: UInt64
    public let decodeHeapAllocCount: UInt64
}

public struct PocketPerfMetrics: Sendable {
    public let visionPreprocessMs: Double
    public let visionEncodeMs: Double
    public let prefillMs: Double
    public let decodeMs: Double
    public let promptTokens: UInt32
    public let visualTokens: UInt32
    public let visualPatchesTotal: UInt32
    public let visualPatchesCached: UInt32
    public let generatedTokensTotal: UInt32
    public let jumpAheadTokensFast: UInt32
    public let modelForwardSteps: UInt32
    public let effectiveTokensPerSec: Double
    public let singleStepTokensPerSec: Double
    public let effectiveBandwidthGBps: Double
    public let speculativeTokensDrafted: UInt32
    public let speculativeTokensAccepted: UInt32

    init(_ c: prt_perf_metrics_t) {
        self.visionPreprocessMs = c.vision_preprocess_ms
        self.visionEncodeMs = c.vision_encode_ms
        self.prefillMs = c.prefill_ms
        self.decodeMs = c.decode_ms
        self.promptTokens = c.prompt_tokens
        self.visualTokens = c.visual_tokens
        self.visualPatchesTotal = c.visual_patches_total
        self.visualPatchesCached = c.visual_patches_cached
        self.generatedTokensTotal = c.generated_tokens_total
        self.jumpAheadTokensFast = c.jump_ahead_tokens_fast
        self.modelForwardSteps = c.model_forward_steps
        self.effectiveTokensPerSec = c.effective_tokens_per_sec
        self.singleStepTokensPerSec = c.single_step_tokens_per_sec
        self.effectiveBandwidthGBps = c.effective_bandwidth_gbps
        self.speculativeTokensDrafted = c.speculative_tokens_drafted
        self.speculativeTokensAccepted = c.speculative_tokens_accepted
    }
}

public struct PocketToolCall: Codable, Sendable, Equatable {
    public let tool: String
    public let rawArgumentsJSON: String
}

/// Thread-safe, ultra-lightweight (<6 MB app binary delta) multimodal & structured inference engine.
public final class PocketEngine: @unchecked Sendable {
    private let handle: OpaquePointer
    private var sharedSession: OpaquePointer?
    private let sessionPtrLock = NSLock()
    private let queue = DispatchQueue(label: "org.pocketrt.engine", qos: .userInitiated)

    public static var version: String {
        String(cString: prt_version_string())
    }

    public static var abiVersion: UInt32 {
        prt_abi_version()
    }

    public init(
        modelURL: URL,
        mmprojURL: URL? = nil,
        backend: PocketBackend = .auto,
        memoryTier: PocketMemoryTier = .auto,
        maxContextTokens: UInt32 = 0,
        coreMLViTBundleURL: URL? = nil,
        kvQuant: PocketKVQuant = .auto,
        slidingWindowSinkTokens: UInt32 = 0
    ) throws {
        var cfg = prt_default_engine_config()
        cfg.backend = prt_backend_type_t(rawValue: backend.rawValue)
        cfg.memory_tier = prt_memory_tier_t(rawValue: memoryTier.rawValue)
        cfg.max_context_tokens = maxContextTokens
        cfg.kv_quant = prt_kv_quant_t(rawValue: kvQuant.rawValue)
        cfg.sliding_window_sink_tokens = slidingWindowSinkTokens

        var rawEngine: OpaquePointer?
        let status: prt_status_t = modelURL.path.withCString { modelCStr in
            let invokeWithMmproj: (UnsafePointer<CChar>?) -> prt_status_t = { mmprojCStr in
                cfg.mmproj_gguf_path = mmprojCStr
                if let anePath = coreMLViTBundleURL?.path {
                    return anePath.withCString { aneCStr in
                        cfg.coreml_vit_bundle_path = aneCStr
                        return prt_engine_create(modelCStr, &cfg, &rawEngine)
                    }
                } else {
                    return prt_engine_create(modelCStr, &cfg, &rawEngine)
                }
            }
            if let mmPath = mmprojURL?.path {
                return mmPath.withCString { invokeWithMmproj($0) }
            } else {
                return invokeWithMmproj(nil)
            }
        }

        guard status == PRT_OK, let enginePtr = rawEngine else {
            let msg = String(cString: prt_status_message(status))
            throw PocketRTError.status(status, msg)
        }
        self.handle = enginePtr
    }

    deinit {
        sessionPtrLock.lock()
        let s = sharedSession
        sharedSession = nil
        sessionPtrLock.unlock()
        if let s { prt_session_destroy(s) }
        prt_engine_destroy(handle)
    }

    private func ensureSharedSessionLocked() throws -> OpaquePointer {
        sessionPtrLock.lock()
        if let s = sharedSession {
            sessionPtrLock.unlock()
            return s
        }
        sessionPtrLock.unlock()
        var s: OpaquePointer?
        let sc = prt_session_create(handle, &s)
        guard sc == PRT_OK, let valid = s else {
            throw PocketRTError.status(sc, String(cString: prt_status_message(sc)))
        }
        sessionPtrLock.lock()
        sharedSession = valid
        sessionPtrLock.unlock()
        return valid
    }

    /// Resolved compute backend executing on this engine instance.
    public var activeBackend: PocketBackend {
        queue.sync {
            PocketBackend(rawValue: prt_engine_active_backend(handle).rawValue) ?? .auto
        }
    }

    /// Auto-detected chat template family from GGUF metadata.
    public var chatTemplate: PocketChatTemplate {
        let raw = prt_engine_chat_template(handle).rawValue
        return PocketChatTemplate(rawValue: raw) ?? .chatML
    }

    /// Dense semantic embedding dimension (`hidden_dim`) of the loaded model.
    public var embeddingDimension: Int {
        Int(prt_engine_embedding_dim(handle))
    }

    /// Compute a dense semantic embedding vector for on-device RAG, semantic search, and deduplication.
    public func embed(
        _ text: String,
        pooling: PocketPoolingType = .auto,
        normalize: Bool = true
    ) async throws -> [Float] {
        try await withCheckedThrowingContinuation { cont in
            queue.async {
                do {
                    let sess = try self.ensureSharedSessionLocked()
                    prt_session_clear_cancel(sess)
                    let dim = Int(prt_engine_embedding_dim(self.handle))
                    guard dim > 0 else {
                        throw PocketRTError.status(PRT_ERR_INVALID_ARGUMENT, "Invalid embedding dimension")
                    }
                    var vec = [Float](repeating: 0.0, count: dim)
                    var promptToks: UInt32 = 0
                    let cPool = prt_pooling_type_t(rawValue: pooling.rawValue)
                    let code = text.withCString { tCStr in
                        prt_session_embed_text(sess, tCStr, cPool, normalize, &vec, vec.count, &promptToks)
                    }
                    if code == PRT_OK {
                        cont.resume(returning: vec)
                    } else {
                        cont.resume(throwing: PocketRTError.status(code, String(cString: prt_status_message(code))))
                    }
                } catch {
                    cont.resume(throwing: error)
                }
            }
        }
    }

    /// SIMD-accelerated cosine similarity between two equal-length embedding vectors.
    public static func cosineSimilarity(_ a: [Float], _ b: [Float]) -> Float {
        let n = min(a.count, b.count)
        guard n > 0 else { return 0.0 }
        return a.withUnsafeBufferPointer { ap in
            b.withUnsafeBufferPointer { bp in
                prt_cosine_similarity(ap.baseAddress, bp.baseAddress, n)
            }
        }
    }

    /// Resolved maximum context capacity (tokens) of the active reusable session.
    public var maxContextTokens: UInt32 {
        queue.sync {
            guard let s = try? ensureSharedSessionLocked() else { return 0 }
            return prt_session_max_context_tokens(s)
        }
    }

    /// Number of tokens currently resident in the active session's KV cache.
    public var currentContextTokens: UInt32 {
        queue.sync {
            guard let s = sharedSession else { return 0 }
            return prt_session_current_context_tokens(s)
        }
    }

    /// Resolved KV cache quantization format of the active reusable session.
    public var activeKVQuant: PocketKVQuant {
        queue.sync {
            guard let s = try? ensureSharedSessionLocked() else { return .q8_0 }
            return PocketKVQuant(rawValue: prt_session_kv_quant(s).rawValue) ?? .q8_0
        }
    }

    /// Format OpenAI-style chat messages using the model's GGUF chat template (or an explicit template override).
    public func formatChatPrompt(
        messages: [PocketChatMessage],
        template: PocketChatTemplate = .auto,
        addGenerationPrompt: Bool = true,
        enableThinking: Bool = false
    ) throws -> String {
        try Self.withCMessages(messages) { cMsgs, count in
            let cTmpl = prt_chat_template_t(rawValue: template.rawValue)
            var needed: Int = 0
            let qCode = prt_format_chat_prompt(
                handle, cTmpl, cMsgs, count, addGenerationPrompt, enableThinking, nil, 0, &needed
            )
            guard qCode == PRT_OK else {
                throw PocketRTError.status(qCode, String(cString: prt_status_message(qCode)))
            }
            var buf = [CChar](repeating: 0, count: needed + 1)
            let code = prt_format_chat_prompt(
                handle, cTmpl, cMsgs, count, addGenerationPrompt, enableThinking, &buf, buf.count, &needed
            )
            guard code == PRT_OK else {
                throw PocketRTError.status(code, String(cString: prt_status_message(code)))
            }
            return String(cString: buf)
        }
    }

    /// Pre-encode and pin an immutable system prompt prefix in the active session's KV cache.
    public func pinSystemPrefix(_ systemPrompt: String) async throws {
        try await withCheckedThrowingContinuation { (cont: CheckedContinuation<Void, Error>) in
            queue.async {
                do {
                    let sess = try self.ensureSharedSessionLocked()
                    let st = systemPrompt.withCString { prt_session_pin_system_prefix(sess, $0) }
                    if st == PRT_OK {
                        cont.resume(returning: ())
                    } else {
                        cont.resume(throwing: PocketRTError.status(st, String(cString: prt_status_message(st))))
                    }
                } catch {
                    cont.resume(throwing: error)
                }
            }
        }
    }

    /// Pin a non-contiguous token span `[startToken, endToken)` in lossless FP16 precision (protected from eviction).
    public func pinSpan(startToken: UInt32, endToken: UInt32) async throws {
        try await withCheckedThrowingContinuation { (cont: CheckedContinuation<Void, Error>) in
            queue.async {
                do {
                    let sess = try self.ensureSharedSessionLocked()
                    let st = prt_session_pin_span(sess, startToken, endToken)
                    if st == PRT_OK {
                        cont.resume(returning: ())
                    } else {
                        cont.resume(throwing: PocketRTError.status(st, String(cString: prt_status_message(st))))
                    }
                } catch {
                    cont.resume(throwing: error)
                }
            }
        }
    }

    /// Clear all non-contiguous pinned KV spans on the active session.
    public func clearPinnedSpans() {
        queue.sync {
            if let s = sharedSession {
                prt_session_clear_pinned_spans(s)
            }
        }
    }

    /// Number of active non-contiguous pinned KV spans on the reusable session.
    public var pinnedSpanCount: UInt32 {
        queue.sync {
            guard let s = sharedSession else { return 0 }
            return prt_session_pinned_span_count(s)
        }
    }

    /// Configure MIT Quest 16-token page bounding-box Far-Zone budget (`0` = exact full scan, `>0` = top-B pages).
    public func setQuestPageBudget(_ maxFarPages: UInt32) async throws {
        try await withCheckedThrowingContinuation { (cont: CheckedContinuation<Void, Error>) in
            queue.async {
                do {
                    let sess = try self.ensureSharedSessionLocked()
                    let st = prt_session_set_quest_page_budget(sess, maxFarPages)
                    if st == PRT_OK {
                        cont.resume(returning: ())
                    } else {
                        cont.resume(throwing: PocketRTError.status(st, String(cString: prt_status_message(st))))
                    }
                } catch {
                    cont.resume(throwing: error)
                }
            }
        }
    }

    /// Current MIT Quest Far-Zone page pruning budget (`0` = disabled / exact scan).
    public var questPageBudget: UInt32 {
        queue.sync {
            guard let s = try? ensureSharedSessionLocked() else { return 0 }
            return prt_session_quest_page_budget(s)
        }
    }

    /// Reset the reusable multi-turn conversation session and reclaim unused KV pages.
    public func resetConversation(keepPinnedPrefix: Bool = false) {
        queue.sync {
            if let s = sharedSession {
                prt_session_reset(s, keepPinnedPrefix)
                prt_session_trim_unused_kv(s)
            }
        }
    }

    /// Summarize the active resident KV context, rewind while preserving any pinned system prefix,
    /// re-seed the compacted memory exchange, and reclaim unused physical KV RAM pages via `madvise`.
    public func compactContext(
        instruction: String? = nil,
        maxSummaryTokens: UInt32 = 128
    ) async throws -> (summary: String, metrics: PocketPerfMetrics) {
        try await withCheckedThrowingContinuation { cont in
            queue.async {
                do {
                    let sess = try self.ensureSharedSessionLocked()
                    prt_session_clear_cancel(sess)
                    let cap = max(16384, Int(maxSummaryTokens) * 16)
                    var outBuf = [CChar](repeating: 0, count: cap)
                    var outLen: Int = 0
                    var cMetrics = prt_perf_metrics_t()
                    let code: prt_status_t
                    if let inst = instruction, !inst.isEmpty {
                        code = inst.withCString { iCStr in
                            prt_session_compact_context(
                                sess, iCStr, maxSummaryTokens, &outBuf, outBuf.count, &outLen, &cMetrics
                            )
                        }
                    } else {
                        code = prt_session_compact_context(
                            sess, nil, maxSummaryTokens, &outBuf, outBuf.count, &outLen, &cMetrics
                        )
                    }
                    if code == PRT_OK {
                        cont.resume(returning: (String(cString: outBuf), PocketPerfMetrics(cMetrics)))
                    } else {
                        cont.resume(throwing: PocketRTError.status(code, String(cString: prt_status_message(code))))
                    }
                } catch {
                    cont.resume(throwing: error)
                }
            }
        }
    }

    /// Persist active quantized KV cache & recurrent/PLE/QSA state to a compact `.kvsnap` file.
    public func saveKVSnapshot(to url: URL) async throws {
        try await withCheckedThrowingContinuation { (cont: CheckedContinuation<Void, Error>) in
            queue.async {
                guard let s = self.sharedSession else {
                    cont.resume(throwing: PocketRTError.status(PRT_ERR_INVALID_ARGUMENT, "No active session"))
                    return
                }
                let st = url.path.withCString { prt_session_save_kv_snapshot(s, $0) }
                if st == PRT_OK {
                    cont.resume(returning: ())
                } else {
                    cont.resume(throwing: PocketRTError.status(st, String(cString: prt_status_message(st))))
                }
            }
        }
    }

    /// Restore a saved `.kvsnap` file into the active conversation session (0 re-prefill on next turn).
    public func loadKVSnapshot(from url: URL) async throws {
        try await withCheckedThrowingContinuation { (cont: CheckedContinuation<Void, Error>) in
            queue.async {
                do {
                    let s = try self.ensureSharedSessionLocked()
                    let st = url.path.withCString { prt_session_load_kv_snapshot(s, $0) }
                    if st == PRT_OK {
                        cont.resume(returning: ())
                    } else {
                        cont.resume(throwing: PocketRTError.status(st, String(cString: prt_status_message(st))))
                    }
                } catch {
                    cont.resume(throwing: error)
                }
            }
        }
    }

    /// Thread-safe atomic cancellation for an active `generate` call.
    public func cancelActive() {
        sessionPtrLock.lock()
        let s = sharedSession
        sessionPtrLock.unlock()
        if let s {
            prt_session_cancel(s)
        }
    }

    /// General text / multi-image multimodal generation (set `continueConversation: true` for incremental multi-turn KV reuse!).
    public func generate(
        prompt: String,
        images: [CGImage] = [],
        maxNewTokens: UInt32 = 256,
        temperature: Float = 0.0,
        topK: UInt32 = 40,
        topP: Float = 0.95,
        minP: Float = 0.05,
        repeatPenalty: Float = 1.0,
        penaltyLastN: UInt32 = 64,
        continueConversation: Bool = false
    ) async throws -> (text: String, metrics: PocketPerfMetrics) {
        let rgbas: [(data: [UInt8], width: UInt32, height: UInt32)] = try images.map { cg in
            (data: try Self.makeRGBABuffer(from: cg), width: UInt32(cg.width), height: UInt32(cg.height))
        }
        return try await withCheckedThrowingContinuation { cont in
            queue.async {
                do {
                    let sess = try self.ensureSharedSessionLocked()
                    prt_session_clear_cancel(sess)

                    var opts = prt_default_generation_options()
                    opts.max_new_tokens = maxNewTokens
                    opts.temperature = temperature
                    opts.top_k = topK
                    opts.top_p = topP
                    opts.min_p = minP
                    opts.repeat_penalty = repeatPenalty
                    opts.penalty_last_n = penaltyLastN
                    opts.continue_conversation = continueConversation

                    let outCap = max(65536, Int(maxNewTokens) * 16)
                    var outBuf = [CChar](repeating: 0, count: outCap)
                    var outLen: Int = 0
                    var cMetrics = prt_perf_metrics_t()

                    let code = Self.withCImageViews(rgbas) { imgPtr, imgCount in
                        prompt.withCString { pCStr in
                            prt_session_generate_images(
                                sess, pCStr, imgPtr, imgCount, &opts, nil, nil,
                                &outBuf, outBuf.count, &outLen, &cMetrics
                            )
                        }
                    }
                    if code == PRT_OK {
                        cont.resume(returning: (String(cString: outBuf), PocketPerfMetrics(cMetrics)))
                    } else {
                        cont.resume(throwing: PocketRTError.status(code, String(cString: prt_status_message(code))))
                    }
                } catch {
                    cont.resume(throwing: error)
                }
            }
        }
    }

    private static func withCImageViews<R>(
        _ rgbas: [(data: [UInt8], width: UInt32, height: UInt32)],
        _ body: (UnsafePointer<prt_image_view_t>?, Int) -> R
    ) -> R {
        if rgbas.isEmpty {
            return body(nil, 0)
        }
        var views = [prt_image_view_t](repeating: prt_image_view_t(), count: rgbas.count)
        func pin(_ idx: Int) -> R {
            if idx == rgbas.count {
                return views.withUnsafeBufferPointer { buf in
                    body(buf.baseAddress, buf.count)
                }
            }
            return rgbas[idx].data.withUnsafeBytes { raw in
                var v = prt_image_view_t()
                v.format = PRT_PIXEL_RGBA8888
                v.width = rgbas[idx].width
                v.height = rgbas[idx].height
                v.stride_bytes = rgbas[idx].width * 4
                v.plane0_data = raw.bindMemory(to: UInt8.self).baseAddress
                views[idx] = v
                return pin(idx + 1)
            }
        }
        return pin(0)
    }

    /// Token-by-token streaming text generation via Swift Concurrency `AsyncThrowingStream`.
    public func generateStream(
        prompt: String,
        maxNewTokens: UInt32 = 256,
        temperature: Float = 0.0,
        topK: UInt32 = 40,
        topP: Float = 0.95,
        minP: Float = 0.05,
        repeatPenalty: Float = 1.0,
        penaltyLastN: UInt32 = 64,
        continueConversation: Bool = false
    ) -> AsyncThrowingStream<String, Error> {
        AsyncThrowingStream { continuation in
            let box = TokenStreamBox(continuation: continuation)
            continuation.onTermination = { [weak self] _ in
                box.cancel()
                self?.cancelActive()
            }
            queue.async {
                do {
                    let sess = try self.ensureSharedSessionLocked()
                    prt_session_clear_cancel(sess)

                    var opts = prt_default_generation_options()
                    opts.max_new_tokens = maxNewTokens
                    opts.temperature = temperature
                    opts.top_k = topK
                    opts.top_p = topP
                    opts.min_p = minP
                    opts.repeat_penalty = repeatPenalty
                    opts.penalty_last_n = penaltyLastN
                    opts.continue_conversation = continueConversation

                    var outLen: Int = 0
                    var cMetrics = prt_perf_metrics_t()
                    let rawBox = Unmanaged.passUnretained(box).toOpaque()
                    let code = prompt.withCString { pCStr in
                        prt_session_generate(sess, pCStr, nil, &opts, pocketSwiftTokenCallback, rawBox, nil, 0, &outLen, &cMetrics)
                    }
                    if code == PRT_OK || (code == PRT_ERR_CANCELLED && box.isCancelled) {
                        continuation.finish()
                    } else {
                        continuation.finish(throwing: PocketRTError.status(code, String(cString: prt_status_message(code))))
                    }
                } catch {
                    continuation.finish(throwing: error)
                }
            }
        }
    }

    /// High-level multi-turn chat with automatic GGUF chat template formatting and O(1) Auto-LCP KV prefix reuse.
    public func chat(
        messages: [PocketChatMessage],
        maxNewTokens: UInt32 = 256,
        temperature: Float = 0.0,
        topK: UInt32 = 40,
        topP: Float = 0.95,
        minP: Float = 0.05,
        repeatPenalty: Float = 1.0,
        penaltyLastN: UInt32 = 64,
        enableThinking: Bool = false
    ) async throws -> (text: String, metrics: PocketPerfMetrics) {
        try await withCheckedThrowingContinuation { cont in
            queue.async {
                do {
                    let sess = try self.ensureSharedSessionLocked()
                    prt_session_clear_cancel(sess)

                    var opts = prt_default_generation_options()
                    opts.max_new_tokens = maxNewTokens
                    opts.temperature = temperature
                    opts.top_k = topK
                    opts.top_p = topP
                    opts.min_p = minP
                    opts.repeat_penalty = repeatPenalty
                    opts.penalty_last_n = penaltyLastN
                    opts.continue_conversation = false // Auto-LCP reuses shared prefix across multi-turn messages!

                    let outCap = max(65536, Int(maxNewTokens) * 16)
                    var outBuf = [CChar](repeating: 0, count: outCap)
                    var outLen: Int = 0
                    var cMetrics = prt_perf_metrics_t()

                    let code = Self.withCMessages(messages) { cMsgs, count in
                        prt_session_chat(
                            sess, cMsgs, count, nil, &opts, enableThinking,
                            nil, nil, &outBuf, outBuf.count, &outLen, &cMetrics
                        )
                    }
                    if code == PRT_OK {
                        cont.resume(returning: (String(cString: outBuf), PocketPerfMetrics(cMetrics)))
                    } else {
                        cont.resume(throwing: PocketRTError.status(code, String(cString: prt_status_message(code))))
                    }
                } catch {
                    cont.resume(throwing: error)
                }
            }
        }
    }

    /// Streaming multi-turn chat with automatic GGUF chat template formatting and O(1) Auto-LCP KV prefix reuse.
    public func chatStream(
        messages: [PocketChatMessage],
        maxNewTokens: UInt32 = 256,
        temperature: Float = 0.0,
        topK: UInt32 = 40,
        topP: Float = 0.95,
        minP: Float = 0.05,
        repeatPenalty: Float = 1.0,
        penaltyLastN: UInt32 = 64,
        enableThinking: Bool = false
    ) -> AsyncThrowingStream<String, Error> {
        AsyncThrowingStream { continuation in
            let box = TokenStreamBox(continuation: continuation)
            continuation.onTermination = { [weak self] _ in
                box.cancel()
                self?.cancelActive()
            }
            queue.async {
                do {
                    let sess = try self.ensureSharedSessionLocked()
                    prt_session_clear_cancel(sess)

                    var opts = prt_default_generation_options()
                    opts.max_new_tokens = maxNewTokens
                    opts.temperature = temperature
                    opts.top_k = topK
                    opts.top_p = topP
                    opts.min_p = minP
                    opts.repeat_penalty = repeatPenalty
                    opts.penalty_last_n = penaltyLastN
                    opts.continue_conversation = false

                    var outLen: Int = 0
                    var cMetrics = prt_perf_metrics_t()
                    let rawBox = Unmanaged.passUnretained(box).toOpaque()
                    let code = Self.withCMessages(messages) { cMsgs, count in
                        prt_session_chat(
                            sess, cMsgs, count, nil, &opts, enableThinking,
                            pocketSwiftTokenCallback, rawBox, nil, 0, &outLen, &cMetrics
                        )
                    }
                    if code == PRT_OK || (code == PRT_ERR_CANCELLED && box.isCancelled) {
                        continuation.finish()
                    } else {
                        continuation.finish(throwing: PocketRTError.status(code, String(cString: prt_status_message(code))))
                    }
                } catch {
                    continuation.finish(throwing: error)
                }
            }
        }
    }

    /// Notify foreground/background transitions on iOS so Metal GPU never submits in background.
    public func notifyAppForeground(_ isForeground: Bool) {
        prt_engine_notify_app_foreground(handle, isForeground)
    }

    public func memoryStats() throws -> PocketMemoryStats {
        var st = prt_memory_stats_t()
        let code = prt_engine_get_memory_stats(handle, &st)
        guard code == PRT_OK else {
            throw PocketRTError.status(code, String(cString: prt_status_message(code)))
        }
        return PocketMemoryStats(
            mmapCleanWeightBytes: st.mmap_clean_weight_bytes,
            arenaCapacityBytes: st.arena_capacity_bytes,
            arenaPeakUsedBytes: st.arena_peak_used_bytes,
            kvCacheAllocatedBytes: st.kv_cache_allocated_bytes,
            osPhysFootprintBytes: st.os_phys_footprint_bytes,
            budgetLimitBytes: st.budget_limit_bytes,
            decodeHeapAllocCount: st.decode_heap_alloc_count
        )
    }

    /// Scenario 1: 3-Line Offline Receipt / Document / Screenshot -> Strongly-Typed Swift `Decodable`!
    public func extract<T: Decodable>(
        _ cgImage: CGImage,
        as type: T.Type,
        jsonSchema: String,
        instruction: String = "Extract structured fields as JSON."
    ) async throws -> (value: T, rawJSON: String, metrics: PocketPerfMetrics) {
        let rgba = try Self.makeRGBABuffer(from: cgImage)
        let width = UInt32(cgImage.width)
        let height = UInt32(cgImage.height)

        return try await withCheckedThrowingContinuation { cont in
            queue.async {
                do {
                    var session: OpaquePointer?
                    let sCode = prt_session_create(self.handle, &session)
                    guard sCode == PRT_OK, let sess = session else {
                        throw PocketRTError.status(sCode, String(cString: prt_status_message(sCode)))
                    }
                    defer { prt_session_destroy(sess) }

                    var outBuf = [CChar](repeating: 0, count: 65536)
                    var outLen: Int = 0
                    var cMetrics = prt_perf_metrics_t()

                    let code: prt_status_t = rgba.withUnsafeBytes { rawBuf in
                        var view = prt_image_view_t()
                        view.format = PRT_PIXEL_RGBA8888
                        view.width = width
                        view.height = height
                        view.stride_bytes = width * 4
                        view.plane0_data = rawBuf.bindMemory(to: UInt8.self).baseAddress
                        return instruction.withCString { instCStr in
                            jsonSchema.withCString { schemaCStr in
                                prt_extract_json(
                                    sess, &view, instCStr, schemaCStr,
                                    &outBuf, outBuf.count, &outLen, &cMetrics
                                )
                            }
                        }
                    }

                    guard code == PRT_OK else {
                        throw PocketRTError.status(code, String(cString: prt_status_message(code)))
                    }
                    let rawJSON = String(cString: outBuf)
                    guard let data = rawJSON.data(using: .utf8) else {
                        throw PocketRTError.utf8DecodingFailed
                    }
                    do {
                        let decoded = try JSONDecoder().decode(T.self, from: data)
                        cont.resume(returning: (decoded, rawJSON, PocketPerfMetrics(cMetrics)))
                    } catch {
                        throw PocketRTError.jsonDecodingFailed(error, rawJSON: rawJSON)
                    }
                } catch {
                    cont.resume(throwing: error)
                }
            }
        }
    }

    /// Zero-copy CVPixelBuffer overload (iOS Photos / VideoToolbox frames without CPU pixel copy!)
    public func extractJSON(
        pixelBuffer: CVPixelBuffer,
        jsonSchema: String,
        instruction: String = "Extract structured fields as JSON."
    ) throws -> (json: String, metrics: PocketPerfMetrics) {
        try queue.sync {
            var session: OpaquePointer?
            let sCode = prt_session_create(handle, &session)
            guard sCode == PRT_OK, let sess = session else {
                throw PocketRTError.status(sCode, String(cString: prt_status_message(sCode)))
            }
            defer { prt_session_destroy(sess) }

            var view = prt_image_view_t()
            view.width = UInt32(CVPixelBufferGetWidth(pixelBuffer))
            view.height = UInt32(CVPixelBufferGetHeight(pixelBuffer))
            view.platform_native_handle = Unmanaged.passUnretained(pixelBuffer).toOpaque()

            var outBuf = [CChar](repeating: 0, count: 65536)
            var outLen: Int = 0
            var cMetrics = prt_perf_metrics_t()

            let code = instruction.withCString { instCStr in
                jsonSchema.withCString { schemaCStr in
                    prt_extract_json(sess, &view, instCStr, schemaCStr, &outBuf, outBuf.count, &outLen, &cMetrics)
                }
            }
            guard code == PRT_OK else {
                throw PocketRTError.status(code, String(cString: prt_status_message(code)))
            }
            return (String(cString: outBuf), PocketPerfMetrics(cMetrics))
        }
    }

    /// Scenario 2: In-App Offline Function Calling & Intent Router (<300ms zero-cloud dispatch).
    public func routeToolCall(
        query: String,
        toolsJSON: String
    ) async throws -> (callJSON: String, metrics: PocketPerfMetrics) {
        try await withCheckedThrowingContinuation { cont in
            queue.async {
                var session: OpaquePointer?
                let sCode = prt_session_create(self.handle, &session)
                guard sCode == PRT_OK, let sess = session else {
                    cont.resume(throwing: PocketRTError.status(sCode, String(cString: prt_status_message(sCode))))
                    return
                }
                defer { prt_session_destroy(sess) }

                var outBuf = [CChar](repeating: 0, count: 65536)
                var outLen: Int = 0
                var cMetrics = prt_perf_metrics_t()

                let code = query.withCString { qCStr in
                    toolsJSON.withCString { tCStr in
                        prt_route_tool_call(sess, qCStr, nil, tCStr, &outBuf, outBuf.count, &outLen, &cMetrics)
                    }
                }
                if code == PRT_OK {
                    cont.resume(returning: (String(cString: outBuf), PocketPerfMetrics(cMetrics)))
                } else {
                    cont.resume(throwing: PocketRTError.status(code, String(cString: prt_status_message(code))))
                }
            }
        }
    }

    private static func makeRGBABuffer(from cgImage: CGImage) throws -> [UInt8] {
        let width = cgImage.width
        let height = cgImage.height
        guard width > 0, height > 0 else { throw PocketRTError.invalidCGImage }
        var buf = [UInt8](repeating: 0, count: width * height * 4)
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        guard let ctx = CGContext(
            data: &buf,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: width * 4,
            space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ) else {
            throw PocketRTError.invalidCGImage
        }
        ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: width, height: height))
        return buf
    }

    private static func withCMessages<R>(
        _ messages: [PocketChatMessage],
        _ body: (UnsafePointer<prt_chat_message_t>?, Int) throws -> R
    ) rethrows -> R {
        guard !messages.isEmpty else {
            return try body(nil, 0)
        }
        var roleDuplicated: [UnsafeMutablePointer<CChar>] = []
        var contentDuplicated: [UnsafeMutablePointer<CChar>] = []
        roleDuplicated.reserveCapacity(messages.count)
        contentDuplicated.reserveCapacity(messages.count)
        defer {
            for p in roleDuplicated { free(p) }
            for p in contentDuplicated { free(p) }
        }
        var cMsgs: [prt_chat_message_t] = []
        cMsgs.reserveCapacity(messages.count)
        for m in messages {
            let rPtr = strdup(m.role)!
            let cPtr = strdup(m.content)!
            roleDuplicated.append(rPtr)
            contentDuplicated.append(cPtr)
            cMsgs.append(prt_chat_message_t(role: UnsafePointer(rPtr), content: UnsafePointer(cPtr)))
        }
        return try cMsgs.withUnsafeBufferPointer { buf in
            try body(buf.baseAddress, buf.count)
        }
    }
}

private final class TokenStreamBox: @unchecked Sendable {
    private let continuation: AsyncThrowingStream<String, Error>.Continuation
    private let lock = NSLock()
    private var cancelled = false

    init(continuation: AsyncThrowingStream<String, Error>.Continuation) {
        self.continuation = continuation
    }

    var isCancelled: Bool {
        lock.lock()
        defer { lock.unlock() }
        return cancelled
    }

    func cancel() {
        lock.lock()
        cancelled = true
        lock.unlock()
    }

    func yield(_ piece: String) -> Bool {
        lock.lock()
        let isCanc = cancelled
        lock.unlock()
        if isCanc { return false }
        if !piece.isEmpty {
            continuation.yield(piece)
        }
        return true
    }
}

private let pocketSwiftTokenCallback: prt_token_callback_fn = { tokenUTF8, _, _, userData in
    guard let userData = userData else { return true }
    let box = Unmanaged<TokenStreamBox>.fromOpaque(userData).takeUnretainedValue()
    let piece = tokenUTF8.map { String(cString: $0) } ?? ""
    return box.yield(piece)
}
