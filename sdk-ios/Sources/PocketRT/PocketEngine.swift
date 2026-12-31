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
    case auto        = 0
    case cpuRef      = 1
    case kleidiAICPU = 2
    case metal       = 3
    case vulkan      = 4
}

public enum PocketMemoryTier: UInt32, Sendable {
    case auto        = 0
    case strict4GB   = 1 // <350MB dirty RAM (iPhone 13 safe)
    case balanced6GB = 2
    case pro8GB      = 3
}

public enum PocketKVQuant: UInt32, Sendable {
    case auto   = 0 // Auto: Q4_0 on 4GB Strict for >=2B models, Q8_0 otherwise
    case q8_0   = 1
    case q4_0   = 2
    case turbo3 = 3 // Hadamard-rotated 3.5-bit Lloyd-Max KV (-59% RAM vs Q8_0)
}

public struct PocketMemoryStats: Sendable {
    public let mmapCleanWeightBytes: UInt64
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
    private let queue = DispatchQueue(label: "org.pocketrt.engine", qos: .userInitiated)

    public static var version: String {
        String(cString: prt_version_string())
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
        if let s = sharedSession { prt_session_destroy(s) }
        prt_engine_destroy(handle)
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
                if self.sharedSession == nil {
                    var s: OpaquePointer?
                    let sc = prt_session_create(self.handle, &s)
                    guard sc == PRT_OK, let valid = s else {
                        cont.resume(throwing: PocketRTError.status(sc, String(cString: prt_status_message(sc))))
                        return
                    }
                    self.sharedSession = valid
                }
                guard let s = self.sharedSession else { return }
                let st = url.path.withCString { prt_session_load_kv_snapshot(s, $0) }
                if st == PRT_OK {
                    cont.resume(returning: ())
                } else {
                    cont.resume(throwing: PocketRTError.status(st, String(cString: prt_status_message(st))))
                }
            }
        }
    }

    /// Thread-safe atomic cancellation for an active `generate` call.
    public func cancelActive() {
        if let s = sharedSession {
            prt_session_cancel(s)
        }
    }

    /// General text / multimodal generation (set `continueConversation: true` for incremental multi-turn KV reuse!).
    public func generate(
        prompt: String,
        maxNewTokens: UInt32 = 256,
        temperature: Float = 0.0,
        continueConversation: Bool = false
    ) async throws -> (text: String, metrics: PocketPerfMetrics) {
        try await withCheckedThrowingContinuation { cont in
            queue.async {
                if self.sharedSession == nil {
                    var s: OpaquePointer?
                    let sCode = prt_session_create(self.handle, &s)
                    guard sCode == PRT_OK, let valid = s else {
                        cont.resume(throwing: PocketRTError.status(sCode, String(cString: prt_status_message(sCode))))
                        return
                    }
                    self.sharedSession = valid
                }
                guard let sess = self.sharedSession else { return }
                prt_session_clear_cancel(sess)

                var opts = prt_default_generation_options()
                opts.max_new_tokens = maxNewTokens
                opts.temperature = temperature
                opts.continue_conversation = continueConversation

                var outBuf = [CChar](repeating: 0, count: 65536)
                var outLen: Int = 0
                var cMetrics = prt_perf_metrics_t()

                let code = prompt.withCString { pCStr in
                    prt_session_generate(sess, pCStr, nil, &opts, nil, nil, &outBuf, outBuf.count, &outLen, &cMetrics)
                }
                if code == PRT_OK {
                    cont.resume(returning: (String(cString: outBuf), PocketPerfMetrics(cMetrics)))
                } else {
                    cont.resume(throwing: PocketRTError.status(code, String(cString: prt_status_message(code))))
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

                    var outBuf = [CChar](repeating: 0, count: 16384)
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

        var outBuf = [CChar](repeating: 0, count: 16384)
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

                var outBuf = [CChar](repeating: 0, count: 16384)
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
}
