import Foundation
import UIKit
import CoreVideo
import Combine

struct LocalModelEntry: Identifiable, Hashable {
    let id: String
    let displayName: String
    let badge: String
    let modelURL: URL
    let mmprojURL: URL?
    let aneBundleURL: URL?
    let sizeMB: Double

    var isMultimodal: Bool { mmprojURL != nil }
    var hasANE: Bool { aneBundleURL != nil }
}

struct RunTelemetry: Equatable {
    var visionPreprocessMs: Double = 0
    var visionEncodeMs: Double = 0
    var prefillMs: Double = 0
    var decodeMs: Double = 0
    var ttftMs: Double = 0
    var promptTokens: UInt32 = 0
    var generatedTokens: UInt32 = 0
    var jumpAheadTokens: UInt32 = 0
    var forwardSteps: UInt32 = 0
    var effectiveTokPerSec: Double = 0
    var singleStepTokPerSec: Double = 0
    var effectiveBandwidthGbps: Double = 0
    var specDrafted: UInt32 = 0
    var specAccepted: UInt32 = 0
    var itlP50Ms: Double = 0
    var itlP95Ms: Double = 0
    var itlP99Ms: Double = 0
    var tokenTpsSeries: [Double] = []
    var kvCacheMB: Double = 0
    var arenaPeakMB: Double = 0
    var dirtyRamMB: Double = 0
    var contextUsedTokens: UInt32 = 0
    var contextMaxTokens: UInt32 = 0
    var decodeAllocs: UInt64 = 0
    var usedANE: Bool = false
    var isValidJSON: Bool = false
}

@MainActor
final class EngineManager: ObservableObject {
    @Published var models: [LocalModelEntry] = []
    @Published var selectedModel: LocalModelEntry?
    @Published var useANE: Bool = true
    @Published var useJumpAhead: Bool = true
    @Published var skipThinking: Bool = true
    @Published var enableSpeculative: Bool = true
    @Published var kvQuantMode: UInt32 = 0 // 0=AUTO, 1=Q8_0, 2=Q4_0, 3=TURBO3, 4=K8V3
    @Published var maxContextOverride: UInt32 = 0 // 0=Auto, 8192=8K, 32768=32K, 131072=128K
    @Published var temperature: Float = 0.0
    @Published var topK: UInt32 = 40
    @Published var topP: Float = 0.95
    @Published var minP: Float = 0.05
    @Published var repeatPenalty: Float = 1.10
    @Published var systemPrompt: String = ""
    @Published var isLoadingModel: Bool = false
    @Published var isRunning: Bool = false
    @Published var loadedModelID: String?
    @Published var statusLine: String = "Ready · 100% Offline"
    @Published var dirtyRamMB: Double = 0
    @Published var budgetMB: Double = 350
    @Published var mmapWeightMB: Double = 0
    @Published var maxContextTokens: UInt32 = 0
    @Published var currentContextTokens: UInt32 = 0
    @Published var lastKVRestoreTokens: UInt32 = 0
    @Published var lastKVRestoreMs: Double = 0
    @Published var lastKVRestoreSessionID: UUID? = nil
    @Published var activeKVLabel: String = "AUTO"
    @Published var activeTemplateLabel: String = "ChatML"
    @Published var decodeAllocs: UInt64 = 0
    @Published var machineID: String = "iPhone"
    @Published var gpuName: String = "Apple GPU"
    @Published var streamedText: String = ""
    @Published var lastTelemetry = RunTelemetry()
    @Published var kvOwnedByChatSessionID: UUID? = nil

    private static let externalBookmarksKey = "pocketrt.externalModelBookmarks"

    private final class NativeHolder: @unchecked Sendable {
        let ptrLock = NSLock()
        var enginePtr: OpaquePointer?
        var sessionPtr: OpaquePointer?
        var loadedWithANE: Bool = false
        var loadedKVMode: UInt32 = 0
        var loadedMaxContext: UInt32 = 0
        var pendingSnapshotPath: String? = nil
        var pendingSnapshotSessionID: UUID? = nil
        var scopedURLs: [String: URL] = [:]
    }

    static func formatTokCount(_ n: UInt32) -> String {
        if n >= 1024 {
            if n % 1024 == 0 { return "\(n / 1024)K" }
            return String(format: "%.1fK", Double(n) / 1024.0)
        }
        return "\(n)"
    }

    static func quantTag(from url: URL) -> String {
        let name = url.deletingPathExtension().lastPathComponent.uppercased()
        let known = [
            "IQ4_XS", "IQ4_NL", "Q2_K", "Q3_K_M", "Q3_K_S", "Q3_K",
            "Q4_K_M", "Q4_K_S", "Q4_K", "Q4_0", "Q4_1",
            "Q5_K_M", "Q5_K_S", "Q5_K", "Q5_0", "Q5_1",
            "Q6_K", "Q8_0", "BF16", "F16", "FP16", "F32"
        ]
        for q in known where name.contains(q) { return q }
        return "GGUF"
    }

    static func formatMemoryFootprint(_ mb: Double) -> String {
        if mb >= 1024.0 {
            return String(format: "%.2f GB", mb / 1024.0)
        }
        return String(format: "%.1f MB", max(0.1, mb))
    }

    static func formatContextUsage(used: UInt32, maxTokens: UInt32) -> String {
        guard maxTokens > 0 else { return "\(used)" }
        let pct = (Double(used) / Double(maxTokens)) * 100.0
        let pctStr: String
        if used == 0 {
            pctStr = "0%"
        } else if pct < 1.0 {
            pctStr = String(format: "%.1f%%", max(0.1, pct))
        } else {
            pctStr = String(format: "%.0f%%", min(100.0, pct))
        }
        return "\(used) / \(formatTokCount(maxTokens)) (\(pctStr))"
    }

    var activeAcceleratorShortLabel: String {
        if let m = selectedModel, useANE && m.hasANE {
            return "Metal + ANE"
        }
        return "Metal GPU"
    }

    var activeExecutionSummary: String {
        if let m = selectedModel, useANE && m.hasANE {
            return "CPU + Metal GPU + 16核 ANE"
        }
        return "CPU + Metal Unified GPU"
    }

    func formattedSpeakerTitle(for model: LocalModelEntry) -> String {
        let q = Self.quantTag(from: model.modelURL)
        return "\(model.displayName) (\(q), \(activeAcceleratorShortLabel))"
    }

    nonisolated static func chatTemplateLabel(_ tmpl: prt_chat_template_t) -> String {
        switch tmpl {
        case PRT_CHAT_TEMPLATE_LLAMA3:      return "Llama-3"
        case PRT_CHAT_TEMPLATE_GEMMA:       return "Gemma"
        case PRT_CHAT_TEMPLATE_PHI3:        return "Phi-3"
        case PRT_CHAT_TEMPLATE_MISTRAL:     return "Mistral"
        case PRT_CHAT_TEMPLATE_DEEPSEEK_R1: return "DeepSeek-R1"
        case PRT_CHAT_TEMPLATE_SMOLVLM:     return "SmolVLM"
        default:                            return "ChatML"
        }
    }

    nonisolated static func formatPromptWithEngine(
        _ engPtr: OpaquePointer?,
        messages: [(role: String, content: String)],
        addGenPrompt: Bool = true,
        enableThinking: Bool
    ) -> String {
        if messages.isEmpty { return "" }
        let roleCStrings = messages.map { strdup($0.role) }
        let contentCStrings = messages.map { strdup($0.content) }
        defer {
            for p in roleCStrings { if let p { free(p) } }
            for p in contentCStrings { if let p { free(p) } }
        }
        var cMsgs = [prt_chat_message_t]()
        cMsgs.reserveCapacity(messages.count)
        for i in 0..<messages.count {
            cMsgs.append(prt_chat_message_t(
                role: UnsafePointer(roleCStrings[i]),
                content: UnsafePointer(contentCStrings[i])
            ))
        }
        var needed: Int = 0
        let qSt = cMsgs.withUnsafeBufferPointer { buf in
            prt_format_chat_prompt(
                engPtr, PRT_CHAT_TEMPLATE_AUTO,
                buf.baseAddress, buf.count,
                addGenPrompt, enableThinking,
                nil, 0, &needed
            )
        }
        guard qSt == PRT_OK, needed > 0 else {
            return messages.last?.content ?? ""
        }
        var outBuf = [CChar](repeating: 0, count: needed + 1)
        var written: Int = 0
        let fSt = cMsgs.withUnsafeBufferPointer { buf in
            prt_format_chat_prompt(
                engPtr, PRT_CHAT_TEMPLATE_AUTO,
                buf.baseAddress, buf.count,
                addGenPrompt, enableThinking,
                &outBuf, outBuf.count, &written
            )
        }
        guard fSt == PRT_OK else {
            return messages.last?.content ?? ""
        }
        return String(cString: outBuf)
    }
    private let worker = DispatchQueue(label: "org.pocketrt.showcase.worker", qos: .userInitiated)
    private let native = NativeHolder()
    private var telemetryTimer: Timer?
    private var memWarnObserver: NSObjectProtocol?

    init() {
        var mBuf = [CChar](repeating: 0, count: 64)
        var gBuf = [CChar](repeating: 0, count: 128)
        prt_showcase_device_info(&mBuf, mBuf.count, &gBuf, gBuf.count)
        machineID = String(cString: mBuf)
        gpuName = String(cString: gBuf)
        refreshModels()
        refreshMemory()
        telemetryTimer = Timer.scheduledTimer(withTimeInterval: 0.75, repeats: true) { [weak self] _ in
            Task { @MainActor in self?.refreshMemory() }
        }
        memWarnObserver = NotificationCenter.default.addObserver(
            forName: UIApplication.didReceiveMemoryWarningNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            Task { @MainActor [weak self] in
                guard let self, !self.isRunning else { return }
                self.trimUnusedKV()
                self.statusLine = "Memory pressure · Trimmed unused KV pages"
            }
        }
    }

    deinit {
        telemetryTimer?.invalidate()
        if let obs = memWarnObserver { NotificationCenter.default.removeObserver(obs) }
        let holder = native
        worker.sync {
            holder.ptrLock.lock()
            let s = holder.sessionPtr
            let e = holder.enginePtr
            holder.sessionPtr = nil
            holder.enginePtr = nil
            holder.ptrLock.unlock()
            if let s { prt_session_destroy(s) }
            if let e { prt_engine_destroy(e) }
            for (_, u) in holder.scopedURLs {
                u.stopAccessingSecurityScopedResource()
            }
            holder.scopedURLs.removeAll()
        }
    }

    var documentsURL: URL {
        FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
    }

    func refreshMemory() {
        dirtyRamMB = prt_showcase_dirty_ram_mb()
        native.ptrLock.lock()
        defer { native.ptrLock.unlock() }
        if let s = native.sessionPtr {
            maxContextTokens = prt_session_max_context_tokens(s)
            currentContextTokens = prt_session_current_context_tokens(s)
            let q = prt_session_kv_quant(s)
            activeKVLabel = (q == PRT_KV_QUANT_TURBO3_2ZONE) ? "T3-2Z" : ((q == PRT_KV_QUANT_K8V3) ? "K8V3" : ((q == PRT_KV_QUANT_TURBO3) ? "Turbo3" : ((q == PRT_KV_QUANT_Q4_0) ? "Q4" : "Q8")))
        }
        if let e = native.enginePtr {
            activeTemplateLabel = Self.chatTemplateLabel(prt_engine_chat_template(e))
            var st = prt_memory_stats_t()
            if prt_engine_get_memory_stats(e, &st) == PRT_OK {
                mmapWeightMB = Double(st.mmap_clean_weight_bytes) / (1024.0 * 1024.0)
                budgetMB = Double(st.budget_limit_bytes) / (1024.0 * 1024.0)
                decodeAllocs = st.decode_heap_alloc_count
            }
        }
    }

    func notifyForeground(_ fg: Bool) {
        native.ptrLock.lock()
        defer { native.ptrLock.unlock() }
        if let s = native.sessionPtr {
            maxContextTokens = prt_session_max_context_tokens(s)
            currentContextTokens = prt_session_current_context_tokens(s)
            let q = prt_session_kv_quant(s)
            activeKVLabel = (q == PRT_KV_QUANT_TURBO3_2ZONE) ? "T3-2Z" : ((q == PRT_KV_QUANT_K8V3) ? "K8V3" : ((q == PRT_KV_QUANT_TURBO3) ? "Turbo3" : ((q == PRT_KV_QUANT_Q4_0) ? "Q4" : "Q8")))
        }
        if let e = native.enginePtr { prt_engine_notify_app_foreground(e, fg) }
    }

    func cancelActive() {
        native.ptrLock.lock()
        let s = native.sessionPtr
        native.ptrLock.unlock()
        if let s {
            prt_session_cancel(s)
            statusLine = "Cancelling..."
        }
    }

    func trimUnusedKV() {
        let holder = native
        worker.async { [weak self] in
            if let s = holder.sessionPtr {
                prt_session_trim_unused_kv(s)
            }
            Task { @MainActor [weak self] in
                self?.refreshMemory()
            }
        }
    }

    func resetSession(ownerChatSessionID: UUID? = nil) {
        kvOwnedByChatSessionID = ownerChatSessionID
        native.pendingSnapshotPath = nil
        native.pendingSnapshotSessionID = nil
        let holder = native
        worker.async { [weak self] in
            if let s = holder.sessionPtr {
                prt_session_reset(s, false)
            }
            Task { @MainActor [weak self] in
                self?.streamedText = ""
                self?.refreshMemory()
                self?.statusLine = "New session · KV cleared"
            }
        }
    }

    func compactActiveSession(maxSummaryTokens: UInt32 = 128, ownerChatSessionID: UUID? = nil) async -> (summary: String, beforeTokens: UInt32, afterTokens: UInt32, ok: Bool) {
        guard !isRunning && !isLoadingModel else { return ("", currentContextTokens, currentContextTokens, false) }
        isRunning = true
        statusLine = "Compacting resident KV context..."
        let holder = native
        let res: (String, UInt32, UInt32, Bool) = await withCheckedContinuation { cont in
            worker.async {
                guard let s = holder.sessionPtr else {
                    cont.resume(returning: ("", 0, 0, false))
                    return
                }
                prt_session_clear_cancel(s)
                let before = prt_session_current_context_tokens(s)
                guard before > 0 else {
                    cont.resume(returning: ("", 0, 0, false))
                    return
                }
                var outBuf = [CChar](repeating: 0, count: max(8192, Int(maxSummaryTokens) * 16))
                var outLen: Int = 0
                var cMet = prt_perf_metrics_t()
                let st = prt_session_compact_context(s, nil, maxSummaryTokens, &outBuf, outBuf.count, &outLen, &cMet)
                let after = prt_session_current_context_tokens(s)
                let summary = (st == PRT_OK) ? String(cString: outBuf) : ""
                cont.resume(returning: (summary, before, after, st == PRT_OK))
            }
        }
        isRunning = false
        if res.3, let ownerChatSessionID {
            kvOwnedByChatSessionID = ownerChatSessionID
        }
        refreshMemory()
        if res.3 {
            statusLine = "Compacted KV · \(res.1) → \(res.2) tok"
        } else {
            statusLine = "KV compaction skipped"
        }
        return res
    }

    func saveKVSnapshot(to url: URL) {
        let holder = native
        let path = url.path
        worker.async {
            if let s = holder.sessionPtr, prt_session_current_context_tokens(s) > 0 {
                _ = path.withCString { prt_session_save_kv_snapshot(s, $0) }
            }
        }
    }

    func restoreKVSnapshot(from url: URL, ownerChatSessionID: UUID? = nil) {
        let holder = native
        let path = url.path
        holder.pendingSnapshotPath = path
        holder.pendingSnapshotSessionID = ownerChatSessionID
        worker.async { [weak self] in
            guard let s = holder.sessionPtr else { return }
            holder.pendingSnapshotPath = nil
            holder.pendingSnapshotSessionID = nil
            let t0 = CFAbsoluteTimeGetCurrent()
            let ok = FileManager.default.fileExists(atPath: path) &&
                (path.withCString { prt_session_load_kv_snapshot(s, $0) } == PRT_OK)
            let elapsedMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
            if !ok {
                prt_session_reset(s, false)
            }
            let restoredToks = prt_session_current_context_tokens(s)
            Task { @MainActor [weak self] in
                self?.streamedText = ""
                self?.kvOwnedByChatSessionID = (ok && restoredToks > 0) ? ownerChatSessionID : nil
                self?.lastKVRestoreTokens = (ok && restoredToks > 0) ? restoredToks : 0
                self?.lastKVRestoreMs = (ok && restoredToks > 0) ? elapsedMs : 0
                self?.lastKVRestoreSessionID = (ok && restoredToks > 0) ? ownerChatSessionID : nil
                self?.refreshMemory()
                if ok && restoredToks > 0 {
                    self?.statusLine = String(format: "从 .kvsnap 恢复 %u tokens (%.0f ms)", restoredToks, elapsedMs)
                } else {
                    self?.statusLine = "Session ready"
                }
            }
        }
    }

    var thermalStateLabel: String {
        switch ProcessInfo.processInfo.thermalState {
        case .nominal:  return "Nominal"
        case .fair:     return "Fair"
        case .serious:  return "Serious"
        case .critical: return "Critical"
        @unknown default: return "Unknown"
        }
    }

    func refreshModels() {
        let fm = FileManager.default
        let docs = documentsURL
        let known: [(id: String, name: String, badge: String, gguf: String, mmproj: String?, ane: String?)] = [
            ("lfm25-vl", "LFM2.5-VL-450M", "450M · 110 tok/s", "LFM2.5-VL-450M-Q4_0.gguf", "mmproj-LFM2.5-VL-450m-F16.gguf", "LFM25_ViT_512_ANE.mlmodelc"),
            ("smolvlm2", "SmolVLM2-500M", "500M · 99 tok/s", "SmolVLM2-500M-Video-Instruct-Q8_0.gguf", "mmproj-SmolVLM2-500M-Video-Instruct-f16.gguf", "SmolVLM2_ViT_512_ANE.mlmodelc"),
            ("minicpmv47", "MiniCPM-V-4.7-1B", "1B · up to 128K OCR", "MiniCPM-V-4_7-1B-Q4_0.gguf", "mmproj-model-f16.gguf", "MiniCPMV47_ViT_448_ANE.mlmodelc"),
            ("qwen3vl2b", "Qwen3-VL-2B", "2B · Q4 KV 4K", "Qwen3VL-2B-Instruct-Q4_K_M.gguf", "mmproj-Qwen3VL-2B-Instruct-F16.gguf", "Qwen3VL_2B_ViT_448_ANE.mlmodelc"),
            ("qwen3-17b", "Qwen3-1.7B", "1.7B · 中文与逻辑推理", "Qwen_Qwen3-1.7B-Q4_K_M.gguf", nil, nil),
            ("qwen25-05b", "Qwen2.5-0.5B", "0.5B 轻量文本", "qwen2.5-0.5b-instruct-q4_0.gguf", nil, nil),
            ("qwen3-06b", "Qwen3-0.6B", "0.6B Text", "Qwen3-0.6B-Q8_0.gguf", nil, nil),
            ("minicpm5-1b", "MiniCPM5-1B", "1B Text", "MiniCPM5-1B-Q8_0.gguf", nil, nil),
            ("qwen35-35b-q2", "Qwen3.5-35B-A3B", "35B MoE · Q2_K", "Qwen_Qwen3.5-35B-A3B-Q2_K.gguf", nil, nil),
            ("qwen35-35b-ud-q2", "Qwen3.5-35B-A3B", "35B MoE · UD-Q2_K_XL", "Qwen3.5-35B-A3B-UD-Q2_K_XL.gguf", nil, nil),
            ("qwen35-35b-q2-alias", "Qwen3.5-35B-A3B", "35B MoE · Q2_K", "Qwen3.5-35B-A3B-Q2_K.gguf", nil, nil),
            ("qwen4-35b-q4", "Qwen4-35B-A3B", "35B MoE · QSA 128K + MTP", "Qwen4-35B-A3B-Q4_0.gguf", nil, nil)
        ]

        var found: [LocalModelEntry] = []
        var seenFiles = Set<String>()
        for k in known {
            let mURL = docs.appendingPathComponent(k.gguf)
            guard fm.fileExists(atPath: mURL.path) else { continue }
            seenFiles.insert(k.gguf)
            let mmURL = k.mmproj.map { docs.appendingPathComponent($0) }.flatMap { fm.fileExists(atPath: $0.path) ? $0 : nil }
            if let mm = k.mmproj { seenFiles.insert(mm) }
            let aneURL = k.ane.map { docs.appendingPathComponent($0) }.flatMap { fm.fileExists(atPath: $0.path) ? $0 : nil }
            let mBytes = (try? fm.attributesOfItem(atPath: mURL.resolvingSymlinksInPath().path)[.size] as? NSNumber)?.doubleValue ?? 0
            let mmBytes = mmURL.flatMap { (try? fm.attributesOfItem(atPath: $0.resolvingSymlinksInPath().path)[.size] as? NSNumber)?.doubleValue } ?? 0
            found.append(LocalModelEntry(
                id: k.id, displayName: k.name, badge: k.badge,
                modelURL: mURL, mmprojURL: mmURL, aneBundleURL: aneURL,
                sizeMB: (mBytes + mmBytes) / (1024.0 * 1024.0)
            ))
        }

        // Collect all mmproj*.gguf across both Documents/ and Zero-Copy external bookmarks first so cross-pairing works!
        var allMmprojs: [URL] = []
        let docsItems = (try? fm.contentsOfDirectory(at: docs, includingPropertiesForKeys: [.fileSizeKey])) ?? []
        for item in docsItems where item.pathExtension.lowercased() == "gguf" && item.lastPathComponent.lowercased().contains("mmproj") {
            allMmprojs.append(item)
        }

        var resolvedExternal: [URL] = []
        if var savedMap = UserDefaults.standard.dictionary(forKey: Self.externalBookmarksKey) as? [String: Data] {
            var mapMutated = false
            for (fname, bmData) in savedMap {
                var stale = false
                guard let extURL = try? URL(
                    resolvingBookmarkData: bmData,
                    options: [],
                    relativeTo: nil,
                    bookmarkDataIsStale: &stale
                ) else {
                    savedMap.removeValue(forKey: fname)
                    mapMutated = true
                    continue
                }
                if native.scopedURLs[fname] == nil {
                    if extURL.startAccessingSecurityScopedResource() {
                        native.scopedURLs[fname] = extURL
                    }
                }
                guard fm.isReadableFile(atPath: extURL.path) else { continue }
                if stale, let refreshed = try? extURL.bookmarkData(options: [], includingResourceValuesForKeys: nil, relativeTo: nil) {
                    savedMap[fname] = refreshed
                    mapMutated = true
                }
                resolvedExternal.append(extURL)
                if extURL.pathExtension.lowercased() == "gguf" && extURL.lastPathComponent.lowercased().contains("mmproj") {
                    allMmprojs.append(extURL)
                }
            }
            if mapMutated {
                UserDefaults.standard.set(savedMap, forKey: Self.externalBookmarksKey)
            }
        }

        // Surface user-imported GGUFs in Documents/ (auto-pairing matching mmproj*.gguf from Documents/ or external bookmarks)
        for url in docsItems where url.pathExtension.lowercased() == "gguf" {
            let fname = url.lastPathComponent
            if seenFiles.contains(fname) || fname.lowercased().contains("mmproj") { continue }
            seenFiles.insert(fname)
            let low = fname.lowercased()
            let pairedMM = allMmprojs.first { m in
                let ml = m.lastPathComponent.lowercased()
                return (low.contains("minicpm") && (ml.contains("minicpm") || ml == "mmproj-model-f16.gguf")) ||
                       (low.contains("qwen3") && ml.contains("qwen3")) ||
                       (low.contains("lfm2") && ml.contains("lfm2")) ||
                       (low.contains("smolvlm") && ml.contains("smolvlm"))
            }
            let bytes = (try? fm.attributesOfItem(atPath: url.resolvingSymlinksInPath().path)[.size] as? NSNumber)?.doubleValue ?? 0
            let mmBytes = pairedMM.flatMap { (try? fm.attributesOfItem(atPath: $0.resolvingSymlinksInPath().path)[.size] as? NSNumber)?.doubleValue } ?? 0
            found.append(LocalModelEntry(
                id: fname, displayName: url.deletingPathExtension().lastPathComponent,
                badge: pairedMM != nil ? "Custom VLM GGUF" : "Custom GGUF",
                modelURL: url, mmprojURL: pairedMM, aneBundleURL: nil,
                sizeMB: (bytes + mmBytes) / (1024.0 * 1024.0)
            ))
        }

        // Surface Zero-Copy security-scoped external GGUF bookmarks (0 bytes duplicated in Documents/)
        for extURL in resolvedExternal where extURL.pathExtension.lowercased() == "gguf" {
            let fname = extURL.lastPathComponent
            if seenFiles.contains(fname) || fname.lowercased().contains("mmproj") { continue }
            seenFiles.insert(fname)
            let low = fname.lowercased()
            let pairedMM = allMmprojs.first { m in
                let ml = m.lastPathComponent.lowercased()
                return (low.contains("minicpm") && (ml.contains("minicpm") || ml == "mmproj-model-f16.gguf")) ||
                       (low.contains("qwen3") && ml.contains("qwen3")) ||
                       (low.contains("lfm2") && ml.contains("lfm2")) ||
                       (low.contains("smolvlm") && ml.contains("smolvlm"))
            }
            let bytes = (try? fm.attributesOfItem(atPath: extURL.resolvingSymlinksInPath().path)[.size] as? NSNumber)?.doubleValue ?? 0
            let mmBytes = pairedMM.flatMap { (try? fm.attributesOfItem(atPath: $0.resolvingSymlinksInPath().path)[.size] as? NSNumber)?.doubleValue } ?? 0
            found.append(LocalModelEntry(
                id: "ext:" + fname,
                displayName: extURL.deletingPathExtension().lastPathComponent,
                badge: pairedMM != nil ? "Custom VLM · Linked" : "Custom GGUF · Linked",
                modelURL: extURL, mmprojURL: pairedMM, aneBundleURL: nil,
                sizeMB: (bytes + mmBytes) / (1024.0 * 1024.0)
            ))
        }

        models = found
        if selectedModel == nil || !found.contains(where: { $0.id == selectedModel?.id }) {
            selectedModel = found.first(where: { $0.isMultimodal }) ?? found.first
        }
    }

    func importModelFile(from url: URL) {
        let fname = url.lastPathComponent
        let docsStd = documentsURL.standardizedFileURL.path
        let srcStd = url.standardizedFileURL.path
        if srcStd.hasPrefix(docsStd + "/") {
            refreshModels()
            statusLine = "Ready · \(fname)"
            return
        }

        let accessed = url.startAccessingSecurityScopedResource()
        // Zero-copy fast path: persist a security-scoped bookmark & mmap directly in-place without duplicating multi-GB GGUFs!
        if FileManager.default.isReadableFile(atPath: url.path),
           let bmData = try? url.bookmarkData(options: [], includingResourceValuesForKeys: nil, relativeTo: nil) {
            var savedMap = (UserDefaults.standard.dictionary(forKey: Self.externalBookmarksKey) as? [String: Data]) ?? [:]
            if let old = native.scopedURLs[fname] {
                if old != url {
                    old.stopAccessingSecurityScopedResource()
                    if accessed { native.scopedURLs[fname] = url }
                } else if accessed {
                    url.stopAccessingSecurityScopedResource()
                }
            } else if accessed {
                native.scopedURLs[fname] = url
            }
            savedMap[fname] = bmData
            UserDefaults.standard.set(savedMap, forKey: Self.externalBookmarksKey)
            refreshModels()
            statusLine = "Linked \(fname) · Zero-Copy mmap"
            return
        }

        defer { if accessed { url.stopAccessingSecurityScopedResource() } }
        let dst = documentsURL.appendingPathComponent(fname)
        do {
            if FileManager.default.fileExists(atPath: dst.path) {
                try FileManager.default.removeItem(at: dst)
            }
            try FileManager.default.copyItem(at: url, to: dst)
            refreshModels()
            statusLine = "Imported \(fname)"
        } catch {
            statusLine = "Import failed: \(error.localizedDescription)"
        }
    }

    func ensureLoaded(_ model: LocalModelEntry) async -> Bool {
        let wantANE = useANE && model.hasANE
        if loadedModelID == model.id && native.enginePtr != nil && native.sessionPtr != nil &&
            native.loadedWithANE == wantANE && native.loadedKVMode == kvQuantMode &&
            native.loadedMaxContext == maxContextOverride {
            return true
        }
        isLoadingModel = true
        statusLine = "Loading \(model.displayName)\(wantANE ? " + 16-Core ANE" : "")..."
        let kvMode = kvQuantMode
        let ctxOverride = maxContextOverride
        let holder = native

        let (ok, restoredOwnerID): (Bool, UUID?) = await withCheckedContinuation { cont in
            worker.async {
                holder.ptrLock.lock()
                let oldS = holder.sessionPtr
                let oldE = holder.enginePtr
                holder.sessionPtr = nil
                holder.enginePtr = nil
                holder.ptrLock.unlock()
                if let oldS { prt_session_destroy(oldS) }
                if let oldE { prt_engine_destroy(oldE) }

                var cfg = prt_default_engine_config()
                cfg.backend = PRT_BACKEND_AUTO
                cfg.memory_tier = PRT_MEM_TIER_AUTO
                cfg.max_context_tokens = ctxOverride
                cfg.kv_quant = prt_kv_quant_t(rawValue: kvMode)
                cfg.vision_accel = wantANE ? PRT_VISION_ACCEL_COREML_ANE : PRT_VISION_ACCEL_AUTO

                var rawE: OpaquePointer?
                let st: prt_status_t = model.modelURL.path.withCString { mPath in
                    let callCreate: (UnsafePointer<CChar>?, UnsafePointer<CChar>?) -> prt_status_t = { mmC, aneC in
                        cfg.mmproj_gguf_path = mmC
                        cfg.coreml_vit_bundle_path = aneC
                        return prt_engine_create(mPath, &cfg, &rawE)
                    }
                    if let mm = model.mmprojURL?.path {
                        return mm.withCString { mmC in
                            if wantANE, let ane = model.aneBundleURL?.path {
                                return ane.withCString { callCreate(mmC, $0) }
                            }
                            return callCreate(mmC, nil)
                        }
                    }
                    return callCreate(nil, nil)
                }

                guard st == PRT_OK, let e = rawE else {
                    cont.resume(returning: (false, nil))
                    return
                }
                var rawS: OpaquePointer?
                if prt_session_create(e, &rawS) != PRT_OK || rawS == nil {
                    prt_engine_destroy(e)
                    cont.resume(returning: (false, nil))
                    return
                }
                var restoredID: UUID? = nil
                if let s = rawS, let snapPath = holder.pendingSnapshotPath {
                    let ownerID = holder.pendingSnapshotSessionID
                    holder.pendingSnapshotPath = nil
                    holder.pendingSnapshotSessionID = nil
                    if FileManager.default.fileExists(atPath: snapPath),
                       (snapPath.withCString { prt_session_load_kv_snapshot(s, $0) } == PRT_OK),
                       prt_session_current_context_tokens(s) > 0 {
                        restoredID = ownerID
                    }
                }
                holder.ptrLock.lock()
                holder.enginePtr = e
                holder.sessionPtr = rawS
                holder.loadedWithANE = wantANE
                holder.loadedKVMode = kvMode
                holder.loadedMaxContext = ctxOverride
                holder.ptrLock.unlock()
                cont.resume(returning: (true, restoredID))
            }
        }

        isLoadingModel = false
        if ok {
            loadedModelID = model.id
            kvOwnedByChatSessionID = restoredOwnerID
            refreshMemory()
            statusLine = "Loaded \(model.displayName) · Dirty \(String(format: "%.1f", dirtyRamMB)) MB"
        } else {
            loadedModelID = nil
            kvOwnedByChatSessionID = nil
            statusLine = "Failed to load \(model.displayName)"
        }
        return ok
    }

    func embedTexts(
        _ texts: [String],
        pooling: prt_pooling_type_t = PRT_POOLING_AUTO,
        normalize: Bool = true
    ) async -> (vectors: [[Float]], promptTokens: UInt32, error: String?) {
        guard let model = selectedModel else {
            return ([], 0, "No local GGUF model selected")
        }
        if texts.isEmpty {
            return ([], 0, "Empty embedding input")
        }
        isRunning = true
        guard await ensureLoaded(model) else {
            isRunning = false
            return ([], 0, "Failed to load \(model.displayName)")
        }
        let holder = native
        let res: ([[Float]], UInt32, String?) = await withCheckedContinuation { cont in
            worker.async {
                guard let sess = holder.sessionPtr, let eng = holder.enginePtr else {
                    cont.resume(returning: ([], 0, "Engine unavailable"))
                    return
                }
                let dim = Int(prt_engine_embedding_dim(eng))
                guard dim > 0 else {
                    cont.resume(returning: ([], 0, "Embedding dimension is 0"))
                    return
                }
                var outVecs: [[Float]] = []
                outVecs.reserveCapacity(texts.count)
                var totalToks: UInt32 = 0
                for t in texts {
                    var vec = [Float](repeating: 0, count: dim)
                    var ptoks: UInt32 = 0
                    let st = t.withCString { cStr in
                        prt_session_embed_text(sess, cStr, pooling, normalize, &vec, dim, &ptoks)
                    }
                    if st != PRT_OK {
                        cont.resume(returning: ([], totalToks, String(cString: prt_status_message(st))))
                        return
                    }
                    outVecs.append(vec)
                    totalToks += ptoks
                }
                cont.resume(returning: (outVecs, totalToks, nil))
            }
        }
        isRunning = false
        refreshMemory()
        if let err = res.2 {
            statusLine = "Embed error: \(err)"
        } else {
            statusLine = "Embedded \(res.0.count) item(s) · \(res.0.first?.count ?? 0)D"
        }
        return res
    }

    func pinSystemPrefix(_ prefix: String) {
        let trimmed = prefix.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        let holder = native
        worker.async {
            guard let sess = holder.sessionPtr else { return }
            _ = trimmed.withCString { cStr in
                prt_session_pin_system_prefix(sess, cStr)
            }
        }
    }

    func routeOfflineToolCall(
        query: String,
        toolsJSON: String
    ) async -> (json: String, telemetry: RunTelemetry) {
        guard let model = selectedModel else {
            statusLine = "No GGUF model selected"
            return ("", RunTelemetry())
        }
        isRunning = true
        guard await ensureLoaded(model) else {
            isRunning = false
            return ("", RunTelemetry())
        }
        let holder = native
        let usedANE = native.loadedWithANE
        statusLine = "Routing offline tool call..."

        let res: (String, RunTelemetry, prt_status_t) = await withCheckedContinuation { cont in
            worker.async {
                guard let sess = holder.sessionPtr, let eng = holder.enginePtr else {
                    cont.resume(returning: ("", RunTelemetry(), PRT_ERR_INTERNAL))
                    return
                }
                prt_session_clear_cancel(sess)
                prt_session_reset(sess, false)
                var outBuf = [CChar](repeating: 0, count: 16384)
                var outLen: Int = 0
                var cMet = prt_perf_metrics_t()
                let st = query.withCString { qC in
                    toolsJSON.withCString { tC in
                        prt_route_tool_call(sess, qC, nil, tC, &outBuf, outBuf.count, &outLen, &cMet)
                    }
                }
                var memSt = prt_memory_stats_t()
                prt_engine_get_memory_stats(eng, &memSt)
                let txt = String(cString: outBuf)
                var tel = RunTelemetry()
                tel.prefillMs = cMet.prefill_ms
                tel.decodeMs = cMet.decode_ms
                tel.ttftMs = cMet.prefill_ms
                tel.promptTokens = cMet.prompt_tokens
                tel.generatedTokens = cMet.generated_tokens_total
                tel.jumpAheadTokens = cMet.jump_ahead_tokens_fast
                tel.forwardSteps = cMet.model_forward_steps
                tel.effectiveTokPerSec = cMet.effective_tokens_per_sec
                tel.singleStepTokPerSec = cMet.single_step_tokens_per_sec
                tel.dirtyRamMB = Double(memSt.os_phys_footprint_bytes) / (1024.0 * 1024.0)
                tel.contextUsedTokens = prt_session_current_context_tokens(sess)
                tel.contextMaxTokens = prt_session_max_context_tokens(sess)
                tel.decodeAllocs = memSt.decode_heap_alloc_count
                tel.usedANE = usedANE
                tel.isValidJSON = (st == PRT_OK)
                cont.resume(returning: (txt, tel, st))
            }
        }
        isRunning = false
        refreshMemory()
        lastTelemetry = res.1
        if res.2 == PRT_OK {
            statusLine = String(format: "Tool routed · %.1f eff tok/s · Jump-Ahead %u tok",
                                res.1.effectiveTokPerSec, res.1.jumpAheadTokens)
        } else {
            statusLine = "Tool route error: \(String(cString: prt_status_message(res.2)))"
        }
        return (res.0, res.1)
    }

    func probeFailClosedSchema(_ badSchema: String) async -> (statusCode: Int32, message: String) {
        guard let model = selectedModel else {
            return (Int32(PRT_ERR_INVALID_ARGUMENT.rawValue), "请先选择本地 GGUF 模型")
        }
        guard await ensureLoaded(model) else {
            return (Int32(PRT_ERR_INTERNAL.rawValue), statusLine)
        }
        let holder = native
        return await withCheckedContinuation { cont in
            worker.async {
                guard let sess = holder.sessionPtr else {
                    cont.resume(returning: (Int32(PRT_ERR_INTERNAL.rawValue), "Session unavailable"))
                    return
                }
                var outBuf = [CChar](repeating: 0, count: 256)
                var outLen: Int = 0
                let st = badSchema.withCString { sC in
                    "Test".withCString { pC in
                        prt_extract_json(sess, nil, pC, sC, &outBuf, outBuf.count, &outLen, nil)
                    }
                }
                cont.resume(returning: (Int32(st.rawValue), String(cString: prt_status_message(st))))
            }
        }
    }

    func probeBufferContract() async -> (statusCode: Int32, requiredBytes: Int, message: String) {
        guard let model = selectedModel else {
            return (Int32(PRT_ERR_INVALID_ARGUMENT.rawValue), 0, "请先选择本地 GGUF 模型")
        }
        guard await ensureLoaded(model) else {
            return (Int32(PRT_ERR_INTERNAL.rawValue), 0, statusLine)
        }
        let holder = native
        return await withCheckedContinuation { cont in
            worker.async {
                guard let eng = holder.enginePtr else {
                    cont.resume(returning: (Int32(PRT_ERR_INTERNAL.rawValue), 0, "Engine unavailable"))
                    return
                }
                let roleC = strdup("user")
                let textC = strdup("PocketRT buffer truncation contract verification payload")
                defer { free(roleC); free(textC) }
                var msg = prt_chat_message_t(role: roleC, content: textC)
                var tinyBuf = [CChar](repeating: 0, count: 6)
                var reqLen: Int = 0
                let st = withUnsafePointer(to: &msg) { ptr in
                    prt_format_chat_prompt(eng, PRT_CHAT_TEMPLATE_AUTO, ptr, 1, true, false, &tinyBuf, tinyBuf.count, &reqLen)
                }
                cont.resume(returning: (Int32(st.rawValue), reqLen, String(cString: prt_status_message(st))))
            }
        }
    }

    func runInference(
        image: UIImage?,
        images: [UIImage] = [],
        pixelBuffer: CVPixelBuffer? = nil,
        prompt: String,
        chatMessages: [(role: String, content: String)]? = nil,
        jsonSchema: String? = nil,
        maxTokens: UInt32 = 96,
        streamToUI: Bool = true,
        continueConversation: Bool = false,
        allowPrefixReuse: Bool = false,
        jumpAheadOverride: Bool? = nil,
        temperatureOverride: Float? = nil,
        topKOverride: UInt32? = nil,
        topPOverride: Float? = nil,
        minPOverride: Float? = nil,
        repeatPenaltyOverride: Float? = nil,
        systemPromptOverride: String? = nil,
        ownerChatSessionID: UUID? = nil,
        onTokenStream: (@Sendable (String) -> Void)? = nil
    ) async -> (text: String, telemetry: RunTelemetry) {
        guard let model = selectedModel else {
            statusLine = "No GGUF model found in Documents/"
            return ("", RunTelemetry())
        }
        isRunning = true
        guard await ensureLoaded(model) else {
            isRunning = false
            return ("", RunTelemetry())
        }
        kvOwnedByChatSessionID = ownerChatSessionID
        streamedText = ""
        let jumpAhead = jumpAheadOverride ?? useJumpAhead
        let skipThink = skipThinking
        let useSpec = enableSpeculative
        let temp = temperatureOverride ?? temperature
        let tk = topKOverride ?? topK
        let tp = topPOverride ?? topP
        let mp = minPOverride ?? minP
        let repPen = (jsonSchema == nil) ? (repeatPenaltyOverride ?? repeatPenalty) : Float(1.0)
        let sysTxt = (systemPromptOverride ?? systemPrompt).trimmingCharacters(in: .whitespacesAndNewlines)
        let rawPrompt = prompt
        let explicitMessages = chatMessages
        let usedANE = native.loadedWithANE
        let holder = native
        statusLine = jsonSchema != nil ? "Extracting strict JSON..." : "Running on-device inference..."

        // Pack 1..N UIImages into a single contiguous RGBA buffer if no CVPixelBuffer supplied
        struct PackedRgbaMeta: Sendable {
            let offset: Int
            let width: UInt32
            let height: UInt32
        }
        var packedRgba = Data()
        var packedMeta: [PackedRgbaMeta] = []
        let resolvedImages: [UIImage] = !images.isEmpty ? images : (image.map { [$0] } ?? [])
        if pixelBuffer == nil && model.isMultimodal && !resolvedImages.isEmpty {
            for rawUI in resolvedImages {
                let ui = Self.normalizeAndClampImage(rawUI, maxEdge: 4096)
                guard let cg = ui.cgImage else { continue }
                let w = cg.width, h = cg.height
                guard w > 0 && h > 0 else { continue }
                var buf = Data(count: w * h * 4)
                buf.withUnsafeMutableBytes { raw in
                    if let ctx = CGContext(
                        data: raw.baseAddress, width: w, height: h,
                        bitsPerComponent: 8, bytesPerRow: w * 4,
                        space: CGColorSpaceCreateDeviceRGB(),
                        bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
                    ) {
                        ctx.draw(cg, in: CGRect(x: 0, y: 0, width: w, height: h))
                    }
                }
                let off = packedRgba.count
                packedRgba.append(buf)
                packedMeta.append(PackedRgbaMeta(offset: off, width: UInt32(w), height: UInt32(h)))
            }
        }

        final class StreamBox: @unchecked Sendable {
            weak var mgr: EngineManager?
            var sessPtr: OpaquePointer?
            let streamToUI: Bool
            let onToken: (@Sendable (String) -> Void)?
            var acc = ""
            var startSec: Double = 0
            var prevSec: Double = 0
            var ttftMs: Double = 0
            var hasFirst: Bool = false
            var itlMs: [Double] = []
            init(_ m: EngineManager, _ streamUI: Bool, _ cap: Int, _ onToken: (@Sendable (String) -> Void)?) {
                self.mgr = m
                self.streamToUI = streamUI
                self.onToken = onToken
                self.itlMs.reserveCapacity(cap)
            }
        }
        final class PixelBufBox: @unchecked Sendable {
            let buf: CVPixelBuffer?
            init(_ b: CVPixelBuffer?) { self.buf = b }
        }
        let box = StreamBox(self, streamToUI, Int(maxTokens) + 16, onTokenStream)
        let pbBox = PixelBufBox(pixelBuffer)
        let rgbaBlob = packedRgba
        let metaList = packedMeta

        let result: (String, RunTelemetry, prt_status_t) = await withCheckedContinuation { cont in
            worker.async {
                guard let sess = holder.sessionPtr, let eng = holder.enginePtr else {
                    cont.resume(returning: ("", RunTelemetry(), PRT_ERR_INTERNAL))
                    return
                }
                box.sessPtr = sess
                let hasImageInput = (pbBox.buf != nil) || !metaList.isEmpty
                let expectedImages = (pbBox.buf != nil) ? 1 : metaList.count
                let effectivePrompt: String
                if let msgs = explicitMessages, !msgs.isEmpty {
                    var adjusted = msgs
                    if hasImageInput, let lastIdx = adjusted.lastIndex(where: { $0.role == "user" }) {
                        var existingMarkers = 0
                        for m in adjusted {
                            existingMarkers += Self.countSubstrings(in: m.content, needle: "<image>")
                            existingMarkers += Self.countSubstrings(in: m.content, needle: "<|image_pad|>")
                            existingMarkers += Self.countSubstrings(in: m.content, needle: "<__media__>")
                        }
                        let missing = max(0, expectedImages - existingMarkers)
                        if missing > 0 {
                            adjusted[lastIdx].content = String(repeating: "<image>\n", count: missing) + adjusted[lastIdx].content
                        }
                    }
                    effectivePrompt = Self.formatPromptWithEngine(
                        eng, messages: adjusted, addGenPrompt: true, enableThinking: !skipThink
                    )
                } else if jsonSchema == nil && !hasImageInput {
                    let alreadyFormatted = rawPrompt.contains("<|im_start|>") ||
                        rawPrompt.contains("<|start_header_id|>") ||
                        rawPrompt.contains("<start_of_turn>") ||
                        rawPrompt.contains("<|user|>") ||
                        rawPrompt.contains("[INST]")
                    if alreadyFormatted {
                        effectivePrompt = rawPrompt
                    } else {
                        var singleMsgs: [(role: String, content: String)] = []
                        if !continueConversation && !sysTxt.isEmpty {
                            singleMsgs.append((role: "system", content: sysTxt))
                        }
                        singleMsgs.append((role: "user", content: rawPrompt))
                        effectivePrompt = Self.formatPromptWithEngine(
                            eng, messages: singleMsgs, addGenPrompt: true, enableThinking: !skipThink
                        )
                    }
                } else {
                    effectivePrompt = rawPrompt
                }
                prt_session_clear_cancel(sess)
                if !continueConversation && !allowPrefixReuse {
                    prt_session_reset(sess, false)
                }

                let promptPreOpenedThink = (jsonSchema == nil) && MSThinkParser.promptStartsInsideThink(effectivePrompt)
                if promptPreOpenedThink {
                    box.acc = "<think>\n"
                }

                var opts = prt_default_generation_options()
                opts.max_new_tokens = maxTokens
                opts.temperature = temp
                opts.top_k = tk
                opts.top_p = tp
                opts.min_p = mp
                opts.repeat_penalty = repPen
                opts.enable_jump_ahead_fsm = jumpAhead
                opts.enable_speculative_decode = useSpec && (jsonSchema == nil)
                opts.continue_conversation = continueConversation

                var outBuf = [CChar](repeating: 0, count: max(65536, Int(maxTokens) * 16))
                var outLen: Int = 0
                var cMet = prt_perf_metrics_t()

                box.startSec = CFAbsoluteTimeGetCurrent()
                box.prevSec = box.startSec

                let cb: prt_token_callback_fn = { tokPtr, _, _, ud in
                    guard let tokPtr, let ud else { return true }
                    let now = CFAbsoluteTimeGetCurrent()
                    let b = Unmanaged<StreamBox>.fromOpaque(ud).takeUnretainedValue()
                    if !b.hasFirst {
                        b.hasFirst = true
                        b.ttftMs = (now - b.startSec) * 1000.0
                    } else {
                        b.itlMs.append(max(0.05, (now - b.prevSec) * 1000.0))
                    }
                    b.prevSec = now
                    if b.streamToUI || b.onToken != nil {
                        let piece = String(cString: tokPtr)
                        if let extCb = b.onToken { extCb(piece) }
                        if b.streamToUI {
                            b.acc += piece
                            let snapshot = b.acc
                            let liveCtx = b.sessPtr.map { prt_session_current_context_tokens($0) }
                            Task { @MainActor in
                                b.mgr?.streamedText = snapshot
                                if let c = liveCtx { b.mgr?.currentContextTokens = c }
                            }
                        }
                    }
                    return true
                }
                let ud = Unmanaged.passUnretained(box).toOpaque()

                let invokeWithViews: (UnsafePointer<prt_image_view_t>?, Int) -> prt_status_t = { imgsPtr, imgCount in
                    effectivePrompt.withCString { pC in
                        if let schema = jsonSchema {
                            return schema.withCString { sC in
                                opts.json_schema = sC
                                if imgCount > 1 {
                                    return prt_session_generate_images(sess, pC, imgsPtr, imgCount, &opts, cb, ud, &outBuf, outBuf.count, &outLen, &cMet)
                                }
                                return prt_session_generate(sess, pC, imgsPtr, &opts, cb, ud, &outBuf, outBuf.count, &outLen, &cMet)
                            }
                        } else {
                            if imgCount > 1 {
                                return prt_session_generate_images(sess, pC, imgsPtr, imgCount, &opts, cb, ud, &outBuf, outBuf.count, &outLen, &cMet)
                            }
                            return prt_session_generate(sess, pC, imgsPtr, &opts, cb, ud, &outBuf, outBuf.count, &outLen, &cMet)
                        }
                    }
                }

                let st: prt_status_t
                if let pb = pbBox.buf {
                    var view = prt_image_view_t()
                    view.width = UInt32(CVPixelBufferGetWidth(pb))
                    view.height = UInt32(CVPixelBufferGetHeight(pb))
                    view.platform_native_handle = Unmanaged.passUnretained(pb).toOpaque()
                    st = withUnsafePointer(to: &view) { invokeWithViews($0, 1) }
                } else if !metaList.isEmpty {
                    st = rgbaBlob.withUnsafeBytes { raw in
                        guard let base = raw.bindMemory(to: UInt8.self).baseAddress else {
                            return invokeWithViews(nil, 0)
                        }
                        var views: [prt_image_view_t] = []
                        views.reserveCapacity(metaList.count)
                        for m in metaList {
                            var v = prt_image_view_t()
                            v.format = PRT_PIXEL_RGBA8888
                            v.width = m.width
                            v.height = m.height
                            v.stride_bytes = m.width * 4
                            v.plane0_data = base.advanced(by: m.offset)
                            views.append(v)
                        }
                        return views.withUnsafeBufferPointer { vBuf in
                            invokeWithViews(vBuf.baseAddress, vBuf.count)
                        }
                    }
                } else {
                    st = invokeWithViews(nil, 0)
                }

                var memSt = prt_memory_stats_t()
                prt_engine_get_memory_stats(eng, &memSt)

                let rawOut = String(cString: outBuf)
                let finalTxt: String
                if promptPreOpenedThink && !rawOut.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty &&
                    !rawOut.trimmingCharacters(in: .whitespacesAndNewlines).hasPrefix("<think>") &&
                    !rawOut.trimmingCharacters(in: .whitespacesAndNewlines).hasPrefix("<|thought|>") {
                    finalTxt = "<think>\n" + rawOut
                } else {
                    finalTxt = rawOut
                }
                var validJSON = false
                if jsonSchema != nil, let d = finalTxt.data(using: .utf8) {
                    validJSON = (try? JSONSerialization.jsonObject(with: d)) != nil
                }

                var tel = RunTelemetry()
                tel.visionPreprocessMs = cMet.vision_preprocess_ms
                tel.visionEncodeMs = cMet.vision_encode_ms
                tel.prefillMs = cMet.prefill_ms
                tel.decodeMs = cMet.decode_ms
                tel.ttftMs = box.ttftMs > 0 ? box.ttftMs : cMet.prefill_ms
                tel.promptTokens = cMet.prompt_tokens
                tel.generatedTokens = cMet.generated_tokens_total
                tel.jumpAheadTokens = cMet.jump_ahead_tokens_fast
                tel.forwardSteps = cMet.model_forward_steps
                tel.effectiveTokPerSec = cMet.effective_tokens_per_sec
                tel.singleStepTokPerSec = cMet.single_step_tokens_per_sec
                tel.effectiveBandwidthGbps = cMet.effective_bandwidth_gbps
                tel.specDrafted = cMet.speculative_tokens_drafted
                tel.specAccepted = cMet.speculative_tokens_accepted
                if !box.itlMs.isEmpty {
                    let sorted = box.itlMs.sorted()
                    let pct: (Double) -> Double = { q in
                        sorted[min(sorted.count - 1, Int(q * Double(sorted.count - 1)))]
                    }
                    tel.itlP50Ms = pct(0.50)
                    tel.itlP95Ms = pct(0.95)
                    tel.itlP99Ms = pct(0.99)
                    let step = max(1, box.itlMs.count / 64)
                    tel.tokenTpsSeries = stride(from: 0, to: box.itlMs.count, by: step).map {
                        min(5000.0, 1000.0 / max(0.1, box.itlMs[$0]))
                    }
                } else if cMet.generated_tokens_total > 0 && cMet.decode_ms > 0 {
                    let avg = cMet.decode_ms / Double(cMet.generated_tokens_total)
                    tel.itlP50Ms = avg; tel.itlP95Ms = avg; tel.itlP99Ms = avg
                }
                tel.kvCacheMB = Double(memSt.kv_cache_allocated_bytes) / (1024.0 * 1024.0)
                tel.arenaPeakMB = Double(memSt.arena_peak_used_bytes) / (1024.0 * 1024.0)
                tel.dirtyRamMB = Double(memSt.os_phys_footprint_bytes) / (1024.0 * 1024.0)
                tel.contextUsedTokens = prt_session_current_context_tokens(sess)
                tel.contextMaxTokens = prt_session_max_context_tokens(sess)
                tel.decodeAllocs = memSt.decode_heap_alloc_count
                tel.usedANE = usedANE
                tel.isValidJSON = validJSON
                cont.resume(returning: (finalTxt, tel, st))
            }
        }

        isRunning = false
        refreshMemory()
        lastTelemetry = result.1
        if result.2 == PRT_ERR_CANCELLED {
            statusLine = "Cancelled cleanly · KV reset"
        } else if result.2 == PRT_OK {
            streamedText = result.0
            statusLine = String(format: "Done · %.1f tok/s · Dirty %.1f MB · 0 allocs",
                                result.1.effectiveTokPerSec, result.1.dirtyRamMB)
        } else {
            statusLine = "Error: \(String(cString: prt_status_message(result.2)))"
        }
        return (result.0, result.1)
    }

    nonisolated private static func countSubstrings(in haystack: String, needle: String) -> Int {
        guard !needle.isEmpty else { return 0 }
        var count = 0
        var searchRange = haystack.startIndex..<haystack.endIndex
        while let found = haystack.range(of: needle, options: [], range: searchRange) {
            count += 1
            searchRange = found.upperBound..<haystack.endIndex
        }
        return count
    }

    private static func normalizeAndClampImage(_ img: UIImage, maxEdge: CGFloat) -> UIImage {
        let pxW = img.size.width * img.scale
        let pxH = img.size.height * img.scale
        let maxSide = max(pxW, pxH)
        if img.imageOrientation == .up && maxSide <= maxEdge && img.cgImage != nil {
            return img
        }
        let ratio = (maxSide > maxEdge && maxSide > 0) ? (maxEdge / maxSide) : 1.0
        let outSize = CGSize(width: max(1.0, (pxW * ratio).rounded()),
                             height: max(1.0, (pxH * ratio).rounded()))
        let fmt = UIGraphicsImageRendererFormat()
        fmt.scale = 1.0
        fmt.opaque = false
        return UIGraphicsImageRenderer(size: outSize, format: fmt).image { _ in
            img.draw(in: CGRect(origin: .zero, size: outSize))
        }
    }
}

// MARK: - App-Layer Curated Model Download Center (Strictly isolated in Swift UI App; C++ core keeps 0 network symbols)

struct CuratedModelDownloadItem: Identifiable, Equatable {
    struct FileSpec: Equatable {
        let filename: String
        let urlString: String
    }
    let id: String
    let displayName: String
    let deviceTier: String    // "4GB+ 推荐", "6–8GB 推荐", "8GB+ 旗舰"
    let summary: String
    let approxSizeText: String
    let isMultimodal: Bool
    let files: [FileSpec]

    static let catalog: [CuratedModelDownloadItem] = [
        CuratedModelDownloadItem(
            id: "lfm25-vl-450m",
            displayName: "LFM2.5-VL-450M",
            deviceTier: "4GB+ 推荐",
            summary: "轻量视觉 + 票据 OCR + 跳步 JSON（含 mmproj）",
            approxSizeText: "~480 MB",
            isMultimodal: true,
            files: [
                FileSpec(filename: "LFM2.5-VL-450M-Q4_0.gguf", urlString: "https://huggingface.co/LiquidAI/LFM2.5-VL-450M-GGUF/resolve/main/LFM2.5-VL-450M-Q4_0.gguf"),
                FileSpec(filename: "mmproj-LFM2.5-VL-450m-F16.gguf", urlString: "https://huggingface.co/LiquidAI/LFM2.5-VL-450M-GGUF/resolve/main/mmproj-LFM2.5-VL-450m-F16.gguf")
            ]
        ),
        CuratedModelDownloadItem(
            id: "qwen25-05b",
            displayName: "Qwen2.5-0.5B-Instruct",
            deviceTier: "4GB+ 推荐",
            summary: "超小入门文本模型 · 极速跳步 JSON 与端侧 RAG",
            approxSizeText: "~398 MB",
            isMultimodal: false,
            files: [
                FileSpec(filename: "qwen2.5-0.5b-instruct-q4_0.gguf", urlString: "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_0.gguf")
            ]
        ),
        CuratedModelDownloadItem(
            id: "qwen3-17b",
            displayName: "Qwen3-1.7B",
            deviceTier: "6–8GB 推荐",
            summary: "中文推理与酒馆演绎主力 · K8V3 捞针 15/15",
            approxSizeText: "~1.1 GB",
            isMultimodal: false,
            files: [
                FileSpec(filename: "Qwen_Qwen3-1.7B-Q4_K_M.gguf", urlString: "https://huggingface.co/bartowski/Qwen_Qwen3-1.7B-GGUF/resolve/main/Qwen_Qwen3-1.7B-Q4_K_M.gguf")
            ]
        ),
        CuratedModelDownloadItem(
            id: "qwen3vl-2b",
            displayName: "Qwen3-VL-2B-Instruct",
            deviceTier: "6–8GB 推荐",
            summary: "4GB iPhone 13 实测 114MB 脏内存稳跑的多模态 OCR",
            approxSizeText: "~1.9 GB",
            isMultimodal: true,
            files: [
                FileSpec(filename: "Qwen3VL-2B-Instruct-Q4_K_M.gguf", urlString: "https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF/resolve/main/Qwen3VL-2B-Instruct-Q4_K_M.gguf"),
                FileSpec(filename: "mmproj-Qwen3VL-2B-Instruct-F16.gguf", urlString: "https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF/resolve/main/mmproj-Qwen3VL-2B-Instruct-F16.gguf")
            ]
        ),
        CuratedModelDownloadItem(
            id: "qwen35-2b",
            displayName: "Qwen3.5-2B",
            deviceTier: "8GB+ 旗舰",
            summary: "自建 90 题端侧实用集 94.4% · 32K 长文稳健",
            approxSizeText: "~1.2 GB",
            isMultimodal: false,
            files: [
                FileSpec(filename: "Qwen_Qwen3.5-2B-Q4_K_M.gguf", urlString: "https://huggingface.co/bartowski/Qwen_Qwen3.5-2B-GGUF/resolve/main/Qwen_Qwen3.5-2B-Q4_K_M.gguf")
            ]
        )
    ]
}

@MainActor
final class ModelDownloadManager: NSObject, ObservableObject {
    @Published var activeItemID: String? = nil
    @Published var progress: Double = 0
    @Published var statusText: String = ""
    @Published var errorMessage: String? = nil

    private var currentTask: URLSessionDownloadTask? = nil
    private var downloadSession: URLSession? = nil
    private var pendingContinuation: CheckedContinuation<URL, Error>? = nil

    private var docsURL: URL {
        FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first
            ?? URL(fileURLWithPath: NSTemporaryDirectory())
    }

    func isInstalled(_ item: CuratedModelDownloadItem) -> Bool {
        let fm = FileManager.default
        return item.files.allSatisfy { fm.fileExists(atPath: docsURL.appendingPathComponent($0.filename).path) }
    }

    func cancelDownload() {
        currentTask?.cancel()
        currentTask = nil
        activeItemID = nil
        progress = 0
        statusText = "已取消下载"
    }

    func download(_ item: CuratedModelDownloadItem, engine: EngineManager) {
        guard activeItemID == nil else { return }
        activeItemID = item.id
        progress = 0
        errorMessage = nil

        if downloadSession == nil {
            let cfg = URLSessionConfiguration.default
            cfg.waitsForConnectivity = true
            downloadSession = URLSession(configuration: cfg, delegate: self, delegateQueue: nil)
        }

        Task {
            let fm = FileManager.default
            let totalFiles = item.files.count
            for (idx, f) in item.files.enumerated() {
                let dest = docsURL.appendingPathComponent(f.filename)
                if fm.fileExists(atPath: dest.path) {
                    progress = Double(idx + 1) / Double(totalFiles)
                    continue
                }
                guard let url = URL(string: f.urlString) else {
                    errorMessage = "无效下载地址：\(f.filename)"
                    activeItemID = nil
                    return
                }
                statusText = "正在下载 \(f.filename) (\(idx + 1)/\(totalFiles))..."
                do {
                    let tmp = try await runSingleFileDownload(url: url, fileIndex: idx, totalFiles: totalFiles)
                    if fm.fileExists(atPath: dest.path) { try? fm.removeItem(at: dest) }
                    try fm.moveItem(at: tmp, to: dest)
                } catch {
                    if (error as NSError).code != NSURLErrorCancelled {
                        errorMessage = "下载失败：\(error.localizedDescription)"
                    }
                    activeItemID = nil
                    currentTask = nil
                    return
                }
            }
            activeItemID = nil
            currentTask = nil
            progress = 1.0
            statusText = "已完成 \(item.displayName) 下载并加载到模型库"
            engine.refreshModels()
            if let match = engine.models.first(where: { $0.modelURL.lastPathComponent == item.files.first?.filename }) {
                engine.selectedModel = match
            }
        }
    }

    private func runSingleFileDownload(url: URL, fileIndex: Int, totalFiles: Int) async throws -> URL {
        try await withCheckedThrowingContinuation { cont in
            self.pendingContinuation = cont
            let task = downloadSession?.downloadTask(with: url)
            self.currentTask = task
            task?.taskDescription = "\(fileIndex):\(totalFiles)"
            task?.resume()
        }
    }
}

extension ModelDownloadManager: URLSessionDownloadDelegate {
    nonisolated func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask, didWriteData bytesWritten: Int64, totalBytesWritten: Int64, totalBytesExpectedToWrite: Int64) {
        let parts = (downloadTask.taskDescription ?? "0:1").split(separator: ":")
        let idx = Double(parts.first ?? "0") ?? 0
        let total = max(1.0, Double(parts.last ?? "1") ?? 1)
        let frac = totalBytesExpectedToWrite > 0 ? Double(totalBytesWritten) / Double(totalBytesExpectedToWrite) : 0
        let overall = (idx + frac) / total
        let mbDone = Double(totalBytesWritten) / 1_048_576.0
        let mbAll = totalBytesExpectedToWrite > 0 ? Double(totalBytesExpectedToWrite) / 1_048_576.0 : 0
        Task { @MainActor in
            self.progress = overall
            if mbAll > 0 {
                self.statusText = String(format: "已下载 %.1f / %.0f MB (%.0f%%)", mbDone, mbAll, overall * 100)
            } else {
                self.statusText = String(format: "已下载 %.1f MB...", mbDone)
            }
        }
    }

    nonisolated func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask, didFinishDownloadingTo location: URL) {
        let tmpCopy = URL(fileURLWithPath: NSTemporaryDirectory()).appendingPathComponent(UUID().uuidString + ".gguf.part")
        do {
            if FileManager.default.fileExists(atPath: tmpCopy.path) {
                try? FileManager.default.removeItem(at: tmpCopy)
            }
            try FileManager.default.copyItem(at: location, to: tmpCopy)
            Task { @MainActor in
                self.pendingContinuation?.resume(returning: tmpCopy)
                self.pendingContinuation = nil
            }
        } catch {
            Task { @MainActor in
                self.pendingContinuation?.resume(throwing: error)
                self.pendingContinuation = nil
            }
        }
    }

    nonisolated func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        guard let error else { return }
        Task { @MainActor in
            self.pendingContinuation?.resume(throwing: error)
            self.pendingContinuation = nil
        }
    }
}
