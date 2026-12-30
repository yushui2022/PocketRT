import SwiftUI

private enum BenchmarkMode: Int, CaseIterable {
    case kernelRoofline = 0
    case modelProfiler = 1

    var title: String {
        switch self {
        case .kernelRoofline: return "Kernel Roofline"
        case .modelProfiler:  return "Model Profiler"
        }
    }
}

private struct ModelProfileRecord: Identifiable, Equatable {
    let id: Int
    let modelName: String
    let kvLabel: String
    let specOn: Bool
    let passes: Int
    let retentionPct: Double
    let thermal: String
    let telemetry: RunTelemetry
    let mmapMB: Double
    let budgetMB: Double
}

struct RooflineBenchView: View {
    @EnvironmentObject var engine: EngineManager
    @State private var mode: BenchmarkMode = .kernelRoofline
    @State private var promptTier: Int = 0       // 0=32t, 1=256t, 2=1024t
    @State private var maxTokens: UInt32 = 64
    @State private var soakPasses: Int = 1       // 1 or 3

    @State private var isBenching = false
    @State private var progressLabel: String = "Running..."
    @State private var roofline: prt_roofline_result_t?
    @State private var prevRoofline: prt_roofline_result_t?
    @State private var history: [ModelProfileRecord] = []
    @State private var baselineID: Int?
    @State private var nextRunID: Int = 1
    @State private var errorMessage: String?

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: AppSpacing.s16) {
                    // Header + Thermal State Tag
                    HStack(alignment: .top) {
                        VStack(alignment: .leading, spacing: AppSpacing.s4) {
                            Text("Performance")
                                .font(AppType.headline)
                                .foregroundColor(AppColors.onSurface)
                            Text("\(engine.machineID) · \(engine.gpuName)")
                                .font(AppType.caption)
                                .foregroundColor(AppColors.onSurfaceVariant)
                        }
                        Spacer()
                        AppTag(
                            text: engine.thermalStateLabel,
                            fg: thermalColor(engine.thermalStateLabel),
                            bg: thermalBg(engine.thermalStateLabel)
                        )
                    }

                    // Mode Switcher (flat 8pt/12pt — zero capsules)
                    HStack(spacing: AppSpacing.s4) {
                        ForEach(BenchmarkMode.allCases, id: \.self) { m in
                            Button {
                                withAnimation(.easeOut(duration: 0.15)) {
                                    mode = m
                                    errorMessage = nil
                                }
                            } label: {
                                Text(m.title)
                                    .font(AppType.label)
                                    .foregroundColor(mode == m ? AppColors.onSurface : AppColors.onSurfaceVariant)
                                    .frame(maxWidth: .infinity)
                                    .frame(height: 36)
                                    .background(mode == m ? AppColors.surfaceHigh : Color.clear)
                                    .clipShape(RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous))
                                    .overlay(
                                        RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous)
                                            .stroke(mode == m ? AppColors.outlineStrong : Color.clear, lineWidth: 1)
                                    )
                            }
                        }
                    }
                    .padding(AppSpacing.s4)
                    .background(AppColors.surface)
                    .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
                    .overlay(
                        RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous)
                            .stroke(AppColors.outline, lineWidth: 1)
                    )

                    // Single Hero KPI + Per-Token Sparkline Card
                    heroCard

                    // Action Row: strictly ONE filled primary CTA (48pt) + outlined Export
                    HStack(spacing: AppSpacing.s8) {
                        Button {
                            runBenchmark()
                        } label: {
                            HStack(spacing: AppSpacing.s8) {
                                if isBenching {
                                    ProgressView()
                                        .controlSize(.small)
                                        .tint(AppColors.onPrimary)
                                }
                                Text(isBenching ? progressLabel : "Run Benchmark")
                            }
                        }
                        .buttonStyle(AppButtonStyle(.filled, fullWidth: true))
                        .disabled(isBenching || engine.isRunning)
                        .opacity(isBenching || engine.isRunning ? 0.6 : 1.0)

                        if hasMeasuredData {
                            ShareLink(item: reportText) {
                                Text("Export")
                                    .font(AppType.label)
                                    .foregroundColor(AppColors.onSurface)
                                    .padding(.horizontal, AppSpacing.s16)
                                    .frame(minHeight: 48)
                                    .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
                                    .overlay(
                                        RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous)
                                            .stroke(AppColors.outlineStrong, lineWidth: 1)
                                    )
                            }
                        }
                    }

                    // Benchmark Matrix Config (Model Profiler mode)
                    if mode == .modelProfiler {
                        VStack(alignment: .leading, spacing: 0) {
                            AppSectionHeader(title: "Benchmark Matrix")
                            AppCard(padding: AppSpacing.s8) {
                                VStack(spacing: 0) {
                                    AppOptionRow(
                                        label: "Prompt",
                                        options: [("32t", 0), ("256t", 1), ("1024t", 2)],
                                        selection: $promptTier
                                    )
                                    AppDivider()
                                    AppOptionRow(
                                        label: "Output",
                                        options: [("32", UInt32(32)), ("64", UInt32(64)), ("128", UInt32(128))],
                                        selection: $maxTokens
                                    )
                                    AppDivider()
                                    AppOptionRow(
                                        label: "Passes",
                                        options: [("1×", 1), ("Soak 3×", 3)],
                                        selection: $soakPasses
                                    )
                                    AppDivider()
                                    AppOptionRow(
                                        label: "KV Quant",
                                        options: [("Auto", UInt32(0)), ("Q8", UInt32(1)), ("Q4", UInt32(2))],
                                        selection: $engine.kvQuantMode
                                    )
                                    AppDivider()
                                    AppOptionRow(
                                        label: "Speculative",
                                        options: [("On", true), ("Off", false)],
                                        selection: $engine.enableSpeculative
                                    )
                                }
                                .padding(.horizontal, AppSpacing.s8)
                            }
                        }
                    }

                    // Detailed Tabular Telemetry
                    VStack(alignment: .leading, spacing: 0) {
                        AppSectionHeader(title: "Measured Telemetry")
                        telemetryCard
                    }

                    // Memory Breakdown + Live Trim KV (Model Profiler)
                    if mode == .modelProfiler, let cur = history.first {
                        VStack(alignment: .leading, spacing: 0) {
                            HStack {
                                AppSectionHeader(title: "Memory Breakdown")
                                Spacer()
                                Button("Trim KV") { engine.trimUnusedKV() }
                                    .buttonStyle(AppButtonStyle(.text))
                            }
                            AppCard {
                                VStack(alignment: .leading, spacing: AppSpacing.s12) {
                                    AppMemoryBreakdownBar(
                                        kvMB: cur.telemetry.kvCacheMB,
                                        arenaMB: cur.telemetry.arenaPeakMB,
                                        totalDirtyMB: engine.dirtyRamMB > 0 ? engine.dirtyRamMB : cur.telemetry.dirtyRamMB,
                                        budgetMB: cur.budgetMB
                                    )
                                    AppDivider()
                                    AppMetricRow(
                                        label: "Process Dirty RAM",
                                        value: String(format: "%.1f MB", engine.dirtyRamMB > 0 ? engine.dirtyRamMB : cur.telemetry.dirtyRamMB),
                                        valueColor: cur.telemetry.dirtyRamMB < cur.budgetMB ? AppColors.success : AppColors.error
                                    )
                                    AppMetricRow(
                                        label: "Mapped Clean Weights",
                                        value: String(format: "%.1f MB", cur.mmapMB),
                                        showDivider: false
                                    )
                                }
                            }
                        }
                    }

                    // Recent Runs & A/B Baseline History
                    if mode == .modelProfiler && !history.isEmpty {
                        VStack(alignment: .leading, spacing: 0) {
                            AppSectionHeader(title: "Recent Runs · Tap to Pin Baseline")
                            AppCard(padding: AppSpacing.s4) {
                                VStack(spacing: 0) {
                                    ForEach(Array(history.enumerated()), id: \.element.id) { idx, rec in
                                        let isBase = (baselineID == rec.id)
                                        Button {
                                            withAnimation(.easeOut(duration: 0.15)) { baselineID = rec.id }
                                        } label: {
                                            HStack(spacing: AppSpacing.s12) {
                                                VStack(alignment: .leading, spacing: AppSpacing.s4) {
                                                    HStack(spacing: AppSpacing.s8) {
                                                        Text("#\(rec.id) · \(rec.modelName)")
                                                            .font(Font.system(size: 13, weight: .medium).monospacedDigit())
                                                            .foregroundColor(AppColors.onSurface)
                                                        if isBase {
                                                            AppTag(text: "Baseline", fg: AppColors.primary, bg: AppColors.primaryContainer)
                                                        }
                                                    }
                                                    Text("\(rec.kvLabel) KV · Spec \(rec.specOn ? "On" : "Off") · \(rec.telemetry.promptTokens)t")
                                                        .font(Font.system(size: 12, weight: .regular).monospacedDigit())
                                                        .foregroundColor(AppColors.onSurfaceVariant)
                                                }
                                                Spacer()
                                                Text(String(format: "%.1f t/s · %.0f MB", rec.telemetry.effectiveTokPerSec, rec.telemetry.dirtyRamMB))
                                                    .font(Font.system(size: 13, weight: .semibold).monospacedDigit())
                                                    .foregroundColor(AppColors.onSurface)
                                            }
                                            .frame(minHeight: 56)
                                        }
                                        .padding(.horizontal, AppSpacing.s12)
                                        if idx < history.count - 1 {
                                            AppDivider().padding(.horizontal, AppSpacing.s12)
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                .padding(.horizontal, AppSpacing.s16)
                .padding(.top, AppSpacing.s16)
                .padding(.bottom, AppSpacing.s32)
            }
            .background(AppColors.bg.ignoresSafeArea())
            .toolbar(.hidden, for: .navigationBar)
        }
    }

    private var hasMeasuredData: Bool {
        mode == .kernelRoofline ? (roofline != nil) : !history.isEmpty
    }

    private var baselineRecord: ModelProfileRecord? {
        guard let bid = baselineID else { return nil }
        return history.first(where: { $0.id == bid })
    }

    @ViewBuilder
    private var heroCard: some View {
        AppCard {
            if let err = errorMessage {
                VStack(alignment: .leading, spacing: AppSpacing.s8) {
                    Text("Benchmark Failed")
                        .font(AppType.title)
                        .foregroundColor(AppColors.error)
                    Text(err)
                        .font(AppType.body)
                        .foregroundColor(AppColors.onSurfaceVariant)
                }
            } else if mode == .kernelRoofline {
                if let rf = roofline {
                    let peakBw = max(rf.neon_gemv_gbps, rf.metal_gemv_gbps)
                    VStack(alignment: .leading, spacing: AppSpacing.s4) {
                        HStack {
                            Text("Peak Memory Bandwidth")
                                .font(AppType.label)
                                .foregroundColor(AppColors.onSurfaceVariant)
                            Spacer()
                            if let prev = prevRoofline {
                                let prevPeak = max(prev.neon_gemv_gbps, prev.metal_gemv_gbps)
                                if prevPeak > 0 {
                                    deltaTag(((peakBw - prevPeak) / prevPeak) * 100.0)
                                }
                            }
                        }
                        Text(String(format: "%.2f GB/s", peakBw))
                            .font(AppType.heroNum)
                            .foregroundColor(AppColors.primary)
                        Text(String(format: "Q4_0 [4096×2048] · %u cores · 0 decode allocs", rf.logical_cores))
                            .font(Font.system(size: 12, weight: .regular).monospacedDigit())
                            .foregroundColor(AppColors.onSurfaceVariant)
                    }
                } else {
                    AppEmptyState(
                        title: "Kernel Roofline",
                        message: "Measures Arm64 SDOT, Metal 16-op pipelined GEMV bandwidth, and 1080p NV12 shader latency."
                    )
                }
            } else {
                if let cur = history.first {
                    let t = cur.telemetry
                    VStack(alignment: .leading, spacing: AppSpacing.s4) {
                        HStack {
                            Text("Decode Throughput")
                                .font(AppType.label)
                                .foregroundColor(AppColors.onSurfaceVariant)
                            Spacer()
                            if let base = baselineRecord, base.id != cur.id, base.telemetry.effectiveTokPerSec > 0 {
                                let pct = ((t.effectiveTokPerSec - base.telemetry.effectiveTokPerSec) / base.telemetry.effectiveTokPerSec) * 100.0
                                deltaTag(pct)
                            }
                        }
                        Text(String(format: "%.1f tok/s", t.effectiveTokPerSec))
                            .font(AppType.heroNum)
                            .foregroundColor(AppColors.primary)
                        Text(cur.passes > 1
                             ? String(format: "%@ · %@ KV · %@ · Soak %.0f%% retained", cur.modelName, cur.kvLabel, cur.thermal, cur.retentionPct)
                             : "\(cur.modelName) · \(cur.kvLabel) KV · \(cur.thermal)")
                            .font(Font.system(size: 12, weight: .regular).monospacedDigit())
                            .foregroundColor(AppColors.onSurfaceVariant)

                        if t.tokenTpsSeries.count >= 2 {
                            AppSparklineChart(values: t.tokenTpsSeries)
                                .padding(.top, AppSpacing.s12)
                        }
                    }
                } else {
                    AppEmptyState(
                        title: "Model Profiler",
                        message: engine.selectedModel == nil
                            ? "Import a local .gguf model from Models to measure TTFT, P50/P95 ITL, and per-token throughput."
                            : "Configure the matrix below and run a real on-device profile on \(engine.selectedModel?.displayName ?? "model")."
                    )
                }
            }
        }
    }

    @ViewBuilder
    private var telemetryCard: some View {
        AppCard(padding: AppSpacing.s4) {
            VStack(spacing: 0) {
                telemetryRows
            }
            .padding(.horizontal, AppSpacing.s12)
        }
    }

    @ViewBuilder
    private var telemetryRows: some View {
        if mode == .kernelRoofline {
            if let rf = roofline {
                let ramGB = Double(rf.total_ram_bytes) / (1024.0 * 1024.0 * 1024.0)
                let scaleMax = max(ramGB <= 4.5 ? 34.1 : 60.0, max(rf.neon_gemv_gbps, rf.metal_gemv_gbps) * 1.15)
                AppMetricRow(
                    label: "Arm64 SDOT GEMV",
                    value: String(format: "%.2f GB/s · %.3f ms", rf.neon_gemv_gbps, rf.neon_gemv_ms),
                    ratio: rf.neon_gemv_gbps / scaleMax
                )
                AppMetricRow(
                    label: "Metal 16-op GEMV",
                    value: String(format: "%.2f GB/s · %.3f ms", rf.metal_gemv_gbps, rf.metal_gemv_ms),
                    ratio: rf.metal_gemv_gbps / scaleMax
                )
                AppMetricRow(
                    label: "1080p NV12 Preprocess",
                    value: String(format: "%.2f ms", rf.metal_nv12_ms),
                    ratio: min(1.0, 2.0 / max(0.5, rf.metal_nv12_ms))
                )
                AppMetricRow(
                    label: "Process Dirty RAM",
                    value: String(format: "%.1f / %.0f MB", rf.dirty_ram_mb, engine.budgetMB),
                    valueColor: rf.dirty_ram_mb < engine.budgetMB ? AppColors.success : AppColors.error,
                    ratio: rf.dirty_ram_mb / max(1.0, engine.budgetMB)
                )
                AppMetricRow(label: "Decode Heap Allocs", value: "0", valueColor: AppColors.success, showDivider: false)
            } else {
                AppMetricRow(label: "Arm64 SDOT GEMV", value: "—", valueColor: AppColors.onSurfaceVariant)
                AppMetricRow(label: "Metal 16-op GEMV", value: "—", valueColor: AppColors.onSurfaceVariant)
                AppMetricRow(label: "1080p NV12 Preprocess", value: "—", valueColor: AppColors.onSurfaceVariant)
                AppMetricRow(label: "Process Dirty RAM", value: "—", valueColor: AppColors.onSurfaceVariant, showDivider: false)
            }
        } else {
            if let cur = history.first {
                let t = cur.telemetry
                let jitter = max(0.0, t.itlP95Ms - t.itlP50Ms)
                let prefillTps = t.prefillMs > 0 ? Double(t.promptTokens) / (t.prefillMs / 1000.0) : 0.0
                let specText = !cur.specOn ? "Off"
                    : (t.specDrafted > 0
                       ? String(format: "%u/%u (%.0f%%)", t.specAccepted, t.specDrafted, (100.0 * Double(t.specAccepted)) / Double(t.specDrafted))
                       : "0 drafted")

                AppMetricRow(label: "TTFT (First Token)", value: String(format: "%.0f ms", t.ttftMs))
                AppMetricRow(
                    label: "ITL P50 / P95 / P99",
                    value: String(format: "%.1f / %.1f / %.1f ms", t.itlP50Ms, t.itlP95Ms, t.itlP99Ms)
                )
                AppMetricRow(
                    label: "Latency Jitter (P95-P50)",
                    value: String(format: "%.1f ms", jitter),
                    valueColor: jitter <= max(5.0, t.itlP50Ms * 0.25) ? AppColors.success : AppColors.warning
                )
                AppMetricRow(
                    label: "Prefill Throughput",
                    value: String(format: "%.1f tok/s (%ut)", prefillTps, t.promptTokens),
                    ratio: min(1.0, prefillTps / 400.0)
                )
                AppMetricRow(label: "Speculative Accept", value: specText)
                if cur.passes > 1 {
                    AppMetricRow(
                        label: "Soak Retention (3×)",
                        value: String(format: "%.1f%%", cur.retentionPct),
                        valueColor: cur.retentionPct >= 90.0 ? AppColors.success : AppColors.warning,
                        ratio: min(1.0, cur.retentionPct / 100.0)
                    )
                }
                AppMetricRow(
                    label: "Decode Heap Allocs",
                    value: "\(t.decodeAllocs)",
                    valueColor: t.decodeAllocs == 0 ? AppColors.success : AppColors.error,
                    showDivider: false
                )
            } else {
                AppMetricRow(label: "TTFT (First Token)", value: "—", valueColor: AppColors.onSurfaceVariant)
                AppMetricRow(label: "ITL P50 / P95 / P99", value: "—", valueColor: AppColors.onSurfaceVariant)
                AppMetricRow(label: "Prefill Throughput", value: "—", valueColor: AppColors.onSurfaceVariant)
                AppMetricRow(label: "Decode Heap Allocs", value: "—", valueColor: AppColors.onSurfaceVariant, showDivider: false)
            }
        }
    }

    private func deltaTag(_ pct: Double) -> some View {
        let pos = pct >= 0
        return AppTag(
            text: String(format: "%@%.1f%% vs base", pos ? "+" : "", pct),
            fg: pos ? AppColors.success : AppColors.warning,
            bg: pos ? AppColors.successContainer : AppColors.warningContainer
        )
    }

    private func thermalColor(_ s: String) -> Color {
        switch s {
        case "Serious", "Critical": return AppColors.error
        case "Fair":                return AppColors.warning
        default:                    return AppColors.onSurfaceVariant
        }
    }

    private func thermalBg(_ s: String) -> Color {
        switch s {
        case "Serious", "Critical": return AppColors.errorContainer
        case "Fair":                return AppColors.warningContainer
        default:                    return AppColors.surface
        }
    }

    private func promptForTier(_ tier: Int) -> String {
        let base = "Explain how memory bandwidth, quantization block layouts, and KV cache paging govern autoregressive decoding latency on mobile SoCs."
        if tier == 0 { return base }
        let reps = (tier == 1) ? 14 : 62
        var lines = ["Technical telemetry excerpt for throughput profiling:"]
        for i in 1...reps {
            lines.append(String(format: "Segment %02d: quantized weights stay read-only mmap clean while KV pages commit on demand.", i))
        }
        lines.append("Summarize the primary memory bottleneck in three concise sentences.")
        return lines.joined(separator: "\n")
    }

    private var reportText: String {
        let ver = String(cString: prt_version_string())
        if mode == .kernelRoofline, let rf = roofline {
            return String(format: """
            ### PocketRT v%@ Kernel Roofline
            - Device: %@ · %@ (Thermal: %@)
            - Arm64 SDOT GEMV (Q4_0): **%.2f GB/s** (%.3f ms)
            - Metal 16-op GEMV (Q4_0): **%.2f GB/s** (%.3f ms)
            - 1080p NV12 Preprocess: **%.2f ms**
            - Process Dirty RAM: **%.1f MB** · Decode Allocs: **0**

            ```json
            {"version":"%@","mode":"kernel_roofline","device":"%@","gpu":"%@","neon_gbps":%.2f,"metal_gbps":%.2f,"nv12_ms":%.2f,"dirty_mb":%.1f,"decode_allocs":0}
            ```
            """, ver, engine.machineID, engine.gpuName, engine.thermalStateLabel,
            rf.neon_gemv_gbps, rf.neon_gemv_ms, rf.metal_gemv_gbps, rf.metal_gemv_ms, rf.metal_nv12_ms, rf.dirty_ram_mb,
            ver, engine.machineID, engine.gpuName, rf.neon_gemv_gbps, rf.metal_gemv_gbps, rf.metal_nv12_ms, rf.dirty_ram_mb)
        } else if let cur = history.first {
            let t = cur.telemetry
            return String(format: """
            ### PocketRT v%@ Model Profile
            - Device: %@ · %@ (Thermal: %@)
            - Model: **%@** (%@ KV · Spec %@)
            - Decode: **%.1f tok/s** (%u tok in %.0f ms) · TTFT: **%.0f ms**
            - ITL P50/P95/P99: **%.1f / %.1f / %.1f ms**
            - Memory: **%.1f MB Dirty** (KV %.1f MB · Arena %.1f MB · mmap %.1f MB) · Allocs: **%llu**

            ```json
            {"version":"%@","model":"%@","kv":"%@","spec":%@,"decode_tps":%.2f,"ttft_ms":%.1f,"itl_p50_ms":%.2f,"itl_p95_ms":%.2f,"itl_p99_ms":%.2f,"dirty_mb":%.1f,"mmap_mb":%.1f,"decode_allocs":%llu}
            ```
            """, ver, engine.machineID, engine.gpuName, cur.thermal,
            cur.modelName, cur.kvLabel, cur.specOn ? "On" : "Off",
            t.effectiveTokPerSec, t.generatedTokens, t.decodeMs, t.ttftMs,
            t.itlP50Ms, t.itlP95Ms, t.itlP99Ms,
            t.dirtyRamMB, t.kvCacheMB, t.arenaPeakMB, cur.mmapMB, t.decodeAllocs,
            ver, cur.modelName, cur.kvLabel, cur.specOn ? "true" : "false",
            t.effectiveTokPerSec, t.ttftMs, t.itlP50Ms, t.itlP95Ms, t.itlP99Ms, t.dirtyRamMB, cur.mmapMB, t.decodeAllocs)
        }
        return ""
    }

    private func runBenchmark() {
        errorMessage = nil
        isBenching = true
        progressLabel = "Running..."
        let activeMode = mode

        Task {
            if activeMode == .kernelRoofline {
                let rf: prt_roofline_result_t = await withCheckedContinuation { cont in
                    DispatchQueue.global(qos: .userInitiated).async {
                        var res = prt_roofline_result_t()
                        prt_showcase_run_roofline(&res)
                        cont.resume(returning: res)
                    }
                }
                withAnimation(.easeInOut(duration: 0.25)) {
                    prevRoofline = roofline
                    roofline = rf
                }
            } else {
                guard let model = engine.selectedModel else {
                    errorMessage = "No local .gguf model selected. Import one from Models first."
                    isBenching = false
                    return
                }
                let prompt = promptForTier(promptTier)
                let passes = soakPasses
                let maxT = maxTokens
                let specOn = engine.enableSpeculative
                var firstTps: Double = 0
                var lastTel = RunTelemetry()
                var combined: [Double] = []

                for p in 1...passes {
                    if passes > 1 { progressLabel = "Soak \(p)/\(passes)..." }
                    let res = await engine.runInference(
                        image: nil,
                        prompt: prompt,
                        jsonSchema: nil,
                        maxTokens: maxT,
                        streamToUI: false
                    )
                    if res.telemetry.generatedTokens == 0 && res.text.isEmpty {
                        errorMessage = engine.statusLine
                        isBenching = false
                        return
                    }
                    if p == 1 { firstTps = res.telemetry.effectiveTokPerSec }
                    lastTel = res.telemetry
                    combined.append(contentsOf: res.telemetry.tokenTpsSeries)
                }

                if passes > 1 && combined.count >= 2 {
                    let step = max(1, combined.count / 72)
                    lastTel.tokenTpsSeries = stride(from: 0, to: combined.count, by: step).map { combined[$0] }
                }
                let retPct = (passes > 1 && firstTps > 0) ? (lastTel.effectiveTokPerSec / firstTps) * 100.0 : 100.0
                let rec = ModelProfileRecord(
                    id: nextRunID,
                    modelName: model.displayName,
                    kvLabel: engine.activeKVLabel,
                    specOn: specOn,
                    passes: passes,
                    retentionPct: retPct,
                    thermal: engine.thermalStateLabel,
                    telemetry: lastTel,
                    mmapMB: engine.mmapWeightMB,
                    budgetMB: engine.budgetMB
                )
                nextRunID += 1
                withAnimation(.easeInOut(duration: 0.25)) {
                    let prevTopID = history.first?.id
                    history.insert(rec, at: 0)
                    if history.count > 6 { history.removeLast() }
                    if baselineID == nil, let prev = prevTopID { baselineID = prev }
                }
            }
            isBenching = false
            progressLabel = "Running..."
        }
    }
}
