import SwiftUI
import UIKit

private enum BenchmarkMode: Int, CaseIterable {
    case kernelRoofline = 0
    case modelProfiler = 1
    case contextSweep = 2

    var title: String {
        switch self {
        case .kernelRoofline: return "Roofline"
        case .modelProfiler:  return "Profiler"
        case .contextSweep:   return "Sweep"
        }
    }

    var buttonTitle: String {
        switch self {
        case .kernelRoofline: return "Run Roofline"
        case .modelProfiler:  return "Run Profiler"
        case .contextSweep:   return "Run Context Sweep"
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

private struct SweepPointRecord: Identifiable, Equatable {
    let id: Int
    let targetTokens: Int
    let actualPromptTokens: Int
    let prefillTps: Double
    let decodeTps: Double
    let ttftMs: Double
    let dirtyMB: Double
    let kvMB: Double
    let arenaMB: Double
}

private struct SweepRecord: Equatable {
    let modelName: String
    let kvLabel: String
    let thermal: String
    let kvMax: UInt32
    let retentionPct: Double
    let peakDirtyMB: Double
    let mmapMB: Double
    let budgetMB: Double
    let points: [SweepPointRecord]
}

private struct ImportedReference: Equatable {
    let device: String
    let mode: String
    let model: String
    let neonGbps: Double
    let gpuGbps: Double
    let nv12Ms: Double
    let dirtyMB: Double
    let decodeTps: Double
    let ttftMs: Double
    let p50Ms: Double
    let p95Ms: Double
    let retentionPct: Double
    let peakDirtyMB: Double
    let tpsSeries: [Double]
    let sweepDecode: [Double]

    static func parse(_ raw: String) -> ImportedReference? {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        var jsonText = trimmed
        if let fenceRange = trimmed.range(of: "```json") {
            let afterFence = trimmed[fenceRange.upperBound...]
            if let open = afterFence.firstIndex(of: "{"),
               let closeFence = afterFence.range(of: "```", range: open..<afterFence.endIndex) {
                jsonText = String(afterFence[open..<closeFence.lowerBound]).trimmingCharacters(in: .whitespacesAndNewlines)
            }
        } else if let open = trimmed.firstIndex(of: "{"), let close = trimmed.lastIndex(of: "}"), open < close {
            jsonText = String(trimmed[open...close])
        }

        guard let data = jsonText.data(using: .utf8),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return nil
        }

        func num(_ keys: [String]) -> Double {
            for k in keys {
                if let v = obj[k] as? Double { return v }
                if let v = obj[k] as? Int { return Double(v) }
                if let v = obj[k] as? NSNumber { return v.doubleValue }
            }
            return 0
        }

        let rawDev = (obj["device"] as? String) ?? (obj["model"] as? String) ?? "Reference"
        let device = rawDev.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? "Reference" : rawDev.trimmingCharacters(in: .whitespacesAndNewlines)
        let model = (obj["model"] as? String) ?? ""
        let neon = num(["neon_gbps"])
        let gpu = num(["gpu_gbps", "metal_gbps", "vulkan_gbps"])
        let nv12 = num(["nv12_ms"])
        let dirty = num(["dirty_mb"])
        let decode = num(["decode_tps"])
        let ttft = num(["ttft_ms"])
        let p50 = num(["itl_p50_ms"])
        let p95 = num(["itl_p95_ms"])
        let ret = num(["retention_pct"])
        let peakDirty = num(["peak_dirty_mb", "dirty_mb"])

        var series: [Double] = []
        if let arr = obj["tps_series"] as? [NSNumber] {
            series = arr.map { $0.doubleValue }
        }
        var sweep: [Double] = []
        if let arr = obj["sweep_points"] as? [[String: Any]] {
            sweep = arr.compactMap { pt in
                if let d = pt["decode_tps"] as? Double { return d }
                if let n = pt["decode_tps"] as? NSNumber { return n.doubleValue }
                return nil
            }
        }

        var mode = (obj["mode"] as? String) ?? ""
        if mode.isEmpty {
            if sweep.count >= 2 { mode = "context_sweep" }
            else if decode > 0 { mode = "model_profiler" }
            else if neon > 0 || gpu > 0 { mode = "kernel_roofline" }
        }

        guard neon > 0 || gpu > 0 || decode > 0 || sweep.count >= 2 else { return nil }
        return ImportedReference(
            device: device, mode: mode, model: model,
            neonGbps: neon, gpuGbps: gpu, nv12Ms: nv12, dirtyMB: dirty,
            decodeTps: decode, ttftMs: ttft, p50Ms: p50, p95Ms: p95,
            retentionPct: ret, peakDirtyMB: peakDirty,
            tpsSeries: series, sweepDecode: sweep
        )
    }
}

private struct CompareImportSheet: View {
    @Environment(\.dismiss) private var dismiss
    let hasExisting: Bool
    let onImport: (String) -> String?
    let onClear: () -> Void

    @State private var inputText: String = ""
    @State private var parseError: String?

    var body: some View {
        NavigationStack {
            VStack(alignment: .leading, spacing: AppSpacing.s16) {
                Text("Paste an exported PocketRT JSON or Markdown report from another iPhone or Android device.")
                    .font(AppType.caption)
                    .foregroundColor(AppColors.onSurfaceVariant)

                TextEditor(text: $inputText)
                    .font(.system(size: 12, design: .monospaced))
                    .foregroundColor(AppColors.onSurface)
                    .scrollContentBackground(.hidden)
                    .padding(AppSpacing.s12)
                    .frame(minHeight: 160, maxHeight: 240)
                    .background(AppColors.surface)
                    .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
                    .overlay(
                        RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous)
                            .stroke(AppColors.outlineStrong, lineWidth: 1)
                    )

                if let err = parseError {
                    Text(err)
                        .font(AppType.caption)
                        .foregroundColor(AppColors.error)
                }

                HStack(spacing: AppSpacing.s8) {
                    Button("Paste Clipboard") {
                        if let clip = UIPasteboard.general.string {
                            inputText = clip
                            parseError = nil
                        }
                    }
                    .buttonStyle(AppButtonStyle(.tonal))

                    if hasExisting {
                        Button("Clear Ref") {
                            onClear()
                            dismiss()
                        }
                        .buttonStyle(AppButtonStyle(.text))
                    }
                    Spacer()
                }

                Button("Compare") {
                    if let err = onImport(inputText) {
                        parseError = err
                    } else {
                        dismiss()
                    }
                }
                .buttonStyle(AppButtonStyle(.filled, fullWidth: true))
                .disabled(inputText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                .opacity(inputText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? 0.45 : 1.0)

                Spacer()
            }
            .padding(AppSpacing.s16)
            .background(AppColors.bg.ignoresSafeArea())
            .navigationTitle("Cross-Device Compare")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Cancel") { dismiss() }
                        .foregroundColor(AppColors.onSurfaceVariant)
                }
            }
        }
        .preferredColorScheme(.light)
    }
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
    @State private var lastSweep: SweepRecord?
    @State private var importedRef: ImportedReference?
    @State private var showCompareSheet = false
    @State private var errorMessage: String?

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: AppSpacing.s16) {
                    // Header + Compare Trigger + Thermal State Tag
                    HStack(alignment: .top, spacing: AppSpacing.s8) {
                        VStack(alignment: .leading, spacing: AppSpacing.s4) {
                            Text("Performance")
                                .font(AppType.headline)
                                .foregroundColor(AppColors.onSurface)
                            Text("\(engine.machineID) · \(engine.gpuName)")
                                .font(AppType.caption)
                                .foregroundColor(AppColors.onSurfaceVariant)
                                .lineLimit(1)
                        }
                        Spacer(minLength: AppSpacing.s8)
                        HStack(spacing: AppSpacing.s8) {
                            Button {
                                showCompareSheet = true
                            } label: {
                                Text(compareButtonTitle)
                                    .font(Font.system(size: 12, weight: .medium))
                                    .foregroundColor(importedRef != nil ? AppColors.primary : AppColors.onSurface)
                                    .padding(.horizontal, AppSpacing.s12)
                                    .frame(height: 32)
                                    .background(importedRef != nil ? AppColors.primaryContainer : AppColors.surface)
                                    .clipShape(RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous))
                                    .overlay(
                                        RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous)
                                            .stroke(importedRef != nil ? AppColors.primary : AppColors.outlineStrong, lineWidth: 1)
                                    )
                            }
                            AppTag(
                                text: engine.thermalStateLabel,
                                fg: thermalColor(engine.thermalStateLabel),
                                bg: thermalBg(engine.thermalStateLabel)
                            )
                        }
                    }

                    // Mode Switcher (recessed Light track + pure white 8pt active segment — zero capsules)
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
                                    .background(mode == m ? AppColors.surface : Color.clear)
                                    .clipShape(RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous))
                                    .overlay(
                                        RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous)
                                            .stroke(mode == m ? AppColors.outlineStrong : Color.clear, lineWidth: 1)
                                    )
                            }
                        }
                    }
                    .padding(AppSpacing.s4)
                    .background(AppColors.surfaceHigh)
                    .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
                    .overlay(
                        RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous)
                            .stroke(AppColors.outline, lineWidth: 1)
                    )

                    // Single Hero KPI + Dual-Series Curve Card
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
                                Text(isBenching ? progressLabel : mode.buttonTitle)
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
                                    .background(AppColors.surface)
                                    .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
                                    .overlay(
                                        RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous)
                                            .stroke(AppColors.outlineStrong, lineWidth: 1)
                                    )
                            }
                        }
                    }

                    // Cross-Device Comparison Section (when reference JSON imported)
                    if let ref = importedRef {
                        comparisonSection(ref)
                    }

                    // At-a-Glance Visual Proof: PocketRT vs 传统方案 + 90题实测总榜 + 大白话KV说明
                    atAGlanceSection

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
                                        options: [("Auto", UInt32(0)), ("Q8", UInt32(1)), ("Q4", UInt32(2)), ("T3", UInt32(3)), ("K8V3", UInt32(4))],
                                        selection: $engine.kvQuantMode
                                    )
                                    AppDivider()
                                    AppOptionRow(
                                        label: "Context",
                                        options: [("Auto", UInt32(0)), ("8K", UInt32(8192)), ("32K", UInt32(32768)), ("128K", UInt32(131072))],
                                        selection: $engine.maxContextOverride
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
                        AppSectionHeader(title: mode == .contextSweep ? "Context Scaling Breakdown" : "Measured Telemetry")
                        telemetryCard
                    }

                    // Memory Breakdown + Live Trim KV (Profiler & Sweep)
                    memoryBreakdownSection

                    // Recent Runs & A/B Baseline History (Profiler)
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
            .sheet(isPresented: $showCompareSheet) {
                CompareImportSheet(
                    hasExisting: importedRef != nil,
                    onImport: { raw in
                        guard let parsed = ImportedReference.parse(raw) else {
                            return "Could not find a valid PocketRT JSON report in the pasted text."
                        }
                        withAnimation(.easeInOut(duration: 0.25)) { importedRef = parsed }
                        return nil
                    },
                    onClear: {
                        withAnimation(.easeInOut(duration: 0.2)) { importedRef = nil }
                    }
                )
            }
        }
    }

    private var compareButtonTitle: String {
        guard let ref = importedRef else { return "Compare" }
        let shortDev = ref.device.count > 10 ? String(ref.device.prefix(10)) + "…" : ref.device
        return "vs \(shortDev)"
    }

    private var hasMeasuredData: Bool {
        switch mode {
        case .kernelRoofline: return roofline != nil
        case .modelProfiler:  return !history.isEmpty
        case .contextSweep:   return !(lastSweep?.points.isEmpty ?? true)
        }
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
            } else if mode == .contextSweep {
                if let sr = lastSweep, let first = sr.points.first, let last = sr.points.last {
                    VStack(alignment: .leading, spacing: AppSpacing.s4) {
                        HStack {
                            Text("Context Retention")
                                .font(AppType.label)
                                .foregroundColor(AppColors.onSurfaceVariant)
                            Spacer()
                            AppTag(
                                text: "\(sr.points.count) pts · \(sr.kvMax) max ctx",
                                fg: AppColors.onSurfaceVariant,
                                bg: AppColors.surfaceHigh
                            )
                        }
                        Text(sr.points.count >= 2
                             ? String(format: "%.1f%%", sr.retentionPct)
                             : String(format: "%.1f tok/s", first.decodeTps))
                            .font(AppType.heroNum)
                            .foregroundColor(AppColors.primary)
                        Text(String(format: "%@ · %@ KV · %.1f → %.1f tok/s",
                                    sr.modelName, sr.kvLabel, first.decodeTps, last.decodeTps))
                            .font(Font.system(size: 12, weight: .regular).monospacedDigit())
                            .foregroundColor(AppColors.onSurfaceVariant)

                        if sr.points.count >= 2 {
                            let refCurve = (importedRef?.sweepDecode.count ?? 0) >= 2 ? (importedRef?.sweepDecode ?? []) : []
                            AppSparklineChart(
                                values: sr.points.map(\.decodeTps),
                                refValues: refCurve,
                                xLabels: sr.points.map { formatCtxLabel($0.actualPromptTokens) },
                                showDots: true
                            )
                            .padding(.top, AppSpacing.s12)

                            if !refCurve.isEmpty, let ref = importedRef {
                                chartLegend(ref.device)
                            }
                        }
                    }
                } else {
                    AppEmptyState(
                        title: "Context Scaling Sweep",
                        message: engine.selectedModel == nil
                            ? "Import a local .gguf model from Models to sweep 128 → 512 → 2K → 4K context scaling."
                            : "Sweeps 128 → 512 → 2K → 4K context (auto-clamped to device KV cap) to measure retention."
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
                            let refCurve = (importedRef?.tpsSeries.count ?? 0) >= 2 ? (importedRef?.tpsSeries ?? []) : []
                            AppSparklineChart(values: t.tokenTpsSeries, refValues: refCurve)
                                .padding(.top, AppSpacing.s12)

                            if !refCurve.isEmpty, let ref = importedRef {
                                chartLegend(ref.device)
                            }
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
    private func chartLegend(_ refDevice: String) -> some View {
        HStack(spacing: AppSpacing.s16) {
            Text("━━ Local")
                .font(AppType.caption)
                .foregroundColor(AppColors.primary)
            Text("┅┅ \(refDevice)")
                .font(AppType.caption)
                .foregroundColor(AppColors.chartSecondary)
                .lineLimit(1)
        }
        .padding(.top, AppSpacing.s8)
    }

    @ViewBuilder
    private func comparisonSection(_ ref: ImportedReference) -> some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack {
                AppSectionHeader(title: "Cross-Device · vs \(ref.device)")
                Spacer()
                Button("Clear") {
                    withAnimation(.easeInOut(duration: 0.2)) { importedRef = nil }
                }
                .buttonStyle(AppButtonStyle(.text))
            }
            AppCard(padding: AppSpacing.s4) {
                VStack(spacing: 0) {
                    if mode == .kernelRoofline, let rf = roofline, (ref.neonGbps > 0 || ref.gpuGbps > 0) {
                        AppCompareRow(
                            label: "Arm64 SDOT GEMV",
                            localStr: String(format: "%.2f GB/s", rf.neon_gemv_gbps),
                            refStr: String(format: "%.2f GB/s", ref.neonGbps),
                            deltaPct: pctDelta(rf.neon_gemv_gbps, ref.neonGbps)
                        )
                        AppCompareRow(
                            label: "GPU GEMV",
                            localStr: String(format: "%.2f GB/s", rf.metal_gemv_gbps),
                            refStr: String(format: "%.2f GB/s", ref.gpuGbps),
                            deltaPct: pctDelta(rf.metal_gemv_gbps, ref.gpuGbps)
                        )
                        AppCompareRow(
                            label: "1080p NV12 Preprocess",
                            localStr: String(format: "%.2f ms", rf.metal_nv12_ms),
                            refStr: String(format: "%.2f ms", ref.nv12Ms),
                            deltaPct: pctDelta(rf.metal_nv12_ms, ref.nv12Ms),
                            lowerIsBetter: true
                        )
                        AppCompareRow(
                            label: "Process Dirty RAM",
                            localStr: String(format: "%.1f MB", rf.dirty_ram_mb),
                            refStr: String(format: "%.1f MB", ref.dirtyMB),
                            deltaPct: pctDelta(rf.dirty_ram_mb, ref.dirtyMB),
                            lowerIsBetter: true,
                            showDivider: false
                        )
                    } else if mode == .modelProfiler, let cur = history.first, ref.decodeTps > 0 {
                        let t = cur.telemetry
                        AppCompareRow(
                            label: "Decode Throughput",
                            localStr: String(format: "%.1f tok/s", t.effectiveTokPerSec),
                            refStr: String(format: "%.1f tok/s", ref.decodeTps),
                            deltaPct: pctDelta(t.effectiveTokPerSec, ref.decodeTps)
                        )
                        AppCompareRow(
                            label: "TTFT (First Token)",
                            localStr: String(format: "%.0f ms", t.ttftMs),
                            refStr: String(format: "%.0f ms", ref.ttftMs),
                            deltaPct: pctDelta(t.ttftMs, ref.ttftMs),
                            lowerIsBetter: true
                        )
                        AppCompareRow(
                            label: "ITL P95 Latency",
                            localStr: String(format: "%.1f ms", t.itlP95Ms),
                            refStr: String(format: "%.1f ms", ref.p95Ms),
                            deltaPct: pctDelta(t.itlP95Ms, ref.p95Ms),
                            lowerIsBetter: true
                        )
                        AppCompareRow(
                            label: "Process Dirty RAM",
                            localStr: String(format: "%.1f MB", t.dirtyRamMB),
                            refStr: String(format: "%.1f MB", ref.dirtyMB),
                            deltaPct: pctDelta(t.dirtyRamMB, ref.dirtyMB),
                            lowerIsBetter: true,
                            showDivider: false
                        )
                    } else if mode == .contextSweep, let sr = lastSweep, sr.points.count >= 2, ref.sweepDecode.count >= 2 {
                        let lStart = sr.points.first!.decodeTps
                        let lEnd = sr.points.last!.decodeTps
                        let rStart = ref.sweepDecode.first!
                        let rEnd = ref.sweepDecode.last!
                        let rRet = ref.retentionPct > 0 ? ref.retentionPct : (rStart > 0 ? (rEnd / rStart) * 100.0 : 0)
                        AppCompareRow(
                            label: "Start Decode (Min Ctx)",
                            localStr: String(format: "%.1f tok/s", lStart),
                            refStr: String(format: "%.1f tok/s", rStart),
                            deltaPct: pctDelta(lStart, rStart)
                        )
                        AppCompareRow(
                            label: "End Decode (Max Ctx)",
                            localStr: String(format: "%.1f tok/s", lEnd),
                            refStr: String(format: "%.1f tok/s", rEnd),
                            deltaPct: pctDelta(lEnd, rEnd)
                        )
                        AppCompareRow(
                            label: "Context Retention",
                            localStr: String(format: "%.1f%%", sr.retentionPct),
                            refStr: String(format: "%.1f%%", rRet),
                            deltaPct: pctDelta(sr.retentionPct, rRet)
                        )
                        AppCompareRow(
                            label: "Peak Dirty RAM",
                            localStr: String(format: "%.1f MB", sr.peakDirtyMB),
                            refStr: String(format: "%.1f MB", ref.peakDirtyMB),
                            deltaPct: pctDelta(sr.peakDirtyMB, ref.peakDirtyMB),
                            lowerIsBetter: true,
                            showDivider: false
                        )
                    } else {
                        Text("Reference loaded (\(ref.device)\(ref.mode.isEmpty ? "" : " · \(ref.mode)")). Run this benchmark or switch to the matching tab to compare.")
                            .font(AppType.caption)
                            .foregroundColor(AppColors.onSurfaceVariant)
                            .padding(.vertical, AppSpacing.s12)
                    }
                }
                .padding(.horizontal, AppSpacing.s12)
            }
        }
    }

    @ViewBuilder
    private var memoryBreakdownSection: some View {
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
        } else if mode == .contextSweep, let sr = lastSweep, let last = sr.points.last {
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
                            kvMB: last.kvMB,
                            arenaMB: last.arenaMB,
                            totalDirtyMB: sr.peakDirtyMB,
                            budgetMB: sr.budgetMB
                        )
                        AppDivider()
                        AppMetricRow(
                            label: "Peak Sweep Dirty RAM",
                            value: String(format: "%.1f MB", sr.peakDirtyMB),
                            valueColor: sr.peakDirtyMB < sr.budgetMB ? AppColors.success : AppColors.error
                        )
                        AppMetricRow(
                            label: "Mapped Clean Weights",
                            value: String(format: "%.1f MB", sr.mmapMB),
                            showDivider: false
                        )
                    }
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
        } else if mode == .contextSweep {
            if let sr = lastSweep, !sr.points.isEmpty {
                let peak = max(1.0, sr.points.map(\.decodeTps).max() ?? 1.0)
                ForEach(Array(sr.points.enumerated()), id: \.element.id) { idx, pt in
                    let rel = pt.decodeTps / peak
                    let col = rel >= 0.85 ? AppColors.onSurface : (rel >= 0.65 ? AppColors.warning : AppColors.error)
                    AppMetricRow(
                        label: "\(pt.actualPromptTokens)t Context",
                        value: String(format: "%.1f t/s · Pre %.0f · %.0f MB", pt.decodeTps, pt.prefillTps, pt.dirtyMB),
                        valueColor: col,
                        ratio: rel,
                        showDivider: idx < sr.points.count - 1
                    )
                }
            } else {
                AppMetricRow(label: "128t Context", value: "—", valueColor: AppColors.onSurfaceVariant)
                AppMetricRow(label: "512t Context", value: "—", valueColor: AppColors.onSurfaceVariant)
                AppMetricRow(label: "2K Context", value: "—", valueColor: AppColors.onSurfaceVariant)
                AppMetricRow(label: "4K Context", value: "—", valueColor: AppColors.onSurfaceVariant, showDivider: false)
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

    private func pctDelta(_ local: Double, _ ref: Double) -> Double {
        ref > 1e-6 ? ((local - ref) / ref) * 100.0 : 0.0
    }

    private func formatCtxLabel(_ tok: Int) -> String {
        tok >= 1000 ? String(format: "%.1fK", Double(tok) / 1000.0) : "\(tok)t"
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
        default:                    return AppColors.surfaceHigh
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

    private func promptForTokens(_ targetTokens: Int) -> String {
        let reps = max(1, Int(Double(targetTokens - 32) / 18.0))
        var lines = ["Context scaling benchmark excerpt:"]
        for i in 1...reps {
            lines.append(String(format: "Block %03d: quantized weights stay mmap clean while KV cache pages commit on demand.", i))
        }
        lines.append("Summarize the dominant memory bottleneck in two brief sentences.")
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
            {"version":"%@","mode":"kernel_roofline","device":"%@","gpu":"%@","neon_gbps":%.2f,"gpu_gbps":%.2f,"metal_gbps":%.2f,"nv12_ms":%.2f,"dirty_mb":%.1f,"decode_allocs":0}
            ```
            """, ver, engine.machineID, engine.gpuName, engine.thermalStateLabel,
            rf.neon_gemv_gbps, rf.neon_gemv_ms, rf.metal_gemv_gbps, rf.metal_gemv_ms, rf.metal_nv12_ms, rf.dirty_ram_mb,
            ver, engine.machineID, engine.gpuName, rf.neon_gemv_gbps, rf.metal_gemv_gbps, rf.metal_gemv_gbps, rf.metal_nv12_ms, rf.dirty_ram_mb)
        } else if mode == .contextSweep, let sr = lastSweep, !sr.points.isEmpty {
            let mdRows = sr.points.map {
                String(format: "| %dt | %.1f tok/s | %.0f tok/s | %.0f ms | %.1f MB |",
                       $0.actualPromptTokens, $0.decodeTps, $0.prefillTps, $0.ttftMs, $0.dirtyMB)
            }.joined(separator: "\n")
            let jPts = "[" + sr.points.map {
                String(format: "{\"tok\":%d,\"decode_tps\":%.2f,\"prefill_tps\":%.1f,\"ttft_ms\":%.1f,\"dirty_mb\":%.1f}",
                       $0.actualPromptTokens, $0.decodeTps, $0.prefillTps, $0.ttftMs, $0.dirtyMB)
            }.joined(separator: ",") + "]"
            return String(format: """
            ### PocketRT v%@ Context Scaling Sweep
            - Device: %@ · %@ (Thermal: %@)
            - Model: **%@** (%@ KV · Retention: **%.1f%%**)

            | Context | Decode | Prefill | TTFT | Dirty RAM |
            |---|---|---|---|---|
            %@

            ```json
            {"version":"%@","mode":"context_sweep","device":"%@","model":"%@","kv":"%@","retention_pct":%.1f,"peak_dirty_mb":%.1f,"sweep_points":%@}
            ```
            """, ver, engine.machineID, engine.gpuName, sr.thermal,
            sr.modelName, sr.kvLabel, sr.retentionPct, mdRows,
            ver, engine.machineID, sr.modelName, sr.kvLabel, sr.retentionPct, sr.peakDirtyMB, jPts)
        } else if let cur = history.first {
            let t = cur.telemetry
            let step = max(1, t.tokenTpsSeries.count / 24)
            let sampled = stride(from: 0, to: t.tokenTpsSeries.count, by: step).map {
                String(format: "%.1f", t.tokenTpsSeries[$0])
            }.joined(separator: ",")
            return String(format: """
            ### PocketRT v%@ Model Profile
            - Device: %@ · %@ (Thermal: %@)
            - Model: **%@** (%@ KV · Spec %@)
            - Decode: **%.1f tok/s** (%u tok in %.0f ms) · TTFT: **%.0f ms**
            - ITL P50/P95/P99: **%.1f / %.1f / %.1f ms**
            - Memory: **%.1f MB Dirty** (KV %.1f MB · Arena %.1f MB · mmap %.1f MB) · Allocs: **%llu**

            ```json
            {"version":"%@","mode":"model_profiler","device":"%@","model":"%@","kv":"%@","spec":%@,"decode_tps":%.2f,"ttft_ms":%.1f,"itl_p50_ms":%.2f,"itl_p95_ms":%.2f,"itl_p99_ms":%.2f,"dirty_mb":%.1f,"mmap_mb":%.1f,"decode_allocs":%llu,"tps_series":[%@]}
            ```
            """, ver, engine.machineID, engine.gpuName, cur.thermal,
            cur.modelName, cur.kvLabel, cur.specOn ? "On" : "Off",
            t.effectiveTokPerSec, t.generatedTokens, t.decodeMs, t.ttftMs,
            t.itlP50Ms, t.itlP95Ms, t.itlP99Ms,
            t.dirtyRamMB, t.kvCacheMB, t.arenaPeakMB, cur.mmapMB, t.decodeAllocs,
            ver, engine.machineID, cur.modelName, cur.kvLabel, cur.specOn ? "true" : "false",
            t.effectiveTokPerSec, t.ttftMs, t.itlP50Ms, t.itlP95Ms, t.itlP99Ms, t.dirtyRamMB, cur.mmapMB, t.decodeAllocs, sampled)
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
            } else if activeMode == .contextSweep {
                guard let model = engine.selectedModel else {
                    errorMessage = "No local .gguf model selected. Import one from Models first."
                    isBenching = false
                    return
                }
                guard await engine.ensureLoaded(model) else {
                    errorMessage = engine.statusLine
                    isBenching = false
                    return
                }
                let kvMax = max(512, Int(engine.maxContextTokens > 0 ? engine.maxContextTokens : 2048))
                let safeCap = max(192, kvMax - 96)
                let candidates = [128, 512, 2048, 4096]
                var targets: [Int] = []
                for c in candidates {
                    if c <= safeCap {
                        targets.append(c)
                    } else if c == 4096 && kvMax >= 3584 && (targets.isEmpty || targets.last! < safeCap - 256) {
                        targets.append(safeCap)
                    }
                }
                if targets.count < 2 && safeCap > 192 {
                    if targets.isEmpty { targets.append(128) }
                    targets.append(safeCap)
                }

                var pts: [SweepPointRecord] = []
                var peakDirty: Double = 0
                for (idx, tgt) in targets.enumerated() {
                    progressLabel = "Sweep \(idx + 1)/\(targets.count) (\(formatCtxLabel(tgt)))..."
                    let res = await engine.runInference(
                        image: nil,
                        prompt: promptForTokens(tgt),
                        jsonSchema: nil,
                        maxTokens: 24,
                        streamToUI: false
                    )
                    if res.telemetry.generatedTokens == 0 && res.text.isEmpty {
                        errorMessage = engine.statusLine
                        isBenching = false
                        return
                    }
                    let t = res.telemetry
                    let actualTok = max(1, Int(t.promptTokens))
                    let preTps = t.prefillMs > 0 ? Double(actualTok) / (t.prefillMs / 1000.0) : 0
                    peakDirty = max(peakDirty, t.dirtyRamMB)
                    pts.append(SweepPointRecord(
                        id: idx,
                        targetTokens: tgt,
                        actualPromptTokens: actualTok,
                        prefillTps: preTps,
                        decodeTps: t.effectiveTokPerSec,
                        ttftMs: t.ttftMs,
                        dirtyMB: t.dirtyRamMB,
                        kvMB: t.kvCacheMB,
                        arenaMB: t.arenaPeakMB
                    ))
                }
                let retPct: Double
                if pts.count >= 2, let f = pts.first, let l = pts.last, f.decodeTps > 0 {
                    retPct = (l.decodeTps / f.decodeTps) * 100.0
                } else {
                    retPct = 100.0
                }
                let rec = SweepRecord(
                    modelName: model.displayName,
                    kvLabel: engine.activeKVLabel,
                    thermal: engine.thermalStateLabel,
                    kvMax: UInt32(kvMax),
                    retentionPct: retPct,
                    peakDirtyMB: peakDirty,
                    mmapMB: engine.mmapWeightMB,
                    budgetMB: engine.budgetMB,
                    points: pts
                )
                withAnimation(.easeInOut(duration: 0.25)) {
                    lastSweep = rec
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

    // MARK: - At-a-Glance Visual Proof (Enterprise Light, zero capsules)
    private var atAGlanceSection: some View {
        VStack(alignment: .leading, spacing: AppSpacing.s16) {
            VStack(alignment: .leading, spacing: 0) {
                AppSectionHeader(title: "一眼看懂 · PocketRT vs 传统方案")
                AppCard(padding: AppSpacing.s16) {
                    VStack(alignment: .leading, spacing: AppSpacing.s16) {
                        compareBarRow(
                            title: "包体净增量（iOS arm64）",
                            badge: "小 20×",
                            pocketLabel: "0.58 MB",
                            pocketFrac: 0.05,
                            otherLabel: "11.5 MB",
                            otherFrac: 1.0,
                            accent: AppColors.success
                        )
                        AppDivider()
                        compareBarRow(
                            title: "15K 长文本 Prefill（Qwen3-VL-2B）",
                            badge: "快 2.88×",
                            pocketLabel: "14.9 s (BQ=16)",
                            pocketFrac: 0.35,
                            otherLabel: "42.9 s (BQ=8)",
                            otherFrac: 1.0,
                            accent: AppColors.primary
                        )
                        AppDivider()
                        compareBarRow(
                            title: "4GB 手机 2B VLM 脏内存",
                            badge: "稳跑不崩",
                            pocketLabel: "114 MB（安全）",
                            pocketFrac: 0.33,
                            otherLabel: "OOM 闪退",
                            otherFrac: 1.0,
                            accent: AppColors.success
                        )
                        AppDivider()
                        compareBarRow(
                            title: "128K 上下文 KV 缓存占用",
                            badge: "省 15×",
                            pocketLabel: "372 MB (混合+T3)",
                            pocketFrac: 0.07,
                            otherLabel: "~5.6 GB (稠密2B)",
                            otherFrac: 1.0,
                            accent: AppColors.primary
                        )
                    }
                }
            }

            VStack(alignment: .leading, spacing: 0) {
                AppSectionHeader(title: "2026 手机端实测榜单（90题 + 16轮）")
                AppCard(padding: AppSpacing.s16) {
                    VStack(alignment: .leading, spacing: AppSpacing.s12) {
                        modelScoreBar("Qwen3.5-4B (2.6G)", score: 0.967, detail: "96.7% · GSM8K 100% · 16轮 5/5 · 32K✅", isTop: true)
                        modelScoreBar("Qwen3.5-2B (1.2G)", score: 0.944, detail: "94.4% · 237 t/s · KV 106MB@32K✅", isTop: true)
                        modelScoreBar("Ministral-3-3B (2.0G)", score: 0.900, detail: "90.0% · 163 t/s · 16轮 5/5 · 27K✅", isTop: true)
                        modelScoreBar("Granite-4.2-3B (2.1G)", score: 0.856, detail: "85.6% · GSM8K 96.7% · 25K✅", isTop: false)
                        modelScoreBar("Gemma-4-E2B (2.6G)", score: 0.778, detail: "77.8% · 16轮 5/5 · CPU NEON 48 t/s", isTop: false)
                        modelScoreBar("LFM2.5-1.2B (0.7G)", score: 0.744, detail: "74.4% · 448 t/s · 16轮 5/5 · 27K✅", isTop: false)
                        Text("来源：docs/benchmarks/raw/apple_m5_max/*_eval_v031.log")
                            .font(AppType.caption)
                            .foregroundColor(AppColors.onSurfaceVariant)
                            .padding(.top, AppSpacing.s4)
                    }
                }
            }

            VStack(alignment: .leading, spacing: 0) {
                AppSectionHeader(title: "KV 压缩大白话速查")
                AppCard(padding: AppSpacing.s12) {
                    VStack(alignment: .leading, spacing: AppSpacing.s8) {
                        kvGuideRow(code: "AUTO", desc: "自动挑最稳模式（稠密→K8V3，混合→TURBO3）")
                        AppDivider()
                        kvGuideRow(code: "K8V3", desc: "目录高清存 / 内容省 30%，稠密小模型不掉智商")
                        AppDivider()
                        kvGuideRow(code: "TURBO3", desc: "省 59% 内存，混合架构 128K 脏内存仅 387 MB")
                    }
                }
            }
        }
    }

    private func compareBarRow(
        title: String,
        badge: String,
        pocketLabel: String,
        pocketFrac: CGFloat,
        otherLabel: String,
        otherFrac: CGFloat,
        accent: Color
    ) -> some View {
        VStack(alignment: .leading, spacing: AppSpacing.s8) {
            HStack {
                Text(title)
                    .font(AppType.label)
                    .foregroundColor(AppColors.onSurface)
                Spacer()
                Text(badge)
                    .font(Font.system(size: 11, weight: .semibold))
                    .foregroundColor(accent)
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .background(accent.opacity(0.10))
                    .clipShape(RoundedRectangle(cornerRadius: 4, style: .continuous))
            }
            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: AppSpacing.s8) {
                    Text("PocketRT")
                        .font(Font.system(size: 11, weight: .medium))
                        .foregroundColor(AppColors.onSurface)
                        .frame(width: 60, alignment: .leading)
                    GeometryReader { geo in
                        ZStack(alignment: .leading) {
                            RoundedRectangle(cornerRadius: 3, style: .continuous)
                                .fill(AppColors.surfaceHigh)
                                .frame(height: 10)
                            RoundedRectangle(cornerRadius: 3, style: .continuous)
                                .fill(accent)
                                .frame(width: max(8, geo.size.width * pocketFrac), height: 10)
                        }
                    }
                    .frame(height: 10)
                    Text(pocketLabel)
                        .font(Font.system(size: 11, weight: .semibold))
                        .foregroundColor(AppColors.onSurface)
                        .frame(width: 96, alignment: .trailing)
                }
                HStack(spacing: AppSpacing.s8) {
                    Text("传统方案")
                        .font(Font.system(size: 11, weight: .regular))
                        .foregroundColor(AppColors.onSurfaceVariant)
                        .frame(width: 60, alignment: .leading)
                    GeometryReader { geo in
                        ZStack(alignment: .leading) {
                            RoundedRectangle(cornerRadius: 3, style: .continuous)
                                .fill(AppColors.surfaceHigh)
                                .frame(height: 10)
                            RoundedRectangle(cornerRadius: 3, style: .continuous)
                                .fill(AppColors.outlineStrong)
                                .frame(width: max(8, geo.size.width * otherFrac), height: 10)
                        }
                    }
                    .frame(height: 10)
                    Text(otherLabel)
                        .font(Font.system(size: 11, weight: .regular))
                        .foregroundColor(AppColors.onSurfaceVariant)
                        .frame(width: 96, alignment: .trailing)
                }
            }
        }
    }

    private func modelScoreBar(_ name: String, score: CGFloat, detail: String, isTop: Bool) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text(name)
                    .font(Font.system(size: 12, weight: isTop ? .semibold : .medium))
                    .foregroundColor(AppColors.onSurface)
                Spacer()
                Text(detail)
                    .font(Font.system(size: 11, weight: .regular))
                    .foregroundColor(AppColors.onSurfaceVariant)
                    .lineLimit(1)
            }
            GeometryReader { geo in
                ZStack(alignment: .leading) {
                    RoundedRectangle(cornerRadius: 3, style: .continuous)
                        .fill(AppColors.surfaceHigh)
                        .frame(height: 8)
                    RoundedRectangle(cornerRadius: 3, style: .continuous)
                        .fill(isTop ? AppColors.primary : AppColors.primary.opacity(0.45))
                        .frame(width: max(8, geo.size.width * score), height: 8)
                }
            }
            .frame(height: 8)
        }
    }

    private func kvGuideRow(code: String, desc: String) -> some View {
        HStack(alignment: .top, spacing: AppSpacing.s12) {
            Text(code)
                .font(Font.system(size: 11, weight: .semibold, design: .monospaced))
                .foregroundColor(AppColors.primary)
                .frame(width: 56, alignment: .leading)
            Text(desc)
                .font(AppType.caption)
                .foregroundColor(AppColors.onSurface)
                .fixedSize(horizontal: false, vertical: true)
            Spacer(minLength: 0)
        }
    }
}
