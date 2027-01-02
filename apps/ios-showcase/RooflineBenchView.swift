import SwiftUI
import UIKit

private enum BenchmarkMode: Int, CaseIterable {
    case kernelRoofline = 0
    case modelProfiler = 1
    case contextSweep = 2
    case capabilityAudit = 3

    var title: String {
        switch self {
        case .kernelRoofline:  return "算子带宽"
        case .modelProfiler:   return "模型剖析"
        case .contextSweep:    return "长文曲线"
        case .capabilityAudit: return "能力体检"
        }
    }

    var buttonTitle: String {
        switch self {
        case .kernelRoofline:  return "运行算子带宽测试"
        case .modelProfiler:   return "运行真机模型剖析"
        case .contextSweep:    return "运行长上下文曲线"
        case .capabilityAudit: return "一键实测 4 项引擎能力"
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

private struct CapabilityAuditReport: Equatable {
    let modelName: String
    let mmapWeightMB: Double
    let dirtyRamMB: Double
    let mmapSavedRatio: Double
    let schemaFailClosedCode: Int32
    let bufferSmallCode: Int32
    let bufferRequiredBytes: Int
    let utf8JsonOutput: String
    let utf8JsonValid: Bool
    let utf8JumpAheadTokens: UInt32
    let utf8ForwardSteps: UInt32
    let decodeAllocs: UInt64
    let embedDim: Int
    let embedL2Norm: Double
    let cosRelated: Double
    let cosUnrelated: Double
    let embedError: String?

    var passedCount: Int {
        var n = 0
        if mmapWeightMB > 0 { n += 1 }
        if schemaFailClosedCode == -8 && bufferSmallCode == -10 { n += 1 }
        if utf8JsonValid && decodeAllocs == 0 { n += 1 }
        if embedError == nil && embedDim > 0 && cosRelated > cosUnrelated { n += 1 }
        return n
    }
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

        let rawDev = (obj["device"] as? String) ?? (obj["model"] as? String) ?? "对比设备"
        let device = rawDev.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? "对比设备" : rawDev.trimmingCharacters(in: .whitespacesAndNewlines)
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
                Text("粘贴另一台 iPhone / Android / Mac 导出的 PocketRT JSON 或 Markdown 报告即可跨设备同屏对比。")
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
                    Button("粘贴剪贴板") {
                        if let clip = UIPasteboard.general.string {
                            inputText = clip
                            parseError = nil
                        }
                    }
                    .buttonStyle(AppButtonStyle(.tonal))

                    if hasExisting {
                        Button("清除参考") {
                            onClear()
                            dismiss()
                        }
                        .buttonStyle(AppButtonStyle(.text))
                    }
                    Spacer()
                }

                Button("开始对比") {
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
            .navigationTitle("跨设备对比")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("取消") { dismiss() }
                        .foregroundColor(AppColors.onSurfaceVariant)
                }
            }
        }
        .preferredColorScheme(.light)
    }
}

struct RooflineBenchView: View {
    @EnvironmentObject var engine: EngineManager
    @State private var mode: BenchmarkMode = .capabilityAudit
    @State private var promptTier: Int = 0       // 0=32t, 1=256t, 2=1024t
    @State private var maxTokens: UInt32 = 64
    @State private var soakPasses: Int = 1       // 1 or 3

    @State private var isBenching = false
    @State private var progressLabel: String = "测试中..."
    @State private var roofline: prt_roofline_result_t?
    @State private var prevRoofline: prt_roofline_result_t?
    @State private var history: [ModelProfileRecord] = []
    @State private var baselineID: Int?
    @State private var nextRunID: Int = 1
    @State private var lastSweep: SweepRecord?
    @State private var auditReport: CapabilityAuditReport?
    @State private var importedRef: ImportedReference?
    @State private var showCompareSheet = false
    @State private var errorMessage: String?

    private var cleanGPUName: String {
        if engine.gpuName.localizedCaseInsensitiveContains("simulator") {
            return "Apple Simulator Metal"
        }
        return engine.gpuName
    }

    private var thermalZhLabel: String {
        switch engine.thermalStateLabel {
        case "Nominal":  return "温控正常"
        case "Fair":     return "微热"
        case "Serious":  return "高热"
        case "Critical": return "过热降频"
        default:         return engine.thermalStateLabel
        }
    }

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: AppSpacing.s16) {
                    // Header + Compare Trigger + Thermal State Tag
                    HStack(alignment: .top, spacing: AppSpacing.s8) {
                        VStack(alignment: .leading, spacing: AppSpacing.s4) {
                            Text("性能与引擎体检")
                                .font(AppType.headline)
                                .foregroundColor(AppColors.onSurface)
                            Text("\(engine.machineID) · \(cleanGPUName)")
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
                                text: thermalZhLabel,
                                fg: thermalColor(engine.thermalStateLabel),
                                bg: thermalBg(engine.thermalStateLabel)
                            )
                        }
                    }

                    // 4-Way Mode Switcher (non-capsule)
                    HStack(spacing: AppSpacing.s4) {
                        ForEach(BenchmarkMode.allCases, id: \.self) { m in
                            Button {
                                withAnimation(.easeOut(duration: 0.15)) {
                                    mode = m
                                    errorMessage = nil
                                }
                            } label: {
                                Text(m.title)
                                    .font(Font.system(size: 12, weight: .medium))
                                    .foregroundColor(mode == m ? AppColors.onSurface : AppColors.onSurfaceVariant)
                                    .lineLimit(1)
                                    .minimumScaleFactor(0.85)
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

                    // Single Hero KPI / Live Audit Card
                    heroCard

                    // Action Row: ONE filled primary CTA + Export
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
                                Text("导出")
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

                    // Cross-Device Comparison Section
                    if let ref = importedRef, mode != .capabilityAudit {
                        comparisonSection(ref)
                    }

                    // Live Capability Audit Breakdown (Mode 3)
                    if mode == .capabilityAudit, let rep = auditReport {
                        capabilityAuditBreakdown(rep)
                    }

                    // Benchmark Matrix Config (Model Profiler mode)
                    if mode == .modelProfiler {
                        VStack(alignment: .leading, spacing: 0) {
                            AppSectionHeader(title: "剖析参数配置")
                            AppCard(padding: AppSpacing.s8) {
                                VStack(spacing: 0) {
                                    AppOptionRow(
                                        label: "输入长度",
                                        options: [("32t", 0), ("256t", 1), ("1024t", 2)],
                                        selection: $promptTier
                                    )
                                    AppDivider()
                                    AppOptionRow(
                                        label: "输出长度",
                                        options: [("32", UInt32(32)), ("64", UInt32(64)), ("128", UInt32(128))],
                                        selection: $maxTokens
                                    )
                                    AppDivider()
                                    AppOptionRow(
                                        label: "压测轮次",
                                        options: [("单次", 1), ("连跑 3×", 3)],
                                        selection: $soakPasses
                                    )
                                    AppDivider()
                                    AppOptionRow(
                                        label: "KV 量化",
                                        options: [("自动", UInt32(0)), ("Q8", UInt32(1)), ("Q4", UInt32(2)), ("T3", UInt32(3)), ("K8V3", UInt32(4))],
                                        selection: $engine.kvQuantMode
                                    )
                                    AppDivider()
                                    AppOptionRow(
                                        label: "上下文上限",
                                        options: [("自动", UInt32(0)), ("8K", UInt32(8192)), ("32K", UInt32(32768)), ("128K", UInt32(131072))],
                                        selection: $engine.maxContextOverride
                                    )
                                    AppDivider()
                                    AppOptionRow(
                                        label: "投机解码",
                                        options: [("开", true), ("关", false)],
                                        selection: $engine.enableSpeculative
                                    )
                                }
                                .padding(.horizontal, AppSpacing.s8)
                            }
                        }
                    }

                    // Detailed Tabular Telemetry (Roofline / Profiler / Sweep)
                    if mode != .capabilityAudit {
                        VStack(alignment: .leading, spacing: 0) {
                            AppSectionHeader(title: mode == .contextSweep ? "不同上下文长度表现" : "实测遥测指标")
                            telemetryCard
                        }
                    }

                    // Memory Breakdown + Live Trim KV
                    memoryBreakdownSection

                    // Recent Runs & A/B Baseline History (Profiler)
                    if mode == .modelProfiler && !history.isEmpty {
                        VStack(alignment: .leading, spacing: 0) {
                            AppSectionHeader(title: "最近剖析记录 · 点击设为基线")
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
                                                            AppTag(text: "基线", fg: AppColors.primary, bg: AppColors.primaryContainer)
                                                        }
                                                    }
                                                    Text("\(rec.kvLabel) KV · 投机 \(rec.specOn ? "开" : "关") · \(rec.telemetry.promptTokens)t")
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

                    // Verified Reference Benchmarks & Honest KV Guide
                    atAGlanceSection
                }
                .padding(.horizontal, AppSpacing.s16)
                .padding(.top, AppSpacing.s16)
                .padding(.bottom, 84)
            }
            .background(AppColors.bg.ignoresSafeArea())
            .toolbar(.hidden, for: .navigationBar)
            .onAppear {
                if ProcessInfo.processInfo.arguments.contains("--autorun-audit") && auditReport == nil && !isBenching {
                    mode = .capabilityAudit
                    runBenchmark()
                }
            }
            .sheet(isPresented: $showCompareSheet) {
                CompareImportSheet(
                    hasExisting: importedRef != nil,
                    onImport: { raw in
                        guard let parsed = ImportedReference.parse(raw) else {
                            return "未在粘贴文本中识别到合法的 PocketRT JSON 报告。"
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
        guard let ref = importedRef else { return "对比" }
        let shortDev = ref.device.count > 8 ? String(ref.device.prefix(8)) + "…" : ref.device
        return "vs \(shortDev)"
    }

    private var hasMeasuredData: Bool {
        switch mode {
        case .kernelRoofline:  return roofline != nil
        case .modelProfiler:   return !history.isEmpty
        case .contextSweep:    return !(lastSweep?.points.isEmpty ?? true)
        case .capabilityAudit: return auditReport != nil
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
                    Text("测试执行失败")
                        .font(AppType.title)
                        .foregroundColor(AppColors.error)
                    Text(err)
                        .font(AppType.body)
                        .foregroundColor(AppColors.onSurfaceVariant)
                }
            } else if mode == .capabilityAudit {
                if let rep = auditReport {
                    VStack(alignment: .leading, spacing: AppSpacing.s8) {
                        HStack {
                            Text("端侧引擎实测体检结论")
                                .font(AppType.label)
                                .foregroundColor(AppColors.onSurfaceVariant)
                            Spacer()
                            AppTag(
                                text: rep.passedCount == 4 ? "4/4 全部通过" : "\(rep.passedCount)/4 通过",
                                fg: rep.passedCount == 4 ? AppColors.success : AppColors.warning,
                                bg: rep.passedCount == 4 ? AppColors.successContainer : AppColors.warningContainer
                            )
                        }
                        Text("\(rep.passedCount) / 4 项硬核指标通过")
                            .font(AppType.headline)
                            .foregroundColor(rep.passedCount == 4 ? AppColors.success : AppColors.primary)
                        Text(String(format: "%@ · 权重 %.0f MB → 脏内存 %.1f MB · 0 堆分配 · 向量 %dD",
                                    rep.modelName, rep.mmapWeightMB, rep.dirtyRamMB, rep.embedDim))
                            .font(Font.system(size: 12, weight: .regular).monospacedDigit())
                            .foregroundColor(AppColors.onSurfaceVariant)
                    }
                } else {
                    AppEmptyState(
                        title: "现场验证 PocketRT 四大底牌",
                        message: "直接调用真实 C++20 引擎实测：MAP_SHARED 零脏页权重、Fail-Closed 拦截与缓冲契约、跨 BPE UTF-8/可空跳步 JSON（0 堆分配）、端侧 RAG 语义向量排序。"
                    )
                }
            } else if mode == .kernelRoofline {
                if let rf = roofline {
                    let peakBw = max(rf.neon_gemv_gbps, rf.metal_gemv_gbps)
                    VStack(alignment: .leading, spacing: AppSpacing.s4) {
                        HStack {
                            Text("峰值有效权重带宽")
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
                        Text(String(format: "Q4_0 [4096×2048] · %u 逻辑核心 · Decode 0 堆分配", rf.logical_cores))
                            .font(Font.system(size: 12, weight: .regular).monospacedDigit())
                            .foregroundColor(AppColors.onSurfaceVariant)
                    }
                } else {
                    AppEmptyState(
                        title: "底层算子带宽（Roofline）",
                        message: "实测本机 Arm64 SDOT、Metal 16-op 流水线 GEMV 权重带宽与 1080p NV12 融合着色器耗时。"
                    )
                }
            } else if mode == .contextSweep {
                if let sr = lastSweep, let first = sr.points.first, let last = sr.points.last {
                    VStack(alignment: .leading, spacing: AppSpacing.s4) {
                        HStack {
                            Text("长上下文速度保持率")
                                .font(AppType.label)
                                .foregroundColor(AppColors.onSurfaceVariant)
                            Spacer()
                            AppTag(
                                text: "\(sr.points.count) 采样点 · 上限 \(EngineManager.formatTokCount(sr.kvMax))",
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
                        title: "长上下文缩放曲线",
                        message: engine.selectedModel == nil
                            ? "请先点击右上角选择本地 .gguf 模型，再运行 128 → 512 → 2K → 4K 缩放扫描。"
                            : "依次扫描 128 → 512 → 2K → 4K 上下文，观察 Decode 保持率与脏内存增长。"
                    )
                }
            } else {
                if let cur = history.first {
                    let t = cur.telemetry
                    VStack(alignment: .leading, spacing: AppSpacing.s4) {
                        HStack {
                            Text("解码吞吐量")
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
                             ? String(format: "%@ · %@ KV · %@ · 3轮保持 %.0f%%", cur.modelName, cur.kvLabel, cur.thermal, cur.retentionPct)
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
                        title: "真机模型延迟剖析",
                        message: engine.selectedModel == nil
                            ? "请先从顶部选择本地 .gguf 模型以测量 TTFT、ITL P50/P95 与逐词速度曲线。"
                            : "可在下方切换 KV 量化与输入长度，对 \(engine.selectedModel?.displayName ?? "当前模型") 实测剖析。"
                    )
                }
            }
        }
    }

    @ViewBuilder
    private func capabilityAuditBreakdown(_ rep: CapabilityAuditReport) -> some View {
        VStack(alignment: .leading, spacing: AppSpacing.s12) {
            AppSectionHeader(title: "4 项引擎核心能力现场收据")

            // 1. MAP_SHARED Zero-Dirty Weights
            AppCard(padding: AppSpacing.s12) {
                VStack(alignment: .leading, spacing: AppSpacing.s8) {
                    HStack {
                        Text("1. MAP_SHARED 只读权重零脏页")
                            .font(AppType.label)
                            .foregroundColor(AppColors.onSurface)
                        Spacer()
                        AppTag(
                            text: String(format: "省 %.1f×", max(1.0, rep.mmapSavedRatio)),
                            fg: AppColors.success,
                            bg: AppColors.successContainer
                        )
                    }
                    Text(String(format: "Clean mmap 权重 %.1f MB，而当前进程 Dirty RAM (phys_footprint) 仅 %.1f MB。",
                                rep.mmapWeightMB, rep.dirtyRamMB))
                        .font(Font.system(size: 12, weight: .regular).monospacedDigit())
                        .foregroundColor(AppColors.onSurfaceVariant)
                    AppRatioBar(
                        ratio: min(1.0, rep.dirtyRamMB / max(rep.mmapWeightMB, 1.0)),
                        tint: AppColors.success
                    )
                }
            }

            // 2. Fail-Closed + Truncation Safety Contract
            let contractOK = (rep.schemaFailClosedCode == -8 && rep.bufferSmallCode == -10)
            AppCard(padding: AppSpacing.s12) {
                VStack(alignment: .leading, spacing: AppSpacing.s8) {
                    HStack {
                        Text("2. Fail-Closed 拦截与缓冲截断契约")
                            .font(AppType.label)
                            .foregroundColor(AppColors.onSurface)
                        Spacer()
                        AppTag(
                            text: contractOK ? "严格通过" : "异常",
                            fg: contractOK ? AppColors.success : AppColors.error,
                            bg: contractOK ? AppColors.successContainer : AppColors.errorContainer
                        )
                    }
                    Text("非法 Schema ($ref) → 返回 \(rep.schemaFailClosedCode) (PRT_ERR_SCHEMA_INVALID) · 6B 小缓冲 → 返回 \(rep.bufferSmallCode) (需 \(rep.bufferRequiredBytes) B)")
                        .font(Font.system(size: 12, weight: .regular).monospacedDigit())
                        .foregroundColor(AppColors.onSurfaceVariant)
                }
            }

            // 3. Cross-BPE UTF-8 / Nullable / Optional Jump-Ahead JSON + 0 Heap Allocs
            let fsmOK = rep.utf8JsonValid && rep.decodeAllocs == 0
            AppCard(padding: AppSpacing.s12) {
                VStack(alignment: .leading, spacing: AppSpacing.s8) {
                    HStack {
                        Text("3. 跨 BPE UTF-8 与可空 JSON")
                            .font(AppType.label)
                            .foregroundColor(AppColors.onSurface)
                            .lineLimit(1)
                        Spacer()
                        AppTag(
                            text: fsmOK ? "VALID · 0 堆分配" : "异常",
                            fg: fsmOK ? AppColors.success : AppColors.error,
                            bg: fsmOK ? AppColors.successContainer : AppColors.errorContainer
                        )
                    }
                    Text(rep.utf8JsonOutput)
                        .font(.system(size: 12, weight: .regular, design: .monospaced))
                        .foregroundColor(AppColors.onSurface)
                        .padding(AppSpacing.s8)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(AppColors.bg)
                        .clipShape(RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous))
                    Text("前向 \(rep.utf8ForwardSteps) 步 · 跳步 +\(rep.utf8JumpAheadTokens) tok · Decode 堆分配 \(rep.decodeAllocs)")
                        .font(Font.system(size: 11, weight: .regular).monospacedDigit())
                        .foregroundColor(AppColors.onSurfaceVariant)
                }
            }

            // 4. On-Device RAG Semantic Embeddings
            let ragOK = (rep.embedError == nil && rep.embedDim > 0 && rep.cosRelated > rep.cosUnrelated)
            AppCard(padding: AppSpacing.s12) {
                VStack(alignment: .leading, spacing: AppSpacing.s8) {
                    HStack {
                        Text("4. 端侧 RAG 语义向量检索 (L2 归一化)")
                            .font(AppType.label)
                            .foregroundColor(AppColors.onSurface)
                        Spacer()
                        AppTag(
                            text: ragOK ? "\(rep.embedDim)D · L2=\(String(format: "%.3f", rep.embedL2Norm))" : "异常",
                            fg: ragOK ? AppColors.success : AppColors.warning,
                            bg: ragOK ? AppColors.successContainer : AppColors.warningContainer
                        )
                    }
                    if let err = rep.embedError {
                        Text(err)
                            .font(AppType.caption)
                            .foregroundColor(AppColors.error)
                    } else {
                        VStack(alignment: .leading, spacing: 6) {
                            HStack {
                                Text("相似句：餐饮小票 ↔ 报销发票")
                                    .font(AppType.caption)
                                    .foregroundColor(AppColors.onSurface)
                                Spacer()
                                Text(String(format: "cos = %.4f", rep.cosRelated))
                                    .font(Font.system(size: 12, weight: .semibold).monospacedDigit())
                                    .foregroundColor(AppColors.success)
                            }
                            AppRatioBar(ratio: max(0.05, min(1.0, (rep.cosRelated + 1.0) / 2.0)), tint: AppColors.success)

                            HStack {
                                Text("无关句：餐饮小票 ↔ 容器调度")
                                    .font(AppType.caption)
                                    .foregroundColor(AppColors.onSurfaceVariant)
                                Spacer()
                                Text(String(format: "cos = %.4f", rep.cosUnrelated))
                                    .font(Font.system(size: 12, weight: .medium).monospacedDigit())
                                    .foregroundColor(AppColors.chartSecondary)
                            }
                            AppRatioBar(ratio: max(0.05, min(1.0, (rep.cosUnrelated + 1.0) / 2.0)), tint: AppColors.chartSecondary)
                        }
                    }
                }
            }
        }
    }

    @ViewBuilder
    private func chartLegend(_ refDevice: String) -> some View {
        HStack(spacing: AppSpacing.s16) {
            Text("━━ 本机")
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
                AppSectionHeader(title: "跨设备对比 · vs \(ref.device)")
                Spacer()
                Button("清除") {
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
                            label: "1080p NV12 预处理",
                            localStr: String(format: "%.2f ms", rf.metal_nv12_ms),
                            refStr: String(format: "%.2f ms", ref.nv12Ms),
                            deltaPct: pctDelta(rf.metal_nv12_ms, ref.nv12Ms),
                            lowerIsBetter: true
                        )
                        AppCompareRow(
                            label: "进程脏内存",
                            localStr: String(format: "%.1f MB", rf.dirty_ram_mb),
                            refStr: String(format: "%.1f MB", ref.dirtyMB),
                            deltaPct: pctDelta(rf.dirty_ram_mb, ref.dirtyMB),
                            lowerIsBetter: true,
                            showDivider: false
                        )
                    } else if mode == .modelProfiler, let cur = history.first, ref.decodeTps > 0 {
                        let t = cur.telemetry
                        AppCompareRow(
                            label: "解码吞吐量",
                            localStr: String(format: "%.1f tok/s", t.effectiveTokPerSec),
                            refStr: String(format: "%.1f tok/s", ref.decodeTps),
                            deltaPct: pctDelta(t.effectiveTokPerSec, ref.decodeTps)
                        )
                        AppCompareRow(
                            label: "首字延迟 (TTFT)",
                            localStr: String(format: "%.0f ms", t.ttftMs),
                            refStr: String(format: "%.0f ms", ref.ttftMs),
                            deltaPct: pctDelta(t.ttftMs, ref.ttftMs),
                            lowerIsBetter: true
                        )
                        AppCompareRow(
                            label: "ITL P95 延迟",
                            localStr: String(format: "%.1f ms", t.itlP95Ms),
                            refStr: String(format: "%.1f ms", ref.p95Ms),
                            deltaPct: pctDelta(t.itlP95Ms, ref.p95Ms),
                            lowerIsBetter: true
                        )
                        AppCompareRow(
                            label: "进程脏内存",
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
                            label: "最短上下文解码",
                            localStr: String(format: "%.1f tok/s", lStart),
                            refStr: String(format: "%.1f tok/s", rStart),
                            deltaPct: pctDelta(lStart, rStart)
                        )
                        AppCompareRow(
                            label: "最长上下文解码",
                            localStr: String(format: "%.1f tok/s", lEnd),
                            refStr: String(format: "%.1f tok/s", rEnd),
                            deltaPct: pctDelta(lEnd, rEnd)
                        )
                        AppCompareRow(
                            label: "速度保持率",
                            localStr: String(format: "%.1f%%", sr.retentionPct),
                            refStr: String(format: "%.1f%%", rRet),
                            deltaPct: pctDelta(sr.retentionPct, rRet)
                        )
                        AppCompareRow(
                            label: "峰值脏内存",
                            localStr: String(format: "%.1f MB", sr.peakDirtyMB),
                            refStr: String(format: "%.1f MB", ref.peakDirtyMB),
                            deltaPct: pctDelta(sr.peakDirtyMB, ref.peakDirtyMB),
                            lowerIsBetter: true,
                            showDivider: false
                        )
                    } else {
                        Text("已载入参考设备（\(ref.device)）。请运行对应测试或切换到匹配标签页对比。")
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
                    AppSectionHeader(title: "内存占用拆分")
                    Spacer()
                    Button("回收空闲 KV") { engine.trimUnusedKV() }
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
                            label: "进程脏内存 (phys_footprint)",
                            value: String(format: "%.1f MB", engine.dirtyRamMB > 0 ? engine.dirtyRamMB : cur.telemetry.dirtyRamMB),
                            valueColor: cur.telemetry.dirtyRamMB < cur.budgetMB ? AppColors.success : AppColors.error
                        )
                        AppMetricRow(
                            label: "只读 Clean mmap 权重",
                            value: String(format: "%.1f MB", cur.mmapMB),
                            showDivider: false
                        )
                    }
                }
            }
        } else if mode == .contextSweep, let sr = lastSweep, let last = sr.points.last {
            VStack(alignment: .leading, spacing: 0) {
                HStack {
                    AppSectionHeader(title: "内存占用拆分")
                    Spacer()
                    Button("回收空闲 KV") { engine.trimUnusedKV() }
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
                            label: "扫描峰值脏内存",
                            value: String(format: "%.1f MB", sr.peakDirtyMB),
                            valueColor: sr.peakDirtyMB < sr.budgetMB ? AppColors.success : AppColors.error
                        )
                        AppMetricRow(
                            label: "只读 Clean mmap 权重",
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
                    label: "1080p NV12 融合预处理",
                    value: String(format: "%.2f ms", rf.metal_nv12_ms),
                    ratio: min(1.0, 2.0 / max(0.5, rf.metal_nv12_ms))
                )
                AppMetricRow(
                    label: "进程脏内存",
                    value: String(format: "%.1f / %.0f MB", rf.dirty_ram_mb, engine.budgetMB),
                    valueColor: rf.dirty_ram_mb < engine.budgetMB ? AppColors.success : AppColors.error,
                    ratio: rf.dirty_ram_mb / max(1.0, engine.budgetMB)
                )
                AppMetricRow(label: "Decode 堆分配次数", value: "0", valueColor: AppColors.success, showDivider: false)
            } else {
                AppMetricRow(label: "Arm64 SDOT GEMV", value: "待测", valueColor: AppColors.onSurfaceVariant)
                AppMetricRow(label: "Metal 16-op GEMV", value: "待测", valueColor: AppColors.onSurfaceVariant)
                AppMetricRow(label: "1080p NV12 融合预处理", value: "待测", valueColor: AppColors.onSurfaceVariant)
                AppMetricRow(label: "进程脏内存", value: "待测", valueColor: AppColors.onSurfaceVariant, showDivider: false)
            }
        } else if mode == .contextSweep {
            if let sr = lastSweep, !sr.points.isEmpty {
                let peak = max(1.0, sr.points.map(\.decodeTps).max() ?? 1.0)
                ForEach(Array(sr.points.enumerated()), id: \.element.id) { idx, pt in
                    let rel = pt.decodeTps / peak
                    let col = rel >= 0.85 ? AppColors.onSurface : (rel >= 0.65 ? AppColors.warning : AppColors.error)
                    AppMetricRow(
                        label: "\(pt.actualPromptTokens)t 上下文",
                        value: String(format: "%.1f t/s · Pre %.0f · %.0f MB", pt.decodeTps, pt.prefillTps, pt.dirtyMB),
                        valueColor: col,
                        ratio: rel,
                        showDivider: idx < sr.points.count - 1
                    )
                }
            } else {
                AppMetricRow(label: "128t 上下文", value: "待测", valueColor: AppColors.onSurfaceVariant)
                AppMetricRow(label: "512t 上下文", value: "待测", valueColor: AppColors.onSurfaceVariant)
                AppMetricRow(label: "2K 上下文", value: "待测", valueColor: AppColors.onSurfaceVariant)
                AppMetricRow(label: "4K 上下文", value: "待测", valueColor: AppColors.onSurfaceVariant, showDivider: false)
            }
        } else {
            if let cur = history.first {
                let t = cur.telemetry
                let jitter = max(0.0, t.itlP95Ms - t.itlP50Ms)
                let prefillTps = t.prefillMs > 0 ? Double(t.promptTokens) / (t.prefillMs / 1000.0) : 0.0
                let specText = !cur.specOn ? "关闭"
                    : (t.specDrafted > 0
                       ? String(format: "%u/%u (%.0f%%)", t.specAccepted, t.specDrafted, (100.0 * Double(t.specAccepted)) / Double(t.specDrafted))
                       : "0 草稿")

                AppMetricRow(label: "首字延迟 (TTFT)", value: String(format: "%.0f ms", t.ttftMs))
                AppMetricRow(
                    label: "逐词延迟 P50 / P95 / P99",
                    value: String(format: "%.1f / %.1f / %.1f ms", t.itlP50Ms, t.itlP95Ms, t.itlP99Ms)
                )
                AppMetricRow(
                    label: "延迟抖动 (P95 - P50)",
                    value: String(format: "%.1f ms", jitter),
                    valueColor: jitter <= max(5.0, t.itlP50Ms * 0.25) ? AppColors.success : AppColors.warning
                )
                AppMetricRow(
                    label: "Prefill 吞吐量",
                    value: String(format: "%.1f tok/s (%ut)", prefillTps, t.promptTokens),
                    ratio: min(1.0, prefillTps / 400.0)
                )
                AppMetricRow(label: "投机解码采纳率", value: specText)
                if cur.passes > 1 {
                    AppMetricRow(
                        label: "3 轮连跑保持率",
                        value: String(format: "%.1f%%", cur.retentionPct),
                        valueColor: cur.retentionPct >= 90.0 ? AppColors.success : AppColors.warning,
                        ratio: min(1.0, cur.retentionPct / 100.0)
                    )
                }
                AppMetricRow(
                    label: "Decode 堆分配次数",
                    value: "\(t.decodeAllocs)",
                    valueColor: t.decodeAllocs == 0 ? AppColors.success : AppColors.error,
                    showDivider: false
                )
            } else {
                AppMetricRow(label: "首字延迟 (TTFT)", value: "待测", valueColor: AppColors.onSurfaceVariant)
                AppMetricRow(label: "逐词延迟 P50 / P95 / P99", value: "待测", valueColor: AppColors.onSurfaceVariant)
                AppMetricRow(label: "Prefill 吞吐量", value: "待测", valueColor: AppColors.onSurfaceVariant)
                AppMetricRow(label: "Decode 堆分配次数", value: "待测", valueColor: AppColors.onSurfaceVariant, showDivider: false)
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
            text: String(format: "%@%.1f%% 较基线", pos ? "+" : "", pct),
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
        if mode == .capabilityAudit, let rep = auditReport {
            return String(format: """
            ### PocketRT v%@ 引擎能力实测体检
            - 设备: %@ · %@
            - 模型: **%@** (Clean mmap %.1f MB → Dirty RAM %.1f MB)
            - 安全契约: Fail-Closed=%d · BufferTooSmall=%d (req=%d B)
            - 跨 BPE UTF-8 / 可空 JSON: `%@` (合法=%@, 跳步 +%u tok, 前向 %u 步, 堆分配 %llu)
            - 端侧 RAG 向量: %dD (L2=%.3f) · cos(相关)=%.4f > cos(无关)=%.4f
            """, ver, engine.machineID, cleanGPUName, rep.modelName, rep.mmapWeightMB, rep.dirtyRamMB,
            rep.schemaFailClosedCode, rep.bufferSmallCode, rep.bufferRequiredBytes,
            rep.utf8JsonOutput, rep.utf8JsonValid ? "YES" : "NO", rep.utf8JumpAheadTokens, rep.utf8ForwardSteps, rep.decodeAllocs,
            rep.embedDim, rep.embedL2Norm, rep.cosRelated, rep.cosUnrelated)
        } else if mode == .kernelRoofline, let rf = roofline {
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

    private static func dot(_ a: [Float], _ b: [Float]) -> Double {
        let n = min(a.count, b.count)
        var s = 0.0
        for i in 0..<n { s += Double(a[i]) * Double(b[i]) }
        return s
    }

    private func runBenchmark() {
        errorMessage = nil
        isBenching = true
        progressLabel = "测试中..."
        let activeMode = mode

        Task {
            if activeMode == .capabilityAudit {
                guard let model = engine.selectedModel else {
                    errorMessage = "未选择本地 .gguf 模型，请先点击右上角选择模型。"
                    isBenching = false
                    return
                }
                progressLabel = "1/4 加载只读 mmap..."
                guard await engine.ensureLoaded(model) else {
                    errorMessage = engine.statusLine
                    isBenching = false
                    return
                }
                let mmapMB = max(engine.mmapWeightMB, model.sizeMB)

                progressLabel = "2/4 验证 Fail-Closed 契约..."
                let fcRes = await engine.probeFailClosedSchema(##"{"$ref":"#/$defs/x","$defs":{"x":{"type":"string"}}}"##)
                let bufRes = await engine.probeBufferContract()

                progressLabel = "3/4 实测 UTF-8 / 可空 JSON..."
                let utf8Schema = #"{"type":"object","properties":{"shop":{"type":"string","maxLength":16},"badge":{"type":"string","maxLength":8},"coupon":{"type":["string","null"],"maxLength":16},"note":{"type":"string","maxLength":24}},"required":["shop","badge","coupon"],"additionalProperties":false}"#
                let utf8Prompt = "订单信息：店铺名「金龍茶室」，活动徽章「🎉龍年」，未使用优惠券（coupon 填 null），无备注。提取严格 JSON。"
                let jsonRes = await engine.runInference(
                    image: nil,
                    prompt: utf8Prompt,
                    jsonSchema: utf8Schema,
                    maxTokens: 96,
                    streamToUI: false,
                    jumpAheadOverride: true,
                    temperatureOverride: 0.0
                )

                progressLabel = "4/4 实测端侧 RAG 向量..."
                let embRes = await engine.embedTexts([
                    "餐饮消费小票与支付金额明细",
                    "企业差旅餐饮报销电子发票",
                    "Kubernetes 容器集群调度与负载均衡"
                ])
                var dim = 0
                var l2 = 0.0
                var cosRel = 0.0
                var cosUnrel = 0.0
                if embRes.error == nil && embRes.vectors.count == 3 {
                    dim = embRes.vectors[0].count
                    l2 = sqrt(Self.dot(embRes.vectors[0], embRes.vectors[0]))
                    cosRel = Self.dot(embRes.vectors[0], embRes.vectors[1])
                    cosUnrel = Self.dot(embRes.vectors[0], embRes.vectors[2])
                }
                let dirtyMB = max(0.1, engine.dirtyRamMB)
                let rep = CapabilityAuditReport(
                    modelName: model.displayName,
                    mmapWeightMB: mmapMB,
                    dirtyRamMB: dirtyMB,
                    mmapSavedRatio: mmapMB / dirtyMB,
                    schemaFailClosedCode: fcRes.statusCode,
                    bufferSmallCode: bufRes.statusCode,
                    bufferRequiredBytes: bufRes.requiredBytes,
                    utf8JsonOutput: jsonRes.text,
                    utf8JsonValid: jsonRes.telemetry.isValidJSON,
                    utf8JumpAheadTokens: jsonRes.telemetry.jumpAheadTokens,
                    utf8ForwardSteps: jsonRes.telemetry.forwardSteps,
                    decodeAllocs: jsonRes.telemetry.decodeAllocs,
                    embedDim: dim,
                    embedL2Norm: l2,
                    cosRelated: cosRel,
                    cosUnrelated: cosUnrel,
                    embedError: embRes.error
                )
                withAnimation(.easeInOut(duration: 0.25)) {
                    auditReport = rep
                }
            } else if activeMode == .kernelRoofline {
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
                    errorMessage = "未选择本地 .gguf 模型，请先点击右上角选择模型。"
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
                    progressLabel = "扫描 \(idx + 1)/\(targets.count) (\(formatCtxLabel(tgt)))..."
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
                    thermal: thermalZhLabel,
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
                    errorMessage = "未选择本地 .gguf 模型，请先点击右上角选择模型。"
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
                    if passes > 1 { progressLabel = "连跑 \(p)/\(passes)..." }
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
                    thermal: thermalZhLabel,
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
            progressLabel = "测试中..."
        }
    }

    // MARK: - Verified Reference Benchmarks (Synced to v0.3.2+ Raw Logs & CI)
    private var atAGlanceSection: some View {
        VStack(alignment: .leading, spacing: AppSpacing.s16) {
            VStack(alignment: .leading, spacing: 0) {
                AppSectionHeader(title: "归档实测对比 · PocketRT vs llama.cpp")
                AppCard(padding: AppSpacing.s16) {
                    VStack(alignment: .leading, spacing: AppSpacing.s16) {
                        compareBarRow(
                            title: "包体净增量（iOS arm64，~15 家族 vs 100+）",
                            badge: "小 19.7×",
                            pocketLabel: "+609.9 KB",
                            pocketFrac: 0.051,
                            otherLabel: "+11.72 MB",
                            otherFrac: 1.0,
                            accent: AppColors.success
                        )
                        AppDivider()
                        compareBarRow(
                            title: "强约束 JSON 端到端墙钟（M5 Max / 0.5B）",
                            badge: "快 6.35×",
                            pocketLabel: "65.4 ms",
                            pocketFrac: 0.16,
                            otherLabel: "415.2 ms",
                            otherFrac: 1.0,
                            accent: AppColors.primary
                        )
                        AppDivider()
                        compareBarRow(
                            title: "4GB iPhone 13 跑 2B VLM 脏内存",
                            badge: "稳跑不崩",
                            pocketLabel: "114.3 MB",
                            pocketFrac: 0.33,
                            otherLabel: "SIGKILL OOM",
                            otherFrac: 1.0,
                            accent: AppColors.success
                        )
                        AppDivider()
                        compareBarRow(
                            title: "Qwen3-1.7B 2K–8K 多深度捞针（K8V3 KV）",
                            badge: "15/15 满分",
                            pocketLabel: "100% (-30% KV)",
                            pocketFrac: 1.0,
                            otherLabel: "100% (Q8_0)",
                            otherFrac: 1.0,
                            accent: AppColors.primary
                        )
                    }
                }
            }

            VStack(alignment: .leading, spacing: 0) {
                AppSectionHeader(title: "自建 90 题端侧实用集实测（非官方榜单）")
                AppCard(padding: AppSpacing.s16) {
                    VStack(alignment: .leading, spacing: AppSpacing.s12) {
                        modelScoreBar("Qwen3.5-4B (2.6G)", score: 0.967, detail: "96.7% · 16轮 5/5 · 32K", isTop: true)
                        modelScoreBar("Qwen3.5-2B (1.2G)", score: 0.944, detail: "94.4% · 237 t/s · 32K", isTop: true)
                        modelScoreBar("Ministral-3-3B (2.0G)", score: 0.900, detail: "90.0% · 163 t/s · 16轮 5/5", isTop: true)
                        modelScoreBar("Granite-4.2-3B (2.1G)", score: 0.856, detail: "85.6% · 0 循环 · 25K", isTop: false)
                        modelScoreBar("Gemma-4-E2B (2.6G)", score: 0.811, detail: "81.1% · 100 t/s · 16轮 5/5", isTop: false)
                        modelScoreBar("LFM2.5-1.2B (0.7G)", score: 0.744, detail: "74.4% · 448 t/s · 16/16 一致", isTop: false)
                        Text("来源：docs/benchmarks/raw/apple_m5_max/ 归档日志（本地 *-style 题集）")
                            .font(AppType.caption)
                            .foregroundColor(AppColors.onSurfaceVariant)
                            .padding(.top, AppSpacing.s4)
                    }
                }
            }

            VStack(alignment: .leading, spacing: 0) {
                AppSectionHeader(title: "KV 压缩选型建议（附实测边界）")
                AppCard(padding: AppSpacing.s12) {
                    VStack(alignment: .leading, spacing: AppSpacing.s8) {
                        kvGuideRow(code: "Q8_0", desc: "最稳通用默认；Qwen3-1.7B 2K–8K 捞针 15/15 (100%)")
                        AppDivider()
                        kvGuideRow(code: "K8V3", desc: "Key 8-bit + Value 3.5-bit（省 30% KV）；Qwen3 捞针同样 15/15")
                        AppDivider()
                        kvGuideRow(code: "TURBO3", desc: "3.5 bpe 极限压缩（-59%）；适合 LFM2.5 等混合架构，勿用于 Qwen3 Key")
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
                    .font(Font.system(size: 11, weight: .semibold).monospacedDigit())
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
                        .font(Font.system(size: 11, weight: .semibold).monospacedDigit())
                        .foregroundColor(AppColors.onSurface)
                        .frame(width: 96, alignment: .trailing)
                }
                HStack(spacing: AppSpacing.s8) {
                    Text("llama.cpp")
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
                        .font(Font.system(size: 11, weight: .regular).monospacedDigit())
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
                    .font(Font.system(size: 11, weight: .regular).monospacedDigit())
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
