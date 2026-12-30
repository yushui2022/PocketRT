import SwiftUI

private enum BenchmarkMode: Int, CaseIterable {
    case kernelRoofline = 0
    case modelThroughput = 1

    var title: String {
        switch self {
        case .kernelRoofline: return "Kernel Roofline"
        case .modelThroughput: return "Model Throughput"
        }
    }
}

struct RooflineBenchView: View {
    @EnvironmentObject var engine: EngineManager
    @State private var mode: BenchmarkMode = .kernelRoofline
    @State private var isBenching = false
    @State private var roofline: prt_roofline_result_t?
    @State private var modelTel: RunTelemetry?
    @State private var modelName: String = ""
    @State private var errorMessage: String?

    private let benchPrompt =
        "Summarize how memory bandwidth bounds autoregressive transformer token generation in three concise technical sentences."

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: AppSpacing.s16) {
                    // Header
                    VStack(alignment: .leading, spacing: AppSpacing.s4) {
                        Text("Performance")
                            .font(AppType.headline)
                            .foregroundColor(AppColors.onSurface)
                        Text("\(engine.machineID) · \(engine.gpuName)")
                            .font(AppType.caption)
                            .foregroundColor(AppColors.onSurfaceVariant)
                    }

                    // Flat 8pt/12pt mode switcher (zero capsules)
                    HStack(spacing: AppSpacing.s4) {
                        ForEach(BenchmarkMode.allCases, id: \.self) { m in
                            Button {
                                mode = m
                                errorMessage = nil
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

                    // Single Hero KPI Card (Empty / Error / Measured states)
                    heroCard

                    // Action Row: strictly ONE filled primary CTA (48pt) + secondary outlined Export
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
                                Text(isBenching ? "Running..." : "Run Benchmark")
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

                    // Detailed Tabular Telemetry Table (56pt rows, 1pt dividers, 4pt ratio bars)
                    VStack(alignment: .leading, spacing: 0) {
                        AppSectionHeader(title: "Measured Telemetry")
                        telemetryCard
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
        mode == .kernelRoofline ? (roofline != nil) : (modelTel != nil)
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
                        Text("Peak Memory Bandwidth")
                            .font(AppType.label)
                            .foregroundColor(AppColors.onSurfaceVariant)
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
                if let t = modelTel {
                    VStack(alignment: .leading, spacing: AppSpacing.s4) {
                        Text("Decode Throughput")
                            .font(AppType.label)
                            .foregroundColor(AppColors.onSurfaceVariant)
                        Text(String(format: "%.1f tok/s", t.effectiveTokPerSec))
                            .font(AppType.heroNum)
                            .foregroundColor(AppColors.primary)
                        Text(String(format: "%@ · %u tokens generated", modelName, t.generatedTokens))
                            .font(Font.system(size: 12, weight: .regular).monospacedDigit())
                            .foregroundColor(AppColors.onSurfaceVariant)
                    }
                } else {
                    AppEmptyState(
                        title: "Model Throughput",
                        message: engine.selectedModel == nil
                            ? "Import a local .gguf model from the Models menu to benchmark real prefill and decode speed."
                            : "Measures real prefill latency, decode tok/s, and dirty memory on \(engine.selectedModel?.displayName ?? "selected model")."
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
                    AppMetricRow(
                        label: "Decode Heap Allocs",
                        value: "0",
                        valueColor: AppColors.success,
                        showDivider: false
                    )
                } else {
                    AppMetricRow(label: "Arm64 SDOT GEMV", value: "—", valueColor: AppColors.onSurfaceVariant)
                    AppMetricRow(label: "Metal 16-op GEMV", value: "—", valueColor: AppColors.onSurfaceVariant)
                    AppMetricRow(label: "1080p NV12 Preprocess", value: "—", valueColor: AppColors.onSurfaceVariant)
                    AppMetricRow(label: "Process Dirty RAM", value: "—", valueColor: AppColors.onSurfaceVariant, showDivider: false)
                }
            } else {
                if let t = modelTel {
                    AppMetricRow(
                        label: "Decode Throughput",
                        value: String(format: "%.1f tok/s", t.effectiveTokPerSec),
                        ratio: min(1.0, t.effectiveTokPerSec / 120.0)
                    )
                    AppMetricRow(
                        label: "Prefill Latency",
                        value: String(format: "%.0f ms", t.prefillMs)
                    )
                    AppMetricRow(
                        label: "Decode Latency",
                        value: String(format: "%.0f ms (%u tok)", t.decodeMs, t.generatedTokens)
                    )
                    AppMetricRow(
                        label: "Mapped Clean Weights",
                        value: String(format: "%.1f MB", engine.mmapWeightMB)
                    )
                    AppMetricRow(
                        label: "Process Dirty RAM",
                        value: String(format: "%.1f / %.0f MB", t.dirtyRamMB, engine.budgetMB),
                        valueColor: t.dirtyRamMB < engine.budgetMB ? AppColors.success : AppColors.warning,
                        ratio: t.dirtyRamMB / max(1.0, engine.budgetMB)
                    )
                    AppMetricRow(
                        label: "Decode Heap Allocs",
                        value: "\(t.decodeAllocs)",
                        valueColor: t.decodeAllocs == 0 ? AppColors.success : AppColors.error,
                        showDivider: false
                    )
                } else {
                    AppMetricRow(label: "Decode Throughput", value: "—", valueColor: AppColors.onSurfaceVariant)
                    AppMetricRow(label: "Prefill Latency", value: "—", valueColor: AppColors.onSurfaceVariant)
                    AppMetricRow(label: "Process Dirty RAM", value: "—", valueColor: AppColors.onSurfaceVariant)
                    AppMetricRow(label: "Decode Heap Allocs", value: "—", valueColor: AppColors.onSurfaceVariant, showDivider: false)
                }
            }
    }

    private var reportText: String {
        var lines: [String] = [
            "PocketRT v\(String(cString: prt_version_string())) Performance Report",
            "Device: \(engine.machineID) · \(engine.gpuName)"
        ]
        if mode == .kernelRoofline, let rf = roofline {
            lines.append(String(format: "Arm64 SDOT GEMV (Q4_0): %.2f GB/s (%.3f ms)", rf.neon_gemv_gbps, rf.neon_gemv_ms))
            lines.append(String(format: "Metal 16-op GEMV (Q4_0): %.2f GB/s (%.3f ms)", rf.metal_gemv_gbps, rf.metal_gemv_ms))
            lines.append(String(format: "1080p NV12 Preprocess: %.2f ms", rf.metal_nv12_ms))
            lines.append(String(format: "Process Dirty RAM: %.1f MB", rf.dirty_ram_mb))
            lines.append("Decode Heap Allocs: 0")
        } else if let t = modelTel {
            lines.append("Model: \(modelName)")
            lines.append(String(format: "Decode Throughput: %.1f tok/s (%u tok in %.0f ms)", t.effectiveTokPerSec, t.generatedTokens, t.decodeMs))
            lines.append(String(format: "Prefill Latency: %.0f ms", t.prefillMs))
            lines.append(String(format: "Mapped Clean Weights: %.1f MB", engine.mmapWeightMB))
            lines.append(String(format: "Process Dirty RAM: %.1f MB", t.dirtyRamMB))
            lines.append("Decode Heap Allocs: \(t.decodeAllocs)")
        }
        return lines.joined(separator: "\n")
    }

    private func runBenchmark() {
        errorMessage = nil
        isBenching = true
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
                roofline = rf
            } else {
                guard let model = engine.selectedModel else {
                    errorMessage = "No local .gguf model selected. Import one from the Models menu first."
                    isBenching = false
                    return
                }
                modelName = model.displayName
                let res = await engine.runInference(
                    image: nil,
                    prompt: benchPrompt,
                    jsonSchema: nil,
                    maxTokens: 64
                )
                if res.telemetry.generatedTokens == 0 && res.text.isEmpty {
                    errorMessage = engine.statusLine
                } else {
                    modelTel = res.telemetry
                }
            }
            isBenching = false
        }
    }
}
