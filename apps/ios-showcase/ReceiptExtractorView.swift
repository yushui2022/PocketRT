import SwiftUI
import PhotosUI

struct ReceiptExtractorView: View {
    @EnvironmentObject var engine: EngineManager
    @State private var selectedItem: PhotosPickerItem?
    @State private var activeImage: UIImage?
    @State private var instructionText: String = ""
    @State private var schemaText: String =
        "{\"type\":\"object\",\"properties\":{\"title\":{\"type\":\"string\",\"maxLength\":64},\"summary\":{\"type\":\"string\",\"maxLength\":128},\"value\":{\"type\":\"number\"}}}"
    @State private var jsonResult: String = ""
    @State private var telemetry = RunTelemetry()

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: AppSpacing.s16) {
                    VStack(alignment: .leading, spacing: AppSpacing.s4) {
                        Text("Structured Extraction")
                            .font(AppType.headline)
                            .foregroundColor(AppColors.onSurface)
                        Text("Schema-constrained JSON output via Jump-Ahead FSM.")
                            .font(AppType.caption)
                            .foregroundColor(AppColors.onSurfaceVariant)
                    }

                    // Input card: optional photo + instruction + editable JSON Schema
                    AppCard {
                        VStack(alignment: .leading, spacing: AppSpacing.s12) {
                            HStack(spacing: AppSpacing.s12) {
                                if let img = activeImage {
                                    Image(uiImage: img)
                                        .resizable()
                                        .scaledToFill()
                                        .frame(width: 56, height: 56)
                                        .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
                                }

                                VStack(alignment: .leading, spacing: AppSpacing.s4) {
                                    Text(activeImage == nil ? "No image attached" : "Image attached")
                                        .font(AppType.label)
                                        .foregroundColor(AppColors.onSurface)
                                    Text("Optional for multimodal models")
                                        .font(AppType.caption)
                                        .foregroundColor(AppColors.onSurfaceVariant)
                                }

                                Spacer()

                                if activeImage != nil {
                                    Button("Clear") { activeImage = nil }
                                        .buttonStyle(AppButtonStyle(.text))
                                }

                                PhotosPicker(selection: $selectedItem, matching: .images) {
                                    Text("Select Image")
                                        .font(AppType.label)
                                        .foregroundColor(AppColors.onSurface)
                                        .padding(.horizontal, AppSpacing.s12)
                                        .frame(minHeight: 40)
                                        .background(AppColors.bg)
                                        .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
                                        .overlay(
                                            RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous)
                                                .stroke(AppColors.outlineStrong, lineWidth: 1)
                                        )
                                }
                            }

                            AppDivider()

                            TextField("Instruction or source text...", text: $instructionText, axis: .vertical)
                                .font(AppType.body)
                                .foregroundColor(AppColors.onSurface)
                                .lineLimit(2...4)
                                .padding(AppSpacing.s12)
                                .background(AppColors.bg)
                                .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
                                .overlay(
                                    RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous)
                                        .stroke(AppColors.outlineStrong, lineWidth: 1)
                                )

                            VStack(alignment: .leading, spacing: AppSpacing.s4) {
                                Text("JSON Schema")
                                    .font(AppType.caption)
                                    .foregroundColor(AppColors.onSurfaceVariant)
                                TextField("JSON Schema", text: $schemaText, axis: .vertical)
                                    .font(.system(size: 12, weight: .regular, design: .monospaced))
                                    .foregroundColor(AppColors.onSurface)
                                    .lineLimit(3...6)
                                    .padding(AppSpacing.s12)
                                    .background(AppColors.bg)
                                    .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
                                    .overlay(
                                        RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous)
                                            .stroke(AppColors.outline, lineWidth: 1)
                                    )
                            }
                        }
                    }

                    // Runtime options card
                    AppCard {
                        VStack(spacing: AppSpacing.s12) {
                            Toggle("CoreML ANE Vision", isOn: $engine.useANE)
                                .font(AppType.body)
                                .foregroundColor(AppColors.onSurface)
                                .tint(AppColors.primary)
                            AppDivider()
                            Toggle("Jump-Ahead FSM", isOn: $engine.useJumpAhead)
                                .font(AppType.body)
                                .foregroundColor(AppColors.onSurface)
                                .tint(AppColors.primary)
                            AppDivider()
                            Toggle("Skip <think> Tags", isOn: $engine.skipThinking)
                                .font(AppType.body)
                                .foregroundColor(AppColors.onSurface)
                                .tint(AppColors.primary)
                            AppDivider()
                            Picker("KV Quant", selection: $engine.kvQuantMode) {
                                Text("KV Auto").tag(UInt32(0))
                                Text("Q8_0").tag(UInt32(1))
                                Text("Q4_0").tag(UInt32(2))
                            }
                            .pickerStyle(.segmented)
                        }
                    }

                    // Single primary FILLED action
                    HStack(spacing: AppSpacing.s8) {
                        Button {
                            let prompt = instructionText.trimmingCharacters(in: .whitespacesAndNewlines)
                            let effective = prompt.isEmpty ? "Extract the requested fields as JSON." : prompt
                            Task {
                                let res = await engine.runInference(
                                    image: activeImage,
                                    prompt: effective,
                                    jsonSchema: schemaText,
                                    maxTokens: 128
                                )
                                jsonResult = res.text
                                telemetry = res.telemetry
                            }
                        } label: {
                            HStack(spacing: AppSpacing.s8) {
                                if engine.isLoadingModel || engine.isRunning {
                                    ProgressView().controlSize(.small).tint(AppColors.onPrimary)
                                }
                                Text(engine.isLoadingModel ? "Loading..." : (engine.isRunning ? "Extracting..." : "Extract JSON"))
                            }
                        }
                        .buttonStyle(AppButtonStyle(.filled, fullWidth: true))
                        .disabled(engine.isRunning || engine.isLoadingModel || (activeImage == nil && instructionText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty))

                        if engine.isRunning {
                            Button("Cancel") { engine.cancelActive() }
                                .buttonStyle(AppButtonStyle(.outlined))
                                .foregroundColor(AppColors.error)
                        }
                    }

                    // Output card
                    if !jsonResult.isEmpty || !engine.streamedText.isEmpty {
                        AppCard {
                            VStack(alignment: .leading, spacing: AppSpacing.s12) {
                                HStack {
                                    Text(telemetry.isValidJSON ? "Valid JSON" : "Streaming")
                                        .font(AppType.label)
                                        .foregroundColor(telemetry.isValidJSON ? AppColors.success : AppColors.onSurfaceVariant)
                                    Spacer()
                                    if telemetry.jumpAheadTokens > 0 {
                                        AppTag(text: "+\(telemetry.jumpAheadTokens) fast tok", fg: AppColors.primary, bg: AppColors.primaryContainer)
                                    }
                                }

                                Text(prettyJSON(jsonResult.isEmpty ? engine.streamedText : jsonResult))
                                    .font(.system(size: 13, weight: .regular, design: .monospaced))
                                    .foregroundColor(AppColors.onSurface)
                                    .textSelection(.enabled)
                                    .frame(maxWidth: .infinity, alignment: .leading)

                                AppDivider()

                                AppMetricRow(
                                    label: telemetry.usedANE ? "ANE Vision" : "Metal Vision",
                                    value: String(format: "%.1f ms", telemetry.visionEncodeMs)
                                )
                                AppMetricRow(
                                    label: "Throughput",
                                    value: String(format: "%.1f tok/s", telemetry.effectiveTokPerSec)
                                )
                                AppMetricRow(
                                    label: "Process Dirty RAM",
                                    value: String(format: "%.1f MB", telemetry.dirtyRamMB)
                                )
                                AppMetricRow(
                                    label: "Decode Heap Allocs",
                                    value: "\(telemetry.decodeAllocs)",
                                    valueColor: telemetry.decodeAllocs == 0 ? AppColors.success : AppColors.error,
                                    showDivider: false
                                )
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
            .onChange(of: selectedItem) { item in
                Task {
                    if let data = try? await item?.loadTransferable(type: Data.self),
                       let img = UIImage(data: data) {
                        activeImage = img
                    }
                }
            }
        }
    }

    private func prettyJSON(_ raw: String) -> String {
        guard let d = raw.data(using: .utf8),
              let obj = try? JSONSerialization.jsonObject(with: d),
              let pretty = try? JSONSerialization.data(withJSONObject: obj, options: [.prettyPrinted, .sortedKeys]),
              let s = String(data: pretty, encoding: .utf8) else {
            return raw
        }
        return s
    }
}
