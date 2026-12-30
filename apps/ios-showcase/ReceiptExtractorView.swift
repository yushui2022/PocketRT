import SwiftUI
import PhotosUI

struct ReceiptExtractorView: View {
    @EnvironmentObject var engine: EngineManager
    @State private var selectedItem: PhotosPickerItem?
    @State private var activeImage: UIImage?
    @State private var jsonResult: String = ""
    @State private var telemetry = RunTelemetry()

    private let receiptSchema = """
    {"type":"object","properties":{"merchant":{"type":"string"},"date":{"type":"string"},"total":{"type":"number"},"currency":{"enum":["CNY","USD","EUR"]}}}
    """

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(spacing: 14) {
                    // Image Card
                    ZStack(alignment: .topTrailing) {
                        if let img = activeImage {
                            Image(uiImage: img)
                                .resizable()
                                .scaledToFit()
                                .frame(maxHeight: 220)
                                .clipShape(RoundedRectangle(cornerRadius: 14))
                        } else {
                            RoundedRectangle(cornerRadius: 14)
                                .fill(Color.white.opacity(0.06))
                                .frame(height: 180)
                                .overlay(Text("Select a Receipt or Screenshot").foregroundColor(.gray))
                        }

                        HStack(spacing: 8) {
                            Button("Sample") {
                                activeImage = engine.sampleReceiptImage()
                            }
                            .font(.caption.bold())
                            .padding(.horizontal, 10).padding(.vertical, 6)
                            .background(Color.black.opacity(0.75))
                            .foregroundColor(.mint)
                            .clipShape(Capsule())

                            PhotosPicker(selection: $selectedItem, matching: .images) {
                                Label("Photos", systemImage: "photo")
                                    .font(.caption.bold())
                                    .padding(.horizontal, 10).padding(.vertical, 6)
                                    .background(Color.black.opacity(0.75))
                                    .foregroundColor(.cyan)
                                    .clipShape(Capsule())
                            }
                        }
                        .padding(10)
                    }

                    // Engine Switches
                    VStack(spacing: 8) {
                        HStack {
                            Toggle("16-Core ANE", isOn: $engine.useANE)
                            Toggle("Jump-Ahead", isOn: $engine.useJumpAhead)
                        }
                        .font(.system(size: 12, weight: .semibold, design: .monospaced))
                        .tint(.mint)
                        Toggle("Skip <think> Reasoning Tags", isOn: $engine.skipThinking)
                            .font(.system(size: 12, weight: .semibold, design: .monospaced))
                            .tint(.cyan)

                        Picker("KV Quant", selection: $engine.kvQuantMode) {
                            Text("KV Auto").tag(UInt32(0))
                            Text("Q8_0 KV").tag(UInt32(1))
                            Text("Q4_0 (-47% RAM)").tag(UInt32(2))
                        }
                        .pickerStyle(.segmented)
                    }
                    .padding(12)
                    .background(Color.white.opacity(0.06))
                    .clipShape(RoundedRectangle(cornerRadius: 14))

                    // Action Button
                    HStack(spacing: 10) {
                        Button {
                            guard let img = activeImage else { return }
                            Task {
                                let res = await engine.runInference(
                                    image: img,
                                    prompt: "Read this receipt and extract merchant, date, total amount, and currency as strict JSON.",
                                    jsonSchema: receiptSchema,
                                    maxTokens: 96
                                )
                                jsonResult = res.text
                                telemetry = res.telemetry
                            }
                        } label: {
                            HStack {
                                if engine.isLoadingModel || engine.isRunning {
                                    ProgressView().tint(.black)
                                }
                                Text(engine.isLoadingModel ? "Loading Model..." : (engine.isRunning ? "Extracting..." : "Extract Strict JSON Offline"))
                                    .font(.system(size: 15, weight: .bold))
                            }
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 13)
                            .background(Color.mint)
                            .foregroundColor(.black)
                            .clipShape(RoundedRectangle(cornerRadius: 14))
                        }
                        .disabled(engine.isRunning || engine.isLoadingModel || activeImage == nil)

                        if engine.isRunning {
                            Button {
                                engine.cancelActive()
                            } label: {
                                Image(systemName: "stop.fill")
                                    .foregroundColor(.white)
                                    .frame(width: 48, height: 48)
                                    .background(Color.red)
                                    .clipShape(RoundedRectangle(cornerRadius: 14))
                            }
                        }
                    }

                    // JSON Result & Metrics
                    if !jsonResult.isEmpty || !engine.streamedText.isEmpty {
                        VStack(alignment: .leading, spacing: 10) {
                            HStack {
                                Label(telemetry.isValidJSON ? "100% VALID TYPED JSON" : "STREAMING JSON",
                                      systemImage: telemetry.isValidJSON ? "checkmark.seal.fill" : "bolt.fill")
                                    .font(.system(size: 11, weight: .bold, design: .monospaced))
                                    .foregroundColor(telemetry.isValidJSON ? .mint : .yellow)
                                Spacer()
                                if telemetry.jumpAheadTokens > 0 {
                                    Text("+\(telemetry.jumpAheadTokens) fast tok")
                                        .font(.system(size: 10, weight: .bold, design: .monospaced))
                                        .padding(.horizontal, 8).padding(.vertical, 3)
                                        .background(Color.cyan.opacity(0.2))
                                        .foregroundColor(.cyan)
                                        .clipShape(Capsule())
                                }
                            }

                            Text(prettyJSON(jsonResult.isEmpty ? engine.streamedText : jsonResult))
                                .font(.system(size: 13, design: .monospaced))
                                .foregroundColor(.white)
                                .textSelection(.enabled)
                                .frame(maxWidth: .infinity, alignment: .leading)

                            Divider().background(Color.white.opacity(0.15))

                            LazyVGrid(columns: [GridItem(.flexible()), GridItem(.flexible()), GridItem(.flexible())], spacing: 8) {
                                metricBox(telemetry.usedANE ? "ANE Vision" : "Metal Vision", String(format: "%.1f ms", telemetry.visionEncodeMs), .cyan)
                                metricBox("Eff Speed", String(format: "%.1f t/s", telemetry.effectiveTokPerSec), .mint)
                                metricBox("Dirty (phys)", String(format: "%.1f MB", telemetry.dirtyRamMB), .yellow)
                                metricBox("Prefill", String(format: "%.0f ms", telemetry.prefillMs), .white)
                                metricBox("mmap Weights", String(format: "%.0f MB", engine.mmapWeightMB), .orange)
                                metricBox("Decode Allocs", "\(telemetry.decodeAllocs)", .green)
                            }
                        }
                        .padding(14)
                        .background(Color.white.opacity(0.06))
                        .clipShape(RoundedRectangle(cornerRadius: 14))
                        .overlay(RoundedRectangle(cornerRadius: 14).stroke(Color.mint.opacity(0.35), lineWidth: 1))
                    }
                }
                .padding()
            }
            .background(Color(red: 0.04, green: 0.05, blue: 0.07).ignoresSafeArea())
            .navigationTitle("Offline JSON OCR")
            .navigationBarTitleDisplayMode(.inline)
            .onAppear {
                if activeImage == nil { activeImage = engine.sampleReceiptImage() }
            }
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

    private func metricBox(_ label: String, _ value: String, _ color: Color) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(label).font(.system(size: 9, weight: .bold, design: .monospaced)).foregroundColor(.gray)
            Text(value).font(.system(size: 12, weight: .bold, design: .monospaced)).foregroundColor(color)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(8)
        .background(Color.black.opacity(0.4))
        .clipShape(RoundedRectangle(cornerRadius: 8))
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
