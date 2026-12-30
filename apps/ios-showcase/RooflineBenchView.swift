import SwiftUI

struct RooflineBenchView: View {
    @EnvironmentObject var engine: EngineManager
    @State private var isBenching = false
    @State private var roofline: prt_roofline_result_t?
    @State private var vlmTel: RunTelemetry?
    @State private var vlmName: String = ""
    @State private var posterImage: UIImage?

    private let receiptSchema = """
    {"type":"object","properties":{"merchant":{"type":"string"},"date":{"type":"string"},"total":{"type":"number"},"currency":{"enum":["CNY","USD"]}}}
    """

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(spacing: 16) {
                    Button {
                        runSuite()
                    } label: {
                        HStack {
                            if isBenching { ProgressView().tint(.black) }
                            Text(isBenching ? "Running Hardware Roofline & VLM..." : "Run 30s Hardware Roofline & Scorecard")
                                .font(.system(size: 15, weight: .bold))
                        }
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 14)
                        .background(LinearGradient(colors: [.mint, .cyan], startPoint: .leading, endPoint: .trailing))
                        .foregroundColor(.black)
                        .clipShape(RoundedRectangle(cornerRadius: 14))
                    }
                    .disabled(isBenching || engine.isRunning)

                    scorecardView
                        .clipShape(RoundedRectangle(cornerRadius: 20))
                        .overlay(RoundedRectangle(cornerRadius: 20).stroke(Color.mint.opacity(0.45), lineWidth: 1.5))

                    if let poster = posterImage {
                        ShareLink(
                            item: Image(uiImage: poster),
                            preview: SharePreview("PocketRT Hardware Scorecard", image: Image(uiImage: poster))
                        ) {
                            Label("Share Geek Scorecard Poster (PNG)", systemImage: "square.and.arrow.up")
                                .font(.system(size: 14, weight: .bold))
                                .frame(maxWidth: .infinity)
                                .padding(.vertical, 12)
                                .background(Color.white.opacity(0.12))
                                .foregroundColor(.white)
                                .clipShape(RoundedRectangle(cornerRadius: 12))
                        }
                        ShareLink(item: textScorecardSummary) {
                            Label("Share Plain-Text Benchmark Summary", systemImage: "doc.on.doc")
                                .font(.system(size: 13, weight: .semibold))
                                .frame(maxWidth: .infinity)
                                .padding(.vertical, 10)
                                .background(Color.white.opacity(0.07))
                                .foregroundColor(.cyan)
                                .clipShape(RoundedRectangle(cornerRadius: 12))
                        }
                    }
                }
                .padding()
            }
            .background(Color(red: 0.04, green: 0.05, blue: 0.07).ignoresSafeArea())
            .navigationTitle("Hardware Roofline")
            .navigationBarTitleDisplayMode(.inline)
        }
    }

    private var scorecardView: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    Text("POCKETRT v\(String(cString: prt_version_string()))")
                        .font(.system(size: 11, weight: .heavy, design: .monospaced))
                        .foregroundColor(.mint)
                    Text("\(engine.machineID) · \(engine.gpuName)")
                        .font(.system(size: 16, weight: .bold))
                        .foregroundColor(.white)
                }
                Spacer()
                Text("+465 KB SDK")
                    .font(.system(size: 10, weight: .bold, design: .monospaced))
                    .padding(.horizontal, 8).padding(.vertical, 4)
                    .background(Color.mint.opacity(0.18))
                    .foregroundColor(.mint)
                    .clipShape(Capsule())
            }

            Divider().background(Color.white.opacity(0.15))

            if let rf = roofline {
                let ramGB = Double(rf.total_ram_bytes) / (1024.0 * 1024.0 * 1024.0)
                let estPeakBW = ramGB <= 4.5 ? 34.1 : 60.0
                let bwPct = min(140.0, (rf.neon_gemv_gbps / estPeakBW) * 100.0)

                VStack(alignment: .leading, spacing: 8) {
                    barRow("Arm64 SDOT 1B-FFN Q4_0", String(format: "%.1f GB/s (%.0f%% Peak)", rf.neon_gemv_gbps, bwPct), min(1.0, rf.neon_gemv_gbps / estPeakBW), .mint)
                    barRow("Metal 16-op Pipelined", String(format: "%.1f GB/s (%.3f ms)", rf.metal_gemv_gbps, rf.metal_gemv_ms), min(1.0, rf.metal_gemv_gbps / estPeakBW), .cyan)
                    barRow("1080p NV12 -> 448x448", String(format: "%.2f ms/frame", rf.metal_nv12_ms), min(1.0, 2.0 / max(0.5, rf.metal_nv12_ms)), .yellow)
                }
            } else {
                Text("Tap Run above to benchmark DRAM bandwidth, Metal NV12 zero-copy shader, 16-Core ANE vision, and 4GB Jetsam Dirty RAM.")
                    .font(.system(size: 12))
                    .foregroundColor(.gray)
            }

            if let t = vlmTel {
                Divider().background(Color.white.opacity(0.15))
                VStack(alignment: .leading, spacing: 8) {
                    Text("LIVE VLM · \(vlmName.uppercased())")
                        .font(.system(size: 10, weight: .bold, design: .monospaced))
                        .foregroundColor(.cyan)
                    HStack(spacing: 10) {
                        bigStat(t.usedANE ? "16-Core ANE" : "Metal ViT", String(format: "%.0f ms", t.visionEncodeMs), .cyan)
                        bigStat("JSON Speed", String(format: "%.1f t/s", t.effectiveTokPerSec), .mint)
                        bigStat("Dirty (phys)", String(format: "%.0f MB", t.dirtyRamMB), .yellow)
                    }
                    HStack {
                        Text(String(format: "Clean mmap: %.0f MB · Allocs: %llu", engine.mmapWeightMB, t.decodeAllocs))
                        Spacer()
                        Text("100% Offline · MIT")
                    }
                    .font(.system(size: 10, weight: .semibold, design: .monospaced))
                    .foregroundColor(.gray)
                }
            }
        }
        .padding(18)
        .background(
            LinearGradient(
                colors: [Color(red: 0.06, green: 0.09, blue: 0.13), Color(red: 0.03, green: 0.04, blue: 0.07)],
                startPoint: .topLeading, endPoint: .bottomTrailing
            )
        )
    }

    private func barRow(_ label: String, _ value: String, _ frac: Double, _ color: Color) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text(label).font(.system(size: 11, weight: .semibold, design: .monospaced)).foregroundColor(.white)
                Spacer()
                Text(value).font(.system(size: 11, weight: .bold, design: .monospaced)).foregroundColor(color)
            }
            GeometryReader { geo in
                ZStack(alignment: .leading) {
                    RoundedRectangle(cornerRadius: 4).fill(Color.white.opacity(0.08))
                    RoundedRectangle(cornerRadius: 4).fill(color)
                        .frame(width: max(8, geo.size.width * CGFloat(max(0.05, min(1.0, frac)))))
                }
            }
            .frame(height: 7)
        }
    }

    private func bigStat(_ k: String, _ v: String, _ c: Color) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(k).font(.system(size: 9, weight: .bold, design: .monospaced)).foregroundColor(.gray)
            Text(v).font(.system(size: 18, weight: .heavy, design: .monospaced)).foregroundColor(c)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(10)
        .background(Color.black.opacity(0.45))
        .clipShape(RoundedRectangle(cornerRadius: 10))
    }

    private var textScorecardSummary: String {
        var lines: [String] = [
            "PocketRT v\(String(cString: prt_version_string())) On-Device Roofline Scorecard",
            "Device: \(engine.machineID) · \(engine.gpuName)"
        ]
        if let rf = roofline {
            lines.append(String(format: "Arm64 SDOT Q4_0: %.1f GB/s | Metal 16-op: %.1f GB/s | 1080p NV12: %.2f ms",
                                rf.neon_gemv_gbps, rf.metal_gemv_gbps, rf.metal_nv12_ms))
        }
        if let t = vlmTel {
            lines.append(String(format: "Live VLM (%@): %@ %.0f ms | JSON %.1f tok/s | Dirty %.1f MB | Allocs %llu",
                                vlmName, t.usedANE ? "ANE" : "Metal ViT", t.visionEncodeMs,
                                t.effectiveTokPerSec, t.dirtyRamMB, t.decodeAllocs))
        }
        lines.append("https://github.com/yushui2022/PocketRT")
        return lines.joined(separator: "\n")
    }

    private func runSuite() {
        isBenching = true
        Task {
            let rf: prt_roofline_result_t = await withCheckedContinuation { cont in
                DispatchQueue.global(qos: .userInitiated).async {
                    var res = prt_roofline_result_t()
                    prt_showcase_run_roofline(&res)
                    cont.resume(returning: res)
                }
            }
            roofline = rf

            if let model = engine.selectedModel, let img = engine.sampleReceiptImage() {
                vlmName = model.displayName
                let res = await engine.runInference(
                    image: img,
                    prompt: "Extract merchant, date, total, and currency as strict JSON.",
                    jsonSchema: receiptSchema,
                    maxTokens: 72
                )
                vlmTel = res.telemetry
            }

            let renderer = ImageRenderer(content: scorecardView.frame(width: 390))
            renderer.scale = 3.0
            posterImage = renderer.uiImage
            isBenching = false
        }
    }
}
