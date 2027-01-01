import SwiftUI
import PhotosUI
import PDFKit
import UniformTypeIdentifiers
import UIKit

private enum SchemaPreset: Int, CaseIterable {
    case general = 0
    case invoice = 1
    case contact = 2
    case custom = 3

    var title: String {
        switch self {
        case .general: return "General"
        case .invoice: return "Invoice"
        case .contact: return "Contact"
        case .custom:  return "Custom"
        }
    }

    var schema: String {
        switch self {
        case .general:
            return "{\"type\":\"object\",\"properties\":{\"title\":{\"type\":\"string\",\"maxLength\":64},\"summary\":{\"type\":\"string\",\"maxLength\":128},\"value\":{\"type\":\"number\"}}}"
        case .invoice:
            return "{\"type\":\"object\",\"properties\":{\"merchant\":{\"type\":\"string\",\"maxLength\":48},\"date\":{\"type\":\"string\",\"maxLength\":24},\"currency\":{\"type\":\"string\",\"maxLength\":8},\"total\":{\"type\":\"number\"}}}"
        case .contact:
            return "{\"type\":\"object\",\"properties\":{\"name\":{\"type\":\"string\",\"maxLength\":48},\"organization\":{\"type\":\"string\",\"maxLength\":64},\"email\":{\"type\":\"string\",\"maxLength\":64},\"phone\":{\"type\":\"string\",\"maxLength\":32}}}"
        case .custom:
            return "{\"type\":\"object\",\"properties\":{\"key\":{\"type\":\"string\",\"maxLength\":64},\"value\":{\"type\":\"string\",\"maxLength\":128}}}"
        }
    }
}

struct ReceiptExtractorView: View {
    @EnvironmentObject var engine: EngineManager
    @State private var selectedItem: PhotosPickerItem?
    @State private var activeImage: UIImage?
    @State private var pdfPages: [UIImage] = []
    @State private var pdfFileName: String = ""
    @State private var showPdfImporter: Bool = false
    @State private var instructionText: String = ""
    @State private var preset: SchemaPreset = .general
    @State private var schemaText: String = SchemaPreset.general.schema
    @State private var showRawSchemaEditor: Bool = false
    @State private var outputTab: Int = 0 // 0=Fields, 1=Raw JSON
    @State private var jsonResult: String = ""
    @State private var telemetry = RunTelemetry()
    @State private var copiedJSON: Bool = false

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

                    // Source Card: explicit labels + photo dropzone + source text
                    AppCard {
                        VStack(alignment: .leading, spacing: AppSpacing.s12) {
                            Text("Source Document or Photo")
                                .font(AppType.label)
                                .foregroundColor(AppColors.onSurface)

                            if let img = pdfPages.first ?? activeImage {
                                VStack(alignment: .leading, spacing: AppSpacing.s8) {
                                    ZStack(alignment: .topTrailing) {
                                        Image(uiImage: img)
                                            .resizable()
                                            .scaledToFill()
                                            .frame(maxWidth: .infinity)
                                            .frame(height: 160)
                                            .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
                                            .overlay(
                                                RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous)
                                                    .stroke(AppColors.outline, lineWidth: 1)
                                            )
                                        Button("Remove") {
                                            activeImage = nil
                                            pdfPages.removeAll()
                                            pdfFileName = ""
                                        }
                                        .buttonStyle(AppButtonStyle(.outlined))
                                        .padding(AppSpacing.s8)
                                    }
                                    if !pdfPages.isEmpty {
                                        AppTag(
                                            text: "\(pdfPages.count) PDF page\(pdfPages.count == 1 ? "" : "s") · \(pdfFileName)",
                                            fg: AppColors.primary,
                                            bg: AppColors.primaryContainer
                                        )
                                    }
                                }
                            } else {
                                HStack(spacing: AppSpacing.s8) {
                                    VStack(alignment: .leading, spacing: AppSpacing.s4) {
                                        Text("Optional photo or PDF")
                                            .font(AppType.label)
                                            .foregroundColor(AppColors.onSurfaceVariant)
                                        Text("Attach an image or multi-page PDF")
                                            .font(AppType.caption)
                                            .foregroundColor(AppColors.onSurfaceVariant)
                                    }
                                    Spacer()
                                    PhotosPicker(selection: $selectedItem, matching: .images) {
                                        Text("Image")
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
                                    Button {
                                        showPdfImporter = true
                                    } label: {
                                        Text("PDF")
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
                                .padding(AppSpacing.s12)
                                .background(AppColors.bg)
                                .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
                                .overlay(
                                    RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous)
                                        .stroke(AppColors.outline, lineWidth: 1)
                                )
                            }

                            AppDivider()

                            VStack(alignment: .leading, spacing: AppSpacing.s8) {
                                Text("Source Text or Instruction")
                                    .font(AppType.label)
                                    .foregroundColor(AppColors.onSurface)
                                TextField("Paste text to parse or enter extraction instruction...", text: $instructionText, axis: .vertical)
                                    .font(AppType.body)
                                    .foregroundColor(AppColors.onSurface)
                                    .lineLimit(2...5)
                                    .padding(AppSpacing.s12)
                                    .background(AppColors.bg)
                                    .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
                                    .overlay(
                                        RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous)
                                            .stroke(AppColors.outlineStrong, lineWidth: 1)
                                    )
                            }
                        }
                    }

                    // Schema Template Card (Presets + Collapsible Raw JSON Schema)
                    VStack(alignment: .leading, spacing: 0) {
                        HStack {
                            AppSectionHeader(title: "Target Schema")
                            Spacer()
                            Button(showRawSchemaEditor ? "Hide JSON" : "Edit Schema") {
                                withAnimation(.easeOut(duration: 0.15)) { showRawSchemaEditor.toggle() }
                            }
                            .buttonStyle(AppButtonStyle(.text))
                        }
                        AppCard {
                            VStack(alignment: .leading, spacing: AppSpacing.s12) {
                                HStack(spacing: AppSpacing.s4) {
                                    ForEach(SchemaPreset.allCases, id: \.self) { p in
                                        let isSel = (preset == p)
                                        Button {
                                            withAnimation(.easeOut(duration: 0.15)) {
                                                preset = p
                                                schemaText = p.schema
                                                if p == .custom { showRawSchemaEditor = true }
                                            }
                                        } label: {
                                            Text(p.title)
                                                .font(AppType.label)
                                                .foregroundColor(isSel ? AppColors.onSurface : AppColors.onSurfaceVariant)
                                                .frame(maxWidth: .infinity)
                                                .frame(height: 36)
                                                .background(isSel ? AppColors.surface : Color.clear)
                                                .clipShape(RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous))
                                                .overlay(
                                                    RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous)
                                                        .stroke(isSel ? AppColors.outlineStrong : Color.clear, lineWidth: 1)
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

                                if showRawSchemaEditor {
                                    TextField("JSON Schema", text: $schemaText, axis: .vertical)
                                        .font(.system(size: 12, weight: .regular, design: .monospaced))
                                        .foregroundColor(AppColors.onSurface)
                                        .lineLimit(3...6)
                                        .padding(AppSpacing.s12)
                                        .background(AppColors.bg)
                                        .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
                                        .overlay(
                                            RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous)
                                                .stroke(AppColors.outlineStrong, lineWidth: 1)
                                        )
                                }
                            }
                        }
                    }

                    // Single primary FILLED CTA
                    HStack(spacing: AppSpacing.s8) {
                        Button {
                            let prompt = instructionText.trimmingCharacters(in: .whitespacesAndNewlines)
                            let effective = prompt.isEmpty ? "Extract the requested fields as JSON." : prompt
                            let pages = pdfPages
                            Task {
                                if pages.count > 1 {
                                    var agg = RunTelemetry()
                                    var pageEntries: [String] = []
                                    var allValid = true
                                    var totalDecodeMs: Double = 0
                                    for (idx, pImg) in pages.enumerated() {
                                        let pagePrompt = "\(effective) (Page \(idx + 1) of \(pages.count))"
                                        let res = await engine.runInference(
                                            image: pImg,
                                            prompt: pagePrompt,
                                            jsonSchema: schemaText,
                                            maxTokens: 128
                                        )
                                        if engine.statusLine.contains("Cancelled") { break }
                                        let rawTxt = res.text.trimmingCharacters(in: .whitespacesAndNewlines)
                                        let isObj = !rawTxt.isEmpty && ((try? JSONSerialization.jsonObject(with: Data(rawTxt.utf8))) != nil)
                                        if !isObj { allValid = false }
                                        let payload = isObj ? rawTxt : "\"\(rawTxt.replacingOccurrences(of: "\\", with: "\\\\").replacingOccurrences(of: "\"", with: "\\\""))\""
                                        pageEntries.append("{\"page\":\(idx + 1),\"data\":\(payload)}")
                                        agg.visionEncodeMs += res.telemetry.visionEncodeMs
                                        agg.prefillMs += res.telemetry.prefillMs
                                        totalDecodeMs += res.telemetry.decodeMs
                                        agg.generatedTokens += res.telemetry.generatedTokens
                                        agg.jumpAheadTokens += res.telemetry.jumpAheadTokens
                                        agg.dirtyRamMB = max(agg.dirtyRamMB, res.telemetry.dirtyRamMB)
                                        agg.decodeAllocs += res.telemetry.decodeAllocs
                                        agg.usedANE = res.telemetry.usedANE
                                        jsonResult = "[" + pageEntries.joined(separator: ",") + "]"
                                        agg.effectiveTokPerSec = totalDecodeMs > 0
                                            ? Double(agg.generatedTokens) / (totalDecodeMs / 1000.0)
                                            : res.telemetry.effectiveTokPerSec
                                        agg.isValidJSON = allValid && !pageEntries.isEmpty
                                        telemetry = agg
                                    }
                                } else {
                                    let res = await engine.runInference(
                                        image: pages.first ?? activeImage,
                                        prompt: effective,
                                        jsonSchema: schemaText,
                                        maxTokens: 128
                                    )
                                    jsonResult = res.text
                                    telemetry = res.telemetry
                                }
                            }
                        } label: {
                            HStack(spacing: AppSpacing.s8) {
                                if engine.isLoadingModel || engine.isRunning {
                                    ProgressView().controlSize(.small).tint(AppColors.onPrimary)
                                }
                                Text(engine.isLoadingModel ? "Loading..." : (engine.isRunning ? "Extracting..." : "Extract Structured Data"))
                            }
                        }
                        .buttonStyle(AppButtonStyle(.filled, fullWidth: true))
                        .disabled(engine.isRunning || engine.isLoadingModel || (activeImage == nil && pdfPages.isEmpty && instructionText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty))
                        .opacity((engine.isRunning || engine.isLoadingModel || (activeImage == nil && pdfPages.isEmpty && instructionText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)) ? 0.38 : 1.0)

                        if engine.isRunning {
                            Button("Cancel") { engine.cancelActive() }
                                .buttonStyle(AppButtonStyle(.outlined))
                                .foregroundColor(AppColors.error)
                        }
                    }

                    // Dual-Mode Structured Output Card (Parsed Fields Table + Raw JSON)
                    if !jsonResult.isEmpty || !engine.streamedText.isEmpty {
                        let activeRaw = jsonResult.isEmpty ? engine.streamedText : jsonResult
                        let fields = parsedFields(activeRaw)
                        VStack(alignment: .leading, spacing: 0) {
                            HStack {
                                AppSectionHeader(title: "Extracted Output")
                                Spacer()
                                Button(copiedJSON ? "Copied" : "Copy JSON") {
                                    UIPasteboard.general.string = prettyJSON(activeRaw)
                                    copiedJSON = true
                                    DispatchQueue.main.asyncAfter(deadline: .now() + 1.4) { copiedJSON = false }
                                }
                                .buttonStyle(AppButtonStyle(.text))
                            }
                            AppCard {
                                VStack(alignment: .leading, spacing: AppSpacing.s12) {
                                    HStack(spacing: AppSpacing.s8) {
                                        AppTag(
                                            text: telemetry.isValidJSON ? "Valid JSON" : (engine.isRunning ? "Streaming" : "Raw"),
                                            fg: telemetry.isValidJSON ? AppColors.success : AppColors.onSurfaceVariant,
                                            bg: telemetry.isValidJSON ? AppColors.successContainer : AppColors.surfaceHigh
                                        )
                                        if telemetry.jumpAheadTokens > 0 {
                                            AppTag(text: "+\(telemetry.jumpAheadTokens) fast tok", fg: AppColors.primary, bg: AppColors.primaryContainer)
                                        }
                                        Spacer()
                                        if !fields.isEmpty {
                                            HStack(spacing: AppSpacing.s4) {
                                                modeChip("Fields", active: outputTab == 0) { outputTab = 0 }
                                                modeChip("JSON", active: outputTab == 1) { outputTab = 1 }
                                            }
                                            .padding(2)
                                            .background(AppColors.surfaceHigh)
                                            .clipShape(RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous))
                                        }
                                    }

                                    if outputTab == 0 && !fields.isEmpty {
                                        VStack(spacing: 0) {
                                            ForEach(Array(fields.enumerated()), id: \.offset) { idx, pair in
                                                AppMetricRow(
                                                    label: pair.key,
                                                    value: pair.value,
                                                    showDivider: idx < fields.count - 1
                                                )
                                            }
                                        }
                                    } else {
                                        Text(prettyJSON(activeRaw))
                                            .font(.system(size: 13, weight: .regular, design: .monospaced))
                                            .foregroundColor(AppColors.onSurface)
                                            .textSelection(.enabled)
                                            .padding(AppSpacing.s12)
                                            .frame(maxWidth: .infinity, alignment: .leading)
                                            .background(AppColors.bg)
                                            .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
                                    }

                                    AppDivider()

                                    Text(String(format: "%.1f tok/s · %@ %.0f ms · Dirty %.1f MB · %llu allocs",
                                                telemetry.effectiveTokPerSec,
                                                telemetry.usedANE ? "ANE" : "Vision",
                                                telemetry.visionEncodeMs,
                                                telemetry.dirtyRamMB,
                                                telemetry.decodeAllocs))
                                        .font(Font.system(size: 12, weight: .regular).monospacedDigit())
                                        .foregroundColor(AppColors.onSurfaceVariant)
                                }
                            }
                        }
                    }

                    // Compact Runtime Options
                    VStack(alignment: .leading, spacing: 0) {
                        AppSectionHeader(title: "Execution Options")
                        AppCard(padding: AppSpacing.s8) {
                            VStack(spacing: 0) {
                                Toggle("CoreML ANE Vision", isOn: $engine.useANE)
                                    .font(AppType.body)
                                    .foregroundColor(AppColors.onSurface)
                                    .tint(AppColors.primary)
                                    .padding(.horizontal, AppSpacing.s8)
                                    .frame(minHeight: 48)
                                AppDivider()
                                Toggle("Jump-Ahead FSM", isOn: $engine.useJumpAhead)
                                    .font(AppType.body)
                                    .foregroundColor(AppColors.onSurface)
                                    .tint(AppColors.primary)
                                    .padding(.horizontal, AppSpacing.s8)
                                    .frame(minHeight: 48)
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
                        pdfPages.removeAll()
                        pdfFileName = ""
                        activeImage = img
                    }
                }
            }
            .fileImporter(isPresented: $showPdfImporter, allowedContentTypes: [.pdf]) { res in
                if case let .success(url) = res {
                    let rendered = Self.rasterizePDF(url: url, maxPages: 8)
                    if !rendered.isEmpty {
                        pdfPages = rendered
                        pdfFileName = url.lastPathComponent
                        activeImage = rendered.first
                    }
                }
            }
        }
    }

    private static func rasterizePDF(url: URL, maxPages: Int) -> [UIImage] {
        let accessed = url.startAccessingSecurityScopedResource()
        defer { if accessed { url.stopAccessingSecurityScopedResource() } }
        guard let doc = PDFDocument(url: url), doc.pageCount > 0 else { return [] }
        let count = min(doc.pageCount, maxPages)
        var images: [UIImage] = []
        images.reserveCapacity(count)
        let fmt = UIGraphicsImageRendererFormat()
        fmt.scale = 1.0
        fmt.opaque = true
        for idx in 0..<count {
            guard let page = doc.page(at: idx) else { continue }
            let box = page.bounds(for: .mediaBox)
            let maxSide = max(1.0, max(box.width, box.height))
            let scale = min(2.5, max(1.0, 1280.0 / maxSide))
            let outSize = CGSize(width: max(32.0, (box.width * scale).rounded()),
                                 height: max(32.0, (box.height * scale).rounded()))
            let renderer = UIGraphicsImageRenderer(size: outSize, format: fmt)
            let img = renderer.image { ctx in
                UIColor(AppColors.surface).setFill()
                ctx.fill(CGRect(origin: .zero, size: outSize))
                let cg = ctx.cgContext
                cg.saveGState()
                cg.translateBy(x: 0, y: outSize.height)
                cg.scaleBy(x: scale, y: -scale)
                cg.translateBy(x: -box.origin.x, y: -box.origin.y)
                page.draw(with: .mediaBox, to: cg)
                cg.restoreGState()
            }
            images.append(img)
        }
        return images
    }

    private func modeChip(_ title: String, active: Bool, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Text(title)
                .font(AppType.caption)
                .foregroundColor(active ? AppColors.onSurface : AppColors.onSurfaceVariant)
                .padding(.horizontal, AppSpacing.s8)
                .frame(height: 28)
                .background(active ? AppColors.surface : Color.clear)
                .clipShape(RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous))
        }
    }

    private func parsedFields(_ raw: String) -> [(key: String, value: String)] {
        guard let d = raw.data(using: .utf8),
              let parsed = try? JSONSerialization.jsonObject(with: d) else {
            return []
        }
        func stringify(_ v: Any?) -> String {
            if let s = v as? String { return s }
            if let n = v as? NSNumber { return n.stringValue }
            if let v { return String(describing: v) }
            return "null"
        }
        if let dict = parsed as? [String: Any] {
            return dict.keys.sorted().map { k in (key: k, value: stringify(dict[k])) }
        }
        if let arr = parsed as? [[String: Any]] {
            var rows: [(key: String, value: String)] = []
            for (idx, item) in arr.enumerated() {
                let pageNum = (item["page"] as? Int) ?? (idx + 1)
                if let sub = item["data"] as? [String: Any] {
                    for k in sub.keys.sorted() {
                        rows.append((key: "Page \(pageNum) · \(k)", value: stringify(sub[k])))
                    }
                } else if let val = item["data"] {
                    rows.append((key: "Page \(pageNum)", value: stringify(val)))
                }
            }
            return rows
        }
        return []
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
