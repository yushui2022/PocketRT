import SwiftUI
import PhotosUI
import PDFKit
import UniformTypeIdentifiers
import UIKit

private enum SchemaPreset: Int, CaseIterable {
    case receipt = 0
    case utf8Order = 1
    case travel = 2
    case contact = 3
    case custom = 4

    var title: String {
        switch self {
        case .receipt:   return "小票"
        case .utf8Order: return "生僻字"
        case .travel:    return "报销"
        case .contact:   return "名片"
        case .custom:    return "自定义"
        }
    }

    var subtitle: String {
        switch self {
        case .receipt:   return "可空字段 [\"string\",\"null\"] · 可选字段按需省略"
        case .utf8Order: return "跨 BPE 流式 UTF-8（生僻汉字 + 4 字节 Emoji）· 码点 maxLength"
        case .travel:    return "数值边界 minimum · 枚举 enum 强约束"
        case .contact:   return "多字段联系人抽取 · 0 堆分配"
        case .custom:    return "自由编辑 JSON Schema（未支持关键字 Fail-Closed 拦截）"
        }
    }

    var schema: String {
        switch self {
        case .receipt:
            return #"{"type":"object","properties":{"merchant":{"type":"string","maxLength":32},"total":{"type":"number","minimum":0},"currency":{"enum":["CNY","USD","JPY"]},"paid":{"type":"boolean"},"coupon":{"type":["string","null"],"maxLength":16},"note":{"type":"string","maxLength":32}},"required":["merchant","total","currency","paid","coupon"],"additionalProperties":false}"#
        case .utf8Order:
            return #"{"type":"object","properties":{"shop":{"type":"string","maxLength":16},"badge":{"type":"string","maxLength":8},"coupon":{"type":["string","null"],"maxLength":16},"note":{"type":"string","maxLength":24}},"required":["shop","badge","coupon"],"additionalProperties":false}"#
        case .travel:
            return #"{"type":"object","properties":{"city":{"type":"string","maxLength":24},"category":{"enum":["交通","住宿","餐饮","办公"]},"amount":{"type":"number","minimum":0},"invoice_no":{"type":["string","null"],"maxLength":24}},"required":["city","category","amount","invoice_no"],"additionalProperties":false}"#
        case .contact:
            return #"{"type":"object","properties":{"name":{"type":"string","maxLength":32},"org":{"type":"string","maxLength":48},"email":{"type":["string","null"],"maxLength":48},"phone":{"type":["string","null"],"maxLength":24}},"required":["name","org","email","phone"],"additionalProperties":false}"#
        case .custom:
            return #"{"type":"object","properties":{"title":{"type":"string","maxLength":64},"score":{"type":"number","minimum":0,"maximum":100},"tag":{"type":["string","null"],"maxLength":16}},"required":["title","score","tag"],"additionalProperties":false}"#
        }
    }

    var samplePrompt: String {
        switch self {
        case .receipt:
            return "消费记录：金龍茶室上海静安店，实付总额 85.50 CNY，线下扫码已支付，未使用优惠券（coupon 填 null），无备注。提取严格 JSON。"
        case .utf8Order:
            return "订单信息：店铺名「金龍茶室」，活动徽章「🎉龍年」，未使用优惠券（coupon 填 null），无备注。提取严格 JSON。"
        case .travel:
            return "差旅报销单：出差城市深圳，类别住宿，报销金额 628.00 元，电子发票号 INV-2027-0102。提取严格 JSON。"
        case .contact:
            return "名片信息：林知遥，端侧系统架构师，所属机构清风实验室，邮箱 zhiyao@qingfeng.local，暂未留手机号（phone 填 null）。提取严格 JSON。"
        case .custom:
            return "评审记录：标题「端侧引擎稳定性复核」，综合评分 92.5，标签「v0.3.2」。提取严格 JSON。"
        }
    }
}

private struct JumpAheadAblationResult: Equatable {
    let standardMs: Double
    let standardSteps: UInt32
    let standardTokens: UInt32
    let jumpMs: Double
    let jumpSteps: UInt32
    let jumpTokens: UInt32
    let fastForwarded: UInt32
    let decodeAllocs: UInt64
    let isValidJSON: Bool

    var wallSpeedup: Double {
        guard jumpMs > 0.1 else { return 1.0 }
        return standardMs / jumpMs
    }

    var stepReductionPct: Double {
        guard standardSteps > 0 else { return 0 }
        return (Double(standardSteps) - Double(jumpSteps)) / Double(standardSteps) * 100.0
    }
}

private struct FailClosedCheckResult: Equatable {
    let passed: Bool
    let refStatusCode: Int32
    let unionStatusCode: Int32
    let detail: String
}

struct ReceiptExtractorView: View {
    @EnvironmentObject var engine: EngineManager
    @State private var selectedItem: PhotosPickerItem?
    @State private var activeImage: UIImage?
    @State private var pdfPages: [UIImage] = []
    @State private var pdfFileName: String = ""
    @State private var showPdfImporter: Bool = false
    @State private var instructionText: String = SchemaPreset.receipt.samplePrompt
    @State private var preset: SchemaPreset = .receipt
    @State private var schemaText: String = SchemaPreset.receipt.schema
    @State private var showRawSchemaEditor: Bool = false
    @State private var outputTab: Int = 0 // 0=字段, 1=JSON
    @State private var jsonResult: String = ""
    @State private var telemetry = RunTelemetry()
    @State private var ablationResult: JumpAheadAblationResult?
    @State private var isComparingJumpAhead: Bool = false
    @State private var failClosedResult: FailClosedCheckResult?
    @State private var isTestingFailClosed: Bool = false
    @State private var copiedJSON: Bool = false

    private var canRun: Bool {
        !engine.isRunning && !engine.isLoadingModel && !isComparingJumpAhead &&
        engine.selectedModel != nil &&
        (activeImage != nil || !pdfPages.isEmpty || !instructionText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
    }

    var body: some View {
        NavigationStack {
            ScrollViewReader { proxy in
                ScrollView {
                    VStack(alignment: .leading, spacing: AppSpacing.s24) {
                        // Editorial Header (zero noisy badge pills)
                        VStack(alignment: .leading, spacing: 4) {
                            Text("JUMP-AHEAD FSM · UTF-8 · NULLABLE · FAIL-CLOSED")
                                .font(AppType.micro)
                                .foregroundColor(AppColors.muted)
                            Text("结构化提取")
                                .font(AppType.editorial)
                                .foregroundColor(AppColors.onSurface)
                            Text("强约束 JSON Schema 编译为压缩状态机，跳过固定语法前向计算。")
                                .font(AppType.caption)
                                .foregroundColor(AppColors.onSurfaceVariant)
                        }

                        // Schema Preset Underline Tabs (clean editorial navigation)
                        VStack(alignment: .leading, spacing: AppSpacing.s8) {
                            AppUnderlineTabs(
                                items: SchemaPreset.allCases.map { ($0.title, $0) },
                                selection: $preset
                            ) { next in
                                schemaText = next.schema
                                if activeImage == nil && pdfPages.isEmpty {
                                    instructionText = next.samplePrompt
                                }
                                if next == .custom { showRawSchemaEditor = true }
                            }

                            HStack(alignment: .firstTextBaseline) {
                                Text(preset.subtitle)
                                    .font(AppType.caption)
                                    .foregroundColor(AppColors.onSurfaceVariant)
                                Spacer(minLength: AppSpacing.s8)
                                Button(showRawSchemaEditor ? "收起 Schema" : "查看 Schema") {
                                    withAnimation(.easeOut(duration: 0.15)) { showRawSchemaEditor.toggle() }
                                }
                                .font(AppType.caption)
                                .foregroundColor(AppColors.primary)
                            }

                            if showRawSchemaEditor {
                                TextField("JSON Schema", text: $schemaText, axis: .vertical)
                                    .font(.system(size: 12, weight: .regular, design: .monospaced))
                                    .foregroundColor(AppColors.onSurface)
                                    .lineLimit(3...7)
                                    .padding(AppSpacing.s12)
                                    .background(AppColors.surface)
                                    .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
                                    .overlay(
                                        RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous)
                                            .stroke(AppColors.outlineStrong, lineWidth: 1)
                                    )
                            }
                        }

                        // Unified Input Sheet (toolbar integrated into top hairline strip — zero nested boxes!)
                        AppCard(padding: 0) {
                            VStack(alignment: .leading, spacing: 0) {
                                // Integrated Source Toolbar
                                HStack(spacing: AppSpacing.s16) {
                                    PhotosPicker(selection: $selectedItem, matching: .images) {
                                        HStack(spacing: 4) {
                                            Image(systemName: "photo")
                                                .font(.system(size: 12, weight: .medium))
                                            Text("图片")
                                                .font(AppType.caption)
                                        }
                                        .foregroundColor(AppColors.onSurfaceVariant)
                                    }

                                    Button {
                                        showPdfImporter = true
                                    } label: {
                                        HStack(spacing: 4) {
                                            Image(systemName: "doc")
                                                .font(.system(size: 12, weight: .medium))
                                            Text("PDF")
                                                .font(AppType.caption)
                                        }
                                        .foregroundColor(AppColors.onSurfaceVariant)
                                    }

                                    Button {
                                        pdfPages.removeAll()
                                        pdfFileName = ""
                                        activeImage = AppOfflineSampleImage.cafeReceipt.render()
                                        preset = .receipt
                                        schemaText = SchemaPreset.receipt.schema
                                        instructionText = "读取图中的消费小票，按 JSON Schema 提取商户名、总额、币种、支付状态和优惠券（无优惠券填 null）。"
                                    } label: {
                                        HStack(spacing: 4) {
                                            Image(systemName: "doc.viewfinder")
                                                .font(.system(size: 12, weight: .medium))
                                            Text("测试票据图")
                                                .font(AppType.caption)
                                        }
                                        .foregroundColor(AppColors.primary)
                                    }

                                    Spacer()

                                    Button("重置示例") {
                                        instructionText = preset.samplePrompt
                                    }
                                    .font(AppType.caption)
                                    .foregroundColor(AppColors.muted)
                                }
                                .padding(.horizontal, AppSpacing.s16)
                                .padding(.vertical, 10)
                                .background(AppColors.bg.opacity(0.6))

                                AppDivider()

                                // Attached Image / PDF Preview (if present)
                                if let img = pdfPages.first ?? activeImage {
                                    VStack(alignment: .leading, spacing: AppSpacing.s8) {
                                        ZStack(alignment: .topTrailing) {
                                            Image(uiImage: img)
                                                .resizable()
                                                .scaledToFit()
                                                .frame(maxWidth: .infinity)
                                                .frame(height: 164)
                                                .background(AppColors.bg)
                                            Button {
                                                activeImage = nil
                                                pdfPages.removeAll()
                                                pdfFileName = ""
                                            } label: {
                                                Image(systemName: "xmark")
                                                    .font(.system(size: 11, weight: .semibold))
                                                    .foregroundColor(AppColors.onSurface)
                                                    .frame(width: 26, height: 26)
                                                    .background(AppColors.surface)
                                                    .clipShape(RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous))
                                                    .overlay(
                                                        RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous)
                                                            .stroke(AppColors.outlineStrong, lineWidth: 1)
                                                    )
                                            }
                                            .padding(AppSpacing.s8)
                                        }
                                        if !pdfPages.isEmpty {
                                            Text("PDF · \(pdfPages.count) 页 · \(pdfFileName)")
                                                .font(AppType.micro)
                                                .foregroundColor(AppColors.primary)
                                                .padding(.horizontal, AppSpacing.s16)
                                        } else if let m = engine.selectedModel, !m.isMultimodal {
                                            Text("提示：当前模型不支持识图，请切换至多模态模型（如 LFM2.5-VL / Qwen3-VL）")
                                                .font(AppType.caption)
                                                .foregroundColor(AppColors.warning)
                                                .padding(.horizontal, AppSpacing.s16)
                                        }
                                    }
                                    .padding(.bottom, AppSpacing.s8)
                                    AppDivider()
                                }

                                // Clean Borderless Prompt TextField inside the Sheet
                                TextField("粘贴待解析文本，或输入识图提取指令...", text: $instructionText, axis: .vertical)
                                    .font(AppType.body)
                                    .foregroundColor(AppColors.onSurface)
                                    .lineSpacing(3)
                                    .lineLimit(3...6)
                                    .padding(AppSpacing.s16)
                            }
                        }

                        // ONE Obsidian-Black Primary CTA + Quiet Secondary Verification Links
                        VStack(alignment: .leading, spacing: AppSpacing.s12) {
                            HStack(spacing: AppSpacing.s8) {
                                Button {
                                    runSingleExtraction()
                                } label: {
                                    HStack(spacing: AppSpacing.s8) {
                                        if engine.isLoadingModel || (engine.isRunning && !isComparingJumpAhead) {
                                            ProgressView().controlSize(.small).tint(AppColors.onPrimary)
                                        }
                                        Text(engine.isLoadingModel ? "模型加载中..." : (engine.isRunning && !isComparingJumpAhead ? "提取中..." : "提取结构化 JSON"))
                                    }
                                }
                                .buttonStyle(AppButtonStyle(canRun ? .filled : .tonal, fullWidth: true))
                                .disabled(!canRun)

                                if engine.isRunning {
                                    Button("取消") { engine.cancelActive() }
                                        .buttonStyle(AppButtonStyle(.outlined))
                                        .foregroundColor(AppColors.error)
                                }
                            }

                            HStack(spacing: AppSpacing.s16) {
                                Button {
                                    runJumpAheadAblation()
                                } label: {
                                    HStack(spacing: 5) {
                                        if isComparingJumpAhead {
                                            ProgressView().controlSize(.mini).tint(AppColors.primary)
                                        } else {
                                            Image(systemName: "bolt.fill")
                                                .font(.system(size: 11, weight: .semibold))
                                                .foregroundColor(AppColors.primary)
                                        }
                                        Text(isComparingJumpAhead ? "同场实测中..." : "对比跳步 vs 逐词")
                                            .font(AppType.label)
                                            .foregroundColor(AppColors.onSurface)
                                    }
                                }
                                .disabled(!canRun || pdfPages.count > 1)
                                .opacity((!canRun || pdfPages.count > 1) ? 0.45 : 1.0)

                                Rectangle()
                                    .fill(AppColors.outlineStrong)
                                    .frame(width: 1, height: 12)

                                Button {
                                    runFailClosedCheck()
                                } label: {
                                    HStack(spacing: 5) {
                                        if isTestingFailClosed {
                                            ProgressView().controlSize(.mini).tint(AppColors.onSurface)
                                        } else {
                                            Image(systemName: "shield.lefthalf.filled")
                                                .font(.system(size: 11, weight: .medium))
                                                .foregroundColor(AppColors.onSurfaceVariant)
                                        }
                                        Text("校验 Fail-Closed 拦截")
                                            .font(AppType.label)
                                            .foregroundColor(AppColors.onSurfaceVariant)
                                    }
                                }
                                .disabled(engine.isRunning || isTestingFailClosed || engine.selectedModel == nil)
                                .opacity((engine.isRunning || isTestingFailClosed || engine.selectedModel == nil) ? 0.45 : 1.0)

                                Spacer()
                            }
                        }

                        // Live Jump-Ahead Ablation Scorecard (2pt terracotta top rule)
                        if let ab = ablationResult {
                            VStack(alignment: .leading, spacing: 0) {
                                AppSectionHeader(title: "同场实测 · 逐词解码 vs 跳步状态机", index: "01")
                                AppCard(topAccent: AppColors.primary) {
                                    VStack(alignment: .leading, spacing: AppSpacing.s16) {
                                        HStack(alignment: .firstTextBaseline) {
                                            VStack(alignment: .leading, spacing: 2) {
                                                Text(String(format: "%.2f×", ab.wallSpeedup))
                                                    .font(AppType.heroNum)
                                                    .foregroundColor(AppColors.onSurface)
                                                Text(String(format: "墙钟提速 · 前向步数减少 %.0f%%（%u → %u 步）",
                                                            max(0, ab.stepReductionPct), ab.standardSteps, ab.jumpSteps))
                                                    .font(AppType.caption)
                                                    .foregroundColor(AppColors.onSurfaceVariant)
                                            }
                                            Spacer()
                                            AppStatusDot(text: "跳步 +\(ab.fastForwarded) tok", color: AppColors.primary)
                                        }

                                        AppDivider()

                                        let maxMs = max(1.0, max(ab.standardMs, ab.jumpMs))
                                        ablationBarRow(
                                            label: "PocketRT 跳步",
                                            value: String(format: "%.1f ms · %u 步", ab.jumpMs, ab.jumpSteps),
                                            ratio: ab.jumpMs / maxMs,
                                            tint: AppColors.primary
                                        )
                                        ablationBarRow(
                                            label: "标准逐词约束",
                                            value: String(format: "%.1f ms · %u 步", ab.standardMs, ab.standardSteps),
                                            ratio: ab.standardMs / maxMs,
                                            tint: AppColors.chartSecondary
                                        )

                                        Text(String(format: "SAME MODEL · VALID JSON %@ · DECODE ALLOCS %llu",
                                                    ab.isValidJSON ? "PASS" : "FAIL", ab.decodeAllocs))
                                            .font(AppType.micro)
                                            .foregroundColor(AppColors.muted)
                                    }
                                }
                            }
                            .id("ablation_card")
                        }

                        // Quiet Editorial Left-Rule Notice for Fail-Closed Verification
                        if let fc = failClosedResult {
                            VStack(alignment: .leading, spacing: 4) {
                                HStack {
                                    Text("FAIL-CLOSED CONTRACT")
                                        .font(AppType.micro)
                                        .foregroundColor(fc.passed ? AppColors.success : AppColors.error)
                                    Spacer()
                                    AppStatusDot(text: fc.passed ? "拦截通过 (-8)" : "异常", color: fc.passed ? AppColors.success : AppColors.error)
                                }
                                Text(fc.detail)
                                    .font(Font.system(size: 12, weight: .regular).monospacedDigit())
                                    .foregroundColor(AppColors.onSurfaceVariant)
                            }
                            .padding(.horizontal, AppSpacing.s12)
                            .padding(.vertical, 10)
                            .background(AppColors.surface)
                            .overlay(alignment: .leading) {
                                Rectangle()
                                    .fill(fc.passed ? AppColors.success : AppColors.error)
                                    .frame(width: 2.5)
                            }
                            .overlay(
                                RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous)
                                    .stroke(AppColors.outline, lineWidth: 1)
                            )
                        }

                        // Extracted Output Ledger
                        if !jsonResult.isEmpty || !engine.streamedText.isEmpty {
                            let activeRaw = jsonResult.isEmpty ? engine.streamedText : jsonResult
                            let fields = parsedFields(activeRaw)
                            VStack(alignment: .leading, spacing: 0) {
                                HStack {
                                    AppSectionHeader(title: "提取结果", index: ablationResult != nil ? "02" : "01")
                                    Spacer()
                                    Button(copiedJSON ? "已复制" : "复制 JSON") {
                                        UIPasteboard.general.string = prettyJSON(activeRaw)
                                        copiedJSON = true
                                        DispatchQueue.main.asyncAfter(deadline: .now() + 1.4) { copiedJSON = false }
                                    }
                                    .font(AppType.caption)
                                    .foregroundColor(copiedJSON ? AppColors.success : AppColors.onSurfaceVariant)
                                }
                                AppCard {
                                    VStack(alignment: .leading, spacing: AppSpacing.s12) {
                                        HStack(spacing: AppSpacing.s12) {
                                            AppStatusDot(
                                                text: telemetry.isValidJSON ? "合法 JSON" : (engine.isRunning ? "流式生成中" : "原始输出"),
                                                color: telemetry.isValidJSON ? AppColors.success : AppColors.onSurfaceVariant
                                            )
                                            if telemetry.jumpAheadTokens > 0 {
                                                Text("跳步 +\(telemetry.jumpAheadTokens) tok")
                                                    .font(AppType.micro)
                                                    .foregroundColor(AppColors.primary)
                                            }
                                            Spacer()
                                            if !fields.isEmpty {
                                                HStack(spacing: AppSpacing.s12) {
                                                    modeLink("字段", active: outputTab == 0) { outputTab = 0 }
                                                    modeLink("JSON", active: outputTab == 1) { outputTab = 1 }
                                                }
                                            }
                                        }

                                        AppDivider()

                                        if outputTab == 0 && !fields.isEmpty {
                                            VStack(spacing: 0) {
                                                ForEach(Array(fields.enumerated()), id: \.offset) { idx, pair in
                                                    AppMetricRow(
                                                        label: pair.key,
                                                        value: pair.value,
                                                        valueColor: pair.value == "null" ? AppColors.muted : AppColors.onSurface,
                                                        showDivider: idx < fields.count - 1
                                                    )
                                                }
                                            }
                                        } else {
                                            Text(prettyJSON(activeRaw))
                                                .font(.system(size: 12, weight: .regular, design: .monospaced))
                                                .foregroundColor(AppColors.onSurface)
                                                .textSelection(.enabled)
                                                .padding(AppSpacing.s12)
                                                .frame(maxWidth: .infinity, alignment: .leading)
                                                .background(AppColors.bg)
                                                .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
                                        }

                                        AppDivider()

                                        Text(String(format: "%.1f ms · %u 步前向 · %@ %.0f ms · 脏内存 %.1f MB · %llu 堆分配",
                                                    telemetry.decodeMs,
                                                    telemetry.forwardSteps,
                                                    telemetry.usedANE ? "ANE" : "ViT",
                                                    telemetry.visionEncodeMs,
                                                    telemetry.dirtyRamMB,
                                                    telemetry.decodeAllocs))
                                            .font(AppType.micro)
                                            .foregroundColor(AppColors.muted)
                                    }
                                }
                            }
                            .id("extracted_output_card")
                        }

                        // Quiet Execution Toggles
                        let optIdx = (ablationResult != nil ? 1 : 0) + ((!(jsonResult.isEmpty && !engine.isRunning)) ? 1 : 0) + 1
                        VStack(alignment: .leading, spacing: 0) {
                            AppSectionHeader(title: "推理选项", index: String(format: "%02d", optIdx))
                            AppCard(padding: AppSpacing.s4) {
                                VStack(spacing: 0) {
                                    Toggle("CoreML ANE 视觉加速", isOn: $engine.useANE)
                                        .font(AppType.label)
                                        .foregroundColor(AppColors.onSurface)
                                        .tint(AppColors.primary)
                                        .padding(.horizontal, AppSpacing.s12)
                                        .frame(minHeight: 46)
                                    AppDivider().padding(.horizontal, AppSpacing.s12)
                                    Toggle("Jump-Ahead 跳步状态机", isOn: $engine.useJumpAhead)
                                        .font(AppType.label)
                                        .foregroundColor(AppColors.onSurface)
                                        .tint(AppColors.primary)
                                        .padding(.horizontal, AppSpacing.s12)
                                        .frame(minHeight: 46)
                                }
                            }
                        }
                    }
                    .padding(.horizontal, AppSpacing.s16)
                    .padding(.top, AppSpacing.s16)
                    .padding(.bottom, 84)
                }
                .background(AppColors.bg.ignoresSafeArea())
                .onChange(of: ablationResult) { val in
                    if val != nil {
                        withAnimation(.easeOut(duration: 0.25)) { proxy.scrollTo("ablation_card", anchor: .top) }
                    }
                }
                .onChange(of: jsonResult) { val in
                    if !val.isEmpty && ablationResult == nil {
                        withAnimation(.easeOut(duration: 0.25)) { proxy.scrollTo("extracted_output_card", anchor: .top) }
                    }
                }
            }
            .toolbar(.hidden, for: .navigationBar)
            .onAppear {
                if ProcessInfo.processInfo.arguments.contains("--autorun-ablation") && ablationResult == nil && !isComparingJumpAhead {
                    preset = .utf8Order
                    schemaText = SchemaPreset.utf8Order.schema
                    instructionText = SchemaPreset.utf8Order.samplePrompt
                    runJumpAheadAblation()
                    runFailClosedCheck()
                }
            }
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

    private func runSingleExtraction() {
        let prompt = instructionText.trimmingCharacters(in: .whitespacesAndNewlines)
        let effective = prompt.isEmpty ? "按 Schema 提取严格 JSON。" : prompt
        let pages = pdfPages
        Task {
            if pages.count > 1 {
                var agg = RunTelemetry()
                var pageEntries: [String] = []
                var allValid = true
                var totalDecodeMs: Double = 0
                for (idx, pImg) in pages.enumerated() {
                    let pagePrompt = "\(effective) (第 \(idx + 1)/\(pages.count) 页)"
                    let res = await engine.runInference(
                        image: pImg,
                        prompt: pagePrompt,
                        jsonSchema: schemaText,
                        maxTokens: 160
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
                    agg.decodeMs = totalDecodeMs
                    agg.generatedTokens += res.telemetry.generatedTokens
                    agg.forwardSteps += res.telemetry.forwardSteps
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
                    maxTokens: 160
                )
                jsonResult = res.text
                telemetry = res.telemetry
            }
        }
    }

    private func runJumpAheadAblation() {
        let prompt = instructionText.trimmingCharacters(in: .whitespacesAndNewlines)
        let effective = prompt.isEmpty ? preset.samplePrompt : prompt
        let img = pdfPages.first ?? activeImage
        isComparingJumpAhead = true
        Task {
            let stdRes = await engine.runInference(
                image: img,
                prompt: effective,
                jsonSchema: schemaText,
                maxTokens: 160,
                streamToUI: false,
                jumpAheadOverride: false,
                temperatureOverride: 0.0
            )
            let jaRes = await engine.runInference(
                image: img,
                prompt: effective,
                jsonSchema: schemaText,
                maxTokens: 160,
                streamToUI: false,
                jumpAheadOverride: true,
                temperatureOverride: 0.0
            )
            jsonResult = jaRes.text
            telemetry = jaRes.telemetry
            ablationResult = JumpAheadAblationResult(
                standardMs: stdRes.telemetry.decodeMs,
                standardSteps: stdRes.telemetry.forwardSteps,
                standardTokens: stdRes.telemetry.generatedTokens,
                jumpMs: jaRes.telemetry.decodeMs,
                jumpSteps: jaRes.telemetry.forwardSteps,
                jumpTokens: jaRes.telemetry.generatedTokens,
                fastForwarded: jaRes.telemetry.jumpAheadTokens,
                decodeAllocs: jaRes.telemetry.decodeAllocs,
                isValidJSON: jaRes.telemetry.isValidJSON
            )
            isComparingJumpAhead = false
        }
    }

    private func runFailClosedCheck() {
        isTestingFailClosed = true
        Task {
            let r1 = await engine.probeFailClosedSchema(##"{"$ref":"#/$defs/x","$defs":{"x":{"type":"string"}}}"##)
            let r2 = await engine.probeFailClosedSchema(#"{"type":["string","number"]}"#)
            let ok = (r1.statusCode == -8 && r2.statusCode == -8)
            failClosedResult = FailClosedCheckResult(
                passed: ok,
                refStatusCode: r1.statusCode,
                unionStatusCode: r2.statusCode,
                detail: "$ref → \(r1.statusCode) · [\"string\",\"number\"] → \(r2.statusCode)，未支持约束严格拒绝，绝不静默退化为 {}"
            )
            isTestingFailClosed = false
        }
    }

    private func ablationBarRow(label: String, value: String, ratio: Double, tint: Color) -> some View {
        VStack(alignment: .leading, spacing: 5) {
            HStack {
                Text(label)
                    .font(AppType.caption)
                    .foregroundColor(AppColors.onSurface)
                Spacer()
                Text(value)
                    .font(Font.system(size: 12, weight: .semibold).monospacedDigit())
                    .foregroundColor(AppColors.onSurface)
            }
            AppRatioBar(ratio: ratio, tint: tint)
        }
    }

    private func modeLink(_ title: String, active: Bool, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Text(title)
                .font(Font.system(size: 12, weight: active ? .semibold : .regular))
                .foregroundColor(active ? AppColors.onSurface : AppColors.muted)
                .underline(active, color: AppColors.primary)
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

    private func parsedFields(_ raw: String) -> [(key: String, value: String)] {
        guard let d = raw.data(using: .utf8),
              let parsed = try? JSONSerialization.jsonObject(with: d) else {
            return []
        }
        func stringify(_ v: Any?) -> String {
            if v is NSNull { return "null" }
            if let b = v as? Bool { return b ? "true" : "false" }
            if let s = v as? String { return s }
            if let n = v as? NSNumber {
                if CFGetTypeID(n) == CFBooleanGetTypeID() {
                    return n.boolValue ? "true" : "false"
                }
                return n.stringValue
            }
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
                        rows.append((key: "第\(pageNum)页 · \(k)", value: stringify(sub[k])))
                    }
                } else if let val = item["data"] {
                    rows.append((key: "第\(pageNum)页", value: stringify(val)))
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
