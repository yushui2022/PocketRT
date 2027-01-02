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
        case .receipt:   return "支持 [\"string\",\"null\"] 与可选字段"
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

private enum BatchJobStatus: Equatable {
    case pending
    case running
    case done
    case failed
}

private struct BatchReceiptJob: Identifiable {
    let id = UUID()
    let label: String
    let image: UIImage
    var status: BatchJobStatus = .pending
    var rawJSON: String = ""
    var merchant: String = ""
    var total: Double? = nil
    var currency: String = "CNY"
    var paid: Bool? = nil
    var coupon: String = "null"
    var decodeMs: Double = 0
    var forwardSteps: UInt32 = 0
    var jumpAheadTokens: UInt32 = 0
    var dirtyRamMB: Double = 0
    var decodeAllocs: UInt64 = 0
    var isValidJSON: Bool = false
}

struct ReceiptExtractorView: View {
    @EnvironmentObject var engine: EngineManager
    @State private var selectedItems: [PhotosPickerItem] = []
    @State private var activeImage: UIImage?
    @State private var pdfPages: [UIImage] = []
    @State private var pdfFileName: String = ""
    @State private var showPdfImporter: Bool = false
    @State private var batchJobs: [BatchReceiptJob] = []
    @State private var isRunningBatch: Bool = false
    @State private var isExtractingSingle: Bool = false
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
        !engine.isRunning && !engine.isLoadingModel && !isComparingJumpAhead && !isRunningBatch &&
        engine.selectedModel != nil &&
        (!batchJobs.isEmpty || activeImage != nil || !pdfPages.isEmpty || !instructionText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
    }

    private var batchDoneCount: Int {
        batchJobs.filter { $0.status == .done || $0.status == .failed }.count
    }

    private var batchValidCount: Int {
        batchJobs.filter { $0.status == .done && $0.isValidJSON }.count
    }

    private var batchTotalAmount: Double {
        batchJobs.compactMap(\.total).reduce(0, +)
    }

    private var batchPeakDirtyMB: Double {
        max(engine.dirtyRamMB, batchJobs.map(\.dirtyRamMB).max() ?? 0)
    }

    private var batchTotalAllocs: UInt64 {
        batchJobs.reduce(0) { $0 + $1.decodeAllocs }
    }

    private var batchCSVReport: String {
        var lines = ["序号,来源,商户,实付总额,币种,支付状态,优惠券,耗时ms,前向步数,跳步tok,合法JSON"]
        func csvCell(_ s: String) -> String {
            let escaped = s.replacingOccurrences(of: "\"", with: "\"\"")
            return "\"\(escaped)\""
        }
        for (idx, job) in batchJobs.enumerated() {
            let totalStr = job.total.map { String(format: "%.2f", $0) } ?? ""
            let paidStr = job.paid.map { $0 ? "已支付" : "未支付" } ?? ""
            let row = [
                "\(idx + 1)",
                csvCell(job.label),
                csvCell(job.merchant),
                totalStr,
                csvCell(job.currency),
                csvCell(paidStr),
                csvCell(job.coupon),
                String(format: "%.1f", job.decodeMs),
                "\(job.forwardSteps)",
                "\(job.jumpAheadTokens)",
                job.isValidJSON ? "YES" : "NO"
            ].joined(separator: ",")
            lines.append(row)
        }
        return "\u{FEFF}" + lines.joined(separator: "\n")
    }

    var body: some View {
        NavigationStack {
            ScrollViewReader { proxy in
                ScrollView {
                    VStack(alignment: .leading, spacing: AppSpacing.s16) {
                        MSPageHeader(
                            title: "结构化提取",
                            subtitle: "跳步状态机 · 跨 BPE UTF-8 · Fail-Closed"
                        ) {
                            MSButton(
                                title: showRawSchemaEditor ? "收起 Schema" : "Schema",
                                icon: "curlybraces",
                                variant: showRawSchemaEditor ? .primary : .secondary,
                                size: .xs
                            ) {
                                withAnimation(.easeOut(duration: 0.14)) { showRawSchemaEditor.toggle() }
                            }
                        }

                        // Preset Filter Tab Bar (reuses MSFilterTabBar)
                        MSFilterTabBar(
                            items: SchemaPreset.allCases.map { MSFilterTabItem(value: $0, title: $0.title, count: nil) },
                            selection: $preset
                        ) { next in
                            schemaText = next.schema
                            if activeImage == nil && pdfPages.isEmpty {
                                instructionText = next.samplePrompt
                            }
                            if next == .custom { showRawSchemaEditor = true }
                        }

                        if showRawSchemaEditor {
                            MSPanel(title: "JSON Schema 约束定义", subtitle: preset.subtitle, icon: "curlybraces", contentPadding: 12) {
                                TextField("JSON Schema", text: $schemaText, axis: .vertical)
                                    .font(AppType.mono)
                                    .foregroundColor(AppColors.onSurface)
                                    .lineLimit(3...8)
                            }
                        }

                        // Unified Input Workbench Panel (reuses MSPanel + MSButton)
                        MSPanel(
                            title: "\(preset.title)输入工作台",
                            subtitle: preset.subtitle,
                            icon: "doc.text.magnifyingglass",
                            contentPadding: 0
                        ) {
                            MSButton(title: "重置", icon: "arrow.counterclockwise", variant: .ghost, size: .xs) {
                                instructionText = preset.samplePrompt
                            }
                        } content: {
                            VStack(alignment: .leading, spacing: 0) {
                                // Integrated Source Bar (multi-photo up to 10 + PDF + 3-receipt offline batch)
                                ScrollView(.horizontal, showsIndicators: false) {
                                    HStack(spacing: 8) {
                                        PhotosPicker(selection: $selectedItems, maxSelectionCount: 10, matching: .images) {
                                            HStack(spacing: 4) {
                                                Image(systemName: "photo.on.rectangle").font(.system(size: 11, weight: .medium))
                                                Text("多选图片").font(Font.system(size: 11.5, weight: .medium))
                                            }
                                            .foregroundColor(AppColors.onSurface)
                                            .padding(.horizontal, 9)
                                            .frame(height: 28)
                                            .background(AppColors.surface)
                                            .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
                                            .overlay(
                                                RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous)
                                                    .stroke(AppColors.outline, lineWidth: 1)
                                            )
                                        }

                                        MSButton(title: "PDF", icon: "doc", variant: .secondary, size: .xs) {
                                            showPdfImporter = true
                                        }

                                        MSButton(title: "批量 3 张票据", icon: "rectangle.stack", variant: .secondary, size: .xs) {
                                            loadOfflineBatchReceipts()
                                        }

                                        MSButton(title: "单张小票", icon: "doc.viewfinder", variant: .secondary, size: .xs) {
                                            batchJobs.removeAll()
                                            pdfPages.removeAll()
                                            pdfFileName = ""
                                            activeImage = AppOfflineSampleImage.cafeReceipt.render()
                                            preset = .receipt
                                            schemaText = SchemaPreset.receipt.schema
                                            instructionText = "读取图中的消费小票，按 JSON Schema 提取商户名、总额、币种、支付状态和优惠券（无优惠券填 null）。"
                                        }
                                    }
                                    .padding(.horizontal, 12)
                                    .padding(.vertical, 9)
                                }
                                .background(AppColors.surfaceSubtle)

                                MSDivider()

                                if batchJobs.isEmpty, let img = pdfPages.first ?? activeImage {
                                    VStack(alignment: .leading, spacing: 8) {
                                        ZStack(alignment: .topTrailing) {
                                            Image(uiImage: img)
                                                .resizable()
                                                .scaledToFit()
                                                .frame(maxWidth: .infinity)
                                                .frame(height: 156)
                                                .background(AppColors.surfaceSubtle)
                                            MSButton(title: "移除", icon: "xmark", variant: .secondary, size: .xs) {
                                                activeImage = nil
                                                pdfPages.removeAll()
                                                pdfFileName = ""
                                            }
                                            .padding(8)
                                        }
                                        if !pdfPages.isEmpty {
                                            MSBadge(text: "PDF · \(pdfPages.count) 页 · \(pdfFileName)", tone: .accent)
                                                .padding(.horizontal, 12)
                                        } else if let m = engine.selectedModel, !m.isMultimodal {
                                            MSBadge(text: "当前模型为纯文本，识图请切至 VLM", tone: .warn, icon: "exclamationmark.triangle")
                                                .padding(.horizontal, 12)
                                        }
                                    }
                                    .padding(.bottom, 8)
                                    MSDivider()
                                }

                                TextField("粘贴待解析文本，或输入识图提取指令...", text: $instructionText, axis: .vertical)
                                    .font(AppType.body)
                                    .foregroundColor(AppColors.onSurface)
                                    .lineSpacing(3)
                                    .lineLimit(3...6)
                                    .padding(14)

                                MSDivider()

                                // Unified Action Footer Bar inside Panel
                                VStack(spacing: 8) {
                                    HStack(spacing: 8) {
                                        MSButton(
                                            title: !batchJobs.isEmpty
                                                ? (isRunningBatch ? "批量提取中 (\(batchDoneCount)/\(batchJobs.count))..." : "开始批量提取 (\(batchJobs.count) 张)")
                                                : (engine.isLoadingModel ? "模型加载中..." : (engine.isRunning && !isComparingJumpAhead ? "提取中..." : "提取结构化 JSON")),
                                            icon: !batchJobs.isEmpty ? "rectangle.stack.fill" : "sparkles",
                                            variant: .primary,
                                            size: .md,
                                            isLoading: engine.isLoadingModel || isRunningBatch || (engine.isRunning && !isComparingJumpAhead),
                                            disabled: !canRun,
                                            fullWidth: true
                                        ) {
                                            if !batchJobs.isEmpty {
                                                runBatchQueueExtraction()
                                            } else {
                                                runSingleExtraction()
                                            }
                                        }

                                        if engine.isRunning || isRunningBatch {
                                            MSButton(title: "取消", variant: .danger, size: .md) {
                                                engine.cancelActive()
                                                isRunningBatch = false
                                            }
                                        }
                                    }

                                    HStack(spacing: 8) {
                                        MSButton(
                                            title: isComparingJumpAhead ? "同场实测中..." : "对比跳步 vs 逐词",
                                            icon: "bolt.fill",
                                            variant: .secondary,
                                            size: .sm,
                                            isLoading: isComparingJumpAhead,
                                            disabled: !canRun || pdfPages.count > 1 || !batchJobs.isEmpty,
                                            fullWidth: true
                                        ) {
                                            runJumpAheadAblation()
                                        }

                                        MSButton(
                                            title: "Fail-Closed 拦截",
                                            icon: "shield.lefthalf.filled",
                                            variant: .secondary,
                                            size: .sm,
                                            isLoading: isTestingFailClosed,
                                            disabled: engine.isRunning || isTestingFailClosed || engine.selectedModel == nil,
                                            fullWidth: true
                                        ) {
                                            runFailClosedCheck()
                                        }
                                    }
                                }
                                .padding(12)
                                .background(AppColors.surfaceSubtle.opacity(0.65))
                            }
                        }

                        // Batch Receipt / Multi-Page PDF Queue + Live CSV Export (reuses MSQuotaBarCard + MSPanel + MSDataRow)
                        if !batchJobs.isEmpty {
                            batchQueueSection
                                .id("batch_queue_card")
                        }

                        // Native Swift Charts Jump-Ahead Ablation Panel (reuses MSPanel + MSCompareBarChart + MSBreakdownGrid)
                        if let ab = ablationResult {
                            MSPanel(
                                title: "跳步状态机 vs 标准逐词",
                                subtitle: "同模型同 Schema 现场运行对比",
                                icon: "chart.bar.xaxis",
                                iconTone: .accent
                            ) {
                                MSBadge(text: String(format: "%.2f× 提速", ab.wallSpeedup), tone: .ok, dot: true)
                            } content: {
                                VStack(alignment: .leading, spacing: 14) {
                                    MSCompareBarChart(
                                        items: [
                                            MSBarDatum(
                                                label: "PocketRT 跳步",
                                                value: ab.jumpMs,
                                                displayValue: String(format: "%.1f ms · %u 步", ab.jumpMs, ab.jumpSteps),
                                                color: AppColors.chartPrimary
                                            ),
                                            MSBarDatum(
                                                label: "标准逐词约束",
                                                value: ab.standardMs,
                                                displayValue: String(format: "%.1f ms · %u 步", ab.standardMs, ab.standardSteps),
                                                color: AppColors.chartSecondary
                                            )
                                        ],
                                        unit: "ms"
                                    )

                                    MSDivider()

                                    MSBreakdownGrid(items: [
                                        MSBreakdownItem(
                                            label: "墙钟加速比",
                                            value: String(format: "%.2f×", ab.wallSpeedup),
                                            sub: "端到端耗时",
                                            color: AppColors.chartPrimary
                                        ),
                                        MSBreakdownItem(
                                            label: "步数削减",
                                            value: String(format: "-%.0f%%", max(0, ab.stepReductionPct)),
                                            sub: "\(ab.standardSteps) → \(ab.jumpSteps) 步",
                                            color: AppColors.chartEmerald
                                        ),
                                        MSBreakdownItem(
                                            label: "跳步 / 堆分配",
                                            value: "+\(ab.fastForwarded) tok",
                                            sub: "Allocs \(ab.decodeAllocs)",
                                            color: AppColors.chartAmber
                                        )
                                    ], columns: 3)
                                }
                            }
                            .id("ablation_card")
                        }

                        // Moltskin Side-Agent Approval/Contract Card for Fail-Closed Verification
                        if let fc = failClosedResult {
                            MSApprovalCard(
                                title: "Fail-Closed 安全契约验证",
                                subtitle: "遇到未支持 JSON Schema 关键字必须立刻拒绝，绝不静默退化",
                                badgeText: fc.passed ? "拦截通过 (-8)" : "异常",
                                badgeTone: fc.passed ? .ok : .danger,
                                footerNote: "错误码 PRT_ERR_SCHEMA_INVALID (-8)"
                            ) {
                                MSExecutionTrace(steps: [
                                    MSExecutionStep(title: "探测未支持关键字 ($ref / 多类型联合)", detail: fc.detail, status: fc.passed ? .done : .failed)
                                ])
                            } footerActions: {
                                MSButton(title: "重测", icon: "arrow.clockwise", variant: .secondary, size: .xs) {
                                    runFailClosedCheck()
                                }
                            }
                        }

                        // Extracted Output Panel (reuses MSPanel + MSSegmentedControl + MSMetricRow)
                        let activeRaw = !jsonResult.isEmpty ? jsonResult : (isExtractingSingle ? engine.streamedText : "")
                        if !activeRaw.isEmpty {
                            let fields = parsedFields(activeRaw)
                            MSPanel(
                                title: "结构化提取结果",
                                subtitle: String(format: "%.1f ms · %u 步前向 · 脏内存 %.1f MB",
                                                 telemetry.decodeMs, telemetry.forwardSteps, telemetry.dirtyRamMB),
                                icon: "checkmark.seal",
                                iconTone: telemetry.isValidJSON ? .ok : .neutral
                            ) {
                                MSButton(title: copiedJSON ? "已复制" : "复制", icon: copiedJSON ? "checkmark" : "doc.on.doc", variant: .secondary, size: .xs) {
                                    UIPasteboard.general.string = prettyJSON(activeRaw)
                                    copiedJSON = true
                                    DispatchQueue.main.asyncAfter(deadline: .now() + 1.4) { copiedJSON = false }
                                }
                            } content: {
                                VStack(alignment: .leading, spacing: 10) {
                                    HStack(spacing: 6) {
                                        MSBadge(
                                            text: telemetry.isValidJSON ? "合法 JSON" : (engine.isRunning ? "流式生成中" : "原始输出"),
                                            tone: telemetry.isValidJSON ? .ok : .neutral,
                                            dot: true
                                        )
                                        if telemetry.jumpAheadTokens > 0 {
                                            MSBadge(text: "跳步 +\(telemetry.jumpAheadTokens)", tone: .accent)
                                        }
                                        Spacer(minLength: 4)
                                        if !fields.isEmpty {
                                            MSSegmentedControl(
                                                items: [("字段", 0), ("JSON", 1)],
                                                selection: $outputTab,
                                                compact: true
                                            )
                                        }
                                    }

                                    MSDivider()

                                    if outputTab == 0 && !fields.isEmpty {
                                        VStack(spacing: 0) {
                                            ForEach(Array(fields.enumerated()), id: \.offset) { idx, pair in
                                                MSMetricRow(
                                                    label: pair.key,
                                                    value: pair.value,
                                                    valueColor: pair.value == "null" ? AppColors.muted : AppColors.onSurface,
                                                    showDivider: idx < fields.count - 1
                                                )
                                            }
                                        }
                                    } else {
                                        Text(prettyJSON(activeRaw))
                                            .font(AppType.mono)
                                            .foregroundColor(AppColors.onSurface)
                                            .textSelection(.enabled)
                                            .padding(10)
                                            .frame(maxWidth: .infinity, alignment: .leading)
                                            .background(AppColors.surfaceSubtle)
                                            .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
                                            .overlay(
                                                RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous)
                                                    .stroke(AppColors.outlineSoft, lineWidth: 1)
                                            )
                                    }
                                }
                            }
                            .id("extracted_output_card")
                        }

                        // Execution Options Panel (Moltskin Settings Panel pattern)
                        MSPanel(title: "推理选项", subtitle: "控制视觉卸载与跳步状态机开关", icon: "slider.horizontal.3", contentPadding: 4) {
                            VStack(spacing: 0) {
                                Toggle("CoreML ANE 视觉加速", isOn: $engine.useANE)
                                    .font(AppType.label)
                                    .foregroundColor(AppColors.onSurface)
                                    .tint(AppColors.primary)
                                    .padding(.horizontal, 12)
                                    .frame(minHeight: 44)
                                MSDivider().padding(.horizontal, 12)
                                Toggle("Jump-Ahead 跳步状态机", isOn: $engine.useJumpAhead)
                                    .font(AppType.label)
                                    .foregroundColor(AppColors.onSurface)
                                    .tint(AppColors.primary)
                                    .padding(.horizontal, 12)
                                    .frame(minHeight: 44)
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
                        withAnimation(.easeOut(duration: 0.25)) {
                            proxy.scrollTo(batchJobs.isEmpty ? "extracted_output_card" : "batch_queue_card", anchor: .top)
                        }
                    }
                }
            }
            .toolbar(.hidden, for: .navigationBar)
            .onAppear {
                let args = ProcessInfo.processInfo.arguments
                if args.contains("--autorun-batch") && batchJobs.isEmpty && !isRunningBatch {
                    loadOfflineBatchReceipts()
                    runBatchQueueExtraction()
                } else if args.contains("--autorun-ablation") && ablationResult == nil && !isComparingJumpAhead {
                    preset = .utf8Order
                    schemaText = SchemaPreset.utf8Order.schema
                    instructionText = SchemaPreset.utf8Order.samplePrompt
                    runJumpAheadAblation()
                    runFailClosedCheck()
                }
            }
            .onChange(of: selectedItems) { items in
                guard !items.isEmpty else { return }
                Task {
                    var loaded: [(String, UIImage)] = []
                    for (idx, item) in items.enumerated() {
                        if let data = try? await item.loadTransferable(type: Data.self),
                           let img = UIImage(data: data) {
                            loaded.append(("相册票据 #\(idx + 1)", img))
                        }
                    }
                    selectedItems.removeAll()
                    guard !loaded.isEmpty else { return }
                    pdfPages.removeAll()
                    pdfFileName = ""
                    if loaded.count == 1 {
                        batchJobs.removeAll()
                        activeImage = loaded[0].1
                    } else {
                        activeImage = nil
                        preset = .receipt
                        schemaText = SchemaPreset.receipt.schema
                        instructionText = "读取图中的消费票据，按 JSON Schema 提取商户名、实付总额、币种、支付状态和优惠券（无优惠券填 null）。"
                        batchJobs = loaded.map { BatchReceiptJob(label: $0.0, image: $0.1) }
                    }
                }
            }
            .fileImporter(isPresented: $showPdfImporter, allowedContentTypes: [.pdf]) { res in
                if case let .success(url) = res {
                    let rendered = Self.rasterizePDF(url: url, maxPages: 8)
                    if !rendered.isEmpty {
                        pdfPages = rendered
                        pdfFileName = url.lastPathComponent
                        if rendered.count > 1 {
                            activeImage = nil
                            batchJobs = rendered.enumerated().map { idx, img in
                                BatchReceiptJob(label: "\(url.lastPathComponent) · 第 \(idx + 1) 页", image: img)
                            }
                        } else {
                            batchJobs.removeAll()
                            activeImage = rendered.first
                        }
                    }
                }
            }
        }
    }

    @ViewBuilder
    private var batchQueueSection: some View {
        let totalCount = max(1, batchJobs.count)
        let doneRatio = Double(batchDoneCount) / Double(totalCount)
        let dirtyRatio = min(1.0, batchPeakDirtyMB / max(1.0, engine.budgetMB))

        VStack(alignment: .leading, spacing: 12) {
            MSQuotaBarCard(items: [
                MSQuotaItem(
                    label: "批量提取进度",
                    value: "\(batchDoneCount)",
                    denominator: "/ \(batchJobs.count) 张",
                    meta: batchValidCount > 0 ? "\(batchValidCount) 合法" : "待执行",
                    ratio: doneRatio,
                    tone: batchDoneCount == batchJobs.count ? .ok : .accent
                ),
                MSQuotaItem(
                    label: "累计报销金额",
                    value: batchTotalAmount > 0 ? String(format: "%.2f", batchTotalAmount) : "—",
                    denominator: batchTotalAmount > 0 ? "CNY" : nil,
                    meta: "Allocs \(batchTotalAllocs)",
                    tone: .ok
                ),
                MSQuotaItem(
                    label: "峰值脏内存",
                    value: String(format: "%.0f", batchPeakDirtyMB),
                    denominator: String(format: "/ %.0f MB", engine.budgetMB),
                    meta: String(format: "%.0f%%", min(100, dirtyRatio * 100)),
                    ratio: dirtyRatio,
                    tone: batchPeakDirtyMB < engine.budgetMB ? .ok : .danger
                ),
                MSQuotaItem(
                    label: "核心库网络",
                    value: "0",
                    denominator: "请求",
                    meta: "100% 离线",
                    tone: .neutral
                )
            ], columns: 2)

            MSPanel(
                title: "票据批量处理队列",
                subtitle: (engine.selectedModel?.isMultimodal ?? false)
                    ? "本地 VLM + 跳步状态机队列 · 0 堆分配"
                    : "请切换多模态模型（如 LFM2.5-VL）以识图提取",
                icon: "rectangle.stack",
                iconTone: .accent,
                contentPadding: 0
            ) {
                HStack(spacing: 6) {
                    if batchDoneCount > 0 {
                        ShareLink(item: batchCSVReport) {
                            HStack(spacing: 4) {
                                Image(systemName: "tablecells")
                                    .font(.system(size: 11, weight: .medium))
                                Text("导出 CSV")
                                    .font(Font.system(size: 11.5, weight: .medium))
                            }
                            .foregroundColor(AppColors.onSurface)
                            .padding(.horizontal, 9)
                            .frame(height: 28)
                            .background(AppColors.surfaceSubtle)
                            .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
                            .overlay(
                                RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous)
                                    .stroke(AppColors.outline, lineWidth: 1)
                            )
                        }
                    }
                    MSButton(title: "清空", variant: .ghost, size: .xs, disabled: isRunningBatch) {
                        batchJobs.removeAll()
                    }
                }
            } content: {
                VStack(spacing: 0) {
                    ForEach(Array(batchJobs.enumerated()), id: \.element.id) { idx, job in
                        HStack(spacing: 10) {
                            Image(uiImage: job.image)
                                .resizable()
                                .scaledToFill()
                                .frame(width: 40, height: 48)
                                .clipShape(RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous))
                                .overlay(
                                    RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous)
                                        .stroke(AppColors.outline, lineWidth: 1)
                                )

                            VStack(alignment: .leading, spacing: 3) {
                                HStack(spacing: 6) {
                                    Text(job.merchant.isEmpty ? job.label : job.merchant)
                                        .font(Font.system(size: 13.5, weight: .semibold))
                                        .foregroundColor(AppColors.onSurface)
                                        .lineLimit(1)
                                    batchStatusBadge(job)
                                }
                                if job.status == .done {
                                    Text(String(format: "%@ · %.0f ms · %u 步 · 跳步 +%u · 优惠券 %@",
                                                job.label, job.decodeMs, job.forwardSteps, job.jumpAheadTokens, job.coupon))
                                        .font(AppType.micro)
                                        .foregroundColor(AppColors.muted)
                                        .lineLimit(1)
                                } else {
                                    Text(job.status == .running ? "正在离线 ViT 编码与 Jump-Ahead 提取..." : "等待进入队列 · Jump-Ahead JSON")
                                        .font(AppType.caption)
                                        .foregroundColor(AppColors.muted)
                                        .lineLimit(1)
                                }
                            }

                            Spacer(minLength: 6)

                            if let amt = job.total {
                                Text(String(format: "%@ %.2f", job.currency, amt))
                                    .font(AppType.numeric)
                                    .foregroundColor(AppColors.onSurface)
                            } else if job.status == .running {
                                ProgressView().controlSize(.small)
                            }
                        }
                        .padding(.horizontal, 14)
                        .padding(.vertical, 10)
                        .overlay(alignment: .bottom) {
                            if idx < batchJobs.count - 1 { MSDivider() }
                        }
                    }
                }
            }
        }
    }

    private func batchStatusBadge(_ job: BatchReceiptJob) -> some View {
        switch job.status {
        case .pending:
            return MSBadge(text: "排队中", tone: .neutral)
        case .running:
            return MSBadge(text: "提取中", tone: .accent, dot: true)
        case .done:
            return MSBadge(text: job.isValidJSON ? "合法 JSON" : "已提取", tone: job.isValidJSON ? .ok : .warn, dot: true)
        case .failed:
            return MSBadge(text: "失败", tone: .danger, dot: true)
        }
    }

    private func loadOfflineBatchReceipts() {
        pdfPages.removeAll()
        pdfFileName = ""
        activeImage = nil
        preset = .receipt
        schemaText = SchemaPreset.receipt.schema
        instructionText = "读取图中的消费票据，按 JSON Schema 提取商户名、实付总额、币种、支付状态和优惠券（无优惠券填 null）。"
        batchJobs = AppOfflineSampleImage.batchReceipts.map { sample in
            BatchReceiptJob(label: sample.fileLabel, image: sample.render())
        }
    }

    private func runBatchQueueExtraction() {
        guard !batchJobs.isEmpty, !isRunningBatch else { return }
        isRunningBatch = true
        let prompt = instructionText.trimmingCharacters(in: .whitespacesAndNewlines)
        let effective = prompt.isEmpty ? "按 JSON Schema 提取票据商户、总额、币种与支付状态。" : prompt

        Task {
            var jsonArrayItems: [String] = []
            var agg = RunTelemetry()
            var allValid = true
            for idx in batchJobs.indices {
                guard isRunningBatch else { break }
                batchJobs[idx].status = .running
                let res = await engine.runInference(
                    image: batchJobs[idx].image,
                    prompt: effective,
                    jsonSchema: schemaText,
                    maxTokens: 160,
                    streamToUI: false
                )
                if engine.statusLine.contains("Cancelled") {
                    batchJobs[idx].status = .pending
                    break
                }
                let raw = res.text.trimmingCharacters(in: .whitespacesAndNewlines)
                batchJobs[idx].rawJSON = raw
                batchJobs[idx].decodeMs = res.telemetry.decodeMs
                batchJobs[idx].forwardSteps = res.telemetry.forwardSteps
                batchJobs[idx].jumpAheadTokens = res.telemetry.jumpAheadTokens
                batchJobs[idx].dirtyRamMB = max(res.telemetry.dirtyRamMB, engine.dirtyRamMB)
                batchJobs[idx].decodeAllocs = res.telemetry.decodeAllocs
                batchJobs[idx].isValidJSON = res.telemetry.isValidJSON

                agg.visionEncodeMs += res.telemetry.visionEncodeMs
                agg.prefillMs += res.telemetry.prefillMs
                agg.decodeMs += res.telemetry.decodeMs
                agg.generatedTokens += res.telemetry.generatedTokens
                agg.forwardSteps += res.telemetry.forwardSteps
                agg.jumpAheadTokens += res.telemetry.jumpAheadTokens
                agg.dirtyRamMB = max(agg.dirtyRamMB, batchJobs[idx].dirtyRamMB)
                agg.decodeAllocs += res.telemetry.decodeAllocs
                agg.usedANE = res.telemetry.usedANE
                if !res.telemetry.isValidJSON { allValid = false }

                if let d = raw.data(using: .utf8),
                   let obj = (try? JSONSerialization.jsonObject(with: d)) as? [String: Any] {
                    batchJobs[idx].merchant = (obj["merchant"] as? String) ?? (obj["shop"] as? String) ?? batchJobs[idx].label
                    if let n = obj["total"] as? NSNumber {
                        batchJobs[idx].total = n.doubleValue
                    } else if let n = obj["amount"] as? NSNumber {
                        batchJobs[idx].total = n.doubleValue
                    }
                    if let cur = obj["currency"] as? String, !cur.isEmpty {
                        batchJobs[idx].currency = cur
                    }
                    if let paid = obj["paid"] as? Bool {
                        batchJobs[idx].paid = paid
                    }
                    if let c = obj["coupon"] as? String {
                        batchJobs[idx].coupon = c
                    } else {
                        batchJobs[idx].coupon = "null"
                    }
                    batchJobs[idx].status = .done
                    jsonArrayItems.append(raw)
                } else {
                    allValid = false
                    batchJobs[idx].status = raw.isEmpty ? .failed : .done
                }
            }
            if !jsonArrayItems.isEmpty {
                agg.isValidJSON = allValid
                telemetry = agg
                jsonResult = "[\n" + jsonArrayItems.joined(separator: ",\n") + "\n]"
            }
            isRunningBatch = false
        }
    }

    private func runSingleExtraction() {
        let prompt = instructionText.trimmingCharacters(in: .whitespacesAndNewlines)
        let effective = prompt.isEmpty ? "按 Schema 提取严格 JSON。" : prompt
        let pages = pdfPages
        isExtractingSingle = true
        jsonResult = ""
        Task {
            defer { isExtractingSingle = false }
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
