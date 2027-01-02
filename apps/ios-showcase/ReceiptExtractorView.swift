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
        case .receipt:   return "演示可空字段 [\"string\",\"null\"] 与非 required 可选字段省略"
        case .utf8Order: return "演示跨 BPE 流式 UTF-8（生僻汉字 + 4 字节 Emoji）与按码点 maxLength"
        case .travel:    return "演示数值范围 minimum + 字符串枚举 enum 强约束"
        case .contact:   return "演示多字段名片结构化抽取（零堆分配）"
        case .custom:    return "自由编辑 JSON Schema（未支持关键字将 Fail-Closed 拦截）"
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
    @State private var outputTab: Int = 0 // 0=字段表, 1=原始 JSON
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
                VStack(alignment: .leading, spacing: AppSpacing.s16) {
                    // Header
                    HStack(alignment: .top, spacing: AppSpacing.s8) {
                        VStack(alignment: .leading, spacing: AppSpacing.s4) {
                            Text("结构化 JSON 提取")
                                .font(AppType.headline)
                                .foregroundColor(AppColors.onSurface)
                            Text("Jump-Ahead 跳步状态机 · 跨 BPE UTF-8 · 可空/可选字段 · Fail-Closed")
                                .font(AppType.caption)
                                .foregroundColor(AppColors.onSurfaceVariant)
                        }
                        Spacer(minLength: AppSpacing.s4)
                        AppTag(text: "0 堆分配", fg: AppColors.success, bg: AppColors.successContainer)
                    }

                    // Source Card
                    AppCard {
                        VStack(alignment: .leading, spacing: AppSpacing.s12) {
                            HStack {
                                Text("输入源（图片 / 多页 PDF / 文本）")
                                    .font(AppType.label)
                                    .foregroundColor(AppColors.onSurface)
                                Spacer()
                                Button("填入示例") {
                                    instructionText = preset.samplePrompt
                                }
                                .font(AppType.caption)
                                .foregroundColor(AppColors.primary)
                            }

                            if let img = pdfPages.first ?? activeImage {
                                VStack(alignment: .leading, spacing: AppSpacing.s8) {
                                    ZStack(alignment: .topTrailing) {
                                        Image(uiImage: img)
                                            .resizable()
                                            .scaledToFit()
                                            .frame(maxWidth: .infinity)
                                            .frame(height: 170)
                                            .background(AppColors.bg)
                                            .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
                                            .overlay(
                                                RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous)
                                                    .stroke(AppColors.outline, lineWidth: 1)
                                            )
                                        Button("移除") {
                                            activeImage = nil
                                            pdfPages.removeAll()
                                            pdfFileName = ""
                                        }
                                        .buttonStyle(AppButtonStyle(.outlined))
                                        .padding(AppSpacing.s8)
                                    }
                                    if !pdfPages.isEmpty {
                                        AppTag(
                                            text: "PDF 共 \(pdfPages.count) 页 · \(pdfFileName)",
                                            fg: AppColors.primary,
                                            bg: AppColors.primaryContainer
                                        )
                                    } else if let m = engine.selectedModel, !m.isMultimodal {
                                        AppTag(
                                            text: "当前模型为纯文本模型，请切换多模态模型（如 LFM2.5-VL / Qwen3-VL）识图",
                                            fg: AppColors.warning,
                                            bg: AppColors.warningContainer
                                        )
                                    }
                                }
                            } else {
                                HStack(spacing: AppSpacing.s8) {
                                    PhotosPicker(selection: $selectedItem, matching: .images) {
                                        HStack(spacing: AppSpacing.s4) {
                                            Image(systemName: "photo")
                                                .font(.system(size: 12, weight: .medium))
                                            Text("选图")
                                                .font(AppType.caption)
                                        }
                                        .foregroundColor(AppColors.onSurface)
                                        .frame(maxWidth: .infinity)
                                        .frame(height: 38)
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
                                        HStack(spacing: AppSpacing.s4) {
                                            Image(systemName: "doc.richtext")
                                                .font(.system(size: 12, weight: .medium))
                                            Text("导入 PDF")
                                                .font(AppType.caption)
                                        }
                                        .foregroundColor(AppColors.onSurface)
                                        .frame(maxWidth: .infinity)
                                        .frame(height: 38)
                                        .background(AppColors.bg)
                                        .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
                                        .overlay(
                                            RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous)
                                                .stroke(AppColors.outlineStrong, lineWidth: 1)
                                        )
                                    }

                                    Button {
                                        pdfPages.removeAll()
                                        pdfFileName = ""
                                        activeImage = AppOfflineSampleImage.cafeReceipt.render()
                                        preset = .receipt
                                        schemaText = SchemaPreset.receipt.schema
                                        instructionText = "请读取图中的消费小票，按 JSON Schema 提取商户名、总额、币种、支付状态和优惠券（无优惠券填 null）。"
                                    } label: {
                                        HStack(spacing: AppSpacing.s4) {
                                            Image(systemName: "wand.and.stars")
                                                .font(.system(size: 12, weight: .medium))
                                            Text("生成测试票据")
                                                .font(AppType.caption)
                                        }
                                        .foregroundColor(AppColors.primary)
                                        .frame(maxWidth: .infinity)
                                        .frame(height: 38)
                                        .background(AppColors.primaryContainer)
                                        .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
                                        .overlay(
                                            RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous)
                                                .stroke(AppColors.primary.opacity(0.35), lineWidth: 1)
                                        )
                                    }
                                }
                            }

                            AppDivider()

                            VStack(alignment: .leading, spacing: AppSpacing.s8) {
                                Text("提取文本或指令")
                                    .font(AppType.label)
                                    .foregroundColor(AppColors.onSurface)
                                TextField("粘贴待解析文本，或输入识图提取指令...", text: $instructionText, axis: .vertical)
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

                    // Schema Preset Card
                    VStack(alignment: .leading, spacing: 0) {
                        HStack {
                            AppSectionHeader(title: "目标 JSON Schema（支持可空/可选/UTF-8 码点）")
                            Spacer()
                            Button(showRawSchemaEditor ? "收起 Schema" : "查看 Schema") {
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
                                                if activeImage == nil && pdfPages.isEmpty {
                                                    instructionText = p.samplePrompt
                                                }
                                                if p == .custom { showRawSchemaEditor = true }
                                            }
                                        } label: {
                                            Text(p.title)
                                                .font(Font.system(size: 12, weight: .medium))
                                                .foregroundColor(isSel ? AppColors.onSurface : AppColors.onSurfaceVariant)
                                                .lineLimit(1)
                                                .minimumScaleFactor(0.85)
                                                .frame(maxWidth: .infinity)
                                                .frame(height: 34)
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

                                Text(preset.subtitle)
                                    .font(AppType.caption)
                                    .foregroundColor(AppColors.onSurfaceVariant)

                                if showRawSchemaEditor {
                                    TextField("JSON Schema", text: $schemaText, axis: .vertical)
                                        .font(.system(size: 12, weight: .regular, design: .monospaced))
                                        .foregroundColor(AppColors.onSurface)
                                        .lineLimit(3...7)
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

                    // Primary CTA + Live Jump-Ahead Ablation Button
                    VStack(spacing: AppSpacing.s8) {
                        HStack(spacing: AppSpacing.s8) {
                            Button {
                                runSingleExtraction()
                            } label: {
                                HStack(spacing: AppSpacing.s8) {
                                    if engine.isLoadingModel || (engine.isRunning && !isComparingJumpAhead) {
                                        ProgressView().controlSize(.small).tint(AppColors.onPrimary)
                                    }
                                    Text(engine.isLoadingModel ? "模型加载中..." : (engine.isRunning && !isComparingJumpAhead ? "正在提取..." : "提取结构化 JSON"))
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

                        // Killer Demo Row: Live Jump-Ahead Ablation + Fail-Closed Contract Check
                        HStack(spacing: AppSpacing.s8) {
                            Button {
                                runJumpAheadAblation()
                            } label: {
                                HStack(spacing: AppSpacing.s4) {
                                    if isComparingJumpAhead {
                                        ProgressView().controlSize(.small).tint(AppColors.primary)
                                    } else {
                                        Image(systemName: "bolt.fill")
                                            .font(.system(size: 12, weight: .semibold))
                                    }
                                    Text(isComparingJumpAhead ? "同场实测中..." : "实测跳步 vs 逐词")
                                        .font(AppType.caption)
                                        .lineLimit(1)
                                }
                                .foregroundColor(AppColors.primary)
                                .frame(maxWidth: .infinity)
                                .frame(height: 40)
                                .background(AppColors.primaryContainer)
                                .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
                                .overlay(
                                    RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous)
                                        .stroke(AppColors.primary.opacity(0.35), lineWidth: 1)
                                )
                            }
                            .disabled(!canRun || pdfPages.count > 1)
                            .opacity((!canRun || pdfPages.count > 1) ? 0.5 : 1.0)

                            Button {
                                runFailClosedCheck()
                            } label: {
                                HStack(spacing: AppSpacing.s4) {
                                    if isTestingFailClosed {
                                        ProgressView().controlSize(.small).tint(AppColors.onSurface)
                                    } else {
                                        Image(systemName: "checkmark.shield")
                                            .font(.system(size: 12, weight: .medium))
                                    }
                                    Text("测 Fail-Closed 拦截")
                                        .font(AppType.caption)
                                        .lineLimit(1)
                                }
                                .foregroundColor(AppColors.onSurface)
                                .frame(maxWidth: .infinity)
                                .frame(height: 40)
                                .background(AppColors.surface)
                                .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
                                .overlay(
                                    RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous)
                                        .stroke(AppColors.outlineStrong, lineWidth: 1)
                                )
                            }
                            .disabled(engine.isRunning || isTestingFailClosed || engine.selectedModel == nil)
                            .opacity((engine.isRunning || isTestingFailClosed || engine.selectedModel == nil) ? 0.5 : 1.0)
                        }
                    }

                    // Live Jump-Ahead Ablation Comparison Card
                    if let ab = ablationResult {
                        VStack(alignment: .leading, spacing: 0) {
                            AppSectionHeader(title: "现场实测 · 逐词解码 vs PocketRT 跳步 FSM")
                            AppCard {
                                VStack(alignment: .leading, spacing: AppSpacing.s12) {
                                    HStack(alignment: .firstTextBaseline) {
                                        VStack(alignment: .leading, spacing: 2) {
                                            Text(String(format: "墙钟提速 %.2f×", ab.wallSpeedup))
                                                .font(AppType.headline)
                                                .foregroundColor(AppColors.primary)
                                            Text(String(format: "前向计算步数减少 %.0f%%（%u → %u 步）",
                                                        max(0, ab.stepReductionPct), ab.standardSteps, ab.jumpSteps))
                                                .font(Font.system(size: 12, weight: .regular).monospacedDigit())
                                                .foregroundColor(AppColors.onSurfaceVariant)
                                        }
                                        Spacer()
                                        AppTag(
                                            text: "跳步 +\(ab.fastForwarded) tok",
                                            fg: AppColors.success,
                                            bg: AppColors.successContainer
                                        )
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

                                    Text(String(format: "同模型同输入实测 · 合法 JSON: %@ · Decode 堆分配: %llu",
                                                ab.isValidJSON ? "100% 通过" : "异常", ab.decodeAllocs))
                                        .font(Font.system(size: 11, weight: .regular).monospacedDigit())
                                        .foregroundColor(AppColors.onSurfaceVariant)
                                }
                            }
                        }
                        .id("ablation_card")
                    }

                    // Live Fail-Closed Check Card
                    if let fc = failClosedResult {
                        AppCard(padding: AppSpacing.s12) {
                            HStack(alignment: .top, spacing: AppSpacing.s12) {
                                Image(systemName: fc.passed ? "checkmark.shield.fill" : "exclamationmark.triangle.fill")
                                    .font(.system(size: 18, weight: .semibold))
                                    .foregroundColor(fc.passed ? AppColors.success : AppColors.error)
                                VStack(alignment: .leading, spacing: 4) {
                                    HStack(spacing: AppSpacing.s8) {
                                        Text("Fail-Closed 非法 Schema 拦截实测")
                                            .font(AppType.label)
                                            .foregroundColor(AppColors.onSurface)
                                        AppTag(
                                            text: fc.passed ? "通过 (-8)" : "异常",
                                            fg: fc.passed ? AppColors.success : AppColors.error,
                                            bg: fc.passed ? AppColors.successContainer : AppColors.errorContainer
                                        )
                                    }
                                    Text(fc.detail)
                                        .font(Font.system(size: 12, weight: .regular).monospacedDigit())
                                        .foregroundColor(AppColors.onSurfaceVariant)
                                }
                                Spacer(minLength: 0)
                            }
                        }
                    }

                    // Extracted Output Card
                    if !jsonResult.isEmpty || !engine.streamedText.isEmpty {
                        let activeRaw = jsonResult.isEmpty ? engine.streamedText : jsonResult
                        let fields = parsedFields(activeRaw)
                        VStack(alignment: .leading, spacing: 0) {
                            HStack {
                                AppSectionHeader(title: "提取结果")
                                Spacer()
                                Button(copiedJSON ? "已复制" : "复制 JSON") {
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
                                            text: telemetry.isValidJSON ? "合法 JSON" : (engine.isRunning ? "生成中" : "原始输出"),
                                            fg: telemetry.isValidJSON ? AppColors.success : AppColors.onSurfaceVariant,
                                            bg: telemetry.isValidJSON ? AppColors.successContainer : AppColors.surfaceHigh
                                        )
                                        if telemetry.jumpAheadTokens > 0 {
                                            AppTag(text: "跳步 +\(telemetry.jumpAheadTokens) tok", fg: AppColors.primary, bg: AppColors.primaryContainer)
                                        }
                                        Spacer()
                                        if !fields.isEmpty {
                                            HStack(spacing: AppSpacing.s4) {
                                                modeChip("字段", active: outputTab == 0) { outputTab = 0 }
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
                                                    valueColor: pair.value == "null" ? AppColors.onSurfaceVariant : AppColors.onSurface,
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

                                    Text(String(format: "解码 %.1f ms · %u 步前向 · %@ %.0f ms · 脏内存 %.1f MB · %llu 堆分配",
                                                telemetry.decodeMs,
                                                telemetry.forwardSteps,
                                                telemetry.usedANE ? "ANE" : "视觉",
                                                telemetry.visionEncodeMs,
                                                telemetry.dirtyRamMB,
                                                telemetry.decodeAllocs))
                                        .font(Font.system(size: 12, weight: .regular).monospacedDigit())
                                        .foregroundColor(AppColors.onSurfaceVariant)
                                }
                            }
                        }
                        .id("extracted_output_card")
                    }

                    // Execution Options
                    VStack(alignment: .leading, spacing: 0) {
                        AppSectionHeader(title: "推理选项")
                        AppCard(padding: AppSpacing.s8) {
                            VStack(spacing: 0) {
                                Toggle("CoreML ANE 视觉加速", isOn: $engine.useANE)
                                    .font(AppType.body)
                                    .foregroundColor(AppColors.onSurface)
                                    .tint(AppColors.primary)
                                    .padding(.horizontal, AppSpacing.s8)
                                    .frame(minHeight: 48)
                                AppDivider()
                                Toggle("Jump-Ahead 跳步状态机", isOn: $engine.useJumpAhead)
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
                detail: "$ref → 返回 \(r1.statusCode) (\(r1.message)) · [\"string\",\"number\"] → 返回 \(r2.statusCode)，绝不静默退化为 {}"
            )
            isTestingFailClosed = false
        }
    }

    private func ablationBarRow(label: String, value: String, ratio: Double, tint: Color) -> some View {
        VStack(alignment: .leading, spacing: AppSpacing.s4) {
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
