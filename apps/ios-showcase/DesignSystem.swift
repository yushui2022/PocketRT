import SwiftUI

/// PocketRT Enterprise Design System Tokens & Primitives (iOS / SwiftUI).
///
/// Follows strict visual discipline:
/// - Semantic color tokens only (no raw hex/rainbow colors in feature views; brand <= 10% screen)
/// - Strict 4pt grid spacing (4 / 8 / 12 / 16 / 24 / 32)
/// - Strict radii: Tag 8pt, Control 12pt, Card 16pt (ZERO Capsule() anywhere)
/// - Weights strictly regular (400), medium (500), semibold (600) + tabular digits
/// - Flat surface hierarchy with 1pt hairline outline + minimalist vector sparkline & memory breakdown

enum AppColors {
    static let bg               = Color(red: 0.965, green: 0.969, blue: 0.976) // #F6F7F9
    static let surface          = Color.white                                   // #FFFFFF
    static let surfaceHigh      = Color(red: 0.933, green: 0.945, blue: 0.961) // #EEF1F5
    static let outline          = Color(red: 0.059, green: 0.090, blue: 0.165).opacity(0.08)
    static let outlineStrong    = Color(red: 0.059, green: 0.090, blue: 0.165).opacity(0.14)
    static let onSurface        = Color(red: 0.059, green: 0.090, blue: 0.165) // #0F172A
    static let onSurfaceVariant = Color(red: 0.278, green: 0.333, blue: 0.412) // #475569
    static let primary          = Color(red: 0.145, green: 0.388, blue: 0.922) // #2563EB
    static let onPrimary        = Color.white
    static let primaryContainer = Color(red: 0.937, green: 0.965, blue: 1.000) // #EFF6FF
    static let success          = Color(red: 0.082, green: 0.502, blue: 0.239) // #15803D
    static let successContainer = Color(red: 0.925, green: 0.992, blue: 0.961) // #ECFDF5
    static let warning          = Color(red: 0.706, green: 0.325, blue: 0.035) // #B45309
    static let warningContainer = Color(red: 1.000, green: 0.984, blue: 0.922) // #FFFBEB
    static let error            = Color(red: 0.725, green: 0.110, blue: 0.110) // #B91C1C
    static let errorContainer   = Color(red: 0.996, green: 0.949, blue: 0.949) // #FEF2F2
    static let chartSecondary   = Color(red: 0.392, green: 0.455, blue: 0.545) // #64748B
}

enum AppSpacing {
    static let s4:  CGFloat = 4
    static let s8:  CGFloat = 8
    static let s12: CGFloat = 12
    static let s16: CGFloat = 16
    static let s24: CGFloat = 24
    static let s32: CGFloat = 32
}

enum AppRadius {
    static let bar:     CGFloat = 2
    static let tag:     CGFloat = 8
    static let control: CGFloat = 12
    static let card:    CGFloat = 16
}

enum AppType {
    static let display  = Font.system(size: 32, weight: .semibold)
    static let headline = Font.system(size: 24, weight: .semibold)
    static let title    = Font.system(size: 18, weight: .semibold)
    static let body     = Font.system(size: 15, weight: .regular)
    static let label    = Font.system(size: 13, weight: .medium)
    static let caption  = Font.system(size: 12, weight: .regular)
    static let numeric  = Font.system(size: 15, weight: .semibold).monospacedDigit()
    static let heroNum  = Font.system(size: 32, weight: .semibold).monospacedDigit()
}

struct AppCard<Content: View>: View {
    let padding: CGFloat
    @ViewBuilder let content: () -> Content

    init(padding: CGFloat = AppSpacing.s16, @ViewBuilder content: @escaping () -> Content) {
        self.padding = padding
        self.content = content
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            content()
        }
        .padding(padding)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(AppColors.surface)
        .clipShape(RoundedRectangle(cornerRadius: AppRadius.card, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: AppRadius.card, style: .continuous)
                .stroke(AppColors.outline, lineWidth: 1)
        )
    }
}

enum AppButtonVariant {
    case filled
    case tonal
    case outlined
    case text
}

struct AppButtonStyle: ButtonStyle {
    let variant: AppButtonVariant
    let fullWidth: Bool

    init(_ variant: AppButtonVariant, fullWidth: Bool = false) {
        self.variant = variant
        self.fullWidth = fullWidth
    }

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(variant == .filled ? Font.system(size: 15, weight: .medium) : AppType.label)
            .foregroundColor(fgColor)
            .padding(.horizontal, variant == .filled ? AppSpacing.s24 : AppSpacing.s16)
            .frame(maxWidth: fullWidth ? .infinity : nil)
            .frame(minHeight: variant == .filled ? 48 : 40)
            .background(bgColor)
            .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous)
                    .stroke(borderColor, lineWidth: variant == .outlined || variant == .tonal ? 1 : 0)
            )
            .scaleEffect(configuration.isPressed ? 0.98 : 1.0)
            .animation(.easeOut(duration: 0.15), value: configuration.isPressed)
    }

    private var fgColor: Color {
        switch variant {
        case .filled:   return AppColors.onPrimary
        case .tonal:    return AppColors.onSurface
        case .outlined: return AppColors.onSurface
        case .text:     return AppColors.onSurfaceVariant
        }
    }

    private var bgColor: Color {
        switch variant {
        case .filled:   return AppColors.primary
        case .tonal:    return AppColors.surfaceHigh
        case .outlined: return AppColors.surface
        case .text:     return Color.clear
        }
    }

    private var borderColor: Color {
        switch variant {
        case .outlined: return AppColors.outlineStrong
        case .tonal:    return AppColors.outline
        default:        return Color.clear
        }
    }
}

/// 8pt square-rounded tag — strictly non-capsule.
struct AppTag: View {
    let text: String
    var fg: Color = AppColors.onSurfaceVariant
    var bg: Color = AppColors.surfaceHigh

    var body: some View {
        Text(text)
            .font(Font.system(size: 12, weight: .medium).monospacedDigit())
            .foregroundColor(fg)
            .padding(.horizontal, AppSpacing.s8)
            .padding(.vertical, AppSpacing.s4)
            .background(bg)
            .clipShape(RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous)
                    .stroke(AppColors.outline, lineWidth: 1)
            )
    }
}

/// Compact 8pt segmented option row for profiler configuration (non-capsule).
struct AppOptionRow<T: Hashable>: View {
    let label: String
    let options: [(title: String, value: T)]
    @Binding var selection: T

    var body: some View {
        HStack(spacing: AppSpacing.s12) {
            Text(label)
                .font(AppType.label)
                .foregroundColor(AppColors.onSurfaceVariant)
            Spacer(minLength: AppSpacing.s8)
            HStack(spacing: AppSpacing.s4) {
                ForEach(options, id: \.value) { opt in
                    let isSel = (selection == opt.value)
                    Button {
                        withAnimation(.easeOut(duration: 0.15)) { selection = opt.value }
                    } label: {
                        Text(opt.title)
                            .font(Font.system(size: 12, weight: .medium).monospacedDigit())
                            .foregroundColor(isSel ? AppColors.onSurface : AppColors.onSurfaceVariant)
                            .padding(.horizontal, AppSpacing.s12)
                            .frame(height: 32)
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
            .clipShape(RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous)
                    .stroke(AppColors.outline, lineWidth: 1)
            )
        }
        .frame(minHeight: 48)
    }
}

struct AppSectionHeader: View {
    let title: String

    var body: some View {
        Text(title)
            .font(AppType.label)
            .foregroundColor(AppColors.onSurfaceVariant)
            .padding(.top, AppSpacing.s8)
            .padding(.bottom, AppSpacing.s8)
    }
}

struct AppDivider: View {
    var body: some View {
        Rectangle()
            .fill(AppColors.outline)
            .frame(height: 1)
    }
}

struct AppRatioBar: View {
    let ratio: Double
    var tint: Color = AppColors.primary

    var body: some View {
        GeometryReader { geo in
            ZStack(alignment: .leading) {
                RoundedRectangle(cornerRadius: AppRadius.bar, style: .continuous)
                    .fill(AppColors.surfaceHigh)
                RoundedRectangle(cornerRadius: AppRadius.bar, style: .continuous)
                    .fill(tint)
                    .frame(width: max(4, geo.size.width * CGFloat(max(0.02, min(1.0, ratio)))))
            }
        }
        .frame(height: AppSpacing.s4)
    }
}

/// 56pt enterprise metric row with tabular right-aligned numeral and optional 4pt ratio indicator.
struct AppMetricRow: View {
    let label: String
    let value: String
    var valueColor: Color = AppColors.onSurface
    var ratio: Double? = nil
    var showDivider: Bool = true

    var body: some View {
        VStack(alignment: .leading, spacing: AppSpacing.s8) {
            HStack(alignment: .firstTextBaseline, spacing: AppSpacing.s12) {
                Text(label)
                    .font(AppType.body)
                    .foregroundColor(AppColors.onSurfaceVariant)
                    .lineLimit(1)
                Spacer(minLength: AppSpacing.s8)
                Text(value)
                    .font(AppType.numeric)
                    .foregroundColor(valueColor)
                    .lineLimit(1)
            }
            if let r = ratio {
                AppRatioBar(ratio: r, tint: valueColor == AppColors.onSurface ? AppColors.primary : valueColor)
            }
        }
        .frame(minHeight: 56 - AppSpacing.s12 * 2, alignment: .center)
        .padding(.vertical, AppSpacing.s12)
        .overlay(alignment: .bottom) {
            if showDivider { AppDivider() }
        }
    }
}

/// Multi-segment memory breakdown bar (KV + Arena + Runtime vs Jetsam budget).
struct AppMemoryBreakdownBar: View {
    let kvMB: Double
    let arenaMB: Double
    let totalDirtyMB: Double
    let budgetMB: Double

    var body: some View {
        let denom = max(budgetMB, max(totalDirtyMB, 1.0))
        let otherMB = max(0.0, totalDirtyMB - kvMB - arenaMB)
        VStack(alignment: .leading, spacing: AppSpacing.s8) {
            GeometryReader { geo in
                HStack(spacing: 1) {
                    if kvMB > 0.1 {
                        Rectangle()
                            .fill(AppColors.primary)
                            .frame(width: max(2, geo.size.width * CGFloat(min(1.0, kvMB / denom))))
                    }
                    if arenaMB > 0.1 {
                        Rectangle()
                            .fill(AppColors.chartSecondary)
                            .frame(width: max(2, geo.size.width * CGFloat(min(1.0, arenaMB / denom))))
                    }
                    if otherMB > 0.1 {
                        Rectangle()
                            .fill(AppColors.outlineStrong)
                            .frame(width: max(2, geo.size.width * CGFloat(min(1.0, otherMB / denom))))
                    }
                    Spacer(minLength: 0)
                }
                .background(AppColors.surfaceHigh)
                .clipShape(RoundedRectangle(cornerRadius: AppRadius.bar, style: .continuous))
            }
            .frame(height: AppSpacing.s8)

            Text(String(format: "KV %.1f MB · Arena %.1f MB · Runtime %.1f MB / %.0f MB",
                        kvMB, arenaMB, otherMB, budgetMB))
                .font(Font.system(size: 12, weight: .regular).monospacedDigit())
                .foregroundColor(AppColors.onSurfaceVariant)
        }
    }
}

/// Comparison metric row: label + "Local vs Ref" + semantic +/-% 8pt delta tag.
struct AppCompareRow: View {
    let label: String
    let localStr: String
    let refStr: String
    let deltaPct: Double
    var lowerIsBetter: Bool = false
    var showDivider: Bool = true

    var body: some View {
        let better = lowerIsBetter ? (deltaPct <= 0) : (deltaPct >= 0)
        let neutral = abs(deltaPct) < 0.5
        let fg = neutral ? AppColors.onSurfaceVariant : (better ? AppColors.success : AppColors.warning)
        let bg = neutral ? AppColors.surfaceHigh : (better ? AppColors.successContainer : AppColors.warningContainer)

        HStack(spacing: AppSpacing.s12) {
            VStack(alignment: .leading, spacing: AppSpacing.s4) {
                Text(label)
                    .font(AppType.label)
                    .foregroundColor(AppColors.onSurface)
                Text("\(localStr)  vs  \(refStr)")
                    .font(Font.system(size: 12, weight: .regular).monospacedDigit())
                    .foregroundColor(AppColors.onSurfaceVariant)
            }
            Spacer(minLength: AppSpacing.s8)
            AppTag(text: String(format: "%@%.1f%%", deltaPct >= 0 ? "+" : "", deltaPct), fg: fg, bg: bg)
        }
        .frame(minHeight: 56 - AppSpacing.s12 * 2)
        .padding(.vertical, AppSpacing.s12)
        .overlay(alignment: .bottom) {
            if showDivider { AppDivider() }
        }
    }
}

/// Minimalist Vico-Spec Single/Dual-Series Curve Chart (Sparkline & Context Scaling Sweep):
/// 2pt smooth curve, primary 20%->0% vertical gradient, optional dashed reference overlay,
/// optional discrete nodes, 3 subtle 8% dashed lines, and custom X-axis labels.
struct AppSparklineChart: View {
    let values: [Double]
    var refValues: [Double] = []
    var xLabels: [String]? = nil
    var showDots: Bool = false

    private func buildPath(pts: [Double], width: CGFloat, padTop: CGFloat, chartH: CGFloat, lo: Double, span: Double, closeArea: Bool) -> Path {
        var path = Path()
        let n = pts.count
        for i in 0..<n {
            let x = n > 1 ? width * CGFloat(i) / CGFloat(n - 1) : width * 0.5
            let norm = CGFloat(max(0, min(1, (pts[i] - lo) / span)))
            let y = padTop + chartH * (1 - norm)
            if i == 0 {
                if closeArea {
                    path.move(to: CGPoint(x: x, y: padTop + chartH))
                    path.addLine(to: CGPoint(x: x, y: y))
                } else {
                    path.move(to: CGPoint(x: x, y: y))
                }
            } else {
                let prevX = width * CGFloat(i - 1) / CGFloat(n - 1)
                let prevNorm = CGFloat(max(0, min(1, (pts[i - 1] - lo) / span)))
                let prevY = padTop + chartH * (1 - prevNorm)
                let midX = (prevX + x) * 0.5
                path.addCurve(to: CGPoint(x: x, y: y),
                              control1: CGPoint(x: midX, y: prevY),
                              control2: CGPoint(x: midX, y: y))
            }
        }
        if closeArea {
            path.addLine(to: CGPoint(x: width, y: padTop + chartH))
            path.closeSubpath()
        }
        return path
    }

    var body: some View {
        if values.count >= 2 {
            let allVals = values + refValues
            let minV = allVals.min() ?? 0
            let maxV = allVals.max() ?? 1
            let lo = max(0, minV * 0.82)
            let hi = max(lo + 1.0, maxV * 1.10)
            let span = hi - lo

            VStack(spacing: AppSpacing.s4) {
                Canvas { ctx, size in
                    let padTop: CGFloat = AppSpacing.s8
                    let chartH = max(1, size.height - padTop - AppSpacing.s4)

                    let dashStyle = StrokeStyle(lineWidth: 1, dash: [4, 4])
                    for g in 0..<3 {
                        let gy = padTop + chartH * CGFloat(g) / 2.0
                        var p = Path()
                        p.move(to: CGPoint(x: 0, y: gy))
                        p.addLine(to: CGPoint(x: size.width, y: gy))
                        ctx.stroke(p, with: .color(AppColors.outline), style: dashStyle)
                    }

                    if refValues.count >= 2 {
                        let refLine = buildPath(pts: refValues, width: size.width, padTop: padTop, chartH: chartH, lo: lo, span: span, closeArea: false)
                        ctx.stroke(refLine, with: .color(AppColors.chartSecondary),
                                   style: StrokeStyle(lineWidth: 2, lineCap: .round, dash: [8, 4]))
                    }

                    let area = buildPath(pts: values, width: size.width, padTop: padTop, chartH: chartH, lo: lo, span: span, closeArea: true)
                    let line = buildPath(pts: values, width: size.width, padTop: padTop, chartH: chartH, lo: lo, span: span, closeArea: false)

                    ctx.fill(
                        area,
                        with: .linearGradient(
                            Gradient(colors: [AppColors.primary.opacity(0.20), AppColors.primary.opacity(0.0)]),
                            startPoint: CGPoint(x: 0, y: padTop),
                            endPoint: CGPoint(x: 0, y: padTop + chartH)
                        )
                    )
                    ctx.stroke(
                        line,
                        with: .color(AppColors.primary),
                        style: StrokeStyle(lineWidth: 2, lineCap: .round, lineJoin: .round)
                    )

                    if showDots {
                        let n = values.count
                        for i in 0..<n {
                            let x = size.width * CGFloat(i) / CGFloat(n - 1)
                            let norm = CGFloat(max(0, min(1, (values[i] - lo) / span)))
                            let y = padTop + chartH * (1 - norm)
                            let rect = CGRect(x: x - 3, y: y - 3, width: 6, height: 6)
                            ctx.fill(Path(ellipseIn: rect), with: .color(AppColors.primary))
                        }
                    }
                }
                .frame(height: 112)

                if let labels = xLabels, labels.count == values.count {
                    HStack {
                        ForEach(Array(labels.enumerated()), id: \.offset) { idx, lbl in
                            if idx > 0 { Spacer() }
                            Text(lbl)
                        }
                    }
                    .font(Font.system(size: 12, weight: .regular).monospacedDigit())
                    .foregroundColor(AppColors.onSurfaceVariant)
                } else {
                    HStack {
                        Text("tok 1")
                        Spacer()
                        Text("tok \(values.count / 2 + 1)")
                        Spacer()
                        Text("tok \(values.count)")
                    }
                    .font(Font.system(size: 12, weight: .regular).monospacedDigit())
                    .foregroundColor(AppColors.onSurfaceVariant)
                }
            }
        }
    }
}

struct AppEmptyState: View {
    let title: String
    let message: String
    var actionTitle: String? = nil
    var action: (() -> Void)? = nil

    var body: some View {
        VStack(spacing: AppSpacing.s8) {
            Text(title)
                .font(AppType.title)
                .foregroundColor(AppColors.onSurface)
                .multilineTextAlignment(.center)
            Text(message)
                .font(AppType.body)
                .foregroundColor(AppColors.onSurfaceVariant)
                .multilineTextAlignment(.center)
                .lineLimit(2)
            if let actionTitle, let action {
                Button(actionTitle, action: action)
                    .buttonStyle(AppButtonStyle(.outlined))
                    .padding(.top, AppSpacing.s8)
            }
        }
        .frame(maxWidth: .infinity)
        .padding(AppSpacing.s24)
    }
}
