import SwiftUI
import UIKit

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
    static let brandMark        = Color(red: 0.690, green: 0.263, blue: 0.133) // #B04322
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

/// 8pt square-rounded tag — strictly non-capsule, single-line (no vertical wrapping).
struct AppTag: View {
    let text: String
    var fg: Color = AppColors.onSurfaceVariant
    var bg: Color = AppColors.surfaceHigh

    var body: some View {
        Text(text)
            .font(Font.system(size: 12, weight: .medium).monospacedDigit())
            .foregroundColor(fg)
            .lineLimit(1)
            .fixedSize(horizontal: true, vertical: false)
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

/// Native crisp vector PocketRT Kangaroo brand mark inside a 28pt 8pt-rounded Light badge.
struct AppBrandLogo: View {
    var size: CGFloat = 28

    private func kangarooPath(in rect: CGRect) -> Path {
        let scale = (min(rect.width, rect.height) * 0.78) / 157.4
        let ox = rect.width * 0.50 - 80.7 * scale
        let oy = rect.height * 0.51 - 57.85 * scale
        func pt(_ x: CGFloat, _ y: CGFloat) -> CGPoint {
            CGPoint(x: ox + x * scale, y: oy + y * scale)
        }

        var p = Path()
        // 1. Tail
        p.move(to: pt(73.5, 75.5))
        p.addCurve(to: pt(13.0, 92.5), control1: pt(57.5, 91.5), control2: pt(35.5, 99.5))
        p.addCurve(to: pt(2.0, 79.8),  control1: pt(6.5, 90.5),  control2: pt(2.5, 85.2))
        p.addCurve(to: pt(22.5, 82.6), control1: pt(7.5, 82.8),  control2: pt(14.5, 84.0))
        p.addCurve(to: pt(67.8, 53.0), control1: pt(39.5, 79.8), control2: pt(55.2, 69.5))
        p.addCurve(to: pt(73.5, 75.5), control1: pt(67.0, 61.8), control2: pt(69.2, 69.8))
        p.closeSubpath()
        // 2. Body + ears + snout
        p.move(to: pt(72.5, 50.2))
        p.addCurve(to: pt(114.5, 30.5), control1: pt(83.5, 38.2),  control2: pt(98.5, 32.2))
        p.addCurve(to: pt(123.0, 15.8), control1: pt(119.5, 26.5), control2: pt(122.5, 20.8))
        p.addCurve(to: pt(115.0, 2.2),  control1: pt(118.4, 10.2), control2: pt(114.0, 4.8))
        p.addCurve(to: pt(127.5, 11.8), control1: pt(116.5, 0.2),  control2: pt(122.0, 2.8))
        p.addCurve(to: pt(134.0, 2.2),  control1: pt(128.5, 5.2),  control2: pt(131.0, 1.2))
        p.addCurve(to: pt(135.5, 18.8), control1: pt(136.5, 3.2),  control2: pt(137.0, 9.8))
        p.addCurve(to: pt(158.0, 28.2), control1: pt(143.5, 20.2), control2: pt(151.5, 23.8))
        p.addCurve(to: pt(156.2, 34.6), control1: pt(160.0, 29.8), control2: pt(159.4, 33.4))
        p.addCurve(to: pt(137.8, 36.2), control1: pt(150.6, 36.8), control2: pt(143.6, 36.8))
        p.addCurve(to: pt(130.0, 57.2), control1: pt(134.2, 42.4), control2: pt(131.6, 49.4))
        p.addCurve(to: pt(99.5, 86.2),  control1: pt(127.4, 71.4), control2: pt(116.2, 82.8))
        p.addCurve(to: pt(70.2, 67.8),  control1: pt(84.5, 89.2),  control2: pt(71.8, 81.8))
        p.addCurve(to: pt(72.5, 50.2),  control1: pt(69.4, 61.2),  control2: pt(70.4, 55.0))
        p.closeSubpath()
        // Eye & pouch cutouts
        let eyeC = pt(142.0, 27.8)
        let eyeR = 3.4 * scale
        p.addEllipse(in: CGRect(x: eyeC.x - eyeR, y: eyeC.y - eyeR, width: eyeR * 2, height: eyeR * 2))
        p.move(to: pt(120.8, 57.4))
        p.addCurve(to: pt(93.0, 78.4),  control1: pt(116.0, 69.0), control2: pt(106.2, 76.4))
        p.addCurve(to: pt(117.0, 57.0), control1: pt(96.8, 75.5),  control2: pt(108.4, 71.2))
        p.addCurve(to: pt(120.8, 57.4), control1: pt(118.2, 55.0), control2: pt(121.4, 55.6))
        p.closeSubpath()
        // 3. Forepaw
        p.move(to: pt(134.2, 47.4))
        p.addLine(to: pt(146.2, 51.4))
        p.addCurve(to: pt(148.0, 56.8), control1: pt(148.8, 52.2), control2: pt(149.4, 54.6))
        p.addLine(to: pt(143.2, 63.4))
        p.addCurve(to: pt(139.8, 62.0), control1: pt(142.0, 65.0), control2: pt(139.4, 64.2))
        p.addLine(to: pt(141.6, 56.2))
        p.addLine(to: pt(132.6, 54.4))
        p.closeSubpath()
        // 4. Hind leg
        p.move(to: pt(94.0, 91.8))
        p.addCurve(to: pt(107.6, 98.8), control1: pt(103.0, 90.2), control2: pt(110.5, 93.8))
        p.addLine(to: pt(95.8, 108.4))
        p.addLine(to: pt(124.2, 109.2))
        p.addCurve(to: pt(124.0, 114.2), control1: pt(127.6, 109.3), control2: pt(128.0, 113.6))
        p.addLine(to: pt(83.2, 114.2))
        p.addCurve(to: pt(78.8, 104.6), control1: pt(77.2, 114.2), control2: pt(74.8, 109.2))
        p.addLine(to: pt(91.6, 92.6))
        p.addCurve(to: pt(94.0, 91.8), control1: pt(92.3, 92.0), control2: pt(93.2, 91.9))
        p.closeSubpath()
        return p
    }

    var body: some View {
        Canvas { ctx, sz in
            let path = kangarooPath(in: CGRect(origin: .zero, size: sz))
            ctx.fill(path, with: .color(AppColors.brandMark), style: FillStyle(eoFill: true))
        }
        .frame(width: size, height: size)
        .background(AppColors.bg)
        .clipShape(RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous)
                .stroke(AppColors.outline, lineWidth: 1)
        )
    }
}

/// Asymmetric chat bubble shape (16pt corners + 4pt speaker anchor — strictly non-capsule).
struct AppChatBubbleShape: Shape {
    let isUser: Bool

    func path(in rect: CGRect) -> Path {
        let tl: CGFloat = isUser ? AppRadius.card : AppSpacing.s4
        let tr: CGFloat = AppRadius.card
        let br: CGFloat = isUser ? AppSpacing.s4 : AppRadius.card
        let bl: CGFloat = AppRadius.card
        var p = Path()
        p.move(to: CGPoint(x: rect.minX + tl, y: rect.minY))
        p.addLine(to: CGPoint(x: rect.maxX - tr, y: rect.minY))
        p.addArc(center: CGPoint(x: rect.maxX - tr, y: rect.minY + tr), radius: tr, startAngle: .degrees(-90), endAngle: .degrees(0), clockwise: false)
        p.addLine(to: CGPoint(x: rect.maxX, y: rect.maxY - br))
        p.addArc(center: CGPoint(x: rect.maxX - br, y: rect.maxY - br), radius: br, startAngle: .degrees(0), endAngle: .degrees(90), clockwise: false)
        p.addLine(to: CGPoint(x: rect.minX + bl, y: rect.maxY))
        p.addArc(center: CGPoint(x: rect.minX + bl, y: rect.maxY - bl), radius: bl, startAngle: .degrees(90), endAngle: .degrees(180), clockwise: false)
        p.addLine(to: CGPoint(x: rect.minX, y: rect.minY + tl))
        p.addArc(center: CGPoint(x: rect.minX + tl, y: rect.minY + tl), radius: tl, startAngle: .degrees(180), endAngle: .degrees(270), clockwise: false)
        p.closeSubpath()
        return p
    }
}

/// Clean collapsible reasoning disclosure block for models that emit <think>...</think> traces.
struct AppThinkDisclosure: View {
    let thought: String
    let isStreaming: Bool
    var durationSec: Double = 0
    @State private var expanded: Bool = false

    private var headerTitle: String {
        if isStreaming {
            return "深度思考中..."
        }
        if durationSec > 0.05 {
            return String(format: "已深度思考（用时 %.1f 秒）", durationSec)
        }
        return "已深度思考"
    }

    var body: some View {
        VStack(alignment: .leading, spacing: AppSpacing.s8) {
            Button {
                withAnimation(.easeOut(duration: 0.15)) { expanded.toggle() }
            } label: {
                HStack(spacing: AppSpacing.s8) {
                    Image(systemName: "sparkles")
                        .font(.system(size: 11, weight: .medium))
                        .foregroundColor(AppColors.primary)
                    Text(headerTitle)
                        .font(AppType.caption)
                        .foregroundColor(AppColors.onSurface)
                    Spacer()
                    Image(systemName: expanded || isStreaming ? "chevron.up" : "chevron.down")
                        .font(.system(size: 10, weight: .medium))
                        .foregroundColor(AppColors.onSurfaceVariant)
                }
            }
            if expanded || isStreaming {
                Text(thought)
                    .font(AppType.caption)
                    .foregroundColor(AppColors.onSurfaceVariant)
                    .lineSpacing(3)
                    .textSelection(.enabled)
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
}

/// Structured In-Chat Card for Doubao-style Offline Tool Calling & Jump-Ahead Receipt JSON Extraction.
struct AppStructuredSkillCard: View {
    let kind: String // "tool" or "receipt"
    let rawJSON: String
    let jumpAheadTokens: UInt32
    let forwardSteps: UInt32
    @State private var executed: Bool = false

    private var parsedDict: [String: Any]? {
        guard let d = rawJSON.data(using: .utf8) else { return nil }
        return (try? JSONSerialization.jsonObject(with: d)) as? [String: Any]
    }

    var body: some View {
        VStack(alignment: .leading, spacing: AppSpacing.s12) {
            HStack(spacing: AppSpacing.s8) {
                Image(systemName: kind == "tool" ? "bolt.horizontal.circle" : "doc.text.viewfinder")
                    .font(.system(size: 14, weight: .semibold))
                    .foregroundColor(AppColors.primary)
                Text(kind == "tool" ? "离线指令路由卡 (Function Calling)" : "强约束票据提取卡 (Jump-Ahead FSM)")
                    .font(AppType.label)
                    .foregroundColor(AppColors.onSurface)
                Spacer()
                if jumpAheadTokens > 0 {
                    AppTag(
                        text: "跳步 +\(jumpAheadTokens) tok",
                        fg: AppColors.success,
                        bg: AppColors.successContainer
                    )
                }
            }

            AppDivider()

            if let dict = parsedDict {
                if kind == "tool" {
                    let toolName = (dict["tool"] as? String) ?? (dict["name"] as? String) ?? "offline_action"
                    HStack {
                        Text("调用函数")
                            .font(AppType.caption)
                            .foregroundColor(AppColors.onSurfaceVariant)
                        Spacer()
                        Text(toolName)
                            .font(.system(size: 13, weight: .semibold, design: .monospaced))
                            .foregroundColor(AppColors.primary)
                    }
                    if let args = dict["arguments"] as? [String: Any] {
                        ForEach(args.keys.sorted(), id: \.self) { k in
                            HStack(alignment: .firstTextBaseline) {
                                Text(k)
                                    .font(AppType.caption)
                                    .foregroundColor(AppColors.onSurfaceVariant)
                                Spacer()
                                Text("\(String(describing: args[k] ?? ""))")
                                    .font(AppType.label)
                                    .foregroundColor(AppColors.onSurface)
                            }
                        }
                    }
                } else {
                    let merchant = (dict["merchant"] as? String) ?? "未知商户"
                    let category = (dict["category"] as? String) ?? "消费"
                    let currency = (dict["currency"] as? String) ?? "CNY"
                    let totalVal = (dict["total"] as? NSNumber)?.doubleValue ?? 0.0
                    let summary = (dict["summary"] as? String) ?? ""
                    HStack(alignment: .firstTextBaseline) {
                        VStack(alignment: .leading, spacing: 2) {
                            Text(merchant)
                                .font(AppType.title)
                                .foregroundColor(AppColors.onSurface)
                            Text(summary.isEmpty ? category : "\(category) · \(summary)")
                                .font(AppType.caption)
                                .foregroundColor(AppColors.onSurfaceVariant)
                        }
                        Spacer()
                        Text(String(format: "%@ %.2f", currency, totalVal))
                            .font(AppType.numeric)
                            .foregroundColor(AppColors.primary)
                    }
                }
            } else {
                Text(rawJSON)
                    .font(.system(size: 12, weight: .regular, design: .monospaced))
                    .foregroundColor(AppColors.onSurface)
            }

            HStack(spacing: AppSpacing.s8) {
                Button {
                    executed = true
                } label: {
                    HStack(spacing: AppSpacing.s4) {
                        Image(systemName: executed ? "checkmark.circle.fill" : "play.circle")
                            .font(.system(size: 12, weight: .medium))
                        Text(executed ? "已在本地确认执行" : (kind == "tool" ? "确认执行指令" : "记入本地账本"))
                            .font(AppType.caption)
                    }
                    .foregroundColor(executed ? AppColors.success : AppColors.primary)
                    .padding(.horizontal, AppSpacing.s12)
                    .frame(height: 30)
                    .background(executed ? AppColors.successContainer : AppColors.primaryContainer)
                    .clipShape(RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous))
                }
                Spacer()
                if forwardSteps > 0 {
                    Text("仅 \(forwardSteps) 次前向算子")
                        .font(Font.system(size: 11, weight: .regular).monospacedDigit())
                        .foregroundColor(AppColors.onSurfaceVariant)
                }
            }
        }
        .padding(AppSpacing.s12)
        .background(AppColors.bg)
        .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous)
                .stroke(AppColors.outlineStrong, lineWidth: 1)
        )
    }
}

/// Lightweight native Markdown & fenced-code-block renderer for Enterprise Light chat bubbles.
struct AppMarkdownView: View {
    let text: String

    private enum Segment: Identifiable {
        case prose(id: Int, text: String)
        case code(id: Int, lang: String, body: String)

        var id: Int {
            switch self {
            case .prose(let id, _), .code(let id, _, _): return id
            }
        }
    }

    private func parseSegments(_ raw: String) -> [Segment] {
        var out: [Segment] = []
        let lines = raw.components(separatedBy: "\n")
        var inCode = false
        var codeLang = ""
        var acc: [String] = []
        var nextId = 0

        for line in lines {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            if trimmed.hasPrefix("```") {
                if !inCode {
                    if !acc.isEmpty {
                        out.append(.prose(id: nextId, text: acc.joined(separator: "\n")))
                        nextId += 1
                        acc.removeAll()
                    }
                    inCode = true
                    codeLang = String(trimmed.dropFirst(3)).trimmingCharacters(in: .whitespaces)
                } else {
                    out.append(.code(id: nextId, lang: codeLang.isEmpty ? "code" : codeLang, body: acc.joined(separator: "\n")))
                    nextId += 1
                    acc.removeAll()
                    inCode = false
                    codeLang = ""
                }
            } else {
                acc.append(line)
            }
        }
        if !acc.isEmpty {
            if inCode {
                out.append(.code(id: nextId, lang: codeLang.isEmpty ? "code" : codeLang, body: acc.joined(separator: "\n")))
            } else {
                out.append(.prose(id: nextId, text: acc.joined(separator: "\n")))
            }
        }
        return out
    }

    var body: some View {
        let segs = parseSegments(text)
        VStack(alignment: .leading, spacing: AppSpacing.s12) {
            ForEach(segs) { seg in
                switch seg {
                case .code(_, let lang, let body):
                    AppCodeBlockView(language: lang, code: body)
                case .prose(_, let prose):
                    proseBlock(prose)
                }
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    @ViewBuilder
    private func proseBlock(_ prose: String) -> some View {
        let lines = prose.components(separatedBy: "\n")
        VStack(alignment: .leading, spacing: AppSpacing.s4) {
            ForEach(Array(lines.enumerated()), id: \.offset) { _, rawLine in
                let line = rawLine.trimmingCharacters(in: .whitespaces)
                if line.isEmpty {
                    Spacer().frame(height: AppSpacing.s4)
                } else if line.hasPrefix("### ") {
                    inlineText(String(line.dropFirst(4)))
                        .font(Font.system(size: 15, weight: .semibold))
                        .foregroundColor(AppColors.onSurface)
                        .padding(.top, AppSpacing.s4)
                } else if line.hasPrefix("## ") {
                    inlineText(String(line.dropFirst(3)))
                        .font(Font.system(size: 16, weight: .semibold))
                        .foregroundColor(AppColors.onSurface)
                        .padding(.top, AppSpacing.s4)
                } else if line.hasPrefix("# ") {
                    inlineText(String(line.dropFirst(2)))
                        .font(AppType.title)
                        .foregroundColor(AppColors.onSurface)
                        .padding(.top, AppSpacing.s4)
                } else if line.hasPrefix("- ") || line.hasPrefix("* ") {
                    HStack(alignment: .top, spacing: AppSpacing.s8) {
                        Text("•")
                            .font(AppType.body)
                            .foregroundColor(AppColors.onSurfaceVariant)
                        inlineText(String(line.dropFirst(2)))
                            .font(AppType.body)
                            .foregroundColor(AppColors.onSurface)
                            .lineSpacing(4)
                    }
                } else {
                    inlineText(rawLine)
                        .font(AppType.body)
                        .foregroundColor(AppColors.onSurface)
                        .lineSpacing(4)
                }
            }
        }
        .textSelection(.enabled)
    }

    private func inlineText(_ s: String) -> Text {
        if let attr = try? AttributedString(markdown: s, options: .init(interpretedSyntax: .inlineOnlyPreservingWhitespace)) {
            return Text(attr)
        }
        return Text(s)
    }
}

private struct AppCodeBlockView: View {
    let language: String
    let code: String
    @State private var copied = false

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack {
                Text(language)
                    .font(Font.system(size: 11, weight: .medium, design: .monospaced))
                    .foregroundColor(AppColors.onSurfaceVariant)
                Spacer()
                Button(copied ? "Copied" : "Copy") {
                    UIPasteboard.general.string = code
                    copied = true
                    DispatchQueue.main.asyncAfter(deadline: .now() + 1.4) { copied = false }
                }
                .font(AppType.caption)
                .foregroundColor(copied ? AppColors.success : AppColors.onSurfaceVariant)
            }
            .padding(.horizontal, AppSpacing.s12)
            .padding(.vertical, AppSpacing.s8)
            .background(AppColors.surfaceHigh)

            AppDivider()

            ScrollView(.horizontal, showsIndicators: false) {
                Text(code)
                    .font(.system(size: 12, weight: .regular, design: .monospaced))
                    .foregroundColor(AppColors.onSurface)
                    .textSelection(.enabled)
                    .padding(AppSpacing.s12)
            }
        }
        .background(AppColors.bg)
        .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous)
                .stroke(AppColors.outline, lineWidth: 1)
        )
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
                .lineLimit(3)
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

/// Compact 3-column tabular KPI strip with hairline dividers (no nested card clutter).
struct AppStatStripItem: Identifiable {
    let id = UUID()
    let label: String
    let value: String
    var valueColor: Color = AppColors.onSurface
}

struct AppStatStrip: View {
    let items: [AppStatStripItem]

    var body: some View {
        HStack(spacing: 0) {
            ForEach(Array(items.enumerated()), id: \.element.id) { idx, item in
                if idx > 0 {
                    Rectangle()
                        .fill(AppColors.outline)
                        .frame(width: 1, height: 28)
                }
                VStack(spacing: 3) {
                    Text(item.value)
                        .font(Font.system(size: 14, weight: .semibold).monospacedDigit())
                        .foregroundColor(item.valueColor)
                        .lineLimit(1)
                        .minimumScaleFactor(0.8)
                    Text(item.label)
                        .font(Font.system(size: 11, weight: .regular))
                        .foregroundColor(AppColors.onSurfaceVariant)
                        .lineLimit(1)
                }
                .frame(maxWidth: .infinity)
            }
        }
        .padding(.vertical, AppSpacing.s12)
        .background(AppColors.surface)
        .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous)
                .stroke(AppColors.outline, lineWidth: 1)
        )
    }
}

/// Programmatic high-DPI vector test image renderer for offline Simulator / no-camera VLM demos
/// (zero bundled image assets, zero binary size bloat).
enum AppOfflineSampleImage {
    case cafeReceipt
    case hardwareSpec

    var title: String {
        switch self {
        case .cafeReceipt:  return "高清消费小票"
        case .hardwareSpec: return "芯片规格参数卡"
        }
    }

    var defaultQuestion: String {
        switch self {
        case .cafeReceipt:  return "识别这张小票的商户名称、日期、消费明细和实付总金额。"
        case .hardwareSpec: return "对比图中两款移动端芯片的内存带宽和推荐量化方案，用两句话总结。"
        }
    }

    func render() -> UIImage {
        let size = CGSize(width: 640, height: 840)
        let fmt = UIGraphicsImageRendererFormat()
        fmt.scale = 1.0
        fmt.opaque = true
        return UIGraphicsImageRenderer(size: size, format: fmt).image { ctx in
            let cg = ctx.cgContext
            UIColor(AppColors.surface).setFill()
            cg.fill(CGRect(origin: .zero, size: size))

            let titleAttrs: [NSAttributedString.Key: Any] = [
                .font: UIFont.systemFont(ofSize: 34, weight: .bold),
                .foregroundColor: UIColor(AppColors.onSurface)
            ]
            let subAttrs: [NSAttributedString.Key: Any] = [
                .font: UIFont.systemFont(ofSize: 22, weight: .medium),
                .foregroundColor: UIColor(AppColors.onSurfaceVariant)
            ]
            let bodyAttrs: [NSAttributedString.Key: Any] = [
                .font: UIFont.monospacedSystemFont(ofSize: 24, weight: .regular),
                .foregroundColor: UIColor(AppColors.onSurface)
            ]
            let boldBodyAttrs: [NSAttributedString.Key: Any] = [
                .font: UIFont.monospacedSystemFont(ofSize: 28, weight: .bold),
                .foregroundColor: UIColor(AppColors.onSurface)
            ]
            let accentAttrs: [NSAttributedString.Key: Any] = [
                .font: UIFont.systemFont(ofSize: 24, weight: .semibold),
                .foregroundColor: UIColor(AppColors.primary)
            ]

            func drawRule(y: CGFloat) {
                UIColor(AppColors.outlineStrong).setStroke()
                cg.setLineWidth(2)
                cg.move(to: CGPoint(x: 44, y: y))
                cg.addLine(to: CGPoint(x: size.width - 44, y: y))
                cg.strokePath()
            }

            switch self {
            case .cafeReceipt:
                ("金龍茶室 · 上海静安店" as NSString).draw(at: CGPoint(x: 44, y: 48), withAttributes: titleAttrs)
                ("JINLONG TEA HOUSE · 离线票据测试样本" as NSString).draw(at: CGPoint(x: 44, y: 98), withAttributes: subAttrs)
                drawRule(y: 146)
                ("日期 Date:   2027-01-02 14:25" as NSString).draw(at: CGPoint(x: 44, y: 170), withAttributes: bodyAttrs)
                ("单号 Order:  JL-20270102-0819" as NSString).draw(at: CGPoint(x: 44, y: 210), withAttributes: bodyAttrs)
                drawRule(y: 262)
                ("1. 龍井冷萃茶 x1       CNY 32.00" as NSString).draw(at: CGPoint(x: 44, y: 290), withAttributes: bodyAttrs)
                ("2. 鲜虾烧麦拼盘 x1     CNY 42.50" as NSString).draw(at: CGPoint(x: 44, y: 342), withAttributes: bodyAttrs)
                ("3. 桂花糕 x1           CNY 11.00" as NSString).draw(at: CGPoint(x: 44, y: 394), withAttributes: bodyAttrs)
                drawRule(y: 454)
                ("优惠券 Coupon:         无 (null)" as NSString).draw(at: CGPoint(x: 44, y: 482), withAttributes: subAttrs)
                ("实付总额 TOTAL:        CNY 85.50" as NSString).draw(at: CGPoint(x: 44, y: 534), withAttributes: boldBodyAttrs)
                drawRule(y: 596)
                ("支付方式: 线下扫码已付 (PAID)" as NSString).draw(at: CGPoint(x: 44, y: 626), withAttributes: accentAttrs)
                ("感谢惠顾 · 请保留小票作为报销凭证" as NSString).draw(at: CGPoint(x: 44, y: 678), withAttributes: subAttrs)

            case .hardwareSpec:
                ("端侧推理芯片参数对比卡" as NSString).draw(at: CGPoint(x: 44, y: 48), withAttributes: titleAttrs)
                ("PocketRT Offline Multimodal Test Card" as NSString).draw(at: CGPoint(x: 44, y: 98), withAttributes: subAttrs)
                drawRule(y: 146)
                ("芯片 A · Apple A15 (4GB RAM)" as NSString).draw(at: CGPoint(x: 44, y: 176), withAttributes: accentAttrs)
                ("  内存带宽:  34.1 GB/s (LPDDR4X)" as NSString).draw(at: CGPoint(x: 44, y: 220), withAttributes: bodyAttrs)
                ("  安全脏内存上限:  < 350 MB" as NSString).draw(at: CGPoint(x: 44, y: 262), withAttributes: bodyAttrs)
                ("  推荐模型:  0.5B-2B Q4_0 / Q4_K_M" as NSString).draw(at: CGPoint(x: 44, y: 304), withAttributes: bodyAttrs)
                drawRule(y: 368)
                ("芯片 B · Snapdragon 8 Elite (12GB)" as NSString).draw(at: CGPoint(x: 44, y: 398), withAttributes: accentAttrs)
                ("  内存带宽:  76.8 GB/s (LPDDR5X)" as NSString).draw(at: CGPoint(x: 44, y: 442), withAttributes: bodyAttrs)
                ("  GPU / NPU: Adreno 830 + HTP v79" as NSString).draw(at: CGPoint(x: 44, y: 484), withAttributes: bodyAttrs)
                ("  推荐模型:  1.7B-4B Q4_K_M / 35B Q2_K" as NSString).draw(at: CGPoint(x: 44, y: 526), withAttributes: bodyAttrs)
                drawRule(y: 590)
                ("关键机制: MAP_SHARED 只读权重零脏页" as NSString).draw(at: CGPoint(x: 44, y: 624), withAttributes: boldBodyAttrs)
            }
        }
    }
}
