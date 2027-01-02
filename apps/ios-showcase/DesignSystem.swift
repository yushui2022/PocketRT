import SwiftUI
import UIKit

/// PocketRT Editorial Architectural Design System (iOS / SwiftUI).
///
/// Quiet, high-craft pro-tool aesthetic:
/// - Warm gallery paper (#F7F6F2), pure white sheets (#FFFFFF), obsidian ink (#141413)
/// - Deep obsidian primary actions + restrained PocketRT terracotta vermilion (#C84B24, < 8% screen)
/// - Crisp architectural radii: Tag 4pt, Control 8pt, Panel 10pt (zero pill/capsule shapes anywhere)
/// - Hairline 1pt structural rules, tabular numerals, editorial underline tabs, zero card-in-card clutter

enum AppColors {
    static let bg               = Color(red: 0.969, green: 0.965, blue: 0.949) // #F7F6F2 warm alabaster paper
    static let surface          = Color.white                                   // #FFFFFF editorial sheet
    static let surfaceHigh      = Color(red: 0.937, green: 0.929, blue: 0.906) // #EFEDE7 warm stone fill
    static let outline          = Color(red: 0.078, green: 0.078, blue: 0.075).opacity(0.09)
    static let outlineStrong    = Color(red: 0.078, green: 0.078, blue: 0.075).opacity(0.18)
    static let onSurface        = Color(red: 0.078, green: 0.078, blue: 0.075) // #141413 obsidian ink
    static let onSurfaceVariant = Color(red: 0.361, green: 0.353, blue: 0.333) // #5C5A55 warm graphite
    static let muted            = Color(red: 0.549, green: 0.537, blue: 0.510) // #8C8982 technical index gray
    static let inkAction        = Color(red: 0.078, green: 0.078, blue: 0.075) // #141413 crisp black primary CTA
    static let primary          = Color(red: 0.784, green: 0.294, blue: 0.141) // #C84B24 PocketRT terracotta accent
    static let onPrimary        = Color.white
    static let primaryContainer = Color(red: 0.988, green: 0.953, blue: 0.937) // #FCF3EF soft terracotta wash
    static let success          = Color(red: 0.122, green: 0.388, blue: 0.259) // #1F6342 editorial forest green
    static let successContainer = Color(red: 0.933, green: 0.969, blue: 0.945) // #EEF7F1 quiet sage wash
    static let warning          = Color(red: 0.627, green: 0.310, blue: 0.067) // #A04F11 muted ochre
    static let warningContainer = Color(red: 0.992, green: 0.969, blue: 0.929) // #FDF7ED
    static let error            = Color(red: 0.659, green: 0.145, blue: 0.145) // #A82525 deep wine
    static let errorContainer   = Color(red: 0.992, green: 0.945, blue: 0.945) // #FDF1F1
    static let chartSecondary   = Color(red: 0.525, green: 0.514, blue: 0.490) // #86837D stone slate
    static let brandMark        = Color(red: 0.784, green: 0.294, blue: 0.141) // #C84B24 unified brand mark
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
    static let bar:     CGFloat = 1.5
    static let tag:     CGFloat = 4
    static let control: CGFloat = 8
    static let card:    CGFloat = 10
}

enum AppType {
    static let display   = Font.system(size: 30, weight: .semibold)
    static let editorial = Font.system(size: 24, weight: .semibold, design: .serif)
    static let headline  = Font.system(size: 22, weight: .semibold)
    static let title     = Font.system(size: 16, weight: .semibold)
    static let body      = Font.system(size: 15, weight: .regular)
    static let label     = Font.system(size: 13, weight: .medium)
    static let caption   = Font.system(size: 12, weight: .regular)
    static let micro     = Font.system(size: 11, weight: .medium, design: .monospaced)
    static let numeric   = Font.system(size: 14, weight: .semibold).monospacedDigit()
    static let heroNum   = Font.system(size: 34, weight: .semibold).monospacedDigit()
}

/// Ultra-subtle architectural drafting grid for quiet hero atmosphere (zero visual clutter).
struct AppEngineeringGridBackground: View {
    var spacing: CGFloat = 24

    var body: some View {
        Canvas { ctx, size in
            let lineColor = AppColors.onSurface.opacity(0.032)
            var path = Path()
            var x: CGFloat = 0
            while x <= size.width {
                path.move(to: CGPoint(x: x, y: 0))
                path.addLine(to: CGPoint(x: x, y: size.height))
                x += spacing
            }
            var y: CGFloat = 0
            while y <= size.height {
                path.move(to: CGPoint(x: 0, y: y))
                path.addLine(to: CGPoint(x: size.width, y: y))
                y += spacing
            }
            ctx.stroke(path, with: .color(lineColor), lineWidth: 0.75)
        }
        .allowsHitTesting(false)
    }
}

/// Crisp editorial white sheet with 1pt hairline border and optional 2pt top accent rule.
struct AppCard<Content: View>: View {
    let padding: CGFloat
    var topAccent: Color? = nil
    @ViewBuilder let content: () -> Content

    init(padding: CGFloat = AppSpacing.s16, topAccent: Color? = nil, @ViewBuilder content: @escaping () -> Content) {
        self.padding = padding
        self.topAccent = topAccent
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
        .overlay(alignment: .top) {
            if let accent = topAccent {
                Rectangle()
                    .fill(accent)
                    .frame(height: 2)
                    .padding(.horizontal, AppSpacing.s16)
            }
        }
        .overlay(
            RoundedRectangle(cornerRadius: AppRadius.card, style: .continuous)
                .stroke(AppColors.outline, lineWidth: 1)
        )
        .shadow(color: AppColors.onSurface.opacity(0.025), radius: 6, x: 0, y: 2)
    }
}

/// Editorial Underline Tab Strip — replaces chunky grey-box demo segmented controls.
struct AppUnderlineTabs<T: Hashable>: View {
    let items: [(title: String, value: T)]
    @Binding var selection: T
    var onChange: ((T) -> Void)? = nil

    var body: some View {
        HStack(spacing: 0) {
            ForEach(items, id: \.value) { item in
                let isSel = (selection == item.value)
                Button {
                    withAnimation(.easeOut(duration: 0.16)) {
                        selection = item.value
                        onChange?(item.value)
                    }
                } label: {
                    VStack(spacing: AppSpacing.s8) {
                        Text(item.title)
                            .font(Font.system(size: 13, weight: isSel ? .semibold : .regular))
                            .foregroundColor(isSel ? AppColors.onSurface : AppColors.onSurfaceVariant)
                            .lineLimit(1)
                            .minimumScaleFactor(0.85)
                            .padding(.top, AppSpacing.s4)
                        Rectangle()
                            .fill(isSel ? AppColors.primary : Color.clear)
                            .frame(height: 2)
                    }
                    .frame(maxWidth: .infinity)
                    .contentShape(Rectangle())
                }
            }
        }
        .overlay(alignment: .bottom) {
            AppDivider()
        }
    }
}

/// Quiet inline status indicator (`● label`) — replaces noisy colored pill badges.
struct AppStatusDot: View {
    let text: String
    var color: Color = AppColors.success

    var body: some View {
        HStack(spacing: 5) {
            Circle()
                .fill(color)
                .frame(width: 6, height: 6)
            Text(text)
                .font(Font.system(size: 12, weight: .medium).monospacedDigit())
                .foregroundColor(color)
                .lineLimit(1)
                .fixedSize(horizontal: true, vertical: false)
        }
    }
}

enum AppButtonVariant {
    case filled
    case accent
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
            .font((variant == .filled || variant == .accent) ? Font.system(size: 14, weight: .medium) : AppType.label)
            .foregroundColor(fgColor)
            .padding(.horizontal, (variant == .filled || variant == .accent) ? AppSpacing.s24 : AppSpacing.s12)
            .frame(maxWidth: fullWidth ? .infinity : nil)
            .frame(minHeight: (variant == .filled || variant == .accent) ? 46 : 38)
            .background(bgColor)
            .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous)
                    .stroke(borderColor, lineWidth: (variant == .outlined || variant == .tonal) ? 1 : 0)
            )
            .opacity(configuration.isPressed ? 0.86 : 1.0)
            .scaleEffect(configuration.isPressed ? 0.99 : 1.0)
            .animation(.easeOut(duration: 0.14), value: configuration.isPressed)
    }

    private var fgColor: Color {
        switch variant {
        case .filled:   return AppColors.onPrimary
        case .accent:   return AppColors.onPrimary
        case .tonal:    return AppColors.onSurface
        case .outlined: return AppColors.onSurface
        case .text:     return AppColors.onSurfaceVariant
        }
    }

    private var bgColor: Color {
        switch variant {
        case .filled:   return AppColors.inkAction
        case .accent:   return AppColors.primary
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

/// 4pt architectural micro-tag — flat, quiet, single-line, zero puffy pills.
struct AppTag: View {
    let text: String
    var fg: Color = AppColors.onSurfaceVariant
    var bg: Color = AppColors.surfaceHigh

    var body: some View {
        Text(text)
            .font(Font.system(size: 11, weight: .medium).monospacedDigit())
            .foregroundColor(fg)
            .lineLimit(1)
            .fixedSize(horizontal: true, vertical: false)
            .padding(.horizontal, 6)
            .padding(.vertical, 3)
            .background(bg)
            .clipShape(RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous)
                    .stroke(AppColors.outline, lineWidth: 0.75)
            )
    }
}

/// Crisp inline option selector with hairline active state.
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
            HStack(spacing: 2) {
                ForEach(options, id: \.value) { opt in
                    let isSel = (selection == opt.value)
                    Button {
                        withAnimation(.easeOut(duration: 0.14)) { selection = opt.value }
                    } label: {
                        Text(opt.title)
                            .font(Font.system(size: 12, weight: isSel ? .semibold : .regular).monospacedDigit())
                            .foregroundColor(isSel ? AppColors.onSurface : AppColors.onSurfaceVariant)
                            .padding(.horizontal, AppSpacing.s8)
                            .frame(height: 28)
                            .background(isSel ? AppColors.surface : Color.clear)
                            .clipShape(RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous))
                            .overlay(
                                RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous)
                                    .stroke(isSel ? AppColors.outlineStrong : Color.clear, lineWidth: 1)
                            )
                    }
                }
            }
            .padding(3)
            .background(AppColors.surfaceHigh)
            .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
        }
        .frame(minHeight: 46)
    }
}

/// Quiet editorial section heading with optional monospaced section code (`01`, `SPEC`, etc.).
struct AppSectionHeader: View {
    let title: String
    var index: String? = nil

    var body: some View {
        HStack(spacing: AppSpacing.s8) {
            if let index {
                Text(index)
                    .font(AppType.micro)
                    .foregroundColor(AppColors.primary)
            }
            Text(title)
                .font(Font.system(size: 12, weight: .semibold))
                .foregroundColor(AppColors.onSurfaceVariant)
                .tracking(0.3)
        }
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
    var tint: Color = AppColors.inkAction

    var body: some View {
        GeometryReader { geo in
            ZStack(alignment: .leading) {
                RoundedRectangle(cornerRadius: AppRadius.bar, style: .continuous)
                    .fill(AppColors.surfaceHigh)
                RoundedRectangle(cornerRadius: AppRadius.bar, style: .continuous)
                    .fill(tint)
                    .frame(width: max(3, geo.size.width * CGFloat(max(0.02, min(1.0, ratio)))))
            }
        }
        .frame(height: 3)
    }
}

/// Clean tabular key-value row (52pt rhythm, hairline separator, 3pt precision indicator).
struct AppMetricRow: View {
    let label: String
    let value: String
    var valueColor: Color = AppColors.onSurface
    var ratio: Double? = nil
    var showDivider: Bool = true

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(alignment: .firstTextBaseline, spacing: AppSpacing.s12) {
                Text(label)
                    .font(AppType.label)
                    .foregroundColor(AppColors.onSurfaceVariant)
                    .lineLimit(1)
                Spacer(minLength: AppSpacing.s8)
                Text(value)
                    .font(AppType.numeric)
                    .foregroundColor(valueColor)
                    .lineLimit(1)
            }
            if let r = ratio {
                AppRatioBar(ratio: r, tint: valueColor == AppColors.onSurface ? AppColors.inkAction : valueColor)
            }
        }
        .frame(minHeight: 30, alignment: .center)
        .padding(.vertical, 11)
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
                            .fill(AppColors.inkAction)
                            .frame(width: max(2, geo.size.width * CGFloat(min(1.0, arenaMB / denom))))
                    }
                    if otherMB > 0.1 {
                        Rectangle()
                            .fill(AppColors.chartSecondary.opacity(0.45))
                            .frame(width: max(2, geo.size.width * CGFloat(min(1.0, otherMB / denom))))
                    }
                    Spacer(minLength: 0)
                }
                .background(AppColors.surfaceHigh)
                .clipShape(RoundedRectangle(cornerRadius: AppRadius.bar, style: .continuous))
            }
            .frame(height: 5)

            Text(String(format: "KV %.1f MB · Arena %.1f MB · Runtime %.1f MB / %.0f MB",
                        kvMB, arenaMB, otherMB, budgetMB))
                .font(Font.system(size: 11, weight: .regular).monospacedDigit())
                .foregroundColor(AppColors.onSurfaceVariant)
        }
    }
}

/// Comparison metric row: label + "Local vs Ref" + clean monospaced delta.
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

        HStack(spacing: AppSpacing.s12) {
            VStack(alignment: .leading, spacing: 3) {
                Text(label)
                    .font(AppType.label)
                    .foregroundColor(AppColors.onSurface)
                Text("\(localStr)  vs  \(refStr)")
                    .font(Font.system(size: 12, weight: .regular).monospacedDigit())
                    .foregroundColor(AppColors.onSurfaceVariant)
            }
            Spacer(minLength: AppSpacing.s8)
            Text(String(format: "%@%.1f%%", deltaPct >= 0 ? "+" : "", deltaPct))
                .font(Font.system(size: 12, weight: .semibold).monospacedDigit())
                .foregroundColor(fg)
        }
        .padding(.vertical, 11)
        .overlay(alignment: .bottom) {
            if showDivider { AppDivider() }
        }
    }
}

/// Minimalist Editorial Curve Chart: 1.75pt obsidian/terracotta curve, faint wash, 3 hairline guides.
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

                    let dashStyle = StrokeStyle(lineWidth: 0.75, dash: [3, 4])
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
                                   style: StrokeStyle(lineWidth: 1.5, lineCap: .round, dash: [6, 4]))
                    }

                    let area = buildPath(pts: values, width: size.width, padTop: padTop, chartH: chartH, lo: lo, span: span, closeArea: true)
                    let line = buildPath(pts: values, width: size.width, padTop: padTop, chartH: chartH, lo: lo, span: span, closeArea: false)

                    ctx.fill(
                        area,
                        with: .linearGradient(
                            Gradient(colors: [AppColors.primary.opacity(0.14), AppColors.primary.opacity(0.0)]),
                            startPoint: CGPoint(x: 0, y: padTop),
                            endPoint: CGPoint(x: 0, y: padTop + chartH)
                        )
                    )
                    ctx.stroke(
                        line,
                        with: .color(AppColors.primary),
                        style: StrokeStyle(lineWidth: 1.75, lineCap: .round, lineJoin: .round)
                    )

                    if showDots {
                        let n = values.count
                        for i in 0..<n {
                            let x = size.width * CGFloat(i) / CGFloat(n - 1)
                            let norm = CGFloat(max(0, min(1, (values[i] - lo) / span)))
                            let y = padTop + chartH * (1 - norm)
                            let rect = CGRect(x: x - 2.5, y: y - 2.5, width: 5, height: 5)
                            ctx.fill(Path(ellipseIn: rect), with: .color(AppColors.inkAction))
                        }
                    }
                }
                .frame(height: 108)

                if let labels = xLabels, labels.count == values.count {
                    HStack {
                        ForEach(Array(labels.enumerated()), id: \.offset) { idx, lbl in
                            if idx > 0 { Spacer() }
                            Text(lbl)
                        }
                    }
                    .font(Font.system(size: 11, weight: .regular).monospacedDigit())
                    .foregroundColor(AppColors.muted)
                } else {
                    HStack {
                        Text("tok 1")
                        Spacer()
                        Text("tok \(values.count / 2 + 1)")
                        Spacer()
                        Text("tok \(values.count)")
                    }
                    .font(Font.system(size: 11, weight: .regular).monospacedDigit())
                    .foregroundColor(AppColors.muted)
                }
            }
        }
    }
}

/// Crisp vector PocketRT Kangaroo brand mark on warm paper tile.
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
        p.move(to: pt(73.5, 75.5))
        p.addCurve(to: pt(13.0, 92.5), control1: pt(57.5, 91.5), control2: pt(35.5, 99.5))
        p.addCurve(to: pt(2.0, 79.8),  control1: pt(6.5, 90.5),  control2: pt(2.5, 85.2))
        p.addCurve(to: pt(22.5, 82.6), control1: pt(7.5, 82.8),  control2: pt(14.5, 84.0))
        p.addCurve(to: pt(67.8, 53.0), control1: pt(39.5, 79.8), control2: pt(55.2, 69.5))
        p.addCurve(to: pt(73.5, 75.5), control1: pt(67.0, 61.8), control2: pt(69.2, 69.8))
        p.closeSubpath()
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
        let eyeC = pt(142.0, 27.8)
        let eyeR = 3.4 * scale
        p.addEllipse(in: CGRect(x: eyeC.x - eyeR, y: eyeC.y - eyeR, width: eyeR * 2, height: eyeR * 2))
        p.move(to: pt(120.8, 57.4))
        p.addCurve(to: pt(93.0, 78.4),  control1: pt(116.0, 69.0), control2: pt(106.2, 76.4))
        p.addCurve(to: pt(117.0, 57.0), control1: pt(96.8, 75.5),  control2: pt(108.4, 71.2))
        p.addCurve(to: pt(120.8, 57.4), control1: pt(118.2, 55.0), control2: pt(121.4, 55.6))
        p.closeSubpath()
        p.move(to: pt(134.2, 47.4))
        p.addLine(to: pt(146.2, 51.4))
        p.addCurve(to: pt(148.0, 56.8), control1: pt(148.8, 52.2), control2: pt(149.4, 54.6))
        p.addLine(to: pt(143.2, 63.4))
        p.addCurve(to: pt(139.8, 62.0), control1: pt(142.0, 65.0), control2: pt(139.4, 64.2))
        p.addLine(to: pt(141.6, 56.2))
        p.addLine(to: pt(132.6, 54.4))
        p.closeSubpath()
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
        .background(AppColors.surface)
        .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous)
                .stroke(AppColors.outline, lineWidth: 1)
        )
    }
}

/// Architectural chat bubble shape (10pt corners + 3pt speaker anchor — crisp, non-capsule).
struct AppChatBubbleShape: Shape {
    let isUser: Bool

    func path(in rect: CGRect) -> Path {
        let tl: CGFloat = isUser ? AppRadius.card : 3
        let tr: CGFloat = AppRadius.card
        let br: CGFloat = isUser ? 3 : AppRadius.card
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

/// Editorial collapsible reasoning trace block with 2pt left terracotta accent rule.
struct AppThinkDisclosure: View {
    let thought: String
    let isStreaming: Bool
    var durationSec: Double = 0
    @State private var expanded: Bool = false

    private var headerTitle: String {
        if isStreaming { return "深度思考中..." }
        if durationSec > 0.05 { return String(format: "已深度思考（%.1fs）", durationSec) }
        return "思考过程"
    }

    var body: some View {
        VStack(alignment: .leading, spacing: AppSpacing.s8) {
            Button {
                withAnimation(.easeOut(duration: 0.15)) { expanded.toggle() }
            } label: {
                HStack(spacing: AppSpacing.s8) {
                    Text(headerTitle)
                        .font(AppType.caption)
                        .foregroundColor(AppColors.onSurfaceVariant)
                    Spacer()
                    Image(systemName: expanded || isStreaming ? "chevron.up" : "chevron.down")
                        .font(.system(size: 10, weight: .medium))
                        .foregroundColor(AppColors.muted)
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
        .padding(.leading, AppSpacing.s12)
        .padding(.vertical, AppSpacing.s4)
        .overlay(alignment: .leading) {
            Rectangle()
                .fill(AppColors.primary.opacity(0.65))
                .frame(width: 2)
        }
    }
}

/// Structured In-Chat Ledger Card for Offline Tool Calling & Jump-Ahead Receipt JSON.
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
                Text(kind == "tool" ? "OFFLINE ACTION" : "JUMP-AHEAD JSON")
                    .font(AppType.micro)
                    .foregroundColor(AppColors.primary)
                Spacer()
                if jumpAheadTokens > 0 {
                    AppStatusDot(text: "跳步 +\(jumpAheadTokens) tok", color: AppColors.success)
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
                            .foregroundColor(AppColors.onSurface)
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
                    Text(executed ? "✓ 已在本地执行" : (kind == "tool" ? "确认执行" : "记入账本"))
                        .font(AppType.caption)
                        .foregroundColor(executed ? AppColors.success : AppColors.onPrimary)
                        .padding(.horizontal, AppSpacing.s12)
                        .frame(height: 30)
                        .background(executed ? AppColors.successContainer : AppColors.inkAction)
                        .clipShape(RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous))
                }
                Spacer()
                if forwardSteps > 0 {
                    Text("\(forwardSteps) 步前向")
                        .font(AppType.micro)
                        .foregroundColor(AppColors.muted)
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

/// Clean native Markdown & fenced-code-block renderer.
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
                        Text("—")
                            .font(AppType.caption)
                            .foregroundColor(AppColors.muted)
                            .padding(.top, 2)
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
                Text(language.uppercased())
                    .font(AppType.micro)
                    .foregroundColor(AppColors.muted)
                Spacer()
                Button(copied ? "已复制" : "复制") {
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
        VStack(alignment: .leading, spacing: AppSpacing.s8) {
            Text(title)
                .font(AppType.title)
                .foregroundColor(AppColors.onSurface)
            Text(message)
                .font(AppType.caption)
                .foregroundColor(AppColors.onSurfaceVariant)
                .lineSpacing(3)
                .fixedSize(horizontal: false, vertical: true)
            if let actionTitle, let action {
                Button(actionTitle, action: action)
                    .buttonStyle(AppButtonStyle(.outlined))
                    .padding(.top, AppSpacing.s4)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(.vertical, AppSpacing.s8)
    }
}

/// Editorial 3-column hairline ledger strip (top & bottom 1pt rules, zero puffy box).
struct AppStatStripItem: Identifiable {
    let id = UUID()
    let label: String
    let value: String
    var valueColor: Color = AppColors.onSurface
}

struct AppStatStrip: View {
    let items: [AppStatStripItem]

    var body: some View {
        VStack(spacing: 0) {
            AppDivider()
            HStack(spacing: 0) {
                ForEach(Array(items.enumerated()), id: \.element.id) { idx, item in
                    if idx > 0 {
                        Rectangle()
                            .fill(AppColors.outline)
                            .frame(width: 1, height: 26)
                    }
                    VStack(alignment: .leading, spacing: 2) {
                        Text(item.value)
                            .font(Font.system(size: 16, weight: .semibold).monospacedDigit())
                            .foregroundColor(item.valueColor)
                            .lineLimit(1)
                            .minimumScaleFactor(0.8)
                        Text(item.label)
                            .font(Font.system(size: 11, weight: .regular))
                            .foregroundColor(AppColors.muted)
                            .lineLimit(1)
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(.horizontal, idx == 0 ? 0 : AppSpacing.s12)
                }
            }
            .padding(.vertical, AppSpacing.s12)
            AppDivider()
        }
    }
}

/// Programmatic high-DPI vector test image renderer for offline Simulator / no-camera VLM demos.
enum AppOfflineSampleImage {
    case cafeReceipt
    case hardwareSpec

    var title: String {
        switch self {
        case .cafeReceipt:  return "消费小票"
        case .hardwareSpec: return "芯片规格卡"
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
                cg.setLineWidth(1.5)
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
