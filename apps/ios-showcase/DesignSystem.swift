import SwiftUI
import UIKit

/// PocketRT Precision Software Design Tokens (aligned with Moltskin-Browser `tokens.css`).
///
/// Architectural rules:
/// - All raw `Color(red:...)` values live strictly in this file; every component & view consumes semantic tokens.
/// - Crisp Enterprise Light slate-white palette (`#F5F7FB` canvas, `#FFFFFF` panels, `#DFE5EF` hairlines).
/// - Runtime-switchable accent presets (`Slate`, `Blue`, `Pine`, `Emerald`, `Amber`) just like Moltskin `data-accent`.
/// - Crisp architectural radii (5 / 7 / 9 / 12pt) with zero pill/capsule shapes.

enum MSAccentPreset: String, CaseIterable, Identifiable {
    case slate   = "slate"
    case blue    = "blue"
    case pine    = "pine"
    case emerald = "emerald"
    case amber   = "amber"

    var id: String { rawValue }

    var title: String {
        switch self {
        case .slate:   return "石板黑"
        case .blue:    return "钴蓝"
        case .pine:    return "松青"
        case .emerald: return "翠绿"
        case .amber:   return "琥珀"
        }
    }

    var primaryBg: Color {
        switch self {
        case .slate:   return AppColors.slatePrimary
        case .blue:    return AppColors.bluePrimary
        case .pine:    return AppColors.pinePrimary
        case .emerald: return AppColors.emeraldPrimary
        case .amber:   return AppColors.amberPrimary
        }
    }

    var strong: Color {
        switch self {
        case .slate:   return AppColors.slateStrong
        case .blue:    return AppColors.blueStrong
        case .pine:    return AppColors.pineStrong
        case .emerald: return AppColors.emeraldStrong
        case .amber:   return AppColors.amberStrong
        }
    }

    var softBg: Color {
        switch self {
        case .slate:   return AppColors.slateSoft
        case .blue:    return AppColors.blueSoft
        case .pine:    return AppColors.pineSoft
        case .emerald: return AppColors.emeraldSoft
        case .amber:   return AppColors.amberSoft
        }
    }

    var softBorder: Color {
        switch self {
        case .slate:   return AppColors.slateBorder
        case .blue:    return AppColors.blueBorder
        case .pine:    return AppColors.pineBorder
        case .emerald: return AppColors.emeraldBorder
        case .amber:   return AppColors.amberBorder
        }
    }
}

final class MSThemeStore: ObservableObject {
    @Published var accent: MSAccentPreset = .slate {
        didSet {
            UserDefaults.standard.set(accent.rawValue, forKey: "pocketrt.ui.accent")
            AppColors.activeAccent = accent
        }
    }

    init() {
        if let raw = UserDefaults.standard.string(forKey: "pocketrt.ui.accent"),
           let preset = MSAccentPreset(rawValue: raw) {
            self.accent = preset
            AppColors.activeAccent = preset
        }
    }
}

enum AppColors {
    static var activeAccent: MSAccentPreset = .slate

    // Surface & Canvas Hierarchy (Moltskin `tokens.css`)
    static let bg               = Color(red: 0.961, green: 0.969, blue: 0.984) // #F5F7FB
    static let surface          = Color.white                                   // #FFFFFF
    static let surfaceSubtle    = Color(red: 0.973, green: 0.980, blue: 0.988) // #F8FAFC (--panel-2)
    static let surfaceHigh      = Color(red: 0.933, green: 0.949, blue: 0.969) // #EEF2F7 (--raised)
    static let outline          = Color(red: 0.875, green: 0.898, blue: 0.937) // #DFE5EF (--border)
    static let outlineSoft      = Color(red: 0.929, green: 0.945, blue: 0.969) // #EDF1F7 (--border-soft)
    static let outlineStrong    = Color(red: 0.796, green: 0.835, blue: 0.882) // #CBD5E1

    // Typography Ink Hierarchy
    static let onSurface        = Color(red: 0.059, green: 0.090, blue: 0.165) // #0F172A (--text)
    static let onSurfaceVariant = Color(red: 0.278, green: 0.333, blue: 0.412) // #475569 (--muted)
    static let muted            = Color(red: 0.392, green: 0.455, blue: 0.545) // #64748B (--dim)

    // Accent Presets (Moltskin `data-accent`)
    static let slatePrimary     = Color(red: 0.149, green: 0.176, blue: 0.227) // #262D3A
    static let slateStrong      = Color(red: 0.094, green: 0.114, blue: 0.153) // #181D27
    static let slateSoft        = Color(red: 0.945, green: 0.961, blue: 0.976) // #F1F5F9
    static let slateBorder      = Color(red: 0.796, green: 0.835, blue: 0.882) // #CBD5E1

    static let bluePrimary      = Color(red: 0.145, green: 0.388, blue: 0.922) // #2563EB
    static let blueStrong       = Color(red: 0.114, green: 0.306, blue: 0.847) // #1D4ED8
    static let blueSoft         = Color(red: 0.937, green: 0.965, blue: 1.000) // #EFF6FF
    static let blueBorder       = Color(red: 0.749, green: 0.859, blue: 0.996) // #BFDBFE

    static let pinePrimary      = Color(red: 0.090, green: 0.384, blue: 0.318) // #176251
    static let pineStrong       = Color(red: 0.067, green: 0.294, blue: 0.243) // #114B3E
    static let pineSoft         = Color(red: 0.933, green: 0.969, blue: 0.957) // #EEF7F4
    static let pineBorder       = Color(red: 0.710, green: 0.839, blue: 0.800) // #B5D6CC

    static let emeraldPrimary   = Color(red: 0.020, green: 0.588, blue: 0.412) // #059669
    static let emeraldStrong    = Color(red: 0.016, green: 0.471, blue: 0.341) // #047857
    static let emeraldSoft      = Color(red: 0.925, green: 0.992, blue: 0.961) // #ECFDF5
    static let emeraldBorder    = Color(red: 0.655, green: 0.953, blue: 0.816) // #A7F3D0

    static let amberPrimary     = Color(red: 0.851, green: 0.467, blue: 0.024) // #D97706
    static let amberStrong      = Color(red: 0.706, green: 0.325, blue: 0.035) // #B45309
    static let amberSoft        = Color(red: 1.000, green: 0.984, blue: 0.922) // #FFFBEB
    static let amberBorder      = Color(red: 0.992, green: 0.902, blue: 0.541) // #FDE68A

    // Active Accent Aliases
    static var inkAction: Color        { activeAccent.primaryBg }
    static var primary: Color          { activeAccent.primaryBg }
    static var primaryStrong: Color    { activeAccent.strong }
    static var primaryContainer: Color { activeAccent.softBg }
    static var primaryBorder: Color    { activeAccent.softBorder }
    static let onPrimary               = Color.white

    // Semantic Status Tokens (Moltskin `.ops-badge`)
    static let success          = Color(red: 0.082, green: 0.502, blue: 0.239) // #15803D (--ok)
    static let successText      = Color(red: 0.086, green: 0.396, blue: 0.204) // #166534
    static let successContainer = Color(red: 0.941, green: 0.992, blue: 0.957) // #F0FDF4
    static let successBorder    = Color(red: 0.733, green: 0.969, blue: 0.816) // #BBF7D0

    static let warning          = Color(red: 0.706, green: 0.325, blue: 0.035) // #B45309 (--warn)
    static let warningText      = Color(red: 0.573, green: 0.251, blue: 0.055) // #92400E
    static let warningContainer = Color(red: 1.000, green: 0.984, blue: 0.922) // #FFFBEB
    static let warningBorder    = Color(red: 0.992, green: 0.902, blue: 0.541) // #FDE68A

    static let error            = Color(red: 0.863, green: 0.149, blue: 0.149) // #DC2626 (--err)
    static let errorText        = Color(red: 0.600, green: 0.106, blue: 0.106) // #991B1B
    static let errorContainer   = Color(red: 0.996, green: 0.949, blue: 0.949) // #FEF2F2
    static let errorBorder      = Color(red: 0.996, green: 0.792, blue: 0.792) // #FECACA

    // Chart Series Tokens (multi-series distinction like Moltskin Codex Analytics)
    static let chartPrimary     = Color(red: 0.145, green: 0.388, blue: 0.922) // #2563EB
    static let chartSecondary   = Color(red: 0.392, green: 0.455, blue: 0.545) // #64748B
    static let chartEmerald     = Color(red: 0.063, green: 0.725, blue: 0.506) // #10B981
    static let chartAmber       = Color(red: 0.851, green: 0.467, blue: 0.024) // #D97706
    static let chartViolet      = Color(red: 0.486, green: 0.227, blue: 0.929) // #7C3AED

    // Brand Mark Color (PocketRT Kangaroo)
    static let brandMark        = Color(red: 0.784, green: 0.294, blue: 0.141) // #C84B24
    static let shadowColor      = Color(red: 0.059, green: 0.090, blue: 0.165) // #0F172A for crisp shadows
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
    static let tag:     CGFloat = 5   // Moltskin --r-xs
    static let control: CGFloat = 7   // Moltskin --r-sm
    static let card:    CGFloat = 10  // Moltskin panel radius
    static let modal:   CGFloat = 12
}

enum AppType {
    static let display   = Font.system(size: 26, weight: .bold)
    static let editorial = Font.system(size: 22, weight: .semibold)
    static let headline  = Font.system(size: 20, weight: .semibold)
    static let title     = Font.system(size: 15, weight: .semibold)
    static let body      = Font.system(size: 14, weight: .regular)
    static let label     = Font.system(size: 13, weight: .medium)
    static let caption   = Font.system(size: 12, weight: .regular)
    static let micro     = Font.system(size: 11, weight: .medium).monospacedDigit()
    static let mono      = Font.system(size: 11.5, weight: .regular, design: .monospaced)
    static let numeric   = Font.system(size: 14, weight: .semibold).monospacedDigit()
    static let heroNum   = Font.system(size: 28, weight: .bold).monospacedDigit()
}

/// Crisp vector PocketRT Kangaroo brand mark inside a Moltskin framed icon tile.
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
        .background(
            LinearGradient(
                colors: [AppColors.surface, AppColors.surfaceSubtle],
                startPoint: .top,
                endPoint: .bottom
            )
        )
        .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous)
                .stroke(AppColors.outline, lineWidth: 1)
        )
        .shadow(color: AppColors.shadowColor.opacity(0.04), radius: 2, x: 0, y: 1)
    }
}

/// Programmatic high-DPI vector test image renderer for offline Simulator / no-camera VLM workbenches.
enum AppOfflineSampleImage {
    case cafeReceipt
    case airportRailReceipt
    case stationeryReceipt
    case hardwareSpec

    static var batchReceipts: [AppOfflineSampleImage] {
        [.cafeReceipt, .airportRailReceipt, .stationeryReceipt]
    }

    var title: String {
        switch self {
        case .cafeReceipt:        return "消费小票"
        case .airportRailReceipt: return "机场快线票"
        case .stationeryReceipt:  return "办公采购单"
        case .hardwareSpec:       return "芯片规格卡"
        }
    }

    var fileLabel: String {
        switch self {
        case .cafeReceipt:        return "金龍茶室_静安店.png"
        case .airportRailReceipt: return "虹桥机场快线_车票.png"
        case .stationeryReceipt:  return "海蓝文具书社_采购单.png"
        case .hardwareSpec:       return "移动端芯片参数卡.png"
        }
    }

    var defaultQuestion: String {
        switch self {
        case .cafeReceipt:        return "识别这张小票的商户名称、日期、消费明细和实付总金额。"
        case .airportRailReceipt: return "识别这张交通票据的出发到达站、日期和实付总金额。"
        case .stationeryReceipt:  return "识别这张办公采购小票的商户名、清单条目与实付总额。"
        case .hardwareSpec:       return "对比图中两款移动端芯片的内存带宽和推荐量化方案，用两句话总结。"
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
                .foregroundColor: UIColor(AppColors.chartPrimary)
            ]

            func drawRule(y: CGFloat) {
                UIColor(AppColors.outline).setStroke()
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

            case .airportRailReceipt:
                ("虹桥机场快线 · 交通凭证" as NSString).draw(at: CGPoint(x: 44, y: 48), withAttributes: titleAttrs)
                ("HONGQIAO EXPRESS · 离线差旅样本" as NSString).draw(at: CGPoint(x: 44, y: 98), withAttributes: subAttrs)
                drawRule(y: 146)
                ("日期 Date:   2027-01-02 09:10" as NSString).draw(at: CGPoint(x: 44, y: 170), withAttributes: bodyAttrs)
                ("车次 Trip:   HQ-0910-A2" as NSString).draw(at: CGPoint(x: 44, y: 210), withAttributes: bodyAttrs)
                drawRule(y: 262)
                ("1. 静安寺 → 虹桥T2     CNY 50.00" as NSString).draw(at: CGPoint(x: 44, y: 290), withAttributes: bodyAttrs)
                ("2. 快速安检通道券 x1   CNY 14.00" as NSString).draw(at: CGPoint(x: 44, y: 342), withAttributes: bodyAttrs)
                drawRule(y: 414)
                ("优惠券 Coupon:         无 (null)" as NSString).draw(at: CGPoint(x: 44, y: 444), withAttributes: subAttrs)
                ("实付总额 TOTAL:        CNY 64.00" as NSString).draw(at: CGPoint(x: 44, y: 496), withAttributes: boldBodyAttrs)
                drawRule(y: 558)
                ("支付方式: 交通卡已扣款 (PAID)" as NSString).draw(at: CGPoint(x: 44, y: 590), withAttributes: accentAttrs)
                ("电子报销专用 · 仅作差旅核销凭证" as NSString).draw(at: CGPoint(x: 44, y: 642), withAttributes: subAttrs)

            case .stationeryReceipt:
                ("海蓝文具书社 · 采购单" as NSString).draw(at: CGPoint(x: 44, y: 48), withAttributes: titleAttrs)
                ("OCEAN BLUE STATIONERY · 办公耗材" as NSString).draw(at: CGPoint(x: 44, y: 98), withAttributes: subAttrs)
                drawRule(y: 146)
                ("日期 Date:   2027-01-02 16:40" as NSString).draw(at: CGPoint(x: 44, y: 170), withAttributes: bodyAttrs)
                ("流水 Order:  OB-20270102-331" as NSString).draw(at: CGPoint(x: 44, y: 210), withAttributes: bodyAttrs)
                drawRule(y: 262)
                ("1. A4 工程绘图纸 x2    CNY 56.00" as NSString).draw(at: CGPoint(x: 44, y: 290), withAttributes: bodyAttrs)
                ("2. 0.5mm 针管笔盒装    CNY 48.00" as NSString).draw(at: CGPoint(x: 44, y: 342), withAttributes: bodyAttrs)
                ("3. 活页索引夹 x2       CNY 24.00" as NSString).draw(at: CGPoint(x: 44, y: 394), withAttributes: bodyAttrs)
                drawRule(y: 454)
                ("优惠券 Coupon:         VIP10" as NSString).draw(at: CGPoint(x: 44, y: 482), withAttributes: subAttrs)
                ("实付总额 TOTAL:        CNY 128.00" as NSString).draw(at: CGPoint(x: 44, y: 534), withAttributes: boldBodyAttrs)
                drawRule(y: 596)
                ("支付方式: 企业微信已付 (PAID)" as NSString).draw(at: CGPoint(x: 44, y: 626), withAttributes: accentAttrs)
                ("办公物资采购凭据 · 7日内可换货" as NSString).draw(at: CGPoint(x: 44, y: 678), withAttributes: subAttrs)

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
