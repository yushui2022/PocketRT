import SwiftUI

/// PocketRT Enterprise Design System Tokens & Primitives (iOS / SwiftUI).
///
/// Follows strict visual discipline:
/// - Semantic color tokens only (no raw hex/rainbow colors in feature views; brand <= 10% screen)
/// - Strict 4pt grid spacing (4 / 8 / 12 / 16 / 24 / 32)
/// - Strict radii: Tag 8pt, Control 12pt, Card 16pt (ZERO Capsule() anywhere)
/// - Weights strictly regular (400), medium (500), semibold (600) + tabular digits
/// - Flat surface hierarchy with 1pt hairline outline (no heavy shadows, no nested cards)

enum AppColors {
    static let bg               = Color(red: 0.055, green: 0.067, blue: 0.086) // #0E1116
    static let surface          = Color(red: 0.086, green: 0.106, blue: 0.133) // #161B22
    static let surfaceHigh      = Color(red: 0.122, green: 0.149, blue: 0.188) // #1F2630
    static let outline          = Color.white.opacity(0.08)
    static let outlineStrong    = Color.white.opacity(0.14)
    static let onSurface        = Color(red: 0.941, green: 0.953, blue: 0.973) // #F0F3F8
    static let onSurfaceVariant = Color(red: 0.608, green: 0.639, blue: 0.690) // #9BA3B0
    static let primary          = Color(red: 0.231, green: 0.510, blue: 0.965) // #3B82F6
    static let onPrimary        = Color.white
    static let primaryContainer = Color(red: 0.102, green: 0.165, blue: 0.259) // #1A2A42
    static let success          = Color(red: 0.133, green: 0.773, blue: 0.369) // #22C55E
    static let warning          = Color(red: 0.961, green: 0.620, blue: 0.043) // #F59E0B
    static let error            = Color(red: 0.937, green: 0.267, blue: 0.267) // #EF4444
    static let errorContainer   = Color(red: 0.196, green: 0.094, blue: 0.106) // #32181B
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
        case .outlined: return Color.clear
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
