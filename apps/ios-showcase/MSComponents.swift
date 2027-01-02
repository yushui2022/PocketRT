import SwiftUI
import Charts
import UIKit

/// PocketRT Shared Reusable UI Component Library (inspired by Moltskin-Browser + ORG2 Component System).
///
/// Every view in `apps/ios-showcase` composes strictly from these parameterized primitives:
/// - Actions & Status: `MSButton`, `MSBadge`, `MSDivider`, `MSFramedIcon`
/// - Layout & Navigation: `MSPageHeader`, `MSPanel`, `MSFilterTabBar`, `MSSearchField`, `MSSegmentedControl`
/// - Operational Data: `MSQuotaBarCard` (10-tick discrete usage bar), `MSDataRow`, `MSMetricRow`, `MSCompareRow`, `MSEmptyState`
/// - Agent & Workflow: `MSExecutionTrace`, `MSApprovalCard`, `MSComposerShell`, `MSThinkDisclosure`, `MSMarkdownView`
/// - Native Swift Charts: `MSMetricLineChart`, `MSCompareBarChart`, `MSBreakdownGrid`, `MSMemoryBreakdownBar`

// MARK: - 1. Semantic Tone & Core Primitives

enum MSTone {
    case neutral
    case accent
    case ok
    case warn
    case danger

    var fg: Color {
        switch self {
        case .neutral: return AppColors.onSurfaceVariant
        case .accent:  return AppColors.primaryStrong
        case .ok:      return AppColors.successText
        case .warn:    return AppColors.warningText
        case .danger:  return AppColors.errorText
        }
    }

    var dot: Color {
        switch self {
        case .neutral: return AppColors.muted
        case .accent:  return AppColors.primary
        case .ok:      return AppColors.success
        case .warn:    return AppColors.warning
        case .danger:  return AppColors.error
        }
    }

    var bg: Color {
        switch self {
        case .neutral: return AppColors.surfaceSubtle
        case .accent:  return AppColors.primaryContainer
        case .ok:      return AppColors.successContainer
        case .warn:    return AppColors.warningContainer
        case .danger:  return AppColors.errorContainer
        }
    }

    var border: Color {
        switch self {
        case .neutral: return AppColors.outline
        case .accent:  return AppColors.primaryBorder
        case .ok:      return AppColors.successBorder
        case .warn:    return AppColors.warningBorder
        case .danger:  return AppColors.errorBorder
        }
    }
}

struct MSDivider: View {
    var strong: Bool = false
    var body: some View {
        Rectangle()
            .fill(strong ? AppColors.outline : AppColors.outlineSoft)
            .frame(height: 1)
    }
}

/// Moltskin `.ops-badge`: 21pt crisp micro-badge with optional live status dot & icon.
struct MSBadge: View {
    let text: String
    var tone: MSTone = .neutral
    var dot: Bool = false
    var icon: String? = nil

    var body: some View {
        HStack(spacing: 4) {
            if dot {
                Circle()
                    .fill(tone.dot)
                    .frame(width: 6, height: 6)
            }
            if let icon {
                Image(systemName: icon)
                    .font(.system(size: 10, weight: .semibold))
            }
            Text(text)
                .font(Font.system(size: 11, weight: .medium).monospacedDigit())
                .lineLimit(1)
                .fixedSize(horizontal: true, vertical: false)
        }
        .foregroundColor(tone.fg)
        .padding(.horizontal, 7)
        .frame(height: 21)
        .background(tone.bg)
        .clipShape(RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous)
                .stroke(tone.border, lineWidth: 1)
        )
    }
}

/// Moltskin `.profile-row-ico`: 28/32pt framed gradient icon or monogram tile.
struct MSFramedIcon: View {
    var systemImage: String? = nil
    var text: String? = nil
    var tone: MSTone = .neutral
    var size: CGFloat = 30

    var body: some View {
        Group {
            if let text {
                Text(text)
                    .font(Font.system(size: size * 0.38, weight: .semibold))
                    .foregroundColor(tone == .neutral ? AppColors.onSurface : tone.fg)
            } else if let systemImage {
                Image(systemName: systemImage)
                    .font(.system(size: size * 0.45, weight: .medium))
                    .foregroundColor(tone == .neutral ? AppColors.onSurfaceVariant : tone.fg)
            }
        }
        .frame(width: size, height: size)
        .background(
            tone == .neutral
            ? AnyShapeStyle(LinearGradient(colors: [AppColors.surface, AppColors.surfaceSubtle], startPoint: .top, endPoint: .bottom))
            : AnyShapeStyle(tone.bg)
        )
        .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous)
                .stroke(tone == .neutral ? AppColors.outline : tone.border, lineWidth: 1)
        )
        .shadow(color: AppColors.shadowColor.opacity(0.03), radius: 1.5, x: 0, y: 1)
    }
}

// MARK: - 2. Parameterized Button Component (Moltskin `.btn`)

enum MSButtonVariant {
    case primary
    case secondary
    case ghost
    case danger
}

enum MSButtonSize {
    case xs
    case sm
    case md

    var height: CGFloat {
        switch self {
        case .xs: return 28
        case .sm: return 32
        case .md: return 40
        }
    }

    var hPad: CGFloat {
        switch self {
        case .xs: return 9
        case .sm: return 11
        case .md: return 16
        }
    }

    var font: Font {
        switch self {
        case .xs: return Font.system(size: 11.5, weight: .medium)
        case .sm: return Font.system(size: 12.5, weight: .medium)
        case .md: return Font.system(size: 13.5, weight: .semibold)
        }
    }
}

struct MSButton: View {
    let title: String
    var icon: String? = nil
    var variant: MSButtonVariant = .secondary
    var size: MSButtonSize = .sm
    var isLoading: Bool = false
    var disabled: Bool = false
    var fullWidth: Bool = false
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            HStack(spacing: 6) {
                if isLoading {
                    ProgressView()
                        .controlSize(.small)
                        .tint(fgColor)
                } else if let icon {
                    Image(systemName: icon)
                        .font(.system(size: size == .md ? 13 : 11.5, weight: .medium))
                }
                Text(title)
                    .font(size.font)
                    .lineLimit(1)
            }
            .foregroundColor(fgColor)
            .padding(.horizontal, size.hPad)
            .frame(maxWidth: fullWidth ? .infinity : nil)
            .frame(height: size.height)
            .background(bgColor)
            .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous)
                    .stroke(borderColor, lineWidth: variant == .ghost ? 0 : 1)
            )
            .shadow(
                color: variant == .primary ? AppColors.shadowColor.opacity(0.14) : AppColors.shadowColor.opacity(variant == .secondary ? 0.04 : 0),
                radius: variant == .primary ? 2 : 1.5,
                x: 0,
                y: 1
            )
        }
        .buttonStyle(.plain)
        .disabled(disabled || isLoading)
        .opacity(isLoading ? 0.88 : (disabled ? 0.45 : 1.0))
    }

    private var fgColor: Color {
        switch variant {
        case .primary:   return AppColors.onPrimary
        case .secondary: return AppColors.onSurface
        case .ghost:     return AppColors.onSurfaceVariant
        case .danger:    return AppColors.errorText
        }
    }

    private var bgColor: Color {
        switch variant {
        case .primary:   return AppColors.primary
        case .secondary: return AppColors.surface
        case .ghost:     return Color.clear
        case .danger:    return AppColors.errorContainer
        }
    }

    private var borderColor: Color {
        switch variant {
        case .primary:   return AppColors.primaryStrong.opacity(0.25)
        case .secondary: return AppColors.outline
        case .ghost:     return Color.clear
        case .danger:    return AppColors.errorBorder
        }
    }
}

// MARK: - 3. Page Header & Operational Panel Shell

/// Moltskin `.page-head`: Unified page title + subtitle + trailing toolbar controls.
struct MSPageHeader<Trailing: View>: View {
    let title: String
    let subtitle: String
    @ViewBuilder let trailing: () -> Trailing

    init(title: String, subtitle: String, @ViewBuilder trailing: @escaping () -> Trailing) {
        self.title = title
        self.subtitle = subtitle
        self.trailing = trailing
    }

    var body: some View {
        HStack(alignment: .center, spacing: AppSpacing.s12) {
            VStack(alignment: .leading, spacing: 2) {
                Text(title)
                    .font(AppType.headline)
                    .foregroundColor(AppColors.onSurface)
                    .lineLimit(1)
                Text(subtitle)
                    .font(AppType.caption)
                    .foregroundColor(AppColors.muted)
                    .lineLimit(1)
            }
            Spacer(minLength: AppSpacing.s8)
            HStack(spacing: 6) {
                trailing()
            }
        }
    }
}

extension MSPageHeader where Trailing == EmptyView {
    init(title: String, subtitle: String) {
        self.init(title: title, subtitle: subtitle) { EmptyView() }
    }
}

/// Moltskin `.panel`: Crisp bordered white sheet with optional header bar (icon tile + title + trailing slot).
struct MSPanel<HeaderTrailing: View, Content: View>: View {
    let title: String?
    let subtitle: String?
    let icon: String?
    let iconTone: MSTone
    let contentPadding: CGFloat
    @ViewBuilder let headerTrailing: () -> HeaderTrailing
    @ViewBuilder let content: () -> Content

    init(
        title: String? = nil,
        subtitle: String? = nil,
        icon: String? = nil,
        iconTone: MSTone = .neutral,
        contentPadding: CGFloat = AppSpacing.s16,
        @ViewBuilder headerTrailing: @escaping () -> HeaderTrailing,
        @ViewBuilder content: @escaping () -> Content
    ) {
        self.title = title
        self.subtitle = subtitle
        self.icon = icon
        self.iconTone = iconTone
        self.contentPadding = contentPadding
        self.headerTrailing = headerTrailing
        self.content = content
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            if let title {
                HStack(spacing: AppSpacing.s8) {
                    if let icon {
                        MSFramedIcon(systemImage: icon, tone: iconTone, size: 24)
                    }
                    VStack(alignment: .leading, spacing: 1) {
                        Text(title)
                            .font(Font.system(size: 13.5, weight: .semibold))
                            .foregroundColor(AppColors.onSurface)
                            .lineLimit(1)
                        if let subtitle, !subtitle.isEmpty {
                            Text(subtitle)
                                .font(Font.system(size: 11.5, weight: .regular))
                                .foregroundColor(AppColors.muted)
                                .lineLimit(1)
                        }
                    }
                    Spacer(minLength: AppSpacing.s8)
                    headerTrailing()
                }
                .padding(.horizontal, AppSpacing.s16)
                .padding(.vertical, 11)
                .background(AppColors.surface)

                MSDivider()
            }

            VStack(alignment: .leading, spacing: 0) {
                content()
            }
            .padding(contentPadding)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(AppColors.surface)
        .clipShape(RoundedRectangle(cornerRadius: AppRadius.card, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: AppRadius.card, style: .continuous)
                .stroke(AppColors.outline, lineWidth: 1)
        )
        .shadow(color: AppColors.shadowColor.opacity(0.035), radius: 4, x: 0, y: 1.5)
    }
}

extension MSPanel where HeaderTrailing == EmptyView {
    init(
        title: String? = nil,
        subtitle: String? = nil,
        icon: String? = nil,
        iconTone: MSTone = .neutral,
        contentPadding: CGFloat = AppSpacing.s16,
        @ViewBuilder content: @escaping () -> Content
    ) {
        self.init(
            title: title,
            subtitle: subtitle,
            icon: icon,
            iconTone: iconTone,
            contentPadding: contentPadding,
            headerTrailing: { EmptyView() },
            content: content
        )
    }
}

// MARK: - 4. Moltskin Iconic 10-Segment Discrete Quota / Telemetry Bar Card

struct MSQuotaItem: Identifiable {
    let id: String
    let label: String
    let value: String
    let denominator: String?
    let meta: String
    let ratio: Double?      // 0..1 renders 10-segment discrete usage ticks
    let tone: MSTone

    init(
        id: String? = nil,
        label: String,
        value: String,
        denominator: String? = nil,
        meta: String = "",
        ratio: Double? = nil,
        tone: MSTone = .neutral
    ) {
        self.id = id ?? label
        self.label = label
        self.value = value
        self.denominator = denominator
        self.meta = meta
        self.ratio = ratio
        self.tone = tone
    }
}

/// Moltskin's signature multi-column KPI Quota Strip with 10-segment discrete tick bars.
struct MSQuotaBarCard: View {
    let items: [MSQuotaItem]
    var columns: Int = 2

    var body: some View {
        let rows = stride(from: 0, to: items.count, by: columns).map { idx in
            Array(items[idx..<min(idx + columns, items.count)])
        }

        VStack(spacing: 0) {
            ForEach(Array(rows.enumerated()), id: \.offset) { rIdx, row in
                if rIdx > 0 { MSDivider() }
                HStack(spacing: 0) {
                    ForEach(Array(row.enumerated()), id: \.element.id) { cIdx, item in
                        if cIdx > 0 {
                            Rectangle()
                                .fill(AppColors.outlineSoft)
                                .frame(width: 1)
                                .padding(.vertical, 10)
                        }
                        quotaCell(item)
                    }
                }
            }
        }
        .background(AppColors.surface)
        .clipShape(RoundedRectangle(cornerRadius: AppRadius.card, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: AppRadius.card, style: .continuous)
                .stroke(AppColors.outline, lineWidth: 1)
        )
        .shadow(color: AppColors.shadowColor.opacity(0.03), radius: 4, x: 0, y: 1.5)
    }

    private func quotaCell(_ item: MSQuotaItem) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 4) {
                Text(item.label)
                    .font(Font.system(size: 11.5, weight: .medium))
                    .foregroundColor(AppColors.muted)
                    .lineLimit(1)
                Spacer(minLength: 4)
                if !item.meta.isEmpty {
                    Text(item.meta)
                        .font(Font.system(size: 11, weight: .medium).monospacedDigit())
                        .foregroundColor(item.tone == .neutral ? AppColors.muted : item.tone.fg)
                        .lineLimit(1)
                }
            }

            HStack(alignment: .firstTextBaseline, spacing: 3) {
                Text(item.value)
                    .font(Font.system(size: 18, weight: .bold).monospacedDigit())
                    .foregroundColor(item.tone == .danger ? AppColors.error : AppColors.onSurface)
                    .lineLimit(1)
                    .minimumScaleFactor(0.8)
                if let denom = item.denominator {
                    Text(denom)
                        .font(Font.system(size: 12, weight: .regular).monospacedDigit())
                        .foregroundColor(AppColors.muted)
                        .lineLimit(1)
                }
            }

            if let ratio = item.ratio {
                let filled = max(0, min(10, Int((ratio * 10.0).rounded(.up))))
                let activeColor = (item.tone == .neutral) ? AppColors.primary : item.tone.dot
                HStack(spacing: 2.5) {
                    ForEach(0..<10, id: \.self) { tick in
                        RoundedRectangle(cornerRadius: 1.5, style: .continuous)
                            .fill(tick < filled ? activeColor : AppColors.surfaceHigh)
                            .frame(height: 4)
                    }
                }
                .padding(.top, 1)
            }
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 11)
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

// MARK: - 5. Filter Tabs (with live counts), Search Input & Compact Segmented Control

struct MSFilterTabItem<T: Hashable>: Identifiable {
    let value: T
    let title: String
    let count: Int?
    var id: T { value }
}

/// Moltskin filter tab bar with live inline counts & crisp 2pt bottom active bar.
struct MSFilterTabBar<T: Hashable>: View {
    let items: [MSFilterTabItem<T>]
    @Binding var selection: T
    var scrollable: Bool = false
    var onChange: ((T) -> Void)? = nil

    var body: some View {
        Group {
            if scrollable {
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 16) {
                        tabsContent(fillWidth: false)
                    }
                    .padding(.horizontal, 2)
                }
            } else {
                HStack(spacing: 0) {
                    tabsContent(fillWidth: true)
                }
            }
        }
        .overlay(alignment: .bottom) {
            MSDivider(strong: true)
        }
    }

    @ViewBuilder
    private func tabsContent(fillWidth: Bool) -> some View {
        ForEach(items) { item in
            let isSel = (selection == item.value)
            Button {
                withAnimation(.easeOut(duration: 0.14)) {
                    selection = item.value
                    onChange?(item.value)
                }
            } label: {
                VStack(spacing: 7) {
                    HStack(spacing: 5) {
                        Text(item.title)
                            .font(Font.system(size: 13, weight: isSel ? .semibold : .medium))
                            .foregroundColor(isSel ? AppColors.onSurface : AppColors.onSurfaceVariant)
                            .lineLimit(1)
                            .minimumScaleFactor(0.85)
                        if let count = item.count {
                            Text("\(count)")
                                .font(Font.system(size: 10.5, weight: .semibold).monospacedDigit())
                                .foregroundColor(isSel ? AppColors.primaryStrong : AppColors.muted)
                                .padding(.horizontal, 5)
                                .frame(height: 16)
                                .background(isSel ? AppColors.primaryContainer : AppColors.surfaceHigh)
                                .clipShape(RoundedRectangle(cornerRadius: 4, style: .continuous))
                        }
                    }
                    .padding(.top, 3)

                    Rectangle()
                        .fill(isSel ? AppColors.primary : Color.clear)
                        .frame(height: 2)
                }
                .frame(maxWidth: fillWidth ? .infinity : nil)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
        }
    }
}

/// Moltskin inline search toolbar input (`🔍 搜索...` + clear button).
struct MSSearchField: View {
    let placeholder: String
    @Binding var text: String

    var body: some View {
        HStack(spacing: 7) {
            Image(systemName: "magnifyingglass")
                .font(.system(size: 12.5, weight: .medium))
                .foregroundColor(AppColors.muted)
            TextField(placeholder, text: $text)
                .font(AppType.label)
                .foregroundColor(AppColors.onSurface)
                .textInputAutocapitalization(.never)
                .disableAutocorrection(true)
            if !text.isEmpty {
                Button {
                    text = ""
                } label: {
                    Image(systemName: "xmark.circle.fill")
                        .font(.system(size: 13))
                        .foregroundColor(AppColors.muted)
                }
                .buttonStyle(.plain)
            }
        }
        .padding(.horizontal, 10)
        .frame(height: 34)
        .background(AppColors.surfaceSubtle)
        .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous)
                .stroke(AppColors.outline, lineWidth: 1)
        )
    }
}

/// Moltskin `.cx-seg` compact segmented switcher (e.g. `[审批模式 | 自动模式 | Solo模式]`).
struct MSSegmentedControl<T: Hashable>: View {
    let items: [(title: String, value: T)]
    @Binding var selection: T
    var compact: Bool = false
    var onChange: ((T) -> Void)? = nil

    var body: some View {
        HStack(spacing: 2) {
            ForEach(items, id: \.value) { item in
                let isSel = (selection == item.value)
                Button {
                    withAnimation(.easeOut(duration: 0.14)) {
                        selection = item.value
                        onChange?(item.value)
                    }
                } label: {
                    Text(item.title)
                        .font(Font.system(size: compact ? 11.5 : 12, weight: isSel ? .semibold : .medium))
                        .foregroundColor(isSel ? AppColors.onSurface : AppColors.muted)
                        .padding(.horizontal, compact ? 8 : 10)
                        .frame(maxWidth: compact ? nil : .infinity)
                        .frame(height: compact ? 24 : 28)
                        .background(isSel ? AppColors.surface : Color.clear)
                        .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
                        .shadow(color: isSel ? AppColors.shadowColor.opacity(0.08) : .clear, radius: 1.5, x: 0, y: 0.75)
                }
                .buttonStyle(.plain)
            }
        }
        .padding(2.5)
        .background(AppColors.surfaceHigh)
        .clipShape(RoundedRectangle(cornerRadius: AppRadius.control + 1, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: AppRadius.control + 1, style: .continuous)
                .stroke(AppColors.outlineSoft, lineWidth: 1)
        )
        .fixedSize(horizontal: compact, vertical: false)
    }
}

// MARK: - 6. Operational Data Row & Metric Rows (Moltskin Table Row)

struct MSDataRow<Trailing: View>: View {
    var icon: String? = nil
    var monogram: String? = nil
    var iconTone: MSTone = .neutral
    let title: String
    var subtitle: String? = nil
    var statusText: String? = nil
    var statusTone: MSTone = .ok
    var badges: [(text: String, tone: MSTone)] = []
    var showDivider: Bool = true
    @ViewBuilder let trailing: () -> Trailing

    init(
        icon: String? = nil,
        monogram: String? = nil,
        iconTone: MSTone = .neutral,
        title: String,
        subtitle: String? = nil,
        statusText: String? = nil,
        statusTone: MSTone = .ok,
        badges: [(text: String, tone: MSTone)] = [],
        showDivider: Bool = true,
        @ViewBuilder trailing: @escaping () -> Trailing
    ) {
        self.icon = icon
        self.monogram = monogram
        self.iconTone = iconTone
        self.title = title
        self.subtitle = subtitle
        self.statusText = statusText
        self.statusTone = statusTone
        self.badges = badges
        self.showDivider = showDivider
        self.trailing = trailing
    }

    var body: some View {
        HStack(alignment: .center, spacing: 11) {
            if icon != nil || monogram != nil {
                MSFramedIcon(systemImage: icon, text: monogram, tone: iconTone, size: 32)
            }

            VStack(alignment: .leading, spacing: 3) {
                HStack(spacing: 6) {
                    Text(title)
                        .font(Font.system(size: 13.5, weight: .semibold))
                        .foregroundColor(AppColors.onSurface)
                        .lineLimit(1)
                    if let statusText {
                        HStack(spacing: 4) {
                            Circle()
                                .fill(statusTone.dot)
                                .frame(width: 6, height: 6)
                            Text(statusText)
                                .font(Font.system(size: 11, weight: .medium))
                                .foregroundColor(statusTone.fg)
                                .lineLimit(1)
                        }
                    }
                }

                if let subtitle, !subtitle.isEmpty {
                    Text(subtitle)
                        .font(Font.system(size: 12, weight: .regular))
                        .foregroundColor(AppColors.muted)
                        .lineLimit(2)
                        .fixedSize(horizontal: false, vertical: true)
                }

                if !badges.isEmpty {
                    HStack(spacing: 5) {
                        ForEach(Array(badges.enumerated()), id: \.offset) { _, b in
                            MSBadge(text: b.text, tone: b.tone)
                        }
                    }
                    .padding(.top, 2)
                }
            }

            Spacer(minLength: 8)

            trailing()
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 11)
        .overlay(alignment: .bottom) {
            if showDivider { MSDivider() }
        }
    }
}

extension MSDataRow where Trailing == EmptyView {
    init(
        icon: String? = nil,
        monogram: String? = nil,
        iconTone: MSTone = .neutral,
        title: String,
        subtitle: String? = nil,
        statusText: String? = nil,
        statusTone: MSTone = .ok,
        badges: [(text: String, tone: MSTone)] = [],
        showDivider: Bool = true
    ) {
        self.init(
            icon: icon,
            monogram: monogram,
            iconTone: iconTone,
            title: title,
            subtitle: subtitle,
            statusText: statusText,
            statusTone: statusTone,
            badges: badges,
            showDivider: showDivider,
            trailing: { EmptyView() }
        )
    }
}

struct MSMetricRow: View {
    let label: String
    let value: String
    var valueColor: Color = AppColors.onSurface
    var ratio: Double? = nil
    var showDivider: Bool = true

    var body: some View {
        VStack(alignment: .leading, spacing: 5) {
            HStack(alignment: .firstTextBaseline, spacing: 10) {
                Text(label)
                    .font(AppType.label)
                    .foregroundColor(AppColors.onSurfaceVariant)
                    .lineLimit(1)
                Spacer(minLength: 8)
                Text(value)
                    .font(AppType.numeric)
                    .foregroundColor(valueColor)
                    .lineLimit(1)
            }
            if let r = ratio {
                GeometryReader { geo in
                    ZStack(alignment: .leading) {
                        RoundedRectangle(cornerRadius: AppRadius.bar, style: .continuous)
                            .fill(AppColors.surfaceHigh)
                        RoundedRectangle(cornerRadius: AppRadius.bar, style: .continuous)
                            .fill(valueColor == AppColors.onSurface ? AppColors.chartPrimary : valueColor)
                            .frame(width: max(4, geo.size.width * CGFloat(max(0.02, min(1.0, r)))))
                    }
                }
                .frame(height: 4)
            }
        }
        .padding(.vertical, 10)
        .overlay(alignment: .bottom) {
            if showDivider { MSDivider() }
        }
    }
}

struct MSCompareRow: View {
    let label: String
    let localStr: String
    let refStr: String
    let deltaPct: Double
    var lowerIsBetter: Bool = false
    var showDivider: Bool = true

    var body: some View {
        let better = lowerIsBetter ? (deltaPct <= 0) : (deltaPct >= 0)
        let neutral = abs(deltaPct) < 0.5
        let tone: MSTone = neutral ? .neutral : (better ? .ok : .warn)

        HStack(spacing: 10) {
            VStack(alignment: .leading, spacing: 2) {
                Text(label)
                    .font(AppType.label)
                    .foregroundColor(AppColors.onSurface)
                Text("\(localStr)  vs  \(refStr)")
                    .font(AppType.micro)
                    .foregroundColor(AppColors.muted)
            }
            Spacer(minLength: 8)
            MSBadge(text: String(format: "%@%.1f%%", deltaPct >= 0 ? "+" : "", deltaPct), tone: tone)
        }
        .padding(.vertical, 10)
        .overlay(alignment: .bottom) {
            if showDivider { MSDivider() }
        }
    }
}

struct MSEmptyState: View {
    let icon: String
    let title: String
    let message: String
    var actionTitle: String? = nil
    var action: (() -> Void)? = nil

    var body: some View {
        VStack(spacing: 10) {
            MSFramedIcon(systemImage: icon, tone: .neutral, size: 42)
            Text(title)
                .font(AppType.title)
                .foregroundColor(AppColors.onSurface)
            Text(message)
                .font(AppType.caption)
                .foregroundColor(AppColors.muted)
                .multilineTextAlignment(.center)
                .lineSpacing(3)
                .frame(maxWidth: 280)
            if let actionTitle, let action {
                MSButton(title: actionTitle, variant: .primary, size: .sm, action: action)
                    .padding(.top, 4)
            }
        }
        .frame(maxWidth: .infinity)
        .padding(.vertical, 24)
        .padding(.horizontal, 16)
    }
}

// MARK: - 7. Moltskin Side-Agent Execution Trace & Approval Card

enum MSStepStatus {
    case done
    case running
    case failed
    case pending
}

struct MSExecutionStep: Identifiable {
    let id: String
    let title: String
    let detail: String
    let status: MSStepStatus
    let trailing: String

    init(id: String? = nil, title: String, detail: String = "", status: MSStepStatus, trailing: String = "") {
        self.id = id ?? title
        self.title = title
        self.detail = detail
        self.status = status
        self.trailing = trailing
    }
}

/// Moltskin Side-Agent multi-step execution trace (`✓ 读取权重` → `✓ 编译状态机` → `◌ Metal 解码`).
struct MSExecutionTrace: View {
    let steps: [MSExecutionStep]

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            ForEach(steps) { step in
                HStack(alignment: .top, spacing: 8) {
                    stepIcon(step.status)
                        .padding(.top, 2)
                    VStack(alignment: .leading, spacing: 2) {
                        HStack(spacing: 6) {
                            Text(step.title)
                                .font(Font.system(size: 12.5, weight: .medium))
                                .foregroundColor(step.status == .pending ? AppColors.muted : AppColors.onSurface)
                            Spacer(minLength: 4)
                            if !step.trailing.isEmpty {
                                Text(step.trailing)
                                    .font(AppType.micro)
                                    .foregroundColor(AppColors.muted)
                            }
                        }
                        if !step.detail.isEmpty {
                            Text(step.detail)
                                .font(Font.system(size: 11.5, weight: .regular))
                                .foregroundColor(AppColors.muted)
                                .lineLimit(2)
                        }
                    }
                }
            }
        }
    }

    @ViewBuilder
    private func stepIcon(_ status: MSStepStatus) -> some View {
        switch status {
        case .done:
            Image(systemName: "checkmark")
                .font(.system(size: 11, weight: .bold))
                .foregroundColor(AppColors.success)
                .frame(width: 14, height: 14)
        case .running:
            ProgressView()
                .controlSize(.mini)
                .tint(AppColors.chartPrimary)
                .frame(width: 14, height: 14)
        case .failed:
            Image(systemName: "xmark")
                .font(.system(size: 11, weight: .bold))
                .foregroundColor(AppColors.error)
                .frame(width: 14, height: 14)
        case .pending:
            Circle()
                .stroke(AppColors.outlineStrong, lineWidth: 1.5)
                .frame(width: 10, height: 10)
                .padding(2)
        }
    }
}

/// Moltskin Side-Agent structured confirmation / contract card (`确认执行最终发布操作` / `审批拦截`).
struct MSApprovalCard<BodyContent: View, FooterActions: View>: View {
    let title: String
    let subtitle: String
    let badgeText: String
    let badgeTone: MSTone
    let footerNote: String
    @ViewBuilder let bodyContent: () -> BodyContent
    @ViewBuilder let footerActions: () -> FooterActions

    init(
        title: String,
        subtitle: String,
        badgeText: String,
        badgeTone: MSTone = .accent,
        footerNote: String = "",
        @ViewBuilder bodyContent: @escaping () -> BodyContent,
        @ViewBuilder footerActions: @escaping () -> FooterActions
    ) {
        self.title = title
        self.subtitle = subtitle
        self.badgeText = badgeText
        self.badgeTone = badgeTone
        self.footerNote = footerNote
        self.bodyContent = bodyContent
        self.footerActions = footerActions
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            // Soft tinted header strip (like Moltskin approval banner)
            HStack(alignment: .top, spacing: 10) {
                VStack(alignment: .leading, spacing: 2) {
                    Text(title)
                        .font(Font.system(size: 13.5, weight: .semibold))
                        .foregroundColor(AppColors.onSurface)
                    if !subtitle.isEmpty {
                        Text(subtitle)
                            .font(Font.system(size: 11.5, weight: .regular))
                            .foregroundColor(AppColors.muted)
                    }
                }
                Spacer(minLength: 8)
                MSBadge(text: badgeText, tone: badgeTone, icon: badgeTone == .ok ? "checkmark.shield" : "lock.shield")
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 11)
            .background(badgeTone == .warn ? AppColors.warningContainer.opacity(0.6) : AppColors.surfaceSubtle)

            MSDivider()

            VStack(alignment: .leading, spacing: 8) {
                bodyContent()
            }
            .padding(12)

            if !footerNote.isEmpty || FooterActions.self != EmptyView.self {
                MSDivider()
                HStack(spacing: 8) {
                    if !footerNote.isEmpty {
                        HStack(spacing: 5) {
                            Image(systemName: "shield.lefthalf.filled")
                                .font(.system(size: 11))
                                .foregroundColor(AppColors.muted)
                            Text(footerNote)
                                .font(Font.system(size: 11, weight: .regular))
                                .foregroundColor(AppColors.muted)
                                .lineLimit(1)
                        }
                    }
                    Spacer(minLength: 6)
                    footerActions()
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 9)
                .background(AppColors.surfaceSubtle.opacity(0.65))
            }
        }
        .background(AppColors.surface)
        .clipShape(RoundedRectangle(cornerRadius: AppRadius.card, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: AppRadius.card, style: .continuous)
                .stroke(badgeTone == .warn ? AppColors.warningBorder : AppColors.outline, lineWidth: 1)
        )
        .shadow(color: AppColors.shadowColor.opacity(0.03), radius: 4, x: 0, y: 1.5)
    }
}

/// Compact 3-bar depth icon (Moltskin `ag-rs-btn-ico` for Temperature / Reasoning level).
struct MSDepthBarsIcon: View {
    let level: Int // 1..3
    var body: some View {
        HStack(alignment: .bottom, spacing: 1.8) {
            RoundedRectangle(cornerRadius: 1)
                .fill(level >= 1 ? AppColors.onSurface : AppColors.outlineStrong)
                .frame(width: 2.5, height: 5)
            RoundedRectangle(cornerRadius: 1)
                .fill(level >= 2 ? AppColors.onSurface : AppColors.outlineStrong)
                .frame(width: 2.5, height: 8.5)
            RoundedRectangle(cornerRadius: 1)
                .fill(level >= 3 ? AppColors.onSurface : AppColors.outlineStrong)
                .frame(width: 2.5, height: 12)
        }
        .frame(width: 13, height: 13, alignment: .bottom)
    }
}

/// Removable context chip rendered inside `MSComposerShell` (like Moltskin `[#1 TikTok ×]`).
struct MSContextChip: View {
    let icon: String
    let label: String
    var tone: MSTone = .neutral
    var onRemove: (() -> Void)? = nil

    var body: some View {
        HStack(spacing: 5) {
            Image(systemName: icon)
                .font(.system(size: 10.5, weight: .semibold))
                .foregroundColor(tone.fg)
            Text(label)
                .font(Font.system(size: 11.5, weight: .medium))
                .foregroundColor(AppColors.onSurface)
                .lineLimit(1)
            if let onRemove {
                Button(action: onRemove) {
                    Image(systemName: "xmark")
                        .font(.system(size: 9.5, weight: .bold))
                        .foregroundColor(AppColors.muted)
                }
                .buttonStyle(.plain)
            }
        }
        .padding(.horizontal, 8)
        .frame(height: 24)
        .background(AppColors.surfaceSubtle)
        .clipShape(RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous)
                .stroke(AppColors.outline, lineWidth: 1)
        )
    }
}

// MARK: - 8. Native Apple Swift Charts Components (Moltskin Codex Analytics Grade)

struct MSChartPoint: Identifiable {
    let id: Int
    let label: String
    let value: Double
    let series: String
}

/// Native `Swift Charts` Area + Line chart with dashed gridlines & optional comparison series.
struct MSMetricLineChart: View {
    let values: [Double]
    var refValues: [Double] = []
    var xLabels: [String]? = nil
    var yUnit: String = "t/s"
    var localName: String = "本机实测"
    var refName: String = "参考设备"
    var height: CGFloat = 152

    private var points: [MSChartPoint] {
        var out: [MSChartPoint] = []
        for (i, v) in values.enumerated() {
            let lbl = (xLabels != nil && i < (xLabels?.count ?? 0)) ? xLabels![i] : "\(i + 1)"
            out.append(MSChartPoint(id: i, label: lbl, value: v, series: localName))
        }
        return out
    }

    private var refPoints: [MSChartPoint] {
        var out: [MSChartPoint] = []
        for (i, v) in refValues.enumerated() {
            let lbl = (xLabels != nil && i < (xLabels?.count ?? 0)) ? xLabels![i] : "\(i + 1)"
            out.append(MSChartPoint(id: 10000 + i, label: lbl, value: v, series: refName))
        }
        return out
    }

    var body: some View {
        if values.count >= 2 {
            VStack(alignment: .leading, spacing: 8) {
                Chart {
                    ForEach(points) { pt in
                        AreaMark(
                            x: .value("步序", pt.label),
                            y: .value(yUnit, pt.value)
                        )
                        .interpolationMethod(.catmullRom)
                        .foregroundStyle(
                            LinearGradient(
                                colors: [AppColors.chartPrimary.opacity(0.18), AppColors.chartPrimary.opacity(0.01)],
                                startPoint: .top,
                                endPoint: .bottom
                            )
                        )

                        LineMark(
                            x: .value("步序", pt.label),
                            y: .value(yUnit, pt.value)
                        )
                        .interpolationMethod(.catmullRom)
                        .lineStyle(StrokeStyle(lineWidth: 2, lineCap: .round, lineJoin: .round))
                        .foregroundStyle(AppColors.chartPrimary)

                        if values.count <= 10 {
                            PointMark(
                                x: .value("步序", pt.label),
                                y: .value(yUnit, pt.value)
                            )
                            .symbolSize(24)
                            .foregroundStyle(AppColors.chartPrimary)
                        }
                    }

                    ForEach(refPoints) { pt in
                        LineMark(
                            x: .value("步序", pt.label),
                            y: .value(yUnit, pt.value),
                            series: .value("Series", refName)
                        )
                        .interpolationMethod(.catmullRom)
                        .lineStyle(StrokeStyle(lineWidth: 1.5, dash: [5, 4]))
                        .foregroundStyle(AppColors.chartSecondary)
                    }
                }
                .chartYAxis {
                    AxisMarks(position: .leading, values: .automatic(desiredCount: 4)) { value in
                        AxisGridLine(stroke: StrokeStyle(lineWidth: 0.75, dash: [3, 3]))
                            .foregroundStyle(AppColors.outline)
                        AxisValueLabel {
                            if let num = value.as(Double.self) {
                                Text(String(format: "%.0f", num))
                                    .font(Font.system(size: 10.5).monospacedDigit())
                                    .foregroundColor(AppColors.muted)
                            }
                        }
                    }
                }
                .chartXAxis {
                    AxisMarks(values: .automatic(desiredCount: min(5, values.count))) { value in
                        AxisValueLabel {
                            if let s = value.as(String.self) {
                                Text(s)
                                    .font(Font.system(size: 10.5).monospacedDigit())
                                    .foregroundColor(AppColors.muted)
                            }
                        }
                    }
                }
                .frame(height: height)

                if !refValues.isEmpty {
                    HStack(spacing: 14) {
                        HStack(spacing: 5) {
                            Circle().fill(AppColors.chartPrimary).frame(width: 7, height: 7)
                            Text(localName).font(AppType.micro).foregroundColor(AppColors.muted)
                        }
                        HStack(spacing: 5) {
                            Circle().fill(AppColors.chartSecondary).frame(width: 7, height: 7)
                            Text(refName).font(AppType.micro).foregroundColor(AppColors.muted)
                        }
                    }
                }
            }
        }
    }
}

struct MSBarDatum: Identifiable {
    let id: String
    let label: String
    let value: Double
    let displayValue: String
    let color: Color

    init(id: String? = nil, label: String, value: Double, displayValue: String, color: Color) {
        self.id = id ?? label
        self.label = label
        self.value = value
        self.displayValue = displayValue
        self.color = color
    }
}

/// Native `Swift Charts` horizontal BarMark comparison chart (clean left axis column + fixed 14pt bars, zero label overlap).
struct MSCompareBarChart: View {
    let items: [MSBarDatum]
    var unit: String = ""

    private var maxVal: Double {
        max(1e-6, items.map(\.value).max() ?? 1.0)
    }

    var body: some View {
        Chart(items) { item in
            BarMark(
                x: .value(unit, item.value),
                y: .value("项目", item.label),
                height: .fixed(14)
            )
            .foregroundStyle(item.color)
            .cornerRadius(4)
            .annotation(position: .trailing, alignment: .leading, spacing: 6) {
                Text(item.displayValue)
                    .font(Font.system(size: 11, weight: .semibold).monospacedDigit())
                    .foregroundColor(AppColors.onSurface)
                    .lineLimit(1)
                    .fixedSize()
            }
        }
        .chartXScale(domain: 0...(maxVal * 1.48))
        .chartXAxis(.hidden)
        .chartYAxis {
            AxisMarks(preset: .aligned, position: .leading) { value in
                AxisValueLabel(horizontalSpacing: 8) {
                    if let s = value.as(String.self) {
                        Text(s)
                            .font(Font.system(size: 11.5, weight: .medium))
                            .foregroundColor(AppColors.onSurfaceVariant)
                            .lineLimit(1)
                            .fixedSize()
                    }
                }
            }
        }
        .frame(height: CGFloat(max(1, items.count)) * 34 + 6)
    }
}

struct MSBreakdownItem: Identifiable {
    let id: String
    let label: String
    let value: String
    let sub: String
    let color: Color

    init(id: String? = nil, label: String, value: String, sub: String = "", color: Color) {
        self.id = id ?? label
        self.label = label
        self.value = value
        self.sub = sub
        self.color = color
    }
}

/// Moltskin `.cx-breakdown`: 3pt vertical color bar + metric name + tabular value + sub-note.
struct MSBreakdownGrid: View {
    let items: [MSBreakdownItem]
    var columns: Int = 3

    var body: some View {
        let cols = Array(repeating: GridItem(.flexible(), spacing: 12, alignment: .leading), count: columns)
        LazyVGrid(columns: cols, alignment: .leading, spacing: 12) {
            ForEach(items) { item in
                HStack(alignment: .center, spacing: 8) {
                    RoundedRectangle(cornerRadius: 1.5, style: .continuous)
                        .fill(item.color)
                        .frame(width: 3, height: 34)
                    VStack(alignment: .leading, spacing: 2) {
                        Text(item.label)
                            .font(Font.system(size: 11, weight: .medium))
                            .foregroundColor(AppColors.muted)
                            .lineLimit(1)
                        Text(item.value)
                            .font(Font.system(size: 14, weight: .bold).monospacedDigit())
                            .foregroundColor(AppColors.onSurface)
                            .lineLimit(1)
                            .minimumScaleFactor(0.8)
                        if !item.sub.isEmpty {
                            Text(item.sub)
                                .font(Font.system(size: 10.5, weight: .regular).monospacedDigit())
                                .foregroundColor(AppColors.muted)
                                .lineLimit(1)
                        }
                    }
                }
            }
        }
    }
}

/// Multi-segment Jetsam memory breakdown bar (KV + Arena + Runtime vs safe budget).
struct MSMemoryBreakdownBar: View {
    let kvMB: Double
    let arenaMB: Double
    let totalDirtyMB: Double
    let budgetMB: Double

    var body: some View {
        let denom = max(budgetMB, max(totalDirtyMB, 1.0))
        let otherMB = max(0.0, totalDirtyMB - kvMB - arenaMB)
        VStack(alignment: .leading, spacing: 7) {
            GeometryReader { geo in
                HStack(spacing: 1.5) {
                    if kvMB > 0.1 {
                        Rectangle()
                            .fill(AppColors.chartPrimary)
                            .frame(width: max(3, geo.size.width * CGFloat(min(1.0, kvMB / denom))))
                    }
                    if arenaMB > 0.1 {
                        Rectangle()
                            .fill(AppColors.chartEmerald)
                            .frame(width: max(3, geo.size.width * CGFloat(min(1.0, arenaMB / denom))))
                    }
                    if otherMB > 0.1 {
                        Rectangle()
                            .fill(AppColors.chartSecondary.opacity(0.55))
                            .frame(width: max(3, geo.size.width * CGFloat(min(1.0, otherMB / denom))))
                    }
                    Spacer(minLength: 0)
                }
                .background(AppColors.surfaceHigh)
                .clipShape(RoundedRectangle(cornerRadius: 3, style: .continuous))
            }
            .frame(height: 6)

            MSBreakdownGrid(items: [
                MSBreakdownItem(label: "KV Cache", value: String(format: "%.1f MB", kvMB), color: AppColors.chartPrimary),
                MSBreakdownItem(label: "Static Arena", value: String(format: "%.1f MB", arenaMB), color: AppColors.chartEmerald),
                MSBreakdownItem(label: "Runtime / 上限", value: String(format: "%.1f / %.0f", otherMB, budgetMB), color: AppColors.chartSecondary)
            ], columns: 3)
        }
    }
}

// MARK: - 9. Reasoning Tag Parser, Chat Bubble, Reasoning Disclosure, Structured Action Card & Markdown

/// Shared reasoning-tag splitter reused by ChatView, ModelCatalog, and VoiceAssistant.
/// Handles:
/// 1. Standard paired tags: `<think>...</think>`, `<|thought|>...<thought|>`, `<|thought|>...<|/thought|>`, `<thought>...</thought>`
/// 2. Prompt-prefilled thinking (Qwen3 / Qwen3.5 / Qwen4 / DeepSeek-R1 where chat template appends `<think>\n`
///    into the prompt so model completion starts mid-thought and only emits the closing `</think>` tag).
enum MSThinkParser {
    private static let tagPairs: [(open: String, close: String)] = [
        ("<think>", "</think>"),
        ("<|thought|>", "<thought|>"),
        ("<|thought|>", "<|/thought|>"),
        ("<thought>", "</thought>")
    ]

    nonisolated static func promptStartsInsideThink(_ prompt: String) -> Bool {
        let trimmedEnd = prompt.trimmingCharacters(in: CharacterSet.whitespacesAndNewlines)
        for pair in tagPairs {
            if trimmedEnd.hasSuffix(pair.open) {
                return true
            }
        }
        return false
    }

    nonisolated static func containsCloseTag(_ raw: String) -> Bool {
        for pair in tagPairs {
            if raw.contains(pair.close) { return true }
        }
        return false
    }

    nonisolated static func split(_ raw: String) -> (thought: String, answer: String) {
        let s = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !s.isEmpty else { return ("", "") }

        // 1. Paired open tag present
        for pair in tagPairs {
            if let openRange = s.range(of: pair.open) {
                let prefix = String(s[..<openRange.lowerBound]).trimmingCharacters(in: .whitespacesAndNewlines)
                let afterOpen = s[openRange.upperBound...]
                if let closeRange = afterOpen.range(of: pair.close) {
                    let thought = String(afterOpen[..<closeRange.lowerBound]).trimmingCharacters(in: .whitespacesAndNewlines)
                    let tail = String(afterOpen[closeRange.upperBound...]).trimmingCharacters(in: .whitespacesAndNewlines)
                    let combinedAnswer = [prefix, tail].filter { !$0.isEmpty }.joined(separator: "\n")
                    return (thought, combinedAnswer)
                } else {
                    let thought = String(afterOpen).trimmingCharacters(in: .whitespacesAndNewlines)
                    return (thought, prefix)
                }
            }
        }

        // 2. Prompt-prefilled think block (no opening tag in completion, only closing tag)
        for pair in tagPairs {
            if let closeRange = s.range(of: pair.close) {
                let thought = String(s[..<closeRange.lowerBound]).trimmingCharacters(in: .whitespacesAndNewlines)
                let answer = String(s[closeRange.upperBound...]).trimmingCharacters(in: .whitespacesAndNewlines)
                return (thought, answer)
            }
        }

        return ("", s)
    }
}

struct AppChatBubbleShape: Shape {
    let isUser: Bool

    func path(in rect: CGRect) -> Path {
        let tl: CGFloat = isUser ? AppRadius.card : 4
        let tr: CGFloat = AppRadius.card
        let br: CGFloat = isUser ? 4 : AppRadius.card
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

struct AppThinkDisclosure: View {
    let thought: String
    let isStreaming: Bool
    var durationSec: Double = 0
    @State private var expanded: Bool = false

    private var headerTitle: String {
        if isStreaming { return "深度思考中..." }
        if durationSec > 0.05 { return String(format: "已思考 %.1fs", durationSec) }
        return "思考过程"
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Button {
                withAnimation(.easeOut(duration: 0.14)) { expanded.toggle() }
            } label: {
                HStack(spacing: 6) {
                    Image(systemName: "brain")
                        .font(.system(size: 11, weight: .medium))
                        .foregroundColor(AppColors.muted)
                    Text(headerTitle)
                        .font(AppType.caption)
                        .foregroundColor(AppColors.onSurfaceVariant)
                    Spacer()
                    Image(systemName: expanded || isStreaming ? "chevron.up" : "chevron.down")
                        .font(.system(size: 10, weight: .medium))
                        .foregroundColor(AppColors.muted)
                }
            }
            .buttonStyle(.plain)

            if expanded || isStreaming {
                Text(thought)
                    .font(AppType.caption)
                    .foregroundColor(AppColors.muted)
                    .lineSpacing(3)
                    .textSelection(.enabled)
            }
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 8)
        .background(AppColors.surfaceSubtle)
        .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous)
                .stroke(AppColors.outlineSoft, lineWidth: 1)
        )
    }
}

/// Reuses `MSApprovalCard` directly for In-Chat Offline Tool Calling & Jump-Ahead Receipt Cards!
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
        MSApprovalCard(
            title: kind == "tool" ? "确认执行离线动作" : "结构化账单台账",
            subtitle: kind == "tool" ? "已按 JSON Schema 强约束解析本地工具参数" : "Jump-Ahead 跳步状态机提取，可直接落库",
            badgeText: jumpAheadTokens > 0 ? "跳步 +\(jumpAheadTokens) tok" : "合法 JSON",
            badgeTone: executed ? .ok : .accent,
            footerNote: forwardSteps > 0 ? "前向 \(forwardSteps) 步 · 0 网络请求" : "本地离线执行"
        ) {
            if let dict = parsedDict {
                if kind == "tool" {
                    let toolName = (dict["tool"] as? String) ?? (dict["name"] as? String) ?? "offline_action"
                    VStack(spacing: 0) {
                        MSMetricRow(label: "目标函数", value: toolName, showDivider: dict["arguments"] != nil)
                        if let args = dict["arguments"] as? [String: Any] {
                            let keys = args.keys.sorted()
                            ForEach(Array(keys.enumerated()), id: \.element) { idx, k in
                                MSMetricRow(
                                    label: k,
                                    value: "\(String(describing: args[k] ?? ""))",
                                    showDivider: idx < keys.count - 1
                                )
                            }
                        }
                    }
                    .padding(.horizontal, 10)
                    .background(AppColors.surfaceSubtle)
                    .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
                    .overlay(
                        RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous)
                            .stroke(AppColors.outlineSoft, lineWidth: 1)
                    )
                } else {
                    let merchant = (dict["merchant"] as? String) ?? "未知商户"
                    let category = (dict["category"] as? String) ?? "消费"
                    let currency = (dict["currency"] as? String) ?? "CNY"
                    let totalVal = (dict["total"] as? NSNumber)?.doubleValue ?? 0.0
                    let summary = (dict["summary"] as? String) ?? ""
                    HStack(spacing: 10) {
                        MSFramedIcon(systemImage: "doc.plaintext", tone: .accent, size: 32)
                        VStack(alignment: .leading, spacing: 2) {
                            Text(merchant)
                                .font(AppType.title)
                                .foregroundColor(AppColors.onSurface)
                            Text(summary.isEmpty ? category : "\(category) · \(summary)")
                                .font(AppType.caption)
                                .foregroundColor(AppColors.muted)
                        }
                        Spacer()
                        Text(String(format: "%@ %.2f", currency, totalVal))
                            .font(Font.system(size: 16, weight: .bold).monospacedDigit())
                            .foregroundColor(AppColors.onSurface)
                    }
                    .padding(10)
                    .background(AppColors.surfaceSubtle)
                    .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
                    .overlay(
                        RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous)
                            .stroke(AppColors.outlineSoft, lineWidth: 1)
                    )
                }
            } else {
                Text(rawJSON)
                    .font(AppType.mono)
                    .foregroundColor(AppColors.onSurface)
            }
        } footerActions: {
            MSButton(
                title: executed ? "已本地执行" : (kind == "tool" ? "确认执行" : "记入账本"),
                icon: executed ? "checkmark" : "play.fill",
                variant: executed ? .secondary : .primary,
                size: .xs
            ) {
                executed = true
            }
        }
    }
}

/// Collapsible Offline RAG Vector Retrieval Citation Trace (reuses Moltskin disclosure + MSExecutionTrace).
struct MSRAGCitationDisclosure: View {
    let hits: [KBSearchHit]
    let elapsedMs: Double
    @State private var expanded: Bool = false

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Button {
                withAnimation(.easeOut(duration: 0.14)) { expanded.toggle() }
            } label: {
                HStack(spacing: 6) {
                    Image(systemName: "books.vertical")
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundColor(AppColors.success)
                    Text(String(format: "离线 RAG 命中 %d 段（%.0f ms）", hits.count, elapsedMs))
                        .font(AppType.caption)
                        .foregroundColor(AppColors.successText)
                    Spacer()
                    Image(systemName: expanded ? "chevron.up" : "chevron.down")
                        .font(.system(size: 10, weight: .medium))
                        .foregroundColor(AppColors.muted)
                }
            }
            .buttonStyle(.plain)

            if expanded {
                MSDivider()
                VStack(alignment: .leading, spacing: 8) {
                    ForEach(hits) { h in
                        VStack(alignment: .leading, spacing: 2) {
                            HStack {
                                Text("\(h.docTitle) · #\(h.chunkIndex)")
                                    .font(Font.system(size: 11.5, weight: .semibold))
                                    .foregroundColor(AppColors.onSurface)
                                    .lineLimit(1)
                                Spacer()
                                MSBadge(text: String(format: "cos %.3f", h.score), tone: .ok)
                            }
                            Text(h.text)
                                .font(Font.system(size: 11.5, weight: .regular))
                                .foregroundColor(AppColors.muted)
                                .lineLimit(3)
                        }
                    }
                }
            }
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 8)
        .background(AppColors.successContainer.opacity(0.65))
        .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous)
                .stroke(AppColors.successBorder, lineWidth: 1)
        )
    }
}

struct AppMarkdownView: View {
    let text: String
    var roleplayStyling: Bool = false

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
        VStack(alignment: .leading, spacing: 10) {
            ForEach(segs) { seg in
                switch seg {
                case .code(_, let lang, let body):
                    MSCodeBlockView(language: lang, code: body)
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
        VStack(alignment: .leading, spacing: 4) {
            ForEach(Array(lines.enumerated()), id: \.offset) { _, rawLine in
                let line = rawLine.trimmingCharacters(in: .whitespaces)
                if line.isEmpty {
                    Spacer().frame(height: 4)
                } else if line.hasPrefix("### ") {
                    inlineText(String(line.dropFirst(4)))
                        .font(Font.system(size: 14.5, weight: .semibold))
                        .foregroundColor(AppColors.onSurface)
                        .padding(.top, 4)
                } else if line.hasPrefix("## ") {
                    inlineText(String(line.dropFirst(3)))
                        .font(Font.system(size: 15.5, weight: .semibold))
                        .foregroundColor(AppColors.onSurface)
                        .padding(.top, 4)
                } else if line.hasPrefix("# ") {
                    inlineText(String(line.dropFirst(2)))
                        .font(AppType.title)
                        .foregroundColor(AppColors.onSurface)
                        .padding(.top, 4)
                } else if line.hasPrefix("> ") {
                    HStack(alignment: .top, spacing: 8) {
                        RoundedRectangle(cornerRadius: 1.5, style: .continuous)
                            .fill(AppColors.outline)
                            .frame(width: 2.5)
                        inlineText(String(line.dropFirst(2)))
                            .font(AppType.label)
                            .foregroundColor(AppColors.onSurfaceVariant)
                            .lineSpacing(3.5)
                    }
                    .padding(.vertical, 3)
                    .padding(.leading, 2)
                } else if line.hasPrefix("- ") || line.hasPrefix("* ") {
                    HStack(alignment: .top, spacing: 7) {
                        Text("•")
                            .font(AppType.caption)
                            .foregroundColor(AppColors.muted)
                            .padding(.top, 2)
                        inlineText(String(line.dropFirst(2)))
                            .font(AppType.body)
                            .foregroundColor(AppColors.onSurface)
                            .lineSpacing(3.5)
                    }
                } else {
                    inlineText(rawLine)
                        .font(AppType.body)
                        .foregroundColor(AppColors.onSurface)
                        .lineSpacing(3.5)
                }
            }
        }
        .textSelection(.enabled)
    }

    private func inlineText(_ s: String) -> Text {
        if roleplayStyling && s.contains("*") {
            return roleplayStyledText(s)
        }
        if let attr = try? AttributedString(markdown: s, options: .init(interpretedSyntax: .inlineOnlyPreservingWhitespace)) {
            return Text(attr)
        }
        return Text(s)
    }

    /// Tavern RP typography: renders `*action descriptions*` in muted italic while keeping spoken dialogue crisp.
    private func roleplayStyledText(_ line: String) -> Text {
        var result = Text("")
        var current = ""
        var inAction = false
        for ch in line {
            if ch == "*" {
                if !current.isEmpty {
                    let piece = inAction
                        ? Text(current).italic().foregroundColor(AppColors.onSurfaceVariant)
                        : Text(current).foregroundColor(AppColors.onSurface)
                    result = result + piece
                    current = ""
                }
                inAction.toggle()
            } else {
                current.append(ch)
            }
        }
        if !current.isEmpty {
            let piece = inAction
                ? Text(current).italic().foregroundColor(AppColors.onSurfaceVariant)
                : Text(current).foregroundColor(AppColors.onSurface)
            result = result + piece
        }
        return result
    }
}

private struct MSCodeBlockView: View {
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
                MSButton(title: copied ? "已复制" : "复制", icon: copied ? "checkmark" : "doc.on.doc", variant: .ghost, size: .xs) {
                    UIPasteboard.general.string = code
                    copied = true
                    DispatchQueue.main.asyncAfter(deadline: .now() + 1.4) { copied = false }
                }
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 5)
            .background(AppColors.surfaceHigh)

            MSDivider()

            ScrollView(.horizontal, showsIndicators: false) {
                Text(code)
                    .font(AppType.mono)
                    .foregroundColor(AppColors.onSurface)
                    .textSelection(.enabled)
                    .padding(11)
            }
        }
        .background(AppColors.surfaceSubtle)
        .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous)
                .stroke(AppColors.outline, lineWidth: 1)
        )
    }
}

// MARK: - 10. Compatibility Adapters (keeps helper sheets cleanly wired to shared primitives)

struct AppDivider: View {
    var body: some View { MSDivider() }
}

struct AppTag: View {
    let text: String
    var fg: Color = AppColors.onSurfaceVariant
    var bg: Color = AppColors.surfaceSubtle
    var body: some View {
        MSBadge(text: text, tone: fg == AppColors.success ? .ok : (fg == AppColors.warning ? .warn : (fg == AppColors.error ? .danger : (fg == AppColors.primary ? .accent : .neutral))))
    }
}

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
        MSPanel(contentPadding: padding, content: content)
    }
}

enum AppButtonVariant { case filled, accent, tonal, outlined, text }

struct AppButtonStyle: ButtonStyle {
    let variant: AppButtonVariant
    let fullWidth: Bool
    init(_ variant: AppButtonVariant, fullWidth: Bool = false) {
        self.variant = variant
        self.fullWidth = fullWidth
    }
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(Font.system(size: 13.5, weight: (variant == .filled || variant == .accent) ? .semibold : .medium))
            .foregroundColor((variant == .filled || variant == .accent) ? AppColors.onPrimary : AppColors.onSurface)
            .padding(.horizontal, 14)
            .frame(maxWidth: fullWidth ? .infinity : nil)
            .frame(minHeight: (variant == .filled || variant == .accent) ? 40 : 34)
            .background((variant == .filled || variant == .accent) ? AppColors.primary : (variant == .tonal ? AppColors.surfaceHigh : (variant == .outlined ? AppColors.surface : Color.clear)))
            .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous)
                    .stroke(variant == .text ? Color.clear : AppColors.outline, lineWidth: (variant == .outlined || variant == .tonal) ? 1 : 0)
            )
            .opacity(configuration.isPressed ? 0.88 : 1.0)
    }
}

struct AppOptionRow<T: Hashable>: View {
    let label: String
    let options: [(title: String, value: T)]
    @Binding var selection: T
    var body: some View {
        HStack(spacing: 12) {
            Text(label)
                .font(AppType.label)
                .foregroundColor(AppColors.onSurfaceVariant)
            Spacer(minLength: 8)
            MSSegmentedControl(items: options, selection: $selection, compact: true)
        }
        .frame(minHeight: 42)
    }
}
