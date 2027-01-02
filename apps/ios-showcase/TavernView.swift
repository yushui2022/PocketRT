import SwiftUI
import UniformTypeIdentifiers
import UIKit

/// On-Device SillyTavern V2 Character Card Hub, Lorebook Editor & Persona Manager.
/// Runs 100% offline with prefix KV pinning and zero Core SDK binary bloat.
struct TavernView: View {
    @EnvironmentObject var engine: EngineManager
    @EnvironmentObject var chatStore: ChatStore
    @EnvironmentObject var tavern: TavernStore
    @Binding var selectedAppTab: Int

    @State private var showImporter = false
    @State private var showPersonaSheet = false
    @State private var editingCard: TavernCharacterCard? = nil
    @State private var exportedJSONCard: TavernCharacterCard? = nil
    @State private var selectedTagFilter: String = "全部"
    @State private var searchText: String = ""

    private var availableTags: [String] {
        var tags: [String] = ["全部"]
        for c in tavern.cards {
            if let first = c.tags.first, !tags.contains(first) {
                tags.append(first)
            }
        }
        return tags
    }

    private var filteredCards: [TavernCharacterCard] {
        tavern.cards.filter { card in
            if selectedTagFilter != "全部" && !card.tags.contains(selectedTagFilter) {
                return false
            }
            let q = searchText.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            if q.isEmpty { return true }
            return card.name.lowercased().contains(q)
                || card.tagline.lowercased().contains(q)
                || card.description.lowercased().contains(q)
                || card.tags.contains(where: { $0.lowercased().contains(q) })
        }
    }

    private var totalLoreEntries: Int {
        tavern.cards.reduce(0) { $0 + $1.lorebook.count }
    }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: AppSpacing.s16) {
                // Moltskin-style Page Header with Unified Action Buttons
                MSPageHeader(
                    title: "端侧酒馆",
                    subtitle: "V2 角色卡 · 世界书 · 前缀常驻"
                ) {
                    MSButton(title: "导入", icon: "square.and.arrow.down", variant: .secondary, size: .sm) {
                        showImporter = true
                    }
                    MSButton(title: "新建", icon: "plus", variant: .primary, size: .sm) {
                        editingCard = TavernCharacterCard(
                            name: "新角色",
                            tagline: "自定义角色卡",
                            monogram: "角色",
                            description: "{{char}} 的背景与身份设定...",
                            personality: "冷静、鲜活",
                            scenario: "{{char}} 与 {{user}} 初次相遇。",
                            firstMessage: "*{{char}} 抬起头看向走近的 {{user}}。*\n\n「你好，{{user}}。」",
                            alternateGreetings: [],
                            mesExample: "",
                            systemPrompt: "",
                            authorNote: "",
                            tags: ["自定义"],
                            lorebook: [],
                            recommendedTemp: 0.72,
                            isBuiltIn: false
                        )
                    }
                }

                // Operational KPI Strip (reuses MSQuotaBarCard)
                MSQuotaBarCard(items: [
                    MSQuotaItem(
                        label: "角色卡库",
                        value: "\(tavern.cards.count)",
                        denominator: "张",
                        meta: tavern.activeCardID != nil ? "1 演绎中" : "待开启",
                        ratio: min(1.0, Double(tavern.cards.count) / 8.0),
                        tone: tavern.activeCardID != nil ? .ok : .neutral
                    ),
                    MSQuotaItem(
                        label: "世界书条目",
                        value: "\(totalLoreEntries)",
                        denominator: "条",
                        meta: "KV 自动匹配",
                        ratio: min(1.0, Double(totalLoreEntries) / 20.0),
                        tone: .accent
                    )
                ], columns: 2)

                if !tavern.lastImportStatus.isEmpty {
                    MSBadge(text: tavern.lastImportStatus, tone: .ok, dot: true)
                }

                // Single Cohesive Operational Character Table Panel (Moltskin `overview.png` pattern!)
                MSPanel(contentPadding: 0) {
                    VStack(spacing: 0) {
                        // Filter Tabs with live counts
                        MSFilterTabBar(
                            items: availableTags.map { tag in
                                let cnt = (tag == "全部")
                                    ? tavern.cards.count
                                    : tavern.cards.filter { $0.tags.contains(tag) }.count
                                return MSFilterTabItem(value: tag, title: tag, count: cnt)
                            },
                            selection: $selectedTagFilter,
                            scrollable: true
                        )
                        .padding(.horizontal, 14)
                        .padding(.top, 6)

                        // Search + Persona Switcher Toolbar
                        HStack(spacing: 8) {
                            MSSearchField(placeholder: "搜索角色、设定或标签...", text: $searchText)
                            MSButton(title: tavern.persona.name, icon: "person", variant: .secondary, size: .sm) {
                                showPersonaSheet = true
                            }
                        }
                        .padding(.horizontal, 14)
                        .padding(.vertical, 10)

                        MSDivider()

                        if filteredCards.isEmpty {
                            MSEmptyState(
                                icon: "magnifyingglass",
                                title: "未找到匹配的角色卡",
                                message: "尝试清空搜索词或切回「全部」标签查看内置角色。",
                                actionTitle: "重置筛选",
                                action: {
                                    searchText = ""
                                    selectedTagFilter = "全部"
                                }
                            )
                        } else {
                            ForEach(Array(filteredCards.enumerated()), id: \.element.id) { idx, card in
                                characterTableRow(
                                    card,
                                    isPrimaryFocus: (tavern.activeCardID == card.id) || (tavern.activeCardID == nil && idx == 0),
                                    showDivider: idx < filteredCards.count - 1
                                )
                            }
                        }
                    }
                }
            }
            .padding(.horizontal, AppSpacing.s16)
            .padding(.top, AppSpacing.s16)
            .padding(.bottom, 84)
        }
        .background(AppColors.bg.ignoresSafeArea())
        .fileImporter(
            isPresented: $showImporter,
            allowedContentTypes: [.png, .json, .data]
        ) { res in
            if case let .success(url) = res {
                let scoped = url.startAccessingSecurityScopedResource()
                defer { if scoped { url.stopAccessingSecurityScopedResource() } }
                if let data = try? Data(contentsOf: url) {
                    _ = tavern.importCardData(data)
                }
            }
        }
        .sheet(isPresented: $showPersonaSheet) {
            TavernPersonaSheet(tavern: tavern)
        }
        .sheet(item: $editingCard) { card in
            TavernCardEditorSheet(
                card: card,
                onSave: { updated in tavern.upsertCard(updated) },
                onDelete: card.isBuiltIn ? nil : { tavern.deleteCard(card.id) }
            )
        }
        .sheet(item: $exportedJSONCard) { card in
            TavernExportSheet(jsonText: tavern.exportCardV2JSON(card), cardName: card.name)
        }
    }

    @ViewBuilder
    private func characterTableRow(_ card: TavernCharacterCard, isPrimaryFocus: Bool, showDivider: Bool) -> some View {
        let isActive = (tavern.activeCardID == card.id)
        let desc = TavernStore.expandMacros(card.description, charName: card.name, userName: tavern.persona.name)
        let badges: [(String, MSTone)] = [
            ("\(card.allGreetings.count) 开场", .neutral),
            ("\(card.lorebook.count) 世界书", .neutral)
        ] + (card.tags.first.map { [($0, isActive ? MSTone.accent : MSTone.neutral)] } ?? [])

        MSDataRow(
            monogram: card.monogram,
            iconTone: isActive ? .accent : .neutral,
            title: card.name,
            subtitle: "\(card.tagline) · \(desc)",
            statusText: isActive ? "演绎中" : nil,
            statusTone: .ok,
            badges: badges,
            showDivider: showDivider
        ) {
            HStack(spacing: 6) {
                MSButton(
                    title: isActive ? "继续" : "演绎",
                    icon: "play.fill",
                    variant: isPrimaryFocus ? .primary : .secondary,
                    size: .xs
                ) {
                    startRoleplay(with: card)
                }

                Menu {
                    Button {
                        editingCard = card
                    } label: {
                        Label("编辑角色与世界书", systemImage: "pencil")
                    }
                    Button {
                        exportedJSONCard = card
                    } label: {
                        Label("导出 V2 JSON", systemImage: "square.and.arrow.up")
                    }
                } label: {
                    Image(systemName: "ellipsis")
                        .font(.system(size: 13, weight: .semibold))
                        .foregroundColor(AppColors.muted)
                        .frame(width: 28, height: 28)
                        .background(AppColors.surfaceSubtle)
                        .clipShape(RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous))
                        .overlay(
                            RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous)
                                .stroke(AppColors.outlineSoft, lineWidth: 1)
                        )
                }
            }
        }
    }

    private func startRoleplay(with card: TavernCharacterCard) {
        tavern.selectCard(card.id)
        engine.temperature = card.recommendedTemp
        let sess = chatStore.createTavernSession(
            card: card,
            userName: tavern.persona.name,
            modelName: engine.selectedModel?.displayName ?? ""
        )
        engine.resetSession(ownerChatSessionID: sess.id)
        let baseSys = tavern.buildRoleplaySystemPrompt(for: card, matchedLoreBlock: "")
        engine.pinSystemPrefix(baseSys)
        selectedAppTab = 0 // Jump straight to Chat tab in Tavern RP mode!
    }
}

private struct TavernPersonaSheet: View {
    @ObservedObject var tavern: TavernStore
    @Environment(\.dismiss) private var dismiss
    @State private var name: String = ""
    @State private var bio: String = ""

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: AppSpacing.s16) {
                    AppCard {
                        VStack(alignment: .leading, spacing: AppSpacing.s12) {
                            Text("玩家角色名 ({{user}})")
                                .font(AppType.label)
                                .foregroundColor(AppColors.onSurface)
                            TextField("例如：旅人 / 阿澈", text: $name)
                                .font(AppType.body)
                                .padding(AppSpacing.s12)
                                .background(AppColors.bg)
                                .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
                                .overlay(
                                    RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous)
                                        .stroke(AppColors.outlineStrong, lineWidth: 1)
                                )

                            Text("身份简介与人设背景")
                                .font(AppType.label)
                                .foregroundColor(AppColors.onSurface)
                            TextField("简述你的性格、外观或与角色的关系...", text: $bio, axis: .vertical)
                                .font(AppType.body)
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
                .padding(.horizontal, AppSpacing.s16)
            .padding(.top, AppSpacing.s16)
            .padding(.bottom, 84)
            }
            .background(AppColors.bg.ignoresSafeArea())
            .navigationTitle("玩家身份设定")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("取消") { dismiss() }
                        .foregroundColor(AppColors.onSurfaceVariant)
                }
                ToolbarItem(placement: .confirmationAction) {
                    Button("保存") {
                        let cleanName = name.trimmingCharacters(in: .whitespacesAndNewlines)
                        tavern.savePersona(TavernUserPersona(
                            name: cleanName.isEmpty ? "旅人" : cleanName,
                            bio: bio.trimmingCharacters(in: .whitespacesAndNewlines)
                        ))
                        dismiss()
                    }
                    .foregroundColor(AppColors.primary)
                }
            }
            .onAppear {
                name = tavern.persona.name
                bio = tavern.persona.bio
            }
        }
        .preferredColorScheme(.light)
    }
}

struct TavernCardEditorSheet: View {
    @State var card: TavernCharacterCard
    let onSave: (TavernCharacterCard) -> Void
    let onDelete: (() -> Void)?
    @Environment(\.dismiss) private var dismiss

    @State private var newLoreTitle: String = ""
    @State private var newLoreKeys: String = ""
    @State private var newLoreContent: String = ""
    @State private var newGreetingText: String = ""

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: AppSpacing.s16) {
                    AppCard {
                        VStack(alignment: .leading, spacing: AppSpacing.s12) {
                            Text("基础人设")
                                .font(AppType.title)
                                .foregroundColor(AppColors.onSurface)
                            editorField("角色名称 ({{char}})", text: $card.name, lines: 1...1)
                            editorField("一句话头衔", text: $card.tagline, lines: 1...2)
                            editorField("详细设定 (Description)", text: $card.description, lines: 3...7)
                            editorField("性格特质 (Personality)", text: $card.personality, lines: 2...4)
                            editorField("当前场景 (Scenario)", text: $card.scenario, lines: 2...4)
                            editorField("导演指令 (Author's Note · 每轮末尾强引导)", text: $card.authorNote, lines: 2...4)
                        }
                    }

                    AppCard {
                        VStack(alignment: .leading, spacing: AppSpacing.s12) {
                            Text("主开场白与多分支开场白 (\(card.allGreetings.count))")
                                .font(AppType.title)
                                .foregroundColor(AppColors.onSurface)
                            editorField("默认开场白 (first_mes)", text: $card.firstMessage, lines: 3...7)

                            ForEach(Array(card.alternateGreetings.enumerated()), id: \.offset) { idx, g in
                                HStack(alignment: .top, spacing: AppSpacing.s8) {
                                    Text("备选 #\(idx + 2)：\(g)")
                                        .font(AppType.caption)
                                        .foregroundColor(AppColors.onSurfaceVariant)
                                        .lineLimit(3)
                                    Spacer()
                                    Button("删除") {
                                        card.alternateGreetings.remove(at: idx)
                                    }
                                    .font(AppType.caption)
                                    .foregroundColor(AppColors.error)
                                }
                                .padding(AppSpacing.s8)
                                .background(AppColors.bg)
                                .clipShape(RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous))
                            }

                            editorField("新增备选开场白", text: $newGreetingText, lines: 2...4)
                            Button("添加备选开场白") {
                                let t = newGreetingText.trimmingCharacters(in: .whitespacesAndNewlines)
                                guard !t.isEmpty else { return }
                                card.alternateGreetings.append(t)
                                newGreetingText = ""
                            }
                            .buttonStyle(AppButtonStyle(.tonal))
                        }
                    }

                    AppCard {
                        VStack(alignment: .leading, spacing: AppSpacing.s12) {
                            Text("世界书设定集 (Lorebook · \(card.lorebook.count) 条)")
                                .font(AppType.title)
                                .foregroundColor(AppColors.onSurface)
                            Text("当对话中出现触发关键词时，对应设定会自动注入上下文。")
                                .font(AppType.caption)
                                .foregroundColor(AppColors.onSurfaceVariant)

                            ForEach(Array(card.lorebook.enumerated()), id: \.element.id) { idx, entry in
                                VStack(alignment: .leading, spacing: AppSpacing.s4) {
                                    HStack {
                                        Text(entry.title)
                                            .font(AppType.label)
                                            .foregroundColor(AppColors.onSurface)
                                        AppTag(text: entry.keys, fg: AppColors.primary, bg: AppColors.primaryContainer)
                                        Spacer()
                                        Button("移除") {
                                            card.lorebook.remove(at: idx)
                                        }
                                        .font(AppType.caption)
                                        .foregroundColor(AppColors.error)
                                    }
                                    Text(entry.content)
                                        .font(AppType.caption)
                                        .foregroundColor(AppColors.onSurfaceVariant)
                                }
                                .padding(AppSpacing.s12)
                                .background(AppColors.bg)
                                .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
                            }

                            AppDivider()
                            editorField("新词条标题", text: $newLoreTitle, lines: 1...1)
                            editorField("触发关键词（逗号分隔，如：钟楼,怀表）", text: $newLoreKeys, lines: 1...1)
                            editorField("词条设定正文", text: $newLoreContent, lines: 2...5)
                            Button("添加世界书词条") {
                                let ks = newLoreKeys.trimmingCharacters(in: .whitespacesAndNewlines)
                                let ct = newLoreContent.trimmingCharacters(in: .whitespacesAndNewlines)
                                guard !ks.isEmpty, !ct.isEmpty else { return }
                                let tt = newLoreTitle.trimmingCharacters(in: .whitespacesAndNewlines)
                                card.lorebook.append(TavernLoreEntry(
                                    title: tt.isEmpty ? ks : tt,
                                    keys: ks,
                                    content: ct,
                                    enabled: true,
                                    insertionOrder: 100 + card.lorebook.count * 10
                                ))
                                newLoreTitle = ""
                                newLoreKeys = ""
                                newLoreContent = ""
                            }
                            .buttonStyle(AppButtonStyle(.tonal))
                        }
                    }

                    if let onDelete {
                        Button("删除该角色卡") {
                            onDelete()
                            dismiss()
                        }
                        .buttonStyle(AppButtonStyle(.outlined, fullWidth: true))
                        .foregroundColor(AppColors.error)
                    }
                }
                .padding(.horizontal, AppSpacing.s16)
            .padding(.top, AppSpacing.s16)
            .padding(.bottom, 84)
            }
            .background(AppColors.bg.ignoresSafeArea())
            .navigationTitle("编辑角色卡与世界书")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("取消") { dismiss() }
                        .foregroundColor(AppColors.onSurfaceVariant)
                }
                ToolbarItem(placement: .confirmationAction) {
                    Button("保存") {
                        card.monogram = String(card.name.prefix(2))
                        onSave(card)
                        dismiss()
                    }
                    .foregroundColor(AppColors.primary)
                }
            }
        }
        .preferredColorScheme(.light)
    }

    @ViewBuilder
    private func editorField(_ label: String, text: Binding<String>, lines: ClosedRange<Int>) -> some View {
        VStack(alignment: .leading, spacing: AppSpacing.s4) {
            Text(label)
                .font(AppType.caption)
                .foregroundColor(AppColors.onSurfaceVariant)
            TextField(label, text: text, axis: .vertical)
                .font(AppType.body)
                .foregroundColor(AppColors.onSurface)
                .lineLimit(lines)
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

private struct TavernExportSheet: View {
    let jsonText: String
    let cardName: String
    @Environment(\.dismiss) private var dismiss
    @State private var copied = false

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: AppSpacing.s16) {
                    HStack(spacing: AppSpacing.s8) {
                        Button(copied ? "已复制 JSON" : "复制 V2 JSON") {
                            UIPasteboard.general.string = jsonText
                            copied = true
                        }
                        .buttonStyle(AppButtonStyle(.filled))

                        ShareLink(item: jsonText) {
                            Text("分享角色卡")
                        }
                        .buttonStyle(AppButtonStyle(.outlined))
                    }

                    Text(jsonText)
                        .font(.system(size: 12, weight: .regular, design: .monospaced))
                        .foregroundColor(AppColors.onSurface)
                        .textSelection(.enabled)
                        .padding(AppSpacing.s12)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(AppColors.surface)
                        .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
                        .overlay(
                            RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous)
                                .stroke(AppColors.outline, lineWidth: 1)
                        )
                }
                .padding(.horizontal, AppSpacing.s16)
            .padding(.top, AppSpacing.s16)
            .padding(.bottom, 84)
            }
            .background(AppColors.bg.ignoresSafeArea())
            .navigationTitle("导出 \(cardName) (V2)")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("完成") { dismiss() }
                        .foregroundColor(AppColors.primary)
                }
            }
        }
        .preferredColorScheme(.light)
    }
}
