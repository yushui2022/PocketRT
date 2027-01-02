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

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: AppSpacing.s16) {
                // Top Tavern Hero & Action Strip
                AppCard {
                    VStack(alignment: .leading, spacing: AppSpacing.s12) {
                        HStack(alignment: .top, spacing: AppSpacing.s12) {
                            VStack(alignment: .leading, spacing: AppSpacing.s4) {
                                HStack(spacing: AppSpacing.s8) {
                                    Text("端侧离线酒馆")
                                        .font(AppType.title)
                                        .foregroundColor(AppColors.onSurface)
                                    AppTag(
                                        text: "SillyTavern V2",
                                        fg: AppColors.primary,
                                        bg: AppColors.primaryContainer
                                    )
                                }
                                Text("兼容 V2 .png / .json 角色卡直读、关键词世界书动态触发、多开场白与重Roll多分支，人设前缀常驻 KV 缓存零遗忘。")
                                    .font(AppType.caption)
                                    .foregroundColor(AppColors.onSurfaceVariant)
                                    .lineSpacing(2)
                            }
                            Spacer(minLength: AppSpacing.s4)
                        }

                        AppDivider()

                        VStack(spacing: AppSpacing.s8) {
                            HStack(spacing: AppSpacing.s8) {
                                Button {
                                    showPersonaSheet = true
                                } label: {
                                    HStack(spacing: AppSpacing.s4) {
                                        Image(systemName: "person.text.rectangle")
                                            .font(.system(size: 12, weight: .medium))
                                        Text("玩家身份：\(tavern.persona.name)")
                                            .font(AppType.caption)
                                            .lineLimit(1)
                                        Spacer(minLength: 4)
                                        Image(systemName: "chevron.right")
                                            .font(.system(size: 10, weight: .semibold))
                                            .foregroundColor(AppColors.onSurfaceVariant)
                                    }
                                    .foregroundColor(AppColors.onSurface)
                                    .padding(.horizontal, AppSpacing.s12)
                                    .frame(maxWidth: .infinity)
                                    .frame(height: 36)
                                    .background(AppColors.bg)
                                    .clipShape(RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous))
                                    .overlay(
                                        RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous)
                                            .stroke(AppColors.outlineStrong, lineWidth: 1)
                                    )
                                }
                                AppTag(text: "KV 前缀常驻", fg: AppColors.success, bg: AppColors.successContainer)
                            }

                            HStack(spacing: AppSpacing.s8) {
                                Button {
                                    showImporter = true
                                } label: {
                                    HStack(spacing: AppSpacing.s4) {
                                        Image(systemName: "square.and.arrow.down")
                                            .font(.system(size: 12, weight: .medium))
                                        Text("导入 PNG / JSON")
                                            .font(AppType.caption)
                                    }
                                    .foregroundColor(AppColors.primary)
                                    .frame(maxWidth: .infinity)
                                    .frame(height: 36)
                                    .background(AppColors.primaryContainer)
                                    .clipShape(RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous))
                                    .overlay(
                                        RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous)
                                            .stroke(AppColors.primary.opacity(0.4), lineWidth: 1)
                                    )
                                }

                                Button {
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
                                } label: {
                                    HStack(spacing: AppSpacing.s4) {
                                        Image(systemName: "plus")
                                            .font(.system(size: 12, weight: .semibold))
                                        Text("新建角色卡")
                                            .font(AppType.caption)
                                    }
                                    .foregroundColor(AppColors.onPrimary)
                                    .frame(maxWidth: .infinity)
                                    .frame(height: 36)
                                    .background(AppColors.primary)
                                    .clipShape(RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous))
                                }
                            }
                        }

                        if !tavern.lastImportStatus.isEmpty {
                            Text(tavern.lastImportStatus)
                                .font(AppType.caption)
                                .foregroundColor(AppColors.success)
                        }
                    }
                }

                // Character Cards List
                ForEach(tavern.cards) { card in
                    characterCardRow(card)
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
    private func characterCardRow(_ card: TavernCharacterCard) -> some View {
        let isActive = (tavern.activeCardID == card.id)
        AppCard {
            VStack(alignment: .leading, spacing: AppSpacing.s12) {
                HStack(alignment: .center, spacing: AppSpacing.s12) {
                    Text(card.monogram)
                        .font(Font.system(size: 15, weight: .semibold))
                        .foregroundColor(AppColors.primary)
                        .frame(width: 44, height: 44)
                        .background(AppColors.primaryContainer)
                        .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
                        .overlay(
                            RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous)
                                .stroke(AppColors.outlineStrong, lineWidth: 1)
                        )

                    VStack(alignment: .leading, spacing: 3) {
                        HStack(spacing: AppSpacing.s8) {
                            Text(card.name)
                                .font(AppType.title)
                                .foregroundColor(AppColors.onSurface)
                            if isActive {
                                AppTag(text: "演绎中", fg: AppColors.success, bg: AppColors.successContainer)
                            }
                        }
                        Text(card.tagline)
                            .font(AppType.caption)
                            .foregroundColor(AppColors.onSurfaceVariant)
                    }
                    Spacer()
                }

                Text(TavernStore.expandMacros(card.description, charName: card.name, userName: tavern.persona.name))
                    .font(AppType.body)
                    .foregroundColor(AppColors.onSurface)
                    .lineLimit(3)
                    .lineSpacing(3)

                HStack(spacing: AppSpacing.s8) {
                    AppTag(text: "开场白 \(card.allGreetings.count) 段")
                    AppTag(
                        text: "世界书 \(card.lorebook.count) 条",
                        fg: card.lorebook.isEmpty ? AppColors.onSurfaceVariant : AppColors.primary,
                        bg: card.lorebook.isEmpty ? AppColors.surfaceHigh : AppColors.primaryContainer
                    )
                    ForEach(card.tags.prefix(2), id: \.self) { t in
                        AppTag(text: t)
                    }
                }

                AppDivider()

                HStack(spacing: AppSpacing.s8) {
                    Button {
                        startRoleplay(with: card)
                    } label: {
                        HStack(spacing: AppSpacing.s4) {
                            Image(systemName: "sparkles")
                                .font(.system(size: 12, weight: .semibold))
                            Text("开始演绎")
                                .font(AppType.label)
                        }
                        .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(AppButtonStyle(.filled))

                    Button("编辑 / 世界书") {
                        editingCard = card
                    }
                    .buttonStyle(AppButtonStyle(.outlined))

                    Button {
                        exportedJSONCard = card
                    } label: {
                        Image(systemName: "square.and.arrow.up")
                            .font(.system(size: 14, weight: .medium))
                    }
                    .buttonStyle(AppButtonStyle(.tonal))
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
