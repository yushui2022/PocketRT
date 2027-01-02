import SwiftUI
import PhotosUI
import UniformTypeIdentifiers
import UIKit

private struct ChatMessageItem: Identifiable, Equatable {
    let id: UUID
    let isUser: Bool
    var text: String
    var modelName: String
    var attachedImages: [UIImage] = []
    var tokPerSec: Double = 0
    var prefillTokPerSec: Double = 0
    var totalElapsedSec: Double = 0
    var backendSummary: String = ""
    var forwardSteps: UInt32 = 0
    var specDrafted: UInt32 = 0
    var specAccepted: UInt32 = 0
    var visionEncodeMs: Double = 0
    var peakMemoryMB: Double = 0
    var contextUsedTokens: UInt32 = 0
    var contextMaxTokens: UInt32 = 0
    var generatedTokens: UInt32 = 0
    var ttftMs: Double = 0
    var streamStartedAt: Date = Date()
    var thinkDurationSec: Double = 0
    var jumpAheadTokens: UInt32 = 0
    var skillCardKind: String = ""
    var variants: [String] = []
    var activeVariantIndex: Int = 0
    var matchedLoreTitles: [String] = []
    var ragHits: [KBSearchHit] = []
    var ragMs: Double = 0
    var isStreaming: Bool = false
    var wasCancelled: Bool = false

    static func == (lhs: ChatMessageItem, rhs: ChatMessageItem) -> Bool {
        lhs.id == rhs.id &&
        lhs.isUser == rhs.isUser &&
        lhs.text == rhs.text &&
        lhs.modelName == rhs.modelName &&
        lhs.tokPerSec == rhs.tokPerSec &&
        lhs.prefillTokPerSec == rhs.prefillTokPerSec &&
        lhs.totalElapsedSec == rhs.totalElapsedSec &&
        lhs.contextUsedTokens == rhs.contextUsedTokens &&
        lhs.generatedTokens == rhs.generatedTokens &&
        lhs.activeVariantIndex == rhs.activeVariantIndex &&
        lhs.variants.count == rhs.variants.count &&
        lhs.skillCardKind == rhs.skillCardKind &&
        lhs.isStreaming == rhs.isStreaming &&
        lhs.wasCancelled == rhs.wasCancelled &&
        lhs.attachedImages.count == rhs.attachedImages.count
    }
}

private struct EditingMessageTarget: Identifiable {
    let id: UUID
    var text: String
}

struct ChatView: View {
    @EnvironmentObject var engine: EngineManager
    @EnvironmentObject var store: ChatStore
    @EnvironmentObject var tavern: TavernStore
    @EnvironmentObject var kb: KnowledgeBaseStore
    @EnvironmentObject var voice: VoiceAssistant
    @EnvironmentObject var apiServer: LocalApiServer
    @Binding var selectedAppTab: Int

    @State private var messages: [ChatMessageItem] = []
    @State private var draftText: String = ""
    @State private var selectedPhotoItems: [PhotosPickerItem] = []
    @State private var pendingImages: [UIImage] = []
    @State private var skillMode: ChatSkillMode = .freeChat
    @State private var showXRayTelemetry: Bool = false
    @State private var maxReplyTokens: UInt32 = 512
    @State private var copiedMessageID: UUID?
    @State private var compactedSummary: String = ""
    @State private var compactedMessageCount: Int = 0
    @State private var showSessionsSheet = false
    @State private var showParamsSheet = false
    @State private var showApiSheet = false
    @State private var showDirectorSheet = false
    @State private var showKBSheet = false
    @State private var inspectLoreTitles: [String]? = nil
    @State private var hideKVRestoreBanner = false
    @State private var editingTarget: EditingMessageTarget? = nil
    @FocusState private var composerFocused: Bool

    private let starterPrompts: [(tag: String, icon: String, prompt: String)] = [
        ("技术解析", "memorychip", "为什么手机端跑大模型最怕脏内存暴涨？"),
        ("一句话指令", "creditcard", "帮我记一笔今天中午瑞幸冰拿铁 26.5 元"),
        ("代码生成", "chevron.left.forwardslash.chevron.right", "写一个零堆分配的 C++20 环形缓冲区")
    ]

    private var activeTavernCard: TavernCharacterCard? {
        if let cid = store.activeSession.tavernCardID {
            return tavern.cards.first(where: { $0.id == cid })
        }
        return nil
    }

    var body: some View {
        VStack(spacing: 0) {
            chatSessionStrip
            AppDivider()

            if let card = activeTavernCard {
                tavernActiveBanner(card)
                AppDivider()
            }

            ScrollViewReader { proxy in
                ScrollView {
                    if messages.isEmpty && activeTavernCard == nil {
                        welcomeView
                    } else {
                        LazyVStack(spacing: AppSpacing.s16) {
                            HStack(spacing: 6) {
                                MSBadge(text: engine.activeAcceleratorShortLabel, tone: .accent, icon: "cpu")
                                MSBadge(text: engine.activeKVLabel == "AUTO" ? "AUTO KV" : "\(engine.activeKVLabel) KV", tone: .neutral)
                                Spacer()
                            }

                            if !hideKVRestoreBanner &&
                                engine.lastKVRestoreTokens > 0 &&
                                engine.lastKVRestoreSessionID == store.activeSessionID {
                                MSPanel(contentPadding: 10) {
                                    HStack(spacing: 8) {
                                        MSExecutionTrace(steps: [
                                            MSExecutionStep(
                                                title: "已从 .kvsnap 热恢复 \(EngineManager.formatTokCount(engine.lastKVRestoreTokens)) 上下文",
                                                detail: "免重算 Prefill，续聊零冷启动等待",
                                                status: .done,
                                                trailing: String(format: "%.0f ms", engine.lastKVRestoreMs)
                                            )
                                        ])
                                        Button {
                                            withAnimation(.easeOut(duration: 0.14)) { hideKVRestoreBanner = true }
                                        } label: {
                                            Image(systemName: "xmark")
                                                .font(.system(size: 10, weight: .semibold))
                                                .foregroundColor(AppColors.muted)
                                        }
                                        .buttonStyle(.plain)
                                    }
                                }
                            }
                            ForEach(Array(messages.enumerated()), id: \.element.id) { idx, msg in
                                messageRow(msg, index: idx)
                                    .id(msg.id)
                            }
                            if let last = messages.last, !last.isUser, !last.isStreaming, activeTavernCard == nil {
                                followUpSuggestionsRow
                            }
                            Color.clear
                                .frame(height: AppSpacing.s8)
                                .id("chat_bottom_anchor")
                        }
                        .padding(.horizontal, AppSpacing.s16)
                        .padding(.vertical, AppSpacing.s12)
                    }
                }
                .background(AppColors.bg)
                .scrollDismissesKeyboard(.interactively)
                .onChange(of: messages.count) { _ in
                    withAnimation(.easeOut(duration: 0.2)) {
                        proxy.scrollTo("chat_bottom_anchor", anchor: .bottom)
                    }
                }
                .onChange(of: engine.streamedText) { live in
                    guard let lastIdx = messages.indices.last, messages[lastIdx].isStreaming else { return }
                    if !live.isEmpty {
                        messages[lastIdx].text = live
                        if MSThinkParser.containsCloseTag(live) && messages[lastIdx].thinkDurationSec == 0 {
                            messages[lastIdx].thinkDurationSec = max(0.1, Date().timeIntervalSince(messages[lastIdx].streamStartedAt))
                        }
                        voice.feedStreamingText(
                            live,
                            messageID: messages[lastIdx].id,
                            stripRoleplayActions: activeTavernCard != nil,
                            isFinal: false
                        )
                    }
                    proxy.scrollTo("chat_bottom_anchor", anchor: .bottom)
                }
            }

            AppDivider()
            composerDock
        }
        .background(AppColors.bg.ignoresSafeArea())
        .onAppear {
            loadActiveSessionIntoUI()
            if !store.activeSession.messages.isEmpty &&
                engine.currentContextTokens == 0 &&
                store.hasSnapshot(for: store.activeSessionID) {
                engine.restoreKVSnapshot(
                    from: store.snapshotURL(for: store.activeSessionID),
                    ownerChatSessionID: store.activeSessionID
                )
            }
        }
        .onChange(of: store.activeSessionID) { _ in
            voice.stopSpeaking()
            hideKVRestoreBanner = false
            loadActiveSessionIntoUI()
        }
        .onChange(of: engine.selectedModel?.id) { _ in
            compactedSummary = ""
            compactedMessageCount = 0
            if !store.activeSession.messages.isEmpty &&
                store.hasSnapshot(for: store.activeSessionID) {
                engine.restoreKVSnapshot(
                    from: store.snapshotURL(for: store.activeSessionID),
                    ownerChatSessionID: store.activeSessionID
                )
            }
        }
        .onChange(of: selectedPhotoItems) { items in
            guard !items.isEmpty else { return }
            Task {
                var loaded: [UIImage] = []
                for item in items.prefix(3) {
                    if let data = try? await item.loadTransferable(type: Data.self),
                       let img = UIImage(data: data) {
                        loaded.append(img)
                    }
                }
                if !loaded.isEmpty {
                    pendingImages = Array((pendingImages + loaded).prefix(3))
                }
                selectedPhotoItems = []
            }
        }
        .sheet(isPresented: $showSessionsSheet) {
            SessionsSheet(
                store: store,
                onCreateNew: { startNewChat() },
                onSelect: { id in
                    store.selectSession(id)
                    engine.restoreKVSnapshot(from: store.snapshotURL(for: id), ownerChatSessionID: id)
                }
            )
        }
        .sheet(isPresented: $showParamsSheet) {
            ChatParamsSheet(
                systemPrompt: $engine.systemPrompt,
                temperature: $engine.temperature,
                minP: $engine.minP,
                topP: $engine.topP,
                repeatPenalty: $engine.repeatPenalty,
                maxTokens: $maxReplyTokens
            )
        }
        .sheet(isPresented: $showApiSheet) {
            LocalApiSheet(server: apiServer)
        }
        .sheet(isPresented: $showDirectorSheet) {
            if let card = activeTavernCard {
                TavernDirectorNoteSheet(card: card) { updatedNote in
                    var edited = card
                    edited.authorNote = updatedNote
                    tavern.upsertCard(edited)
                }
            }
        }
        .sheet(item: $editingTarget) { target in
            EditMessageSheet(initialText: target.text) { updated in
                applyEditedMessage(id: target.id, newText: updated)
            }
        }
        .sheet(isPresented: $showKBSheet) {
            KnowledgeBaseSheet(kb: kb, engine: engine)
        }
        .sheet(isPresented: Binding(
            get: { inspectLoreTitles != nil },
            set: { if !$0 { inspectLoreTitles = nil } }
        )) {
            if let titles = inspectLoreTitles {
                LoreMatchInspectSheet(
                    card: activeTavernCard,
                    matchedTitles: titles
                )
            }
        }
        .onAppear {
            if ProcessInfo.processInfo.arguments.contains("--open-kb") {
                showKBSheet = true
            }
        }
    }

    private var chatSessionStrip: some View {
        let maxCtx = max(1, engine.maxContextTokens)
        let kvPct = Double(engine.currentContextTokens) / Double(maxCtx)
        let kvTone: MSTone = kvPct > 0.85 ? .warn : .neutral
        let hasActiveToggle = voice.autoSpeakReplies || showXRayTelemetry || apiServer.isRunning

        return HStack(spacing: 8) {
            MSButton(title: "历史", icon: "clock", variant: .secondary, size: .xs, disabled: engine.isRunning) {
                showSessionsSheet = true
            }

            MSButton(
                title: kb.isEnabledInChat && !kb.documents.isEmpty ? "知识库 \(kb.documents.count)" : "知识库",
                icon: "books.vertical",
                variant: (kb.isEnabledInChat && !kb.documents.isEmpty) ? .primary : .secondary,
                size: .xs,
                disabled: engine.isRunning
            ) {
                showKBSheet = true
            }

            if engine.maxContextTokens > 0 {
                MSBadge(
                    text: "KV \(EngineManager.formatTokCount(engine.currentContextTokens))",
                    tone: kvTone
                )
            }

            Spacer(minLength: 6)

            Menu {
                if engine.currentContextTokens > 48 {
                    Button {
                        compactChatContext()
                    } label: {
                        Label("压缩上下文", systemImage: "arrow.triangle.2.circlepath")
                    }
                    .disabled(engine.isRunning)
                }

                Button {
                    voice.autoSpeakReplies.toggle()
                    if !voice.autoSpeakReplies { voice.stopSpeaking() }
                } label: {
                    Label(voice.autoSpeakReplies ? "自动语音播报：开" : "自动语音播报：关",
                          systemImage: voice.autoSpeakReplies ? "speaker.wave.2.fill" : "speaker.slash")
                }

                Button {
                    withAnimation(.easeOut(duration: 0.15)) { showXRayTelemetry.toggle() }
                } label: {
                    Label(showXRayTelemetry ? "引擎透视 HUD：开" : "引擎透视 HUD：关",
                          systemImage: showXRayTelemetry ? "eye.fill" : "eye")
                }

                Divider()

                Button {
                    showParamsSheet = true
                } label: {
                    Label("采样与提示词参数", systemImage: "slider.horizontal.3")
                }

                Button {
                    showApiSheet = true
                } label: {
                    Label(apiServer.isRunning ? "本地 API (:\(apiServer.port))" : "本地 OpenAI API",
                          systemImage: "network")
                }
            } label: {
                HStack(spacing: 4) {
                    Image(systemName: "slider.horizontal.3")
                        .font(.system(size: 12, weight: .medium))
                    if hasActiveToggle {
                        Circle()
                            .fill(AppColors.primary)
                            .frame(width: 5, height: 5)
                    }
                }
                .foregroundColor(hasActiveToggle ? AppColors.primary : AppColors.onSurfaceVariant)
                .frame(width: 28, height: 28)
                .background(AppColors.surface)
                .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous)
                        .stroke(AppColors.outline, lineWidth: 1)
                )
            }

            MSButton(title: "新对话", icon: "plus", variant: .secondary, size: .xs, disabled: engine.isRunning) {
                startNewChat()
            }
        }
        .padding(.horizontal, AppSpacing.s16)
        .padding(.vertical, 7)
        .background(AppColors.bg)
    }

    private func tavernActiveBanner(_ card: TavernCharacterCard) -> some View {
        HStack(spacing: 8) {
            MSFramedIcon(text: card.monogram, tone: .accent, size: 26)
            VStack(alignment: .leading, spacing: 1) {
                Text("酒馆演绎 · \(card.name)")
                    .font(AppType.label)
                    .foregroundColor(AppColors.onSurface)
                Text("世界书 \(card.lorebook.count) 条就绪 · 玩家：\(tavern.persona.name)")
                    .font(Font.system(size: 11, weight: .regular))
                    .foregroundColor(AppColors.muted)
            }
            Spacer()
            MSButton(title: card.authorNote.isEmpty ? "导演指令" : "导演 ✓", variant: .secondary, size: .xs) {
                showDirectorSheet = true
            }
            MSButton(title: "换角色", variant: .ghost, size: .xs) {
                selectedAppTab = 1
            }
        }
        .padding(.horizontal, AppSpacing.s16)
        .padding(.vertical, 8)
        .background(AppColors.surface)
    }

    private var welcomeView: some View {
        let rawChip = engine.gpuName.isEmpty ? engine.machineID : engine.gpuName
        let chipName = rawChip.localizedCaseInsensitiveContains("simulator") ? "Apple Simulator" : rawChip
        let kvMode = engine.activeKVLabel == "AUTO" ? "AUTO KV" : "\(engine.activeKVLabel) KV"
        let weightMB = engine.mmapWeightMB > 0 ? engine.mmapWeightMB : (engine.selectedModel?.sizeMB ?? 0)
        let dirtyRatio = min(1.0, engine.dirtyRamMB / max(1.0, engine.budgetMB))

        return VStack(alignment: .leading, spacing: AppSpacing.s16) {
            MSPageHeader(
                title: "本地离线工作台",
                subtitle: "\(chipName) · \(engine.activeAcceleratorShortLabel) · \(kvMode)"
            ) {
                MSBadge(
                    text: engine.selectedModel != nil ? "离线就绪" : "待选模型",
                    tone: engine.selectedModel != nil ? .ok : .warn,
                    dot: true
                )
            }
            .padding(.top, 8)

            // Moltskin-style 2x2 Discrete Segmented KPI Card (reuses MSQuotaBarCard)
            MSQuotaBarCard(items: [
                MSQuotaItem(
                    label: "只读 mmap 权重",
                    value: engine.selectedModel != nil ? String(format: "%.0f", weightMB) : "—",
                    denominator: engine.selectedModel != nil ? "MB" : "未加载",
                    meta: "零脏页",
                    ratio: engine.selectedModel != nil ? min(1.0, weightMB / 2048.0) : nil,
                    tone: .accent
                ),
                MSQuotaItem(
                    label: "进程脏内存",
                    value: String(format: "%.1f", engine.dirtyRamMB),
                    denominator: String(format: "/ %.0f MB", engine.budgetMB),
                    meta: String(format: "%.0f%% 负载", min(100, dirtyRatio * 100)),
                    ratio: dirtyRatio,
                    tone: engine.dirtyRamMB < engine.budgetMB ? .ok : .danger
                ),
                MSQuotaItem(
                    label: "Decode 堆分配",
                    value: "\(engine.decodeAllocs)",
                    denominator: "次",
                    meta: engine.decodeAllocs == 0 ? "StaticArena" : "需排查",
                    tone: engine.decodeAllocs == 0 ? .ok : .danger
                ),
                MSQuotaItem(
                    label: "端侧酒馆卡",
                    value: "\(tavern.cards.count)",
                    denominator: "张",
                    meta: "V2 / 世界书",
                    tone: .neutral
                )
            ], columns: 2)

            // Quick-Start Operational Command List (reuses MSPanel + MSDataRow)
            if engine.selectedModel != nil {
                MSPanel(
                    title: "快速指令",
                    subtitle: "点击立即在端侧执行，全程零网络",
                    icon: "bolt",
                    iconTone: .accent,
                    contentPadding: 0
                ) {
                    VStack(spacing: 0) {
                        ForEach(Array(starterPrompts.enumerated()), id: \.element.prompt) { idx, item in
                            Button {
                                if item.tag == "一句话指令" {
                                    skillMode = .quickCommand
                                }
                                sendMessage(item.prompt)
                            } label: {
                                MSDataRow(
                                    icon: item.icon,
                                    title: item.prompt,
                                    badges: [(item.tag, item.tag == "一句话指令" ? .accent : .neutral)],
                                    showDivider: idx < starterPrompts.count - 1
                                ) {
                                    Image(systemName: "arrow.up.right")
                                        .font(.system(size: 11.5, weight: .semibold))
                                        .foregroundColor(AppColors.muted)
                                }
                            }
                            .buttonStyle(.plain)
                            .disabled(engine.isRunning)
                        }
                    }
                }
            } else {
                MSPanel(contentPadding: 0) {
                    MSEmptyState(
                        icon: "cpu",
                        title: "尚未加载本地 GGUF 模型",
                        message: "点击顶部右上角的模型选择器导入或切换本地权重，即可开始离线对话与 JSON 提取。"
                    )
                }
            }

            // Quick Capability Shortcuts (reuses MSPanel + MSDataRow)
            MSPanel(title: "核心能力工作台", icon: "square.grid.2x2", contentPadding: 0) {
                VStack(spacing: 0) {
                    Button { showKBSheet = true } label: {
                        MSDataRow(
                            icon: "books.vertical",
                            iconTone: .ok,
                            title: "端侧离线 RAG 知识库",
                            subtitle: kb.documents.isEmpty
                                ? "导入 PDF / TXT 或一键加载示例资料，本地向量 Top-3 召回"
                                : "已索引 \(kb.documents.count) 篇文档 · \(kb.totalChunks) 段向量（\(kb.embeddingDim)D）",
                            showDivider: true
                        ) {
                            MSBadge(text: kb.isEnabledInChat ? "已挂载" : "打开", tone: kb.isEnabledInChat ? .ok : .accent)
                        }
                    }
                    .buttonStyle(.plain)

                    Button { selectedAppTab = 2 } label: {
                        MSDataRow(
                            icon: "checkmark.shield",
                            iconTone: .ok,
                            title: "4 项引擎契约实测体检",
                            subtitle: "零脏页 mmap · Fail-Closed · UTF-8 JSON · RAG 向量",
                            showDivider: true
                        ) {
                            MSBadge(text: "去体检", tone: .accent)
                        }
                    }
                    .buttonStyle(.plain)

                    Button { selectedAppTab = 3 } label: {
                        MSDataRow(
                            icon: "doc.text.magnifyingglass",
                            iconTone: .accent,
                            title: "Jump-Ahead 跳步 JSON 消融对比",
                            subtitle: "同模型现场对比标准逐词 vs 跳步状态机延迟与步数",
                            showDivider: false
                        ) {
                            MSBadge(text: "去实测", tone: .neutral)
                        }
                    }
                    .buttonStyle(.plain)
                }
            }
        }
        .padding(.horizontal, AppSpacing.s16)
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private var followUpSuggestionsRow: some View {
        let prompts: [String] = {
            switch skillMode {
            case .quickCommand:
                return ["明早 8:30 提醒我带合同", "保存备忘：周末整理移动端压测表"]
            case .receiptCard:
                return ["城市便利店 矿泉水与三明治 共 18.5 元", "打车去虹桥火车站 64 元"]
            default:
                return ["展开讲讲关键细节", "给我一个可直接落地的总结清单"]
            }
        }()
        return ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: AppSpacing.s8) {
                ForEach(prompts, id: \.self) { p in
                    Button {
                        sendMessage(p)
                    } label: {
                        HStack(spacing: AppSpacing.s4) {
                            Text(p)
                                .font(AppType.caption)
                                .foregroundColor(AppColors.onSurface)
                            Image(systemName: "arrow.turn.down.left")
                                .font(.system(size: 10, weight: .medium))
                                .foregroundColor(AppColors.primary)
                        }
                        .padding(.horizontal, AppSpacing.s12)
                        .frame(height: 30)
                        .background(AppColors.surface)
                        .clipShape(RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous))
                        .overlay(
                            RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous)
                                .stroke(AppColors.outlineStrong, lineWidth: 1)
                        )
                    }
                    .disabled(engine.isRunning)
                }
            }
        }
    }

    @ViewBuilder
    private func messageRow(_ msg: ChatMessageItem, index: Int) -> some View {
        if msg.isUser {
            HStack {
                Spacer(minLength: 44)
                VStack(alignment: .trailing, spacing: AppSpacing.s8) {
                    if !msg.attachedImages.isEmpty {
                        HStack(spacing: AppSpacing.s8) {
                            ForEach(Array(msg.attachedImages.enumerated()), id: \.offset) { _, img in
                                Image(uiImage: img)
                                    .resizable()
                                    .scaledToFill()
                                    .frame(width: msg.attachedImages.count > 1 ? 96 : 156, height: msg.attachedImages.count > 1 ? 96 : 116)
                                    .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
                                    .overlay(
                                        RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous)
                                            .stroke(AppColors.outline, lineWidth: 1)
                                    )
                            }
                        }
                    }
                    if activeTavernCard != nil {
                        AppMarkdownView(text: msg.text, roleplayStyling: true)
                    } else {
                        Text(msg.text)
                            .font(AppType.body)
                            .foregroundColor(AppColors.onSurface)
                            .lineSpacing(3)
                            .textSelection(.enabled)
                    }

                    if !engine.isRunning {
                        Button {
                            editingTarget = EditingMessageTarget(id: msg.id, text: msg.text)
                        } label: {
                            Text("编辑")
                                .font(Font.system(size: 11, weight: .medium))
                                .foregroundColor(AppColors.onSurfaceVariant)
                        }
                    }
                }
                .padding(.horizontal, AppSpacing.s16)
                .padding(.vertical, AppSpacing.s12)
                .background(AppColors.surfaceHigh)
                .clipShape(AppChatBubbleShape(isUser: true))
                .overlay(
                    AppChatBubbleShape(isUser: true)
                        .stroke(AppColors.outline, lineWidth: 1)
                )
            }
        } else {
            let parsed = splitThinkAndAnswer(msg.text)
            VStack(alignment: .leading, spacing: AppSpacing.s8) {
                HStack(spacing: AppSpacing.s8) {
                    if let card = activeTavernCard {
                        Text(card.monogram)
                            .font(Font.system(size: 10, weight: .semibold))
                            .foregroundColor(AppColors.primary)
                            .frame(width: 22, height: 22)
                            .background(AppColors.primaryContainer)
                            .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
                    } else {
                        AppBrandLogo(size: 20)
                    }
                    Text(msg.modelName)
                        .font(AppType.caption)
                        .foregroundColor(AppColors.onSurfaceVariant)
                        .lineLimit(1)

                    if !msg.matchedLoreTitles.isEmpty {
                        Button {
                            inspectLoreTitles = msg.matchedLoreTitles
                        } label: {
                            MSBadge(text: "世界书 \(msg.matchedLoreTitles.count) 条", tone: .accent, icon: "book.pages")
                        }
                        .buttonStyle(.plain)
                    }
                    Spacer()
                }

                VStack(alignment: .leading, spacing: AppSpacing.s12) {
                    if !msg.ragHits.isEmpty {
                        MSRAGCitationDisclosure(hits: msg.ragHits, elapsedMs: msg.ragMs)
                    }

                    if !parsed.thought.isEmpty {
                        AppThinkDisclosure(
                            thought: parsed.thought,
                            isStreaming: msg.isStreaming && parsed.answer.isEmpty,
                            durationSec: msg.thinkDurationSec
                        )
                    }

                    if !msg.skillCardKind.isEmpty && !msg.isStreaming {
                        AppStructuredSkillCard(
                            kind: msg.skillCardKind,
                            rawJSON: parsed.answer,
                            jumpAheadTokens: msg.jumpAheadTokens,
                            forwardSteps: msg.forwardSteps
                        )
                    } else if msg.isStreaming && parsed.answer.isEmpty && parsed.thought.isEmpty {
                        HStack(spacing: AppSpacing.s8) {
                            ProgressView()
                                .controlSize(.small)
                                .tint(AppColors.primary)
                            Text("正在思考与组织回复...")
                                .font(AppType.label)
                                .foregroundColor(AppColors.onSurfaceVariant)
                        }
                    } else if !parsed.answer.isEmpty {
                        if msg.isStreaming {
                            Text(parsed.answer + " ▍")
                                .font(AppType.body)
                                .foregroundColor(AppColors.onSurface)
                                .lineSpacing(4)
                                .frame(maxWidth: .infinity, alignment: .leading)
                        } else {
                            AppMarkdownView(text: parsed.answer, roleplayStyling: activeTavernCard != nil)
                        }
                    }
                }
                .padding(AppSpacing.s16)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(AppColors.surface)
                .clipShape(AppChatBubbleShape(isUser: false))
                .overlay(
                    AppChatBubbleShape(isUser: false)
                        .stroke(AppColors.outline, lineWidth: 1)
                )

                if msg.isStreaming {
                    TimelineView(.periodic(from: msg.streamStartedAt, by: 0.2)) { timeline in
                        let elapsed = max(0.0, timeline.date.timeIntervalSince(msg.streamStartedAt))
                        let ctxStr = engine.maxContextTokens > 0
                            ? " · 上下文 \(EngineManager.formatContextUsage(used: engine.currentContextTokens, maxTokens: engine.maxContextTokens))"
                            : ""
                        Text(String(format: "正在端侧流式生成 · %.1fs%@", elapsed, ctxStr))
                            .font(Font.system(size: 12, weight: .regular).monospacedDigit())
                            .foregroundColor(AppColors.onSurfaceVariant)
                            .padding(.leading, AppSpacing.s4)
                    }
                } else {
                    assistantActionAndTelemetryBar(msg, index: index, cleanAnswer: parsed.answer)
                }
            }
            .padding(.trailing, AppSpacing.s12)
        }
    }

    @ViewBuilder
    private func assistantActionAndTelemetryBar(_ msg: ChatMessageItem, index: Int, cleanAnswer: String) -> some View {
        let monoFont = Font.system(size: 12, weight: .regular).monospacedDigit()
        let isLastAssistant = (index == messages.count - 1)
        let isSpeakingThis = (voice.isSpeaking && voice.speakingMessageID == msg.id)

        VStack(alignment: .leading, spacing: AppSpacing.s4) {
            // Action bar: Variant Swipe (< 1/N >) + Regenerate/Reroll + Speak + Edit + Copy
            HStack(spacing: AppSpacing.s12) {
                if msg.variants.count > 1 {
                    HStack(spacing: AppSpacing.s4) {
                        Button {
                            switchVariant(at: index, delta: -1)
                        } label: {
                            Image(systemName: "chevron.left")
                                .font(.system(size: 11, weight: .semibold))
                        }
                        .disabled(msg.activeVariantIndex <= 0 || engine.isRunning)

                        Text("\(index == 0 && activeTavernCard != nil ? "开场 " : "")\(msg.activeVariantIndex + 1)/\(msg.variants.count)")
                            .font(Font.system(size: 11, weight: .medium).monospacedDigit())

                        Button {
                            switchVariant(at: index, delta: 1)
                        } label: {
                            Image(systemName: "chevron.right")
                                .font(.system(size: 11, weight: .semibold))
                        }
                        .disabled(msg.activeVariantIndex + 1 >= msg.variants.count || engine.isRunning)
                    }
                    .foregroundColor(AppColors.primary)
                    .padding(.horizontal, AppSpacing.s8)
                    .frame(height: 24)
                    .background(AppColors.primaryContainer)
                    .clipShape(RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous))
                }

                if isLastAssistant && index > 0 && msg.skillCardKind.isEmpty {
                    Button {
                        rerollAssistantMessage(at: index)
                    } label: {
                        HStack(spacing: 3) {
                            Image(systemName: "arrow.clockwise")
                                .font(.system(size: 11, weight: .medium))
                            Text(activeTavernCard != nil ? "重Roll" : "重新生成")
                                .font(AppType.caption)
                        }
                        .foregroundColor(AppColors.primary)
                    }
                    .disabled(engine.isRunning)
                }

                if !cleanAnswer.isEmpty && msg.skillCardKind.isEmpty {
                    Button {
                        voice.toggleSpeakMessage(
                            id: msg.id,
                            text: cleanAnswer,
                            stripRoleplayActions: activeTavernCard != nil
                        )
                    } label: {
                        HStack(spacing: 3) {
                            Image(systemName: isSpeakingThis ? "stop.circle.fill" : "speaker.wave.2")
                                .font(.system(size: 11, weight: .medium))
                            Text(isSpeakingThis ? "停止" : "朗读")
                                .font(AppType.caption)
                        }
                        .foregroundColor(isSpeakingThis ? AppColors.warning : AppColors.primary)
                    }
                }

                if !cleanAnswer.isEmpty {
                    Button {
                        editingTarget = EditingMessageTarget(id: msg.id, text: msg.text)
                    } label: {
                        Text("编辑")
                            .font(AppType.caption)
                            .foregroundColor(AppColors.onSurfaceVariant)
                    }
                    .disabled(engine.isRunning)

                    Button {
                        UIPasteboard.general.string = cleanAnswer
                        copiedMessageID = msg.id
                        DispatchQueue.main.asyncAfter(deadline: .now() + 1.4) {
                            if copiedMessageID == msg.id { copiedMessageID = nil }
                        }
                    } label: {
                        Text(copiedMessageID == msg.id ? "已复制" : "复制")
                            .font(AppType.caption)
                            .foregroundColor(copiedMessageID == msg.id ? AppColors.success : AppColors.onSurfaceVariant)
                    }
                }
            }

            // Compact 1-line speed summary by default; full 3-line X-Ray telemetry when toggled ON!
            if msg.generatedTokens > 0 {
                if !showXRayTelemetry {
                    let compact = String(
                        format: "%.1f tok/s · 首字 %.0fms · 脏内存 %@",
                        msg.tokPerSec,
                        msg.ttftMs,
                        EngineManager.formatMemoryFootprint(msg.peakMemoryMB > 0 ? msg.peakMemoryMB : engine.dirtyRamMB)
                    )
                    Text(compact)
                        .font(Font.system(size: 11, weight: .regular).monospacedDigit())
                        .foregroundColor(AppColors.onSurfaceVariant)
                } else {
                    let preStr = msg.prefillTokPerSec > 0 ? String(format: "Prefill %.1f tok/s · ", msg.prefillTokPerSec) : ""
                    let totStr = msg.totalElapsedSec > 0 ? String(format: " · 耗时 %.1fs", msg.totalElapsedSec) : ""
                    Text(preStr + String(format: "Decode %.1f tok/s · 首字 %.0fms", msg.tokPerSec, msg.ttftMs) + totStr)
                        .font(monoFont)
                        .foregroundColor(AppColors.onSurfaceVariant)

                    let be = msg.backendSummary.isEmpty ? engine.activeExecutionSummary : msg.backendSummary
                    let steps = msg.forwardSteps > 0 ? msg.forwardSteps : msg.generatedTokens
                    let jumpPart = msg.jumpAheadTokens > 0 ? " · 跳步 +\(msg.jumpAheadTokens) tok" : ""
                    let specPart = (msg.specAccepted > 0 && msg.specDrafted > 0) ? " · 投机 \(msg.specAccepted)/\(msg.specDrafted)" : ""
                    let visPart = msg.visionEncodeMs > 0.5 ? String(format: " · 视觉 %.0fms", msg.visionEncodeMs) : ""
                    Text("\(be) · 前向 \(steps) 步\(jumpPart)\(specPart)\(visPart) · 0 堆分配")
                        .font(monoFont)
                        .foregroundColor(AppColors.onSurfaceVariant)

                    let memMB = msg.peakMemoryMB > 0 ? msg.peakMemoryMB : engine.dirtyRamMB
                    let usedCtx = msg.contextUsedTokens > 0 ? msg.contextUsedTokens : engine.currentContextTokens
                    let maxCtx = msg.contextMaxTokens > 0 ? msg.contextMaxTokens : engine.maxContextTokens
                    Text("脏内存 \(EngineManager.formatMemoryFootprint(memMB)) · 上下文 \(EngineManager.formatContextUsage(used: usedCtx, maxTokens: maxCtx))")
                        .font(monoFont)
                        .foregroundColor(AppColors.onSurfaceVariant)
                }
            }
        }
        .padding(.leading, AppSpacing.s4)
    }

    private var composerDock: some View {
        let canSend = engine.selectedModel != nil &&
            (!draftText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || !pendingImages.isEmpty)
        let tempLevel: Int = engine.temperature < 0.25 ? 1 : (engine.temperature < 0.75 ? 2 : 3)

        return VStack(alignment: .leading, spacing: 6) {
            if !voice.voiceStatusHint.isEmpty {
                HStack(spacing: 8) {
                    Image(systemName: "waveform")
                        .font(.system(size: 12, weight: .semibold))
                        .foregroundColor(AppColors.primary)
                    Text(voice.voiceStatusHint)
                        .font(AppType.caption)
                        .foregroundColor(AppColors.onSurface)
                    Spacer()
                    MSButton(title: "完成", variant: .secondary, size: .xs) { voice.stopRecording() }
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 6)
                .background(AppColors.primaryContainer)
                .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous)
                        .stroke(AppColors.primaryBorder, lineWidth: 1)
                )
            }

            // Moltskin Side-Agent Multi-Layer Composer (Context Chips Top + Input Middle + Controls Bottom)
            VStack(alignment: .leading, spacing: 0) {
                // Top context chips row (like Moltskin `[#1 TikTok ×]` + active offline RAG + persona)
                if !pendingImages.isEmpty || activeTavernCard != nil || skillMode != .freeChat || (kb.isEnabledInChat && !kb.documents.isEmpty) {
                    ScrollView(.horizontal, showsIndicators: false) {
                        HStack(spacing: 6) {
                            if let card = activeTavernCard {
                                MSContextChip(icon: "person.fill", label: card.name, tone: .accent)
                            }
                            if kb.isEnabledInChat && !kb.documents.isEmpty {
                                MSContextChip(icon: "books.vertical", label: "离线 RAG · \(kb.documents.count) 篇", tone: .ok) {
                                    kb.isEnabledInChat = false
                                }
                            }
                            if skillMode != .freeChat && activeTavernCard == nil {
                                MSContextChip(icon: "bolt.fill", label: skillMode.rawValue, tone: .accent) {
                                    skillMode = .freeChat
                                }
                            }
                            ForEach(Array(pendingImages.enumerated()), id: \.offset) { idx, _ in
                                MSContextChip(icon: "photo", label: "图片 #\(idx + 1)", tone: .neutral) {
                                    pendingImages.remove(at: idx)
                                }
                            }
                        }
                        .padding(.horizontal, 10)
                        .padding(.top, 8)
                    }
                }

                TextField(
                    activeTavernCard != nil ? "输入台词或用 *星号描写动作*..." : skillMode.placeholder,
                    text: $draftText,
                    axis: .vertical
                )
                .font(AppType.body)
                .foregroundColor(AppColors.onSurface)
                .lineLimit(1...4)
                .focused($composerFocused)
                .padding(.horizontal, 12)
                .padding(.vertical, 10)

                MSDivider()

                // Bottom compact control bar (Photos + Mode Segmented Switch + 3-Bar Temp Depth + Mic + Send)
                HStack(spacing: 6) {
                    PhotosPicker(
                        selection: $selectedPhotoItems,
                        maxSelectionCount: 3,
                        matching: .images
                    ) {
                        Image(systemName: "photo")
                            .font(.system(size: 13, weight: .medium))
                            .foregroundColor(!pendingImages.isEmpty ? AppColors.primary : AppColors.onSurfaceVariant)
                            .frame(width: 28, height: 28)
                            .background(AppColors.surfaceSubtle)
                            .clipShape(RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous))
                    }

                    if activeTavernCard == nil {
                        MSSegmentedControl(
                            items: [
                                ("自由", ChatSkillMode.freeChat),
                                ("指令", ChatSkillMode.quickCommand),
                                ("票据", ChatSkillMode.receiptCard)
                            ],
                            selection: $skillMode,
                            compact: true
                        )

                        Button {
                            engine.skipThinking.toggle()
                        } label: {
                            Image(systemName: "brain")
                                .font(.system(size: 12.5, weight: .semibold))
                                .foregroundColor(!engine.skipThinking ? AppColors.onPrimary : AppColors.onSurfaceVariant)
                                .frame(width: 28, height: 28)
                                .background(!engine.skipThinking ? AppColors.primary : AppColors.surfaceSubtle)
                                .clipShape(RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous))
                                .overlay(
                                    RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous)
                                        .stroke(!engine.skipThinking ? AppColors.primary : AppColors.outlineSoft, lineWidth: 1)
                                )
                        }
                        .buttonStyle(.plain)
                        .accessibilityLabel(engine.skipThinking ? "开启深度思考" : "关闭深度思考")
                    } else {
                        MSButton(
                            title: engine.skipThinking ? "直出" : "思考",
                            icon: "brain",
                            variant: !engine.skipThinking ? .primary : .secondary,
                            size: .xs
                        ) {
                            engine.skipThinking.toggle()
                        }
                    }

                    Button {
                        showParamsSheet = true
                    } label: {
                        HStack(spacing: 4) {
                            MSDepthBarsIcon(level: tempLevel)
                            Text(String(format: "%.1f", engine.temperature))
                                .font(AppType.micro)
                                .foregroundColor(AppColors.muted)
                        }
                        .padding(.horizontal, 7)
                        .frame(height: 26)
                        .background(AppColors.surfaceSubtle)
                        .clipShape(RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous))
                        .overlay(
                            RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous)
                                .stroke(AppColors.outlineSoft, lineWidth: 1)
                        )
                    }
                    .buttonStyle(.plain)

                    Spacer(minLength: 4)

                    Button {
                        voice.toggleRecording { transcript in
                            draftText = transcript
                        }
                    } label: {
                        Image(systemName: voice.isRecording ? "waveform" : "mic")
                            .font(.system(size: 13, weight: .medium))
                            .foregroundColor(voice.isRecording ? AppColors.primary : AppColors.onSurfaceVariant)
                            .frame(width: 28, height: 28)
                    }
                    .buttonStyle(.plain)
                    .disabled(engine.isRunning)

                    if engine.isRunning {
                        Button {
                            engine.cancelActive()
                            voice.stopSpeaking()
                        } label: {
                            Image(systemName: "stop.fill")
                                .font(.system(size: 11, weight: .bold))
                                .foregroundColor(AppColors.onPrimary)
                                .frame(width: 30, height: 30)
                                .background(AppColors.error)
                                .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
                        }
                        .buttonStyle(.plain)
                    } else {
                        Button {
                            if voice.isRecording { voice.stopRecording() }
                            sendMessage(draftText)
                        } label: {
                            Image(systemName: "arrow.up")
                                .font(.system(size: 13, weight: .bold))
                                .foregroundColor(canSend ? AppColors.onPrimary : AppColors.muted)
                                .frame(width: 30, height: 30)
                                .background(canSend ? AppColors.primary : AppColors.surfaceHigh)
                                .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
                        }
                        .buttonStyle(.plain)
                        .disabled(!canSend)
                    }
                }
                .padding(.horizontal, 8)
                .padding(.vertical, 6)
                .background(AppColors.surfaceSubtle.opacity(0.65))
            }
            .background(AppColors.surface)
            .clipShape(RoundedRectangle(cornerRadius: AppRadius.card, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: AppRadius.card, style: .continuous)
                    .stroke(composerFocused ? AppColors.primary : AppColors.outline, lineWidth: 1)
            )
            .shadow(color: AppColors.shadowColor.opacity(0.05), radius: 6, x: 0, y: 2)
        }
        .padding(.horizontal, AppSpacing.s16)
        .padding(.top, 6)
        .padding(.bottom, 10)
        .background(AppColors.bg)
    }

    // MARK: - Persistence & Variant / Edit / Reroll Operations

    private func loadActiveSessionIntoUI() {
        let sess = store.activeSession
        if let cid = sess.tavernCardID {
            tavern.selectCard(cid)
        } else {
            tavern.selectCard(nil)
        }
        compactedSummary = sess.compactedSummary ?? ""
        compactedMessageCount = sess.compactedMessageCount ?? 0
        messages = sess.messages.map { pm in
            let vars = pm.variants.isEmpty ? [pm.text] : pm.variants
            let vIdx = min(max(0, pm.activeVariantIndex), max(0, vars.count - 1))
            return ChatMessageItem(
                id: pm.id,
                isUser: pm.isUser,
                text: vars[vIdx],
                modelName: pm.modelName,
                attachedImages: [],
                tokPerSec: pm.tokPerSec,
                prefillTokPerSec: pm.prefillTokPerSec,
                totalElapsedSec: pm.totalElapsedSec,
                backendSummary: pm.backendSummary,
                forwardSteps: pm.forwardSteps,
                specDrafted: pm.specDrafted,
                specAccepted: pm.specAccepted,
                visionEncodeMs: pm.visionEncodeMs,
                peakMemoryMB: pm.peakMemoryMB,
                contextUsedTokens: pm.contextUsedTokens,
                contextMaxTokens: pm.contextMaxTokens,
                generatedTokens: pm.generatedTokens,
                ttftMs: pm.ttftMs,
                thinkDurationSec: pm.thinkDurationSec,
                jumpAheadTokens: pm.jumpAheadTokens,
                skillCardKind: pm.skillCardKind,
                variants: vars,
                activeVariantIndex: vIdx,
                matchedLoreTitles: pm.matchedLoreTitles,
                isStreaming: false,
                wasCancelled: pm.wasCancelled
            )
        }
    }

    private func persistCurrentMessages(for sessionID: UUID, modelName: String) {
        let persisted = messages.map { m in
            PersistedChatMessage(
                id: m.id,
                isUser: m.isUser,
                text: m.text,
                modelName: m.modelName,
                tokPerSec: m.tokPerSec,
                generatedTokens: m.generatedTokens,
                ttftMs: m.ttftMs,
                wasCancelled: m.wasCancelled,
                prefillTokPerSec: m.prefillTokPerSec,
                totalElapsedSec: m.totalElapsedSec,
                backendSummary: m.backendSummary,
                forwardSteps: m.forwardSteps,
                specDrafted: m.specDrafted,
                specAccepted: m.specAccepted,
                visionEncodeMs: m.visionEncodeMs,
                peakMemoryMB: m.peakMemoryMB,
                contextUsedTokens: m.contextUsedTokens,
                contextMaxTokens: m.contextMaxTokens,
                variants: m.variants.isEmpty ? [m.text] : m.variants,
                activeVariantIndex: m.activeVariantIndex,
                thinkDurationSec: m.thinkDurationSec,
                jumpAheadTokens: m.jumpAheadTokens,
                skillCardKind: m.skillCardKind,
                matchedLoreTitles: m.matchedLoreTitles
            )
        }
        store.updateSession(
            id: sessionID,
            messages: persisted,
            modelName: modelName,
            compactedSummary: compactedSummary,
            compactedMessageCount: compactedMessageCount
        )
    }

    private func switchVariant(at index: Int, delta: Int) {
        guard index >= 0 && index < messages.count else { return }
        let count = messages[index].variants.count
        let next = messages[index].activeVariantIndex + delta
        guard next >= 0 && next < count else { return }
        messages[index].activeVariantIndex = next
        messages[index].text = messages[index].variants[next]
        engine.resetSession(ownerChatSessionID: store.activeSessionID)
        persistCurrentMessages(for: store.activeSessionID, modelName: engine.selectedModel?.displayName ?? "")
    }

    private func applyEditedMessage(id: UUID, newText: String) {
        let trimmed = newText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, let idx = messages.firstIndex(where: { $0.id == id }) else { return }
        messages[idx].text = trimmed
        if !messages[idx].variants.isEmpty && messages[idx].activeVariantIndex < messages[idx].variants.count {
            messages[idx].variants[messages[idx].activeVariantIndex] = trimmed
        } else {
            messages[idx].variants = [trimmed]
            messages[idx].activeVariantIndex = 0
        }
        engine.resetSession(ownerChatSessionID: store.activeSessionID)
        persistCurrentMessages(for: store.activeSessionID, modelName: engine.selectedModel?.displayName ?? "")
    }

    private func startNewChat() {
        voice.stopSpeaking()
        tavern.selectCard(nil)
        let fresh = store.createNewSession(modelName: engine.selectedModel?.displayName ?? "")
        messages.removeAll()
        pendingImages.removeAll()
        compactedSummary = ""
        compactedMessageCount = 0
        engine.resetSession(ownerChatSessionID: fresh.id)
    }

    private func compactChatContext() {
        guard !engine.isRunning, engine.currentContextTokens > 48 else { return }
        let targetSessionID = store.activeSessionID
        let msgSnapshotCount = messages.count
        let modelName = engine.selectedModel?.displayName ?? ""
        Task {
            let res = await engine.compactActiveSession(maxSummaryTokens: 128, ownerChatSessionID: targetSessionID)
            if res.ok && !res.summary.isEmpty && store.activeSessionID == targetSessionID {
                compactedSummary = res.summary
                compactedMessageCount = msgSnapshotCount
                persistCurrentMessages(for: targetSessionID, modelName: modelName)
                engine.saveKVSnapshot(to: store.snapshotURL(for: targetSessionID))
            }
        }
    }

    private func rerollAssistantMessage(at index: Int) {
        guard index > 0 && index == messages.count - 1, !engine.isRunning, let model = engine.selectedModel else { return }
        let existingVariants = messages[index].variants.isEmpty ? [messages[index].text] : messages[index].variants
        let assistantID = messages[index].id
        let sendStartedAt = Date()
        messages[index].text = ""
        messages[index].streamStartedAt = sendStartedAt
        messages[index].thinkDurationSec = 0
        messages[index].isStreaming = true
        voice.resetStreamingSpeech(for: assistantID)

        let priorSlice = Array(messages[..<index])
        let lastUserText = priorSlice.last(where: { $0.isUser })?.text ?? "继续"
        let rerollTemp = max(0.65, engine.temperature)
        runAssistantTurn(
            assistantID: assistantID,
            priorMessages: priorSlice,
            userText: lastUserText,
            attachedImages: [],
            model: model,
            existingVariants: existingVariants,
            tempOverride: rerollTemp,
            forceNoPrefixReuse: true,
            sendStartedAt: sendStartedAt
        )
    }

    private func sendMessage(_ raw: String) {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty || !pendingImages.isEmpty else { return }
        guard let model = engine.selectedModel, !engine.isRunning else { return }

        let userText: String = {
            if !trimmed.isEmpty { return trimmed }
            if pendingImages.count > 1 { return "请详细对比这 \(pendingImages.count) 张图片的异同与关键信息。" }
            return skillMode == .receiptCard ? "提取这张单据的商户、类别、总金额与摘要。" : "请详细描述这张图片的内容。"
        }()
        let imgs = pendingImages
        let priorMessages = messages
        draftText = ""
        pendingImages = []
        composerFocused = false

        let userMsg = ChatMessageItem(
            id: UUID(),
            isUser: true,
            text: userText,
            modelName: activeTavernCard != nil ? tavern.persona.name : "You",
            attachedImages: imgs
        )
        let assistantID = UUID()
        let speakerTitle = activeTavernCard?.name ?? engine.formattedSpeakerTitle(for: model)
        let sendStartedAt = Date()
        let placeholder = ChatMessageItem(
            id: assistantID,
            isUser: false,
            text: "",
            modelName: speakerTitle,
            attachedImages: [],
            streamStartedAt: sendStartedAt,
            isStreaming: true
        )
        messages.append(userMsg)
        messages.append(placeholder)
        voice.resetStreamingSpeech(for: assistantID)

        runAssistantTurn(
            assistantID: assistantID,
            priorMessages: priorMessages + [userMsg],
            userText: userText,
            attachedImages: imgs,
            model: model,
            existingVariants: [],
            tempOverride: nil,
            forceNoPrefixReuse: false,
            sendStartedAt: sendStartedAt
        )
    }

    private func runAssistantTurn(
        assistantID: UUID,
        priorMessages: [ChatMessageItem],
        userText: String,
        attachedImages: [UIImage],
        model: LocalModelEntry,
        existingVariants: [String],
        tempOverride: Float?,
        forceNoPrefixReuse: Bool,
        sendStartedAt: Date
    ) {
        let targetSessionID = store.activeSessionID
        let activeMode = activeTavernCard != nil ? ChatSkillMode.freeChat : skillMode
        let rpCard = activeTavernCard

        if activeMode == .deepThink {
            engine.skipThinking = false
        }
        // Grant dedicated thinking headroom so <think>...</think> never starves the visible reply.
        let tokenLimit: UInt32 = engine.skipThinking ? maxReplyTokens : max(maxReplyTokens + 512, 1024)

        Task {
            // Mode A: Doubao-style Offline One-Sentence Function Calling Card
            if activeMode == .quickCommand && attachedImages.isEmpty {
                let toolRes = await engine.routeOfflineToolCall(
                    query: userText,
                    toolsJSON: DoubaoSkillSchemas.offlineToolsJSON
                )
                finalizeAssistantTurn(
                    assistantID: assistantID,
                    targetSessionID: targetSessionID,
                    model: model,
                    finalText: toolRes.json.isEmpty ? "{\"error\":\"未匹配到离线工具\"}" : toolRes.json,
                    telemetry: toolRes.telemetry,
                    existingVariants: existingVariants,
                    skillKind: "tool",
                    matchedLore: [],
                    sendStartedAt: sendStartedAt
                )
                return
            }

            // Mode B: Doubao-style In-Chat Jump-Ahead Receipt JSON Card
            if activeMode == .receiptCard {
                let prompt = "Extract receipt JSON from: \(userText)"
                let res = await engine.runInference(
                    image: attachedImages.first,
                    images: attachedImages,
                    prompt: prompt,
                    chatMessages: nil,
                    jsonSchema: DoubaoSkillSchemas.receiptSchema,
                    maxTokens: 160,
                    streamToUI: true,
                    continueConversation: false,
                    allowPrefixReuse: false,
                    temperatureOverride: 0.0,
                    ownerChatSessionID: targetSessionID
                )
                finalizeAssistantTurn(
                    assistantID: assistantID,
                    targetSessionID: targetSessionID,
                    model: model,
                    finalText: res.text,
                    telemetry: res.telemetry,
                    existingVariants: existingVariants,
                    skillKind: "receipt",
                    matchedLore: [],
                    sendStartedAt: sendStartedAt
                )
                return
            }

            // Mode C: Regular / DeepThink / Multi-Image / SillyTavern Roleplay Chat
            let kvMatchesChat = (engine.kvOwnedByChatSessionID == targetSessionID)
            let preCount = max(0, priorMessages.count - 1)
            let nearCtxLimit = kvMatchesChat && engine.maxContextTokens > 0 && engine.currentContextTokens + 192 >= engine.maxContextTokens
            if nearCtxLimit && attachedImages.isEmpty && engine.currentContextTokens > 48 {
                let cRes = await engine.compactActiveSession(maxSummaryTokens: 128, ownerChatSessionID: targetSessionID)
                if cRes.ok && !cRes.summary.isEmpty {
                    compactedSummary = cRes.summary
                    compactedMessageCount = preCount
                }
            }

            var matchedLoreTitles: [String] = []
            var ragHits: [KBSearchHit] = []
            var ragMs: Double = 0
            var resolvedSystemPrompt: String
            if let card = rpCard {
                let recentTexts = priorMessages.suffix(4).map { $0.text }
                let lore = tavern.evaluateLorebook(for: card, recentMessages: recentTexts)
                matchedLoreTitles = lore.matchedTitles
                resolvedSystemPrompt = tavern.buildRoleplaySystemPrompt(for: card, matchedLoreBlock: lore.block)
            } else {
                resolvedSystemPrompt = engine.systemPrompt.trimmingCharacters(in: .whitespacesAndNewlines)
                if kb.isEnabledInChat && !kb.chunks.isEmpty && attachedImages.isEmpty {
                    let r = await kb.retrieve(query: userText, using: engine, topK: 3)
                    ragHits = r.hits
                    ragMs = r.elapsedMs
                    if !ragHits.isEmpty {
                        let ragCtx = KnowledgeBaseStore.formatContextBlock(hits: ragHits)
                        resolvedSystemPrompt = resolvedSystemPrompt.isEmpty
                            ? ragCtx
                            : (resolvedSystemPrompt + "\n\n" + ragCtx)
                        if let mIdx = messages.firstIndex(where: { $0.id == assistantID }) {
                            messages[mIdx].ragHits = ragHits
                            messages[mIdx].ragMs = ragMs
                        }
                    }
                }
            }

            let stillNearLimit = engine.maxContextTokens > 0 && engine.currentContextTokens + 192 >= engine.maxContextTokens
            let reusePrefix = !forceNoPrefixReuse && kvMatchesChat && preCount > 0 && attachedImages.isEmpty &&
                engine.currentContextTokens > 0 && !stillNearLimit && matchedLoreTitles.isEmpty && ragHits.isEmpty

            var turnHistory: [(role: String, content: String)] = []
            if !resolvedSystemPrompt.isEmpty {
                turnHistory.append((role: "system", content: resolvedSystemPrompt))
            }

            if attachedImages.isEmpty {
                let startIdx: Int
                if !compactedSummary.isEmpty && compactedMessageCount <= preCount {
                    turnHistory.append((role: "user", content: "Memory:"))
                    turnHistory.append((role: "assistant", content: compactedSummary))
                    startIdx = compactedMessageCount
                } else {
                    startIdx = 0
                }
                if startIdx < preCount {
                    for m in priorMessages[startIdx..<preCount] where !m.isStreaming {
                        if m.isUser {
                            turnHistory.append((role: "user", content: m.text))
                        } else {
                            let cleanAns = splitThinkAndAnswer(m.text).answer
                            if !cleanAns.isEmpty && cleanAns != "(No output)" {
                                turnHistory.append((role: "assistant", content: cleanAns))
                            }
                        }
                    }
                }
            }

            var finalUserTurn = userText
            if let card = rpCard {
                let dirNote = tavern.formattedAuthorNote(for: card)
                if !dirNote.isEmpty {
                    finalUserTurn += "\n[剧情与演绎指引：\(dirNote)]"
                }
            }
            turnHistory.append((role: "user", content: finalUserTurn))

            let res = await engine.runInference(
                image: attachedImages.first,
                images: attachedImages,
                prompt: finalUserTurn,
                chatMessages: turnHistory,
                jsonSchema: nil,
                maxTokens: tokenLimit,
                streamToUI: true,
                continueConversation: false,
                allowPrefixReuse: reusePrefix,
                temperatureOverride: tempOverride,
                repeatPenaltyOverride: rpCard != nil ? max(1.18, engine.repeatPenalty) : nil,
                ownerChatSessionID: targetSessionID
            )
            finalizeAssistantTurn(
                assistantID: assistantID,
                targetSessionID: targetSessionID,
                model: model,
                finalText: res.text,
                telemetry: res.telemetry,
                existingVariants: existingVariants,
                skillKind: "",
                matchedLore: matchedLoreTitles,
                sendStartedAt: sendStartedAt
            )
        }
    }

    private func finalizeAssistantTurn(
        assistantID: UUID,
        targetSessionID: UUID,
        model: LocalModelEntry,
        finalText: String,
        telemetry tel: RunTelemetry,
        existingVariants: [String],
        skillKind: String,
        matchedLore: [String],
        sendStartedAt: Date
    ) {
        guard store.activeSessionID == targetSessionID,
              let idx = messages.firstIndex(where: { $0.id == assistantID }) else { return }
        let cleanFinal = finalText.trimmingCharacters(in: .whitespacesAndNewlines)
        let resolvedText = cleanFinal.isEmpty ? (engine.streamedText.isEmpty ? "(No output)" : engine.streamedText) : cleanFinal
        let prefillTps = (tel.prefillMs > 0 && tel.promptTokens > 0)
            ? (Double(tel.promptTokens) / (tel.prefillMs / 1000.0))
            : 0.0
        let measuredSec = (tel.visionPreprocessMs + tel.visionEncodeMs + tel.prefillMs + tel.decodeMs) / 1000.0
        let wallSec = max(0.05, Date().timeIntervalSince(sendStartedAt))

        var updatedVariants = existingVariants
        updatedVariants.append(resolvedText)

        messages[idx].text = resolvedText
        messages[idx].variants = updatedVariants
        messages[idx].activeVariantIndex = updatedVariants.count - 1
        messages[idx].skillCardKind = skillKind
        messages[idx].matchedLoreTitles = matchedLore
        messages[idx].tokPerSec = tel.effectiveTokPerSec
        messages[idx].prefillTokPerSec = prefillTps
        messages[idx].totalElapsedSec = measuredSec > 0.01 ? measuredSec : wallSec
        messages[idx].backendSummary = tel.usedANE ? "CPU + Metal GPU + 16核 ANE" : "CPU + Metal Unified GPU"
        messages[idx].forwardSteps = tel.forwardSteps
        messages[idx].jumpAheadTokens = tel.jumpAheadTokens
        messages[idx].specDrafted = tel.specDrafted
        messages[idx].specAccepted = tel.specAccepted
        messages[idx].visionEncodeMs = tel.visionPreprocessMs + tel.visionEncodeMs
        messages[idx].peakMemoryMB = max(tel.dirtyRamMB, engine.dirtyRamMB)
        messages[idx].contextUsedTokens = tel.contextUsedTokens > 0 ? tel.contextUsedTokens : engine.currentContextTokens
        messages[idx].contextMaxTokens = tel.contextMaxTokens > 0 ? tel.contextMaxTokens : engine.maxContextTokens
        messages[idx].generatedTokens = max(1, tel.generatedTokens)
        messages[idx].ttftMs = tel.ttftMs
        if !MSThinkParser.split(resolvedText).thought.isEmpty && messages[idx].thinkDurationSec == 0 {
            messages[idx].thinkDurationSec = min(wallSec, max(0.2, wallSec * 0.45))
        }
        messages[idx].isStreaming = false
        messages[idx].wasCancelled = engine.statusLine.contains("Cancelled")

        if !messages[idx].wasCancelled && skillKind.isEmpty {
            voice.feedStreamingText(
                resolvedText,
                messageID: assistantID,
                stripRoleplayActions: activeTavernCard != nil,
                isFinal: true
            )
        }
        persistCurrentMessages(for: targetSessionID, modelName: model.displayName)
        if !messages[idx].wasCancelled {
            engine.saveKVSnapshot(to: store.snapshotURL(for: targetSessionID))
        }
    }

    private func splitThinkAndAnswer(_ raw: String) -> (thought: String, answer: String) {
        MSThinkParser.split(raw)
    }
}

private struct EditMessageSheet: View {
    @State var initialText: String
    let onCommit: (String) -> Void
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            VStack(alignment: .leading, spacing: AppSpacing.s12) {
                TextEditor(text: $initialText)
                    .font(AppType.body)
                    .foregroundColor(AppColors.onSurface)
                    .padding(AppSpacing.s8)
                    .background(AppColors.surface)
                    .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
                    .overlay(
                        RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous)
                            .stroke(AppColors.outlineStrong, lineWidth: 1)
                    )
            }
            .padding(AppSpacing.s16)
            .background(AppColors.bg.ignoresSafeArea())
            .navigationTitle("编辑消息内容")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("取消") { dismiss() }
                        .foregroundColor(AppColors.onSurfaceVariant)
                }
                ToolbarItem(placement: .confirmationAction) {
                    Button("保存") {
                        onCommit(initialText)
                        dismiss()
                    }
                    .foregroundColor(AppColors.primary)
                }
            }
        }
        .preferredColorScheme(.light)
    }
}

private struct TavernDirectorNoteSheet: View {
    let card: TavernCharacterCard
    let onSave: (String) -> Void
    @Environment(\.dismiss) private var dismiss
    @State private var noteText: String = ""

    var body: some View {
        NavigationStack {
            VStack(alignment: .leading, spacing: AppSpacing.s12) {
                Text("导演指令 (Author's Note) 会在每轮对话末尾隐式提醒角色，用于把控剧情走向、文风或情绪强度。")
                    .font(AppType.caption)
                    .foregroundColor(AppColors.onSurfaceVariant)
                TextField("例如：接下来让气氛逐渐紧张，透露怀表的秘密...", text: $noteText, axis: .vertical)
                    .font(AppType.body)
                    .lineLimit(3...6)
                    .padding(AppSpacing.s12)
                    .background(AppColors.surface)
                    .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
                    .overlay(
                        RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous)
                            .stroke(AppColors.outlineStrong, lineWidth: 1)
                    )
                Spacer()
            }
            .padding(AppSpacing.s16)
            .background(AppColors.bg.ignoresSafeArea())
            .navigationTitle("\(card.name) · 导演指令")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("取消") { dismiss() }
                }
                ToolbarItem(placement: .confirmationAction) {
                    Button("应用") {
                        onSave(noteText.trimmingCharacters(in: .whitespacesAndNewlines))
                        dismiss()
                    }
                    .foregroundColor(AppColors.primary)
                }
            }
            .onAppear { noteText = card.authorNote }
        }
        .preferredColorScheme(.light)
    }
}

private struct SessionsSheet: View {
    @ObservedObject var store: ChatStore
    let onCreateNew: () -> Void
    let onSelect: (UUID) -> Void
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            List {
                ForEach(store.sessions) { sess in
                    Button {
                        onSelect(sess.id)
                        dismiss()
                    } label: {
                        HStack(spacing: AppSpacing.s12) {
                            VStack(alignment: .leading, spacing: AppSpacing.s4) {
                                HStack(spacing: AppSpacing.s8) {
                                    Text(sess.title)
                                        .font(AppType.body)
                                        .foregroundColor(AppColors.onSurface)
                                        .lineLimit(1)
                                    if sess.tavernCardID != nil {
                                        AppTag(text: "酒馆", fg: AppColors.primary, bg: AppColors.primaryContainer)
                                    }
                                }
                                let snapBytes = (try? FileManager.default.attributesOfItem(atPath: store.snapshotURL(for: sess.id).path)[.size] as? NSNumber)?.doubleValue ?? 0
                                let snapLabel = snapBytes > 0 ? String(format: " · .kvsnap %.1f MB", snapBytes / 1_048_576.0) : ""
                                Text("\(sess.messages.count) 条消息"
                                     + (sess.modelName.isEmpty ? "" : " · \(sess.modelName)")
                                     + snapLabel)
                                    .font(AppType.caption)
                                    .foregroundColor(AppColors.onSurfaceVariant)
                            }
                            Spacer()
                            if sess.id == store.activeSessionID {
                                Image(systemName: "checkmark")
                                    .font(.system(size: 13, weight: .semibold))
                                    .foregroundColor(AppColors.primary)
                            }
                        }
                        .frame(minHeight: 48)
                    }
                    .listRowBackground(AppColors.surface)
                }
                .onDelete { idxs in
                    for i in idxs {
                        if i < store.sessions.count {
                            store.deleteSession(store.sessions[i].id)
                        }
                    }
                }
            }
            .scrollContentBackground(.hidden)
            .background(AppColors.bg)
            .navigationTitle("对话与酒馆存档")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("关闭") { dismiss() }
                        .foregroundColor(AppColors.onSurfaceVariant)
                }
                ToolbarItem(placement: .primaryAction) {
                    Button("新对话") {
                        onCreateNew()
                        dismiss()
                    }
                    .foregroundColor(AppColors.primary)
                }
            }
        }
        .preferredColorScheme(.light)
    }
}

private struct ChatParamsSheet: View {
    @Binding var systemPrompt: String
    @Binding var temperature: Float
    @Binding var minP: Float
    @Binding var topP: Float
    @Binding var repeatPenalty: Float
    @Binding var maxTokens: UInt32
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: AppSpacing.s16) {
                    AppCard {
                        VStack(alignment: .leading, spacing: AppSpacing.s12) {
                            Text("默认助手人设 (System Prompt)")
                                .font(AppType.label)
                                .foregroundColor(AppColors.onSurface)
                            TextField("可选全局系统提示词（酒馆模式下自动使用角色卡设定）...", text: $systemPrompt, axis: .vertical)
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

                    AppCard(padding: AppSpacing.s8) {
                        VStack(spacing: 0) {
                            AppOptionRow(
                                label: "Temperature",
                                options: [("0.0", Float(0.0)), ("0.3", Float(0.3)), ("0.7", Float(0.7)), ("0.9", Float(0.9))],
                                selection: $temperature
                            )
                            AppDivider()
                            AppOptionRow(
                                label: "Min-P",
                                options: [("Off", Float(0.0)), ("0.05", Float(0.05)), ("0.10", Float(0.10))],
                                selection: $minP
                            )
                            AppDivider()
                            AppOptionRow(
                                label: "Top-P",
                                options: [("0.90", Float(0.90)), ("0.95", Float(0.95)), ("1.0", Float(1.0))],
                                selection: $topP
                            )
                            AppDivider()
                            AppOptionRow(
                                label: "Repeat Pen",
                                options: [("1.0", Float(1.0)), ("1.10", Float(1.10)), ("1.15", Float(1.15))],
                                selection: $repeatPenalty
                            )
                            AppDivider()
                            AppOptionRow(
                                label: "Max Tokens",
                                options: [("256", UInt32(256)), ("384", UInt32(384)), ("512", UInt32(512)), ("1024", UInt32(1024))],
                                selection: $maxTokens
                            )
                        }
                        .padding(.horizontal, AppSpacing.s8)
                    }
                }
                .padding(AppSpacing.s16)
            }
            .background(AppColors.bg.ignoresSafeArea())
            .navigationTitle("采样与回复设置")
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

private struct LocalApiSheet: View {
    @ObservedObject var server: LocalApiServer
    @Environment(\.dismiss) private var dismiss
    @State private var copiedCurl = false

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: AppSpacing.s16) {
                    AppCard {
                        VStack(alignment: .leading, spacing: AppSpacing.s12) {
                            HStack {
                                VStack(alignment: .leading, spacing: AppSpacing.s4) {
                                    Text("Local OpenAI API")
                                        .font(AppType.title)
                                        .foregroundColor(AppColors.onSurface)
                                    Text(server.lastStatus)
                                        .font(AppType.caption)
                                        .foregroundColor(AppColors.onSurfaceVariant)
                                }
                                Spacer()
                                AppTag(
                                    text: server.isRunning ? "Online" : "Stopped",
                                    fg: server.isRunning ? AppColors.success : AppColors.onSurfaceVariant,
                                    bg: server.isRunning ? AppColors.successContainer : AppColors.surfaceHigh
                                )
                            }

                            AppDivider()

                            Toggle("Allow LAN Clients (0.0.0.0)", isOn: $server.allowLAN)
                                .font(AppType.body)
                                .foregroundColor(AppColors.onSurface)
                                .tint(AppColors.primary)
                                .disabled(server.isRunning)

                            AppDivider()

                            MSMetricRow(label: "Base URL", value: server.endpointURL)
                            MSMetricRow(label: "Requests Served", value: "\(server.requestCount)", showDivider: false)
                        }
                    }

                    Button(server.isRunning ? "Stop Local API" : "Start Local API") {
                        if server.isRunning { server.stop() } else { server.start() }
                    }
                    .buttonStyle(AppButtonStyle(.filled, fullWidth: true))

                    AppCard {
                        VStack(alignment: .leading, spacing: AppSpacing.s8) {
                            HStack {
                                Text("Quick Test (curl)")
                                    .font(AppType.label)
                                    .foregroundColor(AppColors.onSurface)
                                Spacer()
                                Button(copiedCurl ? "Copied" : "Copy") {
                                    UIPasteboard.general.string = server.curlExample
                                    copiedCurl = true
                                    DispatchQueue.main.asyncAfter(deadline: .now() + 1.4) { copiedCurl = false }
                                }
                                .buttonStyle(AppButtonStyle(.text))
                            }
                            Text(server.curlExample)
                                .font(.system(size: 12, weight: .regular, design: .monospaced))
                                .foregroundColor(AppColors.onSurface)
                                .textSelection(.enabled)
                                .padding(AppSpacing.s12)
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .background(AppColors.bg)
                                .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
                        }
                    }
                }
                .padding(AppSpacing.s16)
            }
            .background(AppColors.bg.ignoresSafeArea())
            .navigationTitle("On-Device API Server")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("Done") { dismiss() }
                        .foregroundColor(AppColors.primary)
                }
            }
        }
        .preferredColorScheme(.light)
    }
}

private struct KnowledgeBaseSheet: View {
    @ObservedObject var kb: KnowledgeBaseStore
    @ObservedObject var engine: EngineManager
    @Environment(\.dismiss) private var dismiss
    @State private var showDocImporter = false
    @State private var showNoteEditor = false
    @State private var noteTitle = ""
    @State private var noteBody = ""
    @State private var errorMsg: String? = nil

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: AppSpacing.s16) {
                    MSQuotaBarCard(items: [
                        MSQuotaItem(
                            label: "离线文档数",
                            value: "\(kb.documents.count)",
                            denominator: "篇",
                            meta: kb.isEnabledInChat ? "对话已挂载" : "未挂载",
                            ratio: min(1.0, Double(kb.documents.count) / 6.0),
                            tone: kb.isEnabledInChat ? .ok : .neutral
                        ),
                        MSQuotaItem(
                            label: "本地向量片段",
                            value: "\(kb.totalChunks)",
                            denominator: "段",
                            meta: kb.embeddingDim > 0 ? "\(kb.embeddingDim)D L2" : "待索引",
                            tone: .accent
                        )
                    ], columns: 2)

                    if let err = errorMsg {
                        MSBadge(text: err, tone: .danger, icon: "exclamationmark.triangle")
                    } else if !kb.statusNote.isEmpty {
                        MSBadge(text: kb.statusNote, tone: .ok, dot: true)
                    }

                    MSPanel(
                        title: "对话中启用离线 RAG 召回",
                        subtitle: "本地向量检索 Top-3 片段并附来源分",
                        icon: "books.vertical",
                        iconTone: kb.isEnabledInChat ? .ok : .neutral,
                        contentPadding: 12
                    ) {
                        Toggle("", isOn: $kb.isEnabledInChat)
                            .labelsHidden()
                            .tint(AppColors.primary)
                            .disabled(kb.documents.isEmpty || kb.isIndexing)
                    } content: {
                        HStack(spacing: 8) {
                            MSButton(
                                title: "导入 PDF / TXT",
                                icon: "doc.badge.plus",
                                variant: .secondary,
                                size: .sm,
                                disabled: kb.isIndexing || engine.selectedModel == nil,
                                fullWidth: true
                            ) {
                                showDocImporter = true
                            }

                            MSButton(
                                title: "新建笔记",
                                icon: "square.and.pencil",
                                variant: .secondary,
                                size: .sm,
                                disabled: kb.isIndexing || engine.selectedModel == nil,
                                fullWidth: true
                            ) {
                                withAnimation(.easeOut(duration: 0.14)) { showNoteEditor.toggle() }
                            }
                        }
                    }

                    if showNoteEditor {
                        MSPanel(title: "添加纯文本知识片段", icon: "note.text", contentPadding: 12) {
                            VStack(alignment: .leading, spacing: 10) {
                                TextField("文档标题（例如：产品规格说明）", text: $noteTitle)
                                    .font(AppType.label)
                                    .padding(10)
                                    .background(AppColors.surfaceSubtle)
                                    .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
                                    .overlay(
                                        RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous)
                                            .stroke(AppColors.outline, lineWidth: 1)
                                    )

                                TextField("粘贴文档正文，将自动分块并调用 prt_session_embed 建立本地向量...", text: $noteBody, axis: .vertical)
                                    .font(AppType.body)
                                    .lineLimit(4...8)
                                    .padding(10)
                                    .background(AppColors.surfaceSubtle)
                                    .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
                                    .overlay(
                                        RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous)
                                            .stroke(AppColors.outline, lineWidth: 1)
                                    )

                                HStack(spacing: 8) {
                                    MSButton(
                                        title: kb.isIndexing ? "正在计算向量..." : "索引并加入资料库",
                                        icon: "sparkles",
                                        variant: .primary,
                                        size: .sm,
                                        isLoading: kb.isIndexing,
                                        disabled: noteTitle.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || noteBody.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
                                        fullWidth: true
                                    ) {
                                        let t = noteTitle.trimmingCharacters(in: .whitespacesAndNewlines)
                                        let b = noteBody.trimmingCharacters(in: .whitespacesAndNewlines)
                                        Task {
                                            errorMsg = await kb.addTextDocument(title: t, text: b, sourceKind: "note", using: engine)
                                            if errorMsg == nil {
                                                noteTitle = ""
                                                noteBody = ""
                                                showNoteEditor = false
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    if kb.needsReindex(for: engine.selectedModel) {
                        MSPanel(contentPadding: 12) {
                            HStack(spacing: 10) {
                                MSFramedIcon(systemImage: "arrow.triangle.2.circlepath", tone: .warn, size: 30)
                                VStack(alignment: .leading, spacing: 2) {
                                    Text("模型已切换，需更新向量维度")
                                        .font(Font.system(size: 13, weight: .semibold))
                                        .foregroundColor(AppColors.onSurface)
                                        .lineLimit(1)
                                    Text("点击重建以匹配当前模型嵌入空间")
                                        .font(AppType.caption)
                                        .foregroundColor(AppColors.muted)
                                        .lineLimit(1)
                                }
                                Spacer(minLength: 6)
                                MSButton(title: "重建向量", icon: "arrow.clockwise", variant: .primary, size: .xs, isLoading: kb.isIndexing) {
                                    Task { errorMsg = await kb.reindexAll(using: engine) }
                                }
                            }
                        }
                    }

                    MSPanel(
                        title: "已索引本地文档",
                        subtitle: "纯本地向量存储 · 0 网络外发",
                        icon: "folder",
                        contentPadding: 0
                    ) {
                        MSButton(
                            title: "加载示例",
                            icon: "bolt.fill",
                            variant: kb.documents.isEmpty ? .primary : .secondary,
                            size: .xs,
                            isLoading: kb.isIndexing,
                            disabled: engine.selectedModel == nil
                        ) {
                            Task { errorMsg = await kb.seedBuiltInSampleCorpus(using: engine) }
                        }
                    } content: {
                        if kb.documents.isEmpty {
                            MSEmptyState(
                                icon: "books.vertical",
                                title: "本地离线资料库为空",
                                message: "点击右上角「加载示例资料」即可立刻调用 prt_session_embed 在端侧实算 2 篇文档的向量，或从「文件」导入自己的 PDF / TXT。"
                            )
                        } else {
                            VStack(spacing: 0) {
                                ForEach(Array(kb.documents.enumerated()), id: \.element.id) { idx, doc in
                                    MSDataRow(
                                        icon: doc.sourceKind == "pdf" ? "doc.richtext" : "doc.text",
                                        iconTone: .accent,
                                        title: doc.title,
                                        subtitle: "\(doc.chunkCount) 段向量 · \(doc.charCount) 字符",
                                        badges: [(doc.sourceKind.uppercased(), .neutral)],
                                        showDivider: idx < kb.documents.count - 1
                                    ) {
                                        MSButton(title: "移除", variant: .ghost, size: .xs, disabled: kb.isIndexing) {
                                            kb.deleteDocument(doc.id)
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                .padding(AppSpacing.s16)
            }
            .background(AppColors.bg.ignoresSafeArea())
            .navigationTitle("离线 RAG 资料库")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("完成") { dismiss() }
                        .foregroundColor(AppColors.onSurface)
                }
            }
            .onAppear {
                if ProcessInfo.processInfo.arguments.contains("--seed-kb") && kb.documents.isEmpty && !kb.isIndexing {
                    Task { errorMsg = await kb.seedBuiltInSampleCorpus(using: engine) }
                }
            }
            .fileImporter(isPresented: $showDocImporter, allowedContentTypes: [.pdf, .plainText, .utf8PlainText, .text]) { res in
                if case let .success(url) = res {
                    let scoped = url.startAccessingSecurityScopedResource()
                    Task {
                        defer { if scoped { url.stopAccessingSecurityScopedResource() } }
                        errorMsg = await kb.importDocument(from: url, using: engine)
                    }
                }
            }
        }
        .preferredColorScheme(.light)
    }
}

private struct LoreMatchInspectSheet: View {
    let card: TavernCharacterCard?
    let matchedTitles: [String]
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 12) {
                    MSPanel(
                        title: "本轮命中的世界书条目",
                        subtitle: "关键词自动注入上下文，离题自动回收",
                        icon: "book.pages",
                        iconTone: .accent,
                        contentPadding: 0
                    ) {
                        VStack(spacing: 0) {
                            ForEach(Array(matchedTitles.enumerated()), id: \.offset) { idx, title in
                                let entry = card?.lorebook.first(where: { $0.title == title })
                                let rawKeys = entry?.keys ?? ""
                                let kwList: [String] = rawKeys
                                    .replacingOccurrences(of: "，", with: ",")
                                    .split(separator: ",")
                                    .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
                                    .filter { !$0.isEmpty }
                                    .prefix(3)
                                    .map { String($0) }
                                let kwBadges: [(String, MSTone)] = kwList.map { ($0, MSTone.neutral) }
                                MSDataRow(
                                    icon: "bookmark.fill",
                                    iconTone: .accent,
                                    title: title,
                                    subtitle: entry?.content ?? "已作为本轮世界观上下文注入模型。",
                                    badges: kwBadges,
                                    showDivider: idx < matchedTitles.count - 1
                                )
                            }
                        }
                    }
                }
                .padding(AppSpacing.s16)
            }
            .background(AppColors.bg.ignoresSafeArea())
            .navigationTitle("世界书命中详情")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("关闭") { dismiss() }
                        .foregroundColor(AppColors.onSurface)
                }
            }
        }
        .preferredColorScheme(.light)
    }
}
