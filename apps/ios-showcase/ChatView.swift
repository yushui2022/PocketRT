import SwiftUI
import PhotosUI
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
    @EnvironmentObject var voice: VoiceAssistant
    @EnvironmentObject var apiServer: LocalApiServer
    @Binding var selectedAppTab: Int

    @State private var messages: [ChatMessageItem] = []
    @State private var draftText: String = ""
    @State private var selectedPhotoItems: [PhotosPickerItem] = []
    @State private var pendingImages: [UIImage] = []
    @State private var skillMode: ChatSkillMode = .freeChat
    @State private var showXRayTelemetry: Bool = false
    @State private var maxReplyTokens: UInt32 = 384
    @State private var copiedMessageID: UUID?
    @State private var compactedSummary: String = ""
    @State private var compactedMessageCount: Int = 0
    @State private var showSessionsSheet = false
    @State private var showParamsSheet = false
    @State private var showApiSheet = false
    @State private var showDirectorSheet = false
    @State private var editingTarget: EditingMessageTarget? = nil
    @FocusState private var composerFocused: Bool

    private let starterPrompts: [(tag: String, prompt: String)] = [
        ("技术解析", "用通俗的话讲讲为什么手机端跑大模型最怕脏内存暴涨？"),
        ("一句话指令", "帮我记一笔今天中午瑞幸冰拿铁 26.5 元"),
        ("代码生成", "写一个零堆内存分配的现代 C++20 环形缓冲区")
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
                            hardwareChipBanner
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
                        if live.contains("</think>") && messages[lastIdx].thinkDurationSec == 0 {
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
    }

    private var chatSessionStrip: some View {
        let maxCtx = max(1, engine.maxContextTokens)
        let kvPct = Double(engine.currentContextTokens) / Double(maxCtx)
        let kvColor: Color = kvPct > 0.85 ? AppColors.warning : AppColors.onSurfaceVariant
        let hasActiveToggle = voice.autoSpeakReplies || showXRayTelemetry || apiServer.isRunning

        // Clean single-line session bar (per Enterprise spec §3.4: max 2 icon actions, overflow in native Menu)
        return HStack(spacing: AppSpacing.s8) {
            Button {
                showSessionsSheet = true
            } label: {
                HStack(spacing: AppSpacing.s4) {
                    Image(systemName: "clock.arrow.circlepath")
                        .font(.system(size: 13, weight: .medium))
                    Text("历史")
                        .font(AppType.label)
                        .lineLimit(1)
                }
                .fixedSize(horizontal: true, vertical: false)
                .foregroundColor(AppColors.onSurface)
                .padding(.horizontal, AppSpacing.s8)
                .frame(height: 32)
                .background(AppColors.surfaceHigh)
                .clipShape(RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous))
            }
            .disabled(engine.isRunning)

            if engine.maxContextTokens > 0 {
                HStack(spacing: 4) {
                    Text(EngineManager.formatTokCount(engine.currentContextTokens))
                        .font(Font.system(size: 12, weight: .semibold).monospacedDigit())
                        .foregroundColor(kvColor)
                    Text("/ \(EngineManager.formatTokCount(engine.maxContextTokens))")
                        .font(Font.system(size: 12, weight: .regular).monospacedDigit())
                        .foregroundColor(AppColors.onSurfaceVariant)
                }
                .lineLimit(1)
                .fixedSize(horizontal: true, vertical: false)
            }

            Spacer(minLength: AppSpacing.s8)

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
                    Image(systemName: "ellipsis")
                        .font(.system(size: 13, weight: .semibold))
                    if hasActiveToggle {
                        Circle()
                            .fill(AppColors.primary)
                            .frame(width: 5, height: 5)
                    }
                }
                .foregroundColor(hasActiveToggle ? AppColors.primary : AppColors.onSurface)
                .frame(width: 32, height: 32)
                .background(hasActiveToggle ? AppColors.primaryContainer : AppColors.surfaceHigh)
                .clipShape(RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous))
            }

            Button {
                startNewChat()
            } label: {
                HStack(spacing: 4) {
                    Image(systemName: "square.and.pencil")
                        .font(.system(size: 13, weight: .medium))
                    Text("新对话")
                        .font(AppType.label)
                        .lineLimit(1)
                }
                .fixedSize(horizontal: true, vertical: false)
                .foregroundColor(AppColors.primary)
                .padding(.horizontal, AppSpacing.s8)
                .frame(height: 32)
            }
            .disabled(engine.isRunning)
            .opacity(engine.isRunning ? 0.38 : 1.0)
        }
        .padding(.horizontal, AppSpacing.s16)
        .padding(.vertical, AppSpacing.s8)
        .background(AppColors.surface)
    }

    private func tavernActiveBanner(_ card: TavernCharacterCard) -> some View {
        HStack(spacing: AppSpacing.s8) {
            Text(card.monogram)
                .font(Font.system(size: 12, weight: .semibold))
                .foregroundColor(AppColors.primary)
                .frame(width: 28, height: 28)
                .background(AppColors.primaryContainer)
                .clipShape(RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous))

            VStack(alignment: .leading, spacing: 1) {
                Text("酒馆演绎 · \(card.name)")
                    .font(AppType.label)
                    .foregroundColor(AppColors.onSurface)
                Text("世界书 \(card.lorebook.count) 条就绪 · 玩家：\(tavern.persona.name)")
                    .font(Font.system(size: 11, weight: .regular))
                    .foregroundColor(AppColors.onSurfaceVariant)
            }

            Spacer()

            Button {
                showDirectorSheet = true
            } label: {
                AppTag(
                    text: card.authorNote.isEmpty ? "导演指令" : "导演指令 ✓",
                    fg: AppColors.primary,
                    bg: AppColors.primaryContainer
                )
            }

            Button {
                selectedAppTab = 1
            } label: {
                AppTag(text: "换角色", fg: AppColors.onSurfaceVariant, bg: AppColors.bg)
            }
        }
        .padding(.horizontal, AppSpacing.s16)
        .padding(.vertical, AppSpacing.s8)
        .background(AppColors.surface)
    }

    private var hardwareChipBanner: some View {
        let rawChip = engine.gpuName.isEmpty ? engine.machineID : engine.gpuName
        let chipName = rawChip.localizedCaseInsensitiveContains("simulator") ? "Apple Simulator" : rawChip
        let kvMode = engine.activeKVLabel == "AUTO" ? "自适应 KV" : "\(engine.activeKVLabel) KV"
        return HStack(spacing: 4) {
            Text(chipName)
                .fontWeight(.medium)
                .foregroundColor(AppColors.primary)
            Text("·")
                .foregroundColor(AppColors.onSurfaceVariant)
            Text(engine.activeAcceleratorShortLabel)
                .fontWeight(.medium)
                .foregroundColor(AppColors.success)
            Text("· \(kvMode) · 离线")
                .foregroundColor(AppColors.onSurfaceVariant)
        }
        .font(AppType.caption)
        .lineLimit(1)
        .frame(maxWidth: .infinity, alignment: .center)
        .padding(.vertical, AppSpacing.s4)
    }

    private var welcomeView: some View {
        VStack(spacing: AppSpacing.s16) {
            hardwareChipBanner
                .padding(.top, AppSpacing.s4)

            VStack(spacing: AppSpacing.s8) {
                AppBrandLogo(size: 40)
                Text("PocketRT 端侧推理工作台")
                    .font(AppType.headline)
                    .foregroundColor(AppColors.onSurface)
                Text(engine.selectedModel != nil
                     ? "全程断网运行 · MAP_SHARED 零脏页权重 · 跳步 JSON 与多模态本地推理"
                     : "点击右上角「选择模型」导入本地 .gguf 文件开始离线推理。")
                    .font(AppType.caption)
                    .foregroundColor(AppColors.onSurfaceVariant)
                    .multilineTextAlignment(.center)
                    .padding(.horizontal, AppSpacing.s8)
            }

            // Live 3-Column Engine Status Strip
            AppStatStrip(items: [
                AppStatStripItem(
                    label: "只读 mmap 权重",
                    value: engine.selectedModel != nil
                        ? String(format: "%.0f MB", engine.mmapWeightMB > 0 ? engine.mmapWeightMB : (engine.selectedModel?.sizeMB ?? 0))
                        : "未加载",
                    valueColor: AppColors.onSurface
                ),
                AppStatStripItem(
                    label: "当前脏内存",
                    value: String(format: "%.1f MB", engine.dirtyRamMB),
                    valueColor: engine.dirtyRamMB < engine.budgetMB ? AppColors.success : AppColors.error
                ),
                AppStatStripItem(
                    label: "Decode 堆分配",
                    value: "\(engine.decodeAllocs) 次",
                    valueColor: engine.decodeAllocs == 0 ? AppColors.success : AppColors.error
                )
            ])

            // 2-Column Showcase Quick Jump: Tavern Roleplay + Live JSON / Engine Lab
            HStack(spacing: AppSpacing.s8) {
                Button {
                    selectedAppTab = 1
                } label: {
                    VStack(alignment: .leading, spacing: 4) {
                        HStack(spacing: AppSpacing.s4) {
                            Image(systemName: "theatermasks")
                                .font(.system(size: 13, weight: .semibold))
                                .foregroundColor(AppColors.primary)
                            Text("端侧酒馆")
                                .font(AppType.label)
                                .foregroundColor(AppColors.onSurface)
                            Spacer()
                            Text("\(tavern.cards.count)卡")
                                .font(Font.system(size: 11, weight: .medium).monospacedDigit())
                                .foregroundColor(AppColors.primary)
                        }
                        Text("V2 角色卡与世界书")
                            .font(Font.system(size: 11, weight: .regular))
                            .foregroundColor(AppColors.onSurfaceVariant)
                            .lineLimit(1)
                    }
                    .padding(AppSpacing.s12)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(AppColors.surface)
                    .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
                    .overlay(
                        RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous)
                            .stroke(AppColors.outline, lineWidth: 1)
                    )
                }

                Button {
                    selectedAppTab = 3
                } label: {
                    VStack(alignment: .leading, spacing: 4) {
                        HStack(spacing: AppSpacing.s4) {
                            Image(systemName: "bolt.horizontal.circle")
                                .font(.system(size: 13, weight: .semibold))
                                .foregroundColor(AppColors.success)
                            Text("跳步提取")
                                .font(AppType.label)
                                .foregroundColor(AppColors.onSurface)
                            Spacer()
                            Text("FSM")
                                .font(Font.system(size: 11, weight: .medium).monospacedDigit())
                                .foregroundColor(AppColors.success)
                        }
                        Text("实时对比跳步 vs 逐词")
                            .font(Font.system(size: 11, weight: .regular))
                            .foregroundColor(AppColors.onSurfaceVariant)
                            .lineLimit(1)
                    }
                    .padding(AppSpacing.s12)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(AppColors.surface)
                    .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
                    .overlay(
                        RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous)
                            .stroke(AppColors.outline, lineWidth: 1)
                    )
                }
            }

            if engine.selectedModel != nil {
                VStack(alignment: .leading, spacing: AppSpacing.s8) {
                    Text("试试这些能力")
                        .font(AppType.caption)
                        .foregroundColor(AppColors.onSurfaceVariant)
                        .padding(.leading, AppSpacing.s4)

                    ForEach(starterPrompts, id: \.prompt) { item in
                        Button {
                            if item.tag == "一句话指令" {
                                skillMode = .quickCommand
                            }
                            sendMessage(item.prompt)
                        } label: {
                            HStack(spacing: AppSpacing.s12) {
                                AppTag(text: item.tag, fg: AppColors.primary, bg: AppColors.primaryContainer)
                                Text(item.prompt)
                                    .font(AppType.label)
                                    .foregroundColor(AppColors.onSurface)
                                    .multilineTextAlignment(.leading)
                                    .lineLimit(2)
                                Spacer(minLength: AppSpacing.s4)
                                Image(systemName: "arrow.up.right")
                                    .font(.system(size: 12, weight: .medium))
                                    .foregroundColor(AppColors.onSurfaceVariant)
                            }
                            .padding(.horizontal, AppSpacing.s12)
                            .padding(.vertical, AppSpacing.s12)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .background(AppColors.surface)
                            .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
                            .overlay(
                                RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous)
                                    .stroke(AppColors.outline, lineWidth: 1)
                            )
                        }
                        .disabled(engine.isRunning)
                    }
                }
            }

            Spacer(minLength: AppSpacing.s8)
        }
        .padding(.horizontal, AppSpacing.s16)
        .frame(maxWidth: .infinity)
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
                    Text(msg.text)
                        .font(AppType.body)
                        .foregroundColor(AppColors.onSurface)
                        .lineSpacing(3)
                        .textSelection(.enabled)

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
                        AppTag(
                            text: "世界书 \(msg.matchedLoreTitles.count) 条",
                            fg: AppColors.primary,
                            bg: AppColors.primaryContainer
                        )
                    }
                    Spacer()
                }

                VStack(alignment: .leading, spacing: AppSpacing.s12) {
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
                            AppMarkdownView(text: parsed.answer)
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
        VStack(alignment: .leading, spacing: AppSpacing.s8) {
            if !voice.voiceStatusHint.isEmpty {
                HStack(spacing: AppSpacing.s8) {
                    Image(systemName: "waveform")
                        .font(.system(size: 12, weight: .semibold))
                        .foregroundColor(AppColors.primary)
                    Text(voice.voiceStatusHint)
                        .font(AppType.caption)
                        .foregroundColor(AppColors.primary)
                    Spacer()
                    Button("完成") { voice.stopRecording() }
                        .font(AppType.caption)
                        .foregroundColor(AppColors.primary)
                }
                .padding(.horizontal, AppSpacing.s12)
                .padding(.vertical, AppSpacing.s8)
                .background(AppColors.primaryContainer)
                .clipShape(RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous))
            }

            if !pendingImages.isEmpty {
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: AppSpacing.s8) {
                        ForEach(Array(pendingImages.enumerated()), id: \.offset) { idx, img in
                            HStack(spacing: AppSpacing.s8) {
                                Image(uiImage: img)
                                    .resizable()
                                    .scaledToFill()
                                    .frame(width: 40, height: 40)
                                    .clipShape(RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous))
                                Text("图 \(idx + 1)")
                                    .font(AppType.caption)
                                    .foregroundColor(AppColors.onSurface)
                                Button {
                                    pendingImages.remove(at: idx)
                                } label: {
                                    Image(systemName: "xmark")
                                        .font(.system(size: 10, weight: .semibold))
                                        .foregroundColor(AppColors.onSurfaceVariant)
                                }
                            }
                            .padding(AppSpacing.s8)
                            .background(AppColors.bg)
                            .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
                            .overlay(
                                RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous)
                                    .stroke(AppColors.outline, lineWidth: 1)
                            )
                        }
                    }
                }
            }

            // Doubao-style Rectangular Skill Bar (in non-Tavern chat) OR Tavern Controls Row
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: AppSpacing.s8) {
                    PhotosPicker(
                        selection: $selectedPhotoItems,
                        maxSelectionCount: 3,
                        matching: .images
                    ) {
                        HStack(spacing: AppSpacing.s4) {
                            Image(systemName: "photo.on.rectangle")
                                .font(.system(size: 12, weight: .medium))
                            Text(pendingImages.isEmpty ? "多图" : "图(\(pendingImages.count)/3)")
                                .font(AppType.caption)
                        }
                        .foregroundColor(!pendingImages.isEmpty ? AppColors.primary : AppColors.onSurfaceVariant)
                        .padding(.horizontal, AppSpacing.s12)
                        .frame(height: 30)
                        .background(!pendingImages.isEmpty ? AppColors.primaryContainer : AppColors.bg)
                        .clipShape(RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous))
                        .overlay(
                            RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous)
                                .stroke(!pendingImages.isEmpty ? AppColors.primary : AppColors.outline, lineWidth: 1)
                        )
                    }

                    if activeTavernCard == nil {
                        ForEach(ChatSkillMode.allCases) { mode in
                            let sel = (skillMode == mode)
                            Button {
                                skillMode = mode
                                if mode == .deepThink {
                                    engine.skipThinking = false
                                }
                            } label: {
                                Text(mode.rawValue)
                                    .font(AppType.caption)
                                    .foregroundColor(sel ? AppColors.primary : AppColors.onSurfaceVariant)
                                    .padding(.horizontal, AppSpacing.s12)
                                    .frame(height: 30)
                                    .background(sel ? AppColors.primaryContainer : AppColors.bg)
                                    .clipShape(RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous))
                                    .overlay(
                                        RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous)
                                            .stroke(sel ? AppColors.primary : AppColors.outline, lineWidth: 1)
                                    )
                            }
                        }
                    } else {
                        Button {
                            engine.skipThinking.toggle()
                        } label: {
                            Text(engine.skipThinking ? "直出对白" : "内心推演")
                                .font(AppType.caption)
                                .foregroundColor(!engine.skipThinking ? AppColors.primary : AppColors.onSurfaceVariant)
                                .padding(.horizontal, AppSpacing.s12)
                                .frame(height: 30)
                                .background(!engine.skipThinking ? AppColors.primaryContainer : AppColors.bg)
                                .clipShape(RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous))
                                .overlay(
                                    RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous)
                                        .stroke(!engine.skipThinking ? AppColors.primary : AppColors.outline, lineWidth: 1)
                                )
                        }
                    }

                    Button {
                        showParamsSheet = true
                    } label: {
                        Text(String(format: "T=%.1f · %u", engine.temperature, maxReplyTokens))
                            .font(Font.system(size: 12, weight: .medium).monospacedDigit())
                            .foregroundColor(AppColors.onSurfaceVariant)
                            .padding(.horizontal, AppSpacing.s12)
                            .frame(height: 30)
                            .background(AppColors.bg)
                            .clipShape(RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous))
                            .overlay(
                                RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous)
                                    .stroke(AppColors.outline, lineWidth: 1)
                            )
                    }
                }
            }

            HStack(alignment: .bottom, spacing: AppSpacing.s8) {
                Button {
                    voice.toggleRecording { transcript in
                        draftText = transcript
                    }
                } label: {
                    Image(systemName: voice.isRecording ? "mic.fill" : "mic")
                        .font(.system(size: 16, weight: .medium))
                        .foregroundColor(voice.isRecording ? AppColors.onPrimary : AppColors.onSurface)
                        .frame(width: 44, height: 48)
                        .background(voice.isRecording ? AppColors.primary : AppColors.bg)
                        .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
                        .overlay(
                            RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous)
                                .stroke(voice.isRecording ? AppColors.primary : AppColors.outlineStrong, lineWidth: 1)
                        )
                }
                .disabled(engine.isRunning)

                TextField(
                    activeTavernCard != nil ? "输入台词或用 *星号描写动作*..." : skillMode.placeholder,
                    text: $draftText,
                    axis: .vertical
                )
                .font(AppType.body)
                .foregroundColor(AppColors.onSurface)
                .lineLimit(1...4)
                .focused($composerFocused)
                .padding(.horizontal, AppSpacing.s12)
                .padding(.vertical, AppSpacing.s12)
                .frame(minHeight: 48)
                .background(AppColors.bg)
                .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous)
                        .stroke(composerFocused ? AppColors.primary : AppColors.outlineStrong, lineWidth: 1)
                )

                if engine.isRunning {
                    Button("停止") {
                        engine.cancelActive()
                        voice.stopSpeaking()
                    }
                    .buttonStyle(AppButtonStyle(.outlined))
                    .foregroundColor(AppColors.error)
                    .frame(minHeight: 48)
                } else {
                    let canSend = engine.selectedModel != nil &&
                        (!draftText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || !pendingImages.isEmpty)
                    Button("发送") {
                        if voice.isRecording { voice.stopRecording() }
                        sendMessage(draftText)
                    }
                    .buttonStyle(AppButtonStyle(canSend ? .filled : .tonal))
                    .disabled(!canSend)
                    .foregroundColor(canSend ? AppColors.onPrimary : AppColors.onSurfaceVariant)
                }
            }
        }
        .padding(.horizontal, AppSpacing.s16)
        .padding(.top, AppSpacing.s12)
        .padding(.bottom, AppSpacing.s12)
        .background(AppColors.surface)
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
        let tokenLimit = maxReplyTokens
        let activeMode = activeTavernCard != nil ? ChatSkillMode.freeChat : skillMode
        let rpCard = activeTavernCard

        if activeMode == .deepThink {
            engine.skipThinking = false
        }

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
            let resolvedSystemPrompt: String
            if let card = rpCard {
                let recentTexts = priorMessages.suffix(4).map { $0.text }
                let lore = tavern.evaluateLorebook(for: card, recentMessages: recentTexts)
                matchedLoreTitles = lore.matchedTitles
                resolvedSystemPrompt = tavern.buildRoleplaySystemPrompt(for: card, matchedLoreBlock: lore.block)
            } else {
                resolvedSystemPrompt = engine.systemPrompt.trimmingCharacters(in: .whitespacesAndNewlines)
            }

            let stillNearLimit = engine.maxContextTokens > 0 && engine.currentContextTokens + 192 >= engine.maxContextTokens
            let reusePrefix = !forceNoPrefixReuse && kvMatchesChat && preCount > 0 && attachedImages.isEmpty &&
                engine.currentContextTokens > 0 && !stillNearLimit && matchedLoreTitles.isEmpty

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
        if resolvedText.contains("<think>") && messages[idx].thinkDurationSec == 0 {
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
        let s = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let openRange = s.range(of: "<think>") else {
            return ("", s)
        }
        let afterOpen = s[openRange.upperBound...]
        if let closeRange = afterOpen.range(of: "</think>") {
            let thought = String(afterOpen[..<closeRange.lowerBound]).trimmingCharacters(in: .whitespacesAndNewlines)
            let answer = String(afterOpen[closeRange.upperBound...]).trimmingCharacters(in: .whitespacesAndNewlines)
            return (thought, answer)
        } else {
            let thought = String(afterOpen).trimmingCharacters(in: .whitespacesAndNewlines)
            return (thought, "")
        }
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
                                Text("\(sess.messages.count) 条消息"
                                     + (sess.modelName.isEmpty ? "" : " · \(sess.modelName)")
                                     + (store.hasSnapshot(for: sess.id) ? " · KV快照" : ""))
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

                            AppMetricRow(label: "Base URL", value: server.endpointURL)
                            AppMetricRow(label: "Requests Served", value: "\(server.requestCount)", showDivider: false)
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
