import SwiftUI
import PhotosUI
import UIKit

private struct ChatMessageItem: Identifiable, Equatable {
    let id: UUID
    let isUser: Bool
    var text: String
    var modelName: String
    var attachedImage: UIImage?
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
        lhs.isStreaming == rhs.isStreaming &&
        lhs.wasCancelled == rhs.wasCancelled &&
        (lhs.attachedImage == nil) == (rhs.attachedImage == nil)
    }
}

struct ChatView: View {
    @EnvironmentObject var engine: EngineManager
    @EnvironmentObject var store: ChatStore
    @EnvironmentObject var apiServer: LocalApiServer

    @State private var messages: [ChatMessageItem] = []
    @State private var draftText: String = ""
    @State private var selectedPhotoItem: PhotosPickerItem?
    @State private var pendingImage: UIImage?
    @State private var maxReplyTokens: UInt32 = 256
    @State private var copiedMessageID: UUID?
    @State private var compactedSummary: String = ""
    @State private var compactedMessageCount: Int = 0
    @State private var showSessionsSheet = false
    @State private var showParamsSheet = false
    @State private var showApiSheet = false
    @FocusState private var composerFocused: Bool

    private let starterPrompts: [String] = [
        "Explain how KV cache quantization saves memory on mobile GPUs.",
        "Write a concise lock-free ring buffer in modern C++20.",
        "Compare Arm64 NEON dot-product and GPU GEMV bottlenecks."
    ]

    var body: some View {
        VStack(spacing: 0) {
            chatSessionStrip
            AppDivider()

            ScrollViewReader { proxy in
                ScrollView {
                    if messages.isEmpty {
                        welcomeView
                    } else {
                        LazyVStack(spacing: AppSpacing.s16) {
                            hardwareChipBanner
                            ForEach(messages) { msg in
                                messageRow(msg)
                                    .id(msg.id)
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
        .onChange(of: selectedPhotoItem) { item in
            Task {
                if let data = try? await item?.loadTransferable(type: Data.self),
                   let img = UIImage(data: data) {
                    pendingImage = img
                }
                selectedPhotoItem = nil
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
    }

    private var chatSessionStrip: some View {
        let maxCtx = max(1, engine.maxContextTokens)
        let kvPct = Double(engine.currentContextTokens) / Double(maxCtx)
        let kvColor: Color = kvPct > 0.85 ? AppColors.warning : AppColors.onSurfaceVariant

        return HStack(spacing: AppSpacing.s8) {
            Button {
                showSessionsSheet = true
            } label: {
                HStack(spacing: AppSpacing.s4) {
                    Image(systemName: "clock.arrow.circlepath")
                        .font(.system(size: 12, weight: .medium))
                    Text("History")
                        .font(AppType.caption)
                }
                .foregroundColor(AppColors.onSurface)
                .padding(.horizontal, AppSpacing.s8)
                .frame(height: 32)
                .background(AppColors.bg)
                .clipShape(RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous)
                        .stroke(AppColors.outline, lineWidth: 1)
                )
            }
            .disabled(engine.isRunning)

            if engine.maxContextTokens > 0 {
                AppTag(
                    text: "KV \(EngineManager.formatTokCount(engine.currentContextTokens))/\(EngineManager.formatTokCount(engine.maxContextTokens))",
                    fg: kvColor,
                    bg: AppColors.surfaceHigh
                )
                if engine.currentContextTokens > 48 {
                    Button {
                        compactChatContext()
                    } label: {
                        AppTag(
                            text: "Compact",
                            fg: AppColors.primary,
                            bg: AppColors.primaryContainer
                        )
                    }
                    .disabled(engine.isRunning)
                } else {
                    AppTag(
                        text: engine.activeTemplateLabel,
                        fg: AppColors.onSurfaceVariant,
                        bg: AppColors.surfaceHigh
                    )
                }
            }

            Spacer(minLength: AppSpacing.s4)

            Button {
                showApiSheet = true
            } label: {
                AppTag(
                    text: apiServer.isRunning ? "API :\(apiServer.port)" : "Local API",
                    fg: apiServer.isRunning ? AppColors.success : AppColors.onSurfaceVariant,
                    bg: apiServer.isRunning ? AppColors.successContainer : AppColors.bg
                )
            }

            Button("New") {
                startNewChat()
            }
            .buttonStyle(AppButtonStyle(.text))
            .disabled(engine.isRunning)
            .opacity(engine.isRunning ? 0.38 : 1.0)
        }
        .padding(.horizontal, AppSpacing.s16)
        .padding(.vertical, AppSpacing.s4)
        .background(AppColors.surface)
    }

    private var hardwareChipBanner: some View {
        let chipName = engine.gpuName.isEmpty ? engine.machineID : engine.gpuName
        let kvMode = engine.activeKVLabel == "AUTO" ? "自适应 KV" : "\(engine.activeKVLabel) KV"
        return HStack(spacing: 4) {
            Text("当前芯片")
                .foregroundColor(AppColors.onSurfaceVariant)
            Text(chipName)
                .fontWeight(.medium)
                .foregroundColor(AppColors.primary)
            Text("·")
                .foregroundColor(AppColors.onSurfaceVariant)
            Text(engine.activeAcceleratorShortLabel)
                .fontWeight(.medium)
                .foregroundColor(AppColors.success)
            Text("· \(kvMode) 混合推理")
                .foregroundColor(AppColors.onSurfaceVariant)
        }
        .font(AppType.caption)
        .lineLimit(1)
        .frame(maxWidth: .infinity, alignment: .center)
        .padding(.vertical, AppSpacing.s4)
    }

    private var welcomeView: some View {
        VStack(spacing: AppSpacing.s24) {
            hardwareChipBanner
                .padding(.top, AppSpacing.s8)
            Spacer(minLength: AppSpacing.s16)

            VStack(spacing: AppSpacing.s12) {
                AppBrandLogo(size: 48)
                Text("Local Offline Chat")
                    .font(AppType.headline)
                    .foregroundColor(AppColors.onSurface)
                Text(engine.selectedModel != nil
                     ? "Running \(engine.selectedModel?.displayName ?? "") on-device with Markdown, saved history, and optional local OpenAI API."
                     : "Import a local .gguf model from Models in the top bar to start chatting.")
                    .font(AppType.body)
                    .foregroundColor(AppColors.onSurfaceVariant)
                    .multilineTextAlignment(.center)
                    .padding(.horizontal, AppSpacing.s16)
            }

            if engine.selectedModel != nil {
                VStack(alignment: .leading, spacing: AppSpacing.s8) {
                    Text("Suggested prompts")
                        .font(AppType.caption)
                        .foregroundColor(AppColors.onSurfaceVariant)
                        .padding(.leading, AppSpacing.s4)

                    ForEach(starterPrompts, id: \.self) { prompt in
                        Button {
                            sendMessage(prompt)
                        } label: {
                            HStack(spacing: AppSpacing.s12) {
                                Text(prompt)
                                    .font(AppType.label)
                                    .foregroundColor(AppColors.onSurface)
                                    .multilineTextAlignment(.leading)
                                Spacer(minLength: AppSpacing.s8)
                                Image(systemName: "arrow.up.right")
                                    .font(.system(size: 12, weight: .medium))
                                    .foregroundColor(AppColors.onSurfaceVariant)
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
                        .disabled(engine.isRunning)
                    }
                }
            }

            Spacer(minLength: AppSpacing.s24)
        }
        .padding(.horizontal, AppSpacing.s16)
        .frame(maxWidth: .infinity)
    }

    @ViewBuilder
    private func messageRow(_ msg: ChatMessageItem) -> some View {
        if msg.isUser {
            HStack {
                Spacer(minLength: 48)
                VStack(alignment: .trailing, spacing: AppSpacing.s8) {
                    if let img = msg.attachedImage {
                        Image(uiImage: img)
                            .resizable()
                            .scaledToFill()
                            .frame(width: 160, height: 120)
                            .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
                            .overlay(
                                RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous)
                                    .stroke(AppColors.outline, lineWidth: 1)
                            )
                    }
                    Text(msg.text)
                        .font(AppType.body)
                        .foregroundColor(AppColors.onSurface)
                        .lineSpacing(3)
                        .textSelection(.enabled)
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
                    AppBrandLogo(size: 20)
                    Text(msg.modelName)
                        .font(AppType.caption)
                        .foregroundColor(AppColors.onSurfaceVariant)
                        .lineLimit(1)
                    Spacer()
                }

                VStack(alignment: .leading, spacing: AppSpacing.s12) {
                    if !parsed.thought.isEmpty {
                        AppThinkDisclosure(
                            thought: parsed.thought,
                            isStreaming: msg.isStreaming && parsed.answer.isEmpty
                        )
                    }

                    if msg.isStreaming && parsed.answer.isEmpty && parsed.thought.isEmpty {
                        HStack(spacing: AppSpacing.s8) {
                            ProgressView()
                                .controlSize(.small)
                                .tint(AppColors.primary)
                            Text("Generating response...")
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
                        Text(String(format: "正在本地推理 · 已用 %.1fs%@", elapsed, ctxStr))
                            .font(Font.system(size: 12, weight: .regular).monospacedDigit())
                            .foregroundColor(AppColors.onSurfaceVariant)
                            .padding(.leading, AppSpacing.s4)
                    }
                } else if msg.generatedTokens > 0 {
                    assistantTelemetryFooter(msg, cleanAnswer: parsed.answer)
                }
            }
            .padding(.trailing, AppSpacing.s16)
        }
    }

    @ViewBuilder
    private func assistantTelemetryFooter(_ msg: ChatMessageItem, cleanAnswer: String) -> some View {
        let monoFont = Font.system(size: 12, weight: .regular).monospacedDigit()
        let line1: String = {
            if msg.wasCancelled {
                return String(format: "已终止 · Decode %.1f tok/s · 已生成 %u tok", msg.tokPerSec, msg.generatedTokens)
            }
            if msg.prefillTokPerSec > 0 || msg.totalElapsedSec > 0 {
                let preStr = msg.prefillTokPerSec > 0 ? String(format: "Prefill %.1f tok/s · ", msg.prefillTokPerSec) : ""
                let totStr = msg.totalElapsedSec > 0 ? String(format: " · 总耗时 %.1fs", msg.totalElapsedSec) : ""
                return preStr + String(format: "Decode %.1f tok/s", msg.tokPerSec) + totStr
            }
            return String(format: "Decode %.1f tok/s · %u tok · 首字 %.0f ms", msg.tokPerSec, msg.generatedTokens, msg.ttftMs)
        }()

        let line2: String = {
            let be = msg.backendSummary.isEmpty ? engine.activeExecutionSummary : msg.backendSummary
            let steps = msg.forwardSteps > 0 ? msg.forwardSteps : msg.generatedTokens
            var s = "\(be) · 成功执行 \(steps) 步算子"
            if msg.specAccepted > 0 && msg.specDrafted > 0 {
                s += " · 投机 \(msg.specAccepted)/\(msg.specDrafted)"
            }
            if msg.visionEncodeMs > 0.5 {
                s += String(format: " · 视觉 %.0fms", msg.visionEncodeMs)
            }
            return s
        }()

        let line3: String = {
            let memMB = msg.peakMemoryMB > 0 ? msg.peakMemoryMB : engine.dirtyRamMB
            let usedCtx = msg.contextUsedTokens > 0 ? msg.contextUsedTokens : engine.currentContextTokens
            let maxCtx = msg.contextMaxTokens > 0 ? msg.contextMaxTokens : engine.maxContextTokens
            let memPart = "峰值内存 \(EngineManager.formatMemoryFootprint(memMB))"
            if maxCtx > 0 {
                return "\(memPart) · 上下文 \(EngineManager.formatContextUsage(used: usedCtx, maxTokens: maxCtx))"
            }
            return "\(memPart) · 生成 \(msg.generatedTokens) tok"
        }()

        VStack(alignment: .leading, spacing: 3) {
            Text(line1)
                .font(monoFont)
                .foregroundColor(AppColors.onSurfaceVariant)
            Text(line2)
                .font(monoFont)
                .foregroundColor(AppColors.onSurfaceVariant)
            Text(line3)
                .font(monoFont)
                .foregroundColor(AppColors.onSurfaceVariant)

            if !cleanAnswer.isEmpty {
                HStack(spacing: AppSpacing.s16) {
                    Button {
                        UIPasteboard.general.string = cleanAnswer
                        copiedMessageID = msg.id
                        DispatchQueue.main.asyncAfter(deadline: .now() + 1.4) {
                            if copiedMessageID == msg.id { copiedMessageID = nil }
                        }
                    } label: {
                        HStack(spacing: AppSpacing.s4) {
                            Image(systemName: copiedMessageID == msg.id ? "checkmark" : "doc.on.doc")
                                .font(.system(size: 12, weight: .medium))
                            Text(copiedMessageID == msg.id ? "已复制" : "复制回复")
                                .font(AppType.caption)
                        }
                        .foregroundColor(copiedMessageID == msg.id ? AppColors.success : AppColors.primary)
                    }

                    ShareLink(item: cleanAnswer) {
                        HStack(spacing: AppSpacing.s4) {
                            Image(systemName: "square.and.arrow.up")
                                .font(.system(size: 12, weight: .medium))
                            Text("分享")
                                .font(AppType.caption)
                        }
                        .foregroundColor(AppColors.primary)
                    }
                }
                .padding(.top, AppSpacing.s4)
            }
        }
        .padding(.leading, AppSpacing.s4)
    }

    private var composerDock: some View {
        VStack(alignment: .leading, spacing: AppSpacing.s8) {
            if let img = pendingImage {
                HStack(spacing: AppSpacing.s12) {
                    Image(uiImage: img)
                        .resizable()
                        .scaledToFill()
                        .frame(width: 44, height: 44)
                        .clipShape(RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous))
                    VStack(alignment: .leading, spacing: 2) {
                        Text("Image attached")
                            .font(AppType.label)
                            .foregroundColor(AppColors.onSurface)
                        Text("Sent with next prompt to VLM")
                            .font(AppType.caption)
                            .foregroundColor(AppColors.onSurfaceVariant)
                    }
                    Spacer()
                    Button("Remove") { pendingImage = nil }
                        .buttonStyle(AppButtonStyle(.text))
                }
                .padding(AppSpacing.s8)
                .background(AppColors.bg)
                .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous)
                        .stroke(AppColors.outline, lineWidth: 1)
                )
            }

            HStack(spacing: AppSpacing.s8) {
                PhotosPicker(selection: $selectedPhotoItem, matching: .images) {
                    HStack(spacing: AppSpacing.s4) {
                        Image(systemName: "photo")
                            .font(.system(size: 12, weight: .medium))
                        Text("Image")
                            .font(AppType.caption)
                    }
                    .foregroundColor(pendingImage != nil ? AppColors.primary : AppColors.onSurfaceVariant)
                    .padding(.horizontal, AppSpacing.s12)
                    .frame(height: 32)
                    .background(pendingImage != nil ? AppColors.primaryContainer : AppColors.bg)
                    .clipShape(RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous))
                    .overlay(
                        RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous)
                            .stroke(pendingImage != nil ? AppColors.primary : AppColors.outline, lineWidth: 1)
                    )
                }

                Button {
                    engine.skipThinking.toggle()
                } label: {
                    Text(engine.skipThinking ? "Fast" : "Reasoning")
                        .font(AppType.caption)
                        .foregroundColor(engine.skipThinking ? AppColors.onSurfaceVariant : AppColors.primary)
                        .padding(.horizontal, AppSpacing.s12)
                        .frame(height: 32)
                        .background(engine.skipThinking ? AppColors.bg : AppColors.primaryContainer)
                        .clipShape(RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous))
                        .overlay(
                            RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous)
                                .stroke(engine.skipThinking ? AppColors.outline : AppColors.primary, lineWidth: 1)
                        )
                }

                Button {
                    showParamsSheet = true
                } label: {
                    Text(String(format: "T=%.1f · R=%.2f · %u", engine.temperature, engine.repeatPenalty, maxReplyTokens))
                        .font(Font.system(size: 12, weight: .medium).monospacedDigit())
                        .foregroundColor(!engine.systemPrompt.isEmpty ? AppColors.primary : AppColors.onSurfaceVariant)
                        .padding(.horizontal, AppSpacing.s12)
                        .frame(height: 32)
                        .background(!engine.systemPrompt.isEmpty ? AppColors.primaryContainer : AppColors.bg)
                        .clipShape(RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous))
                        .overlay(
                            RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous)
                                .stroke(!engine.systemPrompt.isEmpty ? AppColors.primary : AppColors.outline, lineWidth: 1)
                        )
                }

                Spacer()
            }

            HStack(alignment: .bottom, spacing: AppSpacing.s8) {
                TextField("Message PocketRT...", text: $draftText, axis: .vertical)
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
                    Button("Stop") {
                        engine.cancelActive()
                    }
                    .buttonStyle(AppButtonStyle(.outlined))
                    .foregroundColor(AppColors.error)
                    .frame(minHeight: 48)
                } else {
                    Button("Send") {
                        sendMessage(draftText)
                    }
                    .buttonStyle(AppButtonStyle(.filled))
                    .disabled(engine.selectedModel == nil || (draftText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty && pendingImage == nil))
                    .opacity((engine.selectedModel == nil || (draftText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty && pendingImage == nil)) ? 0.38 : 1.0)
                }
            }
        }
        .padding(.horizontal, AppSpacing.s16)
        .padding(.top, AppSpacing.s12)
        .padding(.bottom, AppSpacing.s12)
        .background(AppColors.surface)
    }

    private func loadActiveSessionIntoUI() {
        let sess = store.activeSession
        compactedSummary = sess.compactedSummary ?? ""
        compactedMessageCount = sess.compactedMessageCount ?? 0
        messages = sess.messages.map { pm in
            ChatMessageItem(
                id: pm.id,
                isUser: pm.isUser,
                text: pm.text,
                modelName: pm.modelName,
                attachedImage: nil,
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
                contextMaxTokens: m.contextMaxTokens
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

    private func startNewChat() {
        let fresh = store.createNewSession(modelName: engine.selectedModel?.displayName ?? "")
        messages.removeAll()
        pendingImage = nil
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

    private func sendMessage(_ raw: String) {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty || pendingImage != nil else { return }
        guard let model = engine.selectedModel, !engine.isRunning else { return }

        let targetSessionID = store.activeSessionID
        let userText = trimmed.isEmpty ? "Describe this image." : trimmed
        let img = pendingImage
        let preSendMsgCount = messages.count
        draftText = ""
        pendingImage = nil
        composerFocused = false

        let userMsg = ChatMessageItem(
            id: UUID(),
            isUser: true,
            text: userText,
            modelName: "You",
            attachedImage: img
        )
        let assistantID = UUID()
        let speakerTitle = engine.formattedSpeakerTitle(for: model)
        let sendStartedAt = Date()
        let placeholder = ChatMessageItem(
            id: assistantID,
            isUser: false,
            text: "",
            modelName: speakerTitle,
            attachedImage: nil,
            streamStartedAt: sendStartedAt,
            isStreaming: true
        )
        messages.append(userMsg)
        messages.append(placeholder)

        let tokenLimit = maxReplyTokens
        Task {
            let kvMatchesChat = (engine.kvOwnedByChatSessionID == targetSessionID)
            let nearCtxLimit = kvMatchesChat && engine.maxContextTokens > 0 && engine.currentContextTokens + 192 >= engine.maxContextTokens
            if nearCtxLimit && img == nil && engine.currentContextTokens > 48 {
                let cRes = await engine.compactActiveSession(maxSummaryTokens: 128, ownerChatSessionID: targetSessionID)
                if cRes.ok && !cRes.summary.isEmpty {
                    compactedSummary = cRes.summary
                    compactedMessageCount = preSendMsgCount
                }
            }

            let stillNearLimit = engine.maxContextTokens > 0 && engine.currentContextTokens + 192 >= engine.maxContextTokens
            let reusePrefix = kvMatchesChat && preSendMsgCount > 0 && img == nil && engine.currentContextTokens > 0 && !stillNearLimit
            var turnHistory: [(role: String, content: String)] = []
            let sys = engine.systemPrompt.trimmingCharacters(in: .whitespacesAndNewlines)
            if !sys.isEmpty {
                turnHistory.append((role: "system", content: sys))
            }
            if img == nil {
                let startIdx: Int
                if !compactedSummary.isEmpty && compactedMessageCount <= preSendMsgCount {
                    turnHistory.append((role: "user", content: "Memory:"))
                    turnHistory.append((role: "assistant", content: compactedSummary))
                    startIdx = compactedMessageCount
                } else {
                    startIdx = 0
                }
                if startIdx < preSendMsgCount {
                    for m in messages[startIdx..<preSendMsgCount] where !m.isStreaming {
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
            turnHistory.append((role: "user", content: userText))

            let res = await engine.runInference(
                image: img,
                prompt: userText,
                chatMessages: turnHistory,
                jsonSchema: nil,
                maxTokens: tokenLimit,
                streamToUI: true,
                continueConversation: false,
                allowPrefixReuse: reusePrefix,
                ownerChatSessionID: targetSessionID
            )
            if store.activeSessionID == targetSessionID,
               let idx = messages.firstIndex(where: { $0.id == assistantID }) {
                let finalBody = res.text.trimmingCharacters(in: .whitespacesAndNewlines)
                let tel = res.telemetry
                let prefillTps = (tel.prefillMs > 0 && tel.promptTokens > 0)
                    ? (Double(tel.promptTokens) / (tel.prefillMs / 1000.0))
                    : 0.0
                let measuredSec = (tel.visionPreprocessMs + tel.visionEncodeMs + tel.prefillMs + tel.decodeMs) / 1000.0
                let wallSec = max(0.05, Date().timeIntervalSince(sendStartedAt))
                messages[idx].text = finalBody.isEmpty ? (engine.streamedText.isEmpty ? "(No output)" : engine.streamedText) : finalBody
                messages[idx].tokPerSec = tel.effectiveTokPerSec
                messages[idx].prefillTokPerSec = prefillTps
                messages[idx].totalElapsedSec = measuredSec > 0.01 ? measuredSec : wallSec
                messages[idx].backendSummary = tel.usedANE ? "CPU + Metal GPU + 16核 ANE" : "CPU + Metal Unified GPU"
                messages[idx].forwardSteps = tel.forwardSteps
                messages[idx].specDrafted = tel.specDrafted
                messages[idx].specAccepted = tel.specAccepted
                messages[idx].visionEncodeMs = tel.visionPreprocessMs + tel.visionEncodeMs
                messages[idx].peakMemoryMB = max(tel.dirtyRamMB, engine.dirtyRamMB)
                messages[idx].contextUsedTokens = tel.contextUsedTokens > 0 ? tel.contextUsedTokens : engine.currentContextTokens
                messages[idx].contextMaxTokens = tel.contextMaxTokens > 0 ? tel.contextMaxTokens : engine.maxContextTokens
                messages[idx].generatedTokens = tel.generatedTokens
                messages[idx].ttftMs = tel.ttftMs
                messages[idx].isStreaming = false
                messages[idx].wasCancelled = engine.statusLine.contains("Cancelled")
                persistCurrentMessages(for: targetSessionID, modelName: model.displayName)
                if !messages[idx].wasCancelled {
                    engine.saveKVSnapshot(to: store.snapshotURL(for: targetSessionID))
                }
            }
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
                                Text(sess.title)
                                    .font(AppType.body)
                                    .foregroundColor(AppColors.onSurface)
                                    .lineLimit(1)
                                Text("\(sess.messages.count) messages"
                                     + (sess.modelName.isEmpty ? "" : " · \(sess.modelName)")
                                     + (store.hasSnapshot(for: sess.id) ? " · KV" : ""))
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
            .navigationTitle("Chat History")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Close") { dismiss() }
                        .foregroundColor(AppColors.onSurfaceVariant)
                }
                ToolbarItem(placement: .primaryAction) {
                    Button("New Chat") {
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
                            Text("System Prompt")
                                .font(AppType.label)
                                .foregroundColor(AppColors.onSurface)
                            TextField("Optional persona or system instruction...", text: $systemPrompt, axis: .vertical)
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
                                options: [("0.0", Float(0.0)), ("0.3", Float(0.3)), ("0.7", Float(0.7))],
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
                                options: [("128", UInt32(128)), ("256", UInt32(256)), ("512", UInt32(512)), ("1024", UInt32(1024))],
                                selection: $maxTokens
                            )
                        }
                        .padding(.horizontal, AppSpacing.s8)
                    }
                }
                .padding(AppSpacing.s16)
            }
            .background(AppColors.bg.ignoresSafeArea())
            .navigationTitle("Generation Settings")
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
