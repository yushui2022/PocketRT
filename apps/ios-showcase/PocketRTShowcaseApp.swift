import SwiftUI
import UniformTypeIdentifiers

@main
struct PocketRTShowcaseApp: App {
    @StateObject private var engine = EngineManager()
    @StateObject private var chatStore = ChatStore()
    @StateObject private var tavernStore = TavernStore()
    @StateObject private var kbStore = KnowledgeBaseStore()
    @StateObject private var downloader = ModelDownloadManager()
    @StateObject private var voiceAssistant = VoiceAssistant()
    @StateObject private var apiServer = LocalApiServer()
    @StateObject private var theme = MSThemeStore()
    @Environment(\.scenePhase) private var scenePhase
    @State private var showModelsSheet = false
    @State private var selectedTab: Int = {
        let args = ProcessInfo.processInfo.arguments
        if let idx = args.firstIndex(of: "--tab"), idx + 1 < args.count, let t = Int(args[idx + 1]), (0...4).contains(t) {
            return t
        }
        return 0
    }()

    var body: some Scene {
        WindowGroup {
            VStack(spacing: 0) {
                // Moltskin-style Precision Top Bar: Brand + Version Badge + Live Memory + Model Switcher
                HStack(spacing: 10) {
                    AppBrandLogo(size: 28)

                    VStack(alignment: .leading, spacing: 2) {
                        HStack(spacing: 6) {
                            Text("PocketRT")
                                .font(Font.system(size: 16.5, weight: .bold))
                                .foregroundColor(AppColors.onSurface)
                                .lineLimit(1)
                            MSBadge(text: "v\(String(cString: prt_version_string()))", tone: .neutral)
                        }
                        HStack(spacing: 5) {
                            Circle()
                                .fill(engine.dirtyRamMB < engine.budgetMB ? AppColors.success : AppColors.error)
                                .frame(width: 6, height: 6)
                            Text(String(format: "Dirty %.1fM · 离线", engine.dirtyRamMB))
                                .font(AppType.micro)
                                .foregroundColor(AppColors.muted)
                                .lineLimit(1)
                        }
                    }
                    .layoutPriority(1)

                    Spacer(minLength: 6)

                    Button {
                        showModelsSheet = true
                    } label: {
                        HStack(spacing: 6) {
                            Image(systemName: (engine.selectedModel?.isMultimodal ?? false) ? "eye" : "cpu")
                                .font(.system(size: 11, weight: .semibold))
                                .foregroundColor(AppColors.onSurfaceVariant)
                            Text(engine.selectedModel?.displayName ?? "选择模型")
                                .font(Font.system(size: 12, weight: .medium))
                                .foregroundColor(AppColors.onSurface)
                                .lineLimit(1)
                                .truncationMode(.tail)
                            Image(systemName: "chevron.down")
                                .font(.system(size: 9, weight: .semibold))
                                .foregroundColor(AppColors.muted)
                        }
                        .padding(.horizontal, 10)
                        .frame(height: 32)
                        .background(AppColors.surfaceSubtle)
                        .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
                        .overlay(
                            RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous)
                                .stroke(AppColors.outline, lineWidth: 1)
                        )
                    }
                    .buttonStyle(.plain)
                }
                .padding(.horizontal, AppSpacing.s16)
                .padding(.vertical, 9)
                .background(AppColors.surface)

                MSDivider(strong: true)

                TabView(selection: $selectedTab) {
                    ChatView(selectedAppTab: $selectedTab)
                        .tabItem { Label("对话", systemImage: "bubble.left.and.bubble.right") }
                        .tag(0)
                    TavernView(selectedAppTab: $selectedTab)
                        .tabItem { Label("酒馆", systemImage: "book.closed") }
                        .tag(1)
                    RooflineBenchView()
                        .tabItem { Label("性能", systemImage: "gauge.with.needle") }
                        .tag(2)
                    ReceiptExtractorView()
                        .tabItem { Label("提取", systemImage: "doc.plaintext") }
                        .tag(3)
                    CameraHUDView()
                        .tabItem { Label("视觉", systemImage: "viewfinder") }
                        .tag(4)
                }
                .tint(theme.accent.primaryBg)
            }
            .background(AppColors.bg.ignoresSafeArea())
            .preferredColorScheme(.light)
            .environmentObject(engine)
            .environmentObject(chatStore)
            .environmentObject(tavernStore)
            .environmentObject(kbStore)
            .environmentObject(downloader)
            .environmentObject(voiceAssistant)
            .environmentObject(apiServer)
            .environmentObject(theme)
            .onAppear {
                apiServer.attach(engine: engine)
                if ProcessInfo.processInfo.arguments.contains("--open-models") {
                    showModelsSheet = true
                }
            }
            .sheet(isPresented: $showModelsSheet) {
                ModelPickerSheet()
                    .environmentObject(engine)
                    .environmentObject(downloader)
                    .environmentObject(theme)
            }
            .onChange(of: scenePhase) { phase in
                engine.notifyForeground(phase == .active)
            }
        }
    }
}

private enum ModelFilterTab: String, CaseIterable {
    case all = "全部"
    case vlm = "多模态"
    case text = "纯文本"
}

private enum ModelHubSection: Int, CaseIterable {
    case local = 0
    case download = 1
}

struct ModelPickerSheet: View {
    @EnvironmentObject var engine: EngineManager
    @EnvironmentObject var downloader: ModelDownloadManager
    @EnvironmentObject var theme: MSThemeStore
    @Environment(\.dismiss) private var dismiss
    @State private var hubSection: ModelHubSection = .local
    @State private var showImporter = false
    @State private var filter: ModelFilterTab = .all
    @State private var searchText: String = ""

    private var filteredModels: [LocalModelEntry] {
        engine.models.filter { m in
            let tabOK: Bool = {
                switch filter {
                case .all:  return true
                case .vlm:  return m.isMultimodal
                case .text: return !m.isMultimodal
                }
            }()
            guard tabOK else { return false }
            let q = searchText.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            if q.isEmpty { return true }
            return m.displayName.lowercased().contains(q) || m.badge.lowercased().contains(q)
        }
    }

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: AppSpacing.s16) {
                    MSSegmentedControl(
                        items: [
                            ("本地模型 (\(engine.models.count))", ModelHubSection.local),
                            ("在线下载 (\(CuratedModelDownloadItem.catalog.count))", ModelHubSection.download)
                        ],
                        selection: $hubSection
                    )

                    if hubSection == .local {
                        localModelsPanel
                    } else {
                        onlineDownloadPanel
                    }

                    // Moltskin-style Runtime Accent Preset Panel (exact `data-accent` parity)
                    MSPanel(
                        title: "界面强调色",
                        subtitle: "即时切换主按钮与导航高亮（始终保持清晰企业浅色）",
                        icon: "paintpalette",
                        contentPadding: 14
                    ) {
                        HStack(spacing: 8) {
                            ForEach(MSAccentPreset.allCases) { preset in
                                let isSel = (theme.accent == preset)
                                Button {
                                    withAnimation(.easeOut(duration: 0.15)) {
                                        theme.accent = preset
                                    }
                                } label: {
                                    VStack(spacing: 5) {
                                        Circle()
                                            .fill(preset.primaryBg)
                                            .frame(width: 20, height: 20)
                                            .overlay(
                                                Circle()
                                                    .stroke(AppColors.surface, lineWidth: isSel ? 2 : 0)
                                                    .padding(2)
                                            )
                                        Text(preset.title)
                                            .font(Font.system(size: 11, weight: isSel ? .semibold : .regular))
                                            .foregroundColor(isSel ? AppColors.onSurface : AppColors.muted)
                                    }
                                    .frame(maxWidth: .infinity)
                                    .padding(.vertical, 8)
                                    .background(isSel ? preset.softBg : AppColors.surfaceSubtle)
                                    .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
                                    .overlay(
                                        RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous)
                                            .stroke(isSel ? preset.softBorder : AppColors.outlineSoft, lineWidth: 1)
                                    )
                                }
                                .buttonStyle(.plain)
                            }
                        }
                    }
                }
                .padding(AppSpacing.s16)
            }
            .background(AppColors.bg.ignoresSafeArea())
            .navigationTitle("模型与外观")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button("完成") { dismiss() }
                        .foregroundColor(AppColors.onSurface)
                }
            }
            .fileImporter(isPresented: $showImporter, allowedContentTypes: [.data, .item]) { res in
                if case let .success(url) = res {
                    engine.importModelFile(from: url)
                }
            }
        }
        .preferredColorScheme(.light)
    }

    private var localModelsPanel: some View {
        MSPanel(
            title: "本地 GGUF 模型库",
            subtitle: "MAP_SHARED 只读映射，零脏页驻留",
            icon: "cpu",
            contentPadding: 0
        ) {
            MSButton(title: "导入", icon: "folder.badge.plus", variant: .secondary, size: .xs) {
                showImporter = true
            }
        } content: {
            VStack(spacing: 0) {
                MSFilterTabBar(
                    items: [
                        MSFilterTabItem(value: .all, title: "全部", count: engine.models.count),
                        MSFilterTabItem(value: .vlm, title: "多模态", count: engine.models.filter(\.isMultimodal).count),
                        MSFilterTabItem(value: .text, title: "纯文本", count: engine.models.filter { !$0.isMultimodal }.count)
                    ],
                    selection: $filter
                )
                .padding(.horizontal, 14)
                .padding(.top, 6)

                MSSearchField(placeholder: "搜索模型名称或量化格式...", text: $searchText)
                    .padding(.horizontal, 14)
                    .padding(.vertical, 10)

                MSDivider()

                if filteredModels.isEmpty {
                    MSEmptyState(
                        icon: "tray",
                        title: engine.models.isEmpty ? "尚未发现本地模型" : "没有匹配的模型",
                        message: engine.models.isEmpty
                            ? "可切至「在线下载」一键拉取精选模型，或从「文件」导入本地 .gguf。"
                            : "请清空搜索关键词或切换筛选标签。",
                        actionTitle: engine.models.isEmpty ? "去在线下载" : nil,
                        action: engine.models.isEmpty ? { hubSection = .download } : nil
                    )
                } else {
                    ForEach(Array(filteredModels.enumerated()), id: \.element.id) { idx, m in
                        let isSelected = (engine.selectedModel?.id == m.id)
                        let badges: [(String, MSTone)] = {
                            var b: [(String, MSTone)] = [
                                (EngineManager.quantTag(from: m.modelURL), .neutral),
                                (String(format: "%.0f MB", m.sizeMB), .neutral)
                            ]
                            if m.isMultimodal { b.insert(("VLM", .accent), at: 0) }
                            if m.hasANE { b.append(("ANE", .ok)) }
                            return b
                        }()

                        MSDataRow(
                            icon: m.isMultimodal ? "eye" : "cpu",
                            iconTone: isSelected ? .ok : .neutral,
                            title: m.displayName,
                            subtitle: m.badge,
                            badges: badges,
                            showDivider: idx < filteredModels.count - 1
                        ) {
                            if isSelected {
                                MSBadge(text: "已加载", tone: .ok, dot: true)
                            } else {
                                MSButton(
                                    title: "切换",
                                    variant: .primary,
                                    size: .xs
                                ) {
                                    engine.selectedModel = m
                                    dismiss()
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    private var onlineDownloadPanel: some View {
        VStack(alignment: .leading, spacing: 12) {
            if let activeID = downloader.activeItemID,
               let activeItem = CuratedModelDownloadItem.catalog.first(where: { $0.id == activeID }) {
                MSPanel(
                    title: "正在下载 · \(activeItem.displayName)",
                    subtitle: downloader.statusText,
                    icon: "arrow.down.circle",
                    iconTone: .accent,
                    contentPadding: 14
                ) {
                    MSButton(title: "取消", variant: .danger, size: .xs) {
                        downloader.cancelDownload()
                    }
                } content: {
                    VStack(alignment: .leading, spacing: 6) {
                        ProgressView(value: downloader.progress)
                            .tint(AppColors.chartPrimary)
                        Text(String(format: "进度 %.0f%% · 完成后自动写入 Documents/ 并可离线运行", downloader.progress * 100))
                            .font(AppType.micro)
                            .foregroundColor(AppColors.muted)
                    }
                }
            } else if let err = downloader.errorMessage {
                MSBadge(text: err, tone: .danger, icon: "exclamationmark.triangle")
            } else if !downloader.statusText.isEmpty {
                MSBadge(text: downloader.statusText, tone: .ok, dot: true)
            }

            MSPanel(
                title: "精选端侧模型下载中心",
                subtitle: "仅 App 层按需拉取 HuggingFace 权重，核心 C++ 库保持 0 网络符号",
                icon: "icloud.and.arrow.down",
                iconTone: .accent,
                contentPadding: 0
            ) {
                VStack(spacing: 0) {
                    ForEach(Array(CuratedModelDownloadItem.catalog.enumerated()), id: \.element.id) { idx, item in
                        let installed = downloader.isInstalled(item)
                        let isBusy = (downloader.activeItemID == item.id)
                        let badges: [(String, MSTone)] = [
                            (item.deviceTier, item.deviceTier.hasPrefix("4GB") ? .ok : .accent),
                            (item.approxSizeText, .neutral)
                        ] + (item.isMultimodal ? [("VLM", .accent)] : [("Text", .neutral)])

                        MSDataRow(
                            icon: item.isMultimodal ? "eye" : "cpu",
                            iconTone: installed ? .ok : .neutral,
                            title: item.displayName,
                            subtitle: item.summary,
                            statusText: installed ? "已下载" : nil,
                            statusTone: .ok,
                            badges: badges,
                            showDivider: idx < CuratedModelDownloadItem.catalog.count - 1
                        ) {
                            if installed {
                                MSButton(title: "选用", variant: .secondary, size: .xs) {
                                    engine.refreshModels()
                                    if let match = engine.models.first(where: { $0.modelURL.lastPathComponent == item.files.first?.filename }) {
                                        engine.selectedModel = match
                                        dismiss()
                                    }
                                }
                            } else {
                                MSButton(
                                    title: isBusy ? "下载中" : "下载",
                                    icon: "arrow.down.to.line",
                                    variant: .primary,
                                    size: .xs,
                                    isLoading: isBusy,
                                    disabled: downloader.activeItemID != nil && !isBusy
                                ) {
                                    downloader.download(item, engine: engine)
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
