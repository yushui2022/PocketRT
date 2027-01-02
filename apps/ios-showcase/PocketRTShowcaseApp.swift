import SwiftUI
import UniformTypeIdentifiers

@main
struct PocketRTShowcaseApp: App {
    @StateObject private var engine = EngineManager()
    @StateObject private var chatStore = ChatStore()
    @StateObject private var tavernStore = TavernStore()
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
            .environmentObject(voiceAssistant)
            .environmentObject(apiServer)
            .environmentObject(theme)
            .onAppear {
                apiServer.attach(engine: engine)
            }
            .sheet(isPresented: $showModelsSheet) {
                ModelPickerSheet()
                    .environmentObject(engine)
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

struct ModelPickerSheet: View {
    @EnvironmentObject var engine: EngineManager
    @EnvironmentObject var theme: MSThemeStore
    @Environment(\.dismiss) private var dismiss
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
                    // Operational Model Catalog Panel (reuses MSFilterTabBar + MSSearchField + MSDataRow)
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
                                        ? "点击右上角「导入」选择本地 .gguf 文件，即可零网络离线推理。"
                                        : "请清空搜索关键词或切换筛选标签。",
                                    actionTitle: engine.models.isEmpty ? "导入 .gguf 模型" : nil,
                                    action: engine.models.isEmpty ? { showImporter = true } : nil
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
                                        iconTone: isSelected ? .accent : .neutral,
                                        title: m.displayName,
                                        subtitle: m.badge,
                                        statusText: isSelected ? "已加载" : nil,
                                        statusTone: .ok,
                                        badges: badges,
                                        showDivider: idx < filteredModels.count - 1
                                    ) {
                                        MSButton(
                                            title: isSelected ? "当前" : "切换",
                                            variant: isSelected ? .secondary : .primary,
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
}
