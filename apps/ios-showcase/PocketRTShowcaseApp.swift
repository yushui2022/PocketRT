import SwiftUI
import UniformTypeIdentifiers

@main
struct PocketRTShowcaseApp: App {
    @StateObject private var engine = EngineManager()
    @StateObject private var chatStore = ChatStore()
    @StateObject private var tavernStore = TavernStore()
    @StateObject private var voiceAssistant = VoiceAssistant()
    @StateObject private var apiServer = LocalApiServer()
    @Environment(\.scenePhase) private var scenePhase
    @Environment(\.accessibilityReduceTransparency) private var reduceTransparency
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
                // Clean TopAppBar (per Enterprise spec §3.4): brand + stacked status on left, roomy model picker on right
                HStack(spacing: AppSpacing.s12) {
                    AppBrandLogo(size: 28)
                    VStack(alignment: .leading, spacing: 0) {
                        Text("PocketRT")
                            .font(AppType.title)
                            .foregroundColor(AppColors.onSurface)
                            .lineLimit(1)
                        Text(String(format: "v%@ · %.1f MB", String(cString: prt_version_string()), engine.dirtyRamMB))
                            .font(Font.system(size: 11, weight: .medium).monospacedDigit())
                            .foregroundColor(engine.dirtyRamMB < engine.budgetMB ? AppColors.onSurfaceVariant : AppColors.error)
                            .lineLimit(1)
                    }
                    .layoutPriority(1)

                    Spacer(minLength: AppSpacing.s8)

                    Button {
                        showModelsSheet = true
                    } label: {
                        HStack(spacing: AppSpacing.s4) {
                            Text(engine.selectedModel?.displayName ?? "选择模型")
                                .font(AppType.label)
                                .lineLimit(1)
                                .truncationMode(.tail)
                            Image(systemName: "chevron.down")
                                .font(.system(size: 10, weight: .medium))
                        }
                        .foregroundColor(AppColors.onSurface)
                        .padding(.horizontal, AppSpacing.s12)
                        .frame(minHeight: 36)
                        .background(AppColors.bg)
                        .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
                        .overlay(
                            RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous)
                                .stroke(AppColors.outlineStrong, lineWidth: 1)
                        )
                    }
                }
                .padding(.horizontal, AppSpacing.s16)
                .padding(.vertical, AppSpacing.s8)
                .background {
                    if reduceTransparency {
                        AppColors.surface
                    } else {
                        AppColors.surface.opacity(0.78).background(.ultraThinMaterial)
                    }
                }

                AppDivider()

                TabView(selection: $selectedTab) {
                    ChatView(selectedAppTab: $selectedTab)
                        .tabItem { Label("对话", systemImage: "bubble.left.and.bubble.right") }
                        .tag(0)
                    TavernView(selectedAppTab: $selectedTab)
                        .tabItem { Label("酒馆", systemImage: "theatermasks") }
                        .tag(1)
                    RooflineBenchView()
                        .tabItem { Label("性能", systemImage: "gauge.medium") }
                        .tag(2)
                    ReceiptExtractorView()
                        .tabItem { Label("提取", systemImage: "doc.text") }
                        .tag(3)
                    CameraHUDView()
                        .tabItem { Label("视觉", systemImage: "camera") }
                        .tag(4)
                }
                .tint(AppColors.primary)
            }
            .background(AppColors.bg.ignoresSafeArea())
            .preferredColorScheme(.light)
            .environmentObject(engine)
            .environmentObject(chatStore)
            .environmentObject(tavernStore)
            .environmentObject(voiceAssistant)
            .environmentObject(apiServer)
            .onAppear {
                apiServer.attach(engine: engine)
            }
            .sheet(isPresented: $showModelsSheet) {
                ModelPickerSheet()
                    .environmentObject(engine)
            }
            .onChange(of: scenePhase) { phase in
                engine.notifyForeground(phase == .active)
            }
        }
    }
}

struct ModelPickerSheet: View {
    @EnvironmentObject var engine: EngineManager
    @Environment(\.dismiss) private var dismiss
    @State private var showImporter = false

    var body: some View {
        NavigationStack {
            Group {
                if engine.models.isEmpty {
                    AppEmptyState(
                        title: "尚未发现本地模型",
                        message: "从「文件」导入本地 .gguf 模型，或使用 Simulator 脚本挂载本地缓存目录即可离线推理。",
                        actionTitle: "导入 .gguf 模型",
                        action: { showImporter = true }
                    )
                    .frame(maxHeight: .infinity)
                    .background(AppColors.bg)
                } else {
                    List {
                        Section("本地 GGUF 模型（只读 mmap 零脏页）") {
                            ForEach(engine.models) { m in
                                Button {
                                    engine.selectedModel = m
                                    dismiss()
                                } label: {
                                    HStack(spacing: AppSpacing.s12) {
                                        VStack(alignment: .leading, spacing: AppSpacing.s4) {
                                            HStack(spacing: AppSpacing.s8) {
                                                Text(m.displayName)
                                                    .font(AppType.body)
                                                    .foregroundColor(AppColors.onSurface)
                                                if m.isMultimodal {
                                                    AppTag(text: "多模态", fg: AppColors.success, bg: AppColors.successContainer)
                                                }
                                                if m.hasANE {
                                                    AppTag(text: "ANE", fg: AppColors.primary, bg: AppColors.primaryContainer)
                                                }
                                            }
                                            Text(String(format: "%@ · %@ · %.0f MB mmap", m.badge, EngineManager.quantTag(from: m.modelURL), m.sizeMB))
                                                .font(Font.system(size: 12, weight: .regular).monospacedDigit())
                                                .foregroundColor(AppColors.onSurfaceVariant)
                                        }
                                        Spacer()
                                        if engine.selectedModel?.id == m.id {
                                            Image(systemName: "checkmark")
                                                .font(.system(size: 14, weight: .semibold))
                                                .foregroundColor(AppColors.primary)
                                        }
                                    }
                                    .frame(minHeight: 48)
                                }
                                .listRowBackground(AppColors.surface)
                            }
                        }

                        Section {
                            Button {
                                showImporter = true
                            } label: {
                                Label("从「文件」导入本地 .gguf 模型", systemImage: "folder.badge.plus")
                                    .font(AppType.label)
                                    .foregroundColor(AppColors.primary)
                            }
                            .listRowBackground(AppColors.surface)
                        }
                    }
                    .scrollContentBackground(.hidden)
                    .background(AppColors.bg)
                }
            }
            .navigationTitle("本地模型")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button("完成") { dismiss() }
                        .foregroundColor(AppColors.primary)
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
