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
                // Quiet Editorial Top Bar: brand mark + serif wordmark on left, hairline model picker on right
                HStack(spacing: AppSpacing.s12) {
                    AppBrandLogo(size: 28)
                    VStack(alignment: .leading, spacing: 1) {
                        Text("PocketRT")
                            .font(Font.system(size: 18, weight: .semibold, design: .serif))
                            .foregroundColor(AppColors.onSurface)
                            .lineLimit(1)
                        HStack(spacing: 5) {
                            Circle()
                                .fill(engine.dirtyRamMB < engine.budgetMB ? AppColors.success : AppColors.error)
                                .frame(width: 5, height: 5)
                            Text(String(format: "v%@ · %.1f MB", String(cString: prt_version_string()), engine.dirtyRamMB))
                                .font(AppType.micro)
                                .foregroundColor(AppColors.muted)
                                .lineLimit(1)
                        }
                    }
                    .layoutPriority(1)

                    Spacer(minLength: AppSpacing.s8)

                    Button {
                        showModelsSheet = true
                    } label: {
                        HStack(spacing: 6) {
                            Text(engine.selectedModel?.displayName ?? "选择模型")
                                .font(Font.system(size: 12, weight: .medium))
                                .lineLimit(1)
                                .truncationMode(.tail)
                            Image(systemName: "chevron.down")
                                .font(.system(size: 9, weight: .semibold))
                                .foregroundColor(AppColors.muted)
                        }
                        .foregroundColor(AppColors.onSurface)
                        .padding(.horizontal, AppSpacing.s12)
                        .frame(height: 32)
                        .background(AppColors.bg)
                        .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
                        .overlay(
                            RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous)
                                .stroke(AppColors.outlineStrong, lineWidth: 1)
                        )
                    }
                }
                .padding(.horizontal, AppSpacing.s16)
                .padding(.vertical, 10)
                .background(AppColors.surface)

                AppDivider()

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
                .tint(AppColors.inkAction)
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
                    .padding(AppSpacing.s24)
                    .frame(maxHeight: .infinity, alignment: .top)
                    .background(AppColors.bg)
                } else {
                    List {
                        Section {
                            ForEach(engine.models) { m in
                                Button {
                                    engine.selectedModel = m
                                    dismiss()
                                } label: {
                                    HStack(spacing: AppSpacing.s12) {
                                        VStack(alignment: .leading, spacing: 3) {
                                            HStack(spacing: AppSpacing.s8) {
                                                Text(m.displayName)
                                                    .font(AppType.body)
                                                    .foregroundColor(AppColors.onSurface)
                                                if m.isMultimodal {
                                                    AppTag(text: "VLM", fg: AppColors.primary, bg: AppColors.primaryContainer)
                                                }
                                                if m.hasANE {
                                                    AppTag(text: "ANE", fg: AppColors.success, bg: AppColors.successContainer)
                                                }
                                            }
                                            Text(String(format: "%@ · %@ · %.0f MB 只读 mmap", m.badge, EngineManager.quantTag(from: m.modelURL), m.sizeMB))
                                                .font(Font.system(size: 12, weight: .regular).monospacedDigit())
                                                .foregroundColor(AppColors.onSurfaceVariant)
                                        }
                                        Spacer()
                                        if engine.selectedModel?.id == m.id {
                                            Image(systemName: "checkmark")
                                                .font(.system(size: 13, weight: .semibold))
                                                .foregroundColor(AppColors.primary)
                                        }
                                    }
                                    .frame(minHeight: 48)
                                }
                                .listRowBackground(AppColors.surface)
                            }
                        } header: {
                            Text("本地 GGUF 模型（只读 mmap 零脏页）")
                                .font(AppType.caption)
                                .foregroundColor(AppColors.muted)
                        }

                        Section {
                            Button {
                                showImporter = true
                            } label: {
                                Label("从「文件」导入本地 .gguf 模型", systemImage: "folder.badge.plus")
                                    .font(AppType.label)
                                    .foregroundColor(AppColors.onSurface)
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
