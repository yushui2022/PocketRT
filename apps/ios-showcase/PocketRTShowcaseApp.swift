import SwiftUI
import UniformTypeIdentifiers

@main
struct PocketRTShowcaseApp: App {
    @StateObject private var engine = EngineManager()
    @Environment(\.scenePhase) private var scenePhase
    @State private var showModelsSheet = false

    var body: some Scene {
        WindowGroup {
            VStack(spacing: 0) {
                // Sleek persistent top telemetry & model selector bar (zero overlap on all 3 tabs!)
                HStack(spacing: 8) {
                    Circle()
                        .fill(engine.loadedModelID != nil ? Color.mint : Color.orange)
                        .frame(width: 7, height: 7)
                    Text("PocketRT")
                        .font(.system(size: 12, weight: .heavy, design: .monospaced))
                        .foregroundColor(.mint)
                    Text(String(format: "· Dirty %.0f/%.0fM", engine.dirtyRamMB, engine.budgetMB))
                        .font(.system(size: 11, weight: .semibold, design: .monospaced))
                        .foregroundColor(.gray)
                    if engine.mmapWeightMB > 1 {
                        Text(String(format: "mmap %.0fM", engine.mmapWeightMB))
                            .font(.system(size: 10, weight: .medium, design: .monospaced))
                            .foregroundColor(.gray.opacity(0.85))
                    }
                    if engine.maxContextTokens > 0 {
                        Text("\(engine.maxContextTokens / 1024)K·\(engine.activeKVLabel)")
                            .font(.system(size: 10, weight: .bold, design: .monospaced))
                            .padding(.horizontal, 5).padding(.vertical, 2)
                            .background(Color.cyan.opacity(0.18))
                            .foregroundColor(.cyan)
                            .clipShape(Capsule())
                    }
                    Spacer()
                    Button {
                        showModelsSheet = true
                    } label: {
                        HStack(spacing: 4) {
                            Text(engine.selectedModel?.displayName ?? "Select Model")
                                .font(.system(size: 11, weight: .bold, design: .monospaced))
                            Image(systemName: "chevron.down")
                                .font(.system(size: 9, weight: .bold))
                        }
                        .padding(.horizontal, 10).padding(.vertical, 5)
                        .background(Color.white.opacity(0.1))
                        .foregroundColor(.white)
                        .clipShape(Capsule())
                    }
                }
                .padding(.horizontal, 14)
                .padding(.vertical, 8)
                .background(Color(red: 0.04, green: 0.05, blue: 0.07))

                TabView {
                    CameraHUDView()
                        .tabItem { Label("Camera HUD", systemImage: "camera.viewfinder") }
                    ReceiptExtractorView()
                        .tabItem { Label("JSON OCR", systemImage: "doc.text.viewfinder") }
                    RooflineBenchView()
                        .tabItem { Label("Roofline", systemImage: "gauge.with.dots.needle.67percent") }
                }
                .tint(.mint)
            }
            .preferredColorScheme(.dark)
            .environmentObject(engine)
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
            List {
                Section("On-Device Models (Documents/)") {
                    ForEach(engine.models) { m in
                        Button {
                            engine.selectedModel = m
                            dismiss()
                        } label: {
                            HStack {
                                VStack(alignment: .leading, spacing: 3) {
                                    HStack(spacing: 6) {
                                        Text(m.displayName).font(.headline).foregroundColor(.white)
                                        if m.hasANE {
                                            Text("ANE")
                                                .font(.system(size: 9, weight: .heavy, design: .monospaced))
                                                .padding(.horizontal, 5).padding(.vertical, 2)
                                                .background(Color.cyan.opacity(0.25))
                                                .foregroundColor(.cyan)
                                                .clipShape(Capsule())
                                        }
                                    }
                                    Text("\(m.badge) · \(String(format: "%.0f MB", m.sizeMB)) mmap")
                                        .font(.system(size: 11, design: .monospaced))
                                        .foregroundColor(.gray)
                                }
                                Spacer()
                                if engine.selectedModel?.id == m.id {
                                    Image(systemName: "checkmark.circle.fill").foregroundColor(.mint)
                                }
                            }
                        }
                    }
                }
                Section {
                    Button {
                        showImporter = true
                    } label: {
                        Label("Import Local .gguf from Files", systemImage: "folder.badge.plus")
                            .foregroundColor(.mint)
                    }
                }
            }
            .navigationTitle("PocketRT Models")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) { Button("Done") { dismiss() } }
            }
            .fileImporter(isPresented: $showImporter, allowedContentTypes: [.data, .item]) { res in
                if case let .success(url) = res {
                    engine.importModelFile(from: url)
                }
            }
        }
        .preferredColorScheme(.dark)
    }
}
