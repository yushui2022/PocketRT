import SwiftUI
import AVFoundation
import PhotosUI
import UIKit

final class LiveCameraController: NSObject, ObservableObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    let session = AVCaptureSession()
    private let videoQueue = DispatchQueue(label: "org.pocketrt.camera.nv12", qos: .userInteractive)
    private let frameLock = NSLock()
    private var latestBuffer: CVPixelBuffer?
    @Published var isAuthorized = false
    @Published var isRunning = false
    @Published var hasHardwareCamera = false

    func start() {
        #if targetEnvironment(simulator)
        hasHardwareCamera = false
        isAuthorized = false
        return
        #else
        hasHardwareCamera = (AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back) != nil)
        guard hasHardwareCamera else {
            isAuthorized = false
            return
        }
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized:
            isAuthorized = true
            configureAndRun()
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .video) { granted in
                DispatchQueue.main.async {
                    self.isAuthorized = granted
                    if granted { self.configureAndRun() }
                }
            }
        default:
            isAuthorized = false
        }
        #endif
    }

    func stop() {
        videoQueue.async {
            if self.session.isRunning {
                self.session.stopRunning()
                DispatchQueue.main.async { self.isRunning = false }
            }
        }
    }

    func snapshotPixelBuffer() -> CVPixelBuffer? {
        frameLock.lock()
        defer { frameLock.unlock() }
        return latestBuffer
    }

    private func configureAndRun() {
        videoQueue.async {
            if self.session.inputs.isEmpty {
                self.session.beginConfiguration()
                self.session.sessionPreset = .hd1280x720
                if let dev = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back),
                   let input = try? AVCaptureDeviceInput(device: dev),
                   self.session.canAddInput(input) {
                    self.session.addInput(input)
                }
                let output = AVCaptureVideoDataOutput()
                output.videoSettings = [
                    kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
                ]
                output.alwaysDiscardsLateVideoFrames = true
                output.setSampleBufferDelegate(self, queue: self.videoQueue)
                if self.session.canAddOutput(output) {
                    self.session.addOutput(output)
                }
                self.session.commitConfiguration()
            }
            if !self.session.isRunning {
                self.session.startRunning()
                DispatchQueue.main.async { self.isRunning = true }
            }
        }
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        guard let pb = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        frameLock.lock()
        latestBuffer = pb
        frameLock.unlock()
    }
}

struct CameraPreviewLayer: UIViewRepresentable {
    let session: AVCaptureSession
    func makeUIView(context: Context) -> PreviewUIView {
        let v = PreviewUIView()
        v.previewLayer.session = session
        v.previewLayer.videoGravity = .resizeAspectFill
        return v
    }
    func updateUIView(_ uiView: PreviewUIView, context: Context) {}

    final class PreviewUIView: UIView {
        override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }
        var previewLayer: AVCaptureVideoPreviewLayer { layer as! AVCaptureVideoPreviewLayer }
    }
}

private enum VisionSourceTab: Int, CaseIterable {
    case receipt = 0
    case spec = 1
    case album = 2

    var title: String {
        switch self {
        case .receipt: return "消费小票"
        case .spec:    return "芯片规格卡"
        case .album:   return "本地相册"
        }
    }
}

struct CameraHUDView: View {
    @EnvironmentObject var engine: EngineManager
    @Environment(\.accessibilityReduceTransparency) private var reduceTransparency
    @StateObject private var camera = LiveCameraController()
    @State private var useOfflineWorkbench = true
    @State private var sourceTab: VisionSourceTab = .receipt
    @State private var selectedPhotoItem: PhotosPickerItem?
    @State private var workbenchImage: UIImage = AppOfflineSampleImage.cafeReceipt.render()
    @State private var promptText = AppOfflineSampleImage.cafeReceipt.defaultQuestion
    @State private var lastPrompt = ""
    @State private var lastOutput = ""
    @State private var copied = false

    private var showingLiveCamera: Bool {
        camera.isAuthorized && camera.hasHardwareCamera && !useOfflineWorkbench
    }

    private var activeModelIsVLM: Bool {
        engine.selectedModel?.isMultimodal ?? false
    }

    private var vlmModels: [LocalModelEntry] {
        engine.models.filter { $0.isMultimodal }
    }

    var body: some View {
        Group {
            if showingLiveCamera {
                liveCameraView
            } else {
                offlineVisionWorkbench
            }
        }
        .onAppear {
            camera.start()
            #if !targetEnvironment(simulator)
            if camera.isAuthorized && camera.hasHardwareCamera {
                useOfflineWorkbench = false
            }
            #endif
        }
        .onDisappear { camera.stop() }
        .onChange(of: selectedPhotoItem) { item in
            Task {
                if let data = try? await item?.loadTransferable(type: Data.self),
                   let img = UIImage(data: data) {
                    sourceTab = .album
                    workbenchImage = img
                    promptText = "请识别并总结这张图片中的关键信息。"
                }
            }
        }
    }

    private var offlineVisionWorkbench: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: AppSpacing.s24) {
                // Editorial Header
                HStack(alignment: .bottom) {
                    VStack(alignment: .leading, spacing: 4) {
                        Text(camera.hasHardwareCamera ? "NV12 LIVE · OFFLINE VIT" : "SIMULATOR · OFFLINE VIT WORKBENCH")
                            .font(AppType.micro)
                            .foregroundColor(AppColors.muted)
                        Text("多模态视觉")
                            .font(AppType.editorial)
                            .foregroundColor(AppColors.onSurface)
                    }
                    Spacer()
                    if camera.hasHardwareCamera && camera.isAuthorized {
                        Button("切回相机") {
                            useOfflineWorkbench = false
                        }
                        .font(AppType.label)
                        .foregroundColor(AppColors.primary)
                    }
                }

                // Hairline 3-Column Live Telemetry Strip
                AppStatStrip(items: [
                    AppStatStripItem(
                        label: "视觉编码 ViT",
                        value: engine.lastTelemetry.visionEncodeMs > 0.1
                            ? String(format: "%.0f ms", engine.lastTelemetry.visionEncodeMs)
                            : "待测",
                        valueColor: engine.lastTelemetry.visionEncodeMs > 0.1 ? AppColors.primary : AppColors.onSurfaceVariant
                    ),
                    AppStatStripItem(
                        label: "解码速度",
                        value: engine.lastTelemetry.effectiveTokPerSec > 0.1
                            ? String(format: "%.1f t/s", engine.lastTelemetry.effectiveTokPerSec)
                            : "—",
                        valueColor: AppColors.onSurface
                    ),
                    AppStatStripItem(
                        label: "当前脏内存",
                        value: String(format: "%.0f MB", engine.dirtyRamMB),
                        valueColor: engine.dirtyRamMB < engine.budgetMB ? AppColors.success : AppColors.error
                    )
                ])

                // Quiet Left-Rule Warning when text-only model is active
                if !activeModelIsVLM {
                    HStack(spacing: AppSpacing.s12) {
                        VStack(alignment: .leading, spacing: 2) {
                            Text("当前为纯文本模型")
                                .font(AppType.label)
                                .foregroundColor(AppColors.warning)
                            Text(vlmModels.isEmpty ? "请先导入带 mmproj.gguf 的多模态模型。" : "切至多模态模型即可离线识图。")
                                .font(AppType.caption)
                                .foregroundColor(AppColors.onSurfaceVariant)
                        }
                        Spacer()
                        if let firstVLM = vlmModels.first {
                            Button("切到 \(firstVLM.displayName)") {
                                engine.selectedModel = firstVLM
                            }
                            .font(AppType.caption)
                            .foregroundColor(AppColors.primary)
                        }
                    }
                    .padding(.horizontal, AppSpacing.s12)
                    .padding(.vertical, 10)
                    .background(AppColors.surface)
                    .overlay(alignment: .leading) {
                        Rectangle().fill(AppColors.warning).frame(width: 2.5)
                    }
                    .overlay(
                        RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous)
                            .stroke(AppColors.outline, lineWidth: 1)
                    )
                }

                // Editorial Underline Sample Switcher + Clean Gallery Frame
                VStack(alignment: .leading, spacing: AppSpacing.s12) {
                    AppUnderlineTabs(
                        items: VisionSourceTab.allCases.map { ($0.title, $0) },
                        selection: $sourceTab
                    ) { next in
                        if next == .receipt {
                            workbenchImage = AppOfflineSampleImage.cafeReceipt.render()
                            promptText = AppOfflineSampleImage.cafeReceipt.defaultQuestion
                        } else if next == .spec {
                            workbenchImage = AppOfflineSampleImage.hardwareSpec.render()
                            promptText = AppOfflineSampleImage.hardwareSpec.defaultQuestion
                        }
                    }

                    AppCard(padding: 0) {
                        VStack(alignment: .leading, spacing: 0) {
                            ZStack(alignment: .bottomTrailing) {
                                Image(uiImage: workbenchImage)
                                    .resizable()
                                    .scaledToFit()
                                    .frame(maxWidth: .infinity)
                                    .frame(height: 232)
                                    .padding(.vertical, AppSpacing.s12)
                                    .background(AppColors.bg.opacity(0.65))

                                PhotosPicker(selection: $selectedPhotoItem, matching: .images) {
                                    HStack(spacing: 4) {
                                        Image(systemName: "photo")
                                            .font(.system(size: 11, weight: .medium))
                                        Text("换图")
                                            .font(AppType.caption)
                                    }
                                    .foregroundColor(AppColors.onSurface)
                                    .padding(.horizontal, 10)
                                    .frame(height: 28)
                                    .background(AppColors.surface)
                                    .clipShape(RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous))
                                    .overlay(
                                        RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous)
                                            .stroke(AppColors.outlineStrong, lineWidth: 1)
                                    )
                                }
                                .padding(AppSpacing.s12)
                            }

                            AppDivider()

                            TextField("输入对这张图片的问题...", text: $promptText, axis: .vertical)
                                .font(AppType.body)
                                .foregroundColor(AppColors.onSurface)
                                .lineSpacing(3)
                                .lineLimit(2...4)
                                .padding(AppSpacing.s16)
                        }
                    }

                    // ONE Obsidian-Black Primary CTA + Quiet Hairline JSON Action
                    HStack(spacing: AppSpacing.s8) {
                        if engine.isRunning {
                            Button("停止生成") { engine.cancelActive() }
                                .buttonStyle(AppButtonStyle(.outlined, fullWidth: true))
                                .foregroundColor(AppColors.error)
                        } else {
                            Button("识图问答") {
                                let q = promptText.trimmingCharacters(in: .whitespacesAndNewlines)
                                let ask = q.isEmpty ? "简要描述这张图片的内容。" : q
                                lastPrompt = ask
                                lastOutput = ""
                                Task {
                                    let res = await engine.runInference(
                                        image: workbenchImage,
                                        prompt: ask,
                                        jsonSchema: nil,
                                        maxTokens: 128
                                    )
                                    lastOutput = res.text
                                }
                            }
                            .buttonStyle(AppButtonStyle(activeModelIsVLM ? .filled : .tonal, fullWidth: true))
                            .disabled(!activeModelIsVLM || engine.isLoadingModel)

                            Button("提取 JSON") {
                                let schema = #"{"type":"object","properties":{"merchant":{"type":"string","maxLength":32},"total":{"type":"number","minimum":0},"currency":{"enum":["CNY","USD"]}},"required":["merchant","total","currency"],"additionalProperties":false}"#
                                lastPrompt = "提取小票 JSON"
                                lastOutput = ""
                                Task {
                                    let res = await engine.runInference(
                                        image: workbenchImage,
                                        prompt: "识别图片中的商户名、总金额与币种，按 JSON 输出。",
                                        jsonSchema: schema,
                                        maxTokens: 96
                                    )
                                    lastOutput = res.text
                                }
                            }
                            .buttonStyle(AppButtonStyle(.outlined))
                            .disabled(!activeModelIsVLM || engine.isLoadingModel)
                            .opacity(activeModelIsVLM ? 1.0 : 0.45)
                        }
                    }
                }

                // Output Panel
                if !engine.streamedText.isEmpty || !lastOutput.isEmpty || engine.isRunning {
                    let display = engine.isRunning ? (engine.streamedText.isEmpty ? "正在编码图像特征（ViT）..." : engine.streamedText + " ▍") : (lastOutput.isEmpty ? engine.streamedText : lastOutput)
                    AppCard(topAccent: AppColors.primary) {
                        VStack(alignment: .leading, spacing: AppSpacing.s12) {
                            HStack {
                                Text((engine.selectedModel?.displayName ?? "VLM").uppercased())
                                    .font(AppType.micro)
                                    .foregroundColor(AppColors.muted)
                                Spacer()
                                if !display.isEmpty && !engine.isRunning {
                                    Button(copied ? "已复制" : "复制") {
                                        UIPasteboard.general.string = display
                                        copied = true
                                        DispatchQueue.main.asyncAfter(deadline: .now() + 1.4) { copied = false }
                                    }
                                    .font(AppType.caption)
                                    .foregroundColor(copied ? AppColors.success : AppColors.onSurfaceVariant)
                                }
                            }
                            AppDivider()
                            Text(display)
                                .font(AppType.body)
                                .foregroundColor(AppColors.onSurface)
                                .lineSpacing(4)
                                .textSelection(.enabled)
                        }
                    }
                }
            }
            .padding(.horizontal, AppSpacing.s16)
            .padding(.top, AppSpacing.s16)
            .padding(.bottom, 84)
        }
        .background(AppColors.bg.ignoresSafeArea())
    }

    private var liveCameraView: some View {
        ZStack {
            CameraPreviewLayer(session: camera.session)
                .ignoresSafeArea(edges: .top)

            VStack(spacing: AppSpacing.s12) {
                telemetryHeader
                Spacer()
                if !engine.streamedText.isEmpty || engine.isRunning {
                    responsePanel
                }
                inputDeck
            }
            .padding(.horizontal, AppSpacing.s16)
            .padding(.vertical, AppSpacing.s12)
        }
    }

    private var telemetryHeader: some View {
        HStack(spacing: AppSpacing.s8) {
            AppTag(
                text: String(format: "RAM %.0fM", engine.dirtyRamMB),
                fg: engine.dirtyRamMB < engine.budgetMB ? AppColors.onSurface : AppColors.error,
                bg: AppColors.surface.opacity(0.92)
            )
            AppTag(
                text: String(format: "ViT %.0f ms", engine.lastTelemetry.visionEncodeMs),
                fg: AppColors.onSurface,
                bg: AppColors.surface.opacity(0.92)
            )
            Spacer()
            Button {
                useOfflineWorkbench = true
            } label: {
                AppTag(text: "离线样本", fg: AppColors.primary, bg: AppColors.surface.opacity(0.92))
            }
        }
    }

    private var responsePanel: some View {
        VStack(alignment: .leading, spacing: AppSpacing.s8) {
            HStack(spacing: AppSpacing.s8) {
                Text((engine.selectedModel?.displayName ?? "VLM").uppercased())
                    .font(AppType.micro)
                    .foregroundColor(AppColors.muted)
                Spacer()
                if !engine.streamedText.isEmpty && !engine.isRunning {
                    Button(copied ? "已复制" : "复制") {
                        UIPasteboard.general.string = engine.streamedText
                        copied = true
                        DispatchQueue.main.asyncAfter(deadline: .now() + 1.4) { copied = false }
                    }
                    .font(AppType.caption)
                    .foregroundColor(copied ? AppColors.success : AppColors.onSurfaceVariant)
                }
            }
            ScrollView {
                Text(engine.streamedText.isEmpty ? "正在编码实时 NV12 画面..." : (engine.isRunning ? engine.streamedText + " ▍" : engine.streamedText))
                    .font(AppType.body)
                    .foregroundColor(AppColors.onSurface)
                    .lineSpacing(3)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
            .frame(maxHeight: 160)
        }
        .padding(AppSpacing.s16)
        .background {
            if reduceTransparency {
                AppColors.surface
            } else {
                AppColors.surface.opacity(0.88).background(.ultraThinMaterial)
            }
        }
        .clipShape(RoundedRectangle(cornerRadius: AppRadius.card, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: AppRadius.card, style: .continuous)
                .stroke(AppColors.outlineStrong, lineWidth: 1)
        )
    }

    private var inputDeck: some View {
        HStack(spacing: AppSpacing.s8) {
            TextField("对实时画面提问...", text: $promptText)
                .font(AppType.body)
                .foregroundColor(AppColors.onSurface)
                .padding(.horizontal, AppSpacing.s12)
                .frame(minHeight: 46)
                .background(AppColors.surface.opacity(0.94))
                .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous)
                        .stroke(AppColors.outlineStrong, lineWidth: 1)
                )

            if engine.isRunning {
                Button("停止") { engine.cancelActive() }
                    .buttonStyle(AppButtonStyle(.outlined))
                    .foregroundColor(AppColors.error)
            } else {
                Button("抓帧识别") {
                    guard let pb = camera.snapshotPixelBuffer() else { return }
                    let q = promptText.trimmingCharacters(in: .whitespacesAndNewlines)
                    let ask = q.isEmpty ? "简要描述当前画面内容。" : q
                    lastPrompt = ask
                    promptText = ""
                    Task {
                        _ = await engine.runInference(
                            image: nil,
                            pixelBuffer: pb,
                            prompt: ask,
                            jsonSchema: nil,
                            maxTokens: 96
                        )
                    }
                }
                .buttonStyle(AppButtonStyle(.filled))
                .disabled(engine.isLoadingModel)
            }
        }
    }
}
