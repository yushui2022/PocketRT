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
            VStack(alignment: .leading, spacing: AppSpacing.s16) {
                MSPageHeader(
                    title: "多模态视觉",
                    subtitle: camera.hasHardwareCamera ? "离线 NV12 相机与图片识图推理" : "离线 ViT 视觉编码与票据结构化"
                ) {
                    MSBadge(
                        text: activeModelIsVLM ? "VLM 就绪" : "纯文本",
                        tone: activeModelIsVLM ? .ok : .warn,
                        dot: true
                    )
                    if camera.hasHardwareCamera && camera.isAuthorized {
                        MSButton(title: "切回相机", icon: "camera", variant: .secondary, size: .xs) {
                            useOfflineWorkbench = false
                        }
                    }
                }

                // Moltskin-style Discrete Quota Strip (reuses MSQuotaBarCard)
                MSQuotaBarCard(items: [
                    MSQuotaItem(
                        label: "视觉编码 ViT",
                        value: engine.lastTelemetry.visionEncodeMs > 0.1
                            ? String(format: "%.0f", engine.lastTelemetry.visionEncodeMs)
                            : "—",
                        denominator: engine.lastTelemetry.visionEncodeMs > 0.1 ? "ms" : "待测",
                        meta: engine.lastTelemetry.usedANE ? "ANE" : "Metal",
                        ratio: engine.lastTelemetry.visionEncodeMs > 0.1 ? min(1.0, engine.lastTelemetry.visionEncodeMs / 500.0) : nil,
                        tone: .accent
                    ),
                    MSQuotaItem(
                        label: "脏内存占用",
                        value: String(format: "%.0f", engine.dirtyRamMB),
                        denominator: String(format: "/ %.0f MB", engine.budgetMB),
                        meta: String(format: "%.0f%%", min(100, (engine.dirtyRamMB / max(1, engine.budgetMB)) * 100)),
                        ratio: min(1.0, engine.dirtyRamMB / max(1.0, engine.budgetMB)),
                        tone: engine.dirtyRamMB < engine.budgetMB ? .ok : .danger
                    )
                ], columns: 2)

                // Structured Warning Banner when text-only model is active
                if !activeModelIsVLM {
                    MSApprovalCard(
                        title: "当前模型不支持视觉编码",
                        subtitle: vlmModels.isEmpty ? "请先在模型库导入带 mmproj.gguf 的多模态模型。" : "一键切换至本地多模态 VLM 即可离线识图。",
                        badgeText: "需要 VLM",
                        badgeTone: .warn,
                        footerNote: "支持 LFM2.5-VL / Qwen3-VL / MiniCPM-V"
                    ) {
                        EmptyView()
                    } footerActions: {
                        if let firstVLM = vlmModels.first {
                            MSButton(title: "切至 \(firstVLM.displayName)", icon: "arrow.triangle.2.circlepath", variant: .primary, size: .xs) {
                                engine.selectedModel = firstVLM
                            }
                        }
                    }
                }

                // Unified Vision Workbench Panel (reuses MSPanel + MSSegmentedControl + MSButton)
                MSPanel(
                    title: "视觉样本与提问",
                    subtitle: "本地图片零上传，直接进入 ViT 编码器",
                    icon: "viewfinder",
                    contentPadding: 0
                ) {
                    PhotosPicker(selection: $selectedPhotoItem, matching: .images) {
                        HStack(spacing: 4) {
                            Image(systemName: "photo")
                                .font(.system(size: 11, weight: .medium))
                            Text("换图")
                                .font(Font.system(size: 11.5, weight: .medium))
                        }
                        .foregroundColor(AppColors.onSurface)
                        .padding(.horizontal, 9)
                        .frame(height: 28)
                        .background(AppColors.surfaceSubtle)
                        .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
                        .overlay(
                            RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous)
                                .stroke(AppColors.outline, lineWidth: 1)
                        )
                    }
                } content: {
                    VStack(alignment: .leading, spacing: 0) {
                        MSSegmentedControl(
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
                        .padding(.horizontal, 14)
                        .padding(.vertical, 10)

                        MSDivider()

                        Image(uiImage: workbenchImage)
                            .resizable()
                            .scaledToFit()
                            .frame(maxWidth: .infinity)
                            .frame(height: 224)
                            .padding(.vertical, 10)
                            .background(AppColors.surfaceSubtle)

                        MSDivider()

                        TextField("输入对这张图片的问题...", text: $promptText, axis: .vertical)
                            .font(AppType.body)
                            .foregroundColor(AppColors.onSurface)
                            .lineSpacing(3)
                            .lineLimit(2...4)
                            .padding(14)

                        MSDivider()

                        HStack(spacing: 8) {
                            if engine.isRunning {
                                MSButton(title: "停止生成", icon: "stop.fill", variant: .danger, size: .md, fullWidth: true) {
                                    engine.cancelActive()
                                }
                            } else {
                                MSButton(
                                    title: "识图问答",
                                    icon: "sparkles",
                                    variant: .primary,
                                    size: .md,
                                    disabled: !activeModelIsVLM || engine.isLoadingModel,
                                    fullWidth: true
                                ) {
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

                                MSButton(
                                    title: "提取 JSON",
                                    icon: "curlybraces",
                                    variant: .secondary,
                                    size: .md,
                                    disabled: !activeModelIsVLM || engine.isLoadingModel
                                ) {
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
                            }
                        }
                        .padding(12)
                        .background(AppColors.surfaceSubtle.opacity(0.6))
                    }
                }

                // Live Execution Trace & VLM Output Panel
                if !engine.streamedText.isEmpty || !lastOutput.isEmpty || engine.isRunning {
                    let display = engine.isRunning ? (engine.streamedText.isEmpty ? "正在编码图像特征（ViT）..." : engine.streamedText + " ▍") : (lastOutput.isEmpty ? engine.streamedText : lastOutput)
                    MSPanel(
                        title: engine.selectedModel?.displayName ?? "多模态推理输出",
                        subtitle: engine.isRunning ? "离线流式生成中" : String(format: "ViT %.0f ms · %.1f tok/s", engine.lastTelemetry.visionEncodeMs, engine.lastTelemetry.effectiveTokPerSec),
                        icon: "text.bubble",
                        iconTone: .accent
                    ) {
                        if !display.isEmpty && !engine.isRunning {
                            MSButton(title: copied ? "已复制" : "复制", icon: copied ? "checkmark" : "doc.on.doc", variant: .ghost, size: .xs) {
                                UIPasteboard.general.string = display
                                copied = true
                                DispatchQueue.main.asyncAfter(deadline: .now() + 1.4) { copied = false }
                            }
                        }
                    } content: {
                        VStack(alignment: .leading, spacing: 10) {
                            MSExecutionTrace(steps: [
                                MSExecutionStep(
                                    title: "图像预处理与 ViT 视觉编码",
                                    status: (engine.isRunning && engine.streamedText.isEmpty) ? .running : .done,
                                    trailing: engine.lastTelemetry.visionEncodeMs > 0.1 ? String(format: "%.0f ms", engine.lastTelemetry.visionEncodeMs) : ""
                                ),
                                MSExecutionStep(
                                    title: "端侧解码生成（0 堆分配）",
                                    status: engine.isRunning ? (engine.streamedText.isEmpty ? .pending : .running) : .done,
                                    trailing: engine.lastTelemetry.effectiveTokPerSec > 0.1 ? String(format: "%.1f t/s", engine.lastTelemetry.effectiveTokPerSec) : ""
                                )
                            ])
                            MSDivider()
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
