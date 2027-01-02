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

struct CameraHUDView: View {
    @EnvironmentObject var engine: EngineManager
    @Environment(\.accessibilityReduceTransparency) private var reduceTransparency
    @StateObject private var camera = LiveCameraController()
    @State private var useOfflineWorkbench = true
    @State private var selectedPhotoItem: PhotosPickerItem?
    @State private var workbenchImage: UIImage = AppOfflineSampleImage.cafeReceipt.render()
    @State private var activeSample: AppOfflineSampleImage = .cafeReceipt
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
                    workbenchImage = img
                    promptText = "请详细识别并总结这张图片的关键内容。"
                }
            }
        }
    }

    private var offlineVisionWorkbench: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: AppSpacing.s16) {
                // Header
                HStack(alignment: .top, spacing: AppSpacing.s8) {
                    VStack(alignment: .leading, spacing: AppSpacing.s4) {
                        Text("离线多模态视觉")
                            .font(AppType.headline)
                            .foregroundColor(AppColors.onSurface)
                        Text(camera.hasHardwareCamera
                             ? "支持实时零拷贝 NV12 相机帧与离线样本测试台切换"
                             : "当前环境无实体相机（Simulator），已自动启用高清离线视觉测试台")
                            .font(AppType.caption)
                            .foregroundColor(AppColors.onSurfaceVariant)
                    }
                    Spacer(minLength: AppSpacing.s4)
                    if camera.hasHardwareCamera && camera.isAuthorized {
                        Button("实时相机") {
                            useOfflineWorkbench = false
                        }
                        .buttonStyle(AppButtonStyle(.tonal))
                    } else {
                        AppTag(text: "离线测试台", fg: AppColors.primary, bg: AppColors.primaryContainer)
                    }
                }

                // Live Telemetry Strip
                AppStatStrip(items: [
                    AppStatStripItem(
                        label: "视觉编码 ViT",
                        value: engine.lastTelemetry.visionEncodeMs > 0.1
                            ? String(format: "%.0f ms", engine.lastTelemetry.visionEncodeMs)
                            : "待实测",
                        valueColor: AppColors.primary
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

                // Model VLM readiness hint
                if !activeModelIsVLM {
                    AppCard(padding: AppSpacing.s12) {
                        HStack(spacing: AppSpacing.s12) {
                            VStack(alignment: .leading, spacing: 3) {
                                Text("当前模型不支持识图")
                                    .font(AppType.label)
                                    .foregroundColor(AppColors.warning)
                                Text(vlmModels.isEmpty
                                     ? "请先导入配对的视觉模型与 mmproj.gguf。"
                                     : "切换至已挂载的多模态模型（如 \(vlmModels[0].displayName)）即可离线识图。")
                                    .font(AppType.caption)
                                    .foregroundColor(AppColors.onSurfaceVariant)
                            }
                            Spacer()
                            if let firstVLM = vlmModels.first {
                                Button("切到 \(firstVLM.displayName)") {
                                    engine.selectedModel = firstVLM
                                }
                                .buttonStyle(AppButtonStyle(.tonal))
                            }
                        }
                    }
                }

                // Image Canvas + Quick Sample Switcher
                AppCard {
                    VStack(alignment: .leading, spacing: AppSpacing.s12) {
                        HStack(spacing: AppSpacing.s8) {
                            sampleButton(.cafeReceipt)
                            sampleButton(.hardwareSpec)
                            PhotosPicker(selection: $selectedPhotoItem, matching: .images) {
                                HStack(spacing: 4) {
                                    Image(systemName: "photo")
                                        .font(.system(size: 11, weight: .medium))
                                    Text("相册选图")
                                        .font(AppType.caption)
                                }
                                .foregroundColor(AppColors.onSurface)
                                .padding(.horizontal, AppSpacing.s12)
                                .frame(height: 32)
                                .background(AppColors.bg)
                                .clipShape(RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous))
                                .overlay(
                                    RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous)
                                        .stroke(AppColors.outlineStrong, lineWidth: 1)
                                )
                            }
                        }

                        Image(uiImage: workbenchImage)
                            .resizable()
                            .scaledToFit()
                            .frame(maxWidth: .infinity)
                            .frame(height: 220)
                            .background(AppColors.bg)
                            .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
                            .overlay(
                                RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous)
                                    .stroke(AppColors.outline, lineWidth: 1)
                            )

                        TextField("输入对这张图片的问题...", text: $promptText, axis: .vertical)
                            .font(AppType.body)
                            .foregroundColor(AppColors.onSurface)
                            .lineLimit(1...3)
                            .padding(AppSpacing.s12)
                            .background(AppColors.bg)
                            .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
                            .overlay(
                                RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous)
                                    .stroke(AppColors.outlineStrong, lineWidth: 1)
                            )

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

                                Button("直接提 JSON") {
                                    let schema = #"{"type":"object","properties":{"merchant":{"type":"string","maxLength":32},"total":{"type":"number","minimum":0},"currency":{"enum":["CNY","USD"]}},"required":["merchant","total","currency"],"additionalProperties":false}"#
                                    lastPrompt = "直接提取小票 JSON"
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
                }

                // Output Card
                if !engine.streamedText.isEmpty || !lastOutput.isEmpty || engine.isRunning {
                    let display = engine.isRunning ? (engine.streamedText.isEmpty ? "正在编码图像特征（ViT）..." : engine.streamedText + " ▍") : (lastOutput.isEmpty ? engine.streamedText : lastOutput)
                    AppCard {
                        VStack(alignment: .leading, spacing: AppSpacing.s8) {
                            HStack {
                                AppBrandLogo(size: 20)
                                Text(engine.selectedModel?.displayName ?? "多模态视觉模型")
                                    .font(AppType.caption)
                                    .foregroundColor(AppColors.onSurfaceVariant)
                                Spacer()
                                if !display.isEmpty && !engine.isRunning {
                                    Button(copied ? "已复制" : "复制") {
                                        UIPasteboard.general.string = display
                                        copied = true
                                        DispatchQueue.main.asyncAfter(deadline: .now() + 1.4) { copied = false }
                                    }
                                    .font(AppType.caption)
                                    .foregroundColor(copied ? AppColors.success : AppColors.primary)
                                }
                            }
                            if !lastPrompt.isEmpty {
                                Text(lastPrompt)
                                    .font(AppType.caption)
                                    .foregroundColor(AppColors.onSurfaceVariant)
                                    .lineLimit(1)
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

    private func sampleButton(_ sample: AppOfflineSampleImage) -> some View {
        let isSel = (activeSample == sample)
        return Button {
            activeSample = sample
            workbenchImage = sample.render()
            promptText = sample.defaultQuestion
        } label: {
            Text(sample.title)
                .font(AppType.caption)
                .foregroundColor(isSel ? AppColors.primary : AppColors.onSurfaceVariant)
                .lineLimit(1)
                .padding(.horizontal, AppSpacing.s12)
                .frame(height: 32)
                .background(isSel ? AppColors.primaryContainer : AppColors.bg)
                .clipShape(RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: AppRadius.tag, style: .continuous)
                        .stroke(isSel ? AppColors.primary : AppColors.outline, lineWidth: 1)
                )
        }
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
                text: String(format: "脏内存 %.0fM", engine.dirtyRamMB),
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
                AppBrandLogo(size: 20)
                Text(engine.selectedModel?.displayName ?? "多模态模型")
                    .font(AppType.caption)
                    .foregroundColor(AppColors.onSurfaceVariant)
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
            if !lastPrompt.isEmpty {
                Text(lastPrompt)
                    .font(AppType.caption)
                    .foregroundColor(AppColors.onSurfaceVariant)
                    .lineLimit(1)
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
                AppColors.surface.opacity(0.84).background(.ultraThinMaterial)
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
                .frame(minHeight: 48)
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
                    .frame(minHeight: 48)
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
