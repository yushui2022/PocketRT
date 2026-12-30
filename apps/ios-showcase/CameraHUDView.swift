import SwiftUI
import AVFoundation

final class LiveCameraController: NSObject, ObservableObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    let session = AVCaptureSession()
    private let videoQueue = DispatchQueue(label: "org.pocketrt.camera.nv12", qos: .userInteractive)
    private let frameLock = NSLock()
    private var latestBuffer: CVPixelBuffer?
    @Published var isAuthorized = false
    @Published var isRunning = false

    func start() {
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
    @StateObject private var camera = LiveCameraController()
    @State private var promptText = ""

    var body: some View {
        ZStack {
            if camera.isAuthorized {
                CameraPreviewLayer(session: camera.session)
                    .ignoresSafeArea(edges: .top)
            } else {
                AppColors.bg.ignoresSafeArea()
                AppEmptyState(
                    title: "Camera Access Required",
                    message: "Grant camera permission in Settings to run zero-copy NV12 vision inference."
                )
            }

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
        .onAppear { camera.start() }
        .onDisappear { camera.stop() }
    }

    private var telemetryHeader: some View {
        HStack(spacing: AppSpacing.s8) {
            AppTag(
                text: String(format: "RAM %.0f/%.0fM", engine.dirtyRamMB, engine.budgetMB),
                fg: engine.dirtyRamMB < engine.budgetMB ? AppColors.onSurface : AppColors.error,
                bg: AppColors.surface.opacity(0.88)
            )
            AppTag(
                text: String(format: "ViT %.0f ms", engine.lastTelemetry.visionEncodeMs),
                fg: AppColors.onSurface,
                bg: AppColors.surface.opacity(0.88)
            )
            AppTag(
                text: String(format: "%.1f t/s", engine.lastTelemetry.effectiveTokPerSec),
                fg: AppColors.onSurface,
                bg: AppColors.surface.opacity(0.88)
            )
            Spacer()
            Button {
                engine.skipThinking.toggle()
            } label: {
                AppTag(
                    text: engine.skipThinking ? "Fast" : "<think>",
                    fg: engine.skipThinking ? AppColors.onSurfaceVariant : AppColors.primary,
                    bg: AppColors.surface.opacity(0.88)
                )
            }
        }
    }

    private var responsePanel: some View {
        ScrollView {
            Text(engine.streamedText.isEmpty ? "Encoding frame..." : engine.streamedText)
                .font(AppType.body)
                .foregroundColor(AppColors.onSurface)
                .frame(maxWidth: .infinity, alignment: .leading)
        }
        .frame(maxHeight: 160)
        .padding(AppSpacing.s16)
        .background(AppColors.surface.opacity(0.92))
        .clipShape(RoundedRectangle(cornerRadius: AppRadius.card, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: AppRadius.card, style: .continuous)
                .stroke(AppColors.outlineStrong, lineWidth: 1)
        )
    }

    private var inputDeck: some View {
        HStack(spacing: AppSpacing.s8) {
            TextField("Ask about live frame...", text: $promptText)
                .font(AppType.body)
                .foregroundColor(AppColors.onSurface)
                .padding(.horizontal, AppSpacing.s12)
                .frame(minHeight: 48)
                .background(AppColors.surface.opacity(0.92))
                .clipShape(RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: AppRadius.control, style: .continuous)
                        .stroke(AppColors.outlineStrong, lineWidth: 1)
                )

            if engine.isRunning {
                Button("Stop") { engine.cancelActive() }
                    .buttonStyle(AppButtonStyle(.outlined))
                    .foregroundColor(AppColors.error)
                    .frame(minHeight: 48)
            } else {
                Button("Capture") {
                    guard let pb = camera.snapshotPixelBuffer() else { return }
                    let q = promptText.trimmingCharacters(in: .whitespacesAndNewlines)
                    Task {
                        _ = await engine.runInference(
                            image: nil,
                            pixelBuffer: pb,
                            prompt: q.isEmpty ? "Describe the current frame concisely." : q,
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
