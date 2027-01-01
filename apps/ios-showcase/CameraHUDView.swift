import SwiftUI
import AVFoundation
import UIKit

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
    @Environment(\.accessibilityReduceTransparency) private var reduceTransparency
    @StateObject private var camera = LiveCameraController()
    @State private var promptText = ""
    @State private var lastPrompt = ""
    @State private var copied = false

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
                bg: AppColors.surface.opacity(0.92)
            )
            AppTag(
                text: String(format: "ViT %.0f ms", engine.lastTelemetry.visionEncodeMs),
                fg: AppColors.onSurface,
                bg: AppColors.surface.opacity(0.92)
            )
            AppTag(
                text: String(format: "%.1f t/s", engine.lastTelemetry.effectiveTokPerSec),
                fg: AppColors.onSurface,
                bg: AppColors.surface.opacity(0.92)
            )
            Spacer()
            Button {
                engine.skipThinking.toggle()
            } label: {
                AppTag(
                    text: engine.skipThinking ? "Fast" : "Reasoning",
                    fg: engine.skipThinking ? AppColors.onSurfaceVariant : AppColors.primary,
                    bg: AppColors.surface.opacity(0.92)
                )
            }
        }
    }

    private var responsePanel: some View {
        VStack(alignment: .leading, spacing: AppSpacing.s8) {
            HStack(spacing: AppSpacing.s8) {
                AppBrandLogo(size: 20)
                Text(engine.selectedModel?.displayName ?? "Vision Model")
                    .font(AppType.caption)
                    .foregroundColor(AppColors.onSurfaceVariant)
                Spacer()
                if !engine.streamedText.isEmpty && !engine.isRunning {
                    Button(copied ? "Copied" : "Copy") {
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
                Text(engine.streamedText.isEmpty ? "Encoding live NV12 frame..." : (engine.isRunning ? engine.streamedText + " ▍" : engine.streamedText))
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
            TextField("Ask about live frame...", text: $promptText)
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
                Button("Stop") { engine.cancelActive() }
                    .buttonStyle(AppButtonStyle(.outlined))
                    .foregroundColor(AppColors.error)
                    .frame(minHeight: 48)
            } else {
                Button("Capture") {
                    guard let pb = camera.snapshotPixelBuffer() else { return }
                    let q = promptText.trimmingCharacters(in: .whitespacesAndNewlines)
                    let ask = q.isEmpty ? "Describe the current frame concisely." : q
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
