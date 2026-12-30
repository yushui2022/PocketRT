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
    @State private var promptText = "Describe what you see concisely."
    @State private var jsonMode = false

    private let receiptSchema = """
    {"type":"object","properties":{"merchant":{"type":"string"},"date":{"type":"string"},"total":{"type":"number"},"currency":{"enum":["CNY","USD","EUR"]}}}
    """

    var body: some View {
        ZStack {
            if camera.isAuthorized {
                CameraPreviewLayer(session: camera.session)
                    .ignoresSafeArea(edges: .top)
            } else {
                Color.black.ignoresSafeArea()
                VStack(spacing: 12) {
                    Image(systemName: "camera.viewfinder")
                        .font(.system(size: 48))
                        .foregroundColor(.mint)
                    Text("Camera Permission Needed for Live HUD")
                        .font(.headline).foregroundColor(.white)
                    Text("Grant camera access to run zero-copy NV12 -> CoreML ANE vision offline.")
                        .font(.caption).foregroundColor(.gray).multilineTextAlignment(.center)
                }.padding()
            }

            // Jarvis-style Geek HUD Overlay
            VStack(spacing: 10) {
                hudHeader
                Spacer()
                if !engine.streamedText.isEmpty || engine.isRunning {
                    responseCard
                }
                controlsDeck
            }
            .padding(.horizontal, 14)
            .padding(.top, 8)
            .padding(.bottom, 12)
        }
        .onAppear { camera.start() }
        .onDisappear { camera.stop() }
    }

    private var hudHeader: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Label("AIRPLANE-SAFE · 100% ON-DEVICE", systemImage: "airplane")
                    .font(.system(size: 10, weight: .bold, design: .monospaced))
                    .foregroundColor(.mint)
                Spacer()
                Text(engine.selectedModel?.displayName ?? "No Model")
                    .font(.system(size: 11, weight: .semibold, design: .monospaced))
                    .foregroundColor(.white)
            }
            HStack(spacing: 8) {
                hudChip("RAM", String(format: "%.0f/%.0fM", engine.dirtyRamMB, engine.budgetMB),
                        engine.dirtyRamMB < 250 ? .mint : .orange)
                hudChip(engine.lastTelemetry.usedANE ? "ANE" : "ViT",
                        String(format: "%.0fms", engine.lastTelemetry.visionEncodeMs), .cyan)
                hudChip("DEC", String(format: "%.1f t/s", engine.lastTelemetry.effectiveTokPerSec), .yellow)
                hudChip("ALLOC", "\(engine.decodeAllocs)", .green)
            }
        }
        .padding(10)
        .background(.ultraThinMaterial.opacity(0.85))
        .background(Color.black.opacity(0.55))
        .clipShape(RoundedRectangle(cornerRadius: 14))
        .overlay(RoundedRectangle(cornerRadius: 14).stroke(Color.mint.opacity(0.35), lineWidth: 1))
    }

    private func hudChip(_ k: String, _ v: String, _ color: Color) -> some View {
        VStack(alignment: .leading, spacing: 1) {
            Text(k).font(.system(size: 9, weight: .bold, design: .monospaced)).foregroundColor(.gray)
            Text(v).font(.system(size: 11, weight: .bold, design: .monospaced)).foregroundColor(color)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private var responseCard: some View {
        ScrollView {
            Text(engine.streamedText.isEmpty ? "Encoding frame on 16-Core ANE..." : engine.streamedText)
                .font(.system(size: 13, design: jsonMode ? .monospaced : .default))
                .foregroundColor(.white)
                .frame(maxWidth: .infinity, alignment: .leading)
        }
        .frame(maxHeight: 150)
        .padding(12)
        .background(Color.black.opacity(0.75))
        .clipShape(RoundedRectangle(cornerRadius: 14))
        .overlay(RoundedRectangle(cornerRadius: 14).stroke(Color.cyan.opacity(0.4), lineWidth: 1))
    }

    private var controlsDeck: some View {
        VStack(spacing: 8) {
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 8) {
                    presetChip("Describe Scene", "Describe what you see concisely.", false)
                    presetChip("Read Text", "Read all visible text and numbers accurately.", false)
                    presetChip("Receipt JSON", "Extract merchant, date, total and currency.", true)
                    Button {
                        engine.skipThinking.toggle()
                    } label: {
                        Text(engine.skipThinking ? "Fast (No <think>)" : "<think> ON")
                            .font(.system(size: 11, weight: .semibold, design: .monospaced))
                            .padding(.horizontal, 10).padding(.vertical, 6)
                            .background(engine.skipThinking ? Color.cyan.opacity(0.25) : Color.orange.opacity(0.3))
                            .foregroundColor(engine.skipThinking ? .cyan : .orange)
                            .clipShape(Capsule())
                    }
                }
            }
            HStack(spacing: 10) {
                TextField("Ask about live view...", text: $promptText)
                    .font(.system(size: 13))
                    .padding(10)
                    .background(Color.black.opacity(0.72))
                    .foregroundColor(.white)
                    .clipShape(RoundedRectangle(cornerRadius: 12))

                if engine.isRunning {
                    Button {
                        engine.cancelActive()
                    } label: {
                        Image(systemName: "stop.fill")
                            .font(.title3).foregroundColor(.white)
                            .frame(width: 48, height: 42)
                            .background(Color.red)
                            .clipShape(RoundedRectangle(cornerRadius: 12))
                    }
                } else {
                    Button {
                        guard let pb = camera.snapshotPixelBuffer() else { return }
                        Task {
                            _ = await engine.runInference(
                                image: nil,
                                pixelBuffer: pb,
                                prompt: promptText,
                                jsonSchema: jsonMode ? receiptSchema : nil,
                                maxTokens: 72
                            )
                        }
                    } label: {
                        Image(systemName: "viewfinder.circle.fill")
                            .font(.title2).foregroundColor(.black)
                            .frame(width: 52, height: 42)
                            .background(Color.mint)
                            .clipShape(RoundedRectangle(cornerRadius: 12))
                    }
                    .disabled(engine.isLoadingModel)
                }
            }
        }
    }

    private func presetChip(_ title: String, _ p: String, _ isJson: Bool) -> some View {
        Button {
            promptText = p
            jsonMode = isJson
        } label: {
            Text(title)
                .font(.system(size: 11, weight: .semibold, design: .monospaced))
                .padding(.horizontal, 10).padding(.vertical, 6)
                .background(promptText == p ? Color.mint : Color.black.opacity(0.68))
                .foregroundColor(promptText == p ? .black : .white)
                .clipShape(Capsule())
        }
    }
}
