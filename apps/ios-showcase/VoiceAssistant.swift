import AVFoundation
import Foundation
import Speech

/// Zero-bloat native iOS Voice Input (SFSpeechRecognizer) & Streaming TTS (AVSpeechSynthesizer).
/// Adds 0.0 KB of model weights to PocketRT while delivering Doubao-style voice interaction.
@MainActor
final class VoiceAssistant: NSObject, ObservableObject, AVSpeechSynthesizerDelegate {
    @Published var isRecording: Bool = false
    @Published var isSpeaking: Bool = false
    @Published var autoSpeakReplies: Bool = false
    @Published var speakingMessageID: UUID? = nil
    @Published var voiceStatusHint: String = ""

    private let synthesizer = AVSpeechSynthesizer()
    private let audioEngine = AVAudioEngine()
    private var recognitionRequest: SFSpeechAudioBufferRecognitionRequest?
    private var recognitionTask: SFSpeechRecognitionTask?
    private var streamSpokenCursor: Int = 0

    override init() {
        super.init()
        synthesizer.delegate = self
    }

    func stopSpeaking() {
        if synthesizer.isSpeaking || synthesizer.isPaused {
            synthesizer.stopSpeaking(at: .immediate)
        }
        isSpeaking = false
        speakingMessageID = nil
        streamSpokenCursor = 0
    }

    func toggleSpeakMessage(id: UUID, text: String, stripRoleplayActions: Bool) {
        if isSpeaking && speakingMessageID == id {
            stopSpeaking()
            return
        }
        stopSpeaking()
        let cleaned = Self.cleanSpeechText(text, stripRoleplayActions: stripRoleplayActions)
        guard !cleaned.isEmpty else { return }
        speakingMessageID = id
        enqueueUtterance(cleaned)
    }

    func resetStreamingSpeech(for messageID: UUID) {
        stopSpeaking()
        if autoSpeakReplies {
            speakingMessageID = messageID
        }
        streamSpokenCursor = 0
    }

    func feedStreamingText(_ fullText: String, messageID: UUID, stripRoleplayActions: Bool, isFinal: Bool) {
        guard autoSpeakReplies else { return }
        let cleanAns = Self.stripThinkTag(fullText)
        guard cleanAns.count > streamSpokenCursor else {
            if isFinal && streamSpokenCursor == 0 && !cleanAns.isEmpty {
                let s = Self.cleanSpeechText(cleanAns, stripRoleplayActions: stripRoleplayActions)
                if !s.isEmpty {
                    speakingMessageID = messageID
                    enqueueUtterance(s)
                }
            }
            return
        }

        let startIdx = cleanAns.index(cleanAns.startIndex, offsetBy: streamSpokenCursor)
        let tail = String(cleanAns[startIdx...])
        if isFinal {
            streamSpokenCursor = cleanAns.count
            let s = Self.cleanSpeechText(tail, stripRoleplayActions: stripRoleplayActions)
            if !s.isEmpty {
                speakingMessageID = messageID
                enqueueUtterance(s)
            }
            return
        }

        let sentencePunct: Set<Character> = ["。", "！", "？", ".", "!", "?", "\n", "；"]
        if let lastPunctOffset = tail.lastIndex(where: { sentencePunct.contains($0) }) {
            let chunkEnd = tail.index(after: lastPunctOffset)
            let chunk = String(tail[..<chunkEnd])
            if chunk.count >= 6 {
                streamSpokenCursor += chunk.count
                let s = Self.cleanSpeechText(chunk, stripRoleplayActions: stripRoleplayActions)
                if !s.isEmpty {
                    speakingMessageID = messageID
                    enqueueUtterance(s)
                }
            }
        }
    }

    private func enqueueUtterance(_ text: String) {
        try? AVAudioSession.sharedInstance().setCategory(.playback, mode: .spokenAudio, options: [.duckOthers])
        try? AVAudioSession.sharedInstance().setActive(true)
        let utt = AVSpeechUtterance(string: text)
        let hasCJK = text.unicodeScalars.contains { $0.value >= 0x4E00 && $0.value <= 0x9FFF }
        utt.voice = AVSpeechSynthesisVoice(language: hasCJK ? "zh-CN" : "en-US")
        utt.rate = 0.52
        utt.pitchMultiplier = 1.0
        isSpeaking = true
        synthesizer.speak(utt)
    }

    nonisolated func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didFinish utterance: AVSpeechUtterance) {
        Task { @MainActor in
            if !self.synthesizer.isSpeaking {
                self.isSpeaking = false
                self.speakingMessageID = nil
            }
        }
    }

    nonisolated func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didCancel utterance: AVSpeechUtterance) {
        Task { @MainActor in
            self.isSpeaking = false
            self.speakingMessageID = nil
        }
    }

    // MARK: - On-Device Speech Dictation

    func toggleRecording(onTranscript: @escaping (String) -> Void) {
        if isRecording {
            stopRecording()
            return
        }
        stopSpeaking()
        SFSpeechRecognizer.requestAuthorization { status in
            Task { @MainActor in
                guard status == .authorized else {
                    self.voiceStatusHint = "请在系统设置中开启语音识别权限"
                    return
                }
                AVAudioSession.sharedInstance().requestRecordPermission { granted in
                    Task { @MainActor in
                        guard granted else {
                            self.voiceStatusHint = "请在系统设置中开启麦克风权限"
                            return
                        }
                        self.startAudioRecognition(onTranscript: onTranscript)
                    }
                }
            }
        }
    }

    private func startAudioRecognition(onTranscript: @escaping (String) -> Void) {
        stopRecording()
        let recognizer = SFSpeechRecognizer(locale: Locale(identifier: "zh-CN")) ?? SFSpeechRecognizer()
        guard let recognizer, recognizer.isAvailable else {
            voiceStatusHint = "当前设备离线语音识别不可用"
            return
        }
        do {
            let session = AVAudioSession.sharedInstance()
            try session.setCategory(.record, mode: .measurement, options: .duckOthers)
            try session.setActive(true, options: .notifyOthersOnDeactivation)

            let req = SFSpeechAudioBufferRecognitionRequest()
            req.shouldReportPartialResults = true
            if recognizer.supportsOnDeviceRecognition {
                req.requiresOnDeviceRecognition = true
            }
            self.recognitionRequest = req

            let inputNode = audioEngine.inputNode
            let fmt = inputNode.outputFormat(forBus: 0)
            inputNode.removeTap(onBus: 0)
            inputNode.installTap(onBus: 0, bufferSize: 1024, format: fmt) { buffer, _ in
                req.append(buffer)
            }
            audioEngine.prepare()
            try audioEngine.start()
            isRecording = true
            voiceStatusHint = "正在聆听（本地语音转写）..."

            recognitionTask = recognizer.recognitionTask(with: req) { [weak self] result, error in
                Task { @MainActor [weak self] in
                    guard let self else { return }
                    if let text = result?.bestTranscription.formattedString, !text.isEmpty {
                        onTranscript(text)
                    }
                    if error != nil || (result?.isFinal == true) {
                        self.stopRecording()
                    }
                }
            }
        } catch {
            voiceStatusHint = "语音启动失败：\(error.localizedDescription)"
            stopRecording()
        }
    }

    func stopRecording() {
        if audioEngine.isRunning {
            audioEngine.stop()
            audioEngine.inputNode.removeTap(onBus: 0)
        }
        recognitionRequest?.endAudio()
        recognitionRequest = nil
        recognitionTask?.cancel()
        recognitionTask = nil
        isRecording = false
        voiceStatusHint = ""
    }

    // MARK: - Text Sanitization for Natural TTS

    nonisolated static func stripThinkTag(_ raw: String) -> String {
        guard let openRange = raw.range(of: "<think>") else { return raw }
        let after = raw[openRange.upperBound...]
        if let closeRange = after.range(of: "</think>") {
            return String(after[closeRange.upperBound...])
        }
        return ""
    }

    nonisolated static func cleanSpeechText(_ raw: String, stripRoleplayActions: Bool) -> String {
        var s = stripThinkTag(raw)
        if stripRoleplayActions {
            // Strip *action descriptions* so Tavern TTS reads spoken character lines naturally
            var out = ""
            var insideStar = false
            for ch in s {
                if ch == "*" {
                    insideStar.toggle()
                } else if !insideStar {
                    out.append(ch)
                }
            }
            let trimmed = out.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty { s = trimmed }
        }
        s = s.replacingOccurrences(of: "```", with: " ")
            .replacingOccurrences(of: "**", with: "")
            .replacingOccurrences(of: "`", with: "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return s
    }
}
