import Foundation

struct PersistedChatMessage: Codable, Identifiable, Equatable {
    let id: UUID
    let isUser: Bool
    var text: String
    var modelName: String
    var tokPerSec: Double
    var generatedTokens: UInt32
    var ttftMs: Double
    var wasCancelled: Bool
    var prefillTokPerSec: Double = 0
    var totalElapsedSec: Double = 0
    var backendSummary: String = ""
    var forwardSteps: UInt32 = 0
    var specDrafted: UInt32 = 0
    var specAccepted: UInt32 = 0
    var visionEncodeMs: Double = 0
    var peakMemoryMB: Double = 0
    var contextUsedTokens: UInt32 = 0
    var contextMaxTokens: UInt32 = 0
    var variants: [String] = []
    var activeVariantIndex: Int = 0
    var thinkDurationSec: Double = 0
    var jumpAheadTokens: UInt32 = 0
    var skillCardKind: String = ""
    var matchedLoreTitles: [String] = []

    init(
        id: UUID,
        isUser: Bool,
        text: String,
        modelName: String,
        tokPerSec: Double,
        generatedTokens: UInt32,
        ttftMs: Double,
        wasCancelled: Bool,
        prefillTokPerSec: Double = 0,
        totalElapsedSec: Double = 0,
        backendSummary: String = "",
        forwardSteps: UInt32 = 0,
        specDrafted: UInt32 = 0,
        specAccepted: UInt32 = 0,
        visionEncodeMs: Double = 0,
        peakMemoryMB: Double = 0,
        contextUsedTokens: UInt32 = 0,
        contextMaxTokens: UInt32 = 0,
        variants: [String] = [],
        activeVariantIndex: Int = 0,
        thinkDurationSec: Double = 0,
        jumpAheadTokens: UInt32 = 0,
        skillCardKind: String = "",
        matchedLoreTitles: [String] = []
    ) {
        self.id = id
        self.isUser = isUser
        self.text = text
        self.modelName = modelName
        self.tokPerSec = tokPerSec
        self.generatedTokens = generatedTokens
        self.ttftMs = ttftMs
        self.wasCancelled = wasCancelled
        self.prefillTokPerSec = prefillTokPerSec
        self.totalElapsedSec = totalElapsedSec
        self.backendSummary = backendSummary
        self.forwardSteps = forwardSteps
        self.specDrafted = specDrafted
        self.specAccepted = specAccepted
        self.visionEncodeMs = visionEncodeMs
        self.peakMemoryMB = peakMemoryMB
        self.contextUsedTokens = contextUsedTokens
        self.contextMaxTokens = contextMaxTokens
        self.variants = variants
        self.activeVariantIndex = activeVariantIndex
        self.thinkDurationSec = thinkDurationSec
        self.jumpAheadTokens = jumpAheadTokens
        self.skillCardKind = skillCardKind
        self.matchedLoreTitles = matchedLoreTitles
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decode(UUID.self, forKey: .id)
        isUser = try c.decode(Bool.self, forKey: .isUser)
        text = try c.decode(String.self, forKey: .text)
        modelName = try c.decode(String.self, forKey: .modelName)
        tokPerSec = try c.decodeIfPresent(Double.self, forKey: .tokPerSec) ?? 0
        generatedTokens = try c.decodeIfPresent(UInt32.self, forKey: .generatedTokens) ?? 0
        ttftMs = try c.decodeIfPresent(Double.self, forKey: .ttftMs) ?? 0
        wasCancelled = try c.decodeIfPresent(Bool.self, forKey: .wasCancelled) ?? false
        prefillTokPerSec = try c.decodeIfPresent(Double.self, forKey: .prefillTokPerSec) ?? 0
        totalElapsedSec = try c.decodeIfPresent(Double.self, forKey: .totalElapsedSec) ?? 0
        backendSummary = try c.decodeIfPresent(String.self, forKey: .backendSummary) ?? ""
        forwardSteps = try c.decodeIfPresent(UInt32.self, forKey: .forwardSteps) ?? 0
        specDrafted = try c.decodeIfPresent(UInt32.self, forKey: .specDrafted) ?? 0
        specAccepted = try c.decodeIfPresent(UInt32.self, forKey: .specAccepted) ?? 0
        visionEncodeMs = try c.decodeIfPresent(Double.self, forKey: .visionEncodeMs) ?? 0
        peakMemoryMB = try c.decodeIfPresent(Double.self, forKey: .peakMemoryMB) ?? 0
        contextUsedTokens = try c.decodeIfPresent(UInt32.self, forKey: .contextUsedTokens) ?? 0
        contextMaxTokens = try c.decodeIfPresent(UInt32.self, forKey: .contextMaxTokens) ?? 0
        variants = try c.decodeIfPresent([String].self, forKey: .variants) ?? []
        activeVariantIndex = try c.decodeIfPresent(Int.self, forKey: .activeVariantIndex) ?? 0
        thinkDurationSec = try c.decodeIfPresent(Double.self, forKey: .thinkDurationSec) ?? 0
        jumpAheadTokens = try c.decodeIfPresent(UInt32.self, forKey: .jumpAheadTokens) ?? 0
        skillCardKind = try c.decodeIfPresent(String.self, forKey: .skillCardKind) ?? ""
        matchedLoreTitles = try c.decodeIfPresent([String].self, forKey: .matchedLoreTitles) ?? []
    }
}

struct ChatSessionRecord: Codable, Identifiable, Equatable {
    let id: UUID
    var title: String
    var updatedAt: TimeInterval
    var modelName: String
    var messages: [PersistedChatMessage]
    var compactedSummary: String? = nil
    var compactedMessageCount: Int? = nil
    var tavernCardID: UUID? = nil
}

/// Atomic local JSON persistence for multi-session offline chat history (zero external deps).
@MainActor
final class ChatStore: ObservableObject {
    @Published var sessions: [ChatSessionRecord] = []
    @Published var activeSessionID: UUID

    private let storeURL: URL
    private let kvSnapDir: URL

    init() {
        let fm = FileManager.default
        let base = fm.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? fm.urls(for: .documentDirectory, in: .userDomainMask)[0]
        let dir = base.appendingPathComponent("PocketRT", isDirectory: true)
        let snapDir = dir.appendingPathComponent("kvsnaps", isDirectory: true)
        try? fm.createDirectory(at: snapDir, withIntermediateDirectories: true)
        self.storeURL = dir.appendingPathComponent("chat_sessions.json")
        self.kvSnapDir = snapDir

        let loaded = Self.loadFromDisk(url: storeURL)
        if let first = loaded.first {
            self.sessions = loaded
            self.activeSessionID = first.id
        } else {
            let fresh = ChatSessionRecord(
                id: UUID(),
                title: "New Chat",
                updatedAt: Date().timeIntervalSince1970,
                modelName: "",
                messages: []
            )
            self.sessions = [fresh]
            self.activeSessionID = fresh.id
        }
    }

    var activeSession: ChatSessionRecord {
        sessions.first(where: { $0.id == activeSessionID }) ?? sessions[0]
    }

    func snapshotURL(for id: UUID) -> URL {
        kvSnapDir.appendingPathComponent("\(id.uuidString).kvsnap")
    }

    func hasSnapshot(for id: UUID) -> Bool {
        FileManager.default.fileExists(atPath: snapshotURL(for: id).path)
    }

    func createNewSession(modelName: String) -> ChatSessionRecord {
        // Reuse current session if it is already empty and not bound to a Tavern character
        if let cur = sessions.first(where: { $0.id == activeSessionID }),
           cur.messages.isEmpty,
           cur.tavernCardID == nil {
            return cur
        }
        let fresh = ChatSessionRecord(
            id: UUID(),
            title: "New Chat",
            updatedAt: Date().timeIntervalSince1970,
            modelName: modelName,
            messages: [],
            tavernCardID: nil
        )
        sessions.insert(fresh, at: 0)
        if sessions.count > 40 {
            let evicted = sessions.removeLast()
            try? FileManager.default.removeItem(at: snapshotURL(for: evicted.id))
        }
        activeSessionID = fresh.id
        persist()
        return fresh
    }

    func createTavernSession(
        card: TavernCharacterCard,
        userName: String,
        modelName: String
    ) -> ChatSessionRecord {
        let greetings = card.allGreetings.map {
            TavernStore.expandMacros($0, charName: card.name, userName: userName)
        }
        let firstGreeting = greetings.first ?? "你好。"
        let openingMsg = PersistedChatMessage(
            id: UUID(),
            isUser: false,
            text: firstGreeting,
            modelName: card.name,
            tokPerSec: 0,
            generatedTokens: 0,
            ttftMs: 0,
            wasCancelled: false,
            variants: greetings,
            activeVariantIndex: 0
        )
        let fresh = ChatSessionRecord(
            id: UUID(),
            title: "酒馆 · \(card.name)",
            updatedAt: Date().timeIntervalSince1970,
            modelName: modelName,
            messages: [openingMsg],
            tavernCardID: card.id
        )
        sessions.insert(fresh, at: 0)
        if sessions.count > 40 {
            let evicted = sessions.removeLast()
            try? FileManager.default.removeItem(at: snapshotURL(for: evicted.id))
        }
        activeSessionID = fresh.id
        persist()
        return fresh
    }

    func selectSession(_ id: UUID) {
        if sessions.contains(where: { $0.id == id }) {
            activeSessionID = id
        }
    }

    func deleteSession(_ id: UUID) {
        try? FileManager.default.removeItem(at: snapshotURL(for: id))
        sessions.removeAll(where: { $0.id == id })
        if sessions.isEmpty {
            let fresh = ChatSessionRecord(
                id: UUID(),
                title: "New Chat",
                updatedAt: Date().timeIntervalSince1970,
                modelName: "",
                messages: []
            )
            sessions = [fresh]
            activeSessionID = fresh.id
        } else if activeSessionID == id {
            activeSessionID = sessions[0].id
        }
        persist()
    }

    func updateActive(
        messages: [PersistedChatMessage],
        modelName: String,
        compactedSummary: String? = nil,
        compactedMessageCount: Int? = nil
    ) {
        updateSession(
            id: activeSessionID,
            messages: messages,
            modelName: modelName,
            compactedSummary: compactedSummary,
            compactedMessageCount: compactedMessageCount
        )
    }

    func updateSession(
        id: UUID,
        messages: [PersistedChatMessage],
        modelName: String,
        compactedSummary: String? = nil,
        compactedMessageCount: Int? = nil
    ) {
        guard let idx = sessions.firstIndex(where: { $0.id == id }) else { return }
        sessions[idx].messages = messages
        sessions[idx].updatedAt = Date().timeIntervalSince1970
        if !modelName.isEmpty { sessions[idx].modelName = modelName }
        if let cs = compactedSummary {
            sessions[idx].compactedSummary = cs.isEmpty ? nil : cs
            sessions[idx].compactedMessageCount = cs.isEmpty ? nil : compactedMessageCount
        }
        if sessions[idx].tavernCardID == nil, let firstUser = messages.first(where: { $0.isUser }) {
            let clean = firstUser.text
                .replacingOccurrences(of: "\n", with: " ")
                .trimmingCharacters(in: .whitespacesAndNewlines)
            if !clean.isEmpty {
                sessions[idx].title = clean.count > 36 ? String(clean.prefix(36)) + "…" : clean
            }
        }
        // Keep most recently updated session on top
        let updated = sessions.remove(at: idx)
        sessions.insert(updated, at: 0)
        persist()
    }

    private func persist() {
        let snap = sessions
        let url = storeURL
        DispatchQueue.global(qos: .utility).async {
            if let data = try? JSONEncoder().encode(snap) {
                try? data.write(to: url, options: .atomic)
            }
        }
    }

    private static func loadFromDisk(url: URL) -> [ChatSessionRecord] {
        guard let data = try? Data(contentsOf: url),
              let decoded = try? JSONDecoder().decode([ChatSessionRecord].self, from: data) else {
            return []
        }
        return decoded
    }
}
