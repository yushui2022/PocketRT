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
}

struct ChatSessionRecord: Codable, Identifiable, Equatable {
    let id: UUID
    var title: String
    var updatedAt: TimeInterval
    var modelName: String
    var messages: [PersistedChatMessage]
    var compactedSummary: String? = nil
    var compactedMessageCount: Int? = nil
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
        // Reuse current session if it is already empty
        if let cur = sessions.first(where: { $0.id == activeSessionID }), cur.messages.isEmpty {
            return cur
        }
        let fresh = ChatSessionRecord(
            id: UUID(),
            title: "New Chat",
            updatedAt: Date().timeIntervalSince1970,
            modelName: modelName,
            messages: []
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
        if let firstUser = messages.first(where: { $0.isUser }) {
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
