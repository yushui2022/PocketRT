import Foundation
import PDFKit

/// Local On-Device Offline RAG Knowledge Base (0 KB C++ Core bloat — reuses `prt_session_embed`).
///
/// Supports importing `.txt` / `.md` / `.pdf` files, pasting notes, or seeding built-in technical
/// documents, chunking text locally, embedding chunks via `EngineManager.embedTexts()`, persisting
/// to `Documents/pocketrt_rag_kb.json`, and running exact cosine-similarity Top-K retrieval offline.

struct KBChunk: Codable, Identifiable, Equatable {
    let id: UUID
    let docID: UUID
    let docTitle: String
    let chunkIndex: Int
    let text: String
    var vector: [Float]
}

struct KBDocument: Codable, Identifiable, Equatable {
    let id: UUID
    var title: String
    var sourceKind: String // "pdf", "txt", "note", "sample"
    var createdAt: TimeInterval
    var charCount: Int
    var chunkCount: Int
}

struct KBSearchHit: Identifiable, Equatable {
    let id: UUID
    let docTitle: String
    let chunkIndex: Int
    let text: String
    let score: Double
}

private struct KBPersistedPayload: Codable {
    var embeddingModelID: String
    var embeddingDim: Int
    var documents: [KBDocument]
    var chunks: [KBChunk]
}

@MainActor
final class KnowledgeBaseStore: ObservableObject {
    @Published var documents: [KBDocument] = []
    @Published var chunks: [KBChunk] = []
    @Published var isEnabledInChat: Bool = false
    @Published var isIndexing: Bool = false
    @Published var statusNote: String = ""
    @Published var embeddingModelID: String = ""
    @Published var embeddingDim: Int = 0

    private let storeURL: URL

    init() {
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first
            ?? URL(fileURLWithPath: NSTemporaryDirectory())
        self.storeURL = docs.appendingPathComponent("pocketrt_rag_kb.json")
        loadFromDisk()
    }

    var totalChunks: Int { chunks.count }

    func needsReindex(for model: LocalModelEntry?) -> Bool {
        guard let m = model, !chunks.isEmpty else { return false }
        return !embeddingModelID.isEmpty && embeddingModelID != m.id
    }

    func importDocument(from url: URL, using engine: EngineManager) async -> String? {
        let ext = url.pathExtension.lowercased()
        let title = url.deletingPathExtension().lastPathComponent
        let text: String
        let kind: String

        if ext == "pdf" {
            guard let pdf = PDFDocument(url: url) else {
                return "无法解析该 PDF 文件。"
            }
            var pages: [String] = []
            let limit = min(pdf.pageCount, 30)
            for i in 0..<limit {
                if let p = pdf.page(at: i), let s = p.string?.trimmingCharacters(in: .whitespacesAndNewlines), !s.isEmpty {
                    pages.append(s)
                }
            }
            text = pages.joined(separator: "\n\n")
            kind = "pdf"
        } else {
            guard let data = try? Data(contentsOf: url),
                  let decoded = String(data: data, encoding: .utf8) ?? String(data: data, encoding: .unicode) else {
                return "仅支持 UTF-8 文本（.txt / .md）或可提取文字的 .pdf 文档。"
            }
            text = decoded
            kind = ext.isEmpty ? "txt" : ext
        }

        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return "文档中没有提取到可用文字。" }
        return await addTextDocument(title: title, text: trimmed, sourceKind: kind, using: engine)
    }

    func addTextDocument(title: String, text: String, sourceKind: String = "note", using engine: EngineManager) async -> String? {
        guard let model = engine.selectedModel else {
            return "请先选择本地模型后再建立向量索引。"
        }
        let pieces = Self.chunkText(text, maxChars: 240, overlapChars: 36)
        guard !pieces.isEmpty else { return "文本内容为空。" }

        isIndexing = true
        statusNote = "正在为「\(title)」计算 \(pieces.count) 段离线向量..."
        defer { isIndexing = false }

        // If switching models caused dimension drift, re-index existing docs too or reset model tag
        if !chunks.isEmpty && !embeddingModelID.isEmpty && embeddingModelID != model.id {
            _ = await reindexAll(using: engine)
        }

        let res = await engine.embedTexts(pieces, pooling: PRT_POOLING_AUTO, normalize: true)
        if let err = res.error {
            statusNote = ""
            return err
        }
        guard res.vectors.count == pieces.count, let dim = res.vectors.first?.count, dim > 0 else {
            statusNote = ""
            return "向量提取结果不完整，请重试。"
        }

        let docID = UUID()
        let doc = KBDocument(
            id: docID,
            title: title,
            sourceKind: sourceKind,
            createdAt: Date().timeIntervalSince1970,
            charCount: text.count,
            chunkCount: pieces.count
        )
        let newChunks: [KBChunk] = zip(pieces.indices, pieces).map { idx, piece in
            KBChunk(
                id: UUID(),
                docID: docID,
                docTitle: title,
                chunkIndex: idx + 1,
                text: piece,
                vector: res.vectors[idx]
            )
        }

        documents.insert(doc, at: 0)
        chunks.append(contentsOf: newChunks)
        embeddingModelID = model.id
        embeddingDim = dim
        isEnabledInChat = true
        statusNote = "已索引「\(title)」（\(pieces.count) 段 · \(dim)D 向量）"
        saveToDisk()
        return nil
    }

    func seedBuiltInSampleCorpus(using engine: EngineManager) async -> String? {
        let samples: [(title: String, body: String)] = [
            (
                "PocketRT 移动端架构要点",
                """
                PocketRT 是面向 iOS 与 Android 商业 App 内嵌场景的零依赖 C++20 端侧推理引擎。核心静态库在 iOS arm64 上净增量约为 609.9 KB，并保持核心库 0 网络符号。

                防 Jetsam OOM 的核心机制是使用 O_RDONLY 与 MAP_SHARED 映射只读 GGUF 权重，让操作系统把权重页计入可回收 Clean File Pages，而不计入进程的物理脏内存 phys_footprint；解码期激活值全部走预分配 StaticArena，保证 Decode 循环 0 次堆内存分配。

                结构化输出采用 Jump-Ahead 压缩确定性状态机（FSM），把 JSON 固定语法字面量和键名合并跳过模型前向计算，并采用 Fail-Closed 策略：遇到未支持的 JSON Schema 关键字（如 $ref 或混合多类型）时严格返回 PRT_ERR_SCHEMA_INVALID (-8)，绝不静默退化。

                KV 缓存支持 16KB 按需分页、Q8_0、K8V3 与 TURBO3 量化：其中 Q8_0 是最稳默认，K8V3 在 Qwen3-1.7B 上可省约 30% KV 内存且保持 15/15 捞针准确率，TURBO3 适合 LFM2.5 混合架构。
                """
            ),
            (
                "企业差旅报销规范（离线参考）",
                """
                员工因公市内交通与差旅餐饮报销需保留原始消费小票或电子发票，提交时必须包含商户名称、消费日期、实付总金额与支付状态字段。

                单笔市内交通（含机场快线、网约车、地铁）超过 200 元需附行程单；团队工作餐人均标准为 80 元人民币以内，茶饮与文具采购需归类至办公杂费或客户招待。

                使用优惠券或满减抵扣的订单，报销金额严格按实付总额（total）核算；若未使用优惠券，结构化报销单中的 coupon 字段必须显式记录为 null，不得伪造优惠码。
                """
            )
        ]

        var firstErr: String? = nil
        for item in samples {
            if documents.contains(where: { $0.title == item.title }) { continue }
            if let err = await addTextDocument(title: item.title, text: item.body, sourceKind: "sample", using: engine) {
                firstErr = err
                break
            }
        }
        return firstErr
    }

    func reindexAll(using engine: EngineManager) async -> String? {
        guard let model = engine.selectedModel else { return "未选择本地模型。" }
        guard !chunks.isEmpty else { return nil }
        isIndexing = true
        statusNote = "正在使用 \(model.displayName) 重建 \(chunks.count) 段向量索引..."
        defer { isIndexing = false }

        let texts = chunks.map(\.text)
        let res = await engine.embedTexts(texts, pooling: PRT_POOLING_AUTO, normalize: true)
        if let err = res.error {
            statusNote = ""
            return err
        }
        guard res.vectors.count == chunks.count, let dim = res.vectors.first?.count, dim > 0 else {
            statusNote = ""
            return "重建向量索引失败。"
        }
        for i in chunks.indices {
            chunks[i].vector = res.vectors[i]
        }
        embeddingModelID = model.id
        embeddingDim = dim
        statusNote = "已完成 \(chunks.count) 段索引重建（\(dim)D）"
        saveToDisk()
        return nil
    }

    func deleteDocument(_ id: UUID) {
        documents.removeAll { $0.id == id }
        chunks.removeAll { $0.docID == id }
        if documents.isEmpty {
            isEnabledInChat = false
            embeddingModelID = ""
            embeddingDim = 0
        }
        saveToDisk()
    }

    func clearAll() {
        documents.removeAll()
        chunks.removeAll()
        isEnabledInChat = false
        embeddingModelID = ""
        embeddingDim = 0
        statusNote = ""
        saveToDisk()
    }

    func retrieve(query: String, using engine: EngineManager, topK: Int = 3) async -> (hits: [KBSearchHit], elapsedMs: Double, error: String?) {
        let q = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !q.isEmpty, !chunks.isEmpty else { return ([], 0, nil) }

        if needsReindex(for: engine.selectedModel) {
            if let err = await reindexAll(using: engine) {
                return ([], 0, err)
            }
        }

        let t0 = CFAbsoluteTimeGetCurrent()
        let res = await engine.embedTexts([q], pooling: PRT_POOLING_AUTO, normalize: true)
        let elapsedMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
        if let err = res.error { return ([], elapsedMs, err) }
        guard let qVec = res.vectors.first, !qVec.isEmpty else {
            return ([], elapsedMs, "无法计算查询向量。")
        }

        var scored: [KBSearchHit] = []
        scored.reserveCapacity(chunks.count)
        for ch in chunks {
            guard ch.vector.count == qVec.count else { continue }
            var dot: Double = 0
            for i in 0..<qVec.count {
                dot += Double(qVec[i]) * Double(ch.vector[i])
            }
            scored.append(KBSearchHit(
                id: ch.id,
                docTitle: ch.docTitle,
                chunkIndex: ch.chunkIndex,
                text: ch.text,
                score: dot
            ))
        }
        scored.sort { $0.score > $1.score }
        let top = Array(scored.prefix(max(1, topK)))
        return (top, elapsedMs, nil)
    }

    static func formatContextBlock(hits: [KBSearchHit]) -> String {
        guard !hits.isEmpty else { return "" }
        let lines = hits.enumerated().map { idx, h in
            String(format: "[资料 %d · %@#%d · 相似度 %.2f]\n%@", idx + 1, h.docTitle, h.chunkIndex, h.score, h.text)
        }
        return "以下是从本地离线知识库检索到的高相关片段，请优先依据这些事实准确作答；若资料未提及，请如实说明：\n\n" + lines.joined(separator: "\n\n")
    }

    static func chunkText(_ raw: String, maxChars: Int = 240, overlapChars: Int = 36) -> [String] {
        let normalized = raw
            .replacingOccurrences(of: "\r\n", with: "\n")
            .replacingOccurrences(of: "\r", with: "\n")
        let paragraphs = normalized
            .components(separatedBy: "\n\n")
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }

        var result: [String] = []
        var buffer = ""

        func flushBuffer() {
            let trimmed = buffer.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty { result.append(trimmed) }
            buffer = ""
        }

        for para in paragraphs {
            if para.count <= maxChars {
                if buffer.isEmpty {
                    buffer = para
                } else if buffer.count + 2 + para.count <= maxChars {
                    buffer += "\n" + para
                } else {
                    flushBuffer()
                    buffer = para
                }
            } else {
                flushBuffer()
                let chars = Array(para)
                var start = 0
                let step = max(40, maxChars - overlapChars)
                while start < chars.count {
                    let end = min(chars.count, start + maxChars)
                    let slice = String(chars[start..<end]).trimmingCharacters(in: .whitespacesAndNewlines)
                    if !slice.isEmpty { result.append(slice) }
                    if end >= chars.count { break }
                    start += step
                }
            }
        }
        flushBuffer()
        return result
    }

    private func loadFromDisk() {
        guard let data = try? Data(contentsOf: storeURL),
              let payload = try? JSONDecoder().decode(KBPersistedPayload.self, from: data) else {
            return
        }
        self.embeddingModelID = payload.embeddingModelID
        self.embeddingDim = payload.embeddingDim
        self.documents = payload.documents
        self.chunks = payload.chunks
    }

    private func saveToDisk() {
        let payload = KBPersistedPayload(
            embeddingModelID: embeddingModelID,
            embeddingDim: embeddingDim,
            documents: documents,
            chunks: chunks
        )
        if let data = try? JSONEncoder().encode(payload) {
            try? data.write(to: storeURL, options: .atomic)
        }
    }
}
