import Foundation
import Network
import UIKit

/// Opt-in on-device OpenAI-compatible HTTP server (GET /health, GET /v1/models, POST /v1/chat/completions
/// with both JSON and SSE streaming) built purely with Apple Network.framework in the Showcase app layer.
/// OFF by default; defaults to 127.0.0.1 loopback with an explicit toggle for LAN access.
@MainActor
final class LocalApiServer: ObservableObject {
    @Published var isRunning: Bool = false
    @Published var port: UInt16 = 8080
    @Published var allowLAN: Bool = false
    @Published var apiKey: String = "prt_" + UUID().uuidString.replacingOccurrences(of: "-", with: "").lowercased().prefix(20)
    @Published var endpointURL: String = "http://127.0.0.1:8080/v1"
    @Published var requestCount: Int = 0
    @Published var lastStatus: String = "Stopped"

    private var listener: NWListener?
    private let queue = DispatchQueue(label: "org.pocketrt.localapi", qos: .userInitiated)
    private let activeConnLock = NSLock()
    nonisolated(unsafe) private var activeConnections: Int = 0
    private weak var engine: EngineManager?

    func attach(engine: EngineManager) {
        self.engine = engine
    }

    func start() {
        stop()
        do {
            let params = NWParameters.tcp
            if !allowLAN {
                params.requiredLocalEndpoint = NWEndpoint.hostPort(
                    host: NWEndpoint.Host("127.0.0.1"),
                    port: NWEndpoint.Port(rawValue: port) ?? 8080
                )
            }
            let nwPort = NWEndpoint.Port(rawValue: port) ?? 8080
            let l = allowLAN ? try NWListener(using: params, on: nwPort) : try NWListener(using: params)
            l.stateUpdateHandler = { [weak self] st in
                Task { @MainActor [weak self] in
                    guard let self else { return }
                    switch st {
                    case .ready:
                        self.isRunning = true
                        let host = self.allowLAN ? (Self.deviceWifiIP() ?? "127.0.0.1") : "127.0.0.1"
                        self.endpointURL = "http://\(host):\(self.port)/v1"
                        self.lastStatus = "Listening on \(host):\(self.port)"
                    case .failed(let err):
                        self.isRunning = false
                        self.lastStatus = "Failed: \(err.localizedDescription)"
                    case .cancelled:
                        self.isRunning = false
                        self.lastStatus = "Stopped"
                    default:
                        break
                    }
                }
            }
            l.newConnectionHandler = { [weak self] conn in
                self?.handleConnection(conn)
            }
            l.start(queue: queue)
            self.listener = l
        } catch {
            isRunning = false
            lastStatus = "Bind error: \(error.localizedDescription)"
        }
    }

    func stop() {
        listener?.cancel()
        listener = nil
        isRunning = false
        lastStatus = "Stopped"
    }

    var curlExample: String {
        let modelId = engine?.selectedModel?.displayName ?? "local-model"
        let authLine = allowLAN ? "\n  -H \"Authorization: Bearer \(apiKey)\" \\" : ""
        return """
        curl \(endpointURL)/chat/completions \\\(authLine)
          -H "Content-Type: application/json" \\
          -d '{"model":"\(modelId)","stream":true,"messages":[{"role":"user","content":"Hello from PocketRT"}]}'
        """
    }

    private nonisolated func handleConnection(_ conn: NWConnection) {
        activeConnLock.lock()
        if activeConnections >= 4 {
            activeConnLock.unlock()
            conn.cancel()
            return
        }
        activeConnections += 1
        activeConnLock.unlock()
        conn.stateUpdateHandler = { [weak self] st in
            switch st {
            case .cancelled, .failed:
                guard let self else { return }
                self.activeConnLock.lock()
                self.activeConnections = max(0, self.activeConnections - 1)
                self.activeConnLock.unlock()
            default:
                break
            }
        }
        conn.start(queue: queue)
        receiveHTTPRequest(conn: conn, buffer: Data())
    }

    private nonisolated func receiveHTTPRequest(conn: NWConnection, buffer: Data) {
        conn.receive(minimumIncompleteLength: 1, maximumLength: 65536) { [weak self] data, _, isComplete, err in
            guard let self else { conn.cancel(); return }
            if err != nil { conn.cancel(); return }
            var acc = buffer
            if let data { acc.append(data) }
            if acc.count > 16_777_216 {
                self.sendJSON(conn: conn, status: "413 Payload Too Large", body: "{\"error\":\"Body too large\"}")
                return
            }
            if let sep = acc.range(of: Data("\r\n\r\n".utf8)) {
                let headerData = acc[..<sep.lowerBound]
                let headerStr = String(data: headerData, encoding: .utf8) ?? ""
                guard let contentLen = Self.parseContentLength(headerStr), contentLen >= 0 else {
                    self.sendJSON(conn: conn, status: "400 Bad Request", body: "{\"error\":\"Invalid Content-Length\"}")
                    return
                }
                if contentLen > 16_777_216 {
                    self.sendJSON(conn: conn, status: "413 Payload Too Large", body: "{\"error\":\"Body too large\"}")
                    return
                }
                let bodyStart = sep.upperBound
                let currentBodyLen = acc.count - bodyStart
                if currentBodyLen >= contentLen {
                    let bodyData = acc.subdata(in: bodyStart..<(bodyStart + contentLen))
                    self.dispatchHTTP(conn: conn, header: headerStr, body: bodyData)
                    return
                } else if isComplete {
                    self.sendJSON(conn: conn, status: "400 Bad Request", body: "{\"error\":\"Incomplete request body\"}")
                    return
                }
            } else if acc.count > 32768 {
                self.sendJSON(conn: conn, status: "431 Request Header Fields Too Large", body: "{\"error\":\"Header too large\"}")
                return
            }
            if isComplete {
                conn.cancel()
            } else {
                self.receiveHTTPRequest(conn: conn, buffer: acc)
            }
        }
    }

    private nonisolated func dispatchHTTP(conn: NWConnection, header: String, body: Data) {
        let firstLine = header.components(separatedBy: "\r\n").first ?? ""
        let parts = firstLine.components(separatedBy: " ")
        let method = parts.count > 0 ? parts[0] : "GET"
        let path = parts.count > 1 ? parts[1] : "/"

        if method == "OPTIONS" {
            let resp = "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nConnection: close\r\n\r\n"
            sendRawAndClose(conn: conn, data: Data(resp.utf8))
            return
        }

        Task { @MainActor [weak self] in
            guard let self else { conn.cancel(); return }
            if self.allowLAN {
                let expected = "Bearer \(self.apiKey)"
                if Self.parseAuthorization(header) != expected {
                    self.sendJSON(conn: conn, status: "401 Unauthorized", body: "{\"error\":\"Missing or invalid Bearer token for LAN access\"}")
                    return
                }
            }
            self.requestCount += 1
            guard let eng = self.engine else {
                self.sendJSON(conn: conn, status: "503 Service Unavailable", body: "{\"error\":\"Engine unavailable\"}")
                return
            }
            let modelName = eng.selectedModel?.displayName ?? "none"
            if path == "/health" || path == "/" {
                let j = "{\"status\":\"ok\",\"engine\":\"PocketRT\",\"version\":\"\(String(cString: prt_version_string()))\",\"model\":\"\(Self.jsonEscape(modelName))\"}"
                self.sendJSON(conn: conn, status: "200 OK", body: j)
                return
            }
            if path == "/v1/models" {
                let modelsJSON = eng.models.map { m in
                    "{\"id\":\"\(Self.jsonEscape(m.displayName))\",\"object\":\"model\",\"owned_by\":\"pocketrt\"}"
                }.joined(separator: ",")
                self.sendJSON(conn: conn, status: "200 OK", body: "{\"object\":\"list\",\"data\":[\(modelsJSON)]}")
                return
            }
            if method == "POST" && path.hasPrefix("/v1/chat/completions") {
                guard let obj = try? JSONSerialization.jsonObject(with: body) as? [String: Any],
                      let msgs = obj["messages"] as? [[String: Any]] else {
                    self.sendJSON(conn: conn, status: "400 Bad Request", body: "{\"error\":\"Invalid OpenAI messages payload\"}")
                    return
                }
                guard let selModel = eng.selectedModel else {
                    self.sendJSON(conn: conn, status: "400 Bad Request", body: "{\"error\":\"No local GGUF model selected\"}")
                    return
                }
                guard !eng.isRunning && !eng.isLoadingModel else {
                    self.sendJSON(conn: conn, status: "429 Too Many Requests", body: "{\"error\":\"Engine busy\"}")
                    return
                }

                let stream = (obj["stream"] as? Bool) ?? false
                let maxTok = UInt32(max(16, min(2048, (obj["max_tokens"] as? Int) ?? 256)))
                let temp = (obj["temperature"] as? NSNumber)?.floatValue ?? eng.temperature
                let topK = (obj["top_k"] as? NSNumber).map { UInt32(max(0, $0.intValue)) }
                let topP = (obj["top_p"] as? NSNumber)?.floatValue
                let minP = (obj["min_p"] as? NSNumber)?.floatValue
                let repPen = ((obj["repetition_penalty"] as? NSNumber) ?? (obj["repeat_penalty"] as? NSNumber))?.floatValue
                let parsed = Self.parseOpenAIMessages(msgs)
                if let imgErr = parsed.error {
                    self.sendJSON(conn: conn, status: "400 Bad Request", body: "{\"error\":\"\(Self.jsonEscape(imgErr))\"}")
                    return
                }
                let chatMsgs = parsed.messages
                let apiImages = parsed.images
                if !apiImages.isEmpty && !selModel.isMultimodal {
                    self.sendJSON(conn: conn, status: "400 Bad Request", body: "{\"error\":\"Selected model has no multimodal mmproj loaded\"}")
                    return
                }
                let fallbackPrompt = chatMsgs.last?.content ?? ""
                let reqId = "chatcmpl-\(UUID().uuidString.prefix(8))"
                let created = Int(Date().timeIntervalSince1970)
                self.lastStatus = "Serving \(stream ? "SSE" : "JSON") · \(modelName)"

                if stream {
                    let sseHdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n"
                    conn.send(content: Data(sseHdr.utf8), completion: .idempotent)
                    let res = await eng.runInference(
                        image: apiImages.first,
                        images: apiImages,
                        prompt: fallbackPrompt,
                        chatMessages: chatMsgs,
                        jsonSchema: nil,
                        maxTokens: maxTok,
                        streamToUI: false,
                        continueConversation: false,
                        allowPrefixReuse: apiImages.isEmpty,
                        temperatureOverride: temp,
                        topKOverride: topK,
                        topPOverride: topP,
                        minPOverride: minP,
                        repeatPenaltyOverride: repPen,
                        onTokenStream: { piece in
                            let chunk = "data: {\"id\":\"\(reqId)\",\"object\":\"chat.completion.chunk\",\"created\":\(created),\"model\":\"\(Self.jsonEscape(modelName))\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"\(Self.jsonEscape(piece))\"},\"finish_reason\":null}]}\n\n"
                            conn.send(content: Data(chunk.utf8), completion: .idempotent)
                        }
                    )
                    let done = "data: {\"id\":\"\(reqId)\",\"object\":\"chat.completion.chunk\",\"created\":\(created),\"model\":\"\(Self.jsonEscape(modelName))\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n"
                    self.lastStatus = String(format: "200 SSE · %.1f tok/s", res.telemetry.effectiveTokPerSec)
                    self.sendRawAndClose(conn: conn, data: Data(done.utf8))
                } else {
                    let res = await eng.runInference(
                        image: apiImages.first,
                        images: apiImages,
                        prompt: fallbackPrompt,
                        chatMessages: chatMsgs,
                        jsonSchema: nil,
                        maxTokens: maxTok,
                        streamToUI: false,
                        continueConversation: false,
                        allowPrefixReuse: apiImages.isEmpty,
                        temperatureOverride: temp,
                        topKOverride: topK,
                        topPOverride: topP,
                        minPOverride: minP,
                        repeatPenaltyOverride: repPen
                    )
                    let out = res.text.trimmingCharacters(in: .whitespacesAndNewlines)
                    let json = "{\"id\":\"\(reqId)\",\"object\":\"chat.completion\",\"created\":\(created),\"model\":\"\(Self.jsonEscape(modelName))\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"\(Self.jsonEscape(out))\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":\(res.telemetry.promptTokens),\"completion_tokens\":\(res.telemetry.generatedTokens),\"total_tokens\":\(res.telemetry.promptTokens + res.telemetry.generatedTokens)}}"
                    self.lastStatus = String(format: "200 JSON · %.1f tok/s", res.telemetry.effectiveTokPerSec)
                    self.sendJSON(conn: conn, status: "200 OK", body: json)
                }
                return
            }

            if method == "POST" && path.hasPrefix("/v1/embeddings") {
                guard let obj = try? JSONSerialization.jsonObject(with: body) as? [String: Any] else {
                    self.sendJSON(conn: conn, status: "400 Bad Request", body: "{\"error\":\"Invalid JSON body\"}")
                    return
                }
                var texts: [String] = []
                if let single = obj["input"] as? String, !single.isEmpty {
                    texts = [single]
                } else if let arr = obj["input"] as? [Any] {
                    for item in arr {
                        guard let s = item as? String else {
                            self.sendJSON(conn: conn, status: "400 Bad Request", body: "{\"error\":\"input array items must be strings\"}")
                            return
                        }
                        texts.append(s)
                    }
                }
                guard !texts.isEmpty else {
                    self.sendJSON(conn: conn, status: "400 Bad Request", body: "{\"error\":\"Missing or empty input\"}")
                    return
                }
                guard eng.selectedModel != nil else {
                    self.sendJSON(conn: conn, status: "400 Bad Request", body: "{\"error\":\"No local GGUF model selected\"}")
                    return
                }
                guard !eng.isRunning && !eng.isLoadingModel else {
                    self.sendJSON(conn: conn, status: "429 Too Many Requests", body: "{\"error\":\"Engine busy\"}")
                    return
                }
                let poolStr = ((obj["pooling"] as? String) ?? "auto").lowercased()
                let pool: prt_pooling_type_t
                switch poolStr {
                case "mean": pool = PRT_POOLING_MEAN
                case "cls":  pool = PRT_POOLING_CLS
                case "last": pool = PRT_POOLING_LAST
                default:     pool = PRT_POOLING_AUTO
                }
                self.lastStatus = "Serving /v1/embeddings · \(modelName)"
                let embRes = await eng.embedTexts(texts, pooling: pool, normalize: true)
                if let err = embRes.error {
                    self.lastStatus = "500 Embeddings · \(err)"
                    self.sendJSON(conn: conn, status: "500 Internal Server Error", body: "{\"error\":\"\(Self.jsonEscape(err))\"}")
                    return
                }
                let dataEntries = embRes.vectors.enumerated().map { idx, vec in
                    let floats = vec.map { String(format: "%.6f", $0) }.joined(separator: ",")
                    return "{\"object\":\"embedding\",\"index\":\(idx),\"embedding\":[\(floats)]}"
                }.joined(separator: ",")
                let json = "{\"object\":\"list\",\"data\":[\(dataEntries)],\"model\":\"\(Self.jsonEscape(modelName))\",\"usage\":{\"prompt_tokens\":\(embRes.promptTokens),\"total_tokens\":\(embRes.promptTokens)}}"
                self.lastStatus = "200 Embeddings · \(embRes.vectors.count) vec"
                self.sendJSON(conn: conn, status: "200 OK", body: json)
                return
            }

            self.sendJSON(conn: conn, status: "404 Not Found", body: "{\"error\":\"Route not found\"}")
        }
    }

    private nonisolated func sendJSON(conn: NWConnection, status: String, body: String) {
        let bodyBytes = Data(body.utf8)
        let hdr = "HTTP/1.1 \(status)\r\nContent-Type: application/json\r\nContent-Length: \(bodyBytes.count)\r\nConnection: close\r\n\r\n"
        var payload = Data(hdr.utf8)
        payload.append(bodyBytes)
        sendRawAndClose(conn: conn, data: payload)
    }

    private nonisolated static func parseAuthorization(_ header: String) -> String? {
        for line in header.components(separatedBy: "\r\n") {
            if line.lowercased().hasPrefix("authorization:") {
                return line.dropFirst(14).trimmingCharacters(in: .whitespaces)
            }
        }
        return nil
    }

    private nonisolated func sendRawAndClose(conn: NWConnection, data: Data) {
        conn.send(content: data, completion: .contentProcessed { _ in
            conn.cancel()
        })
    }

    private nonisolated static func parseContentLength(_ header: String) -> Int? {
        for line in header.components(separatedBy: "\r\n") {
            let low = line.lowercased()
            if low.hasPrefix("content-length:") {
                let raw = line.dropFirst(15).trimmingCharacters(in: .whitespaces)
                return Int(raw)
            }
        }
        return 0
    }

    private nonisolated static func decodeDataURLImage(_ rawURL: String) -> UIImage? {
        let trimmed = rawURL.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.lowercased().hasPrefix("data:image/"),
              let comma = trimmed.firstIndex(of: ",") else { return nil }
        let b64 = String(trimmed[trimmed.index(after: comma)...])
        guard let data = Data(base64Encoded: b64, options: .ignoreUnknownCharacters) else { return nil }
        return UIImage(data: data)
    }

    private nonisolated static func parseOpenAIMessages(
        _ messages: [[String: Any]]
    ) -> (messages: [(role: String, content: String)], images: [UIImage], error: String?) {
        var out: [(role: String, content: String)] = []
        var images: [UIImage] = []
        out.reserveCapacity(messages.count)
        for m in messages {
            let role = (m["role"] as? String) ?? "user"
            if let s = m["content"] as? String {
                out.append((role: role, content: s))
            } else if let parts = m["content"] as? [[String: Any]] {
                var segments: [String] = []
                for part in parts {
                    let ptype = (part["type"] as? String) ?? ""
                    if ptype == "text", let t = part["text"] as? String {
                        segments.append(t)
                    } else if ptype == "image_url" {
                        let urlStr: String?
                        if let dict = part["image_url"] as? [String: Any] {
                            urlStr = dict["url"] as? String
                        } else {
                            urlStr = part["image_url"] as? String
                        }
                        guard let u = urlStr, let img = decodeDataURLImage(u) else {
                            return ([], [], "Invalid or unsupported image_url (expected data:image/...;base64,...)")
                        }
                        images.append(img)
                        segments.append("<image>")
                    }
                }
                out.append((role: role, content: segments.joined(separator: "\n")))
            } else {
                out.append((role: role, content: ""))
            }
        }
        return (out, images, nil)
    }

    private nonisolated static func jsonEscape(_ s: String) -> String {
        var out = ""
        out.reserveCapacity(s.count + 8)
        for ch in s {
            switch ch {
            case "\"": out += "\\\""
            case "\\": out += "\\\\"
            case "\n": out += "\\n"
            case "\r": out += "\\r"
            case "\t": out += "\\t"
            default: out.append(ch)
            }
        }
        return out
    }

    private static func deviceWifiIP() -> String? {
        var ifaddr: UnsafeMutablePointer<ifaddrs>?
        guard getifaddrs(&ifaddr) == 0, let first = ifaddr else { return nil }
        defer { freeifaddrs(ifaddr) }
        var cur: UnsafeMutablePointer<ifaddrs>? = first
        while let ptr = cur {
            let flags = Int32(ptr.pointee.ifa_flags)
            let addr = ptr.pointee.ifa_addr
            if (flags & (IFF_UP | IFF_RUNNING | IFF_LOOPBACK)) == (IFF_UP | IFF_RUNNING),
               let addr, addr.pointee.sa_family == UInt8(AF_INET) {
                let name = String(cString: ptr.pointee.ifa_name)
                if name == "en0" || name == "en1" {
                    var host = [CChar](repeating: 0, count: Int(NI_MAXHOST))
                    if getnameinfo(addr, socklen_t(addr.pointee.sa_len), &host, socklen_t(host.count), nil, 0, NI_NUMERICHOST) == 0 {
                        return String(cString: host)
                    }
                }
            }
            cur = ptr.pointee.ifa_next
        }
        return nil
    }
}
