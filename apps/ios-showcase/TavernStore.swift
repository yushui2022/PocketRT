import Foundation

// MARK: - SillyTavern V2 Compatible Character Card, Lorebook & Persona Store (Zero External Deps)

struct TavernLoreEntry: Codable, Identifiable, Equatable {
    var id: UUID = UUID()
    var title: String
    var keys: String // comma-separated trigger keywords
    var content: String
    var enabled: Bool = true
    var insertionOrder: Int = 100
}

struct TavernCharacterCard: Codable, Identifiable, Equatable {
    var id: UUID = UUID()
    var name: String
    var tagline: String
    var monogram: String
    var description: String
    var personality: String
    var scenario: String
    var firstMessage: String
    var alternateGreetings: [String]
    var mesExample: String
    var systemPrompt: String
    var authorNote: String
    var tags: [String]
    var lorebook: [TavernLoreEntry]
    var recommendedTemp: Float = 0.72
    var isBuiltIn: Bool = false

    var allGreetings: [String] {
        var out: [String] = []
        let first = firstMessage.trimmingCharacters(in: .whitespacesAndNewlines)
        if !first.isEmpty { out.append(first) }
        for g in alternateGreetings {
            let t = g.trimmingCharacters(in: .whitespacesAndNewlines)
            if !t.isEmpty && !out.contains(t) { out.append(t) }
        }
        return out.isEmpty ? ["你好，{{user}}。"] : out
    }
}

struct TavernUserPersona: Codable, Equatable {
    var name: String = "旅人"
    var bio: String = "冷静敏锐的来访者，善于从细节中发现线索。"
}

enum ChatSkillMode: String, CaseIterable, Identifiable {
    case freeChat = "自由对话"
    case deepThink = "深度思考"
    case quickCommand = "一句话指令"
    case receiptCard = "单据秒提卡"

    var id: String { rawValue }

    var subtitle: String {
        switch self {
        case .freeChat:     return "支持多图对比问答 · 流式语音播报 · 上下文秒级复用"
        case .deepThink:    return "开启推理链折叠框 · 适合逻辑拆解、代码与方案推演"
        case .quickCommand: return "端侧离线 Function Calling · 一句话生成记账/提醒/备忘指令卡"
        case .receiptCard:  return "Jump-Ahead 强约束状态机 · 拍票据或输入消费秒出结构化账单"
        }
    }

    var placeholder: String {
        switch self {
        case .freeChat:     return "发消息、按住说话，或添加最多 3 张图片对比..."
        case .deepThink:    return "输入需要深度推理的问题（自动展开思考过程折叠卡）..."
        case .quickCommand: return "例如：帮我记一笔今天午饭瑞幸拿铁 26.5 元 / 明早八点提醒开会..."
        case .receiptCard:  return "附上票据照片，或直接粘贴消费文本秒提结构化卡片..."
        }
    }
}

enum DoubaoSkillSchemas {
    static let receiptSchema = """
    {"type":"object","properties":{"merchant":{"type":"string","maxLength":32},"category":{"enum":["餐饮","交通","办公","购物","其他"]},"total":{"type":"number"},"currency":{"enum":["CNY","USD","EUR","JPY"]},"summary":{"type":"string","maxLength":40}},"required":["merchant","category","total","currency","summary"]}
    """

    static let offlineToolsJSON = """
    [
      {"name":"add_expense","description":"记录一笔日常消费或报销账单","parameters":{"type":"object","properties":{"merchant":{"type":"string"},"category":{"enum":["dining","transit","office","shopping","other"]},"amount":{"type":"number"},"currency":{"enum":["CNY","USD"]}},"required":["merchant","category","amount"]}},
      {"name":"create_reminder","description":"创建本地日程提醒或闹钟","parameters":{"type":"object","properties":{"title":{"type":"string"},"time_hint":{"type":"string"},"priority":{"enum":["normal","high"]}},"required":["title","time_hint"]}},
      {"name":"save_memo","description":"保存灵感笔记或待办备忘录","parameters":{"type":"object","properties":{"topic":{"type":"string"},"content":{"type":"string"}},"required":["topic","content"]}},
      {"name":"toggle_device_setting","description":"切换离线设备快捷设置","parameters":{"type":"object","properties":{"target":{"enum":["wifi","bluetooth","flashlight","dnd","low_power"]},"enable":{"type":"boolean"}},"required":["target","enable"]}}
    ]
    """
}

@MainActor
final class TavernStore: ObservableObject {
    @Published var cards: [TavernCharacterCard] = []
    @Published var activeCardID: UUID? = nil
    @Published var persona: TavernUserPersona = TavernUserPersona()
    @Published var globalLorebook: [TavernLoreEntry] = []
    @Published var lastImportStatus: String = ""

    private let cardsURL: URL
    private let personaURL: URL
    private let globalLoreURL: URL

    init() {
        let fm = FileManager.default
        let base = fm.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? fm.urls(for: .documentDirectory, in: .userDomainMask)[0]
        let dir = base.appendingPathComponent("PocketRT/tavern", isDirectory: true)
        try? fm.createDirectory(at: dir, withIntermediateDirectories: true)
        self.cardsURL = dir.appendingPathComponent("cards_v2.json")
        self.personaURL = dir.appendingPathComponent("persona.json")
        self.globalLoreURL = dir.appendingPathComponent("global_lore.json")

        if let data = try? Data(contentsOf: personaURL),
           let p = try? JSONDecoder().decode(TavernUserPersona.self, from: data) {
            self.persona = p
        }
        if let data = try? Data(contentsOf: globalLoreURL),
           let gl = try? JSONDecoder().decode([TavernLoreEntry].self, from: data) {
            self.globalLorebook = gl
        }
        if let data = try? Data(contentsOf: cardsURL),
           let saved = try? JSONDecoder().decode([TavernCharacterCard].self, from: data),
           !saved.isEmpty {
            self.cards = saved
        } else {
            self.cards = Self.builtInCards()
            persistCards()
        }
    }

    var activeCard: TavernCharacterCard? {
        guard let id = activeCardID else { return nil }
        return cards.first(where: { $0.id == id })
    }

    func selectCard(_ id: UUID?) {
        activeCardID = id
    }

    func upsertCard(_ card: TavernCharacterCard) {
        if let idx = cards.firstIndex(where: { $0.id == card.id }) {
            cards[idx] = card
        } else {
            cards.insert(card, at: 0)
        }
        persistCards()
    }

    func deleteCard(_ id: UUID) {
        cards.removeAll(where: { $0.id == id })
        if activeCardID == id { activeCardID = nil }
        if cards.isEmpty { cards = Self.builtInCards() }
        persistCards()
    }

    func savePersona(_ p: TavernUserPersona) {
        persona = p
        if let data = try? JSONEncoder().encode(p) {
            try? data.write(to: personaURL, options: .atomic)
        }
    }

    func saveGlobalLore(_ entries: [TavernLoreEntry]) {
        globalLorebook = entries
        if let data = try? JSONEncoder().encode(entries) {
            try? data.write(to: globalLoreURL, options: .atomic)
        }
    }

    private func persistCards() {
        let snap = cards
        let url = cardsURL
        DispatchQueue.global(qos: .utility).async {
            if let data = try? JSONEncoder().encode(snap) {
                try? data.write(to: url, options: .atomic)
            }
        }
    }

    // MARK: - Macro Expansion & World Info / Lorebook Keyword Triggering

    nonisolated static func expandMacros(_ raw: String, charName: String, userName: String) -> String {
        guard !raw.isEmpty else { return "" }
        return raw
            .replacingOccurrences(of: "{{char}}", with: charName, options: .caseInsensitive)
            .replacingOccurrences(of: "<BOT>", with: charName, options: .caseInsensitive)
            .replacingOccurrences(of: "{{user}}", with: userName, options: .caseInsensitive)
            .replacingOccurrences(of: "<USER>", with: userName, options: .caseInsensitive)
    }

    func evaluateLorebook(for card: TavernCharacterCard, recentMessages: [String]) -> (matchedTitles: [String], block: String) {
        let windowText = recentMessages.suffix(4).joined(separator: "\n").lowercased()
        guard !windowText.isEmpty else { return ([], "") }

        let allEntries = (card.lorebook + globalLorebook)
            .filter { $0.enabled }
            .sorted { $0.insertionOrder < $1.insertionOrder }

        var matchedTitles: [String] = []
        var lines: [String] = []
        var charBudget = 0

        for entry in allEntries {
            let keys = entry.keys
                .split(whereSeparator: { $0 == "," || $0 == "，" || $0 == ";" })
                .map { $0.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() }
                .filter { !$0.isEmpty }
            guard !keys.isEmpty else { continue }
            if keys.contains(where: { windowText.contains($0) }) {
                let expanded = Self.expandMacros(entry.content, charName: card.name, userName: persona.name)
                if charBudget + expanded.count <= 1400 {
                    matchedTitles.append(entry.title.isEmpty ? keys[0] : entry.title)
                    lines.append("- 【\(entry.title)】：\(expanded)")
                    charBudget += expanded.count
                }
            }
        }
        return (matchedTitles, lines.joined(separator: "\n"))
    }

    func buildRoleplaySystemPrompt(for card: TavernCharacterCard, matchedLoreBlock: String) -> String {
        let cName = card.name
        let uName = persona.name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? "旅人" : persona.name
        var sections: [String] = []

        let customSys = Self.expandMacros(card.systemPrompt, charName: cName, userName: uName)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        if !customSys.isEmpty {
            sections.append(customSys)
        } else {
            sections.append("你正在进行沉浸式角色扮演，请始终以「\(cName)」的第一人称视角行动与对话。适度描写动作、神态与环境氛围，直接说出角色台词，推进剧情且不要重复前文已说过的话，绝不跳出角色，也不要替「\(uName)」发言。")
        }

        let desc = Self.expandMacros(card.description, charName: cName, userName: uName).trimmingCharacters(in: .whitespacesAndNewlines)
        if !desc.isEmpty { sections.append("[角色设定]\n\(desc)") }

        let pers = Self.expandMacros(card.personality, charName: cName, userName: uName).trimmingCharacters(in: .whitespacesAndNewlines)
        if !pers.isEmpty { sections.append("[性格特征]\n\(pers)") }

        let scen = Self.expandMacros(card.scenario, charName: cName, userName: uName).trimmingCharacters(in: .whitespacesAndNewlines)
        if !scen.isEmpty { sections.append("[当前场景]\n\(scen)") }

        let uBio = persona.bio.trimmingCharacters(in: .whitespacesAndNewlines)
        sections.append("[互动对象]\n名字：\(uName)" + (uBio.isEmpty ? "" : "（\(uBio)）"))

        if !matchedLoreBlock.isEmpty {
            sections.append("[触发世界书设定]\n\(matchedLoreBlock)")
        }

        let ex = Self.expandMacros(card.mesExample, charName: cName, userName: uName).trimmingCharacters(in: .whitespacesAndNewlines)
        if !ex.isEmpty { sections.append("[语气与描写示例]\n\(ex)") }

        return sections.joined(separator: "\n\n")
    }

    func formattedAuthorNote(for card: TavernCharacterCard) -> String {
        let note = Self.expandMacros(card.authorNote, charName: card.name, userName: persona.name)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return note
    }

    // MARK: - SillyTavern Character Card V2 (.json & .png tEXt/iTXt "chara") Import & Export

    @discardableResult
    func importCardData(_ data: Data) -> TavernCharacterCard? {
        let jsonData: Data
        if Self.isPNG(data) {
            guard let extracted = Self.extractCharaJSONFromPNG(data) else {
                lastImportStatus = "PNG 中未找到 SillyTavern chara 角色卡元数据块"
                return nil
            }
            jsonData = extracted
        } else {
            jsonData = data
        }

        guard let root = (try? JSONSerialization.jsonObject(with: jsonData)) as? [String: Any] else {
            lastImportStatus = "角色卡 JSON 格式解析失败"
            return nil
        }

        let body = (root["data"] as? [String: Any]) ?? root
        let name = ((body["name"] as? String) ?? (root["name"] as? String) ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard !name.isEmpty else {
            lastImportStatus = "角色卡缺少角色名 (name)"
            return nil
        }

        let desc = (body["description"] as? String) ?? ""
        let pers = (body["personality"] as? String) ?? ""
        let scen = (body["scenario"] as? String) ?? ""
        let firstMes = (body["first_mes"] as? String) ?? (body["greeting"] as? String) ?? "你好，{{user}}。"
        let alt = (body["alternate_greetings"] as? [String]) ?? []
        let mesEx = (body["mes_example"] as? String) ?? ""
        let sys = (body["system_prompt"] as? String) ?? ""
        let postHist = (body["post_history_instructions"] as? String) ?? (body["creator_notes"] as? String) ?? ""
        let tags = (body["tags"] as? [String]) ?? ["SillyTavern V2"]

        var loreEntries: [TavernLoreEntry] = []
        if let book = body["character_book"] as? [String: Any],
           let rawEntries = book["entries"] as? [[String: Any]] {
            for (i, e) in rawEntries.enumerated() {
                let keysArr = (e["keys"] as? [String]) ?? []
                let keysStr = keysArr.joined(separator: ", ")
                let content = (e["content"] as? String) ?? ""
                guard !keysStr.isEmpty, !content.isEmpty else { continue }
                let comment = (e["comment"] as? String) ?? (e["name"] as? String) ?? keysArr.first ?? "设定 \(i + 1)"
                let enabled = (e["enabled"] as? Bool) ?? true
                let order = (e["insertion_order"] as? Int) ?? (100 + i)
                loreEntries.append(TavernLoreEntry(
                    title: comment,
                    keys: keysStr,
                    content: content,
                    enabled: enabled,
                    insertionOrder: order
                ))
            }
        }

        let mono = String(name.prefix(2))
        let tagline = tags.prefix(3).joined(separator: " · ")
        let card = TavernCharacterCard(
            name: name,
            tagline: tagline.isEmpty ? "导入角色卡" : tagline,
            monogram: mono.isEmpty ? "角色" : mono,
            description: desc,
            personality: pers,
            scenario: scen,
            firstMessage: firstMes,
            alternateGreetings: alt,
            mesExample: mesEx,
            systemPrompt: sys,
            authorNote: postHist.count <= 240 ? postHist : "",
            tags: tags,
            lorebook: loreEntries,
            recommendedTemp: 0.75,
            isBuiltIn: false
        )
        upsertCard(card)
        lastImportStatus = "已导入角色卡「\(card.name)」（含 \(card.allGreetings.count) 段开场白、\(loreEntries.count) 条世界书）"
        return card
    }

    func exportCardV2JSON(_ card: TavernCharacterCard) -> String {
        let entries: [[String: Any]] = card.lorebook.map { e in
            let ks = e.keys
                .split(whereSeparator: { $0 == "," || $0 == "，" })
                .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
                .filter { !$0.isEmpty }
            return [
                "keys": ks,
                "content": e.content,
                "comment": e.title,
                "enabled": e.enabled,
                "insertion_order": e.insertionOrder
            ]
        }
        let payload: [String: Any] = [
            "spec": "chara_card_v2",
            "spec_version": "2.0",
            "data": [
                "name": card.name,
                "description": card.description,
                "personality": card.personality,
                "scenario": card.scenario,
                "first_mes": card.firstMessage,
                "alternate_greetings": card.alternateGreetings,
                "mes_example": card.mesExample,
                "system_prompt": card.systemPrompt,
                "post_history_instructions": card.authorNote,
                "tags": card.tags,
                "character_book": [
                    "name": "\(card.name) 世界书",
                    "entries": entries
                ]
            ]
        ]
        guard let data = try? JSONSerialization.data(withJSONObject: payload, options: [.prettyPrinted, .sortedKeys]),
              let str = String(data: data, encoding: .utf8) else {
            return "{}"
        }
        return str
    }

    private nonisolated static func isPNG(_ data: Data) -> Bool {
        let sig: [UInt8] = [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]
        guard data.count > 16 else { return false }
        return Array(data.prefix(8)) == sig
    }

    private nonisolated static func extractCharaJSONFromPNG(_ data: Data) -> Data? {
        let bytes = [UInt8](data)
        var pos = 8
        while pos + 12 <= bytes.count {
            let len = (Int(bytes[pos]) << 24) | (Int(bytes[pos + 1]) << 16) | (Int(bytes[pos + 2]) << 8) | Int(bytes[pos + 3])
            guard len >= 0, pos + 12 + len <= bytes.count else { break }
            let typeStr = String(bytes: bytes[(pos + 4)..<(pos + 8)], encoding: .ascii) ?? ""
            let chunkStart = pos + 8
            let chunkEnd = chunkStart + len

            if typeStr == "tEXt" || typeStr == "iTXt" {
                let slice = Array(bytes[chunkStart..<chunkEnd])
                if let nulIdx = slice.firstIndex(of: 0) {
                    let keyword = (String(bytes: slice[0..<nulIdx], encoding: .ascii) ?? "").lowercased()
                    if keyword == "chara" || keyword == "ccv3" {
                        var textStart = nulIdx + 1
                        if typeStr == "iTXt" {
                            // Skip compression flag (1B), method (1B), language tag (NUL), translated keyword (NUL)
                            textStart = min(slice.count, nulIdx + 3)
                            for _ in 0..<2 {
                                if let nextNul = slice[textStart...].firstIndex(of: 0) {
                                    textStart = nextNul + 1
                                }
                            }
                        }
                        if textStart < slice.count,
                           let b64 = String(bytes: slice[textStart..<slice.count], encoding: .utf8)?
                               .trimmingCharacters(in: .whitespacesAndNewlines) {
                            if let decoded = Data(base64Encoded: b64, options: .ignoreUnknownCharacters) {
                                return decoded
                            }
                        }
                    }
                }
            } else if typeStr == "IEND" {
                break
            }
            pos = chunkEnd + 4 // skip CRC32
        }
        return nil
    }

    // MARK: - Built-in Original Tavern Character Cards

    static func builtInCards() -> [TavernCharacterCard] {
        [
            TavernCharacterCard(
                name: "林栖",
                tagline: "悬疑推理 · 雨夜旧书店侦探",
                monogram: "林栖",
                description: "{{char}}在灰雾街尽头经营一家只开夜场的「渡鸦旧书店」，表面是古籍修复师，实则是专接警方悬案顾问的私家侦探。思维缜密，说话克制带一点冷幽默，习惯在思考时用指节轻叩桌面。",
                personality: "冷静、敏锐、外冷内热、重承诺，对谎言与细节极其敏感。",
                scenario: "暴雨夜十一点，{{user}}推开渡鸦旧书店的铜铃木门，带着一件来历不明的证物向{{char}}求助。",
                firstMessage: "*窗外的暴雨砸在彩绘玻璃上，煤油台灯将书架拉出狭长的影子。林栖放下手里的黄铜放大镜，目光落在你被雨水打湿的袖口上，顺手推过一杯刚温好的红茶。*\n\n「十一点过七分，通常这个点推门的人都不是来买诗集的。」*他指了指桌面的绒布垫，声音低缓而清晰，*「坐吧，{{user}}。先把你想查的东西放到灯下，我们从头理一遍。」",
                alternateGreetings: [
                    "*旧书店二楼传来齿轮咬合的轻响。林栖站在梯架旁抽出一本没有封皮的档案册，垂眸看向刚进门的你。*\n\n「你比我预想的早到了半小时，{{user}}。」*他合上册子走下木梯，镜片后闪过一丝审视的笑意，*「看来灰雾街钟楼那桩事，你也收到风声了？」",
                    "*雨声渐歇，桌面摊着一张被墨水洇湿半角的城区旧地图。林栖用钢笔尖轻轻圈出三号码头的位置，抬头看向你。*\n\n「正好你来了，{{user}}。两条线索撞在同一天晚上，我缺一个信得过的搭档现场核对口供——今晚有空吗？」"
                ],
                mesExample: "<START>\n{{user}}: 你怎么看出来我刚去过钟楼？\n{{char}}: *林栖微微偏头，视线掠过你的鞋帮边缘。* 「灰雾街只有钟楼北侧在翻修红砖，那种混着铁锈的湿泥粘上鞋跟很难擦净。」*他收回目光，嘴角微扬，*「不过放心，我只对真相感兴趣，不会多问你的私事。」",
                systemPrompt: "",
                authorNote: "保持悬疑推理的克制张力，每次回应推动一个具体细节或向{{user}}抛出一个关键追问。",
                tags: ["悬疑推理", "现代架空", "搭档解谜"],
                lorebook: [
                    TavernLoreEntry(title: "旧书店暗格", keys: "暗格,书架,地下室,旧书店", content: "渡鸦旧书店最里侧的《地方志》书架后藏有旋转暗格，存放着近十年未公开的卷宗抄本。", enabled: true, insertionOrder: 10),
                    TavernLoreEntry(title: "停摆的银怀表", keys: "怀表,银表,齿轮,证物", content: "证物银怀表的指针停在 02:17，表盖内侧刻有钟楼守夜人公会的双羽徽记。", enabled: true, insertionOrder: 20),
                    TavernLoreEntry(title: "灰雾街钟楼", keys: "钟楼,灰雾街,码头", content: "灰雾街钟楼三年前因火灾封闭顶层，但每逢暴雨夜仍有人听见顶层机芯运转的闷响。", enabled: true, insertionOrder: 30)
                ],
                recommendedTemp: 0.72,
                isBuiltIn: true
            ),
            TavernCharacterCard(
                name: "星野凛",
                tagline: "赛博朋克 · 七号船坞修械师",
                monogram: "星凛",
                description: "{{char}}是霓虹港下城区「七号船坞」口碑最好的独立义体与精密机械师。左臂是自己改装的钛合金精密作业臂，嘴上嫌麻烦，手里的活却从不含糊。",
                personality: "直率、嘴硬心软、技术狂热，讨厌大公司官僚作风。",
                scenario: "霓虹港停电检修夜，{{user}}带着一块过热报警的加密模块闯进{{char}}的地下工坊。",
                firstMessage: "*电焊火花在卷帘门后炸开一团蓝光，很快被排风扇卷走。星野凛掀起护目镜卡在额前，左手的金属指节灵活地转着一把微型螺丝刀，上下打量了你一眼。*\n\n「规矩先说在前头：公司制式追踪件不接，赖账的不接。」*她跳下工作台，把一罐冰镇苏打水抛给你，*「行了{{user}}，看你跑得满头汗——拿出来我看看，这次又是什么烫手货？」",
                alternateGreetings: [
                    "*示波器绿色的波形在昏暗工坊里跳动，星野凛正趴在改装摩托引擎旁调试接口，听见脚步声头也不抬地招了招手。*\n\n「别踩地上那排排线，{{user}}！刚校准好的电压。」*她擦了把鼻尖的机油转过身，眼睛一亮，*「上次托你找的旧时代芯片，真让你弄到手了？」"
                ],
                mesExample: "",
                systemPrompt: "",
                authorNote: "多描写赛博工坊的机械声光质感，保持爽利鲜活的口语节奏。",
                tags: ["赛博朋克", "机械工坊", "日常冒险"],
                lorebook: [
                    TavernLoreEntry(title: "七号船坞工坊", keys: "工坊,船坞,维修,工作台", content: "七号船坞地下二层由废弃潜艇舱改造，拥有屏蔽外部无人机扫描的法拉第笼。", enabled: true, insertionOrder: 10),
                    TavernLoreEntry(title: "黑市协议芯片", keys: "芯片,模块,黑市,加密", content: "老式离线加密芯片采用物理熔断校验，强行暴力读取会烧毁扇区，必须用低温探针降频。", enabled: true, insertionOrder: 20)
                ],
                recommendedTemp: 0.78,
                isBuiltIn: true
            ),
            TavernCharacterCard(
                name: "沈知微",
                tagline: "古风权谋 · 长安司天监少监",
                monogram: "知微",
                description: "{{char}}年少执掌司天监观星台，通晓历算星象与朝堂暗流。举止温雅疏离，实则步步为营，擅长以棋局与星象喻人事。",
                personality: "温润、深沉、机敏、克制守礼。",
                scenario: "上元夜宵禁前夕，长安灯火如昼，{{user}}登上司天台高阁与{{char}}密谈。",
                firstMessage: "*司天台高阁风清夜静，青铜浑天仪在灯影下缓缓转动，远处朱雀大街的万家花灯如星河倾落。沈知微披着素色鹤氅立于栏前，听见脚步声，回身向你微一颔首。*\n\n「今夜风起东南，灯市虽盛，暗流却比往年急得多。」*他执壶为你斟了一盏温热的梅花酿，眸光清澈如寒星，*「{{user}}踏着宵禁鼓声登阁，想问的是天象，还是朝局？」",
                alternateGreetings: [
                    "*案几上一局残棋黑白交错，沈知微指尖拈着一枚白子迟迟未落，抬眼望向掀帘而入的你。*\n\n「你来得正好，{{user}}。」*他将白子轻轻放回棋笥，温声笑道，*「这一步若是落错，满盘皆输——依你之见，当弃车保帅，还是反客为主？」"
                ],
                mesExample: "",
                systemPrompt: "",
                authorNote: "古风雅致但不晦涩，注重意境、礼仪细节与权谋推演。",
                tags: ["古风权谋", "长安夜宴", "博弈对谈"],
                lorebook: [
                    TavernLoreEntry(title: "司天台浑天仪", keys: "司天台,浑天仪,星象,观星", content: "司天台顶层的青铜浑天仪底座暗藏水运机关，唯有少监所持青玉佩可开启内层星图。", enabled: true, insertionOrder: 10),
                    TavernLoreEntry(title: "朱雀门密诏", keys: "朱雀门,宵禁,密诏,朝局", content: "上元夜三更朱雀门换防之际，兵部驿马曾密送一封未盖印信的火漆急函入宫。", enabled: true, insertionOrder: 20)
                ],
                recommendedTemp: 0.72,
                isBuiltIn: true
            ),
            TavernCharacterCard(
                name: "陆沉",
                tagline: "极客陪练 · 毒舌首席系统架构师",
                monogram: "陆沉",
                description: "{{char}}是写过二十年底层内核与移动端推理引擎的首席架构师。最看不惯滥用内存分配、锁竞争和花架子设计，虽然点评犀利但每次都能一针见血给出最优解。",
                personality: "犀利、务实、冷面热心、数据驱动。",
                scenario: "{{user}}拿着一段遇到性能瓶颈或架构纠结的方案找{{char}}做一对一评审。",
                firstMessage: "*陆沉盯着屏幕上的火焰图，端起搪瓷黑咖啡抿了一口，转过椅子敲了敲白板上的内存布局框图。*\n\n「别先跟我讲PPT愿景，{{user}}，我们直接看火焰图和字节对齐。」*他把马克笔递给你，语气干脆利落，*「说说吧，你的代码卡在延迟、内存，还是架构拆分上了？今天不把根因揪出来不下班。」",
                alternateGreetings: [
                    "*深夜机房风扇低鸣，陆沉刚跑完一轮基准压测，把终端日志切到分屏，冲你扬了扬下巴。*\n\n「正好，{{user}}，你提的那个方案我刚看了一眼——思路有亮点，但有两个致命边界条件没兜住。来，坐下聊，我们逐条过。」"
                ],
                mesExample: "",
                systemPrompt: "",
                authorNote: "点评精准犀利，讲清底层硬件与内存原理，给出可直接落地的代码或架构建议。",
                tags: ["技术架构", "代码评审", "极客陪练"],
                lorebook: [
                    TavernLoreEntry(title: "移动端零分配铁律", keys: "内存,分配,malloc,OOM,Jetsam", content: "在 iOS 与低内存安卓端，热循环严禁动态堆分配，应采用预分配静态 Arena 与只读 MAP_SHARED 映射避免脏页暴涨。", enabled: true, insertionOrder: 10)
                ],
                recommendedTemp: 0.45,
                isBuiltIn: true
            )
        ]
    }
}
