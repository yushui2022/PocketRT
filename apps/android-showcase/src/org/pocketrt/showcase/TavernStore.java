package org.pocketrt.showcase;

import android.content.Context;
import android.util.Base64;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;
import java.util.UUID;

/**
 * SillyTavern Character Card V2 (.json & .png tEXt/iTXt "chara") + World Info / Lorebook Store
 * and Doubao-style Offline Skill Schemas (100% zero external dependencies, +0.0 KB Core SDK).
 */
public final class TavernStore {

    public static final int SKILL_FREE_CHAT     = 0;
    public static final int SKILL_DEEP_THINK    = 1;
    public static final int SKILL_QUICK_COMMAND = 2;
    public static final int SKILL_RECEIPT_CARD  = 3;

    public static final String RECEIPT_JSON_SCHEMA =
            "{\"type\":\"object\",\"properties\":{\"merchant\":{\"type\":\"string\",\"maxLength\":32}," +
            "\"category\":{\"enum\":[\"餐饮\",\"交通\",\"办公\",\"购物\",\"其他\"]}," +
            "\"total\":{\"type\":\"number\"},\"currency\":{\"enum\":[\"CNY\",\"USD\",\"EUR\",\"JPY\"]}," +
            "\"summary\":{\"type\":\"string\",\"maxLength\":40}}," +
            "\"required\":[\"merchant\",\"category\",\"total\",\"currency\",\"summary\"]}";

    public static final String OFFLINE_TOOLS_JSON =
            "[{\"name\":\"add_expense\",\"description\":\"记录日常消费或报销账单\"," +
            "\"parameters\":{\"type\":\"object\",\"properties\":{\"merchant\":{\"type\":\"string\"}," +
            "\"category\":{\"enum\":[\"dining\",\"transit\",\"office\",\"shopping\",\"other\"]}," +
            "\"amount\":{\"type\":\"number\"},\"currency\":{\"enum\":[\"CNY\",\"USD\"]}}," +
            "\"required\":[\"merchant\",\"category\",\"amount\"]}}," +
            "{\"name\":\"create_reminder\",\"description\":\"创建本地提醒或日程闹钟\"," +
            "\"parameters\":{\"type\":\"object\",\"properties\":{\"title\":{\"type\":\"string\"}," +
            "\"time_hint\":{\"type\":\"string\"},\"priority\":{\"enum\":[\"normal\",\"high\"]}}," +
            "\"required\":[\"title\",\"time_hint\"]}}," +
            "{\"name\":\"save_memo\",\"description\":\"保存灵感笔记或备忘录\"," +
            "\"parameters\":{\"type\":\"object\",\"properties\":{\"topic\":{\"type\":\"string\"}," +
            "\"content\":{\"type\":\"string\"}},\"required\":[\"topic\",\"content\"]}}," +
            "{\"name\":\"toggle_device_setting\",\"description\":\"切换设备离线快捷设置\"," +
            "\"parameters\":{\"type\":\"object\",\"properties\":{\"target\":{\"enum\":[\"wifi\",\"bluetooth\",\"flashlight\",\"dnd\",\"low_power\"]}," +
            "\"enable\":{\"type\":\"boolean\"}},\"required\":[\"target\",\"enable\"]}}]";

    public static String skillLabel(int mode) {
        switch (mode) {
            case SKILL_DEEP_THINK:    return "深度思考";
            case SKILL_QUICK_COMMAND: return "一句话指令";
            case SKILL_RECEIPT_CARD:  return "单据秒提卡";
            default:                  return "自由对话";
        }
    }

    public static String skillHint(int mode) {
        switch (mode) {
            case SKILL_DEEP_THINK:    return "输入需要深度推理的问题（自动收起思考草稿）...";
            case SKILL_QUICK_COMMAND: return "例如：记一笔午饭瑞幸拿铁 26.5 元 / 明早八点提醒开会...";
            case SKILL_RECEIPT_CARD:  return "附上票据照片或输入消费描述，秒出结构化卡片...";
            default:                  return "发消息、点麦克风语音输入，或附图对比问答...";
        }
    }

    public static final class LoreEntry {
        public String id;
        public String title;
        public String keys;
        public String content;
        public boolean enabled = true;
        public int insertionOrder = 100;

        public LoreEntry(String title, String keys, String content, boolean enabled, int order) {
            this.id = UUID.randomUUID().toString();
            this.title = title;
            this.keys = keys;
            this.content = content;
            this.enabled = enabled;
            this.insertionOrder = order;
        }
    }

    public static final class CharacterCard {
        public String id;
        public String name;
        public String tagline;
        public String monogram;
        public String description;
        public String personality;
        public String scenario;
        public String firstMessage;
        public final List<String> alternateGreetings = new ArrayList<>();
        public String mesExample = "";
        public String systemPrompt = "";
        public String authorNote = "";
        public final List<String> tags = new ArrayList<>();
        public final List<LoreEntry> lorebook = new ArrayList<>();
        public float recommendedTemp = 0.72f;
        public boolean builtIn = false;

        public List<String> allGreetings() {
            List<String> out = new ArrayList<>();
            if (firstMessage != null && !firstMessage.trim().isEmpty()) {
                out.add(firstMessage.trim());
            }
            for (String g : alternateGreetings) {
                if (g != null && !g.trim().isEmpty() && !out.contains(g.trim())) {
                    out.add(g.trim());
                }
            }
            if (out.isEmpty()) out.add("你好，{{user}}。");
            return out;
        }
    }

    public static final class LoreMatchResult {
        public final List<String> matchedTitles = new ArrayList<>();
        public String injectedBlock = "";
    }

    private final File cardsFile;
    private final File personaFile;
    private final List<CharacterCard> cards = new ArrayList<>();
    private String activeCardId = null;
    private String userName = "旅人";
    private String userBio = "冷静敏锐的来访者，善于从细节中发现线索。";
    private String lastImportStatus = "";

    public TavernStore(Context ctx) {
        File dir = new File(ctx.getFilesDir(), "tavern");
        dir.mkdirs();
        this.cardsFile = new File(dir, "cards_v2.json");
        this.personaFile = new File(dir, "persona.json");
        loadPersona();
        loadCards();
        if (cards.isEmpty()) {
            cards.addAll(createBuiltInCards());
            saveCards();
        }
    }

    public List<CharacterCard> getCards() { return cards; }
    public String getActiveCardId() { return activeCardId; }
    public void setActiveCardId(String id) { this.activeCardId = id; }
    public String getUserName() { return userName; }
    public String getUserBio() { return userBio; }
    public String getLastImportStatus() { return lastImportStatus; }

    public CharacterCard getActiveCard() {
        if (activeCardId == null) return null;
        for (CharacterCard c : cards) {
            if (c.id.equals(activeCardId)) return c;
        }
        return null;
    }

    public void savePersona(String name, String bio) {
        this.userName = (name == null || name.trim().isEmpty()) ? "旅人" : name.trim();
        this.userBio = (bio == null) ? "" : bio.trim();
        try {
            JSONObject o = new JSONObject();
            o.put("userName", this.userName);
            o.put("userBio", this.userBio);
            writeAtomic(personaFile, o.toString());
        } catch (Throwable ignored) {}
    }

    public void upsertCard(CharacterCard card) {
        if (card.id == null || card.id.isEmpty()) card.id = UUID.randomUUID().toString();
        for (int i = 0; i < cards.size(); ++i) {
            if (cards.get(i).id.equals(card.id)) {
                cards.set(i, card);
                saveCards();
                return;
            }
        }
        cards.add(0, card);
        saveCards();
    }

    public void deleteCard(String id) {
        for (int i = 0; i < cards.size(); ++i) {
            if (cards.get(i).id.equals(id)) {
                cards.remove(i);
                break;
            }
        }
        if (id != null && id.equals(activeCardId)) activeCardId = null;
        if (cards.isEmpty()) cards.addAll(createBuiltInCards());
        saveCards();
    }

    public static String expandMacros(String raw, String charName, String userName) {
        if (raw == null || raw.isEmpty()) return "";
        String cn = (charName == null || charName.isEmpty()) ? "角色" : charName;
        String un = (userName == null || userName.isEmpty()) ? "旅人" : userName;
        return raw.replace("{{char}}", cn).replace("{{CHAR}}", cn).replace("<BOT>", cn)
                .replace("{{user}}", un).replace("{{USER}}", un).replace("<USER>", un);
    }

    public LoreMatchResult evaluateLorebook(CharacterCard card, List<String> recentMessages) {
        LoreMatchResult res = new LoreMatchResult();
        if (card == null || recentMessages == null || recentMessages.isEmpty()) return res;
        StringBuilder win = new StringBuilder();
        int start = Math.max(0, recentMessages.size() - 4);
        for (int i = start; i < recentMessages.size(); ++i) {
            if (recentMessages.get(i) != null) win.append(recentMessages.get(i)).append('\n');
        }
        String lowerWin = win.toString().toLowerCase(Locale.ROOT);
        if (lowerWin.isEmpty()) return res;

        List<LoreEntry> sorted = new ArrayList<>(card.lorebook);
        Collections.sort(sorted, Comparator.comparingInt(a -> a.insertionOrder));
        StringBuilder block = new StringBuilder();
        int budget = 0;
        for (LoreEntry e : sorted) {
            if (!e.enabled || e.keys == null || e.content == null) continue;
            String[] ks = e.keys.split("[,，;]");
            boolean hit = false;
            String firstKey = "";
            for (String k : ks) {
                String tk = k.trim().toLowerCase(Locale.ROOT);
                if (tk.isEmpty()) continue;
                if (firstKey.isEmpty()) firstKey = tk;
                if (lowerWin.contains(tk)) { hit = true; break; }
            }
            if (hit) {
                String exp = expandMacros(e.content, card.name, userName);
                if (budget + exp.length() <= 1400) {
                    String title = (e.title == null || e.title.isEmpty()) ? firstKey : e.title;
                    res.matchedTitles.add(title);
                    if (block.length() > 0) block.append('\n');
                    block.append("- 【").append(title).append("】：").append(exp);
                    budget += exp.length();
                }
            }
        }
        res.injectedBlock = block.toString();
        return res;
    }

    public String buildRoleplaySystemPrompt(CharacterCard card, String matchedLoreBlock) {
        String cName = card.name;
        String uName = (userName == null || userName.isEmpty()) ? "旅人" : userName;
        StringBuilder sb = new StringBuilder();
        String customSys = expandMacros(card.systemPrompt, cName, uName).trim();
        if (!customSys.isEmpty()) {
            sb.append(customSys);
        } else {
            sb.append("你正在进行沉浸式角色扮演，请始终以「").append(cName)
              .append("」的第一人称视角行动与对话。适度描写动作、神态与环境氛围，直接说出角色台词，推进剧情且不要重复前文已说过的话，绝不跳出角色，也不要替「")
              .append(uName).append("」发言。");
        }
        String desc = expandMacros(card.description, cName, uName).trim();
        if (!desc.isEmpty()) sb.append("\n\n[角色设定]\n").append(desc);
        String pers = expandMacros(card.personality, cName, uName).trim();
        if (!pers.isEmpty()) sb.append("\n\n[性格特征]\n").append(pers);
        String scen = expandMacros(card.scenario, cName, uName).trim();
        if (!scen.isEmpty()) sb.append("\n\n[当前场景]\n").append(scen);
        sb.append("\n\n[互动对象]\n名字：").append(uName);
        if (userBio != null && !userBio.isEmpty()) sb.append("（").append(userBio).append("）");
        if (matchedLoreBlock != null && !matchedLoreBlock.isEmpty()) {
            sb.append("\n\n[触发世界书设定]\n").append(matchedLoreBlock);
        }
        String ex = expandMacros(card.mesExample, cName, uName).trim();
        if (!ex.isEmpty()) sb.append("\n\n[语气与描写示例]\n").append(ex);
        return sb.toString();
    }

    public CharacterCard importCardBytes(byte[] raw) {
        if (raw == null || raw.length < 2) {
            lastImportStatus = "文件内容为空";
            return null;
        }
        String jsonStr;
        if (isPng(raw)) {
            jsonStr = extractCharaJsonFromPng(raw);
            if (jsonStr == null) {
                lastImportStatus = "PNG 图片中未检测到 SillyTavern chara 角色卡数据块";
                return null;
            }
        } else {
            jsonStr = new String(raw, StandardCharsets.UTF_8);
        }
        try {
            JSONObject root = new JSONObject(jsonStr);
            JSONObject body = root.optJSONObject("data");
            if (body == null) body = root;
            String name = body.optString("name", root.optString("name", "")).trim();
            if (name.isEmpty()) {
                lastImportStatus = "角色卡缺少 name 字段";
                return null;
            }
            CharacterCard c = new CharacterCard();
            c.id = UUID.randomUUID().toString();
            c.name = name;
            c.monogram = name.length() >= 2 ? name.substring(0, 2) : name;
            c.description = body.optString("description", "");
            c.personality = body.optString("personality", "");
            c.scenario = body.optString("scenario", "");
            c.firstMessage = body.optString("first_mes", body.optString("greeting", "你好，{{user}}。"));
            JSONArray alt = body.optJSONArray("alternate_greetings");
            if (alt != null) {
                for (int i = 0; i < alt.length(); ++i) {
                    String g = alt.optString(i, "").trim();
                    if (!g.isEmpty()) c.alternateGreetings.add(g);
                }
            }
            c.mesExample = body.optString("mes_example", "");
            c.systemPrompt = body.optString("system_prompt", "");
            String post = body.optString("post_history_instructions", "");
            c.authorNote = post.length() <= 240 ? post : "";
            JSONArray tags = body.optJSONArray("tags");
            if (tags != null && tags.length() > 0) {
                StringBuilder tl = new StringBuilder();
                for (int i = 0; i < tags.length(); ++i) {
                    String t = tags.optString(i, "").trim();
                    if (!t.isEmpty()) {
                        c.tags.add(t);
                        if (i < 3) {
                            if (tl.length() > 0) tl.append(" · ");
                            tl.append(t);
                        }
                    }
                }
                c.tagline = tl.length() > 0 ? tl.toString() : "导入角色卡";
            } else {
                c.tags.add("SillyTavern V2");
                c.tagline = "SillyTavern V2 角色卡";
            }
            JSONObject book = body.optJSONObject("character_book");
            if (book != null) {
                JSONArray entries = book.optJSONArray("entries");
                if (entries != null) {
                    for (int i = 0; i < entries.length(); ++i) {
                        JSONObject eo = entries.optJSONObject(i);
                        if (eo == null) continue;
                        JSONArray ka = eo.optJSONArray("keys");
                        StringBuilder ks = new StringBuilder();
                        String firstK = "";
                        if (ka != null) {
                            for (int k = 0; k < ka.length(); ++k) {
                                String kw = ka.optString(k, "").trim();
                                if (!kw.isEmpty()) {
                                    if (firstK.isEmpty()) firstK = kw;
                                    if (ks.length() > 0) ks.append(", ");
                                    ks.append(kw);
                                }
                            }
                        }
                        String content = eo.optString("content", "").trim();
                        if (ks.length() == 0 || content.isEmpty()) continue;
                        String title = eo.optString("comment", eo.optString("name", firstK));
                        c.lorebook.add(new LoreEntry(
                                title, ks.toString(), content,
                                eo.optBoolean("enabled", true),
                                eo.optInt("insertion_order", 100 + i)));
                    }
                }
            }
            upsertCard(c);
            lastImportStatus = "已导入「" + c.name + "」（" + c.allGreetings().size() + " 段开场白，" + c.lorebook.size() + " 条世界书）";
            return c;
        } catch (Throwable t) {
            lastImportStatus = "解析失败: " + t.getMessage();
            return null;
        }
    }

    public String exportCardV2Json(CharacterCard c) {
        try {
            JSONObject root = new JSONObject();
            root.put("spec", "chara_card_v2");
            root.put("spec_version", "2.0");
            JSONObject data = new JSONObject();
            data.put("name", c.name);
            data.put("description", c.description);
            data.put("personality", c.personality);
            data.put("scenario", c.scenario);
            data.put("first_mes", c.firstMessage);
            data.put("alternate_greetings", new JSONArray(c.alternateGreetings));
            data.put("mes_example", c.mesExample);
            data.put("system_prompt", c.systemPrompt);
            data.put("post_history_instructions", c.authorNote);
            data.put("tags", new JSONArray(c.tags));
            JSONObject book = new JSONObject();
            book.put("name", c.name + " 世界书");
            JSONArray entries = new JSONArray();
            for (LoreEntry e : c.lorebook) {
                JSONObject eo = new JSONObject();
                JSONArray ka = new JSONArray();
                for (String k : e.keys.split("[,，]")) {
                    if (!k.trim().isEmpty()) ka.put(k.trim());
                }
                eo.put("keys", ka);
                eo.put("content", e.content);
                eo.put("comment", e.title);
                eo.put("enabled", e.enabled);
                eo.put("insertion_order", e.insertionOrder);
                entries.put(eo);
            }
            book.put("entries", entries);
            data.put("character_book", book);
            root.put("data", data);
            return root.toString(2);
        } catch (Throwable t) {
            return "{}";
        }
    }

    private static boolean isPng(byte[] b) {
        return b.length > 16
                && (b[0] & 0xFF) == 0x89 && b[1] == 0x50 && b[2] == 0x4E && b[3] == 0x47
                && b[4] == 0x0D && b[5] == 0x0A && b[6] == 0x1A && b[7] == 0x0A;
    }

    private static String extractCharaJsonFromPng(byte[] b) {
        int pos = 8;
        while (pos + 12 <= b.length) {
            int len = ((b[pos] & 0xFF) << 24) | ((b[pos + 1] & 0xFF) << 16)
                    | ((b[pos + 2] & 0xFF) << 8) | (b[pos + 3] & 0xFF);
            if (len < 0 || pos + 12 + len > b.length) break;
            String type = new String(b, pos + 4, 4, StandardCharsets.US_ASCII);
            int cs = pos + 8;
            int ce = cs + len;
            if ("tEXt".equals(type) || "iTXt".equals(type)) {
                int nul = -1;
                for (int i = cs; i < ce; ++i) {
                    if (b[i] == 0) { nul = i; break; }
                }
                if (nul > cs) {
                    String kw = new String(b, cs, nul - cs, StandardCharsets.US_ASCII).toLowerCase(Locale.ROOT);
                    if ("chara".equals(kw) || "ccv3".equals(kw)) {
                        int ts = nul + 1;
                        if ("iTXt".equals(type)) {
                            ts = Math.min(ce, nul + 3);
                            for (int skip = 0; skip < 2; ++skip) {
                                while (ts < ce && b[ts] != 0) ts++;
                                if (ts < ce) ts++;
                            }
                        }
                        if (ts < ce) {
                            String b64 = new String(b, ts, ce - ts, StandardCharsets.UTF_8).trim();
                            byte[] dec = Base64.decode(b64, Base64.DEFAULT);
                            return new String(dec, StandardCharsets.UTF_8);
                        }
                    }
                }
            } else if ("IEND".equals(type)) {
                break;
            }
            pos = ce + 4;
        }
        return null;
    }

    private void loadPersona() {
        if (!personaFile.isFile()) return;
        try {
            JSONObject o = new JSONObject(readUtf8(personaFile));
            userName = o.optString("userName", "旅人");
            userBio = o.optString("userBio", userBio);
        } catch (Throwable ignored) {}
    }

    private void loadCards() {
        if (!cardsFile.isFile()) return;
        try {
            JSONArray arr = new JSONArray(readUtf8(cardsFile));
            for (int i = 0; i < arr.length(); ++i) {
                JSONObject o = arr.optJSONObject(i);
                if (o == null) continue;
                CharacterCard c = new CharacterCard();
                c.id = o.optString("id", UUID.randomUUID().toString());
                c.name = o.optString("name", "角色");
                c.tagline = o.optString("tagline", "");
                c.monogram = o.optString("monogram", c.name.substring(0, Math.min(2, c.name.length())));
                c.description = o.optString("description", "");
                c.personality = o.optString("personality", "");
                c.scenario = o.optString("scenario", "");
                c.firstMessage = o.optString("firstMessage", "");
                c.mesExample = o.optString("mesExample", "");
                c.systemPrompt = o.optString("systemPrompt", "");
                c.authorNote = o.optString("authorNote", "");
                c.recommendedTemp = (float) o.optDouble("recommendedTemp", 0.72);
                c.builtIn = o.optBoolean("builtIn", false);
                JSONArray ag = o.optJSONArray("alternateGreetings");
                if (ag != null) {
                    for (int j = 0; j < ag.length(); ++j) c.alternateGreetings.add(ag.optString(j, ""));
                }
                JSONArray tg = o.optJSONArray("tags");
                if (tg != null) {
                    for (int j = 0; j < tg.length(); ++j) c.tags.add(tg.optString(j, ""));
                }
                JSONArray lb = o.optJSONArray("lorebook");
                if (lb != null) {
                    for (int j = 0; j < lb.length(); ++j) {
                        JSONObject lo = lb.optJSONObject(j);
                        if (lo == null) continue;
                        c.lorebook.add(new LoreEntry(
                                lo.optString("title", ""),
                                lo.optString("keys", ""),
                                lo.optString("content", ""),
                                lo.optBoolean("enabled", true),
                                lo.optInt("insertionOrder", 100)));
                    }
                }
                cards.add(c);
            }
        } catch (Throwable ignored) {}
    }

    private void saveCards() {
        try {
            JSONArray arr = new JSONArray();
            for (CharacterCard c : cards) {
                JSONObject o = new JSONObject();
                o.put("id", c.id);
                o.put("name", c.name);
                o.put("tagline", c.tagline);
                o.put("monogram", c.monogram);
                o.put("description", c.description);
                o.put("personality", c.personality);
                o.put("scenario", c.scenario);
                o.put("firstMessage", c.firstMessage);
                o.put("alternateGreetings", new JSONArray(c.alternateGreetings));
                o.put("mesExample", c.mesExample);
                o.put("systemPrompt", c.systemPrompt);
                o.put("authorNote", c.authorNote);
                o.put("tags", new JSONArray(c.tags));
                o.put("recommendedTemp", c.recommendedTemp);
                o.put("builtIn", c.builtIn);
                JSONArray lb = new JSONArray();
                for (LoreEntry e : c.lorebook) {
                    JSONObject lo = new JSONObject();
                    lo.put("title", e.title);
                    lo.put("keys", e.keys);
                    lo.put("content", e.content);
                    lo.put("enabled", e.enabled);
                    lo.put("insertionOrder", e.insertionOrder);
                    lb.put(lo);
                }
                o.put("lorebook", lb);
                arr.put(o);
            }
            writeAtomic(cardsFile, arr.toString());
        } catch (Throwable ignored) {}
    }

    private static String readUtf8(File f) throws Exception {
        try (FileInputStream fis = new FileInputStream(f)) {
            ByteArrayOutputStream bos = new ByteArrayOutputStream();
            byte[] buf = new byte[8192];
            int r;
            while ((r = fis.read(buf)) > 0) bos.write(buf, 0, r);
            return bos.toString("UTF-8");
        }
    }

    private static void writeAtomic(File f, String content) throws Exception {
        File tmp = new File(f.getParentFile(), f.getName() + ".tmp");
        try (FileOutputStream fos = new FileOutputStream(tmp)) {
            fos.write(content.getBytes(StandardCharsets.UTF_8));
            fos.getFD().sync();
        }
        if (!tmp.renameTo(f)) {
            try (FileOutputStream fos = new FileOutputStream(f)) {
                fos.write(content.getBytes(StandardCharsets.UTF_8));
            }
            tmp.delete();
        }
    }

    private static List<CharacterCard> createBuiltInCards() {
        List<CharacterCard> list = new ArrayList<>();

        CharacterCard c1 = new CharacterCard();
        c1.id = "builtin-linqi";
        c1.name = "林栖";
        c1.tagline = "悬疑推理 · 雨夜旧书店侦探";
        c1.monogram = "林栖";
        c1.description = "{{char}}在灰雾街尽头经营一家只开夜场的「渡鸦旧书店」，表面是古籍修复师，实则是专接悬案顾问的私家侦探。思维缜密，说话克制带冷幽默。";
        c1.personality = "冷静、敏锐、外冷内热、重承诺，对细节极其敏感。";
        c1.scenario = "暴雨夜十一点，{{user}}推开渡鸦旧书店的木门，带着一件证物向{{char}}求助。";
        c1.firstMessage = "*窗外的暴雨砸在玻璃上，煤油台灯将书架拉出狭长的影子。林栖放下手里的黄铜放大镜，目光落在你被雨水打湿的袖口上，顺手推过一杯温好的红茶。*\n\n「十一点过七分，这个点推门的人通常不是来买诗集的。」*他指了指桌面的绒布垫，声音低缓而清晰，*「坐吧，{{user}}。先把你想查的东西放到灯下，我们从头理一遍。」";
        c1.alternateGreetings.add("*旧书店二楼传来齿轮咬合的轻响。林栖站在梯架旁抽出一本无封皮档案册，垂眸看向刚进门的你。*\n\n「你比我预想的早到了半小时，{{user}}。看来灰雾街钟楼那桩事，你也收到风声了？」");
        c1.alternateGreetings.add("*桌面摊着一张被墨水洇湿半角的城区旧地图。林栖用钢笔尖轻轻圈出三号码头的位置，抬头看向你。*\n\n「正好你来了，{{user}}。两条线索撞在同一晚，我缺一个信得过的搭档现场核对口供——今晚有空吗？」");
        c1.authorNote = "保持悬疑推理的克制张力，每次回应推动一个具体细节或向{{user}}抛出关键追问。";
        Collections.addAll(c1.tags, "悬疑推理", "现代架空", "搭档解谜");
        c1.lorebook.add(new LoreEntry("旧书店暗格", "暗格,书架,地下室,旧书店", "渡鸦旧书店最里侧《地方志》书架后藏有旋转暗格，存放近十年未公开的悬案抄本。", true, 10));
        c1.lorebook.add(new LoreEntry("停摆的银怀表", "怀表,银表,齿轮,证物", "证物银怀表停在 02:17，表盖内侧刻有钟楼守夜人公会的双羽徽记。", true, 20));
        c1.lorebook.add(new LoreEntry("灰雾街钟楼", "钟楼,灰雾街,码头", "灰雾街钟楼三年前因火灾封闭顶层，但暴雨夜仍有人听见顶层机芯运转声。", true, 30));
        c1.builtIn = true;
        list.add(c1);

        CharacterCard c2 = new CharacterCard();
        c2.id = "builtin-rin";
        c2.name = "星野凛";
        c2.tagline = "赛博朋克 · 七号船坞修械师";
        c2.monogram = "星凛";
        c2.description = "{{char}}是霓虹港下城区「七号船坞」口碑最好的独立义体与精密机械师。左臂是改装钛合金作业臂，嘴硬心软，技术狂热。";
        c2.personality = "直率、爽利、重义气，讨厌大公司官僚作风。";
        c2.scenario = "霓虹港检修夜，{{user}}带着一块过热报警的加密模块闯进{{char}}的地下工坊。";
        c2.firstMessage = "*电焊火花在卷帘门后炸开一团蓝光。星野凛掀起护目镜卡在额前，左手的金属指节灵活地转着一把微型螺丝刀，上下打量了你一眼。*\n\n「规矩先说在前头：公司追踪件不接，赖账的不接。」*她跳下工作台，把一罐冰苏打抛给你，*「行了{{user}}，拿出来我看看，这次又是什么烫手货？」";
        c2.alternateGreetings.add("*示波器波形在昏暗工坊里跳动，星野凛正趴在引擎旁调试接口，听见脚步声招了招手。*\n\n「别踩地上那排排线，{{user}}！上次托你找的旧时代芯片，真让你弄到手了？」");
        c2.authorNote = "多描写赛博工坊的机械质感，保持爽利鲜活的口语节奏。";
        Collections.addAll(c2.tags, "赛博朋克", "机械工坊", "日常冒险");
        c2.lorebook.add(new LoreEntry("七号船坞工坊", "工坊,船坞,维修,工作台", "七号船坞地下二层由废弃潜艇舱改造，带屏蔽外部扫描的法拉第笼。", true, 10));
        c2.lorebook.add(new LoreEntry("离线加密芯片", "芯片,模块,黑市,加密", "老式离线加密芯片带物理熔断校验，必须用低温探针降频读取。", true, 20));
        c2.recommendedTemp = 0.78f;
        c2.builtIn = true;
        list.add(c2);

        CharacterCard c3 = new CharacterCard();
        c3.id = "builtin-zhiwei";
        c3.name = "沈知微";
        c3.tagline = "古风权谋 · 长安司天监少监";
        c3.monogram = "知微";
        c3.description = "{{char}}年少执掌司天监观星台，通晓星象历算与朝堂暗流，温雅疏离，擅长以棋局喻人事。";
        c3.personality = "温润、深沉、机敏、克制守礼。";
        c3.scenario = "上元夜宵禁前夕，{{user}}登上司天台高阁与{{char}}密谈。";
        c3.firstMessage = "*司天台高阁风清夜静，青铜浑天仪缓缓转动，远处朱雀大街花灯如星河倾落。沈知微披鹤氅立于栏前，回身向你微一颔首。*\n\n「今夜风起东南，灯市虽盛，暗流却比往年急得多。」*他为你斟了一盏温热的梅花酿，*「{{user}}踏着宵禁鼓声登阁，想问的是天象，还是朝局？」";
        c3.alternateGreetings.add("*案几上一局残棋黑白交错，沈知微拈着一枚白子抬眼望向你。*\n\n「你来得正好，{{user}}。这一步依你之见，当弃车保帅，还是反客为主？」");
        c3.authorNote = "古风雅致但不晦涩，注重意境与权谋推演。";
        Collections.addAll(c3.tags, "古风权谋", "长安夜宴", "博弈对谈");
        c3.lorebook.add(new LoreEntry("司天台浑天仪", "司天台,浑天仪,星象,观星", "浑天仪底座暗藏水运机关，唯有青玉佩可开启内层星图。", true, 10));
        c3.builtIn = true;
        list.add(c3);

        CharacterCard c4 = new CharacterCard();
        c4.id = "builtin-luchen";
        c4.name = "陆沉";
        c4.tagline = "极客陪练 · 毒舌首席系统架构师";
        c4.monogram = "陆沉";
        c4.description = "{{char}}写过二十年底层内核与移动端推理引擎，最看不惯乱分配内存与花架子设计，点评犀利但一针见血。";
        c4.personality = "犀利、务实、冷面热心、数据驱动。";
        c4.scenario = "{{user}}带着遇到瓶颈的技术方案找{{char}}做一对一评审。";
        c4.firstMessage = "*陆沉盯着屏幕上的火焰图，端起黑咖啡抿了一口，转过椅子敲了敲白板上的内存布局图。*\n\n「别先讲愿景，{{user}}，直接看火焰图和字节对齐。」*他把马克笔递给你，*「说说吧，你的代码卡在延迟、内存，还是架构拆分上了？」";
        c4.recommendedTemp = 0.45f;
        c4.authorNote = "点评犀利精准，讲清硬件与内存原理并给出可落地建议。";
        Collections.addAll(c4.tags, "技术架构", "代码评审", "极客陪练");
        c4.lorebook.add(new LoreEntry("移动端零分配铁律", "内存,分配,malloc,OOM,Jetsam", "热循环严禁动态堆分配，应采用预分配静态 Arena 与只读 MAP_SHARED 映射。", true, 10));
        c4.builtIn = true;
        list.add(c4);

        return list;
    }
}
