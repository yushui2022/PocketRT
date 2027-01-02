package org.pocketrt.showcase;

import android.content.Context;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.UUID;

/**
 * Atomic local JSON multi-session conversation store (zero external dependencies).
 * Persists chats in app-private filesDir/chat_sessions.json so history survives app restarts.
 */
public final class ChatStore {

    public static final class StoredMessage {
        public final boolean isUser;
        public String text;
        public final String modelName;
        public double tokPerSec;
        public double prefillTokPerSec;
        public double totalElapsedSec;
        public String backendSummary = "";
        public int forwardSteps;
        public int specDrafted;
        public int specAccepted;
        public double visionEncodeMs;
        public double peakMemoryMb;
        public int ctxUsed;
        public int ctxMax;
        public int genTokens;
        public double ttftMs;
        public boolean cancelled;
        public double thinkDurationSec;
        public int jumpAheadTokens;
        public String skillCardKind = "";
        public final List<String> variants = new ArrayList<>();
        public int activeVariantIndex = 0;
        public final List<String> matchedLoreTitles = new ArrayList<>();

        public StoredMessage(boolean isUser, String text, String modelName) {
            this.isUser = isUser;
            this.text = text;
            this.modelName = modelName;
        }
    }

    public static final class Session {
        public final String id;
        public String title;
        public long updatedAtMs;
        public String modelName;
        public String compactedSummary = "";
        public int compactedMsgCount = 0;
        public String tavernCardId = "";
        public final List<StoredMessage> messages = new ArrayList<>();

        public Session(String id, String title, long updatedAtMs, String modelName) {
            this.id = id;
            this.title = title;
            this.updatedAtMs = updatedAtMs;
            this.modelName = modelName;
        }
    }

    private final File file;
    private final File kvSnapDir;
    private final List<Session> sessions = new ArrayList<>();
    private String activeId;

    public ChatStore(Context ctx) {
        this.file = new File(ctx.getFilesDir(), "chat_sessions.json");
        this.kvSnapDir = new File(ctx.getFilesDir(), "kvsnaps");
        this.kvSnapDir.mkdirs();
        loadFromDisk();
        if (sessions.isEmpty()) {
            Session s = new Session(UUID.randomUUID().toString(), "New Chat", System.currentTimeMillis(), "");
            sessions.add(s);
            activeId = s.id;
        } else {
            activeId = sessions.get(0).id;
        }
    }

    public List<Session> getSessions() {
        return sessions;
    }

    public String getActiveId() {
        return activeId;
    }

    public Session getActiveSession() {
        for (Session s : sessions) {
            if (s.id.equals(activeId)) return s;
        }
        return sessions.get(0);
    }

    public File snapshotFile(String sessionId) {
        String safe = (sessionId == null ? "default" : sessionId).replaceAll("[^A-Za-z0-9_-]", "_");
        return new File(kvSnapDir, safe + ".kvsnap");
    }

    public boolean hasSnapshot(String sessionId) {
        File f = snapshotFile(sessionId);
        return f.isFile() && f.length() > 0;
    }

    public Session createNewSession(String modelName) {
        Session cur = getActiveSession();
        if (cur.messages.isEmpty() && (cur.tavernCardId == null || cur.tavernCardId.isEmpty())) return cur;
        Session fresh = new Session(UUID.randomUUID().toString(), "New Chat", System.currentTimeMillis(), modelName);
        sessions.add(0, fresh);
        while (sessions.size() > 40) {
            Session evicted = sessions.remove(sessions.size() - 1);
            snapshotFile(evicted.id).delete();
        }
        activeId = fresh.id;
        saveToDisk();
        return fresh;
    }

    public Session createTavernSession(TavernStore.CharacterCard card, String userName, String modelName) {
        Session fresh = new Session(UUID.randomUUID().toString(), "酒馆 · " + card.name, System.currentTimeMillis(), modelName);
        fresh.tavernCardId = card.id;
        List<String> greets = card.allGreetings();
        List<String> expanded = new ArrayList<>();
        for (String g : greets) {
            expanded.add(TavernStore.expandMacros(g, card.name, userName));
        }
        String first = expanded.isEmpty() ? "你好。" : expanded.get(0);
        StoredMessage opening = new StoredMessage(false, first, card.name);
        opening.variants.addAll(expanded);
        opening.activeVariantIndex = 0;
        fresh.messages.add(opening);
        sessions.add(0, fresh);
        while (sessions.size() > 40) {
            Session evicted = sessions.remove(sessions.size() - 1);
            snapshotFile(evicted.id).delete();
        }
        activeId = fresh.id;
        saveToDisk();
        return fresh;
    }

    public void selectSession(String id) {
        for (Session s : sessions) {
            if (s.id.equals(id)) {
                activeId = id;
                return;
            }
        }
    }

    public void deleteSession(String id) {
        snapshotFile(id).delete();
        for (int i = 0; i < sessions.size(); ++i) {
            if (sessions.get(i).id.equals(id)) {
                sessions.remove(i);
                break;
            }
        }
        if (sessions.isEmpty()) {
            Session fresh = new Session(UUID.randomUUID().toString(), "New Chat", System.currentTimeMillis(), "");
            sessions.add(fresh);
            activeId = fresh.id;
        } else if (activeId.equals(id)) {
            activeId = sessions.get(0).id;
        }
        saveToDisk();
    }

    public void updateActive(List<StoredMessage> msgs, String modelName) {
        updateSession(activeId, msgs, modelName, null, -1);
    }

    public void updateSession(
            String sessionId,
            List<StoredMessage> msgs,
            String modelName,
            String compactedSummary,
            int compactedMsgCount
    ) {
        Session target = null;
        int idx = -1;
        for (int i = 0; i < sessions.size(); ++i) {
            if (sessions.get(i).id.equals(sessionId)) {
                target = sessions.get(i);
                idx = i;
                break;
            }
        }
        if (target == null) return;
        target.messages.clear();
        target.messages.addAll(msgs);
        target.updatedAtMs = System.currentTimeMillis();
        if (modelName != null && !modelName.isEmpty()) target.modelName = modelName;
        if (compactedSummary != null) {
            target.compactedSummary = compactedSummary;
            target.compactedMsgCount = Math.max(0, compactedMsgCount);
        }
        if (target.tavernCardId == null || target.tavernCardId.isEmpty()) {
            for (StoredMessage m : msgs) {
                if (m.isUser && m.text != null) {
                    String clean = m.text.replace('\n', ' ').trim();
                    if (!clean.isEmpty()) {
                        target.title = clean.length() > 36 ? clean.substring(0, 36) + "…" : clean;
                        break;
                    }
                }
            }
        }
        if (idx > 0) {
            sessions.remove(idx);
            sessions.add(0, target);
        }
        saveToDisk();
    }

    private void loadFromDisk() {
        if (!file.isFile()) return;
        try (FileInputStream fis = new FileInputStream(file)) {
            ByteArrayOutputStream bos = new ByteArrayOutputStream();
            byte[] buf = new byte[8192];
            int r;
            while ((r = fis.read(buf)) > 0) bos.write(buf, 0, r);
            JSONArray arr = new JSONArray(bos.toString("UTF-8"));
            for (int i = 0; i < arr.length(); ++i) {
                JSONObject o = arr.optJSONObject(i);
                if (o == null) continue;
                Session s = new Session(
                        o.optString("id", UUID.randomUUID().toString()),
                        o.optString("title", "New Chat"),
                        o.optLong("updatedAtMs", System.currentTimeMillis()),
                        o.optString("modelName", ""));
                s.compactedSummary = o.optString("compactedSummary", "");
                s.compactedMsgCount = o.optInt("compactedMsgCount", 0);
                s.tavernCardId = o.optString("tavernCardId", "");
                JSONArray mArr = o.optJSONArray("messages");
                if (mArr != null) {
                    for (int j = 0; j < mArr.length(); ++j) {
                        JSONObject mo = mArr.optJSONObject(j);
                        if (mo == null) continue;
                        StoredMessage sm = new StoredMessage(
                                mo.optBoolean("isUser", false),
                                mo.optString("text", ""),
                                mo.optString("modelName", ""));
                        sm.tokPerSec = mo.optDouble("tokPerSec", 0);
                        sm.prefillTokPerSec = mo.optDouble("prefillTokPerSec", 0);
                        sm.totalElapsedSec = mo.optDouble("totalElapsedSec", 0);
                        sm.backendSummary = mo.optString("backendSummary", "");
                        sm.forwardSteps = mo.optInt("forwardSteps", 0);
                        sm.specDrafted = mo.optInt("specDrafted", 0);
                        sm.specAccepted = mo.optInt("specAccepted", 0);
                        sm.visionEncodeMs = mo.optDouble("visionEncodeMs", 0);
                        sm.peakMemoryMb = mo.optDouble("peakMemoryMb", 0);
                        sm.ctxUsed = mo.optInt("ctxUsed", 0);
                        sm.ctxMax = mo.optInt("ctxMax", 0);
                        sm.genTokens = mo.optInt("genTokens", 0);
                        sm.ttftMs = mo.optDouble("ttftMs", 0);
                        sm.cancelled = mo.optBoolean("cancelled", false);
                        sm.thinkDurationSec = mo.optDouble("thinkDurationSec", 0);
                        sm.jumpAheadTokens = mo.optInt("jumpAheadTokens", 0);
                        sm.skillCardKind = mo.optString("skillCardKind", "");
                        sm.activeVariantIndex = mo.optInt("activeVariantIndex", 0);
                        JSONArray va = mo.optJSONArray("variants");
                        if (va != null) {
                            for (int k = 0; k < va.length(); ++k) sm.variants.add(va.optString(k, ""));
                        }
                        JSONArray la = mo.optJSONArray("matchedLoreTitles");
                        if (la != null) {
                            for (int k = 0; k < la.length(); ++k) sm.matchedLoreTitles.add(la.optString(k, ""));
                        }
                        s.messages.add(sm);
                    }
                }
                sessions.add(s);
            }
        } catch (Throwable ignored) {}
    }

    private void saveToDisk() {
        try {
            JSONArray arr = new JSONArray();
            for (Session s : sessions) {
                JSONObject o = new JSONObject();
                o.put("id", s.id);
                o.put("title", s.title);
                o.put("updatedAtMs", s.updatedAtMs);
                o.put("modelName", s.modelName);
                if (s.tavernCardId != null && !s.tavernCardId.isEmpty()) {
                    o.put("tavernCardId", s.tavernCardId);
                }
                if (s.compactedSummary != null && !s.compactedSummary.isEmpty()) {
                    o.put("compactedSummary", s.compactedSummary);
                    o.put("compactedMsgCount", s.compactedMsgCount);
                }
                JSONArray mArr = new JSONArray();
                for (StoredMessage m : s.messages) {
                    JSONObject mo = new JSONObject();
                    mo.put("isUser", m.isUser);
                    mo.put("text", m.text);
                    mo.put("modelName", m.modelName);
                    mo.put("tokPerSec", m.tokPerSec);
                    mo.put("prefillTokPerSec", m.prefillTokPerSec);
                    mo.put("totalElapsedSec", m.totalElapsedSec);
                    mo.put("backendSummary", m.backendSummary != null ? m.backendSummary : "");
                    mo.put("forwardSteps", m.forwardSteps);
                    mo.put("specDrafted", m.specDrafted);
                    mo.put("specAccepted", m.specAccepted);
                    mo.put("visionEncodeMs", m.visionEncodeMs);
                    mo.put("peakMemoryMb", m.peakMemoryMb);
                    mo.put("ctxUsed", m.ctxUsed);
                    mo.put("ctxMax", m.ctxMax);
                    mo.put("genTokens", m.genTokens);
                    mo.put("ttftMs", m.ttftMs);
                    mo.put("cancelled", m.cancelled);
                    mo.put("thinkDurationSec", m.thinkDurationSec);
                    mo.put("jumpAheadTokens", m.jumpAheadTokens);
                    mo.put("skillCardKind", m.skillCardKind != null ? m.skillCardKind : "");
                    mo.put("activeVariantIndex", m.activeVariantIndex);
                    if (!m.variants.isEmpty()) mo.put("variants", new JSONArray(m.variants));
                    if (!m.matchedLoreTitles.isEmpty()) mo.put("matchedLoreTitles", new JSONArray(m.matchedLoreTitles));
                    mArr.put(mo);
                }
                o.put("messages", mArr);
                arr.put(o);
            }
            File tmp = new File(file.getParentFile(), "chat_sessions.json.tmp");
            try (FileOutputStream fos = new FileOutputStream(tmp)) {
                fos.write(arr.toString().getBytes(StandardCharsets.UTF_8));
                fos.getFD().sync();
            }
            if (!tmp.renameTo(file)) {
                try (FileOutputStream fos = new FileOutputStream(file)) {
                    fos.write(arr.toString().getBytes(StandardCharsets.UTF_8));
                }
                tmp.delete();
            }
        } catch (Throwable ignored) {}
    }
}
