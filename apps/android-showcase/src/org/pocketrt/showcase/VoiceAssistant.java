package org.pocketrt.showcase;

import android.app.Activity;
import android.content.Context;
import android.content.Intent;
import android.speech.RecognizerIntent;
import android.speech.tts.TextToSpeech;

import java.util.Locale;

/**
 * Zero-bloat native Android Voice Input (RecognizerIntent) & Streaming TTS (TextToSpeech).
 * Uses OS built-in offline/system speech engines (+0.0 KB SDK size, zero raw mic background permission).
 */
public final class VoiceAssistant {

    private TextToSpeech tts;
    private boolean ttsReady = false;
    private boolean autoSpeak = false;
    private int streamCursor = 0;
    private String activeMessageTag = null;

    public VoiceAssistant(Context ctx) {
        try {
            tts = new TextToSpeech(ctx.getApplicationContext(), status -> {
                if (status == TextToSpeech.SUCCESS && tts != null) {
                    int r = tts.setLanguage(Locale.SIMPLIFIED_CHINESE);
                    if (r == TextToSpeech.LANG_MISSING_DATA || r == TextToSpeech.LANG_NOT_SUPPORTED) {
                        tts.setLanguage(Locale.US);
                    }
                    tts.setSpeechRate(1.04f);
                    ttsReady = true;
                }
            });
        } catch (Throwable ignored) {
            ttsReady = false;
        }
    }

    public boolean isAutoSpeak() { return autoSpeak; }
    public void setAutoSpeak(boolean on) {
        this.autoSpeak = on;
        if (!on) stopSpeaking();
    }

    public boolean isSpeakingTag(String tag) {
        return ttsReady && tts != null && tts.isSpeaking() && tag != null && tag.equals(activeMessageTag);
    }

    public void stopSpeaking() {
        streamCursor = 0;
        activeMessageTag = null;
        if (ttsReady && tts != null) {
            try { tts.stop(); } catch (Throwable ignored) {}
        }
    }

    public void toggleSpeakMessage(String tag, String text, boolean stripRoleplayActions) {
        if (isSpeakingTag(tag)) {
            stopSpeaking();
            return;
        }
        stopSpeaking();
        if (!ttsReady || tts == null) return;
        String clean = cleanSpeechText(text, stripRoleplayActions);
        if (clean.isEmpty()) return;
        activeMessageTag = tag;
        try {
            tts.speak(clean, TextToSpeech.QUEUE_FLUSH, null, "prt_full");
        } catch (Throwable ignored) {}
    }

    public void resetStreaming(String tag) {
        stopSpeaking();
        if (autoSpeak) activeMessageTag = tag;
        streamCursor = 0;
    }

    public void feedStreamingText(String fullText, String tag, boolean stripRoleplayActions, boolean isFinal) {
        if (!autoSpeak || !ttsReady || tts == null) return;
        String cleanAns = stripThinkTag(fullText);
        if (cleanAns.length() <= streamCursor) {
            if (isFinal && streamCursor == 0 && !cleanAns.isEmpty()) {
                String s = cleanSpeechText(cleanAns, stripRoleplayActions);
                if (!s.isEmpty()) {
                    activeMessageTag = tag;
                    tts.speak(s, TextToSpeech.QUEUE_ADD, null, "prt_fin");
                }
            }
            return;
        }
        String tail = cleanAns.substring(streamCursor);
        if (isFinal) {
            streamCursor = cleanAns.length();
            String s = cleanSpeechText(tail, stripRoleplayActions);
            if (!s.isEmpty()) {
                activeMessageTag = tag;
                tts.speak(s, TextToSpeech.QUEUE_ADD, null, "prt_fin");
            }
            return;
        }
        int lastPunct = -1;
        for (int i = tail.length() - 1; i >= 0; --i) {
            char c = tail.charAt(i);
            if (c == '。' || c == '！' || c == '？' || c == '.' || c == '!' || c == '?' || c == '\n' || c == '；') {
                lastPunct = i;
                break;
            }
        }
        if (lastPunct >= 5) {
            String chunk = tail.substring(0, lastPunct + 1);
            streamCursor += chunk.length();
            String s = cleanSpeechText(chunk, stripRoleplayActions);
            if (!s.isEmpty()) {
                activeMessageTag = tag;
                tts.speak(s, TextToSpeech.QUEUE_ADD, null, "prt_seg_" + streamCursor);
            }
        }
    }

    public boolean launchVoiceInput(Activity activity, int requestCode) {
        stopSpeaking();
        try {
            Intent intent = new Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH);
            intent.putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM);
            intent.putExtra(RecognizerIntent.EXTRA_LANGUAGE, "zh-CN");
            intent.putExtra(RecognizerIntent.EXTRA_PREFER_OFFLINE, true);
            intent.putExtra(RecognizerIntent.EXTRA_PROMPT, "请说话（优先使用系统离线语音识别）");
            activity.startActivityForResult(intent, requestCode);
            return true;
        } catch (Throwable t) {
            return false;
        }
    }

    public void shutdown() {
        if (tts != null) {
            try {
                tts.stop();
                tts.shutdown();
            } catch (Throwable ignored) {}
            tts = null;
        }
    }

    public static String stripThinkTag(String raw) {
        if (raw == null || raw.isEmpty()) return "";
        String[][] pairs = new String[][]{
            {"<think>", "</think>"},
            {"<|thought|>", "<thought|>"},
            {"<|thought|>", "<|/thought|>"},
            {"<thought>", "</thought>"}
        };
        for (String[] p : pairs) {
            int open = raw.indexOf(p[0]);
            if (open >= 0) {
                String after = raw.substring(open + p[0].length());
                int close = after.indexOf(p[1]);
                return (close >= 0) ? after.substring(close + p[1].length()) : "";
            }
        }
        for (String[] p : pairs) {
            int close = raw.indexOf(p[1]);
            if (close >= 0) {
                return raw.substring(close + p[1].length());
            }
        }
        return raw;
    }

    public static String cleanSpeechText(String raw, boolean stripRoleplayActions) {
        String s = stripThinkTag(raw);
        if (stripRoleplayActions) {
            StringBuilder sb = new StringBuilder();
            boolean inStar = false;
            for (int i = 0; i < s.length(); ++i) {
                char c = s.charAt(i);
                if (c == '*') inStar = !inStar;
                else if (!inStar) sb.append(c);
            }
            String t = sb.toString().trim();
            if (!t.isEmpty()) s = t;
        }
        return s.replace("```", " ").replace("**", "").replace("`", "").trim();
    }
}
