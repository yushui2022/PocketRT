package org.pocketrt;

import android.graphics.Bitmap;
import java.nio.ByteBuffer;

/**
 * Direct JNI bridge to PocketRT's stripped 16KB-aligned libpocketrt_jni.so (~0.83 MB).
 */
public final class PocketNative {
    static {
        System.loadLibrary("pocketrt_jni");
    }

    private PocketNative() {}

    public static native String nativeVersion();
    public static native String nativeProbeCapabilitiesJson();
    public static native long nativeCreateEngine(
            String modelPath,
            String mmprojPath,
            int backendType,
            int memoryTier,
            int maxContextTokens,
            String qnnPluginPath);
    public static native long nativeCreateEngineEx(
            String modelPath,
            String mmprojPath,
            int backendType,
            int memoryTier,
            int maxContextTokens,
            int kvQuant,
            String qnnPluginPath);
    public static native void nativeDestroyEngine(long engineHandle);
    public static native void nativeSetForeground(long engineHandle, boolean isForeground);
    public static native int nativeActiveBackend(long engineHandle);
    public static native long nativeCreateSession(long engineHandle);
    public static native void nativeResetSession(long sessionHandle, boolean keepPinnedPrefix);
    public static native void nativeDestroySession(long sessionHandle);
    public static native void nativeCancelSession(long sessionHandle);
    public static native void nativeClearCancelSession(long sessionHandle);
    public static native int nativeMaxContextTokens(long sessionHandle);
    public static native int nativeCurrentContextTokens(long sessionHandle);
    public static native int nativeSessionKvQuant(long sessionHandle);
    public static native int nativeDetectedChatTemplate(long engineHandle);
    public static native int nativeEmbeddingDim(long engineHandle);
    public static native float[] nativeEmbedText(
            long engineHandle,
            long sessionHandle,
            String text,
            int poolingCode,
            boolean l2Normalize);
    public static native String nativeFormatChatPrompt(
            long engineHandle,
            int templateCode,
            String[] roles,
            String[] contents,
            boolean addGenPrompt,
            boolean enableThinking);
    public static native void nativeTrimUnusedKv(long sessionHandle);
    public static native boolean nativePinSystemPrefix(long sessionHandle, String systemPrompt);
    public static native boolean nativePinSpan(long sessionHandle, int startToken, int endToken);
    public static native void nativeClearPinnedSpans(long sessionHandle);
    public static native int nativePinnedSpanCount(long sessionHandle);
    public static native boolean nativeSetQuestPageBudget(long sessionHandle, int maxFarPages);
    public static native String nativeCompactContext(
            long sessionHandle,
            String instruction,
            int maxSummaryTokens,
            double[] outMetrics);
    public static native boolean nativeSaveKvSnapshot(long sessionHandle, String path);
    public static native boolean nativeLoadKvSnapshot(long sessionHandle, String path);
    public static native long[] nativeGetMemoryStats(long engineHandle);
    public interface TokenCallback {
        boolean onToken(String piece);
    }

    public static native String nativeGenerateBitmap(
            long engineHandle,
            long sessionHandle,
            Bitmap bitmap,
            String prompt,
            int maxNewTokens,
            float temperature,
            boolean continueConversation,
            double[] outMetrics);
    public static native String nativeGenerateStreamBitmap(
            long engineHandle,
            long sessionHandle,
            Bitmap bitmap,
            String prompt,
            int maxNewTokens,
            float temperature,
            boolean continueConversation,
            TokenCallback callback,
            double[] outMetrics);
    public static native String nativeGenerateBitmaps(
            long engineHandle,
            long sessionHandle,
            Bitmap[] bitmaps,
            String prompt,
            int maxNewTokens,
            float temperature,
            boolean continueConversation,
            TokenCallback callback,
            double[] outMetrics);
    public static native String nativeGenerateBitmapsEx(
            long engineHandle,
            long sessionHandle,
            Bitmap[] bitmaps,
            String prompt,
            int maxNewTokens,
            float temperature,
            int topK,
            float topP,
            float minP,
            float repeatPenalty,
            int penaltyLastN,
            boolean continueConversation,
            TokenCallback callback,
            double[] outMetrics);
    public static native String nativeExtractJsonBitmap(
            long engineHandle,
            long sessionHandle,
            Bitmap bitmap,
            String instruction,
            String jsonSchema,
            double[] outMetrics);
    public static native String nativeExtractJsonNv12(
            long engineHandle,
            long sessionHandle,
            ByteBuffer yDirectBuf,
            int yStride,
            ByteBuffer uvDirectBuf,
            int uvStride,
            int width,
            int height,
            String instruction,
            String jsonSchema,
            double[] outMetrics);
    public static native String nativeRouteToolCall(
            long engineHandle,
            long sessionHandle,
            String query,
            String toolsJson,
            double[] outMetrics);
    public static native String nativeRunHardwareBenchJson();
    public static native String nativeProfileModelJson(
            long engineHandle,
            long sessionHandle,
            String prompt,
            int maxNewTokens,
            boolean enableSpeculative);
}
