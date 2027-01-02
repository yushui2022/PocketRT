package org.pocketrt;

import android.graphics.Bitmap;

/**
 * Zero-dependency AutoCloseable Java/Kotlin high-level wrapper shipped directly inside
 * prebuilt {@code PocketRT-arm64-v8a.aar} alongside {@link PocketNative} and Prefab v2 C headers.
 *
 * <p>For Kotlin Coroutines + {@code kotlinx.serialization} typed generics, include the
 * {@code sdk-android} Gradle source module ({@code PocketEngine.kt}); for zero external
 * Maven dependencies using only the standalone AAR, use {@code PocketLiteEngine}.
 */
public final class PocketLiteEngine implements AutoCloseable {
    public static final int BACKEND_AUTO     = 0;
    public static final int BACKEND_CPU_REF  = 1;
    public static final int BACKEND_ARM_NEON = 2;
    public static final int BACKEND_METAL    = 3;
    public static final int BACKEND_VULKAN   = 4;

    public static final int MEM_TIER_AUTO        = 0;
    public static final int MEM_TIER_STRICT_4GB  = 1;
    public static final int MEM_TIER_BALANCED_6GB= 2;
    public static final int MEM_TIER_PRO_8GB     = 3;

    public static final int KV_QUANT_AUTO         = 0;
    public static final int KV_QUANT_Q8_0         = 1;
    public static final int KV_QUANT_Q4_0         = 2;
    public static final int KV_QUANT_TURBO3       = 3;
    public static final int KV_QUANT_K8V3         = 4;
    public static final int KV_QUANT_TURBO3_2ZONE = 5;

    private long engineHandle;
    private long sessionHandle;

    public PocketLiteEngine(String modelPath) {
        this(modelPath, null, BACKEND_AUTO, MEM_TIER_AUTO, 0, KV_QUANT_AUTO, null);
    }

    public PocketLiteEngine(
            String modelPath,
            String mmprojPath,
            int backendType,
            int memoryTier,
            int maxContextTokens,
            int kvQuant,
            String qnnPluginPath) {
        this.engineHandle = PocketNative.nativeCreateEngineEx(
                modelPath, mmprojPath, backendType, memoryTier, maxContextTokens, kvQuant, qnnPluginPath);
        if (this.engineHandle == 0L) {
            throw new IllegalStateException("PocketRT failed to initialize GGUF engine: " + modelPath);
        }
        this.sessionHandle = PocketNative.nativeCreateSession(this.engineHandle);
        if (this.sessionHandle == 0L) {
            PocketNative.nativeDestroyEngine(this.engineHandle);
            this.engineHandle = 0L;
            throw new IllegalStateException("PocketRT failed to initialize inference session");
        }
    }

    public synchronized String chat(String[] roles, String[] contents, int maxNewTokens, float temperature) {
        ensureOpen();
        String prompt = PocketNative.nativeFormatChatPrompt(engineHandle, 0, roles, contents, true, false);
        double[] metrics = new double[16];
        return PocketNative.nativeGenerateBitmap(
                engineHandle, sessionHandle, null, prompt, maxNewTokens, temperature, false, metrics);
    }

    public synchronized String chatUser(String userMessage) {
        return chat(new String[]{"user"}, new String[]{userMessage}, 256, 0.0f);
    }

    public synchronized String extractJson(Bitmap bitmap, String instruction, String jsonSchema) {
        ensureOpen();
        double[] metrics = new double[16];
        String res = PocketNative.nativeExtractJsonBitmap(
                engineHandle, sessionHandle, bitmap, instruction, jsonSchema, metrics);
        if (res == null || res.isEmpty()) {
            throw new IllegalStateException("PocketRT structured JSON extraction failed or truncated");
        }
        return res;
    }

    public synchronized String routeToolCall(String query, String toolsJson) {
        ensureOpen();
        double[] metrics = new double[16];
        String res = PocketNative.nativeRouteToolCall(engineHandle, sessionHandle, query, toolsJson, metrics);
        if (res == null || res.isEmpty()) {
            throw new IllegalStateException("PocketRT offline tool routing failed or truncated");
        }
        return res;
    }

    public synchronized float[] embed(String text) {
        ensureOpen();
        return PocketNative.nativeEmbedText(engineHandle, sessionHandle, text, 0, true);
    }

    public synchronized void reset(boolean keepPinnedPrefix) {
        ensureOpen();
        PocketNative.nativeResetSession(sessionHandle, keepPinnedPrefix);
    }

    public synchronized void cancel() {
        if (sessionHandle != 0L) {
            PocketNative.nativeCancelSession(sessionHandle);
        }
    }

    private void ensureOpen() {
        if (engineHandle == 0L || sessionHandle == 0L) {
            throw new IllegalStateException("PocketLiteEngine is already closed");
        }
    }

    @Override
    public synchronized void close() {
        if (sessionHandle != 0L) {
            PocketNative.nativeDestroySession(sessionHandle);
            sessionHandle = 0L;
        }
        if (engineHandle != 0L) {
            PocketNative.nativeDestroyEngine(engineHandle);
            engineHandle = 0L;
        }
    }
}
