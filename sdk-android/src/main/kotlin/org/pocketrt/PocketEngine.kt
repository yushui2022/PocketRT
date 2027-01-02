package org.pocketrt

import android.content.ComponentCallbacks2
import android.graphics.Bitmap
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.buffer
import kotlinx.coroutines.flow.channelFlow
import kotlinx.coroutines.isActive
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import java.io.Closeable
import java.nio.ByteBuffer
import java.util.concurrent.atomic.AtomicBoolean

enum class PocketBackend(val code: Int) {
    AUTO(0),
    CPU_REF(1),
    ARM_NEON(2),
    METAL(3),
    VULKAN(4);

    companion object {
        /** Deprecated source-compatibility alias for [ARM_NEON] (clean-room MIT Arm64 NEON/SDOT/BFMMLA backend). */
        val KLEIDIAI_CPU: PocketBackend = ARM_NEON
        fun fromCode(code: Int): PocketBackend = entries.firstOrNull { it.code == code } ?: AUTO
    }
}

enum class PocketMemoryTier(val code: Int) {
    AUTO(0),
    STRICT_4GB(1),
    BALANCED_6GB(2),
    PRO_8GB(3)
}

enum class PocketKVQuant(val code: Int) {
    AUTO(0),
    Q8_0(1),
    Q4_0(2),
    TURBO3(3),
    K8V3(4),
    TURBO3_2ZONE(5);

    companion object {
        fun fromCode(code: Int): PocketKVQuant = entries.firstOrNull { it.code == code } ?: Q8_0
    }
}

enum class PocketChatTemplate(val code: Int) {
    AUTO(0),
    CHATML(1),
    LLAMA3(2),
    GEMMA(3),
    PHI3(4),
    MISTRAL(5),
    DEEPSEEK_R1(6),
    SMOLVLM(7);

    companion object {
        fun fromCode(code: Int): PocketChatTemplate = entries.firstOrNull { it.code == code } ?: CHATML
    }
}

enum class PocketPoolingType(val code: Int) {
    AUTO(0),
    MEAN(1),
    CLS(2),
    LAST(3)
}

@Serializable
data class PocketChatMessage(
    val role: String,
    val content: String
) {
    companion object {
        fun system(content: String) = PocketChatMessage("system", content)
        fun user(content: String) = PocketChatMessage("user", content)
        fun assistant(content: String) = PocketChatMessage("assistant", content)
        fun tool(content: String) = PocketChatMessage("tool", content)
    }
}

data class PocketMemoryStats(
    val mmapCleanWeightBytes: Long,
    val osDirtyFootprintBytes: Long,
    val budgetLimitBytes: Long,
    val decodeHeapAllocCount: Long,
    val arenaCapacityBytes: Long = 0L,
    val arenaPeakUsedBytes: Long = 0L,
    val kvCacheAllocatedBytes: Long = 0L
)

data class PocketPerfMetrics(
    val visionPreprocessMs: Double,
    val visionEncodeMs: Double,
    val prefillMs: Double,
    val decodeMs: Double,
    val generatedTokensTotal: Int,
    val jumpAheadTokensFast: Int,
    val effectiveTokensPerSec: Double,
    val effectiveBandwidthGBps: Double,
    val modelForwardSteps: Int = 0,
    val visualPatchesTotal: Int = 0,
    val visualPatchesCached: Int = 0,
    val speculativeTokensDrafted: Int = 0,
    val speculativeTokensAccepted: Int = 0,
    val promptTokens: Int = 0
)

data class ExtractionResult<T>(
    val value: T,
    val rawJson: String,
    val metrics: PocketPerfMetrics
)

internal object PocketNative {
    init {
        System.loadLibrary("pocketrt_jni")
    }

    @JvmStatic external fun nativeVersion(): String
    @JvmStatic external fun nativeProbeCapabilitiesJson(): String
    @JvmStatic external fun nativeCreateEngine(
        modelPath: String,
        mmprojPath: String?,
        backendType: Int,
        memoryTier: Int,
        maxContextTokens: Int,
        qnnPluginPath: String?
    ): Long
    @JvmStatic external fun nativeCreateEngineEx(
        modelPath: String,
        mmprojPath: String?,
        backendType: Int,
        memoryTier: Int,
        maxContextTokens: Int,
        kvQuant: Int,
        qnnPluginPath: String?
    ): Long
    @JvmStatic external fun nativeDestroyEngine(engineHandle: Long)
    @JvmStatic external fun nativeSetForeground(engineHandle: Long, isForeground: Boolean)
    @JvmStatic external fun nativeActiveBackend(engineHandle: Long): Int
    @JvmStatic external fun nativeCreateSession(engineHandle: Long): Long
    @JvmStatic external fun nativeResetSession(sessionHandle: Long, keepPinnedPrefix: Boolean)
    @JvmStatic external fun nativeDestroySession(sessionHandle: Long)
    @JvmStatic external fun nativeCancelSession(sessionHandle: Long)
    @JvmStatic external fun nativeClearCancelSession(sessionHandle: Long)
    @JvmStatic external fun nativeMaxContextTokens(sessionHandle: Long): Int
    @JvmStatic external fun nativeCurrentContextTokens(sessionHandle: Long): Int
    @JvmStatic external fun nativeSessionKvQuant(sessionHandle: Long): Int
    @JvmStatic external fun nativeDetectedChatTemplate(engineHandle: Long): Int
    @JvmStatic external fun nativeEmbeddingDim(engineHandle: Long): Int
    @JvmStatic external fun nativeEmbedText(
        engineHandle: Long,
        sessionHandle: Long,
        text: String,
        poolingCode: Int,
        l2Normalize: Boolean
    ): FloatArray?
    @JvmStatic external fun nativeFormatChatPrompt(
        engineHandle: Long,
        templateCode: Int,
        roles: Array<String>,
        contents: Array<String>,
        addGenPrompt: Boolean,
        enableThinking: Boolean
    ): String?
    @JvmStatic external fun nativeTrimUnusedKv(sessionHandle: Long)
    @JvmStatic external fun nativePinSystemPrefix(sessionHandle: Long, systemPrompt: String): Boolean
    @JvmStatic external fun nativePinSpan(sessionHandle: Long, startToken: Int, endToken: Int): Boolean
    @JvmStatic external fun nativeClearPinnedSpans(sessionHandle: Long)
    @JvmStatic external fun nativePinnedSpanCount(sessionHandle: Long): Int
    @JvmStatic external fun nativeSetQuestPageBudget(sessionHandle: Long, maxFarPages: Int): Boolean
    @JvmStatic external fun nativeCompactContext(
        sessionHandle: Long,
        instruction: String?,
        maxSummaryTokens: Int,
        outMetrics: DoubleArray
    ): String?
    @JvmStatic external fun nativeSaveKvSnapshot(sessionHandle: Long, path: String): Boolean
    @JvmStatic external fun nativeLoadKvSnapshot(sessionHandle: Long, path: String): Boolean
    @JvmStatic external fun nativeGetMemoryStats(engineHandle: Long): LongArray

    fun interface TokenCallback {
        fun onToken(piece: String): Boolean
    }

    @JvmStatic external fun nativeGenerateBitmap(
        engineHandle: Long,
        sessionHandle: Long,
        bitmap: Bitmap?,
        prompt: String,
        maxNewTokens: Int,
        temperature: Float,
        continueConversation: Boolean,
        outMetrics: DoubleArray
    ): String?
    @JvmStatic external fun nativeGenerateStreamBitmap(
        engineHandle: Long,
        sessionHandle: Long,
        bitmap: Bitmap?,
        prompt: String,
        maxNewTokens: Int,
        temperature: Float,
        continueConversation: Boolean,
        callback: TokenCallback?,
        outMetrics: DoubleArray
    ): String?
    @JvmStatic external fun nativeGenerateBitmaps(
        engineHandle: Long,
        sessionHandle: Long,
        bitmaps: Array<Bitmap>?,
        prompt: String,
        maxNewTokens: Int,
        temperature: Float,
        continueConversation: Boolean,
        callback: TokenCallback?,
        outMetrics: DoubleArray
    ): String?
    @JvmStatic external fun nativeGenerateBitmapsEx(
        engineHandle: Long,
        sessionHandle: Long,
        bitmaps: Array<Bitmap>?,
        prompt: String,
        maxNewTokens: Int,
        temperature: Float,
        topK: Int,
        topP: Float,
        minP: Float,
        repeatPenalty: Float,
        penaltyLastN: Int,
        continueConversation: Boolean,
        callback: TokenCallback?,
        outMetrics: DoubleArray
    ): String?
    @JvmStatic external fun nativeExtractJsonBitmap(
        engineHandle: Long,
        sessionHandle: Long,
        bitmap: Bitmap?,
        instruction: String,
        jsonSchema: String,
        outMetrics: DoubleArray
    ): String?
    @JvmStatic external fun nativeExtractJsonNv12(
        engineHandle: Long,
        sessionHandle: Long,
        yDirectBuf: ByteBuffer,
        yStride: Int,
        uvDirectBuf: ByteBuffer,
        uvStride: Int,
        width: Int,
        height: Int,
        instruction: String,
        jsonSchema: String,
        outMetrics: DoubleArray
    ): String?
    @JvmStatic external fun nativeRouteToolCall(
        engineHandle: Long,
        sessionHandle: Long,
        query: String,
        toolsJson: String,
        outMetrics: DoubleArray
    ): String?
}

/**
 * PocketRT Android SDK (<1 MB stripped arm64-v8a .so delta, MIT licensed).
 * Supports Khronos Vulkan 1.1+ GPU (Adreno/Mali), runtime AT_HWCAP dotprod Arm64 CPU fallback,
 * external multimodal `mmproj` encoders (4 VLM families), persistent reusable Session
 * (prefix KV pinning), zero-copy NV12 ByteBuffer intake, lifecycle/onTrimMemory guards,
 * and optional Qualcomm QNN HTP plugin.
 */
class PocketEngine(
    modelPath: String,
    mmprojPath: String? = null,
    backend: PocketBackend = PocketBackend.AUTO,
    memoryTier: PocketMemoryTier = PocketMemoryTier.AUTO,
    maxContextTokens: Int = 0,
    qnnPluginPath: String? = null,
    kvQuant: PocketKVQuant = PocketKVQuant.AUTO,
    @PublishedApi internal val jsonSerializer: Json = Json { ignoreUnknownKeys = true }
) : Closeable {

    @PublishedApi
    @Volatile
    internal var handle: Long = PocketNative.nativeCreateEngineEx(
        modelPath, mmprojPath, backend.code, memoryTier.code, maxContextTokens, kvQuant.code, qnnPluginPath
    )

    @PublishedApi
    @Volatile
    internal var sessionHandle: Long = 0L

    @PublishedApi
    internal val closed = AtomicBoolean(false)

    @PublishedApi
    internal val callMutex = Mutex()

    init {
        require(handle != 0L) { "Failed to initialize PocketRT engine from model: $modelPath" }
        sessionHandle = PocketNative.nativeCreateSession(handle)
        if (sessionHandle == 0L) {
            PocketNative.nativeDestroyEngine(handle)
            handle = 0L
            error("Failed to initialize reusable PocketRT session")
        }
    }

    /** Pause/resume GPU submissions in sync with Activity/Process foreground state. */
    fun notifyForeground(isForeground: Boolean) {
        val e = handle
        if (!closed.get() && e != 0L) {
            PocketNative.nativeSetForeground(e, isForeground)
        }
    }

    /** Thread-safe atomic cancellation for an in-flight generate/extract/route call. */
    fun cancel() {
        val s = sessionHandle
        if (!closed.get() && s != 0L) {
            PocketNative.nativeCancelSession(s)
        }
    }

    /** Query the resolved compute backend active on this engine instance. */
    fun activeBackend(): PocketBackend = runBlocking {
        callMutex.withLock {
            val e = handle
            if (!closed.get() && e != 0L) PocketBackend.fromCode(PocketNative.nativeActiveBackend(e)) else PocketBackend.AUTO
        }
    }

    /** Query the resolved maximum context length (tokens) and active KV cache length. */
    fun maxContextTokens(): Int = runBlocking {
        callMutex.withLock {
            val s = sessionHandle
            if (!closed.get() && s != 0L) PocketNative.nativeMaxContextTokens(s) else 0
        }
    }

    fun currentContextTokens(): Int = runBlocking {
        callMutex.withLock {
            val s = sessionHandle
            if (!closed.get() && s != 0L) PocketNative.nativeCurrentContextTokens(s) else 0
        }
    }

    /** Query the resolved KV cache quantization mode of the active session. */
    fun activeKvQuant(): PocketKVQuant = runBlocking {
        callMutex.withLock {
            val s = sessionHandle
            if (!closed.get() && s != 0L) PocketKVQuant.fromCode(PocketNative.nativeSessionKvQuant(s)) else PocketKVQuant.Q8_0
        }
    }

    /** Query the chat template family auto-detected from GGUF metadata. */
    fun chatTemplate(): PocketChatTemplate = runBlocking {
        callMutex.withLock {
            val e = handle
            if (!closed.get() && e != 0L) PocketChatTemplate.fromCode(PocketNative.nativeDetectedChatTemplate(e)) else PocketChatTemplate.CHATML
        }
    }

    /** Query the dense semantic embedding vector dimension (`hidden_dim`) of the loaded model. */
    fun embeddingDim(): Int = runBlocking {
        callMutex.withLock {
            val e = handle
            if (!closed.get() && e != 0L) PocketNative.nativeEmbeddingDim(e) else 0
        }
    }

    /** Compute a dense semantic embedding vector for on-device RAG, semantic search, and deduplication. */
    suspend fun embed(
        text: String,
        pooling: PocketPoolingType = PocketPoolingType.AUTO,
        normalize: Boolean = true
    ): FloatArray = withContext(Dispatchers.Default) {
        callMutex.withLock {
            check(!closed.get() && handle != 0L && sessionHandle != 0L) { "PocketEngine is closed" }
            PocketNative.nativeClearCancelSession(sessionHandle)
            PocketNative.nativeEmbedText(handle, sessionHandle, text, pooling.code, normalize)
                ?: error("PocketRT nativeEmbedText failed")
        }
    }

    /** Format OpenAI-style chat messages into the model's exact prompt string. */
    fun formatChatPrompt(
        messages: List<PocketChatMessage>,
        template: PocketChatTemplate = PocketChatTemplate.AUTO,
        addGenerationPrompt: Boolean = true,
        enableThinking: Boolean = false
    ): String = runBlocking {
        callMutex.withLock {
            check(!closed.get() && handle != 0L) { "PocketEngine is closed" }
            val roles = Array(messages.size) { messages[it].role }
            val contents = Array(messages.size) { messages[it].content }
            PocketNative.nativeFormatChatPrompt(
                handle, template.code, roles, contents, addGenerationPrompt, enableThinking
            ) ?: error("PocketRT nativeFormatChatPrompt failed")
        }
    }

    /** Bridge from Android ComponentCallbacks2.onTrimMemory(level). */
    fun onTrimMemory(level: Int) {
        if (closed.get() || handle == 0L) return
        if (level >= ComponentCallbacks2.TRIM_MEMORY_UI_HIDDEN) {
            PocketNative.nativeSetForeground(handle, false)
        }
        if (level >= ComponentCallbacks2.TRIM_MEMORY_RUNNING_MODERATE && callMutex.tryLock()) {
            try {
                if (!closed.get() && sessionHandle != 0L) {
                    if (level >= ComponentCallbacks2.TRIM_MEMORY_RUNNING_LOW) {
                        val dropPrefix = level >= ComponentCallbacks2.TRIM_MEMORY_COMPLETE
                        PocketNative.nativeResetSession(sessionHandle, !dropPrefix)
                    }
                    PocketNative.nativeTrimUnusedKv(sessionHandle)
                }
            } finally {
                callMutex.unlock()
            }
        }
    }

    suspend fun pinSystemPrefix(systemPrompt: String): Boolean = withContext(Dispatchers.Default) {
        callMutex.withLock {
            check(!closed.get() && sessionHandle != 0L) { "PocketEngine is closed" }
            PocketNative.nativePinSystemPrefix(sessionHandle, systemPrompt)
        }
    }

    /** Pin a non-contiguous token span `[startToken, endToken)` in lossless FP16 precision (protected from eviction). */
    suspend fun pinSpan(startToken: Int, endToken: Int): Boolean = withContext(Dispatchers.Default) {
        callMutex.withLock {
            check(!closed.get() && sessionHandle != 0L) { "PocketEngine is closed" }
            PocketNative.nativePinSpan(sessionHandle, startToken, endToken)
        }
    }

    suspend fun clearPinnedSpans() = withContext(Dispatchers.Default) {
        callMutex.withLock {
            if (!closed.get() && sessionHandle != 0L) {
                PocketNative.nativeClearPinnedSpans(sessionHandle)
            }
        }
    }

    fun pinnedSpanCount(): Int = runBlocking {
        callMutex.withLock {
            val s = sessionHandle
            if (!closed.get() && s != 0L) PocketNative.nativePinnedSpanCount(s) else 0
        }
    }

    /** Configure MIT Quest 16-token page bounding-box Far-Zone budget (`0` = exact scan, `>0` = top-B pages). */
    suspend fun setQuestPageBudget(maxFarPages: Int): Boolean = withContext(Dispatchers.Default) {
        callMutex.withLock {
            check(!closed.get() && sessionHandle != 0L) { "PocketEngine is closed" }
            PocketNative.nativeSetQuestPageBudget(sessionHandle, maxFarPages)
        }
    }

    suspend fun resetSession(keepPinnedPrefix: Boolean = true) = withContext(Dispatchers.Default) {
        callMutex.withLock {
            if (!closed.get() && sessionHandle != 0L) {
                PocketNative.nativeResetSession(sessionHandle, keepPinnedPrefix)
            }
        }
    }

    /**
     * Rolling context compaction for long multi-turn sessions: summarizes the active resident KV
     * context incrementally, rewinds while preserving any pinned system prefix, re-seeds the
     * compacted memory block, and reclaims unused physical KV RAM pages via OS `madvise`.
     */
    suspend fun compactContext(
        instruction: String? = null,
        maxSummaryTokens: Int = 128
    ): Pair<String, PocketPerfMetrics> = withContext(Dispatchers.Default) {
        callMutex.withLock {
            check(!closed.get() && sessionHandle != 0L) { "PocketEngine is closed" }
            PocketNative.nativeClearCancelSession(sessionHandle)
            val rawMetrics = DoubleArray(14)
            val summary = PocketNative.nativeCompactContext(
                sessionHandle, instruction, maxSummaryTokens, rawMetrics
            ) ?: error("PocketRT nativeCompactContext failed")
            summary to parseMetrics(rawMetrics)
        }
    }

    /** Save active quantized KV cache & recurrent state atomically to a `.kvsnap` file. */
    suspend fun saveKvSnapshot(path: String): Boolean = withContext(Dispatchers.IO) {
        callMutex.withLock {
            !closed.get() && sessionHandle != 0L && PocketNative.nativeSaveKvSnapshot(sessionHandle, path)
        }
    }

    /** Restore a `.kvsnap` snapshot for instant 0-prefill session resume (~50ms TTFT). */
    suspend fun loadKvSnapshot(path: String): Boolean = withContext(Dispatchers.IO) {
        callMutex.withLock {
            !closed.get() && sessionHandle != 0L && PocketNative.nativeLoadKvSnapshot(sessionHandle, path)
        }
    }

    fun memoryStats(): PocketMemoryStats = runBlocking {
        callMutex.withLock {
            check(!closed.get() && handle != 0L) { "PocketEngine is closed" }
            val raw = PocketNative.nativeGetMemoryStats(handle)
            PocketMemoryStats(
                mmapCleanWeightBytes = raw[0],
                osDirtyFootprintBytes = raw[1],
                budgetLimitBytes = raw[2],
                decodeHeapAllocCount = raw[3],
                arenaCapacityBytes = if (raw.size > 4) raw[4] else 0L,
                arenaPeakUsedBytes = if (raw.size > 5) raw[5] else 0L,
                kvCacheAllocatedBytes = if (raw.size > 6) raw[6] else 0L
            )
        }
    }

    @PublishedApi
    internal fun ensureArgb8888(bmp: Bitmap): Bitmap {
        if (bmp.config == Bitmap.Config.ARGB_8888) return bmp
        return bmp.copy(Bitmap.Config.ARGB_8888, false)
            ?: error("Failed to convert Bitmap (${bmp.config}) to ARGB_8888")
    }

    /** Multimodal or text-only Q&A generation (set `continueConversation = true` for incremental multi-turn KV reuse). */
    suspend fun generate(
        prompt: String,
        bitmap: Bitmap? = null,
        maxNewTokens: Int = 128,
        temperature: Float = 0.0f,
        topK: Int = 40,
        topP: Float = 0.95f,
        minP: Float = 0.05f,
        repeatPenalty: Float = 1.0f,
        penaltyLastN: Int = 64,
        continueConversation: Boolean = false
    ): Pair<String, PocketPerfMetrics> = withContext(Dispatchers.Default) {
        callMutex.withLock {
            check(!closed.get() && handle != 0L && sessionHandle != 0L) { "PocketEngine is closed" }
            PocketNative.nativeClearCancelSession(sessionHandle)
            val rawMetrics = DoubleArray(14)
            val arr = bitmap?.let { arrayOf(ensureArgb8888(it)) }
            val text = PocketNative.nativeGenerateBitmapsEx(
                handle, sessionHandle, arr, prompt, maxNewTokens, temperature,
                topK, topP, minP, repeatPenalty, penaltyLastN,
                continueConversation, null, rawMetrics
            ) ?: error("PocketRT nativeGenerateBitmapsEx failed")
            text to parseMetrics(rawMetrics)
        }
    }

    /** Multi-image multimodal comparison & document Q&A (`bitmaps` interleaved at `<image>` placeholders or user turn start). */
    suspend fun generateMultiImage(
        prompt: String,
        bitmaps: List<Bitmap>,
        maxNewTokens: Int = 256,
        temperature: Float = 0.0f,
        topK: Int = 40,
        topP: Float = 0.95f,
        minP: Float = 0.05f,
        repeatPenalty: Float = 1.0f,
        penaltyLastN: Int = 64,
        continueConversation: Boolean = false
    ): Pair<String, PocketPerfMetrics> = withContext(Dispatchers.Default) {
        callMutex.withLock {
            check(!closed.get() && handle != 0L && sessionHandle != 0L) { "PocketEngine is closed" }
            PocketNative.nativeClearCancelSession(sessionHandle)
            val rawMetrics = DoubleArray(14)
            val arr = bitmaps.map { ensureArgb8888(it) }.toTypedArray()
            val text = PocketNative.nativeGenerateBitmapsEx(
                handle, sessionHandle, arr, prompt, maxNewTokens, temperature,
                topK, topP, minP, repeatPenalty, penaltyLastN,
                continueConversation, null, rawMetrics
            ) ?: error("PocketRT nativeGenerateBitmapsEx failed")
            text to parseMetrics(rawMetrics)
        }
    }

    /** Streaming generation with per-token callback (return `false` from `onToken` to stop early). */
    suspend fun generateStream(
        prompt: String,
        bitmap: Bitmap? = null,
        maxNewTokens: Int = 256,
        temperature: Float = 0.0f,
        topK: Int = 40,
        topP: Float = 0.95f,
        minP: Float = 0.05f,
        repeatPenalty: Float = 1.0f,
        penaltyLastN: Int = 64,
        continueConversation: Boolean = false,
        onToken: (String) -> Boolean
    ): Pair<String, PocketPerfMetrics> = withContext(Dispatchers.Default) {
        callMutex.withLock {
            check(!closed.get() && handle != 0L && sessionHandle != 0L) { "PocketEngine is closed" }
            PocketNative.nativeClearCancelSession(sessionHandle)
            val rawMetrics = DoubleArray(14)
            val arr = bitmap?.let { arrayOf(ensureArgb8888(it)) }
            val text = PocketNative.nativeGenerateBitmapsEx(
                handle, sessionHandle, arr, prompt, maxNewTokens, temperature,
                topK, topP, minP, repeatPenalty, penaltyLastN,
                continueConversation,
                PocketNative.TokenCallback { piece -> onToken(piece) },
                rawMetrics
            ) ?: error("PocketRT nativeGenerateBitmapsEx failed")
            text to parseMetrics(rawMetrics)
        }
    }

    /** Idiomatic Kotlin `Flow<String>` token stream with automatic native cancellation on downstream collector cancel. */
    fun generateFlow(
        prompt: String,
        bitmap: Bitmap? = null,
        maxNewTokens: Int = 256,
        temperature: Float = 0.0f,
        topK: Int = 40,
        topP: Float = 0.95f,
        minP: Float = 0.05f,
        repeatPenalty: Float = 1.0f,
        penaltyLastN: Int = 64,
        continueConversation: Boolean = false
    ): Flow<String> = channelFlow {
        invokeOnClose { cancel() }
        withContext(Dispatchers.Default) {
            callMutex.withLock {
                check(!closed.get() && handle != 0L && sessionHandle != 0L) { "PocketEngine is closed" }
                PocketNative.nativeClearCancelSession(sessionHandle)
                val rawMetrics = DoubleArray(14)
                val arr = bitmap?.let { arrayOf(ensureArgb8888(it)) }
                PocketNative.nativeGenerateBitmapsEx(
                    handle, sessionHandle, arr, prompt, maxNewTokens, temperature,
                    topK, topP, minP, repeatPenalty, penaltyLastN,
                    continueConversation,
                    PocketNative.TokenCallback { piece ->
                        if (!isActive) {
                            false
                        } else {
                            if (piece.isNotEmpty()) trySend(piece)
                            isActive
                        }
                    },
                    rawMetrics
                ) ?: if (isActive) error("PocketRT nativeGenerateBitmapsEx failed")
            }
        }
    }.buffer(Channel.UNLIMITED)

    /** High-level multi-turn chat with automatic GGUF chat template formatting and O(1) Auto-LCP KV prefix reuse. */
    suspend fun chat(
        messages: List<PocketChatMessage>,
        bitmap: Bitmap? = null,
        maxNewTokens: Int = 256,
        temperature: Float = 0.0f,
        topK: Int = 40,
        topP: Float = 0.95f,
        minP: Float = 0.05f,
        repeatPenalty: Float = 1.0f,
        penaltyLastN: Int = 64,
        enableThinking: Boolean = false
    ): Pair<String, PocketPerfMetrics> {
        val formatted = formatChatPrompt(
            messages = messages,
            template = PocketChatTemplate.AUTO,
            addGenerationPrompt = true,
            enableThinking = enableThinking
        )
        return generate(
            prompt = formatted,
            bitmap = bitmap,
            maxNewTokens = maxNewTokens,
            temperature = temperature,
            topK = topK,
            topP = topP,
            minP = minP,
            repeatPenalty = repeatPenalty,
            penaltyLastN = penaltyLastN,
            continueConversation = false
        )
    }

    /** Streaming multi-turn chat returning a Kotlin `Flow<String>` of decoded UTF-8 token pieces. */
    fun chatFlow(
        messages: List<PocketChatMessage>,
        bitmap: Bitmap? = null,
        maxNewTokens: Int = 256,
        temperature: Float = 0.0f,
        topK: Int = 40,
        topP: Float = 0.95f,
        minP: Float = 0.05f,
        repeatPenalty: Float = 1.0f,
        penaltyLastN: Int = 64,
        enableThinking: Boolean = false
    ): Flow<String> {
        val formatted = formatChatPrompt(
            messages = messages,
            template = PocketChatTemplate.AUTO,
            addGenerationPrompt = true,
            enableThinking = enableThinking
        )
        return generateFlow(
            prompt = formatted,
            bitmap = bitmap,
            maxNewTokens = maxNewTokens,
            temperature = temperature,
            topK = topK,
            topP = topP,
            minP = minP,
            repeatPenalty = repeatPenalty,
            penaltyLastN = penaltyLastN,
            continueConversation = false
        )
    }

    /** Scenario 1: 3-Line Offline Receipt / Screenshot -> Strongly-Typed Kotlin Serializable! */
    suspend inline fun <reified T> extract(
        bitmap: Bitmap,
        jsonSchema: String,
        instruction: String = "Extract structured fields as JSON."
    ): ExtractionResult<T> = withContext(Dispatchers.Default) {
        callMutex.withLock {
            check(!closed.get() && handle != 0L && sessionHandle != 0L) { "PocketEngine is closed" }
            PocketNative.nativeClearCancelSession(sessionHandle)
            val rawMetrics = DoubleArray(14)
            val safeBmp = ensureArgb8888(bitmap)
            val rawJson = PocketNative.nativeExtractJsonBitmap(
                handle, sessionHandle, safeBmp, instruction, jsonSchema, rawMetrics
            ) ?: error("PocketRT nativeExtractJsonBitmap failed")
            val parsed = jsonSerializer.decodeFromString<T>(rawJson)
            ExtractionResult(parsed, rawJson, parseMetrics(rawMetrics))
        }
    }

    /** Zero-copy CameraX NV12 direct ByteBuffer extraction -> Strongly-Typed Kotlin Serializable. */
    suspend inline fun <reified T> extractNv12(
        yPlane: ByteBuffer,
        yStride: Int,
        uvPlane: ByteBuffer,
        uvStride: Int,
        width: Int,
        height: Int,
        jsonSchema: String,
        instruction: String = "Extract structured fields as JSON."
    ): ExtractionResult<T> = withContext(Dispatchers.Default) {
        require(yPlane.isDirect && uvPlane.isDirect) { "NV12 ByteBuffers must be direct" }
        callMutex.withLock {
            check(!closed.get() && handle != 0L && sessionHandle != 0L) { "PocketEngine is closed" }
            PocketNative.nativeClearCancelSession(sessionHandle)
            val rawMetrics = DoubleArray(14)
            val rawJson = PocketNative.nativeExtractJsonNv12(
                handle, sessionHandle, yPlane, yStride, uvPlane, uvStride, width, height,
                instruction, jsonSchema, rawMetrics
            ) ?: error("PocketRT nativeExtractJsonNv12 failed")
            val parsed = jsonSerializer.decodeFromString<T>(rawJson)
            ExtractionResult(parsed, rawJson, parseMetrics(rawMetrics))
        }
    }

    /** Scenario 2: In-App Offline Function Calling & Intent Router (<300ms zero-cloud dispatch). */
    suspend fun routeToolCall(
        query: String,
        toolsJson: String
    ): Pair<String, PocketPerfMetrics> = withContext(Dispatchers.Default) {
        callMutex.withLock {
            check(!closed.get() && handle != 0L && sessionHandle != 0L) { "PocketEngine is closed" }
            PocketNative.nativeClearCancelSession(sessionHandle)
            val rawMetrics = DoubleArray(14)
            val callJson = PocketNative.nativeRouteToolCall(
                handle, sessionHandle, query, toolsJson, rawMetrics
            ) ?: error("PocketRT nativeRouteToolCall failed")
            callJson to parseMetrics(rawMetrics)
        }
    }

    @PublishedApi
    internal fun parseMetrics(m: DoubleArray) = PocketPerfMetrics(
        visionPreprocessMs = m[0],
        visionEncodeMs = m[1],
        prefillMs = m[2],
        decodeMs = m[3],
        generatedTokensTotal = m[4].toInt(),
        jumpAheadTokensFast = m[5].toInt(),
        effectiveTokensPerSec = m[6],
        effectiveBandwidthGBps = m[7],
        modelForwardSteps = if (m.size > 8) m[8].toInt() else 0,
        visualPatchesTotal = if (m.size > 9) m[9].toInt() else 0,
        visualPatchesCached = if (m.size > 10) m[10].toInt() else 0,
        speculativeTokensDrafted = if (m.size > 11) m[11].toInt() else 0,
        speculativeTokensAccepted = if (m.size > 12) m[12].toInt() else 0,
        promptTokens = if (m.size > 13) m[13].toInt() else 0
    )

    override fun close() {
        if (!closed.compareAndSet(false, true)) return
        // Signal immediate atomic cancellation first so any in-flight native decode exits in milliseconds.
        val sActive = sessionHandle
        if (sActive != 0L) PocketNative.nativeCancelSession(sActive)
        // Drain any in-flight native inference call under callMutex before freeing C++ handles (zero UAF).
        runBlocking {
            callMutex.withLock {
                val s = sessionHandle
                val e = handle
                sessionHandle = 0L
                handle = 0L
                if (s != 0L) PocketNative.nativeDestroySession(s)
                if (e != 0L) PocketNative.nativeDestroyEngine(e)
            }
        }
    }

    companion object {
        val version: String get() = PocketNative.nativeVersion()
        val capabilitiesJson: String get() = PocketNative.nativeProbeCapabilitiesJson()

        fun cosineSimilarity(a: FloatArray, b: FloatArray): Float {
            val n = minOf(a.size, b.size)
            if (n == 0) return 0f
            var dot = 0.0
            var na = 0.0
            var nb = 0.0
            for (i in 0 until n) {
                val va = a[i].toDouble()
                val vb = b[i].toDouble()
                dot += va * vb
                na += va * va
                nb += vb * vb
            }
            return if (na > 0.0 && nb > 0.0) (dot / kotlin.math.sqrt(na * nb)).toFloat() else 0f
        }
    }
}
