package org.pocketrt

import android.content.ComponentCallbacks2
import android.graphics.Bitmap
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.Json
import java.io.Closeable
import java.nio.ByteBuffer
import java.util.concurrent.atomic.AtomicBoolean

enum class PocketBackend(val code: Int) {
    AUTO(0),
    CPU_REF(1),
    KLEIDIAI_CPU(2),
    METAL(3),
    VULKAN(4)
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
    TURBO3(3)
}

data class PocketMemoryStats(
    val mmapCleanWeightBytes: Long,
    val osDirtyFootprintBytes: Long,
    val budgetLimitBytes: Long,
    val decodeHeapAllocCount: Long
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
    val speculativeTokensAccepted: Int = 0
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
    @JvmStatic external fun nativeCreateSession(engineHandle: Long): Long
    @JvmStatic external fun nativeResetSession(sessionHandle: Long, keepPinnedPrefix: Boolean)
    @JvmStatic external fun nativeDestroySession(sessionHandle: Long)
    @JvmStatic external fun nativeCancelSession(sessionHandle: Long)
    @JvmStatic external fun nativeClearCancelSession(sessionHandle: Long)
    @JvmStatic external fun nativeMaxContextTokens(sessionHandle: Long): Int
    @JvmStatic external fun nativeCurrentContextTokens(sessionHandle: Long): Int
    @JvmStatic external fun nativeTrimUnusedKv(sessionHandle: Long)
    @JvmStatic external fun nativePinSystemPrefix(sessionHandle: Long, systemPrompt: String): Boolean
    @JvmStatic external fun nativeSaveKvSnapshot(sessionHandle: Long, path: String): Boolean
    @JvmStatic external fun nativeLoadKvSnapshot(sessionHandle: Long, path: String): Boolean
    @JvmStatic external fun nativeGetMemoryStats(engineHandle: Long): LongArray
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
    internal var handle: Long = PocketNative.nativeCreateEngineEx(
        modelPath, mmprojPath, backend.code, memoryTier.code, maxContextTokens, kvQuant.code, qnnPluginPath
    )

    @PublishedApi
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
        if (!closed.get() && handle != 0L) {
            PocketNative.nativeSetForeground(handle, isForeground)
        }
    }

    /** Thread-safe atomic cancellation for an in-flight generate/extract/route call. */
    fun cancel() {
        val s = sessionHandle
        if (!closed.get() && s != 0L) {
            PocketNative.nativeCancelSession(s)
        }
    }

    /** Query the resolved maximum context length (tokens) and active KV cache length. */
    fun maxContextTokens(): Int {
        val s = sessionHandle
        return if (!closed.get() && s != 0L) PocketNative.nativeMaxContextTokens(s) else 0
    }

    fun currentContextTokens(): Int {
        val s = sessionHandle
        return if (!closed.get() && s != 0L) PocketNative.nativeCurrentContextTokens(s) else 0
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

    suspend fun resetSession(keepPinnedPrefix: Boolean = true) = withContext(Dispatchers.Default) {
        callMutex.withLock {
            if (!closed.get() && sessionHandle != 0L) {
                PocketNative.nativeResetSession(sessionHandle, keepPinnedPrefix)
            }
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

    fun memoryStats(): PocketMemoryStats {
        check(!closed.get() && handle != 0L) { "PocketEngine is closed" }
        val raw = PocketNative.nativeGetMemoryStats(handle)
        return PocketMemoryStats(raw[0], raw[1], raw[2], raw[3])
    }

    /** Multimodal or text-only Q&A generation (set `continueConversation = true` for incremental multi-turn KV reuse). */
    suspend fun generate(
        prompt: String,
        bitmap: Bitmap? = null,
        maxNewTokens: Int = 128,
        temperature: Float = 0.0f,
        continueConversation: Boolean = false
    ): Pair<String, PocketPerfMetrics> = withContext(Dispatchers.Default) {
        callMutex.withLock {
            check(!closed.get() && handle != 0L && sessionHandle != 0L) { "PocketEngine is closed" }
            PocketNative.nativeClearCancelSession(sessionHandle)
            val rawMetrics = DoubleArray(13)
            val text = PocketNative.nativeGenerateBitmap(
                handle, sessionHandle, bitmap, prompt, maxNewTokens, temperature, continueConversation, rawMetrics
            ) ?: error("PocketRT nativeGenerateBitmap failed")
            text to parseMetrics(rawMetrics)
        }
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
            val rawMetrics = DoubleArray(13)
            val rawJson = PocketNative.nativeExtractJsonBitmap(
                handle, sessionHandle, bitmap, instruction, jsonSchema, rawMetrics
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
            val rawMetrics = DoubleArray(13)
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
            val rawMetrics = DoubleArray(13)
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
        speculativeTokensAccepted = if (m.size > 12) m[12].toInt() else 0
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
    }
}
