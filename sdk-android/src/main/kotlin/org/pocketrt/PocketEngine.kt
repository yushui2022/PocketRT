package org.pocketrt

import android.graphics.Bitmap
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.Json
import java.io.Closeable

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
    val effectiveBandwidthGBps: Double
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
    @JvmStatic external fun nativeCreateEngine(
        modelPath: String,
        backendType: Int,
        memoryTier: Int,
        maxContextTokens: Int,
        qnnPluginPath: String?
    ): Long
    @JvmStatic external fun nativeDestroyEngine(engineHandle: Long)
    @JvmStatic external fun nativeGetMemoryStats(engineHandle: Long): LongArray
    @JvmStatic external fun nativeExtractJsonBitmap(
        engineHandle: Long,
        bitmap: Bitmap?,
        instruction: String,
        jsonSchema: String,
        outMetrics: DoubleArray
    ): String?
    @JvmStatic external fun nativeRouteToolCall(
        engineHandle: Long,
        query: String,
        toolsJson: String,
        outMetrics: DoubleArray
    ): String?
}

/**
 * PocketRT Android SDK (<6 MB APK binary delta, MIT licensed).
 * Supports Vulkan 1.1+ GPU (Adreno/Mali), Arm KleidiAI NEON CPU fallback,
 * and optional Qualcomm QNN Hexagon HTP vision offload plugin.
 */
class PocketEngine(
    modelPath: String,
    backend: PocketBackend = PocketBackend.AUTO,
    memoryTier: PocketMemoryTier = PocketMemoryTier.AUTO,
    maxContextTokens: Int = 0,
    qnnPluginPath: String? = null,
    @PublishedApi internal val jsonSerializer: Json = Json { ignoreUnknownKeys = true }
) : Closeable {

    @PublishedApi
    internal var handle: Long = PocketNative.nativeCreateEngine(
        modelPath, backend.code, memoryTier.code, maxContextTokens, qnnPluginPath
    )

    init {
        require(handle != 0L) { "Failed to initialize PocketRT engine from model: $modelPath" }
    }

    fun memoryStats(): PocketMemoryStats {
        val raw = PocketNative.nativeGetMemoryStats(handle)
        return PocketMemoryStats(raw[0], raw[1], raw[2], raw[3])
    }

    /** Scenario 1: 3-Line Offline Receipt / Screenshot -> Strongly-Typed Kotlin Serializable! */
    suspend inline fun <reified T> extract(
        bitmap: Bitmap,
        jsonSchema: String,
        instruction: String = "Extract structured fields as JSON."
    ): ExtractionResult<T> = withContext(Dispatchers.Default) {
        val rawMetrics = DoubleArray(8)
        val rawJson = PocketNative.nativeExtractJsonBitmap(
            handle, bitmap, instruction, jsonSchema, rawMetrics
        ) ?: error("PocketRT nativeExtractJsonBitmap failed")
        val parsed = jsonSerializer.decodeFromString<T>(rawJson)
        ExtractionResult(parsed, rawJson, parseMetrics(rawMetrics))
    }

    /** Scenario 2: In-App Offline Function Calling & Intent Router (<300ms zero-cloud dispatch). */
    suspend fun routeToolCall(
        query: String,
        toolsJson: String
    ): Pair<String, PocketPerfMetrics> = withContext(Dispatchers.Default) {
        val rawMetrics = DoubleArray(8)
        val callJson = PocketNative.nativeRouteToolCall(handle, query, toolsJson, rawMetrics)
            ?: error("PocketRT nativeRouteToolCall failed")
        callJson to parseMetrics(rawMetrics)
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
        effectiveBandwidthGBps = m[7]
    )

    override fun close() {
        if (handle != 0L) {
            PocketNative.nativeDestroyEngine(handle)
            handle = 0L
        }
    }

    companion object {
        val version: String get() = PocketNative.nativeVersion()
    }
}
