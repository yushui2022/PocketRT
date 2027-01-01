package org.pocketrt.showcase

/*
 * PocketRT Enterprise Design System Tokens (Kotlin / Jetpack Compose reference).
 *
 * Aligns 1:1 with DesignSystem.java and DesignSystem.swift:
 *  - Semantic color tokens only (Enterprise Light scale #F6F7F9/#FFFFFF, brand accent <= 10% screen area)
 *  - Strict 4dp spacing grid (4 / 8 / 12 / 16 / 24 / 32)
 *  - Strict radii: Tag 8dp, Control 12dp, Card 16dp (ZERO capsule indicators or pill buttons)
 *  - Weights strictly 400 / 500 / 600 with tabular numerals ("tnum") on all telemetry values
 *  - Clean Empty / Running / Result / Error states with zero bundled demo fixtures
 */
data class PerformanceTelemetry(
    val deviceSoC: String,
    val gpuName: String,
    val neonGemvGbps: Double,
    val neonGemvMs: Double,
    val gpuGemvGbps: Double,
    val gpuGemvMs: Double,
    val nv12PreprocessMs: Double,
    val modelName: String?,
    val prefillTokPerSec: Double,
    val decodeTokPerSec: Double,
    val visionEncodeMs: Double,
    val dirtyRamMB: Double,
    val mappedWeightMB: Double,
    val decodeHeapAllocs: Long
)

object PocketDesignTokens {
    // Semantic Colors — Enterprise Light (ARGB)
    const val BG: Long                 = 0xFFF6F7F9
    const val SURFACE: Long            = 0xFFFFFFFF
    const val SURFACE_HIGH: Long       = 0xFFEEF1F5
    const val OUTLINE: Long            = 0x140F172A
    const val ON_SURFACE: Long         = 0xFF0F172A
    const val ON_SURFACE_VARIANT: Long = 0xFF475569
    const val PRIMARY: Long            = 0xFF2563EB
    const val ON_PRIMARY: Long         = 0xFFFFFFFF
    const val PRIMARY_CONTAINER: Long  = 0xFFEFF6FF
    const val SUCCESS: Long            = 0xFF15803D
    const val WARNING: Long            = 0xFFB45309
    const val ERROR: Long              = 0xFFB91C1C

    // 4dp Spacing Grid
    const val SPACE_4: Int  = 4
    const val SPACE_8: Int  = 8
    const val SPACE_12: Int = 12
    const val SPACE_16: Int = 16
    const val SPACE_24: Int = 24
    const val SPACE_32: Int = 32

    // Non-Capsule Corner Radii (dp)
    const val RADIUS_TAG: Int     = 8
    const val RADIUS_CONTROL: Int = 12
    const val RADIUS_CARD: Int    = 16
}
