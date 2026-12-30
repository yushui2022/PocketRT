package org.pocketrt.showcase

/*
 * PocketRT Enterprise Design System Tokens (Kotlin / Jetpack Compose reference).
 *
 * Aligns 1:1 with DesignSystem.java and DesignSystem.swift:
 *  - Semantic color tokens only (brand accent <= 10% screen area, dark neutral surface #0E1116/#161B22)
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
    // Semantic Colors (ARGB)
    const val BG: Long                 = 0xFF0E1116
    const val SURFACE: Long            = 0xFF161B22
    const val SURFACE_HIGH: Long       = 0xFF1F2630
    const val OUTLINE: Long            = 0x14FFFFFF
    const val ON_SURFACE: Long         = 0xFFF0F3F8
    const val ON_SURFACE_VARIANT: Long = 0xFF9BA3B0
    const val PRIMARY: Long            = 0xFF3B82F6
    const val ON_PRIMARY: Long         = 0xFFFFFFFF
    const val PRIMARY_CONTAINER: Long  = 0xFF1A2A42
    const val SUCCESS: Long            = 0xFF22C55E
    const val WARNING: Long            = 0xFFF59E0B
    const val ERROR: Long              = 0xFFEF4444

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
