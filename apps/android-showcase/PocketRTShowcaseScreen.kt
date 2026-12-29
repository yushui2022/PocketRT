package org.pocketrt.showcase

/*
 * PocketRT Official Android Showcase Screen (Jetpack Compose)
 * Demonstrates:
 *   1. Local Gallery / Receipt Batch Typed JSON Extraction (0 cloud upload)
 *   2. In-App Offline Function Calling (<300ms via Jump-Ahead FSM)
 *   3. Heterogeneous Silicon Benchmark (Qualcomm QNN HTP + Vulkan 1.1 + Arm KleidiAI NEON)
 */
data class ShowcaseMetricsCard(
    val deviceSoC: String,
    val activeBackend: String,
    val apkBinaryDeltaMB: Double,
    val peakDirtyRamMB: Double,
    val effectiveTokPerSec: Double,
    val jumpAheadFastTokenRatio: Double,
    val bandwidthUtilPct: Double
)
