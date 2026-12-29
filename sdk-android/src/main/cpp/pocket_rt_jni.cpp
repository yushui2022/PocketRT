#include "../../../../core/include/pocket_rt.h"

#include <jni.h>
#include <cstring>
#include <string>
#include <vector>

#if defined(__ANDROID__)
#  include <android/bitmap.h>
#  include <android/log.h>
#endif

extern "C" {

JNIEXPORT jstring JNICALL
Java_org_pocketrt_PocketNative_nativeVersion(JNIEnv* env, jclass) {
    return env->NewStringUTF(prt_version_string());
}

JNIEXPORT jstring JNICALL
Java_org_pocketrt_PocketNative_nativeProbeCapabilitiesJson(JNIEnv* env, jclass) {
    prt_capabilities_t caps {};
    prt_probe_capabilities(&caps);
    char buf[512];
    std::snprintf(
        buf, sizeof(buf),
        "{\"device\":\"%s\",\"ram_bytes\":%llu,\"cores\":%u,\"tier\":%u,"
        "\"neon\":%s,\"dotprod\":%s,\"i8mm\":%s,\"vulkan\":%s,\"qnn\":%s}",
        caps.device_name,
        static_cast<unsigned long long>(caps.total_physical_ram_bytes),
        caps.cpu_logical_cores,
        static_cast<unsigned>(caps.recommended_tier),
        caps.has_arm_neon ? "true" : "false",
        caps.has_arm_dotprod ? "true" : "false",
        caps.has_arm_i8mm ? "true" : "false",
        caps.has_vulkan_compute ? "true" : "false",
        caps.has_qualcomm_qnn_plugin ? "true" : "false"
    );
    return env->NewStringUTF(buf);
}

JNIEXPORT jlong JNICALL
Java_org_pocketrt_PocketNative_nativeCreateEngine(
    JNIEnv* env,
    jclass,
    jstring jModelPath,
    jstring jMmprojPath,
    jint backendType,
    jint memoryTier,
    jint maxContextTokens,
    jstring jQnnPluginPath
) {
    if (!jModelPath) return 0;
    const char* model_cstr = env->GetStringUTFChars(jModelPath, nullptr);
    const char* mmproj_cstr = jMmprojPath ? env->GetStringUTFChars(jMmprojPath, nullptr) : nullptr;
    const char* qnn_cstr = jQnnPluginPath ? env->GetStringUTFChars(jQnnPluginPath, nullptr) : nullptr;

    prt_engine_config_t cfg = prt_default_engine_config();
    cfg.backend = static_cast<prt_backend_type_t>(backendType);
    cfg.memory_tier = static_cast<prt_memory_tier_t>(memoryTier);
    cfg.max_context_tokens = static_cast<uint32_t>(maxContextTokens > 0 ? maxContextTokens : 0);
    cfg.mmproj_gguf_path = (mmproj_cstr && mmproj_cstr[0] != '\0') ? mmproj_cstr : nullptr;
    cfg.qnn_plugin_lib_path = (qnn_cstr && qnn_cstr[0] != '\0') ? qnn_cstr : nullptr;
    if (cfg.qnn_plugin_lib_path) {
        cfg.vision_accel = PRT_VISION_ACCEL_QNN_HTP;
    }

    prt_engine_t* engine = nullptr;
    prt_status_t st = prt_engine_create(model_cstr, &cfg, &engine);

    if (qnn_cstr) env->ReleaseStringUTFChars(jQnnPluginPath, qnn_cstr);
    if (mmproj_cstr) env->ReleaseStringUTFChars(jMmprojPath, mmproj_cstr);
    env->ReleaseStringUTFChars(jModelPath, model_cstr);

    if (st != PRT_OK || !engine) {
        return 0;
    }
    return reinterpret_cast<jlong>(engine);
}

JNIEXPORT void JNICALL
Java_org_pocketrt_PocketNative_nativeDestroyEngine(JNIEnv*, jclass, jlong engineHandle) {
    auto* engine = reinterpret_cast<prt_engine_t*>(engineHandle);
    if (engine) prt_engine_destroy(engine);
}

JNIEXPORT jlongArray JNICALL
Java_org_pocketrt_PocketNative_nativeGetMemoryStats(JNIEnv* env, jclass, jlong engineHandle) {
    auto* engine = reinterpret_cast<prt_engine_t*>(engineHandle);
    prt_memory_stats_t stats {};
    if (engine) {
        prt_engine_get_memory_stats(engine, &stats);
    }
    jlong vals[4] = {
        static_cast<jlong>(stats.mmap_clean_weight_bytes),
        static_cast<jlong>(stats.os_phys_footprint_bytes),
        static_cast<jlong>(stats.budget_limit_bytes),
        static_cast<jlong>(stats.decode_heap_alloc_count)
    };
    jlongArray arr = env->NewLongArray(4);
    env->SetLongArrayRegion(arr, 0, 4, vals);
    return arr;
}

static void write_metrics_array(JNIEnv* env, jdoubleArray outMetricsArray, const prt_perf_metrics_t& metrics) {
    if (!outMetricsArray || env->GetArrayLength(outMetricsArray) < 8) return;
    jdouble mvals[8] = {
        metrics.vision_preprocess_ms,
        metrics.vision_encode_ms,
        metrics.prefill_ms,
        metrics.decode_ms,
        static_cast<jdouble>(metrics.generated_tokens_total),
        static_cast<jdouble>(metrics.jump_ahead_tokens_fast),
        metrics.effective_tokens_per_sec,
        metrics.effective_bandwidth_gbps
    };
    env->SetDoubleArrayRegion(outMetricsArray, 0, 8, mvals);
}

JNIEXPORT jstring JNICALL
Java_org_pocketrt_PocketNative_nativeGenerateBitmap(
    JNIEnv* env,
    jclass,
    jlong engineHandle,
    jobject jBitmap,
    jstring jPrompt,
    jint maxNewTokens,
    jfloat temperature,
    jdoubleArray outMetricsArray
) {
    auto* engine = reinterpret_cast<prt_engine_t*>(engineHandle);
    if (!engine || !jPrompt) return nullptr;

    prt_session_t* session = nullptr;
    if (prt_session_create(engine, &session) != PRT_OK || !session) return nullptr;

    const char* prompt_cstr = env->GetStringUTFChars(jPrompt, nullptr);

    prt_image_view_t img_view {};
    bool bitmap_locked = false;
#if defined(__ANDROID__)
    if (jBitmap) {
        AndroidBitmapInfo info {};
        void* pixels = nullptr;
        if (AndroidBitmap_getInfo(env, jBitmap, &info) == ANDROID_BITMAP_RESULT_SUCCESS &&
            info.format == ANDROID_BITMAP_FORMAT_RGBA_8888 &&
            AndroidBitmap_lockPixels(env, jBitmap, &pixels) == ANDROID_BITMAP_RESULT_SUCCESS) {
            bitmap_locked = true;
            img_view.format = PRT_PIXEL_RGBA8888;
            img_view.width = info.width;
            img_view.height = info.height;
            img_view.stride_bytes = info.stride;
            img_view.plane0_data = static_cast<const uint8_t*>(pixels);
        }
    }
#else
    (void)jBitmap;
#endif

    prt_generation_options_t opts = prt_default_generation_options();
    opts.max_new_tokens = static_cast<uint32_t>(maxNewTokens > 0 ? maxNewTokens : 128);
    opts.temperature = temperature;

    std::vector<char> out_buf(16384, '\0');
    size_t out_len = 0;
    prt_perf_metrics_t metrics {};

    prt_status_t st = prt_session_generate(
        session,
        prompt_cstr,
        bitmap_locked ? &img_view : nullptr,
        &opts,
        nullptr,
        nullptr,
        out_buf.data(),
        out_buf.size(),
        &out_len,
        &metrics
    );

#if defined(__ANDROID__)
    if (bitmap_locked) AndroidBitmap_unlockPixels(env, jBitmap);
#endif
    env->ReleaseStringUTFChars(jPrompt, prompt_cstr);
    prt_session_destroy(session);
    write_metrics_array(env, outMetricsArray, metrics);

    if (st != PRT_OK) return nullptr;
    return env->NewStringUTF(out_buf.data());
}

JNIEXPORT jstring JNICALL
Java_org_pocketrt_PocketNative_nativeExtractJsonBitmap(
    JNIEnv* env,
    jclass,
    jlong engineHandle,
    jobject jBitmap,
    jstring jInstruction,
    jstring jSchema,
    jdoubleArray outMetricsArray
) {
    auto* engine = reinterpret_cast<prt_engine_t*>(engineHandle);
    if (!engine || !jSchema) return nullptr;

    prt_session_t* session = nullptr;
    if (prt_session_create(engine, &session) != PRT_OK || !session) return nullptr;

    const char* inst_cstr = jInstruction ? env->GetStringUTFChars(jInstruction, nullptr) : nullptr;
    const char* schema_cstr = env->GetStringUTFChars(jSchema, nullptr);

    prt_image_view_t img_view {};
    bool bitmap_locked = false;
#if defined(__ANDROID__)
    if (jBitmap) {
        AndroidBitmapInfo info {};
        void* pixels = nullptr;
        if (AndroidBitmap_getInfo(env, jBitmap, &info) == ANDROID_BITMAP_RESULT_SUCCESS &&
            info.format == ANDROID_BITMAP_FORMAT_RGBA_8888 &&
            AndroidBitmap_lockPixels(env, jBitmap, &pixels) == ANDROID_BITMAP_RESULT_SUCCESS) {
            bitmap_locked = true;
            img_view.format = PRT_PIXEL_RGBA8888;
            img_view.width = info.width;
            img_view.height = info.height;
            img_view.stride_bytes = info.stride;
            img_view.plane0_data = static_cast<const uint8_t*>(pixels);
        }
    }
#else
    (void)jBitmap;
#endif

    std::vector<char> out_buf(16384, '\0');
    size_t out_len = 0;
    prt_perf_metrics_t metrics {};

    prt_status_t st = prt_extract_json(
        session,
        bitmap_locked ? &img_view : nullptr,
        inst_cstr ? inst_cstr : "Extract structured JSON.",
        schema_cstr,
        out_buf.data(),
        out_buf.size(),
        &out_len,
        &metrics
    );

#if defined(__ANDROID__)
    if (bitmap_locked) {
        AndroidBitmap_unlockPixels(env, jBitmap);
    }
#endif
    env->ReleaseStringUTFChars(jSchema, schema_cstr);
    if (inst_cstr) env->ReleaseStringUTFChars(jInstruction, inst_cstr);
    prt_session_destroy(session);
    write_metrics_array(env, outMetricsArray, metrics);

    if (st != PRT_OK) return nullptr;
    return env->NewStringUTF(out_buf.data());
}

JNIEXPORT jstring JNICALL
Java_org_pocketrt_PocketNative_nativeRouteToolCall(
    JNIEnv* env,
    jclass,
    jlong engineHandle,
    jstring jQuery,
    jstring jToolsJson,
    jdoubleArray outMetricsArray
) {
    auto* engine = reinterpret_cast<prt_engine_t*>(engineHandle);
    if (!engine || !jQuery || !jToolsJson) return nullptr;

    prt_session_t* session = nullptr;
    if (prt_session_create(engine, &session) != PRT_OK || !session) return nullptr;

    const char* query_cstr = env->GetStringUTFChars(jQuery, nullptr);
    const char* tools_cstr = env->GetStringUTFChars(jToolsJson, nullptr);

    std::vector<char> out_buf(16384, '\0');
    size_t out_len = 0;
    prt_perf_metrics_t metrics {};

    prt_status_t st = prt_route_tool_call(
        session, query_cstr, nullptr, tools_cstr,
        out_buf.data(), out_buf.size(), &out_len, &metrics
    );

    env->ReleaseStringUTFChars(jToolsJson, tools_cstr);
    env->ReleaseStringUTFChars(jQuery, query_cstr);
    prt_session_destroy(session);
    write_metrics_array(env, outMetricsArray, metrics);

    if (st != PRT_OK) return nullptr;
    return env->NewStringUTF(out_buf.data());
}

} // extern "C"
