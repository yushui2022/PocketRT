#include "../../../../core/include/pocket_rt.h"
#include "../../../../core/internal/backend_iface.hpp"
#include "../../../../core/runtime/memory_budget.hpp"

#include <jni.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#if defined(__ANDROID__)
#  include <android/bitmap.h>
#  include <android/log.h>
#endif

namespace {

std::string json_escape_cstr(const char* s) {
    if (!s) return "";
    std::string out;
    for (const unsigned char* p = reinterpret_cast<const unsigned char*>(s); *p; ++p) {
        switch (*p) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (*p >= 0x20) out.push_back(static_cast<char>(*p));
                break;
        }
    }
    return out;
}

void write_metrics(JNIEnv* env, jdoubleArray outMetricsArray, const prt_perf_metrics_t& metrics) {
    if (!outMetricsArray) return;
    const jsize len = env->GetArrayLength(outMetricsArray);
    if (len < 8) return;
    jdouble mvals[14] = {
        metrics.vision_preprocess_ms,
        metrics.vision_encode_ms,
        metrics.prefill_ms,
        metrics.decode_ms,
        static_cast<jdouble>(metrics.generated_tokens_total),
        static_cast<jdouble>(metrics.jump_ahead_tokens_fast),
        metrics.effective_tokens_per_sec,
        metrics.effective_bandwidth_gbps,
        static_cast<jdouble>(metrics.model_forward_steps),
        static_cast<jdouble>(metrics.visual_patches_total),
        static_cast<jdouble>(metrics.visual_patches_cached),
        static_cast<jdouble>(metrics.speculative_tokens_drafted),
        static_cast<jdouble>(metrics.speculative_tokens_accepted),
        static_cast<jdouble>(metrics.prompt_tokens)
    };
    const jsize copy_len = (len >= 14) ? 14 : ((len >= 13) ? 13 : ((len >= 11) ? 11 : 8));
    env->SetDoubleArrayRegion(outMetricsArray, 0, copy_len, mvals);
}

} // namespace

extern "C" {

JNIEXPORT jstring JNICALL
Java_org_pocketrt_PocketNative_nativeVersion(JNIEnv* env, jclass) {
    return env->NewStringUTF(prt_version_string());
}

JNIEXPORT jstring JNICALL
Java_org_pocketrt_PocketNative_nativeProbeCapabilitiesJson(JNIEnv* env, jclass) {
    prt_capabilities_t caps {};
    prt_probe_capabilities(&caps);
    const std::string dev_esc = json_escape_cstr(caps.device_name);
    char buf[512];
    std::snprintf(
        buf, sizeof(buf),
        "{\"device\":\"%s\",\"ram_bytes\":%llu,\"cores\":%u,\"tier\":%u,"
        "\"neon\":%s,\"dotprod\":%s,\"i8mm\":%s,\"vulkan\":%s,\"qnn\":%s}",
        dev_esc.c_str(),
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

JNIEXPORT jlong JNICALL
Java_org_pocketrt_PocketNative_nativeCreateEngineEx(
    JNIEnv* env,
    jclass,
    jstring jModelPath,
    jstring jMmprojPath,
    jint backendType,
    jint memoryTier,
    jint maxContextTokens,
    jint kvQuant,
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
    cfg.kv_quant = static_cast<prt_kv_quant_t>(kvQuant >= 0 && kvQuant <= 5 ? kvQuant : 0);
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

JNIEXPORT void JNICALL
Java_org_pocketrt_PocketNative_nativeSetForeground(JNIEnv*, jclass, jlong engineHandle, jboolean isForeground) {
    auto* engine = reinterpret_cast<prt_engine_t*>(engineHandle);
    if (engine) prt_engine_notify_app_foreground(engine, isForeground == JNI_TRUE);
}

JNIEXPORT jlong JNICALL
Java_org_pocketrt_PocketNative_nativeCreateSession(JNIEnv*, jclass, jlong engineHandle) {
    auto* engine = reinterpret_cast<prt_engine_t*>(engineHandle);
    if (!engine) return 0;
    prt_session_t* session = nullptr;
    if (prt_session_create(engine, &session) != PRT_OK || !session) return 0;
    return reinterpret_cast<jlong>(session);
}

JNIEXPORT void JNICALL
Java_org_pocketrt_PocketNative_nativeResetSession(JNIEnv*, jclass, jlong sessionHandle, jboolean keepPinnedPrefix) {
    auto* session = reinterpret_cast<prt_session_t*>(sessionHandle);
    if (session) prt_session_reset(session, keepPinnedPrefix == JNI_TRUE);
}

JNIEXPORT void JNICALL
Java_org_pocketrt_PocketNative_nativeDestroySession(JNIEnv*, jclass, jlong sessionHandle) {
    auto* session = reinterpret_cast<prt_session_t*>(sessionHandle);
    if (session) prt_session_destroy(session);
}

JNIEXPORT void JNICALL
Java_org_pocketrt_PocketNative_nativeCancelSession(JNIEnv*, jclass, jlong sessionHandle) {
    auto* session = reinterpret_cast<prt_session_t*>(sessionHandle);
    if (session) prt_session_cancel(session);
}

JNIEXPORT void JNICALL
Java_org_pocketrt_PocketNative_nativeClearCancelSession(JNIEnv*, jclass, jlong sessionHandle) {
    auto* session = reinterpret_cast<prt_session_t*>(sessionHandle);
    if (session) prt_session_clear_cancel(session);
}

JNIEXPORT jint JNICALL
Java_org_pocketrt_PocketNative_nativeMaxContextTokens(JNIEnv*, jclass, jlong sessionHandle) {
    auto* session = reinterpret_cast<const prt_session_t*>(sessionHandle);
    return session ? static_cast<jint>(prt_session_max_context_tokens(session)) : 0;
}

JNIEXPORT jint JNICALL
Java_org_pocketrt_PocketNative_nativeCurrentContextTokens(JNIEnv*, jclass, jlong sessionHandle) {
    auto* session = reinterpret_cast<const prt_session_t*>(sessionHandle);
    return session ? static_cast<jint>(prt_session_current_context_tokens(session)) : 0;
}

JNIEXPORT jint JNICALL
Java_org_pocketrt_PocketNative_nativeSessionKvQuant(JNIEnv*, jclass, jlong sessionHandle) {
    auto* session = reinterpret_cast<const prt_session_t*>(sessionHandle);
    return session ? static_cast<jint>(prt_session_kv_quant(session)) : 0;
}

JNIEXPORT jint JNICALL
Java_org_pocketrt_PocketNative_nativeDetectedChatTemplate(JNIEnv*, jclass, jlong engineHandle) {
    auto* engine = reinterpret_cast<const prt_engine_t*>(engineHandle);
    return engine ? static_cast<jint>(prt_engine_chat_template(engine)) : 1;
}

JNIEXPORT jint JNICALL
Java_org_pocketrt_PocketNative_nativeEmbeddingDim(JNIEnv*, jclass, jlong engineHandle) {
    auto* engine = reinterpret_cast<const prt_engine_t*>(engineHandle);
    return engine ? static_cast<jint>(prt_engine_embedding_dim(engine)) : 0;
}

JNIEXPORT jfloatArray JNICALL
Java_org_pocketrt_PocketNative_nativeEmbedText(
    JNIEnv* env,
    jclass,
    jlong engineHandle,
    jlong sessionHandle,
    jstring jText,
    jint poolingCode,
    jboolean l2Normalize
) {
    auto* engine = reinterpret_cast<prt_engine_t*>(engineHandle);
    auto* session = reinterpret_cast<prt_session_t*>(sessionHandle);
    if (!engine || !session || !jText) return nullptr;

    const uint32_t dim = prt_engine_embedding_dim(engine);
    if (dim == 0) return nullptr;

    const char* text_cstr = env->GetStringUTFChars(jText, nullptr);
    if (!text_cstr) return nullptr;

    std::vector<float> vec(dim, 0.0f);
    uint32_t ptoks = 0;
    const auto pool = static_cast<prt_pooling_type_t>(poolingCode >= 0 && poolingCode <= 3 ? poolingCode : 0);
    prt_status_t st = prt_session_embed_text(
        session, text_cstr, pool, l2Normalize == JNI_TRUE, vec.data(), vec.size(), &ptoks
    );
    env->ReleaseStringUTFChars(jText, text_cstr);
    if (st != PRT_OK) return nullptr;

    jfloatArray out = env->NewFloatArray(static_cast<jsize>(dim));
    if (!out) return nullptr;
    env->SetFloatArrayRegion(out, 0, static_cast<jsize>(dim), vec.data());
    return out;
}

JNIEXPORT jstring JNICALL
Java_org_pocketrt_PocketNative_nativeFormatChatPrompt(
    JNIEnv* env,
    jclass,
    jlong engineHandle,
    jint templateCode,
    jobjectArray jRoles,
    jobjectArray jContents,
    jboolean addGenPrompt,
    jboolean enableThinking
) {
    if (!jRoles || !jContents) return nullptr;
    const jsize n = env->GetArrayLength(jRoles);
    if (n != env->GetArrayLength(jContents) || n < 0) return nullptr;

    std::vector<std::string> roles(static_cast<size_t>(n));
    std::vector<std::string> contents(static_cast<size_t>(n));
    std::vector<prt_chat_message_t> msgs(static_cast<size_t>(n));
    for (jsize i = 0; i < n; ++i) {
        auto jr = static_cast<jstring>(env->GetObjectArrayElement(jRoles, i));
        auto jc = static_cast<jstring>(env->GetObjectArrayElement(jContents, i));
        if (jr) {
            const char* rc = env->GetStringUTFChars(jr, nullptr);
            if (rc) { roles[static_cast<size_t>(i)] = rc; env->ReleaseStringUTFChars(jr, rc); }
            env->DeleteLocalRef(jr);
        }
        if (jc) {
            const char* cc = env->GetStringUTFChars(jc, nullptr);
            if (cc) { contents[static_cast<size_t>(i)] = cc; env->ReleaseStringUTFChars(jc, cc); }
            env->DeleteLocalRef(jc);
        }
        msgs[static_cast<size_t>(i)].role = roles[static_cast<size_t>(i)].c_str();
        msgs[static_cast<size_t>(i)].content = contents[static_cast<size_t>(i)].c_str();
    }

    auto* engine = reinterpret_cast<const prt_engine_t*>(engineHandle);
    const auto tmpl = static_cast<prt_chat_template_t>(templateCode >= 0 && templateCode <= 7 ? templateCode : 0);
    size_t needed = 0;
    prt_status_t st = prt_format_chat_prompt(
        engine, tmpl, msgs.empty() ? nullptr : msgs.data(), msgs.size(),
        addGenPrompt == JNI_TRUE, enableThinking == JNI_TRUE,
        nullptr, 0, &needed
    );
    if (st != PRT_OK) return nullptr;

    std::vector<char> buf(needed + 1, '\0');
    st = prt_format_chat_prompt(
        engine, tmpl, msgs.empty() ? nullptr : msgs.data(), msgs.size(),
        addGenPrompt == JNI_TRUE, enableThinking == JNI_TRUE,
        buf.data(), buf.size(), &needed
    );
    if (st != PRT_OK) return nullptr;
    return env->NewStringUTF(buf.data());
}

JNIEXPORT void JNICALL
Java_org_pocketrt_PocketNative_nativeTrimUnusedKv(JNIEnv*, jclass, jlong sessionHandle) {
    auto* session = reinterpret_cast<prt_session_t*>(sessionHandle);
    if (session) prt_session_trim_unused_kv(session);
}

JNIEXPORT jboolean JNICALL
Java_org_pocketrt_PocketNative_nativePinSystemPrefix(JNIEnv* env, jclass, jlong sessionHandle, jstring jSystemPrompt) {
    auto* session = reinterpret_cast<prt_session_t*>(sessionHandle);
    if (!session || !jSystemPrompt) return JNI_FALSE;
    const char* cstr = env->GetStringUTFChars(jSystemPrompt, nullptr);
    prt_status_t st = prt_session_pin_system_prefix(session, cstr);
    env->ReleaseStringUTFChars(jSystemPrompt, cstr);
    return (st == PRT_OK) ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jboolean JNICALL
Java_org_pocketrt_PocketNative_nativePinSpan(JNIEnv*, jclass, jlong sessionHandle, jint startToken, jint endToken) {
    auto* session = reinterpret_cast<prt_session_t*>(sessionHandle);
    if (!session || startToken < 0 || endToken <= startToken) return JNI_FALSE;
    prt_status_t st = prt_session_pin_span(
        session, static_cast<uint32_t>(startToken), static_cast<uint32_t>(endToken)
    );
    return (st == PRT_OK) ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT void JNICALL
Java_org_pocketrt_PocketNative_nativeClearPinnedSpans(JNIEnv*, jclass, jlong sessionHandle) {
    auto* session = reinterpret_cast<prt_session_t*>(sessionHandle);
    if (session) prt_session_clear_pinned_spans(session);
}

JNIEXPORT jint JNICALL
Java_org_pocketrt_PocketNative_nativePinnedSpanCount(JNIEnv*, jclass, jlong sessionHandle) {
    auto* session = reinterpret_cast<const prt_session_t*>(sessionHandle);
    return session ? static_cast<jint>(prt_session_pinned_span_count(session)) : 0;
}

JNIEXPORT jboolean JNICALL
Java_org_pocketrt_PocketNative_nativeSetQuestPageBudget(JNIEnv*, jclass, jlong sessionHandle, jint maxFarPages) {
    auto* session = reinterpret_cast<prt_session_t*>(sessionHandle);
    if (!session || maxFarPages < 0) return JNI_FALSE;
    return prt_session_set_quest_page_budget(session, static_cast<uint32_t>(maxFarPages)) == PRT_OK
        ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jboolean JNICALL
Java_org_pocketrt_PocketNative_nativeSaveKvSnapshot(JNIEnv* env, jclass, jlong sessionHandle, jstring jPath) {
    auto* session = reinterpret_cast<const prt_session_t*>(sessionHandle);
    if (!session || !jPath) return JNI_FALSE;
    const char* cstr = env->GetStringUTFChars(jPath, nullptr);
    prt_status_t st = prt_session_save_kv_snapshot(session, cstr);
    env->ReleaseStringUTFChars(jPath, cstr);
    return (st == PRT_OK) ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jboolean JNICALL
Java_org_pocketrt_PocketNative_nativeLoadKvSnapshot(JNIEnv* env, jclass, jlong sessionHandle, jstring jPath) {
    auto* session = reinterpret_cast<prt_session_t*>(sessionHandle);
    if (!session || !jPath) return JNI_FALSE;
    const char* cstr = env->GetStringUTFChars(jPath, nullptr);
    prt_status_t st = prt_session_load_kv_snapshot(session, cstr);
    env->ReleaseStringUTFChars(jPath, cstr);
    return (st == PRT_OK) ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jlongArray JNICALL
Java_org_pocketrt_PocketNative_nativeGetMemoryStats(JNIEnv* env, jclass, jlong engineHandle) {
    auto* engine = reinterpret_cast<prt_engine_t*>(engineHandle);
    prt_memory_stats_t stats {};
    if (engine) {
        prt_engine_get_memory_stats(engine, &stats);
    }
    jlong vals[7] = {
        static_cast<jlong>(stats.mmap_clean_weight_bytes),
        static_cast<jlong>(stats.os_phys_footprint_bytes),
        static_cast<jlong>(stats.budget_limit_bytes),
        static_cast<jlong>(stats.decode_heap_alloc_count),
        static_cast<jlong>(stats.arena_capacity_bytes),
        static_cast<jlong>(stats.arena_peak_used_bytes),
        static_cast<jlong>(stats.kv_cache_allocated_bytes)
    };
    jlongArray arr = env->NewLongArray(7);
    env->SetLongArrayRegion(arr, 0, 7, vals);
    return arr;
}

JNIEXPORT jstring JNICALL
Java_org_pocketrt_PocketNative_nativeGenerateBitmap(
    JNIEnv* env,
    jclass,
    jlong engineHandle,
    jlong sessionHandle,
    jobject jBitmap,
    jstring jPrompt,
    jint maxNewTokens,
    jfloat temperature,
    jboolean continueConversation,
    jdoubleArray outMetricsArray
) {
    auto* engine = reinterpret_cast<prt_engine_t*>(engineHandle);
    if (!engine || !jPrompt) return nullptr;

    prt_session_t* session = reinterpret_cast<prt_session_t*>(sessionHandle);
    bool own_session = false;
    if (!session) {
        if (prt_session_create(engine, &session) != PRT_OK || !session) return nullptr;
        own_session = true;
    }

    const char* prompt_cstr = env->GetStringUTFChars(jPrompt, nullptr);

    prt_image_view_t img_view {};
    bool bitmap_locked = false;
#if defined(__ANDROID__)
    if (jBitmap) {
        AndroidBitmapInfo info {};
        void* pixels = nullptr;
        if (AndroidBitmap_getInfo(env, jBitmap, &info) != ANDROID_BITMAP_RESULT_SUCCESS ||
            info.format != ANDROID_BITMAP_FORMAT_RGBA_8888 ||
            AndroidBitmap_lockPixels(env, jBitmap, &pixels) != ANDROID_BITMAP_RESULT_SUCCESS || !pixels) {
            env->ReleaseStringUTFChars(jPrompt, prompt_cstr);
            if (own_session) prt_session_destroy(session);
            return nullptr;
        }
        bitmap_locked = true;
        img_view.format = PRT_PIXEL_RGBA8888;
        img_view.width = info.width;
        img_view.height = info.height;
        img_view.stride_bytes = info.stride;
        img_view.plane0_data = static_cast<const uint8_t*>(pixels);
    }
#else
    (void)jBitmap;
#endif

    prt_generation_options_t opts = prt_default_generation_options();
    opts.max_new_tokens = static_cast<uint32_t>(maxNewTokens > 0 ? maxNewTokens : 128);
    opts.temperature = temperature;
    opts.continue_conversation = (continueConversation == JNI_TRUE);

    std::vector<char> out_buf(std::max<size_t>(65536, static_cast<size_t>(opts.max_new_tokens) * 16u), '\0');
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
    if (own_session) prt_session_destroy(session);
    write_metrics(env, outMetricsArray, metrics);

    if (st != PRT_OK) return nullptr;
    return env->NewStringUTF(out_buf.data());
}

struct JniStreamCallbackCtx {
    JNIEnv* env = nullptr;
    jobject cb = nullptr;
    jmethodID mid = nullptr;
};

static bool jni_stream_token_cb(const char* token_utf8, uint32_t /*token_id*/, bool /*is_jump_ahead*/, void* user_data) {
    auto* ctx = static_cast<JniStreamCallbackCtx*>(user_data);
    if (!ctx || !ctx->env || !ctx->cb || !ctx->mid || !token_utf8) return true;
    jstring jPiece = ctx->env->NewStringUTF(token_utf8);
    if (!jPiece) {
        ctx->env->ExceptionClear();
        return true;
    }
    jboolean cont = ctx->env->CallBooleanMethod(ctx->cb, ctx->mid, jPiece);
    ctx->env->DeleteLocalRef(jPiece);
    if (ctx->env->ExceptionCheck()) {
        ctx->env->ExceptionClear();
        return false;
    }
    return cont == JNI_TRUE;
}

JNIEXPORT jstring JNICALL
Java_org_pocketrt_PocketNative_nativeGenerateStreamBitmap(
    JNIEnv* env,
    jclass,
    jlong engineHandle,
    jlong sessionHandle,
    jobject jBitmap,
    jstring jPrompt,
    jint maxNewTokens,
    jfloat temperature,
    jboolean continueConversation,
    jobject jCallback,
    jdoubleArray outMetricsArray
) {
    auto* engine = reinterpret_cast<prt_engine_t*>(engineHandle);
    if (!engine || !jPrompt) return nullptr;

    prt_session_t* session = reinterpret_cast<prt_session_t*>(sessionHandle);
    bool own_session = false;
    if (!session) {
        if (prt_session_create(engine, &session) != PRT_OK || !session) return nullptr;
        own_session = true;
    }

    const char* prompt_cstr = env->GetStringUTFChars(jPrompt, nullptr);

    prt_image_view_t img_view {};
    bool bitmap_locked = false;
#if defined(__ANDROID__)
    if (jBitmap) {
        AndroidBitmapInfo info {};
        void* pixels = nullptr;
        if (AndroidBitmap_getInfo(env, jBitmap, &info) != ANDROID_BITMAP_RESULT_SUCCESS ||
            info.format != ANDROID_BITMAP_FORMAT_RGBA_8888 ||
            AndroidBitmap_lockPixels(env, jBitmap, &pixels) != ANDROID_BITMAP_RESULT_SUCCESS || !pixels) {
            env->ReleaseStringUTFChars(jPrompt, prompt_cstr);
            if (own_session) prt_session_destroy(session);
            return nullptr;
        }
        bitmap_locked = true;
        img_view.format = PRT_PIXEL_RGBA8888;
        img_view.width = info.width;
        img_view.height = info.height;
        img_view.stride_bytes = info.stride;
        img_view.plane0_data = static_cast<const uint8_t*>(pixels);
    }
#else
    (void)jBitmap;
#endif

    prt_generation_options_t opts = prt_default_generation_options();
    opts.max_new_tokens = static_cast<uint32_t>(maxNewTokens > 0 ? maxNewTokens : 256);
    opts.temperature = temperature;
    opts.continue_conversation = (continueConversation == JNI_TRUE);

    JniStreamCallbackCtx cb_ctx {};
    prt_token_callback_fn cb_fn = nullptr;
    if (jCallback) {
        jclass cbCls = env->GetObjectClass(jCallback);
        jmethodID mid = cbCls ? env->GetMethodID(cbCls, "onToken", "(Ljava/lang/String;)Z") : nullptr;
        if (cbCls) env->DeleteLocalRef(cbCls);
        if (mid) {
            cb_ctx.env = env;
            cb_ctx.cb = jCallback;
            cb_ctx.mid = mid;
            cb_fn = jni_stream_token_cb;
        }
    }

    std::vector<char> out_buf(std::max<size_t>(65536, static_cast<size_t>(opts.max_new_tokens) * 16u), '\0');
    size_t out_len = 0;
    prt_perf_metrics_t metrics {};

    prt_status_t st = prt_session_generate(
        session,
        prompt_cstr,
        bitmap_locked ? &img_view : nullptr,
        &opts,
        cb_fn,
        cb_fn ? &cb_ctx : nullptr,
        out_buf.data(),
        out_buf.size(),
        &out_len,
        &metrics
    );

#if defined(__ANDROID__)
    if (bitmap_locked) AndroidBitmap_unlockPixels(env, jBitmap);
#endif
    env->ReleaseStringUTFChars(jPrompt, prompt_cstr);
    if (own_session) prt_session_destroy(session);
    write_metrics(env, outMetricsArray, metrics);

    if (st != PRT_OK && st != PRT_ERR_CANCELLED) return nullptr;
    return env->NewStringUTF(out_buf.data());
}

JNIEXPORT jstring JNICALL
Java_org_pocketrt_PocketNative_nativeGenerateBitmapsEx(
    JNIEnv* env,
    jclass,
    jlong engineHandle,
    jlong sessionHandle,
    jobjectArray jBitmaps,
    jstring jPrompt,
    jint maxNewTokens,
    jfloat temperature,
    jint topK,
    jfloat topP,
    jfloat minP,
    jfloat repeatPenalty,
    jint penaltyLastN,
    jboolean continueConversation,
    jobject jCallback,
    jdoubleArray outMetricsArray
) {
    auto* engine = reinterpret_cast<prt_engine_t*>(engineHandle);
    if (!engine || !jPrompt) return nullptr;

    prt_session_t* session = reinterpret_cast<prt_session_t*>(sessionHandle);
    bool own_session = false;
    if (!session) {
        if (prt_session_create(engine, &session) != PRT_OK || !session) return nullptr;
        own_session = true;
    }

    const char* prompt_cstr = env->GetStringUTFChars(jPrompt, nullptr);
    const jsize n_bmps = jBitmaps ? env->GetArrayLength(jBitmaps) : 0;
    std::vector<prt_image_view_t> img_views;
#if defined(__ANDROID__)
    std::vector<jobject> locked_refs;
    bool bmp_lock_failed = false;
    for (jsize i = 0; i < n_bmps; ++i) {
        jobject bmp = env->GetObjectArrayElement(jBitmaps, i);
        if (!bmp) continue;
        AndroidBitmapInfo info {};
        void* pixels = nullptr;
        if (AndroidBitmap_getInfo(env, bmp, &info) == ANDROID_BITMAP_RESULT_SUCCESS &&
            info.format == ANDROID_BITMAP_FORMAT_RGBA_8888 &&
            AndroidBitmap_lockPixels(env, bmp, &pixels) == ANDROID_BITMAP_RESULT_SUCCESS && pixels) {
            prt_image_view_t v {};
            v.format = PRT_PIXEL_RGBA8888;
            v.width = info.width;
            v.height = info.height;
            v.stride_bytes = info.stride;
            v.plane0_data = static_cast<const uint8_t*>(pixels);
            img_views.push_back(v);
            locked_refs.push_back(bmp);
        } else {
            env->DeleteLocalRef(bmp);
            bmp_lock_failed = true;
            break;
        }
    }
    if (bmp_lock_failed) {
        for (jobject lb : locked_refs) {
            AndroidBitmap_unlockPixels(env, lb);
            env->DeleteLocalRef(lb);
        }
        env->ReleaseStringUTFChars(jPrompt, prompt_cstr);
        if (own_session) prt_session_destroy(session);
        return nullptr;
    }
#else
    (void)n_bmps;
#endif

    prt_generation_options_t opts = prt_default_generation_options();
    opts.max_new_tokens = static_cast<uint32_t>(maxNewTokens > 0 ? maxNewTokens : 256);
    opts.temperature = temperature;
    opts.top_k = static_cast<uint32_t>(topK >= 0 ? topK : 40);
    opts.top_p = topP;
    opts.min_p = minP;
    opts.repeat_penalty = repeatPenalty;
    opts.penalty_last_n = static_cast<uint32_t>(penaltyLastN >= 0 ? penaltyLastN : 64);
    opts.continue_conversation = (continueConversation == JNI_TRUE);

    JniStreamCallbackCtx cb_ctx {};
    prt_token_callback_fn cb_fn = nullptr;
    if (jCallback) {
        jclass cbCls = env->GetObjectClass(jCallback);
        jmethodID mid = cbCls ? env->GetMethodID(cbCls, "onToken", "(Ljava/lang/String;)Z") : nullptr;
        if (cbCls) env->DeleteLocalRef(cbCls);
        if (mid) {
            cb_ctx.env = env;
            cb_ctx.cb = jCallback;
            cb_ctx.mid = mid;
            cb_fn = jni_stream_token_cb;
        }
    }

    std::vector<char> out_buf(std::max<size_t>(65536, static_cast<size_t>(opts.max_new_tokens) * 16u), '\0');
    size_t out_len = 0;
    prt_perf_metrics_t metrics {};

    prt_status_t st = prt_session_generate_images(
        session,
        prompt_cstr,
        img_views.empty() ? nullptr : img_views.data(),
        img_views.size(),
        &opts,
        cb_fn,
        cb_fn ? &cb_ctx : nullptr,
        out_buf.data(),
        out_buf.size(),
        &out_len,
        &metrics
    );

#if defined(__ANDROID__)
    for (jobject bmp : locked_refs) {
        AndroidBitmap_unlockPixels(env, bmp);
        env->DeleteLocalRef(bmp);
    }
#endif
    env->ReleaseStringUTFChars(jPrompt, prompt_cstr);
    if (own_session) prt_session_destroy(session);
    write_metrics(env, outMetricsArray, metrics);

    if (st != PRT_OK && st != PRT_ERR_CANCELLED) return nullptr;
    return env->NewStringUTF(out_buf.data());
}

JNIEXPORT jstring JNICALL
Java_org_pocketrt_PocketNative_nativeGenerateBitmaps(
    JNIEnv* env,
    jclass cls,
    jlong engineHandle,
    jlong sessionHandle,
    jobjectArray jBitmaps,
    jstring jPrompt,
    jint maxNewTokens,
    jfloat temperature,
    jboolean continueConversation,
    jobject jCallback,
    jdoubleArray outMetricsArray
) {
    return Java_org_pocketrt_PocketNative_nativeGenerateBitmapsEx(
        env, cls, engineHandle, sessionHandle, jBitmaps, jPrompt,
        maxNewTokens, temperature, 40, 0.95f, 0.05f, 1.0f, 64,
        continueConversation, jCallback, outMetricsArray
    );
}

JNIEXPORT jstring JNICALL
Java_org_pocketrt_PocketNative_nativeExtractJsonBitmap(
    JNIEnv* env,
    jclass,
    jlong engineHandle,
    jlong sessionHandle,
    jobject jBitmap,
    jstring jInstruction,
    jstring jSchema,
    jdoubleArray outMetricsArray
) {
    auto* engine = reinterpret_cast<prt_engine_t*>(engineHandle);
    if (!engine || !jSchema) return nullptr;

    prt_session_t* session = reinterpret_cast<prt_session_t*>(sessionHandle);
    bool own_session = false;
    if (!session) {
        if (prt_session_create(engine, &session) != PRT_OK || !session) return nullptr;
        own_session = true;
    }

    const char* inst_cstr = jInstruction ? env->GetStringUTFChars(jInstruction, nullptr) : nullptr;
    const char* schema_cstr = env->GetStringUTFChars(jSchema, nullptr);

    prt_image_view_t img_view {};
    bool bitmap_locked = false;
#if defined(__ANDROID__)
    if (jBitmap) {
        AndroidBitmapInfo info {};
        void* pixels = nullptr;
        if (AndroidBitmap_getInfo(env, jBitmap, &info) != ANDROID_BITMAP_RESULT_SUCCESS ||
            info.format != ANDROID_BITMAP_FORMAT_RGBA_8888 ||
            AndroidBitmap_lockPixels(env, jBitmap, &pixels) != ANDROID_BITMAP_RESULT_SUCCESS || !pixels) {
            env->ReleaseStringUTFChars(jSchema, schema_cstr);
            if (inst_cstr) env->ReleaseStringUTFChars(jInstruction, inst_cstr);
            if (own_session) prt_session_destroy(session);
            return nullptr;
        }
        bitmap_locked = true;
        img_view.format = PRT_PIXEL_RGBA8888;
        img_view.width = info.width;
        img_view.height = info.height;
        img_view.stride_bytes = info.stride;
        img_view.plane0_data = static_cast<const uint8_t*>(pixels);
    }
#else
    (void)jBitmap;
#endif

    std::vector<char> out_buf(65536, '\0');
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
    if (own_session) prt_session_destroy(session);

    write_metrics(env, outMetricsArray, metrics);
    if (st != PRT_OK) return nullptr;
    return env->NewStringUTF(out_buf.data());
}

JNIEXPORT jstring JNICALL
Java_org_pocketrt_PocketNative_nativeExtractJsonNv12(
    JNIEnv* env,
    jclass,
    jlong engineHandle,
    jlong sessionHandle,
    jobject yDirectBuf,
    jint yStride,
    jobject uvDirectBuf,
    jint uvStride,
    jint width,
    jint height,
    jstring jInstruction,
    jstring jSchema,
    jdoubleArray outMetricsArray
) {
    auto* engine = reinterpret_cast<prt_engine_t*>(engineHandle);
    if (!engine || !jSchema || !yDirectBuf || !uvDirectBuf || width <= 0 || height <= 0) return nullptr;

    const auto* y_ptr = static_cast<const uint8_t*>(env->GetDirectBufferAddress(yDirectBuf));
    const auto* uv_ptr = static_cast<const uint8_t*>(env->GetDirectBufferAddress(uvDirectBuf));
    if (!y_ptr || !uv_ptr) return nullptr;

    const jlong y_cap = env->GetDirectBufferCapacity(yDirectBuf);
    const jlong uv_cap = env->GetDirectBufferCapacity(uvDirectBuf);
    const uint32_t ys = yStride > 0 ? static_cast<uint32_t>(yStride) : static_cast<uint32_t>(width);
    const uint32_t uvs = uvStride > 0 ? static_cast<uint32_t>(uvStride) : static_cast<uint32_t>(width);
    const uint32_t w = static_cast<uint32_t>(width);
    const uint32_t h = static_cast<uint32_t>(height);
    if (y_cap < static_cast<jlong>(ys) * h || uv_cap < static_cast<jlong>(uvs) * ((h + 1u) / 2u)) {
        return nullptr;
    }

    prt_session_t* session = reinterpret_cast<prt_session_t*>(sessionHandle);
    bool own_session = false;
    if (!session) {
        if (prt_session_create(engine, &session) != PRT_OK || !session) return nullptr;
        own_session = true;
    }

    const char* inst_cstr = jInstruction ? env->GetStringUTFChars(jInstruction, nullptr) : nullptr;
    const char* schema_cstr = env->GetStringUTFChars(jSchema, nullptr);

    prt_image_view_t img_view {};
    img_view.format = PRT_PIXEL_NV12;
    img_view.width = w;
    img_view.height = h;
    img_view.stride_bytes = ys;
    img_view.plane0_data = y_ptr;
    img_view.plane1_data = uv_ptr;
    img_view.plane1_stride_bytes = uvs;

    std::vector<char> out_buf(65536, '\0');
    size_t out_len = 0;
    prt_perf_metrics_t metrics {};

    prt_status_t st = prt_extract_json(
        session, &img_view,
        inst_cstr ? inst_cstr : "Extract structured JSON.",
        schema_cstr, out_buf.data(), out_buf.size(), &out_len, &metrics
    );

    env->ReleaseStringUTFChars(jSchema, schema_cstr);
    if (inst_cstr) env->ReleaseStringUTFChars(jInstruction, inst_cstr);
    if (own_session) prt_session_destroy(session);

    write_metrics(env, outMetricsArray, metrics);
    if (st != PRT_OK) return nullptr;
    return env->NewStringUTF(out_buf.data());
}

JNIEXPORT jint JNICALL
Java_org_pocketrt_PocketNative_nativeActiveBackend(JNIEnv*, jclass, jlong engineHandle) {
    auto* engine = reinterpret_cast<const prt_engine_t*>(engineHandle);
    return engine ? static_cast<jint>(prt_engine_active_backend(engine)) : 0;
}

JNIEXPORT jstring JNICALL
Java_org_pocketrt_PocketNative_nativeRunHardwareBenchJson(JNIEnv* env, jclass) {
    using Clock = std::chrono::steady_clock;
    constexpr uint32_t out_dim = 4096, in_dim = 2048;
    const size_t nb = static_cast<size_t>(out_dim) * (in_dim / 32u);
    std::vector<pocketrt::BlockQ4_0> w_q4(nb);
    for (size_t i = 0; i < nb; ++i) {
        w_q4[i].d = pocketrt::fp32_to_fp16(0.02f);
        std::memset(w_q4[i].qs, 0x5A, 16);
    }
    std::vector<float> x(in_dim, 0.25f), y(out_dim, 0.0f);
    pocketrt::StaticArena arena;
    arena.init(1024ULL * 1024ULL);
    const double weight_gb = (static_cast<double>(nb) * sizeof(pocketrt::BlockQ4_0)) / 1e9;

    auto neon = pocketrt::create_arm_neon_cpu_backend(0);
    neon->matvec(pocketrt::TensorType::Q4_0, w_q4.data(), x.data(), y.data(), out_dim, in_dim, arena);
    auto t0 = Clock::now();
    for (int i = 0; i < 16; ++i) {
        neon->matvec(pocketrt::TensorType::Q4_0, w_q4.data(), x.data(), y.data(), out_dim, in_dim, arena);
    }
    const double neon_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / 16.0;
    const double neon_gbps = (neon_ms > 0.0) ? (weight_gb / (neon_ms * 1e-3)) : 0.0;

    double vk_hw_ms = 0.0, vk_gbps = 0.0, nv12_ms = 0.0;
    std::string gpu_name = "None";
    if (auto vk = pocketrt::create_vulkan_backend(nullptr)) {
        gpu_name = vk->name();
        vk->benchmark_pipelined_q4_0_gemv(w_q4.data(), x.data(), y.data(), out_dim, in_dim, 16, 4, arena, &vk_hw_ms);
        vk_gbps = (vk_hw_ms > 0.0) ? (weight_gb / (vk_hw_ms * 1e-3)) : 0.0;

        // 1080p NV12 -> 448x448 Fused GPU Preprocess + 1024 patch hashes
        std::vector<uint8_t> y_pl(1920 * 1080, 128), uv_pl(1920 * 540, 128);
        std::vector<float> chw(3 * 448 * 448);
        std::vector<uint64_t> hashes(1024);
        const float mean[3] = {0.5f, 0.5f, 0.5f}, istd[3] = {2.0f, 2.0f, 2.0f};
        prt_image_view_t nv12 {PRT_PIXEL_NV12, 1920, 1080, 1920, y_pl.data(), uv_pl.data(), 1920, nullptr};
        vk->preprocess_image_fused(nv12, 448, 448, 14, mean, istd, chw.data(), hashes.data());
        auto tp0 = Clock::now();
        for (int i = 0; i < 6; ++i) {
            vk->preprocess_image_fused(nv12, 448, 448, 14, mean, istd, chw.data(), hashes.data());
        }
        nv12_ms = std::chrono::duration<double, std::milli>(Clock::now() - tp0).count() / 6.0;
    }

    const double dirty_mb = static_cast<double>(pocketrt::query_os_phys_footprint_bytes()) / 1048576.0;
    const std::string gpu_esc = json_escape_cstr(gpu_name.c_str());
    char buf[512];
    std::snprintf(
        buf, sizeof(buf),
        "{\"gpu\":\"%s\",\"neon_ms\":%.3f,\"neon_gbps\":%.2f,\"vk_ms\":%.3f,\"vk_gbps\":%.2f,\"nv12_ms\":%.3f,\"dirty_mb\":%.1f}",
        gpu_esc.c_str(), neon_ms, neon_gbps, vk_hw_ms, vk_gbps, nv12_ms, dirty_mb
    );
    return env->NewStringUTF(buf);
}

JNIEXPORT jstring JNICALL
Java_org_pocketrt_PocketNative_nativeProfileModelJson(
    JNIEnv* env,
    jclass,
    jlong engineHandle,
    jlong sessionHandle,
    jstring jPrompt,
    jint maxNewTokens,
    jboolean enableSpeculative
) {
    auto* engine = reinterpret_cast<prt_engine_t*>(engineHandle);
    auto* session = reinterpret_cast<prt_session_t*>(sessionHandle);
    if (!engine || !session || !jPrompt) return nullptr;

    const char* prompt_cstr = env->GetStringUTFChars(jPrompt, nullptr);
    const uint32_t max_toks = static_cast<uint32_t>(std::clamp<int>(maxNewTokens, 8, 512));

    prt_generation_options_t opts = prt_default_generation_options();
    opts.max_new_tokens = max_toks;
    opts.temperature = 0.0f;
    opts.enable_speculative_decode = (enableSpeculative == JNI_TRUE);
    opts.continue_conversation = false;

    using Clock = std::chrono::steady_clock;
    struct ProfState {
        Clock::time_point t_start;
        Clock::time_point t_prev;
        double ttft_ms = 0.0;
        bool has_first = false;
        std::vector<double> itl_ms;
    } ps;
    ps.itl_ms.reserve(max_toks + 16u); // Pre-reserved before decode -> 0 heap allocs during decode!

    auto cb = [](const char*, uint32_t, bool, void* ud) -> bool {
        auto* s = static_cast<ProfState*>(ud);
        const auto now = Clock::now();
        if (!s->has_first) {
            s->has_first = true;
            s->ttft_ms = std::chrono::duration<double, std::milli>(now - s->t_start).count();
        } else if (s->itl_ms.size() < s->itl_ms.capacity()) {
            const double dt = std::chrono::duration<double, std::milli>(now - s->t_prev).count();
            s->itl_ms.push_back(std::max(0.05, dt));
        }
        s->t_prev = now;
        return true;
    };

    std::vector<char> out_buf(32768, '\0');
    size_t out_len = 0;
    prt_perf_metrics_t pm {};
    ps.t_start = Clock::now();
    ps.t_prev = ps.t_start;

    prt_status_t st = prt_session_generate(
        session, prompt_cstr, nullptr, &opts, cb, &ps,
        out_buf.data(), out_buf.size(), &out_len, &pm
    );
    env->ReleaseStringUTFChars(jPrompt, prompt_cstr);
    if (st != PRT_OK) return nullptr;

    prt_memory_stats_t ms {};
    prt_engine_get_memory_stats(engine, &ms);

    double p50 = 0.0, p95 = 0.0, p99 = 0.0;
    if (!ps.itl_ms.empty()) {
        std::vector<double> sorted = ps.itl_ms;
        std::sort(sorted.begin(), sorted.end());
        auto pct = [&](double q) -> double {
            const size_t idx = std::min(sorted.size() - 1, static_cast<size_t>(q * (sorted.size() - 1)));
            return sorted[idx];
        };
        p50 = pct(0.50);
        p95 = pct(0.95);
        p99 = pct(0.99);
    } else if (pm.generated_tokens_total > 0 && pm.decode_ms > 0.0) {
        p50 = p95 = p99 = pm.decode_ms / static_cast<double>(pm.generated_tokens_total);
    }
    if (ps.ttft_ms <= 0.0) ps.ttft_ms = pm.prefill_ms;

    std::string json;
    json.reserve(1024);
    char hdr[768];
    std::snprintf(
        hdr, sizeof(hdr),
        "{\"ttft_ms\":%.2f,\"prefill_ms\":%.2f,\"decode_ms\":%.2f,"
        "\"prompt_tok\":%u,\"gen_tok\":%u,\"steps\":%u,"
        "\"eff_tps\":%.2f,\"step_tps\":%.2f,\"bw_gbps\":%.2f,"
        "\"spec_drafted\":%u,\"spec_accepted\":%u,"
        "\"itl_p50_ms\":%.2f,\"itl_p95_ms\":%.2f,\"itl_p99_ms\":%.2f,"
        "\"kv_used\":%u,\"kv_max\":%u,\"kv_quant\":%d,"
        "\"kv_mb\":%.2f,\"arena_mb\":%.2f,\"dirty_mb\":%.2f,\"budget_mb\":%.2f,\"mmap_mb\":%.2f,"
        "\"allocs\":%llu,\"tps_series\":[",
        ps.ttft_ms, pm.prefill_ms, pm.decode_ms,
        pm.prompt_tokens, pm.generated_tokens_total, pm.model_forward_steps,
        pm.effective_tokens_per_sec, pm.single_step_tokens_per_sec, pm.effective_bandwidth_gbps,
        pm.speculative_tokens_drafted, pm.speculative_tokens_accepted,
        p50, p95, p99,
        prt_session_current_context_tokens(session), prt_session_max_context_tokens(session),
        static_cast<int>(prt_session_kv_quant(session)),
        ms.kv_cache_allocated_bytes / 1048576.0, ms.arena_peak_used_bytes / 1048576.0,
        ms.os_phys_footprint_bytes / 1048576.0, ms.budget_limit_bytes / 1048576.0,
        ms.mmap_clean_weight_bytes / 1048576.0,
        static_cast<unsigned long long>(ms.decode_heap_alloc_count)
    );
    json.append(hdr);
    const size_t n = ps.itl_ms.size();
    const size_t stride = std::max<size_t>(1, n / 64u);
    char num[32];
    bool first = true;
    for (size_t i = 0; i < n; i += stride) {
        if (!first) json.push_back(',');
        first = false;
        const double inst_tps = std::min(5000.0, 1000.0 / std::max(0.1, ps.itl_ms[i]));
        std::snprintf(num, sizeof(num), "%.1f", inst_tps);
        json.append(num);
    }
    json.append("]}");
    return env->NewStringUTF(json.c_str());
}

JNIEXPORT jstring JNICALL
Java_org_pocketrt_PocketNative_nativeRouteToolCall(
    JNIEnv* env,
    jclass,
    jlong engineHandle,
    jlong sessionHandle,
    jstring jQuery,
    jstring jToolsJson,
    jdoubleArray outMetricsArray
) {
    auto* engine = reinterpret_cast<prt_engine_t*>(engineHandle);
    if (!engine || !jQuery || !jToolsJson) return nullptr;

    prt_session_t* session = reinterpret_cast<prt_session_t*>(sessionHandle);
    bool own_session = false;
    if (!session) {
        if (prt_session_create(engine, &session) != PRT_OK || !session) return nullptr;
        own_session = true;
    }

    const char* query_cstr = env->GetStringUTFChars(jQuery, nullptr);
    const char* tools_cstr = env->GetStringUTFChars(jToolsJson, nullptr);

    std::vector<char> out_buf(65536, '\0');
    size_t out_len = 0;
    prt_perf_metrics_t metrics {};

    prt_status_t st = prt_route_tool_call(
        session, query_cstr, nullptr, tools_cstr,
        out_buf.data(), out_buf.size(), &out_len, &metrics
    );

    env->ReleaseStringUTFChars(jToolsJson, tools_cstr);
    env->ReleaseStringUTFChars(jQuery, query_cstr);
    if (own_session) prt_session_destroy(session);

    write_metrics(env, outMetricsArray, metrics);
    if (st != PRT_OK) return nullptr;
    return env->NewStringUTF(out_buf.data());
}

JNIEXPORT jstring JNICALL
Java_org_pocketrt_PocketNative_nativeCompactContext(
    JNIEnv* env,
    jclass,
    jlong sessionHandle,
    jstring jInstruction,
    jint maxSummaryTokens,
    jdoubleArray outMetricsArray
) {
    auto* session = reinterpret_cast<prt_session_t*>(sessionHandle);
    if (!session) return nullptr;

    const char* inst_cstr = jInstruction ? env->GetStringUTFChars(jInstruction, nullptr) : nullptr;
    const uint32_t max_tok = maxSummaryTokens > 0 ? static_cast<uint32_t>(maxSummaryTokens) : 128u;
    std::vector<char> out_buf(std::max<size_t>(16384, static_cast<size_t>(max_tok) * 16), '\0');
    size_t out_len = 0;
    prt_perf_metrics_t metrics {};

    prt_status_t st = prt_session_compact_context(
        session, inst_cstr, max_tok, out_buf.data(), out_buf.size(), &out_len, &metrics
    );
    if (jInstruction && inst_cstr) {
        env->ReleaseStringUTFChars(jInstruction, inst_cstr);
    }

    write_metrics(env, outMetricsArray, metrics);
    if (st != PRT_OK) return nullptr;
    return env->NewStringUTF(out_buf.data());
}

} // extern "C"
