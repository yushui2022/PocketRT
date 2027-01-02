#include "../../core/shaders/vulkan/generated_spirv.hpp"
#include <cstdlib>
#include <new>
#if defined(__linux__) && !defined(__ANDROID__)
#  include <csignal>
#  include <execinfo.h>
#  include <unistd.h>
#endif

// Real C++ global operator new counter for Suite 38D (disabled under ASan, which interposes operator new itself).
#if defined(__SANITIZE_ADDRESS__)
#  define PRT_ASAN_ACTIVE 1
#elif defined(__has_feature)
#  if __has_feature(address_sanitizer)
#    define PRT_ASAN_ACTIVE 1
#  endif
#endif
#if !defined(PRT_ASAN_ACTIVE)
namespace prt_heap_probe {
inline thread_local bool enabled = false;
inline thread_local uint64_t new_calls = 0;
} // namespace prt_heap_probe
void* operator new(std::size_t sz) {
    if (prt_heap_probe::enabled) ++prt_heap_probe::new_calls;
    if (void* p = std::malloc(sz ? sz : 1u)) return p;
    throw std::bad_alloc();
}
void* operator new[](std::size_t sz) {
    if (prt_heap_probe::enabled) ++prt_heap_probe::new_calls;
    if (void* p = std::malloc(sz ? sz : 1u)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
#  define PRT_HAS_REAL_HEAP_PROBE 1
#endif

#include "oracle_common.hpp"
#include "suites_01_09_core_and_vlm.hpp"
#include "suites_10_16_moe_turbo3_128k.hpp"
#include "suites_17_23_archs_rag_2zone.hpp"
#include "suites_24_27_lastkv_les_qsa.hpp"
#include "suites_28_32_repack_gpu_qnn.hpp"
#include "suite_37_kquant_vlm_vk_lastkv.hpp"
#include "suite_38_production_audit_hardening.hpp"
#include "suite_39_gemma4_and_bpe.hpp"
#include "suite_40_vulkan_quants_moe_qwen4.hpp"


#if defined(__linux__) && !defined(__ANDROID__)
static void prt_linux_crash_handler(int sig) {
    const char msg[] = "\n=== PocketRT Linux Oracle Fatal Signal Backtrace ===\n";
    (void)::write(STDERR_FILENO, msg, sizeof(msg) - 1);
    void* frames[48];
    const int n = ::backtrace(frames, 48);
    ::backtrace_symbols_fd(frames, n, STDERR_FILENO);
    std::_Exit(128 + sig);
}
#endif

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
#if defined(__linux__) && !defined(__ANDROID__)
    std::signal(SIGSEGV, prt_linux_crash_handler);
    std::signal(SIGABRT, prt_linux_crash_handler);
    std::signal(SIGBUS,  prt_linux_crash_handler);
#endif
    std::printf("=== PocketRT v%s Verification & Numerical Oracle Suite ===\n", prt_version_string());
    test_kernel_differential_oracle();
    test_fused_image_preprocess_oracle();
    test_end_to_end_backends_and_memory_budget();
    test_jump_ahead_json_and_tool_calling();
    test_pipelined_album_batch_and_patch_cache();
    test_production_hardening_q4kv_cancel_oversized_isolation();
    test_long_context_demand_paged_kv_and_sliding_sink();
    test_lossless_speculative_decoding();
    test_incremental_multiturn_conversation();
    test_sparse_moe_and_qwen4_oracle();
    test_corrupt_gguf_hardening();
    test_turbo3_hadamard_kv_cache();
    test_kvsnap_session_persistence();
    test_auto_lcp_prefix_cache_reuse();
    test_128k_context_and_yarn_rope();
    test_universal_chat_templates_and_multiturn_chat();
    test_universal_model_architectures_oracle();
    test_on_device_rag_embeddings_oracle();
    test_iq4_quants_and_multi_image_vlm_oracle();
    test_qnn_htp_bridge_and_hyperos_guard_oracle();
    test_rolling_context_compaction_oracle();
    test_anti_repetition_and_modern_samplers_oracle();
    test_two_zone_lse_pinned_spans_and_ring_rollback_oracle();
    test_native_lastkv_gguf_and_compact_kvsnap_oracle();
    test_lastkv_official_golden_parity_5cases_oracle();
    test_moe_grouped_prefill_and_async_les_oracle();
    test_mflashkv_compact_qsa_and_quest_oracle();
    test_moe_16kb_repack_and_les_lco_loader_oracle();
    test_metal_2zone_quest_and_gemm64x32_oracle();
    test_qnn_htp_llm_moe_v2_bridge_oracle();
    test_metal_lastkv_unified_graph_and_vulkan_128k_turbo3_oracle();
    test_qnn_htp_dynamic_plugin_rpcmem_and_graph_oracle();
    test_qnn_vtable_direct_neon_and_hybrid_qwen35_2zone_gpu_oracle();
    test_abi_v030_struct_size_negotiation_and_sdk_parity_oracle();
    test_vulkan_vit_shaders_and_qnn_pair_w8a16_oracle();
    test_metal_mma_vit_flashattn_and_4gb_vit_budget_oracle();
    test_qnn_kquants_wholetile_vlm_argmax_and_vk_lastkv_oracle();
    test_external_audit_security_and_json_contract_oracle();
    test_gemma4_unified_metal_and_bpe_oracle();
    test_vulkan_extra_quants_moe_and_qwen4_oracle();

    if (g_failures == 0) {
        std::printf("\nALL 40 POCKETRT OPERATOR & RUNTIME DIFFERENTIAL SUITES PASSED (0 failures).\n");
        return 0;
    }
    std::fprintf(stderr, "\nFAILED with %d error(s).\n", g_failures);
    return 1;
}
