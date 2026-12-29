#include "memory_budget.hpp"

#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <thread>

#if defined(__APPLE__)
#  include <mach/mach.h>
#  include <sys/sysctl.h>
#elif defined(__linux__) || defined(__ANDROID__)
#  include <unistd.h>
#  include <cstdio>
#endif

namespace pocketrt {

namespace {
thread_local int g_decode_lock_depth = 0;
std::atomic<uint64_t> g_decode_violations{0};
} // namespace

void DecodeAllocationTracker::enter_decode_scope() noexcept { ++g_decode_lock_depth; }
void DecodeAllocationTracker::exit_decode_scope() noexcept {
    if (g_decode_lock_depth > 0) --g_decode_lock_depth;
}
bool DecodeAllocationTracker::is_in_decode_scope() noexcept { return g_decode_lock_depth > 0; }
void DecodeAllocationTracker::record_violation() noexcept {
    g_decode_violations.fetch_add(1, std::memory_order_relaxed);
}
uint64_t DecodeAllocationTracker::violation_count() noexcept {
    return g_decode_violations.load(std::memory_order_relaxed);
}
void DecodeAllocationTracker::reset_violations() noexcept {
    g_decode_violations.store(0, std::memory_order_relaxed);
}

uint64_t query_total_physical_ram_bytes() noexcept {
#if defined(__APPLE__)
    uint64_t mem = 0;
    size_t len = sizeof(mem);
    if (::sysctlbyname("hw.memsize", &mem, &len, nullptr, 0) == 0 && mem > 0) {
        return mem;
    }
#elif defined(__linux__) || defined(__ANDROID__)
    long pages = ::sysconf(_SC_PHYS_PAGES);
    long page_size = ::sysconf(_SC_PAGESIZE);
    if (pages > 0 && page_size > 0) {
        return static_cast<uint64_t>(pages) * static_cast<uint64_t>(page_size);
    }
#endif
    return 4ULL * 1024ULL * 1024ULL * 1024ULL;
}

uint64_t query_os_phys_footprint_bytes() noexcept {
#if defined(__APPLE__)
    task_vm_info_data_t vm_info {};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    kern_return_t kr = ::task_info(
        mach_task_self(),
        TASK_VM_INFO,
        reinterpret_cast<task_info_t>(&vm_info),
        &count
    );
    if (kr == KERN_SUCCESS) {
        return static_cast<uint64_t>(vm_info.phys_footprint);
    }
#elif defined(__linux__) || defined(__ANDROID__)
    // Prefer smaps_rollup Private_Dirty + SwapPss for accurate Android dirty RAM telemetry.
    if (FILE* sf = std::fopen("/proc/self/smaps_rollup", "r")) {
        char line[256];
        uint64_t private_dirty_kb = 0;
        uint64_t swap_pss_kb = 0;
        bool got_pd = false;
        while (std::fgets(line, sizeof(line), sf)) {
            unsigned long long val = 0;
            if (std::sscanf(line, "Private_Dirty: %llu kB", &val) == 1) {
                private_dirty_kb = static_cast<uint64_t>(val);
                got_pd = true;
            } else if (std::sscanf(line, "SwapPss: %llu kB", &val) == 1) {
                swap_pss_kb = static_cast<uint64_t>(val);
            }
        }
        std::fclose(sf);
        if (got_pd) {
            return (private_dirty_kb + swap_pss_kb) * 1024ULL;
        }
    }
    // Fallback: kernel `RssAnon` from /proc/self/status (anonymous dirty RAM, excluding clean mmap RssFile).
    if (FILE* sf = std::fopen("/proc/self/status", "r")) {
        char line[256];
        unsigned long rss_anon_kb = 0;
        bool found = false;
        while (std::fgets(line, sizeof(line), sf)) {
            if (std::strncmp(line, "RssAnon:", 8) == 0) {
                if (std::sscanf(line + 8, "%lu", &rss_anon_kb) == 1) found = true;
                break;
            }
        }
        std::fclose(sf);
        if (found) return static_cast<uint64_t>(rss_anon_kb) * 1024ULL;
    }
    FILE* fp = std::fopen("/proc/self/statm", "r");
    if (fp) {
        unsigned long size_pages = 0, resident_pages = 0, shared_pages = 0;
        int matched = std::fscanf(fp, "%lu %lu %lu", &size_pages, &resident_pages, &shared_pages);
        std::fclose(fp);
        if (matched >= 2) {
            const long page_size = ::sysconf(_SC_PAGESIZE);
            const unsigned long dirty_approx = resident_pages > shared_pages ? (resident_pages - shared_pages) : resident_pages;
            return static_cast<uint64_t>(dirty_approx) * static_cast<uint64_t>(page_size > 0 ? page_size : 4096);
        }
    }
#endif
    return 0;
}

uint32_t query_logical_cpu_cores() noexcept {
    unsigned int n = std::thread::hardware_concurrency();
    return n > 0 ? static_cast<uint32_t>(n) : 4u;
}

prt_memory_tier_t recommend_memory_tier(uint64_t physical_ram_bytes) noexcept {
    constexpr uint64_t GB = 1024ULL * 1024ULL * 1024ULL;
    if (physical_ram_bytes <= 4ULL * GB + 512ULL * 1024ULL * 1024ULL) {
        return PRT_MEM_TIER_4GB_STRICT;
    }
    if (physical_ram_bytes <= 6ULL * GB + 512ULL * 1024ULL * 1024ULL) {
        return PRT_MEM_TIER_6GB_BALANCED;
    }
    return PRT_MEM_TIER_8GB_PRO;
}

ResolvedMemoryPolicy resolve_memory_policy(
    prt_memory_tier_t requested_tier,
    uint64_t requested_max_dirty_bytes,
    uint32_t requested_ctx_tokens,
    uint32_t requested_max_slices
) noexcept {
    constexpr uint64_t MB = 1024ULL * 1024ULL;
    prt_memory_tier_t tier = requested_tier;
    if (tier == PRT_MEM_TIER_AUTO) {
        tier = recommend_memory_tier(query_total_physical_ram_bytes());
    }

    ResolvedMemoryPolicy p {};
    p.tier = tier;
    switch (tier) {
        case PRT_MEM_TIER_4GB_STRICT:
            p.max_dirty_ram_bytes = 350ULL * MB;
            p.default_context_tokens = 2048;
            p.max_image_slices = 4;
            break;
        case PRT_MEM_TIER_6GB_BALANCED:
            p.max_dirty_ram_bytes = 600ULL * MB;
            p.default_context_tokens = 4096;
            p.max_image_slices = 6;
            break;
        case PRT_MEM_TIER_8GB_PRO:
        default:
            p.max_dirty_ram_bytes = 1200ULL * MB;
            p.default_context_tokens = 8192;
            p.max_image_slices = 9;
            break;
    }

    if (requested_max_dirty_bytes > 0) p.max_dirty_ram_bytes = requested_max_dirty_bytes;
    if (requested_ctx_tokens > 0)      p.default_context_tokens = requested_ctx_tokens;
    if (requested_max_slices > 0)      p.max_image_slices = requested_max_slices;
    return p;
}

// ── StaticArena ─────────────────────────────────────────────────────────────

StaticArena::~StaticArena() {
    if (base_) {
        std::free(base_);
        base_ = nullptr;
    }
}

bool StaticArena::init(size_t capacity_bytes) {
    if (base_) {
        std::free(base_);
        base_ = nullptr;
    }
    const size_t aligned_cap = (capacity_bytes + 4095) & ~static_cast<size_t>(4095);
    void* ptr = nullptr;
    if (::posix_memalign(&ptr, 4096, aligned_cap) != 0 || !ptr) {
        return false;
    }
    base_ = static_cast<uint8_t*>(ptr);
    capacity_ = aligned_cap;
    offset_ = 0;
    peak_offset_ = 0;
    return true;
}

void* StaticArena::alloc_bytes(size_t byte_len, size_t alignment) noexcept {
    if (alignment < 16) alignment = 16;
    const size_t aligned_off = (offset_ + alignment - 1) & ~(alignment - 1);
    if (aligned_off + byte_len > capacity_) {
        if (DecodeAllocationTracker::is_in_decode_scope()) {
            DecodeAllocationTracker::record_violation();
        }
        return nullptr;
    }
    void* out = base_ + aligned_off;
    offset_ = aligned_off + byte_len;
    if (offset_ > peak_offset_) peak_offset_ = offset_;
    return out;
}

// ── QuantizedKVCache ────────────────────────────────────────────────────────

bool QuantizedKVCache::init(
    uint32_t num_layers,
    uint32_t max_seq_len,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    prt_kv_quant_t kv_quant
) {
    if (num_layers == 0 || max_seq_len == 0 || num_kv_heads == 0 || head_dim == 0 || (head_dim % QK8_0) != 0) {
        return false;
    }
    num_layers_ = num_layers;
    max_seq_len_ = max_seq_len;
    num_kv_heads_ = num_kv_heads;
    head_dim_ = head_dim;
    blocks_per_head_ = head_dim / QK8_0;
    cur_len_ = 0;
    pinned_len_ = 0;
    rope_pos_ = 0;
    pinned_rope_pos_ = 0;
    kv_quant_ = (kv_quant == PRT_KV_QUANT_Q4_0) ? PRT_KV_QUANT_Q4_0 : PRT_KV_QUANT_Q8_0;

    const size_t total_blocks = static_cast<size_t>(num_layers) * max_seq_len * num_kv_heads * blocks_per_head_;
    k_storage_.clear();
    v_storage_.clear();
    k_storage_q4_.clear();
    v_storage_q4_.clear();
    if (kv_quant_ == PRT_KV_QUANT_Q4_0) {
        k_storage_q4_.assign(total_blocks, BlockQ4_0{});
        v_storage_q4_.assign(total_blocks, BlockQ4_0{});
        total_bytes_ = total_blocks * sizeof(BlockQ4_0) * 2;
    } else {
        k_storage_.assign(total_blocks, BlockQ8_0{});
        v_storage_.assign(total_blocks, BlockQ8_0{});
        total_bytes_ = total_blocks * sizeof(BlockQ8_0) * 2;
    }
    return true;
}

void QuantizedKVCache::clear(bool keep_pinned_prefix) noexcept {
    if (keep_pinned_prefix) {
        cur_len_ = pinned_len_;
        rope_pos_ = pinned_rope_pos_;
    } else {
        pinned_len_ = 0;
        cur_len_ = 0;
        pinned_rope_pos_ = 0;
        rope_pos_ = 0;
    }
    if (!rec_state_.empty()) {
        // Recurrent state cannot be truncated like a KV cache: restore the pinned snapshot or zero it.
        if (cur_len_ > 0 && rec_snapshot_.size() == rec_state_.size()) {
            std::memcpy(rec_state_.data(), rec_snapshot_.data(), rec_state_.size() * sizeof(float));
        } else {
            std::memset(rec_state_.data(), 0, rec_state_.size() * sizeof(float));
        }
    }
}

bool QuantizedKVCache::init_recurrent(uint32_t num_rec_layers, uint32_t conv_len, uint32_t conv_channels, size_t ssm_elems) {
    num_rec_layers_ = num_rec_layers;
    conv_elems_ = static_cast<size_t>(conv_len) * conv_channels;
    rec_stride_ = conv_elems_ + ssm_elems;
    rec_state_.assign(static_cast<size_t>(num_rec_layers) * rec_stride_, 0.0f);
    rec_snapshot_.clear();
    return num_rec_layers == 0 || !rec_state_.empty();
}

bool QuantizedKVCache::write_kv_batch(
    uint32_t layer_idx,
    uint32_t start_pos,
    uint32_t batch_m,
    const float* k_fp32,
    const float* v_fp32
) noexcept {
    if (layer_idx >= num_layers_ || start_pos + batch_m > max_seq_len_) return false;
    const size_t kv_stride = static_cast<size_t>(num_kv_heads_) * head_dim_;

    for (uint32_t m = 0; m < batch_m; ++m) {
        const uint32_t pos = start_pos + m;
        const float* k_row = k_fp32 + m * kv_stride;
        const float* v_row = v_fp32 + m * kv_stride;
        for (uint32_t h = 0; h < num_kv_heads_; ++h) {
            const size_t blk_idx = ((static_cast<size_t>(layer_idx) * max_seq_len_ + pos) * num_kv_heads_ + h) * blocks_per_head_;
            if (kv_quant_ == PRT_KV_QUANT_Q4_0) {
                quantize_row_q4_0(k_row + h * head_dim_, k_storage_q4_.data() + blk_idx, head_dim_);
                quantize_row_q4_0(v_row + h * head_dim_, v_storage_q4_.data() + blk_idx, head_dim_);
            } else {
                quantize_row_q8_0(k_row + h * head_dim_, k_storage_.data() + blk_idx, head_dim_);
                quantize_row_q8_0(v_row + h * head_dim_, v_storage_.data() + blk_idx, head_dim_);
            }
        }
    }
    return true;
}

} // namespace pocketrt
