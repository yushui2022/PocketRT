#include "memory_budget.hpp"

#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <thread>

#if defined(__APPLE__)
#  include <mach/mach.h>
#  include <sys/sysctl.h>
#  include <sys/mman.h>
#  include <unistd.h>
#elif defined(__linux__) || defined(__ANDROID__)
#  include <sys/mman.h>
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
        default: {
            const uint64_t phys_ram = query_total_physical_ram_bytes();
            p.max_dirty_ram_bytes = std::max<uint64_t>(
                1200ULL * MB,
                std::min<uint64_t>(4096ULL * MB, phys_ram / 4ULL)
            );
            p.default_context_tokens = 8192;
            p.max_image_slices = 9;
            break;
        }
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

// ── QuantizedKVCache (Demand-Paged Anonymous mmap + OS Page Reclaim) ───────

QuantizedKVCache::~QuantizedKVCache() {
    release_mmap();
    release_rec_mmap();
    release_ple_mmap();
    release_qsa_mmap();
}

void QuantizedKVCache::release_qsa_mmap() noexcept {
    if (qsa_mmap_ && qsa_mmap_bytes_ > 0) {
#if defined(__APPLE__) || defined(__linux__) || defined(__ANDROID__)
        ::munmap(qsa_mmap_, qsa_mmap_bytes_);
#else
        std::free(qsa_mmap_);
#endif
    }
    qsa_mmap_ = nullptr;
    qsa_mmap_bytes_ = 0;
    qsa_num_layers_ = 0;
    qsa_raw_layer_stride_ = 0;
    qsa_pool_layer_stride_ = 0;
    qsa_pool_base_off_ = 0;
}

void QuantizedKVCache::release_ple_mmap() noexcept {
    if (ple_mmap_ && ple_mmap_bytes_ > 0) {
#if defined(__APPLE__) || defined(__linux__) || defined(__ANDROID__)
        ::munmap(ple_mmap_, ple_mmap_bytes_);
#else
        std::free(ple_mmap_);
#endif
    }
    ple_mmap_ = nullptr;
    ple_mmap_bytes_ = 0;
    ple_floats_ = 0;
}

void QuantizedKVCache::release_rec_mmap() noexcept {
    if (rec_mmap_ && rec_mmap_bytes_ > 0) {
#if defined(__APPLE__) || defined(__linux__) || defined(__ANDROID__)
        ::munmap(rec_mmap_, rec_mmap_bytes_);
#else
        std::free(rec_mmap_);
#endif
    }
    rec_mmap_ = nullptr;
    rec_mmap_bytes_ = 0;
    rec_floats_ = 0;
}

void QuantizedKVCache::release_mmap() noexcept {
    if (k_mmap_ && total_reserved_bytes_ > 0) {
#if defined(__APPLE__) || defined(__linux__) || defined(__ANDROID__)
        ::munmap(k_mmap_, total_reserved_bytes_);
#else
        std::free(k_mmap_);
#endif
    }
    k_mmap_ = nullptr;
    v_mmap_ = nullptr;
    half_mmap_bytes_ = 0;
    v_mmap_bytes_ = 0;
    total_reserved_bytes_ = 0;
}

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
    release_mmap();

    num_layers_ = num_layers;
    max_seq_len_ = max_seq_len;
    num_kv_heads_ = num_kv_heads;
    head_dim_ = head_dim;
    blocks_per_head_ = head_dim / QK8_0;
    cur_len_ = 0;
    high_water_len_ = 0;
    pinned_len_ = 0;
    rope_pos_ = 0;
    pinned_rope_pos_ = 0;
    total_evicted_tokens_ = 0;
    if (kv_quant == PRT_KV_QUANT_K8V3) {
        kv_quant_ = PRT_KV_QUANT_K8V3;
    } else if (kv_quant == PRT_KV_QUANT_TURBO3) {
        kv_quant_ = PRT_KV_QUANT_TURBO3;
    } else if (kv_quant == PRT_KV_QUANT_Q4_0) {
        kv_quant_ = PRT_KV_QUANT_Q4_0;
    } else {
        kv_quant_ = PRT_KV_QUANT_Q8_0;
    }

    long os_ps = 16384;
#if defined(__APPLE__) || defined(__linux__) || defined(__ANDROID__)
    os_ps = ::sysconf(_SC_PAGESIZE);
    if (os_ps <= 0) os_ps = 4096;
#endif
    page_size_ = std::max<size_t>(static_cast<size_t>(os_ps), 16384ULL);

    const size_t k_blk_size = (kv_quant_ == PRT_KV_QUANT_TURBO3) ? sizeof(BlockTurbo3)
                            : (kv_quant_ == PRT_KV_QUANT_Q4_0)   ? sizeof(BlockQ4_0)
                                                                 : sizeof(BlockQ8_0);
    const size_t v_blk_size = (kv_quant_ == PRT_KV_QUANT_TURBO3 || kv_quant_ == PRT_KV_QUANT_K8V3) ? sizeof(BlockTurbo3)
                            : (kv_quant_ == PRT_KV_QUANT_Q4_0)   ? sizeof(BlockQ4_0)
                                                                 : sizeof(BlockQ8_0);
    token_row_bytes_   = static_cast<size_t>(num_kv_heads_) * blocks_per_head_ * k_blk_size;
    v_token_row_bytes_ = static_cast<size_t>(num_kv_heads_) * blocks_per_head_ * v_blk_size;
    const size_t raw_k_layer = static_cast<size_t>(max_seq_len_) * token_row_bytes_;
    const size_t raw_v_layer = static_cast<size_t>(max_seq_len_) * v_token_row_bytes_;
    layer_stride_bytes_   = (raw_k_layer + page_size_ - 1) & ~(page_size_ - 1);
    v_layer_stride_bytes_ = (raw_v_layer + page_size_ - 1) & ~(page_size_ - 1);
    half_mmap_bytes_ = static_cast<size_t>(num_layers_) * layer_stride_bytes_;
    v_mmap_bytes_    = static_cast<size_t>(num_layers_) * v_layer_stride_bytes_;
    total_reserved_bytes_ = half_mmap_bytes_ + v_mmap_bytes_;

#if defined(__APPLE__) || defined(__linux__) || defined(__ANDROID__)
    void* ptr = ::mmap(nullptr, total_reserved_bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (ptr == MAP_FAILED || !ptr) {
        total_reserved_bytes_ = 0;
        half_mmap_bytes_ = 0;
        v_mmap_bytes_ = 0;
        return false;
    }
    k_mmap_ = static_cast<uint8_t*>(ptr);
    v_mmap_ = k_mmap_ + half_mmap_bytes_;
#else
    void* ptr = nullptr;
    if (::posix_memalign(&ptr, page_size_, total_reserved_bytes_) != 0 || !ptr) {
        total_reserved_bytes_ = 0;
        half_mmap_bytes_ = 0;
        v_mmap_bytes_ = 0;
        return false;
    }
    k_mmap_ = static_cast<uint8_t*>(ptr);
    v_mmap_ = k_mmap_ + half_mmap_bytes_;
#endif
    return true;
}

size_t QuantizedKVCache::committed_bytes() const noexcept {
    if (num_layers_ == 0 || high_water_len_ == 0) return recurrent_bytes();
    const size_t k_active = static_cast<size_t>(high_water_len_) * token_row_bytes_;
    const size_t v_active = static_cast<size_t>(high_water_len_) * v_token_row_bytes_;
    const size_t k_paged = std::min((k_active + page_size_ - 1) & ~(page_size_ - 1), layer_stride_bytes_);
    const size_t v_paged = std::min((v_active + page_size_ - 1) & ~(page_size_ - 1), v_layer_stride_bytes_);
    return static_cast<size_t>(num_layers_) * (k_paged + v_paged) + recurrent_bytes();
}

void QuantizedKVCache::trim_unused_pages() noexcept {
    if (!k_mmap_ || !v_mmap_ || num_layers_ == 0) return;
#if defined(__APPLE__) || defined(__linux__) || defined(__ANDROID__)
#if defined(__APPLE__) && defined(MADV_FREE_REUSABLE)
    const int advice = MADV_FREE_REUSABLE;
#else
    const int advice = MADV_DONTNEED;
#endif
    const size_t k_keep = (static_cast<size_t>(cur_len_) * token_row_bytes_ + page_size_ - 1) & ~(page_size_ - 1);
    if (k_keep < layer_stride_bytes_) {
        const size_t reclaim_len = layer_stride_bytes_ - k_keep;
        for (uint32_t l = 0; l < num_layers_; ++l) {
            ::madvise(k_mmap_ + static_cast<size_t>(l) * layer_stride_bytes_ + k_keep, reclaim_len, advice);
        }
    }
    const size_t v_keep = (static_cast<size_t>(cur_len_) * v_token_row_bytes_ + page_size_ - 1) & ~(page_size_ - 1);
    if (v_keep < v_layer_stride_bytes_) {
        const size_t reclaim_len = v_layer_stride_bytes_ - v_keep;
        for (uint32_t l = 0; l < num_layers_; ++l) {
            ::madvise(v_mmap_ + static_cast<size_t>(l) * v_layer_stride_bytes_ + v_keep, reclaim_len, advice);
        }
    }
    if (qsa_mmap_ && qsa_num_layers_ > 0 && qsa_idx_dim_ > 0 && qsa_kpool_ > 0) {
        const size_t raw_keep = (static_cast<size_t>(cur_len_) * qsa_idx_dim_ * sizeof(float) + page_size_ - 1) & ~(page_size_ - 1);
        const size_t pool_keep = (static_cast<size_t>(cur_len_ / qsa_kpool_) * qsa_idx_dim_ * sizeof(float) + page_size_ - 1) & ~(page_size_ - 1);
        for (uint32_t l = 0; l < qsa_num_layers_; ++l) {
            if (raw_keep < qsa_raw_layer_stride_) {
                ::madvise(qsa_mmap_ + static_cast<size_t>(l) * qsa_raw_layer_stride_ + raw_keep,
                          qsa_raw_layer_stride_ - raw_keep, advice);
            }
            if (pool_keep < qsa_pool_layer_stride_) {
                ::madvise(qsa_mmap_ + qsa_pool_base_off_ + static_cast<size_t>(l) * qsa_pool_layer_stride_ + pool_keep,
                          qsa_pool_layer_stride_ - pool_keep, advice);
            }
        }
    }
#endif
    high_water_len_ = cur_len_;
}

bool QuantizedKVCache::evict_middle(uint32_t keep_prefix, uint32_t drop_count) noexcept {
    if (!k_mmap_ || !v_mmap_ || drop_count == 0 || keep_prefix >= cur_len_) return false;
    if (keep_prefix + drop_count > cur_len_) {
        drop_count = cur_len_ - keep_prefix;
    }
    const uint32_t tail_tokens = cur_len_ - (keep_prefix + drop_count);
    const size_t k_dst_off = static_cast<size_t>(keep_prefix) * token_row_bytes_;
    const size_t k_src_off = static_cast<size_t>(keep_prefix + drop_count) * token_row_bytes_;
    const size_t k_move_bytes = static_cast<size_t>(tail_tokens) * token_row_bytes_;
    const size_t v_dst_off = static_cast<size_t>(keep_prefix) * v_token_row_bytes_;
    const size_t v_src_off = static_cast<size_t>(keep_prefix + drop_count) * v_token_row_bytes_;
    const size_t v_move_bytes = static_cast<size_t>(tail_tokens) * v_token_row_bytes_;

    if (tail_tokens > 0) {
        for (uint32_t l = 0; l < num_layers_; ++l) {
            uint8_t* kl = k_mmap_ + static_cast<size_t>(l) * layer_stride_bytes_;
            uint8_t* vl = v_mmap_ + static_cast<size_t>(l) * v_layer_stride_bytes_;
            std::memmove(kl + k_dst_off, kl + k_src_off, k_move_bytes);
            std::memmove(vl + v_dst_off, vl + v_src_off, v_move_bytes);
        }
    }
    cur_len_ -= drop_count;
    total_evicted_tokens_ += drop_count;
    // Keep rope_pos_ monotonically advancing so active-window relative positions remain exact!
    return true;
}

void QuantizedKVCache::clear(bool keep_pinned_prefix) noexcept {
    const uint32_t prev_hw = high_water_len_;
    if (keep_pinned_prefix) {
        cur_len_ = pinned_len_;
        rope_pos_ = pinned_rope_pos_;
        total_evicted_tokens_ = 0;
        mtp_kv_len_ = pinned_len_;
    } else {
        pinned_len_ = 0;
        cur_len_ = 0;
        pinned_rope_pos_ = 0;
        rope_pos_ = 0;
        total_evicted_tokens_ = 0;
        mtp_kv_len_ = 0;
    }
    if (rec_mmap_ && rec_floats_ > 0) {
        // Recurrent state cannot be truncated like a KV cache: restore the pinned snapshot or zero it.
        if (cur_len_ > 0 && rec_snapshot_.size() == rec_floats_) {
            std::memcpy(rec_mmap_, rec_snapshot_.data(), rec_floats_ * sizeof(float));
        } else {
            std::memset(rec_mmap_, 0, rec_floats_ * sizeof(float));
        }
    }
    if (ple_mmap_ && ple_floats_ > 0) {
        if (cur_len_ > 0 && ple_conv_snapshot_.size() == ple_floats_) {
            std::memcpy(ple_mmap_, ple_conv_snapshot_.data(), ple_floats_ * sizeof(float));
            for (int i = 0; i < 4; ++i) ple_prev_tokens_[i] = ple_prev_snapshot_[i];
        } else {
            std::memset(ple_mmap_, 0, ple_floats_ * sizeof(float));
            for (int i = 0; i < 4; ++i) ple_prev_tokens_[i] = -1;
        }
    }
    // Reclaim physical RAM pages back to iOS/Android OS when shrinking from a long sequence (>512 toks).
    if (!DecodeAllocationTracker::is_in_decode_scope() && prev_hw > cur_len_ + 512u) {
        trim_unused_pages();
    }
}

bool QuantizedKVCache::init_recurrent(uint32_t num_rec_layers, uint32_t conv_len, uint32_t conv_channels, size_t ssm_elems) {
    release_rec_mmap();
    num_rec_layers_ = num_rec_layers;
    conv_elems_ = static_cast<size_t>(conv_len) * conv_channels;
    rec_stride_ = conv_elems_ + ssm_elems;
    rec_floats_ = static_cast<size_t>(num_rec_layers) * rec_stride_;
    rec_snapshot_.clear();
    if (rec_floats_ == 0) return true;

    const size_t raw_bytes = rec_floats_ * sizeof(float);
    const size_t ps = std::max<size_t>(page_size_, 16384ULL);
    const size_t aligned_bytes = (raw_bytes + ps - 1) & ~(ps - 1);
#if defined(__APPLE__) || defined(__linux__) || defined(__ANDROID__)
    void* ptr = ::mmap(nullptr, aligned_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (ptr == MAP_FAILED || !ptr) {
        rec_floats_ = 0;
        return false;
    }
    rec_mmap_ = static_cast<float*>(ptr);
    rec_mmap_bytes_ = aligned_bytes;
#else
    void* ptr = nullptr;
    if (::posix_memalign(&ptr, ps, aligned_bytes) != 0 || !ptr) {
        rec_floats_ = 0;
        return false;
    }
    std::memset(ptr, 0, aligned_bytes);
    rec_mmap_ = static_cast<float*>(ptr);
    rec_mmap_bytes_ = aligned_bytes;
#endif
    return true;
}

bool QuantizedKVCache::init_ple(uint32_t ple_hist_len, uint32_t ple_hc_dim, uint32_t ple_ngram_size) {
    release_ple_mmap();
    ple_hist_len_ = ple_hist_len;
    ple_hc_dim_ = ple_hc_dim;
    ple_n_prev_ = (ple_ngram_size > 1u) ? std::min<uint32_t>(4u, ple_ngram_size - 1u) : 0u;
    for (int i = 0; i < 4; ++i) {
        ple_prev_tokens_[i] = -1;
        ple_prev_snapshot_[i] = -1;
    }
    ple_conv_snapshot_.clear();
    ple_floats_ = static_cast<size_t>(ple_hist_len_) * ple_hc_dim_;
    if (ple_floats_ == 0) return true;
    const size_t raw_bytes = ple_floats_ * sizeof(float);
    const size_t ps = std::max<size_t>(page_size_, 16384ULL);
    const size_t aligned_bytes = (raw_bytes + ps - 1) & ~(ps - 1);
#if defined(__APPLE__) || defined(__linux__) || defined(__ANDROID__)
    void* ptr = ::mmap(nullptr, aligned_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (ptr == MAP_FAILED || !ptr) { ple_floats_ = 0; return false; }
    ple_mmap_ = static_cast<float*>(ptr);
    ple_mmap_bytes_ = aligned_bytes;
#else
    void* ptr = nullptr;
    if (::posix_memalign(&ptr, ps, aligned_bytes) != 0 || !ptr) { ple_floats_ = 0; return false; }
    std::memset(ptr, 0, aligned_bytes);
    ple_mmap_ = static_cast<float*>(ptr);
    ple_mmap_bytes_ = aligned_bytes;
#endif
    return true;
}

bool QuantizedKVCache::init_qsa_indexer(uint32_t num_qsa_layers, uint32_t max_seq_len, uint32_t idx_dim, uint32_t kpool) {
    release_qsa_mmap();
    if (num_qsa_layers == 0 || max_seq_len == 0 || idx_dim == 0 || kpool <= 1u) return true;
    qsa_num_layers_ = num_qsa_layers;
    qsa_idx_dim_ = idx_dim;
    qsa_kpool_ = kpool;
    const size_t ps = std::max<size_t>(page_size_, 16384ULL);
    const size_t raw_layer = static_cast<size_t>(max_seq_len) * idx_dim * sizeof(float);
    const size_t max_pools = std::max<size_t>(1ULL, static_cast<size_t>(max_seq_len) / kpool);
    const size_t pool_layer = max_pools * idx_dim * sizeof(float);
    qsa_raw_layer_stride_  = (raw_layer  + ps - 1) & ~(ps - 1);
    qsa_pool_layer_stride_ = (pool_layer + ps - 1) & ~(ps - 1);
    qsa_pool_base_off_     = static_cast<size_t>(num_qsa_layers) * qsa_raw_layer_stride_;
    const size_t total     = qsa_pool_base_off_ + static_cast<size_t>(num_qsa_layers) * qsa_pool_layer_stride_;
#if defined(__APPLE__) || defined(__linux__) || defined(__ANDROID__)
    void* ptr = ::mmap(nullptr, total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (ptr == MAP_FAILED || !ptr) { release_qsa_mmap(); return false; }
    qsa_mmap_ = static_cast<uint8_t*>(ptr);
    qsa_mmap_bytes_ = total;
#else
    void* ptr = nullptr;
    if (::posix_memalign(&ptr, ps, total) != 0 || !ptr) { release_qsa_mmap(); return false; }
    std::memset(ptr, 0, total);
    qsa_mmap_ = static_cast<uint8_t*>(ptr);
    qsa_mmap_bytes_ = total;
#endif
    return true;
}

bool QuantizedKVCache::write_kv_batch(
    uint32_t layer_idx,
    uint32_t start_pos,
    uint32_t batch_m,
    const float* k_fp32,
    const float* v_fp32
) noexcept {
    if (!k_mmap_ || !v_mmap_ || layer_idx >= num_layers_ || start_pos + batch_m > max_seq_len_) return false;
    const size_t kv_stride = static_cast<size_t>(num_kv_heads_) * head_dim_;
    uint8_t* kl = k_mmap_ + static_cast<size_t>(layer_idx) * layer_stride_bytes_;
    uint8_t* vl = v_mmap_ + static_cast<size_t>(layer_idx) * v_layer_stride_bytes_;

    float rot_tmp[512];
    const bool k_turbo3 = (kv_quant_ == PRT_KV_QUANT_TURBO3);
    const bool v_turbo3 = (kv_quant_ == PRT_KV_QUANT_TURBO3 || kv_quant_ == PRT_KV_QUANT_K8V3);
    if (v_turbo3 && head_dim_ > 512u) return false;

    for (uint32_t m = 0; m < batch_m; ++m) {
        const uint32_t pos = start_pos + m;
        const float* k_row = k_fp32 + static_cast<size_t>(m) * kv_stride;
        const float* v_row = v_fp32 + static_cast<size_t>(m) * kv_stride;
        for (uint32_t h = 0; h < num_kv_heads_; ++h) {
            const size_t blk_off = (static_cast<size_t>(pos) * num_kv_heads_ + h) * blocks_per_head_;
            if (k_turbo3) {
                std::memcpy(rot_tmp, k_row + static_cast<size_t>(h) * head_dim_, head_dim_ * sizeof(float));
                turbo3_rht_forward_inplace(rot_tmp, head_dim_);
                quantize_row_turbo3(rot_tmp, reinterpret_cast<BlockTurbo3*>(kl) + blk_off, head_dim_);
            } else if (kv_quant_ == PRT_KV_QUANT_Q4_0) {
                quantize_row_q4_0(k_row + static_cast<size_t>(h) * head_dim_, reinterpret_cast<BlockQ4_0*>(kl) + blk_off, head_dim_);
            } else {
                quantize_row_q8_0(k_row + static_cast<size_t>(h) * head_dim_, reinterpret_cast<BlockQ8_0*>(kl) + blk_off, head_dim_);
            }

            if (v_turbo3) {
                std::memcpy(rot_tmp, v_row + static_cast<size_t>(h) * head_dim_, head_dim_ * sizeof(float));
                turbo3_rht_forward_inplace(rot_tmp, head_dim_);
                quantize_row_turbo3(rot_tmp, reinterpret_cast<BlockTurbo3*>(vl) + blk_off, head_dim_);
            } else if (kv_quant_ == PRT_KV_QUANT_Q4_0) {
                quantize_row_q4_0(v_row + static_cast<size_t>(h) * head_dim_, reinterpret_cast<BlockQ4_0*>(vl) + blk_off, head_dim_);
            } else {
                quantize_row_q8_0(v_row + static_cast<size_t>(h) * head_dim_, reinterpret_cast<BlockQ8_0*>(vl) + blk_off, head_dim_);
            }
        }
    }
    if (start_pos + batch_m > high_water_len_) {
        high_water_len_ = start_pos + batch_m;
    }
    return true;
}

} // namespace pocketrt
