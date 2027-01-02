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

inline uint16_t fp32_to_fp16_floor_enclose(float v) noexcept {
    uint16_t h = fp32_to_fp16(v);
    if (fp16_to_fp32(h) > v) {
        if ((h & 0x7FFFu) == 0u) h = 0x8001u;
        else if (h & 0x8000u)    ++h;
        else                     --h;
    }
    return h;
}

inline uint16_t fp32_to_fp16_ceil_enclose(float v) noexcept {
    uint16_t h = fp32_to_fp16(v);
    if (fp16_to_fp32(h) < v) {
        if ((h & 0x7FFFu) == 0u) h = 0x0001u;
        else if (h & 0x8000u)    --h;
        else                     ++h;
    }
    return h;
}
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
    release_hot_mmap();
    release_cons_mmap();
    release_quest_mmap();
}

void QuantizedKVCache::release_quest_mmap() noexcept {
    if (quest_mmap_ && quest_mmap_bytes_ > 0) {
#if defined(__APPLE__) || defined(__linux__) || defined(__ANDROID__)
        ::munmap(quest_mmap_, quest_mmap_bytes_);
#else
        std::free(quest_mmap_);
#endif
    }
    quest_mmap_ = nullptr;
    quest_mmap_bytes_ = 0;
    quest_layer_stride_ = 0;
    quest_max_pages_ = 0;
}

bool QuantizedKVCache::init_quest_mmap() noexcept {
    release_quest_mmap();
    if (num_layers_ == 0 || max_seq_len_ == 0 || num_kv_heads_ == 0 || head_dim_ == 0) return false;
    quest_max_pages_ = (max_seq_len_ + kQuestPageSize - 1u) / kQuestPageSize;
    const size_t ps = std::max<size_t>(page_size_, 16384ULL);
    const size_t raw_layer = static_cast<size_t>(quest_max_pages_) * num_kv_heads_ * 2ULL * head_dim_ * sizeof(uint16_t);
    quest_layer_stride_ = (raw_layer + ps - 1ULL) & ~(ps - 1ULL);
    quest_mmap_bytes_   = static_cast<size_t>(num_layers_) * quest_layer_stride_;
#if defined(__APPLE__) || defined(__linux__) || defined(__ANDROID__)
    void* ptr = ::mmap(nullptr, quest_mmap_bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (ptr == MAP_FAILED || !ptr) {
        release_quest_mmap();
        return false;
    }
    quest_mmap_ = static_cast<uint8_t*>(ptr);
#else
    void* ptr = nullptr;
    if (::posix_memalign(&ptr, ps, quest_mmap_bytes_) != 0 || !ptr) {
        release_quest_mmap();
        return false;
    }
    quest_mmap_ = static_cast<uint8_t*>(ptr);
#endif
    return true;
}

void QuantizedKVCache::update_quest_token_from_turbo3(
    uint32_t layer_idx,
    uint32_t pos,
    uint32_t kv_head,
    bool reset_slot
) noexcept {
    if (!quest_mmap_ || layer_idx >= num_layers_ || pos >= max_seq_len_ || kv_head >= num_kv_heads_ || head_dim_ > 512u) {
        return;
    }
    float dq[512];
    dequantize_row_turbo3(k_blocks_turbo3(layer_idx, pos, kv_head), dq, head_dim_);
    const uint32_t page_id = pos / kQuestPageSize;
    uint8_t* base = quest_mmap_ + static_cast<size_t>(layer_idx) * quest_layer_stride_;
    uint16_t* kmin = reinterpret_cast<uint16_t*>(base) + ((static_cast<size_t>(page_id) * num_kv_heads_ + kv_head) * 2ULL) * head_dim_;
    uint16_t* kmax = kmin + head_dim_;
    if (reset_slot) {
        for (uint32_t d = 0; d < head_dim_; ++d) {
            kmin[d] = fp32_to_fp16_floor_enclose(dq[d]);
            kmax[d] = fp32_to_fp16_ceil_enclose(dq[d]);
        }
    } else {
        for (uint32_t d = 0; d < head_dim_; ++d) {
            const float v = dq[d];
            if (v < fp16_to_fp32(kmin[d])) kmin[d] = fp32_to_fp16_floor_enclose(v);
            if (v > fp16_to_fp32(kmax[d])) kmax[d] = fp32_to_fp16_ceil_enclose(v);
        }
    }
}

void QuantizedKVCache::rebuild_quest_all_pages() noexcept {
    if (!quest_mmap_ || cur_len_ == 0) return;
    for (uint32_t l = 0; l < num_layers_; ++l) {
        for (uint32_t pos = 0; pos < cur_len_; ++pos) {
            const bool rst = ((pos % kQuestPageSize) == 0u);
            for (uint32_t h = 0; h < num_kv_heads_; ++h) {
                update_quest_token_from_turbo3(l, pos, h, rst);
            }
        }
    }
}

void QuantizedKVCache::prepare_hot_ring_gpu_write(uint32_t start_pos, uint32_t batch_m) noexcept {
    if (!hot_mmap_ || hot_ring_cap_ == 0 || batch_m == 0 || start_pos + batch_m > max_seq_len_) return;
    if (start_pos > hot_max_written_end_) {
        hot_valid_floor_ = start_pos;
    }
    for (uint32_t m = 0; m < batch_m; ++m) {
        const uint32_t pos = start_pos + m;
        if (pos_to_pin_slot_[pos] < 0 && is_pos_pinned(pos) && pinned_fp16_used_ < pinned_fp16_cap_) {
            pos_to_pin_slot_[pos] = static_cast<int16_t>(pinned_fp16_used_++);
        }
    }
    if (start_pos + batch_m > high_water_len_) {
        high_water_len_ = start_pos + batch_m;
    }
    if (start_pos + batch_m > hot_max_written_end_) {
        hot_max_written_end_ = start_pos + batch_m;
        if (hot_max_written_end_ > hot_ring_cap_) {
            const uint32_t min_valid = hot_max_written_end_ - hot_ring_cap_;
            if (min_valid > hot_valid_floor_) hot_valid_floor_ = min_valid;
        }
    }
}

void QuantizedKVCache::prepare_lastkv_consumer_gpu_write(uint32_t start_pos, uint32_t batch_m) noexcept {
    if (!cons_mmap_ || cons_num_layers_ == 0 || batch_m == 0 || start_pos + batch_m > max_seq_len_) return;
    if (start_pos > cons_max_written_end_) {
        cons_valid_floor_ = start_pos;
    }
    for (uint32_t m = 0; m < batch_m; ++m) {
        const uint32_t pos = start_pos + m;
        if (pos >= cons_sink_tokens_ && cons_pos_to_pin_[pos] < 0 && is_pos_pinned(pos) && cons_pin_used_ < cons_pin_cap_) {
            cons_pos_to_pin_[pos] = static_cast<int16_t>(cons_pin_used_++);
        }
    }
    if (start_pos + batch_m > high_water_len_) {
        high_water_len_ = start_pos + batch_m;
    }
    if (start_pos + batch_m > cons_max_written_end_) {
        cons_max_written_end_ = start_pos + batch_m;
        if (cons_max_written_end_ > cons_ring_cap_) {
            const uint32_t min_valid = cons_max_written_end_ - cons_ring_cap_;
            if (min_valid > cons_valid_floor_) cons_valid_floor_ = min_valid;
        }
    }
}

void QuantizedKVCache::release_cons_mmap() noexcept {
    if (cons_mmap_ && cons_mmap_bytes_ > 0) {
#if defined(__APPLE__) || defined(__linux__) || defined(__ANDROID__)
        ::munmap(cons_mmap_, cons_mmap_bytes_);
#else
        std::free(cons_mmap_);
#endif
    }
    cons_mmap_ = nullptr;
    cons_mmap_bytes_ = 0;
    lastkv_mode_ = false;
    cons_num_layers_ = 0;
    cons_chunk_size_ = 0;
    cons_sink_tokens_ = 0;
    cons_ring_cap_ = 0;
    cons_pin_cap_ = 0;
    cons_pin_used_ = 0;
    cons_valid_floor_ = 0;
    cons_max_written_end_ = 0;
    cons_ckpt_end_ = 0;
    cons_ckpt_len_ = 0;
    cons_k_sink_ = nullptr;
    cons_v_sink_ = nullptr;
    cons_k_ring_ = nullptr;
    cons_v_ring_ = nullptr;
    cons_k_ckpt_ = nullptr;
    cons_v_ckpt_ = nullptr;
    cons_k_pin_ = nullptr;
    cons_v_pin_ = nullptr;
    cons_pos_to_pin_ = nullptr;
}

void QuantizedKVCache::release_hot_mmap() noexcept {
    if (hot_mmap_ && hot_mmap_bytes_ > 0) {
#if defined(__APPLE__) || defined(__linux__) || defined(__ANDROID__)
        ::munmap(hot_mmap_, hot_mmap_bytes_);
#else
        std::free(hot_mmap_);
#endif
    }
    hot_mmap_ = nullptr;
    hot_mmap_bytes_ = 0;
    hot_payload_bytes_ = 0;
    hot_k_ring_ = nullptr;
    hot_v_ring_ = nullptr;
    hot_k_ckpt_ = nullptr;
    hot_v_ckpt_ = nullptr;
    pin_k_fp16_ = nullptr;
    pin_v_fp16_ = nullptr;
    pos_to_pin_slot_ = nullptr;
    hot_window_ = 0;
    hot_ring_cap_ = 0;
    pinned_fp16_cap_ = 0;
    pinned_fp16_used_ = 0;
    hot_valid_floor_ = 0;
    hot_max_written_end_ = 0;
    hot_ckpt_end_ = 0;
    hot_ckpt_len_ = 0;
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
    release_hot_mmap();
    release_cons_mmap();
    release_quest_mmap();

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
    num_pinned_spans_ = 0;
    if (kv_quant == PRT_KV_QUANT_TURBO3_2ZONE) {
        kv_quant_ = PRT_KV_QUANT_TURBO3_2ZONE;
    } else if (kv_quant == PRT_KV_QUANT_K8V3) {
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

    const bool k_is_t3 = (kv_quant_ == PRT_KV_QUANT_TURBO3 || kv_quant_ == PRT_KV_QUANT_TURBO3_2ZONE);
    const bool v_is_t3 = (k_is_t3 || kv_quant_ == PRT_KV_QUANT_K8V3);
    const size_t k_blk_size = k_is_t3 ? sizeof(BlockTurbo3)
                            : (kv_quant_ == PRT_KV_QUANT_Q4_0) ? sizeof(BlockQ4_0)
                                                               : sizeof(BlockQ8_0);
    const size_t v_blk_size = v_is_t3 ? sizeof(BlockTurbo3)
                            : (kv_quant_ == PRT_KV_QUANT_Q4_0) ? sizeof(BlockQ4_0)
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
    if (kv_quant_ == PRT_KV_QUANT_TURBO3_2ZONE) {
        // Size default FP16 hot-ring & pinned pool to stay compact (<= 24 MiB SLC-friendly budget).
        const size_t kv_row_f16_bytes = static_cast<size_t>(num_layers_) * num_kv_heads_ * head_dim_ * sizeof(uint16_t) * 2ULL;
        const size_t max_hot_slots = std::max<size_t>(64ULL, (24ULL * 1024ULL * 1024ULL) / std::max<size_t>(1ULL, kv_row_f16_bytes));
        // Total slots per layer = 3 * W (ring 2W + ckpt W) + pin_cap <= max_hot_slots
        uint32_t def_w = std::min<uint32_t>(256u, std::max<uint32_t>(16u, max_seq_len_ / 4u));
        def_w = std::min<uint32_t>(def_w, max_seq_len_);
        while (def_w > 16u && static_cast<size_t>(def_w) * 4ULL > max_hot_slots) {
            def_w /= 2u;
        }
        const size_t rem_slots = (max_hot_slots > static_cast<size_t>(def_w) * 3ULL)
            ? (max_hot_slots - static_cast<size_t>(def_w) * 3ULL)
            : 32ULL;
        const uint32_t def_pin = static_cast<uint32_t>(std::min<size_t>({static_cast<size_t>(max_seq_len_), 512ULL, std::max<size_t>(32ULL, rem_slots)}));
        if (!configure_hot_ring(def_w, def_pin) || !init_quest_mmap()) {
            release_quest_mmap();
            release_hot_mmap();
            release_mmap();
            return false;
        }
    }
    return true;
}

bool QuantizedKVCache::configure_hot_ring(uint32_t window_tokens, uint32_t pinned_fp16_cap) {
    release_hot_mmap();
    if (window_tokens == 0 || num_layers_ == 0 || max_seq_len_ == 0) return false;
    hot_window_ = std::min<uint32_t>(window_tokens, max_seq_len_);
    hot_ring_cap_ = 2u * hot_window_;
    pinned_fp16_cap_ = std::min<uint32_t>(pinned_fp16_cap, max_seq_len_);

    const size_t row_elems = static_cast<size_t>(num_kv_heads_) * head_dim_;
    const size_t ring_elems = static_cast<size_t>(num_layers_) * hot_ring_cap_ * row_elems;
    const size_t ckpt_elems = static_cast<size_t>(num_layers_) * hot_window_ * row_elems;
    const size_t pin_elems  = static_cast<size_t>(num_layers_) * pinned_fp16_cap_ * row_elems;
    const size_t total_u16  = 2ULL * (ring_elems + ckpt_elems + pin_elems);
    const size_t map_i16_bytes = static_cast<size_t>(max_seq_len_) * sizeof(int16_t);
    hot_payload_bytes_ = total_u16 * sizeof(uint16_t) + map_i16_bytes;
    const size_t ps = std::max<size_t>(page_size_, 16384ULL);
    hot_mmap_bytes_ = (hot_payload_bytes_ + ps - 1ULL) & ~(ps - 1ULL);

#if defined(__APPLE__) || defined(__linux__) || defined(__ANDROID__)
    void* ptr = ::mmap(nullptr, hot_mmap_bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (ptr == MAP_FAILED || !ptr) {
        release_hot_mmap();
        return false;
    }
    hot_mmap_ = static_cast<uint8_t*>(ptr);
#else
    void* ptr = nullptr;
    if (::posix_memalign(&ptr, ps, hot_mmap_bytes_) != 0 || !ptr) {
        release_hot_mmap();
        return false;
    }
    std::memset(ptr, 0, hot_mmap_bytes_);
    hot_mmap_ = static_cast<uint8_t*>(ptr);
#endif

    auto* u16_base = reinterpret_cast<uint16_t*>(hot_mmap_);
    size_t off = 0;
    hot_k_ring_ = u16_base + off; off += ring_elems;
    hot_v_ring_ = u16_base + off; off += ring_elems;
    hot_k_ckpt_ = u16_base + off; off += ckpt_elems;
    hot_v_ckpt_ = u16_base + off; off += ckpt_elems;
    pin_k_fp16_ = u16_base + off; off += pin_elems;
    pin_v_fp16_ = u16_base + off; off += pin_elems;
    pos_to_pin_slot_ = reinterpret_cast<int16_t*>(u16_base + off);
    std::fill_n(pos_to_pin_slot_, max_seq_len_, static_cast<int16_t>(-1));
    return true;
}

bool QuantizedKVCache::init_lastkv_consumers(
    uint32_t num_consumers,
    uint32_t chunk_size,
    uint32_t sink_tokens,
    uint32_t pinned_fp16_cap
) {
    release_cons_mmap();
    if (chunk_size == 0 || max_seq_len_ == 0) return false;
    lastkv_mode_ = true;
    cons_num_layers_ = num_consumers;
    cons_chunk_size_ = std::min<uint32_t>(chunk_size, max_seq_len_);
    cons_sink_tokens_ = std::min<uint32_t>(sink_tokens, max_seq_len_);
    cons_ring_cap_ = 2u * cons_chunk_size_;
    cons_pin_cap_ = std::min<uint32_t>(pinned_fp16_cap, max_seq_len_);
    if (num_consumers == 0) return true;

    const size_t row_elems = static_cast<size_t>(num_kv_heads_) * head_dim_;
    const size_t sink_elems = static_cast<size_t>(num_consumers) * cons_sink_tokens_ * row_elems;
    const size_t ring_elems = static_cast<size_t>(num_consumers) * cons_ring_cap_ * row_elems;
    const size_t ckpt_elems = static_cast<size_t>(num_consumers) * cons_chunk_size_ * row_elems;
    const size_t pin_elems  = static_cast<size_t>(num_consumers) * cons_pin_cap_ * row_elems;
    const size_t total_u16  = 2ULL * (sink_elems + ring_elems + ckpt_elems + pin_elems);
    const size_t raw_bytes  = total_u16 * sizeof(uint16_t) + static_cast<size_t>(max_seq_len_) * sizeof(int16_t);
    const size_t ps = std::max<size_t>(page_size_, 16384ULL);
    cons_mmap_bytes_ = (raw_bytes + ps - 1ULL) & ~(ps - 1ULL);

#if defined(__APPLE__) || defined(__linux__) || defined(__ANDROID__)
    void* ptr = ::mmap(nullptr, cons_mmap_bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (ptr == MAP_FAILED || !ptr) {
        release_cons_mmap();
        return false;
    }
    cons_mmap_ = static_cast<uint8_t*>(ptr);
#else
    void* ptr = nullptr;
    if (::posix_memalign(&ptr, ps, cons_mmap_bytes_) != 0 || !ptr) {
        release_cons_mmap();
        return false;
    }
    std::memset(ptr, 0, cons_mmap_bytes_);
    cons_mmap_ = static_cast<uint8_t*>(ptr);
#endif

    auto* u16_base = reinterpret_cast<uint16_t*>(cons_mmap_);
    size_t off = 0;
    cons_k_sink_ = u16_base + off; off += sink_elems;
    cons_v_sink_ = u16_base + off; off += sink_elems;
    cons_k_ring_ = u16_base + off; off += ring_elems;
    cons_v_ring_ = u16_base + off; off += ring_elems;
    cons_k_ckpt_ = u16_base + off; off += ckpt_elems;
    cons_v_ckpt_ = u16_base + off; off += ckpt_elems;
    cons_k_pin_  = u16_base + off; off += pin_elems;
    cons_v_pin_  = u16_base + off; off += pin_elems;
    cons_pos_to_pin_ = reinterpret_cast<int16_t*>(u16_base + off);
    std::fill_n(cons_pos_to_pin_, max_seq_len_, static_cast<int16_t>(-1));
    return true;
}

bool QuantizedKVCache::write_lastkv_consumer_batch(
    uint32_t consumer_slot,
    uint32_t start_pos,
    uint32_t batch_m,
    const float* k_fp32,
    const float* v_fp32
) noexcept {
    if (!cons_mmap_ || consumer_slot >= cons_num_layers_ || start_pos + batch_m > max_seq_len_) return false;
    const size_t kv_stride = static_cast<size_t>(num_kv_heads_) * head_dim_;
    if (start_pos > cons_max_written_end_) {
        cons_valid_floor_ = start_pos;
    }

    for (uint32_t m = 0; m < batch_m; ++m) {
        const uint32_t pos = start_pos + m;
        const float* k_row = k_fp32 + static_cast<size_t>(m) * kv_stride;
        const float* v_row = v_fp32 + static_cast<size_t>(m) * kv_stride;

        if (pos < cons_sink_tokens_) {
            uint16_t* ks = cons_k_sink_ + (static_cast<size_t>(consumer_slot) * cons_sink_tokens_ + pos) * kv_stride;
            uint16_t* vs = cons_v_sink_ + (static_cast<size_t>(consumer_slot) * cons_sink_tokens_ + pos) * kv_stride;
            for (size_t i = 0; i < kv_stride; ++i) {
                ks[i] = fp32_to_fp16(k_row[i]);
                vs[i] = fp32_to_fp16(v_row[i]);
            }
            continue;
        }

        const uint32_t rslot = pos % cons_ring_cap_;
        uint16_t* kr = cons_k_ring_ + (static_cast<size_t>(consumer_slot) * cons_ring_cap_ + rslot) * kv_stride;
        uint16_t* vr = cons_v_ring_ + (static_cast<size_t>(consumer_slot) * cons_ring_cap_ + rslot) * kv_stride;
        for (size_t i = 0; i < kv_stride; ++i) {
            kr[i] = fp32_to_fp16(k_row[i]);
            vr[i] = fp32_to_fp16(v_row[i]);
        }

        int16_t pslot = cons_pos_to_pin_[pos];
        if (pslot < 0 && is_pos_pinned(pos) && cons_pin_used_ < cons_pin_cap_) {
            pslot = static_cast<int16_t>(cons_pin_used_++);
            cons_pos_to_pin_[pos] = pslot;
        }
        if (pslot >= 0) {
            uint16_t* kp = cons_k_pin_ + (static_cast<size_t>(consumer_slot) * cons_pin_cap_ + static_cast<size_t>(pslot)) * kv_stride;
            uint16_t* vp = cons_v_pin_ + (static_cast<size_t>(consumer_slot) * cons_pin_cap_ + static_cast<size_t>(pslot)) * kv_stride;
            std::memcpy(kp, kr, kv_stride * sizeof(uint16_t));
            std::memcpy(vp, vr, kv_stride * sizeof(uint16_t));
        }
    }

    if (start_pos + batch_m > high_water_len_) {
        high_water_len_ = start_pos + batch_m;
    }
    if (start_pos + batch_m > cons_max_written_end_) {
        cons_max_written_end_ = start_pos + batch_m;
        if (cons_max_written_end_ > cons_ring_cap_) {
            const uint32_t min_valid = cons_max_written_end_ - cons_ring_cap_;
            if (min_valid > cons_valid_floor_) cons_valid_floor_ = min_valid;
        }
    }
    return true;
}

void QuantizedKVCache::promote_range_to_consumer_pinned_fp16(uint32_t start, uint32_t end) noexcept {
    if (!cons_mmap_ || cons_pin_cap_ == 0 || start >= end) return;
    const uint32_t lim = std::min<uint32_t>({end, cons_max_written_end_, max_seq_len_});
    const size_t row_elems = static_cast<size_t>(num_kv_heads_) * head_dim_;
    const uint32_t eff_start = std::max<uint32_t>({start, cons_sink_tokens_, cons_valid_floor_});
    for (uint32_t pos = eff_start; pos < lim; ++pos) {
        if (cons_pos_to_pin_[pos] >= 0 || cons_pin_used_ >= cons_pin_cap_) continue;
        const int16_t pslot = static_cast<int16_t>(cons_pin_used_++);
        cons_pos_to_pin_[pos] = pslot;
        const uint32_t rslot = pos % cons_ring_cap_;
        for (uint32_t c = 0; c < cons_num_layers_; ++c) {
            std::memcpy(
                cons_k_pin_ + (static_cast<size_t>(c) * cons_pin_cap_ + static_cast<size_t>(pslot)) * row_elems,
                cons_k_ring_ + (static_cast<size_t>(c) * cons_ring_cap_ + rslot) * row_elems,
                row_elems * sizeof(uint16_t)
            );
            std::memcpy(
                cons_v_pin_ + (static_cast<size_t>(c) * cons_pin_cap_ + static_cast<size_t>(pslot)) * row_elems,
                cons_v_ring_ + (static_cast<size_t>(c) * cons_ring_cap_ + rslot) * row_elems,
                row_elems * sizeof(uint16_t)
            );
        }
    }
}

uint32_t QuantizedKVCache::clamp_safe_lcp_rewind(uint32_t target_len) const noexcept {
    if (!cons_mmap_ || cons_num_layers_ == 0 || target_len <= cons_sink_tokens_) return target_len;
    const uint32_t need_tail_start = std::max<uint32_t>(
        cons_sink_tokens_,
        (target_len > cons_chunk_size_) ? (target_len - cons_chunk_size_) : 0u
    );
    // Safe without re-prefill if ring has not overwritten `need_tail_start`, OR `target_len` is covered by `cons_ckpt`!
    if (cons_valid_floor_ <= need_tail_start) return target_len;
    const uint32_t ckpt_start = (cons_ckpt_end_ >= cons_ckpt_len_) ? (cons_ckpt_end_ - cons_ckpt_len_) : 0u;
    if (cons_ckpt_len_ > 0 && target_len <= cons_ckpt_end_ && ckpt_start <= need_tail_start) {
        return target_len;
    }
    // Uncheckpointed mid-prompt rollback after >2*C ring overwrite: rewind back to immutable sink/pinned prefix
    // so re-prefill cleanly repopulates all trailing C consumer ring slots without reading stale KV!
    return std::max(pinned_len_, cons_sink_tokens_);
}

void QuantizedKVCache::promote_range_to_pinned_fp16(uint32_t start, uint32_t end) noexcept {
    if (!hot_mmap_ || pinned_fp16_cap_ == 0 || start >= end) return;
    const uint32_t lim = std::min<uint32_t>({end, hot_max_written_end_, max_seq_len_});
    const size_t row_elems = static_cast<size_t>(num_kv_heads_) * head_dim_;
    for (uint32_t pos = std::max(start, hot_valid_floor_); pos < lim; ++pos) {
        if (pos_to_pin_slot_[pos] >= 0 || pinned_fp16_used_ >= pinned_fp16_cap_) continue;
        const int16_t pslot = static_cast<int16_t>(pinned_fp16_used_++);
        pos_to_pin_slot_[pos] = pslot;
        const uint32_t rslot = pos % hot_ring_cap_;
        for (uint32_t l = 0; l < num_layers_; ++l) {
            std::memcpy(
                pin_k_fp16_ + (static_cast<size_t>(l) * pinned_fp16_cap_ + static_cast<size_t>(pslot)) * row_elems,
                hot_k_ring_ + (static_cast<size_t>(l) * hot_ring_cap_ + rslot) * row_elems,
                row_elems * sizeof(uint16_t)
            );
            std::memcpy(
                pin_v_fp16_ + (static_cast<size_t>(l) * pinned_fp16_cap_ + static_cast<size_t>(pslot)) * row_elems,
                hot_v_ring_ + (static_cast<size_t>(l) * hot_ring_cap_ + rslot) * row_elems,
                row_elems * sizeof(uint16_t)
            );
        }
    }
}

bool QuantizedKVCache::add_pinned_span(uint32_t start, uint32_t end) noexcept {
    if (start >= end || start >= max_seq_len_) return false;
    end = std::min(end, max_seq_len_);

    // Insert into sorted `pinned_spans_` and coalesce overlapping or adjacent intervals.
    PinnedSpan tmp[kMaxPinnedSpans + 1u];
    uint32_t n_tmp = 0;
    bool inserted = false;
    for (uint32_t i = 0; i < num_pinned_spans_; ++i) {
        if (!inserted && start <= pinned_spans_[i].start) {
            tmp[n_tmp++] = PinnedSpan{start, end};
            inserted = true;
        }
        tmp[n_tmp++] = pinned_spans_[i];
    }
    if (!inserted) {
        tmp[n_tmp++] = PinnedSpan{start, end};
    }

    PinnedSpan merged[kMaxPinnedSpans + 1u];
    uint32_t n_merged = 0;
    for (uint32_t i = 0; i < n_tmp; ++i) {
        if (n_merged > 0 && tmp[i].start <= merged[n_merged - 1u].end) {
            merged[n_merged - 1u].end = std::max(merged[n_merged - 1u].end, tmp[i].end);
        } else {
            merged[n_merged++] = tmp[i];
        }
    }
    if (n_merged > kMaxPinnedSpans) return false;

    num_pinned_spans_ = n_merged;
    for (uint32_t i = 0; i < n_merged; ++i) pinned_spans_[i] = merged[i];
    if (hot_mmap_) {
        promote_range_to_pinned_fp16(start, end);
    }
    if (cons_mmap_) {
        promote_range_to_consumer_pinned_fp16(start, end);
    }
    return true;
}

void QuantizedKVCache::clear_pinned_spans() noexcept {
    num_pinned_spans_ = 0;
    if (hot_mmap_ && pos_to_pin_slot_) {
        // Retain only prefix-pinned FP16 slots `[0 .. pinned_len_)` if any.
        int16_t max_kept = -1;
        for (uint32_t p = 0; p < pinned_len_ && p < max_seq_len_; ++p) {
            if (pos_to_pin_slot_[p] > max_kept) max_kept = pos_to_pin_slot_[p];
        }
        for (uint32_t p = pinned_len_; p < max_seq_len_; ++p) {
            pos_to_pin_slot_[p] = -1;
        }
        pinned_fp16_used_ = static_cast<uint32_t>(max_kept + 1);
    }
    if (cons_mmap_ && cons_pos_to_pin_) {
        int16_t max_kept = -1;
        for (uint32_t p = 0; p < pinned_len_ && p < max_seq_len_; ++p) {
            if (cons_pos_to_pin_[p] > max_kept) max_kept = cons_pos_to_pin_[p];
        }
        for (uint32_t p = pinned_len_; p < max_seq_len_; ++p) {
            cons_pos_to_pin_[p] = -1;
        }
        cons_pin_used_ = static_cast<uint32_t>(max_kept + 1);
    }
}

bool QuantizedKVCache::is_pos_pinned(uint32_t pos) const noexcept {
    if (pos < pinned_len_) return true;
    for (uint32_t i = 0; i < num_pinned_spans_; ++i) {
        if (pos < pinned_spans_[i].start) break;
        if (pos < pinned_spans_[i].end) return true;
    }
    return false;
}

void QuantizedKVCache::commit_prompt_tail(uint32_t prompt_len) noexcept {
    const size_t row_elems = static_cast<size_t>(num_kv_heads_) * head_dim_;
    if (hot_mmap_ && hot_window_ > 0) {
        if (prompt_len == 0 || prompt_len > hot_max_written_end_) {
            hot_ckpt_end_ = 0;
            hot_ckpt_len_ = 0;
        } else {
            const uint32_t tail_start = std::max<uint32_t>(
                hot_valid_floor_,
                (prompt_len > hot_window_) ? (prompt_len - hot_window_) : 0u
            );
            if (tail_start >= prompt_len) {
                hot_ckpt_end_ = prompt_len;
                hot_ckpt_len_ = 0;
            } else {
                const uint32_t cnt = prompt_len - tail_start;
                for (uint32_t l = 0; l < num_layers_; ++l) {
                    uint16_t* kc = hot_k_ckpt_ + static_cast<size_t>(l) * hot_window_ * row_elems;
                    uint16_t* vc = hot_v_ckpt_ + static_cast<size_t>(l) * hot_window_ * row_elems;
                    const uint16_t* kr = hot_k_ring_ + static_cast<size_t>(l) * hot_ring_cap_ * row_elems;
                    const uint16_t* vr = hot_v_ring_ + static_cast<size_t>(l) * hot_ring_cap_ * row_elems;
                    for (uint32_t i = 0; i < cnt; ++i) {
                        const uint32_t rslot = (tail_start + i) % hot_ring_cap_;
                        std::memcpy(kc + static_cast<size_t>(i) * row_elems, kr + static_cast<size_t>(rslot) * row_elems, row_elems * sizeof(uint16_t));
                        std::memcpy(vc + static_cast<size_t>(i) * row_elems, vr + static_cast<size_t>(rslot) * row_elems, row_elems * sizeof(uint16_t));
                    }
                }
                hot_ckpt_end_ = prompt_len;
                hot_ckpt_len_ = cnt;
            }
        }
    }

    if (cons_mmap_ && cons_num_layers_ > 0 && cons_chunk_size_ > 0) {
        if (prompt_len <= cons_sink_tokens_ || prompt_len > cons_max_written_end_) {
            cons_ckpt_end_ = prompt_len;
            cons_ckpt_len_ = 0;
        } else {
            const uint32_t tail_start = std::max<uint32_t>({
                cons_sink_tokens_,
                cons_valid_floor_,
                (prompt_len > cons_chunk_size_) ? (prompt_len - cons_chunk_size_) : 0u
            });
            if (tail_start >= prompt_len) {
                cons_ckpt_end_ = prompt_len;
                cons_ckpt_len_ = 0;
            } else {
                const uint32_t cnt = prompt_len - tail_start;
                for (uint32_t c = 0; c < cons_num_layers_; ++c) {
                    uint16_t* kc = cons_k_ckpt_ + static_cast<size_t>(c) * cons_chunk_size_ * row_elems;
                    uint16_t* vc = cons_v_ckpt_ + static_cast<size_t>(c) * cons_chunk_size_ * row_elems;
                    const uint16_t* kr = cons_k_ring_ + static_cast<size_t>(c) * cons_ring_cap_ * row_elems;
                    const uint16_t* vr = cons_v_ring_ + static_cast<size_t>(c) * cons_ring_cap_ * row_elems;
                    for (uint32_t i = 0; i < cnt; ++i) {
                        const uint32_t rslot = (tail_start + i) % cons_ring_cap_;
                        std::memcpy(kc + static_cast<size_t>(i) * row_elems, kr + static_cast<size_t>(rslot) * row_elems, row_elems * sizeof(uint16_t));
                        std::memcpy(vc + static_cast<size_t>(i) * row_elems, vr + static_cast<size_t>(rslot) * row_elems, row_elems * sizeof(uint16_t));
                    }
                }
                cons_ckpt_end_ = prompt_len;
                cons_ckpt_len_ = cnt;
            }
        }
    }
}

void QuantizedKVCache::rewind_to(uint32_t new_len, uint32_t new_rope_pos) noexcept {
    if (new_len <= cur_len_) cur_len_ = new_len;
    rope_pos_ = new_rope_pos;

    // Trim any pinned spans or FP16 pinned slots strictly beyond `new_len`.
    uint32_t kept_spans = 0;
    for (uint32_t i = 0; i < num_pinned_spans_; ++i) {
        if (pinned_spans_[i].start >= new_len) break;
        pinned_spans_[kept_spans].start = pinned_spans_[i].start;
        pinned_spans_[kept_spans].end = std::min(pinned_spans_[i].end, new_len);
        if (pinned_spans_[kept_spans].start < pinned_spans_[kept_spans].end) ++kept_spans;
    }
    num_pinned_spans_ = kept_spans;

    if (hot_mmap_) {
        if (pos_to_pin_slot_ && hot_max_written_end_ > new_len) {
            const uint32_t clr_end = std::min(hot_max_written_end_, max_seq_len_);
            for (uint32_t p = new_len; p < clr_end; ++p) pos_to_pin_slot_[p] = -1;
            int16_t max_slot = -1;
            for (uint32_t p = 0; p < std::min(new_len, max_seq_len_); ++p) {
                if (pos_to_pin_slot_[p] > max_slot) max_slot = pos_to_pin_slot_[p];
            }
            pinned_fp16_used_ = static_cast<uint32_t>(max_slot + 1);
        }

        // R07 Rollback-Safe Consumer Ring Restore:
        // If generation wrapped modulo `2 * hot_window_` and overwrote the prompt tail `[ckpt_start, new_len)`,
        // restore exact FP16 rows from `hot_k_ckpt_ / hot_v_ckpt_`!
        const uint32_t ckpt_start = (hot_ckpt_end_ >= hot_ckpt_len_) ? (hot_ckpt_end_ - hot_ckpt_len_) : 0u;
        if (hot_ckpt_len_ > 0 && new_len <= hot_ckpt_end_ && new_len > ckpt_start) {
            const uint32_t restore_cnt = new_len - ckpt_start;
            if (hot_valid_floor_ > ckpt_start) {
                const size_t row_elems = static_cast<size_t>(num_kv_heads_) * head_dim_;
                for (uint32_t l = 0; l < num_layers_; ++l) {
                    const uint16_t* kc = hot_k_ckpt_ + static_cast<size_t>(l) * hot_window_ * row_elems;
                    const uint16_t* vc = hot_v_ckpt_ + static_cast<size_t>(l) * hot_window_ * row_elems;
                    uint16_t* kr = hot_k_ring_ + static_cast<size_t>(l) * hot_ring_cap_ * row_elems;
                    uint16_t* vr = hot_v_ring_ + static_cast<size_t>(l) * hot_ring_cap_ * row_elems;
                    for (uint32_t i = 0; i < restore_cnt; ++i) {
                        const uint32_t rslot = (ckpt_start + i) % hot_ring_cap_;
                        std::memcpy(kr + static_cast<size_t>(rslot) * row_elems, kc + static_cast<size_t>(i) * row_elems, row_elems * sizeof(uint16_t));
                        std::memcpy(vr + static_cast<size_t>(rslot) * row_elems, vc + static_cast<size_t>(i) * row_elems, row_elems * sizeof(uint16_t));
                    }
                }
                hot_valid_floor_ = ckpt_start;
            }
        }
        if (hot_valid_floor_ > new_len) hot_valid_floor_ = new_len;
        hot_max_written_end_ = new_len;
    }

    if (cons_mmap_) {
        if (cons_pos_to_pin_ && cons_max_written_end_ > new_len) {
            const uint32_t clr_end = std::min(cons_max_written_end_, max_seq_len_);
            for (uint32_t p = new_len; p < clr_end; ++p) cons_pos_to_pin_[p] = -1;
            int16_t max_slot = -1;
            for (uint32_t p = 0; p < std::min(new_len, max_seq_len_); ++p) {
                if (cons_pos_to_pin_[p] > max_slot) max_slot = cons_pos_to_pin_[p];
            }
            cons_pin_used_ = static_cast<uint32_t>(max_slot + 1);
        }
        const uint32_t ckpt_start = (cons_ckpt_end_ >= cons_ckpt_len_) ? (cons_ckpt_end_ - cons_ckpt_len_) : 0u;
        if (cons_ckpt_len_ > 0 && new_len <= cons_ckpt_end_ && new_len > ckpt_start) {
            const uint32_t restore_cnt = new_len - ckpt_start;
            if (cons_valid_floor_ > ckpt_start) {
                const size_t row_elems = static_cast<size_t>(num_kv_heads_) * head_dim_;
                for (uint32_t c = 0; c < cons_num_layers_; ++c) {
                    const uint16_t* kc = cons_k_ckpt_ + static_cast<size_t>(c) * cons_chunk_size_ * row_elems;
                    const uint16_t* vc = cons_v_ckpt_ + static_cast<size_t>(c) * cons_chunk_size_ * row_elems;
                    uint16_t* kr = cons_k_ring_ + static_cast<size_t>(c) * cons_ring_cap_ * row_elems;
                    uint16_t* vr = cons_v_ring_ + static_cast<size_t>(c) * cons_ring_cap_ * row_elems;
                    for (uint32_t i = 0; i < restore_cnt; ++i) {
                        const uint32_t rslot = (ckpt_start + i) % cons_ring_cap_;
                        std::memcpy(kr + static_cast<size_t>(rslot) * row_elems, kc + static_cast<size_t>(i) * row_elems, row_elems * sizeof(uint16_t));
                        std::memcpy(vr + static_cast<size_t>(rslot) * row_elems, vc + static_cast<size_t>(i) * row_elems, row_elems * sizeof(uint16_t));
                    }
                }
                cons_valid_floor_ = ckpt_start;
            }
        }
        if (cons_valid_floor_ > new_len) cons_valid_floor_ = new_len;
        cons_max_written_end_ = new_len;
    }

    // Re-tighten the trailing partial Quest page [page_base .. new_len) if rewound mid-page.
    if (quest_mmap_ && (new_len % kQuestPageSize) != 0u) {
        const uint32_t page_base = (new_len / kQuestPageSize) * kQuestPageSize;
        for (uint32_t l = 0; l < num_layers_; ++l) {
            for (uint32_t p = page_base; p < new_len; ++p) {
                const bool rst = (p == page_base);
                for (uint32_t h = 0; h < num_kv_heads_; ++h) {
                    update_quest_token_from_turbo3(l, p, h, rst);
                }
            }
        }
    }
}

size_t QuantizedKVCache::committed_bytes() const noexcept {
    if (num_layers_ == 0 || high_water_len_ == 0) return recurrent_bytes() + ple_mmap_bytes_;
    const size_t k_active = static_cast<size_t>(high_water_len_) * token_row_bytes_;
    const size_t v_active = static_cast<size_t>(high_water_len_) * v_token_row_bytes_;
    const size_t k_paged = std::min((k_active + page_size_ - 1) & ~(page_size_ - 1), layer_stride_bytes_);
    const size_t v_paged = std::min((v_active + page_size_ - 1) & ~(page_size_ - 1), v_layer_stride_bytes_);
    size_t hot_active = 0;
    if (hot_mmap_ && hot_window_ > 0) {
        const size_t active_ring = std::min<size_t>(high_water_len_, hot_ring_cap_);
        const size_t row_f16 = static_cast<size_t>(num_kv_heads_) * head_dim_ * sizeof(uint16_t);
        const size_t raw_hot = static_cast<size_t>(num_layers_) * 2ULL *
                               (active_ring + hot_ckpt_len_ + pinned_fp16_used_) * row_f16 +
                               static_cast<size_t>(high_water_len_) * sizeof(int16_t);
        hot_active = std::min((raw_hot + page_size_ - 1) & ~(page_size_ - 1), hot_mmap_bytes_);
    }
    size_t cons_active = 0;
    if (cons_mmap_ && cons_num_layers_ > 0) {
        const size_t active_sink = std::min<size_t>(high_water_len_, cons_sink_tokens_);
        const size_t active_ring = std::min<size_t>(
            (high_water_len_ > cons_sink_tokens_) ? (high_water_len_ - cons_sink_tokens_) : 0ULL,
            cons_ring_cap_
        );
        const size_t row_f16 = static_cast<size_t>(num_kv_heads_) * head_dim_ * sizeof(uint16_t);
        const size_t raw_cons = static_cast<size_t>(cons_num_layers_) * 2ULL *
                                (active_sink + active_ring + cons_ckpt_len_ + cons_pin_used_) * row_f16 +
                                static_cast<size_t>(high_water_len_) * sizeof(int16_t);
        cons_active = std::min((raw_cons + page_size_ - 1) & ~(page_size_ - 1), cons_mmap_bytes_);
    }
    size_t qsa_active = 0;
    if (qsa_mmap_ && qsa_num_layers_ > 0 && qsa_kpool_ > 0) {
        const size_t n_pool = (static_cast<size_t>(high_water_len_) + qsa_kpool_ - 1) / qsa_kpool_;
        const size_t pool_active = std::min(
            ((n_pool * qsa_idx_dim_ * sizeof(uint16_t)) + page_size_ - 1) & ~(page_size_ - 1),
            qsa_pool_layer_stride_
        );
        qsa_active = std::min(
            qsa_pool_base_off_ + static_cast<size_t>(qsa_num_layers_) * pool_active,
            qsa_mmap_bytes_
        );
    }
    size_t quest_active = 0;
    if (quest_mmap_ && quest_mmap_bytes_ > 0) {
        const size_t n_pages = (static_cast<size_t>(high_water_len_) + kQuestPageSize - 1) / kQuestPageSize;
        const size_t page_row_b = n_pages * num_kv_heads_ * head_dim_ * 2ULL * sizeof(uint16_t);
        const size_t layer_b = std::min((page_row_b + page_size_ - 1) & ~(page_size_ - 1), quest_layer_stride_);
        quest_active = std::min(static_cast<size_t>(num_layers_) * layer_b, quest_mmap_bytes_);
    }
    return static_cast<size_t>(num_layers_) * (k_paged + v_paged) +
           recurrent_bytes() + ple_mmap_bytes_ + hot_active + cons_active + qsa_active + quest_active;
}

size_t QuantizedKVCache::resident_bytes() const noexcept {
    if (num_layers_ == 0) return 0;
#if defined(__APPLE__) || defined(__linux__) || defined(__ANDROID__)
    const long os_pg_l = ::sysconf(_SC_PAGESIZE);
    const size_t os_pg = (os_pg_l > 0) ? static_cast<size_t>(os_pg_l) : page_size_;
    if (os_pg == 0) return committed_bytes();
    auto count_region = [os_pg](const void* base_ptr, size_t len) noexcept -> size_t {
        if (!base_ptr || len == 0) return 0;
        const uintptr_t raw = reinterpret_cast<uintptr_t>(base_ptr);
        const uintptr_t aligned = raw & ~(os_pg - 1);
        const size_t prefix = static_cast<size_t>(raw - aligned);
        const size_t total = (len + prefix + os_pg - 1) & ~(os_pg - 1);
        const size_t n_pages = total / os_pg;
        size_t resident_pages = 0;
        constexpr size_t kChunk = 256;
#if defined(__APPLE__)
        char vec[kChunk];
#else
        unsigned char vec[kChunk];
#endif
        for (size_t off_p = 0; off_p < n_pages; off_p += kChunk) {
            const size_t cnt = std::min(kChunk, n_pages - off_p);
            const auto* addr = reinterpret_cast<const uint8_t*>(aligned) + off_p * os_pg;
            if (::mincore(const_cast<uint8_t*>(addr), cnt * os_pg, vec) != 0) {
                return len;
            }
            for (size_t i = 0; i < cnt; ++i) {
                if ((static_cast<unsigned char>(vec[i]) & 1u) != 0u) ++resident_pages;
            }
        }
        return resident_pages * os_pg;
    };
    size_t sum = 0;
    if (k_mmap_ && half_mmap_bytes_ > 0) sum += count_region(k_mmap_, half_mmap_bytes_);
    if (v_mmap_ && v_mmap_bytes_ > 0)    sum += count_region(v_mmap_, v_mmap_bytes_);
    if (rec_mmap_ && rec_mmap_bytes_ > 0) sum += count_region(rec_mmap_, rec_mmap_bytes_);
    if (ple_mmap_ && ple_mmap_bytes_ > 0) sum += count_region(ple_mmap_, ple_mmap_bytes_);
    if (hot_mmap_ && hot_mmap_bytes_ > 0) sum += count_region(hot_mmap_, hot_mmap_bytes_);
    if (cons_mmap_ && cons_mmap_bytes_ > 0) sum += count_region(cons_mmap_, cons_mmap_bytes_);
    if (qsa_mmap_ && qsa_mmap_bytes_ > 0) sum += count_region(qsa_mmap_, qsa_mmap_bytes_);
    if (quest_mmap_ && quest_mmap_bytes_ > 0) sum += count_region(quest_mmap_, quest_mmap_bytes_);
    return sum;
#else
    return committed_bytes();
#endif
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
        // `qsa_k_raw` is a fixed 512-slot ring buffer: reclaim only when empty (`cur_len_ == 0`)!
        const size_t raw_keep  = (cur_len_ == 0u) ? 0ULL : qsa_raw_layer_stride_;
        const size_t pool_keep = (static_cast<size_t>(cur_len_ / qsa_kpool_) * qsa_idx_dim_ * sizeof(uint16_t) + page_size_ - 1) & ~(page_size_ - 1);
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
    if (quest_mmap_ && num_layers_ > 0) {
        const size_t active_pages = (static_cast<size_t>(cur_len_) + kQuestPageSize - 1ULL) / kQuestPageSize;
        const size_t quest_keep = (active_pages * num_kv_heads_ * 2ULL * head_dim_ * sizeof(uint16_t) + page_size_ - 1) & ~(page_size_ - 1);
        if (quest_keep < quest_layer_stride_) {
            const size_t reclaim_len = quest_layer_stride_ - quest_keep;
            for (uint32_t l = 0; l < num_layers_; ++l) {
                ::madvise(quest_mmap_ + static_cast<size_t>(l) * quest_layer_stride_ + quest_keep, reclaim_len, advice);
            }
        }
    }
#endif
    high_water_len_ = cur_len_;
}

void QuantizedKVCache::prefetch_active_pages() const noexcept {
#if (defined(__APPLE__) || defined(__linux__) || defined(__ANDROID__)) && defined(MADV_WILLNEED)
    if (!k_mmap_ || !v_mmap_ || num_layers_ == 0 || cur_len_ == 0) return;
    const size_t k_warm = std::min(layer_stride_bytes_,
        (static_cast<size_t>(cur_len_) * token_row_bytes_ + page_size_ - 1) & ~(page_size_ - 1));
    const size_t v_warm = std::min(v_layer_stride_bytes_,
        (static_cast<size_t>(cur_len_) * v_token_row_bytes_ + page_size_ - 1) & ~(page_size_ - 1));
    for (uint32_t l = 0; l < num_layers_; ++l) {
        if (k_warm > 0) ::madvise(k_mmap_ + static_cast<size_t>(l) * layer_stride_bytes_, k_warm, MADV_WILLNEED);
        if (v_warm > 0) ::madvise(v_mmap_ + static_cast<size_t>(l) * v_layer_stride_bytes_, v_warm, MADV_WILLNEED);
    }
    if (hot_mmap_ && hot_mmap_bytes_ > 0) {
        ::madvise(hot_mmap_, hot_mmap_bytes_, MADV_WILLNEED);
    }
    if (rec_mmap_ && rec_mmap_bytes_ > 0) {
        ::madvise(rec_mmap_, rec_mmap_bytes_, MADV_WILLNEED);
    }
    if (ple_mmap_ && ple_mmap_bytes_ > 0) {
        ::madvise(ple_mmap_, ple_mmap_bytes_, MADV_WILLNEED);
    }
    if (quest_mmap_ && quest_mmap_bytes_ > 0) {
        ::madvise(quest_mmap_, quest_mmap_bytes_, MADV_WILLNEED);
    }
    if (qsa_mmap_ && qsa_num_layers_ > 0 && qsa_idx_dim_ > 0 && qsa_kpool_ > 0) {
        const size_t pool_warm = std::min(qsa_pool_layer_stride_,
            (static_cast<size_t>(cur_len_ / qsa_kpool_ + 1u) * qsa_idx_dim_ * sizeof(uint16_t) + page_size_ - 1) & ~(page_size_ - 1));
        for (uint32_t l = 0; l < qsa_num_layers_; ++l) {
            if (qsa_raw_layer_stride_ > 0) {
                ::madvise(qsa_mmap_ + static_cast<size_t>(l) * qsa_raw_layer_stride_, qsa_raw_layer_stride_, MADV_WILLNEED);
            }
            if (pool_warm > 0) {
                ::madvise(qsa_mmap_ + qsa_pool_base_off_ + static_cast<size_t>(l) * qsa_pool_layer_stride_, pool_warm, MADV_WILLNEED);
            }
        }
    }
#endif
}

bool QuantizedKVCache::evict_middle(uint32_t keep_prefix, uint32_t drop_count) noexcept {
    if (!k_mmap_ || !v_mmap_ || drop_count == 0 || keep_prefix >= cur_len_) return false;
    if (num_pinned_spans_ == 0) {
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
            if (hot_mmap_ && pos_to_pin_slot_) {
                std::memmove(pos_to_pin_slot_ + keep_prefix,
                             pos_to_pin_slot_ + keep_prefix + drop_count,
                             static_cast<size_t>(tail_tokens) * sizeof(int16_t));
            }
        }
        if (hot_mmap_ && pos_to_pin_slot_) {
            std::fill(pos_to_pin_slot_ + (cur_len_ - drop_count), pos_to_pin_slot_ + cur_len_, static_cast<int16_t>(-1));
            hot_valid_floor_ = cur_len_ - drop_count;
            hot_max_written_end_ = cur_len_ - drop_count;
            hot_ckpt_len_ = 0;
        }
        cur_len_ -= drop_count;
        total_evicted_tokens_ += drop_count;
        if (quest_mmap_) rebuild_quest_all_pages();
        return true;
    }

    // Span-aware compaction: preserve [0 .. keep_prefix) and every pinned span [s, e) intact!
    struct KeepSeg {
        uint32_t src;
        uint32_t len;
    };
    KeepSeg segs[2u * kMaxPinnedSpans + 2u];
    uint32_t n_segs = 0;
    PinnedSpan updated_spans[kMaxPinnedSpans];
    uint32_t n_updated = 0;

    uint32_t cursor = keep_prefix;
    uint32_t rem_drop = drop_count;
    uint32_t total_dropped = 0;

    for (uint32_t i = 0; i < num_pinned_spans_; ++i) {
        const uint32_t sp_s = pinned_spans_[i].start;
        const uint32_t sp_e = std::min(pinned_spans_[i].end, cur_len_);
        if (sp_e <= keep_prefix) {
            if (sp_s < sp_e) updated_spans[n_updated++] = PinnedSpan{sp_s, sp_e};
            continue;
        }
        if (sp_s >= cur_len_) break;

        // Unpinned gap [cursor, eff_s) before this pinned span
        const uint32_t eff_s = std::max(sp_s, cursor);
        if (eff_s > cursor) {
            const uint32_t gap = eff_s - cursor;
            const uint32_t d = std::min(rem_drop, gap);
            rem_drop -= d;
            total_dropped += d;
            if (gap > d) {
                segs[n_segs++] = KeepSeg{cursor + d, gap - d};
            }
        }
        // Keep the pinned span itself intact and shift its post-keep_prefix coordinates by total_dropped
        const uint32_t new_s = (sp_s < keep_prefix) ? sp_s : (eff_s - total_dropped);
        const uint32_t span_tail_len = sp_e - eff_s;
        if (span_tail_len > 0) {
            segs[n_segs++] = KeepSeg{eff_s, span_tail_len};
        }
        const uint32_t new_e = sp_e - total_dropped;
        if (new_s < new_e) {
            updated_spans[n_updated++] = PinnedSpan{new_s, new_e};
        }
        cursor = sp_e;
    }

    if (cursor < cur_len_) {
        const uint32_t gap = cur_len_ - cursor;
        const uint32_t d = std::min(rem_drop, gap);
        rem_drop -= d;
        total_dropped += d;
        if (gap > d) {
            segs[n_segs++] = KeepSeg{cursor + d, gap - d};
        }
    }

    if (total_dropped == 0) return false;

    // Coalesce adjacent surviving segments to minimize memmove calls
    uint32_t dst_pos = keep_prefix;
    for (uint32_t s = 0; s < n_segs; ++s) {
        const uint32_t src_pos = segs[s].src;
        const uint32_t len = segs[s].len;
        if (len == 0) continue;
        if (dst_pos != src_pos) {
            for (uint32_t l = 0; l < num_layers_; ++l) {
                uint8_t* kl = k_mmap_ + static_cast<size_t>(l) * layer_stride_bytes_;
                uint8_t* vl = v_mmap_ + static_cast<size_t>(l) * v_layer_stride_bytes_;
                std::memmove(kl + static_cast<size_t>(dst_pos) * token_row_bytes_,
                             kl + static_cast<size_t>(src_pos) * token_row_bytes_,
                             static_cast<size_t>(len) * token_row_bytes_);
                std::memmove(vl + static_cast<size_t>(dst_pos) * v_token_row_bytes_,
                             vl + static_cast<size_t>(src_pos) * v_token_row_bytes_,
                             static_cast<size_t>(len) * v_token_row_bytes_);
            }
            if (hot_mmap_ && pos_to_pin_slot_) {
                std::memmove(pos_to_pin_slot_ + dst_pos,
                             pos_to_pin_slot_ + src_pos,
                             static_cast<size_t>(len) * sizeof(int16_t));
            }
        }
        dst_pos += len;
    }

    num_pinned_spans_ = n_updated;
    for (uint32_t i = 0; i < n_updated; ++i) pinned_spans_[i] = updated_spans[i];

    if (hot_mmap_ && pos_to_pin_slot_) {
        std::fill(pos_to_pin_slot_ + dst_pos, pos_to_pin_slot_ + cur_len_, static_cast<int16_t>(-1));
        hot_valid_floor_ = dst_pos;
        hot_max_written_end_ = dst_pos;
        hot_ckpt_len_ = 0;
    }
    cur_len_ = dst_pos;
    total_evicted_tokens_ += total_dropped;
    if (quest_mmap_) rebuild_quest_all_pages();
    return true;
}

void QuantizedKVCache::clear(bool keep_pinned_prefix) noexcept {
    const uint32_t prev_hw = high_water_len_;
    if (keep_pinned_prefix) {
        rewind_to(pinned_len_, pinned_rope_pos_);
        total_evicted_tokens_ = 0;
        mtp_kv_len_ = pinned_len_;
    } else {
        pinned_len_ = 0;
        cur_len_ = 0;
        pinned_rope_pos_ = 0;
        rope_pos_ = 0;
        total_evicted_tokens_ = 0;
        mtp_kv_len_ = 0;
        num_pinned_spans_ = 0;
        if (hot_mmap_) {
            hot_valid_floor_ = 0;
            hot_max_written_end_ = 0;
            hot_ckpt_end_ = 0;
            hot_ckpt_len_ = 0;
            pinned_fp16_used_ = 0;
            if (pos_to_pin_slot_) {
                const uint32_t clr_n = std::min(prev_hw, max_seq_len_);
                std::fill_n(pos_to_pin_slot_, clr_n, static_cast<int16_t>(-1));
            }
        }
        if (cons_mmap_) {
            cons_valid_floor_ = 0;
            cons_max_written_end_ = 0;
            cons_ckpt_end_ = 0;
            cons_ckpt_len_ = 0;
            cons_pin_used_ = 0;
            if (cons_pos_to_pin_) {
                const uint32_t clr_n = std::min(prev_hw, max_seq_len_);
                std::fill_n(cons_pos_to_pin_, clr_n, static_cast<int16_t>(-1));
            }
        }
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
    // MFlashKV-style compact QSA layout:
    //   1) `qsa_k_raw`: 512-slot power-of-2 ring buffer (256 KB/layer vs 67.1 MB/layer at 128K -> -99.6%!)
    //   2) `qsa_k_pool`: IEEE FP16 pooled keys (-50% RAM & -50% NEON/Metal Top-K scan bandwidth!)
    const size_t raw_layer  = static_cast<size_t>(kQsaRawRingCap) * idx_dim * sizeof(float);
    const size_t max_pools  = std::max<size_t>(1ULL, static_cast<size_t>(max_seq_len) / kpool);
    const size_t pool_layer = max_pools * idx_dim * sizeof(uint16_t);
    qsa_raw_layer_stride_   = (raw_layer  + ps - 1) & ~(ps - 1);
    qsa_pool_layer_stride_  = (pool_layer + ps - 1) & ~(ps - 1);
    qsa_pool_base_off_      = static_cast<size_t>(num_qsa_layers) * qsa_raw_layer_stride_;
    const size_t total      = qsa_pool_base_off_ + static_cast<size_t>(num_qsa_layers) * qsa_pool_layer_stride_;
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
    const bool k_turbo3 = (kv_quant_ == PRT_KV_QUANT_TURBO3 || kv_quant_ == PRT_KV_QUANT_TURBO3_2ZONE);
    const bool v_turbo3 = (k_turbo3 || kv_quant_ == PRT_KV_QUANT_K8V3);
    if (v_turbo3 && head_dim_ > 512u) return false;

    if (hot_mmap_ && start_pos > hot_max_written_end_) {
        hot_valid_floor_ = start_pos;
    }

    for (uint32_t m = 0; m < batch_m; ++m) {
        const uint32_t pos = start_pos + m;
        const float* k_row = k_fp32 + static_cast<size_t>(m) * kv_stride;
        const float* v_row = v_fp32 + static_cast<size_t>(m) * kv_stride;

        if (hot_mmap_ && hot_ring_cap_ > 0) {
            const uint32_t rslot = pos % hot_ring_cap_;
            uint16_t* kr_f16 = hot_k_ring_ + (static_cast<size_t>(layer_idx) * hot_ring_cap_ + rslot) * kv_stride;
            uint16_t* vr_f16 = hot_v_ring_ + (static_cast<size_t>(layer_idx) * hot_ring_cap_ + rslot) * kv_stride;
            for (size_t i = 0; i < kv_stride; ++i) {
                kr_f16[i] = fp32_to_fp16(k_row[i]);
                vr_f16[i] = fp32_to_fp16(v_row[i]);
            }
            int16_t pslot = pos_to_pin_slot_[pos];
            if (pslot < 0 && is_pos_pinned(pos) && pinned_fp16_used_ < pinned_fp16_cap_) {
                pslot = static_cast<int16_t>(pinned_fp16_used_++);
                pos_to_pin_slot_[pos] = pslot;
            }
            if (pslot >= 0) {
                uint16_t* kp_f16 = pin_k_fp16_ + (static_cast<size_t>(layer_idx) * pinned_fp16_cap_ + static_cast<size_t>(pslot)) * kv_stride;
                uint16_t* vp_f16 = pin_v_fp16_ + (static_cast<size_t>(layer_idx) * pinned_fp16_cap_ + static_cast<size_t>(pslot)) * kv_stride;
                std::memcpy(kp_f16, kr_f16, kv_stride * sizeof(uint16_t));
                std::memcpy(vp_f16, vr_f16, kv_stride * sizeof(uint16_t));
            }
        }

        for (uint32_t h = 0; h < num_kv_heads_; ++h) {
            const size_t blk_off = (static_cast<size_t>(pos) * num_kv_heads_ + h) * blocks_per_head_;
            if (k_turbo3) {
                std::memcpy(rot_tmp, k_row + static_cast<size_t>(h) * head_dim_, head_dim_ * sizeof(float));
                turbo3_rht_forward_inplace(rot_tmp, head_dim_);
                quantize_row_turbo3(rot_tmp, reinterpret_cast<BlockTurbo3*>(kl) + blk_off, head_dim_);
                if (quest_mmap_) {
                    update_quest_token_from_turbo3(layer_idx, pos, h, ((pos % kQuestPageSize) == 0u));
                }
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
    if (hot_mmap_ && start_pos + batch_m > hot_max_written_end_) {
        hot_max_written_end_ = start_pos + batch_m;
        if (hot_max_written_end_ > hot_ring_cap_) {
            const uint32_t min_valid = hot_max_written_end_ - hot_ring_cap_;
            if (min_valid > hot_valid_floor_) hot_valid_floor_ = min_valid;
        }
    }
    return true;
}

} // namespace pocketrt
