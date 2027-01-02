#pragma once

#include "../include/pocket_rt.h"
#include "../internal/quant_types.hpp"
#include <cstdint>
#include <cstddef>
#include <atomic>
#include <vector>

namespace pocketrt {

// OS Hardware & Dirty RAM Telemetry (Darwin task_vm_info.phys_footprint / Linux RSS)
uint64_t query_total_physical_ram_bytes() noexcept;
uint64_t query_os_phys_footprint_bytes() noexcept;
uint32_t query_logical_cpu_cores() noexcept;
prt_memory_tier_t recommend_memory_tier(uint64_t physical_ram_bytes) noexcept;

struct ResolvedMemoryPolicy {
    prt_memory_tier_t tier;
    uint64_t max_dirty_ram_bytes;
    uint32_t default_context_tokens;
    uint32_t max_image_slices;
};

ResolvedMemoryPolicy resolve_memory_policy(
    prt_memory_tier_t requested_tier,
    uint64_t requested_max_dirty_bytes,
    uint32_t requested_ctx_tokens,
    uint32_t requested_max_slices
) noexcept;

// Thread-local StaticArena overflow detector inside DecodeNoMallocGuard.
// Note: tracks arena exhaustion only (does NOT interpose global malloc/operator new;
// see Suite 38D for real operator new interposition checks on the forward decode step).
class DecodeAllocationTracker {
public:
    static void enter_decode_scope() noexcept;
    static void exit_decode_scope() noexcept;
    static bool is_in_decode_scope() noexcept;
    static void record_violation() noexcept;
    static uint64_t violation_count() noexcept;
    static void reset_violations() noexcept;
};

struct DecodeNoMallocGuard {
    DecodeNoMallocGuard() noexcept { DecodeAllocationTracker::enter_decode_scope(); }
    ~DecodeNoMallocGuard() noexcept { DecodeAllocationTracker::exit_decode_scope(); }
};

// Pre-allocated 64-byte cache-line aligned Static Scratchpad Arena (0 malloc during inference)
class StaticArena {
public:
    StaticArena() = default;
    ~StaticArena();

    StaticArena(const StaticArena&) = delete;
    StaticArena& operator=(const StaticArena&) = delete;

    bool init(size_t capacity_bytes);
    void reset() noexcept { offset_ = 0; }

    void* alloc_bytes(size_t byte_len, size_t alignment = 64) noexcept;

    template <typename T>
    T* alloc_array(size_t count, size_t alignment = 64) noexcept {
        return static_cast<T*>(alloc_bytes(count * sizeof(T), alignment));
    }

    size_t capacity() const noexcept { return capacity_; }
    size_t used() const noexcept { return offset_; }
    size_t peak_used() const noexcept { return peak_offset_; }

    class Scope {
    public:
        explicit Scope(StaticArena& arena) noexcept : arena_(arena), saved_(arena.offset_) {}
        ~Scope() noexcept { arena_.offset_ = saved_; }
    private:
        StaticArena& arena_;
        size_t saved_;
    };

private:
    uint8_t* base_ = nullptr;
    size_t capacity_ = 0;
    size_t offset_ = 0;
    size_t peak_offset_ = 0;
};

// Demand-Paged Quantized KV Cache (Q8_0 or Q4_0) backed by anonymous OS mmap
// with per-layer 16KB page alignment, O(1) Prefix Pinning, Controlled Attention-Sink
// Sliding-Window Eviction, and OS Page Trimming (MADV_FREE_REUSABLE / MADV_DONTNEED).
// Short prompts fault only active pages (keeping iOS Jetsam phys_footprint tiny even with 16K-32K ctx!).
class QuantizedKVCache {
public:
    QuantizedKVCache() = default;
    ~QuantizedKVCache();

    QuantizedKVCache(const QuantizedKVCache&) = delete;
    QuantizedKVCache& operator=(const QuantizedKVCache&) = delete;

    struct PinnedSpan {
        uint32_t start = 0;
        uint32_t end = 0;
    };
    static constexpr uint32_t kMaxPinnedSpans = 32u;

    bool init(
        uint32_t num_layers,
        uint32_t max_seq_len,
        uint32_t num_kv_heads,
        uint32_t head_dim,
        prt_kv_quant_t kv_quant = PRT_KV_QUANT_Q8_0
    );

    // Optional re-configuration of the FP16 Hot-Ring & Pinned-Span pool (active under PRT_KV_QUANT_TURBO3_2ZONE).
    bool configure_hot_ring(uint32_t window_tokens, uint32_t pinned_fp16_cap = 512u);

    // Optional LastKV (`N -> 1L`) bounded consumer ring + sink + pinned-span FP16 pool for the `N - 1` consumer layers.
    // While the 1 shared Donor layer uses `k_mmap_ / v_mmap_` across `max_seq_len`, all `num_consumers` layers
    // use strictly O(1) bounded memory (`sink_tokens + 2 * chunk_size` rows) independent of context length!
    bool init_lastkv_consumers(
        uint32_t num_consumers,
        uint32_t chunk_size,
        uint32_t sink_tokens,
        uint32_t pinned_fp16_cap = 512u
    );
    bool write_lastkv_consumer_batch(
        uint32_t consumer_slot,
        uint32_t start_pos,
        uint32_t batch_m,
        const float* k_fp32,
        const float* v_fp32
    ) noexcept;
    uint32_t clamp_safe_lcp_rewind(uint32_t target_len) const noexcept;

    // Non-contiguous Pinned KV Spans `[start, end)` (0 heap allocations, sorted & auto-merged).
    bool add_pinned_span(uint32_t start, uint32_t end) noexcept;
    void clear_pinned_spans() noexcept;
    uint32_t pinned_span_count() const noexcept { return num_pinned_spans_; }
    const PinnedSpan* pinned_spans() const noexcept { return pinned_spans_; }
    bool is_pos_pinned(uint32_t pos) const noexcept;

    void clear(bool keep_pinned_prefix = true) noexcept;
    void pin_current_as_prefix() noexcept {
        pinned_len_ = cur_len_;
        pinned_rope_pos_ = rope_pos_;
        commit_prompt_tail(cur_len_);
        if (hot_mmap_ && pinned_len_ > 0) {
            promote_range_to_pinned_fp16(0u, pinned_len_);
        }
        if (cons_mmap_ && pinned_len_ > cons_sink_tokens_) {
            promote_range_to_consumer_pinned_fp16(cons_sink_tokens_, pinned_len_);
        }
        if (rec_mmap_ && rec_floats_ > 0) rec_snapshot_.assign(rec_mmap_, rec_mmap_ + rec_floats_);
        if (ple_mmap_ && ple_floats_ > 0) {
            ple_conv_snapshot_.assign(ple_mmap_, ple_mmap_ + ple_floats_);
            for (int i = 0; i < 4; ++i) ple_prev_snapshot_[i] = ple_prev_tokens_[i];
        }
    }

    // Freeze a rollback-safe prompt-tail snapshot `[max(0, prompt_len - W), prompt_len)` so long
    // `--think` / speculative rollouts (> 2*W tokens) never corrupt reusable prompt prefixes on rewind_to().
    void commit_prompt_tail(uint32_t prompt_len) noexcept;

    // Advise the OS kernel to reclaim untouched/cleared KV tail pages beyond `cur_len_`
    // back to physical RAM (iOS MADV_FREE_REUSABLE / Android MADV_DONTNEED).
    void trim_unused_pages() noexcept;

    // Async mzCache-style foreground resume hint: warm active [0..cur_len_) KV & recurrent
    // pages via MADV_WILLNEED without blocking the UI thread.
    void prefetch_active_pages() const noexcept;

    // Controlled Attention Sink + Sliding Window eviction (0 mallocs, preserves pinned_spans_ intact!):
    // Keeps [0 .. keep_prefix) and all non-contiguous `pinned_spans_`, dropping up to `drop_count` unpinned tokens.
    // Preserves monotonic `rope_pos_` for exact relative positions in the active window.
    bool evict_middle(uint32_t keep_prefix, uint32_t drop_count) noexcept;

    // O(1) rollback of sequence length and RoPE cursor (restores prompt-tail FP16 ring checkpoint if overwritten!).
    void rewind_to(uint32_t new_len, uint32_t new_rope_pos) noexcept;

    uint32_t current_rope_pos() const noexcept { return rope_pos_; }
    void set_rope_pos(uint32_t pos) noexcept { rope_pos_ = pos; }
    void advance_rope_pos(uint32_t delta) noexcept { rope_pos_ += delta; }

    // Hybrid linear-attention (Gated DeltaNet / LFM2 ShortConv) recurrent state: per recurrent layer
    // [conv_len x conv_channels] conv history followed by [ssm_elems] delta-rule state.
    bool init_recurrent(uint32_t num_rec_layers, uint32_t conv_len, uint32_t conv_channels, size_t ssm_elems);
    // Optional Qwen4 PLE (Per-Layer N-gram Engram) dilated causal conv history + predecessor token IDs.
    bool init_ple(uint32_t ple_hist_len, uint32_t ple_hc_dim, uint32_t ple_ngram_size);
    // Optional Qwen4 QSA Sparse Attention demand-paged indexer cache (512-slot raw K ring + FP16 pooled K in one mmap).
    static constexpr uint32_t kQsaRawRingCap = 512u; // power of 2: cuts 128K raw buffer by 99.6% (671 MB -> 2.5 MB)!
    static constexpr uint32_t kQuestPageSize = 16u;  // MIT Quest 16-token KV page [k_min, k_max] envelope

    bool init_qsa_indexer(uint32_t num_qsa_layers, uint32_t max_seq_len, uint32_t idx_dim, uint32_t kpool);
    float* qsa_k_raw(uint32_t qsa_slot, uint32_t pos) noexcept {
        return reinterpret_cast<float*>(qsa_mmap_ + static_cast<size_t>(qsa_slot) * qsa_raw_layer_stride_) +
               static_cast<size_t>(pos & (kQsaRawRingCap - 1u)) * qsa_idx_dim_;
    }
    const float* qsa_k_raw(uint32_t qsa_slot, uint32_t pos) const noexcept {
        return reinterpret_cast<const float*>(qsa_mmap_ + static_cast<size_t>(qsa_slot) * qsa_raw_layer_stride_) +
               static_cast<size_t>(pos & (kQsaRawRingCap - 1u)) * qsa_idx_dim_;
    }
    uint16_t* qsa_k_pool_f16(uint32_t qsa_slot, uint32_t pool_idx) noexcept {
        return reinterpret_cast<uint16_t*>(qsa_mmap_ + qsa_pool_base_off_ + static_cast<size_t>(qsa_slot) * qsa_pool_layer_stride_) +
               static_cast<size_t>(pool_idx) * qsa_idx_dim_;
    }
    const uint16_t* qsa_k_pool_f16(uint32_t qsa_slot, uint32_t pool_idx) const noexcept {
        return reinterpret_cast<const uint16_t*>(qsa_mmap_ + qsa_pool_base_off_ + static_cast<size_t>(qsa_slot) * qsa_pool_layer_stride_) +
               static_cast<size_t>(pool_idx) * qsa_idx_dim_;
    }
    uint32_t qsa_raw_ring_cap() const noexcept { return kQsaRawRingCap; }

    // Quest Training-Free Page [k_min, k_max] Bounding-Box Sparse Far-Zone Index (active under PRT_KV_QUANT_TURBO3_2ZONE)
    bool has_quest_bounds() const noexcept { return quest_mmap_ != nullptr && quest_max_pages_ > 0; }
    uint32_t quest_max_pages() const noexcept { return quest_max_pages_; }
    uint32_t quest_far_page_budget() const noexcept { return quest_far_page_budget_; }
    void set_quest_far_page_budget(uint32_t max_far_pages) noexcept { quest_far_page_budget_ = max_far_pages; }
    void rebuild_quest_all_pages() noexcept;
    uint8_t* raw_quest_mmap_base() noexcept { return quest_mmap_; }
    const uint8_t* raw_quest_mmap_base() const noexcept { return quest_mmap_; }
    size_t raw_quest_mmap_bytes() const noexcept { return quest_mmap_bytes_; }
    size_t raw_quest_layer_stride_bytes() const noexcept { return quest_layer_stride_; }
    void prepare_hot_ring_gpu_write(uint32_t start_pos, uint32_t batch_m) noexcept;
    size_t raw_hot_k_ring_offset_bytes() const noexcept { return 0; }
    size_t raw_hot_v_ring_offset_bytes() const noexcept {
        return static_cast<size_t>(num_layers_) * hot_ring_cap_ * num_kv_heads_ * head_dim_ * sizeof(uint16_t);
    }
    size_t raw_pin_k_offset_bytes() const noexcept {
        const size_t re = static_cast<size_t>(num_kv_heads_) * head_dim_;
        return 2ULL * static_cast<size_t>(num_layers_) * (hot_ring_cap_ + hot_window_) * re * sizeof(uint16_t);
    }
    size_t raw_pin_v_offset_bytes() const noexcept {
        const size_t re = static_cast<size_t>(num_kv_heads_) * head_dim_;
        return (2ULL * static_cast<size_t>(num_layers_) * (hot_ring_cap_ + hot_window_) +
                static_cast<size_t>(num_layers_) * pinned_fp16_cap_) * re * sizeof(uint16_t);
    }
    size_t raw_pos_to_pin_offset_bytes() const noexcept {
        const size_t re = static_cast<size_t>(num_kv_heads_) * head_dim_;
        return 2ULL * static_cast<size_t>(num_layers_) * (hot_ring_cap_ + hot_window_ + pinned_fp16_cap_) * re * sizeof(uint16_t);
    }
    const uint16_t* quest_page_kmin_f16(uint32_t layer_idx, uint32_t page_id, uint32_t kv_head) const noexcept {
        const uint8_t* base = quest_mmap_ + static_cast<size_t>(layer_idx) * quest_layer_stride_;
        return reinterpret_cast<const uint16_t*>(base) +
               ((static_cast<size_t>(page_id) * num_kv_heads_ + kv_head) * 2ULL) * head_dim_;
    }
    const uint16_t* quest_page_kmax_f16(uint32_t layer_idx, uint32_t page_id, uint32_t kv_head) const noexcept {
        return quest_page_kmin_f16(layer_idx, page_id, kv_head) + head_dim_;
    }
    uint8_t* raw_qsa_mmap_base() noexcept { return qsa_mmap_; }
    const uint8_t* raw_qsa_mmap_base() const noexcept { return qsa_mmap_; }
    size_t raw_qsa_total_bytes() const noexcept { return qsa_mmap_bytes_; }
    size_t raw_qsa_raw_layer_stride_bytes() const noexcept { return qsa_raw_layer_stride_; }
    size_t raw_qsa_pool_base_offset_bytes() const noexcept { return qsa_pool_base_off_; }
    size_t raw_qsa_pool_layer_stride_bytes() const noexcept { return qsa_pool_layer_stride_; }
    uint32_t qsa_num_layers() const noexcept { return qsa_num_layers_; }
    uint32_t qsa_idx_dim() const noexcept { return qsa_idx_dim_; }
    uint32_t qsa_kpool() const noexcept { return qsa_kpool_; }
    uint32_t mtp_kv_len() const noexcept { return mtp_kv_len_; }
    void set_mtp_kv_len(uint32_t len) noexcept { mtp_kv_len_ = len; }
    float* ple_conv_state() noexcept { return ple_mmap_; }
    const float* ple_conv_state() const noexcept { return ple_mmap_; }
    size_t ple_conv_floats() const noexcept { return ple_floats_; }
    size_t ple_conv_mmap_bytes() const noexcept { return ple_mmap_bytes_; }
    int32_t* ple_prev_tokens() noexcept { return ple_prev_tokens_; }
    const int32_t* ple_prev_tokens() const noexcept { return ple_prev_tokens_; }
    int32_t* ple_prev_snapshot_mut() noexcept { return ple_prev_snapshot_; }
    const int32_t* ple_prev_snapshot() const noexcept { return ple_prev_snapshot_; }
    std::vector<float>& rec_snapshot_mut() noexcept { return rec_snapshot_; }
    const std::vector<float>& rec_snapshot() const noexcept { return rec_snapshot_; }
    std::vector<float>& ple_conv_snapshot_mut() noexcept { return ple_conv_snapshot_; }
    const std::vector<float>& ple_conv_snapshot() const noexcept { return ple_conv_snapshot_; }
    uint32_t ple_n_prev() const noexcept { return ple_n_prev_; }
    uint32_t ple_hist_len() const noexcept { return ple_hist_len_; }
    uint32_t ple_hc_dim() const noexcept { return ple_hc_dim_; }
    uint32_t num_recurrent_layers() const noexcept { return num_rec_layers_; }
    float* conv_state(uint32_t rec_idx) noexcept {
        return rec_mmap_ + static_cast<size_t>(rec_idx) * rec_stride_;
    }
    float* ssm_state(uint32_t rec_idx) noexcept {
        return rec_mmap_ + static_cast<size_t>(rec_idx) * rec_stride_ + conv_elems_;
    }
    float* recurrent_data() noexcept { return rec_mmap_; }
    const float* recurrent_data() const noexcept { return rec_mmap_; }
    size_t recurrent_floats() const noexcept { return rec_floats_; }
    size_t recurrent_bytes() const noexcept { return rec_floats_ * sizeof(float); }
    size_t recurrent_mmap_bytes() const noexcept { return rec_mmap_bytes_; }
    size_t recurrent_conv_elems() const noexcept { return conv_elems_; }
    size_t recurrent_layer_stride() const noexcept { return rec_stride_; }

    // Raw zero-copy mmap accessors for Apple Silicon Unified Memory Metal binding (0 extra dirty RAM)
    uint8_t* raw_kv_mmap_base() noexcept { return k_mmap_; }
    const uint8_t* raw_kv_mmap_base() const noexcept { return k_mmap_; }
    uint8_t* raw_v_mmap_base() noexcept { return v_mmap_; }
    const uint8_t* raw_v_mmap_base() const noexcept { return v_mmap_; }
    size_t raw_kv_total_bytes() const noexcept { return total_reserved_bytes_; }
    size_t raw_kv_half_bytes() const noexcept { return half_mmap_bytes_; } // byte offset of V section from k_mmap_
    size_t raw_kv_layer_stride_bytes() const noexcept { return layer_stride_bytes_; }
    size_t raw_v_layer_stride_bytes() const noexcept { return v_layer_stride_bytes_; }
    size_t raw_kv_token_row_bytes() const noexcept { return token_row_bytes_; }
    size_t raw_v_token_row_bytes() const noexcept { return v_token_row_bytes_; }

    uint32_t current_len() const noexcept { return cur_len_; }
    uint32_t high_water_len() const noexcept { return high_water_len_; }
    uint32_t pinned_len() const noexcept { return pinned_len_; }
    uint32_t pinned_rope_pos() const noexcept { return pinned_rope_pos_; }
    uint32_t max_seq_len() const noexcept { return max_seq_len_; }
    void restore_snapshot_cursors(
        uint32_t cur_len, uint32_t pinned_len, uint32_t rope_pos,
        uint32_t pinned_rope_pos, uint32_t mtp_kv_len, uint64_t total_evicted
    ) noexcept {
        cur_len_ = cur_len;
        if (cur_len_ > high_water_len_) high_water_len_ = cur_len_;
        pinned_len_ = pinned_len;
        rope_pos_ = rope_pos;
        pinned_rope_pos_ = pinned_rope_pos;
        mtp_kv_len_ = mtp_kv_len;
        total_evicted_tokens_ = total_evicted;
    }
    uint32_t num_layers() const noexcept { return num_layers_; }
    uint32_t num_kv_heads() const noexcept { return num_kv_heads_; }
    uint32_t head_dim() const noexcept { return head_dim_; }
    uint32_t blocks_per_head() const noexcept { return blocks_per_head_; }
    uint64_t total_evicted_tokens() const noexcept { return total_evicted_tokens_; }
    prt_kv_quant_t kv_quant() const noexcept { return kv_quant_; }
    bool is_q4_kv() const noexcept { return kv_quant_ == PRT_KV_QUANT_Q4_0; }
    bool is_turbo3_kv() const noexcept { return kv_quant_ == PRT_KV_QUANT_TURBO3; }
    bool is_turbo3_2zone_kv() const noexcept { return kv_quant_ == PRT_KV_QUANT_TURBO3_2ZONE; }
    bool is_k8v3_kv() const noexcept { return kv_quant_ == PRT_KV_QUANT_K8V3; }
    bool is_lastkv_mode() const noexcept { return lastkv_mode_; }
    uint32_t lastkv_num_consumers() const noexcept { return cons_num_layers_; }
    uint32_t lastkv_chunk_size() const noexcept { return cons_chunk_size_; }
    uint32_t lastkv_sink_tokens() const noexcept { return cons_sink_tokens_; }
    uint32_t lastkv_ring_capacity() const noexcept { return cons_ring_cap_; }
    uint32_t lastkv_pin_capacity() const noexcept { return cons_pin_cap_; }
    uint32_t lastkv_pin_used() const noexcept { return cons_pin_used_; }
    uint32_t lastkv_valid_floor() const noexcept { return cons_valid_floor_; }
    uint32_t lastkv_max_written_end() const noexcept { return cons_max_written_end_; }
    uint32_t lastkv_ckpt_end() const noexcept { return cons_ckpt_end_; }
    uint32_t lastkv_ckpt_len() const noexcept { return cons_ckpt_len_; }
    uint16_t* raw_cons_k_sink(uint32_t c) noexcept {
        return cons_k_sink_ + static_cast<size_t>(c) * cons_sink_tokens_ * num_kv_heads_ * head_dim_;
    }
    const uint16_t* raw_cons_k_sink(uint32_t c) const noexcept {
        return cons_k_sink_ + static_cast<size_t>(c) * cons_sink_tokens_ * num_kv_heads_ * head_dim_;
    }
    uint16_t* raw_cons_v_sink(uint32_t c) noexcept {
        return cons_v_sink_ + static_cast<size_t>(c) * cons_sink_tokens_ * num_kv_heads_ * head_dim_;
    }
    const uint16_t* raw_cons_v_sink(uint32_t c) const noexcept {
        return cons_v_sink_ + static_cast<size_t>(c) * cons_sink_tokens_ * num_kv_heads_ * head_dim_;
    }
    uint16_t* raw_cons_k_ring(uint32_t c) noexcept {
        return cons_k_ring_ + static_cast<size_t>(c) * cons_ring_cap_ * num_kv_heads_ * head_dim_;
    }
    const uint16_t* raw_cons_k_ring(uint32_t c) const noexcept {
        return cons_k_ring_ + static_cast<size_t>(c) * cons_ring_cap_ * num_kv_heads_ * head_dim_;
    }
    uint16_t* raw_cons_v_ring(uint32_t c) noexcept {
        return cons_v_ring_ + static_cast<size_t>(c) * cons_ring_cap_ * num_kv_heads_ * head_dim_;
    }
    const uint16_t* raw_cons_v_ring(uint32_t c) const noexcept {
        return cons_v_ring_ + static_cast<size_t>(c) * cons_ring_cap_ * num_kv_heads_ * head_dim_;
    }
    uint16_t* raw_cons_k_ckpt(uint32_t c) noexcept {
        return cons_k_ckpt_ + static_cast<size_t>(c) * cons_chunk_size_ * num_kv_heads_ * head_dim_;
    }
    const uint16_t* raw_cons_k_ckpt(uint32_t c) const noexcept {
        return cons_k_ckpt_ + static_cast<size_t>(c) * cons_chunk_size_ * num_kv_heads_ * head_dim_;
    }
    uint16_t* raw_cons_v_ckpt(uint32_t c) noexcept {
        return cons_v_ckpt_ + static_cast<size_t>(c) * cons_chunk_size_ * num_kv_heads_ * head_dim_;
    }
    const uint16_t* raw_cons_v_ckpt(uint32_t c) const noexcept {
        return cons_v_ckpt_ + static_cast<size_t>(c) * cons_chunk_size_ * num_kv_heads_ * head_dim_;
    }
    uint16_t* raw_cons_k_pin(uint32_t c) noexcept {
        return cons_k_pin_ + static_cast<size_t>(c) * cons_pin_cap_ * num_kv_heads_ * head_dim_;
    }
    const uint16_t* raw_cons_k_pin(uint32_t c) const noexcept {
        return cons_k_pin_ + static_cast<size_t>(c) * cons_pin_cap_ * num_kv_heads_ * head_dim_;
    }
    uint16_t* raw_cons_v_pin(uint32_t c) noexcept {
        return cons_v_pin_ + static_cast<size_t>(c) * cons_pin_cap_ * num_kv_heads_ * head_dim_;
    }
    const uint16_t* raw_cons_v_pin(uint32_t c) const noexcept {
        return cons_v_pin_ + static_cast<size_t>(c) * cons_pin_cap_ * num_kv_heads_ * head_dim_;
    }
    int16_t* raw_cons_pos_to_pin() noexcept { return cons_pos_to_pin_; }
    const int16_t* raw_cons_pos_to_pin() const noexcept { return cons_pos_to_pin_; }
    uint8_t* raw_cons_mmap_base() noexcept { return cons_mmap_; }
    const uint8_t* raw_cons_mmap_base() const noexcept { return cons_mmap_; }
    size_t raw_cons_mmap_bytes() const noexcept { return cons_mmap_bytes_; }
    size_t raw_cons_k_sink_off(uint32_t c) const noexcept { return static_cast<size_t>(reinterpret_cast<const uint8_t*>(raw_cons_k_sink(c)) - cons_mmap_); }
    size_t raw_cons_v_sink_off(uint32_t c) const noexcept { return static_cast<size_t>(reinterpret_cast<const uint8_t*>(raw_cons_v_sink(c)) - cons_mmap_); }
    size_t raw_cons_k_ring_off(uint32_t c) const noexcept { return static_cast<size_t>(reinterpret_cast<const uint8_t*>(raw_cons_k_ring(c)) - cons_mmap_); }
    size_t raw_cons_v_ring_off(uint32_t c) const noexcept { return static_cast<size_t>(reinterpret_cast<const uint8_t*>(raw_cons_v_ring(c)) - cons_mmap_); }
    size_t raw_cons_k_pin_off(uint32_t c) const noexcept { return static_cast<size_t>(reinterpret_cast<const uint8_t*>(raw_cons_k_pin(c)) - cons_mmap_); }
    size_t raw_cons_v_pin_off(uint32_t c) const noexcept { return static_cast<size_t>(reinterpret_cast<const uint8_t*>(raw_cons_v_pin(c)) - cons_mmap_); }
    size_t raw_cons_pos_to_pin_off() const noexcept { return static_cast<size_t>(reinterpret_cast<const uint8_t*>(cons_pos_to_pin_) - cons_mmap_); }
    void prepare_lastkv_consumer_gpu_write(uint32_t start_pos, uint32_t batch_m) noexcept;
    void restore_lastkv_consumer_cursors(
        uint32_t valid_floor, uint32_t max_written_end,
        uint32_t ckpt_end, uint32_t ckpt_len, uint32_t pin_used
    ) noexcept {
        cons_valid_floor_ = valid_floor;
        cons_max_written_end_ = max_written_end;
        cons_ckpt_end_ = ckpt_end;
        cons_ckpt_len_ = ckpt_len;
        cons_pin_used_ = pin_used;
    }

    inline bool has_consumer_cached_fp16(uint32_t pos) const noexcept {
        if (!cons_mmap_ || pos >= max_seq_len_) return false;
        if (pos < cons_sink_tokens_ && pos < cons_max_written_end_) return true;
        if (cons_pos_to_pin_ && cons_pos_to_pin_[pos] >= 0) return true;
        return pos >= cons_valid_floor_ && pos < cons_max_written_end_;
    }

    inline const uint16_t* consumer_k_fp16(uint32_t consumer_slot, uint32_t pos, uint32_t kv_head) const noexcept {
        const size_t row_elems = static_cast<size_t>(num_kv_heads_) * head_dim_;
        const size_t h_off = static_cast<size_t>(kv_head) * head_dim_;
        if (pos < cons_sink_tokens_) {
            return cons_k_sink_ + (static_cast<size_t>(consumer_slot) * cons_sink_tokens_ + pos) * row_elems + h_off;
        }
        const int16_t pslot = cons_pos_to_pin_ ? cons_pos_to_pin_[pos] : static_cast<int16_t>(-1);
        if (pslot >= 0) {
            return cons_k_pin_ + (static_cast<size_t>(consumer_slot) * cons_pin_cap_ + static_cast<size_t>(pslot)) * row_elems + h_off;
        }
        const uint32_t rslot = pos % cons_ring_cap_;
        return cons_k_ring_ + (static_cast<size_t>(consumer_slot) * cons_ring_cap_ + rslot) * row_elems + h_off;
    }

    inline const uint16_t* consumer_v_fp16(uint32_t consumer_slot, uint32_t pos, uint32_t kv_head) const noexcept {
        const size_t row_elems = static_cast<size_t>(num_kv_heads_) * head_dim_;
        const size_t h_off = static_cast<size_t>(kv_head) * head_dim_;
        if (pos < cons_sink_tokens_) {
            return cons_v_sink_ + (static_cast<size_t>(consumer_slot) * cons_sink_tokens_ + pos) * row_elems + h_off;
        }
        const int16_t pslot = cons_pos_to_pin_ ? cons_pos_to_pin_[pos] : static_cast<int16_t>(-1);
        if (pslot >= 0) {
            return cons_v_pin_ + (static_cast<size_t>(consumer_slot) * cons_pin_cap_ + static_cast<size_t>(pslot)) * row_elems + h_off;
        }
        const uint32_t rslot = pos % cons_ring_cap_;
        return cons_v_ring_ + (static_cast<size_t>(consumer_slot) * cons_ring_cap_ + rslot) * row_elems + h_off;
    }
    bool has_hot_ring() const noexcept { return hot_mmap_ != nullptr && hot_window_ > 0; }
    uint32_t hot_window_tokens() const noexcept { return hot_window_; }
    uint32_t hot_ring_capacity() const noexcept { return hot_ring_cap_; }
    uint32_t pinned_fp16_capacity() const noexcept { return pinned_fp16_cap_; }
    uint32_t pinned_fp16_used() const noexcept { return pinned_fp16_used_; }
    uint32_t hot_valid_floor() const noexcept { return hot_valid_floor_; }
    uint32_t hot_max_written_end() const noexcept { return hot_max_written_end_; }
    uint32_t hot_ckpt_end() const noexcept { return hot_ckpt_end_; }
    uint32_t hot_ckpt_len() const noexcept { return hot_ckpt_len_; }
    uint8_t* raw_hot_mmap_base() noexcept { return hot_mmap_; }
    const uint8_t* raw_hot_mmap_base() const noexcept { return hot_mmap_; }
    size_t raw_hot_mmap_bytes() const noexcept { return hot_mmap_bytes_; }
    size_t raw_hot_payload_bytes() const noexcept { return hot_payload_bytes_; }
    int16_t* raw_pos_to_pin() noexcept { return pos_to_pin_slot_; }
    const int16_t* raw_pos_to_pin() const noexcept { return pos_to_pin_slot_; }
    uint16_t* raw_hot_k_ring_layer(uint32_t l) noexcept {
        return hot_k_ring_ + static_cast<size_t>(l) * hot_ring_cap_ * num_kv_heads_ * head_dim_;
    }
    const uint16_t* raw_hot_k_ring_layer(uint32_t l) const noexcept {
        return hot_k_ring_ + static_cast<size_t>(l) * hot_ring_cap_ * num_kv_heads_ * head_dim_;
    }
    uint16_t* raw_hot_v_ring_layer(uint32_t l) noexcept {
        return hot_v_ring_ + static_cast<size_t>(l) * hot_ring_cap_ * num_kv_heads_ * head_dim_;
    }
    const uint16_t* raw_hot_v_ring_layer(uint32_t l) const noexcept {
        return hot_v_ring_ + static_cast<size_t>(l) * hot_ring_cap_ * num_kv_heads_ * head_dim_;
    }
    uint16_t* raw_pin_k_layer(uint32_t l) noexcept {
        return pin_k_fp16_ + static_cast<size_t>(l) * pinned_fp16_cap_ * num_kv_heads_ * head_dim_;
    }
    const uint16_t* raw_pin_k_layer(uint32_t l) const noexcept {
        return pin_k_fp16_ + static_cast<size_t>(l) * pinned_fp16_cap_ * num_kv_heads_ * head_dim_;
    }
    uint16_t* raw_pin_v_layer(uint32_t l) noexcept {
        return pin_v_fp16_ + static_cast<size_t>(l) * pinned_fp16_cap_ * num_kv_heads_ * head_dim_;
    }
    const uint16_t* raw_pin_v_layer(uint32_t l) const noexcept {
        return pin_v_fp16_ + static_cast<size_t>(l) * pinned_fp16_cap_ * num_kv_heads_ * head_dim_;
    }
    void restore_hot_ring_cursors(
        uint32_t valid_floor, uint32_t max_written_end,
        uint32_t ckpt_end, uint32_t ckpt_len, uint32_t pin_used
    ) noexcept {
        hot_valid_floor_ = valid_floor;
        hot_max_written_end_ = max_written_end;
        hot_ckpt_end_ = ckpt_end;
        hot_ckpt_len_ = ckpt_len;
        pinned_fp16_used_ = pin_used;
    }
    void restore_pinned_spans(const PinnedSpan* spans, uint32_t count) noexcept {
        num_pinned_spans_ = std::min<uint32_t>(count, kMaxPinnedSpans);
        for (uint32_t i = 0; i < num_pinned_spans_; ++i) pinned_spans_[i] = spans[i];
    }

    inline bool is_hot_ring_pos_valid(uint32_t pos) const noexcept {
        return hot_mmap_ != nullptr && pos >= hot_valid_floor_ && pos < hot_max_written_end_;
    }

    inline bool has_exact_fp16_kv(uint32_t pos, uint32_t query_pos) const noexcept {
        if (!hot_mmap_ || pos >= max_seq_len_) return false;
        if (pos_to_pin_slot_[pos] >= 0) return true;
        const uint32_t causal_len = query_pos + 1u;
        const uint32_t win_start = (causal_len > hot_window_) ? (causal_len - hot_window_) : 0u;
        return (pos >= win_start) && is_hot_ring_pos_valid(pos);
    }

    inline const uint16_t* exact_k_fp16(uint32_t layer_idx, uint32_t pos, uint32_t /*query_pos*/, uint32_t kv_head) const noexcept {
        const size_t row_elems = static_cast<size_t>(num_kv_heads_) * head_dim_;
        const int16_t pslot = pos_to_pin_slot_[pos];
        if (pslot >= 0) {
            return pin_k_fp16_ + (static_cast<size_t>(layer_idx) * pinned_fp16_cap_ + static_cast<size_t>(pslot)) * row_elems +
                   static_cast<size_t>(kv_head) * head_dim_;
        }
        const uint32_t rslot = pos % hot_ring_cap_;
        return hot_k_ring_ + (static_cast<size_t>(layer_idx) * hot_ring_cap_ + rslot) * row_elems +
               static_cast<size_t>(kv_head) * head_dim_;
    }

    inline const uint16_t* exact_v_fp16(uint32_t layer_idx, uint32_t pos, uint32_t /*query_pos*/, uint32_t kv_head) const noexcept {
        const size_t row_elems = static_cast<size_t>(num_kv_heads_) * head_dim_;
        const int16_t pslot = pos_to_pin_slot_[pos];
        if (pslot >= 0) {
            return pin_v_fp16_ + (static_cast<size_t>(layer_idx) * pinned_fp16_cap_ + static_cast<size_t>(pslot)) * row_elems +
                   static_cast<size_t>(kv_head) * head_dim_;
        }
        const uint32_t rslot = pos % hot_ring_cap_;
        return hot_v_ring_ + (static_cast<size_t>(layer_idx) * hot_ring_cap_ + rslot) * row_elems +
               static_cast<size_t>(kv_head) * head_dim_;
    }

    size_t reserved_bytes() const noexcept {
        return total_reserved_bytes_ + recurrent_bytes() + ple_mmap_bytes_ +
               hot_mmap_bytes_ + cons_mmap_bytes_ + qsa_mmap_bytes_ + quest_mmap_bytes_;
    }
    size_t committed_bytes() const noexcept;
    size_t resident_bytes() const noexcept;
    size_t allocated_bytes() const noexcept { return resident_bytes(); }

    // Write K & V vectors for positions [start_pos .. start_pos + batch_m - 1]
    // Input layout: [batch_m, num_kv_heads, head_dim]
    bool write_kv_batch(
        uint32_t layer_idx,
        uint32_t start_pos,
        uint32_t batch_m,
        const float* k_fp32,
        const float* v_fp32
    ) noexcept;

    void advance_seq_len(uint32_t new_len) noexcept {
        if (new_len <= max_seq_len_) {
            cur_len_ = new_len;
            if (cur_len_ > high_water_len_) high_water_len_ = cur_len_;
        }
    }

    const BlockQ8_0* k_blocks(uint32_t layer_idx, uint32_t pos, uint32_t kv_head) const noexcept {
        const uint8_t* base = k_mmap_ + static_cast<size_t>(layer_idx) * layer_stride_bytes_;
        const size_t blk_off = (static_cast<size_t>(pos) * num_kv_heads_ + kv_head) * blocks_per_head_;
        return reinterpret_cast<const BlockQ8_0*>(base) + blk_off;
    }

    const BlockQ8_0* v_blocks(uint32_t layer_idx, uint32_t pos, uint32_t kv_head) const noexcept {
        const uint8_t* base = v_mmap_ + static_cast<size_t>(layer_idx) * v_layer_stride_bytes_;
        const size_t blk_off = (static_cast<size_t>(pos) * num_kv_heads_ + kv_head) * blocks_per_head_;
        return reinterpret_cast<const BlockQ8_0*>(base) + blk_off;
    }

    const BlockQ4_0* k_blocks_q4(uint32_t layer_idx, uint32_t pos, uint32_t kv_head) const noexcept {
        const uint8_t* base = k_mmap_ + static_cast<size_t>(layer_idx) * layer_stride_bytes_;
        const size_t blk_off = (static_cast<size_t>(pos) * num_kv_heads_ + kv_head) * blocks_per_head_;
        return reinterpret_cast<const BlockQ4_0*>(base) + blk_off;
    }

    const BlockQ4_0* v_blocks_q4(uint32_t layer_idx, uint32_t pos, uint32_t kv_head) const noexcept {
        const uint8_t* base = v_mmap_ + static_cast<size_t>(layer_idx) * v_layer_stride_bytes_;
        const size_t blk_off = (static_cast<size_t>(pos) * num_kv_heads_ + kv_head) * blocks_per_head_;
        return reinterpret_cast<const BlockQ4_0*>(base) + blk_off;
    }

    const BlockTurbo3* k_blocks_turbo3(uint32_t layer_idx, uint32_t pos, uint32_t kv_head) const noexcept {
        const uint8_t* base = k_mmap_ + static_cast<size_t>(layer_idx) * layer_stride_bytes_;
        const size_t blk_off = (static_cast<size_t>(pos) * num_kv_heads_ + kv_head) * blocks_per_head_;
        return reinterpret_cast<const BlockTurbo3*>(base) + blk_off;
    }

    const BlockTurbo3* v_blocks_turbo3(uint32_t layer_idx, uint32_t pos, uint32_t kv_head) const noexcept {
        const uint8_t* base = v_mmap_ + static_cast<size_t>(layer_idx) * v_layer_stride_bytes_;
        const size_t blk_off = (static_cast<size_t>(pos) * num_kv_heads_ + kv_head) * blocks_per_head_;
        return reinterpret_cast<const BlockTurbo3*>(base) + blk_off;
    }

private:
    void release_mmap() noexcept;
    void release_rec_mmap() noexcept;
    void release_ple_mmap() noexcept;
    void release_qsa_mmap() noexcept;
    void release_hot_mmap() noexcept;
    void release_cons_mmap() noexcept;
    void release_quest_mmap() noexcept;
    bool init_quest_mmap() noexcept;
    void update_quest_token_from_turbo3(uint32_t layer_idx, uint32_t pos, uint32_t kv_head, bool reset_slot) noexcept;
    void promote_range_to_pinned_fp16(uint32_t start, uint32_t end) noexcept;
    void promote_range_to_consumer_pinned_fp16(uint32_t start, uint32_t end) noexcept;

    uint32_t num_layers_ = 0;
    uint32_t max_seq_len_ = 0;
    uint32_t num_kv_heads_ = 0;
    uint32_t head_dim_ = 0;
    uint32_t blocks_per_head_ = 0;
    uint32_t cur_len_ = 0;
    uint32_t high_water_len_ = 0;
    uint32_t pinned_len_ = 0;
    uint32_t rope_pos_ = 0;
    uint32_t pinned_rope_pos_ = 0;
    uint64_t total_evicted_tokens_ = 0;
    prt_kv_quant_t kv_quant_ = PRT_KV_QUANT_Q8_0;

    size_t page_size_ = 16384;
    size_t token_row_bytes_ = 0;       // bytes per token position within one K layer
    size_t v_token_row_bytes_ = 0;     // bytes per token position within one V layer
    size_t layer_stride_bytes_ = 0;    // page-aligned stride between K layers
    size_t v_layer_stride_bytes_ = 0;  // page-aligned stride between V layers
    size_t half_mmap_bytes_ = 0;       // total K section bytes (v_mmap_ = k_mmap_ + half_mmap_bytes_)
    size_t v_mmap_bytes_ = 0;          // total V section bytes
    size_t total_reserved_bytes_ = 0;
    uint8_t* k_mmap_ = nullptr;
    uint8_t* v_mmap_ = nullptr;

    uint32_t num_rec_layers_ = 0;
    size_t conv_elems_ = 0;
    size_t rec_stride_ = 0;
    size_t rec_floats_ = 0;
    size_t rec_mmap_bytes_ = 0;
    float* rec_mmap_ = nullptr;
    std::vector<float> rec_snapshot_;

    uint32_t ple_hist_len_ = 0;
    uint32_t ple_hc_dim_ = 0;
    uint32_t ple_n_prev_ = 0;
    int32_t ple_prev_tokens_[4] = {-1, -1, -1, -1};
    int32_t ple_prev_snapshot_[4] = {-1, -1, -1, -1};
    size_t ple_floats_ = 0;
    size_t ple_mmap_bytes_ = 0;
    float* ple_mmap_ = nullptr;
    std::vector<float> ple_conv_snapshot_;

    uint32_t qsa_num_layers_ = 0;
    uint32_t qsa_idx_dim_ = 0;
    uint32_t qsa_kpool_ = 0;
    size_t qsa_raw_layer_stride_ = 0;
    size_t qsa_pool_layer_stride_ = 0;
    size_t qsa_pool_base_off_ = 0;
    size_t qsa_mmap_bytes_ = 0;
    uint8_t* qsa_mmap_ = nullptr;
    uint32_t mtp_kv_len_ = 0;

    PinnedSpan pinned_spans_[kMaxPinnedSpans] {};
    uint32_t num_pinned_spans_ = 0;

    uint32_t hot_window_ = 0;
    uint32_t hot_ring_cap_ = 0;
    uint32_t pinned_fp16_cap_ = 0;
    uint32_t pinned_fp16_used_ = 0;
    uint32_t hot_valid_floor_ = 0;
    uint32_t hot_max_written_end_ = 0;
    uint32_t hot_ckpt_end_ = 0;
    uint32_t hot_ckpt_len_ = 0;
    size_t hot_payload_bytes_ = 0;
    size_t hot_mmap_bytes_ = 0;
    uint8_t* hot_mmap_ = nullptr;
    uint16_t* hot_k_ring_ = nullptr;
    uint16_t* hot_v_ring_ = nullptr;
    uint16_t* hot_k_ckpt_ = nullptr;
    uint16_t* hot_v_ckpt_ = nullptr;
    uint16_t* pin_k_fp16_ = nullptr;
    uint16_t* pin_v_fp16_ = nullptr;
    int16_t* pos_to_pin_slot_ = nullptr;

    bool lastkv_mode_ = false;
    uint32_t cons_num_layers_ = 0;
    uint32_t cons_chunk_size_ = 0;
    uint32_t cons_sink_tokens_ = 0;
    uint32_t cons_ring_cap_ = 0;
    uint32_t cons_pin_cap_ = 0;
    uint32_t cons_pin_used_ = 0;
    uint32_t cons_valid_floor_ = 0;
    uint32_t cons_max_written_end_ = 0;
    uint32_t cons_ckpt_end_ = 0;
    uint32_t cons_ckpt_len_ = 0;
    size_t cons_mmap_bytes_ = 0;
    uint8_t* cons_mmap_ = nullptr;
    uint16_t* cons_k_sink_ = nullptr;
    uint16_t* cons_v_sink_ = nullptr;
    uint16_t* cons_k_ring_ = nullptr;
    uint16_t* cons_v_ring_ = nullptr;
    uint16_t* cons_k_ckpt_ = nullptr;
    uint16_t* cons_v_ckpt_ = nullptr;
    uint16_t* cons_k_pin_ = nullptr;
    uint16_t* cons_v_pin_ = nullptr;
    int16_t* cons_pos_to_pin_ = nullptr;

    uint32_t quest_max_pages_ = 0;
    uint32_t quest_far_page_budget_ = 256u; // 256 * 16 = 4096 Far-Zone tokens default (0 pruning < 4.5K, fast 16K-128K!)
    size_t quest_layer_stride_ = 0;
    size_t quest_mmap_bytes_ = 0;
    uint8_t* quest_mmap_ = nullptr;
};

} // namespace pocketrt
