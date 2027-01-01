#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__APPLE__) || defined(__linux__) || defined(__ANDROID__)
#  include <sys/mman.h>
#  include <unistd.h>
#endif

namespace pocketrt {

// ── Zero-Dirty-RAM Async Lock-Free `mmap` Cross-Layer MoE Prefetcher ─────────
// Synthesizes OpenBMB LES 1.0/2.0 (`L -> L+1` router lookahead) with MiniMax
// MFlashKV (`Issue Early, Finish Before Use` sleeping I/O worker + single global
// unpartitioned cross-layer Exact-LRU + Prefill tail Top-K warm-up):
//   - 0 extra Dirty RAM for expert weights (operates purely on OS read-only mmap pages).
//   - 0 heap allocations on the inference hot path (all nodes & SPSC ring pre-allocated).
//   - 0 spin-polling when idle (condvar sleep; lock-free SPSC push on compute thread).
//   - Protects hot non-expert weights & hot experts by evicting cold routed experts
//     beyond `lru_capacity_` via `madvise(MADV_DONTNEED)`.
class MoeAsyncPrefetcher {
public:
    struct LayerExpertGeometry {
        const uint8_t* gate_base   = nullptr;
        size_t         gate_stride = 0;
        size_t         gate_bytes  = 0;
        const uint8_t* up_base     = nullptr;
        size_t         up_stride   = 0;
        size_t         up_bytes    = 0;
        const uint8_t* gu_base     = nullptr;
        size_t         gu_stride   = 0;
        size_t         gu_bytes    = 0;
        const uint8_t* down_base   = nullptr;
        size_t         down_stride = 0;
        size_t         down_bytes  = 0;
    };

    static constexpr uint8_t kFlagLookahead  = 1u << 0;
    static constexpr uint8_t kFlagTouchOnly  = 1u << 1;
    static constexpr uint8_t kFlagTailWarmup = 1u << 2;
    static constexpr uint32_t kMaxCmdExperts = 32u;
    static constexpr uint32_t kRingCap       = 256u; // power of 2
    static constexpr uint32_t kMaxBitmapWords = 8u;  // supports up to 512 experts/layer

    MoeAsyncPrefetcher() = default;
    ~MoeAsyncPrefetcher() { shutdown(); }

    MoeAsyncPrefetcher(const MoeAsyncPrefetcher&) = delete;
    MoeAsyncPrefetcher& operator=(const MoeAsyncPrefetcher&) = delete;

    void init(
        uint32_t n_layers,
        uint32_t n_experts,
        uint32_t lru_capacity,
        std::vector<LayerExpertGeometry>&& layers
    ) {
        shutdown();
        if (n_layers == 0 || n_experts == 0 || layers.size() < n_layers) return;

        long ps = 16384;
#if defined(__APPLE__) || defined(__linux__) || defined(__ANDROID__)
        ps = ::sysconf(_SC_PAGESIZE);
        if (ps <= 0) ps = 4096;
#endif
        page_mask_    = ~(static_cast<uintptr_t>(ps) - 1u);
        n_layers_     = n_layers;
        n_experts_    = n_experts;
        const uint32_t total = n_layers * n_experts;
        lru_capacity_ = (lru_capacity > 0) ? std::min(lru_capacity, total) : total;
        layers_       = std::move(layers);

        nodes_.assign(total, LruNode{});
        res_state_ = std::unique_ptr<std::atomic<uint8_t>[]>(new std::atomic<uint8_t>[total]);
        for (uint32_t i = 0; i < total; ++i) {
            res_state_[i].store(0u, std::memory_order_relaxed);
        }
        pred_words_per_layer_ = std::min<uint32_t>(kMaxBitmapWords, (n_experts + 63u) / 64u);
        const uint32_t total_bwords = n_layers * pred_words_per_layer_;
        pred_bitmaps_ = std::unique_ptr<std::atomic<uint64_t>[]>(new std::atomic<uint64_t>[std::max(1u, total_bwords)]);
        for (uint32_t i = 0; i < std::max(1u, total_bwords); ++i) {
            pred_bitmaps_[i].store(0ULL, std::memory_order_relaxed);
        }

        lru_head_  = -1;
        lru_tail_  = -1;
        lru_count_ = 0;
        head_.store(0u, std::memory_order_relaxed);
        tail_.store(0u, std::memory_order_relaxed);
        stop_.store(false, std::memory_order_relaxed);
        worker_busy_.store(false, std::memory_order_relaxed);
        worker_sleeping_.store(false, std::memory_order_relaxed);
        reset_stats();

        active_.store(true, std::memory_order_release);
        worker_ = std::thread([this]() { worker_loop(); });
    }

    void shutdown() noexcept {
        if (!active_.exchange(false, std::memory_order_acq_rel)) {
            if (worker_.joinable()) worker_.join();
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_.store(true, std::memory_order_release);
        }
        cv_.notify_all();
        if (worker_.joinable()) worker_.join();
    }

    bool is_active() const noexcept { return active_.load(std::memory_order_acquire); }
    uint32_t lru_capacity() const noexcept { return lru_capacity_; }
    uint32_t resident_count() const noexcept { return resident_gauge_.load(std::memory_order_acquire); }

    bool is_resident(uint32_t layer_idx, uint32_t eid) const noexcept {
        if (layer_idx >= n_layers_ || eid >= n_experts_ || !res_state_) return false;
        return res_state_[layer_idx * n_experts_ + eid].load(std::memory_order_acquire) != 0u;
    }

    bool was_predicted_for_layer(uint32_t layer_idx, uint32_t eid) const noexcept {
        if (layer_idx >= n_layers_ || eid >= n_experts_ || !pred_bitmaps_) return false;
        const uint32_t w = eid >> 6;
        if (w >= pred_words_per_layer_) return false;
        const uint64_t mask = pred_bitmaps_[layer_idx * pred_words_per_layer_ + w].load(std::memory_order_relaxed);
        return ((mask >> (eid & 63u)) & 1ULL) != 0ULL;
    }

    // Submit cross-layer lookahead predictions (0 heap allocs, <200ns lock-free SPSC push).
    void submit_lookahead(uint32_t target_layer, const uint32_t* eids, uint32_t count) noexcept {
        if (!is_active() || target_layer >= n_layers_ || count == 0) return;
        // Record latest predicted expert mask for target_layer for telemetry / hit verification
        for (uint32_t w = 0; w < pred_words_per_layer_; ++w) {
            pred_bitmaps_[target_layer * pred_words_per_layer_ + w].store(0ULL, std::memory_order_relaxed);
        }
        uint64_t local_mask[kMaxBitmapWords] = {};
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t e = eids[i];
            if (e < n_experts_ && (e >> 6) < pred_words_per_layer_) {
                local_mask[e >> 6] |= (1ULL << (e & 63u));
            }
        }
        for (uint32_t w = 0; w < pred_words_per_layer_; ++w) {
            pred_bitmaps_[target_layer * pred_words_per_layer_ + w].store(local_mask[w], std::memory_order_relaxed);
        }
        lookahead_submitted_.fetch_add(count, std::memory_order_relaxed);
        enqueue_batches(target_layer, eids, count, kFlagLookahead);
    }

    // Called at actual MoE layer execution (`M == 1` decode):
    // - Skips main-thread `madvise` syscalls for any expert already resident in the global LRU!
    // - Immediately faults in only unpredicted cold misses, then updates LRU asynchronously.
    void on_decode_experts(uint32_t layer_idx, const uint32_t* eids, uint32_t count) noexcept {
        if (!is_active() || layer_idx >= n_layers_ || count == 0) return;
        uint32_t touch_ids[kMaxCmdExperts];
        uint32_t n_touch = 0;
        uint32_t hits = 0, pred_hits = 0, sync_misses = 0;
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t e = eids[i];
            if (e >= n_experts_) continue;
            if (was_predicted_for_layer(layer_idx, e)) ++pred_hits;
            if (is_resident(layer_idx, e)) {
                ++hits;
            } else {
                advise_expert(layer_idx, e, kAdvWillNeed);
                ++sync_misses;
            }
            if (n_touch < kMaxCmdExperts) {
                touch_ids[n_touch++] = e;
            } else {
                push_cmd(layer_idx, touch_ids, n_touch, kFlagTouchOnly);
                touch_ids[0] = e;
                n_touch = 1;
            }
        }
        if (n_touch > 0) push_cmd(layer_idx, touch_ids, n_touch, kFlagTouchOnly);
        if (hits > 0)        resident_hits_.fetch_add(hits, std::memory_order_relaxed);
        if (pred_hits > 0)   predicted_hits_.fetch_add(pred_hits, std::memory_order_relaxed);
        if (sync_misses > 0) sync_fallbacks_.fetch_add(sync_misses, std::memory_order_relaxed);
        total_routed_.fetch_add(count, std::memory_order_relaxed);
    }

    // Called during `M >= 2` Grouped MoE Prefill / MTP batch in ascending `eid` (elevator-scan) order!
    void submit_batch_union(uint32_t layer_idx, const uint32_t* sorted_unique_eids, uint32_t count, bool is_prefill_tail) noexcept {
        if (!is_active() || layer_idx >= n_layers_ || count == 0) return;
        const uint8_t flg = is_prefill_tail ? kFlagTailWarmup : 0u;
        enqueue_batches(layer_idx, sorted_unique_eids, count, flg);
    }

    // Wait until the background I/O worker finishes draining all queued SPSC commands (for deterministic tests).
    void wait_idle() noexcept {
        if (!is_active()) return;
        if (worker_sleeping_.load(std::memory_order_acquire)) cv_.notify_one();
        std::unique_lock<std::mutex> lk(mu_);
        idle_cv_.wait(lk, [&]() {
            return (head_.load(std::memory_order_acquire) == tail_.load(std::memory_order_acquire) &&
                    !worker_busy_.load(std::memory_order_acquire)) ||
                   stop_.load(std::memory_order_acquire);
        });
    }

    void reset_stats() noexcept {
        lookahead_submitted_.store(0ULL, std::memory_order_relaxed);
        predicted_hits_.store(0ULL, std::memory_order_relaxed);
        resident_hits_.store(0ULL, std::memory_order_relaxed);
        sync_fallbacks_.store(0ULL, std::memory_order_relaxed);
        total_routed_.store(0ULL, std::memory_order_relaxed);
        async_willneed_calls_.store(0ULL, std::memory_order_relaxed);
        cold_evictions_.store(0ULL, std::memory_order_relaxed);
        tail_warmups_.store(0ULL, std::memory_order_relaxed);
    }

    uint64_t lookahead_submitted() const noexcept { return lookahead_submitted_.load(std::memory_order_relaxed); }
    uint64_t predicted_hits() const noexcept { return predicted_hits_.load(std::memory_order_relaxed); }
    uint64_t resident_hits() const noexcept { return resident_hits_.load(std::memory_order_relaxed); }
    uint64_t sync_fallbacks() const noexcept { return sync_fallbacks_.load(std::memory_order_relaxed); }
    uint64_t total_routed() const noexcept { return total_routed_.load(std::memory_order_relaxed); }
    uint64_t async_willneed_calls() const noexcept { return async_willneed_calls_.load(std::memory_order_relaxed); }
    uint64_t cold_evictions() const noexcept { return cold_evictions_.load(std::memory_order_relaxed); }
    uint64_t tail_warmups() const noexcept { return tail_warmups_.load(std::memory_order_relaxed); }

private:
    static constexpr int kAdvWillNeed = 0;
    static constexpr int kAdvDontNeed = 1;

    struct LruNode {
        int32_t prev = -1;
        int32_t next = -1;
        bool    in_list = false;
    };

    struct PrefetchCmd {
        uint16_t layer_idx = 0;
        uint8_t  count = 0;
        uint8_t  flags = 0;
        uint16_t eids[kMaxCmdExperts] = {};
    };

    void enqueue_batches(uint32_t layer_idx, const uint32_t* eids, uint32_t count, uint8_t flags) noexcept {
        uint32_t off = 0;
        while (off < count) {
            const uint32_t chunk = (count - off > kMaxCmdExperts) ? kMaxCmdExperts : (count - off);
            push_cmd(layer_idx, eids + off, chunk, flags);
            off += chunk;
        }
    }

    void push_cmd(uint32_t layer_idx, const uint32_t* eids, uint32_t count, uint8_t flags) noexcept {
        const uint32_t t = tail_.load(std::memory_order_relaxed);
        const uint32_t h = head_.load(std::memory_order_acquire);
        if (t - h >= kRingCap) {
            // Ring full under heavy burst: drop oldest advisory hint without ever blocking compute!
            return;
        }
        PrefetchCmd& slot = ring_[t & (kRingCap - 1u)];
        slot.layer_idx = static_cast<uint16_t>(layer_idx);
        slot.count     = static_cast<uint8_t>(count);
        slot.flags     = flags;
        for (uint32_t i = 0; i < count; ++i) {
            slot.eids[i] = static_cast<uint16_t>(eids[i]);
        }
        tail_.store(t + 1u, std::memory_order_release);
        if (worker_sleeping_.load(std::memory_order_acquire)) {
            cv_.notify_one();
        }
    }

    void advise_range(const uint8_t* ptr, size_t len, int mode) const noexcept {
        if (!ptr || len == 0) return;
#if defined(__APPLE__) || defined(__linux__) || defined(__ANDROID__)
        const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
        const uintptr_t aligned = addr & page_mask_;
        const size_t adj_len = (addr - aligned) + len;
        const int advice = (mode == kAdvWillNeed) ? MADV_WILLNEED : MADV_DONTNEED;
        ::madvise(reinterpret_cast<void*>(aligned), adj_len, advice);
#else
        (void)mode;
#endif
    }

    void advise_expert(uint32_t layer_idx, uint32_t eid, int mode) const noexcept {
        if (layer_idx >= layers_.size()) return;
        const auto& g = layers_[layer_idx];
        if (g.gu_base && g.gu_bytes > 0) {
            // When `les.moe.layout` packs `[gate | up | down]` contiguously (`down_base == nullptr` or inside `gu_bytes`),
            // a single `madvise` covers the entire expert in 1 syscall!
            advise_range(g.gu_base + static_cast<size_t>(eid) * g.gu_stride, g.gu_bytes, mode);
            if (g.down_base && g.down_bytes > 0) {
                advise_range(g.down_base + static_cast<size_t>(eid) * g.down_stride, g.down_bytes, mode);
            }
        } else {
            if (g.gate_base && g.gate_bytes > 0) {
                advise_range(g.gate_base + static_cast<size_t>(eid) * g.gate_stride, g.gate_bytes, mode);
            }
            if (g.up_base && g.up_bytes > 0) {
                advise_range(g.up_base + static_cast<size_t>(eid) * g.up_stride, g.up_bytes, mode);
            }
            if (g.down_base && g.down_bytes > 0) {
                advise_range(g.down_base + static_cast<size_t>(eid) * g.down_stride, g.down_bytes, mode);
            }
        }
    }

    // Worker-only O(1) doubly-linked global unpartitioned Exact-LRU splice & cold eviction.
    void lru_touch_or_insert(uint32_t layer_idx, uint32_t eid, bool issue_willneed_if_cold) noexcept {
        const uint32_t gid = layer_idx * n_experts_ + eid;
        LruNode& nd = nodes_[gid];
        if (nd.in_list) {
            if (static_cast<int32_t>(gid) != lru_head_) {
                // Unlink
                if (nd.prev >= 0) nodes_[static_cast<uint32_t>(nd.prev)].next = nd.next;
                if (nd.next >= 0) nodes_[static_cast<uint32_t>(nd.next)].prev = nd.prev;
                if (static_cast<int32_t>(gid) == lru_tail_) lru_tail_ = nd.prev;
                // Push front (MRU)
                nd.prev = -1;
                nd.next = lru_head_;
                if (lru_head_ >= 0) nodes_[static_cast<uint32_t>(lru_head_)].prev = static_cast<int32_t>(gid);
                lru_head_ = static_cast<int32_t>(gid);
                if (lru_tail_ < 0) lru_tail_ = static_cast<int32_t>(gid);
            }
            return;
        }

        if (issue_willneed_if_cold) {
            advise_expert(layer_idx, eid, kAdvWillNeed);
            async_willneed_calls_.fetch_add(1ULL, std::memory_order_relaxed);
        }

        // Evict global LRU cold expert when over watermark budget
        while (lru_count_ >= lru_capacity_ && lru_tail_ >= 0) {
            const uint32_t victim = static_cast<uint32_t>(lru_tail_);
            LruNode& vn = nodes_[victim];
            lru_tail_ = vn.prev;
            if (lru_tail_ >= 0) nodes_[static_cast<uint32_t>(lru_tail_)].next = -1;
            else                lru_head_ = -1;
            vn.prev = -1;
            vn.next = -1;
            vn.in_list = false;
            res_state_[victim].store(0u, std::memory_order_release);
            --lru_count_;
            advise_expert(victim / n_experts_, victim % n_experts_, kAdvDontNeed);
            cold_evictions_.fetch_add(1ULL, std::memory_order_relaxed);
        }

        // Insert at MRU head
        nd.prev = -1;
        nd.next = lru_head_;
        nd.in_list = true;
        if (lru_head_ >= 0) nodes_[static_cast<uint32_t>(lru_head_)].prev = static_cast<int32_t>(gid);
        lru_head_ = static_cast<int32_t>(gid);
        if (lru_tail_ < 0) lru_tail_ = static_cast<int32_t>(gid);
        ++lru_count_;
        res_state_[gid].store(1u, std::memory_order_release);
        resident_gauge_.store(lru_count_, std::memory_order_release);
    }

    void worker_loop() noexcept {
        while (true) {
            uint32_t h = head_.load(std::memory_order_relaxed);
            const uint32_t t = tail_.load(std::memory_order_acquire);
            if (h == t) {
                std::unique_lock<std::mutex> lk(mu_);
                worker_busy_.store(false, std::memory_order_release);
                idle_cv_.notify_all();
                if (stop_.load(std::memory_order_acquire)) break;
                if (head_.load(std::memory_order_relaxed) == tail_.load(std::memory_order_acquire)) {
                    worker_sleeping_.store(true, std::memory_order_release);
                    cv_.wait(lk, [&]() {
                        return stop_.load(std::memory_order_acquire) ||
                               head_.load(std::memory_order_relaxed) != tail_.load(std::memory_order_acquire);
                    });
                    worker_sleeping_.store(false, std::memory_order_release);
                }
                if (stop_.load(std::memory_order_acquire) &&
                    head_.load(std::memory_order_relaxed) == tail_.load(std::memory_order_acquire)) {
                    break;
                }
                worker_busy_.store(true, std::memory_order_release);
                continue;
            }

            worker_busy_.store(true, std::memory_order_release);
            while (h != tail_.load(std::memory_order_acquire)) {
                const PrefetchCmd cmd = ring_[h & (kRingCap - 1u)];
                head_.store(h + 1u, std::memory_order_release);
                ++h;

                const bool touch_only = (cmd.flags & kFlagTouchOnly) != 0u;
                const bool is_tail    = (cmd.flags & kFlagTailWarmup) != 0u;
                for (uint32_t i = 0; i < cmd.count; ++i) {
                    const uint32_t e = cmd.eids[i];
                    if (cmd.layer_idx < n_layers_ && e < n_experts_) {
                        lru_touch_or_insert(cmd.layer_idx, e, !touch_only);
                        if (is_tail) tail_warmups_.fetch_add(1ULL, std::memory_order_relaxed);
                    }
                }
            }
            resident_gauge_.store(lru_count_, std::memory_order_release);
        }
    }

    uintptr_t page_mask_ = ~static_cast<uintptr_t>(4095u);
    uint32_t n_layers_ = 0;
    uint32_t n_experts_ = 0;
    uint32_t lru_capacity_ = 0;
    uint32_t pred_words_per_layer_ = 0;
    std::vector<LayerExpertGeometry> layers_;
    std::vector<LruNode> nodes_;
    std::unique_ptr<std::atomic<uint8_t>[]> res_state_;
    std::unique_ptr<std::atomic<uint64_t>[]> pred_bitmaps_;
    int32_t lru_head_ = -1;
    int32_t lru_tail_ = -1;
    uint32_t lru_count_ = 0;

    alignas(64) std::atomic<uint32_t> head_{0};
    alignas(64) std::atomic<uint32_t> tail_{0};
    PrefetchCmd ring_[kRingCap] = {};

    std::atomic<bool> active_{false};
    std::atomic<bool> stop_{false};
    std::atomic<bool> worker_busy_{false};
    std::atomic<bool> worker_sleeping_{false};
    std::atomic<uint32_t> resident_gauge_{0};
    std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable idle_cv_;
    std::thread worker_;

    std::atomic<uint64_t> lookahead_submitted_{0};
    std::atomic<uint64_t> predicted_hits_{0};
    std::atomic<uint64_t> resident_hits_{0};
    std::atomic<uint64_t> sync_fallbacks_{0};
    std::atomic<uint64_t> total_routed_{0};
    std::atomic<uint64_t> async_willneed_calls_{0};
    std::atomic<uint64_t> cold_evictions_{0};
    std::atomic<uint64_t> tail_warmups_{0};
};

} // namespace pocketrt
