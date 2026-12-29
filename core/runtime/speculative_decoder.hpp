#pragma once

/*
 * PocketRT — Zero-Malloc Speculative Decoding Draft Provider Interface
 *
 * Includes:
 *   1. Extensible `DraftProvider` interface (future plug-in point for DSpark /
 *      EAGLE-3 feature-level draft heads or small same-vocab draft models).
 *   2. Built-in `PromptLookupDraftProvider`: zero extra weights, zero extra model
 *      RAM, zero decode-loop heap allocations. Indexes prompt + generated tokens
 *      in an O(1) fixed-size hash table to propose exact 4-gram / 3-gram suffix
 *      continuations for M=4 register-blocked lossless speculative verification.
 *
 * License: MIT
 */

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace pocketrt {

class DraftProvider {
public:
    virtual ~DraftProvider() = default;

    // Reset observed token history (called outside decode loop).
    virtual void reset() noexcept = 0;

    // Observe newly ingested prompt or accepted output tokens (0 heap allocs!).
    virtual void observe_tokens(const uint32_t* ids, size_t count) noexcept = 0;

    // Propose up to `max_k` draft tokens following the current observed sequence.
    // Returns 0 when no high-confidence match exists (0% overhead fallback to M=1).
    virtual uint32_t propose(
        uint32_t* out_draft_ids,
        uint32_t max_k,
        uint32_t eos_id,
        bool strict_4gram_only = false
    ) const noexcept = 0;
};

// Zero-Model, Zero-Decode-Malloc Prompt-Lookup / N-gram Suffix Draft Provider.
// Fixed ~64 KB footprint: stores up to 8,192 recent tokens + O(1) 3-gram head/next chains.
class PromptLookupDraftProvider final : public DraftProvider {
public:
    static constexpr uint32_t kMaxHistory = 8192u;
    static constexpr uint32_t kHashBuckets = 4096u; // power of two
    static constexpr uint32_t kInvalidIdx = 0xFFFFFFFFu;
    static constexpr uint32_t kMaxChainProbe = 16u;

    PromptLookupDraftProvider() {
        history_.resize(kMaxHistory, 0u);
        next_occ_.resize(kMaxHistory, kInvalidIdx);
        head_.resize(kHashBuckets, kInvalidIdx);
        reset();
    }

    void reset() noexcept override {
        len_ = 0;
        std::fill(head_.begin(), head_.end(), kInvalidIdx);
    }

    void observe_tokens(const uint32_t* ids, size_t count) noexcept override {
        if (!ids || count == 0) return;
        for (size_t i = 0; i < count; ++i) {
            if (len_ >= kMaxHistory) {
                // Keep the most recent half of the window when exceeding 8,192 tokens (0 allocs).
                const uint32_t keep = kMaxHistory / 2u;
                std::memmove(history_.data(), history_.data() + (kMaxHistory - keep),
                             static_cast<size_t>(keep) * sizeof(uint32_t));
                len_ = keep;
                rebuild_index();
            }
            const uint32_t pos = len_++;
            history_[pos] = ids[i];
            if (pos >= 2u) {
                const uint32_t h = hash3(history_[pos - 2u], history_[pos - 1u], history_[pos]);
                next_occ_[pos] = head_[h];
                head_[h] = pos;
            }
        }
    }

    uint32_t propose(
        uint32_t* out_draft_ids,
        uint32_t max_k,
        uint32_t eos_id,
        bool strict_4gram_only = false
    ) const noexcept override {
        if (!out_draft_ids || max_k == 0 || len_ < 4u) return 0u;

        const uint32_t last = len_ - 1u;
        const uint32_t t2 = history_[last - 2u];
        const uint32_t t1 = history_[last - 1u];
        const uint32_t t0 = history_[last];
        const bool have_t3 = (len_ >= 4u);
        const uint32_t t3 = have_t3 ? history_[last - 3u] : 0u;

        const uint32_t h = hash3(t2, t1, t0);
        uint32_t cur = head_[h];
        uint32_t best_pos = kInvalidIdx;
        uint32_t best_match_len = 0u;

        // Walk most-recent-first chain for exact 3-gram / 4-gram suffix matches.
        for (uint32_t steps = 0; cur != kInvalidIdx && steps < kMaxChainProbe; ++steps) {
            // Candidate position `cur` must strictly precede `last` and have at least 1 continuation token.
            if (cur < last && cur >= 2u &&
                history_[cur] == t0 && history_[cur - 1u] == t1 && history_[cur - 2u] == t2) {
                uint32_t mlen = 3u;
                if (have_t3 && cur >= 3u && history_[cur - 3u] == t3) {
                    mlen = 4u;
                    if (len_ >= 5u && cur >= 4u && history_[cur - 4u] == history_[last - 4u]) {
                        mlen = 5u;
                    }
                }
                if (mlen > best_match_len) {
                    best_match_len = mlen;
                    best_pos = cur;
                    if (mlen >= 5u) break; // Most recent 5-gram match is optimal
                }
            }
            cur = next_occ_[cur];
        }

        const uint32_t min_match = strict_4gram_only ? 4u : 3u;
        if (best_pos == kInvalidIdx || best_match_len < min_match) return 0u;

        uint32_t proposed = 0u;
        for (uint32_t k = 0; k < max_k; ++k) {
            const uint32_t src_idx = best_pos + 1u + k;
            if (src_idx >= last) break; // Do not copy past current generation frontier
            const uint32_t cand = history_[src_idx];
            if (cand == eos_id) break;
            out_draft_ids[proposed++] = cand;
        }
        return proposed;
    }

private:
    static inline uint32_t hash3(uint32_t a, uint32_t b, uint32_t c) noexcept {
        uint32_t h = a * 2654435761u;
        h ^= (b + 0x9e3779b9u + (h << 6) + (h >> 2));
        h ^= (c + 0x9e3779b9u + (h << 6) + (h >> 2));
        return (h ^ (h >> 16)) & (kHashBuckets - 1u);
    }

    void rebuild_index() noexcept {
        std::fill(head_.begin(), head_.end(), kInvalidIdx);
        for (uint32_t pos = 2u; pos < len_; ++pos) {
            const uint32_t h = hash3(history_[pos - 2u], history_[pos - 1u], history_[pos]);
            next_occ_[pos] = head_[h];
            head_[h] = pos;
        }
    }

    std::vector<uint32_t> history_;
    std::vector<uint32_t> next_occ_;
    std::vector<uint32_t> head_;
    uint32_t len_ = 0;
};

} // namespace pocketrt
