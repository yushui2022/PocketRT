#pragma once

#include "../include/pocket_rt.h"
#include <cstdint>
#include <cstddef>
#include <vector>
#include <unordered_map>
#include <mutex>

namespace pocketrt {

struct ImageSliceCrop {
    uint32_t src_x = 0;
    uint32_t src_y = 0;
    uint32_t src_w = 0;
    uint32_t src_h = 0;
    bool is_overview = false;
};

// Aspect-ratio aware HD slicing planner (respects 4GB memory budget <= 4 slices vs 8GB+ <= 9 slices)
std::vector<ImageSliceCrop> plan_dynamic_hd_slices(
    uint32_t img_w,
    uint32_t img_h,
    uint32_t base_tile_size,
    uint32_t max_slices
);

// Extract a sub-crop view without copying pixels
prt_image_view_t make_subcrop_view(const prt_image_view_t& src, const ImageSliceCrop& crop);

// Validate dimensions/pointers and safely downsample oversized CPU images (> max_side on either edge)
// into a bounded RGBA8888 buffer so 12MP-48MP camera captures never OOM or hang mobile GPUs.
// Returns false on invalid dimensions or missing pixel buffers.
bool sanitize_and_clamp_image(
    const prt_image_view_t& src,
    uint32_t max_side,
    std::vector<uint8_t>& owned_rgba_buf,
    prt_image_view_t& out_view
);

// Thread-safe Shared-Template Patch Cache:
// Across an album batch of receipts / app screenshots, repeated UI headers/navbars
// hit the same (patch_slot, 64-bit patch hash) and reuse pre-projected visual embeddings.
class SharedTemplatePatchCache {
public:
    explicit SharedTemplatePatchCache(size_t max_entries = 2048) : max_entries_(max_entries) {}

    bool lookup(uint32_t patch_slot, uint64_t patch_hash, uint32_t dim, float* out_embed) const;
    void insert(uint32_t patch_slot, uint64_t patch_hash, const float* embed, uint32_t dim);
    void clear();

private:
    static uint64_t make_key(uint32_t slot, uint64_t h) noexcept {
        return (h ^ (static_cast<uint64_t>(slot) * 0x9E3779B97F4A7C15ULL));
    }

    size_t max_entries_;
    mutable std::mutex mu_;
    std::unordered_map<uint64_t, std::vector<float>> table_;
};

} // namespace pocketrt
