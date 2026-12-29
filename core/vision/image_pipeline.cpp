#include "image_pipeline.hpp"
#include <cmath>
#include <cstring>
#include <algorithm>

namespace pocketrt {

std::vector<ImageSliceCrop> plan_dynamic_hd_slices(
    uint32_t img_w,
    uint32_t img_h,
    uint32_t base_tile_size,
    uint32_t max_slices
) {
    std::vector<ImageSliceCrop> slices;
    if (img_w == 0 || img_h == 0 || base_tile_size == 0) return slices;

    // Always include 1 global overview slice first
    slices.push_back(ImageSliceCrop{0, 0, img_w, img_h, true});
    if (max_slices <= 1 || (img_w <= base_tile_size && img_h <= base_tile_size)) {
        return slices;
    }

    const uint32_t budget_crops = max_slices - 1;
    const double aspect = static_cast<double>(img_w) / static_cast<double>(img_h);

    uint32_t best_gx = 1, best_gy = 1;
    double best_score = 1e18;
    for (uint32_t gx = 1; gx <= budget_crops; ++gx) {
        for (uint32_t gy = 1; gy <= budget_crops; ++gy) {
            if (gx * gy > budget_crops || (gx == 1 && gy == 1)) continue;
            const double grid_aspect = static_cast<double>(gx) / static_cast<double>(gy);
            const double log_diff = std::fabs(std::log(aspect / grid_aspect));
            const double area_util = static_cast<double>(img_w * img_h) /
                                     static_cast<double>(gx * gy * base_tile_size * base_tile_size);
            const double score = log_diff + 0.25 * std::fabs(std::log(std::max(0.1, area_util)));
            if (score < best_score) {
                best_score = score;
                best_gx = gx;
                best_gy = gy;
            }
        }
    }

    if (best_gx * best_gy <= 1) return slices;

    for (uint32_t iy = 0; iy < best_gy; ++iy) {
        const uint32_t y0 = (iy * img_h) / best_gy;
        const uint32_t y1 = ((iy + 1) * img_h) / best_gy;
        for (uint32_t ix = 0; ix < best_gx; ++ix) {
            const uint32_t x0 = (ix * img_w) / best_gx;
            const uint32_t x1 = ((ix + 1) * img_w) / best_gx;
            if (x1 > x0 && y1 > y0) {
                slices.push_back(ImageSliceCrop{x0, y0, x1 - x0, y1 - y0, false});
            }
        }
    }
    return slices;
}

prt_image_view_t make_subcrop_view(const prt_image_view_t& src, const ImageSliceCrop& crop) {
    if (crop.src_x == 0 && crop.src_y == 0 && crop.src_w == src.width && crop.src_h == src.height) {
        return src;
    }
    prt_image_view_t sub = src;
    sub.width = crop.src_w;
    sub.height = crop.src_h;
    sub.platform_native_handle = nullptr; // sub-crop uses byte pointer offset

    if (src.format == PRT_PIXEL_NV12) {
        const uint32_t y_stride = src.stride_bytes > 0 ? src.stride_bytes : src.width;
        const uint32_t uv_stride = src.plane1_stride_bytes > 0 ? src.plane1_stride_bytes : src.width;
        const uint32_t even_x = crop.src_x & ~1u;
        const uint32_t even_y = crop.src_y & ~1u;
        sub.stride_bytes = y_stride;
        sub.plane1_stride_bytes = uv_stride;
        if (src.plane0_data) sub.plane0_data = src.plane0_data + static_cast<size_t>(even_y) * y_stride + even_x;
        if (src.plane1_data) sub.plane1_data = src.plane1_data + static_cast<size_t>(even_y / 2) * uv_stride + even_x;
    } else {
        const uint32_t bpp = (src.format == PRT_PIXEL_RGB888) ? 3u : 4u;
        const uint32_t stride = src.stride_bytes > 0 ? src.stride_bytes : (src.width * bpp);
        sub.stride_bytes = stride;
        if (src.plane0_data) {
            sub.plane0_data = src.plane0_data + static_cast<size_t>(crop.src_y) * stride + static_cast<size_t>(crop.src_x) * bpp;
        }
    }
    return sub;
}

bool sanitize_and_clamp_image(
    const prt_image_view_t& src,
    uint32_t max_side,
    std::vector<uint8_t>& owned_rgba_buf,
    prt_image_view_t& out_view
) {
    constexpr uint32_t kAbsoluteMaxDim = 16384u;
    if (src.width == 0 || src.height == 0 || src.width > kAbsoluteMaxDim || src.height > kAbsoluteMaxDim) {
        return false;
    }
    if (!src.plane0_data && !src.platform_native_handle) {
        return false;
    }
    if (src.format == PRT_PIXEL_NV12 && src.plane0_data && !src.plane1_data) {
        return false;
    }
    // Zero-copy native handle (e.g. CVPixelBufferRef) or already within safe dimensions: pass through untouched!
    if (!src.plane0_data || max_side == 0 || (src.width <= max_side && src.height <= max_side)) {
        out_view = src;
        return true;
    }

    const double scale = std::min(
        static_cast<double>(max_side) / static_cast<double>(src.width),
        static_cast<double>(max_side) / static_cast<double>(src.height)
    );
    const uint32_t dst_w = std::max(1u, static_cast<uint32_t>(std::lround(src.width * scale)));
    const uint32_t dst_h = std::max(1u, static_cast<uint32_t>(std::lround(src.height * scale)));

    owned_rgba_buf.resize(static_cast<size_t>(dst_w) * dst_h * 4u);
    const uint32_t y_stride = src.stride_bytes > 0
        ? src.stride_bytes
        : (src.format == PRT_PIXEL_NV12 ? src.width : src.width * (src.format == PRT_PIXEL_RGB888 ? 3u : 4u));
    const uint32_t uv_stride = src.plane1_stride_bytes > 0 ? src.plane1_stride_bytes : src.width;

    for (uint32_t dy = 0; dy < dst_h; ++dy) {
        const uint32_t sy = std::min(src.height - 1u, static_cast<uint32_t>((static_cast<uint64_t>(dy) * src.height) / dst_h));
        uint8_t* dst_row = owned_rgba_buf.data() + static_cast<size_t>(dy) * dst_w * 4u;
        for (uint32_t dx = 0; dx < dst_w; ++dx) {
            const uint32_t sx = std::min(src.width - 1u, static_cast<uint32_t>((static_cast<uint64_t>(dx) * src.width) / dst_w));
            uint8_t r = 0, g = 0, b = 0;
            if (src.format == PRT_PIXEL_NV12) {
                const float yv = static_cast<float>(src.plane0_data[static_cast<size_t>(sy) * y_stride + sx]);
                const size_t uv_off = static_cast<size_t>(sy >> 1) * uv_stride + (sx & ~1u);
                const float uv = static_cast<float>(src.plane1_data[uv_off]) - 128.0f;
                const float vv = static_cast<float>(src.plane1_data[uv_off + 1u]) - 128.0f;
                r = static_cast<uint8_t>(std::clamp(static_cast<int>(yv + 1.402f * vv), 0, 255));
                g = static_cast<uint8_t>(std::clamp(static_cast<int>(yv - 0.344136f * uv - 0.714136f * vv), 0, 255));
                b = static_cast<uint8_t>(std::clamp(static_cast<int>(yv + 1.772f * uv), 0, 255));
            } else if (src.format == PRT_PIXEL_BGRA8888) {
                const uint8_t* p = src.plane0_data + static_cast<size_t>(sy) * y_stride + static_cast<size_t>(sx) * 4u;
                b = p[0]; g = p[1]; r = p[2];
            } else if (src.format == PRT_PIXEL_RGB888) {
                const uint8_t* p = src.plane0_data + static_cast<size_t>(sy) * y_stride + static_cast<size_t>(sx) * 3u;
                r = p[0]; g = p[1]; b = p[2];
            } else {
                const uint8_t* p = src.plane0_data + static_cast<size_t>(sy) * y_stride + static_cast<size_t>(sx) * 4u;
                r = p[0]; g = p[1]; b = p[2];
            }
            dst_row[dx * 4u + 0u] = r;
            dst_row[dx * 4u + 1u] = g;
            dst_row[dx * 4u + 2u] = b;
            dst_row[dx * 4u + 3u] = 255u;
        }
    }

    out_view = prt_image_view_t{};
    out_view.format = PRT_PIXEL_RGBA8888;
    out_view.width = dst_w;
    out_view.height = dst_h;
    out_view.stride_bytes = dst_w * 4u;
    out_view.plane0_data = owned_rgba_buf.data();
    return true;
}

bool SharedTemplatePatchCache::lookup(uint32_t patch_slot, uint64_t patch_hash, uint32_t dim, float* out_embed) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = table_.find(make_key(patch_slot, patch_hash));
    if (it == table_.end() || it->second.size() != dim) return false;
    std::memcpy(out_embed, it->second.data(), dim * sizeof(float));
    return true;
}

void SharedTemplatePatchCache::insert(uint32_t patch_slot, uint64_t patch_hash, const float* embed, uint32_t dim) {
    std::lock_guard<std::mutex> lk(mu_);
    if (table_.size() >= max_entries_) {
        table_.clear();
    }
    table_[make_key(patch_slot, patch_hash)].assign(embed, embed + dim);
}

void SharedTemplatePatchCache::clear() {
    std::lock_guard<std::mutex> lk(mu_);
    table_.clear();
}

} // namespace pocketrt
