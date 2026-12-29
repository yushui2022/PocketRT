#include "model_runtime.hpp"
#include "../../backends/kleidiai_cpu/kleidiai_cpu_dotprod.hpp"

#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <algorithm>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <queue>

#if defined(__aarch64__) || defined(_M_ARM64)
#  include <arm_neon.h>
#endif

#if defined(__APPLE__)
#  include <Accelerate/Accelerate.h>
#  include <sys/sysctl.h>
#elif defined(__ANDROID__)
#  include <sys/system_properties.h>
#endif

namespace pocketrt {

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0, Clock::time_point t1) noexcept {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

void read_tensor_row_to_f32(const TensorView& tv, uint32_t row_idx, uint32_t row_elems, float* dst) noexcept {
    const size_t row_bytes = tensor_row_bytes(tv.type, row_elems);
    const uint8_t* row_ptr = static_cast<const uint8_t*>(tv.data) + static_cast<size_t>(row_idx) * row_bytes;
    switch (tv.type) {
        case TensorType::F32:
            std::memcpy(dst, row_ptr, row_elems * sizeof(float));
            break;
        case TensorType::F16: {
            const auto* src = reinterpret_cast<const uint16_t*>(row_ptr);
            for (uint32_t i = 0; i < row_elems; ++i) dst[i] = fp16_to_fp32(src[i]);
            break;
        }
        case TensorType::BF16: {
            const auto* src = reinterpret_cast<const uint16_t*>(row_ptr);
            for (uint32_t i = 0; i < row_elems; ++i) dst[i] = bf16_to_fp32(src[i]);
            break;
        }
        case TensorType::Q8_0:
            dequantize_row_q8_0(reinterpret_cast<const BlockQ8_0*>(row_ptr), dst, row_elems);
            break;
        case TensorType::Q4_0:
            dequantize_row_q4_0(reinterpret_cast<const BlockQ4_0*>(row_ptr), dst, row_elems);
            break;
        case TensorType::Q4_K:
            dequantize_row_q4_K(reinterpret_cast<const BlockQ4_K*>(row_ptr), dst, row_elems);
            break;
        case TensorType::Q6_K:
            dequantize_row_q6_K(reinterpret_cast<const BlockQ6_K*>(row_ptr), dst, row_elems);
            break;
    }
}

void vec_add_scaled_inplace(float* dst, const float* src, float scale, size_t n) noexcept {
#if defined(__aarch64__) || defined(_M_ARM64)
    size_t i = 0;
    if (scale == 1.0f) {
        for (; i + 3 < n; i += 4) vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
        for (; i < n; ++i) dst[i] += src[i];
    } else {
        const float32x4_t vs = vdupq_n_f32(scale);
        for (; i + 3 < n; i += 4) vst1q_f32(dst + i, vfmaq_f32(vld1q_f32(dst + i), vld1q_f32(src + i), vs));
        for (; i < n; ++i) dst[i] += src[i] * scale;
    }
#else
    if (scale == 1.0f) {
        for (size_t i = 0; i < n; ++i) dst[i] += src[i];
    } else {
        for (size_t i = 0; i < n; ++i) dst[i] += src[i] * scale;
    }
#endif
}

void add_bias_rows_inplace(float* mat, uint32_t rows, uint32_t cols, const TensorView* bias) noexcept {
    if (!bias || bias->type != TensorType::F32) return;
    const auto* b = static_cast<const float*>(bias->data);
    for (uint32_t r = 0; r < rows; ++r) {
        vec_add_scaled_inplace(mat + static_cast<size_t>(r) * cols, b, 1.0f, cols);
    }
}

// ── MiniCPM-V 4.7 Image Slicing (PIL Bicubic + LLaVA-UHD v4) & Canvas IMRoPE ──

inline int round_half_to_even_i(double v) noexcept {
    const double fl = std::floor(v);
    const double diff = v - fl;
    if (diff > 0.5) return static_cast<int>(fl) + 1;
    if (diff < 0.5) return static_cast<int>(fl);
    const int lo = static_cast<int>(fl);
    return (lo % 2 == 0) ? lo : lo + 1;
}

inline int ensure_divide_minicpmv(int length, int align) noexcept {
    return std::max(round_half_to_even_i(static_cast<double>(length) / align) * align, align);
}

inline std::pair<int, int> minicpmv_best_resize(int w, int h, int scale_res, int align, bool allow_upscale) noexcept {
    if ((static_cast<int64_t>(w) * h > static_cast<int64_t>(scale_res) * scale_res) || allow_upscale) {
        const float r = static_cast<float>(w) / static_cast<float>(h);
        h = static_cast<int>(static_cast<float>(scale_res) / std::sqrt(r));
        w = static_cast<int>(static_cast<float>(h) * r);
    }
    return {ensure_divide_minicpmv(w, align), ensure_divide_minicpmv(h, align)};
}

inline std::pair<int, int> minicpmv_best_grid(int max_slice_nums, int multiple, float log_ratio) noexcept {
    int best_gx = 1, best_gy = 1;
    float min_err = 1e30f;
    for (int cand : {multiple - 1, multiple, multiple + 1}) {
        if (cand <= 1 || cand > max_slice_nums) continue;
        for (int gx = 1; gx <= cand; ++gx) {
            if (cand % gx != 0) continue;
            const int gy = cand / gx;
            const float err = std::fabs(log_ratio - std::log(static_cast<float>(gx) / static_cast<float>(gy)));
            if (err < min_err) {
                min_err = err;
                best_gx = gx;
                best_gy = gy;
            }
        }
    }
    return {best_gx, best_gy};
}

inline void read_view_rgb8(const prt_image_view_t& src, uint32_t sx, uint32_t sy, uint8_t out[3]) noexcept {
    sx = std::min(sx, src.width - 1);
    sy = std::min(sy, src.height - 1);
    if (src.format == PRT_PIXEL_RGB888) {
        const uint32_t stride = src.stride_bytes > 0 ? src.stride_bytes : src.width * 3u;
        const uint8_t* p = src.plane0_data + static_cast<size_t>(sy) * stride + sx * 3u;
        out[0] = p[0]; out[1] = p[1]; out[2] = p[2];
    } else if (src.format == PRT_PIXEL_BGRA8888) {
        const uint32_t stride = src.stride_bytes > 0 ? src.stride_bytes : src.width * 4u;
        const uint8_t* p = src.plane0_data + static_cast<size_t>(sy) * stride + sx * 4u;
        out[0] = p[2]; out[1] = p[1]; out[2] = p[0];
    } else if (src.format == PRT_PIXEL_NV12) {
        const uint32_t y_stride = src.stride_bytes > 0 ? src.stride_bytes : src.width;
        const uint32_t uv_stride = src.plane1_stride_bytes > 0 ? src.plane1_stride_bytes : src.width;
        const float y = static_cast<float>(src.plane0_data[static_cast<size_t>(sy) * y_stride + sx]);
        const uint32_t uv_x = sx & ~1u;
        const uint32_t uv_y = sy / 2u;
        const float u = src.plane1_data ? static_cast<float>(src.plane1_data[static_cast<size_t>(uv_y) * uv_stride + uv_x]) - 128.0f : 0.0f;
        const float v = src.plane1_data ? static_cast<float>(src.plane1_data[static_cast<size_t>(uv_y) * uv_stride + uv_x + 1]) - 128.0f : 0.0f;
        out[0] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(y + 1.402f * v)), 0, 255));
        out[1] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(y - 0.344136f * u - 0.714136f * v)), 0, 255));
        out[2] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(y + 1.772f * u)), 0, 255));
    } else {
        const uint32_t stride = src.stride_bytes > 0 ? src.stride_bytes : src.width * 4u;
        const uint8_t* p = src.plane0_data + static_cast<size_t>(sy) * stride + sx * 4u;
        out[0] = p[0]; out[1] = p[1]; out[2] = p[2];
    }
}

inline double pil_bicubic_filter(double x) noexcept {
    x = std::fabs(x);
    if (x < 1.0) return ((1.5 * x - 2.5) * x) * x + 1.0;
    if (x < 2.0) return ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0;
    return 0.0;
}

// Separable 2-pass anti-aliased PIL BICUBIC resize into tight RGB888 buffer (matches llama.cpp mtmd-image.cpp).
void resize_rgb8_bicubic(
    const prt_image_view_t& src,
    uint32_t dst_w,
    uint32_t dst_h,
    std::vector<uint8_t>& out_rgb
) {
    const uint32_t sw = src.width, sh = src.height;
    out_rgb.resize(static_cast<size_t>(dst_w) * dst_h * 3);

    auto build_coeffs = [](uint32_t in_len, uint32_t out_len,
                           std::vector<int>& xmins, std::vector<int>& counts,
                           std::vector<float>& weights, int& ksize) {
        const double scale = static_cast<double>(in_len) / static_cast<double>(out_len);
        const double fscale = std::max(1.0, scale);
        const double support = 2.0 * fscale;
        ksize = static_cast<int>(std::ceil(support)) * 2 + 1;
        xmins.resize(out_len);
        counts.resize(out_len);
        weights.assign(static_cast<size_t>(out_len) * ksize, 0.0f);
        const double inv_fscale = 1.0 / fscale;
        for (uint32_t i = 0; i < out_len; ++i) {
            const double center = (static_cast<double>(i) + 0.5) * scale;
            const int xmin = std::max(0, static_cast<int>(std::floor(center - support + 0.5)));
            const int xmax = std::min(static_cast<int>(in_len), static_cast<int>(std::floor(center + support + 0.5)));
            const int cnt = std::max(1, xmax - xmin);
            xmins[i] = xmin;
            counts[i] = cnt;
            double sum = 0.0;
            float* wrow = weights.data() + static_cast<size_t>(i) * ksize;
            for (int k = 0; k < cnt; ++k) {
                const double w = pil_bicubic_filter((static_cast<double>(xmin + k) - center + 0.5) * inv_fscale);
                wrow[k] = static_cast<float>(w);
                sum += w;
            }
            if (sum != 0.0) {
                const float inv_s = static_cast<float>(1.0 / sum);
                for (int k = 0; k < cnt; ++k) wrow[k] *= inv_s;
            }
        }
    };

    std::vector<int> h_xmin, h_cnt, v_xmin, v_cnt;
    std::vector<float> h_w, v_w;
    int h_ks = 0, v_ks = 0;
    build_coeffs(sw, dst_w, h_xmin, h_cnt, h_w, h_ks);
    build_coeffs(sh, dst_h, v_xmin, v_cnt, v_w, v_ks);

    // Pass 1: Horizontal -> [sh, dst_w, 3] float
    std::vector<float> tmp(static_cast<size_t>(sh) * dst_w * 3);
    std::vector<uint8_t> src_row(static_cast<size_t>(sw) * 3);
    for (uint32_t y = 0; y < sh; ++y) {
        for (uint32_t x = 0; x < sw; ++x) read_view_rgb8(src, x, y, src_row.data() + static_cast<size_t>(x) * 3);
        float* dst_row = tmp.data() + static_cast<size_t>(y) * dst_w * 3;
        for (uint32_t dx = 0; dx < dst_w; ++dx) {
            const int x0 = h_xmin[dx];
            const int cnt = h_cnt[dx];
            const float* wrow = h_w.data() + static_cast<size_t>(dx) * h_ks;
            float r = 0.0f, g = 0.0f, b = 0.0f;
            for (int k = 0; k < cnt; ++k) {
                const uint8_t* sp = src_row.data() + static_cast<size_t>(x0 + k) * 3;
                const float w = wrow[k];
                r += w * sp[0]; g += w * sp[1]; b += w * sp[2];
            }
            dst_row[dx * 3 + 0] = r;
            dst_row[dx * 3 + 1] = g;
            dst_row[dx * 3 + 2] = b;
        }
    }

    // Pass 2: Vertical -> [dst_h, dst_w, 3] uint8
    for (uint32_t dy = 0; dy < dst_h; ++dy) {
        const int y0 = v_xmin[dy];
        const int cnt = v_cnt[dy];
        const float* wrow = v_w.data() + static_cast<size_t>(dy) * v_ks;
        uint8_t* out_row = out_rgb.data() + static_cast<size_t>(dy) * dst_w * 3;
        for (uint32_t dx = 0; dx < dst_w; ++dx) {
            float r = 0.0f, g = 0.0f, b = 0.0f;
            for (int k = 0; k < cnt; ++k) {
                const float* sp = tmp.data() + (static_cast<size_t>(y0 + k) * dst_w + dx) * 3;
                const float w = wrow[k];
                r += w * sp[0]; g += w * sp[1]; b += w * sp[2];
            }
            out_row[dx * 3 + 0] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::floor(r + 0.5f)), 0, 255));
            out_row[dx * 3 + 1] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::floor(g + 0.5f)), 0, 255));
            out_row[dx * 3 + 2] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::floor(b + 0.5f)), 0, 255));
        }
    }
}

void rgb8_crop_to_chw_norm(
    const uint8_t* rgb_buf,
    uint32_t buf_w,
    uint32_t crop_x,
    uint32_t crop_y,
    uint32_t crop_w,
    uint32_t crop_h,
    const float mean[3],
    const float inv_std[3],
    float* out_chw
) noexcept {
    const size_t plane = static_cast<size_t>(crop_w) * crop_h;
    float* r_p = out_chw;
    float* g_p = out_chw + plane;
    float* b_p = out_chw + 2 * plane;
    constexpr float kInv255 = 1.0f / 255.0f;
    for (uint32_t y = 0; y < crop_h; ++y) {
        const uint8_t* src_row = rgb_buf + (static_cast<size_t>(crop_y + y) * buf_w + crop_x) * 3;
        const size_t row_off = static_cast<size_t>(y) * crop_w;
        for (uint32_t x = 0; x < crop_w; ++x) {
            r_p[row_off + x] = (static_cast<float>(src_row[x * 3 + 0]) * kInv255 - mean[0]) * inv_std[0];
            g_p[row_off + x] = (static_cast<float>(src_row[x * 3 + 1]) * kInv255 - mean[1]) * inv_std[1];
            b_p[row_off + x] = (static_cast<float>(src_row[x * 3 + 2]) * kInv255 - mean[2]) * inv_std[2];
        }
    }
}

inline uint32_t canvas_scale_coord(uint32_t idx, uint32_t n, uint32_t span) noexcept {
    if (n <= 1 || span <= 1) return 0;
    const double v = static_cast<double>(idx) * static_cast<double>(span - 1) / static_cast<double>(n - 1);
    return std::min(static_cast<uint32_t>(round_half_to_even_i(v)), span - 1);
}

// Computes exact MiniCPM-V 4.7 MTMD_POS_TYPE_CANVAS 4D positions (mapped via ZYXT or TYXZ)
// and returns the logical RoPE position advance `n_pos` for subsequent text tokens.
uint32_t build_minicpmv47_canvas_positions(
    const VisualCanvasInfo& canvas,
    uint32_t pos_0,
    bool section_order_zyxt,
    std::vector<int32_t>& out_pos_4d
) {
    const uint32_t origin = (pos_0 > 0) ? (pos_0 - 1) : 0;
    const uint32_t nx = canvas.ref_nx;
    const uint32_t ny = canvas.ref_ny;
    const bool tiled = (canvas.grid_x > 0 && canvas.grid_y > 0);
    const uint32_t canvas_w = tiled ? (canvas.grid_x * nx) : nx;
    const uint32_t canvas_h = tiled ? (canvas.grid_y * ny) : ny;
    const uint32_t n_col = canvas.grid_x;

    auto coord = [&](size_t entry, uint32_t row, uint32_t col) -> std::pair<uint32_t, uint32_t> {
        if (entry == 0) {
            const uint32_t gw = canvas.tiles[0].tok_w;
            const uint32_t gh = canvas.tiles[0].tok_h;
            return {canvas_scale_coord(row, gh, canvas_h), canvas_scale_coord(col, gw, canvas_w)};
        }
        const uint32_t crop = static_cast<uint32_t>(entry - 1);
        return {(crop / n_col) * ny + row, (crop % n_col) * nx + col};
    };

    uint32_t t = pos_0;
    bool seen = false;
    uint32_t prev_h = 0, prev_w = 0;
    auto advance = [&](uint32_t h, uint32_t w) {
        if (seen && (h < prev_h || (h == prev_h && w <= prev_w))) ++t;
        seen = true;
        prev_h = h;
        prev_w = w;
    };

    auto push_pos = [&](uint32_t h, uint32_t w) {
        const int32_t pt = static_cast<int32_t>(t);
        const int32_t py = static_cast<int32_t>(origin + h);
        const int32_t px = static_cast<int32_t>(origin + w);
        const int32_t pz = static_cast<int32_t>(origin);
        if (section_order_zyxt) {
            out_pos_4d.push_back(pz);
            out_pos_4d.push_back(py);
            out_pos_4d.push_back(px);
            out_pos_4d.push_back(pt);
        } else {
            out_pos_4d.push_back(pt);
            out_pos_4d.push_back(py);
            out_pos_4d.push_back(px);
            out_pos_4d.push_back(pz);
        }
    };

    for (size_t entry = 0; entry < canvas.tiles.size(); ++entry) {
        const auto& tm = canvas.tiles[entry];
        const auto [h0, w0] = coord(entry, 0, 0);
        const auto [h1, w1] = coord(entry, tm.tok_h - 1, tm.tok_w - 1);
        advance(h0, w0);
        for (uint32_t r = 0; r < tm.tok_h; ++r) {
            for (uint32_t c = 0; c < tm.tok_w; ++c) {
                const auto [h, w] = coord(entry, r, c);
                push_pos(h, w);
            }
        }
        prev_h = h1;
        prev_w = w1;
        for (uint32_t j = 0; j < tm.n_suffix; ++j) {
            const uint8_t m = tm.suffix_rows[j];
            uint32_t sh = 0, sw = 0;
            if (m == 0) {
                sh = canvas_h; sw = canvas_w;
            } else if (m == 1) {
                sh = (static_cast<uint32_t>(entry) / n_col) * ny;
                sw = (static_cast<uint32_t>(entry) % n_col) * nx;
            } else if (m == 2) {
                auto p = coord(entry, tm.tok_h - 1, tm.tok_w - 1);
                sh = p.first; sw = p.second;
            } else if (m == 3) {
                sh = ((static_cast<uint32_t>(entry) - 1) / n_col + 1) * ny - 1;
                sw = n_col * nx;
            }
            advance(sh, sw);
            push_pos(sh, sw);
        }
    }

    const uint32_t n_canvas = std::max(canvas_w, canvas_h);
    const uint32_t n_kv = (t - pos_0) + 1;
    return std::max(n_canvas, n_kv);
}

// ── Shared Multi-VLM Vision & Hybrid-LLM Helpers (Idefics3 / LFM2 / Qwen3-VL) ──

void bilinear_resize_pos_embd(
    const float* src,
    uint32_t src_side,
    uint32_t dst_w,
    uint32_t dst_h,
    uint32_t dim,
    bool align_corners,
    float* dst
) noexcept {
    if (src_side == dst_w && src_side == dst_h) {
        std::memcpy(dst, src, static_cast<size_t>(dst_w) * dst_h * dim * sizeof(float));
        return;
    }
    const float sy_scale = align_corners
        ? (dst_h > 1 ? static_cast<float>(src_side - 1) / static_cast<float>(dst_h - 1) : 0.0f)
        : (static_cast<float>(src_side) / static_cast<float>(dst_h));
    const float sx_scale = align_corners
        ? (dst_w > 1 ? static_cast<float>(src_side - 1) / static_cast<float>(dst_w - 1) : 0.0f)
        : (static_cast<float>(src_side) / static_cast<float>(dst_w));

    for (uint32_t y = 0; y < dst_h; ++y) {
        float yf = align_corners ? (static_cast<float>(y) * sy_scale)
                                 : ((static_cast<float>(y) + 0.5f) * sy_scale - 0.5f);
        yf = std::clamp(yf, 0.0f, static_cast<float>(src_side - 1));
        const uint32_t y0 = static_cast<uint32_t>(std::floor(yf));
        const uint32_t y1 = std::min(src_side - 1, y0 + 1);
        const float wy1 = yf - static_cast<float>(y0);
        const float wy0 = 1.0f - wy1;

        for (uint32_t x = 0; x < dst_w; ++x) {
            float xf = align_corners ? (static_cast<float>(x) * sx_scale)
                                     : ((static_cast<float>(x) + 0.5f) * sx_scale - 0.5f);
            xf = std::clamp(xf, 0.0f, static_cast<float>(src_side - 1));
            const uint32_t x0 = static_cast<uint32_t>(std::floor(xf));
            const uint32_t x1 = std::min(src_side - 1, x0 + 1);
            const float wx1 = xf - static_cast<float>(x0);
            const float wx0 = 1.0f - wx1;

            const float w00 = wy0 * wx0, w01 = wy0 * wx1, w10 = wy1 * wx0, w11 = wy1 * wx1;
            const float* p00 = src + static_cast<size_t>(y0 * src_side + x0) * dim;
            const float* p01 = src + static_cast<size_t>(y0 * src_side + x1) * dim;
            const float* p10 = src + static_cast<size_t>(y1 * src_side + x0) * dim;
            const float* p11 = src + static_cast<size_t>(y1 * src_side + x1) * dim;
            float* out = dst + static_cast<size_t>(y * dst_w + x) * dim;
            for (uint32_t d = 0; d < dim; ++d) {
                out[d] = w00 * p00[d] + w01 * p01[d] + w10 * p10[d] + w11 * p11[d];
            }
        }
    }
}

// Exact mirror of llama.cpp mtmd_graph::build_patch_merge_permute (Idefics3 scale=4 & LFM2 scale=2):
// Groups each (scale x scale) spatial window in row-major (dy, dx) order into a single merged token.
void patch_merge_permute_rowmajor(
    const float* x,
    uint32_t pos_w,
    uint32_t pos_h,
    uint32_t vh,
    uint32_t scale,
    float* out
) noexcept {
    const uint32_t out_w = pos_w / scale;
    const uint32_t out_h = pos_h / scale;
    const size_t merged_dim = static_cast<size_t>(vh) * scale * scale;
    for (uint32_t gy = 0; gy < out_h; ++gy) {
        for (uint32_t gx = 0; gx < out_w; ++gx) {
            float* dst = out + static_cast<size_t>(gy * out_w + gx) * merged_dim;
            uint32_t sub = 0;
            for (uint32_t dy = 0; dy < scale; ++dy) {
                for (uint32_t dx = 0; dx < scale; ++dx) {
                    const uint32_t pidx = (gy * scale + dy) * pos_w + (gx * scale + dx);
                    std::memcpy(dst + static_cast<size_t>(sub++) * vh,
                                x + static_cast<size_t>(pidx) * vh, vh * sizeof(float));
                }
            }
        }
    }
}

// Qwen3-VL 2D Vision RoPE on 2x2-window-ordered Q or K [n_pos, n_heads, head_dim]
void apply_qwen3vl_vision_rope_2d(
    float* buf,
    uint32_t pos_w,
    uint32_t pos_h,
    uint32_t merge,
    uint32_t n_heads,
    uint32_t head_dim
) noexcept {
    const uint32_t half = head_dim / 2;
    const uint32_t quarter = head_dim / 4;
    float inv_freq[64];
    for (uint32_t k = 0; k < quarter; ++k) {
        inv_freq[k] = std::pow(10000.0f, -2.0f * static_cast<float>(k) / static_cast<float>(half));
    }
    const uint32_t pw = pos_w / merge;
    const uint32_t ph = pos_h / merge;
    uint32_t tok = 0;
    for (uint32_t ty = 0; ty < ph; ++ty) {
        for (uint32_t tx = 0; tx < pw; ++tx) {
            for (uint32_t dy = 0; dy < merge; ++dy) {
                for (uint32_t dx = 0; dx < merge; ++dx) {
                    const float py = static_cast<float>(ty * merge + dy);
                    const float px = static_cast<float>(tx * merge + dx);
                    float cs[64], sn[64];
                    for (uint32_t k = 0; k < quarter; ++k) {
                        const float ay = py * inv_freq[k];
                        const float ax = px * inv_freq[k];
                        cs[k]           = std::cos(ay); sn[k]           = std::sin(ay);
                        cs[k + quarter] = std::cos(ax); sn[k + quarter] = std::sin(ax);
                    }
                    for (uint32_t hh = 0; hh < n_heads; ++hh) {
                        float* v = buf + (static_cast<size_t>(tok) * n_heads + hh) * head_dim;
                        for (uint32_t i = 0; i < half; ++i) {
                            const float x0 = v[i], x1 = v[i + half];
                            v[i]        = x0 * cs[i] - x1 * sn[i];
                            v[i + half] = x0 * sn[i] + x1 * cs[i];
                        }
                    }
                    ++tok;
                }
            }
        }
    }
}

// Interleaved 3D/4D M-RoPE (shared by Qwen3.5 / MiniCPM-V 4.7 and Qwen3-VL)
void apply_interleaved_mrope(
    float* buf,
    uint32_t M,
    uint32_t n_heads,
    uint32_t head_dim,
    uint32_t rope_dims,
    float rope_theta,
    const int32_t mrope_sections[4],
    const int32_t* pos_4d,
    uint32_t rope_base
) noexcept {
    const uint32_t rdims = rope_dims ? rope_dims : head_dim;
    const uint32_t half_rot = rdims / 2;
    float inv_freq[128];
    for (uint32_t i = 0; i < half_rot; ++i) {
        inv_freq[i] = std::pow(rope_theta, -2.0f * static_cast<float>(i) / static_cast<float>(rdims));
    }
    const int32_t sec0 = mrope_sections[0];
    const int32_t sec1 = mrope_sections[1];
    const int32_t sec2 = mrope_sections[2];
    const int32_t sect_dims = std::max<int32_t>(1, sec0 + sec1 + sec2 + mrope_sections[3]);

    for (uint32_t t = 0; t < M; ++t) {
        const float p0 = pos_4d ? static_cast<float>(pos_4d[static_cast<size_t>(t) * 4 + 0]) : static_cast<float>(rope_base + t);
        const float p1 = pos_4d ? static_cast<float>(pos_4d[static_cast<size_t>(t) * 4 + 1]) : static_cast<float>(rope_base + t);
        const float p2 = pos_4d ? static_cast<float>(pos_4d[static_cast<size_t>(t) * 4 + 2]) : static_cast<float>(rope_base + t);
        const float p3 = pos_4d ? static_cast<float>(pos_4d[static_cast<size_t>(t) * 4 + 3]) : 0.0f;
        for (uint32_t hh = 0; hh < n_heads; ++hh) {
            float* v = buf + (static_cast<size_t>(t) * n_heads + hh) * head_dim;
            for (uint32_t i = 0; i < half_rot; ++i) {
                float p = p0;
                if (pos_4d) {
                    const int32_t sector = static_cast<int32_t>(i) % sect_dims;
                    if (sector % 3 == 1 && sector < 3 * sec1)      p = p1;
                    else if (sector % 3 == 2 && sector < 3 * sec2) p = p2;
                    else if (sector % 3 == 0 && sector < 3 * sec0) p = p0;
                    else                                           p = p3;
                }
                const float ang = p * inv_freq[i];
                const float c = std::cos(ang), sn = std::sin(ang);
                const float x0 = v[i], x1 = v[i + half_rot];
                v[i]            = x0 * c - x1 * sn;
                v[i + half_rot] = x0 * sn + x1 * c;
            }
        }
    }
}

// LiquidAI LFM2 causal depthwise ShortConv step (exact mirror of llama.cpp build_lfm_shortconv, 0 mallocs):
// bcx = [B(H) | C(H) | x(H)], cw = [H][Kc] (ggml layout [Kc, H]), cs = [Kc-1][H] (oldest first).
void lfm2_shortconv_step(
    const float* __restrict bcx,
    const float* __restrict cw,
    float* __restrict cs,
    float* __restrict y_out,
    uint32_t H,
    uint32_t Kc
) noexcept {
    const float* B = bcx;
    const float* C = bcx + H;
    const float* X = bcx + static_cast<size_t>(2) * H;
    const uint32_t d_conv = Kc - 1;
    for (uint32_t c = 0; c < H; ++c) {
        const float bx = B[c] * X[c];
        const float* w = cw + static_cast<size_t>(c) * Kc;
        float acc = w[d_conv] * bx;
        for (uint32_t k = 0; k < d_conv; ++k) {
            acc += w[k] * cs[static_cast<size_t>(k) * H + c];
        }
        for (uint32_t k = 0; k + 1 < d_conv; ++k) {
            cs[static_cast<size_t>(k) * H + c] = cs[static_cast<size_t>(k + 1) * H + c];
        }
        if (d_conv > 0) cs[static_cast<size_t>(d_conv - 1) * H + c] = bx;
        y_out[c] = C[c] * acc;
    }
}

} // namespace

// ── EngineImpl ──────────────────────────────────────────────────────────────

prt_status_t EngineImpl::init(const char* gguf_path, const prt_engine_config_t& cfg) {
    config_ = cfg;
    mem_policy_ = resolve_memory_policy(
        cfg.memory_tier,
        cfg.max_dirty_ram_bytes,
        cfg.max_context_tokens,
        cfg.max_image_slices
    );

    prt_status_t st = gguf_.open_mmap(gguf_path);
    if (st != PRT_OK) return st;

    tokenizer_.load_from_gguf(gguf_);
    gguf_.release_tokenizer_metadata(); // Reclaim ~30-40 MB duplicate string arrays on 4GB phones!

    st = parse_hyperparams_and_bind_weights();
    if (st != PRT_OK) return st;

    // Optional external vision mmproj GGUF (e.g. openbmb/MiniCPM-V-4.7-1B mmproj-model-f16.gguf)
    if (cfg.mmproj_gguf_path && cfg.mmproj_gguf_path[0] != '\0') {
        st = mmproj_gguf_.open_mmap(cfg.mmproj_gguf_path);
        if (st != PRT_OK) return st;
        st = bind_external_mmproj();
        if (st != PRT_OK) return st;
    }

    // Always instantiate KleidiAI-pattern Arm64/SIMD CPU fallback first
    cpu_fallback_ = create_kleidiai_cpu_backend(cfg.num_threads);

    switch (cfg.backend) {
        case PRT_BACKEND_CPU_REF:
            backend_ = create_cpu_ref_backend();
            break;
        case PRT_BACKEND_KLEIDIAI_CPU:
            backend_ = create_kleidiai_cpu_backend(cfg.num_threads);
            break;
        case PRT_BACKEND_METAL:
#if defined(__APPLE__)
            backend_ = create_metal_backend(cpu_fallback_.get());
#endif
            if (!backend_) return PRT_ERR_BACKEND_UNAVAILABLE;
            break;
        case PRT_BACKEND_VULKAN:
            backend_ = create_vulkan_backend(cpu_fallback_.get());
            if (!backend_) return PRT_ERR_BACKEND_UNAVAILABLE;
            break;
        case PRT_BACKEND_AUTO:
        default:
#if defined(__APPLE__)
            backend_ = create_metal_backend(cpu_fallback_.get());
#elif defined(__ANDROID__) || defined(__linux__)
            backend_ = create_vulkan_backend(cpu_fallback_.get());
#endif
            if (!backend_) {
                backend_ = create_kleidiai_cpu_backend(cfg.num_threads);
            }
            break;
    }

    backend_->register_mmap_weights(gguf_.mmap_base(), gguf_.mmap_size());

    // Optional whole-model resident single-command-buffer graph (e.g. Vulkan layer fusion).
    // Restricted to standard dense causal Transformer backbones (excludes Qwen3.5 DeltaNet,
    // LFM2 ShortConv, and Qwen3-VL 3D IMRoPE + DeepStack visual injection).
    if (!hp_.hybrid_qwen35 && !hp_.hybrid_lfm2 && !hp_.use_imrope && hp_.n_deepstack_layers == 0 &&
        backend_->type() == PRT_BACKEND_VULKAN &&
        output_norm_ && output_weight_ && !llm_layers_.empty()) {
        std::vector<LlmLayerGraphDesc> gl(hp_.n_layers);
        for (uint32_t l = 0; l < hp_.n_layers; ++l) {
            const auto& lw = llm_layers_[l];
            auto ref = [](const TensorView* tv) -> GraphTensorRef {
                return tv ? GraphTensorRef{tv->type, tv->data} : GraphTensorRef{};
            };
            gl[l].attn_norm = ref(lw.attn_norm);
            gl[l].wq        = ref(lw.wq);
            gl[l].wk        = ref(lw.wk);
            gl[l].wv        = ref(lw.wv);
            gl[l].bq        = ref(lw.bq);
            gl[l].bk        = ref(lw.bk);
            gl[l].bv        = ref(lw.bv);
            gl[l].q_norm    = ref(lw.q_norm);
            gl[l].k_norm    = ref(lw.k_norm);
            gl[l].wo        = ref(lw.wo);
            gl[l].ffn_norm  = ref(lw.ffn_norm);
            gl[l].w_gate    = ref(lw.w_gate);
            gl[l].w_up      = ref(lw.w_up);
            gl[l].w_down    = ref(lw.w_down);
        }
        LlmModelGraphDesc gd {};
        gd.n_layers = hp_.n_layers;
        gd.hidden_dim = hp_.hidden_dim;
        gd.ffn_dim = hp_.ffn_dim;
        gd.n_heads = hp_.n_heads;
        gd.n_kv_heads = hp_.n_kv_heads;
        gd.head_dim = hp_.head_dim;
        gd.vocab_size = hp_.vocab_size;
        gd.rms_eps = hp_.rms_eps;
        gd.rope_theta = hp_.rope_theta;
        gd.rope_neox = hp_.rope_neox;
        gd.scale_depth_factor = hp_.scale_depth_factor;
        gd.logit_scale = hp_.logit_scale;
        gd.layers = gl.data();
        gd.output_norm = {output_norm_->type, output_norm_->data};
        gd.output_weight = {output_weight_->type, output_weight_->data};

        const uint64_t gpu_budget = (mem_policy_.tier == PRT_MEM_TIER_4GB_STRICT)
            ? (175ULL * 1024ULL * 1024ULL)
            : (mem_policy_.max_dirty_ram_bytes / 2ULL);
        backend_->prepare_llm_graph(gd, mem_policy_.default_context_tokens, 64u, gpu_budget);
    }

    // Optional NPU Vision Offload (CoreML ANE on iOS/macOS, Qualcomm QNN HTP plugin on Snapdragon)
    if (hp_.has_vision) {
        if (cfg.vision_accel == PRT_VISION_ACCEL_COREML_ANE ||
            (cfg.vision_accel == PRT_VISION_ACCEL_AUTO && cfg.coreml_vit_bundle_path)) {
#if defined(__APPLE__)
            auto ane = create_coreml_ane_accelerator(cfg.coreml_vit_bundle_path);
            if (ane && ane->is_available()) vision_accel_ = std::move(ane);
#endif
        } else if (cfg.vision_accel == PRT_VISION_ACCEL_QNN_HTP ||
                   (cfg.vision_accel == PRT_VISION_ACCEL_AUTO && cfg.qnn_plugin_lib_path)) {
            auto qnn = create_qnn_htp_plugin_accelerator(cfg.qnn_plugin_lib_path);
            if (qnn && qnn->is_available()) vision_accel_ = std::move(qnn);
        }
    }

    return PRT_OK;
}

prt_status_t EngineImpl::parse_hyperparams_and_bind_weights() {
    hp_ = ModelHyperparams{};
    const std::string arch = gguf_.get_string("general.architecture", "llama");
    hp_.arch_name = arch;

    if (arch.find("minicpm") != std::string::npos) {
        hp_.family = PRT_FAMILY_MINICPM_V;
    } else if (arch.find("qwen") != std::string::npos) {
        hp_.family = PRT_FAMILY_QWEN3_VL;
    } else if (arch.find("lfm") != std::string::npos) {
        hp_.family = PRT_FAMILY_LFM2_VL;
    } else if (arch.find("smolvlm") != std::string::npos || arch.find("gemma") != std::string::npos) {
        hp_.family = PRT_FAMILY_SMOLVLM2;
    } else if (arch == "llama" || arch == "pocketrt_vlm") {
        hp_.family = PRT_FAMILY_MINICPM_V;
    } else {
        return PRT_ERR_UNSUPPORTED_ARCH;
    }

    auto key = [&](const std::string& suffix) { return arch + "." + suffix; };

    tok_embd_ = gguf_.find_tensor("token_embd.weight");
    output_norm_ = gguf_.find_tensor("output_norm.weight");
    if (!output_norm_) output_norm_ = gguf_.find_tensor("token_embd_norm.weight"); // LiquidAI LFM2
    output_weight_ = gguf_.find_tensor("output.weight");
    if (!output_weight_) output_weight_ = tok_embd_; // tied embeddings (MiniCPM / Qwen / LFM2 / SmolVLM)

    if (!tok_embd_ || !output_norm_ || !output_weight_) {
        return PRT_ERR_CORRUPT_GGUF;
    }

    hp_.hidden_dim = static_cast<uint32_t>(gguf_.get_u64(key("embedding_length"), tok_embd_->dims[0]));
    hp_.vocab_size = static_cast<uint32_t>(tok_embd_->dims[1]);
    hp_.n_layers   = static_cast<uint32_t>(gguf_.get_u64(key("block_count"), 0));
    hp_.ffn_dim    = static_cast<uint32_t>(gguf_.get_u64(key("feed_forward_length"), hp_.hidden_dim * 4));
    hp_.n_heads    = static_cast<uint32_t>(gguf_.get_u64(key("attention.head_count"), 1));
    hp_.n_kv_heads = static_cast<uint32_t>(gguf_.get_u64(key("attention.head_count_kv"), hp_.n_heads));
    if (const auto* kv_arr = gguf_.get_int_array(key("attention.head_count_kv")); kv_arr && !kv_arr->empty()) {
        uint32_t max_kv = 0;
        for (int64_t v : *kv_arr) if (v > 0) max_kv = std::max(max_kv, static_cast<uint32_t>(v));
        if (max_kv > 0) hp_.n_kv_heads = max_kv;
    }
    hp_.head_dim   = static_cast<uint32_t>(gguf_.get_u64(key("attention.key_length"), hp_.hidden_dim / std::max(1u, hp_.n_heads)));
    hp_.rms_eps    = gguf_.get_f32(key("attention.layer_norm_rms_epsilon"), 1e-5f);
    hp_.rope_theta = gguf_.get_f32(key("rope.freq_base"), 10000.0f);
    hp_.scale_emb  = gguf_.get_f32(key("embedding_scale"), 1.0f);

    // llama.cpp converters permute Q/K for LLaMA-family & MiniCPM checkpoints -> interleaved (NORM) RoPE;
    // Qwen2 / Qwen2.5 / Qwen3 / Qwen3-VL / Qwen3.5 / LFM2 keep rotate-half (NEOX) RoPE.
    hp_.rope_neox = !(arch == "llama" || arch == "minicpm" || arch == "pocketrt_vlm");

    // Qwen3-VL 3D IMRoPE + DeepStack visual injection metadata
    if (arch == "qwen3vl") {
        hp_.use_imrope = true;
        hp_.rope_section_order_zyxt = false;
        hp_.n_deepstack_layers = static_cast<uint32_t>(gguf_.get_u64(key("n_deepstack_layers"), 0));
        if (const auto* secs = gguf_.get_int_array(key("rope.dimension_sections")); secs && secs->size() >= 3) {
            for (size_t i = 0; i < 4; ++i) hp_.mrope_sections[i] = (i < secs->size()) ? static_cast<int32_t>((*secs)[i]) : 0;
        } else {
            hp_.mrope_sections[0] = 24; hp_.mrope_sections[1] = 20; hp_.mrope_sections[2] = 20; hp_.mrope_sections[3] = 0;
        }
    }

    // GGUF `residual_scale` already equals scale_depth / sqrt(n_layers) (see llama.cpp convert_hf_to_gguf MiniCPM)
    const float residual_scale = gguf_.get_f32(key("residual_scale"), 0.0f);
    if (residual_scale > 0.0f) {
        hp_.scale_depth_factor = residual_scale;
    }
    // GGUF `logit_scale` = hidden_size / dim_model_base; logits are multiplied by its reciprocal
    const float gguf_logit_scale = gguf_.get_f32(key("logit_scale"), 0.0f);
    const float dim_model_base = gguf_.get_f32(key("dim_model_base"), 0.0f);
    if (gguf_logit_scale > 0.0f) {
        hp_.logit_scale = 1.0f / gguf_logit_scale;
    } else if (dim_model_base > 0.0f && hp_.hidden_dim > 0) {
        hp_.logit_scale = 1.0f / (static_cast<float>(hp_.hidden_dim) / dim_model_base);
    }

    if (hp_.n_layers == 0 || hp_.hidden_dim == 0 || (hp_.head_dim % QK8_0) != 0) {
        return PRT_ERR_CORRUPT_GGUF;
    }

    if (arch == "qwen35") {
        prt_status_t hst = bind_qwen35_hybrid_layers();
        if (hst != PRT_OK) return hst;
    } else if (arch == "lfm2") {
        prt_status_t hst = bind_lfm2_hybrid_layers();
        if (hst != PRT_OK) return hst;
    } else {
    llm_layers_.resize(hp_.n_layers);
    for (uint32_t l = 0; l < hp_.n_layers; ++l) {
        char pfx[32];
        std::snprintf(pfx, sizeof(pfx), "blk.%u.", l);
        std::string p(pfx);
        auto& lw = llm_layers_[l];
        lw.attn_norm = gguf_.find_tensor(p + "attn_norm.weight");
        lw.wq        = gguf_.find_tensor(p + "attn_q.weight");
        lw.wk        = gguf_.find_tensor(p + "attn_k.weight");
        lw.wv        = gguf_.find_tensor(p + "attn_v.weight");
        lw.bq        = gguf_.find_tensor(p + "attn_q.bias");
        lw.bk        = gguf_.find_tensor(p + "attn_k.bias");
        lw.bv        = gguf_.find_tensor(p + "attn_v.bias");
        lw.q_norm    = gguf_.find_tensor(p + "attn_q_norm.weight");
        lw.k_norm    = gguf_.find_tensor(p + "attn_k_norm.weight");
        lw.wo        = gguf_.find_tensor(p + "attn_output.weight");
        lw.ffn_norm  = gguf_.find_tensor(p + "ffn_norm.weight");
        lw.w_gate    = gguf_.find_tensor(p + "ffn_gate.weight");
        lw.w_up      = gguf_.find_tensor(p + "ffn_up.weight");
        lw.w_down    = gguf_.find_tensor(p + "ffn_down.weight");
        if (!lw.attn_norm || !lw.wq || !lw.wk || !lw.wv || !lw.wo ||
            !lw.ffn_norm || !lw.w_gate || !lw.w_up || !lw.w_down) {
            return PRT_ERR_CORRUPT_GGUF;
        }
    }
    } // non-hybrid

    // Bind optional embedded Vision Tower + Spatial Merge Projector
    vis_patch_w_  = gguf_.find_tensor("v.patch_embd.weight");
    vis_pos_embd_ = gguf_.find_tensor("v.position_embd.weight");
    mm_proj_w_    = gguf_.find_tensor("mm.0.weight");
    if (vis_patch_w_ && mm_proj_w_) {
        hp_.has_vision       = true;
        hp_.vis_projector    = VisionProjectorType::EmbeddedLegacy;
        hp_.vis_image_size   = static_cast<uint32_t>(gguf_.get_u64("vision.image_size", 224));
        hp_.vis_patch_size   = static_cast<uint32_t>(gguf_.get_u64("vision.patch_size", 14));
        hp_.vis_hidden_dim   = static_cast<uint32_t>(gguf_.get_u64("vision.embedding_length", vis_patch_w_->dims[1]));
        hp_.vis_ffn_dim      = static_cast<uint32_t>(gguf_.get_u64("vision.feed_forward_length", hp_.vis_hidden_dim * 4));
        hp_.vis_n_layers     = static_cast<uint32_t>(gguf_.get_u64("vision.block_count", 0));
        hp_.vis_n_heads      = static_cast<uint32_t>(gguf_.get_u64("vision.attention.head_count", 4));
        hp_.vis_spatial_merge= static_cast<uint32_t>(gguf_.get_u64("vision.spatial_merge_size", 2));
        hp_.vis_ln_eps       = gguf_.get_f32("vision.layer_norm_epsilon", 1e-6f);

        if (const auto* m = gguf_.get_float_array("vision.image_mean"); m && m->size() == 3) {
            for (int c = 0; c < 3; ++c) hp_.image_mean[c] = (*m)[c];
        }
        if (const auto* s = gguf_.get_float_array("vision.image_std"); s && s->size() == 3) {
            for (int c = 0; c < 3; ++c) hp_.image_inv_std[c] = (*s)[c] > 0.0f ? (1.0f / (*s)[c]) : 1.0f;
        }

        vis_layers_.resize(hp_.vis_n_layers);
        for (uint32_t l = 0; l < hp_.vis_n_layers; ++l) {
            char pfx[32];
            std::snprintf(pfx, sizeof(pfx), "v.blk.%u.", l);
            std::string p(pfx);
            auto& vw = vis_layers_[l];
            vw.ln1_w = gguf_.find_tensor(p + "ln1.weight");
            vw.ln1_b = gguf_.find_tensor(p + "ln1.bias");
            vw.wq    = gguf_.find_tensor(p + "attn_q.weight");
            vw.wk    = gguf_.find_tensor(p + "attn_k.weight");
            vw.wv    = gguf_.find_tensor(p + "attn_v.weight");
            vw.wo    = gguf_.find_tensor(p + "attn_out.weight");
            vw.ln2_w = gguf_.find_tensor(p + "ln2.weight");
            vw.ln2_b = gguf_.find_tensor(p + "ln2.bias");
            vw.fc1_w = gguf_.find_tensor(p + "ffn_up.weight");
            vw.fc2_w = gguf_.find_tensor(p + "ffn_down.weight");
            if (!vw.ln1_w || !vw.wq || !vw.wk || !vw.wv || !vw.wo || !vw.ln2_w || !vw.fc1_w || !vw.fc2_w) {
                return PRT_ERR_CORRUPT_GGUF;
            }
        }
    }

    return PRT_OK;
}

prt_status_t EngineImpl::bind_qwen35_hybrid_layers() {
    const std::string a = "qwen35.";
    hp_.hybrid_qwen35   = true;
    hp_.rope_neox       = true;
    hp_.rope_dims       = static_cast<uint32_t>(gguf_.get_u64(a + "rope.dimension_count", hp_.head_dim));
    if (const auto* secs = gguf_.get_int_array(a + "rope.dimension_sections"); secs && secs->size() >= 3) {
        for (size_t i = 0; i < 4; ++i) hp_.mrope_sections[i] = (i < secs->size()) ? static_cast<int32_t>((*secs)[i]) : 0;
    }
    hp_.rope_section_order_zyxt = (gguf_.get_string(a + "rope.section_order", "tyxz") == "zyxt");
    hp_.ssm_conv_kernel = static_cast<uint32_t>(gguf_.get_u64(a + "ssm.conv_kernel", 4));
    hp_.ssm_head_k_dim  = static_cast<uint32_t>(gguf_.get_u64(a + "ssm.state_size", 128));
    hp_.ssm_n_k_heads   = static_cast<uint32_t>(gguf_.get_u64(a + "ssm.group_count", 16));
    hp_.ssm_n_v_heads   = static_cast<uint32_t>(gguf_.get_u64(a + "ssm.time_step_rank", 16));
    const uint32_t inner = static_cast<uint32_t>(gguf_.get_u64(a + "ssm.inner_size", hp_.ssm_n_v_heads * hp_.ssm_head_k_dim));
    hp_.ssm_head_v_dim  = inner / std::max(1u, hp_.ssm_n_v_heads);
    if (hp_.ssm_head_v_dim != hp_.ssm_head_k_dim || (hp_.ssm_n_v_heads % hp_.ssm_n_k_heads) != 0 ||
        (hp_.rope_dims % 2) != 0 || hp_.rope_dims > hp_.head_dim) {
        return PRT_ERR_UNSUPPORTED_ARCH;
    }

    // Recurrent layer map: explicit bool array, else every `full_attention_interval`-th layer is full attention
    hp_.is_recurrent.assign(hp_.n_layers, 0);
    const auto* rec = gguf_.get_int_array(a + "attention.recurrent_layers");
    const uint32_t interval = static_cast<uint32_t>(gguf_.get_u64(a + "full_attention_interval", 4));
    for (uint32_t l = 0; l < hp_.n_layers; ++l) {
        hp_.is_recurrent[l] = (rec && l < rec->size()) ? ((*rec)[l] != 0) : (((l + 1) % interval) != 0);
    }
    hp_.layer_slot.assign(hp_.n_layers, 0);
    hp_.n_rec_layers = hp_.n_attn_layers = 0;
    for (uint32_t l = 0; l < hp_.n_layers; ++l) {
        hp_.layer_slot[l] = hp_.is_recurrent[l] ? hp_.n_rec_layers++ : hp_.n_attn_layers++;
    }

    llm_layers_.assign(hp_.n_layers, LLMLayerWeights{});
    for (uint32_t l = 0; l < hp_.n_layers; ++l) {
        char pfx[32];
        std::snprintf(pfx, sizeof(pfx), "blk.%u.", l);
        const std::string p(pfx);
        auto& lw = llm_layers_[l];
        lw.attn_norm      = gguf_.find_tensor(p + "attn_norm.weight");
        lw.post_attn_norm = gguf_.find_tensor(p + "post_attention_norm.weight");
        lw.w_gate         = gguf_.find_tensor(p + "ffn_gate.weight");
        lw.w_up           = gguf_.find_tensor(p + "ffn_up.weight");
        lw.w_down         = gguf_.find_tensor(p + "ffn_down.weight");
        if (!lw.attn_norm || !lw.post_attn_norm || !lw.w_gate || !lw.w_up || !lw.w_down) return PRT_ERR_CORRUPT_GGUF;
        if (hp_.is_recurrent[l]) {
            lw.ssm_qkv     = gguf_.find_tensor(p + "attn_qkv.weight");
            lw.ssm_z       = gguf_.find_tensor(p + "attn_gate.weight");
            lw.ssm_alpha   = gguf_.find_tensor(p + "ssm_alpha.weight");
            lw.ssm_beta    = gguf_.find_tensor(p + "ssm_beta.weight");
            lw.ssm_a       = gguf_.find_tensor(p + "ssm_a");
            lw.ssm_dt_bias = gguf_.find_tensor(p + "ssm_dt.bias");
            lw.ssm_conv1d  = gguf_.find_tensor(p + "ssm_conv1d.weight");
            lw.ssm_norm    = gguf_.find_tensor(p + "ssm_norm.weight");
            lw.ssm_out     = gguf_.find_tensor(p + "ssm_out.weight");
            if (!lw.ssm_qkv || !lw.ssm_z || !lw.ssm_alpha || !lw.ssm_beta || !lw.ssm_a || !lw.ssm_dt_bias ||
                !lw.ssm_conv1d || !lw.ssm_norm || !lw.ssm_out ||
                lw.ssm_a->type != TensorType::F32 || lw.ssm_dt_bias->type != TensorType::F32 ||
                lw.ssm_conv1d->type != TensorType::F32 || lw.ssm_norm->type != TensorType::F32) {
                return PRT_ERR_CORRUPT_GGUF;
            }
        } else {
            lw.wq     = gguf_.find_tensor(p + "attn_q.weight");
            lw.wk     = gguf_.find_tensor(p + "attn_k.weight");
            lw.wv     = gguf_.find_tensor(p + "attn_v.weight");
            lw.wo     = gguf_.find_tensor(p + "attn_output.weight");
            lw.q_norm = gguf_.find_tensor(p + "attn_q_norm.weight");
            lw.k_norm = gguf_.find_tensor(p + "attn_k_norm.weight");
            if (!lw.wq || !lw.wk || !lw.wv || !lw.wo || !lw.q_norm || !lw.k_norm) return PRT_ERR_CORRUPT_GGUF;
        }
    }
    return PRT_OK;
}

prt_status_t EngineImpl::bind_lfm2_hybrid_layers() {
    const std::string a = "lfm2.";
    hp_.hybrid_lfm2    = true;
    hp_.rope_neox      = true;
    hp_.ssm_conv_kernel = static_cast<uint32_t>(gguf_.get_u64(a + "shortconv.l_cache", 3));
    if (hp_.ssm_conv_kernel < 2) return PRT_ERR_UNSUPPORTED_ARCH;

    const auto* kv_arr = gguf_.get_int_array(a + "attention.head_count_kv");
    hp_.is_recurrent.assign(hp_.n_layers, 0);
    hp_.layer_slot.assign(hp_.n_layers, 0);
    hp_.n_rec_layers = 0;
    hp_.n_attn_layers = 0;
    for (uint32_t l = 0; l < hp_.n_layers; ++l) {
        const bool is_sc = (kv_arr && l < kv_arr->size()) ? ((*kv_arr)[l] == 0) : false;
        hp_.is_recurrent[l] = is_sc ? 1 : 0;
        hp_.layer_slot[l] = is_sc ? hp_.n_rec_layers++ : hp_.n_attn_layers++;
    }

    llm_layers_.assign(hp_.n_layers, LLMLayerWeights{});
    for (uint32_t l = 0; l < hp_.n_layers; ++l) {
        char pfx[32];
        std::snprintf(pfx, sizeof(pfx), "blk.%u.", l);
        const std::string p(pfx);
        auto& lw = llm_layers_[l];
        lw.attn_norm = gguf_.find_tensor(p + "attn_norm.weight");
        lw.ffn_norm  = gguf_.find_tensor(p + "ffn_norm.weight");
        lw.w_gate    = gguf_.find_tensor(p + "ffn_gate.weight");
        lw.w_up      = gguf_.find_tensor(p + "ffn_up.weight");
        lw.w_down    = gguf_.find_tensor(p + "ffn_down.weight");
        if (!lw.attn_norm || !lw.ffn_norm || !lw.w_gate || !lw.w_up || !lw.w_down) return PRT_ERR_CORRUPT_GGUF;
        if (hp_.is_recurrent[l]) {
            lw.sc_conv     = gguf_.find_tensor(p + "shortconv.conv.weight");
            lw.sc_in_proj  = gguf_.find_tensor(p + "shortconv.in_proj.weight");
            lw.sc_out_proj = gguf_.find_tensor(p + "shortconv.out_proj.weight");
            if (!lw.sc_conv || !lw.sc_in_proj || !lw.sc_out_proj || lw.sc_conv->type != TensorType::F32) {
                return PRT_ERR_CORRUPT_GGUF;
            }
        } else {
            lw.wq     = gguf_.find_tensor(p + "attn_q.weight");
            lw.wk     = gguf_.find_tensor(p + "attn_k.weight");
            lw.wv     = gguf_.find_tensor(p + "attn_v.weight");
            lw.wo     = gguf_.find_tensor(p + "attn_output.weight");
            lw.q_norm = gguf_.find_tensor(p + "attn_q_norm.weight");
            lw.k_norm = gguf_.find_tensor(p + "attn_k_norm.weight");
            if (!lw.wq || !lw.wk || !lw.wv || !lw.wo || !lw.q_norm || !lw.k_norm) {
                return PRT_ERR_CORRUPT_GGUF;
            }
        }
    }
    return PRT_OK;
}

prt_status_t EngineImpl::bind_external_mmproj() {
    const std::string proj_type = mmproj_gguf_.get_string("clip.projector_type", "");
    if (proj_type == "minicpmv4_7" || proj_type == "minicpmv4_6" || proj_type == "minicpm_ocr_1_0") {
        hp_.vis_projector = VisionProjectorType::MiniCPMV47;
        hp_.family = PRT_FAMILY_MINICPM_V;
    } else if (proj_type == "idefics3") {
        hp_.vis_projector = VisionProjectorType::Idefics3;
        hp_.family = PRT_FAMILY_SMOLVLM2;
    } else if (proj_type == "lfm2") {
        hp_.vis_projector = VisionProjectorType::LFM2;
        hp_.family = PRT_FAMILY_LFM2_VL;
    } else if (proj_type == "qwen3vl_merger") {
        hp_.vis_projector = VisionProjectorType::Qwen3VL;
        hp_.family = PRT_FAMILY_QWEN3_VL;
    } else {
        return PRT_ERR_UNSUPPORTED_ARCH;
    }

    hp_.has_vision        = true;
    hp_.vis_minicpmv47    = (hp_.vis_projector == VisionProjectorType::MiniCPMV47);
    hp_.vis_image_size    = static_cast<uint32_t>(mmproj_gguf_.get_u64("clip.vision.image_size", 448));
    hp_.vis_patch_size    = static_cast<uint32_t>(mmproj_gguf_.get_u64("clip.vision.patch_size", 14));
    hp_.vis_hidden_dim    = static_cast<uint32_t>(mmproj_gguf_.get_u64("clip.vision.embedding_length", 1152));
    hp_.vis_ffn_dim       = static_cast<uint32_t>(mmproj_gguf_.get_u64("clip.vision.feed_forward_length", 4304));
    hp_.vis_n_layers      = static_cast<uint32_t>(mmproj_gguf_.get_u64("clip.vision.block_count", 27));
    hp_.vis_n_heads       = static_cast<uint32_t>(mmproj_gguf_.get_u64("clip.vision.attention.head_count", 16));
    const uint64_t def_merge = (hp_.vis_projector == VisionProjectorType::Qwen3VL || hp_.vis_projector == VisionProjectorType::LFM2) ? 2 : 4;
    hp_.vis_spatial_merge = static_cast<uint32_t>(mmproj_gguf_.get_u64("clip.vision.projector.scale_factor",
        mmproj_gguf_.get_u64("clip.vision.spatial_merge_size", def_merge)));
    hp_.vis_max_slice_nums= static_cast<uint32_t>(mmproj_gguf_.get_u64("clip.vision.max_slice_nums", 9));
    hp_.vis_ln_eps        = mmproj_gguf_.get_f32("clip.vision.attention.layer_norm_epsilon", 1e-6f);

    if (const auto* wa = mmproj_gguf_.get_int_array("clip.vision.wa_layer_indexes"); wa && !wa->empty()) {
        hp_.vis_insert_layer_id = static_cast<uint32_t>((*wa)[0]);
    } else {
        hp_.vis_insert_layer_id = 6;
    }
    if (const auto* m = mmproj_gguf_.get_float_array("clip.vision.image_mean"); m && m->size() >= 3) {
        for (int c = 0; c < 3; ++c) hp_.image_mean[c] = (*m)[c];
    }
    if (const auto* s = mmproj_gguf_.get_float_array("clip.vision.image_std"); s && s->size() >= 3) {
        for (int c = 0; c < 3; ++c) hp_.image_inv_std[c] = (*s)[c] > 0.0f ? (1.0f / (*s)[c]) : 1.0f;
    }

    const uint32_t proj_dim = static_cast<uint32_t>(mmproj_gguf_.get_u64("clip.vision.projection_dim", hp_.hidden_dim));
    if (proj_dim != hp_.hidden_dim || hp_.vis_n_layers == 0 || hp_.vis_hidden_dim == 0) {
        return PRT_ERR_CORRUPT_GGUF;
    }

    vis_patch_w_   = mmproj_gguf_.find_tensor("v.patch_embd.weight");
    vis_patch_w1_  = mmproj_gguf_.find_tensor("v.patch_embd.weight.1");
    vis_patch_b_   = mmproj_gguf_.find_tensor("v.patch_embd.bias");
    vis_pos_embd_  = mmproj_gguf_.find_tensor("v.position_embd.weight");
    vis_post_ln_w_ = mmproj_gguf_.find_tensor("v.post_ln.weight");
    vis_post_ln_b_ = mmproj_gguf_.find_tensor("v.post_ln.bias");
    if (!vis_patch_w_ || !vis_pos_embd_) return PRT_ERR_CORRUPT_GGUF;

    // Bind per-layer vision transformer blocks (handles separate Q/K/V, fused QKV, and legacy swapped ffn_up/down)
    vis_layers_.assign(hp_.vis_n_layers, VisionLayerWeights{});
    uint32_t ds_found = 0;
    for (uint32_t l = 0; l < hp_.vis_n_layers; ++l) {
        char pfx[32];
        std::snprintf(pfx, sizeof(pfx), "v.blk.%u.", l);
        const std::string p(pfx);
        auto& vw = vis_layers_[l];
        vw.ln1_w = mmproj_gguf_.find_tensor(p + "ln1.weight");
        vw.ln1_b = mmproj_gguf_.find_tensor(p + "ln1.bias");
        vw.wq    = mmproj_gguf_.find_tensor(p + "attn_q.weight");
        vw.qb    = mmproj_gguf_.find_tensor(p + "attn_q.bias");
        vw.wk    = mmproj_gguf_.find_tensor(p + "attn_k.weight");
        vw.kb    = mmproj_gguf_.find_tensor(p + "attn_k.bias");
        vw.wv    = mmproj_gguf_.find_tensor(p + "attn_v.weight");
        vw.vb    = mmproj_gguf_.find_tensor(p + "attn_v.bias");
        vw.wqkv  = mmproj_gguf_.find_tensor(p + "attn_qkv.weight");
        vw.qkvb  = mmproj_gguf_.find_tensor(p + "attn_qkv.bias");
        vw.wo    = mmproj_gguf_.find_tensor(p + "attn_out.weight");
        vw.ob    = mmproj_gguf_.find_tensor(p + "attn_out.bias");
        vw.ln2_w = mmproj_gguf_.find_tensor(p + "ln2.weight");
        vw.ln2_b = mmproj_gguf_.find_tensor(p + "ln2.bias");
        const TensorView* f_up_w = mmproj_gguf_.find_tensor(p + "ffn_up.weight");
        const TensorView* f_up_b = mmproj_gguf_.find_tensor(p + "ffn_up.bias");
        const TensorView* f_dn_w = mmproj_gguf_.find_tensor(p + "ffn_down.weight");
        const TensorView* f_dn_b = mmproj_gguf_.find_tensor(p + "ffn_down.bias");
        // Auto-detect swapped legacy clip-converter naming (e.g. SmolVLM2 idefics3): fc1 must map vh -> vff!
        if (f_up_w && f_dn_w && f_up_w->dims[0] != hp_.vis_hidden_dim && f_dn_w->dims[0] == hp_.vis_hidden_dim) {
            vw.fc1_w = f_dn_w; vw.fc1_b = f_dn_b;
            vw.fc2_w = f_up_w; vw.fc2_b = f_up_b;
        } else {
            vw.fc1_w = f_up_w; vw.fc1_b = f_up_b;
            vw.fc2_w = f_dn_w; vw.fc2_b = f_dn_b;
        }
        const bool has_qkv = (vw.wqkv != nullptr) || (vw.wq && vw.wk && vw.wv);
        if (!vw.ln1_w || !has_qkv || !vw.wo || !vw.ln2_w || !vw.fc1_w || !vw.fc2_w) {
            return PRT_ERR_CORRUPT_GGUF;
        }
        if (hp_.vis_projector == VisionProjectorType::Qwen3VL) {
            char dsp[32];
            std::snprintf(dsp, sizeof(dsp), "v.deepstack.%u.", l);
            const std::string ds(dsp);
            vw.ds_norm_w = mmproj_gguf_.find_tensor(ds + "norm.weight");
            vw.ds_norm_b = mmproj_gguf_.find_tensor(ds + "norm.bias");
            vw.ds_fc1_w  = mmproj_gguf_.find_tensor(ds + "fc1.weight");
            vw.ds_fc1_b  = mmproj_gguf_.find_tensor(ds + "fc1.bias");
            vw.ds_fc2_w  = mmproj_gguf_.find_tensor(ds + "fc2.weight");
            vw.ds_fc2_b  = mmproj_gguf_.find_tensor(ds + "fc2.bias");
            if (vw.has_deepstack()) ++ds_found;
        }
    }

    // Bind projector-specific merger weights
    if (hp_.vis_projector == VisionProjectorType::MiniCPMV47) {
        if (hp_.vis_spatial_merge != 2 && hp_.vis_spatial_merge != 4) return PRT_ERR_CORRUPT_GGUF;
        mm_input_norm_w_ = mmproj_gguf_.find_tensor("mm.input_norm.weight");
        mm_input_norm_b_ = mmproj_gguf_.find_tensor("mm.input_norm.bias");
        mm_up_w_         = mmproj_gguf_.find_tensor("mm.up.weight");
        mm_up_b_         = mmproj_gguf_.find_tensor("mm.up.bias");
        mm_down_w_       = mmproj_gguf_.find_tensor("mm.down.weight");
        mm_down_b_       = mmproj_gguf_.find_tensor("mm.down.bias");
        vis_tok_embd_sep_= mmproj_gguf_.find_tensor("v.tok_embd_sep");
        if (!mm_input_norm_w_ || !mm_up_w_ || !mm_down_w_) return PRT_ERR_CORRUPT_GGUF;

        if (hp_.vis_spatial_merge == 4) {
            auto& vm = vit_merger_;
            vm.ln1_w     = mmproj_gguf_.find_tensor("v.vit_merger.ln1.weight");
            vm.ln1_b     = mmproj_gguf_.find_tensor("v.vit_merger.ln1.bias");
            vm.wq        = mmproj_gguf_.find_tensor("v.vit_merger.attn_q.weight");
            vm.qb        = mmproj_gguf_.find_tensor("v.vit_merger.attn_q.bias");
            vm.wk        = mmproj_gguf_.find_tensor("v.vit_merger.attn_k.weight");
            vm.kb        = mmproj_gguf_.find_tensor("v.vit_merger.attn_k.bias");
            vm.wv        = mmproj_gguf_.find_tensor("v.vit_merger.attn_v.weight");
            vm.vb        = mmproj_gguf_.find_tensor("v.vit_merger.attn_v.bias");
            vm.wo        = mmproj_gguf_.find_tensor("v.vit_merger.attn_out.weight");
            vm.ob        = mmproj_gguf_.find_tensor("v.vit_merger.attn_out.bias");
            vm.ds_ln_w   = mmproj_gguf_.find_tensor("v.vit_merger.ds_ln.weight");
            vm.ds_ln_b   = mmproj_gguf_.find_tensor("v.vit_merger.ds_ln.bias");
            vm.ds_up_w   = mmproj_gguf_.find_tensor("v.vit_merger.ds_ffn_up.weight");
            vm.ds_up_b   = mmproj_gguf_.find_tensor("v.vit_merger.ds_ffn_up.bias");
            vm.ds_down_w = mmproj_gguf_.find_tensor("v.vit_merger.ds_ffn_down.weight");
            vm.ds_down_b = mmproj_gguf_.find_tensor("v.vit_merger.ds_ffn_down.bias");
            if (!vm.ln1_w || !vm.wq || !vm.wk || !vm.wv || !vm.wo || !vm.ds_ln_w || !vm.ds_up_w || !vm.ds_down_w) {
                return PRT_ERR_CORRUPT_GGUF;
            }
        }
    } else if (hp_.vis_projector == VisionProjectorType::Idefics3) {
        mm_proj_w_ = mmproj_gguf_.find_tensor("mm.model.fc.weight");
        if (!mm_proj_w_) return PRT_ERR_CORRUPT_GGUF;
    } else if (hp_.vis_projector == VisionProjectorType::LFM2) {
        mm_input_norm_w_ = mmproj_gguf_.find_tensor("mm.input_norm.weight");
        mm_input_norm_b_ = mmproj_gguf_.find_tensor("mm.input_norm.bias");
        mm_up_w_         = mmproj_gguf_.find_tensor("mm.1.weight");
        mm_up_b_         = mmproj_gguf_.find_tensor("mm.1.bias");
        mm_down_w_       = mmproj_gguf_.find_tensor("mm.2.weight");
        mm_down_b_       = mmproj_gguf_.find_tensor("mm.2.bias");
        if (!mm_up_w_ || !mm_down_w_) return PRT_ERR_CORRUPT_GGUF;
    } else if (hp_.vis_projector == VisionProjectorType::Qwen3VL) {
        mm_up_w_   = mmproj_gguf_.find_tensor("mm.0.weight");
        mm_up_b_   = mmproj_gguf_.find_tensor("mm.0.bias");
        mm_down_w_ = mmproj_gguf_.find_tensor("mm.2.weight");
        mm_down_b_ = mmproj_gguf_.find_tensor("mm.2.bias");
        if (!mm_up_w_ || !mm_down_w_) return PRT_ERR_CORRUPT_GGUF;
        if (hp_.n_deepstack_layers == 0) hp_.n_deepstack_layers = ds_found;
    }

    return PRT_OK;
}

size_t EngineImpl::recommended_session_arena_bytes(uint32_t max_batch_tokens) const noexcept {
    const size_t h = hp_.hidden_dim;
    const size_t ffn = hp_.ffn_dim;
    const size_t q_dim = static_cast<size_t>(hp_.n_heads) * hp_.head_dim;
    size_t per_tok_floats = h * 4 + q_dim * 3 + ffn * 3 + 256;
    if (hp_.hybrid_qwen35) {
        const size_t value_dim = static_cast<size_t>(hp_.ssm_n_v_heads) * hp_.ssm_head_v_dim;
        per_tok_floats += q_dim * 3 + static_cast<size_t>(hp_.ssm_conv_channels()) * 2 + value_dim * 2 + 64;
    } else if (hp_.hybrid_lfm2) {
        per_tok_floats += h * 4 + 64;
    }
    size_t llm_bytes = static_cast<size_t>(max_batch_tokens) * per_tok_floats * sizeof(float)
                       + static_cast<size_t>(hp_.vocab_size) * sizeof(float) * 2
                       + 6 * 1024 * 1024; // includes 4 MB AMX strip-dequant tile
    if (hp_.vis_projector == VisionProjectorType::MiniCPMV47) {
        const size_t np = std::max<size_t>(hp_.total_patches_per_slice(), 1280ULL);
        const size_t vh = hp_.vis_hidden_dim;
        const size_t vff = hp_.vis_ffn_dim;
        const size_t scoped_attn = np * (vh * 6) + np * np;
        const size_t scoped_ffn  = np * (vh * 3 + vff);
        const size_t scoped_ds   = (np / 4) * (vh * 10 + vff * 4);
        const size_t vis_bytes   = (3ULL * 560ULL * 560ULL
                                    + std::max({scoped_attn, scoped_ffn, scoped_ds})) * sizeof(float)
                                    + 22ULL * 1024ULL * 1024ULL;
        llm_bytes = std::max(llm_bytes, vis_bytes);
    } else if (hp_.vis_projector == VisionProjectorType::Idefics3 ||
               hp_.vis_projector == VisionProjectorType::LFM2 ||
               hp_.vis_projector == VisionProjectorType::Qwen3VL) {
        const size_t np = 1024ULL; // covers 512x512 (32x32=1024) & Qwen3-VL 448x448 (28x28=784)
        const size_t vh = hp_.vis_hidden_dim;
        const size_t vff = hp_.vis_ffn_dim;
        const size_t scoped_attn = np * (vh * 7) + np * np;
        const size_t scoped_ffn  = np * (vh * 3 + vff);
        const size_t vis_bytes   = (3ULL * 512ULL * 512ULL + std::max(scoped_attn, scoped_ffn)) * sizeof(float)
                                   + 22ULL * 1024ULL * 1024ULL;
        llm_bytes = std::max(llm_bytes, vis_bytes);
    } else if (hp_.has_vision) {
        const size_t np = hp_.total_patches_per_slice();
        const size_t vh = hp_.vis_hidden_dim;
        const size_t vff = hp_.vis_ffn_dim;
        const size_t vis_bytes = (3ULL * hp_.vis_image_size * hp_.vis_image_size
                                 + np * (vh * 8 + vff * 2 + np)) * sizeof(float)
                                 + 2 * 1024 * 1024;
        llm_bytes = std::max(llm_bytes, vis_bytes + 8 * 1024 * 1024);
    }
    return llm_bytes;
}

void EngineImpl::embed_tokens(const uint32_t* token_ids, uint32_t n_tokens, float* dst_embeds) const {
    for (uint32_t i = 0; i < n_tokens; ++i) {
        const uint32_t tid = token_ids[i] < hp_.vocab_size ? token_ids[i] : 0u;
        float* row = dst_embeds + static_cast<size_t>(i) * hp_.hidden_dim;
        read_tensor_row_to_f32(*tok_embd_, tid, hp_.hidden_dim, row);
        if (hp_.scale_emb != 1.0f) {
            for (uint32_t d = 0; d < hp_.hidden_dim; ++d) row[d] *= hp_.scale_emb;
        }
    }
}

void EngineImpl::encode_single_slice_vit(
    const float* chw_rgb,
    const uint64_t* patch_hashes,
    StaticArena& arena,
    float* out_slice_embeds,
    uint32_t& inout_cached_count
) {
    StaticArena::Scope scope(arena);
    const uint32_t img_sz = hp_.vis_image_size;
    const uint32_t ps = hp_.vis_patch_size;
    const uint32_t grid = hp_.patches_per_side();
    const uint32_t n_patches = grid * grid;
    const uint32_t patch_in_dim = 3 * ps * ps;
    const uint32_t vh = hp_.vis_hidden_dim;

    // 1. Im2Col patchify [n_patches, 3 * ps * ps] -> Patch Linear Projection [n_patches, vh]
    float* patch_cols = arena.alloc_array<float>(static_cast<size_t>(n_patches) * patch_in_dim);
    float* x = arena.alloc_array<float>(static_cast<size_t>(n_patches) * vh);

    const size_t plane_stride = static_cast<size_t>(img_sz) * img_sz;
    for (uint32_t py = 0; py < grid; ++py) {
        for (uint32_t px = 0; px < grid; ++px) {
            const uint32_t pidx = py * grid + px;
            float* dst_col = patch_cols + static_cast<size_t>(pidx) * patch_in_dim;
            size_t k = 0;
            for (uint32_t c = 0; c < 3; ++c) {
                const float* c_plane = chw_rgb + c * plane_stride;
                for (uint32_t dy = 0; dy < ps; ++dy) {
                    const float* row = c_plane + static_cast<size_t>(py * ps + dy) * img_sz + px * ps;
                    for (uint32_t dx = 0; dx < ps; ++dx) {
                        dst_col[k++] = row[dx];
                    }
                }
            }
        }
    }

    // Patch embedding projection (with optional template patch cache hit accounting)
    for (uint32_t pidx = 0; pidx < n_patches; ++pidx) {
        float* patch_out = x + static_cast<size_t>(pidx) * vh;
        if (config_.enable_template_patch_cache && patch_hashes &&
            patch_cache_.lookup(pidx, patch_hashes[pidx], vh, patch_out)) {
            ++inout_cached_count;
            continue;
        }
        backend_->matvec(
            vis_patch_w_->type,
            vis_patch_w_->data,
            patch_cols + static_cast<size_t>(pidx) * patch_in_dim,
            patch_out,
            vh,
            patch_in_dim,
            arena
        );
        if (config_.enable_template_patch_cache && patch_hashes) {
            patch_cache_.insert(pidx, patch_hashes[pidx], patch_out, vh);
        }
    }

    // Add 2D positional embeddings if present
    if (vis_pos_embd_ && vis_pos_embd_->type == TensorType::F32) {
        const auto* pos = static_cast<const float*>(vis_pos_embd_->data);
        const size_t n = std::min<size_t>(static_cast<size_t>(n_patches) * vh, vis_pos_embd_->num_elements());
        vec_add_scaled_inplace(x, pos, 1.0f, n);
    }

    // 2. ViT Bidirectional Encoder Layers
    float* norm_buf = arena.alloc_array<float>(static_cast<size_t>(n_patches) * vh);
    float* q_buf    = arena.alloc_array<float>(static_cast<size_t>(n_patches) * vh);
    float* k_buf    = arena.alloc_array<float>(static_cast<size_t>(n_patches) * vh);
    float* v_buf    = arena.alloc_array<float>(static_cast<size_t>(n_patches) * vh);
    float* attn_tmp = arena.alloc_array<float>(static_cast<size_t>(n_patches) * vh);
    float* proj_tmp = arena.alloc_array<float>(static_cast<size_t>(n_patches) * vh);
    float* ffn_buf  = arena.alloc_array<float>(static_cast<size_t>(n_patches) * hp_.vis_ffn_dim);
    float* scores   = arena.alloc_array<float>(n_patches);

    const uint32_t nh = std::max(1u, hp_.vis_n_heads);
    const uint32_t hd = vh / nh;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));

    for (uint32_t l = 0; l < hp_.vis_n_layers; ++l) {
        const auto& vw = vis_layers_[l];
        backend_->layernorm(
            x,
            static_cast<const float*>(vw.ln1_w->data),
            vw.ln1_b ? static_cast<const float*>(vw.ln1_b->data) : nullptr,
            norm_buf, n_patches, vh, hp_.vis_ln_eps
        );

        backend_->matmul(vw.wq->type, vw.wq->data, norm_buf, q_buf, n_patches, vh, vh, arena);
        backend_->matmul(vw.wk->type, vw.wk->data, norm_buf, k_buf, n_patches, vh, vh, arena);
        backend_->matmul(vw.wv->type, vw.wv->data, norm_buf, v_buf, n_patches, vh, vh, arena);

        backend_->vit_bidirectional_attn(q_buf, k_buf, v_buf, attn_tmp, n_patches, nh, hd, attn_scale, arena);

        backend_->matmul(vw.wo->type, vw.wo->data, attn_tmp, proj_tmp, n_patches, vh, vh, arena);
        vec_add_scaled_inplace(x, proj_tmp, 1.0f, static_cast<size_t>(n_patches) * vh);

        backend_->layernorm(
            x,
            static_cast<const float*>(vw.ln2_w->data),
            vw.ln2_b ? static_cast<const float*>(vw.ln2_b->data) : nullptr,
            norm_buf, n_patches, vh, hp_.vis_ln_eps
        );
        backend_->matmul(vw.fc1_w->type, vw.fc1_w->data, norm_buf, ffn_buf, n_patches, hp_.vis_ffn_dim, vh, arena);
        backend_->gelu_inplace(ffn_buf, n_patches * hp_.vis_ffn_dim);
        backend_->matmul(vw.fc2_w->type, vw.fc2_w->data, ffn_buf, proj_tmp, n_patches, vh, hp_.vis_ffn_dim, arena);
        vec_add_scaled_inplace(x, proj_tmp, 1.0f, static_cast<size_t>(n_patches) * vh);
    }

    // 3. Spatial Merge Multimodal Projector: merges (merge x merge) patches -> [n_vis_toks, llm_hidden_dim]
    const uint32_t m = std::max(1u, hp_.vis_spatial_merge);
    const uint32_t merged_grid = grid / m;
    const uint32_t n_vis_toks = merged_grid * merged_grid;
    const uint32_t merged_in_dim = vh * m * m;
    float* merged_in = arena.alloc_array<float>(static_cast<size_t>(n_vis_toks) * merged_in_dim);

    uint32_t tidx = 0;
    for (uint32_t gy = 0; gy < merged_grid; ++gy) {
        for (uint32_t gx = 0; gx < merged_grid; ++gx) {
            float* dst = merged_in + static_cast<size_t>(tidx++) * merged_in_dim;
            uint32_t sub = 0;
            for (uint32_t dy = 0; dy < m; ++dy) {
                for (uint32_t dx = 0; dx < m; ++dx) {
                    const uint32_t pidx = (gy * m + dy) * grid + (gx * m + dx);
                    std::memcpy(dst + sub * vh, x + static_cast<size_t>(pidx) * vh, vh * sizeof(float));
                    ++sub;
                }
            }
        }
    }

    backend_->matmul(
        mm_proj_w_->type,
        mm_proj_w_->data,
        merged_in,
        out_slice_embeds,
        n_vis_toks,
        hp_.hidden_dim,
        merged_in_dim,
        arena
    );
}

prt_status_t EngineImpl::encode_minicpmv47_tile(
    const float* chw_rgb,
    uint32_t tile_w,
    uint32_t tile_h,
    const VisualTileMeta& meta,
    StaticArena& arena,
    float* out_tile_embeds
) {
    // Fast-path: Fixed-shape 448x448 NPU offload (Apple CoreML 16-core ANE or Qualcomm QNN HTP plugin)!
    // Non-square aspect-ratio HD slices automatically fall through to AMX+GCD CPU SigLIP.
    if (vision_accel_ && vision_accel_->is_available() &&
        tile_w == hp_.vis_image_size && tile_h == hp_.vis_image_size) {
        const uint32_t n_out = meta.tok_w * meta.tok_h;
        if (vision_accel_->encode_fixed_slice(chw_rgb, tile_w, out_tile_embeds, n_out, hp_.hidden_dim)) {
            if (vis_tok_embd_sep_ && meta.n_suffix > 0) {
                for (uint32_t s = 0; s < meta.n_suffix; ++s) {
                    float* dst = out_tile_embeds + static_cast<size_t>(n_out + s) * hp_.hidden_dim;
                    read_tensor_row_to_f32(*vis_tok_embd_sep_, meta.suffix_rows[s], hp_.hidden_dim, dst);
                }
            }
            return PRT_OK;
        }
    }

    StaticArena::Scope tile_scope(arena);
    const uint32_t ps = hp_.vis_patch_size;
    const uint32_t pos_w = tile_w / ps;
    const uint32_t pos_h = tile_h / ps;
    const uint32_t n_pos = pos_w * pos_h;
    const uint32_t vh = hp_.vis_hidden_dim;
    const uint32_t vff = hp_.vis_ffn_dim;
    const uint32_t nh = hp_.vis_n_heads;
    const uint32_t hd = vh / nh;
    const float eps = hp_.vis_ln_eps;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));
    const bool is_4x = (hp_.vis_spatial_merge == 2);

    float* x = arena.alloc_array<float>(static_cast<size_t>(n_pos) * vh);
    if (!x) return PRT_ERR_MEMORY_BUDGET_EXCEEDED;

    // 1. Patch Conv2D (im2col in [c][dy][dx] order matches ggml v.patch_embd.weight [14,14,3,1152]) + bias + 70x70 bucket pos embd
    {
        StaticArena::Scope p_scope(arena);
        const uint32_t patch_in = 3 * ps * ps;
        float* cols = arena.alloc_array<float>(static_cast<size_t>(n_pos) * patch_in);
        if (!cols) return PRT_ERR_MEMORY_BUDGET_EXCEEDED;

        const size_t plane = static_cast<size_t>(tile_w) * tile_h;
        for (uint32_t py = 0; py < pos_h; ++py) {
            for (uint32_t px = 0; px < pos_w; ++px) {
                float* dst = cols + static_cast<size_t>(py * pos_w + px) * patch_in;
                size_t k = 0;
                for (uint32_t c = 0; c < 3; ++c) {
                    const float* cp = chw_rgb + c * plane;
                    for (uint32_t dy = 0; dy < ps; ++dy) {
                        const float* row = cp + static_cast<size_t>(py * ps + dy) * tile_w + px * ps;
                        std::memcpy(dst + k, row, ps * sizeof(float));
                        k += ps;
                    }
                }
            }
        }
        backend_->matmul(vis_patch_w_->type, vis_patch_w_->data, cols, x, n_pos, vh, patch_in, arena);
        add_bias_rows_inplace(x, n_pos, vh, vis_patch_b_);

        // 2D SigLIP position buckets (matches mtmd-subcontext.cpp: floor(70.0 * i / pos_h) * 70 + floor(70.0 * j / pos_w))
        if (vis_pos_embd_ && vis_pos_embd_->type == TensorType::F32) {
            const auto* pos_tbl = static_cast<const float*>(vis_pos_embd_->data);
            const uint32_t side = static_cast<uint32_t>(std::lround(std::sqrt(static_cast<double>(vis_pos_embd_->dims[1]))));
            for (uint32_t py = 0; py < pos_h; ++py) {
                const uint32_t bh = std::min(side - 1, static_cast<uint32_t>(std::floor(static_cast<double>(side) * py / pos_h)));
                for (uint32_t px = 0; px < pos_w; ++px) {
                    const uint32_t bw = std::min(side - 1, static_cast<uint32_t>(std::floor(static_cast<double>(side) * px / pos_w)));
                    const uint32_t pid = bh * side + bw;
                    vec_add_scaled_inplace(x + static_cast<size_t>(py * pos_w + px) * vh,
                                           pos_tbl + static_cast<size_t>(pid) * vh, 1.0f, vh);
                }
            }
        }
    }

    // Scoped ViT layer runner (overlaps QKV+Scores and FFN scopes so peak arena stays ~35 MB for 1024 patches!)
    auto run_vit_layers = [&](uint32_t n_tok, uint32_t l_begin, uint32_t l_end) -> prt_status_t {
        StaticArena::Scope l_scope(arena);
        float* norm = arena.alloc_array<float>(static_cast<size_t>(n_tok) * vh);
        float* proj = arena.alloc_array<float>(static_cast<size_t>(n_tok) * vh);
        if (!norm || !proj) return PRT_ERR_MEMORY_BUDGET_EXCEEDED;

        for (uint32_t l = l_begin; l < l_end; ++l) {
            const auto& vw = vis_layers_[l];
            {
                StaticArena::Scope a_scope(arena);
                float* q = arena.alloc_array<float>(static_cast<size_t>(n_tok) * vh);
                float* k = arena.alloc_array<float>(static_cast<size_t>(n_tok) * vh);
                float* v = arena.alloc_array<float>(static_cast<size_t>(n_tok) * vh);
                if (!q || !k || !v) return PRT_ERR_MEMORY_BUDGET_EXCEEDED;

                backend_->layernorm(x, static_cast<const float*>(vw.ln1_w->data),
                                    vw.ln1_b ? static_cast<const float*>(vw.ln1_b->data) : nullptr,
                                    norm, n_tok, vh, eps);
                backend_->matmul(vw.wq->type, vw.wq->data, norm, q, n_tok, vh, vh, arena);
                add_bias_rows_inplace(q, n_tok, vh, vw.qb);
                backend_->matmul(vw.wk->type, vw.wk->data, norm, k, n_tok, vh, vh, arena);
                add_bias_rows_inplace(k, n_tok, vh, vw.kb);
                backend_->matmul(vw.wv->type, vw.wv->data, norm, v, n_tok, vh, vh, arena);
                add_bias_rows_inplace(v, n_tok, vh, vw.vb);

                backend_->vit_bidirectional_attn(q, k, v, norm, n_tok, nh, hd, attn_scale, arena);
                backend_->matmul(vw.wo->type, vw.wo->data, norm, proj, n_tok, vh, vh, arena);
                add_bias_rows_inplace(proj, n_tok, vh, vw.ob);
                vec_add_scaled_inplace(x, proj, 1.0f, static_cast<size_t>(n_tok) * vh);
            }
            {
                StaticArena::Scope f_scope(arena);
                float* ffn = arena.alloc_array<float>(static_cast<size_t>(n_tok) * vff);
                if (!ffn) return PRT_ERR_MEMORY_BUDGET_EXCEEDED;

                backend_->layernorm(x, static_cast<const float*>(vw.ln2_w->data),
                                    vw.ln2_b ? static_cast<const float*>(vw.ln2_b->data) : nullptr,
                                    norm, n_tok, vh, eps);
                backend_->matmul(vw.fc1_w->type, vw.fc1_w->data, norm, ffn, n_tok, vff, vh, arena);
                add_bias_rows_inplace(ffn, n_tok, vff, vw.fc1_b);
                backend_->gelu_inplace(ffn, n_tok * vff); // SigLIP uses gelu_pytorch_tanh (FFN_GELU)
                backend_->matmul(vw.fc2_w->type, vw.fc2_w->data, ffn, proj, n_tok, vh, vff, arena);
                add_bias_rows_inplace(proj, n_tok, vh, vw.fc2_b);
                vec_add_scaled_inplace(x, proj, 1.0f, static_cast<size_t>(n_tok) * vh);
            }
        }
        return PRT_OK;
    };

    uint32_t cur_h = pos_h;
    uint32_t cur_w = pos_w;
    uint32_t cur_n = n_pos;

    if (!is_4x) {
        const uint32_t insert_lid = hp_.vis_insert_layer_id;
        prt_status_t st = run_vit_layers(n_pos, 0, insert_lid + 1);
        if (st != PRT_OK) return st;

        const uint32_t half_h = pos_h / 2;
        const uint32_t half_w = pos_w / 2;
        const uint32_t n_ds = half_h * half_w;

        // 2a. Intra-ViT Merger: 2x2 Windowed Self-Attention (each 4-token window attends only to itself!)
        {
            StaticArena::Scope w_scope(arena);
            float* norm   = arena.alloc_array<float>(static_cast<size_t>(n_pos) * vh);
            float* win_in = arena.alloc_array<float>(static_cast<size_t>(n_pos) * vh);
            float* q      = arena.alloc_array<float>(static_cast<size_t>(n_pos) * vh);
            float* k      = arena.alloc_array<float>(static_cast<size_t>(n_pos) * vh);
            float* v      = arena.alloc_array<float>(static_cast<size_t>(n_pos) * vh);
            if (!norm || !win_in || !q || !k || !v) return PRT_ERR_MEMORY_BUDGET_EXCEEDED;

            backend_->layernorm(x, static_cast<const float*>(vit_merger_.ln1_w->data),
                                vit_merger_.ln1_b ? static_cast<const float*>(vit_merger_.ln1_b->data) : nullptr,
                                norm, n_pos, vh, eps);

            // Reorder into 2x2 window-major order
            uint32_t wi_out = 0;
            for (uint32_t wi = 0; wi < half_h; ++wi) {
                for (uint32_t wj = 0; wj < half_w; ++wj) {
                    const uint32_t idx[4] = {
                        (2 * wi    ) * pos_w + (2 * wj    ),
                        (2 * wi    ) * pos_w + (2 * wj + 1),
                        (2 * wi + 1) * pos_w + (2 * wj    ),
                        (2 * wi + 1) * pos_w + (2 * wj + 1),
                    };
                    for (int t = 0; t < 4; ++t) {
                        std::memcpy(win_in + static_cast<size_t>(wi_out++) * vh,
                                    norm + static_cast<size_t>(idx[t]) * vh, vh * sizeof(float));
                    }
                }
            }

            backend_->matmul(vit_merger_.wq->type, vit_merger_.wq->data, win_in, q, n_pos, vh, vh, arena);
            add_bias_rows_inplace(q, n_pos, vh, vit_merger_.qb);
            backend_->matmul(vit_merger_.wk->type, vit_merger_.wk->data, win_in, k, n_pos, vh, vh, arena);
            add_bias_rows_inplace(k, n_pos, vh, vit_merger_.kb);
            backend_->matmul(vit_merger_.wv->type, vit_merger_.wv->data, win_in, v, n_pos, vh, vh, arena);
            add_bias_rows_inplace(v, n_pos, vh, vit_merger_.vb);

            // Exact 4x4 per-window multi-head self-attention -> reuse `win_in` for attn output (-O3 NEON + GCD!)
            backend_->vit_window_attn_4x4(q, k, v, win_in, n_ds, nh, hd, attn_scale);

            backend_->matmul(vit_merger_.wo->type, vit_merger_.wo->data, win_in, norm, n_pos, vh, vh, arena);
            add_bias_rows_inplace(norm, n_pos, vh, vit_merger_.ob);

            // Invert window reorder + add residual to x
            wi_out = 0;
            for (uint32_t wi = 0; wi < half_h; ++wi) {
                for (uint32_t wj = 0; wj < half_w; ++wj) {
                    const uint32_t idx[4] = {
                        (2 * wi    ) * pos_w + (2 * wj    ),
                        (2 * wi    ) * pos_w + (2 * wj + 1),
                        (2 * wi + 1) * pos_w + (2 * wj    ),
                        (2 * wi + 1) * pos_w + (2 * wj + 1),
                    };
                    for (int t = 0; t < 4; ++t) {
                        vec_add_scaled_inplace(x + static_cast<size_t>(idx[t]) * vh,
                                               norm + static_cast<size_t>(wi_out++) * vh, 1.0f, vh);
                    }
                }
            }
        }

        // 2b. Intra-ViT Merger: 2x2 Spatial Downsample + MLP (4 tokens -> 1, n_pos -> n_ds)
        {
            StaticArena::Scope d_scope(arena);
            const uint32_t cat_dim = vh * 4;
            const uint32_t ds_ffn_dim = static_cast<uint32_t>(vit_merger_.ds_up_w->dims[1]);
            float* mean_res = arena.alloc_array<float>(static_cast<size_t>(n_ds) * vh);
            float* cat      = arena.alloc_array<float>(static_cast<size_t>(n_ds) * cat_dim);
            float* ds_ffn   = arena.alloc_array<float>(static_cast<size_t>(n_ds) * ds_ffn_dim);
            float* ds_out   = arena.alloc_array<float>(static_cast<size_t>(n_ds) * vh);
            if (!mean_res || !cat || !ds_ffn || !ds_out) return PRT_ERR_MEMORY_BUDGET_EXCEEDED;

            for (uint32_t i = 0; i < half_h; ++i) {
                for (uint32_t j = 0; j < half_w; ++j) {
                    const uint32_t o = i * half_w + j;
                    const float* p0 = x + static_cast<size_t>((2 * i    ) * pos_w + (2 * j    )) * vh;
                    const float* p1 = x + static_cast<size_t>((2 * i    ) * pos_w + (2 * j + 1)) * vh;
                    const float* p2 = x + static_cast<size_t>((2 * i + 1) * pos_w + (2 * j    )) * vh;
                    const float* p3 = x + static_cast<size_t>((2 * i + 1) * pos_w + (2 * j + 1)) * vh;
                    float* mr = mean_res + static_cast<size_t>(o) * vh;
                    for (uint32_t d = 0; d < vh; ++d) mr[d] = 0.25f * (p0[d] + p1[d] + p2[d] + p3[d]);
                    float* c = cat + static_cast<size_t>(o) * cat_dim;
                    std::memcpy(c + 0 * vh, p0, vh * sizeof(float));
                    std::memcpy(c + 1 * vh, p1, vh * sizeof(float));
                    std::memcpy(c + 2 * vh, p2, vh * sizeof(float));
                    std::memcpy(c + 3 * vh, p3, vh * sizeof(float));
                }
            }

            backend_->layernorm(cat, static_cast<const float*>(vit_merger_.ds_ln_w->data),
                                vit_merger_.ds_ln_b ? static_cast<const float*>(vit_merger_.ds_ln_b->data) : nullptr,
                                cat, n_ds, cat_dim, eps);
            backend_->matmul(vit_merger_.ds_up_w->type, vit_merger_.ds_up_w->data, cat, ds_ffn, n_ds, ds_ffn_dim, cat_dim, arena);
            add_bias_rows_inplace(ds_ffn, n_ds, ds_ffn_dim, vit_merger_.ds_up_b);
            backend_->gelu_inplace(ds_ffn, n_ds * ds_ffn_dim); // ViTWindowAttentionMerger uses gelu_pytorch_tanh (FFN_GELU)
            backend_->matmul(vit_merger_.ds_down_w->type, vit_merger_.ds_down_w->data, ds_ffn, ds_out, n_ds, vh, ds_ffn_dim, arena);
            add_bias_rows_inplace(ds_out, n_ds, vh, vit_merger_.ds_down_b);
            vec_add_scaled_inplace(ds_out, mean_res, 1.0f, static_cast<size_t>(n_ds) * vh);
            std::memcpy(x, ds_out, static_cast<size_t>(n_ds) * vh * sizeof(float));
        }

        cur_h = half_h;
        cur_w = half_w;
        cur_n = n_ds;

        // Remaining 20 ViT layers run at 1/4th sequence length!
        st = run_vit_layers(n_ds, insert_lid + 1, hp_.vis_n_layers);
        if (st != PRT_OK) return st;
    } else {
        prt_status_t st = run_vit_layers(n_pos, 0, hp_.vis_n_layers);
        if (st != PRT_OK) return st;
    }

    // 3. Post LayerNorm
    if (vis_post_ln_w_) {
        backend_->layernorm(x, static_cast<const float*>(vis_post_ln_w_->data),
                            vis_post_ln_b_ ? static_cast<const float*>(vis_post_ln_b_->data) : nullptr,
                            x, cur_n, vh, eps);
    }

    // 4. Final Merger (DownsampleMLP: 2x2 spatial concat -> LN -> mm.up -> GELU_ERF -> mm.down)
    const uint32_t out_h = cur_h / 2;
    const uint32_t out_w = cur_w / 2;
    const uint32_t n_out = out_h * out_w;
    {
        StaticArena::Scope m_scope(arena);
        const uint32_t cat_dim = vh * 4;
        const uint32_t up_dim = static_cast<uint32_t>(mm_up_w_->dims[1]);
        float* cat    = arena.alloc_array<float>(static_cast<size_t>(n_out) * cat_dim);
        float* mm_mid = arena.alloc_array<float>(static_cast<size_t>(n_out) * up_dim);
        if (!cat || !mm_mid) return PRT_ERR_MEMORY_BUDGET_EXCEEDED;

        for (uint32_t i = 0; i < out_h; ++i) {
            for (uint32_t j = 0; j < out_w; ++j) {
                float* c = cat + static_cast<size_t>(i * out_w + j) * cat_dim;
                std::memcpy(c + 0 * vh, x + static_cast<size_t>((2 * i    ) * cur_w + (2 * j    )) * vh, vh * sizeof(float));
                std::memcpy(c + 1 * vh, x + static_cast<size_t>((2 * i    ) * cur_w + (2 * j + 1)) * vh, vh * sizeof(float));
                std::memcpy(c + 2 * vh, x + static_cast<size_t>((2 * i + 1) * cur_w + (2 * j    )) * vh, vh * sizeof(float));
                std::memcpy(c + 3 * vh, x + static_cast<size_t>((2 * i + 1) * cur_w + (2 * j + 1)) * vh, vh * sizeof(float));
            }
        }
        backend_->layernorm(cat, static_cast<const float*>(mm_input_norm_w_->data),
                            mm_input_norm_b_ ? static_cast<const float*>(mm_input_norm_b_->data) : nullptr,
                            cat, n_out, cat_dim, eps);
        backend_->matmul(mm_up_w_->type, mm_up_w_->data, cat, mm_mid, n_out, up_dim, cat_dim, arena);
        add_bias_rows_inplace(mm_mid, n_out, up_dim, mm_up_b_);
        backend_->gelu_erf_inplace(mm_mid, n_out * up_dim); // MiniCPMV4_6DownsampleMLP uses exact nn.GELU() (erf)
        backend_->matmul(mm_down_w_->type, mm_down_w_->data, mm_mid, out_tile_embeds, n_out, hp_.hidden_dim, up_dim, arena);
        add_bias_rows_inplace(out_tile_embeds, n_out, hp_.hidden_dim, mm_down_b_);
    }

    // 5. Append separator suffix rows from v.tok_embd_sep [hidden_dim, 4]
    if (vis_tok_embd_sep_ && meta.n_suffix > 0) {
        for (uint32_t s = 0; s < meta.n_suffix; ++s) {
            float* dst = out_tile_embeds + static_cast<size_t>(n_out + s) * hp_.hidden_dim;
            read_tensor_row_to_f32(*vis_tok_embd_sep_, meta.suffix_rows[s], hp_.hidden_dim, dst);
        }
    }
    return PRT_OK;
}

prt_status_t EngineImpl::encode_image_minicpmv47(
    const prt_image_view_t& img,
    StaticArena& vision_arena,
    std::vector<float>& out_visual_embeds,
    uint32_t& out_num_visual_tokens,
    uint32_t& out_patches_total,
    uint32_t& out_patches_cached,
    double& out_preprocess_ms,
    double& out_encode_ms,
    VisualCanvasInfo* out_canvas
) {
    const int slice_size = static_cast<int>(hp_.vis_image_size);
    const int slice_align = static_cast<int>(hp_.vis_patch_size * 4); // always patch_size * 4 (56)
    const int merge = static_cast<int>(hp_.vis_spatial_merge);
    const int max_slices = static_cast<int>(std::min(hp_.vis_max_slice_nums, mem_policy_.max_image_slices));

    const float ratio = (static_cast<float>(img.width) * static_cast<float>(img.height)) /
                        static_cast<float>(slice_size * slice_size);

    int ov_w = 0, ov_h = 0;
    int grid_x = 0, grid_y = 0;
    int ref_w = 0, ref_h = 0;

    if (ratio <= 1.0f || max_slices <= 1 || (!img.plane0_data && img.platform_native_handle)) {
        auto ov = minicpmv_best_resize(static_cast<int>(img.width), static_cast<int>(img.height),
                                       slice_size, slice_align, /*allow_upscale=*/true);
        ov_w = ov.first; ov_h = ov.second;
    } else {
        const float log_ratio = std::log(static_cast<float>(img.width) / static_cast<float>(img.height));
        const int multiple = std::min(static_cast<int>(std::ceil(ratio)), max_slices);
        auto grid = minicpmv_best_grid(max_slices, multiple, log_ratio);
        if (grid.first * grid.second <= 1) {
            auto ov = minicpmv_best_resize(static_cast<int>(img.width), static_cast<int>(img.height),
                                           slice_size, slice_align, /*allow_upscale=*/true);
            ov_w = ov.first; ov_h = ov.second;
        } else {
            grid_x = grid.first;
            grid_y = grid.second;
            const bool has_slices = (static_cast<int>(img.width) > slice_size || static_cast<int>(img.height) > slice_size);
            auto ov = minicpmv_best_resize(static_cast<int>(img.width), static_cast<int>(img.height),
                                           slice_size, slice_align, !has_slices);
            ov_w = ov.first; ov_h = ov.second;
            const int rw = ensure_divide_minicpmv(static_cast<int>(img.width), grid_x);
            const int rh = ensure_divide_minicpmv(static_cast<int>(img.height), grid_y);
            auto cell = minicpmv_best_resize(rw / grid_x, rh / grid_y, slice_size, slice_align, /*allow_upscale=*/true);
            ref_w = cell.first * grid_x;
            ref_h = cell.second * grid_y;
        }
    }

    // Build tile metadata & exact separator suffix sequence
    VisualCanvasInfo canvas;
    canvas.is_minicpmv47_canvas = true;
    canvas.grid_x = static_cast<uint32_t>(grid_x);
    canvas.grid_y = static_cast<uint32_t>(grid_y);

    const uint32_t ov_tok_w = static_cast<uint32_t>(ov_w / (static_cast<int>(hp_.vis_patch_size) * merge));
    const uint32_t ov_tok_h = static_cast<uint32_t>(ov_h / (static_cast<int>(hp_.vis_patch_size) * merge));
    VisualTileMeta ov_meta {};
    ov_meta.tok_w = ov_tok_w;
    ov_meta.tok_h = ov_tok_h;
    if (grid_x == 0 || grid_y == 0) {
        ov_meta.n_suffix = 1;
        ov_meta.suffix_rows[0] = 0; // </image>
        canvas.ref_nx = ov_tok_w;
        canvas.ref_ny = ov_tok_h;
        canvas.tiles.push_back(ov_meta);
    } else {
        ov_meta.n_suffix = 2;
        ov_meta.suffix_rows[0] = 0; // </image>
        ov_meta.suffix_rows[1] = 1; // <slice>
        canvas.tiles.push_back(ov_meta);
        const uint32_t sl_w = static_cast<uint32_t>(ref_w / grid_x);
        const uint32_t sl_h = static_cast<uint32_t>(ref_h / grid_y);
        const uint32_t sl_tok_w = sl_w / (hp_.vis_patch_size * static_cast<uint32_t>(merge));
        const uint32_t sl_tok_h = sl_h / (hp_.vis_patch_size * static_cast<uint32_t>(merge));
        canvas.ref_nx = sl_tok_w;
        canvas.ref_ny = sl_tok_h;
        for (int y = 0; y < grid_y; ++y) {
            for (int x = 0; x < grid_x; ++x) {
                VisualTileMeta sm {};
                sm.tok_w = sl_tok_w;
                sm.tok_h = sl_tok_h;
                const bool end_row = (x == grid_x - 1);
                const bool end_all = end_row && (y == grid_y - 1);
                if (end_all) {
                    sm.n_suffix = 1;
                    sm.suffix_rows[0] = 2; // </slice>
                } else if (end_row) {
                    sm.n_suffix = 3;
                    sm.suffix_rows[0] = 2; sm.suffix_rows[1] = 3; sm.suffix_rows[2] = 1; // </slice>\n<slice>
                } else {
                    sm.n_suffix = 2;
                    sm.suffix_rows[0] = 2; sm.suffix_rows[1] = 1; // </slice><slice>
                }
                canvas.tiles.push_back(sm);
            }
        }
    }

    uint32_t total_tokens = 0;
    for (const auto& tm : canvas.tiles) total_tokens += tm.tok_w * tm.tok_h + tm.n_suffix;
    out_num_visual_tokens = total_tokens;
    out_visual_embeds.resize(static_cast<size_t>(total_tokens) * hp_.hidden_dim);

    // Preprocess & encode overview tile
    std::vector<uint8_t> ov_rgb;
    auto t0 = Clock::now();
    const bool use_native_preproc = (!img.plane0_data && img.platform_native_handle);
    if (!use_native_preproc) {
        resize_rgb8_bicubic(img, static_cast<uint32_t>(ov_w), static_cast<uint32_t>(ov_h), ov_rgb);
    }
    auto t1 = Clock::now();
    out_preprocess_ms += elapsed_ms(t0, t1);

    size_t embed_cursor = 0;
    {
        StaticArena::Scope s_scope(vision_arena);
        float* chw = vision_arena.alloc_array<float>(3ULL * ov_w * ov_h);
        if (!chw) return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
        auto tp0 = Clock::now();
        if (use_native_preproc) {
            backend_->preprocess_image_fused(img, static_cast<uint32_t>(ov_w), static_cast<uint32_t>(ov_h),
                                             hp_.vis_patch_size, hp_.image_mean, hp_.image_inv_std, chw, nullptr);
        } else {
            rgb8_crop_to_chw_norm(ov_rgb.data(), static_cast<uint32_t>(ov_w), 0, 0,
                                  static_cast<uint32_t>(ov_w), static_cast<uint32_t>(ov_h),
                                  hp_.image_mean, hp_.image_inv_std, chw);
        }
        auto tp1 = Clock::now();
        out_preprocess_ms += elapsed_ms(tp0, tp1);
        out_patches_total += static_cast<uint32_t>((ov_w / hp_.vis_patch_size) * (ov_h / hp_.vis_patch_size));

        auto te0 = Clock::now();
        prt_status_t st = encode_minicpmv47_tile(
            chw, static_cast<uint32_t>(ov_w), static_cast<uint32_t>(ov_h),
            canvas.tiles[0], vision_arena,
            out_visual_embeds.data() + embed_cursor * hp_.hidden_dim
        );
        auto te1 = Clock::now();
        out_encode_ms += elapsed_ms(te0, te1);
        if (st != PRT_OK) return st;
        embed_cursor += canvas.tiles[0].tok_w * canvas.tiles[0].tok_h + canvas.tiles[0].n_suffix;
    }
    ov_rgb.clear();
    ov_rgb.shrink_to_fit();

    // Preprocess & encode HD crops (if tiled)
    if (grid_x > 0 && grid_y > 0) {
        std::vector<uint8_t> ref_rgb;
        auto tr0 = Clock::now();
        resize_rgb8_bicubic(img, static_cast<uint32_t>(ref_w), static_cast<uint32_t>(ref_h), ref_rgb);
        auto tr1 = Clock::now();
        out_preprocess_ms += elapsed_ms(tr0, tr1);

        const uint32_t sl_w = static_cast<uint32_t>(ref_w / grid_x);
        const uint32_t sl_h = static_cast<uint32_t>(ref_h / grid_y);
        for (int y = 0; y < grid_y; ++y) {
            for (int x = 0; x < grid_x; ++x) {
                const size_t tile_idx = 1 + static_cast<size_t>(y * grid_x + x);
                StaticArena::Scope s_scope(vision_arena);
                float* chw = vision_arena.alloc_array<float>(3ULL * sl_w * sl_h);
                if (!chw) return PRT_ERR_MEMORY_BUDGET_EXCEEDED;

                auto tp0 = Clock::now();
                rgb8_crop_to_chw_norm(ref_rgb.data(), static_cast<uint32_t>(ref_w),
                                      static_cast<uint32_t>(x) * sl_w, static_cast<uint32_t>(y) * sl_h,
                                      sl_w, sl_h, hp_.image_mean, hp_.image_inv_std, chw);
                auto tp1 = Clock::now();
                out_preprocess_ms += elapsed_ms(tp0, tp1);
                out_patches_total += (sl_w / hp_.vis_patch_size) * (sl_h / hp_.vis_patch_size);

                auto te0 = Clock::now();
                prt_status_t st = encode_minicpmv47_tile(
                    chw, sl_w, sl_h, canvas.tiles[tile_idx], vision_arena,
                    out_visual_embeds.data() + embed_cursor * hp_.hidden_dim
                );
                auto te1 = Clock::now();
                out_encode_ms += elapsed_ms(te0, te1);
                if (st != PRT_OK) return st;
                embed_cursor += canvas.tiles[tile_idx].tok_w * canvas.tiles[tile_idx].tok_h + canvas.tiles[tile_idx].n_suffix;
            }
        }
    }

    if (out_canvas) *out_canvas = std::move(canvas);
    return PRT_OK;
}

// Unified SigLIP / SigLIP2 Vision Encoder for Idefics3 (SmolVLM2-500M) and LiquidAI LFM2.5-VL:
// Supports fixed-tile CoreML 16-Core ANE offload + CPU AMX/GCD fallback with bilinear pos-embd resize.
prt_status_t EngineImpl::encode_image_siglip_projector(
    const prt_image_view_t& img,
    StaticArena& vision_arena,
    std::vector<float>& out_visual_embeds,
    uint32_t& out_num_visual_tokens,
    uint32_t& out_patches_total,
    uint32_t& out_patches_cached,
    double& out_preprocess_ms,
    double& out_encode_ms,
    VisualCanvasInfo* out_canvas
) {
    (void)out_patches_cached;
    const uint32_t ps = hp_.vis_patch_size;
    const uint32_t merge = std::max(1u, hp_.vis_spatial_merge);
    // SmolVLM2 (idefics3): native 512x512 -> 32x32 patches -> 4x4 merge = 64 visual tokens.
    // LFM2.5-VL (lfm2): 512x512 (32x32 patches -> 2x2 merge = 256 visual tokens for crisp OCR;
    // falls back to native 256x256 when input is tiny <= 256px).
    uint32_t tile_sz = hp_.vis_image_size;
    if (hp_.vis_projector == VisionProjectorType::LFM2) {
        tile_sz = (img.width <= 256 && img.height <= 256 && !vision_accel_) ? 256u : 512u;
    }
    const uint32_t pos_w = tile_sz / ps;
    const uint32_t pos_h = tile_sz / ps;
    const uint32_t n_pos = pos_w * pos_h;
    const uint32_t out_w = pos_w / merge;
    const uint32_t out_h = pos_h / merge;
    const uint32_t n_out = out_w * out_h;

    out_num_visual_tokens = n_out;
    out_patches_total = n_pos;
    out_visual_embeds.resize(static_cast<size_t>(n_out) * hp_.hidden_dim);

    VisualCanvasInfo canvas;
    canvas.projector = hp_.vis_projector;
    canvas.ref_nx = out_w;
    canvas.ref_ny = out_h;
    VisualTileMeta tm {};
    tm.tok_w = out_w;
    tm.tok_h = out_h;
    canvas.tiles.push_back(tm);

    StaticArena::Scope tile_scope(vision_arena);
    float* chw = vision_arena.alloc_array<float>(3ULL * tile_sz * tile_sz);
    if (!chw) return PRT_ERR_MEMORY_BUDGET_EXCEEDED;

    auto t0 = Clock::now();
    const bool use_native_preproc = (!img.plane0_data && img.platform_native_handle);
    if (use_native_preproc) {
        backend_->preprocess_image_fused(img, tile_sz, tile_sz, ps, hp_.image_mean, hp_.image_inv_std, chw, nullptr);
    } else {
        std::vector<uint8_t> rgb;
        resize_rgb8_bicubic(img, tile_sz, tile_sz, rgb);
        rgb8_crop_to_chw_norm(rgb.data(), tile_sz, 0, 0, tile_sz, tile_sz, hp_.image_mean, hp_.image_inv_std, chw);
    }
    auto t1 = Clock::now();
    out_preprocess_ms = elapsed_ms(t0, t1);

    auto te0 = Clock::now();
    // Fast-path: CoreML 16-Core ANE or Qualcomm QNN HTP offload
    if (vision_accel_ && vision_accel_->is_available() &&
        vision_accel_->encode_fixed_slice(chw, tile_sz, out_visual_embeds.data(), n_out, hp_.hidden_dim)) {
        auto te1 = Clock::now();
        out_encode_ms = elapsed_ms(te0, te1);
        if (out_canvas) *out_canvas = std::move(canvas);
        return PRT_OK;
    }

    // CPU AMX + Head-Parallel GCD SigLIP / SigLIP2 fallback
    const uint32_t vh = hp_.vis_hidden_dim;
    const uint32_t vff = hp_.vis_ffn_dim;
    const uint32_t nh = hp_.vis_n_heads;
    const uint32_t hd = vh / nh;
    const float eps = hp_.vis_ln_eps;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));

    float* x = vision_arena.alloc_array<float>(static_cast<size_t>(n_pos) * vh);
    if (!x) return PRT_ERR_MEMORY_BUDGET_EXCEEDED;

    {
        StaticArena::Scope p_scope(vision_arena);
        const uint32_t patch_in = 3 * ps * ps;
        float* cols = vision_arena.alloc_array<float>(static_cast<size_t>(n_pos) * patch_in);
        if (!cols) return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
        const size_t plane = static_cast<size_t>(tile_sz) * tile_sz;
        for (uint32_t py = 0; py < pos_h; ++py) {
            for (uint32_t px = 0; px < pos_w; ++px) {
                float* dst = cols + static_cast<size_t>(py * pos_w + px) * patch_in;
                size_t k = 0;
                for (uint32_t c = 0; c < 3; ++c) {
                    const float* cp = chw + c * plane;
                    for (uint32_t dy = 0; dy < ps; ++dy) {
                        const float* row = cp + static_cast<size_t>(py * ps + dy) * tile_sz + px * ps;
                        std::memcpy(dst + k, row, ps * sizeof(float));
                        k += ps;
                    }
                }
            }
        }
        backend_->matmul(vis_patch_w_->type, vis_patch_w_->data, cols, x, n_pos, vh, patch_in, vision_arena);
        add_bias_rows_inplace(x, n_pos, vh, vis_patch_b_);

        if (vis_pos_embd_ && vis_pos_embd_->type == TensorType::F32) {
            const auto* pos_tbl = static_cast<const float*>(vis_pos_embd_->data);
            const uint32_t src_side = static_cast<uint32_t>(std::lround(std::sqrt(static_cast<double>(vis_pos_embd_->dims[1]))));
            if (src_side == pos_w && src_side == pos_h) {
                vec_add_scaled_inplace(x, pos_tbl, 1.0f, static_cast<size_t>(n_pos) * vh);
            } else {
                float* pos_rs = vision_arena.alloc_array<float>(static_cast<size_t>(n_pos) * vh);
                if (!pos_rs) return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
                bilinear_resize_pos_embd(pos_tbl, src_side, pos_w, pos_h, vh, /*align_corners=*/false, pos_rs);
                vec_add_scaled_inplace(x, pos_rs, 1.0f, static_cast<size_t>(n_pos) * vh);
            }
        }
    }

    // Scoped ViT encoder blocks
    {
        StaticArena::Scope l_scope(vision_arena);
        float* norm = vision_arena.alloc_array<float>(static_cast<size_t>(n_pos) * vh);
        float* proj = vision_arena.alloc_array<float>(static_cast<size_t>(n_pos) * vh);
        if (!norm || !proj) return PRT_ERR_MEMORY_BUDGET_EXCEEDED;

        for (uint32_t l = 0; l < hp_.vis_n_layers; ++l) {
            const auto& vw = vis_layers_[l];
            {
                StaticArena::Scope a_scope(vision_arena);
                float* q = vision_arena.alloc_array<float>(static_cast<size_t>(n_pos) * vh);
                float* k = vision_arena.alloc_array<float>(static_cast<size_t>(n_pos) * vh);
                float* v = vision_arena.alloc_array<float>(static_cast<size_t>(n_pos) * vh);
                if (!q || !k || !v) return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
                backend_->layernorm(x, static_cast<const float*>(vw.ln1_w->data),
                                    vw.ln1_b ? static_cast<const float*>(vw.ln1_b->data) : nullptr,
                                    norm, n_pos, vh, eps);
                backend_->matmul(vw.wq->type, vw.wq->data, norm, q, n_pos, vh, vh, vision_arena);
                add_bias_rows_inplace(q, n_pos, vh, vw.qb);
                backend_->matmul(vw.wk->type, vw.wk->data, norm, k, n_pos, vh, vh, vision_arena);
                add_bias_rows_inplace(k, n_pos, vh, vw.kb);
                backend_->matmul(vw.wv->type, vw.wv->data, norm, v, n_pos, vh, vh, vision_arena);
                add_bias_rows_inplace(v, n_pos, vh, vw.vb);
                backend_->vit_bidirectional_attn(q, k, v, norm, n_pos, nh, hd, attn_scale, vision_arena);
                backend_->matmul(vw.wo->type, vw.wo->data, norm, proj, n_pos, vh, vh, vision_arena);
                add_bias_rows_inplace(proj, n_pos, vh, vw.ob);
                vec_add_scaled_inplace(x, proj, 1.0f, static_cast<size_t>(n_pos) * vh);
            }
            {
                StaticArena::Scope f_scope(vision_arena);
                float* ffn = vision_arena.alloc_array<float>(static_cast<size_t>(n_pos) * vff);
                if (!ffn) return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
                backend_->layernorm(x, static_cast<const float*>(vw.ln2_w->data),
                                    vw.ln2_b ? static_cast<const float*>(vw.ln2_b->data) : nullptr,
                                    norm, n_pos, vh, eps);
                backend_->matmul(vw.fc1_w->type, vw.fc1_w->data, norm, ffn, n_pos, vff, vh, vision_arena);
                add_bias_rows_inplace(ffn, n_pos, vff, vw.fc1_b);
                backend_->gelu_inplace(ffn, n_pos * vff);
                backend_->matmul(vw.fc2_w->type, vw.fc2_w->data, ffn, proj, n_pos, vh, vff, vision_arena);
                add_bias_rows_inplace(proj, n_pos, vh, vw.fc2_b);
                vec_add_scaled_inplace(x, proj, 1.0f, static_cast<size_t>(n_pos) * vh);
            }
        }
    }

    if (vis_post_ln_w_) {
        backend_->layernorm(x, static_cast<const float*>(vis_post_ln_w_->data),
                            vis_post_ln_b_ ? static_cast<const float*>(vis_post_ln_b_->data) : nullptr,
                            x, n_pos, vh, eps);
    }

    // Spatial PixelShuffle / PixelUnshuffle + Projector MLP
    {
        StaticArena::Scope m_scope(vision_arena);
        const uint32_t merged_dim = vh * merge * merge;
        float* merged = vision_arena.alloc_array<float>(static_cast<size_t>(n_out) * merged_dim);
        if (!merged) return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
        patch_merge_permute_rowmajor(x, pos_w, pos_h, vh, merge, merged);

        if (hp_.vis_projector == VisionProjectorType::Idefics3) {
            backend_->matmul(mm_proj_w_->type, mm_proj_w_->data, merged, out_visual_embeds.data(),
                             n_out, hp_.hidden_dim, merged_dim, vision_arena);
        } else {
            // LFM2: optional mm.input_norm (eps=1e-5) -> mm.1 -> GELU -> mm.2
            if (mm_input_norm_w_) {
                backend_->layernorm(merged, static_cast<const float*>(mm_input_norm_w_->data),
                                    mm_input_norm_b_ ? static_cast<const float*>(mm_input_norm_b_->data) : nullptr,
                                    merged, n_out, merged_dim, 1e-5f);
            }
            const uint32_t up_dim = static_cast<uint32_t>(mm_up_w_->dims[1]);
            float* mid = vision_arena.alloc_array<float>(static_cast<size_t>(n_out) * up_dim);
            if (!mid) return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
            backend_->matmul(mm_up_w_->type, mm_up_w_->data, merged, mid, n_out, up_dim, merged_dim, vision_arena);
            add_bias_rows_inplace(mid, n_out, up_dim, mm_up_b_);
            backend_->gelu_inplace(mid, n_out * up_dim);
            backend_->matmul(mm_down_w_->type, mm_down_w_->data, mid, out_visual_embeds.data(),
                             n_out, hp_.hidden_dim, up_dim, vision_arena);
            add_bias_rows_inplace(out_visual_embeds.data(), n_out, hp_.hidden_dim, mm_down_b_);
        }
    }

    auto te1 = Clock::now();
    out_encode_ms = elapsed_ms(te0, te1);
    if (out_canvas) *out_canvas = std::move(canvas);
    return PRT_OK;
}

// Qwen3-VL Vision Encoder (24-layer 2D-RoPE ViT + Temporal Conv2D Pair + 3 DeepStack Mergers):
// Supports single-shot CoreML 16-Core ANE offload returning packed [main | ds0 | ds1 | ds2] + CPU AMX/GCD fallback.
prt_status_t EngineImpl::encode_image_qwen3vl(
    const prt_image_view_t& img,
    StaticArena& vision_arena,
    std::vector<float>& out_visual_embeds,
    uint32_t& out_num_visual_tokens,
    uint32_t& out_patches_total,
    uint32_t& out_patches_cached,
    double& out_preprocess_ms,
    double& out_encode_ms,
    VisualCanvasInfo* out_canvas
) {
    (void)out_patches_cached;
    const uint32_t ps = hp_.vis_patch_size;   // 16
    const uint32_t merge = std::max(1u, hp_.vis_spatial_merge); // 2
    // Fixed 448x448 (28x28=784 patches -> 14x14=196 visual tokens) balances crisp receipt OCR,
    // ANE compatibility, and <200 MB Dirty RAM on 4GB iPhones.
    const uint32_t tile_sz = 448u;
    const uint32_t pos_w = tile_sz / ps;      // 28
    const uint32_t pos_h = tile_sz / ps;      // 28
    const uint32_t n_pos = pos_w * pos_h;     // 784
    const uint32_t out_w = pos_w / merge;     // 14
    const uint32_t out_h = pos_h / merge;     // 14
    const uint32_t n_out = out_w * out_h;     // 196
    const uint32_t n_ds  = hp_.n_deepstack_layers;

    out_num_visual_tokens = n_out;
    out_patches_total = n_pos;
    out_visual_embeds.resize(static_cast<size_t>(n_out) * hp_.hidden_dim);

    VisualCanvasInfo canvas;
    canvas.projector = VisionProjectorType::Qwen3VL;
    canvas.ref_nx = out_w;
    canvas.ref_ny = out_h;
    canvas.n_deepstack_layers = n_ds;
    if (n_ds > 0) canvas.deepstack_embeds.resize(static_cast<size_t>(n_out) * n_ds * hp_.hidden_dim, 0.0f);
    VisualTileMeta tm {};
    tm.tok_w = out_w;
    tm.tok_h = out_h;
    canvas.tiles.push_back(tm);

    StaticArena::Scope tile_scope(vision_arena);
    float* chw = vision_arena.alloc_array<float>(3ULL * tile_sz * tile_sz);
    if (!chw) return PRT_ERR_MEMORY_BUDGET_EXCEEDED;

    auto t0 = Clock::now();
    const bool use_native_preproc = (!img.plane0_data && img.platform_native_handle);
    if (use_native_preproc) {
        backend_->preprocess_image_fused(img, tile_sz, tile_sz, ps, hp_.image_mean, hp_.image_inv_std, chw, nullptr);
    } else {
        std::vector<uint8_t> rgb;
        resize_rgb8_bicubic(img, tile_sz, tile_sz, rgb);
        rgb8_crop_to_chw_norm(rgb.data(), tile_sz, 0, 0, tile_sz, tile_sz, hp_.image_mean, hp_.image_inv_std, chw);
    }
    auto t1 = Clock::now();
    out_preprocess_ms = elapsed_ms(t0, t1);

    auto te0 = Clock::now();
    // Fast-path: CoreML 16-Core ANE returning packed [n_out, (1 + n_ds) * hidden_dim]
    if (vision_accel_ && vision_accel_->is_available()) {
        const uint32_t packed_dim = hp_.hidden_dim * (1u + n_ds);
        std::vector<float> packed(static_cast<size_t>(n_out) * packed_dim);
        if (vision_accel_->encode_fixed_slice(chw, tile_sz, packed.data(), n_out, packed_dim)) {
            const size_t h = hp_.hidden_dim;
            for (uint32_t t = 0; t < n_out; ++t) {
                const float* src = packed.data() + static_cast<size_t>(t) * packed_dim;
                std::memcpy(out_visual_embeds.data() + static_cast<size_t>(t) * h, src, h * sizeof(float));
                if (n_ds > 0) {
                    std::memcpy(canvas.deepstack_embeds.data() + static_cast<size_t>(t) * n_ds * h,
                                src + h, static_cast<size_t>(n_ds) * h * sizeof(float));
                }
            }
            auto te1 = Clock::now();
            out_encode_ms = elapsed_ms(te0, te1);
            if (out_canvas) *out_canvas = std::move(canvas);
            return PRT_OK;
        }
    }

    // CPU AMX + Head-Parallel GCD Qwen3-VL ViT fallback
    const uint32_t vh = hp_.vis_hidden_dim;
    const uint32_t vff = hp_.vis_ffn_dim;
    const uint32_t nh = hp_.vis_n_heads;
    const uint32_t hd = vh / nh;
    const float eps = hp_.vis_ln_eps;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));

    float* x = vision_arena.alloc_array<float>(static_cast<size_t>(n_pos) * vh);
    if (!x) return PRT_ERR_MEMORY_BUDGET_EXCEEDED;

    // 1. Temporal-merge Conv2D (w0 + w1 on same still frame) + bias + align_corners bilinear pos_embd,
    //    then reorder into 2x2 window-major order (ty, tx, dy, dx) matching mtmd_graph_qwen3vl!
    {
        StaticArena::Scope p_scope(vision_arena);
        const uint32_t patch_in = 3 * ps * ps;
        float* cols = vision_arena.alloc_array<float>(static_cast<size_t>(n_pos) * patch_in);
        float* x_grid = vision_arena.alloc_array<float>(static_cast<size_t>(n_pos) * vh);
        float* x_tmp  = vis_patch_w1_ ? vision_arena.alloc_array<float>(static_cast<size_t>(n_pos) * vh) : nullptr;
        if (!cols || !x_grid || (vis_patch_w1_ && !x_tmp)) return PRT_ERR_MEMORY_BUDGET_EXCEEDED;

        const size_t plane = static_cast<size_t>(tile_sz) * tile_sz;
        for (uint32_t py = 0; py < pos_h; ++py) {
            for (uint32_t px = 0; px < pos_w; ++px) {
                float* dst = cols + static_cast<size_t>(py * pos_w + px) * patch_in;
                size_t k = 0;
                for (uint32_t c = 0; c < 3; ++c) {
                    const float* cp = chw + c * plane;
                    for (uint32_t dy = 0; dy < ps; ++dy) {
                        const float* row = cp + static_cast<size_t>(py * ps + dy) * tile_sz + px * ps;
                        std::memcpy(dst + k, row, ps * sizeof(float));
                        k += ps;
                    }
                }
            }
        }
        backend_->matmul(vis_patch_w_->type, vis_patch_w_->data, cols, x_grid, n_pos, vh, patch_in, vision_arena);
        if (vis_patch_w1_) {
            backend_->matmul(vis_patch_w1_->type, vis_patch_w1_->data, cols, x_tmp, n_pos, vh, patch_in, vision_arena);
            vec_add_scaled_inplace(x_grid, x_tmp, 1.0f, static_cast<size_t>(n_pos) * vh);
        }
        add_bias_rows_inplace(x_grid, n_pos, vh, vis_patch_b_);

        if (vis_pos_embd_ && vis_pos_embd_->type == TensorType::F32) {
            const auto* pos_tbl = static_cast<const float*>(vis_pos_embd_->data);
            const uint32_t src_side = static_cast<uint32_t>(std::lround(std::sqrt(static_cast<double>(vis_pos_embd_->dims[1]))));
            float* pos_rs = vision_arena.alloc_array<float>(static_cast<size_t>(n_pos) * vh);
            if (!pos_rs) return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
            bilinear_resize_pos_embd(pos_tbl, src_side, pos_w, pos_h, vh, /*align_corners=*/true, pos_rs);
            vec_add_scaled_inplace(x_grid, pos_rs, 1.0f, static_cast<size_t>(n_pos) * vh);
        }

        // Spatial 2x2 window reorder: (ty, tx, dy, dx) so every 4 consecutive tokens form a merged group
        uint32_t dst_tok = 0;
        for (uint32_t ty = 0; ty < out_h; ++ty) {
            for (uint32_t tx = 0; tx < out_w; ++tx) {
                for (uint32_t dy = 0; dy < merge; ++dy) {
                    for (uint32_t dx = 0; dx < merge; ++dx) {
                        const uint32_t src_tok = (ty * merge + dy) * pos_w + (tx * merge + dx);
                        std::memcpy(x + static_cast<size_t>(dst_tok++) * vh,
                                    x_grid + static_cast<size_t>(src_tok) * vh, vh * sizeof(float));
                    }
                }
            }
        }
    }

    // 2. 24-Layer Qwen3-VL ViT with fused QKV + 2D Vision RoPE + intermediate DeepStack mergers
    {
        StaticArena::Scope l_scope(vision_arena);
        float* norm = vision_arena.alloc_array<float>(static_cast<size_t>(n_pos) * vh);
        float* proj = vision_arena.alloc_array<float>(static_cast<size_t>(n_pos) * vh);
        if (!norm || !proj) return PRT_ERR_MEMORY_BUDGET_EXCEEDED;

        uint32_t ds_idx = 0;
        for (uint32_t l = 0; l < hp_.vis_n_layers; ++l) {
            const auto& vw = vis_layers_[l];
            {
                StaticArena::Scope a_scope(vision_arena);
                float* qkv = vision_arena.alloc_array<float>(static_cast<size_t>(n_pos) * 3 * vh);
                float* q   = vision_arena.alloc_array<float>(static_cast<size_t>(n_pos) * vh);
                float* k   = vision_arena.alloc_array<float>(static_cast<size_t>(n_pos) * vh);
                float* v   = vision_arena.alloc_array<float>(static_cast<size_t>(n_pos) * vh);
                if (!qkv || !q || !k || !v) return PRT_ERR_MEMORY_BUDGET_EXCEEDED;

                backend_->layernorm(x, static_cast<const float*>(vw.ln1_w->data),
                                    vw.ln1_b ? static_cast<const float*>(vw.ln1_b->data) : nullptr,
                                    norm, n_pos, vh, eps);
                backend_->matmul(vw.wqkv->type, vw.wqkv->data, norm, qkv, n_pos, 3 * vh, vh, vision_arena);
                add_bias_rows_inplace(qkv, n_pos, 3 * vh, vw.qkvb);
                for (uint32_t t = 0; t < n_pos; ++t) {
                    const float* row = qkv + static_cast<size_t>(t) * 3 * vh;
                    std::memcpy(q + static_cast<size_t>(t) * vh, row + 0 * vh, vh * sizeof(float));
                    std::memcpy(k + static_cast<size_t>(t) * vh, row + 1 * vh, vh * sizeof(float));
                    std::memcpy(v + static_cast<size_t>(t) * vh, row + 2 * vh, vh * sizeof(float));
                }
                apply_qwen3vl_vision_rope_2d(q, pos_w, pos_h, merge, nh, hd);
                apply_qwen3vl_vision_rope_2d(k, pos_w, pos_h, merge, nh, hd);

                backend_->vit_bidirectional_attn(q, k, v, norm, n_pos, nh, hd, attn_scale, vision_arena);
                backend_->matmul(vw.wo->type, vw.wo->data, norm, proj, n_pos, vh, vh, vision_arena);
                add_bias_rows_inplace(proj, n_pos, vh, vw.ob);
                vec_add_scaled_inplace(x, proj, 1.0f, static_cast<size_t>(n_pos) * vh);
            }
            {
                StaticArena::Scope f_scope(vision_arena);
                float* ffn = vision_arena.alloc_array<float>(static_cast<size_t>(n_pos) * vff);
                if (!ffn) return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
                backend_->layernorm(x, static_cast<const float*>(vw.ln2_w->data),
                                    vw.ln2_b ? static_cast<const float*>(vw.ln2_b->data) : nullptr,
                                    norm, n_pos, vh, eps);
                backend_->matmul(vw.fc1_w->type, vw.fc1_w->data, norm, ffn, n_pos, vff, vh, vision_arena);
                add_bias_rows_inplace(ffn, n_pos, vff, vw.fc1_b);
                backend_->gelu_inplace(ffn, n_pos * vff);
                backend_->matmul(vw.fc2_w->type, vw.fc2_w->data, ffn, proj, n_pos, vh, vff, vision_arena);
                add_bias_rows_inplace(proj, n_pos, vh, vw.fc2_b);
                vec_add_scaled_inplace(x, proj, 1.0f, static_cast<size_t>(n_pos) * vh);
            }
            // Extract DeepStack feature if present at this layer (layers 5, 11, 17 for Qwen3-VL-2B)
            if (vw.has_deepstack() && ds_idx < n_ds) {
                StaticArena::Scope ds_scope(vision_arena);
                const uint32_t m_dim = vh * merge * merge; // 4096
                const uint32_t fc1_d = static_cast<uint32_t>(vw.ds_fc1_w->dims[1]);
                float* ds_in  = vision_arena.alloc_array<float>(static_cast<size_t>(n_out) * m_dim);
                float* ds_mid = vision_arena.alloc_array<float>(static_cast<size_t>(n_out) * fc1_d);
                float* ds_out = vision_arena.alloc_array<float>(static_cast<size_t>(n_out) * hp_.hidden_dim);
                if (!ds_in || !ds_mid || !ds_out) return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
                backend_->layernorm(x, static_cast<const float*>(vw.ds_norm_w->data),
                                    vw.ds_norm_b ? static_cast<const float*>(vw.ds_norm_b->data) : nullptr,
                                    ds_in, n_out, m_dim, eps);
                backend_->matmul(vw.ds_fc1_w->type, vw.ds_fc1_w->data, ds_in, ds_mid, n_out, fc1_d, m_dim, vision_arena);
                add_bias_rows_inplace(ds_mid, n_out, fc1_d, vw.ds_fc1_b);
                backend_->gelu_inplace(ds_mid, n_out * fc1_d);
                backend_->matmul(vw.ds_fc2_w->type, vw.ds_fc2_w->data, ds_mid, ds_out, n_out, hp_.hidden_dim, fc1_d, vision_arena);
                add_bias_rows_inplace(ds_out, n_out, hp_.hidden_dim, vw.ds_fc2_b);
                const size_t h = hp_.hidden_dim;
                for (uint32_t t = 0; t < n_out; ++t) {
                    std::memcpy(canvas.deepstack_embeds.data() + (static_cast<size_t>(t) * n_ds + ds_idx) * h,
                                ds_out + static_cast<size_t>(t) * h, h * sizeof(float));
                }
                ++ds_idx;
            }
        }
    }

    // 3. Final post_ln (per patch) -> zero-copy 2x2 grouped mm.0 -> GELU -> mm.2
    if (vis_post_ln_w_) {
        backend_->layernorm(x, static_cast<const float*>(vis_post_ln_w_->data),
                            vis_post_ln_b_ ? static_cast<const float*>(vis_post_ln_b_->data) : nullptr,
                            x, n_pos, vh, eps);
    }
    {
        StaticArena::Scope m_scope(vision_arena);
        const uint32_t m_dim = vh * merge * merge; // 4096
        const uint32_t up_dim = static_cast<uint32_t>(mm_up_w_->dims[1]);
        float* mid = vision_arena.alloc_array<float>(static_cast<size_t>(n_out) * up_dim);
        if (!mid) return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
        backend_->matmul(mm_up_w_->type, mm_up_w_->data, x, mid, n_out, up_dim, m_dim, vision_arena);
        add_bias_rows_inplace(mid, n_out, up_dim, mm_up_b_);
        backend_->gelu_inplace(mid, n_out * up_dim);
        backend_->matmul(mm_down_w_->type, mm_down_w_->data, mid, out_visual_embeds.data(),
                         n_out, hp_.hidden_dim, up_dim, vision_arena);
        add_bias_rows_inplace(out_visual_embeds.data(), n_out, hp_.hidden_dim, mm_down_b_);
    }

    auto te1 = Clock::now();
    out_encode_ms = elapsed_ms(te0, te1);
    if (out_canvas) *out_canvas = std::move(canvas);
    return PRT_OK;
}

prt_status_t EngineImpl::encode_image(
    const prt_image_view_t& img,
    StaticArena& vision_arena,
    std::vector<float>& out_visual_embeds,
    uint32_t& out_num_visual_tokens,
    uint32_t& out_patches_total,
    uint32_t& out_patches_cached,
    double& out_preprocess_ms,
    double& out_encode_ms,
    VisualCanvasInfo* out_canvas
) {
    out_num_visual_tokens = 0;
    out_patches_total = 0;
    out_patches_cached = 0;
    out_preprocess_ms = 0.0;
    out_encode_ms = 0.0;
    if (out_canvas) *out_canvas = VisualCanvasInfo{};

    if (!hp_.has_vision) return PRT_ERR_UNSUPPORTED_ARCH;
    if (img.width == 0 || img.height == 0 || (!img.plane0_data && !img.platform_native_handle)) {
        return PRT_ERR_INVALID_ARGUMENT;
    }

    if (hp_.vis_projector == VisionProjectorType::MiniCPMV47) {
        return encode_image_minicpmv47(
            img, vision_arena, out_visual_embeds, out_num_visual_tokens,
            out_patches_total, out_patches_cached, out_preprocess_ms, out_encode_ms, out_canvas
        );
    }
    if (hp_.vis_projector == VisionProjectorType::Idefics3 ||
        hp_.vis_projector == VisionProjectorType::LFM2) {
        return encode_image_siglip_projector(
            img, vision_arena, out_visual_embeds, out_num_visual_tokens,
            out_patches_total, out_patches_cached, out_preprocess_ms, out_encode_ms, out_canvas
        );
    }
    if (hp_.vis_projector == VisionProjectorType::Qwen3VL) {
        return encode_image_qwen3vl(
            img, vision_arena, out_visual_embeds, out_num_visual_tokens,
            out_patches_total, out_patches_cached, out_preprocess_ms, out_encode_ms, out_canvas
        );
    }

    const auto slices = plan_dynamic_hd_slices(
        img.width, img.height, hp_.vis_image_size, mem_policy_.max_image_slices
    );
    const uint32_t toks_per_slice = hp_.visual_tokens_per_slice();
    const uint32_t patches_per_slice = hp_.total_patches_per_slice();
    out_num_visual_tokens = static_cast<uint32_t>(slices.size()) * toks_per_slice;
    out_patches_total = static_cast<uint32_t>(slices.size()) * patches_per_slice;
    out_visual_embeds.resize(static_cast<size_t>(out_num_visual_tokens) * hp_.hidden_dim);

    for (size_t s = 0; s < slices.size(); ++s) {
        StaticArena::Scope slice_scope(vision_arena);
        prt_image_view_t crop_view = make_subcrop_view(img, slices[s]);

        float* chw = vision_arena.alloc_array<float>(3ULL * hp_.vis_image_size * hp_.vis_image_size);
        uint64_t* phashes = vision_arena.alloc_array<uint64_t>(patches_per_slice);
        if (!chw || !phashes) return PRT_ERR_MEMORY_BUDGET_EXCEEDED;

        auto t0 = Clock::now();
        backend_->preprocess_image_fused(
            crop_view,
            hp_.vis_image_size,
            hp_.vis_image_size,
            hp_.vis_patch_size,
            hp_.image_mean,
            hp_.image_inv_std,
            chw,
            phashes
        );
        auto t1 = Clock::now();
        out_preprocess_ms += elapsed_ms(t0, t1);

        float* dst_slice = out_visual_embeds.data() + s * toks_per_slice * hp_.hidden_dim;
        auto t2 = Clock::now();
        bool handled_by_npu = false;
        if (vision_accel_ && vision_accel_->is_available()) {
            handled_by_npu = vision_accel_->encode_fixed_slice(
                chw, hp_.vis_image_size, dst_slice, toks_per_slice, hp_.hidden_dim
            );
        }
        if (!handled_by_npu) {
            encode_single_slice_vit(chw, phashes, vision_arena, dst_slice, out_patches_cached);
        }
        auto t3 = Clock::now();
        out_encode_ms += elapsed_ms(t2, t3);
    }

    return PRT_OK;
}

prt_status_t EngineImpl::forward_llm_embeddings(
    const float* input_embeds,
    uint32_t batch_m,
    uint32_t start_pos,
    QuantizedKVCache& kv_cache,
    StaticArena& arena,
    float* out_last_logits,
    const int32_t* pos_4d,
    const uint32_t* active_logit_rows,
    uint32_t num_active_logit_rows,
    const DeepStackBatchView* deepstack
) {
    if (hp_.hybrid_qwen35) {
        return forward_qwen35_hybrid(
            input_embeds, batch_m, start_pos, kv_cache, arena, out_last_logits,
            pos_4d, active_logit_rows, num_active_logit_rows
        );
    }
    if (hp_.hybrid_lfm2) {
        return forward_lfm2_hybrid(
            input_embeds, batch_m, start_pos, kv_cache, arena, out_last_logits,
            active_logit_rows, num_active_logit_rows
        );
    }
    if (batch_m == 0) return PRT_ERR_INVALID_ARGUMENT;
    if (start_pos + batch_m > kv_cache.max_seq_len()) return PRT_ERR_MEMORY_BUDGET_EXCEEDED;

    StaticArena::Scope scope(arena);
    const uint32_t h = hp_.hidden_dim;
    const uint32_t q_dim = hp_.n_heads * hp_.head_dim;
    const uint32_t kv_dim = hp_.n_kv_heads * hp_.head_dim;
    const uint32_t ffn = hp_.ffn_dim;

    float* x        = arena.alloc_array<float>(static_cast<size_t>(batch_m) * h);
    float* x_norm   = arena.alloc_array<float>(static_cast<size_t>(batch_m) * h);
    float* q_buf    = arena.alloc_array<float>(static_cast<size_t>(batch_m) * q_dim);
    float* k_buf    = arena.alloc_array<float>(static_cast<size_t>(batch_m) * kv_dim);
    float* v_buf    = arena.alloc_array<float>(static_cast<size_t>(batch_m) * kv_dim);
    float* attn_out = arena.alloc_array<float>(static_cast<size_t>(batch_m) * q_dim);
    float* proj_out = arena.alloc_array<float>(static_cast<size_t>(batch_m) * h);
    float* gate_buf = arena.alloc_array<float>(static_cast<size_t>(batch_m) * ffn);
    float* up_buf   = arena.alloc_array<float>(static_cast<size_t>(batch_m) * ffn);
    float* act_buf  = arena.alloc_array<float>(static_cast<size_t>(batch_m) * ffn);
    uint32_t* pos_ids = arena.alloc_array<uint32_t>(batch_m);

    if (!x || !x_norm || !q_buf || !k_buf || !v_buf || !attn_out || !proj_out ||
        !gate_buf || !up_buf || !act_buf || !pos_ids) {
        return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
    }

    std::memcpy(x, input_embeds, static_cast<size_t>(batch_m) * h * sizeof(float));
    const uint32_t rope_base = kv_cache.current_rope_pos();
    for (uint32_t m = 0; m < batch_m; ++m) {
        pos_ids[m] = pos_4d ? static_cast<uint32_t>(pos_4d[static_cast<size_t>(m) * 4]) : (rope_base + m);
    }

    // Fast path: whole-model single-VkCommandBuffer fused GPU execution (0 per-layer fences!)
    const bool use_sparse_head = (out_last_logits && active_logit_rows && num_active_logit_rows > 0 &&
                                  num_active_logit_rows * 8u < hp_.vocab_size &&
                                  tokenizer_.vocab_size() <= hp_.vocab_size);
    const bool graph_eligible = (!pos_4d && !deepstack);
    if (graph_eligible) {
        bool graph_ok = false;
        if (use_sparse_head) {
            if (backend_->forward_llm_graph(&kv_cache, input_embeds, batch_m, start_pos, pos_ids, nullptr, x_norm)) {
                backend_->matvec_rows(output_weight_->type, output_weight_->data, x_norm, out_last_logits,
                                      active_logit_rows, num_active_logit_rows, h, arena);
                if (hp_.logit_scale != 1.0f) {
                    for (uint32_t k = 0; k < num_active_logit_rows; ++k) {
                        const uint32_t v = active_logit_rows[k];
                        if (v < hp_.vocab_size) out_last_logits[v] *= hp_.logit_scale;
                    }
                }
                graph_ok = true;
            }
        } else {
            graph_ok = backend_->forward_llm_graph(&kv_cache, input_embeds, batch_m, start_pos, pos_ids, out_last_logits, nullptr);
        }
        if (graph_ok) {
            kv_cache.advance_seq_len(start_pos + batch_m);
            kv_cache.advance_rope_pos(batch_m);
            return PRT_OK;
        }
    }
    // Never silently fall back to an empty CPU KV cache if this session already populated
    // GPU-resident KV history at [0..start_pos) (e.g. interrupted by backgrounding or DEVICE_LOST).
    if (start_pos > 0 && backend_->has_active_llm_graph_session(&kv_cache)) {
        backend_->invalidate_llm_graph(&kv_cache);
        return PRT_ERR_BACKEND_UNAVAILABLE;
    }

    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hp_.head_dim));

    auto linear_op = [&](const TensorView* w, const float* in, float* out, uint32_t out_d, uint32_t in_d) {
        if (batch_m == 1) {
            backend_->matvec(w->type, w->data, in, out, out_d, in_d, arena);
        } else {
            backend_->matmul(w->type, w->data, in, out, batch_m, out_d, in_d, arena);
        }
    };
    auto linear_pair_op = [&](const TensorView* wa, const TensorView* wb, const float* in,
                              float* oa, float* ob, uint32_t da, uint32_t db, uint32_t in_d) {
        if (batch_m == 1 && wa->type == wb->type) {
            backend_->matvec_pair(wa->type, wa->data, wb->data, in, oa, ob, da, db, in_d, arena);
        } else {
            linear_op(wa, in, oa, da, in_d);
            linear_op(wb, in, ob, db, in_d);
        }
    };

    for (uint32_t l = 0; l < hp_.n_layers; ++l) {
        const auto& lw = llm_layers_[l];

        backend_->rmsnorm(x, static_cast<const float*>(lw.attn_norm->data), x_norm, batch_m, h, hp_.rms_eps);
        linear_op(lw.wq, x_norm, q_buf, q_dim, h);
        linear_pair_op(lw.wk, lw.wv, x_norm, k_buf, v_buf, kv_dim, kv_dim, h);

        // Optional Qwen2/Qwen2.5 QKV biases
        if (lw.bq && lw.bq->type == TensorType::F32) {
            const auto* b = static_cast<const float*>(lw.bq->data);
            for (uint32_t m = 0; m < batch_m; ++m) vec_add_scaled_inplace(q_buf + size_t(m) * q_dim, b, 1.0f, q_dim);
        }
        if (lw.bk && lw.bk->type == TensorType::F32) {
            const auto* b = static_cast<const float*>(lw.bk->data);
            for (uint32_t m = 0; m < batch_m; ++m) vec_add_scaled_inplace(k_buf + size_t(m) * kv_dim, b, 1.0f, kv_dim);
        }
        if (lw.bv && lw.bv->type == TensorType::F32) {
            const auto* b = static_cast<const float*>(lw.bv->data);
            for (uint32_t m = 0; m < batch_m; ++m) vec_add_scaled_inplace(v_buf + size_t(m) * kv_dim, b, 1.0f, kv_dim);
        }

        // Optional Qwen3 per-head QK RMSNorm (applied per head before RoPE)
        if (lw.q_norm && lw.q_norm->type == TensorType::F32) {
            backend_->rmsnorm(q_buf, static_cast<const float*>(lw.q_norm->data), q_buf, batch_m * hp_.n_heads, hp_.head_dim, hp_.rms_eps);
        }
        if (lw.k_norm && lw.k_norm->type == TensorType::F32) {
            backend_->rmsnorm(k_buf, static_cast<const float*>(lw.k_norm->data), k_buf, batch_m * hp_.n_kv_heads, hp_.head_dim, hp_.rms_eps);
        }

        if (hp_.use_imrope && pos_4d) {
            apply_interleaved_mrope(q_buf, batch_m, hp_.n_heads, hp_.head_dim, hp_.rope_dims,
                                    hp_.rope_theta, hp_.mrope_sections, pos_4d, rope_base);
            apply_interleaved_mrope(k_buf, batch_m, hp_.n_kv_heads, hp_.head_dim, hp_.rope_dims,
                                    hp_.rope_theta, hp_.mrope_sections, pos_4d, rope_base);
        } else {
            backend_->rope_inplace(q_buf, batch_m, hp_.n_heads, hp_.head_dim, pos_ids, hp_.rope_theta, hp_.rope_neox);
            backend_->rope_inplace(k_buf, batch_m, hp_.n_kv_heads, hp_.head_dim, pos_ids, hp_.rope_theta, hp_.rope_neox);
        }

        backend_->gqa_attention_q8kv(
            l, q_buf, k_buf, v_buf, attn_out,
            batch_m, start_pos, hp_.n_heads, hp_.n_kv_heads, hp_.head_dim,
            attn_scale, kv_cache, arena
        );

        linear_op(lw.wo, attn_out, proj_out, h, q_dim);
        vec_add_scaled_inplace(x, proj_out, hp_.scale_depth_factor, static_cast<size_t>(batch_m) * h);

        backend_->rmsnorm(x, static_cast<const float*>(lw.ffn_norm->data), x_norm, batch_m, h, hp_.rms_eps);
        linear_pair_op(lw.w_gate, lw.w_up, x_norm, gate_buf, up_buf, ffn, ffn, h);
        backend_->swiglu(gate_buf, up_buf, act_buf, batch_m * ffn);
        linear_op(lw.w_down, act_buf, proj_out, h, ffn);
        vec_add_scaled_inplace(x, proj_out, hp_.scale_depth_factor, static_cast<size_t>(batch_m) * h);

        // Qwen3-VL DeepStack visual injection into early LLM layers (l = 0..n_deepstack_layers-1)
        if (deepstack && deepstack->data && l < deepstack->n_layers) {
            for (uint32_t k = 0; k < deepstack->count; ++k) {
                const uint32_t m_idx = deepstack->batch_offset + k;
                if (m_idx < batch_m) {
                    const float* ds_vec = deepstack->data + (static_cast<size_t>(k) * deepstack->n_layers + l) * h;
                    vec_add_scaled_inplace(x + static_cast<size_t>(m_idx) * h, ds_vec, 1.0f, h);
                }
            }
        }
    }

    kv_cache.advance_seq_len(start_pos + batch_m);
    if (!pos_4d) kv_cache.advance_rope_pos(batch_m);

    if (out_last_logits) {
        const float* last_hidden = x + static_cast<size_t>(batch_m - 1) * h;
        float* last_norm = x_norm;
        backend_->rmsnorm(last_hidden, static_cast<const float*>(output_norm_->data), last_norm, 1, h, hp_.rms_eps);
        if (active_logit_rows && num_active_logit_rows > 0 && num_active_logit_rows * 8u < hp_.vocab_size &&
            tokenizer_.vocab_size() <= hp_.vocab_size) {
            backend_->matvec_rows(output_weight_->type, output_weight_->data, last_norm, out_last_logits,
                                  active_logit_rows, num_active_logit_rows, h, arena);
            if (hp_.logit_scale != 1.0f) {
                for (uint32_t k = 0; k < num_active_logit_rows; ++k) {
                    const uint32_t v = active_logit_rows[k];
                    if (v < hp_.vocab_size) out_last_logits[v] *= hp_.logit_scale;
                }
            }
        } else {
            backend_->matvec(output_weight_->type, output_weight_->data, last_norm, out_last_logits, hp_.vocab_size, h, arena);
            if (hp_.logit_scale != 1.0f) {
                for (uint32_t v = 0; v < hp_.vocab_size; ++v) out_last_logits[v] *= hp_.logit_scale;
            }
        }
    }

    return PRT_OK;
}

// ── Qwen3.5 / MiniCPM-V 4.7 hybrid forward ─────────────────────────────────
// Mirrors llama.cpp src/models/qwen35.cpp + ggml CPU kernels (ssm_conv, gated_delta_net, IMROPE):
//   linear layers: qkv/z/alpha/beta proj -> causal depthwise conv(K)+SiLU -> L2Norm(q,k)
//                  -> gated delta rule (decay = exp(softplus(alpha+dt_bias) * -exp(A_log)))
//                  -> RMSNorm(out) * SiLU(z) -> out proj
//   attention layers: q|gate per head -> QK-RMSNorm -> partial NEOX RoPE (rope_dims) -> GQA
//                  -> out * sigmoid(gate) -> out proj
//   every layer: x += mixer(RMSNorm(x)); x += SwiGLU(RMSNorm_post(x))
prt_status_t EngineImpl::forward_qwen35_hybrid(
    const float* input_embeds,
    uint32_t M,
    uint32_t start_pos,
    QuantizedKVCache& kv,
    StaticArena& arena,
    float* out_last_logits,
    const int32_t* pos_4d,
    const uint32_t* active_logit_rows,
    uint32_t num_active_logit_rows
) {
    if (M == 0) return PRT_ERR_INVALID_ARGUMENT;
    if (start_pos + M > kv.max_seq_len()) return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
    if (kv.num_recurrent_layers() != hp_.n_rec_layers) return PRT_ERR_INVALID_ARGUMENT;

    StaticArena::Scope scope(arena);
    const uint32_t h = hp_.hidden_dim;
    const uint32_t ffn = hp_.ffn_dim;
    const uint32_t hd = hp_.head_dim;
    const uint32_t nh = hp_.n_heads;
    const uint32_t nkv = hp_.n_kv_heads;
    const uint32_t q_dim = nh * hd;
    const uint32_t kv_dim = nkv * hd;
    const uint32_t Sk = hp_.ssm_head_k_dim;
    const uint32_t Hk = hp_.ssm_n_k_heads;
    const uint32_t Hv = hp_.ssm_n_v_heads;
    const uint32_t Sv = hp_.ssm_head_v_dim;
    const uint32_t key_dim = Hk * Sk;
    const uint32_t value_dim = Hv * Sv;
    const uint32_t conv_ch = hp_.ssm_conv_channels();
    const uint32_t Kc = hp_.ssm_conv_kernel;
    const uint32_t rope_dims = hp_.rope_dims ? hp_.rope_dims : hd;
    const uint32_t half_rot = rope_dims / 2;
    const float eps = hp_.rms_eps;

    const size_t big_w = std::max<size_t>(conv_ch, 2ull * q_dim);
    const size_t mid_w = std::max<size_t>(value_dim, q_dim);
    float* x        = arena.alloc_array<float>(size_t(M) * h);
    float* xn       = arena.alloc_array<float>(size_t(M) * h);
    float* proj     = arena.alloc_array<float>(size_t(M) * h);
    float* big      = arena.alloc_array<float>(size_t(M) * big_w);
    float* conv_out = arena.alloc_array<float>(size_t(M) * conv_ch);
    float* zbuf     = arena.alloc_array<float>(size_t(M) * mid_w);
    float* core     = arena.alloc_array<float>(size_t(M) * mid_w);
    float* kbuf     = arena.alloc_array<float>(size_t(M) * kv_dim);
    float* vbuf     = arena.alloc_array<float>(size_t(M) * kv_dim);
    float* alpha    = arena.alloc_array<float>(size_t(M) * Hv);
    float* beta     = arena.alloc_array<float>(size_t(M) * Hv);
    float* gate_buf = arena.alloc_array<float>(size_t(M) * ffn);
    float* up_buf   = arena.alloc_array<float>(size_t(M) * ffn);
    float* act_buf  = arena.alloc_array<float>(size_t(M) * ffn);
    float* inv_freq = arena.alloc_array<float>(half_rot);
    if (!x || !xn || !proj || !big || !conv_out || !zbuf || !core || !kbuf || !vbuf ||
        !alpha || !beta || !gate_buf || !up_buf || !act_buf || !inv_freq) {
        return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
    }
    std::memcpy(x, input_embeds, size_t(M) * h * sizeof(float));
    // Interleaved MRoPE (IMROPE): sections [11, 11, 10, 0], section_order = zyxt for MiniCPM-V 4.7
    for (uint32_t i = 0; i < half_rot; ++i) {
        inv_freq[i] = std::pow(hp_.rope_theta, -2.0f * float(i) / float(rope_dims));
    }

    const uint32_t rope_base = kv.current_rope_pos();
    const int32_t sec0 = hp_.mrope_sections[0];
    const int32_t sec1 = hp_.mrope_sections[1];
    const int32_t sec2 = hp_.mrope_sections[2];
    const int32_t sect_dims = std::max<int32_t>(1, sec0 + sec1 + sec2 + hp_.mrope_sections[3]);

    auto linear = [&](const TensorView* w, const float* in, float* out, uint32_t out_d, uint32_t in_d) {
        if (M == 1) backend_->matvec(w->type, w->data, in, out, out_d, in_d, arena);
        else        backend_->matmul(w->type, w->data, in, out, M, out_d, in_d, arena);
    };
    auto linear_pair = [&](const TensorView* wa, const TensorView* wb, const float* in,
                           float* oa, float* ob, uint32_t da, uint32_t db, uint32_t in_d) {
        if (M == 1 && wa->type == wb->type) {
            backend_->matvec_pair(wa->type, wa->data, wb->data, in, oa, ob, da, db, in_d, arena);
        } else {
            linear(wa, in, oa, da, in_d);
            linear(wb, in, ob, db, in_d);
        }
    };
    auto rope_rows = [&](float* buf, uint32_t n_heads_r) {
        for (uint32_t t = 0; t < M; ++t) {
            const float p0 = pos_4d ? float(pos_4d[size_t(t) * 4 + 0]) : float(rope_base + t);
            const float p1 = pos_4d ? float(pos_4d[size_t(t) * 4 + 1]) : float(rope_base + t);
            const float p2 = pos_4d ? float(pos_4d[size_t(t) * 4 + 2]) : float(rope_base + t);
            const float p3 = pos_4d ? float(pos_4d[size_t(t) * 4 + 3]) : 0.0f;
            for (uint32_t hh = 0; hh < n_heads_r; ++hh) {
                float* v = buf + (size_t(t) * n_heads_r + hh) * hd;
                for (uint32_t i = 0; i < half_rot; ++i) {
                    float p = p0;
                    if (pos_4d) {
                        const int32_t sector = static_cast<int32_t>(i) % sect_dims;
                        if (sector % 3 == 1 && sector < 3 * sec1)      p = p1;
                        else if (sector % 3 == 2 && sector < 3 * sec2) p = p2;
                        else if (sector % 3 == 0 && sector < 3 * sec0) p = p0;
                        else                                           p = p3;
                    }
                    const float ang = p * inv_freq[i];
                    const float c = std::cos(ang), sn = std::sin(ang);
                    const float x0 = v[i], x1 = v[i + half_rot];
                    v[i]            = x0 * c - x1 * sn;
                    v[i + half_rot] = x0 * sn + x1 * c;
                }
            }
        }
    };
    const float out_scale = 1.0f / std::sqrt(float(Sv));

    for (uint32_t l = 0; l < hp_.n_layers; ++l) {
        const auto& lw = llm_layers_[l];
        const uint32_t slot = hp_.layer_slot[l];
        backend_->rmsnorm(x, static_cast<const float*>(lw.attn_norm->data), xn, M, h, eps);

        if (hp_.is_recurrent[l]) {
            linear_pair(lw.ssm_qkv, lw.ssm_z, xn, big, zbuf, conv_ch, value_dim, h);
            linear_pair(lw.ssm_beta, lw.ssm_alpha, xn, beta, alpha, Hv, Hv, h);
            const float* dt_b  = static_cast<const float*>(lw.ssm_dt_bias->data);
            const float* a_neg = static_cast<const float*>(lw.ssm_a->data);
            const float* cw    = static_cast<const float*>(lw.ssm_conv1d->data); // [conv_ch][Kc]
            const float* nw    = static_cast<const float*>(lw.ssm_norm->data);
            float* cs = kv.conv_state(slot);  // [Kc-1][conv_ch], oldest first
            float* S  = kv.ssm_state(slot);   // [Hv][Sv(j)][Sk(i)] (transposed state, ggml layout)

            for (uint32_t t = 0; t < M; ++t) {
                const float* xt = big + size_t(t) * conv_ch;
                float* co = conv_out + size_t(t) * conv_ch;
                // 1. -O3 NEON causal depthwise conv over [state(Kc-1) | x_t] + SiLU + state roll
                backend_->ssm_conv1d_silu_step(xt, cw, cs, co, conv_ch, Kc);

                // 2. L2-normalize q and k per head: x / sqrt(sum(x^2) + eps)
                float* q = co;
                float* k = co + key_dim;
                const float* v = co + 2 * key_dim;
                for (uint32_t hk = 0; hk < Hk; ++hk) {
                    float* qh = q + size_t(hk) * Sk;
                    float* kh = k + size_t(hk) * Sk;
#if defined(__aarch64__) || defined(_M_ARM64)
                    float32x4_t sqv = vdupq_n_f32(0.0f), skv = vdupq_n_f32(0.0f);
                    uint32_t i = 0;
                    for (; i + 3 < Sk; i += 4) {
                        const float32x4_t qv = vld1q_f32(qh + i);
                        const float32x4_t kv_ = vld1q_f32(kh + i);
                        sqv = vfmaq_f32(sqv, qv, qv);
                        skv = vfmaq_f32(skv, kv_, kv_);
                    }
                    float sq = vaddvq_f32(sqv), sk = vaddvq_f32(skv);
                    for (; i < Sk; ++i) { sq += qh[i] * qh[i]; sk += kh[i] * kh[i]; }
                    const float iq = 1.0f / std::sqrt(sq + eps);
                    const float ik = 1.0f / std::sqrt(sk + eps);
                    const float32x4_t viq = vdupq_n_f32(iq), vik = vdupq_n_f32(ik);
                    i = 0;
                    for (; i + 3 < Sk; i += 4) {
                        vst1q_f32(qh + i, vmulq_f32(vld1q_f32(qh + i), viq));
                        vst1q_f32(kh + i, vmulq_f32(vld1q_f32(kh + i), vik));
                    }
                    for (; i < Sk; ++i) { qh[i] *= iq; kh[i] *= ik; }
#else
                    float sq = 0.0f, sk = 0.0f;
                    for (uint32_t i = 0; i < Sk; ++i) { sq += qh[i] * qh[i]; sk += kh[i] * kh[i]; }
                    const float iq = 1.0f / std::sqrt(sq + eps);
                    const float ik = 1.0f / std::sqrt(sk + eps);
                    for (uint32_t i = 0; i < Sk; ++i) { qh[i] *= iq; kh[i] *= ik; }
#endif
                }

                // 3. parallel Arm64 NEON gated delta rule across all Hv value heads (0 mallocs)
                backend_->gated_delta_net_step(
                    q, k, v,
                    alpha + size_t(t) * Hv, beta + size_t(t) * Hv,
                    dt_b, a_neg, S,
                    core + size_t(t) * value_dim,
                    Hk, Hv, Sk, Sv, out_scale
                );

                // 4. -O3 NEON gated RMSNorm per head: RMSNorm(o) * w * SiLU(z)
                backend_->gated_rmsnorm_silu(
                    core + size_t(t) * value_dim,
                    zbuf + size_t(t) * value_dim,
                    nw, Hv, Sv, eps
                );
            }
            linear(lw.ssm_out, core, proj, h, value_dim);
        } else {
            linear(lw.wq, xn, big,  2 * q_dim, h);
            linear_pair(lw.wk, lw.wv, xn, kbuf, vbuf, kv_dim, kv_dim, h);
            // split interleaved [q | gate] per head
            for (uint32_t t = 0; t < M; ++t) {
                for (uint32_t hh = 0; hh < nh; ++hh) {
                    const float* src = big + size_t(t) * 2 * q_dim + size_t(hh) * 2 * hd;
                    std::memcpy(core + size_t(t) * q_dim + size_t(hh) * hd, src,      hd * sizeof(float));
                    std::memcpy(zbuf + size_t(t) * q_dim + size_t(hh) * hd, src + hd, hd * sizeof(float));
                }
            }
            backend_->rmsnorm(core, static_cast<const float*>(lw.q_norm->data), core, M * nh,  hd, eps);
            backend_->rmsnorm(kbuf, static_cast<const float*>(lw.k_norm->data), kbuf, M * nkv, hd, eps);
            rope_rows(core, nh);
            rope_rows(kbuf, nkv);
            float* attn_out = big; // q_full is consumed
            backend_->gqa_attention_q8kv(slot, core, kbuf, vbuf, attn_out, M, start_pos, nh, nkv, hd,
                                         1.0f / std::sqrt(float(hd)), kv, arena);
            backend_->mul_sigmoid_inplace(attn_out, zbuf, M * q_dim);
            linear(lw.wo, attn_out, proj, h, q_dim);
        }
        vec_add_scaled_inplace(x, proj, 1.0f, size_t(M) * h);

        backend_->rmsnorm(x, static_cast<const float*>(lw.post_attn_norm->data), xn, M, h, eps);
        linear_pair(lw.w_gate, lw.w_up, xn, gate_buf, up_buf, ffn, ffn, h);
        backend_->swiglu(gate_buf, up_buf, act_buf, M * ffn);
        linear(lw.w_down, act_buf, proj, h, ffn);
        vec_add_scaled_inplace(x, proj, 1.0f, size_t(M) * h);
    }

    kv.advance_seq_len(start_pos + M);
    if (!pos_4d) kv.advance_rope_pos(M);

    if (out_last_logits) {
        const float* last_hidden = x + size_t(M - 1) * h;
        backend_->rmsnorm(last_hidden, static_cast<const float*>(output_norm_->data), xn, 1, h, eps);
        if (active_logit_rows && num_active_logit_rows > 0 && num_active_logit_rows * 8u < hp_.vocab_size &&
            tokenizer_.vocab_size() <= hp_.vocab_size) {
            backend_->matvec_rows(output_weight_->type, output_weight_->data, xn, out_last_logits,
                                  active_logit_rows, num_active_logit_rows, h, arena);
        } else {
            backend_->matvec(output_weight_->type, output_weight_->data, xn, out_last_logits, hp_.vocab_size, h, arena);
        }
    }
    return PRT_OK;
}

// ── LiquidAI LFM2 / LFM2.5-VL Hybrid Forward (Gated ShortConv + Sparse GQA) ──
prt_status_t EngineImpl::forward_lfm2_hybrid(
    const float* input_embeds,
    uint32_t M,
    uint32_t start_pos,
    QuantizedKVCache& kv,
    StaticArena& arena,
    float* out_last_logits,
    const uint32_t* active_logit_rows,
    uint32_t num_active_logit_rows
) {
    if (M == 0) return PRT_ERR_INVALID_ARGUMENT;
    if (start_pos + M > kv.max_seq_len()) return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
    if (kv.num_recurrent_layers() != hp_.n_rec_layers) return PRT_ERR_INVALID_ARGUMENT;

    StaticArena::Scope scope(arena);
    const uint32_t h = hp_.hidden_dim;
    const uint32_t ffn = hp_.ffn_dim;
    const uint32_t nh = hp_.n_heads;
    const uint32_t nkv = hp_.n_kv_heads;
    const uint32_t hd = hp_.head_dim;
    const uint32_t q_dim = nh * hd;
    const uint32_t kv_dim = nkv * hd;
    const uint32_t Kc = hp_.ssm_conv_kernel;
    const float eps = hp_.rms_eps;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));

    float* x        = arena.alloc_array<float>(static_cast<size_t>(M) * h);
    float* xn       = arena.alloc_array<float>(static_cast<size_t>(M) * h);
    float* proj     = arena.alloc_array<float>(static_cast<size_t>(M) * h);
    float* bcx      = arena.alloc_array<float>(static_cast<size_t>(M) * 3 * h);
    float* conv_y   = arena.alloc_array<float>(static_cast<size_t>(M) * h);
    float* q_buf    = arena.alloc_array<float>(static_cast<size_t>(M) * q_dim);
    float* k_buf    = arena.alloc_array<float>(static_cast<size_t>(M) * kv_dim);
    float* v_buf    = arena.alloc_array<float>(static_cast<size_t>(M) * kv_dim);
    float* attn_out = arena.alloc_array<float>(static_cast<size_t>(M) * q_dim);
    float* gate_buf = arena.alloc_array<float>(static_cast<size_t>(M) * ffn);
    float* up_buf   = arena.alloc_array<float>(static_cast<size_t>(M) * ffn);
    float* act_buf  = arena.alloc_array<float>(static_cast<size_t>(M) * ffn);
    uint32_t* pos_ids = arena.alloc_array<uint32_t>(M);
    if (!x || !xn || !proj || !bcx || !conv_y || !q_buf || !k_buf || !v_buf ||
        !attn_out || !gate_buf || !up_buf || !act_buf || !pos_ids) {
        return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
    }

    std::memcpy(x, input_embeds, static_cast<size_t>(M) * h * sizeof(float));
    const uint32_t rope_base = kv.current_rope_pos();
    for (uint32_t m = 0; m < M; ++m) pos_ids[m] = rope_base + m;

    auto linear = [&](const TensorView* w, const float* in, float* out, uint32_t out_d, uint32_t in_d) {
        if (M == 1) backend_->matvec(w->type, w->data, in, out, out_d, in_d, arena);
        else        backend_->matmul(w->type, w->data, in, out, M, out_d, in_d, arena);
    };
    auto linear_pair = [&](const TensorView* wa, const TensorView* wb, const float* in,
                           float* oa, float* ob, uint32_t da, uint32_t db, uint32_t in_d) {
        if (M == 1 && wa->type == wb->type) {
            backend_->matvec_pair(wa->type, wa->data, wb->data, in, oa, ob, da, db, in_d, arena);
        } else {
            linear(wa, in, oa, da, in_d);
            linear(wb, in, ob, db, in_d);
        }
    };

    for (uint32_t l = 0; l < hp_.n_layers; ++l) {
        const auto& lw = llm_layers_[l];
        const uint32_t slot = hp_.layer_slot[l];
        backend_->rmsnorm(x, static_cast<const float*>(lw.attn_norm->data), xn, M, h, eps);

        if (hp_.is_recurrent[l]) {
            linear(lw.sc_in_proj, xn, bcx, 3 * h, h);
            const float* cw = static_cast<const float*>(lw.sc_conv->data);
            float* cs = kv.conv_state(slot);
            for (uint32_t t = 0; t < M; ++t) {
                lfm2_shortconv_step(bcx + static_cast<size_t>(t) * 3 * h, cw, cs,
                                    conv_y + static_cast<size_t>(t) * h, h, Kc);
            }
            linear(lw.sc_out_proj, conv_y, proj, h, h);
        } else {
            linear(lw.wq, xn, q_buf, q_dim, h);
            linear_pair(lw.wk, lw.wv, xn, k_buf, v_buf, kv_dim, kv_dim, h);
            backend_->rmsnorm(q_buf, static_cast<const float*>(lw.q_norm->data), q_buf, M * nh, hd, eps);
            backend_->rmsnorm(k_buf, static_cast<const float*>(lw.k_norm->data), k_buf, M * nkv, hd, eps);
            backend_->rope_inplace(q_buf, M, nh, hd, pos_ids, hp_.rope_theta, true);
            backend_->rope_inplace(k_buf, M, nkv, hd, pos_ids, hp_.rope_theta, true);
            backend_->gqa_attention_q8kv(slot, q_buf, k_buf, v_buf, attn_out,
                                         M, start_pos, nh, nkv, hd, attn_scale, kv, arena);
            linear(lw.wo, attn_out, proj, h, q_dim);
        }
        vec_add_scaled_inplace(x, proj, 1.0f, static_cast<size_t>(M) * h);

        backend_->rmsnorm(x, static_cast<const float*>(lw.ffn_norm->data), xn, M, h, eps);
        linear_pair(lw.w_gate, lw.w_up, xn, gate_buf, up_buf, ffn, ffn, h);
        backend_->swiglu(gate_buf, up_buf, act_buf, M * ffn);
        linear(lw.w_down, act_buf, proj, h, ffn);
        vec_add_scaled_inplace(x, proj, 1.0f, static_cast<size_t>(M) * h);
    }

    kv.advance_seq_len(start_pos + M);
    kv.advance_rope_pos(M);

    if (out_last_logits) {
        const float* last_hidden = x + static_cast<size_t>(M - 1) * h;
        backend_->rmsnorm(last_hidden, static_cast<const float*>(output_norm_->data), xn, 1, h, eps);
        if (active_logit_rows && num_active_logit_rows > 0 && num_active_logit_rows * 8u < hp_.vocab_size &&
            tokenizer_.vocab_size() <= hp_.vocab_size) {
            backend_->matvec_rows(output_weight_->type, output_weight_->data, xn, out_last_logits,
                                  active_logit_rows, num_active_logit_rows, h, arena);
        } else {
            backend_->matvec(output_weight_->type, output_weight_->data, xn, out_last_logits, hp_.vocab_size, h, arena);
        }
    }
    return PRT_OK;
}

// ── SessionImpl ─────────────────────────────────────────────────────────────

SessionImpl::SessionImpl(EngineImpl& engine) : engine_(engine) {}

prt_status_t SessionImpl::init() {
    const auto& hp = engine_.hparams();
    const auto& pol = engine_.memory_policy();

    const uint32_t kv_layers = (hp.hybrid_qwen35 || hp.hybrid_lfm2) ? std::max(1u, hp.n_attn_layers) : hp.n_layers;
    uint32_t ctx_tokens = pol.default_context_tokens;
    // On 4GB strict devices with caller-auto context, cap large 28-layer 2B models (e.g. Qwen3-VL-2B)
    // so Q8 KV cache stays <= ~64 MB and peak Dirty RAM stays well under the 350 MB iOS Jetsam gate.
    if (engine_.config().max_context_tokens == 0 && pol.tier == PRT_MEM_TIER_4GB_STRICT && ctx_tokens > 1024u) {
        const size_t bytes_per_tok = static_cast<size_t>(kv_layers) * hp.n_kv_heads * (hp.head_dim / QK8_0) * sizeof(BlockQ8_0) * 2;
        if (bytes_per_tok * ctx_tokens > 96ULL * 1024ULL * 1024ULL) {
            ctx_tokens = 1024u;
        }
    }
    if (!kv_cache_.init(kv_layers, ctx_tokens, hp.n_kv_heads, hp.head_dim)) {
        return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
    }
    if (hp.hybrid_qwen35) {
        const size_t ssm_elems = static_cast<size_t>(hp.ssm_n_v_heads) * hp.ssm_head_v_dim * hp.ssm_head_k_dim;
        if (!kv_cache_.init_recurrent(hp.n_rec_layers, hp.ssm_conv_kernel - 1, hp.ssm_conv_channels(), ssm_elems)) {
            return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
        }
    } else if (hp.hybrid_lfm2) {
        if (!kv_cache_.init_recurrent(hp.n_rec_layers, hp.ssm_conv_kernel - 1, hp.hidden_dim, 0)) {
            return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
        }
    }

    const uint32_t max_chunk = (pol.tier == PRT_MEM_TIER_4GB_STRICT) ? 128u : 256u;
    prefill_chunk_limit_ = std::min<uint32_t>(pol.default_context_tokens, max_chunk);
    const size_t arena_cap = engine_.recommended_session_arena_bytes(prefill_chunk_limit_);
    if (kv_cache_.allocated_bytes() + arena_cap > pol.max_dirty_ram_bytes) {
        return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
    }
    if (!arena_.init(arena_cap)) {
        return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
    }
    return PRT_OK;
}

void SessionImpl::reset(bool keep_pinned_prefix) noexcept {
    kv_cache_.clear(keep_pinned_prefix);
    if (!keep_pinned_prefix) {
        engine_.backend().invalidate_llm_graph(&kv_cache_);
    }
    arena_.reset();
}

prt_status_t SessionImpl::pin_system_prefix(const char* system_prompt_utf8) {
    if (!system_prompt_utf8) return PRT_ERR_INVALID_ARGUMENT;
    kv_cache_.clear(false);
    arena_.reset();

    auto toks = engine_.tokenizer().encode(system_prompt_utf8, true);
    if (toks.empty()) return PRT_OK;
    if (toks.size() >= kv_cache_.max_seq_len()) return PRT_ERR_MEMORY_BUDGET_EXCEEDED;

    StaticArena::Scope scope(arena_);
    float* embeds = arena_.alloc_array<float>(toks.size() * engine_.hparams().hidden_dim);
    if (!embeds) return PRT_ERR_MEMORY_BUDGET_EXCEEDED;

    engine_.embed_tokens(toks.data(), static_cast<uint32_t>(toks.size()), embeds);
    prt_status_t st = engine_.forward_llm_embeddings(
        embeds, static_cast<uint32_t>(toks.size()), 0, kv_cache_, arena_, nullptr
    );
    if (st == PRT_OK) {
        kv_cache_.pin_current_as_prefix();
    }
    return st;
}

prt_status_t SessionImpl::generate_with_preencoded_vision(
    const char* prompt_utf8,
    const float* optional_visual_embeds,
    uint32_t num_visual_tokens,
    const prt_generation_options_t& opts,
    bool is_tool_catalog_schema,
    prt_token_callback_fn callback,
    void* user_data,
    std::string& out_text,
    prt_perf_metrics_t& metrics,
    const VisualCanvasInfo* optional_canvas
) {
    out_text.clear();
    kv_cache_.clear(true); // rewind to pinned prefix if present!

    const auto& hp = engine_.hparams();
    const auto& tok = engine_.tokenizer();
    const bool add_bos = tok.should_add_bos() && (kv_cache_.current_len() == 0);
    const std::string prompt_str = prompt_utf8 ? std::string(prompt_utf8) : std::string();
    const VisionProjectorType vproj = (optional_canvas && num_visual_tokens > 0 && optional_visual_embeds != nullptr)
        ? optional_canvas->projector
        : VisionProjectorType::None;
    const bool is_mcpm47_vlm  = (vproj == VisionProjectorType::MiniCPMV47) ||
                                (optional_canvas && optional_canvas->is_minicpmv47_canvas && num_visual_tokens > 0 && optional_visual_embeds != nullptr);
    const bool is_qwen3vl_vlm = (vproj == VisionProjectorType::Qwen3VL);
    const bool is_lfm2_vlm    = (vproj == VisionProjectorType::LFM2);
    const bool is_idefics3_vlm= (vproj == VisionProjectorType::Idefics3);

    auto split_media_placeholder = [](const std::string& s, std::string& pre, std::string& suf) -> bool {
        for (const char* marker : {"<|image_pad|>", "<__media__>", "<image>"}) {
            const size_t pos = s.find(marker);
            if (pos != std::string::npos) {
                pre = s.substr(0, pos);
                suf = s.substr(pos + std::strlen(marker));
                return true;
            }
        }
        return false;
    };

    std::vector<uint32_t> prefix_toks;
    std::vector<uint32_t> suffix_toks;
    if (is_mcpm47_vlm) {
        std::string pre_s, suf_s;
        if (split_media_placeholder(prompt_str, pre_s, suf_s)) {
            if (pre_s.size() < 7 || pre_s.compare(pre_s.size() - 7, 7, "<image>") != 0) {
                pre_s += "<image_id>0</image_id><image>";
            }
        } else {
            const std::string user_hdr = "<|im_start|>user\n";
            const size_t u_pos = prompt_str.find(user_hdr);
            if (u_pos != std::string::npos) {
                const size_t after = u_pos + user_hdr.size();
                pre_s = prompt_str.substr(0, after) + "<image_id>0</image_id><image>";
                suf_s = "\n" + prompt_str.substr(after);
            } else {
                pre_s = "<|im_start|>user\n<image_id>0</image_id><image>";
                suf_s = "\n" + prompt_str + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
            }
        }
        prefix_toks = tok.encode(pre_s, add_bos);
        suffix_toks = tok.encode(suf_s, false);
    } else if (is_qwen3vl_vlm) {
        std::string pre_s, suf_s;
        if (split_media_placeholder(prompt_str, pre_s, suf_s)) {
            if (pre_s.find("<|vision_start|>") == std::string::npos) pre_s += "<|vision_start|>";
            if (suf_s.find("<|vision_end|>") == std::string::npos)   suf_s = "<|vision_end|>" + suf_s;
        } else {
            const std::string user_hdr = "<|im_start|>user\n";
            const size_t u_pos = prompt_str.find(user_hdr);
            if (u_pos != std::string::npos) {
                const size_t after = u_pos + user_hdr.size();
                pre_s = prompt_str.substr(0, after) + "<|vision_start|>";
                suf_s = "<|vision_end|>" + prompt_str.substr(after);
            } else {
                pre_s = "<|im_start|>user\n<|vision_start|>";
                suf_s = "<|vision_end|>" + prompt_str + "<|im_end|>\n<|im_start|>assistant\n";
            }
        }
        prefix_toks = tok.encode(pre_s, add_bos);
        suffix_toks = tok.encode(suf_s, false);
    } else if (is_lfm2_vlm) {
        std::string pre_s, suf_s;
        if (split_media_placeholder(prompt_str, pre_s, suf_s)) {
            if (pre_s.find("<|image_start|>") == std::string::npos) pre_s += "<|image_start|>";
            if (suf_s.find("<|image_end|>") == std::string::npos)   suf_s = "<|image_end|>" + suf_s;
        } else {
            const std::string user_hdr = "<|im_start|>user\n";
            const size_t u_pos = prompt_str.find(user_hdr);
            if (u_pos != std::string::npos) {
                const size_t after = u_pos + user_hdr.size();
                pre_s = prompt_str.substr(0, after) + "<|image_start|>";
                suf_s = "<|image_end|>" + prompt_str.substr(after);
            } else {
                pre_s = "<|im_start|>user\n<|image_start|>";
                suf_s = "<|image_end|>" + prompt_str + "<|im_end|>\n<|im_start|>assistant\n";
            }
        }
        prefix_toks = tok.encode(pre_s, add_bos);
        suffix_toks = tok.encode(suf_s, false);
    } else if (is_idefics3_vlm) {
        std::string pre_s, suf_s;
        if (split_media_placeholder(prompt_str, pre_s, suf_s)) {
            if (pre_s.find("<global-img>") == std::string::npos) pre_s += "<fake_token_around_image><global-img>";
            if (suf_s.find("<fake_token_around_image>") == std::string::npos) suf_s = "<fake_token_around_image>" + suf_s;
        } else if (prompt_str.find("User:") != std::string::npos) {
            const size_t u_pos = prompt_str.find("User:");
            const size_t after = u_pos + 5;
            pre_s = prompt_str.substr(0, after) + "<fake_token_around_image><global-img>";
            suf_s = "<fake_token_around_image>" + prompt_str.substr(after);
        } else {
            pre_s = "User:<fake_token_around_image><global-img>";
            suf_s = "<fake_token_around_image>" + prompt_str + "<end_of_utterance>\nAssistant:";
        }
        // SmolVLM2 BOS token (id=1) is `<|im_start|>`: avoid doubling if caller already prefixed `<|im_start|>`.
        const bool smol_bos = add_bos && (pre_s.compare(0, 12, "<|im_start|>") != 0);
        prefix_toks = tok.encode(pre_s, smol_bos);
        suffix_toks = tok.encode(suf_s, false);
    } else {
        suffix_toks = tok.encode(prompt_str, add_bos);
        if (suffix_toks.empty() && num_visual_tokens == 0) {
            suffix_toks.push_back(tok.bos_id());
        }
    }

    const uint32_t total_prompt_toks = static_cast<uint32_t>(prefix_toks.size() + suffix_toks.size());
    const uint32_t total_prefill = num_visual_tokens + total_prompt_toks;
    metrics.prompt_tokens = total_prompt_toks;
    metrics.visual_tokens = num_visual_tokens;

    if (kv_cache_.current_len() + total_prefill >= kv_cache_.max_seq_len()) {
        return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
    }

    const bool constrained = (opts.json_schema != nullptr && opts.json_schema[0] != '\0');
    if (constrained) {
        bool ok = is_tool_catalog_schema
            ? json_fsm_.compile_tool_catalog(opts.json_schema, tok)
            : json_fsm_.compile_json_schema(opts.json_schema, tok);
        if (!ok) return PRT_ERR_SCHEMA_INVALID;
    }

    StaticArena::Scope gen_scope(arena_);
    float* logits = arena_.alloc_array<float>(hp.vocab_size);
    if (!logits) return PRT_ERR_MEMORY_BUDGET_EXCEEDED;

    // 1. Prefill visual embeddings + text prompt embeddings (with chunked prefill & exact 4D IMRoPE)
    auto t_pre0 = Clock::now();
    {
        // If constrained & jump-ahead has an initial deterministic prefix (e.g. `{"merchant":"`),
        // fuse the initial jump-ahead tokens RIGHT into the prefill batch for 0 extra forward steps!
        std::vector<uint32_t> init_fast;
        if (constrained) {
            init_fast = json_fsm_.pop_jump_ahead_tokens(opts.enable_jump_ahead_fsm);
            if (kv_cache_.current_len() + total_prefill + init_fast.size() >= kv_cache_.max_seq_len()) {
                init_fast.clear();
            }
        }

        const uint32_t full_len = total_prefill + static_cast<uint32_t>(init_fast.size());
        std::vector<float> full_embeds(static_cast<size_t>(full_len) * hp.hidden_dim);
        std::vector<int32_t> full_pos_4d;
        uint32_t final_rope_pos = kv_cache_.current_rope_pos();
        const uint32_t vis_start_in_full = static_cast<uint32_t>(prefix_toks.size());

        if (is_mcpm47_vlm || is_qwen3vl_vlm) {
            full_pos_4d.reserve(static_cast<size_t>(full_len) * 4);
            size_t cur = 0;
            // (a) Prefix text tokens
            if (!prefix_toks.empty()) {
                engine_.embed_tokens(prefix_toks.data(), static_cast<uint32_t>(prefix_toks.size()),
                                     full_embeds.data() + cur * hp.hidden_dim);
                for (size_t i = 0; i < prefix_toks.size(); ++i) {
                    const int32_t p = static_cast<int32_t>(final_rope_pos++);
                    full_pos_4d.push_back(p); full_pos_4d.push_back(p);
                    full_pos_4d.push_back(p); full_pos_4d.push_back(0);
                }
                cur += prefix_toks.size();
            }
            // (b) Visual tokens with model-native 3D/4D IMRoPE coordinates
            std::memcpy(full_embeds.data() + cur * hp.hidden_dim,
                        optional_visual_embeds,
                        static_cast<size_t>(num_visual_tokens) * hp.hidden_dim * sizeof(float));
            if (is_mcpm47_vlm) {
                const uint32_t canvas_n_pos = build_minicpmv47_canvas_positions(
                    *optional_canvas, final_rope_pos, hp.rope_section_order_zyxt, full_pos_4d
                );
                final_rope_pos += canvas_n_pos;
            } else {
                // Qwen3-VL 3D TYXZ IMRoPE: (pos_0, pos_0 + r, pos_0 + c, 0), advance by max(tok_w, tok_h)
                const uint32_t tw = optional_canvas->ref_nx;
                const uint32_t th = optional_canvas->ref_ny;
                const int32_t p0 = static_cast<int32_t>(final_rope_pos);
                for (uint32_t r = 0; r < th; ++r) {
                    for (uint32_t c = 0; c < tw; ++c) {
                        full_pos_4d.push_back(p0);
                        full_pos_4d.push_back(p0 + static_cast<int32_t>(r));
                        full_pos_4d.push_back(p0 + static_cast<int32_t>(c));
                        full_pos_4d.push_back(0);
                    }
                }
                final_rope_pos += std::max(tw, th);
            }
            cur += num_visual_tokens;
            // (c) Suffix text tokens + fused initial JSON jump-ahead tokens
            if (!suffix_toks.empty()) {
                engine_.embed_tokens(suffix_toks.data(), static_cast<uint32_t>(suffix_toks.size()),
                                     full_embeds.data() + cur * hp.hidden_dim);
                for (size_t i = 0; i < suffix_toks.size(); ++i) {
                    const int32_t p = static_cast<int32_t>(final_rope_pos++);
                    full_pos_4d.push_back(p); full_pos_4d.push_back(p);
                    full_pos_4d.push_back(p); full_pos_4d.push_back(0);
                }
                cur += suffix_toks.size();
            }
            if (!init_fast.empty()) {
                engine_.embed_tokens(init_fast.data(), static_cast<uint32_t>(init_fast.size()),
                                     full_embeds.data() + cur * hp.hidden_dim);
                for (size_t i = 0; i < init_fast.size(); ++i) {
                    const int32_t p = static_cast<int32_t>(final_rope_pos++);
                    full_pos_4d.push_back(p); full_pos_4d.push_back(p);
                    full_pos_4d.push_back(p); full_pos_4d.push_back(0);
                }
                cur += init_fast.size();
            }
        } else {
            size_t cur = 0;
            if (!prefix_toks.empty()) {
                engine_.embed_tokens(prefix_toks.data(), static_cast<uint32_t>(prefix_toks.size()),
                                     full_embeds.data() + cur * hp.hidden_dim);
                cur += prefix_toks.size();
            }
            if (num_visual_tokens > 0 && optional_visual_embeds) {
                std::memcpy(full_embeds.data() + cur * hp.hidden_dim, optional_visual_embeds,
                            static_cast<size_t>(num_visual_tokens) * hp.hidden_dim * sizeof(float));
                cur += num_visual_tokens;
            }
            if (!suffix_toks.empty()) {
                engine_.embed_tokens(suffix_toks.data(), static_cast<uint32_t>(suffix_toks.size()),
                                     full_embeds.data() + cur * hp.hidden_dim);
                cur += suffix_toks.size();
            }
            if (!init_fast.empty()) {
                engine_.embed_tokens(init_fast.data(), static_cast<uint32_t>(init_fast.size()),
                                     full_embeds.data() + cur * hp.hidden_dim);
                cur += init_fast.size();
            }
            final_rope_pos += full_len;
        }

        // Chunked prefill keeps StaticArena compact (<48 MB) even for multi-slice HD images!
        const bool has_ds = (is_qwen3vl_vlm && optional_canvas && optional_canvas->n_deepstack_layers > 0 &&
                             !optional_canvas->deepstack_embeds.empty());
        const uint32_t* pre_sparse_ids = nullptr;
        uint32_t pre_sparse_cnt = 0;
        if (constrained) json_fsm_.sparse_candidate_tokens(pre_sparse_ids, pre_sparse_cnt);
        const uint32_t chunk_lim = std::max(1u, prefill_chunk_limit_);
        for (uint32_t off = 0; off < full_len; off += chunk_lim) {
            const uint32_t cnt = std::min(chunk_lim, full_len - off);
            const bool is_last = (off + cnt == full_len);
            const int32_t* pos_ptr = full_pos_4d.empty() ? nullptr : (full_pos_4d.data() + static_cast<size_t>(off) * 4);
            DeepStackBatchView ds_view {};
            const DeepStackBatchView* ds_ptr = nullptr;
            if (has_ds) {
                const uint32_t ov_lo = std::max(off, vis_start_in_full);
                const uint32_t ov_hi = std::min(off + cnt, vis_start_in_full + num_visual_tokens);
                if (ov_lo < ov_hi) {
                    const uint32_t vis_idx = ov_lo - vis_start_in_full;
                    ds_view.data = optional_canvas->deepstack_embeds.data() +
                                   static_cast<size_t>(vis_idx) * optional_canvas->n_deepstack_layers * hp.hidden_dim;
                    ds_view.batch_offset = ov_lo - off;
                    ds_view.count = ov_hi - ov_lo;
                    ds_view.n_layers = optional_canvas->n_deepstack_layers;
                    ds_ptr = &ds_view;
                }
            }
            prt_status_t st = engine_.forward_llm_embeddings(
                full_embeds.data() + static_cast<size_t>(off) * hp.hidden_dim,
                cnt,
                kv_cache_.current_len(),
                kv_cache_,
                arena_,
                is_last ? logits : nullptr,
                pos_ptr,
                is_last ? pre_sparse_ids : nullptr,
                is_last ? pre_sparse_cnt : 0u,
                ds_ptr
            );
            if (st != PRT_OK) return st;
        }
        kv_cache_.set_rope_pos(final_rope_pos);

        for (uint32_t fid : init_fast) {
            const std::string& piece = tok.decode_token(fid);
            out_text += piece;
            ++metrics.generated_tokens_total;
            if (opts.enable_jump_ahead_fsm) ++metrics.jump_ahead_tokens_fast;
            if (callback && !callback(piece.c_str(), fid, true, user_data)) return PRT_ERR_CANCELLED;
        }
    }
    auto t_pre1 = Clock::now();
    metrics.prefill_ms = elapsed_ms(t_pre0, t_pre1);

    // 2. Autoregressive Decode + Jump-Ahead Micro-Prefill Loop
    const uint32_t max_new = opts.max_new_tokens > 0 ? opts.max_new_tokens : 256u;
    auto t_dec0 = Clock::now();

    while (metrics.generated_tokens_total < max_new && kv_cache_.current_len() < kv_cache_.max_seq_len()) {
        if (constrained && json_fsm_.is_finished()) break;

        uint32_t next_id = 0;
        if (constrained) {
            // First drain any pending deterministic jump-ahead tokens
            auto fast_toks = json_fsm_.pop_jump_ahead_tokens(opts.enable_jump_ahead_fsm);
            if (!fast_toks.empty()) {
                const uint32_t k = std::min<uint32_t>(
                    static_cast<uint32_t>(fast_toks.size()),
                    kv_cache_.max_seq_len() - kv_cache_.current_len()
                );
                StaticArena::Scope step_scope(arena_);
                DecodeNoMallocGuard nomalloc;
                float* fast_embeds = arena_.alloc_array<float>(static_cast<size_t>(k) * hp.hidden_dim);
                if (!fast_embeds) return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
                engine_.embed_tokens(fast_toks.data(), k, fast_embeds);

                const uint32_t* sparse_ids = nullptr;
                uint32_t sparse_cnt = 0;
                if (constrained) json_fsm_.sparse_candidate_tokens(sparse_ids, sparse_cnt);
                prt_status_t st = engine_.forward_llm_embeddings(
                    fast_embeds, k, kv_cache_.current_len(), kv_cache_, arena_, logits,
                    nullptr, sparse_ids, sparse_cnt
                );
                if (st != PRT_OK) return st;
                ++metrics.model_forward_steps;

                for (uint32_t i = 0; i < k; ++i) {
                    const std::string& piece = tok.decode_token(fast_toks[i]);
                    out_text += piece;
                    ++metrics.generated_tokens_total;
                    if (opts.enable_jump_ahead_fsm) ++metrics.jump_ahead_tokens_fast;
                    if (callback && !callback(piece.c_str(), fast_toks[i], opts.enable_jump_ahead_fsm, user_data)) {
                        return PRT_ERR_CANCELLED;
                    }
                }
                continue;
            }

            if (json_fsm_.is_finished()) break;

            if (!json_fsm_.select_next_value_token(
                    logits, hp.vocab_size, opts.temperature,
                    metrics.generated_tokens_total + static_cast<uint32_t>(opts.seed), next_id)) {
                break;
            }
        } else {
            // Unconstrained greedy / temperature sampling
            if (opts.temperature <= 1e-5f) {
                next_id = static_cast<uint32_t>(
                    std::max_element(logits, logits + hp.vocab_size) - logits
                );
            } else {
                float max_l = *std::max_element(logits, logits + hp.vocab_size);
                StaticArena::Scope s_scope(arena_);
                float* probs = arena_.alloc_array<float>(hp.vocab_size);
                float sum = 0.0f;
                for (uint32_t v = 0; v < hp.vocab_size; ++v) {
                    probs[v] = std::exp((logits[v] - max_l) / opts.temperature);
                    sum += probs[v];
                }
                uint32_t x = (metrics.generated_tokens_total + static_cast<uint32_t>(opts.seed) + 1u) * 2654435761u;
                x ^= x << 13; x ^= x >> 17; x ^= x << 5;
                const float r = (static_cast<float>(x & 0xFFFFFFu) / static_cast<float>(0x1000000u)) * sum;
                float acc = 0.0f;
                for (uint32_t v = 0; v < hp.vocab_size; ++v) {
                    acc += probs[v];
                    if (r <= acc) { next_id = v; break; }
                }
            }
            if (tok.is_eos(next_id)) break;
        }

        const std::string& piece = tok.decode_token(next_id);
        out_text += piece;
        ++metrics.generated_tokens_total;
        if (callback && !callback(piece.c_str(), next_id, false, user_data)) {
            return PRT_ERR_CANCELLED;
        }

        if (constrained && json_fsm_.is_finished()) break;

        // If selecting `next_id` triggered a deterministic jump-ahead span (e.g. closing `"` -> `,"total":`),
        // fuse `next_id` + all jump-ahead tokens into ONE single batched micro-prefill pass!
        std::vector<uint32_t> step_batch;
        step_batch.push_back(next_id);
        if (constrained) {
            auto follow_fast = json_fsm_.pop_jump_ahead_tokens(opts.enable_jump_ahead_fsm);
            for (uint32_t fid : follow_fast) {
                if (metrics.generated_tokens_total >= max_new) break;
                step_batch.push_back(fid);
                const std::string& fpiece = tok.decode_token(fid);
                out_text += fpiece;
                ++metrics.generated_tokens_total;
                if (opts.enable_jump_ahead_fsm) ++metrics.jump_ahead_tokens_fast;
                if (callback && !callback(fpiece.c_str(), fid, opts.enable_jump_ahead_fsm, user_data)) {
                    return PRT_ERR_CANCELLED;
                }
            }
        }

        if (constrained && json_fsm_.is_finished()) break;
        if (kv_cache_.current_len() + step_batch.size() > kv_cache_.max_seq_len()) break;

        {
            StaticArena::Scope step_scope(arena_);
            DecodeNoMallocGuard nomalloc;
            const uint32_t bm = static_cast<uint32_t>(step_batch.size());
            float* step_embeds = arena_.alloc_array<float>(static_cast<size_t>(bm) * hp.hidden_dim);
            if (!step_embeds) return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
            engine_.embed_tokens(step_batch.data(), bm, step_embeds);

            const uint32_t* sparse_ids = nullptr;
            uint32_t sparse_cnt = 0;
            if (constrained) json_fsm_.sparse_candidate_tokens(sparse_ids, sparse_cnt);
            prt_status_t st = engine_.forward_llm_embeddings(
                step_embeds, bm, kv_cache_.current_len(), kv_cache_, arena_, logits,
                nullptr, sparse_ids, sparse_cnt
            );
            if (st != PRT_OK) return st;
            ++metrics.model_forward_steps;
        }
    }

    auto t_dec1 = Clock::now();
    metrics.decode_ms = std::max(0.001, elapsed_ms(t_dec0, t_dec1));
    const double dec_s = metrics.decode_ms / 1000.0;
    metrics.effective_tokens_per_sec = static_cast<double>(metrics.generated_tokens_total) / dec_s;
    metrics.single_step_tokens_per_sec = static_cast<double>(metrics.model_forward_steps) / dec_s;
    const double weight_gb = static_cast<double>(engine_.weight_bytes()) / (1024.0 * 1024.0 * 1024.0);
    metrics.effective_bandwidth_gbps = static_cast<double>(std::max(1u, metrics.model_forward_steps)) * weight_gb / dec_s;

    return PRT_OK;
}

prt_status_t SessionImpl::generate(
    const char* prompt_utf8,
    const prt_image_view_t* optional_image,
    const prt_generation_options_t& opts,
    bool is_tool_catalog_schema,
    prt_token_callback_fn callback,
    void* user_data,
    std::string& out_text,
    prt_perf_metrics_t& out_metrics
) {
    std::memset(&out_metrics, 0, sizeof(out_metrics));
    std::vector<float> vis_embeds;
    VisualCanvasInfo canvas;
    uint32_t n_vis_toks = 0;

    if (optional_image) {
        prt_status_t vst = engine_.encode_image(
            *optional_image,
            arena_,
            vis_embeds,
            n_vis_toks,
            out_metrics.visual_patches_total,
            out_metrics.visual_patches_cached,
            out_metrics.vision_preprocess_ms,
            out_metrics.vision_encode_ms,
            &canvas
        );
        if (vst != PRT_OK) return vst;
    }

    return generate_with_preencoded_vision(
        prompt_utf8,
        n_vis_toks > 0 ? vis_embeds.data() : nullptr,
        n_vis_toks,
        opts,
        is_tool_catalog_schema,
        callback,
        user_data,
        out_text,
        out_metrics,
        (canvas.projector != VisionProjectorType::None || canvas.is_minicpmv47_canvas) ? &canvas : nullptr
    );
}

} // namespace pocketrt

// ── C ABI Implementation (`pocket_rt.h`) ────────────────────────────────────

struct prt_engine_s {
    pocketrt::EngineImpl impl;
};

struct prt_session_s {
    std::unique_ptr<pocketrt::SessionImpl> impl;
};

extern "C" {

const char* prt_version_string(void) {
    return "0.1.0";
}

const char* prt_status_message(prt_status_t status) {
    switch (status) {
        case PRT_OK: return "OK";
        case PRT_ERR_INVALID_ARGUMENT: return "Invalid argument";
        case PRT_ERR_IO_MMAP_FAILED: return "Failed to open or mmap GGUF model file";
        case PRT_ERR_CORRUPT_GGUF: return "Corrupt or incomplete GGUF file";
        case PRT_ERR_UNSUPPORTED_ARCH: return "Unsupported model architecture in slim build";
        case PRT_ERR_UNSUPPORTED_QUANT: return "Unsupported tensor quantization format";
        case PRT_ERR_MEMORY_BUDGET_EXCEEDED: return "Operation exceeds configured dirty RAM budget";
        case PRT_ERR_BACKEND_UNAVAILABLE: return "Requested hardware backend is unavailable";
        case PRT_ERR_SCHEMA_INVALID: return "Invalid JSON Schema or tool catalog JSON";
        case PRT_ERR_CANCELLED: return "Generation cancelled by caller callback";
        default: return "Internal runtime error";
    }
}

prt_status_t prt_probe_capabilities(prt_capabilities_t* out_caps) {
    if (!out_caps) return PRT_ERR_INVALID_ARGUMENT;
    std::memset(out_caps, 0, sizeof(*out_caps));

    out_caps->total_physical_ram_bytes = pocketrt::query_total_physical_ram_bytes();
    out_caps->recommended_tier = pocketrt::recommend_memory_tier(out_caps->total_physical_ram_bytes);
    out_caps->cpu_logical_cores = pocketrt::query_logical_cpu_cores();

#if defined(__aarch64__) || defined(_M_ARM64)
    out_caps->has_arm_neon = true;
    out_caps->has_arm_dotprod = pocketrt::has_runtime_arm_dotprod();
    out_caps->has_arm_i8mm = pocketrt::has_runtime_arm_i8mm();
#endif

#if defined(__APPLE__)
    out_caps->has_apple_metal = true;
    out_caps->has_apple_coreml_ane = true;
    size_t len = sizeof(out_caps->device_name) - 1;
    if (::sysctlbyname("machdep.cpu.brand_string", out_caps->device_name, &len, nullptr, 0) != 0 ||
        out_caps->device_name[0] == '\0') {
        len = sizeof(out_caps->device_name) - 1;
        ::sysctlbyname("hw.machine", out_caps->device_name, &len, nullptr, 0);
    }
#else
    auto vk = pocketrt::create_vulkan_backend(nullptr);
    out_caps->has_vulkan_compute = (vk != nullptr);
    auto qnn = pocketrt::create_qnn_htp_plugin_accelerator(nullptr);
    out_caps->has_qualcomm_qnn_plugin = (qnn && qnn->is_available());
#  if defined(__ANDROID__)
    char model[PROP_VALUE_MAX] = {0}, soc[PROP_VALUE_MAX] = {0};
    __system_property_get("ro.product.model", model);
    __system_property_get("ro.soc.model", soc);
    if (soc[0] == '\0') __system_property_get("ro.hardware", soc);
    if (model[0] != '\0' && soc[0] != '\0' && vk) {
        std::snprintf(out_caps->device_name, sizeof(out_caps->device_name), "%s (%s) / %s", model, soc, vk->name());
    } else if (model[0] != '\0' && soc[0] != '\0') {
        std::snprintf(out_caps->device_name, sizeof(out_caps->device_name), "%s (%s)", model, soc);
    } else if (vk) {
        std::snprintf(out_caps->device_name, sizeof(out_caps->device_name), "%s", vk->name());
    } else if (model[0] != '\0') {
        std::snprintf(out_caps->device_name, sizeof(out_caps->device_name), "%s", model);
    } else {
        std::snprintf(out_caps->device_name, sizeof(out_caps->device_name), "Android Arm64 Device");
    }
#  else
    if (vk) {
        std::snprintf(out_caps->device_name, sizeof(out_caps->device_name), "%s", vk->name());
    } else {
        std::snprintf(out_caps->device_name, sizeof(out_caps->device_name), "Linux Arm64 Host");
    }
#  endif
#endif
    return PRT_OK;
}

prt_engine_config_t prt_default_engine_config(void) {
    prt_engine_config_t cfg {};
    cfg.backend = PRT_BACKEND_AUTO;
    cfg.vision_accel = PRT_VISION_ACCEL_AUTO;
    cfg.memory_tier = PRT_MEM_TIER_AUTO;
    cfg.max_context_tokens = 0;
    cfg.max_image_slices = 0;
    cfg.num_threads = 0;
    cfg.max_dirty_ram_bytes = 0;
    cfg.coreml_vit_bundle_path = nullptr;
    cfg.qnn_plugin_lib_path = nullptr;
    cfg.enable_template_patch_cache = true;
    cfg.enable_prefix_kv_pinning = true;
    cfg.mmproj_gguf_path = nullptr;
    return cfg;
}

prt_generation_options_t prt_default_generation_options(void) {
    prt_generation_options_t opts {};
    opts.max_new_tokens = 256;
    opts.temperature = 0.0f;
    opts.seed = 42;
    opts.json_schema = nullptr;
    opts.enable_jump_ahead_fsm = true;
    return opts;
}

prt_status_t prt_engine_create(
    const char* gguf_model_path,
    const prt_engine_config_t* config,
    prt_engine_t** out_engine
) {
    if (!gguf_model_path || !out_engine) return PRT_ERR_INVALID_ARGUMENT;
    *out_engine = nullptr;

    prt_engine_config_t cfg = config ? *config : prt_default_engine_config();
    auto holder = std::make_unique<prt_engine_s>();
    prt_status_t st = holder->impl.init(gguf_model_path, cfg);
    if (st != PRT_OK) return st;

    *out_engine = holder.release();
    return PRT_OK;
}

void prt_engine_destroy(prt_engine_t* engine) {
    delete engine;
}

prt_model_family_t prt_engine_model_family(const prt_engine_t* engine) {
    return engine ? engine->impl.hparams().family : PRT_FAMILY_UNKNOWN;
}

prt_backend_type_t prt_engine_active_backend(const prt_engine_t* engine) {
    return engine ? engine->impl.backend().type() : PRT_BACKEND_CPU_REF;
}

uint64_t prt_engine_weight_bytes(const prt_engine_t* engine) {
    return engine ? engine->impl.weight_bytes() : 0;
}

prt_status_t prt_engine_get_memory_stats(
    const prt_engine_t* engine,
    prt_memory_stats_t* out_stats
) {
    if (!engine || !out_stats) return PRT_ERR_INVALID_ARGUMENT;
    std::memset(out_stats, 0, sizeof(*out_stats));
    out_stats->mmap_clean_weight_bytes = engine->impl.total_mmap_weight_bytes();
    out_stats->os_phys_footprint_bytes = pocketrt::query_os_phys_footprint_bytes();
    out_stats->budget_limit_bytes = engine->impl.memory_policy().max_dirty_ram_bytes;
    out_stats->decode_heap_alloc_count = pocketrt::DecodeAllocationTracker::violation_count();
    return PRT_OK;
}

void prt_engine_notify_app_foreground(prt_engine_t* engine, bool is_foreground) {
    if (engine) engine->impl.notify_app_foreground(is_foreground);
}

prt_status_t prt_session_create(prt_engine_t* engine, prt_session_t** out_session) {
    if (!engine || !out_session) return PRT_ERR_INVALID_ARGUMENT;
    *out_session = nullptr;

    auto s = std::make_unique<prt_session_s>();
    s->impl = std::make_unique<pocketrt::SessionImpl>(engine->impl);
    prt_status_t st = s->impl->init();
    if (st != PRT_OK) return st;

    *out_session = s.release();
    return PRT_OK;
}

void prt_session_reset(prt_session_t* session, bool keep_pinned_prefix) {
    if (session && session->impl) session->impl->reset(keep_pinned_prefix);
}

void prt_session_destroy(prt_session_t* session) {
    delete session;
}

prt_status_t prt_session_pin_system_prefix(
    prt_session_t* session,
    const char* system_prompt_utf8
) {
    if (!session || !session->impl) return PRT_ERR_INVALID_ARGUMENT;
    return session->impl->pin_system_prefix(system_prompt_utf8);
}

static prt_status_t copy_output_string(
    const std::string& src,
    char* dst,
    size_t cap,
    size_t* out_len
) {
    if (out_len) *out_len = src.size();
    if (dst && cap > 0) {
        const size_t n = std::min(src.size(), cap - 1);
        std::memcpy(dst, src.data(), n);
        dst[n] = '\0';
    }
    return PRT_OK;
}

prt_status_t prt_session_generate(
    prt_session_t* session,
    const char* prompt_utf8,
    const prt_image_view_t* optional_image,
    const prt_generation_options_t* options,
    prt_token_callback_fn callback,
    void* callback_user_data,
    char* out_text_buf,
    size_t out_text_buf_cap,
    size_t* out_text_len,
    prt_perf_metrics_t* out_metrics
) {
    if (!session || !session->impl) return PRT_ERR_INVALID_ARGUMENT;
    prt_generation_options_t opts = options ? *options : prt_default_generation_options();
    prt_perf_metrics_t m {};
    std::string result;
    prt_status_t st = session->impl->generate(
        prompt_utf8, optional_image, opts, false, callback, callback_user_data, result, m
    );
    if (out_metrics) *out_metrics = m;
    if (st != PRT_OK) return st;
    return copy_output_string(result, out_text_buf, out_text_buf_cap, out_text_len);
}

prt_status_t prt_extract_json(
    prt_session_t* session,
    const prt_image_view_t* image,
    const char* instruction_utf8,
    const char* json_schema_utf8,
    char* out_json_buf,
    size_t out_json_buf_cap,
    size_t* out_json_len,
    prt_perf_metrics_t* out_metrics
) {
    if (!session || !session->impl || !json_schema_utf8) return PRT_ERR_INVALID_ARGUMENT;
    prt_generation_options_t opts = prt_default_generation_options();
    opts.json_schema = json_schema_utf8;
    opts.enable_jump_ahead_fsm = true;
    opts.temperature = 0.0f;

    prt_perf_metrics_t m {};
    std::string result;
    prt_status_t st = session->impl->generate(
        instruction_utf8 ? instruction_utf8 : "Extract structured JSON.",
        image, opts, false, nullptr, nullptr, result, m
    );
    if (out_metrics) *out_metrics = m;
    if (st != PRT_OK) return st;
    return copy_output_string(result, out_json_buf, out_json_buf_cap, out_json_len);
}

prt_status_t prt_route_tool_call(
    prt_session_t* session,
    const char* user_query_utf8,
    const prt_image_view_t* optional_image,
    const char* tools_json_utf8,
    char* out_tool_call_json_buf,
    size_t out_tool_call_json_cap,
    size_t* out_tool_call_len,
    prt_perf_metrics_t* out_metrics
) {
    if (!session || !session->impl || !user_query_utf8 || !tools_json_utf8) {
        return PRT_ERR_INVALID_ARGUMENT;
    }
    prt_generation_options_t opts = prt_default_generation_options();
    opts.json_schema = tools_json_utf8;
    opts.enable_jump_ahead_fsm = true;
    opts.temperature = 0.0f;

    prt_perf_metrics_t m {};
    std::string result;
    prt_status_t st = session->impl->generate(
        user_query_utf8, optional_image, opts, true, nullptr, nullptr, result, m
    );
    if (out_metrics) *out_metrics = m;
    if (st != PRT_OK) return st;
    return copy_output_string(result, out_tool_call_json_buf, out_tool_call_json_cap, out_tool_call_len);
}

// Asynchronous Dual-Queue NPU/Vision + GPU/LLM Overlapped Batch Pipeline:
// Producer thread encodes image N+1 while Consumer thread runs Jump-Ahead JSON LLM decode on image N.
prt_status_t prt_extract_json_batch_pipelined(
    prt_engine_t* engine,
    const prt_image_view_t* images,
    size_t num_images,
    const char* instruction_utf8,
    const char* json_schema_utf8,
    prt_batch_item_callback_fn item_callback,
    void* user_data,
    prt_perf_metrics_t* out_aggregate_metrics
) {
    if (!engine || (!images && num_images > 0) || !json_schema_utf8) {
        return PRT_ERR_INVALID_ARGUMENT;
    }
    if (out_aggregate_metrics) std::memset(out_aggregate_metrics, 0, sizeof(*out_aggregate_metrics));
    if (num_images == 0) return PRT_OK;

    pocketrt::SessionImpl llm_session(engine->impl);
    prt_status_t sst = llm_session.init();
    if (sst != PRT_OK) return sst;

    if (instruction_utf8 && instruction_utf8[0] != '\0') {
        llm_session.pin_system_prefix(instruction_utf8);
    }

    pocketrt::StaticArena producer_vision_arena;
    if (!producer_vision_arena.init(engine->impl.recommended_session_arena_bytes(64))) {
        return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
    }

    struct EncodedItem {
        size_t index = 0;
        prt_status_t status = PRT_OK;
        std::vector<float> visual_embeds;
        pocketrt::VisualCanvasInfo canvas;
        uint32_t num_visual_tokens = 0;
        uint32_t patches_total = 0;
        uint32_t patches_cached = 0;
        double preprocess_ms = 0.0;
        double encode_ms = 0.0;
    };

    std::mutex q_mu;
    std::condition_variable cv_not_empty;
    std::condition_variable cv_not_full;
    std::queue<EncodedItem> ready_q;
    constexpr size_t kMaxInFlight = 2; // Bounded 2-slot double-buffer keeps RAM strictly within 4GB budget!
    bool producer_done = false;

    auto t_wall0 = pocketrt::Clock::now();

    std::thread vision_producer([&]() {
        for (size_t i = 0; i < num_images; ++i) {
            EncodedItem item;
            item.index = i;
            producer_vision_arena.reset();
            item.status = engine->impl.encode_image(
                images[i],
                producer_vision_arena,
                item.visual_embeds,
                item.num_visual_tokens,
                item.patches_total,
                item.patches_cached,
                item.preprocess_ms,
                item.encode_ms,
                &item.canvas
            );

            std::unique_lock<std::mutex> lk(q_mu);
            cv_not_full.wait(lk, [&]() { return ready_q.size() < kMaxInFlight; });
            ready_q.push(std::move(item));
            lk.unlock();
            cv_not_empty.notify_one();
        }
        std::lock_guard<std::mutex> lk(q_mu);
        producer_done = true;
        cv_not_empty.notify_all();
    });

    prt_generation_options_t opts = prt_default_generation_options();
    opts.json_schema = json_schema_utf8;
    opts.enable_jump_ahead_fsm = true;
    opts.temperature = 0.0f;

    prt_perf_metrics_t agg {};
    prt_status_t first_err = PRT_OK;

    while (true) {
        EncodedItem item;
        {
            std::unique_lock<std::mutex> lk(q_mu);
            cv_not_empty.wait(lk, [&]() { return !ready_q.empty() || producer_done; });
            if (ready_q.empty() && producer_done) break;
            item = std::move(ready_q.front());
            ready_q.pop();
        }
        cv_not_full.notify_one();

        prt_perf_metrics_t im {};
        im.vision_preprocess_ms = item.preprocess_ms;
        im.vision_encode_ms = item.encode_ms;
        im.visual_patches_total = item.patches_total;
        im.visual_patches_cached = item.patches_cached;

        std::string json_out;
        prt_status_t st = item.status;
        if (st == PRT_OK) {
            st = llm_session.generate_with_preencoded_vision(
                "",
                item.num_visual_tokens > 0 ? item.visual_embeds.data() : nullptr,
                item.num_visual_tokens,
                opts,
                false,
                nullptr,
                nullptr,
                json_out,
                im,
                (item.canvas.projector != pocketrt::VisionProjectorType::None || item.canvas.is_minicpmv47_canvas) ? &item.canvas : nullptr
            );
        }
        if (st != PRT_OK && first_err == PRT_OK) first_err = st;

        agg.vision_preprocess_ms += im.vision_preprocess_ms;
        agg.vision_encode_ms += im.vision_encode_ms;
        agg.prefill_ms += im.prefill_ms;
        agg.decode_ms += im.decode_ms;
        agg.visual_tokens += im.visual_tokens;
        agg.visual_patches_total += im.visual_patches_total;
        agg.visual_patches_cached += im.visual_patches_cached;
        agg.generated_tokens_total += im.generated_tokens_total;
        agg.jump_ahead_tokens_fast += im.jump_ahead_tokens_fast;
        agg.model_forward_steps += im.model_forward_steps;

        if (item_callback) {
            item_callback(item.index, st, json_out.c_str(), &im, user_data);
        }
    }

    vision_producer.join();
    auto t_wall1 = pocketrt::Clock::now();
    const double wall_s = std::max(1e-6, pocketrt::elapsed_ms(t_wall0, t_wall1) / 1000.0);
    agg.effective_tokens_per_sec = static_cast<double>(agg.generated_tokens_total) / wall_s;
    agg.single_step_tokens_per_sec = static_cast<double>(agg.model_forward_steps) / wall_s;

    if (out_aggregate_metrics) *out_aggregate_metrics = agg;
    return first_err;
}

} // extern "C"
