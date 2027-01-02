#include "runtime_helpers.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#if defined(__APPLE__)
#include <dispatch/dispatch.h>
#else
#include <thread>
#endif
#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

namespace pocketrt {

namespace {

// ── MiniCPM-V 4.7 Image Slicing (PIL Bicubic + LLaVA-UHD v4) & Canvas IMRoPE ──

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

template <typename ChunkFn>
inline void parallel_for_row_chunks(uint32_t n_rows, bool enable_mt, ChunkFn&& fn) {
    if (!enable_mt || n_rows < 32u) {
        fn(0u, n_rows);
        return;
    }
#if defined(__APPLE__)
    const uint32_t n_chunks = std::min<uint32_t>(8u, (n_rows + 15u) / 16u);
    const uint32_t chunk = (n_rows + n_chunks - 1u) / n_chunks;
    dispatch_apply(n_chunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t ci) {
        const uint32_t y0 = static_cast<uint32_t>(ci) * chunk;
        const uint32_t y1 = std::min(n_rows, y0 + chunk);
        if (y0 < y1) fn(y0, y1);
    });
#else
    const uint32_t hw = std::clamp<uint32_t>(std::thread::hardware_concurrency(), 1u, 6u);
    const uint32_t n_chunks = std::min<uint32_t>(hw, (n_rows + 15u) / 16u);
    if (n_chunks <= 1u) {
        fn(0u, n_rows);
        return;
    }
    const uint32_t chunk = (n_rows + n_chunks - 1u) / n_chunks;
    std::vector<std::thread> workers;
    workers.reserve(n_chunks - 1u);
    for (uint32_t ci = 1u; ci < n_chunks; ++ci) {
        const uint32_t y0 = ci * chunk;
        const uint32_t y1 = std::min(n_rows, y0 + chunk);
        if (y0 < y1) workers.emplace_back([&, y0, y1]() { fn(y0, y1); });
    }
    fn(0u, std::min(n_rows, chunk));
    for (auto& th : workers) th.join();
#endif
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

    const bool mt = (static_cast<uint64_t>(sh) * dst_w >= 32768ULL) ||
                    (static_cast<uint64_t>(dst_h) * dst_w >= 32768ULL);
    const size_t row_ch = static_cast<size_t>(dst_w) * 3ULL;

    // Pass 1: Horizontal -> [sh, dst_w, 3] float (zero-copy row scan on RGB888, multi-row parallel)
    std::vector<float> tmp(static_cast<size_t>(sh) * row_ch);
    parallel_for_row_chunks(sh, mt, [&](uint32_t y_beg, uint32_t y_end) {
        std::vector<uint8_t> row_buf;
        if (src.format != PRT_PIXEL_RGB888) row_buf.resize(static_cast<size_t>(sw) * 3ULL);
        for (uint32_t y = y_beg; y < y_end; ++y) {
            const uint8_t* src_row_ptr = nullptr;
            if (src.format == PRT_PIXEL_RGB888) {
                const uint32_t stride = src.stride_bytes > 0 ? src.stride_bytes : sw * 3u;
                src_row_ptr = src.plane0_data + static_cast<size_t>(y) * stride;
            } else if (src.format == PRT_PIXEL_BGRA8888) {
                const uint32_t stride = src.stride_bytes > 0 ? src.stride_bytes : sw * 4u;
                const uint8_t* p = src.plane0_data + static_cast<size_t>(y) * stride;
                uint8_t* d = row_buf.data();
                for (uint32_t x = 0; x < sw; ++x, p += 4, d += 3) { d[0] = p[2]; d[1] = p[1]; d[2] = p[0]; }
                src_row_ptr = row_buf.data();
            } else if (src.format == PRT_PIXEL_NV12) {
                for (uint32_t x = 0; x < sw; ++x) read_view_rgb8(src, x, y, row_buf.data() + static_cast<size_t>(x) * 3);
                src_row_ptr = row_buf.data();
            } else {
                const uint32_t stride = src.stride_bytes > 0 ? src.stride_bytes : sw * 4u;
                const uint8_t* p = src.plane0_data + static_cast<size_t>(y) * stride;
                uint8_t* d = row_buf.data();
                for (uint32_t x = 0; x < sw; ++x, p += 4, d += 3) { d[0] = p[0]; d[1] = p[1]; d[2] = p[2]; }
                src_row_ptr = row_buf.data();
            }

            float* dst_row = tmp.data() + static_cast<size_t>(y) * row_ch;
            for (uint32_t dx = 0; dx < dst_w; ++dx) {
                const int x0 = h_xmin[dx];
                const int cnt = h_cnt[dx];
                const float* wrow = h_w.data() + static_cast<size_t>(dx) * h_ks;
                const uint8_t* sp = src_row_ptr + static_cast<size_t>(x0) * 3ULL;
                float r = 0.0f, g = 0.0f, b = 0.0f;
                for (int k = 0; k < cnt; ++k, sp += 3) {
                    const float w = wrow[k];
                    r += w * sp[0]; g += w * sp[1]; b += w * sp[2];
                }
                dst_row[dx * 3 + 0] = r;
                dst_row[dx * 3 + 1] = g;
                dst_row[dx * 3 + 2] = b;
            }
        }
    });

    // Pass 2: Vertical -> [dst_h, dst_w, 3] uint8 (Arm64 NEON 16-channel vectorized + multi-row parallel)
    parallel_for_row_chunks(dst_h, mt, [&](uint32_t dy_beg, uint32_t dy_end) {
        for (uint32_t dy = dy_beg; dy < dy_end; ++dy) {
            const int y0 = v_xmin[dy];
            const int cnt = v_cnt[dy];
            const float* wrow = v_w.data() + static_cast<size_t>(dy) * v_ks;
            uint8_t* out_row = out_rgb.data() + static_cast<size_t>(dy) * row_ch;
            size_t ch = 0;
#if defined(__aarch64__) || defined(_M_ARM64)
            const float32x4_t vhalf = vdupq_n_f32(0.5f);
            const float32x4_t vzero = vdupq_n_f32(0.0f);
            const float32x4_t v255  = vdupq_n_f32(255.0f);
            for (; ch + 16ULL <= row_ch; ch += 16ULL) {
                float32x4_t a0 = vzero, a1 = vzero, a2 = vzero, a3 = vzero;
                for (int k = 0; k < cnt; ++k) {
                    const float* sp = tmp.data() + static_cast<size_t>(y0 + k) * row_ch + ch;
                    const float32x4_t vw = vdupq_n_f32(wrow[k]);
                    a0 = vfmaq_f32(a0, vld1q_f32(sp +  0), vw);
                    a1 = vfmaq_f32(a1, vld1q_f32(sp +  4), vw);
                    a2 = vfmaq_f32(a2, vld1q_f32(sp +  8), vw);
                    a3 = vfmaq_f32(a3, vld1q_f32(sp + 12), vw);
                }
                auto to_u16 = [&](float32x4_t lo, float32x4_t hi) -> uint16x8_t {
                    const uint32x4_t u0 = vcvtq_u32_f32(vminq_f32(vmaxq_f32(vaddq_f32(lo, vhalf), vzero), v255));
                    const uint32x4_t u1 = vcvtq_u32_f32(vminq_f32(vmaxq_f32(vaddq_f32(hi, vhalf), vzero), v255));
                    return vcombine_u16(vqmovn_u32(u0), vqmovn_u32(u1));
                };
                vst1q_u8(out_row + ch, vcombine_u8(vqmovn_u16(to_u16(a0, a1)), vqmovn_u16(to_u16(a2, a3))));
            }
#endif
            for (; ch < row_ch; ++ch) {
                float v = 0.0f;
                for (int k = 0; k < cnt; ++k) {
                    v += wrow[k] * tmp[static_cast<size_t>(y0 + k) * row_ch + ch];
                }
                out_row[ch] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::floor(v + 0.5f)), 0, 255));
            }
        }
    });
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
#if defined(__aarch64__) || defined(_M_ARM64)
    const float32x4_t sc0 = vdupq_n_f32(kInv255 * inv_std[0]), bi0 = vdupq_n_f32(-mean[0] * inv_std[0]);
    const float32x4_t sc1 = vdupq_n_f32(kInv255 * inv_std[1]), bi1 = vdupq_n_f32(-mean[1] * inv_std[1]);
    const float32x4_t sc2 = vdupq_n_f32(kInv255 * inv_std[2]), bi2 = vdupq_n_f32(-mean[2] * inv_std[2]);
    auto store_u8x16_norm = [](uint8x16_t u, float32x4_t sc, float32x4_t bi, float* dst) {
        const uint16x8_t lo16 = vmovl_u8(vget_low_u8(u));
        const uint16x8_t hi16 = vmovl_u8(vget_high_u8(u));
        vst1q_f32(dst +  0, vfmaq_f32(bi, vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16))),  sc));
        vst1q_f32(dst +  4, vfmaq_f32(bi, vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo16))), sc));
        vst1q_f32(dst +  8, vfmaq_f32(bi, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16))),  sc));
        vst1q_f32(dst + 12, vfmaq_f32(bi, vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi16))), sc));
    };
#endif
    for (uint32_t y = 0; y < crop_h; ++y) {
        const uint8_t* src_row = rgb_buf + (static_cast<size_t>(crop_y + y) * buf_w + crop_x) * 3;
        const size_t row_off = static_cast<size_t>(y) * crop_w;
        uint32_t x = 0;
#if defined(__aarch64__) || defined(_M_ARM64)
        for (; x + 16u <= crop_w; x += 16u) {
            const uint8x16x3_t rgb = vld3q_u8(src_row + x * 3u);
            store_u8x16_norm(rgb.val[0], sc0, bi0, r_p + row_off + x);
            store_u8x16_norm(rgb.val[1], sc1, bi1, g_p + row_off + x);
            store_u8x16_norm(rgb.val[2], sc2, bi2, b_p + row_off + x);
        }
#endif
        for (; x < crop_w; ++x) {
            r_p[row_off + x] = (static_cast<float>(src_row[x * 3 + 0]) * kInv255 - mean[0]) * inv_std[0];
            g_p[row_off + x] = (static_cast<float>(src_row[x * 3 + 1]) * kInv255 - mean[1]) * inv_std[1];
            b_p[row_off + x] = (static_cast<float>(src_row[x * 3 + 2]) * kInv255 - mean[2]) * inv_std[2];
        }
    }
}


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


static GraphTensorRef make_vit_ref(const TensorView* tv) noexcept {
    return tv ? GraphTensorRef{tv->type, tv->data} : GraphTensorRef{};
}

static uint64_t compute_vit_gpu_budget_bytes(
    const prt_engine_config_t& cfg,
    prt_memory_tier_t tier,
    uint64_t max_dirty_ram_bytes
) noexcept {
    // Explicit GPU modes always allow resident ViT graph upload.
    if (cfg.backend == PRT_BACKEND_VULKAN || cfg.backend == PRT_BACKEND_METAL) return 0ULL;
    // In PRT_BACKEND_AUTO: 8GB+ devices allocate up to 1.4 GB (1/5 RAM), whereas 4GB_STRICT / 6GB_BALANCED
    // enforce <= 55% of their dirty-RAM budget whenever `VK_EXT_external_memory_host` zero-copy is absent.
    if (tier == PRT_MEM_TIER_8GB_PRO) {
        return std::min<uint64_t>(1400ULL * 1024ULL * 1024ULL, query_total_physical_ram_bytes() / 5ULL);
    }
    return (max_dirty_ram_bytes > 0) ? ((max_dirty_ram_bytes * 55ULL) / 100ULL) : 0ULL;
}

static void fill_vit_layer_descs(
    const std::vector<VisionLayerWeights>& layers,
    uint32_t l_begin,
    uint32_t l_end,
    std::vector<VitLayerGraphDesc>& vld
) {
    const uint32_t cnt = l_end - l_begin;
    vld.assign(cnt, VitLayerGraphDesc{});
    for (uint32_t i = 0; i < cnt; ++i) {
        const auto& vw = layers[l_begin + i];
        auto& d = vld[i];
        d.ln1_w = make_vit_ref(vw.ln1_w); d.ln1_b = make_vit_ref(vw.ln1_b);
        d.wq    = make_vit_ref(vw.wq);    d.qb    = make_vit_ref(vw.qb);
        d.wk    = make_vit_ref(vw.wk);    d.kb    = make_vit_ref(vw.kb);
        d.wv    = make_vit_ref(vw.wv);    d.vb    = make_vit_ref(vw.vb);
        d.wqkv  = make_vit_ref(vw.wqkv);  d.qkvb  = make_vit_ref(vw.qkvb);
        d.wo    = make_vit_ref(vw.wo);    d.ob    = make_vit_ref(vw.ob);
        d.ln2_w = make_vit_ref(vw.ln2_w); d.ln2_b = make_vit_ref(vw.ln2_b);
        d.fc1_w = make_vit_ref(vw.fc1_w); d.fc1_b = make_vit_ref(vw.fc1_b);
        d.fc2_w = make_vit_ref(vw.fc2_w); d.fc2_b = make_vit_ref(vw.fc2_b);
        if (vw.has_deepstack()) {
            d.ds_norm_w  = make_vit_ref(vw.ds_norm_w); d.ds_norm_b = make_vit_ref(vw.ds_norm_b);
            d.ds_fc1_w   = make_vit_ref(vw.ds_fc1_w);  d.ds_fc1_b  = make_vit_ref(vw.ds_fc1_b);
            d.ds_fc2_w   = make_vit_ref(vw.ds_fc2_w);  d.ds_fc2_b  = make_vit_ref(vw.ds_fc2_b);
            d.ds_fc1_dim = static_cast<uint32_t>(vw.ds_fc1_w->dims[1]);
        }
    }
}

static bool try_run_vit_gpu_graph(
    ComputeBackend& backend,
    const std::vector<VisionLayerWeights>& layers,
    uint32_t l_begin,
    uint32_t l_end,
    uint32_t n_tok,
    uint32_t vh,
    uint32_t vff,
    uint32_t nh,
    float eps,
    float* x_inout,
    uint64_t gpu_budget_bytes = 0,
    const TensorView* post_ln_w = nullptr,
    const TensorView* post_ln_b = nullptr,
    bool use_rope_2d = false,
    uint32_t pos_w = 0,
    uint32_t pos_h = 0,
    uint32_t spatial_merge = 2,
    uint32_t n_ds = 0,
    uint32_t llm_h = 0,
    float* out_deepstack = nullptr
) {
    if (l_end <= l_begin || l_end > layers.size() || !x_inout) return false;
    std::vector<VitLayerGraphDesc> vld;
    fill_vit_layer_descs(layers, l_begin, l_end, vld);
    VitBlockGraphParams vp {};
    vp.layers             = vld.data();
    vp.n_layers           = static_cast<uint32_t>(vld.size());
    vp.n_tok              = n_tok;
    vp.hidden_dim         = vh;
    vp.ffn_dim            = vff;
    vp.n_heads            = nh;
    vp.ln_eps             = eps;
    vp.use_rope_2d        = use_rope_2d;
    vp.pos_w              = pos_w;
    vp.pos_h              = pos_h;
    vp.spatial_merge      = spatial_merge;
    vp.post_ln_w          = make_vit_ref(post_ln_w);
    vp.post_ln_b          = make_vit_ref(post_ln_b);
    vp.x_inout            = x_inout;
    vp.n_deepstack_layers = n_ds;
    vp.llm_hidden_dim     = llm_h;
    vp.out_deepstack      = out_deepstack;
    vp.gpu_budget_bytes   = gpu_budget_bytes;
    return backend.forward_vit_block_graph(vp);
}

} // namespace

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

    const uint64_t vit_gpu_budget = compute_vit_gpu_budget_bytes(config_, mem_policy_.tier, mem_policy_.max_dirty_ram_bytes);
    if (!(config_.enable_template_patch_cache && patch_hashes) && hp_.vis_n_layers > 0 && hp_.vis_n_layers <= vis_layers_.size()) {
        std::vector<VitLayerGraphDesc> vld;
        fill_vit_layer_descs(vis_layers_, 0, hp_.vis_n_layers, vld);
        const float* pos_ptr = (vis_pos_embd_ && vis_pos_embd_->type == TensorType::F32 &&
                                vis_pos_embd_->num_elements() >= static_cast<size_t>(n_patches) * vh)
            ? static_cast<const float*>(vis_pos_embd_->data) : nullptr;
        VitBlockGraphParams vp {};
        vp.layers         = vld.data();
        vp.n_layers       = static_cast<uint32_t>(vld.size());
        vp.n_tok          = n_patches;
        vp.hidden_dim     = vh;
        vp.ffn_dim        = hp_.vis_ffn_dim;
        vp.n_heads        = std::max(1u, hp_.vis_n_heads);
        vp.ln_eps         = hp_.vis_ln_eps;
        vp.pos_w          = grid;
        vp.pos_h          = grid;
        vp.spatial_merge  = std::max(1u, hp_.vis_spatial_merge);
        vp.llm_hidden_dim = hp_.hidden_dim;
        vp.gpu_budget_bytes = vit_gpu_budget;
        vp.patch_cols     = patch_cols;
        vp.pos_embd_host  = pos_ptr;
        vp.patch_in_dim   = patch_in_dim;
        vp.patch_w        = make_vit_ref(vis_patch_w_);
        vp.proj_merge     = std::max(1u, hp_.vis_spatial_merge);
        vp.proj_linear_w  = make_vit_ref(mm_proj_w_);
        vp.out_projected  = out_slice_embeds;
        if (backend_->forward_vit_block_graph(vp)) {
            return;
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

    // 2. ViT Bidirectional Encoder Layers (whole-graph single-CmdBuf GPU fast-path -> CPU fallback)
    if (!try_run_vit_gpu_graph(*backend_, vis_layers_, 0, hp_.vis_n_layers, n_patches, vh, hp_.vis_ffn_dim,
                               std::max(1u, hp_.vis_n_heads), hp_.vis_ln_eps, x,
                               compute_vit_gpu_budget_bytes(config_, mem_policy_.tier, mem_policy_.max_dirty_ram_bytes))) {
        float* norm_buf = arena.alloc_array<float>(static_cast<size_t>(n_patches) * vh);
        float* q_buf    = arena.alloc_array<float>(static_cast<size_t>(n_patches) * vh);
        float* k_buf    = arena.alloc_array<float>(static_cast<size_t>(n_patches) * vh);
        float* v_buf    = arena.alloc_array<float>(static_cast<size_t>(n_patches) * vh);
        float* attn_tmp = arena.alloc_array<float>(static_cast<size_t>(n_patches) * vh);
        float* proj_tmp = arena.alloc_array<float>(static_cast<size_t>(n_patches) * vh);
        float* ffn_buf  = arena.alloc_array<float>(static_cast<size_t>(n_patches) * hp_.vis_ffn_dim);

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

    const uint64_t vit_gpu_budget = compute_vit_gpu_budget_bytes(config_, mem_policy_.tier, mem_policy_.max_dirty_ram_bytes);

    // 1. Patch Conv2D (im2col in [c][dy][dx] order matches ggml v.patch_embd.weight [14,14,3,1152]) + bias + 70x70 bucket pos embd
    //    Single-CommandBuffer Whole-Tile GPU fast-path fuses Patch Projection + Stage-1 ViT + Intra-ViT 2x2 Window Merger +
    //    Stage-2 ViT + Post-LN + Final DownsampleMLP Projector with zero intermediate CPU-GPU round-trips!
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

        float* pos_buf = nullptr;
        if (vis_pos_embd_ && vis_pos_embd_->type == TensorType::F32) {
            pos_buf = arena.alloc_array<float>(static_cast<size_t>(n_pos) * vh);
            if (!pos_buf) return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
            const auto* pos_tbl = static_cast<const float*>(vis_pos_embd_->data);
            const uint32_t side = static_cast<uint32_t>(std::lround(std::sqrt(static_cast<double>(vis_pos_embd_->dims[1]))));
            for (uint32_t py = 0; py < pos_h; ++py) {
                const uint32_t bh = std::min(side - 1, static_cast<uint32_t>(std::floor(static_cast<double>(side) * py / pos_h)));
                for (uint32_t px = 0; px < pos_w; ++px) {
                    const uint32_t bw = std::min(side - 1, static_cast<uint32_t>(std::floor(static_cast<double>(side) * px / pos_w)));
                    const uint32_t pid = bh * side + bw;
                    std::memcpy(pos_buf + static_cast<size_t>(py * pos_w + px) * vh,
                                pos_tbl + static_cast<size_t>(pid) * vh, vh * sizeof(float));
                }
            }
        }

        if (hp_.vis_n_layers > 0 && hp_.vis_n_layers <= vis_layers_.size()) {
            std::vector<VitLayerGraphDesc> vld;
            fill_vit_layer_descs(vis_layers_, 0, hp_.vis_n_layers, vld);
            VitBlockGraphParams vp {};
            vp.layers           = vld.data();
            vp.n_layers         = static_cast<uint32_t>(vld.size());
            vp.n_tok            = n_pos;
            vp.hidden_dim       = vh;
            vp.ffn_dim          = vff;
            vp.n_heads          = nh;
            vp.ln_eps           = eps;
            vp.pos_w            = pos_w;
            vp.pos_h            = pos_h;
            vp.spatial_merge    = 2u;
            vp.post_ln_w        = make_vit_ref(vis_post_ln_w_);
            vp.post_ln_b        = make_vit_ref(vis_post_ln_b_);
            vp.llm_hidden_dim   = hp_.hidden_dim;
            vp.gpu_budget_bytes = vit_gpu_budget;
            vp.patch_cols       = cols;
            vp.pos_embd_host    = pos_buf;
            vp.patch_in_dim     = patch_in;
            vp.patch_w          = make_vit_ref(vis_patch_w_);
            vp.patch_b          = make_vit_ref(vis_patch_b_);
            if (!is_4x && vit_merger_.ds_up_w) {
                vp.has_win_merger         = true;
                vp.win_merger_after_layer = hp_.vis_insert_layer_id;
                vp.win_merger.ln1_w       = make_vit_ref(vit_merger_.ln1_w);
                vp.win_merger.ln1_b       = make_vit_ref(vit_merger_.ln1_b);
                vp.win_merger.wq          = make_vit_ref(vit_merger_.wq);
                vp.win_merger.qb          = make_vit_ref(vit_merger_.qb);
                vp.win_merger.wk          = make_vit_ref(vit_merger_.wk);
                vp.win_merger.kb          = make_vit_ref(vit_merger_.kb);
                vp.win_merger.wv          = make_vit_ref(vit_merger_.wv);
                vp.win_merger.vb          = make_vit_ref(vit_merger_.vb);
                vp.win_merger.wo          = make_vit_ref(vit_merger_.wo);
                vp.win_merger.ob          = make_vit_ref(vit_merger_.ob);
                vp.win_merger.ds_ln_w     = make_vit_ref(vit_merger_.ds_ln_w);
                vp.win_merger.ds_ln_b     = make_vit_ref(vit_merger_.ds_ln_b);
                vp.win_merger.ds_up_w     = make_vit_ref(vit_merger_.ds_up_w);
                vp.win_merger.ds_up_b     = make_vit_ref(vit_merger_.ds_up_b);
                vp.win_merger.ds_down_w   = make_vit_ref(vit_merger_.ds_down_w);
                vp.win_merger.ds_down_b   = make_vit_ref(vit_merger_.ds_down_b);
                vp.win_merger.ds_ffn_dim  = static_cast<uint32_t>(vit_merger_.ds_up_w->dims[1]);
            }
            vp.proj_merge    = 2u;
            vp.proj_ln_eps   = eps;
            vp.proj_ln_w     = make_vit_ref(mm_input_norm_w_);
            vp.proj_ln_b     = make_vit_ref(mm_input_norm_b_);
            vp.proj_up_w     = make_vit_ref(mm_up_w_);
            vp.proj_up_b     = make_vit_ref(mm_up_b_);
            vp.proj_down_w   = make_vit_ref(mm_down_w_);
            vp.proj_down_b   = make_vit_ref(mm_down_b_);
            vp.proj_up_dim   = static_cast<uint32_t>(mm_up_w_->dims[1]);
            vp.proj_gelu_erf = true;
            vp.out_projected = out_tile_embeds;
            if (backend_->forward_vit_block_graph(vp)) {
                const uint32_t n_out_f = (is_4x ? (pos_h / 2u) : (pos_h / 4u)) * (is_4x ? (pos_w / 2u) : (pos_w / 4u));
                if (vis_tok_embd_sep_ && meta.n_suffix > 0) {
                    for (uint32_t s = 0; s < meta.n_suffix; ++s) {
                        float* dst = out_tile_embeds + static_cast<size_t>(n_out_f + s) * hp_.hidden_dim;
                        read_tensor_row_to_f32(*vis_tok_embd_sep_, meta.suffix_rows[s], hp_.hidden_dim, dst);
                    }
                }
                return PRT_OK;
            }
        }

        backend_->matmul(vis_patch_w_->type, vis_patch_w_->data, cols, x, n_pos, vh, patch_in, arena);
        add_bias_rows_inplace(x, n_pos, vh, vis_patch_b_);
        if (pos_buf) {
            vec_add_scaled_inplace(x, pos_buf, 1.0f, static_cast<size_t>(n_pos) * vh);
        }
    }

    // Scoped ViT layer runner (whole-graph single-CmdBuf GPU fast-path -> CPU AMX/GCD fallback)
    auto run_vit_layers = [&](uint32_t n_tok, uint32_t l_begin, uint32_t l_end) -> prt_status_t {
        if (try_run_vit_gpu_graph(*backend_, vis_layers_, l_begin, l_end, n_tok, vh, vff, nh, eps, x, vit_gpu_budget)) {
            return PRT_OK;
        }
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
        const float* pos_ptr = nullptr;
        if (vis_pos_embd_ && vis_pos_embd_->type == TensorType::F32) {
            const auto* pos_tbl = static_cast<const float*>(vis_pos_embd_->data);
            const uint32_t src_side = static_cast<uint32_t>(std::lround(std::sqrt(static_cast<double>(vis_pos_embd_->dims[1]))));
            if (src_side == pos_w && src_side == pos_h) {
                pos_ptr = pos_tbl;
            } else {
                float* pos_rs = vision_arena.alloc_array<float>(static_cast<size_t>(n_pos) * vh);
                if (!pos_rs) return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
                bilinear_resize_pos_embd(pos_tbl, src_side, pos_w, pos_h, vh, /*align_corners=*/false, pos_rs);
                pos_ptr = pos_rs;
            }
        }

        if (hp_.vis_n_layers > 0 && hp_.vis_n_layers <= vis_layers_.size()) {
            std::vector<VitLayerGraphDesc> vld;
            fill_vit_layer_descs(vis_layers_, 0, hp_.vis_n_layers, vld);
            VitBlockGraphParams vp {};
            vp.layers           = vld.data();
            vp.n_layers         = static_cast<uint32_t>(vld.size());
            vp.n_tok            = n_pos;
            vp.hidden_dim       = vh;
            vp.ffn_dim          = vff;
            vp.n_heads          = nh;
            vp.ln_eps           = eps;
            vp.pos_w            = pos_w;
            vp.pos_h            = pos_h;
            vp.spatial_merge    = merge;
            vp.post_ln_w        = make_vit_ref(vis_post_ln_w_);
            vp.post_ln_b        = make_vit_ref(vis_post_ln_b_);
            vp.llm_hidden_dim   = hp_.hidden_dim;
            vp.gpu_budget_bytes = compute_vit_gpu_budget_bytes(config_, mem_policy_.tier, mem_policy_.max_dirty_ram_bytes);
            vp.patch_cols       = cols;
            vp.pos_embd_host    = pos_ptr;
            vp.patch_in_dim     = patch_in;
            vp.patch_w          = make_vit_ref(vis_patch_w_);
            vp.patch_b          = make_vit_ref(vis_patch_b_);
            vp.proj_merge       = merge;
            vp.out_projected    = out_visual_embeds.data();
            if (hp_.vis_projector == VisionProjectorType::Idefics3) {
                vp.proj_linear_w = make_vit_ref(mm_proj_w_);
            } else {
                vp.proj_ln_eps = 1e-5f;
                vp.proj_ln_w   = make_vit_ref(mm_input_norm_w_);
                vp.proj_ln_b   = make_vit_ref(mm_input_norm_b_);
                vp.proj_up_w   = make_vit_ref(mm_up_w_);
                vp.proj_up_b   = make_vit_ref(mm_up_b_);
                vp.proj_down_w = make_vit_ref(mm_down_w_);
                vp.proj_down_b = make_vit_ref(mm_down_b_);
                vp.proj_up_dim = static_cast<uint32_t>(mm_up_w_->dims[1]);
            }
            if (backend_->forward_vit_block_graph(vp)) {
                auto te1 = Clock::now();
                out_encode_ms = elapsed_ms(te0, te1);
                if (out_canvas) *out_canvas = std::move(canvas);
                return PRT_OK;
            }
        }

        backend_->matmul(vis_patch_w_->type, vis_patch_w_->data, cols, x, n_pos, vh, patch_in, vision_arena);
        add_bias_rows_inplace(x, n_pos, vh, vis_patch_b_);
        if (pos_ptr) {
            vec_add_scaled_inplace(x, pos_ptr, 1.0f, static_cast<size_t>(n_pos) * vh);
        }
    }

    // Scoped ViT encoder blocks + post_ln (whole-graph single-CmdBuf GPU fast-path -> CPU AMX/GCD fallback)
    if (!try_run_vit_gpu_graph(*backend_, vis_layers_, 0, hp_.vis_n_layers, n_pos, vh, vff, nh, eps, x,
                               compute_vit_gpu_budget_bytes(config_, mem_policy_.tier, mem_policy_.max_dirty_ram_bytes),
                               vis_post_ln_w_, vis_post_ln_b_)) {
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
    // Adaptive high-res single-tile encoding for Qwen3-VL (align_corners pos_embd + 2D Vision RoPE):
    // - Fixed 448x448 (196 visual tokens) when a fixed-shape CoreML/QNN NPU bundle is active or on 4GB Strict tier.
    // - Dynamic 768x768 (576 visual tokens, 2.94x detail) on 8GB+/desktop when max_image_slices >= 4 for crisp receipt OCR.
    const bool fixed_npu_active = (vision_accel_ && vision_accel_->is_available());
    const bool strict_4gb = (mem_policy_.tier == PRT_MEM_TIER_4GB_STRICT);
    const uint32_t max_src_dim = std::max(img.width, img.height);
    uint32_t tile_sz = 448u;
    if (!fixed_npu_active && !strict_4gb && max_src_dim > 512u) {
        if (config_.max_image_slices >= 6u && max_src_dim >= 900u) {
            tile_sz = 768u;
        } else if (config_.max_image_slices >= 4u) {
            tile_sz = 640u;
        }
    }
    const uint32_t pos_w = tile_sz / ps;      // 28 / 40 / 48
    const uint32_t pos_h = tile_sz / ps;      // 28 / 40 / 48
    const uint32_t n_pos = pos_w * pos_h;     // 784 / 1600 / 2304
    const uint32_t out_w = pos_w / merge;     // 14 / 20 / 24
    const uint32_t out_h = pos_h / merge;     // 14 / 20 / 24
    const uint32_t n_out = out_w * out_h;     // 196 / 400 / 576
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
        float* pos_rs = nullptr;
        if (vis_pos_embd_ && vis_pos_embd_->type == TensorType::F32) {
            const auto* pos_tbl = static_cast<const float*>(vis_pos_embd_->data);
            const uint32_t src_side = static_cast<uint32_t>(std::lround(std::sqrt(static_cast<double>(vis_pos_embd_->dims[1]))));
            pos_rs = vision_arena.alloc_array<float>(static_cast<size_t>(n_pos) * vh);
            if (!pos_rs) return PRT_ERR_MEMORY_BUDGET_EXCEEDED;
            bilinear_resize_pos_embd(pos_tbl, src_side, pos_w, pos_h, vh, /*align_corners=*/true, pos_rs);
        }

        if (hp_.vis_n_layers > 0 && hp_.vis_n_layers <= vis_layers_.size()) {
            std::vector<VitLayerGraphDesc> vld;
            fill_vit_layer_descs(vis_layers_, 0, hp_.vis_n_layers, vld);
            VitBlockGraphParams vp {};
            vp.layers              = vld.data();
            vp.n_layers            = static_cast<uint32_t>(vld.size());
            vp.n_tok               = n_pos;
            vp.hidden_dim          = vh;
            vp.ffn_dim             = vff;
            vp.n_heads             = nh;
            vp.ln_eps              = eps;
            vp.use_rope_2d         = true;
            vp.pos_w               = pos_w;
            vp.pos_h               = pos_h;
            vp.spatial_merge       = merge;
            vp.post_ln_w           = make_vit_ref(vis_post_ln_w_);
            vp.post_ln_b           = make_vit_ref(vis_post_ln_b_);
            vp.n_deepstack_layers  = n_ds;
            vp.llm_hidden_dim      = hp_.hidden_dim;
            vp.out_deepstack       = n_ds > 0 ? canvas.deepstack_embeds.data() : nullptr;
            vp.gpu_budget_bytes    = compute_vit_gpu_budget_bytes(config_, mem_policy_.tier, mem_policy_.max_dirty_ram_bytes);
            vp.patch_cols          = cols;
            vp.pos_embd_host       = pos_rs;
            vp.patch_in_dim        = patch_in;
            vp.patch_reorder_merge = merge;
            vp.patch_w             = make_vit_ref(vis_patch_w_);
            vp.patch_w1            = make_vit_ref(vis_patch_w1_);
            vp.patch_b             = make_vit_ref(vis_patch_b_);
            vp.proj_merge          = merge;
            vp.proj_pre_merged     = true;
            vp.proj_up_w           = make_vit_ref(mm_up_w_);
            vp.proj_up_b           = make_vit_ref(mm_up_b_);
            vp.proj_down_w         = make_vit_ref(mm_down_w_);
            vp.proj_down_b         = make_vit_ref(mm_down_b_);
            vp.proj_up_dim         = static_cast<uint32_t>(mm_up_w_->dims[1]);
            vp.out_projected       = out_visual_embeds.data();
            if (backend_->forward_vit_block_graph(vp)) {
                auto te1 = Clock::now();
                out_encode_ms = elapsed_ms(te0, te1);
                if (out_canvas) *out_canvas = std::move(canvas);
                return PRT_OK;
            }
        }

        float* x_grid = vision_arena.alloc_array<float>(static_cast<size_t>(n_pos) * vh);
        float* x_tmp  = vis_patch_w1_ ? vision_arena.alloc_array<float>(static_cast<size_t>(n_pos) * vh) : nullptr;
        if (!x_grid || (vis_patch_w1_ && !x_tmp)) return PRT_ERR_MEMORY_BUDGET_EXCEEDED;

        backend_->matmul(vis_patch_w_->type, vis_patch_w_->data, cols, x_grid, n_pos, vh, patch_in, vision_arena);
        if (vis_patch_w1_) {
            backend_->matmul(vis_patch_w1_->type, vis_patch_w1_->data, cols, x_tmp, n_pos, vh, patch_in, vision_arena);
            vec_add_scaled_inplace(x_grid, x_tmp, 1.0f, static_cast<size_t>(n_pos) * vh);
        }
        add_bias_rows_inplace(x_grid, n_pos, vh, vis_patch_b_);
        if (pos_rs) {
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

    // 2. 24-Layer Qwen3-VL ViT with fused QKV + 2D Vision RoPE + intermediate DeepStack mergers + post_ln
    //    (whole-graph single-CmdBuf GPU fast-path -> CPU AMX/GCD fallback)
    if (!try_run_vit_gpu_graph(*backend_, vis_layers_, 0, hp_.vis_n_layers, n_pos, vh, vff, nh, eps, x,
                               compute_vit_gpu_budget_bytes(config_, mem_policy_.tier, mem_policy_.max_dirty_ram_bytes),
                               vis_post_ln_w_, vis_post_ln_b_,
                               /*use_rope_2d=*/true, pos_w, pos_h, merge,
                               n_ds, hp_.hidden_dim,
                               n_ds > 0 ? canvas.deepstack_embeds.data() : nullptr)) {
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
        // 3. Final post_ln (per patch)
        if (vis_post_ln_w_) {
            backend_->layernorm(x, static_cast<const float*>(vis_post_ln_w_->data),
                                vis_post_ln_b_ ? static_cast<const float*>(vis_post_ln_b_->data) : nullptr,
                                x, n_pos, vh, eps);
        }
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
    std::vector<uint8_t> clamped_rgba;
    prt_image_view_t safe_img {};
    const uint32_t max_safe_side = (mem_policy_.tier == PRT_MEM_TIER_4GB_STRICT) ? 2048u : 3072u;
    if (!sanitize_and_clamp_image(img, max_safe_side, clamped_rgba, safe_img)) {
        return PRT_ERR_INVALID_ARGUMENT;
    }

    if (hp_.vis_projector == VisionProjectorType::MiniCPMV47) {
        return encode_image_minicpmv47(
            safe_img, vision_arena, out_visual_embeds, out_num_visual_tokens,
            out_patches_total, out_patches_cached, out_preprocess_ms, out_encode_ms, out_canvas
        );
    }
    if (hp_.vis_projector == VisionProjectorType::Idefics3 ||
        hp_.vis_projector == VisionProjectorType::LFM2) {
        return encode_image_siglip_projector(
            safe_img, vision_arena, out_visual_embeds, out_num_visual_tokens,
            out_patches_total, out_patches_cached, out_preprocess_ms, out_encode_ms, out_canvas
        );
    }
    if (hp_.vis_projector == VisionProjectorType::Qwen3VL) {
        return encode_image_qwen3vl(
            safe_img, vision_arena, out_visual_embeds, out_num_visual_tokens,
            out_patches_total, out_patches_cached, out_preprocess_ms, out_encode_ms, out_canvas
        );
    }

    const auto slices = plan_dynamic_hd_slices(
        safe_img.width, safe_img.height, hp_.vis_image_size, mem_policy_.max_image_slices
    );
    const uint32_t toks_per_slice = hp_.visual_tokens_per_slice();
    const uint32_t patches_per_slice = hp_.total_patches_per_slice();
    out_num_visual_tokens = static_cast<uint32_t>(slices.size()) * toks_per_slice;
    out_patches_total = static_cast<uint32_t>(slices.size()) * patches_per_slice;
    out_visual_embeds.resize(static_cast<size_t>(out_num_visual_tokens) * hp_.hidden_dim);

    for (size_t s = 0; s < slices.size(); ++s) {
        StaticArena::Scope slice_scope(vision_arena);
        prt_image_view_t crop_view = make_subcrop_view(safe_img, slices[s]);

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

} // namespace pocketrt
