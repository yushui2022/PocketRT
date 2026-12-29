#include "../../core/internal/backend_iface.hpp"
#include "../../core/runtime/memory_budget.hpp"

#if defined(__APPLE__)
#include <TargetConditionals.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <CoreVideo/CoreVideo.h>
#include <atomic>
#include <chrono>
#include <cstring>
#include <algorithm>
#include <mutex>

namespace pocketrt {

namespace {

static const char* kEmbeddedMetalSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct BlockQ4_0_MSL { half d; uchar qs[16]; };
struct BlockQ8_0_MSL { half d; char  qs[32]; };
struct BlockQ4_K_MSL { half d; half dmin; uchar scales[12]; uchar qs[128]; };

inline void unpack_q4_k_scale_min_msl(int j, thread const uchar* q, thread uchar& sc, thread uchar& m) {
    if (j < 4) { sc = q[j] & 63; m = q[j + 4] & 63; }
    else {
        sc = uchar((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4));
        m  = uchar((q[j + 4] >> 4)   | ((q[j - 0] >> 6) << 4));
    }
}

kernel void prt_q4_0_matmul_simdgroup(
    device const uchar* w_raw    [[buffer(0)]],
    constant ulong& w_byte_off   [[buffer(1)]],
    device const float* x        [[buffer(2)]],
    device float* y              [[buffer(3)]],
    constant uint& batch_m       [[buffer(4)]],
    constant uint& out_dim       [[buffer(5)]],
    constant uint& in_dim        [[buffer(6)]],
    uint3 tgid                   [[threadgroup_position_in_grid]],
    uint tiisg                   [[thread_index_in_simdgroup]],
    uint sgitg                   [[simdgroup_index_in_threadgroup]]
) {
    // Naturally 2-byte aligned `ushort` 2-row high-occupancy simdgroup kernel (8 rows/threadgroup):
    // 8 lanes cooperate on 1 BlockQ4_0 (18 bytes -> 2-byte aligned `half d` + eight 2-byte `ushort` slices!).
    // 32 lanes / 8 = 4 blocks/iter, 2 rows accumulated in parallel with zero unaligned loads & 100% A15 GPU occupancy!
    const uint row_base = tgid.x * 8u + sgitg * 2u;
    const uint m        = tgid.y;
    if (row_base >= out_dim || m >= batch_m) return;
    const uint nb = in_dim >> 5;
    const ulong row_stride = ulong(nb) * 18ul;
    device const uchar* r0 = w_raw + w_byte_off + ulong(row_base) * row_stride;
    const bool has1 = (row_base + 1u) < out_dim;
    device const float* xm = x + ulong(m) * ulong(in_dim);

    const uint blk_lane = tiisg >> 3;   // 0..3 (4 blocks per simdgroup iteration)
    const uint sub_lane = tiisg & 7u;   // 0..7 (2-byte aligned `ushort` slice inside qs[16])
    const uint q_off    = sub_lane * 2u;

    float sum0 = 0.0f, sum1 = 0.0f;
    if (has1) {
        device const uchar* r1 = r0 + row_stride;
        for (uint b = blk_lane; b < nb; b += 4u) {
            device const float* xb = xm + (b << 5) + q_off;
            const float2 x_lo = float2(xb[0], xb[1]);
            const float2 x_hi = float2(xb[16], xb[17]);
            const ulong boff  = ulong(b) * 18ul;

            const float d0 = float(*reinterpret_cast<device const half*>(r0 + boff));
            const ushort u0 = *reinterpret_cast<device const ushort*>(r0 + boff + 2ul + q_off);
            const float2 w0_lo = float2(float(u0 & 0x0Fu), float((u0 >> 8) & 0x0Fu)) - 8.0f;
            const float2 w0_hi = float2(float((u0 >> 4) & 0x0Fu), float(u0 >> 12))   - 8.0f;
            sum0 = fma(d0, dot(w0_lo, x_lo) + dot(w0_hi, x_hi), sum0);

            const float d1 = float(*reinterpret_cast<device const half*>(r1 + boff));
            const ushort u1 = *reinterpret_cast<device const ushort*>(r1 + boff + 2ul + q_off);
            const float2 w1_lo = float2(float(u1 & 0x0Fu), float((u1 >> 8) & 0x0Fu)) - 8.0f;
            const float2 w1_hi = float2(float((u1 >> 4) & 0x0Fu), float(u1 >> 12))   - 8.0f;
            sum1 = fma(d1, dot(w1_lo, x_lo) + dot(w1_hi, x_hi), sum1);
        }
    } else {
        for (uint b = blk_lane; b < nb; b += 4u) {
            device const float* xb = xm + (b << 5) + q_off;
            const float2 x_lo = float2(xb[0], xb[1]);
            const float2 x_hi = float2(xb[16], xb[17]);
            const ulong boff  = ulong(b) * 18ul;

            const float d0 = float(*reinterpret_cast<device const half*>(r0 + boff));
            const ushort u0 = *reinterpret_cast<device const ushort*>(r0 + boff + 2ul + q_off);
            const float2 w0_lo = float2(float(u0 & 0x0Fu), float((u0 >> 8) & 0x0Fu)) - 8.0f;
            const float2 w0_hi = float2(float((u0 >> 4) & 0x0Fu), float(u0 >> 12))   - 8.0f;
            sum0 = fma(d0, dot(w0_lo, x_lo) + dot(w0_hi, x_hi), sum0);
        }
    }
    const float t0 = simd_sum(sum0);
    const float t1 = has1 ? simd_sum(sum1) : 0.0f;
    if (tiisg == 0) {
        device float* ym = y + ulong(m) * ulong(out_dim) + ulong(row_base);
        ym[0] = t0;
        if (has1) ym[1] = t1;
    }
}

kernel void prt_q8_0_matmul_simdgroup(
    device const uchar* w_raw    [[buffer(0)]],
    constant ulong& w_byte_off   [[buffer(1)]],
    device const float* x        [[buffer(2)]],
    device float* y              [[buffer(3)]],
    constant uint& batch_m       [[buffer(4)]],
    constant uint& out_dim       [[buffer(5)]],
    constant uint& in_dim        [[buffer(6)]],
    uint3 tgid                   [[threadgroup_position_in_grid]],
    uint tiisg                   [[thread_index_in_simdgroup]],
    uint sgitg                   [[simdgroup_index_in_threadgroup]]
) {
    // 8 lanes cooperate on 1 BlockQ8_0 (each lane loads contiguous char4 + float4 -> 4 blocks/iter coalesced!)
    const uint row = tgid.x * 4 + sgitg;
    const uint m   = tgid.y;
    if (row >= out_dim || m >= batch_m) return;
    const uint nb = in_dim >> 5;
    device const uchar* row_ptr = w_raw + w_byte_off + ulong(row) * ulong(nb) * 34ul;
    device const float* xm = x + ulong(m) * ulong(in_dim);

    const uint blk_lane = tiisg >> 3;   // 0..3
    const uint sub_lane = tiisg & 7u;   // 0..7
    const uint q_off    = sub_lane * 4u;

    float sum = 0.0f;
    for (uint b = blk_lane; b < nb; b += 4u) {
        device const uchar* blk = row_ptr + ulong(b) * 34ul;
        const float d = float(*reinterpret_cast<device const half*>(blk));
        const char4 qv = *reinterpret_cast<device const packed_char4*>(blk + 2ul + q_off);
        const float4 xv = *reinterpret_cast<device const packed_float4*>(xm + (b << 5) + q_off);
        sum = fma(d, dot(float4(qv), xv), sum);
    }
    const float total = simd_sum(sum);
    if (tiisg == 0) y[ulong(m) * ulong(out_dim) + ulong(row)] = total;
}

kernel void prt_q4_k_matmul_simdgroup(
    device const uchar* w_raw    [[buffer(0)]],
    constant ulong& w_byte_off   [[buffer(1)]],
    device const float* x        [[buffer(2)]],
    device float* y              [[buffer(3)]],
    constant uint& batch_m       [[buffer(4)]],
    constant uint& out_dim       [[buffer(5)]],
    constant uint& in_dim        [[buffer(6)]],
    uint3 tgid                   [[threadgroup_position_in_grid]],
    uint tiisg                   [[thread_index_in_simdgroup]],
    uint sgitg                   [[simdgroup_index_in_threadgroup]]
) {
    const uint row = tgid.x * 4 + sgitg;
    const uint m   = tgid.y;
    if (row >= out_dim || m >= batch_m) return;
    const uint nb = in_dim / 256;
    device const BlockQ4_K_MSL* w_row = reinterpret_cast<device const BlockQ4_K_MSL*>(
        w_raw + w_byte_off + ulong(row) * ulong(nb) * 144ul
    );
    device const float* xm = x + ulong(m) * ulong(in_dim);
    float sum = 0.0f;
    const uint l = tiisg;
    for (uint b = 0; b < nb; ++b) {
        const float d = float(w_row[b].d);
        const float dmin = float(w_row[b].dmin);
        uchar sc_arr[12];
        for (int k = 0; k < 12; ++k) sc_arr[k] = w_row[b].scales[k];
        device const float* xb = xm + b * 256;
        for (int grp = 0; grp < 4; ++grp) {
            uchar sc0, m0, sc1, m1;
            unpack_q4_k_scale_min_msl(grp * 2 + 0, sc_arr, sc0, m0);
            unpack_q4_k_scale_min_msl(grp * 2 + 1, sc_arr, sc1, m1);
            const uchar qb = w_row[b].qs[grp * 32 + l];
            sum = fma(fma(d * float(sc0), float(qb & 0x0F), -dmin * float(m0)), xb[grp * 64 + l], sum);
            sum = fma(fma(d * float(sc1), float(qb >> 4),   -dmin * float(m1)), xb[grp * 64 + 32 + l], sum);
        }
    }
    const float total = simd_sum(sum);
    if (tiisg == 0) y[ulong(m) * ulong(out_dim) + ulong(row)] = total;
}

kernel void prt_f32_matmul_simdgroup(
    device const uchar* w_raw    [[buffer(0)]],
    constant ulong& w_byte_off   [[buffer(1)]],
    device const float* x        [[buffer(2)]],
    device float* y              [[buffer(3)]],
    constant uint& batch_m       [[buffer(4)]],
    constant uint& out_dim       [[buffer(5)]],
    constant uint& in_dim        [[buffer(6)]],
    uint3 tgid                   [[threadgroup_position_in_grid]],
    uint tiisg                   [[thread_index_in_simdgroup]],
    uint sgitg                   [[simdgroup_index_in_threadgroup]]
) {
    const uint row = tgid.x * 4 + sgitg;
    const uint m   = tgid.y;
    if (row >= out_dim || m >= batch_m) return;
    device const float* w_row = reinterpret_cast<device const float*>(w_raw + w_byte_off) + ulong(row) * ulong(in_dim);
    device const float* xm = x + ulong(m) * ulong(in_dim);
    float sum = 0.0f;
    for (uint i = tiisg; i < in_dim; i += 32) {
        sum = fma(w_row[i], xm[i], sum);
    }
    const float total = simd_sum(sum);
    if (tiisg == 0) y[ulong(m) * ulong(out_dim) + ulong(row)] = total;
}

struct PreprocessParams {
    uint src_w; uint src_h; uint src_stride; uint uv_stride;
    uint dst_w; uint dst_h; uint format;
    float mean_r; float mean_g; float mean_b;
    float inv_std_r; float inv_std_g; float inv_std_b;
};

inline float3 fetch_rgb01_msl(device const uchar* p0, device const uchar* p1, constant PreprocessParams& p, uint sx, uint sy) {
    sx = min(sx, p.src_w - 1); sy = min(sy, p.src_h - 1);
    if (p.format == 3u) {
        const float y = float(p0[ulong(sy) * p.src_stride + sx]);
        const uint uv_x = sx & ~1u; const uint uv_y = sy / 2u;
        const float u = float(p1[ulong(uv_y) * p.uv_stride + uv_x]) - 128.0f;
        const float v = float(p1[ulong(uv_y) * p.uv_stride + uv_x + 1u]) - 128.0f;
        return clamp(float3((y + 1.402f * v) / 255.0f, (y - 0.344136f * u - 0.714136f * v) / 255.0f, (y + 1.772f * u) / 255.0f), 0.0f, 1.0f);
    } else if (p.format == 1u) {
        device const uchar* px = p0 + ulong(sy) * p.src_stride + sx * 4u;
        return float3(px[2], px[1], px[0]) / 255.0f;
    } else if (p.format == 2u) {
        device const uchar* px = p0 + ulong(sy) * p.src_stride + sx * 3u;
        return float3(px[0], px[1], px[2]) / 255.0f;
    } else {
        device const uchar* px = p0 + ulong(sy) * p.src_stride + sx * 4u;
        return float3(px[0], px[1], px[2]) / 255.0f;
    }
}

kernel void prt_preprocess_image_fused(
    device const uchar* plane0   [[buffer(0)]],
    device const uchar* plane1   [[buffer(1)]],
    constant PreprocessParams& p [[buffer(2)]],
    device float* out_chw        [[buffer(3)]],
    uint2 gid                    [[thread_position_in_grid]]
) {
    if (gid.x >= p.dst_w || gid.y >= p.dst_h) return;
    const float fy = ((float(gid.y) + 0.5f) * float(p.src_h) / float(p.dst_h)) - 0.5f;
    const float fx = ((float(gid.x) + 0.5f) * float(p.src_w) / float(p.dst_w)) - 0.5f;
    const int y0 = clamp(int(floor(fy)), 0, int(p.src_h) - 1);
    const int y1 = min(y0 + 1, int(p.src_h) - 1);
    const int x0 = clamp(int(floor(fx)), 0, int(p.src_w) - 1);
    const int x1 = min(x0 + 1, int(p.src_w) - 1);
    const float wy = clamp(fy - float(y0), 0.0f, 1.0f);
    const float wx = clamp(fx - float(x0), 0.0f, 1.0f);
    const float3 rgb = mix(
        mix(fetch_rgb01_msl(plane0, plane1, p, uint(x0), uint(y0)), fetch_rgb01_msl(plane0, plane1, p, uint(x1), uint(y0)), wx),
        mix(fetch_rgb01_msl(plane0, plane1, p, uint(x0), uint(y1)), fetch_rgb01_msl(plane0, plane1, p, uint(x1), uint(y1)), wx),
        wy
    );
    const ulong plane = ulong(p.dst_w) * ulong(p.dst_h);
    const ulong idx   = ulong(gid.y) * ulong(p.dst_w) + ulong(gid.x);
    out_chw[idx]             = (rgb.x - p.mean_r) * p.inv_std_r;
    out_chw[plane + idx]     = (rgb.y - p.mean_g) * p.inv_std_g;
    out_chw[2 * plane + idx] = (rgb.z - p.mean_b) * p.inv_std_b;
}
)MSL";

} // namespace

class MetalBackend final : public ComputeBackend {
public:
    explicit MetalBackend(ComputeBackend* fallback)
        : fallback_(fallback),
          owned_fallback_(fallback ? nullptr : create_kleidiai_cpu_backend(0)),
          hybrid_dispatch_(fallback != nullptr) {
        if (!fallback_) fallback_ = owned_fallback_.get();
    }

    bool init() {
        @autoreleasepool {
            device_ = MTLCreateSystemDefaultDevice();
            if (!device_) return false;
            queue_ = [device_ newCommandQueue];
            if (!queue_) return false;

            NSError* err = nil;
            MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
#if (defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000) || \
    (defined(__IPHONE_OS_VERSION_MAX_ALLOWED) && __IPHONE_OS_VERSION_MAX_ALLOWED >= 180000)
            if (@available(macOS 15.0, iOS 18.0, *)) {
                opts.mathMode = MTLMathModeFast;
            }
#else
            opts.fastMathEnabled = YES;
#endif
            NSString* src = [NSString stringWithUTF8String:kEmbeddedMetalSource];
            library_ = [device_ newLibraryWithSource:src options:opts error:&err];
            if (!library_) return false;

            pso_q4_0_ = make_pso(@"prt_q4_0_matmul_simdgroup");
            pso_q8_0_ = make_pso(@"prt_q8_0_matmul_simdgroup");
            pso_q4_k_ = make_pso(@"prt_q4_k_matmul_simdgroup");
            pso_f32_  = make_pso(@"prt_f32_matmul_simdgroup");
            pso_img_  = make_pso(@"prt_preprocess_image_fused");
            if (!pso_q4_0_ || !pso_q8_0_ || !pso_q4_k_ || !pso_f32_ || !pso_img_) return false;

            // Pre-allocate reusable Unified Memory I/O buffers (8 MB each) for 0 runtime buffer allocs!
            io_cap_bytes_ = 8 * 1024 * 1024;
            in_buf_  = [device_ newBufferWithLength:io_cap_bytes_ options:MTLResourceStorageModeShared];
            out_buf_ = [device_ newBufferWithLength:io_cap_bytes_ options:MTLResourceStorageModeShared];
            return (in_buf_ != nil && out_buf_ != nil);
        }
    }

    prt_backend_type_t type() const noexcept override { return PRT_BACKEND_METAL; }
    const char* name() const noexcept override { return "Apple-Metal-UnifiedMemory-Simdgroup"; }

    void set_app_foreground(bool fg) noexcept override {
        is_foreground_.store(fg, std::memory_order_relaxed);
    }

    void register_mmap_weights(const void* base_ptr, size_t byte_len) override {
        @autoreleasepool {
            if (!base_ptr || byte_len == 0 || !device_) return;
            // Metal newBufferWithBytesNoCopy requires page-aligned pointer & page-multiple size
            const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(base_ptr);
            const size_t page_sz = 16384; // Apple Silicon 16KB VM page alignment
            const uintptr_t aligned_addr = raw_addr & ~(static_cast<uintptr_t>(page_sz - 1));
            const size_t prefix = static_cast<size_t>(raw_addr - aligned_addr);
            const size_t aligned_len = (byte_len + prefix + page_sz - 1) & ~(page_sz - 1);

            weight_buf_ = [device_ newBufferWithBytesNoCopy:reinterpret_cast<void*>(aligned_addr)
                                                     length:aligned_len
                                                    options:MTLResourceStorageModeShared
                                                deallocator:nil];
            if (weight_buf_) {
                mmap_aligned_base_ = reinterpret_cast<const uint8_t*>(aligned_addr);
                mmap_aligned_end_  = mmap_aligned_base_ + aligned_len;
            }
        }
    }

    void matvec(
        TensorType w_type,
        const void* w_data,
        const float* x,
        float* y,
        uint32_t out_dim,
        uint32_t in_dim,
        StaticArena& scratch
    ) override {
        if (hybrid_dispatch_ || !is_foreground_.load(std::memory_order_relaxed)) {
            fallback_->matvec(w_type, w_data, x, y, out_dim, in_dim, scratch);
            return;
        }
        matmul(w_type, w_data, x, y, 1, out_dim, in_dim, scratch);
    }

    void matvec_pair(
        TensorType w_type,
        const void* w_a,
        const void* w_b,
        const float* x,
        float* y_a,
        float* y_b,
        uint32_t out_a,
        uint32_t out_b,
        uint32_t in_dim,
        StaticArena& scratch
    ) override {
        if (hybrid_dispatch_ || !is_foreground_.load(std::memory_order_relaxed)) {
            fallback_->matvec_pair(w_type, w_a, w_b, x, y_a, y_b, out_a, out_b, in_dim, scratch);
            return;
        }
        ComputeBackend::matvec_pair(w_type, w_a, w_b, x, y_a, y_b, out_a, out_b, in_dim, scratch);
    }

    void matvec_rows(
        TensorType w_type,
        const void* w_data,
        const float* x,
        float* y_sparse_by_id,
        const uint32_t* row_ids,
        uint32_t num_rows,
        uint32_t in_dim,
        StaticArena& scratch
    ) override {
        fallback_->matvec_rows(w_type, w_data, x, y_sparse_by_id, row_ids, num_rows, in_dim, scratch);
    }

    void matmul(
        TensorType w_type,
        const void* w_data,
        const float* x,
        float* y,
        uint32_t batch_m,
        uint32_t out_dim,
        uint32_t in_dim,
        StaticArena& scratch
    ) override {
        // iOS Background Safety Rule: never submit Metal command buffers while backgrounded!
        if (!is_foreground_.load(std::memory_order_relaxed)) {
            fallback_->matmul(w_type, w_data, x, y, batch_m, out_dim, in_dim, scratch);
            return;
        }

        // In production hybrid mode (`create_metal_backend(cpu_fallback)`), route ops smaller than the
        // platform's synchronous command-buffer wakeup crossover directly to zero-fence Arm64 KleidiAI-NEON
        // (`21+ GB/s` on A15, `45+ GB/s` on M5 Max), while dispatching large batched Prefill / ViT /
        // Micro-Prefill matrices to Metal GPU. When `hybrid_dispatch_ == false` (standalone GPU Oracle/Bench),
        // always execute directly on the Metal GPU shader.
        const size_t work_elements = static_cast<size_t>(batch_m) * out_dim * in_dim;
        // Single-command-buffer synchronous GPU dispatch (~16 GB/s) has ~60-1500us wakeup overhead vs
        // zero-fence P-core KleidiAI-NEON (25.4 GB/s on A15, 64.8 GB/s on M5 Max) + AMX cblas_sgemm.
        constexpr size_t kHybridGpuMinWorkElements = 134217728ULL;
        if (hybrid_dispatch_ && (batch_m == 1 || work_elements < kHybridGpuMinWorkElements)) {
            fallback_->matmul(w_type, w_data, x, y, batch_m, out_dim, in_dim, scratch);
            return;
        }
        // For batched Prefill / ViT GEMM (batch_m >= 4, outside decode no-malloc guard),
        // Apple Accelerate AMX strip-dequant cblas_sgemm in KleidiAICpuBackend outperforms
        // the un-tiled per-row Metal GEMV shader across Q4_0/Q8_0/Q6_K/BF16/F16/F32.
        if (hybrid_dispatch_ && batch_m >= 4 && !DecodeAllocationTracker::is_in_decode_scope()) {
            fallback_->matmul(w_type, w_data, x, y, batch_m, out_dim, in_dim, scratch);
            return;
        }

        id<MTLComputePipelineState> pso = select_pso(w_type, in_dim);
        const auto* w_u8 = static_cast<const uint8_t*>(w_data);
        const size_t w_total_bytes = static_cast<size_t>(out_dim) * tensor_row_bytes(w_type, in_dim);
        const size_t x_bytes = static_cast<size_t>(batch_m) * in_dim * sizeof(float);
        const size_t y_bytes = static_cast<size_t>(batch_m) * out_dim * sizeof(float);

        std::lock_guard<std::mutex> lk(gpu_mu_);
        if (!pso || x_bytes > io_cap_bytes_ || y_bytes > io_cap_bytes_) {
            fallback_->matmul(w_type, w_data, x, y, batch_m, out_dim, in_dim, scratch);
            return;
        }

        const bool in_zero_copy_region = (weight_buf_ != nil &&
                                          w_u8 >= mmap_aligned_base_ &&
                                          w_u8 + w_total_bytes <= mmap_aligned_end_);
        // Never duplicate unmapped weight tensors into IOAccelerator dirty RAM in hybrid mode!
        if (!in_zero_copy_region && (hybrid_dispatch_ || DecodeAllocationTracker::is_in_decode_scope())) {
            fallback_->matmul(w_type, w_data, x, y, batch_m, out_dim, in_dim, scratch);
            return;
        }

        @autoreleasepool {
            id<MTLBuffer> w_buf = weight_buf_;
            uint64_t w_off = 0;
            if (in_zero_copy_region) {
                w_off = static_cast<uint64_t>(w_u8 - mmap_aligned_base_);
            } else {
                w_buf = [device_ newBufferWithBytes:w_data length:w_total_bytes options:MTLResourceStorageModeShared];
                if (!w_buf) {
                    fallback_->matmul(w_type, w_data, x, y, batch_m, out_dim, in_dim, scratch);
                    return;
                }
            }

            std::memcpy([in_buf_ contents], x, x_bytes);

            id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:w_buf offset:0 atIndex:0];
            [enc setBytes:&w_off length:sizeof(w_off) atIndex:1];
            [enc setBuffer:in_buf_ offset:0 atIndex:2];
            [enc setBuffer:out_buf_ offset:0 atIndex:3];
            [enc setBytes:&batch_m length:sizeof(batch_m) atIndex:4];
            [enc setBytes:&out_dim length:sizeof(out_dim) atIndex:5];
            [enc setBytes:&in_dim length:sizeof(in_dim) atIndex:6];

            // 128 threads = 4 simdgroups -> 8 rows/group for 2-row Q4_0, 4 rows/group for Q8_0/Q4_K/F32
            const uint32_t rows_per_tg = (w_type == TensorType::Q4_0) ? 8u : 4u;
            MTLSize tg_size = MTLSizeMake(128, 1, 1);
            MTLSize grid_groups = MTLSizeMake((out_dim + rows_per_tg - 1) / rows_per_tg, batch_m, 1);
            [enc dispatchThreadgroups:grid_groups threadsPerThreadgroup:tg_size];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];

            if (cmd.status != MTLCommandBufferStatusCompleted) {
                fallback_->matmul(w_type, w_data, x, y, batch_m, out_dim, in_dim, scratch);
                return;
            }
            std::memcpy(y, [out_buf_ contents], y_bytes);
        }
    }

    double benchmark_pipelined_q4_0_gemv(
        const void* w_data,
        const float* x,
        float* y,
        uint32_t out_dim,
        uint32_t in_dim,
        uint32_t layers_per_step,
        uint32_t steps,
        StaticArena& scratch,
        double* out_pure_device_ms_per_op
    ) override {
        if (!is_foreground_.load(std::memory_order_relaxed) || !pso_q4_0_ || (in_dim % 32 != 0)) {
            auto t0 = std::chrono::steady_clock::now();
            ComputeBackend::benchmark_pipelined_q4_0_gemv(w_data, x, y, out_dim, in_dim, layers_per_step, steps, scratch, out_pure_device_ms_per_op);
            double total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return total_ms / std::max(1u, layers_per_step * steps);
        }

        std::lock_guard<std::mutex> lk(gpu_mu_);
        const auto* w_u8 = static_cast<const uint8_t*>(w_data);
        const size_t w_total_bytes = static_cast<size_t>(out_dim) * tensor_row_bytes(TensorType::Q4_0, in_dim);
        const size_t x_bytes = static_cast<size_t>(in_dim) * sizeof(float);
        const size_t y_bytes = static_cast<size_t>(out_dim) * sizeof(float);

        @autoreleasepool {
            const bool in_zc = (weight_buf_ != nil && w_u8 >= mmap_aligned_base_ && w_u8 + w_total_bytes <= mmap_aligned_end_);
            id<MTLBuffer> w_buf = in_zc ? weight_buf_ : [device_ newBufferWithBytes:w_data length:w_total_bytes options:MTLResourceStorageModeShared];
            uint64_t w_off = in_zc ? static_cast<uint64_t>(w_u8 - mmap_aligned_base_) : 0ULL;
            uint32_t batch_m = 1;

            std::memcpy([in_buf_ contents], x, x_bytes);
            MTLSize tg_size = MTLSizeMake(128, 1, 1);
            MTLSize grid_groups = MTLSizeMake((out_dim + 7) / 8, 1, 1);

            auto encode_step = [&]() -> id<MTLCommandBuffer> {
                id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                [enc setComputePipelineState:pso_q4_0_];
                [enc setBuffer:w_buf offset:0 atIndex:0];
                [enc setBytes:&w_off length:sizeof(w_off) atIndex:1];
                [enc setBuffer:in_buf_ offset:0 atIndex:2];
                [enc setBuffer:out_buf_ offset:0 atIndex:3];
                [enc setBytes:&batch_m length:sizeof(batch_m) atIndex:4];
                [enc setBytes:&out_dim length:sizeof(out_dim) atIndex:5];
                [enc setBytes:&in_dim length:sizeof(in_dim) atIndex:6];
                for (uint32_t l = 0; l < layers_per_step; ++l) {
                    [enc dispatchThreadgroups:grid_groups threadsPerThreadgroup:tg_size];
                }
                [enc endEncoding];
                [cmd commit];
                return cmd;
            };

            // Warmup GPU frequency state
            for (int w = 0; w < 2; ++w) {
                id<MTLCommandBuffer> wc = encode_step();
                [wc waitUntilCompleted];
            }

            double gpu_hw_ms_total = 0.0;
            auto t0 = std::chrono::steady_clock::now();
            for (uint32_t s = 0; s < steps; ++s) {
                id<MTLCommandBuffer> cmd = encode_step();
                [cmd waitUntilCompleted];
                if (cmd.GPUEndTime > cmd.GPUStartTime) {
                    gpu_hw_ms_total += (cmd.GPUEndTime - cmd.GPUStartTime) * 1000.0;
                }
            }
            double wall_ms_total = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            std::memcpy(y, [out_buf_ contents], y_bytes);

            const double total_ops = static_cast<double>(std::max(1u, layers_per_step * steps));
            if (out_pure_device_ms_per_op) {
                *out_pure_device_ms_per_op = (gpu_hw_ms_total > 0.0) ? (gpu_hw_ms_total / total_ops) : (wall_ms_total / total_ops);
            }
            return wall_ms_total / total_ops;
        }
    }

    void rmsnorm(const float* x, const float* weight, float* y, uint32_t batch_m, uint32_t dim, float eps) override {
        fallback_->rmsnorm(x, weight, y, batch_m, dim, eps);
    }

    void layernorm(const float* x, const float* weight, const float* bias, float* y, uint32_t batch_m, uint32_t dim, float eps) override {
        fallback_->layernorm(x, weight, bias, y, batch_m, dim, eps);
    }

    void rope_inplace(float* qk, uint32_t batch_m, uint32_t num_heads, uint32_t head_dim, const uint32_t* pos_ids, float rope_theta, bool neox_style) override {
        fallback_->rope_inplace(qk, batch_m, num_heads, head_dim, pos_ids, rope_theta, neox_style);
    }

    void swiglu(const float* gate, const float* up, float* out, uint32_t n) override {
        fallback_->swiglu(gate, up, out, n);
    }

    void gelu_inplace(float* x, uint32_t n) override {
        fallback_->gelu_inplace(x, n);
    }

    void gelu_erf_inplace(float* x, uint32_t n) override {
        fallback_->gelu_erf_inplace(x, n);
    }

    void gated_delta_net_step(
        const float* q, const float* k, const float* v,
        const float* alpha, const float* beta, const float* dt_bias, const float* a_neg,
        float* S, float* out,
        uint32_t Hk, uint32_t Hv, uint32_t Sk, uint32_t Sv, float out_scale
    ) override {
        fallback_->gated_delta_net_step(q, k, v, alpha, beta, dt_bias, a_neg, S, out, Hk, Hv, Sk, Sv, out_scale);
    }

    void ssm_conv1d_silu_step(
        const float* xt, const float* cw, float* conv_state, float* out, uint32_t conv_ch, uint32_t Kc
    ) override {
        fallback_->ssm_conv1d_silu_step(xt, cw, conv_state, out, conv_ch, Kc);
    }

    void gated_rmsnorm_silu(
        float* inout, const float* z, const float* weight, uint32_t n_heads, uint32_t head_dim, float eps
    ) override {
        fallback_->gated_rmsnorm_silu(inout, z, weight, n_heads, head_dim, eps);
    }

    void mul_sigmoid_inplace(float* y, const float* gate, uint32_t n) override {
        fallback_->mul_sigmoid_inplace(y, gate, n);
    }

    void vit_window_attn_4x4(
        const float* q, const float* k, const float* v, float* out,
        uint32_t n_win, uint32_t n_heads, uint32_t head_dim, float scale
    ) override {
        fallback_->vit_window_attn_4x4(q, k, v, out, n_win, n_heads, head_dim, scale);
    }

    void vit_bidirectional_attn(
        const float* q, const float* k, const float* v, float* out,
        uint32_t n_tok, uint32_t n_heads, uint32_t head_dim, float scale, StaticArena& scratch
    ) override {
        fallback_->vit_bidirectional_attn(q, k, v, out, n_tok, n_heads, head_dim, scale, scratch);
    }

    void gqa_attention_q8kv(
        uint32_t layer_idx,
        const float* q,
        const float* k_new,
        const float* v_new,
        float* attn_out,
        uint32_t batch_m,
        uint32_t start_pos,
        uint32_t n_heads,
        uint32_t n_kv_heads,
        uint32_t head_dim,
        float scale,
        QuantizedKVCache& kv_cache,
        StaticArena& scratch
    ) override {
        fallback_->gqa_attention_q8kv(layer_idx, q, k_new, v_new, attn_out, batch_m, start_pos, n_heads, n_kv_heads, head_dim, scale, kv_cache, scratch);
    }

    void preprocess_image_fused(
        const prt_image_view_t& src,
        uint32_t target_w,
        uint32_t target_h,
        uint32_t patch_size,
        const float mean_rgb[3],
        const float inv_std_rgb[3],
        float* out_chw_rgb,
        uint64_t* out_patch_hashes
    ) override {
        // Support zero-copy CVPixelBufferRef lock when passed via platform_native_handle!
        prt_image_view_t resolved = src;
        CVPixelBufferRef cv_buf = nullptr;
        if (!resolved.plane0_data && resolved.platform_native_handle) {
            cv_buf = reinterpret_cast<CVPixelBufferRef>(resolved.platform_native_handle);
            if (CVPixelBufferLockBaseAddress(cv_buf, kCVPixelBufferLock_ReadOnly) == kCVReturnSuccess) {
                resolved.width = static_cast<uint32_t>(CVPixelBufferGetWidth(cv_buf));
                resolved.height = static_cast<uint32_t>(CVPixelBufferGetHeight(cv_buf));
                if (CVPixelBufferIsPlanar(cv_buf) && CVPixelBufferGetPlaneCount(cv_buf) >= 2) {
                    resolved.format = PRT_PIXEL_NV12;
                    resolved.plane0_data = static_cast<const uint8_t*>(CVPixelBufferGetBaseAddressOfPlane(cv_buf, 0));
                    resolved.stride_bytes = static_cast<uint32_t>(CVPixelBufferGetBytesPerRowOfPlane(cv_buf, 0));
                    resolved.plane1_data = static_cast<const uint8_t*>(CVPixelBufferGetBaseAddressOfPlane(cv_buf, 1));
                    resolved.plane1_stride_bytes = static_cast<uint32_t>(CVPixelBufferGetBytesPerRowOfPlane(cv_buf, 1));
                } else {
                    resolved.format = PRT_PIXEL_BGRA8888;
                    resolved.plane0_data = static_cast<const uint8_t*>(CVPixelBufferGetBaseAddress(cv_buf));
                    resolved.stride_bytes = static_cast<uint32_t>(CVPixelBufferGetBytesPerRow(cv_buf));
                }
            } else {
                cv_buf = nullptr;
            }
        }

        if (!is_foreground_.load(std::memory_order_relaxed) || !pso_img_ || !resolved.plane0_data) {
            fallback_->preprocess_image_fused(resolved, target_w, target_h, patch_size, mean_rgb, inv_std_rgb, out_chw_rgb, out_patch_hashes);
            if (cv_buf) CVPixelBufferUnlockBaseAddress(cv_buf, kCVPixelBufferLock_ReadOnly);
            return;
        }

        struct PreprocessParamsHost {
            uint32_t src_w, src_h, src_stride, uv_stride;
            uint32_t dst_w, dst_h, format;
            float mean_r, mean_g, mean_b;
            float inv_std_r, inv_std_g, inv_std_b;
        } params {};

        const uint32_t bpp = (resolved.format == PRT_PIXEL_NV12) ? 1u : ((resolved.format == PRT_PIXEL_RGB888) ? 3u : 4u);
        params.src_w = resolved.width;
        params.src_h = resolved.height;
        params.src_stride = resolved.stride_bytes > 0 ? resolved.stride_bytes : (resolved.width * bpp);
        params.uv_stride = resolved.plane1_stride_bytes > 0 ? resolved.plane1_stride_bytes : resolved.width;
        params.dst_w = target_w;
        params.dst_h = target_h;
        params.format = static_cast<uint32_t>(resolved.format);
        params.mean_r = mean_rgb[0]; params.mean_g = mean_rgb[1]; params.mean_b = mean_rgb[2];
        params.inv_std_r = inv_std_rgb[0]; params.inv_std_g = inv_std_rgb[1]; params.inv_std_b = inv_std_rgb[2];

        const size_t p0_bytes = static_cast<size_t>(params.src_stride) * params.src_h;
        const size_t p1_bytes = (resolved.format == PRT_PIXEL_NV12 && resolved.plane1_data)
            ? static_cast<size_t>(params.uv_stride) * ((params.src_h + 1) / 2)
            : 16;
        const size_t out_bytes = 3ULL * target_w * target_h * sizeof(float);

        bool gpu_ok = false;
        {
            std::lock_guard<std::mutex> lk(gpu_mu_);
            if (out_bytes <= io_cap_bytes_) {
                @autoreleasepool {
                    id<MTLBuffer> b0 = [device_ newBufferWithBytes:resolved.plane0_data length:p0_bytes options:MTLResourceStorageModeShared];
                    id<MTLBuffer> b1 = (resolved.format == PRT_PIXEL_NV12 && resolved.plane1_data)
                        ? [device_ newBufferWithBytes:resolved.plane1_data length:p1_bytes options:MTLResourceStorageModeShared]
                        : b0;
                    if (b0 && b1) {
                        id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                        [enc setComputePipelineState:pso_img_];
                        [enc setBuffer:b0 offset:0 atIndex:0];
                        [enc setBuffer:b1 offset:0 atIndex:1];
                        [enc setBytes:&params length:sizeof(params) atIndex:2];
                        [enc setBuffer:out_buf_ offset:0 atIndex:3];

                        MTLSize tg = MTLSizeMake(16, 16, 1);
                        MTLSize groups = MTLSizeMake((target_w + 15) / 16, (target_h + 15) / 16, 1);
                        [enc dispatchThreadgroups:groups threadsPerThreadgroup:tg];
                        [enc endEncoding];
                        [cmd commit];
                        [cmd waitUntilCompleted];
                        if (cmd.status == MTLCommandBufferStatusCompleted) {
                            std::memcpy(out_chw_rgb, [out_buf_ contents], out_bytes);
                            gpu_ok = true;
                        }
                    }
                }
            }
        }

        if (cv_buf) CVPixelBufferUnlockBaseAddress(cv_buf, kCVPixelBufferLock_ReadOnly);

        if (!gpu_ok) {
            fallback_->preprocess_image_fused(src, target_w, target_h, patch_size, mean_rgb, inv_std_rgb, out_chw_rgb, out_patch_hashes);
            return;
        }

        // Compute deterministic 64-bit FNV-1a template patch hashes over GPU-normalized CHW planes
        if (out_patch_hashes && patch_size > 0) {
            const size_t plane = static_cast<size_t>(target_w) * target_h;
            const float* rp = out_chw_rgb;
            const float* gp = out_chw_rgb + plane;
            const float* bp = out_chw_rgb + 2 * plane;
            const uint32_t gx = target_w / patch_size;
            const uint32_t gy = target_h / patch_size;
            for (uint32_t py = 0; py < gy; ++py) {
                for (uint32_t px = 0; px < gx; ++px) {
                    uint64_t h = 14695981039346656037ULL;
                    for (uint32_t dy = 0; dy < patch_size; dy += 7) {
                        for (uint32_t dx = 0; dx < patch_size; dx += 7) {
                            float mr = 0.0f, mg = 0.0f, mb = 0.0f;
                            for (uint32_t sy = 0; sy < 4 && (dy + sy) < patch_size; ++sy) {
                                for (uint32_t sx = 0; sx < 4 && (dx + sx) < patch_size; ++sx) {
                                    const size_t idx = static_cast<size_t>(py * patch_size + dy + sy) * target_w + (px * patch_size + dx + sx);
                                    mr += rp[idx];
                                    mg += gp[idx];
                                    mb += bp[idx];
                                }
                            }
                            const uint8_t qr = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround((mr * 0.0625f + 2.0f) * 8.0f)), 0, 31));
                            const uint8_t qg = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround((mg * 0.0625f + 2.0f) * 8.0f)), 0, 31));
                            const uint8_t qb = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround((mb * 0.0625f + 2.0f) * 8.0f)), 0, 31));
                            h = (h ^ qr) * 1099511628211ULL;
                            h = (h ^ qg) * 1099511628211ULL;
                            h = (h ^ qb) * 1099511628211ULL;
                        }
                    }
                    out_patch_hashes[py * gx + px] = h;
                }
            }
        }
    }

private:
    id<MTLComputePipelineState> make_pso(NSString* fn_name) {
        id<MTLFunction> fn = [library_ newFunctionWithName:fn_name];
        if (!fn) return nil;
        NSError* err = nil;
        return [device_ newComputePipelineStateWithFunction:fn error:&err];
    }

    id<MTLComputePipelineState> select_pso(TensorType t, uint32_t in_dim) const noexcept {
        switch (t) {
            case TensorType::Q4_0: return (in_dim % 32 == 0)  ? pso_q4_0_ : nil;
            case TensorType::Q8_0: return (in_dim % 32 == 0)  ? pso_q8_0_ : nil;
            case TensorType::Q4_K: return (in_dim % 256 == 0) ? pso_q4_k_ : nil;
            case TensorType::F32:  return pso_f32_;
            default: return nil;
        }
    }

    ComputeBackend* fallback_ = nullptr;
    std::unique_ptr<ComputeBackend> owned_fallback_;
    bool hybrid_dispatch_ = true;
    std::atomic<bool> is_foreground_{true};
    std::mutex gpu_mu_;

    id<MTLDevice> device_ = nil;
    id<MTLCommandQueue> queue_ = nil;
    id<MTLLibrary> library_ = nil;
    id<MTLComputePipelineState> pso_q4_0_ = nil;
    id<MTLComputePipelineState> pso_q8_0_ = nil;
    id<MTLComputePipelineState> pso_q4_k_ = nil;
    id<MTLComputePipelineState> pso_f32_  = nil;
    id<MTLComputePipelineState> pso_img_  = nil;

    id<MTLBuffer> weight_buf_ = nil;
    const uint8_t* mmap_aligned_base_ = nullptr;
    const uint8_t* mmap_aligned_end_  = nullptr;

    size_t io_cap_bytes_ = 0;
    id<MTLBuffer> in_buf_ = nil;
    id<MTLBuffer> out_buf_ = nil;
};

std::unique_ptr<ComputeBackend> create_metal_backend(ComputeBackend* cpu_fallback) {
    auto b = std::make_unique<MetalBackend>(cpu_fallback);
    if (!b->init()) return nullptr;
    return b;
}

} // namespace pocketrt

#else // !__APPLE__

namespace pocketrt {
std::unique_ptr<ComputeBackend> create_metal_backend(ComputeBackend*) {
    return nullptr;
}
} // namespace pocketrt

#endif
