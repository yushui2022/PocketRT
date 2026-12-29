#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <sys/sysctl.h>
#include <sys/mman.h>
#include <chrono>
#include <cstring>
#include <vector>

#include "PocketRTBridge.h"
#include "internal/backend_iface.hpp"
#include "internal/quant_types.hpp"
#include "runtime/memory_budget.hpp"

using namespace pocketrt;

extern "C" {

double prt_showcase_dirty_ram_mb(void) {
    return static_cast<double>(query_os_phys_footprint_bytes()) / (1024.0 * 1024.0);
}

void prt_showcase_device_info(char* out_machine, size_t m_cap, char* out_gpu, size_t g_cap) {
    if (out_machine && m_cap > 0) {
        size_t sz = m_cap - 1;
        std::memset(out_machine, 0, m_cap);
        if (::sysctlbyname("hw.machine", out_machine, &sz, nullptr, 0) != 0 || out_machine[0] == '\0') {
            std::snprintf(out_machine, m_cap, "iPhone");
        }
    }
    if (out_gpu && g_cap > 0) {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        const char* name = dev ? dev.name.UTF8String : "Apple GPU";
        std::snprintf(out_gpu, g_cap, "%s", name ? name : "Apple GPU");
    }
}

void prt_showcase_run_roofline(prt_roofline_result_t* out_res) {
    if (!out_res) return;
    std::memset(out_res, 0, sizeof(*out_res));
    prt_showcase_device_info(out_res->machine_id, sizeof(out_res->machine_id),
                             out_res->gpu_name, sizeof(out_res->gpu_name));
    out_res->total_ram_bytes = query_total_physical_ram_bytes();
    out_res->logical_cores = query_logical_cpu_cores();

    const uint32_t out_dim = 4096, in_dim = 2048;
    const size_t q4_bytes = static_cast<size_t>(out_dim) * tensor_row_bytes(TensorType::Q4_0, in_dim);
    void* raw_q4 = ::mmap(nullptr, q4_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw_q4 == MAP_FAILED) return;

    {
        std::vector<float> tmp_row(in_dim);
        for (uint32_t i = 0; i < in_dim; ++i) {
            tmp_row[i] = static_cast<float>(static_cast<int>((i * 17u) % 29u) - 14) * 0.05f;
        }
        auto* dst = static_cast<uint8_t*>(raw_q4);
        const size_t row_b = tensor_row_bytes(TensorType::Q4_0, in_dim);
        quantize_row_q4_0(tmp_row.data(), reinterpret_cast<BlockQ4_0*>(dst), in_dim);
        for (uint32_t r = 1; r < out_dim; ++r) {
            std::memcpy(dst + static_cast<size_t>(r) * row_b, dst, row_b);
        }
    }

    std::vector<float> x(in_dim, 0.25f), y(out_dim, 0.0f);
    StaticArena arena;
    arena.init(4 * 1024 * 1024);

    auto neon = create_kleidiai_cpu_backend(0);
    auto metal = create_metal_backend(nullptr);
    if (metal) metal->register_mmap_weights(raw_q4, q4_bytes);

    using Clock = std::chrono::steady_clock;
    auto ms_of = [](Clock::time_point a, Clock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };

    // 1. Arm64-KleidiAI-NEON SDOT GEMV
    for (int i = 0; i < 6; ++i) neon->matvec(TensorType::Q4_0, raw_q4, x.data(), y.data(), out_dim, in_dim, arena);
    auto t0 = Clock::now();
    constexpr int kNeonIters = 30;
    for (int i = 0; i < kNeonIters; ++i) {
        neon->matvec(TensorType::Q4_0, raw_q4, x.data(), y.data(), out_dim, in_dim, arena);
    }
    out_res->neon_gemv_ms = ms_of(t0, Clock::now()) / kNeonIters;
    const double gb = static_cast<double>(q4_bytes) / (1024.0 * 1024.0 * 1024.0);
    out_res->neon_gemv_gbps = gb / std::max(1e-6, out_res->neon_gemv_ms / 1000.0);

    // 2. Metal 16-op pipelined Q4_0 GEMV + 1080p NV12 preprocess
    if (metal) {
        double gpu_hw_ms = 0.0;
        double wall_ms = metal->benchmark_pipelined_q4_0_gemv(raw_q4, x.data(), y.data(), out_dim, in_dim, 16, 8, arena, &gpu_hw_ms);
        out_res->metal_gemv_ms = gpu_hw_ms > 0.0 ? gpu_hw_ms : wall_ms;
        out_res->metal_gemv_gbps = gb / std::max(1e-6, out_res->metal_gemv_ms / 1000.0);

        const uint32_t sw = 1920, sh = 1080, dw = 448, dh = 448;
        std::vector<uint8_t> yp(sw * sh, 128), uvp(sw * (sh / 2), 128);
        std::vector<float> chw(3 * dw * dh);
        std::vector<uint64_t> hashes((dw / 14) * (dh / 14));
        const float mean[3] = {0.5f, 0.5f, 0.5f}, istd[3] = {2.0f, 2.0f, 2.0f};
        prt_image_view_t v {PRT_PIXEL_NV12, sw, sh, sw, yp.data(), uvp.data(), sw, nullptr};
        for (int i = 0; i < 3; ++i) metal->preprocess_image_fused(v, dw, dh, 14, mean, istd, chw.data(), hashes.data());
        auto t1 = Clock::now();
        constexpr int kImgIters = 12;
        for (int i = 0; i < kImgIters; ++i) metal->preprocess_image_fused(v, dw, dh, 14, mean, istd, chw.data(), hashes.data());
        out_res->metal_nv12_ms = ms_of(t1, Clock::now()) / kImgIters;
    }

    ::munmap(raw_q4, q4_bytes);
    out_res->dirty_ram_mb = prt_showcase_dirty_ram_mb();
}

} // extern "C"
