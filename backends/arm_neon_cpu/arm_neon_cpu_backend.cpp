#include "../../core/internal/backend_iface.hpp"
#include "../../core/runtime/memory_budget.hpp"
#include "../../core/runtime/lastkv_ops.hpp"
#include "arm_neon_cpu_dotprod.hpp"
#include "arm_neon_cpu_bf16.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__aarch64__) || defined(_M_ARM64)
#  include <arm_neon.h>
#endif

#if defined(__ANDROID__) || defined(__linux__)
#  include <sched.h>
#  include <unistd.h>
#endif

#if defined(__APPLE__)
#  include <AvailabilityMacros.h>
#  if (defined(__IPHONE_OS_VERSION_MIN_REQUIRED) && __IPHONE_OS_VERSION_MIN_REQUIRED >= 160400) || \
      (defined(__MAC_OS_X_VERSION_MIN_REQUIRED) && __MAC_OS_X_VERSION_MIN_REQUIRED >= 130300)
#    ifndef ACCELERATE_NEW_LAPACK
#      define ACCELERATE_NEW_LAPACK 1
#    endif
#  endif
#  include <Accelerate/Accelerate.h>
#  include <dispatch/dispatch.h>
#  include <pthread/qos.h>
#  include <sys/sysctl.h>
#endif

namespace pocketrt {

namespace {
#include "arm_neon_kernels_inline.hpp"

// Persistent pre-spawned P-core worker pool with zero runtime heap allocations
// (safe inside DecodeAllocationTracker no-malloc scope and free of pthread_create overhead).
class PersistentSpinPool {
public:
    using TaskFn = void(*)(void* ctx, uint32_t r0, uint32_t r1);

    explicit PersistentSpinPool(uint32_t num_threads)
        : num_threads_(std::max(1u, num_threads)) {
#if defined(__ANDROID__) || defined(__linux__)
        perf_cores_ = query_android_perf_cores();
#endif
        if (num_threads_ > 1) {
            workers_.reserve(num_threads_ - 1);
            for (uint32_t t = 1; t < num_threads_; ++t) {
                workers_.emplace_back([this]() {
#if defined(__APPLE__)
                    ::pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#elif defined(__ANDROID__) || defined(__linux__)
                    if (!perf_cores_.empty()) {
                        cpu_set_t set;
                        CPU_ZERO(&set);
                        for (int c : perf_cores_) {
                            if (c >= 0 && c < CPU_SETSIZE) CPU_SET(c, &set);
                        }
                        ::sched_setaffinity(0, sizeof(set), &set);
                    }
#endif
                    worker_loop();
                });
            }
        }
    }

    ~PersistentSpinPool() {
        if (workers_.empty()) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_.store(true, std::memory_order_release);
            gen_.fetch_add(1, std::memory_order_acq_rel);
        }
        cv_.notify_all();
        for (auto& w : workers_) {
            if (w.joinable()) w.join();
        }
    }

    uint32_t size() const noexcept { return num_threads_; }

    void parallel_for(uint32_t total_rows, uint32_t tile_rows, TaskFn fn, void* ctx) noexcept {
        if (num_threads_ <= 1 || total_rows <= tile_rows || !call_mu_.try_lock()) {
            fn(ctx, 0, total_rows);
            return;
        }
        std::lock_guard<std::mutex> call_lk(call_mu_, std::adopt_lock);

        task_fn_ = fn;
        task_ctx_ = ctx;
        total_rows_ = total_rows;
        tile_rows_ = tile_rows;
        next_row_.store(0, std::memory_order_relaxed);
        pending_workers_.store(num_threads_ - 1, std::memory_order_release);

        gen_.fetch_add(1, std::memory_order_acq_rel);
        if (sleeping_workers_.load(std::memory_order_acquire) > 0) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_.notify_all();
        }

        drain_tiles();

        while (pending_workers_.load(std::memory_order_acquire) != 0) {
#if defined(__aarch64__) || defined(_M_ARM64)
            asm volatile("yield" ::: "memory");
#else
            std::this_thread::yield();
#endif
        }
    }

private:
    void drain_tiles() noexcept {
        while (true) {
            const uint32_t r0 = next_row_.fetch_add(tile_rows_, std::memory_order_relaxed);
            if (r0 >= total_rows_) break;
            const uint32_t r1 = std::min(total_rows_, r0 + tile_rows_);
            task_fn_(task_ctx_, r0, r1);
        }
    }

    void worker_loop() noexcept {
        uint64_t seen_gen = 0;
        while (true) {
            // Brief zero-syscall spin (~150us) covers RMSNorm/SwiGLU gaps between layers inside a forward pass,
            // eliminating 160+ pthread_cond_broadcast kernel wakeups per token while still parking cleanly when idle!
            uint64_t cur_gen = gen_.load(std::memory_order_acquire);
            if (cur_gen == seen_gen && !stop_.load(std::memory_order_acquire)) {
                for (int spin = 0; spin < 4000; ++spin) {
#if defined(__aarch64__) || defined(_M_ARM64)
                    asm volatile("yield" ::: "memory");
#else
                    std::this_thread::yield();
#endif
                    cur_gen = gen_.load(std::memory_order_acquire);
                    if (cur_gen != seen_gen || stop_.load(std::memory_order_acquire)) break;
                }
            }
            if (cur_gen == seen_gen && !stop_.load(std::memory_order_acquire)) {
                std::unique_lock<std::mutex> lk(mu_);
                sleeping_workers_.fetch_add(1, std::memory_order_acq_rel);
                cv_.wait(lk, [&]() {
                    return gen_.load(std::memory_order_acquire) != seen_gen ||
                           stop_.load(std::memory_order_acquire);
                });
                sleeping_workers_.fetch_sub(1, std::memory_order_acq_rel);
            }
            if (stop_.load(std::memory_order_acquire)) return;
            seen_gen = gen_.load(std::memory_order_acquire);
            drain_tiles();
            pending_workers_.fetch_sub(1, std::memory_order_release);
        }
    }

    uint32_t num_threads_ = 1;
    std::vector<int> perf_cores_;
    std::vector<std::thread> workers_;
    std::mutex call_mu_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::atomic<uint64_t> gen_{0};
    std::atomic<bool> stop_{false};
    std::atomic<uint32_t> sleeping_workers_{0};

    TaskFn task_fn_ = nullptr;
    void* task_ctx_ = nullptr;
    uint32_t total_rows_ = 0;
    uint32_t tile_rows_ = 64;
    std::atomic<uint32_t> next_row_{0};
    std::atomic<uint32_t> pending_workers_{0};
};

} // namespace

class ArmNeonCpuBackend final : public ComputeBackend {
public:
    explicit ArmNeonCpuBackend(uint32_t num_threads)
        : num_threads_(num_threads == 0
              ? std::clamp(query_performance_cpu_cores(), 1u, 8u)
              : std::clamp(num_threads, 1u, 16u)),
          use_dotprod_(has_runtime_arm_dotprod()),
          use_bf16_fp16_(has_runtime_arm_bf16_fp16()),
          pool_(num_threads_),
          ref_(create_cpu_ref_backend()) {}

    prt_backend_type_t type() const noexcept override { return PRT_BACKEND_ARM_NEON; }
    const char* name() const noexcept override { return "Arm64-NEON-DotProd-BFMMLA"; }

    void matvec(
        TensorType w_type,
        const void* w_data,
        const float* x,
        float* y,
        uint32_t out_dim,
        uint32_t in_dim,
        StaticArena& scratch
    ) override {
#if defined(__aarch64__) || defined(_M_ARM64)
        if (is_q8_dot_supported(w_type, in_dim)) {
            StaticArena::Scope scope(scratch);
            const uint32_t nb = in_dim / QK8_0;
            const bool need_ds = (w_type == TensorType::Q4_K || w_type == TensorType::Q5_K || w_type == TensorType::Q4_1 || w_type == TensorType::Q5_1);
            BlockQ8_0* x_q8 = scratch.alloc_array<BlockQ8_0>(nb);
            float* x_d = scratch.alloc_array<float>(nb);
            float* x_ds = need_ds ? scratch.alloc_array<float>(nb) : nullptr;
            if (x_q8 && x_d && (!need_ds || x_ds)) {
                quantize_row_q8_0_neon(x, x_q8, x_d, in_dim, x_ds);
                const size_t row_bytes = tensor_row_bytes(w_type, in_dim);
                const auto* base = static_cast<const uint8_t*>(w_data);

                struct MatvecCtx {
                    TensorType w_type;
                    const uint8_t* base;
                    size_t row_bytes;
                    const BlockQ8_0* x_q8;
                    const float* x_d;
                    const float* x_ds;
                    float* y;
                    uint32_t nb;
                    bool use_dp;
                } ctx {w_type, base, row_bytes, x_q8, x_d, x_ds, y, nb, use_dotprod_};

                auto task_fn = +[](void* raw, uint32_t r0, uint32_t r1) {
                    const auto& c = *static_cast<const MatvecCtx*>(raw);
                    uint32_t r = r0;
                    if (c.w_type == TensorType::Q4_0) {
                        for (; r + 3 < r1; r += 4) {
                            const auto* w0 = reinterpret_cast<const BlockQ4_0*>(c.base + static_cast<size_t>(r + 0) * c.row_bytes);
                            const auto* w1 = reinterpret_cast<const BlockQ4_0*>(c.base + static_cast<size_t>(r + 1) * c.row_bytes);
                            const auto* w2 = reinterpret_cast<const BlockQ4_0*>(c.base + static_cast<size_t>(r + 2) * c.row_bytes);
                            const auto* w3 = reinterpret_cast<const BlockQ4_0*>(c.base + static_cast<size_t>(r + 3) * c.row_bytes);
                            if (c.use_dp) dot_q4_0_q8_0_4r_dp(w0, w1, w2, w3, c.x_q8, c.x_d, c.nb, c.y[r], c.y[r + 1], c.y[r + 2], c.y[r + 3]);
                            else          dot_q4_0_q8_0_4r_neon(w0, w1, w2, w3, c.x_q8, c.x_d, c.nb, c.y[r], c.y[r + 1], c.y[r + 2], c.y[r + 3]);
                        }
                        for (; r + 1 < r1; r += 2) {
                            const auto* row0 = reinterpret_cast<const BlockQ4_0*>(c.base + static_cast<size_t>(r) * c.row_bytes);
                            const auto* row1 = reinterpret_cast<const BlockQ4_0*>(c.base + static_cast<size_t>(r + 1) * c.row_bytes);
                            if (c.use_dp) dot_q4_0_q8_0_2r_dp(row0, row1, c.x_q8, c.x_d, c.nb, c.y[r], c.y[r + 1]);
                            else          dot_q4_0_q8_0_2r_neon(row0, row1, c.x_q8, c.x_d, c.nb, c.y[r], c.y[r + 1]);
                        }
                        if (r < r1) {
                            const auto* row = reinterpret_cast<const BlockQ4_0*>(c.base + static_cast<size_t>(r) * c.row_bytes);
                            c.y[r] = c.use_dp
                                ? dot_q4_0_q8_0_1r_dp(row, c.x_q8, c.x_d, c.nb)
                                : dot_q4_0_q8_0_neon(row, c.x_q8, c.x_d, c.nb);
                        }
                    } else if (c.w_type == TensorType::Q4_K) {
                        const uint32_t nb256 = c.nb / 8;
                        if (c.use_dp) {
                            for (; r + 3 < r1; r += 4) {
                                const auto* w0 = reinterpret_cast<const BlockQ4_K*>(c.base + static_cast<size_t>(r + 0) * c.row_bytes);
                                const auto* w1 = reinterpret_cast<const BlockQ4_K*>(c.base + static_cast<size_t>(r + 1) * c.row_bytes);
                                const auto* w2 = reinterpret_cast<const BlockQ4_K*>(c.base + static_cast<size_t>(r + 2) * c.row_bytes);
                                const auto* w3 = reinterpret_cast<const BlockQ4_K*>(c.base + static_cast<size_t>(r + 3) * c.row_bytes);
                                dot_q4_k_q8_0_4r_dp(w0, w1, w2, w3, c.x_q8, c.x_d, c.x_ds, nb256, c.y[r], c.y[r + 1], c.y[r + 2], c.y[r + 3]);
                            }
                        }
                        for (; r + 1 < r1; r += 2) {
                            const auto* row0 = reinterpret_cast<const BlockQ4_K*>(c.base + static_cast<size_t>(r) * c.row_bytes);
                            const auto* row1 = reinterpret_cast<const BlockQ4_K*>(c.base + static_cast<size_t>(r + 1) * c.row_bytes);
                            if (c.use_dp) dot_q4_k_q8_0_2r_dp(row0, row1, c.x_q8, c.x_d, c.x_ds, nb256, c.y[r], c.y[r + 1]);
                            else          dot_q4_k_q8_0_2r_neon(row0, row1, c.x_q8, c.x_d, c.x_ds, nb256, c.y[r], c.y[r + 1]);
                        }
                        if (r < r1) {
                            const auto* row = reinterpret_cast<const BlockQ4_K*>(c.base + static_cast<size_t>(r) * c.row_bytes);
                            c.y[r] = c.use_dp
                                ? dot_q4_k_q8_0_1r_dp(row, c.x_q8, c.x_d, c.x_ds, nb256)
                                : dot_q4_k_q8_0_neon(row, c.x_q8, c.x_d, c.x_ds, nb256);
                        }
                    } else if (c.w_type == TensorType::Q6_K) {
                        const uint32_t nb256 = c.nb / 8;
                        if (c.use_dp) {
                            for (; r + 3 < r1; r += 4) {
                                const auto* w0 = reinterpret_cast<const BlockQ6_K*>(c.base + static_cast<size_t>(r + 0) * c.row_bytes);
                                const auto* w1 = reinterpret_cast<const BlockQ6_K*>(c.base + static_cast<size_t>(r + 1) * c.row_bytes);
                                const auto* w2 = reinterpret_cast<const BlockQ6_K*>(c.base + static_cast<size_t>(r + 2) * c.row_bytes);
                                const auto* w3 = reinterpret_cast<const BlockQ6_K*>(c.base + static_cast<size_t>(r + 3) * c.row_bytes);
                                dot_q6_k_q8_0_4r_dp(w0, w1, w2, w3, c.x_q8, c.x_d, nb256, c.y[r], c.y[r + 1], c.y[r + 2], c.y[r + 3]);
                            }
                        }
                        for (; r + 1 < r1; r += 2) {
                            const auto* row0 = reinterpret_cast<const BlockQ6_K*>(c.base + static_cast<size_t>(r) * c.row_bytes);
                            const auto* row1 = reinterpret_cast<const BlockQ6_K*>(c.base + static_cast<size_t>(r + 1) * c.row_bytes);
                            if (c.use_dp) dot_q6_k_q8_0_2r_dp(row0, row1, c.x_q8, c.x_d, nb256, c.y[r], c.y[r + 1]);
                            else          dot_q6_k_q8_0_2r_neon(row0, row1, c.x_q8, c.x_d, nb256, c.y[r], c.y[r + 1]);
                        }
                        if (r < r1) {
                            const auto* row = reinterpret_cast<const BlockQ6_K*>(c.base + static_cast<size_t>(r) * c.row_bytes);
                            c.y[r] = c.use_dp
                                ? dot_q6_k_q8_0_1r_dp(row, c.x_q8, c.x_d, nb256)
                                : dot_q6_k_q8_0_neon(row, c.x_q8, c.x_d, nb256);
                        }
                    } else if (c.w_type == TensorType::Q4_1) {
                        for (; r < r1; ++r) {
                            const auto* row = reinterpret_cast<const BlockQ4_1*>(c.base + static_cast<size_t>(r) * c.row_bytes);
                            c.y[r] = dot_q4_1_q8_0_neon(row, c.x_q8, c.x_d, c.x_ds, c.nb);
                        }
                    } else if (c.w_type == TensorType::Q5_0) {
                        for (; r < r1; ++r) {
                            const auto* row = reinterpret_cast<const BlockQ5_0*>(c.base + static_cast<size_t>(r) * c.row_bytes);
                            c.y[r] = dot_q5_0_q8_0_neon(row, c.x_q8, c.x_d, c.nb);
                        }
                    } else if (c.w_type == TensorType::Q5_1) {
                        for (; r < r1; ++r) {
                            const auto* row = reinterpret_cast<const BlockQ5_1*>(c.base + static_cast<size_t>(r) * c.row_bytes);
                            c.y[r] = dot_q5_1_q8_0_neon(row, c.x_q8, c.x_d, c.x_ds, c.nb);
                        }
                    } else if (c.w_type == TensorType::Q2_K) {
                        const uint32_t nb256 = c.nb / 8;
                        if (c.use_dp) {
                            for (; r + 1 < r1; r += 2) {
                                const auto* w0 = reinterpret_cast<const BlockQ2_K*>(c.base + static_cast<size_t>(r) * c.row_bytes);
                                const auto* w1 = reinterpret_cast<const BlockQ2_K*>(c.base + static_cast<size_t>(r + 1) * c.row_bytes);
                                dot_q2_k_q8_0_2r_dp(w0, w1, c.x_q8, c.x_d, nb256, c.y[r], c.y[r + 1]);
                            }
                        }
                        for (; r < r1; ++r) {
                            const auto* row = reinterpret_cast<const BlockQ2_K*>(c.base + static_cast<size_t>(r) * c.row_bytes);
                            c.y[r] = c.use_dp ? dot_q2_k_q8_0_1r_dp(row, c.x_q8, c.x_d, nb256)
                                              : dot_q2_k_q8_0_neon(row, c.x_q8, c.x_d, nb256);
                        }
                    } else if (c.w_type == TensorType::Q3_K) {
                        const uint32_t nb256 = c.nb / 8;
                        if (c.use_dp) {
                            for (; r + 1 < r1; r += 2) {
                                const auto* w0 = reinterpret_cast<const BlockQ3_K*>(c.base + static_cast<size_t>(r) * c.row_bytes);
                                const auto* w1 = reinterpret_cast<const BlockQ3_K*>(c.base + static_cast<size_t>(r + 1) * c.row_bytes);
                                dot_q3_k_q8_0_2r_dp(w0, w1, c.x_q8, c.x_d, nb256, c.y[r], c.y[r + 1]);
                            }
                        }
                        for (; r < r1; ++r) {
                            const auto* row = reinterpret_cast<const BlockQ3_K*>(c.base + static_cast<size_t>(r) * c.row_bytes);
                            c.y[r] = c.use_dp ? dot_q3_k_q8_0_1r_dp(row, c.x_q8, c.x_d, nb256)
                                              : dot_q3_k_q8_0_neon(row, c.x_q8, c.x_d, nb256);
                        }
                    } else if (c.w_type == TensorType::Q5_K) {
                        const uint32_t nb256 = c.nb / 8;
                        for (; r < r1; ++r) {
                            const auto* row = reinterpret_cast<const BlockQ5_K*>(c.base + static_cast<size_t>(r) * c.row_bytes);
                            c.y[r] = dot_q5_k_q8_0_neon(row, c.x_q8, c.x_d, c.x_ds, nb256);
                        }
                    } else if (c.w_type == TensorType::IQ4_NL || c.w_type == TensorType::IQ4_XS) {
                        for (; r + 1 < r1; r += 2) {
                            dot_any_q8_row_2r(c.w_type, c.base + static_cast<size_t>(r) * c.row_bytes,
                                              c.base + static_cast<size_t>(r + 1) * c.row_bytes,
                                              c.x_q8, c.x_d, c.x_ds, c.nb, c.use_dp, c.y[r], c.y[r + 1]);
                        }
                        if (r < r1) {
                            c.y[r] = dot_any_q8_row_1r(c.w_type, c.base + static_cast<size_t>(r) * c.row_bytes,
                                                       c.x_q8, c.x_d, c.x_ds, c.nb, c.use_dp);
                        }
                    } else {
                        for (; r + 3 < r1; r += 4) {
                            const auto* w0 = reinterpret_cast<const BlockQ8_0*>(c.base + static_cast<size_t>(r + 0) * c.row_bytes);
                            const auto* w1 = reinterpret_cast<const BlockQ8_0*>(c.base + static_cast<size_t>(r + 1) * c.row_bytes);
                            const auto* w2 = reinterpret_cast<const BlockQ8_0*>(c.base + static_cast<size_t>(r + 2) * c.row_bytes);
                            const auto* w3 = reinterpret_cast<const BlockQ8_0*>(c.base + static_cast<size_t>(r + 3) * c.row_bytes);
                            if (c.use_dp) dot_q8_0_q8_0_4r_dp(w0, w1, w2, w3, c.x_q8, c.x_d, c.nb, c.y[r], c.y[r + 1], c.y[r + 2], c.y[r + 3]);
                            else          dot_q8_0_q8_0_4r_neon(w0, w1, w2, w3, c.x_q8, c.x_d, c.nb, c.y[r], c.y[r + 1], c.y[r + 2], c.y[r + 3]);
                        }
                        for (; r + 1 < r1; r += 2) {
                            const auto* row0 = reinterpret_cast<const BlockQ8_0*>(c.base + static_cast<size_t>(r) * c.row_bytes);
                            const auto* row1 = reinterpret_cast<const BlockQ8_0*>(c.base + static_cast<size_t>(r + 1) * c.row_bytes);
                            if (c.use_dp) dot_q8_0_q8_0_2r_dp(row0, row1, c.x_q8, c.x_d, c.nb, c.y[r], c.y[r + 1]);
                            else          dot_q8_0_q8_0_2r_neon(row0, row1, c.x_q8, c.x_d, c.nb, c.y[r], c.y[r + 1]);
                        }
                        if (r < r1) {
                            const auto* row = reinterpret_cast<const BlockQ8_0*>(c.base + static_cast<size_t>(r) * c.row_bytes);
                            c.y[r] = c.use_dp
                                ? dot_q8_0_q8_0_1r_dp(row, c.x_q8, c.x_d, c.nb)
                                : dot_q8_0_q8_0_neon(row, c.x_q8, c.x_d, c.nb);
                        }
                    }
                };
                if (num_threads_ <= 1 || out_dim < 256) {
                    task_fn(&ctx, 0, out_dim);
                } else {
                    const uint32_t tile = std::max(64u, (out_dim / (num_threads_ * 16u)) & ~3u);
                    pool_.parallel_for(out_dim, tile, task_fn, &ctx);
                }
                return;
            }
        }
        if (w_type == TensorType::BF16 || w_type == TensorType::F16 || w_type == TensorType::F32) {
            const size_t row_bytes = tensor_row_bytes(w_type, in_dim);
            struct FloatMatvecCtx {
                TensorType w_type;
                const uint8_t* base;
                size_t row_bytes;
                const float* x;
                float* y;
                uint32_t in_dim;
                bool use_fp16hw;
            } ctx {w_type, static_cast<const uint8_t*>(w_data), row_bytes, x, y, in_dim, use_bf16_fp16_};
            auto task_fn = +[](void* raw, uint32_t r0, uint32_t r1) {
                const auto& c = *static_cast<const FloatMatvecCtx*>(raw);
                if (c.w_type == TensorType::BF16) {
                    for (uint32_t r = r0; r < r1; ++r) {
                        c.y[r] = dot_bf16_f32_neon(reinterpret_cast<const uint16_t*>(c.base + static_cast<size_t>(r) * c.row_bytes), c.x, c.in_dim);
                    }
                } else if (c.w_type == TensorType::F16) {
                    if (c.use_fp16hw) {
                        for (uint32_t r = r0; r < r1; ++r) {
                            c.y[r] = dot_f16_f32_fp16hw(reinterpret_cast<const uint16_t*>(c.base + static_cast<size_t>(r) * c.row_bytes), c.x, c.in_dim);
                        }
                    } else {
                        for (uint32_t r = r0; r < r1; ++r) {
                            c.y[r] = dot_f16_f32_neon(reinterpret_cast<const uint16_t*>(c.base + static_cast<size_t>(r) * c.row_bytes), c.x, c.in_dim);
                        }
                    }
                } else {
                    for (uint32_t r = r0; r < r1; ++r) {
                        c.y[r] = dot_f32_f32_neon(reinterpret_cast<const float*>(c.base + static_cast<size_t>(r) * c.row_bytes), c.x, c.in_dim);
                    }
                }
            };
            if (num_threads_ <= 1 || out_dim < 256) {
                task_fn(&ctx, 0, out_dim);
            } else {
                pool_.parallel_for(out_dim, 64, task_fn, &ctx);
            }
            return;
        }
#endif
        ref_->matvec(w_type, w_data, x, y, out_dim, in_dim, scratch);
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
#if defined(__aarch64__) || defined(_M_ARM64)
        if (is_q8_dot_supported(w_type, in_dim)) {
            StaticArena::Scope scope(scratch);
            const uint32_t nb = in_dim / QK8_0;
            const bool need_ds = (w_type == TensorType::Q4_K || w_type == TensorType::Q5_K || w_type == TensorType::Q4_1 || w_type == TensorType::Q5_1);
            BlockQ8_0* x_q8 = scratch.alloc_array<BlockQ8_0>(nb);
            float* x_d = scratch.alloc_array<float>(nb);
            float* x_ds = need_ds ? scratch.alloc_array<float>(nb) : nullptr;
            if (x_q8 && x_d && (!need_ds || x_ds)) {
                quantize_row_q8_0_neon(x, x_q8, x_d, in_dim, x_ds);
                const size_t row_bytes = tensor_row_bytes(w_type, in_dim);
                struct PairCtx {
                    TensorType w_type;
                    const uint8_t* base_a;
                    const uint8_t* base_b;
                    size_t row_bytes;
                    const BlockQ8_0* x_q8;
                    const float* x_d;
                    const float* x_ds;
                    float* y_a;
                    float* y_b;
                    uint32_t out_a;
                    uint32_t nb;
                    bool use_dp;
                } ctx {
                    w_type,
                    static_cast<const uint8_t*>(w_a),
                    static_cast<const uint8_t*>(w_b),
                    row_bytes, x_q8, x_d, x_ds, y_a, y_b, out_a, nb, use_dotprod_
                };

                auto task_fn = +[](void* raw, uint32_t g0, uint32_t g1) {
                    const auto& c = *static_cast<const PairCtx*>(raw);
                    auto do_mat = [&](const uint8_t* base, float* y, uint32_t r0, uint32_t r1) {
                        uint32_t r = r0;
                        if (c.w_type == TensorType::Q4_0) {
                            for (; r + 3 < r1; r += 4) {
                                const auto* w0 = reinterpret_cast<const BlockQ4_0*>(base + static_cast<size_t>(r + 0) * c.row_bytes);
                                const auto* w1 = reinterpret_cast<const BlockQ4_0*>(base + static_cast<size_t>(r + 1) * c.row_bytes);
                                const auto* w2 = reinterpret_cast<const BlockQ4_0*>(base + static_cast<size_t>(r + 2) * c.row_bytes);
                                const auto* w3 = reinterpret_cast<const BlockQ4_0*>(base + static_cast<size_t>(r + 3) * c.row_bytes);
                                if (c.use_dp) dot_q4_0_q8_0_4r_dp(w0, w1, w2, w3, c.x_q8, c.x_d, c.nb, y[r], y[r + 1], y[r + 2], y[r + 3]);
                                else          dot_q4_0_q8_0_4r_neon(w0, w1, w2, w3, c.x_q8, c.x_d, c.nb, y[r], y[r + 1], y[r + 2], y[r + 3]);
                            }
                            for (; r + 1 < r1; r += 2) {
                                const auto* w0 = reinterpret_cast<const BlockQ4_0*>(base + static_cast<size_t>(r + 0) * c.row_bytes);
                                const auto* w1 = reinterpret_cast<const BlockQ4_0*>(base + static_cast<size_t>(r + 1) * c.row_bytes);
                                if (c.use_dp) dot_q4_0_q8_0_2r_dp(w0, w1, c.x_q8, c.x_d, c.nb, y[r], y[r + 1]);
                                else          dot_q4_0_q8_0_2r_neon(w0, w1, c.x_q8, c.x_d, c.nb, y[r], y[r + 1]);
                            }
                            if (r < r1) {
                                const auto* row = reinterpret_cast<const BlockQ4_0*>(base + static_cast<size_t>(r) * c.row_bytes);
                                y[r] = c.use_dp ? dot_q4_0_q8_0_1r_dp(row, c.x_q8, c.x_d, c.nb) : dot_q4_0_q8_0_neon(row, c.x_q8, c.x_d, c.nb);
                            }
                        } else if (c.w_type == TensorType::Q4_K) {
                            const uint32_t nb256 = c.nb / 8;
                            if (c.use_dp) {
                                for (; r + 3 < r1; r += 4) {
                                    const auto* w0 = reinterpret_cast<const BlockQ4_K*>(base + static_cast<size_t>(r + 0) * c.row_bytes);
                                    const auto* w1 = reinterpret_cast<const BlockQ4_K*>(base + static_cast<size_t>(r + 1) * c.row_bytes);
                                    const auto* w2 = reinterpret_cast<const BlockQ4_K*>(base + static_cast<size_t>(r + 2) * c.row_bytes);
                                    const auto* w3 = reinterpret_cast<const BlockQ4_K*>(base + static_cast<size_t>(r + 3) * c.row_bytes);
                                    dot_q4_k_q8_0_4r_dp(w0, w1, w2, w3, c.x_q8, c.x_d, c.x_ds, nb256, y[r], y[r + 1], y[r + 2], y[r + 3]);
                                }
                            }
                            for (; r + 1 < r1; r += 2) {
                                const auto* w0 = reinterpret_cast<const BlockQ4_K*>(base + static_cast<size_t>(r + 0) * c.row_bytes);
                                const auto* w1 = reinterpret_cast<const BlockQ4_K*>(base + static_cast<size_t>(r + 1) * c.row_bytes);
                                if (c.use_dp) dot_q4_k_q8_0_2r_dp(w0, w1, c.x_q8, c.x_d, c.x_ds, nb256, y[r], y[r + 1]);
                                else          dot_q4_k_q8_0_2r_neon(w0, w1, c.x_q8, c.x_d, c.x_ds, nb256, y[r], y[r + 1]);
                            }
                            if (r < r1) {
                                const auto* row = reinterpret_cast<const BlockQ4_K*>(base + static_cast<size_t>(r) * c.row_bytes);
                                y[r] = c.use_dp ? dot_q4_k_q8_0_1r_dp(row, c.x_q8, c.x_d, c.x_ds, nb256) : dot_q4_k_q8_0_neon(row, c.x_q8, c.x_d, c.x_ds, nb256);
                            }
                        } else if (c.w_type == TensorType::Q6_K) {
                            const uint32_t nb256 = c.nb / 8;
                            if (c.use_dp) {
                                for (; r + 3 < r1; r += 4) {
                                    const auto* w0 = reinterpret_cast<const BlockQ6_K*>(base + static_cast<size_t>(r + 0) * c.row_bytes);
                                    const auto* w1 = reinterpret_cast<const BlockQ6_K*>(base + static_cast<size_t>(r + 1) * c.row_bytes);
                                    const auto* w2 = reinterpret_cast<const BlockQ6_K*>(base + static_cast<size_t>(r + 2) * c.row_bytes);
                                    const auto* w3 = reinterpret_cast<const BlockQ6_K*>(base + static_cast<size_t>(r + 3) * c.row_bytes);
                                    dot_q6_k_q8_0_4r_dp(w0, w1, w2, w3, c.x_q8, c.x_d, nb256, y[r], y[r + 1], y[r + 2], y[r + 3]);
                                }
                            }
                            for (; r + 1 < r1; r += 2) {
                                const auto* w0 = reinterpret_cast<const BlockQ6_K*>(base + static_cast<size_t>(r + 0) * c.row_bytes);
                                const auto* w1 = reinterpret_cast<const BlockQ6_K*>(base + static_cast<size_t>(r + 1) * c.row_bytes);
                                if (c.use_dp) dot_q6_k_q8_0_2r_dp(w0, w1, c.x_q8, c.x_d, nb256, y[r], y[r + 1]);
                                else          dot_q6_k_q8_0_2r_neon(w0, w1, c.x_q8, c.x_d, nb256, y[r], y[r + 1]);
                            }
                            if (r < r1) {
                                const auto* row = reinterpret_cast<const BlockQ6_K*>(base + static_cast<size_t>(r) * c.row_bytes);
                                y[r] = c.use_dp ? dot_q6_k_q8_0_1r_dp(row, c.x_q8, c.x_d, nb256) : dot_q6_k_q8_0_neon(row, c.x_q8, c.x_d, nb256);
                            }
                        } else if (c.w_type == TensorType::Q4_1) {
                            for (; r < r1; ++r) {
                                const auto* row = reinterpret_cast<const BlockQ4_1*>(base + static_cast<size_t>(r) * c.row_bytes);
                                y[r] = dot_q4_1_q8_0_neon(row, c.x_q8, c.x_d, c.x_ds, c.nb);
                            }
                        } else if (c.w_type == TensorType::Q5_0) {
                            for (; r < r1; ++r) {
                                const auto* row = reinterpret_cast<const BlockQ5_0*>(base + static_cast<size_t>(r) * c.row_bytes);
                                y[r] = dot_q5_0_q8_0_neon(row, c.x_q8, c.x_d, c.nb);
                            }
                        } else if (c.w_type == TensorType::Q5_1) {
                            for (; r < r1; ++r) {
                                const auto* row = reinterpret_cast<const BlockQ5_1*>(base + static_cast<size_t>(r) * c.row_bytes);
                                y[r] = dot_q5_1_q8_0_neon(row, c.x_q8, c.x_d, c.x_ds, c.nb);
                            }
                        } else if (c.w_type == TensorType::Q2_K) {
                            const uint32_t nb256 = c.nb / 8;
                            if (c.use_dp) {
                                for (; r + 1 < r1; r += 2) {
                                    const auto* w0 = reinterpret_cast<const BlockQ2_K*>(base + static_cast<size_t>(r) * c.row_bytes);
                                    const auto* w1 = reinterpret_cast<const BlockQ2_K*>(base + static_cast<size_t>(r + 1) * c.row_bytes);
                                    dot_q2_k_q8_0_2r_dp(w0, w1, c.x_q8, c.x_d, nb256, y[r], y[r + 1]);
                                }
                            }
                            for (; r < r1; ++r) {
                                const auto* row = reinterpret_cast<const BlockQ2_K*>(base + static_cast<size_t>(r) * c.row_bytes);
                                y[r] = c.use_dp ? dot_q2_k_q8_0_1r_dp(row, c.x_q8, c.x_d, nb256)
                                                : dot_q2_k_q8_0_neon(row, c.x_q8, c.x_d, nb256);
                            }
                        } else if (c.w_type == TensorType::Q3_K) {
                            const uint32_t nb256 = c.nb / 8;
                            if (c.use_dp) {
                                for (; r + 1 < r1; r += 2) {
                                    const auto* w0 = reinterpret_cast<const BlockQ3_K*>(base + static_cast<size_t>(r) * c.row_bytes);
                                    const auto* w1 = reinterpret_cast<const BlockQ3_K*>(base + static_cast<size_t>(r + 1) * c.row_bytes);
                                    dot_q3_k_q8_0_2r_dp(w0, w1, c.x_q8, c.x_d, nb256, y[r], y[r + 1]);
                                }
                            }
                            for (; r < r1; ++r) {
                                const auto* row = reinterpret_cast<const BlockQ3_K*>(base + static_cast<size_t>(r) * c.row_bytes);
                                y[r] = c.use_dp ? dot_q3_k_q8_0_1r_dp(row, c.x_q8, c.x_d, nb256)
                                                : dot_q3_k_q8_0_neon(row, c.x_q8, c.x_d, nb256);
                            }
                        } else if (c.w_type == TensorType::Q5_K) {
                            const uint32_t nb256 = c.nb / 8;
                            for (; r < r1; ++r) {
                                const auto* row = reinterpret_cast<const BlockQ5_K*>(base + static_cast<size_t>(r) * c.row_bytes);
                                y[r] = dot_q5_k_q8_0_neon(row, c.x_q8, c.x_d, c.x_ds, nb256);
                            }
                        } else if (c.w_type == TensorType::IQ4_NL || c.w_type == TensorType::IQ4_XS) {
                            for (; r + 1 < r1; r += 2) {
                                dot_any_q8_row_2r(c.w_type, base + static_cast<size_t>(r) * c.row_bytes,
                                                  base + static_cast<size_t>(r + 1) * c.row_bytes,
                                                  c.x_q8, c.x_d, c.x_ds, c.nb, c.use_dp, y[r], y[r + 1]);
                            }
                            if (r < r1) {
                                y[r] = dot_any_q8_row_1r(c.w_type, base + static_cast<size_t>(r) * c.row_bytes,
                                                         c.x_q8, c.x_d, c.x_ds, c.nb, c.use_dp);
                            }
                        } else {
                            for (; r + 3 < r1; r += 4) {
                                const auto* w0 = reinterpret_cast<const BlockQ8_0*>(base + static_cast<size_t>(r + 0) * c.row_bytes);
                                const auto* w1 = reinterpret_cast<const BlockQ8_0*>(base + static_cast<size_t>(r + 1) * c.row_bytes);
                                const auto* w2 = reinterpret_cast<const BlockQ8_0*>(base + static_cast<size_t>(r + 2) * c.row_bytes);
                                const auto* w3 = reinterpret_cast<const BlockQ8_0*>(base + static_cast<size_t>(r + 3) * c.row_bytes);
                                if (c.use_dp) dot_q8_0_q8_0_4r_dp(w0, w1, w2, w3, c.x_q8, c.x_d, c.nb, y[r], y[r + 1], y[r + 2], y[r + 3]);
                                else          dot_q8_0_q8_0_4r_neon(w0, w1, w2, w3, c.x_q8, c.x_d, c.nb, y[r], y[r + 1], y[r + 2], y[r + 3]);
                            }
                            for (; r + 1 < r1; r += 2) {
                                const auto* w0 = reinterpret_cast<const BlockQ8_0*>(base + static_cast<size_t>(r + 0) * c.row_bytes);
                                const auto* w1 = reinterpret_cast<const BlockQ8_0*>(base + static_cast<size_t>(r + 1) * c.row_bytes);
                                if (c.use_dp) dot_q8_0_q8_0_2r_dp(w0, w1, c.x_q8, c.x_d, c.nb, y[r], y[r + 1]);
                                else          dot_q8_0_q8_0_2r_neon(w0, w1, c.x_q8, c.x_d, c.nb, y[r], y[r + 1]);
                            }
                            if (r < r1) {
                                const auto* row = reinterpret_cast<const BlockQ8_0*>(base + static_cast<size_t>(r) * c.row_bytes);
                                y[r] = c.use_dp ? dot_q8_0_q8_0_1r_dp(row, c.x_q8, c.x_d, c.nb) : dot_q8_0_q8_0_neon(row, c.x_q8, c.x_d, c.nb);
                            }
                        }
                    };
                    if (g0 < c.out_a) do_mat(c.base_a, c.y_a, g0, std::min(g1, c.out_a));
                    if (g1 > c.out_a) do_mat(c.base_b, c.y_b, g0 > c.out_a ? (g0 - c.out_a) : 0u, g1 - c.out_a);
                };

                const uint32_t total = out_a + out_b;
                if (num_threads_ <= 1 || total < 256) {
                    task_fn(&ctx, 0, total);
                } else {
                    const uint32_t tile = std::max(64u, (total / (num_threads_ * 16u)) & ~3u);
                    pool_.parallel_for(total, tile, task_fn, &ctx);
                }
                return;
            }
        }
#endif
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
        if (num_rows == 0) return;
#if defined(__aarch64__) || defined(_M_ARM64)
        if (is_q8_dot_supported(w_type, in_dim)) {
            StaticArena::Scope scope(scratch);
            const uint32_t nb = in_dim / QK8_0;
            const bool need_ds = (w_type == TensorType::Q4_K || w_type == TensorType::Q5_K || w_type == TensorType::Q4_1 || w_type == TensorType::Q5_1);
            BlockQ8_0* x_q8 = scratch.alloc_array<BlockQ8_0>(nb);
            float* x_d = scratch.alloc_array<float>(nb);
            float* x_ds = need_ds ? scratch.alloc_array<float>(nb) : nullptr;
            if (x_q8 && x_d && (!need_ds || x_ds)) {
                quantize_row_q8_0_neon(x, x_q8, x_d, in_dim, x_ds);
                const size_t row_bytes = tensor_row_bytes(w_type, in_dim);
                struct SparseCtx {
                    TensorType w_type;
                    const uint8_t* base;
                    size_t row_bytes;
                    const BlockQ8_0* x_q8;
                    const float* x_d;
                    const float* x_ds;
                    float* y;
                    const uint32_t* row_ids;
                    uint32_t nb;
                    bool use_dp;
                } ctx {w_type, static_cast<const uint8_t*>(w_data), row_bytes, x_q8, x_d, x_ds, y_sparse_by_id, row_ids, nb, use_dotprod_};

                auto task_fn = +[](void* raw, uint32_t k0, uint32_t k1) {
                    const auto& c = *static_cast<const SparseCtx*>(raw);
                    uint32_t k = k0;
                    if (c.w_type == TensorType::Q4_0) {
                        for (; k + 3 < k1; k += 4) {
                            const uint32_t r0 = c.row_ids[k + 0], r1 = c.row_ids[k + 1], r2 = c.row_ids[k + 2], r3 = c.row_ids[k + 3];
                            const auto* w0 = reinterpret_cast<const BlockQ4_0*>(c.base + static_cast<size_t>(r0) * c.row_bytes);
                            const auto* w1 = reinterpret_cast<const BlockQ4_0*>(c.base + static_cast<size_t>(r1) * c.row_bytes);
                            const auto* w2 = reinterpret_cast<const BlockQ4_0*>(c.base + static_cast<size_t>(r2) * c.row_bytes);
                            const auto* w3 = reinterpret_cast<const BlockQ4_0*>(c.base + static_cast<size_t>(r3) * c.row_bytes);
                            if (c.use_dp) dot_q4_0_q8_0_4r_dp(w0, w1, w2, w3, c.x_q8, c.x_d, c.nb, c.y[r0], c.y[r1], c.y[r2], c.y[r3]);
                            else          dot_q4_0_q8_0_4r_neon(w0, w1, w2, w3, c.x_q8, c.x_d, c.nb, c.y[r0], c.y[r1], c.y[r2], c.y[r3]);
                        }
                        for (; k < k1; ++k) {
                            const uint32_t r = c.row_ids[k];
                            const auto* row = reinterpret_cast<const BlockQ4_0*>(c.base + static_cast<size_t>(r) * c.row_bytes);
                            c.y[r] = c.use_dp ? dot_q4_0_q8_0_1r_dp(row, c.x_q8, c.x_d, c.nb) : dot_q4_0_q8_0_neon(row, c.x_q8, c.x_d, c.nb);
                        }
                    } else if (c.w_type == TensorType::Q4_K) {
                        const uint32_t nb256 = c.nb / 8;
                        for (; k + 1 < k1; k += 2) {
                            const uint32_t r0 = c.row_ids[k + 0], r1 = c.row_ids[k + 1];
                            const auto* w0 = reinterpret_cast<const BlockQ4_K*>(c.base + static_cast<size_t>(r0) * c.row_bytes);
                            const auto* w1 = reinterpret_cast<const BlockQ4_K*>(c.base + static_cast<size_t>(r1) * c.row_bytes);
                            if (c.use_dp) dot_q4_k_q8_0_2r_dp(w0, w1, c.x_q8, c.x_d, c.x_ds, nb256, c.y[r0], c.y[r1]);
                            else          dot_q4_k_q8_0_2r_neon(w0, w1, c.x_q8, c.x_d, c.x_ds, nb256, c.y[r0], c.y[r1]);
                        }
                        if (k < k1) {
                            const uint32_t r = c.row_ids[k];
                            const auto* row = reinterpret_cast<const BlockQ4_K*>(c.base + static_cast<size_t>(r) * c.row_bytes);
                            c.y[r] = c.use_dp ? dot_q4_k_q8_0_1r_dp(row, c.x_q8, c.x_d, c.x_ds, nb256) : dot_q4_k_q8_0_neon(row, c.x_q8, c.x_d, c.x_ds, nb256);
                        }
                    } else if (c.w_type == TensorType::Q6_K) {
                        const uint32_t nb256 = c.nb / 8;
                        for (; k + 1 < k1; k += 2) {
                            const uint32_t r0 = c.row_ids[k + 0], r1 = c.row_ids[k + 1];
                            const auto* w0 = reinterpret_cast<const BlockQ6_K*>(c.base + static_cast<size_t>(r0) * c.row_bytes);
                            const auto* w1 = reinterpret_cast<const BlockQ6_K*>(c.base + static_cast<size_t>(r1) * c.row_bytes);
                            if (c.use_dp) dot_q6_k_q8_0_2r_dp(w0, w1, c.x_q8, c.x_d, nb256, c.y[r0], c.y[r1]);
                            else          dot_q6_k_q8_0_2r_neon(w0, w1, c.x_q8, c.x_d, nb256, c.y[r0], c.y[r1]);
                        }
                        if (k < k1) {
                            const uint32_t r = c.row_ids[k];
                            const auto* row = reinterpret_cast<const BlockQ6_K*>(c.base + static_cast<size_t>(r) * c.row_bytes);
                            c.y[r] = c.use_dp ? dot_q6_k_q8_0_1r_dp(row, c.x_q8, c.x_d, nb256) : dot_q6_k_q8_0_neon(row, c.x_q8, c.x_d, nb256);
                        }
                    } else if (c.w_type == TensorType::Q4_1) {
                        for (; k < k1; ++k) {
                            const uint32_t r = c.row_ids[k];
                            const auto* row = reinterpret_cast<const BlockQ4_1*>(c.base + static_cast<size_t>(r) * c.row_bytes);
                            c.y[r] = dot_q4_1_q8_0_neon(row, c.x_q8, c.x_d, c.x_ds, c.nb);
                        }
                    } else if (c.w_type == TensorType::Q5_0) {
                        for (; k < k1; ++k) {
                            const uint32_t r = c.row_ids[k];
                            const auto* row = reinterpret_cast<const BlockQ5_0*>(c.base + static_cast<size_t>(r) * c.row_bytes);
                            c.y[r] = dot_q5_0_q8_0_neon(row, c.x_q8, c.x_d, c.nb);
                        }
                    } else if (c.w_type == TensorType::Q5_1) {
                        for (; k < k1; ++k) {
                            const uint32_t r = c.row_ids[k];
                            const auto* row = reinterpret_cast<const BlockQ5_1*>(c.base + static_cast<size_t>(r) * c.row_bytes);
                            c.y[r] = dot_q5_1_q8_0_neon(row, c.x_q8, c.x_d, c.x_ds, c.nb);
                        }
                    } else if (c.w_type == TensorType::Q2_K) {
                        const uint32_t nb256 = c.nb / 8;
                        for (; k < k1; ++k) {
                            const uint32_t r = c.row_ids[k];
                            const auto* row = reinterpret_cast<const BlockQ2_K*>(c.base + static_cast<size_t>(r) * c.row_bytes);
                            c.y[r] = c.use_dp ? dot_q2_k_q8_0_1r_dp(row, c.x_q8, c.x_d, nb256)
                                              : dot_q2_k_q8_0_neon(row, c.x_q8, c.x_d, nb256);
                        }
                    } else if (c.w_type == TensorType::Q3_K) {
                        const uint32_t nb256 = c.nb / 8;
                        for (; k < k1; ++k) {
                            const uint32_t r = c.row_ids[k];
                            const auto* row = reinterpret_cast<const BlockQ3_K*>(c.base + static_cast<size_t>(r) * c.row_bytes);
                            c.y[r] = c.use_dp ? dot_q3_k_q8_0_1r_dp(row, c.x_q8, c.x_d, nb256)
                                              : dot_q3_k_q8_0_neon(row, c.x_q8, c.x_d, nb256);
                        }
                    } else if (c.w_type == TensorType::Q5_K) {
                        const uint32_t nb256 = c.nb / 8;
                        for (; k < k1; ++k) {
                            const uint32_t r = c.row_ids[k];
                            const auto* row = reinterpret_cast<const BlockQ5_K*>(c.base + static_cast<size_t>(r) * c.row_bytes);
                            c.y[r] = dot_q5_k_q8_0_neon(row, c.x_q8, c.x_d, c.x_ds, nb256);
                        }
                    } else if (c.w_type == TensorType::IQ4_NL || c.w_type == TensorType::IQ4_XS) {
                        for (; k < k1; ++k) {
                            const uint32_t r = c.row_ids[k];
                            c.y[r] = dot_any_q8_row_1r(c.w_type, c.base + static_cast<size_t>(r) * c.row_bytes,
                                                       c.x_q8, c.x_d, c.x_ds, c.nb, c.use_dp);
                        }
                    } else {
                        for (; k + 3 < k1; k += 4) {
                            const uint32_t r0 = c.row_ids[k + 0], r1 = c.row_ids[k + 1], r2 = c.row_ids[k + 2], r3 = c.row_ids[k + 3];
                            const auto* w0 = reinterpret_cast<const BlockQ8_0*>(c.base + static_cast<size_t>(r0) * c.row_bytes);
                            const auto* w1 = reinterpret_cast<const BlockQ8_0*>(c.base + static_cast<size_t>(r1) * c.row_bytes);
                            const auto* w2 = reinterpret_cast<const BlockQ8_0*>(c.base + static_cast<size_t>(r2) * c.row_bytes);
                            const auto* w3 = reinterpret_cast<const BlockQ8_0*>(c.base + static_cast<size_t>(r3) * c.row_bytes);
                            if (c.use_dp) dot_q8_0_q8_0_4r_dp(w0, w1, w2, w3, c.x_q8, c.x_d, c.nb, c.y[r0], c.y[r1], c.y[r2], c.y[r3]);
                            else          dot_q8_0_q8_0_4r_neon(w0, w1, w2, w3, c.x_q8, c.x_d, c.nb, c.y[r0], c.y[r1], c.y[r2], c.y[r3]);
                        }
                        for (; k < k1; ++k) {
                            const uint32_t r = c.row_ids[k];
                            const auto* row = reinterpret_cast<const BlockQ8_0*>(c.base + static_cast<size_t>(r) * c.row_bytes);
                            c.y[r] = c.use_dp ? dot_q8_0_q8_0_1r_dp(row, c.x_q8, c.x_d, c.nb) : dot_q8_0_q8_0_neon(row, c.x_q8, c.x_d, c.nb);
                        }
                    }
                };
                if (num_threads_ <= 1 || num_rows < 256) {
                    task_fn(&ctx, 0, num_rows);
                } else {
                    const uint32_t tile = std::max(64u, (num_rows / (num_threads_ * 8u)) & ~3u);
                    pool_.parallel_for(num_rows, tile, task_fn, &ctx);
                }
                return;
            }
        }
        if (w_type == TensorType::BF16 || w_type == TensorType::F16 || w_type == TensorType::F32) {
            const size_t row_bytes = tensor_row_bytes(w_type, in_dim);
            const auto* base = static_cast<const uint8_t*>(w_data);
            for (uint32_t k = 0; k < num_rows; ++k) {
                const uint32_t r = row_ids[k];
                const uint8_t* ptr = base + static_cast<size_t>(r) * row_bytes;
                if (w_type == TensorType::BF16) y_sparse_by_id[r] = dot_bf16_f32_neon(reinterpret_cast<const uint16_t*>(ptr), x, in_dim);
                else if (w_type == TensorType::F16) y_sparse_by_id[r] = use_bf16_fp16_
                    ? dot_f16_f32_fp16hw(reinterpret_cast<const uint16_t*>(ptr), x, in_dim)
                    : dot_f16_f32_neon(reinterpret_cast<const uint16_t*>(ptr), x, in_dim);
                else y_sparse_by_id[r] = dot_f32_f32_neon(reinterpret_cast<const float*>(ptr), x, in_dim);
            }
            return;
        }
#endif
        ComputeBackend::matvec_rows(w_type, w_data, x, y_sparse_by_id, row_ids, num_rows, in_dim, scratch);
    }

    bool matvec_moe_routed(
        const MoeRoutedDesc& d,
        const float* x,
        float* y_out,
        StaticArena& scratch
    ) override {
#if defined(__aarch64__) || defined(_M_ARM64)
        if (d.top_k == 0 || d.e_ffn == 0 || d.hidden_dim == 0 || !d.down_data) return false;
        const bool merged = (d.gate_up_data != nullptr);
        const TensorType gt = merged ? d.gate_up_type : d.gate_type;
        const TensorType ut = merged ? d.gate_up_type : d.up_type;
        if (!is_q8_dot_supported(gt, d.hidden_dim) ||
            !is_q8_dot_supported(ut, d.hidden_dim) ||
            !is_q8_dot_supported(d.down_type, d.e_ffn)) {
            return false;
        }
        StaticArena::Scope scope(scratch);
        const uint32_t nb_h = d.hidden_dim / QK8_0;
        const uint32_t nb_e = d.e_ffn / QK8_0;
        const bool need_ds_x = (gt == TensorType::Q4_K || gt == TensorType::Q5_K || gt == TensorType::Q4_1 || gt == TensorType::Q5_1 ||
                                ut == TensorType::Q4_K || ut == TensorType::Q5_K || ut == TensorType::Q4_1 || ut == TensorType::Q5_1);
        const bool need_ds_a = (d.down_type == TensorType::Q4_K || d.down_type == TensorType::Q5_K || d.down_type == TensorType::Q4_1 || d.down_type == TensorType::Q5_1);

        BlockQ8_0* x_q8  = scratch.alloc_array<BlockQ8_0>(nb_h);
        float* x_d       = scratch.alloc_array<float>(nb_h);
        float* x_ds      = need_ds_x ? scratch.alloc_array<float>(nb_h) : nullptr;
        float* act_f32   = scratch.alloc_array<float>(static_cast<size_t>(d.top_k) * d.e_ffn);
        BlockQ8_0* a_q8  = scratch.alloc_array<BlockQ8_0>(static_cast<size_t>(d.top_k) * nb_e);
        float* a_d       = scratch.alloc_array<float>(static_cast<size_t>(d.top_k) * nb_e);
        float* a_ds      = need_ds_a ? scratch.alloc_array<float>(static_cast<size_t>(d.top_k) * nb_e) : nullptr;
        if (!x_q8 || !x_d || (need_ds_x && !x_ds) || !act_f32 || !a_q8 || !a_d || (need_ds_a && !a_ds)) {
            return false;
        }

        // Quantize shared input x ONCE across all top_k experts
        quantize_row_q8_0_neon(x, x_q8, x_d, d.hidden_dim, x_ds);

        // Stage 1: Single parallel_for over all (top_k * e_ffn) fused Gate+Up+SwiGLU rows
        struct Stage1Ctx {
            const MoeRoutedDesc* d;
            TensorType gt, ut;
            bool merged;
            size_t g_rb, u_rb;
            const BlockQ8_0* x_q8;
            const float* x_d;
            const float* x_ds;
            float* act_f32;
            uint32_t nb_h;
            bool use_dp;
        } s1 {
            &d, gt, ut, merged,
            tensor_row_bytes(gt, d.hidden_dim),
            tensor_row_bytes(ut, d.hidden_dim),
            x_q8, x_d, x_ds, act_f32, nb_h, use_dotprod_
        };

        auto fn1 = +[](void* raw, uint32_t j0, uint32_t j1) {
            const auto& c = *static_cast<const Stage1Ctx*>(raw);
            const uint32_t e_ffn = c.d->e_ffn;
            uint32_t j = j0;
            while (j < j1) {
                const uint32_t k = j / e_ffn;
                const uint32_t r_start = j - k * e_ffn;
                const uint32_t r_end = std::min(e_ffn, r_start + (j1 - j));
                const uint32_t eid = c.d->expert_ids[k];
                const uint8_t* bg = c.merged
                    ? (static_cast<const uint8_t*>(c.d->gate_up_data) + static_cast<size_t>(eid) * c.d->gate_up_exp_stride)
                    : (static_cast<const uint8_t*>(c.d->gate_data)    + static_cast<size_t>(eid) * c.d->gate_exp_stride);
                const uint8_t* bu = c.merged
                    ? (bg + static_cast<size_t>(e_ffn) * c.u_rb)
                    : (static_cast<const uint8_t*>(c.d->up_data)      + static_cast<size_t>(eid) * c.d->up_exp_stride);
                float* dst = c.act_f32 + static_cast<size_t>(k) * e_ffn;
                uint32_t r = r_start;
                for (; r + 3 < r_end; r += 4) {
                    float g0, g1, g2, g3, u0, u1, u2, u3;
                    dot_any_q8_row_4r(c.gt,
                        bg + static_cast<size_t>(r + 0) * c.g_rb, bg + static_cast<size_t>(r + 1) * c.g_rb,
                        bg + static_cast<size_t>(r + 2) * c.g_rb, bg + static_cast<size_t>(r + 3) * c.g_rb,
                        c.x_q8, c.x_d, c.x_ds, c.nb_h, c.use_dp, g0, g1, g2, g3);
                    dot_any_q8_row_4r(c.ut,
                        bu + static_cast<size_t>(r + 0) * c.u_rb, bu + static_cast<size_t>(r + 1) * c.u_rb,
                        bu + static_cast<size_t>(r + 2) * c.u_rb, bu + static_cast<size_t>(r + 3) * c.u_rb,
                        c.x_q8, c.x_d, c.x_ds, c.nb_h, c.use_dp, u0, u1, u2, u3);
                    const float g_arr[4] = {g0, g1, g2, g3};
                    const float u_arr[4] = {u0, u1, u2, u3};
                    const float32x4_t vg = vld1q_f32(g_arr);
                    const float32x4_t vu = vld1q_f32(u_arr);
                    vst1q_f32(dst + r, vmulq_f32(vmulq_f32(vg, fast_sigmoid_neon(vg)), vu));
                }
                for (; r + 1 < r_end; r += 2) {
                    float g0, g1, u0, u1;
                    dot_any_q8_row_2r(c.gt, bg + static_cast<size_t>(r) * c.g_rb, bg + static_cast<size_t>(r + 1) * c.g_rb,
                                      c.x_q8, c.x_d, c.x_ds, c.nb_h, c.use_dp, g0, g1);
                    dot_any_q8_row_2r(c.ut, bu + static_cast<size_t>(r) * c.u_rb, bu + static_cast<size_t>(r + 1) * c.u_rb,
                                      c.x_q8, c.x_d, c.x_ds, c.nb_h, c.use_dp, u0, u1);
                    dst[r]     = (g0 / (1.0f + std::exp(-g0))) * u0;
                    dst[r + 1] = (g1 / (1.0f + std::exp(-g1))) * u1;
                }
                if (r < r_end) {
                    const float g = dot_any_q8_row_1r(c.gt, bg + static_cast<size_t>(r) * c.g_rb, c.x_q8, c.x_d, c.x_ds, c.nb_h, c.use_dp);
                    const float u = dot_any_q8_row_1r(c.ut, bu + static_cast<size_t>(r) * c.u_rb, c.x_q8, c.x_d, c.x_ds, c.nb_h, c.use_dp);
                    dst[r] = (g / (1.0f + std::exp(-g))) * u;
                }
                j += (r_end - r_start);
            }
        };

        const uint32_t total_gu = d.top_k * d.e_ffn;
        if (num_threads_ <= 1 || total_gu < 128) {
            fn1(&s1, 0, total_gu);
        } else {
            const uint32_t tile = std::max<uint32_t>(64u, (total_gu / (num_threads_ * 4u)) & ~3u);
            pool_.parallel_for(total_gu, tile, fn1, &s1);
        }

        // Quantize all top_k SwiGLU activations into L1-resident Q8_0 (~4 KB total!)
        for (uint32_t k = 0; k < d.top_k; ++k) {
            quantize_row_q8_0_neon(
                act_f32 + static_cast<size_t>(k) * d.e_ffn,
                a_q8    + static_cast<size_t>(k) * nb_e,
                a_d     + static_cast<size_t>(k) * nb_e,
                d.e_ffn,
                a_ds ? (a_ds + static_cast<size_t>(k) * nb_e) : nullptr
            );
        }

        // Stage 2: Single parallel_for over hidden_dim tiles with EXPERT-OUTER sequential 4-row streaming!
        // Prevents TLB/prefetcher thrashing across 8 experts separated by tens of MB in 35B MoE files.
        struct Stage2Ctx {
            const MoeRoutedDesc* d;
            size_t dn_rb;
            const BlockQ8_0* a_q8;
            const float* a_d;
            const float* a_ds;
            float* y_out;
            uint32_t nb_e;
            bool use_dp;
        } s2 {
            &d, tensor_row_bytes(d.down_type, d.e_ffn), a_q8, a_d, a_ds, y_out, nb_e, use_dotprod_
        };

        auto fn2 = +[](void* raw, uint32_t r0, uint32_t r1) {
            const auto& c = *static_cast<const Stage2Ctx*>(raw);
            const auto* base = static_cast<const uint8_t*>(c.d->down_data);
            const TensorType dt = c.d->down_type;
            constexpr uint32_t kChunk = 128u;
            float acc[kChunk];
            for (uint32_t rb = r0; rb < r1; rb += kChunk) {
                const uint32_t cnt = std::min<uint32_t>(kChunk, r1 - rb);
                std::memset(acc, 0, cnt * sizeof(float));
                for (uint32_t k = 0; k < c.d->top_k; ++k) {
                    const uint8_t* bd = base + static_cast<size_t>(c.d->expert_ids[k]) * c.d->down_exp_stride;
                    const float w = c.d->expert_weights[k];
                    const BlockQ8_0* aq = c.a_q8 + static_cast<size_t>(k) * c.nb_e;
                    const float* ad     = c.a_d  + static_cast<size_t>(k) * c.nb_e;
                    const float* ads    = c.a_ds ? (c.a_ds + static_cast<size_t>(k) * c.nb_e) : nullptr;
                    uint32_t i = 0;
                    for (; i + 3 < cnt; i += 4) {
                        const uint32_t r = rb + i;
                        float o0, o1, o2, o3;
                        dot_any_q8_row_4r(dt,
                            bd + static_cast<size_t>(r + 0) * c.dn_rb, bd + static_cast<size_t>(r + 1) * c.dn_rb,
                            bd + static_cast<size_t>(r + 2) * c.dn_rb, bd + static_cast<size_t>(r + 3) * c.dn_rb,
                            aq, ad, ads, c.nb_e, c.use_dp, o0, o1, o2, o3);
                        acc[i + 0] += w * o0;
                        acc[i + 1] += w * o1;
                        acc[i + 2] += w * o2;
                        acc[i + 3] += w * o3;
                    }
                    for (; i + 1 < cnt; i += 2) {
                        const uint32_t r = rb + i;
                        float o0, o1;
                        dot_any_q8_row_2r(dt,
                            bd + static_cast<size_t>(r + 0) * c.dn_rb, bd + static_cast<size_t>(r + 1) * c.dn_rb,
                            aq, ad, ads, c.nb_e, c.use_dp, o0, o1);
                        acc[i + 0] += w * o0;
                        acc[i + 1] += w * o1;
                    }
                    if (i < cnt) {
                        acc[i] += w * dot_any_q8_row_1r(dt, bd + static_cast<size_t>(rb + i) * c.dn_rb, aq, ad, ads, c.nb_e, c.use_dp);
                    }
                }
                for (uint32_t i = 0; i < cnt; ++i) c.y_out[rb + i] += acc[i];
            }
        };

        if (num_threads_ <= 1 || d.hidden_dim < 128) {
            fn2(&s2, 0, d.hidden_dim);
        } else {
            const uint32_t tile = std::max<uint32_t>(64u, (d.hidden_dim / (num_threads_ * 4u)) & ~3u);
            pool_.parallel_for(d.hidden_dim, tile, fn2, &s2);
        }
        return true;
#else
        if (d.top_k == 0 || d.e_ffn == 0 || d.hidden_dim == 0 || !d.down_data) return false;
        const bool merged = (d.gate_up_data != nullptr);
        if (!merged && (!d.gate_data || !d.up_data)) return false;
        StaticArena::Scope scope(scratch);
        float* g_buf = scratch.alloc_array<float>(merged ? (2ULL * d.e_ffn) : d.e_ffn);
        float* u_buf = merged ? nullptr : scratch.alloc_array<float>(d.e_ffn);
        float* a_buf = scratch.alloc_array<float>(d.e_ffn);
        float* o_buf = scratch.alloc_array<float>(d.hidden_dim);
        if (!g_buf || (!merged && !u_buf) || !a_buf || !o_buf) return false;
        for (uint32_t k = 0; k < d.top_k; ++k) {
            const uint32_t eid = d.expert_ids[k];
            const float ew = d.expert_weights[k];
            if (merged) {
                const auto* bp = static_cast<const uint8_t*>(d.gate_up_data) + static_cast<size_t>(eid) * d.gate_up_exp_stride;
                ref_->matvec(d.gate_up_type, bp, x, g_buf, 2u * d.e_ffn, d.hidden_dim, scratch);
                ref_->swiglu(g_buf, g_buf + d.e_ffn, a_buf, d.e_ffn);
            } else {
                const auto* bg = static_cast<const uint8_t*>(d.gate_data) + static_cast<size_t>(eid) * d.gate_exp_stride;
                const auto* bu = static_cast<const uint8_t*>(d.up_data)   + static_cast<size_t>(eid) * d.up_exp_stride;
                ref_->matvec(d.gate_type, bg, x, g_buf, d.e_ffn, d.hidden_dim, scratch);
                ref_->matvec(d.up_type,   bu, x, u_buf, d.e_ffn, d.hidden_dim, scratch);
                ref_->swiglu(g_buf, u_buf, a_buf, d.e_ffn);
            }
            const auto* bd = static_cast<const uint8_t*>(d.down_data) + static_cast<size_t>(eid) * d.down_exp_stride;
            ref_->matvec(d.down_type, bd, a_buf, o_buf, d.hidden_dim, d.e_ffn, scratch);
            for (uint32_t i = 0; i < d.hidden_dim; ++i) y_out[i] += ew * o_buf[i];
        }
        return true;
#endif
    }

#include "arm_neon_matmul_and_attn.hpp"

private:
    uint32_t num_threads_ = 2;
    bool use_dotprod_ = false;
    bool use_bf16_fp16_ = false;
    PersistentSpinPool pool_;
    std::unique_ptr<ComputeBackend> ref_;
};

std::unique_ptr<ComputeBackend> create_arm_neon_cpu_backend(uint32_t num_threads) {
    return std::make_unique<ArmNeonCpuBackend>(num_threads);
}

} // namespace pocketrt
