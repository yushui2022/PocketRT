#include "../../core/internal/backend_iface.hpp"
#include "../../core/runtime/memory_budget.hpp"

#include <cmath>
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

#if defined(__APPLE__)
#  include <Accelerate/Accelerate.h>
#  include <pthread/qos.h>
#  include <sys/sysctl.h>
#endif

namespace pocketrt {

namespace {

#if defined(__aarch64__) || defined(_M_ARM64)

// Arm KleidiAI-style dynamic activation quantizer (FP32 -> Q8_0 using NEON vector absmax & round)
inline void quantize_row_q8_0_neon(const float* src, BlockQ8_0* dst, uint32_t n) noexcept {
    const uint32_t nb = n / QK8_0;
    for (uint32_t b = 0; b < nb; ++b) {
        const float* x = src + b * QK8_0;
        float32x4_t maxv0 = vabsq_f32(vld1q_f32(x + 0));
        float32x4_t maxv1 = vabsq_f32(vld1q_f32(x + 4));
        for (int i = 8; i < 32; i += 8) {
            maxv0 = vmaxq_f32(maxv0, vabsq_f32(vld1q_f32(x + i)));
            maxv1 = vmaxq_f32(maxv1, vabsq_f32(vld1q_f32(x + i + 4)));
        }
        const float amax = vmaxvq_f32(vmaxq_f32(maxv0, maxv1));
        const float d = amax / 127.0f;
        const float id = d != 0.0f ? (1.0f / d) : 0.0f;
        dst[b].d = fp32_to_fp16(d);

        const float32x4_t vid = vdupq_n_f32(id);
        for (int i = 0; i < 32; i += 8) {
            int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i), vid));
            int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i + 4), vid));
            int16x8_t q16 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
            int8x8_t q8 = vqmovn_s16(q16);
            vst1_s8(dst[b].qs + i, q8);
        }
    }
}

// Arm64 integer dot-product micro-kernel: Q8_0 weights x Q8_0 quantized activations
inline float dot_q8_0_q8_0_neon(const BlockQ8_0* __restrict w, const BlockQ8_0* __restrict x, uint32_t nb) noexcept {
    float32x4_t acc_f = vdupq_n_f32(0.0f);
    uint32_t b = 0;
#if defined(__ARM_FEATURE_DOTPROD)
    for (; b + 3 < nb; b += 4) {
        int32x4_t isum0 = vdupq_n_s32(0);
        int32x4_t isum1 = vdupq_n_s32(0);
        int32x4_t isum2 = vdupq_n_s32(0);
        int32x4_t isum3 = vdupq_n_s32(0);

        isum0 = vdotq_s32(isum0, vld1q_s8(w[b + 0].qs),      vld1q_s8(x[b + 0].qs));
        isum0 = vdotq_s32(isum0, vld1q_s8(w[b + 0].qs + 16), vld1q_s8(x[b + 0].qs + 16));
        isum1 = vdotq_s32(isum1, vld1q_s8(w[b + 1].qs),      vld1q_s8(x[b + 1].qs));
        isum1 = vdotq_s32(isum1, vld1q_s8(w[b + 1].qs + 16), vld1q_s8(x[b + 1].qs + 16));
        isum2 = vdotq_s32(isum2, vld1q_s8(w[b + 2].qs),      vld1q_s8(x[b + 2].qs));
        isum2 = vdotq_s32(isum2, vld1q_s8(w[b + 2].qs + 16), vld1q_s8(x[b + 2].qs + 16));
        isum3 = vdotq_s32(isum3, vld1q_s8(w[b + 3].qs),      vld1q_s8(x[b + 3].qs));
        isum3 = vdotq_s32(isum3, vld1q_s8(w[b + 3].qs + 16), vld1q_s8(x[b + 3].qs + 16));

        const float s0 = fp16_to_fp32(w[b + 0].d) * fp16_to_fp32(x[b + 0].d);
        const float s1 = fp16_to_fp32(w[b + 1].d) * fp16_to_fp32(x[b + 1].d);
        const float s2 = fp16_to_fp32(w[b + 2].d) * fp16_to_fp32(x[b + 2].d);
        const float s3 = fp16_to_fp32(w[b + 3].d) * fp16_to_fp32(x[b + 3].d);

        const float sums[4] = {
            static_cast<float>(vaddvq_s32(isum0)) * s0,
            static_cast<float>(vaddvq_s32(isum1)) * s1,
            static_cast<float>(vaddvq_s32(isum2)) * s2,
            static_cast<float>(vaddvq_s32(isum3)) * s3,
        };
        acc_f = vaddq_f32(acc_f, vld1q_f32(sums));
    }
#endif
    float tail = vaddvq_f32(acc_f);
    for (; b < nb; ++b) {
#if defined(__ARM_FEATURE_DOTPROD)
        int32x4_t isum = vdupq_n_s32(0);
        isum = vdotq_s32(isum, vld1q_s8(w[b].qs),      vld1q_s8(x[b].qs));
        isum = vdotq_s32(isum, vld1q_s8(w[b].qs + 16), vld1q_s8(x[b].qs + 16));
        tail += static_cast<float>(vaddvq_s32(isum)) * (fp16_to_fp32(w[b].d) * fp16_to_fp32(x[b].d));
#else
        int32_t isum = 0;
        for (int j = 0; j < 32; ++j) isum += static_cast<int32_t>(w[b].qs[j]) * x[b].qs[j];
        tail += static_cast<float>(isum) * (fp16_to_fp32(w[b].d) * fp16_to_fp32(x[b].d));
#endif
    }
    return tail;
}

// Arm64 integer dot-product micro-kernel: Q4_0 weights x Q8_0 quantized activations
inline float dot_q4_0_q8_0_neon(const BlockQ4_0* __restrict w, const BlockQ8_0* __restrict x, uint32_t nb) noexcept {
    const uint8x16_t mask_low = vdupq_n_u8(0x0F);
    const int8x16_t offset_m8 = vdupq_n_s8(-8);
    float acc = 0.0f;

    for (uint32_t b = 0; b < nb; ++b) {
        const uint8x16_t packed = vld1q_u8(w[b].qs);
        const int8x16_t w_lo = vaddq_s8(vreinterpretq_s8_u8(vandq_u8(packed, mask_low)), offset_m8);
        const int8x16_t w_hi = vaddq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), offset_m8);
#if defined(__ARM_FEATURE_DOTPROD)
        int32x4_t isum = vdupq_n_s32(0);
        isum = vdotq_s32(isum, w_lo, vld1q_s8(x[b].qs));
        isum = vdotq_s32(isum, w_hi, vld1q_s8(x[b].qs + 16));
        acc += static_cast<float>(vaddvq_s32(isum)) * (fp16_to_fp32(w[b].d) * fp16_to_fp32(x[b].d));
#else
        int16x8_t p0 = vmull_s8(vget_low_s8(w_lo), vld1_s8(x[b].qs));
        p0 = vmlal_s8(p0, vget_high_s8(w_lo), vld1_s8(x[b].qs + 8));
        p0 = vmlal_s8(p0, vget_low_s8(w_hi), vld1_s8(x[b].qs + 16));
        p0 = vmlal_s8(p0, vget_high_s8(w_hi), vld1_s8(x[b].qs + 24));
        acc += static_cast<float>(vaddlvq_s16(p0)) * (fp16_to_fp32(w[b].d) * fp16_to_fp32(x[b].d));
#endif
    }
    return acc;
}

// Arm64 NEON Q4_K x FP32 micro-kernel
inline float dot_q4_k_f32_neon(const BlockQ4_K* __restrict w, const float* __restrict x, uint32_t nb) noexcept {
    float total = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        const float d = fp16_to_fp32(w[b].d);
        const float dmin = fp16_to_fp32(w[b].dmin);
        const uint8_t* q = w[b].qs;
        const float* xb = x + b * QK_K;
        int is = 0;
        float32x4_t acc_v = vdupq_n_f32(0.0f);
        for (int j = 0; j < static_cast<int>(QK_K); j += 64) {
            uint8_t sc0, m0, sc1, m1;
            unpack_q4_k_scale_min(is + 0, w[b].scales, sc0, m0);
            unpack_q4_k_scale_min(is + 1, w[b].scales, sc1, m1);
            const float32x4_t vd1 = vdupq_n_f32(d * sc0);
            const float32x4_t vm1 = vdupq_n_f32(dmin * m0);
            const float32x4_t vd2 = vdupq_n_f32(d * sc1);
            const float32x4_t vm2 = vdupq_n_f32(dmin * m1);

            for (int l = 0; l < 32; l += 4) {
                const float qlo[4] = {
                    static_cast<float>(q[l + 0] & 0x0F),
                    static_cast<float>(q[l + 1] & 0x0F),
                    static_cast<float>(q[l + 2] & 0x0F),
                    static_cast<float>(q[l + 3] & 0x0F),
                };
                const float qhi[4] = {
                    static_cast<float>(q[l + 0] >> 4),
                    static_cast<float>(q[l + 1] >> 4),
                    static_cast<float>(q[l + 2] >> 4),
                    static_cast<float>(q[l + 3] >> 4),
                };
                float32x4_t w0 = vfmsq_f32(vmulq_f32(vld1q_f32(qlo), vd1), vdupq_n_f32(1.0f), vm1);
                float32x4_t w1 = vfmsq_f32(vmulq_f32(vld1q_f32(qhi), vd2), vdupq_n_f32(1.0f), vm2);
                acc_v = vfmaq_f32(acc_v, w0, vld1q_f32(xb + j + l));
                acc_v = vfmaq_f32(acc_v, w1, vld1q_f32(xb + j + 32 + l));
            }
            q += 32;
            is += 2;
        }
        total += vaddvq_f32(acc_v);
    }
    return total;
}

inline float dot_f32_f32_neon(const float* __restrict w, const float* __restrict x, uint32_t n) noexcept {
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    uint32_t i = 0;
    for (; i + 7 < n; i += 8) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(w + i),     vld1q_f32(x + i));
        acc1 = vfmaq_f32(acc1, vld1q_f32(w + i + 4), vld1q_f32(x + i + 4));
    }
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < n; ++i) sum += w[i] * x[i];
    return sum;
}

// Q6_K weights x Q8_0-quantized activations: NEON 6-bit unpack + vdotq_s32 per 16-value sub-block.
// nb256 = number of 256-element super-blocks; x holds nb256 * 8 Q8_0 blocks.
inline float dot_q6_k_q8_0_neon(const BlockQ6_K* __restrict w, const BlockQ8_0* __restrict x, uint32_t nb256) noexcept {
    float total = 0.0f;
    const uint8x16_t m4 = vdupq_n_u8(0x0F);
    const uint8x16_t m3 = vdupq_n_u8(0x03);
    const int8x16_t  k32 = vdupq_n_s8(32);
    for (uint32_t b = 0; b < nb256; ++b) {
        const BlockQ6_K& blk = w[b];
        const BlockQ8_0* xb = x + static_cast<size_t>(b) * 8;
        float xd[8];
        for (int j = 0; j < 8; ++j) xd[j] = fp16_to_fp32(xb[j].d);
        float acc = 0.0f;
        for (int half = 0; half < 2; ++half) {
            const uint8_t* ql = blk.ql + half * 64;
            const uint8_t* qh = blk.qh + half * 32;
            const int8_t*  sc = blk.scales + half * 8;
            const int base = half * 128;
            for (int l = 0; l < 32; l += 16) {
                const uint8x16_t ql0 = vld1q_u8(ql + l);
                const uint8x16_t ql1 = vld1q_u8(ql + l + 32);
                const uint8x16_t qh0 = vld1q_u8(qh + l);
                const int8x16_t q1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0, m4), vshlq_n_u8(vandq_u8(qh0, m3), 4))), k32);
                const int8x16_t q2 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1, m4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qh0, 2), m3), 4))), k32);
                const int8x16_t q3 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qh0, 4), m3), 4))), k32);
                const int8x16_t q4 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1, 4), vshlq_n_u8(vshrq_n_u8(qh0, 6), 4))), k32);
                const int8x16_t qs[4] = {q1, q2, q3, q4};
                for (int k = 0; k < 4; ++k) {
                    const int e = base + l + 32 * k;           // first element of this 16-value group
                    const int g = e / 16;                      // scale index within the super-block
                    const BlockQ8_0& xq = xb[e / 32];
                    const int8x16_t xv = vld1q_s8(xq.qs + (e % 32));
#if defined(__ARM_FEATURE_DOTPROD)
                    const int32_t isum = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), qs[k], xv));
#else
                    const int16x8_t p0 = vmull_s8(vget_low_s8(qs[k]), vget_low_s8(xv));
                    const int16x8_t p1 = vmull_s8(vget_high_s8(qs[k]), vget_high_s8(xv));
                    const int32_t isum = vaddvq_s32(vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1)));
#endif
                    acc += static_cast<float>(sc[g - half * 8] * isum) * xd[e / 32];
                }
            }
        }
        total += fp16_to_fp32(blk.d) * acc;
    }
    return total;
}

#endif // __aarch64__

static uint32_t query_performance_cpu_cores() noexcept {
#if defined(__APPLE__)
    int32_t pcores = 0;
    size_t sz = sizeof(pcores);
    if (::sysctlbyname("hw.perflevel0.physicalcpu", &pcores, &sz, nullptr, 0) == 0 && pcores > 0) {
        return static_cast<uint32_t>(pcores);
    }
#endif
    uint32_t hw = query_logical_cpu_cores();
    return std::max(1u, hw / 2);
}

// Persistent pre-spawned P-core worker pool with zero runtime heap allocations
// (safe inside DecodeAllocationTracker no-malloc scope and free of pthread_create overhead).
class PersistentSpinPool {
public:
    using TaskFn = void(*)(void* ctx, uint32_t r0, uint32_t r1);

    explicit PersistentSpinPool(uint32_t num_threads)
        : num_threads_(std::max(1u, num_threads)) {
        if (num_threads_ > 1) {
            workers_.reserve(num_threads_ - 1);
            for (uint32_t t = 1; t < num_threads_; ++t) {
                workers_.emplace_back([this]() {
#if defined(__APPLE__)
                    ::pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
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
                for (int spin = 0; spin < 16000; ++spin) {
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

class KleidiAICpuBackend final : public ComputeBackend {
public:
    explicit KleidiAICpuBackend(uint32_t num_threads)
        : num_threads_(num_threads == 0
              ? std::clamp(query_performance_cpu_cores(), 1u, 8u)
              : std::clamp(num_threads, 1u, 16u)),
          pool_(num_threads_),
          ref_(create_cpu_ref_backend()) {}

    prt_backend_type_t type() const noexcept override { return PRT_BACKEND_KLEIDIAI_CPU; }
    const char* name() const noexcept override { return "Arm64-KleidiAI-NEON-SIMD"; }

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
        if (((w_type == TensorType::Q4_0 || w_type == TensorType::Q8_0) && (in_dim % QK8_0) == 0) ||
            (w_type == TensorType::Q6_K && (in_dim % QK_K) == 0)) {
            StaticArena::Scope scope(scratch);
            const uint32_t nb = in_dim / QK8_0;
            BlockQ8_0* x_q8 = scratch.alloc_array<BlockQ8_0>(nb);
            if (x_q8) {
                quantize_row_q8_0_neon(x, x_q8, in_dim);
                const size_t row_bytes = tensor_row_bytes(w_type, in_dim);
                const auto* base = static_cast<const uint8_t*>(w_data);

                struct MatvecCtx {
                    TensorType w_type;
                    const uint8_t* base;
                    size_t row_bytes;
                    const BlockQ8_0* x_q8;
                    float* y;
                    uint32_t nb;
                } ctx {w_type, base, row_bytes, x_q8, y, nb};

                auto task_fn = +[](void* raw, uint32_t r0, uint32_t r1) {
                    const auto& c = *static_cast<const MatvecCtx*>(raw);
                    if (c.w_type == TensorType::Q4_0) {
                        for (uint32_t r = r0; r < r1; ++r) {
                            const auto* row = reinterpret_cast<const BlockQ4_0*>(c.base + static_cast<size_t>(r) * c.row_bytes);
                            c.y[r] = dot_q4_0_q8_0_neon(row, c.x_q8, c.nb);
                        }
                    } else if (c.w_type == TensorType::Q6_K) {
                        for (uint32_t r = r0; r < r1; ++r) {
                            const auto* row = reinterpret_cast<const BlockQ6_K*>(c.base + static_cast<size_t>(r) * c.row_bytes);
                            c.y[r] = dot_q6_k_q8_0_neon(row, c.x_q8, c.nb / 8);
                        }
                    } else {
                        for (uint32_t r = r0; r < r1; ++r) {
                            const auto* row = reinterpret_cast<const BlockQ8_0*>(c.base + static_cast<size_t>(r) * c.row_bytes);
                            c.y[r] = dot_q8_0_q8_0_neon(row, c.x_q8, c.nb);
                        }
                    }
                };
                if (num_threads_ <= 1 || out_dim < 256) {
                    task_fn(&ctx, 0, out_dim);
                } else {
                    const uint32_t tile = std::max(64u, out_dim / (num_threads_ * 16u));
                    pool_.parallel_for(out_dim, tile, task_fn, &ctx);
                }
                return;
            }
        }
        if (w_type == TensorType::Q4_K && (in_dim % QK_K) == 0) {
            const uint32_t nb = in_dim / QK_K;
            const size_t row_bytes = tensor_row_bytes(w_type, in_dim);
            const auto* base = static_cast<const uint8_t*>(w_data);
            for (uint32_t r = 0; r < out_dim; ++r) {
                const auto* row = reinterpret_cast<const BlockQ4_K*>(base + static_cast<size_t>(r) * row_bytes);
                y[r] = dot_q4_k_f32_neon(row, x, nb);
            }
            return;
        }
        if (w_type == TensorType::F32) {
            const auto* base = static_cast<const float*>(w_data);
            for (uint32_t r = 0; r < out_dim; ++r) {
                y[r] = dot_f32_f32_neon(base + static_cast<size_t>(r) * in_dim, x, in_dim);
            }
            return;
        }
#endif
        ref_->matvec(w_type, w_data, x, y, out_dim, in_dim, scratch);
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
#if defined(__APPLE__)
        // Apple Accelerate AMX hardware fast-path for F32 batched GEMM!
        if (w_type == TensorType::F32 && batch_m > 1) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            cblas_sgemm(
                CblasRowMajor, CblasNoTrans, CblasTrans,
                static_cast<int>(batch_m), static_cast<int>(out_dim), static_cast<int>(in_dim),
                1.0f, x, static_cast<int>(in_dim),
                static_cast<const float*>(w_data), static_cast<int>(in_dim),
                0.0f, y, static_cast<int>(out_dim)
            );
#pragma clang diagnostic pop
            return;
        }
#endif
#if defined(__aarch64__) || defined(_M_ARM64)
        // Quantize all M activation rows once into Q8_0, then reuse across output columns!
        if (((w_type == TensorType::Q4_0 || w_type == TensorType::Q8_0) && (in_dim % QK8_0) == 0) ||
            (w_type == TensorType::Q6_K && (in_dim % QK_K) == 0)) {
            StaticArena::Scope scope(scratch);
            const uint32_t nb = in_dim / QK8_0;
            BlockQ8_0* x_q8_all = scratch.alloc_array<BlockQ8_0>(static_cast<size_t>(batch_m) * nb);
            if (x_q8_all) {
                for (uint32_t m = 0; m < batch_m; ++m) {
                    quantize_row_q8_0_neon(x + static_cast<size_t>(m) * in_dim, x_q8_all + static_cast<size_t>(m) * nb, in_dim);
                }
                const size_t row_bytes = tensor_row_bytes(w_type, in_dim);
                const auto* base = static_cast<const uint8_t*>(w_data);

                struct MatmulCtx {
                    TensorType w_type;
                    const uint8_t* base;
                    size_t row_bytes;
                    const BlockQ8_0* x_q8_all;
                    float* y;
                    uint32_t batch_m;
                    uint32_t out_dim;
                    uint32_t nb;
                } ctx {w_type, base, row_bytes, x_q8_all, y, batch_m, out_dim, nb};

                auto task_fn = +[](void* raw, uint32_t r0, uint32_t r1) {
                    const auto& c = *static_cast<const MatmulCtx*>(raw);
                    for (uint32_t r = r0; r < r1; ++r) {
                        const uint8_t* w_row = c.base + static_cast<size_t>(r) * c.row_bytes;
                        if (c.w_type == TensorType::Q6_K) {
                            const auto* w6 = reinterpret_cast<const BlockQ6_K*>(w_row);
                            for (uint32_t m = 0; m < c.batch_m; ++m) {
                                c.y[static_cast<size_t>(m) * c.out_dim + r] = dot_q6_k_q8_0_neon(w6, c.x_q8_all + static_cast<size_t>(m) * c.nb, c.nb / 8);
                            }
                            continue;
                        }
                        if (c.w_type == TensorType::Q4_0) {
                            const auto* w4 = reinterpret_cast<const BlockQ4_0*>(w_row);
                            for (uint32_t m = 0; m < c.batch_m; ++m) {
                                c.y[static_cast<size_t>(m) * c.out_dim + r] = dot_q4_0_q8_0_neon(w4, c.x_q8_all + static_cast<size_t>(m) * c.nb, c.nb);
                            }
                        } else {
                            const auto* w8 = reinterpret_cast<const BlockQ8_0*>(w_row);
                            for (uint32_t m = 0; m < c.batch_m; ++m) {
                                c.y[static_cast<size_t>(m) * c.out_dim + r] = dot_q8_0_q8_0_neon(w8, c.x_q8_all + static_cast<size_t>(m) * c.nb, c.nb);
                            }
                        }
                    }
                };
                if (num_threads_ <= 1 || out_dim * batch_m < 256) {
                    task_fn(&ctx, 0, out_dim);
                } else {
                    pool_.parallel_for(out_dim, 64, task_fn, &ctx);
                }
                return;
            }
        }
#endif
        for (uint32_t m = 0; m < batch_m; ++m) {
            matvec(w_type, w_data, x + static_cast<size_t>(m) * in_dim, y + static_cast<size_t>(m) * out_dim, out_dim, in_dim, scratch);
        }
    }

    void rmsnorm(
        const float* x,
        const float* weight,
        float* y,
        uint32_t batch_m,
        uint32_t dim,
        float eps
    ) override {
#if defined(__aarch64__) || defined(_M_ARM64)
        for (uint32_t m = 0; m < batch_m; ++m) {
            const float* xm = x + static_cast<size_t>(m) * dim;
            float* ym = y + static_cast<size_t>(m) * dim;
            float32x4_t acc = vdupq_n_f32(0.0f);
            uint32_t i = 0;
            for (; i + 3 < dim; i += 4) {
                float32x4_t v = vld1q_f32(xm + i);
                acc = vfmaq_f32(acc, v, v);
            }
            float ss = vaddvq_f32(acc);
            for (; i < dim; ++i) ss += xm[i] * xm[i];
            const float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(dim) + eps);
            const float32x4_t vscale = vdupq_n_f32(inv_rms);
            i = 0;
            for (; i + 3 < dim; i += 4) {
                vst1q_f32(ym + i, vmulq_f32(vmulq_f32(vld1q_f32(xm + i), vscale), vld1q_f32(weight + i)));
            }
            for (; i < dim; ++i) ym[i] = xm[i] * inv_rms * weight[i];
        }
#else
        ref_->rmsnorm(x, weight, y, batch_m, dim, eps);
#endif
    }

    void layernorm(
        const float* x,
        const float* weight,
        const float* bias,
        float* y,
        uint32_t batch_m,
        uint32_t dim,
        float eps
    ) override {
        ref_->layernorm(x, weight, bias, y, batch_m, dim, eps);
    }

    void rope_inplace(
        float* qk,
        uint32_t batch_m,
        uint32_t num_heads,
        uint32_t head_dim,
        const uint32_t* pos_ids,
        float rope_theta,
        bool neox_style
    ) override {
        ref_->rope_inplace(qk, batch_m, num_heads, head_dim, pos_ids, rope_theta, neox_style);
    }

    void swiglu(const float* gate, const float* up, float* out, uint32_t n) override {
        for (uint32_t i = 0; i < n; ++i) {
            const float g = gate[i];
            out[i] = (g / (1.0f + std::exp(-g))) * up[i];
        }
    }

    void gelu_inplace(float* x, uint32_t n) override {
        ref_->gelu_inplace(x, n);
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
#if defined(__aarch64__) || defined(_M_ARM64)
        kv_cache.write_kv_batch(layer_idx, start_pos, batch_m, k_new, v_new);
        StaticArena::Scope scope(scratch);
        const uint32_t max_seq = start_pos + batch_m;
        const uint32_t nb = head_dim / QK8_0;
        float* scores = scratch.alloc_array<float>(max_seq);
        BlockQ8_0* q_q8 = scratch.alloc_array<BlockQ8_0>(nb);
        const uint32_t group_ratio = n_heads / n_kv_heads;

        if (scores && q_q8) {
            for (uint32_t m = 0; m < batch_m; ++m) {
                const uint32_t causal_len = start_pos + m + 1;
                for (uint32_t h = 0; h < n_heads; ++h) {
                    const uint32_t kvh = h / group_ratio;
                    const float* qh = q + (static_cast<size_t>(m) * n_heads + h) * head_dim;
                    quantize_row_q8_0_neon(qh, q_q8, head_dim);

                    float max_s = -1e30f;
                    for (uint32_t t = 0; t < causal_len; ++t) {
                        const float dot = dot_q8_0_q8_0_neon(kv_cache.k_blocks(layer_idx, t, kvh), q_q8, nb);
                        scores[t] = dot * scale;
                        if (scores[t] > max_s) max_s = scores[t];
                    }

                    float sum = 0.0f;
                    for (uint32_t t = 0; t < causal_len; ++t) {
                        scores[t] = std::exp(scores[t] - max_s);
                        sum += scores[t];
                    }
                    const float inv_sum = 1.0f / sum;

                    float* out_h = attn_out + (static_cast<size_t>(m) * n_heads + h) * head_dim;
                    std::memset(out_h, 0, head_dim * sizeof(float));
                    for (uint32_t t = 0; t < causal_len; ++t) {
                        const float w = scores[t] * inv_sum;
                        const float32x4_t vw = vdupq_n_f32(w);
                        const BlockQ8_0* vb = kv_cache.v_blocks(layer_idx, t, kvh);
                        for (uint32_t b = 0; b < nb; ++b) {
                            const float32x4_t vd = vmulq_f32(vw, vdupq_n_f32(fp16_to_fp32(vb[b].d)));
                            float* dst_b = out_h + b * QK8_0;
                            for (int j = 0; j < 32; j += 8) {
                                int8x8_t q8 = vld1_s8(vb[b].qs + j);
                                int16x8_t q16 = vmovl_s8(q8);
                                float32x4_t f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16)));
                                float32x4_t f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16)));
                                vst1q_f32(dst_b + j,     vfmaq_f32(vld1q_f32(dst_b + j),     f0, vd));
                                vst1q_f32(dst_b + j + 4, vfmaq_f32(vld1q_f32(dst_b + j + 4), f1, vd));
                            }
                        }
                    }
                }
            }
            return;
        }
#endif
        ref_->gqa_attention_q8kv(layer_idx, q, k_new, v_new, attn_out, batch_m, start_pos, n_heads, n_kv_heads, head_dim, scale, kv_cache, scratch);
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
        ref_->preprocess_image_fused(src, target_w, target_h, patch_size, mean_rgb, inv_std_rgb, out_chw_rgb, out_patch_hashes);
    }

private:
    uint32_t num_threads_ = 2;
    PersistentSpinPool pool_;
    std::unique_ptr<ComputeBackend> ref_;
};

std::unique_ptr<ComputeBackend> create_kleidiai_cpu_backend(uint32_t num_threads) {
    return std::make_unique<KleidiAICpuBackend>(num_threads);
}

} // namespace pocketrt
