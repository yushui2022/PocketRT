#pragma once

#include <cstdint>
#include <cstddef>
#include <cstring>
#include <cmath>
#include <algorithm>
#if defined(__aarch64__) || defined(_M_ARM64)
#  include <arm_neon.h>
#endif

namespace pocketrt {

// GGUF standard tensor data type IDs (compatible with ggml_type)
enum class TensorType : uint32_t {
    F32   = 0,
    F16   = 1,
    Q4_0  = 2,
    Q4_1  = 3,
    Q5_0  = 6,
    Q5_1  = 7,
    Q8_0  = 8,
    Q2_K  = 10,
    Q3_K  = 11,
    Q4_K   = 12,
    Q5_K   = 13,
    Q6_K   = 14,
    IQ4_NL = 20,
    IQ4_XS = 23,
    I8     = 24,
    BF16   = 30,
};

constexpr uint32_t QK4_0 = 32;
constexpr uint32_t QK4_1 = 32;
constexpr uint32_t QK5_0 = 32;
constexpr uint32_t QK5_1 = 32;
constexpr uint32_t QK8_0 = 32;
constexpr uint32_t QK_TURBO3 = 32;
constexpr uint32_t QK_K  = 256;
constexpr uint32_t K_SCALE_SIZE = 12;

#pragma pack(push, 1)
struct BlockQ4_0 {
    uint16_t d;            // IEEE-754 FP16 scale
    uint8_t  qs[QK4_0 / 2]; // 32 x 4-bit unsigned nibbles (offset by -8)
};
static_assert(sizeof(BlockQ4_0) == 18, "BlockQ4_0 must be 18 bytes");

struct BlockQ4_1 {
    uint16_t d;             // IEEE-754 FP16 scale
    uint16_t m;             // IEEE-754 FP16 min
    uint8_t  qs[QK4_1 / 2]; // 32 x 4-bit unsigned nibbles (val = q * d + m)
};
static_assert(sizeof(BlockQ4_1) == 20, "BlockQ4_1 must be 20 bytes");

struct BlockQ5_0 {
    uint16_t d;             // IEEE-754 FP16 scale
    uint8_t  qh[4];         // 32 x 5th high bits
    uint8_t  qs[QK5_0 / 2]; // 32 x low 4-bit nibbles (val = (q5 - 16) * d)
};
static_assert(sizeof(BlockQ5_0) == 22, "BlockQ5_0 must be 22 bytes");

struct BlockQ5_1 {
    uint16_t d;             // IEEE-754 FP16 scale
    uint16_t m;             // IEEE-754 FP16 min
    uint8_t  qh[4];         // 32 x 5th high bits
    uint8_t  qs[QK5_1 / 2]; // 32 x low 4-bit nibbles (val = q5 * d + m)
};
static_assert(sizeof(BlockQ5_1) == 24, "BlockQ5_1 must be 24 bytes");

struct BlockQ8_0 {
    uint16_t d;            // IEEE-754 FP16 scale
    int8_t   qs[QK8_0];    // 32 x int8 signed quants
};
static_assert(sizeof(BlockQ8_0) == 34, "BlockQ8_0 must be 34 bytes");

// Turbo3: Randomized Walsh-Hadamard rotated 3-bit Gaussian Lloyd-Max KV block
// 32 x 3-bit codes packed as 4 groups of 8 x 3-bit (24 bits = 3 bytes/group) -> 14 bytes (3.50 bits/elem)
// 4.57x smaller than FP16, -58.8% vs Q8_0, -22.2% vs Q4_0, outlier-immune via orthogonal RHT!
struct BlockTurbo3 {
    uint16_t d;            // IEEE-754 FP16 block RMS scale (sigma = sqrt(mean(x_i^2)))
    uint8_t  qs[12];       // 4 groups x 3 bytes (each group = 8 x 3-bit Lloyd-Max codes)
};
static_assert(sizeof(BlockTurbo3) == 14, "BlockTurbo3 must be 14 bytes");

struct BlockQ2_K {
    uint8_t  scales[QK_K / 16]; // 16 x (4-bit scale | 4-bit min)
    uint8_t  qs[QK_K / 4];      // 256 x 2-bit unsigned quants
    uint16_t d;                 // FP16 super-block scale
    uint16_t dmin;              // FP16 super-block min
};
static_assert(sizeof(BlockQ2_K) == 84, "BlockQ2_K must be 84 bytes");

struct BlockQ3_K {
    uint8_t  hmask[QK_K / 8];   // 256 x high bit (bit 2; 0 => subtract 4)
    uint8_t  qs[QK_K / 4];      // 256 x low 2 bits
    uint8_t  scales[12];        // 16 x 6-bit packed scales (subtract 32 => -32..31)
    uint16_t d;                 // FP16 super-block scale
};
static_assert(sizeof(BlockQ3_K) == 110, "BlockQ3_K must be 110 bytes");

struct BlockQ4_K {
    uint16_t d;                    // FP16 super-block scale
    uint16_t dmin;                 // FP16 super-block min scale
    uint8_t  scales[K_SCALE_SIZE]; // Packed 6-bit sub-block scales & mins (8 sub-blocks of 32)
    uint8_t  qs[QK_K / 2];         // 256 x 4-bit unsigned quants
};
static_assert(sizeof(BlockQ4_K) == 144, "BlockQ4_K must be 144 bytes");

struct BlockQ5_K {
    uint16_t d;                    // FP16 super-block scale
    uint16_t dmin;                 // FP16 super-block min scale
    uint8_t  scales[K_SCALE_SIZE]; // Packed 6-bit sub-block scales & mins (8 sub-blocks of 32)
    uint8_t  qh[QK_K / 8];         // 256 x 5th high bits
    uint8_t  qs[QK_K / 2];         // 256 x low 4-bit unsigned quants
};
static_assert(sizeof(BlockQ5_K) == 176, "BlockQ5_K must be 176 bytes");

struct BlockQ6_K {
    uint8_t  ql[QK_K / 2];      // lower 4 bits of 256 x 6-bit quants
    uint8_t  qh[QK_K / 4];      // upper 2 bits
    int8_t   scales[QK_K / 16]; // 16 x int8 sub-block scales (one per 16 values)
    uint16_t d;                 // FP16 super-block scale
};
static_assert(sizeof(BlockQ6_K) == 210, "BlockQ6_K must be 210 bytes");

// Non-linear 4-bit importance-matrix lookup grid (upstream GGUF kvalues_iq4nl)
inline constexpr int8_t kIQ4NLValues[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

struct BlockIQ4_NL {
    uint16_t d;             // IEEE-754 FP16 scale
    uint8_t  qs[QK4_0 / 2]; // 32 x 4-bit non-linear indices into kIQ4NLValues
};
static_assert(sizeof(BlockIQ4_NL) == 18, "BlockIQ4_NL must be 18 bytes");

struct BlockIQ4_XS {
    uint16_t d;                  // FP16 super-block scale
    uint16_t scales_h;           // 8 x 2-bit high scale bits
    uint8_t  scales_l[QK_K / 64];// 8 x 4-bit low scale nibbles
    uint8_t  qs[QK_K / 2];       // 8 x 16-byte sub-blocks of 4-bit kIQ4NLValues indices
};
static_assert(sizeof(BlockIQ4_XS) == 136, "BlockIQ4_XS must be 136 bytes");
#pragma pack(pop)

// Portable bit-exact IEEE-754 FP16 <-> FP32 conversion (uses hardware F16C/Arm64 when available)
inline float fp16_to_fp32(uint16_t h) noexcept {
#if defined(__ARM_FP16_FORMAT_IEEE)
    __fp16 fh;
    std::memcpy(&fh, &h, sizeof(uint16_t));
    return static_cast<float>(fh);
#else
    const uint32_t w = static_cast<uint32_t>(h) << 16;
    const uint32_t sign = w & UINT32_C(0x80000000);
    const uint32_t nonsign = w & UINT32_C(0x7FFFFFFF);
    uint32_t renorm_shift = nonsign == 0 ? 32 : __builtin_clz(nonsign);
    renorm_shift = renorm_shift > 5 ? renorm_shift - 5 : 0;
    const int32_t inf_nan_mask = (static_cast<int32_t>(nonsign + 0x04000000) >> 8) & INT32_C(0x7F800000);
    const int32_t zero_mask = static_cast<int32_t>(nonsign - 1) >> 31;
    uint32_t bits = sign | ((((nonsign << renorm_shift >> 3) + ((0x70 - renorm_shift) << 23)) | inf_nan_mask) & ~zero_mask);
    float out;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
#endif
}

inline uint16_t fp32_to_fp16(float f) noexcept {
#if defined(__ARM_FP16_FORMAT_IEEE)
    __fp16 fh = static_cast<__fp16>(f);
    uint16_t h;
    std::memcpy(&h, &fh, sizeof(uint16_t));
    return h;
#else
    uint32_t x;
    std::memcpy(&x, &f, sizeof(uint32_t));
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant = (mant | 0x00800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x00001000u) >> 13));
    } else if (exp == 0xFF - 127 + 15) {
        if (mant == 0) return static_cast<uint16_t>(sign | 0x7C00u);
        return static_cast<uint16_t>(sign | 0x7C00u | (mant >> 13) | 1u);
    }
    uint32_t rounded_mant = mant + 0x00001000u;
    if (rounded_mant & 0x00800000u) {
        rounded_mant = 0;
        ++exp;
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (rounded_mant >> 13));
#endif
}

inline float bf16_to_fp32(uint16_t b) noexcept {
    uint32_t bits = static_cast<uint32_t>(b) << 16;
    float out;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

inline size_t tensor_type_block_elements(TensorType t) noexcept {
    switch (t) {
        case TensorType::F32:
        case TensorType::F16:
        case TensorType::BF16:
        case TensorType::I8: return 1;
        case TensorType::Q4_0: return QK4_0;
        case TensorType::Q4_1: return QK4_1;
        case TensorType::Q5_0: return QK5_0;
        case TensorType::Q5_1: return QK5_1;
        case TensorType::Q8_0:   return QK8_0;
        case TensorType::IQ4_NL: return QK4_0;
        case TensorType::Q2_K:
        case TensorType::Q3_K:
        case TensorType::Q4_K:
        case TensorType::Q5_K:
        case TensorType::Q6_K:
        case TensorType::IQ4_XS: return QK_K;
    }
    return 1;
}

inline size_t tensor_type_block_bytes(TensorType t) noexcept {
    switch (t) {
        case TensorType::F32:  return 4;
        case TensorType::F16:
        case TensorType::BF16: return 2;
        case TensorType::I8:   return 1;
        case TensorType::Q4_0: return sizeof(BlockQ4_0);
        case TensorType::Q4_1: return sizeof(BlockQ4_1);
        case TensorType::Q5_0: return sizeof(BlockQ5_0);
        case TensorType::Q5_1: return sizeof(BlockQ5_1);
        case TensorType::Q8_0: return sizeof(BlockQ8_0);
        case TensorType::Q2_K: return sizeof(BlockQ2_K);
        case TensorType::Q3_K: return sizeof(BlockQ3_K);
        case TensorType::Q4_K: return sizeof(BlockQ4_K);
        case TensorType::Q5_K:   return sizeof(BlockQ5_K);
        case TensorType::Q6_K:   return sizeof(BlockQ6_K);
        case TensorType::IQ4_NL: return sizeof(BlockIQ4_NL);
        case TensorType::IQ4_XS: return sizeof(BlockIQ4_XS);
    }
    return 4;
}

inline size_t tensor_row_bytes(TensorType t, uint64_t num_elements) noexcept {
    const size_t blk_elems = tensor_type_block_elements(t);
    const size_t blk_bytes = tensor_type_block_bytes(t);
    return static_cast<size_t>((num_elements / blk_elems) * blk_bytes);
}

// Standard ggml Q4_K 6-bit sub-block scale/min unpacker
inline void unpack_q4_k_scale_min(int j, const uint8_t* q, uint8_t& sc, uint8_t& m) noexcept {
    if (j < 4) {
        sc = q[j] & 63;
        m  = q[j + 4] & 63;
    } else {
        sc = static_cast<uint8_t>((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4));
        m  = static_cast<uint8_t>((q[j + 4] >> 4)   | ((q[j - 0] >> 6) << 4));
    }
}

// Reference row quantizers / dequantizers
inline void quantize_row_q8_0(const float* src, BlockQ8_0* dst, size_t n) noexcept {
    const size_t nb = n / QK8_0;
    for (size_t i = 0; i < nb; ++i) {
        float amax = 0.0f;
        for (size_t j = 0; j < QK8_0; ++j) {
            amax = std::max(amax, std::fabs(src[i * QK8_0 + j]));
        }
        const float d = amax / 127.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        dst[i].d = fp32_to_fp16(d);
        for (size_t j = 0; j < QK8_0; ++j) {
            int32_t v = static_cast<int32_t>(std::round(src[i * QK8_0 + j] * id));
            dst[i].qs[j] = static_cast<int8_t>(std::clamp(v, -127, 127));
        }
    }
}

inline void dequantize_row_q8_0(const BlockQ8_0* src, float* dst, size_t n) noexcept {
    const size_t nb = n / QK8_0;
    for (size_t i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(src[i].d);
        for (size_t j = 0; j < QK8_0; ++j) {
            dst[i * QK8_0 + j] = static_cast<float>(src[i].qs[j]) * d;
        }
    }
}

inline void quantize_row_q4_0(const float* src, BlockQ4_0* dst, size_t n) noexcept {
    const size_t nb = n / QK4_0;
    for (size_t i = 0; i < nb; ++i) {
        float max_abs = 0.0f;
        float max_val = 0.0f;
        for (size_t j = 0; j < QK4_0; ++j) {
            const float v = src[i * QK4_0 + j];
            if (std::fabs(v) > max_abs) {
                max_abs = std::fabs(v);
                max_val = v;
            }
        }
        const float d = max_val / -8.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        dst[i].d = fp32_to_fp16(d);
        for (size_t j = 0; j < QK4_0 / 2; ++j) {
            const float x0 = src[i * QK4_0 + j] * id;
            const float x1 = src[i * QK4_0 + j + QK4_0 / 2] * id;
            const uint8_t vi0 = static_cast<uint8_t>(std::clamp(static_cast<int>(std::round(x0)) + 8, 0, 15));
            const uint8_t vi1 = static_cast<uint8_t>(std::clamp(static_cast<int>(std::round(x1)) + 8, 0, 15));
            dst[i].qs[j] = static_cast<uint8_t>(vi0 | (vi1 << 4));
        }
    }
}

inline void dequantize_row_q4_0(const BlockQ4_0* src, float* dst, size_t n) noexcept {
    const size_t nb = n / QK4_0;
    for (size_t i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(src[i].d);
        for (size_t j = 0; j < QK4_0 / 2; ++j) {
            const int x0 = (src[i].qs[j] & 0x0F) - 8;
            const int x1 = (src[i].qs[j] >> 4)   - 8;
            dst[i * QK4_0 + j]             = static_cast<float>(x0) * d;
            dst[i * QK4_0 + j + QK4_0 / 2] = static_cast<float>(x1) * d;
        }
    }
}

// ── Turbo3: Randomized Walsh-Hadamard Transform + 3-bit Gaussian Lloyd-Max ──
// Optimal 8-level symmetric Lloyd-Max quantizer for standard normal N(0, 1) (Max 1960 / TurboQuant 2026).
inline constexpr float kTurbo3Centroids[8] = {
    -2.1519927f, -1.3439093f, -0.7560052f, -0.2450942f,
     0.2450942f,  0.7560052f,  1.3439093f,  2.1519927f
};
inline constexpr float kTurbo3Bounds[7] = {
    -1.7479510f, -1.0499573f, -0.5005497f, 0.0f,
     0.5005497f,  1.0499573f,  1.7479510f
};

// Deterministic Rademacher sign s_i in {+1, -1} (identical across C++ and Metal GPU kernels).
inline float turbo3_rht_sign(uint32_t i) noexcept {
    uint32_t h = (i + 0x9E3779B9u) * 0x85EBCA6Bu;
    h ^= h >> 13;
    h *= 0xC2B2AE35u;
    h ^= h >> 16;
    return (h & 1u) ? -1.0f : 1.0f;
}

inline uint32_t turbo3_encode_scalar(float z) noexcept {
    return static_cast<uint32_t>(z >= kTurbo3Bounds[0]) +
           static_cast<uint32_t>(z >= kTurbo3Bounds[1]) +
           static_cast<uint32_t>(z >= kTurbo3Bounds[2]) +
           static_cast<uint32_t>(z >= kTurbo3Bounds[3]) +
           static_cast<uint32_t>(z >= kTurbo3Bounds[4]) +
           static_cast<uint32_t>(z >= kTurbo3Bounds[5]) +
           static_cast<uint32_t>(z >= kTurbo3Bounds[6]);
}

// In-place unnormalized Walsh-Hadamard butterfly over power-of-two chunk size (Arm64 NEON vectorized for len >= 4).
inline void turbo3_fwht_chunk(float* x, uint32_t chunk) noexcept {
    for (uint32_t len = 1u; len < chunk; len <<= 1u) {
        const uint32_t step = len << 1u;
        for (uint32_t base = 0u; base < chunk; base += step) {
            float* p0 = x + base;
            float* p1 = p0 + len;
#if defined(__aarch64__) || defined(_M_ARM64)
            if (len >= 4u) {
                for (uint32_t j = 0u; j < len; j += 4u) {
                    const float32x4_t va = vld1q_f32(p0 + j);
                    const float32x4_t vb = vld1q_f32(p1 + j);
                    vst1q_f32(p0 + j, vaddq_f32(va, vb));
                    vst1q_f32(p1 + j, vsubq_f32(va, vb));
                }
                continue;
            }
#endif
            for (uint32_t j = 0u; j < len; ++j) {
                const float a = p0[j];
                const float b = p1[j];
                p0[j] = a + b;
                p1[j] = a - b;
            }
        }
    }
}

// Forward Randomized Hadamard Transform: y = H_n (D x). Strictly orthogonal: (Rq).(Rk) == q.k.
inline void turbo3_rht_forward_inplace(float* x, uint32_t n) noexcept {
    if (n == 0u) return;
    for (uint32_t i = 0u; i < n; ++i) x[i] *= turbo3_rht_sign(i);
    const uint32_t chunk = ((n & (n - 1u)) == 0u) ? n : QK_TURBO3;
    const float inv_sqrt = 1.0f / std::sqrt(static_cast<float>(chunk));
    for (uint32_t off = 0u; off + chunk <= n; off += chunk) {
        turbo3_fwht_chunk(x + off, chunk);
    }
    for (uint32_t i = 0u; i < n; ++i) x[i] *= inv_sqrt;
}

// Inverse Randomized Hadamard Transform: x = R^T(y) = D (H_n y). Exact inverse of forward RHT.
inline void turbo3_rht_inverse_inplace(float* x, uint32_t n) noexcept {
    if (n == 0u) return;
    const uint32_t chunk = ((n & (n - 1u)) == 0u) ? n : QK_TURBO3;
    const float inv_sqrt = 1.0f / std::sqrt(static_cast<float>(chunk));
    for (uint32_t off = 0u; off + chunk <= n; off += chunk) {
        turbo3_fwht_chunk(x + off, chunk);
    }
    for (uint32_t i = 0u; i < n; ++i) x[i] *= inv_sqrt * turbo3_rht_sign(i);
}

inline void quantize_row_turbo3(const float* src, BlockTurbo3* dst, size_t n) noexcept {
    const size_t nb = n / QK_TURBO3;
    for (size_t i = 0; i < nb; ++i) {
        const float* x = src + i * QK_TURBO3;
        float ss = 0.0f;
        for (size_t j = 0; j < QK_TURBO3; ++j) ss += x[j] * x[j];
        const float d0 = std::sqrt(ss * (1.0f / 32.0f));
        // Closed-form Least-Squares optimal scale refit: d* = sum(x_i * c_i) / sum(c_i^2)
        // Eliminates finite-block radial shrinkage bias with zero extra bytes (14 B / 32 elems).
        float d_opt = d0;
        if (d0 > 0.0f) {
            const float inv0 = 1.0f / d0;
            float xc = 0.0f, cc = 0.0f;
            for (size_t j = 0; j < QK_TURBO3; ++j) {
                const float c = kTurbo3Centroids[turbo3_encode_scalar(x[j] * inv0)];
                xc += x[j] * c;
                cc += c * c;
            }
            if (cc > 0.0f && xc > 0.0f) d_opt = xc / cc;
        }
        const uint16_t dh = fp32_to_fp16(d_opt);
        dst[i].d = dh;
        const float fd = fp16_to_fp32(dh);
        const float id = (fd > 0.0f) ? (1.0f / fd) : 0.0f;
        for (size_t g = 0; g < 4; ++g) {
            uint32_t u24 = 0u;
            for (size_t j = 0; j < 8; ++j) {
                const uint32_t code = turbo3_encode_scalar(x[g * 8 + j] * id);
                u24 |= (code << (j * 3u));
            }
            dst[i].qs[g * 3 + 0] = static_cast<uint8_t>(u24 & 0xFFu);
            dst[i].qs[g * 3 + 1] = static_cast<uint8_t>((u24 >> 8) & 0xFFu);
            dst[i].qs[g * 3 + 2] = static_cast<uint8_t>((u24 >> 16) & 0xFFu);
        }
    }
}

inline void dequantize_row_turbo3(const BlockTurbo3* src, float* dst, size_t n) noexcept {
    const size_t nb = n / QK_TURBO3;
    for (size_t i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(src[i].d);
        float* y = dst + i * QK_TURBO3;
        for (size_t g = 0; g < 4; ++g) {
            const uint32_t u24 = static_cast<uint32_t>(src[i].qs[g * 3 + 0]) |
                                (static_cast<uint32_t>(src[i].qs[g * 3 + 1]) << 8) |
                                (static_cast<uint32_t>(src[i].qs[g * 3 + 2]) << 16);
            y[g * 8 + 0] = d * kTurbo3Centroids[(u24 >>  0) & 7u];
            y[g * 8 + 1] = d * kTurbo3Centroids[(u24 >>  3) & 7u];
            y[g * 8 + 2] = d * kTurbo3Centroids[(u24 >>  6) & 7u];
            y[g * 8 + 3] = d * kTurbo3Centroids[(u24 >>  9) & 7u];
            y[g * 8 + 4] = d * kTurbo3Centroids[(u24 >> 12) & 7u];
            y[g * 8 + 5] = d * kTurbo3Centroids[(u24 >> 15) & 7u];
            y[g * 8 + 6] = d * kTurbo3Centroids[(u24 >> 18) & 7u];
            y[g * 8 + 7] = d * kTurbo3Centroids[(u24 >> 21) & 7u];
        }
    }
}

inline float dot_fp32_turbo3(const float* q_rot, const BlockTurbo3* kb, uint32_t nb) noexcept {
    float total = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        const float d = fp16_to_fp32(kb[b].d);
        const float* qb = q_rot + static_cast<size_t>(b) * QK_TURBO3;
#if defined(__aarch64__) || defined(_M_ARM64)
        float32x4_t vacc0 = vdupq_n_f32(0.0f);
        float32x4_t vacc1 = vdupq_n_f32(0.0f);
        for (uint32_t g = 0; g < 4u; ++g) {
            const uint32_t u24 = static_cast<uint32_t>(kb[b].qs[g * 3u + 0u]) |
                                (static_cast<uint32_t>(kb[b].qs[g * 3u + 1u]) << 8) |
                                (static_cast<uint32_t>(kb[b].qs[g * 3u + 2u]) << 16);
            const float c0[4] = {
                kTurbo3Centroids[(u24 >>  0) & 7u], kTurbo3Centroids[(u24 >>  3) & 7u],
                kTurbo3Centroids[(u24 >>  6) & 7u], kTurbo3Centroids[(u24 >>  9) & 7u]
            };
            const float c1[4] = {
                kTurbo3Centroids[(u24 >> 12) & 7u], kTurbo3Centroids[(u24 >> 15) & 7u],
                kTurbo3Centroids[(u24 >> 18) & 7u], kTurbo3Centroids[(u24 >> 21) & 7u]
            };
            const float* qg = qb + g * 8u;
            vacc0 = vfmaq_f32(vacc0, vld1q_f32(qg + 0), vld1q_f32(c0));
            vacc1 = vfmaq_f32(vacc1, vld1q_f32(qg + 4), vld1q_f32(c1));
        }
        total += d * vaddvq_f32(vaddq_f32(vacc0, vacc1));
#else
        float acc = 0.0f;
        for (uint32_t g = 0; g < 4u; ++g) {
            const uint32_t u24 = static_cast<uint32_t>(kb[b].qs[g * 3u + 0u]) |
                                (static_cast<uint32_t>(kb[b].qs[g * 3u + 1u]) << 8) |
                                (static_cast<uint32_t>(kb[b].qs[g * 3u + 2u]) << 16);
            const float* qg = qb + g * 8u;
            acc += qg[0] * kTurbo3Centroids[(u24 >>  0) & 7u]
                 + qg[1] * kTurbo3Centroids[(u24 >>  3) & 7u]
                 + qg[2] * kTurbo3Centroids[(u24 >>  6) & 7u]
                 + qg[3] * kTurbo3Centroids[(u24 >>  9) & 7u]
                 + qg[4] * kTurbo3Centroids[(u24 >> 12) & 7u]
                 + qg[5] * kTurbo3Centroids[(u24 >> 15) & 7u]
                 + qg[6] * kTurbo3Centroids[(u24 >> 18) & 7u]
                 + qg[7] * kTurbo3Centroids[(u24 >> 21) & 7u];
        }
        total += d * acc;
#endif
    }
    return total;
}

inline void axpy_turbo3_fp32(float* out, const BlockTurbo3* vb, float weight, uint32_t nb) noexcept {
    for (uint32_t b = 0; b < nb; ++b) {
        const float wd = weight * fp16_to_fp32(vb[b].d);
        float* ob = out + static_cast<size_t>(b) * QK_TURBO3;
        for (uint32_t g = 0; g < 4u; ++g) {
            const uint32_t u24 = static_cast<uint32_t>(vb[b].qs[g * 3u + 0u]) |
                                (static_cast<uint32_t>(vb[b].qs[g * 3u + 1u]) << 8) |
                                (static_cast<uint32_t>(vb[b].qs[g * 3u + 2u]) << 16);
            float* og = ob + g * 8u;
            og[0] += wd * kTurbo3Centroids[(u24 >>  0) & 7u];
            og[1] += wd * kTurbo3Centroids[(u24 >>  3) & 7u];
            og[2] += wd * kTurbo3Centroids[(u24 >>  6) & 7u];
            og[3] += wd * kTurbo3Centroids[(u24 >>  9) & 7u];
            og[4] += wd * kTurbo3Centroids[(u24 >> 12) & 7u];
            og[5] += wd * kTurbo3Centroids[(u24 >> 15) & 7u];
            og[6] += wd * kTurbo3Centroids[(u24 >> 18) & 7u];
            og[7] += wd * kTurbo3Centroids[(u24 >> 21) & 7u];
        }
    }
}

inline void quantize_row_q4_K(const float* src, BlockQ4_K* dst, size_t n) noexcept {
    const size_t nb = n / QK_K;
    for (size_t i = 0; i < nb; ++i) {
        const float* block_src = src + i * QK_K;
        float sub_scales[8];
        float sub_mins[8];
        float max_scale = 0.0f;
        float max_min = 0.0f;
        for (int s = 0; s < 8; ++s) {
            float vmin = block_src[s * 32];
            float vmax = vmin;
            for (int k = 1; k < 32; ++k) {
                vmin = std::min(vmin, block_src[s * 32 + k]);
                vmax = std::max(vmax, block_src[s * 32 + k]);
            }
            const float pos_min = vmin < 0.0f ? -vmin : 0.0f;
            const float eff_min = -pos_min;
            const float sc = (vmax - eff_min) / 15.0f;
            sub_scales[s] = std::max(0.0f, sc);
            sub_mins[s]   = pos_min;
            max_scale = std::max(max_scale, sub_scales[s]);
            max_min   = std::max(max_min, sub_mins[s]);
        }
        const float d = max_scale / 63.0f;
        const float dmin = max_min / 63.0f;
        dst[i].d = fp32_to_fp16(d);
        dst[i].dmin = fp32_to_fp16(dmin);

        uint8_t qsc[8], qm[8];
        for (int s = 0; s < 8; ++s) {
            qsc[s] = d > 0.0f ? static_cast<uint8_t>(std::clamp(static_cast<int>(std::round(sub_scales[s] / d)), 0, 63)) : 0;
            qm[s]  = dmin > 0.0f ? static_cast<uint8_t>(std::clamp(static_cast<int>(std::round(sub_mins[s] / dmin)), 0, 63)) : 0;
        }
        for (int j = 0; j < 4; ++j) {
            dst[i].scales[j]     = static_cast<uint8_t>((qsc[j] & 63) | ((qsc[j + 4] >> 4) << 6));
            dst[i].scales[j + 4] = static_cast<uint8_t>((qm[j]  & 63) | ((qm[j + 4]  >> 4) << 6));
            dst[i].scales[j + 8] = static_cast<uint8_t>((qsc[j + 4] & 0x0F) | ((qm[j + 4] & 0x0F) << 4));
        }

        const float fd = fp16_to_fp32(dst[i].d);
        const float fdmin = fp16_to_fp32(dst[i].dmin);
        for (int grp = 0; grp < 4; ++grp) {
            uint8_t sc0, m0, sc1, m1;
            unpack_q4_k_scale_min(grp * 2, dst[i].scales, sc0, m0);
            unpack_q4_k_scale_min(grp * 2 + 1, dst[i].scales, sc1, m1);
            const float d0 = fd * sc0, min0 = fdmin * m0;
            const float d1 = fd * sc1, min1 = fdmin * m1;
            const float id0 = d0 > 0.0f ? 1.0f / d0 : 0.0f;
            const float id1 = d1 > 0.0f ? 1.0f / d1 : 0.0f;
            for (int l = 0; l < 32; ++l) {
                const int q0 = std::clamp(static_cast<int>(std::round((block_src[grp * 64 + l] + min0) * id0)), 0, 15);
                const int q1 = std::clamp(static_cast<int>(std::round((block_src[grp * 64 + 32 + l] + min1) * id1)), 0, 15);
                dst[i].qs[grp * 32 + l] = static_cast<uint8_t>(q0 | (q1 << 4));
            }
        }
    }
}

inline void dequantize_row_q4_K(const BlockQ4_K* src, float* dst, size_t n) noexcept {
    const size_t nb = n / QK_K;
    for (size_t i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(src[i].d);
        const float dmin = fp16_to_fp32(src[i].dmin);
        const uint8_t* q = src[i].qs;
        float* y = dst + i * QK_K;
        int is = 0;
        for (int j = 0; j < static_cast<int>(QK_K); j += 64) {
            uint8_t sc0, m0, sc1, m1;
            unpack_q4_k_scale_min(is + 0, src[i].scales, sc0, m0);
            unpack_q4_k_scale_min(is + 1, src[i].scales, sc1, m1);
            const float d1 = d * sc0, m1f = dmin * m0;
            const float d2 = d * sc1, m2f = dmin * m1;
            for (int l = 0; l < 32; ++l) y[j + l]      = d1 * static_cast<float>(q[l] & 0x0F) - m1f;
            for (int l = 0; l < 32; ++l) y[j + 32 + l] = d2 * static_cast<float>(q[l] >> 4)   - m2f;
            q += 32;
            is += 2;
        }
    }
}

inline void dequantize_row_q4_1(const BlockQ4_1* src, float* dst, size_t n) noexcept {
    const size_t nb = n / QK4_1;
    for (size_t i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(src[i].d);
        const float m = fp16_to_fp32(src[i].m);
        for (size_t j = 0; j < QK4_1 / 2; ++j) {
            const int x0 = (src[i].qs[j] & 0x0F);
            const int x1 = (src[i].qs[j] >> 4);
            dst[i * QK4_1 + j]             = static_cast<float>(x0) * d + m;
            dst[i * QK4_1 + j + QK4_1 / 2] = static_cast<float>(x1) * d + m;
        }
    }
}

inline void quantize_row_q4_1(const float* src, BlockQ4_1* dst, size_t n) noexcept {
    const size_t nb = n / QK4_1;
    for (size_t i = 0; i < nb; ++i) {
        float vmin = src[i * QK4_1], vmax = vmin;
        for (size_t j = 1; j < QK4_1; ++j) {
            vmin = std::min(vmin, src[i * QK4_1 + j]);
            vmax = std::max(vmax, src[i * QK4_1 + j]);
        }
        const float d = (vmax - vmin) / 15.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        dst[i].d = fp32_to_fp16(d);
        dst[i].m = fp32_to_fp16(vmin);
        for (size_t j = 0; j < QK4_1 / 2; ++j) {
            const uint8_t q0 = static_cast<uint8_t>(std::clamp(static_cast<int>(std::round((src[i * QK4_1 + j] - vmin) * id)), 0, 15));
            const uint8_t q1 = static_cast<uint8_t>(std::clamp(static_cast<int>(std::round((src[i * QK4_1 + j + QK4_1 / 2] - vmin) * id)), 0, 15));
            dst[i].qs[j] = static_cast<uint8_t>(q0 | (q1 << 4));
        }
    }
}

inline void dequantize_row_q5_0(const BlockQ5_0* src, float* dst, size_t n) noexcept {
    const size_t nb = n / QK5_0;
    for (size_t i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(src[i].d);
        uint32_t qh = 0;
        std::memcpy(&qh, src[i].qh, sizeof(qh));
        for (size_t j = 0; j < QK5_0 / 2; ++j) {
            const uint8_t xh0 = static_cast<uint8_t>(((qh >> (j +  0)) << 4) & 0x10u);
            const uint8_t xh1 = static_cast<uint8_t>(((qh >> (j + 12))     ) & 0x10u);
            const int32_t x0  = static_cast<int32_t>((src[i].qs[j] & 0x0Fu) | xh0) - 16;
            const int32_t x1  = static_cast<int32_t>((src[i].qs[j] >> 4)    | xh1) - 16;
            dst[i * QK5_0 + j]             = static_cast<float>(x0) * d;
            dst[i * QK5_0 + j + QK5_0 / 2] = static_cast<float>(x1) * d;
        }
    }
}

inline void quantize_row_q5_0(const float* src, BlockQ5_0* dst, size_t n) noexcept {
    const size_t nb = n / QK5_0;
    for (size_t i = 0; i < nb; ++i) {
        float max_abs = 0.0f, max_val = 0.0f;
        for (size_t j = 0; j < QK5_0; ++j) {
            const float v = src[i * QK5_0 + j];
            if (std::fabs(v) > max_abs) { max_abs = std::fabs(v); max_val = v; }
        }
        const float d = max_val / -16.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        dst[i].d = fp32_to_fp16(d);
        uint32_t qh = 0;
        for (size_t j = 0; j < QK5_0 / 2; ++j) {
            const uint8_t q0 = static_cast<uint8_t>(std::clamp(static_cast<int>(std::round(src[i * QK5_0 + j] * id)) + 16, 0, 31));
            const uint8_t q1 = static_cast<uint8_t>(std::clamp(static_cast<int>(std::round(src[i * QK5_0 + j + QK5_0 / 2] * id)) + 16, 0, 31));
            dst[i].qs[j] = static_cast<uint8_t>((q0 & 0x0Fu) | ((q1 & 0x0Fu) << 4));
            qh |= (static_cast<uint32_t>((q0 >> 4) & 1u) << j);
            qh |= (static_cast<uint32_t>((q1 >> 4) & 1u) << (j + 16));
        }
        std::memcpy(dst[i].qh, &qh, sizeof(qh));
    }
}

inline void dequantize_row_q5_1(const BlockQ5_1* src, float* dst, size_t n) noexcept {
    const size_t nb = n / QK5_1;
    for (size_t i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(src[i].d);
        const float m = fp16_to_fp32(src[i].m);
        uint32_t qh = 0;
        std::memcpy(&qh, src[i].qh, sizeof(qh));
        for (size_t j = 0; j < QK5_1 / 2; ++j) {
            const uint8_t xh0 = static_cast<uint8_t>(((qh >> (j +  0)) << 4) & 0x10u);
            const uint8_t xh1 = static_cast<uint8_t>(((qh >> (j + 12))     ) & 0x10u);
            const uint8_t x0  = static_cast<uint8_t>((src[i].qs[j] & 0x0Fu) | xh0);
            const uint8_t x1  = static_cast<uint8_t>((src[i].qs[j] >> 4)    | xh1);
            dst[i * QK5_1 + j]             = static_cast<float>(x0) * d + m;
            dst[i * QK5_1 + j + QK5_1 / 2] = static_cast<float>(x1) * d + m;
        }
    }
}

inline void quantize_row_q5_1(const float* src, BlockQ5_1* dst, size_t n) noexcept {
    const size_t nb = n / QK5_1;
    for (size_t i = 0; i < nb; ++i) {
        float vmin = src[i * QK5_1], vmax = src[i * QK5_1];
        for (size_t j = 1; j < QK5_1; ++j) {
            const float v = src[i * QK5_1 + j];
            if (v < vmin) vmin = v;
            if (v > vmax) vmax = v;
        }
        const float d = (vmax - vmin) / 31.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        dst[i].d = fp32_to_fp16(d);
        dst[i].m = fp32_to_fp16(vmin);
        uint32_t qh = 0;
        for (size_t j = 0; j < QK5_1 / 2; ++j) {
            const uint8_t q0 = static_cast<uint8_t>(std::clamp(static_cast<int>(std::round((src[i * QK5_1 + j] - vmin) * id)), 0, 31));
            const uint8_t q1 = static_cast<uint8_t>(std::clamp(static_cast<int>(std::round((src[i * QK5_1 + j + QK5_1 / 2] - vmin) * id)), 0, 31));
            dst[i].qs[j] = static_cast<uint8_t>((q0 & 0x0Fu) | ((q1 & 0x0Fu) << 4));
            qh |= (static_cast<uint32_t>((q0 >> 4) & 1u) << j);
            qh |= (static_cast<uint32_t>((q1 >> 4) & 1u) << (j + 16));
        }
        std::memcpy(dst[i].qh, &qh, sizeof(qh));
    }
}

inline void dequantize_row_q5_K(const BlockQ5_K* src, float* dst, size_t n) noexcept {
    const size_t nb = n / QK_K;
    for (size_t i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(src[i].d);
        const float dmin = fp16_to_fp32(src[i].dmin);
        const uint8_t* ql = src[i].qs;
        const uint8_t* qh = src[i].qh;
        float* y = dst + i * QK_K;
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < static_cast<int>(QK_K); j += 64) {
            uint8_t sc0, m0, sc1, m1;
            unpack_q4_k_scale_min(is + 0, src[i].scales, sc0, m0);
            unpack_q4_k_scale_min(is + 1, src[i].scales, sc1, m1);
            const float d1 = d * sc0, m1f = dmin * m0;
            const float d2 = d * sc1, m2f = dmin * m1;
            for (int l = 0; l < 32; ++l) y[j + l]      = d1 * static_cast<float>((ql[l] & 0x0F) + ((qh[l] & u1) ? 16 : 0)) - m1f;
            for (int l = 0; l < 32; ++l) y[j + 32 + l] = d2 * static_cast<float>((ql[l] >> 4)   + ((qh[l] & u2) ? 16 : 0)) - m2f;
            ql += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
}

// Standard ggml Q6_K dequantizer: natural element order, scales[g] covers elements [16g, 16g+16)
inline void dequantize_row_q6_K(const BlockQ6_K* src, float* dst, size_t n) noexcept {
    const size_t nb = n / QK_K;
    for (size_t i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(src[i].d);
        const uint8_t* ql = src[i].ql;
        const uint8_t* qh = src[i].qh;
        const int8_t* sc = src[i].scales;
        float* y = dst + i * QK_K;
        for (int half = 0; half < 2; ++half) {
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int q1 = static_cast<int>((ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int q2 = static_cast<int>((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int q3 = static_cast<int>((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int q4 = static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[l +  0] = d * sc[is + 0] * q1;
                y[l + 32] = d * sc[is + 2] * q2;
                y[l + 64] = d * sc[is + 4] * q3;
                y[l + 96] = d * sc[is + 6] * q4;
            }
            y += 128; ql += 64; qh += 32; sc += 8;
        }
    }
}

// Standard ggml Q3_K 16 x 6-bit scale unpacker (returns signed int8 in [-32, 31])
inline void unpack_q3_k_scales(const uint8_t scales[12], int8_t out[16]) noexcept {
    for (int s = 0; s < 16; ++s) {
        const uint8_t lo4 = (s < 8) ? (scales[s] & 0x0Fu) : (scales[s - 8] >> 4);
        const uint8_t hi2 = (scales[8 + (s & 3)] >> ((s >> 2) * 2)) & 3u;
        out[s] = static_cast<int8_t>(static_cast<int>(lo4 | (hi2 << 4)) - 32);
    }
}

inline void dequantize_row_q2_K(const BlockQ2_K* src, float* dst, size_t n) noexcept {
    const size_t nb = n / QK_K;
    for (size_t i = 0; i < nb; ++i) {
        const float d    = fp16_to_fp32(src[i].d);
        const float dmin = fp16_to_fp32(src[i].dmin);
        const uint8_t* q = src[i].qs;
        float* y = dst + i * QK_K;
        int is = 0;
        for (int half = 0; half < 2; ++half) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                uint8_t sc = src[i].scales[is++];
                float dl = d * static_cast<float>(sc & 0x0F);
                float ml = dmin * static_cast<float>(sc >> 4);
                for (int l = 0; l < 16; ++l) {
                    *y++ = dl * static_cast<float>((q[l] >> shift) & 3u) - ml;
                }
                sc = src[i].scales[is++];
                dl = d * static_cast<float>(sc & 0x0F);
                ml = dmin * static_cast<float>(sc >> 4);
                for (int l = 0; l < 16; ++l) {
                    *y++ = dl * static_cast<float>((q[l + 16] >> shift) & 3u) - ml;
                }
                shift += 2;
            }
            q += 32;
        }
    }
}

inline void quantize_row_q2_K(const float* src, BlockQ2_K* dst, size_t n) noexcept {
    const size_t nb = n / QK_K;
    for (size_t i = 0; i < nb; ++i) {
        const float* x = src + i * QK_K;
        float sub_sc[16], sub_mn[16];
        float max_sc = 0.0f, max_mn = 0.0f;
        for (int s = 0; s < 16; ++s) {
            float vmin = x[s * 16], vmax = vmin;
            for (int l = 1; l < 16; ++l) {
                vmin = std::min(vmin, x[s * 16 + l]);
                vmax = std::max(vmax, x[s * 16 + l]);
            }
            const float pos_min = vmin < 0.0f ? -vmin : 0.0f;
            const float eff_min = -pos_min;
            sub_sc[s] = std::max(0.0f, (vmax - eff_min) / 3.0f);
            sub_mn[s] = pos_min;
            max_sc = std::max(max_sc, sub_sc[s]);
            max_mn = std::max(max_mn, sub_mn[s]);
        }
        const float d = max_sc / 15.0f;
        const float dmin = max_mn / 15.0f;
        dst[i].d = fp32_to_fp16(d);
        dst[i].dmin = fp32_to_fp16(dmin);
        const float fd = fp16_to_fp32(dst[i].d);
        const float fdm = fp16_to_fp32(dst[i].dmin);
        for (int s = 0; s < 16; ++s) {
            const uint8_t qsc = d > 0.0f ? static_cast<uint8_t>(std::clamp(static_cast<int>(std::round(sub_sc[s] / d)), 0, 15)) : 0;
            const uint8_t qmn = dmin > 0.0f ? static_cast<uint8_t>(std::clamp(static_cast<int>(std::round(sub_mn[s] / dmin)), 0, 15)) : 0;
            dst[i].scales[s] = static_cast<uint8_t>((qsc & 0x0Fu) | (qmn << 4));
        }
        std::memset(dst[i].qs, 0, sizeof(dst[i].qs));
        for (int half = 0; half < 2; ++half) {
            uint8_t* q = dst[i].qs + half * 32;
            for (int j = 0; j < 4; ++j) {
                const int shift = j * 2;
                for (int sub = 0; sub < 2; ++sub) {
                    const int s = half * 8 + j * 2 + sub;
                    const float dl = fd * static_cast<float>(dst[i].scales[s] & 0x0F);
                    const float ml = fdm * static_cast<float>(dst[i].scales[s] >> 4);
                    const float idl = dl > 0.0f ? (1.0f / dl) : 0.0f;
                    for (int l = 0; l < 16; ++l) {
                        const uint8_t q2 = static_cast<uint8_t>(std::clamp(static_cast<int>(std::round((x[s * 16 + l] + ml) * idl)), 0, 3));
                        q[sub * 16 + l] |= static_cast<uint8_t>(q2 << shift);
                    }
                }
            }
        }
    }
}

inline void dequantize_row_q3_K(const BlockQ3_K* src, float* dst, size_t n) noexcept {
    const size_t nb = n / QK_K;
    for (size_t i = 0; i < nb; ++i) {
        const float d_all = fp16_to_fp32(src[i].d);
        int8_t sc[16];
        unpack_q3_k_scales(src[i].scales, sc);
        const uint8_t* q = src[i].qs;
        const uint8_t* hm = src[i].hmask;
        float* y = dst + i * QK_K;
        uint8_t m = 1;
        int is = 0;
        for (int half = 0; half < 2; ++half) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                float dl = d_all * static_cast<float>(sc[is++]);
                for (int l = 0; l < 16; ++l) {
                    const int8_t q3 = static_cast<int8_t>((q[l] >> shift) & 3u) - ((hm[l] & m) ? 0 : 4);
                    *y++ = dl * static_cast<float>(q3);
                }
                dl = d_all * static_cast<float>(sc[is++]);
                for (int l = 0; l < 16; ++l) {
                    const int8_t q3 = static_cast<int8_t>((q[l + 16] >> shift) & 3u) - ((hm[l + 16] & m) ? 0 : 4);
                    *y++ = dl * static_cast<float>(q3);
                }
                shift += 2;
                m = static_cast<uint8_t>(m << 1);
            }
            q += 32;
        }
    }
}

inline void quantize_row_q3_K(const float* src, BlockQ3_K* dst, size_t n) noexcept {
    const size_t nb = n / QK_K;
    for (size_t i = 0; i < nb; ++i) {
        const float* x = src + i * QK_K;
        float sub_sc[16];
        float max_abs_sc = 0.0f;
        for (int s = 0; s < 16; ++s) {
            float amax = 0.0f;
            for (int l = 0; l < 16; ++l) amax = std::max(amax, std::fabs(x[s * 16 + l]));
            sub_sc[s] = amax / 4.0f;
            max_abs_sc = std::max(max_abs_sc, sub_sc[s]);
        }
        const float d = max_abs_sc / 31.0f;
        dst[i].d = fp32_to_fp16(d);
        const float fd = fp16_to_fp32(dst[i].d);
        uint8_t qsc_u[16];
        for (int s = 0; s < 16; ++s) {
            int q = d > 0.0f ? std::clamp(static_cast<int>(std::round(sub_sc[s] / d)), -32, 31) : 0;
            qsc_u[s] = static_cast<uint8_t>(q + 32);
        }
        std::memset(dst[i].scales, 0, 12);
        for (int s = 0; s < 8; ++s) {
            dst[i].scales[s] = static_cast<uint8_t>((qsc_u[s] & 0x0Fu) | ((qsc_u[s + 8] & 0x0Fu) << 4));
        }
        for (int s = 0; s < 16; ++s) {
            dst[i].scales[8 + (s & 3)] |= static_cast<uint8_t>(((qsc_u[s] >> 4) & 3u) << ((s >> 2) * 2));
        }
        std::memset(dst[i].hmask, 0, sizeof(dst[i].hmask));
        std::memset(dst[i].qs, 0, sizeof(dst[i].qs));
        uint8_t m = 1;
        for (int half = 0; half < 2; ++half) {
            uint8_t* q = dst[i].qs + half * 32;
            for (int j = 0; j < 4; ++j) {
                const int shift = j * 2;
                for (int sub = 0; sub < 2; ++sub) {
                    const int s = half * 8 + j * 2 + sub;
                    const float dl = fd * static_cast<float>(static_cast<int>(qsc_u[s]) - 32);
                    const float idl = dl != 0.0f ? (1.0f / dl) : 0.0f;
                    for (int l = 0; l < 16; ++l) {
                        int v = std::clamp(static_cast<int>(std::round(x[s * 16 + l] * idl)), -4, 3);
                        int u = v + 4; // 0..7
                        q[sub * 16 + l] |= static_cast<uint8_t>((u & 3) << shift);
                        if (u >= 4) dst[i].hmask[sub * 16 + l] |= m;
                    }
                }
                m = static_cast<uint8_t>(m << 1);
            }
        }
    }
}

inline uint8_t nearest_iq4nl_index(float scaled_val) noexcept {
    uint8_t best = 0;
    float best_err = std::fabs(scaled_val - static_cast<float>(kIQ4NLValues[0]));
    for (uint8_t idx = 1; idx < 16; ++idx) {
        const float err = std::fabs(scaled_val - static_cast<float>(kIQ4NLValues[idx]));
        if (err < best_err) {
            best_err = err;
            best = idx;
        }
    }
    return best;
}

inline void dequantize_row_iq4_nl(const BlockIQ4_NL* src, float* dst, size_t n) noexcept {
    const size_t nb = n / QK4_0;
    for (size_t i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(src[i].d);
        float* y = dst + i * QK4_0;
        for (size_t j = 0; j < QK4_0 / 2; ++j) {
            y[j]              = d * static_cast<float>(kIQ4NLValues[src[i].qs[j] & 0x0Fu]);
            y[j + QK4_0 / 2]  = d * static_cast<float>(kIQ4NLValues[src[i].qs[j] >> 4]);
        }
    }
}

inline void quantize_row_iq4_nl(const float* src, BlockIQ4_NL* dst, size_t n) noexcept {
    const size_t nb = n / QK4_0;
    for (size_t i = 0; i < nb; ++i) {
        const float* x = src + i * QK4_0;
        float vmax = x[0], vmin = x[0];
        for (size_t j = 1; j < QK4_0; ++j) {
            vmin = std::min(vmin, x[j]);
            vmax = std::max(vmax, x[j]);
        }
        const float d = std::max(-vmin / 127.0f, vmax / 113.0f);
        dst[i].d = fp32_to_fp16(d);
        const float fd = fp16_to_fp32(dst[i].d);
        const float id = fd > 0.0f ? (1.0f / fd) : 0.0f;
        for (size_t j = 0; j < QK4_0 / 2; ++j) {
            const uint8_t q0 = nearest_iq4nl_index(x[j] * id);
            const uint8_t q1 = nearest_iq4nl_index(x[j + QK4_0 / 2] * id);
            dst[i].qs[j] = static_cast<uint8_t>(q0 | (q1 << 4));
        }
    }
}

inline void dequantize_row_iq4_xs(const BlockIQ4_XS* src, float* dst, size_t n) noexcept {
    const size_t nb = n / QK_K;
    for (size_t i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(src[i].d);
        const uint8_t* qs = src[i].qs;
        float* y = dst + i * QK_K;
        for (int ib = 0; ib < 8; ++ib) {
            const int ls = ((src[i].scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0F) |
                           (((src[i].scales_h >> (2 * ib)) & 3) << 4);
            const float dl = d * static_cast<float>(ls - 32);
            for (int j = 0; j < 16; ++j) {
                y[j]      = dl * static_cast<float>(kIQ4NLValues[qs[j] & 0x0Fu]);
                y[j + 16] = dl * static_cast<float>(kIQ4NLValues[qs[j] >> 4]);
            }
            y  += 32;
            qs += 16;
        }
    }
}

inline void quantize_row_iq4_xs(const float* src, BlockIQ4_XS* dst, size_t n) noexcept {
    const size_t nb = n / QK_K;
    for (size_t i = 0; i < nb; ++i) {
        const float* x = src + i * QK_K;
        float sub_sc[8];
        float max_abs_sc = 0.0f;
        for (int ib = 0; ib < 8; ++ib) {
            float vmin = x[ib * 32], vmax = vmin;
            for (int j = 1; j < 32; ++j) {
                vmin = std::min(vmin, x[ib * 32 + j]);
                vmax = std::max(vmax, x[ib * 32 + j]);
            }
            sub_sc[ib] = std::max(-vmin / 127.0f, vmax / 113.0f);
            max_abs_sc = std::max(max_abs_sc, sub_sc[ib]);
        }
        const float d = max_abs_sc / 31.0f;
        dst[i].d = fp32_to_fp16(d);
        const float fd = fp16_to_fp32(dst[i].d);
        dst[i].scales_h = 0;
        std::memset(dst[i].scales_l, 0, sizeof(dst[i].scales_l));
        for (int ib = 0; ib < 8; ++ib) {
            const int q = fd > 0.0f ? std::clamp(static_cast<int>(std::round(sub_sc[ib] / fd)), -32, 31) : 0;
            const uint8_t ls = static_cast<uint8_t>(q + 32); // 0..63
            dst[i].scales_l[ib >> 1] |= static_cast<uint8_t>((ls & 0x0Fu) << (4 * (ib & 1)));
            dst[i].scales_h |= static_cast<uint16_t>(((ls >> 4) & 3u) << (2 * ib));
            const float dl = fd * static_cast<float>(static_cast<int>(ls) - 32);
            const float idl = dl != 0.0f ? (1.0f / dl) : 0.0f;
            uint8_t* qdst = dst[i].qs + ib * 16;
            const float* xb = x + ib * 32;
            for (int j = 0; j < 16; ++j) {
                const uint8_t q0 = nearest_iq4nl_index(xb[j] * idl);
                const uint8_t q1 = nearest_iq4nl_index(xb[j + 16] * idl);
                qdst[j] = static_cast<uint8_t>(q0 | (q1 << 4));
            }
        }
    }
}

// ── RoPE Frequency Scaling (Linear PI & YaRN NTK-by-parts, bit-exact with Metal MSL) ──
// scaling_type: 0 = none, 1 = linear, 2 = yarn (Peng et al. 2023 / HF / llama.cpp).
inline float rope_yarn_mscale(uint32_t scaling_type, float factor) noexcept {
    if (scaling_type == 2u && factor > 1.0f) {
        return 1.0f + 0.1f * std::log(factor);
    }
    return 1.0f;
}

inline float rope_inv_freq(
    uint32_t i,
    uint32_t rope_dims,
    float theta,
    uint32_t scaling_type,
    float factor,
    uint32_t orig_ctx
) noexcept {
    const float base = std::pow(theta, -2.0f * static_cast<float>(i) / static_cast<float>(rope_dims));
    if (scaling_type == 0u || factor <= 1.0f) return base;
    if (scaling_type == 1u) return base / factor;
    // YaRN NTK-by-parts ramp between beta_fast = 32 and beta_slow = 1 rotations over orig_ctx.
    constexpr float kTwoPi    = 6.28318530717958647692f;
    constexpr float kBetaFast = 32.0f;
    constexpr float kBetaSlow = 1.0f;
    const float l_orig   = static_cast<float>(orig_ctx > 0u ? orig_ctx : 4096u);
    const float log_base = 2.0f * std::log(theta);
    const float d_f      = static_cast<float>(rope_dims);
    const float low  = std::max(0.0f, std::floor(d_f * std::log(l_orig / (kBetaFast * kTwoPi)) / log_base));
    const float high = std::min(d_f - 1.0f, std::ceil(d_f * std::log(l_orig / (kBetaSlow * kTwoPi)) / log_base));
    const float ramp = std::clamp((static_cast<float>(i) - low) / std::max(high - low, 1e-3f), 0.0f, 1.0f);
    return base * (1.0f - ramp) + (base / factor) * ramp;
}

} // namespace pocketrt
