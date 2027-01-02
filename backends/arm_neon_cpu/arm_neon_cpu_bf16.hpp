#pragma once

#include "../../core/internal/quant_types.hpp"
#include <cstdint>

namespace pocketrt {

bool has_runtime_arm_bf16_fp16() noexcept;

#if defined(__aarch64__) || defined(_M_ARM64)
float dot_f16_f32_fp16hw(const uint16_t* w, const float* x, uint32_t n) noexcept;
void  dequantize_row_f16_fp16hw(const uint16_t* src, float* dst, uint32_t n) noexcept;

// Pack FP32 X[M, K] into cache-line-aligned 8x4 BF16 panels for 8x8 ARMv8.6 BFMMLA GEMM.
// Required output elements: ((M + 7) / 8) * ((K + 3) / 4) * 32 uint16_t values.
void pack_x_f32_to_bf16_panels(const float* x, uint16_t* x_pack, uint32_t M, uint32_t K) noexcept;

// Execute 8x8 BFMMLA GEMM (Y[M, out_dim] = X[M, in_dim] * W^T[in_dim, out_dim]) for output rows [r0, r1).
// Supports all 7 PocketRT TensorTypes (BF16, F16, F32, Q4_0, Q8_0, Q4_K, Q6_K) with zero heap allocations.
void bfmmla_gemm_strip(
    TensorType w_type,
    const void* w_data,
    const uint16_t* x_pack,
    float* y,
    uint32_t M,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t r0,
    uint32_t r1,
    float alpha = 1.0f
) noexcept;

// Strided FP32-row GEMM (C[M, N] = alpha * A[M, K] * B[N, K]^T) via 8x8 BFMMLA (for ViT QK^T / PV!).
void bfmmla_sgemm_nt_strided(
    const float* A, uint32_t lda,
    const float* B, uint32_t ldb,
    float* C, uint32_t ldc,
    uint32_t M, uint32_t N, uint32_t K,
    float alpha,
    uint16_t* a_pack_scratch
) noexcept;

// Strided FP32-row GEMM (C[M, N] = A[M, K] * B[K, N]) via 8x8 BFMMLA (for ViT P*V!).
void bfmmla_sgemm_nn_strided(
    const float* A, uint32_t lda,
    const float* B, uint32_t ldb,
    float* C, uint32_t ldc,
    uint32_t M, uint32_t N, uint32_t K,
    uint16_t* a_pack_scratch
) noexcept;
#endif

} // namespace pocketrt
