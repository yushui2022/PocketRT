#pragma once

#include "../../core/internal/quant_types.hpp"
#include <cstdint>

namespace pocketrt {

bool has_runtime_arm_dotprod() noexcept;
bool has_runtime_arm_i8mm() noexcept;

#if defined(__aarch64__) || defined(_M_ARM64)
float dot_q8_0_q8_0_1r_dp(const BlockQ8_0* w, const BlockQ8_0* x, const float* xd, uint32_t nb) noexcept;
void  dot_q8_0_q8_0_2r_dp(const BlockQ8_0* w0, const BlockQ8_0* w1, const BlockQ8_0* x, const float* xd, uint32_t nb, float& out0, float& out1) noexcept;
void  dot_q8_0_q8_0_4r_dp(const BlockQ8_0* w0, const BlockQ8_0* w1, const BlockQ8_0* w2, const BlockQ8_0* w3,
                          const BlockQ8_0* x, const float* xd, uint32_t nb, float& out0, float& out1, float& out2, float& out3) noexcept;
void  dot_q8_0_q8_0_2m_dp(const BlockQ8_0* w, const BlockQ8_0* x0, const BlockQ8_0* x1, const float* xd0, const float* xd1, uint32_t nb, float out[2]) noexcept;
void  dot_q8_0_q8_0_4m_dp(const BlockQ8_0* w, const BlockQ8_0* x0, const BlockQ8_0* x1, const BlockQ8_0* x2, const BlockQ8_0* x3,
                          const float* xd0, const float* xd1, const float* xd2, const float* xd3, uint32_t nb, float out[4]) noexcept;

float dot_q4_0_q8_0_1r_dp(const BlockQ4_0* w, const BlockQ8_0* x, const float* xd, uint32_t nb) noexcept;
void  dot_q4_0_q8_0_2r_dp(const BlockQ4_0* w0, const BlockQ4_0* w1, const BlockQ8_0* x, const float* xd, uint32_t nb, float& out0, float& out1) noexcept;
void  dot_q4_0_q8_0_4r_dp(const BlockQ4_0* w0, const BlockQ4_0* w1, const BlockQ4_0* w2, const BlockQ4_0* w3,
                          const BlockQ8_0* x, const float* xd, uint32_t nb, float& out0, float& out1, float& out2, float& out3) noexcept;
void  dot_q4_0_q8_0_2m_dp(const BlockQ4_0* w, const BlockQ8_0* x0, const BlockQ8_0* x1, const float* xd0, const float* xd1, uint32_t nb, float out[2]) noexcept;
void  dot_q4_0_q8_0_4m_dp(const BlockQ4_0* w, const BlockQ8_0* x0, const BlockQ8_0* x1, const BlockQ8_0* x2, const BlockQ8_0* x3,
                          const float* xd0, const float* xd1, const float* xd2, const float* xd3, uint32_t nb, float out[4]) noexcept;

float dot_q4_k_q8_0_1r_dp(const BlockQ4_K* w, const BlockQ8_0* x, const float* xd, const float* xds, uint32_t nb256) noexcept;
void  dot_q4_k_q8_0_2r_dp(const BlockQ4_K* w0, const BlockQ4_K* w1, const BlockQ8_0* x, const float* xd, const float* xds,
                          uint32_t nb256, float& out0, float& out1) noexcept;
void  dot_q4_k_q8_0_4r_dp(const BlockQ4_K* w0, const BlockQ4_K* w1, const BlockQ4_K* w2, const BlockQ4_K* w3,
                          const BlockQ8_0* x, const float* xd, const float* xds,
                          uint32_t nb256, float& out0, float& out1, float& out2, float& out3) noexcept;
void  dot_q4_k_q8_0_4m_dp(const BlockQ4_K* w, const BlockQ8_0* x0, const BlockQ8_0* x1, const BlockQ8_0* x2, const BlockQ8_0* x3,
                          const float* xd0, const float* xd1, const float* xd2, const float* xd3,
                          const float* xds0, const float* xds1, const float* xds2, const float* xds3,
                          uint32_t nb256, float out[4]) noexcept;

float dot_q6_k_q8_0_1r_dp(const BlockQ6_K* w, const BlockQ8_0* x, const float* xd, uint32_t nb256) noexcept;
void  dot_q6_k_q8_0_2r_dp(const BlockQ6_K* w0, const BlockQ6_K* w1, const BlockQ8_0* x, const float* xd, uint32_t nb256, float& out0, float& out1) noexcept;
void  dot_q6_k_q8_0_4r_dp(const BlockQ6_K* w0, const BlockQ6_K* w1, const BlockQ6_K* w2, const BlockQ6_K* w3,
                          const BlockQ8_0* x, const float* xd, uint32_t nb256, float& out0, float& out1, float& out2, float& out3) noexcept;
void  dot_q6_k_q8_0_4m_dp(const BlockQ6_K* w, const BlockQ8_0* x0, const BlockQ8_0* x1, const BlockQ8_0* x2, const BlockQ8_0* x3,
                          const float* xd0, const float* xd1, const float* xd2, const float* xd3, uint32_t nb256, float out[4]) noexcept;

float dot_q2_k_q8_0_1r_dp(const BlockQ2_K* w, const BlockQ8_0* x, const float* xd, uint32_t nb256) noexcept;
void  dot_q2_k_q8_0_2r_dp(const BlockQ2_K* w0, const BlockQ2_K* w1, const BlockQ8_0* x, const float* xd, uint32_t nb256, float& out0, float& out1) noexcept;
float dot_q3_k_q8_0_1r_dp(const BlockQ3_K* w, const BlockQ8_0* x, const float* xd, uint32_t nb256) noexcept;
void  dot_q3_k_q8_0_2r_dp(const BlockQ3_K* w0, const BlockQ3_K* w1, const BlockQ8_0* x, const float* xd, uint32_t nb256, float& out0, float& out1) noexcept;
float dot_iq4_nl_q8_0_1r_dp(const BlockIQ4_NL* w, const BlockQ8_0* x, const float* xd, uint32_t nb) noexcept;
void  dot_iq4_nl_q8_0_2r_dp(const BlockIQ4_NL* w0, const BlockIQ4_NL* w1, const BlockQ8_0* x, const float* xd, uint32_t nb, float& out0, float& out1) noexcept;
float dot_iq4_xs_q8_0_1r_dp(const BlockIQ4_XS* w, const BlockQ8_0* x, const float* xd, uint32_t nb256) noexcept;
void  dot_iq4_xs_q8_0_2r_dp(const BlockIQ4_XS* w0, const BlockIQ4_XS* w1, const BlockQ8_0* x, const float* xd, uint32_t nb256, float& out0, float& out1) noexcept;
float dot_turbo3_q8_0_1r_dp(const BlockTurbo3* w, const BlockQ8_0* x, const float* xd, uint32_t nb) noexcept;
#endif

} // namespace pocketrt
