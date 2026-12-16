#pragma once

#include <cstdint>
#include <cstddef>
#include "p10a/format.hpp"

namespace p10a {

class ThreadPool;

// IEEE 754 binary16 <-> float32 conversion helpers
float    fp16_to_fp32(uint16_t h);
uint16_t fp32_to_fp16(float f);

// Quantize FP32 activation vector x[K] into symmetric INT8 blocks of 32 (for Q4_0 sdot GEMV).
struct BlockQ8_0 {
    float  scale;
    int8_t qs[32];
};

void quantize_row_q8_0(const float* x, BlockQ8_0* out, uint32_t K);

// --- Reference Scalar Kernels (used by p10a_test for parity verification) ---
void gemv_q4_0_scalar(
    const BlockQ4_0* W, const float* x, float* y,
    uint32_t M, uint32_t K);

void gemv_q2_lut_scalar(
    const BlockQ2_LUT* W, const float* x, float* y,
    uint32_t M, uint32_t K);

void rmsnorm_scalar(const float* x, const float* weight, float* out, uint32_t N, float eps);
void rope_scalar(float* vec, uint32_t num_heads, uint32_t head_dim, uint32_t pos, float theta);
void swiglu_scalar(const float* gate, const float* up, float* out, uint32_t N);
void softmax_scalar(float* x, uint32_t N);

// --- Optimized ARM NEON Kernels for Tensor G4 (Cortex-X4 + Cortex-A720) ---
// Q4_0 x Q8_0 GEMV using ARMv8.2+ sdot (vdotq_s32)
void gemv_q4_0_neon_sdot(
    const BlockQ4_0* W, const BlockQ8_0* x_q8, float* y,
    uint32_t row_begin, uint32_t row_end, uint32_t K);

// T-MAC style 2-bit LUT GEMV using ARM NEON vqtbl1q_s8 (TBL)
// Precomputes 16-entry LUT per 4 activations, then accumulates via TBL without multiplies.
void build_lut_4x_int16(const float* x, int16_t* lut_out, float* group_scales, uint32_t K);

void gemv_q2_lut_neon_tbl(
    const BlockQ2_LUT* W, const int16_t* lut, const float* group_scales, float* y,
    uint32_t row_begin, uint32_t row_end, uint32_t K);

void rmsnorm_neon(const float* x, const float* weight, float* out, uint32_t N, float eps);
void swiglu_neon(const float* gate, const float* up, float* out, uint32_t N);

// Parallel dispatchers using ThreadPool
void matvec_q4_0(
    ThreadPool& pool, const BlockQ4_0* W, const BlockQ8_0* x_q8, float* y,
    uint32_t M, uint32_t K);

void matvec_q2_lut(
    ThreadPool& pool, const BlockQ2_LUT* W, const int16_t* lut, const float* group_scales, float* y,
    uint32_t M, uint32_t K);

} // namespace p10a
