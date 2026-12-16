#include "p10a/kernels_cpu.hpp"
#include "p10a/thread_pool.hpp"

#include <cmath>
#include <cstring>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace p10a {

float fp16_to_fp32(uint16_t h) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_SCALAR_ARITHMETIC)
    __fp16 v;
    std::memcpy(&v, &h, sizeof(v));
    return static_cast<float>(v);
#else
    uint32_t sign = (h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            f = sign | ((exp + 112) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(out));
    return out;
#endif
}

uint16_t fp32_to_fp16(float f) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_SCALAR_ARITHMETIC)
    __fp16 v = static_cast<__fp16>(f);
    uint16_t h;
    std::memcpy(&h, &v, sizeof(h));
    return h;
#else
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t  exp  = ((x >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = (x >> 13) & 0x03FFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (exp << 10) | mant);
#endif
}

void quantize_row_q8_0(const float* x, BlockQ8_0* out, uint32_t K) {
    const uint32_t nb = K / 32;
    for (uint32_t b = 0; b < nb; ++b) {
        const float* xb = x + b * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            float a = std::fabs(xb[i]);
            if (a > amax) amax = a;
        }
        float scale = (amax > 1e-8f) ? (amax / 127.0f) : 1.0f;
        float inv = 1.0f / scale;
        out[b].scale = scale;
        for (int i = 0; i < 32; ++i) {
            int32_t q = static_cast<int32_t>(std::lrintf(xb[i] * inv));
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            out[b].qs[i] = static_cast<int8_t>(q);
        }
    }
}

// ============================================================================
// Reference Scalar Kernels
// ============================================================================
void gemv_q4_0_scalar(const BlockQ4_0* W, const float* x, float* y, uint32_t M, uint32_t K) {
    const uint32_t nb = K / 32;
    for (uint32_t row = 0; row < M; ++row) {
        const BlockQ4_0* wb = W + row * nb;
        float sum = 0.0f;
        for (uint32_t b = 0; b < nb; ++b) {
            float scale = fp16_to_fp32(wb[b].scale_fp16);
            const float* xb = x + b * 32;
            float bsum = 0.0f;
            for (int i = 0; i < 16; ++i) {
                uint8_t byte = wb[b].qs[i];
                int8_t q0 = static_cast<int8_t>(byte & 0x0F) - 8;
                int8_t q1 = static_cast<int8_t>(byte >> 4) - 8;
                bsum += static_cast<float>(q0) * xb[i] + static_cast<float>(q1) * xb[i + 16];
            }
            sum += bsum * scale;
        }
        y[row] = sum;
    }
}

void gemv_q2_lut_scalar(const BlockQ2_LUT* W, const float* x, float* y, uint32_t M, uint32_t K) {
    const uint32_t nb = K / 32;
    for (uint32_t row = 0; row < M; ++row) {
        const BlockQ2_LUT* wb = W + row * nb;
        float sum = 0.0f;
        for (uint32_t b = 0; b < nb; ++b) {
            float scale = fp16_to_fp32(wb[b].scale_fp16);
            const float* xb = x + b * 32;
            float bsum = 0.0f;
            for (int i = 0; i < 32; ++i) {
                int byte_idx = i >> 3;
                int bit_idx  = i & 7;
                int b0 = (wb[b].lo_plane[byte_idx] >> bit_idx) & 1;
                int b1 = (wb[b].hi_plane[byte_idx] >> bit_idx) & 1;
                int code = b0 | (b1 << 1); // 0..3 -> weight = 2*code - 3 in {-3, -1, +1, +3}
                float w = static_cast<float>(2 * code - 3);
                bsum += w * xb[i];
            }
            sum += bsum * scale;
        }
        y[row] = sum;
    }
}

void rmsnorm_scalar(const float* x, const float* weight, float* out, uint32_t N, float eps) {
    float ss = 0.0f;
    for (uint32_t i = 0; i < N; ++i) ss += x[i] * x[i];
    float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(N) + eps);
    for (uint32_t i = 0; i < N; ++i) out[i] = x[i] * inv_rms * weight[i];
}

void rope_scalar(float* vec, uint32_t num_heads, uint32_t head_dim, uint32_t pos, float theta) {
    const uint32_t half = head_dim / 2;
    for (uint32_t h = 0; h < num_heads; ++h) {
        float* vh = vec + h * head_dim;
        for (uint32_t i = 0; i < half; ++i) {
            float freq = 1.0f / std::pow(theta, static_cast<float>(2 * i) / static_cast<float>(head_dim));
            float angle = static_cast<float>(pos) * freq;
            float c = std::cos(angle);
            float s = std::sin(angle);
            float x0 = vh[i];
            float x1 = vh[i + half];
            vh[i]        = x0 * c - x1 * s;
            vh[i + half] = x0 * s + x1 * c;
        }
    }
}

void swiglu_scalar(const float* gate, const float* up, float* out, uint32_t N) {
    for (uint32_t i = 0; i < N; ++i) {
        float g = gate[i];
        float silu = g / (1.0f + std::exp(-g));
        out[i] = silu * up[i];
    }
}

void softmax_scalar(float* x, uint32_t N) {
    float max_v = x[0];
    for (uint32_t i = 1; i < N; ++i) if (x[i] > max_v) max_v = x[i];
    float sum = 0.0f;
    for (uint32_t i = 0; i < N; ++i) {
        x[i] = std::exp(x[i] - max_v);
        sum += x[i];
    }
    float inv = 1.0f / sum;
    for (uint32_t i = 0; i < N; ++i) x[i] *= inv;
}

// ============================================================================
// Optimized ARM NEON Kernels (Tensor G4: Cortex-X4 & Cortex-A720)
// ============================================================================
void gemv_q4_0_neon_sdot(
    const BlockQ4_0* W, const BlockQ8_0* x_q8, float* y,
    uint32_t row_begin, uint32_t row_end, uint32_t K) {

    const uint32_t nb = K / 32;

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
    const int8x16_t  bias_8  = vdupq_n_s8(8);

    for (uint32_t row = row_begin; row < row_end; ++row) {
        const BlockQ4_0* wb = W + static_cast<size_t>(row) * nb;
        float sum = 0.0f;

        for (uint32_t b = 0; b < nb; ++b) {
            // Prefetch 4 blocks ahead into L1
            __builtin_prefetch(wb + b + 4, 0, 0);

            uint8x16_t packed = vld1q_u8(wb[b].qs);
            int8x16_t w_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(packed, mask_lo)), bias_8);
            int8x16_t w_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), bias_8);

            int8x16_t x_lo = vld1q_s8(x_q8[b].qs);
            int8x16_t x_hi = vld1q_s8(x_q8[b].qs + 16);

            int32x4_t acc = vdupq_n_s32(0);
            acc = vdotq_s32(acc, w_lo, x_lo);
            acc = vdotq_s32(acc, w_hi, x_hi);

            int32_t dot = vaddvq_s32(acc);
            sum += static_cast<float>(dot) * fp16_to_fp32(wb[b].scale_fp16) * x_q8[b].scale;
        }
        y[row] = sum;
    }
#else
    // Fallback for non-dotprod builds
    for (uint32_t row = row_begin; row < row_end; ++row) {
        const BlockQ4_0* wb = W + static_cast<size_t>(row) * nb;
        float sum = 0.0f;
        for (uint32_t b = 0; b < nb; ++b) {
            int32_t dot = 0;
            for (int i = 0; i < 16; ++i) {
                int8_t q0 = static_cast<int8_t>(wb[b].qs[i] & 0x0F) - 8;
                int8_t q1 = static_cast<int8_t>(wb[b].qs[i] >> 4) - 8;
                dot += q0 * x_q8[b].qs[i] + q1 * x_q8[b].qs[i + 16];
            }
            sum += static_cast<float>(dot) * fp16_to_fp32(wb[b].scale_fp16) * x_q8[b].scale;
        }
        y[row] = sum;
    }
#endif
}

// Build 16-entry signed LUT for each group of 4 activations x[4g..4g+3].
// For a 4-bit bit-plane index idx in [0..15]:
// bit k == 1 -> +x[k], bit k == 0 -> -x[k].
// Then for 2-bit weight w = 2*(b0 + 2*b1) - 3 = (2*b0 - 1) + 2*(2*b1 - 1):
// sum(w_k * x_k) == LUT[lo_nibble] + 2 * LUT[hi_nibble] !
// This exact bit-plane identity eliminates all multiplications in the inner GEMV loop.
void build_lut_4x_int16(const float* x, int16_t* lut_out, float* group_scales, uint32_t K) {
    const uint32_t ng = K / 4;
    for (uint32_t g = 0; g < ng; ++g) {
        const float* xg = x + g * 4;
        float max_sum = std::fabs(xg[0]) + std::fabs(xg[1]) + std::fabs(xg[2]) + std::fabs(xg[3]);
        float scale = (max_sum > 1e-8f) ? (max_sum / 10000.0f) : 1.0f;
        float inv = 1.0f / scale;
        group_scales[g] = scale;

        int16_t* tbl = lut_out + g * 16;
        for (int idx = 0; idx < 16; ++idx) {
            float s = 0.0f;
            s += (idx & 1) ? xg[0] : -xg[0];
            s += (idx & 2) ? xg[1] : -xg[1];
            s += (idx & 4) ? xg[2] : -xg[2];
            s += (idx & 8) ? xg[3] : -xg[3];
            tbl[idx] = static_cast<int16_t>(std::lrintf(s * inv));
        }
    }
}

void gemv_q2_lut_neon_tbl(
    const BlockQ2_LUT* W, const int16_t* lut, const float* group_scales, float* y,
    uint32_t row_begin, uint32_t row_end, uint32_t K) {

    const uint32_t nb = K / 32; // 8 groups of 4 weights per block

    for (uint32_t row = row_begin; row < row_end; ++row) {
        const BlockQ2_LUT* wb = W + static_cast<size_t>(row) * nb;
        float sum = 0.0f;

        for (uint32_t b = 0; b < nb; ++b) {
            __builtin_prefetch(wb + b + 6, 0, 0);
            float w_scale = fp16_to_fp32(wb[b].scale_fp16);
            float bsum = 0.0f;

            // 8 nibbles (4 bytes) per 32-weight block.
            // Stage 2 TODO: pack 16 groups into int8 LUTs to execute 16 parallel lookups
            // in a single vqtbl1q_s8 instruction (T-MAC style).
            for (int byte_i = 0; byte_i < 4; ++byte_i) {
                uint8_t lo_b = wb[b].lo_plane[byte_i];
                uint8_t hi_b = wb[b].hi_plane[byte_i];

                uint32_t g0 = b * 8 + byte_i * 2;
                uint32_t g1 = g0 + 1;

                const int16_t* t0 = lut + g0 * 16;
                const int16_t* t1 = lut + g1 * 16;

                int32_t v0 = static_cast<int32_t>(t0[lo_b & 0x0F]) +
                             2 * static_cast<int32_t>(t0[hi_b & 0x0F]);
                int32_t v1 = static_cast<int32_t>(t1[lo_b >> 4]) +
                             2 * static_cast<int32_t>(t1[hi_b >> 4]);

                bsum += static_cast<float>(v0) * group_scales[g0] +
                        static_cast<float>(v1) * group_scales[g1];
            }
            sum += bsum * w_scale;
        }
        y[row] = sum;
    }
}

void rmsnorm_neon(const float* x, const float* weight, float* out, uint32_t N, float eps) {
#if defined(__aarch64__)
    float32x4_t vss = vdupq_n_f32(0.0f);
    uint32_t i = 0;
    for (; i + 4 <= N; i += 4) {
        float32x4_t vx = vld1q_f32(x + i);
        vss = vfmaq_f32(vss, vx, vx);
    }
    float ss = vaddvq_f32(vss);
    for (; i < N; ++i) ss += x[i] * x[i];

    float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(N) + eps);
    float32x4_t vinv = vdupq_n_f32(inv_rms);

    i = 0;
    for (; i + 4 <= N; i += 4) {
        float32x4_t vx = vld1q_f32(x + i);
        float32x4_t vw = vld1q_f32(weight + i);
        vst1q_f32(out + i, vmulq_f32(vmulq_f32(vx, vinv), vw));
    }
    for (; i < N; ++i) out[i] = x[i] * inv_rms * weight[i];
#else
    rmsnorm_scalar(x, weight, out, N, eps);
#endif
}

void swiglu_neon(const float* gate, const float* up, float* out, uint32_t N) {
    swiglu_scalar(gate, up, out, N);
}

void matvec_q4_0(
    ThreadPool& pool, const BlockQ4_0* W, const BlockQ8_0* x_q8, float* y,
    uint32_t M, uint32_t K) {
    pool.parallel_for_tiles(M, 32, [&](uint32_t r0, uint32_t r1) {
        gemv_q4_0_neon_sdot(W, x_q8, y, r0, r1, K);
    });
}

void matvec_q2_lut(
    ThreadPool& pool, const BlockQ2_LUT* W, const int16_t* lut, const float* group_scales, float* y,
    uint32_t M, uint32_t K) {
    pool.parallel_for_tiles(M, 32, [&](uint32_t r0, uint32_t r1) {
        gemv_q2_lut_neon_tbl(W, lut, group_scales, y, r0, r1, K);
    });
}

} // namespace p10a
