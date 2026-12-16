#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "p10a/format.hpp"
#include "p10a/kernels_cpu.hpp"
#include "p10a/thread_pool.hpp"

static double cosine_similarity(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na  += static_cast<double>(a[i]) * a[i];
        nb  += static_cast<double>(b[i]) * b[i];
    }
    return dot / (std::sqrt(na * nb) + 1e-12);
}

int main() {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::uniform_int_distribution<int> byte_dist(0, 255);

    const uint32_t M = 256, K = 512;
    const uint32_t nb = K / 32;

    std::vector<float> x(K);
    for (auto& v : x) v = dist(rng);

    // 1. Test RMSNorm NEON vs Scalar
    {
        std::vector<float> w(K), y_ref(K), y_opt(K);
        for (auto& v : w) v = 0.5f + std::fabs(dist(rng));
        p10a::rmsnorm_scalar(x.data(), w.data(), y_ref.data(), K, 1e-5f);
        p10a::rmsnorm_neon(x.data(), w.data(), y_opt.data(), K, 1e-5f);

        float max_err = 0.0f;
        for (uint32_t i = 0; i < K; ++i) {
            float e = std::fabs(y_ref[i] - y_opt[i]);
            if (e > max_err) max_err = e;
        }
        std::printf("[TEST] rmsnorm_neon:   max_err=%.2e %s\n", max_err, max_err < 1e-5f ? "PASS" : "FAIL");
        if (max_err >= 1e-5f) return 1;
    }

    // 2. Test Q4_0 NEON sdot vs Scalar FP32
    {
        std::vector<p10a::BlockQ4_0> W(M * nb);
        for (auto& b : W) {
            b.scale_fp16 = p10a::fp32_to_fp16(0.05f + 0.05f * std::fabs(dist(rng)));
            for (int i = 0; i < 16; ++i) b.qs[i] = static_cast<uint8_t>(byte_dist(rng));
        }
        std::vector<float> y_ref(M), y_opt(M);
        p10a::gemv_q4_0_scalar(W.data(), x.data(), y_ref.data(), M, K);

        std::vector<p10a::BlockQ8_0> x_q8(nb);
        p10a::quantize_row_q8_0(x.data(), x_q8.data(), K);
        p10a::gemv_q4_0_neon_sdot(W.data(), x_q8.data(), y_opt.data(), 0, M, K);

        double cos_sim = cosine_similarity(y_ref, y_opt);
        std::printf("[TEST] gemv_q4_0_neon: cos_sim=%.6f %s\n", cos_sim, cos_sim > 0.999 ? "PASS" : "FAIL");
        if (cos_sim <= 0.999) return 1;
    }

    // 3. Test Q2_LUT NEON vs Scalar FP32
    {
        std::vector<p10a::BlockQ2_LUT> W(M * nb);
        for (auto& b : W) {
            b.scale_fp16 = p10a::fp32_to_fp16(0.05f + 0.05f * std::fabs(dist(rng)));
            for (int i = 0; i < 4; ++i) {
                b.lo_plane[i] = static_cast<uint8_t>(byte_dist(rng));
                b.hi_plane[i] = static_cast<uint8_t>(byte_dist(rng));
            }
        }
        std::vector<float> y_ref(M), y_opt(M);
        p10a::gemv_q2_lut_scalar(W.data(), x.data(), y_ref.data(), M, K);

        std::vector<int16_t> lut((K / 4) * 16);
        std::vector<float> scales(K / 4);
        p10a::build_lut_4x_int16(x.data(), lut.data(), scales.data(), K);
        p10a::gemv_q2_lut_neon_tbl(W.data(), lut.data(), scales.data(), y_opt.data(), 0, M, K);

        double cos_sim = cosine_similarity(y_ref, y_opt);
        std::printf("[TEST] gemv_q2_lut:    cos_sim=%.6f %s\n", cos_sim, cos_sim > 0.9999 ? "PASS" : "FAIL");
        if (cos_sim <= 0.9999) return 1;
    }

    std::printf("ALL PARITY TESTS PASSED.\n");
    return 0;
}
