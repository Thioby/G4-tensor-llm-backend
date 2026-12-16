#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>

#include "p10a/format.hpp"
#include "p10a/kernels_cpu.hpp"
#include "p10a/memory.hpp"
#include "p10a/thread_pool.hpp"
#include "p10a/topology.hpp"

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

using Clock = std::chrono::steady_clock;

static double bench_stream_read_gbs(const std::vector<int>& cores, size_t total_bytes, int iters) {
    uint8_t* buf = static_cast<uint8_t*>(p10a::aligned_alloc_64(total_bytes));
    if (!buf) return 0.0;
    std::memset(buf, 1, total_bytes);

    p10a::ThreadPool pool(cores);
    const uint32_t num_chunks = static_cast<uint32_t>(total_bytes / 4096);
    volatile uint64_t sink = 0;

    // Warmup
    pool.parallel_for_tiles(num_chunks, 64, [&](uint32_t c0, uint32_t c1) {
        uint64_t acc = 0;
        const uint64_t* p = reinterpret_cast<const uint64_t*>(buf + static_cast<size_t>(c0) * 4096);
        size_t count = static_cast<size_t>(c1 - c0) * (4096 / 8);
        for (size_t i = 0; i < count; i += 8) acc += p[i];
        sink ^= acc;
    });

    auto t0 = Clock::now();
    for (int it = 0; it < iters; ++it) {
        pool.parallel_for_tiles(num_chunks, 64, [&](uint32_t c0, uint32_t c1) {
#if defined(__aarch64__)
            uint64x2_t v0 = vdupq_n_u64(0), v1 = vdupq_n_u64(0);
            uint64x2_t v2 = vdupq_n_u64(0), v3 = vdupq_n_u64(0);
            const uint64_t* p = reinterpret_cast<const uint64_t*>(buf + static_cast<size_t>(c0) * 4096);
            size_t count = static_cast<size_t>(c1 - c0) * (4096 / 8);
            for (size_t i = 0; i < count; i += 8) {
                v0 = vaddq_u64(v0, vld1q_u64(p + i));
                v1 = vaddq_u64(v1, vld1q_u64(p + i + 2));
                v2 = vaddq_u64(v2, vld1q_u64(p + i + 4));
                v3 = vaddq_u64(v3, vld1q_u64(p + i + 6));
            }
            v0 = vaddq_u64(vaddq_u64(v0, v1), vaddq_u64(v2, v3));
            sink ^= (vgetq_lane_u64(v0, 0) + vgetq_lane_u64(v0, 1));
#else
            uint64_t acc = 0;
            const uint64_t* p = reinterpret_cast<const uint64_t*>(buf + static_cast<size_t>(c0) * 4096);
            size_t count = static_cast<size_t>(c1 - c0) * (4096 / 8);
            for (size_t i = 0; i < count; i += 4) acc += p[i] + p[i+1] + p[i+2] + p[i+3];
            sink ^= acc;
#endif
        });
    }
    auto t1 = Clock::now();
    p10a::aligned_free_64(buf);

    double sec = std::chrono::duration<double>(t1 - t0).count();
    return (static_cast<double>(total_bytes) * iters) / (sec * 1e9);
}

static double bench_q4_gemv_gbs(const std::vector<int>& cores, uint32_t M, uint32_t K, int iters) {
    const size_t num_blocks = static_cast<size_t>(M) * (K / 32);
    const size_t w_bytes = num_blocks * sizeof(p10a::BlockQ4_0);
    auto* W = static_cast<p10a::BlockQ4_0*>(p10a::aligned_alloc_64(w_bytes));
    std::memset(W, 0x3C, w_bytes);

    std::vector<float> x(K, 0.1f), y(M, 0.0f);
    std::vector<p10a::BlockQ8_0> x_q8(K / 32);
    p10a::quantize_row_q8_0(x.data(), x_q8.data(), K);

    p10a::ThreadPool pool(cores);
    p10a::matvec_q4_0(pool, W, x_q8.data(), y.data(), M, K); // warmup

    auto t0 = Clock::now();
    for (int i = 0; i < iters; ++i) {
        p10a::matvec_q4_0(pool, W, x_q8.data(), y.data(), M, K);
    }
    auto t1 = Clock::now();
    p10a::aligned_free_64(W);

    double sec = std::chrono::duration<double>(t1 - t0).count();
    return (static_cast<double>(w_bytes) * iters) / (sec * 1e9);
}

static double bench_q2_lut_gemv_gbs(const std::vector<int>& cores, uint32_t M, uint32_t K, int iters) {
    const size_t num_blocks = static_cast<size_t>(M) * (K / 32);
    const size_t w_bytes = num_blocks * sizeof(p10a::BlockQ2_LUT);
    auto* W = static_cast<p10a::BlockQ2_LUT*>(p10a::aligned_alloc_64(w_bytes));
    std::memset(W, 0x55, w_bytes);

    std::vector<float> x(K, 0.1f), y(M, 0.0f);
    std::vector<int16_t> lut((K / 4) * 16);
    std::vector<float> scales(K / 4);
    p10a::build_lut_4x_int16(x.data(), lut.data(), scales.data(), K);

    p10a::ThreadPool pool(cores);
    p10a::matvec_q2_lut(pool, W, lut.data(), scales.data(), y.data(), M, K); // warmup

    auto t0 = Clock::now();
    for (int i = 0; i < iters; ++i) {
        p10a::matvec_q2_lut(pool, W, lut.data(), scales.data(), y.data(), M, K);
    }
    auto t1 = Clock::now();
    p10a::aligned_free_64(W);

    double sec = std::chrono::duration<double>(t1 - t0).count();
    return (static_cast<double>(w_bytes) * iters) / (sec * 1e9);
}

int main(int argc, char** argv) {
    bool json_mode = (argc > 1 && std::strcmp(argv[1], "--json") == 0);
    auto topo = p10a::detect_topology();
    auto mem  = p10a::query_memory_status();
    float temp_start = p10a::read_max_thermal_c();

    // 256 MB stream buffer (exceeds L2/SLC cache to measure true LPDDR5X DRAM bandwidth)
    const size_t stream_bytes = 256ULL * 1024 * 1024;
    std::vector<int> all_ids;
    for (const auto& c : topo.all_cores) all_ids.push_back(c.cpu_id);

    double bw_big    = topo.big_cores.empty() ? 0.0 : bench_stream_read_gbs(topo.big_cores, stream_bytes, 6);
    double bw_decode = bench_stream_read_gbs(topo.decode_cores, stream_bytes, 6);
    double bw_all    = bench_stream_read_gbs(all_ids, stream_bytes, 6);

    // 3B FFN-like matrix: 8192 x 3072
    double q4_gbs  = bench_q4_gemv_gbs(topo.decode_cores, 8192, 3072, 20);
    double lut_gbs = bench_q2_lut_gemv_gbs(topo.decode_cores, 8192, 3072, 20);
    float temp_end = p10a::read_max_thermal_c();

    if (json_mode) {
        std::printf("{\n");
        std::printf("  \"page_size\": %zu,\n", topo.page_size);
        std::printf("  \"num_cores\": %zu,\n", topo.all_cores.size());
        std::printf("  \"decode_cores_count\": %zu,\n", topo.decode_cores.size());
        std::printf("  \"isa\": {\"asimddp\": %s, \"i8mm\": %s, \"fp16\": %s, \"sve\": %s, \"sve2\": %s, \"sme\": %s},\n",
            topo.features.asimddp ? "true" : "false",
            topo.features.i8mm ? "true" : "false",
            topo.features.fphp ? "true" : "false",
            topo.features.sve ? "true" : "false",
            topo.features.sve2 ? "true" : "false",
            topo.features.sme ? "true" : "false");
        std::printf("  \"mem_total_mb\": %.1f,\n", mem.mem_total_kb / 1024.0);
        std::printf("  \"mem_available_mb\": %.1f,\n", mem.mem_available_kb / 1024.0);
        std::printf("  \"bw_big_gbs\": %.2f,\n", bw_big);
        std::printf("  \"bw_decode_cluster_gbs\": %.2f,\n", bw_decode);
        std::printf("  \"bw_all_cores_gbs\": %.2f,\n", bw_all);
        std::printf("  \"gemv_q4_0_gbs\": %.2f,\n", q4_gbs);
        std::printf("  \"gemv_q2_lut_gbs\": %.2f,\n", lut_gbs);
        std::printf("  \"temp_start_c\": %.1f,\n", temp_start);
        std::printf("  \"temp_end_c\": %.1f\n", temp_end);
        std::printf("}\n");
    } else {
        std::printf("=== Pixel 10a (Tensor G4) Stage 1 Calibration ===\n");
        std::printf("Page size:      %zu bytes\n", topo.page_size);
        std::printf("RAM Total/Avl:  %.0f MB / %.0f MB\n", mem.mem_total_kb / 1024.0, mem.mem_available_kb / 1024.0);
        std::printf("ISA flags:      dotprod=%d i8mm=%d fp16=%d sve=%d sve2=%d sme=%d\n",
            topo.features.asimddp, topo.features.i8mm, topo.features.fphp,
            topo.features.sve, topo.features.sve2, topo.features.sme);
        std::printf("Cores total=%zu | Big=%zu Mid=%zu Little=%zu | Decode pool=%zu\n",
            topo.all_cores.size(), topo.big_cores.size(), topo.mid_cores.size(),
            topo.little_cores.size(), topo.decode_cores.size());
        std::printf("-------------------------------------------------\n");
        std::printf("Stream Read (1x Big):           %6.2f GB/s\n", bw_big);
        std::printf("Stream Read (Big+Mid decode):   %6.2f GB/s  <-- Speed of Light B_eff\n", bw_decode);
        std::printf("Stream Read (All cores):        %6.2f GB/s\n", bw_all);
        std::printf("GEMV Q4_0 NEON sdot (8192x3072):%6.2f GB/s  (%.1f%% of B_eff)\n",
            q4_gbs, bw_decode > 0 ? 100.0 * q4_gbs / bw_decode : 0.0);
        std::printf("GEMV Q2_LUT NEON    (8192x3072):%6.2f GB/s  (%.1f%% of B_eff)\n",
            lut_gbs, bw_decode > 0 ? 100.0 * lut_gbs / bw_decode : 0.0);
        std::printf("Thermal: %.1f C -> %.1f C\n", temp_start, temp_end);
    }
    return 0;
}
