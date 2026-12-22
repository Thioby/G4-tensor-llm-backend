#include "../src/cpu_clusters.hpp"
#include "../src/kernels.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

#ifndef KERNEL_COLUMNS
#define KERNEL_COLUMNS 2560
#endif
constexpr uint32_t kColumns = KERNEL_COLUMNS;
constexpr size_t kRowBytes = kColumns / g4::kBlockWidth * g4::kQ4BlockBytes;
constexpr uint32_t kRowsPerTile = 64 * 1024 / (kColumns / g4::kBlockWidth * g4::kQ4BlockBytes) / 2 * 2;
constexpr size_t kInCacheBytes = 256 * 1024;

struct Measurement {
    double gigabytes_per_second = 0;
    float checksum = 0;
};

Measurement multiply_for(double seconds, int core, const uint8_t* weights, uint32_t rows,
                         const g4::TokenPair* pairs, uint32_t token_count) {
    g4::pin_this_thread_to(core);
    std::vector<float> output(static_cast<size_t>(rows) * token_count);
    uint64_t passes = 0;
    float checksum = 0;
    const auto started = Clock::now();
    double elapsed = 0;
    while (elapsed < seconds) {
        for (uint32_t first = 0; first < rows; first += kRowsPerTile) {
            g4::multiply_q4_rows(weights, kColumns, pairs, token_count, output.data(), rows, first,
                                 std::min(rows, first + kRowsPerTile));
        }
        checksum += output[passes % rows];
        ++passes;
        elapsed = std::chrono::duration<double>(Clock::now() - started).count();
    }
    return {static_cast<double>(passes) * rows * kRowBytes / elapsed / 1e9, checksum};
}

struct QuantizedVector {
    const int8_t* values;
    const float* block_scales;
    const int32_t* block_offsets;
};

double largest_error_against_plain_arithmetic(QuantizedVector input, const g4::TokenPair* pairs) {
    constexpr uint32_t kRows = 64;
    const uint32_t block_count = kColumns / g4::kBlockWidth;
    std::vector<uint8_t> weights(kRows * kRowBytes);
    uint32_t state = 777;
    for (uint8_t& byte : weights) {
        state = state * 1664525u + 1013904223u;
        byte = static_cast<uint8_t>(state >> 24);
    }
    for (size_t block = 0; block < weights.size() / g4::kQ4BlockBytes; ++block) {
        const __fp16 scale = 0.001f * static_cast<float>(1 + block % 97);
        std::memcpy(weights.data() + block * g4::kQ4BlockBytes, &scale, sizeof(scale));
    }
    std::vector<float> output(kRows);
    g4::multiply_q4_rows(weights.data(), kColumns, pairs, 1, output.data(), kRows, 0, kRows);

    double largest_error = 0;
    for (uint32_t row = 0; row < kRows; ++row) {
        double expected = 0;
        double magnitude = 0;
        for (uint32_t block = 0; block < block_count; ++block) {
            const uint8_t* packed = weights.data() + row * kRowBytes + block * g4::kQ4BlockBytes;
            __fp16 scale;
            std::memcpy(&scale, packed, sizeof(scale));
            int64_t block_sum = 0;
            for (uint32_t index = 0; index < 16; ++index) {
                const int8_t* values = input.values + block * g4::kBlockWidth;
                block_sum += ((packed[2 + index] & 0x0f) - 8) * values[index];
                block_sum += ((packed[2 + index] >> 4) - 8) * values[index + 16];
            }
            const double term = static_cast<double>(block_sum) * static_cast<float>(scale) * input.block_scales[block];
            expected += term;
            magnitude += term < 0 ? -term : term;
        }
        const double error = (output[row] - expected) / magnitude;
        largest_error = std::max(largest_error, error < 0 ? -error : error);
    }
    return largest_error;
}

void report(const char* name, const std::vector<int>& cores, size_t megabytes_per_thread, double seconds,
            const g4::TokenPair* pairs, uint32_t token_count) {
    const size_t bytes_per_thread = megabytes_per_thread ? megabytes_per_thread * 1024 * 1024 : kInCacheBytes;
    const uint32_t rows = static_cast<uint32_t>(bytes_per_thread / kRowBytes) / 2 * 2;
    std::vector<std::vector<uint8_t>> weights(cores.size());
    for (auto& buffer : weights) {
        buffer.resize(static_cast<size_t>(rows) * kRowBytes);
        uint32_t state = 12345;
        for (uint8_t& byte : buffer) {
            state = state * 1664525u + 1013904223u;
            byte = static_cast<uint8_t>(state >> 24);
        }
        for (size_t block = 0; block < buffer.size(); block += g4::kQ4BlockBytes) {
            const __fp16 scale = 0.01f;
            std::memcpy(buffer.data() + block, &scale, sizeof(scale));
        }
    }
    std::vector<Measurement> measured(cores.size());
    std::vector<std::thread> threads;
    for (size_t index = 0; index < cores.size(); ++index) {
        threads.emplace_back([&, index] {
            measured[index] = multiply_for(seconds, cores[index], weights[index].data(), rows, pairs, token_count);
        });
    }
    double total = 0;
    float checksum = 0;
    for (size_t index = 0; index < cores.size(); ++index) {
        threads[index].join();
        total += measured[index].gigabytes_per_second;
        checksum += measured[index].checksum;
    }
    std::printf("{\"set\":\"%s\",\"tokens\":%u,\"threads\":%zu,\"megabytes_per_thread\":%zu,\"q4_gb_per_s\":%.2f,\"checksum\":%.3f}\n",
                name, token_count, cores.size(), megabytes_per_thread, total, checksum);
}

}

int main(int argc, char** argv) {
    const double seconds = argc > 1 ? std::atof(argv[1]) : 2.0;
    std::vector<float> values(kColumns);
    for (uint32_t index = 0; index < kColumns; ++index) values[index] = static_cast<float>(index % 37) - 18.0f;
    std::vector<int8_t> quantized(kColumns);
    std::vector<float> scales(kColumns / g4::kBlockWidth);
    std::vector<int32_t> offsets(kColumns / g4::kBlockWidth);
    g4::quantize_to_int8_blocks(values.data(), kColumns, quantized.data(), scales.data(), offsets.data());
    const QuantizedVector input{quantized.data(), scales.data(), offsets.data()};

    std::vector<g4::TokenPair> pairs(4);
    for (auto& pair : pairs) {
        pair.make_room_for(kColumns);
        g4::quantize_pair_to_int8_blocks(values.data(), values.data(), 0, kColumns / g4::kBlockWidth, pair);
    }

    std::printf("{\"largest_error_against_plain_arithmetic\":%.3g}\n",
                largest_error_against_plain_arithmetic(input, pairs.data()));

    const auto clusters = g4::clusters_fastest_first();
    if (clusters.size() < 2) return 1;
    const std::vector<int> big = {clusters[0].cores[0]};
    const std::vector<int> mid = {clusters[1].cores[0]};
    std::vector<int> big_and_mid = clusters[0].cores;
    big_and_mid.insert(big_and_mid.end(), clusters[1].cores.begin(), clusters[1].cores.end());

    for (uint32_t token_count : {1u, 2u, 4u, 6u, 8u}) {
        report("big_in_cache", big, 0, seconds, pairs.data(), token_count);
        report("mid_single_in_cache", mid, 0, seconds, pairs.data(), token_count);
        report("big_mid", big_and_mid, 64, seconds, pairs.data(), token_count);
    }
    return 0;
}
