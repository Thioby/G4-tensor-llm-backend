#include "../src/cpu_clusters.hpp"

#include <arm_neon.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include <sys/mman.h>

namespace {

using Clock = std::chrono::steady_clock;

struct CoreSet {
    std::string name;
    std::vector<int> cores;
};

struct Measurement {
    double gigabytes_per_second = 0;
    int threads_pinned = 0;
    uint64_t checksum = 0;
};

uint8_t* allocate_touched(size_t bytes) {
    void* memory = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (memory == MAP_FAILED) return nullptr;
    std::memset(memory, 0x5a, bytes);
    return static_cast<uint8_t*>(memory);
}

uint64_t sum_while_streaming(const uint8_t* data, size_t bytes) {
    uint64x2_t sum_a = vdupq_n_u64(0);
    uint64x2_t sum_b = vdupq_n_u64(0);
    uint64x2_t sum_c = vdupq_n_u64(0);
    uint64x2_t sum_d = vdupq_n_u64(0);
    for (size_t offset = 0; offset + 64 <= bytes; offset += 64) {
        sum_a = vaddq_u64(sum_a, vreinterpretq_u64_u8(vld1q_u8(data + offset)));
        sum_b = vaddq_u64(sum_b, vreinterpretq_u64_u8(vld1q_u8(data + offset + 16)));
        sum_c = vaddq_u64(sum_c, vreinterpretq_u64_u8(vld1q_u8(data + offset + 32)));
        sum_d = vaddq_u64(sum_d, vreinterpretq_u64_u8(vld1q_u8(data + offset + 48)));
    }
    const uint64x2_t total = vaddq_u64(vaddq_u64(sum_a, sum_b), vaddq_u64(sum_c, sum_d));
    return vgetq_lane_u64(total, 0) + vgetq_lane_u64(total, 1);
}

Measurement measure(const CoreSet& core_set, const std::vector<uint8_t*>& buffers, size_t buffer_bytes,
                    double seconds) {
    const size_t thread_count = core_set.cores.size();
    std::atomic<bool> start{false};
    std::atomic<bool> stop{false};
    std::atomic<int> ready{0};
    std::atomic<int> pinned{0};
    std::vector<uint64_t> bytes_read(thread_count, 0);
    std::vector<uint64_t> checksums(thread_count, 0);
    std::vector<std::thread> threads;

    for (size_t index = 0; index < thread_count; ++index) {
        threads.emplace_back([&, index] {
            if (g4::pin_this_thread_to(core_set.cores[index])) pinned.fetch_add(1);
            ready.fetch_add(1);
            while (!start.load(std::memory_order_acquire)) {
            }
            uint64_t local_bytes = 0;
            uint64_t local_checksum = 0;
            while (!stop.load(std::memory_order_relaxed)) {
                local_checksum += sum_while_streaming(buffers[index], buffer_bytes);
                local_bytes += buffer_bytes;
            }
            bytes_read[index] = local_bytes;
            checksums[index] = local_checksum;
        });
    }

    while (ready.load() < static_cast<int>(thread_count)) std::this_thread::yield();
    const auto started = Clock::now();
    start.store(true, std::memory_order_release);
    std::this_thread::sleep_for(std::chrono::duration<double>(seconds));
    stop.store(true);
    for (auto& thread : threads) thread.join();
    const double elapsed = std::chrono::duration<double>(Clock::now() - started).count();

    uint64_t total_bytes = 0;
    uint64_t checksum = 0;
    for (uint64_t bytes : bytes_read) total_bytes += bytes;
    for (uint64_t partial : checksums) checksum ^= partial;
    return {static_cast<double>(total_bytes) / 1e9 / elapsed, pinned.load(), checksum};
}

std::vector<CoreSet> core_sets_from(const std::vector<g4::CpuCluster>& clusters) {
    std::vector<CoreSet> sets;
    if (clusters.empty()) return sets;
    const auto& big = clusters[0].cores;
    sets.push_back({"big", big});
    sets.push_back({"big_single", {big[0]}});
    if (clusters.size() < 2) return sets;
    const auto& mid = clusters[1].cores;
    sets.push_back({"mid", mid});
    sets.push_back({"mid_single", {mid[0]}});
    std::vector<int> big_and_mid = big;
    big_and_mid.insert(big_and_mid.end(), mid.begin(), mid.end());
    sets.push_back({"big_mid", big_and_mid});
    if (clusters.size() < 3) return sets;
    const auto& little = clusters[2].cores;
    sets.push_back({"little", little});
    std::vector<int> all = big_and_mid;
    all.insert(all.end(), little.begin(), little.end());
    sets.push_back({"all", all});
    return sets;
}

void print_cores(const std::vector<int>& cores) {
    std::printf("[");
    for (size_t index = 0; index < cores.size(); ++index) std::printf("%s%d", index ? "," : "", cores[index]);
    std::printf("]");
}

void print_current_khz(const std::vector<int>& cores) {
    std::printf("[");
    for (size_t index = 0; index < cores.size(); ++index) {
        std::printf("%s%ld", index ? "," : "", g4::current_khz_of(cores[index]));
    }
    std::printf("]");
}

}

int main(int argc, char** argv) {
    size_t megabytes_per_thread = 128;
    double seconds_per_set = 3.0;
    double sustained_seconds = 0;
    std::string sustained_set = "big_mid";
    for (int index = 1; index < argc; ++index) {
        const std::string flag = argv[index];
        const char* value = index + 1 < argc ? argv[index + 1] : "";
        if (flag == "--megabytes-per-thread") megabytes_per_thread = std::strtoul(value, nullptr, 10);
        if (flag == "--seconds") seconds_per_set = std::strtod(value, nullptr);
        if (flag == "--sustain-seconds") sustained_seconds = std::strtod(value, nullptr);
        if (flag == "--sustain-set") sustained_set = value;
    }

    const auto clusters = g4::clusters_fastest_first();
    const auto sets = core_sets_from(clusters);
    size_t widest = 0;
    for (const auto& set : sets) widest = std::max(widest, set.cores.size());

    const size_t buffer_bytes = megabytes_per_thread * 1024 * 1024;
    std::vector<uint8_t*> buffers;
    for (size_t index = 0; index < widest; ++index) {
        uint8_t* buffer = allocate_touched(buffer_bytes);
        if (!buffer) {
            std::fprintf(stderr, "cannot allocate %zu MB for thread %zu\n", megabytes_per_thread, index);
            return 1;
        }
        buffers.push_back(buffer);
    }

    std::printf("{\"megabytes_per_thread\":%zu,\"clusters\":[", megabytes_per_thread);
    for (size_t index = 0; index < clusters.size(); ++index) {
        std::printf("%s{\"max_khz\":%ld,\"cores\":", index ? "," : "", clusters[index].max_khz);
        print_cores(clusters[index].cores);
        std::printf("}");
    }
    std::printf("],\"sets\":[");
    for (size_t index = 0; index < sets.size(); ++index) {
        const auto result = measure(sets[index], buffers, buffer_bytes, seconds_per_set);
        std::printf("%s\n{\"name\":\"%s\",\"cores\":", index ? "," : "", sets[index].name.c_str());
        print_cores(sets[index].cores);
        std::printf(",\"threads_pinned\":%d,\"gb_per_s\":%.2f,\"checksum\":%llu,\"khz_after\":",
                    result.threads_pinned, result.gigabytes_per_second,
                    static_cast<unsigned long long>(result.checksum));
        print_current_khz(sets[index].cores);
        std::printf("}");
        std::fflush(stdout);
    }
    std::printf("],\"sustained\":[");

    if (sustained_seconds > 0) {
        const auto chosen = std::find_if(sets.begin(), sets.end(),
                                         [&](const CoreSet& set) { return set.name == sustained_set; });
        if (chosen != sets.end()) {
            const double window_seconds = 5.0;
            int window = 0;
            for (double elapsed = 0; elapsed < sustained_seconds; elapsed += window_seconds, ++window) {
                const auto result = measure(*chosen, buffers, buffer_bytes, window_seconds);
                std::printf("%s\n{\"at_s\":%.0f,\"gb_per_s\":%.2f,\"khz\":", window ? "," : "",
                            elapsed + window_seconds, result.gigabytes_per_second);
                print_current_khz(chosen->cores);
                std::printf("}");
                std::fflush(stdout);
            }
        }
    }
    std::printf("]}\n");
    return 0;
}
