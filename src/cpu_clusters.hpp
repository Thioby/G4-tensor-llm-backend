#pragma once

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

#if defined(__linux__)
#include <sched.h>
#endif
#include <unistd.h>

namespace g4 {

struct CpuCluster {
    long max_khz = 0;
    std::vector<int> cores;
};

inline long read_long_from(const std::string& path) {
    long value = -1;
    if (FILE* file = std::fopen(path.c_str(), "r")) {
        if (std::fscanf(file, "%ld", &value) != 1) value = -1;
        std::fclose(file);
    }
    return value;
}

inline long max_khz_of(int core) {
    return read_long_from("/sys/devices/system/cpu/cpu" + std::to_string(core) + "/cpufreq/cpuinfo_max_freq");
}

inline long current_khz_of(int core) {
    return read_long_from("/sys/devices/system/cpu/cpu" + std::to_string(core) + "/cpufreq/scaling_cur_freq");
}

inline std::vector<CpuCluster> clusters_fastest_first() {
    std::vector<CpuCluster> clusters;
    const long core_count = sysconf(_SC_NPROCESSORS_CONF);
    for (int core = 0; core < core_count; ++core) {
        const long max_khz = max_khz_of(core);
        if (max_khz <= 0) continue;
        auto same_speed = std::find_if(clusters.begin(), clusters.end(),
                                       [&](const CpuCluster& cluster) { return cluster.max_khz == max_khz; });
        if (same_speed == clusters.end()) {
            clusters.push_back({max_khz, {core}});
        } else {
            same_speed->cores.push_back(core);
        }
    }
    std::sort(clusters.begin(), clusters.end(),
              [](const CpuCluster& left, const CpuCluster& right) { return left.max_khz > right.max_khz; });
    return clusters;
}

inline bool pin_this_thread_to(int core) {
#if defined(__linux__)
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    CPU_SET(core, &allowed);
    return sched_setaffinity(0, sizeof(allowed), &allowed) == 0;
#else
    (void)core;
    return false;
#endif
}

inline std::vector<int> fastest_cores(uint32_t wanted_threads) {
    std::vector<int> cores;
    const auto clusters = clusters_fastest_first();
    for (size_t cluster = 0; cluster < clusters.size() && cluster < 2; ++cluster) {
        cores.insert(cores.end(), clusters[cluster].cores.begin(), clusters[cluster].cores.end());
    }
    if (cores.empty()) cores.assign(wanted_threads ? wanted_threads : 4, 0);
    if (wanted_threads && wanted_threads < cores.size()) cores.resize(wanted_threads);
    return cores;
}

}
