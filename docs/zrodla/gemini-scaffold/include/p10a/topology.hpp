#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace p10a {

struct CoreInfo {
    int      cpu_id = -1;
    uint32_t max_freq_khz = 0;
    int      cluster_rank = 0; // 0 = Big (X4), 1 = Mid (A720), 2 = Little (A520)
};

struct CpuFeatures {
    bool asimd = false;
    bool asimddp = false; // dotprod (sdot/udot)
    bool fphp = false;    // fp16
    bool i8mm = false;    // smmla/ummla
    bool bf16 = false;
    bool sve = false;
    bool sve2 = false;
    bool sme = false;     // Expected FALSE on Tensor G4
    std::string raw_features;
};

struct Topology {
    std::vector<CoreInfo> all_cores;
    std::vector<int>      big_cores;       // 1× Cortex-X4
    std::vector<int>      mid_cores;       // 3× Cortex-A720
    std::vector<int>      little_cores;    // 4× Cortex-A520 (avoid for decode)
    std::vector<int>      decode_cores;    // Big + Mid (4 cores on Tensor G4)
    CpuFeatures           features;
    size_t                page_size = 4096;
};

Topology detect_topology();
bool pin_current_thread_to_core(int cpu_id);
bool pin_current_thread_to_cores(const std::vector<int>& cpu_ids);
float read_max_thermal_c();

} // namespace p10a
