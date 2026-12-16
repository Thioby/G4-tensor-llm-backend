#include "p10a/topology.hpp"

#include <algorithm>
#include <fstream>
#include <sstream>
#include <thread>
#include <unistd.h>

#if defined(__linux__) || defined(__ANDROID__)
#include <sched.h>
#endif

namespace p10a {

static CpuFeatures parse_cpuinfo() {
    CpuFeatures f;
    std::ifstream in("/proc/cpuinfo");
    if (!in.is_open()) return f;

    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind("Features", 0) == 0) {
            auto colon = line.find(':');
            if (colon != std::string::npos) {
                f.raw_features = line.substr(colon + 1);
                std::istringstream iss(f.raw_features);
                std::string tok;
                while (iss >> tok) {
                    if (tok == "asimd")   f.asimd = true;
                    if (tok == "asimddp") f.asimddp = true;
                    if (tok == "fphp")    f.fphp = true;
                    if (tok == "i8mm")    f.i8mm = true;
                    if (tok == "bf16")    f.bf16 = true;
                    if (tok == "sve")     f.sve = true;
                    if (tok == "sve2")    f.sve2 = true;
                    if (tok == "sme")     f.sme = true;
                }
                break;
            }
        }
    }
    return f;
}

Topology detect_topology() {
    Topology topo;
    topo.page_size = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    topo.features = parse_cpuinfo();

    unsigned int n = std::thread::hardware_concurrency();
    if (n == 0) n = 1;

    for (unsigned int cpu = 0; cpu < n; ++cpu) {
        CoreInfo info;
        info.cpu_id = static_cast<int>(cpu);
        std::string path = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) +
                           "/cpufreq/cpuinfo_max_freq";
        std::ifstream f(path);
        if (f.is_open()) {
            f >> info.max_freq_khz;
        }
        topo.all_cores.push_back(info);
    }

    // Sort descending by max frequency to group clusters (Big > Mid > Little)
    std::vector<uint32_t> unique_freqs;
    for (const auto& c : topo.all_cores) {
        if (c.max_freq_khz > 0 &&
            std::find(unique_freqs.begin(), unique_freqs.end(), c.max_freq_khz) == unique_freqs.end()) {
            unique_freqs.push_back(c.max_freq_khz);
        }
    }
    std::sort(unique_freqs.begin(), unique_freqs.end(), std::greater<uint32_t>());

    for (auto& c : topo.all_cores) {
        if (unique_freqs.empty()) {
            c.cluster_rank = 0;
            topo.big_cores.push_back(c.cpu_id);
        } else if (c.max_freq_khz == unique_freqs[0]) {
            c.cluster_rank = 0;
            topo.big_cores.push_back(c.cpu_id);
        } else if (unique_freqs.size() >= 2 && c.max_freq_khz == unique_freqs[1]) {
            c.cluster_rank = 1;
            topo.mid_cores.push_back(c.cpu_id);
        } else {
            c.cluster_rank = 2;
            topo.little_cores.push_back(c.cpu_id);
        }
    }

    // Decode cluster: Big + Mid (on Tensor G4: 1x Cortex-X4 + 3x Cortex-A720 = 4 threads)
    for (int id : topo.big_cores) topo.decode_cores.push_back(id);
    for (int id : topo.mid_cores) topo.decode_cores.push_back(id);
    if (topo.decode_cores.empty()) {
        for (const auto& c : topo.all_cores) topo.decode_cores.push_back(c.cpu_id);
    }

    return topo;
}

bool pin_current_thread_to_core(int cpu_id) {
#if defined(__linux__) || defined(__ANDROID__)
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu_id, &set);
    return sched_setaffinity(0, sizeof(set), &set) == 0;
#else
    (void)cpu_id;
    return false;
#endif
}

bool pin_current_thread_to_cores(const std::vector<int>& cpu_ids) {
#if defined(__linux__) || defined(__ANDROID__)
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int id : cpu_ids) CPU_SET(id, &set);
    return sched_setaffinity(0, sizeof(set), &set) == 0;
#else
    (void)cpu_ids;
    return false;
#endif
}

float read_max_thermal_c() {
    float max_c = -1.0f;
    for (int z = 0; z < 64; ++z) {
        std::ifstream f("/sys/class/thermal/thermal_zone" + std::to_string(z) + "/temp");
        if (!f.is_open()) continue;
        int millic = 0;
        if (f >> millic) {
            if (millic > 10000 && millic < 120000) {
                float c = static_cast<float>(millic) / 1000.0f;
                if (c > max_c) max_c = c;
            }
        }
    }
    return max_c;
}

} // namespace p10a
