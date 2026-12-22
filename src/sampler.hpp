#pragma once

#include <cstdint>
#include <random>
#include <vector>

namespace g4 {

struct Candidate {
    uint32_t token;
    float logit;
};

struct SamplingSettings {
    float temperature = 0;
    uint32_t top_k = 64;
    float top_p = 0.95f;
    uint64_t seed = 0;
};

class Sampler {
public:
    explicit Sampler(const SamplingSettings& settings) : settings_(settings), random_(settings.seed) {}

    bool is_greedy() const { return settings_.temperature <= 0; }
    uint32_t candidates_needed() const { return is_greedy() ? 0 : settings_.top_k; }
    uint32_t pick(const std::vector<Candidate>& likeliest_first);

private:
    SamplingSettings settings_;
    std::mt19937_64 random_;
    std::vector<double> chances_;
};

}
