#include "sampler.hpp"

#include <cmath>

namespace g4 {

uint32_t Sampler::pick(const std::vector<Candidate>& likeliest_first) {
    chances_.clear();
    double total = 0;
    for (const Candidate& candidate : likeliest_first) {
        chances_.push_back(std::exp((candidate.logit - likeliest_first[0].logit) / settings_.temperature));
        total += chances_.back();
    }
    double kept = 0;
    size_t kept_count = 0;
    while (kept_count < chances_.size() && kept < settings_.top_p * total) kept += chances_[kept_count++];

    double left = std::uniform_real_distribution<double>(0, kept)(random_);
    for (size_t index = 0; index + 1 < kept_count; ++index) {
        left -= chances_[index];
        if (left < 0) return likeliest_first[index].token;
    }
    return likeliest_first[kept_count == 0 ? 0 : kept_count - 1].token;
}

}
