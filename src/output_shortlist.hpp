#pragma once

#include "activations.hpp"
#include "gguf_file.hpp"
#include "worker_pool.hpp"

#include <array>
#include <cstdint>
#include <vector>

namespace g4 {

class OutputShortlist {
public:
    void build(const Tensor& output_rows, WorkerPool& pool);

    const std::vector<uint8_t>& signs() const { return signs_by_group_; }
    const std::vector<float>& magnitudes() const { return row_magnitudes_; }
    const std::vector<uint32_t>& poorly_estimated_rows() const { return poorly_estimated_rows_; }
    void forget_signs() { signs_by_group_ = {}; }

    void estimate(const PerToken<float>& hidden, uint32_t first_token, uint32_t last_token, WorkerPool& pool);
    void use_estimates(uint32_t token, const float* estimates) { ranking_of_[token].estimates = estimates; }
    void keep_likeliest(uint32_t first_token, uint32_t last_token, uint32_t roughly_wanted, WorkerPool& pool);
    bool is_likely(uint32_t token, uint32_t row) const {
        return ranking_of_[token].estimates[row] >= ranking_of_[token].lowest_kept;
    }
    uint32_t rank_of(uint32_t token, uint32_t row) const;
    uint64_t bytes_read_per_token() const { return static_cast<uint64_t>(rows_) * sign_bytes_per_row_; }

private:
    struct Ranking {
        const float* estimates = nullptr;
        std::vector<float> own_estimates;
        std::vector<int8_t> coarse_hidden;
        std::vector<int8_t> sums_by_nibble;
        std::vector<float> sample;
        int32_t total = 0;
        float lowest_kept = 0;
    };

    void prepare_lookup(const float* hidden, Ranking& ranking) const;
    template <uint32_t TokenCount>
    void estimate_group(uint32_t group, Ranking* rankings) const;

    uint32_t rows_ = 0;
    uint32_t columns_ = 0;
    uint32_t sign_bytes_per_row_ = 0;
    int32_t hidden_levels_ = 0;
    std::vector<uint8_t> signs_by_group_;
    std::vector<float> row_magnitudes_;
    std::vector<uint32_t> poorly_estimated_rows_;
    std::array<Ranking, kMostTokensAtOnce> ranking_of_;
};

}
