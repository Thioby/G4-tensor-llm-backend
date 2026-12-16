#pragma once

#include "gguf_file.hpp"
#include "worker_pool.hpp"

#include <cstdint>
#include <vector>

namespace g4 {

class OutputShortlist {
public:
    void build(const Tensor& output_rows, WorkerPool& pool);

    const std::vector<uint32_t>& likeliest_rows(const float* hidden, uint32_t roughly_wanted, WorkerPool& pool);
    uint32_t rank_of(uint32_t row) const;
    uint64_t bytes_read_per_token() const { return signs_by_group_.size(); }

private:
    uint32_t rows_ = 0;
    uint32_t columns_ = 0;
    uint32_t sign_bytes_per_row_ = 0;
    int32_t hidden_levels_ = 0;
    std::vector<uint8_t> signs_by_group_;
    std::vector<float> row_magnitudes_;
    std::vector<float> estimates_;
    std::vector<int8_t> coarse_hidden_;
    std::vector<int8_t> sums_by_nibble_;
    std::vector<float> sample_;
    std::vector<uint32_t> picked_;
};

}
