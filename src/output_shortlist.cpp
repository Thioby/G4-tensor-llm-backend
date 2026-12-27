#include "output_shortlist.hpp"

#include "embedding_rows.hpp"

#include <arm_neon.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <numeric>

namespace g4 {

namespace {

constexpr uint32_t kRowsPerGroup = 16;
constexpr uint32_t kGroupsPerTile = 64;
constexpr uint32_t kSampleStride = 64;
constexpr int32_t kLargestInt16 = 32767;
constexpr int32_t kLargestLevelCount = 15;
constexpr uint32_t kPoorlyEstimatedRows = 1024;

inline void fill_sums_by_nibble(const int8_t* four_values, int8_t* sums) {
    sums[0] = 0;
    for (uint32_t bits = 1; bits < 16; ++bits) {
        sums[bits] = static_cast<int8_t>(sums[bits & (bits - 1)] + four_values[__builtin_ctz(bits)]);
    }
}

}

void OutputShortlist::build(const Tensor& output_rows, WorkerPool& pool) {
    rows_ = static_cast<uint32_t>(output_rows.rows());
    columns_ = static_cast<uint32_t>(output_rows.columns());
    sign_bytes_per_row_ = columns_ / 8;
    hidden_levels_ = std::min(kLargestLevelCount, kLargestInt16 / static_cast<int32_t>(columns_));
    const uint32_t group_count = (rows_ + kRowsPerGroup - 1) / kRowsPerGroup;
    const size_t group_bytes = static_cast<size_t>(sign_bytes_per_row_) * kRowsPerGroup;

    signs_by_group_.assign(group_count * group_bytes, 0);
    row_magnitudes_.assign(static_cast<size_t>(group_count) * kRowsPerGroup, 0);
    std::vector<float> flatness(rows_);
    const uint32_t tile_count = (group_count + kGroupsPerTile - 1) / kGroupsPerTile;
    pool.for_each_tile(tile_count, [&](uint32_t tile) {
        const uint32_t first_row = tile * kGroupsPerTile * kRowsPerGroup;
        const uint32_t last_row = std::min(rows_, first_row + kGroupsPerTile * kRowsPerGroup);
        std::vector<float> weights(columns_);
        for (uint32_t row = first_row; row < last_row; ++row) {
            expand_embedding_row(output_rows, row, 1.0f, weights.data());
            uint8_t* signs = signs_by_group_.data() + (row / kRowsPerGroup) * group_bytes + row % kRowsPerGroup;
            float magnitude = 0;
            float squares = 0;
            for (uint32_t byte = 0; byte < sign_bytes_per_row_; ++byte) {
                uint8_t negatives = 0;
                for (uint32_t bit = 0; bit < 8; ++bit) {
                    const float weight = weights[byte * 8 + bit];
                    negatives |= static_cast<uint8_t>((weight < 0) << bit);
                    magnitude += std::fabs(weight);
                    squares += weight * weight;
                }
                signs[byte * kRowsPerGroup] = negatives;
            }
            row_magnitudes_[row] = magnitude / static_cast<float>(columns_);
            flatness[row] = squares > 0 ? magnitude / std::sqrt(squares) : INFINITY;
        }
    });
    poorly_estimated_rows_.resize(rows_);
    std::iota(poorly_estimated_rows_.begin(), poorly_estimated_rows_.end(), 0);
    const uint32_t kept = std::min(rows_, kPoorlyEstimatedRows);
    std::nth_element(poorly_estimated_rows_.begin(), poorly_estimated_rows_.begin() + kept - 1,
                     poorly_estimated_rows_.end(),
                     [&](uint32_t left, uint32_t right) { return flatness[left] < flatness[right]; });
    poorly_estimated_rows_.resize(kept);
}

void OutputShortlist::prepare_lookup(const float* hidden, Ranking& ranking) const {
    ranking.own_estimates.resize(row_magnitudes_.size());
    ranking.estimates = ranking.own_estimates.data();
    ranking.coarse_hidden.resize(columns_);
    ranking.sums_by_nibble.resize(static_cast<size_t>(sign_bytes_per_row_) * 2 * 16);
    float largest = 0;
    for (uint32_t column = 0; column < columns_; ++column) largest = std::max(largest, std::fabs(hidden[column]));
    const float to_levels = largest > 0 ? static_cast<float>(hidden_levels_) / largest : 0.0f;
    ranking.total = 0;
    for (uint32_t column = 0; column < columns_; ++column) {
        ranking.coarse_hidden[column] = static_cast<int8_t>(std::lrintf(hidden[column] * to_levels));
        ranking.total += ranking.coarse_hidden[column];
    }
    for (uint32_t nibble = 0; nibble < sign_bytes_per_row_ * 2; ++nibble) {
        fill_sums_by_nibble(ranking.coarse_hidden.data() + nibble * 4, ranking.sums_by_nibble.data() + nibble * 16);
    }
}

template <uint32_t TokenCount>
void OutputShortlist::estimate_group(uint32_t group, Ranking* rankings) const {
    const uint8x16_t low_nibble = vdupq_n_u8(0x0f);
    const uint8_t* signs = signs_by_group_.data() + static_cast<size_t>(group) * sign_bytes_per_row_ * kRowsPerGroup;
    const int8_t* sums[TokenCount];
    int16x8_t negatives_low[TokenCount];
    int16x8_t negatives_high[TokenCount];
    for (uint32_t token = 0; token < TokenCount; ++token) {
        sums[token] = rankings[token].sums_by_nibble.data();
        negatives_low[token] = vdupq_n_s16(0);
        negatives_high[token] = vdupq_n_s16(0);
    }
    for (uint32_t position = 0; position < sign_bytes_per_row_; ++position) {
        const uint8x16_t bytes = vld1q_u8(signs + position * kRowsPerGroup);
        const uint8x16_t low = vandq_u8(bytes, low_nibble);
        const uint8x16_t high = vshrq_n_u8(bytes, 4);
        for (uint32_t token = 0; token < TokenCount; ++token) {
            const int8x16x2_t tables = vld1q_s8_x2(sums[token] + position * 32);
            const int8x16_t both = vaddq_s8(vqtbl1q_s8(tables.val[0], low), vqtbl1q_s8(tables.val[1], high));
            negatives_low[token] = vaddw_s8(negatives_low[token], vget_low_s8(both));
            negatives_high[token] = vaddw_high_s8(negatives_high[token], both);
        }
    }
    const uint32_t first_row = group * kRowsPerGroup;
    const float* magnitudes = row_magnitudes_.data() + first_row;
    for (uint32_t token = 0; token < TokenCount; ++token) {
        int16_t negatives[kRowsPerGroup];
        vst1q_s16(negatives, negatives_low[token]);
        vst1q_s16(negatives + 8, negatives_high[token]);
        float* estimates = rankings[token].own_estimates.data() + first_row;
        for (uint32_t slot = 0; slot < kRowsPerGroup; ++slot) {
            estimates[slot] = magnitudes[slot] * static_cast<float>(rankings[token].total - 2 * negatives[slot]);
        }
    }
}

void OutputShortlist::estimate(const PerToken<float>& hidden, uint32_t first_token, uint32_t last_token,
                               WorkerPool& pool) {
    const uint32_t token_count = last_token - first_token;
    pool.for_each_tile(token_count, [&](uint32_t index) {
        prepare_lookup(hidden.of(first_token + index), ranking_of_[first_token + index]);
    });

    const uint32_t group_count = static_cast<uint32_t>(row_magnitudes_.size() / kRowsPerGroup);
    const uint32_t tile_count = (group_count + kGroupsPerTile - 1) / kGroupsPerTile;
    pool.for_each_tile(tile_count, [&](uint32_t tile) {
        const uint32_t last_group = std::min(group_count, (tile + 1) * kGroupsPerTile);
        for (uint32_t group = tile * kGroupsPerTile; group < last_group; ++group) {
            uint32_t token = first_token;
            for (; token + 2 <= last_token; token += 2) estimate_group<2>(group, &ranking_of_[token]);
            if (token < last_token) estimate_group<1>(group, &ranking_of_[token]);
        }
    });

    for (uint32_t token = first_token; token < last_token; ++token) {
        for (uint32_t row : poorly_estimated_rows_) ranking_of_[token].own_estimates[row] = INFINITY;
    }
}

void OutputShortlist::keep_likeliest(uint32_t first_token, uint32_t last_token, uint32_t roughly_wanted,
                                     WorkerPool& pool) {
    const uint32_t wanted = roughly_wanted + static_cast<uint32_t>(poorly_estimated_rows_.size());
    pool.for_each_tile(last_token - first_token, [&](uint32_t index) {
        Ranking& ranking = ranking_of_[first_token + index];
        ranking.sample.resize(rows_ / kSampleStride);
        const uint32_t sample_count = static_cast<uint32_t>(ranking.sample.size());
        for (uint32_t sample = 0; sample < sample_count; ++sample) {
            ranking.sample[sample] = ranking.estimates[sample * kSampleStride];
        }
        const uint32_t samples_above = std::min(sample_count - 1, wanted / kSampleStride);
        std::nth_element(ranking.sample.begin(), ranking.sample.begin() + samples_above, ranking.sample.end(),
                         std::greater<float>());
        ranking.lowest_kept = ranking.sample[samples_above];
    });
}

uint32_t OutputShortlist::rank_of(uint32_t token, uint32_t row) const {
    const float* estimates = ranking_of_[token].estimates;
    uint32_t better = 0;
    for (uint32_t other = 0; other < rows_; ++other) better += estimates[other] > estimates[row];
    return better;
}

}
