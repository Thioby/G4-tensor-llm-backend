#include "output_shortlist.hpp"

#include "kernels.hpp"

#include <arm_neon.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>

namespace g4 {

namespace {

constexpr uint32_t kRowsPerGroup = 16;
constexpr uint32_t kGroupsPerTile = 64;
constexpr uint32_t kSampleStride = 64;
constexpr int32_t kLargestInt16 = 32767;
constexpr int32_t kLargestLevelCount = 15;
constexpr uint8_t kBitOfLane[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};

struct TwoSignBytes {
    uint8_t first;
    uint8_t second;
};

inline TwoSignBytes sign_bytes_of(int8x16_t weights) {
    const uint8x16_t negative = vandq_u8(vreinterpretq_u8_s8(vshrq_n_s8(weights, 7)), vld1q_u8(kBitOfLane));
    return {vaddv_u8(vget_low_u8(negative)), vaddv_u8(vget_high_u8(negative))};
}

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
    const uint32_t block_count = columns_ / kBlockWidth;
    const size_t row_bytes = static_cast<size_t>(block_count) * kQ8BlockBytes;
    const uint32_t group_count = (rows_ + kRowsPerGroup - 1) / kRowsPerGroup;
    const size_t group_bytes = static_cast<size_t>(sign_bytes_per_row_) * kRowsPerGroup;

    signs_by_group_.assign(group_count * group_bytes, 0);
    row_magnitudes_.assign(static_cast<size_t>(group_count) * kRowsPerGroup, 0);
    estimates_.assign(static_cast<size_t>(group_count) * kRowsPerGroup, 0);
    coarse_hidden_.assign(columns_, 0);
    sums_by_nibble_.assign(static_cast<size_t>(sign_bytes_per_row_) * 2 * 16, 0);
    sample_.assign(rows_ / kSampleStride, 0);
    picked_.reserve(rows_);

    const uint32_t tile_count = (group_count + kGroupsPerTile - 1) / kGroupsPerTile;
    pool.for_each_tile(tile_count, [&](uint32_t tile) {
        const uint32_t first_row = tile * kGroupsPerTile * kRowsPerGroup;
        const uint32_t last_row = std::min(rows_, first_row + kGroupsPerTile * kRowsPerGroup);
        for (uint32_t row = first_row; row < last_row; ++row) {
            const uint8_t* source = output_rows.data + row * row_bytes;
            uint8_t* group = signs_by_group_.data() + (row / kRowsPerGroup) * group_bytes;
            const uint32_t slot = row % kRowsPerGroup;
            float magnitude = 0;
            for (uint32_t block = 0; block < block_count; ++block) {
                const uint8_t* packed = source + static_cast<size_t>(block) * kQ8BlockBytes;
                __fp16 step;
                std::memcpy(&step, packed, sizeof(step));
                const int8x16_t first = vld1q_s8(reinterpret_cast<const int8_t*>(packed + 2));
                const int8x16_t second = vld1q_s8(reinterpret_cast<const int8_t*>(packed + 18));
                const TwoSignBytes first_signs = sign_bytes_of(first);
                const TwoSignBytes second_signs = sign_bytes_of(second);
                uint8_t* four_positions = group + static_cast<size_t>(block) * 4 * kRowsPerGroup + slot;
                four_positions[0] = first_signs.first;
                four_positions[kRowsPerGroup] = first_signs.second;
                four_positions[2 * kRowsPerGroup] = second_signs.first;
                four_positions[3 * kRowsPerGroup] = second_signs.second;
                const uint32_t absolute_sum = vaddlvq_u8(vreinterpretq_u8_s8(vabsq_s8(first))) +
                                              vaddlvq_u8(vreinterpretq_u8_s8(vabsq_s8(second)));
                magnitude += static_cast<float>(absolute_sum) * static_cast<float>(step);
            }
            row_magnitudes_[row] = magnitude / static_cast<float>(columns_);
        }
    });
}

const std::vector<uint32_t>& OutputShortlist::likeliest_rows(const float* hidden, uint32_t roughly_wanted,
                                                           WorkerPool& pool) {
    float largest = 0;
    for (uint32_t column = 0; column < columns_; ++column) largest = std::max(largest, std::fabs(hidden[column]));
    const float to_levels = largest > 0 ? static_cast<float>(hidden_levels_) / largest : 0.0f;
    int32_t total = 0;
    for (uint32_t column = 0; column < columns_; ++column) {
        coarse_hidden_[column] = static_cast<int8_t>(std::lrintf(hidden[column] * to_levels));
        total += coarse_hidden_[column];
    }
    for (uint32_t nibble = 0; nibble < sign_bytes_per_row_ * 2; ++nibble) {
        fill_sums_by_nibble(coarse_hidden_.data() + nibble * 4, sums_by_nibble_.data() + nibble * 16);
    }

    const size_t group_bytes = static_cast<size_t>(sign_bytes_per_row_) * kRowsPerGroup;
    const uint32_t group_count = static_cast<uint32_t>(signs_by_group_.size() / group_bytes);
    const uint32_t tile_count = (group_count + kGroupsPerTile - 1) / kGroupsPerTile;
    pool.for_each_tile(tile_count, [&](uint32_t tile) {
        const uint32_t last_group = std::min(group_count, (tile + 1) * kGroupsPerTile);
        const uint8x16_t low_nibble = vdupq_n_u8(0x0f);
        for (uint32_t group = tile * kGroupsPerTile; group < last_group; ++group) {
            const uint8_t* signs = signs_by_group_.data() + group * group_bytes;
            const int8_t* sums = sums_by_nibble_.data();
            int16x8_t negatives_low = vdupq_n_s16(0);
            int16x8_t negatives_high = vdupq_n_s16(0);
            for (uint32_t position = 0; position < sign_bytes_per_row_; ++position) {
                const uint8x16_t bytes = vld1q_u8(signs + position * kRowsPerGroup);
                const int8x16_t from_low = vqtbl1q_s8(vld1q_s8(sums + position * 32), vandq_u8(bytes, low_nibble));
                const int8x16_t from_high = vqtbl1q_s8(vld1q_s8(sums + position * 32 + 16), vshrq_n_u8(bytes, 4));
                const int8x16_t both = vaddq_s8(from_low, from_high);
                negatives_low = vaddw_s8(negatives_low, vget_low_s8(both));
                negatives_high = vaddw_high_s8(negatives_high, both);
            }
            int16_t negatives[kRowsPerGroup];
            vst1q_s16(negatives, negatives_low);
            vst1q_s16(negatives + 8, negatives_high);
            const uint32_t first_row = group * kRowsPerGroup;
            for (uint32_t slot = 0; slot < kRowsPerGroup; ++slot) {
                estimates_[first_row + slot] =
                    row_magnitudes_[first_row + slot] * static_cast<float>(total - 2 * negatives[slot]);
            }
        }
    });

    const uint32_t sample_count = static_cast<uint32_t>(sample_.size());
    for (uint32_t index = 0; index < sample_count; ++index) sample_[index] = estimates_[index * kSampleStride];
    const uint32_t samples_above = std::min(sample_count - 1, roughly_wanted / kSampleStride);
    std::nth_element(sample_.begin(), sample_.begin() + samples_above, sample_.end(), std::greater<float>());
    const float lowest_kept = sample_[samples_above];

    picked_.clear();
    for (uint32_t row = 0; row < rows_; ++row) {
        if (estimates_[row] >= lowest_kept) picked_.push_back(row);
    }
    return picked_;
}

uint32_t OutputShortlist::rank_of(uint32_t row) const {
    uint32_t better = 0;
    for (uint32_t other = 0; other < rows_; ++other) better += estimates_[other] > estimates_[row];
    return better;
}

}
