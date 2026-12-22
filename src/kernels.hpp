#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace g4 {

constexpr uint32_t kBlockWidth = 32;
constexpr uint32_t kQ4BlockBytes = 18;
constexpr uint32_t kQ8BlockBytes = 34;
constexpr uint32_t kQ6BlockWidth = 256;
constexpr uint32_t kQ6BlockBytes = 210;

struct TokenPair {
    std::vector<int8_t> values;
    std::vector<float> block_scales;
    std::vector<int32_t> block_offsets;

    void make_room_for(uint32_t columns) {
        const size_t block_count = (columns + kBlockWidth - 1) / kBlockWidth;
        values.assign(block_count * kBlockWidth * 2, 0);
        block_scales.assign(block_count * 4, 0);
        block_offsets.assign(block_count * 4, 0);
    }
};

void quantize_to_int8_blocks(const float* input, uint32_t count, int8_t* values, float* block_scales,
                             int32_t* block_offsets);

void quantize_pair_to_int8_blocks(const float* first, const float* second, uint32_t first_block, uint32_t last_block,
                                  TokenPair& pair);
void multiply_q4_rows(const uint8_t* weights, uint32_t columns, const TokenPair* pairs, uint32_t token_count,
                      float* outputs, size_t output_stride, uint32_t first_row, uint32_t last_row);
float dot_q8_row(const uint8_t* row, uint32_t columns, const TokenPair& pair, uint32_t token);
float dot_q6_row(const uint8_t* row, uint32_t columns, const TokenPair& pair, uint32_t token);
void multiply_bf16_rows(const uint8_t* weights, uint32_t columns, const float* input, float* output,
                        uint32_t first_row, uint32_t last_row);

void half_to_bf16(const uint16_t* input, size_t count, uint16_t* output);
void interleave_pair_as_bf16(const float* first, const float* second, uint32_t count, uint16_t* output);
void multiply_bf16_rows_by_pair(const uint8_t* weights, uint32_t columns, const uint16_t* pair, uint32_t token_count,
                                float* outputs, size_t output_stride, uint32_t first_row, uint32_t last_row);

void expand_q4_row(const uint8_t* row, uint32_t columns, float scale, float* output);
void expand_q6_row(const uint8_t* row, uint32_t columns, float scale, float* output);
void expand_q8_row(const uint8_t* row, uint32_t columns, float scale, float* output);

void rms_normalize(const float* input, const float* weight, uint32_t count, float epsilon, float* output);
void gelu_then_multiply(const float* input, const float* factors, uint32_t count, float* output);
void softmax_in_place(float* values, uint32_t count);
void add_in_place(float* values, const float* addends, uint32_t count);
void scale_in_place(float* values, float factor, uint32_t count);
void rotate_pairs(float* values, uint32_t count, const float* cosines, const float* sines);

void to_half(const float* input, uint32_t count, uint16_t* output);
float dot_of_halves(const uint16_t* left, const uint16_t* right, uint32_t count);
void add_scaled_halves(float* accumulator, const uint16_t* values, size_t stride, const float* scales, uint32_t rows,
                       uint32_t count);

}
