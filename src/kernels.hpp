#pragma once

#include <cstdint>

namespace g4 {

constexpr uint32_t kBlockWidth = 32;
constexpr uint32_t kQ4BlockBytes = 18;
constexpr uint32_t kQ8BlockBytes = 34;

struct QuantizedVector {
    const int8_t* values;
    const float* block_scales;
    const int32_t* block_offsets;
};

void quantize_to_int8_blocks(const float* input, uint32_t count, int8_t* values, float* block_scales,
                             int32_t* block_offsets);

void multiply_q4_rows(const uint8_t* weights, uint32_t columns, QuantizedVector input, float* output,
                      uint32_t first_row, uint32_t last_row);
void multiply_q8_rows(const uint8_t* weights, uint32_t columns, QuantizedVector input, float* output,
                      uint32_t first_row, uint32_t last_row);
void multiply_bf16_rows(const uint8_t* weights, uint32_t columns, const float* input, float* output,
                        uint32_t first_row, uint32_t last_row);

void expand_q4_row(const uint8_t* row, uint32_t columns, float scale, float* output);
void expand_q8_row(const uint8_t* row, uint32_t columns, float scale, float* output);
void round_to_bf16(const float* input, uint32_t count, float* output);

void rms_normalize(const float* input, const float* weight, uint32_t count, float epsilon, float* output);
void gelu_in_place(float* values, uint32_t count);
void multiply_in_place(float* values, const float* factors, uint32_t count);
void add_in_place(float* values, const float* addends, uint32_t count);
void scale_in_place(float* values, float factor, uint32_t count);
void rotate_pairs(float* values, uint32_t count, const float* cosines, const float* sines);

void to_half(const float* input, uint32_t count, uint16_t* output);
float dot_with_half(const float* left, const uint16_t* right, uint32_t count);
void add_scaled_half(float* accumulator, const uint16_t* values, float scale, uint32_t count);

}
