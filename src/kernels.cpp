#include "kernels.hpp"

#include <arm_neon.h>

#include <cmath>
#include <cstring>

namespace g4 {

namespace {

constexpr size_t kPrefetchDistance = 512;

inline float half_scale_at(const uint8_t* block) {
    __fp16 scale;
    std::memcpy(&scale, block, sizeof(scale));
    return static_cast<float>(scale);
}

inline uint16_t half_bits_at(const uint8_t* block) {
    uint16_t bits;
    std::memcpy(&bits, block, sizeof(bits));
    return bits;
}

inline float32x4_t four_block_scales(const uint8_t* blocks, size_t block_bytes) {
    const uint64_t packed = static_cast<uint64_t>(half_bits_at(blocks)) |
                            static_cast<uint64_t>(half_bits_at(blocks + block_bytes)) << 16 |
                            static_cast<uint64_t>(half_bits_at(blocks + 2 * block_bytes)) << 32 |
                            static_cast<uint64_t>(half_bits_at(blocks + 3 * block_bytes)) << 48;
    return vcvt_f32_f16(vreinterpret_f16_u64(vcreate_u64(packed)));
}

struct Q4Block {
    static constexpr uint32_t kBytes = kQ4BlockBytes;
    static constexpr bool kStoredWithoutSign = true;

    static int32x4_t dot(const uint8_t* block, int8x16_t input_low, int8x16_t input_high) {
        const uint8x16_t packed = vld1q_u8(block + 2);
        const int8x16_t low = vreinterpretq_s8_u8(vandq_u8(packed, vdupq_n_u8(0x0f)));
        const int8x16_t high = vreinterpretq_s8_u8(vshrq_n_u8(packed, 4));
        return vdotq_s32(vdotq_s32(vdupq_n_s32(0), low, input_low), high, input_high);
    }
};

struct Q8Block {
    static constexpr uint32_t kBytes = kQ8BlockBytes;
    static constexpr bool kStoredWithoutSign = false;

    static int32x4_t dot(const uint8_t* block, int8x16_t input_low, int8x16_t input_high) {
        const int8_t* weights = reinterpret_cast<const int8_t*>(block + 2);
        return vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(weights), input_low), vld1q_s8(weights + 16),
                         input_high);
    }
};

struct FourBlocksOfInput {
    int8x16_t halves[8];
    float32x4_t scales;
    int32x4_t offsets;

    FourBlocksOfInput(QuantizedVector input, uint32_t block) {
        const int8_t* values = input.values + static_cast<size_t>(block) * kBlockWidth;
        for (uint32_t half = 0; half < 8; ++half) halves[half] = vld1q_s8(values + half * 16);
        scales = vld1q_f32(input.block_scales + block);
        offsets = vld1q_s32(input.block_offsets + block);
    }
};

template <typename Block>
inline float32x4_t add_four_blocks_dot(float32x4_t sum, const uint8_t* weights, const FourBlocksOfInput& input) {
    const int32x4_t first = Block::dot(weights, input.halves[0], input.halves[1]);
    const int32x4_t second = Block::dot(weights + Block::kBytes, input.halves[2], input.halves[3]);
    const int32x4_t third = Block::dot(weights + 2 * Block::kBytes, input.halves[4], input.halves[5]);
    const int32x4_t fourth = Block::dot(weights + 3 * Block::kBytes, input.halves[6], input.halves[7]);
    int32x4_t block_sums = vpaddq_s32(vpaddq_s32(first, second), vpaddq_s32(third, fourth));
    if (Block::kStoredWithoutSign) block_sums = vaddq_s32(block_sums, input.offsets);
    const float32x4_t scales = vmulq_f32(four_block_scales(weights, Block::kBytes), input.scales);
    return vfmaq_f32(sum, vcvtq_f32_s32(block_sums), scales);
}

template <typename Block>
inline float leftover_blocks_dot(const uint8_t* row, uint32_t first_block, uint32_t block_count,
                                 QuantizedVector input) {
    float total = 0;
    for (uint32_t block = first_block; block < block_count; ++block) {
        const uint8_t* weights = row + static_cast<size_t>(block) * Block::kBytes;
        const int8_t* values = input.values + static_cast<size_t>(block) * kBlockWidth;
        int32_t block_sum = vaddvq_s32(Block::dot(weights, vld1q_s8(values), vld1q_s8(values + 16)));
        if (Block::kStoredWithoutSign) block_sum += input.block_offsets[block];
        total += static_cast<float>(block_sum) * half_scale_at(weights) * input.block_scales[block];
    }
    return total;
}

template <typename Block>
inline float row_dot(const uint8_t* row, uint32_t block_count, QuantizedVector input) {
    float32x4_t sum = vdupq_n_f32(0);
    uint32_t block = 0;
    for (; block + 4 <= block_count; block += 4) {
        const uint8_t* weights = row + static_cast<size_t>(block) * Block::kBytes;
        __builtin_prefetch(weights + kPrefetchDistance);
        const FourBlocksOfInput four_blocks(input, block);
        sum = add_four_blocks_dot<Block>(sum, weights, four_blocks);
    }
    return vaddvq_f32(sum) + leftover_blocks_dot<Block>(row, block, block_count, input);
}

template <typename Block>
inline void multiply_rows(const uint8_t* weights, uint32_t columns, QuantizedVector input, float* output,
                          uint32_t first_row, uint32_t last_row) {
    const uint32_t block_count = columns / kBlockWidth;
    const size_t row_bytes = static_cast<size_t>(block_count) * Block::kBytes;
    for (uint32_t row = first_row; row < last_row; ++row) {
        output[row] = row_dot<Block>(weights + row * row_bytes, block_count, input);
    }
}

inline float32x4_t bf16_to_float(uint16x4_t halves) {
    return vreinterpretq_f32_u32(vshll_n_u16(halves, 16));
}

}

void quantize_to_int8_blocks(const float* input, uint32_t count, int8_t* values, float* block_scales,
                             int32_t* block_offsets) {
    const uint32_t block_count = count / kBlockWidth;
    for (uint32_t block = 0; block < block_count; ++block) {
        const float* source = input + static_cast<size_t>(block) * kBlockWidth;
        float32x4_t largest = vdupq_n_f32(0);
        for (uint32_t lane = 0; lane < kBlockWidth; lane += 4) {
            largest = vmaxq_f32(largest, vabsq_f32(vld1q_f32(source + lane)));
        }
        const float step = vmaxvq_f32(largest) / 127.0f;
        const float inverse_step = step != 0.0f ? 1.0f / step : 0.0f;
        block_scales[block] = static_cast<float>(static_cast<__fp16>(step));

        int8_t* target = values + static_cast<size_t>(block) * kBlockWidth;
        for (uint32_t lane = 0; lane < kBlockWidth; lane += 8) {
            const int32x4_t first = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(source + lane), inverse_step));
            const int32x4_t second = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(source + lane + 4), inverse_step));
            vst1_s8(target + lane, vmovn_s16(vcombine_s16(vmovn_s32(first), vmovn_s32(second))));
        }
        block_offsets[block] = -8 * (vaddlvq_s8(vld1q_s8(target)) + vaddlvq_s8(vld1q_s8(target + 16)));
    }
}

void multiply_q4_rows(const uint8_t* weights, uint32_t columns, QuantizedVector input, float* output,
                      uint32_t first_row, uint32_t last_row) {
    multiply_rows<Q4Block>(weights, columns, input, output, first_row, last_row);
}

void multiply_q8_rows(const uint8_t* weights, uint32_t columns, QuantizedVector input, float* output,
                      uint32_t first_row, uint32_t last_row) {
    multiply_rows<Q8Block>(weights, columns, input, output, first_row, last_row);
}

void multiply_bf16_rows(const uint8_t* weights, uint32_t columns, const float* input, float* output,
                        uint32_t first_row, uint32_t last_row) {
    const size_t row_bytes = static_cast<size_t>(columns) * 2;
    for (uint32_t row = first_row; row < last_row; ++row) {
        const uint16_t* row_weights = reinterpret_cast<const uint16_t*>(weights + row * row_bytes);
        float32x4_t sum_a = vdupq_n_f32(0);
        float32x4_t sum_b = vdupq_n_f32(0);
        uint32_t column = 0;
        for (; column + 8 <= columns; column += 8) {
            sum_a = vfmaq_f32(sum_a, bf16_to_float(vld1_u16(row_weights + column)), vld1q_f32(input + column));
            sum_b = vfmaq_f32(sum_b, bf16_to_float(vld1_u16(row_weights + column + 4)),
                              vld1q_f32(input + column + 4));
        }
        float sum = vaddvq_f32(vaddq_f32(sum_a, sum_b));
        for (; column < columns; ++column) {
            uint32_t bits = static_cast<uint32_t>(row_weights[column]) << 16;
            float weight;
            std::memcpy(&weight, &bits, sizeof(weight));
            sum += weight * input[column];
        }
        output[row] = sum;
    }
}

void expand_q4_row(const uint8_t* row, uint32_t columns, float scale, float* output) {
    const uint32_t block_count = columns / kBlockWidth;
    for (uint32_t block = 0; block < block_count; ++block) {
        const uint8_t* source = row + static_cast<size_t>(block) * kQ4BlockBytes;
        const float step = half_scale_at(source) * scale;
        float* target = output + static_cast<size_t>(block) * kBlockWidth;
        for (uint32_t index = 0; index < 16; ++index) {
            const uint8_t packed = source[2 + index];
            target[index] = static_cast<float>((packed & 0x0f) - 8) * step;
            target[index + 16] = static_cast<float>((packed >> 4) - 8) * step;
        }
    }
}

void expand_q8_row(const uint8_t* row, uint32_t columns, float scale, float* output) {
    const uint32_t block_count = columns / kBlockWidth;
    for (uint32_t block = 0; block < block_count; ++block) {
        const uint8_t* source = row + static_cast<size_t>(block) * kQ8BlockBytes;
        const float step = half_scale_at(source) * scale;
        const int8_t* quantized = reinterpret_cast<const int8_t*>(source + 2);
        float* target = output + static_cast<size_t>(block) * kBlockWidth;
        for (uint32_t index = 0; index < kBlockWidth; ++index) {
            target[index] = static_cast<float>(quantized[index]) * step;
        }
    }
}

void round_to_bf16(const float* input, uint32_t count, float* output) {
    for (uint32_t index = 0; index < count; ++index) {
        uint32_t bits;
        std::memcpy(&bits, input + index, sizeof(bits));
        bits = (bits + (0x7fff + ((bits >> 16) & 1))) & 0xffff0000u;
        std::memcpy(output + index, &bits, sizeof(bits));
    }
}

void rms_normalize(const float* input, const float* weight, uint32_t count, float epsilon, float* output) {
    float32x4_t squares = vdupq_n_f32(0);
    uint32_t index = 0;
    for (; index + 4 <= count; index += 4) {
        const float32x4_t values = vld1q_f32(input + index);
        squares = vfmaq_f32(squares, values, values);
    }
    float sum = vaddvq_f32(squares);
    for (; index < count; ++index) sum += input[index] * input[index];
    const float inverse_rms = 1.0f / std::sqrt(sum / static_cast<float>(count) + epsilon);
    if (weight) {
        for (index = 0; index < count; ++index) output[index] = input[index] * inverse_rms * weight[index];
    } else {
        for (index = 0; index < count; ++index) output[index] = input[index] * inverse_rms;
    }
}

void gelu_in_place(float* values, uint32_t count) {
    constexpr float kCubicTerm = 0.044715f;
    constexpr float kSqrtTwoOverPi = 0.79788456080286535587989211986876f;
    for (uint32_t index = 0; index < count; ++index) {
        const float x = values[index];
        values[index] = 0.5f * x * (1.0f + std::tanh(kSqrtTwoOverPi * x * (1.0f + kCubicTerm * x * x)));
    }
}

void multiply_in_place(float* values, const float* factors, uint32_t count) {
    for (uint32_t index = 0; index < count; ++index) values[index] *= factors[index];
}

void add_in_place(float* values, const float* addends, uint32_t count) {
    for (uint32_t index = 0; index < count; ++index) values[index] += addends[index];
}

void scale_in_place(float* values, float factor, uint32_t count) {
    for (uint32_t index = 0; index < count; ++index) values[index] *= factor;
}

void rotate_pairs(float* values, uint32_t count, const float* cosines, const float* sines) {
    const uint32_t half = count / 2;
    for (uint32_t index = 0; index < half; ++index) {
        const float first = values[index];
        const float second = values[index + half];
        values[index] = first * cosines[index] - second * sines[index];
        values[index + half] = first * sines[index] + second * cosines[index];
    }
}

void to_half(const float* input, uint32_t count, uint16_t* output) {
    for (uint32_t index = 0; index + 4 <= count; index += 4) {
        vst1_u16(output + index, vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(input + index))));
    }
}

float dot_with_half(const float* left, const uint16_t* right, uint32_t count) {
    float32x4_t sum_a = vdupq_n_f32(0);
    float32x4_t sum_b = vdupq_n_f32(0);
    for (uint32_t index = 0; index + 8 <= count; index += 8) {
        sum_a = vfmaq_f32(sum_a, vld1q_f32(left + index), vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(right + index))));
        sum_b = vfmaq_f32(sum_b, vld1q_f32(left + index + 4),
                          vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(right + index + 4))));
    }
    return vaddvq_f32(vaddq_f32(sum_a, sum_b));
}

void add_scaled_half(float* accumulator, const uint16_t* values, float scale, uint32_t count) {
    const float32x4_t factor = vdupq_n_f32(scale);
    for (uint32_t index = 0; index + 4 <= count; index += 4) {
        const float32x4_t expanded = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(values + index)));
        vst1q_f32(accumulator + index, vfmaq_f32(vld1q_f32(accumulator + index), expanded, factor));
    }
}

}
