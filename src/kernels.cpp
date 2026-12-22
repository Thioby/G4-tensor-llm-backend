#include "kernels.hpp"

#include <arm_neon.h>

#include <algorithm>
#include <cmath>
#include <cstring>

namespace g4 {

namespace {

constexpr size_t kPrefetchDistance = 512;
constexpr uint32_t kBlocksKeptInL1 = 80;
constexpr uint32_t kRowsPerBatch = 16;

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

inline void store_two_rows(const float32x4_t* sums, uint32_t token_count, float* outputs, size_t output_stride) {
    for (uint32_t token = 0; token < token_count; ++token) {
        const float32x4_t both = sums[token / 2];
        const float32x4_t own = token % 2 ? vuzp2q_f32(both, both) : vuzp1q_f32(both, both);
        vst1_f32(outputs + token * output_stride, vget_low_f32(own));
    }
}

struct TwoRowsOfBlock {
    int8x16_t eights[4];

    TwoRowsOfBlock(const uint8_t* upper, const uint8_t* lower) {
        const uint64x2_t upper_packed = vreinterpretq_u64_u8(vld1q_u8(upper + 2));
        const uint64x2_t lower_packed = vreinterpretq_u64_u8(vld1q_u8(lower + 2));
        const uint8x16_t front = vreinterpretq_u8_u64(vzip1q_u64(upper_packed, lower_packed));
        const uint8x16_t back = vreinterpretq_u8_u64(vzip2q_u64(upper_packed, lower_packed));
        const uint8x16_t low_nibble = vdupq_n_u8(0x0f);
        eights[0] = vreinterpretq_s8_u8(vandq_u8(front, low_nibble));
        eights[1] = vreinterpretq_s8_u8(vandq_u8(back, low_nibble));
        eights[2] = vreinterpretq_s8_u8(vshrq_n_u8(front, 4));
        eights[3] = vreinterpretq_s8_u8(vshrq_n_u8(back, 4));
    }
};

template <uint32_t PairCount>
inline void add_dots_of_two_q4_rows(const uint8_t* upper, const uint8_t* lower, size_t row_bytes, uint32_t first_block,
                                    uint32_t last_block, const TokenPair* pairs, float32x4_t* sums) {
    float32x4_t totals[PairCount];
    for (uint32_t pair = 0; pair < PairCount; ++pair) totals[pair] = sums[pair];
    for (uint32_t group = first_block; group < last_block; group += 4) {
        const uint8_t* upper_blocks = upper + static_cast<size_t>(group) * kQ4BlockBytes;
        const uint8_t* lower_blocks = lower + static_cast<size_t>(group) * kQ4BlockBytes;
        __builtin_prefetch(upper_blocks + 2 * row_bytes);
        __builtin_prefetch(lower_blocks + 2 * row_bytes);
        const float32x4_t upper_scales = four_block_scales(upper_blocks, kQ4BlockBytes);
        const float32x4_t lower_scales = four_block_scales(lower_blocks, kQ4BlockBytes);
        const float32x4_t early = vzip1q_f32(upper_scales, lower_scales);
        const float32x4_t late = vzip2q_f32(upper_scales, lower_scales);
        const float32x4_t row_scales[4] = {vzip1q_f32(early, early), vzip2q_f32(early, early),
                                           vzip1q_f32(late, late), vzip2q_f32(late, late)};
        for (uint32_t step = 0; step < 4; ++step) {
            const size_t block = group + step;
            const TwoRowsOfBlock weights(upper_blocks + step * kQ4BlockBytes, lower_blocks + step * kQ4BlockBytes);
            for (uint32_t pair = 0; pair < PairCount; ++pair) {
                const int8_t* values = pairs[pair].values.data() + block * kBlockWidth * 2;
                int32x4_t products = vld1q_s32(pairs[pair].block_offsets.data() + block * 4);
                products = vmmlaq_s32(products, weights.eights[0], vld1q_s8(values));
                products = vmmlaq_s32(products, weights.eights[1], vld1q_s8(values + 16));
                products = vmmlaq_s32(products, weights.eights[2], vld1q_s8(values + 32));
                products = vmmlaq_s32(products, weights.eights[3], vld1q_s8(values + 48));
                const float32x4_t scales =
                    vmulq_f32(row_scales[step], vld1q_f32(pairs[pair].block_scales.data() + block * 4));
                totals[pair] = vfmaq_f32(totals[pair], vcvtq_f32_s32(products), scales);
            }
        }
    }
    for (uint32_t pair = 0; pair < PairCount; ++pair) sums[pair] = totals[pair];
}

template <uint32_t PairCount>
void multiply_q4_rows_by_pairs(const uint8_t* weights, uint32_t columns, const TokenPair* pairs, uint32_t token_count,
                               float* outputs, size_t output_stride, uint32_t first_row, uint32_t last_row) {
    const uint32_t block_count = columns / kBlockWidth;
    const size_t row_bytes = static_cast<size_t>(block_count) * kQ4BlockBytes;
    for (uint32_t batch = first_row; batch < last_row; batch += kRowsPerBatch) {
        const uint32_t pair_of_rows_count = (std::min(last_row, batch + kRowsPerBatch) - batch) / 2;
        float32x4_t sums[kRowsPerBatch / 2][PairCount];
        for (auto& row_sums : sums) std::fill(row_sums, row_sums + PairCount, vdupq_n_f32(0));
        for (uint32_t first_block = 0; first_block < block_count; first_block += kBlocksKeptInL1) {
            const uint32_t last_block = std::min(block_count, first_block + kBlocksKeptInL1);
            for (uint32_t rows = 0; rows < pair_of_rows_count; ++rows) {
                const uint8_t* upper = weights + (batch + rows * 2) * row_bytes;
                add_dots_of_two_q4_rows<PairCount>(upper, upper + row_bytes, row_bytes, first_block, last_block, pairs,
                                                   sums[rows]);
            }
        }
        for (uint32_t rows = 0; rows < pair_of_rows_count; ++rows) {
            store_two_rows(sums[rows], token_count, outputs + batch + rows * 2, output_stride);
        }
    }
}

inline int8x16_t sixteen_values(const TokenPair& pair, uint32_t token, uint32_t sixteen) {
    const int8_t* values = pair.values.data() + static_cast<size_t>(sixteen) * 32 + token * 8;
    return vcombine_s8(vld1_s8(values), vld1_s8(values + 16));
}

struct Q6Block {
    int8_t values[kQ6BlockWidth];
    const int8_t* scales;
    float step;

    explicit Q6Block(const uint8_t* block) {
        const uint8_t* low_bits = block;
        const uint8_t* high_bits = block + 128;
        scales = reinterpret_cast<const int8_t*>(block + 192);
        step = half_scale_at(block + 208);
        const uint8x16_t nibble = vdupq_n_u8(0x0f);
        const uint8x16_t two_bits = vdupq_n_u8(0x30);
        const int8x16_t middle = vdupq_n_s8(32);
        const auto store = [&](int8_t* target, uint8x16_t low, uint8x16_t high) {
            vst1q_s8(target, vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(low, vandq_u8(high, two_bits))), middle));
        };
        for (uint32_t half = 0; half < 2; ++half) {
            for (uint32_t offset = 0; offset < 32; offset += 16) {
                const uint8x16_t high = vld1q_u8(high_bits + half * 32 + offset);
                const uint8x16_t first = vld1q_u8(low_bits + half * 64 + offset);
                const uint8x16_t second = vld1q_u8(low_bits + half * 64 + 32 + offset);
                int8_t* target = values + half * 128 + offset;
                store(target, vandq_u8(first, nibble), vshlq_n_u8(high, 4));
                store(target + 32, vandq_u8(second, nibble), vshlq_n_u8(high, 2));
                store(target + 64, vshrq_n_u8(first, 4), high);
                store(target + 96, vshrq_n_u8(second, 4), vshrq_n_u8(high, 2));
            }
        }
    }
};

inline float32x4_t exp_of(float32x4_t values) {
    const float32x4_t bounded = vminq_f32(vmaxq_f32(values, vdupq_n_f32(-87.0f)), vdupq_n_f32(88.0f));
    const float32x4_t power = vrndnq_f32(vmulq_n_f32(bounded, 1.44269504f));
    float32x4_t rest = vfmsq_n_f32(bounded, power, 0.693145752f);
    rest = vfmsq_n_f32(rest, power, 1.42860677e-6f);
    float32x4_t series = vfmaq_n_f32(vdupq_n_f32(8.33333377e-3f), rest, 1.38888892e-3f);
    series = vfmaq_f32(vdupq_n_f32(4.16666679e-2f), series, rest);
    series = vfmaq_f32(vdupq_n_f32(1.66666672e-1f), series, rest);
    series = vfmaq_f32(vdupq_n_f32(0.5f), series, rest);
    series = vfmaq_f32(vdupq_n_f32(1.0f), series, rest);
    series = vfmaq_f32(vdupq_n_f32(1.0f), series, rest);
    const int32x4_t exponent = vshlq_n_s32(vcvtq_s32_f32(power), 23);
    return vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(series), exponent));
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

void quantize_pair_to_int8_blocks(const float* first, const float* second, uint32_t first_block, uint32_t last_block,
                                  TokenPair& pair) {
    const float* sources[2] = {first, second};
    for (uint32_t block = first_block; block < last_block; ++block) {
        int8_t* target = pair.values.data() + static_cast<size_t>(block) * kBlockWidth * 2;
        for (uint32_t token = 0; token < 2; ++token) {
            int8_t values[kBlockWidth];
            float scale;
            int32_t offset;
            quantize_to_int8_blocks(sources[token] + static_cast<size_t>(block) * kBlockWidth, kBlockWidth, values,
                                    &scale, &offset);
            for (uint32_t eight = 0; eight < 4; ++eight) {
                std::memcpy(target + eight * 16 + token * 8, values + eight * 8, 8);
            }
            for (uint32_t row = 0; row < 2; ++row) {
                pair.block_scales[static_cast<size_t>(block) * 4 + row * 2 + token] = scale;
                pair.block_offsets[static_cast<size_t>(block) * 4 + row * 2 + token] = offset;
            }
        }
    }
}

void multiply_q4_rows(const uint8_t* weights, uint32_t columns, const TokenPair* pairs, uint32_t token_count,
                      float* outputs, size_t output_stride, uint32_t first_row, uint32_t last_row) {
    using Multiply = decltype(&multiply_q4_rows_by_pairs<1>);
    constexpr Multiply kByPairCount[] = {multiply_q4_rows_by_pairs<1>, multiply_q4_rows_by_pairs<2>,
                                         multiply_q4_rows_by_pairs<3>, multiply_q4_rows_by_pairs<4>};
    constexpr uint32_t kMostTokens = 8;
    for (uint32_t token = 0; token < token_count; token += kMostTokens) {
        const uint32_t now = token_count - token < kMostTokens ? token_count - token : kMostTokens;
        kByPairCount[(now + 1) / 2 - 1](weights, columns, pairs + token / 2, now, outputs + token * output_stride,
                                        output_stride, first_row, last_row);
    }
}

float dot_q8_row(const uint8_t* row, uint32_t columns, const TokenPair& pair, uint32_t token) {
    const uint32_t block_count = columns / kBlockWidth;
    float32x4_t sum = vdupq_n_f32(0);
    for (uint32_t block = 0; block < block_count; ++block) {
        const uint8_t* packed = row + static_cast<size_t>(block) * kQ8BlockBytes;
        __builtin_prefetch(packed + kPrefetchDistance);
        const int8_t* row_values = reinterpret_cast<const int8_t*>(packed + 2);
        int32x4_t products = vdupq_n_s32(0);
        for (uint32_t half = 0; half < 2; ++half) {
            products = vdotq_s32(products, vld1q_s8(row_values + half * 16), sixteen_values(pair, token, block * 2 + half));
        }
        const float scale = half_scale_at(packed) * pair.block_scales[static_cast<size_t>(block) * 4 + token];
        sum = vfmaq_n_f32(sum, vcvtq_f32_s32(products), scale);
    }
    return vaddvq_f32(sum);
}

float dot_q6_row(const uint8_t* row, uint32_t columns, const TokenPair& pair, uint32_t token) {
    float sum = 0;
    for (uint32_t index = 0; index < columns / kQ6BlockWidth; ++index) {
        __builtin_prefetch(row + (index + 2) * kQ6BlockBytes);
        __builtin_prefetch(row + (index + 2) * kQ6BlockBytes + 128);
        const Q6Block block(row + static_cast<size_t>(index) * kQ6BlockBytes);
        float block_sum = 0;
        for (uint32_t sixteen = 0; sixteen < kQ6BlockWidth / 16; ++sixteen) {
            const uint32_t position = index * (kQ6BlockWidth / 16) + sixteen;
            const int32_t products = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(block.values + sixteen * 16),
                                                          sixteen_values(pair, token, position)));
            block_sum += static_cast<float>(products * block.scales[sixteen]) *
                         pair.block_scales[static_cast<size_t>(position / 2) * 4 + token];
        }
        sum += block_sum * block.step;
    }
    return sum;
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

void half_to_bf16(const uint16_t* input, size_t count, uint16_t* output) {
    for (size_t index = 0; index < count; index += 4) {
        const float32x4_t values = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(input + index)));
        vst1_u16(output + index, vreinterpret_u16_bf16(vcvt_bf16_f32(values)));
    }
}

void interleave_pair_as_bf16(const float* first, const float* second, uint32_t count, uint16_t* output) {
    for (uint32_t index = 0; index < count; index += 4) {
        const bfloat16x8_t both = vcvtq_high_bf16_f32(vcvtq_low_bf16_f32(vld1q_f32(first + index)), vld1q_f32(second + index));
        vst1q_u16(output + index * 2, vreinterpretq_u16_bf16(both));
    }
}

void multiply_bf16_rows_by_pair(const uint8_t* weights, uint32_t columns, const uint16_t* pair, uint32_t token_count,
                                float* outputs, size_t output_stride, uint32_t first_row, uint32_t last_row) {
    const uint16_t* rows = reinterpret_cast<const uint16_t*>(weights);
    for (uint32_t row = first_row; row < last_row; row += 2) {
        const uint16_t* upper = rows + static_cast<size_t>(row) * columns;
        const uint16_t* lower = upper + columns;
        float32x4_t early = vdupq_n_f32(0);
        float32x4_t late = vdupq_n_f32(0);
        for (uint32_t column = 0; column < columns; column += 8) {
            __builtin_prefetch(upper + column + 2 * columns);
            __builtin_prefetch(lower + column + 2 * columns);
            const uint64x2_t top = vreinterpretq_u64_u16(vld1q_u16(upper + column));
            const uint64x2_t bottom = vreinterpretq_u64_u16(vld1q_u16(lower + column));
            early = vbfmmlaq_f32(early, vreinterpretq_bf16_u64(vzip1q_u64(top, bottom)),
                                 vreinterpretq_bf16_u16(vld1q_u16(pair + column * 2)));
            late = vbfmmlaq_f32(late, vreinterpretq_bf16_u64(vzip2q_u64(top, bottom)),
                                vreinterpretq_bf16_u16(vld1q_u16(pair + column * 2 + 8)));
        }
        const float32x4_t sum = vaddq_f32(early, late);
        store_two_rows(&sum, token_count, outputs + row, output_stride);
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

void expand_q6_row(const uint8_t* row, uint32_t columns, float scale, float* output) {
    for (uint32_t index = 0; index < columns / kQ6BlockWidth; ++index) {
        const Q6Block block(row + static_cast<size_t>(index) * kQ6BlockBytes);
        float* target = output + static_cast<size_t>(index) * kQ6BlockWidth;
        for (uint32_t position = 0; position < kQ6BlockWidth; ++position) {
            target[position] = static_cast<float>(block.values[position] * block.scales[position / 16]) * block.step * scale;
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

void gelu_then_multiply(const float* input, const float* factors, uint32_t count, float* output) {
    constexpr float kCubicTerm = 0.044715f;
    constexpr float kMinusTwoSqrtTwoOverPi = -1.59576912f;
    const float32x4_t one = vdupq_n_f32(1.0f);
    for (uint32_t index = 0; index < count; index += 4) {
        const float32x4_t x = vld1q_f32(input + index);
        const float32x4_t bent = vmulq_f32(x, vfmaq_n_f32(one, vmulq_f32(x, x), kCubicTerm));
        const float32x4_t gelu = vdivq_f32(x, vaddq_f32(one, exp_of(vmulq_n_f32(bent, kMinusTwoSqrtTwoOverPi))));
        vst1q_f32(output + index, vmulq_f32(gelu, vld1q_f32(factors + index)));
    }
}

void softmax_in_place(float* values, uint32_t count) {
    float highest = values[0];
    for (uint32_t index = 1; index < count; ++index) highest = values[index] > highest ? values[index] : highest;
    float32x4_t totals = vdupq_n_f32(0);
    uint32_t index = 0;
    for (; index + 4 <= count; index += 4) {
        const float32x4_t raised = exp_of(vsubq_f32(vld1q_f32(values + index), vdupq_n_f32(highest)));
        vst1q_f32(values + index, raised);
        totals = vaddq_f32(totals, raised);
    }
    float total = vaddvq_f32(totals);
    for (; index < count; ++index) {
        values[index] = vgetq_lane_f32(exp_of(vdupq_n_f32(values[index] - highest)), 0);
        total += values[index];
    }
    scale_in_place(values, 1.0f / total, count);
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

float dot_of_halves(const uint16_t* left, const uint16_t* right, uint32_t count) {
    float32x4_t sums[4] = {vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0)};
    for (uint32_t index = 0; index < count; index += 16) {
        const float16x8_t left_front = vreinterpretq_f16_u16(vld1q_u16(left + index));
        const float16x8_t left_back = vreinterpretq_f16_u16(vld1q_u16(left + index + 8));
        const float16x8_t right_front = vreinterpretq_f16_u16(vld1q_u16(right + index));
        const float16x8_t right_back = vreinterpretq_f16_u16(vld1q_u16(right + index + 8));
        sums[0] = vfmlalq_low_f16(sums[0], left_front, right_front);
        sums[1] = vfmlalq_high_f16(sums[1], left_front, right_front);
        sums[2] = vfmlalq_low_f16(sums[2], left_back, right_back);
        sums[3] = vfmlalq_high_f16(sums[3], left_back, right_back);
    }
    return vaddvq_f32(vaddq_f32(vaddq_f32(sums[0], sums[1]), vaddq_f32(sums[2], sums[3])));
}

template <uint32_t RowCount>
inline void add_scaled_rows(float* accumulator, const uint16_t* const* rows, float16x4_t scales, uint32_t count) {
    for (uint32_t index = 0; index < count; index += 8) {
        float32x4_t low = vld1q_f32(accumulator + index);
        float32x4_t high = vld1q_f32(accumulator + index + 4);
        const auto add_row = [&]<int Row>() {
            const float16x8_t halves = vreinterpretq_f16_u16(vld1q_u16(rows[Row] + index));
            low = vfmlalq_lane_low_f16(low, halves, scales, Row);
            high = vfmlalq_lane_high_f16(high, halves, scales, Row);
        };
        add_row.template operator()<0>();
        if constexpr (RowCount > 1) add_row.template operator()<1>();
        if constexpr (RowCount > 2) add_row.template operator()<2>();
        if constexpr (RowCount > 3) add_row.template operator()<3>();
        vst1q_f32(accumulator + index, low);
        vst1q_f32(accumulator + index + 4, high);
    }
}

void add_scaled_halves(float* accumulator, const uint16_t* values, size_t stride, const float* scales, uint32_t rows,
                       uint32_t count) {
    const uint16_t* waiting[4];
    __fp16 waiting_scales[4] = {};
    uint32_t waiting_count = 0;
    for (uint32_t row = 0; row < rows; ++row) {
        const __fp16 scale = static_cast<__fp16>(scales[row]);
        if (scale == 0) continue;
        waiting[waiting_count] = values + row * stride;
        waiting_scales[waiting_count] = scale;
        if (++waiting_count < 4) continue;
        add_scaled_rows<4>(accumulator, waiting, vld1_f16(waiting_scales), count);
        waiting_count = 0;
    }
    const float16x4_t last_scales = vld1_f16(waiting_scales);
    if (waiting_count == 3) add_scaled_rows<3>(accumulator, waiting, last_scales, count);
    if (waiting_count == 2) add_scaled_rows<2>(accumulator, waiting, last_scales, count);
    if (waiting_count == 1) add_scaled_rows<1>(accumulator, waiting, last_scales, count);
}

}
