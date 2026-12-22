#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace g4 {

struct AttentionMemory {
    std::vector<uint16_t> keys;
    std::vector<uint16_t> values;
    uint32_t head_count = 0;
    uint32_t head_width = 0;

    void make_room_for(uint32_t tokens, uint32_t heads, uint32_t width);
    size_t slot(uint32_t position, uint32_t head) const {
        return (static_cast<size_t>(position) * head_count + head) * head_width;
    }
};

struct RotationTable {
    std::vector<float> cosines;
    std::vector<float> sines;

    void fill(uint32_t position, uint32_t head_width, float frequency_base, const float* factors);
};

struct HeadQuery {
    const float* query;
    uint32_t first_visible;
    uint32_t visible;
    float* scores;
    float* output;
};

void attend_with_one_head(const AttentionMemory& memory, uint32_t memory_head, const HeadQuery* queries,
                          uint32_t query_count);

}
