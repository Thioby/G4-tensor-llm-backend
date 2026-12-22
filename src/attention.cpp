#include "attention.hpp"

#include "activations.hpp"
#include "kernels.hpp"

#include <algorithm>
#include <cmath>

namespace g4 {

namespace {

constexpr uint32_t kWidestHead = 512;
constexpr uint32_t kPositionsReadTogether = 32;

template <typename Body>
void for_each_span_of_positions(const HeadQuery* queries, uint32_t query_count, Body&& body) {
    uint32_t first = queries[0].first_visible;
    uint32_t last = 0;
    for (uint32_t index = 0; index < query_count; ++index) {
        first = std::min(first, queries[index].first_visible);
        last = std::max(last, queries[index].first_visible + queries[index].visible);
    }
    for (uint32_t start = first; start < last; start += kPositionsReadTogether) {
        for (uint32_t index = 0; index < query_count; ++index) {
            const HeadQuery& query = queries[index];
            const uint32_t from = std::max(start, query.first_visible);
            const uint32_t to = std::min(start + kPositionsReadTogether, query.first_visible + query.visible);
            if (from < to) body(index, from, to);
        }
    }
}

}

void AttentionMemory::make_room_for(uint32_t tokens, uint32_t heads, uint32_t width) {
    head_count = heads;
    head_width = width;
    keys.assign(static_cast<size_t>(tokens) * heads * width, 0);
    values.assign(static_cast<size_t>(tokens) * heads * width, 0);
}

void RotationTable::fill(uint32_t position, uint32_t head_width, float frequency_base, const float* factors) {
    const uint32_t pair_count = head_width / 2;
    cosines.resize(pair_count);
    sines.resize(pair_count);
    const float step = std::pow(frequency_base, -1.0f / static_cast<float>(pair_count));
    float angle = static_cast<float>(position);
    for (uint32_t pair = 0; pair < pair_count; ++pair) {
        const float scaled = factors ? angle / factors[pair] : angle;
        cosines[pair] = std::cos(scaled);
        sines[pair] = std::sin(scaled);
        angle *= step;
    }
}

void attend_with_one_head(const AttentionMemory& memory, uint32_t memory_head, const HeadQuery* queries,
                          uint32_t query_count) {
    const uint32_t width = memory.head_width;
    const size_t stride = static_cast<size_t>(memory.head_count) * width;
    uint16_t half_queries[kMostTokensAtOnce][kWidestHead];
    for (uint32_t index = 0; index < query_count; ++index) to_half(queries[index].query, width, half_queries[index]);

    for_each_span_of_positions(queries, query_count, [&](uint32_t index, uint32_t from, uint32_t to) {
        float* scores = queries[index].scores - queries[index].first_visible;
        for (uint32_t position = from; position < to; ++position) {
            scores[position] = dot_of_halves(half_queries[index], memory.keys.data() + memory.slot(position, memory_head), width);
        }
    });
    for (uint32_t index = 0; index < query_count; ++index) {
        softmax_in_place(queries[index].scores, queries[index].visible);
        std::fill(queries[index].output, queries[index].output + width, 0.0f);
    }
    for_each_span_of_positions(queries, query_count, [&](uint32_t index, uint32_t from, uint32_t to) {
        const HeadQuery& query = queries[index];
        add_scaled_halves(query.output, memory.values.data() + memory.slot(from, memory_head), stride,
                          query.scores + (from - query.first_visible), to - from, width);
    });
}

}
