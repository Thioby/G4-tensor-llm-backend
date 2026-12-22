#include "buffers.glsl"

#define TOKENS_TOGETHER 2
#define PARTS 4

layout(local_size_x = LANES * PARTS) in;

layout(push_constant) uniform Work {
    HalfVectors queries;
    HalfVectors keys;
    HalfVectors values;
    Vectors scores;
    Vectors attended;
    uint head_vectors;
    uint token_count;
    uint first_position;
    uint position_count;
    uint seen_by_first_token;
    uint window;
};

uint score_place(uint position_index, uint token_pair, uint head_group) {
    return (position_index * (token_count / TOKENS_TOGETHER) + token_pair) * HEAD_GROUPS * TOKENS_TOGETHER +
           head_group * TOKENS_TOGETHER;
}

uint memory_place(uint position, uint head_group) { return position * MEMORY_HEADS + head_group % MEMORY_HEADS; }
