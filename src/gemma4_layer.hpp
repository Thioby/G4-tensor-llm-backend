#pragma once

#include "attention.hpp"
#include "gguf_file.hpp"

#include <cstddef>
#include <cstdint>

namespace g4 {

enum class Phase { LayerInputs, AttentionWeights, Attention, FeedForward, LayerEmbedding, Output, Count };

struct Gemma4Shape {
    uint32_t width = 0;
    uint32_t feed_forward_width = 0;
    uint32_t layer_input_width = 0;
    uint32_t layer_count = 0;
    uint32_t head_count = 0;
    uint32_t memory_head_count = 0;
    uint32_t widest_head = 0;
    uint32_t context_tokens = 0;
    uint32_t window = 0;
    float epsilon = 1e-6f;
};

struct Gemma4Layer {
    const Tensor* attention_norm = nullptr;
    const Tensor* query = nullptr;
    const Tensor* key = nullptr;
    const Tensor* value = nullptr;
    const Tensor* attention_output = nullptr;
    const Tensor* query_norm = nullptr;
    const Tensor* key_norm = nullptr;
    const Tensor* post_attention_norm = nullptr;
    const Tensor* feed_forward_norm = nullptr;
    const Tensor* gate = nullptr;
    const Tensor* up = nullptr;
    const Tensor* down = nullptr;
    const Tensor* post_feed_forward_norm = nullptr;
    const Tensor* embedding_gate = nullptr;
    const Tensor* embedding_projection = nullptr;
    const Tensor* post_embedding_norm = nullptr;
    float output_scale = 1.0f;
    bool sliding = false;
    uint32_t head_width = 0;
    uint32_t memory_layer = 0;
    AttentionMemory memory;

    uint32_t feed_forward_width() const { return static_cast<uint32_t>(gate->rows()); }
};

}
