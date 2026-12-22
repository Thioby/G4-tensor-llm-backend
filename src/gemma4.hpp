#pragma once

#include "activations.hpp"
#include "attention.hpp"
#include "gguf_file.hpp"
#include "kernels.hpp"
#include "output_shortlist.hpp"
#include "worker_pool.hpp"

#include <array>
#include <chrono>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <vector>

namespace g4 {

enum class Phase { LayerInputs, AttentionWeights, Attention, FeedForward, LayerEmbedding, Output, Count };

struct NextToken {
    uint32_t token = 0;
    float logit = 0;
    float runner_up_logit = 0;
};

class Gemma4 {
public:
    bool load(const GgufFile& file, uint32_t context_tokens, std::string* problem);

    void remember(const uint32_t* tokens, uint32_t token_count, WorkerPool& pool);
    void read(const uint32_t* tokens, uint32_t token_count, WorkerPool& pool);
    void forget_last(uint32_t token_count) { position_ -= token_count; }

    const NextToken& next_after(uint32_t index, WorkerPool& pool);
    const float* hidden_after(uint32_t index) const { return normalized_.of(index); }
    void embed(uint32_t token, float* output) const;

    uint32_t position() const { return position_; }
    uint32_t width() const { return width_; }
    uint32_t window() const { return window_; }
    const AttentionMemory& last_memory(bool sliding) const { return layers_[layers_with_memory_ - (sliding ? 2 : 1)].memory; }
    void fill_rotation(bool sliding, uint32_t position, RotationTable& table) const;

    void shortlist_output_rows(uint32_t candidates, WorkerPool& pool);
    uint32_t rank_in_output_shortlist(uint32_t index, uint32_t token) const { return output_shortlist_.rank_of(index, token); }

    void read_weights_in_tiles_of(uint32_t bytes) { tile_bytes_ = bytes; }
    uint64_t weight_bytes_read_per_pass() const { return weight_bytes_read_per_pass_; }
    double seconds_in(Phase phase) const { return phase_seconds_[static_cast<size_t>(phase)]; }
    void forget_phase_times() { phase_seconds_.fill(0); }

private:
    struct Layer {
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
    };

    struct Product {
        const Tensor* weights;
        PerToken<float>* output;
    };

    template <typename Body>
    void for_each_pair(WorkerPool& pool, Body&& body);
    void quantize(const PerToken<float>& input, uint32_t pair, uint32_t columns);
    void multiply(std::initializer_list<Product> products, WorkerPool& pool);

    void run_layers(const uint32_t* tokens, uint32_t token_count, uint32_t layer_count, WorkerPool& pool);
    void run_attention(Layer& layer, WorkerPool& pool);
    void run_feed_forward(const Layer& layer, WorkerPool& pool);
    void run_layer_embedding(const Layer& layer, uint32_t index, WorkerPool& pool);
    void prepare_layer_inputs(const uint32_t* tokens, WorkerPool& pool);
    void rotate_and_store(Layer& layer, uint32_t token);
    void attend(const Layer& layer, WorkerPool& pool);
    void choose_next_tokens(uint32_t first, uint32_t last, WorkerPool& pool);
    void charge_time_since_last_charge_to(Phase phase);

    std::vector<Layer> layers_;
    const Tensor* token_embedding_ = nullptr;
    const Tensor* layer_token_embedding_ = nullptr;
    Tensor layer_input_projection_;
    std::vector<uint16_t> converted_projection_;
    const Tensor* layer_input_norm_ = nullptr;
    const Tensor* output_norm_ = nullptr;
    const Tensor* rotation_factors_ = nullptr;

    uint32_t width_ = 0;
    uint32_t feed_forward_width_ = 0;
    uint32_t layer_input_width_ = 0;
    uint32_t head_count_ = 0;
    uint32_t memory_head_count_ = 0;
    uint32_t window_ = 0;
    uint32_t vocabulary_size_ = 0;
    uint32_t context_tokens_ = 0;
    uint32_t position_ = 0;
    uint32_t token_count_ = 0;
    uint32_t layers_with_memory_ = 0;
    uint32_t tile_bytes_ = 64 * 1024;
    float epsilon_ = 1e-6f;
    float full_frequency_base_ = 1000000.0f;
    float sliding_frequency_base_ = 10000.0f;
    uint32_t full_head_width_ = 0;
    uint32_t sliding_head_width_ = 0;
    uint64_t weight_bytes_read_per_pass_ = 0;

    PerToken<float> stream_;
    PerToken<float> normalized_;
    PerToken<float> after_attention_;
    PerToken<float> queries_;
    PerToken<float> fresh_keys_;
    PerToken<float> fresh_values_;
    PerToken<float> attended_;
    PerToken<float> gated_;
    PerToken<float> raised_;
    PerToken<float> projected_;
    PerToken<float> layer_gate_;
    PerToken<float> layer_inputs_;
    PerToken<float> layer_projection_;
    PerToken<uint16_t> stream_pairs_;
    PerToken<float> scores_;
    std::array<RotationTable, kMostTokensAtOnce> full_rotations_;
    std::array<RotationTable, kMostTokensAtOnce> sliding_rotations_;
    std::array<TokenPair, kMostTokensAtOnce / 2> pairs_;
    std::array<NextToken, kMostTokensAtOnce> next_;
    uint32_t chosen_count_ = 0;

    std::array<double, static_cast<size_t>(Phase::Count)> phase_seconds_{};
    std::chrono::steady_clock::time_point last_charge_;

    OutputShortlist output_shortlist_;
    uint32_t output_candidates_ = 0;
};

}
