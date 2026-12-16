#pragma once

#include "gguf_file.hpp"
#include "kernels.hpp"
#include "output_shortlist.hpp"
#include "worker_pool.hpp"

#include <array>
#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

namespace g4 {

enum class Phase { LayerInputs, AttentionWeights, Attention, FeedForward, LayerEmbedding, Output, Count };

class Gemma4 {
public:
    bool load(const GgufFile& file, uint32_t context_tokens, std::string* problem);

    const float* logits_after(uint32_t token, WorkerPool& pool);
    void remember(uint32_t token, WorkerPool& pool);
    uint32_t most_likely_token() const;
    float lead_of_most_likely_token() const;

    void shortlist_output_rows(uint32_t candidates, WorkerPool& pool);
    uint32_t rank_in_output_shortlist(uint32_t token, WorkerPool& pool);

    void read_weights_in_tiles_of(uint32_t bytes) { tile_bytes_ = bytes; }
    uint64_t weight_bytes_read_per_token() const { return weight_bytes_read_per_token_; }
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
        std::vector<uint16_t> keys;
        std::vector<uint16_t> values;
    };

    void multiply(const Tensor& weights, const float* input, float* output, WorkerPool& pool);
    void run_layers(uint32_t token, uint32_t layer_count, WorkerPool& pool);
    void fill_rotation_tables();
    void prepare_layer_inputs(uint32_t token, WorkerPool& pool);
    void attend(Layer& layer, WorkerPool& pool);
    void score_shortlisted_rows(WorkerPool& pool);
    void charge_time_since_last_charge_to(Phase phase);

    std::vector<Layer> layers_;
    const Tensor* token_embedding_ = nullptr;
    const Tensor* layer_token_embedding_ = nullptr;
    const Tensor* layer_input_projection_ = nullptr;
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
    uint32_t layers_with_memory_ = 0;
    uint32_t tile_bytes_ = 64 * 1024;
    float epsilon_ = 1e-6f;
    float full_frequency_base_ = 1000000.0f;
    float sliding_frequency_base_ = 10000.0f;
    uint32_t full_head_width_ = 0;
    uint32_t sliding_head_width_ = 0;
    uint64_t weight_bytes_read_per_token_ = 0;

    std::vector<float> stream_;
    std::vector<float> normalized_;
    std::vector<float> after_attention_;
    std::vector<float> queries_;
    std::vector<float> fresh_keys_;
    std::vector<float> fresh_values_;
    std::vector<float> attended_;
    std::vector<float> gated_;
    std::vector<float> raised_;
    std::vector<float> projected_;
    std::vector<float> layer_inputs_;
    std::vector<float> layer_projection_;
    std::vector<float> wide_scratch_;
    std::vector<float> scores_;
    std::vector<float> logits_;
    std::vector<float> full_cosines_, full_sines_, sliding_cosines_, sliding_sines_;
    std::vector<int8_t> quantized_values_;
    std::vector<float> quantized_scales_;
    std::vector<int32_t> quantized_offsets_;

    std::array<double, static_cast<size_t>(Phase::Count)> phase_seconds_{};
    std::chrono::steady_clock::time_point last_charge_;

    OutputShortlist output_shortlist_;
    bool output_shortlist_built_ = false;
    uint32_t output_candidates_ = 0;
};

}
