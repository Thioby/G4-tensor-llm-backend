#pragma once

#include "attention.hpp"
#include "gemma4.hpp"
#include "gguf_file.hpp"
#include "worker_pool.hpp"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace g4 {

struct DraftedToken {
    uint32_t token;
    float chance_all_accepted;
};

class Drafter {
public:
    bool load(const GgufFile& file, std::string* problem);

    void draft(const Gemma4& target, uint32_t last_token, const float* hidden_before_last_token, uint32_t most_tokens,
               float least_chance, std::vector<DraftedToken>& drafted, WorkerPool& pool);

private:
    struct Layer {
        const Tensor* attention_norm = nullptr;
        const Tensor* query = nullptr;
        const Tensor* query_norm = nullptr;
        const Tensor* attention_output = nullptr;
        const Tensor* post_attention_norm = nullptr;
        const Tensor* feed_forward_norm = nullptr;
        const Tensor* gate = nullptr;
        const Tensor* up = nullptr;
        const Tensor* down = nullptr;
        const Tensor* post_feed_forward_norm = nullptr;
        float output_scale = 1.0f;
    };

    void multiply(const Tensor& weights, const float* input, float* output, WorkerPool& pool);
    void run_layer(const Layer& layer, const AttentionMemory& memory, const RotationTable& rotation,
                   uint32_t first_visible, uint32_t visible, WorkerPool& pool);
    std::pair<uint32_t, float> likeliest_token_and_confidence(WorkerPool& pool);

    std::vector<Layer> layers_;
    const Tensor* input_projection_ = nullptr;
    const Tensor* output_projection_ = nullptr;
    const Tensor* output_norm_ = nullptr;
    const Tensor* cluster_centers_ = nullptr;
    const Tensor* clustered_embedding_ = nullptr;
    const Tensor* token_of_row_ = nullptr;
    uint32_t width_ = 0;
    float epsilon_ = 1e-6f;

    RotationTable sliding_rotation_;
    RotationTable full_rotation_;
    std::vector<float> token_and_hidden_;
    std::vector<float> stream_;
    std::vector<float> normalized_;
    std::vector<float> projected_;
    std::vector<float> queries_;
    std::vector<float> attended_;
    std::vector<float> gated_;
    std::vector<float> raised_;
    std::vector<float> scores_;
    std::vector<float> cluster_scores_;
    std::vector<uint32_t> clusters_;
    std::vector<float> row_scores_;
};

}
