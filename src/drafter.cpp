#include "drafter.hpp"

#include "kernels.hpp"

#include <algorithm>
#include <numeric>

namespace g4 {

namespace {

constexpr uint32_t kHeadCount = 4;
constexpr uint32_t kClustersSearched = 32;
constexpr float kEachPairCostsMore = 1.25f;
constexpr uint32_t kTileBytes = 64 * 1024;

}

bool Drafter::load(const GgufFile& file, std::string* problem) {
    bool complete = true;
    const auto required = [&](const std::string& name) {
        const Tensor* found = file.tensor(name);
        if (!found) {
            complete = false;
            *problem = "missing drafter tensor " + name;
        }
        return found;
    };
    input_projection_ = required("pre_projection.weight");
    output_projection_ = required("post_projection.weight");
    output_norm_ = required("output_norm.weight");
    cluster_centers_ = required("cluster_centers.weight");
    clustered_embedding_ = required("clustered_embedding.weight");
    token_of_row_ = required("token_of_row");
    layers_.resize(static_cast<size_t>(file.number("drafter.block_count")));
    epsilon_ = static_cast<float>(file.number("drafter.epsilon"));
    for (size_t index = 0; index < layers_.size(); ++index) {
        Layer& layer = layers_[index];
        const auto part = [&](const char* name) {
            return required("blk." + std::to_string(index) + "." + name + ".weight");
        };
        layer.attention_norm = part("attn_norm");
        layer.query = part("attn_q");
        layer.query_norm = part("attn_q_norm");
        layer.attention_output = part("attn_output");
        layer.post_attention_norm = part("post_attention_norm");
        layer.feed_forward_norm = part("ffn_norm");
        layer.gate = part("ffn_gate");
        layer.up = part("ffn_up");
        layer.down = part("ffn_down");
        layer.post_feed_forward_norm = part("post_ffw_norm");
        const Tensor* output_scale = part("layer_output_scale");
        if (!complete) return false;
        layer.output_scale = output_scale->floats()[0];
    }
    if (!complete || layers_.empty()) return false;

    width_ = static_cast<uint32_t>(input_projection_->rows());
    token_and_hidden_.resize(input_projection_->columns());
    stream_.resize(width_);
    normalized_.resize(width_);
    projected_.resize(width_);
    queries_.resize(layers_.back().query->rows());
    attended_.resize(queries_.size());
    gated_.resize(layers_[0].gate->rows());
    raised_.resize(gated_.size());
    cluster_scores_.resize(cluster_centers_->rows());
    clusters_.resize(cluster_scores_.size());
    row_scores_.resize(kClustersSearched * clustered_embedding_->rows() / cluster_scores_.size());
    return true;
}

void Drafter::multiply(const Tensor& weights, const float* input, float* output, WorkerPool& pool) {
    const uint32_t columns = static_cast<uint32_t>(weights.columns());
    const uint32_t rows = static_cast<uint32_t>(weights.rows());
    const uint32_t tile_rows = std::max(1u, kTileBytes / (columns * 2));
    pool.for_each_tile((rows + tile_rows - 1) / tile_rows, [&](uint32_t tile) {
        multiply_bf16_rows(weights.data, columns, input, output, tile * tile_rows,
                           std::min(rows, (tile + 1) * tile_rows));
    });
}

void Drafter::run_layer(const Layer& layer, const AttentionMemory& memory, const RotationTable& rotation,
                        uint32_t first_visible, uint32_t visible, WorkerPool& pool) {
    const uint32_t head_width = memory.head_width;
    rms_normalize(stream_.data(), layer.attention_norm->floats(), width_, epsilon_, normalized_.data());
    multiply(*layer.query, normalized_.data(), queries_.data(), pool);
    pool.for_each_tile(kHeadCount, [&](uint32_t head) {
        float* query = queries_.data() + static_cast<size_t>(head) * head_width;
        rms_normalize(query, layer.query_norm->floats(), head_width, epsilon_, query);
        rotate_pairs(query, head_width, rotation.cosines.data(), rotation.sines.data());
        const HeadQuery head_query{query, first_visible, visible, scores_.data() + static_cast<size_t>(head) * visible,
                                   attended_.data() + static_cast<size_t>(head) * head_width};
        attend_with_one_head(memory, head / (kHeadCount / memory.head_count), &head_query, 1);
    });
    multiply(*layer.attention_output, attended_.data(), projected_.data(), pool);
    rms_normalize(projected_.data(), layer.post_attention_norm->floats(), width_, epsilon_, projected_.data());
    add_in_place(stream_.data(), projected_.data(), width_);

    rms_normalize(stream_.data(), layer.feed_forward_norm->floats(), width_, epsilon_, normalized_.data());
    multiply(*layer.gate, normalized_.data(), gated_.data(), pool);
    multiply(*layer.up, normalized_.data(), raised_.data(), pool);
    gelu_then_multiply(gated_.data(), raised_.data(), static_cast<uint32_t>(gated_.size()), gated_.data());
    multiply(*layer.down, gated_.data(), projected_.data(), pool);
    rms_normalize(projected_.data(), layer.post_feed_forward_norm->floats(), width_, epsilon_, projected_.data());
    add_in_place(stream_.data(), projected_.data(), width_);
    scale_in_place(stream_.data(), layer.output_scale, width_);
}

std::pair<uint32_t, float> Drafter::likeliest_token_and_confidence(WorkerPool& pool) {
    multiply(*cluster_centers_, normalized_.data(), cluster_scores_.data(), pool);
    std::iota(clusters_.begin(), clusters_.end(), 0u);
    std::nth_element(clusters_.begin(), clusters_.begin() + kClustersSearched, clusters_.end(),
                     [&](uint32_t left, uint32_t right) { return cluster_scores_[left] > cluster_scores_[right]; });

    const uint32_t rows_per_cluster = static_cast<uint32_t>(row_scores_.size()) / kClustersSearched;
    const size_t cluster_bytes = static_cast<size_t>(rows_per_cluster) * width_ * 2;
    pool.for_each_tile(kClustersSearched, [&](uint32_t index) {
        multiply_bf16_rows(clustered_embedding_->data + clusters_[index] * cluster_bytes, width_, normalized_.data(),
                           row_scores_.data() + static_cast<size_t>(index) * rows_per_cluster, 0, rows_per_cluster);
    });
    const uint32_t best = static_cast<uint32_t>(
        std::max_element(row_scores_.begin(), row_scores_.end()) - row_scores_.begin());
    softmax_in_place(row_scores_.data(), static_cast<uint32_t>(row_scores_.size()));
    const uint32_t row = clusters_[best / rows_per_cluster] * rows_per_cluster + best % rows_per_cluster;
    return {reinterpret_cast<const uint32_t*>(token_of_row_->data)[row], row_scores_[best]};
}

void Drafter::draft(const Gemma4& target, uint32_t last_token, const float* hidden_before_last_token,
                    uint32_t most_tokens, float least_chance, std::vector<DraftedToken>& drafted, WorkerPool& pool) {
    const uint32_t seen = target.position();
    const uint32_t first_in_window = seen > target.window() ? seen - target.window() : 0;
    target.fill_rotation(true, seen, sliding_rotation_);
    target.fill_rotation(false, seen, full_rotation_);
    scores_.resize(static_cast<size_t>(kHeadCount) * seen);

    float* token_part = token_and_hidden_.data();
    float* hidden_part = token_part + target.width();
    std::copy(hidden_before_last_token, hidden_before_last_token + target.width(), hidden_part);
    drafted.clear();
    float chance_all_accepted = 1.0f;
    float chance_worth_another_pair = least_chance;
    while (drafted.size() < most_tokens) {
        target.embed(drafted.empty() ? last_token : drafted.back().token, token_part);
        multiply(*input_projection_, token_and_hidden_.data(), stream_.data(), pool);
        for (const Layer& layer : layers_) {
            const bool sliding = &layer != &layers_.back();
            const uint32_t first_visible = sliding ? first_in_window : 0;
            run_layer(layer, target.last_memory(sliding), sliding ? sliding_rotation_ : full_rotation_, first_visible,
                      seen - first_visible, pool);
        }
        rms_normalize(stream_.data(), output_norm_->floats(), width_, epsilon_, normalized_.data());
        const auto [token, confidence] = likeliest_token_and_confidence(pool);
        chance_all_accepted *= confidence;
        drafted.push_back({token, chance_all_accepted});
        const bool fills_last_pair = drafted.size() % 2 == 1;
        if (fills_last_pair) {
            if (chance_all_accepted < chance_worth_another_pair) return;
            chance_worth_another_pair *= kEachPairCostsMore;
        }
        multiply(*output_projection_, normalized_.data(), hidden_part, pool);
    }
}

}
