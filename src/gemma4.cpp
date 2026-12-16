#include "gemma4.hpp"

#include <algorithm>
#include <cmath>

namespace g4 {

namespace {

constexpr uint32_t kCandidatesPerTile = 64;

uint32_t rows_per_tile(const Tensor& weights, uint32_t tile_bytes) {
    const uint64_t row_bytes = weights.bytes / weights.rows();
    return static_cast<uint32_t>(std::max<uint64_t>(1, tile_bytes / row_bytes));
}

}

bool Gemma4::load(const GgufFile& file, uint32_t context_tokens, std::string* problem) {
    const auto setting = [&](const char* name) { return file.number(std::string("gemma4.") + name); };
    const uint32_t layer_count = static_cast<uint32_t>(setting("block_count"));
    width_ = static_cast<uint32_t>(setting("embedding_length"));
    feed_forward_width_ = static_cast<uint32_t>(setting("feed_forward_length"));
    layer_input_width_ = static_cast<uint32_t>(setting("embedding_length_per_layer_input"));
    head_count_ = static_cast<uint32_t>(setting("attention.head_count"));
    memory_head_count_ = static_cast<uint32_t>(setting("attention.head_count_kv"));
    full_head_width_ = static_cast<uint32_t>(setting("attention.key_length"));
    sliding_head_width_ = static_cast<uint32_t>(setting("attention.key_length_swa"));
    window_ = static_cast<uint32_t>(setting("attention.sliding_window"));
    epsilon_ = static_cast<float>(setting("attention.layer_norm_rms_epsilon"));
    full_frequency_base_ = static_cast<float>(setting("rope.freq_base"));
    sliding_frequency_base_ = static_cast<float>(setting("rope.freq_base_swa"));
    context_tokens_ = context_tokens;

    const uint32_t first_layer_without_memory =
        layer_count - static_cast<uint32_t>(setting("attention.shared_kv_layers"));
    layers_with_memory_ = first_layer_without_memory;
    const auto& sliding_pattern = file.numbers("gemma4.attention.sliding_window_pattern");
    if (layer_count == 0 || sliding_pattern.size() != layer_count || first_layer_without_memory < 2) {
        *problem = "file does not describe a Gemma 4 model with per-layer inputs";
        return false;
    }

    bool complete = true;
    const auto required = [&](const std::string& name) {
        const Tensor* found = file.tensor(name);
        if (!found) {
            complete = false;
            *problem = "missing tensor " + name;
        }
        return found;
    };

    token_embedding_ = required("token_embd.weight");
    layer_token_embedding_ = required("per_layer_token_embd.weight");
    layer_input_projection_ = required("per_layer_model_proj.weight");
    layer_input_norm_ = required("per_layer_proj_norm.weight");
    output_norm_ = required("output_norm.weight");
    rotation_factors_ = required("rope_freqs.weight");
    if (!complete) return false;
    vocabulary_size_ = static_cast<uint32_t>(token_embedding_->rows());
    weight_bytes_read_per_token_ = token_embedding_->bytes + layer_input_projection_->bytes;

    layers_.resize(layer_count);
    for (uint32_t index = 0; index < layer_count; ++index) {
        Layer& layer = layers_[index];
        const std::string prefix = "blk." + std::to_string(index) + ".";
        const auto part = [&](const char* name) { return required(prefix + name + ".weight"); };
        layer.sliding = sliding_pattern[index] != 0;
        layer.head_width = layer.sliding ? sliding_head_width_ : full_head_width_;
        const bool keeps_memory = index < first_layer_without_memory;
        layer.memory_layer = keeps_memory ? index : first_layer_without_memory - (layer.sliding ? 2 : 1);

        layer.attention_norm = part("attn_norm");
        layer.query = part("attn_q");
        layer.attention_output = part("attn_output");
        layer.query_norm = part("attn_q_norm");
        layer.post_attention_norm = part("post_attention_norm");
        layer.feed_forward_norm = part("ffn_norm");
        layer.gate = part("ffn_gate");
        layer.up = part("ffn_up");
        layer.down = part("ffn_down");
        layer.post_feed_forward_norm = part("post_ffw_norm");
        layer.embedding_gate = part("inp_gate");
        layer.embedding_projection = part("proj");
        layer.post_embedding_norm = part("post_norm");
        const Tensor* output_scale = part("layer_output_scale");
        if (keeps_memory) {
            layer.key = part("attn_k");
            layer.value = part("attn_v");
            layer.key_norm = part("attn_k_norm");
        }
        if (!complete) return false;

        layer.output_scale = output_scale->floats()[0];
        for (const Tensor* streamed : {layer.query, layer.key, layer.value, layer.attention_output, layer.gate,
                                       layer.up, layer.down, layer.embedding_gate, layer.embedding_projection}) {
            if (streamed) weight_bytes_read_per_token_ += streamed->bytes;
        }
        if (keeps_memory) {
            const size_t halves = static_cast<size_t>(context_tokens) * memory_head_count_ * layer.head_width;
            layer.keys.assign(halves, 0);
            layer.values.assign(halves, 0);
        }
    }

    const uint32_t widest_head_block = head_count_ * full_head_width_;
    const uint32_t widest = std::max({feed_forward_width_, widest_head_block,
                                      static_cast<uint32_t>(layer_input_projection_->rows())});
    stream_.assign(width_, 0);
    normalized_.assign(width_, 0);
    after_attention_.assign(width_, 0);
    projected_.assign(width_, 0);
    queries_.assign(widest_head_block, 0);
    attended_.assign(widest_head_block, 0);
    fresh_keys_.assign(memory_head_count_ * full_head_width_, 0);
    fresh_values_.assign(memory_head_count_ * full_head_width_, 0);
    gated_.assign(feed_forward_width_, 0);
    raised_.assign(feed_forward_width_, 0);
    layer_inputs_.assign(static_cast<size_t>(layer_count) * layer_input_width_, 0);
    layer_projection_.assign(layer_input_projection_->rows(), 0);
    wide_scratch_.assign(widest, 0);
    scores_.assign(static_cast<size_t>(head_count_) * context_tokens, 0);
    logits_.assign(vocabulary_size_, 0);
    full_cosines_.assign(full_head_width_ / 2, 0);
    full_sines_.assign(full_head_width_ / 2, 0);
    sliding_cosines_.assign(sliding_head_width_ / 2, 0);
    sliding_sines_.assign(sliding_head_width_ / 2, 0);
    quantized_values_.assign(widest, 0);
    quantized_scales_.assign(widest / kBlockWidth, 0);
    quantized_offsets_.assign(widest / kBlockWidth, 0);
    return true;
}

void Gemma4::multiply(const Tensor& weights, const float* input, float* output, WorkerPool& pool) {
    const uint32_t columns = static_cast<uint32_t>(weights.columns());
    const uint32_t rows = static_cast<uint32_t>(weights.rows());
    const uint32_t tile_rows = rows_per_tile(weights, tile_bytes_);
    const uint32_t tile_count = (rows + tile_rows - 1) / tile_rows;

    if (weights.type == TensorType::BF16) {
        round_to_bf16(input, columns, wide_scratch_.data());
        pool.for_each_tile(tile_count, [&](uint32_t tile) {
            const uint32_t first = tile * tile_rows;
            multiply_bf16_rows(weights.data, columns, wide_scratch_.data(), output, first,
                               std::min(rows, first + tile_rows));
        });
        return;
    }

    if (input) {
        quantize_to_int8_blocks(input, columns, quantized_values_.data(), quantized_scales_.data(),
                                quantized_offsets_.data());
    }
    const QuantizedVector quantized{quantized_values_.data(), quantized_scales_.data(), quantized_offsets_.data()};
    const bool four_bit = weights.type == TensorType::Q4_0;
    pool.for_each_tile(tile_count, [&](uint32_t tile) {
        const uint32_t first = tile * tile_rows;
        const uint32_t last = std::min(rows, first + tile_rows);
        if (four_bit) {
            multiply_q4_rows(weights.data, columns, quantized, output, first, last);
        } else {
            multiply_q8_rows(weights.data, columns, quantized, output, first, last);
        }
    });
}

void Gemma4::fill_rotation_tables() {
    const float position = static_cast<float>(position_);
    const auto fill = [&](std::vector<float>& cosines, std::vector<float>& sines, float base, const float* factors) {
        const uint32_t pair_count = static_cast<uint32_t>(cosines.size());
        const float step = std::pow(base, -1.0f / static_cast<float>(pair_count));
        float angle = position;
        for (uint32_t pair = 0; pair < pair_count; ++pair) {
            const float scaled = factors ? angle / factors[pair] : angle;
            cosines[pair] = std::cos(scaled);
            sines[pair] = std::sin(scaled);
            angle *= step;
        }
    };
    fill(full_cosines_, full_sines_, full_frequency_base_, rotation_factors_->floats());
    fill(sliding_cosines_, sliding_sines_, sliding_frequency_base_, nullptr);
}

void Gemma4::prepare_layer_inputs(uint32_t token, WorkerPool& pool) {
    const uint32_t total = static_cast<uint32_t>(layer_token_embedding_->columns());
    const size_t row_bytes = layer_token_embedding_->bytes / layer_token_embedding_->rows();
    const float token_scale = std::sqrt(static_cast<float>(layer_input_width_)) / std::sqrt(2.0f);
    expand_q4_row(layer_token_embedding_->data + token * row_bytes, total, token_scale, layer_inputs_.data());

    std::vector<float>& projection = layer_projection_;
    multiply(*layer_input_projection_, stream_.data(), projection.data(), pool);

    const float projection_epsilon = epsilon_ * static_cast<float>(width_);
    const float* norm_weight = layer_input_norm_->floats();
    float normalized_slice[1024];
    for (uint32_t offset = 0; offset < total; offset += layer_input_width_) {
        rms_normalize(projection.data() + offset, norm_weight, layer_input_width_, projection_epsilon,
                      normalized_slice);
        for (uint32_t index = 0; index < layer_input_width_; ++index) {
            layer_inputs_[offset + index] += normalized_slice[index] * 0.70710678f;
        }
    }
}

void Gemma4::attend(Layer& layer, WorkerPool& pool) {
    const Layer& memory = layers_[layer.memory_layer];
    const uint32_t head_width = layer.head_width;
    const uint32_t queries_per_memory_head = head_count_ / memory_head_count_;
    const uint32_t first_visible = layer.sliding && position_ + 1 > window_ ? position_ + 1 - window_ : 0;
    const uint32_t visible = position_ - first_visible + 1;
    const size_t token_stride = static_cast<size_t>(memory_head_count_) * head_width;

    pool.for_each_tile(head_count_, [&](uint32_t head) {
        const float* query = queries_.data() + static_cast<size_t>(head) * head_width;
        const size_t head_offset = static_cast<size_t>(head / queries_per_memory_head) * head_width;
        float* scores = scores_.data() + static_cast<size_t>(head) * context_tokens_;

        float highest = -INFINITY;
        for (uint32_t step = 0; step < visible; ++step) {
            const uint16_t* key = memory.keys.data() + (first_visible + step) * token_stride + head_offset;
            scores[step] = dot_with_half(query, key, head_width);
            highest = std::max(highest, scores[step]);
        }
        float total = 0;
        for (uint32_t step = 0; step < visible; ++step) {
            scores[step] = std::exp(scores[step] - highest);
            total += scores[step];
        }

        float* output = attended_.data() + static_cast<size_t>(head) * head_width;
        std::fill(output, output + head_width, 0.0f);
        for (uint32_t step = 0; step < visible; ++step) {
            const uint16_t* value = memory.values.data() + (first_visible + step) * token_stride + head_offset;
            add_scaled_half(output, value, scores[step] / total, head_width);
        }
    });
}

void Gemma4::charge_time_since_last_charge_to(Phase phase) {
    const auto now = std::chrono::steady_clock::now();
    phase_seconds_[static_cast<size_t>(phase)] += std::chrono::duration<double>(now - last_charge_).count();
    last_charge_ = now;
}

const float* Gemma4::logits_after(uint32_t token, WorkerPool& pool) {
    run_layers(token, static_cast<uint32_t>(layers_.size()), pool);
    rms_normalize(stream_.data(), output_norm_->floats(), width_, epsilon_, normalized_.data());
    if (output_candidates_ > 0) {
        score_shortlisted_rows(pool);
    } else {
        multiply(*token_embedding_, normalized_.data(), logits_.data(), pool);
    }
    charge_time_since_last_charge_to(Phase::Output);
    ++position_;
    return logits_.data();
}

void Gemma4::shortlist_output_rows(uint32_t candidates, WorkerPool& pool) {
    if (!output_shortlist_built_) output_shortlist_.build(*token_embedding_, pool);
    output_shortlist_built_ = true;
    output_candidates_ = std::min(candidates, vocabulary_size_);
    const uint64_t row_bytes = token_embedding_->bytes / token_embedding_->rows();
    weight_bytes_read_per_token_ += output_shortlist_.bytes_read_per_token() + output_candidates_ * row_bytes;
    weight_bytes_read_per_token_ -= token_embedding_->bytes;
}

uint32_t Gemma4::rank_in_output_shortlist(uint32_t token, WorkerPool& pool) {
    if (!output_shortlist_built_) output_shortlist_.build(*token_embedding_, pool);
    output_shortlist_built_ = true;
    output_shortlist_.likeliest_rows(normalized_.data(), 1, pool);
    return output_shortlist_.rank_of(token);
}

void Gemma4::score_shortlisted_rows(WorkerPool& pool) {
    const std::vector<uint32_t>& candidates =
        output_shortlist_.likeliest_rows(normalized_.data(), output_candidates_, pool);
    std::fill(logits_.begin(), logits_.end(), -INFINITY);
    quantize_to_int8_blocks(normalized_.data(), width_, quantized_values_.data(), quantized_scales_.data(),
                            quantized_offsets_.data());
    const QuantizedVector quantized{quantized_values_.data(), quantized_scales_.data(), quantized_offsets_.data()};
    const uint32_t candidate_count = static_cast<uint32_t>(candidates.size());
    const uint32_t tile_count = (candidate_count + kCandidatesPerTile - 1) / kCandidatesPerTile;
    pool.for_each_tile(tile_count, [&](uint32_t tile) {
        const uint32_t last = std::min(candidate_count, (tile + 1) * kCandidatesPerTile);
        for (uint32_t index = tile * kCandidatesPerTile; index < last; ++index) {
            const uint32_t row = candidates[index];
            multiply_q8_rows(token_embedding_->data, width_, quantized, logits_.data(), row, row + 1);
        }
    });
}

void Gemma4::remember(uint32_t token, WorkerPool& pool) {
    run_layers(token, layers_with_memory_, pool);
    ++position_;
}

void Gemma4::run_layers(uint32_t token, uint32_t layer_count, WorkerPool& pool) {
    last_charge_ = std::chrono::steady_clock::now();
    const size_t embedding_row_bytes = token_embedding_->bytes / token_embedding_->rows();
    expand_q8_row(token_embedding_->data + token * embedding_row_bytes, width_, std::sqrt(static_cast<float>(width_)),
                  stream_.data());
    prepare_layer_inputs(token, pool);
    fill_rotation_tables();
    charge_time_since_last_charge_to(Phase::LayerInputs);

    for (uint32_t index = 0; index < layer_count; ++index) {
        Layer& layer = layers_[index];
        const uint32_t head_width = layer.head_width;
        const float* cosines = layer.sliding ? sliding_cosines_.data() : full_cosines_.data();
        const float* sines = layer.sliding ? sliding_sines_.data() : full_sines_.data();

        rms_normalize(stream_.data(), layer.attention_norm->floats(), width_, epsilon_, normalized_.data());
        multiply(*layer.query, normalized_.data(), queries_.data(), pool);
        for (uint32_t head = 0; head < head_count_; ++head) {
            float* query = queries_.data() + static_cast<size_t>(head) * head_width;
            rms_normalize(query, layer.query_norm->floats(), head_width, epsilon_, query);
            rotate_pairs(query, head_width, cosines, sines);
        }

        if (layer.key) {
            multiply(*layer.key, nullptr, fresh_keys_.data(), pool);
            multiply(*layer.value, nullptr, fresh_values_.data(), pool);
            const size_t token_stride = static_cast<size_t>(memory_head_count_) * head_width;
            for (uint32_t head = 0; head < memory_head_count_; ++head) {
                float* key = fresh_keys_.data() + static_cast<size_t>(head) * head_width;
                float* value = fresh_values_.data() + static_cast<size_t>(head) * head_width;
                rms_normalize(key, layer.key_norm->floats(), head_width, epsilon_, key);
                rotate_pairs(key, head_width, cosines, sines);
                rms_normalize(value, nullptr, head_width, epsilon_, value);
                const size_t slot = position_ * token_stride + static_cast<size_t>(head) * head_width;
                to_half(key, head_width, layer.keys.data() + slot);
                to_half(value, head_width, layer.values.data() + slot);
            }
        }

        charge_time_since_last_charge_to(Phase::AttentionWeights);
        attend(layer, pool);
        charge_time_since_last_charge_to(Phase::Attention);
        multiply(*layer.attention_output, attended_.data(), projected_.data(), pool);
        rms_normalize(projected_.data(), layer.post_attention_norm->floats(), width_, epsilon_,
                      after_attention_.data());
        add_in_place(after_attention_.data(), stream_.data(), width_);
        charge_time_since_last_charge_to(Phase::AttentionWeights);

        rms_normalize(after_attention_.data(), layer.feed_forward_norm->floats(), width_, epsilon_,
                      normalized_.data());
        multiply(*layer.gate, normalized_.data(), gated_.data(), pool);
        multiply(*layer.up, nullptr, raised_.data(), pool);
        gelu_in_place(gated_.data(), feed_forward_width_);
        multiply_in_place(gated_.data(), raised_.data(), feed_forward_width_);
        multiply(*layer.down, gated_.data(), projected_.data(), pool);
        rms_normalize(projected_.data(), layer.post_feed_forward_norm->floats(), width_, epsilon_, stream_.data());
        add_in_place(stream_.data(), after_attention_.data(), width_);
        charge_time_since_last_charge_to(Phase::FeedForward);

        float* layer_gate = gated_.data();
        multiply(*layer.embedding_gate, stream_.data(), layer_gate, pool);
        gelu_in_place(layer_gate, layer_input_width_);
        multiply_in_place(layer_gate, layer_inputs_.data() + static_cast<size_t>(index) * layer_input_width_,
                          layer_input_width_);
        multiply(*layer.embedding_projection, layer_gate, projected_.data(), pool);
        rms_normalize(projected_.data(), layer.post_embedding_norm->floats(), width_, epsilon_, projected_.data());
        add_in_place(stream_.data(), projected_.data(), width_);
        scale_in_place(stream_.data(), layer.output_scale, width_);
        charge_time_since_last_charge_to(Phase::LayerEmbedding);
    }
}

uint32_t Gemma4::most_likely_token() const {
    return static_cast<uint32_t>(std::max_element(logits_.begin(), logits_.end()) - logits_.begin());
}

float Gemma4::lead_of_most_likely_token() const {
    float best = -INFINITY;
    float runner_up = -INFINITY;
    for (float logit : logits_) {
        if (logit > best) {
            runner_up = best;
            best = logit;
        } else if (logit > runner_up) {
            runner_up = logit;
        }
    }
    return best - runner_up;
}

}
