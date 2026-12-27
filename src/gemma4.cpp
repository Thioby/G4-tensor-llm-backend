#include "gemma4.hpp"

#include "embedding_rows.hpp"

#include <algorithm>
#include <cmath>

namespace g4 {

namespace {

constexpr uint32_t kTokensAttendingTogether = 4;
constexpr uint32_t kTokensChosenTogether = 2;
constexpr uint32_t kOutputRowsPerTile = 2048;
constexpr uint32_t kOutputRowsReadTogether = 32;
constexpr uint32_t kFeedForwardBlocksPerTile = 64;
constexpr uint32_t kHeadScoresAlignment = 16;

uint32_t rows_per_tile(const Tensor& weights, uint32_t tile_bytes) {
    const uint64_t row_bytes = weights.bytes / weights.rows();
    return static_cast<uint32_t>(std::max<uint64_t>(2, tile_bytes / row_bytes / 2 * 2));
}

uint32_t tiles_covering(uint32_t count, uint32_t per_tile) { return (count + per_tile - 1) / per_tile; }

void keep_better(NextToken& best, uint32_t token, float logit) {
    if (logit > best.logit) {
        best.runner_up_logit = best.logit;
        best.logit = logit;
        best.token = token;
    } else {
        best.runner_up_logit = std::max(best.runner_up_logit, logit);
    }
}

}

bool Gemma4::load(const GgufFile& file, uint32_t context_tokens, std::string* problem) {
    const auto setting = [&](const char* name) { return file.number(std::string("gemma4.") + name); };
    const uint32_t layer_count = static_cast<uint32_t>(setting("block_count"));
    width_ = static_cast<uint32_t>(setting("embedding_length"));
    layer_input_width_ = static_cast<uint32_t>(setting("embedding_length_per_layer_input"));
    head_count_ = static_cast<uint32_t>(setting("attention.head_count"));
    memory_head_count_ = static_cast<uint32_t>(setting("attention.head_count_kv"));
    full_head_width_ = static_cast<uint32_t>(setting("attention.key_length"));
    sliding_head_width_ = static_cast<uint32_t>(setting("attention.key_length_swa"));
    window_ = static_cast<uint32_t>(setting("attention.sliding_window"));
    epsilon_ = static_cast<float>(setting("attention.layer_norm_rms_epsilon"));
    full_frequency_base_ = static_cast<float>(setting("rope.freq_base"));
    sliding_frequency_base_ = static_cast<float>(setting("rope.freq_base_swa"));
    logit_cap_ = static_cast<float>(setting("final_logit_softcapping"));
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
    const Tensor* projection = required("per_layer_model_proj.weight");
    layer_input_norm_ = required("per_layer_proj_norm.weight");
    output_norm_ = required("output_norm.weight");
    rotation_factors_ = required("rope_freqs.weight");
    if (!complete) return false;
    if (!can_read_embedding_rows(*token_embedding_) || token_embedding_->type == TensorType::Q4_0 ||
        !can_read_embedding_rows(*layer_token_embedding_)) {
        *problem = "token embeddings must be Q6_K or Q8_0";
        return false;
    }
    layer_input_projection_ = *projection;
    if (projection->type == TensorType::F16) {
        converted_projection_.resize(projection->columns() * projection->rows());
        half_to_bf16(reinterpret_cast<const uint16_t*>(projection->data), converted_projection_.size(),
                     converted_projection_.data());
        layer_input_projection_.type = TensorType::BF16;
        layer_input_projection_.data = reinterpret_cast<const uint8_t*>(converted_projection_.data());
    } else if (projection->type != TensorType::BF16) {
        *problem = "per-layer projection must be F16 or BF16";
        return false;
    }
    vocabulary_size_ = static_cast<uint32_t>(token_embedding_->rows());
    weight_bytes_read_per_pass_ = token_embedding_->bytes + layer_input_projection_.bytes;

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

        feed_forward_width_ = std::max(feed_forward_width_, layer.feed_forward_width());
        layer.output_scale = output_scale->floats()[0];
        for (const Tensor* streamed : {layer.query, layer.key, layer.value, layer.attention_output, layer.gate,
                                       layer.up, layer.down, layer.embedding_gate, layer.embedding_projection}) {
            if (!streamed) continue;
            weight_bytes_read_per_pass_ += streamed->bytes;
            if (streamed->type != TensorType::Q4_0 || streamed->rows() % 2 || streamed->columns() % (4 * kBlockWidth)) {
                *problem = "layer weights must be Q4_0 with even rows and columns divisible by 128";
                return false;
            }
        }
        if (keeps_memory) layer.memory.make_room_for(context_tokens, memory_head_count_, layer.head_width);
    }

    const uint32_t widest_head_block = head_count_ * full_head_width_;
    const uint32_t layer_inputs_width = layer_count * layer_input_width_;
    stream_.make_room_for(width_, kMostPromptTokensAtOnce);
    normalized_.make_room_for(width_);
    after_attention_.make_room_for(width_);
    projected_.make_room_for(width_);
    stream_pairs_.make_room_for(width_, kMostPromptTokensAtOnce);
    queries_.make_room_for(widest_head_block);
    attended_.make_room_for(widest_head_block);
    fresh_keys_.make_room_for(memory_head_count_ * full_head_width_);
    fresh_values_.make_room_for(memory_head_count_ * full_head_width_);
    gated_.make_room_for(feed_forward_width_);
    raised_.make_room_for(feed_forward_width_);
    layer_gate_.make_room_for(layer_input_width_);
    layer_inputs_.make_room_for(layer_inputs_width, kMostPromptTokensAtOnce);
    layer_projection_.make_room_for(layer_inputs_width, kMostPromptTokensAtOnce);
    scores_.make_room_for(head_count_ * tiles_covering(context_tokens, kHeadScoresAlignment) * kHeadScoresAlignment);
    for (TokenPair& pair : pairs_) pair.make_room_for(std::max(feed_forward_width_, widest_head_block));
    return true;
}

bool Gemma4::move_layers_to_gpu(WorkerPool& pool, std::string* problem) {
    const Gemma4Shape shape{width_, feed_forward_width_, layer_input_width_, static_cast<uint32_t>(layers_.size()),
                            head_count_, memory_head_count_, full_head_width_, context_tokens_, window_, epsilon_};
    gpu_layers_ = std::make_unique<GpuLayers>();
    if (!gpu_layers_->load(shape, layers_, pool, problem)) return false;
    if (output_candidates_ > 0) {
        if (!gpu_layers_->load_output_shortlist(output_shortlist_, *output_norm_)) {
            *problem = "cannot place the output shortlist in GPU memory";
            return false;
        }
        output_shortlist_.forget_signs();
    }
    for (uint32_t index = 0; index + 2 < layers_with_memory_; ++index) layers_[index].memory = {};
    return true;
}

template <typename Body>
void Gemma4::for_each_pair(WorkerPool& pool, Body&& body) {
    pool.for_each_tile((token_count_ + 1) / 2, [&](uint32_t pair) {
        body(pair, pair * 2, std::min(token_count_, pair * 2 + 2));
    });
}

void Gemma4::quantize(const PerToken<float>& input, uint32_t pair, uint32_t columns) {
    const uint32_t first = pair * 2;
    const uint32_t second = std::min(token_count_ - 1, first + 1);
    quantize_pair_to_int8_blocks(input.of(first), input.of(second), 0, columns / kBlockWidth, pairs_[pair]);
}

void Gemma4::multiply(std::initializer_list<Product> products, WorkerPool& pool) {
    uint32_t tile_count = 0;
    for (const Product& product : products) {
        tile_count += tiles_covering(product.weights->rows(), rows_per_tile(*product.weights, tile_bytes_));
    }
    pool.for_each_tile(tile_count, [&](uint32_t tile) {
        for (const Product& product : products) {
            const uint32_t rows = static_cast<uint32_t>(product.weights->rows());
            const uint32_t tile_rows = rows_per_tile(*product.weights, tile_bytes_);
            const uint32_t tiles = tiles_covering(rows, tile_rows);
            if (tile >= tiles) {
                tile -= tiles;
                continue;
            }
            const uint32_t first = tile * tile_rows;
            multiply_q4_rows(product.weights->data, static_cast<uint32_t>(product.weights->columns()), pairs_.data(),
                             token_count_, product.output->of(0), product.output->width(), first,
                             std::min(rows, first + tile_rows));
            return;
        }
    });
}

void Gemma4::fill_rotation(bool sliding, uint32_t position, RotationTable& table) const {
    if (sliding) {
        table.fill(position, sliding_head_width_, sliding_frequency_base_, nullptr);
    } else {
        table.fill(position, full_head_width_, full_frequency_base_, rotation_factors_->floats());
    }
}

void Gemma4::embed(uint32_t token, float* output) const {
    expand_embedding_row(*token_embedding_, token, std::sqrt(static_cast<float>(width_)), output);
}

void Gemma4::prepare_layer_inputs(const uint32_t* tokens, WorkerPool& pool) {
    const uint32_t total = layer_inputs_.width();
    const float token_scale = std::sqrt(static_cast<float>(layer_input_width_)) / std::sqrt(2.0f);
    pool.for_each_tile(token_count_, [&](uint32_t token) {
        embed(tokens[token], stream_.of(token));
        expand_embedding_row(*layer_token_embedding_, tokens[token], token_scale, layer_inputs_.of(token));
        fill_rotation(true, position_ + token, sliding_rotations_[token]);
        fill_rotation(false, position_ + token, full_rotations_[token]);
    });

    for_each_pair(pool, [&](uint32_t, uint32_t first, uint32_t last) {
        interleave_pair_as_bf16(stream_.of(first), stream_.of(last - 1), width_, stream_pairs_.of(first));
    });

    const uint32_t tile_rows = rows_per_tile(layer_input_projection_, tile_bytes_);
    pool.for_each_tile(tiles_covering(total, tile_rows), [&](uint32_t tile) {
        const uint32_t last_row = std::min(total, (tile + 1) * tile_rows);
        for (uint32_t token = 0; token < token_count_; token += 2) {
            multiply_bf16_rows_by_pair(layer_input_projection_.data, width_, stream_pairs_.of(token),
                                       std::min(2u, token_count_ - token), layer_projection_.of(token), total,
                                       tile * tile_rows, last_row);
        }
    });

    const float projection_epsilon = epsilon_ * static_cast<float>(width_);
    pool.for_each_tile(token_count_, [&](uint32_t token) {
        float* projection = layer_projection_.of(token);
        float* inputs = layer_inputs_.of(token);
        for (uint32_t offset = 0; offset < total; offset += layer_input_width_) {
            float* slice = projection + offset;
            rms_normalize(slice, layer_input_norm_->floats(), layer_input_width_, projection_epsilon, slice);
            scale_in_place(slice, 0.70710678f, layer_input_width_);
            add_in_place(inputs + offset, slice, layer_input_width_);
        }
    });
}

void Gemma4::rotate_and_store(Layer& layer, uint32_t token) {
    const uint32_t head_width = layer.head_width;
    const RotationTable& rotation = (layer.sliding ? sliding_rotations_ : full_rotations_)[token];
    for (uint32_t head = 0; head < head_count_; ++head) {
        float* query = queries_.of(token) + static_cast<size_t>(head) * head_width;
        rms_normalize(query, layer.query_norm->floats(), head_width, epsilon_, query);
        rotate_pairs(query, head_width, rotation.cosines.data(), rotation.sines.data());
    }
    if (!layer.key) return;
    for (uint32_t head = 0; head < memory_head_count_; ++head) {
        float* key = fresh_keys_.of(token) + static_cast<size_t>(head) * head_width;
        float* value = fresh_values_.of(token) + static_cast<size_t>(head) * head_width;
        rms_normalize(key, layer.key_norm->floats(), head_width, epsilon_, key);
        rotate_pairs(key, head_width, rotation.cosines.data(), rotation.sines.data());
        rms_normalize(value, nullptr, head_width, epsilon_, value);
        const size_t slot = layer.memory.slot(position_ + token, head);
        to_half(key, head_width, layer.memory.keys.data() + slot);
        to_half(value, head_width, layer.memory.values.data() + slot);
    }
}

void Gemma4::attend(const Layer& layer, WorkerPool& pool) {
    const AttentionMemory& memory = layers_[layer.memory_layer].memory;
    const uint32_t queries_per_memory_head = head_count_ / memory_head_count_;
    const uint32_t scores_per_head = scores_.width() / head_count_;
    const uint32_t groups = tiles_covering(token_count_, kTokensAttendingTogether);
    pool.for_each_tile(groups * head_count_, [&](uint32_t tile) {
        const uint32_t head = tile / groups;
        const uint32_t first_token = tile % groups * kTokensAttendingTogether;
        const uint32_t query_count = std::min(kTokensAttendingTogether, token_count_ - first_token);
        const size_t offset = static_cast<size_t>(head) * layer.head_width;
        HeadQuery queries[kTokensAttendingTogether];
        for (uint32_t index = 0; index < query_count; ++index) {
            const uint32_t token = first_token + index;
            const uint32_t seen = position_ + token + 1;
            const uint32_t first_visible = layer.sliding && seen > window_ ? seen - window_ : 0;
            queries[index] = {queries_.of(token) + offset, first_visible, seen - first_visible,
                              scores_.of(token) + head * scores_per_head, attended_.of(token) + offset};
        }
        attend_with_one_head(memory, head / queries_per_memory_head, queries, query_count);
    });
}

void Gemma4::charge_time_since_last_charge_to(Phase phase) {
    const auto now = std::chrono::steady_clock::now();
    phase_seconds_[static_cast<size_t>(phase)] += std::chrono::duration<double>(now - last_charge_).count();
    last_charge_ = now;
}

uint32_t Gemma4::next_prompt_batch(uint32_t remaining) const {
    const uint32_t wanted = std::min(remaining, prompt_batch_);
    return gpu_layers_ ? gpu_layers_->prompt_tokens_to_read(wanted) : std::min(wanted, kMostTokensAtOnce);
}

void Gemma4::remember(const uint32_t* tokens, uint32_t token_count, WorkerPool& pool) {
    if (gpu_layers_) {
        remember_on_gpu(tokens, token_count, pool);
        return;
    }
    for (uint32_t start = 0; start < token_count; start += token_count_) {
        run_layers(tokens + start, next_prompt_batch(token_count - start), layers_with_memory_, pool);
        position_ += token_count_;
    }
}

void Gemma4::remember_on_gpu(const uint32_t* tokens, uint32_t token_count, WorkerPool& pool) {
    if (token_count == 0) return;
    last_charge_ = std::chrono::steady_clock::now();
    token_count_ = next_prompt_batch(token_count);
    prepare_layer_inputs(tokens, pool);
    for (uint32_t start = 0; start < token_count;) {
        const uint32_t running = token_count_;
        const uint32_t running_position = position_;
        start_layers_on_gpu(layers_with_memory_, pool);
        start += running;
        position_ += running;
        if (start < token_count) {
            token_count_ = next_prompt_batch(token_count - start);
            prepare_layer_inputs(tokens + start, pool);
        }
        finish_layers_on_gpu(running_position, running, pool);
    }
}

void Gemma4::read(const uint32_t* tokens, uint32_t token_count, WorkerPool& pool) {
    run_layers(tokens, token_count, static_cast<uint32_t>(layers_.size()), pool);
    pool.for_each_tile(token_count, [&](uint32_t token) {
        rms_normalize(stream_.of(token), output_norm_->floats(), width_, epsilon_, normalized_.of(token));
    });
    for_each_pair(pool, [&](uint32_t pair, uint32_t, uint32_t) { quantize(normalized_, pair, width_); });
    charge_time_since_last_charge_to(Phase::Output);
    chosen_count_ = 0;
    position_ += token_count;
}

template <typename Body>
void Gemma4::for_each_remembered_part(uint32_t positions, Body&& body) const {
    for (uint32_t index = 0; index < layers_with_memory_; ++index) {
        const size_t halves_per_position = static_cast<size_t>(memory_head_count_) * layers_[index].head_width;
        AttentionMemory& memory = const_cast<AttentionMemory&>(layers_[index].memory);
        const bool drafter_reads_it = index + 2 >= layers_with_memory_;
        uint16_t* keys = gpu_layers_ ? gpu_layers_->keys_of(index) : memory.keys.data();
        uint16_t* values = gpu_layers_ ? gpu_layers_->values_of(index) : memory.values.data();
        body(keys, gpu_layers_ && drafter_reads_it ? memory.keys.data() : nullptr, halves_per_position * positions,
             halves_per_position);
        body(values, gpu_layers_ && drafter_reads_it ? memory.values.data() : nullptr, halves_per_position * positions,
             halves_per_position);
    }
}

void Gemma4::save_memory(MemorySnapshot& snapshot) const {
    snapshot.positions = position_;
    snapshot.halves.clear();
    for_each_remembered_part(position_, [&](const uint16_t* source, const uint16_t*, size_t count, size_t) {
        snapshot.halves.insert(snapshot.halves.end(), source, source + count);
    });
}

void Gemma4::restore_memory(const MemorySnapshot& snapshot, uint32_t positions) {
    const uint16_t* source = snapshot.halves.data();
    for_each_remembered_part(positions, [&](uint16_t* target, uint16_t* copy, size_t count, size_t per_position) {
        std::copy_n(source, count, target);
        if (copy) std::copy_n(source, count, copy);
        source += per_position * snapshot.positions;
    });
    position_ = positions;
}

bool Gemma4::write_memory(std::FILE* file, uint32_t first, uint32_t last) const {
    bool complete = true;
    for_each_remembered_part(last - first, [&](const uint16_t* source, const uint16_t*, size_t count, size_t per_position) {
        complete = complete && std::fwrite(source + first * per_position, sizeof(uint16_t), count, file) == count;
    });
    return complete;
}

bool Gemma4::read_memory(std::FILE* file, uint32_t first, uint32_t last) {
    bool complete = true;
    for_each_remembered_part(last - first, [&](uint16_t* target, uint16_t* copy, size_t count, size_t per_position) {
        uint16_t* place = target + first * per_position;
        complete = complete && std::fread(place, sizeof(uint16_t), count, file) == count;
        if (complete && copy) std::copy_n(place, count, copy + first * per_position);
    });
    if (complete) position_ = last;
    return complete;
}

float Gemma4::logit_after(uint32_t index, uint32_t token) const {
    return dot_with_embedding_row(*token_embedding_, token, pairs_[index / 2], index % 2);
}

const NextToken& Gemma4::next_after(uint32_t index, WorkerPool& pool) {
    last_charge_ = std::chrono::steady_clock::now();
    while (chosen_count_ <= index) {
        const uint32_t last = std::min(token_count_, chosen_count_ + kTokensChosenTogether);
        choose_next_tokens(chosen_count_, last, pool);
        chosen_count_ = last;
    }
    charge_time_since_last_charge_to(Phase::Output);
    return next_[index];
}

void Gemma4::shortlist_output_rows(uint32_t candidates, WorkerPool& pool) {
    output_shortlist_.build(*token_embedding_, pool);
    output_candidates_ = std::min(candidates, vocabulary_size_);
    const uint64_t row_bytes = token_embedding_->bytes / token_embedding_->rows();
    weight_bytes_read_per_pass_ += output_shortlist_.bytes_read_per_token() + output_candidates_ * row_bytes;
    weight_bytes_read_per_pass_ -= token_embedding_->bytes;
}

void Gemma4::gather_candidates(uint32_t token, std::vector<std::vector<Candidate>>& in_tiles) {
    std::vector<Candidate>& all = candidates_[token];
    all.clear();
    for (size_t place = token; place < in_tiles.size(); place += token_count_) {
        all.insert(all.end(), in_tiles[place].begin(), in_tiles[place].end());
    }
    const size_t kept = std::min<size_t>(kept_candidates_, all.size());
    std::partial_sort(all.begin(), all.begin() + kept, all.end(),
                      [](const Candidate& left, const Candidate& right) { return left.logit > right.logit; });
    all.resize(kept);
    if (logit_cap_ <= 0) return;
    for (Candidate& candidate : all) candidate.logit = logit_cap_ * std::tanh(candidate.logit / logit_cap_);
}

void Gemma4::choose_next_tokens(uint32_t first_token, uint32_t last_token, WorkerPool& pool) {
    if (output_candidates_ > 0) {
        if (gpu_layers_) {
            for (uint32_t token = first_token; token < last_token; ++token) {
                output_shortlist_.use_estimates(token, gpu_layers_->output_estimates_of(token));
            }
        } else {
            output_shortlist_.estimate(normalized_, first_token, last_token, pool);
        }
        output_shortlist_.keep_likeliest(first_token, last_token, output_candidates_, pool);
    }

    const uint32_t tile_count = tiles_covering(vocabulary_size_, kOutputRowsPerTile);
    const NextToken nothing{0, -INFINITY, -INFINITY};
    std::vector<NextToken> best_in_tile(static_cast<size_t>(tile_count) * token_count_, nothing);
    std::vector<std::vector<Candidate>> candidates_in_tile(kept_candidates_ > 0 ? best_in_tile.size() : 0);
    pool.for_each_tile(tile_count, [&](uint32_t tile) {
        const uint32_t last = std::min(vocabulary_size_, (tile + 1) * kOutputRowsPerTile);
        for (uint32_t first = tile * kOutputRowsPerTile; first < last; first += kOutputRowsReadTogether) {
            for (uint32_t token = first_token; token < last_token; ++token) {
                NextToken& best = best_in_tile[static_cast<size_t>(tile) * token_count_ + token];
                for (uint32_t row = first; row < std::min(last, first + kOutputRowsReadTogether); ++row) {
                    if (output_candidates_ > 0 && !output_shortlist_.is_likely(token, row)) continue;
                    const float logit = dot_with_embedding_row(*token_embedding_, row, pairs_[token / 2], token % 2);
                    keep_better(best, row, logit);
                    if (kept_candidates_ == 0) continue;
                    candidates_in_tile[static_cast<size_t>(tile) * token_count_ + token].push_back({row, logit});
                }
            }
        }
    });
    for (uint32_t token = first_token; token < last_token; ++token) {
        next_[token] = nothing;
        if (kept_candidates_ > 0) gather_candidates(token, candidates_in_tile);
        for (uint32_t tile = 0; tile < tile_count; ++tile) {
            const NextToken& candidate = best_in_tile[static_cast<size_t>(tile) * token_count_ + token];
            keep_better(next_[token], candidate.token, candidate.logit);
            next_[token].runner_up_logit = std::max(next_[token].runner_up_logit, candidate.runner_up_logit);
        }
    }
}

void Gemma4::run_attention(Layer& layer, WorkerPool& pool) {
    for_each_pair(pool, [&](uint32_t pair, uint32_t first, uint32_t last) {
        for (uint32_t token = first; token < last; ++token) {
            rms_normalize(stream_.of(token), layer.attention_norm->floats(), width_, epsilon_, normalized_.of(token));
        }
        quantize(normalized_, pair, width_);
    });
    if (layer.key) {
        multiply({{layer.query, &queries_}, {layer.key, &fresh_keys_}, {layer.value, &fresh_values_}}, pool);
    } else {
        multiply({{layer.query, &queries_}}, pool);
    }
    pool.for_each_tile(token_count_, [&](uint32_t token) { rotate_and_store(layer, token); });
    charge_time_since_last_charge_to(Phase::AttentionWeights);

    attend(layer, pool);
    charge_time_since_last_charge_to(Phase::Attention);

    for_each_pair(pool, [&](uint32_t pair, uint32_t, uint32_t) {
        quantize(attended_, pair, head_count_ * layer.head_width);
    });
    multiply({{layer.attention_output, &projected_}}, pool);
}

void Gemma4::run_feed_forward(const Layer& layer, WorkerPool& pool) {
    for_each_pair(pool, [&](uint32_t pair, uint32_t first, uint32_t last) {
        for (uint32_t token = first; token < last; ++token) {
            float* sum = after_attention_.of(token);
            rms_normalize(projected_.of(token), layer.post_attention_norm->floats(), width_, epsilon_, sum);
            add_in_place(sum, stream_.of(token), width_);
            rms_normalize(sum, layer.feed_forward_norm->floats(), width_, epsilon_, normalized_.of(token));
        }
        quantize(normalized_, pair, width_);
    });
    charge_time_since_last_charge_to(Phase::AttentionWeights);
    multiply({{layer.gate, &gated_}, {layer.up, &raised_}}, pool);

    const uint32_t block_count = layer.feed_forward_width() / kBlockWidth;
    const uint32_t tiles_per_pair = tiles_covering(block_count, kFeedForwardBlocksPerTile);
    pool.for_each_tile((token_count_ + 1) / 2 * tiles_per_pair, [&](uint32_t tile) {
        const uint32_t pair = tile / tiles_per_pair;
        const uint32_t first_block = tile % tiles_per_pair * kFeedForwardBlocksPerTile;
        const uint32_t last_block = std::min(block_count, first_block + kFeedForwardBlocksPerTile);
        const uint32_t offset = first_block * kBlockWidth;
        const uint32_t second = std::min(token_count_ - 1, pair * 2 + 1);
        for (uint32_t token = pair * 2; token <= second; ++token) {
            float* gated = gated_.of(token) + offset;
            gelu_then_multiply(gated, raised_.of(token) + offset, (last_block - first_block) * kBlockWidth, gated);
        }
        quantize_pair_to_int8_blocks(gated_.of(pair * 2), gated_.of(second), first_block, last_block, pairs_[pair]);
    });
    multiply({{layer.down, &projected_}}, pool);
}

void Gemma4::run_layer_embedding(const Layer& layer, uint32_t index, WorkerPool& pool) {
    for_each_pair(pool, [&](uint32_t pair, uint32_t first, uint32_t last) {
        for (uint32_t token = first; token < last; ++token) {
            float* stream = stream_.of(token);
            rms_normalize(projected_.of(token), layer.post_feed_forward_norm->floats(), width_, epsilon_, stream);
            add_in_place(stream, after_attention_.of(token), width_);
        }
        quantize(stream_, pair, width_);
    });
    charge_time_since_last_charge_to(Phase::FeedForward);
    multiply({{layer.embedding_gate, &layer_gate_}}, pool);

    for_each_pair(pool, [&](uint32_t pair, uint32_t first, uint32_t last) {
        for (uint32_t token = first; token < last; ++token) {
            gelu_then_multiply(layer_gate_.of(token), layer_inputs_.of(token) + index * layer_input_width_,
                               layer_input_width_, layer_gate_.of(token));
        }
        quantize(layer_gate_, pair, layer_input_width_);
    });
    multiply({{layer.embedding_projection, &projected_}}, pool);

    pool.for_each_tile(token_count_, [&](uint32_t token) {
        float* projected = projected_.of(token);
        rms_normalize(projected, layer.post_embedding_norm->floats(), width_, epsilon_, projected);
        add_in_place(stream_.of(token), projected, width_);
        scale_in_place(stream_.of(token), layer.output_scale, width_);
    });
    charge_time_since_last_charge_to(Phase::LayerEmbedding);
}

void Gemma4::start_layers_on_gpu(uint32_t layer_count, WorkerPool& pool) {
    pool.for_each_tile(token_count_, [&](uint32_t token) {
        std::copy_n(stream_.of(token), width_, gpu_layers_->stream_of(token));
        std::copy_n(layer_inputs_.of(token), layer_inputs_.width(), gpu_layers_->layer_inputs_of(token));
        gpu_layers_->set_rotation(true, token, sliding_rotations_[token]);
        gpu_layers_->set_rotation(false, token, full_rotations_[token]);
    });
    charge_time_since_last_charge_to(Phase::LayerInputs);
    if (!gpu_layers_->start(position_, token_count_, layer_count)) has_failed_ = true;
}

void Gemma4::finish_layers_on_gpu(uint32_t position, uint32_t token_count, WorkerPool& pool) {
    if (!gpu_layers_->wait_until_finished(pool)) has_failed_ = true;
    for (Phase phase : {Phase::AttentionWeights, Phase::Attention, Phase::FeedForward, Phase::LayerEmbedding, Phase::Output}) {
        phase_seconds_[static_cast<size_t>(phase)] += gpu_layers_->seconds_in(phase);
    }
    last_charge_ = std::chrono::steady_clock::now();
    for (uint32_t index = layers_with_memory_ - 2; index < layers_with_memory_; ++index) {
        gpu_layers_->copy_memory(index, position, token_count, layers_[index].memory);
    }
}

void Gemma4::run_layers(const uint32_t* tokens, uint32_t token_count, uint32_t layer_count, WorkerPool& pool) {
    last_charge_ = std::chrono::steady_clock::now();
    token_count_ = token_count;
    prepare_layer_inputs(tokens, pool);
    charge_time_since_last_charge_to(Phase::LayerInputs);
    if (gpu_layers_) {
        start_layers_on_gpu(layer_count, pool);
        finish_layers_on_gpu(position_, token_count_, pool);
        pool.for_each_tile(token_count_, [&](uint32_t token) {
            std::copy_n(gpu_layers_->stream_of(token), width_, stream_.of(token));
        });
        return;
    }
    for (uint32_t index = 0; index < layer_count; ++index) {
        run_attention(layers_[index], pool);
        run_feed_forward(layers_[index], pool);
        run_layer_embedding(layers_[index], index, pool);
    }
}

}
