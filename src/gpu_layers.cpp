#include "gpu_layers.hpp"

#include "kernels.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <numeric>
#include <sys/mman.h>
#include <unistd.h>

namespace g4 {

namespace {

constexpr uint32_t kLanes = 16;
constexpr uint32_t kBitSlices = 4;
constexpr uint32_t kSignVectorBytes = 16;
constexpr uint32_t kRowsPerInvocation = 2;
constexpr uint32_t kRowsPerSubgroup = kLanes * kRowsPerInvocation;
constexpr uint32_t kRowsPerWorkgroup = kRowsPerSubgroup * 4;
constexpr uint32_t kRowsThatFillGpu = 8192;
constexpr uint32_t kRowsThatNeedFourParts = 1024;
constexpr uint32_t kFewestBlocksWorthSplitting = 48;
constexpr uint32_t kPackedBlockBytes = 16;
constexpr uint32_t kInputScaleBytes = 8;
constexpr uint32_t kAttentionParts = 4;
constexpr uint32_t kThreadsPerWorkgroup = 64;
constexpr uint32_t kWatchers = 2;
constexpr uint32_t kRelaxesBetweenChecks = 2000;
constexpr uint32_t kSparePositions = 32;
constexpr uint32_t kFewestTokensWorth64 = 40;
constexpr uint32_t kFewestTokensWorth32 = 24;
constexpr uint32_t kLayersReadAhead = 2;
constexpr uint32_t kHeadsPerGroup = 4;
constexpr uint32_t kMatrixElements = 64;

const uint32_t kMultiply2[] = {
#include "multiply_2.inc"
};
const uint32_t kMultiply4[] = {
#include "multiply_4.inc"
};
const uint32_t kMultiply6[] = {
#include "multiply_6.inc"
};
const uint32_t kMultiply8[] = {
#include "multiply_8.inc"
};
const uint32_t kMultiply2In4[] = {
#include "multiply_2_in_4.inc"
};
const uint32_t kMultiply2In16[] = {
#include "multiply_2_in_16.inc"
};
const uint32_t kMultiply4In4[] = {
#include "multiply_4_in_4.inc"
};
const uint32_t kMultiply4In16[] = {
#include "multiply_4_in_16.inc"
};
const uint32_t kMultiply6In4[] = {
#include "multiply_6_in_4.inc"
};
const uint32_t kMultiply6In16[] = {
#include "multiply_6_in_16.inc"
};
const uint32_t kMultiply8In4[] = {
#include "multiply_8_in_4.inc"
};
const uint32_t kMultiply8In16[] = {
#include "multiply_8_in_16.inc"
};
const uint32_t kAddToStream[] = {
#include "add_to_stream.inc"
};
const uint32_t kQuantize[] = {
#include "quantize.inc"
};
const uint32_t kMultiplyPrompt2[] = {
#include "multiply_prompt_2.inc"
};
const uint32_t kMultiplyPrompt4[] = {
#include "multiply_prompt_4.inc"
};
const uint32_t kShowMatrixPlaces[] = {
#include "show_matrix_places.inc"
};
const uint32_t kAddToStreamPrompt[] = {
#include "add_to_stream_prompt.inc"
};
const uint32_t kQuantizePrompt[] = {
#include "quantize_prompt.inc"
};
const uint32_t kPrepareHeads[] = {
#include "prepare_heads.inc"
};
const uint32_t kScorePositions[] = {
#include "score_positions.inc"
};
const uint32_t kSoftmax[] = {
#include "softmax.inc"
};
const uint32_t kMixValues[] = {
#include "mix_values.inc"
};
const uint32_t kSliceHidden[] = {
#include "slice_hidden.inc"
};
const uint32_t kEstimateOutputs2[] = {
#include "estimate_outputs_2.inc"
};
const uint32_t kEstimateOutputs4[] = {
#include "estimate_outputs_4.inc"
};
const uint32_t kEstimateOutputs6[] = {
#include "estimate_outputs_6.inc"
};
const uint32_t kEstimateOutputs8[] = {
#include "estimate_outputs_8.inc"
};

struct MultiplyWork {
    VkDeviceAddress weights;
    VkDeviceAddress weight_scales;
    VkDeviceAddress inputs;
    VkDeviceAddress input_scales;
    VkDeviceAddress outputs;
    uint32_t blocks_per_row;
    uint32_t row_count;
};

struct StreamWork {
    VkDeviceAddress change;
    VkDeviceAddress change_norm;
    VkDeviceAddress stream;
    VkDeviceAddress result;
    VkDeviceAddress result_norm;
    VkDeviceAddress inputs;
    VkDeviceAddress input_scales;
    uint32_t token_count;
    float scale;
    float epsilon;
    uint32_t adds_change;
    uint32_t normalizes_result;
};

struct QuantizeWork {
    VkDeviceAddress values;
    VkDeviceAddress factors;
    VkDeviceAddress inputs;
    VkDeviceAddress input_scales;
    uint32_t token_count;
    uint32_t block_count;
    uint32_t factor_stride;
    uint32_t factor_offset;
    uint32_t gates;
};

struct HeadsWork {
    VkDeviceAddress query_products;
    VkDeviceAddress key_products;
    VkDeviceAddress value_products;
    VkDeviceAddress query_norm;
    VkDeviceAddress key_norm;
    VkDeviceAddress rotations;
    VkDeviceAddress queries;
    VkDeviceAddress keys;
    VkDeviceAddress values;
    uint32_t head_vectors;
    uint32_t first_position;
    float epsilon;
};

struct AttentionWork {
    VkDeviceAddress queries;
    VkDeviceAddress keys;
    VkDeviceAddress values;
    VkDeviceAddress scores;
    VkDeviceAddress attended;
    uint32_t head_vectors;
    uint32_t token_count;
    uint32_t first_position;
    uint32_t position_count;
    uint32_t seen_by_first_token;
    uint32_t window;
};

struct SliceWork {
    VkDeviceAddress stream;
    VkDeviceAddress norm;
    VkDeviceAddress slices;
    VkDeviceAddress level_sums;
};

struct EstimateWork {
    VkDeviceAddress signs;
    VkDeviceAddress magnitudes;
    VkDeviceAddress slices;
    VkDeviceAddress level_sums;
    VkDeviceAddress estimates;
    uint32_t row_count;
};

struct PlacesWork {
    VkDeviceAddress numbered;
    VkDeviceAddress held;
};

uint32_t batch_that_fits(uint32_t token_count) {
    if (token_count > 32) return 64;
    if (token_count > GpuLayers::kMostTokens) return 32;
    return (token_count + 1) / 2 * 2;
}

uint32_t workgroups_for(uint32_t threads) { return (threads + kThreadsPerWorkgroup - 1) / kThreadsPerWorkgroup; }

void read_ahead(const Gemma4Layer& layer) {
    const uintptr_t page = static_cast<uintptr_t>(sysconf(_SC_PAGESIZE));
    for (const Tensor* tensor : {layer.query, layer.key, layer.value, layer.attention_output, layer.gate, layer.up,
                                 layer.down, layer.embedding_gate, layer.embedding_projection}) {
        if (!tensor) continue;
        const uintptr_t first = reinterpret_cast<uintptr_t>(tensor->data) / page * page;
        const uintptr_t last = reinterpret_cast<uintptr_t>(tensor->data) + tensor->bytes;
        madvise(reinterpret_cast<void*>(first), last - first, MADV_WILLNEED);
    }
}

void let_go_of_pages(const Tensor& tensor) {
    const uintptr_t page = static_cast<uintptr_t>(sysconf(_SC_PAGESIZE));
    const uintptr_t first = (reinterpret_cast<uintptr_t>(tensor.data) + page - 1) / page * page;
    const uintptr_t last = (reinterpret_cast<uintptr_t>(tensor.data) + tensor.bytes) / page * page;
    if (first < last) madvise(reinterpret_cast<void*>(first), last - first, MADV_DONTNEED);
}

}

float* GpuLayers::layer_inputs_of(uint32_t token) const {
    return layer_inputs_.floats() + static_cast<size_t>(token) * shape_.layer_count * shape_.layer_input_width;
}

bool GpuLayers::build_programs() {
    return gpu_.build(kMultiply2, sizeof(kMultiply2), &multiply_[0]) &&
           gpu_.build(kMultiply4, sizeof(kMultiply4), &multiply_[1]) &&
           gpu_.build(kMultiply6, sizeof(kMultiply6), &multiply_[2]) &&
           gpu_.build(kMultiply8, sizeof(kMultiply8), &multiply_[3]) &&
           gpu_.build(kMultiply2In4, sizeof(kMultiply2In4), &multiply_in_four_[0]) &&
           gpu_.build(kMultiply2In16, sizeof(kMultiply2In16), &multiply_in_sixteen_[0]) &&
           gpu_.build(kMultiply4In4, sizeof(kMultiply4In4), &multiply_in_four_[1]) &&
           gpu_.build(kMultiply4In16, sizeof(kMultiply4In16), &multiply_in_sixteen_[1]) &&
           gpu_.build(kMultiply6In4, sizeof(kMultiply6In4), &multiply_in_four_[2]) &&
           gpu_.build(kMultiply6In16, sizeof(kMultiply6In16), &multiply_in_sixteen_[2]) &&
           gpu_.build(kMultiply8In4, sizeof(kMultiply8In4), &multiply_in_four_[3]) &&
           gpu_.build(kMultiply8In16, sizeof(kMultiply8In16), &multiply_in_sixteen_[3]) &&
           gpu_.build(kAddToStream, sizeof(kAddToStream), &add_to_stream_) &&
           gpu_.build(kQuantize, sizeof(kQuantize), &quantize_) &&
           gpu_.build(kPrepareHeads, sizeof(kPrepareHeads), &prepare_heads_) &&
           gpu_.build(kScorePositions, sizeof(kScorePositions), &score_positions_) &&
           gpu_.build(kSoftmax, sizeof(kSoftmax), &softmax_) && gpu_.build(kMixValues, sizeof(kMixValues), &mix_values_);
}

bool GpuLayers::build_prompt_programs() {
    if (!gpu_.multiplies_matrices()) return false;
    GpuProgram show_places;
    GpuBuffer numbered;
    GpuBuffer held;
    if (!gpu_.build(kShowMatrixPlaces, sizeof(kShowMatrixPlaces), &show_places) ||
        !gpu_.allocate(kMatrixElements * sizeof(int32_t), &numbered) ||
        !gpu_.allocate(kMatrixElements * sizeof(int32_t), &held)) {
        return false;
    }
    int32_t* numbers = static_cast<int32_t*>(numbered.mapped);
    std::iota(numbers, numbers + kMatrixElements, 0);
    gpu_.start_recording();
    gpu_.dispatch(show_places, PlacesWork{numbered.address, held.address}, 1);
    if (!gpu_.submit_recorded()) return false;
    while (gpu_.is_busy()) WorkerPool::relax(kRelaxesBetweenChecks);
    if (!gpu_.collect_marks()) return false;
    for (uint32_t index = 0; index < kMatrixElements; ++index) {
        const uint32_t thread = index / 4;
        const uint32_t expected = thread / 4 * 16 + thread % 4 + index % 4 * 4;
        if (static_cast<const uint32_t*>(held.mapped)[index] != expected) return false;
    }
    return gpu_.build(kMultiplyPrompt2, sizeof(kMultiplyPrompt2), &multiply_prompt_[0]) &&
           gpu_.build(kMultiplyPrompt4, sizeof(kMultiplyPrompt4), &multiply_prompt_[1]) &&
           gpu_.build(kAddToStreamPrompt, sizeof(kAddToStreamPrompt), &add_to_stream_prompt_) &&
           gpu_.build(kQuantizePrompt, sizeof(kQuantizePrompt), &quantize_prompt_);
}

uint32_t GpuLayers::prompt_tokens_to_read(uint32_t remaining) const {
    if (reads_prompt_in_matrices_) {
        if (remaining > kFewestTokensWorth64) return std::min(remaining, 64u);
        if (remaining > kFewestTokensWorth32) return std::min(remaining, 32u);
    }
    return std::min(remaining, kMostTokens);
}

bool GpuLayers::upload(const Tensor& tensor, Matrix* matrix, WorkerPool& pool) {
    matrix->rows = static_cast<uint32_t>(tensor.rows());
    matrix->blocks_per_row = static_cast<uint32_t>(tensor.columns() / kBlockWidth);
    if (matrix->rows % kRowsPerWorkgroup) return false;
    const uint64_t block_count = static_cast<uint64_t>(matrix->rows) * matrix->blocks_per_row;
    if (!gpu_.allocate(block_count * (kPackedBlockBytes + sizeof(uint16_t)), &matrix->buffer)) return false;
    matrix->scales = matrix->buffer.address + block_count * kPackedBlockBytes;

    uint8_t* packed = static_cast<uint8_t*>(matrix->buffer.mapped);
    uint16_t* scales = reinterpret_cast<uint16_t*>(packed + block_count * kPackedBlockBytes);
    const size_t row_bytes = static_cast<size_t>(matrix->blocks_per_row) * kQ4BlockBytes;
    pool.for_each_tile(matrix->rows / kRowsPerSubgroup, [&](uint32_t subgroup) {
        const uint8_t* rows = tensor.data + subgroup * kRowsPerSubgroup * row_bytes;
        size_t target = static_cast<size_t>(subgroup) * kRowsPerSubgroup * matrix->blocks_per_row;
        for (uint32_t block = 0; block < matrix->blocks_per_row; ++block) {
            for (uint32_t row = 0; row < kRowsPerInvocation; ++row) {
                for (uint32_t lane = 0; lane < kLanes; ++lane, ++target) {
                    const uint8_t* source = rows + (lane * kRowsPerInvocation + row) * row_bytes + block * kQ4BlockBytes;
                    std::memcpy(scales + target, source, sizeof(uint16_t));
                    std::memcpy(packed + target * kPackedBlockBytes, source + sizeof(uint16_t), kPackedBlockBytes);
                }
            }
        }
    });
    let_go_of_pages(tensor);
    return true;
}

bool GpuLayers::upload(const Tensor& tensor, GpuBuffer* buffer) {
    if (!gpu_.allocate(tensor.bytes, buffer)) return false;
    std::memcpy(buffer->mapped, tensor.data, tensor.bytes);
    return true;
}

bool GpuLayers::load(const Gemma4Shape& shape, const std::vector<Gemma4Layer>& layers, WorkerPool& pool,
                     std::string* problem) {
    shape_ = shape;
    if (!gpu_.open(problem)) return false;
    gpu_.build_shaders_for({shape.memory_head_count, shape.width / kBlockWidth});
    if (!build_programs()) {
        *problem = "cannot build GPU programs";
        return false;
    }
    reads_prompt_in_matrices_ = build_prompt_programs();
    const uint32_t most_tokens = reads_prompt_in_matrices_ ? kMostPromptTokensAtOnce : kMostTokens;
    *problem = "cannot place the model in GPU memory";
    const uint64_t widest_heads = static_cast<uint64_t>(shape.head_count) * shape.widest_head;
    const uint64_t memory_heads = static_cast<uint64_t>(shape.memory_head_count) * shape.widest_head;
    const uint64_t widest_input = std::max<uint64_t>(shape.feed_forward_width, widest_heads);
    const uint64_t positions = shape.context_tokens + kSparePositions;
    const auto floats_per_token = [&](uint64_t count, GpuBuffer* buffer) {
        return gpu_.allocate(count * most_tokens * sizeof(float), buffer);
    };
    if (!floats_per_token(shape.width, &stream_) || !floats_per_token(shape.width, &after_attention_) ||
        !floats_per_token(shape.width, &projected_) ||
        !floats_per_token(static_cast<uint64_t>(shape.layer_count) * shape.layer_input_width, &layer_inputs_) ||
        !floats_per_token(shape.widest_head, &sliding_rotations_) ||
        !floats_per_token(shape.widest_head, &full_rotations_) || !floats_per_token(widest_heads, &query_products_) ||
        !floats_per_token(memory_heads, &key_products_) || !floats_per_token(memory_heads, &value_products_) ||
        !floats_per_token(widest_heads, &queries_) || !floats_per_token(widest_heads, &attended_) ||
        !floats_per_token(shape.feed_forward_width, &gated_) || !floats_per_token(shape.feed_forward_width, &raised_) ||
        !floats_per_token(shape.layer_input_width, &layer_gate_) ||
        !floats_per_token(positions * shape.head_count, &scores_) ||
        !gpu_.allocate(widest_input * most_tokens, &inputs_) ||
        !gpu_.allocate(widest_input / kBlockWidth * most_tokens * kInputScaleBytes, &input_scales_)) {
        return false;
    }

    layers_.resize(layers.size());
    for (size_t index = 0; index < layers.size(); ++index) {
        const Gemma4Layer& source = layers[index];
        if (index + kLayersReadAhead < layers.size()) read_ahead(layers[index + kLayersReadAhead]);
        Layer& layer = layers_[index];
        layer.output_scale = source.output_scale;
        layer.sliding = source.sliding;
        layer.keeps_memory = source.key != nullptr;
        layer.head_width = source.head_width;
        layer.memory_layer = source.memory_layer;
        if (!upload(*source.query, &layer.query, pool) || !upload(*source.attention_output, &layer.attention_output, pool) ||
            !upload(*source.gate, &layer.gate, pool) || !upload(*source.up, &layer.up, pool) ||
            !upload(*source.down, &layer.down, pool) || !upload(*source.embedding_gate, &layer.embedding_gate, pool) ||
            !upload(*source.embedding_projection, &layer.embedding_projection, pool) ||
            !upload(*source.attention_norm, &layer.attention_norm) || !upload(*source.query_norm, &layer.query_norm) ||
            !upload(*source.post_attention_norm, &layer.post_attention_norm) ||
            !upload(*source.feed_forward_norm, &layer.feed_forward_norm) ||
            !upload(*source.post_feed_forward_norm, &layer.post_feed_forward_norm) ||
            !upload(*source.post_embedding_norm, &layer.post_embedding_norm)) {
            return false;
        }
        if (!layer.keeps_memory) continue;
        const uint64_t memory_bytes = positions * shape.memory_head_count * layer.head_width * sizeof(uint16_t);
        if (!upload(*source.key, &layer.key, pool) || !upload(*source.value, &layer.value, pool) ||
            !upload(*source.key_norm, &layer.key_norm) || !gpu_.allocate(memory_bytes, &layer.keys) ||
            !gpu_.allocate(memory_bytes, &layer.values)) {
            return false;
        }
    }
    problem->clear();
    return true;
}

bool GpuLayers::load_output_shortlist(const OutputShortlist& shortlist, const Tensor& output_norm) {
    const std::vector<uint8_t>& signs = shortlist.signs();
    const std::vector<float>& magnitudes = shortlist.magnitudes();
    const uint64_t slice_bytes = static_cast<uint64_t>(shape_.width) / 8 * kBitSlices * kMostTokens;
    if (!gpu_.build(kSliceHidden, sizeof(kSliceHidden), &slice_hidden_) ||
        !gpu_.build(kEstimateOutputs2, sizeof(kEstimateOutputs2), &estimate_outputs_[0]) ||
        !gpu_.build(kEstimateOutputs4, sizeof(kEstimateOutputs4), &estimate_outputs_[1]) ||
        !gpu_.build(kEstimateOutputs6, sizeof(kEstimateOutputs6), &estimate_outputs_[2]) ||
        !gpu_.build(kEstimateOutputs8, sizeof(kEstimateOutputs8), &estimate_outputs_[3]) ||
        !upload(output_norm, &output_norm_) || !gpu_.allocate(signs.size(), &output_signs_) ||
        !gpu_.allocate(magnitudes.size() * sizeof(float), &output_magnitudes_) ||
        !gpu_.allocate(slice_bytes, &hidden_slices_) || !gpu_.allocate(kMostTokens * sizeof(int32_t), &level_sums_) ||
        !gpu_.allocate_for_cpu_reads(magnitudes.size() * sizeof(float) * kMostTokens, &output_estimates_)) {
        return false;
    }
    std::copy(magnitudes.begin(), magnitudes.end(), output_magnitudes_.floats());
    for (uint32_t row : shortlist.poorly_estimated_rows()) output_magnitudes_.floats()[row] = INFINITY;
    uint8_t* target = static_cast<uint8_t*>(output_signs_.mapped);
    const size_t bytes_per_row = shape_.width / 8;
    for (size_t index = 0; index < signs.size(); ++index) {
        const size_t lane = index % kLanes;
        const size_t byte = index / kLanes % bytes_per_row;
        const size_t group = index / kLanes / bytes_per_row;
        target[(group * bytes_per_row + byte / kSignVectorBytes * kSignVectorBytes) * kLanes + lane * kSignVectorBytes +
               byte % kSignVectorBytes] = signs[index];
    }
    output_rows_ = static_cast<uint32_t>(magnitudes.size());
    return true;
}

void GpuLayers::estimate_outputs() {
    gpu_.dispatch(slice_hidden_, SliceWork{stream_.address, output_norm_.address, hidden_slices_.address, level_sums_.address},
                  batch_);
    gpu_.wait_for_writes();
    const EstimateWork work{output_signs_.address, output_magnitudes_.address, hidden_slices_.address,
                            level_sums_.address, output_estimates_.address, output_rows_};
    gpu_.dispatch(estimate_outputs_[batch_ / 2 - 1], work, output_rows_ / kLanes);
    gpu_.wait_for_writes();
    finish(Phase::Output);
}

void GpuLayers::set_rotation(bool sliding, uint32_t token, const RotationTable& table) {
    const size_t half = table.cosines.size();
    float* target = (sliding ? sliding_rotations_ : full_rotations_).floats() + token * half * 2;
    std::copy(table.cosines.begin(), table.cosines.end(), target);
    std::copy(table.sines.begin(), table.sines.end(), target + half);
}

void GpuLayers::multiply(const Matrix& matrix, const GpuBuffer& output) {
    const MultiplyWork work{matrix.buffer.address, matrix.scales, inputs_.address, input_scales_.address,
                            output.address, matrix.blocks_per_row, matrix.rows};
    if (batch_ > kMostTokens) {
        gpu_.dispatch(multiply_prompt_[batch_ / 64], work, matrix.rows / kRowsPerSubgroup);
        return;
    }
    const uint32_t program = batch_ / 2 - 1;
    const bool can_split = matrix.blocks_per_row >= kFewestBlocksWorthSplitting;
    if (can_split && matrix.rows < kRowsThatNeedFourParts) {
        gpu_.dispatch(multiply_in_sixteen_[program], work, matrix.rows / kRowsPerSubgroup);
    } else if (can_split && matrix.rows < kRowsThatFillGpu) {
        gpu_.dispatch(multiply_in_four_[program], work, matrix.rows / kRowsPerSubgroup);
    } else {
        gpu_.dispatch(multiply_[program], work, matrix.rows / kRowsPerWorkgroup);
    }
}

void GpuLayers::advance_stream(const StreamStep& step) {
    const StreamWork work{step.change, step.change_norm, step.stream, step.result, step.result_norm, inputs_.address,
                          input_scales_.address, batch_, step.scale, shape_.epsilon, step.change != 0,
                          step.result_norm != 0};
    gpu_.dispatch(batch_ > kMostTokens ? add_to_stream_prompt_ : add_to_stream_, work, batch_);
    gpu_.wait_for_writes();
}

void GpuLayers::quantize_with(const GpuBuffer& values, uint32_t columns, VkDeviceAddress factors,
                              uint32_t factor_stride, uint32_t factor_offset) {
    const uint32_t block_count = columns / kBlockWidth;
    const QuantizeWork work{values.address, factors, inputs_.address, input_scales_.address, batch_, block_count,
                            factor_stride / 4, factor_offset / 4, factors != 0};
    gpu_.dispatch(batch_ > kMostTokens ? quantize_prompt_ : quantize_, work, workgroups_for(block_count * batch_));
    gpu_.wait_for_writes();
}

void GpuLayers::quantize(const GpuBuffer& values, uint32_t columns) { quantize_with(values, columns, 0, 0, 0); }

void GpuLayers::gate_and_quantize(const GpuBuffer& values, uint32_t columns, const GpuBuffer& factors,
                                  uint32_t factor_stride, uint32_t factor_offset) {
    quantize_with(values, columns, factors.address, factor_stride, factor_offset);
}

void GpuLayers::prepare_heads(const Layer& layer, uint32_t position) {
    const Layer& remembered = layers_[layer.memory_layer];
    const uint32_t head_vectors = layer.head_width / 4;
    const HeadsWork heads{query_products_.address, key_products_.address, value_products_.address,
                          layer.query_norm.address, layer.key_norm.address,
                          (layer.sliding ? sliding_rotations_ : full_rotations_).address, queries_.address,
                          remembered.keys.address, remembered.values.address, head_vectors, position, shape_.epsilon};
    gpu_.dispatch(prepare_heads_, heads, shape_.head_count + (layer.keeps_memory ? 2 * shape_.memory_head_count : 0), batch_);
    gpu_.wait_for_writes();
    finish(Phase::AttentionWeights);
}

void GpuLayers::attend(const Layer& layer, uint32_t position) {
    const Layer& remembered = layers_[layer.memory_layer];
    const uint32_t head_vectors = layer.head_width / 4;
    const uint32_t seen = position + 1;
    const uint32_t window = layer.sliding ? shape_.window : shape_.context_tokens + kSparePositions;
    const uint32_t first_visible = seen > window ? seen - window : 0;
    const uint32_t position_count = position + batch_ - first_visible;
    const AttentionWork work{queries_.address, remembered.keys.address, remembered.values.address, scores_.address,
                             attended_.address, head_vectors, batch_, first_visible, position_count, seen, window};
    gpu_.dispatch(score_positions_, work, workgroups_for(position_count * kAttentionParts), batch_ / 2, shape_.head_count / kHeadsPerGroup);
    gpu_.wait_for_writes();
    gpu_.dispatch(softmax_, work, 1, batch_ / 2, shape_.head_count / kHeadsPerGroup);
    gpu_.wait_for_writes();
    gpu_.dispatch(mix_values_, work, workgroups_for(head_vectors * kAttentionParts), batch_ / 2, shape_.head_count / kHeadsPerGroup);
    gpu_.wait_for_writes();
    finish(Phase::Attention);
}

void GpuLayers::finish(Phase phase) {
    gpu_.mark_time();
    finished_phases_.push_back(phase);
}

void GpuLayers::keep_clocks_high_until_finished(WorkerPool& pool) {
    std::atomic<bool> finished{false};
    pool.for_each_tile(kWatchers, [&](uint32_t watcher) {
        while (!finished.load(std::memory_order_relaxed)) {
            WorkerPool::relax(kRelaxesBetweenChecks);
            if (watcher == 0 && !gpu_.is_busy()) finished.store(true, std::memory_order_relaxed);
        }
    });
}

bool GpuLayers::start(uint32_t position, uint32_t token_count, uint32_t layer_count) {
    batch_ = batch_that_fits(token_count);
    finished_phases_.clear();
    gpu_.start_recording();
    gpu_.mark_time();
    advance_stream({.stream = stream_.address, .result_norm = layers_[0].attention_norm.address});
    for (uint32_t index = 0; index < layer_count; ++index) {
        const Layer& layer = layers_[index];
        multiply(layer.query, query_products_);
        if (layer.keeps_memory) {
            multiply(layer.key, key_products_);
            multiply(layer.value, value_products_);
        }
        gpu_.wait_for_writes();
        const bool only_remembers = index + 1 == layer_count && layer_count < layers_.size();
        prepare_heads(layer, position);
        if (only_remembers) break;
        attend(layer, position);
        quantize(attended_, shape_.head_count * layer.head_width);
        multiply(layer.attention_output, projected_);
        gpu_.wait_for_writes();
        advance_stream({projected_.address, layer.post_attention_norm.address, stream_.address, after_attention_.address,
                        layer.feed_forward_norm.address});
        finish(Phase::AttentionWeights);

        multiply(layer.gate, gated_);
        multiply(layer.up, raised_);
        gpu_.wait_for_writes();
        gate_and_quantize(gated_, layer.gate.rows, raised_, layer.gate.rows, 0);
        multiply(layer.down, projected_);
        gpu_.wait_for_writes();
        advance_stream({projected_.address, layer.post_feed_forward_norm.address, after_attention_.address,
                        stream_.address, 0});
        finish(Phase::FeedForward);

        multiply(layer.embedding_gate, layer_gate_);
        gpu_.wait_for_writes();
        gate_and_quantize(layer_gate_, shape_.layer_input_width, layer_inputs_,
                          shape_.layer_count * shape_.layer_input_width, index * shape_.layer_input_width);
        multiply(layer.embedding_projection, projected_);
        gpu_.wait_for_writes();
        const bool is_last = index + 1 == layer_count;
        advance_stream({projected_.address, layer.post_embedding_norm.address, stream_.address, stream_.address,
                        is_last ? 0 : layers_[index + 1].attention_norm.address, layer.output_scale});
        finish(Phase::LayerEmbedding);
    }
    estimates_outputs_ = output_rows_ > 0 && layer_count == layers_.size();
    if (estimates_outputs_) estimate_outputs();
    return gpu_.submit_recorded();
}

bool GpuLayers::wait_until_finished(WorkerPool& pool) {
    keep_clocks_high_until_finished(pool);
    if (!gpu_.collect_marks()) return false;
    if (estimates_outputs_) gpu_.show_gpu_writes_to_cpu(output_estimates_);
    phase_seconds_.fill(0);
    for (uint32_t mark = 0; mark < finished_phases_.size(); ++mark) {
        phase_seconds_[static_cast<size_t>(finished_phases_[mark])] += gpu_.seconds_between_marks(mark, mark + 1);
    }
    return true;
}

void GpuLayers::copy_memory(uint32_t layer, uint32_t position, uint32_t token_count, AttentionMemory& memory) const {
    const size_t first = memory.slot(position, 0);
    const size_t count = memory.slot(position + token_count, 0) - first;
    std::copy_n(layers_[layer].keys.halves() + first, count, memory.keys.data() + first);
    std::copy_n(layers_[layer].values.halves() + first, count, memory.values.data() + first);
}

}
