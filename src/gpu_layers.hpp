#pragma once

#include "activations.hpp"
#include "gemma4_layer.hpp"
#include "gpu.hpp"
#include "output_shortlist.hpp"
#include "worker_pool.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace g4 {

class GpuLayers {
public:
    static constexpr uint32_t kMostTokens = 8;

    bool load(const Gemma4Shape& shape, const std::vector<Gemma4Layer>& layers, WorkerPool& pool, std::string* problem);
    bool load_output_shortlist(const OutputShortlist& shortlist, const Tensor& output_norm);

    uint32_t prompt_tokens_to_read(uint32_t remaining) const;

    float* stream_of(uint32_t token) const { return stream_.floats() + static_cast<size_t>(token) * shape_.width; }
    float* layer_inputs_of(uint32_t token) const;
    void set_rotation(bool sliding, uint32_t token, const RotationTable& table);

    bool start(uint32_t position, uint32_t token_count, uint32_t layer_count);
    bool wait_until_finished(WorkerPool& pool);
    void copy_memory(uint32_t layer, uint32_t position, uint32_t token_count, AttentionMemory& memory) const;
    uint16_t* keys_of(uint32_t layer) const { return layers_[layer].keys.halves(); }
    uint16_t* values_of(uint32_t layer) const { return layers_[layer].values.halves(); }
    const float* output_estimates_of(uint32_t token) const {
        return output_estimates_.floats() + static_cast<size_t>(token) * output_rows_;
    }
    double seconds_in(Phase phase) const { return phase_seconds_[static_cast<size_t>(phase)]; }

private:
    struct Matrix {
        GpuBuffer buffer;
        VkDeviceAddress scales = 0;
        uint32_t rows = 0;
        uint32_t blocks_per_row = 0;
    };

    struct Layer {
        Matrix query;
        Matrix key;
        Matrix value;
        Matrix attention_output;
        Matrix gate;
        Matrix up;
        Matrix down;
        Matrix embedding_gate;
        Matrix embedding_projection;
        GpuBuffer attention_norm;
        GpuBuffer query_norm;
        GpuBuffer key_norm;
        GpuBuffer post_attention_norm;
        GpuBuffer feed_forward_norm;
        GpuBuffer post_feed_forward_norm;
        GpuBuffer post_embedding_norm;
        GpuBuffer keys;
        GpuBuffer values;
        float output_scale = 1.0f;
        bool sliding = false;
        bool keeps_memory = false;
        uint32_t head_width = 0;
        uint32_t memory_layer = 0;
    };

    struct StreamStep {
        VkDeviceAddress change = 0;
        VkDeviceAddress change_norm = 0;
        VkDeviceAddress stream = 0;
        VkDeviceAddress result = 0;
        VkDeviceAddress result_norm = 0;
        float scale = 1.0f;
    };

    bool build_programs();
    bool build_prompt_programs();
    bool upload(const Tensor& tensor, Matrix* matrix, WorkerPool& pool);
    bool upload(const Tensor& tensor, GpuBuffer* buffer);

    void multiply(const Matrix& matrix, const GpuBuffer& output);
    void advance_stream(const StreamStep& step);
    void quantize(const GpuBuffer& values, uint32_t columns);
    void gate_and_quantize(const GpuBuffer& values, uint32_t columns, const GpuBuffer& factors, uint32_t factor_stride,
                           uint32_t factor_offset);
    void quantize_with(const GpuBuffer& values, uint32_t columns, VkDeviceAddress factors, uint32_t factor_stride,
                       uint32_t factor_offset);
    void prepare_heads(const Layer& layer, uint32_t position);
    void attend(const Layer& layer, uint32_t position);
    void estimate_outputs();
    void keep_clocks_high_until_finished(WorkerPool& pool);
    void finish(Phase phase);

    Gpu gpu_;
    Gemma4Shape shape_;
    std::vector<Layer> layers_;
    std::array<GpuProgram, kMostTokens / 2> multiply_;
    std::array<GpuProgram, kMostTokens / 2> multiply_in_four_;
    std::array<GpuProgram, kMostTokens / 2> multiply_in_sixteen_;
    std::array<GpuProgram, 2> multiply_prompt_;
    GpuProgram add_to_stream_prompt_;
    GpuProgram quantize_prompt_;
    bool reads_prompt_in_matrices_ = false;
    GpuProgram add_to_stream_;
    GpuProgram quantize_;
    GpuProgram prepare_heads_;
    GpuProgram score_positions_;
    GpuProgram softmax_;
    GpuProgram mix_values_;
    GpuProgram slice_hidden_;
    std::array<GpuProgram, kMostTokens / 2> estimate_outputs_;

    GpuBuffer stream_;
    GpuBuffer layer_inputs_;
    GpuBuffer sliding_rotations_;
    GpuBuffer full_rotations_;
    GpuBuffer after_attention_;
    GpuBuffer projected_;
    GpuBuffer query_products_;
    GpuBuffer key_products_;
    GpuBuffer value_products_;
    GpuBuffer queries_;
    GpuBuffer scores_;
    GpuBuffer attended_;
    GpuBuffer gated_;
    GpuBuffer raised_;
    GpuBuffer layer_gate_;
    GpuBuffer inputs_;
    GpuBuffer input_scales_;
    GpuBuffer output_norm_;
    GpuBuffer output_signs_;
    GpuBuffer output_magnitudes_;
    GpuBuffer hidden_slices_;
    GpuBuffer level_sums_;
    GpuBuffer output_estimates_;

    uint32_t output_rows_ = 0;
    bool estimates_outputs_ = false;
    uint32_t batch_ = 0;
    std::vector<Phase> finished_phases_;
    std::array<double, static_cast<size_t>(Phase::Count)> phase_seconds_{};
};

}
