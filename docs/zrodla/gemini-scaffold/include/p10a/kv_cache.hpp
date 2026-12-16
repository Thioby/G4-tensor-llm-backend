#pragma once

#include <cmath>
#include <cstdint>
#include <vector>
#include "p10a/format.hpp"
#include "p10a/kernels_cpu.hpp"

namespace p10a {

// Paged KV Cache with symmetric per-head INT8 quantization.
// Cuts 8K context memory on a 3B GQA model from 896 MiB (FP16) to ~448 MiB (INT8).
class PagedKVCache {
public:
    static constexpr uint32_t BLOCK_TOKENS = 16;

    struct KVBlock {
        std::vector<int8_t>   k_data;   // [BLOCK_TOKENS * num_kv_heads * head_dim]
        std::vector<int8_t>   v_data;   // [BLOCK_TOKENS * num_kv_heads * head_dim]
        std::vector<uint16_t> k_scales; // [BLOCK_TOKENS * num_kv_heads] fp16
        std::vector<uint16_t> v_scales; // [BLOCK_TOKENS * num_kv_heads] fp16
    };

    void init(uint32_t num_layers, uint32_t num_kv_heads, uint32_t head_dim, uint32_t max_seq_len) {
        num_layers_ = num_layers;
        num_kv_heads_ = num_kv_heads;
        head_dim_ = head_dim;
        max_seq_len_ = max_seq_len;
        const uint32_t max_blocks = (max_seq_len + BLOCK_TOKENS - 1) / BLOCK_TOKENS;
        layers_.clear();
        layers_.resize(num_layers);
        for (auto& l : layers_) {
            l.reserve(max_blocks);
        }
    }

    void append_token(uint32_t layer, uint32_t pos, const float* k_fp32, const float* v_fp32) {
        const uint32_t block_idx = pos / BLOCK_TOKENS;
        const uint32_t slot = pos % BLOCK_TOKENS;
        auto& blocks = layers_[layer];
        if (block_idx >= blocks.size()) {
            blocks.resize(block_idx + 1);
            auto& b = blocks[block_idx];
            const size_t elem_count = static_cast<size_t>(BLOCK_TOKENS) * num_kv_heads_ * head_dim_;
            const size_t scale_count = static_cast<size_t>(BLOCK_TOKENS) * num_kv_heads_;
            b.k_data.resize(elem_count);
            b.v_data.resize(elem_count);
            b.k_scales.resize(scale_count);
            b.v_scales.resize(scale_count);
        }

        auto& b = blocks[block_idx];
        for (uint32_t h = 0; h < num_kv_heads_; ++h) {
            const float* kh = k_fp32 + h * head_dim_;
            const float* vh = v_fp32 + h * head_dim_;
            const size_t base = (slot * num_kv_heads_ + h) * head_dim_;
            const size_t s_idx = slot * num_kv_heads_ + h;

            b.k_scales[s_idx] = quantize_head(kh, &b.k_data[base]);
            b.v_scales[s_idx] = quantize_head(vh, &b.v_data[base]);
        }
    }

    // Dot product between query head q[head_dim] and cached key at (layer, pos, kv_head)
    float dot_key(uint32_t layer, uint32_t pos, uint32_t kv_head, const float* q) const {
        const auto& b = layers_[layer][pos / BLOCK_TOKENS];
        const uint32_t slot = pos % BLOCK_TOKENS;
        const size_t base = (slot * num_kv_heads_ + kv_head) * head_dim_;
        const float scale = fp16_to_fp32(b.k_scales[slot * num_kv_heads_ + kv_head]);
        const int8_t* k = &b.k_data[base];

        float sum = 0.0f;
        for (uint32_t d = 0; d < head_dim_; ++d) {
            sum += q[d] * static_cast<float>(k[d]);
        }
        return sum * scale;
    }

    // Accumulate weighted value: out[d] += weight * v[d]
    void accum_value(uint32_t layer, uint32_t pos, uint32_t kv_head, float weight, float* out) const {
        const auto& b = layers_[layer][pos / BLOCK_TOKENS];
        const uint32_t slot = pos % BLOCK_TOKENS;
        const size_t base = (slot * num_kv_heads_ + kv_head) * head_dim_;
        const float scale = fp16_to_fp32(b.v_scales[slot * num_kv_heads_ + kv_head]) * weight;
        const int8_t* v = &b.v_data[base];

        for (uint32_t d = 0; d < head_dim_; ++d) {
            out[d] += scale * static_cast<float>(v[d]);
        }
    }

    size_t allocated_bytes() const {
        size_t total = 0;
        for (const auto& l : layers_) {
            for (const auto& b : l) {
                total += b.k_data.size() + b.v_data.size() +
                         (b.k_scales.size() + b.v_scales.size()) * sizeof(uint16_t);
            }
        }
        return total;
    }

private:
    uint16_t quantize_head(const float* src, int8_t* dst) const {
        float amax = 0.0f;
        for (uint32_t d = 0; d < head_dim_; ++d) {
            float a = std::fabs(src[d]);
            if (a > amax) amax = a;
        }
        float scale = (amax > 1e-8f) ? (amax / 127.0f) : 1.0f;
        float inv_scale = 1.0f / scale;
        for (uint32_t d = 0; d < head_dim_; ++d) {
            int32_t q = static_cast<int32_t>(std::lrintf(src[d] * inv_scale));
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            dst[d] = static_cast<int8_t>(q);
        }
        return fp32_to_fp16(scale);
    }

    uint32_t num_layers_ = 0;
    uint32_t num_kv_heads_ = 0;
    uint32_t head_dim_ = 0;
    uint32_t max_seq_len_ = 0;
    std::vector<std::vector<KVBlock>> layers_;
};

} // namespace p10a
