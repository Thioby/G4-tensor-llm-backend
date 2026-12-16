#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>
#include "p10a/format.hpp"
#include "p10a/kv_cache.hpp"
#include "p10a/memory.hpp"
#include "p10a/thread_pool.hpp"

namespace p10a {

struct LayerWeights {
    const float* attn_norm = nullptr;
    const float* ffn_norm = nullptr;
    const void*  wq = nullptr;
    const void*  wk = nullptr;
    const void*  wv = nullptr;
    const void*  wo = nullptr;
    const void*  w_gate = nullptr;
    const void*  w_up = nullptr;
    const void*  w_down = nullptr;
};

// Minimal deterministic Transformer runtime (Llama/Qwen/Gemma GQA style).
// Zero heap allocations during forward_token().
class TransformerModel {
public:
    bool load(const std::string& p10a_path);
    const ModelConfig& config() const { return cfg_; }

    // Runs single-token autoregressive decode step and returns pointer to logits[vocab_size].
    const float* forward_token(ThreadPool& pool, uint32_t token_id, uint32_t pos);

    size_t kv_bytes() const { return kv_cache_.allocated_bytes(); }

private:
    const void* find_tensor(const std::string& name) const;
    void linear_proj(ThreadPool& pool, const void* W, const float* x, float* y, uint32_t M, uint32_t K);

    MappedFile file_;
    ModelConfig cfg_{};
    std::unordered_map<uint64_t, const TensorDesc*> tensor_map_;

    const uint16_t* tok_embeddings_fp16_ = nullptr;
    const float*    final_norm_ = nullptr;
    const void*     lm_head_ = nullptr;
    std::vector<LayerWeights> layers_;

    PagedKVCache kv_cache_;

    // Pre-allocated activation scratchpads (zero runtime malloc)
    std::vector<float>     x_, xb_, xb2_, q_, k_, v_, att_out_, gate_, up_, logits_, att_scores_;
    std::vector<BlockQ8_0> x_q8_;
    std::vector<int16_t>   x_lut_;
    std::vector<float>     x_lut_scales_;
};

} // namespace p10a
