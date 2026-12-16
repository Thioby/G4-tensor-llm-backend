#include "p10a/model.hpp"
#include "p10a/kernels_cpu.hpp"

#include <cmath>
#include <cstring>

namespace p10a {

bool TransformerModel::load(const std::string& p10a_path) {
    if (!file_.open(p10a_path, /*advise_willneed=*/false)) return false;
    if (file_.size() < sizeof(FileHeader)) return false;

    const auto* hdr = reinterpret_cast<const FileHeader*>(file_.data());
    if (hdr->magic != P10A_MAGIC || hdr->version != P10A_VERSION) return false;

    cfg_ = hdr->config;
    tensor_map_.clear();
    const auto* table = reinterpret_cast<const TensorDesc*>(file_.data() + hdr->tensor_table_offset);
    for (uint32_t i = 0; i < hdr->tensor_count; ++i) {
        tensor_map_[table[i].name_hash] = &table[i];
    }

    tok_embeddings_fp16_ = static_cast<const uint16_t*>(find_tensor("token_embd.weight"));
    final_norm_ = static_cast<const float*>(find_tensor("output_norm.weight"));
    lm_head_ = find_tensor("output.weight");
    if (!tok_embeddings_fp16_ || !final_norm_ || !lm_head_) return false;

    layers_.resize(cfg_.num_layers);
    for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
        std::string p = "blk." + std::to_string(l) + ".";
        auto& lw = layers_[l];
        lw.attn_norm = static_cast<const float*>(find_tensor(p + "attn_norm.weight"));
        lw.ffn_norm  = static_cast<const float*>(find_tensor(p + "ffn_norm.weight"));
        lw.wq        = find_tensor(p + "attn_q.weight");
        lw.wk        = find_tensor(p + "attn_k.weight");
        lw.wv        = find_tensor(p + "attn_v.weight");
        lw.wo        = find_tensor(p + "attn_output.weight");
        lw.w_gate    = find_tensor(p + "ffn_gate.weight");
        lw.w_up      = find_tensor(p + "ffn_up.weight");
        lw.w_down    = find_tensor(p + "ffn_down.weight");
        if (!lw.attn_norm || !lw.wq || !lw.w_down) return false;
    }

    kv_cache_.init(cfg_.num_layers, cfg_.num_kv_heads, cfg_.head_dim, cfg_.max_seq_len);

    // Pre-allocate all scratchpads once
    const uint32_t H = cfg_.hidden_size;
    const uint32_t I = cfg_.intermediate_size;
    const uint32_t max_k = (H > I) ? H : I;

    x_.resize(H);
    xb_.resize(H);
    xb2_.resize(H);
    q_.resize(cfg_.num_q_heads * cfg_.head_dim);
    k_.resize(cfg_.num_kv_heads * cfg_.head_dim);
    v_.resize(cfg_.num_kv_heads * cfg_.head_dim);
    att_out_.resize(cfg_.num_q_heads * cfg_.head_dim);
    gate_.resize(I);
    up_.resize(I);
    logits_.resize(cfg_.vocab_size);
    att_scores_.resize(cfg_.max_seq_len);

    x_q8_.resize(max_k / 32);
    x_lut_.resize((max_k / 4) * 16);
    x_lut_scales_.resize(max_k / 4);

    return true;
}

const void* TransformerModel::find_tensor(const std::string& name) const {
    auto it = tensor_map_.find(fnv1a_64(name.c_str()));
    if (it == tensor_map_.end()) return nullptr;
    return file_.data() + it->second->data_offset;
}

void TransformerModel::linear_proj(
    ThreadPool& pool, const void* W, const float* x, float* y, uint32_t M, uint32_t K) {
    if (cfg_.weight_dtype == static_cast<uint32_t>(DType::Q2_LUT)) {
        build_lut_4x_int16(x, x_lut_.data(), x_lut_scales_.data(), K);
        matvec_q2_lut(pool, static_cast<const BlockQ2_LUT*>(W),
                      x_lut_.data(), x_lut_scales_.data(), y, M, K);
    } else {
        quantize_row_q8_0(x, x_q8_.data(), K);
        matvec_q4_0(pool, static_cast<const BlockQ4_0*>(W), x_q8_.data(), y, M, K);
    }
}

const float* TransformerModel::forward_token(ThreadPool& pool, uint32_t token_id, uint32_t pos) {
    const uint32_t H = cfg_.hidden_size;
    const uint32_t I = cfg_.intermediate_size;
    const uint32_t q_dim = cfg_.num_q_heads * cfg_.head_dim;
    const uint32_t kv_dim = cfg_.num_kv_heads * cfg_.head_dim;
    const uint32_t kv_mul = cfg_.num_q_heads / cfg_.num_kv_heads;
    const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(cfg_.head_dim));

    // 1. Token embedding lookup (FP16 -> FP32)
    const uint16_t* emb = tok_embeddings_fp16_ + static_cast<size_t>(token_id) * H;
    for (uint32_t i = 0; i < H; ++i) x_[i] = fp16_to_fp32(emb[i]);

    // 2. Transformer layers
    for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
        const auto& lw = layers_[l];

        rmsnorm_neon(x_.data(), lw.attn_norm, xb_.data(), H, cfg_.rms_norm_eps);

        linear_proj(pool, lw.wq, xb_.data(), q_.data(), q_dim, H);
        linear_proj(pool, lw.wk, xb_.data(), k_.data(), kv_dim, H);
        linear_proj(pool, lw.wv, xb_.data(), v_.data(), kv_dim, H);

        rope_scalar(q_.data(), cfg_.num_q_heads, cfg_.head_dim, pos, cfg_.rope_theta);
        rope_scalar(k_.data(), cfg_.num_kv_heads, cfg_.head_dim, pos, cfg_.rope_theta);

        kv_cache_.append_token(l, pos, k_.data(), v_.data());

        // GQA attention (serial per head for v0; parallelize across heads in Stage 2)
        std::memset(att_out_.data(), 0, q_dim * sizeof(float));
        for (uint32_t h = 0; h < cfg_.num_q_heads; ++h) {
            const uint32_t kv_h = h / kv_mul;
            const float* qh = q_.data() + h * cfg_.head_dim;
            float* oh = att_out_.data() + h * cfg_.head_dim;

            for (uint32_t t = 0; t <= pos; ++t) {
                att_scores_[t] = kv_cache_.dot_key(l, t, kv_h, qh) * inv_sqrt_hd;
            }
            softmax_scalar(att_scores_.data(), pos + 1);
            for (uint32_t t = 0; t <= pos; ++t) {
                kv_cache_.accum_value(l, t, kv_h, att_scores_[t], oh);
            }
        }

        linear_proj(pool, lw.wo, att_out_.data(), xb2_.data(), H, q_dim);
        for (uint32_t i = 0; i < H; ++i) x_[i] += xb2_[i];

        // FFN SwiGLU
        rmsnorm_neon(x_.data(), lw.ffn_norm, xb_.data(), H, cfg_.rms_norm_eps);
        linear_proj(pool, lw.w_gate, xb_.data(), gate_.data(), I, H);
        linear_proj(pool, lw.w_up,   xb_.data(), up_.data(),   I, H);
        swiglu_neon(gate_.data(), up_.data(), gate_.data(), I);
        linear_proj(pool, lw.w_down, gate_.data(), xb2_.data(), H, I);
        for (uint32_t i = 0; i < H; ++i) x_[i] += xb2_[i];
    }

    rmsnorm_neon(x_.data(), final_norm_, xb_.data(), H, cfg_.rms_norm_eps);
    linear_proj(pool, lm_head_, xb_.data(), logits_.data(), cfg_.vocab_size, H);
    return logits_.data();
}

} // namespace p10a
