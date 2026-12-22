#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace g4 {

enum class TensorType : uint32_t { F32 = 0, F16 = 1, Q4_0 = 2, Q8_0 = 8, Q6_K = 14, I32 = 26, BF16 = 30 };

struct Tensor {
    TensorType type = TensorType::F32;
    std::vector<uint64_t> shape;
    const uint8_t* data = nullptr;
    uint64_t bytes = 0;

    uint64_t columns() const { return shape.empty() ? 0 : shape[0]; }
    uint64_t rows() const { return shape.size() > 1 ? shape[1] : 1; }
    const float* floats() const { return reinterpret_cast<const float*>(data); }
};

class GgufFile {
public:
    ~GgufFile();
    bool open(const std::string& path);

    const Tensor* tensor(const std::string& name) const;
    double number(const std::string& key, double fallback = 0) const;
    const std::vector<double>& numbers(const std::string& key) const;
    std::string_view text(const std::string& key) const;
    std::string_view token_text(uint32_t token) const;
    uint32_t token_count() const { return static_cast<uint32_t>(token_texts_.size()); }
    const std::vector<std::string_view>& token_merges() const { return token_merges_; }

private:
    const uint8_t* mapped_ = nullptr;
    uint64_t mapped_bytes_ = 0;
    std::unordered_map<std::string, double> scalars_;
    std::unordered_map<std::string, std::vector<double>> short_arrays_;
    std::unordered_map<std::string, Tensor> tensors_;
    std::unordered_map<std::string, std::string_view> texts_;
    std::vector<std::string_view> token_texts_;
    std::vector<std::string_view> token_merges_;
};

}
