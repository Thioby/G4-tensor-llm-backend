#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace g4 {

constexpr uint32_t kMostTokensAtOnce = 16;
constexpr uint32_t kMostPromptTokensAtOnce = 64;

template <typename Value>
class PerToken {
public:
    void make_room_for(uint32_t width, uint32_t tokens = kMostTokensAtOnce) {
        width_ = width;
        values_.assign(static_cast<size_t>(width) * tokens, Value{});
    }

    Value* of(uint32_t token) { return values_.data() + static_cast<size_t>(token) * width_; }
    const Value* of(uint32_t token) const { return values_.data() + static_cast<size_t>(token) * width_; }
    uint32_t width() const { return width_; }

private:
    uint32_t width_ = 0;
    std::vector<Value> values_;
};

}
