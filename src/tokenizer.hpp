#pragma once

#include "gguf_file.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace g4 {

class Tokenizer {
public:
    bool load(const GgufFile& file, std::string* problem);

    void encode(std::string_view text, std::vector<uint32_t>& tokens) const;
    std::string decode(uint32_t token) const;
    uint32_t token_count() const { return file_->token_count(); }
    bool find(std::string_view text, uint32_t* token) const;

private:
    struct Merge {
        uint32_t rank;
        uint32_t result;
    };

    void add_symbols(std::string_view character, std::vector<uint32_t>& symbols) const;

    const GgufFile* file_ = nullptr;
    std::unordered_map<std::string_view, uint32_t> token_of_text_;
    std::unordered_map<uint64_t, Merge> merges_;
    std::array<uint32_t, 256> token_of_byte_{};
    uint32_t first_byte_token_ = 0;
};

}
