#pragma once

#include "gemma4.hpp"

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace g4 {

class StoredStarts {
public:
    void open(const std::string& directory, const std::string& model_path);
    bool is_open() const { return !directory_.empty(); }

    bool recall(const std::vector<uint32_t>& tokens, uint32_t first, Gemma4& model) const;
    void store(const std::vector<uint32_t>& tokens, uint32_t first, const Gemma4& model) const;

private:
    std::filesystem::path file_for(const std::vector<uint32_t>& tokens) const;
    void remove_oldest() const;

    std::filesystem::path directory_;
    uint64_t model_mark_ = 0;
};

}
