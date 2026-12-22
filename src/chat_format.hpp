#pragma once

#include "tokenizer.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace g4 {

class ChatFormat {
public:
    bool load(const Tokenizer& tokenizer, std::string* problem);

    void start(std::string_view system_message, std::vector<uint32_t>& tokens) const;
    void ask(std::string_view question, std::vector<uint32_t>& tokens) const;
    void close_answer(uint32_t last_token, std::vector<uint32_t>& tokens) const;

    bool ends_answer(uint32_t token) const;
    bool starts_thoughts(uint32_t token) const { return token == channel_start_; }
    bool ends_thoughts(uint32_t token) const { return token == channel_end_; }

private:
    void add_turn(std::string_view role, std::string_view message, std::vector<uint32_t>& tokens) const;

    const Tokenizer* tokenizer_ = nullptr;
    uint32_t text_start_ = 0;
    uint32_t text_end_ = 0;
    uint32_t turn_start_ = 0;
    uint32_t turn_end_ = 0;
    uint32_t channel_start_ = 0;
    uint32_t channel_end_ = 0;
    uint32_t tool_response_ = 0;
};

}
