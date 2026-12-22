#include "chat_format.hpp"

namespace g4 {

namespace {

std::string_view trimmed(std::string_view text) {
    constexpr std::string_view kBlank = " \t\r\n\v\f";
    const size_t first = text.find_first_not_of(kBlank);
    if (first == std::string_view::npos) return {};
    return text.substr(first, text.find_last_not_of(kBlank) - first + 1);
}

}

bool ChatFormat::load(const Tokenizer& tokenizer, std::string* problem) {
    tokenizer_ = &tokenizer;
    if (tokenizer.find("<bos>", &text_start_) && tokenizer.find("<eos>", &text_end_) &&
        tokenizer.find("<|turn>", &turn_start_) && tokenizer.find("<turn|>", &turn_end_) &&
        tokenizer.find("<|channel>", &channel_start_) && tokenizer.find("<channel|>", &channel_end_) &&
        tokenizer.find("<|tool_response>", &tool_response_)) {
        return true;
    }
    *problem = "tokenizer has no chat tokens";
    return false;
}

void ChatFormat::add_turn(std::string_view role, std::string_view message, std::vector<uint32_t>& tokens) const {
    tokens.push_back(turn_start_);
    tokenizer_->encode(std::string(role).append("\n").append(trimmed(message)), tokens);
    tokens.push_back(turn_end_);
    tokenizer_->encode("\n", tokens);
}

void ChatFormat::start(std::string_view system_message, std::vector<uint32_t>& tokens) const {
    tokens.push_back(text_start_);
    if (!system_message.empty()) add_turn("system", system_message, tokens);
}

void ChatFormat::ask(std::string_view question, std::vector<uint32_t>& tokens) const {
    add_turn("user", question, tokens);
    tokens.push_back(turn_start_);
    tokenizer_->encode("model\n", tokens);
}

void ChatFormat::close_answer(uint32_t last_token, std::vector<uint32_t>& tokens) const {
    if (!ends_answer(last_token)) tokens.push_back(last_token);
    tokens.push_back(turn_end_);
    tokenizer_->encode("\n", tokens);
}

bool ChatFormat::ends_answer(uint32_t token) const {
    return token == turn_end_ || token == text_end_ || token == tool_response_;
}

}
