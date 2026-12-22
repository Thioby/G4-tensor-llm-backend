#include "tokenizer.hpp"

#include <algorithm>
#include <cstdio>
#include <functional>
#include <queue>
#include <tuple>

namespace g4 {

namespace {

constexpr std::string_view kSpaceMark = "\xe2\x96\x81";
constexpr uint32_t kNone = UINT32_MAX;

uint64_t pair_key(uint32_t left, uint32_t right) { return static_cast<uint64_t>(left) << 32 | right; }

size_t character_length(std::string_view text) {
    const uint8_t first = static_cast<uint8_t>(text[0]);
    const size_t expected = first < 0x80 ? 1 : first >= 0xf0 ? 4 : first >= 0xe0 ? 3 : first >= 0xc0 ? 2 : 1;
    return std::min(expected, text.size());
}

struct Symbol {
    uint32_t token;
    uint32_t previous;
    uint32_t next;
};

struct PossibleMerge {
    uint32_t rank;
    uint32_t place;
    uint32_t left;
    uint32_t right;
    uint32_t result;

    bool operator>(const PossibleMerge& other) const {
        return std::tie(rank, place) > std::tie(other.rank, other.place);
    }
};

}

bool Tokenizer::load(const GgufFile& file, std::string* problem) {
    file_ = &file;
    if (file.text("tokenizer.ggml.model") != "gemma4" || file.token_count() == 0 || file.token_merges().empty()) {
        *problem = "file has no Gemma 4 tokenizer";
        return false;
    }
    token_of_text_.reserve(file.token_count());
    for (uint32_t token = 0; token < file.token_count(); ++token) token_of_text_.emplace(file.token_text(token), token);
    for (uint32_t byte = 0; byte < token_of_byte_.size(); ++byte) {
        char name[8];
        std::snprintf(name, sizeof(name), "<0x%02X>", byte);
        if (!find(name, &token_of_byte_[byte]) || token_of_byte_[byte] != token_of_byte_[0] + byte) {
            *problem = "tokenizer has no byte tokens";
            return false;
        }
    }
    first_byte_token_ = token_of_byte_[0];

    merges_.reserve(file.token_merges().size());
    std::string joined;
    uint32_t rank = 0;
    for (const std::string_view merge : file.token_merges()) {
        const size_t space = merge.find(' ', 1);
        if (space == std::string_view::npos) continue;
        const std::string_view left = merge.substr(0, space);
        const std::string_view right = merge.substr(space + 1);
        joined.assign(left).append(right);
        uint32_t left_token;
        uint32_t right_token;
        uint32_t result;
        if (find(left, &left_token) && find(right, &right_token) && find(joined, &result)) {
            merges_.emplace(pair_key(left_token, right_token), Merge{rank, result});
        }
        ++rank;
    }
    return true;
}

bool Tokenizer::find(std::string_view text, uint32_t* token) const {
    const auto found = token_of_text_.find(text);
    if (found == token_of_text_.end()) return false;
    *token = found->second;
    return true;
}

void Tokenizer::add_symbols(std::string_view character, std::vector<uint32_t>& symbols) const {
    uint32_t token;
    if (find(character == " " ? kSpaceMark : character, &token)) {
        symbols.push_back(token);
        return;
    }
    for (const char byte : character) symbols.push_back(token_of_byte_[static_cast<uint8_t>(byte)]);
}

void Tokenizer::encode(std::string_view text, std::vector<uint32_t>& tokens) const {
    std::vector<uint32_t> characters;
    while (!text.empty()) {
        const size_t length = character_length(text);
        add_symbols(text.substr(0, length), characters);
        text.remove_prefix(length);
    }
    const uint32_t count = static_cast<uint32_t>(characters.size());
    std::vector<Symbol> symbols(count);
    for (uint32_t index = 0; index < count; ++index) {
        symbols[index] = {characters[index], index == 0 ? kNone : index - 1, index + 1 == count ? kNone : index + 1};
    }

    std::priority_queue<PossibleMerge, std::vector<PossibleMerge>, std::greater<>> possible;
    const auto consider = [&](uint32_t place) {
        if (place == kNone || symbols[place].next == kNone) return;
        const uint32_t left = symbols[place].token;
        const uint32_t right = symbols[symbols[place].next].token;
        const auto merge = merges_.find(pair_key(left, right));
        if (merge != merges_.end()) possible.push({merge->second.rank, place, left, right, merge->second.result});
    };
    for (uint32_t index = 0; index < count; ++index) consider(index);
    while (!possible.empty()) {
        const PossibleMerge merge = possible.top();
        possible.pop();
        Symbol& left = symbols[merge.place];
        if (left.token != merge.left || left.next == kNone || symbols[left.next].token != merge.right) continue;
        Symbol& right = symbols[left.next];
        left.token = merge.result;
        left.next = right.next;
        right.token = kNone;
        if (left.next != kNone) symbols[left.next].previous = merge.place;
        consider(left.previous);
        consider(merge.place);
    }
    for (uint32_t index = 0; index < count; index = symbols[index].next) tokens.push_back(symbols[index].token);
}

std::string Tokenizer::decode(uint32_t token) const {
    if (token - first_byte_token_ < token_of_byte_.size()) return {static_cast<char>(token - first_byte_token_)};
    std::string_view text = file_->token_text(token);
    std::string plain;
    while (!text.empty()) {
        const size_t mark = text.find(kSpaceMark);
        plain.append(text.substr(0, mark));
        if (mark == std::string_view::npos) break;
        plain.push_back(' ');
        text.remove_prefix(mark + kSpaceMark.size());
    }
    return plain;
}

}
