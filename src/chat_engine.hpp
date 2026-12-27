#pragma once

#include "chat_format.hpp"
#include "drafter.hpp"
#include "gemma4.hpp"
#include "gguf_file.hpp"
#include "sampler.hpp"
#include "stored_starts.hpp"
#include "text_generator.hpp"
#include "tokenizer.hpp"
#include "worker_pool.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace g4 {

struct EngineSettings {
    std::string model_path;
    std::string drafter_path;
    uint32_t context_tokens = 4096;
    uint32_t threads = 4;
    uint32_t output_candidates = 4096;
    bool gpu = true;
    std::string stored_starts_directory = {};
};

struct JsonField {
    std::string name;
    std::vector<std::string> choices;
};

struct Request {
    std::string_view system_message;
    std::string_view prompt;
    std::string_view stored_prompt_start;
    std::vector<JsonField> json_fields;
    uint32_t longest_answer = 256;
    SamplingSettings sampling;
};

struct AnswerReport {
    uint32_t reused_tokens = 0;
    uint32_t passes = 0;
    uint32_t read_tokens = 0;
    uint32_t written_tokens = 0;
    double reading_seconds = 0;
    double writing_seconds = 0;
};

class ChatEngine {
public:
    bool open(const EngineSettings& settings, std::string* problem);

    SamplingSettings recommended_sampling() const;
    void start_chat(std::string_view system_message, const SamplingSettings& sampling);
    bool answer(std::string_view question, uint32_t longest_answer,
                const std::function<bool(std::string_view)>& wants_more_after_text, AnswerReport* report,
                std::string* problem);
    uint32_t context_tokens_left() const;

    void learn_start(std::string_view system_message);
    bool answer_once(const Request& request, const std::function<bool(std::string_view)>& wants_more_after_text,
                     AnswerReport* report, std::string* problem);

private:
    using WantsMoreAfterText = std::function<bool(std::string_view)>;

    struct RememberedStart {
        std::vector<uint32_t> tokens;
        MemorySnapshot memory;
    };

    void prepare_generator(const SamplingSettings& sampling);
    uint32_t return_to_known_start_of(const std::vector<uint32_t>& tokens);
    void remember_start(const std::vector<uint32_t>& tokens, uint32_t token_count);
    uint32_t return_to_stored_start_of(const std::vector<uint32_t>& tokens, uint32_t system_tokens,
                                       std::string_view stored_prompt_start);
    uint32_t write_text(uint32_t longest_answer, const WantsMoreAfterText& wants_more_after_text, AnswerReport* report);
    void read_written(std::string& written, std::vector<uint32_t>& unread, AnswerReport* report);
    std::string choose(const std::vector<std::string>& choices, std::string& written, std::vector<uint32_t>& unread,
                       AnswerReport* report);
    std::string write_quoted(uint32_t longest_answer, std::string& written, std::vector<uint32_t>& unread,
                             AnswerReport* report);
    void write_json(const Request& request, std::vector<uint32_t>& unread, const WantsMoreAfterText& wants_more_after_text,
                    AnswerReport* report);
    bool open_model(const EngineSettings& settings, std::string* problem);
    uint32_t tokens_reserved_for_drafts() const { return generator_->most_drafted_tokens() + 1; }

    GgufFile file_;
    GgufFile drafter_file_;
    Tokenizer tokenizer_;
    ChatFormat format_;
    std::unique_ptr<WorkerPool> pool_;
    Gemma4 model_;
    Drafter drafter_;
    std::unique_ptr<Sampler> sampler_;
    std::unique_ptr<TextGenerator> generator_;
    std::vector<uint32_t> unread_;
    std::vector<uint32_t> known_tokens_;
    std::vector<uint32_t> opening_quotes_;
    std::vector<RememberedStart> remembered_starts_;
    StoredStarts stored_starts_;
    uint32_t context_tokens_ = 0;
    bool drafts_ = false;
};

}
