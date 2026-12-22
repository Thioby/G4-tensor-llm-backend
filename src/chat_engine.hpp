#pragma once

#include "chat_format.hpp"
#include "drafter.hpp"
#include "gemma4.hpp"
#include "gguf_file.hpp"
#include "sampler.hpp"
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
};

struct AnswerReport {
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

private:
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
    uint32_t context_tokens_ = 0;
    bool drafts_ = false;
};

}
