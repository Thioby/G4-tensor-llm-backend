#include "chat_engine.hpp"

#include "cpu_clusters.hpp"

#include <chrono>
#include <thread>

namespace g4 {

namespace {

using Clock = std::chrono::steady_clock;

double seconds_between(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double>(end - start).count();
}

size_t length_of_whole_characters(std::string_view text) {
    for (size_t back = 1; back <= 3 && back <= text.size(); ++back) {
        const uint8_t byte = static_cast<uint8_t>(text[text.size() - back]);
        if ((byte & 0xc0) == 0x80) continue;
        const size_t expected = byte >= 0xf0 ? 4 : byte >= 0xe0 ? 3 : byte >= 0xc0 ? 2 : 1;
        return expected > back ? text.size() - back : text.size();
    }
    return text.size();
}

}

bool ChatEngine::open(const EngineSettings& settings, std::string* problem) {
    context_tokens_ = settings.context_tokens;
    if (!file_.open(settings.model_path)) {
        *problem = "cannot read " + settings.model_path;
        return false;
    }
    std::string tokenizer_problem;
    std::thread tokenizer_loading([&] {
        if (tokenizer_.load(file_, &tokenizer_problem)) format_.load(tokenizer_, &tokenizer_problem);
    });
    const bool model_is_ready = open_model(settings, problem);
    tokenizer_loading.join();
    if (!model_is_ready) return false;
    if (!tokenizer_problem.empty()) {
        *problem = tokenizer_problem;
        return false;
    }
    start_chat({}, recommended_sampling());
    return true;
}

bool ChatEngine::open_model(const EngineSettings& settings, std::string* problem) {
    if (!model_.load(file_, settings.context_tokens, problem)) return false;
    pool_ = std::make_unique<WorkerPool>(fastest_cores(settings.threads));
    if (settings.output_candidates > 0) model_.shortlist_output_rows(settings.output_candidates, *pool_);
    if (settings.gpu && !model_.move_layers_to_gpu(*pool_, problem)) return false;
    drafts_ = !settings.drafter_path.empty();
    if (drafts_) {
        if (!drafter_file_.open(settings.drafter_path)) {
            *problem = "cannot read " + settings.drafter_path;
            return false;
        }
        return drafter_.load(drafter_file_, problem);
    }
    return true;
}

SamplingSettings ChatEngine::recommended_sampling() const {
    SamplingSettings sampling;
    sampling.temperature = static_cast<float>(file_.number("general.sampling.temp", 1.0));
    sampling.top_k = static_cast<uint32_t>(file_.number("general.sampling.top_k", 64));
    sampling.top_p = static_cast<float>(file_.number("general.sampling.top_p", 0.95));
    return sampling;
}

void ChatEngine::start_chat(std::string_view system_message, const SamplingSettings& sampling) {
    model_.forget_last(model_.position());
    sampler_ = std::make_unique<Sampler>(sampling);
    DraftSettings drafts;
    drafts.least_chance = model_.draft_chance_worth_reading();
    generator_ = std::make_unique<TextGenerator>(model_, drafts_ ? &drafter_ : nullptr, drafts, *sampler_, *pool_);
    unread_.clear();
    format_.start(system_message, unread_);
}

uint32_t ChatEngine::context_tokens_left() const {
    const uint32_t used = model_.position() + static_cast<uint32_t>(unread_.size()) + tokens_reserved_for_drafts();
    return used < context_tokens_ ? context_tokens_ - used : 0;
}

bool ChatEngine::answer(std::string_view question, uint32_t longest_answer,
                        const std::function<bool(std::string_view)>& wants_more_after_text, AnswerReport* report,
                        std::string* problem) {
    std::vector<uint32_t> asked;
    format_.ask(question, asked);
    if (asked.size() >= context_tokens_left()) {
        *problem = "conversation does not fit in the context";
        return false;
    }
    unread_.insert(unread_.end(), asked.begin(), asked.end());
    report->read_tokens = static_cast<uint32_t>(unread_.size());

    const auto asked_at = Clock::now();
    generator_->read(unread_);
    unread_.clear();
    Clock::time_point first_token_at;
    uint32_t last_token = 0;
    bool thinking = false;
    std::string text;
    generator_->generate(
        [&](uint32_t, uint32_t token) {
            if (report->written_tokens++ == 0) first_token_at = Clock::now();
            last_token = token;
            if (format_.ends_answer(token) || model_.has_failed()) return false;
            if (format_.starts_thoughts(token)) thinking = true;
            if (!thinking) text += tokenizer_.decode(token);
            if (format_.ends_thoughts(token)) thinking = false;
            const size_t ready = length_of_whole_characters(text);
            const bool wants_more = ready == 0 || wants_more_after_text(std::string_view(text).substr(0, ready));
            text.erase(0, ready);
            return wants_more && report->written_tokens < longest_answer && context_tokens_left() > 1;
        },
        [](uint32_t, const std::vector<DraftedToken>&) {});
    report->reading_seconds = seconds_between(asked_at, first_token_at);
    report->writing_seconds = seconds_between(first_token_at, Clock::now());
    format_.close_answer(last_token, unread_);
    if (model_.has_failed()) {
        *problem = "GPU stopped responding";
        return false;
    }
    return true;
}

}
