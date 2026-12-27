#include "chat_engine.hpp"

#include "cpu_clusters.hpp"

#include <algorithm>
#include <chrono>
#include <numeric>
#include <thread>

namespace g4 {

namespace {

using Clock = std::chrono::steady_clock;

constexpr size_t kMostRememberedStarts = 8;

bool closes_empty_text(std::string_view token) {
    const size_t opening = token.find('"');
    if (opening == std::string_view::npos || opening + 1 == token.size() || token[opening + 1] != '"') return false;
    return token.find_first_not_of(",}\n ", opening + 2) == std::string_view::npos;
}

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
    for (uint32_t token = 0; token < tokenizer_.token_count(); ++token) {
        std::string text = tokenizer_.decode(token);
        text.erase(0, text.find_first_not_of(' '));
        if (text == "\"" || closes_empty_text(text)) opening_quotes_.push_back(token);
    }
    if (!settings.stored_starts_directory.empty()) {
        stored_starts_.open(settings.stored_starts_directory, settings.model_path);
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

void ChatEngine::prepare_generator(const SamplingSettings& sampling) {
    sampler_ = std::make_unique<Sampler>(sampling);
    DraftSettings drafts;
    drafts.least_chance = model_.draft_chance_worth_reading();
    generator_ = std::make_unique<TextGenerator>(model_, drafts_ ? &drafter_ : nullptr, drafts, *sampler_, *pool_,
                                                 known_tokens_);
}

void ChatEngine::start_chat(std::string_view system_message, const SamplingSettings& sampling) {
    model_.forget_last(model_.position());
    known_tokens_.clear();
    prepare_generator(sampling);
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
    report->reading_seconds = seconds_between(asked_at, Clock::now());
    unread_.clear();
    const uint32_t last_token = write_text(longest_answer, wants_more_after_text, report);
    report->writing_seconds = seconds_between(asked_at, Clock::now()) - report->reading_seconds;
    format_.close_answer(last_token, unread_);
    if (model_.has_failed()) {
        *problem = "GPU stopped responding";
        return false;
    }
    return true;
}

uint32_t ChatEngine::write_text(uint32_t longest_answer, const WantsMoreAfterText& wants_more_after_text,
                                AnswerReport* report) {
    uint32_t last_token = 0;
    bool thinking = false;
    std::string text;
    generator_->generate(
        [&](uint32_t, uint32_t token) {
            ++report->written_tokens;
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
        [&](uint32_t, const std::vector<DraftedToken>&) { ++report->passes; });
    return last_token;
}

uint32_t ChatEngine::return_to_known_start_of(const std::vector<uint32_t>& tokens) {
    const auto shared_with = [&](const std::vector<uint32_t>& known, size_t known_count) {
        const size_t most = std::min(known_count, tokens.size() - 1);
        size_t count = 0;
        while (count < most && known[count] == tokens[count]) ++count;
        return static_cast<uint32_t>(count);
    };
    uint32_t reused = shared_with(known_tokens_, std::min<size_t>(known_tokens_.size(), model_.position()));
    const RememberedStart* best = nullptr;
    for (const RememberedStart& start : remembered_starts_) {
        const uint32_t shared = shared_with(start.tokens, start.tokens.size());
        if (shared <= reused) continue;
        reused = shared;
        best = &start;
    }
    if (best) {
        model_.restore_memory(best->memory, reused);
    } else {
        model_.forget_last(model_.position() - reused);
    }
    known_tokens_.assign(tokens.begin(), tokens.begin() + reused);
    return reused;
}

void ChatEngine::remember_start(const std::vector<uint32_t>& tokens, uint32_t token_count) {
    const uint32_t already_read = model_.position();
    if (already_read >= token_count) return;
    model_.remember(tokens.data() + already_read, token_count - already_read, *pool_);
    known_tokens_.assign(tokens.begin(), tokens.begin() + token_count);
    if (remembered_starts_.size() == kMostRememberedStarts) remembered_starts_.erase(remembered_starts_.begin());
    remembered_starts_.push_back({known_tokens_, {}});
    model_.save_memory(remembered_starts_.back().memory);
}

uint32_t ChatEngine::return_to_stored_start_of(const std::vector<uint32_t>& tokens, uint32_t system_tokens,
                                               std::string_view stored_prompt_start) {
    if (!stored_starts_.is_open() || stored_prompt_start.empty()) return 0;
    std::vector<uint32_t> start(tokens.begin(), tokens.begin() + system_tokens);
    format_.ask(stored_prompt_start, start);
    start.erase(std::mismatch(start.begin(), start.end(), tokens.begin(), tokens.end()).first, start.end());
    if (start.size() == tokens.size()) start.pop_back();
    const uint32_t already_read = model_.position();
    if (start.size() <= already_read) return 0;
    const bool recalled = stored_starts_.recall(start, system_tokens, model_);
    if (!recalled) {
        model_.remember(start.data() + already_read, static_cast<uint32_t>(start.size()) - already_read, *pool_);
        if (!model_.has_failed()) stored_starts_.store(start, system_tokens, model_);
    }
    known_tokens_ = std::move(start);
    return recalled ? model_.position() - already_read : 0;
}

void ChatEngine::read_written(std::string& written, std::vector<uint32_t>& unread, AnswerReport* report) {
    tokenizer_.encode(written, unread);
    written.clear();
    generator_->read(unread);
    unread.clear();
    ++report->passes;
}

std::string ChatEngine::choose(const std::vector<std::string>& choices, std::string& written,
                               std::vector<uint32_t>& unread, AnswerReport* report) {
    std::vector<std::vector<uint32_t>> spelled(choices.size());
    for (size_t index = 0; index < choices.size(); ++index) {
        tokenizer_.encode(written + " \"" + choices[index] + "\"", spelled[index]);
    }
    std::vector<size_t> possible(choices.size());
    std::iota(possible.begin(), possible.end(), 0);
    size_t already_read = 0;
    for (size_t place = 0; possible.size() > 1 && place < spelled[possible[0]].size(); ++place) {
        std::vector<uint32_t> options;
        for (size_t choice : possible) {
            const uint32_t token = spelled[choice][place];
            if (std::find(options.begin(), options.end(), token) == options.end()) options.push_back(token);
        }
        uint32_t chosen = options[0];
        if (options.size() > 1) {
            const std::vector<uint32_t>& shared = spelled[possible[0]];
            unread.insert(unread.end(), shared.begin() + already_read, shared.begin() + place);
            already_read = place;
            generator_->read(unread);
            unread.clear();
            ++report->passes;
            ++report->written_tokens;
            for (uint32_t option : options) {
                if (model_.logit_after(0, option) > model_.logit_after(0, chosen)) chosen = option;
            }
        }
        std::erase_if(possible, [&](size_t choice) { return spelled[choice][place] != chosen; });
    }
    written.clear();
    const std::vector<uint32_t>& chosen = spelled[possible[0]];
    for (size_t place = already_read; place < chosen.size(); ++place) written += tokenizer_.decode(chosen[place]);
    return choices[possible[0]];
}

std::string ChatEngine::write_quoted(uint32_t longest_answer, std::string& written, std::vector<uint32_t>& unread,
                                     AnswerReport* report) {
    read_written(written, unread, report);
    const auto likelier = [&](uint32_t left, uint32_t right) {
        return model_.logit_after(0, left) < model_.logit_after(0, right);
    };
    const uint32_t opening = *std::max_element(opening_quotes_.begin(), opening_quotes_.end(), likelier);
    ++report->written_tokens;
    if (closes_empty_text(tokenizer_.decode(opening))) {
        written = " \"\"";
        return {};
    }
    unread.push_back(opening);
    read_written(written, unread, report);
    std::string text;
    size_t checked = 0;
    size_t already_read = 0;
    bool escaped = false;
    generator_->generate(
        [&](uint32_t, uint32_t token) {
            ++report->written_tokens;
            if (format_.ends_answer(token) || model_.has_failed()) return false;
            already_read = text.size();
            text += tokenizer_.decode(token);
            for (; checked < text.size(); ++checked) {
                if (text[checked] == '"' && !escaped) {
                    text.resize(checked);
                    return false;
                }
                escaped = text[checked] == '\\' && !escaped;
            }
            return report->written_tokens < longest_answer && context_tokens_left() > 1;
        },
        [&](uint32_t, const std::vector<DraftedToken>&) { ++report->passes; });
    if (escaped) text.pop_back();
    written = text.substr(std::min(already_read, text.size())) + "\"";
    return text;
}

void ChatEngine::write_json(const Request& request, std::vector<uint32_t>& unread,
                            const WantsMoreAfterText& wants_more_after_text, AnswerReport* report) {
    std::string json;
    std::string written = "```json\n{";
    for (const JsonField& field : request.json_fields) {
        written += (json.empty() ? "\n  \"" : ",\n  \"") + field.name + "\":";
        json += (json.empty() ? "{\"" : ",\"") + field.name + "\":\"";
        json += field.choices.empty() ? write_quoted(request.longest_answer, written, unread, report)
                                      : choose(field.choices, written, unread, report);
        json += "\"";
    }
    wants_more_after_text(json + "}");
}

void ChatEngine::learn_start(std::string_view system_message) {
    std::vector<uint32_t> tokens;
    format_.start(system_message, tokens);
    const bool already_learned = std::any_of(remembered_starts_.begin(), remembered_starts_.end(),
                                             [&](const RememberedStart& start) { return start.tokens == tokens; });
    if (already_learned || tokens.size() >= context_tokens_) return;
    unread_.clear();
    return_to_known_start_of(tokens);
    remember_start(tokens, static_cast<uint32_t>(tokens.size()));
}

bool ChatEngine::answer_once(const Request& request, const WantsMoreAfterText& wants_more_after_text,
                             AnswerReport* report, std::string* problem) {
    std::vector<uint32_t> tokens;
    format_.start(request.system_message, tokens);
    const uint32_t start_tokens = static_cast<uint32_t>(tokens.size());
    format_.ask(request.prompt, tokens);
    if (tokens.size() + request.longest_answer + tokens_reserved_for_drafts() > context_tokens_) {
        *problem = "request does not fit in the context";
        return false;
    }
    const auto asked_at = Clock::now();
    unread_.clear();
    prepare_generator(request.sampling);
    report->read_tokens = static_cast<uint32_t>(tokens.size());
    report->reused_tokens = return_to_known_start_of(tokens);
    remember_start(tokens, start_tokens);
    report->reused_tokens += return_to_stored_start_of(tokens, start_tokens, request.stored_prompt_start);
    std::vector<uint32_t> unread(tokens.begin() + model_.position(), tokens.end());
    if (!request.json_fields.empty()) {
        write_json(request, unread, wants_more_after_text, report);
        report->reading_seconds = seconds_between(asked_at, Clock::now());
    } else {
        generator_->read(unread);
        ++report->passes;
        report->reading_seconds = seconds_between(asked_at, Clock::now());
        write_text(request.longest_answer, wants_more_after_text, report);
        report->writing_seconds = seconds_between(asked_at, Clock::now()) - report->reading_seconds;
    }
    if (model_.has_failed()) {
        *problem = "GPU stopped responding";
        return false;
    }
    return true;
}

}
