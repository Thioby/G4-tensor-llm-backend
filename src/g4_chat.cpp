#include "chat_format.hpp"
#include "cpu_clusters.hpp"
#include "drafter.hpp"
#include "gemma4.hpp"
#include "gguf_file.hpp"
#include "sampler.hpp"
#include "text_generator.hpp"
#include "tokenizer.hpp"
#include "worker_pool.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

struct Options {
    std::string model_path;
    std::string drafter_path;
    std::string system_message;
    std::vector<std::string> questions;
    uint32_t context = 4096;
    uint32_t longest_answer = 1024;
    uint32_t threads = 4;
    uint32_t output_candidates = 4096;
    float temperature = -1;
    int top_k = -1;
    float top_p = -1;
    uint64_t seed = std::random_device{}();
    bool gpu = true;
    bool show_speed = false;
    bool show_tokens = false;
};

Options parse(int argc, char** argv) {
    Options options;
    for (int index = 1; index < argc; ++index) {
        const std::string flag = argv[index];
        if (flag == "--cpu") {
            options.gpu = false;
            continue;
        }
        if (flag == "--show-speed") {
            options.show_speed = true;
            continue;
        }
        if (flag == "--show-tokens") {
            options.show_tokens = true;
            continue;
        }
        const char* value = index + 1 < argc ? argv[++index] : "";
        if (flag == "--model") options.model_path = value;
        else if (flag == "--drafter") options.drafter_path = value;
        else if (flag == "--system") options.system_message = value;
        else if (flag == "--ask") options.questions.push_back(value);
        else if (flag == "--context") options.context = std::atoi(value);
        else if (flag == "--longest-answer") options.longest_answer = std::atoi(value);
        else if (flag == "--threads") options.threads = std::atoi(value);
        else if (flag == "--output-candidates") options.output_candidates = std::atoi(value);
        else if (flag == "--temperature") options.temperature = std::strtof(value, nullptr);
        else if (flag == "--top-k") options.top_k = std::atoi(value);
        else if (flag == "--top-p") options.top_p = std::strtof(value, nullptr);
        else if (flag == "--seed") options.seed = std::strtoull(value, nullptr, 10);
        else {
            std::fprintf(stderr, "unknown flag %s\n", flag.c_str());
            std::exit(2);
        }
    }
    if (options.model_path.empty()) {
        std::fprintf(stderr, "usage: g4_chat --model FILE [--drafter FILE] [--system TEXT] [--ask TEXT]...\n");
        std::exit(2);
    }
    return options;
}

g4::SamplingSettings sampling_for(const Options& options, const g4::GgufFile& file) {
    g4::SamplingSettings settings;
    settings.temperature = options.temperature >= 0 ? options.temperature
                                                    : static_cast<float>(file.number("general.sampling.temp", 1.0));
    settings.top_k = options.top_k > 0 ? options.top_k : static_cast<uint32_t>(file.number("general.sampling.top_k", 64));
    settings.top_p = options.top_p > 0 ? options.top_p : static_cast<float>(file.number("general.sampling.top_p", 0.95));
    settings.seed = options.seed;
    return settings;
}

int fail(const char* what, const std::string& problem) {
    std::fprintf(stderr, "%s: %s\n", what, problem.c_str());
    return 1;
}

double seconds_between(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double>(end - start).count();
}

bool next_question(const Options& options, size_t asked, std::string& question) {
    if (!options.questions.empty()) {
        if (asked == options.questions.size()) return false;
        question = options.questions[asked];
        return true;
    }
    std::fprintf(stderr, "\n> ");
    return static_cast<bool>(std::getline(std::cin, question));
}

}

int main(int argc, char** argv) {
    const Options options = parse(argc, argv);
    std::string problem;
    g4::GgufFile file;
    if (!file.open(options.model_path)) return fail("cannot read model", options.model_path);
    g4::Tokenizer tokenizer;
    g4::ChatFormat format;
    if (!tokenizer.load(file, &problem) || !format.load(tokenizer, &problem)) return fail("cannot load tokenizer", problem);

    g4::Gemma4 model;
    if (!model.load(file, options.context, &problem)) return fail("cannot load model", problem);
    g4::WorkerPool pool(g4::fastest_cores(options.threads));
    if (options.output_candidates > 0) model.shortlist_output_rows(options.output_candidates, pool);
    if (options.gpu && !model.move_layers_to_gpu(pool, &problem)) return fail("cannot use GPU", problem);

    g4::GgufFile drafter_file;
    g4::Drafter drafter;
    const bool drafts = !options.drafter_path.empty();
    if (drafts && (!drafter_file.open(options.drafter_path) || !drafter.load(drafter_file, &problem))) {
        return fail("cannot load drafter", problem);
    }

    g4::Sampler sampler(sampling_for(options, file));
    g4::DraftSettings draft_settings;
    draft_settings.least_chance = model.draft_chance_worth_reading();
    g4::TextGenerator generator(model, drafts ? &drafter : nullptr, draft_settings, sampler, pool);

    std::vector<uint32_t> unread;
    format.start(options.system_message, unread);
    std::string question;
    for (size_t asked = 0; next_question(options, asked, question); ++asked) {
        if (question.find_first_not_of(" \t\r\n") == std::string::npos) continue;
        format.ask(question, unread);
        const uint32_t room_for_drafts = generator.most_drafted_tokens() + 1;
        if (model.position() + unread.size() + room_for_drafts >= options.context) {
            return fail("cannot continue", "conversation fills the whole context");
        }
        if (options.show_tokens) {
            for (uint32_t token : unread) std::fprintf(stderr, "%u ", token);
            std::fprintf(stderr, "\n");
        }

        const auto asked_at = Clock::now();
        generator.read(unread);
        Clock::time_point first_token_at;
        uint32_t answer_tokens = 0;
        uint32_t last_token = 0;
        bool thinking = false;
        generator.generate(
            [&](uint32_t, uint32_t token) {
                if (answer_tokens++ == 0) first_token_at = Clock::now();
                last_token = token;
                if (format.ends_answer(token)) return false;
                if (format.starts_thoughts(token)) thinking = true;
                if (!thinking) {
                    const std::string text = tokenizer.decode(token);
                    std::fwrite(text.data(), 1, text.size(), stdout);
                    std::fflush(stdout);
                }
                if (format.ends_thoughts(token)) thinking = false;
                return answer_tokens < options.longest_answer && model.position() + room_for_drafts < options.context;
            },
            [](uint32_t, const std::vector<g4::DraftedToken>&) {});
        std::printf("\n");
        std::fflush(stdout);
        if (options.show_speed) {
            const double reading = seconds_between(asked_at, first_token_at);
            std::fprintf(stderr, "[%zu tokens read in %.2f s, %u written at %.1f tok/s]\n", unread.size(), reading,
                         answer_tokens, (answer_tokens - 1) / seconds_between(first_token_at, Clock::now()));
        }
        unread.clear();
        format.close_answer(last_token, unread);
    }
    return 0;
}
