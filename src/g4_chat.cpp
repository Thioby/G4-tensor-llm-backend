#include "chat_engine.hpp"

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

g4::SamplingSettings sampling_for(const Options& options, g4::SamplingSettings sampling) {
    if (options.temperature >= 0) sampling.temperature = options.temperature;
    if (options.top_k > 0) sampling.top_k = options.top_k;
    if (options.top_p > 0) sampling.top_p = options.top_p;
    sampling.seed = options.seed;
    return sampling;
}

int fail(const char* what, const std::string& problem) {
    std::fprintf(stderr, "%s: %s\n", what, problem.c_str());
    return 1;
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
    g4::ChatEngine engine;
    const auto started = Clock::now();
    if (!engine.open({options.model_path, options.drafter_path, options.context, options.threads,
                      options.output_candidates, options.gpu},
                     &problem)) {
        return fail("cannot start", problem);
    }
    if (options.show_speed) {
        std::fprintf(stderr, "[ready in %.1f s]\n", std::chrono::duration<double>(Clock::now() - started).count());
    }
    engine.start_chat(options.system_message, sampling_for(options, engine.recommended_sampling()));

    std::string question;
    for (size_t asked = 0; next_question(options, asked, question); ++asked) {
        if (question.find_first_not_of(" \t\r\n") == std::string::npos) continue;
        g4::AnswerReport report;
        const auto print = [](std::string_view text) {
            std::fwrite(text.data(), 1, text.size(), stdout);
            std::fflush(stdout);
            return true;
        };
        if (!engine.answer(question, options.longest_answer, print, &report, &problem)) {
            return fail("cannot answer", problem);
        }
        std::printf("\n");
        std::fflush(stdout);
        if (options.show_speed) {
            std::fprintf(stderr, "[%u tokens read in %.2f s, %u written at %.1f tok/s]\n", report.read_tokens,
                         report.reading_seconds, report.written_tokens,
                         (report.written_tokens - 1) / report.writing_seconds);
        }
    }
    return 0;
}
