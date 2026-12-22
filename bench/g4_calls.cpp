#include "chat_engine.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <set>
#include <sstream>
#include <string>

namespace {

std::string contents_of(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(file), {}};
}

std::vector<g4::JsonField> fields_in(const std::string& description) {
    std::vector<g4::JsonField> fields;
    std::istringstream lines(description);
    for (std::string line; std::getline(lines, line);) {
        std::istringstream words(line);
        g4::JsonField field;
        words >> field.name;
        for (std::string choice; words >> choice;) field.choices.push_back(choice);
        fields.push_back(field);
    }
    return fields;
}

std::string as_json(const std::string& text) {
    std::string result = "\"";
    for (const char character : text) {
        if (character == '"' || character == '\\') result += '\\';
        if (character == '\n') result += "\\n";
        else result += character;
    }
    return result + "\"";
}

}

int main(int argc, char** argv) {
    if (argc < 6) {
        std::fprintf(stderr, "usage: g4_calls MODEL DRAFTER LEARN_STARTS CALLS_DIR CALL...\n");
        return 2;
    }
    g4::ChatEngine engine;
    std::string problem;
    g4::EngineSettings settings;
    settings.model_path = argv[1];
    settings.drafter_path = argv[2];
    if (!engine.open(settings, &problem)) {
        std::fprintf(stderr, "cannot start: %s\n", problem.c_str());
        return 1;
    }
    if (std::atoi(argv[3]) != 0) {
        std::set<std::string> starts;
        for (int index = 5; index < argc; ++index) {
            starts.insert(contents_of(std::string(argv[4]) + "/" + argv[index] + ".system.txt"));
        }
        const auto started = std::chrono::steady_clock::now();
        for (const std::string& start : starts) engine.learn_start(start);
        std::fprintf(stderr, "learned %zu starts in %.2f s\n", starts.size(),
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count());
    }
    for (int index = 5; index < argc; ++index) {
        const std::string path = std::string(argv[4]) + "/" + argv[index];
        const std::string system = contents_of(path + ".system.txt");
        const std::string message = contents_of(path + ".message.txt");
        g4::Request request;
        request.system_message = system;
        request.prompt = message;
        request.json_fields = fields_in(contents_of(path + ".fields"));
        request.longest_answer = static_cast<uint32_t>(std::atoi(contents_of(path + ".limit").c_str()));
        std::string text;
        g4::AnswerReport report;
        const auto started = std::chrono::steady_clock::now();
        const bool answered = engine.answer_once(
            request, [&](std::string_view part) { text += part; return true; }, &report, &problem);
        const double total = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        if (!answered) {
            std::fprintf(stderr, "%s: %s\n", argv[index], problem.c_str());
            continue;
        }
        std::printf("{\"call\":\"%s\",\"first_token_s\":%.3f,\"total_s\":%.3f,\"read_tokens\":%u,\"reused_tokens\":%u,"
                    "\"written_tokens\":%u,\"passes\":%u,\"text\":%s}\n",
                    argv[index], report.reading_seconds, total, report.read_tokens, report.reused_tokens,
                    report.written_tokens, report.passes, as_json(text).c_str());
        std::fflush(stdout);
    }
    return 0;
}
