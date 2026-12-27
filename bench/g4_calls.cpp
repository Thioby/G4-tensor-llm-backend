#include "chat_engine.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <set>
#include <sstream>
#include <string>

namespace {

std::string contents_of(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(file), {}};
}

struct Call {
    std::string name;
    std::string system;
    std::string message;
    std::string fields;
    uint32_t longest_answer = 0;
    std::string stored_start = {};
};

Call call_in(const std::string& directory, const std::string& name) {
    const std::string path = directory + "/" + name;
    return {name, contents_of(path + ".system.txt"), contents_of(path + ".message.txt"), contents_of(path + ".fields"),
            static_cast<uint32_t>(std::atoi(contents_of(path + ".limit").c_str())), contents_of(path + ".start.txt")};
}

bool read_call(std::istream& input, Call* call) {
    size_t system_size = 0;
    size_t message_size = 0;
    size_t fields_size = 0;
    if (!(input >> call->name >> call->longest_answer >> system_size >> message_size >> fields_size)) return false;
    input.get();
    const auto text_of = [&](size_t size) {
        std::string text(size, '\0');
        input.read(text.data(), static_cast<std::streamsize>(size));
        return text;
    };
    call->system = text_of(system_size);
    call->message = text_of(message_size);
    call->fields = text_of(fields_size);
    return static_cast<bool>(input);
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

void answer(g4::ChatEngine& engine, const Call& call) {
    g4::Request request;
    request.system_message = call.system;
    request.prompt = call.message;
    request.stored_prompt_start = call.stored_start;
    request.json_fields = fields_in(call.fields);
    request.longest_answer = call.longest_answer;
    std::string text;
    std::string problem;
    g4::AnswerReport report;
    const auto started = std::chrono::steady_clock::now();
    const bool answered = engine.answer_once(
        request, [&](std::string_view part) { text += part; return true; }, &report, &problem);
    const double total = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    if (answered) {
        std::printf("{\"call\":\"%s\",\"first_token_s\":%.3f,\"total_s\":%.3f,\"read_tokens\":%u,"
                    "\"reused_tokens\":%u,\"written_tokens\":%u,\"passes\":%u,\"text\":%s}\n",
                    call.name.c_str(), report.reading_seconds, total, report.read_tokens, report.reused_tokens,
                    report.written_tokens, report.passes, as_json(text).c_str());
    } else {
        std::printf("{\"call\":\"%s\",\"problem\":%s}\n", call.name.c_str(), as_json(problem).c_str());
    }
    std::fflush(stdout);
}

}

int main(int argc, char** argv) {
    if (argc != 3 && argc < 6) {
        std::fprintf(stderr, "usage: g4_calls MODEL DRAFTER [LEARN_STARTS CALLS_DIR CALL...]\n");
        return 2;
    }
    g4::ChatEngine engine;
    std::string problem;
    g4::EngineSettings settings;
    settings.model_path = argv[1];
    settings.drafter_path = argv[2];
    if (const char* directory = std::getenv("G4_STORED_STARTS")) settings.stored_starts_directory = directory;
    if (!engine.open(settings, &problem)) {
        std::fprintf(stderr, "cannot start: %s\n", problem.c_str());
        return 1;
    }
    if (argc == 3) {
        std::fprintf(stderr, "ready\n");
        for (Call call; read_call(std::cin, &call);) answer(engine, call);
        return 0;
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
    for (int index = 5; index < argc; ++index) answer(engine, call_in(argv[4], argv[index]));
    return 0;
}
