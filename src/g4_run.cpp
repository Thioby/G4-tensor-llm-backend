#include "cpu_clusters.hpp"
#include "gemma4.hpp"
#include "gguf_file.hpp"
#include "worker_pool.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

struct Options {
    std::string model_path;
    std::vector<uint32_t> prompt = {2};
    uint32_t prefill_tokens = 0;
    uint32_t generate = 32;
    uint32_t context = 1024;
    uint32_t threads = 0;
    uint32_t output_candidates = 0;
    uint32_t tile_kilobytes = 64;
    bool show_shortlist_ranks = false;
    bool show_text = false;
    bool show_leads = false;
};

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

std::vector<uint32_t> token_list(const char* text) {
    std::vector<uint32_t> tokens;
    char* rest = nullptr;
    for (const char* cursor = text; *cursor; cursor = *rest ? rest + 1 : rest) {
        tokens.push_back(static_cast<uint32_t>(std::strtoul(cursor, &rest, 10)));
        if (rest == cursor) break;
    }
    return tokens;
}

Options parse(int argc, char** argv) {
    Options options;
    for (int index = 1; index < argc; ++index) {
        const std::string flag = argv[index];
        if (flag == "--show-text") {
            options.show_text = true;
            continue;
        }
        if (flag == "--show-shortlist-ranks") {
            options.show_shortlist_ranks = true;
            continue;
        }
        if (flag == "--show-leads") {
            options.show_leads = true;
            continue;
        }
        const char* value = index + 1 < argc ? argv[++index] : "";
        if (flag == "--model") options.model_path = value;
        else if (flag == "--tokens") options.prompt = token_list(value);
        else if (flag == "--prefill-tokens") options.prefill_tokens = std::atoi(value);
        else if (flag == "--generate") options.generate = std::atoi(value);
        else if (flag == "--context") options.context = std::atoi(value);
        else if (flag == "--threads") options.threads = std::atoi(value);
        else if (flag == "--output-candidates") options.output_candidates = std::atoi(value);
        else if (flag == "--tile-kilobytes") options.tile_kilobytes = std::atoi(value);
        else {
            std::fprintf(stderr, "unknown flag %s\n", flag.c_str());
            std::exit(2);
        }
    }
    if (options.model_path.empty() || options.prompt.empty()) {
        std::fprintf(stderr, "usage: g4_run --model FILE [--tokens 2,105,...] [--generate N]\n");
        std::exit(2);
    }
    const size_t written_tokens = options.prompt.size();
    while (written_tokens > 1 && options.prompt.size() < options.prefill_tokens) {
        options.prompt.push_back(options.prompt[1 + (options.prompt.size() - 1) % (written_tokens - 1)]);
    }
    return options;
}

std::vector<int> cores_for(uint32_t wanted_threads) {
    std::vector<int> cores;
    const auto clusters = g4::clusters_fastest_first();
    for (size_t cluster = 0; cluster < clusters.size() && cluster < 2; ++cluster) {
        cores.insert(cores.end(), clusters[cluster].cores.begin(), clusters[cluster].cores.end());
    }
    if (cores.empty()) cores.assign(wanted_threads ? wanted_threads : 4, 0);
    if (wanted_threads && wanted_threads < cores.size()) cores.resize(wanted_threads);
    return cores;
}

long resident_megabytes() {
    FILE* file = std::fopen("/proc/self/status", "r");
    if (!file) return -1;
    char line[256];
    long kilobytes = -1;
    while (std::fgets(line, sizeof(line), file)) {
        if (std::strncmp(line, "VmRSS:", 6) == 0) kilobytes = std::strtol(line + 6, nullptr, 10);
    }
    std::fclose(file);
    return kilobytes / 1024;
}

}

int main(int argc, char** argv) {
    const Options options = parse(argc, argv);

    g4::GgufFile file;
    if (!file.open(options.model_path)) {
        std::fprintf(stderr, "cannot read %s as GGUF\n", options.model_path.c_str());
        return 1;
    }
    g4::Gemma4 model;
    std::string problem;
    if (!model.load(file, options.context, &problem)) {
        std::fprintf(stderr, "cannot load model: %s\n", problem.c_str());
        return 1;
    }
    if (options.prompt.size() + options.generate > options.context) {
        std::fprintf(stderr, "prompt and generation do not fit in a context of %u tokens\n", options.context);
        return 1;
    }

    const std::vector<int> cores = cores_for(options.threads);
    g4::WorkerPool pool(cores);

    model.read_weights_in_tiles_of(options.tile_kilobytes * 1024);
    if (options.output_candidates > 0) model.shortlist_output_rows(options.output_candidates, pool);

    const auto prefill_started = Clock::now();
    for (size_t index = 0; index + 1 < options.prompt.size(); ++index) model.remember(options.prompt[index], pool);
    model.logits_after(options.prompt.back(), pool);
    const double prefill_seconds = seconds_since(prefill_started);

    std::vector<uint32_t> generated;
    generated.reserve(options.generate);
    model.forget_phase_times();
    const auto decode_started = Clock::now();
    for (uint32_t step = 0; step < options.generate; ++step) {
        const uint32_t next = model.most_likely_token();
        generated.push_back(next);
        if (options.show_shortlist_ranks) std::fprintf(stderr, "%u ", model.rank_in_output_shortlist(next, pool));
        if (options.show_leads) std::fprintf(stderr, "%u:%u:%.3f ", step, next, model.lead_of_most_likely_token());
        if (step + 1 < options.generate) model.logits_after(next, pool);
    }
    const double decode_seconds = seconds_since(decode_started);

    const double prefill_rate = options.prompt.size() / prefill_seconds;
    const double decode_rate = options.generate > 1 ? (options.generate - 1) / decode_seconds : 0;
    const double gigabytes_per_token = static_cast<double>(model.weight_bytes_read_per_token()) / 1e9;

    std::printf("{\"engine\":\"g4\",\"threads\":%zu,\"prefill_tokens\":%zu,\"prefill_tok_per_s\":%.2f,"
                "\"decode_tokens\":%u,\"decode_tok_per_s\":%.2f,\"output_candidates\":%u,\"tile_kb\":%u,\"weights_gb_per_token\":%.3f,"
                "\"decode_gb_per_s\":%.2f,\"rss_mb\":%ld,",
                pool.thread_count(), options.prompt.size(), prefill_rate, options.generate, decode_rate,
                options.output_candidates, options.tile_kilobytes, gigabytes_per_token, gigabytes_per_token * decode_rate, resident_megabytes());

    const std::pair<const char*, g4::Phase> phases[] = {
        {"layer_inputs", g4::Phase::LayerInputs},       {"attention_weights", g4::Phase::AttentionWeights},
        {"attention", g4::Phase::Attention},            {"feed_forward", g4::Phase::FeedForward},
        {"layer_embedding", g4::Phase::LayerEmbedding}, {"output", g4::Phase::Output},
    };
    const double decoded_steps = options.generate > 1 ? options.generate - 1 : 1;
    std::printf("\"ms_per_token\":{");
    for (const auto& [name, phase] : phases) {
        std::printf("\"%s\":%.2f,", name, model.seconds_in(phase) * 1000 / decoded_steps);
    }
    std::printf("\"all\":%.2f},\"generated\":[", decode_seconds * 1000 / decoded_steps);
    for (size_t index = 0; index < generated.size(); ++index) {
        std::printf("%s%u", index ? "," : "", generated[index]);
    }
    std::printf("]}\n");

    if (options.show_text) {
        for (uint32_t token : generated) {
            const std::string_view text = file.token_text(token);
            std::fwrite(text.data(), 1, text.size(), stdout);
        }
        std::printf("\n");
    }
    return 0;
}
