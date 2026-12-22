#include "cpu_clusters.hpp"
#include "drafter.hpp"
#include "gemma4.hpp"
#include "gguf_file.hpp"
#include "sampler.hpp"
#include "text_generator.hpp"
#include "tokenizer.hpp"
#include "worker_pool.hpp"

#include <algorithm>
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
    std::string drafter_path;
    uint32_t draft_tokens = 7;
    float draft_chance = -1.0f;
    uint32_t prefill_batch = g4::kMostPromptTokensAtOnce;
    std::vector<uint32_t> prompt = {2};
    uint32_t prefill_tokens = 0;
    uint32_t generate = 32;
    uint32_t context = 1024;
    uint32_t threads = 0;
    std::vector<uint32_t> cores;
    uint32_t output_candidates = 0;
    uint32_t tile_kilobytes = 64;
    bool show_shortlist_ranks = false;
    bool show_text = false;
    bool gpu = false;
    bool show_leads = false;
    bool show_drafts = false;
};

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

std::vector<uint32_t> number_list(const char* text) {
    std::vector<uint32_t> numbers;
    char* rest = nullptr;
    for (const char* cursor = text; *cursor; cursor = *rest ? rest + 1 : rest) {
        numbers.push_back(static_cast<uint32_t>(std::strtoul(cursor, &rest, 10)));
        if (rest == cursor) break;
    }
    return numbers;
}

Options parse(int argc, char** argv) {
    Options options;
    for (int index = 1; index < argc; ++index) {
        const std::string flag = argv[index];
        if (flag == "--gpu") {
            options.gpu = true;
            continue;
        }
        if (flag == "--show-text") {
            options.show_text = true;
            continue;
        }
        if (flag == "--show-shortlist-ranks") {
            options.show_shortlist_ranks = true;
            continue;
        }
        if (flag == "--show-drafts") {
            options.show_drafts = true;
            continue;
        }
        if (flag == "--show-leads") {
            options.show_leads = true;
            continue;
        }
        const char* value = index + 1 < argc ? argv[++index] : "";
        if (flag == "--model") options.model_path = value;
        else if (flag == "--drafter") options.drafter_path = value;
        else if (flag == "--draft-tokens") options.draft_tokens = std::atoi(value);
        else if (flag == "--draft-chance") options.draft_chance = std::strtof(value, nullptr);
        else if (flag == "--prefill-batch") options.prefill_batch = std::atoi(value);
        else if (flag == "--tokens") options.prompt = number_list(value);
        else if (flag == "--prefill-tokens") options.prefill_tokens = std::atoi(value);
        else if (flag == "--generate") options.generate = std::atoi(value);
        else if (flag == "--context") options.context = std::atoi(value);
        else if (flag == "--threads") options.threads = std::atoi(value);
        else if (flag == "--cores") options.cores = number_list(value);
        else if (flag == "--output-candidates") options.output_candidates = std::atoi(value);
        else if (flag == "--tile-kilobytes") options.tile_kilobytes = std::atoi(value);
        else {
            std::fprintf(stderr, "unknown flag %s\n", flag.c_str());
            std::exit(2);
        }
    }
    if (options.model_path.empty() || options.prompt.empty()) {
        std::fprintf(stderr, "usage: g4_run --model FILE [--drafter FILE] [--tokens 2,105,...] [--generate N]\n");
        std::exit(2);
    }
    options.prefill_batch = std::clamp(options.prefill_batch, 1u, g4::kMostPromptTokensAtOnce);
    options.draft_tokens = std::min(options.draft_tokens, g4::kMostTokensAtOnce - 1);
    const size_t written_tokens = options.prompt.size();
    while (written_tokens > 1 && options.prompt.size() < options.prefill_tokens) {
        options.prompt.push_back(options.prompt[1 + (options.prompt.size() - 1) % (written_tokens - 1)]);
    }
    return options;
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
    Options options = parse(argc, argv);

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
    if (options.prompt.size() + options.generate + options.draft_tokens > options.context) {
        std::fprintf(stderr, "prompt and generation do not fit in a context of %u tokens\n", options.context);
        return 1;
    }

    g4::GgufFile drafter_file;
    g4::Drafter drafter;
    const bool drafts = !options.drafter_path.empty() && options.draft_tokens > 0;
    if (drafts && (!drafter_file.open(options.drafter_path) || !drafter.load(drafter_file, &problem))) {
        std::fprintf(stderr, "cannot load drafter: %s\n", problem.c_str());
        return 1;
    }

    const std::vector<int> cores = options.cores.empty() ? g4::fastest_cores(options.threads)
                                                         : std::vector<int>(options.cores.begin(), options.cores.end());
    g4::WorkerPool pool(cores);

    model.read_weights_in_tiles_of(options.tile_kilobytes * 1024);
    if (options.output_candidates > 0) model.shortlist_output_rows(options.output_candidates, pool);

    if (options.gpu && !model.move_layers_to_gpu(pool, &problem)) {
        std::fprintf(stderr, "cannot use GPU: %s\n", problem.c_str());
        return 1;
    }
    if (options.draft_chance < 0) options.draft_chance = model.draft_chance_worth_reading();

    const std::pair<const char*, g4::Phase> phases[] = {
        {"layer_inputs", g4::Phase::LayerInputs},       {"attention_weights", g4::Phase::AttentionWeights},
        {"attention", g4::Phase::Attention},            {"feed_forward", g4::Phase::FeedForward},
        {"layer_embedding", g4::Phase::LayerEmbedding}, {"output", g4::Phase::Output},
    };
    const auto print_phases = [&](double share) {
        for (const auto& [name, phase] : phases) std::printf("\"%s\":%.2f,", name, model.seconds_in(phase) * 1000 / share);
    };

    g4::Sampler greedy{g4::SamplingSettings{}};
    std::vector<uint32_t> known_tokens;
    g4::TextGenerator generator(model, drafts ? &drafter : nullptr, {options.draft_tokens, options.draft_chance}, greedy, pool, known_tokens);
    const auto prefill_started = Clock::now();
    model.read_prompt_in_batches_of(options.prefill_batch);
    generator.read(options.prompt);
    const double prefill_seconds = seconds_since(prefill_started);

    std::vector<uint32_t> generated;
    std::printf("{\"prefill_ms_per_token\":{");
    print_phases(options.prompt.size());
    std::printf("\"all\":%.2f},", prefill_seconds * 1000 / options.prompt.size());
    model.forget_phase_times();
    const auto decode_started = Clock::now();
    generator.generate(
        [&](uint32_t index, uint32_t token) {
            if (options.show_shortlist_ranks) std::fprintf(stderr, "%u ", model.rank_in_output_shortlist(index, token));
            if (options.show_leads) {
                const g4::NextToken& next = model.next_after(index, pool);
                std::fprintf(stderr, "%zu:%u:%.3f ", generated.size(), token, next.logit - next.runner_up_logit);
            }
            generated.push_back(token);
            return generated.size() < options.generate;
        },
        [&](uint32_t accepted, const std::vector<g4::DraftedToken>& drafted) {
            if (!options.show_drafts) return;
            std::fprintf(stderr, "draft %u", accepted);
            for (const g4::DraftedToken& guess : drafted) std::fprintf(stderr, " %.4f", guess.chance_all_accepted);
            std::fprintf(stderr, "\n");
        });
    if (model.has_failed()) {
        std::fprintf(stderr, "GPU stopped responding\n");
        return 1;
    }
    const double decode_seconds = seconds_since(decode_started);

    const double prefill_rate = options.prompt.size() / prefill_seconds;
    const double decode_rate = (generated.size() - 1) / decode_seconds;
    uint32_t pass_count = 0;
    for (uint32_t passes : generator.passes_by_accepted()) pass_count += passes;
    const double gigabytes_per_pass = static_cast<double>(model.weight_bytes_read_per_pass()) / 1e9;

    std::printf("\"engine\":\"g4\",\"threads\":%zu,\"prefill_tokens\":%zu,\"prefill_tok_per_s\":%.2f,"
                "\"decode_tokens\":%u,\"decode_tok_per_s\":%.2f,\"output_candidates\":%u,\"tile_kb\":%u,\"weights_gb_per_pass\":%.3f,"
                "\"decode_gb_per_s\":%.2f,\"rss_mb\":%ld,",
                pool.thread_count(), options.prompt.size(), prefill_rate, static_cast<uint32_t>(generated.size()), decode_rate,
                options.output_candidates, options.tile_kilobytes, gigabytes_per_pass, gigabytes_per_pass * pass_count / decode_seconds, resident_megabytes());

    std::printf("\"passes\":%u,\"drafted\":%u,\"passes_by_accepted\":[", pass_count, generator.drafted_count());
    for (uint32_t accepted = 0; accepted <= generator.most_drafted_tokens(); ++accepted) {
        std::printf("%s%u", accepted ? "," : "", generator.passes_by_accepted()[accepted]);
    }
    std::printf("],");
    std::printf("\"ms_per_pass\":{");
    print_phases(pass_count);
    std::printf("\"draft\":%.2f,", generator.draft_seconds() * 1000 / pass_count);
    std::printf("\"all\":%.2f},\"generated\":[", decode_seconds * 1000 / pass_count);
    for (size_t index = 0; index < generated.size(); ++index) {
        std::printf("%s%u", index ? "," : "", generated[index]);
    }
    std::printf("]}\n");

    if (options.show_text) {
        g4::Tokenizer tokenizer;
        if (!tokenizer.load(file, &problem)) {
            std::fprintf(stderr, "cannot show text: %s\n", problem.c_str());
            return 1;
        }
        for (uint32_t token : generated) std::printf("%s", tokenizer.decode(token).c_str());
        std::printf("\n");
    }
    return 0;
}
