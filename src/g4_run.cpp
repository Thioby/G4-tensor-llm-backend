#include "cpu_clusters.hpp"
#include "drafter.hpp"
#include "gemma4.hpp"
#include "gguf_file.hpp"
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

    const std::vector<int> cores = options.cores.empty() ? cores_for(options.threads)
                                                         : std::vector<int>(options.cores.begin(), options.cores.end());
    g4::WorkerPool pool(cores);

    model.read_weights_in_tiles_of(options.tile_kilobytes * 1024);
    if (options.output_candidates > 0) model.shortlist_output_rows(options.output_candidates, pool);

    if (options.gpu && !model.move_layers_to_gpu(pool, &problem)) {
        std::fprintf(stderr, "cannot use GPU: %s\n", problem.c_str());
        return 1;
    }
    if (options.draft_chance < 0) options.draft_chance = options.gpu ? 0.35f : 0.55f;
    options.draft_tokens = std::min(options.draft_tokens, model.most_tokens_at_once() - 1);

    const std::pair<const char*, g4::Phase> phases[] = {
        {"layer_inputs", g4::Phase::LayerInputs},       {"attention_weights", g4::Phase::AttentionWeights},
        {"attention", g4::Phase::Attention},            {"feed_forward", g4::Phase::FeedForward},
        {"layer_embedding", g4::Phase::LayerEmbedding}, {"output", g4::Phase::Output},
    };
    const auto print_phases = [&](double share) {
        for (const auto& [name, phase] : phases) std::printf("\"%s\":%.2f,", name, model.seconds_in(phase) * 1000 / share);
    };

    const auto prefill_started = Clock::now();
    const uint32_t remembered = static_cast<uint32_t>(options.prompt.size()) - 1;
    model.read_prompt_in_batches_of(options.prefill_batch);
    model.remember(options.prompt.data(), remembered, pool);
    model.read(&options.prompt.back(), 1, pool);
    const double prefill_seconds = seconds_since(prefill_started);

    std::vector<uint32_t> generated;
    std::vector<g4::DraftedToken> drafted;
    std::vector<uint32_t> batch;
    std::vector<uint32_t> passes_by_accepted(g4::kMostTokensAtOnce, 0);
    uint32_t drafted_count = 0;
    uint32_t last_read = 0;
    double draft_seconds = 0;
    const auto take = [&](uint32_t index) {
        const g4::NextToken& next = model.next_after(index, pool);
        if (options.show_shortlist_ranks) {
            std::fprintf(stderr, "%u ", model.rank_in_output_shortlist(index, next.token));
        }
        if (options.show_leads) {
            std::fprintf(stderr, "%zu:%u:%.3f ", generated.size(), next.token, next.logit - next.runner_up_logit);
        }
        generated.push_back(next.token);
    };
    std::printf("{\"prefill_ms_per_token\":{");
    print_phases(options.prompt.size());
    std::printf("\"all\":%.2f},", prefill_seconds * 1000 / options.prompt.size());
    model.forget_phase_times();
    const auto decode_started = Clock::now();
    take(0);
    while (generated.size() < options.generate) {
        batch.assign(1, generated.back());
        if (drafts) {
            const auto draft_started = Clock::now();
            drafter.draft(model, generated.back(), model.hidden_after(last_read), options.draft_tokens,
                          options.draft_chance, drafted, pool);
            for (const g4::DraftedToken& guess : drafted) batch.push_back(guess.token);
            drafted_count += static_cast<uint32_t>(drafted.size());
            draft_seconds += seconds_since(draft_started);
        }
        const uint32_t batch_size = static_cast<uint32_t>(batch.size());
        model.read(batch.data(), batch_size, pool);
        last_read = 0;
        take(0);
        while (last_read + 1 < batch_size && batch[last_read + 1] == generated.back()) take(++last_read);
        model.forget_last(batch_size - 1 - last_read);
        ++passes_by_accepted[last_read];
        if (options.show_drafts) {
            std::fprintf(stderr, "draft %u", last_read);
            for (const g4::DraftedToken& guess : drafted) std::fprintf(stderr, " %.4f", guess.chance_all_accepted);
            std::fprintf(stderr, "\n");
        }
    }
    const double decode_seconds = seconds_since(decode_started);

    const double prefill_rate = options.prompt.size() / prefill_seconds;
    const double decode_rate = (generated.size() - 1) / decode_seconds;
    uint32_t pass_count = 0;
    for (uint32_t passes : passes_by_accepted) pass_count += passes;
    const double gigabytes_per_pass = static_cast<double>(model.weight_bytes_read_per_pass()) / 1e9;

    std::printf("\"engine\":\"g4\",\"threads\":%zu,\"prefill_tokens\":%zu,\"prefill_tok_per_s\":%.2f,"
                "\"decode_tokens\":%u,\"decode_tok_per_s\":%.2f,\"output_candidates\":%u,\"tile_kb\":%u,\"weights_gb_per_pass\":%.3f,"
                "\"decode_gb_per_s\":%.2f,\"rss_mb\":%ld,",
                pool.thread_count(), options.prompt.size(), prefill_rate, static_cast<uint32_t>(generated.size()), decode_rate,
                options.output_candidates, options.tile_kilobytes, gigabytes_per_pass, gigabytes_per_pass * pass_count / decode_seconds, resident_megabytes());

    std::printf("\"passes\":%u,\"drafted\":%u,\"passes_by_accepted\":[", pass_count, drafted_count);
    for (uint32_t accepted = 0; accepted <= (drafts ? options.draft_tokens : 0); ++accepted) {
        std::printf("%s%u", accepted ? "," : "", passes_by_accepted[accepted]);
    }
    std::printf("],");
    std::printf("\"ms_per_pass\":{");
    print_phases(pass_count);
    std::printf("\"draft\":%.2f,", draft_seconds * 1000 / pass_count);
    std::printf("\"all\":%.2f},\"generated\":[", decode_seconds * 1000 / pass_count);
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
