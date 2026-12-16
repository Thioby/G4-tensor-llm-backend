#include "c/engine.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>

namespace {

using Clock = std::chrono::steady_clock;

struct Options {
    std::string model_path;
    std::string backend = "cpu";
    std::string cache_dir;
    std::string prompt = "Explain in detail how a transformer language model generates text.";
    int threads = 0;
    int max_tokens = 4096;
    int prefill_tokens = 0;
    int decode_tokens = 0;
    int runs = 1;
    double pause_seconds = 0;
};

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

void require_ok(LiteRtLmStatusCode status, const char* step) {
    if (status == kLiteRtLmStatusOk) return;
    const char* message = litert_lm_get_last_error_message();
    std::fprintf(stderr, "%s failed with status %d: %s\n", step, static_cast<int>(status), message ? message : "");
    std::exit(1);
}

long status_kilobytes(const char* field) {
    FILE* file = std::fopen("/proc/self/status", "r");
    if (!file) return -1;
    char line[256];
    long kilobytes = -1;
    const size_t field_length = std::strlen(field);
    while (std::fgets(line, sizeof(line), file)) {
        if (std::strncmp(line, field, field_length) == 0) {
            kilobytes = std::strtol(line + field_length + 1, nullptr, 10);
            break;
        }
    }
    std::fclose(file);
    return kilobytes;
}

Options parse(int argc, char** argv) {
    Options options;
    for (int index = 1; index + 1 < argc; index += 2) {
        const std::string flag = argv[index];
        const char* value = argv[index + 1];
        if (flag == "--model") options.model_path = value;
        else if (flag == "--backend") options.backend = value;
        else if (flag == "--cache-dir") options.cache_dir = value;
        else if (flag == "--prompt") options.prompt = value;
        else if (flag == "--threads") options.threads = std::atoi(value);
        else if (flag == "--max-tokens") options.max_tokens = std::atoi(value);
        else if (flag == "--prefill-tokens") options.prefill_tokens = std::atoi(value);
        else if (flag == "--decode-tokens") options.decode_tokens = std::atoi(value);
        else if (flag == "--runs") options.runs = std::atoi(value);
        else if (flag == "--pause-seconds") options.pause_seconds = std::atof(value);
        else {
            std::fprintf(stderr, "unknown flag %s\n", flag.c_str());
            std::exit(2);
        }
    }
    if (options.model_path.empty()) {
        std::fprintf(stderr, "--model is required\n");
        std::exit(2);
    }
    return options;
}

LiteRtLmEngine* create_engine(const Options& options) {
    LiteRtLmEngineSettings* settings = nullptr;
    require_ok(litert_lm_engine_settings_create(options.model_path.c_str(), options.backend.c_str(), nullptr, nullptr,
                                                &settings),
               "engine_settings_create");
    require_ok(litert_lm_engine_settings_set_max_num_tokens(settings, options.max_tokens), "set_max_num_tokens");
    if (options.threads > 0) {
        require_ok(litert_lm_engine_settings_set_num_threads(settings, options.threads), "set_num_threads");
    }
    if (!options.cache_dir.empty()) {
        require_ok(litert_lm_engine_settings_set_cache_dir(settings, options.cache_dir.c_str()), "set_cache_dir");
    }
    require_ok(litert_lm_engine_settings_enable_benchmark(settings), "enable_benchmark");
    if (options.prefill_tokens > 0) {
        require_ok(litert_lm_engine_settings_set_num_prefill_tokens(settings, options.prefill_tokens),
                   "set_num_prefill_tokens");
    }
    if (options.decode_tokens > 0) {
        require_ok(litert_lm_engine_settings_set_num_decode_tokens(settings, options.decode_tokens),
                   "set_num_decode_tokens");
    }
    LiteRtLmEngine* engine = nullptr;
    require_ok(litert_lm_engine_create(settings, &engine), "engine_create");
    litert_lm_engine_settings_delete(settings);
    return engine;
}

void run_once(LiteRtLmEngine* engine, const Options& options, int run_index, double load_seconds) {
    LiteRtLmSessionConfig* config = nullptr;
    require_ok(litert_lm_session_config_create(&config), "session_config_create");
    LiteRtLmSamplerParams* greedy = nullptr;
    require_ok(litert_lm_sampler_params_create(kLiteRtLmSamplerTypeGreedy, &greedy), "sampler_params_create");
    require_ok(litert_lm_session_config_set_sampler_params(config, greedy), "set_sampler_params");
    if (options.decode_tokens > 0) {
        require_ok(litert_lm_session_config_set_max_output_tokens(config, options.decode_tokens),
                   "set_max_output_tokens");
    }

    LiteRtLmSession* session = nullptr;
    require_ok(litert_lm_engine_create_session(engine, config, &session), "create_session");

    LiteRtLmInputData* prompt = nullptr;
    require_ok(litert_lm_input_data_create(kLiteRtLmInputDataTypeText, options.prompt.data(), options.prompt.size(),
                                           &prompt),
               "input_data_create");
    const LiteRtLmInputData* inputs[] = {prompt};

    const auto started = Clock::now();
    LiteRtLmResponses* responses = nullptr;
    require_ok(litert_lm_session_generate_content(session, inputs, 1, &responses), "generate_content");
    const double wall_seconds = seconds_since(started);

    LiteRtLmBenchmarkInfo* info = nullptr;
    require_ok(litert_lm_session_get_benchmark_info(session, &info), "get_benchmark_info");
    double first_token_seconds = 0;
    double init_seconds = 0;
    size_t prefill_turns = 0;
    size_t decode_turns = 0;
    size_t prefill_token_count = 0;
    size_t decode_token_count = 0;
    double prefill_tokens_per_second = 0;
    double decode_tokens_per_second = 0;
    litert_lm_benchmark_info_get_time_to_first_token(info, &first_token_seconds);
    litert_lm_benchmark_info_get_total_init_time_in_second(info, &init_seconds);
    litert_lm_benchmark_info_get_num_prefill_turns(info, &prefill_turns);
    litert_lm_benchmark_info_get_num_decode_turns(info, &decode_turns);
    if (prefill_turns > 0) {
        litert_lm_benchmark_info_get_prefill_token_count_at(info, prefill_turns - 1, &prefill_token_count);
        litert_lm_benchmark_info_get_prefill_tokens_per_sec_at(info, prefill_turns - 1, &prefill_tokens_per_second);
    }
    if (decode_turns > 0) {
        litert_lm_benchmark_info_get_decode_token_count_at(info, decode_turns - 1, &decode_token_count);
        litert_lm_benchmark_info_get_decode_tokens_per_sec_at(info, decode_turns - 1, &decode_tokens_per_second);
    }

    std::printf(
        "{\"run\":%d,\"backend\":\"%s\",\"threads\":%d,\"load_s\":%.2f,\"engine_init_s\":%.2f,"
        "\"wall_s\":%.2f,\"first_token_s\":%.3f,\"prefill_tokens\":%zu,\"prefill_tok_per_s\":%.2f,"
        "\"decode_tokens\":%zu,\"decode_tok_per_s\":%.2f,\"rss_mb\":%ld,\"peak_rss_mb\":%ld}\n",
        run_index, options.backend.c_str(), options.threads, load_seconds, init_seconds, wall_seconds,
        first_token_seconds, prefill_token_count, prefill_tokens_per_second, decode_token_count,
        decode_tokens_per_second, status_kilobytes("VmRSS") / 1024, status_kilobytes("VmHWM") / 1024);
    std::fflush(stdout);

    litert_lm_benchmark_info_delete(info);
    litert_lm_responses_delete(responses);
    litert_lm_input_data_delete(prompt);
    litert_lm_session_delete(session);
    litert_lm_sampler_params_delete(greedy);
    litert_lm_session_config_delete(config);
}

}

int main(int argc, char** argv) {
    const Options options = parse(argc, argv);
    litert_lm_set_min_log_level(kLiteRtLmLogSeverityError);

    const auto load_started = Clock::now();
    LiteRtLmEngine* engine = create_engine(options);
    const double load_seconds = seconds_since(load_started);

    for (int run = 0; run < options.runs; ++run) {
        run_once(engine, options, run, load_seconds);
        if (options.pause_seconds > 0 && run + 1 < options.runs) {
            std::this_thread::sleep_for(std::chrono::duration<double>(options.pause_seconds));
        }
    }

    litert_lm_engine_delete(engine);
    return 0;
}
