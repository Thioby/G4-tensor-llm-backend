#include "c/conversation.h"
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
    int max_output_tokens = 0;
    std::string speculative;
    bool show_text = false;
    int runs = 1;
    double pause_seconds = 0;
};

std::string contents_of(const char* path) {
    std::string text;
    if (FILE* file = std::fopen(path, "rb")) {
        char chunk[4096];
        size_t count;
        while ((count = std::fread(chunk, 1, sizeof(chunk), file)) > 0) text.append(chunk, count);
        std::fclose(file);
    }
    return text;
}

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
        else if (flag == "--prompt-file") options.prompt = contents_of(value);
        else if (flag == "--threads") options.threads = std::atoi(value);
        else if (flag == "--max-tokens") options.max_tokens = std::atoi(value);
        else if (flag == "--prefill-tokens") options.prefill_tokens = std::atoi(value);
        else if (flag == "--decode-tokens") options.decode_tokens = std::atoi(value);
        else if (flag == "--max-output-tokens") options.max_output_tokens = std::atoi(value);
        else if (flag == "--speculative") options.speculative = value;
        else if (flag == "--show-text") options.show_text = std::atoi(value) != 0;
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
    if (!options.speculative.empty()) {
        LiteRtLmSpeculativeDecodingConfig* speculation = nullptr;
        require_ok(litert_lm_speculative_decoding_config_create(&speculation), "speculative_decoding_config_create");
        const LiteRtLmSpeculativeDecodingMode mode =
            options.speculative == "on"         ? kLiteRtLmSpeculativeDecodingModeOn
            : options.speculative == "adaptive" ? kLiteRtLmSpeculativeDecodingModeAdaptive
                                                : kLiteRtLmSpeculativeDecodingModeOff;
        require_ok(litert_lm_speculative_decoding_config_set_mode(speculation, mode), "speculative_decoding_set_mode");
        require_ok(litert_lm_engine_settings_set_speculative_decoding_config(settings, speculation),
                   "set_speculative_decoding_config");
        litert_lm_speculative_decoding_config_delete(speculation);
    }
    LiteRtLmEngine* engine = nullptr;
    require_ok(litert_lm_engine_create(settings, &engine), "engine_create");
    litert_lm_engine_settings_delete(settings);
    return engine;
}

void report(LiteRtLmBenchmarkInfo* info, const Options& options, int run_index, double load_seconds,
            double wall_seconds) {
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
        "{\"run\":%d,\"backend\":\"%s\",\"speculative\":\"%s\",\"threads\":%d,\"load_s\":%.2f,\"engine_init_s\":%.2f,"
        "\"wall_s\":%.2f,\"first_token_s\":%.3f,\"prefill_tokens\":%zu,\"prefill_tok_per_s\":%.2f,"
        "\"decode_tokens\":%zu,\"decode_tok_per_s\":%.2f,\"rss_mb\":%ld,\"peak_rss_mb\":%ld}\n",
        run_index, options.backend.c_str(), options.speculative.empty() ? "default" : options.speculative.c_str(),
        options.threads, load_seconds, init_seconds, wall_seconds, first_token_seconds, prefill_token_count,
        prefill_tokens_per_second, decode_token_count, decode_tokens_per_second, status_kilobytes("VmRSS") / 1024,
        status_kilobytes("VmHWM") / 1024);
    std::fflush(stdout);
}

LiteRtLmSessionConfig* greedy_session_config(int output_limit, LiteRtLmSamplerParams** greedy) {
    LiteRtLmSessionConfig* config = nullptr;
    require_ok(litert_lm_session_config_create(&config), "session_config_create");
    require_ok(litert_lm_sampler_params_create(kLiteRtLmSamplerTypeGreedy, greedy), "sampler_params_create");
    require_ok(litert_lm_session_config_set_sampler_params(config, *greedy), "set_sampler_params");
    if (output_limit > 0) {
        require_ok(litert_lm_session_config_set_max_output_tokens(config, output_limit), "set_max_output_tokens");
    }
    return config;
}

void generate_synthetic_tokens(LiteRtLmEngine* engine, const Options& options, int run_index, double load_seconds) {
    LiteRtLmSamplerParams* greedy = nullptr;
    LiteRtLmSessionConfig* config = greedy_session_config(options.decode_tokens, &greedy);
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
    report(info, options, run_index, load_seconds, wall_seconds);

    litert_lm_benchmark_info_delete(info);
    litert_lm_responses_delete(responses);
    litert_lm_input_data_delete(prompt);
    litert_lm_session_delete(session);
    litert_lm_sampler_params_delete(greedy);
    litert_lm_session_config_delete(config);
}

std::string as_json_string(const std::string& text) {
    std::string quoted = "\"";
    for (const char character : text) {
        if (character == '"' || character == '\\') {
            quoted += '\\';
            quoted += character;
        } else if (character == '\n') {
            quoted += "\\n";
        } else if (static_cast<unsigned char>(character) >= 0x20) {
            quoted += character;
        }
    }
    return quoted + "\"";
}

void answer_in_conversation(LiteRtLmEngine* engine, const Options& options, int run_index, double load_seconds) {
    LiteRtLmSamplerParams* greedy = nullptr;
    LiteRtLmSessionConfig* session_config = greedy_session_config(options.max_output_tokens, &greedy);
    LiteRtLmConversationConfig* config = nullptr;
    require_ok(litert_lm_conversation_config_create(&config), "conversation_config_create");
    require_ok(litert_lm_conversation_config_set_session_config(config, session_config), "set_session_config");
    LiteRtLmConversation* conversation = nullptr;
    require_ok(litert_lm_conversation_create(engine, config, &conversation), "conversation_create");
    LiteRtLmConversationOptionalArgs* limits = nullptr;
    require_ok(litert_lm_conversation_optional_args_create(&limits), "optional_args_create");
    require_ok(litert_lm_conversation_optional_args_set_max_output_tokens(limits, options.max_output_tokens),
               "optional_args_set_max_output_tokens");

    const std::string message = "{\"role\":\"user\",\"content\":" + as_json_string(options.prompt) + "}";
    const auto started = Clock::now();
    LiteRtLmJsonResponse* response = nullptr;
    require_ok(litert_lm_conversation_send_message(conversation, message.c_str(), nullptr, limits, &response),
               "send_message");
    const double wall_seconds = seconds_since(started);

    LiteRtLmBenchmarkInfo* info = nullptr;
    require_ok(litert_lm_conversation_get_benchmark_info(conversation, &info), "conversation_get_benchmark_info");
    report(info, options, run_index, load_seconds, wall_seconds);
    if (options.show_text) {
        const char* text = nullptr;
        if (litert_lm_json_response_get_string(response, &text) == kLiteRtLmStatusOk && text) {
            std::fprintf(stderr, "TEXT %d: %s\n", run_index, text);
        }
    }

    litert_lm_benchmark_info_delete(info);
    litert_lm_json_response_delete(response);
    litert_lm_conversation_optional_args_delete(limits);
    litert_lm_conversation_delete(conversation);
    litert_lm_conversation_config_delete(config);
    litert_lm_sampler_params_delete(greedy);
    litert_lm_session_config_delete(session_config);
}

}

int main(int argc, char** argv) {
    const Options options = parse(argc, argv);
    litert_lm_set_min_log_level(kLiteRtLmLogSeverityError);

    const auto load_started = Clock::now();
    LiteRtLmEngine* engine = create_engine(options);
    const double load_seconds = seconds_since(load_started);

    for (int run = 0; run < options.runs; ++run) {
        if (options.max_output_tokens > 0) {
            answer_in_conversation(engine, options, run, load_seconds);
        } else {
            generate_synthetic_tokens(engine, options, run, load_seconds);
        }
        if (options.pause_seconds > 0 && run + 1 < options.runs) {
            std::this_thread::sleep_for(std::chrono::duration<double>(options.pause_seconds));
        }
    }

    litert_lm_engine_delete(engine);
    return 0;
}
