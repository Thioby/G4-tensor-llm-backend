#include "c/conversation.h"
#include "c/engine.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>

namespace {

using Clock = std::chrono::steady_clock;

std::string contents_of(const std::string& path) {
    std::string text;
    if (FILE* file = std::fopen(path.c_str(), "rb")) {
        char chunk[4096];
        size_t count;
        while ((count = std::fread(chunk, 1, sizeof(chunk), file)) > 0) text.append(chunk, count);
        std::fclose(file);
    }
    return text;
}

struct Call {
    std::string name;
    std::string system;
    std::string message_json;
    std::string schema;
    int longest_answer = 0;
};

Call call_in(const std::string& directory, const std::string& name) {
    const std::string path = directory + "/" + name;
    return {name, contents_of(path + ".system.txt"), contents_of(path + ".message.json"),
            contents_of(path + ".schema.json"), std::atoi(contents_of(path + ".limit").c_str())};
}

bool read_call(std::istream& input, Call* call) {
    size_t system_size = 0;
    size_t message_size = 0;
    size_t schema_size = 0;
    if (!(input >> call->name >> call->longest_answer >> system_size >> message_size >> schema_size)) return false;
    input.get();
    const auto text_of = [&](size_t size) {
        std::string text(size, '\0');
        input.read(text.data(), static_cast<std::streamsize>(size));
        return text;
    };
    call->system = text_of(system_size);
    call->message_json = text_of(message_size);
    call->schema = text_of(schema_size);
    return static_cast<bool>(input);
}

double seconds_since(Clock::time_point start) { return std::chrono::duration<double>(Clock::now() - start).count(); }

void require_ok(LiteRtLmStatusCode status, const char* step) {
    if (status == kLiteRtLmStatusOk) return;
    const char* message = litert_lm_get_last_error_message();
    std::fprintf(stderr, "%s failed with status %d: %s\n", step, static_cast<int>(status), message ? message : "");
    std::exit(1);
}

LiteRtLmEngine* create_engine(const char* model, const char* cache, int context, int activation) {
    LiteRtLmEngineSettings* settings = nullptr;
    require_ok(litert_lm_engine_settings_create(model, "gpu", nullptr, nullptr, &settings), "engine_settings_create");
    require_ok(litert_lm_engine_settings_set_max_num_tokens(settings, context), "set_max_num_tokens");
    require_ok(litert_lm_engine_settings_set_cache_dir(settings, cache), "set_cache_dir");
    require_ok(litert_lm_engine_settings_enable_benchmark(settings), "enable_benchmark");
    require_ok(litert_lm_engine_settings_set_activation_data_type(settings,
                                                                  static_cast<LiteRtLmActivationDataType>(activation)),
               "set_activation_data_type");
    LiteRtLmSpeculativeDecodingConfig* speculation = nullptr;
    require_ok(litert_lm_speculative_decoding_config_create(&speculation), "speculative_decoding_config_create");
    require_ok(litert_lm_speculative_decoding_config_set_mode(speculation, kLiteRtLmSpeculativeDecodingModeOn),
               "speculative_decoding_set_mode");
    require_ok(litert_lm_engine_settings_set_speculative_decoding_config(settings, speculation),
               "set_speculative_decoding_config");
    litert_lm_speculative_decoding_config_delete(speculation);
    LiteRtLmEngine* engine = nullptr;
    require_ok(litert_lm_engine_create(settings, &engine), "engine_create");
    litert_lm_engine_settings_delete(settings);
    return engine;
}

void answer(LiteRtLmEngine* engine, const Call& call) {
    const auto started = Clock::now();
    LiteRtLmSamplerParams* sampler = nullptr;
    require_ok(litert_lm_sampler_params_create(kLiteRtLmSamplerTypeTopP, &sampler), "sampler_params_create");
    require_ok(litert_lm_sampler_params_set_top_k(sampler, 1), "set_top_k");
    require_ok(litert_lm_sampler_params_set_top_p(sampler, 0.95f), "set_top_p");
    require_ok(litert_lm_sampler_params_set_temperature(sampler, 0), "set_temperature");
    LiteRtLmSessionConfig* session = nullptr;
    require_ok(litert_lm_session_config_create(&session), "session_config_create");
    require_ok(litert_lm_session_config_set_sampler_params(session, sampler), "set_sampler_params");
    require_ok(litert_lm_session_config_set_max_output_tokens(session, call.longest_answer), "set_max_output_tokens");
    LiteRtLmConversationConfig* config = nullptr;
    require_ok(litert_lm_conversation_config_create(&config), "conversation_config_create");
    require_ok(litert_lm_conversation_config_set_session_config(config, session), "set_session_config");
    require_ok(litert_lm_conversation_config_set_system_message(config, call.system.c_str()), "set_system_message");
    LiteRtLmConversationOptionalArgs* limits = nullptr;
    require_ok(litert_lm_conversation_optional_args_create(&limits), "optional_args_create");
    if (!call.schema.empty()) {
        require_ok(litert_lm_conversation_config_set_constraint_provider(
                       config, kLiteRtLmConstraintProviderTypeLlGuidance),
                   "set_constraint_provider");
        require_ok(litert_lm_conversation_optional_args_set_constraint(limits, kLiteRtLmConstraintTypeJsonSchema,
                                                                       call.schema.c_str()),
                   "set_constraint");
    }
    LiteRtLmConversation* conversation = nullptr;
    require_ok(litert_lm_conversation_create(engine, config, &conversation), "conversation_create");
    const double opened = seconds_since(started);
    LiteRtLmJsonResponse* response = nullptr;
    require_ok(litert_lm_conversation_send_message(conversation, call.message_json.c_str(), nullptr, limits, &response),
               "send_message");
    const double finished = seconds_since(started);

    LiteRtLmBenchmarkInfo* info = nullptr;
    require_ok(litert_lm_conversation_get_benchmark_info(conversation, &info), "get_benchmark_info");
    double first_token = 0;
    size_t turns = 0;
    size_t read = 0;
    size_t written = 0;
    double read_speed = 0;
    double write_speed = 0;
    litert_lm_benchmark_info_get_time_to_first_token(info, &first_token);
    litert_lm_benchmark_info_get_num_prefill_turns(info, &turns);
    for (size_t turn = 0; turn < turns; ++turn) {
        size_t count = 0;
        litert_lm_benchmark_info_get_prefill_token_count_at(info, turn, &count);
        litert_lm_benchmark_info_get_prefill_tokens_per_sec_at(info, turn, &read_speed);
        read += count;
    }
    litert_lm_benchmark_info_get_num_decode_turns(info, &turns);
    if (turns > 0) {
        litert_lm_benchmark_info_get_decode_token_count_at(info, turns - 1, &written);
        litert_lm_benchmark_info_get_decode_tokens_per_sec_at(info, turns - 1, &write_speed);
    }
    const char* text = "";
    litert_lm_json_response_get_string(response, &text);
    std::printf("{\"call\":\"%s\",\"opened_s\":%.3f,\"first_token_s\":%.3f,\"total_s\":%.3f,\"read_tokens\":%zu,"
                "\"read_tok_per_s\":%.1f,\"written_tokens\":%zu,\"written_tok_per_s\":%.1f,\"response\":%s}\n",
                call.name.c_str(), opened, opened + first_token, finished, read, read_speed, written, write_speed, text);
    std::fflush(stdout);

    litert_lm_benchmark_info_delete(info);
    litert_lm_json_response_delete(response);
    litert_lm_conversation_delete(conversation);
    litert_lm_conversation_optional_args_delete(limits);
    litert_lm_conversation_config_delete(config);
    litert_lm_session_config_delete(session);
    litert_lm_sampler_params_delete(sampler);
}

}

int main(int argc, char** argv) {
    if (argc != 5 && argc < 7) {
        std::fprintf(stderr, "usage: litertlm_calls MODEL CACHE_DIR CONTEXT ACTIVATION [CALLS_DIR CALL...]\n");
        return 2;
    }
    litert_lm_set_min_log_level(kLiteRtLmLogSeverityError);
    const auto started = Clock::now();
    LiteRtLmEngine* engine = create_engine(argv[1], argv[2], std::atoi(argv[3]), std::atoi(argv[4]));
    std::fprintf(stderr, "ready in %.1f s\n", seconds_since(started));
    if (argc == 5) {
        for (Call call; read_call(std::cin, &call);) answer(engine, call);
    }
    for (int index = 6; index < argc; ++index) answer(engine, call_in(argv[5], argv[index]));
    litert_lm_engine_delete(engine);
    return 0;
}
