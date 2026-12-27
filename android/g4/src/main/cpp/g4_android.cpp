#include "chat_engine.hpp"

#include <asm/hwcap.h>
#include <jni.h>
#include <sys/auxv.h>

#include <memory>
#include <string>
#include <vector>

namespace {

std::string text_from(JNIEnv* env, jbyteArray bytes) {
    if (!bytes) return {};
    std::string text(static_cast<size_t>(env->GetArrayLength(bytes)), '\0');
    env->GetByteArrayRegion(bytes, 0, static_cast<jsize>(text.size()), reinterpret_cast<jbyte*>(text.data()));
    return text;
}

jbyteArray bytes_from(JNIEnv* env, std::string_view text) {
    jbyteArray bytes = env->NewByteArray(static_cast<jsize>(text.size()));
    if (bytes) {
        env->SetByteArrayRegion(bytes, 0, static_cast<jsize>(text.size()), reinterpret_cast<const jbyte*>(text.data()));
    }
    return bytes;
}

void throw_problem(JNIEnv* env, const std::string& problem) {
    env->ThrowNew(env->FindClass("io/g4/llm/G4Exception"), problem.c_str());
}

bool processor_has_needed_instructions() {
    const unsigned long needed = HWCAP2_I8MM | HWCAP2_BF16;
    return (getauxval(AT_HWCAP2) & needed) == needed && (getauxval(AT_HWCAP) & HWCAP_ASIMDFHM);
}

g4::ChatEngine& engine_from(jlong handle) { return *reinterpret_cast<g4::ChatEngine*>(handle); }

g4::SamplingSettings sampling_from(const g4::ChatEngine& engine, jfloat temperature, jint top_k, jfloat top_p,
                                   jlong seed) {
    g4::SamplingSettings sampling = engine.recommended_sampling();
    if (temperature >= 0) sampling.temperature = temperature;
    if (top_k > 0) sampling.top_k = static_cast<uint32_t>(top_k);
    if (top_p > 0) sampling.top_p = top_p;
    sampling.seed = static_cast<uint64_t>(seed);
    return sampling;
}

std::vector<std::string> texts_from(JNIEnv* env, jobjectArray items) {
    std::vector<std::string> texts;
    for (jsize index = 0; index < env->GetArrayLength(items); ++index) {
        const auto item = static_cast<jbyteArray>(env->GetObjectArrayElement(items, index));
        texts.push_back(text_from(env, item));
        env->DeleteLocalRef(item);
    }
    return texts;
}

std::vector<g4::JsonField> json_fields_from(JNIEnv* env, jobjectArray names, jobjectArray choices) {
    std::vector<g4::JsonField> fields;
    for (const std::string& name : texts_from(env, names)) {
        const auto choices_of_field =
            static_cast<jobjectArray>(env->GetObjectArrayElement(choices, static_cast<jsize>(fields.size())));
        fields.push_back({name, texts_from(env, choices_of_field)});
        env->DeleteLocalRef(choices_of_field);
    }
    return fields;
}

template <typename Answer>
jdoubleArray answer_to(JNIEnv* env, jobject listener, const Answer& answer) {
    const jmethodID wants_more = env->GetMethodID(env->GetObjectClass(listener), "wantsMoreAfter", "([B)Z");
    if (!wants_more) return nullptr;
    const auto pass_on = [&](std::string_view text) {
        jbyteArray bytes = bytes_from(env, text);
        if (!bytes) return false;
        const bool continues = env->CallBooleanMethod(listener, wants_more, bytes);
        env->DeleteLocalRef(bytes);
        return continues && !env->ExceptionCheck();
    };
    g4::AnswerReport report;
    std::string problem;
    const bool answered = answer(pass_on, &report, &problem);
    if (env->ExceptionCheck()) return nullptr;
    if (!answered) {
        throw_problem(env, problem);
        return nullptr;
    }
    const jdouble numbers[] = {static_cast<double>(report.read_tokens), report.reading_seconds,
                               static_cast<double>(report.written_tokens), report.writing_seconds};
    jdoubleArray result = env->NewDoubleArray(4);
    if (result) env->SetDoubleArrayRegion(result, 0, 4, numbers);
    return result;
}

}

extern "C" {

JNIEXPORT jlong JNICALL Java_io_g4_llm_NativeEngine_open(JNIEnv* env, jobject, jbyteArray model_path,
                                                        jbyteArray drafter_path, jbyteArray stored_starts_directory,
                                                        jint context_tokens, jboolean gpu) {
    if (!processor_has_needed_instructions()) {
        throw_problem(env, "this processor has no i8mm, bf16 or fp16fml instructions");
        return 0;
    }
    g4::EngineSettings settings;
    settings.model_path = text_from(env, model_path);
    settings.drafter_path = text_from(env, drafter_path);
    settings.stored_starts_directory = text_from(env, stored_starts_directory);
    settings.context_tokens = static_cast<uint32_t>(context_tokens);
    settings.gpu = gpu;
    auto engine = std::make_unique<g4::ChatEngine>();
    std::string problem;
    if (!engine->open(settings, &problem)) {
        throw_problem(env, problem);
        return 0;
    }
    return reinterpret_cast<jlong>(engine.release());
}

JNIEXPORT void JNICALL Java_io_g4_llm_NativeEngine_startChat(JNIEnv* env, jobject, jlong handle, jbyteArray system_message,
                                                            jfloat temperature, jint top_k, jfloat top_p, jlong seed) {
    const g4::SamplingSettings sampling = sampling_from(engine_from(handle), temperature, top_k, top_p, seed);
    engine_from(handle).start_chat(text_from(env, system_message), sampling);
}

JNIEXPORT jdoubleArray JNICALL Java_io_g4_llm_NativeEngine_answer(JNIEnv* env, jobject, jlong handle, jbyteArray question,
                                                                 jint longest_answer, jobject listener) {
    return answer_to(env, listener, [&](const auto& pass_on, g4::AnswerReport* report, std::string* problem) {
        return engine_from(handle).answer(text_from(env, question), static_cast<uint32_t>(longest_answer), pass_on, report,
                                          problem);
    });
}

JNIEXPORT void JNICALL Java_io_g4_llm_NativeEngine_learnStart(JNIEnv* env, jobject, jlong handle,
                                                             jbyteArray system_message) {
    engine_from(handle).learn_start(text_from(env, system_message));
}

JNIEXPORT jdoubleArray JNICALL Java_io_g4_llm_NativeEngine_answerOnce(
    JNIEnv* env, jobject, jlong handle, jbyteArray system_message, jbyteArray prompt, jbyteArray stored_prompt_start,
    jobjectArray field_names, jobjectArray field_choices, jint longest_answer, jfloat temperature, jint top_k, jfloat top_p, jlong seed,
    jobject listener) {
    const std::string system = text_from(env, system_message);
    const std::string question = text_from(env, prompt);
    const std::string stored_start = text_from(env, stored_prompt_start);
    g4::Request request;
    request.system_message = system;
    request.prompt = question;
    request.stored_prompt_start = stored_start;
    request.json_fields = json_fields_from(env, field_names, field_choices);
    request.longest_answer = static_cast<uint32_t>(longest_answer);
    request.sampling = sampling_from(engine_from(handle), temperature, top_k, top_p, seed);
    return answer_to(env, listener, [&](const auto& pass_on, g4::AnswerReport* report, std::string* problem) {
        return engine_from(handle).answer_once(request, pass_on, report, problem);
    });
}

JNIEXPORT jint JNICALL Java_io_g4_llm_NativeEngine_contextTokensLeft(JNIEnv*, jobject, jlong handle) {
    return static_cast<jint>(engine_from(handle).context_tokens_left());
}

JNIEXPORT void JNICALL Java_io_g4_llm_NativeEngine_close(JNIEnv*, jobject, jlong handle) { delete &engine_from(handle); }

}
