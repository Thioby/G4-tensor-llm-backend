package io.g4.llm

import java.io.File
import java.util.concurrent.Executors
import kotlin.random.Random
import kotlinx.coroutines.ExecutorCoroutineDispatcher
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.channels.trySendBlocking
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.channelFlow
import kotlinx.coroutines.isActive
import kotlinx.coroutines.withContext

class G4Exception(message: String) : Exception(message)

data class Sampling(
    val temperature: Float? = null,
    val topK: Int? = null,
    val topP: Float? = null,
    val seed: Long = Random.nextLong(),
)

data class JsonField(val name: String, val choices: List<String> = emptyList())

data class AnswerSpeed(
    val readTokens: Int,
    val readingSeconds: Double,
    val writtenTokens: Int,
    val writingSeconds: Double,
) {
    val writtenTokensPerSecond: Double
        get() = if (writtenTokens > 1 && writingSeconds > 0) (writtenTokens - 1) / writingSeconds else 0.0
}

class G4Engine private constructor(private val thread: ExecutorCoroutineDispatcher, private var handle: Long) {

    suspend fun startChat(systemMessage: String? = null, sampling: Sampling = Sampling()) = withContext(thread) {
        NativeEngine.startChat(
            openHandle(),
            systemMessage?.encodeToByteArray(),
            sampling.temperature ?: -1f,
            sampling.topK ?: 0,
            sampling.topP ?: 0f,
            sampling.seed,
        )
    }

    fun ask(question: String, longestAnswer: Int = 1024, onFinished: (AnswerSpeed) -> Unit = {}): Flow<String> =
        answerFrom(onFinished) { listener ->
            NativeEngine.answer(openHandle(), question.encodeToByteArray(), longestAnswer, listener)
        }

    suspend fun learnStart(systemMessage: String?) = withContext(thread) {
        NativeEngine.learnStart(openHandle(), systemMessage?.encodeToByteArray())
    }

    fun askOnce(
        prompt: String,
        systemMessage: String? = null,
        jsonFields: List<JsonField> = emptyList(),
        longestAnswer: Int = 256,
        sampling: Sampling = Sampling(temperature = 0f),
        storedPromptStart: String? = null,
        onFinished: (AnswerSpeed) -> Unit = {},
    ): Flow<String> = answerFrom(onFinished) { listener ->
        NativeEngine.answerOnce(
            openHandle(),
            systemMessage?.encodeToByteArray(),
            prompt.encodeToByteArray(),
            storedPromptStart?.encodeToByteArray(),
            jsonFields.map { it.name.encodeToByteArray() }.toTypedArray(),
            jsonFields.map { field -> field.choices.map(String::encodeToByteArray).toTypedArray() }.toTypedArray(),
            longestAnswer,
            sampling.temperature ?: -1f,
            sampling.topK ?: 0,
            sampling.topP ?: 0f,
            sampling.seed,
            listener,
        )
    }

    private fun answerFrom(onFinished: (AnswerSpeed) -> Unit, answer: (AnswerListener) -> DoubleArray): Flow<String> =
        channelFlow {
            withContext(thread) {
                val numbers = answer { text -> isActive && trySendBlocking(text.decodeToString()).isSuccess }
                onFinished(AnswerSpeed(numbers[0].toInt(), numbers[1], numbers[2].toInt(), numbers[3]))
            }
        }

    suspend fun contextTokensLeft(): Int = withContext(thread) { NativeEngine.contextTokensLeft(openHandle()) }

    suspend fun close() {
        withContext(NonCancellable + thread) {
            if (handle != 0L) NativeEngine.close(handle)
            handle = 0
        }
        thread.close()
    }

    private fun openHandle(): Long {
        check(handle != 0L) { "engine is closed" }
        return handle
    }

    companion object {
        suspend fun open(
            model: File,
            drafter: File? = null,
            contextTokens: Int = 4096,
            gpu: Boolean = true,
            storedStarts: File? = null,
        ): G4Engine {
            val thread = Executors.newSingleThreadExecutor { Thread(it, "g4-engine") }.asCoroutineDispatcher()
            var opened: G4Engine? = null
            try {
                withContext(NonCancellable + thread) {
                    val handle = NativeEngine.open(
                        model.path.encodeToByteArray(),
                        drafter?.path?.encodeToByteArray(),
                        storedStarts?.path?.encodeToByteArray(),
                        contextTokens,
                        gpu,
                    )
                    opened = G4Engine(thread, handle)
                }
                return checkNotNull(opened)
            } finally {
                if (opened == null) thread.close()
            }
        }
    }
}
