package io.g4.llm

internal fun interface AnswerListener {
    fun wantsMoreAfter(text: ByteArray): Boolean
}

internal object NativeEngine {
    init {
        System.loadLibrary("g4_android")
    }

    external fun open(modelPath: ByteArray, drafterPath: ByteArray?, contextTokens: Int, gpu: Boolean): Long

    external fun startChat(
        handle: Long,
        systemMessage: ByteArray?,
        temperature: Float,
        topK: Int,
        topP: Float,
        seed: Long,
    )

    external fun answer(handle: Long, question: ByteArray, longestAnswer: Int, listener: AnswerListener): DoubleArray

    external fun contextTokensLeft(handle: Long): Int

    external fun close(handle: Long)
}
