package com.example.local_llm

interface ChatBackend : AutoCloseable {
    val supportsDirectImageInput: Boolean
        get() = false

    /** Research prototype: ONNX can drop the OrtSession to free RAM while idle. */
    val supportsNativeSessionUnload: Boolean
        get() = false

    fun isNativeSessionLoaded(): Boolean = true

    /**
     * Close the heavy native session if safe. Returns true when an unload happened.
     * Default: no-op (LiteRT and others keep the engine resident).
     */
    suspend fun unloadNativeSession(reason: String): Boolean = false

    /**
     * Ensure the native session is loaded for inference.
     * @return reload duration in ms, or 0 if already loaded / unsupported.
     */
    suspend fun ensureNativeSessionLoaded(): Long = 0L

    suspend fun initialize()
    suspend fun resetConversation(
        history: List<ChatTurn>,
        thinkingEnabled: Boolean,
        modelInstruction: String
    )

    suspend fun streamReply(
        history: List<ChatTurn>,
        thinkingEnabled: Boolean,
        modelInstruction: String,
        imageFilePaths: List<String> = emptyList(),
        onPartial: (BackendResponse) -> Unit
    ): BackendResponse
    fun cancelGeneration()
}
