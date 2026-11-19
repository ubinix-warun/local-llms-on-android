package com.example.local_llm

import android.content.Context
import android.os.SystemClock
import android.util.Log
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.isActive
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.util.concurrent.atomic.AtomicBoolean

class OnnxChatBackend(
    private val context: Context,
    private val spec: OnnxQwenSpec,
    private val modelFileResolver: ModelFileResolver
) : ChatBackend {

    private lateinit var tokenizer: BpeTokenizer
    private lateinit var config: ModelConfig
    private lateinit var promptBuilder: PromptBuilder
    @Volatile
    private var onnxModel: OnnxModel? = null
    private val sessionMutex = Mutex()
    private val cancelRequested = AtomicBoolean(false)
    private val generating = AtomicBoolean(false)

    override val supportsNativeSessionUnload: Boolean = true

    override fun isNativeSessionLoaded(): Boolean = onnxModel != null

    override suspend fun initialize() {
        withContext(Dispatchers.IO) {
            sessionMutex.withLock {
                tokenizer = BpeTokenizer(context, spec, modelFileResolver)
                config = spec.toModelConfig(tokenizer)
                promptBuilder = PromptBuilder(tokenizer, config)
                loadSessionLocked(reason = "initialize")
                Unit
            }
        }
    }

    override suspend fun unloadNativeSession(reason: String): Boolean = withContext(Dispatchers.IO) {
        if (generating.get()) {
            Log.i(UNLOAD_TAG, "skip unload reason=$reason model=${spec.modelName} generating=true")
            return@withContext false
        }
        sessionMutex.withLock {
            if (generating.get()) {
                Log.i(UNLOAD_TAG, "skip unload reason=$reason model=${spec.modelName} generating=true")
                return@withLock false
            }
            val model = onnxModel ?: run {
                Log.i(UNLOAD_TAG, "skip unload reason=$reason model=${spec.modelName} already_unloaded=true")
                return@withLock false
            }
            val startedAt = SystemClock.elapsedRealtime()
            model.close()
            onnxModel = null
            val elapsedMs = SystemClock.elapsedRealtime() - startedAt
            Log.i(
                UNLOAD_TAG,
                "unload reason=$reason model=${spec.modelName} ms=$elapsedMs"
            )
            true
        }
    }

    override suspend fun ensureNativeSessionLoaded(): Long = withContext(Dispatchers.IO) {
        sessionMutex.withLock {
            if (onnxModel != null) {
                return@withLock 0L
            }
            loadSessionLocked(reason = "ensure")
        }
    }

    override suspend fun resetConversation(
        history: List<ChatTurn>,
        thinkingEnabled: Boolean,
        modelInstruction: String
    ) {
        cancelRequested.set(false)
    }

    override suspend fun streamReply(
        history: List<ChatTurn>,
        thinkingEnabled: Boolean,
        modelInstruction: String,
        imageFilePaths: List<String>,
        onPartial: (BackendResponse) -> Unit
    ): BackendResponse = withContext(Dispatchers.IO) {
        require(imageFilePaths.isEmpty()) {
            "ONNX chat models do not support direct image input."
        }
        cancelRequested.set(false)
        ensureNativeSessionLoaded()
        val model = onnxModel
            ?: error("ONNX session missing after ensureNativeSessionLoaded()")

        generating.set(true)
        try {
            val coroutineIsActive = { isActive }
            val isQwen3 = spec.modelName.equals("qwen3", ignoreCase = true)

            val systemPrompt = buildSystemPrompt(thinkingEnabled, modelInstruction)
            val promptTokens = promptBuilder.buildPromptTokens(history, PromptIntent.QA(systemPrompt))
            val responseBuilder = StringBuilder()
            val streamDecoder = tokenizer.createStreamDecoder()
            var tokenCounter = 0

            model.runInferenceStreamingWithPastKV(
                inputIds = promptTokens,
                endTokenIds = config.eosTokenIds,
                shouldStop = { cancelRequested.get() || !coroutineIsActive() },
                onTokenGenerated = { tokenId ->
                    val tokenText = streamDecoder.append(tokenId)

                    val shouldSkip = isQwen3 && tokenCounter < 4
                    if (!shouldSkip) {
                        responseBuilder.append(tokenText)
                        onPartial(parseBackendResponse(responseBuilder.toString(), isQwen3))
                    }
                    tokenCounter += 1
                }
            )

            val trailingText = streamDecoder.flush()
            if (trailingText.isNotEmpty()) {
                responseBuilder.append(trailingText)
                onPartial(parseBackendResponse(responseBuilder.toString(), isQwen3))
            }

            parseBackendResponse(responseBuilder.toString(), isQwen3)
        } finally {
            generating.set(false)
        }
    }

    override fun cancelGeneration() {
        cancelRequested.set(true)
    }

    override fun close() {
        if (onnxModel != null) {
            runCatching { onnxModel?.close() }
            onnxModel = null
            Log.i(UNLOAD_TAG, "close model=${spec.modelName}")
        }
    }

    private fun loadSessionLocked(reason: String): Long {
        if (onnxModel != null) {
            return 0L
        }
        val startedAt = SystemClock.elapsedRealtime()
        val modelFile = modelFileResolver.resolveModelFile(spec)
        onnxModel = OnnxModel(modelFile, config)
        val elapsedMs = SystemClock.elapsedRealtime() - startedAt
        Log.i(
            UNLOAD_TAG,
            "reload reason=$reason model=${spec.modelName} path=${modelFile.absolutePath} ms=$elapsedMs"
        )
        return elapsedMs
    }

    private fun buildSystemPrompt(thinkingEnabled: Boolean, modelInstruction: String): String {
        if (!spec.modelName.equals("qwen3", ignoreCase = true) || !spec.thinkingModeAvailable) {
            return modelInstruction
        }

        val thinkingDirective = if (thinkingEnabled) "/think" else "/no_think"
        return "$modelInstruction $thinkingDirective".trim()
    }

    private fun parseBackendResponse(rawOutput: String, isQwen3: Boolean): BackendResponse {
        return if (isQwen3) {
            QwenResponseParser.parseVisibleResponse(rawOutput)
        } else {
            BackendResponse(text = rawOutput)
        }
    }

    private fun OnnxQwenSpec.toModelConfig(tokenizer: BpeTokenizer): ModelConfig {
        val roleTokens = RoleTokenIds(
            systemStart = listOf(
                tokenizer.getTokenId("<|im_start|>"),
                tokenizer.getTokenId("system"),
                tokenizer.getTokenId("Ċ")
            ),
            userStart = listOf(
                tokenizer.getTokenId("<|im_start|>"),
                tokenizer.getTokenId("user"),
                tokenizer.getTokenId("Ċ")
            ),
            assistantStart = listOf(
                tokenizer.getTokenId("<|im_start|>"),
                tokenizer.getTokenId("assistant"),
                tokenizer.getTokenId("Ċ")
            ),
            endToken = tokenizer.getTokenId("<|im_end|>")
        )

        return ModelConfig(
            modelName = modelName,
            modelPath = modelAssetName,
            promptStyle = promptStyle,
            eosTokenIds = eosTokenIds,
            numLayers = numLayers,
            numKvHeads = numKvHeads,
            headDim = headDim,
            batchSize = batchSize,
            defaultSystemPrompt = defaultSystemPrompt,
            roleTokenIds = roleTokens,
            scalarPosId = scalarPosId,
            fullAttentionMask = fullAttentionMask,
            dtype = dtype,
            IsThinkingModeAvailable = thinkingModeAvailable
        )
    }

    companion object {
        private const val UNLOAD_TAG = "PocketLLM-Unload"
    }
}
