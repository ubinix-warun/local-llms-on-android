package com.example.local_llm

import android.content.Context

class ModelSelectionStore(context: Context) {

    companion object {
        private const val PREFS_NAME = "pocket_chat_model_selection"
        private const val KEY_SELECTED_MODEL_ID = "selected_model_id"
        private const val KEY_SELECTED_IMAGE_INPUT_MODE = "selected_image_input_mode"
    }

    private val prefs = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)

    fun loadSelectedModel(): ModelDescriptor? {
        val rawId = prefs.getString(KEY_SELECTED_MODEL_ID, null) ?: return null
        val descriptor = ModelRegistry.findById(rawId) ?: return null
        // Rewrite retired aliases (e.g. qwen2_5_fullmask → qwen2_5) so prefs stay current.
        if (rawId != descriptor.id) {
            saveSelectedModel(descriptor.id)
        }
        return descriptor
    }

    fun saveSelectedModel(modelId: String) {
        prefs.edit()
            .putString(KEY_SELECTED_MODEL_ID, modelId)
            .apply()
    }

    fun clearSelectedModel() {
        prefs.edit()
            .remove(KEY_SELECTED_MODEL_ID)
            .apply()
    }

    fun loadSelectedImageInputMode(): ImageInputMode {
        return prefs.getString(KEY_SELECTED_IMAGE_INPUT_MODE, null)
            ?.let { value ->
                runCatching { ImageInputMode.valueOf(value) }.getOrNull()
            }
            ?: ImageInputMode.OCR
    }

    fun saveSelectedImageInputMode(mode: ImageInputMode) {
        prefs.edit()
            .putString(KEY_SELECTED_IMAGE_INPUT_MODE, mode.name)
            .apply()
    }
}
