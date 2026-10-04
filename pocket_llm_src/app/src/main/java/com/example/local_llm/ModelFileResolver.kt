package com.example.local_llm

import android.content.Context
import java.io.File
import java.io.FileNotFoundException
import java.io.FileOutputStream

class ModelFileResolver(private val context: Context) {

    fun getModelDirectory(descriptor: ModelDescriptor): File {
        return File(context.filesDir, "models/${storageDirectoryName(descriptor)}").apply { mkdirs() }
    }

    private fun storageDirectoryName(descriptor: ModelDescriptor): String {
        return when (descriptor) {
            is OnnxQwenSpec -> descriptor.storageId
            else -> descriptor.id
        }
    }

    fun managesOwnModelFiles(descriptor: ModelDescriptor): Boolean {
        return storageDirectoryName(descriptor) == descriptor.id
    }

    fun getDownloadedFile(descriptor: ModelDescriptor, fileName: String): File {
        return File(getModelDirectory(descriptor), fileName)
    }

    fun isFileDownloaded(descriptor: ModelDescriptor, fileName: String): Boolean {
        val file = getDownloadedFile(descriptor, fileName)
        if (!file.exists() || file.length() <= 0L) {
            return false
        }

        val expectedBytes = descriptor.downloadFiles
            .firstOrNull { it.localFileName == fileName }
            ?.expectedBytes
        return expectedBytes == null || file.length() == expectedBytes
    }

    fun hasBundledAsset(fileName: String): Boolean {
        return runCatching {
            AssetLocator.resolvePath(context, fileName)
            true
        }.getOrDefault(false)
    }

    fun isModelDownloaded(descriptor: ModelDescriptor): Boolean {
        return descriptor.downloadFiles.all { downloadFile ->
            isFileDownloaded(descriptor, downloadFile.localFileName)
        }
    }

    fun isModelAvailable(descriptor: ModelDescriptor): Boolean {
        return descriptor.downloadFiles.all { downloadFile ->
            isFileDownloaded(descriptor, downloadFile.localFileName) ||
                hasBundledAsset(downloadFile.localFileName)
        }
    }

    fun deleteDownloadedModel(descriptor: ModelDescriptor): Boolean {
        if (!managesOwnModelFiles(descriptor)) {
            return false
        }

        val modelDirectory = getModelDirectory(descriptor)
        if (!modelDirectory.exists()) {
            return true
        }

        return modelDirectory.deleteRecursively()
    }

    fun resolveModelFile(descriptor: ModelDescriptor): File {
        return resolveFile(descriptor, descriptor.primaryModelFileName)
    }

    fun resolveFile(descriptor: ModelDescriptor, fileName: String): File {
        val downloadedFile = getDownloadedFile(descriptor, fileName)
        if (isFileDownloaded(descriptor, fileName)) {
            return downloadedFile
        }

        val resolvedAssetPath = runCatching { AssetLocator.resolvePath(context, fileName) }
            .getOrElse {
                throw FileNotFoundException(
                    "Missing '$fileName' for ${descriptor.displayName}. Download the model first."
                )
            }

        val tempFile = File(downloadedFile.absolutePath + ".tmp")
        tempFile.parentFile?.mkdirs()

        context.assets.open(resolvedAssetPath).use { input ->
            FileOutputStream(tempFile).use { output ->
                input.copyTo(output)
            }
        }

        if (downloadedFile.exists()) {
            downloadedFile.delete()
        }
        check(tempFile.renameTo(downloadedFile)) {
            "Failed to move copied asset into place: ${downloadedFile.absolutePath}"
        }

        return downloadedFile
    }
}
