package com.snyptr.translator.storage

import android.content.Context
import android.net.Uri
import androidx.documentfile.provider.DocumentFile
import java.io.File
import java.io.FileOutputStream

/**
 * Manages offline model files under <externalFilesDir>/models/:
 *   vad/silero_vad.onnx
 *   sensevoice/model.int8.onnx
 *   sensevoice/tokens.txt
 *   nllb/encoder_model_quantized.onnx (or encoder_model.onnx)
 *   nllb/decoder_model_quantized.onnx (or decoder_model.onnx)
 *   nllb/decoder_with_past_model_quantized.onnx (optional, for KV cache speedup)
 *   nllb/nllb_vocab.txt
 *   nllb/nllb_merges.txt
 */
class ModelManager(private val context: Context) {

    data class ModelStatus(
        val rootPath: String,
        val vadReady: Boolean,
        val senseVoiceReady: Boolean,
        val nllbReady: Boolean,
        val nllbKvCacheReady: Boolean,
        val totalSizeMB: Long,
        val missingFiles: List<String>
    ) {
        val allReady: Boolean get() = vadReady && senseVoiceReady && nllbReady
    }

    fun modelsRoot(): File {
        val base = context.getExternalFilesDir(null) ?: context.filesDir
        val dir = File(base, "models")
        if (!dir.exists()) dir.mkdirs()
        return dir
    }

    fun vadFile(root: File = modelsRoot()): File = File(root, "vad/silero_vad.onnx")
    fun senseVoiceModelFile(root: File = modelsRoot()): File = File(root, "sensevoice/model.int8.onnx")
    fun senseVoiceTokensFile(root: File = modelsRoot()): File = File(root, "sensevoice/tokens.txt")
    fun nllbDir(root: File = modelsRoot()): File = File(root, "nllb")

    fun inspect(): ModelStatus {
        val root = modelsRoot()
        val missing = mutableListOf<String>()

        val vadOk = vadFile(root).let { it.exists() && it.length() > 100_000 }
        if (!vadOk) missing.add("vad/silero_vad.onnx")

        val svModelOk = senseVoiceModelFile(root).let { it.exists() && it.length() > 1_000_000 }
        val svTokOk = senseVoiceTokensFile(root).let { it.exists() && it.length() > 10_000 }
        if (!svModelOk) missing.add("sensevoice/model.int8.onnx")
        if (!svTokOk) missing.add("sensevoice/tokens.txt")

        val nd = nllbDir(root)
        val encOk = File(nd, "encoder_model_quantized.onnx").exists() || File(nd, "encoder_model.onnx").exists()
        val decOk = File(nd, "decoder_model_quantized.onnx").exists() || File(nd, "decoder_model.onnx").exists()
        val kvOk = File(nd, "decoder_with_past_model_quantized.onnx").exists() ||
            File(nd, "decoder_with_past_model.onnx").exists()
        val vocOk = File(nd, "nllb_vocab.txt").exists()
        val mrgOk = File(nd, "nllb_merges.txt").exists()

        if (!encOk) missing.add("nllb/encoder_model_quantized.onnx")
        if (!decOk) missing.add("nllb/decoder_model_quantized.onnx")
        if (!vocOk) missing.add("nllb/nllb_vocab.txt")
        if (!mrgOk) missing.add("nllb/nllb_merges.txt")

        val totalBytes = root.walkTopDown().filter { it.isFile }.sumOf { it.length() }

        return ModelStatus(
            rootPath = root.absolutePath,
            vadReady = vadOk,
            senseVoiceReady = svModelOk && svTokOk,
            nllbReady = encOk && decOk && vocOk && mrgOk,
            nllbKvCacheReady = kvOk,
            totalSizeMB = totalBytes / (1024L * 1024L),
            missingFiles = missing
        )
    }

    /**
     * Copies a user-selected models folder tree (via SAF OpenDocumentTree) into app storage.
     */
    fun importFromTreeUri(treeUri: Uri, onProgress: (String) -> Unit): Result<Int> {
        return runCatching {
            val tree = DocumentFile.fromTreeUri(context, treeUri)
                ?: error("Could not access selected folder")
            val destRoot = modelsRoot()
            var copied = 0

            fun copyRecursive(src: DocumentFile, relPath: String) {
                if (src.isDirectory) {
                    val children = src.listFiles()
                    for (child in children) {
                        val name = child.name ?: continue
                        val childRel = if (relPath.isEmpty()) name else "$relPath/$name"
                        copyRecursive(child, childRel)
                    }
                } else if (src.isFile) {
                    val dst = File(destRoot, relPath)
                    dst.parentFile?.mkdirs()
                    onProgress("Copying $relPath...")
                    context.contentResolver.openInputStream(src.uri)?.use { input ->
                        FileOutputStream(dst).use { output ->
                            input.copyTo(output, bufferSize = 64 * 1024)
                        }
                    } ?: error("Failed to read $relPath")
                    copied++
                }
            }

            copyRecursive(tree, "")
            onProgress("Imported $copied file(s)")
            copied
        }
    }
}
