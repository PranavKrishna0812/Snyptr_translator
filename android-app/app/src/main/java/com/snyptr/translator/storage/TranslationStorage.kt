package com.snyptr.translator.storage

import android.content.Context
import android.net.Uri
import android.os.StatFs
import androidx.core.content.FileProvider
import java.io.File
import java.io.FileOutputStream

/**
 * Exact 1:1 port of firmware/esp32p4_udp_translator/storage_manager.h.
 * Stores 5-minute rolling translation logs numbered 1.txt..100.txt with NO timestamps
 * (clean translated sentences, one per line).
 */
class TranslationStorage(private val rootDir: File) {

    companion object {
        const val ROLLOVER_MS = 300_000L // 5 minutes
        const val MAX_STORED_FILES = 100
    }

    data class StoredFileEntry(
        val id: Int,
        val sizeBytes: Long,
        val preview: String
    )

    data class StorageStats(
        val totalMB: Long,
        val freeMB: Long,
        val usedMB: Long,
        val fileCount: Int,
        val path: String
    )

    private var currentFileId = 0
    private var currentFile: File? = null
    private var chunkStartMs = 0L
    private var savedBytesThisFile = 0L

    init {
        if (!rootDir.exists()) rootDir.mkdirs()
    }

    @Synchronized
    fun activeFileId(): Int = currentFileId

    @Synchronized
    fun activeFileBytes(): Long = savedBytesThisFile

    @Synchronized
    fun chunkStartTimeMs(): Long = chunkStartMs

    @Synchronized
    fun openRecordingFile(): Int {
        closeRecordingFile()
        if (!rootDir.exists()) rootDir.mkdirs()
        val id = findNextFileId()
        val f = File(rootDir, "$id.txt")
        if (!f.exists()) f.createNewFile()
        currentFileId = id
        currentFile = f
        chunkStartMs = System.currentTimeMillis()
        savedBytesThisFile = f.length()
        return id
    }

    @Synchronized
    fun appendSentence(sentence: String): Long {
        val clean = sentence.trim()
        if (clean.isEmpty()) return savedBytesThisFile
        if (currentFile == null) openRecordingFile()
        checkRollover()
        val f = currentFile ?: return 0L
        FileOutputStream(f, true).bufferedWriter(Charsets.UTF_8).use { bw ->
            bw.write(clean)
            bw.newLine()
        }
        savedBytesThisFile = f.length()
        return savedBytesThisFile
    }

    @Synchronized
    fun checkRollover(): Boolean {
        if (currentFile == null) return false
        if (System.currentTimeMillis() - chunkStartMs >= ROLLOVER_MS) {
            openRecordingFile()
            return true
        }
        return false
    }

    @Synchronized
    fun closeRecordingFile() {
        currentFile = null
        currentFileId = 0
        chunkStartMs = 0L
        savedBytesThisFile = 0L
    }

    private fun findNextFileId(): Int {
        val existing = listFiles().map { it.id }.toSet()
        for (i in 1..MAX_STORED_FILES) {
            if (i !in existing) return i
        }
        // Circular overwrite of oldest file once 100 files are reached
        val oldest = rootDir.listFiles { f -> f.isFile && f.name.endsWith(".txt") }
            ?.minByOrNull { it.lastModified() }
        val oldestId = oldest?.nameWithoutExtension?.toIntOrNull() ?: 1
        oldest?.delete()
        return oldestId.coerceIn(1, MAX_STORED_FILES)
    }

    fun listFiles(): List<StoredFileEntry> {
        if (!rootDir.exists()) return emptyList()
        val files = rootDir.listFiles { f -> f.isFile && f.name.endsWith(".txt") } ?: return emptyList()
        return files.mapNotNull { f ->
            val id = f.nameWithoutExtension.toIntOrNull() ?: return@mapNotNull null
            if (id !in 1..MAX_STORED_FILES) return@mapNotNull null
            val preview = try {
                f.bufferedReader(Charsets.UTF_8).useLines { seq ->
                    seq.firstOrNull { it.isNotBlank() }?.take(48) ?: ""
                }
            } catch (_: Exception) {
                ""
            }
            StoredFileEntry(id = id, sizeBytes = f.length(), preview = preview)
        }.sortedByDescending { it.id }
    }

    fun readFile(id: Int): String {
        val f = File(rootDir, "$id.txt")
        if (!f.exists()) return ""
        return try {
            f.readText(Charsets.UTF_8)
        } catch (_: Exception) {
            ""
        }
    }

    fun fileFor(id: Int): File = File(rootDir, "$id.txt")

    fun deleteFiles(ids: Collection<Int>): Int {
        var deleted = 0
        for (id in ids) {
            val f = File(rootDir, "$id.txt")
            if (f.exists() && f.delete()) deleted++
        }
        return deleted
    }

    fun getShareUri(context: Context, id: Int): Uri? {
        val f = File(rootDir, "$id.txt")
        if (!f.exists()) return null
        return FileProvider.getUriForFile(context, "${context.packageName}.fileprovider", f)
    }

    fun getStorageStats(): StorageStats {
        if (!rootDir.exists()) rootDir.mkdirs()
        return try {
            val sf = StatFs(rootDir.absolutePath)
            val totalMB = (sf.totalBytes / (1024L * 1024L)).coerceAtLeast(0L)
            val freeMB = (sf.availableBytes / (1024L * 1024L)).coerceAtLeast(0L)
            StorageStats(
                totalMB = totalMB,
                freeMB = freeMB,
                usedMB = (totalMB - freeMB).coerceAtLeast(0L),
                fileCount = listFiles().size,
                path = rootDir.absolutePath
            )
        } catch (_: Exception) {
            StorageStats(0, 0, 0, listFiles().size, rootDir.absolutePath)
        }
    }

    /** Writes, reads back, verifies, and deletes a temporary probe file. */
    fun selfTestRW(): Boolean {
        return try {
            if (!rootDir.exists()) rootDir.mkdirs()
            val probe = File(rootDir, ".selftest_tmp")
            val token = "SNYPTR_RW_OK_${System.currentTimeMillis()}"
            probe.writeText(token, Charsets.UTF_8)
            val back = probe.readText(Charsets.UTF_8)
            val del = probe.delete()
            back == token && del
        } catch (_: Exception) {
            false
        }
    }
}
