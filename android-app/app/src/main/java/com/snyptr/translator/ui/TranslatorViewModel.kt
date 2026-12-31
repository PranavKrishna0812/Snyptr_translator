package com.snyptr.translator.ui

import android.app.Application
import android.content.Intent
import android.content.IntentFilter
import android.net.Uri
import android.os.BatteryManager
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.snyptr.translator.pipeline.DialectNormalizer
import com.snyptr.translator.pipeline.HinglishTransliterator
import com.snyptr.translator.pipeline.TranslationPipeline
import com.snyptr.translator.storage.ModelManager
import com.snyptr.translator.storage.TranslationStorage
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import java.io.File

enum class AppId { HOME, LIVE, STORAGE, SETTINGS }
enum class RecState { IDLE, LOADING, ACTIVE }
enum class SettingsTab { MODELS, PIPELINE, STORAGE, SYS }

data class UiState(
    val currentApp: AppId = AppId.HOME,
    val recState: RecState = RecState.IDLE,
    val paused: Boolean = false,
    val micEnabled: Boolean = true,
    val micLevelPct: Int = 0,
    val micPeakInt16: Int = 0,
    val activeText: String = "",
    val hist0: String = "",
    val hist1: String = "",
    val recent: List<String> = emptyList(),   // oldest -> newest, max 20
    val scrollOffset: Int = 0,
    val hudStatus: String = "IDLE",
    val lastTelemetry: String = "",
    val toast: String = "",
    val recElapsedSec: Long = 0L,
    val currentFileId: Int = 0,
    val currentFileBytes: Long = 0L,
    val liveCached: Boolean = false,
    val storageCached: Boolean = false,
    val settingsCached: Boolean = false,
    val storageFiles: List<TranslationStorage.StoredFileEntry> = emptyList(),
    val selectedFileIds: Set<Int> = emptySet(),
    val viewingFileId: Int? = null,
    val viewingFileText: String = "",
    val storageStats: TranslationStorage.StorageStats? = null,
    val settingsTab: SettingsTab = SettingsTab.MODELS,
    val modelStatus: ModelManager.ModelStatus? = null,
    val modelBusy: Boolean = false,
    val modelMessage: String = "",
    val pipelineConfig: TranslationPipeline.Config = TranslationPipeline.Config(),
    val selfTestSummary: String = "",
    val selfTestLines: List<String> = emptyList(),
    val batteryPct: Int = -1
)

class TranslatorViewModel(application: Application) : AndroidViewModel(application) {
    private val context = application.applicationContext
    val modelManager = ModelManager(context)
    val storage: TranslationStorage = run {
        val base = context.getExternalFilesDir(null) ?: context.filesDir
        TranslationStorage(File(base, "translations"))
    }

    private val _state = MutableStateFlow(UiState())
    val state: StateFlow<UiState> = _state.asStateFlow()

    private var timerJob: Job? = null
    private var toastJob: Job? = null

    private val pipeline = TranslationPipeline(
        modelManager = modelManager,
        onStatus = { st ->
            _state.update { it.copy(hudStatus = st) }
        },
        onSentence = { finalText, telemetry ->
            onIncomingSentence(finalText, telemetry)
        },
        onMicLevel = { pct, peak ->
            _state.update { it.copy(micLevelPct = pct, micPeakInt16 = peak) }
        },
        onDiagnostic = { line ->
            _state.update { it.copy(lastTelemetry = line) }
        }
    )

    init {
        refreshModels()
        refreshStorage()
        refreshBattery()
        pipeline.config = _state.value.pipelineConfig
    }

    fun switchApp(next: AppId) {
        _state.update {
            it.copy(
                currentApp = next,
                liveCached = if (next == AppId.LIVE) true else it.liveCached,
                storageCached = if (next == AppId.STORAGE) true else it.storageCached,
                settingsCached = if (next == AppId.SETTINGS) true else it.settingsCached,
                viewingFileId = if (next == AppId.STORAGE) it.viewingFileId else null
            )
        }
        refreshBattery()
        if (next == AppId.STORAGE) refreshStorage()
        if (next == AppId.SETTINGS) refreshModels()
    }

    fun setSettingsTab(tab: SettingsTab) {
        _state.update { it.copy(settingsTab = tab) }
        if (tab == SettingsTab.STORAGE) refreshStorage()
        if (tab == SettingsTab.MODELS) refreshModels()
    }

    fun showToast(msg: String) {
        toastJob?.cancel()
        _state.update { it.copy(toast = msg) }
        toastJob = viewModelScope.launch {
            delay(2800)
            _state.update { it.copy(toast = "") }
        }
    }

    fun refreshBattery() {
        val intent = context.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        val level = intent?.getIntExtra(BatteryManager.EXTRA_LEVEL, -1) ?: -1
        val scale = intent?.getIntExtra(BatteryManager.EXTRA_SCALE, -1) ?: -1
        val pct = if (level >= 0 && scale > 0) (level * 100) / scale else -1
        _state.update { it.copy(batteryPct = pct) }
    }

    fun refreshModels() {
        val st = modelManager.inspect()
        _state.update { it.copy(modelStatus = st) }
    }

    fun refreshStorage() {
        val files = storage.listFiles()
        val stats = storage.getStorageStats()
        _state.update { cur ->
            val validIds = files.map { it.id }.toSet()
            cur.copy(
                storageFiles = files,
                storageStats = stats,
                selectedFileIds = cur.selectedFileIds.intersect(validIds)
            )
        }
    }

    fun importModelsFolder(uri: Uri) {
        if (_state.value.modelBusy) return
        _state.update { it.copy(modelBusy = true, modelMessage = "Starting import...") }
        viewModelScope.launch(Dispatchers.IO) {
            val res = modelManager.importFromTreeUri(uri) { msg ->
                _state.update { it.copy(modelMessage = msg) }
            }
            val st = modelManager.inspect()
            _state.update {
                it.copy(
                    modelBusy = false,
                    modelStatus = st,
                    modelMessage = res.fold(
                        onSuccess = { n -> "Imported $n file(s). Ready=${st.allReady}" },
                        onFailure = { e -> "Import failed: ${e.message}" }
                    )
                )
            }
        }
    }

    fun startRecording() {
        val cur = _state.value
        if (cur.recState != RecState.IDLE) return

        val mStatus = modelManager.inspect()
        _state.update { it.copy(modelStatus = mStatus) }
        if (!mStatus.allReady) {
            showToast("IMPORT MODELS IN SETTINGS FIRST")
            _state.update { it.copy(currentApp = AppId.SETTINGS, settingsTab = SettingsTab.MODELS) }
            return
        }

        _state.update {
            it.copy(
                recState = RecState.LOADING,
                hudStatus = "LOADING MODELS...",
                paused = false,
                scrollOffset = 0,
                liveCached = true
            )
        }

        viewModelScope.launch(Dispatchers.IO) {
            if (!pipeline.isLoaded()) {
                val loaded = pipeline.loadAndWarmupModels { msg ->
                    _state.update { it.copy(hudStatus = msg, modelMessage = msg) }
                }
                if (loaded.isFailure) {
                    val err = loaded.exceptionOrNull()?.message ?: "Model load error"
                    _state.update { it.copy(recState = RecState.IDLE, hudStatus = "MODEL ERR") }
                    showToast(err.take(44))
                    return@launch
                }
            }

            pipeline.config = _state.value.pipelineConfig
            pipeline.micEnabled = _state.value.micEnabled
            val fileId = storage.openRecordingFile()
            val ok = pipeline.start()
            if (!ok) {
                storage.closeRecordingFile()
                _state.update { it.copy(recState = RecState.IDLE, hudStatus = "MIC ERR") }
                showToast("MIC INIT FAILED")
                return@launch
            }

            _state.update {
                it.copy(
                    recState = RecState.ACTIVE,
                    currentFileId = fileId,
                    currentFileBytes = 0L,
                    recElapsedSec = 0L,
                    hudStatus = "LISTENING"
                )
            }
            startRecTimer()
        }
    }

    fun stopRecording() {
        timerJob?.cancel()
        timerJob = null
        pipeline.stop()
        storage.closeRecordingFile()
        refreshStorage()
        _state.update {
            it.copy(
                recState = RecState.IDLE,
                paused = false,
                scrollOffset = 0,
                hudStatus = "IDLE",
                micLevelPct = 0,
                currentFileId = 0,
                currentFileBytes = 0L,
                recElapsedSec = 0L
            )
        }
    }

    fun togglePause() {
        if (_state.value.recState != RecState.ACTIVE) return
        val next = !_state.value.paused
        pipeline.paused = next
        _state.update { it.copy(paused = next, hudStatus = if (next) "PAUSED" else "LISTENING") }
    }

    fun toggleMic() {
        val next = !_state.value.micEnabled
        pipeline.micEnabled = next
        _state.update { it.copy(micEnabled = next) }
    }

    fun scrollHistory(older: Boolean) {
        _state.update { cur ->
            if (cur.recent.size <= 1) return@update cur
            val nextOffset = if (older) {
                (cur.scrollOffset + 1).coerceAtMost(cur.recent.lastIndex)
            } else {
                (cur.scrollOffset - 1).coerceAtLeast(0)
            }
            cur.copy(scrollOffset = nextOffset)
        }
    }

    fun jumpToLive() {
        _state.update { it.copy(scrollOffset = 0) }
    }

    fun updatePipelineConfig(transform: (TranslationPipeline.Config) -> TranslationPipeline.Config) {
        _state.update { cur ->
            val updated = transform(cur.pipelineConfig)
            pipeline.config = updated
            cur.copy(pipelineConfig = updated)
        }
    }

    /** Clears cached RAM views ONLY — never deletes saved .txt logs! */
    fun clearAllCache() {
        val keepRec = _state.value.recState != RecState.IDLE
        _state.update { cur ->
            cur.copy(
                activeText = if (keepRec) cur.activeText else "",
                hist0 = if (keepRec) cur.hist0 else "",
                hist1 = if (keepRec) cur.hist1 else "",
                recent = if (keepRec) cur.recent else emptyList(),
                scrollOffset = if (keepRec) cur.scrollOffset else 0,
                paused = if (keepRec) cur.paused else false,
                selectedFileIds = emptySet(),
                viewingFileId = null,
                viewingFileText = "",
                liveCached = keepRec,
                storageCached = false,
                settingsCached = false
            )
        }
        showToast("CACHE CLEARED (LOGS SAVED)")
    }

    fun toggleFileSelected(id: Int) {
        _state.update { cur ->
            val next = cur.selectedFileIds.toMutableSet()
            if (!next.add(id)) next.remove(id)
            cur.copy(selectedFileIds = next)
        }
    }

    fun selectAllFiles() {
        _state.update { cur ->
            val all = cur.storageFiles.map { it.id }.toSet()
            val next = if (cur.selectedFileIds.size == all.size && all.isNotEmpty()) emptySet() else all
            cur.copy(selectedFileIds = next)
        }
    }

    fun openFile(id: Int) {
        val text = storage.readFile(id)
        _state.update { it.copy(viewingFileId = id, viewingFileText = text) }
    }

    fun closeFileViewer() {
        _state.update { it.copy(viewingFileId = null, viewingFileText = "") }
    }

    fun deleteSelectedFiles() {
        val ids = _state.value.selectedFileIds
        if (ids.isEmpty()) {
            showToast("SELECT FILE(S) FIRST")
            return
        }
        storage.deleteFiles(ids)
        refreshStorage()
        showToast("DELETED ${ids.size} FILE(S)")
    }

    fun deleteViewedFile() {
        val id = _state.value.viewingFileId ?: return
        storage.deleteFiles(listOf(id))
        _state.update { it.copy(viewingFileId = null, viewingFileText = "") }
        refreshStorage()
        showToast("DELETED $id.txt")
    }

    fun buildShareIntentForFile(id: Int): Intent? {
        val uri = storage.getShareUri(context, id) ?: return null
        return Intent(Intent.ACTION_SEND).apply {
            type = "text/plain"
            putExtra(Intent.EXTRA_STREAM, uri)
            putExtra(Intent.EXTRA_SUBJECT, "Snyptr Translation Log $id.txt")
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
    }

    fun runSelfTest() {
        viewModelScope.launch(Dispatchers.IO) {
            val lines = mutableListOf<String>()
            var pass = 0
            var warn = 0
            var fail = 0

            // 1. Storage R/W
            val rwOk = storage.selfTestRW()
            val stats = storage.getStorageStats()
            if (rwOk) {
                pass++
                lines.add("[PASS] STORAGE: R/W OK (${stats.freeMB}MB free, ${stats.fileCount}/100)")
            } else {
                fail++
                lines.add("[FAIL] STORAGE: Write/read probe failed")
            }

            // 2. Dialect + Hinglish parity
            val dRes = DialectNormalizer.analyzeAndNormalize("哨卡要得，莫得问题")
            val hRes = HinglishTransliterator.hinglish("यह बहुत अच्छा है")
            if (dRes.normalized.contains("检查站") && hRes.contains("ACHHA")) {
                pass++
                lines.add("[PASS] NLP: Dialect+Hinglish OK ($hRes)")
            } else {
                fail++
                lines.add("[FAIL] NLP: Unexpected output (${dRes.normalized} / $hRes)")
            }

            // 3. Model files
            val ms = modelManager.inspect()
            if (ms.vadReady) {
                pass++; lines.add("[PASS] VAD: silero_vad.onnx ready")
            } else {
                warn++; lines.add("[WARN] VAD: missing vad/silero_vad.onnx")
            }
            if (ms.senseVoiceReady) {
                pass++; lines.add("[PASS] ASR: SenseVoice INT8 ready")
            } else {
                warn++; lines.add("[WARN] ASR: missing sensevoice model/tokens")
            }
            if (ms.nllbReady) {
                pass++; lines.add("[PASS] MT: Unified NLLB ONNX ready (KV=${ms.nllbKvCacheReady})")
            } else {
                warn++; lines.add("[WARN] MT: missing nllb onnx/vocab/merges")
            }

            // 4. Battery
            refreshBattery()
            val bp = _state.value.batteryPct
            if (bp >= 0) {
                pass++; lines.add("[PASS] POWER: Battery $bp%")
            } else {
                warn++; lines.add("[WARN] POWER: Battery level unavailable")
            }

            val summary = "$pass PASS, $warn WARN, $fail FAIL"
            _state.update {
                it.copy(
                    modelStatus = ms,
                    storageStats = stats,
                    selfTestSummary = summary,
                    selfTestLines = lines
                )
            }
        }
    }

    private fun startRecTimer() {
        timerJob?.cancel()
        timerJob = viewModelScope.launch {
            while (true) {
                delay(1000)
                val cur = _state.value
                if (cur.recState != RecState.ACTIVE) break
                if (!cur.paused) {
                    val rolled = storage.checkRollover()
                    val elapsed = (System.currentTimeMillis() - storage.chunkStartTimeMs()) / 1000L
                    _state.update {
                        it.copy(
                            recElapsedSec = elapsed.coerceAtLeast(0L),
                            currentFileId = storage.activeFileId(),
                            currentFileBytes = storage.activeFileBytes()
                        )
                    }
                    if (rolled) refreshStorage()
                }
            }
        }
    }

    private fun onIncomingSentence(text: String, telemetry: String) {
        val clean = text.trim()
        if (clean.isEmpty()) return
        if (_state.value.recState == RecState.ACTIVE && !_state.value.paused) {
            storage.appendSentence(clean)
        }
        _state.update { cur ->
            if (cur.paused && cur.recState == RecState.ACTIVE) return@update cur
            val nextHist0 = if (cur.activeText.isNotEmpty() && cur.activeText != clean) cur.activeText else cur.hist0
            val nextHist1 = if (cur.activeText.isNotEmpty() && cur.activeText != clean) cur.hist0 else cur.hist1
            val recentList = cur.recent.toMutableList()
            if (recentList.lastOrNull() != clean) {
                if (recentList.size >= 20) recentList.removeAt(0)
                recentList.add(clean)
            }
            val nextScroll = if (cur.scrollOffset > 0 && cur.scrollOffset + 1 < recentList.size) {
                cur.scrollOffset + 1
            } else {
                cur.scrollOffset
            }
            cur.copy(
                activeText = clean,
                hist0 = nextHist0,
                hist1 = nextHist1,
                recent = recentList,
                scrollOffset = nextScroll,
                currentFileId = storage.activeFileId(),
                currentFileBytes = storage.activeFileBytes(),
                lastTelemetry = telemetry,
                liveCached = true
            )
        }
    }

    override fun onCleared() {
        timerJob?.cancel()
        toastJob?.cancel()
        pipeline.close()
        super.onCleared()
    }
}
