package com.snyptr.translator.pipeline

import ai.onnxruntime.OrtEnvironment
import com.snyptr.translator.storage.ModelManager
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.channels.BufferOverflow
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import java.io.Closeable
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.roundToInt

/**
 * Exact 1:1 Kotlin port of the low-latency 3-stage streaming pipeline in src/lcd_main.py:
 *   Stage 1: AudioRecord (16 kHz / 512 samples) + Silero VAD v4
 *   Stage 2: Acoustic gate + fast FFT denoiser + SenseVoiceSmall INT8 ASR
 *   Stage 3: DialectNormalizer + unified NLLB ONNX (direct ZH->HI greedy default) + Hinglish
 */
class TranslationPipeline(
    private val modelManager: ModelManager,
    private val onStatus: (String) -> Unit,
    private val onSentence: (finalText: String, telemetry: String) -> Unit,
    private val onMicLevel: (pct: Int, peakInt16: Int) -> Unit,
    private val onDiagnostic: (String) -> Unit
) : Closeable {

    data class Config(
        val outMode: String = "hinglish",       // "hinglish" | "en"
        val srcMode: String = "zh",             // "zh" | "auto"
        val silenceSec: Float = 0.24f,
        val maxUttSec: Float = 2.2f,
        val overlapSec: Float = 0.16f,
        val vadThresh: Float = 0.32f,
        val fastDenoise: Boolean = true,
        val acousticGate: Boolean = true,
        val pivotZh: Boolean = false,
        val pivotYue: Boolean = false
    )

    private data class SegmentItem(
        val audio: FloatArray,
        val isRollover: Boolean,
        val emitMs: Long,
        val floorRms: Float
    )

    private data class AsrItem(
        val kind: String,
        val text: String,
        val langTag: String,
        val isRollover: Boolean,
        val emitMs: Long
    )

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val audioCapture = AudioCaptureController()
    private var vad: SileroVadEngine? = null
    private var asr: SenseVoiceEngine? = null
    private var mt: NllbTranslatorEngine? = null
    private var loaded = false

    private var scope: CoroutineScope? = null
    private var runJob: Job? = null

    @Volatile
    var config: Config = Config()

    @Volatile
    var micEnabled: Boolean = true

    @Volatile
    var paused: Boolean = false

    @Volatile
    private var running = false

    fun isLoaded(): Boolean = loaded
    fun isRunning(): Boolean = running

    fun loadAndWarmupModels(onProgress: (String) -> Unit): Result<Unit> {
        return runCatching {
            val status = modelManager.inspect()
            check(status.allReady) {
                "Missing model files: ${status.missingFiles.joinToString(", ")}"
            }

            closeEngines()
            val root = modelManager.modelsRoot()
            val cores = max(2, Runtime.getRuntime().availableProcessors())
            val asrThreads = if (cores <= 6) 2 else 4
            val mtThreads = if (cores <= 6) 3 else 4

            onProgress("Loading Silero VAD...")
            vad = SileroVadEngine(env, modelManager.vadFile(root).absolutePath, numThreads = 2)
            vad?.predict(FloatArray(512))
            vad?.reset()

            onProgress("Loading SenseVoice ASR...")
            asr = SenseVoiceEngine(
                env,
                modelManager.senseVoiceModelFile(root).absolutePath,
                modelManager.senseVoiceTokensFile(root).absolutePath,
                numThreads = asrThreads
            )
            asr?.transcribe(FloatArray(8000), "auto")

            onProgress("Loading Unified NLLB MT...")
            mt = NllbTranslatorEngine(env, modelManager.nllbDir(root), numThreads = mtThreads)
            mt?.translateFrom("你好。", "zho_Hans", "hin_Deva", maxDecodingLength = 12)

            loaded = true
            onProgress("Models ready")
        }
    }

    fun start(): Boolean {
        if (running) return true
        if (!loaded) return false
        if (!audioCapture.start()) {
            onDiagnostic("[MIC ERR] AudioRecord failed to initialize")
            return false
        }

        running = true
        paused = false
        val localScope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
        scope = localScope

        val segCh = Channel<SegmentItem>(capacity = 4, onBufferOverflow = BufferOverflow.DROP_OLDEST)
        val asrCh = Channel<AsrItem>(capacity = 4, onBufferOverflow = BufferOverflow.DROP_OLDEST)
        val bps = AudioCaptureController.SAMPLE_RATE.toFloat() / AudioCaptureController.BLOCK_SAMPLES

        val cfg = config
        val preRollFrames = 5
        val overlapFrames = max(1, (cfg.overlapSec * bps).roundToInt())
        val silFrames = max(4, (cfg.silenceSec * bps).roundToInt())
        val maxFrames = max(16, (cfg.maxUttSec * bps).roundToInt())
        val minFrames = 6
        val softFrames = max(minFrames + 4, (cfg.maxUttSec * 0.55f * bps).roundToInt())
        val onsetThresh = max(cfg.vadThresh, 0.45f)
        val sustainThresh = max(cfg.vadThresh, 0.35f)
        val onsetDebounce = 2
        val minDensity = 0.20f

        onStatus("LISTENING")

        runJob = localScope.launch {
            // Stage 2: Acoustic Gate + Fast FFT Denoise + SenseVoice ASR
            val asrJob = launch(Dispatchers.Default) {
                for (seg in segCh) {
                    if (paused) continue
                    try {
                        val curCfg = config
                        if (curCfg.acousticGate) {
                            val g = AcousticGates.passesAcousticGate(seg.audio, seg.floorRms)
                            if (!g.ok) {
                                onDiagnostic("[GATE] ${g.reason}")
                                continue
                            }
                        }
                        val sig = if (curCfg.fastDenoise) {
                            AcousticGates.fastDenoise16k(seg.audio, AudioCaptureController.SAMPLE_RATE, seg.floorRms)
                        } else {
                            seg.audio
                        }
                        var peak = 0f
                        for (v in sig) {
                            val a = abs(v)
                            if (a > peak) peak = a
                        }
                        if (peak < 1e-4f) continue
                        val normSig = FloatArray(sig.size) { i -> sig[i] / peak * 0.8f }

                        val res = asr?.transcribe(normSig, language = "auto") ?: continue
                        val cleaned = res.text.replace(Regex("""\s+"""), " ").trim()
                        if (cleaned.isEmpty()) continue

                        val kind: String
                        if (curCfg.srcMode == "zh") {
                            val zg = AcousticGates.checkZhGate(cleaned, res.langTag, res.eventTag)
                            if (!zg.ok) {
                                onDiagnostic("[DROP] ${zg.reason} [${res.langTag}]: $cleaned")
                                continue
                            }
                            kind = "zh"
                        } else {
                            kind = when {
                                AcousticGates.isValidChinese(cleaned, res.langTag, res.eventTag) -> "zh"
                                cleaned.any { it in 'a'..'z' || it in 'A'..'Z' } -> "en"
                                else -> continue
                            }
                        }

                        asrCh.trySend(AsrItem(kind, cleaned, res.langTag, seg.isRollover, seg.emitMs))
                    } catch (e: Exception) {
                        onDiagnostic("[ASR ERR] ${e.message}")
                    }
                }
            }

            // Stage 3: Dialect Normalizer + Unified NLLB MT + Hinglish Transliteration
            val mtJob = launch(Dispatchers.Default) {
                var prevZh = ""
                var sentCount = 0
                for (item in asrCh) {
                    if (paused) continue
                    try {
                        val curCfg = config
                        val tMt0 = System.currentTimeMillis()
                        val final: String
                        val info: String

                        if (item.kind == "zh") {
                            var srcText = item.text
                            if (item.isRollover && prevZh.isNotEmpty()) {
                                srcText = NllbTranslatorEngine.stripRolloverOverlap(prevZh, srcText, 5)
                                if (srcText.isEmpty()) continue
                            }
                            prevZh = srcText

                            val tr = mt?.translateChinese(
                                srcText,
                                item.langTag,
                                curCfg.outMode,
                                pivotYue = curCfg.pivotYue,
                                pivotZh = curCfg.pivotZh
                            ) ?: continue

                            if (tr.rawOut.none { it.isLetterOrDigit() || it.code >= 0x0900 }) continue
                            final = if (curCfg.outMode == "hinglish") {
                                HinglishTransliterator.hinglish(tr.rawOut, sourceChinese = srcText)
                            } else {
                                tr.rawOut.uppercase()
                            }
                            if (final.isEmpty()) continue

                            val mtMs = System.currentTimeMillis() - tMt0
                            val totMs = System.currentTimeMillis() - item.emitMs
                            sentCount++
                            val dSum = if (tr.detected.isNotEmpty()) {
                                " | ${DialectNormalizer.getDialectSummary(tr.detected)}"
                            } else ""
                            info = "#$sentCount [${tr.route}] [tot=${totMs}ms mt=${mtMs}ms]$dSum $srcText"
                        } else {
                            prevZh = ""
                            if (curCfg.outMode == "en") {
                                final = item.text.uppercase()
                                val totMs = System.currentTimeMillis() - item.emitMs
                                sentCount++
                                info = "#$sentCount [EN] [tot=${totMs}ms] $final"
                            } else {
                                val raw = mt?.translateFrom(item.text, "eng_Latn", "hin_Deva") ?: continue
                                final = HinglishTransliterator.hinglish(raw)
                                if (final.isEmpty()) continue
                                val mtMs = System.currentTimeMillis() - tMt0
                                val totMs = System.currentTimeMillis() - item.emitMs
                                sentCount++
                                info = "#$sentCount [EN->HI] [tot=${totMs}ms mt=${mtMs}ms] ${item.text}"
                            }
                        }

                        onSentence(final, info)
                        onDiagnostic(info)
                        onStatus("LISTENING")
                    } catch (e: Exception) {
                        onDiagnostic("[MT ERR] ${e.message}")
                    }
                }
            }

            // Stage 1: Real-time AudioRecord + Silero VAD loop
            val vadEngine = vad
            val preRoll = ArrayDeque<FloatArray>(preRollFrames + 1)
            val active = ArrayList<FloatArray>(maxFrames + 2)
            var inSpeech = false
            var inRollover = false
            var silenceFrames = 0
            var onsetStreak = 0
            var speechFrames = 0
            var noiseFloorRms = 0.003f

            while (isActive && running) {
                val frame = audioCapture.readBlock(micEnabled = micEnabled && !paused) ?: break
                onMicLevel(audioCapture.vuPercent(), audioCapture.lastPeakInt16)
                if (paused) {
                    if (inSpeech) {
                        active.clear()
                        preRoll.clear()
                        inSpeech = false
                        inRollover = false
                        silenceFrames = 0
                        onsetStreak = 0
                        speechFrames = 0
                        vadEngine?.reset()
                    }
                    continue
                }

                val level = AcousticGates.rms(frame)
                val prob = vadEngine?.predict(frame) ?: 0f

                if (!inSpeech) {
                    if (prob < 0.35f) {
                        noiseFloorRms = 0.96f * noiseFloorRms + 0.04f * level
                    }
                    if (preRoll.size >= preRollFrames) preRoll.removeFirst()
                    preRoll.addLast(frame)

                    val onsetMinRms = max(0.004f, noiseFloorRms * 1.45f)
                    if (prob >= onsetThresh && level >= onsetMinRms) {
                        onsetStreak++
                        if (onsetStreak >= onsetDebounce) {
                            inSpeech = true
                            inRollover = false
                            onsetStreak = 0
                            silenceFrames = 0
                            speechFrames = onsetDebounce
                            active.clear()
                            active.addAll(preRoll)
                            preRoll.clear()
                            onStatus("SPEAKING")
                        }
                    } else {
                        onsetStreak = 0
                    }
                } else {
                    active.add(frame)
                    if (prob >= sustainThresh) {
                        silenceFrames = 0
                        speechFrames++
                    } else {
                        silenceFrames++
                    }

                    val reachedEnd = silenceFrames >= silFrames
                    val reachedMax = active.size >= maxFrames
                    val softHit = (active.size >= softFrames) && (silenceFrames >= 3)

                    if (reachedEnd || reachedMax || softHit) {
                        val density = speechFrames.toFloat() / max(active.size, 1)
                        if (active.size >= minFrames && density >= minDensity) {
                            val totalSamples = active.sumOf { it.size }
                            val joined = FloatArray(totalSamples)
                            var pos = 0
                            for (f in active) {
                                System.arraycopy(f, 0, joined, pos, f.size)
                                pos += f.size
                            }
                            segCh.trySend(
                                SegmentItem(
                                    audio = joined,
                                    isRollover = inRollover,
                                    emitMs = System.currentTimeMillis(),
                                    floorRms = noiseFloorRms
                                )
                            )
                        }

                        if (reachedEnd) {
                            active.clear()
                            inSpeech = false
                            inRollover = false
                            silenceFrames = 0
                            speechFrames = 0
                            vadEngine?.reset()
                            onStatus("LISTENING")
                        } else {
                            val keep = active.takeLast(overlapFrames)
                            active.clear()
                            active.addAll(keep)
                            speechFrames = active.size
                            silenceFrames = 0
                            inRollover = true
                        }
                    }
                }
            }

            segCh.close()
            asrCh.close()
            asrJob.cancel()
            mtJob.cancel()
        }

        return true
    }

    fun stop() {
        running = false
        audioCapture.stop()
        runJob?.cancel()
        runJob = null
        scope?.cancel()
        scope = null
        vad?.reset()
        onMicLevel(0, 0)
        onStatus("IDLE")
    }

    private fun closeEngines() {
        loaded = false
        vad?.close()
        vad = null
        asr?.close()
        asr = null
        mt?.close()
        mt = null
    }

    override fun close() {
        stop()
        closeEngines()
    }
}
