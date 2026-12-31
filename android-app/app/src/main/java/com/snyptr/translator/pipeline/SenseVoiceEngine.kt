package com.snyptr.translator.pipeline

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.Closeable
import java.io.File
import java.nio.FloatBuffer
import java.nio.IntBuffer
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.ln
import kotlin.math.log10
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow

/**
 * Pure-Kotlin + ONNX Runtime SenseVoiceSmall INT8 ASR engine.
 * Computes exact Kaldi-style 80-dim Mel Fbank -> LFR(7, 6) -> CMVN -> ONNX -> CTC decode.
 * Matches models/sensevoice/model.int8.onnx metadata & sherpa-onnx tokens.txt.
 */
class SenseVoiceEngine(
    private val env: OrtEnvironment,
    modelPath: String,
    tokensPath: String,
    numThreads: Int = 4
) : Closeable {

    data class AsrResult(
        val text: String,
        val langTag: String,
        val eventTag: String,
        val emotionTag: String
    )

    private val session: OrtSession
    private val tokens: Array<String>
    private val negMean: FloatArray
    private val invStddev: FloatArray
    private val lfrWindow: Int
    private val lfrShift: Int
    private val langAutoId: Int
    private val langZhId: Int
    private val langYueId: Int
    private val withItnId: Int

    // Kaldi 80-dim Fbank constants (16 kHz, 25 ms frame, 10 ms shift)
    private val sr = 16000
    private val frameLen = 400
    private val frameShift = 160
    private val fftSize = 512
    private val numMelBins = 80
    private val hammingWindow: FloatArray
    private val melFilters: Array<FloatArray>
    private val melStartBin: IntArray
    private val melEndBin: IntArray

    init {
        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(numThreads)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }
        session = env.createSession(modelPath, opts)
        val meta = session.metadata.customMetadata

        lfrWindow = meta["lfr_window_size"]?.toIntOrNull() ?: 7
        lfrShift = meta["lfr_window_shift"]?.toIntOrNull() ?: 6
        langAutoId = meta["lang_auto"]?.toIntOrNull() ?: 0
        langZhId = meta["lang_zh"]?.toIntOrNull() ?: 3
        langYueId = meta["lang_yue"]?.toIntOrNull() ?: 7
        withItnId = meta["with_itn"]?.toIntOrNull() ?: 14
        negMean = parseFloatList(meta["neg_mean"] ?: "", lfrWindow * numMelBins, 0f)
        invStddev = parseFloatList(meta["inv_stddev"] ?: "", lfrWindow * numMelBins, 1f)

        val tokenList = ArrayList<String>(25100)
        File(tokensPath).forEachLine(Charsets.UTF_8) { line ->
            val sp = line.lastIndexOf(' ')
            if (sp > 0) {
                val tok = line.substring(0, sp)
                val id = line.substring(sp + 1).trim().toIntOrNull()
                if (id != null) {
                    while (tokenList.size <= id) tokenList.add("")
                    tokenList[id] = tok
                }
            }
        }
        tokens = tokenList.toTypedArray()

        // Hamming window (periodic=false Kaldi style)
        hammingWindow = FloatArray(frameLen) { i ->
            (0.54 - 0.46 * cos(2.0 * PI * i / (frameLen - 1))).toFloat()
        }

        // 80 triangular Mel filters (20 Hz .. 8000 Hz)
        val lowMel = hzToMel(20.0)
        val highMel = hzToMel(sr / 2.0)
        val melPoints = DoubleArray(numMelBins + 2) { i ->
            lowMel + (highMel - lowMel) * i / (numMelBins + 1)
        }
        val numBins = fftSize / 2 + 1
        melFilters = Array(numMelBins) { FloatArray(numBins) }
        melStartBin = IntArray(numMelBins)
        melEndBin = IntArray(numMelBins)
        for (m in 0 until numMelBins) {
            val fLeft = melPoints[m]
            val fCenter = melPoints[m + 1]
            val fRight = melPoints[m + 2]
            var first = numBins
            var last = 0
            for (k in 0 until numBins) {
                val freq = k.toDouble() * sr / fftSize
                val mel = hzToMel(freq)
                val w = when {
                    mel < fLeft || mel > fRight -> 0.0
                    mel <= fCenter -> (mel - fLeft) / max(1e-9, fCenter - fLeft)
                    else -> (fRight - mel) / max(1e-9, fRight - fCenter)
                }
                if (w > 0.0) {
                    melFilters[m][k] = w.toFloat()
                    if (k < first) first = k
                    if (k > last) last = k
                }
            }
            melStartBin[m] = first
            melEndBin[m] = last
        }
    }

    private fun hzToMel(hz: Double): Double = 1127.0 * ln(1.0 + hz / 700.0)

    private fun parseFloatList(raw: String, expected: Int, defaultVal: Float): FloatArray {
        val out = FloatArray(expected) { defaultVal }
        if (raw.isBlank()) return out
        val parts = raw.split(',', ' ', '\t', '\n').filter { it.isNotBlank() }
        val limit = min(expected, parts.size)
        for (i in 0 until limit) {
            out[i] = parts[i].toFloatOrNull() ?: defaultVal
        }
        return out
    }

    private fun extractFbankAndLfr(audio: FloatArray): Pair<FloatArray, Int> {
        // Scale [-1, 1] float audio to int16 amplitude domain (SenseVoice normalize_samples=0)
        val nSamples = max(frameLen, audio.size)
        val scaled = FloatArray(nSamples)
        for (i in audio.indices) {
            scaled[i] = audio[i] * 32768f
        }

        val numFrames = max(1, (nSamples - frameLen) / frameShift + 1)
        val fbank = FloatArray(numFrames * numMelBins)
        val re = DoubleArray(fftSize)
        val im = DoubleArray(fftSize)
        val power = FloatArray(fftSize / 2 + 1)

        for (f in 0 until numFrames) {
            val offset = f * frameShift
            var mean = 0.0
            for (i in 0 until frameLen) mean += scaled[offset + i]
            mean /= frameLen

            re.fill(0.0)
            im.fill(0.0)
            var prev = scaled[offset] - mean
            for (i in 0 until frameLen) {
                val cur = scaled[offset + i] - mean
                val preEmph = if (i == 0) cur * 0.03 else (cur - 0.97 * prev)
                prev = cur
                re[i] = preEmph * hammingWindow[i]
            }
            AcousticGates.fftInPlace(re, im, inverse = false)
            for (k in 0..fftSize / 2) {
                power[k] = (re[k] * re[k] + im[k] * im[k]).toFloat()
            }

            val rowBase = f * numMelBins
            for (m in 0 until numMelBins) {
                var e = 0f
                val filt = melFilters[m]
                val sBin = melStartBin[m]
                val eBin = melEndBin[m]
                for (k in sBin..eBin) {
                    e += power[k] * filt[k]
                }
                fbank[rowBase + m] = ln(max(e, 1e-10f))
            }
        }

        // Apply LFR (window=7, shift=6) with left-padding of 3 copies of frame 0
        val featDim = lfrWindow * numMelBins
        val leftPad = (lfrWindow - 1) / 2
        val paddedFrames = numFrames + leftPad
        val lfrFrames = max(1, (paddedFrames - lfrWindow + lfrShift - 1) / lfrShift + 1)
        val out = FloatArray(lfrFrames * featDim)

        for (t in 0 until lfrFrames) {
            val dstBase = t * featDim
            val startPadded = t * lfrShift
            for (w in 0 until lfrWindow) {
                val rawIdx = (startPadded + w - leftPad).coerceIn(0, numFrames - 1)
                val srcBase = rawIdx * numMelBins
                val wBase = dstBase + w * numMelBins
                for (m in 0 until numMelBins) {
                    val v = fbank[srcBase + m]
                    val cmvnIdx = w * numMelBins + m
                    out[wBase + m] = (v + negMean[cmvnIdx]) * invStddev[cmvnIdx]
                }
            }
        }
        return out to lfrFrames
    }

    @Synchronized
    fun transcribe(audio16k: FloatArray, language: String = "auto"): AsrResult {
        if (audio16k.size < 1600) {
            return AsrResult("", "", "", "")
        }
        val (features, tLen) = extractFbankAndLfr(audio16k)
        val featDim = lfrWindow * numMelBins
        val langId = when (language.lowercase()) {
            "zh" -> langZhId
            "yue" -> langYueId
            else -> langAutoId
        }

        val xTensor = OnnxTensor.createTensor(
            env, FloatBuffer.wrap(features), longArrayOf(1, tLen.toLong(), featDim.toLong())
        )
        val lenTensor = OnnxTensor.createTensor(env, IntBuffer.wrap(intArrayOf(tLen)), longArrayOf(1))
        val langTensor = OnnxTensor.createTensor(env, IntBuffer.wrap(intArrayOf(langId)), longArrayOf(1))
        val itnTensor = OnnxTensor.createTensor(env, IntBuffer.wrap(intArrayOf(withItnId)), longArrayOf(1))

        try {
            val inputs = mapOf(
                "x" to xTensor,
                "x_length" to lenTensor,
                "language" to langTensor,
                "text_norm" to itnTensor
            )
            session.run(inputs).use { result ->
                @Suppress("UNCHECKED_CAST")
                val logits = (result.get(0).value as Array<Array<FloatArray>>)[0]
                return ctcDecode(logits)
            }
        } finally {
            xTensor.close()
            lenTensor.close()
            langTensor.close()
            itnTensor.close()
        }
    }

    private fun ctcDecode(logits: Array<FloatArray>): AsrResult {
        val tLen = logits.size
        if (tLen == 0) return AsrResult("", "", "", "")

        fun argmax(row: FloatArray): Int {
            var bestIdx = 0
            var bestVal = Float.NEGATIVE_INFINITY
            for (i in row.indices) {
                if (row[i] > bestVal) {
                    bestVal = row[i]
                    bestIdx = i
                }
            }
            return bestIdx
        }

        fun tokenOf(id: Int): String = if (id in tokens.indices) tokens[id] else ""

        // SenseVoice CTC header: 0=lang, 1=emotion, 2=event, 3=itn
        val langTag = if (tLen > 0) tokenOf(argmax(logits[0])) else ""
        val emotionTag = if (tLen > 1) tokenOf(argmax(logits[1])) else ""
        val eventTag = if (tLen > 2) tokenOf(argmax(logits[2])) else ""

        val sb = StringBuilder()
        var prevId = -1
        for (t in 4 until tLen) {
            val id = argmax(logits[t])
            if (id != 0 && id != prevId) {
                val tok = tokenOf(id)
                if (!tok.startsWith("<|") && tok != "<unk>" && tok != "<s>" && tok != "</s>") {
                    sb.append(tok)
                }
            }
            prevId = id
        }
        val text = sb.toString().replace('▁', ' ').trim()
        return AsrResult(
            text = text,
            langTag = langTag,
            eventTag = eventTag,
            emotionTag = emotionTag
        )
    }

    override fun close() {
        session.close()
    }
}
