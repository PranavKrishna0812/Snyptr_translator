package com.snyptr.translator.pipeline

import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Pure-Kotlin 1:1 port of src/gates.py.
 * Acoustic energy/band gate, fast FFT bandpass + Wiener noise-floor suppression,
 * and Chinese/dialect transcript validation gate.
 */
object AcousticGates {

    val CHINESE_DIALECT_TAGS = setOf("", "zh", "yue", "minnan", "wuyu", "dialect")
    val NOISE_EVENT_TAGS = setOf(
        "bgm", "laughter", "applause", "cry", "sneeze", "breath", "cough", "speech_noise"
    )
    private val FILLER_CHARS = "哈啊嗯哦呃噢唉喂嘛呀呢吧啦嘅系吗嘿哼诶喔的了".toSet()

    fun normalizeTag(tag: String?): String {
        return (tag ?: "").trim().trim('<', '|', '>').lowercase()
    }

    fun isHan(ch: Char): Boolean {
        val o = ch.code
        return (o in 0x4E00..0x9FFF) || (o in 0x3400..0x4DBF) || (o in 0xF900..0xFAFF)
    }

    fun rms(samples: FloatArray): Float {
        if (samples.isEmpty()) return 0f
        var sumSq = 0.0
        for (v in samples) sumSq += v.toDouble() * v.toDouble()
        return sqrt(sumSq / samples.size).toFloat()
    }

    fun nextPow2(n: Int): Int {
        var p = 1
        while (p < n) p = p shl 1
        return p
    }

    /**
     * In-place iterative radix-2 Cooley-Tukey FFT.
     * re and im must have identical power-of-two length.
     */
    fun fftInPlace(re: DoubleArray, im: DoubleArray, inverse: Boolean = false) {
        val n = re.size
        var j = 0
        for (i in 1 until n) {
            var bit = n shr 1
            while ((j and bit) != 0) {
                j = j xor bit
                bit = bit shr 1
            }
            j = j xor bit
            if (i < j) {
                val tr = re[i]; re[i] = re[j]; re[j] = tr
                val ti = im[i]; im[i] = im[j]; im[j] = ti
            }
        }
        var len = 2
        val sign = if (inverse) 1.0 else -1.0
        while (len <= n) {
            val ang = sign * 2.0 * PI / len
            val wlenRe = cos(ang)
            val wlenIm = sin(ang)
            val half = len shr 1
            var i = 0
            while (i < n) {
                var wRe = 1.0
                var wIm = 0.0
                for (k in 0 until half) {
                    val uRe = re[i + k]
                    val uIm = im[i + k]
                    val vRe = re[i + k + half] * wRe - im[i + k + half] * wIm
                    val vIm = re[i + k + half] * wIm + im[i + k + half] * wRe
                    re[i + k] = uRe + vRe
                    im[i + k] = uIm + vIm
                    re[i + k + half] = uRe - vRe
                    im[i + k + half] = uIm - vIm
                    val nwRe = wRe * wlenRe - wIm * wlenIm
                    wIm = wRe * wlenIm + wIm * wlenRe
                    wRe = nwRe
                }
                i += len
            }
            len = len shl 1
        }
        if (inverse) {
            val invN = 1.0 / n
            for (i in 0 until n) {
                re[i] *= invN
                im[i] *= invN
            }
        }
    }

    /** Fraction of spectral energy inside the 200-3500 Hz human speech band. */
    fun speechBandEnergyRatio(samples: FloatArray, sr: Int = 16000): Float {
        val n = samples.size
        if (n < 256) return 0f
        val fftSize = nextPow2(n)
        val re = DoubleArray(fftSize)
        val im = DoubleArray(fftSize)
        val denom = max(1, n - 1).toDouble()
        for (i in 0 until n) {
            val hann = 0.5 - 0.5 * cos(2.0 * PI * i / denom)
            re[i] = samples[i].toDouble() * hann
        }
        fftInPlace(re, im, inverse = false)

        val half = fftSize / 2
        var total = 0.0
        var speech = 0.0
        val binHz = sr.toDouble() / fftSize.toDouble()
        for (k in 0..half) {
            val p = re[k] * re[k] + im[k] * im[k]
            total += p
            val f = k * binHz
            if (f in 200.0..3500.0) {
                speech += p
            }
        }
        if (total <= 1e-12) return 0f
        return (speech / total).toFloat()
    }

    data class GateResult(val ok: Boolean, val reason: String, val ratio: Float = 0f)

    /** Reject too-short clips, dead/low-SNR segments, and out-of-band hum or whistles. */
    fun passesAcousticGate(
        audio16k: FloatArray,
        noiseFloorRms: Float = 0f,
        minBandRatio: Float = 0.25f
    ): GateResult {
        if (audio16k.size < 3200) {
            return GateResult(false, "segment_too_short")
        }
        val rmsVal = rms(audio16k)
        var peak = 0f
        for (v in audio16k) {
            val a = if (v < 0f) -v else v
            if (a > peak) peak = a
        }
        val minRms = max(0.004f, noiseFloorRms * 1.35f)
        if (rmsVal < minRms || peak < 0.015f) {
            return GateResult(false, "low_snr (rms=${"%.4f".format(rmsVal)}, peak=${"%.4f".format(peak)})")
        }
        val bandRatio = speechBandEnergyRatio(audio16k, 16000)
        if (bandRatio < minBandRatio) {
            return GateResult(false, "non_speech_band (ratio=${"%.2f".format(bandRatio)})", bandRatio)
        }
        return GateResult(true, "ok", bandRatio)
    }

    /** Fast FFT bandpass (140-6500 Hz) + gentle Wiener noise-floor suppression. */
    fun fastDenoise16k(
        audio16k: FloatArray,
        sr: Int = 16000,
        noiseFloorRms: Float = 0f
    ): FloatArray {
        val n = audio16k.size
        if (n < 256) return audio16k.copyOf()

        var mean = 0.0
        for (v in audio16k) mean += v
        mean /= n

        val fftSize = nextPow2(n)
        val re = DoubleArray(fftSize)
        val im = DoubleArray(fftSize)
        for (i in 0 until n) re[i] = audio16k[i] - mean
        fftInPlace(re, im, inverse = false)

        val binHz = sr.toDouble() / fftSize.toDouble()
        val estNoise = noiseFloorRms.toDouble() * sqrt(fftSize.toDouble()) * 0.55
        val noisePow = estNoise * estNoise
        val half = fftSize / 2

        for (k in 0..half) {
            val f = k * binHz
            var mask = when {
                f < 140.0 -> 0.05
                f < 200.0 -> 0.05 + 0.95 * ((f - 140.0) / 60.0)
                f <= 5500.0 -> 1.0
                f <= 6500.0 -> 1.0 - 0.75 * ((f - 5500.0) / 1000.0)
                else -> 0.25
            }
            if (noiseFloorRms > 0f) {
                val power = re[k] * re[k] + im[k] * im[k]
                val wiener = max(0.15, (power - noisePow) / (power + 1e-12))
                mask *= wiener
            }
            re[k] *= mask
            im[k] *= mask
            if (k in 1 until half) {
                re[fftSize - k] *= mask
                im[fftSize - k] *= mask
            }
        }
        fftInPlace(re, im, inverse = true)
        return FloatArray(n) { i -> re[i].toFloat() }
    }

    /** Validate that an ASR result is genuine Chinese/dialect speech rather than noise or hallucination. */
    fun checkZhGate(
        text: String,
        langTag: String = "",
        eventTag: String = "",
        minRatio: Float = 0.65f,
        minChars: Int = 2
    ): GateResult {
        val ev = normalizeTag(eventTag)
        if (ev in NOISE_EVENT_TAGS) {
            return GateResult(false, "noise_event ($ev)", 0f)
        }
        if (text.isBlank()) {
            return GateResult(false, "empty_transcript", 0f)
        }

        val lang = normalizeTag(langTag)
        var zhCnt = 0
        var nonFiller = 0
        var latinCnt = 0
        var total = 0
        var prev = '\u0000'
        var run = 0
        var maxRun = 0

        for (ch in text) {
            when {
                isHan(ch) -> {
                    zhCnt++
                    total++
                    if (ch !in FILLER_CHARS) nonFiller++
                    run = if (ch == prev) run + 1 else 1
                    prev = ch
                    if (run > maxRun) maxRun = run
                }
                ch.isLetter() -> {
                    total++
                    prev = '\u0000'
                    run = 0
                    if (ch in 'a'..'z' || ch in 'A'..'Z') latinCnt++
                }
                else -> {
                    prev = '\u0000'
                    run = 0
                }
            }
        }

        // Allow pure-Chinese text (e.g. '什么名？') even if SenseVoice mis-tags short speech as <|en|>
        if (lang !in CHINESE_DIALECT_TAGS && !(zhCnt >= 2 && latinCnt == 0)) {
            return GateResult(false, "non_zh_lang ($lang)", 0f)
        }
        if (total == 0 || zhCnt < minChars || nonFiller < 1) {
            return GateResult(false, "too_short_or_filler_only", 0f)
        }
        val ratio = zhCnt.toFloat() / total.toFloat()
        if (latinCnt >= 2) {
            return GateResult(false, "non_chinese_latin_leakage", ratio)
        }
        if (maxRun >= 3) {
            return GateResult(false, "repeated_char_hallucination", ratio)
        }
        if (ratio < minRatio) {
            return GateResult(false, "low_zh_ratio (${"%.2f".format(ratio)})", ratio)
        }
        return GateResult(true, "ok", ratio)
    }

    fun isValidChinese(text: String, langTag: String = "", eventTag: String = ""): Boolean {
        return checkZhGate(text, langTag, eventTag).ok
    }
}
