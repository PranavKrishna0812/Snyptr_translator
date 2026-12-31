package com.snyptr.translator.pipeline

import android.annotation.SuppressLint
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * 16 kHz mono PCM16 AudioRecord capture producing 512-sample (32 ms) float blocks.
 * Includes the same DC-blocking high-pass filter & sqrt VU meter scaling as the ESP32-P4 firmware.
 */
class AudioCaptureController {
    companion object {
        const val SAMPLE_RATE = 16000
        const val BLOCK_SAMPLES = 512
    }

    private var recorder: AudioRecord? = null
    private val pcmBuf = ShortArray(BLOCK_SAMPLES)
    private var hpPrevX = 0
    private var hpPrevY = 0

    @Volatile
    var lastPeakInt16: Int = 0
        private set

    @SuppressLint("MissingPermission")
    fun start(): Boolean {
        if (recorder != null) return true
        val minBuf = AudioRecord.getMinBufferSize(
            SAMPLE_RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT
        )
        if (minBuf <= 0) return false
        val bufBytes = max(minBuf, BLOCK_SAMPLES * 2 * 6)
        val rec = AudioRecord(
            MediaRecorder.AudioSource.VOICE_RECOGNITION,
            SAMPLE_RATE,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
            bufBytes
        )
        if (rec.state != AudioRecord.STATE_INITIALIZED) {
            rec.release()
            return false
        }
        hpPrevX = 0
        hpPrevY = 0
        rec.startRecording()
        recorder = rec
        return true
    }

    /**
     * Reads one 512-sample (32 ms) block and returns normalized float32 [-1, 1],
     * or null if stopped/error. Applies ESP32-P4 DC-blocking high-pass filter.
     */
    fun readBlock(micEnabled: Boolean = true): FloatArray? {
        val rec = recorder ?: return null
        var filled = 0
        while (filled < BLOCK_SAMPLES) {
            val n = rec.read(pcmBuf, filled, BLOCK_SAMPLES - filled)
            if (n <= 0) return null
            filled += n
        }
        val out = FloatArray(BLOCK_SAMPLES)
        var peak = 0
        var sum = 0.0
        for (i in 0 until BLOCK_SAMPLES) {
            val x = pcmBuf[i].toInt()
            val y = (x - hpPrevX + ((hpPrevY * 252) shr 8)).coerceIn(-32768, 32767)
            hpPrevX = x
            hpPrevY = y
            val mag = abs(y)
            if (mag > peak) peak = mag
            val s = if (micEnabled) y / 32768f else 0f
            out[i] = s
            sum += s
        }
        lastPeakInt16 = if (micEnabled) peak else 0
        val mean = (sum / BLOCK_SAMPLES).toFloat()
        for (i in 0 until BLOCK_SAMPLES) out[i] -= mean
        return out
    }

    fun vuPercent(scaleDivisor: Float = 12000f): Int {
        val norm = min(1f, sqrt(lastPeakInt16.toFloat() / scaleDivisor))
        return (norm * 100f).toInt().coerceIn(0, 100)
    }

    fun stop() {
        val rec = recorder ?: return
        recorder = null
        try {
            rec.stop()
        } catch (_: IllegalStateException) {
        }
        rec.release()
        lastPeakInt16 = 0
    }
}
