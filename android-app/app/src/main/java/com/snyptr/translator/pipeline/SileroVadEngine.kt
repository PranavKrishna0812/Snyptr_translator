package com.snyptr.translator.pipeline

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.Closeable
import java.nio.FloatBuffer

/**
 * On-device Silero VAD v4 (16 kHz, 512-sample / 32 ms frames) using ONNX Runtime.
 * Matches models/vad/silero_vad.onnx IO: x[1,512], h[2,1,64], c[2,1,64] -> prob[1,1], new_h, new_c.
 */
class SileroVadEngine(
    private val env: OrtEnvironment,
    modelPath: String,
    numThreads: Int = 2
) : Closeable {

    private val session: OrtSession
    private var hState = FloatArray(2 * 1 * 64)
    private var cState = FloatArray(2 * 1 * 64)
    private val frameBuf = FloatArray(512)

    init {
        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(numThreads)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }
        session = env.createSession(modelPath, opts)
    }

    @Synchronized
    fun reset() {
        hState.fill(0f)
        cState.fill(0f)
    }

    @Synchronized
    fun predict(frame: FloatArray): Float {
        frameBuf.fill(0f)
        val copyLen = minOf(512, frame.size)
        System.arraycopy(frame, 0, frameBuf, 0, copyLen)

        val xTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(frameBuf), longArrayOf(1, 512))
        val hTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(hState), longArrayOf(2, 1, 64))
        val cTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(cState), longArrayOf(2, 1, 64))
        try {
            session.run(mapOf("x" to xTensor, "h" to hTensor, "c" to cTensor)).use { result ->
                @Suppress("UNCHECKED_CAST")
                val probOut = result.get(0).value as Array<FloatArray>
                val newH = result.get(1).value
                val newC = result.get(2).value
                flatten3D(newH, hState)
                flatten3D(newC, cState)
                return probOut[0][0]
            }
        } finally {
            xTensor.close()
            hTensor.close()
            cTensor.close()
        }
    }

    @Suppress("UNCHECKED_CAST")
    private fun flatten3D(src: Any, dst: FloatArray) {
        val a = src as Array<Array<FloatArray>>
        var idx = 0
        for (d0 in a.indices) {
            for (d1 in a[d0].indices) {
                val row = a[d0][d1]
                System.arraycopy(row, 0, dst, idx, row.size)
                idx += row.size
            }
        }
    }

    override fun close() {
        session.close()
    }
}
