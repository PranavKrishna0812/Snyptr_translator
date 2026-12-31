package com.snyptr.translator.pipeline

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OnnxValue
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.Closeable
import java.io.File
import java.nio.LongBuffer
import kotlin.math.min

/**
 * On-device NLLB-200-distilled-600M ONNX translator (unified audio-trained weights).
 * Uses encoder_model_quantized.onnx + decoder_model_quantized.onnx
 * (+ optional decoder_with_past_model_quantized.onnx for KV-cache speedup).
 *
 * Parity with src/lcd_main.py:
 *  - sentence splitting
 *  - rollover overlap stripping (max 5 chars)
 *  - greedy decoding (beam=1), repetition_penalty=1.15, no_repeat_ngram_size=3, max_decoding_length=80
 *  - direct ZH->HI / YUE->HI fast default + optional EN pivot + EN output mode
 */
class NllbTranslatorEngine(
    private val env: OrtEnvironment,
    modelDir: File,
    numThreads: Int = 4
) : Closeable {

    data class TranslationResult(
        val rawOut: String,
        val normText: String,
        val detected: List<DialectNormalizer.Detection>,
        val route: String,
        val pivotEn: String = ""
    )

    private val tokenizer: NllbTokenizer
    private val encoderSession: OrtSession
    private val decoderSession: OrtSession
    private val decoderPastSession: OrtSession?

    init {
        val vocabFile = File(modelDir, "nllb_vocab.txt")
        val mergesFile = File(modelDir, "nllb_merges.txt")
        tokenizer = NllbTokenizer.fromCompactFiles(vocabFile, mergesFile)

        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(numThreads)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }
        val encFile = findModel(modelDir, "encoder_model_quantized.onnx", "encoder_model.onnx")
        val decFile = findModel(modelDir, "decoder_model_quantized.onnx", "decoder_model.onnx")
        val decPastFile = File(modelDir, "decoder_with_past_model_quantized.onnx").takeIf { it.exists() }
            ?: File(modelDir, "decoder_with_past_model.onnx").takeIf { it.exists() }

        encoderSession = env.createSession(encFile.absolutePath, opts)
        decoderSession = env.createSession(decFile.absolutePath, opts)
        decoderPastSession = decPastFile?.let { env.createSession(it.absolutePath, opts) }
    }

    private fun findModel(dir: File, primary: String, fallback: String): File {
        val p = File(dir, primary)
        if (p.exists()) return p
        val f = File(dir, fallback)
        if (f.exists()) return f
        error("Missing NLLB ONNX model: ${p.absolutePath}")
    }

    companion object {
        private val sentSplitRe = Regex("""(?<=[。！？.!?])\s*""")
        private val stripPunctRe = Regex("""[\s。！？.!?,，、；;：:]""")

        fun splitSentences(text: String): List<String> {
            val trimmed = text.trim()
            if (trimmed.isEmpty()) return emptyList()
            val parts = sentSplitRe.split(trimmed).map { it.trim() }.filter { it.isNotEmpty() }
            if (parts.size <= 1) return parts
            val merged = mutableListOf<String>()
            for (p in parts) {
                if (merged.isNotEmpty() && stripPunctRe.replace(p, "").length <= 2) {
                    merged[merged.lastIndex] = merged.last() + p
                } else {
                    merged.add(p)
                }
            }
            return merged
        }

        fun stripRolloverOverlap(prevZh: String, newZh: String, maxOverlap: Int = 5): String {
            if (prevZh.isEmpty() || newZh.isEmpty()) return newZh
            val limit = min(maxOverlap, min(prevZh.length, newZh.length - 1))
            for (k in limit downTo 1) {
                if (prevZh.endsWith(newZh.substring(0, k))) {
                    return newZh.substring(k)
                }
            }
            return newZh
        }
    }

    @Synchronized
    fun translateFrom(
        text: String,
        srcLang: String,
        tgtLang: String,
        maxDecodingLength: Int = 80,
        repetitionPenalty: Float = 1.15f,
        noRepeatNgramSize: Int = 3
    ): String {
        val sents = splitSentences(text)
        if (sents.isEmpty()) return ""
        val decoded = mutableListOf<String>()
        for (s in sents) {
            val out = translateSingle(
                s, srcLang, tgtLang, maxDecodingLength, repetitionPenalty, noRepeatNgramSize
            )
            if (out.isNotEmpty()) decoded.add(out)
        }
        return decoded.joinToString(" ")
    }

    fun translateChinese(
        text: String,
        langTag: String,
        outMode: String,
        pivotYue: Boolean = false,
        pivotZh: Boolean = false
    ): TranslationResult {
        val normRes = DialectNormalizer.analyzeAndNormalize(text)
        val normText = normRes.normalized
        val tag = AcousticGates.normalizeTag(langTag)
        var pivotEn = ""
        val route: String
        val out: String
        when {
            outMode == "en" -> {
                val srcCode = if (tag == "yue") "yue_Hant" else "zho_Hans"
                out = translateFrom(normText, srcCode, "eng_Latn")
                route = if (tag == "yue") "YUE->EN" else "ZH->EN"
            }
            tag == "yue" && pivotYue -> {
                pivotEn = translateFrom(normText, "yue_Hant", "eng_Latn")
                out = translateFrom(pivotEn, "eng_Latn", "hin_Deva")
                route = "YUE->EN->HI"
            }
            tag == "yue" -> {
                out = translateFrom(normText, "yue_Hant", "hin_Deva")
                route = "YUE->HI"
            }
            pivotZh -> {
                pivotEn = translateFrom(normText, "zho_Hans", "eng_Latn")
                out = translateFrom(pivotEn, "eng_Latn", "hin_Deva")
                route = "ZH->EN->HI"
            }
            else -> {
                out = translateFrom(normText, "zho_Hans", "hin_Deva")
                route = "ZH->HI"
            }
        }
        return TranslationResult(out, normText, normRes.detected, route, pivotEn)
    }

    private fun translateSingle(
        text: String,
        srcLang: String,
        tgtLang: String,
        maxDecodingLength: Int,
        repetitionPenalty: Float,
        noRepeatNgramSize: Int
    ): String {
        val srcIds = tokenizer.encode(text, srcLang)
        val srcLen = srcIds.size.toLong()
        val attnMask = LongArray(srcIds.size) { 1L }
        val tgtLangId = tokenizer.langId(tgtLang)

        val encIdsT = OnnxTensor.createTensor(env, LongBuffer.wrap(srcIds), longArrayOf(1, srcLen))
        val encMaskT = OnnxTensor.createTensor(env, LongBuffer.wrap(attnMask), longArrayOf(1, srcLen))
        var encResult: OrtSession.Result? = null
        try {
            encResult = encoderSession.run(
                mapOf("input_ids" to encIdsT, "attention_mask" to encMaskT)
            )
            val encHidden = encResult.get(0) as OnnxTensor

            // Initial prefix for NLLB decoder: [</s>, tgt_lang_id]
            val generated = ArrayList<Long>(maxDecodingLength + 2)
            generated.add(NllbTokenizer.EOS_ID)
            generated.add(tgtLangId)

            val outputTokens = ArrayList<Long>(maxDecodingLength)
            var pastValues: Map<String, OnnxValue>? = null
            var step0Result: OrtSession.Result? = null
            var prevDecResult: OrtSession.Result? = null
            val useKvCache = decoderPastSession != null

            try {
                for (step in 0 until maxDecodingLength) {
                    val isFirst = (step == 0 || !useKvCache || pastValues == null)
                    val decSession = if (isFirst) decoderSession else decoderPastSession!!

                    val decInputIds = if (isFirst) {
                        generated.toLongArray()
                    } else {
                        longArrayOf(generated.last())
                    }
                    val decInputT = OnnxTensor.createTensor(
                        env,
                        LongBuffer.wrap(decInputIds),
                        longArrayOf(1, decInputIds.size.toLong())
                    )

                    val feed = HashMap<String, OnnxTensor>()
                    feed["input_ids"] = decInputT
                    if ("encoder_attention_mask" in decSession.inputNames) {
                        feed["encoder_attention_mask"] = encMaskT
                    }
                    if ("encoder_hidden_states" in decSession.inputNames) {
                        feed["encoder_hidden_states"] = encHidden
                    }
                    if (!isFirst && pastValues != null) {
                        for ((k, v) in pastValues) {
                            if (k in decSession.inputNames && v is OnnxTensor) {
                                feed[k] = v
                            }
                        }
                    }

                    val curResult = decSession.run(feed)
                    decInputT.close()

                    @Suppress("UNCHECKED_CAST")
                    val logits3D = curResult.get(0).value as Array<Array<FloatArray>>
                    val lastLogits = logits3D[0].last().copyOf()

                    applyRepetitionPenalty(lastLogits, generated, repetitionPenalty)
                    if (noRepeatNgramSize > 1) {
                        blockRepeatedNgrams(lastLogits, outputTokens, noRepeatNgramSize)
                    }
                    // Never emit <pad> or <s>
                    lastLogits[NllbTokenizer.PAD_ID.toInt()] = Float.NEGATIVE_INFINITY
                    lastLogits[NllbTokenizer.BOS_ID.toInt()] = Float.NEGATIVE_INFINITY

                    val nextId = argmax(lastLogits).toLong()
                    if (nextId == NllbTokenizer.EOS_ID) {
                        curResult.close()
                        break
                    }
                    generated.add(nextId)
                    outputTokens.add(nextId)

                    // Update KV-cache tensors if decoder_with_past is available
                    if (useKvCache) {
                        val nextPast = HashMap<String, OnnxValue>()
                        val outNames = decSession.outputNames.toList()
                        for (i in 1 until outNames.size) {
                            val outName = outNames[i]
                            val inName = outName.replace("present.", "past_key_values.")
                            if (isFirst || !outName.contains(".encoder.")) {
                                nextPast[inName] = curResult.get(i)
                            } else {
                                // Carry forward encoder KV cache from step 0
                                val oldEnc = pastValues?.get(inName)
                                if (oldEnc != null) nextPast[inName] = oldEnc
                            }
                        }
                        if (isFirst) {
                            step0Result?.close()
                            step0Result = curResult
                        } else {
                            // Close the previous decoder-only result (step 0 stays alive for encoder KV)
                            prevDecResult?.close()
                            prevDecResult = curResult
                        }
                        pastValues = nextPast
                    } else {
                        curResult.close()
                    }
                }
            } finally {
                prevDecResult?.close()
                step0Result?.close()
            }

            return tokenizer.decode(outputTokens)
        } finally {
            encIdsT.close()
            encMaskT.close()
            encResult?.close()
        }
    }

    private fun applyRepetitionPenalty(logits: FloatArray, seen: List<Long>, penalty: Float) {
        if (penalty <= 1.0f) return
        val used = HashSet<Int>(seen.size)
        for (id in seen) {
            val idx = id.toInt()
            if (idx in logits.indices && used.add(idx)) {
                logits[idx] = if (logits[idx] < 0f) logits[idx] * penalty else logits[idx] / penalty
            }
        }
    }

    private fun blockRepeatedNgrams(logits: FloatArray, tokens: List<Long>, n: Int) {
        if (tokens.size < n - 1) return
        val prefixStart = tokens.size - (n - 1)
        for (i in 0..tokens.size - n) {
            var match = true
            for (j in 0 until n - 1) {
                if (tokens[i + j] != tokens[prefixStart + j]) {
                    match = false
                    break
                }
            }
            if (match) {
                val banned = tokens[i + n - 1].toInt()
                if (banned in logits.indices) logits[banned] = Float.NEGATIVE_INFINITY
            }
        }
    }

    private fun argmax(arr: FloatArray): Int {
        var bestIdx = 0
        var bestVal = Float.NEGATIVE_INFINITY
        for (i in arr.indices) {
            if (arr[i] > bestVal) {
                bestVal = arr[i]
                bestIdx = i
            }
        }
        return bestIdx
    }

    override fun close() {
        encoderSession.close()
        decoderSession.close()
        decoderPastSession?.close()
    }
}
