package com.snyptr.translator

import com.snyptr.translator.pipeline.DialectNormalizer
import com.snyptr.translator.pipeline.HinglishTransliterator
import com.snyptr.translator.pipeline.NllbTranslatorEngine
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class DialectAndHinglishTest {

    @Test
    fun normalizesSouthwesternAndTacticalTerms() {
        val res = DialectNormalizer.analyzeAndNormalize("哨卡要得，莫得问题")
        assertEquals("检查站好的，没有问题", res.normalized)
        assertTrue(res.detected.any { it.dialect == "Border Tactical Term" })
        assertTrue(res.detected.any { it.dialect == "Southwestern Mandarin" })
    }

    @Test
    fun normalizesStandaloneZhongOnly() {
        val res1 = DialectNormalizer.analyzeAndNormalize("中国")
        assertEquals("中国", res1.normalized)

        val res2 = DialectNormalizer.analyzeAndNormalize("好，中。")
        assertEquals("好，好的。", res2.normalized)
    }

    @Test
    fun normalizesAsrHomophones() {
        val res = DialectNormalizer.analyzeAndNormalize("稍所越过时控线")
        assertEquals("哨所越过实际控制线", res.normalized)
    }

    @Test
    fun convertsDevanagariToTacticalHinglish() {
        assertEquals("NAMASTE, AAPKA NAAM KYA HAI?", HinglishTransliterator.hinglish("नमस्ते, आपका नाम क्या है?"))
        assertEquals("AAP KAHAN SE HAIN?", HinglishTransliterator.hinglish("आप कहाँ से हैं?"))
        assertEquals("LAC PAR KANTEDAR TAAR", HinglishTransliterator.hinglish("वास्तविक नियंत्रण रेखा पर कंटीले तार"))
    }

    @Test
    fun splitsSentencesAndStripsRolloverOverlap() {
        val parts = NllbTranslatorEngine.splitSentences("你好。你来自哪里？")
        assertEquals(listOf("你好。", "你来自哪里？"), parts)
        assertEquals("吃饭", NllbTranslatorEngine.stripRolloverOverlap("我今天去北京", "去北京吃饭"))
    }
}
