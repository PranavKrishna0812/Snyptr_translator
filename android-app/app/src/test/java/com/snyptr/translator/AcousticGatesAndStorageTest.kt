package com.snyptr.translator

import com.snyptr.translator.pipeline.AcousticGates
import com.snyptr.translator.storage.TranslationStorage
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import kotlin.math.PI
import kotlin.math.sin

class AcousticGatesAndStorageTest {

    @get:Rule
    val tmp = TemporaryFolder()

    @Test
    fun allowsPureChineseEvenWhenMistaggedEn() {
        val res = AcousticGates.checkZhGate("什么名？", langTag = "<|en|>")
        assertTrue(res.ok)
    }

    @Test
    fun rejectsEnglishNoiseAndRepeatedChars() {
        assertFalse(AcousticGates.checkZhGate("So now it's connected.", langTag = "<|en|>").ok)
        assertFalse(AcousticGates.checkZhGate("啊啊啊啊啊", langTag = "<|zh|>").ok)
        assertFalse(AcousticGates.checkZhGate("你好", langTag = "<|zh|>", eventTag = "<|Laughter|>").ok)
        assertFalse(AcousticGates.checkZhGate("哈哈哈", langTag = "<|zh|>").ok)
    }

    @Test
    fun speechBandGateAccepts1kHzAndRejectsLowHum() {
        val speechTone = FloatArray(4096) { i -> (0.25 * sin(2.0 * PI * 1000.0 * i / 16000.0)).toFloat() }
        val humTone = FloatArray(4096) { i -> (0.25 * sin(2.0 * PI * 60.0 * i / 16000.0)).toFloat() }

        assertTrue(AcousticGates.passesAcousticGate(speechTone).ok)
        assertFalse(AcousticGates.passesAcousticGate(humTone).ok)

        val denoised = AcousticGates.fastDenoise16k(speechTone, 16000, noiseFloorRms = 0.003f)
        assertEquals(speechTone.size, denoised.size)
        assertTrue(AcousticGates.rms(denoised) > 0.1f)
    }

    @Test
    fun storageSavesCleanSentencesWithoutTimestamps() {
        val dir = tmp.newFolder("translations")
        val st = TranslationStorage(dir)
        val id = st.openRecordingFile()
        assertEquals(1, id)
        st.appendSentence("NAMASTE")
        st.appendSentence("AAP KAHAN SE HAIN?")
        st.closeRecordingFile()

        val content = st.readFile(1)
        assertFalse(content.contains("[00:"))
        assertEquals(listOf("NAMASTE", "AAP KAHAN SE HAIN?"), content.trim().lines())
        assertEquals(1, st.listFiles().size)
        assertTrue(st.selfTestRW())
        assertEquals(1, st.deleteFiles(listOf(1)))
        assertEquals(0, st.listFiles().size)
    }
}
