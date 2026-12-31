package com.snyptr.translator

import com.snyptr.translator.pipeline.NllbTokenizer
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Test

class NllbTokenizerTest {

    @Test
    fun encodesAndDecodesWithBpeMerges() {
        val vocab = mapOf(
            "<s>" to 0,
            "<pad>" to 1,
            "</s>" to 2,
            "<unk>" to 3,
            "▁" to 4,
            "你" to 5,
            "好" to 6,
            "▁你" to 7,
            "▁你好" to 8,
            "zho_Hans" to 256200,
            "hin_Deva" to 256068
        )
        val rev = Array(256201) { "" }
        for ((k, v) in vocab) rev[v] = k
        val merges = mapOf(
            "▁\t你" to 0,
            "▁你\t好" to 1
        )
        val tok = NllbTokenizer(vocab, rev, merges)
        val ids = tok.encode("你好", "zho_Hans")
        assertArrayEquals(longArrayOf(256200L, 8L, 2L), ids)
        assertEquals("你好", tok.decode(listOf(256200L, 8L, 2L)))
    }
}
