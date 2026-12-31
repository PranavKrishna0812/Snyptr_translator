package com.snyptr.translator.pipeline

import java.text.Normalizer

/**
 * Pure-Kotlin 1:1 port of src/hinglish_tr.py.
 * Devanagari -> Romanised Hindi (Hinglish) transliterator using Ohala schwa deletion
 * and tactical lexicon overrides.
 */
object HinglishTransliterator {

    private val TACTICAL_PHRASES = linkedMapOf(
        "वास्तविक नियंत्रण रेखा" to "LAC",
        "नियंत्रण रेखा" to "LAC",
        "कंटीले तार" to "KANTEDAR TAAR",
        "कंटीला तार" to "KANTEDAR TAAR",
        "कांटेदार तार" to "KANTEDAR TAAR",
        "कँटीले तार" to "KANTEDAR TAAR"
    )

    private val LEXICON = mapOf(
        "यह" to "yeh", "ये" to "ye", "वह" to "woh", "वे" to "we",
        "मैं" to "main", "मैंने" to "maine", "में" to "mein", "हैं" to "hain", "है" to "hai",
        "हूँ" to "hoon", "हूं" to "hoon", "नहीं" to "nahin", "नही" to "nahi",
        "क्यों" to "kyon", "क्योंकि" to "kyonki", "क्या" to "kya",
        "आप" to "aap", "आपका" to "aapka", "आपकी" to "aapki", "आपके" to "aapke", "आपको" to "aapko",
        "तुम" to "tum", "तुम्हारा" to "tumhara", "तुम्हारी" to "tumhari", "तुम्हें" to "tumhein",
        "हम" to "hum", "हमारा" to "hamara", "हमारी" to "hamari", "हमारे" to "hamare", "हमें" to "hamein",
        "मेरा" to "mera", "मेरी" to "meri", "मेरे" to "mere", "मुझे" to "mujhe", "मुझको" to "mujhko",
        "उसे" to "use", "इसे" to "ise", "उन्हें" to "unhein", "इन्हें" to "inhein",
        "उनका" to "unka", "उनकी" to "unki", "उनके" to "unke",
        "इसका" to "iska", "इसकी" to "iski", "इसके" to "iske",
        "उसका" to "uska", "उसकी" to "uski", "उसके" to "uske",
        "और" to "aur", "बहुत" to "bahut", "कुछ" to "kuch", "सब" to "sab", "कोई" to "koi",
        "अच्छा" to "achha", "अच्छी" to "achhi", "अच्छे" to "achhe", "ठीक" to "theek",
        "हाँ" to "haan", "हां" to "haan", "जी" to "ji", "ना" to "na",
        "अभी" to "abhi", "कभी" to "kabhi", "सभी" to "sabhi",
        "यहाँ" to "yahan", "यहां" to "yahan", "वहाँ" to "wahan", "वहां" to "wahan",
        "कहाँ" to "kahan", "कहां" to "kahan", "जहाँ" to "jahan", "जहां" to "jahan",
        "कैसे" to "kaise", "कैसा" to "kaisa", "कैसी" to "kaisi",
        "कितना" to "kitna", "कितने" to "kitne", "कितनी" to "kitni",
        "कौन" to "kaun", "कब" to "kab", "कहीं" to "kahin", "यहीं" to "yahin", "वहीं" to "wahin",
        "भी" to "bhi", "ही" to "hi", "तो" to "toh", "से" to "se", "को" to "ko", "का" to "ka",
        "की" to "ki", "के" to "ke", "ने" to "ne", "पर" to "par", "तक" to "tak", "लिए" to "liye",
        "साथ" to "saath", "पास" to "paas", "बाद" to "baad", "पहले" to "pehle",
        "कर" to "kar", "करना" to "karna", "करने" to "karne", "करते" to "karte", "करता" to "karta", "करती" to "karti",
        "करो" to "karo", "किया" to "kiya", "किए" to "kiye", "रहा" to "raha", "रहे" to "rahe", "रही" to "rahi",
        "था" to "tha", "थे" to "the", "थी" to "thi", "थीं" to "thin",
        "हो" to "ho", "होता" to "hota", "होती" to "hoti", "होते" to "hote",
        "होगा" to "hoga", "होगी" to "hogi", "होंगे" to "honge",
        "गया" to "gaya", "गई" to "gayi", "गयी" to "gayi", "गए" to "gaye", "गये" to "gaye",
        "हुआ" to "hua", "हुई" to "hui", "हुए" to "hue",
        "दिया" to "diya", "दिए" to "diye", "दिखाई" to "dikhai", "पाँच" to "paanch", "पांच" to "paanch",
        "जा" to "jaa", "जाना" to "jaana", "जाते" to "jaate", "जाता" to "jaata", "जाती" to "jaati",
        "आना" to "aana", "आता" to "aata", "आती" to "aati", "आते" to "aate",
        "देना" to "dena", "लेना" to "lena", "नाम" to "naam", "काम" to "kaam", "बात" to "baat",
        "आज" to "aaj", "कल" to "kal", "अब" to "ab", "जब" to "jab", "तब" to "tab",
        "चीनी" to "cheeni", "हिंदी" to "hindi", "हिन्दी" to "hindi", "भारत" to "bharat",
        "दुनिया" to "duniya", "समय" to "samay", "हवा" to "hawa", "नमस्ते" to "namaste",
        "धन्यवाद" to "dhanyavaad", "शुक्रिया" to "shukriya", "माफ़" to "maaf", "माफ" to "maaf",
        "कृपया" to "kripya", "ज़रूर" to "zaroor", "जरूर" to "zaroor",
        "ज़रूरत" to "zaroorat", "जरूरत" to "zaroorat", "ज़रूरी" to "zaroori", "जरूरी" to "zaroori",
        "ज़्यादा" to "zyada", "ज्यादा" to "zyada", "आवाज़" to "aawaaz", "आवाज" to "aawaaz",
        "बिल्कुल" to "bilkul", "बर्फ" to "barf", "बर्फ़" to "barf", "स्थिति" to "sthiti",
        "चाहिए" to "chahiye", "पता" to "pata", "समझ" to "samajh", "मदद" to "madad",
        "दोस्त" to "dost", "घर" to "ghar", "पानी" to "paani", "खाना" to "khaana",
        "तैयार" to "taiyaar", "चौकी" to "chowki", "चेकपोस्ट" to "checkpost", "चैकपोस्ट" to "checkpost",
        "गश्त" to "gasht", "सैनिक" to "sainik", "सीमा" to "seema", "आगे" to "aage", "पीछे" to "peeche",
        "रुको" to "ruko", "जाओ" to "jao", "आओ" to "aao", "सुनो" to "suno", "देखो" to "dekho"
    )

    private val CONSONANTS = mapOf(
        'क' to "k", 'ख' to "kh", 'ग' to "g", 'घ' to "gh", 'ङ' to "ng",
        'च' to "ch", 'छ' to "chh", 'ज' to "j", 'झ' to "jh", 'ञ' to "ny",
        'ट' to "t", 'ठ' to "th", 'ड' to "d", 'ढ' to "dh", 'ण' to "n",
        'त' to "t", 'थ' to "th", 'द' to "d", 'ध' to "dh", 'न' to "n",
        'प' to "p", 'फ' to "ph", 'ब' to "b", 'भ' to "bh", 'म' to "m",
        'य' to "y", 'र' to "r", 'ल' to "l", 'ळ' to "l", 'व' to "v",
        'श' to "sh", 'ष' to "sh", 'स' to "s", 'ह' to "h",
        'क़' to "q", 'ख़' to "kh", 'ग़' to "gh", 'ज़' to "z", 'ड़' to "d", 'ढ़' to "dh", 'फ़' to "f", 'य़' to "y"
    )
    private val NUKTA_CONSONANTS = mapOf(
        'क' to "q", 'ख' to "kh", 'ग' to "gh", 'ज' to "z", 'ड' to "d", 'ढ' to "dh", 'फ' to "f", 'य' to "y"
    )
    private val INDEP_VOWELS = "अआइईउऊऋॠएऐओऔऑऍ".toSet()
    private val MATRAS = "ािीुूृेैोौॉॅ".toSet()
    private val LABIALS = "पफबभम".toSet()
    private val FINAL_SCHWA_CONJUNCT_ENDINGS = "यरलवनमहषञ".toSet()
    private val punctSpaceRe = Regex("""\s+([.,?!:;])""")
    private val multiSpaceRe = Regex("""\s{2,}""")

    private data class Syllable(
        val onset: String,
        val firstC: Char?,
        val lastC: Char?,
        val hasConjunct: Boolean,
        val vowelKind: String, // NONE | SCHWA | MATRA | INDEP
        val vowelChar: Char?,
        val nasal: Char?,
        val visarga: Boolean
    )

    private fun isDeva(ch: Char): Boolean {
        val o = ch.code
        return o in 0x0900..0x0963 || o in 0x0970..0x097F
    }

    private fun parseSyllables(word: String): List<Syllable> {
        val out = mutableListOf<Syllable>()
        var i = 0
        val n = word.length
        while (i < n) {
            val ch = word[i]
            if (ch in INDEP_VOWELS) {
                i++
                var nasal: Char? = null
                var visarga = false
                while (i < n && (word[i] == 'ं' || word[i] == 'ँ' || word[i] == 'ः')) {
                    if (word[i] == 'ः') visarga = true else nasal = word[i]
                    i++
                }
                out.add(Syllable("", null, null, false, "INDEP", ch, nasal, visarga))
                continue
            }
            if (ch in CONSONANTS) {
                val onsetParts = StringBuilder()
                var firstC: Char? = null
                var lastC: Char? = null
                var conjunct = false
                var endedHalant = false
                while (i < n && word[i] in CONSONANTS) {
                    val c = word[i]
                    i++
                    if (firstC == null) firstC = c
                    lastC = c
                    val hasHal = i < n && word[i] == '्'
                    val after = if (hasHal && i + 1 < n) word[i + 1] else null
                    val special: Pair<String, Char>? = if (hasHal) {
                        when {
                            c == 'क' && after == 'ष' -> "ksh" to 'ष'
                            c == 'ज' && after == 'ञ' -> "gy" to 'ञ'
                            c == 'त' && after == 'र' -> "tr" to 'र'
                            c == 'श' && after == 'र' -> "shr" to 'र'
                            else -> null
                        }
                    } else null
                    if (special != null) {
                        onsetParts.append(special.first)
                        lastC = special.second
                        i += 2
                        conjunct = true
                        if (i < n && word[i] == '्') {
                            i++
                            continue
                        }
                        break
                    }
                    val hasNukta = i < n && word[i] == '़'
                    if (hasNukta) i++
                    onsetParts.append(if (hasNukta) (NUKTA_CONSONANTS[c] ?: CONSONANTS[c] ?: "") else (CONSONANTS[c] ?: ""))
                    if (i < n && word[i] == '्') {
                        i++
                        if (i < n && word[i] in CONSONANTS) {
                            conjunct = true
                            continue
                        }
                        endedHalant = true
                        break
                    }
                    break
                }
                var vKind = if (endedHalant) "NONE" else "SCHWA"
                var vChar: Char? = null
                if (!endedHalant && i < n && word[i] in MATRAS) {
                    vKind = "MATRA"
                    vChar = word[i]
                    i++
                }
                var nasal: Char? = null
                var visarga = false
                while (i < n && (word[i] == 'ं' || word[i] == 'ँ' || word[i] == 'ः')) {
                    if (word[i] == 'ः') visarga = true else nasal = word[i]
                    i++
                }
                out.add(Syllable(onsetParts.toString(), firstC, lastC, conjunct, vKind, vChar, nasal, visarga))
                continue
            }
            i++
        }
        return out
    }

    private fun renderVowel(syl: Syllable, isFirst: Boolean, isFinal: Boolean, nextDel: Boolean, total: Int): String {
        if (syl.vowelKind == "SCHWA") return "a"
        return when (syl.vowelChar) {
            'अ' -> "a"
            'आ', 'ा' -> when {
                isFinal && total > 1 -> "a"
                isFirst || nextDel -> "aa"
                else -> "a"
            }
            'इ', 'ि' -> "i"
            'ई', 'ी' -> if (isFinal) "i" else "ee"
            'उ', 'ु' -> "u"
            'ऊ', 'ू' -> if (isFinal && total > 1) "u" else "oo"
            'ऋ', 'ॠ', 'ृ' -> "ri"
            'ए', 'े', 'ऍ', 'ॅ' -> "e"
            'ऐ', 'ै' -> "ai"
            'ओ', 'ो', 'ऑ', 'ॉ' -> "o"
            'औ', 'ौ' -> "au"
            else -> ""
        }
    }

    fun transliterateWord(word: String): String {
        LEXICON[word]?.let { return it }
        val syls = parseSyllables(word)
        if (syls.isEmpty()) return word
        val keep = BooleanArray(syls.size)
        var nextKept = false
        for (idx in syls.lastIndex downTo 0) {
            val s = syls[idx]
            val k = when {
                s.vowelKind == "INDEP" || s.vowelKind == "MATRA" -> true
                s.vowelKind == "NONE" -> false
                idx == 0 || s.nasal != null || s.visarga -> true
                s.hasConjunct && idx == syls.lastIndex && s.lastC in FINAL_SCHWA_CONJUNCT_ENDINGS -> true
                idx == syls.lastIndex -> false
                !nextKept -> true
                else -> false
            }
            keep[idx] = k
            nextKept = k
        }
        val sb = StringBuilder()
        for (idx in syls.indices) {
            val s = syls[idx]
            sb.append(s.onset)
            if (keep[idx]) {
                val nextDel = idx + 1 == syls.lastIndex && !keep[idx + 1]
                sb.append(renderVowel(s, idx == 0, idx == syls.lastIndex, nextDel, syls.size))
            }
            if (s.nasal == 'ं') {
                val nxt = if (idx + 1 < syls.size) syls[idx + 1].firstC else null
                sb.append(if (nxt in LABIALS) "m" else "n")
            } else if (s.nasal == 'ँ') {
                sb.append("n")
            }
            if (s.visarga) sb.append("h")
        }
        return sb.toString()
    }

    fun toRomanHindi(text: String): String {
        val norm = Normalizer.normalize(text, Normalizer.Form.NFC).trim()
        if (norm.isEmpty()) return ""
        val out = StringBuilder()
        var i = 0
        val n = norm.length
        while (i < n) {
            val ch = norm[i]
            when {
                isDeva(ch) -> {
                    val start = i
                    while (i < n && isDeva(norm[i])) i++
                    out.append(transliterateWord(norm.substring(start, i)))
                }
                ch == '।' || ch == '॥' -> {
                    out.append('.')
                    i++
                }
                ch in '\u0966'..'\u096F' -> {
                    out.append((ch.code - 0x0966).toString())
                    i++
                }
                else -> {
                    out.append(ch)
                    i++
                }
            }
        }
        return multiSpaceRe.replace(punctSpaceRe.replace(out.toString(), "$1"), " ").trim()
    }

    fun hinglish(hindi: String, sourceChinese: String = ""): String {
        var text = Normalizer.normalize(hindi, Normalizer.Form.NFC).trim()
        if (text.isEmpty()) return ""
        val sentinels = mutableListOf<Pair<String, String>>()
        TACTICAL_PHRASES.keys.sortedByDescending { it.length }.forEachIndexed { idx, phrase ->
            if (phrase in text) {
                val token = "\uE001${idx}\uE002"
                text = text.replace(phrase, token)
                sentinels.add(token to (TACTICAL_PHRASES[phrase] ?: phrase))
            }
        }
        var roman = toRomanHindi(text)
        for ((token, repl) in sentinels) {
            roman = roman.replace(token, repl)
        }
        roman = DialectNormalizer.postProcessTacticalHindi(roman, sourceChinese)
        return multiSpaceRe.replace(roman, " ").trim().uppercase()
    }
}
