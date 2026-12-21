"""Devanagari -> Romanised Hindi (Hinglish) transliterator using Ohala schwa deletion and tactical lexicon."""

from dataclasses import dataclass
import re
import unicodedata

try:
    from dialect_normalizer import post_process_tactical_hindi
except ImportError:
    from src.dialect_normalizer import post_process_tactical_hindi

TACTICAL_PHRASES = {
    "वास्तविक नियंत्रण रेखा": "LAC",
    "नियंत्रण रेखा": "LAC",
    "कंटीले तार": "KANTEDAR TAAR",
    "कंटीला तार": "KANTEDAR TAAR",
    "कांटेदार तार": "KANTEDAR TAAR",
    "कँटीले तार": "KANTEDAR TAAR",
}

LEXICON = {
    # Pronouns, helpers, and common Hindi words (Repo 2 + existing WORD_FIXES)
    "यह": "yeh", "ये": "ye", "वह": "woh", "वे": "we",
    "मैं": "main", "मैंने": "maine", "में": "mein", "हैं": "hain", "है": "hai",
    "हूँ": "hoon", "हूं": "hoon", "नहीं": "nahin", "नही": "nahi",
    "क्यों": "kyon", "क्योंकि": "kyonki", "क्या": "kya",
    "आप": "aap", "आपका": "aapka", "आपकी": "aapki", "आपके": "aapke", "आपको": "aapko",
    "तुम": "tum", "तुम्हारा": "tumhara", "तुम्हारी": "tumhari", "तुम्हें": "tumhein",
    "हम": "hum", "हमारा": "hamara", "हमारी": "hamari", "हमारे": "hamare", "हमें": "hamein",
    "मेरा": "mera", "मेरी": "meri", "मेरे": "mere", "मुझे": "mujhe", "मुझको": "mujhko",
    "उसे": "use", "इसे": "ise", "उन्हें": "unhein", "इन्हें": "inhein",
    "उनका": "unka", "उनकी": "unki", "उनके": "unke",
    "इसका": "iska", "इसकी": "iski", "इसके": "iske",
    "उसका": "uska", "उसकी": "uski", "उसके": "uske",
    "और": "aur", "बहुत": "bahut", "कुछ": "kuch", "सब": "sab", "कोई": "koi",
    "अच्छा": "achha", "अच्छी": "achhi", "अच्छे": "achhe", "ठीक": "theek",
    "हाँ": "haan", "हां": "haan", "जी": "ji", "ना": "na",
    "अभी": "abhi", "कभी": "kabhi", "सभी": "sabhi",
    "यहाँ": "yahan", "यहां": "yahan", "वहाँ": "wahan", "वहां": "wahan",
    "कहाँ": "kahan", "कहां": "kahan", "जहाँ": "jahan", "जहां": "jahan",
    "कैसे": "kaise", "कैसा": "kaisa", "कैसी": "kaisi",
    "कितना": "kitna", "कितने": "kitne", "कितनी": "kitni",
    "कौन": "kaun", "कब": "kab", "कहीं": "kahin", "यहीं": "yahin", "वहीं": "wahin",
    "भी": "bhi", "ही": "hi", "तो": "toh", "से": "se", "को": "ko", "का": "ka",
    "की": "ki", "के": "ke", "ने": "ne", "पर": "par", "तक": "tak", "लिए": "liye",
    "साथ": "saath", "पास": "paas", "बाद": "baad", "पहले": "pehle",
    "कर": "kar", "करना": "karna", "करने": "karne", "करते": "karte", "करता": "karta", "करती": "karti",
    "करो": "karo", "किया": "kiya", "किए": "kiye", "रहा": "raha", "रहे": "rahe", "रही": "rahi",
    "था": "tha", "थे": "the", "थी": "thi", "थीं": "thin",
    "हो": "ho", "होता": "hota", "होती": "hoti", "होते": "hote",
    "होगा": "hoga", "होगी": "hogi", "होंगे": "honge",
    "गया": "gaya", "गई": "gayi", "गयी": "gayi", "गए": "gaye", "गये": "gaye",
    "हुआ": "hua", "हुई": "hui", "हुए": "hue",
    "दिया": "diya", "दिए": "diye", "दिखाई": "dikhai", "पाँच": "paanch", "पांच": "paanch",
    "जा": "jaa", "जाना": "jaana", "जाते": "jaate", "जाता": "jaata", "जाती": "jaati",
    "आना": "aana", "आता": "aata", "आती": "aati", "आते": "aate",
    "देना": "dena", "लेना": "lena", "नाम": "naam", "काम": "kaam", "बात": "baat",
    "आज": "aaj", "कल": "kal", "अब": "ab", "जब": "jab", "तब": "tab",
    "चीनी": "cheeni", "हिंदी": "hindi", "हिन्दी": "hindi", "भारत": "bharat",
    "दुनिया": "duniya", "समय": "samay", "हवा": "hawa", "नमस्ते": "namaste",
    "धन्यवाद": "dhanyavaad", "शुक्रिया": "shukriya", "माफ़": "maaf", "माफ": "maaf",
    "कृपया": "kripya", "ज़रूर": "zaroor", "जरूर": "zaroor",
    "ज़रूरत": "zaroorat", "जरूरत": "zaroorat", "ज़रूरी": "zaroori", "जरूरी": "zaroori",
    "ज़्यादा": "zyada", "ज्यादा": "zyada", "आवाज़": "aawaaz", "आवाज": "aawaaz",
    "बिल्कुल": "bilkul", "बर्फ": "barf", "बर्फ़": "barf", "स्थिति": "sthiti",
    "चाहिए": "chahiye", "पता": "pata", "समझ": "samajh", "मदद": "madad",
    "दोस्त": "dost", "घर": "ghar", "पानी": "paani", "खाना": "khaana",
    # Tactical / field vocabulary (Repo 1)
    "तैयार": "taiyaar", "चौकी": "chowki", "चेकपोस्ट": "checkpost", "चैकपोस्ट": "checkpost",
    "गश्त": "gasht",
    "सैनिक": "sainik", "सीमा": "seema", "आगे": "aage", "पीछे": "peeche",
    "रुको": "ruko", "जाओ": "jao", "आओ": "aao", "सुनो": "suno", "देखो": "dekho",
    "खतरा": "khatra", "बंकर": "bunker", "ड्रोन": "drone",
}

CONSONANTS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "ng",
    "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "ny",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m",
    "य": "y", "र": "r", "ल": "l", "ळ": "l", "व": "v",
    "श": "sh", "ष": "sh", "स": "s", "ह": "h",
    "क़": "q", "ख़": "kh", "ग़": "gh", "ज़": "z", "ड़": "d", "ढ़": "dh", "फ़": "f", "य़": "y",
}
NUKTA_CONSONANTS = {"क": "q", "ख": "kh", "ग": "gh", "ज": "z", "ड": "d", "ढ": "dh", "फ": "f", "य": "y"}
INDEP_VOWELS = set("अआइईउऊऋॠएऐओऔऑऍ")
MATRAS = set("ािीुूृेैोौॉॅ")
LABIALS = set("पफबभम")
FINAL_SCHWA_CONJUNCT_ENDINGS = set("यरलवनमहषञ")


@dataclass
class Syllable:
    onset: str
    first_c: str | None
    last_c: str | None
    has_conjunct: bool
    vowel_kind: str  # NONE | SCHWA | MATRA | INDEP
    vowel_char: str | None
    nasal: str | None
    visarga: bool


def _is_deva(ch: str) -> bool:
    o = ord(ch)
    return 0x0900 <= o <= 0x0963 or 0x0970 <= o <= 0x097F


def _parse_syllables(word: str) -> list[Syllable]:
    out: list[Syllable] = []
    i = 0
    n = len(word)
    while i < n:
        ch = word[i]
        if ch in INDEP_VOWELS:
            i += 1
            nasal, visarga = None, False
            while i < n and word[i] in ("ं", "ँ", "ः"):
                if word[i] == "ः":
                    visarga = True
                else:
                    nasal = word[i]
                i += 1
            out.append(Syllable("", None, None, False, "INDEP", ch, nasal, visarga))
            continue

        if ch in CONSONANTS:
            onset_parts = []
            first_c = None
            last_c = None
            conjunct = False
            ended_halant = False
            while i < n and word[i] in CONSONANTS:
                c = word[i]
                i += 1
                if first_c is None:
                    first_c = c
                last_c = c
                has_hal = i < n and word[i] == "्"
                after = word[i + 1] if (has_hal and i + 1 < n) else None
                special = {
                    ("क", "ष"): ("ksh", "ष"),
                    ("ज", "ञ"): ("gy", "ञ"),
                    ("त", "र"): ("tr", "र"),
                    ("श", "र"): ("shr", "र"),
                }.get((c, after) if has_hal else ("", ""))
                if special:
                    onset_parts.append(special[0])
                    last_c = special[1]
                    i += 2
                    conjunct = True
                    if i < n and word[i] == "्":
                        i += 1
                        continue
                    break
                has_nukta = i < n and word[i] == "़"
                if has_nukta:
                    i += 1
                onset_parts.append(NUKTA_CONSONANTS.get(c, CONSONANTS[c]) if has_nukta else CONSONANTS[c])
                if i < n and word[i] == "्":
                    i += 1
                    if i < n and word[i] in CONSONANTS:
                        conjunct = True
                        continue
                    ended_halant = True
                    break
                break

            v_kind = "NONE" if ended_halant else "SCHWA"
            v_char = None
            if not ended_halant and i < n and word[i] in MATRAS:
                v_kind = "MATRA"
                v_char = word[i]
                i += 1

            nasal, visarga = None, False
            while i < n and word[i] in ("ं", "ँ", "ः"):
                if word[i] == "ः":
                    visarga = True
                else:
                    nasal = word[i]
                i += 1
            out.append(Syllable("".join(onset_parts), first_c, last_c, conjunct, v_kind, v_char, nasal, visarga))
            continue
        i += 1
    return out


def _render_vowel(syl: Syllable, is_first: bool, is_final: bool, next_del: bool, total: int) -> str:
    if syl.vowel_kind == "SCHWA":
        return "a"
    vc = syl.vowel_char
    if vc == "अ":
        return "a"
    if vc in ("आ", "ा"):
        if is_final and total > 1:
            return "a"
        return "aa" if (is_first or next_del) else "a"
    if vc in ("इ", "ि"):
        return "i"
    if vc in ("ई", "ी"):
        return "i" if is_final else "ee"
    if vc in ("उ", "ु"):
        return "u"
    if vc in ("ऊ", "ू"):
        return "u" if (is_final and total > 1) else "oo"
    if vc in ("ऋ", "ॠ", "ृ"):
        return "ri"
    if vc in ("ए", "े", "ऍ", "ॅ"):
        return "e"
    if vc in ("ऐ", "ै"):
        return "ai"
    if vc in ("ओ", "ो", "ऑ", "ॉ"):
        return "o"
    if vc in ("औ", "ौ"):
        return "au"
    return ""


def transliterate_word(word: str) -> str:
    """Transliterate a single Devanagari word into natural Hinglish."""
    if word in LEXICON:
        return LEXICON[word]
    syls = _parse_syllables(word)
    if not syls:
        return word
    keep = [False] * len(syls)
    next_kept = False
    for idx in range(len(syls) - 1, -1, -1):
        s = syls[idx]
        if s.vowel_kind in ("INDEP", "MATRA"):
            k = True
        elif s.vowel_kind == "NONE":
            k = False
        else:
            if idx == 0 or s.nasal or s.visarga:
                k = True
            elif s.has_conjunct and idx == len(syls) - 1 and (s.last_c in FINAL_SCHWA_CONJUNCT_ENDINGS):
                k = True
            elif idx == len(syls) - 1:
                k = False
            elif not next_kept:
                k = True
            else:
                k = False
        keep[idx] = k
        next_kept = k

    out = []
    for idx, s in enumerate(syls):
        out.append(s.onset)
        if keep[idx]:
            next_del = idx + 1 == len(syls) - 1 and not keep[idx + 1]
            out.append(_render_vowel(s, idx == 0, idx == len(syls) - 1, next_del, len(syls)))
        if s.nasal == "ं":
            nxt = syls[idx + 1].first_c if idx + 1 < len(syls) else None
            out.append("m" if nxt in LABIALS else "n")
        elif s.nasal == "ँ":
            out.append("n")
        if s.visarga:
            out.append("h")
    return "".join(out)


def to_roman_hindi(text: str) -> str:
    """Transliterate mixed Devanagari/ASCII text into lowercase Hinglish."""
    norm = unicodedata.normalize("NFC", text or "").strip()
    if not norm:
        return ""
    out = []
    i = 0
    n = len(norm)
    while i < n:
        ch = norm[i]
        if _is_deva(ch):
            start = i
            while i < n and _is_deva(norm[i]):
                i += 1
            out.append(transliterate_word(norm[start:i]))
        elif ch in ("।", "॥"):
            out.append(".")
            i += 1
        elif "\u0966" <= ch <= "\u096f":
            out.append(str(ord(ch) - 0x0966))
            i += 1
        else:
            out.append(ch)
            i += 1
    res = "".join(out)
    res = re.sub(r"\s+([.,?!:;])", r"\1", res)
    res = re.sub(r"\s{2,}", " ", res).strip()
    return res


def hinglish(hindi: str, source_chinese: str = "") -> str:
    """Convert Devanagari Hindi to uppercase tactical Hinglish with phrase & NMT post-fixes."""
    return to_tactical_hinglish(hindi, source_chinese=source_chinese, uppercase=True)


def to_tactical_hinglish(
    hindi: str, source_chinese: str = "", uppercase: bool = True
) -> str:
    """Convert Devanagari Hindi to military-clear Hinglish with optional casing."""
    text = unicodedata.normalize("NFC", hindi or "").strip()
    if not text:
        return ""

    sentinels: list[tuple[str, str]] = []
    for idx, phrase in enumerate(sorted(TACTICAL_PHRASES, key=len, reverse=True)):
        if phrase in text:
            token = f"\uE001{idx}\uE002"
            text = text.replace(phrase, token)
            sentinels.append((token, TACTICAL_PHRASES[phrase]))

    roman = to_roman_hindi(text)
    for token, repl in sentinels:
        roman = roman.replace(token, repl)

    roman = post_process_tactical_hindi(roman, source_chinese=source_chinese)
    clean = re.sub(r"\s{2,}", " ", roman).strip()
    return clean.upper() if uppercase else clean
