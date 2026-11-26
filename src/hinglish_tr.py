import unicodedata

LEXICON = {
    "वास्तविक नियंत्रण रेखा": "LAC", "नियंत्रण रेखा": "LAC", "चौकी": "CHOWKI",
    "कंटीले तार": "KANTEDAR TAAR", "कंटीला तार": "KANTEDAR TAAR",
    "कांटेदार तार": "KANTEDAR TAAR", "कँटीले तार": "KANTEDAR TAAR",
}
WORD_FIXES = {"मैंने": "MAINE", "दिए": "DIYE", "दिखाई": "DIKHAI", "गए": "GAYE",
              "हुए": "HUE", "लिए": "LIYE", "किए": "KIYE", "पाँच": "PAANCH", "पांच": "PAANCH"}

CONS = {"क":"k","ख":"kh","ग":"g","घ":"gh","ङ":"n","च":"ch","छ":"chh","ज":"j","झ":"jh","ञ":"n",
        "ट":"t","ठ":"th","ड":"d","ढ":"dh","ण":"n","त":"t","थ":"th","द":"d","ध":"dh","न":"n",
        "प":"p","फ":"ph","ब":"b","भ":"bh","म":"m","य":"y","र":"r","ल":"l","व":"v",
        "श":"sh","ष":"sh","स":"s","ह":"h"}
NUKTA = {"क":"q","ख":"kh","ग":"g","ज":"z","ड":"d","ढ":"dh","फ":"f"}
IVOW = {"अ":"a","आ":"aa","इ":"i","ई":"ee","उ":"u","ऊ":"oo","ऋ":"ri","ए":"e","ऐ":"ai",
        "ओ":"o","औ":"au","ऑ":"o"}
MATRA = {"ा":"a","ि":"i","ी":"i","ु":"u","ू":"oo","ृ":"ri","े":"e","ै":"ai",
         "ो":"o","ौ":"au","ॉ":"o","ॅ":"e"}
DIGITS = {c: str(i) for i, c in enumerate("०१२३४५६७८९")}

def roman_word(w):
    sy = []
    for idx, ch in enumerate(w):
        if ch in CONS:
            sy.append([CONS[ch], "a", True])
        elif ch == "़" and sy:
            sy[-1][0] = NUKTA.get(w[idx-1], sy[-1][0])
        elif ch in MATRA and sy:
            sy[-1][1], sy[-1][2] = MATRA[ch], False
        elif ch == "्" and sy:
            sy[-1][1], sy[-1][2] = "", False
        elif ch in ("ं", "ँ") and sy:
            sy[-1][1] += "n"; sy[-1][2] = False if sy[-1][1] != "an" else True
        elif ch == "ः" and sy:
            sy[-1][1] += "h"
        elif ch in IVOW:
            sy.append(["", IVOW[ch], False])
        elif ch in DIGITS:
            sy.append([DIGITS[ch], "", False])
        elif ch == "।":
            sy.append([".", "", False])
        else:
            sy.append([ch, "", False])
    n = len(sy)
    for i in range(n - 1, 0, -1):          # schwa deletion, right to left
        if not sy[i][2]:
            continue
        if i == n - 1:
            sy[i][1] = ""
        elif sy[i-1][1] != "" and sy[i+1][1] != "":
            sy[i][1] = ""
    return "".join(c + v for c, v, _ in sy)

def hinglish(hindi):
    hindi = unicodedata.normalize("NFC", hindi)
    for k, v in WORD_FIXES.items():
        hindi = hindi.replace(k, " \uE001" + v + " ")
    for k in sorted(LEXICON, key=len, reverse=True):
        hindi = hindi.replace(k, " \uE001" + LEXICON[k].replace(" ", "\uE002") + " ")
    hindi = hindi.replace("ज्ञ", "ग्य")
    words = []
    for w in hindi.split():
        if w.startswith("\uE001"):
            words.append(w[1:].replace("\uE002", " "))
        else:
            words.append(roman_word(w))
    return " ".join(words).upper()
