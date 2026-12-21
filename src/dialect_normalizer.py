"""Border dialect, tactical phrase, and ASR homophone normalizer for Mandarin/Hinglish."""

import re

# Single clean Standard Chinese ("std") equivalents only — avoid "/" alternatives that confuse NMT.
# Standalone single-character "中" is handled via boundary-safe regex rather than substring replacement.
DIALECT_DICTIONARY = {
    # Southwestern Mandarin (Sichuanese / Yunnanese / Guizhou)
    "啥子": {"std": "什么", "meaning_hi": "kya", "dialect": "Southwestern Mandarin"},
    "干啥子": {"std": "做什么", "meaning_hi": "kya kar rahe ho", "dialect": "Southwestern Mandarin"},
    "搞啥子": {"std": "做什么", "meaning_hi": "kya kar rahe ho", "dialect": "Southwestern Mandarin"},
    "咋个": {"std": "怎么", "meaning_hi": "kaise", "dialect": "Southwestern Mandarin"},
    "咋个搞": {"std": "怎么做", "meaning_hi": "kaise karna hai", "dialect": "Southwestern Mandarin"},
    "咋个办": {"std": "怎么办", "meaning_hi": "kya karein", "dialect": "Southwestern Mandarin"},
    "要得": {"std": "好的", "meaning_hi": "theek hai", "dialect": "Southwestern Mandarin"},
    "莫得问题": {"std": "没有问题", "meaning_hi": "koi dikkat nahi", "dialect": "Southwestern Mandarin"},
    "莫得": {"std": "没有", "meaning_hi": "nahi hai", "dialect": "Southwestern Mandarin"},
    "巴适": {"std": "很好", "meaning_hi": "bahut badhiya", "dialect": "Southwestern Mandarin"},
    "这哒": {"std": "这里", "meaning_hi": "yahan", "dialect": "Southwestern Mandarin"},
    "那哒": {"std": "那里", "meaning_hi": "wahan", "dialect": "Southwestern Mandarin"},
    "老子": {"std": "我", "meaning_hi": "main", "dialect": "Southwestern Mandarin"},
    "顶上去": {"std": "前推支援", "meaning_hi": "aage badho aur support karo", "dialect": "PLA Field Slang"},
    "雄样": {"std": "警惕", "meaning_hi": "chaukanna", "dialect": "Southwestern Mandarin"},
    "啷个回事": {"std": "怎么回事", "meaning_hi": "kya maajra hai", "dialect": "Southwestern Mandarin"},
    "啷个": {"std": "怎么", "meaning_hi": "kaise", "dialect": "Southwestern Mandarin"},
    "整一个": {"std": "布置一个", "meaning_hi": "ek lagao", "dialect": "Southwestern Mandarin"},
    "整快点": {"std": "做快点", "meaning_hi": "jaldi karo", "dialect": "Southwestern Mandarin"},
    # Central Plains Mandarin (Henan / Shaanxi)
    "弄啥哩": {"std": "在干什么", "meaning_hi": "kya kar rahe ho", "dialect": "Central Plains Mandarin"},
    "弄啥": {"std": "干什么", "meaning_hi": "kya kar rahe ho", "dialect": "Central Plains Mandarin"},
    "中不中": {"std": "行不行", "meaning_hi": "theek hai ya nahi", "dialect": "Central Plains Mandarin"},
    "不中": {"std": "不行", "meaning_hi": "nahi chalega", "dialect": "Central Plains Mandarin"},
    "恁俩": {"std": "你们两个", "meaning_hi": "tum dono", "dialect": "Central Plains Mandarin"},
    "俺俩": {"std": "我们两个", "meaning_hi": "hum dono", "dialect": "Central Plains Mandarin"},
    # Northwestern / Lan-Yin Mandarin
    "啥哩": {"std": "什么", "meaning_hi": "kya", "dialect": "Northwestern Mandarin"},
    "哈数": {"std": "分寸", "meaning_hi": "dhyan", "dialect": "Northwestern Mandarin"},
    "么搞头": {"std": "没希望", "meaning_hi": "koi fayda nahi", "dialect": "Northwestern Mandarin"},
    # Border Tactical / Field Terms
    "哨所": {"std": "哨所", "meaning_hi": "chowki", "dialect": "Border Tactical Term"},
    "哨卡": {"std": "检查站", "meaning_hi": "checkpost", "dialect": "Border Tactical Term"},
    "哨楼": {"std": "哨楼", "meaning_hi": "watchtower", "dialect": "Border Tactical Term"},
    "巡逻": {"std": "巡逻", "meaning_hi": "gasht", "dialect": "Border Tactical Term"},
    "巡边": {"std": "巡逻边界", "meaning_hi": "border patrol", "dialect": "Border Tactical Term"},
    "前推": {"std": "向前推进", "meaning_hi": "aage badhao", "dialect": "Border Tactical Term"},
    "后撤": {"std": "向后撤离", "meaning_hi": "peeche hato", "dialect": "Border Tactical Term"},
    "撤退": {"std": "撤退", "meaning_hi": "peeche hatna", "dialect": "Border Tactical Term"},
    "越界": {"std": "越过边界", "meaning_hi": "LAC paar karna", "dialect": "Border Tactical Term"},
    "越线": {"std": "越过实控线", "meaning_hi": "LAC paar karna", "dialect": "Border Tactical Term"},
    "实控线": {"std": "实际控制线", "meaning_hi": "LAC", "dialect": "Border Tactical Term"},
    "铁丝网": {"std": "铁丝网", "meaning_hi": "kantedar taar", "dialect": "Border Tactical Term"},
    "拒马": {"std": "铁马路障", "meaning_hi": "heavy barricade", "dialect": "Border Tactical Term"},
    "地堡": {"std": "地下掩体", "meaning_hi": "bunker", "dialect": "Border Tactical Term"},
    "掩体": {"std": "防御掩体", "meaning_hi": "morcha", "dialect": "Border Tactical Term"},
    "无人机": {"std": "无人侦察机", "meaning_hi": "drone", "dialect": "Border Tactical Term"},
    "直升机": {"std": "直升机", "meaning_hi": "helicopter", "dialect": "Border Tactical Term"},
    "印军": {"std": "印度军队", "meaning_hi": "Indian army", "dialect": "Border Tactical Term"},
    "印度兵": {"std": "印度士兵", "meaning_hi": "Indian fauji", "dialect": "Border Tactical Term"},
    "对面": {"std": "对方", "meaning_hi": "saamne wale", "dialect": "Border Tactical Term"},
    "有没有动静": {"std": "有没有人活动", "meaning_hi": "kya koi harkat hai", "dialect": "Border Tactical Term"},
    "警惕": {"std": "小心", "meaning_hi": "satark", "dialect": "NLLB Vocab Fix"},
    "扎好": {"std": "绑好", "meaning_hi": "baandh do", "dialect": "Dialect Vocab Fix"},
    "警戒": {"std": "警戒戒备", "meaning_hi": "high alert", "dialect": "Border Tactical Term"},
    "扎营": {"std": "建立营地", "meaning_hi": "camp lagana", "dialect": "Border Tactical Term"},
    "点名": {"std": "点名集合", "meaning_hi": "roll call", "dialect": "Border Tactical Term"},
    "步话机": {"std": "无线电对讲机", "meaning_hi": "radio set", "dialect": "Border Tactical Term"},
    "夜视仪": {"std": "夜视设备", "meaning_hi": "night vision", "dialect": "Border Tactical Term"},
    "搭好": {"std": "布置好", "meaning_hi": "taiyaar karo", "dialect": "Border Tactical Term"},
    # ASR Acoustic Homophone Corrections
    "稍所": {"std": "哨所", "meaning_hi": "chowki", "dialect": "ASR Homophone Fix"},
    "稍作": {"std": "哨所", "meaning_hi": "chowki", "dialect": "ASR Homophone Fix"},
    "受着": {"std": "守着", "meaning_hi": "guard karna", "dialect": "ASR Homophone Fix"},
    "前腿": {"std": "向前推进", "meaning_hi": "aage badhao", "dialect": "ASR Homophone Fix"},
    "时控线": {"std": "实际控制线", "meaning_hi": "LAC", "dialect": "ASR Homophone Fix"},
    "时空线": {"std": "实际控制线", "meaning_hi": "LAC", "dialect": "ASR Homophone Fix"},
    "世控线": {"std": "实际控制线", "meaning_hi": "LAC", "dialect": "ASR Homophone Fix"},
}

_STANDALONE_ZHONG_RE = re.compile(
    r"(?:(?<=^)|(?<=[\s，。！？、；：,.!?;:]))中(?=$|[\s，。！？、；：,.!?;:])"
)

_TACTICAL_SUBS = [
    (re.compile(r"\brel ke jaal\b", re.IGNORECASE), "kantedar taar"),
    (re.compile(r"\blohe ke jaal\b", re.IGNORECASE), "kantedar taar"),
    (re.compile(r"\bjaal ko theek\b", re.IGNORECASE), "kantedar taar ko theek"),
    (re.compile(r"\bpair hain\b", re.IGNORECASE), "aage badh rahe hain"),
    (
        re.compile(r"\bthodaa peedaa mein rahane diyaa\b", re.IGNORECASE),
        "chowki par dhyan rakhne ko kaha",
    ),
    (re.compile(r"\bsamay par niyantran rekhaa?\b", re.IGNORECASE), "LAC"),
    (re.compile(r"\bsamay niyanstran rekhaa?\b", re.IGNORECASE), "LAC"),
    (re.compile(r"\bpin kaard\b|\bjaanch steshan\b|\bjaanch chowki\b|\bchekpost\b", re.IGNORECASE), "checkpost"),
    (re.compile(r"\bvochtavar\b", re.IGNORECASE), "watchtower"),
]


def post_process_tactical_hindi(text: str, source_chinese: str = "") -> str:
    """Fix awkward literal NLLB translations into natural tactical Hinglish."""
    if not text:
        return ""
    result = text
    for pattern, repl in _TACTICAL_SUBS:
        result = pattern.sub(repl, result)

    if "铁丝网" in source_chinese and "kantedar taar" not in result.lower():
        result = re.sub(r"\btaaron\b|\btaar\b", "kantedar taar", result, flags=re.IGNORECASE)
    if (
        any(k in source_chinese for k in ("实控线", "实际控制线", "时控线", "时空线", "世控线"))
        and "lac" not in result.lower()
    ):
        result = re.sub(
            r"\bniyantran rekhaa?\b|\bseema\b", "LAC", result, flags=re.IGNORECASE
        )
    if (
        any(k in source_chinese for k in ("哨所", "稍所"))
        and "chowki" not in result.lower()
    ):
        result = re.sub(r"\bpost\b", "chowki", result, flags=re.IGNORECASE)
    return re.sub(r"\s{2,}", " ", result).strip()


class DialectNormalizer:
    """Normalizes Chinese dialect terms and ASR homophones into clean Standard Chinese."""

    def __init__(self):
        self.sorted_terms = sorted(DIALECT_DICTIONARY.keys(), key=len, reverse=True)
        self._pattern = re.compile("|".join(re.escape(t) for t in self.sorted_terms))

    def analyze_and_normalize(self, text: str) -> tuple[str, list[dict]]:
        """Normalize dialectal phrases and standalone markers into Standard Chinese."""
        if not text:
            return "", []

        detected: list[dict] = []

        def _replace(match: re.Match) -> str:
            term = match.group(0)
            info = DIALECT_DICTIONARY[term]
            detected.append(
                {
                    "term": term,
                    "standard": info["std"],
                    "meaning_hi": info["meaning_hi"],
                    "dialect": info["dialect"],
                }
            )
            return info["std"]

        normalized = self._pattern.sub(_replace, text)

        if _STANDALONE_ZHONG_RE.search(normalized):
            normalized = _STANDALONE_ZHONG_RE.sub("好的", normalized)
            detected.append(
                {
                    "term": "中",
                    "standard": "好的",
                    "meaning_hi": "theek hai",
                    "dialect": "Central Plains Mandarin",
                }
            )

        return normalized, detected

    def get_dialect_summary(self, detected_list: list[dict]) -> str:
        """Return a concise summary of detected dialects or tactical tags."""
        if not detected_list:
            return "Standard Mandarin"
        dialects = sorted({d["dialect"] for d in detected_list})
        return " / ".join(dialects)
