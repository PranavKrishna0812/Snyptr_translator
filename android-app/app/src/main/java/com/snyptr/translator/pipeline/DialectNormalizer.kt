package com.snyptr.translator.pipeline

/**
 * Pure-Kotlin 1:1 port of src/dialect_normalizer.py.
 * Border dialect, tactical phrase, and ASR homophone normalizer for Mandarin/Hinglish.
 */
object DialectNormalizer {

    data class Entry(val std: String, val meaningHi: String, val dialect: String)
    data class Detection(
        val term: String,
        val standard: String,
        val meaningHi: String,
        val dialect: String
    )
    data class Result(val normalized: String, val detected: List<Detection>)

    val DIALECT_DICTIONARY: Map<String, Entry> = linkedMapOf(
        // Southwestern Mandarin (Sichuanese / Yunnanese / Guizhou)
        "啥子" to Entry("什么", "kya", "Southwestern Mandarin"),
        "干啥子" to Entry("做什么", "kya kar rahe ho", "Southwestern Mandarin"),
        "搞啥子" to Entry("做什么", "kya kar rahe ho", "Southwestern Mandarin"),
        "咋个" to Entry("怎么", "kaise", "Southwestern Mandarin"),
        "咋个搞" to Entry("怎么做", "kaise karna hai", "Southwestern Mandarin"),
        "咋个办" to Entry("怎么办", "kya karein", "Southwestern Mandarin"),
        "要得" to Entry("好的", "theek hai", "Southwestern Mandarin"),
        "莫得问题" to Entry("没有问题", "koi dikkat nahi", "Southwestern Mandarin"),
        "莫得" to Entry("没有", "nahi hai", "Southwestern Mandarin"),
        "巴适" to Entry("很好", "bahut badhiya", "Southwestern Mandarin"),
        "这哒" to Entry("这里", "yahan", "Southwestern Mandarin"),
        "那哒" to Entry("那里", "wahan", "Southwestern Mandarin"),
        "老子" to Entry("我", "main", "Southwestern Mandarin"),
        "顶上去" to Entry("前推支援", "aage badho aur support karo", "PLA Field Slang"),
        "雄样" to Entry("警惕", "chaukanna", "Southwestern Mandarin"),
        "啷个回事" to Entry("怎么回事", "kya maajra hai", "Southwestern Mandarin"),
        "啷个" to Entry("怎么", "kaise", "Southwestern Mandarin"),
        "整一个" to Entry("布置一个", "ek lagao", "Southwestern Mandarin"),
        "整快点" to Entry("做快点", "jaldi karo", "Southwestern Mandarin"),
        // Central Plains Mandarin (Henan / Shaanxi)
        "弄啥哩" to Entry("在干什么", "kya kar rahe ho", "Central Plains Mandarin"),
        "弄啥" to Entry("干什么", "kya kar rahe ho", "Central Plains Mandarin"),
        "中不中" to Entry("行不行", "theek hai ya nahi", "Central Plains Mandarin"),
        "不中" to Entry("不行", "nahi chalega", "Central Plains Mandarin"),
        "恁俩" to Entry("你们两个", "tum dono", "Central Plains Mandarin"),
        "俺俩" to Entry("我们两个", "hum dono", "Central Plains Mandarin"),
        // Northwestern / Lan-Yin Mandarin
        "啥哩" to Entry("什么", "kya", "Northwestern Mandarin"),
        "哈数" to Entry("分寸", "dhyan", "Northwestern Mandarin"),
        "么搞头" to Entry("没希望", "koi fayda nahi", "Northwestern Mandarin"),
        // Border Tactical / Field Terms
        "哨所" to Entry("哨所", "chowki", "Border Tactical Term"),
        "哨卡" to Entry("检查站", "checkpost", "Border Tactical Term"),
        "哨楼" to Entry("哨楼", "watchtower", "Border Tactical Term"),
        "巡逻" to Entry("巡逻", "gasht", "Border Tactical Term"),
        "巡边" to Entry("巡逻边界", "border patrol", "Border Tactical Term"),
        "前推" to Entry("向前推进", "aage badhao", "Border Tactical Term"),
        "后撤" to Entry("向后撤离", "peeche hato", "Border Tactical Term"),
        "撤退" to Entry("撤退", "peeche hatna", "Border Tactical Term"),
        "越界" to Entry("越过边界", "LAC paar karna", "Border Tactical Term"),
        "越线" to Entry("越过实控线", "LAC paar karna", "Border Tactical Term"),
        "实控线" to Entry("实际控制线", "LAC", "Border Tactical Term"),
        "铁丝网" to Entry("铁丝网", "kantedar taar", "Border Tactical Term"),
        "拒马" to Entry("铁马路障", "heavy barricade", "Border Tactical Term"),
        "地堡" to Entry("地下掩体", "bunker", "Border Tactical Term"),
        "掩体" to Entry("防御掩体", "morcha", "Border Tactical Term"),
        "无人机" to Entry("无人侦察机", "drone", "Border Tactical Term"),
        "直升机" to Entry("直升机", "helicopter", "Border Tactical Term"),
        "印军" to Entry("印度军队", "Indian army", "Border Tactical Term"),
        "印度兵" to Entry("印度士兵", "Indian fauji", "Border Tactical Term"),
        "对面" to Entry("对方", "saamne wale", "Border Tactical Term"),
        "有没有动静" to Entry("有没有人活动", "kya koi harkat hai", "Border Tactical Term"),
        "警惕" to Entry("小心", "satark", "NLLB Vocab Fix"),
        "扎好" to Entry("绑好", "baandh do", "Dialect Vocab Fix"),
        "警戒" to Entry("警戒戒备", "high alert", "Border Tactical Term"),
        "扎营" to Entry("建立营地", "camp lagana", "Border Tactical Term"),
        "点名" to Entry("点名集合", "roll call", "Border Tactical Term"),
        "步话机" to Entry("无线电对讲机", "radio set", "Border Tactical Term"),
        "夜视仪" to Entry("夜视设备", "night vision", "Border Tactical Term"),
        "搭好" to Entry("布置好", "taiyaar karo", "Border Tactical Term"),
        // ASR Acoustic Homophone Corrections
        "稍所" to Entry("哨所", "chowki", "ASR Homophone Fix"),
        "受着" to Entry("守着", "guard karna", "ASR Homophone Fix"),
        "前腿" to Entry("向前推进", "aage badhao", "ASR Homophone Fix"),
        "时控线" to Entry("实际控制线", "LAC", "ASR Homophone Fix"),
        "世控线" to Entry("实际控制线", "LAC", "ASR Homophone Fix")
    )

    private val sortedTerms = DIALECT_DICTIONARY.keys.sortedByDescending { it.length }
    private val dictRegex = Regex(sortedTerms.joinToString("|") { Regex.escape(it) })
    private val standaloneZhongRe = Regex(
        """(?:(?<=^)|(?<=[\s，。！？、；：,.!?;:]))中(?=$|[\s，。！？、；：,.!?;:])"""
    )

    private val tacticalSubs = listOf(
        Regex("""\brel ke jaal\b""", RegexOption.IGNORE_CASE) to "kantedar taar",
        Regex("""\blohe ke jaal\b""", RegexOption.IGNORE_CASE) to "kantedar taar",
        Regex("""\bjaal ko theek\b""", RegexOption.IGNORE_CASE) to "kantedar taar ko theek",
        Regex("""\bpair hain\b""", RegexOption.IGNORE_CASE) to "aage badh rahe hain",
        Regex("""\bthodaa peedaa mein rahane diyaa\b""", RegexOption.IGNORE_CASE) to "chowki par dhyan rakhne ko kaha",
        Regex("""\bsamay par niyantran rekhaa?\b""", RegexOption.IGNORE_CASE) to "LAC",
        Regex("""\bsamay niyanstran rekhaa?\b""", RegexOption.IGNORE_CASE) to "LAC",
        Regex("""\bpin kaard\b|\bjaanch steshan\b|\bjaanch chowki\b|\bchekpost\b""", RegexOption.IGNORE_CASE) to "checkpost",
        Regex("""\bvochtavar\b""", RegexOption.IGNORE_CASE) to "watchtower"
    )
    private val wireRe = Regex("""\blohe ke taar jaal\b|\btaar jaal\b|\btaaron\b|\btaar\b""", RegexOption.IGNORE_CASE)
    private val lacFallbackRe = Regex("""\bniyantran rekhaa?\b|\bseema\b""", RegexOption.IGNORE_CASE)
    private val multiSpaceRe = Regex("""\s{2,}""")

    fun analyzeAndNormalize(text: String): Result {
        if (text.isEmpty()) return Result("", emptyList())
        val detected = mutableListOf<Detection>()
        var normalized = dictRegex.replace(text) { match ->
            val term = match.value
            val info = DIALECT_DICTIONARY[term] ?: return@replace term
            detected.add(Detection(term, info.std, info.meaningHi, info.dialect))
            info.std
        }
        if (standaloneZhongRe.containsMatchIn(normalized)) {
            normalized = standaloneZhongRe.replace(normalized, "好的")
            detected.add(Detection("中", "好的", "theek hai", "Central Plains Mandarin"))
        }
        return Result(normalized, detected)
    }

    fun getDialectSummary(detected: List<Detection>): String {
        if (detected.isEmpty()) return "Standard Mandarin"
        return detected.map { it.dialect }.toSortedSet().joinToString(" / ")
    }

    fun postProcessTacticalHindi(text: String, sourceChinese: String = ""): String {
        if (text.isEmpty()) return ""
        var result = text
        for ((pattern, repl) in tacticalSubs) {
            result = pattern.replace(result, repl)
        }
        if ("铁丝网" in sourceChinese && !result.contains("kantedar taar", ignoreCase = true)) {
            result = wireRe.replace(result, "kantedar taar")
        }
        if ((sourceChinese.contains("实控线") || sourceChinese.contains("实际控制线") ||
                sourceChinese.contains("时控线") || sourceChinese.contains("世控线")) &&
            !result.contains("lac", ignoreCase = true)
        ) {
            result = lacFallbackRe.replace(result, "LAC")
        }
        return multiSpaceRe.replace(result, " ").trim()
    }
}
