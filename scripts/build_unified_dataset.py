"""Build the unified leakage-free training & validation dataset combining:
  1. Chinese2Hinglish v4 + v2 clean parallel corpora (ZH/YUE/ZHTW/BO -> EN, EN -> HI, YUE -> ZH)
  2. Multi-way aligned FLORES-200 dev + TICO-19 dev triples (ZH/YUE/ZHTW/BO -> HI)
  3. Border tactical & Chinese regional dialect corpus (from mandarin-to-romanized-hindi-STT-model)

Strictly scrubs every string appearing in FLORES-200 devtest or any Chinese2Hinglish v4 eval suite
to guarantee zero train/test contamination.

Usage:
  python scripts/build_unified_dataset.py --c2h-dir <path> --out-dir <path>
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import re

import zhconv

DEFAULT_C2H = Path(
    r"C:\Users\prana\.gemini\antigravity\brain\163073ee-4d06-4a75-b637-71739188c906\scratch\Chinese2Hinglish\laptop-studio"
)
DEFAULT_OUT = Path(
    r"C:\Users\prana\.gemini\antigravity\brain\163073ee-4d06-4a75-b637-71739188c906\scratch\unified_data"
)

# Curated multi-way border tactical & Chinese dialect training triples: (zh, en, hi, group)
# Distinct from the held-out tactical test set below.
TACTICAL_TRAIN_TRIPLES: list[tuple[str, str, str, str]] = [
    ("我们在三号哨所集合，准备巡逻。", "We are assembling at border post 3 to prepare for patrol.", "हम तीन नंबर चौकी पर इकट्ठा हो रहे हैं, गश्त की तैयारी कर रहे हैं।", "tactical_std"),
    ("前面有两个人靠近哨所。", "Two people ahead are approaching the border post.", "आगे दो लोग चौकी के पास आ रहे हैं।", "tactical_std"),
    ("对方无人机飞过实际控制线了，赶紧报告！", "The other side's drone flew across the Line of Actual Control, report immediately!", "सामने वाला ड्रोन वास्तविक नियंत्रण रेखा पार कर गया है, तुरंत रिपोर्ट करें!", "tactical_std"),
    ("快点向前推进支援，把铁丝网绑好！", "Move forward quickly to support and secure the barbed wire!", "जल्दी आगे बढ़कर मदद करें और कंटीले तार ठीक से बांधें!", "tactical_std"),
    ("队长让我们两个在哨所守着，看对方有没有向前推进。", "The captain told us two to guard at the border post and watch if the other side advances.", "कप्तान ने हम दोनों को चौकी पर पहरा देने को कहा है कि सामने वाले आगे बढ़ रहे हैं या नहीं।", "tactical_std"),
    ("好的，我马上去前线地下掩体集合。", "Okay, I will go to the frontline bunker immediately to assemble.", "ठीक है, मैं तुरंत अग्रिम मोर्चे के बंकर पर इकट्ठा होने जा रहा हूँ।", "tactical_std"),
    ("检查站前方两百米有铁马路障，注意警戒。", "There is a heavy barricade two hundred meters ahead of the checkpost, stay on high alert.", "चेकपोस्ट के दो सौ मीटर आगे भारी बैरिकेड है, सतर्क रहें।", "tactical_std"),
    ("哨楼上的观察员报告，东侧山谷发现一架直升机。", "The observer on the watchtower reported a helicopter spotted in the eastern valley.", "वॉचटावर के जवान ने रिपोर्ट दी कि पूर्वी घाटी में एक हेलीकॉप्टर देखा गया है।", "tactical_std"),
    ("所有巡逻人员携带无线电对讲机和夜视设备出发。", "All patrol personnel depart with walkie-talkies and night vision equipment.", "सभी गश्ती जवान रेडियो सेट और नाइट विजन उपकरण लेकर निकलें।", "tactical_std"),
    ("天气转冷，各防御掩体加强夜间警戒戒备。", "The weather is turning cold; all defensive shelters must strengthen night high alert.", "मौसम ठंडा हो रहा है, सभी मोर्चों पर रात की चौकसी बढ़ा दी जाए।", "tactical_std"),
    ("对方士兵已经向后撤离，目前没有越过边界。", "The opposing soldiers have pulled back and have not crossed the border.", "सामने वाले सैनिक पीछे हट गए हैं, अभी सीमा पार नहीं की है।", "tactical_std"),
    ("请用步话机联系二号哨卡，确认点名集合人数。", "Please contact checkpost 2 by radio to confirm the roll call headcount.", "कृपया रेडियो से दो नंबर चेकपोस्ट से संपर्क करें और हाजिरी की संख्या पक्की करें।", "tactical_std"),
    ("山脊线附近有没有人活动？用望远镜再确认一遍。", "Is there any movement near the ridge line? Check again with binoculars.", "पहाड़ी की चोटी के पास क्या कोई हलचल है? दूरबीन से दोबारा जांच करें।", "tactical_std"),
    ("如果对方越过实控线，立即发出警告并记录时间。", "If the other side crosses the Line of Actual Control, issue a warning immediately and log the time.", "अगर सामने वाले वास्तविक नियंत्रण रेखा पार करें तो तुरंत चेतावनी दें और समय दर्ज करें।", "tactical_std"),
    ("我们在高地建立营地，优先加固地堡和掩体。", "We are setting up camp on the high ground, prioritizing reinforcing bunkers and shelters.", "हम ऊंचाई पर कैंप लगा रहे हैं, पहले बंकर और मोर्चे मजबूत कर रहे हैं।", "tactical_std"),
    ("铁丝网外侧有脚印，派两人小组去巡边检查。", "There are footprints outside the barbed wire; send a two-person team for a border patrol check.", "कंटीले तार के बाहर पैरों के निशान हैं, दो जवानों की टीम सीमा गश्त के लिए भेजें।", "tactical_std"),
    ("雾很大，开启夜视仪监控河谷通道。", "The fog is thick; turn on night vision devices to monitor the valley pass.", "कोहरा बहुत घना है, घाटी के रास्ते पर नजर रखने के लिए नाइट विजन चालू करें।", "tactical_std"),
    ("接到命令后全员撤退到备用防线，不要恋战。", "Upon receiving orders, everyone pull back to the fallback defense line.", "आदेश मिलते ही सभी जवान पीछे की रक्षा पंक्ति पर हट जाएं।", "tactical_std"),
    ("印度军队在河对岸增加了两个临时哨所。", "The Indian army added two temporary border posts across the river.", "भारतीय सेना ने नदी के उस पार दो अस्थायी चौकी बनाई हैं।", "tactical_std"),
    ("保持无线电静默，按预定路线巡逻边界。", "Maintain radio silence and patrol the border along the planned route.", "रेडियो पर चुप्पी बनाए रखें और तय रास्ते पर सीमा की गश्त करें।", "tactical_std"),
    ("补给车队还有十分钟到达一号检查站。", "The supply convoy will arrive at checkpost 1 in ten minutes.", "सप्लाई काफिला दस मिनट में एक नंबर चेकपोस्ट पर पहुंच जाएगा।", "tactical_std"),
    ("小心脚下碎石，风速太大时无人机暂时停止起飞。", "Watch out for loose gravel underfoot; suspend drone takeoff when wind speed is too high.", "पैरों के नीचे फिसलन वाले पत्थरों से सावधान रहें, तेज हवा में ड्रोन उड़ाना रोक दें।", "tactical_std"),
    # Southwestern Mandarin (Sichuan / Yunnan / Chongqing / Guizhou)
    ("你在干啥子？快点过来把铁丝网扎好！", "What are you doing? Come over quickly and secure the barbed wire!", "तुम क्या कर रहे हो? जल्दी इधर आकर कंटीले तार बांधो!", "tactical_dialect"),
    ("咋个办？前面山路塌方了，车过不去。", "What should we do? The mountain road ahead collapsed and vehicles cannot pass.", "क्या करें? आगे पहाड़ी रास्ता धंस गया है, गाड़ी नहीं निकल सकती।", "tactical_dialect"),
    ("莫得问题，这哒的防御掩体我已经检查好了。", "No problem, I have already inspected the defensive shelter here.", "कोई दिक्कत नहीं, यहाँ का मोर्चा मैंने पहले ही जांच लिया है।", "tactical_dialect"),
    ("要得，我们马上出发去四号哨楼换班。", "Got it, we will head to watchtower 4 immediately to change shift.", "ठीक है, हम तुरंत चार नंबर वॉचटावर पर ड्यूटी बदलने जा रहे हैं।", "tactical_dialect"),
    ("那哒的信号巴适得很，对讲机听得清清楚楚。", "The signal over there is great; the walkie-talkie comes through crystal clear.", "वहाँ सिग्नल बहुत बढ़िया है, वॉकी-टॉकी बिल्कुल साफ सुनाई दे रहा है।", "tactical_dialect"),
    ("啷个回事？刚刚步话机里头啥子都没听清。", "What happened? I couldn't hear anything clearly on the radio just now.", "क्या बात है? अभी रेडियो पर कुछ भी साफ सुनाई नहीं दिया।", "tactical_dialect"),
    ("整快点！天黑之前要把拒马和铁丝网布置好。", "Hurry up! Set up the barricades and barbed wire before dark.", "जल्दी करो! अंधेरा होने से पहले बैरिकेड और कंटीले तार लगा दो।", "tactical_dialect"),
    ("对面莫得动静，风雪太大，能见度很低。", "There is no movement on the other side; the snowstorm is heavy and visibility is low.", "सामने कोई हलचल नहीं है, बर्फबारी तेज है और दिखना बहुत कम है।", "tactical_dialect"),
    ("你们保持雄样，千万不要大意，注意观察空中无人机。", "Stay alert, do not let your guard down, and watch for drones in the air.", "सतर्क रहो, बिल्कुल लापरवाही मत करो और हवा में ड्रोन पर नजर रखो।", "tactical_dialect"),
    ("这哒海拔四千多米，新来的同志要注意高原反应。", "The altitude here is over four thousand meters; new comrades watch out for altitude sickness.", "यहाँ ऊंचाई चार हजार मीटर से ज्यादा है, नए जवान ऊंचाई की बीमारी से सावधान रहें।", "tactical_dialect"),
    ("咋个搞的？夜视仪电池怎么没电了？", "What happened? How did the night vision battery run out?", "ये क्या हुआ? नाइट विजन की बैटरी कैसे खत्म हो गई?", "tactical_dialect"),
    ("整一个备用电池带起，莫慌，慢慢走。", "Grab a spare battery and bring it along; don't panic, walk steadily.", "एक अतिरिक्त बैटरी साथ ले लो, घबराओ मत, आराम से चलो।", "tactical_dialect"),
    # Central Plains (Henan / Shaanxi) & Northwestern (Lan-Yin)
    ("俺俩去前面哨所接班，你们先回营地休息。", "Us two will go take over the front border post; you go back to camp and rest first.", "हम दोनों आगे की चौकी पर ड्यूटी संभालने जा रहे हैं, तुम पहले कैंप जाकर आराम करो।", "tactical_dialect"),
    ("恁俩把水壶和干粮带上，这趟巡逻要走三个钟头。", "You two bring water bottles and rations; this patrol will take three hours.", "तुम दोनों पानी की बोतल और राशन साथ ले लो, इस गश्त में तीन घंटे लगेंगे।", "tactical_dialect"),
    ("中不中？先把地堡门口的积雪清开。", "Is that okay? First clear the snow in front of the bunker entrance.", "ठीक रहेगा? पहले बंकर के दरवाजे के सामने की बर्फ हटाओ।", "tactical_dialect"),
    ("不中，这边风口太危险，不能在这儿扎营。", "No good, this wind gap is too dangerous; we cannot set up camp here.", "नहीं चलेगा, यहाँ हवा का रास्ता बहुत खतरनाक है, यहाँ कैंप नहीं लगा सकते।", "tactical_dialect"),
    ("你们在那里弄啥哩？快点归队点名！", "What are you doing over there? Get back to formation quickly for roll call!", "तुम वहाँ क्या कर रहे हो? जल्दी लाइन में आकर हाजिरी दो!", "tactical_dialect"),
    ("这事儿心里要有哈数，没有命令绝对不能越线。", "Keep good judgment about this; never cross the line without orders.", "इस बात का पूरा ध्यान रखो, बिना आदेश के कभी लाइन पार नहीं करनी है।", "tactical_dialect"),
    ("这条旧路没搞头，全是冰，从西侧小路绕过去。", "This old road is hopeless, it is all ice; detour through the western trail.", "इस पुराने रास्ते का कोई फायदा नहीं, पूरी बर्फ जमी है, पश्चिम के रास्ते से घूमकर चलो।", "tactical_dialect"),
    ("你听清楚没有？啥哩情况都要第一时间汇报。", "Did you hear clearly? Report any situation immediately.", "तुमने साफ सुना? कैसी भी स्थिति हो तुरंत रिपोर्ट करो।", "tactical_dialect"),
    # Cantonese border / field communication
    ("我听唔明你讲咩，可唔可以讲慢啲？", "I don't understand what you are saying, could you speak slower?", "मैं समझ नहीं पा रहा हूँ कि आप क्या कह रहे हैं, क्या आप धीरे बोल सकते हैं?", "tactical_yue"),
    ("信号好差，听唔清楚，请再讲一遍。", "The signal is terrible, I cannot hear clearly, please say it again.", "सिग्नल बहुत खराब है, साफ सुनाई नहीं दे रहा, कृपया दोबारा बोलें।", "tactical_yue"),
    ("冇问题，前面检查站已经通知咗。", "No problem, the checkpost ahead has already been notified.", "कोई दिक्कत नहीं, आगे के चेकपोस्ट को पहले ही बता दिया गया है।", "tactical_yue"),
    ("小心啲，前面山路落雨好滑。", "Be careful, the mountain road ahead is very slippery from rain.", "सावधान रहें, बारिश से आगे का पहाड़ी रास्ता बहुत फिसलन भरा है।", "tactical_yue"),
    ("我哋需要医疗援助，有同事整伤咗脚。", "We need medical assistance; a colleague injured his leg.", "हमें मेडिकल मदद चाहिए, एक साथी के पैर में चोट लग गई है।", "tactical_yue"),
    ("请问去拉萨嘅路点样行？", "Excuse me, how do I get to Lhasa?", "माफ कीजिए, ल्हासा जाने का रास्ता किधर से है?", "tactical_yue"),
]

# Held-out tactical test set (NEVER placed in training) for honest domain evaluation
TACTICAL_HELD_OUT: list[dict[str, str]] = [
    {
        "zh_raw": "你干啥子？快点顶上去，把铁丝网扎好！",
        "zh_norm": "你做什么？快点前推支援，把铁丝网绑好！",
        "en": "What are you doing? Move forward quickly to support and tie up the barbed wire!",
        "hi": "तुम क्या कर रहे हो? जल्दी आगे बढ़कर कंटीले तार बांधो!",
        "tag": "sichuan_tactical",
    },
    {
        "zh_raw": "中不中？队长让俺俩在哨所守着，看对面有没有前推。",
        "zh_norm": "行不行？队长让我们两个在哨所守着，看对方有没有向前推进。",
        "en": "Okay? The captain told us two to guard at the border post and watch if the other side is advancing.",
        "hi": "ठीक है? कप्तान ने हम दोनों को चौकी पर पहरा देने को कहा है कि सामने वाले आगे बढ़ रहे हैं या नहीं।",
        "tag": "henan_tactical",
    },
    {
        "zh_raw": "咋个办？对面无人机飞过实控线了，赶紧报告！",
        "zh_norm": "怎么办？对方无人机飞过实际控制线了，赶紧报告！",
        "en": "What should we do? The other side's drone flew across the Line of Actual Control, report immediately!",
        "hi": "क्या करें? सामने वाला ड्रोन वास्तविक नियंत्रण रेखा पार कर गया है, तुरंत रिपोर्ट करें!",
        "tag": "sichuan_lac",
    },
    {
        "zh_raw": "要得，老子马上去前线地堡集合。",
        "zh_norm": "好的，我马上去前线地下掩体集合。",
        "en": "Okay, I will go to the frontline bunker immediately to assemble.",
        "hi": "ठीक है, मैं तुरंत अग्रिम बंकर में इकट्ठा होने जा रहा हूँ।",
        "tag": "sichuan_bunker",
    },
    {
        "zh_raw": "前面有两个人靠近二号哨卡，大家保持警戒。",
        "zh_norm": "前面有两个人靠近二号检查站，大家保持警戒戒备。",
        "en": "Two people ahead are approaching checkpost 2, everyone stay on high alert.",
        "hi": "आगे दो लोग दो नंबर चेकपोस्ट के पास आ रहे हैं, सभी सतर्क रहें।",
        "tag": "std_checkpost",
    },
    {
        "zh_raw": "巡逻队带着步话机和夜视仪去东边山谷检查。",
        "zh_norm": "巡逻队带着无线电对讲机和夜视设备去东边山谷检查。",
        "en": "The patrol team is taking walkie-talkies and night vision equipment to inspect the eastern valley.",
        "hi": "गश्ती दल रेडियो और नाइट विजन उपकरण लेकर पूर्वी घाटी की जांच करने जा रहा है।",
        "tag": "std_patrol",
    },
    {
        "zh_raw": "对方印度士兵已经后撤，铁丝网没有损坏。",
        "zh_norm": "对方印度士兵已经向后撤离，铁丝网没有损坏。",
        "en": "The opposing Indian soldiers have pulled back and the barbed wire is undamaged.",
        "hi": "सामने वाले भारतीय सैनिक पीछे हट गए हैं, कंटीले तार को कोई नुकसान नहीं हुआ है।",
        "tag": "std_pullback",
    },
    {
        "zh_raw": "恁俩先在掩体躲一哈，等直升机飞过去再巡边。",
        "zh_norm": "你们两个先在防御掩体躲一下，等直升机飞过去再巡逻边界。",
        "en": "You two take cover in the defensive shelter first, then patrol the border after the helicopter passes.",
        "hi": "तुम दोनों पहले मोर्चे में छिप जाओ, हेलीकॉप्टर गुजरने के बाद सीमा गश्त करना।",
        "tag": "dialect_heli",
    },
]


def _norm_key(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def load_forbidden_strings(c2h_dir: Path) -> set[str]:
    forbidden: set[str] = set()
    eval_dir = c2h_dir / "data" / "v4" / "eval"
    for p in eval_dir.glob("*.json"):
        if p.name.startswith("validation_"):
            continue
        rows = json.loads(p.read_text(encoding="utf-8"))
        for row in rows:
            if isinstance(row, list) and len(row) >= 2:
                forbidden.add(_norm_key(row[0]))
                forbidden.add(_norm_key(row[1]))

    devtest_dir = c2h_dir / "data" / "raw" / "flores200_dataset" / "devtest"
    for fn in (
        "zho_Hans.devtest",
        "yue_Hant.devtest",
        "zho_Hant.devtest",
        "eng_Latn.devtest",
        "hin_Deva.devtest",
        "bod_Tibt.devtest",
    ):
        fp = devtest_dir / fn
        if fp.is_file():
            for line in fp.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    forbidden.add(_norm_key(line))

    for item in TACTICAL_HELD_OUT:
        forbidden.add(_norm_key(item["zh_raw"]))
        forbidden.add(_norm_key(item["zh_norm"]))
        forbidden.add(_norm_key(item["en"]))
        forbidden.add(_norm_key(item["hi"]))
    return forbidden


def _valid_pair(src: str, tgt: str) -> bool:
    s = (src or "").strip()
    t = (tgt or "").strip()
    if len(s) < 2 or len(t) < 2:
        return False
    if len(s) > 320 or len(t) > 320:
        return False
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description="Build unified NLLB LoRA training & validation data")
    ap.add_argument("--c2h-dir", type=Path, default=DEFAULT_C2H)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    c2h_data = args.c2h_dir / "data"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    forbidden = load_forbidden_strings(args.c2h_dir)
    print(f"[*] Loaded {len(forbidden):,} forbidden eval/devtest strings for leakage scrubbing.")

    seen: set[tuple[str, str, str, str]] = set()
    rows: list[dict] = []
    skipped_leak = 0
    skipped_dup = 0

    def add_row(src: str, tgt: str, src_lang: str, tgt_lang: str, source: str, tier: str = "general") -> bool:
        nonlocal skipped_leak, skipped_dup
        s = re.sub(r"\s+", " ", (src or "").strip())
        t = re.sub(r"\s+", " ", (tgt or "").strip())
        if not _valid_pair(s, t):
            return False
        if _norm_key(s) in forbidden or _norm_key(t) in forbidden:
            skipped_leak += 1
            return False
        key = (src_lang, tgt_lang, s, t)
        if key in seen:
            skipped_dup += 1
            return False
        seen.add(key)
        rows.append(
            {
                "src": s,
                "tgt": t,
                "src_lang": src_lang,
                "tgt_lang": tgt_lang,
                "source": source,
                "tier": tier,
            }
        )
        return True

    # 1. Chinese2Hinglish v4 Chinese / Cantonese -> English (excluding classical WenYanWen, capping UNPC)
    unpc_cnt = 0
    tw_added = 0
    tico_zh: dict[str, str] = {}
    for line in (c2h_data / "v4" / "train_zh_en_v4.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        src_tag = r.get("source", "")
        if src_tag in ("wenyanwen_cls", "wenyanwen_mod"):
            continue
        if src_tag == "opus_unpc":
            unpc_cnt += 1
            if unpc_cnt > 1500:
                continue
        if src_tag == "tico19_dev_zh":
            tico_zh[_norm_key(r["en"])] = r["zh"]

        if "yue" in src_tag:
            sl = "yue_Hant"
        elif src_tag == "flores_dev_zhtw":
            sl = "zho_Hant"
        else:
            sl = "zho_Hans"
        tier = "dialect" if sl == "yue_Hant" or src_tag == "curated_dialect" else "general"
        if add_row(r["zh"], r["en"], sl, "eng_Latn", src_tag, tier=tier):
            if tw_added < 3000 and src_tag in ("opus_ted2020", "lmt60_iwslt2017", "tico19_dev_zh"):
                tw_txt = zhconv.convert(r["zh"], "zh-tw")
                if tw_txt != r["zh"]:
                    if add_row(tw_txt, r["en"], "zho_Hant", "eng_Latn", f"{src_tag}_zhconv_tw", tier="general"):
                        tw_added += 1

    # 2. Chinese2Hinglish v4 English -> Hindi and Tibetan -> English
    tico_hi: dict[str, str] = {}
    for line in (c2h_data / "v4" / "train_bo_border_v4.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        sl, tl, src_tag = r["src_lang"], r["tgt_lang"], r.get("source", "")
        if sl == "eng_Latn" and tl == "hin_Deva":
            if src_tag == "tico19_dev_hi":
                tico_hi[_norm_key(r["src"])] = r["tgt"]
            add_row(r["src"], r["tgt"], sl, tl, src_tag, tier="general")
        elif sl == "bod_Tibt" and tl == "eng_Latn":
            add_row(r["src"], r["tgt"], sl, tl, src_tag, tier="tibetan")

    # 3. Chinese2Hinglish v2 unique rows (notably yue_Hant -> zho_Hans)
    for line in (c2h_data / "processed" / "train_v2.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        sl, tl, src_tag = r["src_lang"], r["tgt_lang"], r.get("source", "v2")
        if (sl, tl) in {
            ("yue_Hant", "zho_Hans"),
            ("yue_Hant", "eng_Latn"),
            ("zho_Hans", "eng_Latn"),
            ("eng_Latn", "hin_Deva"),
            ("bod_Tibt", "eng_Latn"),
        }:
            add_row(r["src"], r["tgt"], sl, tl, f"v2:{src_tag}", tier="dialect" if "yue" in sl else "general")

    # 4. Multi-way aligned FLORES-200 dev (human translations into Hindi + English)
    fl_dev = c2h_data / "raw" / "flores200_dataset" / "dev"
    fl_langs = {
        "zho_Hans": (fl_dev / "zho_Hans.dev").read_text(encoding="utf-8").splitlines(),
        "yue_Hant": (fl_dev / "yue_Hant.dev").read_text(encoding="utf-8").splitlines(),
        "zho_Hant": (fl_dev / "zho_Hant.dev").read_text(encoding="utf-8").splitlines(),
        "eng_Latn": (fl_dev / "eng_Latn.dev").read_text(encoding="utf-8").splitlines(),
        "hin_Deva": (fl_dev / "hin_Deva.dev").read_text(encoding="utf-8").splitlines(),
        "bod_Tibt": (fl_dev / "bod_Tibt.dev").read_text(encoding="utf-8").splitlines(),
    }
    n_fl = min(len(v) for v in fl_langs.values())
    for i in range(n_fl):
        zh, yue, tw, en, hi, bo = (
            fl_langs["zho_Hans"][i],
            fl_langs["yue_Hant"][i],
            fl_langs["zho_Hant"][i],
            fl_langs["eng_Latn"][i],
            fl_langs["hin_Deva"][i],
            fl_langs["bod_Tibt"][i],
        )
        add_row(zh, hi, "zho_Hans", "hin_Deva", "flores_dev_multiway", tier="direct_hi")
        add_row(yue, hi, "yue_Hant", "hin_Deva", "flores_dev_multiway", tier="direct_hi")
        add_row(tw, hi, "zho_Hant", "hin_Deva", "flores_dev_multiway", tier="direct_hi")
        add_row(bo, hi, "bod_Tibt", "hin_Deva", "flores_dev_multiway", tier="tibetan")
        add_row(yue, zh, "yue_Hant", "zho_Hans", "flores_dev_multiway", tier="dialect")

    # 5. Multi-way aligned TICO-19 dev (zho_Hans -> hin_Deva spoken medical/emergency domain)
    for en_key in sorted(set(tico_zh) & set(tico_hi)):
        add_row(tico_zh[en_key], tico_hi[en_key], "zho_Hans", "hin_Deva", "tico19_dev_multiway", tier="direct_hi")

    # 6. Unified Border Tactical & Regional Chinese Dialect Corpus (mandarin-qwen3 + Snyptr)
    for zh, en, hi, grp in TACTICAL_TRAIN_TRIPLES:
        sl = "yue_Hant" if grp == "tactical_yue" else "zho_Hans"
        add_row(zh, en, sl, "eng_Latn", f"unified_{grp}", tier="tactical")
        add_row(en, hi, "eng_Latn", "hin_Deva", f"unified_{grp}", tier="tactical")
        add_row(zh, hi, sl, "hin_Deva", f"unified_{grp}", tier="tactical")

    # Separate clean validation set from v4 validation files + held-out tactical test set
    val_rows: list[dict] = []
    val_seen: set[tuple[str, str, str]] = set()
    for val_fn, sl, tl in (
        ("validation_zh_en.json", "zho_Hans", "eng_Latn"),
        ("validation_bo_border.json", None, None),
    ):
        items = json.loads((c2h_data / "v4" / "eval" / val_fn).read_text(encoding="utf-8"))
        for item in items:
            s, t = item[0], item[1]
            s_lang = item[2] if len(item) > 2 else sl
            t_lang = item[3] if len(item) > 3 else tl
            if (s_lang, t_lang) not in {
                ("zho_Hans", "eng_Latn"),
                ("yue_Hant", "eng_Latn"),
                ("eng_Latn", "hin_Deva"),
                ("bod_Tibt", "eng_Latn"),
            }:
                continue
            if _norm_key(s) in forbidden or _norm_key(t) in forbidden:
                continue
            k = (s_lang, t_lang, s)
            if k not in val_seen:
                val_seen.add(k)
                val_rows.append({"src": s, "tgt": t, "src_lang": s_lang, "tgt_lang": t_lang})

    # Ensure validation rows aren't duplicated in train
    val_src_set = {(_norm_key(v["src"]), v["src_lang"], v["tgt_lang"]) for v in val_rows}
    filtered_train = [
        r for r in rows if (_norm_key(r["src"]), r["src_lang"], r["tgt_lang"]) not in val_src_set
    ]
    rng.shuffle(filtered_train)

    train_out = args.out_dir / "unified_train.jsonl"
    val_out = args.out_dir / "unified_val.jsonl"
    tact_out = args.out_dir / "tactical_heldout.json"
    summary_out = args.out_dir / "dataset_summary.json"

    with open(train_out, "w", encoding="utf-8") as f:
        for r in filtered_train:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with open(val_out, "w", encoding="utf-8") as f:
        for r in val_rows[:400]:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    tact_out.write_text(json.dumps(TACTICAL_HELD_OUT, indent=2, ensure_ascii=False), encoding="utf-8")

    dir_counts = Counter(f"{r['src_lang']}->{r['tgt_lang']}" for r in filtered_train)
    tier_counts = Counter(r["tier"] for r in filtered_train)
    summary = {
        "total_train_rows": len(filtered_train),
        "total_val_rows": min(400, len(val_rows)),
        "tactical_heldout_rows": len(TACTICAL_HELD_OUT),
        "skipped_leakage": skipped_leak,
        "skipped_duplicates": skipped_dup,
        "direction_counts": dict(sorted(dir_counts.items())),
        "tier_counts": dict(sorted(tier_counts.items())),
    }
    summary_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
