"""回忆编成与培育选卡共用的流派、优先级和词条估价。

社区权重、定制键、说明文字及规则取自 matto49/hiro-gakumas-hero
df0d2ae9 state/memory_priority.py (AGPL-3.0-or-later)。
每条保留原攻略来源，表内顺序也是缺卡推荐及同分比较的依据。
"""

import re

DEFAULT_PROFILE = "yaruki"
AB_PENALTY = 15
AB_BONUS = 8

CUSTOM_TEXT_KEYS = {
    "initial_add": ("開始時手札", "レッスン開始時手札に入る"),
    "aggressive_add": ("やる気+", "やる気＋"),
    "exam_block": ("元気+", "元気＋"),
    "lesson_depend_block_add": ("パラメータ上昇", "元気の"),
    "cost_reduce": ("コスト", "コスト削減"),
    "play_trigger_change": ("元気が15以上",),
    "cost_parameter_buff_reduce": ("好調消費",),
    "lesson_buff_add": ("集中+", "集中＋"),
    "exam_playable_value_add": ("スキルカード使用数追加",),
    "play_move_position_type_change-grave": ("捨札", "捨て札"),
    "review_add": ("好印象+", "好印象＋"),
    "exam_concentration": ("強気",),
}


def _entry(
    card_id: str, name: str, weight: int, role: str, sources: str, *customs: tuple[str, int, str],
    penalty: int = 0, alts: tuple[str, ...] = (), conflicts: tuple[str, ...] = (), **extras
) -> dict:
    # 只有要求开局获得的卡扣中途入手分。可选加分项和槽位保持缺省，不填假值。
    return {
        "card_id": card_id, "name": name, "weight": weight, "role": role,
        "timing": "start" if penalty else "any", "timing_penalty": penalty,
        "customs": list(customs), "sources": sources.split(),
        "alts": list(alts), "conflicts": list(conflicts), **extras,
    }


_COST = ("cost_reduce", 6, "コスト -2")
_STAMINA = ("stamina_consumption_down", 2, "消費体力減少")
_RESTART = ("仕切り直し",)
_DECLARE = ("アイドル宣言",)

MEMORY_PRIORITY = [
    _entry("p_card-02-men-2_004", "ワクワクが止まらない", 100, "开局 / 核心（やる気引擎，选拔①就要用）", "いおん14 wiki wiki论坛 もりし game8",
           ("initial_add", 8, "開始時手札に入る [wiki][もりし]"), ("aggressive_add", 6, "やる気+ 更强 [いおん14]"),
           penalty=25, alts=("ゆめみごこち（[wiki] 有它可代替 Wkwk）",)),
    _entry("p_card-02-act-3_186", "せのびの魔法", 96, "兑现（延迟：剩 5–6 回合打，之后按元气结算）", "いおん14 いおん15 もなみ もりし game8",
           ("exam_block", 8, "元気 定制 [もりし]"), ("exam_card_play_aggressive", 4, "やる気 定制"), timing_bonus_start=3),
    _entry("p_card-02-act-1_037", "デイドリーミング", 93, "核心（持续：元気≥30 时装上，之后每回合按元气得分）", "もなみ wiki wiki论坛 game8 もりし",
           ("enc_", 8, "持续效果强化 [game8]"), ("play_trigger_change", 6, "使用条件 元気30→15"), penalty=15,
           conflicts=("仕切り直し：开局在手、元気不够打不出时会被换手牌洗进弃牌（第六局选拔③，协调 4a）",)),
    _entry("p_card-02-act-3_039", "届いて！", 90, "兑现（终结：末回合按元气 400%+ 得分）", "いおん14 いおん15 wiki论坛 もりし game8",
           ("lesson_depend_block_add", 8, "パラメータ+（元気倍率）定制 [もりし][wiki论坛]")),
    _entry("p_card-02-men-3_002", "私がスター", 85, "兑现辅助（回合追加 +1，延长兑现窗口）", "もなみ wiki wiki论坛",
           ("exam_card_upgrade", 4, "手札强化"), ("cost_review_reduce", 3, "好印象消費 -1"), timing_bonus_start=3),
    _entry("p_card-00-men-3_005", "仕切り直し", 84, "压缩 / 过牌（SSR 共通，选拔里很难拿到）", "いおん14 game8",
           _COST, ("stamina_consumption_down", 3, "消費体力減少"), timing_bonus_start=3,
           alts=("アイドル宣言", "テレビ出演"), conflicts=("デイドリーミング（开局入手时）",)),
    _entry("p_card-02-act-2_062", "きらきら紙吹雪", 72, "循环 / 兑现（定制后是循环核心）", "game8 いおん15 wiki论坛",
           ("lesson_depend_block_add", 8, "元気依存パラメータ+ 定制 [game8][wiki论坛]"),
           note="选拔里大多拾得到、再定制 [wiki论坛]，所以带入优先度低于上面几张"),
    _entry("p_card-00-men-3_003", "アイドル魂", 68, "压缩（使用数 +1，下回合手牌强化）", "いおん15 game8 いおん01",
           ("cost_reduce", 6, "コスト -2 [game8][いおん01]"), ("block_add", 3, "元気+"), alts=_DECLARE),
    _entry("p_card-02-men-2_057", "ゆめみごこち", 55, "开局 / やる気（Wkwk 的替代）", "wiki wiki论坛",
           ("exam_lesson_depend_block", 6, "元気依存 定制 [wiki论坛]"), penalty=10, alts=("ワクワクが止まらない",)),
    _entry("p_card-00-men-2_012", "アイドル宣言", 52, "压缩 / 过牌（抽 2、使用数 +1）", "いおん14 もりし game8",
           ("exam_block", 3, "元気 定制"), _STAMINA, alts=_RESTART),
    _entry("p_card-00-men-3_012", "テレビ出演", 50, "压缩 / 再动", "いおん14 いおん09",
           ("exam_playable_value_add", 6, "再动 定制（[いおん09] 电视演出须有再动定制）"), alts=_RESTART),
]

MEMORY_EXCLUDE = {
    "p_card-02-men-3_040": "夢色リップ（用户：不到必拿；4a：本战冲突牌）",
    "p_card-02-men-2_100": "気まぐれハート（4a：本战冲突牌）",
    "p_card-02-men-3_043": "トキメキ（4a：本战冲突牌）",
    "p_card-02-men-3_044": "手書きのメッセージ（4a：本战冲突牌）",
    "p_card-02-men-2_056": "止められない想い（4a：本战冲突牌）",
    "p_card-02-men-3_041": "ノートの端の決意（4a：本战冲突牌）",
}
REACT_TRIGGERS = {"きらきら紙吹雪": 10, "ワクワクが止まらない": 8, "本番前夜": 6, "リズミカル": 5, "届いて！": 4}
SLEEP_TRIGGERS = {"ひなたぼっこ": 5}

SENSE_SPOTLIGHT = [
    _entry("p_card-01-men-2_037", "存在感", 95, "循环核心（好调消费 -1 定制后才转得动）", "いおん09",
           ("cost_parameter_buff_reduce", 10, "好調消費 -1 [いおん09：必须定制]"), slot="B", upgrade_bonus=3),
    _entry("p_card-01-act-3_185", "脚光", 94, "输出核心（好调 ≤20 时每用两张追加输出，集中 3 倍）", "いおん09",
           ("lesson_buff_add", 8, "集中 定制 [いおん09]"), ("cost_parameter_buff_reduce", 4, "好調消費 -1"),
           slot="B", upgrade_bonus=8, note="脚光必须强化 [いおん09]"),
    _entry("p_card-01-act-2_001", "シュプレヒコール", 88, "开局再动刀（集中角色尤其适合预带）", "いおん09",
           ("cost_lesson_buff_reduce", 4, "集中消費 -1"), ("exam_card_upgrade", 3, "手札强化"),
           slot="B", penalty=10, timing_bonus_start=4, note="「再动刀」= 带使用数 +1 的攻击卡，按卡面对到シュプレヒコール（推断）"),
    _entry("p_card-01-men-3_006", "国民的アイドル", 86, "核心（下一张卡效果再发动一次）", "いおん09 いおん01",
           ("block_add", 6, "元気 定制 [いおん01]"), ("exam_lesson-0006", 3, "パラメータ+"), slot="B"),
    _entry("p_card-00-men-3_005", "仕切り直し", 84, "过牌（SSR 共通，选拔里很难拿到）", "いおん09",
           _COST, ("stamina_consumption_down", 3, "消費体力減少"), slot="A", alts=_DECLARE),
    _entry("p_card-00-men-2_012", "アイドル宣言", 82, "压缩 / 过牌（抽 2、使用数 +1）", "いおん09",
           ("exam_block", 3, "元気 定制"), _STAMINA, slot="A", alts=_RESTART),
    _entry("p_card-01-men-2_104", "精神統一", 78, "循环（抽牌，集中效果定制）", "いおん09",
           ("lesson_buff_add", 8, "集中 定制 [いおん09]"), slot="B"),
    _entry("p_card-00-men-3_012", "テレビ出演", 70, "压缩 / 再动（要有再动定制）", "いおん09",
           ("exam_playable_value_add", 10, "再动 定制 [いおん09：电视演出须有再动定制]"), slot="A", alts=_RESTART),
    _entry("p_card-01-men-2_099", "一発勝負", 60, "一次性集中（生成眠気，要配夏夜删）", "いおん09",
           ("lesson_buff_add", 4, "集中 定制"), slot="A"),
    _entry("p_card-01-act-3_049", "至高のエンタメ", 55, "续航（元気定制）", "いおん01",
           ("exam_block", 6, "元気 定制 [いおん01]"), slot="B"),
]

REVIEW_SMILE = [
    _entry("p_card-02-act-3_187", "びしっとキメ顔", 95, "启动核心（决胜颜：好印象强化 + 每次加好印象时追加输出）", "いおん10",
           ("p_card-02-act-3_187-enc_1", 8, "输出 定制 [いおん10]"), ("review_up", 4, "使用条件 好印象10→6"), slot="B", upgrade_bonus=3),
    _entry("p_card-02-act-3_052", "キセキの魔法", 94, "收尾（眠気 ≥2 张时好印象 400% 两次）", "いおん10",
           ("p_card-02-act-3_001-enc_1", 8, "输出 定制 [いおん10]"), slot="B", upgrade_bonus=3),
    _entry("p_card-02-men-2_111", "成長痛", 86, "循环（必须强化）", "いおん10", ("cost_reduce", 4, "コスト -2"),
           slot="B", upgrade_bonus=10, note="成长痛必须强化 [いおん10]"),
    _entry("p_card-02-act-3_050", "輝くキミへ", 84, "核心（好印象定制）", "いおん10 いおん01",
           ("p_card-02-act-3_050-enc_1", 8, "好印象 定制 [いおん10]"), slot="B", note="「届到你」按卡面对到輝くキミへ（推断；届いて！是元気卡）"),
    _entry("p_card-00-men-3_005", "仕切り直し", 84, "过牌压缩", "いおん10", _COST, slot="A", alts=_DECLARE),
    _entry("p_card-00-men-2_012", "アイドル宣言", 82, "过牌压缩（抽 2、使用数 +1）", "いおん10", _STAMINA, slot="A", alts=_RESTART),
    _entry("p_card-02-men-2_060", "オトメゴコロ", 78, "循环（好印象定制）", "いおん10", ("review_add", 6, "好印象 定制 [いおん10]"), slot="B"),
    _entry("p_card-02-men-2_101", "冒険心", 74, "循环（生成眠気）", "いおん10", ("review_add", 5, "好印象 定制"), slot="B"),
    _entry("p_card-00-men-3_003", "アイドル魂", 70, "压缩（使用数 +1）", "いおん10", _COST, slot="A", alts=_DECLARE),
    _entry("p_card-02-act-2_049", "みんな大好き", 60, "好印象输出", "いおん01", ("lesson_depend_exam_review_add", 5, "好印象依存 定制"), slot="B"),
]

ANOMALY_TSUYOKI = [
    _entry("p_card-03-men-1_050", "巻き返し", 96, "循环核心（定制成可无限次使用）", "いおん12",
           ("play_move_position_type_change-grave", 12, "使用后进弃牌堆（无限次）[いおん12：必须定制]"),
           slot="B", upgrade_bonus=3, note="「卷土重来」= 巻き返し"),
    _entry("p_card-03-act-3_188", "エンターテイナー", 92, "爆发核心（强气 2 时打，指针切换越多越强）", "いおん12",
           ("lesson_add", 5, "パラメータ+"), slot="B", upgrade_bonus=8, note="「演艺家」= エンターテイナー，必须强化"),
    _entry("p_card-03-men-2_112", "フルスロットル", 88, "启动（熱意 +100%、抽 3）", "いおん12",
           ("exam_preservation", 3, "温存 定制"), slot="B", upgrade_bonus=8, note="「全速运转」，必须强化"),
    _entry("p_card-03-act-3_065", "全身全霊", 82, "爆发起手（必须强化）", "いおん12 いおん01",
           ("cost_reduce", 4, "コスト -2"), slot="B", upgrade_bonus=8),
    _entry("p_card-03-act-2_102", "オーバードライブ", 76, "循环（强气 + 使用数 +1）", "いおん12",
           ("cost_reduce", 4, "コスト -2"), slot="B", note="「超速驱动」"),
    _entry("p_card-00-men-3_005", "仕切り直し", 80, "过牌 / 指针切换", "いおん12", _COST, slot="A", alts=_DECLARE),
    _entry("p_card-00-men-2_012", "アイドル宣言", 78, "过牌（抽 2、使用数 +1）", "いおん12", _STAMINA, slot="A", alts=_RESTART),
    _entry("p_card-03-men-2_080", "インフルエンサー", 74, "指针切换（定制强气）", "いおん12 いおん01",
           ("exam_concentration", 6, "強気 定制 [いおん12]"), slot="A", note="「网红」"),
    _entry("p_card-03-men-3_058", "アイドルになります", 72, "观者核心（[いおん01] 观者优先）", "いおん01",
           ("cost_full_power_point_reduce", 4, "全力値消費 -1"), slot="B"),
    _entry("p_card-03-men-1_039", "ハッピー♪", 60, "过牌（带 HIF 再动 / 抽牌能力时更好）", "いおん12", ("cost_reduce", 3, "コスト -2"), slot="A"),
    _entry("p_card-03-men-2_076", "盛り上げ上手", 55, "指针切换（定制过的气氛高手）", "いおん01", ("exam_concentration", 4, "強気 定制"), slot="A"),
]


def _profile(key, name, priority, ab_target, plan_tag, react=None, sleep=None, exclude=None, sources=()):
    return {
        "key": key, "name": name, "plan_tag": plan_tag, "ab_target": ab_target, "priority": priority,
        "by_id": {card["card_id"]: card for card in priority},
        "react": react or {}, "sleep": sleep or {}, "exclude": exclude or {}, "sources": list(sources),
    }


PROFILES = {
    DEFAULT_PROFILE: _profile(
        DEFAULT_PROFILE, "ロジック やる気（Campus 広）", MEMORY_PRIORITY, None, "-02-",
        REACT_TRIGGERS, SLEEP_TRIGGERS, MEMORY_EXCLUDE, ("いおん14", "いおん15", "もなみ", "wiki", "game8", "もりし"),
    ),
    "sense_spotlight": _profile(
        "sense_spotlight", "センス 国民脚光", SENSE_SPOTLIGHT, (2, 2), "-01-",
        {"脚光": 6, "存在感": 6, "精神統一": 5, "国民的アイドル": 5},
        exclude={"p_card-01-act-2_061": "破竹の勢い：要好调 8 以上，不当稳定核心 [いおん09]"},
        sources=("いおん09", "いおん01"),
    ),
    "review_smile": _profile(
        "review_smile", "ロジック 好印象 笑颜", REVIEW_SMILE, (2, 2), "-02-",
        {"オトメゴコロ": 6, "成長痛": 6, "冒険心": 4}, {"ひなたぼっこ": 3}, sources=("いおん10", "いおん01"),
    ),
    "anomaly_tsuyoki": _profile(
        "anomaly_tsuyoki", "アノマリー 强气（热意接龙）", ANOMALY_TSUYOKI, (1, 3), "-03-",
        {"巻き返し": 8, "エンターテイナー": 8, "オーバードライブ": 5, "ハッピー": 5, "カウントダウン": 4, "忍耐力": 4},
        sources=("いおん12", "いおん01"),
    ),
}
PRIORITY_BY_ID = PROFILES[DEFAULT_PROFILE]["by_id"]
EFFECT_PROFILE = {
    f"ProduceExamEffectType_Exam{effect}": key
    for key, effects in (
        (DEFAULT_PROFILE, ("CardPlayAggressive",)),
        ("review_smile", ("Review",)),
        ("sense_spotlight", ("ParameterBuff", "LessonBuff")),
        ("anomaly_tsuyoki", ("Concentration", "FullPower")),
    )
    for effect in effects
}
PROFILE_CAVEAT = {"ProduceExamEffectType_ExamFullPower": "全力型没有专门的社区篇，借用强气表，优先级可能不准"}


def profile_for_idol(idol_card_id: str) -> tuple[str, str | None]:
    """未知效果沿用默认流派。查无偶像或缺少效果字段由调用方处理。"""
    from .context import catalog

    base_id = idol_card_id.replace("i_card-skin-", "i_card-")
    effect = catalog().one("IdolCard", base_id)["examEffectType"]
    return EFFECT_PROFILE.get(effect, DEFAULT_PROFILE), PROFILE_CAVEAT.get(effect)


def card_entry(card_id: str | None, profile: str | None = None) -> dict | None:
    return PROFILES[profile or DEFAULT_PROFILE]["by_id"].get(card_id or "")


def fallback_weight(card_id: str | None, profile: str | None = None) -> int:
    """按本流派给表外卡估分，干劲另查评级和冲突卡。"""
    if not card_id:
        return 0
    rule = PROFILES[profile or DEFAULT_PROFILE]
    if card_id in rule["exclude"]:
        return 0
    if rule["key"] == DEFAULT_PROFILE:
        from .knowledge import YARUKI_CARDS, CONFLICT_CARDS, OFF_PLAN_CARDS

        if card_id in CONFLICT_CARDS or card_id in OFF_PLAN_CARDS:
            return 0
        tier = (YARUKI_CARDS.get(card_id) or {}).get("tier")
        graded = {"S": 45, "A": 40, "B": 30}
        if tier in graded:
            return graded[tier]
    return 20 if "-00-" in card_id or rule["plan_tag"] in card_id else 0


def _quoted(text: str) -> str | None:
    for pattern in (r"[「『](.+?)[」』]", r"まで、(.+?)使用"):
        if match := re.search(pattern, text):
            return match[1].rstrip("+＋")
    return None


def _trigger_value(trigger: str | None, table: dict, plan_default: float, profile: str | None = None) -> float:
    if not trigger:
        return 1.0

    def matches(name):
        return name and (name in trigger or trigger in name)

    # 文字识别可能只保留了部分卡名，重合时按规则表的先后匹配。
    for name, value in table.items():
        if matches(name):
            return value
    if (profile or DEFAULT_PROFILE) == DEFAULT_PROFILE:
        from .knowledge import YARUKI_CARDS

        cards = YARUKI_CARDS.values()
    else:
        cards = PROFILES[profile]["priority"]
    return plan_default if any(matches(card.get("name")) for card in cards) else 0.5


def ability_value(text: str, profile: str | None = None) -> tuple[float, str | None]:
    """返回单条被动的分值和去重键，重复折扣在编成汇总时处理。"""
    rule = PROFILES[profile or DEFAULT_PROFILE]
    text = text.replace("＋", "+")
    if "使用数追加" in text:
        kind = "react"
    elif "眠気" in text and any(word in text for word in ("削除", "除外", "消")):
        kind = "sleep"
    else:
        return 0.0, None
    name = _quoted(text)
    multiplier = 1.5 if "2回" in text or "２回" in text else 1.0
    return multiplier * _trigger_value(name, rule[kind], 3, profile), f"{kind}:{name}"


PARAM_CAP = 3200
PARAM_GAINS = {"Da": 2900, "Vo": 1900, "Vi": 950}
PARAM_FINALS = {"Da": 3150, "Vo": 2170, "Vi": 1170}
ATTR_WORDS = {"Vo": ("ボーカル", "Vo"), "Da": ("ダンス", "Da"), "Vi": ("ビジュアル", "Vi")}
_AMOUNT = re.compile(r"\+\s*([0-9.]+)\s*(%?)")


def parse_param_texts(texts: list[str]) -> dict:
    """分属性汇总固定加成和百分比。跳过概率、回复及条件触发文本。"""
    result = {}
    for text in texts or ():
        if any(token in text for token in ("確率", "回復", "終了時", "使用")):
            continue
        amount = _AMOUNT.search(text.replace("＋", "+"))
        if not amount:
            continue
        for attr, labels in ATTR_WORDS.items():
            if not any(label in text for label in labels):
                continue
            values = result.setdefault(attr, {"fixed": 0, "pct": 0.0})
            value = float(amount[1])
            if amount[2]:
                values["pct"] += value
            else:
                values["fixed"] += int(value)
            break
    return result


def param_points(
    params: dict | None, gains: dict | None = None, finals: dict | None = None, cap: int = PARAM_CAP
) -> float:
    """百分比按培育增量换算。仅在知道对应终值时扣掉超出上限的部分。"""
    gains = gains or PARAM_GAINS
    finals = finals or PARAM_FINALS
    score = 0.0
    for attr, bonus in (params or {}).items():
        if attr not in gains:
            continue
        if isinstance(bonus, dict):
            points = (bonus.get("fixed") or 0) + (bonus.get("pct") or 0) / 100 * gains[attr]
        else:
            points = (bonus or 0) + 0.0
        if attr in finals:
            points = min(points, max(cap - finals[attr], 0))
        score += points
    return score
