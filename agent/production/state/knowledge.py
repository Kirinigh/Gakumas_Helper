"""培育的选牌、编成、饮料及轮间规则。

卡号、优先次序和预算参数依据 matto49/hiro-gakumas-hero df0d2ae9
state/knowledge.py (AGPL-3.0-or-later)。评级限原有的やる気路线。
"""

from .produce import ATTRS
from .schedule_templates import builtin_table

CORE_ROLES = ('finisher', 'delayed', 'sustained', 'loop')
SCHEDULE_TEMPLATE, _HP = builtin_table()
OUTING_HP_LINE = int(_HP)
ROLES = {
    'finisher': '终结（届いて！）', 'delayed': '延迟兑现（せのびの魔法）',
    'sustained': '持续兑现（デイドリーミング）', 'loop': '循环 / 抽牌（紙吹雪、ゆめみごこち）',
    'compress': '压缩（仕切り直し、アイドル宣言、紅葉ランニング）', 'extend': '加回合',
    'cash': '不清零兑现', 'motivation': 'やる気', 'genki': '元気',
    'hp': '控血', 'item': '道具触发', 'idol': '偶像固有卡', 'conflict': '冲突',
}
STUDY_LAYOUT = ('A', 'B', 'trouble')
OUTING_LAYOUT = ('paid', 'trouble', 'free')
EFFECT_JA = {
    'ExamCardPlayAggressive': 'やる気', 'ExamReview': '好印象', 'ExamParameterBuff': '好調',
    'ExamLessonBuff': '集中', 'ExamConcentration': '強気', 'ExamFullPower': '全力',
}


def _rating(name, tier, role, note, **flags):
    data = dict(name=name, tier=tier, note=note, **flags)
    if role:
        data['role'] = role
    return data


_MAGIC = 'p_card-02-act-3_186'
_FINISH = 'p_card-02-act-3_039'
_CONFETTI = 'p_card-02-act-2_062'
_DREAM = 'p_card-02-act-1_037'
_CHEER = 'p_card-02-men-1_031'
_EXCITE = 'p_card-02-men-2_004'
_SPIRIT = 'p_card-00-men-3_003'
_RESET = 'p_card-00-men-3_005'
_ANNOUNCE = 'p_card-00-men-2_012'
_TV = 'p_card-00-men-3_012'
YARUKI_CARDS = {
    _MAGIC: _rating('せのびの魔法', 'S', 'delayed', '倒数四至五回合复制，元气定制，最多留两张', must=True, keep=2),
    _FINISH: _rating('届いて！', 'S', 'finisher', '末回合集中得分，优先火力定制', must=True, loop=True),
    'p_card-02-men-3_040': _rating('夢色リップ', None, None, '有更好选项时可以放弃'),
    _CONFETTI: _rating('きらきら紙吹雪', 'S', 'loop', '在收尾前循环过牌', loop=True),
    _DREAM: _rating('デイドリーミング', 'S', 'sustained', '倒数第四回合起持续得分，和せのび冲突时让位', must=True),
    'p_card-02-men-3_002': _rating('私がスター', 'S', 'extend', '增加一回合'),
    _SPIRIT: _rating('アイドル魂', 'S', 'compress', '防止体力消耗增加'),
    _RESET: _rating('仕切り直し', 'S', 'compress', '增加使用数并抽牌'),
    _ANNOUNCE: _rating('アイドル宣言', 'S', 'compress', '增加使用数并抽牌'),
    _EXCITE: _rating('ワクワクが止まらない', 'A', 'motivation', '优先定制为开局入手'),
    'p_card-02-men-2_111': _rating('成長痛', 'A', 'motivation', '会生成眠気，注意末段循环'),
    'p_card-02-act-3_045': _rating('あのときの約束', 'A', 'cash', '保留元气的得分手段'),
    _TV: _rating('テレビ出演', 'B', 'genki', '依赖增加使用数的定制'),
    'p_card-00-men-3_011': _rating('叶えたい夢', 'B', 'genki', '积累元气'),
    'p_card-02-men-2_057': _rating('ゆめみごこち', None, 'loop', '末段循环补やる気', loop=True),
    'p_card-02-act-2_049': _rating('みんな大好き', None, 'loop', '缺少得分牌时用于末段循环'),
    'p_card-02-men-2_056': _rating('止められない想い', None, 'hp', '扣体力且不占行动'),
    'p_card-02-men-2_052': _rating('ひなたぼっこ', None, 'hp', '通过消耗体力控制半血'),
    _CHEER: _rating('えいえいおー', None, 'item', '触发广的固有 P 道具，优先定制やる気', protect=True, keep=2, value=6.0),
    'p_card-02-act-1_071': _rating('がむしゃら', None, 'cash', '得分后保留元气', protect=True),
    'p_card-02-ido-3_105': _rating('エウレカ！', None, 'idol', '广的半血固有卡', protect=True),
    'p_card-00-sup-3_093': _rating('紅葉ランニング', None, 'compress', '压缩牌组'),
}
UPGRADE_ORDER = [_FINISH, _MAGIC, _DREAM, _CONFETTI]
CORE_CARDS = set(UPGRADE_ORDER)
CONFLICT_CARDS = {'p_card-00-men-2_014': 'ハイテンション会让元气增加无效'}
OFF_PLAN_CARDS = {
    'p_card-02-men-1_035': '幸せのおまじない（好印象）', 'p_card-02-men-3_004': '星屑センセーション（好印象）',
    'p_card-02-act-3_050': '輝くキミへ（好印象）', 'p_card-02-men-1_032': '思い出し笑い（好印象）',
    'p_card-02-men-1_009': '励まし（好印象）', 'p_card-02-men-2_060': 'オトメゴコロ消耗やる気转为好印象',
}
SMALL_DECK_CORE = {
    cid: YARUKI_CARDS[cid]['name'] + ' ' + YARUKI_CARDS[cid]['note']
    for cid in (_CONFETTI, _CHEER, 'p_card-02-men-2_057', 'p_card-02-men-2_111')
}
LOW_PICK_NO_DELETE = {'p_card-02-men-3_041': 'ノートの端の決意占用行动，收益有限'}
CULL_AS_IMPRESSION = {'p_card-02-men-3_040': '夢色リップ依赖已有的好印象'}
FINALS_DELETE = ['p_card-02-men-3_041', 'p_card-02-men-3_043', 'p_card-02-men-3_044', 'p_card-02-men-2_056']


def _custom(card_id, effect, reason):
    return card_id, YARUKI_CARDS[card_id]['name'], [effect], reason


_DEFENSE = 'lesson_depend_block_add'
_START = 'initial_add'
_SUSTAIN = _DREAM + '-enc'
CUSTOMIZE_PRIORITY = [
    _custom(_CHEER, 'aggressive_add', 'やる気提升至三级'),
    _custom(_FINISH, _DEFENSE, '增加元气转换得分'),
    _custom(_CONFETTI, _DEFENSE, '提高元气得分系数'),
    _custom(_DREAM, _SUSTAIN, '提高持续得分'),
    _custom(_MAGIC, 'exam_block', '提高元气'),
    _custom(_EXCITE, _START, '开局入手'),
    _custom(_TV, 'playable_value_add', '增加使用数'),
    _custom(_SPIRIT, 'cost_reduce', '降低体力消耗'),
]
CUSTOMIZE_LEVELS = {_CHEER: (3, True), _CONFETTI: (2, False), _DREAM: (2, False)}
SUPPORT_MAIN_TARGET = 4
MEMORY_WANT = [
    (cid, YARUKI_CARDS[cid]['name'], weight, effects, YARUKI_CARDS[cid]['note'])
    for cid, weight, effects in [
        (_DREAM, 5, [_START, _SUSTAIN]), (_CONFETTI, 4, [_DEFENSE, _START]), (_RESET, 3, []),
        (_SPIRIT, 3, ['cost_reduce']), (_FINISH, 2, [_DEFENSE]), (_MAGIC, 2, ['exam_block']),
        (_EXCITE, 2, [_START]), (_ANNOUNCE, 2, []),
    ]
]


def card_role(card_id: str | None) -> str | None:
    return 'conflict' if card_id in CONFLICT_CARDS else YARUKI_CARDS.get(card_id, {}).get('role')


def is_conflict(card_id: str | None) -> bool:
    return card_id in CONFLICT_CARDS or card_id in OFF_PLAN_CARDS


def protected_card_ids() -> set[str]:
    protected = CORE_CARDS.union(entry[0] for entry in MEMORY_WANT)
    for cid, info in YARUKI_CARDS.items():
        if info['tier'] in ('S', 'A') or any(info.get(k) for k in ('must', 'loop', 'protect')):
            protected.add(cid)
    return protected


def is_protected(card_id: str | None) -> bool:
    return bool(card_id) and ('-ido-' in card_id or card_id in protected_card_ids())


def core_keep(card_id: str) -> int:
    return YARUKI_CARDS.get(card_id, {}).get('keep', 1)


def is_once(card_id: str | None) -> bool | None:
    from .context import catalog

    if not card_id:
        return None
    try:
        return 'Lost' in str(catalog().card(card_id, 0).get('playMovePositionType'))
    except (LookupError, RuntimeError, TypeError):
        return None


def small_deck_reject(card_id: str | None) -> str | None:
    if card_id and '-ido-' not in card_id and card_id not in CORE_CARDS and card_id not in SMALL_DECK_CORE:
        if is_once(card_id) is False:
            name = YARUKI_CARDS.get(card_id, {}).get('name', card_id)
            return f'{name} 打出后会回到牌堆，属于小牌组不保留的非核心牌'
    return None


DRAW_CLASSES = ('draw', 'swap')
STAT_DRINK_CLASSES = frozenset(('yaruki', 'genki', 'impression', 'param'))
DRAW_CAP = dict(selection=1, r1=2, r2=2)
BURST_MUST = dict(selection=1, r1=1, r2=2)
CLASS_BUFFS = {
    'yaruki': ('やる気',), 'impression': ('好印象',), 'impression_cash': ('好印象',),
    'kocho': ('好調',), 'shuchu': ('集中',), 'anomaly': ('強気', '全力'),
}
_PRIORITIES = {
    1: [('copy', '复制'), ('draw', '抽牌'), ('action', '加行动'), ('burst', '爆发')],
    2: [('yaruki', 'やる気'), ('fetch', '检索'), ('card', '生成卡'), ('swap', '换手')],
    3: [('upgrade', '强化手牌'), ('recover', '回复'), ('genki', '元気'), ('param', '平加'),
        ('other', '其他'), ('kocho', '好調'), ('shuchu', '集中'), ('anomaly', '指针')],
    4: [('impression', '好印象'), ('impression_cash', '好印象兑现')],
}
DRINK_CLASSES = {
    kind: dict(label=label, tier=tier, order=order, note=f'{label}类饮料')
    for tier, group in _PRIORITIES.items() for order, (kind, label) in enumerate(group)
}
DRINK_CLASSES['unknown'] = dict(label='未知', tier=2, order=9, note='未读到，但占用一个饮料格')
# 顺序有意义。例如换手也含有 card_draw，一次性好印象兑现不能提前当作永久增益。
_EFFECTS = (
    ('copy', ('card_search_effect_play_count_buff',), ''),
    ('action', ('playable_value_add',), ''), ('swap', ('hand_grave_count_card_draw',), ''),
    ('draw', ('card_draw',), ''), ('burst', ('lesson_value_multiple',), ''),
    ('impression_cash', ('lesson_depend_exam_review',), ''), ('impression', ('review',), '好印象'),
    ('yaruki', ('card_play_aggressive',), 'やる気'), ('kocho', ('parameter_buff',), ''),
    ('shuchu', ('lesson_buff',), '集中'), ('anomaly', ('exam_concentration', 'exam_preservation'), '全力値'),
    ('fetch', ('card_move',), ''), ('card', ('card_create', 'force_play_card'), ''),
    ('upgrade', ('card_upgrade',), ''), ('recover', ('stamina_recover',), ''),
    ('genki', ('exam_block',), ''), ('param', ('exam_lesson-',), ''),
)
_DRINK_CLASS_CACHE = {}


def _classify(row):
    effects = ' '.join(row['produceDrinkEffectIds'])
    description = ''.join(part.get('text') or '' for part in row.get('produceDescriptions') or [])
    for category, terms, marker in _EFFECTS:
        if (marker and marker in description) or any(term in effects for term in terms):
            return category
    return 'other'


def drink_class(drink_id: str | None) -> str:
    if not drink_id:
        return 'unknown'
    if drink_id not in _DRINK_CLASS_CACHE:
        from .context import catalog

        try:
            result = _classify(catalog().by_id('ProduceDrink', drink_id)[0])
        except (LookupError, TypeError, AttributeError, RuntimeError):
            result = 'other'
        _DRINK_CLASS_CACHE[drink_id] = result
    return _DRINK_CLASS_CACHE[drink_id]


def drink_label(drink_id: str | None) -> str:
    return DRINK_CLASSES[drink_class(drink_id)]['label']


SELECTION_TARGETS = {1: (10463, 14001), 2: (80611, 146364), 3: (204894, 390910)}
FINALS_WIN_LINE = 1_110_000
IDOL_TREND = {'shro': ('balance', ATTRS)}
TURN_SPLIT = {
    style: dict(s1=(5, 3, 2), s2=split, s3=split, r1=(4, 3, 2), r2=split)
    for style, split in [('balance', (5, 4, 3)), ('spike', (6, 3, 3))]
}
STAR_RANK_LINES = (0, 20, 50, 100, 200, 300, 400, 600, 800, 1000, 1200)
FINALS_STAR_LINES = dict(r1=600, r2=800)
FINALS_PARAM_LINES = {'balance': {'流1': (None, 1926), '流2': (None, None), '流3': (1088, 1092)}}
FINALS_DECK_TARGET = 22
SELECTION_CONSULT_DAYS = (12,)
SELECTION_GUIDANCE_DAY = 19
SELECTION_P_FLOW = {14: -50, 15: 30, 16: 80, 18: 30}
FINALS_P_VALUE = dict(r1_reward=200, need_base=200, per_card=50, high=150, low=20)
FINALS_REFERENCE_PERMIL = dict(Vo=37260, Da=33410, Vi=23230)
INTERVAL_HP_TARGET = {'shro': 'half+1'}


def idol_trend(idol_card_id: str) -> tuple[str, tuple[str, str, str]]:
    return IDOL_TREND[idol_card_id.split('-', 2)[1]]


def selection_p_income(after_step: int, before_step: int = SELECTION_GUIDANCE_DAY) -> int:
    return sum(SELECTION_P_FLOW.get(day, 0) for day in range(after_step + 1, before_step))


def interval_hp_target(idol_id: str | None, max_hp: int) -> int:
    idol = (idol_id or '').partition('-')[2].partition('-')[0]
    if INTERVAL_HP_TARGET.get(idol) == 'half+1':
        return (max_hp // 2) + 1
    return max_hp


def interval_p_value(p_at_interval: float, deck_size: int | None) -> float:
    schedule = FINALS_P_VALUE
    missing = 0 if deck_size is None else max(0, FINALS_DECK_TARGET - deck_size)
    reserve = schedule['need_base'] + schedule['per_card'] * missing
    p = max(0.0, p_at_interval)
    return min(reserve, p) * schedule['high'] + max(0.0, p - reserve) * schedule['low']


def template_option(mode: str, step: int, stamina: int, idol: str | None = None) -> str | None:
    from .schedule_templates import resolve

    resolved = resolve(mode, step, idol=idol, stamina=stamina)
    return resolved.primary if resolved else None
