"""Bind the selected GKH stage and physical cards to the pinned exam rules.

Opening fields, lesson IDs and audition selection follow matto49/hiro-gakumas-hero
df0d2ae9, search/exam_env.py (AGPL-3.0-or-later). The rules and RNG are those
of gakumas_exam. The caller owns the live position and any action receipts.
"""

from functools import cache
from collections import defaultdict

from agent.production.paths import MASTER_REVISION, prepare_rules
from agent.production.state.modes import STAGE_KIND, LESSON_KINDS, LESSON_LEVEL_FALLBACK
from agent.production.bench_bridge import tower

STEP_TYPES = {stage: key for key, stage in STAGE_KIND.items()}
PLAN_TYPES = {'ProducePlanType_Common': 1, **{f'ProducePlanType_Plan{i}': 1 + i for i in range(1, 4)}}
LESSON_STEP_TYPES = {
    start + attr * len(kinds) + offset: (attr + 1, kind.upper())
    for start, kinds in ((1, LESSON_KINDS), (29, LESSON_KINDS[:2]))
    for attr in range(3)
    for offset, kind in enumerate(kinds)
}


class ExamUnsupported(ValueError):
    """The request does not identify a supported opening in this ruleset."""


def _master():
    """Use the same enum-converting master as the native host."""
    prepare_rules()
    from gakumas_exam.master import shared

    return shared(MASTER_REVISION)


@cache
def _idols():
    return {row['id']: row for row in tower.master().rows('IdolCard')}


def _idol_card(idol_card_id):
    try:
        return _idols()[idol_card_id]
    except KeyError:
        raise ExamUnsupported(f'主数据里没有偶像卡 {idol_card_id}') from None


@cache
def _auditions():
    rows = defaultdict(list)
    for row in tower.master().rows('ProduceStepAuditionDifficulty'):
        rows[row['id'], row['produceId'], row['stepType']].append(row)
    return rows


def audition_row(idol_card_id: str, produce_id: str, round_key: str, number: int | None = None) -> dict:
    """Midterm and final may share a turn count. NIA tiers also share the same stage."""
    group = _idol_card(idol_card_id)['produceStepAuditionDifficultyId']
    step = STEP_TYPES.get(str(round_key).lower())
    if not step:
        raise ExamUnsupported(f'场次 {round_key} 不是试镜（课程走 from_hif_loadout 的课程写法）')
    matches = _auditions().get((group, produce_id, step), ())
    if number:
        matches = [row for row in matches if int(row.get('number') or 0) == int(number)]
    if len(matches) != 1:
        raise ExamUnsupported(f'{idol_card_id} {produce_id} {step} 编号 {number}：主数据里找到 {len(matches)} 行')
    return matches[0]


@cache
def _lesson_thresholds():
    levels = defaultdict(list)
    for row in tower.master().rows('ProduceStepLessonLevel'):
        levels[int(row.get('successThreshold') or -1)].append(row)
    return levels


def lesson_levels_by_clear(produce_id, idol_card_id, kind, clear, turns=None):
    """Return all matching levels in master order. The host checks observed turns
    with its own extra-turn window, including the shared MASTER course.
    """
    kind = str(kind or 'normal').lower()
    number = str(produce_id or '').rsplit('-', 1)[-1]
    sources = (f'produce-{number}', *LESSON_LEVEL_FALLBACK.get((f'produce-{number}', kind), ()))
    prefixes = tuple(
        f'p_step_lesson_level-{key}-'
        for source in sources
        for key in (source.removeprefix('produce-'), source.replace('-', '_'))
    )
    plan = _idols().get(idol_card_id, {}).get('planType')
    token = f"-plan{plan.rsplit('Plan', 1)[-1]}-" if plan else None
    return [
        row for row in _lesson_thresholds().get(int(clear), ())
        if row['id'].startswith(prefixes) and f'-{kind}-' in row['id']
        and (not token or '-plan' not in row['id'] or token in row['id'])
    ]


def bonus_permils(b):
    """Keep the attribute numbers even if a JSON mapping is out of order."""
    if isinstance(b, dict):
        return {i: int(b[str(i)] if str(i) in b else b[i]) for i in (1, 2, 3) if str(i) in b or i in b}
    return {i: int(v) for i, v in enumerate(b, 1) if i <= 3}


def _weights(config):
    return {i: config[key] for i, key in enumerate(('vocal', 'dance', 'visual'), 1)}


def turn_weights(lo):
    """The planner can use an already observed table without a battle config."""
    key = (lo.get('exam') or {}).get('produce_exam_battle_config_id')
    if key:
        try:
            config = tower.master().battle_config(key)
        except (ImportError, OSError, ValueError, RuntimeError):
            return None
        if config:
            return {i: float(v) for i, v in _weights(config).items()}
    return None


def _stage(lo):
    lesson = lo.get('lesson')
    if lesson:
        turns = [int(lesson['parameter_type'])] * int(lesson['limit_turn'])
        return lo.get('gimmick_group_id'), dict(exam_type=0, turn_types=turns)

    exam = lo.get('exam') or {}
    key = exam.get('produce_exam_battle_config_id')
    if not key:
        if lo.get('tower_id') or lo.get('produce_id') == 'tower':
            raise ExamUnsupported(f"偶像之路 {lo.get('tower_id') or '?'} 第 {lo.get('layer') or '?'} 层缺少考试设置")
        raise ExamUnsupported('编成里没有这场考试的考试设置（battle config），出牌搜索开不了局')
    config = tower.master().battle_config(key)
    if config is None:
        raise ExamUnsupported(f'主数据里没有 battle config {key}')
    # new_exam consumes the turns entry, so never pass a cached dictionary.
    settings = dict(randomize_turns=True, config_weights=dict(_weights(config), turns=int(config['turn'])),
                    bonus_permil=bonus_permils(lo['score_bonus_permils']))
    return exam.get('produce_exam_gimmick_effect_group_id'), settings


def _support(master, value):
    from gakumas_exam.loadout import _support as support_row
    from gakumas_exam.loadout import support_entry

    if not isinstance(value, dict):
        name, _, amount = str(value).partition(':')
        value = dict(id=name, permil=amount or 0)
    if '_supportCardId' in value:
        return value.copy()
    key = value.get('support_card_id') or value.get('id')
    if value.get('permil') is None and value.get('level') is not None:
        return support_entry(master, key, int(value['level']))
    row = support_row(master, key)
    return dict(_supportCardId=key, _filterParameterType=row['produceCardUpgradeLessonParameterType'],
                _cardSearchId=row['upgradeProduceCardSearchId'], _produceCardUpgradePermil=int(value.get('permil') or 0))


def exam_env(lo: dict, seed: int, *, guid_prefix: str = 'card-exam'):
    """Build one opening. Deck order determines instance IDs, including identical copies."""
    master = _master()
    from gakumas_exam.setup import new_exam
    from gakumas_exam.battle import TYPE_ATTR, FidelityBattle, _native

    from .loadout import opening_deck

    deck = opening_deck(master, lo['produce_cards'], guid_prefix)
    if not lo.get('idol_card_id'):
        raise ExamUnsupported(
            f"编成里没有偶像卡（{lo.get('produce_id') or '?'} 第 {lo.get('layer') or '?'} 层：编成页没认出卡名，牌组里也没有专属卡）"
        )
    plan = _idol_card(str(lo['idol_card_id']))['planType']
    supports = [_support(master, entry) for entry in lo.get('supports') or ()]
    gimmick, stage = _stage(lo)
    limit = int(lo['max_stamina'])
    exam = new_exam(
        None, master, seed, **stage, deck=deck, plan_type=PLAN_TYPES.get(plan, 0),
        max_stamina=limit, stamina=int(lo.get('starting_stamina') or limit),
        gimmicks=[gimmick] if gimmick else None, items=list(lo.get('produce_item_ids') or ()),
        drinks=list(lo.get('drink_ids') or ()), supports=supports, skills=list(lo.get('skills') or ()) or None,
        start_enchants=list(lo.get('start_enchant_ids') or ()),
    )
    # Mirror FidelityBattle's own constructors after new_exam. This also
    # extends the final turn template for an extra turn granted on entry.
    attrs = [TYPE_ATTR[code] for code in exam.turn_types]
    battle = FidelityBattle(exam, FidelityBattle._turn_table(exam, attrs, 3), attrs)
    battle.seed = seed
    battle._sync_turns()
    return _native(battle)
