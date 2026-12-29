"""培育模式与考试主表。字段和实测位置依据 matto49/hiro-gakumas-hero
df0d2ae9 state/modes.py (AGPL-3.0-or-later)，数据由同版规则库提供。
"""

import re
from dataclasses import dataclass

HAJIME, NIA, HIF = 'hajime', 'nia', 'hif'
DEFAULT_FAMILY = HAJIME
NIA_EASY_KEY = 'pitem_00-3-330-0'
LESSON_KINDS = ('normal', 'sp', 'hard')
LEGEND_LESSON_PRODUCES = {'produce-006'}
LESSON_LEVEL_FALLBACK = {('produce-001', 'hard'): ('produce-002',)}
EXAM_STEPS = {
    'produce-001': {'mid1': 6, 'final': 13},
    'produce-004': {'mid1': 9, 'mid2': 18, 'final': 27},
}
STAGE_ORDER = ('mid1', 'mid2', 'final')
STAGE_KIND = {f'ProduceStepType_Audition{kind.title()}': kind for kind in STAGE_ORDER}


@dataclass(frozen=True)
class Mode:
    produce_id: str
    family: str
    difficulty: str
    pass_rank: int


# 不同家族会显示同一个难度名，只接受具体的培育编号。
MODES = {
    f'produce-{number:03}': Mode(f'produce-{number:03}', group, difficulty, 3 if group == HAJIME else 1)
    for group, entries in (
        (HAJIME, ((1, 'regular'), (2, 'pro'), (3, 'master'), (6, 'legend'))),
        (NIA, ((4, 'pro'), (5, 'master'))),
        (HIF, ((7, 'selection'), (8, 'finals'))),
    )
    for number, difficulty in entries
}


def mode(produce_id: str) -> Mode:
    return MODES[produce_id]


def family(produce_id: str | None) -> str | None:
    return MODES[produce_id].family if produce_id in MODES else None


def master():
    """支援卡编译还需要主表版本，复用规则库在当前线程的只读目录。"""
    from agent.production.defaults.assets import source

    return source()._produce_catalog()


def steps(produce_id: str) -> int:
    return int(master().one('Produce', produce_id)['steps'])


def exam_step(produce_id: str, stage: str) -> int | None:
    position = EXAM_STEPS.get(produce_id, {}).get(stage)
    if position is not None or stage != 'final':
        return position
    try:
        return steps(produce_id)
    except Exception:
        return None


def step_from_header(produce_id: str | None, stage: str | None, weeks: int | None) -> int | None:
    if family(produce_id) not in (HAJIME, NIA) or not stage or weeks is None:
        return None
    exam = exam_step(produce_id, stage)
    if exam is None:
        return None
    remaining = int(weeks)
    return exam - remaining if 0 < remaining < exam else None


def exam_style(idol_card_id: str) -> str | None:
    try:
        card = master().one('IdolCard', idol_card_id)
        name = (card.get('examEffectType') or '').removeprefix('ProduceExamEffectType_Exam')
    except Exception:
        return None
    return re.sub(r'(?<!^)([A-Z])', r'_\1', name).lower() or None


def lesson_levels(produce_id: str | None, idol_card_id: str | None, kind: str, clear: int | None) -> list[dict]:
    """返回 CLEAR 线对应的所有候选，保留同阈值的不同档位供调用方判定。"""
    if not produce_id or not idol_card_id or clear is None or kind not in LESSON_KINDS:
        return []
    legend = produce_id in LEGEND_LESSON_PRODUCES
    if legend and kind == 'hard':
        return []
    try:
        catalog = master()
        target = int(clear)
        candidates = [
            row for row in catalog.rows('ProduceStepLessonLevel')
            if int(row.get('successThreshold') or -1) == target
        ]
        if legend:
            # LEGEND 按流派索引。未知流派保留同一课种的全部匹配，仍需 lesson_limits 一致。
            prefix = 'p_step_lesson_level-' + produce_id.replace('-', '_') + '-'
            same_kind = [
                row for row in candidates if row['id'].startswith(prefix)
                and row['id'].rsplit('-', 1)[0].endswith(f'-{kind}')
            ]
            style = exam_style(idol_card_id)
            match = [row for row in same_kind if style and row['id'].startswith(f'{prefix}{style}-{kind}-')]
            return match or same_kind

        plan = (catalog.one('IdolCard', idol_card_id).get('planType') or '').removeprefix('ProducePlanType_Plan')
        for source in (produce_id, *LESSON_LEVEL_FALLBACK.get((produce_id, kind), ())):
            prefix = f"p_step_lesson_level-{source.rsplit('-', 1)[-1]}-plan{plan}-{kind}-"
            if found := [row for row in candidates if row['id'].startswith(prefix)]:
                return found
    except Exception:
        return []
    return []


def lesson_limits(levels: list[dict]) -> tuple[int, int] | None:
    limits = {(int(level['limitTurn']), int(level['resultTargetValueLimit'])) for level in levels}
    return next(iter(limits)) if len(limits) == 1 else None


@dataclass(frozen=True)
class Tier:
    number: int
    audition_type: str
    base_score: int
    vote_unlock: int
    vote_baseline: int
    rank_threshold: int
    parameter_baseline: int
    force_end_score: int
    battle_config_id: str
    npc_group_id: str
    gimmick_group_id: str

    @classmethod
    def from_row(cls, row):
        values = ('baseScore', 'voteCount', 'voteCountBaseLine', 'rankThreshold', 'parameterBaseLine', 'forceEndScore')
        return cls(
            int(row['number']),
            str(row.get('auditionType', '')).removeprefix('ProduceStepAuditionType_'),
            *(int(row.get(key) or 0) for key in values),
            row.get('produceExamBattleConfigId', ''),
            row.get('produceExamBattleNpcGroupId', ''),
            row.get('produceExamGimmickEffectGroupId', ''),
        )


@dataclass(frozen=True)
class Stage:
    kind: str
    tiers: tuple[Tier, ...] = ()


def auditions(produce_id: str, idol_card_id: str) -> list[Stage]:
    catalog = master()
    group = catalog.one('IdolCard', idol_card_id).get('produceStepAuditionDifficultyId')
    by_stage = {kind: [] for kind in STAGE_ORDER}
    for row in catalog.by_id('ProduceStepAuditionDifficulty', group):
        if row.get('produceId') == produce_id and (kind := STAGE_KIND.get(row.get('stepType'))):
            by_stage[kind].append(Tier.from_row(row))
    return [
        Stage(kind, tuple(sorted(tiers, key=lambda tier: tier.number)))
        for kind, tiers in by_stage.items() if tiers
    ]


def audition_turns(produce_id: str, idol_card_id: str, stage: str) -> int | None:
    for selected in auditions(produce_id, idol_card_id):
        if selected.kind == stage and selected.tiers:
            config = selected.tiers[0].battle_config_id
            for battle in master().by_id('ProduceExamBattleConfig', config):
                return int(battle['turn']) if battle.get('turn') else None
            break
    return None
