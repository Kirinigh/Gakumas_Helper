"""跨偶像的选牌、删牌和饮料判断。循环件与主效果判据参考
matto49/hiro-gakumas-hero df0d2ae9 brain/flows.py (AGPL-3.0-or-later)，
循环件出处为 game8 的 NIA Master 攻略，编成评级共用回忆优先表。
"""

import re
from functools import cache

from . import guides

STRONG_WEIGHT = 80
OTHER_BUFFS = {'やる気': ('好印象',), '好印象': ('やる気',), '好調': ('集中',), '集中': ('好調',)}
_SENSE = ('p_card-01-men-2_037', 'p_card-01-act-2_001', 'p_card-01-act-3_185')
LOOP_PARTS = {
    'ProduceExamEffectType_ExamLessonBuff': _SENSE,
    'ProduceExamEffectType_ExamParameterBuff': _SENSE,
    'ProduceExamEffectType_ExamReview': ('p_card-02-act-2_049', 'p_card-02-men-2_060', 'p_card-02-act-2_046'),
    'ProduceExamEffectType_ExamCardPlayAggressive': ('p_card-02-men-2_057', 'p_card-02-act-2_062'),
    'ProduceExamEffectType_ExamConcentration': ('p_card-03-men-1_050', 'p_card-03-act-2_102', 'p_card-03-act-3_188'),
    'ProduceExamEffectType_ExamFullPower': ('p_card-03-act-3_053', 'p_card-03-act-3_189'),
}


def exam_effect(idol_card_id: str | None) -> str | None:
    return guides.idol_spec(idol_card_id)[1]


def loop_parts(idol_card_id: str | None) -> tuple[str, ...]:
    # 同一个回忆编成流派可能对应不同循环件，不能用 profile 键来查。
    return LOOP_PARTS.get(exam_effect(idol_card_id), ())


def flow(idol_card_id: str | None) -> str | None:
    from agent.production.state.memory_priority import EFFECT_PROFILE, DEFAULT_PROFILE

    effect = exam_effect(idol_card_id)
    return EFFECT_PROFILE.get(effect, DEFAULT_PROFILE) if effect else None


def priority(idol_card_id: str | None, card_id: str) -> dict | None:
    from agent.production.state.memory_priority import card_entry

    profile = flow(idol_card_id)
    return card_entry(card_id, profile) if profile else None


@cache
def buff_main(card_id: str, word: str) -> bool:
    """只认倍率、使用条件、持续触发或增量效果。单次附送和消耗不能判断打法。"""
    from agent.production.state.context import catalog

    from .cards import description_text

    try:
        text = description_text(catalog().card(card_id, 0)['produceDescriptions'])
    except (KeyError, TypeError, ValueError, RuntimeError, OSError):
        return False
    token = re.escape(word)
    return bool(re.search(rf'{token}(?:の\d+%分パラメータ上昇|が\d+以上の場合、使用可|増加量増加)|以降.*{token}\+', text))


def conflicts(card_id: str, buff: str | None) -> str | None:
    for opposite in OTHER_BUFFS.get(buff, ()):
        if buff_main(card_id, opposite):
            return f'主打{opposite}'
    return None
