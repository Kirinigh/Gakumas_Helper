"""Bridge observed effect units and temporary hand grades to the native host.

Mapping and grade precedence from matto49/hiro-gakumas-hero df0d2ae9,
bench_bridge/screen.py (AGPL-3.0-or-later). Live Core owns screen transactions.
"""
from .uiobs import STEPS, idol_card_id

_DISPLAY = {
    'value': {
        'CardPlayAggressive': 'aggressive', 'Review': 'review', 'LessonBuff': 'lesson_buff',
        'FullPowerPoint': 'full_power_point', 'Enthusiastic': 'enthusiastic', 'AntiDebuff': 'anti_debuff',
        'StaminaConsumptionDownFix': 'stamina_consumption_down_fix', 'GimmickLessonDebuff': 'lesson_debuff',
    },
    'turns': {'ParameterBuff': 'parameter_buff'},
    'pct': {
        'LessonValueMultiple': 'lesson_parameter_multiple', 'LessonValueMultipleDown': 'lesson_parameter_multiple_down',
        'LessonBuffMultiple': 'lesson_buff_multiple', 'ReviewMultiple': 'review_multiple',
    },
    'flag': {
        'ParameterBuffMultiplePerTurn': 'parameter_buff_multiple', 'StaminaConsumptionDown': 'stamina_consumption_down',
        'StaminaConsumptionAdd': 'stamina_consumption_add', 'BlockRestriction': 'block_restriction',
        'BlockAddDown': 'block_add_down', 'StaminaRecoverRestriction': 'stamina_recover_restriction',
        'GimmickSlump': 'slump', 'Panic': 'panic', 'GimmickParameterDebuff': 'gimmick_parameter_debuff',
    },
}
EFFECT_KIND = {'ProduceExamEffectType_Exam' + code: (kind, unit)
               for unit, rows in _DISPLAY.items() for code, kind in rows.items()}
EFFECT_KIND['ProduceExamEffectType_StanceLock'] = ('stance_lock', 'flag')


class ScreenTracker:
    """The older review API needs only the original grade of a visible copy."""

    @staticmethod
    def _find(pool, k):
        family, shown = k
        # Exact grade, then highest lower grade, then lowest higher grade.
        # The caller decides whether the upgrade was actually observable.
        available = (form for form, count in pool.items() if count > 0 and form[0] == family)
        return min(available, key=lambda form: (form[1] > shown, abs(form[1] - shown)), default=None)


def lesson_step_type(rest, produce=None):
    from agent.production.state.modes import LESSON_KINDS, LEGEND_LESSON_PRODUCES

    parts = [token for token in rest.split('-')[1:] if token]
    if parts and parts[0].isdigit():
        return int(parts[0])
    attrs = ('vo', 'da', 'vi')
    if not parts or parts[0] not in attrs:
        return None
    index = attrs.index(parts[0])
    kind = parts[1] if len(parts) > 1 else 'normal'
    if produce in LEGEND_LESSON_PRODUCES and kind in ('normal', 'sp'):
        return 29 + 2 * index + int(kind == 'sp')
    return 1 + 3 * index + (LESSON_KINDS.index(kind) if kind in LESSON_KINDS else 0)


def exam_fields(label, *, idol, plan, crit=None, produce=None):
    """Read the label grammar used by the archived ChinAI practice fixtures.

    Their r2 step was encoded as MID2. This must not override FINAL supplied
    by the current live stage binding.
    """
    name = (label or '').partition('#')[0].lower()
    family, _, stage = name.partition('-')
    identity = idol_card_id(idol)
    if name.startswith('tower'):
        return dict(produce='tower', step=None, plan=0, idol=identity, crit=[0] * 3)
    if family in ('hajime', 'nia'):
        mode = produce or ('produce-001' if family == 'hajime' else 'produce-004')
        if family == 'hajime' and stage.startswith('lesson'):
            return dict(produce=mode, step=lesson_step_type(stage, mode), plan=plan, idol=identity, crit=[0] * 3, lesson=True)
        step = {'mid1': STEPS[0], 'mid2': STEPS[1]}.get(stage, STEPS[2])
        return dict(produce=mode, step=step, plan=plan, idol=identity, crit=list(crit or [0] * 3))
    if name.startswith('qualify'):
        number = int(name.rsplit('-', 1)[-1]) if name[-1:].isdigit() else 1
        mode, step = 'produce-007', STEPS[min(2, max(0, number - 1))]
    else:
        mode, step = 'produce-008', STEPS[int(name == 'r2')]
    return dict(produce=mode, step=step, plan=plan, idol=identity, crit=list(crit or [1] * 3))
