"""Gakumas Exam export to the public GKMSUINet UIObs v2 contract.

Effect names, clocks and field semantics follow matto49/hiro-gakumas-hero
df0d2ae9, bench_bridge/uiobs.py (AGPL-3.0-or-later). Schedule masking and
physical slot bindings remain with the live session.
"""

SCHEMA = 'uiobs.v2'
INF = -1
ATTR_TYPE = {'Vo': 1, 'Da': 2, 'Vi': 3}
STANCES = dict(enumerate(('Concentration', 'Preservation', 'FullPower', 'OverPreservation'), 1))
STEPS = ('AUDITION_MID1', 'AUDITION_MID2', 'AUDITION_FINAL')


def idol_card_id(idol):
    return idol.replace('i_card-skin-', 'i_card-') if idol else None


def _labels(*names, **exceptions):
    stems = {key.title().replace('_', ''): key for key in names}
    return {name + 'StatusEffect': kind for name, kind in (stems | exceptions).items()}


# The native status reconciler and tower search also consume these maps.
VALUE_KIND = _labels('lesson_buff', 'aggressive', 'full_power_point', 'enthusiastic', 'anti_debuff',
                     'stamina_consumption_down_fix', 'block_add_down_fix', 'stamina_recover_add')
TURN_AMOUNT_KIND = _labels('review')
FLAG_KIND = _labels(
    'stance_lock', 'stamina_consumption_down', 'stamina_consumption_add', 'block_restriction',
    'block_add_down', 'stamina_recover_restriction', 'buff_consumption_add', 'slump', 'panic',
    ParameterBuffMultiplePerTurn='parameter_buff_multiple', ParameterDebuff='gimmick_parameter_debuff',
    LessonParameterMultipleDependReviewOrAggressive='lesson_parameter_depend',
)
FLAG_KIND.update({f'StanceLock{kind}Effect': 'stance_lock' for kind in ('Concentration', 'FullPower', 'Preservation')})
_RATIO = _labels(
    'lesson_parameter_multiple', 'lesson_parameter_multiple_down', 'lesson_buff_multiple', 'review_multiple',
    FullPowerLessonMultipleAdditive='full_power_lesson_multiple_add',
    ConcentrationLessonMultipleAdditive='concentration_lesson_multiple_add',
    FullPowerPointAdditive='full_power_point_add', LessonBuffAdditive='lesson_buff_gain_multiple',
    ParameterBuffAdditive='parameter_buff_gain_multiple', AggressiveAdditive='aggressive_gain_multiple',
    ReviewAdditive='review_gain_multiple',
)
LAYER_KIND = _RATIO | _labels(
    'review_count_add', 'stamina_consumption_add_fix', 'lesson_debuff',
    EnthusiasticAdditive='enthusiastic_add', LessonBuffAdditiveFix='lesson_buff_gain_fix',
    AggressiveAdditiveFix='aggressive_gain_fix', ParameterBuffAdditiveFix='parameter_buff_gain_fix',
    EnthusiasticMultiple='enthusiastic_gain_permil', ReviewAdditiveFix='timed_gain',
    FullPowerPointAdditiveFix='timed_gain', GrowEffectLessonAddAdditive='timed_gain',
)


def _layer_turns(entry):
    return int(entry.get('turn', INF)) if entry.get('limited') else INF


def _turns(entry):
    """Raw engine timers exclude the current turn before the passing marker."""
    return _layer_turns(entry) + int(bool(entry.get('limited')) and not entry.get('passing'))


def status_turns(entry):
    """Use the same clock for a displayed duration and its inverse at readback."""
    label = entry['cls']
    if (FLAG_KIND.get(label) == 'stance_lock' or entry.get('trig')
            or label in LAYER_KIND and LAYER_KIND[label] not in ('lesson_debuff', 'stamina_consumption_add_fix')):
        return _layer_turns(entry)
    return _turns(entry)


def _effects(state):
    return (state.get('status') or {}).get('effects') or ()


def _extra_actions(st):
    return sum(int(row.get('value') or 0) for row in st.get('effects') or ()
               if row.get('cls') == 'PlayableValueAddStatusEffect')


def _visible(entry):
    raw = entry.get('value')
    label = entry.get('cls')
    if label in VALUE_KIND:
        amount = raw or (entry.get('extra') or {}).get('_count')
        return [VALUE_KIND[label], float(amount), INF] if amount else None
    if label in TURN_AMOUNT_KIND or label == 'ParameterBuffStatusEffect':
        count = int(entry.get('turn') or 0)
        if count > 0:
            if label in TURN_AMOUNT_KIND:
                return [TURN_AMOUNT_KIND[label], float(entry['turn']), INF]
            return ['parameter_buff', float(count), count]
        return None
    if label == 'StartTurnCardDrawDownStatusEffect' and raw:
        return ['card_draw_down', float(raw), 1]
    if label == 'SearchPlayCardLimitStatusEffect':
        return ['play_card_limit', 1., _turns(entry)]
    if label in FLAG_KIND:
        key = FLAG_KIND[label]
        duration = status_turns(entry)
        amount = 1.
    elif label in LAYER_KIND:
        key = LAYER_KIND[label]
        duration = status_turns(entry)
        amount = float(raw or 0) / (1000 if label in _RATIO else 1)
    else:
        return None
    return [key, amount, duration] if duration == INF or duration > 0 else None


def statuses(state):
    rows = [value for entry in _effects(state) if (value := _visible(entry)) is not None]
    if int(state.get('extra_turn') or 0):
        rows.append(['extra_turn', float(state['extra_turn']), INF])
    return rows


def _events(state):
    """Split an activated enchant from a direct delayed effect, even at the same phase."""
    icons, pending = [], []
    for entry in _effects(state):
        event = entry.get('trig')
        if not event or not (uses := int(event.get('limit_count', INF))):
            continue
        trigger = event.get('trigger') or {}
        icon = event.get('enchant_id')
        phases = tuple(map(int, trigger.get('phaseTypes') or ()))
        if icon or phases not in ((21,), (42,)):
            icons.append([icon or trigger.get('id') or '', max(uses, INF), _layer_turns(entry)])
            continue
        threshold = int((trigger.get('phaseValues') or [0])[0])
        remaining = max(0, threshold - int(event.get('turn_count') or 0))
        pending.extend([remaining, effect.get('id'), int(phases == (42,))] for effect in event.get('effects') or ())
    pending.sort(key=lambda row: (row[2], row[0]))
    return icons, pending


def _adjustments(state):
    charges, repeats = [], []
    for entry in _effects(state):
        label = entry.get('cls')
        if label not in ('SearchPlayCardStaminaConsumptionChangeStatusEffect', 'PlayCountBuffStatusEffect'):
            continue
        data = entry.get('extra') or {}
        count = int(data.get('_count') or 0)
        if count <= 0:
            continue
        row = [data.get('_searchId'), int(entry.get('value') or 0), count]
        if label == 'PlayCountBuffStatusEffect':
            repeats.append([*row, _turns(entry)])
        else:
            charges.append(row)
    return charges, repeats


def card_spec(c, customize_ids=None, playable=None):
    """Materialize a card at its current grade, preserving the physical copy's own growth."""
    grade = sum(int(c.get(key) or 0) for key in ('base_upgrade', 'tmp_upgrade')) + len(c.get('support_upgrades') or ())
    view = dict(id=c['card_id'], u=grade)
    overrides = c.get('custom_override')
    counts = c.get('customize_counts') or ()
    if overrides:
        view['c'] = [[branch, int(level)] for branch, level in overrides]
    elif customize_ids and any(counts):
        marks = [[branch, int(level)] for branch, level in zip(customize_ids(view['id'], grade), counts) if level]
        if marks:
            view['c'] = marks
    growth = [row['id'] for row in c.get('grow_after') or () if row.get('id')]
    if growth:
        view['g'] = growth
    if playable is not None:
        view['p'] = int(bool(playable))
    return view


def _sort_key(c):
    return c['id'], c['u'], str(c.get('c')), str(c.get('g'))


def legal_list(legal):
    result = []
    for action in legal:
        kind, *args = action
        if kind in ('play', 'drink'):
            result.append([kind, int(args[0])])
        elif kind in ('skip', 'end_turn', 'end'):
            result.append(['end'])
    return result


def _piles(state, actions, customize_ids, played, plays):
    def read(index, flag=None):
        return card_spec(state['cards'][index], customize_ids, flag)

    zones = state['zones']
    can_play = {action[1] for action in actions if action[0] == 'play'}
    visible = [read(index, slot in can_play) for slot, index in enumerate(zones.get('hand') or ())]
    bags = {zone: sorted(map(read, zones.get(zone) or ()), key=_sort_key) for zone in ('deck', 'grave', 'hold', 'lost')}
    # A recorded play retains the face at action time, before subsequent temporary upgrades.
    history = (state.get('play_log') or [])[-plays:] if plays else ()
    return dict(hand=visible, **bags, played=list(played) if played else list(map(read, history)))


def from_engine(state, exam, legal, *, customize_ids=None, played=()):
    """Project without mutating the native snapshot or disclosing seeds or pile order."""
    attributes = {int(key): int(value) for key, value in state.get('bonus_permil') or ()}
    mode = {key: exam.get(key) for key in ('produce', 'step', 'plan')}
    mode.update(idol=idol_card_id(exam.get('idol')), turn=int(state.get('current_turn') or 1),
                limit=int(state.get('limit_turn') or 0) + int(state.get('extra_turn') or 0),
                types=list(map(int, state.get('turn_types') or ())),
                permil=[attributes.get(key, 0) for key in ATTR_TYPE.values()], crit=list(exam.get('crit') or (0, 0, 0)))
    status = state.get('status') or {}
    stance = STANCES.get(int(status.get('idol_type') or 0))
    stats = {key: int(state.get(key) or 0) for key in ('score', 'stamina', 'max_stamina', 'block')}
    stats.update(playable=int(state.get('remaining_actions') or 0) + _extra_actions(status),
                 plays=int(state.get('turn_card_play_count') or 0))
    actions = legal_list(legal)
    icons, scheduled = _events(state)
    costs, repeats = _adjustments(state)
    return dict(v=SCHEMA, exam=mode, num=stats, stance=[stance, int(status.get('idol_step') or 0) if stance else 0],
                status=statuses(state), ench=icons, **_piles(state, actions, customize_ids, played, stats['plays']),
                drinks=list(state.get('drinks') or ()), legal=actions, timers=scheduled, costs=costs, pcount=repeats)
