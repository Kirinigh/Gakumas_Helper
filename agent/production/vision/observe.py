"""GKH 画面读数到会话记录。兼容 matto49/hiro-gakumas-hero df0d2ae9
vision/observe.py 的日程、候选和置信度定义 (AGPL-3.0-or-later)。
"""

import re
from functools import cache

from agent.production.contracts import FIELD_CATALOG, PageObs, FieldMeta, Observation

SELECTION, FINALS = 'produce-007', 'produce-008'
SELECTION_EXAM_STEPS = {1: 7, 2: 13, 3: 20}
FINALS_EXAM_STEPS = {1: 7, 2: 9}
_ATTR = {'vo': 'Vo', 'da': 'Da', 'vi': 'Vi'}
_EXAM_ATTR = {'vocal': 'Vo', 'dance': 'Da', 'visual': 'Vi'}
_OPTION = dict.fromkeys(('open_lesson', 'self_lesson', 'oikomi', 'lesson'), 'training') | {
    'present': 'gift', 'consult': 'shop', 'special_training': 'special_guidance',
}
_STATUS = {'examcardplayaggressive': 'motivation', 'examreview': 'impression'}
_UNIT = {'%': 'percent', 'ターン': 'turns', '回': 'stack'}
_UNSTABLE = {
    'partial': '手牌抬起或正在打出，只看到部分卡牌',
    'empty': '出牌或发牌期间尚未看到手牌',
    'shifted': '手牌移动中，槽位未对齐',
    'overlay': '过场遮挡手牌，无法判定可用性',
}


def _project(row, keys):
    return {k: row.get(k) for k in keys}


def _include(row, required, optional=()):
    return _project(row, required) | {k: row[k] for k in optional if k in row}


def mode_and_step(exam, days_left):
    """初和 NIA 用下一场考试和剩余周数交给日程层，此处只折算 HIF 天数。"""
    name = exam or ''
    if '本戦' in name:
        match = re.search(r'本戦\s*(\d)', name)
        target = FINALS_EXAM_STEPS.get(int(match[1]) if match else 1)
        mode = FINALS
    elif days_left is not None and (match := re.search(r'選抜試験(\d)', name)):
        target = SELECTION_EXAM_STEPS.get(int(match[1]))
        mode = SELECTION
    else:
        return None, None
    return mode, target - days_left if target and days_left is not None else None


def _menu_row(row):
    kind = row['kind']
    choice = _include(row, ('hp_cost', 'hp_gain'))
    choice.update(option=_OPTION.get(kind, kind), attr=_ATTR.get(row.get('attr')), center=list(row['center']))
    if row.get('sp') is not None:
        choice['sp'] = row['sp']
    if kind == 'oikomi':
        choice['oikomi'] = True
    return choice


def produce_observation(action):
    mode, step = mode_and_step(action.get('exam'), action.get('days_left'))
    params, growth = action.get('params') or {}, action.get('growth_pct') or {}
    caps = {n for n in (action.get('param_caps') or {}).values() if n}
    visible = _project(action, ('stamina', 'max_stamina', 'drinks', 'drink_capacity', 'star', 'advice'))
    visible.update(mode=mode, step=step, produce_point=action.get('p_points'), options=[_menu_row(row) for row in action.get('options') or ()],
                   complete=bool(action.get('complete')), param_cap=next(iter(caps)) if len(caps) == 1 else None)
    if params and None not in params.values():
        visible['params'] = {_ATTR[key]: n for key, n in params.items()}
    if all(growth.get(k) is not None for k in _ATTR):
        visible['growth_permil'] = {attr: round(1000 + 10 * growth[k]) for k, attr in _ATTR.items()}
    if action.get('exam_next'):
        visible.update(exam_next=action['exam_next'], weeks_left=action.get('weeks_left'))
    return {k: v for k, v in visible.items() if v is not None}


def _hand_view(row):
    from agent.production.brain.cards import card_view
    from agent.production.vision.cards import card_version

    card = card_version(row['card_id'], row.get('upgrade') or 0) if row.get('card_id') else None
    view = card_view(row['slot'], card, available=bool(row.get('available')))
    if card is not None and row.get('upgrade', 0) is None:
        view.upgrade = None  # 相邻手牌挡住角标时，只借用基础形态的效果。
    view.badge_score = row.get('badge_score')
    return view


def _drink_views(rows):
    from agent.production import master
    from agent.production.brain.cards import drink_view

    return [drink_view(d['slot'], entry) for d in rows if d and (entry := master.drink_by_asset(d['asset'])) is not None]


def battle_observation(exam):
    """给策略的对象视图。饮料和手牌的槽号保留屏幕上的原位置。"""
    effects, counters = exam.get('statuses') or [], exam.get('status') or {}
    state = _project(exam, ('remaining_turns', 'hp', 'genki'))
    state.update(score=exam.get('my_score'), hand=[_hand_view(c) for c in exam.get('hand') or ()],
                 drinks=_drink_views(exam['drinks']) if exam.get('drinks') else [], buffs={})
    understood = bool(effects)
    for row in effects:
        key = row.get('key')
        if row.get('kind') == 'status' and not key:
            understood = False
        name = row.get('name') or key
        if name and key not in _STATUS:
            state['buffs'][name] = row.get('value')
    for key, attr in _STATUS.items():
        value = counters.get(key, counters.get(attr))
        state[attr] = 0 if value is None and understood else value
    return state


@cache
def _effect_types():
    from agent.production import master

    return {key.removeprefix('ProduceExamEffectType_').lower(): key
            for (key,) in master.rows('SELECT DISTINCT effectType FROM ProduceExamEffect') if key}


def statuses_observation(entries):
    effects = []
    for row in entries or ():
        enchant = row.get('kind') == 'enchant'
        key = None if enchant else row.get('key')
        kind = None if enchant else row.get('type') or (_effect_types().get(key) if key else None)
        unit = _UNIT.get(row.get('unit'), 'none' if enchant else 'stack')
        effects.append(dict(type=kind, name=row.get('name') or key, value=row.get('value'), unit=unit))
    return effects


def _exam(raw):
    # 画面提供的牌区、对手名次和轮次直接带入。手牌缺键和已读空列表必须区分。
    state = _project(raw, ('deck_count', 'pitem_charges', 'rank_line', 'participants', 'pitems', 'unrecognized_cards',
                           'npc_scores', 'my_rank_index', 'drink_slots', 'finals', 'finals_round', 'multiplier_pct'))
    state.update(battle_observation(raw))
    for key in ('hand', 'drinks'):
        state[key] = [item.to_dict() for item in state[key]] if key in raw else None
    if raw.get('hand_layout') in _UNSTABLE:
        state['hand'] = None
    if 'statuses' in raw:
        state['statuses'] = statuses_observation(raw['statuses'])
    if 'statuses' not in raw or any(not (row.get('name') or row.get('key')) for row in raw['statuses'] or ()):
        state['buffs'] = None
    pct = state['multiplier_pct']
    state['multiplier_permil'] = pct * 10 if pct is not None else None
    state['attr'] = _EXAM_ATTR.get(raw.get('attr'))
    state['stance'] = _project(raw['stance'], ('type', 'step', 'full_power_point')) if raw.get('stance') else None
    return state


_GRID = ('index', 'row', 'col', 'card_id', 'name', 'upgrade', 'customized', 'center', 'dimmed')
_CHANGE = ('index', 'slot', 'card_id', 'name', 'upgrade', 'recommended', 'center')
_BOTTLE = ('index', 'drink_id', 'name', 'center', 'method')


def _offer(row):
    return dict(_project(row, ('slot', 'card_id', 'name')), recommended=bool(row.get('recommended')),
                upgrade=row.get('upgrade', int(bool(row.get('upgraded')))))


def _drink_offer(row):
    from agent.production import master

    found = master.drink_by_asset(row['asset_id']) if row.get('asset_id') else None
    return dict(_project(row, ('slot', 'name', 'score')), drink_id=found.id if found else None)


def _fields(scene, raw):
    """字段白名单沿用契约。仅对命名、槽位、可见性需要转换的页面做额外处理。"""
    if scene == 'ACTION_SELECT':
        return produce_observation(raw)
    if scene == 'HIF_EXAM':
        return _exam(raw)
    fields = _project(raw, FIELD_CATALOG[scene])
    match scene:
        case 'HIF_EXAM_RESULT':
            fields['score'] = raw.get('my_score')
        case 'SELECT_PITEM':
            fields['pitems'] = raw.get('options')
        case 'SELECT_CARD':
            fields['candidates'] = [_offer(row) for row in raw.get('options') or ()]
        case 'SELECT_DRINK':
            fields['candidates'] = [_drink_offer(row) for row in raw.get('options') or ()]
            if fields['held'] is not None:
                fields['held'] = [_project(row, _BOTTLE) for row in fields['held']]
        case 'PDRINK_MAX':
            columns = (*_BOTTLE, 'y')
            if fields['held'] is not None:
                fields['held'] = [_include(row, columns, ('partial', 'candidates')) for row in fields['held']]
            fields['incoming'] = _project(raw['incoming'], columns) if raw.get('incoming') else None
            if fields['incomings'] is not None:
                fields['incomings'] = [_project(row, columns) for row in fields['incomings']]
        case 'PRODUCE_START_CONFIRM':
            keys = ('slot', 'support_card_id', 'level', 'name', 'type')
            fields['supports'] = [{k: support[k] for k in keys} for support in fields['supports'] or ()] or None
        case 'CONSULT':
            if fields['complete'] is False:
                fields['shelf'] = None
            if fields['drinks_full'] and fields['drinks'] is not None:
                fields['drink_capacity'] = len(fields['drinks'])
            fields['drinks_full'] = fields['drinks_full'] or None
        case 'SPECIAL_GUIDANCE':
            fields['agree'] = None
            if fields['menu']:
                fields['menu'] = {k: v for k, v in fields['menu'].items() if k != 'y'}
        case 'SKILL_CARD_CHANGE_1':
            fields['candidates'] = [_project(row, _CHANGE) for row in fields['candidates'] or ()]
        case 'SKILL_CARD_CHANGE_2' | 'SKILL_CARD_ENHANCE' | 'SKILL_CARD_REMOVAL' | 'DECK_LIST':
            if scene != 'DECK_LIST' or 'cards' in raw:
                fields['cards'] = [_include(row, _GRID, ('deck_index', 'screen')) for row in fields['cards'] or ()]
            if scene == 'SKILL_CARD_ENHANCE':
                fields['trigger'] = None  # 动作来源由实际触发页补齐。
    return fields


# 未标明的字段来自文字。没有可靠单一识别方法的组合状态保留 vision。
_CHOICE_METHODS = {'derived': 'selected complete'}
_GRID_METHODS = {'derived': 'selected_card agree deck_complete deck_screens', 'template': 'cards selected'}
_METHODS = {
    'ACTION_SELECT': {'derived': 'mode step complete', 'digits': 'params star', 'template': 'drinks drink_capacity',
                      'vision': 'exam_next weeks_left'},
    'HIF_EXAM': {'digits': 'remaining_turns hp genki score pitem_charges', 'template': 'hand drinks pitems motivation impression buffs stance drink_slots',
                 'derived': 'unrecognized_cards exam_label', 'vision': 'deck_count npc_scores my_rank_index multiplier_permil statuses finals finals_round'},
    'HIF_EXAM_RESULT': {'derived': 'rank'},
    'SELECT_CARD': {'vision': 'candidates recommended'},
    'SELECT_DRINK': {'template': 'candidates held'},
    'SELECT_PITEM': {'template': 'pitems', 'derived': 'selected', 'vision': 'confirm_enabled'},
    'PRODUCE_START_CONFIRM': {'template': 'supports', 'derived': 'main_attr'},
    'STUDY': _CHOICE_METHODS, 'OUTING': _CHOICE_METHODS,
    'EVENT_CHOICE': {'template': 'dialogue_only', 'derived': 'selected complete none_selected'},
    'CONSULT': {'template': 'shelf drinks drink_capacity', 'vision': 'drinks_full'},
    'DECK_LIST': {'template': 'deck cards', 'derived': 'complete problems'},
    'SKILL_CARD_CHANGE_1': {'vision': 'candidates', 'derived': 'complete'},
    'SKILL_CARD_CHANGE_2': _GRID_METHODS, 'SKILL_CARD_REMOVAL': _GRID_METHODS, 'SKILL_CARD_ENHANCE': _GRID_METHODS,
    'PDRINK_MAX': {'template': 'complete'},
    'SPECIAL_GUIDANCE': {'template': 'cards selected agree scrollable complete at_top'},
    'ACQUIRE': {'template': 'agree'}, 'GIFT': {'template': 'bag'},
    'HIF_FINALS_RANKING': {'derived': 'rank finals_round final passed'},
    'HIF_ROUND_INTERVAL': {'template': 'interval', 'derived': 'complete'},
}


def _minimum(rows, key='score'):
    scores = [row[key] for row in rows if row and row.get(key) is not None]
    return round(min(scores), 3) if scores else None


def _exam_quality(raw, fields):
    hand = raw.get('hand') or []
    info = {'drinks': (_minimum(raw.get('drinks') or ()), None), 'pitems': (_minimum(raw.get('pitems') or ()), None)}
    if raw.get('hand_layout') in _UNSTABLE:
        info['hand'] = (0., _UNSTABLE[raw['hand_layout']])
    elif hand:
        notes = []
        if raw.get('unrecognized_cards'):
            notes.append(f"{raw['unrecognized_cards']} 张未认出")
        replaced = [f"{c['art_name']}→{c.get('name')}" for c in hand if c.get('art_name')]
        if replaced:
            notes.append('以卡名纠正卡面 ' + '、'.join(replaced))
        obscured = [str(c['slot']) for c in hand if c.get('badge_text') and c.get('badge_score') is None]
        if obscured:
            notes.append('徽章未完整读到的槽位 ' + ','.join(obscured))
        scores = [row.get('confidence', 1. if row.get('source') == 'name' else row.get('art_score')) for row in hand]
        lowest = min((s for s in scores if s is not None), default=None)
        info['hand'] = (round(lowest, 3) if lowest is not None else None, '；'.join(notes) or None)
    votes = raw.get('multiplier_votes')
    if votes and votes[0] != votes[1]:
        kept = fields['multiplier_pct'] is not None
        info['multiplier_pct'] = info['multiplier_permil'] = (.7 if kept else None, f'倍率读数冲突 {votes}，' + ('沿用同属性读数' if kept else '保留未知'))
    if score := raw.get('my_score_read'):
        info['score'] = (score.get('confidence'), score.get('note'))
    if raw.get('stance'):
        info['stance'] = (raw['stance'].get('score'), None)
    effects = raw.get('statuses') or []
    for key, name in _STATUS.items():
        hit = next((row for row in effects if row.get('key') == key), None)
        if hit is not None:
            info[name] = (hit.get('score'), None)
        elif fields.get(name) == 0:
            info[name] = (None, '状态栏全部读到，未见该图标')
    if effects:
        info['buffs'] = (_minimum(row for row in effects if row.get('key') not in _STATUS), None)
    return info


def _quality(scene, raw, fields):
    if scene == 'HIF_EXAM':
        return _exam_quality(raw, fields)
    if scene == 'HIF_EXAM_RESULT':
        result = {}
        if raw.get('passed_derived'):
            result['passed'] = (None, '按玩家所在行和突破线位置推算')
        if votes := raw.get('my_score_votes'):
            agree = sum(v == str(fields['score']) for v in votes if v is not None)
            result['score'] = (round(agree / 3, 2), None if agree == 3 else f'三次读数 {votes}，采用多数')
        return result
    if scene == 'SELECT_DRINK':
        held = raw.get('held') or []
        missing = [d['index'] for d in held if d.get('drink_id') is None]
        return dict(candidates=(_minimum(raw.get('options') or ()), None),
                    held=(_minimum(held, 'confidence'), f'底栏未读到图标 {missing}' if missing else None))
    if scene == 'DECK_LIST':
        note = '列表中强化标记只区分 0 / 1'
        return dict(complete=(None, '；'.join(raw.get('problems') or ()) or None), cards=(None, note), deck=(1., note))
    if scene == 'CONSULT' and raw.get('complete') is False:
        return {'complete': (None, '货架仍被遮挡或未完全显示')}
    return {}


def field_meta(scene, raw, fields):
    methods = {key: source for source, names in _METHODS.get(scene, {}).items() for key in names.split()}
    if scene == 'HIF_EXAM_RESULT' and raw.get('passed_derived'):
        methods['passed'] = 'derived'
    evidence = _quality(scene, raw, fields)
    result = {}
    for key, value in fields.items():
        confidence, note = evidence.get(key, (None, None))
        if value is not None or note is not None:
            result[key] = FieldMeta(method=methods.get(key, 'ocr'), confidence=confidence, note=note)
    return result


def observation(seq: int, t: float, scene: str, raw: dict | None, *, area='unknown', screenshot=None,
                source='screen', stable_frames=1, timings_ms=None, ready=False, page_source=None) -> Observation:
    """已投影的记录直接交还。其余仅对已登记的场景投影，保留失败来源。"""
    page = PageObs(name=scene, area=area, stable_frames=stable_frames, source=page_source)
    obs = Observation(seq=seq, t=t, page=page, source=source, screenshot=screenshot, timings_ms=dict(timings_ms or {}))
    if not raw:
        return obs
    if ready:
        obs.fields = dict(raw)
        obs.field_meta = {key: FieldMeta(method=source) for key in obs.known()}
    elif 'error' in raw:
        obs.field_meta['_error'] = FieldMeta(method='vision', note=str(raw['error']))
    elif scene in FIELD_CATALOG:
        try:
            values = _fields(scene, raw)
            obs.field_meta = field_meta(scene, raw, values)
            obs.fields = dict.fromkeys(FIELD_CATALOG[scene]) | values
        except Exception as error:
            obs.fields = dict.fromkeys(FIELD_CATALOG[scene])
            obs.field_meta = {'_error': FieldMeta(method='vision', note=f'adapter: {error!r}')}
    return obs
