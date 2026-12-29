"""把一帧观测归入培育、单场考试或当前页面。

页面与字段契约参照 matto49/hiro-gakumas-hero df0d2ae9 loop/reduce.py (AGPL-3.0-or-later)。
"""
from __future__ import annotations

from copy import deepcopy

from agent.production.contracts import Source, GameState, PageState, Observation
from agent.production.state.produce import ATTRS, reviewed_deck
from agent.production.contracts.game_state import PRIORITY

from . import transitions

DEBOUNCE, STABLE = 3, 2
MAX_CONFLICTS = 20
SECTION = {'ACTION_SELECT': 'produce', 'DECK_LIST': 'produce', 'HIF_EXAM': 'exam'}
PAGE_LOCAL = {'options', 'complete', 'advice', 'candidates', 'recommended', 'cards', 'problems',
              'exam_next', 'weeks_left', 'schedule'}
ANY_PAGE_PRODUCE = {'drinks', 'drink_capacity', 'stamina', 'max_stamina', 'produce_point'}
LEFT_EXAM_PAGES = frozenset({'HIF_EXAM_RESULT', 'HIF_FINALS_RANKING', 'EXAM_RETRY', 'LOADING', 'TRANSITION',
                             'TOWER_EXAM_RESULT', 'TOWER_RESULT', 'TOWER_RANKING', 'TOWER_RETRY_CONFIRM'})


def _note(state, message):
    state.conflicts.append(f'seq {state.seq}: {message}')
    del state.conflicts[:-MAX_CONFLICTS]


def _write(state, section, key, value, source):
    path = f'{section}.{key}'
    old = state.sources.get(path)
    if old and old.seq >= source.seq and PRIORITY[old.origin] > PRIORITY[source.origin]:
        return False
    target = getattr(state, section)
    if target is None:
        target = {}
        setattr(state, section, target)
    if old and old.origin != source.origin and target.get(key) is not None and target[key] != value:
        _note(state, f'{path} {old.origin}={target[key]!r} vs {source.origin}={value!r}，采用 {source.origin}')
    target[key] = deepcopy(value)
    state.sources[path] = source
    return True


def _finish_exam(state, seq):
    slots = (state.exam or {}).get('drinks')
    if not isinstance(slots, list) or state.produce is None:
        return
    ids = [slot.get('drink_id') if isinstance(slot, dict) else slot for slot in slots]
    if not all(isinstance(item, str) and item for item in ids):
        _note(state, '离开考试时饮料栏有认不出的饮料，produce.drinks 保持原值')
        return
    prior = state.produce.get('drinks')
    last = state.sources.get('exam.drinks')
    if _write(state, 'produce', 'drinks', sorted(ids), Source(last.origin if last else 'screen', seq)):
        state.field_status['produce.drinks'] = 'observed'
        if prior is not None and sorted(ids) != sorted(prior):
            _note(state, f'离开考试，produce.drinks 按考试饮料栏更新 {prior} → {sorted(ids)}')


def _change_page(state, page):
    previous = state.page.name
    name = page.name
    state.page, state.pending_page = page, None
    state.page_fields.clear()
    state.hidden.clear()
    state.mode = transitions.mode_of(name, state.mode)
    session = state.exam_session
    if previous in transitions.EXAM_PAGES:
        if name not in transitions.EXAM_PAGES:
            _finish_exam(state, page.since_seq)
    elif name == 'HIF_EXAM':
        # 审查日程可能在开考前已取得。盖在手牌上的选牌页仍属于同一场。
        state.exam = deepcopy(session.panel or {})
        session.turn = session.unread_remaining = 0
        session.last_remaining = session.pending_remaining = None
        session.left_exam = False
        state.sources = {key: src for key, src in state.sources.items()
                         if not key.startswith('exam.') or key[5:] in state.exam}
    if name in {'TOWER_EXAM_RESULT', 'HIF_EXAM_RESULT'}:
        session.brief_permil = None
    if state.mode == 'produce' and state.produce is None:
        state.produce = {}


def _observe_page(state, obs):
    name = obs.page.name
    if name == state.page.name:
        state.page.frames += 1
        state.page.stable = state.page.frames >= STABLE
        state.pending_page = None
        return
    old = state.page.name
    legal = transitions.allowed(old, name)
    need_repeat = not legal or (name in transitions.WEAK and old != 'unknown')
    page = state.pending_page
    if page is None or page.name != name:
        page = PageState(name, obs.page.area, obs.seq, False, 1)
    else:
        page.frames += 1
    if need_repeat and page.frames < DEBOUNCE:
        state.pending_page = page
        return
    if not legal:
        _note(state, f'{old} → {name} 不在转移图里，连续 {page.frames} 帧后接受')
    page.stable = page.frames >= STABLE
    _change_page(state, page)


def _easy_key(state, fields, source):
    from agent.production.state.modes import NIA_EASY_KEY

    ids = [fields.get('pitem_id'), *(fields.get('pitem_ids') or ())]
    ids.extend(item.get('pitem_id') for key in ('options', 'pitems') for item in fields.get(key) or () if isinstance(item, dict))
    if NIA_EASY_KEY in ids and not (state.produce or {}).get('nia_easy_key'):
        _write(state, 'produce', 'nia_easy_key', True, source)
        _note(state, '看到 N.I.Aキー（黄緑），记录本局简单模式')


def _action_day(state, fields, source):
    from agent.production.state.modes import step_from_header

    prod = state.produce or {}
    if fields.get('exam_next') and fields.get('weeks_left') is not None:
        try:
            step = step_from_header(prod.get('mode'), fields['exam_next'], fields['weeks_left'])
        except (KeyError, TypeError, ValueError, RuntimeError, OSError):
            step = None
        if step is not None:
            _write(state, 'produce', 'step', step, source)
    if prod.get('schedule'):
        state.page_fields['schedule'] = deepcopy(prod['schedule'])
    declined = prod.get('declined_options') or {}
    if declined.get('step') is not None and prod.get('step') is not None and declined['step'] != prod['step']:
        prod.pop('declined_options', None)
        state.page_fields.pop('declined_options', None)
    elif declined:
        state.page_fields['declined_options'] = list(declined.get('options') or ())


def _turn(state, obs, source):
    from agent.production.brain.state import REMAINING_MAX, plausible_remaining

    session = state.exam_session
    current = obs.fields.get('remaining_turns')
    accepted, session.pending_remaining, why = plausible_remaining(
        session.last_remaining, current, session.pending_remaining, unread=session.unread_remaining,
        left_exam=session.left_exam, resync=PRIORITY[source.origin] > PRIORITY['screen'])
    if why:
        _note(state, why)
    if accepted is None:
        if obs.source != 'plugin' and (current is None or current > REMAINING_MAX):
            session.unread_remaining += 1
        return
    if _write(state, 'exam', 'remaining_turns', accepted, source):
        if session.last_remaining is None or accepted < session.last_remaining:
            session.turn += 1
        session.last_remaining = accepted
        session.left_exam = False
        session.unread_remaining = 0


def _fields(state, obs, source):
    name, fields = obs.page.name, obs.fields or {}
    section = SECTION.get(name)
    if obs.hidden:
        state.hidden.update(deepcopy(obs.hidden))
    updated = set()
    for key, value in fields.items():
        if value is None:
            continue
        if key == 'exam_label':
            state.exam_session.label = str(value)
        elif section == 'exam' and key == 'remaining_turns':
            continue
        elif section is None or key in PAGE_LOCAL:
            if section is None and key in ANY_PAGE_PRODUCE and state.produce is not None:
                if not _write(state, 'produce', key, value, source):
                    continue
            state.page_fields[key] = deepcopy(value)
        else:
            if name == 'DECK_LIST' and key == 'deck' and (state.produce or {}).get('deck'):
                # 同次复核可能先交事件再交观察。列表只告诉我们有没有定制。
                if any(row.get('customize') for row in state.produce['deck']):
                    value = reviewed_deck(state.produce['deck'], value)
            if _write(state, section, key, value, source):
                updated.add(key)

    if section == 'exam':
        _turn(state, obs, source)
        if state.exam is None:
            state.exam = {}
        table = state.exam.setdefault('attr_permil', dict(state.exam_session.brief_permil or {}))
        if {'attr', 'multiplier_permil'} <= updated and fields['attr']:
            table[fields['attr']] = fields['multiplier_permil']
        state.exam['multiplier_permil'] = table.get(state.exam.get('attr'))
    elif name == 'ACTION_SELECT':
        _action_day(state, fields, source)
    elif name == 'CONSULT' and state.produce is not None:
        price = ((fields.get('services') or {}).get('delete') or {}).get('price')
        if type(price) is int and price > 0:
            _write(state, 'produce', 'consult_delete_price', price, source)
    elif name == 'HIF_EXAM_BRIEFING':
        pct = fields.get('multiplier_pct')
        if isinstance(pct, dict) and (rates := {k: int(pct[k]) * 10 for k in ATTRS if pct.get(k)}):
            state.exam_session.brief_permil = rates
        number = fields.get('exam_no')
        if type(number) is int and number in (1, 2, 3):
            state.exam_session.brief_exam_no = number


def reduce(state: GameState, obs: Observation) -> GameState:
    """同帧补读可以补字段，不推进场景稳定帧或遗失回合计数。"""
    result = deepcopy(state)
    result.seq = obs.seq
    name = obs.page.name
    if obs.source != 'plugin' and name in LEFT_EXAM_PAGES and result.exam_session.last_remaining is not None:
        result.exam_session.left_exam = True
    if transitions.is_transient(name):
        return result
    if obs.source == 'plugin':
        src = Source(obs.trust if obs.trust in PRIORITY else 'screen', obs.seq, obs.by)
    else:
        src = Source('save' if obs.source == 'save' else 'screen', obs.seq)
        _observe_page(result, obs)
        _easy_key(result, obs.fields or {}, src)
    if result.page.name == name:
        _fields(result, obs, src)
    return result


def reduce_all(obs_seq, state=None):
    state = state or GameState()
    for obs in obs_seq:
        state = reduce(state, obs)
        yield obs, state
