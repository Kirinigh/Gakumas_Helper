"""Exercise the strict ChinAI menu bridge without sending any real input."""

from types import SimpleNamespace as NS
from dataclasses import replace

import numpy as np
import pytest

from agent.route.chinai77_strict import ChinaiAcceptanceError
from agent.route.chinai77_menu_review import review_menu


@pytest.fixture
def menu(tmp_path, monkeypatch):
    from agent.production import contracts as ctl
    from agent.production.loop import session as service_loop_session
    from agent.production.vision import deck as service_vision_deck
    from agent.production.vision import items, pages
    from agent.production.produce import deck_review

    session = service_loop_session.Session(NS(dir=tmp_path), shoot=pytest.fail)
    state = session.state
    state.seq = 210
    state.page.name = 'SELECT_CARD'
    state.page_fields = dict(rerolls_left=1, candidates=[dict(card_id='new')])
    state.produce = dict(mode='produce-007', deck=[dict(card_id='old', upgrade=1)], deck_size=1,
                         stamina=20, max_stamina=37, produce_point=230, drinks=['old'], drink_capacity=4)
    state.field_status.update({'produce.drinks': 'predicted', 'produce.deck': 'pending'})
    state.pending_review = ['produce.drinks', 'produce.deck', 'produce.deck_size', 'produce.star']
    state.sources['produce.drinks'] = ctl.Source('screen', 200)
    session.img = object()
    session.last = NS(page=state.page, seq=state.seq)
    tracker = NS(idol=dict(planType='ProducePlanType_Plan1'), _run={'deck_known': False})
    called = []
    result = dict(opened=True, closed=True, deck=[dict(card_id='old', upgrade=1, customized=False),
                                                 dict(card_id='acquired', upgrade=0, customized=False)])

    def panel(**kw):
        called.append(kw)
        return result

    monkeypatch.setattr(service_vision_deck, 'find_deck_button', lambda image: (654, 1200))
    monkeypatch.setattr(deck_review, 'review_deck', panel)
    monkeypatch.setattr(items, 'read_bar_drinks',
                        lambda image: dict(drinks=['old', 'new'], drink_capacity=4))
    monkeypatch.setattr(pages, 'read_hud_resources',
                        lambda image: dict(stamina=37, max_stamina=None, produce_point=310))
    core, advisor = NS(s=session), NS(tracker=tracker)

    def read(state=None):
        return review_menu(core, advisor, session.state.page.name, state or session.state)

    return NS(s=session, read=read, called=called, result=result, event=ctl.Event, tracker=tracker)


def test_hif_open_lesson_pills_are_bound_to_current_buttons_without_changing_hiro_state(menu):
    state = menu.s.state
    state.page.name = 'ACTION_SELECT'
    state.field_status['produce.deck'] = 'observed'
    menu.s.img = image = np.full((1280, 720, 3), 255, np.uint8)
    state.page_fields = dict(options=[dict(option='rest', center=[645, 863])])
    pink, blue, orange = (80, 0, 255), (255, 128, 0), (0, 180, 255)
    for x, main, primary, secondary in [(174, 'Vo', pink, blue), (357, 'Da', blue, pink), (545, 'Vi', orange, blue)]:
        state.page_fields['options'].append(dict(option='training', attr=main, center=[x, 1023]))
        image[1075:1107, x - 78:x + 78] = primary
        image[1053:1066, x - 55:x - 43] = secondary
    assert [row.get('sub') for row in menu.read().page_fields['options']] == [None, 'Da', 'Vo', 'Da']
    assert not menu.called and all('sub' not in row for row in state.page_fields['options'])
    image[1053:1066, 282:335] = blue
    assert 'sub' not in menu.read().page_fields['options'][2]
    image[:] = 255
    assert menu.read().page_fields == state.page_fields


@pytest.mark.parametrize('screens, complete, sync', [(1, True, False), (4, False, False), (4, True, True)])
def test_change_full_grid_syncs_the_same_hiro_deck_without_reopening(menu, screens, complete, sync):
    state = menu.s.state
    state.page.name = 'SKILL_CARD_CHANGE_2'
    state.page_fields = dict(deck_complete=complete, deck_screens=screens, cards=[
        dict(index=i, card_id=key, upgrade=int(i == 0), customized=False)
        for i, key in enumerate(('old', 'trouble', 'trouble'))])
    result = menu.read()
    assert not menu.called
    assert result is menu.s.state
    assert [c['card_id'] for c in result.produce['deck']] == (['old', 'trouble', 'trouble'] if sync else ['old'])
    if sync:
        assert result.produce['deck_size'] == 3 and result.page_fields['cards'][2]['index'] == 2
        assert result.ledger[-1].args['source'] == 'dialog_grid'
        menu.read()
        assert len(result.ledger) == 1


@pytest.mark.parametrize('origin, status, conflict', [
    ('infer', None, True), ('screen', 'predicted', True), ('screen', 'predicted', False),
])
def test_reread_only_when_inferred_deck_differs_from_the_known_receipts(menu, origin, status, conflict):
    from agent.production import contracts

    state = menu.s.state
    state.pending_review = []
    state.field_status['produce.deck'] = status
    state.sources['produce.deck'] = contracts.Source(origin, 199)
    menu.tracker._run.update(deck_known=True, deck=[dict(id='old', up=1)])
    if conflict:
        state.produce['deck'].append(dict(card_id='acquired', upgrade=0))
    current = menu.read()
    assert len(menu.called) == int(conflict)
    if conflict:
        assert current.produce['deck_size'] == 2
        assert current.field_status['produce.deck'] == 'verified'


def test_nested_menu_keeps_candidate_slots_receipt_sequence_and_current_bar(menu):
    st = menu.read()
    assert st.page.name == 'SELECT_CARD' and st.page_fields['candidates'] == [dict(card_id='new')]
    assert st.produce['deck_size'] == 2 and st.produce['deck'] == menu.result['deck']
    assert st.produce['drinks'] == ['old', 'new'] and st.produce['stamina'] == 37
    assert st.produce['produce_point'] == 310 and st.produce['max_stamina'] == 37
    assert st.pending_review == ['produce.star']
    assert st.sources['produce.drinks'].origin == 'screen'
    assert st.field_status['produce.drinks'] == 'observed'
    assert [(e.seq, e.kind) for e in st.ledger] == [(210, 'DECK_REVIEW')]
    assert menu.read(replace(st, page_fields={**st.page_fields, 'rerolls_left': 0})).page_fields['rerolls_left'] == 0
    assert menu.s.state.page_fields['rerolls_left'] == 1
    assert len(menu.called) == 1


@pytest.mark.parametrize('case', ('no-button', 'partial', 'changed', 'old-frame', 'through-grid', 'cue-only'))
def test_unobserved_fields_stay_unknown(menu, monkeypatch, case):
    from agent.production.vision import deck as service_vision_deck
    from agent.production.vision import items

    state = menu.s.state
    if case == 'no-button':
        monkeypatch.setattr(service_vision_deck, 'find_deck_button', lambda image: None)
    if case == 'partial':
        menu.result['deck'] = None
    if case == 'changed':
        menu.s.last.page = NS(name='ACTION_SELECT')
    if case == 'old-frame':
        menu.s.last.seq -= 1
    if case == 'through-grid':
        state.page.name = 'SKILL_CARD_CHANGE_2'
    if case == 'cue-only':
        menu.result.update(deck=None, opened=False, closed=False)
    monkeypatch.setattr(items, 'read_bar_drinks', lambda image: dict(drinks=[], drink_capacity=None))
    after = menu.read()
    assert len(menu.called) == int(case in ('partial', 'cue-only'))
    assert after.produce['drinks'] == ['old'] and 'produce.drinks' in after.pending_review
    assert after.produce['deck_size'] == 1 and 'produce.deck' in after.pending_review
    assert not after.ledger


def test_unclosed_panel_does_not_dispatch_on_grid(menu):
    menu.result['closed'] = False
    with pytest.raises(ChinaiAcceptanceError, match='关闭'):
        menu.read()
    assert len(menu.called) == 1 and not menu.s.state.ledger


@pytest.mark.parametrize('case', ('acquired', 'unknown', 'duplicate', 'changed', 'failed', 'stale-guess', 'conflict'))
def test_vague_unread_mark_only_resolved_by_unique_current_receipt(menu, case):
    state = menu.s.state
    rows = menu.result['deck']
    if case == 'duplicate':
        rows += [dict(rows[0])]
    state.produce['deck'] = rows
    state.page.name = 'ACTION_SELECT'
    if case != 'unknown':
        state.ledger.append(menu.event(seq=205, kind='CARD_ACQUIRE', origin='action',
                                       confirmed=False if case == 'failed' else None,
                                       args=dict(card_id='old', upgrade=int(case != 'stale-guess'))))
    if case in ('stale-guess', 'conflict'):
        menu.s._events.append(menu.event(seq=206, kind='CARD_ACQUIRE', origin='observed', confirmed=True,
                                         ref={'paired': 205}, args=dict(card_id='old', upgrade=0)))
    if case == 'changed':
        state.ledger.append(menu.event(seq=206, kind='CARD_UPGRADE', origin='action', args=dict(card_id='old')))
    state.ledger.append(menu.event(seq=207, kind='DECK_REVIEW', origin='review', confirmed=True,
                                   args=dict(deck=rows, guessed=[0], deck_size=len(rows))))
    after = menu.read()
    assert not menu.called
    if case in ('acquired', 'stale-guess'):
        assert after.ledger[-1].args['upgrade_receipts'] == {0: 205}
        assert after.field_status['produce.deck'] == 'verified'
        assert after.produce['deck'][0]['upgrade'] == int(case == 'acquired')
        assert after.ledger[-2].args['deck'][0]['upgrade'] == 1
    else:
        assert after.field_status['produce.deck'] == 'pending'
        assert after.ledger[-1].args['guessed'] == [0]


@pytest.fixture
def pick(menu, monkeypatch):
    import numpy as np

    from agent.route import chinai77_menu_review as bridge
    from agent.production.vision import digits

    st = menu.s.state
    st.page.name = 'SELECT_PITEM'
    st.page_fields = dict(pitems=[{'slot': n} for n in range(3)])
    st.produce.update(params={'Vo': 411, 'Da': 796, 'Vi': 496}, star=150, step=6)
    st.field_status.update({'produce.star': 'predicted', 'produce.deck': 'verified',
                            **{f'produce.params.{attr}': 'predicted' for attr in st.produce['params']}})
    st.ledger.append(menu.event(seq=190, kind='EXAM_RESULT', origin='observed',
                                confirmed=True, args=dict(passed=True, exam=1)))

    def observe(seq, page, **fields):
        menu.s._buffer.append(NS(seq=seq, page=NS(name=page), fields=fields, source='screen'))

    observe(191, 'TRANSITION', kind='select_bonus')
    observe(192, 'STAR_GAIN', star=None, star_shown=225)
    menu.observe = observe
    monkeypatch.setattr(bridge, '_frame', lambda item: np.full((1280, 720, 3), item.seq, dtype=np.uint8))

    def glyphs(image, box):
        if image[0, 0, 0] == 191 and box[1] == 624:
            return str({91: 564, 315: 980, 539: 531}[box[0]]), False
        if image[0, 0, 0] == 196 and box[1] == 311:
            return str({164: 564, 324: 992, 484: 531}[box[0]]), False
        return '', False

    monkeypatch.setattr(digits, 'read_text', glyphs)
    monkeypatch.setattr(digits, 'read_number',
                        lambda image, box: {192: 225, 195: 255}[image[0, 0, 0]])
    return menu


@pytest.mark.parametrize('tight,ocr,valid', [('941', '941', True), ('941', '9941', False), ('941', '947', False),
                                           ('947', '941', False)])
def test_three_digit_bonus_excludes_the_attribute_icon_and_requires_agreement(pick, monkeypatch, tight, ocr, valid):
    from agent.production.vision import ocr as service_vision_ocr
    from agent.production.vision import digits

    def glyphs(image, box):
        return {91: ('941', True), 109: (tight, False), 315: ('1905', False), 539: ('658', False)}[box[0]]

    def line(crop, **kwargs):
        assert crop.shape == (44, 100, 3)
        return ocr

    monkeypatch.setattr(digits, 'read_text', glyphs)
    monkeypatch.setattr(service_vision_ocr, 'ocr_line', line)
    st = pick.read()
    if valid:
        assert st.produce['params'] == {'Vo': 941, 'Da': 1905, 'Vi': 658}
        assert st.sources['produce.params'].seq == 191
    else:
        assert st.field_status['produce.params.Vo'] == 'predicted'


def test_selection_reward_reads_the_last_real_frame_without_changing_the_next_day(pick):
    first = pick.read()
    assert first.produce['params'] == {'Vo': 564, 'Da': 980, 'Vi': 531}
    assert first.produce['star'] == 225 and first.sources['produce.star'].seq == 192
    assert first.produce['step'] == 7 and first.sources['produce.step'].seq == 190
    pick.observe(193, 'ACQUIRE', kind='card')
    pick.observe(195, 'STAR_GAIN', star=None, star_shown=255)
    pick.observe(196, 'commu')
    pick.observe(197, 'commu')  # Ordinary dialogue has no gauges.
    st = pick.read()
    assert st.produce['params'] == {'Vo': 564, 'Da': 992, 'Vi': 531}
    assert st.produce['star'] == 255 and st.sources['produce.star'].seq == 195
    assert st.sources['produce.params'].seq == 196 and st.field_status['produce.params.Da'] == 'observed'
    assert 'produce.star' not in st.pending_review
    assert pick.s.state.produce['star'] == 150 and pick.s.state.produce['params']['Da'] == 796
    assert pick.s.state.produce['step'] == 6
    assert not pick.called


@pytest.mark.parametrize('exam,day,expected', [(2, 12, 13), (2, 13, 13), (2, 14, 14), (1, 12, 12)])
def test_exam_reward_uses_hiro_schedule_only_for_the_preceding_selection_day(pick, exam, day, expected):
    pick.s.state.ledger[-1].args['exam'] = exam
    pick.s.state.produce['step'] = day
    assert pick.read().produce['step'] == expected
    assert pick.s.state.produce['step'] == day


@pytest.mark.parametrize('case', ('full-list', 'missing-button', 'partial-list', 'all-received', 'second-exam'))
def test_known_opening_deck_cannot_hide_missing_midterm_grants(pick, monkeypatch, case):
    from agent.production.vision import deck as service_vision_deck

    st = pick.s.state
    # An opening-zone reconciliation already cleared the earlier story gap.
    st.pending_review.clear()
    st.field_status['produce.deck'] = 'predicted'
    pick.tracker._run.update(deck_known=True, facts={'memory_cards': {'2': [
        {'id': 'first', 'up': 1}, {'id': 'other', 'up': 0}, {'id': 'other', 'up': 0}]}})
    st.ledger.append(pick.event(seq=193, kind='CARD_ACQUIRE', origin='observed', confirmed=True,
                                args=dict(card_id='first', upgrade=1, memory_effect=True)))
    if case == 'second-exam':
        st.ledger[0].args['exam'] = 2
        st.produce['step'] = 12
    for seq in range(194, 196 if case == 'all-received' else 195):
        st.ledger.append(pick.event(seq=seq, kind='CARD_ACQUIRE', origin='observed', confirmed=True,
                                    args=dict(card_id='other', upgrade=0, memory_effect=True)))
    if case == 'missing-button':
        monkeypatch.setattr(service_vision_deck, 'find_deck_button', lambda image: None)
    if case == 'partial-list':
        pick.result['deck'] = None
    state = pick.read()
    if case == 'full-list':
        assert state.field_status['produce.deck'] == 'verified'
        assert state.produce['deck'] == pick.result['deck']
        assert state.ledger[-1].kind == 'DECK_REVIEW' and state.produce['step'] == 7
        assert pick.read().produce['deck'] == pick.result['deck'] and len(pick.called) == 1
    elif case in ('missing-button', 'partial-list'):
        assert state.field_status['produce.deck'] == 'pending'
        assert state.produce['deck'] == [dict(card_id='old', upgrade=1)]
        assert not any(e.kind == 'DECK_REVIEW' for e in state.ledger)
    else:
        assert not pick.called and state.field_status['produce.deck'] == 'predicted'


@pytest.mark.parametrize('case', ('no-bonus', 'not-passed', 'not-confirmed'))
def test_no_selection_result_chain_cannot_advance_a_day(pick, case):
    if case == 'no-bonus':
        pick.s._buffer.clear()
    elif case == 'not-passed':
        pick.s.state.ledger[-1].args['passed'] = False
    else:
        pick.s.state.ledger[-1].confirmed = False
    view = pick.read()
    assert view.produce['step'] == 6 and view.produce['star'] == 150
    assert view.field_status['produce.params.Da'] == 'predicted'


@pytest.mark.parametrize('case', ('old', 'later-grant', 'spent', 'refreshed', 'no-frame'))
def test_without_a_current_reward_observation_the_view_stays_pending(pick, monkeypatch, case):
    from agent.production import contracts

    st = pick.s.state
    if case == 'old':
        st.ledger[-1].seq = 193
    elif case == 'later-grant':
        pick.observe(193, 'ACQUIRE', kind='card')
    elif case == 'spent':
        st.ledger.append(pick.event(seq=193, kind='SHOP_BUY', origin='action', args={}))
    elif case == 'refreshed':
        for key in ('produce.star', 'produce.params'):
            st.sources[key] = contracts.Source('screen', 193)
    else:
        monkeypatch.setattr('agent.route.chinai77_menu_review._frame', lambda item: None)
    view = pick.read()
    assert view.produce['star'] == 150 and view.produce['params']['Da'] == 796
    assert view.field_status['produce.params.Da'] == 'predicted' and 'produce.star' in view.pending_review
