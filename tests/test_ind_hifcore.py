"""以同一条会话读回培育状态，费用与视觉反馈均为离线样例。"""

import json
from types import SimpleNamespace as Obj
from unittest.mock import Mock

import numpy as np
import pytest

from agent.production import formation_env
from agent.production.state import modes, finals_context
from agent.production.vision import hif as exam
from agent.production.vision import ocr, scene, action_buttons
from agent.production.produce import hif, action_select, special_guidance
from agent.production.contracts import Action, Source, Decision, Candidate, GameState, ActionKind, ExecutionResult
from agent.production.loop.errors import DriveTimeoutError
from agent.production.devices.base import DeviceError
from agent.production.loop.session import Session
from agent.production.runtime.loop import STAY


def _start(directory, *, scenario='qualify', session=None, idol=''):
    class Trial(hif.HifCore):
        def _make_deciders(self, profile, **kwargs):
            return Obj(picked_musts=set(), decide=Mock(), options=kwargs)

    session = session or Session(Obj(dir=directory, r1_recorded=False))
    return Trial(scenario=scenario, idol=idol, session=session, recorder=Obj(log=Mock()))


def test_recreate_core_keeps_the_same_session_without_crossing_into_a_new_one(tmp_path):
    class Host(hif.HifCore):
        def _make_deciders(self, profile, **kwargs):
            return Obj(picked_musts=set())

    def host(session):
        return Host(scenario='qualify', idol='', session=session, recorder=Obj(log=Mock()))

    first = Session(Obj(dir=tmp_path / 'a'))
    active = host(first)
    active.exam_count, active.lesson_count = 2, 3
    active._retry_pending = ('qualify-2', 'free', 'free')
    active._retry_used('qualify-2')
    active.op_failed.setdefault('enhance', set()).add('unavailable')
    active.last_dialog_pick = ('enhance', 'unavailable')
    active.exclude_failures = 2
    other = host(Session(Obj(dir=tmp_path / 'b')))
    same = host(first)
    assert same.exam_count == 2 and same.lesson_count == 3
    assert same.retries_used == {'free': 1} and same.op_failed == {'enhance': {'unavailable'}}
    assert other.exam_count == other.lesson_count == other.exclude_failures == 0
    assert not other.op_failed and not other.retries_used and other.last_dialog_pick is None
    assert active.last_dialog_pick == ('enhance', 'unavailable') and active.exclude_failures == 2
    assert other.rec is not same.rec and other.s is not same.s


def _save(directory, *records):
    directory.mkdir(exist_ok=True)
    with (directory / 'steps.jsonl').open('w', encoding='utf8') as stream:
        for row in records:
            print(json.dumps(row, ensure_ascii=False), file=stream)
        print('{"unfinished"', file=stream)


def _offer(name, seq):
    return dict(seq=seq, state=dict(page_fields=dict(candidates=[dict(card_id=name)])),
                observation=dict(page=dict(name='SELECT_CARD')),
                decision=dict(action=dict(kind='ActivateEffect', args=dict(pick_indexes=[0]))), execution=dict(ok=True))


@pytest.fixture
def host(tmp_path, monkeypatch):
    core = _start(tmp_path)
    core.s.observe = Mock(return_value=Obj(fields={}))
    core.s.record = Mock()
    core.s.verify = Mock(side_effect=lambda action, **kw: ExecutionResult(action, True, page_before=kw['page_before']))
    core._maybe_review_deck = Mock()
    core.s.observe_complete = Mock(return_value=Obj(fields={}))
    state = Obj(t=0., frame=[], taps=[])

    def sleep(dt):
        state.t += dt

    monkeypatch.setattr(hif, 'time', Obj(monotonic=lambda: state.t))
    monkeypatch.setattr(hif, 'active_clock', lambda: state.t)
    monkeypatch.setattr(hif, 'sleep', sleep)
    monkeypatch.setattr(hif, 'device', Obj(screenshot=lambda: state.frame, click=lambda *point: state.taps.append(point)))
    monkeypatch.setattr(hif, 'screen_texts', lambda image: image)
    monkeypatch.setenv('GKH_RETRY_MAX', '3')
    return core, state


def _label(text, x=100, y=1080):
    return ocr.Text(text, ocr.Box(x - 10, y - 10, x + 10, y + 10))


_RETRY = _label('再挑戦')
_CONFIRM = _label('決定', 522)
_CANCEL = _label('キャンセル', 212)


def test_prior_step_is_checked_only_after_two_distinct_low_observations(tmp_path, monkeypatch):
    monkeypatch.setattr(formation_env, 'MEMORY_CARDS', ('carried',))
    monkeypatch.setattr(finals_context, 'CONTEXT', {})
    monkeypatch.setattr(modes, 'master', lambda: Obj(one=lambda *_: dict(beforeProduceItemId='innate')))
    monkeypatch.setattr('agent.production.brain.state.profile_for', lambda _: Obj(idol_id='test'))
    prior, current = tmp_path / 'run', tmp_path / 'run-r1'
    _save(prior, _offer('old', 1), dict(
        seq=20, state=dict(exam_session=dict(label='qualify-2')),
        state_after=dict(mode='produce', produce=dict(mode='HIF', step=15, items=['unrelated'], produce_point=203)),
        observation=dict(page=dict(name='HIF_EXAM_RESULT'))))
    (prior / 'finals_context.json').write_text('{"max_hp": 36}', encoding='utf8')
    _save(current, _offer('new', 1))
    session = Session(Obj(dir=current))
    session.state.produce = {'mode': 'NIA', 'stamina': 10}
    session.state.sources['produce.stamina'] = Source('screen', 0)
    host = _start(current, session=session)
    assert host.deciders.picked_musts == {'carried', 'old', 'new'}
    assert host.deciders.farm_picked == {'old': 1, 'new': 1}
    assert host.exam_count == 2 and finals_context.CONTEXT['max_hp'] == 36
    assert session.state.produce['mode'] == 'NIA'
    assert session.state.sources['produce.produce_point'] == Source('infer', -1)
    old = host
    host = type(old)(scenario='qualify', idol='', session=session, recorder=old.rec)
    assert session.listeners == [host._resume_watch]
    for source in [Source('infer', -1), Source('screen', 21), Source('screen', 21)]:
        session.state.produce['step'] = 4
        session.state.sources['produce.step'] = source
        host._resume_watch(session.state)
        assert not session.resume_broken
    session.state.sources['produce.step'] = Source('screen', 22)
    host._resume_watch(session.state)
    assert session.resume_broken and not session.listeners and not finals_context.CONTEXT
    assert host.exam_count == host.s.exam_count == 0
    assert session.state.produce == dict(mode='NIA', step=4, stamina=10, items=['innate'])
    assert host.deciders.picked_musts == {'carried', 'new'} and host.deciders.farm_picked == {'new': 1}
    assert host._prior_trace_dirs() == [current]
    _start(current, session=session)
    assert 'produce_point' not in session.state.produce


@pytest.mark.parametrize('last,expected', [('HIF_EXAM_RESULT', 2), ('HIF_EXAM', 1)])
def test_resume_keeps_ongoing_qualifier_and_tolerates_one_week(tmp_path, last, expected):
    _save(tmp_path / 'run', dict(seq=7, observation=dict(page={'name': last}),
                                state=dict(produce=dict(step=10), exam_session=dict(label='qualify-2'))))
    _save(tmp_path / 'run2', dict(seq=88, state=dict(produce=dict(step=17), exam_session=dict(label='qualify-3'))))
    core = _start(tmp_path / 'run-r1')
    assert core.exam_count == expected
    core._resume_watch(GameState(produce=dict(step=9), sources={'produce.step': Source('screen', 1)}))
    assert not core.s.resume_broken and not core.s.listeners


def test_resume_drops_old_exam_count_but_not_new_attempts(tmp_path):
    _save(tmp_path / 'run', dict(state=dict(produce=dict(step=15), exam_session=dict(label='qualify-2'))))
    core = _start(tmp_path / 'run-r1')
    core.exam_count += 1
    for index in (1, 2):
        core._resume_watch(GameState(produce=dict(step=2), sources={'produce.step': Source('screen', index)}))
    assert core.exam_count == core.s.exam_count == 1


def test_budget_uses_only_the_same_segments_and_unsaved_notes(tmp_path):
    _save(tmp_path / 'run', dict(notes=['r1 使用再挑戦（free）']))
    _save(tmp_path / 'run-r1', dict(notes=['r2 使用再挑戦（ticket）']))
    _save(tmp_path / 'run-r1-other', dict(notes=['r1 使用再挑戦（free）']))
    core = _start(tmp_path / 'run-r2')
    core.s.note('r1 使用再挑戦（未确认重开）')
    assert core._retries_so_far('r1') == 2 and core._retries_so_far('r2') == 1


@pytest.mark.parametrize('before,after,expected', [(260, 259, 'ticket'), (1600, 1600, 'free'), (900, 898, None)])
def test_quote_uses_same_row_even_when_tokenized_out_of_order(before, after, expected):
    boxes = [_label(f'{after:,}', 400, 811), _label('999', 600, 835), _label('所持', 90, 800),
             _label(f'{before:,}', 230, 790)]
    assert hif.retry_tickets(boxes) == (before, after)
    assert hif.retry_cost(boxes) == expected


@pytest.mark.parametrize('color,grey', [(178, True), (240, False), (20, False)])
def test_grey_button_uses_scaled_pixels(color, grey):
    image = np.full((640, 360, 3), color, dtype=np.uint8)
    assert bool(hif.retry_button_greyed(image, _RETRY.rect)) is grey


@pytest.mark.parametrize('case,expected', [
    ('no_money', [100, 212]), ('payment_missing', [100, 212]), ('free_only', [100, 212]), ('network', [100]),
    ('ticket', [100, 522]), ('free', [100, 522]), ('free_word', [100, 522]), ('no_button', [100, 212]),
])
def test_confirm_requires_the_dialog_price_and_never_counts_unobserved_restarts(host, monkeypatch, case, expected):
    core, state = host
    labels = {'no_money': 'ジュエル', 'payment_missing': '再挑戦確認', 'free_only': 'チケット',
              'network': '通信エラー', 'ticket': '所持 93→92', 'free': '所持 93→93', 'free_word': '無料',
              'no_button': '所持 19→18'}
    prompt = [_label(labels[case], y=800), _CANCEL]
    if case != 'no_button':
        prompt.append(_CONFIRM)
    monkeypatch.setattr(hif.device, 'screenshot', lambda: prompt if len(state.taps) == 1 else [])
    kind = core._click_retry('r2', _RETRY, [_label('無料')], free_only=case == 'free_only', require_cost=True)
    assert [x for x, _ in state.taps] == expected
    assert kind == {'ticket': 'ticket', 'free': 'free', 'free_word': 'free'}.get(case)
    assert core._retry_comm_error is (case == 'network')
    assert not core.retries_used
    if kind:
        assert core._retry_took_effect('r2', wait=2.)
        assert core.retries_used == {kind: 1}
        core._retry_used('r2')
        assert core.retries_used == {kind: 1}


@pytest.mark.parametrize('left,cap,history,clicked', [(1, 1, 0, True), (2, 1, 1, False), (0, 3, 0, False),
                                                       (3, 0, 0, False), (4, 3, 3, False), (3, 3, 3, True)])
def test_retry_balances_day_and_local_budget(host, monkeypatch, left, cap, history, clicked):
    core, state = host
    monkeypatch.setenv('GKH_RETRY_MAX', str(cap))
    core.s.notes = ['r2 使用再挑戦'] * history
    state.frame = [_label('通信エラー')]
    assert core._click_retry('r2', _RETRY, [_label(f'あと {left} 回')]) is None
    assert bool(state.taps) is clicked


@pytest.mark.parametrize('caption', ['日付変更', 'データ更新', '日付が変わりました'])
def test_title_screen_interruption_preserves_budget(host, caption):
    core, state = host
    state.frame = [_label(caption), _label('タイトルヘ')]
    core._retry_pending = ('r1', 'ticket', 'description')
    assert not core._retry_took_effect('r1')
    assert core._retry_interrupted and core._retry_pending is None and not core.retries_used
    assert not core._retries_so_far('r1')


@pytest.mark.parametrize('reason,charged,interrupted', [('再挑戦確認', False, True), ('other', True, True), ('再挑戦', False, False)])
def test_masked_retry_does_not_advance_or_claim_restart(host, monkeypatch, reason, charged, interrupted):
    core, state = host
    state.frame = [_label(reason)]
    monkeypatch.setattr(hif, '_dialog_on', lambda _: True)
    core._retry_pending = ('r2', 'ticket', 'one')
    assert not core._retry_took_effect('r2', wait=2)
    assert bool(core._retries_so_far('r2')) == bool(core.retries_used) == charged
    assert core._retry_interrupted is interrupted and not core.exam_restarted


def test_retry_disappearance_must_be_consecutive(host, monkeypatch):
    core, state = host
    frames = iter([[], [_RETRY], [], []])
    monkeypatch.setattr(hif.device, 'screenshot', lambda: next(frames))
    core._retry_pending = ('r2', 'free', 'free')
    assert core._retry_took_effect('r2') and state.t == 4.
    assert core.retries_used == {'free': 1}


def test_qualifier_submits_only_one_confirmation_after_the_page_is_reserved(host):
    core, state = host
    core.RETRY_CONFIRM_TAPS = 1
    state.frame = [_label('所持 5→4', y=780), _CONFIRM]
    assert core._click_retry('qualify-1', _RETRY, []) == 'ticket'
    assert state.taps == [(100, 1080), (522, 1080)] and not core.retries_used


@pytest.mark.parametrize('passed,restarted', [(True, False), (None, False), (False, True)])
def test_qualifier_rereads_animated_result_and_preserves_actual_score(host, monkeypatch, passed, restarted):
    core, state = host
    state.frame = [_RETRY]
    core.exam_count = 2
    monkeypatch.setattr(exam, 'read_hif_result', lambda _: dict(score=999, rank=2, exam_no=2,
                                                               passed=passed if state.t >= 1 else None))
    def restart(label, button, texts):
        assert label == 'qualify-2' and button == _RETRY and texts == [_RETRY]
        state.frame = []
        return 'free'

    core._click_retry = Mock(side_effect=restart)
    core._on_exam_result = Mock()
    assert core._retry_if_failed('qualify-2', is_result=lambda _: True) is restarted
    assert core._click_retry.call_count == int(restarted)
    assert core._on_exam_result.call_args.args[1]['score'] == 999
    assert core.exam_count == 2 - int(restarted) and core.exam_restarted is restarted
    assert core._retries_so_far('qualify-2') == int(restarted)


def test_recheck_scene_then_schedule_can_correct_lesson_without_counting_twice(host, monkeypatch):
    core, state = host
    monkeypatch.setattr(scene, 'classify_current', lambda: Obj(scene='HIF_EXAM' if state.t >= 1 else 'other'))
    assert core._settle_exam_scene('other', clock=lambda: state.t, sleep=hif.sleep) == 'HIF_EXAM'
    core.lesson_count = 1
    core.s.state.exam_session.label = 'qualify-3'
    assert core._fix_exam_label('lesson-1') == core._fix_exam_label('qualify-3') == 'qualify-3'
    assert core.exam_count == 3 and core.lesson_count == 0


def test_action_select_preserves_lesson_and_next_exam_evidence(host, monkeypatch):
    core, state = host
    menu = [dict(option='training', attr='Da', center=[410, 800], sp=True)]
    core.s.state.page_fields = dict(options=menu, exam_next='final')
    monkeypatch.setattr(action_buttons, 'available_actions', lambda _: [])
    monkeypatch.setattr(action_select, 'action_commit', lambda b: state.taps.append(tuple(b.rect.center)))
    action = Action.produce_next('training', attr='Da', sp=True)
    core.deciders.decide.side_effect = [Decision(Action(ActionKind.WAIT)), Decision(action)]
    core.on_action_select()
    assert state.taps == [(410, 800)] and state.t == core.SELECT_RETRY_WAIT
    assert core.last_action_choice.sp and core.last_exam_next == 'final' and core.last_action_options == menu
    assert core.s.record.call_args.kwargs['execution'].action == action
    assert core._maybe_review_deck.call_count == 1


def test_training_prefers_same_attribute_and_sp_then_visible_candidate(host):
    core, _ = host
    buttons = [action_buttons.ActionButton('training', attr, sp, _RETRY.rect, '')
               for attr, sp in [('Da', False), ('Vi', True), ('Da', True)]]
    requested = Action.produce_next('training', attr='Da', sp=True)
    assert core._match_button(requested, buttons) is buttons[2]
    assert core._match_button(requested, buttons[:2]) is buttons[0]
    decision = Decision(Action.produce_next('rest'), candidates=[Candidate(requested)])
    assert core._choose_action(decision, buttons) is buttons[2] and decision.warnings


def test_wait_never_submits_an_action_or_counts_same_page_as_progress(host, monkeypatch):
    core, state = host
    monkeypatch.setattr(action_buttons, 'available_actions', lambda _: [])
    monkeypatch.setattr(ocr, 'ocr_health', lambda: None)
    core.deciders.decide.return_value = Decision(Action(ActionKind.WAIT))
    assert core.on_action_select() is STAY
    assert not state.taps and not core.s.record.called
    state.t += 20
    assert core._no_action_page_wait()
    state.t += 20
    assert core._no_action_page_wait()
    state.t += 20
    assert not core._no_action_page_wait()
    core.reset_no_action_wait()
    assert core._no_action_page_wait()
    monkeypatch.setattr(ocr, 'ocr_health', lambda: 'unavailable')
    with pytest.raises(hif.OcrUnavailable, match='unavailable'):
        core.on_action_select()
    assert not state.taps and core.s.record.called


def test_partial_dispatch_does_not_trigger_a_second_commit(host):
    core, _ = host
    action = Action.activate_effect(1)
    core.s.verify = Mock(return_value=ExecutionResult(action, False))
    uncertain = Mock(side_effect=TimeoutError('slow'))
    assert not core._act(uncertain, action, page_before='SELECT_CARD', taps=[]).ok
    assert uncertain.call_count == core.s.verify.call_count == 1
    assert not core.s.verify.call_args.kwargs['left_ok']
    with pytest.raises(DriveTimeoutError):
        core._act(Mock(side_effect=DriveTimeoutError('sent')), action, page_before='SELECT_CARD', taps=[])


@pytest.mark.parametrize('page', ['STUDY', 'OUTING', 'EVENT_CHOICE'])
def test_unchanged_event_repeats_the_original_choice_within_budget(host, page):
    core, _ = host
    action = Action.event_select(0)
    core.s.verify = Mock(side_effect=[ExecutionResult(action, ok=last) for last in (False, False, True)])
    submit = Mock(return_value=True)
    assert core._act(submit, action, page_before=page, taps=[], trust_commit=False).ok
    assert submit.call_count == 3
    assert [attempt.kwargs['retries'] for attempt in core.s.verify.call_args_list] == [0, 1, 2]


@pytest.mark.parametrize('left', [True, False])
def test_menu_retries_only_after_confirmed_same_page_timeout(host, left):
    core, _ = host
    action = Action.produce_next('gift')
    core.s.verify = Mock(side_effect=[ExecutionResult(action, ok=left), ExecutionResult(action, ok=True)])
    submit = Mock(side_effect=[TimeoutError('gift still visible'), None])
    assert core._act(submit, action, page_before='ACTION_SELECT', taps=[]).ok
    assert submit.call_count == core.s.verify.call_count == (1 if left else 2)


def test_event_retry_never_converts_a_device_failure_to_success(host):
    core, _ = host
    action = Action.event_select(1)
    core.s.verify = Mock(return_value=ExecutionResult(action, ok=False))
    submit = Mock(side_effect=[None, DeviceError('uncertain')])
    with pytest.raises(DeviceError, match='uncertain'):
        core._act(submit, action, page_before='OUTING', taps=[], trust_commit=False)
    assert submit.call_count == 2 and core.s.verify.call_count == 1


def test_departed_event_cannot_claim_an_abandoned_preview_as_submitted(host):
    core, _ = host
    result = core._act(lambda: False, Action.event_select(1), page_before='EVENT_CHOICE', taps=[], trust_commit=False)
    assert not result.ok and not result.taps
    assert core.s.verify.call_count == 1


@pytest.mark.parametrize('first_selected', [None, 542])
def test_same_event_rechecks_a_late_selection_before_confirmation(host, monkeypatch, first_selected):
    core, state = host
    rows = [dict(index=0, text='前の選択', center=(360, 542)), dict(index=1, text='次の選択', center=(360, 742))]
    monkeypatch.setattr(hif.ops, 'ocr_boxes', lambda _: [(item['text'],) for item in rows])
    selected = [first_selected] + ([542] if first_selected else []) + [742]
    monkeypatch.setattr(core, '_selected_y', Mock(side_effect=selected))
    action = Action.event_select(1)
    core.s.verify.side_effect = [ExecutionResult(action, False, page_after='EVENT_CHOICE'),
                                 ExecutionResult(action, True, page_after='ACTION_SELECT', retries=1)]
    result = core._act(lambda: core._confirm_preview(rows, 1), action,
                       page_before='EVENT_CHOICE', taps=[], trust_commit=False)
    assert result.ok and result.retries == 1
    assert state.taps == [(360, 742)] * (2 if first_selected else 1)
    assert [call.kwargs['retries'] for call in core.s.verify.call_args_list] == [0, 1]


@pytest.mark.parametrize('pages', [('EVENT_CHOICE', 'ACTION_SELECT'), ('EVENT_CHOICE',) * 3])
def test_unconfirmed_preview_never_claims_a_later_transition_or_exceeds_budget(host, pages):
    core, state = host
    action = Action.event_select(1)
    core.s.verify.side_effect = [ExecutionResult(action, page != 'EVENT_CHOICE', page_after=page) for page in pages]
    submit = Mock(return_value=False)
    result = core._act(submit, action, page_before='EVENT_CHOICE', taps=[], trust_commit=False)
    assert not result.ok and not state.taps
    assert submit.call_count == core.s.verify.call_count == len(pages)


@pytest.mark.parametrize('left', [False, True])
def test_missing_button_on_retry_only_checks_the_earlier_submission(host, left):
    core, _ = host
    action = Action.event_select(1)
    core.s.verify.side_effect = [ExecutionResult(action, False, page_after='STUDY'),
                                 ExecutionResult(action, left, page_after='ACQUIRE' if left else 'STUDY')]
    submit = Mock(side_effect=[None, ValueError('button gone')])
    result = core._act(submit, action, page_before='STUDY', taps=[], trust_commit=False)
    assert result.ok == left and submit.call_count == 2


def test_partial_event_does_not_confirm_a_rejected_selection(host, monkeypatch):
    core, state = host
    click = Mock(return_value=False)
    monkeypatch.setattr(hif.device, 'click', click)
    with pytest.raises(DeviceError):
        core._commit_partial_menu('STUDY', [{'index': 2, 'center': (220, 940)}], 0, pytest.fail, 2)
    assert click.call_count == 1 and state.t == 0


def test_guidance_uses_one_target_and_commits_all_levels_before_exiting(host):
    core, _ = host
    core.s.left_page = Mock(return_value=None)
    cards = [dict(index=0, card_id='c')]
    core.s.state.page_fields = dict(cards=cards)
    action = Action(ActionKind.CUSTOMIZE_CARD, dict(card_index=0, item_index=2, levels=3))
    core.deciders.decide.side_effect = [Decision(action), Decision(Action(ActionKind.CUSTOMIZE_END))]
    customize = Mock(return_value=ExecutionResult(action, True))
    leave = Mock(return_value=Obj(ok=True))
    assert core._special_guidance(None, entered=True, customize=customize, leave=leave)
    customize.assert_called_once_with(0, 2, levels=3, cards=cards)
    assert leave.call_count == 1 and core.s.record.call_count == 2


def test_guidance_rechecks_no_longer_on_page_before_deciding(host, monkeypatch):
    core, _ = host
    core.s.left_page = Mock(return_value='ACTION_SELECT')
    monkeypatch.setattr(special_guidance, '_to_grid', lambda *a, **kw: True)
    assert core._special_guidance(None, entered=True, customize=pytest.fail, leave=pytest.fail)
    assert not core.deciders.decide.called


def test_finish_records_the_same_page_before_advancing_and_yields_to_communication(host, monkeypatch):
    core, state = host
    state.frame = 'first'
    monkeypatch.setattr(hif, 'Loop', lambda: [1])
    monkeypatch.setattr(hif.ops, 'wait_stable', lambda **_: Obj(img='settled'))
    monkeypatch.setattr(hif, 'tpl', pytest.fail)
    core._retry_if_failed = lambda _: False
    core._record_round_result = Mock()

    def interrupted(frame, label):
        assert core._record_round_result.call_args.args[:2] == (frame, label) == ('settled', 'r2')
        core._retry_comm_error = True
        return False

    core._finals_retry = interrupted
    core._finish_exam('r2')
    assert not state.taps


@pytest.mark.parametrize('left,blocked', [(None, True), (1, True), (0, False)])
def test_end_produce_keeps_unknown_or_available_retries_with_the_player(host, monkeypatch, left, blocked):
    core, _ = host
    monkeypatch.setattr(ocr, 'screen_texts', lambda _: [] if left is None else [_label(f'あと{left}回')])
    core._last_final_page = ('r2', 210, 80)
    core._decline_retry(core._last_final_page, '差距过大')
    assert core._declined_why('r1') == ''
    assert bool(core._end_produce_blocked('r2', None)) is blocked
    if blocked:
        assert '差距过大' in core._end_produce_blocked('r2', None)
    core.retry_allowed = lambda: False
    assert core._end_produce_blocked('r2', None) is None


def test_unsuccessful_exclusion_keeps_its_receipt_then_tries_allowed_reroll(host, monkeypatch):
    from agent.production.produce import card_exclude

    core, state = host
    decision = Decision(Action.exclude_card(0))
    result = ExecutionResult(decision.action, False, page_after=None, taps=[[100, 1080], list(card_exclude.EXCLUDE_TAP)])
    monkeypatch.setattr(card_exclude, 'exclude_card', lambda *_a, **_kw: result)
    core._reroll = Mock(return_value=True)
    assert core._change_offer(Obj(), decision, [_RETRY], state.t) is None
    assert core.s.record.call_args.kwargs['execution'] is result
    assert core._reroll.call_args.args[1].action.kind is ActionKind.REROLL
    assert core.exclude_failures == 1


def test_failed_shop_exit_rechecks_via_same_executor_without_repeating_purchase(host, monkeypatch):
    from agent.production.produce import shop

    core, _ = host
    core.s.state.page_fields = dict(shelf=[{'index': 0}])
    core.s.state.produce = dict(produce_point=50)
    core.s.observe_complete = Mock(return_value=Obj(fields=core.s.state.page_fields))
    core.s.left_page = Mock(return_value=None)
    action = Action(ActionKind.SHOP_END)
    core.deciders.decide.return_value = Decision(action)
    failure = ExecutionResult(action, False, taps=[list(shop.END_TAP)], page_before='CONSULT', page_after='CONSULT')
    leave = Mock(return_value=failure)
    monkeypatch.setattr(shop, 'execute_shop', leave)
    core.on_consult(None)
    assert core.s.record.call_args.kwargs['execution'] is failure
    assert leave.call_count == 2 and core.s.record.call_count == 1
    assert all(call.args[0].kind is ActionKind.SHOP_END for call in leave.call_args_list)
