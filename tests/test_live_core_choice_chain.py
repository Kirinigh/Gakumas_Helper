"""Exercise consecutive native prompts through the real feedback and receipt paths."""

from types import SimpleNamespace
from dataclasses import asdict

import pytest

from agent.live_decision import idol_road_choice
from agent.live_decision.live_core import maa_host
from agent.live_decision.live_core.rules import NativeChoice, NativeRuleSession
from agent.live_decision.cultivation_maa_exam import CultivationMaaExam
from agent.live_decision.high_score.contracts import CardRef, ActionKind

CONFIRM = (300, 1130, 120, 60)


def menu(*ids, effect='hold', destination=7):
    cards = tuple(CardRef(f'card-{cid}', cid) for cid in ids)
    return NativeChoice(effect, 9, destination, 1, 1, cards, ('Deck',) * len(ids))


def panel(*ids, title='保留へ移動', quota=None):
    return SimpleNamespace(size=1, ids=ids, title=title, quota=quota, checked=False)


class Session(NativeRuleSession):
    def __init__(self, menus):
        self.menus = menus
        self.choice_receipts = []
        self.unread_formation_cards = 0

    def pending_choice(self, before, action):
        index = len(self.choice_receipts)
        return self.menus[index] if index < len(self.menus) else None


@pytest.fixture
def chain(monkeypatch):
    control = SimpleNamespace(events=[], after=[], current=None, observations=[])
    host = object.__new__(CultivationMaaExam)
    host.context = None
    host.live_screen = SimpleNamespace(observation=object())
    host.algorithm = 'recorded'
    host.position_owner = 'offline'
    host.sequence = 0
    host.client_size = (720, 1280)
    host.pending_record = {'pending': {}}
    host.write_pending_record = lambda: None
    host.log = lambda _: None
    host.target = lambda *_: None
    host.choice_card_id = lambda frame, box, slot, faces: frame.ids[slot]
    host.kernel = SimpleNamespace(cards={})
    control.host = host
    before = SimpleNamespace(drink_slots=((1, '17'),))
    action = SimpleNamespace(kind=ActionKind.USE_DRINK, source_slot=1)

    def bind():
        control.feedback = host.action_feedback(before, action, shared_ui=True)

    def read(frame):
        host.sequence += 1
        control.current = frame
        return control.feedback.read(frame, choices_only=True)

    def buttons(frame):
        if frame is None:
            return None
        return None, CONFIRM if frame.checked else None

    def ocr(frame, *, roi):
        if roi == (0, 25, 360, 65):
            text = frame.title
        else:
            assert roi == (140, 1100, 520, 120)
            text = '移動' if frame.quota is None else f'{int(frame.checked)}/{frame.quota}移動'
        return [SimpleNamespace(text=text, box=(0, 0, 60, 30))]

    def grid(frame, *, expected_count, target_slot=None, scroll_offset=None, allow_marked=False):
        if target_slot is None and expected_count != len(frame.ids):
            raise ValueError('incomplete or changed list')
        if target_slot is not None and target_slot >= len(frame.ids):
            raise ValueError('unseen slot')
        return idol_road_choice.CHOICE_BOXES[:expected_count]

    def click(point, *, purpose):
        control.events.append((host.frame_id, purpose, point))
        if purpose == 'select-move-choice':
            assert not control.current.checked
            control.current.checked = True
            control.current.selection = point
        else:
            assert purpose == 'confirm-move-choice' and control.current.checked
        return 100 + len(control.events)

    def poll(observer, purpose):
        frames = control.after.pop(0) if purpose == 'move-choice-follow-up' else [control.current]
        for frame in frames:
            host.sequence += 1
            result = observer(frame)
            control.observations.append((purpose, result))
            if result is not None:
                return result
        raise TimeoutError(purpose)

    host.capture = lambda: control.current
    host.ocr, host.click, host.poll = ocr, click, poll
    control.bind, control.read = bind, read
    monkeypatch.setattr(maa_host, 'battle_choice_buttons', buttons)
    monkeypatch.setattr(idol_road_choice, 'hif_choice_grid', grid)
    def marker(frame, boxes):
        if frame.checked:
            selection = getattr(frame, 'selection', idol_road_choice._center(idol_road_choice.CHOICE_BOXES[0]))
            return next((i for i, box in enumerate(boxes) if idol_road_choice._center(box) == selection), None)
        return None

    monkeypatch.setattr(idol_road_choice, '_choice_selected_slot', marker)
    bind()
    return control


@pytest.mark.parametrize('rebind', [False, True])
@pytest.mark.parametrize('case', ['different-heading', 'changed-cell', 'same-target-reset'])
def test_direct_transition_keeps_first_receipt_and_rebinds_the_next_panel(chain, case, rebind):
    first_menu = menu('22')
    if case == 'different-heading':
        next_menu = menu('22', effect='hand', destination=1)
        first, second = panel('22'), panel('22', title='手札へ移動')
    elif case == 'changed-cell':
        next_menu = menu('11')
        first, second = panel('22'), panel('11')
    else:
        next_menu = first_menu
        first, second = panel('22', quota=1), panel('22', quota=1)
    session = chain.host.native_session = Session([first_menu, next_menu])
    chain.after = [[first, second], [None]]
    assert chain.read(first) is True
    original, = session.choice_receipts
    assert original.effect == first_menu.effect and original.slots == ((0, 'card-22'),)
    assert original.job_id == 102 and len(chain.events) == 2
    assert chain.host.pending_record['pending']['awaiting_choice_close']
    assert chain.observations[-2:] == [('move-choice-follow-up', None), ('move-choice-follow-up', 'next')]
    if rebind:
        chain.bind()
    # A delayed frame from the original page must never target the second choice.
    assert chain.read(first) is True
    assert len(chain.events) == 2 and session.choice_receipts == [original]
    assert chain.read(second) is True
    previous, current = session.choice_receipts
    assert previous is original
    assert current.effect == next_menu.effect and current.slots == ((0, next_menu.cards[0].instance_id),)
    assert current.job_id == 104 and current.frame_id != original.frame_id
    pending = chain.host.pending_record['pending']
    assert [entry['job_id'] for entry in pending['choices']] == [102, 104]
    assert [steps['confirm']['job'] for steps in pending['choice_steps']] == [102, 104]
    assert 'awaiting_choice_close' not in pending


@pytest.mark.parametrize('pending', [False, True])
def test_unchanged_or_indistinguishable_panel_never_resends(chain, pending):
    first, ambiguous = panel('22'), panel('22')
    menus = [menu('22')] * (2 if pending else 1)
    session = chain.host.native_session = Session(menus)
    chain.after = [[first, ambiguous]]
    with pytest.raises(TimeoutError, match='move-choice-follow-up'):
        chain.read(first)
    assert [row.job_id for row in session.choice_receipts] == [102]
    for image in (first, ambiguous, panel('22', title='選択')):
        assert chain.read(image) is True
    assert len(chain.events) == 2
    assert [row.job_id for row in session.choice_receipts] == [102]


def test_unjournaled_tower_holds_the_same_close_boundary(chain):
    chain.host.pending_record = None
    first, second = panel('22'), panel('11')
    session = chain.host.native_session = Session([menu('22'), menu('11')])
    chain.after = [[first, second], [None]]
    assert chain.read(first) is True
    assert chain.read(first) is True
    assert len(chain.events) == 2
    assert chain.read(second) is True
    assert [r.job_id for r in session.choice_receipts] == [102, 104]


@pytest.mark.parametrize('shorter', [False, True])
def test_previous_physical_cell_changes_or_falls_outside_complete_next_grid(chain, shorter):
    first_menu = menu('22', '11')
    next_menu = menu('11') if shorter else first_menu
    first = panel('11', '22') if shorter else panel('22', '11')
    second = panel('11') if shorter else panel('11', '22')
    session = chain.host.native_session = Session([first_menu, next_menu])
    chain.host.pending_record['pending']['move_cards'] = {str(int(shorter)): '22'}
    chain.after = [[first, second], [None]]
    assert chain.read(first) is True
    assert chain.read(second) is True
    assert [r.slots for r in session.choice_receipts] == [((int(shorter), 'card-22'),), ((0, 'card-11'),)]


def test_cover_and_wrong_title_cannot_substitute_for_next_choice(chain, monkeypatch):
    first, second = panel('22'), panel('11')
    cover = panel('11')
    wrong = panel('11', title='手札へ移動')
    monkeypatch.setattr(idol_road_choice, 'battle_dialog_header', lambda image: (500, 550) if image is cover else None)
    session = chain.host.native_session = Session([menu('22'), menu('11')])
    chain.after = [[first, cover, wrong, second], [None]]
    assert chain.read(first) is True
    assert [result for phase, result in chain.observations if phase == 'move-choice-follow-up'] == [
        None, None, None, 'next']
    for frame in (cover, wrong, first):
        assert chain.read(frame) is True
        assert len(session.choice_receipts) == 1 and len(chain.events) == 2
    assert chain.read(second) is True
    assert len(session.choice_receipts) == 2


def test_new_title_with_the_old_highlight_waits_for_the_current_grid(chain):
    first, new = panel('22'), panel('22', title='手札へ移動')
    transitioning = panel('22', title='手札へ移動')
    transitioning.checked = True
    chain.host.native_session = Session([menu('22'), menu('22', effect='hand', destination=1)])
    chain.after = [[transitioning, new], [None]]
    assert chain.read(first) is True
    assert chain.observations[-2:] == [('move-choice-follow-up', None), ('move-choice-follow-up', 'next')]
    assert chain.read(transitioning) is True
    assert len(chain.events) == 2
    assert chain.read(new) is True
    assert len(chain.events) == 4


@pytest.mark.parametrize('prior_owner, jobs, failed_step', [
    ('offline', (102, 103), None),
    ('prior-run', (101, 102), None),
    ('offline', (101, 102), 'preview-0'),
    ('offline', (102, 102), 'confirm'),
])
def test_choice_acknowledgement_and_restore_agree_on_owner_and_job(chain, prior_owner, jobs, failed_step):
    from agent.live_decision.live_core.receipts import verify_pending_dispatch
    from agent.live_decision.high_score.contracts import GameAction

    host = chain.host
    pending = host.pending_record['pending']
    action = GameAction(ActionKind.USE_DRINK, drink_id='17', source_slot=1)
    pending.update(action=asdict(action), run=prior_owner, job=100, confirmed=False,
                   taps=[dict(run=prior_owner, phase='drink-open', job=100),
                         dict(run=prior_owner, phase='drink-use', job=101)])
    verify_pending_dispatch(pending)
    host.native_session = Session([menu('22')])
    chain.after = [[None]]
    first = panel('22')
    click = host.click

    def reply(*args, **kwargs):
        click(*args, **kwargs)
        return jobs[len(chain.events) - 1]

    host.click = reply
    if failed_step is None:
        assert chain.read(first) is True
        assert pending['choices'][0]['job_id'] == jobs[-1]
        verify_pending_dispatch(pending)
        return
    with pytest.raises(ValueError, match='重复'):
        chain.read(first)
    assert pending['choice_progress']['steps'][failed_step]['job'] is None
    assert not host.native_session.choice_receipts and 'choices' not in pending
    with pytest.raises(ValueError, match='receipt_missing'):
        chain.read(first)
    assert len(chain.events) == (1 if failed_step == 'preview-0' else 2)
    with pytest.raises(ValueError, match='回执'):
        verify_pending_dispatch(pending)


@pytest.mark.parametrize('previous_job', [101, 102])
def test_second_panel_cannot_reuse_previous_selection_or_confirmation_job(chain, previous_job):
    session = chain.host.native_session = Session([menu('22'), menu('11')])
    first, second = panel('22'), panel('11')
    chain.after = [[second]]
    assert chain.read(first) is True
    original, = session.choice_receipts
    click = chain.host.click

    def duplicate(*args, **kwargs):
        click(*args, **kwargs)
        return previous_job

    chain.host.click = duplicate
    with pytest.raises(ValueError, match='重复'):
        chain.read(second)
    assert len(chain.events) == 3 and session.choice_receipts == [original]
    assert chain.host.pending_record['pending']['choice_progress']['steps']['preview-0']['job'] is None


def test_ordinary_tower_rejects_duplicate_confirmation_locally_without_a_checkpoint(chain):
    host = chain.host
    host.pending_record = None
    host.native_session = Session([menu('22')])
    first = panel('22')
    click = host.click

    def duplicate(*args, **kwargs):
        click(*args, **kwargs)
        return 102

    host.click = duplicate
    with pytest.raises(ValueError, match='重复'):
        chain.read(first)
    with pytest.raises(ValueError, match='receipt_missing:confirm'):
        chain.read(first)
    assert len(chain.events) == 2 and not host.native_session.choice_receipts
    assert host.pending_record is None
