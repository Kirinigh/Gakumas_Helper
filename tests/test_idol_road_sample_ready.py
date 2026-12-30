"""High-score sampling must observe the whole deal before recording or skipping it."""

from types import SimpleNamespace as NS
from dataclasses import asdict
from unittest.mock import Mock

import pytest
from test_idol_road_playback import Engine

from agent.idol_road_search import live, playback
from agent.idol_road_search.engine import Face
from agent.idol_road_search.seedlock import Observation
from agent.live_decision.idol_road_maa import TowerScreen, IdolRoadMaaBattle
from agent.live_decision.idol_road_runtime import TowerFrame

# Saki 24, 2026-12-29 23:03:08.845–11.296. Slots two and four have the same face.
THREE = ((48, 884, 187, 249), (265, 884, 188, 249), (482, 884, 187, 249))
ARRIVING = ((19, 884, 189, 250), (183, 885, 191, 248), (349, 884, 185, 249), (507, 930, 178, 236))
FOUR = ((18, 884, 189, 250), (184, 885, 190, 248), (347, 884, 186, 249), (513, 884, 187, 249))
BUTTON = (628, 747, 72, 70)


def image(boxes, *, turns=16, skip=True, hand=None):
    return NS(boxes=boxes, turns=turns, skip=BUTTON if skip else None, hand=hand or tuple('abcb'[:len(boxes)]))


class Trace(IdolRoadMaaBattle):
    """Run production sampling, SKIP lookup, frame checks and journalling on detector returns."""

    def __init__(self):
        self.native_rules = NS(cards={(name, 1): [name] for name in 'abc'})
        self.algorithm = 'recorded'
        self.native_session = self.live_screen = None
        self.guard_tower_controls = True
        self.sequence = 0
        self.inputs = []
        self.polls = []
        self.frames = []
        self.refresh = []
        self.now = 0.
        self.context = NS(tasker=NS(stopping=False))

    def poll(self, read, purpose, *, duration):
        self.polls.append((purpose, duration))
        while self.frames:
            found = read(self.capture())
            if found is not None:
                return found
        raise playback.ExamNoProgress(purpose)

    def capture(self):
        self.now += .25
        self.sequence += 1
        self.image = self.frames.pop(0)
        return self.image

    def pending_dialog_button(self, *args, **kwargs):
        return None

    def target(self, node, frame, override=None):
        assert node == 'ProduceRecognitionSkipRound'
        return frame.skip

    def recognition(self, node, frame, override=None):
        assert node != 'ProduceRecognitionHealthFlag', "the health template must not be queried"
        return None

    def remaining_turns(self, frame):
        return frame.turns

    def hand_boxes(self, frame):
        return frame.boxes, tuple(range(len(frame.boxes)))

    def observe_live(self, frame):
        return self._read_live(frame, None)

    def _read_hand_frame(self, frame, blocked, skip, boxes, playable, bound_slot=None):
        obs = TowerFrame(self.frame_id, frame.turns, 'vocal', 0, 86, 0, frame.hand, (), playable)
        return TowerScreen(obs, boxes, skip, {})

    def click(self, point, *, purpose, prepare, revalidate):
        if self.refresh:
            fresh = self.refresh.pop(0)
            self.sequence += 1
            self.image = fresh
            if not revalidate(fresh):
                raise live.TargetChanged(purpose)
        prepare()
        self.inputs.append((self.frame_id, purpose, point))
        return 1000 + len(self.inputs)

    click.replay_guard = True


@pytest.fixture
def sample(monkeypatch):
    battle = Trace()
    engine = Engine()
    engine.turns = 18
    engine.faces = tuple(Face(name, 1) for name in 'abcb')
    saved = []
    store = NS(checkpoint=lambda deck, day, state: saved.append([len(r['hand']) for r in state['rows']]),
               lock=Mock())
    monkeypatch.setattr(playback, 'time', NS(monotonic=lambda: battle.now))
    monkeypatch.setattr(live, 'confirm', lambda *args: [123])
    driver = live.Session(battle, store, NS(document={'layer': 24}, number=4), engine, 'today', NS(threads=1), Mock(), Mock())
    prior = [asdict(Observation(i, attr, engine.faces[:i + 2])) for i, attr in enumerate(('Vi', 'Da'), 1)]
    return driver, dict(phase='sample', rows=prior, waiting=True), saved


def test_third_turn_does_not_archive_or_skip_the_three_card_animation(sample):
    run, prior, saved = sample
    b = run.battle
    b.frames = [image(THREE, skip=False), image(THREE, skip=False), image(ARRIVING, skip=False),
                image(FOUR, skip=False), image(FOUR), image(FOUR), image(FOUR)]
    b.frames += [image(THREE, turns=15)] * 3
    _, rows = run._sample(prior)
    assert [len(row.hand) for row in rows] == [3, 4, 4, 3]
    assert rows[2].hand[1] == rows[2].hand[3]
    assert all(len(batch) < 3 or batch[2] == 4 for batch in saved)
    assert b.inputs == [('tower-frame-7', 'tower-sample-skip', (664, 782))]


@pytest.mark.parametrize('change', ['count', 'baseline', 'horizontal', 'no-skip', 'turn', 'refresh'])
def test_changed_layout_before_dispatch_restarts_the_uncommitted_turn(sample, change):
    run, prior, saved = sample
    b = run.battle
    moved = list(THREE)
    x, y, w, h = moved[1]
    moved[1] = (x + 22, y, w, h) if change == 'horizontal' else (x, y + 26, w, h)
    last = {'count': image(ARRIVING), 'no-skip': image(THREE, skip=False),
            'turn': image(THREE, turns=15), 'refresh': image(THREE)}.get(change, image(tuple(moved)))
    b.frames = [image(THREE), image(THREE), last] + [image(FOUR)] * 3 + [image(THREE, turns=15)] * 3
    if change == 'refresh':
        b.refresh.append(image(FOUR))
    _, rows = run._sample(prior)
    assert [len(row.hand) for row in rows] == [3, 4, 4, 3]
    assert saved == [[3, 4, 4], [3, 4, 4], [3, 4, 4, 3]]
    assert b.inputs == [('tower-frame-7' if change == 'refresh' else 'tower-frame-6',
                         'tower-sample-skip', (664, 782))]
    if change != 'refresh':
        assert [p for p, _ in b.polls] == ['采样 T3', '采样 T4']


@pytest.mark.parametrize('boxes', [((264, 884, 192, 248),), ((155, 884, 192, 248), (373, 884, 192, 248)),
                                   THREE, FOUR, tuple((17 + x * 123, 884, 192, 248) for x in range(5))])
def test_stable_deal_allows_detector_jitter_without_extra_wait_or_health_template(sample, boxes):
    run, prior, saved = sample
    b = run.battle
    b.live_screen = object()
    hand = tuple('abcbc'[:len(boxes)])

    def shifted(offset):
        return image(tuple((x + offset, y, w, h + offset) for x, y, w, h in boxes), hand=hand)

    b.frames = [shifted(0), shifted(2), shifted(-2)]
    b.frames += [image(THREE, turns=15)] * 3
    _, rows = run._sample(prior)
    assert len(rows[2].hand) == len(boxes)
    assert b.inputs == [('tower-frame-3', 'tower-sample-skip', (664, 782))]
    assert not b.frames
    assert b.polls == [('采样 T3', 32), ('采样 T4', 32)]


def test_visible_button_does_not_freeze_count_before_the_lock_turn(sample, monkeypatch):
    run, prior, saved = sample
    b = run.battle
    prior['rows'].append(asdict(Observation(3, 'Vo', run.engine.faces[:3])))
    b.frames = [image(THREE, turns=15)] * 2 + [image(ARRIVING, turns=15)] + [image(FOUR, turns=15)] * 3
    confirm = Mock(return_value=[123])
    monkeypatch.setattr(live, 'confirm', confirm)
    seed, rows = run._sample(prior)
    assert len(rows[3].hand) == len(confirm.call_args.args[1][3].hand) == 4
    assert seed == 123 and saved == [[3, 4, 3, 4]] and not b.inputs


def test_no_fixed_skip_for_sampling_even_with_visible_hand_and_prior_turn(sample):
    run, prior, saved = sample
    b = run.battle
    b.live_screen = object()
    b.frames = [image(THREE, skip=False)] * 6
    # The ordinary tower and formal replay still have the historical fallback.
    assert b.current_skip(b.frames[0], 16) == (621, 739, 85, 85)
    with pytest.raises(playback.ExamNoProgress):
        run._sample(prior)
    assert not b.inputs and not saved
    assert b.polls == [('采样 T3', 32)]


def test_already_submitted_skip_never_retries_when_the_hand_grows(sample):
    run, prior, saved = sample
    b = run.battle
    prior['rows'].append(asdict(Observation(3, 'Vo', run.engine.faces[:3])))
    prior['pending'] = dict(taps=[dict(phase='skip', purpose='tower-sample-skip', job=11)])
    run._bind(prior)
    b.frames = [image(FOUR)] * 8
    with pytest.raises(playback.ExamNoProgress):
        run._sample(prior)
    assert not b.inputs and not saved
    assert prior['pending']['taps'][0]['job'] == 11
    assert [p for p, _ in b.polls] == ['采样 T4']


def test_repeated_draw_changes_do_not_use_up_the_guard_withdrawal_or_reset_timeout(sample):
    run, prior, saved = sample
    b = run.battle
    b.live_screen = object()
    b.frames = ([image(THREE), image(THREE), image(ARRIVING)] * 3
                + [image(FOUR)] * 3 + [image(THREE, turns=15)] * 3)
    run._sample(prior)
    assert b.polls == [('采样 T3', 32), ('采样 T4', 32)]
    assert b.inputs == [('tower-frame-12', 'tower-sample-skip', (664, 782))]
    assert all(batch[2] == 4 for batch in saved)


def test_late_guard_binds_the_actual_dispatch_frame(sample):
    run, prior, saved = sample
    b = run.battle
    b.frames = [image(THREE)] * 3
    b.refresh = [image(THREE)]
    run._bind(prior)
    sample_ready = run.player.wait('采样 T3', remaining=16)
    assert not saved
    run.player.skip(sample_ready)
    pending = run.player.inputs.pending
    assert pending['frame'] == pending['taps'][0]['frame'] == 'tower-frame-4'
    assert len(b.inputs) == 1


def test_withdrawn_hand_cannot_filter_the_next_seed_scan(sample, monkeypatch):
    run, prior, saved = sample
    b = run.battle
    prior['rows'].append(asdict(Observation(3, 'Vo', run.engine.faces[:3])))
    b.frames = [image(THREE, turns=15)] * 3 + [image(FOUR, turns=15)] * 3
    b.refresh = [image(FOUR, turns=15)]
    confirm = Mock(side_effect=([11, 22], [123]))
    monkeypatch.setattr(live, 'confirm', confirm)
    seed, rows = run._sample(prior)
    assert [call.args[-1] for call in confirm.call_args_list] == [None, None]
    assert [len(call.args[1][-1].hand) for call in confirm.call_args_list] == [3, 4]
    assert len(rows[-1].hand) == 4 and seed == 123 and not b.inputs
    assert saved == [[3, 4, 3, 4]]


def test_arriving_copy_does_not_count_as_the_first_stable_read(sample):
    run, prior, saved = sample
    b = run.battle
    # All four faces already match, but the rightmost card is still moving.
    b.frames = [image(ARRIVING)] + [image(FOUR)] * 3 + [image(THREE, turns=15)] * 3
    run._sample(prior)
    assert b.inputs == [('tower-frame-4', 'tower-sample-skip', (664, 782))]
    assert saved == [[3, 4, 4], [3, 4, 4], [3, 4, 4, 3]]


def test_slow_or_disappearing_deal_never_locks_a_partial_turn(sample):
    run, prior, saved = sample
    b = run.battle
    b.frames = [image(THREE), image(THREE, skip=False), image(THREE), image(ARRIVING)]
    with pytest.raises(ValueError, match="采样 T3 已暂停"):
        run._sample(prior)
    assert not b.inputs and not saved
    run.store.lock.assert_not_called()
