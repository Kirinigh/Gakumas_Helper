"""A recorded move may open another mandatory list with no intervening HUD."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import test_live_core_choice_chain as common
from test_idol_road_playback import Engine, position

from agent.live_decision import idol_road_maa
from agent.idol_road_search import playback
from agent.idol_road_search.engine import Selection
from agent.live_decision.live_core.session import TargetChanged

native_chain = common.chain


def menu(*ids, effect="hold", destination=7, targets=None):
    cards = tuple((f"card-{cid}", cid, 1, "Deck") for cid in ids)
    selected = tuple(f"card-{cid}" for cid in (targets or ids[:1]))
    return (effect, 9, destination, len(selected), len(selected), cards), Selection(effect, selected)


@pytest.fixture
def replay(native_chain, monkeypatch):
    test = native_chain
    host = test.host
    host.native_rules = SimpleNamespace(cards={("11", 1): ["11"], ("22", 1): ["22"]})
    host.guard_tower_controls, host.native_session = True, None
    host.choice_visible = lambda frame, kind: frame is not None
    host.read_hiro_tower_settlement = lambda _: None
    monkeypatch.setattr(playback, "battle_choice_buttons", idol_road_maa.battle_choice_buttons)
    test.state = {}
    test.source = position(1, 0)

    def poll(read, purpose):
        frames = test.after.pop(0) if purpose.startswith("tower-choice") else [test.current]
        for frame in frames:
            if frame == "interrupt":
                raise InterruptedError
            test.current = frame
            host.sequence += 1
            result = read(frame)
            test.observations.append((purpose, result is not None))
            if result is not None:
                return result
        raise TimeoutError(purpose)

    def bind():
        test.player = playback.Playback(host, Engine(), Mock(), Mock())
        test.state = json.loads(json.dumps(test.state))
        test.player.inputs.bind(test.state, lambda: None)

    def run(*prompts, resume=False):
        menus, selections = zip(*prompts, strict=True)
        if resume:
            bind()
            test.player.resume_choice(test.source, menus, selections)
        else:
            test.player._choices([(test.player._bind_menu(m, s, test.source), s) for m, s in prompts])

    host.poll = poll
    test.run = run
    bind()
    return test


@pytest.mark.parametrize("restart", [False, True])
@pytest.mark.parametrize("evidence", ["face", "heading", "quota", "shorter"])
def test_direct_choice_transition_rechecks_the_real_successor(replay, restart, evidence):
    first, second = common.panel("22"), common.panel("11")
    prompts = menu("22"), menu("11")
    if evidence == "heading":
        second = common.panel("22", title="手札へ移動")
        prompts = menu("22"), menu("22", effect="hand", destination=1)
    elif evidence == "quota":
        first, second = common.panel("22", quota=1), common.panel("22", quota=1)
        prompts = menu("22"), menu("22")
    elif evidence == "shorter":
        first = common.panel("11", "22")
        prompts = menu("22", "11"), menu("11")
    # A delayed old page arrives both after confirmation and just before the
    # next dispatch. The old selection may still be displayed on it.
    replay.after = [[first], [first, second], [first, second], [None]]
    if restart:
        replay.after.insert(1, ["interrupt"])
        with pytest.raises(InterruptedError):
            replay.run(*prompts)
        assert len(replay.events) == 2 and replay.state["pending"]["awaiting_choice_close"]
    replay.run(*prompts, resume=restart)
    pending = replay.state["pending"]
    assert [entry["job_id"] for entry in pending["choices"]] == [102, 104]
    assert [entry["slots"][0][0] for entry in pending["choices"]] == [int(evidence == "shorter"), 0]
    assert [entry["slots"][0][1] for entry in pending["choices"]] == [p[1].targets[0] for p in prompts]
    assert len(replay.events) == 4 and "awaiting_choice_close" not in pending
    assert not replay.after


@pytest.mark.parametrize("effect, title", [(11, "強化"), (156, "成長")])
@pytest.mark.parametrize("interrupted", [None, 1, 2])
def test_replayed_edit_recovers_a_missed_selection_without_reissuing_the_confirmation(
        replay, monkeypatch, effect, title, interrupted):
    from itertools import count

    from agent.live_decision import idol_road_choice as choice

    page = common.panel("22", title=title)
    host = replay.host
    host.native_target_choice_visible = lambda img, pattern: img is page
    host.choice_text = lambda *_: None
    host.kernel.cards = {"22": SimpleNamespace(name="A")}
    tick = count(0, 6)
    monkeypatch.setattr(choice, "monotonic", lambda: next(tick))
    monkeypatch.setattr(choice, "_choice_selected_title_rows", lambda *_: [])
    click = host.click

    def one_miss(point, *, purpose):
        if not replay.events:
            replay.events.append((host.frame_id, purpose, point))
            return 101
        return click(point, purpose=purpose)

    host.click = one_miss
    data, selection = menu("22", effect=title)
    prompt = (title, effect, *data[2:]), selection
    replay.after = [[page], [None]]
    if interrupted:
        def persist():
            pending = replay.state["pending"]
            if len(pending.get("taps", ())) == interrupted and not pending.get("sending"):
                raise InterruptedError

        replay.player.inputs.persist = persist
        with pytest.raises(InterruptedError):
            replay.run(prompt)
        assert len(replay.events) == interrupted
        replay.after.insert(0, [page])
    replay.run(prompt, resume=bool(interrupted))
    pending = replay.state["pending"]
    assert [t["job"] for t in pending["taps"]] == [101, 102, 103]
    assert [t["purpose"] for t in pending["taps"]] == [
        "select-move-choice", "select-move-choice", "confirm-move-choice"]
    assert pending["taps"][0]["frame"] != pending["taps"][1]["frame"]
    assert pending["taps"][0]["point"] == pending["taps"][1]["point"]
    assert len(pending["choices"]) == 1 and pending["choices"][0]["job_id"] == 103
    assert pending["choices"][0]["slots"] == ((0, "card-22"),)


@pytest.mark.parametrize('withdraw', [0, 1, 2, 3])
def test_guard_refresh_rebinds_only_the_unposted_control(replay, withdraw):
    first, second = common.panel('22'), common.panel('11')
    replay.after = [[first], [second], [second], [None]]
    replay.after.insert((1, 1, 3, 3)[withdraw], ([first], [first], [first, second], [second])[withdraw])
    base, withdrawn = replay.host.click, []

    def guarded(point, *, purpose, revalidate, prepare):
        if len(replay.events) == withdraw and not withdrawn:
            withdrawn.append(purpose)
            raise TargetChanged(purpose)
        prepare()
        return base(point, purpose=purpose)

    guarded.replay_guard = True
    replay.host.click = guarded
    replay.run(menu('22'), menu('11'))
    pending = replay.state['pending']
    assert len(withdrawn) == 1 and not replay.after
    assert [t['job'] for t in pending['taps']] == [101, 102, 103, 104]
    assert [c['job_id'] for c in pending['choices']] == [102, 104]
    assert not pending.get('sending') and not pending.get('awaiting_choice_close')


def test_ambiguous_or_selected_successor_preserves_the_first_job(replay):
    first, ambiguous = common.panel("22"), common.panel("22")
    selected = common.panel("22", quota=1)
    selected.checked = True
    replay.after = [[first], [first, ambiguous, selected]]
    with pytest.raises(TimeoutError, match="tower-choice-closed"):
        replay.run(menu("22"), menu("22"))
    pending = replay.state["pending"]
    assert len(replay.events) == 2 and pending["choices"][0]["job_id"] == 102
    assert pending["awaiting_choice_close"] and pending["choice_progress"]["steps"]["confirm"]["job"] == 102


def test_real_gap_remains_a_complete_close_boundary(replay):
    replay.after = [[common.panel("22")], [None], [common.panel("11")], [None]]
    replay.run(menu("22"), menu("11"))
    assert len(replay.events) == 4 and not replay.after


def test_multiple_physical_targets_and_the_next_list_have_separate_receipts(replay):
    first = common.panel("11", "22", quota=2)
    second = common.panel("22", title="手札へ移動")
    click = replay.host.click

    def select(point, *, purpose):
        if purpose == "preview-move-choice":
            assert replay.current is first
            replay.events.append((replay.host.frame_id, purpose, point))
            first.checked = int(first.checked) + 1
            first.selection = point
            return 100 + len(replay.events)
        return click(point, purpose=purpose)

    replay.host.click = select
    replay.after = [[first], [first, second], [first, second], [None]]
    replay.run(menu("22", "11", targets=("22", "11")), menu("22", effect="hand", destination=1))
    one, two = replay.state["pending"]["choices"]
    assert one["slots"] == ((1, "card-22"), (0, "card-11")) and one["job_id"] == 103
    assert two["slots"] == ((0, "card-22"),) and two["job_id"] == 105
    assert len(replay.events) == 5


@pytest.mark.parametrize("interrupted", ["confirmation", "rebind"])
def test_restart_does_not_resend_a_confirmed_choice_or_trust_a_stale_successor(replay, interrupted):
    first, second = common.panel("22"), common.panel("11")
    prompts = menu("22"), menu("11")
    replay.after = [[first], [second], [first, "interrupt"]]
    if interrupted == "confirmation":
        def persist():
            steps = replay.state["pending"].get("choice_progress", {}).get("steps", {})
            if steps.get("confirm", {}).get("job"):
                raise InterruptedError

        replay.player.inputs.persist = persist
    with pytest.raises(InterruptedError):
        replay.run(*prompts)
    assert len(replay.events) == 2
    pending = replay.state["pending"]
    assert bool(pending.get("awaiting_choice_close")) is (interrupted == "rebind")
    assert pending["choice_progress"]["steps"]["confirm"]["job"] == 102
    # Restart on the next page. The old confirmation button is gone.
    replay.current = second
    wrong_destination = common.panel("11", title="手札へ移動")
    replay.after = [[first, second], [wrong_destination, first, second], [None]]
    replay.run(*prompts, resume=True)
    assert [row["job_id"] for row in replay.state["pending"]["choices"]] == [102, 104]
    assert len(replay.events) == 4
    assert [hit for label, hit in replay.observations if label == "tower-choice-rebind"][-3:] == [False, False, True]


def test_direct_successor_interrupted_before_first_tap_can_recheck_the_saved_boundary(replay):
    first, second = common.panel("22"), common.panel("11")
    prompts = menu("22"), menu("11")
    replay.after = [[first], [second], [second]]
    saved = []
    replay.player.inputs.persist = lambda: saved.append(json.dumps(replay.state))
    capture = replay.host.capture

    def interrupted_capture():
        if replay.current is second:
            raise InterruptedError
        return capture()

    replay.host.capture = interrupted_capture
    with pytest.raises(InterruptedError):
        replay.run(*prompts)
    replay.state = json.loads(saved[-1])
    assert replay.state["pending"].get("awaiting_choice_close") and len(replay.events) == 2
    replay.host.capture = capture
    replay.after = [[second], [first, second], [None]]
    replay.run(*prompts, resume=True)
    assert [row["job_id"] for row in replay.state["pending"]["choices"]] == [102, 104]
    assert len(replay.events) == 4
