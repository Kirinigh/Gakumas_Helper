"""Slot- and job-specific tower choices, including interrupted copy panels."""

from copy import deepcopy
from types import SimpleNamespace
from dataclasses import replace
from unittest.mock import Mock

import pytest

from agent.live_decision import idol_road_choice as choice
from agent.live_decision.idol_road_native import NativeChoice
from agent.live_decision.high_score.contracts import CardRef, ActionKind

BOXES = ((10, 200, 50, 60), (100, 200, 50, 60))
CONFIRM = (430, 1090, 70, 40)
A = CardRef("a", "111")
B = CardRef("b", "222", True)
COPY = NativeChoice("copy", 21, 3, 1, 1, (A, B), ("Hand", "Hand"))


@pytest.fixture
def panel(monkeypatch):
    image = object()
    state = {"selection": None}
    events, saved = [], []
    record = {"pending": {}}
    monkeypatch.setattr(choice, "CHOICE_BOXES", BOXES)
    monkeypatch.setattr(choice, "hif_choice_grid", lambda *args, **kwargs: BOXES)
    monkeypatch.setattr(choice, "battle_choice_buttons", lambda _: ((85, 1080, 70, 40), CONFIRM))
    monkeypatch.setattr(choice, "_choice_selected_slot", lambda *_: state["selection"])
    monkeypatch.setattr(choice, "_choice_selected_title_rows", lambda *_: [SimpleNamespace(text=state["name"])])
    monkeypatch.setattr(choice, "low_move_layout", lambda *_: False)

    def poll(probe, label):
        for _ in range(4):
            result = probe(image)
            if result is not None:
                return result
        raise TimeoutError(label)

    def click(point, *, purpose):
        events.append((purpose, point))
        for i, (x, y, w, h) in enumerate(BOXES):
            if (x + w // 2, y + h // 2) == point:
                state["selection"] = i
                state["name"] = ("B＋", "A")[i]
        return 100 + len(events)

    def identify(_frame, box, plan):
        assert plan == "LOGIC"
        return ("222", "111")[BOXES.index(box)]

    battle = SimpleNamespace(
        algorithm="recorded", frame_id="original-frame", position_owner="sample-A", context=None,
        capture=Mock(return_value=image), click=click, client_size=(720, 1280), pending_record=record,
        write_pending_record=lambda: saved.append(deepcopy(record["pending"]["choice_progress"])), poll=poll,
        formation_matcher=SimpleNamespace(identify_visible_target=Mock(side_effect=identify)),
        loadout=SimpleNamespace(idol=SimpleNamespace(plan="LOGIC")),
        kernel=SimpleNamespace(cards={"111": SimpleNamespace(name="A"), "222": SimpleNamespace(name="B+")}),
    )

    def run(menu=COPY, requested=("b",), kind=ActionKind.CHOOSE_TARGET, **kwargs):
        return choice.execute_native_choice(battle, image, menu, kind, confirm=lambda _: CONFIRM,
                                            requested=requested, **kwargs)

    return SimpleNamespace(battle=battle, run=run, pending=record["pending"], events=events,
                           saved=saved, state=state)


def receipt(steps, slot=0, guid="b"):
    return dict(effect="copy", targets=[(slot, "222", guid)], steps=steps)


def sent(job):
    return dict(job=job, frame="earlier-frame", owner="sample-A")


@pytest.mark.parametrize("effect", [21, 30])
def test_equivalent_copies_keep_requested_instance(panel, effect):
    menu = replace(COPY, effect_type=effect, cards=(replace(B, instance_id="a"), B))
    panel.battle.formation_matcher.identify_visible_target.return_value = "222"
    panel.battle.formation_matcher.identify_visible_target.side_effect = None
    assert panel.run(menu).slots == ((0, "b"),)


@pytest.mark.parametrize("effect", [21, 30])
@pytest.mark.parametrize("other,zone", [
    (replace(B, instance_id="a"), "Deck"),
    (replace(B, instance_id="a", stamina_cost_delta=1), "Hand"),
    (replace(B, instance_id="a", score_bonus=7), "Hand"),
])
def test_no_physical_proof_for_same_face_instance(panel, effect, other, zone):
    menu = replace(COPY, effect_type=effect, cards=(other, B), source_zones=(zone, "Hand"))
    with pytest.raises(ValueError, match="ambiguous"):
        panel.run(menu)
    assert not panel.events and not panel.saved
    panel.battle.formation_matcher.identify_visible_target.assert_not_called()


@pytest.mark.parametrize("effect", [21, 30])
def test_existing_confirmation_precedes_any_copy_read_or_tap(panel, effect):
    panel.pending["choice_progress"] = receipt({"confirm": sent(77)})
    panel.battle.capture = panel.battle.poll = Mock(side_effect=AssertionError("must not repoll"))
    result = panel.run(replace(COPY, effect_type=effect))
    assert result.slots == ((0, "b"),) and result.job_id == 77
    assert result.frame_id == "earlier-frame" and result.owner == "sample-A"
    assert not panel.events and not panel.saved


def test_existing_preview_is_not_replayed(panel):
    panel.pending["choice_progress"] = receipt({"preview-0": sent(76)})
    panel.state.update(selection=0, name="B＋")
    result = panel.run()
    assert result.slots == ((0, "b"),) and result.job_id == 101
    assert panel.events == [("confirm-recorded-copy", (465, 1110))]
    assert panel.saved[0]["steps"]["confirm"]["job"] is None
    assert panel.saved[1]["steps"]["confirm"]["job"] == 101


@pytest.mark.parametrize("step", ["preview-0", "confirm"])
@pytest.mark.parametrize("invalid", [dict(job=None), dict(job=True), dict(job=-3), dict(frame=""), dict(owner="foreign")])
def test_unknown_or_foreign_receipt_does_not_allow_replay(panel, step, invalid):
    panel.pending["choice_progress"] = receipt({step: {**sent(77), **invalid}})
    with pytest.raises(ValueError, match="receipt_missing"):
        panel.run()
    assert not panel.events


@pytest.mark.parametrize("slot, guid", [(1, "a"), (2, "b"), (-1, "b"), (True, "b")])
def test_restored_slot_and_guid_must_match_request(panel, slot, guid):
    panel.pending["choice_progress"] = receipt({"confirm": sent(77)}, slot=slot, guid=guid)
    with pytest.raises(ValueError, match="receipt_mismatch"):
        panel.run()
    assert not panel.events


def test_copy_binds_unique_physical_thumbnail_and_records_both_jobs(panel):
    result = panel.run()
    assert result.slots == ((0, "b"),) and result.job_id == 102
    assert panel.events == [("preview-recorded-copy", (35, 230)), ("confirm-recorded-copy", (465, 1110))]
    assert [tuple(s["job"] for s in p["steps"].values()) for p in panel.saved] == [
        (None,), (101,), (101, None), (101, 102)]
    assert panel.run() == result
    assert len(panel.events) == 2 and len(panel.saved) == 4


@pytest.mark.parametrize("effect", [21, 30])
def test_copy_uses_the_bound_grid_while_last_card_shrinks(panel, monkeypatch, effect):
    # The last thumbnail shrinks on touch. Its border no longer proves grid length.
    grid = Mock(side_effect=[BOXES, BOXES, ValueError("HIF choice visible grid differs")])
    monkeypatch.setattr(choice, "hif_choice_grid", grid)
    markers = iter((None, None, 1))
    monkeypatch.setattr(choice, "_choice_selected_slot", lambda *_: next(markers))
    result = panel.run(replace(COPY, effect_type=effect), requested=("a",))
    assert result.slots == ((1, "a"),) and result.job_id == 102
    assert grid.call_count == 2
    assert panel.events == [("preview-recorded-copy", (125, 230)), ("confirm-recorded-copy", (465, 1110))]


def test_resume_copy_waits_for_grid_without_tapping_again(panel, monkeypatch):
    panel.pending["choice_progress"] = receipt({"preview-0": sent(76)})
    panel.state.update(selection=0, name="B＋")
    grid = Mock(side_effect=[ValueError("HIF choice visible grid differs"), BOXES])
    monkeypatch.setattr(choice, "hif_choice_grid", grid)
    assert panel.run().job_id == 101
    assert grid.call_count == 2
    assert panel.events == [("confirm-recorded-copy", (465, 1110))]


def test_resume_copy_needs_a_complete_grid_before_confirming(panel, monkeypatch):
    panel.pending["choice_progress"] = receipt({"preview-0": sent(76)})
    panel.state.update(selection=0, name="B＋")
    monkeypatch.setattr(choice, "hif_choice_grid", Mock(side_effect=ValueError("incomplete grid")))
    with pytest.raises(TimeoutError, match="copy-title"):
        panel.run()
    assert not panel.events and not panel.saved


def test_duplicate_physical_card_cannot_substitute_for_missing_candidate(panel):
    panel.battle.formation_matcher.identify_visible_target.side_effect = lambda *_: "222"
    with pytest.raises(TimeoutError, match="copy-grid"):
        panel.run()
    assert not panel.events


@pytest.mark.parametrize("algorithm", ["chinai", "uinet-2.1", "rust-gnrpa", "strong", None])
def test_recorded_choice_cannot_override_another_algorithm(panel, algorithm):
    panel.battle.algorithm = algorithm
    with pytest.raises(ValueError, match="outside_replay"):
        panel.run()
    assert not panel.events


def test_missing_request_cannot_fall_back_to_another_policy(panel):
    with pytest.raises(ValueError, match="request_missing"):
        panel.run(requested=None)
    assert not panel.events


def test_requested_order_controls_a_multi_move_and_keeps_original_physical_slots(panel):
    def identify(_, box, slot, allowed):
        assert box == BOXES[slot] and set(allowed) == {"111", "222"}
        return ("222", "111")[slot]

    panel.battle.choice_card_id = identify
    menu = replace(COPY, effect="move", effect_type=9, minimum=2, maximum=2)
    result = panel.run(menu, ("a", "b"), ActionKind.MOVE_CARD)
    assert result.slots == ((1, "a"), (0, "b"))
    assert [p for _, p in panel.events] == [(125, 230)] * 2 + [(35, 230)] * 2 + [(465, 1110)]
    assert panel.run(menu, ("a", "b"), ActionKind.MOVE_CARD) == result
    with pytest.raises(ValueError, match="receipt_mismatch"):
        panel.run(menu, ("b", "a"), ActionKind.MOVE_CARD)
    assert len(panel.events) == 5


def test_optional_empty_choice_requires_visible_cancel(panel, monkeypatch):
    menu = replace(COPY, minimum=0)
    monkeypatch.setattr(choice, "battle_choice_buttons", lambda _: None)
    with pytest.raises(ValueError, match="targets_unbound"):
        panel.run(menu, ())
    assert not panel.events
