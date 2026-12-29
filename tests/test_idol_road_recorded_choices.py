"""PR #5 copy and move semantics, including opened, animated and wrong panels."""

from types import SimpleNamespace
from dataclasses import replace
from unittest.mock import Mock

import pytest

from agent.live_decision import idol_road_choice as choice
from agent.production.vision import card_move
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
    events = []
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
        capture=Mock(return_value=image), click=click, client_size=(720, 1280), poll=poll,
        choice_card_id=lambda _frame, box, slot, allowed: identify(_frame, box, "LOGIC"),
        formation_matcher=SimpleNamespace(identify_visible_target=Mock(side_effect=identify)),
        loadout=SimpleNamespace(idol=SimpleNamespace(plan="LOGIC")),
        kernel=SimpleNamespace(cards={"111": SimpleNamespace(name="A"), "222": SimpleNamespace(name="B+")}),
    )

    def run(menu=COPY, requested=("b",), kind=ActionKind.CHOOSE_TARGET, **kwargs):
        return choice.execute_native_choice(battle, image, menu, kind, confirm=lambda _: CONFIRM,
                                            requested=requested, **kwargs)

    return SimpleNamespace(battle=battle, run=run, events=events, state=state)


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
    assert not panel.events
    panel.battle.formation_matcher.identify_visible_target.assert_not_called()


@pytest.mark.parametrize("effect", [21, 30])
@pytest.mark.parametrize("selected", [0, 1])
def test_already_selected_copy_stops_without_another_preview(panel, effect, selected):
    panel.state.update(selection=selected, name="B＋")
    with pytest.raises(ValueError, match="已选中"):
        panel.run(replace(COPY, effect_type=effect))
    assert not panel.events


@pytest.mark.parametrize("requested", [(), ("x",), ("a", "b"), ("b", "b")])
def test_copy_rejects_missing_unknown_or_duplicate_instance(panel, requested):
    with pytest.raises(ValueError, match="recorded_choice"):
        panel.run(requested=requested)
    assert not panel.events


def test_copy_binds_unique_physical_thumbnail_and_returns_the_confirm_job(panel):
    result = panel.run()
    assert result.slots == ((0, "b"),) and result.job_id == 102
    assert result.frame_id == "original-frame" and result.owner == "sample-A"
    assert panel.events == [("preview-recorded-copy", (35, 230)), ("confirm-recorded-copy", (465, 1110))]


@pytest.mark.parametrize("effect", [21, 30])
def test_copy_uses_the_bound_grid_while_last_card_shrinks(panel, monkeypatch, effect):
    # The last thumbnail shrinks on touch. Its border no longer proves grid length.
    grid = Mock(side_effect=[BOXES, ValueError("HIF choice visible grid differs")])
    monkeypatch.setattr(choice, "hif_choice_grid", grid)
    markers = iter((None, 1))
    monkeypatch.setattr(choice, "_choice_selected_slot", lambda *_: next(markers))
    result = panel.run(replace(COPY, effect_type=effect), requested=("a",))
    assert result.slots == ((1, "a"),) and result.job_id == 102
    assert grid.call_count == 1
    assert panel.events == [("preview-recorded-copy", (125, 230)), ("confirm-recorded-copy", (465, 1110))]


def test_copy_uses_first_complete_layout_after_animation(panel, monkeypatch):
    grid = Mock(side_effect=[ValueError("grid moving"), BOXES])
    monkeypatch.setattr(choice, "hif_choice_grid", grid)
    assert panel.run().job_id == 102
    assert grid.call_count == 2
    assert [event for event, _ in panel.events] == ["preview-recorded-copy", "confirm-recorded-copy"]


@pytest.mark.parametrize('effect', [21, 30])
def test_copy_can_bind_the_target_without_an_unrelated_face_or_a_second_title(panel, monkeypatch, effect):
    panel.battle.formation_matcher.identify_visible_target.side_effect = (
        lambda _, box, plan: '222' if box == BOXES[0] else None)
    monkeypatch.setattr(choice, '_choice_selected_title_rows', lambda *_: [])
    receipt = panel.run(replace(COPY, effect_type=effect))
    assert receipt.slots == ((0, 'b'),)
    assert panel.events == [('preview-recorded-copy', (35, 230)), ('confirm-recorded-copy', (465, 1110))]


def test_incomplete_grid_does_not_preview_or_confirm(panel, monkeypatch):
    monkeypatch.setattr(choice, "hif_choice_grid", Mock(side_effect=ValueError("incomplete grid")))
    with pytest.raises(TimeoutError, match="copy-grid"):
        panel.run()
    assert not panel.events


def test_duplicate_physical_card_cannot_substitute_for_missing_candidate(panel):
    panel.battle.formation_matcher.identify_visible_target.side_effect = lambda *_: "222"
    with pytest.raises(TimeoutError, match="copy-grid"):
        panel.run()
    assert not panel.events


@pytest.mark.parametrize("failure", ["no-marker", "wrong-title", "no-button"])
def test_preview_requires_marker_title_and_confirm_on_one_frame(panel, monkeypatch, failure):
    if failure == "no-marker":
        monkeypatch.setattr(choice, "_choice_selected_slot", lambda *_: None)
    if failure == "wrong-title":
        monkeypatch.setattr(choice, "_choice_selected_title_rows", lambda *_: [SimpleNamespace(text="A")])
    with pytest.raises(TimeoutError, match="copy-title"):
        choice.execute_native_choice(panel.battle, object(), COPY, ActionKind.CHOOSE_TARGET,
                                     confirm=lambda _: None if failure == "no-button" else CONFIRM,
                                     requested=("b",))
    assert panel.events == [("preview-recorded-copy", (35, 230))]


def test_requested_order_controls_a_multi_move_and_keeps_original_physical_slots(panel):
    def identify(_, box, slot, allowed):
        assert box == BOXES[slot] and set(allowed) == {"111", "222"}
        return ("222", "111")[slot]

    panel.battle.choice_card_id = identify
    panel.battle.kernel.cards["222"].name = "B＋"
    menu = replace(COPY, effect="move", effect_type=9, minimum=2, maximum=2)
    result = panel.run(menu, ("a", "b"), ActionKind.MOVE_CARD)
    assert result.slots == ((1, "a"), (0, "b"))
    assert [p for _, p in panel.events] == [(125, 230)] * 2 + [(35, 230)] * 2 + [(465, 1110)]
    assert result.job_id == 105
    assert len(panel.events) == 5


def test_optional_empty_choice_requires_visible_cancel(panel, monkeypatch):
    menu = replace(COPY, minimum=0)
    monkeypatch.setattr(choice, "battle_choice_buttons", lambda _: (None, CONFIRM))
    with pytest.raises(ValueError, match="targets_unbound"):
        panel.run(menu, ())
    assert not panel.events


@pytest.mark.parametrize("preview_only", [True, False])
def test_move_with_footer_follows_real_count_even_for_one_card(panel, monkeypatch, preview_only):
    image = SimpleNamespace(size=1)
    menu = replace(COPY, effect="move", destination=7, effect_type=9, minimum=0)
    def footer(_image, _band):
        selected = int(len(panel.events) >= 1 + preview_only)
        return f"キャンセル {selected}/1"

    monkeypatch.setattr(card_move, "_band_text", footer)
    battle = panel.battle
    battle.pending_record = {"pending": {}}
    battle.write_pending_record = Mock()
    battle.kernel.cards["222"].name = "B+"

    def run():
        return choice.execute_native_choice(battle, image, menu, ActionKind.MOVE_CARD, requested=("b",),
                                            confirm=lambda _: CONFIRM)

    receipt = run()
    assert receipt.slots == ((0, "b"),)
    assert receipt.job_id == 102 + preview_only
    assert [p for _, p in panel.events] == [(35, 230)] * (1 + preview_only) + [(465, 1110)]
    # Only the saved confirmation job can finish this prompt a second time.
    battle.click = Mock(side_effect=AssertionError("duplicate send"))
    assert run() == receipt
    battle.pending_record["pending"]["choice_progress"]["steps"]["confirm"]["job"] = None
    with pytest.raises(ValueError, match="receipt_missing:confirm"):
        run()
    battle.click.assert_not_called()


def test_under_quota_move_dialog_has_an_independent_one_shot_receipt(panel, monkeypatch):
    image = SimpleNamespace(size=1)
    monkeypatch.setattr(card_move, "bubble", lambda _: False)
    monkeypatch.setattr(card_move, "_band_text", lambda *_: "上限まで選択せず実行しますか？")
    battle = panel.battle
    pending = {"move_limit": {"move_job": 77}}
    battle.pending_record = {"pending": pending}
    battle.write_pending_record = Mock()
    assert not choice.confirm_move_limit(battle, image, {})
    assert choice.confirm_move_limit(battle, image, pending)
    assert choice.confirm_move_limit(battle, image, pending)
    assert pending["move_limit"] == dict(move_job=77, frame="original-frame", job=101, owner="sample-A")
    assert battle.write_pending_record.call_count == 2
    pending["move_limit"]["job"] = None
    with pytest.raises(ValueError, match="receipt_missing:limit"):
        choice.confirm_move_limit(battle, image, pending)
    monkeypatch.setattr(card_move, "_band_text", lambda *_: "使用確認")
    assert not choice.confirm_move_limit(battle, image, pending)
    assert panel.events == [("confirm-move-limit", (523, 1159))]
