"""Exercise the fixed-route controller against deterministic screen and menu fixtures."""

from types import SimpleNamespace
from contextlib import closing
from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest

from agent.live_decision import idol_road_choice
from agent.idol_road_search import live, playback
from agent.idol_road_search.live import Session
from agent.idol_road_search.store import Archive
from agent.idol_road_search.engine import Face, Move, Route, Position
from agent.idol_road_search.options import Options
from agent.live_decision.idol_road_maa import TowerScreen, IdolRoadMaaBattle
from agent.live_decision.idol_road_native import NativeChoice
from agent.live_decision.idol_road_runtime import TowerFrame
from agent.live_decision.high_score.contracts import CardRef, ActionKind


def position(turn, score, *, extra_turn=False):
    # Use the worker's frame format, including the attribute on any extra turn.
    return Position.decode(123, turn - 1, dict(
        turn=turn, remaining=6 - turn + int(extra_turn), attribute=(1, 2, 3, 1, 2, 2)[turn - 1],
        hand=[["left", "left", 1], ["right", "right", 1]], ended=turn == 6 and not extra_turn,
        score=score, stamina=70, block=0, review=0, aggressive=0, plays=1,
    ))


class Engine:
    turns = 5
    faces = (Face("left", 1), Face("right", 1))
    initial = (True, False)

    def open(self, seed):
        if seed != 123:
            raise AssertionError("Unexpected opening seed")
        return position(1, 0)

    def sample_frame(self, seed, turns_done):
        assert seed == 123
        return position(turns_done + 1, 0).frame

    def advance(self, before, move):
        score = before.score + (10 if move.token[0] == "play" else 0)
        return position(before.current_turn + 1, score), []

    def name(self, face):
        return face.card_id

    def verify(self, seed, route):
        assert seed == 123 and route == RECORD


RECORD = Route(50, 3, (Move(("play", 1)),) * 5)


class Battle:
    algorithm = "recorded"
    native_session = None
    guard_tower_controls = True
    same_live = staticmethod(IdolRoadMaaBattle.same_live)

    @property
    def frame_id(self):
        return f"fixture-{self.state.index}"

    def __init__(self):
        self.native_rules = SimpleNamespace(cards={("left", 1): ["a"], ("right", 1): ["b"]})
        self.state = position(1, 0)
        self.events = []
        self.log = Mock()
        self.screen_clear = None
        self.live_screen = None

    def capture(self):
        return self.state

    def poll(self, read, purpose, **kwargs):
        for _ in range(5):
            hit = read(self.state)
            if hit is not None:
                return hit
        raise playback.ExamNoProgress(purpose)

    def target(self, name, image):
        assert name == "IdolRoadStart"
        return (100, 1020, 110, 45)

    def formation_ocr(self, image):
        return []

    def observe_live(self, image):
        frame = image.frame
        observation = TowerFrame(frame_id=self.frame_id, turns=image.remain_turn, attribute=("vocal", "dance", "visual")[
            ("Vo", "Da", "Vi").index(frame.attribute)], score=image.score, stamina=frame.stamina,
            genki=0, hand=("a", "b"), drinks=(), playable=(0, 1))
        return TowerScreen(observation, (), None, {})

    def current_skip(self, image, remaining):
        if image.remain_turn == remaining:
            return (640, 730, 40, 70)
        return None

    def pending_dialog_button(self, image, action, *, slow=False):
        return None

    def recognition(self, name, image):
        return name == "ProduceRecognitionHealthFlag" and not image.ended

    def click(self, point, *, purpose):
        if purpose == "confirm-card":
            self.events.append("play")
            self.state = position(self.state.current_turn + 1, self.state.score + 10)
        else:
            self.events.append(purpose)
            if purpose == "tower-sample-skip":
                self.state = position(self.state.current_turn + 1, self.state.score)
            else:
                assert purpose == "tower-enter-challenge"
        return len(self.events)

    def submit(self, before, action):
        assert before is None and self.state.frame.remaining == self.live_screen.observation.turns
        assert action.card_instance_id == "right" and action.source_slot == 1
        self.click((450, 880), purpose="confirm-card")

    def read_hiro_tower_settlement(self, image):
        if image.ended:
            return SimpleNamespace(score=image.score, failed=image.score == 0)
        return None

    def settle_hiro_tower(self, result, attempts):
        self.events.append(attempts.hiro_result(None, result, stars=0 if result.failed else 3, receipt=None, series=None))

    def retry_from_exam(self, remaining, *, rebuild, check):
        check()
        assert not self.state.ended and self.state.remain_turn == remaining
        self.events.extend(["menu", "retry", "rebuild" if rebuild else "same"])
        self.state = position(1, 0)
        return len(self.events)


class SampleBattle(Battle):
    boxes = ((155, 884, 192, 248), (373, 884, 192, 248))

    def observe_live(self, image):
        return replace(super().observe_live(image), boxes=self.boxes, skip=(640, 730, 40, 70))

    def current_skip(self, image, remaining, *, sample=None):
        if sample is not None and not sample.same_hand_positions(self.boxes):
            return None
        return super().current_skip(image, remaining)


@pytest.fixture
def session(tmp_path, monkeypatch):
    tick = iter(range(500))
    monkeypatch.setattr(playback, "time", SimpleNamespace(monotonic=lambda: next(tick)))
    monkeypatch.setattr(live, "read_formation_overview", lambda rows: SimpleNamespace(layer=1))
    monkeypatch.setattr(live, "confirm", lambda *args: [123])
    with closing(Archive(root=tmp_path, clock=lambda: "today")) as store:
        deck = store.save(dict(tower_id="tower_001-test", layer=1, mechanic="exam_review", exam={}, idol_card_id="test",
                               starting_stamina=70, max_stamina=70, produce_item_ids=[], score_bonus_permils={},
                               produce_cards=[dict(id="a", upgrade_count=1)]))
        yield Session(SampleBattle(), store, deck, Engine(), "today", Options("auto"), Mock(), Mock())


@pytest.mark.parametrize("effects", [("[]", "[]", None), (None, "[]")])
def test_copy_accepts_equivalent_unmodified_instances(effects):
    player = playback.Playback(Battle(), Engine(), Mock(), Mock())
    hand = {str(i): ("left", 1, 0, value, 0) for i, value in enumerate(effects)}
    options = tuple((guid, "left", 1, "hand") for guid in hand)
    menu = ("copy", 30, 3, 0, 1, options)
    choice = SimpleNamespace(targets=(options[-1][0],))
    bound = player._bind_menu(menu, choice, replace(position(1, 0), hand=hand))
    assert tuple(card.instance_id for card in bound.cards) == tuple(hand)
    assert bound.source_zones == ("hand",) * len(hand)
    assert not player.battle.events


@pytest.mark.parametrize("first,second", [
    ((0, "[]", 0), (1, "[]", 0)),
    ((0, None, 0), (0, "[]/7", 0)),
    ((0, "[]", 0), (0, None, 1)),
    ((1, "[]", 0), (1, None, 0)),
    ((1, '["a"]', 0), (1, '["b"]', 0)),
])
def test_copy_rejects_different_edits_and_costs(first, second):
    player = playback.Playback(Battle(), Engine(), Mock(), Mock())
    hand = {"one": ("left", 1, *first), "two": ("left", 1, *second)}
    menu = ("copy", 30, 3, 0, 1, tuple((guid, "left", 1, "hand") for guid in hand))
    with pytest.raises(ValueError, match="同名异定制"):
        player._bind_menu(menu, SimpleNamespace(targets=("two",)), replace(position(1, 0), hand=hand))
    assert not player.battle.events


@pytest.mark.parametrize("algorithm,letter,title,left,playable", [
    ("recorded", True, 240, 20, True),
    ("recorded", False, 240, 20, False),
    ("recorded", True, 120, 20, False),
    ("recorded", True, 0, 20, False),
    ("recorded", True, 240, 185, False),
    ("gakumas-engine", True, 240, 20, False),
])
def test_recorded_dark_art_uses_current_letter_and_own_title(monkeypatch, algorithm, letter, title, left, playable):
    from agent.live_decision import exam_hand

    image = np.zeros((1280, 720, 3), np.uint8)
    image[1100:1132, left:left + 163] = title
    host = object.__new__(IdolRoadMaaBattle)
    host.algorithm = algorithm
    boxes = tuple((x, 884, 192, 248) for x in (18, 182, 347, 511))
    rows = [exam_hand.ExamHandRow(box, "cards" if i else "useless", .95) for i, box in enumerate(boxes)]
    host.recognition = lambda *args: SimpleNamespace(all_results=rows)
    monkeypatch.setattr(exam_hand, "_letter_hand", lambda *_: (
        boxes, dict(enumerate(boxes)), (letter, True, True, True)))
    found, usable = host.hand_boxes(image)
    assert found == boxes
    assert usable == ((0, 1, 2, 3) if playable else (1, 2, 3))


def test_feedback_mismatch_shows_both_card_names_and_stays_paused():
    battle = Battle()
    player = playback.Playback(battle, Engine(), Mock(), Mock())
    player.faces["b"] = Face("アイドル宣言+", 1)
    frame = replace(battle.state.frame, hand=(Face("left", 1), Face("眠気", 0)))
    with pytest.raises(ValueError, match="第 19 步反馈.*眠気.*アイドル宣言") as error:
        player.wait("第 19 步反馈", expected=[frame])
    assert "已暂停" in str(error.value)
    assert not battle.events


def test_search_after_relock_returns_to_formation_before_search(session):
    session.options = Options("search", relock=True)
    expected = ["tower-enter-challenge"] + ["tower-sample-skip"] * 3 + ["menu", "retry", "rebuild"]

    def search():
        assert session.battle.events == expected
        assert session.store.pending("today") is None
        return RECORD

    plan = Mock(side_effect=search)
    session._run("formation", {}, plan)
    plan.assert_called_once()
    assert session.battle.events == expected
    assert session.store.seed(session.deck, "today") == 123
    assert session.store.db.execute("SELECT count(*) FROM results").fetchone() == (0,)


def test_replay_only_defaults_to_no_sampling(session):
    session.options = Options("play")
    session.store.lock(session.deck, "today", 123)
    session._run("formation", {}, lambda: RECORD)
    assert session.battle.events == ["tower-enter-challenge"] + ["play"] * 5 + ["stop"]


def test_forced_relock_rechecks_the_paused_sample(session, monkeypatch):
    session.options = Options("search", relock=True)
    session._sample({})
    _, saved = session.store.pending("today")
    confirm = Mock(return_value=[123])
    monkeypatch.setattr(live, "confirm", confirm)
    session._run("exam", saved, lambda: RECORD)
    confirm.assert_called_once()
    assert len(confirm.call_args.args[1]) == 4
    assert session.battle.events == ["tower-sample-skip"] * 3 + ["menu", "retry", "rebuild"]
    assert session.store.pending("today") is None


def test_replay_only_wont_resume_an_unfinished_sample(session):
    session.options = Options("play")
    with pytest.raises(ValueError, match="不会继续采样"):
        session._run("exam", {"phase": "sample"}, Mock())
    assert not session.battle.events


def test_replay_explicit_relock_requires_a_saved_route(session):
    session.options = Options("play", relock=True)
    with pytest.raises(ValueError, match="请先搜索"):
        session._run("formation", {}, Mock())
    assert not session.battle.events


def test_relock_keeps_matching_route_for_replay(session):
    session.options = Options("play", relock=True)
    session.store.lock(session.deck, "today", 123)
    session.store.publish(session.deck, "today", 123, "score", RECORD, Mock(document=session.deck.document))
    session._run("formation", {}, lambda: RECORD)
    assert session.battle.events.count("tower-sample-skip") == 3
    assert session.battle.events.count("play") == 5


def test_changed_seed_never_replays_or_searches(session):
    session.options = Options("play", relock=True)
    session.store.lock(session.deck, "today", 111)
    session.store.publish(session.deck, "today", 111, "score", RECORD, Mock(document=session.deck.document))
    plan = Mock()
    with pytest.raises(ValueError, match="原打法已失效"):
        session._run("formation", {}, plan)
    plan.assert_not_called()
    assert session.store.best(session.deck, "today", 123, "score") is None
    assert not session.battle.events.count("play")


def _after_third_sample_skip(session, monkeypatch):
    # Stop before locking T4 so the real journal still describes the T3 tap.
    with monkeypatch.context() as patch:
        patch.setattr(live, "confirm", Mock(side_effect=InterruptedError))
        with pytest.raises(InterruptedError):
            session._sample({})
    assert session.store.pending("today") is None
    state = session.current
    assert state["waiting"] and len(state["rows"]) == 3
    assert state["pending"]["taps"][0]["purpose"] == "tower-sample-skip"
    session.battle.events.clear()
    return state


def test_reentered_formation_discards_old_sample_rows_before_new_challenge(session, monkeypatch):
    old = _after_third_sample_skip(session, monkeypatch)
    # An obsolete three-card observation must never be compared with the new deal.
    old["rows"][-1]["hand"] += (Face("stale", 1),)
    confirm = Mock(return_value=[123])
    monkeypatch.setattr(live, "confirm", confirm)
    fresh = Session(SampleBattle(), session.store, session.deck, Engine(), "today", Options("auto"), Mock(), Mock())
    fresh._run("formation", old, lambda: RECORD)
    assert fresh.battle.events[:4] == ["tower-enter-challenge"] + ["tower-sample-skip"] * 3
    assert fresh.battle.events.count("tower-enter-challenge") == 1
    assert [row.turn for row in confirm.call_args.args[1]] == [1, 2, 3, 4]
    assert all(len(row.hand) == 2 for row in confirm.call_args.args[1])
    assert session.store.pending("today") is None


def test_acknowledged_skip_inside_exam_still_waits_for_its_successor(session, monkeypatch):
    old = _after_third_sample_skip(session, monkeypatch)
    resumed = Session(session.battle, session.store, session.deck, Engine(), "today", Options("auto"), Mock(), Mock())
    resumed._run("exam", old, lambda: RECORD)
    assert session.battle.events == ["menu", "retry", "same"] + ["play"] * 5 + ["stop"]


@pytest.mark.parametrize("fault", ["sending", "missing", "unknown", "challenge"])
def test_formation_cannot_repeat_unresolved_sample_input(session, monkeypatch, fault):
    old = _after_third_sample_skip(session, monkeypatch)
    journal = old["pending"]
    if fault == "sending":
        journal["sending"] = dict(phase="dialog", job=None)
    elif fault == "missing":
        journal["taps"].clear()
    elif fault == "unknown":
        journal["taps"][0]["job"] = None
    else:
        journal["taps"][0].update(phase="challenge", purpose="tower-enter-challenge")
        old.update(rows=[], waiting=False)
    with pytest.raises(ValueError, match="未重新进场|回执"):
        session._run("formation", old, Mock())
    assert not session.battle.events and session.store.pending("today") is None


@pytest.mark.parametrize("at_challenge", [True, False])
def test_incomplete_sampling_never_creates_a_resume_or_dummy_seed(session, monkeypatch, at_challenge):
    def stop(*args, **kwargs):
        assert session.store.pending("today") is None
        assert session.store.seed(session.deck, "today") is None
        raise InterruptedError

    if at_challenge:
        monkeypatch.setattr(session.battle, "click", stop)
    else:
        monkeypatch.setattr(live, "confirm", stop)
    with pytest.raises(InterruptedError):
        session._run("formation", {}, Mock())
    assert session.store.checkpoint_info() is None
    assert session.store.db.execute("SELECT count(*) FROM seeds").fetchone() == (0,)
    assert session.store.db.execute("SELECT count(*) FROM best").fetchone() == (0,)
    assert session.battle.events.count("tower-sample-skip") == (0 if at_challenge else 3)


def test_cancelled_relock_preserves_last_verified_route(session, monkeypatch):
    session.store.lock(session.deck, "today", 123)
    session.store.publish(session.deck, "today", 123, "score", RECORD, Mock(document=session.deck.document))
    session.options = Options("auto", relock=True)
    monkeypatch.setattr(live, "confirm", Mock(side_effect=InterruptedError))
    with pytest.raises(InterruptedError):
        session._run("formation", {}, Mock())
    assert session.store.pending("today") is None
    assert session.store.best(session.deck, "today", 123, "score") == RECORD


def test_sample_search_retry_and_play_one_route(session):
    session._run("formation", {}, lambda: RECORD)
    assert session.battle.events == ["tower-enter-challenge"] + ["tower-sample-skip"] * 3 + ["menu", "retry", "same"] + ["play"] * 5 + ["stop"]
    assert session.store.pending("today") is None
    assert session.store.db.execute("SELECT expected,actual,stars FROM results").fetchone() == (50, 50, 3)


def test_known_seed_skips_sampling_and_retry(session):
    session.store.lock(session.deck, "today", 123)
    session._run("formation", {}, lambda: RECORD)
    assert session.battle.events == ["tower-enter-challenge"] + ["play"] * 5 + ["stop"]


def test_resume_after_confirmed_sample_skip(session):
    session.store.lock(session.deck, "today", 123)
    session.battle.state = position(5, 0)
    session._run("exam", dict(phase="finishing", turn=4, seed=123), lambda: RECORD)
    assert session.battle.events == ["menu", "retry", "same"] + ["play"] * 5 + ["stop"]


def test_unconfirmed_skip_is_not_sent_twice(session):
    session.store.lock(session.deck, "today", 123)
    session.battle.state = position(4, 0)
    with pytest.raises(ValueError, match="不符"):
        session._run("exam", dict(phase="finishing", turn=4, seed=123), lambda: RECORD)
    assert session.battle.events == []


def test_unconfirmed_return_keeps_retry_checkpoint_and_never_starts_a_game(session, monkeypatch):
    session.options = replace(session.options, mode="search", relock=True)
    session._sample({})
    monkeypatch.setattr(live, "read_formation_overview", lambda rows: SimpleNamespace(layer=2))
    plan = Mock()
    with pytest.raises(playback.ExamNoProgress, match="tower-return-to-formation"):
        session._run("exam", session.store.pending("today")[1], plan)
    plan.assert_not_called()
    assert session.battle.events == ["tower-sample-skip"] * 3 + ["menu", "retry", "rebuild"]
    assert session.store.pending("today")[1]["phase"] == "retry"
    assert session.store.seed(session.deck, "today") == 123


def test_search_resumes_finishing_a_sample_and_keeps_best_route(session):
    session.options = Options("search", relock=True)
    session.store.lock(session.deck, "today", 123)
    session.store.publish(session.deck, "today", 123, "score", RECORD, Mock(document=session.deck.document))
    session.battle.state = position(5, 0)
    session._run("exam", dict(phase="finishing", turn=4, seed=123), lambda: RECORD)
    assert session.battle.events == ["menu", "retry", "rebuild"]
    assert session.store.best(session.deck, "today", 123, "score") == RECORD
    assert session.store.pending("today") is None


def test_play_can_still_resume_a_previously_locked_sample(session):
    session._sample({})
    assert session.battle.state.current_turn == 4
    _, saved = session.store.pending("today")
    assert saved["phase"] == "locked"
    session.options = replace(session.options, mode="play", relock=False)
    session._run("exam", saved, lambda: RECORD)
    assert session.battle.events.count("tower-sample-skip") == 3
    assert session.battle.events.count("same") == 1


def test_input_with_missing_receipt_requires_matching_successor(session):
    session.store.lock(session.deck, "today", 123)
    session.battle.state = position(2, 10)
    session._perform(123, RECORD, offset=0, in_flight=True)
    assert session.battle.events == ["play"] * 4 + ["stop"]


def test_wrong_score_stops_before_any_play(session):
    session.battle.state = position(1, 7)
    with pytest.raises(ValueError, match="不符"):
        session._perform(123, RECORD)
    assert not session.battle.events


def test_extra_turn_repeats_last_attribute():
    exam = position(6, 50, extra_turn=True)
    assert exam.frame.turn == 6 and exam.remain_turn == 1
    assert exam.frame.attribute == "Da"


@pytest.mark.parametrize("title, marker, observed, button, expected", [
    ("夢色リップ＋", 1, "b", True, True),
    ("みんな大好き+", 1, "b", True, False),
    ("夢色リップ+", 0, "b", True, False),
    # A blank title can be replaced by the observed face in the marked
    # physical slot. Neither a missing face nor a missing button can confirm.
    ("", 1, "b", True, True),
    ("", 1, None, True, False),
    ("", 1, "b", False, False),
    ("夢色リップ", 1, "b", True, False),
])
def test_select_specific_copy_target_instead_of_first(monkeypatch, title, marker, observed, button, expected):
    image = np.zeros((1280, 720, 3), dtype=np.uint8)
    boxes = ((40, 300, 50, 70), (150, 300, 50, 70))
    menu = NativeChoice("copy", 30, 3, 0, 1, (CardRef("first", "a"), CardRef("second", "b")), ("Hand", "Hand"))
    monkeypatch.setattr(idol_road_choice, "CHOICE_BOXES", boxes)
    monkeypatch.setattr(idol_road_choice, "hif_choice_grid", lambda *args, **kwargs: boxes)
    monkeypatch.setattr(idol_road_choice, "battle_choice_buttons", lambda frame: ((), ()))
    monkeypatch.setattr(idol_road_choice, "_choice_selected_slot", lambda *args: marker if battle.click.called else None)
    monkeypatch.setattr(idol_road_choice, "_choice_selected_title_rows", lambda *_: [SimpleNamespace(text=title)])

    def poll(read, purpose):
        for _ in range(3):
            result = read(image)
            if result is not None:
                return result
        raise playback.ExamNoProgress(purpose)

    def face(frame, box, plan):
        return "a" if box == boxes[0] else observed if battle.click.called else "b"

    def confirm(frame):
        return (460, 1080, 60, 30) if button else None

    battle = SimpleNamespace(
        algorithm="recorded", frame_id="frame", client_size=(720, 1280), capture=lambda: image,
        click=Mock(side_effect=[1, 3]),
        formation_matcher=SimpleNamespace(identify_visible_target=face),
        loadout=SimpleNamespace(idol=SimpleNamespace(plan="logic")),
        kernel=SimpleNamespace(cards={"b": SimpleNamespace(name="夢色リップ+")}),
        poll=poll, context=Mock(), log=Mock(),
    )
    if not expected:
        with pytest.raises(playback.ExamNoProgress, match="recorded-copy-title"):
            idol_road_choice.execute_native_choice(
                battle, image, menu, ActionKind.CHOOSE_TARGET, confirm=confirm, requested=("second",),
            )
        assert [call.kwargs["purpose"] for call in battle.click.call_args_list] == ["preview-recorded-copy"]
        return
    receipt = idol_road_choice.execute_native_choice(
        battle, image, menu, ActionKind.CHOOSE_TARGET,
        confirm=confirm, requested=("second",),
    )
    assert receipt.slots == ((1, "second"),)
    assert (receipt.frame_id, receipt.job_id) == ("frame", 3)
    assert battle.click.call_args_list[0].args == ((175, 335),)
    assert battle.click.call_args_list[1].kwargs["purpose"] == "confirm-recorded-copy"
    with pytest.raises(ValueError, match="ambiguous"):
        idol_road_choice.execute_native_choice(
            battle, image, menu, ActionKind.CHOOSE_TARGET, confirm=Mock(), requested=("missing",),
        )
