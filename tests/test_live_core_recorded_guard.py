"""Offline recorded-tower checks for a guard refresh between a retry and post_click.

No device is connected. Real Playback, ReplayInputs, IdolRoadMaaBattle.submit,
play_card, read_recorded_preview, click, and pinned runtime.guard.check_tap.
The frame source, ordinary readings, clock and controller are deterministic.
"""

from copy import deepcopy
from types import SimpleNamespace as NS
from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest
from test_idol_road_playback import Battle, Engine, position
from test_live_core_playback import duplicate_hand
from test_idol_road_route_skip import Replay
from test_idol_road_route_select import LEFT, RIGHT, RAISED, Selected
from test_live_core_recorded_recovery import driver

from agent.live_decision import exam_hud, idol_road_maa, hif_card_retry, idol_road_choice
from agent.idol_road_search import live, playback
from agent.production.vision import pages
from agent.production.runtime import guard
from agent.idol_road_search.engine import Move
from agent.live_decision.exam_loop import ExamNoProgress, ExamSettlement
from agent.live_decision.live_core import maa_host
from agent.live_decision.live_core.session import TargetChanged
from agent.live_decision.high_score.contracts import ActionKind, GameAction


class Clock:
    now = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, duration):
        self.now += duration


class SyntheticTower:
    def __init__(self, monkeypatch, operation, transition):
        self.operation, self.transition = operation, transition
        self.slow = 4 if operation == "skip" else 5
        self.refresh = self.slow + 1
        self.issued, self.checked, self.saved = [], [], []
        self.clock = Clock()
        self.delayed = False
        self.seen = 0
        self.ranking = ExamSettlement(1, 777, None)
        for module in (playback, idol_road_maa, maa_host, hif_card_retry):
            monkeypatch.setattr(module, "time", self.clock)
        monkeypatch.setattr(guard, "word_at", self.word_at)
        # Keep the actual guard and its half-second refresh. A neutral
        # dialogue is not a cost warning. The replay must notice the overlay.
        monkeypatch.setattr(pages, "read_dialog", lambda _: dict(title="確認", body="", danger=False))
        ctrl = NS(post_click=self.post, post_screencap=self.screenshot)
        self.host = h = idol_road_maa.IdolRoadMaaBattle(NS(tasker=NS(stopping=False, controller=ctrl)), lambda _: True, log=Mock())
        h.algorithm, h.guard_tower_controls = "recorded", True
        h.native_rules = Battle().native_rules
        h.ocr = lambda *args, **opts: ()
        h.poll = self.poll
        h.current_skip = lambda img, turns: (610, 720, 60, 80) if self.scene(img) not in ("next", "ranking") and turns == 5 else None
        h.remaining_turns = lambda img: 4 if self.scene(img) in ("next", "ranking") else 5
        h.pending_dialog_button = lambda *_, **kw: None
        h.recognition = lambda name, img: name == "ProduceRecognitionHealthFlag" and self.scene(img) != "ranking"
        h.read_hiro_tower_settlement = lambda img: self.ranking if self.scene(img) == "ranking" else None
        h.hand_boxes = lambda img: ((LEFT, RAISED if self.raised(img) else RIGHT), (0, 1))
        h.live_hand_titles = lambda img, boxes: ({0: "a", 1: "a" if self.scene(img) == "wrong" else "b"}, frozenset(), {})
        h.card_id = lambda img, box, slot, **kw: ("a", "b")[slot]
        h.read_live_hand_form = lambda img, box, slot, card, title: title or card
        h.read_hand_strip = lambda img: NS(
            hit=self.raised(img), filtered_results=[NS(text="SELECT", box=(425, 1105, 88, 24))] if self.raised(img) else []
        )
        h._hif_has_select = lambda ctx, img, box: self.raised(img) and box == RAISED
        h.observe_live = self.observe
        h._read_hand_frame = self.preview
        self.start = position(1, 0)
        self.next = position(2, 10)
        self.player = playback.Playback(h, Engine(), Mock(), Mock())
        state = {}
        self.player.inputs.bind(state, lambda: self.saved.append(deepcopy(state["pending"])))
        h.live_screen = self.observe(h.capture())

    def scene(self, img):
        frame = int(img[0, 0, 0])
        if frame < self.refresh:
            return "same"
        if frame == self.refresh or self.transition == "ranking":
            return self.transition
        return "next"

    def raised(self, img):
        return self.operation == "select" and int(img[0, 0, 0]) >= 3 and self.scene(img) not in ("next", "ranking")

    def screenshot(self):
        self.seen += 1
        image = np.zeros((1280, 720, 3), np.uint8)
        image[0, 0, 0] = self.seen
        if self.scene(image) == "dialog":
            image[330:375, 35:685] = (0, 150, 255)
            image[343:364, 99:173] = (255, 255, 255)
            image[375:520, 35:685] = (255, 255, 255)
            assert exam_hud.battle_dialog_header(image) == (330, 375)
        shot = NS(succeeded=True, get=lambda: image)
        shot.wait = lambda: shot
        return shot

    def word_at(self, frame, x, y):
        self.checked.append((int(frame.img[0, 0, 0]), (x, y)))
        return ""

    def post(self, x, y):
        index = int(self.host.image[0, 0, 0])
        job = NS(job_id=700 + len(self.issued) + 1, succeeded=True)
        job.wait = lambda: job
        self.issued.append((index, self.host.frame_id, self.scene(self.host.image), (x, y), job.job_id))
        return job

    def read(self, image, boxes):
        # One slow OCR pass on the last pre-guard frame. The clock moves
        # forward exactly once. No artificially stale replacement is injected.
        if int(image[0, 0, 0]) == self.slow and not self.delayed and self.transition != "fresh":
            self.clock.sleep(0.65)
            self.delayed = True
        pos = self.next if self.scene(image) == "next" else self.start
        screen = Battle().observe_live(pos)
        return replace(screen, boxes=boxes, observation=replace(screen.observation, frame_id=self.host.frame_id))

    def observe(self, image):
        if self.raised(image) or self.scene(image) == "ranking":
            return None
        return self.read(image, (LEFT, RIGHT))

    def preview(self, image, blocked, skip, boxes, playable, bound_slot=None):
        return self.read(image, boxes)

    def poll(self, read, purpose, **kwargs):
        if purpose == "current-card-target":
            return read(self.host.capture())
        for when in (0.1, 8.3, 10.0, 10.4, 11.0, 11.4) if self.operation == "skip" else (2.0, 4.0, 4.4, 5.0, 5.4):
            self.clock.now = when
            value = read(self.host.capture())
            if value is not None:
                return value
        raise ExamNoProgress(purpose)

    def run(self):
        token = ("end",) if self.operation == "skip" else ("play", 1)
        self.player.dispatch(self.start, Move(token), (), self.host.live_screen)
        return self.player.wait("feedback", expected=[self.next.frame], feedback_from=self.start.frame)


@pytest.mark.parametrize("operation", ["skip", "select"])
@pytest.mark.parametrize("transition", ["same", "fresh", "ranking", "dialog", "next"])
def test_refresh(monkeypatch, operation, transition):
    verify_refresh(monkeypatch, operation, transition)


def test_new_title_in_guard_frame(monkeypatch):
    verify_refresh(monkeypatch, "select", "wrong")


@pytest.mark.parametrize("phase", ["auxiliary", "detail-close"])
@pytest.mark.parametrize("new_button", ["same", "gone", "confirm", "elsewhere"])
def test_replay_rechecks_a_cover_on_the_guard_frame(monkeypatch, phase, new_button):
    case = SyntheticTower(monkeypatch, "skip", "same")
    h, player = case.host, case.player
    player.dispatch(case.start, Move(("end",)), (), h.live_screen)
    image = h.capture()
    button = (300, 1120, 140, 60)
    after = {"same": ((305, 1120, 140, 60), phase), "gone": None,
             "confirm": (button, "dialog-confirm"), "elsewhere": ((90, 1120, 140, 60), phase)}
    h.pending_dialog_button = lambda frame, action, **kw: (button, phase) if frame is image else after[new_button]
    case.clock.sleep(.65)
    if new_button == "same":
        assert player._confirm(image)
        assert case.issued[-1][1] == h.frame_id
        assert case.issued[-1][3] == (370, 1150)
    else:
        with pytest.raises(TargetChanged):
            player._confirm(image)
    assert len(case.issued) == 1 + (new_button == "same")
    assert [tap["job"] for tap in case.saved[-1]["taps"]] == [row[4] for row in case.issued]
    assert "sending" not in case.saved[-1] and player._route_skip is None


@pytest.mark.parametrize("word", ["キャンセル", "リタイア", ""])
def test_recorded_danger_cancel_respects_the_live_guard(monkeypatch, word):
    case = SyntheticTower(monkeypatch, "skip", "dialog")
    h, player = case.host, case.player
    player.dispatch(case.start, Move(("end",)), (), h.live_screen)
    case.refresh = case.seen + 1
    image = h.capture()
    del h.pending_dialog_button
    monkeypatch.setattr(pages, "read_dialog", lambda _: dict(title="リタイア", body="", danger=True))
    monkeypatch.setattr(guard, "word_at", lambda *_: word)
    h.ocr = lambda *a, **kw: (NS(text="リタイア", box=(99, 339, 100, 19)),
                              NS(text="キャンセル", box=(100, 1120, 130, 60)),
                              NS(text="はい", box=(500, 1120, 130, 60)))
    if word == "キャンセル":
        assert player._confirm(image)
        assert case.issued[-1][3] == (165, 1150)
    else:
        with pytest.raises(guard.DangerBlocked):
            player._confirm(image)
    assert len(case.issued) == 1 + (word == "キャンセル")
    assert not player.dialog_confirmed


@pytest.mark.parametrize("restored", [False, True])
@pytest.mark.parametrize("cover,point", [
    ("スキルカード詳細", (360, 1150)), ("リタイア", (165, 1150)),
    ("ターン終了", None), ("Pドリンク使用確認", None), ("スキルカード使用確認", None),
])
def test_unowned_replay_screen_dismisses_only_independent_covers(monkeypatch, restored, cover, point):
    case = SyntheticTower(monkeypatch, "skip", "dialog")
    h, player = case.host, case.player
    del h.pending_dialog_button
    if restored:
        player.dispatch(case.start, Move(("end",)), (), h.live_screen)
        state = {"pending": deepcopy(case.saved[-1])}
        player = playback.Playback(h, Engine(), Mock(), Mock())
        player.inputs.bind(state, lambda: case.saved.append(deepcopy(state["pending"])))
    assert player.pending_action is None
    case.refresh = case.seen + 1
    h.ocr = lambda *a, **kw: (
        NS(text=cover, box=(99, 339, 200, 19)),
        NS(text="キャンセル", box=(100, 1120, 130, 60)),
        NS(text="閉じる", box=(310, 1120, 100, 60)),
        NS(text="はい" if cover == "ターン終了" else "決定", box=(500, 1120, 130, 60)),
    )
    if cover == "リタイア":
        monkeypatch.setattr(pages, "read_dialog", lambda _: dict(title=cover, body="", danger=True))
        monkeypatch.setattr(guard, "word_at", lambda *_: "キャンセル")
    before = len(case.issued)
    if point:
        h.observe_live = lambda image: case.observe(image) if len(case.issued) > before else None
        screen = player.wait("restored" if restored else "opening", expected=[case.next.frame],
                             feedback_from=case.start.frame if restored else None)
        assert screen.observation.turns == 4
    else:
        assert not player._confirm(h.capture())
    assert [row[3] for row in case.issued[before:]] == ([point] if point else [])
    if point:
        assert case.saved[-1]["taps"][-1]["phase"] == "auxiliary"
        assert [row["job"] for row in case.saved[-1]["taps"]] == [row[4] for row in case.issued]
    assert not player.dialog_confirmed and player.pending_action is None


@pytest.mark.parametrize("cover", ["effects", "missing-text", "missing-x", "gone-on-refresh", "late-end"])
@pytest.mark.parametrize("settlement", [True, False])
def test_replay_observes_headerless_controls_after_an_unreadable_exam(monkeypatch, cover, settlement):
    case = SyntheticTower(monkeypatch, "skip", "same")
    h, player, clock = case.host, case.player, case.clock
    player.dispatch(case.start, Move(("end",)), (), h.live_screen)
    del h.pending_dialog_button
    reads = []
    armed = False
    original = h.capture

    def shot():
        image = original()
        if cover not in ("missing-x", "late-end") and clock.now < 6. and not armed:
            image[730:778, 336:384] = 255
            idx = np.arange(32)
            image[738 + idx, 344 + idx] = image[738 + idx, 375 - idx] = 0
        return image

    def ocr(image, *, roi):
        nonlocal armed
        if roi != (0, 0, 720, 1280) or clock.now >= 6.:
            return ()
        reads.append(clock.now)
        if cover == "late-end":
            return (NS(text="ターン終了", box=(90, 520, 260, 40)), NS(text="はい", box=(420, 1125, 120, 50)))
        if cover == "gone-on-refresh" and not armed:
            armed = True
            clock.sleep(.65)
        return () if cover == "missing-text" else (NS(text="好調 スコア上昇量 ターン終了時 再演", box=(92, 300, 300, 40)),)

    def poll(read, purpose, **kwargs):
        for clock.now in (.1, 1., 4.9, 5.2, 6.1, 6.4):
            answer = read(h.capture())
            if answer is not None:
                return answer
        raise ExamNoProgress(purpose)

    h.capture, h.ocr, h.poll = shot, ocr, poll
    h.remaining_turns = lambda _: None
    h.observe_live = lambda img: case.observe(img) if clock.now >= 6. else None
    h.read_hiro_tower_settlement = lambda img: case.ranking if settlement and clock.now >= 6. else None
    result = player.wait("feedback", expected=[case.next.frame], settlement=settlement)
    assert (result.score == 777 if settlement else result.observation.turns == 4)
    assert reads and min(reads) >= 5.
    expected = {"effects": [(360, 754)], "late-end": [(480, 1150)]}
    assert [item[3] for item in case.issued[1:]] == expected.get(cover, [])
    assert [step["job"] for step in case.saved[-1]["taps"]] == [item[4] for item in case.issued]


@pytest.mark.parametrize("changed", [False, True])
def test_challenge_binds_to_actual_formation_after_the_guard(monkeypatch, changed):
    scene = SyntheticTower(monkeypatch, "skip", "same")
    host = scene.host
    host.target = lambda *_: (200, 1040, 204, 100)
    host.poll = lambda read, _: read(host.image)
    owner = NS(battle=host, player=scene.player)
    owner._formation_page = lambda image: not changed or scene.seen == 1
    scene.clock.sleep(0.65)
    if changed:
        with pytest.raises(TargetChanged):
            live.Session._challenge(owner)
        assert not scene.issued and not scene.saved
    else:
        live.Session._challenge(owner)
        assert scene.issued[0][0] == 2
        assert scene.player.inputs.pending["taps"][0]["frame"] == "tower-frame-2"


@pytest.mark.parametrize("changed", [False, True])
def test_panel_and_replay_journals_share_the_guard_frame(monkeypatch, changed):
    scene = SyntheticTower(monkeypatch, "skip", "same")
    inputs = scene.player.inputs
    progress = dict(steps={})
    scene.clock.sleep(0.65)

    def select():
        with inputs.observe("choice"):
            return idol_road_choice._choice_tap(
                scene.host,
                "preview-1",
                (315, 740),
                "select-move-choice",
                pending=inputs.pending,
                progress=progress,
                fresh_check=lambda image: not changed and image is scene.host.image,
            )

    if changed:
        with pytest.raises(TargetChanged):
            select()
        assert not scene.issued and not scene.saved and not progress["steps"]
    else:
        step = select()
        (tap,) = inputs.pending["taps"]
        assert step["frame"] == tap["frame"] == "tower-frame-2"
        assert step["job"] == tap["job"] == 701 and step["owner"] == tap["run"]


@pytest.mark.parametrize("change", ["same", "other-row", "outside", "slot", "footer", "covered"])
def test_drink_refreshed_slot_and_use_are_separate_receipts(monkeypatch, change):
    scene = SyntheticTower(monkeypatch, "skip", "dialog" if change == "covered" else "same")
    host = scene.host
    action = GameAction(ActionKind.USE_DRINK, source_slot=1, drink_id="17")

    def target(image, drink, turns):
        assert drink == action and turns == 5
        if scene.seen > 2 and change in ("other-row", "outside"):
            return (150, 1223) if change == "other-row" else (250, 1210)
        return None if change == "slot" and scene.seen > 2 else (150, 1210)

    def read(frame, purpose, **kwargs):
        value = frame(host.capture())
        scene.clock.sleep(0.65)
        return value

    def footer(_context, _image):
        return {} if change == "footer" and scene.seen == 5 else {"use": (420, 1130, 124, 50)}

    host.current_drink_target, host.poll = target, read
    monkeypatch.setattr(maa_host, "upstream_drink_actions", footer)
    if change == "covered":
        host.ocr = lambda *_a, **_k: [NS(text="未読ダイアログ", box=(65, 338, 180, 23), score=0.99)]

    inputs = scene.player.inputs
    with inputs.observe("primary"):
        if change in ("same", "other-row"):
            host.submit(None, action)
        else:
            with pytest.raises(TargetChanged):
                host.submit(None, action)
    actual = [(r["purpose"], r["frame"]) for r in inputs.pending.get("taps", ())]
    expected = [("open-drink", "tower-frame-3")] if change not in ("slot", "outside") else []
    if change in ("same", "other-row"):
        expected.append(("use-drink", "tower-frame-5"))
    assert actual == expected and not inputs.pending.get("sending")
    assert len(scene.issued) == len(expected)


@pytest.mark.parametrize("event", [
    "cover", "one-missing", "same-art", "masked", "target-late", "changed", "changed-hand",
    "changed-turn", "changed-bottle", "changed-status", "always-covered", "late-use", "lost",
])
def test_replay_bottle_retry_waits_for_the_live_slot_and_preserves_the_use_job(monkeypatch, event):
    from agent.live_decision import exam_loop
    from agent.live_decision.live_core import dialogs

    scene = SyntheticTower(monkeypatch, "skip", "same")
    h, inputs = scene.host, scene.player.inputs
    monkeypatch.setattr(exam_loop, "time", scene.clock)
    original = replace(h.live_screen.observation, drinks=((1, "17"),), available_drinks=(1,),
                       statuses=(("motivation", 5),))
    h.live_screen = replace(h.live_screen, observation=original)
    action = GameAction(ActionKind.USE_DRINK, source_slot=1, drink_id="17")
    times = []

    def post(x, y):
        times.append(scene.clock.now)
        job = scene.post(x, y)
        if event == "lost" and len(times) == 2:
            job.job_id = None
        return job

    def read(image):
        if event == "one-missing" and scene.clock.now < 2.9:
            return None
        change = {
            "same-art": dict(status_slots=("faint",)), "masked": dict(genki=None),
            "changed": dict(stamina=original.stamina - 1), "changed-hand": dict(hand=("b", "a")),
            "changed-turn": dict(turns=original.turns - 1), "changed-bottle": dict(drinks=((1, "23"),)),
            "changed-status": dict(statuses=(("motivation", 4),)),
        }.get(event, {})
        obs = replace(original, frame_id=h.frame_id, **change)
        return replace(h.live_screen, observation=obs)

    def target(image, drink, turn):
        assert drink == action and turn == original.turns
        if event == "target-late" and times and scene.clock.now < 3.2:
            return None
        return 150, 1210

    def detail(*args, **kwargs):
        if event == "always-covered" or event == "cover" and scene.clock.now <= .5:
            return True, None
        if len(times) == 2 or event == "late-use" and scene.clock.now >= 3.:
            return True, (486, 1150)
        return False, None

    def poll(fn, purpose, **kwargs):
        for at in ([0.] if purpose == "current-drink-target" else [.5, 2.7, 3., 3.3, 3.6, 4., 5., 8.]):
            scene.clock.now = at
            if (result := fn(h.capture())) is not None:
                return result
        raise ExamNoProgress(purpose)

    monkeypatch.setattr(dialogs, "visible_drink_use", detail)
    h.context.tasker.controller.post_click = post
    h.current_drink_target, h.observe_live, h.poll = target, read, poll
    with inputs.observe("primary"):
        if event.startswith("changed") or event == "always-covered":
            with pytest.raises(ExamNoProgress):
                h.submit(None, action)
            assert times == [0.]
            return
        if event == "lost":
            with pytest.raises(ValueError, match="回执"):
                h.submit(None, action)
            assert inputs.pending["sending"]["purpose"] == "retry-open-drink"
            assert len(scene.issued) == 2
            return
        h.submit(None, action)
    purposes = [tap["purpose"] for tap in inputs.pending["taps"]]
    if event == "late-use":
        assert times == [0., 3.] and purposes == ["open-drink", "use-drink"]
    else:
        assert times[1] >= (3.3 if event in ("one-missing", "target-late") else 3.)
        assert purposes == ["open-drink", "retry-open-drink", "use-drink"]
    assert not inputs.pending.get("sending") and inputs.pending["taps"][-1]["job"] == scene.issued[-1][4]


def verify_refresh(monkeypatch, operation, transition):
    scene = SyntheticTower(monkeypatch, operation, transition)
    good = transition in ("same", "fresh")
    result = scene.run()
    first = ["tower-route-skip"] if operation == "skip" else ["select-card", "confirm-card"]
    retry = "tower-route-skip-retry" if operation == "skip" else "tower-route-confirm-retry"
    # A fresh frame is a positive control. No guard refresh is required there.
    if transition != "fresh":
        assert scene.delayed and scene.seen >= scene.refresh, (scene.checked, scene.issued)
    expected = first + ([retry] if good else [])
    pending = scene.player.inputs.pending
    taps = pending["taps"]
    assert len(scene.issued) == len(expected), (transition, scene.issued, scene.checked)
    assert [receipt["purpose"] for receipt in taps] == expected
    assert len({row[4] for row in scene.issued}) == len(expected)
    if operation == "select":
        assert pending["job"] == 702
    if good:
        assert result.observation.turns == 4
        assert scene.issued[-1][0] == (scene.refresh if transition == "same" else scene.slow)
        assert scene.issued[-1][2] == "same"
        assert not pending.get("sending")
    elif transition == "ranking":
        assert result == scene.ranking
    else:
        assert result.observation.turns == 4
    assert not pending.get("sending")
    for receipt, (index, actual_frame, _, point, job) in zip(taps, scene.issued, strict=True):
        assert (index, point) in scene.checked
        assert (receipt["frame"], tuple(receipt["point"]), receipt["job"]) == (actual_frame, point, job)
        assert receipt["run"] == scene.player.inputs.owner
        assert any(
            saved.get("sending", {}).get("frame") == actual_frame and saved["sending"]["purpose"] == receipt["purpose"] for saved in scene.saved
        )
        assert any(receipt in saved.get("taps", ()) for saved in scene.saved)


@pytest.mark.parametrize("signal", ["ranking", "hp", "other_turn", "wrong", "no_target", "no_hud"])
def test_conflict_and_old_select(monkeypatch, signal):
    h = Selected()
    p, history = driver(h, monkeypatch)
    p.dispatch(h.state, Move(("play", 1)), (), h.before)
    h.read_hiro_tower_settlement = lambda img: ExamSettlement(1, None, None) if img == "ranking" else None
    h.queue = [(0.3, signal), (1.9, "raised"), (2.7, "raised"), (3.0, "after"), (3.3, "after")]
    p.wait("review", expected=[position(2, 10).frame], feedback_from=h.state.frame)
    expected = ["confirm-card"]
    if signal == "no_hud":  # The actual HP, target and turn are known despite a missing icon.
        expected.append(("tower-route-confirm-retry", (471, 981)))
    assert h.events == expected, (signal, h.events)


@pytest.mark.parametrize("signal", ["header", "panel"])
def test_conflict_and_old_skip(monkeypatch, signal):
    h = Replay()
    p, history = driver(h, monkeypatch)
    p.dispatch(h.state, Move(("end",)), (), h.before)
    h.batches = [[(0.1, h.before), (3.0, h.before), (8.3, h.before), (9.0, h.after), (9.4, h.after)]]
    monkeypatch.setattr(playback, "battle_dialog_header", lambda _: (120, 214) if signal == "header" and h.now >= 3 else None)
    monkeypatch.setattr(
        playback, "battle_choice_buttons", lambda _: ((20, 2, 30, 32), (40, 2, 30, 32)) if signal == "panel" and h.now == 3 else None
    )
    p.wait("review", expected=[position(2, 10).frame], feedback_from=h.state.frame)
    assert h.taps() == ["tower-route-skip"]


def test_real_guard_refresh_before_retry(monkeypatch):
    # Pinned guard, real producer, dummy controller. Only OCR / input are simulated.
    sent = []
    clock = NS(now=0.0)
    monkeypatch.setattr(playback, "time", NS(monotonic=lambda: clock.now))
    for module in (idol_road_maa, maa_host):
        monkeypatch.setattr(module, "time", NS(monotonic=lambda: clock.now))
    monkeypatch.setattr(guard, "word_at", lambda *_: "")
    images = iter(np.full((1280, 720, 3), i, np.uint8) for i in range(1, 10))
    shot = NS(succeeded=True, get=lambda: next(images))
    shot.wait = lambda: shot

    def post(x, y):
        sent.append((h.frame_id, int(h.image[0, 0, 0]), (x, y)))
        job = NS(succeeded=True, job_id=100 + len(sent))
        job.wait = lambda: job
        return job

    controller = NS(post_click=post, post_screencap=lambda: shot)
    h = idol_road_maa.IdolRoadMaaBattle(NS(tasker=NS(stopping=False, controller=controller)), lambda _: True, log=Mock())
    h.algorithm, h.guard_tower_controls = "recorded", True
    h.native_rules = Battle().native_rules
    h.ocr = lambda *_a, **_k: ()
    h.capture()

    def read(image):
        i = int(image[0, 0, 0])
        return Battle().observe_live(position(1, 0) if i < 5 else position(2, 10))

    def observe(image):
        obs = read(image)
        return replace(obs, observation=replace(obs.observation, frame_id=h.frame_id))

    h.observe_live = observe
    h.pending_dialog_button = lambda *_, **kw: None
    h.recognition = lambda *a: True
    h.current_skip = lambda image, turns: (610, 720, 60, 80) if read(image).observation.turns == turns else None
    h.live_screen = observe(h.image)
    p = playback.Playback(h, Engine(), Mock(), Mock())
    p.dispatch(position(1, 0), Move(("end",)), (), h.live_screen)

    def poll(read, purpose, **kw):
        for i in (0.1, 8.3, 9.5, 9.9, 10.5):
            clock.now = i
            image = h.capture()
            if i == 8.3:
                clock.now += 0.65  # Guard refresh takes image 5, already the next turn.
            if (out := read(image)) is not None:
                return out

    h.poll = poll
    p.wait("review", expected=[position(2, 10).frame], feedback_from=position(1, 0).frame)
    assert len(sent) == 1, (sent, p.inputs.pending["taps"])


@pytest.mark.parametrize("seen", [("a", "a", "b"), ("a", "b", "a"), ("b", "a", "a")])
def test_non_equivalent_after_first_tap(monkeypatch, seen):

    image = np.zeros((1280, 720, 3), np.uint8)
    shot = NS(succeeded=True, get=lambda: image)
    shot.wait = lambda: shot
    sent = []

    def post(x, y):
        sent.append((x, y, host.frame_id))
        job = NS(succeeded=True, job_id=100 + len(sent))
        job.wait = lambda: job
        return job

    monkeypatch.setattr(guard, "word_at", lambda *_: "")
    ctrl = NS(post_click=post, post_screencap=lambda: shot)
    host = idol_road_maa.IdolRoadMaaBattle(NS(tasker=NS(stopping=False, controller=ctrl)), lambda _: True, log=Mock())
    host.algorithm, host.guard_tower_controls = "recorded", True
    host.native_rules = Battle().native_rules
    host.ocr = lambda *args, **kwargs: ()
    host.capture()
    original = ("a", "a", "b")
    before = duplicate_hand((1, '["custom"]', 0))
    boxes = ((62, 884, 190, 250), (265, 884, 190, 250), (468, 884, 190, 250))
    raised = (boxes[0], (265, 857, 190, 250), boxes[2])
    template = Battle().observe_live(before)

    def hand():
        return seen if sent else original

    def observed(_img, *, bound_slot=None):
        return replace(
            template,
            boxes=raised if sent else boxes,
            observation=replace(template.observation, hand=hand(), playable=(0, 1, 2), frame_id=host.frame_id),
        )

    host.observe_live = observed
    host.current_skip = lambda *_: (624, 741, 82, 81)
    host.live_hand_titles = lambda *_: (dict(enumerate(hand())), set(), {})
    host.hand_boxes = lambda _: (raised if sent else boxes, (0, 1, 2))
    host.card_id = lambda img, box, i, **opts: hand()[i]
    host.read_live_hand_form = lambda img, box, i, card, title: card
    host._hif_has_select = lambda ctx, img, box: bool(sent) and box == raised[1]
    host.read_hand_strip = lambda _: NS(hit=True, filtered_results=[NS(text="SELECT", box=(316, 1106, 88, 24))])
    host.recognition = lambda *args: True
    host._read_hand_frame = lambda img, *_: observed(img)
    host.poll = lambda read, purpose: read(host.capture())
    p = playback.Playback(host, Engine(), Mock(), Mock())
    if seen == original:
        p.dispatch(before, Move(("play", 1)), (), observed(host.image))
    else:
        with pytest.raises(ValueError, match="同名异定制"):
            p.dispatch(before, Move(("play", 1)), (), observed(host.image))
        assert "sending" not in p.inputs.pending
        assert [(t["purpose"], t["job"]) for t in p.inputs.pending["taps"]] == [("select-card", 101)]
        assert p.inputs.pending.get("job") is None
        assert p._route_select is None
    assert len(sent) == (2 if seen == original else 1), (seen, sent, p.inputs.pending)


@pytest.mark.parametrize("scenario", ["same", "wrong", "dialog"])
def test_initial_confirm_refresh(monkeypatch, scenario):
    scene = SyntheticTower(monkeypatch, "select", scenario)
    scene.slow, scene.refresh = 3, 4
    host = scene.host
    probe = host._hif_has_select

    def select(ctx, img, box):
        if scene.seen == 3 and not scene.delayed:
            scene.clock.sleep(0.65)
            scene.delayed = True
        return probe(ctx, img, box)

    host._hif_has_select = select
    try:
        scene.player.dispatch(scene.start, Move(("play", 1)), (), host.live_screen)
    except (ValueError, TargetChanged):
        if scenario == "same":
            raise
    assert scene.delayed and scene.seen == 4
    assert len(scene.issued) == (2 if scenario == "same" else 1), scene.issued
    assert "sending" not in scene.player.inputs.pending
    if scenario == "same":
        assert scene.player.inputs.pending["taps"][-1]["frame"] == "tower-frame-4"


@pytest.mark.parametrize("scenario", ["same", "drift2", "reordered", "skip-hidden"])
def test_unequal_copy_primary_refresh(monkeypatch, scenario):
    scene = SyntheticTower(monkeypatch, "select", "same")
    scene.slow, scene.refresh = 3, 4
    host = scene.host
    before = duplicate_hand((1, '["custom"]', 0))
    template = Battle().observe_live(before)

    def boxes():
        dx = 2 if scenario == "drift2" and scene.seen == 4 else 0
        return ((62, 884, 190, 250), (265 + dx, 857 if scene.seen >= 3 else 884, 190, 250), (468, 884, 190, 250))

    def ids():
        return ("a", "b", "a") if scene.seen == 4 and scenario == "reordered" else ("a", "a", "b")

    def observed(_img, *_, bound_slot=None):
        return replace(
            template, boxes=boxes(), observation=replace(template.observation, hand=ids(), playable=(0, 1, 2), frame_id=host.frame_id)
        )

    def select(ctx, img, box):
        if scene.seen == 3 and not scene.delayed:
            scene.clock.sleep(0.65)
            scene.delayed = True
        return scene.seen >= 3 and box == boxes()[1]

    host.live_hand_titles = lambda *_: (dict(enumerate(ids())), set(), {})
    host.hand_boxes = lambda _: (boxes(), (0, 1, 2))
    host.card_id = lambda img, box, i, **opts: ids()[i]
    host.read_hand_strip = lambda _: NS(hit=True, filtered_results=[NS(text="SELECT", box=(316, 1106, 88, 24))])
    host._hif_has_select = select
    host.observe_live = host._read_hand_frame = observed
    if scenario == "skip-hidden":
        host.current_skip = lambda *_: (624, 741, 82, 81) if scene.seen < 3 else None
    try:
        scene.player.dispatch(before, Move(("play", 1)), (), observed(host.image))
    except (ValueError, TargetChanged):
        if scenario != "reordered":
            raise
    assert scene.delayed and scene.seen == 4
    assert len(scene.issued) == (1 if scenario == "reordered" else 2), scene.issued
    assert "sending" not in scene.player.inputs.pending
    if scenario != "reordered":
        assert scene.player.inputs.pending["taps"][-1]["frame"] == "tower-frame-4"
